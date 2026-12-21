#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 4: Extract full primary-source forensic evidence for 30 cross-track New Elastic Leader cases."""
from __future__ import annotations
import json, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_data import (
    FLASH_DB, IR_QA_DB, NOTICES_DB, OUT_DIR, PREANN_PATH,
    board_type, load_daily_panel, load_l3_tracks, load_stock_names, mcap_tier,
)

# (code6, name, preferred_seg, forced_t0_or_None)
CASE_SPECS = [
    # Consumer (incl. mandatory 600315 + Buwen picks)
    ("600315", "上海家化", "美妆护肤与个护消费", "2025-03-24"),
    ("003010", "若羽臣", "美妆护肤与个护消费", None),
    ("605179", "一鸣食品", "乳制品", "2024-10-31"),
    ("601579", "会稽山", "啤酒与黄酒", None),
    ("300972", "万辰集团", "量贩零食与休闲食品", None),
    ("601086", "国芳集团", "百货购物中心与新零售", "2025-04-07"),
    # Humanoid Robotics (ALL 5 of Buwen's Robotics Top 5 + 3 key Buwen picks)
    ("603119", "浙江荣泰", "丝杠与执行器", None),
    ("603926", "铁流股份", "减速器与轴承", None),
    ("300508", "维宏股份", "灵巧手与腱绳", None),
    ("300461", "田中精机", "电机与绕线设备", None),
    ("603051", "鹿山新材", "电子皮肤与传感器", None),
    ("605488", "福莱新材", "电子皮肤与传感器", "2025-01-06"),
    ("688585", "上纬新材", "整机本体与总装", None),
    ("603179", "新泉股份", "丝杠与执行器", None),
    # AI Compute / Optical / CPO / DeepSeek / Media / Semi
    ("300563", "神宇股份", "高速铜缆与AEC", "2024-04-16"),
    ("301489", "思泉新材", "AIDC液冷散热", "2025-07-07"),
    ("688677", "海泰新光", "CPO与光芯片", "2026-03-26"),
    ("000062", "深圳华强", "华为昇腾服务器与整机", "2024-08-16"),
    ("300766", "每日互动", "大模型部署与AI数据语料", "2025-01-06"),
    ("300251", "光线传媒", "AI影视短剧游戏", "2025-01-10"),
    ("688146", "中船特气", "电子特气与前驱体", "2026-04-01"),
    # Innovative Pharma
    ("300436", "广生堂", "抗病毒小核酸与专科创新药", "2025-06-25"),
    ("688336", "三生国健", "小分子与自免创新药", "2025-05-14"),
    ("300204", "舒泰神", "抗病毒小核酸与专科创新药", "2025-05-12"),
    # Energy / Grid / Nuclear / Lithium
    ("301292", "海科新源", "锂电铜箔铝塑膜与电解液添加剂", "2025-09-26"),
    ("600550", "保变电气", "特高压交直流主设备", "2024-08-16"),
    ("000958", "电投产融", "核电运营与核燃料", "2024-09-23"),
    # Cyclical Resources / Chemicals
    ("002842", "翔鹭钨业", "钨矿与硬质合金", "2026-01-13"),
    # Commercial Aerospace / Defense
    ("002149", "西部材料", "太空算力与航天特种材料", "2025-11-21"),
    ("601606", "长城军工", "导弹精确制导与防空", "2025-06-10"),
]

def query_events_window(code6: str, name: str, start_dt: str, end_dt: str, ep_df: pd.DataFrame) -> dict:
    notices, flash, ir_qa, preann = [], [], [], []
    with sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT trade_date_avail, pub_datetime_cst, ann_type, title FROM notices "
            "WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "ORDER BY pub_datetime_cst ASC",
            (code6, start_dt, end_dt + " 23:59:59"),
        ).fetchall()
        notices = [{"avail": r[0], "pub": r[1], "type": r[2], "title": r[3]} for r in rows]

    kw = name.replace("*ST", "").replace("ST", "").strip()
    with sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT pub_datetime_cst, source, title, content FROM flash_news "
            "WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "AND (title LIKE ? OR content LIKE ?) ORDER BY pub_datetime_cst ASC LIMIT 80",
            (start_dt, end_dt + " 23:59:59", f"%{kw}%", f"%{kw}%"),
        ).fetchall()
        flash = [{"pub": r[0], "src": r[1], "title": r[2] or "", "content": (r[3] or "")[:500]} for r in rows]

    with sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT pub_datetime_cst, title, full_text FROM ir_qa "
            "WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "ORDER BY pub_datetime_cst ASC LIMIT 15",
            (code6, start_dt, end_dt + " 23:59:59"),
        ).fetchall()
        ir_qa = [{"pub": r[0], "title": r[1], "snippet": (r[2] or "")[:500]} for r in rows]

    # Preannouncements in wider window [start_dt - 45d, end_dt + 30d]
    s_wide = (pd.Timestamp(start_dt) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    e_wide = (pd.Timestamp(end_dt) + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    ep_sub = ep_df[(ep_df["c6"] == code6) & (ep_df["nd"] >= s_wide) & (ep_df["nd"] <= e_wide)]
    for _, r in ep_sub.sort_values("nd").iterrows():
        preann.append({
            "notice_date": r["nd"], "report_date": str(r["REPORT_DATE"])[:10],
            "finance": str(r["PREDICT_FINANCE"]), "type": str(r["PREDICT_TYPE"]),
            "add_low_pct": None if pd.isna(r["ADD_AMP_LOWER"]) else round(float(r["ADD_AMP_LOWER"]), 1),
            "add_high_pct": None if pd.isna(r["ADD_AMP_UPPER"]) else round(float(r["ADD_AMP_UPPER"]), 1),
            "content": str(r["PREDICT_CONTENT"] or "")[:300],
            "reason": str(r["CHANGE_REASON_EXPLAIN"] or "")[:300],
        })
    return {"notices": notices, "flash": flash, "ir_qa": ir_qa, "preann": preann}


def main():
    tracks, _ = load_l3_tracks()
    track_by_seg = {t["seg"]: t for t in tracks}
    names = load_stock_names()
    ep_df = pd.read_parquet(PREANN_PATH)
    ep_df["c6"] = ep_df["SECURITY_CODE"].astype(str).str.zfill(6)
    ep_df["nd"] = ep_df["NOTICE_DATE"].astype(str).str.slice(0, 10)

    # Load daily panel for all stocks in the relevant tracks
    needed_codes = set()
    for c6, nm, seg, _ in CASE_SPECS:
        needed_codes.add(c6)
        if seg in track_by_seg:
            needed_codes.update(track_by_seg[seg]["codes"])
    df = load_daily_panel(needed_codes, start_date="2023-01-01").drop_duplicates(["date", "code6"], keep="last")
    adj = df.pivot(index="date", columns="code6", values="adj_close").sort_index()
    cls = df.pivot(index="date", columns="code6", values="close").sort_index()
    osh = df.pivot(index="date", columns="code6", values="oshare").sort_index()
    vol = df.pivot(index="date", columns="code6", values="volume").sort_index()
    mcap = (cls * osh) / 1e8
    ret1 = adj.pct_change(fill_method=None)
    lim_thr = pd.Series({c: (0.195 if board_type(c) == "20cm" else (0.295 if board_type(c) == "30cm_BJ" else 0.095)) for c in adj.columns})
    is_zt = ret1.ge(lim_thr, axis=1)
    dates = adj.index

    rdf = pd.read_parquet(OUT_DIR / "all_wave_stock_records.parquet")
    rdf["code6"] = rdf["code6"].astype(str).str.zfill(6)

    cases_out, summary_rows = [], []
    for c6, nm, seg, forced_t0 in CASE_SPECS:
        tr = track_by_seg[seg]
        pool = [c for c in tr["codes"] if c in adj.columns]
        # Determine t0 and horizon
        if forced_t0 is not None:
            t0_ts = dates[dates.searchsorted(pd.Timestamp(forced_t0))]
            # Check if matches a mined wave
            mw = rdf[(rdf["code6"] == c6) & (rdf["seg"] == seg) & (rdf["t0"] == forced_t0)]
            h = int(mw.iloc[0]["horizon"]) if len(mw) else 30
        else:
            # First check mined Top-2 wave in 2024-2026; if none or small, find peak 30d excess in 2024-2026
            mw = rdf[(rdf["code6"] == c6) & (rdf["seg"] == seg) & (rdf["period"] == "2024_2026")].sort_values("excess_med_pp", ascending=False)
            sub_adj = adj.loc["2024-01-01":"2026-11-10", pool]
            r30_p = sub_adj.shift(-30) / sub_adj - 1.0
            exc30_s = (r30_p[c6] - r30_p.median(axis=1)) * 100.0
            best_dt = exc30_s.dropna().idxmax()
            if len(mw) and float(mw.iloc[0]["excess_med_pp"]) >= float(exc30_s.loc[best_dt]) * 0.75:
                t0_ts = pd.Timestamp(mw.iloc[0]["t0"])
                h = int(mw.iloc[0]["horizon"])
            else:
                t0_ts = best_dt
                h = 30

        i0 = dates.get_loc(t0_ts)
        i1 = min(len(dates) - 1, i0 + h)
        t_end_ts = dates[i1]
        pre_i = max(0, i0 - 1)

        s_ret = (adj.iloc[i1][pool] / adj.iloc[i0][pool] - 1.0).dropna() * 100.0
        tr_med = float(s_ret.median())
        my_ret = float(s_ret[c6])
        my_exc = my_ret - tr_med
        my_rk = int((s_ret > my_ret).sum() + 1)

        # Find Top-2 market-cap Old Leaders in the same L3 track at t0-1 (excluding self)
        mc_pre = mcap.iloc[pre_i][pool].dropna().sort_values(ascending=False)
        old_leaders = []
        for oc in mc_pre.index:
            if oc == c6:
                continue
            if oc in s_ret.index:
                old_leaders.append({
                    "code6": oc, "name": names.get(oc, oc),
                    "mcap_yi": round(float(mc_pre[oc]), 1),
                    "ret_pct": round(float(s_ret[oc]), 2),
                    "gap_vs_case_pp": round(my_ret - float(s_ret[oc]), 2),
                })
            if len(old_leaders) >= 2:
                break

        # Pre-rally & launch metrics
        my_mc = float(mcap.iloc[pre_i][c6]) if pd.notna(mcap.iloc[pre_i][c6]) else np.nan
        mc_rk = int((mc_pre > my_mc).sum() + 1) if pd.notna(my_mc) else -1
        pre60 = float((adj.iloc[pre_i][c6] / adj.iloc[max(0, i0 - 61)][c6] - 1.0) * 100) if pd.notna(adj.iloc[max(0, i0 - 61)][c6]) else np.nan
        hi250 = float(adj.iloc[max(0, i0 - 250):i0][c6].max())
        dd250 = float((adj.iloc[pre_i][c6] / hi250 - 1.0) * 100) if hi250 > 0 else np.nan
        zt_pre60 = int(is_zt.iloc[max(0, i0 - 60):i0][c6].sum())
        zt_launch5 = int(is_zt.iloc[i0:min(len(dates), i0 + 5)][c6].sum())
        zt_wave = int(is_zt.iloc[i0:i1 + 1][c6].sum())
        # Peak within 45 trading days
        p_win = adj.iloc[i0:min(len(dates), i0 + 46)][c6].dropna()
        pk_dt = p_win.idxmax()
        pk_i = dates.get_loc(pk_dt)
        pk_ret = float((adj.iloc[pk_i][c6] / adj.iloc[i0][c6] - 1.0) * 100)
        pk_off = int(pk_i - i0)
        post_i = min(len(dates) - 1, pk_i + 20)
        post_dd20 = float((adj.iloc[post_i][c6] / adj.iloc[pk_i][c6] - 1.0) * 100)

        ev_start = (t0_ts - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        ev_end = (t_end_ts + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        ev = query_events_window(c6, nm, ev_start, ev_end, ep_df)

        rec = {
            "code6": c6, "name": nm, "group": tr["group"], "l1": tr["l1"], "seg": seg,
            "board": board_type(c6), "t0": t0_ts.strftime("%Y-%m-%d"), "t_end": t_end_ts.strftime("%Y-%m-%d"),
            "horizon": h, "stock_ret_pct": round(my_ret, 2), "track_med_pct": round(tr_med, 2),
            "excess_med_pp": round(my_exc, 2), "rank_in_track": f"{my_rk}/{len(s_ret)}",
            "mcap_t0_yi": round(my_mc, 1) if pd.notna(my_mc) else None, "mcap_rank": f"{mc_rk}/{len(mc_pre)}",
            "pre60_ret_pct": round(pre60, 2) if pd.notna(pre60) else None,
            "dd250_pct": round(dd250, 2) if pd.notna(dd250) else None,
            "zt_pre60": zt_pre60, "zt_launch5": zt_launch5, "zt_wave": zt_wave,
            "peak_ret45_pct": round(pk_ret, 2), "peak_day_off": pk_off, "post_peak_20d_dd_pct": round(post_dd20, 2),
            "old_leaders": old_leaders,
            "n_notices": len(ev["notices"]), "n_flash": len(ev["flash"]), "n_ir_qa": len(ev["ir_qa"]), "n_preann": len(ev["preann"]),
            "events": ev,
        }
        cases_out.append(rec)
        ol_str = "; ".join([f"{o['name']}({o['mcap_yi']}亿,{o['ret_pct']}%)" for o in old_leaders])
        summary_rows.append({
            "code6": c6, "name": nm, "group": tr["group"], "seg": seg, "t0": rec["t0"], "t_end": rec["t_end"],
            "ret_pct": rec["stock_ret_pct"], "track_med_pct": rec["track_med_pct"], "excess_pp": rec["excess_med_pp"],
            "rank": rec["rank_in_track"], "mcap_yi": rec["mcap_t0_yi"], "mcap_rank": rec["mcap_rank"],
            "pre60_pct": rec["pre60_ret_pct"], "dd250_pct": rec["dd250_pct"],
            "zt_pre60": zt_pre60, "zt_launch5": zt_launch5, "zt_wave": zt_wave,
            "peak_day": pk_off, "post_dd20_pct": rec["post_peak_20d_dd_pct"],
            "old_leaders_cmp": ol_str,
            "n_notices": len(ev["notices"]), "n_flash": len(ev["flash"]), "n_preann": len(ev["preann"]),
        })

    with open(OUT_DIR / "forensic_30_cases_raw.json", "w", encoding="utf-8") as f:
        json.dump(cases_out, f, ensure_ascii=False, indent=2)
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "forensic_30_cases_summary.csv", index=False)
    print(f"Extracted {len(cases_out)} cases successfully.")
    for r in summary_rows:
        print(f"{r['code6']} {r['name']} [{r['group']}/{r['seg']}] {r['t0']}..{r['t_end']} | ret={r['ret_pct']}% med={r['track_med_pct']}% exc=+{r['excess_pp']}pp ({r['rank']}) | mc={r['mcap_yi']}亿({r['mcap_rank']}) dd250={r['dd250_pct']}% ztW={r['zt_wave']} | vs {r['old_leaders_cmp']} | ev(N/F/P)={r['n_notices']}/{r['n_flash']}/{r['n_preann']}")

if __name__ == "__main__":
    main()

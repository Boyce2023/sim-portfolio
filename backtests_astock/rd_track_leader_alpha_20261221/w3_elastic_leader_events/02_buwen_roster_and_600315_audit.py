#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: Deep audit of 600315 Shanghai Jahwa + Buwen's 71 Feishu consumer/robotics stocks vs L3 peers."""
from __future__ import annotations
import json, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_data import (
    FLASH_DB, IR_QA_DB, NOTICES_DB, OUT_DIR, PREANN_PATH, ROSTER_PATH,
    board_type, load_daily_panel, load_l3_tracks, load_stock_names, mcap_tier,
)

def query_stock_events(code6: str, name: str, start_dt: str, end_dt: str) -> dict:
    out = {"notices": [], "flash": [], "ir_qa": [], "preann": []}
    with sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT trade_date_avail, pub_datetime_cst, ann_type, title FROM notices "
            "WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "ORDER BY pub_datetime_cst ASC",
            (code6, start_dt, end_dt + " 23:59:59"),
        ).fetchall()
        out["notices"] = [{"avail": r[0], "pub": r[1], "type": r[2], "title": r[3]} for r in rows]

    kw = name.replace("*ST", "").replace("ST", "").strip()
    if len(kw) >= 2:
        with sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True) as con:
            rows = con.execute(
                "SELECT pub_datetime_cst, source, title, content FROM flash_news "
                "WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
                "AND (title LIKE ? OR content LIKE ?) ORDER BY pub_datetime_cst ASC LIMIT 200",
                (start_dt, end_dt + " 23:59:59", f"%{kw}%", f"%{kw}%"),
            ).fetchall()
            out["flash"] = [{"pub": r[0], "src": r[1], "title": r[2] or "", "content": (r[3] or "")[:400]} for r in rows]

    with sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT pub_datetime_cst, title, full_text FROM ir_qa "
            "WHERE sec_code = ? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "ORDER BY pub_datetime_cst ASC LIMIT 30",
            (code6, start_dt, end_dt + " 23:59:59"),
        ).fetchall()
        out["ir_qa"] = [{"pub": r[0], "title": r[1], "snippet": (r[2] or "")[:500]} for r in rows]

    ep = pd.read_parquet(PREANN_PATH)
    ep_sub = ep[(ep["SECURITY_CODE"].astype(str).str.zfill(6) == code6) & (ep["NOTICE_DATE"].astype(str) >= start_dt) & (ep["NOTICE_DATE"].astype(str) <= end_dt)]
    for _, r in ep_sub.sort_values("NOTICE_DATE").iterrows():
        out["preann"].append({
            "notice_date": str(r["NOTICE_DATE"])[:10], "report_date": str(r["REPORT_DATE"])[:10],
            "finance": str(r["PREDICT_FINANCE"]), "type": str(r["PREDICT_TYPE"]),
            "add_low_pct": None if pd.isna(r["ADD_AMP_LOWER"]) else round(float(r["ADD_AMP_LOWER"]), 1),
            "add_high_pct": None if pd.isna(r["ADD_AMP_UPPER"]) else round(float(r["ADD_AMP_UPPER"]), 1),
            "content": str(r["PREDICT_CONTENT"] or "")[:300],
            "reason": str(r["CHANGE_REASON_EXPLAIN"] or "")[:300],
        })
    return out

def audit_600315(adj: pd.DataFrame, mcap: pd.DataFrame, is_zt: pd.DataFrame, names: dict[str, str], beauty_codes: list[str]) -> dict:
    codes = [c for c in beauty_codes if c in adj.columns]
    sub = adj.loc["2024-01-01":"2026-12-18", codes]
    ret30 = sub.shift(-30) / sub - 1.0
    ret60 = sub.shift(-60) / sub - 1.0
    med30 = ret30.median(axis=1)
    med60 = ret60.median(axis=1)
    exc30 = (ret30["600315"] - med30) * 100.0
    exc60 = (ret60["600315"] - med60) * 100.0

    # Find distinct peak excess 30d and 60d windows for 600315
    top_windows = []
    dates = sub.index
    used = []
    for dt in exc30.dropna().sort_values(ascending=False).index:
        if any(abs((dt - u).days) < 45 for u in used):
            continue
        i0 = dates.get_loc(dt)
        i1 = min(len(dates) - 1, i0 + 30)
        i2 = min(len(dates) - 1, i0 + 60)
        r30 = (sub.iloc[i1] / sub.iloc[i0] - 1.0).dropna() * 100
        r60 = (sub.iloc[i2] / sub.iloc[i0] - 1.0).dropna() * 100
        peers_cmp = {}
        for p in ["600315", "603605", "300957", "603983", "003010", "688363", "300896", "002612", "600223"]:
            if p in r30.index:
                peers_cmp[f"{p}_{names.get(p, p)}"] = {
                    "ret30_pct": round(float(r30[p]), 2),
                    "ret60_pct": round(float(r60.get(p, np.nan)), 2) if pd.notna(r60.get(p, np.nan)) else None,
                    "mcap_yi": round(float(mcap.loc[dt, p]), 1) if pd.notna(mcap.loc[dt, p]) else None,
                }
        top_windows.append({
            "t0": dt.strftime("%Y-%m-%d"), "t30": dates[i1].strftime("%Y-%m-%d"), "t60": dates[i2].strftime("%Y-%m-%d"),
            "600315_ret30_pct": round(float(r30["600315"]), 2),
            "track_med30_pct": round(float(r30.median()), 2),
            "exc30_pp": round(float(r30["600315"] - r30.median()), 2),
            "600315_rank30": int((r30 > r30["600315"]).sum() + 1),
            "n_peers": int(len(r30)),
            "600315_ret60_pct": round(float(r60.get("600315", np.nan)), 2),
            "exc60_pp": round(float(r60.get("600315", np.nan) - r60.median()), 2),
            "zt_in_30d": int(is_zt.loc[dt:dates[i1], "600315"].sum()),
            "peers": peers_cmp,
        })
        used.append(dt)
        if len(top_windows) >= 6:
            break

    # Yearly & H1/H2 comparison of 600315 vs beauty peers
    periods = [("2024", "2024-01-02", "2024-12-31"), ("2025", "2025-01-02", "2025-12-31"),
               ("2025H1", "2025-01-02", "2025-06-30"), ("2025H2", "2025-07-01", "2025-12-31"),
               ("2026YTD", "2026-01-02", "2026-12-18")]
    period_stats = {}
    for lbl, s_d, e_d in periods:
        sl = sub.loc[s_d:e_d]
        if len(sl) >= 2:
            pr = (sl.iloc[-1] / sl.iloc[0] - 1.0).dropna() * 100
            period_stats[lbl] = {
                "track_med_pct": round(float(pr.median()), 2),
                "600315_pct": round(float(pr.get("600315", np.nan)), 2),
                "600315_exc_pp": round(float(pr.get("600315", np.nan) - pr.median()), 2),
                "peers": {f"{p}_{names.get(p,p)}": round(float(pr[p]), 2) for p in ["603605", "300957", "603983", "003010", "688363", "300896", "002612", "600223"] if p in pr.index},
            }

    events = query_stock_events("600315", "上海家化", "2024-01-01", "2026-12-18")
    return {"top_windows": top_windows, "period_stats": period_stats, "events": events}


def audit_buwen_roster(adj: pd.DataFrame, mcap: pd.DataFrame, is_zt: pd.DataFrame, names: dict[str, str], top2_df: pd.DataFrame) -> dict:
    with open(ROSTER_PATH, "r", encoding="utf-8") as f:
        rf = json.load(f)

    # Today's Buwen Robotics Top 5 explicitly highlighted by coordinator
    robotics_top5 = ["603119", "603926", "300508", "300461", "603051"]
    top2_2426 = top2_df[top2_df["period"] == "2024_2026"]

    seg_reports = []
    sel_records, unsel_records = [], []
    sub_2426 = adj.loc["2024-01-01":"2026-12-18"]
    sub_2526 = adj.loc["2025-01-01":"2026-12-18"]
    ret30_all = sub_2426.shift(-30) / sub_2426 - 1.0

    for doc_name, d in rf["docs"].items():
        for seg in d.get("reviewed_segments", []):
            l1, sname = seg["l1"], seg["seg"]
            sel_codes = {s["code6"] for s in seg.get("selected_stocks", [])} | {s["code6"] for s in seg.get("header_stocks", [])}
            pool_codes = [c for c in seg.get("l3_pool_codes", []) if c in adj.columns]
            if not pool_codes:
                continue
            r30_seg = ret30_all[pool_codes]
            med30_seg = r30_seg.median(axis=1)
            exc30_seg = (r30_seg.sub(med30_seg, axis=0)) * 100.0
            max_exc30 = exc30_seg.max(axis=0)
            best_dt30 = exc30_seg.idxmax(axis=0)

            seg_rows = []
            for c in pool_codes:
                s25 = sub_2526[c].dropna()
                ret_2526 = float((s25.iloc[-1] / s25.iloc[0] - 1.0) * 100) if len(s25) >= 20 else np.nan
                mc_now = float(mcap[c].dropna().iloc[-1]) if mcap[c].dropna().size else np.nan
                zt_2526 = int(is_zt.loc["2025-01-01":"2026-12-18", c].sum())
                w_hits = top2_2426[(top2_2426["seg"] == sname) & (top2_2426["code6"] == c)]
                rec = {
                    "doc": doc_name, "l1": l1, "seg": sname, "code6": c, "name": names.get(c, c),
                    "is_selected": c in sel_codes, "is_robot_top5": c in robotics_top5,
                    "board": board_type(c), "mcap_now_yi": round(mc_now, 1) if pd.notna(mc_now) else None,
                    "ret_2526_pct": round(ret_2526, 2) if pd.notna(ret_2526) else None,
                    "max_exc30_pp": round(float(max_exc30[c]), 2) if pd.notna(max_exc30[c]) else None,
                    "best_exc30_dt": best_dt30[c].strftime("%Y-%m-%d") if pd.notna(best_dt30[c]) else None,
                    "zt_cnt_2526": zt_2526,
                    "top2_wave_hits": int(len(w_hits)),
                    "new_leader_hits": int((w_hits["leader_type"] == "新弹性龙头逆袭").sum()),
                }
                seg_rows.append(rec)
                (sel_records if rec["is_selected"] else unsel_records).append(rec)
            seg_reports.append({
                "l1": l1, "seg": sname, "n_pool": len(pool_codes),
                "n_sel": sum(1 for r in seg_rows if r["is_selected"]),
                "rows": sorted(seg_rows, key=lambda x: -(x["max_exc30_pp"] or -999)),
            })

    sel_df, unsel_df = pd.DataFrame(sel_records), pd.DataFrame(unsel_records)
    cmp = {}
    for label, sub_s, sub_u in [
        ("ALL_21_SEGMENTS", sel_df, unsel_df),
        ("ROBOTICS_8_SEGMENTS", sel_df[sel_df["l1"].str.contains("机器人")], unsel_df[unsel_df["l1"].str.contains("机器人")]),
        ("CONSUMER_13_SEGMENTS", sel_df[~sel_df["l1"].str.contains("机器人")], unsel_df[~unsel_df["l1"].str.contains("机器人")]),
    ]:
        cmp[label] = {
            "sel_n": int(len(sub_s)), "unsel_n": int(len(sub_u)),
            "sel_med_ret2526_pct": round(float(sub_s["ret_2526_pct"].median()), 2),
            "unsel_med_ret2526_pct": round(float(sub_u["ret_2526_pct"].median()), 2),
            "sel_med_max_exc30_pp": round(float(sub_s["max_exc30_pp"].median()), 2),
            "unsel_med_max_exc30_pp": round(float(sub_u["max_exc30_pp"].median()), 2),
            "sel_med_zt2526": round(float(sub_s["zt_cnt_2526"].median()), 1),
            "unsel_med_zt2526": round(float(sub_u["zt_cnt_2526"].median()), 1),
            "sel_top2_hit_rate_pct": round(float((sub_s["top2_wave_hits"] >= 1).mean() * 100), 1),
            "unsel_top2_hit_rate_pct": round(float((sub_u["top2_wave_hits"] >= 1).mean() * 100), 1),
            "sel_med_mcap_yi": round(float(sub_s["mcap_now_yi"].median()), 1),
            "unsel_med_mcap_yi": round(float(sub_u["mcap_now_yi"].median()), 1),
        }

    # Detailed events for Robotics Top 5 + key Buwen consumer/robot elastic stars
    focus_codes = [
        ("603119", "浙江荣泰"), ("603926", "铁流股份"), ("300508", "维宏股份"),
        ("300461", "田中精机"), ("603051", "鹿山新材"), ("603667", "五洲新春"),
        ("605488", "福莱新材"), ("688585", "上纬新材"), ("688611", "杭州柯林"),
        ("603179", "新泉股份"), ("003010", "若羽臣"), ("603983", "丸美生物"),
        ("601579", "会稽山"), ("605179", "一鸣食品"), ("300972", "万辰集团"),
        ("601086", "国芳集团"), ("605338", "巴比食品"),
    ]
    all_rec_map = {r["code6"]: r for r in sel_records + unsel_records}
    focus_details = {}
    for c6, nm in focus_codes:
        rec = all_rec_map.get(c6, {})
        bdt = rec.get("best_exc30_dt") or "2025-06-01"
        s_dt = (pd.Timestamp(bdt) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        e_dt = (pd.Timestamp(bdt) + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        ev = query_stock_events(c6, nm, s_dt, e_dt)
        focus_details[f"{c6}_{nm}"] = {"metrics": rec, "window": [s_dt, e_dt], "n_notices": len(ev["notices"]), "n_flash": len(ev["flash"]), "n_preann": len(ev["preann"]), "events": ev}

    pd.DataFrame(sel_records + unsel_records).to_csv(OUT_DIR / "buwen_roster_vs_peers.csv", index=False)
    return {"comparison": cmp, "focus_details": focus_details, "seg_reports": seg_reports}

def main():
    tracks, _ = load_l3_tracks()
    names = load_stock_names()
    top2_df = pd.read_csv(OUT_DIR / "top2_elastic_leaders.csv", dtype={"code6": str})
    top2_df["code6"] = top2_df["code6"].str.zfill(6)

    with open(ROSTER_PATH, "r", encoding="utf-8") as f:
        rf = json.load(f)
    codes = {"600315", "603605", "300957", "603983", "003010", "688363", "300896", "002612", "600223"}
    for d in rf["docs"].values():
        for seg in d.get("reviewed_segments", []):
            codes.update(seg.get("l3_pool_codes", []))
            for s in seg.get("selected_stocks", []) + seg.get("header_stocks", []):
                codes.add(s["code6"])
    beauty_track = [t for t in tracks if t["seg"] == "美妆护肤与个护消费"][0]
    codes.update(beauty_track["codes"])

    df = load_daily_panel(codes, start_date="2023-06-01").drop_duplicates(["date", "code6"], keep="last")
    adj = df.pivot(index="date", columns="code6", values="adj_close").sort_index()
    cls = df.pivot(index="date", columns="code6", values="close").sort_index()
    osh = df.pivot(index="date", columns="code6", values="oshare").sort_index()
    mcap = (cls * osh) / 1e8
    ret1 = adj.pct_change(fill_method=None)
    lim_thr = pd.Series({c: (0.195 if board_type(c) == "20cm" else (0.295 if board_type(c) == "30cm_BJ" else 0.095)) for c in adj.columns})
    is_zt = ret1.ge(lim_thr, axis=1)

    res_600315 = audit_600315(adj, mcap, is_zt, names, beauty_track["codes"])
    res_roster = audit_buwen_roster(adj, mcap, is_zt, names, top2_df)

    with open(OUT_DIR / "audit_600315_full.json", "w", encoding="utf-8") as f:
        json.dump(res_600315, f, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "audit_buwen_roster_full.json", "w", encoding="utf-8") as f:
        json.dump(res_roster, f, ensure_ascii=False, indent=2)

    print("=== 600315 TOP WINDOWS ===")
    for w in res_600315["top_windows"][:4]:
        print(w["t0"], "->", w["t30"], f"600315={w['600315_ret30_pct']}% med={w['track_med30_pct']}% exc={w['exc30_pp']}pp rk={w['600315_rank30']}/{w['n_peers']} zt={w['zt_in_30d']}")
    print("=== 600315 PERIODS ===")
    print(json.dumps(res_600315["period_stats"], ensure_ascii=False, indent=2))
    print("=== 600315 PREANN ===")
    print(json.dumps(res_600315["events"]["preann"], ensure_ascii=False, indent=2))
    print("=== BUWEN ROSTER COMPARISON ===")
    print(json.dumps(res_roster["comparison"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

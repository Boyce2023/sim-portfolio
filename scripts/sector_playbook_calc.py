#!/opt/homebrew/bin/python3.13
"""全A股32行业210细分「10源本地库融合 + RD064波段核心前5」计算器 v4（零yfinance）。
融合：知识星球(深度+活跃+催化纯度减风险+升温) + 开盘啦(倒U正宗度) + 同花顺精准概念 + 主营营收 + 券商研报 + 龙虎榜机构 + RD064 Wave-Elo(miss<2) + 3d快启动防120d透支 + 换手<=10%。
"""
import json, os, urllib.request
from collections import Counter, defaultdict
from datetime import datetime
import pandas as pd, numpy as np

_L3_LATEST = "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
SSOT_L3 = _L3_LATEST if os.path.exists(_L3_LATEST) else "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261214.json"
MASTER_PATH = "sim-portfolio/data/mainline_master/all_a_mainline_live_master.json"
PIT_PATH = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PATH = "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
BRK_PATH = "sim-portfolio/data/a_broker_reports_5y_pit.parquet"
LHB_PATH = "sim-portfolio/data/clean_lhb_5y.parquet"
KPL_PATH = "sim-portfolio/data/kpl_plates_5y_2021_2026_complete.jsonl"
THS_SNAP = "sim-portfolio/data/a_concept_live_snapshot_20261127.parquet"
OUT_JSON = "sim-portfolio/data/sector_playbook_v3_rd064.json"

GROUP_NODES = {
    "科技": ("PRQ8wNlN5inBKbktaOIcmgdwnTN", "CQS1dMBh5oEflixEy6ycC52Inub"),
    "高端制造": ("GLn6wYEKUiscyXkaBL1c6Asfnk2", "SQsHdt21XofLSOxuk0JcI9lonnf"),
    "能源": ("JRiLw86UiiOtxWkvahvc71Tjnrc", "MqLad65v5ob6UfxXEpmc2IEvnre"),
    "有色": ("ZJzIwhocjiNvjKkg08xcHEPAnok", "TGzOdXngBoSoUoxM28xcpvdSn3c"),
    "医疗": ("C5ScwcfQuijLFdkyzcvcSWz3nbc", "XmhfdLZS6oaWuUxD3J8cdWAdnEe"),
    "消费": ("AvGTwBIkYitbF6kHxwycrogVnPh", "PO3odwENSoRqqMxqC7xcOCJ3nqg"),
    "中国宏观": ("JnlXwwlAiiAxiikQz58cXfTanEc", "Z5EVdeTJXolpbxxQjG7cFuEZnLe"),
}

def fmt_name(c6, name):
    nm = (name or "").replace("-W", "").replace("-U", "").strip()
    if c6.startswith(("300", "301", "688", "689")): return f"{nm}{c6[:3]}"
    if c6.startswith(("920", "83", "87", "43")): return f"{nm}北"
    return nm

def fetch_tx_quotes(codes):
    out = {}
    for i in range(0, len(codes), 60):
        batch = codes[i:i+60]
        qs = [("bj" if c.startswith(("8","4","920")) else ("sh" if c.startswith(("6","9")) else "sz")) + c for c in batch]
        try:
            txt = urllib.request.urlopen("http://qt.gtimg.cn/q=" + ",".join(qs), timeout=12).read().decode("gbk", errors="ignore")
        except Exception:
            continue
        for line in txt.strip().split("\n"):
            if "=" not in line: continue
            p = line.split("=")[1].strip('";').split("~")
            if len(p) < 46: continue
            try:
                out[p[2]] = {"name": p[1], "price": float(p[3] or 0), "chg": float(p[32] or 0), "mcap": float(p[45] or 0)}
            except Exception:
                pass
    return out

def detect_rd064_waves(sec_ret_s, mkt_ret_s, gain_th=0.09, ex_th=0.04, lookback=10, close_dd=-0.068, stale_days=10, merge_gap=2, min_span=5):
    dfw = pd.DataFrame({"sr": sec_ret_s, "mr": mkt_ret_s}).dropna()
    if len(dfw) < 30: return [], None
    dates = list(dfw.index)
    sec_nav = (1.0 + dfw["sr"].values).cumprod()
    mkt_nav = (1.0 + dfw["mr"].values).cumprod()
    ex_nav = sec_nav / mkt_nav
    raw, in_wave, start_i, peak_i, peak_nav, last_end_i = [], False, 0, 0, 0.0, 0
    for i in range(lookback, len(dates)):
        if not in_wave:
            lo_bound = max(last_end_i, i - lookback)
            if lo_bound >= i: continue
            lo_sec = lo_bound + int(np.argmin(sec_nav[lo_bound:i + 1]))
            lo_ex = lo_bound + int(np.argmin(ex_nav[lo_bound:i + 1]))
            lo_i = max(lo_sec, lo_ex)
            gain = sec_nav[i] / sec_nav[lo_i] - 1.0
            mkt_gain = mkt_nav[i] / mkt_nav[lo_i] - 1.0
            if gain >= gain_th and (gain - mkt_gain) >= ex_th:
                in_wave, start_i, peak_i, peak_nav = True, lo_i, i, sec_nav[i]
        else:
            if sec_nav[i] > peak_nav: peak_nav, peak_i = sec_nav[i], i
            if (sec_nav[i] / peak_nav - 1.0) <= close_dd or (i - peak_i) >= stale_days:
                if (peak_i - start_i) >= min_span:
                    raw.append({"start_i": start_i, "peak_i": peak_i, "end_i": peak_i, "confirm_i": i, "active": False})
                last_end_i = i
                in_wave = False
    if in_wave and ((len(dates) - 1 - start_i) >= min_span or (sec_nav[peak_i] / sec_nav[start_i] - 1.0) >= gain_th):
        raw.append({"start_i": start_i, "peak_i": peak_i, "end_i": len(dates) - 1, "confirm_i": len(dates) - 1, "active": True})
    merged = []
    for w in raw:
        if merged and (w["start_i"] - merged[-1]["confirm_i"]) <= merge_gap:
            prev = merged[-1]
            prev["confirm_i"] = w["confirm_i"]
            prev["end_i"] = w["end_i"]
            sub_nav = sec_nav[prev["start_i"]:prev["confirm_i"] + 1]
            prev["peak_i"] = prev["start_i"] + int(np.argmax(sub_nav))
            if w["active"]: prev["active"] = True
            else: prev["end_i"] = prev["peak_i"]
        else:
            merged.append(dict(w))
    waves_out, act_out = [], None
    for w in merged:
        s_i, p_i, e_i = w["start_i"], w["peak_i"], w["end_i"]
        end_mark = e_i if w["active"] else p_i
        obj = {
            "start_date": dates[s_i], "peak_date": dates[p_i], "confirm_end": dates[w["confirm_i"]],
            "eval_end": dates[end_mark],
            "gain_pct": round((sec_nav[p_i] / sec_nav[s_i] - 1.0) * 100.0, 1),
            "now_pct": round((sec_nav[e_i] / sec_nav[s_i] - 1.0) * 100.0, 1),
            "active": bool(w["active"]),
        }
        if obj["active"]: act_out = obj
        else: waves_out.append(obj)
    return waves_out, act_out

def zscore(s):
    std = s.std(ddof=0)
    return (s - s.mean()) / std if std > 1e-8 else pd.Series(0.0, index=s.index)

def pct_rk(s):
    return s.rank(pct=True) if len(s) > 1 else pd.Series(0.5, index=s.index)

def compute_wave_elo(wave_rets_df):
    codes = list(wave_rets_df.columns)
    elo = {c: 1000.0 for c in codes}
    miss = {c: 0 for c in codes}
    lead_cnt = {c: 0 for c in codes}
    for _, row in wave_rets_df.iterrows():
        valid = row.dropna()
        if len(valid) < 3: continue
        for c, p in valid.rank(pct=True).items():
            if p >= 0.80:
                elo[c] += 60.0 * (p - 0.5); miss[c] = 0; lead_cnt[c] += 1
            elif p >= 0.50:
                elo[c] += 30.0 * (p - 0.5); miss[c] = 0
            else:
                miss[c] += 1
                decay = 0.85 if miss[c] == 1 else (0.65 if miss[c] == 2 else 0.40)
                elo[c] = 1000.0 + (elo[c] - 1000.0) * decay - 20.0 * (0.5 - p)
    return elo, miss, lead_cnt

def load_10src_features(codes_set):
    """加载知识星球(深度/30d活跃/催化纯度/风险/升温)+券商研报+龙虎榜机构+开盘啦倒U+同花顺精确概念。"""
    zp = pd.read_parquet(ZSXQ_PATH, columns=["date", "is_recap", "is_empty_or_ad", "is_minutes",
                                             "is_broker_report", "is_price_hike", "is_order_cat",
                                             "is_stock_risk", "clean_tickers"])
    zp = zp[(zp["date"] >= "2026-01-01") & (~zp["is_recap"].fillna(False)) & (~zp["is_empty_or_ad"].fillna(False))]
    c_yr, c_6m, c_30, c_cat30, c_cat6m, c_risk30 = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    for r in zp.itertuples(index=False):
        ts = r.clean_tickers or ""
        if not ts: continue
        tks = set(x.strip()[:6] for x in ts.split(",") if len(x.strip()) >= 6)
        dt = r.date or ""
        is6m, is30 = dt >= "2026-06-01", dt >= "2026-11-14"
        cat_w = (1.5 if r.is_minutes else 0.0) + (1.2 if r.is_broker_report else 0.0) + (1.5 if r.is_order_cat else 0.0) + (1.5 if r.is_price_hike else 0.0)
        is_rk = bool(r.is_stock_risk)
        for c in tks:
            if c not in codes_set: continue
            c_yr[c] += 1
            if is6m: c_6m[c] += 1; c_cat6m[c] += cat_w
            if is30:
                c_30[c] += 1; c_cat30[c] += cat_w
                if is_rk: c_risk30[c] += 1

    # 券商研报(近6个月)
    brk = pd.read_parquet(BRK_PATH, columns=["publish_date", "code"])
    brk = brk[brk["publish_date"] >= "2026-06-01"]
    brk_c = Counter(brk["code"].astype(str).str.slice(0, 6))

    # 龙虎榜机构近60天净买
    lhb = pd.read_parquet(LHB_PATH, columns=["date", "stock_code", "OPERATEDEPT_NAME", "NET"])
    lhb = lhb[(lhb["date"] >= "2026-09-14") & lhb["OPERATEDEPT_NAME"].fillna("").str.contains("机构专用")]
    lhb_inst = lhb.groupby(lhb["stock_code"].astype(str).str.slice(0, 6))["NET"].sum().to_dict()

    # 开盘啦近180天出勤次数（实证倒U型：1至5次正宗加分，>=6次连板过热不加分）
    kpl_c = Counter()
    with open(KPL_PATH) as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("date", "") < "2026-06-01": continue
            seen_day = set()
            for pl in obj.get("plates", []):
                for st in pl.get("stocks", []):
                    if st:
                        c = str(st[0])[:6]
                        if c in codes_set and c not in seen_day:
                            kpl_c[c] += 1; seen_day.add(c)

    # 同花顺精确概念
    ths = pd.read_parquet(THS_SNAP, columns=["code", "is_precise"])
    ths_p = set(ths[ths["is_precise"].fillna(False)]["code"].astype(str).str.slice(0, 6))

    out = {}
    for c in codes_set:
        r30 = c_30[c]
        b_mon = max(c_6m[c] - r30, 0) / 5.4
        surge = min((r30 + 0.5) / (b_mon + 1.5), 6.0) if r30 >= 3 else 0.0
        cat_pur = (c_cat30[c] + 0.35 * c_cat6m[c]) / (1.0 + 0.3 * c_risk30[c])
        kc = kpl_c[c]
        kpl_u = 1.0 if 2 <= kc <= 5 else (0.5 if kc == 1 else (0.2 if 6 <= kc <= 9 else 0.0))
        out[c] = {
            "z_yr": c_yr[c], "z_6m": c_6m[c], "z_r30": r30,
            "z_surge": round(surge, 2), "z_cat": round(cat_pur, 2), "z_risk": c_risk30[c],
            "brk_6m": brk_c[c], "lhb_inst": round(float(lhb_inst.get(c, 0)) / 1e8, 2),
            "kpl_180": kc, "kpl_u": kpl_u, "ths_p": 1.0 if c in ths_p else 0.0,
        }
    return out

def run_calc():
    ssot = json.load(open(SSOT_L3))
    m = json.load(open(MASTER_PATH))
    stocks = {k[:6]: v for k, v in m["stocks"].items() if not v.get("is_st")}

    all_codes = sorted({c for segs in ssot["l1_segments"].values() for s in segs for c in s["codes"]})
    tx = fetch_tx_quotes(all_codes)
    f10 = load_10src_features(set(all_codes))

    pit = pd.read_parquet(PIT_PATH, columns=["date", "code6", "is_st", "listed_days", "ret", "close",
                                             "amt_20d_mean", "turn_20d_mean", "float_mv_yi"])
    pit = pit[pit["date"] >= "2024-01-01"].copy()
    mkt_ret_s = pit[~pit["is_st"].fillna(False)].groupby("date")["ret"].mean()

    df = pit[pit["code6"].isin(all_codes)].sort_values(["code6", "date"]).copy()
    today_str = datetime.now().strftime("%Y-%m-%d")
    t_ret_rows = [{"date": today_str, "code6": c, "close": tx[c]["price"], "ret": tx[c]["chg"] / 100.0}
                  for c in all_codes if c in tx and tx[c]["price"] > 0]
    tdf = pd.DataFrame(t_ret_rows)
    if len(tdf): mkt_ret_s.loc[today_str] = float(tdf["ret"].mean())

    piv_c = pd.concat([df[["date", "code6", "close"]], tdf[["date", "code6", "close"]]], ignore_index=True).pivot_table(index="date", columns="code6", values="close").sort_index()
    piv_ret = pd.concat([df[["date", "code6", "ret"]], tdf[["date", "code6", "ret"]]], ignore_index=True).pivot_table(index="date", columns="code6", values="ret").sort_index()
    piv_r3 = (piv_c / piv_c.shift(3) - 1.0) * 100.0
    piv_r120 = (piv_c / piv_c.shift(120) - 1.0) * 100.0

    snap = {}
    for c, grp in df.groupby("code6", sort=False):
        s = grp.sort_values("date")
        last = s.iloc[-1]
        if pd.notna(last["listed_days"]) and int(last["listed_days"]) < 60: continue
        if len(s) < 40 or c not in tx or tx[c]["mcap"] <= 0: continue
        fx = f10.get(c, {})
        snap[c] = {
            "name": stocks.get(c, {}).get("name") or tx[c]["name"],
            "mcap": int(round(tx[c]["mcap"])),
            "float_mv": float(last["float_mv_yi"]) if pd.notna(last["float_mv_yi"]) else float(tx[c]["mcap"]),
            "avg20": round(float(last["amt_20d_mean"] or 0), 1),
            "turn20": round(float(last["turn_20d_mean"] or 1.0), 2),
            "r3": float(piv_r3[c].iloc[-1]) if c in piv_r3.columns and pd.notna(piv_r3[c].iloc[-1]) else 0.0,
            "r120": float(piv_r120[c].iloc[-1]) if c in piv_r120.columns and pd.notna(piv_r120[c].iloc[-1]) else 0.0,
            **fx,
        }

    out = {"as_of": datetime.now().strftime("%Y-%m-%d %H:%M CST"), "version": "v4_10source_rd064", "groups": []}
    for gname, l1_list in ssot["groups"].items():
        gnode, gdoc = GROUP_NODES[gname]
        g_obj = {"group_name": gname, "node_token": gnode, "obj_token": gdoc, "industries": []}
        for l1 in l1_list:
            segs = ssot["l1_segments"].get(l1, [])
            l1_codes = sorted({c for s in segs for c in s["codes"] if c in snap and c in piv_ret.columns})
            if len(l1_codes) < 5: continue
            sec_ret_s = piv_ret[l1_codes].mean(axis=1)
            waves, active_w = detect_rd064_waves(sec_ret_s, mkt_ret_s, gain_th=0.09, ex_th=0.035)
            if len(waves) + (1 if active_w else 0) < 3:
                waves, active_w = detect_rd064_waves(sec_ret_s, mkt_ret_s, gain_th=0.06, ex_th=0.02)
            all_waves = waves + ([active_w] if active_w else [])
            for wi in range(len(all_waves) - 1):
                assert all_waves[wi + 1]["start_date"] >= all_waves[wi]["confirm_end"], f"Wave overlap in {l1}: {all_waves[wi]} vs {all_waves[wi+1]}"
            w_recs = [(piv_c.loc[w["eval_end"], l1_codes] / piv_c.loc[w["start_date"], l1_codes] - 1.0) * 100.0
                      for w in all_waves if w["start_date"] in piv_c.index and w["eval_end"] in piv_c.index]
            w_df = pd.DataFrame(w_recs)

            def rank_pool(pool_codes, biz_notes=None):
                biz_notes = biz_notes or {}
                cs = [c for c in pool_codes if c in snap and c in w_df.columns]
                if not cs: return pd.DataFrame()
                sub_w = w_df[cs]
                elo_map, miss_map, lead_map = compute_wave_elo(sub_w)
                wa, w3, w1 = sub_w.mean(axis=0), sub_w.tail(min(3, len(sub_w))).mean(axis=0), sub_w.tail(1).mean(axis=0)
                sec_r120 = np.nanmedian([snap[c]["r120"] for c in cs])
                rows = []
                for c in cs:
                    st = snap[c]
                    if pd.isna(wa[c]) or pd.isna(w3[c]): continue
                    w1v = float(w1[c]) if pd.notna(w1[c]) else float(w3[c])
                    rows.append({
                        "code6": c, "disp": fmt_name(c, st["name"]), "mcap": st["mcap"],
                        "float_mv": st["float_mv"], "avg20": st["avg20"], "turn20": st["turn20"],
                        "r3": st["r3"], "rel_r120": st["r120"] - sec_r120,
                        "z_yr": st["z_yr"], "z_6m": st["z_6m"], "z_r30": st["z_r30"],
                        "z_surge": st["z_surge"], "z_cat": st["z_cat"], "z_risk": st["z_risk"],
                        "brk_6m": st["brk_6m"], "lhb_inst": st["lhb_inst"], "kpl_u": st["kpl_u"], "ths_p": st["ths_p"],
                        "elo": round(elo_map[c], 1), "miss": int(miss_map[c]), "leads": int(lead_map[c]),
                        "wa": round(float(wa[c]), 1), "w3": round(float(w3[c]), 1), "w1": round(w1v, 1),
                        "biz": biz_notes.get(c, ""),
                    })
                if not rows: return pd.DataFrame()
                vdf = pd.DataFrame(rows)
                vdf["rk_all"] = vdf["wa"].rank(ascending=False, method="min").astype(int)
                vdf["rk_3"] = vdf["w3"].rank(ascending=False, method="min").astype(int)
                vdf["rk_1"] = vdf["w1"].rank(ascending=False, method="min").astype(int)
                # 10源复合共识分(G5 PurityFirst 实证修复版：不再惩罚常年高频真龙头!)
                p_depth = np.clip(pct_rk(np.log1p(vdf["z_yr"])), 0.25, 0.85)
                p_act = pct_rk(np.log1p(vdf["z_r30"]))
                p_cat = pct_rk(np.log1p(vdf["z_cat"]))
                p_surge = pct_rk(np.log1p(vdf["z_surge"]))
                p_brk = pct_rk(np.log1p(vdf["brk_6m"]))
                p_lhb = np.where(vdf["lhb_inst"] > 0.3, 0.85, np.where(vdf["lhb_inst"] < -0.5, 0.20, 0.50))
                risk_pen = np.minimum(vdf["z_risk"] * 0.12, 0.45)
                cons10 = 0.22 * p_depth + 0.14 * p_act + 0.30 * p_cat + 0.12 * p_surge + 0.10 * p_brk + 0.06 * p_lhb + 0.06 * vdf["kpl_u"] - risk_pen
                vdf["cons10"] = cons10.round(3)
                # 最终融合：RD064 Wave-Elo 35% + 10源机构与盘面共识 35% + 3d快启动与温和防120d透支 30% - 换手>10% - miss>=2
                z_elo = zscore(vdf["elo"])
                z_cons = zscore(vdf["cons10"])
                z_fast = 0.65 * zscore(vdf["r3"]) - 0.35 * zscore(vdf["rel_r120"])
                overheat = np.where(vdf["turn20"] > 10.0, 0.30, 0.0)
                miss_pen = np.where(vdf["miss"] >= 2, 2.5, 0.0)
                vdf["score"] = 0.35 * z_elo + 0.35 * z_cons + 0.30 * z_fast - overheat - miss_pen
                return vdf

            l1_biz = {}
            for s in segs:
                for ck, bv in (s.get("biz_notes") or {}).items():
                    if ck not in l1_biz and bv: l1_biz[ck] = bv
            l1_df = rank_pool(l1_codes, l1_biz)
            mid = l1_df[(l1_df["miss"] < 2) & (l1_df["avg20"] >= 2.0) & (l1_df["float_mv"] >= 35) & (l1_df["float_mv"] <= 320)].copy()
            if len(mid) < 5: mid = l1_df[(l1_df["miss"] < 2) & (l1_df["avg20"] >= 1.5)].copy()
            if len(mid) < 5: mid = l1_df.copy()
            top5 = mid.sort_values("score", ascending=False).head(5).to_dict("records")
            top5_c = {x["code6"] for x in top5}
            liq_df = l1_df[l1_df["avg20"] >= 1.5].copy()
            if len(liq_df) < 3: liq_df = l1_df.copy()
            latest_dragons = liq_df.sort_values(["rk_1", "w1"], ascending=[True, False]).head(3).to_dict("records")
            wh = l1_df[(l1_df["float_mv"] >= 300) & (l1_df["miss"] < 2) & (~l1_df["code6"].isin(top5_c))].sort_values("score", ascending=False).head(2).to_dict("records")

            segs_out = []
            for s in segs:
                sdf = rank_pool(s["codes"], s.get("biz_notes") or {})
                if len(sdf) == 0: continue
                # 必留最新1波龙1/龙2 + 近3波前2 + 历次前2 + 10源共识前1 + 综合前5，每细分最多8只
                must = set(sdf[(sdf["rk_all"] <= 2) | (sdf["rk_3"] <= 2) | (sdf["rk_1"] <= 2)]["code6"])
                must.add(sdf.sort_values("cons10", ascending=False).iloc[0]["code6"])
                sdf_s = sdf.sort_values("score", ascending=False)
                chosen, seen = [], set()
                # 先锁最新1波龙1/龙2不遗漏
                for _, rw in sdf[sdf["rk_1"] <= 2].sort_values(["rk_1", "w1"], ascending=[True, False]).iterrows():
                    if rw["code6"] not in seen and len(chosen) < 2:
                        chosen.append(rw.to_dict()); seen.add(rw["code6"])
                for _, rw in sdf_s.iterrows():
                    if rw["code6"] in seen: continue
                    if len(chosen) < 8 and (len(chosen) < 6 or rw["code6"] in must or len(sdf_s) <= 8):
                        chosen.append(rw.to_dict()); seen.add(rw["code6"])
                if len(chosen) < min(8, len(sdf_s)):
                    for _, rw in sdf_s.iterrows():
                        if rw["code6"] not in seen and len(chosen) < min(8, len(sdf_s)):
                            chosen.append(rw.to_dict()); seen.add(rw["code6"])
                # 最新1波龙1/龙2置顶，其余按综合分降序
                chosen.sort(key=lambda x: (0 if x["rk_1"] == 1 else (1 if x["rk_1"] == 2 else 2), -x["score"]))
                for x in chosen:
                    tags = []
                    if x["rk_1"] == 1: tags.append(f"最新波龙1({x['w1']:+.0f}%)")
                    elif x["rk_1"] == 2: tags.append(f"最新波龙2({x['w1']:+.0f}%)")
                    if x["biz"]: tags.append(x["biz"])
                    if x["miss"] >= 2: tags.append(f"连续{x['miss']}波掉队")
                    elif x["rk_all"] <= 2 and x["rk_3"] <= 2 and x["rk_1"] <= 2: tags.append("三波全前2")
                    elif x["z_r30"] >= 15 and x["z_cat"] >= 10: tags.append("机构强催化")
                    elif x["z_surge"] >= 1.8 and x["z_r30"] >= 6: tags.append("星球升温")
                    if x["avg20"] < 2.0: tags.append(f"均量{x['avg20']:.1f}亿")
                    x["note"] = "｜".join(tags[:2])
                segs_out.append({"seg_name": s["seg"], "stocks": chosen})

            def _fmt_w(w):
                pct = w["now_pct"] if w["active"] else w["gain_pct"]
                s = w["start_date"][2:].replace("-", "/")
                if w["active"]:
                    return f"{s}至今({pct:+.0f}%)"
                return f"{s}至{w['peak_date'][5:].replace('-', '/')}({pct:+.0f}%)"
            last_w_label = _fmt_w(all_waves[-1]) if all_waves else ""
            g_obj["industries"].append({
                "l1": l1, "waves_n": len(all_waves),
                "rec3_waves": [_fmt_w(w) for w in all_waves[-3:]],
                "latest_wave_label": last_w_label,
                "active_wave": f"{active_w['start_date'][5:].replace('-','/')}起({active_w['now_pct']:+.0f}%进行中)" if active_w else "",
                "latest_dragons": latest_dragons,
                "top5": top5, "whitehorse2": wh, "segments": segs_out,
            })
        out["groups"].append(g_obj)

    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    tot_l1 = sum(len(g["industries"]) for g in out["groups"])
    tot_seg = sum(len(i["segments"]) for g in out["groups"] for i in g["industries"])
    print(f"SAVED {OUT_JSON}: 7 groups, {tot_l1} L1, {tot_seg} L3 segments (v4 10-source + RD064)")
    for g in out["groups"]:
        print(f"\n[{g['group_name']}]")
        for ind in g["industries"]:
            t5 = "、".join(f"{x['disp']}({x['mcap']}亿)" for x in ind["top5"])
            wh = "、".join(f"{x['disp']}({x['mcap']}亿)" for x in ind["whitehorse2"])
            print(f"  {ind['l1']} ({len(ind['segments'])}细分): 前5={t5}" + (f" | 大白马={wh}" if wh else ""))

if __name__ == "__main__":
    run_calc()

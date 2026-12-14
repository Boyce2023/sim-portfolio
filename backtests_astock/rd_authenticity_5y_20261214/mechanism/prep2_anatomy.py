#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Analyze Top30 winners vs Top30 losers anatomy + 000030 vs 603370/603667 historical frequency."""
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_authenticity_5y_20261214/mechanism"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

def analyze_ledgers() -> dict:
    ledgers = pickle.load(open(OUT / "baseline_ledgers.pkl", "rb"))
    kb = json.load(open(SIM / "data/stock_subsector_kb.json"))["stocks"]
    all_codes = sorted({str(c).zfill(6) for df in ledgers.values() for c in df["c6"].unique()})
    sfc = pq.read_table(SFC_PQ, columns=[
        "date", "code6", "float_mv_yi", "real_free_mcap_yi", "turn_pct", "amt_yi",
        "fund_cnt_strict_pit", "fund_hold_pct_float", "ret_20d", "streak", "lhb_inst_net_yi", "lhb_youzi_net_yi"
    ], filters=[("code6", "in", all_codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"])
    # Shift by 1 trading day per stock to get strictly T-1 (pre-buy) features
    for col in ["float_mv_yi", "real_free_mcap_yi", "turn_pct", "amt_yi", "fund_cnt_strict_pit",
                "fund_hold_pct_float", "ret_20d", "streak", "lhb_inst_net_yi", "lhb_youzi_net_yi"]:
        sfc[f"t1_{col}"] = sfc.groupby("code6")[col].shift(1)
    sfc_lu = sfc.set_index(["date", "code6"])[[c for c in sfc.columns if c.startswith("t1_")]]

    br = pd.read_parquet(SIM / "data/a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name"])
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
    br = br[br["c6"].isin(all_codes)].copy()
    br["pd"] = pd.to_datetime(br["publish_date"].astype(str).str[:10], errors="coerce")
    br_by_c6 = {c: g[["pd", "org_name"]].dropna() for c, g in br.groupby("c6", sort=False)}

    summary, top_rows = {}, []
    for st in ("1to2", "2to3", "3to4", "4to5", "20cm_L4", "20cm_L2", "20cm_L1"):
        df = ledgers[st].copy()
        df["dt"] = df["dt"].astype(str).str[:10]
        df["c6"] = df["c6"].astype(str).str.zfill(6)
        df = df.merge(sfc_lu.reset_index(), left_on=["dt", "c6"], right_on=["date", "code6"], how="left")
        b180 = []
        for dt_s, c6 in zip(df["dt"], df["c6"]):
            g = br_by_c6.get(c6)
            if g is None or g.empty:
                b180.append(0)
            else:
                t_dt = pd.Timestamp(dt_s)
                sub_g = g[(g["pd"] < t_dt) & (g["pd"] >= t_dt - pd.Timedelta(days=180))]
                b180.append(int(sub_g["org_name"].nunique()))
        df["brok_orgs_180d"] = b180
        df["kb_tier"] = [kb.get(c, {}).get("market_core_tier", "NOT_IN_KB") for c in df["c6"]]
        r = df["net_ret_080"].to_numpy(float)
        log_r = np.log1p(np.clip(r, -0.99, None))
        tot_log = float(log_r.sum())
        sr = np.sort(r)
        top5_sh = float(np.log1p(sr[-5:]).sum() / tot_log) if tot_log > 0 and len(r) >= 5 else np.nan
        top10_sh = float(np.log1p(sr[-10:]).sum() / tot_log) if tot_log > 0 and len(r) >= 10 else np.nan
        top30_sh = float(np.log1p(sr[-30:]).sum() / tot_log) if tot_log > 0 and len(r) >= 30 else np.nan
        w30 = df.nlargest(30, "net_ret_080")
        l30 = df.nsmallest(30, "net_ret_080")
        summary[st] = {
            "n": len(df), "nav80x": round(float(np.prod(1.0 + r)), 3),
            "avg80_pct": round(float(r.mean() * 100), 2), "wr80_pct": round(float((r > 0).mean() * 100), 1),
            "ex5_nav80x": round(float(np.prod(1.0 + sr[:-5])), 3) if len(sr) > 5 else 1.0,
            "ex10_nav80x": round(float(np.prod(1.0 + sr[:-10])), 3) if len(sr) > 10 else 1.0,
            "top5_log_share": round(top5_sh, 3) if np.isfinite(top5_sh) else None,
            "top10_log_share": round(top10_sh, 3) if np.isfinite(top10_sh) else None,
            "top30_log_share": round(top30_sh, 3) if np.isfinite(top30_sh) else None,
            "all_med_mcap": round(float(df["t1_float_mv_yi"].median()), 1),
            "w30_med_mcap": round(float(w30["t1_float_mv_yi"].median()), 1),
            "l30_med_mcap": round(float(l30["t1_float_mv_yi"].median()), 1),
            "all_zero_fund_pct": round(float((df["t1_fund_cnt_strict_pit"].fillna(0) == 0).mean() * 100), 1),
            "w30_zero_fund_pct": round(float((w30["t1_fund_cnt_strict_pit"].fillna(0) == 0).mean() * 100), 1),
            "l30_zero_fund_pct": round(float((l30["t1_fund_cnt_strict_pit"].fillna(0) == 0).mean() * 100), 1),
            "all_zero_brok_pct": round(float((df["brok_orgs_180d"] == 0).mean() * 100), 1),
            "w30_zero_brok_pct": round(float((w30["brok_orgs_180d"] == 0).mean() * 100), 1),
            "l30_zero_brok_pct": round(float((l30["brok_orgs_180d"] == 0).mean() * 100), 1),
            "w30_med_fund": round(float(w30["t1_fund_cnt_strict_pit"].fillna(0).median()), 1),
            "l30_med_fund": round(float(l30["t1_fund_cnt_strict_pit"].fillna(0).median()), 1),
        }
        for grp, sub in [("TOP30_WIN", w30), ("TOP30_LOSS", l30)]:
            for _, rw in sub.iterrows():
                top_rows.append({
                    "strat": st, "group": grp, "dt": rw["dt"], "c6": rw["c6"], "name": rw["name"],
                    "net_ret_080_pct": round(float(rw["net_ret_080"]) * 100, 2),
                    "t1_float_mv_yi": round(float(rw["t1_float_mv_yi"]), 1) if pd.notna(rw["t1_float_mv_yi"]) else None,
                    "t1_fund_cnt": int(rw["t1_fund_cnt_strict_pit"]) if pd.notna(rw["t1_fund_cnt_strict_pit"]) else 0,
                    "brok_orgs_180d": int(rw["brok_orgs_180d"]), "kb_tier": rw["kb_tier"],
                })
    pd.DataFrame(top_rows).to_csv(OUT / "top30_winners_losers.csv", index=False)
    json.dump(summary, open(OUT / "prep1_anatomy.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary

if __name__ == "__main__":
    analyze_ledgers()

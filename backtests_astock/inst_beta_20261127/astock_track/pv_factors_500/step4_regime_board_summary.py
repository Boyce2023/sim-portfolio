#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_regime_board_summary.py
Computes board (10cm/20cm/30cm) capacity & elasticity premiums by Beta regime,
threshold comparisons (2e8/3e8/5e8 & 100e8/150e8/200e8 & 200-700e8 vs 1000e8+),
and top regime-specific factors from factor_ic_scoreboard_500.csv.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
CACHE = f"{OUT}/_cache"


def main():
    p = np.load(f"{CACHE}/panel_2d.npz")
    reg = pd.read_parquet(f"{CACHE}/regimes.parquet")
    sb = pd.read_csv(f"{OUT}/factor_ic_scoreboard_500.csv")

    dates = np.array([str(pd.Timestamp(d).date()) for d in pd.to_datetime(p["dates"])])
    btype = p["board_type"]  # 0=10cm, 1=20cm, 2=30cm
    buyable = p["buyable_T1"]
    amt20 = p["amt20"]
    fcap = p["fcap"]
    ret20 = p["ret_fwd_20"]
    ret40 = p["ret_fwd_40"]
    ret60 = p["ret_fwd_60"]

    eval_m = (dates >= "2015-01-01") & (dates <= "2026-11-26")
    reg_lab = reg["regime_label"].fillna("NonBeta").values
    b_up = reg["beta_uptrend"].fillna(False).values

    print("=== 1. BOARD ELASTICITY & CAPACITY IN BETA REGIMES ===")
    # Note: for 30cm BSE, restrict to >= 2021-11-15 .. 2026-09-08
    bse_win = (dates >= "2021-11-15") & (dates <= "2026-09-08")
    specs = [
        ("10cm_amt>=3e8", (btype[None, :] == 0) & (amt20 >= 3e8), eval_m),
        ("20cm_amt>=3e8", (btype[None, :] == 1) & (amt20 >= 3e8), eval_m),
        ("20cm_amt>=1.5e8", (btype[None, :] == 1) & (amt20 >= 1.5e8), eval_m),
        ("30cm_amt>=0.5e8", (btype[None, :] == 2) & (amt20 >= 0.5e8), bse_win),
        ("30cm_amt>=1.0e8", (btype[None, :] == 2) & (amt20 >= 1.0e8), bse_win),
        ("30cm_amt>=2.0e8", (btype[None, :] == 2) & (amt20 >= 2.0e8), bse_win),
        ("All_amt>=2e8", (amt20 >= 2e8), eval_m),
        ("All_amt>=3e8", (amt20 >= 3e8), eval_m),
        ("All_amt>=5e8", (amt20 >= 5e8), eval_m),
        ("All_fcap>=100e8_amt2", (fcap >= 100e8) & (amt20 >= 2e8), eval_m),
        ("All_fcap>=150e8_amt2", (fcap >= 150e8) & (amt20 >= 2e8), eval_m),
        ("All_fcap>=200e8_amt3", (fcap >= 200e8) & (amt20 >= 3e8), eval_m),
        ("Sweet_200_700e8_amt3", (fcap >= 200e8) & (fcap <= 700e8) & (amt20 >= 3e8), eval_m),
        ("Mega_>=1000e8_amt3", (fcap >= 1000e8) & (amt20 >= 3e8), eval_m),
    ]
    rows = []
    for sname, m_pool, t_win in specs:
        for rname in ["BetaUptrend", "PolicyReversal", "SlowBull", "FrenziedBull", "NonBeta"]:
            t_mask = t_win & (b_up if rname == "BetaUptrend" else (reg_lab == rname))
            ti = np.flatnonzero(t_mask)
            if len(ti) == 0:
                continue
            sub_m = buyable[ti] & m_pool[ti]
            cnt_day = float(sub_m.sum() / len(ti))
            r20_v = ret20[ti][sub_m]
            r40_v = ret40[ti][sub_m]
            r60_v = ret60[ti][sub_m]
            r20_v = r20_v[np.isfinite(r20_v)]
            r40_v = r40_v[np.isfinite(r40_v)]
            r60_v = r60_v[np.isfinite(r60_v)]
            rows.append({
                "pool": sname, "regime": rname, "n_days": len(ti),
                "avg_n_day": round(cnt_day, 1),
                "r20_mean%": round(float(r20_v.mean()) * 100, 2) if len(r20_v) else np.nan,
                "r20_p90%": round(float(np.percentile(r20_v, 90)) * 100, 2) if len(r20_v) else np.nan,
                "r40_mean%": round(float(r40_v.mean()) * 100, 2) if len(r40_v) else np.nan,
                "r60_mean%": round(float(r60_v.mean()) * 100, 2) if len(r60_v) else np.nan,
                "r60_p90%": round(float(np.percentile(r60_v, 90)) * 100, 2) if len(r60_v) else np.nan,
            })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(f"{OUT}/board_capacity_regime_summary.csv", index=False)
    print(df_sum[df_sum["regime"].isin(["BetaUptrend", "PolicyReversal", "FrenziedBull"])].to_string(index=False))

    print("\n=== 2. TOP POSITIVE FACTORS BY BOARD & REGIME ===")
    for col, label in [("H20_IC_10cm", "10cm"), ("H20_IC_20cm", "20cm"), ("H20_IC_30cm05", "30cm_0.5e8"),
                       ("H20_IC_Policy", "PolicyReversal"), ("H20_IC_SlowBull", "SlowBull"), ("H20_IC_Frenzied", "FrenziedBull")]:
        top = sb.dropna(subset=[col]).sort_values(col, ascending=False).head(5)
        print(f"Top 5 by {label} ({col}):")
        print(top[["factor", "family", col, "H20_IC_IS", "H20_IC_Val", "H20_IC_OOS", "H20_Top5ExEW_FULL"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

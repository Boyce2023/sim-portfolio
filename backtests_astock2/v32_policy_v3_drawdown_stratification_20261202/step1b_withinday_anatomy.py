#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_withinday_anatomy.py
Strict IS (2021-2024) date-controlled (within-day IC, top-vs-bottom quintile spread,
and date-by-date policy wave audit) to separate true cross-sectional stock selection alpha
from macro-day beta artifacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "s1_policy_candidates.parquet")
    is_df = df[(df["split"] == "IS") & (~df["s5a_strict"]) & df["buyable_next"] & df["fwd_40d_net"].notna()].copy()

    # 1. Within-day Spearman IC across IS dates (with >= 8 buyable candidates)
    feat_cols = [
        "score_v3", "score_no_r1", "R1_us", "R2_wash", "R3_lead3", "R4_pol", "R5_pos", "R6_20cm", "R7_bt", "R8_dual", "R9_cap", "R10_pen",
        "us_scis_pct", "r1", "r5", "r10", "r20", "r60", "r120", "r250",
        "dd20", "dd60", "dd120", "dd250", "bnc60", "bnc120", "dsh60", "dsh120", "dsh250", "dsl120",
        "pos120", "pos180", "pos250",
        "r1_ex_sw2", "r5_ex_sw2", "r20_ex_sw2", "intra_r1_rk", "intra_r5_rk", "intra_r20_rk",
        "sw2_r1", "sw2_r5", "sw2_r20", "sw2_dd60", "sw2_dd120", "sw2_dd250", "sw2_dsh120", "sw2_dsh250", "sw2_pos180",
        "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_r20", "sw2_rk_dd120", "sw2_inst_l3",
        "amtr20", "amt20v60", "aspk", "amt20_yi", "fmv_yi", "fh_cnt", "pm_max4q", "mr40_pct", "bc3", "pol_sc",
    ]
    # Also compute within-day IC inside:
    # (a) ALL IS dates >= 8 cands
    # (b) Near-pass IS pool (score_no_r1 >= 100) on dates >= 5 cands
    # (c) Macro regime split: short-slump days (c3_r20 <= -0.02 or c3_r5 <= -0.02) vs non-slump / rebound days
    ic_rows = []
    date_groups = list(is_df.groupby("date", sort=True))
    for col in feat_cols:
        ics_5, ics_10, ics_20, ics_40, ics_mfe40 = [], [], [], [], []
        top_bot_20, top_bot_40 = [], []
        for ds, g in date_groups:
            sub = g[[col, "fwd_5d_net", "fwd_10d_net", "fwd_20d_net", "fwd_40d_net", "mfe_40d"]].dropna()
            if len(sub) < 8 or sub[col].nunique() < 3:
                continue
            x = sub[col].to_numpy(float)
            ics_5.append(spearmanr(x, sub["fwd_5d_net"])[0])
            ics_10.append(spearmanr(x, sub["fwd_10d_net"])[0])
            ics_20.append(spearmanr(x, sub["fwd_20d_net"])[0])
            ics_40.append(spearmanr(x, sub["fwd_40d_net"])[0])
            ics_mfe40.append(spearmanr(x, sub["mfe_40d"])[0])
            q20 = np.nanpercentile(x, 20)
            q80 = np.nanpercentile(x, 80)
            hi_m = x >= q80
            lo_m = x <= q20
            if hi_m.any() and lo_m.any():
                top_bot_20.append(float(sub.loc[hi_m, "fwd_20d_net"].mean() - sub.loc[lo_m, "fwd_20d_net"].mean()))
                top_bot_40.append(float(sub.loc[hi_m, "fwd_40d_net"].mean() - sub.loc[lo_m, "fwd_40d_net"].mean()))
        if len(ics_40) >= 10:
            ic_rows.append({
                "feature": col, "n_days": len(ics_40),
                "ic_5d": round(float(np.nanmean(ics_5)), 4),
                "ic_10d": round(float(np.nanmean(ics_10)), 4),
                "ic_20d": round(float(np.nanmean(ics_20)), 4),
                "ic_40d": round(float(np.nanmean(ics_40)), 4),
                "ic_mfe40": round(float(np.nanmean(ics_mfe40)), 4),
                "Q5_Q1_20d_pp": round(float(np.nanmean(top_bot_20)), 2),
                "Q5_Q1_40d_pp": round(float(np.nanmean(top_bot_40)), 2),
            })
    ic_df = pd.DataFrame(ic_rows).sort_values("ic_40d", ascending=False)
    print("=== [IS] Within-Day Rank IC & Top-vs-Bottom Quintile Spread (sorted by ic_40d) ===")
    print(ic_df.to_string(index=False))
    ic_df.to_csv(OUT_DIR / "step1b_is_withinday_ic.csv", index=False)

    # 2. Check date-equal-weighted performance by Macro Regime (Short Slump vs Long Bear vs Bull/Rebound) on IS
    day_rows = []
    for ds, g in date_groups:
        r0 = g.iloc[0]
        # Top1 by score_v3 (pass >=133)
        p_v3 = g[g["score_v3"] >= 133].sort_values(["score_v3", "R1_us", "amt20_yi"], ascending=[False, False, False])
        p_nor1 = g[g["score_no_r1"] >= 120].sort_values(["score_no_r1", "amt20_yi"], ascending=[False, False])
        top1_v3 = p_v3.iloc[0] if len(p_v3) else None
        top1_nr1 = p_nor1.iloc[0] if len(p_nor1) else None
        day_rows.append({
            "date": ds,
            "n_elig": int(len(g)),
            "n_pass_v3": int(len(p_v3)),
            "c3_r5_pct": round(r0["c3_r5"] * 100, 2),
            "c3_r20_pct": round(r0["c3_r20"] * 100, 2),
            "c3_dd60_pct": round(r0["c3_dd60"] * 100, 2),
            "c3_dd120_pct": round(r0["c3_dd120"] * 100, 2),
            "c3_dsh120": int(r0["c3_dsh120"]),
            "ew_20d": round(float(g["fwd_20d_net"].mean()), 2),
            "ew_40d": round(float(g["fwd_40d_net"].mean()), 2),
            "v3_top1": f"{top1_v3['ticker']}({top1_v3['name']})" if top1_v3 is not None else "-",
            "v3_sc": int(top1_v3["score_v3"]) if top1_v3 is not None else None,
            "v3_20d": round(float(top1_v3["fwd_20d_net"]), 2) if top1_v3 is not None else np.nan,
            "v3_40d": round(float(top1_v3["fwd_40d_net"]), 2) if top1_v3 is not None else np.nan,
            "nr1_top1": f"{top1_nr1['ticker']}({top1_nr1['name']})" if top1_nr1 is not None else "-",
            "nr1_sc": int(top1_nr1["score_no_r1"]) if top1_nr1 is not None else None,
            "nr1_r1us": int(top1_nr1["R1_us"]) if top1_nr1 is not None else None,
            "nr1_20d": round(float(top1_nr1["fwd_20d_net"]), 2) if top1_nr1 is not None else np.nan,
            "nr1_40d": round(float(top1_nr1["fwd_40d_net"]), 2) if top1_nr1 is not None else np.nan,
        })
    ddf = pd.DataFrame(day_rows)
    print("\n=== [IS] 70 Policy Trigger Days Summary (Date-Equal-Weighted) ===")
    print(f"Days with >=1 pass_v3 (>=133): {(ddf['n_pass_v3'] > 0).sum()} / {len(ddf)}")
    print("Mean across V3 passing days (equal-weight per day):",
          "v3_20d=", round(ddf["v3_20d"].mean(), 2), "v3_40d=", round(ddf["v3_40d"].mean(), 2),
          "| same days nr1_20d=", round(ddf.loc[ddf["n_pass_v3"] > 0, "nr1_20d"].mean(), 2),
          "nr1_40d=", round(ddf.loc[ddf["n_pass_v3"] > 0, "nr1_40d"].mean(), 2))
    print("Mean across ALL nr1>=120 days:", "n=", ddf["nr1_40d"].notna().sum(),
          "nr1_20d=", round(ddf["nr1_20d"].mean(), 2), "nr1_40d=", round(ddf["nr1_40d"].mean(), 2))
    print("\nDates where V3 triggered or nr1>=120 triggered:")
    sub_d = ddf[(ddf["n_pass_v3"] > 0) | (ddf["nr1_40d"].notna())]
    print(sub_d.to_string(index=False))
    ddf.to_csv(OUT_DIR / "step1b_is_policy_days.csv", index=False)


if __name__ == "__main__":
    main()

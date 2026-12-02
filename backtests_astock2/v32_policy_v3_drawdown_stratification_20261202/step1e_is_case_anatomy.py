#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Inspect IS (2021-2024) wave-by-wave candidates (top 5 by score_no_r1) to understand physical winners vs losers."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"

DATES_CHECK = [
    "2021-05-25", "2021-07-28", "2022-04-26", "2022-05-06", "2022-05-13",
    "2023-08-29", "2023-09-11", "2023-11-03", "2023-11-20", "2023-12-28",
    "2024-01-25", "2024-02-06", "2024-02-22", "2024-02-29", "2024-06-24",
    "2024-09-20", "2024-09-24", "2024-09-27", "2024-10-14",
]

def main() -> None:
    df = pd.read_parquet(OUT_DIR / "s1_policy_candidates.parquet")
    is_df = df[(df["split"] == "IS") & (~df["s5a_strict"]) & df["buyable_next"] & df["fwd_40d_net"].notna()].copy()
    for ds in DATES_CHECK:
        g = is_df[is_df["date"] == ds].sort_values(["score_no_r1", "amt20_yi"], ascending=[False, False]).head(5)
        if g.empty:
            continue
        r0 = g.iloc[0]
        print(f"\n=== {ds} | c3_r5={r0['c3_r5']*100:+.1f}% c3_r20={r0['c3_r20']*100:+.1f}% c3_dd60={r0['c3_dd60']*100:+.1f}% c3_dd120={r0['c3_dd120']*100:+.1f}% ===")
        cols = ["ticker", "name", "sw2", "score_v3", "score_no_r1", "R1_us", "R2_wash", "R3_lead3", "R4_pol", "R5_pos", "R6_20cm", "R8_dual", "R9_cap", "R10_pen", "r1", "r5_ex_sw2", "r20", "dd60", "dd120", "dsh120", "sw2_dd120", "sw2_dsh120", "sw2_r5", "amtr20", "fwd_20d_net", "fwd_40d_net"]
        sub = g[cols].copy()
        for c in ("r1", "r5_ex_sw2", "r20", "dd60", "dd120", "sw2_dd120", "sw2_r5"):
            sub[c] = (sub[c] * 100).round(1)
        sub["dsh120"] = sub["dsh120"].astype(int)
        sub["sw2_dsh120"] = sub["sw2_dsh120"].astype(int)
        sub["amtr20"] = sub["amtr20"].round(2)
        print(sub.to_string(index=False))

if __name__ == "__main__":
    main()

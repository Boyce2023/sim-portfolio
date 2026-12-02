#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1c_is_interaction_anatomy.py
Strictly IS (2021-2024) conditional anatomy:
1. Short-slump days vs non-slump policy days: which factors predict 20d/40d returns in each regime?
2. Inside deep-cleared sub-pool (dd120 <= -30% or sw2_dd120 <= -20%): how do r20, r5_ex_sw2, r1, dd60, dsh120, pos180, R1_us behave?
3. Inspect why losing IS dates (2021-07-28, 2023-11-03, 2023-12-28, 2024-02-29/03-01, 2024-06-24) failed vs winning dates.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"


def _ic_cond(sub: pd.DataFrame, cols: list[str], lbl: str) -> pd.DataFrame:
    rows = []
    groups = list(sub.groupby("date", sort=True))
    for col in cols:
        ic20, ic40, icm = [], [], []
        for _, g in groups:
            s = g[[col, "fwd_20d_net", "fwd_40d_net", "mfe_40d"]].dropna()
            if len(s) < 6 or s[col].nunique() < 3:
                continue
            ic20.append(spearmanr(s[col], s["fwd_20d_net"])[0])
            ic40.append(spearmanr(s[col], s["fwd_40d_net"])[0])
            icm.append(spearmanr(s[col], s["mfe_40d"])[0])
        if len(ic40) >= 5:
            rows.append({
                "regime": lbl, "feature": col, "n_days": len(ic40),
                "ic_20d": round(float(np.nanmean(ic20)), 4),
                "ic_40d": round(float(np.nanmean(ic40)), 4),
                "ic_mfe40": round(float(np.nanmean(icm)), 4),
            })
    return pd.DataFrame(rows).sort_values("ic_40d", ascending=False)


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "s1_policy_candidates.parquet")
    is_df = df[(df["split"] == "IS") & (~df["s5a_strict"]) & df["buyable_next"] & df["fwd_40d_net"].notna()].copy()

    cols = [
        "us_scis_pct", "R1_us", "R2_wash", "R3_lead3", "R4_pol", "R5_pos", "R6_20cm", "R7_bt", "R8_dual", "R9_cap", "R10_pen",
        "dd60", "dd120", "dd250", "dsh60", "dsh120", "dsh250", "pos180",
        "r1", "r5", "r20", "r1_ex_sw2", "r5_ex_sw2", "r20_ex_sw2", "intra_r1_rk", "intra_r5_rk", "intra_r20_rk",
        "sw2_r5", "sw2_r20", "sw2_dd60", "sw2_dd120", "sw2_dd250", "sw2_dsh120", "sw2_dsh250",
        "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_dd120", "sw2_inst_l3", "amtr20", "amt20v60", "fh_cnt", "pol_sc",
    ]

    slump_m = (is_df["c3_r20"] <= -0.025) | (is_df["c3_r5"] <= -0.02)
    print("=== 1. Within-Day IC on Policy Short-Slump Days (c3_r20<=-2.5% or c3_r5<=-2%) ===")
    print(_ic_cond(is_df[slump_m], cols, "SLUMP").head(18).to_string(index=False))
    print("... bottom 10:")
    print(_ic_cond(is_df[slump_m], cols, "SLUMP").tail(10).to_string(index=False))

    print("\n=== 2. Within-Day IC on Non-Slump / Post-Bounce Policy Days ===")
    print(_ic_cond(is_df[~slump_m], cols, "NON_SLUMP").head(18).to_string(index=False))
    print("... bottom 10:")
    print(_ic_cond(is_df[~slump_m], cols, "NON_SLUMP").tail(10).to_string(index=False))

    # 3. Inside Deep-Cleared Pool (dd120 <= -30% OR sw2_dd120 <= -25%)
    clr = is_df[(is_df["dd120"] <= -0.30) | (is_df["sw2_dd120"] <= -0.25)].copy()
    print(f"\n=== 3. Inside Deep-Cleared Pool (n={len(clr)}, days={clr['date'].nunique()}) Within-Day IC ===")
    print(_ic_cond(clr, cols, "DEEP_CLR").head(20).to_string(index=False))
    print("... bottom 10:")
    print(_ic_cond(clr, cols, "DEEP_CLR").tail(10).to_string(index=False))

    # 4. Date-Equal-Weighted Bucket Means inside Deep-Cleared Pool (dd120 <= -30%)
    clr_s = is_df[is_df["dd120"] <= -0.30].copy()
    print(f"\n=== 4. Date-Equal-Weighted Stats Inside Stock dd120 <= -30% (n={len(clr_s)}, days={clr_s['date'].nunique()}) ===")
    def _dew(sub_df: pd.DataFrame, bname: str, cond: pd.Series):
        g = sub_df[cond]
        if g.empty:
            return None
        by_d = g.groupby("date")[["fwd_5d_net", "fwd_10d_net", "fwd_20d_net", "fwd_40d_net", "mfe_40d"]].mean()
        return {
            "bucket": bname, "n_rows": len(g), "n_days": len(by_d),
            "dew_5d": round(float(by_d["fwd_5d_net"].mean()), 2),
            "dew_20d": round(float(by_d["fwd_20d_net"].mean()), 2),
            "dew_40d": round(float(by_d["fwd_40d_net"].mean()), 2),
            "dew_wr40": round(float((by_d["fwd_40d_net"] > 0).mean() * 100.0), 1),
            "dew_mfe40": round(float(by_d["mfe_40d"].mean()), 2),
        }

    dew_rows = []
    for nm, m in [
        ("r20 < -20%", clr_s["r20"] < -0.20),
        ("-20% <= r20 < -5%", (clr_s["r20"] >= -0.20) & (clr_s["r20"] < -0.05)),
        ("-5% <= r20 <= +5%", (clr_s["r20"] >= -0.05) & (clr_s["r20"] <= 0.05)),
        ("+5% < r20 <= +25%", (clr_s["r20"] > 0.05) & (clr_s["r20"] <= 0.25)),
        ("r20 > +25%", clr_s["r20"] > 0.25),
        ("R1_us >= +9", clr_s["R1_us"] >= 9),
        ("R1_us == -14", clr_s["R1_us"] == -14),
        ("R1_us == -30", clr_s["R1_us"] == -30),
        ("r1 >= 14% (20cm big)", clr_s["r1"] >= 0.14),
        ("8% <= r1 < 14%", (clr_s["r1"] >= 0.08) & (clr_s["r1"] < 0.14)),
        ("4% <= r1 < 8%", (clr_s["r1"] >= 0.04) & (clr_s["r1"] < 0.08)),
        ("r5_ex_sw2 >= +5%", clr_s["r5_ex_sw2"] >= 0.05),
        ("0% <= r5_ex_sw2 < +5%", (clr_s["r5_ex_sw2"] >= 0.0) & (clr_s["r5_ex_sw2"] < 0.05)),
        ("r5_ex_sw2 < 0%", clr_s["r5_ex_sw2"] < 0.0),
        ("sw2_dd120 <= -25%", clr_s["sw2_dd120"] <= -0.25),
        ("-25% < sw2_dd120 <= -12%", (clr_s["sw2_dd120"] > -0.25) & (clr_s["sw2_dd120"] <= -0.12)),
        ("sw2_dd120 > -12%", clr_s["sw2_dd120"] > -0.12),
        ("dsh120 >= 60d", clr_s["dsh120"] >= 60),
        ("20 <= dsh120 < 60d", (clr_s["dsh120"] >= 20) & (clr_s["dsh120"] < 60)),
        ("dsh120 < 20d", clr_s["dsh120"] < 20),
    ]:
        r = _dew(clr_s, nm, m)
        if r:
            dew_rows.append(r)
    print(pd.DataFrame(dew_rows).to_string(index=False))

    # 5. Inspect ALL IS S1_V3 trades & missed waves: why did V3 pick what it picked?
    print("\n=== 5. IS Policy Days Detailed Inspection (score_v3 >= 133 top1 & top5 vs best) ===")
    v3_days = is_df[is_df["score_v3"] >= 133].copy()
    for ds, g in v3_days.groupby("date", sort=True):
        gs = g.sort_values(["score_v3", "R1_us", "amt20_yi"], ascending=[False, False, False])
        t1 = gs.iloc[0]
        print(f"  {ds}: n_pass={len(gs):3d} | #1 {t1['ticker']} {t1['name']:6s} {t1['sw2']:6s} sc={t1['score_v3']} R1={t1['R1_us']:+3d} R2={t1['R2_wash']:+3d} R5={t1['R5_pos']:+3d} dd60={t1['dd60']*100:+.1f}% dd120={t1['dd120']*100:+.1f}% r20={t1['r20']*100:+.1f}% sw2_dd120={t1['sw2_dd120']*100:+.1f}% c3_r20={t1['c3_r20']*100:+.1f}% | 20d={t1['fwd_20d_net']:+.1f}% 40d={t1['fwd_40d_net']:+.1f}%")


if __name__ == "__main__":
    main()

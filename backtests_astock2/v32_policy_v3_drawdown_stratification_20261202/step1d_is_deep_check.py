#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1d_is_deep_check.py
Strictly IS (2021-2024) deep dive:
1. Compare 3D matrix: Sector clearance (sw2_dd120) x Stock Duration/Depth x Short-term Leadership (r20, r5_ex_sw2, r1)
2. Compare R1_us variants on IS (top-1 equal-weighted & IS simulation)
3. Inspect what V32_PROD held during IS policy windows.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "s1_policy_candidates.parquet")
    is_df = df[(df["split"] == "IS") & (~df["s5a_strict"]) & df["buyable_next"] & df["fwd_40d_net"].notna()].copy()

    # 1. Macro Regime x Stock Drawdown Type on IS (date-equal-weighted!)
    # Two distinct situations on policy days:
    # Sit A: Macro Short Slump (c3_r20 <= -0.025 or c3_r5 <= -0.02 or c3_dd60 <= -0.08)
    # Sit B: Macro Non-Slump / Post-Crash / Sector Rotation
    is_df["is_slump_day"] = (is_df["c3_r20"] <= -0.025) | (is_df["c3_r5"] <= -0.02)
    is_df["sw2_clr"] = np.where(is_df["sw2_dd120"] <= -0.25, "SW2_Deep(<=-25%)",
                       np.where(is_df["sw2_dd120"] <= -0.12, "SW2_Mid(-25..-12%)", "SW2_Shallow(>-12%)"))
    is_df["stk_type"] = np.where((is_df["dd120"] <= -0.30) & (is_df["r20"] <= -0.15), "1_DeepSharpCrash(dd120<=-30,r20<=-15)",
                        np.where((is_df["dd120"] <= -0.30) & (is_df["r20"] <= 0.05), "2_DeepBase(dd120<=-30,-15<r20<=+5)",
                        np.where((is_df["dd120"] <= -0.30) & (is_df["r20"] > 0.05), "3_DeepEarlyLeader(dd120<=-30,r20>+5)",
                        np.where((is_df["dd120"] > -0.30) & (is_df["dd60"] <= -0.15), "4_MidDip(dd120>-30,dd60<=-15)", "5_ShallowHigh"))))

    print("=== [IS] Date-Equal-Weighted: Macro Slump vs Non-Slump x Stock Type ===")
    rows = []
    for sl_v, sl_lbl in [(True, "SLUMP_DAY"), (False, "NON_SLUMP_DAY")]:
        sub = is_df[is_df["is_slump_day"] == sl_v]
        for st_nm, g in sub.groupby("stk_type"):
            bd = g.groupby("date")[["fwd_5d_net", "fwd_10d_net", "fwd_20d_net", "fwd_40d_net", "mfe_40d"]].mean()
            rows.append({
                "macro": sl_lbl, "stk_type": st_nm, "n": len(g), "days": len(bd),
                "dew_5d": round(float(bd["fwd_5d_net"].mean()), 2),
                "dew_20d": round(float(bd["fwd_20d_net"].mean()), 2),
                "dew_40d": round(float(bd["fwd_40d_net"].mean()), 2),
                "dew_wr40": round(float((bd["fwd_40d_net"] > 0).mean() * 100), 1),
                "dew_mfe40": round(float(bd["mfe_40d"].mean()), 2),
            })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== [IS] Date-Equal-Weighted: Sector Clearance x Stock Type (ALL IS Days) ===")
    rows2 = []
    for sw_nm, sub in is_df.groupby("sw2_clr"):
        for st_nm, g in sub.groupby("stk_type"):
            bd = g.groupby("date")[["fwd_5d_net", "fwd_20d_net", "fwd_40d_net", "mfe_40d"]].mean()
            rows2.append({
                "sw2_clr": sw_nm, "stk_type": st_nm, "n": len(g), "days": len(bd),
                "dew_5d": round(float(bd["fwd_5d_net"].mean()), 2),
                "dew_20d": round(float(bd["fwd_20d_net"].mean()), 2),
                "dew_40d": round(float(bd["fwd_40d_net"].mean()), 2),
                "dew_wr40": round(float((bd["fwd_40d_net"] > 0).mean() * 100), 1),
                "dew_mfe40": round(float(bd["mfe_40d"].mean()), 2),
            })
    print(pd.DataFrame(rows2).to_string(index=False))

    # 2. Check inside Deep-Cleared (dd120 <= -30%) + Quality Core (R3>=6 or fh<=80):
    # What separates winning trades from losing trades?
    qual = is_df[(is_df["dd120"] <= -0.30) & (is_df["fh_cnt"] <= 80)].copy()
    print(f"\n=== [IS] Inside Quality Core (dd120<=-30% & fh<=80, n={len(qual)}, days={qual['date'].nunique()}) ===")
    qrows = []
    for lbl, m in [
        ("ALL", pd.Series(True, index=qual.index)),
        ("sw2_dd120 <= -25%", qual["sw2_dd120"] <= -0.25),
        ("sw2_dd120 > -15%", qual["sw2_dd120"] > -0.15),
        ("r20 <= -15%", qual["r20"] <= -0.15),
        ("-15% < r20 <= +5%", (qual["r20"] > -0.15) & (qual["r20"] <= 0.05)),
        ("r20 > +5% (early bounce)", qual["r20"] > 0.05),
        ("r1 >= +12%", qual["r1"] >= 0.12),
        ("8% <= r1 < 12%", (qual["r1"] >= 0.08) & (qual["r1"] < 0.12)),
        ("4% <= r1 < 8%", (qual["r1"] >= 0.04) & (qual["r1"] < 0.08)),
        ("r1_ex_sw2 >= +6% (leader today)", qual["r1_ex_sw2"] >= 0.06),
        ("r1_ex_sw2 < +6%", qual["r1_ex_sw2"] < 0.06),
        ("sw2_rk_r5 >= 0.65 (strong sec)", qual["sw2_rk_r5"] >= 0.65),
        ("sw2_rk_r5 < 0.35 (weak sec)", qual["sw2_rk_r5"] < 0.35),
        ("sw2_inst_l3 > 0", qual["sw2_inst_l3"] > 0),
        ("sw2_inst_l3 <= 0", qual["sw2_inst_l3"] <= 0),
        ("pol_sc >= 2.0", qual["pol_sc"] >= 2.0),
        ("pol_sc == 0", qual["pol_sc"] == 0),
        ("amtr20 >= 1.8", qual["amtr20"] >= 1.8),
        ("amtr20 < 1.2", qual["amtr20"] < 1.2),
        ("pos180 < 0.25", qual["pos180"] < 0.25),
        ("0.25 <= pos180 < 0.55", (qual["pos180"] >= 0.25) & (qual["pos180"] < 0.55)),
        ("pos180 >= 0.55", qual["pos180"] >= 0.55),
        ("R1_us >= +9", qual["R1_us"] >= 9),
        ("R1_us == -14", qual["R1_us"] == -14),
        ("R1_us == -30", qual["R1_us"] == -30),
    ]:
        g = qual[m]
        if len(g) == 0:
            continue
        bd = g.groupby("date")[["fwd_5d_net", "fwd_20d_net", "fwd_40d_net", "mfe_40d"]].mean()
        qrows.append({
            "cond": lbl, "n": len(g), "days": len(bd),
            "dew_5d": round(float(bd["fwd_5d_net"].mean()), 2),
            "dew_20d": round(float(bd["fwd_20d_net"].mean()), 2),
            "dew_40d": round(float(bd["fwd_40d_net"].mean()), 2),
            "dew_wr40": round(float((bd["fwd_40d_net"] > 0).mean() * 100), 1),
            "dew_mfe40": round(float(bd["mfe_40d"].mean()), 2),
        })
    print(pd.DataFrame(qrows).to_string(index=False))

    # 3. Top-1 per IS wave (8-day cooldown) under simple R1_us ablations!
    print("\n=== [IS] Simple R1_us Ablations (8-day cooldown wave simulation on IS) ===")
    for nm, fn_r1, thr in [
        ("ORIG_V3 (thr=133)", lambda s: s["R1_us"], 133),
        ("NO_NEG_R1_clip0 (thr=133)", lambda s: np.maximum(s["R1_us"], 0), 133),
        ("NO_NEG_R1_clip0 (thr=125)", lambda s: np.maximum(s["R1_us"], 0), 125),
        ("DROP_R1_completely (thr=118)", lambda s: 0, 118),
        ("DROP_R1_completely (thr=122)", lambda s: 0, 122),
        ("CAP_R1_0_to_12 (thr=125)", lambda s: np.clip(s["R1_us"], 0, 12), 125),
    ]:
        tmp = is_df.copy()
        tmp["sc_new"] = tmp["score_no_r1"] + fn_r1(tmp)
        tmp = tmp[tmp["sc_new"] >= thr]
        last_tc = -999
        picks = []
        for ds, g in tmp.groupby("date", sort=True):
            tc = int(g["tc"].iloc[0])
            if tc - last_tc < 8:
                continue
            top1 = g.sort_values(["sc_new", "amt20_yi"], ascending=[False, False]).iloc[0]
            picks.append(top1)
            last_tc = tc
        if picks:
            pdf = pd.DataFrame(picks)
            mult = float(np.prod(1.0 + pdf["fwd_40d_net"].to_numpy() / 100.0))
            print(f"  {nm:30s}: n={len(pdf):2d} wr40={(pdf['fwd_40d_net']>0).mean()*100:5.1f}% mean40={pdf['fwd_40d_net'].mean():+6.2f}% med40={pdf['fwd_40d_net'].median():+6.2f}% mean20={pdf['fwd_20d_net'].mean():+6.2f}% approx_mult={mult:.3f}x")
            for r in pdf.itertuples(index=False):
                print(f"    {r.date} {r.ticker} {r.name:6s} sc={r.sc_new:3d} R1={r.R1_us:+3d} r20={r.r20*100:+.1f}% dd120={r.dd120*100:+.1f}% 20d={r.fwd_20d_net:+.1f}% 40d={r.fwd_40d_net:+.1f}%")


if __name__ == "__main__":
    main()

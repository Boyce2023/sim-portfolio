#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_is_only_lab.py — STRICTLY IS-ONLY (2021-01-01 .. 2023-12-31) exploration.
ZERO rows from PRE (2016-2020) or OOS (2024-2026) are read in this script!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR
from _exits import EXIT_NAMES

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"


def show_slices(sub: pd.DataFrame, ret_col: str, title: str, cuts: list[tuple[str, pd.Series]]) -> None:
    print(f"\n--- {title} (IS n={len(sub)}, mean={sub[ret_col].mean()*100:+.2f}%, wr={(sub[ret_col]>0.005).mean()*100:.1f}%) ---")
    for label, m in cuts:
        s = sub[m]
        if len(s) == 0:
            continue
        r = s[ret_col].dropna()
        net50 = (1.0 + r) * 0.995 - 1.0
        net100 = (1.0 + r) * 0.99 - 1.0
        print(
            f"  {label:30s}: n={len(r):4d} | gross={r.mean()*100:+.2f}% | "
            f"50bps={net50.mean()*100:+.2f}%(wr={(net50>0).mean()*100:4.1f}%) | "
            f"100bps={net100.mean()*100:+.2f}%(wr={(net100>0).mean()*100:4.1f}%)"
        )


def main() -> None:
    df = pd.read_parquet(POOL_PARQ)
    # STRICTLY IS-ONLY!
    is_df = df[(df["has_veto_t1"] == 0) & (df["is_complete_t2"] == 1) & (df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    del df

    # 1. Exit comparison strictly inside IS
    print("=== IS (2021-2023) EXIT COMPARISON (50bps mean / wr) ===")
    test_pools = [
        ("2A_All_Open", is_df[(is_df["proto"] == "P2A_10cm_N_Rebound") & (is_df["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2A_W1_YinVol", is_df[(is_df["proto"] == "P2A_10cm_N_Rebound") & (is_df["washout_days"] == 1) & (is_df["washout_all_yin"] == 1) & (is_df["vol_rebound_ratio"] >= 1.0) & (is_df["gap_t1"].between(-0.08, 0.095))], "open"),
        ("2B_LowOpen", is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(-0.05, 0.0))], "open"),
        ("2B_FlatHigh", is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(0.0, 0.05))], "open"),
        ("2C_ZT_Low", is_df[(is_df["proto"] == "P2C_20cm_ZT_Rebound") & (is_df["gap_t1"].between(-0.10, 0.0))], "open"),
        ("2C_LV_Low", is_df[(is_df["proto"] == "P2C_20cm_LV_Restart") & (is_df["gap_t1"].between(-0.08, 0.0))], "open"),
    ]
    for pname, sub, pref in test_pools:
        parts = []
        for em in EXIT_NAMES:
            r = (1.0 + sub[f"{pref}_{em}_ret"].dropna()) * 0.995 - 1.0
            parts.append(f"{em[:2]}:{r.mean()*100:+.2f}%({(r>0).mean()*100:.0f}%)")
        print(f"  {pname:14s}(n={len(sub):4d}): " + " | ".join(parts))

    # 2. Deep slice check on 2A in IS
    p2a = is_df[(is_df["proto"] == "P2A_10cm_N_Rebound") & (is_df["gap_t1"].between(-0.08, 0.095))].copy()
    show_slices(p2a, "open_E5_4Branch_DynTP_ret", "P2A (IS E5_4Branch)", [
        ("prior_streak == 2", p2a["prior_streak"] == 2),
        ("prior_streak == 3", p2a["prior_streak"] == 3),
        ("prior_streak >= 4", p2a["prior_streak"] >= 4),
        ("washout_days == 1", p2a["washout_days"] == 1),
        ("washout_days == 2", p2a["washout_days"] == 2),
        ("washout_days == 3", p2a["washout_days"] == 3),
        ("washout_all_yin == 1", p2a["washout_all_yin"] == 1),
        ("washout_had_dt == 1", p2a["washout_had_dt"] == 1),
        ("vol_rebound >= 1.2", p2a["vol_rebound_ratio"] >= 1.2),
        ("dist_mid_axis <= 0.30", p2a["dist_mid_axis_t"] <= 0.30),
        ("dist_mid_axis > 0.30", p2a["dist_mid_axis_t"] > 0.30),
        ("pos60_t <= 0.80", p2a["pos60_t"] <= 0.80),
        ("pos60_t > 0.80", p2a["pos60_t"] > 0.80),
        ("hr10_pit_t >= 0.40", p2a["hr10_pit_t"] >= 0.40),
        ("hr10_pit_t < 0.25", p2a["hr10_pit_t"] < 0.25),
        ("rebound_vs_peak <= 0.02", p2a["rebound_vs_peak"] <= 0.02),
        ("streak_gain <= 0.35", p2a["streak_gain_pct"] <= 0.35),
        ("xq_2d_cnt == 0", p2a["xq_2d_cnt_t"] == 0),
        ("xq_2d_cnt >= 3", p2a["xq_2d_cnt_t"] >= 3),
        ("mkt_max_streak <= 5", p2a["mkt_max_streak_t"] <= 5),
        ("gap_t1 in [-5%, 0%]", p2a["gap_t1"].between(-0.05, 0.0)),
        ("gap_t1 in [0%, +5%]", p2a["gap_t1"].between(0.0, 0.05)),
        ("gap_t1 > +5%", p2a["gap_t1"] > 0.05),
        ("kpl_peak_active_T >= 3", p2a["kpl_peak_active_T"] >= 3),
        ("real_fmv <= 30", p2a["real_free_mcap_yi"] <= 30.0),
    ])

    # 3. Deep slice check on 2B_LowOpen in IS
    p2b = is_df[(is_df["proto"] == "P2B_10cm_LV_Restart") & (is_df["gap_t1"].between(-0.05, 0.0))].copy()
    show_slices(p2b, "open_E5_4Branch_DynTP_ret", "P2B_LowOpen (IS E5_4Branch)", [
        ("prior_streak == 3", p2b["prior_streak"] == 3),
        ("prior_streak >= 4", p2b["prior_streak"] >= 4),
        ("washout_days == 2", p2b["washout_days"] == 2),
        ("washout_days == 3", p2b["washout_days"] == 3),
        ("washout_days in 4..5", p2b["washout_days"] >= 4),
        ("rebound_vs_peak >= -0.10", p2b["rebound_vs_peak"] >= -0.10),
        ("rebound_vs_peak < -0.15", p2b["rebound_vs_peak"] < -0.15),
        ("dist_ma5_t >= 0.0", p2b["dist_ma5_t"] >= 0.0),
        ("dist_ma5_t1o >= -0.02", p2b["dist_ma5_t1o"] >= -0.02),
        ("washout_had_dt == 0", p2b["washout_had_dt"] == 0),
        ("vol_vs_peak_brk <= 0.35", p2b["vol_vs_peak_brk"] <= 0.35),
        ("amt_t_yi <= 5.0", p2b["amt_t_yi"] <= 5.0),
        ("amt_t_yi > 10.0", p2b["amt_t_yi"] > 10.0),
        ("hr10_pit_t >= 0.25", p2b["hr10_pit_t"] >= 0.25),
        ("lhb_t_daysurf > 0", p2b["lhb_t_daysurf_buy_wan"] > 0),
        ("lhb_t_has == 0", p2b["lhb_t_has"] == 0),
        ("kpl_peak_active_T >= 3", p2b["kpl_peak_active_T"] >= 3),
        ("gap_t1 in [-3%, 0%]", p2b["gap_t1"].between(-0.03, 0.0)),
        ("gap_t1 in [-5%, -3%]", p2b["gap_t1"].between(-0.05, -0.03)),
        ("real_fmv <= 30", p2b["real_free_mcap_yi"] <= 30.0),
        ("body_ret_t < 0 (yin)", p2b["body_ret_t"] < 0),
        ("body_ret_t > 0 (yang)", p2b["body_ret_t"] > 0),
    ])

    # 4. Deep slice check on 2C_LV_Low in IS
    p2c = is_df[(is_df["proto"] == "P2C_20cm_LV_Restart") & (is_df["gap_t1"].between(-0.08, 0.0))].copy()
    show_slices(p2c, "open_E5_4Branch_DynTP_ret", "P2C_LV_Low (IS E5_4Branch)", [
        ("prior_streak == 1", p2c["prior_streak"] == 1),
        ("prior_streak >= 2", p2c["prior_streak"] >= 2),
        ("washout_days == 2", p2c["washout_days"] == 2),
        ("washout_days in 3..4", p2c["washout_days"] >= 3),
        ("turn_t <= 8%", p2c["turn_t"] <= 8.0),
        ("turn_t > 15%", p2c["turn_t"] > 15.0),
        ("pos60_t <= 0.70", p2c["pos60_t"] <= 0.70),
        ("pos60_t > 0.85", p2c["pos60_t"] > 0.85),
        ("body_ret_t <= -0.02", p2c["body_ret_t"] <= -0.02),
        ("clv_t <= 0.35", p2c["clv_t"] <= 0.35),
        ("is_monday_t1 == 1", p2c["is_monday_t1"] == 1),
        ("is_monday_t1 == 0", p2c["is_monday_t1"] == 0),
        ("t1_mkt_gap_med <= -0.002", p2c["t1_mkt_gap_med"] <= -0.002),
        ("washout_vol_min <= 0.35", p2c["washout_vol_min_ratio"] <= 0.35),
        ("gap_t1 in [-8%, -3%]", p2c["gap_t1"].between(-0.08, -0.03)),
        ("gap_t1 in [-3%, 0%]", p2c["gap_t1"].between(-0.03, 0.0)),
        ("hr10_pit_t1o >= 0.40", p2c["hr10_pit_t1o"] >= 0.40),
        ("xq_2d_cnt == 0", p2c["xq_2d_cnt_t"] == 0),
    ])


if __name__ == "__main__":
    main()

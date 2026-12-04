#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_scorecard.py — Wave 7B V12 Continuous 0.1-pt PWL Scorecard (Mainline Theme + Cold-Start + Catch-Up + Board-Norm Entry + Trunk-Gated Policy Super-Amplifier)."""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from _w7b_common import gcol, pwl

assert "yfinance" not in sys.modules, "D12 VIOLATION"

DEFAULT_WEIGHTS = {
    "w_thm": 1.0,
    "w_cold": 1.0,
    "w_pos": 1.0,
    "w_core": 0.0,   # R4 VAL_EX924 CP1 anti-crowding demine: heavy fund/mcap tilted negative in 2024
    "w_lhb": 0.0,    # Theme institutional LHB uplift (tested 0.0..0.6 in R7-R9)
    "w_ent": 1.0,
    "w_pol": 1.0,
    "w_mkt": 1.0,
}


def compute_w7b_pillars(
    df: pd.DataFrame,
    buy_mode: str = "MODE_B",
    use_policy: bool = True,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Strictly causal 0.1-pt continuous PWL scorecard across orthogonal theme, cold-start, leader, entry & policy dimensions."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    is20 = gcol(df, "is_20cm") > 0.5
    lim10 = np.where(is20, 2.0, 1.0)

    # P1: Theme Mainline Reflexivity Tide, Jump Acceleration & Non-Break Confirmation
    q12 = gcol(df, "t2_any_q1q2_nobrk")
    brk = gcol(df, "t2_any_brk")
    p1_raw = (
        pwl(gcol(df, "t2_dual_sp2"), [-0.2, 0.2, 0.6, 1.3], [0.0, 2.0, 4.5, 6.5])
        + pwl(gcol(df, "t2_bsub_t4_jump3d"), [-4.0, 6.0, 20.0, 38.0], [0.0, 1.5, 4.0, 6.5])
        + pwl(gcol(df, "t2_dual_sp1"), [0.0, 0.25, 0.55, 0.85], [0.0, 1.5, 3.5, 5.0])
        + pwl(gcol(df, "t2_thm_inst_rel_mkt_bps_bsub"), [-2.0, 0.0, 1.5, 4.5], [0.0, 1.5, 3.5, 5.5])
        + pwl(gcol(df, "t2_dual_amt_surge"), [0.85, 1.6, 3.2, 6.0], [0.0, 1.5, 3.5, 5.0])
        + pwl(gcol(df, "t2_bsub_t4_nb"), [44.0, 52.0, 60.0, 72.0], [0.0, 1.5, 3.5, 5.5])
        + np.where(brk < 0.5, 3.5, 0.0)
        + np.where(q12 > 0.5, 3.5, 0.0)
        + float(w["w_lhb"]) * pwl(gcol(df, "t2_bsub_lhb_net_mkt_bps"), [-3.0, 0.0, 3.0, 9.0], [0.0, 1.0, 2.5, 4.0])
    )
    p1 = p1_raw * float(w["w_thm"])

    # P2: Theme Cold-Start Novelty, Sub-vs-SW2 Scissors & Fresh KPL Ticker
    p2_raw = (
        pwl(gcol(df, "t2_csub_zt1_prev5"), [0.0, 4.0, 10.0, 20.0], [5.5, 3.5, 1.0, 0.0])
        + pwl(gcol(df, "t2_sw2_cold_ign"), [0.0, 1.0, 2.5, 4.5], [0.0, 1.5, 3.5, 5.0])
        + pwl(gcol(df, "ix_cold_x_lowpos60"), [0.0, 0.6, 2.0, 4.0], [0.0, 1.5, 3.5, 5.0])
        + pwl(gcol(df, "t2_scis_t2"), [-5.0, 0.0, 5.0, 12.0], [0.0, 1.5, 3.0, 4.5])
        + pwl(gcol(df, "kpl_stk_hit_20d"), [0.0, 1.0, 3.0], [4.5, 1.5, 0.0])
    )
    p2 = p2_raw * float(w["w_cold"])

    # P3: Intra-Theme Catch-Up, Clean Low Launch Base & Anti-Lasa Crowding
    p3_raw = (
        pwl(gcol(df, "ix_rel_lag_10d"), [-0.12, -0.02, 0.04, 0.10, 0.18], [0.0, 3.0, 7.0, 10.5, 13.5])
        + pwl(gcol(df, "dist_ma60"), [-0.15, 0.0, 0.07, 0.16, 0.28, 0.42], [10.0, 8.5, 5.5, 2.5, 0.5, 0.0])
        + pwl(gcol(df, "prev_pos_60d_box"), [0.05, 0.22, 0.42, 0.65], [7.5, 6.0, 3.0, 0.0])
        + pwl(gcol(df, "real_turn_20d"), [0.5, 2.5, 5.5, 10.0, 16.0], [6.5, 5.0, 2.5, 0.5, 0.0])
        + pwl(gcol(df, "lhb_lasa_5d_max"), [0.0, 0.5, 5.0, 14.0], [4.5, 2.5, 1.0, 0.0])
        + pwl(gcol(df, "amt_ratio_1d"), [0.6, 1.4, 2.8, 5.0], [0.0, 1.5, 3.5, 5.0])
    )
    p3 = p3_raw * float(w["w_pos"])

    # P4: Optional Institutional/Research Core (zeroed by default post-R4 de-mining)
    p4_raw = (
        pwl(gcol(df, "stk_real_fmv_mkt_ratio"), [0.15, 0.50, 1.2, 2.5], [0.0, 2.0, 4.0, 5.5])
        + pwl(gcol(df, "top50_pm_cnt"), [0.0, 1.0, 3.0, 6.0], [0.0, 1.5, 3.0, 4.5])
        + pwl(gcol(df, "stk_rep_60d"), [0.0, 1.0, 3.0, 7.0], [0.0, 1.5, 3.0, 4.0])
        + pwl(gcol(df, "stk_amt_mkt_bps"), [2.0, 6.0, 13.0, 25.0], [0.0, 2.0, 4.0, 5.5])
    )
    p4 = p4_raw * float(w["w_core"])

    # P5: Mode-Separated Board-Normalized Causal Entry Acceptance
    # STRICT PIT: MODE_A uses ONLY <= T+1 09:25 open auction; MODE_B uses T+1 close & T+2 09:25.
    if buy_mode == "MODE_A":
        p5_raw = (
            pwl(gcol(df, "t1_op_ret") / lim10, [-0.05, -0.02, 0.015, 0.032, 0.06], [4.5, 8.5, 7.5, 2.5, 0.0])
            + pwl(gcol(df, "t1_op_vs_ma5") / lim10, [-0.02, 0.04, 0.09, 0.16], [7.5, 6.0, 2.5, 0.0])
            + pwl(gcol(df, "stk_seal_to_fmv_pct"), [0.05, 0.28, 0.90, 2.2, 5.0], [4.0, 6.5, 4.5, 1.0, 0.0])
            + pwl(gcol(df, "t1_mkt_yizi_0925"), [0.0, 2.0, 6.0, 14.0], [0.0, 1.5, 3.0, 4.5])
        )
    else:
        p5_raw = (
            np.where(gcol(df, "t1_is_zt") < 0.5, 8.0, -25.0)
            + pwl(gcol(df, "t1_cl_ret") / lim10, [-0.06, -0.01, 0.02, 0.055, 0.09, 0.11], [0.0, 4.5, 7.5, 8.5, 7.0, 0.0])
            + pwl(gcol(df, "t2_op_ret") / lim10, [-0.04, -0.02, 0.005, 0.016, 0.04], [2.0, 7.5, 7.0, 2.0, 0.0])
            + pwl(gcol(df, "stk_seal_to_fmv_pct"), [0.05, 0.28, 0.90, 2.2, 5.0], [3.5, 5.5, 4.0, 1.0, 0.0])
        )
    p5 = p5_raw * float(w["w_ent"])

    # P7: Positive-Only Market Concentration & Liquidity Expansion
    p7_raw = (
        pwl(gcol(df, "reg_heat_hhi_20d"), [0.02, 0.045, 0.08], [0.0, 2.0, 4.5])
        + pwl(gcol(df, "mkt_amt_surge_20d"), [0.85, 1.05, 1.30], [0.0, 1.5, 3.5])
    )
    p7 = p7_raw * float(w["w_mkt"])

    sc_scale = 0.62 / (1.0 + 0.02 * float(w["w_lhb"]) + 0.08 * float(w["w_core"]))
    trunk = sc_scale * (p1 + p2 + p3 + p4 + p5 + p7)

    # P6: Buwen's Policy Super-Amplifier (gated smoothly on Trunk quality)
    if use_policy:
        amp_gate = np.clip((trunk - 45.0) / 14.0, 0.0, 1.0)
        p6_raw = (
            pwl(gcol(df, "pol_macro_amp"), [0.0, 0.7, 1.3, 2.1, 3.0], [0.0, 1.5, 4.5, 8.5, 11.0])
            + pwl(np.maximum(gcol(df, "pol_rd029_win20d"), gcol(df, "pol_s1_ge60_win")), [0.0, 1.0], [0.0, 3.0])
            + pwl(gcol(df, "pol_sec_match_5d"), [0.0, 0.6, 1.8], [0.0, 1.5, 3.5])
            + pwl(gcol(df, "ix_pol_x_cold"), [0.0, 0.8, 2.2], [0.0, 1.0, 2.5])
        )
        p6 = amp_gate * p6_raw * float(w["w_pol"])
    else:
        p6 = np.zeros(len(df), dtype=np.float64)

    total = np.round(trunk + p6, 1)
    tie = np.round(p3 + p5 + 0.5 * p2, 1)
    return pd.DataFrame({
        "p1_theme_main": np.round(p1, 1), "p2_cold_scis": np.round(p2, 1), "p3_lag_lowpos": np.round(p3, 1),
        "p4_inst_anti": np.round(p4, 1), "p5_entry_acc": np.round(p5, 1), "p6_pol_amp": np.round(p6, 1),
        "p7_mkt_pulse": np.round(p7, 1), "trunk_w7b": np.round(trunk, 1), "sc_w7b": total, "tie_w7b": tie,
    }, index=df.index)

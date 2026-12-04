#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w8b_scorecards.py — Atomic Golden-92 + W7B Cold-Start/Dragon-1 + Clean Policy Scorecards."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from w8b_common import gcol, pwl

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def compute_w8b_firstboard_score(
    df: pd.DataFrame,
    buy_mode: str = "MODE_B",
    use_policy: bool = True,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Rebuilt W7B Theme Cold-Start & Dragon-1 First-Board scorecard using ONLY Golden-92 + W7B Cold/Dragon1 + Clean Policy."""
    w = {"w_thm": 1.0, "w_cold": 1.0, "w_pos": 1.0, "w_ent": 1.0, "w_pol": 1.0, **(weights or {})}
    is20 = gcol(df, "is_20cm") > 0.5
    lim10 = np.where(is20, 2.0, 1.0)

    # Pillar A: Golden-92 Theme Mainline Reflexivity & Non-Break
    p_thm = (
        pwl(gcol(df, "t2_dual_sp2"), [-0.2, 0.2, 0.6, 1.3], [0.0, 2.5, 5.5, 8.0])
        + pwl(gcol(df, "t2_scis_t4"), [-5.0, 0.0, 6.0, 15.0], [0.0, 2.0, 4.5, 7.0])
        + pwl(gcol(df, "t2_bsub_t4_nb"), [44.0, 52.0, 60.0, 72.0], [0.0, 2.0, 4.5, 6.5])
        + pwl(gcol(df, "t2_bsub_ex10_prior"), [-0.04, 0.02, 0.08, 0.16], [5.5, 3.5, 1.0, 0.0])
        + pwl(gcol(df, "t2_la_mkt_q2_cnt"), [0.0, 2.0, 5.0, 10.0], [0.0, 1.5, 3.5, 5.5])
        + np.where(gcol(df, "t2_any_brk") < 0.5, 4.0, 0.0)
        + np.where(gcol(df, "t2_any_q1q2_nobrk") > 0.5, 3.5, 0.0)
    ) * float(w["w_thm"])

    # Pillar B: W7B Cold-Start Novelty & Fresh Dragon-1 Positioning (signs verified in IS+VAL Atlas!)
    cold_low = gcol(df, "ix_cold_x_lowpos60")
    cold_ign = np.maximum(gcol(df, "t2_bsub_cold_ign"), gcol(df, "kpl_best_cold_ign"))
    p_cold = (
        pwl(cold_ign, [0.0, 1.5, 4.0, 8.0], [0.0, 2.0, 4.5, 6.5])
        + pwl(cold_low, [0.0, 0.6, 2.0, 4.0], [0.0, 2.0, 4.5, 6.5])
        + pwl(gcol(df, "ix_rel_lag_10d"), [-0.12, -0.02, 0.04, 0.12], [0.0, 3.0, 6.5, 9.5])
        + pwl(gcol(df, "ix_sp_x_lowpos60"), [-0.1, 0.1, 0.4, 0.8], [0.0, 2.0, 4.5, 6.5])
        + pwl(gcol(df, "kpl_stk_hit_20d"), [0.0, 1.0, 3.0], [5.0, 1.5, 0.0])
        + pwl(gcol(df, "kpl_best_max_board"), [0.0, 2.0, 4.0, 7.0], [4.0, 3.5, 1.5, 0.0])
        + pwl(gcol(df, "kpl_best_early_ratio"), [0.0, 0.35, 0.70, 1.0], [4.5, 3.5, 1.0, 0.0])
    ) * float(w["w_cold"])

    # Pillar C: Golden-92 Low Launch Base & Clean Turnover/Chips
    p_pos = (
        pwl(gcol(df, "dist_ma60"), [-0.15, 0.0, 0.08, 0.18, 0.32], [11.0, 9.0, 5.5, 2.0, 0.0])
        + pwl(gcol(df, "prev_pos_60d_box"), [0.05, 0.22, 0.42, 0.65], [8.0, 6.5, 3.0, 0.0])
        + pwl(gcol(df, "real_turn_20d"), [0.5, 2.5, 5.5, 10.0, 16.0], [6.5, 5.0, 2.5, 0.5, 0.0])
        + pwl(gcol(df, "stk_seal_to_fmv_pct"), [0.05, 0.30, 1.0, 2.5, 5.5], [4.5, 6.5, 4.0, 1.0, 0.0])
        + pwl(gcol(df, "lhb_lasa_5d_max"), [0.0, 0.5, 5.0, 14.0], [4.5, 2.5, 1.0, 0.0])
    ) * float(w["w_pos"])

    # Pillar D: Mode-Separated Causal Entry Acceptance (strictly ZERO T+1 close leakage in MODE_A!)
    if buy_mode == "MODE_A":
        p_ent = (
            pwl(gcol(df, "t1_op_ret") / lim10, [-0.05, -0.02, 0.015, 0.032, 0.06], [4.5, 8.5, 7.5, 2.5, 0.0])
            + pwl(gcol(df, "t1_op_vs_ma5") / lim10, [-0.02, 0.04, 0.09, 0.16], [7.5, 6.0, 2.5, 0.0])
        ) * float(w["w_ent"])
    else:
        p_ent = (
            np.where(gcol(df, "t1_is_zt") < 0.5, 8.0, -25.0)
            + pwl(gcol(df, "t1_cl_ret") / lim10, [-0.06, -0.01, 0.02, 0.055, 0.09, 0.11], [0.0, 4.5, 7.5, 8.5, 7.0, 0.0])
            + pwl(gcol(df, "t2_op_ret") / lim10, [-0.04, -0.02, 0.005, 0.016, 0.04], [2.0, 7.5, 7.0, 2.0, 0.0])
        ) * float(w["w_ent"])

    trunk = 0.68 * (p_thm + p_cold + p_pos + p_ent)

    # Pillar E: Bug-Free Clean Policy Amplifier (gated smoothly on trunk quality)
    if use_policy:
        amp_gate = np.clip((trunk - 45.0) / 14.0, 0.0, 1.0)
        p_sup = gcol(df, "pol_clean_super")
        p_sec = gcol(df, "pol_clean_sec")
        p_s1s = gcol(df, "pol_clean_s1_sec")
        ix_pc = np.where(p_sec > 0, p_sup * np.log1p(np.maximum(0.0, cold_ign)), 0.0)
        p_pol = amp_gate * float(w["w_pol"]) * (
            pwl(np.where(p_sec > 0, p_sup, 0.0), [0.0, 2.5, 4.5, 7.0], [0.0, 2.5, 6.0, 9.5])
            + pwl(p_s1s, [0.0, 1.0], [0.0, 3.5])
            + pwl(ix_pc, [0.0, 3.0, 8.0], [0.0, 2.0, 4.5])
        )
    else:
        p_pol = np.zeros(len(df), dtype=np.float64)

    total = np.round(trunk + p_pol, 1)
    tie = np.round(p_pos + p_ent + 0.5 * p_cold, 1)
    return pd.DataFrame({"trunk": np.round(trunk, 1), "sc_w8b_fb": total, "tie_w8b_fb": tie}, index=df.index)


def compute_shared_s23_golden_delta(df: pd.DataFrame, wm: float = 1.0) -> np.ndarray:
    """Shared Golden-92 universal + de-mining score delta for S2 & S3 (NO S2_L20_DM_Soft!)."""
    if abs(wm) < 1e-12:
        return np.zeros(len(df), dtype=np.float64)
    d = (
        pwl(gcol(df, "d2_hr30_t", 1.3), [0.85, 1.30, 1.75], [-0.4, 0.0, 0.5])
        + pwl(gcol(df, "t2_la_mkt_q2_cnt", 3.0), [0.0, 3.0, 7.0], [-0.3, 0.0, 0.5])
        + pwl(gcol(df, "t2_dual_sp2", 0.0), [-0.3, 0.0, 0.4], [-0.3, 0.0, 0.4])
        - pwl(gcol(df, "t2_bsub_ex10_prior", 0.0), [0.05, 0.14], [0.0, 0.5])
        - pwl(gcol(df, "t2_bsub_ir_z60", 0.0), [1.5, 3.2], [0.0, 0.6])
        - pwl(gcol(df, "t1_dist_ma60", 0.05), [0.22, 0.45], [0.0, 0.6])
        - pwl(gcol(df, "d1_real_turn", 3.0), [8.0, 16.0], [0.0, 0.5])
    )
    return float(wm) * d

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s42_variants.py — Independent variant scoring, empty-day refill audit & 50x perturbation."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

VARIANTS_1TO2 = [
    "BASE",
    "R1_RevBonus_8", "R1_RevBonus_15", "R1_RevBonus_25",
    "R2_Top20Pen_8", "R2_Top20Pen_15", "R2_Top20Pen_25", "R2_Top20Drop",
    "R2_MidPen_15", "R2_Ge50Pen_15",
    "R3_RevTilt_Mild", "R3_RevTilt_Strong", "R3_RevTilt_XStrong",
]

VARIANTS_2TO3 = [
    "BASE",
    "U1_MidPen_6", "U1_MidPen_10", "U1_MidPen_15", "U1_MidDrop",
    "U2_Siphon_q67_Pen6", "U2_Siphon_q67_Pen10", "U2_Siphon_q67_Pen15",
    "U2_Siphon_q80_Pen6", "U2_Siphon_q80_Pen10", "U2_Siphon_q80_Pen15",
    "U3_UShapeTilt_Mild", "U3_UShapeTilt_Med", "U3_UShapeTilt_Strong",
    "U4_Combo_PureSub_q67", "U4_Combo_PureSub_q80", "U4_Combo_PureSub_q80_6", "U4_Combo_WithBonus",
]

VARIANTS_3TO4_4TO5 = [
    "BASE",
    "F1_DropWeak50",
    "F2_WeakPen_5", "F2_WeakPen_10",
    "F3_MktWeakPen_5", "F3_MktWeakPen_10",
]


def compute_delta_mask(
    df: pd.DataFrame,
    strat: str,
    var_name: str,
    dev_thr: dict[str, float],
    pert: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Compute (score_delta, keep_mask, trigger_count) independently for ONE strategy & variant.
    pert = [cut_mid_shift, cut_top_shift, mkt_q_mult, mag_mult_bonus, mag_mult_pen]
    """
    n = len(df)
    delta = np.zeros(n, dtype=np.float64)
    mask = np.ones(n, dtype=bool)
    if var_name == "BASE":
        return delta, mask, 0

    p = pert if pert is not None else np.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    c_mid = 0.50 + float(p[0])
    c_top = 0.80 + float(p[1])
    m_mult = float(p[2])
    b_mult = float(p[3])
    p_mult = float(p[4])

    t4p = df["t4_pct"].to_numpy(float)
    mnet = df["mkt_big_core_net"].to_numpy(float)
    top5 = df["top5_t4"].to_numpy(float)
    q67 = dev_thr["mkt_big_core_net_q67"] * m_mult
    q80 = dev_thr["mkt_big_core_net_q80"] * m_mult
    tq33 = dev_thr["top5_t4_q33"] * m_mult

    if strat == "1to2":
        if var_name.startswith("R1_RevBonus_"):
            pts = float(var_name.rsplit("_", 1)[1]) * b_mult
            hit = t4p < c_mid
            delta[hit] = pts
        elif var_name.startswith("R2_Top20Pen_"):
            pts = float(var_name.rsplit("_", 1)[1]) * p_mult
            hit = t4p >= c_top
            delta[hit] = -pts
        elif var_name == "R2_Top20Drop":
            hit = t4p >= c_top
            mask &= ~hit
        elif var_name == "R2_MidPen_15":
            hit = (t4p >= c_mid) & (t4p < c_top)
            delta[hit] = -15.0 * p_mult
        elif var_name == "R2_Ge50Pen_15":
            hit = t4p >= c_mid
            delta[hit] = -15.0 * p_mult
        elif var_name == "R3_RevTilt_Mild":
            delta = np.where(t4p < c_mid, 8.0 * b_mult, np.where(t4p >= c_top, -8.0 * p_mult, 0.0))
            hit = (t4p < c_mid) | (t4p >= c_top)
        elif var_name == "R3_RevTilt_Strong":
            delta = np.where(t4p < c_mid, 15.0 * b_mult, np.where(t4p >= c_top, -15.0 * p_mult, 0.0))
            hit = (t4p < c_mid) | (t4p >= c_top)
        elif var_name == "R3_RevTilt_XStrong":
            delta = np.where(t4p < c_mid, 25.0 * b_mult, np.where(t4p >= c_top, -25.0 * p_mult, 0.0))
            hit = (t4p < c_mid) | (t4p >= c_top)
        else:
            raise ValueError(var_name)
        return delta, mask, int(np.sum(hit))

    if strat == "2to3":
        is_mid = (t4p >= c_mid) & (t4p < c_top)
        if var_name.startswith("U1_MidPen_"):
            pts = float(var_name.rsplit("_", 1)[1]) * p_mult
            hit = is_mid
            delta[hit] = -pts
        elif var_name == "U1_MidDrop":
            hit = is_mid
            mask &= ~hit
        elif var_name.startswith("U2_Siphon_q67_Pen"):
            pts = float(var_name.split("Pen")[1]) * p_mult
            hit = mnet > q67
            delta[hit] = -pts
        elif var_name.startswith("U2_Siphon_q80_Pen"):
            pts = float(var_name.split("Pen")[1]) * p_mult
            hit = mnet > q80
            delta[hit] = -pts
        elif var_name == "U3_UShapeTilt_Mild":
            delta = np.where(is_mid, -6.0 * p_mult, 6.0 * b_mult)
            hit = np.ones(n, dtype=bool)
        elif var_name == "U3_UShapeTilt_Med":
            delta = np.where(is_mid, -10.0 * p_mult, 10.0 * b_mult)
            hit = np.ones(n, dtype=bool)
        elif var_name == "U3_UShapeTilt_Strong":
            delta = np.where(is_mid, -15.0 * p_mult, 15.0 * b_mult)
            hit = np.ones(n, dtype=bool)
        elif var_name == "U4_Combo_PureSub_q67":
            s_hit = mnet > q67
            delta = np.where(is_mid, -10.0 * p_mult, 0.0) + np.where(s_hit, -10.0 * p_mult, 0.0)
            hit = is_mid | s_hit
        elif var_name == "U4_Combo_PureSub_q80":
            s_hit = mnet > q80
            delta = np.where(is_mid, -10.0 * p_mult, 0.0) + np.where(s_hit, -10.0 * p_mult, 0.0)
            hit = is_mid | s_hit
        elif var_name == "U4_Combo_PureSub_q80_6":
            s_hit = mnet > q80
            delta = np.where(is_mid, -6.0 * p_mult, 0.0) + np.where(s_hit, -6.0 * p_mult, 0.0)
            hit = is_mid | s_hit
        elif var_name == "U4_Combo_WithBonus":
            s_hit = mnet > q80
            delta = np.where(is_mid, -10.0 * p_mult, 10.0 * b_mult) + np.where(s_hit, -10.0 * p_mult, 0.0)
            hit = np.ones(n, dtype=bool)
        else:
            raise ValueError(var_name)
        return delta, mask, int(np.sum(hit))

    # 3to4 / 4to5
    if var_name == "F1_DropWeak50":
        hit = t4p < c_mid
        mask &= ~hit
    elif var_name.startswith("F2_WeakPen_"):
        pts = float(var_name.rsplit("_", 1)[1]) * p_mult
        hit = t4p < c_mid
        delta[hit] = -pts
    elif var_name.startswith("F3_MktWeakPen_"):
        pts = float(var_name.rsplit("_", 1)[1]) * p_mult
        hit = top5 < tq33
        delta[hit] = -pts
    else:
        raise ValueError(var_name)
    return delta, mask, int(np.sum(hit))

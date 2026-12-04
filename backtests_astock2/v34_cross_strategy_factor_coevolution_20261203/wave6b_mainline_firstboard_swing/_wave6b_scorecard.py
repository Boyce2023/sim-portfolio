#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_scorecard.py — Single-source pure continuous 0.1-pt PWL scorecard for Wave 6B."""
from __future__ import annotations

import copy
import sys
from typing import Any

import numpy as np
import pandas as pd

from _wave6b_common import gcol, pwl

assert "yfinance" not in sys.modules, "D12 VIOLATION"

DEFAULT_PARAMS: dict[str, Any] = {
    "buy_mode": "MODE_B",
    "w_launch": 1.0,
    "w_theme": 1.0,
    "w_sponsor": 1.0,
    "w_entry": 1.0,
    "w_wash": 1.0,          # Washout-to-first-board coiling (ret_5d_ex_t0 + up_days_5d)
    "w_r5_theme": 0.0,      # Optional R5 live-theme-surge extension (ablated in R5)
    "w_mkt_appetite": 0.0,  # Optional market appetite (ablated in R5)
    "ix_boost_w": 0.0,      # Optional 2nd-order lag boost (ablated in R5)
    "w_demine": 1.30,
    "bcn_peak": 5.0,
    "sp1_w": 6.5,
    "ext_zt_w": 6.0,
    "top50_w": 5.5,
    "t1_cl_sweet_w": 8.5,
    "demine_lasa_w": 9.0,
    "demine_brk_w": 7.0,
    "demine_turn_w": 8.0,
    "demine_ext_w": 10.0,
    "demine_seal_w": 7.0,
    "demine_thmex10_w": 9.0,
    "demine_early_w": 6.5,
    "demine_news_w": 4.5,
    "op_penalty_w": 1.0,
}


def compute_wave6b_scorecard(
    df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    return_parts: bool = False,
) -> np.ndarray | pd.DataFrame:
    """Pure 0.1-pt continuous PWL scorecard (0..100). Cross-regime verified, zero raw yuan, zero financial."""
    p = copy.deepcopy(DEFAULT_PARAMS)
    if params:
        p.update(params)

    buy_mode = str(p.get("buy_mode", "MODE_B"))
    is20 = gcol(df, "is_20cm", 0.0) > 0.5
    lim = np.where(is20, 0.20, 0.10)

    dist60 = gcol(df, "dist_ma60", 0.15)
    dist60_adj = dist60 - np.where(is20, 0.08, 0.0)
    ret20_ex = gcol(df, "ret_20d_ex_t0", 0.10)
    prev_pos60 = gcol(df, "prev_pos_60d_box", 0.50)
    prev_t = gcol(df, "prev_turn", 4.0) / np.where(is20, 1.4, 1.0)
    real_t = gcol(df, "real_turn_pct", 10.0) / np.where(is20, 1.45, 1.0)
    op_vs_ma5 = gcol(df, "t1_op_vs_ma5", 0.09)
    op_ma5_adj = op_vs_ma5 - np.where(is20, 0.05, 0.0)

    # --- Pillar 1: Low-Launch Coiled Base ---
    sc_launch = (
        pwl(dist60_adj, [-0.15, 0.04, 0.12, 0.22, 0.35], [8.5, 8.5, 5.0, 2.0, 0.0])
        + pwl(ret20_ex, [-0.25, 0.02, 0.12, 0.26], [5.5, 5.5, 2.2, 0.0])
        + pwl(prev_pos60, [0.10, 0.35, 0.60, 0.85], [4.5, 4.0, 1.8, 0.0])
        + pwl(prev_t, [1.2, 3.0, 6.0, 10.5], [5.5, 4.5, 2.0, 0.0])
    ) * float(p["w_launch"])

    # --- Pillar 1b: Washout-to-First-Board Coiling (Salvaged Short-Term Pullback) ---
    ret5_ex = gcol(df, "ret_5d_ex_t0", 0.0)
    up5 = gcol(df, "up_days_5d", 2.0)
    sc_wash = float(p["w_wash"]) * (
        pwl(ret5_ex, [-0.10, -0.03, 0.01, 0.06], [4.5, 3.2, 1.2, 0.0])
        + pwl(up5, [1.0, 2.0, 3.5, 5.0], [3.0, 1.8, 0.4, 0.0])
    )

    # --- Pillar 2: Cross-Regime Table 2 Mainline Reflexivity, Breadth & Beacon ---
    sp1 = gcol(df, "t2_bsub_sp1", 0.3)
    ext_zt = gcol(df, "t2_dual_ext_zt_sh", 0.0)
    bcn_net = gcol(df, "t2_bcn_rel_net_mkt_bps_max", 0.0)
    otop1 = gcol(df, "t2_bsub_other_top1_r1", 0.03)
    t4chg = gcol(df, "t2_bsub_t4_chg3", 0.0)
    bp, spw, exw = float(p["bcn_peak"]), float(p["sp1_w"]), float(p["ext_zt_w"])
    sc_theme = (
        pwl(sp1, [0.10, 0.35, 0.65], [0.0, spw * 0.5, spw])
        + pwl(ext_zt, [0.0, 0.04, 0.10, 0.22], [0.0, exw * 0.35, exw, exw])
        + pwl(bcn_net, [0.0, 0.10, 0.30, 0.65, 1.80], [0.0, bp * 0.5, bp, bp * 0.6, bp * 0.3])
        + pwl(otop1, [0.02, 0.04, 0.055, 0.08], [0.0, 1.2, 3.0, 2.8])
        + pwl(t4chg, [-5.0, 0.0, 6.0, 16.0], [0.0, 1.0, 2.5, 3.0])
        + float(p["w_r5_theme"]) * (
            pwl(gcol(df, "t2_bsub_theme_r1", 0.02), [0.005, 0.022, 0.045], [0.0, 2.5, 5.0])
            + pwl(gcol(df, "t2_sw2_other_top1_r1", 0.045), [0.03, 0.055, 0.08], [0.0, 2.0, 4.5])
            + pwl(gcol(df, "t2_bsub_el20_2d", 2.0), [1.0, 4.0, 8.0], [0.0, 2.0, 3.0])
        )
    ) * float(p["w_theme"])

    # --- Pillar 3: Institutional Sponsorship & Natural First-Board Seal ---
    fmv_r = gcol(df, "stk_fmv_mkt_ratio", 0.5)
    t50 = gcol(df, "top50_pm_cnt", 0.0)
    fh_pct = gcol(df, "fund_hold_pct_float", 0.0)
    seal_fmv = gcol(df, "stk_seal_to_fmv_pct", 1.0)
    t5w = float(p["top50_w"])
    sc_sponsor = (
        pwl(t50, [0.0, 1.0, 2.0, 5.0], [0.0, t5w * 0.5, t5w, t5w * 0.9])
        + pwl(fh_pct, [0.2, 1.5, 5.0, 15.0], [0.0, 1.5, 2.8, 2.8])
        + pwl(fmv_r, [0.20, 0.50, 1.10, 2.50], [0.0, 1.0, 2.2, 2.5])
        + pwl(seal_fmv, [0.05, 0.40, 1.00, 2.20], [4.5, 4.0, 2.0, 0.0])
        + float(p["ix_boost_w"]) * (
            pwl(gcol(df, "ix_rel_lag_10d", 0.0), [-0.05, 0.03, 0.11, 0.22], [0.0, 1.5, 4.0, 5.0])
            + pwl(gcol(df, "ix_sp_x_lowpos60", 0.1), [0.05, 0.12, 0.24], [0.0, 1.8, 3.5])
        )
    ) * float(p["w_sponsor"])

    # --- Pillar 4: Strictly Causal Entry Cushion ---
    op_lim = gcol(df, "t1_op_vs_lim", 0.10)
    if buy_mode == "MODE_A":
        sc_entry = (
            pwl(op_ma5_adj, [0.03, 0.075, 0.115, 0.165], [6.5, 4.8, 2.0, 0.0])
            + pwl(op_lim, [-0.35, -0.05, 0.15, 0.40, 0.65], [1.5, 4.5, 4.5, 2.0, 0.0])
        ) * float(p["w_entry"])
    else:
        cl1_lim = gcol(df, "t1_cl_ret", 0.0) / lim
        op2_lim = gcol(df, "t2_op_ret", 0.0) / lim
        t1zt = gcol(df, "t1_is_zt", 0.0)
        csw = float(p["t1_cl_sweet_w"])
        sc_entry = (
            pwl(cl1_lim, [-0.6, -0.2, 0.08, 0.40, 0.72, 0.92], [0.0, csw * 0.35, csw * 0.76, csw, csw * 0.55, 0.0])
            + pwl(op2_lim, [-0.35, -0.05, 0.15, 0.40, 0.65], [1.2, 3.0, 3.0, 1.2, 0.0])
            - np.where(t1zt > 0.5, 8.0, 0.0)
        ) * float(p["w_entry"])

    sc_mkt = float(p["w_mkt_appetite"]) * pwl(gcol(df, "mkt_up_ratio", 0.5), [0.22, 0.38, 0.55, 0.75], [0.0, 2.5, 5.0, 6.0])

    # --- Reverse De-Mining (Bull+Bear Verified, Zero Bear-Market Bias) ---
    lasa5 = gcol(df, "lhb_lasa_5d_max", 0.0)
    brk12 = np.maximum(gcol(df, "t2_dual_trans_12_brk", 0.0), gcol(df, "t2_bsub_brk", 0.0))
    th_ex10 = gcol(df, "t2_dual_ex10_prior", 0.0)
    early_r = gcol(df, "t2_bsub_early_r", 0.35)
    news_z7 = gcol(df, "t2_sw2_news_z7", 0.0)
    sc_demine = float(p["w_demine"]) * (
        pwl(lasa5, [4.0, 10.0, 20.0, 35.0], [0.0, float(p["demine_lasa_w"]) * 0.4, float(p["demine_lasa_w"]) * 0.75, float(p["demine_lasa_w"])])
        + brk12 * float(p["demine_brk_w"])
        + pwl(real_t, [14.0, 20.0, 28.0, 40.0], [0.0, float(p["demine_turn_w"]) * 0.35, float(p["demine_turn_w"]) * 0.75, float(p["demine_turn_w"])])
        + pwl(dist60_adj, [0.16, 0.24, 0.34, 0.50], [0.0, float(p["demine_ext_w"]) * 0.35, float(p["demine_ext_w"]) * 0.75, float(p["demine_ext_w"])])
        + pwl(seal_fmv, [1.2, 2.0, 3.2, 5.0], [0.0, float(p["demine_seal_w"]) * 0.4, float(p["demine_seal_w"]) * 0.8, float(p["demine_seal_w"])])
        + pwl(th_ex10, [0.03, 0.07, 0.12, 0.18], [0.0, float(p["demine_thmex10_w"]) * 0.35, float(p["demine_thmex10_w"]) * 0.75, float(p["demine_thmex10_w"])])
        + pwl(early_r, [0.35, 0.50, 0.65, 0.85], [0.0, float(p["demine_early_w"]) * 0.35, float(p["demine_early_w"]) * 0.75, float(p["demine_early_w"])])
        + pwl(news_z7, [0.8, 1.8, 3.0], [0.0, float(p["demine_news_w"]) * 0.5, float(p["demine_news_w"])])
        + pwl(op_ma5_adj, [0.10, 0.13, 0.16, 0.22], [0.0, 2.0, 5.0, 8.0]) * float(p["op_penalty_w"])
    )

    sc_pos = np.round((sc_launch + sc_theme + sc_sponsor + sc_entry + sc_mkt) * 1.2122 + sc_wash * 0.95, 1)
    sc_total = np.round(np.clip(sc_pos - sc_demine, 0.0, 100.0), 1)
    if not return_parts:
        return sc_total
    return pd.DataFrame({
        "sc_launch": np.round(sc_launch, 1),
        "sc_wash": np.round(sc_wash, 1),
        "sc_theme": np.round(sc_theme, 1),
        "sc_sponsor": np.round(sc_sponsor, 1),
        "sc_entry": np.round(sc_entry, 1),
        "sc_pos": sc_pos,
        "sc_demine": np.round(sc_demine, 1),
        "sc_total": sc_total,
    }, index=df.index)

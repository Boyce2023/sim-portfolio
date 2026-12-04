#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_buwen_scorer.py — Frozen 14-DOF continuous pwl() scorer for Buwen's 4 dynamic 20cm logics (zero static industries)."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


DEFAULT_PARAMS: dict[str, float] = {
    # Logic A (3)
    "w_us_bear": 6.0,
    "us_dd_thr": -0.025,
    "w_us_bounce": 5.0,
    # Logic B (3)
    "w_def_pen": 4.0,
    "w_kpl_money": 5.0,
    "w_kpl_air": 2.0,
    # Logic C (3)
    "w_micro_pen": 3.5,
    "w_chip_tilt": 2.0,
    "op_mid": -0.02,
    # Logic D (4 + thr = 5) -> total 14 tuned DOFs
    "w_old_lead": 2.5,
    "w_core_drag": 3.0,
    "w_inst_lhb": 2.0,
    "w_zsxq_fund": 3.5,
    "thr": 7.5,
}


def compute_buwen_scores(
    df: pd.DataFrame,
    params: dict[str, float] | None = None,
    active_logics: set[str] | None = None,
    drops: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-logic and fused continuous scores (14 tunable DOFs, zero ML, zero static industries)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    act = active_logics if active_logics is not None else {"A", "B", "C", "D"}
    dr = drops or set()

    # Logic A: US tech cycle bear switch + bilateral post-dip resonance (dynamic theme_us_corr_60d)
    smh_ma = df["smh_vs_ma20"].fillna(0.0).to_numpy(float)
    smh_dd = df["smh_dd20"].fillna(0.0).to_numpy(float)
    qqq_ma = df["qqq_vs_ma20"].fillna(0.0).to_numpy(float)
    us_corr = df["theme_us_corr_60d"].fillna(0.0).to_numpy(float)
    us_bnc = df["us_post_dip_bounce"].fillna(0.0).to_numpy(float)
    mkt_vol = df["mkt_amt_ratio_20d"].fillna(1.0).to_numpy(float)
    zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)

    bear_sev = pwl(smh_ma, [-0.09, p["us_dd_thr"], 0.0], [1.0, 0.5, 0.0]) * pwl(smh_dd, [-0.15, -0.06, -0.02], [1.0, 0.5, 0.0])
    bear_sev = bear_sev * np.where(qqq_ma < 0.005, 1.0, 0.5)
    tech_beta = 1.0 + np.clip(us_corr, 0.0, 0.6)
    sc_a = np.zeros(len(df), dtype=np.float64)
    if "A" in act and "A_bear" not in dr:
        sc_a -= p["w_us_bear"] * bear_sev * tech_beta
    if "A" in act and "A_bounce" not in dr:
        sc_a += p["w_us_bounce"] * pwl(us_bnc, [0.0, 1.5, 4.0], [0.0, 0.6, 1.0]) * pwl(mkt_vol, [0.95, 1.05, 1.25], [0.0, 0.7, 1.0]) * pwl(zt60, [0.0, 1.0, 3.0], [0.3, 0.8, 1.2])

    # Logic B: Defensive counter-trend exclusion + KPL mainline money confirmation vs cold air-theme
    csi_corr = df["theme_csi_corr_20d"].fillna(0.0).to_numpy(float)
    has_z = (df["dt"] >= "2025-02-13").to_numpy(bool)
    k_mon = df["kpl_ind_money_confirm_5d"].fillna(0.0).to_numpy(float)
    k_flk = df["kpl_flaky_ratio_5d"].fillna(0.4).to_numpy(float)
    k_spb = df["kpl_spiral_break_flag"].eq(True).to_numpy(bool)
    k_msg20 = df["kpl_msg_20d_sum"].fillna(0.0).to_numpy(float)
    op = df["open_ret"].fillna(0.0).to_numpy(float)

    sc_b = np.zeros(len(df), dtype=np.float64)
    if "B" in act and "B_def" not in dr:
        sc_b -= p["w_def_pen"] * pwl(csi_corr, [-0.45, -0.15, 0.05], [1.0, 0.6, 0.0])
    if "B" in act and "B_kpl" not in dr:
        k_pts = p["w_kpl_money"] * pwl(k_mon, [-0.025, 0.0, 0.015], [-1.0, -0.1, 0.85])
        k_pts -= 1.5 * pwl(k_flk, [0.30, 0.55, 0.80], [0.0, 0.5, 1.0]) + np.where(k_spb, 2.0, 0.0)
        sc_b += np.where(has_z & df["kpl_ind_money_confirm_5d"].notna().to_numpy(bool), k_pts, 0.0)
    if "B" in act and "B_air" not in dr:
        is_air = has_z & (k_msg20 <= 1.0) & (op > 0.01)
        sc_b -= p["w_kpl_air"] * is_air.astype(float)

    # Logic C: Dynamic mcap + trailing 45d big-vs-mid chip resistance + smooth open
    mcap_pct = df["mcap_pct_20cm"].fillna(0.5).to_numpy(float)
    big_eff = df["big_vs_mid_eff_d3_45d"].fillna(0.0).to_numpy(float)
    sc_c = np.zeros(len(df), dtype=np.float64)
    if "C" in act and "C_micro" not in dr:
        sc_c -= p["w_micro_pen"] * pwl(mcap_pct, [0.0, 0.15, 0.30], [1.0, 0.5, 0.0])
    if "C" in act and "C_chip" not in dr:
        tilt_sig = pwl(-big_eff, [0.0, 0.015, 0.04], [0.0, 0.6, 1.0])
        mcap_pref = np.where(op >= -0.01, pwl(mcap_pct, [0.25, 0.45, 0.65, 0.85], [0.5, 0.5, -0.5, -1.0]), 0.0)
        sc_c += p["w_chip_tilt"] * tilt_sig * mcap_pref
    if "C" in act and "C_open" not in dr:
        sc_c += pwl(op, [-0.06, p["op_mid"], 0.04, 0.08], [-1.0, 1.5, 1.0, -2.5])

    # Logic D: Old leader memory + Core Dragon + LHB Inst + ZSXQ*Mcap Real-Fund Proxy
    wave250 = df["prev_max_wave_250d"].fillna(0.0).to_numpy(float)
    p_zt_cnt = df["plate_prev_zt_cnt"].fillna(0.0).to_numpy(float)
    amt_rk = df["plate_amt_rank_20cm"].fillna(99.0).to_numpy(float)
    inst_net = df["prev_lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
    z_rep60 = df["zsxq_rep_solid_60d"].fillna(0.0).to_numpy(float)

    sc_d = np.zeros(len(df), dtype=np.float64)
    if "D" in act and "D_old" not in dr:
        sc_d += p["w_old_lead"] * (0.6 * pwl(zt60, [0.0, 1.0, 3.0], [0.0, 0.4, 1.0]) + 0.4 * pwl(wave250, [0.15, 0.45, 1.00], [0.0, 0.5, 1.0]))
    if "D" in act and "D_core" not in dr:
        rk_wt = np.where(amt_rk == 1, 1.0, np.where(amt_rk == 2, 0.4, 0.0))
        sc_d += p["w_core_drag"] * pwl(p_zt_cnt, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * rk_wt
    if "D" in act and "D_inst" not in dr:
        sc_d += p["w_inst_lhb"] * pwl(inst_net, [0.0, 0.4, 0.8, 2.0], [0.0, 0.3, 0.7, 1.0])
    if "D" in act and "D_zsxq" not in dr:
        z_f = pwl(z_rep60, [0.0, 3.0, 8.0, 18.0], [-1.0, -0.3, 0.4, 0.8]) * (0.4 + 0.8 * mcap_pct)
        sc_d += np.where(has_z, p["w_zsxq_fund"] * z_f, 0.0)

    # Fixed physical 20cm tape guard (siphon + first-board non-yizi)
    yz20 = df["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    tape_g = pwl(yz20, [0.0, 1.0, 2.0], [0.0, -2.0, -10.0]) + np.where(
        (df["prev_streak"].to_numpy(float) == 1) & (~df["prev_is_yizi"].eq(True).to_numpy(bool)), 1.5, -2.5
    )
    if "NO_TAPE" in dr:
        tape_g = np.zeros(len(df), dtype=np.float64)

    total = sc_a + sc_b + sc_c + sc_d + tape_g
    return {"total": total, "sc_a": sc_a, "sc_b": sc_b, "sc_c": sc_c, "sc_d": sc_d, "tape_g": tape_g, "hit": total >= p["thr"]}

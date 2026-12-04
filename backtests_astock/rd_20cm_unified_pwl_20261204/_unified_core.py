#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_unified_core.py — Frozen 15-DOF Unified Single-Core Nested PWL Architecture (Branch A + B + C audit)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})


def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* columns: {bad}"


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    """Standard piecewise-linear smooth scorer (0.01 precision)."""
    assert len(xp) == len(fp) and len(xp) >= 2
    assert all(xp[i] < xp[i + 1] for i in range(len(xp) - 1)), "xp must strictly increase"
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)
    return float(res) if np.ndim(x) == 0 else res


DEFAULT_PARAMS: dict[str, float] = {
    "yz20_s1": 0.5,
    "yz20_s2": 1.5,
    "a_op_center": -0.045,
    "a_op_halfw": 0.023,
    "a_sr_k1": 0.05,
    "a_sr_k2": 0.11,
    "a_zt60_k": 2.0,
    "thr_a": 18.0,
    "b_d10st_k": 3.0,
    "b_d10op_k": 0.03,
    "b_pcnt_k1": 2.0,
    "b_pcnt_k2": 4.0,
    "b_pr1_k1": 0.06,
    "b_pr1_k2": 0.09,
    "b_rk5_k": 2.0,
    "b_op_lo": -0.02,
    "b_op_hi": 0.045,
    "b_amt_k1": 1.0,
    "b_amt_k2": 2.5,
    "thr_b": 14.0,
    "off_a": 4.0,
    "res_bonus": 0.5,
}


def compute_unified_scores(
    df: pd.DataFrame,
    params: dict[str, float] | None = None,
    drops: set[str] | None = None,
) -> dict[str, Any]:
    """
    Compute Branch A, Branch B, Branch C continuous pwl() scores & single-core nested max.
    15-DOF Logic Track:
      - Shared demine (1): mkt20_yz0925
      - Branch A (4): open_ret, prev_seal_ratio, prev_zt_cnt_60d, thr_a
      - Branch B (8): d10_max_streak, d10_yizi/open, plate_0925_strong_cnt_ex,
                      prev_ret, d10_ret5_rk, open_ret, stk_amt20_mkt_bps, thr_b
      - Alignment & Cross-Resonance (2): off_a, res_bonus
    """
    assert_no_fwd(df)
    p = {**DEFAULT_PARAMS, **(params or {})}
    dr = drops or set()

    hyg = df["hygiene_std"].to_numpy(bool)
    op = df["open_ret"].to_numpy(float)
    pr1 = df["prev_ret"].fillna(0.0).to_numpy(float)
    p_sr = df["prev_seal_ratio"].fillna(0.5).to_numpy(float)
    p_zt60 = df["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    p_zt120 = df["prev_zt_cnt_120d"].fillna(0.0).to_numpy(float)
    mkt20_yz = df["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    d10_st = df["d10_max_streak"].fillna(0.0).to_numpy(float)
    d10_op = df["d10_open_ret"].fillna(-1.0).to_numpy(float)
    d10_yz = df["d10_yizi_open"].fillna(0.0).to_numpy(float)
    d10_rk5 = df["d10_ret5_rk"].fillna(999.0).to_numpy(float)
    d10_lag = df["d10_lead_lag_5d"].fillna(0.0).to_numpy(float)
    p_str_cnt = df["plate_0925_strong_cnt_ex"].fillna(0.0).to_numpy(float)
    p_str_frac = df["plate_0925_strong_frac_ex"].fillna(0.0).to_numpy(float)
    amt20_bps = df["stk_amt20_mkt_bps"].fillna(0.0).to_numpy(float)
    amt_vs_ma20 = df["stk_amt_vs_ma20"].fillna(0.0).to_numpy(float)
    amt_mkt_bps = df["stk_amt_mkt_bps"].fillna(0.0).to_numpy(float)
    kpl_hit = df["kpl180_hit"].to_numpy() == 1

    # Shared market siphon demine
    demine = np.zeros(len(df), dtype=np.float64)
    if "yz20" not in dr:
        demine += pwl(mkt20_yz, [0.0, p["yz20_s1"], p["yz20_s2"]], [0.0, -2.0, -16.0])

    # Branch A: 20cm first-board weak divergence
    elig_a = hyg & (df["prev_streak"].to_numpy() == 1) & (~df["prev_is_yizi"].fillna(False).to_numpy(bool))
    c_a = p["a_op_center"]
    hw = max(0.008, p["a_op_halfw"])
    raw_a = demine.copy()
    if "a_op" not in dr:
        raw_a += pwl(op, [c_a - 1.7 * hw, c_a - hw, c_a, c_a + 0.65 * hw, c_a + 1.5 * hw], [-10.0, 6.0, 12.0, 8.0, -8.0])
    if "a_sr" not in dr:
        raw_a += pwl(p_sr, [0.0, p["a_sr_k1"], p["a_sr_k2"], p["a_sr_k2"] * 2.0], [7.0, 6.0, 0.0, -10.0])
    if "a_zt60" not in dr:
        raw_a += pwl(p_zt60, [1.0, p["a_zt60_k"], p["a_zt60_k"] * 2.0], [-10.0, 6.0, 8.0])

    # Branch B: 20cm strong follow-effect dragon #2 (non-ZT allowed)
    elig_b = hyg & kpl_hit & (d10_st >= 2) & (~df["prev_is_zt"].fillna(False).to_numpy(bool))
    raw_b = 0.5 * demine
    if "b_d10st" not in dr:
        raw_b += pwl(d10_st, [2.0, p["b_d10st_k"], p["b_d10st_k"] + 1.0, p["b_d10st_k"] + 3.0], [-4.0, 1.0, 3.0, 4.0])
    if "b_d10op" not in dr:
        raw_b += np.where(d10_yz >= 1, 3.0, pwl(d10_op, [-0.04, 0.0, p["b_d10op_k"], p["b_d10op_k"] + 0.04], [-6.0, 0.0, 2.0, 3.0]))
    if "b_pcnt" not in dr:
        raw_b += pwl(p_str_cnt, [0.0, p["b_pcnt_k1"], p["b_pcnt_k2"], 9.0, 16.0], [-6.0, 0.0, 3.0, 1.0, -1.0])
    if "b_pr1" not in dr:
        raw_b += pwl(pr1, [0.03, p["b_pr1_k1"], p["b_pr1_k2"], 0.14, 0.19], [-10.0, 0.0, 4.0, 2.0, -1.0])
    if "b_rk5" not in dr:
        raw_b += pwl(d10_rk5, [1.0, p["b_rk5_k"], p["b_rk5_k"] + 1.0, 6.0], [3.0, 2.0, -2.0, -8.0])
    if "b_op" not in dr:
        raw_b += pwl(op, [p["b_op_lo"] - 0.03, p["b_op_lo"], 0.01, p["b_op_hi"], p["b_op_hi"] + 0.025, p["b_op_hi"] + 0.045], [-6.0, 0.0, 3.0, 4.0, 0.0, -14.0])
    if "b_amt" not in dr:
        raw_b += pwl(amt20_bps, [0.0, p["b_amt_k1"], p["b_amt_k2"], 6.0, 15.0], [-8.0, -1.0, 3.0, 3.0, 0.0])

    # Branch C: 10cm height -> 20cm old monster catch-up (audited inside unified pwl framework)
    elig_c = hyg & kpl_hit & (d10_st >= 2) & (p_zt120 >= 1) & (d10_lag >= 0.05)
    raw_c = (
        pwl(p_zt120, [1.0, 2.0, 4.0, 7.0], [0.0, 4.0, 8.0, 10.0])
        + pwl(d10_st, [2.0, 3.0, 4.0, 6.0], [0.0, 5.0, 6.0, 4.0])
        + pwl(p_str_frac, [0.0, 0.04, 0.10, 0.25], [-4.0, 3.0, 6.0, -4.0])
        + pwl(pr1, [-0.05, 0.02, 0.06, 0.10, 0.16], [-4.0, 1.0, 6.0, 5.0, -4.0])
        + pwl(amt_vs_ma20, [0.5, 1.2, 2.2, 4.0], [-3.0, 3.0, 5.0, -4.0])
        + pwl(d10_lag, [0.05, 0.12, 0.25, 0.50], [-2.0, 4.0, 6.0, 4.0])
        + pwl(op, [-0.05, -0.02, 0.01, 0.04, 0.08], [-4.0, 3.0, 5.0, 2.0, -10.0])
    ) + 0.5 * demine

    hit_a = elig_a & (raw_a >= p["thr_a"])
    hit_b = elig_b & (raw_b >= p["thr_b"])
    hit_c = elig_c & (raw_c >= 26.0)

    # Cross-branch physical resonance bonus (when a candidate also hits another branch's physical core)
    # 1) Branch A stock ALSO sits inside an active 10cm leader + 09:25 plate follow-effect
    # 2) Branch B stock ALSO carries old monster memory (p_zt60 >= 2)
    cross_res = (hit_a & kpl_hit & (d10_st >= 2) & (p_str_cnt >= 2)) | (hit_b & (p_zt60 >= 2))

    ex_a = np.where(hit_a, raw_a - p["thr_a"] + p["off_a"], -1e9)
    ex_b = np.where(hit_b, raw_b - p["thr_b"], -1e9)
    sc_core = np.maximum(ex_a, ex_b)
    hit_u = hit_a | hit_b

    # Unique continuous orthogonal tie-break: stk_amt_mkt_bps * 1e-4 (zero code6 lottery!)
    sc_rank = np.where(hit_u, sc_core + np.where(cross_res, p["res_bonus"], 0.0) + 1e-4 * amt_mkt_bps, -1e9)
    branch_tag = np.where(hit_a & (~hit_b), "A_WeakDiv", np.where(hit_b & (~hit_a), "B_Follow", np.where(hit_a & hit_b, "AB", "NONE")))

    return {
        "hit_a": hit_a, "hit_b": hit_b, "hit_c": hit_c, "hit_u": hit_u,
        "elig_a": elig_a, "elig_b": elig_b, "elig_c": elig_c,
        "raw_a": raw_a, "raw_b": raw_b, "raw_c": raw_c,
        "sc_core": sc_core, "sc_rank": sc_rank,
        "cross_res": cross_res, "branch_tag": branch_tag,
        "tiebreak": amt_mkt_bps,
    }

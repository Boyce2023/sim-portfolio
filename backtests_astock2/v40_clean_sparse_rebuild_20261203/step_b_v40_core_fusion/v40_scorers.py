#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""v40_scorers.py — Zero-Legacy-Shell, Strictly Causal, Honest-DOF Scorer & Pool Definitions for V4.0."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_1A_COLS = [
    "date", "code6", "name", "sw2", "buyable_t1o", "reg_risk_10d", "is_zt", "is_yizi", "is_20cm",
    "streak", "listed_days", "ret", "ret_5d", "ret_20d", "dist_ma20", "dist_ma60",
    "prev_pos_60d_box", "days_since_prev_zt", "stk_amt_mkt_bps", "real_turn",
    "fund_cnt", "lhb_lasa_5d_max", "climax_mine", "sw2_r5", "sw2_dd120", "mkt_zt20_cnt", "mkt_amt_jump",
]

BASE_1B_COLS = [
    "tox_90d_t1_0925", "pol_macro_shock", "pol_liq_5d", "pol_rescue_5d", "pol_crack_5d",
    "us_cid", "us_scissor_20d", "us_scissor_60d", "us_chain_ex20", "us_chain_r1",
    "t2_bsub_sp1", "t2_bsub_t4", "t2_dual_ext_zt_sh", "t2_bsub_theme_r1", "ix_rel_lag_10d",
]


def build_v40_features(
    df1a: pd.DataFrame,
    df1b: pd.DataFrame,
    mb_t1_cl: np.ndarray,
    mb_t2_op: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build orthogonal physical scalars with zero legacy shells and zero future leakage."""
    g1a = lambda c, d=0.0: np.nan_to_num(df1a[c].to_numpy(np.float32), nan=d)
    g1b = lambda c, d=0.0: np.nan_to_num(df1b[c].to_numpy(np.float32), nan=d)
    return {
        "neg_rturn": -g1a("real_turn", 10.0),
        "rturn_cap3": -np.maximum(g1a("real_turn", 10.0), 3.0),
        "neg_dma60": -g1a("dist_ma60"),
        "neg_pos60": -g1a("prev_pos_60d_box", 0.5),
        "neg_sw2_dd120": -g1a("sw2_dd120"),
        "neg_abps": -np.maximum(g1a("stk_amt_mkt_bps"), 1.0),
        "dzt_log": np.log1p(np.clip(g1a("days_since_prev_zt", 60.0), 0.0, 120.0)),
        "mkt_amt_jump": g1a("mkt_amt_jump", 1.0),
        "mkt_zt20_cnt": g1a("mkt_zt20_cnt"),
        "exo_imp": np.maximum(
            np.maximum(0.0, g1b("pol_macro_shock") + 0.5 * g1b("pol_liq_5d") + 0.5 * g1b("pol_rescue_5d") - 0.5 * g1b("pol_crack_5d")),
            np.where(g1b("us_cid") >= 0, np.maximum(0.0, g1b("us_scissor_60d") * 3.0), 0.0),
        ),
        "t2_dual_ext_zt_sh": g1b("t2_dual_ext_zt_sh"),
        "t2_bsub_theme_r1": g1b("t2_bsub_theme_r1"),
        "t2_bsub_sp1": g1b("t2_bsub_sp1"),
        "ix_rel_lag_10d": g1b("ix_rel_lag_10d"),
        "fund_sweet": -np.abs(np.log1p(np.maximum(g1a("fund_cnt"), 0.0)) - np.log1p(12.0)),
        "mb_t1_cl": np.nan_to_num(mb_t1_cl, nan=0.0),
        "mb_t2_sweet": -np.abs(np.nan_to_num(mb_t2_op, nan=0.0) - 0.005),
    }


def build_v40_pools(
    df1a: pd.DataFrame,
    df1b: pd.DataFrame,
    mb_buy: np.ndarray,
    mb_t1_zt: np.ndarray,
    mb_t1_cl: np.ndarray,
    mb_t2_op: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build all clean, non-crowded orthogonal physical candidate masks."""
    g1a = lambda c, d=0.0: np.nan_to_num(df1a[c].to_numpy(np.float32), nan=d)
    g1b = lambda c, d=0.0: np.nan_to_num(df1b[c].to_numpy(np.float32), nan=d)

    safe = (
        (g1a("buyable_t1o") == 1) & (g1b("tox_90d_t1_0925") == 0)
        & (g1a("reg_risk_10d") == 0) & (g1a("is_yizi") == 0) & (g1a("climax_mine") == 0)
    )

    p_exo_pol = (
        safe & (g1a("lhb_lasa_5d_max") <= 6.0) & (g1a("real_turn") <= 12.0) & (g1a("dist_ma60") <= 0.12)
        & (g1b("pol_macro_shock") >= 0.40) & (g1a("ret") >= 0.025) & (g1a("is_zt") == 0)
    )
    p_exo_pus = (
        safe & (g1a("lhb_lasa_5d_max") <= 6.0) & (g1a("real_turn") <= 12.0) & (g1a("dist_ma60") <= 0.12)
        & (
            (g1b("pol_macro_shock") >= 0.40)
            | ((g1b("us_cid") >= 0) & (g1b("us_scissor_60d") >= 0.25) & (g1b("us_chain_r1") >= 0.02) & (g1a("mkt_zt20_cnt") >= 6.0))
        )
        & (g1a("ret") >= 0.025) & (g1a("is_zt") == 0)
    )
    p_endo = (
        safe & (g1a("lhb_lasa_5d_max") <= 2.0) & (g1a("real_turn") >= 3.5) & (g1a("real_turn") <= 12.0)
        & (g1a("dist_ma60") <= 0.15) & (g1b("t2_dual_ext_zt_sh") >= 0.03)
        & (g1a("ret") >= 0.04) & (g1a("is_zt") == 0) & (g1a("mkt_zt20_cnt") >= 6.0)
    )
    p_endo_r = (
        safe & (g1a("lhb_lasa_5d_max") <= 6.0) & (g1a("real_turn") <= 12.0)
        & (g1a("dist_ma60") <= 0.15) & (g1b("t2_dual_ext_zt_sh") >= 0.03)
        & (g1a("ret") >= 0.035) & (g1a("is_zt") == 0) & (g1a("mkt_zt20_cnt") >= 6.0)
    )
    p_s2 = (
        safe & (g1a("lhb_lasa_5d_max") <= 10.0) & (g1a("real_turn") <= 12.0) & (g1a("dist_ma60") <= 0.15)
        & (g1a("listed_days") >= 60.0) & (g1a("fund_cnt") >= 3.0) & (g1a("fund_cnt") <= 45.0)
        & (g1a("sw2_dd120") <= -0.06) & (g1b("t2_bsub_theme_r1") >= 0.015)
        & (g1a("ret") >= 0.025) & (g1a("is_zt") == 0)
    )
    p_w6b = (
        (g1a("is_zt") == 1) & (g1a("streak") == 1) & (g1b("tox_90d_t1_0925") == 0) & (g1a("reg_risk_10d") == 0)
        & mb_buy & (mb_t1_zt == 0) & (mb_t1_cl >= 0.005) & (mb_t1_cl <= 0.075)
        & (mb_t2_op >= -0.015) & (mb_t2_op <= 0.025)
        & (g1a("lhb_lasa_5d_max") <= 10.0) & (g1a("dist_ma60") <= 0.16) & (g1a("real_turn") <= 13.0)
    )

    return {
        "EXO_POL": p_exo_pol,
        "EXO_PUS": p_exo_pus,
        "ENDO": p_endo,
        "ENDO_R": p_endo_r,
        "A1_CORE": p_exo_pus | p_endo,
        "S2": p_s2,
        "W6B": p_w6b,
        "UNIF": p_exo_pol | p_endo | p_s2,
    }


def fit_score_is(
    feats: dict[str, np.ndarray],
    spec: list[tuple[str, str]],
    fit_mask_is: np.ndarray,
    fitted: dict[str, dict[str, Any]] | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """Fit IS-only [q10, q90] or pos-q90 scalers and apply equal-weight [0..100] score."""
    sc_p = {} if fitted is None else dict(fitted)
    n = len(next(iter(feats.values())))
    acc = np.zeros(n, dtype=np.float64)
    for col, kind in spec:
        x = np.nan_to_num(feats[col].astype(np.float64), nan=0.0)
        if col not in sc_p:
            v = x[fit_mask_is]
            if kind == "pos_sparse":
                pos = v[v > 0]
                hi = max(float(np.quantile(pos, 0.90)) if len(pos) >= 20 else 1.0, 1e-4)
                sc_p[col] = {"kind": "pos_sparse", "hi": hi}
            else:
                lo = float(np.quantile(v, 0.10)) if len(v) >= 20 else 0.0
                hi = float(np.quantile(v, 0.90)) if len(v) >= 20 else 1.0
                if hi - lo < 1e-6:
                    lo, hi = float(np.min(v)), float(np.max(v))
                if hi - lo < 1e-6:
                    hi = lo + 1.0
                sc_p[col] = {"kind": "dense", "lo": lo, "hi": hi}
        p = sc_p[col]
        if p["kind"] == "pos_sparse":
            acc += np.clip(x / p["hi"], 0.0, 1.0)
        else:
            acc += np.clip((x - p["lo"]) / (p["hi"] - p["lo"]), 0.0, 1.0)
    return np.round((acc / max(len(spec), 1)) * 100.0, 2), sc_p


CORE_SPECS: dict[str, dict[str, Any]] = {
    "EXO_POL": {
        "pool": "EXO_POL", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("exo_imp", "pos_sparse"), ("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("neg_abps", "dense"), ("dzt_log", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 5, "exec_dof": 3, "true_dof": 12,
    },
    "EXO_PUS": {
        "pool": "EXO_PUS", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("exo_imp", "pos_sparse"), ("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("neg_abps", "dense"), ("dzt_log", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 6, "exec_dof": 3, "true_dof": 13,
    },
    "ENDO": {
        "pool": "ENDO", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("t2_dual_ext_zt_sh", "dense"), ("dzt_log", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 5, "exec_dof": 3, "true_dof": 11,
    },
    "ENDO_R": {
        "pool": "ENDO_R", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("t2_dual_ext_zt_sh", "dense"), ("dzt_log", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 4, "exec_dof": 3, "true_dof": 11,
    },
    "A1_CORE": {
        "pool": "A1_CORE", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("exo_imp", "pos_sparse"), ("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("t2_dual_ext_zt_sh", "pos_sparse"), ("dzt_log", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 7, "exec_dof": 3, "true_dof": 14,
    },
    "S2": {
        "pool": "S2", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("fund_sweet", "dense"), ("t2_bsub_theme_r1", "dense"), ("ix_rel_lag_10d", "dense"), ("neg_rturn", "dense")],
        "pool_dof": 6, "exec_dof": 3, "true_dof": 13,
    },
    "S2_C": {
        "pool": "S2", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("fund_sweet", "dense"), ("t2_bsub_theme_r1", "dense"), ("ix_rel_lag_10d", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 6, "exec_dof": 3, "true_dof": 13,
    },
    "S2_L": {
        "pool": "S2", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("fund_sweet", "dense"), ("t2_bsub_theme_r1", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 6, "exec_dof": 3, "true_dof": 12,
    },
    "W6B": {
        "pool": "W6B", "sig_offset": 1, "min_gap": None, "max_gap": 3.5,
        "spec": [("mb_t1_cl", "dense"), ("mb_t2_sweet", "dense"), ("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("neg_rturn", "dense"), ("mkt_zt20_cnt", "dense")],
        "pool_dof": 6, "exec_dof": 2, "true_dof": 12,
    },
    "UNIF": {
        "pool": "UNIF", "sig_offset": 0, "min_gap": -2.0, "max_gap": 4.5,
        "spec": [("exo_imp", "pos_sparse"), ("neg_sw2_dd120", "dense"), ("neg_dma60", "dense"), ("t2_dual_ext_zt_sh", "pos_sparse"), ("ix_rel_lag_10d", "dense"), ("rturn_cap3", "dense")],
        "pool_dof": 8, "exec_dof": 3, "true_dof": 15,
    },
}

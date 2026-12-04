#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w6_sim_lib.py — Wave 6A Greenfield Dual-Layer Multi-Wave Spiral Scoring & Causal Simulator.

Strictly enforces:
  - Zero yfinance (D12).
  - Zero fwd_* columns.
  - Zero hardcoded fixed-yuan thresholds (Iron Law 1: all amounts scaled by mkt_amt_yi or real_free_mcap).
  - Zero bear-market bull-killer penalties (Iron Law 2).
  - Zero same-day 09:25 swap (ent_t > prev ex_t).
  - Exact fusion fee accounting (30bps -> 12.5bp buy/(1+c), 17.5bp sell*(1-c)), LDT sell deferral.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
VAULT_LO, VAULT_HI = "2025-07-01", "2026-12-02"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)


def calc_fee_rates(rt_bps: float) -> tuple[float, float]:
    """Exact V3.4 fusion fee split: 30bps -> 12.5bp buy/(1+c), 17.5bp sell*(1-c)."""
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def compute_layer1_subengines(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute Table 2's 6 decomposed physical sub-engine continuous vectors (ZERO score_track4_reflex!)."""
    # SE1: Capital Attraction & Volume-Return Scissors
    se1_surge = pwl(gcol(df, "sub_amt_surge", 1.0), [0.75, 1.0, 1.25, 1.60, 2.30], [-4.5, 0.0, 4.5, 8.0, 10.5])
    se1_sw2_surge = pwl(gcol(df, "sw2_amt_surge", 1.0), [0.80, 1.0, 1.25, 1.70], [-2.0, 0.0, 2.5, 4.5])
    se1_rsp2 = pwl(gcol(df, "sub_rsp2", 0.0), [-0.25, 0.0, 0.20, 0.45], [-3.0, 0.0, 2.5, 4.5])
    se1_ash2 = pwl(gcol(df, "sub_amt_sh2d", 0.0), [-0.006, 0.0, 0.004, 0.012], [-2.0, 0.0, 2.0, 3.5])

    # SE2: Core Big-Cap Strength & ZT / 20cm Elasticity Breadth & Spillover
    se2_bc_net = pwl(gcol(df, "sub_bc_net_rate", 0.0), [-0.04, 0.0, 0.02, 0.06], [-3.0, 0.0, 2.5, 4.5])
    se2_el20 = pwl(gcol(df, "sub_el20_2d", 0.0), [0.0, 1.0, 3.0, 6.0], [-1.0, 1.0, 3.5, 5.5])
    se2_zt2 = pwl(gcol(df, "sub_zt2_rate", 0.0), [0.0, 0.02, 0.08, 0.16], [-1.0, 0.5, 2.5, 3.5])
    se2_ext_yz = pwl(gcol(df, "sub_ext_yz_cnt", 0.0), [0.0, 1.0, 4.0, 10.0], [-0.5, 1.0, 3.0, 4.5])
    se2_bcdn_pen = pwl(gcol(df, "sub_bc_dn", 0.0), [0.0, 2.0, 5.0], [0.0, -2.5, -5.5])

    # SE3: Multi-Wave Catalysts vs Empty Sell-Side Narrative Separation
    se3_waves = pwl(gcol(df, "sub_waves10", 0.0), [0.0, 1.0, 2.0, 3.0, 5.0], [-2.5, -1.0, 1.0, 2.5, 4.0])
    se3_q3_pen = np.where(gcol(df, "sub_is_q3", 0.0) > 0.5, -5.0, 0.0) + pwl(gcol(df, "sub_q3_d10", 0.0), [0.0, 2.0, 5.0], [0.0, -1.5, -3.5])
    se3_info_gap_pen = pwl(gcol(df, "sub_info_flow_gap", 0.0), [0.2, 1.0, 2.5], [0.0, -2.0, -4.5])
    se3_brk_z60_pen = np.where((gcol(df, "sub_broker_z60", 0.0) > 1.5) & (gcol(df, "sub_spiral", 0.0) < 0.8), -3.5, 0.0)
    se3_reg_pen = pwl(gcol(df, "sub_reg5d", 0.0), [0.0, 1.5, 4.0], [0.0, -2.0, -4.5])

    # SE4: Reflexive Spiral & Diffusion Relay vs Spiral Break
    se4_spiral = pwl(gcol(df, "sub_spiral", 0.0), [0.0, 0.8, 1.8, 3.0], [-2.0, 0.0, 4.0, 6.5])
    se4_sp_chg = pwl(gcol(df, "sub_sp_chg3", 0.0), [-1.5, 0.0, 1.0, 2.2], [-2.0, 0.0, 2.0, 3.5])
    se4_diff = pwl(gcol(df, "sub_diff_rel5", 0.0), [0.0, 0.12, 0.30, 0.60], [-1.0, 0.5, 2.5, 4.0])
    se4_brk_pen = np.where(gcol(df, "sub_brk", 0.0) > 0.5, -6.0, 0.0)
    se4_recov = np.where(gcol(df, "sub_brk_recov", 0.0) > 0.5, 2.5, 0.0)

    # SE5: Four-Quadrant Dynamic State Transitions
    se5_q1q2 = np.where(gcol(df, "sub_is_q1", 0.0) > 0.5, 3.0, np.where(gcol(df, "sub_is_q2", 0.0) > 0.5, 3.5, 0.0))
    se5_q2q1 = np.maximum(
        np.where(gcol(df, "sub_tr_q2q1", 0.0) > 0.5, 3.0, 0.0),
        np.where(gcol(df, "sw2_tr_q2q1", 0.0) > 0.5, 2.5, 0.0),
    )
    se5_q1_stk = pwl(gcol(df, "sub_q1_stk", 0.0), [0.0, 1.0, 3.0, 6.0, 10.0], [0.0, 2.0, 2.5, 0.5, -2.5])
    se5_decay_pen = np.where(gcol(df, "sub_tr_q1q34", 0.0) > 0.5, -5.5, 0.0)
    se5_q4_pen = np.where(gcol(df, "sub_is_q4", 0.0) > 0.5, -3.5, 0.0)

    # SE6: Dual-Layer Dislocation & Relativized Institutional Beacons
    se6_scis_diff = pwl(gcol(df, "scis_diff_rel5", 0.0), [-0.15, 0.0, 0.12, 0.30], [-1.5, 0.0, 2.0, 3.5])
    se6_scis_surge = pwl(gcol(df, "scis_amt_surge", 0.0), [-0.4, 0.0, 0.3, 0.8], [-1.0, 0.0, 2.0, 3.5])
    se6_bcn08 = pwl(gcol(df, "maxsub_bcn08_bps", 0.0), [0.0, 0.4, 1.2, 2.5], [0.0, 3.0, 6.0, 8.5])
    se6_lhb5 = pwl(gcol(df, "sub_lhb_net5_bps", 0.0), [-3.0, -0.5, 0.5, 2.5, 6.0], [-2.5, -0.5, 0.5, 3.0, 5.0])
    # Low-extension sweet spot when theme surges (avoids chasing +10% prior run-up!)
    se6_early_ex10 = pwl(gcol(df, "sub_ex10_pr", 0.0), [-0.05, 0.0, 0.03, 0.08, 0.16], [1.5, 1.5, 1.0, -2.5, -5.5])
    se6_sw2_low_ex = pwl(gcol(df, "sw2_ex10_pr", 0.0), [-0.04, 0.01, 0.06, 0.12], [2.0, 1.0, -1.5, -4.0])

    return {
        "se1_surge": se1_surge, "se1_sw2_surge": se1_sw2_surge, "se1_rsp2": se1_rsp2, "se1_ash2": se1_ash2,
        "se2_bc_net": se2_bc_net, "se2_el20": se2_el20, "se2_zt2": se2_zt2, "se2_ext_yz": se2_ext_yz, "se2_bcdn_pen": se2_bcdn_pen,
        "se3_waves": se3_waves, "se3_q3_pen": se3_q3_pen, "se3_info_gap_pen": se3_info_gap_pen, "se3_brk_z60_pen": se3_brk_z60_pen, "se3_reg_pen": se3_reg_pen,
        "se4_spiral": se4_spiral, "se4_sp_chg": se4_sp_chg, "se4_diff": se4_diff, "se4_brk_pen": se4_brk_pen, "se4_recov": se4_recov,
        "se5_q1q2": se5_q1q2, "se5_q2q1": se5_q2q1, "se5_q1_stk": se5_q1_stk, "se5_decay_pen": se5_decay_pen, "se5_q4_pen": se5_q4_pen,
        "se6_scis_diff": se6_scis_diff, "se6_scis_surge": se6_scis_surge, "se6_bcn08": se6_bcn08, "se6_lhb5": se6_lhb5,
        "se6_early_ex10": se6_early_ex10, "se6_sw2_low_ex": se6_sw2_low_ex,
    }


def compute_layer2_stock_terms(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute Layer 2 Table 1 relativized stock & cross-layer 2nd-order continuous vectors."""
    r60 = gcol(df, "stk_ret60", 0.0)
    r20 = gcol(df, "stk_ret20", 0.0)
    r5 = gcol(df, "stk_ret5", 0.0)
    ex_thm10 = gcol(df, "stk_ex_thm_r10", 0.0)
    dma20 = gcol(df, "stk_dist_ma20", 0.0)
    dma60 = gcol(df, "stk_dist_ma60", 0.0)
    dd20 = gcol(df, "stk_dd20_high", 0.0)
    amt_r20 = gcol(df, "stk_amt_ratio_20d", 1.0)
    turn = gcol(df, "stk_turn_pct", 2.0)
    turn20 = gcol(df, "stk_turn_20d", 2.5)
    trn_r20 = gcol(df, "stk_turn_ratio_20d", 1.0)
    rk_rfm = gcol(df, "stk_rk_rfm", 0.5)
    listed_log = gcol(df, "stk_listed_days_log", 6.5)
    lock10 = gcol(df, "stk_lock_top10", 35.0)
    zt20 = gcol(df, "stk_zt_cnt20", 0.0)
    is20 = gcol(df, "stk_is_20cm", 0.0)
    lhb_inst = gcol(df, "stk_lhb_inst_rfm_pct", 0.0)
    lasa = gcol(df, "stk_lhb_lasa_pct", 0.0)
    rzjme_pct = gcol(df, "stk_rzjme_amt_pct", 0.0)
    op_r = gcol(df, "stk_open_ret", 0.0)
    fund_log = gcol(df, "stk_fund_cnt_log", 0.0)
    t1_gap = gcol(df, "t1_open_gap", 0.0)
    sub_surge = np.clip(gcol(df, "sub_amt_surge", 1.0), 0.5, 3.0)
    sub_sp = np.clip(gcol(df, "sub_spiral", 0.0), 0.0, 3.0)

    # Rescued Stock Continuous Primitives (4-Step Rescue calibrated in IS+VAL_EX924)
    st_clean_r60 = pwl(r60, [-0.30, -0.05, 0.12, 0.25, 0.50], [5.5, 4.0, 1.0, -5.0, -11.0])
    st_clean_dma60 = pwl(dma60, [-0.25, -0.05, 0.10, 0.22, 0.40], [4.5, 3.5, 0.5, -4.5, -10.0])
    st_ex_thm_r10 = pwl(ex_thm10, [-0.20, -0.06, 0.0, 0.08, 0.20], [4.5, 3.5, 0.5, -3.5, -7.5])
    st_amt_hump = pwl(amt_r20, [0.40, 0.85, 1.25, 1.70, 2.50, 4.00], [-2.5, 0.0, 4.5, 3.5, -4.5, -9.0])
    st_turn_hump = pwl(turn, [0.3, 1.5, 3.2, 5.8, 9.5, 18.0], [-3.0, 1.5, 4.5, 1.5, -5.5, -11.0])
    st_turn20_clean = pwl(turn20, [0.5, 2.0, 4.5, 8.0, 15.0], [1.5, 2.5, 0.5, -3.5, -7.5])
    st_trn_r20 = pwl(trn_r20, [0.5, 1.0, 1.4, 2.2, 3.5], [-1.5, 0.0, 2.5, 0.0, -3.5])
    st_ma20_sweet = pwl(dma20, [-0.22, -0.08, 0.02, 0.09, 0.18, 0.32], [2.5, 4.0, 2.5, -0.5, -5.0, -9.0])
    st_dd20_pullback = pwl(dd20, [-0.28, -0.15, -0.07, -0.02, 0.0], [3.5, 5.0, 2.5, -1.0, -3.0])
    st_r5_pullback = pwl(r5, [-0.15, -0.05, 0.0, 0.05, 0.14], [4.5, 3.5, 0.5, -1.5, -5.0])
    st_midcap = pwl(rk_rfm, [0.0, 0.20, 0.45, 0.70, 1.0], [-2.0, 2.5, 3.5, 0.5, -2.5])
    st_listed_clean = pwl(listed_log, [4.0, 5.5, 6.8, 8.0], [-2.5, 0.0, 1.5, 2.0])
    st_lock = pwl(lock10, [10.0, 30.0, 50.0, 75.0], [-1.0, 1.0, 1.5, 0.5])
    st_zt20_clean = pwl(zt20, [0.0, 1.0, 2.0, 4.0], [1.0, 0.5, -2.5, -6.0])
    st_lhb_inst = pwl(lhb_inst, [-1.5, -0.15, 0.0, 0.4, 1.5], [-6.5, -3.0, 0.0, 2.5, 4.5])
    st_lasa_pen = pwl(lasa, [0.0, 8.0, 18.0, 35.0], [0.0, 0.0, -4.5, -9.5])
    st_rzjme_pen = pwl(rzjme_pct, [-5.0, 2.0, 8.0, 18.0], [0.5, 0.0, -2.0, -4.5])
    st_open_ok = pwl(op_r, [-0.04, -0.005, 0.015, 0.05], [-1.5, 0.0, 1.5, 2.0])
    # Iron Law 2 safe fund endorsement: small bonus ONLY on low-extension base, NEVER penalize high fund_cnt!
    st_fund_safe = np.where((fund_log >= 1.5) & (r60 < 0.15), 2.0, 0.0)
    st_20cm_bonus = np.where((is20 > 0.5) & (r60 < 0.20), 1.5, 0.0)
    st_t1_gap = pwl(t1_gap, [-0.07, -0.02, 0.005, 0.03, 0.065], [-1.5, 1.5, 2.0, 0.0, -5.0])

    # Cross-layer 2nd-order interactions
    x_surge_pullback = np.clip(sub_surge - 1.0, 0.0, 1.5) * pwl(dd20, [-0.25, -0.10, -0.02, 0.0], [3.0, 4.5, 0.0, -2.0])
    x_spiral_clean = np.clip(sub_sp, 0.0, 3.0) * np.where(r60 < 0.15, 1.5, np.where(r60 > 0.30, -2.5, 0.0))
    x_surge_laggard = np.clip(sub_surge - 1.0, 0.0, 1.5) * pwl(ex_thm10, [-0.20, -0.05, 0.02, 0.15], [3.0, 2.0, 0.0, -3.0])

    return {
        "st_clean_r60": st_clean_r60, "st_clean_dma60": st_clean_dma60, "st_ex_thm_r10": st_ex_thm_r10,
        "st_amt_hump": st_amt_hump, "st_turn_hump": st_turn_hump, "st_turn20_clean": st_turn20_clean,
        "st_trn_r20": st_trn_r20, "st_ma20_sweet": st_ma20_sweet, "st_dd20_pullback": st_dd20_pullback,
        "st_r5_pullback": st_r5_pullback, "st_midcap": st_midcap, "st_listed_clean": st_listed_clean,
        "st_lock": st_lock, "st_zt20_clean": st_zt20_clean, "st_lhb_inst": st_lhb_inst,
        "st_lasa_pen": st_lasa_pen, "st_rzjme_pen": st_rzjme_pen, "st_open_ok": st_open_ok,
        "st_fund_safe": st_fund_safe, "st_20cm_bonus": st_20cm_bonus, "st_t1_gap": st_t1_gap,
        "x_surge_pullback": x_surge_pullback, "x_spiral_clean": x_spiral_clean, "x_surge_laggard": x_surge_laggard,
    }


def score_from_recipe(
    df: pd.DataFrame,
    recipe: dict[str, Any],
    w_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (total_score_0_100, layer1_theme_score, layer2_stock_score)."""
    l1_terms = compute_layer1_subengines(df)
    l2_terms = compute_layer2_stock_terms(df)
    all_terms = {**l1_terms, **l2_terms}

    base = float(recipe.get("base", 55.0))
    l1_w = recipe.get("l1_weights", {})
    l2_w = recipe.get("l2_weights", {})

    l1_delta = np.zeros(len(df), dtype=np.float64)
    for k, w in l1_w.items():
        if k in all_terms:
            l1_delta += float(w) * all_terms[k]

    l2_delta = np.zeros(len(df), dtype=np.float64)
    for k, w in l2_w.items():
        if k in all_terms:
            l2_delta += float(w) * all_terms[k]

    total = np.round(np.clip(base + float(w_mult) * (l1_delta + l2_delta), 0.0, 100.0), 4)
    return total, np.round(50.0 + l1_delta, 4), np.round(50.0 + l2_delta, 4)


def run_greenfield_sim(
    df: pd.DataFrame,
    cube: dict[str, Any],
    score_arr: np.ndarray,
    thr: float,
    hold_days: int = 10,
    start_date: str = IS_LO,
    end_date: str = VAL_HI,
    rt_bps: float = 30.0,
    exclude_924: bool = False,
    exit_mode: str = "FIXED",
    t2_ctx: dict[str, Any] | None = None,
    gate_mask: np.ndarray | None = None,
    tie_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly causal 100% single-slot simulator on `cube` (zero same-day swap, LDT deferral)."""
    cal = cube["cal"]
    T = len(cal)
    i0 = int(np.searchsorted(cal, start_date, side="left"))
    i1 = int(np.searchsorted(cal, end_date, side="right")) - 1
    dates_w = cal[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    ao, ac, ac_ff, ah = cube["ao"], cube["ac"], cube["ac_ff"], cube["ah"]
    ht = cube["ht"]
    buy_ok = cube["buyable_open"]
    sell_ok = cube["sellable_open"]
    is_zt = cube["is_zt"]
    codes = cube["codes"]

    ti = df["ti"].to_numpy(np.int32)
    jj = df["jj"].to_numpy(np.int32)
    sc = np.asarray(score_arr, dtype=np.float64)
    tie = np.asarray(tie_arr, dtype=np.float64) if tie_arr is not None else gcol(df, "stk_turn_ratio_20d", 1.0)
    ok = np.isfinite(sc) & (sc >= float(thr)) & (ti >= i0) & (ti < i1)
    if gate_mask is not None:
        ok &= np.asarray(gate_mask, dtype=bool)
    if exclude_924:
        ds = df["date"].astype(str).to_numpy()
        ok &= ~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))

    # Group eligible candidates by entry day `ent_t = sig_t + 1`
    by_ent: dict[int, list[int]] = {}
    for idx in np.flatnonzero(ok):
        et = int(ti[idx]) + 1
        j = int(jj[idx])
        if et < i1 and buy_ok[et, j]:
            by_ent.setdefault(et, []).append(int(idx))

    # Pre-index Table 2 daily break / Q1->Q3/Q4 matrices for causal dynamic exits if needed
    has_t2_exit = exit_mode in ("SPIRAL_BRK", "Q_DECAY_OR_BRK", "HARV_TRAIL_BRK") and (t2_ctx is not None)
    if has_t2_exit:
        sub_brk_m = np.nan_to_num(t2_ctx["sub_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5
        sub_dec_m = np.nan_to_num(t2_ctx["sub_mats"]["trans_q1_to_q3q4"], nan=0.0) > 0.5
        sw2_brk_m = np.nan_to_num(t2_ctx["sw2_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5
        sw2_dec_m = np.nan_to_num(t2_ctx["sw2_mats"]["trans_q1_to_q3q4"], nan=0.0) > 0.5
        sub_mask_m = t2_ctx["sub_mask"]
        sw2_idx_m = t2_ctx["stock_sw2"]
        K_sub = len(t2_ctx["sub_ids"])
        bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)

    def _is_theme_broken(t: int, j: int) -> tuple[bool, bool]:
        if not has_t2_exit:
            return False, False
        sm = sub_mask_m[t, j]
        if sm != 0:
            mem = (sm & bits) != 0
            # Broken if ALL active sub-themes broke or decayed (or primary broken)
            brk = bool(sub_brk_m[t, mem].all()) if mem.any() else False
            dec = bool(sub_dec_m[t, mem].all()) if mem.any() else False
            return brk, dec
        s2 = int(sw2_idx_m[t, j])
        if s2 >= 0:
            return bool(sw2_brk_m[t, s2]), bool(sw2_dec_m[t, s2])
        return False, False

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        # Step 1: 09:25 Open Sell if pending
        if pos is not None and pos["pending"]:
            j = pos["j"]
            if ht[t, j] and sell_ok[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                ex_px = float(ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                trades.append({
                    "strat": "SPIRAL_SWING",
                    "code": str(codes[j]),
                    "ticker": f"{codes[j]}.{'SH' if str(codes[j]).startswith(('60', '68')) else 'SZ'}",
                    "signal_date": str(cal[pos["sig_t"]]),
                    "entry_date": str(cal[pos["ent_t"]]),
                    "exit_date": str(cal[t]),
                    "sig_t": int(pos["sig_t"]),
                    "ent_t": int(pos["ent_t"]),
                    "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]),
                    "score": round(pos["sc"], 3),
                    "entry_adj_px": round(pos["px_in"], 6),
                    "exit_adj_px": round(ex_px, 6),
                    "ret": net_r,
                    "ret_pct": round(net_r * 100.0, 3),
                    "peak_held_pct": round(pos["peak_h"] * 100.0, 2),
                    "exit_reason": pos["reason"],
                })
                cash = proc
                pos = None
                last_exit_t = t

        # Step 2: 09:25 Open Buy ONLY if flat AND zero same-day swap (t > last_exit_t)
        if t < i1 and pos is None and (t - last_exit_t >= 1) and (t in by_ent):
            cands = by_ent[t]
            best_idx = max(cands, key=lambda idx_i: (sc[idx_i], tie[idx_i], -int(jj[idx_i])))
            j_b = int(jj[best_idx])
            px_in = float(ao[t, j_b])
            if np.isfinite(px_in) and px_in > 0:
                sh = (cash / (1.0 + c_buy)) / px_in
                pos = {
                    "j": j_b, "sig_t": int(ti[best_idx]), "ent_t": int(t),
                    "px_in": px_in, "cb": cash, "sh": sh,
                    "last_ac": px_in, "peak_h": 0.0, "peak_c": 0.0,
                    "sc": float(sc[best_idx]), "pending": False, "reason": "",
                }
                cash = 0.0

        # Step 3: EOD Mark-to-Market & Exit Decision (strictly <= t close -> t+1 09:25 sell)
        if pos is not None:
            j = pos["j"]
            held_vec[wt] = 1.0
            ht_t = bool(ht[t, j])
            cur_ac = float(ac_ff[t, j]) if (ht_t and np.isfinite(ac_ff[t, j]) and ac_ff[t, j] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, j]) if (ht_t and np.isfinite(ah[t, j]) and ah[t, j] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            cr = cur_ac / pos["px_in"] - 1.0
            pos["peak_c"] = max(pos["peak_c"], cr)
            end_eq = pos["sh"] * cur_ac

            if not pos["pending"]:
                age = t - pos["ent_t"] + 1
                zt_today = bool(is_zt[t, j])
                if age >= hold_days:
                    if not zt_today:  # Ride limit-up until break!
                        pos["pending"] = True
                        pos["reason"] = f"TIME_EXIT_{hold_days}D"
                    elif age >= hold_days + 5:
                        pos["pending"] = True
                        pos["reason"] = f"TIME_CAP_{hold_days+5}D"
                elif has_t2_exit and not zt_today:
                    brk, dec = _is_theme_broken(t, j)
                    t0_5 = max(0, t - 4)
                    ac5 = ac_ff[t0_5 : t + 1, j]
                    ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
                    below_ma5 = cur_ac < ma5 * 0.998
                    if exit_mode == "SPIRAL_BRK":
                        if age >= 3 and brk and below_ma5:
                            pos["pending"] = True; pos["reason"] = "EXIT_SPIRAL_BRK"
                    elif exit_mode == "Q_DECAY_OR_BRK":
                        if age >= 3 and (brk or dec) and below_ma5:
                            pos["pending"] = True; pos["reason"] = "EXIT_Q_DECAY_BRK"
                    elif exit_mode == "HARV_TRAIL_BRK":
                        # Harvest profit if peaked >= +15%, pulled back >= 6% from peak, below MA5, and broken/decayed
                        if age >= 4 and pos["peak_c"] >= 0.15 and cr < pos["peak_c"] - 0.06 and below_ma5 and (brk or dec):
                            pos["pending"] = True; pos["reason"] = "EXIT_HARV_BRK"
                        elif age >= 5 and cr < -0.07 and below_ma5 and (brk or dec):
                            pos["pending"] = True; pos["reason"] = "EXIT_STOP_BRK"
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    # Mark open position at EOD on final bar
    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        trades.append({
            "strat": "SPIRAL_SWING",
            "code": str(codes[pos["j"]]),
            "ticker": f"{codes[pos['j']]}.{'SH' if str(codes[pos['j']]).startswith(('60', '68')) else 'SZ'}",
            "signal_date": str(cal[pos["sig_t"]]),
            "entry_date": str(cal[pos["ent_t"]]),
            "exit_date": str(cal[i1]),
            "sig_t": int(pos["sig_t"]),
            "ent_t": int(pos["ent_t"]),
            "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]),
            "score": round(pos["sc"], 3),
            "entry_adj_px": round(pos["px_in"], 6),
            "exit_adj_px": round(ex_px, 6),
            "ret": net_r,
            "ret_pct": round(net_r * 100.0, 3),
            "peak_held_pct": round(pos["peak_h"] * 100.0, 2),
            "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w,
        "daily_ret": pret,
        "held_frac": held_vec,
        "trades": pd.DataFrame(trades),
        "c300": cube["c300_c"][i0 : i1 + 1],
    }


def slice_metrics(sim: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    dates = sim["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return {"n": 0, "mult": 1.0, "cagr_pct": 0.0, "wr_pct": 0.0, "avg_ret_pct": 0.0, "med_ret_pct": 0.0,
                "plr": 0.0, "mdd_pct": 0.0, "calmar": 0.0, "daily_bps": 0.0, "ex3_mult": 1.0,
                "ex5_mult": 1.0, "csi300_mult": 1.0, "excess_csi300_pct": 0.0, "pct_invested": 0.0, "ew_mult": 1.0}
    dr = sim["daily_ret"][idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    n_days = len(idx)
    yrs = max(n_days / 243.0, 0.1)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    pk = np.maximum.accumulate(np.r_[1.0, nav])
    dd = np.r_[1.0, nav] / np.maximum(pk, 1e-9) - 1.0
    mdd = float(np.min(dd)) * 100.0
    calmar = abs(cagr / mdd) if abs(mdd) > 0.05 else (cagr if cagr > 0 else 0.0)
    daily_bps = (np.log(max(mult, 1e-9)) / max(n_days, 1)) * 10000.0

    c300 = sim["c300"]
    i_prev = max(0, int(idx[0]) - 1)
    c300_mult = float(c300[idx[-1]] / max(c300[i_prev], 1e-9)) if len(c300) and np.isfinite(c300[idx[-1]]) else 1.0
    ex_csi = ((mult - 1.0) - (c300_mult - 1.0)) * 100.0

    tr = sim["trades"]
    if not tr.empty:
        sub = tr[(tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)].copy()
        if exclude_924:
            sub = sub[~((sub["signal_date"] >= CUTOFF_924_LO) & (sub["signal_date"] <= CUTOFF_924_HI))]
    else:
        sub = pd.DataFrame()

    n_tr = len(sub)
    if n_tr > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float(np.mean(rets > 0)) * 100.0
        avg_r = float(np.mean(rets)) * 100.0
        med_r = float(np.median(rets)) * 100.0
        w_m = float(np.mean(rets[rets > 0])) if (rets > 0).any() else 0.0
        l_m = abs(float(np.mean(rets[rets <= 0]))) if (rets <= 0).any() else 0.0
        plr = w_m / l_m if l_m > 1e-6 else (9.99 if w_m > 0 else 0.0)
        sr = np.sort(rets)
        ex3_mult = mult
        for v in sr[-min(3, n_tr):]:
            if v > 0:
                ex3_mult /= max(0.05, 1.0 + float(v))
        ex5_mult = mult
        for v in sr[-min(5, n_tr):]:
            if v > 0:
                ex5_mult /= max(0.05, 1.0 + float(v))
        # Daily EW of trades
        ew_by_d = sub.groupby("entry_date")["ret"].mean().to_numpy(np.float64)
        ew_mult = float(np.prod(1.0 + ew_by_d))
    else:
        wr = avg_r = med_r = plr = 0.0
        ex3_mult = ex5_mult = ew_mult = 1.0

    return {
        "n": int(n_tr), "mult": round(mult, 4), "cagr_pct": round(float(cagr), 2),
        "wr_pct": round(wr, 2), "avg_ret_pct": round(avg_r, 3), "med_ret_pct": round(med_r, 3),
        "plr": round(float(plr), 3), "mdd_pct": round(mdd, 2), "calmar": round(float(calmar), 3),
        "daily_bps": round(float(daily_bps), 2), "ex3_mult": round(float(ex3_mult), 4),
        "ex5_mult": round(float(ex5_mult), 4), "csi300_mult": round(c300_mult, 4),
        "excess_csi300_pct": round(float(ex_csi), 2),
        "pct_invested": round(float(np.mean(sim["held_frac"][idx])) * 100.0, 2),
        "ew_mult": round(ew_mult, 4),
    }


def compute_6bin_monotonicity(scores: np.ndarray, rets: np.ndarray) -> dict[str, Any]:
    sc = np.asarray(scores, dtype=np.float64)
    rt = np.asarray(rets, dtype=np.float64)
    m = np.isfinite(sc) & np.isfinite(rt)
    bins_spec = [
        ("<50", -1e9, 50.0, 40.0),
        ("50-60", 50.0, 60.0, 55.0),
        ("60-70", 60.0, 70.0, 65.0),
        ("70-80", 70.0, 80.0, 75.0),
        ("80-90", 80.0, 90.0, 85.0),
        (">=90", 90.0, 1e9, 95.0),
    ]
    out_bins: dict[str, Any] = {}
    mids, means = [], []
    for lbl, lo, hi, mid in bins_spec:
        mb = m & (sc >= lo) & (sc < hi)
        cnt = int(mb.sum())
        if cnt > 0:
            mean_r = float(np.mean(rt[mb])) * 100.0
            med_r = float(np.median(rt[mb])) * 100.0
            wr = float(np.mean(rt[mb] > 0)) * 100.0
            mids.append(mid)
            means.append(mean_r)
        else:
            mean_r = med_r = wr = 0.0
        out_bins[lbl] = {"n": cnt, "mean_ret_pct": round(mean_r, 3), "med_ret_pct": round(med_r, 3), "wr_pct": round(wr, 2)}
    rho = float(spearmanr(mids, means).statistic) if len(mids) >= 4 else 0.0
    if not np.isfinite(rho):
        rho = 0.0
    row_rho = float(spearmanr(sc[m], rt[m]).statistic) if int(m.sum()) >= 20 else 0.0
    return {"bins": out_bins, "spearman": round(rho, 4), "row_spearman": round(row_rho if np.isfinite(row_rho) else 0.0, 4)}

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_slope_specs.py — Parameter width sweeps & hard-step-to-smooth-slope transforms for L1/L4/L2."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import _t3_wave5b_lib as w5b  # noqa: E402

pwl = tc.pwl
LegFn = w5b.LegFn


def _l1_default(df: pd.DataFrame, is_2526: bool, ov_in_2124: bool = False) -> tuple[np.ndarray, np.ndarray]:
    sc = df["score"].to_numpy(float)
    km = (sc >= 70.0) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
    if is_2526 or ov_in_2124:
        km &= ~df["is_ov_veto"].to_numpy(bool)
    return km, sc


def _l4_default(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sc = df["score"].to_numpy(float)
    km = (sc >= 70.0) & df["l4_open_ok"].to_numpy(bool) & (~df["is_ov_veto"].to_numpy(bool))
    km &= (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
    km &= (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
    return km, sc


def _l2_default(df: pd.DataFrame, is_2526: bool) -> tuple[np.ndarray, np.ndarray]:
    sc = df["score"].to_numpy(float)
    km = sc >= 70.0
    km &= df["l2_c2_ok"].to_numpy(bool) if not is_2526 else (df["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
    return km, sc


def _is25(d: pd.DataFrame) -> bool:
    return (not d.empty) and (str(d["buy_date"].iloc[0]) >= "2025-01-01")


def _l1_recalc(d: pd.DataFrame, *, a_zt_new: np.ndarray | None = None, d10st_new: np.ndarray | None = None,
               pcnt_new: np.ndarray | None = None, bamt_new: np.ndarray | None = None,
               b_out_pts: tuple[list[float], list[float]] | None = None,
               siph_new: np.ndarray | None = None, thr: float = 70.0, sw_thr: float = 4.0,
               recenter: bool = False) -> tuple[np.ndarray, np.ndarray]:
    SD_L1 = 6.102494720850167
    ea, eb = d["elig_a"].to_numpy(bool), d["elig_b"].to_numpy(bool)
    sc_a0 = d["sc_a"].to_numpy(float)
    sc_a1 = np.where(ea, sc_a0 + (a_zt_new - d["a_zt60"].to_numpy(float)), -12.0) if a_zt_new is not None else sc_a0
    rb0 = d["raw_b"].to_numpy(float)
    rb1 = rb0.copy()
    if d10st_new is not None: rb1 += d10st_new - d["b_d10st"].to_numpy(float)
    if pcnt_new is not None: rb1 += pcnt_new - d["b_pcnt"].to_numpy(float)
    if bamt_new is not None: rb1 += bamt_new - d["b_amt"].to_numpy(float)
    bc0 = d["b_contrib"].to_numpy(float)
    bc1 = pwl(rb1, b_out_pts[0], b_out_pts[1]) if b_out_pts is not None else pwl(rb1, [8.0, 12.0, 16.0, 22.0], [-4.0, 3.0, 11.0, 16.0])
    l1_0 = np.where(ea & eb, sc_a0 + 0.35 * np.maximum(0.0, bc0), np.where(eb & (~ea), bc0, sc_a0))
    l1_1 = np.where(ea & eb, sc_a1 + 0.35 * np.maximum(0.0, bc1), np.where(eb & (~ea), bc1, sc_a1))
    delta = (l1_1 - l1_0) / SD_L1 * 10.0
    if siph_new is not None:
        delta += siph_new - d["d_p2_siph"].to_numpy(float)
    if recenter and delta.size:
        m_is = d["buy_date"].astype(str).to_numpy() <= "2025-12-31"
        if m_is.any(): delta -= float(np.mean(delta[m_is]))
    sc = d["score"].to_numpy(float) + delta
    km = (sc >= thr) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < sw_thr)
    if _is25(d):
        km &= ~d["is_ov_veto"].to_numpy(bool)
    return km, sc


def make_l1_specs() -> list[tuple[str, LegFn | None, bool]]:
    """Return list of (tag, fn_l1, apply_ov_2124) for L1 sweeps."""
    specs: list[tuple[str, LegFn | None, bool]] = []
    for thr in np.arange(66.0, 74.25, 0.5):
        t = float(thr)
        def _f_thr(d: pd.DataFrame, _t: float = t) -> tuple[np.ndarray, np.ndarray]:
            sc = d["score"].to_numpy(float)
            km = (sc >= _t) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            if _is25(d):
                km &= ~d["is_ov_veto"].to_numpy(bool)
            return km, sc
        specs.append((f"L1_THR_{t:.1f}", _f_thr, False))
    specs.append(("L1_THR_69.0_OV21", lambda d: ((d["score"].to_numpy(float) >= 69.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~d["is_ov_veto"].to_numpy(bool)), d["score"].to_numpy(float)), True))
    specs.append(("L1_THR_69.5_OV21", lambda d: ((d["score"].to_numpy(float) >= 69.5) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~d["is_ov_veto"].to_numpy(bool)), d["score"].to_numpy(float)), True))
    specs.append(("L1_THR_70.0_OV21", lambda d: ((d["score"].to_numpy(float) >= 70.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~d["is_ov_veto"].to_numpy(bool)), d["score"].to_numpy(float)), True))
    for sw_t in (2, 3, 5, 6, 999):
        lbl = "NoCap" if sw_t > 100 else f"ge{sw_t}"
        def _f_sw(d: pd.DataFrame, _sw: int = sw_t) -> tuple[np.ndarray, np.ndarray]:
            sc = d["score"].to_numpy(float)
            km = (sc >= 70.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < float(_sw))
            if _is25(d): km &= ~d["is_ov_veto"].to_numpy(bool)
            return km, sc
        specs.append((f"L1_SW2_HARD_{lbl}", _f_sw, False))
    for pen in (3.0, 5.0, 8.0, 12.0):
        def _f_swp(d: pd.DataFrame, _p: float = pen) -> tuple[np.ndarray, np.ndarray]:
            sc = d["score"].to_numpy(float) - np.where(d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0, _p, 0.0)
            km = sc >= 70.0
            if _is25(d): km &= ~d["is_ov_veto"].to_numpy(bool)
            return km, sc
        specs.append((f"L1_SW2_SOFT_ge4_-{int(pen)}", _f_swp, False))
    def _f_sw_prog(d: pd.DataFrame, p4: float = 4.0, p5: float = 8.0, p6: float = 999.0) -> tuple[np.ndarray, np.ndarray]:
        sw = d["sw2_max_stk"].fillna(0.0).to_numpy(float)
        sc = d["score"].to_numpy(float) - np.where(sw == 4.0, p4, np.where(sw == 5.0, p5, np.where(sw >= 6.0, p6, 0.0)))
        km = sc >= 70.0
        if _is25(d): km &= ~d["is_ov_veto"].to_numpy(bool)
        return km, sc
    specs.append(("L1_SW2_PROG_4_-4_5_-8_6veto", lambda d: _f_sw_prog(d, 4.0, 8.0, 999.0), False))
    specs.append(("L1_SW2_PROG_4_-3_5_-6_6_-10", lambda d: _f_sw_prog(d, 3.0, 6.0, 10.0), False))
    for ic_t in (2, 3, 4, 5):
        def _f_ic(d: pd.DataFrame, _ic: int = ic_t) -> tuple[np.ndarray, np.ndarray]:
            km, sc = _l1_default(d, _is25(d))
            return km & (d["mkt_ice_3d_max"].fillna(0).to_numpy(int) < _ic), sc
        specs.append((f"L1_ICE_HARD_ge{ic_t}", _f_ic, False))
    for pen in (3.0, 5.0):
        def _f_icp(d: pd.DataFrame, _p: float = pen) -> tuple[np.ndarray, np.ndarray]:
            sc = d["score"].to_numpy(float) - np.where(d["mkt_ice_3d_max"].fillna(0).to_numpy(int) >= 3, _p, 0.0)
            km = (sc >= 70.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            if _is25(d): km &= ~d["is_ov_veto"].to_numpy(bool)
            return km, sc
        specs.append((f"L1_ICE_SOFT_ge3_-{int(pen)}", _f_icp, False))
    return specs


def make_l1_extra_specs() -> list[tuple[str, LegFn, bool]]:
    """L1 open_pct bounds, CSI1000 MA20 buffers, liquidity & exact internal smooth slopes."""
    specs: list[tuple[str, LegFn, bool]] = []
    for lbl, lo, hi in [
        ("op_ge_-8", -0.08, 1.0), ("op_ge_-7", -0.07, 1.0), ("op_le_+5", -1.0, 0.05),
        ("op_le_+3", -1.0, 0.03), ("op_-8_to_+4", -0.08, 0.04),
    ]:
        def _f_op(d: pd.DataFrame, _lo: float = lo, _hi: float = hi) -> tuple[np.ndarray, np.ndarray]:
            km, sc = _l1_default(d, _is25(d))
            op = d["open_ret"].to_numpy(float)
            return km & (op >= _lo) & (op <= _hi), sc
        specs.append((f"L1_OPEN_{lbl}", _f_op, False))
    for buf_lbl, thr in [("m2pct", -0.02), ("m1pct", -0.01), ("m05pct", -0.005), ("0pct_STRICT", 0.0), ("p05pct", 0.005), ("p1pct", 0.01), ("NoSkip", -9.0)]:
        def _f_ov(d: pd.DataFrame, _t: float = thr) -> tuple[np.ndarray, np.ndarray]:
            sc = d["score"].to_numpy(float)
            km = (sc >= 70.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            km &= ~(d["is_overseas"].fillna(False).to_numpy(bool) & (d["c1k_dist_ma20"].fillna(0.0).to_numpy(float) < _t))
            return km, sc
        specs.append((f"L1_C1K_OV_{buf_lbl}", _f_ov, True))
    for pen in (5.0, 8.0):
        def _f_ovp(d: pd.DataFrame, _p: float = pen) -> tuple[np.ndarray, np.ndarray]:
            ov_lt = d["is_overseas"].fillna(False).to_numpy(bool) & (d["c1k_dist_ma20"].fillna(0.0).to_numpy(float) < 0.0)
            sc = d["score"].to_numpy(float) - np.where(ov_lt, _p, 0.0)
            return (sc >= 70.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0), sc
        specs.append((f"L1_C1K_OV_SOFT_-{int(pen)}", _f_ovp, True))
    def _f_ov_slope(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ov = d["is_overseas"].fillna(False).to_numpy(bool)
        pen = np.where(ov, pwl(d["c1k_dist_ma20"].fillna(0.0).to_numpy(float), [-0.03, 0.0], [8.0, 0.0]), 0.0)
        sc = d["score"].to_numpy(float) - pen
        return (sc >= 70.0) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0), sc
    specs.append(("L1_C1K_OV_SLOPE_0toM3_-8", _f_ov_slope, True))
    for a_t in (2.0, 3.0, 5.0):
        def _f_amt(d: pd.DataFrame, _a: float = a_t) -> tuple[np.ndarray, np.ndarray]:
            km, sc = _l1_default(d, _is25(d))
            return km & (d["prev_amt_yi"].fillna(0.0).to_numpy(float) >= _a), sc
        specs.append((f"L1_AMT_ge{int(a_t)}yi", _f_amt, False))
    for t_lbl, t_lo, t_hi in [("5to35", 5.0, 35.0), ("le35", 0.0, 35.0), ("le40", 0.0, 40.0)]:
        def _f_trn(d: pd.DataFrame, _lo: float = t_lo, _hi: float = t_hi) -> tuple[np.ndarray, np.ndarray]:
            km, sc = _l1_default(d, _is25(d))
            tr = d["prev_turn_pct"].fillna(15.0).to_numpy(float)
            return km & (tr >= _lo) & (tr <= _hi), sc
        specs.append((f"L1_TURN_{t_lbl}", _f_trn, False))
    # Exact algebraic smooth slopes on L1 internal PWL steps
    specs.append(("L1_SLOPE_zt60_1toM1", lambda d: _l1_recalc(d, a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, -1.0, 4.0, 6.0])), False))
    specs.append(("L1_SLOPE_zt60_1to0", lambda d: _l1_recalc(d, a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, 0.0, 4.0, 6.0])), False))
    specs.append(("L1_SLOPE_zt60_1to0_Rec", lambda d: _l1_recalc(d, a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, 0.0, 4.0, 6.0]), recenter=True), False))
    specs.append(("L1_SLOPE_d10st_2toM2", lambda d: _l1_recalc(d, d10st_new=pwl(d["d10_st"].to_numpy(float), [2.0, 3.0, 4.0, 6.0], [-2.0, 1.0, 3.0, 4.0])), False))
    specs.append(("L1_SLOPE_pcnt_0toM4", lambda d: _l1_recalc(d, pcnt_new=pwl(d["p_str"].to_numpy(float), [0.0, 2.0, 4.0, 9.0, 16.0], [-4.0, 0.0, 3.0, 1.0, -1.0])), False))
    specs.append(("L1_SLOPE_bamt_0toM5", lambda d: _l1_recalc(d, bamt_new=pwl(d["amt20_bps"].to_numpy(float), [0.0, 1.0, 2.5, 6.0, 15.0], [-5.0, 0.0, 3.0, 3.0, 0.0])), False))
    specs.append(("L1_SLOPE_bout_4to22", lambda d: _l1_recalc(d, b_out_pts=([4.0, 8.0, 12.0, 16.0, 22.0], [-6.0, -2.0, 4.0, 11.0, 16.0])), False))
    specs.append(("L1_SLOPE_ALL_Smooth", lambda d: _l1_recalc(
        d,
        a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, -1.0, 4.0, 6.0]),
        d10st_new=pwl(d["d10_st"].to_numpy(float), [2.0, 3.0, 4.0, 6.0], [-2.0, 1.0, 3.0, 4.0]),
        pcnt_new=pwl(d["p_str"].to_numpy(float), [0.0, 2.0, 4.0, 9.0, 16.0], [-4.0, 0.0, 3.0, 1.0, -1.0]),
        b_out_pts=([4.0, 8.0, 12.0, 16.0, 22.0], [-6.0, -2.0, 4.0, 11.0, 16.0]),
    ), False))
    specs.append(("L1_SLOPE_ALL_Smooth_Rec", lambda d: _l1_recalc(
        d,
        a_zt_new=pwl(d["zt60"].to_numpy(float), [0.0, 1.0, 2.0, 4.0], [-4.0, -1.0, 4.0, 6.0]),
        d10st_new=pwl(d["d10_st"].to_numpy(float), [2.0, 3.0, 4.0, 6.0], [-2.0, 1.0, 3.0, 4.0]),
        pcnt_new=pwl(d["p_str"].to_numpy(float), [0.0, 2.0, 4.0, 9.0, 16.0], [-4.0, 0.0, 3.0, 1.0, -1.0]),
        b_out_pts=([4.0, 8.0, 12.0, 16.0, 22.0], [-6.0, -2.0, 4.0, 11.0, 16.0]),
        recenter=True,
    ), False))
    return specs

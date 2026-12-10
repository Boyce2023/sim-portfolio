#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_slope_specs_l4l2.py — Parameter width sweeps & hard-step-to-smooth-slope specs for L4 & L2."""
from __future__ import annotations

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import _t3_wave5b_lib as w5b  # noqa: E402

pwl = tc.pwl
LegFn = w5b.LegFn
SD_L4 = 6.324420882616706


def _l4_recalc(
    d: pd.DataFrame, *, rep: dict[str, np.ndarray] | None = None, b1_new: np.ndarray | None = None,
    thr: float = 70.0, sw_thr: float = 4.0, ice_thr: int = 3, op_lo: float = -0.10, op_hi: float = -0.03,
    ov_thr: float = 0.0, ov_pen: float = 0.0, sw_pen_fn=None, ice_pen_fn=None, recenter: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    f_cols = ["f_op", "f_rfm", "f_dist3", "f_zt60", "f_sr", "f_inst", "f_m10", "f_yz20", "f_mon"]
    v11_0 = 70.0 + sum(d[c].to_numpy(float) for c in f_cols)
    rep = rep or {}
    v11_1 = 70.0 + sum(rep[c] if c in rep else d[c].to_numpy(float) for c in f_cols)
    d_uni = (v11_1 - v11_0) / SD_L4 * 10.0
    if b1_new is not None:
        d_uni += d["b1_pen"].fillna(0.0).to_numpy(float) - b1_new
    if recenter and d_uni.size:
        m_is = d["buy_date"].astype(str).to_numpy() <= "2025-12-31"
        if m_is.any():
            d_uni -= float(np.mean(d_uni[m_is]))
    sc = d["score"].to_numpy(float) + d_uni
    sw = d["sw2_max_stk"].fillna(0.0).to_numpy(float)
    ic = d["mkt_ice_3d_max"].fillna(0).to_numpy(int)
    if sw_pen_fn is not None:
        sc = sc - sw_pen_fn(sw)
    if ice_pen_fn is not None:
        sc = sc - ice_pen_fn(ic)
    if ov_pen > 0.0:
        ov_hit = d["is_overseas"].fillna(False).to_numpy(bool) & (d["c1k_dist_ma20"].fillna(0.0).to_numpy(float) < ov_thr)
        sc = sc - np.where(ov_hit, ov_pen, 0.0)
    op = d["open_ret"].to_numpy(float)
    km = (sc >= thr) & (op >= op_lo - 1e-9) & (op <= op_hi + 1e-9)
    if sw_pen_fn is None:
        km &= sw < sw_thr
    if ice_pen_fn is None:
        km &= ic < ice_thr
    if ov_pen <= 0.0 and ov_thr > -5.0:
        km &= ~(d["is_overseas"].fillna(False).to_numpy(bool) & (d["c1k_dist_ma20"].fillna(0.0).to_numpy(float) < ov_thr))
    return km, sc


def make_l4_specs() -> list[tuple[str, LegFn, bool]]:
    """Return list of (tag, fn_l4, use_l4_ext_2124) for L4 sweeps & slopes."""
    specs: list[tuple[str, LegFn, bool]] = []
    for thr in np.arange(65.0, 75.25, 0.5):
        t = float(thr)
        specs.append((f"L4_THR_{t:.1f}", lambda d, _t=t: _l4_recalc(d, thr=_t), False))
    for ic_t in (2, 4, 5, 999):
        lbl = "NoCap" if ic_t > 100 else f"ge{ic_t}"
        specs.append((f"L4_ICE_HARD_{lbl}", lambda d, _ic=ic_t: _l4_recalc(d, ice_thr=_ic), False))
    for pen in (3.0, 5.0, 8.0, 10.0):
        specs.append((f"L4_ICE_SOFT_ge3_-{int(pen)}", lambda d, _p=pen: _l4_recalc(d, ice_thr=999, ice_pen_fn=lambda ic: np.where(ic >= 3, _p, 0.0)), False))
    specs.append(("L4_ICE_PROG_3_-4_4veto", lambda d: _l4_recalc(d, ice_thr=999, ice_pen_fn=lambda ic: np.where(ic == 3, 4.0, np.where(ic >= 4, 999.0, 0.0))), False))
    specs.append(("L4_ICE_PROG_3_-5_4_-10", lambda d: _l4_recalc(d, ice_thr=999, ice_pen_fn=lambda ic: np.where(ic == 3, 5.0, np.where(ic >= 4, 10.0, 0.0))), False))
    for sw_t in (2, 3, 5, 6, 999):
        lbl = "NoCap" if sw_t > 100 else f"ge{sw_t}"
        specs.append((f"L4_SW2_HARD_{lbl}", lambda d, _sw=sw_t: _l4_recalc(d, sw_thr=float(_sw)), False))
    for pen in (3.0, 5.0, 8.0, 12.0):
        specs.append((f"L4_SW2_SOFT_ge4_-{int(pen)}", lambda d, _p=pen: _l4_recalc(d, sw_thr=999.0, sw_pen_fn=lambda sw: np.where(sw >= 4.0, _p, 0.0)), False))
    specs.append(("L4_SW2_PROG_4_-4_5_-8_6veto", lambda d: _l4_recalc(d, sw_thr=999.0, sw_pen_fn=lambda sw: np.where(sw == 4.0, 4.0, np.where(sw == 5.0, 8.0, np.where(sw >= 6.0, 999.0, 0.0)))), False))
    for lbl, lo, hi, ext in [
        ("m12_to_m3", -0.12, -0.03, True), ("m9_to_m3", -0.09, -0.03, False), ("m8_to_m3", -0.08, -0.03, False),
        ("m10_to_m4", -0.10, -0.04, False), ("m10_to_m2", -0.10, -0.02, True), ("m10_to_m1", -0.10, -0.01, True), ("m10_to_0", -0.10, 0.00, True),
    ]:
        specs.append((f"L4_OPEN_{lbl}", lambda d, _l=lo, _h=hi: _l4_recalc(d, op_lo=_l, op_hi=_h), ext))
    for lbl, ot in [("m2pct", -0.02), ("m1pct", -0.01), ("p1pct", 0.01), ("NoSkip", -9.0)]:
        specs.append((f"L4_C1K_OV_{lbl}", lambda d, _ot=ot: _l4_recalc(d, ov_thr=_ot), False))
    for pen in (5.0, 8.0):
        specs.append((f"L4_C1K_OV_SOFT_-{int(pen)}", lambda d, _p=pen: _l4_recalc(d, ov_thr=0.0, ov_pen=_p), False))
    return specs


def make_l4_factor_slope_specs() -> list[tuple[str, LegFn, bool]]:
    """All 9 V1.1 hard-step -> smooth PWL slopes + B1 recency decay + ContNorm."""
    specs: list[tuple[str, LegFn, bool]] = []
    def _cont_rep(d: pd.DataFrame) -> dict[str, np.ndarray]:
        op, rf, ds = d["open_ret"].to_numpy(float), d["rfm"].to_numpy(float), d["dist3"].to_numpy(float)
        zt, sr, ins = d["zt60"].to_numpy(float), d["sr"].to_numpy(float), d["inst"].to_numpy(float)
        m10, yz = d["m10"].to_numpy(float), d["yz20"].to_numpy(float)
        return {
            "f_op": pwl(op, [-0.10, -0.085, -0.075, -0.065, -0.035, -0.025], [-10.0, -5.0, 0.0, 4.0, 4.0, 0.0]),
            "f_rfm": pwl(rf, [15.0, 20.0, 30.0, 45.0], [4.0, 3.0, 1.0, 0.0]),
            "f_dist3": pwl(ds, [0.05, 0.10, 0.15], [0.0, 2.5, 4.0]),
            "f_zt60": pwl(zt, [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 5.0, 5.5]),
            "f_sr": pwl(sr, [0.05, 0.10, 0.15], [0.0, -2.5, -5.0]),
            "f_inst": pwl(ins, [-0.15, 0.0, 0.25], [0.0, 2.0, 5.0]),
            "f_m10": pwl(m10, [40.0, 55.0, 70.0, 85.0], [0.0, 2.5, 5.5, 7.0]),
            "f_yz20": np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0)),
        }
    for fk in ["f_op", "f_rfm", "f_dist3", "f_zt60", "f_sr", "f_inst", "f_m10", "f_yz20"]:
        specs.append((f"L4_SLOPE_{fk}", lambda d, _fk=fk: _l4_recalc(d, rep={_fk: _cont_rep(d)[_fk]}), False))
    specs.append(("L4_SLOPE_f_mon_-5", lambda d: _l4_recalc(d, rep={"f_mon": np.where(d["is_monday"].to_numpy(bool), -5.0, 0.0)}), False))
    specs.append(("L4_SLOPE_f_mon_0", lambda d: _l4_recalc(d, rep={"f_mon": np.zeros(len(d))}), False))
    specs.append(("L4_SLOPE_f_m10_45_55_70", lambda d: _l4_recalc(d, rep={"f_m10": pwl(d["m10"].to_numpy(float), [45.0, 55.0, 70.0], [0.0, 3.0, 7.0])}), False))
    specs.append(("L4_SLOPE_f_dist3_03_08_12", lambda d: _l4_recalc(d, rep={"f_dist3": pwl(d["dist3"].to_numpy(float), [0.03, 0.08, 0.12], [0.0, 2.5, 4.0])}), False))
    specs.append(("L4_SLOPE_f_inst_0to0.5", lambda d: _l4_recalc(d, rep={"f_inst": pwl(d["inst"].to_numpy(float), [-0.05, 0.0, 0.25], [0.0, 1.5, 5.0])}), False))
    # B1 recency decay & lookback window
    specs.append(("L4_B1_180d", lambda d: _l4_recalc(d, b1_new=np.minimum(8.0, 4.0 * d["b1_180"].fillna(0.0).to_numpy(float))), False))
    specs.append(("L4_B1_120d", lambda d: _l4_recalc(d, b1_new=np.minimum(8.0, 4.0 * d["b1_120"].fillna(0.0).to_numpy(float))), False))
    specs.append(("L4_B1_60d", lambda d: _l4_recalc(d, b1_new=np.minimum(8.0, 4.0 * d["b1_60"].fillna(0.0).to_numpy(float))), False))
    specs.append(("L4_B1_DecayLin", lambda d: _l4_recalc(d, b1_new=np.minimum(8.0, 4.0 * d["b1_decay"].fillna(0.0).to_numpy(float))), False))
    specs.append(("L4_B1_Soft3", lambda d: _l4_recalc(d, b1_new=np.minimum(6.0, 3.0 * d["b1_250"].fillna(0.0).to_numpy(float))), False))
    specs.append(("L4_B1_NoCap", lambda d: _l4_recalc(d, b1_new=np.zeros(len(d))), False))
    # Combined V1.1 smooth slopes
    specs.append(("L4_SLOPE_AllV11", lambda d: _l4_recalc(d, rep=_cont_rep(d)), False))
    specs.append(("L4_SLOPE_AllV11_Rec", lambda d: _l4_recalc(d, rep=_cont_rep(d), recenter=True), False))
    specs.append(("L4_SLOPE_AllV11_B1Decay", lambda d: _l4_recalc(d, rep=_cont_rep(d), b1_new=np.minimum(8.0, 4.0 * d["b1_decay"].fillna(0.0).to_numpy(float))), False))
    specs.append(("L4_SLOPE_AllV11_B1Decay_Rec", lambda d: _l4_recalc(d, rep=_cont_rep(d), b1_new=np.minimum(8.0, 4.0 * d["b1_decay"].fillna(0.0).to_numpy(float)), recenter=True), False))
    return specs


def _l2_recalc(
    d: pd.DataFrame, *, thr: float = 70.0, sw_thr: float = 999.0, ice_thr: int = 999,
    c2_max: float = 8.0, c2_pen: float = 0.0, sw_pen: float = 0.0,
    rk_new: np.ndarray | None = None, q1_val: float = 6.0, nl_val: float = -6.0,
) -> tuple[np.ndarray, np.ndarray]:
    SD_L2 = 5.979453827899261
    sc_pre = d["score_pre_c2"].to_numpy(float).copy()
    if rk_new is not None:
        old_rk = d["rk_wt"].to_numpy(float)
        # Re-scale sc_d_core cleanly by ratio or zero-safe delta
        pz = d["p_zt_cnt"].to_numpy(float)
        d_core = 3.0 * pwl(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - old_rk)
        sc_pre += d_core / SD_L2 * 10.0
    if q1_val != 6.0:
        q1_on = d["d_quad1"].to_numpy(float) > 0.0
        sc_pre += np.where(q1_on, q1_val - 6.0, 0.0)
    if nl_val != -6.0:
        nl_on = d["d_nolead"].to_numpy(float) < 0.0
        sc_pre += np.where(nl_on, nl_val - (-6.0), 0.0)
    if sw_pen > 0.0:
        sc_pre -= np.where(d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0, sw_pen, 0.0)
    fs = d["fund_same_chg"].fillna(0.0).to_numpy(float)
    if c2_pen > 0.0:
        sc_pre -= np.where(fs >= 8.0, c2_pen, 0.0)
        c2_ok = np.ones(len(d), dtype=bool)
    else:
        c2_ok = (d["l2_c2_ok"].to_numpy(bool) if (abs(c2_max - 8.0) < 1e-6 and (not d.empty and str(d["buy_date"].iloc[0]) < "2025-01-01")) else (fs < c2_max))
    km = (sc_pre >= thr) & c2_ok & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) < sw_thr) & (d["mkt_ice_3d_max"].fillna(0).to_numpy(int) < ice_thr)
    # Apply C2 rank yield relative to thr identically to live fast_20cm_ranglu_today.py
    c2_el = d["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    sc_out = np.where((sc_pre >= thr) & c2_el, np.maximum(thr + 0.01, sc_pre - 5.0), sc_pre)
    return km, sc_out


def make_l2_specs() -> list[tuple[str, LegFn]]:
    """Return list of (tag, fn_l2) for L2 sweeps & slopes."""
    specs: list[tuple[str, LegFn]] = []
    for thr in np.arange(65.0, 75.25, 0.5):
        t = float(thr)
        specs.append((f"L2_THR_{t:.1f}", lambda d, _t=t: _l2_recalc(d, thr=_t)))
    for sw_t in (3, 4, 5, 6):
        specs.append((f"L2_SW2_HARD_ge{sw_t}", lambda d, _sw=sw_t: _l2_recalc(d, sw_thr=float(_sw))))
    specs.append(("L2_SW2_SOFT_ge4_-4", lambda d: _l2_recalc(d, sw_pen=4.0)))
    for ic_t in (2, 3, 4):
        specs.append((f"L2_ICE_HARD_ge{ic_t}", lambda d, _ic=ic_t: _l2_recalc(d, ice_thr=_ic)))
    for c2_t in (6.0, 10.0, 12.0, 999.0):
        lbl = "NoVeto" if c2_t > 100 else f"ge{int(c2_t)}"
        specs.append((f"L2_C2_HARD_{lbl}", lambda d, _c=c2_t: _l2_recalc(d, c2_max=_c)))
    for cp in (4.0, 6.0):
        specs.append((f"L2_C2_SOFT_ge8_-{int(cp)}", lambda d, _cp=cp: _l2_recalc(d, c2_pen=_cp)))
    specs.append(("L2_SLOPE_rk_1_0.6_0.3", lambda d: _l2_recalc(d, rk_new=np.where(d["amt_rk"] == 1, 1.0, np.where(d["amt_rk"] == 2, 0.6, 0.3)))))
    specs.append(("L2_SLOPE_rk_1_0.5_0.2", lambda d: _l2_recalc(d, rk_new=np.where(d["amt_rk"] == 1, 1.0, np.where(d["amt_rk"] == 2, 0.5, 0.2)))))
    for q1 in (0.0, 3.0, 4.0):
        specs.append((f"L2_SLOPE_quad1_{int(q1)}", lambda d, _q=q1: _l2_recalc(d, q1_val=_q)))
    for nl in (0.0, -3.0):
        specs.append((f"L2_SLOPE_nolead_{int(abs(nl))}", lambda d, _n=nl: _l2_recalc(d, nl_val=_n)))
    specs.append(("L2_SLOPE_rk_q4_nl3", lambda d: _l2_recalc(d, rk_new=np.where(d["amt_rk"] == 1, 1.0, np.where(d["amt_rk"] == 2, 0.6, 0.3)), q1_val=4.0, nl_val=-3.0)))
    return specs

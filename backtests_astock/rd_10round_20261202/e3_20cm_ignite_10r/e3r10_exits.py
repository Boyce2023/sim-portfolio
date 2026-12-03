#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_exits.py
Strictly causal, conservative OHLC exit-tree simulation library for 20cm Catchup (Rounds 1-10).
- Zero lookahead: intraday SL is ALWAYS checked before TP/trailing on the same day.
- Locked limit-down (is_locked_dt) defers exit cleanly to next sellable day.
- Locked limit-up (is_zt) never caps or sells; rides continuation.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def first_sellable_close(d: dict[str, Any], start_ti: int, j: int, max_scan: int = 10) -> tuple[int, float]:
    T = d["T"]
    ht, ac, is_ldt = d["has_trade"], d["adj_close"], d["is_locked_dt"]
    for tc in range(start_ti, min(T, start_ti + max_scan)):
        if ht[tc, j] and (not is_ldt[tc, j]) and np.isfinite(ac[tc, j]) and ac[tc, j] > 0:
            return tc, float(ac[tc, j])
    return -1, np.nan


def simulate_exit(d: dict[str, Any], buy_ti: int, j: int, rule: str, buy_mode: str = "EOD") -> tuple[float, int, str]:
    """Return (gross_ret, exit_ti, exit_reason) for a given exit rule."""
    T = d["T"]
    ht, ao, ah, al, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    is_zt, touched_zt, is_ldt = d["is_zt"], d["touched_zt"], d["is_locked_dt"]
    ma3 = (d["adj_close_ff"] + np.vstack([d["adj_close_ff"][:1], d["adj_close_ff"][:-1]]) + np.vstack([d["adj_close_ff"][:2], d["adj_close_ff"][:-2]])) / 3.0 if False else None
    ma5 = d["ma5"]

    p_in = float(ac[buy_ti, j] if buy_mode == "EOD" else ao[buy_ti, j])
    if not (np.isfinite(p_in) and p_in > 0) or buy_ti + 1 >= T:
        return np.nan, -1, "INVALID"

    entry_low = float(al[buy_ti, j]) if (np.isfinite(al[buy_ti, j]) and al[buy_ti, j] > 0) else p_in * 0.94
    entry_open = float(ao[buy_ti, j]) if (np.isfinite(ao[buy_ti, j]) and ao[buy_ti, j] > 0) else p_in
    entry_mid = 0.5 * (entry_open + p_in)

    # E0: Exact V2 baseline (TP15_ZTR, max 5d)
    if rule == "E0_V2_TP15_H5":
        target = p_in * 1.15
        ex_i, ex_px, rsn = -1, np.nan, "MAX_H"
        riding_zt = False
        max_h = min(T - 1, buy_ti + 5)
        for tc in range(buy_ti + 1, max_h + 1):
            if not ht[tc, j]:
                continue
            s_open = (not is_ldt[tc, j]) and np.isfinite(ao[tc, j])
            s_close = (not is_ldt[tc, j]) and np.isfinite(ac[tc, j])
            if riding_zt:
                if is_zt[tc, j]:
                    if tc == max_h and s_close:
                        ex_i, ex_px, rsn = tc, float(ac[tc, j]), "ZT_MAXH"
                    continue
                if s_close:
                    ex_i, ex_px, rsn = tc, float(ac[tc, j]), "ZT_BREAK"
                    break
                continue
            if np.isfinite(ah[tc, j]) and ah[tc, j] >= target:
                if is_zt[tc, j]:
                    riding_zt = True
                    if tc == max_h and s_close:
                        ex_i, ex_px, rsn = tc, float(ac[tc, j]), "ZT_MAXH"
                    continue
                if np.isfinite(ao[tc, j]) and ao[tc, j] >= target and s_open:
                    ex_i, ex_px, rsn = tc, float(ao[tc, j]), "TP15_OPEN"
                    break
                if s_close:
                    ex_i, ex_px, rsn = tc, target, "TP15_HIT"
                    break
            if s_close:
                c_px = float(ac[tc, j])
                if (c_px / p_in - 1.0) <= -0.08:
                    ex_i, ex_px, rsn = tc, c_px, "SL8"
                    break
                if c_px < entry_low * 0.99:
                    ex_i, ex_px, rsn = tc, c_px, "BRK_LOW"
                    break
                if tc == max_h:
                    ex_i, ex_px, rsn = tc, c_px, "MAX_H"
                    break
        if ex_i == -1:
            ex_i, ex_px = first_sellable_close(d, min(T - 1, buy_ti + 5), j)
        return ((ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan), ex_i, rsn

    # E1: V2 TP15_ZTR + T+1 weak cut (close < p_in*0.99)
    if rule == "E1_TP15_T1CUT":
        target = p_in * 1.15
        ex_i, ex_px, rsn = -1, np.nan, "MAX_H"
        riding_zt = False
        max_h = min(T - 1, buy_ti + 5)
        for tc in range(buy_ti + 1, max_h + 1):
            if not ht[tc, j]:
                continue
            s_open = (not is_ldt[tc, j]) and np.isfinite(ao[tc, j])
            s_close = (not is_ldt[tc, j]) and np.isfinite(ac[tc, j])
            if riding_zt:
                if is_zt[tc, j]:
                    if tc == max_h and s_close:
                        ex_i, ex_px, rsn = tc, float(ac[tc, j]), "ZT_MAXH"
                    continue
                if s_close:
                    ex_i, ex_px, rsn = tc, float(ac[tc, j]), "ZT_BREAK"
                    break
                continue
            if s_close and (float(ac[tc, j]) / p_in - 1.0) <= -0.08:
                ex_i, ex_px, rsn = tc, float(ac[tc, j]), "SL8"
                break
            if np.isfinite(ah[tc, j]) and ah[tc, j] >= target:
                if is_zt[tc, j]:
                    riding_zt = True
                    if tc == max_h and s_close:
                        ex_i, ex_px, rsn = tc, float(ac[tc, j]), "ZT_MAXH"
                    continue
                if np.isfinite(ao[tc, j]) and ao[tc, j] >= target and s_open:
                    ex_i, ex_px, rsn = tc, float(ao[tc, j]), "TP15_OPEN"
                    break
                if s_close:
                    ex_i, ex_px, rsn = tc, target, "TP15_HIT"
                    break
            if s_close:
                c_px = float(ac[tc, j])
                age = tc - buy_ti
                if age == 1 and c_px < p_in * 0.99:
                    ex_i, ex_px, rsn = tc, c_px, "T1_WEAK"
                    break
                if c_px < entry_low * 0.99 or tc == max_h:
                    ex_i, ex_px, rsn = tc, c_px, ("BRK_LOW" if c_px < entry_low * 0.99 else "MAX_H")
                    break
        if ex_i == -1:
            ex_i, ex_px = first_sellable_close(d, min(T - 1, buy_ti + 5), j)
        return ((ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan), ex_i, rsn

    # Unified parametric framework for E2..E10 (strictly causal, conservative SL-before-TP)
    cfg = {
        "E2_CLOSE_T1CUT_MA5_H8": dict(max_h=8, t1_cut=0.99, t1_mid=False, t2_cut=1.01, sl_close=-0.07, sl_intra=None, tp_intra=None, trail=None, ma_win=5, sell_zb=True, extend_zt=True),
        "E3_CLOSE_T1MID_MA3_H8": dict(max_h=8, t1_cut=0.975, t1_mid=True, t2_cut=1.015, sl_close=-0.06, sl_intra=None, tp_intra=None, trail=None, ma_win=3, sell_zb=True, extend_zt=True),
        "E4_TRAIL_CLOSE_H10": dict(max_h=10, t1_cut=0.985, t1_mid=True, t2_cut=1.01, sl_close=-0.07, sl_intra=None, tp_intra=None, trail="close_65", ma_win=5, sell_zb=True, extend_zt=True),
        "E5_STEP_TRAIL_INTRA_H8": dict(max_h=8, t1_cut=0.99, t1_mid=False, t2_cut=1.01, sl_close=-0.07, sl_intra=-0.07, tp_intra=None, trail="intra_step1", ma_win=5, sell_zb=True, extend_zt=True),
        "E6_TP25_ZTR_FAST_H6": dict(max_h=6, t1_cut=0.99, t1_mid=False, t2_cut=1.02, sl_close=-0.065, sl_intra=-0.065, tp_intra=0.25, trail=None, ma_win=None, sell_zb=False, extend_zt=True),
        "E7_TP30_TRAIL_H10": dict(max_h=10, t1_cut=0.99, t1_mid=False, t2_cut=1.01, sl_close=-0.07, sl_intra=-0.07, tp_intra=0.30, trail="intra_step2", ma_win=5, sell_zb=True, extend_zt=True),
        "E8_PATIENT_T1_MA5_H10": dict(max_h=10, t1_cut=0.96, t1_mid=False, t2_cut=1.00, sl_close=-0.08, sl_intra=None, tp_intra=None, trail="intra_step_wide", ma_win=5, sell_zb=True, extend_zt=True),
        "E9_HYPER_TURN_H5": dict(max_h=5, t1_cut=0.995, t1_mid=False, t2_cut=1.02, sl_close=-0.06, sl_intra=-0.06, tp_intra=None, trail="intra_fast", ma_win=None, sell_zb=True, extend_zt=True),
        "E10_CLOSE_DYN_TRAIL_H12": dict(max_h=12, t1_cut=0.99, t1_mid=False, t2_cut=1.01, sl_close=-0.065, sl_intra=None, tp_intra=None, trail="close_dyn", ma_win=5, sell_zb=True, extend_zt=True),
    }[rule]

    max_h_ti = min(T - 1, buy_ti + int(cfg["max_h"]))
    hard_cap_ti = min(T - 1, buy_ti + int(cfg["max_h"]) + 5)
    prev_pk_high = 0.0
    prev_pk_close = 0.0
    ex_i, ex_px, rsn = -1, np.nan, "MAX_H"

    for tc in range(buy_ti + 1, hard_cap_ti + 1):
        if not ht[tc, j]:
            continue
        s_open = (not is_ldt[tc, j]) and np.isfinite(ao[tc, j])
        s_close = (not is_ldt[tc, j]) and np.isfinite(ac[tc, j])
        o_px = float(ao[tc, j]) if np.isfinite(ao[tc, j]) else np.nan
        h_px = float(ah[tc, j]) if np.isfinite(ah[tc, j]) else np.nan
        l_px = float(al[tc, j]) if np.isfinite(al[tc, j]) else np.nan
        c_px = float(ac[tc, j]) if np.isfinite(ac[tc, j]) else np.nan
        age = tc - buy_ti

        # 1. Conservative intraday SL check FIRST (before any TP or trailing!)
        if cfg["sl_intra"] is not None:
            sl_px = p_in * (1.0 + float(cfg["sl_intra"]))
            if np.isfinite(o_px) and o_px <= sl_px and s_open:
                ex_i, ex_px, rsn = tc, o_px, "SL_OPEN"
                break
            if np.isfinite(l_px) and l_px <= sl_px and s_close:
                ex_i, ex_px, rsn = tc, sl_px, "SL_INTRA"
                break

        # 2. Intraday trailing profit lock from STRICTLY PRIOR days (prev_pk_high known before tc open!)
        if cfg["trail"] in ("intra_step1", "intra_step2", "intra_step_wide", "intra_fast"):
            fl_r = None
            if cfg["trail"] == "intra_step1":
                if prev_pk_high >= 0.50: fl_r = 0.38
                elif prev_pk_high >= 0.35: fl_r = 0.25
                elif prev_pk_high >= 0.20: fl_r = 0.12
                elif prev_pk_high >= 0.12: fl_r = 0.04
            elif cfg["trail"] == "intra_step2":
                if prev_pk_high >= 0.25: fl_r = 0.15
                elif prev_pk_high >= 0.15: fl_r = 0.06
            elif cfg["trail"] == "intra_step_wide":
                if prev_pk_high >= 0.35: fl_r = 0.20
                elif prev_pk_high >= 0.18: fl_r = 0.09
            elif cfg["trail"] == "intra_fast":
                if prev_pk_high >= 0.25: fl_r = 0.16
                elif prev_pk_high >= 0.14: fl_r = 0.08
            if fl_r is not None:
                fl_px = p_in * (1.0 + fl_r)
                if np.isfinite(o_px) and o_px <= fl_px and s_open:
                    ex_i, ex_px, rsn = tc, o_px, "TRAIL_OPEN"
                    break
                if np.isfinite(l_px) and l_px <= fl_px and s_close:
                    ex_i, ex_px, rsn = tc, fl_px, "TRAIL_HIT"
                    break

        # 3. Uncapped ZT ride! If closed at 20% limit-up, never sell today (unless hard_cap_ti reached)
        if is_zt[tc, j]:
            if ((not cfg["extend_zt"] and tc >= max_h_ti) or tc >= hard_cap_ti) and s_close:
                ex_i, ex_px, rsn = tc, c_px, "ZT_CAP"
                break
            if np.isfinite(h_px):
                prev_pk_high = max(prev_pk_high, h_px / p_in - 1.0)
            if np.isfinite(c_px):
                prev_pk_close = max(prev_pk_close, c_px / p_in - 1.0)
            continue

        # 4. Intraday TP limit order (only if non-ZT, and SL did NOT hit above!)
        if cfg["tp_intra"] is not None and np.isfinite(h_px):
            tp_px = p_in * (1.0 + float(cfg["tp_intra"]))
            if h_px >= tp_px:
                if np.isfinite(o_px) and o_px >= tp_px and s_open:
                    ex_i, ex_px, rsn = tc, o_px, "TP_OPEN"
                    break
                if s_close:
                    ex_i, ex_px, rsn = tc, tp_px, "TP_HIT"
                    break

        # 5. Closing checks (strictly realizable at 14:55 / 15:00!)
        if s_close:
            cum_c = c_px / p_in - 1.0
            if cum_c <= float(cfg["sl_close"]):
                ex_i, ex_px, rsn = tc, c_px, "SL_CLOSE"
                break
            if cfg["sell_zb"] and touched_zt[tc, j] and (not is_zt[tc, j]):
                ex_i, ex_px, rsn = tc, c_px, "ZHA_BAN"
                break
            if age == 1:
                cut_m = c_px < p_in * float(cfg["t1_cut"])
                if cfg["t1_mid"]:
                    cut_m = cut_m or (c_px < entry_mid)
                if cut_m:
                    ex_i, ex_px, rsn = tc, c_px, "T1_WEAK"
                    break
            if age == 2 and cfg["t2_cut"] is not None:
                if c_px < p_in * float(cfg["t2_cut"]):
                    ex_i, ex_px, rsn = tc, c_px, "T2_STAG"
                    break
            if cfg["trail"] == "close_65" and prev_pk_close >= 0.15 and cum_c < prev_pk_close * 0.65:
                ex_i, ex_px, rsn = tc, c_px, "TRAIL_CLOSE"
                break
            if cfg["trail"] == "close_dyn" and prev_pk_close >= 0.12 and cum_c < max(0.05, prev_pk_close * 0.65):
                ex_i, ex_px, rsn = tc, c_px, "TRAIL_CLOSE"
                break
            if age >= 2 and cfg["ma_win"] == 5 and np.isfinite(ma5[tc, j]) and c_px < float(ma5[tc, j]):
                ex_i, ex_px, rsn = tc, c_px, "BRK_MA5"
                break
            if age >= 2 and cfg["ma_win"] == 3 and tc >= 2:
                m3 = np.nanmean([ac[t_k, j] for t_k in (tc, tc - 1, tc - 2) if np.isfinite(ac[t_k, j])])
                if np.isfinite(m3) and c_px < float(m3):
                    ex_i, ex_px, rsn = tc, c_px, "BRK_MA3"
                    break
            if tc >= max_h_ti:
                ex_i, ex_px, rsn = tc, c_px, "MAX_H"
                break

        if np.isfinite(h_px):
            prev_pk_high = max(prev_pk_high, h_px / p_in - 1.0)
        if np.isfinite(c_px):
            prev_pk_close = max(prev_pk_close, c_px / p_in - 1.0)

    if ex_i == -1:
        ex_i, ex_px = first_sellable_close(d, min(T - 1, hard_cap_ti), j)
        rsn = "DEFER_LDT"
    return ((ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan), ex_i, rsn

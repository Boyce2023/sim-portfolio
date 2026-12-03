#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_exits_10r.py — Strictly Causal Exit Simulator & D15 Multi-Period Evaluators for 10-Round Marathon.
Enforces the 3-Segment Physical Lock:
  - IS_20_23:   2020-08-24 .. 2023-12-31 (Rounds 1-9 tuning)
  - VAL_EX924:  2024-01-01 .. 2025-06-30 excl 2024-09-24..10-10 (Rounds 3, 6, 9 only)
  - VAULT:      2025-07-01 .. 2026-12-01 (LOCKED until Round 10!)
Zero 2016-2020 pre-2020-08-24 evaluation. Zero yfinance (D12).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

IS_SUBPERIODS: dict[str, tuple[str, str, str | None]] = {
    "IS_20_23": ("2020-08-24", "2023-12-31", None),
    "IS_21_23": ("2021-01-01", "2023-12-31", None),
    "Y2020H2": ("2020-08-24", "2020-12-31", None),
    "Y2021": ("2021-01-01", "2021-12-31", None),
    "Y2022": ("2022-01-01", "2022-12-31", None),
    "Y2023": ("2023-01-01", "2023-12-31", None),
}

VAL_PERIODS: dict[str, tuple[str, str, str | None]] = {
    "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
    "VAL_ALL": ("2024-01-01", "2025-06-30", None),
    "Y2024": ("2024-01-01", "2024-12-31", None),
    "Y2024_EX924": ("2024-01-01", "2024-12-31", "short"),
    "Y2025H1": ("2025-01-01", "2025-06-30", None),
}

ROUND10_PERIODS: dict[str, tuple[str, str, str | None]] = {
    "IS_20_23": ("2020-08-24", "2023-12-31", None),
    "IS_21_23": ("2021-01-01", "2023-12-31", None),
    "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
    "VAL_ALL": ("2024-01-01", "2025-06-30", None),
    "VAULT": ("2025-07-01", "2026-12-01", None),
    "MODERN_5Y": ("2021-01-01", "2026-12-01", None),
    "MODERN_5Y_EX924": ("2021-01-01", "2026-12-01", "short"),
    "FULL_MODERN": ("2020-08-24", "2026-12-01", None),
    "FULL_MODERN_EX924": ("2020-08-24", "2026-12-01", "short"),
}


def in_period_mask(dates_arr: np.ndarray, spec: tuple[str, str, str | None]) -> np.ndarray:
    s_dt, e_dt, ex_mode = spec
    m = (dates_arr >= s_dt) & (dates_arr <= e_dt)
    if ex_mode == "short":
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-10-10"))
    elif ex_mode == "long":
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-11-15"))
    return m


def csi300_period_mult(dates: np.ndarray, csi300_c: np.ndarray, spec: tuple[str, str, str | None]) -> tuple[float, float]:
    m = in_period_mask(dates, spec)
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    sel = d_ret[m]
    if len(sel) < 2:
        return 1.0, 1.0
    return float(np.prod(1.0 + sel)), len(sel) / 242.0


def build_sell_helpers(d: dict[str, Any], strict_dt_close: bool = True) -> dict[str, Any]:
    ht = d["has_trade"]
    ao, ah, al, ac = d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    oraw, dt_px, zt_px, qfq = d["open_raw"], d["dt_px"], d["zt_px"], d["qfq"]
    is_locked_dt = d["is_locked_dt"]
    is_dt = d["is_dt"]
    is_zt = d["is_zt"]
    sellable_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)
    # Strict: cannot sell at close if closing at limit-down (is_dt); fallback option ~is_locked_dt for V2 baseline parity
    if strict_dt_close:
        sellable_close = ht & (~is_dt) & np.isfinite(ac) & (ac > 0)
    else:
        sellable_close = ht & (~is_locked_dt) & np.isfinite(ac) & (ac > 0)
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    return {
        "T": d["T"], "ao": ao, "ah": ah, "al": al, "ac": ac, "ht": ht,
        "ma5": d["ma5"], "ma10": d["ma10"], "ma20": d["ma20"],
        "is_zt": is_zt, "is_dt": is_dt, "ret1": d["ret1"],
        "sellable_open": sellable_open,
        "sellable_close": sellable_close,
        "zt_px_adj": zt_px_adj,
    }


def _defer_close(sh: dict[str, Any], start_tr: int, j: int, T: int) -> tuple[int, float]:
    sc = sh["sellable_close"]
    for tr in range(start_tr, min(start_tr + 30, T)):
        if sc[tr, j]:
            return tr, float(sh["ac"][tr, j])
    for tr in range(start_tr, T):
        if sh["ht"][tr, j] and np.isfinite(sh["ac"][tr, j]):
            return tr, float(sh["ac"][tr, j])
    tr_f = min(start_tr, T - 1)
    return tr_f, float(sh["ac"][tr_f, j])


def _try_tp(sh: dict[str, Any], tr: int, j: int, tgt_adj: float, tp_buf: float = 0.003) -> tuple[bool, float]:
    if not sh["ht"][tr, j]:
        return False, np.nan
    ao_v, ah_v = float(sh["ao"][tr, j]), float(sh["ah"][tr, j])
    zt_v = float(sh["zt_px_adj"][tr, j])
    if sh["sellable_open"][tr, j] and np.isfinite(ao_v) and ao_v >= tgt_adj:
        return True, ao_v
    if np.isfinite(zt_v) and tgt_adj <= zt_v + 1e-6 and np.isfinite(ah_v) and ah_v >= tgt_adj * (1.0 + tp_buf):
        return True, tgt_adj
    return False, np.nan


def simulate_exit_single(
    sh: dict[str, Any],
    sig_ti: int,
    buy_ti: int,
    j: int,
    p_in: float,
    mode: str,
    params: dict[str, float] | None = None,
) -> tuple[int, float, str] | None:
    """
    Simulate exit from `buy_ti` (first sellable day is `buy_ti + 1`).
    All rules strictly causal, ride ZT (unless T-1), defer locked/limit-down close.
    """
    T = sh["T"]
    first_sell = buy_ti + 1
    if first_sell >= T or not (np.isfinite(p_in) and p_in > 0):
        return None
    prm = params or {}

    ht, ac, ah, al, ao = sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ao"]
    ma5, ma10, ma20 = sh["ma5"], sh["ma10"], sh["ma20"]
    is_zt = sh["is_zt"]
    sc = sh["sellable_close"]

    lo_s = max(0, sig_ti - 2)
    lows_3d = al[lo_s : sig_ti + 1, j]
    finite_lows = lows_3d[np.isfinite(lows_3d)]
    stop_low_3d = float(np.min(finite_lows)) if len(finite_lows) > 0 else p_in * 0.90
    sig_low = float(al[sig_ti, j]) if np.isfinite(al[sig_ti, j]) else stop_low_3d
    hard_stop_cap = p_in * prm.get("hard_stop_mult", 0.92)  # -8% cap

    if mode == "X_T1_CLOSE":
        ex_ti, ex_px = _defer_close(sh, first_sell, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "T1_CLOSE"

    if mode == "X_T2_CLOSE":
        ex_ti, ex_px = _defer_close(sh, min(buy_ti + 2, T - 1), j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "T2_CLOSE"

    if mode == "X_T5_CLOSE":
        ex_ti, ex_px = _defer_close(sh, min(buy_ti + 5, T - 1), j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "T5_CLOSE"

    if mode in ("X_TP15", "X_TP25", "X_TP35", "X_TP50"):
        tp = {"X_TP15": 0.15, "X_TP25": 0.25, "X_TP35": 0.35, "X_TP50": 0.50}[mode]
        tgt = p_in * (1.0 + tp)
        max_h = 10 if mode == "X_TP15" else (15 if mode == "X_TP25" else 20)
        max_tr = min(buy_ti + max_h, T - 1)
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                return tr, float(px_h / p_in - 1.0), f"TP{int(tp*100)}"
            if is_zt[tr, j] and tr < T - 1:
                continue
            c_v = float(ac[tr, j])
            reason = ""
            if c_v < stop_low_3d:
                reason = "STOP_3DLOW"
            elif tr == max_tr:
                reason = f"MAX_{max_h}D"
            if reason:
                if sc[tr, j]:
                    return tr, float(c_v / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode in ("X_TP15_D7STALL", "X_TP16_D7STALL", "X_TP_STALL_PARAM"):
        default_tp = 0.15 if mode == "X_TP15_D7STALL" else 0.16
        tp = float(prm.get("tp", default_tp))
        max_h = int(prm.get("max_hold", 10))
        stall_d = int(prm.get("stall_day", 7))
        stall_floor = float(prm.get("stall_floor", 1.02))
        stop_cap = float(prm.get("stop_cap", 0.89))
        stop_3d_cap = max(p_in * stop_cap, stop_low_3d)
        tgt = p_in * (1.0 + tp)
        max_tr = min(buy_ti + max_h, T - 1)
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                return tr, float(px_h / p_in - 1.0), f"TP{int(round(tp*100))}"
            if is_zt[tr, j] and tr < T - 1:
                continue
            c_v = float(ac[tr, j])
            d_h = tr - buy_ti
            reason = ""
            if c_v < stop_3d_cap:
                reason = "STOP_3DLOW"
            elif stall_d > 0 and d_h >= stall_d and c_v < p_in * stall_floor:
                reason = f"STALL_{stall_d}D"
            elif tr == max_tr:
                reason = f"MAX_{max_h}D"
            if reason:
                if sc[tr, j]:
                    return tr, float(c_v / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_MA5_BREAK":
        max_tr = min(buy_ti + 20, T - 1)
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            if is_zt[tr, j] and tr < T - 1:
                continue
            c_v = float(ac[tr, j])
            m5_v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else c_v
            reason = ""
            if c_v < stop_low_3d:
                reason = "STOP_3DLOW"
            elif c_v < m5_v:
                reason = "BRK_MA5"
            elif tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(c_v / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_WAVE2_TRAIL":
        stop_3d = max(p_in * 0.89, stop_low_3d)
        max_tr = min(buy_ti + 15, T - 1)
        pk_c, pk_h = p_in, float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        trail_active = False
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c, pk_h = max(pk_c, cv), max(pk_h, hv)
            if (pk_h / p_in - 1.0 >= 0.18) or (pk_c / p_in - 1.0 >= 0.15):
                trail_active = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            reason = ""
            if cv < stop_3d:
                reason = "STOP_3DLOW"
            elif trail_active and (cv <= pk_c * 0.90):
                reason = "TRAIL_DD10"
            elif trail_active and (cv < m5v):
                reason = "TRAIL_MA5"
            elif (not trail_active) and d_h >= 6 and (cv < p_in):
                reason = "WEAK_6D"
            elif tr == max_tr:
                reason = "MAX_15D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    # --- NEW ROUND-3 ASYMMETRIC WAVE-2 EXIT TREES ---
    if mode == "X_FASTCUT_T2_RIDE":
        # Fast weak cut + uncapped ZT/MA5/DD10 wave-2 ride
        max_tr = min(buy_ti + int(prm.get("max_hold", 20)), T - 1)
        stop_px = max(hard_stop_cap, stop_low_3d)
        pk_c, pk_h = p_in, float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        trail_on = False
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c, pk_h = max(pk_c, cv), max(pk_h, hv)
            if pk_c / p_in - 1.0 >= prm.get("trail_arm", 0.15) or pk_h / p_in - 1.0 >= prm.get("trail_arm_h", 0.18):
                trail_on = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            m10v = float(ma10[tr, j]) if np.isfinite(ma10[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_HARD"
            elif d_h == 2 and (cv < p_in * prm.get("t2_floor", 0.99)) and (cv < m10v or cv < m5v):
                reason = "WEAK_T2"
            elif d_h >= 3 and (not trail_on) and (cv < p_in * prm.get("t3_floor", 1.00)) and (cv < m5v):
                reason = "WEAK_T3"
            elif trail_on and (cv <= pk_c * (1.0 - prm.get("trail_dd", 0.10))):
                reason = "TRAIL_DD"
            elif trail_on and (cv < m5v):
                reason = "TRAIL_MA5"
            elif tr == max_tr:
                reason = f"MAX_{max_tr - buy_ti}D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_ASYM_PRO_A":
        # Tiered wave-2 profit lock + T+2/T+3 fast cut, uncapped upside
        max_tr = min(buy_ti + int(prm.get("max_hold", 20)), T - 1)
        stop_px = max(p_in * prm.get("hard_stop", 0.93), sig_low * 0.995)
        pk_c, pk_h = p_in, float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        tier = 0  # 0=base, 1=armed(+12%), 2=wave2(+25%), 3=super(+50%)
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c, pk_h = max(pk_c, cv), max(pk_h, hv)
            g_c = pk_c / p_in - 1.0
            g_h = pk_h / p_in - 1.0
            if g_c >= 0.50:
                tier = max(tier, 3)
            elif g_c >= 0.25 or g_h >= 0.30:
                tier = max(tier, 2)
            elif g_c >= 0.12 or g_h >= 0.15:
                tier = max(tier, 1)
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            m10v = float(ma10[tr, j]) if np.isfinite(ma10[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_SIGLOW"
            elif tier >= 3 and (cv <= pk_c * 0.86 or cv < m5v):
                reason = "SUPER_TRAIL"
            elif tier == 2 and (cv <= pk_c * 0.89 or cv < m5v):
                reason = "WAVE2_TRAIL"
            elif tier == 1 and (cv < p_in * 1.03 or (cv < m5v and cv <= pk_c * 0.92)):
                reason = "ARM_LOCK"
            elif tier == 0 and d_h == 2 and (cv < p_in * 0.99) and (cv < m5v or cv < m10v):
                reason = "WEAK_T2"
            elif tier == 0 and d_h >= 3 and (cv < p_in * 1.01) and (cv < m5v):
                reason = "WEAK_T3"
            elif tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_ASYM_PRO_B":
        # Strict T+2 momentum test: by T+2 must be >= +2% or > MA5, else cut; ride MA5/ZT/DD10
        max_tr = min(buy_ti + 20, T - 1)
        stop_px = max(p_in * 0.93, sig_low * 0.995)
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_BASE"
            elif d_h == 2 and not (cv >= p_in * 1.02 or cv > m5v):
                reason = "FAIL_T2_MOM"
            elif d_h >= 3 and (cv < m5v):
                reason = "BRK_MA5"
            elif (pk_c / p_in - 1.0 >= 0.25) and (cv <= pk_c * 0.90):
                reason = "TRAIL_DD10"
            elif tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_ASYM_PRO_C":
        # T+1 hard stop only; T+2/T+3 cut losers below entry/MA10; profit >= +15% raises floor +5% & trails MA5/DD10
        max_tr = min(buy_ti + int(prm.get("max_hold", 20)), T - 1)
        stop_px = max(p_in * prm.get("hard_stop", 0.92), stop_low_3d)
        pk_c, pk_h = p_in, float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        armed_15, armed_30 = False, False
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c, pk_h = max(pk_c, cv), max(pk_h, hv)
            if pk_c / p_in - 1.0 >= prm.get("arm1", 0.15) or pk_h / p_in - 1.0 >= prm.get("arm1_h", 0.18):
                armed_15 = True
            if pk_c / p_in - 1.0 >= prm.get("arm2", 0.30):
                armed_30 = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            m10v = float(ma10[tr, j]) if np.isfinite(ma10[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_BASE"
            elif armed_30 and (cv <= pk_c * (1.0 - prm.get("dd2", 0.12)) or cv < m5v):
                reason = "TRAIL_30"
            elif armed_15 and (cv < p_in * prm.get("floor1", 1.05) or (cv < m5v and cv <= pk_c * (1.0 - prm.get("dd1", 0.08)))):
                reason = "TRAIL_15"
            elif (not armed_15) and d_h == 2 and (cv < p_in * prm.get("t2_cut", 0.985)) and (cv < m10v):
                reason = "WEAK_T2"
            elif (not armed_15) and d_h >= 4 and (cv < p_in * prm.get("t4_cut", 1.01)):
                reason = "STALL_T4"
            elif tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_BREAKEVEN_RIDE":
        # Once +8% touched, raise stop to +1%; once +20% touched, trail DD10 or MA5; T+3 < entry exits
        max_tr = min(buy_ti + 20, T - 1)
        stop_px = max(p_in * 0.92, stop_low_3d)
        pk_c, pk_h = p_in, float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        be_on, tr_on = False, False
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c, pk_h = max(pk_c, cv), max(pk_h, hv)
            if pk_h / p_in - 1.0 >= 0.08:
                be_on = True
            if pk_c / p_in - 1.0 >= 0.20:
                tr_on = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_BASE"
            elif tr_on and (cv <= pk_c * 0.90 or cv < m5v):
                reason = "TRAIL_20"
            elif be_on and (cv < p_in * 1.005):
                reason = "BE_STOP"
            elif (not tr_on) and d_h >= 3 and (cv < p_in):
                reason = "STALL_T3"
            elif tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_HYBRID_FAST":
        # Fast T+1/T+2 turnover + let ZT & strong winners run to +25%..+100%
        # T+1 close < p_in * 0.96 -> cut; T+2 close < p_in * 1.005 and not > MA5 -> cut
        # Ride ZT unconditionally; non-ZT after T+2 exit if close < MA5 (after +12% or T+3) or peak DD > 10%
        max_tr = min(buy_ti + 18, T - 1)
        stop_px = max(p_in * 0.92, sig_low)
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_BASE"
            elif d_h == 1 and (cv < p_in * 0.96):
                reason = "CUT_T1"
            elif d_h == 2 and (cv < p_in * 1.005) and (cv < m5v):
                reason = "CUT_T2"
            elif d_h >= 3 and (pk_c / p_in - 1.0 < 0.12) and (cv < p_in * 1.02 or cv < m5v):
                reason = "CUT_T3"
            elif (pk_c / p_in - 1.0 >= 0.12) and (cv <= pk_c * 0.90 or cv < m5v):
                reason = "TRAIL_WIN"
            elif tr == max_tr:
                reason = "MAX_18D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_TP20_ZT_RIDE":
        # Hybrid: if NOT ZT on exit check, take +20% TP intraday OR if it ALREADY hit ZT during hold, disable +20% TP cap & trail MA5/DD10!
        tgt = p_in * 1.20
        max_tr = min(buy_ti + 18, T - 1)
        stop_px = max(p_in * 0.92, stop_low_3d)
        had_zt = False
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            if is_zt[tr, j]:
                had_zt = True
                if tr < T - 1:
                    continue
            if not had_zt:
                hit, px_h = _try_tp(sh, tr, j, tgt)
                if hit:
                    return tr, float(px_h / p_in - 1.0), "TP20"
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_BASE"
            elif had_zt and (cv <= pk_c * 0.90 or cv < m5v):
                reason = "ZT_TRAIL"
            elif (not had_zt) and d_h == 2 and (cv < p_in * 0.985) and (cv < m5v):
                reason = "WEAK_T2"
            elif (not had_zt) and d_h >= 5 and (cv < p_in * 1.01):
                reason = "STALL_5D"
            elif tr == max_tr:
                reason = "MAX_18D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    raise ValueError(f"Unknown exit mode: {mode}")


def simulate_exits_batch(
    sh: dict[str, Any],
    df_sub: pd.DataFrame,
    modes: list[str],
    is_eod: bool = True,
    params_map: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    out = df_sub.copy().reset_index(drop=True)
    n = len(out)
    ti_arr = out["ti"].to_numpy(dtype=np.int32)
    t1_arr = out["t1"].to_numpy(dtype=np.int32) if "t1" in out.columns else ti_arr + 1
    j_arr = out["j"].to_numpy(dtype=np.int32)
    ac, ao = sh["ac"], sh["ao"]
    pmap = params_map or {}

    for m in modes:
        rets = np.full(n, np.nan, dtype=np.float64)
        exs = np.full(n, -1, dtype=np.int32)
        rsns = [""] * n
        prm = pmap.get(m)
        for i in range(n):
            sig_ti = int(ti_arr[i])
            buy_ti = sig_ti if is_eod else int(t1_arr[i])
            j = int(j_arr[i])
            p_in = float(ac[sig_ti, j]) if is_eod else float(ao[buy_ti, j])
            res = simulate_exit_single(sh, sig_ti, buy_ti, j, p_in, m, prm)
            if res is not None:
                exs[i], rets[i], rsns[i] = res
        pfx = "eod_" if is_eod else "t1o_"
        out[f"{pfx}{m}_ex"] = exs
        out[f"{pfx}{m}_ret"] = rets
        out[f"{pfx}{m}_rsn"] = rsns
    return out


def _nav_stats(rets: np.ndarray, years: float) -> tuple[float, float, float, float]:
    if len(rets) == 0:
        return 1.0, 0.0, 0.0, 0.0
    r = np.clip(rets, -0.99, 10.0)
    eq = np.cumprod(1.0 + r)
    mult = float(eq[-1])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(-np.min(eq / peak - 1.0))
    cagr = float(mult ** (1.0 / max(years, 0.1)) - 1.0) if mult > 0 else -1.0
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = float((np.mean(r) / sd) * math.sqrt(len(r) / max(years, 0.1))) if sd > 1e-12 else 0.0
    return mult, cagr, mdd, sharpe


def _trade_stats(rets: np.ndarray) -> tuple[float, float, float]:
    if len(rets) == 0:
        return 0.0, 0.0, 0.0
    w = rets > 0
    wr = float(w.mean())
    aw = float(rets[w].mean()) if w.any() else 0.0
    al = float(-rets[~w].mean()) if (~w).any() else 0.0
    plr = float(aw / al) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
    return float(rets.mean()), wr, plr


def simulate_k_slots_mtm(
    trades_sorted: list[tuple[int, int, float, str, float]],
    k_slots: int,
    rt_bps: float,
    dates: np.ndarray,
    period_mask: np.ndarray,
) -> dict[str, Any]:
    idxs = np.flatnonzero(period_mask)
    if len(idxs) < 2 or not trades_sorted:
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "avg_hold": 0.0}

    slot_free = [-1] * k_slots
    taken: list[tuple[int, int, float, str]] = []
    by_buy: dict[int, list[tuple[int, int, float, str]]] = defaultdict(list)
    for b_ti, ex_ti, g_ret, c_str, _sc in trades_sorted:
        by_buy[b_ti].append((b_ti, ex_ti, g_ret, c_str))

    for b_ti in sorted(by_buy.keys()):
        held_codes = set()
        for _, ex_ti, g_ret, c_str in by_buy[b_ti]:
            if c_str in held_codes:
                continue
            for s in range(k_slots):
                if b_ti >= slot_free[s]:
                    slot_free[s] = ex_ti + 1
                    taken.append((b_ti, ex_ti, g_ret, c_str))
                    held_codes.add(c_str)
                    break

    if not taken:
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "avg_hold": 0.0}

    c = rt_bps / 10000.0
    net_rets = np.array([(1.0 + x[2]) * (1.0 - c) - 1.0 for x in taken], dtype=np.float64)
    holds = np.array([x[1] - x[0] for x in taken], dtype=np.float64)

    if k_slots == 1:
        mult = float(np.prod(1.0 + np.clip(net_rets, -0.99, 10.0)))
        eq_curve = np.cumprod(1.0 + np.clip(net_rets, -0.99, 10.0))
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq_curve]))[1:]
        mdd = float(-np.min(eq_curve / pk - 1.0))
        s_r = np.sort(net_rets)
        ex3 = float(np.prod(1.0 + np.clip(s_r[:-3], -0.99, 10.0))) if len(net_rets) > 3 else 1.0
        ex5 = float(np.prod(1.0 + np.clip(s_r[:-5], -0.99, 10.0))) if len(net_rets) > 5 else 1.0
    else:
        slot_eq = np.ones(k_slots, dtype=np.float64) / k_slots
        nav_pts = [1.0]
        s_free = [-1] * k_slots
        for b_ti in sorted(by_buy.keys()):
            for _, ex_ti, g_ret, _c in by_buy[b_ti]:
                for s in range(k_slots):
                    if b_ti >= s_free[s]:
                        s_free[s] = ex_ti + 1
                        nr = (1.0 + g_ret) * (1.0 - c) - 1.0
                        slot_eq[s] *= (1.0 + nr)
                        nav_pts.append(float(np.sum(slot_eq)))
                        break
        mult = float(np.sum(slot_eq))
        eq_arr = np.array(nav_pts, dtype=np.float64)
        pk = np.maximum.accumulate(eq_arr)
        mdd = float(-np.min(eq_arr / pk - 1.0))
        top3_idx = set(np.argsort(net_rets)[-min(3, len(net_rets)):].tolist())
        top5_idx = set(np.argsort(net_rets)[-min(5, len(net_rets)):].tolist())
        slot_eq_3 = np.ones(k_slots, dtype=np.float64) / k_slots
        slot_eq_5 = np.ones(k_slots, dtype=np.float64) / k_slots
        s_free_ex = [-1] * k_slots
        cnt_t = 0
        for b_ti in sorted(by_buy.keys()):
            for _, ex_ti, g_ret, _c in by_buy[b_ti]:
                for s in range(k_slots):
                    if b_ti >= s_free_ex[s]:
                        s_free_ex[s] = ex_ti + 1
                        nr = (1.0 + g_ret) * (1.0 - c) - 1.0
                        if cnt_t not in top3_idx:
                            slot_eq_3[s] *= (1.0 + nr)
                        if cnt_t not in top5_idx:
                            slot_eq_5[s] *= (1.0 + nr)
                        cnt_t += 1
                        break
        ex3, ex5 = float(np.sum(slot_eq_3)), float(np.sum(slot_eq_5))

    mean_r, wr, plr = _trade_stats(net_rets)
    return {
        "n": int(len(net_rets)),
        "mean_pct": round(mean_r * 100, 3),
        "wr_pct": round(wr * 100, 2),
        "plr": round(plr, 3),
        "mult": round(mult, 4),
        "ex3_mult": round(ex3, 4),
        "ex5_mult": round(ex5, 4),
        "mdd_pct": round(mdd * 100, 2),
        "avg_hold": round(float(np.mean(holds)), 2),
    }


def eval_d15_modern(
    df_sub: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    rank_col: str,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    periods: dict[str, tuple[str, str, str | None]],
    costs_bps: tuple[int, ...] = (30, 50, 80, 100),
    tie_col: str = "amt_t_yi",
    tie_asc: bool = False,
) -> dict[str, Any]:
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]

    by_day: dict[int, list[tuple[float, float, int, str, float]]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_ti = int(r.buy_ti)
        rk = float(getattr(r, rank_col))
        g = float(getattr(r, ret_col))
        ex = int(getattr(r, ex_col))
        tie_v = float(getattr(r, tie_col, 0.0) or 0.0)
        adj_tie = -min(max(tie_v, 0.0), 1000.0) if tie_asc else min(max(tie_v, 0.0), 1000.0)
        by_day[b_ti].append((rk + 1e-6 * adj_tie, g, ex, str(r.code), rk))

    for b_ti in by_day:
        by_day[b_ti].sort(key=lambda x: (x[0], x[3]), reverse=True)

    out: dict[str, Any] = {}
    for pname, spec in periods.items():
        pm = in_period_mask(dates, spec)
        csi_m, yrs = csi300_period_mult(dates, csi300_c, spec)
        day_keys = [b_ti for b_ti in sorted(by_day.keys()) if pm[b_ti]]
        if not day_keys:
            out[pname] = {"days": 0, "csi300_mult": round(csi_m, 4)}
            continue

        ew_g = np.array([float(np.mean([x[1] for x in by_day[b_ti]])) for b_ti in day_keys], dtype=np.float64)
        ew_top1_g = np.array([by_day[b_ti][0][1] for b_ti in day_keys], dtype=np.float64)
        trades_flat: list[tuple[int, int, float, str, float]] = []
        for b_ti in day_keys:
            for _, g, ex, c_str, rk in by_day[b_ti]:
                trades_flat.append((b_ti, ex, g, c_str, rk))

        cost_tbl = {}
        for bps in costs_bps:
            c = bps / 10000.0
            ew_n = (1.0 + ew_g) * (1.0 - c) - 1.0
            ew1_n = (1.0 + ew_top1_g) * (1.0 - c) - 1.0
            ew_mean, ew_wr, ew_plr = _trade_stats(ew_n)
            ew_m, _, ew_mdd, _ = _nav_stats(ew_n, yrs)
            ex3_ew = float(np.prod(1.0 + np.clip(np.sort(ew_n)[:-3], -0.99, 10.0))) if len(ew_n) > 3 else 1.0
            ew1_m, _, _, _ = _nav_stats(ew1_n, yrs)
            _, ew1_wr, _ = _trade_stats(ew1_n)

            s1_res = simulate_k_slots_mtm(trades_flat, 1, bps, dates, pm)
            s2_res = simulate_k_slots_mtm(trades_flat, 2, bps, dates, pm)

            cost_tbl[f"{bps}bps"] = {
                "ew_days": int(len(ew_n)),
                "ew_mean_pct": round(ew_mean * 100, 3),
                "ew_wr_pct": round(ew_wr * 100, 2),
                "ew_plr": round(ew_plr, 3),
                "ew_mult": round(ew_m, 4),
                "ew_ex3_mult": round(ex3_ew, 4),
                "ew_mdd_pct": round(ew_mdd * 100, 2),
                "ew_excess_pp": round((ew_m - csi_m) * 100, 2),
                "ew_top1_mult": round(ew1_m, 4),
                "ew_top1_wr": round(ew1_wr * 100, 2),
                "s1": {**s1_res, "excess_pp": round((s1_res["mult"] - csi_m) * 100, 2)},
                "s2": {**s2_res, "excess_pp": round((s2_res["mult"] - csi_m) * 100, 2)},
            }

        out[pname] = {
            "days": int(len(ew_g)),
            "n_cand": int(len(trades_flat)),
            "gross_ew_mean_pct": round(float(ew_g.mean()) * 100, 3),
            "csi300_mult": round(csi_m, 4),
            "costs": cost_tbl,
        }
    return out

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_exits_500vec.py — Strictly Causal Exit Simulator (Baseline + High-Win-Rate Stepped/Split/BE Trees).
Enforces 3-Segment Physical Lock:
  - IS_20_23:   2020-08-24 .. 2023-12-31
  - VAL_EX924:  2024-01-01 .. 2025-06-30 excl 2024-09-24..10-10
  - VAULT:      2025-07-01 .. 2026-12-01 (LOCKED until Round 10!)
All breakeven/trailing arms triggered on bar `tr` apply starting `tr+1` (zero same-bar OHLC path lookahead!).
Zero yfinance (D12).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

IS_SUBPERIODS = {
    "IS_20_23": ("2020-08-24", "2023-12-31", None),
    "IS_21_23": ("2021-01-01", "2023-12-31", None),
    "Y2020H2": ("2020-08-24", "2020-12-31", None),
    "Y2021": ("2021-01-01", "2021-12-31", None),
    "Y2022": ("2022-01-01", "2022-12-31", None),
    "Y2023": ("2023-01-01", "2023-12-31", None),
}

VAL_PERIODS = {
    "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
    "VAL_ALL": ("2024-01-01", "2025-06-30", None),
    "Y2024_EX924": ("2024-01-01", "2024-12-31", "short"),
    "Y2025H1": ("2025-01-01", "2025-06-30", None),
}

ROUND10_PERIODS = {
    "IS_20_23": ("2020-08-24", "2023-12-31", None),
    "IS_21_23": ("2021-01-01", "2023-12-31", None),
    "VAL_EX924": ("2024-01-01", "2025-06-30", "short"),
    "VAL_ALL": ("2024-01-01", "2025-06-30", None),
    "VAULT": ("2025-07-01", "2026-12-01", None),
    "VAULT_25H2": ("2025-07-01", "2025-12-31", None),
    "VAULT_26": ("2026-01-01", "2026-12-01", None),
    "MODERN_5Y": ("2021-01-01", "2026-12-01", None),
    "MODERN_5Y_EX924": ("2021-01-01", "2026-12-01", "short"),
    "FULL_MODERN": ("2020-08-24", "2026-12-01", None),
    "REC_1Y": ("2025-12-01", "2026-12-01", None),
}


def in_period_mask(dates_arr: np.ndarray, spec: tuple[str, str, str | None]) -> np.ndarray:
    s_dt, e_dt, ex_mode = spec
    m = (dates_arr >= s_dt) & (dates_arr <= e_dt)
    if ex_mode == "short":
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-10-10"))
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
    is_dt, is_zt = d["is_dt"], d["is_zt"]
    sellable_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)
    sellable_close = ht & (~is_dt if strict_dt_close else ~d["is_locked_dt"]) & np.isfinite(ac) & (ac > 0)
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    return {
        "T": d["T"], "ao": ao, "ah": ah, "al": al, "ac": ac, "ht": ht,
        "ma5": d["ma5"], "ma10": d["ma10"], "ma20": d["ma20"],
        "is_zt": is_zt, "is_dt": is_dt,
        "sellable_open": sellable_open, "sellable_close": sellable_close, "zt_px_adj": zt_px_adj,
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
    T = sh["T"]
    first_sell = buy_ti + 1
    if first_sell >= T or not (np.isfinite(p_in) and p_in > 0):
        return None
    prm = params or {}
    ht, ac, ah, al, ao, ma5, is_zt, sc = sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ao"], sh["ma5"], sh["is_zt"], sh["sellable_close"]

    lo_s = max(0, sig_ti - 2)
    lows_3d = al[lo_s : sig_ti + 1, j]
    fin = lows_3d[np.isfinite(lows_3d)]
    stop_low_3d = float(np.min(fin)) if len(fin) > 0 else p_in * 0.90

    # 1. Fixed TP + ZT Ride + Stall Cut family (Baseline TP15_D7 & tighter TP8/TP10/TP12/TP14)
    if mode.startswith("X_TP_STALL_"):
        # mode examples: X_TP_STALL_15_7, X_TP_STALL_10_5, X_TP_STALL_12_5, X_TP_STALL_8_4
        parts = mode.split("_")
        tp = float(prm.get("tp", int(parts[3]) / 100.0))
        stall_d = int(prm.get("stall_day", int(parts[4])))
        stall_floor = float(prm.get("stall_floor", 1.02))
        max_h = int(prm.get("max_hold", 10))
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
            cv = float(ac[tr, j])
            d_h = tr - buy_ti
            reason = ""
            if cv < stop_3d_cap:
                reason = "STOP_3DLOW"
            elif stall_d > 0 and d_h >= stall_d and cv < p_in * stall_floor:
                reason = f"STALL_{stall_d}D"
            elif tr == max_tr:
                reason = f"MAX_{max_h}D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    # 2. Causal Next-Day Armed Breakeven + ZT Ride + TP (Zero same-bar OHLC assumption!)
    if mode == "X_BE_WIN_RIDE":
        tp = float(prm.get("tp", 0.14))
        arm_h = float(prm.get("arm_h", 0.06))
        be_floor = float(prm.get("be_floor", 1.01))
        stall_d = int(prm.get("stall_day", 5))
        stall_floor = float(prm.get("stall_floor", 1.015))
        max_h = int(prm.get("max_hold", 10))
        stop_cap = float(prm.get("stop_cap", 0.90))
        stop_px = max(p_in * stop_cap, stop_low_3d)
        tgt = p_in * (1.0 + tp)
        max_tr = min(buy_ti + max_h, T - 1)
        be_armed = False
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                return tr, float(px_h / p_in - 1.0), f"TP{int(round(tp*100))}"
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            # Check armed floor (only from PREVIOUS bar!) BEFORE arming on current bar's high
            if is_zt[tr, j] and tr < T - 1:
                be_armed = True
                continue
            d_h = tr - buy_ti
            reason = ""
            if cv < stop_px:
                reason = "STOP_3DLOW"
            elif be_armed and cv < p_in * be_floor:
                reason = "BE_PROTECT"
            elif stall_d > 0 and d_h >= stall_d and cv < p_in * stall_floor:
                reason = f"STALL_{stall_d}D"
            elif tr == max_tr:
                reason = f"MAX_{max_h}D"
            if reason:
                if sc[tr, j]:
                    return tr, float(cv / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEF"
            if hv / p_in - 1.0 >= arm_h:
                be_armed = True
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    # 3. Causal 50/50 Split Limit Ladder (50% sold at tp1, remaining 50% rides ZT/tp2/BE floor until final exit)
    # Single-slot occupancy remains full [buy_ti, final_ex_ti] so zero capital overlap inflation!
    if mode == "X_SPLIT_LADDER":
        tp1 = float(prm.get("tp1", 0.07))
        tp2 = float(prm.get("tp2", 0.16))
        w1 = float(prm.get("w1", 0.50))
        be_floor = float(prm.get("be_floor", 1.005))
        stall_d = int(prm.get("stall_day", 5))
        max_h = int(prm.get("max_hold", 10))
        stop_cap = float(prm.get("stop_cap", 0.90))
        stop_px = max(p_in * stop_cap, stop_low_3d)
        tgt1, tgt2 = p_in * (1.0 + tp1), p_in * (1.0 + tp2)
        max_tr = min(buy_ti + max_h, T - 1)
        leg1_done = False
        leg1_ret = 0.0
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            was_leg1_done = leg1_done
            # Check TP2 first (if gap open >= tgt2, both legs fill at open!)
            hit2, px2 = _try_tp(sh, tr, j, tgt2)
            if hit2:
                r2 = float(px2 / p_in - 1.0)
                tot_r = (w1 * leg1_ret + (1.0 - w1) * r2) if leg1_done else r2
                return tr, tot_r, f"TP2_{int(round(tp2*100))}"
            if (not leg1_done):
                hit1, px1 = _try_tp(sh, tr, j, tgt1)
                if hit1:
                    leg1_done = True
                    leg1_ret = float(px1 / p_in - 1.0)
            if is_zt[tr, j] and tr < T - 1:
                continue
            cv = float(ac[tr, j])
            d_h = tr - buy_ti
            reason = ""
            if cv < stop_px:
                reason = "STOP_3DLOW"
            elif was_leg1_done and cv < p_in * be_floor:
                reason = "LEG2_BE"
            elif stall_d > 0 and d_h >= stall_d and cv < p_in * 1.015:
                reason = f"STALL_{stall_d}D"
            elif tr == max_tr:
                reason = f"MAX_{max_h}D"
            if reason:
                if sc[tr, j]:
                    ex_i, r2 = tr, float(cv / p_in - 1.0)
                else:
                    ex_i, ex_px = _defer_close(sh, tr + 1, j, T)
                    r2 = float(ex_px / p_in - 1.0)
                    reason += "_DEF"
                tot_r = (w1 * leg1_ret + (1.0 - w1) * r2) if leg1_done else r2
                return ex_i, tot_r, ("S1+" + reason) if leg1_done else reason
        ex_i, ex_px = _defer_close(sh, max_tr, j, T)
        r2 = float(ex_px / p_in - 1.0)
        tot_r = (w1 * leg1_ret + (1.0 - w1) * r2) if leg1_done else r2
        return ex_i, tot_r, "END"

    # 4. ZT-Unlocked Dynamic TP: if NOT ZT yet take TP10/TP12; if hit ZT, ride until MA5 break or TP22!
    if mode == "X_ZT_UNLOCK_RIDE":
        tp_base = float(prm.get("tp_base", 0.10))
        tp_zt = float(prm.get("tp_zt", 0.25))
        stall_d = int(prm.get("stall_day", 5))
        max_h = int(prm.get("max_hold", 10))
        stop_px = max(p_in * prm.get("stop_cap", 0.90), stop_low_3d)
        max_tr = min(buy_ti + max_h, T - 1)
        had_zt = False
        pk_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            tgt = p_in * (1.0 + (tp_zt if had_zt else tp_base))
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                return tr, float(px_h / p_in - 1.0), "TP_ZT" if had_zt else "TP_BASE"
            if is_zt[tr, j]:
                had_zt = True
                if tr < T - 1:
                    continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            reason = ""
            if cv < stop_px:
                reason = "STOP_3DLOW"
            elif had_zt and (cv < m5v or cv <= pk_c * 0.91):
                reason = "ZT_TRAIL"
            elif (not had_zt) and stall_d > 0 and d_h >= stall_d and cv < p_in * 1.015:
                reason = f"STALL_{stall_d}D"
            elif tr == max_tr:
                reason = f"MAX_{max_h}D"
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
    specs: list[tuple[str, str, dict[str, float] | None]],
    is_eod: bool = True,
) -> pd.DataFrame:
    """`specs` = [(col_prefix, mode, params), ...]"""
    out = df_sub.copy().reset_index(drop=True)
    n = len(out)
    ti_arr = out["ti_hub"].to_numpy(dtype=np.int32)
    t1_arr = ti_arr + 1
    j_arr = out["j_hub"].to_numpy(dtype=np.int32)
    ac, ao = sh["ac"], sh["ao"]

    for col_pfx, mode, prm in specs:
        rets = np.full(n, np.nan, dtype=np.float64)
        exs = np.full(n, -1, dtype=np.int32)
        rsns = [""] * n
        for i in range(n):
            sig_ti = int(ti_arr[i])
            buy_ti = sig_ti if is_eod else int(t1_arr[i])
            j = int(j_arr[i])
            if buy_ti >= sh["T"] or j < 0:
                continue
            p_in = float(ac[sig_ti, j]) if is_eod else float(ao[buy_ti, j])
            res = simulate_exit_single(sh, sig_ti, buy_ti, j, p_in, mode, prm)
            if res is not None:
                exs[i], rets[i], rsns[i] = res
        out[f"{col_pfx}_ex"] = exs
        out[f"{col_pfx}_ret"] = rets
        out[f"{col_pfx}_rsn"] = rsns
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


def _trade_stats(rets: np.ndarray) -> tuple[float, float, float, float]:
    if len(rets) == 0:
        return 0.0, 0.0, 0.0, 0.0
    w = rets > 0
    wr = float(w.mean())
    aw = float(rets[w].mean()) if w.any() else 0.0
    al = float(-rets[~w].mean()) if (~w).any() else 0.0
    plr = float(aw / al) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
    return float(rets.mean()), float(np.median(rets)), wr, plr


def simulate_k_slots_mtm(
    trades_sorted: list[tuple[int, int, float, str, float]],
    k_slots: int,
    rt_bps: float,
    dates: np.ndarray,
    period_mask: np.ndarray,
) -> dict[str, Any]:
    idxs = np.flatnonzero(period_mask)
    if len(idxs) < 2 or not trades_sorted:
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "avg_hold": 0.0}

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
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "avg_hold": 0.0}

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
                        slot_eq[s] *= (1.0 + ((1.0 + g_ret) * (1.0 - c) - 1.0))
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

    mean_r, med_r, wr, plr = _trade_stats(net_rets)
    return {
        "n": int(len(net_rets)),
        "mean_pct": round(mean_r * 100, 3),
        "med_pct": round(med_r * 100, 3),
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
    costs_bps: tuple[int, ...] = (30, 50, 80, 100, 120),
    tie_col: str = "amt_t_yi",
    tie_asc: bool = False,
    buy_ti_col: str = "buy_ti_hub",
) -> dict[str, Any]:
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]

    by_day: dict[int, list[tuple[float, float, int, str, float]]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_ti = int(getattr(r, buy_ti_col))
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
        trades_flat = [(b_ti, ex, g, c_str, rk) for b_ti in day_keys for _, g, ex, c_str, rk in by_day[b_ti]]

        cost_tbl = {}
        for bps in costs_bps:
            c = bps / 10000.0
            ew_n = (1.0 + ew_g) * (1.0 - c) - 1.0
            ew_mean, ew_med, ew_wr, ew_plr = _trade_stats(ew_n)
            ew_m, _, ew_mdd, _ = _nav_stats(ew_n, yrs)
            ex3_ew = float(np.prod(1.0 + np.clip(np.sort(ew_n)[:-3], -0.99, 10.0))) if len(ew_n) > 3 else 1.0
            s1_res = simulate_k_slots_mtm(trades_flat, 1, bps, dates, pm)
            s2_res = simulate_k_slots_mtm(trades_flat, 2, bps, dates, pm)

            cost_tbl[f"{bps}bps"] = {
                "ew_days": int(len(ew_n)),
                "ew_mean_pct": round(ew_mean * 100, 3),
                "ew_med_pct": round(ew_med * 100, 3),
                "ew_wr_pct": round(ew_wr * 100, 2),
                "ew_plr": round(ew_plr, 3),
                "ew_mult": round(ew_m, 4),
                "ew_ex3_mult": round(ex3_ew, 4),
                "ew_mdd_pct": round(ew_mdd * 100, 2),
                "ew_excess_pp": round((ew_m - csi_m) * 100, 2),
                "s1": {**s1_res, "excess_pp": round((s1_res["mult"] - csi_m) * 100, 2)},
                "s2": {**s2_res, "excess_pp": round((s2_res["mult"] - csi_m) * 100, 2)},
            }

        out[pname] = {
            "days": int(len(ew_g)),
            "n_cand": int(len(trades_flat)),
            "csi300_mult": round(csi_m, 4),
            "costs": cost_tbl,
        }
    return out

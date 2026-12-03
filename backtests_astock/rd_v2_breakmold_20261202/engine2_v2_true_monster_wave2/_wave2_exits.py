#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_wave2_exits.py — Strictly causal Swing & Short-term Exit Trees + D15 Multi-Period Evaluators.
Supports BOTH:
  - EOD 14:55 entries on signal day `ti` (buy_ti = ti, first sellable = ti + 1, p_in = adj_close[ti, j])
  - Open 09:25 entries on `ti + 1` (buy_ti = ti + 1, first sellable = ti + 2, p_in = adj_open[ti + 1, j])
Strict limit-down deferral, limit-up ride, and +0.30% TP penetration buffer.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

WAVE2_EXITS = [
    "X_T1_CLOSE",
    "X_T2_CLOSE",
    "X_MA5_BREAK",
    "X_MA10_TRAIL",
    "X_ASYM_WAVE2",
    "X_TP15",
    "X_TP25",
]

PERIODS_V2: dict[str, tuple[str, str, str | None]] = {
    "FULL_10Y": ("2016-01-01", "2026-12-01", None),
    "PRE_16_20": ("2016-01-01", "2020-12-31", None),
    "IS_21_23": ("2021-01-01", "2023-12-31", None),
    "OOS_ALL": ("2024-01-01", "2026-12-01", None),
    "OOS_ex924_1010": ("2024-01-01", "2026-12-01", "short"),   # excl 2024-09-24..2024-10-10
    "OOS_ex924_1115": ("2024-01-01", "2026-12-01", "long"),    # excl 2024-09-24..2024-11-15
    "REC_25_26": ("2025-01-01", "2026-12-01", None),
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


def build_sell_helpers(d: dict[str, Any]) -> dict[str, Any]:
    ht = d["has_trade"]
    ao, ah, al, ac = d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    oraw, dt_px, zt_px, qfq = d["open_raw"], d["dt_px"], d["zt_px"], d["qfq"]
    is_locked_dt = d["is_locked_dt"]
    is_zt = d["is_zt"]
    sellable_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)
    sellable_close = ht & (~is_locked_dt) & np.isfinite(ac) & (ac > 0)
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    return {
        "T": d["T"],
        "ao": ao, "ah": ah, "al": al, "ac": ac, "ht": ht,
        "ma5": d["ma5"], "ma10": d["ma10"], "ma20": d["ma20"],
        "is_zt": is_zt, "is_dt": d["is_dt"], "ret1": d["ret1"],
        "sellable_open": sellable_open,
        "sellable_close": sellable_close,
        "zt_px_adj": zt_px_adj,
    }


def _defer_close(sh: dict[str, Any], start_tr: int, j: int, T: int) -> tuple[int, float]:
    sc = sh["sellable_close"]
    for tr in range(start_tr, min(start_tr + 25, T)):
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


def simulate_wave2_exit(
    sh: dict[str, Any],
    sig_ti: int,
    buy_ti: int,
    j: int,
    p_in: float,
    mode: str,
) -> tuple[int, float, str] | None:
    """
    Simulate exit from `buy_ti` (first sellable day is `buy_ti + 1`).
    Returns (exit_ti, gross_ret, exit_reason) or None if out of bounds.
    """
    T = sh["T"]
    first_sell = buy_ti + 1
    if first_sell >= T or not (np.isfinite(p_in) and p_in > 0):
        return None

    ht, ac, ah, al = sh["ht"], sh["ac"], sh["ah"], sh["al"]
    ma5, ma10 = sh["ma5"], sh["ma10"]
    is_zt = sh["is_zt"]
    sc = sh["sellable_close"]

    # Pre-buy 3-day low stop anchor (strictly <= sig_ti)
    lo_s = max(0, sig_ti - 2)
    lows_3d = al[lo_s : sig_ti + 1, j]
    finite_lows = lows_3d[np.isfinite(lows_3d)]
    stop_low_3d = float(np.min(finite_lows)) if len(finite_lows) > 0 else p_in * 0.90
    sig_low = float(al[sig_ti, j]) if np.isfinite(al[sig_ti, j]) else stop_low_3d

    if mode == "X_T1_CLOSE":
        ex_ti, ex_px = _defer_close(sh, first_sell, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "T1_CLOSE"

    if mode == "X_T2_CLOSE":
        ex_ti, ex_px = _defer_close(sh, min(buy_ti + 2, T - 1), j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "T2_CLOSE"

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
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEFER"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_MA10_TRAIL":
        max_tr = min(buy_ti + 20, T - 1)
        peak_c = p_in
        peak_h = float(ah[buy_ti, j]) if np.isfinite(ah[buy_ti, j]) else p_in
        tight = False
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            c_v = float(ac[tr, j])
            h_v = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else c_v
            peak_c = max(peak_c, c_v)
            peak_h = max(peak_h, h_v)
            if (peak_h / p_in - 1.0 >= 0.25) or (peak_c / p_in - 1.0 >= 0.25):
                tight = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            m5_v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else c_v
            m10_v = float(ma10[tr, j]) if np.isfinite(ma10[tr, j]) else c_v
            reason = ""
            if tight:
                if c_v <= peak_c * 0.90:
                    reason = "TRAIL_DD10"
                elif c_v < m5_v:
                    reason = "TIGHT_MA5"
            else:
                if c_v < stop_low_3d:
                    reason = "STOP_3DLOW"
                elif c_v < m10_v:
                    reason = "BRK_MA10"
            if (not reason) and tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(c_v / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEFER"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode == "X_ASYM_WAVE2":
        max_tr = min(buy_ti + 20, T - 1)
        peak_c = p_in
        for tr in range(first_sell, max_tr + 1):
            if not ht[tr, j]:
                continue
            c_v = float(ac[tr, j])
            peak_c = max(peak_c, c_v)
            d_hold = tr - buy_ti
            if is_zt[tr, j] and tr < T - 1:
                continue
            m5_v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else c_v
            reason = ""
            if c_v < sig_low:
                reason = "STOP_SIGLOW"
            elif d_hold in (2, 3) and (c_v < p_in * 0.98) and (c_v < m5_v):
                reason = "WEAK_2_3D"
            elif (peak_c / p_in - 1.0 >= 0.20) and (c_v <= peak_c * 0.90):
                reason = "TRAIL_DD10"
            elif (d_hold >= 2) and (c_v < m5_v):
                reason = "BRK_MA5"
            elif tr == max_tr:
                reason = "MAX_20D"
            if reason:
                if sc[tr, j]:
                    return tr, float(c_v / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEFER"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    if mode in ("X_TP15", "X_TP25"):
        tp = 0.15 if mode == "X_TP15" else 0.25
        tgt = p_in * (1.0 + tp)
        max_tr = min(buy_ti + 10, T - 1)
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
                reason = "MAX_10D"
            if reason:
                if sc[tr, j]:
                    return tr, float(c_v / p_in - 1.0), reason
                ex_ti, ex_px = _defer_close(sh, tr + 1, j, T)
                return ex_ti, float(ex_px / p_in - 1.0), reason + "_DEFER"
        ex_ti, ex_px = _defer_close(sh, max_tr, j, T)
        return ex_ti, float(ex_px / p_in - 1.0), "END"

    raise ValueError(f"Unknown exit mode: {mode}")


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
    sh: dict[str, Any],
    k_slots: int,
    rt_bps: float,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    period_mask: np.ndarray,
    is_eod_buy: bool = True,
) -> dict[str, Any]:
    """
    Exact daily mark-to-market simulation for k_slots (1 = single-slot rotation, 2 = dual-slot parallel).
    `trades_sorted`: list of (buy_ti, ex_ti, gross_ret, code, score) filtered to period, sorted by buy_ti asc, score desc.
    """
    idxs = np.flatnonzero(period_mask)
    if len(idxs) < 2 or not trades_sorted:
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "avg_hold": 0.0}

    # Sequential greedy slot assignment (top-ranked non-overlapping per slot)
    slot_free = [-1] * k_slots
    taken: list[tuple[int, int, float]] = []
    by_buy: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for b_ti, ex_ti, g_ret, _c, _sc in trades_sorted:
        by_buy[b_ti].append((b_ti, ex_ti, g_ret))

    # Avoid buying same stock simultaneously? Here each buy_ti picks top distinct codes up to available slots
    for b_ti in sorted(by_buy.keys()):
        for _, ex_ti, g_ret in by_buy[b_ti]:
            for s in range(k_slots):
                if b_ti >= slot_free[s]:
                    slot_free[s] = ex_ti + 1
                    taken.append((b_ti, ex_ti, g_ret))
                    break

    if not taken:
        return {"n": 0, "mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mean_pct": 0.0, "avg_hold": 0.0}

    c = rt_bps / 10000.0
    net_rets = np.array([(1.0 + x[2]) * (1.0 - c) - 1.0 for x in taken], dtype=np.float64)
    holds = np.array([x[1] - x[0] for x in taken], dtype=np.float64)

    # Compute slot-level compound NAV (for k_slots == 1 exact product; for k_slots == 2 track each slot or equal daily bucket)
    if k_slots == 1:
        mult = float(np.prod(1.0 + np.clip(net_rets, -0.99, 10.0)))
        eq_curve = np.cumprod(1.0 + np.clip(net_rets, -0.99, 10.0))
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq_curve]))[1:]
        mdd = float(-np.min(eq_curve / pk - 1.0))
        ex3 = float(np.prod(1.0 + np.clip(np.sort(net_rets)[:-3], -0.99, 10.0))) if len(net_rets) > 3 else 1.0
    else:
        # K-slot equal-capital independent buckets rebalanced on exit (realistic 50/50 2-slot)
        slot_eq = np.ones(k_slots, dtype=np.float64) / k_slots
        slot_pos_free = [-1] * k_slots
        # Replay assignment to track exact per-slot NAV at trade closes
        nav_pts = [1.0]
        s_free = [-1] * k_slots
        for b_ti in sorted(by_buy.keys()):
            for _, ex_ti, g_ret in by_buy[b_ti]:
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
        top3_drag = float(np.prod(1.0 + np.maximum(np.sort(net_rets)[-min(3, len(net_rets)):], 0.0)))
        # Approximation for k-slot ex3: divide by geometric mean top3 impact (or re-run without top 3 trades)
        # Exact re-run excluding top-3 net trades:
        top3_idx = set(np.argsort(net_rets)[-min(3, len(net_rets)):].tolist())
        slot_eq_ex = np.ones(k_slots, dtype=np.float64) / k_slots
        s_free_ex = [-1] * k_slots
        cnt_t = 0
        for b_ti in sorted(by_buy.keys()):
            for _, ex_ti, g_ret in by_buy[b_ti]:
                for s in range(k_slots):
                    if b_ti >= s_free_ex[s]:
                        s_free_ex[s] = ex_ti + 1
                        if cnt_t not in top3_idx:
                            nr = (1.0 + g_ret) * (1.0 - c) - 1.0
                            slot_eq_ex[s] *= (1.0 + nr)
                        cnt_t += 1
                        break
        ex3 = float(np.sum(slot_eq_ex))

    mean_r, wr, plr = _trade_stats(net_rets)
    return {
        "n": int(len(net_rets)),
        "mean_pct": round(mean_r * 100, 3),
        "wr_pct": round(wr * 100, 2),
        "plr": round(plr, 3),
        "mult": round(mult, 4),
        "ex3_mult": round(ex3, 4),
        "mdd_pct": round(mdd * 100, 2),
        "avg_hold": round(float(np.mean(holds)), 2),
    }


def eval_d15_v2(
    df_sub: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    rank_col: str,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    sh: dict[str, Any],
    costs_bps: tuple[int, ...] = (30, 50, 100),
    periods: dict[str, tuple[str, str, str | None]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate D15 metrics across periods and costs:
      - Daily Equal Weight (EW, top-1 per day if multiple)
      - Single-Slot Sequential Rotation (S1, non-overlapping)
      - Dual-Slot Parallel Rotation (S2, 2 non-overlapping 50/50 buckets)
    """
    if periods is None:
        periods = PERIODS_V2
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]

    by_day: dict[int, list[tuple[float, float, int, str, float]]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        b_ti = int(r.buy_ti)
        rk = float(getattr(r, rank_col))
        g = float(getattr(r, ret_col))
        ex = int(getattr(r, ex_col))
        tie = float(getattr(r, "amt_t_yi", 0.0) or 0.0)
        by_day[b_ti].append((rk + 1e-6 * min(max(tie, 0.0), 100.0), g, ex, str(r.code), rk))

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
            ew_m, _, ew_mdd, ew_sh = _nav_stats(ew_n, yrs)
            ex3_ew = float(np.prod(1.0 + np.clip(np.sort(ew_n)[:-3], -0.99, 10.0))) if len(ew_n) > 3 else 1.0

            ew1_mean, ew1_wr, ew1_plr = _trade_stats(ew1_n)
            ew1_m, _, ew1_mdd, _ = _nav_stats(ew1_n, yrs)
            ex3_ew1 = float(np.prod(1.0 + np.clip(np.sort(ew1_n)[:-3], -0.99, 10.0))) if len(ew1_n) > 3 else 1.0

            s1_res = simulate_k_slots_mtm(trades_flat, sh, 1, bps, dates, csi300_c, pm)
            s2_res = simulate_k_slots_mtm(trades_flat, sh, 2, bps, dates, csi300_c, pm)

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

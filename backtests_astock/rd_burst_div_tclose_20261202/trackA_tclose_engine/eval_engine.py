#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
eval_engine.py
Exact T+1 exit simulator (E1, E2 intraday TP +0.30% buffer + B1 ZT ride, E3 T+2/ZTR)
with strict limit-down lock deferral and D15 multi-period evaluation engine.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


PERIODS_10Y = {
    "ALL_10Y": ("2016-01-01", "2026-12-01", False),
    "PRE_16_20": ("2016-01-01", "2020-12-31", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-12-01", False),
    "OOS_ex924": ("2024-01-01", "2026-12-01", True),
    "REC_25_26": ("2025-01-01", "2026-12-01", False),
}

PERIODS_KPL = {
    "ALL_KPL": ("2018-04-03", "2026-12-01", False),
    "PRE_18_20": ("2018-04-03", "2020-12-31", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-12-01", False),
    "OOS_ex924": ("2024-01-01", "2026-12-01", True),
    "REC_25_26": ("2025-01-01", "2026-12-01", False),
}


def in_period_mask(dates_arr: np.ndarray, spec: tuple[str, str, bool]) -> np.ndarray:
    s_dt, e_dt, ex924 = spec
    m = (dates_arr >= s_dt) & (dates_arr <= e_dt)
    if ex924:
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-11-15"))
    return m


def csi300_period_mult(dates: np.ndarray, csi300_c: np.ndarray, spec: tuple[str, str, bool]) -> tuple[float, float]:
    m = in_period_mask(dates, spec)
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    sel = d_ret[m]
    if len(sel) < 2:
        return 1.0, 1.0
    return float(np.prod(1.0 + sel)), len(sel) / 242.0


def simulate_exits(
    ti_arr: np.ndarray,
    j_arr: np.ndarray,
    d: dict[str, Any],
    mode: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Buy at T 14:55 (adj_close[T, j]). T+1 opens full sell flexibility.
    Enforces +0.30% limit-order penetration buffer and strict limit-down lock deferral.
    """
    T = d["T"]
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    ht, is_zt, is_locked_dt = d["has_trade"], d["is_zt"], d["is_locked_dt"]
    sellable_close = ht & (~is_locked_dt)

    n = len(ti_arr)
    g = np.full(n, np.nan, dtype=np.float64)
    ex = np.full(n, -1, dtype=np.int32)
    reasons = [""] * n

    for idx in range(n):
        ti, j = int(ti_arr[idx]), int(j_arr[idx])
        if ti + 1 >= T:
            continue
        p_in = float(ac[ti, j])
        if not (p_in > 0 and np.isfinite(p_in)):
            continue
        tk = ti + 1

        if mode == "E1":
            for r in range(1, 20):
                tr = ti + r
                if tr >= T:
                    break
                if sellable_close[tr, j]:
                    g[idx] = float(ac[tr, j] / p_in - 1.0)
                    ex[idx] = tr
                    reasons[idx] = "E1_T1_CLOSE" if r == 1 else f"DT_DEFER_T{r}"
                    break
            continue

        if mode == "E3_T2":
            for r in range(2, 20):
                tr = ti + r
                if tr >= T:
                    break
                if sellable_close[tr, j]:
                    g[idx] = float(ac[tr, j] / p_in - 1.0)
                    ex[idx] = tr
                    reasons[idx] = "E3_T2_CLOSE" if r == 2 else f"DT_DEFER_T{r}"
                    break
            continue

        if mode == "E3_ZTR":
            if ht[tk, j] and is_zt[tk, j]:
                for r in range(1, 20):
                    tr = ti + r
                    if tr >= T:
                        break
                    if ht[tr, j] and (not is_zt[tr, j]) and sellable_close[tr, j]:
                        g[idx] = float(ac[tr, j] / p_in - 1.0)
                        ex[idx] = tr
                        reasons[idx] = f"B1_ZT_RIDE_T{r}"
                        break
            if np.isnan(g[idx]):
                for r in range(2, 20):
                    tr = ti + r
                    if tr >= T:
                        break
                    if sellable_close[tr, j]:
                        g[idx] = float(ac[tr, j] / p_in - 1.0)
                        ex[idx] = tr
                        reasons[idx] = "E3_T2_CLOSE" if r == 2 else f"DT_DEFER_T{r}"
                        break
            continue

        if mode.startswith("E2_TP"):
            parts = mode.split("_")
            tp = float(parts[1][2:]) / 100.0
            ztr = (len(parts) > 2 and parts[2] == "ZTR")
            tgt = p_in * (1.0 + tp)
            if ht[tk, j]:
                if ztr and is_zt[tk, j]:
                    for r in range(1, 20):
                        tr = ti + r
                        if tr >= T:
                            break
                        if ht[tr, j] and (not is_zt[tr, j]) and sellable_close[tr, j]:
                            g[idx] = float(ac[tr, j] / p_in - 1.0)
                            ex[idx] = tr
                            reasons[idx] = f"B1_ZT_RIDE_T{r}"
                            break
                    if np.isfinite(g[idx]):
                        continue
                elif not is_zt[tk, j]:
                    if ao[tk, j] >= tgt * 1.003:
                        g[idx] = float(ao[tk, j] / p_in - 1.0)
                        ex[idx] = tk
                        reasons[idx] = f"TP{int(tp*100)}_GAP_OPEN"
                        continue
                    if ah[tk, j] >= tgt * 1.003:
                        g[idx] = tp
                        ex[idx] = tk
                        reasons[idx] = f"TP{int(tp*100)}_INTRADAY"
                        continue
            for r in range(1, 20):
                tr = ti + r
                if tr >= T:
                    break
                if sellable_close[tr, j]:
                    g[idx] = float(ac[tr, j] / p_in - 1.0)
                    ex[idx] = tr
                    reasons[idx] = "T1_CLOSE_FALLBACK" if r == 1 else f"DT_DEFER_T{r}"
                    break
            continue
        raise ValueError(f"Unknown exit mode: {mode}")

    return g, ex, reasons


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


def compute_d15_report(
    ti_arr: np.ndarray,
    ex_arr: np.ndarray,
    gross_arr: np.ndarray,
    rank_arr: np.ndarray,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    periods_dict: dict[str, tuple[str, str, bool]],
    cost_rt: float = 0.0030,
    topk: int = 3,
) -> dict[str, Any]:
    """Compute D15 multi-period stats for Date-EW (Top-K) and 1-Slot Sequential (Top-1)."""
    ok = np.isfinite(gross_arr) & (ex_arr >= 0)
    ti_v, ex_v, g_v, rk_v = ti_arr[ok], ex_arr[ok], gross_arr[ok], rank_arr[ok]

    by_day: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    for k in range(len(ti_v)):
        by_day[int(ti_v[k])].append((float(rk_v[k]), float(g_v[k]), int(ex_v[k])))
    for ti_d in by_day:
        by_day[ti_d].sort(key=lambda x: x[0], reverse=True)

    out: dict[str, Any] = {}
    for pname, spec in periods_dict.items():
        pm = in_period_mask(dates, spec)
        csi_m, yrs = csi300_period_mult(dates, csi300_c, spec)

        # Top-K Date EW & Top-K Basket Sequential
        ew_gross, ew_net, b1_net, s1_net, topk_trades_net, topk_trades_gross = [], [], [], [], [], []
        free_b1, free_s1 = -1, -1
        for ti_d in sorted(by_day.keys()):
            if not pm[ti_d]:
                continue
            cands = by_day[ti_d][:topk]
            g_list = [x[1] for x in cands]
            n_list = [(1.0 + x[1]) * (1.0 - cost_rt) - 1.0 for x in cands]
            topk_trades_gross.extend(g_list)
            topk_trades_net.extend(n_list)
            ew_gross.append(float(np.mean(g_list)))
            ew_net.append(float(np.mean(n_list)))
            if ti_d >= free_b1:
                b1_net.append(float(np.mean(n_list)))
                free_b1 = max(x[2] for x in cands) + 1
            if ti_d >= free_s1:
                s1_net.append(n_list[0])
                free_s1 = cands[0][2] + 1

        if not ew_net:
            out[pname] = {"days": 0, "trades": 0, "csi300_mult": round(csi_m, 4)}
            continue

        tg = np.array(topk_trades_gross, dtype=np.float64)
        tn = np.array(topk_trades_net, dtype=np.float64)
        ew_a = np.array(ew_net, dtype=np.float64)
        b1_a = np.array(b1_net, dtype=np.float64)
        s1_a = np.array(s1_net, dtype=np.float64)

        tr_mean, tr_wr, tr_plr = _trade_stats(tn)
        ew_m, ew_cagr, ew_mdd, ew_sh = _nav_stats(ew_a, yrs)
        b1_m, _, b1_mdd, _ = _nav_stats(b1_a, yrs)
        s1_m, _, s1_mdd, s1_sh = _nav_stats(s1_a, yrs)
        _, s1_wr, s1_plr = _trade_stats(s1_a)

        ex3_ew = float(np.prod(1.0 + np.clip(np.sort(ew_a)[:-3], -0.99, 10.0))) if len(ew_a) > 3 else 1.0
        ex3_s1 = float(np.prod(1.0 + np.clip(np.sort(s1_a)[:-3], -0.99, 10.0))) if len(s1_a) > 3 else 1.0

        out[pname] = {
            "days": int(len(ew_a)),
            "trades": int(len(tn)),
            "gross_mean_pct": round(float(tg.mean()) * 100, 3),
            "net_mean_pct": round(tr_mean * 100, 3),
            "trade_wr_pct": round(tr_wr * 100, 2),
            "trade_plr": round(tr_plr, 3),
            "ew_day_mean_pct": round(float(ew_a.mean()) * 100, 3),
            "ew_day_wr_pct": round(float((ew_a > 0).mean()) * 100, 2),
            "ew_mult": round(ew_m, 4),
            "ew_mdd_pct": round(ew_mdd * 100, 2),
            "ew_ex3_mult": round(ex3_ew, 4),
            "ew_excess_pp": round((ew_m - csi_m) * 100, 2),
            "b1_days": int(len(b1_a)),
            "b1_mult": round(b1_m, 4),
            "b1_mdd_pct": round(b1_mdd * 100, 2),
            "s1_n": int(len(s1_a)),
            "s1_wr_pct": round(s1_wr * 100, 2),
            "s1_plr": round(s1_plr, 3),
            "s1_mult": round(s1_m, 4),
            "s1_mdd_pct": round(s1_mdd * 100, 2),
            "s1_ex3_mult": round(ex3_s1, 4),
            "s1_excess_pp": round((s1_m - csi_m) * 100, 2),
            "csi300_mult": round(csi_m, 4),
        }
    return out

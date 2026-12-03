#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_exits.py — Strictly causal T+1 A-share exit trees & D15 multi-period metrics.
Supports 09:25 Open entries as well as intraday BreakK / Daban entries (with all 炸板 included in denominator).
Strict limit-down deferral and +0.30% TP penetration buffer.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

EXIT_NAMES = [
    "E1_T2_Open",
    "E2_T2_Close",
    "E3_B1_zt_ride",
    "E4_3to4_Grace",
    "E5_4Branch_DynTP",
    "E6_TP7_ZTR",
    "E7_T3_Close",
]

PERIODS_10Y: dict[str, tuple[str, str, bool]] = {
    "FULL_10Y": ("2016-01-01", "2026-12-01", False),
    "PRE_16_20": ("2016-01-01", "2020-12-31", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_ALL": ("2024-01-01", "2026-12-01", False),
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


def build_sell_helpers(d: dict[str, Any]) -> dict[str, Any]:
    ht = d["has_trade"]
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    oraw, dt_px, zt_px, qfq = d["open_raw"], d["dt_px"], d["zt_px"], d["qfq"]
    is_locked_dt = d["is_locked_dt"]
    is_zt = d["is_zt"]
    sellable_open = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (oraw > dt_px + 0.005)
    sellable_close = ht & (~is_locked_dt) & np.isfinite(ac) & (ac > 0)
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    return {
        "T": d["T"],
        "ao": ao, "ah": ah, "ac": ac, "ht": ht,
        "is_zt": is_zt, "is_dt": d["is_dt"], "ret1": d["ret1"], "clv": d["clv"],
        "is_20_mat": d["is_20_mat"],
        "mkt_dt_tot": d["mkt_dt_tot"], "mkt_ew_ret": d["mkt_ew_ret"],
        "sellable_open": sellable_open,
        "sellable_close": sellable_close,
        "zt_px_adj": zt_px_adj,
    }


def _defer_open(sh: dict[str, Any], start_tr: int, j: int, T: int) -> tuple[int, float]:
    so, sc = sh["sellable_open"], sh["sellable_close"]
    for tr in range(start_tr, min(start_tr + 20, T)):
        if so[tr, j]:
            return tr, float(sh["ao"][tr, j])
        if tr > start_tr and sc[tr, j]:
            return tr, float(sh["ac"][tr, j])
    for tr in range(start_tr, T):
        if sh["ht"][tr, j] and np.isfinite(sh["ac"][tr, j]):
            return tr, float(sh["ac"][tr, j])
    tr_f = min(start_tr, T - 1)
    return tr_f, float(sh["ac"][tr_f, j])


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


def _ride_zt_close(sh: dict[str, Any], start_tr: int, j: int, T: int, max_tr: int = 12) -> tuple[int, float]:
    ht, is_zt, sc = sh["ht"], sh["is_zt"], sh["sellable_close"]
    for tr in range(start_tr, min(start_tr + max_tr, T)):
        if not ht[tr, j]:
            continue
        if (not is_zt[tr, j]) and sc[tr, j]:
            return tr, float(sh["ac"][tr, j])
    return _defer_close(sh, min(start_tr + max_tr, T - 1), j, T)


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


def simulate_single_exit(sh: dict[str, Any], ti: int, j: int, p_in: float, mode: str) -> tuple[int, float] | None:
    """Return (ex_ti, gross_ret) for a trade bought on t1=ti+1 at adj price p_in."""
    T = sh["T"]
    t1 = ti + 1
    t2 = ti + 2
    if t2 >= T or not (np.isfinite(p_in) and p_in > 0):
        return None
    ao, ac, ht, is_zt, is_dt = sh["ao"], sh["ac"], sh["ht"], sh["is_zt"], sh["is_dt"]
    ex_ti, ex_px = -1, np.nan

    if mode == "E1_T2_Open":
        ex_ti, ex_px = _defer_open(sh, t2, j, T)
    elif mode == "E2_T2_Close":
        ex_ti, ex_px = _defer_close(sh, t2, j, T)
    elif mode == "E3_B1_zt_ride":
        if ht[t1, j] and is_zt[t1, j]:
            ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
        elif ht[t2, j] and is_zt[t2, j]:
            ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
        else:
            ex_ti, ex_px = _defer_close(sh, t2, j, T)
    elif mode == "E4_3to4_Grace":
        d1_zt = bool(ht[t1, j] and is_zt[t1, j])
        d1_close = float(ac[t1, j]) if (ht[t1, j] and np.isfinite(ac[t1, j])) else p_in
        d1_weak = bool(d1_close < p_in * 0.995)
        d2_gap = float(ao[t2, j] / d1_close - 1.0) if (ht[t2, j] and d1_close > 0) else -1.0
        if (not d1_zt) and (d1_weak or d2_gap < 0.005):
            ex_ti, ex_px = _defer_open(sh, t2, j, T)
        elif not d1_zt:
            if ht[t2, j] and is_zt[t2, j]:
                ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
            else:
                ex_ti, ex_px = _defer_close(sh, t2, j, T)
        else:
            grace_used = False
            tgt = min(ti + 10, T - 1)
            for tr in range(t2, min(ti + 11, T)):
                if not ht[tr, j]:
                    continue
                if is_zt[tr, j]:
                    continue
                true_yang = (ac[tr, j] > ao[tr, j]) and (sh["ret1"][tr, j] >= 0.0)
                if (not grace_used) and true_yang:
                    grace_used = True
                    continue
                tgt = tr
                break
            ex_ti, ex_px = _defer_close(sh, tgt, j, T)
    elif mode == "E5_4Branch_DynTP":
        is20 = bool(sh["is_20_mat"][t1, j])
        d1_close = float(ac[t1, j]) if (ht[t1, j] and np.isfinite(ac[t1, j])) else p_in
        d1_ret = d1_close / p_in - 1.0
        d1_clv = float(sh["clv"][t1, j])
        gap_t1 = float(ao[t1, j] / ac[ti, j] - 1.0) if (ac[ti, j] > 0) else 0.0
        risk_hit = bool(sh["mkt_dt_tot"][t1] >= 20 or sh["mkt_ew_ret"][t1] <= -0.02)
        strong_thr = 0.06 if is20 else 0.05
        tp_b2 = (0.12 if is20 else 0.08)
        if risk_hit:
            tp_b2 = min(tp_b2, 0.07)

        if ht[t1, j] and is_zt[t1, j]:
            ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
        elif (d1_ret <= -0.05) or bool(ht[t1, j] and is_dt[t1, j]):
            ex_ti, ex_px = _defer_close(sh, t2, j, T)
        elif (d1_ret >= strong_thr) and (d1_clv >= 0.65):
            if ht[t2, j] and is_zt[t2, j]:
                ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
            else:
                hit, px_h = _try_tp(sh, t2, j, d1_close * (1.0 + tp_b2))
                if hit:
                    ex_ti, ex_px = t2, px_h
                elif (not risk_hit) and (ti + 3 < T):
                    t3 = ti + 3
                    if ht[t3, j] and is_zt[t3, j]:
                        ex_ti, ex_px = _ride_zt_close(sh, t3, j, T)
                    else:
                        c2 = float(ac[t2, j]) if (ht[t2, j] and np.isfinite(ac[t2, j])) else d1_close
                        hit3, px3 = _try_tp(sh, t3, j, c2 * (1.0 + tp_b2))
                        if hit3:
                            ex_ti, ex_px = t3, px3
                        else:
                            ex_ti, ex_px = _defer_close(sh, t3, j, T)
                else:
                    ex_ti, ex_px = _defer_close(sh, t2, j, T)
        else:
            tp3 = float(np.clip(1.5 * abs(gap_t1), 0.06 if is20 else 0.05, 0.15 if is20 else 0.10))
            if risk_hit:
                tp3 = min(tp3, 0.07)
            if ht[t2, j] and is_zt[t2, j]:
                ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
            else:
                hit, px_h = _try_tp(sh, t2, j, d1_close * (1.0 + tp3))
                if hit:
                    ex_ti, ex_px = t2, px_h
                else:
                    ex_ti, ex_px = _defer_close(sh, t2, j, T)
    elif mode == "E6_TP7_ZTR":
        if (ht[t1, j] and is_zt[t1, j]) or (ht[t2, j] and is_zt[t2, j]):
            ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
        else:
            hit, px_h = _try_tp(sh, t2, j, p_in * 1.07)
            if hit:
                ex_ti, ex_px = t2, px_h
            else:
                ex_ti, ex_px = _defer_close(sh, t2, j, T)
    elif mode == "E7_T3_Close":
        t3 = min(ti + 3, T - 1)
        if ht[t1, j] and is_zt[t1, j]:
            ex_ti, ex_px = _ride_zt_close(sh, t2, j, T)
        elif ht[t3, j] and is_zt[t3, j]:
            ex_ti, ex_px = _ride_zt_close(sh, t3, j, T)
        else:
            ex_ti, ex_px = _defer_close(sh, t3, j, T)
    else:
        raise ValueError(f"Unknown exit mode {mode}")

    if not (np.isfinite(ex_px) and ex_px > 0 and ex_ti >= t2):
        return None
    return int(ex_ti), float(ex_px / p_in - 1.0)


def simulate_exits_batch(sh: dict[str, Any], ti_arr: np.ndarray, j_arr: np.ndarray, pin_arr: np.ndarray) -> dict[str, np.ndarray]:
    n = len(ti_arr)
    out: dict[str, np.ndarray] = {}
    for m in EXIT_NAMES:
        out[f"{m}_ret"] = np.full(n, np.nan, dtype=np.float64)
        out[f"{m}_ex"] = np.full(n, -1, dtype=np.int32)
    for idx in range(n):
        ti, j, p_in = int(ti_arr[idx]), int(j_arr[idx]), float(pin_arr[idx])
        for m in EXIT_NAMES:
            res = simulate_single_exit(sh, ti, j, p_in, m)
            if res is not None:
                out[f"{m}_ex"][idx] = res[0]
                out[f"{m}_ret"][idx] = res[1]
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


def eval_d15_series(
    df_sub: pd.DataFrame,
    ret_col: str,
    ex_col: str,
    rank_col: str,
    dates: np.ndarray,
    csi300_c: np.ndarray,
    topk: int = 1,
    costs_bps: tuple[int, ...] = (30, 50, 80, 100, 120),
    periods: dict[str, tuple[str, str, bool]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate D15 dual metrics (Daily Equal-Weight & Sequential Single-Slot Rotation),
    with ex3, CSI300 excess, win rate, P/L ratio across all 6 windows & 5 friction levels.
    """
    if periods is None:
        periods = PERIODS_10Y
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0]

    by_day: dict[int, list[tuple[float, float, int, str]]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        ti = int(r.ti)
        rk = float(getattr(r, rank_col))
        g = float(getattr(r, ret_col))
        ex = int(getattr(r, ex_col))
        tie = float(getattr(r, "vol_rebound_ratio", getattr(r, "amt_t_yi", 0.0)) or 0.0)
        by_day[ti].append((rk + 1e-6 * min(max(tie, 0.0), 50.0), g, ex, str(r.code)))
    for ti in by_day:
        by_day[ti].sort(key=lambda x: (x[0], x[3]), reverse=True)

    out: dict[str, Any] = {}
    for pname, spec in periods.items():
        pm = in_period_mask(dates, spec)
        csi_m, yrs = csi300_period_mult(dates, csi300_c, spec)
        day_keys = [ti for ti in sorted(by_day.keys()) if pm[ti]]
        if not day_keys:
            out[pname] = {"days": 0, "n_s1": 0, "csi300_mult": round(csi_m, 4)}
            continue

        ew_g, s1_g = [], []
        free_s1 = -1
        for ti in day_keys:
            cands = by_day[ti][:topk]
            ew_g.append(float(np.mean([x[1] for x in cands])))
            buy_ti = ti + 1
            if buy_ti >= free_s1:
                s1_g.append(float(np.mean([x[1] for x in cands])))
                free_s1 = max(x[2] for x in cands) + 1

        ew_arr = np.array(ew_g, dtype=np.float64)
        s1_arr = np.array(s1_g, dtype=np.float64)

        cost_tbl = {}
        for bps in costs_bps:
            c = bps / 10000.0
            ew_n = (1.0 + ew_arr) * (1.0 - c) - 1.0
            s1_n = (1.0 + s1_arr) * (1.0 - c) - 1.0

            ew_mean, ew_wr, ew_plr = _trade_stats(ew_n)
            ew_m, _, ew_mdd, ew_sh = _nav_stats(ew_n, yrs)
            ex3_ew = float(np.prod(1.0 + np.clip(np.sort(ew_n)[:-3], -0.99, 10.0))) if len(ew_n) > 3 else 1.0

            s1_mean, s1_wr, s1_plr = _trade_stats(s1_n)
            s1_m, _, s1_mdd, s1_sh = _nav_stats(s1_n, yrs)
            ex3_s1 = float(np.prod(1.0 + np.clip(np.sort(s1_n)[:-3], -0.99, 10.0))) if len(s1_n) > 3 else 1.0

            cost_tbl[f"{bps}bps"] = {
                "ew_days": int(len(ew_n)),
                "ew_mean_pct": round(ew_mean * 100, 3),
                "ew_wr_pct": round(ew_wr * 100, 2),
                "ew_plr": round(ew_plr, 3),
                "ew_mult": round(ew_m, 4),
                "ew_mdd_pct": round(ew_mdd * 100, 2),
                "ew_ex3_mult": round(ex3_ew, 4),
                "ew_excess_pp": round((ew_m - csi_m) * 100, 2),
                "s1_n": int(len(s1_n)),
                "s1_mean_pct": round(s1_mean * 100, 3),
                "s1_wr_pct": round(s1_wr * 100, 2),
                "s1_plr": round(s1_plr, 3),
                "s1_mult": round(s1_m, 4),
                "s1_mdd_pct": round(s1_mdd * 100, 2),
                "s1_ex3_mult": round(ex3_s1, 4),
                "s1_excess_pp": round((s1_m - csi_m) * 100, 2),
            }

        out[pname] = {
            "days": int(len(ew_arr)),
            "n_s1": int(len(s1_arr)),
            "gross_ew_mean_pct": round(float(ew_arr.mean()) * 100, 3),
            "gross_s1_mean_pct": round(float(s1_arr.mean()) * 100, 3),
            "csi300_mult": round(csi_m, 4),
            "costs": cost_tbl,
        }
    return out

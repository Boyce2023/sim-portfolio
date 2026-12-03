#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Track C Exit Simulator, D15 Evaluator (EW / Top1 / Top3 Rotation, ex3, Friction Stress), and 5m Calibration."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

PERIODS = {
    "ALL_5Y": ("2021-01-04", "2026-12-01", False),
    "IS_21_23": ("2021-01-04", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-12-01", False),
    "OOS_ex924": ("2024-01-01", "2026-12-01", True),
    "RECENT_25_26": ("2025-01-01", "2026-12-01", False),
}


def in_period_mask(dates_arr: np.ndarray, p_name: str) -> np.ndarray:
    s_dt, e_dt, ex924 = PERIODS[p_name]
    m = (dates_arr >= s_dt) & (dates_arr <= e_dt)
    if ex924:
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-11-15"))
    return m


def simulate_tclose_exits(
    t_arr: np.ndarray,
    j_arr: np.ndarray,
    data: dict[str, Any],
    modes: list[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Buy at T 14:55 (approximated by adj_close[T, j]; 5m bias calibrated separately).
    Enforce strict T+1 A-share rule and limit-down/halt deferral.
    """
    if modes is None:
        modes = ["H1_CLOSE", "H1_OPEN", "H2_CLOSE", "H3_CLOSE"]
    T = data["T"]
    ac = data["adj_close"]
    ao = data["adj_open"]
    al = data["adj_low"]
    ht = data["has_trade"]
    is_locked_dt = data["is_locked_dt"]
    dt_px = data["dt_px"]
    open_raw = data["open_raw"]

    sellable_close = ht & (~is_locked_dt)
    sellable_open = ht & np.isfinite(dt_px) & (open_raw > dt_px + 0.005)
    n = len(t_arr)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for mode in modes:
        gross = np.full(n, np.nan, dtype=np.float64)
        ex_ti = np.full(n, -1, dtype=np.int32)
        tr_dd = np.full(n, np.nan, dtype=np.float64)

        for idx in range(n):
            t0 = int(t_arr[idx])
            j = int(j_arr[idx])
            p_in = float(ac[t0, j])
            if not (p_in > 0 and np.isfinite(p_in)) or t0 + 1 >= T:
                continue

            if mode == "H1_OPEN":
                tk1 = t0 + 1
                if sellable_open[tk1, j]:
                    p_out = float(ao[tk1, j])
                    gross[idx] = p_out / p_in - 1.0
                    ex_ti[idx] = tk1
                    tr_dd[idx] = min(0.0, p_out / p_in - 1.0)
                    continue
                t_tgt = tk1
            elif mode == "H1_CLOSE":
                t_tgt = t0 + 1
            elif mode == "H2_CLOSE":
                t_tgt = t0 + 2
            elif mode == "H3_CLOSE":
                t_tgt = t0 + 3
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if t_tgt >= T:
                t_tgt = T - 1

            sold = False
            for roll in range(15):
                tk = t_tgt + roll
                if tk >= T:
                    break
                if sellable_close[tk, j]:
                    p_out = float(ac[tk, j])
                    low_min = float(np.nanmin(al[t0 + 1 : tk + 1, j]))
                    gross[idx] = p_out / p_in - 1.0
                    ex_ti[idx] = tk
                    tr_dd[idx] = low_min / p_in - 1.0
                    sold = True
                    break
            if not sold:
                for tk in range(t_tgt, T):
                    if ht[tk, j]:
                        p_out = float(ac[tk, j])
                        gross[idx] = p_out / p_in - 1.0
                        ex_ti[idx] = tk
                        tr_dd[idx] = float(np.nanmin(al[t0 + 1 : tk + 1, j])) / p_in - 1.0
                        break
        out[mode] = (gross, ex_ti, tr_dd)
    return out


def _nav_stats(rets: np.ndarray, years: float) -> tuple[float, float, float, float, float]:
    if len(rets) == 0:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    rets = np.clip(rets, -0.99, 10.0)
    eq = np.cumprod(1.0 + rets)
    mult = float(eq[-1])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    mdd = float(-np.min(dd))
    cagr = float(mult ** (1.0 / max(years, 0.1)) - 1.0) if mult > 0 else -1.0
    tpy = len(rets) / max(years, 0.1)
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(tpy)) if sd > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
    return mult, cagr, mdd, sharpe, calmar


def _csi300_mult(dates: np.ndarray, csi300_c: np.ndarray, p_name: str) -> tuple[float, float]:
    m = in_period_mask(dates, p_name)
    idx = np.where(m)[0]
    if len(idx) < 2:
        return 1.0, 1.0
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    sel = d_ret[m]
    return float(np.prod(1.0 + sel)), len(sel) / 242.0


def _run_kslot_rotation(
    b_ti: np.ndarray,
    e_ti: np.ndarray,
    n_r: np.ndarray,
    r_sc: np.ndarray,
    max_slots: int = 1,
    same_day_reinvest: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Causal multi-slot sequential rotation simulator.
    At buy_day ti (14:55), any slot with exit_ti <= ti (if same_day_reinvest else < ti) settles first,
    then available capital is split equally across free slots up to min(n_free, n_cands).
    Returns (portfolio_event_day_rets, individual_executed_trade_rets).
    """
    if len(b_ti) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    order = np.lexsort((-r_sc, b_ti))
    by_day: dict[int, list[int]] = {}
    for k in order:
        by_day.setdefault(int(b_ti[k]), []).append(int(k))

    # Track cash and active slots: list of (exit_ti, allocated_nav, net_ret)
    cash = 1.0
    active: list[tuple[int, float, float]] = []
    day_rets: list[float] = []
    trade_rets: list[float] = []

    all_days = sorted(set(by_day.keys()) | set(np.unique(e_ti).tolist()))
    last_nav = 1.0

    for d in all_days:
        # 1. Settle exited slots BEFORE 14:55 buy if same_day_reinvest (or strictly < d if not)
        still_active = []
        settled_any = False
        for ex_d, alloc, nr in active:
            cond = (ex_d <= d) if same_day_reinvest else (ex_d < d)
            if cond:
                cash += alloc * (1.0 + nr)
                settled_any = True
            else:
                still_active.append((ex_d, alloc, nr))
        active = still_active
        if settled_any:
            cur_nav = cash + sum(a for _, a, _ in active)
            day_rets.append(cur_nav / max(last_nav, 1e-12) - 1.0)
            last_nav = cur_nav

        # 2. Buy on day d if candidates exist and free slots > 0
        cands = by_day.get(d)
        if cands and len(active) < max_slots:
            n_free = max_slots - len(active)
            take = cands[:n_free]
            if take and cash > 1e-12:
                per_slot_cash = cash / float(n_free)
                for k in take:
                    nr = float(n_r[k])
                    ex_d = int(e_ti[k])
                    cash -= per_slot_cash
                    active.append((ex_d, per_slot_cash, nr))
                    trade_rets.append(nr)

    # Settle remaining slots at end
    if active:
        for _, alloc, nr in active:
            cash += alloc * (1.0 + nr)
        day_rets.append(cash / max(last_nav, 1e-12) - 1.0)

    return np.array(day_rets, dtype=np.float64), np.array(trade_rets, dtype=np.float64)


def evaluate_subset(
    buy_dates: np.ndarray,
    buy_ti: np.ndarray,
    exit_ti: np.ndarray,
    gross_ret: np.ndarray,
    rank_score: np.ndarray,
    dates_all: np.ndarray,
    csi300_c: np.ndarray,
    cost_rt: float = 0.0030,
    period_names: list[str] | None = None,
) -> dict[str, Any]:
    if period_names is None:
        period_names = ["ALL_5Y", "IS_21_23", "OOS_FULL", "OOS_ex924", "RECENT_25_26"]

    valid = np.isfinite(gross_ret) & (exit_ti >= 0)
    b_dt = buy_dates[valid]
    b_ti = buy_ti[valid]
    e_ti = exit_ti[valid]
    g_r = gross_ret[valid]
    n_r = (1.0 + g_r) * (1.0 - cost_rt) - 1.0
    r_sc = rank_score[valid]

    res: dict[str, Any] = {}
    for p_name in period_names:
        pm = in_period_mask(b_dt, p_name)
        csi_mult, yrs = _csi300_mult(dates_all, csi300_c, p_name)
        if not pm.any():
            res[p_name] = {"n": 0, "ew_days": 0, "csi300_mult": round(csi_mult, 4)}
            continue

        gr_p, nr_p, dt_p, bti_p, eti_p, rsc_p = g_r[pm], n_r[pm], b_dt[pm], b_ti[pm], e_ti[pm], r_sc[pm]
        wins = nr_p > 0
        wr = float(wins.mean())
        aw = float(nr_p[wins].mean()) if wins.any() else 0.0
        al = float(-nr_p[~wins].mean()) if (~wins).any() else 0.0
        plr = float(aw / al) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
        sd = float(np.std(nr_p, ddof=1)) if len(nr_p) > 1 else 0.0
        t_stat = float(np.mean(nr_p) / (sd / math.sqrt(len(nr_p)))) if sd > 1e-12 else 0.0

        # Date EW
        df_ew = pd.DataFrame({"dt": dt_p, "nr": nr_p}).groupby("dt", sort=True)["nr"].mean()
        ew_rets = df_ew.to_numpy(dtype=np.float64)
        ew_mult, ew_cagr, ew_mdd, ew_sh, ew_cal = _nav_stats(ew_rets, yrs)
        ew_ex3 = float(np.prod(1.0 + np.clip(np.sort(ew_rets)[:-3], -0.99, 10.0))) if len(ew_rets) > 3 else 1.0

        # Top 1 Rotation (same_day_reinvest=True at 14:55, plus conservative False check)
        s1_d, s1_t = _run_kslot_rotation(bti_p, eti_p, nr_p, rsc_p, max_slots=1, same_day_reinvest=True)
        s1_mult, s1_cagr, s1_mdd, s1_sh, s1_cal = _nav_stats(s1_d, yrs)
        s1_w = s1_t > 0
        s1_wr = float(s1_w.mean()) if len(s1_t) else 0.0
        s1_aw = float(s1_t[s1_w].mean()) if s1_w.any() else 0.0
        s1_al = float(-s1_t[~s1_w].mean()) if (~s1_w).any() else 0.0
        s1_plr = float(s1_aw / s1_al) if s1_al > 1e-9 else (99.0 if s1_aw > 0 else 0.0)
        s1_ex3 = float(np.prod(1.0 + np.clip(np.sort(s1_t)[:-3], -0.99, 10.0))) if len(s1_t) > 3 else 1.0

        # Top 1 Conservative (next day reinvest only)
        s1c_d, s1c_t = _run_kslot_rotation(bti_p, eti_p, nr_p, rsc_p, max_slots=1, same_day_reinvest=False)
        s1c_mult, _, s1c_mdd, _, _ = _nav_stats(s1c_d, yrs)

        # Top 3 Basket Rotation
        s3_d, s3_t = _run_kslot_rotation(bti_p, eti_p, nr_p, rsc_p, max_slots=3, same_day_reinvest=True)
        s3_mult, s3_cagr, s3_mdd, s3_sh, s3_cal = _nav_stats(s3_d, yrs)
        s3_w = s3_t > 0
        s3_wr = float(s3_w.mean()) if len(s3_t) else 0.0
        s3_aw = float(s3_t[s3_w].mean()) if s3_w.any() else 0.0
        s3_al = float(-s3_t[~s3_w].mean()) if (~s3_w).any() else 0.0
        s3_plr = float(s3_aw / s3_al) if s3_al > 1e-9 else (99.0 if s3_aw > 0 else 0.0)
        # For top3 ex3, drop top 3 highest daily settlements or top 3 trades scaled by 1/3
        s3_ex3 = float(np.prod(1.0 + np.clip(np.sort(s3_d)[:-3], -0.99, 10.0))) if len(s3_d) > 3 else 1.0

        res[p_name] = {
            "n": int(len(nr_p)),
            "ew_days": int(len(ew_rets)),
            "win_rate": round(wr, 4),
            "plr": round(plr, 3),
            "gross_mean_pct": round(float(gr_p.mean()) * 100, 3),
            "net_mean_pct": round(float(nr_p.mean()) * 100, 3),
            "net_med_pct": round(float(np.median(nr_p)) * 100, 3),
            "t_stat": round(t_stat, 2),
            "ew_mult": round(ew_mult, 4),
            "ew_mdd_pct": round(ew_mdd * 100, 2),
            "ew_ex3_mult": round(ew_ex3, 4),
            "ew_excess_pp": round((ew_mult - csi_mult) * 100.0, 2),
            "s1_n": int(len(s1_t)),
            "s1_wr": round(s1_wr, 4),
            "s1_plr": round(s1_plr, 3),
            "s1_mean_pct": round(float(s1_t.mean()) * 100, 3) if len(s1_t) else 0.0,
            "s1_mult": round(s1_mult, 4),
            "s1_mdd_pct": round(s1_mdd * 100, 2),
            "s1_ex3_mult": round(s1_ex3, 4),
            "s1_excess_pp": round((s1_mult - csi_mult) * 100.0, 2),
            "s1_cons_mult": round(s1c_mult, 4),
            "top3_n": int(len(s3_t)),
            "top3_wr": round(s3_wr, 4),
            "top3_plr": round(s3_plr, 3),
            "top3_mult": round(s3_mult, 4),
            "top3_mdd_pct": round(s3_mdd * 100, 2),
            "top3_ex3_mult": round(s3_ex3, 4),
            "top3_excess_pp": round((s3_mult - csi_mult) * 100.0, 2),
            "csi300_mult": round(csi_mult, 4),
        }
    return res

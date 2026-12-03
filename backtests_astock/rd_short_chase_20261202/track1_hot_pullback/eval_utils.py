#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
eval_utils.py
Exact A-share T+1 exit simulator (with limit-down & halt deferral) and D15 evaluation engine.
Computes Date Equal-Weight & 1-Slot Sequential Rotation vs CSI 300 benchmark across IS / OOS / OOS_ex924 / 2025-2026.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


PERIODS = {
    "ALL_5Y": ("2021-01-01", "2026-11-30", False),
    "IS_21_23": ("2021-01-01", "2023-12-31", False),
    "OOS_FULL": ("2024-01-01", "2026-11-30", False),
    "OOS_ex924": ("2024-01-01", "2026-11-30", True),
    "RECENT_25_26": ("2025-01-01", "2026-11-30", False),
    "Y2026": ("2026-01-01", "2026-11-30", False),
}


def _in_period(dates_arr: np.ndarray, p_name: str) -> np.ndarray:
    s_dt, e_dt, ex924 = PERIODS[p_name]
    m = (dates_arr >= s_dt) & (dates_arr <= e_dt)
    if ex924:
        m &= ~((dates_arr >= "2024-09-24") & (dates_arr <= "2024-11-15"))
    return m


def simulate_exits_for_candidates(
    t1_arr: np.ndarray,
    j_arr: np.ndarray,
    buy_px_adj: np.ndarray,
    data: dict[str, Any],
    exit_modes: list[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Simulate raw (pre-friction) returns, exit_ti, and max_intratrade_dd for each exit mode.
    Enforces strict A-share T+1 (t_exit >= t1 + 1) and limit-down / halt deferral!
    Note: buy_px_adj MUST be in adj scale (i.e. raw_buy_px / qfq[t1, j]).
    Returns dict[mode] -> (gross_ret_arr, exit_ti_arr, mdd_trade_arr).
    """
    T = data["T"]
    ao = data["adj_open"]
    al = data["adj_low"]
    ac = data["adj_close"]
    ht = data["has_trade"]
    is_zt = data["is_zt"]
    is_dt = data["is_dt"]
    is_locked_dt = data["is_locked_dt"]
    open_raw = data["open_raw"]
    dt_px = data["dt_px"]
    ma5 = data["ma5"]
    ret1 = data["ret1"]

    sellable_close = ht & (~is_locked_dt)
    # Conservative open sellability: has_trade and not locked limit-down at open
    sellable_open = ht & np.isfinite(dt_px) & (open_raw > dt_px + 0.005)

    n = len(t1_arr)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for mode in exit_modes:
        gross = np.full(n, np.nan, dtype=np.float64)
        ex_ti = np.full(n, -1, dtype=np.int32)
        tr_dd = np.full(n, np.nan, dtype=np.float64)

        for idx in range(n):
            t1 = int(t1_arr[idx])
            j = int(j_arr[idx])
            p_in = float(buy_px_adj[idx])
            if not (p_in > 0 and np.isfinite(p_in)) or t1 + 1 >= T:
                continue

            use_open = False
            t_tgt = -1

            if mode == "H1_CLOSE":
                t_tgt = t1 + 1
            elif mode == "H2_CLOSE":
                t_tgt = t1 + 2
            elif mode == "H3_CLOSE":
                t_tgt = t1 + 3
            elif mode == "H5_CLOSE":
                t_tgt = t1 + 5
            elif mode == "DYN_ZT_RIDE":
                # Ride consecutive ZT; exit at 1st non-ZT close (max 8d)
                t_tgt = min(t1 + 8, T - 1)
                for k in range(1, 9):
                    tk = t1 + k
                    if tk >= T:
                        t_tgt = T - 1
                        break
                    if ht[tk, j] and (not is_zt[tk, j]):
                        t_tgt = tk
                        break
            elif mode == "DYN_RELAY_TREE":
                # 10cm relay-inspired dynamic exit tree:
                # 1) If D0 (t1) did not seal ZT AND (D0 closed < open OR D1 open gap < +0.5%): early cut at D1 open
                # 2) If D0 sealed (or D0 strong & D1 open >= +0.5%): ride ZT; first non-ZT day if true-yang & ret>=0 gets 1 grace day;
                #    otherwise exit at close when non-ZT & (close < MA5 or close <= peak*0.94 or >=2nd non-ZT), max 8d.
                d0_zt = bool(is_zt[t1, j])
                d0_yang = bool(ac[t1, j] >= ao[t1, j])
                tk1 = t1 + 1
                if tk1 >= T:
                    continue
                d1_gap = (float(ao[tk1, j]) / float(ac[t1, j]) - 1.0) if (ht[tk1, j] and ac[t1, j] > 0) else -1.0
                if (not d0_zt) and ((not d0_yang) or (d1_gap < 0.005)):
                    if sellable_open[tk1, j]:
                        t_tgt = tk1
                        use_open = True
                    else:
                        t_tgt = tk1
                else:
                    peak = float(ac[t1, j])
                    grace_used = False
                    t_tgt = min(t1 + 8, T - 1)
                    for k in range(1, 9):
                        tk = t1 + k
                        if tk >= T:
                            t_tgt = T - 1
                            break
                        if not ht[tk, j]:
                            continue
                        ck = float(ac[tk, j])
                        peak = max(peak, ck)
                        if is_zt[tk, j]:
                            continue
                        is_true_yang = (ck > float(ao[tk, j])) and (float(ret1[tk, j]) >= 0.0)
                        if (not grace_used) and is_true_yang and (ck >= float(ma5[tk, j]) * 0.99):
                            grace_used = True
                            continue
                        t_tgt = tk
                        break
            elif mode == "DYN_MA5_TRAIL":
                # Early weak cut at D1 open if D0 not ZT and (D0 yin or D1 gap < +0.5%); else ride while ZT or (close >= MA5 & close >= peak*0.94)
                d0_zt = bool(is_zt[t1, j])
                d0_yang = bool(ac[t1, j] >= ao[t1, j])
                tk1 = t1 + 1
                if tk1 >= T:
                    continue
                d1_gap = (float(ao[tk1, j]) / float(ac[t1, j]) - 1.0) if (ht[tk1, j] and ac[t1, j] > 0) else -1.0
                if (not d0_zt) and ((not d0_yang) or (d1_gap < 0.005)):
                    if sellable_open[tk1, j]:
                        t_tgt = tk1
                        use_open = True
                    else:
                        t_tgt = tk1
                else:
                    peak = float(ac[t1, j])
                    t_tgt = min(t1 + 8, T - 1)
                    for k in range(1, 9):
                        tk = t1 + k
                        if tk >= T:
                            t_tgt = T - 1
                            break
                        if not ht[tk, j]:
                            continue
                        ck = float(ac[tk, j])
                        peak = max(peak, ck)
                        if is_zt[tk, j]:
                            continue
                        if (ck < float(ma5[tk, j])) or (ck <= peak * 0.94):
                            t_tgt = tk
                            break
            elif mode == "DYN_STOP6_TRAIL":
                # Hard close stop -6% or trail -6% from peak close, max 5d, ZT rides
                peak = float(ac[t1, j])
                t_tgt = min(t1 + 5, T - 1)
                for k in range(1, 6):
                    tk = t1 + k
                    if tk >= T:
                        t_tgt = T - 1
                        break
                    if not ht[tk, j]:
                        continue
                    ck = float(ac[tk, j])
                    peak = max(peak, ck)
                    if is_zt[tk, j]:
                        continue
                    if (ck / p_in - 1.0 <= -0.06) or (ck <= peak * 0.94):
                        t_tgt = tk
                        break
            else:
                raise ValueError(f"Unknown exit mode: {mode}")

            # Cap target to T-1 if near sample end, and defer if limit-down locked or halted!
            if t_tgt >= T:
                t_tgt = T - 1

            if use_open and sellable_open[t_tgt, j]:
                p_out = float(ao[t_tgt, j])
                low_min = float(np.nanmin(al[t1 : t_tgt + 1, j]))
                gross[idx] = p_out / p_in - 1.0
                ex_ti[idx] = t_tgt
                tr_dd[idx] = low_min / p_in - 1.0
            else:
                sold = False
                for roll in range(15):
                    tk = t_tgt + roll
                    if tk >= T:
                        break
                    if sellable_close[tk, j]:
                        p_out = float(ac[tk, j])
                        low_min = float(np.nanmin(al[t1 : tk + 1, j]))
                        gross[idx] = p_out / p_in - 1.0
                        ex_ti[idx] = tk
                        tr_dd[idx] = low_min / p_in - 1.0
                        sold = True
                        break
                if not sold:
                    # Try any final trading day up to T-1
                    for tk in range(t_tgt, T):
                        if ht[tk, j]:
                            p_out = float(ac[tk, j])
                            gross[idx] = p_out / p_in - 1.0
                            ex_ti[idx] = tk
                            tr_dd[idx] = float(np.nanmin(al[t1 : tk + 1, j])) / p_in - 1.0
                            break

        out[mode] = (gross, ex_ti, tr_dd)
    return out


def _nav_stats(rets: np.ndarray, years: float) -> tuple[float, float, float, float, float]:
    """Given sequence of trade/day returns, return (mult, cagr, mdd, sharpe, calmar)."""
    if len(rets) == 0:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    rets = np.clip(rets, -0.99, 10.0)
    eq = np.cumprod(1.0 + rets)
    mult = float(eq[-1])
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    mdd = float(-np.min(dd))
    cagr = float(mult ** (1.0 / max(years, 0.1)) - 1.0) if mult > 0 else -1.0
    # Annualized Sharpe using active event frequency scaled by trades/year
    tpy = len(rets) / max(years, 0.1)
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(tpy)) if sd > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-6 else (99.0 if cagr > 0 else 0.0)
    return mult, cagr, mdd, sharpe, calmar


def _csi300_mult_for_period(dates: np.ndarray, csi300_c: np.ndarray, p_name: str) -> tuple[float, float]:
    """Compute CSI 300 benchmark buy-and-hold multiplier & calendar years for the period."""
    m = _in_period(dates, p_name)
    idx_s = np.where(m)[0]
    if len(idx_s) < 2:
        return 1.0, 1.0
    i0, i1 = int(idx_s[0]), int(idx_s[-1])
    # If ex924, compound daily CSI 300 returns only on active calendar days
    d_ret = np.zeros(len(dates), dtype=np.float64)
    d_ret[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    sel_rets = d_ret[m]
    mult = float(np.prod(1.0 + sel_rets))
    years = len(sel_rets) / 242.0
    return mult, years


def compute_metrics_block(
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
    """Compute full D15 metrics (trade-level, Date EW, and 1-Slot sequential rotation)."""
    if period_names is None:
        period_names = ["ALL_5Y", "IS_21_23", "OOS_FULL", "OOS_ex924", "RECENT_25_26", "Y2026"]

    valid = np.isfinite(gross_ret) & (exit_ti >= 0)
    b_dt = buy_dates[valid]
    b_ti = buy_ti[valid]
    e_ti = exit_ti[valid]
    g_r = gross_ret[valid]
    n_r = (1.0 + g_r) * (1.0 - cost_rt) - 1.0
    r_sc = rank_score[valid]

    res: dict[str, Any] = {}
    for p_name in period_names:
        pm = _in_period(b_dt, p_name)
        csi_mult, yrs = _csi300_mult_for_period(dates_all, csi300_c, p_name)
        if not pm.any():
            res[p_name] = {
                "n": 0, "ew_days": 0, "s1_n": 0,
                "csi300_mult": round(csi_mult, 4),
            }
            continue

        gr_p = g_r[pm]
        nr_p = n_r[pm]
        dt_p = b_dt[pm]
        bti_p = b_ti[pm]
        eti_p = e_ti[pm]
        rsc_p = r_sc[pm]

        wins = nr_p > 0
        win_rate = float(wins.mean())
        avg_w = float(nr_p[wins].mean()) if wins.any() else 0.0
        avg_l = float(-nr_p[~wins].mean()) if (~wins).any() else 0.0
        plr = float(avg_w / avg_l) if avg_l > 1e-9 else (99.0 if avg_w > 0 else 0.0)
        sd_tr = float(np.std(nr_p, ddof=1)) if len(nr_p) > 1 else 0.0
        t_stat = float(np.mean(nr_p) / (sd_tr / math.sqrt(len(nr_p)))) if sd_tr > 1e-12 else 0.0

        # Date Equal-Weight (mean net return per buy_date, compounded sequentially)
        df_ew = pd.DataFrame({"dt": dt_p, "nr": nr_p}).groupby("dt", sort=True)["nr"].mean()
        ew_rets = df_ew.to_numpy(dtype=np.float64)
        ew_mult, ew_cagr, ew_mdd, ew_sharpe, ew_calmar = _nav_stats(ew_rets, yrs)

        # 1-Slot Sequential Rotation: sort by (b_ti ASC, -rank_score ASC)
        order = np.lexsort((-rsc_p, bti_p))
        s1_rets = []
        last_free_ti = -1
        cur_day = -1
        for k in order:
            ti_k = int(bti_p[k])
            if ti_k < last_free_ti:
                continue
            if ti_k == cur_day:
                continue
            # Pick highest rank_score for this ti_k! (order already has highest rsc_p first for ti_k)
            s1_rets.append(float(nr_p[k]))
            cur_day = ti_k
            last_free_ti = int(eti_p[k]) + 1

        s1_arr = np.array(s1_rets, dtype=np.float64)
        s1_wins = s1_arr > 0
        s1_wr = float(s1_wins.mean()) if len(s1_arr) else 0.0
        s1_aw = float(s1_arr[s1_wins].mean()) if s1_wins.any() else 0.0
        s1_al = float(-s1_arr[~s1_wins].mean()) if (~s1_wins).any() else 0.0
        s1_plr = float(s1_aw / s1_al) if s1_al > 1e-9 else (99.0 if s1_aw > 0 else 0.0)
        s1_mult, s1_cagr, s1_mdd, s1_sharpe, s1_calmar = _nav_stats(s1_arr, yrs)

        # Remove top 3 and top 5 trades (outlier check!)
        if len(s1_arr) > 3:
            s1_sorted = np.sort(s1_arr)
            s1_ex3 = float(np.prod(1.0 + np.clip(s1_sorted[:-3], -0.99, 10.0)))
        else:
            s1_ex3 = 1.0
        if len(s1_arr) > 5:
            s1_sorted = np.sort(s1_arr)
            s1_ex5 = float(np.prod(1.0 + np.clip(s1_sorted[:-5], -0.99, 10.0)))
        else:
            s1_ex5 = 1.0

        res[p_name] = {
            "n": int(len(nr_p)),
            "win_rate": round(win_rate, 4),
            "plr": round(plr, 3),
            "gross_mean": round(float(gr_p.mean()), 5),
            "net_mean": round(float(nr_p.mean()), 5),
            "net_median": round(float(np.median(nr_p)), 5),
            "t_stat": round(t_stat, 2),
            "ew_days": int(len(ew_rets)),
            "ew_mult": round(ew_mult, 4),
            "ew_cagr": round(ew_cagr, 4),
            "ew_mdd": round(ew_mdd, 4),
            "ew_sharpe": round(ew_sharpe, 2),
            "ew_excess_pp": round((ew_mult - csi_mult) * 100.0, 2),
            "s1_n": int(len(s1_arr)),
            "s1_win_rate": round(s1_wr, 4),
            "s1_plr": round(s1_plr, 3),
            "s1_mean": round(float(s1_arr.mean()), 5) if len(s1_arr) else 0.0,
            "s1_mult": round(s1_mult, 4),
            "s1_cagr": round(s1_cagr, 4),
            "s1_mdd": round(s1_mdd, 4),
            "s1_sharpe": round(s1_sharpe, 2),
            "s1_calmar": round(s1_calmar, 2),
            "s1_mult_ex3": round(s1_ex3, 4),
            "s1_mult_ex5": round(s1_ex5, 4),
            "csi300_mult": round(csi_mult, 4),
            "s1_excess_pp": round((s1_mult - csi_mult) * 100.0, 2),
        }
    return res

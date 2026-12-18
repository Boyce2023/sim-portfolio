#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""D15-compliant backtest summary helpers (day-equal-weight, single-slot rotation, HS300 excess, multi-period)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def _mdd(nav_arr: np.ndarray) -> float:
    if len(nav_arr) == 0:
        return 0.0
    peak = np.maximum.accumulate(nav_arr)
    dd = nav_arr / np.maximum(peak, 1e-12) - 1.0
    return float(dd.min() * 100.0)


def summarize_trades(
    df: pd.DataFrame,
    ret_col: str,
    buy_dt_col: str,
    exit_dt_col: str,
    hs300_map: dict[str, float],
    fee_bps: float = 120.0,
    score_col: str | None = None,
) -> dict:
    sub = df[df[ret_col].notna()].copy()
    n = len(sub)
    if n == 0:
        return {"n": 0}
    fee = fee_bps / 10000.0
    sub["net"] = (1.0 + sub[ret_col].astype(float)) * (1.0 - fee) - 1.0
    r = sub["net"].to_numpy(float)
    wins = r[r > 0]
    losses = r[r <= 0]
    wr = float((r > 0).mean() * 100.0)
    avg = float(r.mean() * 100.0)
    med = float(np.median(r) * 100.0)
    p10 = float(np.percentile(r, 10) * 100.0)
    plr = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else (99.0 if len(losses) == 0 else 0.0)
    zt_rate = float(sub["d3_is_zt"].mean() * 100.0) if "d3_is_zt" in sub.columns else np.nan

    # 1. Day-equal-weight (anti-concentration on rescue days)
    by_day = sub.groupby(buy_dt_col)["net"].mean().sort_index()
    dew_avg = float(by_day.mean() * 100.0)
    dew_wr = float((by_day > 0).mean() * 100.0)
    dew_nav_arr = np.cumprod(1.0 + by_day.to_numpy(float))
    dew_nav = float(dew_nav_arr[-1])
    dew_mdd = _mdd(np.concatenate([[1.0], dew_nav_arr]))

    # 2. Single-slot non-overlapping rotation (pick top score or first code per day)
    sort_cols = [buy_dt_col]
    asc = [True]
    if score_col and score_col in sub.columns:
        sort_cols.append(score_col); asc.append(False)
    sort_cols.append("c6"); asc.append(True)
    ss = sub.sort_values(sort_cols, ascending=asc)
    picked = []
    free_dt = ""
    for row in ss.itertuples(index=False):
        bdt = str(getattr(row, buy_dt_col))
        if free_dt and bdt < free_dt:
            continue
        picked.append((bdt, str(getattr(row, exit_dt_col)), float(row.net)))
        free_dt = str(getattr(row, exit_dt_col)) or bdt
    s_rets = np.array([x[2] for x in picked], dtype=float)
    s_nav_arr = np.cumprod(1.0 + s_rets) if len(s_rets) else np.array([1.0])
    s_nav = float(s_nav_arr[-1])
    s_mdd = _mdd(np.concatenate([[1.0], s_nav_arr]))
    s_wr = float((s_rets > 0).mean() * 100.0) if len(s_rets) else 0.0

    # 3. HS300 benchmark over active window
    dts_all = sorted(hs300_map.keys())
    d_lo, d_hi = str(by_day.index[0]), str(by_day.index[-1])
    c_lo = [d for d in dts_all if d <= d_lo]
    c_hi = [d for d in dts_all if d <= d_hi]
    hs_ret = (hs300_map[c_hi[-1]] / hs300_map[c_lo[-1]] - 1.0) * 100.0 if (c_lo and c_hi) else np.nan
    s_tot_pct = (s_nav - 1.0) * 100.0
    ex300 = s_tot_pct - hs_ret if np.isfinite(hs_ret) else np.nan

    return {
        "n": n, "days": len(by_day), "zt%": round(zt_rate, 1),
        "wr%": round(wr, 1), "avg%": round(avg, 2), "med%": round(med, 2),
        "p10%": round(p10, 2), "plr": round(plr, 2),
        "dew_avg%": round(dew_avg, 2), "dew_wr%": round(dew_wr, 1),
        "dew_nav": round(dew_nav, 3), "dew_mdd%": round(dew_mdd, 1),
        "ss_n": len(picked), "ss_wr%": round(s_wr, 1),
        "ss_nav": round(s_nav, 3), "ss_mdd%": round(s_mdd, 1),
        "hs300%": round(hs_ret, 1) if np.isfinite(hs_ret) else np.nan,
        "ex300_pp": round(ex300, 1) if np.isfinite(ex300) else np.nan,
    }


def split_periods(df: pd.DataFrame, buy_dt_col: str) -> list[tuple[str, pd.DataFrame]]:
    return [
        ("5Y(21-26)", df),
        ("3Y(24-26)", df[df[buy_dt_col] >= "2024-01-01"]),
        ("1Y(2512-2612)", df[df[buy_dt_col] >= "2025-12-01"]),
        ("M2(21-24)", df[df[buy_dt_col] <= "2024-12-31"]),
        ("M3(25-26)", df[df[buy_dt_col] >= "2025-01-01"]),
    ]

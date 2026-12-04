#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_metrics_lib.py — D15 dual accounting (slot + daily_ew), ex3, 30/80bps, CSI300 & CSI1000 excess, Calmar, win/pf."""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def _mdd_calmar(rets_mtm: list[float], n_years: float) -> tuple[float, float, float]:
    """Compute final NAV, MDD (%), and Calmar from daily/trade sequence of simple returns."""
    if not rets_mtm:
        return 1.0, 0.0, 0.0
    eq = 1.0
    pk = 1.0
    mdd = 0.0
    for r in rets_mtm:
        eq *= (1.0 + r)
        if eq > pk:
            pk = eq
        dd = 1.0 - eq / pk if pk > 0 else 0.0
        if dd > mdd:
            mdd = dd
    cagr = (eq ** (1.0 / max(0.1, n_years)) - 1.0) if eq > 0 else -1.0
    calmar = cagr / max(0.01, mdd) if mdd > 0 else (cagr * 100.0)
    return float(eq), float(mdd * 100.0), float(calmar)


def _index_period_ret(idx_map: dict[str, float], cal_dates: list[str], lo: str, hi: str) -> float:
    dts = [d for d in cal_dates if lo <= d <= hi and d in idx_map]
    if len(dts) < 2:
        return 0.0
    return float(idx_map[dts[-1]] / idx_map[dts[0]] - 1.0)


def simulate_single_slot(
    cands: pd.DataFrame,
    score_col: str,
    tie_col: str,
    h_prefix: str,
    lo: str,
    hi: str,
    cal_dates: list[str],
    csi300: dict[str, float],
    csi1000: dict[str, float],
) -> dict[str, Any]:
    """Non-overlapping single-slot simulation + daily_ew aggregation on [lo, hi]."""
    sub = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy()
    sub = sub.dropna(subset=[f"{h_prefix}_ret_030"]).copy()
    if sub.empty:
        return {"n": 0, "days": 0, "slot_nav": 1.0, "slot_mean_pct": 0.0, "slot_win_pct": 0.0, "slot_pf": 0.0, "slot_mdd_pct": 0.0, "slot_calmar": 0.0, "slot_80_nav": 1.0, "slot_80_mean_pct": 0.0, "slot_ex3_pct": 0.0, "ew_days": 0, "ew_mean_pct": 0.0, "ew_ex3_pct": 0.0, "ew_nav": 1.0, "ew_80_mean_pct": 0.0, "csi300_pct": 0.0, "csi1000_pct": 0.0, "excess_300_pp": 0.0, "excess_1000_pp": 0.0, "big_loss5_pct": 0.0, "trades_df": pd.DataFrame()}

    # Daily top-1 selection (zero code6 tiebreak)
    sub.sort_values(["dt", score_col, tie_col], ascending=[True, False, False], kind="mergesort", inplace=True)
    top1_by_dt = sub.drop_duplicates(subset=["dt"], keep="first").reset_index(drop=True)

    # Daily equal-weight across ALL selected top-1 per day (or all eligible candidates picked on day)
    ew_30 = top1_by_dt[f"{h_prefix}_ret_030"].to_numpy(float)
    ew_80 = top1_by_dt[f"{h_prefix}_ret_080"].to_numpy(float)
    ew_ex3_arr = np.sort(ew_30)[:-3] if len(ew_30) > 3 else ew_30[:0]

    # Single-slot non-overlapping walk (sell at exit_date exit_hhmm -> next buy allowed strictly > exit_date, OR == exit_date if exit_hhmm==925? Strict > exit_date unless exit_hhmm==925 -> same logic: next_avail > exit_date to be 100% safe!)
    trades = []
    busy_until = ""
    for r in top1_by_dt.to_dict("records"):
        if r["dt"] <= busy_until:
            continue
        trades.append(r)
        busy_until = str(r[f"{h_prefix}_exit_date"])

    tdf = pd.DataFrame(trades)
    r30 = tdf[f"{h_prefix}_ret_030"].to_numpy(float)
    r80 = tdf[f"{h_prefix}_ret_080"].to_numpy(float)
    n_years = max(0.1, (pd.Timestamp(hi) - pd.Timestamp(lo)).days / 365.25)

    # Daily MTM sequence for slot MDD
    import json as _json
    daily_mtm_30 = defaultdict(lambda: 1.0)
    for r in trades:
        raw_m = r[f"{h_prefix}_mtm_030"]
        pairs = _json.loads(raw_m) if isinstance(raw_m, str) else raw_m
        for d_s, fac in pairs:
            daily_mtm_30[d_s] *= float(fac)
    mtm_seq = [daily_mtm_30[d] - 1.0 for d in sorted(daily_mtm_30.keys())]
    slot_nav, slot_mdd, slot_calmar = _mdd_calmar(mtm_seq, n_years)
    slot_80_nav = float(np.prod(1.0 + r80)) if len(r80) else 1.0
    ew_nav, ew_mdd, _ = _mdd_calmar(ew_30.tolist(), n_years)

    ex3_arr = np.sort(r30)[:-3] if len(r30) > 3 else r30[:0]
    wins = r30[r30 > 0]
    losses = r30[r30 <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 1e-9 else (99.0 if len(wins) else 0.0)

    c300 = _index_period_ret(csi300, cal_dates, lo, hi)
    c1000 = _index_period_ret(csi1000, cal_dates, lo, hi)

    return {
        "n": int(len(r30)),
        "days": int(len(top1_by_dt)),
        "slot_nav": round(slot_nav, 4),
        "slot_mean_pct": round(float(np.mean(r30) * 100.0), 3),
        "slot_med_pct": round(float(np.median(r30) * 100.0), 3),
        "slot_win_pct": round(float((r30 > 0).mean() * 100.0), 2),
        "slot_pf": round(pf, 3),
        "slot_mdd_pct": round(slot_mdd, 2),
        "slot_calmar": round(slot_calmar, 2),
        "slot_80_nav": round(slot_80_nav, 4),
        "slot_80_mean_pct": round(float(np.mean(r80) * 100.0), 3),
        "slot_ex3_pct": round(float(np.mean(ex3_arr) * 100.0) if len(ex3_arr) else 0.0, 3),
        "big_loss5_pct": round(float((r30 <= -0.05).mean() * 100.0), 2),
        "ew_days": int(len(ew_30)),
        "ew_mean_pct": round(float(np.mean(ew_30) * 100.0), 3),
        "ew_ex3_pct": round(float(np.mean(ew_ex3_arr) * 100.0) if len(ew_ex3_arr) else 0.0, 3),
        "ew_nav": round(ew_nav, 4),
        "ew_mdd_pct": round(ew_mdd, 2),
        "ew_80_mean_pct": round(float(np.mean(ew_80) * 100.0), 3),
        "csi300_pct": round(c300 * 100.0, 2),
        "csi1000_pct": round(c1000 * 100.0, 2),
        "excess_300_pp": round((slot_nav - 1.0 - c300) * 100.0, 2),
        "excess_1000_pp": round((slot_nav - 1.0 - c1000) * 100.0, 2),
        "trades_df": tdf,
    }

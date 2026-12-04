#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
eval_lib.py — Clean dual-metric evaluator (Daily-EW + 100% Single-Slot, zero same-day swap, zero code6 lottery).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EX924_LO = "2024-09-24"
EX924_HI = "2024-10-10"


def audit_zero_code6_lottery(
    df_elig: pd.DataFrame,
    score_col: str = "sort_score",
    tiebreak_col: str = "tiebreak",
    date_col: str = "buy_date",
    max_exact_tie_trade_pct: float = 0.02,
) -> dict[str, float]:
    """Verify top-1 selection does not depend on code6 order."""
    if df_elig.empty:
        return {"top_tie_day_rate": 0.0, "n_signal_days": 0.0}
    top_sc = df_elig.groupby(date_col)[score_col].transform("max")
    at_top = df_elig[np.isclose(df_elig[score_col], top_sc, atol=1e-12, rtol=0.0)]
    tie_days = at_top.groupby(date_col).apply(
        lambda g: len(g) > 1 and g[tiebreak_col].nunique(dropna=False) < len(g),
        include_groups=False,
    )
    rate = float(tie_days.mean()) if len(tie_days) else 0.0
    assert rate <= max_exact_tie_trade_pct, f"CODE6 LOTTERY VIOLATION: tie_rate={rate:.2%}"
    return {"top_tie_day_rate": rate, "n_signal_days": float(len(tie_days))}


def sim_single_slot(
    df_elig: pd.DataFrame,
    ret_col: str = "dly_ret_030",
    exit_col: str = "dly_exit_date",
    score_col: str = "sort_score",
    tiebreak_col: str = "tiebreak",
    code_order_seed: int | None = None,
) -> pd.DataFrame:
    """100% single-slot simulator with STRICT zero same-day 09:25 swap (buy_date > last_exit_date)."""
    if df_elig.empty:
        return df_elig.iloc[0:0].copy()
    work = df_elig.copy()
    if code_order_seed is not None:
        rng = np.random.default_rng(code_order_seed)
        work["_rand"] = rng.random(len(work))
        work = work.sort_values(["buy_date", score_col, tiebreak_col, "_rand"], ascending=[True, False, False, True])
    else:
        work = work.sort_values(["buy_date", score_col, tiebreak_col, "c6"], ascending=[True, False, False, True])

    # Keep daily top-1 candidate first (fast)
    top1 = work.drop_duplicates(subset=["buy_date"], keep="first").reset_index(drop=True)
    picked = []
    last_exit = ""
    for row in top1.itertuples(index=False):
        bd = str(row.buy_date)[:10]
        if last_exit and bd <= last_exit:
            continue
        ed = str(getattr(row, exit_col))[:10]
        r = getattr(row, ret_col)
        if pd.isna(r) or not ed or ed == "nan":
            continue
        picked.append(row)
        last_exit = ed
    if not picked:
        return df_elig.iloc[0:0].copy()
    return pd.DataFrame(picked)


def calc_slice_metrics(
    df_elig: pd.DataFrame,
    df_slot: pd.DataFrame,
    df_base: pd.DataFrame,
    ret_col: str = "dly_ret_030",
    ret80_col: str = "dly_ret_080",
    d_lo: str = "2021-11-16",
    d_hi: str = "2023-12-31",
    excl_924: bool = False,
) -> dict[str, float]:
    def _filt(d: pd.DataFrame) -> pd.DataFrame:
        if d.empty:
            return d
        m = (d["buy_date"] >= d_lo) & (d["buy_date"] <= d_hi)
        if excl_924:
            m &= ~((d["buy_date"] >= EX924_LO) & (d["buy_date"] <= EX924_HI))
        return d[m]

    pe, ps, pb = _filt(df_elig), _filt(df_slot), _filt(df_base)
    ew_mean = float(pe.groupby("buy_date")[ret_col].mean().mean() * 100.0) if len(pe) else np.nan
    base_ew = float(pb.groupby("buy_date")[ret_col].mean().mean() * 100.0) if len(pb) else np.nan
    r = ps[ret_col].to_numpy(dtype=np.float64) if len(ps) else np.array([], dtype=np.float64)
    r80 = ps[ret80_col].to_numpy(dtype=np.float64) if (len(ps) and ret80_col in ps.columns) else r
    n = len(r)
    if n == 0:
        return {"n_elig": 0, "n_days": 0, "ew_pct": np.nan, "base_ew_pct": base_ew, "sel_alpha_ew_pp": np.nan,
                "n_slot": 0, "slot_mean_pct": np.nan, "slot_ex1_pct": np.nan, "slot_ex3_pct": np.nan,
                "slot_wr_pct": np.nan, "slot_80bps_pct": np.nan, "slot_mult": 1.0, "slot_mdd_pct": 0.0}
    rs = np.sort(r)
    ex1 = float(np.mean(rs[:-1]) * 100.0) if n > 1 else float(r[0] * 100.0)
    ex3 = float(np.mean(rs[:-3]) * 100.0) if n > 3 else ex1
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    return {
        "n_elig": int(len(pe)),
        "n_days": int(pe["buy_date"].nunique()),
        "ew_pct": round(ew_mean, 2),
        "base_ew_pct": round(base_ew, 2),
        "sel_alpha_ew_pp": round(ew_mean - base_ew, 2),
        "n_slot": int(n),
        "slot_mean_pct": round(float(np.mean(r) * 100.0), 2),
        "slot_ex1_pct": round(ex1, 2),
        "slot_ex3_pct": round(ex3, 2),
        "slot_wr_pct": round(float(np.mean(r > 0) * 100.0), 1),
        "slot_80bps_pct": round(float(np.mean(r80) * 100.0), 2),
        "slot_mult": round(float(eq[-1]), 3),
        "slot_mdd_pct": round(mdd, 2),
    }

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_eval_lib.py — Quintiles, monthly/weekly decomposition, rolling adaptive vs static, and V3 robustness."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _lib import calc_daily_ew, calc_slot_nav, load_csi300_series, pwl


def spearman_q1_q5(means: list[float]) -> float:
    x = np.arange(1, len(means) + 1, dtype=np.float64)
    y = np.asarray(means, dtype=np.float64)
    if np.std(y) <= 1e-12:
        return 0.0
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def eval_quintiles(df: pd.DataFrame, score_col: str, ret_col: str, fee_bps: float = 30.0) -> dict:
    sub = df[np.isfinite(df[score_col]) & np.isfinite(df[ret_col])].copy()
    if len(sub) < 25:
        return {"n": len(sub), "quintiles": [], "spearman": 0.0, "q5_minus_q1_pp": 0.0}
    sub["_q"] = pd.qcut(sub[score_col].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    fee = fee_bps / 10000.0
    q_list = []
    means = []
    for ql in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        gq = sub[sub["_q"] == ql]
        net = gq[ret_col].to_numpy(np.float64) - fee
        ew = calc_daily_ew(gq, ret_col, fee_bps)
        q_list.append({
            "q": ql, "n": int(len(gq)),
            "trade_mean_pct": round(float(np.mean(net) * 100.0), 3),
            "daily_ew_pct": ew["mean_pct"],
            "wr_pct": round(float(np.mean(net > 0) * 100.0), 2),
        })
        means.append(ew["mean_pct"])
    return {
        "n": int(len(sub)),
        "quintiles": q_list,
        "spearman": round(spearman_q1_q5(means), 4),
        "q5_minus_q1_pp": round(means[-1] - means[0], 3),
    }


def eval_monthly_weekly(df: pd.DataFrame, top_mask: pd.Series, ret_col: str, fee_bps: float = 30.0) -> dict:
    sub = df[np.isfinite(df[ret_col])].copy()
    fee = fee_bps / 10000.0
    sub["_net"] = sub[ret_col].to_numpy(np.float64) - fee
    sub["month"] = sub["dt"].str.slice(0, 7)
    sub["_is_top"] = top_mask.reindex(sub.index, fill_value=False).to_numpy(bool)

    monthly = []
    for mo, gm in sub.groupby("month", sort=True):
        gt = gm[gm["_is_top"]]
        base_ew = calc_daily_ew(gm, ret_col, fee_bps)
        top_ew = calc_daily_ew(gt, ret_col, fee_bps)
        monthly.append({
            "month": mo,
            "n_pool": int(len(gm)), "pool_ew_pct": base_ew["mean_pct"],
            "n_top": int(len(gt)), "top_ew_pct": top_ew["mean_pct"],
            "top_wr_pct": top_ew["wr_pct"],
            "excess_pp": round(top_ew["mean_pct"] - base_ew["mean_pct"], 3) if top_ew["n"] > 0 else 0.0,
        })

    weekly = []
    for wk, gw in sub.groupby("week", sort=True):
        gt = gw[gw["_is_top"]]
        base_m = float(gw["_net"].mean() * 100.0)
        top_m = float(gt["_net"].mean() * 100.0) if len(gt) > 0 else np.nan
        weekly.append({
            "week": wk,
            "n_pool": int(len(gw)), "pool_mean_pct": round(base_m, 3),
            "n_top": int(len(gt)), "top_mean_pct": round(top_m, 3) if np.isfinite(top_m) else None,
            "top_wr_pct": round(float((gt["_net"] > 0).mean() * 100.0), 1) if len(gt) > 0 else None,
            "excess_pp": round(top_m - base_m, 3) if np.isfinite(top_m) else None,
        })

    wdf = pd.DataFrame(weekly)
    valid_w = wdf.dropna(subset=["top_mean_pct"]).copy()
    valid_w["roll2w_top"] = valid_w["top_mean_pct"].rolling(2, min_periods=1).mean().round(3)
    valid_w["roll4w_top"] = valid_w["top_mean_pct"].rolling(4, min_periods=1).mean().round(3)
    valid_w["roll2w_ex"] = valid_w["excess_pp"].rolling(2, min_periods=1).mean().round(3)
    return {
        "monthly": monthly,
        "weekly": valid_w.to_dict(orient="records"),
        "n_pos_months": int(sum(1 for x in monthly if x["n_top"] > 0 and x["top_ew_pct"] > 0)),
        "n_total_months": int(sum(1 for x in monthly if x["n_top"] > 0)),
        "n_pos_weeks": int((valid_w["top_mean_pct"] > 0).sum()),
        "n_pos_ex_weeks": int((valid_w["excess_pp"] > 0).sum()),
        "n_total_weeks": int(len(valid_w)),
    }


def add_causal_weekly_regime_score(df: pd.DataFrame, base_score_col: str, ret_col: str, dev_end: str = "2025-12-31") -> pd.Series:
    """Compute strictly causal <= T-2 rolling 1-2w & 4w market intraday acceptance adjustment."""
    dts = sorted(df["dt"].unique().tolist())
    # Use 2025 DEV frozen q70 threshold (zero future quantile leakage!)
    dev_sub = df.loc[df["dt"] <= dev_end, base_score_col]
    hi_thr = float(dev_sub.quantile(0.70)) if len(dev_sub) >= 20 else float(df[base_score_col].quantile(0.70))
    hi_mask = df[base_score_col] >= hi_thr
    d_all = df.groupby("dt")[ret_col].mean().reindex(dts)
    d_hi = df[hi_mask].groupby("dt")[ret_col].mean().reindex(dts)
    d_ex = (d_hi - d_all).fillna(0.0)
    # Strictly closed T-2 (for T+1 return)
    s2 = d_ex.shift(2)
    r2w = s2.rolling(10, min_periods=3).mean().fillna(0.0)
    r4w = s2.rolling(20, min_periods=5).mean().fillna(0.0)
    regime_map = (0.6 * r2w + 0.4 * r4w).to_dict()
    adj = df["dt"].map(regime_map).fillna(0.0).to_numpy(np.float64)
    # Continuous adaptive multiplier/bonus in [-10, +10] points
    bonus = pwl(adj, [-0.015, 0.0, 0.015], [-8.0, 0.0, 8.0])
    return pd.Series(df[base_score_col].to_numpy(np.float64) + bonus, index=df.index)


def compute_csi300_excess(picked_dates: list[str], picked_rets: list[float], cal_dates: list[str]) -> float:
    """Match each trade's holding window (dt -> next trading day) vs CSI300 return."""
    if not picked_dates:
        return 0.0
    _, c300_ret = load_csi300_series(cal_dates)
    d2i = {d: i for i, d in enumerate(cal_dates)}
    c300_nav = 1.0
    strat_nav = 1.0
    for d, r in zip(picked_dates, picked_rets):
        strat_nav *= (1.0 + r)
        i = d2i.get(d)
        if i is not None and i + 1 < len(c300_ret):
            c300_nav *= (1.0 + c300_ret[i + 1])
    # Also compute full-period CSI300 buy-and-hold over [min_dt..max_dt]
    i0 = d2i.get(min(picked_dates), 0)
    i1 = d2i.get(max(picked_dates), len(cal_dates) - 1)
    bh = float(np.prod(1.0 + c300_ret[i0:i1 + 1]) - 1.0)
    return round(float((strat_nav - 1.0 - bh) * 100.0), 2)

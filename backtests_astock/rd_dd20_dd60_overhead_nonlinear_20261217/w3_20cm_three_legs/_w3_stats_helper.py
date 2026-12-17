#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_stats_helper.py — Shared statistical & bucket helper for W3 20cm nonlinear drawdown/overhead study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def calc_bucket_metrics(sub: pd.DataFrame, rest: pd.DataFrame | None = None) -> dict:
    n = len(sub)
    if n == 0:
        return {
            "n": 0, "wr_120": np.nan, "mean_80": np.nan, "mean_120": np.nan,
            "med_120": np.nan, "payoff_120": np.nan, "l8_rate": np.nan,
            "welch_p": np.nan, "mw_p": np.nan,
        }
    r120 = sub["net_ret_120"].to_numpy(float) * 100.0
    r80 = sub["net_ret_080"].to_numpy(float) * 100.0
    wins = r120[r120 > 0]
    losses = r120[r120 <= 0]
    wr = float(np.mean(r120 > 0) * 100.0)
    avg_w = float(np.mean(wins)) if len(wins) > 0 else np.nan
    avg_l = float(abs(np.mean(losses))) if len(losses) > 0 else np.nan
    payoff = float(avg_w / avg_l) if (np.isfinite(avg_w) and np.isfinite(avg_l) and avg_l > 1e-6) else (99.0 if len(wins) > 0 and len(losses) == 0 else np.nan)
    l8 = float(np.mean(r120 <= -8.0) * 100.0)
    wp, mp = np.nan, np.nan
    if rest is not None and len(rest) >= 2 and n >= 2:
        rr = rest["net_ret_120"].to_numpy(float) * 100.0
        _, wp_v = stats.ttest_ind(r120, rr, equal_var=False)
        _, mp_v = stats.mannwhitneyu(r120, rr, alternative="two-sided")
        wp, mp = round(float(wp_v), 4), round(float(mp_v), 4)
    return {
        "n": int(n),
        "wr_120": round(wr, 1),
        "mean_80": round(float(np.mean(r80)), 2),
        "mean_120": round(float(np.mean(r120)), 2),
        "med_120": round(float(np.median(r120)), 2),
        "payoff_120": round(payoff, 2) if np.isfinite(payoff) else np.nan,
        "l8_rate": round(l8, 1),
        "welch_p": wp,
        "mw_p": mp,
    }


def assign_bins(series: pd.Series, edges: list[float], labels: list[str], inclusive_right: bool = True) -> pd.Categorical:
    return pd.cut(series, bins=edges, labels=labels, right=inclusive_right, include_lowest=True)


def run_bucket_scan(
    df: pd.DataFrame,
    sid: str,
    window_name: str,
    feature_specs: list[tuple[str, str, list[float], list[str], bool]],
) -> list[dict]:
    rows = []
    base_m = calc_bucket_metrics(df, None)
    rows.append({
        "strategy_id": sid, "window": window_name, "scheme": "BASELINE", "feature": "ALL",
        "bucket": "ALL", **base_m,
    })
    for scheme, col, edges, labels, ir in feature_specs:
        s = df[col]
        cats = assign_bins(s, edges, labels, inclusive_right=ir)
        for lbl in labels:
            mask = (cats == lbl).fillna(False)
            sub = df[mask]
            rest = df[~mask]
            m = calc_bucket_metrics(sub, rest)
            rows.append({
                "strategy_id": sid, "window": window_name, "scheme": scheme, "feature": col,
                "bucket": lbl, **m,
            })
    return rows

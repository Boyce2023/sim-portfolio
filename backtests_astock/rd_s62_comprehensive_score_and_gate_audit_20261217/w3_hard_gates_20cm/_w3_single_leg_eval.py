#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_single_leg_eval.py — Standalone 1-slot evaluator + L4/L2/L1/duli20 gate-variant runners."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats

from _w3_gate_lib import SD_L1, SD_L4, bh_fdr, eval_standalone_leg, fee80_to_120

WINDOWS = [
    ("IS_21_24", "2021-01-18", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-12-14"),
    ("Y2026", "2026-01-01", "2026-12-14"),
    ("H2_2026", "2026-07-01", "2026-12-14"),
    ("FULL_5Y", "2021-01-18", "2026-12-14"),
]


def _pvals_vs_zero(r120: np.ndarray) -> tuple[float, float]:
    if len(r120) < 5:
        return 1.0, 1.0
    _, wp = stats.ttest_1samp(r120, 0.0)
    try:
        _, mp = stats.wilcoxon(r120)
    except Exception:
        mp = 1.0
    return float(wp if np.isfinite(wp) else 1.0), float(mp if np.isfinite(mp) else 1.0)


def _pvals_two_sample(r_new: np.ndarray, r_base: np.ndarray) -> tuple[float, float]:
    if len(r_new) < 3 or len(r_base) < 3:
        return 1.0, 1.0
    _, wp = stats.ttest_ind(r_new, r_base, equal_var=False)
    try:
        _, mp = stats.mannwhitneyu(r_new, r_base, alternative="two-sided")
    except Exception:
        mp = 1.0
    return float(wp if np.isfinite(wp) else 1.0), float(mp if np.isfinite(mp) else 1.0)


def select_l4_daily(
    df_l4: pd.DataFrame, mask: np.ndarray, sc_adj: np.ndarray, e02_mode: str = "NO_PROMOTE",
) -> pd.DataFrame:
    """Apply gate mask + score>=70 + causal daily S5 G1_E02_L4 ranking."""
    m = mask & (sc_adj >= 70.0)
    if not np.any(m):
        return df_l4.iloc[0:0].copy()
    sub = df_l4.loc[m].copy()
    sub["score"] = sc_adj[m]
    sub = sub.sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")

    if e02_mode == "DELETE":
        return sub.drop_duplicates(["buy_date"], keep="first").reset_index(drop=True)

    if e02_mode == "ALLOW_PROMOTE":
        sub["score"] = sub["score"] + sub["s5_delta_e02"].fillna(0.0)
        sub = sub[sub["score"] >= 70.0].sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
        return sub.drop_duplicates(["buy_date"], keep="first").reset_index(drop=True)

    # NO_PROMOTE (production): test E02 ONLY on Rank #1; if Rank #1 drops <70, day emits 0 L4 trades
    rk1 = sub.drop_duplicates(["buy_date"], keep="first").copy()
    rk1["score"] = rk1["score"] + rk1["s5_delta_e02"].fillna(0.0)
    return rk1[rk1["score"] >= 70.0].reset_index(drop=True)


def summarize_variant(
    leg: str, name: str, tier_hint: str, df_sel: pd.DataFrame, cal: list[str],
    hs300_map: dict[str, float], base_taken_oos_r120: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Evaluate selected candidate pool across all 5 windows + extract OOS 120bps trade returns."""
    rows = []
    oos_r120 = np.array([], dtype=float)
    for wname, lo, hi in WINDOWS:
        st = eval_standalone_leg(df_sel, cal, hs300_map, lo, hi)
        sub_w = df_sel[(df_sel["buy_date"] >= lo) & (df_sel["buy_date"] <= hi)]
        r120 = fee80_to_120(sub_w["net_ret"].to_numpy(float)) if not sub_w.empty else np.array([], dtype=float)
        wp0, mp0 = _pvals_vs_zero(r120)
        if wname == "OOS_25_26":
            oos_r120 = r120
            wp_vs_b, mp_vs_b = _pvals_two_sample(r120, base_taken_oos_r120) if base_taken_oos_r120 is not None else (1.0, 1.0)
        else:
            wp_vs_b, mp_vs_b = (np.nan, np.nan)
        rows.append({
            "leg": leg, "variant": name, "scope": tier_hint, "window": wname,
            **st, "welch_p0": wp0, "wilcoxon_p0": mp0,
            "welch_p_vs_base": wp_vs_b, "mw_p_vs_base": mp_vs_b,
        })
    return rows, oos_r120


def eval_pool_raw_stats(df_sub: pd.DataFrame, label: str) -> list[dict[str, Any]]:
    """Compute unweighted trade-level stats across windows for blocked/unlocked sub-pools."""
    out = []
    for wname, lo, hi in WINDOWS:
        s = df_sub[(df_sub["buy_date"] >= lo) & (df_sub["buy_date"] <= hi)]
        n = len(s)
        if n == 0:
            out.append({"group": label, "window": wname, "n": 0, "n_days": 0, "wr80%": 0.0, "wr120%": 0.0,
                        "avg80%": 0.0, "avg120%": 0.0, "med120%": 0.0, "l8_120%": 0.0, "top2trim_avg120%": 0.0, "welch_p0": 1.0})
            continue
        r80 = s["net_ret"].to_numpy(float)
        r120 = fee80_to_120(r80)
        r_trim = np.sort(r120)[:-2] if n > 2 else r120
        wp0, _ = _pvals_vs_zero(r120)
        out.append({
            "group": label, "window": wname, "n": n, "n_days": int(s["buy_date"].nunique()),
            "wr80%": round(float((r80 > 0).mean() * 100.0), 2),
            "wr120%": round(float((r120 > 0).mean() * 100.0), 2),
            "avg80%": round(float(r80.mean() * 100.0), 3),
            "avg120%": round(float(r120.mean() * 100.0), 3),
            "med120%": round(float(np.median(r120) * 100.0), 3),
            "l8_120%": round(float((r120 <= -0.08).mean() * 100.0), 2),
            "top2trim_avg120%": round(float(r_trim.mean() * 100.0), 3),
            "welch_p0": round(wp0, 4),
        })
    return out

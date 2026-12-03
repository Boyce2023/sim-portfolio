#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_redteam.py
Red-team 4-strike verification suite for Engine 3 V2:
1. Physical data truncation parity test (cutoff = 2024-12-31 vs full run -> max abs diff == 0.000000)
2. Raw K-line qfq & return audit on top 5 winning and top 3 losing trades
3. +/-20% parameter & threshold neighborhood robustness matrix
4. Real liquidity (median/p25 daily amount) & 30..150 bps friction stress audit
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from e3v2_eval import PERIODS_8Y, PERIODS_30CM, eval_d15_series
from e3v2_loader import load_e3v2_data


def verify_raw_kline_parity(df_trades: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str) -> dict[str, Any]:
    """Check top 5 winning and top 3 losing trades against underlying adj_open / adj_close / qfq."""
    if df_trades.empty:
        return {"checked": 0, "max_err_pct": 0.0}
    w = df_trades[np.isfinite(df_trades[ret_col])].sort_values(ret_col, ascending=False)
    sample = pd.concat([w.head(5), w.tail(3)]).drop_duplicates(["buy_ti", "j"])

    ao, ac, ah, al, qfq = d["adj_open"], d["adj_close"], d["adj_high"], d["adj_low"], d["qfq"]
    oraw, craw = d["open_raw"], d["close_raw"]
    checked = []
    max_err = 0.0
    for r in sample.itertuples(index=False):
        bti = int(r.buy_ti)
        eti = int(getattr(r, ex_col))
        jj = int(r.j)
        bm = str(r.buy_mode)
        p_in = float(ac[bti, jj] if bm == "EOD" else ao[bti, jj])
        p_in_raw = float((craw[bti, jj] if bm == "EOD" else oraw[bti, jj]) / qfq[bti, jj])
        err_in = abs(p_in - p_in_raw) / max(p_in, 1e-6) * 100.0
        max_err = max(max_err, err_in)
        g_rep = float(getattr(r, ret_col))
        # Verify exit price lies within [adj_low, adj_high] on exit day
        in_range = bool(al[eti, jj] * 0.999 <= p_in * (1.0 + g_rep) <= ah[eti, jj] * 1.001)
        checked.append({
            "buy_date": str(r.buy_date),
            "exit_date": str(d["dates"][eti]),
            "code": str(r.code),
            "buy_mode": bm,
            "gross_ret_pct": round(g_rep * 100.0, 2),
            "entry_qfq_err_pct": round(err_in, 6),
            "exit_within_day_range": in_range,
        })
    return {
        "checked": len(checked),
        "max_entry_qfq_err_pct": round(max_err, 6),
        "all_exit_in_range": all(x["exit_within_day_range"] for x in checked),
        "samples": checked,
    }


def verify_truncation_parity(
    df_full_sel: pd.DataFrame,
    build_trunc_fn: Callable[[dict[str, Any]], pd.DataFrame],
    ret_col: str,
    ex_col: str,
    cutoff: str = "2024-12-31",
) -> dict[str, Any]:
    """
    Re-run loader + theme builder + extractor + scorecard strictly truncated at `cutoff` (2024-12-31)
    and verify every closed trade with exit_date <= cutoff matches full-run return to 0.000000.
    """
    d_tr = load_e3v2_data(end_cutoff=cutoff, use_cache=True)
    df_tr_sel = build_trunc_fn(d_tr)
    dates_full = None
    # Match on (buy_date, code, entry_type) for trades closing <= cutoff
    safe_buy_hi = str(d_tr["dates"][-6])
    full_pre = df_full_sel[df_full_sel["buy_date"] <= safe_buy_hi].copy()
    tr_pre = df_tr_sel[df_tr_sel["buy_date"] <= safe_buy_hi].copy()
    m = full_pre.merge(
        tr_pre,
        on=["buy_date", "code", "entry_type"],
        how="outer",
        suffixes=("_full", "_trunc"),
    )
    n_full = int(len(full_pre))
    n_tr = int(len(tr_pre))
    both = m[m[f"{ret_col}_full"].notna() & m[f"{ret_col}_trunc"].notna()]
    max_diff = float(np.max(np.abs(both[f"{ret_col}_full"] - both[f"{ret_col}_trunc"]))) if len(both) else 0.0
    score_diff = 0.0
    if "score_full" in both and "score_trunc" in both:
        score_diff = float(np.max(np.abs(both["score_full"] - both["score_trunc"]))) if len(both) else 0.0

    return {
        "cutoff": cutoff,
        "n_full_closed": n_full,
        "n_trunc_closed": n_tr,
        "n_matched": int(len(both)),
        "max_abs_ret_diff": round(max_diff, 8),
        "max_abs_score_diff": round(score_diff, 6),
        "pass": bool(n_full == n_tr == len(both) and max_diff < 1e-6 and score_diff < 1e-4),
    }


def run_neighborhood_perturbation(
    df_scored: pd.DataFrame,
    d: dict[str, Any],
    score_col: str,
    ret_col: str,
    ex_col: str,
    base_thr: float,
    bps: int,
    periods: list[tuple[str, str, str, bool]],
    extra_variants: list[tuple[str, pd.Series]] | None = None,
) -> list[dict[str, Any]]:
    """Test +/-20% neighborhood around score threshold and key structural filters."""
    variants = [
        (f"score>={base_thr - 5:.0f} (loose)", df_scored[score_col] >= (base_thr - 5)),
        (f"score>={base_thr - 3:.0f}", df_scored[score_col] >= (base_thr - 3)),
        (f"score>={base_thr:.0f} (BASE)", df_scored[score_col] >= base_thr),
        (f"score>={base_thr + 3:.0f}", df_scored[score_col] >= (base_thr + 3)),
        (f"score>={base_thr + 5:.0f} (tight)", df_scored[score_col] >= (base_thr + 5)),
    ]
    if extra_variants:
        variants.extend(extra_variants)

    rows = []
    for lbl, mask in variants:
        sub = df_scored[mask].copy()
        ev = eval_d15_series(sub, d, ret_col=ret_col, ex_col=ex_col, rk_col=score_col, bps_list=(bps,), top_k=1, periods=periods)
        bkey = f"{bps}bps"
        if ev.get("empty"):
            rows.append({"variant": lbl, "n_cand": 0})
            continue
        b = ev[bkey]
        is_w = b.get("IS_21_23", {})
        oos_w = b.get("OOS_ex924", {})
        y25_w = b.get("Y25_26", {})
        rows.append({
            "variant": lbl,
            "n_raw": ev.get("n_raw", 0),
            "is_s1_n": is_w.get("s1_n", 0),
            "is_s1_wr": is_w.get("s1_wr_pct", 0.0),
            "is_s1_mult": is_w.get("s1_mult", 1.0),
            "oos_s1_n": oos_w.get("s1_n", 0),
            "oos_s1_wr": oos_w.get("s1_wr_pct", 0.0),
            "oos_s1_mult": oos_w.get("s1_mult", 1.0),
            "oos_ex3_mult": oos_w.get("s1_ex3_mult", 1.0),
            "oos_mdd_pct": oos_w.get("s1_mdd_pct", 0.0),
            "y25_s1_n": y25_w.get("s1_n", 0),
            "y25_s1_mult": y25_w.get("s1_mult", 1.0),
        })
    return rows

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_eval_factors.py — Vectorized IS / VAL_EX924 / Bull / Bear / 5d-10d-15d atomic factor evaluator."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, VAL_HI, VAL_LO
from _w7a_factor_taxonomy import classify_atomic_family, is_unnormalized_yuan_col

EXCLUDE_RE = re.compile(
    r"^(fwd_|f_|mfe_|mae_|sc_|score|orig_sc|tie_|t0_p_in|t1_p_in|t0_sell_|t1_buyable_|t2_buyable_|"
    r"buyable_next|gap_pct|date|sig_date|t1_date|t2_date|code|ticker|name|sw2|mkt|best_|pit_name|"
    r"ts$|j$|ti$|jj$|sig_ti$|orig_pass_gate$|s5a_strict$|d6_s5a_strict$|is_bull$|dual_track_id$|act_nm$|"
    r"thm_best_|cid_sw|t1_eod_ok$|is_5d_|is_10d_|is_3d_|w1a_|w2a_|d10_neg_)"
)


def _rank_1d(a: np.ndarray) -> np.ndarray:
    """Fast average-tie ranking for finite 1D numpy vector."""
    s = pd.Series(a)
    return s.rank(method="average").to_numpy(np.float64)


def fast_spearman_and_spread(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, int]:
    """Return (spearman_ic, top20_bot20_bp, bot10_diff_bp, top10_diff_bp, n_valid)."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 30:
        return np.nan, np.nan, np.nan, np.nan, n
    xv, yv = x[ok], y[ok]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, n
    rx, ry = _rank_1d(xv), _rank_1d(yv)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    ic = float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0

    # Quantile spreads (handles binary / sparse features cleanly via rank cutoffs)
    q10, q20, q80, q90 = np.quantile(xv, [0.10, 0.20, 0.80, 0.90])
    m_lo20 = xv <= q20
    m_hi20 = xv >= q80
    if m_lo20.all() or m_hi20.all():
        # Binary/discrete fallback: split at median/unique
        med = np.median(xv)
        m_lo20 = xv <= med
        m_hi20 = xv > med
    sp_bp = float((np.mean(yv[m_hi20]) - np.mean(yv[m_lo20])) * 10000.0) if (m_lo20.any() and m_hi20.any()) else 0.0

    ym = float(np.mean(yv))
    m_b10 = xv <= q10 if q10 < np.max(xv) else (xv == np.min(xv))
    m_t10 = xv >= q90 if q90 > np.min(xv) else (xv == np.max(xv))
    b10_bp = float((np.mean(yv[m_b10]) - ym) * 10000.0) if m_b10.any() else 0.0
    t10_bp = float((np.mean(yv[m_t10]) - ym) * 10000.0) if m_t10.any() else 0.0
    return round(ic, 4), round(sp_bp, 1), round(b10_bp, 1), round(t10_bp, 1), n


def eval_pool_factors(
    df: pd.DataFrame,
    tgt: pd.DataFrame,
    strat_name: str,
    date_col: str,
    default_h: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate all numeric PIT columns in `df` + `pol_amp_*` in `tgt` across IS / VAL_EX924 / Bull / Bear / 5d-10d-15d."""
    ds = tgt[date_col].astype(str).to_numpy()
    m_is = ds <= IS_HI
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    is_bull = tgt["is_bull"].to_numpy(bool)
    m_bull = m_is & is_bull
    m_bear = m_is & (~is_bull)

    y_map = {h: tgt[f"fwd_{h}d"].to_numpy(np.float64) for h in (5, 10, 15)}
    y_def = y_map[default_h]

    # Candidate feature columns: numeric in df + pol_amp_* in tgt
    feat_cols: list[tuple[str, pd.Series]] = []
    for c in df.columns:
        if EXCLUDE_RE.match(c):
            continue
        if pd.api.types.is_bool_dtype(df[c]) or pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append((c, df[c]))
    for c in tgt.columns:
        if c.startswith("pol_amp_"):
            feat_cols.append((c, tgt[c]))

    rows: list[dict[str, Any]] = []
    n_tot = len(tgt)
    for col, ser in feat_cols:
        xv = pd.to_numeric(ser, errors="coerce").to_numpy(np.float64)
        n_fin = int(np.isfinite(xv).sum())
        cov = round(n_fin / max(1, n_tot) * 100.0, 1)
        ic_is, sp_is, b10_is, t10_is, n_is = fast_spearman_and_spread(xv[m_is], y_def[m_is])
        ic_vl, sp_vl, b10_vl, t10_vl, n_vl = fast_spearman_and_spread(xv[m_val], y_def[m_val])
        ic_bu, _, _, _, _ = fast_spearman_and_spread(xv[m_bull], y_def[m_bull])
        ic_be, _, _, _, _ = fast_spearman_and_spread(xv[m_bear], y_def[m_bear])

        # Best holding window (5d vs 10d vs 15d) evaluated strictly on IS+VAL average |IC|
        h_ics = {}
        for h in (5, 10, 15):
            i1, _, _, _, _ = fast_spearman_and_spread(xv[m_is], y_map[h][m_is])
            i2, _, _, _, _ = fast_spearman_and_spread(xv[m_val], y_map[h][m_val])
            if np.isfinite(i1) and np.isfinite(i2):
                h_ics[h] = (abs(i1) + abs(i2)) / 2.0 if (i1 * i2 > 0) else abs(i1) * 0.3
            else:
                h_ics[h] = 0.0
        best_h = max(h_ics, key=lambda k: h_ics[k])
        h_lbl = "3-5d" if best_h == 5 else ("10d" if best_h == 10 else "15d")

        # Yearly sign consistency inside IS (2021, 2022, 2023)
        yr_ics = []
        for yr in ("2021", "2022", "2023", "2024"):
            my = (ds >= f"{yr}-01-01") & (ds <= f"{yr}-12-31") & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
            iy, _, _, _, _ = fast_spearman_and_spread(xv[my], y_def[my])
            if np.isfinite(iy):
                yr_ics.append(iy)
        ref_sign = 1.0 if (np.nan_to_num(ic_is) >= 0) else -1.0
        yr_cons = sum(1 for iy in yr_ics if iy * ref_sign > 0)

        rows.append({
            "factor": f"{strat_name}::{col}",
            "raw_col": col,
            "strat": strat_name,
            "atomic_family": classify_atomic_family(col),
            "unnorm_yuan": is_unnormalized_yuan_col(col),
            "cov_pct": cov, "n_is": n_is, "n_val": n_vl,
            "ic_is": ic_is, "ic_val": ic_vl,
            "sp_is_bp": sp_is, "sp_val_bp": sp_vl,
            "bot10_is_bp": b10_is, "bot10_val_bp": b10_vl,
            "top10_is_bp": t10_is, "top10_val_bp": t10_vl,
            "ic_is_bull": ic_bu, "ic_is_bear": ic_be,
            "yr_cons_4y": yr_cons,
            "best_hold_win": h_lbl,
            "ic_5d_avg": round(h_ics[5], 4), "ic_10d_avg": round(h_ics[10], 4), "ic_15d_avg": round(h_ics[15], 4),
        })
    return rows, {}

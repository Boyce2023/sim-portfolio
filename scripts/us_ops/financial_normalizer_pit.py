#!/usr/bin/env python3
"""
Wave 7A: Universal Buy-Side Financial Normalization Layer (`financial_normalizer_pit.py`).

Pure, strictly Point-in-Time (PIT), causal per-ticker normalization engine sitting between
raw SEC XBRL/historical fundamentals and all downstream scoring, screening, and research scripts.

Exposes:
  - `normalize_financials_pit(df: pd.DataFrame) -> pd.DataFrame`
  - `load_master_with_sec_tags(...)` helper for loading master panel + Step 1 SEC extra tags

Implements 6 Canonical Universal Restatements (with clean sector boundary routing for `16_银行保险资管与REITs`):
  1. R&D Capitalization (5Y Straight-Line Amortization — Lev/Gu & Damodaran stock-flow consistent)
  2. SBC Real Cash & Real Earnings Adjustment
  3. Maintenance vs Growth CapEx, Owner Earnings & 3Y D&A Wave Lag + CapEx Productivity Regime
  4. Goodwill & Tangible Operating ROIC Split
  5. Cash Billings (Deferred Rev Delta), Sloan Accruals & Working Capital Drag
  6. Through-Cycle Normalized Mid-Cycle Earnings (Fixing Cyclical Inverted-PE)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False
    def njit(*args, **kwargs):  # type: ignore[no-redef]
        def _dec(fn):
            return fn
        return _dec

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
HOT_DEPS = ROOT / "sim-portfolio/data/us_hot_deps"
DEFAULT_SEC_TAGS_PARQUET = HOT_DEPS / "sec_extra_accounting_tags_pit.parquet"
DEFAULT_MASTER_PARQUET = HOT_DEPS / "us_buyside_master_merged_30y.parquet"
FIN_REIT_SECTOR = "16_银行保险资管与REITs"

SEC_EXTRA_COLS = [
    "da_ttm",
    "da_source",
    "goodwill",
    "intangibles_net",
    "ppe_net",
    "interest_exp_ttm",
    "ar_xbrl",
    "ap",
    "ap_is_pure",
]


def load_master_with_sec_tags(
    master_path: Optional[Path] = None,
    sec_tags_path: Optional[Path] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load 30Y master panel and attach strictly PIT Step 1 SEC extra accounting tags."""
    mp = master_path or DEFAULT_MASTER_PARQUET
    sp = sec_tags_path or DEFAULT_SEC_TAGS_PARQUET
    m = pd.read_parquet(mp, columns=columns) if columns is not None else pd.read_parquet(mp)
    t = pd.read_parquet(sp, columns=["ticker", "end_dt", "filed_dt"] + SEC_EXTRA_COLS)
    if len(m) == len(t) and (m["ticker"].values == t["ticker"].values).all() and (m["end_dt"].values == t["end_dt"].values).all():
        for c in SEC_EXTRA_COLS:
            m[c] = t[c].values
        return m
    t_dedup = t.drop_duplicates(["ticker", "end_dt", "filed_dt"], keep="last")
    return m.merge(
        t_dedup[["ticker", "end_dt", "filed_dt"] + SEC_EXTRA_COLS],
        on=["ticker", "end_dt", "filed_dt"],
        how="left",
        validate="many_to_one",
    )


def _find_annual_lag_idx(end_days: np.ndarray, valid_mask: np.ndarray, i_start: int, cur_idx: int, target_days: float, tol: float = 65.0) -> int:
    """Find prior index p in [i_start, cur_idx) closest to end_days[cur_idx] - target_days within tolerance."""
    cur_d = end_days[cur_idx]
    lo = cur_d - target_days - tol
    hi = cur_d - target_days + tol
    best_p = -1
    best_dist = 1e9
    for p in range(cur_idx - 1, i_start - 1, -1):
        d_p = end_days[p]
        if lo <= d_p <= hi and valid_mask[p]:
            dist = abs((cur_d - d_p) - target_days)
            if dist < best_dist:
                best_dist = dist
                best_p = p
    return best_p


def _safe_arr(df: pd.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy(dtype=float, copy=False)
    return np.full(len(df), fill, dtype=float)


@njit(cache=True)
def _find_annual_lag_idx_nb(
    end_days: np.ndarray, valid_mask: np.ndarray, i_start: int, cur_idx: int, target_days: float, tol: float,
) -> int:
    cur_d = end_days[cur_idx]
    lo = cur_d - target_days - tol
    hi = cur_d - target_days + tol
    best_p = -1
    best_dist = 1e9
    for p in range(cur_idx - 1, i_start - 1, -1):
        d_p = end_days[p]
        if lo <= d_p <= hi and valid_mask[p]:
            dist = abs((cur_d - d_p) - target_days)
            if dist < best_dist:
                best_dist = dist
                best_p = p
    return best_p


@njit(cache=True)
def _causal_loops_kernel(
    grp_starts: np.ndarray,
    grp_ends: np.ndarray,
    end_days: np.ndarray,
    rd_valid: np.ndarray,
    rd_pos: np.ndarray,
    cap_da_valid: np.ndarray,
    capex_raw: np.ndarray,
    da_raw: np.ndarray,
    opm_use: np.ndarray,
    opm_ttm: np.ndarray,
    opinc_ttm: np.ndarray,
    rev_ttm: np.ndarray,
    def_valid: np.ndarray,
    def_rev: np.ndarray,
    nwc_valid: np.ndarray,
    nwc: np.ndarray,
    eq_arr: np.ndarray,
    sh_arr: np.ndarray,
    mc_arr: np.ndarray,
    ad_arr: np.ndarray,
):
    n = len(end_days)
    rd_asset_5y = np.full(n, np.nan)
    rd_amort_5y = np.full(n, np.nan)
    da_wave_lag_3y = np.full(n, np.nan)
    def_rev_chg_1y = np.full(n, np.nan)
    cash_billings_ttm = np.full(n, np.nan)
    cb_valid = np.zeros(n, dtype=np.bool_)
    cash_billings_yoy = np.full(n, np.nan)
    wc_drag = np.full(n, np.nan)
    bv_growth = np.full(n, np.nan)
    midcycle_opm_5y = np.full(n, np.nan)

    for g in range(len(grp_starts)):
        i = int(grp_starts[g])
        j = int(grp_ends[g])
        m_len = j - i
        sh_clean = np.full(m_len, np.nan)
        prior_sh = np.empty(m_len, dtype=np.float64)
        n_prior = 0
        for k in range(i, j):
            s_v = sh_arr[k]
            if not (np.isfinite(s_v) and s_v > 0.0):
                continue
            imp_s = (mc_arr[k] / ad_arr[k]) if (np.isfinite(mc_arr[k]) and mc_arr[k] > 0.0 and np.isfinite(ad_arr[k]) and ad_arr[k] > 0.0) else np.nan
            ok = True
            if np.isfinite(imp_s) and (s_v / imp_s > 4.0 or s_v / imp_s < 0.25):
                ok = False
            elif n_prior > 0:
                st = n_prior - 8 if n_prior > 8 else 0
                med_s = np.median(prior_sh[st:n_prior])
                if s_v / med_s > 5.0 or s_v / med_s < 0.20:
                    ok = False
            if ok:
                sh_clean[k - i] = s_v
                prior_sh[n_prior] = s_v
                n_prior += 1

        bvps = np.full(m_len, np.nan)
        bvps_valid = np.zeros(m_len, dtype=np.bool_)
        eq_valid = np.zeros(m_len, dtype=np.bool_)
        for t_idx in range(m_len):
            eq_v = eq_arr[i + t_idx]
            if np.isfinite(eq_v) and eq_v > 0.0:
                eq_valid[t_idx] = True
                if np.isfinite(sh_clean[t_idx]) and sh_clean[t_idx] > 0.0:
                    bvps[t_idx] = eq_v / sh_clean[t_idx]
                    bvps_valid[t_idx] = True

        for k in range(i, j):
            cur_d = end_days[k]
            if rd_valid[k]:
                c0 = rd_pos[k]
                c1 = np.nan; c2 = np.nan; c3 = np.nan; c4 = np.nan
                p1 = _find_annual_lag_idx_nb(end_days, rd_valid, i, k, 365.25, 65.0)
                if p1 >= 0: c1 = rd_pos[p1]
                p2 = _find_annual_lag_idx_nb(end_days, rd_valid, i, k, 730.50, 65.0)
                if p2 >= 0: c2 = rd_pos[p2]
                p3 = _find_annual_lag_idx_nb(end_days, rd_valid, i, k, 1095.75, 65.0)
                if p3 >= 0: c3 = rd_pos[p3]
                p4 = _find_annual_lag_idx_nb(end_days, rd_valid, i, k, 1461.00, 65.0)
                if p4 >= 0: c4 = rd_pos[p4]
                earliest = c4 if np.isfinite(c4) else (c3 if np.isfinite(c3) else (c2 if np.isfinite(c2) else (c1 if np.isfinite(c1) else c0)))
                f0 = c0 if np.isfinite(c0) else earliest
                f1 = c1 if np.isfinite(c1) else earliest
                f2 = c2 if np.isfinite(c2) else earliest
                f3 = c3 if np.isfinite(c3) else earliest
                f4 = c4 if np.isfinite(c4) else earliest
                rd_amort_5y[k] = 0.20 * (f0 + f1 + f2 + f3 + f4)
                rd_asset_5y[k] = 0.80 * f0 + 0.60 * f1 + 0.40 * f2 + 0.20 * f3

            if cap_da_valid[k]:
                c_sum = capex_raw[k]
                d_sum = da_raw[k]
                cnt_cd = 1
                for y in (1, 2):
                    p = _find_annual_lag_idx_nb(end_days, cap_da_valid, i, k, 365.25 * y, 65.0)
                    if p >= 0:
                        c_sum += capex_raw[p]
                        d_sum += da_raw[p]
                        cnt_cd += 1
                if cnt_cd >= 2 and d_sum > 0.0:
                    ratio_cd = c_sum / d_sum
                    da_wave_lag_3y[k] = 0.0 if ratio_cd < 0.0 else (20.0 if ratio_cd > 20.0 else ratio_cd)

            if def_valid[k] and np.isfinite(rev_ttm[k]):
                p_def = _find_annual_lag_idx_nb(end_days, def_valid, i, k, 365.25, 65.0)
                if p_def >= 0:
                    d_chg = def_rev[k] - def_rev[p_def]
                    def_rev_chg_1y[k] = d_chg
                    cb_cur = rev_ttm[k] + d_chg
                    cash_billings_ttm[k] = cb_cur
                    cb_valid[k] = np.isfinite(cb_cur)
                    p_cb = _find_annual_lag_idx_nb(end_days, cb_valid, i, k, 365.25, 65.0)
                    if p_cb >= 0 and cash_billings_ttm[p_cb] > 1e5:
                        v_cb = cb_cur / cash_billings_ttm[p_cb] - 1.0
                        cash_billings_yoy[k] = -0.95 if v_cb < -0.95 else (5.0 if v_cb > 5.0 else v_cb)

            if nwc_valid[k] and np.isfinite(rev_ttm[k]) and rev_ttm[k] > 1e5:
                p_nwc = _find_annual_lag_idx_nb(end_days, nwc_valid, i, k, 365.25, 65.0)
                if p_nwc >= 0:
                    v_wc = (nwc[k] - nwc[p_nwc]) / rev_ttm[k]
                    wc_drag[k] = -1.0 if v_wc < -1.0 else (1.0 if v_wc > 1.0 else v_wc)

            rel_k = k - i
            lo_b = cur_d - 365.25 - 65.0
            hi_b = cur_d - 365.25 + 65.0
            if bvps_valid[rel_k]:
                best_p = -1
                best_dist = 1e9
                for p in range(k - 1, i - 1, -1):
                    dp = end_days[p]
                    if dp < lo_b:
                        break
                    if dp <= hi_b and bvps_valid[p - i]:
                        dist = abs((cur_d - dp) - 365.25)
                        if dist < best_dist:
                            best_dist = dist
                            best_p = p
                if best_p >= 0 and bvps[best_p - i] > 0.0:
                    v_bv = bvps[rel_k] / bvps[best_p - i] - 1.0
                    bv_growth[k] = -0.95 if v_bv < -0.95 else (5.0 if v_bv > 5.0 else v_bv)
            if not np.isfinite(bv_growth[k]) and eq_valid[rel_k]:
                best_p = -1
                best_dist = 1e9
                for p in range(k - 1, i - 1, -1):
                    dp = end_days[p]
                    if dp < lo_b:
                        break
                    if dp <= hi_b and eq_valid[p - i]:
                        dist = abs((cur_d - dp) - 365.25)
                        if dist < best_dist:
                            best_dist = dist
                            best_p = p
                if best_p >= 0 and eq_arr[best_p] > 0.0:
                    v_eq = eq_arr[k] / eq_arr[best_p] - 1.0
                    bv_growth[k] = -0.95 if v_eq < -0.95 else (5.0 if v_eq > 5.0 else v_eq)

            # 6) Causal 5Y median OPM
            n_win = 0
            n_all = 0
            for p in range(i, k + 1):
                ov = opm_use[p]
                dp = end_days[p]
                if dp <= cur_d and np.isfinite(ov):
                    n_all += 1
                    if dp >= cur_d - 1860:
                        n_win += 1
            if n_win > 0:
                buf = np.empty(n_win, dtype=np.float64)
                bi = 0
                for p in range(i, k + 1):
                    ov = opm_use[p]
                    dp = end_days[p]
                    if dp >= cur_d - 1860 and dp <= cur_d and np.isfinite(ov):
                        buf[bi] = ov
                        bi += 1
                midcycle_opm_5y[k] = np.median(buf)
            elif n_all > 0:
                buf = np.empty(n_all, dtype=np.float64)
                bi = 0
                for p in range(i, k + 1):
                    ov = opm_use[p]
                    dp = end_days[p]
                    if dp <= cur_d and np.isfinite(ov):
                        buf[bi] = ov
                        bi += 1
                midcycle_opm_5y[k] = np.median(buf)
            elif np.isfinite(opm_ttm[k]):
                midcycle_opm_5y[k] = opm_ttm[k]
            elif np.isfinite(opinc_ttm[k]) and np.isfinite(rev_ttm[k]) and rev_ttm[k] > 1e5:
                midcycle_opm_5y[k] = opinc_ttm[k] / rev_ttm[k]

    return (
        rd_asset_5y, rd_amort_5y, da_wave_lag_3y, def_rev_chg_1y,
        cash_billings_ttm, cash_billings_yoy, wc_drag, bv_growth, midcycle_opm_5y,
    )


def _compute_causal_ticker_loops(d: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Compute all strictly causal per-ticker rolling/lagged series on a dataframe
    already sorted by ['ticker', 'entry_dt', 'filed_dt', 'end_dt', '_orig_pos'].
    """
    n = len(d)
    tks = d["ticker"].to_numpy()
    end_days = pd.to_datetime(d["end_dt"]).to_numpy(dtype="datetime64[D]").astype(np.int64)

    rd_raw = _safe_arr(d, "rd_ttm")
    rd_valid = np.isfinite(rd_raw) & (rd_raw >= 0)
    rd_pos = np.where(rd_valid, rd_raw, np.nan)

    capex_raw = _safe_arr(d, "capex_ttm")
    cap_valid = np.isfinite(capex_raw) & (capex_raw >= 0)
    da_raw = _safe_arr(d, "da_ttm")
    da_valid = np.isfinite(da_raw) & (da_raw > 0)
    cap_da_valid = cap_valid & da_valid

    opm_use = _safe_arr(d, "opm_use")
    opm_ttm = _safe_arr(d, "opm_ttm")
    opinc_ttm = _safe_arr(d, "opinc_ttm")
    rev_ttm = _safe_arr(d, "rev_ttm")

    def_rev = _safe_arr(d, "deferred_rev")
    def_valid = np.isfinite(def_rev)

    ar_eff = np.where(np.isfinite(_safe_arr(d, "ar")), _safe_arr(d, "ar"), _safe_arr(d, "ar_xbrl"))
    ap_arr = _safe_arr(d, "ap")
    inv_arr = _safe_arr(d, "inventory")
    inv_0 = np.where(np.isfinite(inv_arr), inv_arr, 0.0)
    nwc = np.where(np.isfinite(ar_eff) & np.isfinite(ap_arr), ar_eff + inv_0 - ap_arr, np.nan)
    nwc_valid = np.isfinite(nwc)

    eq_arr = _safe_arr(d, "equity")
    sh_arr = _safe_arr(d, "shares_split_adj_2026")
    mc_arr = _safe_arr(d, "mcap_pit_clean")
    ad_arr = _safe_arr(d, "ad_close")

    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return {k: empty for k in (
            "rd_asset_5y", "rd_amort_5y", "da_wave_lag_3y", "deferred_rev_yoy_dollar_chg",
            "cash_billings_ttm", "cash_billings_yoy", "working_cap_drag", "bv_growth", "midcycle_opm_5y",
        )}
    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    change[1:] = tks[1:] != tks[:-1]
    grp_starts = np.flatnonzero(change).astype(np.int64)
    grp_ends = np.empty_like(grp_starts)
    grp_ends[:-1] = grp_starts[1:]
    grp_ends[-1] = n

    (
        rd_asset_5y, rd_amort_5y, da_wave_lag_3y, def_rev_chg_1y,
        cash_billings_ttm, cash_billings_yoy, wc_drag, bv_growth, midcycle_opm_5y,
    ) = _causal_loops_kernel(
        grp_starts, grp_ends, end_days, rd_valid, rd_pos,
        cap_da_valid, capex_raw, da_raw, opm_use, opm_ttm, opinc_ttm, rev_ttm,
        def_valid, def_rev, nwc_valid, nwc, eq_arr, sh_arr, mc_arr, ad_arr,
    )
    return {
        "rd_asset_5y": rd_asset_5y,
        "rd_amort_5y": rd_amort_5y,
        "da_wave_lag_3y": da_wave_lag_3y,
        "deferred_rev_yoy_dollar_chg": def_rev_chg_1y,
        "cash_billings_ttm": cash_billings_ttm,
        "cash_billings_yoy": cash_billings_yoy,
        "working_cap_drag": wc_drag,
        "bv_growth": bv_growth,
        "midcycle_opm_5y": midcycle_opm_5y,
    }


def normalize_financials_pit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pure, strictly PIT, zero-lookahead Financial Normalization Layer.

    Inputs: DataFrame matching master panel schema (with optional pre-merged Step 1 SEC extra tags;
            if SEC extra tags are absent and `_cache/sec_extra_accounting_tags_pit.parquet` exists,
            left-joins PIT tags cleanly on ['ticker', 'end_dt', 'filed_dt']).
    Returns: Copy of df preserving original index and row order with all normalized economic metrics added.
    """
    d = df.copy()
    orig_index = d.index
    d["_orig_pos"] = np.arange(len(d), dtype=np.int64)

    # Optional automatic PIT tag attachment when caller passes raw master slice
    if "da_ttm" not in d.columns and DEFAULT_SEC_TAGS_PARQUET.exists():
        t_df = pd.read_parquet(DEFAULT_SEC_TAGS_PARQUET, columns=["ticker", "end_dt", "filed_dt"] + SEC_EXTRA_COLS)
        t_dedup = t_df.drop_duplicates(["ticker", "end_dt", "filed_dt"], keep="last")
        d = d.merge(
            t_dedup[["ticker", "end_dt", "filed_dt"] + SEC_EXTRA_COLS],
            on=["ticker", "end_dt", "filed_dt"],
            how="left",
            validate="many_to_one",
        )

    # Sort strictly causally: ticker -> entry_dt -> filed_dt -> end_dt -> _orig_pos
    d = d.sort_values(["ticker", "entry_dt", "filed_dt", "end_dt", "_orig_pos"]).reset_index(drop=True)
    new_cols: Dict[str, object] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        causal = _compute_causal_ticker_loops(d)
        sub16 = d["sub16_unrestricted"].astype(str) if "sub16_unrestricted" in d.columns else pd.Series("", index=d.index)
        is_fin = (sub16 == FIN_REIT_SECTOR).to_numpy(bool)
        new_cols["is_fin_reit_sector"] = is_fin

        rev = _safe_arr(d, "rev_ttm")
        opinc = _safe_arr(d, "opinc_ttm")
        ni = _safe_arr(d, "ni_ttm")
        rd = _safe_arr(d, "rd_ttm")
        sbc = _safe_arr(d, "sbc_ttm")
        ocf = _safe_arr(d, "ocf_ttm")
        capex = _safe_arr(d, "capex_ttm")
        fcf_orig = _safe_arr(d, "fcf_ttm")
        ic = _safe_arr(d, "invested_cap")
        debt_a = _safe_arr(d, "total_debt")
        cash_a = _safe_arr(d, "cash")
        roic_orig = _safe_arr(d, "roic_ttm")
        roe_orig = _safe_arr(d, "roe_ttm")
        assets = _safe_arr(d, "assets")
        equity = _safe_arr(d, "equity")
        ic_floor = np.where((assets > 0) & np.isfinite(assets), 0.05 * assets, 1e5)
        ic_eff = np.where(
            np.isfinite(ic) & (ic > 0),
            ic,
            np.where(
                (assets > 0) & np.isfinite(equity),
                np.maximum(np.maximum(equity, 0.0) + np.where(np.isfinite(debt_a), debt_a, 0.0) - np.where(np.isfinite(cash_a), cash_a, 0.0), ic_floor),
                np.nan,
            ),
        )
        mc = _safe_arr(d, "mcap_pit_clean")
        ev = _safe_arr(d, "ev_pit_clean")
        pe = _safe_arr(d, "pe_clean")
        da = _safe_arr(d, "da_ttm")
        gw = _safe_arr(d, "goodwill")
        intang = _safe_arr(d, "intangibles_net")
        rev_yoy = _safe_arr(d, "rev_yoy_ttm")
        gm_exp = _safe_arr(d, "gm_expansion_1y")
        roic_tr = _safe_arr(d, "roic_trend_1y")

        # ── Financial Sector Routing (`16_银行保险资管与REITs`) ──────────────────────────
        roe_clean = np.where(np.isfinite(roe_orig), roe_orig, np.where((equity > 0) & np.isfinite(ni), ni / equity, np.nan))
        pb_clean = np.where((mc > 0) & (equity > 0), np.clip(mc / equity, 0.0, 50.0), np.nan)
        new_cols["roe_ttm_clean"] = roe_clean
        new_cols["bv_growth"] = causal["bv_growth"]
        new_cols["pb_clean"] = pb_clean

        # ── 1) R&D Capitalization (5Y Straight-Line Amortization) ───────────────────────
        has_rd = np.isfinite(rd) & (rd > 0)
        rd_asset = np.where(has_rd, causal["rd_asset_5y"], 0.0)
        rd_amort = np.where(has_rd, causal["rd_amort_5y"], 0.0)
        econ_ebit = np.where(np.isfinite(opinc), opinc + np.where(has_rd, rd, 0.0) - rd_amort, np.nan)
        econ_ic = np.where(np.isfinite(ic_eff) & (ic_eff > 0), np.maximum(ic_eff + rd_asset, ic_floor), np.nan)
        econ_roic = np.where(np.isfinite(econ_ebit) & (econ_ic > 0), (econ_ebit * 0.79) / econ_ic, np.nan)
        econ_opm = np.where((rev > 1e5) & np.isfinite(econ_ebit), np.clip(econ_ebit / rev, -5.0, 1.5), np.nan)

        econ_roic_nonfin = np.where(is_fin, np.nan, econ_roic)
        new_cols["rd_asset_5y"] = np.where(is_fin, np.nan, np.where(has_rd, rd_asset, 0.0))
        new_cols["rd_amort_5y"] = np.where(is_fin, np.nan, np.where(has_rd, rd_amort, 0.0))
        new_cols["econ_ebit_ttm"] = np.where(is_fin, np.nan, econ_ebit)
        new_cols["econ_ic"] = np.where(is_fin, np.nan, econ_ic)
        new_cols["econ_roic_ttm"] = econ_roic_nonfin
        new_cols["econ_opm_ttm"] = np.where(is_fin, np.nan, econ_opm)

        # ── 2) SBC Real Cash & Real Earnings Adjustment ────────────────────────────────
        cap_clean = np.where(np.isfinite(capex) & (capex >= 0), capex, np.nan)
        fcf_std = np.where(np.isfinite(ocf) & np.isfinite(cap_clean), ocf - cap_clean, fcf_orig)
        sbc_clean = np.where(np.isfinite(sbc) & (sbc >= 0), sbc, np.nan)
        sbc_fill0 = np.where(np.isfinite(sbc_clean), sbc_clean, 0.0)

        real_fcf_strict = np.where(np.isfinite(fcf_std) & np.isfinite(sbc_clean), fcf_std - sbc_clean, np.nan)
        real_fcf_fill0 = np.where(np.isfinite(fcf_std), fcf_std - sbc_fill0, np.nan)
        sbc_to_ocf = np.where((ocf > 0) & np.isfinite(sbc_clean), np.clip(sbc_clean / ocf, 0.0, 5.0), np.nan)
        new_cols["real_fcf_ttm"] = real_fcf_strict
        new_cols["real_fcf_ttm_fill0"] = real_fcf_fill0
        new_cols["real_fcf_yield_norm"] = np.where((mc > 0) & np.isfinite(real_fcf_strict), np.clip(real_fcf_strict / mc, -0.5, 0.5), np.nan)
        new_cols["real_fcf_yield_fill0"] = np.where((mc > 0) & np.isfinite(real_fcf_fill0), np.clip(real_fcf_fill0 / mc, -0.5, 0.5), np.nan)
        new_cols["sbc_to_ocf"] = sbc_to_ocf
        new_cols["sbc_distortion_flag"] = ((np.isfinite(sbc_to_ocf) & (sbc_to_ocf > 0.25)) | ((ocf <= 0) & (sbc_clean > 0)))

        # ── 3) Maintenance vs Growth CapEx, Owner Earnings & D&A Wave Lag ──────────────
        da_clean = np.where(np.isfinite(da) & (da >= 0), da, np.nan)
        has_da = np.isfinite(da_clean) & (~is_fin)
        maint_capex = np.where(
            is_fin,
            np.nan,
            np.where(np.isfinite(cap_clean), np.where(np.isfinite(da_clean), np.minimum(cap_clean, da_clean), cap_clean), np.nan),
        )
        growth_capex = np.where(np.isfinite(cap_clean) & np.isfinite(maint_capex), np.maximum(cap_clean - maint_capex, 0.0), np.nan)
        owner_earn = np.where(
            (~is_fin) & np.isfinite(ocf) & np.isfinite(maint_capex),
            ocf - sbc_fill0 - maint_capex,
            np.nan,
        )
        owner_earn_strict = np.where(
            (~is_fin) & np.isfinite(ocf) & np.isfinite(maint_capex) & np.isfinite(sbc_clean),
            ocf - sbc_clean - maint_capex,
            np.nan,
        )
        cap_to_da = np.where((~is_fin) & np.isfinite(cap_clean) & (da_clean > 0), np.clip(cap_clean / da_clean, 0.0, 20.0), np.nan)

        new_cols["has_da_ttm"] = has_da
        new_cols["maint_capex_ttm"] = maint_capex
        new_cols["growth_capex_ttm"] = growth_capex
        new_cols["owner_earnings_ttm"] = owner_earn
        new_cols["owner_earnings_strict"] = owner_earn_strict
        new_cols["owner_earnings_margin"] = np.where((rev > 1e5) & np.isfinite(owner_earn), np.clip(owner_earn / rev, -5.0, 1.0), np.nan)
        new_cols["owner_earnings_yield"] = np.where((ev > 0) & np.isfinite(owner_earn), np.clip(owner_earn / ev, -0.5, 0.5), np.nan)
        new_cols["owner_earnings_mcap_yield"] = np.where((mc > 0) & np.isfinite(owner_earn), np.clip(owner_earn / mc, -0.5, 0.5), np.nan)
        new_cols["capex_to_da"] = cap_to_da
        new_cols["da_wave_lag_3y"] = np.where(is_fin, np.nan, causal["da_wave_lag_3y"])

        # Productive vs Destructive CapEx Split
        new_cols["capex_regime"] = np.select(
            [
                is_fin | (~np.isfinite(cap_to_da)),
                (cap_to_da >= 1.5) & (econ_roic_nonfin >= 0.15) & (np.nan_to_num(gm_exp, 0.0) >= -0.02),
                (cap_to_da >= 1.5) & ((econ_roic_nonfin < 0.08) | ((econ_roic_nonfin < 0.12) & (np.nan_to_num(roic_tr, 0.0) < -0.03) & (np.nan_to_num(gm_exp, 0.0) < 0.0))),
                (cap_to_da >= 1.5),
                (cap_to_da < 1.5) & (econ_roic_nonfin >= 0.10),
            ],
            ["NON_APPLICABLE", "PRODUCTIVE_GROWTH", "DESTRUCTIVE_CAPEX", "MODERATE_ROIC_EXPANSION", "DISCIPLINED_MAINT"],
            default="LOW_ROIC_MAINT",
        )

        # ── 4) Goodwill & Tangible Operating ROIC Split ────────────────────────────────
        gw_clean = np.where(np.isfinite(gw) & (gw >= 0), gw, np.nan)
        tangible_ic = np.where(
            is_fin | (~np.isfinite(ic_eff)) | (ic_eff <= 0),
            np.nan,
            np.where(np.isfinite(gw_clean), np.maximum(ic_eff - gw_clean, ic_floor), ic_eff),
        )
        roic_ex_gw = np.where(np.isfinite(opinc) & (tangible_ic > 0), (opinc * 0.79) / tangible_ic, np.nan)
        roic_ex_gw_strict = np.where(np.isfinite(gw_clean) & (gw_clean > 0), roic_ex_gw, np.nan)
        econ_roic_ex_gw = np.where(np.isfinite(econ_ebit) & (tangible_ic > 0), (econ_ebit * 0.79) / (tangible_ic + rd_asset), np.nan)

        new_cols["tangible_ic"] = tangible_ic
        new_cols["roic_ex_goodwill"] = roic_ex_gw
        new_cols["roic_ex_goodwill_strict"] = roic_ex_gw_strict
        new_cols["econ_roic_ex_goodwill"] = np.where(is_fin, np.nan, econ_roic_ex_gw)
        new_cols["goodwill_to_assets"] = np.where((assets > 0) & np.isfinite(gw_clean), np.clip(gw_clean / assets, 0.0, 1.0), np.nan)
        new_cols["intangibles_to_assets"] = np.where((assets > 0) & np.isfinite(intang) & (intang >= 0), np.clip(intang / assets, 0.0, 1.0), np.nan)
        new_cols["goodwill_roic_gap"] = np.where(np.isfinite(roic_ex_gw) & np.isfinite(roic_orig), roic_ex_gw - roic_orig, np.nan)

        # ── 5) Cash Billings, Sloan Accruals & Working Capital Drag ────────────────────
        new_cols["deferred_rev_yoy_dollar_chg"] = causal["deferred_rev_yoy_dollar_chg"]
        new_cols["cash_billings_ttm"] = causal["cash_billings_ttm"]
        new_cols["cash_billings_yoy"] = causal["cash_billings_yoy"]
        new_cols["billings_minus_rev_yoy"] = np.where(
            np.isfinite(causal["cash_billings_yoy"]) & np.isfinite(rev_yoy),
            causal["cash_billings_yoy"] - rev_yoy,
            np.nan,
        )
        new_cols["sloan_accruals"] = np.where(
            (~is_fin) & (assets > 0) & np.isfinite(ni) & np.isfinite(ocf),
            np.clip((ni - ocf) / assets, -1.0, 1.0),
            np.nan,
        )
        new_cols["real_fcf_to_ni"] = np.where((ni > 1e5) & np.isfinite(real_fcf_fill0), np.clip(real_fcf_fill0 / ni, -3.0, 5.0), np.nan)
        new_cols["working_cap_drag"] = np.where(is_fin, np.nan, causal["working_cap_drag"])

        # ── 6) Through-Cycle Normalized Mid-Cycle Earnings ─────────────────────────────
        mc_opm = causal["midcycle_opm_5y"]
        mc_ebit = np.where((~is_fin) & np.isfinite(mc_opm) & np.isfinite(rev), mc_opm * rev, np.nan)
        mc_ey = np.where((ev > 0) & np.isfinite(mc_ebit), np.clip(mc_ebit / ev, -0.5, 0.5), np.nan)
        ev_mc_ebit = np.where((ev > 0) & (mc_ebit > 1e5), np.clip(ev / mc_ebit, 0.0, 200.0), np.nan)
        cur_ey = np.where((~is_fin) & (ev > 0) & np.isfinite(opinc), np.clip(opinc / ev, -0.5, 0.5), np.nan)

        new_cols["midcycle_opm_5y"] = np.where(is_fin, np.nan, mc_opm)
        new_cols["midcycle_ebit"] = mc_ebit
        new_cols["midcycle_ey"] = mc_ey
        new_cols["ev_to_midcycle_ebit"] = ev_mc_ebit
        new_cols["earnings_yield_pe"] = np.where((pe > 0) & np.isfinite(pe), 1.0 / pe, np.nan)
        new_cols["ebit_yield_clean"] = cur_ey
        new_cols["midcycle_vs_current_ey"] = np.where(np.isfinite(mc_ey) & np.isfinite(cur_ey), mc_ey - cur_ey, np.nan)

    overlap = [c for c in new_cols if c in d.columns]
    if overlap:
        d = d.drop(columns=overlap)
    d = pd.concat([d, pd.DataFrame(new_cols, index=d.index)], axis=1)

    # Restore exact input row order and original DataFrame index
    d = d.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)
    d.index = orig_index
    return d


if __name__ == "__main__":
    df_in = load_master_with_sec_tags()
    df_out = normalize_financials_pit(df_in)
    print(f"Normalized panel: {df_out.shape}, preserved index: {(df_out.index == df_in.index).all()}")

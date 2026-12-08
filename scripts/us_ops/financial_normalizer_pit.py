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
) -> pd.DataFrame:
    """Load 30Y master panel and attach strictly PIT Step 1 SEC extra accounting tags."""
    mp = master_path or DEFAULT_MASTER_PARQUET
    sp = sec_tags_path or DEFAULT_SEC_TAGS_PARQUET
    m = pd.read_parquet(mp)
    t = pd.read_parquet(sp)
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

    # Output arrays
    rd_asset_5y = np.full(n, np.nan)
    rd_amort_5y = np.full(n, np.nan)
    da_wave_lag_3y = np.full(n, np.nan)
    def_rev_chg_1y = np.full(n, np.nan)
    cash_billings_ttm = np.full(n, np.nan)
    cash_billings_yoy = np.full(n, np.nan)
    wc_drag = np.full(n, np.nan)
    bv_growth = np.full(n, np.nan)
    midcycle_opm_5y = np.full(n, np.nan)

    i = 0
    while i < n:
        tk = tks[i]
        j = i + 1
        while j < n and tks[j] == tk:
            j += 1

        # Pre-clean shares per ticker causally against 1000x unit glitches (same logic as 01_build)
        sh_clean = np.full(j - i, np.nan)
        prior_sh: List[float] = []
        for k in range(i, j):
            s_v = sh_arr[k]
            if not (np.isfinite(s_v) and s_v > 0):
                continue
            imp_s = (mc_arr[k] / ad_arr[k]) if (np.isfinite(mc_arr[k]) and mc_arr[k] > 0 and np.isfinite(ad_arr[k]) and ad_arr[k] > 0) else np.nan
            ok = True
            if np.isfinite(imp_s) and (s_v / imp_s > 4.0 or s_v / imp_s < 0.25):
                ok = False
            elif prior_sh:
                med_s = float(np.median(prior_sh[-8:]))
                if s_v / med_s > 5.0 or s_v / med_s < 0.20:
                    ok = False
            if ok:
                sh_clean[k - i] = s_v
                prior_sh.append(s_v)

        bvps = np.where(np.isfinite(eq_arr[i:j]) & (eq_arr[i:j] > 0) & np.isfinite(sh_clean) & (sh_clean > 0), eq_arr[i:j] / sh_clean, np.nan)
        bvps_valid = np.isfinite(bvps)
        eq_valid = np.isfinite(eq_arr[i:j]) & (eq_arr[i:j] > 0)

        for k in range(i, j):
            cur_d = end_days[k]

            # 1) R&D 5Y Straight-Line Amortization (stock-flow consistent: Asset_t - Asset_{t-1} = R_0 - Amort_t)
            if rd_valid[k]:
                cohorts = [rd_pos[k]]
                for y in (1, 2, 3, 4):
                    p = _find_annual_lag_idx(end_days, rd_valid, i, k, 365.25 * y, tol=65.0)
                    cohorts.append(rd_pos[p] if p >= 0 else np.nan)
                earliest_r = next((c for c in reversed(cohorts) if np.isfinite(c)), cohorts[0])
                filled = [c if np.isfinite(c) else earliest_r for c in cohorts]
                rd_amort_5y[k] = 0.20 * (filled[0] + filled[1] + filled[2] + filled[3] + filled[4])
                rd_asset_5y[k] = 0.80 * filled[0] + 0.60 * filled[1] + 0.40 * filled[2] + 0.20 * filled[3]

            # 2) 3Y D&A Wave Lag: sum_3y(CapEx) / sum_3y(D&A) using annual non-overlapping cohorts [0Y, 1Y, 2Y]
            if cap_da_valid[k]:
                c_list = [capex_raw[k]]
                d_list = [da_raw[k]]
                for y in (1, 2):
                    p = _find_annual_lag_idx(end_days, cap_da_valid, i, k, 365.25 * y, tol=65.0)
                    if p >= 0:
                        c_list.append(capex_raw[p])
                        d_list.append(da_raw[p])
                if len(c_list) >= 2:
                    d_sum = float(sum(d_list))
                    if d_sum > 0:
                        da_wave_lag_3y[k] = float(np.clip(sum(c_list) / d_sum, 0.0, 20.0))

            # 3) Cash Billings (rev_ttm + 1Y dollar change in deferred_rev) & YoY
            if def_valid[k] and np.isfinite(rev_ttm[k]):
                p_def = _find_annual_lag_idx(end_days, def_valid, i, k, 365.25, tol=65.0)
                if p_def >= 0:
                    d_chg = def_rev[k] - def_rev[p_def]
                    def_rev_chg_1y[k] = d_chg
                    cb_cur = rev_ttm[k] + d_chg
                    cash_billings_ttm[k] = cb_cur
                    # Find prior year cash_billings_ttm
                    p_cb = _find_annual_lag_idx(end_days, np.isfinite(cash_billings_ttm), i, k, 365.25, tol=65.0)
                    if p_cb >= 0 and cash_billings_ttm[p_cb] > 1e5:
                        cash_billings_yoy[k] = float(np.clip(cb_cur / cash_billings_ttm[p_cb] - 1.0, -0.95, 5.0))

            # 4) Working capital drag = (NWC_t - NWC_{t-1y}) / rev_ttm
            if nwc_valid[k] and np.isfinite(rev_ttm[k]) and rev_ttm[k] > 1e5:
                p_nwc = _find_annual_lag_idx(end_days, nwc_valid, i, k, 365.25, tol=65.0)
                if p_nwc >= 0:
                    wc_drag[k] = float(np.clip((nwc[k] - nwc[p_nwc]) / rev_ttm[k], -1.0, 1.0))

            # 5) Book Value Growth (BVPS 1Y YoY preferred, equity 1Y YoY fallback)
            rel_k = k - i
            if bvps_valid[rel_k]:
                # Search prior index in [i, k)
                lo = cur_d - 365.25 - 65.0
                hi = cur_d - 365.25 + 65.0
                best_p = -1
                best_dist = 1e9
                for p in range(k - 1, i - 1, -1):
                    dp = end_days[p]
                    if dp < lo:
                        break
                    if dp <= hi and bvps_valid[p - i]:
                        dist = abs((cur_d - dp) - 365.25)
                        if dist < best_dist:
                            best_dist = dist
                            best_p = p
                if best_p >= 0 and bvps[best_p - i] > 0:
                    bv_growth[k] = float(np.clip(bvps[rel_k] / bvps[best_p - i] - 1.0, -0.95, 5.0))
            if not np.isfinite(bv_growth[k]) and eq_valid[rel_k]:
                lo = cur_d - 365.25 - 65.0
                hi = cur_d - 365.25 + 65.0
                best_p = -1
                best_dist = 1e9
                for p in range(k - 1, i - 1, -1):
                    dp = end_days[p]
                    if dp < lo:
                        break
                    if dp <= hi and eq_valid[p - i]:
                        dist = abs((cur_d - dp) - 365.25)
                        if dist < best_dist:
                            best_dist = dist
                            best_p = p
                if best_p >= 0 and eq_arr[best_p] > 0:
                    bv_growth[k] = float(np.clip(eq_arr[k] / eq_arr[best_p] - 1.0, -0.95, 5.0))

            # 6) Causal 5Y median OPM (using opm_use, fallback opm_ttm; full 5Y window preferred, else available history)
            ed_hist = end_days[i : k + 1]
            opm_hist = opm_use[i : k + 1]
            m_win = (ed_hist >= cur_d - 1860) & (ed_hist <= cur_d) & np.isfinite(opm_hist)
            if m_win.sum() >= 3 and (cur_d - int(np.min(ed_hist[m_win]))) >= 500:
                midcycle_opm_5y[k] = float(np.median(opm_hist[m_win]))
            elif m_win.any():
                midcycle_opm_5y[k] = float(np.median(opm_hist[m_win]))
            else:
                m_all = (ed_hist <= cur_d) & np.isfinite(opm_hist)
                if m_all.any():
                    midcycle_opm_5y[k] = float(np.median(opm_hist[m_all]))
                elif np.isfinite(opm_ttm[k]):
                    midcycle_opm_5y[k] = opm_ttm[k]
                elif np.isfinite(opinc_ttm[k]) and np.isfinite(rev_ttm[k]) and rev_ttm[k] > 1e5:
                    midcycle_opm_5y[k] = opinc_ttm[k] / rev_ttm[k]

        i = j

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
        t_df = pd.read_parquet(DEFAULT_SEC_TAGS_PARQUET)
        t_dedup = t_df.drop_duplicates(["ticker", "end_dt", "filed_dt"], keep="last")
        d = d.merge(
            t_dedup[["ticker", "end_dt", "filed_dt"] + SEC_EXTRA_COLS],
            on=["ticker", "end_dt", "filed_dt"],
            how="left",
            validate="many_to_one",
        )

    # Sort strictly causally: ticker -> entry_dt -> filed_dt -> end_dt -> _orig_pos
    d = d.sort_values(["ticker", "entry_dt", "filed_dt", "end_dt", "_orig_pos"]).reset_index(drop=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        causal = _compute_causal_ticker_loops(d)
        sub16 = d["sub16_unrestricted"].astype(str) if "sub16_unrestricted" in d.columns else pd.Series("", index=d.index)
        is_fin = (sub16 == FIN_REIT_SECTOR).to_numpy(bool)
        d["is_fin_reit_sector"] = is_fin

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
        d["roe_ttm_clean"] = roe_clean
        d["bv_growth"] = causal["bv_growth"]
        d["pb_clean"] = pb_clean

        # ── 1) R&D Capitalization (5Y Straight-Line Amortization) ───────────────────────
        has_rd = np.isfinite(rd) & (rd > 0)
        rd_asset = np.where(has_rd, causal["rd_asset_5y"], 0.0)
        rd_amort = np.where(has_rd, causal["rd_amort_5y"], 0.0)
        econ_ebit = np.where(np.isfinite(opinc), opinc + np.where(has_rd, rd, 0.0) - rd_amort, np.nan)
        econ_ic = np.where(np.isfinite(ic_eff) & (ic_eff > 0), np.maximum(ic_eff + rd_asset, ic_floor), np.nan)
        econ_roic = np.where(np.isfinite(econ_ebit) & (econ_ic > 0), (econ_ebit * 0.79) / econ_ic, np.nan)
        econ_opm = np.where((rev > 1e5) & np.isfinite(econ_ebit), np.clip(econ_ebit / rev, -5.0, 1.5), np.nan)

        d["rd_asset_5y"] = np.where(is_fin, np.nan, np.where(has_rd, rd_asset, 0.0))
        d["rd_amort_5y"] = np.where(is_fin, np.nan, np.where(has_rd, rd_amort, 0.0))
        d["econ_ebit_ttm"] = np.where(is_fin, np.nan, econ_ebit)
        d["econ_ic"] = np.where(is_fin, np.nan, econ_ic)
        d["econ_roic_ttm"] = np.where(is_fin, np.nan, econ_roic)
        d["econ_opm_ttm"] = np.where(is_fin, np.nan, econ_opm)

        # ── 2) SBC Real Cash & Real Earnings Adjustment ────────────────────────────────
        cap_clean = np.where(np.isfinite(capex) & (capex >= 0), capex, np.nan)
        fcf_std = np.where(np.isfinite(ocf) & np.isfinite(cap_clean), ocf - cap_clean, fcf_orig)
        sbc_clean = np.where(np.isfinite(sbc) & (sbc >= 0), sbc, np.nan)
        sbc_fill0 = np.where(np.isfinite(sbc_clean), sbc_clean, 0.0)

        real_fcf_strict = np.where(np.isfinite(fcf_std) & np.isfinite(sbc_clean), fcf_std - sbc_clean, np.nan)
        real_fcf_fill0 = np.where(np.isfinite(fcf_std), fcf_std - sbc_fill0, np.nan)
        d["real_fcf_ttm"] = real_fcf_strict
        d["real_fcf_ttm_fill0"] = real_fcf_fill0
        d["real_fcf_yield_norm"] = np.where((mc > 0) & np.isfinite(real_fcf_strict), np.clip(real_fcf_strict / mc, -0.5, 0.5), np.nan)
        d["real_fcf_yield_fill0"] = np.where((mc > 0) & np.isfinite(real_fcf_fill0), np.clip(real_fcf_fill0 / mc, -0.5, 0.5), np.nan)
        d["sbc_to_ocf"] = np.where((ocf > 0) & np.isfinite(sbc_clean), np.clip(sbc_clean / ocf, 0.0, 5.0), np.nan)
        d["sbc_distortion_flag"] = ((d["sbc_to_ocf"] > 0.25) | ((ocf <= 0) & (sbc_clean > 0))).fillna(False)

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

        d["has_da_ttm"] = has_da
        d["maint_capex_ttm"] = maint_capex
        d["growth_capex_ttm"] = growth_capex
        d["owner_earnings_ttm"] = owner_earn
        d["owner_earnings_strict"] = owner_earn_strict
        d["owner_earnings_margin"] = np.where((rev > 1e5) & np.isfinite(owner_earn), np.clip(owner_earn / rev, -5.0, 1.0), np.nan)
        d["owner_earnings_yield"] = np.where((ev > 0) & np.isfinite(owner_earn), np.clip(owner_earn / ev, -0.5, 0.5), np.nan)
        d["owner_earnings_mcap_yield"] = np.where((mc > 0) & np.isfinite(owner_earn), np.clip(owner_earn / mc, -0.5, 0.5), np.nan)
        d["capex_to_da"] = cap_to_da
        d["da_wave_lag_3y"] = np.where(is_fin, np.nan, causal["da_wave_lag_3y"])

        # Productive vs Destructive CapEx Split
        econ_roic_nonfin = d["econ_roic_ttm"].to_numpy(float)
        d["capex_regime"] = np.select(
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

        d["tangible_ic"] = tangible_ic
        d["roic_ex_goodwill"] = roic_ex_gw
        d["roic_ex_goodwill_strict"] = roic_ex_gw_strict
        d["econ_roic_ex_goodwill"] = np.where(is_fin, np.nan, econ_roic_ex_gw)
        d["goodwill_to_assets"] = np.where((assets > 0) & np.isfinite(gw_clean), np.clip(gw_clean / assets, 0.0, 1.0), np.nan)
        d["intangibles_to_assets"] = np.where((assets > 0) & np.isfinite(intang) & (intang >= 0), np.clip(intang / assets, 0.0, 1.0), np.nan)
        d["goodwill_roic_gap"] = np.where(np.isfinite(roic_ex_gw) & np.isfinite(roic_orig), roic_ex_gw - roic_orig, np.nan)

        # ── 5) Cash Billings, Sloan Accruals & Working Capital Drag ────────────────────
        d["deferred_rev_yoy_dollar_chg"] = causal["deferred_rev_yoy_dollar_chg"]
        d["cash_billings_ttm"] = causal["cash_billings_ttm"]
        d["cash_billings_yoy"] = causal["cash_billings_yoy"]
        d["billings_minus_rev_yoy"] = np.where(
            np.isfinite(causal["cash_billings_yoy"]) & np.isfinite(rev_yoy),
            causal["cash_billings_yoy"] - rev_yoy,
            np.nan,
        )
        d["sloan_accruals"] = np.where(
            (~is_fin) & (assets > 0) & np.isfinite(ni) & np.isfinite(ocf),
            np.clip((ni - ocf) / assets, -1.0, 1.0),
            np.nan,
        )
        d["real_fcf_to_ni"] = np.where((ni > 1e5) & np.isfinite(real_fcf_fill0), np.clip(real_fcf_fill0 / ni, -3.0, 5.0), np.nan)
        d["working_cap_drag"] = np.where(is_fin, np.nan, causal["working_cap_drag"])

        # ── 6) Through-Cycle Normalized Mid-Cycle Earnings ─────────────────────────────
        mc_opm = causal["midcycle_opm_5y"]
        mc_ebit = np.where((~is_fin) & np.isfinite(mc_opm) & np.isfinite(rev), mc_opm * rev, np.nan)
        mc_ey = np.where((ev > 0) & np.isfinite(mc_ebit), np.clip(mc_ebit / ev, -0.5, 0.5), np.nan)
        ev_mc_ebit = np.where((ev > 0) & (mc_ebit > 1e5), np.clip(ev / mc_ebit, 0.0, 200.0), np.nan)
        cur_ey = np.where((~is_fin) & (ev > 0) & np.isfinite(opinc), np.clip(opinc / ev, -0.5, 0.5), np.nan)

        d["midcycle_opm_5y"] = np.where(is_fin, np.nan, mc_opm)
        d["midcycle_ebit"] = mc_ebit
        d["midcycle_ey"] = mc_ey
        d["ev_to_midcycle_ebit"] = ev_mc_ebit
        d["earnings_yield_pe"] = np.where((pe > 0) & np.isfinite(pe), 1.0 / pe, np.nan)
        d["ebit_yield_clean"] = cur_ey
        d["midcycle_vs_current_ey"] = np.where(np.isfinite(mc_ey) & np.isfinite(cur_ey), mc_ey - cur_ey, np.nan)

    # Restore exact input row order and original DataFrame index
    d = d.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)
    d.index = orig_index
    return d


if __name__ == "__main__":
    df_in = load_master_with_sec_tags()
    df_out = normalize_financials_pit(df_in)
    print(f"Normalized panel: {df_out.shape}, preserved index: {(df_out.index == df_in.index).all()}")

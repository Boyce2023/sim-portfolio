#!/usr/bin/env python3
"""
Production V4_Core + V4_Discovery_Radar Engine (`buwen_v4_core_and_radar_engine.py`).

Two-Layer Buy-Side System:
  - Layer 1 (`V4_Core`): Equal {1, 1, 1, 1} 4-Pillar causal PIT score (22 _pwl sub-exprs <= 24),
    fixes all 4 Wave 11B bugs (strict coverage gate >=60% on XBRL P1/P4, clean 3Y organic growth
    priority, copy-safe np.nan_to_num with 0.0 re-score drift, AMZN OCF+OE runway exemption,
    and 10-K-only annual R&D fallback for VRT), integrates V4_B2_Bottleneck_DemPM in P4 p4_rfy,
    and attaches mandatory Side-Panel Watch Flags + research SSOT v2.1 verdicts.
  - Layer 2 (`V4_Discovery_Radar`): Independent Top-15 feeder to `research` across 3 buckets
    (NEVER mixed into V4_Core ranking).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OPS_DIR = Path(__file__).resolve().parent
HOT_DEPS = ROOT / "sim-portfolio/data/us_hot_deps"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

from financial_normalizer_pit import FIN_REIT_SECTOR, normalize_financials_pit  # noqa: E402

V4_CORE_WEIGHTS: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
PM_START_DT = pd.Timestamp("2002-05-28")
XBRL_START_DT = pd.Timestamp("2009-01-01")
S1_CONFIG: Dict[str, Any] = {
    "mode": "top_k", "top_k": 15, "min_score_entry": 60.0,
    "weight_fn": "pow", "power": 1.0, "floor": 60.0, "min_diff": 1.0, "cap": 0.15,
}
TECH_SEMI_BUCKETS = {
    "01_半导体与设备", "02_硬件通信与算力基建", "03_企业软件与网安", "04_互联网平台与数字媒体",
}
SEMI_HW_BUCKETS = {"01_半导体与设备", "02_硬件通信与算力基建"}
TECH_01_06_BUCKETS = TECH_SEMI_BUCKETS | {"05_创新药与生物制药", "06_医疗器械与生命科学工具"}
BOTTLENECK_BUCKETS = TECH_SEMI_BUCKETS | {"08_航空航天与国防军工", "09_电网电气暖通与机电"}
PHYS_CYC_BUCKETS = {
    "08_航空航天与国防军工", "09_电网电气暖通与机电", "10_工业机械运输与分销",
    "13_油气管道与大宗材料", "14_公用事业与独立发电",
}
DUAL_CLASS_MAP = {"GOOGL": "GOOG", "BRK-A": "BRK-B", "FOX": "FOXA", "NWS": "NWSA"}
FOREIGN_XBRL_SET = {"TSM", "ASML", "NVO", "SAP", "ARM", "SE", "CP", "AEM", "B", "IAG", "SPOT", "NU", "RACE", "VIK"}
ETF_EXCLUDE = {"SPY", "QQQ", "IVV", "VOO", "IWM", "SPUU", "TQQQ", "SQQQ", "UPRO", "SSO", "QLD"}

MACRO_PIT_PATH = ROOT / "sim-portfolio/backtest/2026-11-09-us-earnings-macro-30y/data/macro_pit_daily_1990_2026.parquet"
MACRO_MONTHLY_PATH = HOT_DEPS / "macro_assets_monthly_1971_2026.parquet"
SEMI_PPI_PATH = ROOT / "sim-portfolio/data/us_price_db/macro/PCU334413334413.parquet"
RD_10K_FALLBACK_PATH = HOT_DEPS / "sec_rd_10k_fallback_pit.parquet"
SSOT_JSON_PATH = ROOT / "sim-portfolio/data/us_research_verdicts_ssot.json"
PM_SIGNALS_PATH = HOT_DEPS / "pm_causal_quarterly_signals_union5y10y.parquet"
PM_MODE_V4 = "union_5y10y_gt0_floor30_wt1pct"
_PM_UNION_CACHE: Dict[str, pd.DataFrame] = {}
F13_PERMANENT_PATH = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent/sec_13f_2009_2026_permanent.parquet"
ALL_DAILY_PATH = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"


def _pwl(arr: Any, xp: List[float], fp: List[float]) -> np.ndarray:
    """Contemporaneous piecewise-linear interpolation preserving NaNs."""
    x = np.asarray(arr, dtype=float)
    out = np.full(len(x), np.nan, dtype=float)
    ok = np.isfinite(x)
    if ok.any():
        out[ok] = np.interp(x[ok], xp, fp)
    return out


def _coalesce(arrs: List[Any]) -> np.ndarray:
    """Return elementwise first finite value across candidate arrays."""
    out = np.full(len(arrs[0]), np.nan, dtype=float)
    for a in arrs:
        aa = np.asarray(a, dtype=float)
        ok = (~np.isfinite(out)) & np.isfinite(aa)
        out[ok] = aa[ok]
    return out

from buwen_v3_4p_final_engine import (  # noqa: E402
    _add_causal_cycle_features,
    _clean_ttm_anomalies_causal,
    compute_causal_top200_flag,
    compute_cycle_status_panel,
    load_macro_ctx,
)


def _wres_pts_vec(n: int, pairs: List[Tuple[np.ndarray, float]], min_wt: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted rescaling for sub-scores on [0, wt] returning (rescaled_score, active_weight_sum)."""
    num, den = np.zeros(n, dtype=float), np.zeros(n, dtype=float)
    for arr, wt in pairs:
        ok = np.isfinite(arr)
        num[ok] += arr[ok]
        den[ok] += wt
    out = np.full(n, np.nan, dtype=float)
    ok = den >= min_wt
    out[ok] = np.clip((num[ok] / den[ok]) * 100.0, 0.0, 100.0)
    return out, np.round(den, 2)


def _safe_arr(df: pd.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
    """Return read-only float64 view/array without ever mutating caller DataFrame."""
    if col in df.columns:
        return df[col].to_numpy(dtype=float, copy=False)
    return np.full(len(df), fill, dtype=float)


def _apply_10k_rd_fallback_causal(d: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly PIT 10-K annual R&D fallback for XBRL rows missing quarterly rd_ttm (e.g. VRT)."""
    has_orig = d["rd_ttm"].notna() if "rd_ttm" in d.columns else pd.Series(False, index=d.index)
    if "rd_10k_pit" not in d.columns and RD_10K_FALLBACK_PATH.exists():
        fb = pd.read_parquet(RD_10K_FALLBACK_PATH, columns=["ticker", "end_dt", "filed_dt", "rd_10k_pit"])
        fb["end_dt"] = pd.to_datetime(fb["end_dt"]).dt.tz_localize(None)
        fb["filed_dt"] = pd.to_datetime(fb["filed_dt"]).dt.tz_localize(None)
        fb = fb.drop_duplicates(["ticker", "end_dt", "filed_dt"], keep="last")
        d = d.merge(fb[["ticker", "end_dt", "filed_dt", "rd_10k_pit"]], on=["ticker", "end_dt", "filed_dt"], how="left", validate="many_to_one")
    is_xbrl09 = (pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[ns]") >= np.datetime64(XBRL_START_DT)) & (d["source_era"].astype(str).to_numpy() == "xbrl_2009_2026")
    rd10k = _safe_arr(d, "rd_10k_pit")
    fill_m = is_xbrl09 & (~has_orig.to_numpy(bool)) & np.isfinite(rd10k)
    if fill_m.any():
        d.loc[fill_m, "rd_ttm"] = rd10k[fill_m]
        rev = _safe_arr(d, "rev_ttm")
        ok_r = fill_m & np.isfinite(rev) & (rev > 1e5)
        if ok_r.any():
            d.loc[ok_r, "rd_to_rev_ttm"] = np.clip(rd10k[ok_r] / rev[ok_r], 0.0, 5.0)
    d["rd_source_v4"] = np.where(has_orig.to_numpy(bool), "xbrl_4q", np.where(fill_m, "10k_annual_fallback", "missing"))
    return d



def _attach_pm_union5y10y_causal(d: pd.DataFrame, pm_path: Path = PM_SIGNALS_PATH) -> pd.DataFrame:
    """Attach strictly causal Union5Y10Y (wt>=1.0%) PM signals via backward merge_asof (<=150D)."""
    if not pm_path.exists():
        return d
    key = str(pm_path)
    pm_c = _PM_UNION_CACHE.get(key)
    if pm_c is None:
        pm_cols_raw = [
            "report_date", "entry_td", "ticker", "pm_win_n_holders", "pm_win_wtd_conviction",
            "pm_win_wtd_wt_increase_2q", "pm_win_n_new_or_add_2q", "pm_win_top5_count",
            "pm_win_holders_detail", "pm_win_add_2q_detail",
        ]
        pm_c = pd.read_parquet(pm_path, columns=pm_cols_raw)
        pm_c["pm_ticker"] = pm_c["ticker"].astype(str).replace(DUAL_CLASS_MAP)
        pm_c["pm_entry_td"] = pd.to_datetime(pm_c["entry_td"]).dt.tz_localize(None)
        pm_c["pm_report_date"] = pm_c["report_date"].astype(str)
        pm_c = pm_c.drop(columns=["entry_td", "ticker", "report_date"]).sort_values(["pm_entry_td", "pm_report_date"]).drop_duplicates(["pm_ticker", "pm_entry_td"], keep="last").sort_values("pm_entry_td").reset_index(drop=True)
        _PM_UNION_CACHE[key] = pm_c

    live_m = (d["pm_source_v4"].astype(str).to_numpy() == "union5y10y_live") if "pm_source_v4" in d.columns else np.zeros(len(d), dtype=bool)
    if live_m.all():
        return d
    base = pd.DataFrame({
        "_pos": np.arange(len(d), dtype=np.int64),
        "entry_dt": pd.to_datetime(d["entry_dt"]).dt.tz_localize(None),
        "_pm_tk": d["ticker"].astype(str).replace(DUAL_CLASS_MAP),
    }).sort_values("entry_dt")
    m = pd.merge_asof(
        base, pm_c, left_on="entry_dt", right_on="pm_entry_td",
        left_by="_pm_tk", right_by="pm_ticker", direction="backward", tolerance=pd.Timedelta("150D"),
    ).sort_values("_pos").reset_index(drop=True)
    assert int((m["pm_entry_td"] > m["entry_dt"]).fillna(False).sum()) == 0, "Union5Y10Y PM lookahead leak!"

    pm_cols = [
        "pm_entry_td", "pm_report_date", "pm_win_n_holders", "pm_win_wtd_conviction",
        "pm_win_wtd_wt_increase_2q", "pm_win_n_new_or_add_2q", "pm_win_top5_count",
        "pm_win_holders_detail", "pm_win_add_2q_detail",
    ]
    if not live_m.any():
        for c in pm_cols:
            d[c] = m[c].to_numpy()
        d["pm_source_v4"] = "union5y10y_pit"
    else:
        for c in pm_cols:
            if c not in d.columns:
                d[c] = m[c].to_numpy()
            else:
                orig_v = d[c].to_numpy()
                new_v = m[c].to_numpy()
                d[c] = np.where(live_m, orig_v, new_v)
        d["pm_source_v4"] = np.where(live_m, "union5y10y_live", "union5y10y_pit")
    return d


def prepare_v4_features(
    df: pd.DataFrame, macro_ctx: Optional[pd.DataFrame] = None, live_macro_asof: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Strictly causal V4_Core feature pipeline preserving caller index & row order."""
    m_ctx = macro_ctx if macro_ctx is not None else load_macro_ctx()
    d = df.copy()
    orig_index = d.index
    d["_v3_orig_pos"] = np.arange(len(d), dtype=np.int64)
    d["entry_dt"] = pd.to_datetime(d["entry_dt"]).dt.tz_localize(None)
    d["filed_dt"] = pd.to_datetime(d["filed_dt"]).dt.tz_localize(None)
    d["end_dt"] = pd.to_datetime(d["end_dt"]).dt.tz_localize(None)

    d = d.sort_values(["ticker", "entry_dt", "filed_dt", "end_dt", "_v3_orig_pos"]).reset_index(drop=True)
    d, fix_logs = _clean_ttm_anomalies_causal(d)
    d = _apply_10k_rd_fallback_causal(d)
    d = _attach_pm_union5y10y_causal(d)

    drop_norm = [c for c in (
        "is_fin_reit_sector", "roe_ttm_clean", "bv_growth", "pb_clean", "rd_asset_5y", "rd_amort_5y",
        "econ_ebit_ttm", "econ_ic", "econ_roic_ttm", "econ_opm_ttm", "real_fcf_ttm", "real_fcf_ttm_fill0",
        "real_fcf_yield_norm", "real_fcf_yield_fill0", "sbc_to_ocf", "sbc_distortion_flag", "has_da_ttm",
        "maint_capex_ttm", "growth_capex_ttm", "owner_earnings_ttm", "owner_earnings_strict", "owner_earnings_margin",
        "owner_earnings_yield", "owner_earnings_mcap_yield", "capex_to_da", "da_wave_lag_3y", "capex_regime",
        "tangible_ic", "roic_ex_goodwill", "roic_ex_goodwill_strict", "econ_roic_ex_goodwill", "goodwill_to_assets",
        "intangibles_to_assets", "goodwill_roic_gap", "deferred_rev_yoy_dollar_chg", "cash_billings_ttm",
        "cash_billings_yoy", "billings_minus_rev_yoy", "sloan_accruals", "real_fcf_to_ni", "working_cap_drag",
        "midcycle_opm_5y", "midcycle_ebit", "midcycle_ey", "ev_to_midcycle_ebit", "earnings_yield_pe",
        "ebit_yield_clean", "midcycle_vs_current_ey",
    ) if c in d.columns]
    if drop_norm:
        d = d.drop(columns=drop_norm)
    d = normalize_financials_pit(d)
    d = _add_causal_cycle_features(d, m_ctx, live_macro_asof=live_macro_asof)
    d["in_causal_top200"] = compute_causal_top200_flag(d, top_n=200, active_days=480)
    d = d.sort_values("_v3_orig_pos").drop(columns=["_v3_orig_pos"]).reset_index(drop=True)
    d.index = orig_index
    return d, fix_logs


def _compute_p1_p2_p3_p4_v4(d: pd.DataFrame) -> Dict[str, Any]:
    """Compute V4_Core 4 equal pillars (18 _pwl calls) with Bug A/B/C fixes + V4_B2 upgrade."""
    n = len(d)
    sec = d["sub16_unrestricted"].astype(str)
    is_tech = sec.isin(TECH_SEMI_BUCKETS).to_numpy(bool)
    is_semi = sec.isin(SEMI_HW_BUCKETS).to_numpy(bool)
    is_phys = sec.isin(PHYS_CYC_BUCKETS).to_numpy(bool)
    is_fin = (sec == FIN_REIT_SECTOR).to_numpy(bool)
    is_xbrl09 = (pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[ns]") >= np.datetime64(XBRL_START_DT)) & (d["source_era"].astype(str).to_numpy() == "xbrl_2009_2026")
    op_a = _safe_arr(d, "opinc_ttm") / np.where(_safe_arr(d, "assets") != 0, _safe_arr(d, "assets"), np.nan)

    # ── P1: Quality & Capital Allocation (5 _pwl; Bug A strict >=60 gate, Bug B clean organic growth) ──
    gpa_eff = np.where(is_fin, _coalesce([_safe_arr(d, "bv_growth") * 2.4 + 0.12, _safe_arr(d, "roe_ttm_clean") * 2.5]),
                       _coalesce([_safe_arr(d, "gp_to_assets"), op_a * 2.5]))
    p1_gpa = _pwl(gpa_eff, [0.06, 0.16, 0.28, 0.42, 0.60], [0.0, 7.0, 14.0, 19.0, 20.0])
    roic_core = np.where(
        is_fin, _coalesce([_safe_arr(d, "roe_ttm_clean") * 1.4, _safe_arr(d, "bv_growth") * 1.5]),
        np.where(is_tech, _coalesce([_safe_arr(d, "roic_3y_med"), _safe_arr(d, "roic_ttm")]),
                 _coalesce([_safe_arr(d, "roic_ex_goodwill") * 0.90, _safe_arr(d, "roic_3y_med"), _safe_arr(d, "roic_ttm"), _safe_arr(d, "opm_5y_min") * 1.8])),
    )
    r_min_s = np.where(is_fin, np.nan, _safe_arr(d, "roic_5y_min") * 1.40)
    roic_dur = np.where(np.isfinite(roic_core) & np.isfinite(r_min_s), 0.55 * roic_core + 0.45 * np.minimum(r_min_s, 0.45), _coalesce([roic_core, r_min_s]))
    p1_roic = _pwl(roic_dur, [0.0, 0.08, 0.15, 0.26, 0.42], [0.0, 9.0, 16.0, 20.0, 22.0])
    gms_raw = _coalesce([_safe_arr(d, "gm_5y_std_causal"), _safe_arr(d, "opm_5y_std") * 0.85])
    p1_gms = _pwl(np.where(is_phys | is_semi, gms_raw * 0.60, gms_raw), [0.005, 0.015, 0.030, 0.055, 0.095], [16.0, 14.5, 10.5, 5.0, 0.0])
    dil_eff = _coalesce([_safe_arr(d, "share_chg_3y_ann"), _safe_arr(d, "dilution_yoy_clean")])
    ty_arr = _safe_arr(d, "total_yield_clean")
    net_cap = np.where(np.isfinite(dil_eff) & np.isfinite(ty_arr), 0.40 * ty_arr - 0.60 * dil_eff, _coalesce([-dil_eff * 0.85, ty_arr * 0.85 - 0.015]))
    p1_cap = _pwl(net_cap, [-0.030, -0.005, 0.010, 0.030, 0.060], [0.0, 7.5, 12.5, 17.5, 20.0])
    ocr_raw = _safe_arr(d, "organic_compound_rate")
    ocr_pos = np.where(np.isfinite(ocr_raw) & (ocr_raw > 0.0), ocr_raw, np.nan)
    org_eff = _coalesce([_safe_arr(d, "rev_cagr_3y_pit"), _safe_arr(d, "rev_yoy_ttm"), ocr_pos])
    p1_org = _pwl(org_eff, [-0.02, 0.02, 0.06, 0.12, 0.20, 0.30], [0.0, 6.0, 12.0, 18.0, 21.0, 22.0])
    p1, den_p1 = _wres_pts_vec(n, [(p1_gpa, 20.0), (p1_roic, 22.0), (p1_gms, 16.0), (p1_cap, 20.0), (p1_org, 22.0)], np.where(is_xbrl09, 60.0, 20.0))

    # ── P2: Innovation, Moat & Organic Growth (5 _pwl; includes 10-K R&D fallback) ──
    p2_rd = _pwl(np.where(is_xbrl09, np.nan_to_num(_safe_arr(d, "rd_to_rev_ttm"), copy=True, nan=0.0), np.nan), [0.0, 0.01, 0.04, 0.08, 0.12, 0.16, 0.24, 0.35], [0.0, 3.0, 12.0, 21.0, 25.0, 25.0, 16.0, 8.0])
    p2_def = _pwl(np.where(is_xbrl09, np.nan_to_num(_safe_arr(d, "deferred_rev_yoy"), copy=True, nan=-0.20), np.nan), [-0.15, -0.02, 0.0, 0.05, 0.15, 0.35], [0.0, 2.0, 4.0, 9.0, 14.0, 15.0])
    p2_gm = _pwl(_coalesce([_safe_arr(d, "gm_5y_med"), _safe_arr(d, "gm_use"), _safe_arr(d, "opm_use") * 2.2]), [0.15, 0.30, 0.50, 0.65, 0.80], [0.0, 4.0, 10.0, 14.0, 15.0])
    cb_yoy, rc3, ry1 = _safe_arr(d, "cash_billings_yoy"), _safe_arr(d, "rev_cagr_3y_pit"), _safe_arr(d, "rev_yoy_ttm")
    gr_eff = np.where(np.isfinite(cb_yoy) & np.isfinite(rc3), 0.55 * rc3 + 0.45 * cb_yoy, _coalesce([cb_yoy, rc3, ry1, ocr_pos]))
    p2_gr = _pwl(gr_eff, [-0.08, 0.0, 0.05, 0.12, 0.22, 0.35, 0.60], [0.0, 5.0, 11.0, 18.0, 23.0, 25.0, 22.0])
    p2_rfm = _pwl(_coalesce([_safe_arr(d, "real_fcf_margin"), _safe_arr(d, "fcf_margin_clean"), _safe_arr(d, "opm_use") * 0.7]), [-0.10, 0.0, 0.05, 0.12, 0.22, 0.35], [0.0, 5.0, 11.0, 16.0, 19.0, 20.0])
    p2, den_p2 = _wres_pts_vec(n, [(p2_rd, 25.0), (p2_def, 15.0), (p2_gm, 15.0), (p2_gr, 25.0), (p2_rfm, 20.0)], 20.0)

    # ── P3: Profitable-Only 30/10/5/3Y PM Consensus (3 _pwl) ──
    is_post02 = pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[ns]") >= np.datetime64(PM_START_DT)
    has_pm = d["pm_entry_td"].notna().to_numpy(bool) if "pm_entry_td" in d.columns else np.zeros(n, dtype=bool)
    nh = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_n_holders"), copy=True, nan=0.0), 0.0)
    inc2q = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_wtd_wt_increase_2q"), copy=True, nan=0.0), 0.0)
    nadd = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_n_new_or_add_2q"), copy=True, nan=0.0), 0.0)
    t5 = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_top5_count"), copy=True, nan=0.0), 0.0)
    p3_nh = _pwl(nh, [0, 1, 2, 3, 5, 8], [30.0, 55.0, 70.0, 80.0, 86.0, 90.0])
    p3_inc = _pwl(inc2q, [0.0, 0.001, 0.004, 0.010, 0.020], [0.0, 2.0, 4.5, 6.0, 6.0])
    p3_conv = _pwl(0.55 * nadd + 0.45 * t5, [0.0, 1.0, 2.0, 4.0], [0.0, 3.0, 5.0, 6.5])
    p3 = np.where(is_post02, np.clip(p3_nh + p3_inc + p3_conv, 0.0, 100.0), np.nan)

    # ── P4: Resilience & Valuation + V4_B2_Bottleneck_DemPM (5 _pwl; Bug A strict >=60 gate) ──
    pe, pb, ebit_y, ev_eb, mc_ey = _safe_arr(d, "pe_clean"), _safe_arr(d, "pb_clean"), _safe_arr(d, "ebit_yield_clean"), _safe_arr(d, "ev_ebit_clean"), _safe_arr(d, "midcycle_ey")
    val_fin = _coalesce([0.50 * (0.085 / np.clip(pb, 0.3, 20.0)) + 0.50 * np.where(pe > 0, 0.75 / pe, np.nan), 0.085 / np.clip(pb, 0.3, 20.0), np.where(pe > 0, 0.75 / pe, np.nan)])
    val_tech = _coalesce([mc_ey, np.where(pe > 0, 0.90 / pe, np.nan), ebit_y * 0.85])
    val_phys = _coalesce([ebit_y * 0.75, np.where(ev_eb > 0, 0.75 / ev_eb, np.nan), _safe_arr(d, "fcf_yield_clean")])
    val_sec = _coalesce([np.where(pe > 0, 0.95 / pe, np.nan), ebit_y * 0.75, mc_ey])
    p4_val = _pwl(np.where(is_fin, val_fin, np.where(is_tech, val_tech, np.where(is_phys, val_phys, val_sec))), [-0.01, 0.015, 0.035, 0.060, 0.095], [0.0, 7.0, 14.5, 20.5, 24.0])

    cap_da, oe_y, roic_v = _safe_arr(d, "capex_to_da"), _safe_arr(d, "owner_earnings_yield"), _safe_arr(d, "roic_ttm")
    gm_ex, r_acc = _safe_arr(d, "gm_expansion_1y"), _safe_arr(d, "rev_accel")
    b2_mask = (
        sec.isin(BOTTLENECK_BUCKETS).to_numpy(bool) & np.isfinite(cap_da) & (cap_da >= 1.5)
        & np.isfinite(ry1) & (ry1 >= 0.10)
        & ((np.isfinite(oe_y) & (oe_y > 0.02)) | (np.isfinite(roic_v) & (roic_v >= 0.15)))
        & ((np.isfinite(cb_yoy) & (cb_yoy > ry1)) | (np.isfinite(gm_ex) & (gm_ex >= 0.0)) | (np.isfinite(r_acc) & (r_acc > 0.0)))
        & (nh >= 1.0) & np.isfinite(oe_y)
    )
    rfy_base = _coalesce([_safe_arr(d, "real_fcf_yield_fill0"), _safe_arr(d, "real_fcf_yield"), _safe_arr(d, "fcf_yield_clean"), np.where(np.isfinite(pe) & (pe > 0), 0.8 / pe, np.nan)])
    p4_rfy = _pwl(np.where(b2_mask, oe_y, rfy_base), [-0.01, 0.005, 0.030, 0.055, 0.085], [0.0, 4.0, 12.0, 17.5, 20.0])
    cnv_eff = _coalesce([_safe_arr(d, "real_fcf_to_ni"), _safe_arr(d, "fcf_conv_3y"), _safe_arr(d, "fcf_to_ni_clean")])
    p4_cnv = _pwl(cnv_eff, [-0.20, 0.25, 0.65, 0.95, 1.30], [0.0, 5.0, 12.5, 17.0, 20.0])
    trough_opm = _coalesce([_safe_arr(d, "opm_5y_min"), _safe_arr(d, "opm_use"), np.where(is_fin, _safe_arr(d, "roe_ttm_clean") * 0.8, np.nan)])
    m_drop = np.minimum(np.nan_to_num(_safe_arr(d, "gm_expansion_1y"), copy=True, nan=0.0), np.nan_to_num(_safe_arr(d, "opm_expansion_1y"), copy=True, nan=0.0))
    gm_s = np.nan_to_num(_coalesce([_safe_arr(d, "gm_5y_std_causal"), _safe_arr(d, "opm_5y_std") * 0.85]), copy=True, nan=0.035)
    p4_floor = _pwl(trough_opm - 2.5 * gm_s + 0.5 * np.minimum(m_drop, 0.0), [-0.08, -0.02, 0.02, 0.07, 0.14], [0.0, 5.5, 12.0, 17.5, 21.0])
    nd, fcf, rfm_arr = _safe_arr(d, "net_debt"), _safe_arr(d, "fcf_ttm"), _safe_arr(d, "real_fcf_margin")
    nc = d["is_net_cash"].fillna(False).to_numpy(bool) if "is_net_cash" in d.columns else np.zeros(n, dtype=bool)
    pos_cf = (rfm_arr > 0) | (_safe_arr(d, "fcf_margin_clean") > 0) | (_safe_arr(d, "opm_use") > 0)
    debt_burn = (nd > 0) & ((fcf <= 0) | (rfm_arr < 0))
    nd_fcf_eff = np.where(is_fin, _coalesce([_safe_arr(d, "debt_to_equity") * 2.5, np.full(n, 3.0)]),
                          np.where(debt_burn, 15.0, np.where(nc, np.where(pos_cf, 0.0, 4.5), _coalesce([_safe_arr(d, "net_debt_to_fcf"), _safe_arr(d, "debt_to_equity") * 3.5]))))
    p4_bs = _pwl(nd_fcf_eff, [0.0, 3.0, 6.5, 12.0], [15.0, 13.5, 6.0, 0.0])
    p4, den_p4 = _wres_pts_vec(n, [(p4_val, 24.0), (p4_rfy, 20.0), (p4_cnv, 20.0), (p4_floor, 21.0), (p4_bs, 15.0)], np.where(is_xbrl09, 60.0, 24.0))
    return {
        "P1": np.round(p1, 2), "P2": np.round(p2, 2), "P3": np.round(p3, 2), "P4": np.round(p4, 2),
        "den_p1": den_p1, "den_p2": den_p2, "den_p4": den_p4, "is_xbrl09": is_xbrl09, "b2_mask": b2_mask,
    }


def _compute_g5_continuous_v4(d: pd.DataFrame) -> Dict[str, Any]:
    """Compute smooth G5 risk deduction (0 to -25 pts; 4 _pwl calls; Bug C copy=True; Bug D OCF+OE exempt)."""
    n = len(d)
    sec = d["sub16_unrestricted"].astype(str)
    is_fin = (sec == FIN_REIT_SECTOR).to_numpy(bool)
    is_phys = sec.isin(PHYS_CYC_BUCKETS).to_numpy(bool)
    evgp, evs = _safe_arr(d, "ev_gp_clean"), _safe_arr(d, "ev_sales_clean")
    rfy = _coalesce([_safe_arr(d, "real_fcf_yield_fill0"), _safe_arr(d, "real_fcf_yield")])
    ry_eff = _coalesce([_safe_arr(d, "rev_yoy_ttm"), _safe_arr(d, "rev_cagr_3y_pit"), _safe_arr(d, "organic_compound_rate")])
    dil, shr3, sbc_r = _safe_arr(d, "dilution_yoy_clean"), _safe_arr(d, "share_chg_3y_ann"), _safe_arr(d, "sbc_to_rev_ttm")
    rfm, c_run, nd_f = _safe_arr(d, "real_fcf_margin"), _safe_arr(d, "cash_runway_yrs"), _safe_arr(d, "net_debt_to_fcf")
    ni_v, gm_ex, roic_v = _safe_arr(d, "ni_ttm"), _safe_arr(d, "gm_expansion_1y"), _safe_arr(d, "roic_ttm")
    ocf_v, oe_v = _safe_arr(d, "ocf_ttm"), _safe_arr(d, "owner_earnings_ttm")
    cnv_eff = _coalesce([_safe_arr(d, "real_fcf_to_ni"), _safe_arr(d, "fcf_conv_3y"), _safe_arr(d, "fcf_to_ni_clean")])
    nc = d["is_net_cash"].fillna(False).to_numpy(bool) if "is_net_cash" in d.columns else np.zeros(n, dtype=bool)
    healthy_cf = np.isfinite(ocf_v) & (ocf_v > 0.0) & np.isfinite(oe_v) & (oe_v > 0.0)

    g1_val_burn = _pwl(
        np.where(np.isfinite(ry_eff) & (ry_eff < 0.18) & np.isfinite(rfy) & (rfy < 0.005),
                 np.maximum(np.maximum(np.nan_to_num(evgp, copy=True, nan=0.0), np.nan_to_num(evs * 1.6, copy=True, nan=0.0)) - 16.0, 0.0) * (0.015 - rfy), 0.0),
        [0.0, 0.15, 0.50], [0.0, 4.5, 8.0],
    )
    dil_d = np.maximum(np.nan_to_num(shr3, copy=True, nan=0.0), np.nan_to_num(dil, copy=True, nan=0.0)) + 0.5 * np.maximum(np.nan_to_num(sbc_r, copy=True, nan=0.0) - 0.06, 0.0)
    g2_dil_sbc = _pwl(
        np.where((~is_fin) & np.isfinite(ry_eff) & (ry_eff < 0.05) & np.isfinite(rfy) & (rfy < 0.01), np.maximum(dil_d - 0.035, 0.0), 0.0),
        [0.0, 0.025, 0.065], [0.0, 4.0, 7.0],
    )
    g3_fake_ni = _pwl(
        np.where((~is_fin) & (np.nan_to_num(ni_v, copy=True, nan=0.0) > 0) & np.isfinite(ry_eff) & (ry_eff <= 0.02) & np.isfinite(cnv_eff), np.maximum(-cnv_eff, 0.0), 0.0),
        [0.0, 0.25, 0.65], [0.0, 4.0, 7.0],
    )
    runway_burn = np.where((~healthy_cf) & np.isfinite(c_run) & (c_run < 2.0) & (np.nan_to_num(rfm, copy=True, nan=0.0) < 0.0), (2.0 - c_run) * 5.0, 0.0)
    bs_r = np.where(
        nc | is_fin, 0.0,
        np.maximum(np.where(np.isfinite(ry_eff) & (ry_eff < 0.03), np.maximum(np.nan_to_num(nd_f, copy=True, nan=0.0) - 7.5, 0.0), 0.0), runway_burn),
    )
    cliff_r = np.where((~is_fin) & (np.nan_to_num(roic_v, copy=True, nan=0.15) < 0.10) & np.isfinite(ry_eff) & (ry_eff < 0.03),
                       np.maximum(-np.minimum(np.nan_to_num(gm_ex, copy=True, nan=0.0), 0.0) * 100.0 - 3.5, 0.0), 0.0)
    g4_distress = _pwl(np.maximum(bs_r, cliff_r), [0.0, 4.0, 10.0], [0.0, 4.5, 8.0])
    g5_deduct = -np.round(np.clip(g1_val_burn + g2_dil_sbc + g3_fake_ni + g4_distress, 0.0, 25.0), 2)

    cap_da = _safe_arr(d, "capex_to_da")
    sbc_ocf = _safe_arr(d, "sbc_to_ocf")
    roic_eff = _coalesce([_safe_arr(d, "roic_3y_med"), _safe_arr(d, "roic_ttm"), _safe_arr(d, "roic_ex_goodwill")])
    is_blk = d["is_blacklisted"].fillna(False).to_numpy(bool) if "is_blacklisted" in d.columns else np.zeros(n, dtype=bool)
    ttm_fix = d["ttm_bug_fixed_flag"].fillna(False).to_numpy(bool) if "ttm_bug_fixed_flag" in d.columns else np.zeros(n, dtype=bool)
    lbls: List[str] = []
    for k in range(n):
        tags = []
        if g5_deduct[k] <= -10.0:
            tags.append(f"HIGH_RISK_DEDUCT({g5_deduct[k]:.1f})")
        elif g5_deduct[k] <= -3.0:
            tags.append(f"MODERATE_RISK_DEDUCT({g5_deduct[k]:.1f})")
        if is_phys[k] and np.isfinite(cap_da[k]) and cap_da[k] >= 1.5 and (not np.isfinite(roic_eff[k]) or roic_eff[k] < 0.12):
            tags.append("CAPEX_BOOM_WARN")
        if np.isfinite(sbc_ocf[k]) and sbc_ocf[k] > 0.25:
            tags.append("SBC_DRAIN_INFO")
        if ttm_fix[k]:
            tags.append("TTM_BUG_FIXED")
        if is_blk[k]:
            tags.append("LEGACY_BLACKLIST_INFO")
        lbls.append("; ".join(tags))
    return {"G5_risk_deduct": g5_deduct, "risk_labels": np.array(lbls, dtype=object)}


def combine_v4_score(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, g5_deduct: np.ndarray,
    weights: Tuple[float, float, float, float] = V4_CORE_WEIGHTS, use_g5: bool = True,
    rank_eligible: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine equal {1,1,1,1} pillars + G5; enforce strict XBRL >=60% gate (NaN on INSUFFICIENT_DATA)."""
    n = len(p1)
    num, den, n_act = np.zeros(n, dtype=float), np.zeros(n, dtype=float), np.zeros(n, dtype=int)
    for arr, wt in zip((p1, p2, p3, p4), weights):
        if wt <= 0:
            continue
        ok = np.isfinite(arr)
        num[ok] += arr[ok] * wt
        den[ok] += wt
        n_act[ok] += 1
    elig = (n_act >= 1) if rank_eligible is None else (np.asarray(rank_eligible, dtype=bool) & (n_act >= 1))
    raw = np.clip(num / np.where(den > 0, den, 1.0), 0.0, 100.0)
    sc = np.where(elig, np.round(np.clip(raw + (g5_deduct if use_g5 else 0.0), 0.0, 100.0), 2), np.nan)
    tier = np.select(
        [~elig, sc >= 80.0, sc >= 70.0, sc >= 60.0, sc >= 50.0],
        ["INSUFFICIENT_DATA", "S_80+", "A_70_80", "B_60_70", "C_50_60"],
        default="D_<50",
    )
    return sc, tier, n_act, np.round(den, 4)


def compute_v4_side_panel(
    d: pd.DataFrame, p14: Dict[str, Any], g5: Dict[str, Any], live_asof: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute mandatory Side-Panel Watch Flags + cycle/macro diagnostics (NO hard score cliffs)."""
    cyc = compute_cycle_status_panel(d)
    sec = d["sub16_unrestricted"].astype(str)
    is_post02 = pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[ns]") >= np.datetime64(PM_START_DT)
    p1, p3, p4 = p14["P1"], p14["P3"], p14["P4"]
    r_acc, cb_mr, opm_exp = _safe_arr(d, "rev_accel"), _safe_arr(d, "billings_minus_rev_yoy"), _safe_arr(d, "opm_expansion_1y")
    decel = (np.isfinite(r_acc) & (r_acc < -0.01)) | (np.isfinite(cb_mr) & (cb_mr < 0.0)) | (np.isfinite(opm_exp) & (opm_exp < -0.005))
    zpm_watch = is_post02 & np.isfinite(p1) & (p1 >= 75.0) & np.isfinite(p4) & (p4 >= 75.0) & np.isfinite(p3) & (p3 <= 30.0) & decel

    gm_u = _safe_arr(d, "gm_use")
    rd_r, roic_v, opm_pct = _safe_arr(d, "rd_to_rev_ttm"), _safe_arr(d, "roic_ttm"), _safe_arr(d, "opm_5y_pct_causal")
    cyc_top_watch = (
        sec.isin({"09_电网电气暖通与机电", "10_工业机械运输与分销"}).to_numpy(bool)
        & np.isfinite(gm_u) & (gm_u < 0.30)
        & (np.nan_to_num(rd_r, copy=True, nan=0.0) < 0.02)
        & np.isfinite(roic_v) & (roic_v >= 0.12)
        & np.isfinite(opm_pct) & (opm_pct >= 0.80)
    )
    den_p1, den_p4, is_x = p14["den_p1"], p14["den_p4"], p14["is_xbrl09"]
    n_any = np.isfinite(p14["P1"]).astype(int) + np.isfinite(p14["P2"]).astype(int) + np.isfinite(p14["P3"]).astype(int) + np.isfinite(p14["P4"]).astype(int)
    insuff = (is_x & ((den_p1 < 60.0) | (den_p4 < 60.0))) | ((~is_x) & (n_any == 0))
    data_suff = np.where(insuff, "INSUFFICIENT_DATA", np.where((den_p1 >= 60.0) & (den_p4 >= 60.0), "SUFFICIENT", "PRE2009_SPARSE_OK"))
    rd_src = d["rd_source_v4"].astype(str).to_numpy() if "rd_source_v4" in d.columns else np.full(len(d), "xbrl_4q", dtype=object)
    form_s = d["form"].astype(str) if "form" in d.columns else pd.Series("", index=d.index)
    is_fxbrl = (d["ticker"].astype(str).isin(FOREIGN_XBRL_SET) | form_s.str.startswith(("20-F", "40-F"))).to_numpy(bool)
    ref_dt = np.full(len(d), np.datetime64(pd.Timestamp(live_asof), "D")) if live_asof is not None else pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[D]")
    end_d = pd.to_datetime(d["end_dt"]).to_numpy("datetime64[D]")
    lag_days = (ref_dt - end_d).astype("timedelta64[D]").astype(float)
    annual_20f_lag = is_fxbrl & np.isfinite(lag_days) & (lag_days > 210.0)

    wflags: List[str] = []
    for k in range(len(d)):
        fl = []
        if insuff[k]:
            fl.append(f"INSUFFICIENT_DATA(denP1={den_p1[k]:.0f},denP4={den_p4[k]:.0f})")
        if annual_20f_lag[k]:
            fl.append("ANNUAL_20F_LAG_WARNING")
        if zpm_watch[k]:
            fl.append("ZERO_PM_DECEL_TRAP_WATCH")
        if cyc_top_watch[k]:
            fl.append("CYCLICAL_CONTRACTOR_TOP_WATCH")
        if p14["b2_mask"][k]:
            fl.append("V4_B2_BOTTLENECK_OE_YIELD")
        if rd_src[k] == "10k_annual_fallback":
            fl.append("RD_10K_FALLBACK")
        if str(cyc["cycle_supply_tag"].iloc[k]) == "Peak_Margin_Decel_Watch":
            fl.append("PEAK_MARGIN_DECEL_WATCH")
        wflags.append("; ".join(fl))

    return pd.DataFrame({
        "data_sufficiency": data_suff, "rank_eligible": ~insuff,
        "den_p1": den_p1, "den_p2": p14["den_p2"], "den_p4": den_p4,
        "v4_b2_active": p14["b2_mask"], "ANNUAL_20F_LAG_WARNING": annual_20f_lag,
        "ZERO_PM_DECEL_TRAP_WATCH": zpm_watch, "CYCLICAL_CONTRACTOR_TOP_WATCH": cyc_top_watch,
        "side_panel_watch_flags": np.array(wflags, dtype=object),
        "cycle_supply_tag": cyc["cycle_supply_tag"].to_numpy(), "cycle_val_tag": cyc["cycle_val_tag"].to_numpy(),
        "macro_regime_tag": cyc["macro_regime_tag"].to_numpy(),
        "owner_earnings_yield": np.round(_safe_arr(d, "owner_earnings_yield"), 6),
        "rd_source_v4": rd_src, "risk_labels": g5["risk_labels"],
    }, index=d.index)


def join_ssot_verdicts(df: pd.DataFrame, ssot_path: Path = SSOT_JSON_PATH) -> pd.DataFrame:
    """Left-join `research` SSOT v2.1 verdicts and risk flags cleanly by ticker."""
    out = df.copy()
    tks = json.loads(ssot_path.read_text(encoding="utf-8")).get("tickers", {}) if ssot_path.exists() else {}
    def _lk(tk: str) -> Dict[str, Any]:
        return tks.get(tk) or tks.get(DUAL_CLASS_MAP.get(tk, tk), {})
    recs = []
    for tk in out["ticker"].astype(str):
        e = _lk(tk)
        recs.append({
            "ssot_status": e.get("status"), "ssot_verdict": e.get("verdict"),
            "ssot_f9_tier": e.get("f9_tier"), "ssot_g_tier": e.get("g_tier"), "ssot_g_pct": e.get("g_pct"),
            "ssot_pass_40_gate": e.get("pass_40_gate"), "ssot_bear_40_floor_px": e.get("bear_40_floor_px"),
            "ssot_bear_downside_pct": e.get("bear_downside_pct"),
            "ssot_business_model_flags": "; ".join(e.get("business_model_flags") or []),
            "ssot_accounting_traps": " | ".join(e.get("accounting_traps") or []),
            "ssot_falsification_triggers": " | ".join(e.get("falsification_triggers") or []),
            "ssot_supply_bottleneck_summary": e.get("supply_bottleneck_summary"),
            "ssot_critic_verdict": e.get("critic_verdict"), "ssot_feishu_url": e.get("feishu_url"),
        })
    s_df = pd.DataFrame(recs, index=out.index)
    for col in s_df.columns:
        out[col] = s_df[col]
    return out


def score_from_prepared_v4(
    prep_df: pd.DataFrame, weights: Tuple[float, float, float, float] = V4_CORE_WEIGHTS,
    use_g5: bool = True, live_asof: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Score an already-prepared V4_Core DataFrame + attach Side-Panel (ZERO mutation)."""
    p14 = _compute_p1_p2_p3_p4_v4(prep_df)
    g5 = _compute_g5_continuous_v4(prep_df)
    sp = compute_v4_side_panel(prep_df, p14, g5, live_asof=live_asof)
    sc, tier, n_act, act_wt = combine_v4_score(
        p14["P1"], p14["P2"], p14["P3"], p14["P4"], g5["G5_risk_deduct"],
        weights=weights, use_g5=use_g5, rank_eligible=sp["rank_eligible"].to_numpy(bool),
    )
    core = pd.DataFrame({
        "P1_v4": p14["P1"], "P2_v4": p14["P2"], "P3_v4": p14["P3"], "P4_v4": p14["P4"],
        "G5_risk_deduct": g5["G5_risk_deduct"], "buwen_score_v4": sc, "buwen_tier_v4": tier,
        "n_active_pillars_v4": n_act, "active_weight_sum_v4": act_wt,
    }, index=prep_df.index)
    return pd.concat([core, sp], axis=1)


def score_universe_v4_core(
    df: pd.DataFrame, macro_ctx: Optional[pd.DataFrame] = None, live_macro_asof: Optional[pd.Timestamp] = None,
    weights: Tuple[float, float, float, float] = V4_CORE_WEIGHTS, use_g5: bool = True, return_details: bool = False,
) -> Any:
    """Single-source pure causal V4_Core scoring entry point."""
    prep_df, fix_logs = prepare_v4_features(df, macro_ctx=macro_ctx, live_macro_asof=live_macro_asof)
    scores_df = score_from_prepared_v4(prep_df, weights=weights, use_g5=use_g5, live_asof=live_macro_asof)
    return (scores_df, prep_df, fix_logs) if return_details else scores_df


def verify_rescore_immutability(prep_df: pd.DataFrame) -> Dict[str, Any]:
    """Bug C unit test: re-score identical prep_df twice and assert max_abs_diff == 0.0."""
    s1 = score_from_prepared_v4(prep_df)
    s2 = score_from_prepared_v4(prep_df)
    cols = ("buwen_score_v4", "P1_v4", "P2_v4", "P3_v4", "P4_v4", "G5_risk_deduct")
    max_diff, nan_mm = 0.0, 0
    for c in cols:
        a, b = s1[c].to_numpy(float), s2[c].to_numpy(float)
        nan_mm += int(np.sum(np.isnan(a) != np.isnan(b)))
        both = (~np.isnan(a)) & (~np.isnan(b))
        if both.any():
            max_diff = max(max_diff, float(np.max(np.abs(a[both] - b[both]))))
    assert max_diff == 0.0 and nan_mm == 0, f"In-place mutation detected! diff={max_diff}, nan_mm={nan_mm}"
    return {"n_rows_tested": int(len(prep_df)), "max_abs_drift": max_diff, "nan_mismatches": nan_mm, "passed": True}


def _resolve_row_close(row: pd.Series, tk: str, px_latest: Dict[str, float]) -> Optional[float]:
    """Read live close price across close_latest / legacy close_YYYY_MM_DD / all_daily fallback."""
    if "close_latest" in row.index and pd.notna(row["close_latest"]):
        return round(float(row["close_latest"]), 2)
    for c in row.index:
        if str(c).startswith("close_20") and pd.notna(row[c]):
            return round(float(row[c]), 2)
    v = px_latest.get(tk)
    return round(float(v), 2) if v is not None and np.isfinite(v) else None


def run_v4_discovery_radar(
    live_10b_df: pd.DataFrame, top_n: Optional[int] = 15, as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    """Layer 2: Strictly independent non-V4-Core discovery feeder for `research` (NEVER mixed into V4_Core rank)."""
    d = live_10b_df.copy()
    d["_canon_tk"] = d["ticker"].astype(str).replace(DUAL_CLASS_MAP)
    d = d.sort_values(["_canon_tk", "mcap_live_b"], ascending=[True, False]).drop_duplicates("_canon_tk", keep="first").copy()
    d["ticker"] = d["_canon_tk"]

    f13 = pd.read_parquet(F13_PERMANENT_PATH, columns=["report_date", "manager", "ticker"])
    latest_f13_q = str(f13["report_date"].astype(str).max()) if len(f13) else "2026-09-30"
    f13_q3 = f13[f13["report_date"].astype(str) == latest_f13_q].copy()
    f13_q3["sig_tk"] = f13_q3["ticker"].astype(str).replace(DUAL_CLASS_MAP)
    all46_cnt = f13_q3.groupby("sig_tk")["manager"].nunique().to_dict()

    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        if as_of_date:
            target_dt = pd.Timestamp(as_of_date)
        else:
            target_dt = pd.Timestamp(
                con.execute("SELECT MAX(date) FROM read_parquet(?)", [str(ALL_DAILY_PATH)]).fetchone()[0]
            ).tz_localize(None)
        target_dt_str = target_dt.strftime("%Y-%m-%d")
        px_last_df = con.execute(
            """
            SELECT ticker, arg_max(adj_close, date) AS adj_close
            FROM read_parquet(?)
            WHERE date <= CAST(? AS TIMESTAMP)
            GROUP BY ticker
            """,
            [str(ALL_DAILY_PATH), target_dt.to_pydatetime()],
        ).fetchdf()
        px_latest = dict(zip(px_last_df["ticker"].tolist(), px_last_df["adj_close"].tolist()))

        pm_q3 = con.execute(
            """
            WITH latest_q AS (
                SELECT MAX(CAST(report_date AS VARCHAR)) AS mq FROM read_parquet(?)
            )
            SELECT report_date, ticker, issuer, pm_win_n_holders, pm_win_n_new_or_add_2q, pm_win_holders_detail
            FROM read_parquet(?)
            WHERE CAST(report_date AS VARCHAR) = COALESCE((SELECT mq FROM latest_q), '2026-09-30')
              AND pm_win_n_holders >= 1
            """,
            [str(PM_SIGNALS_PATH), str(PM_SIGNALS_PATH)],
        ).fetchdf()
    finally:
        con.close()

    if "all46_pm_holders" not in d.columns:
        d["all46_pm_holders"] = d["ticker"].map(lambda t: int(all46_cnt.get(t, 0)))
    pm_win = np.where(d["pm_entry_td"].notna(), np.nan_to_num(_safe_arr(d, "pm_win_n_holders"), copy=True, nan=0.0), 0.0)
    pm_add = np.where(d["pm_entry_td"].notna(), np.nan_to_num(_safe_arr(d, "pm_win_n_new_or_add_2q"), copy=True, nan=0.0), 0.0)
    v4_sc = _safe_arr(d, "buwen_score_v4")
    non_core = (~d["rank_eligible"].to_numpy(bool)) | (~np.isfinite(v4_sc)) | (v4_sc < 72.0)

    gm_u, ry1 = _safe_arr(d, "gm_use"), _safe_arr(d, "rev_yoy_ttm")
    opm_ex, rfm, ni_v = _safe_arr(d, "opm_expansion_1y"), _safe_arr(d, "real_fcf_margin"), _safe_arr(d, "ni_ttm")
    cb_yoy = _safe_arr(d, "cash_billings_yoy")
    all46 = _safe_arr(d, "all46_pm_holders")

    b2_excl = {"13_油气管道与大宗材料", "07_银行保险资产管理与地产", "15_支付交易所与金融数据"}
    is_fxbrl = (d["ticker"].astype(str).isin(FOREIGN_XBRL_SET) | d["form"].astype(str).str.startswith(("20-F", "40-F", "6-K"))).to_numpy(bool)
    b1 = non_core & (gm_u >= 0.55) & (ry1 >= 0.20) & ((opm_ex >= 0.03) | ((rfm > 0.0) & (ni_v <= 0.0))) & ((pm_win >= 1.0) | (all46 >= 2.0))
    b2 = non_core & ((cb_yoy - ry1) >= 0.15) & (ry1 >= 0.10) & (~d["sub16_unrestricted"].astype(str).isin(b2_excl).to_numpy(bool)) & (all46 >= 1.0)
    b3 = non_core & ((pm_win >= 2.0) | (pm_add >= 1.0))
    b3_f = non_core & is_fxbrl & (pm_win >= 1.0)
    hit = b1 | b2 | b3 | b3_f

    rows: List[Dict[str, Any]] = []
    for k in np.where(hit)[0]:
        r = d.iloc[k]
        bks = [lbl for flag, lbl in [(b1[k], "B1_SCurve_Inflect"), (b2[k], "B2_CashBillings_Surge"), (b3[k], "B3_PM_NonCore_Add"), (b3_f[k], "B3_Foreign_20F_40F")] if flag]
        tk_s = str(r["ticker"])
        rows.append({
            "ticker": tk_s, "name": str(r.get("name", "")),
            "source_pool": "FOREIGN_20F_40F_XBRL" if is_fxbrl[k] else "US_XBRL_10B",
            "sub16_unrestricted": str(r.get("sub16_unrestricted", "")),
            "mcap_live_b": None if pd.isna(r.get("mcap_live_b")) else round(float(r["mcap_live_b"]), 2),
            "close_date": str(r["close_date"]) if "close_date" in r.index and pd.notna(r["close_date"]) else target_dt_str,
            "close_latest": _resolve_row_close(r, tk_s, px_latest),
            "buwen_score_v4": None if pd.isna(v4_sc[k]) else round(float(v4_sc[k]), 2),
            "data_sufficiency": str(r.get("data_sufficiency", "")),
            "radar_buckets": "+".join(bks), "n_buckets": len(bks),
            "gm_pct": None if not np.isfinite(gm_u[k]) else round(float(gm_u[k]) * 100.0, 1),
            "rev_yoy_pct": None if not np.isfinite(ry1[k]) else round(float(ry1[k]) * 100.0, 1),
            "opm_exp_pp": None if not np.isfinite(opm_ex[k]) else round(float(opm_ex[k]) * 100.0, 1),
            "billings_minus_rev_pp": None if not (np.isfinite(cb_yoy[k]) and np.isfinite(ry1[k])) else round(float(cb_yoy[k] - ry1[k]) * 100.0, 1),
            "pm_win_n_holders": int(pm_win[k]), "pm_2q_add": int(pm_add[k]), "all46_pm_holders": int(all46[k]),
            "pm_win_holders_detail": str(r.get("pm_win_holders_detail", "") or ""),
        })

    # Append remaining 20-F / 40-F foreign giants held by winning PMs not yet in XBRL panel
    in_dom = set(d["ticker"].astype(str))
    for pr in pm_q3.to_dict("records"):
        tk = DUAL_CLASS_MAP.get(str(pr["ticker"]), str(pr["ticker"]))
        if tk in in_dom or tk in ETF_EXCLUDE or tk not in px_latest:
            continue
        rows.append({
            "ticker": tk, "name": str(pr.get("issuer", "")), "source_pool": "FOREIGN_20F_40F_PM",
            "sub16_unrestricted": "Foreign_20F_40F", "mcap_live_b": None,
            "close_date": target_dt_str, "close_latest": round(float(px_latest[tk]), 2),
            "buwen_score_v4": None, "data_sufficiency": "DATA_PENDING",
            "radar_buckets": "B3_Foreign_20F_40F", "n_buckets": 1,
            "gm_pct": None, "rev_yoy_pct": None, "opm_exp_pp": None, "billings_minus_rev_pp": None,
            "pm_win_n_holders": int(pr["pm_win_n_holders"]), "pm_2q_add": int(pr["pm_win_n_new_or_add_2q"]),
            "all46_pm_holders": int(all46_cnt.get(tk, 0)), "pm_win_holders_detail": str(pr.get("pm_win_holders_detail", "") or ""),
        })

    if not rows:
        return pd.DataFrame()
    out = join_ssot_verdicts(pd.DataFrame(rows))
    is_f = out["source_pool"].isin(["FOREIGN_20F_40F_PM", "FOREIGN_20F_40F_XBRL"]).astype(float)
    b1_f = out["radar_buckets"].str.contains("B1_").astype(float)
    b2_f = out["radar_buckets"].str.contains("B2_").astype(float)
    fals = out["ssot_verdict"].isin(["FALSIFIED", "NO_BUY_BUSINESS_MODEL"]).astype(float)
    insu = out["data_sufficiency"].isin(["INSUFFICIENT_DATA", "DATA_PENDING"]).astype(float)
    out["radar_priority_score"] = np.round(
        16.0 * np.minimum(out["pm_win_n_holders"], 6)
        + 9.0 * np.minimum(out["pm_2q_add"], 4)
        + 2.5 * np.minimum(out["all46_pm_holders"], 12)
        + 22.0 * (out["n_buckets"] - 1)
        + 18.0 * b1_f + 26.0 * b2_f + 16.0 * is_f
        + np.clip(out["rev_yoy_pct"].fillna(0.0), 0.0, 100.0) * 0.15
        + np.clip(out["billings_minus_rev_pp"].fillna(0.0), 0.0, 100.0) * 0.25
        - 60.0 * fals - 35.0 * insu,
        2,
    )
    out = out.sort_values(["radar_priority_score", "pm_win_n_holders", "all46_pm_holders"], ascending=False).reset_index(drop=True)
    clean_pool = out[
        (~out["ssot_verdict"].isin(["FALSIFIED", "NO_BUY_BUSINESS_MODEL"]))
        & (~out["data_sufficiency"].isin(["INSUFFICIENT_DATA", "DATA_PENDING"]))
        & out["buwen_score_v4"].notna()
    ].copy()
    picked: List[str] = []
    for mask_fn, quota in [
        (lambda x: x["radar_buckets"].str.contains("B2_CashBillings_Surge") & (x["all46_pm_holders"] >= 1), 4),
        (lambda x: x["radar_buckets"].str.contains("B1_SCurve_Inflect"), 5),
        (lambda x: x["radar_buckets"].str.contains("B3_Foreign_20F_40F"), 3),
        (lambda x: x["radar_buckets"].str.contains("B3_PM_NonCore_Add"), 3),
    ]:
        sub_p = clean_pool[mask_fn(clean_pool) & (~clean_pool["ticker"].isin(picked))].head(quota)
        picked.extend(sub_p["ticker"].tolist())
    if len(picked) < 15:
        rem = clean_pool[~clean_pool["ticker"].isin(picked)].head(15 - len(picked))
        picked.extend(rem["ticker"].tolist())
    top15_set = set(picked[:15])
    out["is_top15_radar"] = out["ticker"].isin(top15_set)
    out["_is_pending"] = out["data_sufficiency"].isin(["INSUFFICIENT_DATA", "DATA_PENDING"])
    out = out.sort_values(["is_top15_radar", "_is_pending", "radar_priority_score", "pm_win_n_holders"], ascending=[False, True, False, False]).drop(columns=["_is_pending"]).reset_index(drop=True)
    out["radar_rank"] = np.arange(1, len(out) + 1)
    return out.head(top_n).copy() if top_n is not None else out

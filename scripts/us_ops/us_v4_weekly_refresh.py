#!/usr/bin/env python3
"""Production Weekly US V4_Core + V4_Discovery_Radar + Portfolio Peer Brief Refresh.

Self-contained production engine relying solely on `sim-portfolio/scripts/us_ops/`,
`sim-portfolio/data/`, and `sim-portfolio/data/us_hot_deps/` (zero `research/themes/` deps).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OPS_DIR = Path(__file__).resolve().parent
HOT_DEPS = ROOT / "sim-portfolio/data/us_hot_deps"
LIVE_DIR = ROOT / "sim-portfolio/data/us_v4_live"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

import buwen_v4_core_and_radar_engine as v4  # noqa: E402
import financial_normalizer_pit as fn  # noqa: E402
import us_data_schemas as schemas  # noqa: E402

V4_LIVE_MASTER_COLS: List[str] = [
    "ticker", "name", "form", "source_era", "end_dt", "filed_dt", "entry_dt", "is_delisted_tkr",
    "shares_split_adj_2026", "entry_adj_close", "ad_close", "dilution_yoy_clean", "rev", "gp", "opinc",
    "assets", "cash", "total_debt", "equity", "inventory", "ar", "deferred_rev", "is_blacklisted",
    "mcap_pit_clean", "mcap_usd_b_clean", "mcap_2026_equiv_b", "ev_pit_clean", "rev_ttm", "gp_ttm",
    "opinc_ttm", "ni_ttm", "rd_ttm", "sbc_ttm", "ocf_ttm", "capex_ttm", "fcf_ttm", "buyback_ttm",
    "div_ttm", "invested_cap", "roic_ttm", "roe_ttm", "gm_ttm", "opm_ttm", "gm_use", "opm_use",
    "rd_to_rev_ttm", "cash_runway_yrs", "ev_sales_clean", "ev_gp_clean", "fcf_margin_clean",
    "sbc_to_rev_ttm", "real_fcf_margin", "rev_yoy_ttm", "gp_yoy_ttm", "deferred_rev_yoy",
    "opm_5y_pct_causal", "gm_5y_std_causal", "opm_yoy_chg_q", "buyback_yield_clean",
    "total_yield_clean", "fcf_to_ni_clean", "ocf_to_ni_clean", "rev_cagr_3y_pit", "pe_clean",
    "ps_clean", "sub16_unrestricted", "in_25b_pool_all", "net_debt", "net_debt_to_fcf",
    "debt_to_equity", "cash_to_debt", "is_net_cash", "gp_to_assets", "reinvest_rate",
    "organic_compound_rate", "accruals_ratio", "fcf_yield_clean", "real_fcf_yield",
    "ev_ebit_clean", "roic_3y_med", "roic_5y_min", "gm_5y_med", "opm_5y_min", "opm_5y_std",
    "fcf_conv_3y", "val_vs_5y_med", "opm_expansion_1y", "gm_expansion_1y", "roic_trend_1y",
    "rev_accel", "share_chg_3y_ann", "pm_report_date", "pm_ticker", "pm_win_n_holders",
    "pm_win_wtd_conviction", "pm_win_wtd_wt_increase_2q", "pm_win_n_new_or_add_2q",
    "pm_win_top5_count", "pm_win_holders_detail", "pm_win_add_2q_detail", "pm_entry_td",
]

ALL_DAILY_PATH = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
INC_PARQUET = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_incremental_post_20261109.parquet"
PM_UNION_PARQUET = HOT_DEPS / "pm_causal_quarterly_signals_union5y10y.parquet"
PORTFOLIO_STATE = ROOT / "sim-portfolio/portfolio_state.json"

OUT_LIVE_CSV = LIVE_DIR / "live_buwen_v4_core_board_latest.csv"
OUT_RADAR_CSV = LIVE_DIR / "live_buwen_v4_discovery_radar_latest.csv"
OUT_BRIEF_MD = LIVE_DIR / "weekly_v4_portfolio_peer_brief.md"
OUT_BRIEF_JSON = LIVE_DIR / "weekly_v4_portfolio_peer_brief.json"
FOREIGN_REGISTRY_JSON = HOT_DEPS / "foreign_xbrl_registry.json"
TZ_BJ = timezone(timedelta(hours=8))

_DEFAULT_FOREIGN_SUB16_MAP: Dict[str, str] = {
    "TSM": "01_半导体与设备", "ASML": "01_半导体与设备", "ARM": "01_半导体与设备",
    "SAP": "03_企业软件与网安", "SE": "04_互联网平台与数字媒体", "SPOT": "04_互联网平台与数字媒体",
    "NVO": "05_创新药与生物制药", "CP": "10_工业机械运输与分销",
    "AEM": "13_油气管道与大宗材料", "B": "13_油气管道与大宗材料", "IAG": "13_油气管道与大宗材料",
    "NU": "16_银行保险资管与REITs", "RACE": "11_可选消费零售与出行", "VIK": "11_可选消费零售与出行",
}
_DEFAULT_ADR_DIV: Dict[str, float] = {"TSM": 5.0}


def _load_foreign_xbrl_registry() -> Tuple[Dict[str, str], Dict[str, float]]:
    if FOREIGN_REGISTRY_JSON.exists():
        try:
            data = json.loads(FOREIGN_REGISTRY_JSON.read_text(encoding="utf-8"))
            sub16 = data.get("FOREIGN_SUB16_MAP")
            adr = data.get("ADR_DIV")
            if isinstance(sub16, dict) and isinstance(adr, dict):
                return (
                    {str(k): str(v) for k, v in sub16.items()},
                    {str(k): float(v) for k, v in adr.items()},
                )
        except Exception:
            pass
    return dict(_DEFAULT_FOREIGN_SUB16_MAP), dict(_DEFAULT_ADR_DIV)


FOREIGN_SUB16_MAP, ADR_DIV = _load_foreign_xbrl_registry()


def _safe_str(val: Any, default: str = "") -> str:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    return default if (not s or s.lower() == "nan") else s


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _waterfill_cap(raw_w: Dict[str, float], cap: float) -> Dict[str, float]:
    """Normalize raw positive weights with iterative water-filling single-stock cap."""
    pos = {k: float(v) for k, v in raw_w.items() if np.isfinite(v) and v > 0.0}
    s = sum(pos.values())
    if s <= 0.0:
        return {}
    w = {k: v / s for k, v in pos.items()}
    if len(w) * cap < 1.0 - 1e-9:
        return {k: min(v, cap) for k, v in w.items()}
    fixed: Dict[str, float] = {}
    rem = dict(w)
    while rem:
        rs, rt = sum(rem.values()), 1.0 - sum(fixed.values())
        if rs <= 0.0:
            break
        scaled = {k: v / rs * rt for k, v in rem.items()}
        over = [k for k, v in scaled.items() if v > cap + 1e-12]
        if not over:
            fixed.update(scaled)
            break
        for k in over:
            fixed[k] = cap
            del rem[k]
    return fixed


def _compute_s1_weights(scores_map: Dict[str, float], cfg: Dict[str, Any]) -> Dict[str, float]:
    """Compute S1 pow-weighted capped target weights for V4 Core Top-15."""
    if len(scores_map) < 3:
        return {}
    fl, mn, pwr = float(cfg.get("floor", 60.0)), float(cfg.get("min_diff", 1.0)), float(cfg.get("power", 1.0))
    cap = float(cfg.get("cap", 0.15))
    raw_w = {t: (max(s - fl, mn) ** pwr) for t, s in scores_map.items()}
    return _waterfill_cap(raw_w, cap)


def _lag_idx(end_days: np.ndarray, i_start: int, cur_idx: int, lo_d: int, hi_d: int, tgt: float) -> int:
    """Return index p in [i_start, cur_idx) closest to cur_d - tgt within [lo_d, hi_d]."""
    cd, bp, bd = end_days[cur_idx], -1, 1e9
    for p in range(cur_idx - 1, i_start - 1, -1):
        dd = cd - end_days[p]
        if dd > hi_d:
            break
        if dd >= lo_d and abs(dd - tgt) < bd:
            bd, bp = abs(dd - tgt), p
    return bp


def _prepare_inc_ratios(inc: pd.DataFrame, df_raw: pd.DataFrame, px_df: pd.DataFrame) -> pd.DataFrame:
    """Attach prices, sectors, mcap, EV, and base ratios onto incremental XBRL rows."""
    inc = inc.copy()
    inc["end_dt"] = pd.to_datetime(inc["end_dt"]).dt.tz_localize(None)
    inc["filed_dt"] = pd.to_datetime(inc["filed_dt"]).dt.tz_localize(None)
    inc["entry_dt"] = inc["filed_dt"] + pd.offsets.BDay(1)
    inc["source_era"], inc["is_delisted_tkr"], inc["is_blacklisted"] = "xbrl_2009_2026", False, False
    inc["shares_split_adj_2026"] = inc["shares"].to_numpy(float) / inc["ticker"].map(
        lambda t: ADR_DIV.get(str(t), 1.0)
    ).to_numpy(float)

    px_s = px_df.sort_values(["ticker", "date"])
    px_map = {tk: (g["date"].to_numpy("datetime64[D]"), g["adj_close"].to_numpy(float)) for tk, g in px_s.groupby("ticker")}

    def _px_at(tk: str, dt: pd.Timestamp) -> float:
        tup = px_map.get(tk)
        if not tup:
            return np.nan
        idx = int(np.searchsorted(tup[0], np.datetime64(dt, "D"), side="right")) - 1
        return float(tup[1][idx]) if idx >= 0 else np.nan

    inc["entry_adj_close"] = [_px_at(str(t), d) for t, d in zip(inc["ticker"], inc["entry_dt"])]
    inc["ad_close"] = inc["entry_adj_close"]

    m_last = df_raw.sort_values(["ticker", "end_dt", "filed_dt"]).drop_duplicates("ticker", keep="last").set_index("ticker")
    sub16_map = m_last["sub16_unrestricted"].dropna().to_dict()
    sub16_map.update(FOREIGN_SUB16_MAP)
    inc["sub16_unrestricted"] = inc["ticker"].map(sub16_map)

    px_e = inc["entry_adj_close"].to_numpy(float)
    sh = inc["shares_split_adj_2026"].to_numpy(float)
    ref_mc = inc["ticker"].map(m_last["mcap_usd_b_clean"]).to_numpy(float)
    ref_px = inc["ticker"].map(m_last["entry_adj_close"]).to_numpy(float)
    use_scale = np.isfinite(ref_mc) & np.isfinite(px_e) & np.isfinite(ref_px)
    with np.errstate(divide="ignore", invalid="ignore"):
        mc_scaled = np.where(use_scale, ref_mc * (px_e / ref_px), np.nan)
        mc_sh = np.where(np.isfinite(sh) & np.isfinite(px_e), sh * px_e / 1e9, np.nan)
    mc_b = np.where(use_scale, mc_scaled, mc_sh)
    inc["mcap_usd_b_clean"] = np.where(np.isfinite(mc_b) & (mc_b < 6000.0), mc_b, np.nan)
    inc["mcap_2026_equiv_b"] = inc["mcap_usd_b_clean"]
    inc["in_25b_pool_all"] = inc["sub16_unrestricted"].notna() & (inc["mcap_usd_b_clean"] >= 25.0)
    inc["mcap_pit_clean"] = inc["mcap_usd_b_clean"].to_numpy(float) * 1e9

    debt_c = np.where(inc["total_debt"].to_numpy(float) >= 0, inc["total_debt"].to_numpy(float), np.nan)
    cash_v, eq_v, ast_v = inc["cash"].to_numpy(float), inc["equity"].to_numpy(float), inc["assets"].to_numpy(float)
    rv, gp, op, ni = inc["rev_ttm"].to_numpy(float), inc["gp_ttm"].to_numpy(float), inc["opinc_ttm"].to_numpy(float), inc["ni_ttm"].to_numpy(float)
    ocf, fcf, cap = inc["ocf_ttm"].to_numpy(float), inc["fcf_ttm"].to_numpy(float), inc["capex_ttm"].to_numpy(float)
    rd = np.where(inc["rd_ttm"].to_numpy(float) >= 0, inc["rd_ttm"].to_numpy(float), np.nan)
    sbc = np.where(inc["sbc_ttm"].to_numpy(float) >= 0, inc["sbc_ttm"].to_numpy(float), np.nan)
    mc = inc["mcap_pit_clean"].to_numpy(float)
    nd = np.where(np.isfinite(debt_c) & np.isfinite(cash_v), debt_c - cash_v, np.nan)
    ev = np.where(np.isfinite(mc) & np.isfinite(nd), np.maximum(mc + nd, 1e6), mc)
    inc["net_debt"], inc["ev_pit_clean"] = nd, ev
    inc["is_net_cash"] = pd.Series(
        [bool(c > d) if (np.isfinite(c) and np.isfinite(d)) else pd.NA for c, d in zip(cash_v, debt_c)],
        index=inc.index, dtype="boolean",
    )
    inc["net_debt_to_fcf"] = np.where(np.isfinite(nd) & (fcf > 0), np.clip(nd / fcf, -20.0, 50.0), np.nan)
    inc["debt_to_equity"] = np.where(np.isfinite(debt_c) & (eq_v > 0), np.clip(debt_c / eq_v, 0.0, 20.0), np.nan)
    inc["cash_to_debt"] = np.where(np.isfinite(cash_v) & (cash_v >= 0) & np.isfinite(debt_c), np.where(debt_c > 0, np.clip(cash_v / debt_c, 0.0, 50.0), np.where(cash_v > 0, 50.0, np.nan)), np.nan)
    inc["cash_runway_yrs"] = np.where(np.isfinite(cash_v) & np.isfinite(fcf), np.where(fcf < 0, np.clip(np.maximum(cash_v, 0.0) / np.abs(fcf), 0.0, 50.0), 99.0), np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        inc["gm_ttm"] = np.where((rv > 0) & (-0.5 <= gp / rv) & (gp / rv <= 1.0), gp / rv, np.nan)
        inc["opm_ttm"] = np.where((rv > 0) & (-5.0 <= op / rv) & (op / rv <= 1.0), op / rv, np.nan)
        inc["gm_use"] = inc["gm_ttm"].fillna(inc["gm_q"])
        inc["opm_use"] = inc["opm_ttm"].fillna(inc["opm_q"])
        inc["rd_to_rev_ttm"] = np.where((rv > 0) & np.isfinite(rd), np.clip(rd / rv, 0.0, 10.0), np.nan)
        inc["sbc_to_rev_ttm"] = np.where((rv > 0) & np.isfinite(sbc), np.clip(sbc / rv, 0.0, 2.0), np.nan)
        inc["fcf_margin_clean"] = np.where((rv > 0) & np.isfinite(fcf), np.clip(fcf / rv, -5.0, 1.0), np.nan)
        inc["real_fcf_margin"] = np.where((rv > 0) & np.isfinite(fcf) & np.isfinite(sbc), np.clip((fcf - sbc) / rv, -5.0, 1.0), np.nan)
        inc["gp_to_assets"] = np.where((ast_v > 0) & np.isfinite(gp), np.clip(gp / ast_v, -1.0, 3.0), np.nan)
        inc["fcf_to_ni_clean"] = np.where((ni > 0) & np.isfinite(fcf), np.clip(fcf / ni, -5.0, 10.0), np.nan)
        inc["ocf_to_ni_clean"] = np.where((ni > 0) & np.isfinite(ocf), np.clip(ocf / ni, -5.0, 10.0), np.nan)
        inc["pe_clean"] = np.where((ni > 1e5) & (mc > 0), np.clip(mc / ni, 0.5, 500.0), np.nan)
        inc["ps_clean"] = np.where((rv > 1e5) & (mc > 0), mc / rv, np.nan)
        inc["ev_sales_clean"] = np.where((rv > 1e5) & (ev > 0), np.clip(ev / rv, 0.0, 200.0), np.nan)
        inc["ev_gp_clean"] = np.where((gp > 1e5) & (ev > 0), np.clip(ev / gp, 0.0, 200.0), np.nan)
        inc["ev_ebit_clean"] = np.where((op > 1e5) & (ev > 0), np.clip(ev / op, 0.0, 200.0), np.nan)
        inc["fcf_yield_clean"] = np.where((mc > 0) & np.isfinite(fcf), np.clip(fcf / mc, -1.0, 1.0), np.nan)
        inc["real_fcf_yield"] = np.where((mc > 0) & np.isfinite(fcf) & np.isfinite(sbc), np.clip((fcf - sbc) / mc, -1.0, 1.0), np.nan)
        bb, dv = inc["buyback_ttm"].to_numpy(float), inc["div_ttm"].to_numpy(float)
        inc["buyback_yield_clean"] = np.where((mc > 0) & np.isfinite(bb), np.clip(bb / mc, -0.5, 0.5), np.nan)
        inc["total_yield_clean"] = np.where((mc > 0) & (np.isfinite(bb) | np.isfinite(dv)), np.clip((np.nan_to_num(bb, copy=True, nan=0.0) + np.nan_to_num(dv, copy=True, nan=0.0)) / mc, -0.5, 0.5), np.nan)
        rd_f, cap_f = np.nan_to_num(rd, copy=True, nan=0.0), np.nan_to_num(cap, copy=True, nan=0.0)
        reinv = np.where((np.isfinite(cap) | np.isfinite(rd)) & np.isfinite(ocf) & (ocf + rd_f > 0), np.clip((cap_f + rd_f) / (ocf + rd_f), 0.0, 1.25), np.nan)
        inc["reinvest_rate"] = reinv
        inc["organic_compound_rate"] = np.where(np.isfinite(inc["roic_ttm"].to_numpy(float)) & np.isfinite(reinv), np.clip(inc["roic_ttm"].to_numpy(float) * reinv, -1.0, 1.5), np.nan)
        inc["accruals_ratio"] = np.where((ast_v > 0) & np.isfinite(ni) & np.isfinite(ocf), np.clip((ni - ocf) / ast_v, -1.0, 1.0), np.nan)
    return inc


def _build_live_overlay_panel(df_raw: pd.DataFrame, px_df: pd.DataFrame, inc_raw: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Overlay xbrl_incremental_post_20261109 (US 10-Q/10-K + foreign 20-F/40-F/6-K) onto live panel."""
    if inc_raw is None:
        if not INC_PARQUET.exists():
            return df_raw
        need_cols = [c for c in pq.read_schema(INC_PARQUET).names if c in (set(df_raw.columns) | {"shares", "gm_q", "opm_q"})]
        inc_raw = pd.read_parquet(INC_PARQUET, columns=need_cols)
    if len(inc_raw) == 0:
        return df_raw
    inc = _prepare_inc_ratios(inc_raw, df_raw, px_df)
    inc_tks = set(inc["ticker"].astype(str))
    inc["_is_inc"] = True
    base_sub = df_raw[df_raw["ticker"].isin(inc_tks)].copy()
    base_sub["_is_inc"] = False
    comb_i = pd.concat([base_sub, inc.reindex(columns=base_sub.columns)], ignore_index=True)
    comb_i["end_dt"] = pd.to_datetime(comb_i["end_dt"]).dt.tz_localize(None)
    comb_i["filed_dt"] = pd.to_datetime(comb_i["filed_dt"]).dt.tz_localize(None)
    comb_i = comb_i.sort_values(["ticker", "end_dt", "filed_dt", "_is_inc"]).drop_duplicates(
        ["ticker", "end_dt", "filed_dt"], keep="last"
    ).reset_index(drop=True)

    ed = comb_i["end_dt"].to_numpy("datetime64[D]").astype(np.int64)
    tks_i, inc_m = comb_i["ticker"].to_numpy(), comb_i["_is_inc"].to_numpy(bool)
    cnames = (
        "rev_ttm", "gp_ttm", "deferred_rev", "roic_ttm", "gm_use", "gm_ttm", "opm_use", "opm_ttm",
        "fcf_ttm", "ni_ttm", "ev_gp_clean", "shares_split_adj_2026", "mcap_pit_clean", "ad_close",
        "dilution_yoy_clean", "rev_yoy_ttm",
    )
    col_v = {c: comb_i[c].to_numpy(float) for c in cnames}
    n_c, i = len(comb_i), 0
    while i < n_c:
        j = i + 1
        while j < n_c and tks_i[j] == tks_i[i]:
            j += 1
        sh_cl, prior_sh = np.full(j - i, np.nan), []
        for k in range(i, j):
            sv, mc_k, ad_k = col_v["shares_split_adj_2026"][k], col_v["mcap_pit_clean"][k], col_v["ad_close"][k]
            if np.isfinite(sv) and sv > 0:
                imp = mc_k / ad_k if (np.isfinite(mc_k) and mc_k > 0 and np.isfinite(ad_k) and ad_k > 0) else np.nan
                ok = not ((np.isfinite(imp) and (sv / imp > 4.0 or sv / imp < 0.25)) or (prior_sh and (sv / np.median(prior_sh[-8:]) > 5.0 or sv / np.median(prior_sh[-8:]) < 0.20)))
                if ok:
                    sh_cl[k - i] = sv
                    prior_sh.append(sv)
        s3 = s5 = i
        for k in range(i, j):
            cd = ed[k]
            while s3 < k and ed[s3] < cd - 1120:
                s3 += 1
            while s5 < k and ed[s5] < cd - 1860:
                s5 += 1
            if not inc_m[k]:
                continue
            p1, p3 = _lag_idx(ed, i, k, 300, 430, 365.25), _lag_idx(ed, i, k, 1000, 1220, 1095.75)
            if p1 >= 0:
                if np.isfinite(col_v["rev_ttm"][k]) and col_v["rev_ttm"][p1] > 1e5:
                    col_v["rev_yoy_ttm"][k] = comb_i.at[k, "rev_yoy_ttm"] = float(np.clip(col_v["rev_ttm"][k] / col_v["rev_ttm"][p1] - 1.0, -0.95, 10.0))
                if np.isfinite(col_v["gp_ttm"][k]) and col_v["gp_ttm"][p1] > 1e5:
                    comb_i.at[k, "gp_yoy_ttm"] = float(np.clip(col_v["gp_ttm"][k] / col_v["gp_ttm"][p1] - 1.0, -0.95, 10.0))
                if np.isfinite(col_v["deferred_rev"][k]) and col_v["deferred_rev"][p1] > 1e5:
                    comb_i.at[k, "deferred_rev_yoy"] = float(np.clip(col_v["deferred_rev"][k] / col_v["deferred_rev"][p1] - 1.0, -0.95, 10.0))
                if np.isfinite(sh_cl[k - i]) and np.isfinite(sh_cl[p1 - i]) and sh_cl[p1 - i] > 0:
                    comb_i.at[k, "dilution_yoy_clean"] = col_v["dilution_yoy_clean"][k] = float(np.clip(sh_cl[k - i] / sh_cl[p1 - i] - 1.0, -0.5, 1.0))
                if np.isfinite(col_v["opm_ttm"][k]) and np.isfinite(col_v["opm_ttm"][p1]):
                    comb_i.at[k, "opm_expansion_1y"] = float(np.clip(col_v["opm_ttm"][k] - col_v["opm_ttm"][p1], -2.0, 2.0))
                if np.isfinite(col_v["gm_ttm"][k]) and np.isfinite(col_v["gm_ttm"][p1]):
                    comb_i.at[k, "gm_expansion_1y"] = float(np.clip(col_v["gm_ttm"][k] - col_v["gm_ttm"][p1], -1.0, 1.0))
                if np.isfinite(col_v["roic_ttm"][k]) and np.isfinite(col_v["roic_ttm"][p1]):
                    comb_i.at[k, "roic_trend_1y"] = float(np.clip(col_v["roic_ttm"][k] - col_v["roic_ttm"][p1], -2.0, 2.0))
                if np.isfinite(col_v["rev_yoy_ttm"][k]) and np.isfinite(col_v["rev_yoy_ttm"][p1]):
                    comb_i.at[k, "rev_accel"] = float(np.clip(col_v["rev_yoy_ttm"][k] - col_v["rev_yoy_ttm"][p1], -2.0, 2.0))
            if p3 >= 0:
                if np.isfinite(col_v["rev_ttm"][k]) and col_v["rev_ttm"][k] > 0 and col_v["rev_ttm"][p3] > 1e5:
                    comb_i.at[k, "rev_cagr_3y_pit"] = float(np.clip((col_v["rev_ttm"][k] / col_v["rev_ttm"][p3]) ** (365.25 / (cd - ed[p3])) - 1.0, -0.8, 5.0))
                if np.isfinite(sh_cl[k - i]) and np.isfinite(sh_cl[p3 - i]) and sh_cl[p3 - i] > 0:
                    sv3 = (sh_cl[k - i] / sh_cl[p3 - i]) ** (365.25 / (cd - ed[p3])) - 1.0
                    if -0.35 <= sv3 <= 1.0:
                        comb_i.at[k, "share_chg_3y_ann"] = float(sv3)
            d3, d5 = ed[s3:k + 1], ed[s5:k + 1]
            r3 = col_v["roic_ttm"][s3:k + 1]; mr3 = np.isfinite(r3)
            if mr3.sum() >= 2 and (cd - d3[mr3][0]) >= 300:
                comb_i.at[k, "roic_3y_med"] = float(np.median(r3[mr3]))
            f3, n3 = col_v["fcf_ttm"][s3:k + 1], col_v["ni_ttm"][s3:k + 1]; mfn = np.isfinite(f3) & np.isfinite(n3)
            if mfn.sum() >= 2 and (cd - d3[mfn][0]) >= 300 and n3[mfn].sum() > 1e5:
                comb_i.at[k, "fcf_conv_3y"] = float(np.clip(f3[mfn].sum() / n3[mfn].sum(), -3.0, 5.0))
            r5 = col_v["roic_ttm"][s5:k + 1]; mr5 = np.isfinite(r5)
            if mr5.sum() >= 3 and (cd - d5[mr5][0]) >= 500:
                comb_i.at[k, "roic_5y_min"] = float(np.min(r5[mr5]))
            g5 = col_v["gm_use"][s5:k + 1]; mg5 = np.isfinite(g5)
            if mg5.sum() >= 3 and (cd - d5[mg5][0]) >= 500:
                comb_i.at[k, "gm_5y_med"] = float(np.median(g5[mg5]))
                comb_i.at[k, "gm_5y_std_causal"] = float(np.std(g5[mg5], ddof=1))
            o5 = col_v["opm_use"][s5:k + 1]; mo5 = np.isfinite(o5)
            if mo5.sum() >= 3 and (cd - d5[mo5][0]) >= 500:
                comb_i.at[k, "opm_5y_min"] = float(np.min(o5[mo5]))
                comb_i.at[k, "opm_5y_std"] = float(np.std(o5[mo5], ddof=1))
            if np.isfinite(col_v["opm_use"][k]) and mo5.sum() >= 4 and (cd - d5[mo5][0]) >= 680:
                comb_i.at[k, "opm_5y_pct_causal"] = float(np.mean(o5[mo5] <= col_v["opm_use"][k]))
            e5 = col_v["ev_gp_clean"][s5:k + 1]; me5 = np.isfinite(e5) & (e5 > 0)
            if np.isfinite(col_v["ev_gp_clean"][k]) and me5.sum() >= 3 and (cd - d5[me5][0]) >= 500:
                comb_i.at[k, "val_vs_5y_med"] = float(np.clip(col_v["ev_gp_clean"][k] / np.median(e5[me5]), 0.1, 10.0))
        i = j

    inc_done = comb_i[comb_i["_is_inc"]].drop(columns=["_is_inc"])
    keep_base = df_raw[~df_raw["ticker"].isin(inc_tks)].copy()
    keep_hist = comb_i[~comb_i["_is_inc"]].drop(columns=["_is_inc"])
    return pd.concat([keep_base, keep_hist, inc_done], ignore_index=True)


def _patch_live_10b_df(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.Timestamp, str]:
    """Patch dynamic latest prices, latest 13F PM holdings, and ratios for all >=$10B stocks."""
    inc_raw: Optional[pd.DataFrame] = None
    inc_tks_list: List[str] = []
    if INC_PARQUET.exists():
        need_cols = [c for c in pq.read_schema(INC_PARQUET).names if c in (set(df_raw.columns) | {"shares", "gm_q", "opm_q"})]
        inc_raw = pd.read_parquet(INC_PARQUET, columns=need_cols)
        if len(inc_raw):
            inc_tks_list = sorted(inc_raw["ticker"].dropna().astype(str).unique().tolist())

    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        max_dt_row = con.execute("SELECT MAX(date) FROM read_parquet(?)", [str(ALL_DAILY_PATH)]).fetchone()
        if max_dt_row is None or max_dt_row[0] is None:
            raise RuntimeError(f"Empty price table: {ALL_DAILY_PATH}")
        as_of_raw = pd.Timestamp(max_dt_row[0]).tz_localize(None)
        if not isinstance(as_of_raw, pd.Timestamp) or pd.isna(as_of_raw):
            raise RuntimeError(f"Invalid max date in {ALL_DAILY_PATH}")
        as_of_dt: pd.Timestamp = as_of_raw
        as_of_str = as_of_dt.strftime("%Y-%m-%d")
        cut_7d = (as_of_dt - pd.Timedelta(days=7)).to_pydatetime()
        px_latest_df = con.execute(
            """
            SELECT ticker, arg_max(adj_close, date) AS adj_close
            FROM read_parquet(?)
            WHERE date >= CAST(? AS TIMESTAMP)
            GROUP BY ticker
            """,
            [str(ALL_DAILY_PATH), cut_7d],
        ).fetchdf()
        px_latest = px_latest_df.set_index("ticker")["adj_close"]

        if inc_tks_list:
            px_inc_df = con.execute(
                """
                SELECT date, ticker, adj_close
                FROM read_parquet(?)
                WHERE ticker IN (SELECT UNNEST(?))
                ORDER BY ticker, date
                """,
                [str(ALL_DAILY_PATH), inc_tks_list],
            ).fetchdf()
            px_inc_df["date"] = pd.to_datetime(px_inc_df["date"]).dt.tz_localize(None)
        else:
            px_inc_df = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype="object"), "adj_close": pd.Series(dtype="float64")})

        pm_q = con.execute(
            """
            WITH latest_q AS (
                SELECT MAX(CAST(report_date AS VARCHAR)) AS mq FROM read_parquet(?)
            )
            SELECT report_date, entry_td, ticker, pm_win_n_holders, pm_win_wtd_conviction,
                   pm_win_wtd_wt_increase_2q, pm_win_n_new_or_add_2q, pm_win_top5_count,
                   pm_win_holders_detail, pm_win_add_2q_detail
            FROM read_parquet(?)
            WHERE CAST(report_date AS VARCHAR) = (SELECT mq FROM latest_q)
            """,
            [str(PM_UNION_PARQUET), str(PM_UNION_PARQUET)],
        ).fetchdf()
    finally:
        con.close()

    patched = _build_live_overlay_panel(df_raw, px_inc_df, inc_raw=inc_raw)
    del px_inc_df, inc_raw
    key_cols = [
        "ticker", "end_dt", "filed_dt", "entry_dt", "in_25b_pool_all",
        "mcap_usd_b_clean", "entry_adj_close", "shares_split_adj_2026",
    ]
    d_ord = patched[key_cols].sort_values(["ticker", "end_dt", "filed_dt", "entry_dt", "in_25b_pool_all"])
    d_ord["_raw_idx"] = d_ord.index
    latest = d_ord.drop_duplicates("ticker", keep="last").copy()
    latest["close_latest"] = latest["ticker"].map(px_latest)
    mstd = latest["mcap_usd_b_clean"] * (latest["close_latest"] / latest["entry_adj_close"])
    mrec = latest["shares_split_adj_2026"] * latest["close_latest"] / 1e9
    valid_rec = mrec.notna() & (mrec < 6000.0)
    latest["mcap_glitch_recovered"] = mstd.isna() & valid_rec
    latest["mcap_live_b"] = np.where(mstd.notna(), mstd, np.where(valid_rec, mrec, np.nan))
    active_cutoff = as_of_dt - pd.Timedelta(days=435)
    act_meta = latest[(pd.to_datetime(latest["entry_dt"]) >= active_cutoff) & (latest["mcap_live_b"] >= 10.0)].copy()

    idx_a = act_meta["_raw_idx"].to_numpy()
    pm_q["ticker"] = pm_q["ticker"].astype(str).replace(v4.DUAL_CLASS_MAP)
    pm_q = pm_q.drop_duplicates("ticker", keep="last").set_index("ticker")
    pm_join = act_meta["ticker"].astype(str).replace(v4.DUAL_CLASS_MAP)
    for c in (
        "pm_win_n_holders", "pm_win_wtd_conviction", "pm_win_wtd_wt_increase_2q",
        "pm_win_n_new_or_add_2q", "pm_win_top5_count", "pm_win_holders_detail", "pm_win_add_2q_detail",
    ):
        patched.loc[idx_a, c] = pm_join.map(pm_q[c]).to_numpy()
    patched.loc[idx_a, "pm_entry_td"] = pd.to_datetime(pm_join.map(pm_q["entry_td"])).to_numpy()
    patched.loc[idx_a, "pm_report_date"] = pm_join.map(pm_q["report_date"]).to_numpy()
    patched["pm_source_v4"] = "raw_pending"
    patched.loc[idx_a, "pm_source_v4"] = "union5y10y_live"

    mc_old, ev_old = patched.loc[idx_a, "mcap_pit_clean"].to_numpy(float), patched.loc[idx_a, "ev_pit_clean"].to_numpy(float)
    mc_new = act_meta["mcap_live_b"].to_numpy(float) * 1e9
    nd = patched.loc[idx_a, "net_debt"].to_numpy(float)
    ev_new = np.where(np.isfinite(nd), np.maximum(mc_new + nd, 1e6), np.where(np.isfinite(ev_old) & (mc_old > 0), ev_old * (mc_new / mc_old), mc_new))
    patched.loc[idx_a, "entry_adj_close"] = act_meta["close_latest"].to_numpy(float)
    patched.loc[idx_a, "mcap_usd_b_clean"] = act_meta["mcap_live_b"].to_numpy(float)
    patched.loc[idx_a, "mcap_pit_clean"] = mc_new
    patched.loc[idx_a, "ev_pit_clean"] = ev_new
    ni, rv, gp, op, fcf = [patched.loc[idx_a, c].to_numpy(float) for c in ("ni_ttm", "rev_ttm", "gp_ttm", "opinc_ttm", "fcf_ttm")]
    sbc = np.maximum(np.nan_to_num(patched.loc[idx_a, "sbc_ttm"].to_numpy(float), copy=True, nan=0.0), 0.0)
    patched.loc[idx_a, "pe_clean"] = np.where(ni > 1e5, np.clip(mc_new / ni, 0.5, 500.0), np.nan)
    patched.loc[idx_a, "ev_sales_clean"] = np.where(rv > 1e5, np.clip(ev_new / rv, 0.0, 200.0), np.nan)
    patched.loc[idx_a, "ev_gp_clean"] = np.where(gp > 1e5, np.clip(ev_new / gp, 0.0, 200.0), np.nan)
    patched.loc[idx_a, "ev_ebit_clean"] = np.where(op > 1e5, np.clip(ev_new / op, 0.0, 200.0), np.nan)
    patched.loc[idx_a, "fcf_yield_clean"] = np.where(np.isfinite(fcf), np.clip(fcf / mc_new, -1.0, 1.0), np.nan)
    patched.loc[idx_a, "real_fcf_yield"] = np.where(np.isfinite(fcf), np.clip((fcf - sbc) / mc_new, -1.0, 1.0), np.nan)
    patched.loc[idx_a, "total_yield_clean"] = patched.loc[idx_a, "total_yield_clean"].to_numpy(float) * np.where(np.isfinite(mc_old) & (mc_old > 0), mc_old / mc_new, 1.0)
    patched.loc[idx_a, "val_vs_5y_med"] = patched.loc[idx_a, "val_vs_5y_med"].to_numpy(float) * np.where(np.isfinite(ev_old) & (ev_old > 0), ev_new / ev_old, 1.0)
    return patched, act_meta, idx_a, as_of_dt, as_of_str


def build_live_v4_and_radar(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build dynamic latest V4_Core >=$10B board + S1 weights + V4_Discovery_Radar."""
    mctx = v4.load_macro_ctx()
    patched, act_meta, idx_a, as_of_dt, as_of_str = _patch_live_10b_df(df_raw)
    sc_all, prep_all, _ = v4.score_universe_v4_core(
        patched, macro_ctx=mctx, live_macro_asof=as_of_dt, return_details=True,
    )
    mut_check = v4.verify_rescore_immutability(prep_all.loc[idx_a])

    prep_sub = prep_all.loc[idx_a].drop(columns=[c for c in sc_all.columns if c in prep_all.columns])
    act = pd.concat([prep_sub, sc_all.loc[idx_a]], axis=1).copy()
    act["as_of_date"] = as_of_str
    act["close_date"] = as_of_str
    act["close_latest"] = act_meta["close_latest"].to_numpy(float)
    act["mcap_live_b"] = act_meta["mcap_live_b"].to_numpy(float)
    act["mcap_tier"] = np.where(act["mcap_live_b"] >= 25.0, ">=25B", "10B_25B")
    act["mcap_glitch_recovered"] = act_meta["mcap_glitch_recovered"].to_numpy(bool)
    act["stale_xbrl_flag"] = pd.to_datetime(act["end_dt"]) < (as_of_dt - pd.Timedelta(days=100))
    act["pm_win_n_holders_live"] = np.where(act["pm_entry_td"].notna(), act["pm_win_n_holders"].fillna(0), 0).astype(int)
    act["pm_2q_add_live"] = np.where(act["pm_entry_td"].notna(), act["pm_win_n_new_or_add_2q"].fillna(0), 0).astype(int)
    act = act.sort_values(
        ["rank_eligible", "buwen_score_v4", "P2_v4", "P4_v4", "P1_v4", "P3_v4"],
        ascending=[False, False, False, False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    elig_10b = act["rank_eligible"].to_numpy(bool)
    elig_25b = elig_10b & (act["mcap_tier"] == ">=25B").to_numpy(bool)
    act["rank_v4_10b"] = np.nan
    act.loc[elig_10b, "rank_v4_10b"] = np.arange(1, int(elig_10b.sum()) + 1)
    act["rank_v4_25b"] = np.nan
    act.loc[elig_25b, "rank_v4_25b"] = np.arange(1, int(elig_25b.sum()) + 1)

    top15_25b = act[elig_25b & (act["buwen_score_v4"] >= 60.0)].head(15)
    s1_w = _compute_s1_weights(dict(zip(top15_25b["ticker"], top15_25b["buwen_score_v4"])), v4.S1_CONFIG)
    act["s1_target_weight_25b_pct"] = act["ticker"].map(lambda t: round(s1_w.get(t, 0.0) * 100.0, 2))
    act = v4.join_ssot_verdicts(act)
    act["is_foreign_xbrl"] = act["ticker"].isin(FOREIGN_SUB16_MAP)

    csv_cols = [
        "rank_v4_25b", "rank_v4_10b", "ticker", "name", "mcap_tier", "is_foreign_xbrl",
        "sub16_unrestricted", "form", "end_dt", "filed_dt", "stale_xbrl_flag", "is_blacklisted", "mcap_glitch_recovered",
        "as_of_date", "close_date", "close_latest", "mcap_live_b", "data_sufficiency", "rank_eligible", "den_p1", "den_p2", "den_p4",
        "buwen_score_v4", "buwen_tier_v4", "s1_target_weight_25b_pct",
        "P1_v4", "P2_v4", "P3_v4", "P4_v4", "G5_risk_deduct", "v4_b2_active", "rd_source_v4",
        "ANNUAL_20F_LAG_WARNING", "ZERO_PM_DECEL_TRAP_WATCH", "CYCLICAL_CONTRACTOR_TOP_WATCH", "side_panel_watch_flags",
        "cycle_supply_tag", "cycle_val_tag", "macro_regime_tag", "owner_earnings_yield",
        "capex_to_da", "cash_billings_yoy", "rev_yoy_ttm", "rev_cagr_3y_pit", "roic_ttm", "opm_5y_pct_causal",
        "pm_win_n_holders_live", "pm_2q_add_live", "pm_win_holders_detail", "ttm_bug_fixed_flag", "risk_labels",
        "ssot_status", "ssot_verdict", "ssot_f9_tier", "ssot_g_tier", "ssot_g_pct", "ssot_pass_40_gate",
        "ssot_bear_40_floor_px", "ssot_bear_downside_pct", "ssot_business_model_flags",
        "ssot_accounting_traps", "ssot_falsification_triggers", "ssot_supply_bottleneck_summary",
        "ssot_critic_verdict", "ssot_feishu_url",
    ]
    board_out = act[[c for c in csv_cols if c in act.columns]].copy()
    schemas.V4_CORE_BOARD_SCHEMA.validate(board_out, lazy=True)
    _atomic_write_csv(board_out, OUT_LIVE_CSV)

    radar_full = v4.run_v4_discovery_radar(act, top_n=None, as_of_date=as_of_str)
    if "as_of_date" not in radar_full.columns:
        if "close_date" in radar_full.columns:
            radar_full.insert(list(radar_full.columns).index("close_date"), "as_of_date", as_of_str)
        else:
            radar_full["as_of_date"] = as_of_str
    else:
        radar_full["as_of_date"] = as_of_str
    schemas.V4_DISCOVERY_RADAR_SCHEMA.validate(radar_full, lazy=True)
    _atomic_write_csv(radar_full, OUT_RADAR_CSV)
    meta = {
        "as_of_date": as_of_str,
        "live_total_ge10b": int(len(act)),
        "live_ge25b": int((act["mcap_tier"] == ">=25B").sum()),
        "live_10b_25b": int((act["mcap_tier"] == "10B_25B").sum()),
        "live_foreign_xbrl_cnt": int(act["is_foreign_xbrl"].sum()),
        "live_insufficient_data_ge10b": int((~act["rank_eligible"]).sum()),
        "radar_total_leads": int(len(radar_full)),
        "bug_c_rescore_immutability": mut_check,
    }
    return board_out, radar_full, meta


def _val_or_none(v: Any, nd: int = 2) -> Optional[float]:
    if v is None or pd.isna(v):
        return None
    f = float(v)
    return round(f, nd) if math.isfinite(f) else None


def _load_us_holdings() -> List[Dict[str, Any]]:
    """Read accounts.us.positions list from portfolio_state.json dynamically (never .items())."""
    if not PORTFOLIO_STATE.exists():
        return []
    ps = json.loads(PORTFOLIO_STATE.read_text(encoding="utf-8"))
    positions = ps.get("accounts", {}).get("us", {}).get("positions", [])
    if not isinstance(positions, list):
        return []
    out: List[Dict[str, Any]] = []
    for pos in positions:
        if not isinstance(pos, dict):
            continue
        tk = str(pos.get("ticker", "")).upper().strip()
        sh = float(pos.get("shares", 0) or 0)
        if tk and abs(sh) > 0:
            out.append(pos)
    return out


def _build_brief_data(board: pd.DataFrame, radar: pd.DataFrame, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble Top-5 divergence & dynamic per-holding V4 + same-sector Top-3 peer brief."""
    holdings = _load_us_holdings()
    b_map: Dict[str, Dict[str, Any]] = {}
    for row in board.to_dict("records"):
        tk_s = str(row["ticker"]).upper().strip()
        b_map[tk_s] = row
        b_map.setdefault(v4.DUAL_CLASS_MAP.get(tk_s, tk_s), row)

    held_canon = {v4.DUAL_CLASS_MAP.get(str(p["ticker"]).upper().strip(), str(p["ticker"]).upper().strip()) for p in holdings}
    held_raw = {str(p["ticker"]).upper().strip() for p in holdings}
    held_all = held_raw | held_canon

    # 1. Top 5 V4 Core >=25B Top 15 non-held high-score tickers
    top15_25b = board[board["rank_v4_25b"].notna() & (board["rank_v4_25b"] <= 15)].sort_values("rank_v4_25b")
    unheld_top5 = []
    for r in top15_25b.to_dict("records"):
        tk = str(r["ticker"]).upper().strip()
        if tk in held_all or v4.DUAL_CLASS_MAP.get(tk, tk) in held_all:
            continue
        unheld_top5.append({
            "ticker": tk, "rank_v4_25b": int(r["rank_v4_25b"]),
            "buwen_score_v4": _val_or_none(r.get("buwen_score_v4")),
            "mcap_live_b": _val_or_none(r.get("mcap_live_b"), 1),
            "sub16_unrestricted": _safe_str(r.get("sub16_unrestricted")),
            "side_panel_watch_flags": _safe_str(r.get("side_panel_watch_flags")),
            "ssot_verdict": _safe_str(r.get("ssot_verdict"), "") or None,
        })
        if len(unheld_top5) >= 5:
            break

    # 2. Per-holding audit & same sub16_unrestricted Top 3 peers
    elig_board = board[board["rank_eligible"] == True].copy()
    peer_groups = {
        sec: grp.sort_values("buwen_score_v4", ascending=False).head(3).to_dict("records")
        for sec, grp in elig_board.groupby("sub16_unrestricted")
    }
    holding_audits: List[Dict[str, Any]] = []
    for pos in sorted(holdings, key=lambda x: float(x.get("market_value") or 0.0), reverse=True):
        tk = str(pos["ticker"]).upper().strip()
        canon = v4.DUAL_CLASS_MAP.get(tk, tk)
        r = b_map.get(tk) if tk in b_map else b_map.get(canon)
        sec = _safe_str(r.get("sub16_unrestricted")) if r is not None else ""
        peers = []
        if sec and sec in peer_groups:
            for pr in peer_groups[sec]:
                ptk = str(pr["ticker"]).upper().strip()
                peers.append({
                    "ticker": ptk, "buwen_score_v4": _val_or_none(pr.get("buwen_score_v4")),
                    "rank_v4_10b": int(pr["rank_v4_10b"]) if pd.notna(pr.get("rank_v4_10b")) else None,
                    "mcap_live_b": _val_or_none(pr.get("mcap_live_b"), 1),
                    "is_held": (ptk in held_all or v4.DUAL_CLASS_MAP.get(ptk, ptk) in held_all),
                })
        w_flags = _safe_str(r.get("side_panel_watch_flags")) if r is not None else "NOT_ON_10B_BOARD"
        r_labels = _safe_str(r.get("risk_labels")) if r is not None else ""
        holding_audits.append({
            "ticker": tk,
            "portfolio_pct": _val_or_none((pos.get("portfolio_pct") or 0.0) * 100.0, 1),
            "market_value_usd": _val_or_none(pos.get("market_value"), 0),
            "close_latest": _val_or_none(r.get("close_latest"), 2) if r is not None else _val_or_none(pos.get("current_price"), 2),
            "mcap_live_b": _val_or_none(r.get("mcap_live_b"), 1) if r is not None else None,
            "sub16_unrestricted": sec,
            "buwen_score_v4": _val_or_none(r.get("buwen_score_v4")) if r is not None else None,
            "buwen_tier_v4": _safe_str(r.get("buwen_tier_v4")) if r is not None else "NOT_ON_10B_BOARD",
            "rank_v4_25b": int(r["rank_v4_25b"]) if (r is not None and pd.notna(r.get("rank_v4_25b"))) else None,
            "rank_v4_10b": int(r["rank_v4_10b"]) if (r is not None and pd.notna(r.get("rank_v4_10b"))) else None,
            "P1_v4": _val_or_none(r.get("P1_v4")) if r is not None else None,
            "P2_v4": _val_or_none(r.get("P2_v4")) if r is not None else None,
            "P3_v4": _val_or_none(r.get("P3_v4")) if r is not None else None,
            "P4_v4": _val_or_none(r.get("P4_v4")) if r is not None else None,
            "G5_risk_deduct": _val_or_none(r.get("G5_risk_deduct")) if r is not None else None,
            "data_sufficiency": _safe_str(r.get("data_sufficiency")) if r is not None else "NOT_ON_10B_BOARD",
            "side_panel_watch_flags": w_flags,
            "risk_labels": r_labels,
            "stale_xbrl_flag": bool(r.get("stale_xbrl_flag")) if (r is not None and pd.notna(r.get("stale_xbrl_flag"))) else False,
            "ssot_status": None if (r is None or pd.isna(r.get("ssot_status"))) else str(r.get("ssot_status")),
            "ssot_verdict": None if (r is None or pd.isna(r.get("ssot_verdict"))) else str(r.get("ssot_verdict")),
            "ssot_f9_tier": None if (r is None or pd.isna(r.get("ssot_f9_tier"))) else str(r.get("ssot_f9_tier")),
            "ssot_g_tier": None if (r is None or pd.isna(r.get("ssot_g_tier"))) else str(r.get("ssot_g_tier")),
            "ssot_pass_40_gate": None if (r is None or pd.isna(r.get("ssot_pass_40_gate"))) else bool(r.get("ssot_pass_40_gate")),
            "sector_top3_peers": peers,
        })

    def _div_key(item: Dict[str, Any]) -> Tuple[int, float]:
        sc = item["buwen_score_v4"]
        has_warn = bool(item["side_panel_watch_flags"] or item["risk_labels"] or item["stale_xbrl_flag"])
        if sc is None:
            return (0, -1.0)
        return (1 if (sc < 65.0 or has_warn) else 2, sc)

    held_div_top5 = sorted(holding_audits, key=_div_key)[:5]
    return {
        "generated_at": datetime.now(TZ_BJ).isoformat(timespec="seconds"),
        "as_of_date": meta["as_of_date"],
        "universe_summary": meta,
        "holdings_count": len(holding_audits),
        "held_tickers": [h["ticker"] for h in holding_audits],
        "top5_divergence": {
            "v4_top15_unheld_top5": unheld_top5,
            "held_low_or_warn_top5": held_div_top5,
        },
        "holdings_peer_audit": holding_audits,
        "radar_top15_tickers": radar.head(15)["ticker"].tolist() if len(radar) else [],
        "note": "纯信息与同行对标，零交易指令。",
    }


def _render_brief_md(brief: Dict[str, Any]) -> str:
    """Render plain-Chinese weekly V4 divergence and peer comparison brief."""
    meta = brief["universe_summary"]
    lines = [
        f"# 美股 V4 周度持仓对标简报（收盘日 {brief['as_of_date']}）",
        "",
        f"生成时间：{brief['generated_at']} | 10B+ 覆盖 {meta['live_total_ge10b']} 只（25B+ {meta['live_ge25b']} 只 / 10B 至 25B {meta['live_10b_25b']} 只 / 外国 20F/40F/6K {meta['live_foreign_xbrl_cnt']} 只） | 当前美股持仓 {brief['holdings_count']} 只（{', '.join(brief['held_tickers'])}）",
        "",
        "> 纯信息与同赛道对比，不含任何交易指令。",
        "",
        "## 一、Top 5 高分歧清单",
        "",
        "### 1.1 V4 Core 25B+ Top 15 中未持仓高分标的（前 5）",
        "| 排名 | Ticker | V4 得分 | 市值(B) | 赛道 | 警告标签 | SSOT 裁决 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in brief["top5_divergence"]["v4_top15_unheld_top5"]:
        lines.append(
            f"| {r['rank_v4_25b']} | {r['ticker']} | {r['buwen_score_v4']} | {r['mcap_live_b']} | {r['sub16_unrestricted']} | {r['side_panel_watch_flags'] or '无'} | {r['ssot_verdict'] or '未入库'} |"
        )
    lines.extend([
        "",
        "### 1.2 当前持仓中 V4 得分偏低或带警告标的（前 5）",
        "| Ticker | 仓位(%) | V4 得分 | 25B 排名 | 10B 排名 | 警告与风险标签 | SSOT 裁决 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for h in brief["top5_divergence"]["held_low_or_warn_top5"]:
        warns = "；".join(x for x in (h["side_panel_watch_flags"], h["risk_labels"]) if x) or "无"
        sc_s = str(h["buwen_score_v4"]) if h["buwen_score_v4"] is not None else "INSUFFICIENT_DATA"
        lines.append(
            f"| {h['ticker']} | {h['portfolio_pct']} | {sc_s} | {h['rank_v4_25b'] or '无'} | {h['rank_v4_10b'] or '无'} | {warns} | {h['ssot_verdict'] or '未入库'} |"
        )
    lines.extend([
        "",
        "## 二、当前持仓 V4 得分、警告与同赛道 Top 3 对标",
        "| Ticker | 仓位(%) | 收盘价 | 市值(B) | 赛道 | V4 得分(25B/10B) | P1/P2/P3/P4/G5 | 警告标签 | SSOT 裁决 | 同赛道 V4 Top 3 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for h in brief["holdings_peer_audit"]:
        sc_s = f"{h['buwen_score_v4']}" if h["buwen_score_v4"] is not None else "NaN"
        rk_s = f"{h['rank_v4_25b'] or '无'}/{h['rank_v4_10b'] or '无'}"
        p_str = "/".join(str(h[k]) if h[k] is not None else "NaN" for k in ("P1_v4", "P2_v4", "P3_v4", "P4_v4", "G5_risk_deduct"))
        warns = "；".join(x for x in (h["side_panel_watch_flags"], h["risk_labels"]) if x) or "无"
        peers_s = " / ".join(f"{p['ticker']}({p['buwen_score_v4']}{'*' if p['is_held'] else ''})" for p in h["sector_top3_peers"]) or "无"
        ssot_s = f"{h['ssot_verdict'] or '未入库'}" + (f" ({h['ssot_f9_tier']}/{h['ssot_g_tier']})" if h["ssot_f9_tier"] else "")
        lines.append(
            f"| {h['ticker']} | {h['portfolio_pct']} | {h['close_latest']} | {h['mcap_live_b']} | {h['sub16_unrestricted']} | {sc_s} ({rk_s}) | {p_str} | {warns} | {ssot_s} | {peers_s} |"
        )
    return "\n".join(lines) + "\n"


def run_weekly_v4_refresh() -> Dict[str, Any]:
    """Execute full self-contained V4_Core + V4_Discovery_Radar + Portfolio Peer Brief refresh."""
    t0 = time.time()
    df_raw = fn.load_master_with_sec_tags(columns=V4_LIVE_MASTER_COLS)
    board, radar, meta = build_live_v4_and_radar(df_raw)
    brief = _build_brief_data(board, radar, meta)
    brief_md = _render_brief_md(brief)
    _atomic_write_text(json.dumps(brief, ensure_ascii=False, indent=2) + "\n", OUT_BRIEF_JSON)
    _atomic_write_text(brief_md, OUT_BRIEF_MD)
    return {
        "updated_at": brief["generated_at"],
        "elapsed_s": round(time.time() - t0, 1),
        "as_of_date": meta["as_of_date"],
        "live_total_ge10b": meta["live_total_ge10b"],
        "live_ge25b": meta["live_ge25b"],
        "live_10b_25b": meta["live_10b_25b"],
        "live_foreign_xbrl_cnt": meta["live_foreign_xbrl_cnt"],
        "radar_total_leads": meta["radar_total_leads"],
        "holdings_count": brief["holdings_count"],
        "held_tickers": brief["held_tickers"],
        "top15_25b_tickers": board[board["rank_v4_25b"].notna() & (board["rank_v4_25b"] <= 15)]["ticker"].tolist(),
        "outputs": {
            "core_board_csv": str(OUT_LIVE_CSV),
            "discovery_radar_csv": str(OUT_RADAR_CSV),
            "peer_brief_md": str(OUT_BRIEF_MD),
            "peer_brief_json": str(OUT_BRIEF_JSON),
        },
        "bug_c_passed": meta["bug_c_rescore_immutability"]["passed"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    res = run_weekly_v4_refresh()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())







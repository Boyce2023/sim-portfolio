#!/usr/bin/env python3
"""
Production V3_4P_Final Unified 4-Pillar Buy-Side Scoring Engine (`buwen_v3_4p_final_engine.py`).

Single-source, strictly Point-in-Time (PIT), causal scoring engine used identically
by the 30Y backtest, 15-date physical truncation audits, and live 2026-12-04 board scoring.

Core Design:
  - Main Score = 4 Equal Integer Pillars {1, 1, 1, 1} = 25/25/25/25 (P1, P2, P3, P4) + G5_continuous (0 to -25 pts).
  - Slimmed to 22 monotonic/clean PWL sub-expressions (<= 24 AST cap) for high DOF (n_trades/subexpr >= 4.5).
  - Zero double-penalty, zero binary veto cliffs, zero ML black-box rules.
  - Strictly causal Hygiene 1A/1B repairs (never overwrites rev_yoy_ttm/gp_yoy_ttm on pre-bug rows).
  - Independent `cycle_status_panel` side-panel (NEVER mixed into main 25/25/25/25 score).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OPS_DIR = Path(__file__).resolve().parent
HOT_DEPS = ROOT / "sim-portfolio/data/us_hot_deps"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

from financial_normalizer_pit import FIN_REIT_SECTOR, normalize_financials_pit  # noqa: E402

V3_4P_WEIGHTS: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
PM_START_DT = pd.Timestamp("2002-05-28")
XBRL_START_DT = pd.Timestamp("2009-01-01")

TECH_SEMI_BUCKETS = {
    "01_半导体与设备",
    "02_硬件通信与算力基建",
    "03_企业软件与网安",
    "04_互联网平台与数字媒体",
}
SEMI_HW_BUCKETS = {"01_半导体与设备", "02_硬件通信与算力基建"}
PHYS_CYC_BUCKETS = {
    "08_航空航天与国防军工",
    "09_电网电气暖通与机电",
    "10_工业机械运输与分销",
    "13_油气管道与大宗材料",
    "14_公用事业与独立发电",
}

MACRO_PIT_PATH = ROOT / "sim-portfolio/backtest/2026-11-09-us-earnings-macro-30y/data/macro_pit_daily_1990_2026.parquet"
MACRO_MONTHLY_PATH = HOT_DEPS / "macro_assets_monthly_1971_2026.parquet"
SEMI_PPI_PATH = ROOT / "sim-portfolio/data/us_price_db/macro/PCU334413334413.parquet"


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


def _wres_pts(n: int, pairs: List[Tuple[np.ndarray, float]], min_wt: float) -> np.ndarray:
    """Weighted rescaling for sub-scores scaled on [0, wt] summing to 100."""
    num, den = np.zeros(n, dtype=float), np.zeros(n, dtype=float)
    for arr, wt in pairs:
        ok = np.isfinite(arr)
        num[ok] += arr[ok]
        den[ok] += wt
    out = np.full(n, np.nan, dtype=float)
    ok = den >= min_wt
    out[ok] = np.clip((num[ok] / den[ok]) * 100.0, 0.0, 100.0)
    return out


def _safe_arr(df: pd.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy(dtype=float, copy=False)
    return np.full(len(df), fill, dtype=float)


def load_macro_ctx() -> pd.DataFrame:
    """Load strictly PIT macro context (ALFRED daily + PIT TCU + 45d-lagged Semi PPI)."""
    m_day = pd.read_parquet(MACRO_PIT_PATH)
    m_day["date"] = pd.to_datetime(m_day["date"]).dt.tz_localize(None)
    m_day = m_day.sort_values("date").reset_index(drop=True)
    m_day["baa10y_6m_max"] = m_day["baa10y"].rolling(126, min_periods=20).max()
    m_day["baa10y_from_6m_peak"] = m_day["baa10y"] - m_day["baa10y_6m_max"]

    m_mon = pd.read_parquet(MACRO_MONTHLY_PATH).reset_index()
    dc = [c for c in m_mon.columns if "date" in c.lower() or c == "index"][0]
    m_mon["date"] = pd.to_datetime(m_mon[dc]).dt.tz_localize(None)
    tcu_df = m_mon[["date", "pit_tcu"]].dropna().sort_values("date")

    sppi = pd.read_parquet(SEMI_PPI_PATH).reset_index()
    sc = [c for c in sppi.columns if "date" in c.lower() or c == "index"][0]
    sppi["date"] = pd.to_datetime(sppi[sc]).dt.tz_localize(None) + pd.Timedelta(days=45)
    sppi = sppi.sort_values("date").reset_index(drop=True)
    sppi["semi_ppi_yoy"] = sppi["value"].pct_change(12) * 100.0
    sppi["semi_ppi_yoy_chg_6m"] = sppi["semi_ppi_yoy"] - sppi["semi_ppi_yoy"].shift(6)

    keep_cols = [
        "date", "dgs10", "dff", "baa10y", "baa10y_from_6m_peak", "cpi_yoy_pit",
        "cpilfesl_yoy_pit", "neworder_yoy_pit", "drtscilm_pit", "dgs10_chg_126d", "dff_chg_126d",
    ]
    ctx = pd.merge_asof(m_day[keep_cols], tcu_df, on="date", direction="backward")
    return pd.merge_asof(ctx, sppi[["date", "semi_ppi_yoy", "semi_ppi_yoy_chg_6m"]], on="date", direction="backward")


def compute_causal_top200_flag(df: pd.DataFrame, top_n: int = 200, active_days: int = 480) -> np.ndarray:
    """Strictly causal Dynamic Top-N Market Cap universe flag per row `entry_dt`."""
    n = len(df)
    edts = pd.to_datetime(df["entry_dt"]).to_numpy("datetime64[D]").astype(np.int64)
    tks = df["ticker"].to_numpy()
    mcs = df["mcap_usd_b_clean"].to_numpy(float) if "mcap_usd_b_clean" in df.columns else (_safe_arr(df, "mcap_pit_clean") / 1e9)
    order = np.argsort(edts, kind="mergesort")
    out = np.zeros(n, dtype=bool)
    latest_tk: Dict[Any, Tuple[int, float]] = {}
    idx_ptr = 0
    while idx_ptr < n:
        cur_d = edts[order[idx_ptr]]
        end_ptr = idx_ptr
        while end_ptr < n and edts[order[end_ptr]] == cur_d:
            ri = order[end_ptr]
            mv = mcs[ri]
            if np.isfinite(mv) and mv > 0:
                latest_tk[tks[ri]] = (int(cur_d), float(mv))
            end_ptr += 1
        cutoff = int(cur_d) - active_days
        for k in [k for k, (dt_k, _) in latest_tk.items() if dt_k < cutoff]:
            del latest_tk[k]
        top_set = set(latest_tk.keys()) if len(latest_tk) <= top_n else {
            k for k, _ in sorted(latest_tk.items(), key=lambda kv: kv[1][1], reverse=True)[:top_n]
        }
        for pos in range(idx_ptr, end_ptr):
            if tks[order[pos]] in top_set:
                out[order[pos]] = True
        idx_ptr = end_ptr
    return out


def _is_1a_double_count(
    q1: float, q2: float, q3: float, v: float, tr: float, pttm: float, pq4: float,
    mult_med: float, mult_max: float, q4_lo: float, empty_med: float, r_lo: float, r_hi: float,
) -> Optional[float]:
    """Return implied Q4 if 10-K annual figure was mistakenly summed as Q4 in TTM, else None."""
    if not all(np.isfinite(x) and x > 0 for x in (q1, q2, q3, v, tr, pttm)):
        return None
    s3 = q1 + q2 + q3
    med3, max3 = float(np.median([q1, q2, q3])), float(max(q1, q2, q3))
    q4_imp = v - s3
    pq_ok = (v >= 2.3 * pq4) if np.isfinite(pq4) else (v >= empty_med * med3)
    if (
        (v >= mult_med * med3) and (v >= mult_max * max3) and (q4_lo * med3 <= q4_imp <= 1.85 * max3)
        and pq_ok and (r_lo <= v / pttm <= r_hi) and (tr > 1.30 * v) and (abs(tr - (s3 + v)) / max(abs(tr), 1.0) < 0.08)
    ):
        return float(q4_imp)
    return None


def _clean_ttm_anomalies_causal(d: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Strictly causal Hygiene 1A & 1B repairs; NEVER overwrites rev_yoy_ttm/gp_yoy_ttm on non-bug rows."""
    n = len(d)
    tks, forms, era = d["ticker"].to_numpy(), d["form"].astype(str).to_numpy(), d["source_era"].astype(str).to_numpy()
    edts = pd.to_datetime(d["end_dt"]).to_numpy("datetime64[D]").astype(np.int64)
    rev_q, rev_ttm = _safe_arr(d, "rev").copy(), _safe_arr(d, "rev_ttm").copy()
    gp_q, gp_ttm = _safe_arr(d, "gp").copy(), _safe_arr(d, "gp_ttm").copy()
    op_q, op_ttm = _safe_arr(d, "opinc").copy(), _safe_arr(d, "opinc_ttm").copy()
    fixed_flag = np.zeros(n, dtype=bool)
    rev_fixed = np.zeros(n, dtype=bool)
    gp_fixed = np.zeros(n, dtype=bool)
    logs: List[Dict[str, Any]] = []

    i = 0
    while i < n:
        tk = tks[i]
        j = i + 1
        while j < n and tks[j] == tk:
            j += 1
        rev_fix_end = gp_fix_end = op_fix_end = -1
        for k in range(i, j):
            if era[k] != "xbrl_2009_2026":
                continue
            gaps_ok = (k - i >= 3) and all(60 <= (edts[k - p] - edts[k - p - 1]) <= 130 for p in (0, 1, 2))
            no_prev_10k = gaps_ok and not any(forms[k - p].startswith("10-K") for p in (1, 2, 3))
            is_10k = forms[k].startswith("10-K") and no_prev_10k

            if is_10k:
                pq4 = rev_q[k - 4] if (k - i >= 4 and np.isfinite(rev_q[k - 4]) and rev_q[k - 4] > 0) else np.nan
                q4_r = _is_1a_double_count(rev_q[k-3], rev_q[k-2], rev_q[k-1], rev_q[k], rev_ttm[k], rev_ttm[k-1], pq4, 2.8, 2.3, 0.35, 3.2, 0.68, 1.65)
                if q4_r is not None:
                    logs.append({"bug": "1A_rev", "ticker": str(tk), "end_dt": str(pd.Timestamp(d["end_dt"].iloc[k]).date()), "raw_ttm_m": round(rev_ttm[k]/1e6, 1), "fixed_ttm_m": round(rev_q[k]/1e6, 1)})
                    rev_ttm[k], rev_q[k], rev_fix_end = rev_q[k], q4_r, k + 3
                    fixed_flag[k] = rev_fixed[k] = True
            if k <= rev_fix_end and gaps_ok and np.all(np.isfinite(rev_q[k - 3 : k + 1])):
                rev_ttm[k] = float(np.sum(rev_q[k - 3 : k + 1]))
                fixed_flag[k] = rev_fixed[k] = True

            if is_10k:
                pq4 = gp_q[k - 4] if (k - i >= 4 and np.isfinite(gp_q[k - 4]) and gp_q[k - 4] > 0) else np.nan
                q4_g = _is_1a_double_count(gp_q[k-3], gp_q[k-2], gp_q[k-1], gp_q[k], gp_ttm[k], gp_ttm[k-1], pq4, 2.8, 2.3, 0.35, 3.2, 0.68, 1.65)
                if q4_g is not None:
                    logs.append({"bug": "1A_gp", "ticker": str(tk), "end_dt": str(pd.Timestamp(d["end_dt"].iloc[k]).date()), "raw_ttm_m": round(gp_ttm[k]/1e6, 1), "fixed_ttm_m": round(gp_q[k]/1e6, 1)})
                    gp_ttm[k], gp_q[k], gp_fix_end = gp_q[k], q4_g, k + 3
                    fixed_flag[k] = gp_fixed[k] = True
            if gaps_ok and np.isfinite(gp_q[k]) and np.isfinite(rev_q[k]) and rev_q[k] > 0:
                gms = [gp_q[p] / rev_q[p] for p in range(max(i, k - 8), k) if np.isfinite(gp_q[p]) and np.isfinite(rev_q[p]) and rev_q[p] > 0 and 0.0 <= gp_q[p] <= rev_q[p]]
                if gms:
                    gm_med = float(np.median(gms[-4:]))
                    g_prev, r_prev = gp_q[k - 3 : k], rev_q[k - 3 : k]
                    if np.all(np.isfinite(g_prev)) and np.all(np.isfinite(r_prev)) and np.median(g_prev) > 0 and np.median(r_prev) > 0:
                        if ((gp_q[k] > rev_q[k] * 1.01) or (gp_q[k] > 0.96 * rev_q[k] and gm_med < 0.70)) and gp_q[k] >= 1.8 * float(np.median(g_prev)) and rev_q[k] >= 0.5 * float(np.median(r_prev)):
                            gp_new = rev_q[k] * gm_med
                            logs.append({"bug": "1B_gp_gt_rev", "ticker": str(tk), "end_dt": str(pd.Timestamp(d["end_dt"].iloc[k]).date()), "raw_q_m": round(gp_q[k]/1e6, 1), "fixed_q_m": round(gp_new/1e6, 1)})
                            gp_q[k], gp_fix_end = gp_new, max(gp_fix_end, k + 3)
                            fixed_flag[k] = gp_fixed[k] = True
            if k <= gp_fix_end and gaps_ok and np.all(np.isfinite(gp_q[k - 3 : k + 1])):
                gp_ttm[k] = float(np.sum(gp_q[k - 3 : k + 1]))
                fixed_flag[k] = gp_fixed[k] = True

            if is_10k:
                rk_ok = np.isfinite(rev_q[k]) and np.all(np.isfinite(rev_q[k - 3 : k])) and np.median(rev_q[k - 3 : k]) > 0 and (rev_q[k] / float(np.median(rev_q[k - 3 : k])) < 1.45)
                if rk_ok:
                    pq4 = op_q[k - 4] if (k - i >= 4 and np.isfinite(op_q[k - 4]) and op_q[k - 4] > 0) else np.nan
                    q4_o = _is_1a_double_count(op_q[k-3], op_q[k-2], op_q[k-1], op_q[k], op_ttm[k], op_ttm[k-1], pq4, 3.0, 2.4, 0.40, 3.3, 0.72, 1.45)
                    if q4_o is not None:
                        logs.append({"bug": "1A_opinc", "ticker": str(tk), "end_dt": str(pd.Timestamp(d["end_dt"].iloc[k]).date()), "raw_ttm_m": round(op_ttm[k]/1e6, 1), "fixed_ttm_m": round(op_q[k]/1e6, 1)})
                        op_ttm[k], op_q[k], op_fix_end = op_q[k], q4_o, k + 3
                        fixed_flag[k] = True
            if k <= op_fix_end and gaps_ok and np.all(np.isfinite(op_q[k - 3 : k + 1])):
                op_ttm[k] = float(np.sum(op_q[k - 3 : k + 1]))
                fixed_flag[k] = True
        i = j

    d["rev_clean"], d["rev_ttm"] = rev_q, rev_ttm
    d["gp_clean"], d["gp_ttm"] = gp_q, gp_ttm
    d["opinc_clean"], d["opinc_ttm"] = op_q, op_ttm
    d["ttm_bug_fixed_flag"] = fixed_flag

    if fixed_flag.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            ev, assets = _safe_arr(d, "ev_pit_clean"), _safe_arr(d, "assets")
            m = fixed_flag
            d.loc[m, "ev_sales_clean"] = np.where((ev[m] > 0) & (rev_ttm[m] > 1e5), np.clip(ev[m] / rev_ttm[m], 0.0, 200.0), d.loc[m, "ev_sales_clean"])
            d.loc[m, "ev_gp_clean"] = np.where((ev[m] > 0) & (gp_ttm[m] > 1e5), np.clip(ev[m] / gp_ttm[m], 0.0, 200.0), d.loc[m, "ev_gp_clean"])
            d.loc[m, "ev_ebit_clean"] = np.where((ev[m] > 0) & (op_ttm[m] > 1e5), np.clip(ev[m] / op_ttm[m], 0.0, 200.0), d.loc[m, "ev_ebit_clean"])
            d.loc[m, "gm_ttm"] = np.where(rev_ttm[m] > 1e5, np.clip(gp_ttm[m] / rev_ttm[m], -2.0, 1.0), d.loc[m, "gm_ttm"])
            d.loc[m, "opm_ttm"] = np.where(rev_ttm[m] > 1e5, np.clip(op_ttm[m] / rev_ttm[m], -5.0, 1.5), d.loc[m, "opm_ttm"])
            d.loc[m, "gm_use"] = np.where(np.isfinite(d.loc[m, "gm_ttm"]), d.loc[m, "gm_ttm"], d.loc[m, "gm_use"])
            d.loc[m, "opm_use"] = np.where(np.isfinite(d.loc[m, "opm_ttm"]), d.loc[m, "opm_ttm"], d.loc[m, "opm_use"])
            d.loc[m, "gp_to_assets"] = np.where((assets[m] > 0) & np.isfinite(gp_ttm[m]), np.clip(gp_ttm[m] / assets[m], -1.0, 3.0), d.loc[m, "gp_to_assets"])
            ry_col, gy_col = d.columns.get_loc("rev_yoy_ttm"), d.columns.get_loc("gp_yoy_ttm")
            for tk in set(tks[rev_fixed | gp_fixed].tolist()):
                idxs = np.where(tks == tk)[0]
                for p_i in range(len(idxs)):
                    k = idxs[p_i]
                    cd = edts[k]
                    best_1y, best_d1 = -1, 1e9
                    for q_i in range(p_i - 1, -1, -1):
                        p = idxs[q_i]
                        if edts[p] < cd - 430:
                            break
                        if edts[p] <= cd - 300:
                            dist = abs((cd - edts[p]) - 365.25)
                            if dist < best_d1:
                                best_d1, best_1y = dist, p
                    if best_1y >= 0:
                        if (rev_fixed[k] or rev_fixed[best_1y]) and np.isfinite(rev_ttm[k]) and np.isfinite(rev_ttm[best_1y]) and rev_ttm[best_1y] > 1e5:
                            d.iat[k, ry_col] = float(np.clip(rev_ttm[k] / rev_ttm[best_1y] - 1.0, -0.95, 5.0))
                        if (gp_fixed[k] or gp_fixed[best_1y]) and np.isfinite(gp_ttm[k]) and np.isfinite(gp_ttm[best_1y]) and gp_ttm[best_1y] > 1e5:
                            d.iat[k, gy_col] = float(np.clip(gp_ttm[k] / gp_ttm[best_1y] - 1.0, -0.95, 5.0))
    return d, logs


def _add_causal_cycle_features(
    d: pd.DataFrame, macro_ctx: pd.DataFrame, live_macro_asof: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute causal asset_g1y, CapEx ratios, and strictly PIT backward macro context for side-panel."""
    n = len(d)
    d = d.sort_values(["ticker", "entry_dt", "filed_dt", "end_dt", "_v3_orig_pos"]).reset_index(drop=True)
    tks = d["ticker"].to_numpy()
    edts = pd.to_datetime(d["end_dt"]).to_numpy("datetime64[D]").astype(np.int64)
    assets, rev_ttm, cap_ttm, ocf_ttm = _safe_arr(d, "assets"), _safe_arr(d, "rev_ttm"), _safe_arr(d, "capex_ttm"), _safe_arr(d, "ocf_ttm")
    with np.errstate(divide="ignore", invalid="ignore"):
        d["capex_to_rev"] = np.where(rev_ttm > 1e5, cap_ttm / rev_ttm, np.nan)
        d["capex_to_ocf"] = np.where((ocf_ttm <= 0) & (cap_ttm > 0), 3.0, np.where(ocf_ttm > 1e5, cap_ttm / ocf_ttm, np.nan))
    asset_g1y = np.full(n, np.nan, dtype=float)
    i = 0
    while i < n:
        tk = tks[i]
        j = i + 1
        while j < n and tks[j] == tk:
            j += 1
        for k in range(i, j):
            cd = edts[k]
            if np.isfinite(assets[k]) and assets[k] > 0:
                best_p, best_dist = -1, 1e9
                for p in range(k - 1, i - 1, -1):
                    dp = edts[p]
                    if dp < cd - 430:
                        break
                    if dp <= cd - 300 and np.isfinite(assets[p]) and assets[p] > 0:
                        dist = abs((cd - dp) - 365.25)
                        if dist < best_dist:
                            best_dist, best_p = dist, p
                if best_p >= 0:
                    asset_g1y[k] = float(np.clip(assets[k] / assets[best_p] - 1.0, -0.8, 3.0))
        i = j
    d["asset_g1y"] = asset_g1y

    m_cols = [c for c in macro_ctx.columns if c != "date"]
    d = d.drop(columns=[c for c in m_cols + ["macro_dt"] if c in d.columns], errors="ignore")
    m_sub = macro_ctx.sort_values("date").copy()
    if live_macro_asof is not None:
        m_sub = m_sub[m_sub["date"] <= pd.Timestamp(live_macro_asof)]
    d["_macro_join_dt"] = pd.to_datetime(d["entry_dt"]).dt.tz_localize(None)
    if live_macro_asof is not None:
        d = d.sort_values(["ticker", "entry_dt", "filed_dt", "end_dt", "_v3_orig_pos"]).reset_index(drop=True)
        d.loc[~d.duplicated("ticker", keep="last"), "_macro_join_dt"] = pd.Timestamp(live_macro_asof)
    d = pd.merge_asof(
        d.sort_values("_macro_join_dt"), m_sub.rename(columns={"date": "macro_dt"}),
        left_on="_macro_join_dt", right_on="macro_dt", direction="backward",
    ).drop(columns=["_macro_join_dt"])
    return d.sort_values("_v3_orig_pos").reset_index(drop=True)


def _compute_p1_p2_p3_p4(d: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute slimmed IS-locked P1..P4 (18 total _pwl calls across 4 equal pillars)."""
    n = len(d)
    sec = d["sub16_unrestricted"].astype(str)
    is_tech = sec.isin(TECH_SEMI_BUCKETS).to_numpy(bool)
    is_semi = sec.isin(SEMI_HW_BUCKETS).to_numpy(bool)
    is_phys = sec.isin(PHYS_CYC_BUCKETS).to_numpy(bool)
    is_fin = (sec == FIN_REIT_SECTOR).to_numpy(bool)
    op_a = _safe_arr(d, "opinc_ttm") / np.where(_safe_arr(d, "assets") != 0, _safe_arr(d, "assets"), np.nan)

    # ── P1: Quality & Capital Allocation (5 _pwl calls; includes Normalization #1 roic_ex_goodwill) ──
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

    org_eff = _coalesce([_safe_arr(d, "organic_compound_rate"), _safe_arr(d, "rev_cagr_3y_pit"), _safe_arr(d, "rev_yoy_ttm")])
    p1_org = _pwl(org_eff, [-0.02, 0.02, 0.06, 0.12, 0.20, 0.30], [0.0, 6.0, 12.0, 18.0, 21.0, 22.0])
    p1 = np.where(np.isfinite(r1 := _wres_pts(n, [(p1_gpa, 20.0), (p1_roic, 22.0), (p1_gms, 16.0), (p1_cap, 20.0), (p1_org, 22.0)], 20.0)), r1, 50.0)

    # ── P2: Innovation, Moat & Organic Growth (5 _pwl calls; includes Normalization #2 cash_billings_yoy) ──
    is_xbrl09 = (pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[ns]") >= np.datetime64(XBRL_START_DT)) & (d["source_era"].astype(str).to_numpy() == "xbrl_2009_2026")
    p2_rd = _pwl(np.where(is_xbrl09, np.nan_to_num(_safe_arr(d, "rd_to_rev_ttm"), nan=0.0), np.nan), [0.0, 0.01, 0.04, 0.08, 0.12, 0.16, 0.24, 0.35], [0.0, 3.0, 12.0, 21.0, 25.0, 25.0, 16.0, 8.0])
    p2_def = _pwl(np.where(is_xbrl09, np.nan_to_num(_safe_arr(d, "deferred_rev_yoy"), nan=-0.20), np.nan), [-0.15, -0.02, 0.0, 0.05, 0.15, 0.35], [0.0, 2.0, 4.0, 9.0, 14.0, 15.0])
    p2_gm = _pwl(_coalesce([_safe_arr(d, "gm_5y_med"), _safe_arr(d, "gm_use"), _safe_arr(d, "opm_use") * 2.2]), [0.15, 0.30, 0.50, 0.65, 0.80], [0.0, 4.0, 10.0, 14.0, 15.0])
    cb_yoy, rc3, ry1 = _safe_arr(d, "cash_billings_yoy"), _safe_arr(d, "rev_cagr_3y_pit"), _safe_arr(d, "rev_yoy_ttm")
    gr_eff = np.where(np.isfinite(cb_yoy) & np.isfinite(rc3), 0.55 * rc3 + 0.45 * cb_yoy, _coalesce([cb_yoy, rc3, ry1, _safe_arr(d, "organic_compound_rate")]))
    p2_gr = _pwl(gr_eff, [-0.08, 0.0, 0.05, 0.12, 0.22, 0.35, 0.60], [0.0, 5.0, 11.0, 18.0, 23.0, 25.0, 22.0])
    p2_rfm = _pwl(_coalesce([_safe_arr(d, "real_fcf_margin"), _safe_arr(d, "fcf_margin_clean"), _safe_arr(d, "opm_use") * 0.7]), [-0.10, 0.0, 0.05, 0.12, 0.22, 0.35], [0.0, 5.0, 11.0, 16.0, 19.0, 20.0])
    p2 = _wres_pts(n, [(p2_rd, 25.0), (p2_def, 15.0), (p2_gm, 15.0), (p2_gr, 25.0), (p2_rfm, 20.0)], 20.0)

    # ── P3: Profitable-Only 30/10/5/3Y PM Consensus (3 _pwl calls) ──
    is_post02 = pd.to_datetime(d["entry_dt"]).to_numpy("datetime64[ns]") >= np.datetime64(PM_START_DT)
    has_pm = d["pm_entry_td"].notna().to_numpy(bool) if "pm_entry_td" in d.columns else np.zeros(n, dtype=bool)
    nh = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_n_holders"), 0.0), 0.0)
    inc2q = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_wtd_wt_increase_2q"), 0.0), 0.0)
    nadd = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_n_new_or_add_2q"), 0.0), 0.0)
    t5 = np.where(has_pm, np.nan_to_num(_safe_arr(d, "pm_win_top5_count"), 0.0), 0.0)
    p3_nh = _pwl(nh, [0, 1, 2, 3, 5, 8], [30.0, 55.0, 70.0, 80.0, 86.0, 90.0])
    p3_inc = _pwl(inc2q, [0.0, 0.001, 0.004, 0.010, 0.020], [0.0, 2.0, 4.5, 6.0, 6.0])
    p3_conv = _pwl(0.55 * nadd + 0.45 * t5, [0.0, 1.0, 2.0, 4.0], [0.0, 3.0, 5.0, 6.5])
    p3 = np.where(is_post02, np.clip(p3_nh + p3_inc + p3_conv, 0.0, 100.0), np.nan)

    # ── P4: Resilience & Sector-Aware Valuation (5 _pwl calls; includes Normalization #3 real_fcf_to_ni & #4 val routing) ──
    pe, pb, ebit_y, ev_eb, mc_ey = _safe_arr(d, "pe_clean"), _safe_arr(d, "pb_clean"), _safe_arr(d, "ebit_yield_clean"), _safe_arr(d, "ev_ebit_clean"), _safe_arr(d, "midcycle_ey")
    val_fin = _coalesce([0.50 * (0.085 / np.clip(pb, 0.3, 20.0)) + 0.50 * np.where(pe > 0, 0.75 / pe, np.nan), 0.085 / np.clip(pb, 0.3, 20.0), np.where(pe > 0, 0.75 / pe, np.nan)])
    val_tech = _coalesce([mc_ey, np.where(pe > 0, 0.90 / pe, np.nan), ebit_y * 0.85])
    val_phys = _coalesce([ebit_y * 0.75, np.where(ev_eb > 0, 0.75 / ev_eb, np.nan), _safe_arr(d, "fcf_yield_clean")])
    val_sec = _coalesce([np.where(pe > 0, 0.95 / pe, np.nan), ebit_y * 0.75, mc_ey])
    p4_val = _pwl(np.where(is_fin, val_fin, np.where(is_tech, val_tech, np.where(is_phys, val_phys, val_sec))), [-0.01, 0.015, 0.035, 0.060, 0.095], [0.0, 7.0, 14.5, 20.5, 24.0])

    rfy_eff = _coalesce([_safe_arr(d, "real_fcf_yield_fill0"), _safe_arr(d, "real_fcf_yield"), _safe_arr(d, "fcf_yield_clean"), np.where(np.isfinite(pe) & (pe > 0), 0.8 / pe, np.nan)])
    p4_rfy = _pwl(rfy_eff, [-0.01, 0.005, 0.030, 0.055, 0.085], [0.0, 4.0, 12.0, 17.5, 20.0])

    cnv_eff = _coalesce([_safe_arr(d, "real_fcf_to_ni"), _safe_arr(d, "fcf_conv_3y"), _safe_arr(d, "fcf_to_ni_clean")])
    p4_cnv = _pwl(cnv_eff, [-0.20, 0.25, 0.65, 0.95, 1.30], [0.0, 5.0, 12.5, 17.0, 20.0])

    trough_opm = _coalesce([_safe_arr(d, "opm_5y_min"), _safe_arr(d, "opm_use"), np.where(is_fin, _safe_arr(d, "roe_ttm_clean") * 0.8, np.nan)])
    m_drop = np.minimum(np.nan_to_num(_safe_arr(d, "gm_expansion_1y"), 0.0), np.nan_to_num(_safe_arr(d, "opm_expansion_1y"), 0.0))
    gm_s = np.nan_to_num(_coalesce([_safe_arr(d, "gm_5y_std_causal"), _safe_arr(d, "opm_5y_std") * 0.85]), nan=0.035)
    p4_floor = _pwl(trough_opm - 2.5 * gm_s + 0.5 * np.minimum(m_drop, 0.0), [-0.08, -0.02, 0.02, 0.07, 0.14], [0.0, 5.5, 12.0, 17.5, 21.0])

    nd, fcf, rfm_arr = _safe_arr(d, "net_debt"), _safe_arr(d, "fcf_ttm"), _safe_arr(d, "real_fcf_margin")
    nc = d["is_net_cash"].fillna(False).to_numpy(bool) if "is_net_cash" in d.columns else np.zeros(n, dtype=bool)
    pos_cf = (rfm_arr > 0) | (_safe_arr(d, "fcf_margin_clean") > 0) | (_safe_arr(d, "opm_use") > 0)
    debt_burn = (nd > 0) & ((fcf <= 0) | (rfm_arr < 0))
    nd_fcf_eff = np.where(is_fin, _coalesce([_safe_arr(d, "debt_to_equity") * 2.5, np.full(n, 3.0)]),
                          np.where(debt_burn, 15.0, np.where(nc, np.where(pos_cf, 0.0, 4.5), _coalesce([_safe_arr(d, "net_debt_to_fcf"), _safe_arr(d, "debt_to_equity") * 3.5]))))
    p4_bs = _pwl(nd_fcf_eff, [0.0, 3.0, 6.5, 12.0], [15.0, 13.5, 6.0, 0.0])
    p4 = np.where(np.isfinite(r4 := _wres_pts(n, [(p4_val, 24.0), (p4_rfy, 20.0), (p4_cnv, 20.0), (p4_floor, 21.0), (p4_bs, 15.0)], 24.0)), r4, 50.0)
    return {"P1": np.round(p1, 2), "P2": np.round(p2, 2), "P3": np.round(p3, 2), "P4": np.round(p4, 2)}


def _compute_g5_continuous(d: pd.DataFrame) -> Dict[str, Any]:
    """Compute smooth G5 risk deduction (0 to -25 pts; 4 crisp _pwl calls, zero binary cliffs)."""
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
    cnv_eff = _coalesce([_safe_arr(d, "real_fcf_to_ni"), _safe_arr(d, "fcf_conv_3y"), _safe_arr(d, "fcf_to_ni_clean")])
    nc = d["is_net_cash"].fillna(False).to_numpy(bool) if "is_net_cash" in d.columns else np.zeros(n, dtype=bool)

    g1_val_burn = _pwl(
        np.where(np.isfinite(ry_eff) & (ry_eff < 0.18) & np.isfinite(rfy) & (rfy < 0.005),
                 np.maximum(np.maximum(np.nan_to_num(evgp, 0.0), np.nan_to_num(evs * 1.6, 0.0)) - 16.0, 0.0) * (0.015 - rfy), 0.0),
        [0.0, 0.15, 0.50], [0.0, 4.5, 8.0],
    )
    dil_d = np.maximum(np.nan_to_num(shr3, 0.0), np.nan_to_num(dil, 0.0)) + 0.5 * np.maximum(np.nan_to_num(sbc_r, 0.0) - 0.06, 0.0)
    g2_dil_sbc = _pwl(
        np.where((~is_fin) & np.isfinite(ry_eff) & (ry_eff < 0.05) & np.isfinite(rfy) & (rfy < 0.01), np.maximum(dil_d - 0.035, 0.0), 0.0),
        [0.0, 0.025, 0.065], [0.0, 4.0, 7.0],
    )
    g3_fake_ni = _pwl(
        np.where((~is_fin) & (np.nan_to_num(ni_v, 0.0) > 0) & np.isfinite(ry_eff) & (ry_eff <= 0.02) & np.isfinite(cnv_eff), np.maximum(-cnv_eff, 0.0), 0.0),
        [0.0, 0.25, 0.65], [0.0, 4.0, 7.0],
    )
    bs_r = np.where(
        nc | is_fin, 0.0,
        np.maximum(
            np.where(np.isfinite(ry_eff) & (ry_eff < 0.03), np.maximum(np.nan_to_num(nd_f, 0.0) - 7.5, 0.0), 0.0),
            np.where(np.isfinite(c_run) & (c_run < 2.0) & (np.nan_to_num(rfm, 0.0) < 0.0), (2.0 - c_run) * 5.0, 0.0),
        ),
    )
    cliff_r = np.where((~is_fin) & (np.nan_to_num(roic_v, 0.15) < 0.10) & np.isfinite(ry_eff) & (ry_eff < 0.03),
                       np.maximum(-np.minimum(np.nan_to_num(gm_ex, 0.0), 0.0) * 100.0 - 3.5, 0.0), 0.0)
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


def compute_cycle_status_panel(d: pd.DataFrame) -> pd.DataFrame:
    """
    Independent Cycle Status & Supply Risk Side-Panel (`cycle_status_panel`, NEVER mixed into main 25/25/25/25 score).
    Purely causal PIT diagnostic columns: `cycle_supply_tag`, `cycle_val_tag`, `macro_regime_tag`.
    """
    n = len(d)
    sec = d["sub16_unrestricted"].astype(str)
    is_tech = sec.isin(TECH_SEMI_BUCKETS).to_numpy(bool)
    is_phys = sec.isin(PHYS_CYC_BUCKETS).to_numpy(bool)
    is_fin = (sec == FIN_REIT_SECTOR).to_numpy(bool)

    cap_da = _safe_arr(d, "capex_to_da")
    ag1y = _safe_arr(d, "asset_g1y")
    bvg = _safe_arr(d, "bv_growth")
    roic_cur = _coalesce([_safe_arr(d, "roic_3y_med"), _safe_arr(d, "econ_roic_ttm"), _safe_arr(d, "roic_ttm"), _safe_arr(d, "roic_ex_goodwill")])
    opm_pct = _safe_arr(d, "opm_5y_pct_causal")
    opm_chg = _coalesce([_safe_arr(d, "opm_yoy_chg_q"), _safe_arr(d, "opm_expansion_1y")])

    cycle_supply_tag = np.select(
        [
            is_fin & (bvg > 0.18),
            is_fin,
            (opm_pct >= 0.85) & (opm_chg < -0.015),
            is_phys & ((cap_da >= 1.5) | (ag1y > 0.20)),
            is_tech & (roic_cur >= 0.15) & (cap_da >= 1.5),
            (cap_da >= 1.8) & (roic_cur < 0.10),
            (cap_da <= 1.2) | ((~np.isfinite(cap_da)) & (ag1y <= 0.10)),
            np.isfinite(cap_da) | np.isfinite(ag1y),
        ],
        [
            "Fin_Asset_Growth_Watch", "Supply_Disciplined", "Peak_Margin_Decel_Watch",
            "Supply_Overbuild_Watch", "Productive_AI_CapEx", "Supply_Overbuild_Watch",
            "Supply_Disciplined", "Moderate_Reinvestment",
        ],
        default="Missing",
    )

    mc_ey, ebit_y, pb, pe = _safe_arr(d, "midcycle_ey"), _safe_arr(d, "ebit_yield_clean"), _safe_arr(d, "pb_clean"), _safe_arr(d, "pe_clean")
    val_sec = _coalesce([ebit_y, mc_ey, np.where(pe > 0, 1.0 / pe, np.nan)])
    cycle_val_tag = np.select(
        [
            is_fin & np.isfinite(pb) & (pb <= 1.4),
            is_fin & np.isfinite(pb) & (pb <= 2.6),
            is_fin & np.isfinite(pb),
            is_tech & np.isfinite(mc_ey) & (mc_ey >= 0.05),
            is_tech & np.isfinite(mc_ey) & (mc_ey >= 0.025),
            is_tech & np.isfinite(mc_ey),
            is_phys & np.isfinite(ebit_y) & (ebit_y >= 0.075),
            is_phys & np.isfinite(ebit_y) & (ebit_y >= 0.04),
            is_phys & np.isfinite(ebit_y),
            (~is_fin) & (~is_tech) & (~is_phys) & np.isfinite(val_sec) & (val_sec >= 0.06),
            (~is_fin) & (~is_tech) & (~is_phys) & np.isfinite(val_sec) & (val_sec >= 0.03),
            (~is_fin) & (~is_tech) & (~is_phys) & np.isfinite(val_sec),
        ],
        [
            "Cheap_MidCycle", "Reasonable", "Stretched_Multiple",
            "Cheap_MidCycle", "Reasonable", "Stretched_Multiple",
            "Cheap_MidCycle", "Reasonable", "Stretched_Multiple",
            "Cheap_MidCycle", "Reasonable", "Stretched_Multiple",
        ],
        default="Missing",
    )

    baa, baa_pk = _safe_arr(d, "baa10y"), _safe_arr(d, "baa10y_from_6m_peak")
    drt, no_y = _safe_arr(d, "drtscilm_pit"), _safe_arr(d, "neworder_yoy_pit")
    y10, rc, cpi = _safe_arr(d, "dgs10"), _safe_arr(d, "dgs10_chg_126d"), _safe_arr(d, "cpi_yoy_pit")
    cr_lbl = np.where(baa >= 2.8, "Credit_Stress", np.where((baa >= 2.2) & (baa_pk <= -0.25), "Credit_Healing", "Credit_Benign"))
    rt_lbl = np.where(y10 >= 4.5, "HighRate_4.5+", np.where(rc >= 0.40, "Rate_Rising", "Rate_Calm"))
    dm_lbl = np.where(drt >= 15.0, "SLOOS_Tight", np.where(no_y >= 5.0, "NewOrd_Expand", "Ind_Soft"))
    macro_tags = np.array([
        f"{cr_lbl[k]}|{rt_lbl[k]}|{dm_lbl[k]}(BAA={baa[k]:.2f},SLOOS={drt[k]:+.1f},NO={no_y[k]:+.1f}%,10Y={y10[k]:.2f}%,CPI={cpi[k]:.1f}%)"
        if np.isfinite(baa[k]) and np.isfinite(y10[k]) else "Missing"
        for k in range(n)
    ], dtype=object)

    return pd.DataFrame({
        "cycle_supply_tag": cycle_supply_tag,
        "cycle_val_tag": cycle_val_tag,
        "macro_regime_tag": macro_tags,
    }, index=d.index)


def combine_v3_4p_score(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, g5_deduct: np.ndarray,
    weights: Tuple[float, float, float, float] = V3_4P_WEIGHTS, use_g5: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine equal 25/25/25/25 pillars (proportional rescaling ONLY for pre-era NaNs) + smooth G5."""
    n = len(p1)
    num, den = np.zeros(n, dtype=float), np.zeros(n, dtype=float)
    n_act = np.zeros(n, dtype=int)
    for arr, wt in zip((p1, p2, p3, p4), weights):
        if wt <= 0:
            continue
        ok = np.isfinite(arr)
        num[ok] += arr[ok] * wt
        den[ok] += wt
        n_act[ok] += 1
    raw = np.clip(num / np.where(den > 0, den, 1.0), 0.0, 100.0)
    sc = np.round(np.clip(raw + (g5_deduct if use_g5 else 0.0), 0.0, 100.0), 2)
    tier = np.select([sc >= 80.0, sc >= 70.0, sc >= 60.0, sc >= 50.0], ["S_80+", "A_70_80", "B_60_70", "C_50_60"], default="D_<50")
    return sc, tier, n_act, np.round(den, 4)


def prepare_v3_4p_features(
    df: pd.DataFrame, macro_ctx: Optional[pd.DataFrame] = None, live_macro_asof: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Strictly causal V3_4P_Final feature pipeline preserving caller index & row order."""
    m_ctx = macro_ctx if macro_ctx is not None else load_macro_ctx()
    d = df.copy()
    orig_index = d.index
    d["_v3_orig_pos"] = np.arange(len(d), dtype=np.int64)
    d["entry_dt"] = pd.to_datetime(d["entry_dt"]).dt.tz_localize(None)
    d["filed_dt"] = pd.to_datetime(d["filed_dt"]).dt.tz_localize(None)
    d["end_dt"] = pd.to_datetime(d["end_dt"]).dt.tz_localize(None)

    d = d.sort_values(["ticker", "entry_dt", "filed_dt", "end_dt", "_v3_orig_pos"]).reset_index(drop=True)
    d, fix_logs = _clean_ttm_anomalies_causal(d)

    drop_norm = [
        c for c in (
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
        ) if c in d.columns
    ]
    if drop_norm:
        d = d.drop(columns=drop_norm)
    d = normalize_financials_pit(d)
    d = _add_causal_cycle_features(d, m_ctx, live_macro_asof=live_macro_asof)
    d["in_causal_top200"] = compute_causal_top200_flag(d, top_n=200, active_days=480)
    d = d.sort_values("_v3_orig_pos").drop(columns=["_v3_orig_pos"]).reset_index(drop=True)
    d.index = orig_index
    return d, fix_logs


def score_from_prepared(
    prep_df: pd.DataFrame, weights: Tuple[float, float, float, float] = V3_4P_WEIGHTS, use_g5: bool = True,
) -> pd.DataFrame:
    """Score an already-prepared V3_4P_Final DataFrame + attach independent cycle_status_panel."""
    p14 = _compute_p1_p2_p3_p4(prep_df)
    g5 = _compute_g5_continuous(prep_df)
    cyc = compute_cycle_status_panel(prep_df)
    sc, tier, n_act, act_wt = combine_v3_4p_score(p14["P1"], p14["P2"], p14["P3"], p14["P4"], g5["G5_risk_deduct"], weights=weights, use_g5=use_g5)
    return pd.DataFrame({
        "P1_v3": p14["P1"], "P2_v3": p14["P2"], "P3_v3": p14["P3"], "P4_v3": p14["P4"],
        "G5_risk_deduct": g5["G5_risk_deduct"], "buwen_score_v3": sc, "buwen_tier_v3": tier,
        "n_active_pillars_v3": n_act, "active_weight_sum_v3": act_wt, "risk_labels": g5["risk_labels"],
        "cycle_supply_tag": cyc["cycle_supply_tag"], "cycle_val_tag": cyc["cycle_val_tag"], "macro_regime_tag": cyc["macro_regime_tag"],
    }, index=prep_df.index)


def score_universe_v3_4p(
    df: pd.DataFrame, macro_ctx: Optional[pd.DataFrame] = None, live_macro_asof: Optional[pd.Timestamp] = None,
    weights: Tuple[float, float, float, float] = V3_4P_WEIGHTS, use_g5: bool = True, return_details: bool = False,
) -> Any:
    """Single-source pure causal V3_4P_Final scoring entry point."""
    prep_df, fix_logs = prepare_v3_4p_features(df, macro_ctx=macro_ctx, live_macro_asof=live_macro_asof)
    scores_df = score_from_prepared(prep_df, weights=weights, use_g5=use_g5)
    return (scores_df, prep_df, fix_logs) if return_details else scores_df

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""common_w1.py — Shared strict-PIT D15 metric helpers for W1 5Y blind-spot audit."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_sector_v4_and_infoblind_20261223/w1_infoblind_5y"
SSOT_PKL = SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl"
CB_PQ = SIM / "data/a_concept_business_pit.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
LHB_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
CNINFO_DB = SIM / "data/cninfo_notices_5y_pit.db"
TOX_PQ = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"

WINDOWS: list[tuple[str, str, str]] = [
    ("Dev1", "2021-01-01", "2024-12-31"),
    ("Dev2", "2025-01-01", "2025-12-31"),
    ("OOS", "2026-01-01", "2026-12-31"),
    ("All5Y", "2021-01-01", "2026-12-31"),
]


def load_ssot() -> dict[str, Any]:
    with open(SSOT_PKL, "rb") as f:
        return pickle.load(f)


def assign_window(dt: str) -> str:
    d = str(dt)[:10]
    if d <= "2024-12-31":
        return "Dev1"
    if d <= "2025-12-31":
        return "Dev2"
    return "OOS"


def _hs300_span_ret(hs300_map: dict[str, float], lo_dt: str, hi_dt: str) -> float:
    dts = sorted(k for k in hs300_map.keys() if lo_dt <= k <= hi_dt)
    if len(dts) < 2:
        return 0.0
    p0, p1 = float(hs300_map[dts[0]]), float(hs300_map[dts[-1]])
    return (p1 / p0 - 1.0) if p0 > 0 else 0.0


def _trade_hs300_ret(hs300_map: dict[str, float], b_dt: str, e_dt: str, all_dts: list[str]) -> float:
    p0 = hs300_map.get(str(b_dt)[:10])
    p1 = hs300_map.get(str(e_dt)[:10])
    if p0 is None or p1 is None or float(p0) <= 0:
        return 0.0
    return float(p1) / float(p0) - 1.0


def calc_d15_metrics(
    df: pd.DataFrame,
    hs300_map: dict[str, float],
    ret_col: str = "net_ret",
    date_col: str = "buy_date",
    exit_col: str = "exit_date",
    score_col: str | None = "score",
    win_lo: str | None = None,
    win_hi: str | None = None,
) -> dict[str, Any]:
    all_dts = sorted(hs300_map.keys())
    if df.empty:
        return {
            "n": 0, "n_dates": 0, "wr_pct": np.nan, "mean_pct": np.nan, "med_pct": np.nan,
            "ex_top2_pct": np.nan, "ew_dt_mean_pct": np.nan, "ew_dt_comp_pct": np.nan,
            "ss_n": 0, "ss_comp_pct": 0.0, "ss_mdd_pct": 0.0,
            "hs300_span_pct": round(_hs300_span_ret(hs300_map, win_lo or all_dts[0], win_hi or all_dts[-1]) * 100, 2) if (win_lo and win_hi) else np.nan,
            "ss_excess_hs300_pct": np.nan, "ew_excess_hs300_pct": np.nan, "tr_excess_hs300_mean_pct": np.nan,
        }
    sub = df.copy()
    sub["w1_dt"] = sub[date_col].astype(str).str[:10]
    sub["w1_ret"] = pd.to_numeric(sub[ret_col], errors="coerce")
    sub = sub[sub["w1_ret"].notna()].copy()
    if win_lo:
        sub = sub[sub["w1_dt"] >= win_lo]
    if win_hi:
        sub = sub[sub["w1_dt"] <= win_hi]
    if sub.empty:
        return {
            "n": 0, "n_dates": 0, "wr_pct": np.nan, "mean_pct": np.nan, "med_pct": np.nan,
            "ex_top2_pct": np.nan, "ew_dt_mean_pct": np.nan, "ew_dt_comp_pct": np.nan,
            "ss_n": 0, "ss_comp_pct": 0.0, "ss_mdd_pct": 0.0,
            "hs300_span_pct": round(_hs300_span_ret(hs300_map, win_lo, win_hi) * 100, 2) if (win_lo and win_hi) else np.nan,
            "ss_excess_hs300_pct": np.nan, "ew_excess_hs300_pct": np.nan, "tr_excess_hs300_mean_pct": np.nan,
        }
    if exit_col in sub.columns:
        sub["w1_ex"] = sub[exit_col].astype(str).str[:10]
    else:
        nxt_map = {all_dts[i]: all_dts[i + 1] for i in range(len(all_dts) - 1)}
        sub["w1_ex"] = sub["w1_dt"].map(lambda d: nxt_map.get(d, d))
    sub.loc[sub["w1_ex"] < sub["w1_dt"], "w1_ex"] = sub.loc[sub["w1_ex"] < sub["w1_dt"], "w1_dt"]

    rets = sub["w1_ret"].to_numpy(dtype=np.float64)
    n = len(rets)
    wr = float((rets > 0).mean() * 100.0)
    mean_r = float(rets.mean() * 100.0)
    med_r = float(np.median(rets) * 100.0)
    sr = np.sort(rets)
    ex_top2 = float(sr[:-2].mean() * 100.0) if n > 2 else np.nan

    # Equal-weight-by-date
    daily = sub.groupby("w1_dt", sort=True)["w1_ret"].mean()
    ew_mean = float(daily.mean() * 100.0)
    ew_nav = float(np.prod(1.0 + daily.to_numpy(dtype=np.float64)))
    ew_comp = (ew_nav - 1.0) * 100.0

    # Single-slot non-overlapping compound & MDD
    sort_cols = ["w1_dt"]
    asc = [True]
    if score_col and score_col in sub.columns:
        sub["w1_sc"] = pd.to_numeric(sub[score_col], errors="coerce").fillna(-1e18)
        sort_cols.append("w1_sc")
        asc.append(False)
    if "code6" in sub.columns:
        sort_cols.append("code6")
        asc.append(True)
    ss_df = sub.sort_values(sort_cols, ascending=asc)
    next_free = ""
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    ss_n = 0
    dt_idx_map = {d: i for i, d in enumerate(all_dts)}
    for d_v, e_v, r_v in zip(ss_df["w1_dt"], ss_df["w1_ex"], ss_df["w1_ret"]):
        if d_v >= next_free:
            rv = float(r_v)
            eq *= max(0.0, 1.0 + rv)
            peak = max(peak, eq)
            if peak > 0:
                mdd = min(mdd, eq / peak - 1.0)
            ss_n += 1
            ex_d = str(e_v)
            if ex_d > d_v:
                next_free = ex_d
            else:
                ii = dt_idx_map.get(d_v)
                next_free = all_dts[min(ii + 1, len(all_dts) - 1)] if ii is not None else d_v
    ss_comp = (eq - 1.0) * 100.0

    # HS300 benchmark
    span_lo = win_lo or sub["w1_dt"].min()
    span_hi = win_hi or sub["w1_ex"].max()
    if span_hi > all_dts[-1]:
        span_hi = all_dts[-1]
    hs_span = _hs300_span_ret(hs300_map, span_lo, span_hi) * 100.0
    tr_hs = np.array([_trade_hs300_ret(hs300_map, d, e, all_dts) for d, e in zip(sub["w1_dt"], sub["w1_ex"])], dtype=np.float64)
    tr_exc = float((rets - tr_hs).mean() * 100.0)

    return {
        "n": int(n),
        "n_dates": int(len(daily)),
        "wr_pct": round(wr, 2),
        "mean_pct": round(mean_r, 2),
        "med_pct": round(med_r, 2),
        "ex_top2_pct": round(ex_top2, 2) if np.isfinite(ex_top2) else np.nan,
        "ew_dt_mean_pct": round(ew_mean, 2),
        "ew_dt_comp_pct": round(ew_comp, 2),
        "ss_n": int(ss_n),
        "ss_comp_pct": round(ss_comp, 2),
        "ss_mdd_pct": round(mdd * 100.0, 2),
        "hs300_span_pct": round(hs_span, 2),
        "ss_excess_hs300_pct": round(ss_comp - hs_span, 2),
        "ew_excess_hs300_pct": round(ew_comp - hs_span, 2),
        "tr_excess_hs300_mean_pct": round(tr_exc, 2),
    }


def eval_by_windows(
    df: pd.DataFrame,
    hs300_map: dict[str, float],
    label: str,
    ret_col: str = "net_ret",
    date_col: str = "buy_date",
    exit_col: str = "exit_date",
    score_col: str | None = "score",
) -> list[dict[str, Any]]:
    rows = []
    for wn, lo, hi in WINDOWS:
        m = calc_d15_metrics(df, hs300_map, ret_col=ret_col, date_col=date_col, exit_col=exit_col, score_col=score_col, win_lo=lo, win_hi=hi)
        rows.append({"label": label, "window": wn, **m})
    return rows

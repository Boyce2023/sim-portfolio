#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_common.py — Shared paths, PIT track loaders, and D15/BH-FDR metrics for W2."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W6_DIR = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w6_astock2_track_rank_resonance"
W4_DIR = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
FD_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
L3_LATEST = SIM / "data/mainline_master/l3_core_pools_latest.json"
L3_1214 = SIM / "data/mainline_master/l3_9pt_audited_core_pools_20261214.json"
RD076_PKTS = SIM / "backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/_cache_rd076_packets.json"
RD076_CACHE = SIM / "backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/rd076_validation_cache.jsonl"

if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))
from _w6_track_lib import build_daily_track_signals, load_l3_mapping, tag_stock_resonance  # noqa: E402

STRAT_SCALE = {
    "s_1to2": 300.0,
    "s_2to3": 100.0,
    "s_3to4": 100.0,
    "s_4to5": 100.0,
    "s_high": 100.0,
    "s_20cm_l4_v11": 70.0,
    "s_20cm_l2_inst": 70.0,
    "s_20cm_l1_lowopen": 70.0,
}

THR_MAP = {
    "s_1to2": 304.8,
    "s_2to3": 90.0,
    "s_3to4": 90.0,
    "s_4to5": 114.0,
    "s_high": 88.0,
    "s_20cm_l4_v11": 70.0,
    "s_20cm_l2_inst": 70.0,
    "s_20cm_l1_lowopen": 70.0,
}

TIME_WINDOWS = [
    ("ALL_2Y", "2025-01-01", "2026-12-14"),
    ("IS_2025", "2025-01-01", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-14"),
    ("OOS_2026H2", "2026-07-01", "2026-12-14"),
]


def add_derived_res_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Attach derived non-R2_to_R1 and tech/nontech boolean resonance columns."""
    out = df.copy()
    r2r1 = out["R2_to_R1"].fillna(False).to_numpy(bool)
    out["ai_r1_no_r2r1"] = out["ai_r1"].fillna(False).to_numpy(bool) & (~r2r1)
    out["ai_top2_no_r2r1"] = out["ai_top2"].fillna(False).to_numpy(bool) & (~r2r1)
    out["ai_top3_no_r2r1"] = out["ai_top3"].fillna(False).to_numpy(bool) & (~r2r1)
    ta = out["is_table_a_stock"].fillna(False).to_numpy(bool)
    out["ai_top2_tech"] = out["ai_top2"].fillna(False).to_numpy(bool) & ta
    out["ai_top2_nontech"] = out["ai_top2"].fillna(False).to_numpy(bool) & (~ta)
    out["ai_r1_no_r2r1_tech"] = out["ai_r1_no_r2r1"].to_numpy(bool) & ta
    out["ai_top2_no_r2r1_tech"] = out["ai_top2_no_r2r1"].to_numpy(bool) & ta
    return out


def calc_metrics_with_ctrl(
    sub: pd.DataFrame,
    ctrl: pd.DataFrame | None = None,
    ret_col: str = "net_ret_080",
    ret120_col: str = "net_ret_120",
    dt_col: str = "buy_date",
) -> dict[str, Any]:
    """Compute D15 metrics + Top-2 Win Trim + Welch p-value vs control."""
    valid = sub[np.isfinite(sub[ret_col].to_numpy(float))] if not sub.empty else sub
    n = int(len(valid))
    if n == 0:
        return {
            "N": 0, "WR_80": np.nan, "WR_120": np.nan, "mean_80": np.nan, "mean_120": np.nan,
            "dew_80": np.nan, "dew_120": np.nan, "ex300_pp": np.nan, "L8_pct": np.nan,
            "trim2_mean_80": np.nan, "trim2_dew_80": np.nan, "p_vs_ctrl": np.nan,
        }
    r80 = valid[ret_col].to_numpy(float)
    r120 = valid[ret120_col].to_numpy(float) if ret120_col in valid.columns else ((1.0 + r80) / 0.992 * 0.988 - 1.0)
    dew_80 = float(valid.groupby(dt_col)[ret_col].mean().mean() * 100.0)
    if ret120_col in valid.columns:
        dew_120 = float(valid.groupby(dt_col)[ret120_col].mean().mean() * 100.0)
    else:
        tmp = valid[[dt_col]].copy()
        tmp["_r120"] = r120
        dew_120 = float(tmp.groupby(dt_col)["_r120"].mean().mean() * 100.0)
    ex300 = np.nan
    if "hs300_ret" in valid.columns and valid["hs300_ret"].notna().any():
        v_ex = valid[valid["hs300_ret"].notna()].copy()
        v_ex["_ex"] = v_ex[ret_col] - v_ex["hs300_ret"]
        ex300 = float(v_ex.groupby(dt_col)["_ex"].mean().mean() * 100.0)

    # Top-2 Win Trim
    if n > 2:
        order = np.argsort(r80)
        keep_idx = order[:-2]
        sub_t2 = valid.iloc[keep_idx]
        trim2_mean = float(sub_t2[ret_col].mean() * 100.0)
        trim2_dew = float(sub_t2.groupby(dt_col)[ret_col].mean().mean() * 100.0)
    else:
        trim2_mean = np.nan
        trim2_dew = np.nan

    p_val = np.nan
    if ctrl is not None and len(ctrl) >= 2 and n >= 2:
        rc = ctrl[ret_col].to_numpy(float)
        rc = rc[np.isfinite(rc)]
        if len(rc) >= 2:
            try:
                _, pv = stats.ttest_ind(r80, rc, equal_var=False)
                p_val = float(pv)
            except Exception:
                pass

    return {
        "N": n,
        "WR_80": round(float(np.mean(r80 > 0) * 100.0), 2),
        "WR_120": round(float(np.mean(r120 > 0) * 100.0), 2),
        "mean_80": round(float(np.mean(r80) * 100.0), 2),
        "mean_120": round(float(np.mean(r120) * 100.0), 2),
        "dew_80": round(dew_80, 2),
        "dew_120": round(dew_120, 2),
        "ex300_pp": round(ex300, 2) if pd.notna(ex300) else np.nan,
        "L8_pct": round(float(np.mean(r80 <= -0.08) * 100.0), 2),
        "trim2_mean_80": round(trim2_mean, 2) if pd.notna(trim2_mean) else np.nan,
        "trim2_dew_80": round(trim2_dew, 2) if pd.notna(trim2_dew) else np.nan,
        "p_vs_ctrl": round(p_val, 4) if pd.notna(p_val) else np.nan,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values preserving NaN."""
    arr = np.asarray(pvals, dtype=float)
    out = np.full_like(arr, np.nan)
    ok = np.isfinite(arr)
    m = int(ok.sum())
    if m == 0:
        return out.tolist()
    pv = arr[ok]
    order = np.argsort(pv)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pv[idx] * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    out[ok] = np.round(q, 4)
    return out.tolist()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_common.py — Shared paths, D15 metrics, BH-FDR, and S6.1 helpers for W8."""
from __future__ import annotations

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
SCRIPTS = SIM / "scripts"
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w8_factor_prune_20cm"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ABN_SP_PQ = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215/sfc_abn_spaces_2021_2026.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
THM_MASTER_PQ = SIM / "data/local_stock_theme_master.parquet"
POOLS_PKL = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217/portfolio_pools_enriched.pkl"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
S6_CACHE = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"
OH_PQ = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/s61_overhead_features_all.parquet"
W3A_PKL = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/_cache_w3a_live_parity.pkl"
SL_PIT_PKL = SIM / "backtests_astock/rd_s42_seesaw_lead_forward_audit_20261208/_cache/pit_factors.pkl"

SD_L4 = 6.324420882616706
THR_L4 = 76.0
SD_L2 = 5.979453827899261
THR_L2 = 4.5
SD_L1 = 6.102494720850167
THR_L1 = 20.21573693817147

WINDOWS_4 = [
    ("IS_21_24", "2021-01-04", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-12-14"),
    ("2026", "2026-01-01", "2026-12-14"),
    ("2026H2", "2026-07-01", "2026-12-14"),
    ("5Y", "2021-01-04", "2026-12-14"),
]


def pwl(x: Any, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def ret80_to_120(r80: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + np.asarray(r80, dtype=float)) / 0.992 * 0.988 - 1.0


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, p[idx] * n / (rank_rev + 1))
        q[idx] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


def welch_p(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return 1.0
    if np.std(a) < 1e-12 and np.std(b) < 1e-12:
        return 1.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def apply_l4_s5_e02(df: pd.DataFrame, apply_e02: bool = True) -> pd.DataFrame:
    """Apply S5 E02 Rank-1 mainop penalty with strict NO_PROMOTE on passed L4 candidates."""
    if df.empty:
        return df.copy()
    sub = df[df["gates_active"] & (df["score"] >= 70.0)].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
    r1 = sub.drop_duplicates(["buy_date"], keep="first").copy()
    if apply_e02 and "delta_e02_s5" in r1.columns:
        r1["score"] = r1["score"].astype(float) + r1["delta_e02_s5"].fillna(0.0).astype(float)
        r1 = r1[r1["score"] >= 70.0].copy()
    return r1.reset_index(drop=True)

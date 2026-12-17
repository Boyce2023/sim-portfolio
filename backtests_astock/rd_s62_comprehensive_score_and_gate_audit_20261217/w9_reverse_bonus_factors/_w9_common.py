#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w9_common.py — Shared paths, PIT metrics, Top-2 Win Trim, BH-FDR & windows for W9."""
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
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
S62_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217"
OUT_DIR = S62_DIR / "w9_reverse_bonus_factors"
CACHE_DIR = OUT_DIR / "_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W1_PREZT_DIR = S62_DIR / "w1_prezt_bad_pattern_penalties"
W3_DIR = S62_DIR / "w3_hard_gates_20cm"
W4_DIR = S62_DIR / "w4_hard_gates_10cm_midhigh"
W5_DIR = S62_DIR / "w5_hard_gates_10cm_low_global"
W7_DIR = S62_DIR / "w7_factor_prune_10cm"
W8_DIR = S62_DIR / "w8_factor_prune_20cm"

RD_OH = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
W1_OH_DIR = RD_OH / "w1_1to2_2to3_and_features"
W4_QA_DIR = RD_OH / "w4_portfolio_ablation_and_qa"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
DECAY_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
DECAY_CACHE = DECAY_DIR / "_cache"
RAW_1TO2_PKL = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache/raw_1to2.pkl"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

WINDOWS_5Y = [
    ("IS_21_24", "2021-11-16", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-12-16"),
    ("2026", "2026-01-01", "2026-12-16"),
    ("2026H2", "2026-07-01", "2026-12-16"),
    ("5Y", "2021-11-16", "2026-12-16"),
]


def ret80_to_120(r80: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + r80) / 0.992 * 0.988 - 1.0


def ret30_to_80(r30: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + r30) / 0.997 * 0.992 - 1.0


def welch_p(a: np.ndarray, b: np.ndarray | None = None) -> float:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if b is None:
        if len(a) < 3 or np.std(a, ddof=1) < 1e-12:
            return 1.0
        return float(stats.ttest_1samp(a, 0.0).pvalue)
    b = np.asarray(b, dtype=float)
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3 or (np.std(a, ddof=1) < 1e-12 and np.std(b, ddof=1) < 1e-12):
        return 1.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def summarize_trades(r80_arr: np.ndarray, cmp_r80: np.ndarray | None = None) -> dict[str, Any]:
    r80 = np.asarray(r80_arr, dtype=float)
    r80 = r80[np.isfinite(r80)]
    n = int(len(r80))
    if n == 0:
        return {
            "n": 0, "wr80%": 0.0, "wr120%": 0.0, "avg80%": 0.0, "avg120%": 0.0,
            "med80%": 0.0, "l8_80%": 0.0, "l8_120%": 0.0,
            "exTop2_avg80%": 0.0, "exTop2_avg120%": 0.0, "nav80x": 1.0, "nav120x": 1.0, "pval": 1.0,
        }
    r120 = ret80_to_120(r80)
    sr80, sr120 = np.sort(r80), np.sort(r120)
    t2_80 = sr80[:-2] if n > 2 else sr80
    t2_120 = sr120[:-2] if n > 2 else sr120
    pv = welch_p(r80, cmp_r80)
    return {
        "n": n,
        "wr80%": round(float((r80 > 0).mean() * 100.0), 1),
        "wr120%": round(float((r120 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2),
        "avg120%": round(float(r120.mean() * 100.0), 2),
        "med80%": round(float(np.median(r80) * 100.0), 2),
        "l8_80%": round(float((r80 <= -0.08).mean() * 100.0), 1),
        "l8_120%": round(float((r120 <= -0.08).mean() * 100.0), 1),
        "exTop2_avg80%": round(float(t2_80.mean() * 100.0), 2),
        "exTop2_avg120%": round(float(t2_120.mean() * 100.0), 2),
        "nav80x": round(float(np.prod(1.0 + r80)), 3),
        "nav120x": round(float(np.prod(1.0 + r120)), 3),
        "pval": round(pv, 4),
    }

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_common.py — Shared constants, thread/memory guards, and math helpers for Wave 6B."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

try:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
STOCK_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
MAINLINE_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"

W6B_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave6b_mainline_firstboard_swing"
COEV_DIR = W6B_DIR.parent
CACHE_DIR = W6B_DIR / "_cache"
RES_DIR = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203"
RES_CACHE = RES_DIR / "_cache"
IDX_CACHE_JSON = SIM_DIR / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

IS_LO, IS_HI = "2021-03-01", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VAL_924_LO, VAL_924_HI = "2024-09-24", "2024-10-10"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
ANCHORS = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]
FWD_H = 28

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(arr: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(arr, dtype=np.float64), xp, fp), 1)
    return float(res) if np.ndim(arr) == 0 else res


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)


def calc_fee_rates(rt_bps: float, fee_mode: str = "fusion") -> tuple[float, float]:
    if fee_mode == "coev":
        b = min(0.0005, rt_bps / 20000.0)
        s = rt_bps / 10000.0 - b
        return float(b), float(s)
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def load_c300_aligned(cal: list[str] | np.ndarray) -> np.ndarray:
    idx_j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    ser = idx_j["sh000300"]
    all_dts = sorted(ser.keys())
    s = pd.Series([float(ser[d]) for d in all_dts], index=all_dts).reindex([str(d) for d in cal]).ffill().bfill()
    return s.to_numpy(np.float64)

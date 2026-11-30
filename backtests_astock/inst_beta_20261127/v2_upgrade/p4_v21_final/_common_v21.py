#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_common_v21.py
Shared low-RSS (<1.9 GB) utilities for InstBeta V2.1 Final Release.
Enforces:
- Single-thread BLAS/Arrow + float32 + mmap_mode="r"
- ZERO yfinance, ZERO akshare
- Unified (2891 x 5828) grid metadata + paths to P3/A2 caches
"""
from __future__ import annotations
import os, sys, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM}/data"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"

W2A_MMAP = f"{INST_ROOT}/astock_track/wave2_pv_stability/_mmap"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"

W3_DIR = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"
W3_CACHE = f"{W3_DIR}/_cache"
C1_FAC_DIR = f"{W3_CACHE}/1c_factors"
W3_ALT_DIR = f"{W3_CACHE}/alt_factors"

MON_DIR = f"{INST_ROOT}/monday_ib1_20261130"
V2_ROOT = f"{INST_ROOT}/v2_upgrade"
P1_VALVE_PARQ = f"{V2_ROOT}/p1_beta_valve/beta_valve_v2_pit.parquet"
P2_DIR = f"{V2_ROOT}/p2_exit_and_entry_floor"
P3_DIR = f"{V2_ROOT}/p3_scorecards_v2"
P3_CACHE = f"{P3_DIR}/_cache"
V2_ALT_DIR = f"{P3_CACHE}/alt_v2"
A2_V2_DIR = f"{V2_ROOT}/astock2_v2_track"
A2_VALVE_PARQ = f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet"

OUT_DIR = f"{V2_ROOT}/p4_v21_final"
CACHE_DIR = f"{OUT_DIR}/_cache"
V21_SCORE_DIR = f"{CACHE_DIR}/scores_v21"

for _d in (OUT_DIR, CACHE_DIR, V21_SCORE_DIR):
    os.makedirs(_d, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1950.0) -> None:
    mb = rss_mb()
    print(f"[MEM-V21] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb:.1f} MB at {tag}")


def get_grid_meta() -> dict:
    """Return exact aligned (2891 x 5828) grid metadata matching Wave 3A & Wave 2B."""
    d2b = np.load(f"{W2B_MMAP}/raw/dates.npy")
    i0_2b = int(np.flatnonzero(d2b >= "2015-01-05")[0])
    dates_ev = np.array([str(x) for x in d2b[i0_2b:]], dtype="<U10")
    tickers_2b = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/tickers.npy")], dtype="<U12")
    codes_2b = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")], dtype="<U6")

    tickers_2a = np.array([str(x) for x in np.load(f"{W2A_MMAP}/raw/tickers.npy")], dtype="<U12")
    tk2b_map = {t: j for j, t in enumerate(tickers_2b)}
    map_2a_to_2b = np.array([tk2b_map[t] for t in tickers_2a], dtype=np.int32)

    reg_df = pd.read_parquet(f"{W2B_MMAP}/aligned_regimes.parquet").iloc[i0_2b:].reset_index(drop=True)
    assert np.array_equal(reg_df["date_str"].to_numpy(dtype=str), dates_ev), "Regime date mismatch!"
    reg2 = pd.read_parquet(f"{INST_ROOT}/astock2_track/beta_regimes_2015_2026_pit.parquet").rename(columns={"date": "date_str"})
    reg_df = reg_df.merge(
        reg2[[
            "date_str", "beta_intensity_0_100", "days_since_surge_start", "surge_start_flag",
            "mkt_amt_ratio20", "bj30_amt_yi", "bj30_ew_ret_5d",
        ]].drop_duplicates("date_str"),
        on="date_str", how="left", suffixes=("", "_r2"),
    )
    return {
        "i0_2b": i0_2b,
        "T_all_2b": len(d2b),
        "T_e": len(dates_ev),
        "N": len(tickers_2b),
        "dates_ev": dates_ev,
        "tickers_2b": tickers_2b,
        "codes_2b": codes_2b,
        "map_2a_to_2b": map_2a_to_2b,
        "reg_df": reg_df,
    }

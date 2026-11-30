#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
wave3_common.py
Shared low-RSS (<1.9GB) utilities, unified (2891 x 5828) grid alignment across Wave 2A / Wave 2B / Module 1C,
Benjamini-Hochberg FDR, and strict PIT benchmark loaders for Wave 3A.
ZERO yfinance, ZERO akshare.
"""
from __future__ import annotations
import os, sys, gc, json, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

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
MOD1C_PARQ = f"{INST_ROOT}/astock2_track/inst_fund_us_factors_2015_2026_pit.parquet"
REG2_PARQ = f"{INST_ROOT}/astock2_track/beta_regimes_2015_2026_pit.parquet"
SW_PARQ = f"{INST_ROOT}/data_patches/sw_2021_pit_clean.parquet"
DMP_PARQ = f"{ROOT}/output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
MON_DIR = f"{INST_ROOT}/monday_ib1_20261130"
OUT_DIR = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards"
CACHE_DIR = f"{OUT_DIR}/_cache"
C1_FAC_DIR = f"{CACHE_DIR}/1c_factors"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(C1_FAC_DIR, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1950.0) -> None:
    mb = rss_mb()
    print(f"[MEM-W3] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb:.1f} MB at {tag}")


def get_grid_meta() -> dict:
    """Return exact aligned (2891 x 5828) grid metadata from Wave 2B raw + Wave 2A ticker mapping."""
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
    reg2 = pd.read_parquet(REG2_PARQ)
    reg2 = reg2.rename(columns={"date": "date_str"})
    reg_df = reg_df.merge(
        reg2[["date_str", "beta_intensity_0_100", "days_since_surge_start", "surge_start_flag",
              "mkt_amt_ratio20", "bj30_amt_yi", "bj30_ew_ret_5d"]].drop_duplicates("date_str"),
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


def load_factor_2b_grid(name: str, meta: dict) -> np.ndarray:
    """Load any Wave 2A, Wave 2B, or cached 1C factor onto the unified (T_e=2891, N=5828) float32 grid."""
    p_1c = f"{C1_FAC_DIR}/{name}.npy"
    if os.path.exists(p_1c):
        return np.load(p_1c).astype(np.float32)

    p_2b = f"{W2B_MMAP}/factors/{name}.npy"
    if os.path.exists(p_2b):
        return np.load(p_2b).astype(np.float32)

    p_2a = f"{W2A_MMAP}/factors/{name}.npy"
    if os.path.exists(p_2a):
        arr2a = np.load(p_2a)
        out = np.full((meta["T_e"], meta["N"]), np.nan, dtype=np.float32)
        out[:, meta["map_2a_to_2b"]] = arr2a
        del arr2a
        return out

    raise FileNotFoundError(f"Factor not found in 1C/2B/2A: {name}")


def cs_pct_rank_mat(mat: np.ndarray, mask: np.ndarray, min_n: int = 12) -> np.ndarray:
    """Daily cross-sectional percentile rank in (0, 1] over active & finite observations."""
    T_e, N = mat.shape
    out = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        cols = np.flatnonzero(mask[t] & np.isfinite(mat[t]))
        k = len(cols)
        if k >= min_n:
            out[t, cols] = (rankdata(mat[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values (preserving NaN positions)."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    sp = pv[order]
    raw_q = sp * m / np.arange(1, m + 1, dtype=np.float64)
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)
    res_ok = np.empty(m, dtype=np.float64)
    res_ok[order] = adj_q
    q[ok] = res_ok
    return q

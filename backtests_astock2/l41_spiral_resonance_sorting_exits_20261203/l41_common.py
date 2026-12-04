#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l41_common.py — Read-only adapter to L4 (Wave 10) + L4.1 directory & data guards."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L41_DIR = Path(__file__).resolve().parent
L41_CACHE = L41_DIR / "_cache"
L41_CACHE.mkdir(parents=True, exist_ok=True)

W10_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203")
W8_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")

for _p in (str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w10_common as _w10c  # noqa: E402
from w10_common import (  # noqa: E402
    ANCHORS_12, A_DAILY_PQ, A_DELIST_PQ, CACHE_DIR as W10_CACHE,
    CUTOFF_924_HI, CUTOFF_924_LO, FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS,
    IS_HI, IS_LO, MAINLINE_PQ, RES_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    calc_fee_rates, compute_cscv_pbo, compute_quantile_mono, load_parquet_sharded,
    load_px_hub, pwl, rss_mb, slice_d15_metrics,
)

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* columns detected: {bad}"


def load_l41_pool(mode: str) -> pd.DataFrame:
    """Load read-only W10 feature shards and patch Table-2 spiral columns for extra_rot rows."""
    df = load_parquet_sharded(W10_CACHE / f"w10_feat_{mode}.parquet")
    assert_no_fwd(df)
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns)), "Old shell detected!"
    patch_p = L41_CACHE / f"l41_t2_patch_{mode}.parquet"
    if patch_p.exists():
        pt = pd.read_parquet(patch_p)
        assert len(pt) == len(df), f"Patch length mismatch: {len(pt)} vs {len(df)}"
        for col in pt.columns:
            df[col] = pt[col].to_numpy()
    return df


def load_l41_fwd(mode: str) -> pd.DataFrame:
    return pd.read_parquet(W10_CACHE / f"w10_fwd_{mode}.parquet")


def load_l41_mkt_ew(mode: str) -> pd.DataFrame:
    return pd.read_parquet(W10_CACHE / f"w10_mkt_ew_{mode}.parquet")


def col_f32(df: pd.DataFrame, c: str, default: float = 0.0) -> np.ndarray:
    v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
    return np.where(np.isfinite(v), v, np.float32(default))

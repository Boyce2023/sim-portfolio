#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g_common.py — Shared constants, helpers & dynamic factor spec discovery for Gate 1-4 Authenticity Audit."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214"
OUT_DIR = RD_DIR / "gate1_4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUTH_PQ = RD_DIR / "authenticity_pit_5y.parquet"

T1_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
W2C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

for _p in (T1_DIR, W2A_DIR, W2B_DIR, W2C_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

META_COLS = {"date", "code6", "sig_date", "buy_date", "mkt", "sw1", "sw2", "kpl_theme", "main_theme"}


def discover_factor_cols(df: pd.DataFrame) -> list[str]:
    """Discover all numeric/bool authenticity factor columns in authenticity_pit_5y.parquet."""
    cols = []
    for c in df.columns:
        if c in META_COLS or c.startswith("_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            cols.append(c)
    return cols


def is_binary_series(s: pd.Series) -> bool:
    u = s.dropna().unique()
    return len(u) <= 3 and set(np.round(u.astype(float), 6)).issubset({0.0, 1.0, -1.0})


def normalize_factor_for_injection(arr: np.ndarray, is_bin: bool) -> np.ndarray:
    """Map raw factor array to comparable [0, 1] or [-1, 1] scale for Gate 2+3 score injection."""
    v = np.asarray(arr, dtype=float)
    fin = np.isfinite(v)
    if not fin.any():
        return np.zeros_like(v)
    if is_bin:
        return np.where(fin, v, 0.0)
    vals = v[fin]
    q10, q90 = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
    if q90 - q10 < 1e-9:
        return np.where(fin & (v > 0), 1.0, 0.0)
    scaled = np.clip((v - q10) / (q90 - q10), 0.0, 1.0)
    return np.where(fin, scaled, 0.0)


def build_auth_lookup(auth_df: pd.DataFrame, factor_cols: list[str], key_dt: str = "date") -> tuple[dict[tuple[str, str], np.ndarray], list[str]]:
    """Build fast (date, code6) -> float32 vector lookup."""
    dts = auth_df[key_dt].astype(str).str[:10].tolist()
    c6s = auth_df["code6"].astype(str).str.zfill(6).tolist()
    mat = auth_df[factor_cols].astype(np.float32).to_numpy()
    return {(dts[i], c6s[i]): mat[i] for i in range(len(dts))}, factor_cols

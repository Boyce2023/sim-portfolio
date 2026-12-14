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

META_COLS = {
    "date", "code6", "code", "ts_code", "sig_date", "buy_date", "mkt",
    "sw1", "sw2", "sw3", "kpl_theme", "main_theme", "kpl_primary_plate",
    "rev_top1_sw2_60d", "rev_top1_kpl_20d", "rev_top1_kpl_60d",
    "zsxq_theme_hits_60d",
}
SENTINEL_NEG1_COLS = {
    "kpl_market_core_tier", "rev_own_sw2_rank_60d",
    "target_kpl_corr_rank_20d", "target_kpl_corr_rank_60d", "target_kpl_corr_rank_120d",
}


def discover_factor_cols(df: pd.DataFrame) -> list[str]:
    """Discover all 5Y numeric/bool authenticity factor columns in authenticity_pit_5y.parquet."""
    cols = []
    for c in df.columns:
        cl = c.lower()
        if c in META_COLS or c.startswith("_") or cl.endswith("_id") or cl.endswith("_code"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            cols.append(c)
    return cols


def clean_sentinel_cols(df: pd.DataFrame) -> pd.DataFrame:
    for c in SENTINEL_NEG1_COLS:
        if c in df.columns:
            arr = df[c].to_numpy(np.float32, copy=True)
            arr[arr < 0] = np.nan
            df[c] = arr
    return df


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


def build_auth_lookup(auth_df: pd.DataFrame, factor_cols: list[str], key_dt: str = "date", needed_keys: set[tuple[str, str]] | None = None) -> tuple[dict[tuple[str, str], np.ndarray], list[str]]:
    """Build fast (date, code6) -> float32 vector lookup (optionally filtered to needed_keys)."""
    sub = auth_df
    if needed_keys is not None:
        idx_k = pd.MultiIndex.from_arrays([auth_df[key_dt].astype(str).str[:10], auth_df["code6"].astype(str).str.zfill(6)])
        sub = auth_df.loc[idx_k.isin(needed_keys)]
    dts = sub[key_dt].astype(str).str[:10].tolist()
    c6s = sub["code6"].astype(str).str.zfill(6).tolist()
    mat = sub[factor_cols].astype(np.float32).to_numpy()
    return {(dts[i], c6s[i]): mat[i] for i in range(len(dts))}, factor_cols


def collect_needed_keys() -> set[tuple[str, str]]:
    """Collect union of (buy_date, code6) across Table 1 buyable transitions and all 8 strategy caches."""
    import pickle
    keys: set[tuple[str, str]] = set()
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "mkt", "is_zt"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].sort_values(["code6", "date"], kind="mergesort")
    pzt = sfc.groupby("code6", sort=False)["is_zt"].shift(1).fillna(False).to_numpy(bool)
    sub = sfc.loc[pzt, ["date", "code6"]]
    keys.update(zip(sub["date"], sub["code6"]))
    for fn, dfk, dtc, c6c in [
        (W2A_DIR / "_cache/w2a_1to2_data.pkl", "df_h", "d2_dt", "c6"),
        (W2A_DIR / "_cache/w2a_1to2_data.pkl", "df_tf", "dt", "c6"),
        (W2A_DIR / "_cache/w2a_2to3_data.pkl", "df_h", "dt", "c6"),
        (W2A_DIR / "_cache/w2a_2to3_data.pkl", "df_tf", "dt", "c6"),
        (W2A_DIR / "_cache/w2a_3to4_data.pkl", "df_all", "dt", "c6"),
        (W2A_DIR / "_cache/w2a_4to5_data.pkl", "df_all", "dt", "c6"),
        (W2B_DIR / "_cache_w2b.pkl", "l4", "dt", "c6"),
        (W2B_DIR / "_cache_w2b.pkl", "l2", "dt", "c6"),
        (W2B_DIR / "_cache_w2b.pkl", "l1", "dt", "c6"),
    ]:
        d = pickle.load(open(fn, "rb"))[dfk]
        keys.update(zip(d[dtc].astype(str).str[:10], d[c6c].astype(str).str.zfill(6)))
    hv = pickle.load(open(W2C_DIR / "_cache/shigh_119_sim.pkl", "rb"))
    c_col = "code6" if "code6" in hv.columns else "code"
    keys.update(zip(hv["buy_date"].astype(str).str[:10], hv[c_col].astype(str).str.zfill(6)))
    return keys

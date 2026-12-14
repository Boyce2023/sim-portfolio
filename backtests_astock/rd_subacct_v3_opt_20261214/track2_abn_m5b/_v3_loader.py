#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v3_loader.py — Fast loaders for candidate stock OHLC, causal abn resets, and 5m bars."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _v3_common as vc  # noqa: E402
import _common_26h2 as c26  # noqa: E402


def load_stk_and_rst(ctx: dict[str, Any], codes: set[str] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[list[str], list[str]]]]:
    ohlc = pd.read_parquet(vc.CACHE_DIR / "ohlc_all_candidates.parquet")
    if codes is not None:
        ohlc = ohlc[ohlc["code6"].isin(codes)].copy()
    ohlc = ohlc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    _, rst_map = c26.compute_abn_series_for_codes(ohlc, ctx["cal"], ctx["idx_maps"])
    stk_map: dict[str, dict[str, Any]] = {}
    for c6, g in ohlc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        stk_map[str(c6).zfill(6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_close": g["adj_close"].to_numpy(float),
            "qfq_factor": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }
    return stk_map, rst_map


def load_5m_bars_for_codes(codes: set[str]) -> dict[tuple[str, str], np.ndarray]:
    cols = ["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]
    m5 = pq.read_table(c26.M5_PQ, columns=cols).to_pandas()
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5 = m5[m5["c6"].isin(codes)].copy()
    if m5.empty:
        return {}
    m5["date"] = m5["date"].astype(str).str[:10]
    m5 = m5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    out: dict[tuple[str, str], np.ndarray] = {}
    for (c6, dt), g in m5.groupby(["c6", "date"], sort=False):
        out[(c6, dt)] = g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float)
    return out

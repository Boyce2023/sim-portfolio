#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib.py — Shared constants, PWL, benchmark loaders, and zero-leakage assertions."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRIOR_DIR = SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204"
PRIOR_CACHE = PRIOR_DIR / "_cache"
OUT_DIR = SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CAND_PIT_PQ = PRIOR_CACHE / "intraday_candidates_pit.parquet"
PRIOR_5M_PQ = PRIOR_CACHE / "intraday_5m_unbiased.parquet"
DAILY_TRUTH_PQ = PRIOR_CACHE / "daily_truth_2025_2026.parquet"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
ZSXQ_EVENTS_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
BROKER_RPTS_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
US_SOXX_PQ = DATA_DIR / "us_price_db/sectors/SOXX.parquet"
US_SMH_PQ = DATA_DIR / "us_price_db/sectors/SMH.parquet"
US_QQQ_PQ = DATA_DIR / "us_price_db/benchmarks/QQQ.parquet"
RD049_CACHE = SIM / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache"
RD049_KLINE_JSON = DATA_DIR / "rd049_index_kline_cache.json"
S4_STEP2_PKL = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/step2_results.pkl"

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
    "fund_cnt_qoq",
})


def assert_no_forbidden(df: pd.DataFrame, tag: str) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"[{tag}] FORBIDDEN columns leaked: {bad}"


def pwl(x: np.ndarray | float, knots: list[float], vals: list[float]) -> np.ndarray:
    """Continuous piecewise-linear mapping (no hard cliff)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.interp(np.nan_to_num(arr, nan=knots[0]), knots, vals)
    return np.where(np.isfinite(arr), out, vals[0])


def load_index_series(cal_dates: list[str], idx_code: str = "sh000300") -> tuple[np.ndarray, np.ndarray]:
    """Load CSI300 (sh000300) or CSI1000 (sh000852) daily close and return aligned to cal_dates."""
    pq_path = RD049_CACHE / f"raw_idx_{idx_code}.parquet"
    mp: dict[str, float] = {}
    if pq_path.exists():
        pq_df = pd.read_parquet(pq_path, columns=["trade_date", "close"])
        for d, c in zip(pq_df["trade_date"], pq_df["close"]):
            mp[str(d)[:10]] = float(c)
    if RD049_KLINE_JSON.exists():
        raw = json.loads(RD049_KLINE_JSON.read_text(encoding="utf-8"))
        for d, v in (raw.get(idx_code) or {}).items():
            ds = str(d)[:10]
            if ds <= "2026-12-03":
                c = float(v["close"]) if isinstance(v, dict) else float(v)
                if c > 0:
                    mp[ds] = c
    s = pd.Series([mp.get(d, np.nan) for d in cal_dates], dtype=np.float64).ffill().to_numpy(np.float64)
    ret = np.zeros(len(cal_dates), dtype=np.float64)
    if len(s) > 1:
        ret[1:] = np.where((s[:-1] > 0) & np.isfinite(s[:-1]) & np.isfinite(s[1:]), s[1:] / s[:-1] - 1.0, 0.0)
    return s, ret

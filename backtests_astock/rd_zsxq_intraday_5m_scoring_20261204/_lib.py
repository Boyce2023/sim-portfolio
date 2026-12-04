#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib.py — Shared helpers, piecewise-linear transforms, D15 metrics, and zero-leakage assertions."""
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
OUT_DIR = SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ZSXQ_EVENTS_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
PIT_PANEL_PQ = SIM / "backtests_astock/rd_zsxq_pit_upgrade_20261204/_cache/pit_panel_2025_2026.parquet"
IND_TS_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet"
MKT_PANEL_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"
RD049_CACHE = SIM / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache"
RD049_KLINE_JSON = DATA_DIR / "rd049_index_kline_cache.json"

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


def load_csi300_series(cal_dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    pq_path = RD049_CACHE / "raw_idx_sh000300.parquet"
    mp: dict[str, float] = {}
    if pq_path.exists():
        pq_df = pd.read_parquet(pq_path, columns=["trade_date", "close"])
        for d, c in zip(pq_df["trade_date"], pq_df["close"]):
            mp[str(d)[:10]] = float(c)
    if RD049_KLINE_JSON.exists():
        raw = json.loads(RD049_KLINE_JSON.read_text(encoding="utf-8"))
        for d, v in (raw.get("sh000300") or {}).items():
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


def calc_slot_nav(trades_df: pd.DataFrame, ret_col: str, fee_bps: float = 30.0) -> dict[str, Any]:
    """Single-slot non-overlapping sequential rotation (1 position at a time, tie-broken deterministically)."""
    if trades_df.empty:
        return {"n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "nav": 1.0, "mdd_pct": 0.0, "ex3_pct": 0.0}
    df = trades_df.sort_values(["dt", "score", "parsed_time", "prev_stk_amt_mkt_bps", "c6"],
                               ascending=[True, False, True, False, True]).copy()
    picked = []
    busy_until = ""
    fee = fee_bps / 10000.0
    for r in df.itertuples(index=False):
        if r.dt <= busy_until:
            continue
        val = getattr(r, ret_col)
        if not np.isfinite(val):
            continue
        picked.append((r.dt, float(val) - fee, str(r.exit_dt)))
        busy_until = str(r.exit_dt)
    if not picked:
        return {"n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "nav": 1.0, "mdd_pct": 0.0, "ex3_pct": 0.0}
    rets = np.array([x[1] for x in picked], dtype=np.float64)
    nav_arr = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav_arr]))
    dd = np.concatenate([[1.0], nav_arr]) / peak - 1.0
    sr = np.sort(rets)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)
    return {
        "n": int(len(rets)),
        "mean_pct": round(float(np.mean(rets) * 100.0), 3),
        "wr_pct": round(float(np.mean(rets > 0) * 100.0), 2),
        "nav": round(float(nav_arr[-1]), 4),
        "mdd_pct": round(float(-np.min(dd) * 100.0), 2),
        "ex3_pct": round(ex3, 3),
        "picked_dates": [x[0] for x in picked],
        "picked_rets": rets.tolist(),
    }


def calc_daily_ew(trades_df: pd.DataFrame, ret_col: str, fee_bps: float = 30.0) -> dict[str, Any]:
    """Daily equal-weighted portfolio metrics (avoids rescue-day clustering distortion)."""
    sub = trades_df[np.isfinite(trades_df[ret_col])].copy()
    if sub.empty:
        return {"n": 0, "days": 0, "mean_pct": 0.0, "ex3_pct": 0.0, "wr_pct": 0.0}
    fee = fee_bps / 10000.0
    sub["_net"] = sub[ret_col].to_numpy(np.float64) - fee
    d_means = sub.groupby("dt")["_net"].mean().to_numpy(np.float64)
    sr = np.sort(d_means)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)
    return {
        "n": int(len(sub)),
        "days": int(len(d_means)),
        "mean_pct": round(float(np.mean(d_means) * 100.0), 3),
        "ex3_pct": round(ex3, 3),
        "wr_pct": round(float(np.mean(d_means > 0) * 100.0), 2),
    }

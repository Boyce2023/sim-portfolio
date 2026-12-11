#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b1_data_lib.py — Load & validate PIT daily SFC, merged 5m bars, and HS300 index."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
W2_5M_PQ = SIM / "data/wave2_intraday_5m_pit.parquet"
ALL_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

SFC_COLS = [
    "date", "code6", "name", "mkt", "is_st", "listed_days",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
    "amt_yi", "amt_20d_mean", "dd_from_20d_high",
    "is_zt", "is_yizi", "is_dt", "zdjk_active", "reg_letter_10d", "tox_90d",
]


def load_hs300_and_calendar() -> tuple[dict[str, float], list[str]]:
    """Load sh000300 daily closes from s44_index_klines_cache.json and full SFC trading calendar."""
    with open(IDX_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    hs300 = {str(k)[:10]: float(v) for k, v in raw["sh000300"].items()}
    cal_df = pd.read_parquet(SFC_PQ, columns=["date"])
    cal = sorted(cal_df["date"].astype(str).str[:10].unique().tolist())
    return hs300, cal


def calc_limit_px(pre_close: float, mkt: str) -> tuple[float, float]:
    """Exact A-share 2-decimal limit-up and limit-down price for 10cm/20cm boards."""
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan, np.nan
    lim = 0.20 if mkt == "20cm" else 0.10
    zt = round(math.floor(pre_close * (1.0 + lim) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    dt = round(math.floor(pre_close * (1.0 - lim) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    return zt, dt


def load_subnew_daily_and_5m() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, np.ndarray]]]:
    """
    Load SFC rows (listed_days <= 60, mkt != 30cm) with causal T-1 lagged features,
    build per-stock daily index (qfq-adjusted & limit flags), and merge w2 + all5 5m bars.
    """
    sfc = pd.read_parquet(
        SFC_PQ,
        columns=SFC_COLS,
        filters=[("mkt", "!=", "30cm"), ("listed_days", "<=", 60)],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.drop_duplicates(subset=["date", "code6"], keep="last")
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    g = sfc.groupby("code6", sort=False)
    sfc["t1_amt"] = g["amt_yi"].shift(1)
    sfc["t2_amt"] = g["amt_yi"].shift(2)
    sfc["t1_dd20"] = g["dd_from_20d_high"].shift(1)
    sfc["t1_amt_20d_mean"] = g["amt_20d_mean"].shift(1)
    sfc["t1_amt_r20"] = sfc["t1_amt"] / sfc["t1_amt_20d_mean"]
    sfc["t1_close"] = g["close"].shift(1)
    sfc["t1_high"] = g["high"].shift(1)
    sfc["t1_dd_intraday"] = sfc["t1_close"] / sfc["t1_high"] - 1.0
    sfc["t2_cum_max_amt"] = g["amt_yi"].transform(lambda s: s.shift(2).expanding().max())
    sfc["t1_shrink_prev"] = sfc["t1_amt"] / sfc["t2_amt"]
    sfc["t1_shrink_pk"] = sfc["t1_amt"] / sfc["t2_cum_max_amt"]
    sfc["t1_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    sfc["adj_open"] = sfc["open"] / sfc["qfq_factor"]
    sfc["adj_low"] = sfc["low"] / sfc["qfq_factor"]
    sfc["adj_high"] = sfc["high"] / sfc["qfq_factor"]
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["ma5_exp"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    sfc["open_ret_calc"] = np.where(
        sfc["pre_close"].notna() & (sfc["pre_close"] > 0),
        sfc["open"] / sfc["pre_close"] - 1.0,
        np.nan,
    )

    daily_idx: dict[str, dict[str, Any]] = {}
    for c6, grp in sfc.groupby("code6", sort=False):
        dts = grp["date"].to_numpy(str)
        pre_c = grp["pre_close"].to_numpy(np.float64)
        mkts = grp["mkt"].to_numpy(str)
        lds = grp["listed_days"].to_numpy(np.int32)
        zt_arr = np.full(len(dts), np.nan, dtype=np.float64)
        dt_arr = np.full(len(dts), np.nan, dtype=np.float64)
        for i in range(len(dts)):
            # Daily limits apply from listed_days >= 6 (or pre-2023-04-10 main board d1..5; A2 is d6..30)
            if lds[i] >= 6:
                zt_arr[i], dt_arr[i] = calc_limit_px(float(pre_c[i]), str(mkts[i]))
        daily_idx[str(c6)] = {
            "dates": dts.tolist(),
            "d2i": {str(d): i for i, d in enumerate(dts)},
            "mkt": str(mkts[0]),
            "listed_days": lds,
            "open": grp["open"].to_numpy(np.float64),
            "high": grp["high"].to_numpy(np.float64),
            "low": grp["low"].to_numpy(np.float64),
            "close": grp["close"].to_numpy(np.float64),
            "pre_close": pre_c,
            "qfq": grp["qfq_factor"].to_numpy(np.float64),
            "ao": grp["adj_open"].to_numpy(np.float64),
            "ac": grp["adj_close"].to_numpy(np.float64),
            "al": grp["adj_low"].to_numpy(np.float64),
            "ma5": grp["ma5_adj"].to_numpy(np.float64),
            "ma5_exp": grp["ma5_exp"].to_numpy(np.float64),
            "amt_yi": grp["amt_yi"].to_numpy(np.float64),
            "is_zt": grp["is_zt"].fillna(False).to_numpy(bool),
            "is_yizi": grp["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": grp["is_dt"].fillna(False).to_numpy(bool),
            "zt_px": zt_arr,
            "dt_px": dt_arr,
            "open_ret": grp["open_ret_calc"].to_numpy(np.float64),
        }

    # Merge w2 (primary) and all5 (complement) strictly for subnew d1..30 non-ST non-30cm
    sub_mask = (sfc["listed_days"].between(1, 30)) & (~sfc["is_st"].fillna(False).astype(bool))
    sub_df = sfc[sub_mask].copy().reset_index(drop=True)
    need_keys = set(zip(sub_df["date"], sub_df["code6"]))
    sfc_open_map = {(r.date, r.code6): float(r.open) for r in sub_df.itertuples(index=False)}

    w2 = pd.read_parquet(W2_5M_PQ, columns=["date", "c6", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    w2["date"] = w2["date"].astype(str).str[:10]
    w2["c6"] = w2["c6"].astype(str).str.zfill(6)
    w2 = w2[pd.Series(list(zip(w2["date"], w2["c6"])), index=w2.index).isin(need_keys)].copy()
    w2_keys = set(zip(w2["date"], w2["c6"]))

    all5 = pd.read_parquet(ALL_5M_PQ, columns=["date", "c6", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    all5["date"] = all5["date"].astype(str).str[:10]
    all5["c6"] = all5["c6"].astype(str).str.zfill(6)
    all5_k = pd.Series(list(zip(all5["date"], all5["c6"])), index=all5.index)
    all5 = all5[all5_k.isin(need_keys) & (~all5_k.isin(w2_keys))].copy()

    m5 = pd.concat([w2.assign(_src="w2"), all5.assign(_src="all5")], ignore_index=True)
    m5 = m5.sort_values(["date", "c6", "hhmm_int"], kind="mergesort")

    bars_map: dict[tuple[str, str], dict[str, Any]] = {}
    scale_bad_keys: list[tuple[str, str]] = []
    # Vectorized chunking by 48-bar groups when uniform, with safe groupby fallback
    for (dt_s, c6_s), grp in m5.groupby(["date", "c6"], sort=False):
        if len(grp) != 48:
            continue
        op_arr = grp["open"].to_numpy(np.float64)
        ref_op = sfc_open_map.get((dt_s, c6_s), np.nan)
        if np.isfinite(ref_op) and ref_op > 0 and abs(op_arr[0] - ref_op) / ref_op > 0.03:
            scale_bad_keys.append((dt_s, c6_s))
            continue
        bars_map[(dt_s, c6_s)] = {
            "hhmm": grp["hhmm_int"].to_numpy(np.int32),
            "open": op_arr,
            "high": grp["high"].to_numpy(np.float64),
            "low": grp["low"].to_numpy(np.float64),
            "close": grp["close"].to_numpy(np.float64),
            "vol": grp["volume"].to_numpy(np.float64),
            "amt": grp["amount"].to_numpy(np.float64),
            "src": str(grp["_src"].iloc[0]),
        }
    sub_df["has_5m"] = [(d, c) in bars_map for d, c in zip(sub_df["date"], sub_df["code6"])]
    sub_df.attrs["scale_bad_keys"] = scale_bad_keys
    return sub_df, daily_idx, bars_map

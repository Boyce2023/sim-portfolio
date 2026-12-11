#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_subnew_data.py — Strict 09:25 PIT loader & stock array builder for Track A Subnew Audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PARQUET_PATH = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
IDX_PATH = ROOT / "sim-portfolio/scripts/s44_index_klines_cache.json"
OUT_DIR = Path(__file__).resolve().parent

COLS = [
    "date", "code6", "name", "mkt", "is_st", "listed_days",
    "open", "high", "low", "close", "pre_close", "qfq_factor",
    "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct",
    "float_mv_yi", "real_free_mcap_yi", "dd_from_20d_high",
    "dist_ma5", "amt_20d_mean", "is_zt", "is_yizi", "is_dt",
    "streak", "zt_cnt_20d", "lhb_listed", "zdjk_active",
    "reg_letter_10d", "tox_90d",
]


def load_hs300() -> tuple[list[str], dict[str, float]]:
    """Load sh000300 daily close-to-close return map and full trading calendar."""
    raw = json.loads(IDX_PATH.read_text(encoding="utf-8"))["sh000300"]
    dts = sorted(d for d in raw.keys() if "2021-01-04" <= d <= "2026-12-10")
    all_dts = sorted(raw.keys())
    ret_map: dict[str, float] = {}
    for i in range(1, len(all_dts)):
        p, c = raw[all_dts[i - 1]], raw[all_dts[i]]
        if p > 0:
            ret_map[all_dts[i]] = float(c / p - 1.0)
    return dts, ret_map


def load_subnew_universe(max_listed_days: int = 85) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Load strict PIT subnew panel (d1..85) with full-market cross-sectional ranks & exact T-1 shifts."""
    df = pd.read_parquet(PARQUET_PATH, columns=COLS)
    df = df.drop_duplicates(subset=["date", "code6"], keep="last")
    valid_mkt = (
        (df["mkt"] != "30cm")
        & (~df["code6"].str[0].isin(["4", "8"]))
        & (~df["code6"].str.startswith("92"))
        & (~df["is_st"].fillna(False))
        & (df["amt_yi"] > 0)
    )
    df = df.loc[valid_mkt].copy()
    df["amt_pct_rk"] = df.groupby("date")["amt_yi"].rank(pct=True).astype(np.float32)
    df["turn_pct_rk"] = df.groupby("date")["turn_pct"].rank(pct=True).astype(np.float32)

    sub_codes = df.loc[df["listed_days"] <= 60, "code6"].unique()
    sub = df[df["code6"].isin(sub_codes) & (df["listed_days"] <= max_listed_days)].copy()
    sub = sub.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    del df
    return _attach_pit_features(sub)


def _attach_pit_features(sub: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute strict T-1 shifted features, PIT d1 open_float_mv_yi, buyability, and exit arrays."""
    qf = sub["qfq_factor"].replace(0, np.nan).fillna(1.0).to_numpy(np.float64)
    adj_h = sub["high"].to_numpy(np.float64) / qf
    adj_c = sub["close"].to_numpy(np.float64) / qf
    sub["_adj_h"] = adj_h
    g = sub.groupby("code6", sort=False)

    cum_pk = g["_adj_h"].cummax().to_numpy(np.float64)
    sub["dd_from_peak"] = np.where(cum_pk > 0, adj_c / cum_pk - 1.0, np.nan).astype(np.float32)
    sub["amt_5d_mean"] = g["amt_yi"].rolling(5, min_periods=3).mean().to_numpy(np.float32)
    d1_map = sub.loc[sub["listed_days"] == 1].set_index("code6")["amt_yi"].to_dict()
    sub["d1_amt_yi"] = sub["code6"].map(d1_map).astype(np.float32)

    t1_cols = [
        "amt_yi", "amt_pct_rk", "turn_pct", "turn_pct_rk", "dd_from_20d_high",
        "dd_from_peak", "amt_20d_mean", "amt_5d_mean", "ret", "intraday_ret",
        "is_zt", "is_dt", "zt_cnt_20d", "lhb_listed", "zdjk_active",
        "reg_letter_10d", "tox_90d", "float_mv_yi", "real_free_mcap_yi",
    ]
    for col in t1_cols:
        sub[f"t1_{col}"] = g[col].shift(1)

    sub.drop(columns=["_adj_h"], inplace=True)
    sub["open_float_mv_yi"] = np.where(
        sub["close"] > 0, sub["float_mv_yi"] * (sub["open"] / sub["close"]), np.nan
    ).astype(np.float32)
    sub["is_nolimit_day"] = (
        ((sub["mkt"] == "20cm") & (sub["listed_days"] <= 5))
        | (sub["mkt"].isin(["SH10", "SZ10"]) & (sub["date"] >= "2023-04-10") & (sub["listed_days"] <= 5))
    )

    op, cl, pc = sub["open"].to_numpy(np.float64), sub["close"].to_numpy(np.float64), sub["pre_close"].to_numpy(np.float64)
    or_a = sub["open_ret"].to_numpy(np.float64)
    is_20 = (sub["mkt"] == "20cm").to_numpy(bool)
    nolim = sub["is_nolimit_day"].to_numpy(bool)
    yz_zt = (sub["is_yizi"].fillna(False) & sub["is_zt"].fillna(False)).to_numpy(bool)
    lim_open = np.where(is_20, or_a >= 0.195, or_a >= 0.095)
    px_ok = (op > 0) & (cl > 0) & ((pc > 0) | (sub["listed_days"].to_numpy() == 1))
    sub["is_buyable"] = px_ok & (nolim | ((~yz_zt) & (~lim_open)))

    post_lim = (sub["listed_days"] > 5).to_numpy(bool)
    lim_r = np.where(is_20, 1.20, 1.10)
    dt_px = np.floor(np.where(pc > 0, pc, 0.0) * (2.0 - lim_r) * 100.0 + 0.5) / 100.0
    min_r = np.where(is_20, 0.190, 0.092)
    is_dt = sub["is_dt"].fillna(False).to_numpy(bool)
    is_open_dt = post_lim & (pc > 0) & (op <= dt_px + 0.011) & (or_a <= -(min_r - 0.005))
    is_yizi_dt = is_dt & is_open_dt & (sub["high"].to_numpy(np.float64) <= dt_px + 0.011)
    sub["is_open_dt"] = is_open_dt
    sub["is_yizi_dt"] = is_yizi_dt

    stock_arrays: dict[str, dict[str, Any]] = {}
    for c6, grp in sub.groupby("code6", sort=False):
        dts = grp["date"].tolist()
        stock_arrays[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": grp["open"].to_numpy(np.float64),
            "close": grp["close"].to_numpy(np.float64),
            "ret": grp["ret"].fillna(0.0).to_numpy(np.float64),
            "open_ret": grp["open_ret"].fillna(0.0).to_numpy(np.float64),
            "intra": grp["intraday_ret"].fillna(0.0).to_numpy(np.float64),
            "dist_ma5": grp["dist_ma5"].to_numpy(np.float64),
            "is_zt": grp["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": grp["is_dt"].fillna(False).to_numpy(bool),
            "is_open_dt": grp["is_open_dt"].to_numpy(bool),
            "is_yizi_dt": grp["is_yizi_dt"].to_numpy(bool),
        }
    return sub, stock_arrays

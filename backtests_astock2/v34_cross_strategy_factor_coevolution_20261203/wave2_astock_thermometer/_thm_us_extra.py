#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_thm_us_extra.py — Strictly PIT US S4 1d/5d/20d returns + 9 US Sector Baskets.
Causal timestamps:
  - EOD (T 14:55): us_date < T (morning CST 05:00 on T)
  - T+1 Open (T+1 09:25): us_date < T+1 (morning CST 05:00 on T+1)
Zero yfinance (D12). Reads strictly <= end_cutoff from local us_price_db/all_daily.parquet.
"""
from __future__ import annotations

import bisect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

from _thm_pit_builders import US_PARQ, US_SECTOR_BASKETS

US_CHAINS_S4: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}


def load_us_dual_ctx(end_cutoff: str) -> dict[str, Any]:
    """Load both 9 US sector baskets & 7 S4 US chains (1d/3d/5d/20d) strictly <= end_cutoff."""
    all_tks = sorted({t for tks in US_SECTOR_BASKETS.values() for t in tks} | {t for tks in US_CHAINS_S4.values() for t in tks})
    us = pd.read_parquet(US_PARQ, columns=["date", "ticker", "adj_close"])
    us = us[us["ticker"].isin(all_tks)].copy()
    us["dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    us = us[(us["dt"] >= "2020-09-01") & (us["dt"] <= end_cutoff)].sort_values(["ticker", "dt"])
    us = us.drop_duplicates(["ticker", "dt"], keep="last").reset_index(drop=True)
    g = us.groupby("ticker", sort=False)["adj_close"]
    us["r1"] = g.pct_change(1)
    us["r3"] = g.pct_change(3)
    us["r5"] = g.pct_change(5)
    us["r20"] = g.pct_change(20)

    tk_dts: dict[str, list[str]] = {}
    tk_vals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    all_dts_set = set()
    for tk, grp in us.groupby("ticker", sort=False):
        dts = grp["dt"].tolist()
        all_dts_set.update(dts)
        tk_dts[str(tk)] = dts
        tk_vals[str(tk)] = (
            grp["r1"].to_numpy(float),
            grp["r3"].to_numpy(float),
            grp["r5"].to_numpy(float),
            grp["r20"].to_numpy(float),
        )

    us_dates = sorted(all_dts_set)
    sec_daily: dict[str, dict[str, tuple[float, float, float]]] = {}
    for sec, tks in US_SECTOR_BASKETS.items():
        sub = us[us["ticker"].isin(tks)]
        grp = sub.groupby("dt", sort=True)[["r1", "r3", "r20"]].mean()
        sec_daily[sec] = {
            str(d): (
                float(rw["r1"]) if pd.notna(rw["r1"]) else np.nan,
                float(rw["r3"]) if pd.notna(rw["r3"]) else np.nan,
                float(rw["r20"]) if pd.notna(rw["r20"]) else np.nan,
            )
            for d, rw in grp.iterrows()
        }

    s4_daily: dict[int, dict[str, tuple[float, float, float]]] = {}
    for cid, tks in US_CHAINS_S4.items():
        sub = us[us["ticker"].isin(tks)]
        grp = sub.groupby("dt", sort=True)[["r1", "r5", "r20"]].mean()
        s4_daily[cid] = {
            str(d): (
                float(rw["r1"]) if pd.notna(rw["r1"]) else np.nan,
                float(rw["r5"]) if pd.notna(rw["r5"]) else np.nan,
                float(rw["r20"]) if pd.notna(rw["r20"]) else np.nan,
            )
            for d, rw in grp.iterrows()
        }

    return {"us_dates": us_dates, "sec_daily": sec_daily, "s4_daily": s4_daily}


def query_us_as_of(us_ctx: dict[str, Any], sec_name: str, s4_cid: int, a_date: str) -> tuple[float, float, float, float, float, float]:
    """Return (sec_1d, sec_3d, sec_20d, s4_1d, s4_5d, s4_20d) for strictly us_date < a_date (fresh <= 5 cal days)."""
    us_dates = us_ctx["us_dates"]
    idx = bisect.bisect_left(us_dates, a_date) - 1
    if idx < 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    u_dt = us_dates[idx]
    if (pd.Timestamp(a_date) - pd.Timestamp(u_dt)).days > 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    s_t = us_ctx["sec_daily"].get(sec_name, {}).get(u_dt, (np.nan, np.nan, np.nan)) if sec_name else (np.nan, np.nan, np.nan)
    c_t = us_ctx["s4_daily"].get(s4_cid, {}).get(u_dt, (np.nan, np.nan, np.nan)) if s4_cid >= 0 else (np.nan, np.nan, np.nan)
    return s_t[0], s_t[1], s_t[2], c_t[0], c_t[1], c_t[2]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared zero-PE, zero-yfinance PIT feature loader for all modular sector stock pickers."""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
POOLS_JSON = DATA / "mainline_master/l3_core_pools_latest.json"
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
DAILY_PQ = DATA / "cn_hk_price_db/a_daily.parquet"
ZSXQ_FEAT_PQ = DATA / "feature_store/zsxq_stock_pit_features.parquet"
ZSXQ_TEXT_PQ = DATA / "zsxq_unified_ssot_pit.parquet"
BROKER_PQ = DATA / "a_broker_reports_5y_pit.parquet"
NOTICES_DB = DATA / "cninfo_notices_5y_pit.db"
IR_QA_DB = DATA / "cninfo_ir_qa_5y_pit.db"


def load_l3_pools_index() -> tuple[dict[str, list[str]], dict[str, str]]:
    raw = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    seg_to_codes: dict[str, list[str]] = {}
    seg_to_l1: dict[str, str] = {}
    for l1, segs in raw["l1_segments"].items():
        for s in segs:
            seg_to_codes[s["seg"]] = [str(c)[:6] for c in s["codes"]]
            seg_to_l1[s["seg"]] = l1
    return seg_to_codes, seg_to_l1


def rank_pct(vals: np.ndarray) -> np.ndarray:
    return pd.Series(vals).rank(ascending=True, pct=True).fillna(0.5).to_numpy(dtype=np.float64)


def load_pool_pit_snapshot(codes: list[str], trade_date: str) -> pd.DataFrame:
    """Load strictly PIT (<= trade_date) tape, liquidity, 60d return, 60d ZSXQ days & 120d broker count."""
    codes = sorted({str(c)[:6] for c in codes})
    d_end = dt.date.fromisoformat(trade_date)
    d_sfc0 = (d_end - dt.timedelta(days=120)).isoformat()
    d_br0 = (d_end - dt.timedelta(days=185)).isoformat()

    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "is_st", "amt_yi", "amt_20d_mean", "real_free_mcap_yi", "fund_hold_pct_float"])
        .filter((pl.col("code6").is_in(codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= d_sfc0) & (pl.col("date").cast(pl.String).str.slice(0, 10) <= trade_date))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .sort(["code6", "dt"])
        .collect(engine="streaming")
        .to_pandas()
    )
    px = (
        pl.scan_parquet(DAILY_PQ)
        .select(["ticker", "date", "close", "qfq_factor"])
        .filter((pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(codes)) & (pl.col("date").cast(pl.String).str.slice(0, 10) >= d_sfc0) & (pl.col("date").cast(pl.String).str.slice(0, 10) <= trade_date))
        .with_columns([
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code6"),
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            (pl.col("close") / pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0)).alias("ac"),
        ])
        .sort(["code6", "dt"])
        .collect(engine="streaming")
        .to_pandas()
    )
    zf = (
        pl.scan_parquet(ZSXQ_FEAT_PQ)
        .select(["trade_date", "code6", "eod_indep_cnt"])
        .filter((pl.col("code6").is_in(codes)) & (pl.col("trade_date") >= d_sfc0) & (pl.col("trade_date") <= trade_date))
        .collect(engine="streaming")
        .to_pandas()
    )
    br = (
        pl.scan_parquet(BROKER_PQ)
        .select(["publish_date", "code"])
        .filter((pl.col("code").is_in(codes)) & (pl.col("publish_date") >= d_br0) & (pl.col("publish_date") <= trade_date))
        .collect(engine="streaming")
        .to_pandas()
    )

    # Last 60 trading dates from sfc for exact 60-trading-day ZSXQ count
    all_dts = sorted(sfc["dt"].unique().tolist())
    win60_start = all_dts[-60] if len(all_dts) >= 60 else (all_dts[0] if all_dts else d_sfc0)
    z60_map = zf[(zf["trade_date"] >= win60_start) & (zf["eod_indep_cnt"].fillna(0) > 0)].groupby("code6")["trade_date"].nunique().to_dict()
    br_map = br.groupby("code").size().to_dict()

    rows = []
    for c in codes:
        gs = sfc[sfc["code6"] == c]
        if gs.empty:
            continue
        last = gs.iloc[-1]
        a20 = float(last["amt_20d_mean"]) if pd.notna(last["amt_20d_mean"]) else np.nan
        vr5 = float(gs["amt_yi"].tail(5).mean() / a20) if (np.isfinite(a20) and a20 > 0) else np.nan
        gp = px[px["code6"] == c]
        r20 = float(gp["ac"].iloc[-1] / gp["ac"].iloc[-21] - 1.0) if len(gp) >= 21 else (float(gp["ac"].iloc[-1] / gp["ac"].iloc[0] - 1.0) if len(gp) >= 5 else np.nan)
        r60 = float(gp["ac"].iloc[-1] / gp["ac"].iloc[-61] - 1.0) if len(gp) >= 61 else (float(gp["ac"].iloc[-1] / gp["ac"].iloc[0] - 1.0) if len(gp) >= 5 else np.nan)
        rows.append({
            "code": c, "name": str(last["name"] or c), "is_st": bool(last["is_st"]),
            "fmcap_yi": float(last["real_free_mcap_yi"]) if pd.notna(last["real_free_mcap_yi"]) else np.nan,
            "amt20_yi": a20, "vr5": vr5, "r20": r20, "r60": r60,
            "fhold_pct": float(last["fund_hold_pct_float"]) if pd.notna(last["fund_hold_pct_float"]) else 0.0,
            "zd60": int(z60_map.get(c, 0)), "br120": int(br_map.get(c, 0)),
        })
    return pd.DataFrame(rows)

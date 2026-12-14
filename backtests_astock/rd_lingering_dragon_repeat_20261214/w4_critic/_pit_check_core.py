#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pit_check_core.py — Raw-table PIT verification helpers for Gate 5 Critic."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")


def exact_zt_dt_px(pre_close: float, mkt: str) -> tuple[float, float]:
    lim = 0.20 if mkt == "20cm" else 0.10
    zt = math.floor(pre_close * (1.0 + lim) * 100.0 + 0.5) / 100.0
    dt = math.floor(pre_close * (1.0 - lim) * 100.0 + 0.5) / 100.0
    return zt, dt


def load_raw_tables(codes: set[str]):
    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=[
            "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
            "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
            "ret", "open_ret", "amt_yi", "turn_pct", "is_zt", "is_yizi", "is_dt",
            "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
        ],
    )
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(codes)].copy()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    # Precompute causal rolling T-1 features directly from raw sfc
    sfc["amt_ma5"] = sfc.groupby("code6")["amt_yi"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["amt_vs_ma5"] = sfc["amt_yi"] / sfc["amt_ma5"]

    lb = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet")
    ls = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet")
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["code6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb = lhb[lhb["code6"].isin(codes)].copy()
    lhb["date"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb["dept_code"] = lhb["OPERATEDEPT_CODE"].astype(str).str.strip()
    lhb["is_3d"] = lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
    for c in ("BUY", "SELL", "NET"):
        lhb[c] = pd.to_numeric(lhb[c], errors="coerce").fillna(0.0)

    tgb_v = pd.read_parquet(SIM / "data/tgb_kol_structured_views.parquet",
        columns=["fragment_id", "pub_dt", "target_buy_date", "tradable_at_open", "code6", "stance", "conviction", "session_bucket"])
    tgb_v["code6"] = tgb_v["code6"].astype(str).str.zfill(6)
    tgb_v = tgb_v[tgb_v["code6"].isin(codes)].copy()
    return sfc, lhb, tgb_v


def check_c4_lhb(lhb: pd.DataFrame, sig_date: str, buy_date: str, code6: str) -> tuple[str, float, bool]:
    sub = lhb[(lhb["date"] == sig_date) & (lhb["code6"] == code6) & (lhb["dept_code"] == "10026937")]
    s1 = sub[~sub["is_3d"]].drop_duplicates(["TRADE_ID", "BUY", "SELL"])
    s3 = sub[sub["is_3d"]].drop_duplicates(["TRADE_ID", "BUY", "SELL"])
    if len(s1) > 0 and len(s3) > 0:
        ltype, net_w = "BOTH_1D_3D", float(s1["NET"].max()) / 1e4
    elif len(s1) > 0:
        ltype, net_w = "1D_ONLY", float(s1["NET"].max()) / 1e4
    elif len(s3) > 0:
        ltype, net_w = "3D_ONLY", float(s3["NET"].max()) / 1e4
    else:
        ltype, net_w = "NONE", 0.0
    pit_ok = (sig_date < buy_date) and (ltype != "NONE") and (net_w > 0)
    return ltype, round(net_w, 1), pit_ok


def check_c5_tgb(tgb_v: pd.DataFrame, buy_date: str, code6: str) -> tuple[str, int, bool]:
    cutoff = f"{buy_date} 09:25:00"
    sub = tgb_v[(tgb_v["target_buy_date"].astype(str).str[:10] == buy_date) & (tgb_v["code6"] == code6)]
    if sub.empty:
        return "", 0, False
    valid = sub[(sub["pub_dt"].astype(str) <= cutoff) & (sub["tradable_at_open"] == True)]
    max_dt = str(valid["pub_dt"].max()) if len(valid) else str(sub["pub_dt"].max())
    return max_dt, int(len(valid)), len(valid) > 0

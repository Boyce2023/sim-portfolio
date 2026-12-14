#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4c_common.py — Shared constants, paths, and strict PIT metrics for Wave 4C."""
from __future__ import annotations

import json, os, sys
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
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
TRACK4 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W2B_EMO_PQ = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch/_cache/daily_regime_emotion_pit.parquet"
MANIFEST_JSON = TRACK4 / "wave3_verified_17strats_manifest.json"

TIER7_ORDER = [
    "T1_lt1.0T", "T2_1.0_1.3T", "T3_1.3_1.5T", "T4_1.5_1.7T",
    "T5_1.7_2.0T", "T6_2.0_2.2T", "T7_ge2.2T",
]
TIER4_ORDER = ["B1_lt1.3T", "B2_1.3_1.7T", "B3_1.7_2.0T", "B4_ge2.0T"]


def tier7_label(v: float) -> str:
    if not np.isfinite(v):
        return "UNKNOWN"
    if v < 1.0:
        return "T1_lt1.0T"
    if v < 1.3:
        return "T2_1.0_1.3T"
    if v < 1.5:
        return "T3_1.3_1.5T"
    if v < 1.7:
        return "T4_1.5_1.7T"
    if v < 2.0:
        return "T5_1.7_2.0T"
    if v < 2.2:
        return "T6_2.0_2.2T"
    return "T7_ge2.2T"


def load_emo_table() -> pd.DataFrame:
    df = pd.read_parquet(W2B_EMO_PQ)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["tier7_t1"] = [tier7_label(float(v)) for v in df["mkt_amt_t1_T"]]
    return df


def norm_v3_ledger(df: pd.DataFrame, sid_label: str) -> pd.DataFrame:
    d = df.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    if "sig_date" not in d.columns and "signal_date" in d.columns:
        d["sig_date"] = d["signal_date"]
    d["sig_date"] = d["sig_date"].astype(str).str[:10]
    if "gross_ret" not in d.columns and "net_ret_080" in d.columns:
        d["gross_ret"] = (1.0 + d["net_ret_080"].astype(float)) / 0.992 - 1.0
    d["net_ret"] = (1.0 + d["gross_ret"].astype(float)) * 0.992 - 1.0
    if "buy_hhmm" not in d.columns:
        d["buy_hhmm"] = 925
    if "exit_hhmm" not in d.columns:
        d["exit_hhmm"] = 1500
    if "score" not in d.columns:
        d["score"] = 0.0
    d["sid"] = sid_label
    return d

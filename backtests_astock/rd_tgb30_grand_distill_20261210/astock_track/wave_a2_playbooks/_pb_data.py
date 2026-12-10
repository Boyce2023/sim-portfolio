#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pb_data.py — PIT data loader, KPL theme mapper, and exit simulator for P01..P05."""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
M3_LEDGER = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit/fm_trade_ledger_s44.csv"

IGNORE_PLATES = {"", "无", "其他", "公告", "ST板块", "次新股", "新股与次新股"}
PAREN_RE = re.compile(r"^([^()（）]+)[(（]([^()（）]+)[)）]$")

ERAS = [
    ("21-24_DEV1", "2021-02-01", "2024-12-31"),
    ("2025_DEV2", "2025-01-02", "2025-12-31"),
    ("2026_OOS", "2026-01-05", "2026-12-03"),
    ("5Y_ALL", "2021-02-01", "2026-12-03"),
]


def load_csi300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, d2prev, ret


def load_sfc_packed() -> tuple[dict[str, dict[str, Any]], list[str]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "is_zt", "is_yizi", "is_dt",
        "streak", "zt_cnt_20d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    cal = sorted(df["date"].unique().tolist())

    packed: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        n = len(g)
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        adjf = np.where(cl > 0, ac / cl, 1.0)
        ao = op * adjf
        ah = hi * adjf
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        zt = g["is_zt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)

        # Causal rolling windows up to each index s
        ac_s = pd.Series(ac)
        ah_s = pd.Series(ah)
        amt_s = pd.Series(amt)
        stk_s = pd.Series(stk)
        max_ac20 = ac_s.rolling(20, min_periods=20).max().to_numpy(float)
        max_ac60 = ac_s.rolling(60, min_periods=60).max().to_numpy(float)
        prior_ah59 = ah_s.shift(1).rolling(59, min_periods=59).max().to_numpy(float)
        pre_ma20 = amt_s.shift(2).rolling(20, min_periods=20).mean().to_numpy(float)
        max_stk20 = stk_s.rolling(20, min_periods=1).max().to_numpy(int)
        max_stk_p19 = stk_s.shift(1).rolling(19, min_periods=1).max().fillna(0).to_numpy(int)

        ds_last = np.full(n, 999, dtype=int)
        ds_prior = np.full(n, 999, dtype=int)
        last_z = -9999
        prev_z = -9999
        for j in range(n):
            if zt[j]:
                prev_z = last_z
                last_z = j
                ds_last[j] = 0
                ds_prior[j] = (j - prev_z) if prev_z >= 0 else 999
            else:
                ds_last[j] = (j - last_z) if last_z >= 0 else 999
                ds_prior[j] = ds_last[j]

        packed[c6] = {
            "c6": c6, "name": str(g["name"].iloc[-1]), "is_20": (g["mkt"].iloc[0] == "20cm"),
            "dts": g["date"].tolist(), "d2i": {d: j for j, d in enumerate(g["date"].tolist())},
            "is_st": g["is_st"].fillna(False).to_numpy(bool),
            "ldays": g["listed_days"].fillna(0).to_numpy(int),
            "op": op, "cl": cl, "ac": ac, "ao": ao,
            "ret": g["ret"].fillna(0.0).to_numpy(float),
            "op_r": g["open_ret"].fillna(0.0).to_numpy(float),
            "amt": amt, "amt20": g["amt_20d_mean"].fillna(0.0).to_numpy(float),
            "pre_ma20": pre_ma20,
            "dd20": g["dd_from_20d_high"].fillna(-1.0).to_numpy(float),
            "dma5": g["dist_ma5"].fillna(-1.0).to_numpy(float),
            "dma20": g["dist_ma20"].fillna(-1.0).to_numpy(float),
            "is_zt": zt, "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "stk": stk, "zt20": g["zt_cnt_20d"].fillna(0).to_numpy(int),
            "max_ac20": max_ac20, "max_ac60": max_ac60, "prior_ah59": prior_ah59,
            "max_stk20": max_stk20, "max_stk_p19": max_stk_p19,
            "ds_last": ds_last, "ds_prior": ds_prior,
        }
    return packed, cal

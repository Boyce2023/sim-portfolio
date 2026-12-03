#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
astock2_pit_factors.py — Attach the 5 validated astock2 PIT factors strictly
truncated <= buy_date-1 (or <= buy_date 09:25:00 for notices / <= 05:00 CST US):
  F1: SW2 3-layer heat + daily regime (pit_flash_ir_industry_heat + sw_2021_pit_clean)
  F2: KPL 20d PIT theme pulse (S3_Theme_SecIn20 kpl_only, n_liq in [5,250], dd120/r5/r20)
  F3: US_CHAINS_S4 (1d overnight drop + 5d/20d momentum & excess vs SPY)
  F4: Policy bottom & W1B two-stage rebound macro panel (lagged T-1)
  F5: Regulatory toxic notices (pit_reg_tox_notices_5y_complete <= buy_date 09:25:00)
"""
from __future__ import annotations

import bisect
import json
import re
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from pit_data_loader import load_daily_zt_ledger
from theme_config import CACHE_DIR, SIM, US_PARQUET

V3_DATA_FEED_DIR = SIM / "backtests_astock/v3_long_term_strategy"
V33_DIR = SIM / "backtests_astock2/v33_s1_s3_local_pit_theme_20261202"
for _p in (str(V3_DATA_FEED_DIR), str(V33_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_theme_core as ptc  # noqa: E402

DATA_DIR = SIM / "data"
SW_PIT = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
HEAT_PIT = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
REG_PIT = DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet"
PB_PIT = DATA_DIR / "v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
W1B_PIT = DATA_DIR / "v3_deps/w1b_daily_pit_panel_2016_2026.parquet"
TOX_PIT = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
SPY_PQ = DATA_DIR / "us_price_db/benchmarks/SPY.parquet"
KPL_MERGED = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"

US_CHAINS_S4 = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}


def map_sw_to_us_chain_s4(sw1: str, sw2: str) -> int:
    if sw2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"): return 0
    if sw2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"): return 1
    if sw2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"): return 2
    if sw2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"): return 3
    if sw2 in ("消费电子", "光学光电子"): return 4
    if sw2 in ("化学制药", "生物制品", "医疗服务", "医疗器械"): return 5
    if sw2 in ("工业金属", "小金属", "能源金属", "贵金属", "油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采"): return 6
    if sw1 in ("通信", "计算机"): return 0
    if sw1 == "电子": return 1
    if sw1 in ("电力设备", "机械设备"): return 2
    if sw1 == "汽车": return 3
    if sw1 == "医药生物": return 5
    if sw1 in ("有色金属", "石油石化", "煤炭"): return 6
    return -1


def build_sw_lookup() -> dict[str, list[tuple[str, str, str, str]]]:
    sw = pd.read_parquet(SW_PIT)
    sw = sw[sw["is_sw2021"] == True].copy()
    sw["code6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    mp = defaultdict(list)
    for r in sw.itertuples(index=False):
        mp[r.code6].append((r.sd, r.ed, str(r.sw1 or ""), str(r.sw2 or "")))
    return mp


def get_sw_pit(mp, c6: str, bd: str) -> tuple[str, str]:
    for sd, ed, s1, s2 in mp.get(c6, []):
        if sd <= bd <= ed:
            return s1, s2
    return "", ""


def compute_us_chains_s4(buy_dates: list[str]) -> dict[tuple[str, int], dict[str, float]]:
    tks = sorted({t for v in US_CHAINS_S4.values() for t in v})
    us = pd.read_parquet(US_PARQUET, columns=["date", "ticker", "adj_close"])
    us = us[us["ticker"].isin(tks)].copy()
    us["dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    us = us[(us["dt"] >= "2020-09-01") & (us["dt"] <= "2026-11-30")].sort_values(["ticker", "dt"])
    spy = pd.read_parquet(SPY_PQ).reset_index()
    dc = "date" if "date" in spy.columns else ("Date" if "Date" in spy.columns else spy.columns[0])
    sdt = pd.to_datetime(spy[dc])
    if isinstance(sdt.dtype, pd.DatetimeTZDtype):
        sdt = sdt.dt.tz_localize(None)
    spy["dt"] = sdt.dt.strftime("%Y-%m-%d")
    spy["ticker"] = "SPY"
    spy_sub = spy[(spy["dt"] >= "2020-09-01") & (spy["dt"] <= "2026-11-30")][["dt", "ticker", "adj_close"]]
    df = pd.concat([us[["dt", "ticker", "adj_close"]], spy_sub], ignore_index=True).sort_values(["ticker", "dt"])

    tk_map = {}
    for tk, g in df.groupby("ticker", sort=False):
        g = g.drop_duplicates("dt", keep="last").reset_index(drop=True)
        ac = g["adj_close"].to_numpy(float)
        r1 = np.concatenate([[np.nan], ac[1:] / np.maximum(ac[:-1], 1e-9) - 1.0])
        r5 = np.concatenate([np.full(5, np.nan), ac[5:] / np.maximum(ac[:-5], 1e-9) - 1.0]) if len(ac) > 5 else np.full(len(ac), np.nan)
        r20 = np.concatenate([np.full(20, np.nan), ac[20:] / np.maximum(ac[:-20], 1e-9) - 1.0]) if len(ac) > 20 else np.full(len(ac), np.nan)
        tk_map[tk] = (g["dt"].tolist(), r1, r5, r20)

    spy_dts, spy_r1, spy_r5, spy_r20 = tk_map["SPY"]
    res = {}
    for bd in sorted(set(buy_dates)):
        i_sp = bisect.bisect_left(spy_dts, bd) - 1
        sp5 = spy_r5[i_sp] if i_sp >= 0 else np.nan
        sp20 = spy_r20[i_sp] if i_sp >= 0 else np.nan
        for cid, mbs in US_CHAINS_S4.items():
            v1, v5, v20 = [], [], []
            for tk in mbs:
                if tk not in tk_map: continue
                dts, r1, r5, r20 = tk_map[tk]
                ix = bisect.bisect_left(dts, bd) - 1
                if ix >= 0 and (pd.Timestamp(bd) - pd.Timestamp(dts[ix])).days <= 5:
                    if np.isfinite(r1[ix]): v1.append(r1[ix])
                    if np.isfinite(r5[ix]): v5.append(r5[ix])
                    if np.isfinite(r20[ix]): v20.append(r20[ix])
            c5 = float(np.mean(v5)) if v5 else np.nan
            c20 = float(np.mean(v20)) if v20 else np.nan
            res[(bd, cid)] = {
                "1d": float(np.mean(v1)) if v1 else np.nan,
                "5d": c5,
                "20d": c20,
                "ex5": float(c5 - sp5) if np.isfinite(c5) and np.isfinite(sp5) else np.nan,
                "ex20": float(c20 - sp20) if np.isfinite(c20) and np.isfinite(sp20) else np.nan,
            }
    return res

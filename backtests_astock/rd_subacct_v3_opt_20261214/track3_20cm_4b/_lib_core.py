#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_core.py — Strict-PIT market context, SFC loader, A1..A4 & 5m bar loader."""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
TRACK3_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RP_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio"
RD1_W2 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"

for _p in (SIM / "scripts", TRANS_DIR, RP_DIR, RD1_W3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
import s44_rules_engine as eng  # noqa: E402

SFC_PQ = c26.SFC_PQ
BREADTH_PQ = c26.BREADTH_PQ
M5_ALL_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
M5_UNION_FILES = [
    SIM / "data/all_strategies_5m_complete_pit.parquet",
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    SIM / "data/wave2_laiwuying_5m_pit.parquet",
    SIM / "data/wave2_core30_dip_5m_pit.parquet",
    SIM / "data/wave2_intraday_5m_pit.parquet",
    SIM / "data/wave2_astock2_5m_pit.parquet",
]


def load_5m_bars(codes: set[str], daily_open: dict[tuple[str, str], float], daily_close: dict[tuple[str, str], float], only_all_strat: bool = False) -> dict[tuple[str, str], np.ndarray]:
    """Load 48-bar 5m OHLCV arrays keyed by (date, code6) with +/-2% daily open/close check."""
    files = [M5_ALL_PQ] if only_all_strat else M5_UNION_FILES
    bars: dict[tuple[str, str], np.ndarray] = {}
    c_list = sorted(codes)
    if not c_list:
        return bars
    for fp in files:
        if not fp.exists():
            continue
        p5 = pq.read_table(fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume"], filters=[("c6", "in", c_list)]).to_pandas()
        if p5.empty:
            continue
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5["date"] = p5["date"].astype(str).str[:10]
        p5 = p5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
        c6v, dtv = p5["c6"].to_numpy(), p5["date"].to_numpy()
        mat = p5[["hhmm_int", "open", "high", "low", "close", "volume"]].to_numpy(float)
        chg = np.flatnonzero((c6v[1:] != c6v[:-1]) | (dtv[1:] != dtv[:-1])) + 1
        for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c6v)]))):
            k = (str(dtv[s]), str(c6v[s]))
            if k not in bars and e - s == 48:
                so, sc = daily_open.get(k, 0.0), daily_close.get(k, 0.0)
                if so > 0 and abs(mat[s, 1] - so) / so <= 0.02 and sc > 0 and abs(mat[e - 1, 4] - sc) / sc <= 0.02:
                    bars[k] = mat[s:e]
    return bars


def dt_px(pre_c: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return math.floor(pre_c * mult * 100.0 + 0.5) / 100.0


def zt_px(pre_c: float, mkt: str) -> float:
    mult = 1.20 if mkt == "20cm" else 1.10
    return math.floor(pre_c * mult * 100.0 + 0.5) / 100.0


_ZDJK_CACHE: dict[tuple[str, str], set[str]] = {}


def is_zdjk_pit(sig_date: str, buy_date: str, code6: str) -> bool:
    key = (str(sig_date)[:10], str(buy_date)[:10])
    if key[0] < "2026-10-19":
        return False
    if key not in _ZDJK_CACHE:
        try:
            _ZDJK_CACHE[key] = set(eng.load_zdjk_pit(key[0], key[1]).keys())
        except Exception:
            _ZDJK_CACHE[key] = set()
    return str(code6).zfill(6) in _ZDJK_CACHE[key]

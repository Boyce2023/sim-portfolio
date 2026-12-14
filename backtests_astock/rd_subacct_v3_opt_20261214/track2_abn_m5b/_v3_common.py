#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v3_common.py — Shared strict-PIT simulator, Decimal ROUND_HALF_UP limits, 5m & D15 V3 evaluator."""
from __future__ import annotations

import json, math, os, sys
from decimal import Decimal, ROUND_HALF_UP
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
TRACK_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b"
CACHE_DIR = TRACK_DIR / "_cache"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RD1_W2 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W2_BIGCAP = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
W3_SUBOPT = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"

for _p in (TRANS_DIR, RD1_W3, W2_BIGCAP, W3_SUBOPT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402

WINDOWS_V3 = [
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("IS_21_23", "2021-11-01", "2023-12-31"),
    ("VAL_2024", "2024-01-01", "2024-12-31"),
    ("DEV_21_24", "2021-11-01", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
]


def round_px_half_up(pre_close: float, mult: float) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0):
        return 0.0
    d = Decimal(str(pre_close)) * Decimal(str(mult))
    return float(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def is_dt_locked_open(opens: np.ndarray, highs: np.ndarray, pcs: np.ndarray, mkt: str, k: int) -> bool:
    mult = 0.80 if mkt == "20cm" else 0.90
    dp = round_px_half_up(float(pcs[k]), mult)
    return float(opens[k]) <= dp + 0.005 and float(highs[k]) <= dp + 0.005


def defer_open(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    k = min(sk, n - 1)
    while k < n - 1:
        halt = (stk["open"][k] <= 0) or (stk["close"][k] <= 0)
        locked = is_dt_locked_open(stk["open"], stk["high"], stk["pre_close"], stk["mkt"], k)
        if (not halt) and (not locked):
            return k, float(stk["open"][k]), 925, ("DT_Defer_Open" if k > sk else "Open")
        k += 1
    return k, float(stk["close"][k]), 1500, "Defer_Last"


def defer_close(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    k = min(sk, n - 1)
    halt = (stk["open"][k] <= 0) or (stk["close"][k] <= 0)
    if (not bool(stk["is_dt"][k])) and (not halt) and (not is_dt_locked_open(stk["open"], stk["high"], stk["pre_close"], stk["mkt"], k)):
        return k, float(stk["close"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["close"][k]), 1500, "Close_Last"
    kd, px, hh, _ = defer_open(stk, k + 1)
    return kd, px, hh, "DT_Defer_Open"

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l3_common.py — Shared paths, ZT rounding, SFC daily index & MTM rescaling helpers."""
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
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line3_s45_5m_entry_replace"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
W2A5M_DIR = SIM / "backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
MAIN_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
HS300_JSON = SIM / "scripts/s44_index_klines_cache.json"

LIST1_FLAGS = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}
SPLITS_A = [("21_23_IS", "2021-01-01", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]
SPLITS_B = [("21_24", "2021-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]
FEE_80 = 0.0080
FEE_120 = 0.0120
SCALE_80_TO_120 = (1.0 - FEE_120) / (1.0 - FEE_80)


def is_20cm_code(c6: str) -> bool:
    return str(c6).zfill(6).startswith(("300", "301", "688", "689"))


def calc_zt_px(pre_close: float, is_20cm: bool) -> float:
    mult = 1.20 if is_20cm else 1.10
    return int(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0


def load_sfc_maps() -> dict[str, Any]:
    cols = [
        "date", "code6", "open", "high", "low", "close",
        "pre_close", "adj_close", "is_zt", "is_dt", "is_yizi", "is_st",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    cal_all = sorted(sfc["date"].unique().tolist())

    open_map: dict[tuple[str, str], float] = {}
    close_map: dict[tuple[str, str], float] = {}
    daily_map: dict[tuple[str, str], tuple[float, float, float, float, float, float, bool]] = {}
    stk: dict[str, dict[str, Any]] = {}

    c6_a = sfc["code6"].to_numpy()
    dt_a = sfc["date"].to_numpy()
    op_a, hi_a, lo_a, cl_a = sfc["open"].to_numpy(float), sfc["high"].to_numpy(float), sfc["low"].to_numpy(float), sfc["close"].to_numpy(float)
    pc_a, am_a = sfc["pre_close"].to_numpy(float), sfc["adj_mult"].to_numpy(float)
    zt_a = sfc["is_zt"].fillna(False).to_numpy(bool)
    dtf_a = sfc["is_dt"].fillna(False).to_numpy(bool)
    yz_a = sfc["is_yizi"].fillna(False).to_numpy(bool)

    n = len(c6_a)
    for i in range(n):
        k = (str(c6_a[i]), str(dt_a[i]))
        open_map[k] = float(op_a[i])
        close_map[k] = float(cl_a[i])
        daily_map[k] = (float(op_a[i]), float(hi_a[i]), float(lo_a[i]), float(cl_a[i]), float(pc_a[i]), float(am_a[i]), bool(zt_a[i]))

    chg = np.flatnonzero(c6_a[1:] != c6_a[:-1]) + 1
    for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [n]))):
        c6 = str(c6_a[s])
        dts = dt_a[s:e]
        stk[c6] = {
            "dates": dts, "d2i": {str(d): int(i) for i, d in enumerate(dts)},
            "open": op_a[s:e], "high": hi_a[s:e], "low": lo_a[s:e], "close": cl_a[s:e],
            "pre_close": pc_a[s:e], "adj_mult": am_a[s:e],
            "is_zt": zt_a[s:e], "is_dt": dtf_a[s:e], "is_yizi": yz_a[s:e],
        }

    hs_raw = json.loads(HS300_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs_s = pd.Series({str(k)[:10]: float(v) for k, v in hs_raw.items()}).sort_index().pct_change().fillna(0.0)
    return {
        "open_map": open_map, "close_map": close_map, "daily_map": daily_map,
        "stk": stk, "cal_all": cal_all, "hs300_map": {str(k): float(v) for k, v in hs_s.items()},
    }

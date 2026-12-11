#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_common.py — Shared constants, PIT SW2 mapper & Table 2 loader."""
from __future__ import annotations

import json
import os
import sys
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
OUT_DIR = SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
T2_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
FUND_PQ = SIM / "data/a_fund_holdings_pit_2015_2026.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"


def load_csi300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: px[dts[i]] / px[dts[i - 1]] - 1.0 for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, prev, ret


def load_sw2_pit_intervals() -> dict[str, list[tuple[str, str, str]]]:
    sys.path.insert(0, str(SIM / "backtests_astock/astock_beta_v1/common"))
    from build_common_base import SW2014_P4  # noqa: E402
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "industry_code", "sw2", "start_date", "end_date"])
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    mp: dict[str, list[tuple[str, str, str]]] = {}
    for c6, sd, ed, ic, s2 in zip(sw["c6"], sw["sd"], sw["ed"], sw["industry_code"].astype(str), sw["sw2"]):
        v2 = str(s2).strip() if pd.notna(s2) and str(s2).strip() else ""
        if not v2:
            p4 = SW2014_P4.get(ic.strip()[:4])
            if p4:
                v2 = p4[1]
        if v2:
            mp.setdefault(c6, []).append((sd, ed, v2))
    return mp


def lookup_sw2_pit(c6: str, dt_s: str, intervals: dict[str, list[tuple[str, str, str]]]) -> str:
    rows = intervals.get(c6, ())
    for sd, ed, v2 in rows:
        if sd <= dt_s <= ed:
            return v2
    return ""


def load_t2_sw2_ranks() -> dict[tuple[str, str], tuple[int, int, float, float, float]]:
    cols = ["trade_date", "theme_layer", "theme_id", "score_t4_no_beacon", "score_track4_reflex", "score_track2_money"]
    assert all(not c.startswith("fwd_") for c in cols), "NO fwd_* allowed!"
    mr = pq.read_table(T2_PQ, columns=cols, filters=[("theme_layer", "==", "SW2")]).to_pandas()
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr["rk_nb"] = mr.groupby("trade_date")["score_t4_no_beacon"].rank(ascending=False, method="min").astype(int)
    mr["rk_s4"] = mr.groupby("trade_date")["score_track4_reflex"].rank(ascending=False, method="min").astype(int)
    out: dict[tuple[str, str], tuple[int, int, float, float, float]] = {}
    for r in mr.itertuples(index=False):
        out[(r.trade_date, str(r.theme_id))] = (
            int(r.rk_nb), int(r.rk_s4), float(r.score_t4_no_beacon),
            float(r.score_track4_reflex), float(r.score_track2_money),
        )
    return out

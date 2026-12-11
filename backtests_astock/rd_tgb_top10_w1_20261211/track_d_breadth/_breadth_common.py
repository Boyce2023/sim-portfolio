#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_breadth_common.py — Shared helpers & D15 / dropped-trade anatomy for W1_D_BREADTH_GATE."""
from __future__ import annotations

import json
import math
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_d_breadth"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
RD049_PQ = SIM / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

EPOCHS_ALL = [
    ("21_23_IS", "2021-01-04", "2023-12-31"),
    ("24_25_VAL", "2024-01-01", "2025-12-31"),
    ("26_OOS", "2026-01-01", "2026-12-10"),
    ("21_24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("ALL", "2021-01-04", "2026-12-10"),
]


def load_hs300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, prev, ret


def calc_trade_anatomy(rets: np.ndarray, label: str = "") -> dict[str, Any]:
    r = np.asarray(rets, dtype=float)
    r = r[np.isfinite(r)]
    n = int(len(r))
    if n == 0:
        return {"label": label, "n": 0, "wr%": np.nan, "mean%": np.nan, "med%": np.nan, "bl7%": np.nan, "plr": np.nan, "nav_x": 1.0}
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
    return {
        "label": label, "n": n,
        "wr%": round(float((r > 0).mean() * 100.0), 1),
        "mean%": round(float(r.mean() * 100.0), 2),
        "med%": round(float(np.median(r) * 100.0), 2),
        "bl7%": round(float((r < -0.07).mean() * 100.0), 1),
        "plr": round(plr, 2),
        "nav_x": round(float(np.prod(1.0 + r)), 2),
    }


def fee80_to_120(r80: np.ndarray) -> np.ndarray:
    """Convert 80bps net return to 120bps net return: (1+r80)/(1-0.008)*(1-0.012)-1."""
    return (1.0 + np.asarray(r80, dtype=float)) / 0.992 * 0.988 - 1.0


def jaccard_and_corr(a_bool: np.ndarray, b_bool: np.ndarray, a_num: np.ndarray | None = None, b_num: np.ndarray | None = None) -> dict[str, float]:
    ab = np.asarray(a_bool, dtype=bool)
    bb = np.asarray(b_bool, dtype=bool)
    inter = int((ab & bb).sum())
    union = int((ab | bb).sum())
    jacc = inter / union if union > 0 else 0.0
    p_b_given_a = inter / int(ab.sum()) if ab.sum() > 0 else 0.0
    p_a_given_b = inter / int(bb.sum()) if bb.sum() > 0 else 0.0
    corr = np.nan
    if a_num is not None and b_num is not None:
        m = np.isfinite(a_num) & np.isfinite(b_num)
        if m.sum() >= 20 and np.std(a_num[m]) > 1e-12 and np.std(b_num[m]) > 1e-12:
            corr = float(np.corrcoef(a_num[m], b_num[m])[0, 1])
    return {
        "a_cnt": int(ab.sum()), "b_cnt": int(bb.sum()), "both": inter,
        "jaccard": round(jacc, 4), "P(B|A)": round(p_b_given_a, 4), "P(A|B)": round(p_a_given_b, 4),
        "pearson_r": round(corr, 4) if np.isfinite(corr) else np.nan,
    }

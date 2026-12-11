#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_atomic_common.py — Shared constants, D12/PIT assertions & D15/S4.5 metrics helpers."""
from __future__ import annotations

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
OUT_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb") not in sys.path:
    sys.path.insert(0, str(SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"))

JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
T1_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track1_10cm_ladder"
T3_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track3_20cm_3legs"

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
T2_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
RULES_JSON = SIM / "data/s45_wide_band_rules.json"

SPLITS_A = [("21_23_IS", "2021-01-04", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-03")]
SPLITS_B = [("21_24", "2021-01-04", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-03")]

ATOMIC_FACTORS = [
    "t1_fund_cnt_strict_pit", "t1_top50_pm_curr_yr_cnt", "t1_margin_elig", "t1_rz_amt_share",
    "t1_amt_yi", "t1_amt_ratio20", "t1_amt_rk_pct", "t1_turn_pct", "t1_turn_20d_mean",
    "t1_ret_5d", "t1_ret_20d", "t1_dd_from_20d_high", "t1_dist_ma5", "t1_dist_ma20", "t1_dist_ma60",
    "t1_zt_cnt_20d", "t1_zt_cnt_60d", "t1_lhb_inst_net_yi", "t1_lhb_5d_inst_yi",
    "t1_lhb_youzi_net_yi", "t1_lhb_lasa_buy_pct", "t1_real_free_mcap_yi", "t1_lock_top10_pct",
    "t1_listed_days", "t1_adv_pct", "t1_adv_3d_ma", "t1_mkt_amt_ratio_20d",
    "t1_t2_s4", "t1_t2_rk_s4", "t1_t2_s2", "t1_tox_90d", "t1_reg_risk_10d",
]

FORBIDDEN_COLS = ("pe", "pb", "ps", "roe", "fund_cnt_qoq", "fwd_")


def fee80_to_120(r80: np.ndarray) -> np.ndarray:
    """Convert 80bps net return to 120bps net return."""
    return (1.0 + np.asarray(r80, dtype=float)) / 0.992 * 0.988 - 1.0


def calc_trade_stats(rets80: np.ndarray, label: str = "") -> dict[str, Any]:
    """Compute D15 single-pool trade metrics at 80bps and 120bps."""
    r = np.asarray(rets80, dtype=float)
    r = r[np.isfinite(r)]
    n = int(len(r))
    if n == 0:
        return {"label": label, "n": 0, "wr%": np.nan, "mean%": np.nan, "med%": np.nan,
                "bl7%": np.nan, "plr": np.nan, "nav80x": 1.0, "nav120x": 1.0, "mean120%": np.nan}
    r120 = fee80_to_120(r)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
    return {
        "label": label, "n": n,
        "wr%": round(float((r > 0).mean() * 100.0), 1),
        "mean%": round(float(r.mean() * 100.0), 2),
        "med%": round(float(np.median(r) * 100.0), 2),
        "bl7%": round(float((r < -0.07).mean() * 100.0), 1),
        "plr": round(plr, 2),
        "nav80x": round(float(np.prod(1.0 + r)), 2),
        "nav120x": round(float(np.prod(1.0 + r120)), 2),
        "mean120%": round(float(r120.mean() * 100.0), 2),
    }


def calc_120bps_daily_nav(r_res: dict[str, Any], lo: str, hi: str) -> tuple[float, float]:
    """Compute exact 120bps portfolio NAV and MDD% from day-by-day forward mirror result."""
    cal = r_res["cal"]
    d2i = {d: i for i, d in enumerate(cal)}
    dm120 = 1.0 + np.array(r_res["dr"], dtype=np.float64)
    scale = 0.988 / 0.992
    tdf = r_res["tdf"]
    if not tdf.empty:
        for ed in tdf["exit_date"].astype(str).str[:10]:
            idx = d2i.get(ed)
            if idx is not None:
                dm120[idx] *= scale
    sl = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not sl:
        return 1.0, 0.0
    nav = np.cumprod(dm120[sl])
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    mdd = float(np.min(nav / peak - 1.0) * 100.0)
    return round(float(nav[-1]), 2), round(mdd, 2)

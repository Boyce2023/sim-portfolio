#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3b_lib.py — Shared Wave 3B strict-PIT loaders, D15 evaluators & S4.3+W1 bundles."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave3b_tier0_and_new_kol_ideas"
CACHE_DIR = OUT_DIR / "_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W1C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
W2C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
ABN_DIR = SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"

for _p in (SIM / "scripts", W1C_DIR, W2C_DIR, HD_DIR, ABN_DIR, ICE_DIR, C_DIR, YF_DIR, S42_DIR, OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _hd_common as hdc  # noqa: E402
import _ice_lib as il  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


WINDOWS_5Y_Q34 = [
    ("21_24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-02", "2025-12-31"),
    ("26_01_06", "2026-01-01", "2026-06-30"),
    ("26_07_12", "2026-07-01", "2026-12-08"),
    ("26_01_09", "2026-01-01", "2026-09-30"),
    ("26_1015p", "2026-10-15", "2026-12-08"),
    ("ALL_5Y", "2021-01-04", "2026-12-08"),
]


def calc_pool_stats(df: pd.DataFrame, ret_col: str, hs_col: str = "hs300_ret", fee: float = 0.0080) -> dict[str, Any]:
    """Pool-level D15 stats (all trades & daily Top1) with CSI300 excess and exTop3."""
    s = df[df[ret_col].notna()].copy()
    if s.empty:
        return {"n": 0, "days": 0, "wr%": 0.0, "avg%": 0.0, "med%": 0.0, "bl7%": 0.0, "ex300%": 0.0, "ex3%": 0.0, "nav_x": 1.0, "ex3_x": 1.0}
    r = s[ret_col].to_numpy(float) - fee
    hs = s[hs_col].to_numpy(float) if hs_col in s.columns else np.zeros_like(r)
    hs = np.where(np.isfinite(hs), hs, 0.0)
    ex3_pct = float(np.sort(r)[:-3].mean() * 100.0) if len(r) > 3 else np.nan
    ex3_x = float(np.prod(1.0 + np.sort(r)[:-3])) if len(r) > 3 else 1.0
    return {
        "n": int(len(r)),
        "days": int(s["buy_date"].nunique()) if "buy_date" in s.columns else 0,
        "wr%": round(float((r > 0).mean() * 100.0), 1),
        "avg%": round(float(r.mean() * 100.0), 2),
        "med%": round(float(np.median(r) * 100.0), 2),
        "bl7%": round(float((r <= -0.07).mean() * 100.0), 1),
        "ex300%": round(float((r - hs).mean() * 100.0), 2),
        "ex3%": round(ex3_pct, 2) if np.isfinite(ex3_pct) else np.nan,
        "nav_x": round(float(np.prod(1.0 + r)), 2),
        "ex3_x": round(ex3_x, 2),
    }


def eval_s43_curve_ext(r30: dict, r80: dict, scope: str, tag: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extended D15 S4.3 evaluator covering 2025, 26H1, 26H2, 26a, 26b, 26, and 2Y."""
    wins = [
        ("25", "2025-01-02", "2025-12-31"),
        ("26h1", "2026-01-01", "2026-06-30"),
        ("26h2", "2026-07-01", "2026-12-03"),
        ("26a", "2026-01-01", "2026-09-30"),
        ("26b", "2026-10-15", "2026-12-03"),
        ("26", "2026-01-01", "2026-12-03"),
        ("2Y", "2025-01-02", "2026-12-03"),
    ]
    row: dict[str, Any] = {"scope": scope, "scheme": tag, **(extra or {})}
    for wn, lo, hi in wins:
        m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        row[f"{wn}_n"] = m80["n"]
        row[f"{wn}_80x"] = m80["nav_x"]
        row[f"{wn}_ex300x"] = m80["ex300_x"]
        row[f"{wn}_ex3x"] = m80["ex3_x"]
        row[f"{wn}_mdd"] = m80["mdd%"]
        row[f"{wn}_cal"] = m80["calmar"]
        row[f"{wn}_wr"] = m80["wr%"]
    row["26_30x"] = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2026-01-01", "2026-12-03")["nav_x"]
    row["2Y_30x"] = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2025-01-02", "2026-12-03")["nav_x"]
    return row

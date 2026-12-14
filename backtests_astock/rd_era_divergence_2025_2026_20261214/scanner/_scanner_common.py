#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_scanner_common.py — Shared constants, 5-epoch definitions, and D15 evaluation helpers."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/scanner"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
MR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
MARGIN_PQ = SIM / "data/a_margin_pit_2015_2026.parquet"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
SW2_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
CACHE_PANEL = OUT_DIR / "_cache_transition_panel.parquet"

FEE_80 = 0.0080

EPOCHS: list[tuple[str, str, str]] = [
    ("P1_21_24Q3", "2021-01-04", "2024-09-23"),
    ("P1b_24Q4", "2024-09-24", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026OOS", "2026-01-01", "2026-12-10"),
    ("P4_26H2", "2026-07-01", "2026-12-10"),
]


def load_csi300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, d2prev, ret


def eval_bucket_epoch(
    sub: pd.DataFrame,
    base_dew: float,
    base_daily: pd.Series,
) -> dict[str, Any]:
    """Evaluate bucket DEW, spread vs base, unpaired/paired t-stats, crash-strip, and top5-strip."""
    if sub.empty:
        return {"n": 0, "days": 0, "dew_avg": np.nan, "sp_pp": np.nan, "t_val": np.nan,
                "paired_sp": np.nan, "t_paired": np.nan, "wr": np.nan, "bl7": np.nan,
                "indep_sp": np.nan, "ex5_sp": np.nan}
    r_raw = sub["net_ret_080"].to_numpy(float) * 100.0
    g_day = sub.groupby("buy_date")["net_ret_080"].mean() * 100.0
    n_days = int(len(g_day))
    dew = float(g_day.mean())
    sp = dew - base_dew if np.isfinite(base_dew) else np.nan
    diff_unp = g_day.to_numpy(float) - base_dew
    sd_unp = float(np.std(diff_unp, ddof=1)) if n_days >= 2 else np.nan
    t_unp = float(np.mean(diff_unp) / (sd_unp / np.sqrt(n_days))) if (n_days >= 5 and sd_unp and sd_unp > 1e-9) else np.nan

    aligned_base = base_daily.reindex(g_day.index).to_numpy(float)
    diff_pair = g_day.to_numpy(float) - aligned_base
    diff_pair = diff_pair[np.isfinite(diff_pair)]
    paired_sp = float(np.mean(diff_pair)) if len(diff_pair) else np.nan
    sd_pair = float(np.std(diff_pair, ddof=1)) if len(diff_pair) >= 2 else np.nan
    t_pair = float(paired_sp / (sd_pair / np.sqrt(len(diff_pair)))) if (len(diff_pair) >= 5 and sd_pair and sd_pair > 1e-9) else np.nan

    sub_i = sub[sub["d0_c3_ret"] > -0.015]
    ind_dew = float(sub_i.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0) if not sub_i.empty else np.nan
    ind_sp = (ind_dew - base_dew) if (np.isfinite(ind_dew) and np.isfinite(base_dew)) else np.nan

    top5 = set(sub["buy_date"].value_counts().head(5).index)
    sub_x5 = sub[~sub["buy_date"].isin(top5)]
    x5_dew = float(sub_x5.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0) if not sub_x5.empty else np.nan
    x5_sp = (x5_dew - base_dew) if (np.isfinite(x5_dew) and np.isfinite(base_dew)) else np.nan

    return {
        "n": int(len(sub)), "days": n_days,
        "dew_avg": round(dew, 3), "sp_pp": round(sp, 3) if np.isfinite(sp) else np.nan,
        "t_val": round(t_unp, 2) if np.isfinite(t_unp) else np.nan,
        "paired_sp": round(paired_sp, 3) if np.isfinite(paired_sp) else np.nan,
        "t_paired": round(t_pair, 2) if np.isfinite(t_pair) else np.nan,
        "wr": round(float((r_raw > 0).mean() * 100.0), 1),
        "bl7": round(float((r_raw <= -7.0).mean() * 100.0), 1),
        "indep_sp": round(ind_sp, 3) if np.isfinite(ind_sp) else np.nan,
        "ex5_sp": round(x5_sp, 3) if np.isfinite(x5_sp) else np.nan,
    }

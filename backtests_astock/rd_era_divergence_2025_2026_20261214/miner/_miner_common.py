#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_miner_common.py — Shared 5-period & turnover-regime helpers (strict PIT, zero yfinance, zero financial metrics)."""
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
OUT_DIR = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/miner"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PERIODS_5 = [
    ("P1a_21_24Q3", "2021-01-04", "2024-09-23"),
    ("P1b_24Q4", "2024-09-24", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026OOS", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
]

FIN_FORBIDDEN_KEYS = (
    "pe_ttm", "pb_mrq", "ps_ttm", "roe", "roa", "gross_margin", "net_profit",
    "revenue_yoy", "profit_yoy", "cashflow", "ocf", "ebitda", "dividend_yield",
    "市盈率", "市净率", "毛利率", "净利润", "现金流",
)


def is_fin_forbidden(name: str) -> bool:
    s = str(name).lower()
    return any(k in s for k in FIN_FORBIDDEN_KEYS)


def load_mkt_amt_t1_map() -> dict[str, float]:
    """Return buy_date -> T-1 total A-share turnover (yi RMB), strictly PIT (< buy_date)."""
    mb = pd.read_parquet(SIM / "data/feature_store/mkt_breadth_daily_pit.parquet")
    mb = mb.sort_values("date").reset_index(drop=True)
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    mb["amt_t1"] = mb["mkt_amt_yi"].shift(1)
    return {str(r.date): float(r.amt_t1) for r in mb[["date", "amt_t1"]].itertuples(index=False) if pd.notna(r.amt_t1)}


def eval_dew_spread_5seg(
    df: pd.DataFrame, good_mask: np.ndarray, bad_mask: np.ndarray,
    amt_t1_map: dict[str, float], dt_col: str = "buy_date", ret_col: str = "net_ret_080",
) -> dict[str, Any]:
    """Compute 5-period + mkt_amt_t1>=1.3T vs <1.3T DEW spread (good - bad) in pp."""
    dts = df[dt_col].astype(str).str[:10]
    rets = df[ret_col].to_numpy(float)
    valid = np.isfinite(rets)
    amts = dts.map(amt_t1_map).to_numpy(float)
    segs: list[tuple[str, np.ndarray]] = [
        (nm, (dts >= lo) & (dts <= hi)) for nm, lo, hi in PERIODS_5
    ]
    segs.extend([
        ("AMT_LT_13T", np.isfinite(amts) & (amts < 13000.0)),
        ("AMT_GE_13T", np.isfinite(amts) & (amts >= 13000.0)),
        ("Y25_LT_13T", (dts >= "2025-01-01") & (dts <= "2025-12-31") & np.isfinite(amts) & (amts < 13000.0)),
        ("Y25_GE_13T", (dts >= "2025-01-01") & (dts <= "2025-12-31") & np.isfinite(amts) & (amts >= 13000.0)),
    ])
    out: dict[str, Any] = {}
    for snm, sm in segs:
        mg = valid & sm & good_mask
        mb = valid & sm & bad_mask
        ng, nb = int(mg.sum()), int(mb.sum())
        if ng < 2 or nb < 2:
            out[snm] = {"ng": ng, "nb": nb, "sp": None}
            continue
        dg = float(df.loc[mg].groupby(dts[mg])[ret_col].mean().mean() * 100.0)
        db = float(df.loc[mb].groupby(dts[mb])[ret_col].mean().mean() * 100.0)
        out[snm] = {"ng": ng, "nb": nb, "dg": round(dg, 2), "db": round(db, 2), "sp": round(dg - db, 2)}
    return out

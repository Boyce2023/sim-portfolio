#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_us_tech_lib.py — Strictly PIT (us_dt < T_entry) US tech cycle features from local us_price_db (zero yfinance)."""
from __future__ import annotations

import bisect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

US_DB = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/us_price_db")


def _load_one_us(rel_path: str, prefix: str) -> pd.DataFrame:
    df = pd.read_parquet(US_DB / rel_path).sort_index()
    col = "adj_close" if "adj_close" in df.columns else "close"
    dt = pd.to_datetime(df.index).strftime("%Y-%m-%d")
    px = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    out = pd.DataFrame({"us_dt": dt, f"{prefix}_px": px})
    out = out.dropna().drop_duplicates("us_dt").sort_values("us_dt").reset_index(drop=True)
    s = out[f"{prefix}_px"]
    out[f"{prefix}_ret1"] = s.pct_change().fillna(0.0)
    out[f"{prefix}_ret5"] = s.pct_change(5).fillna(0.0)
    ma20 = s.rolling(20, min_periods=10).mean()
    hi20 = s.rolling(20, min_periods=5).max()
    hi60 = s.rolling(60, min_periods=10).max()
    out[f"{prefix}_vs_ma20"] = (s / ma20 - 1.0).fillna(0.0)
    out[f"{prefix}_dd20"] = (s / hi20 - 1.0).fillna(0.0)
    out[f"{prefix}_dd60"] = (s / hi60 - 1.0).fillna(0.0)
    return out


def build_us_tech_for_ashare(cal_dates: list[str]) -> pd.DataFrame:
    """Align latest US close strictly BEFORE A-share T_entry 09:25 CST (us_dt < T_entry)."""
    smh = _load_one_us("sectors/SMH.parquet", "smh")
    nvda = _load_one_us("prices/NVDA.parquet", "nvda")
    qqq = _load_one_us("benchmarks/QQQ.parquet", "qqq")
    spy = _load_one_us("benchmarks/SPY.parquet", "spy")
    us = smh.merge(nvda, on="us_dt", how="left").merge(qqq, on="us_dt", how="left").merge(spy, on="us_dt", how="left")
    us = us.ffill().sort_values("us_dt").reset_index(drop=True)
    us_dts = us["us_dt"].tolist()
    feat_cols = [c for c in us.columns if c != "us_dt" and not c.endswith("_px")]

    rows = []
    for adt in cal_dates:
        # Strictly us_dt < adt => US close at 16:00 ET on us_dt is 04:00/05:00 CST on us_dt+1 <= adt < adt 09:25 CST
        idx = bisect.bisect_left(us_dts, adt) - 1
        if idx < 0:
            rec = {"dt": adt, "us_dt": ""}
            for c in feat_cols:
                rec[c] = 0.0
        else:
            r = us.iloc[idx]
            rec = {"dt": adt, "us_dt": str(r["us_dt"])}
            for c in feat_cols:
                rec[c] = float(r[c])
        rows.append(rec)

    df_out = pd.DataFrame(rows)
    # Continuous bear severity: SMH/QQQ below MA20 and drawdown from 20d high
    smh_bear = np.maximum(0.0, -df_out["smh_vs_ma20"]) * 100.0 + np.maximum(0.0, -df_out["smh_dd20"] - 0.04) * 100.0
    qqq_bear = np.maximum(0.0, -df_out["qqq_vs_ma20"]) * 100.0 + np.maximum(0.0, -df_out["qqq_dd20"] - 0.02) * 100.0
    df_out["us_bear_score"] = np.where((df_out["smh_vs_ma20"] < 0) & (df_out["smh_dd20"] < -0.04), 0.65 * smh_bear + 0.35 * qqq_bear, 0.0)
    # Rebound strength after pullback
    df_out["us_rebound_score"] = np.maximum(0.0, df_out["smh_ret1"] * 100.0) * 0.6 + np.maximum(0.0, df_out["qqq_ret1"] * 100.0) * 0.4
    df_out["us_post_dip_bounce"] = np.where((df_out["smh_ret1"] >= 0.015) & (df_out["smh_dd20"] <= -0.02), df_out["us_rebound_score"], 0.0)
    return df_out

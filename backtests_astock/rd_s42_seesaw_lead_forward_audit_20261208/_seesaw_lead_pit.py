#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_seesaw_lead_pit.py — Strict T-1 PIT loader for Factor Group A (seesaw) and Factor Group B (counter-trend leaders)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
PANEL_PQ = SIM / "backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208/daily_seesaw_panel.parquet"
FLOW_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
THEME_PQ = SIM / "data/local_stock_theme_master.parquet"


def build_or_load_pit_factors(force: bool = False) -> dict[str, Any]:
    """Compute strictly causal T-1 close Factor Group A & B tables (cached under _cache/pit_factors.pkl)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / "pit_factors.pkl"
    if cp.exists() and not force:
        with open(cp, "rb") as f:
            return pickle.load(f)

    # Factor Group A: strict causal rolling(120, min_periods=30) on daily_seesaw_panel
    pan = pd.read_parquet(PANEL_PQ).sort_index()
    pan.index = pan.index.astype(str).str[:10]
    pan["q70_t50_sh"] = pan["top50_amt_sh"].rolling(120, min_periods=30).quantile(0.70)
    pan["q75_ml_p95"] = pan["mainline_surge_p95"].rolling(120, min_periods=30).quantile(0.75)
    pan["big_vol_dom"] = (pan["top50_amt_sh"] >= pan["q70_t50_sh"]).astype(np.int8)
    pan["ml_hot"] = (pan["mainline_surge_p95"] >= pan["q75_ml_p95"]).astype(np.int8)
    pan["quad1"] = ((pan["c3_ret"] > 0.0) & (pan["big_vol_dom"] == 1)).astype(np.int8)

    # Factor Group B: strict T-1 close from stock_flow_chip_pit + local_stock_theme_master
    tm = pd.read_parquet(THEME_PQ, columns=["code6", "sw2"])
    tm["code6"] = tm["code6"].astype(str).str.zfill(6)
    sw2_map = dict(zip(tm["code6"], tm["sw2"].astype(str)))

    sf = pd.read_parquet(
        FLOW_PQ,
        columns=["date", "code6", "is_st", "open", "close", "ret", "amt_yi", "float_mv_yi", "streak"],
    )
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf["sw2"] = sf["code6"].map(sw2_map)
    sf = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    dates = sorted(sf["date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(dates)}
    sf["di"] = sf["date"].map(d2i)
    g = sf.groupby("code6", sort=False)
    sf["di_diff3"] = sf["di"] - g["di"].shift(3)
    sf["amt_4d"] = g["amt_yi"].rolling(4).mean().reset_index(level=0, drop=True)
    sf["log1p"] = np.log1p(sf["ret"].clip(lower=-0.99))
    sf["ret_4d"] = np.expm1(g["log1p"].rolling(4).sum().reset_index(level=0, drop=True))
    sf["min_ret_4d"] = g["ret"].rolling(4).min().reset_index(level=0, drop=True)
    sf["max_streak_4d"] = g["streak"].rolling(4).max().reset_index(level=0, drop=True)
    sf["yang_co_4d"] = (sf["close"] > sf["open"]).astype(np.int8).groupby(sf["code6"]).rolling(4).sum().reset_index(level=0, drop=True)
    sf["yang_ret_4d"] = (sf["ret"] > 0.0).astype(np.int8).groupby(sf["code6"]).rolling(4).sum().reset_index(level=0, drop=True)

    valid4 = sf["di_diff3"] == 3
    med4 = sf.loc[valid4].groupby("date")["ret_4d"].median().rename("mkt_med_ret4")
    sf = sf.join(med4, on="date")
    sf["ex4"] = sf["ret_4d"] - sf["mkt_med_ret4"]

    lead_base = (
        valid4
        & (~sf["is_st"])
        & (sf["float_mv_yi"] >= 60.0)
        & (sf["amt_4d"] >= 4.0)
        & (sf["ret_4d"] >= 0.06)
        & (sf["ex4"] >= 0.06)
        & (sf["min_ret_4d"] > -0.055)
        & (sf["max_streak_4d"] <= 2)
    )
    sf["is_lead_co"] = lead_base & (sf["yang_co_4d"] >= 3)
    sf["is_lead_ret"] = lead_base & (sf["yang_ret_4d"] >= 3)

    sw = (
        sf.loc[valid4]
        .dropna(subset=["sw2"])
        .groupby(["date", "sw2"], as_index=False)
        .agg(
            sec_med_ret4=("ret_4d", "median"),
            mkt_med=("mkt_med_ret4", "first"),
            sec_leaders=("is_lead_co", "sum"),
            sec_leaders_ret=("is_lead_ret", "sum"),
        )
    )
    sw["sec_ex4"] = sw["sec_med_ret4"] - sw["mkt_med"]

    res = {
        "prev_map": {dates[i]: dates[i - 1] for i in range(1, len(dates))},
        "sw2_map": sw2_map,
        "pan_cols": pan[["top50_amt_sh", "q70_t50_sh", "mainline_surge_p95", "q75_ml_p95", "c3_ret", "big_vol_dom", "ml_hot", "quad1"]].copy(),
        "sw_lu": {
            (r.date, r.sw2): (int(r.sec_leaders), int(r.sec_leaders_ret), float(r.sec_ex4))
            for r in sw.itertuples(index=False)
        },
    }
    with open(cp, "wb") as f:
        pickle.dump(res, f)
    return res


def attach_factors(df: pd.DataFrame, pit_fac: dict[str, Any], dt_col: str = "dt", c6_col: str = "c6") -> pd.DataFrame:
    """Attach strictly T-1 (sig_dt < dt) Factor Group A and Factor Group B columns."""
    prev_map = pit_fac["prev_map"]
    sw2_map = pit_fac["sw2_map"]
    pan_df = pit_fac["pan_cols"]
    sw_lu = pit_fac["sw_lu"]

    dts = df[dt_col].astype(str).str[:10].tolist()
    c6s = df[c6_col].astype(str).str.zfill(6).tolist()
    sig_dts = [prev_map[d] for d in dts]
    assert all(s < d for s, d in zip(sig_dts, dts)), "PIT violation: sig_dt >= dt"

    sw2s = [sw2_map[c] for c in c6s]
    pan_idx = pan_df.reindex(sig_dts)
    assert pan_idx["big_vol_dom"].notna().all() and pan_idx["ml_hot"].notna().all(), "Missing Factor A"
    assert pan_idx["c3_ret"].notna().all(), "Missing c3_ret on sig_dt"

    sec_lead = np.zeros(len(dts), dtype=np.int32)
    sec_lead_r = np.zeros(len(dts), dtype=np.int32)
    sec_ex4 = np.zeros(len(dts), dtype=np.float64)
    for i, (s, w) in enumerate(zip(sig_dts, sw2s)):
        rec = sw_lu.get((s, w))
        assert rec is not None, f"Missing SW2 Factor B for {(s, w)}"
        sec_lead[i], sec_lead_r[i], sec_ex4[i] = rec

    return pd.DataFrame({
        "prev_big_vol_dom": pan_idx["big_vol_dom"].to_numpy(np.int8),
        "prev_ml_hot": pan_idx["ml_hot"].to_numpy(np.int8),
        "prev_quad1": pan_idx["quad1"].to_numpy(np.int8),
        "t1_top50_amt_sh": pan_idx["top50_amt_sh"].to_numpy(np.float64),
        "t1_q70_t50_sh": pan_idx["q70_t50_sh"].to_numpy(np.float64),
        "t1_ml_p95": pan_idx["mainline_surge_p95"].to_numpy(np.float64),
        "t1_q75_ml_p95": pan_idx["q75_ml_p95"].to_numpy(np.float64),
        "t1_c3_ret": pan_idx["c3_ret"].to_numpy(np.float64),
        "t1_sec_leaders": sec_lead,
        "t1_sec_leaders_ret": sec_lead_r,
        "t1_sec_ex4": sec_ex4,
    }, index=df.index)

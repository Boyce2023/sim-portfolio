#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_chip_res_lib.py — Dynamic mcap percentile, trailing 20-60d big-vs-mid chip resistance, old-leader wave memory & exit sim."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
PB_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
if str(PB_DIR) not in sys.path:
    sys.path.insert(0, str(PB_DIR))
import _sim_eval_lib as sel  # noqa: E402


def compute_stock_wave_and_mcap_features(df20: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly <= T-1 rolling 250d max 20d wave, mcap pct rank, and per-plate top3 leader history."""
    df = df20.sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("c6", sort=False)

    # Max 20d wave over trailing 250d (strictly <= T-1 via shift(1))
    r20_prev = g["ret_20d"].shift(1)
    df["prev_max_wave_250d"] = r20_prev.groupby(df["c6"], sort=False).rolling(250, min_periods=20).max().reset_index(level=0, drop=True).fillna(0.0)
    df["prev_max_wave_60d"] = r20_prev.groupby(df["c6"], sort=False).rolling(60, min_periods=10).max().reset_index(level=0, drop=True).fillna(0.0)

    # Daily cross-sectional float mcap percentile among 20cm stocks on T-1 (0..1)
    df["mcap_pct_20cm"] = df.groupby("dt")["prev_float_mv_yi"].rank(pct=True, method="average").fillna(0.5)

    # Primary KPL plate (first token)
    df["p1"] = df["cli_plate"].fillna("").astype(str).str.split(",").str[0].str.strip()

    # Was stock top-3 in ret on T-1 inside its KPL plate? Rolling 60d sum (strictly <= T-1)
    has_p = df["p1"] != ""
    df["_rk_p_ret"] = np.nan
    df.loc[has_p, "_rk_p_ret"] = df.loc[has_p].groupby(["dt", "p1"])["prev_ret"].rank(ascending=False, method="min")
    df["_is_top3_p"] = (df["_rk_p_ret"] <= 3).astype(np.float32)
    df["prev_top3_plate_days_60d"] = df.groupby("c6", sort=False)["_is_top3_p"].rolling(60, min_periods=1).sum().reset_index(level=0, drop=True).fillna(0.0)

    # Plate big-core trailing 20d momentum (avg prev_ret_20d of mcap_pct >= 0.70 stocks in same plate on T-1)
    big_sub = df[has_p & (df["mcap_pct_20cm"] >= 0.70)].groupby(["dt", "p1"], as_index=False)["prev_ret_20d"].mean().rename(columns={"prev_ret_20d": "plate_big_core_ret20"})
    df = df.merge(big_sub, on=["dt", "p1"], how="left")
    df["plate_big_core_ret20"] = df["plate_big_core_ret20"].fillna(0.0)

    df.drop(columns=["_rk_p_ret", "_is_top3_p"], inplace=True)
    return df


def compute_settled_big_vs_mid_eff(
    df_cand: pd.DataFrame,
    ret_col: str,
    exit_dt_col: str,
    cal_dates: list[str],
    lookback_days: int = 45,
) -> np.ndarray:
    """
    Strictly PIT (exit_date < T_entry) rolling 45-day T+1/T+3 efficiency of Big-Cap vs Mid-Cap 20cm ZT/movers.
    Computes market-wide & SW2 shrunk spread: E[ret | mcap_pct >= 0.65] - E[ret | 0.25 <= mcap_pct < 0.65].
    """
    cal_ok = sorted(cal_dates)
    d2i = {d: i for i, d in enumerate(cal_ok)}

    # Group settled trades by exit_date
    ev_mkt_big: dict[int, list[float]] = defaultdict(list)
    ev_mkt_mid: dict[int, list[float]] = defaultdict(list)
    ev_sw_big: dict[tuple[str, int], list[float]] = defaultdict(list)
    ev_sw_mid: dict[tuple[str, int], list[float]] = defaultdict(list)

    for ex_d, r_v, mp_v, sw_v in zip(df_cand[exit_dt_col], df_cand[ret_col], df_cand["mcap_pct_20cm"], df_cand["sw2_id"].fillna("")):
        if not isinstance(ex_d, str) or ex_d not in d2i or not np.isfinite(r_v):
            continue
        ei = d2i[ex_d]
        if mp_v >= 0.65:
            ev_mkt_big[ei].append(float(r_v))
            if sw_v:
                ev_sw_big[(sw_v, ei)].append(float(r_v))
        elif mp_v >= 0.25:
            ev_mkt_mid[ei].append(float(r_v))
            if sw_v:
                ev_sw_mid[(sw_v, ei)].append(float(r_v))

    # Precompute market-wide daily settled spread for each entry day t (using exit_idx < t)
    mkt_spread_by_t = np.zeros(len(cal_ok), dtype=np.float64)
    for t in range(len(cal_ok)):
        lo = max(0, t - lookback_days)
        b_vals = [v for ei in range(lo, t) for v in ev_mkt_big.get(ei, ())]
        m_vals = [v for ei in range(lo, t) for v in ev_mkt_mid.get(ei, ())]
        if len(b_vals) >= 3 and len(m_vals) >= 3:
            mkt_spread_by_t[t] = float(np.mean(b_vals) - np.mean(m_vals))

    # Map onto candidate rows with shrinkage from SW2 toward market-wide
    out = np.zeros(len(df_cand), dtype=np.float64)
    for idx, (dt_s, sw_v) in enumerate(zip(df_cand["dt"], df_cand["sw2_id"].fillna(""))):
        t = d2i.get(dt_s, -1)
        if t < 0:
            continue
        base_sp = mkt_spread_by_t[t]
        if not sw_v:
            out[idx] = base_sp
            continue
        lo = max(0, t - lookback_days)
        sb = [v for ei in range(lo, t) for v in ev_sw_big.get((sw_v, ei), ())]
        sm = [v for ei in range(lo, t) for v in ev_sw_mid.get((sw_v, ei), ())]
        n_eff = min(len(sb), len(sm))
        if n_eff >= 2:
            sw_sp = float(np.mean(sb) - np.mean(sm))
            w = n_eff / (n_eff + 5.0)
            out[idx] = w * sw_sp + (1.0 - w) * base_sp
        else:
            out[idx] = base_sp
    return out

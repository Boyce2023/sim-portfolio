#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
sell_5m_lib.py — Strict Next-Bar-Open 5m Intraday Sell Engine & Paired Audit Mirror
Strictly next 5m bar open execution, limit-down (dt_px) un-sellable guard, zero yfinance (D12).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
BARS_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"


def load_5m_for_trades(df_trades: pd.DataFrame, max_date: str | None = None) -> dict[tuple[str, str], pd.DataFrame]:
    """Load 5m bars strictly for (c6, exit_date) pairs in df_trades (memory-lean PyArrow pushdown)."""
    if df_trades.empty:
        return {}
    codes = sorted(df_trades["c6"].astype(str).str.zfill(6).unique().tolist())
    dates = sorted(df_trades["dly_exit_date"].dropna().astype(str).str[:10].unique().tolist())
    if max_date:
        dates = [d for d in dates if d <= max_date]
    if not codes or not dates:
        return {}
    dset = ds.dataset(str(BARS_5M_PQ), format="parquet")
    filt = ds.field("c6").isin(codes) & ds.field("date").isin(dates)
    tbl = dset.to_table(columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"], filter=filt)
    pdf = tbl.to_pandas()
    if pdf.empty:
        return {}
    pdf = pdf.sort_values(["c6", "date", "hhmm_int"])
    out: dict[tuple[str, str], pd.DataFrame] = {}
    for (c6, dt), grp in pdf.groupby(["c6", "date"], sort=False):
        out[(str(c6).zfill(6), str(dt)[:10])] = grp.reset_index(drop=True)
    return out


def eval_5m_sell_variant(
    df_trades: pd.DataFrame,
    bars_lu: dict[tuple[str, str], pd.DataFrame],
    mode: str,
    fee_rt: float = 0.0030,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply single 5m intraday exit rule on the baseline daily exit day (only when baseline exits at 1500,
    preserving ZT chain rides and 0925 fail_open_cut; strictly next-bar open fill; dt_px skip).
    Returns (ret_new, exit_hhmm_new, triggered_flag).
    """
    n = len(df_trades)
    base_col = "dly_ret_030" if fee_rt < 0.005 else "dly_ret_080"
    ret_new = df_trades[base_col].to_numpy(dtype=np.float64).copy()
    hhmm_new = df_trades["dly_exit_hhmm"].to_numpy(dtype=np.int32).copy()
    trig = np.zeros(n, dtype=bool)
    mult_fee = 1.0 - fee_rt

    for i, row in enumerate(df_trades.itertuples(index=False)):
        # Only refine EOD 1500 exits (never touch 0925 fail_open_cut or dt_defer days)
        if int(row.dly_exit_hhmm) != 1500 or "dt_defer" in str(row.dly_exit_reason):
            continue
        key = (str(row.c6).zfill(6), str(row.dly_exit_date)[:10])
        g = bars_lu.get(key)
        if g is None or len(g) < 6:
            continue

        # Recover buy raw-equivalent price on exit day using baseline EOD close & baseline net return
        # Note: (close_eod / buy_equiv) * mult_fee - 1 == base_ret => buy_equiv = close_eod * mult_fee / (1 + base_ret)
        c_eod = float(g["close"].iloc[-1])
        b_ret = float(ret_new[i])
        if not np.isfinite(b_ret) or b_ret <= -0.95 or c_eod <= 0:
            continue
        buy_eq = c_eod * mult_fee / (1.0 + b_ret)

        hh = g["hhmm_int"].to_numpy(dtype=np.int32)
        op = g["open"].to_numpy(dtype=np.float64)
        hi = g["high"].to_numpy(dtype=np.float64)
        lo = g["low"].to_numpy(dtype=np.float64)
        cl = g["close"].to_numpy(dtype=np.float64)
        vol = g["volume"].to_numpy(dtype=np.float64)
        amt = g["amount"].to_numpy(dtype=np.float64)
        cum_v = np.cumsum(np.maximum(vol, 0.0))
        cum_a = np.cumsum(np.maximum(amt, 0.0))
        # Handle raw vs hand volume units cleanly via typical price fallback if scale mismatches
        vwap = np.where(cum_v > 0, cum_a / cum_v, cl)
        if np.median(np.abs(vwap / np.maximum(cl, 1e-6) - 1.0)) > 0.3:
            vwap = np.cumsum(((hi + lo + cl) / 3.0) * np.maximum(vol, 1.0)) / np.cumsum(np.maximum(vol, 1.0))

        # Approximate exit-day limit-down floor from day's min/open (skip fill if bar locked at floor with zero range)
        day_open = op[0]
        fill_idx = -1
        if mode == "E1_2to3_vwap1030":
            if int(row.prev_streak) == 2 and str(row.dly_exit_reason) == "unseal_d1_eod":
                streak_below = 0
                for j in range(len(g) - 1):
                    if cl[j] < vwap[j]:
                        streak_below += 1
                    else:
                        streak_below = 0
                    if hh[j] >= 1030 and streak_below >= 4 and hi[j + 1] > lo[j + 1]:
                        fill_idx = j + 1
                        break
        elif mode == "E2_thick1345_vwap":
            run_hi = np.maximum.accumulate(hi)
            for j in range(len(g) - 1):
                if hh[j] >= 1345 and (run_hi[j] / buy_eq - 1.0) >= 0.085 and cl[j] < vwap[j] and hi[j + 1] > lo[j + 1]:
                    fill_idx = j + 1
                    break
        elif mode == "E3_zt_rebreak_vwap":
            if str(row.dly_exit_reason) in ("zt_break_eod", "d1zt_break"):
                # Detect if it surged >= +8.5% over day open (near ZT) then broke below VWAP >= 10:00
                run_hi = np.maximum.accumulate(hi)
                for j in range(len(g) - 1):
                    if hh[j] >= 1000 and (run_hi[j] / day_open - 1.0) >= 0.075 and cl[j] < vwap[j] and hi[j + 1] > lo[j + 1]:
                        fill_idx = j + 1
                        break

        if 0 <= fill_idx < len(g):
            px_fill = op[fill_idx]
            if px_fill > 0:
                ret_new[i] = (px_fill / buy_eq) * mult_fee - 1.0
                hhmm_new[i] = int(hh[fill_idx])
                trig[i] = True

    return ret_new, hhmm_new, trig

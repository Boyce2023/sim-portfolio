#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_portfolio_lib.py — Daily mark-to-market 1-slot/2-slot/FIFO/highest-score portfolio simulator, S4 overlap, and D15 metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _lib import load_index_series


def calc_daily_ew(trades_df: pd.DataFrame, ret_col: str, fee_bps: float = 30.0) -> dict[str, Any]:
    sub = trades_df[np.isfinite(trades_df[ret_col])].copy()
    if sub.empty:
        return {"n": 0, "days": 0, "mean_pct": 0.0, "ex3_pct": 0.0, "wr_pct": 0.0}
    fee = fee_bps / 10000.0
    sub["_net"] = sub[ret_col].to_numpy(np.float64) - fee
    d_means = sub.groupby("dt")["_net"].mean().to_numpy(np.float64)
    sr = np.sort(d_means)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)
    return {
        "n": int(len(sub)),
        "days": int(len(d_means)),
        "mean_pct": round(float(np.mean(d_means) * 100.0), 3),
        "ex3_pct": round(ex3, 3),
        "wr_pct": round(float(np.mean(d_means > 0) * 100.0), 2),
    }


def simulate_mtm_slots(
    trades_df: pd.DataFrame,
    ret_col: str,
    exit_dt_col: str,
    cal_dates: list[str],
    adjc_lookup: dict[tuple[str, str], float],
    fee_bps: float = 30.0,
    n_slots: int = 1,
    mode: str = "fifo",  # "fifo" (live chronological) or "highest" (same-day top score)
) -> dict[str, Any]:
    """Simulate realistic n-slot mark-to-market daily portfolio NAV on cal_dates."""
    if trades_df.empty or not cal_dates:
        return {
            "n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "ex3_pct": 0.0,
            "nav": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
            "csi300_excess_pp": 0.0, "csi1000_excess_pp": 0.0,
            "daily_rets": np.zeros(len(cal_dates)), "picked_df": pd.DataFrame(),
        }

    # Deterministic tie-breakers, ZERO code6 tie-breaking
    if mode == "fifo":
        df = trades_df.sort_values(
            ["dt", "parsed_time", "score", "prev_stk_amt_mkt_bps", "buy_open"],
            ascending=[True, True, False, False, True],
        ).copy()
    else:
        df = trades_df.sort_values(
            ["dt", "score", "parsed_time", "prev_stk_amt_mkt_bps", "buy_open"],
            ascending=[True, False, True, False, True],
        ).copy()

    fee = fee_bps / 10000.0
    d2i = {d: i for i, d in enumerate(cal_dates)}
    slot_busy = [""] * n_slots
    slot_c6 = [""] * n_slots
    picked_rows = []

    for r in df.itertuples(index=False):
        val = getattr(r, ret_col)
        ex_dt = str(getattr(r, exit_dt_col) or "")
        if not np.isfinite(val) or not ex_dt or r.dt not in d2i or ex_dt not in d2i:
            continue
        # Avoid holding same ticker twice simultaneously
        held_now = {slot_c6[s] for s in range(n_slots) if r.dt <= slot_busy[s]}
        if r.c6 in held_now:
            continue
        chosen_slot = -1
        for s in range(n_slots):
            if r.dt > slot_busy[s]:
                chosen_slot = s
                break
        if chosen_slot < 0:
            continue
        slot_busy[chosen_slot] = ex_dt
        slot_c6[chosen_slot] = r.c6
        net_r = float(val) - fee
        picked_rows.append({
            "dt": r.dt, "exit_dt": ex_dt, "c6": r.c6, "slot": chosen_slot,
            "parsed_time": r.parsed_time, "score": float(r.score),
            "buy_ao": float(r.buy_ao), "gross_ret": float(val), "net_ret": net_r,
        })

    if not picked_rows:
        return {
            "n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "ex3_pct": 0.0,
            "nav": 1.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0,
            "csi300_excess_pp": 0.0, "csi1000_excess_pp": 0.0,
            "daily_rets": np.zeros(len(cal_dates)), "picked_df": pd.DataFrame(),
        }

    # Build per-slot daily return matrix [n_days, n_slots] mark-to-market
    slot_dr = np.zeros((len(cal_dates), n_slots), dtype=np.float64)
    for pr in picked_rows:
        i0 = d2i[pr["dt"]]
        i1 = d2i[pr["exit_dt"]]
        s = pr["slot"]
        c6 = pr["c6"]
        buy_ao = pr["buy_ao"]
        target_mult = 1.0 + pr["net_ret"]
        if i0 == i1:
            slot_dr[i0, s] = pr["net_ret"]
        else:
            prev_px = buy_ao
            cum = 1.0
            for idx in range(i0, i1):
                cur_px = adjc_lookup.get((c6, cal_dates[idx]), prev_px)
                dr = (cur_px / prev_px - 1.0) if prev_px > 0 else 0.0
                slot_dr[idx, s] = dr
                cum *= (1.0 + dr)
                prev_px = cur_px
            # Exit day absorbs exact net return remainder (including slippage/fee)
            slot_dr[i1, s] = target_mult / max(cum, 1e-8) - 1.0

    # Daily portfolio return = equal-weighted across n_slots
    port_dr = np.mean(slot_dr, axis=1)
    nav_curve = np.cumprod(1.0 + port_dr)
    full_nav_seq = np.concatenate([[1.0], nav_curve])
    peak = np.maximum.accumulate(full_nav_seq)
    dd = full_nav_seq / peak - 1.0
    mdd_pct = float(-np.min(dd) * 100.0)
    final_nav = float(nav_curve[-1])
    cagr_pct = float((final_nav ** (242.0 / max(len(cal_dates), 1)) - 1.0) * 100.0)
    calmar = round(cagr_pct / mdd_pct, 2) if mdd_pct > 1e-6 else 999.0

    _, r300 = load_index_series(cal_dates, "sh000300")
    _, r1000 = load_index_series(cal_dates, "sh000852")
    nav_300 = float(np.prod(1.0 + r300))
    nav_1000 = float(np.prod(1.0 + r1000))

    rets = np.array([p["net_ret"] for p in picked_rows], dtype=np.float64)
    sr = np.sort(rets)
    ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else float(np.mean(sr) * 100.0)

    return {
        "n": int(len(rets)),
        "mean_pct": round(float(np.mean(rets) * 100.0), 3),
        "wr_pct": round(float(np.mean(rets > 0) * 100.0), 2),
        "ex3_pct": round(ex3, 3),
        "nav": round(final_nav, 4),
        "cagr_pct": round(cagr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "calmar": calmar,
        "csi300_excess_pp": round((final_nav - nav_300) * 100.0, 2),
        "csi1000_excess_pp": round((final_nav - nav_1000) * 100.0, 2),
        "daily_rets": port_dr,
        "picked_df": pd.DataFrame(picked_rows),
    }

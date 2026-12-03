#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
eval_lib.py — D15-compliant evaluation helpers across 5Y, 3Y (2024-2026),
2026, IS (<=2024-12-31), and OOS (2025-2026): Date-EW, Single-Slot S1,
Top-K basket, and net excess vs CSI300.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from theme_config import WINDOWS


def build_csi_lookup(px: dict[str, Any]):
    cal = np.array(px["cal"])
    c3 = np.array(px["csi300_ret"], dtype=np.float64)
    d2i = {str(d): i for i, d in enumerate(cal)}
    cum = np.cumprod(1.0 + c3)
    return cal, c3, d2i, cum


def window_csi300_pct(cal: np.ndarray, c3: np.ndarray, lo: str, hi: str) -> float:
    m = (cal >= lo) & (cal <= hi)
    if not m.any():
        return 0.0
    return float((np.prod(1.0 + c3[m]) - 1.0) * 100.0)


def matched_csi_ret(buy_dt: str, exit_dt: str, d2i: dict[str, int], c3: np.ndarray) -> float:
    i0 = d2i.get(buy_dt)
    i1 = d2i.get(exit_dt)
    if i0 is None:
        return 0.0
    if i1 is None or i1 < i0:
        i1 = i0
    return float(np.prod(1.0 + c3[i0 : i1 + 1]) - 1.0)


def calc_stats(df: pd.DataFrame, cal: np.ndarray, c3: np.ndarray, d2i: dict[str, int], lo: str, hi: str) -> dict[str, Any]:
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    csi_pct = window_csi300_pct(cal, c3, lo, hi)
    n = len(sub)
    if n == 0:
        return {
            "n": 0, "days": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0,
            "plr": 0.0, "ew_comp_pct": 0.0, "csi300_pct": round(csi_pct, 2),
            "ew_excess_pp": round(-csi_pct, 2), "matched_excess_pp": 0.0, "mdd_pct": 0.0,
        }
    rets = sub["net_ret"].to_numpy(float)
    wr = float((rets > 0).mean() * 100.0)
    mean_r = float(rets.mean() * 100.0)
    med_r = float(np.median(rets) * 100.0)
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)

    # D15: Date Equal-Weight aggregation prevents single-day clustering inflation
    day_ew = sub.groupby("buy_date", sort=True)["net_ret"].mean().to_numpy(float)
    ew_mult = float(np.prod(1.0 + np.clip(day_ew, -0.99, 5.0)))
    ew_comp = (ew_mult - 1.0) * 100.0

    # Max drawdown on Date-EW trade curve
    cv = np.cumprod(1.0 + np.clip(day_ew, -0.99, 5.0))
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0

    # Matched-window CSI300 excess per trade
    csi_m = np.array([matched_csi_ret(r.buy_date, getattr(r, "exit_date", r.buy_date), d2i, c3) for r in sub.itertuples(index=False)])
    matched_exc = float((rets - csi_m).mean() * 100.0)

    return {
        "n": int(n),
        "days": int(len(day_ew)),
        "wr_pct": round(wr, 2),
        "mean_pct": round(mean_r, 3),
        "med_pct": round(med_r, 3),
        "plr": round(plr, 2),
        "ew_comp_pct": round(ew_comp, 2),
        "csi300_pct": round(csi_pct, 2),
        "ew_excess_pp": round(ew_comp - csi_pct, 2),
        "matched_excess_pp": round(matched_exc, 3),
        "mdd_pct": round(mdd, 2),
    }


def eval_all_windows(df: pd.DataFrame, cal: np.ndarray, c3: np.ndarray, d2i: dict[str, int], win_list=None) -> dict[str, dict[str, Any]]:
    wins = win_list or WINDOWS
    out = {}
    for wname, lo, hi in wins:
        # Clamp lo to min available window date for strategies starting 2021-11 or 2022-01 if needed?
        # Keep uniform calendar windows for apples-to-apples CSI300 comparison!
        out[wname] = calc_stats(df, cal, c3, d2i, lo, hi)
    return out


def sim_s1_rotation(df: pd.DataFrame, rank_col: str, ascending: bool = False, cooldown_days: int = 0) -> pd.DataFrame:
    """Strictly causal Single-Slot S1 rotation (buy_date > free_exit_date)."""
    if df.empty:
        return df.copy()
    ordered = df.sort_values(["buy_date", rank_col, "code6"], ascending=[True, ascending, True])
    kept_idx = []
    free_dt = ""
    cd_until = {}
    for idx, r in ordered.groupby("buy_date", sort=True):
        # Pick highest-ranked eligible stock on this buy_date
        for row in r.itertuples():
            if free_dt and row.buy_date <= free_dt:
                continue
            if cooldown_days > 0 and row.buy_date <= cd_until.get(row.code6, ""):
                continue
            kept_idx.append(row.Index)
            free_dt = str(row.exit_date)[:10]
            if cooldown_days > 0 and str(getattr(row, "exit_rsn", "")).startswith(("STOP", "STALL")):
                # calendar approx or trading calendar handled externally if needed
                cd_dt = (pd.Timestamp(free_dt) + pd.Timedelta(days=int(cooldown_days * 1.45))).strftime("%Y-%m-%d")
                cd_until[row.code6] = cd_dt
            break
    return df.loc[kept_idx].sort_values("buy_date").reset_index(drop=True)


def sim_top_k_per_wave(df: pd.DataFrame, group_col: str, rank_col: str, k: int = 3) -> pd.DataFrame:
    """Select Top-K stocks per wave/day and collapse into equal-weight wave returns."""
    if df.empty:
        return df.copy()
    picked = df.sort_values([group_col, rank_col, "code6"], ascending=[True, False, True]).groupby(group_col, sort=True).head(k)
    waves = []
    for gval, g in picked.groupby(group_col, sort=True):
        waves.append({
            group_col: gval,
            "buy_date": str(g["buy_date"].min()),
            "exit_date": str(g["exit_date"].max()),
            "code6": "|".join(g["code6"].astype(str)),
            "name": "|".join(g["name"].astype(str)),
            "net_ret": float(g["net_ret"].mean()),
            "n_legs": int(len(g)),
        })
    return pd.DataFrame(waves)

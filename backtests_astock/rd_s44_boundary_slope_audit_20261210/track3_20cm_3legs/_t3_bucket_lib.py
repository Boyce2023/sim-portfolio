#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_bucket_lib.py — Unified 5Y bucket slicing & boundary diagnostics for Track 3."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


EPOCHS = [
    ("Y21_24", "2021-01-01", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-03"),
    ("FULL_5Y", "2021-01-01", "2026-12-03"),
]


def slice_buckets(
    df: pd.DataFrame,
    leg: str,
    dim_name: str,
    buckets: list[tuple[str, np.ndarray]],
    dt_col: str = "buy_date",
    ret_col: str = "net_ret",
) -> list[dict[str, Any]]:
    """Compute n, wr%, avg%, med%, bl7% (<-7%) across 21-24 / 2025 / 2026 OOS / 5Y."""
    dts = df[dt_col].astype(str).str[:10].to_numpy()
    rets = df[ret_col].to_numpy(float)
    rows: list[dict[str, Any]] = []
    for b_lbl, mask in buckets:
        rec: dict[str, Any] = {"leg": leg, "dim": dim_name, "bucket": b_lbl}
        for ep, lo, hi in EPOCHS:
            m = np.asarray(mask, dtype=bool) & (dts >= lo) & (dts <= hi) & np.isfinite(rets)
            v = rets[m]
            n = int(len(v))
            rec[f"{ep}_n"] = n
            if n == 0:
                rec[f"{ep}_wr%"] = np.nan
                rec[f"{ep}_avg%"] = np.nan
                rec[f"{ep}_med%"] = np.nan
                rec[f"{ep}_bl7%"] = np.nan
            else:
                rec[f"{ep}_wr%"] = round(float(np.mean(v > 0.0) * 100.0), 1)
                rec[f"{ep}_avg%"] = round(float(np.mean(v) * 100.0), 2)
                rec[f"{ep}_med%"] = round(float(np.median(v) * 100.0), 2)
                rec[f"{ep}_bl7%"] = round(float(np.mean(v < -0.07) * 100.0), 1)
        rows.append(rec)
    return rows


def cut_bins(arr: np.ndarray, edges: list[tuple[str, float, float]], inclusive_hi: bool = False) -> list[tuple[str, np.ndarray]]:
    out = []
    for lbl, lo, hi in edges:
        if inclusive_hi:
            m = (arr >= lo) & (arr <= hi)
        else:
            m = (arr >= lo) & (arr < hi)
        out.append((lbl, m))
    return out


def w1_ok_mask(df: pd.DataFrame) -> np.ndarray:
    """Return boolean mask of rows passing S4.4 W1 rules (A1 zdjk, A2 letter, A3 10d<=0, A4 30d<=15)."""
    ok = (~df["zdjk_active"].fillna(False).to_numpy(bool))
    ok &= (df["reg_letter_10d"].fillna(0.0).to_numpy(float) == 0.0)
    ok &= (df["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0)
    ok &= (df["space_30d200_t1"].fillna(200.0).to_numpy(float) > 15.0)
    return ok

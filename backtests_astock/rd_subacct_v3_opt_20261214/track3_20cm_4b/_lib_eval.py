#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_eval.py — D15 + V3.0 evaluator (daily_ew, slot MTM, ex3, csi300 excess, 80-200bps, 200x rand, rolling 4-metrics)."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _lib_core as lc  # noqa: E402
w3s = lc.w3s

WINDOWS_ALL = [
    ("IS_21_23", "2021-01-01", "2023-12-31"),
    ("VAL_2024", "2024-01-01", "2024-12-31"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-14"),
    ("P3a_26H1", "2026-01-01", "2026-06-30"),
    ("P4_26H2", "2026-07-01", "2026-12-14"),
    ("E25_26", "2025-01-01", "2026-12-14"),
    ("ALL_21_26", "2021-01-01", "2026-12-14"),
]


def norm_ledger(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "sig_date" not in d.columns and "signal_date" in d.columns:
        d["sig_date"] = d["signal_date"]
    if "exit_date" not in d.columns and "sell_date" in d.columns:
        d["exit_date"] = d["sell_date"]
    if "code6" not in d.columns and "code" in d.columns:
        d["code6"] = d["code"]
    for c in ("buy_date", "sig_date", "exit_date"):
        d[c] = d[c].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    if "net_ret_080" not in d.columns:
        d["net_ret_080"] = d["net_ret"].astype(float)
    d["net_ret_080"] = d["net_ret_080"].astype(float)
    if "gross_ret" not in d.columns or d["gross_ret"].isna().any():
        calc_gr = (1.0 + d["net_ret_080"]) / 0.992 - 1.0
        d["gross_ret"] = d["gross_ret"].fillna(calc_gr) if "gross_ret" in d.columns else calc_gr
    d["net_ret_120"] = (1.0 + d["gross_ret"]) * 0.988 - 1.0
    d["net_ret_150"] = (1.0 + d["gross_ret"]) * 0.985 - 1.0
    d["net_ret_200"] = (1.0 + d["gross_ret"]) * 0.980 - 1.0
    for c, dv in (("buy_hhmm", 925), ("exit_hhmm", 1500), ("score", 0.0)):
        if c not in d.columns:
            d[c] = dv
    return d


def eval_window(
    df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    lo: str, hi: str, n_slots: int = 1, run_rand: bool = False,
) -> dict[str, Any]:
    d = norm_ledger(df)
    m = w3s.compute_sub_window_metrics(d, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
    cal_w = [x for x in cal if lo <= x <= hi]
    sub = d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)].copy()
    picked = w3s.pick_nslot_fifo(sub, n_slots=n_slots, lock_same_stock=True)
    nav200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    m["nav_200x"] = round(nav200, 4)
    c3x = float(m["c300_x"])
    m["ex300_80_pp"] = round((float(m["nav_80x"]) - c3x) * 100.0, 2)
    m["ex300_120_pp"] = round((float(m["nav_120x"]) - c3x) * 100.0, 2)
    m["ex300_150x"] = round(float(m["nav_150x"]) / max(c3x, 1e-9), 4)
    # Daily equal-weight cumulative NAV (80bps & 120bps)
    if not sub.empty:
        dew80 = sub.groupby("buy_date")["net_ret_080"].mean()
        dew120 = sub.groupby("buy_date")["net_ret_120"].mean()
        m["dew_nav_80x"] = round(float(np.prod(1.0 + dew80.to_numpy(float))), 4)
        m["dew_nav_120x"] = round(float(np.prod(1.0 + dew120.to_numpy(float))), 4)
        m["dew_avg120%"] = round(float(dew120.mean() * 100.0), 2)
    else:
        m["dew_nav_80x"] = 1.0
        m["dew_nav_120x"] = 1.0
        m["dew_avg120%"] = 0.0
    if not picked.empty:
        picked["ym"] = picked["buy_date"].astype(str).str[:7]
        m_rets = picked.groupby("ym")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
        m["pos_months"] = f"{int((m_rets > 0).sum())}/{len(m_rets)}"
    else:
        m["pos_months"] = "0/0"
    if run_rand and not sub.empty:
        rng = np.random.default_rng(42)
        n80s, n120s = [], []
        for _ in range(200):
            sub["_rnd"] = rng.random(len(sub))
            pk = w3s.pick_nslot_fifo(sub, n_slots=n_slots, lock_same_stock=True, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
            a80, _, _ = w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 80.0)
            a120, _, _ = w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 120.0)
            n80s.append(a80); n120s.append(a120)
        m["rand200_80_p10"] = round(float(np.percentile(n80s, 10)), 4)
        m["rand200_120_p10"] = round(float(np.percentile(n120s, 10)), 4)
        m["rand200_win%"] = round(float((np.array(n80s) > 1.0).mean() * 100.0), 1)
    return m

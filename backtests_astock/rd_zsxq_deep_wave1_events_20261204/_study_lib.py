#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_study_lib.py — Fast vectorized forward-return panel & matched-raw-pool evaluation (DEV 2025 vs BLIND_OOS 2026)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PANEL_PQ = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_pit_upgrade_20261204/_cache/pit_panel_2025_2026.parquet"
EVENTS_PQ = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"

EPOCHS = [
    ("DEV_2025", "2025-02-13", "2025-12-31"),
    ("BLIND_OOS_2026", "2026-01-01", "2026-12-03"),
]


def build_forward_panel() -> pd.DataFrame:
    cols = [
        "dt", "c6", "name", "is_st", "listed_days", "is_20cm",
        "open", "close", "adjf", "adj_open", "adj_c",
        "open_ret", "ret_1d", "intraday_ret", "amt_yi", "amt_ratio_20d",
        "is_zt", "is_yizi", "is_yizi_open", "is_dt_exact", "is_yizi_dt",
        "prev_ret_1d", "prev_ret_5d", "prev_intraday_ret", "prev_amt_ratio_20d",
        "prev_lhb_inst_net_1d_yi", "lhb_inst_net_1d_yi", "real_free_mcap_yi", "sw2",
    ]
    df = pd.read_parquet(PANEL_PQ, columns=cols)
    df.sort_values(["c6", "dt"], kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)

    n = len(df)
    c6 = df["c6"].to_numpy()
    ao = df["adj_open"].to_numpy(np.float64)
    ac = df["adj_c"].to_numpy(np.float64)
    adjf = df["adjf"].to_numpy(np.float64)
    op = df["open"].to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    is_dt = df["is_dt_exact"].to_numpy(bool)
    is_yz_dt = df["is_yizi_dt"].to_numpy(bool)

    # Identify stock boundaries [start, end)
    starts = np.flatnonzero(np.concatenate([[True], c6[1:] != c6[:-1]]))
    ends = np.concatenate([starts[1:], [n]])

    horizons = (0, 1, 2, 3, 5)
    out_cols: dict[str, np.ndarray] = {}
    for h in horizons:
        out_cols[f"h{h}_030"] = np.full(n, np.nan, dtype=np.float32)
        out_cols[f"h{h}_080"] = np.full(n, np.nan, dtype=np.float32)
    out_cols["o2c_gross"] = np.where(ao > 0, ac / ao - 1.0, np.nan).astype(np.float32)

    for s, e in zip(starts, ends):
        m = e - s
        for i in range(s, e):
            buy_adj = ao[i]
            if not (buy_adj > 0.0 and np.isfinite(buy_adj)):
                continue
            rem = e - 1 - i
            for h in horizons:
                if rem < h:
                    continue
                k = i + h
                # _finish_exit exact logic (with is_yizi_dt & is_dt_exact defer)
                if is_yz_dt[k] and k + 1 < e:
                    kd = k
                    while kd < e - 1 and is_yz_dt[kd]:
                        kd += 1
                    ex_adj = op[kd] * adjf[kd]
                elif is_dt[k] and k + 1 < e:
                    kd = k + 1
                    while kd < e - 1 and is_yz_dt[kd]:
                        kd += 1
                    px = op[kd] if kd > k else cl[kd]
                    ex_adj = px * adjf[kd]
                else:
                    ex_adj = cl[k] * adjf[k]
                ratio = ex_adj / buy_adj
                out_cols[f"h{h}_030"][i] = ratio * 0.9970 - 1.0
                out_cols[f"h{h}_080"][i] = ratio * 0.9920 - 1.0

    for k, v in out_cols.items():
        df[k] = v
    return df


def explode_events_to_stock_days(ev: pd.DataFrame, only_overnight: bool = True, max_ntk: int | None = None) -> pd.DataFrame:
    sub = ev[ev["pit_ok"]].copy()
    if only_overnight:
        sub = sub[sub["session_bucket"].isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])].copy()
        sub["dt"] = sub["next_open_trade_date"]
    if max_ntk is not None:
        sub = sub[sub["n_tk"] <= max_ntk].copy()
    sub = sub[sub["tickers"].str.len() > 0].copy()
    sub["c6_list"] = sub["tickers"].str.split(",")
    exp = sub.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(?:(?:00|60)\d{4}|(?:300|301|302|688|689)\d{3})$")].copy()
    exp.drop(columns=["c6_list"], inplace=True)
    return exp


def summarize_bucket(df: pd.DataFrame, raw_day_means: dict[str, pd.Series], univ_day_means: dict[str, pd.Series]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep, lo, hi in EPOCHS:
        sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)]
        n_ev = int(len(sub))
        if n_ev == 0:
            out[ep] = {"n": 0, "days": 0}
            continue
        yizi_rate = float(sub["is_yizi_open"].mean() * 100.0) if "is_yizi_open" in sub.columns else 0.0
        tr = sub[~sub["is_yizi_open"]] if "is_yizi_open" in sub.columns else sub
        n_tr = int(len(tr))
        ep_d: dict[str, Any] = {
            "n_all": n_ev, "n": n_tr, "days": int(tr["dt"].nunique()),
            "yizi_open_pct": round(yizi_rate, 2),
        }
        if n_tr == 0:
            out[ep] = ep_d
            continue
        ep_d["open_pct"] = round(float(tr["open_ret"].dropna().mean() * 100.0), 2)
        ep_d["o2c_gross_pct"] = round(float(tr["o2c_gross"].dropna().mean() * 100.0), 2)
        for col in ("h0_030", "h1_030", "h1_080", "h2_030", "h3_030", "h3_080", "h5_030", "h5_080"):
            v = tr[col].dropna()
            if len(v) == 0:
                continue
            arr = v.to_numpy(np.float64)
            dts = tr.loc[v.index, "dt"]
            # Event-level mean & WR
            mn = float(arr.mean() * 100.0)
            wr = float((arr > 0).mean() * 100.0)
            # Matched raw pool excess (subtract same-date raw ZSXQ mean)
            rm = raw_day_means[col].reindex(dts).to_numpy(np.float64)
            ex_raw = float(np.nanmean(arr - rm) * 100.0)
            um = univ_day_means[col].reindex(dts).to_numpy(np.float64)
            ex_univ = float(np.nanmean(arr - um) * 100.0)
            ep_d[col] = {
                "n": int(len(arr)),
                "mean": round(mn, 2),
                "wr": round(wr, 1),
                "ex_raw": round(ex_raw, 2),
                "ex_univ": round(ex_univ, 2),
            }
        out[ep] = ep_d
    return out

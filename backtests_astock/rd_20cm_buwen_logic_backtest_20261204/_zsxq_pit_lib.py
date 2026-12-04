#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_zsxq_pit_lib.py — Strictly PIT (< T 09:25) ZSXQ stock mention coverage & broker report 180d counts."""
from __future__ import annotations

import bisect
import datetime
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W1_EV_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
BROKER_PQ = SIM / "data/a_broker_reports_5y_pit.parquet"


def compute_zsxq_stock_coverage_pit(keys_df: pd.DataFrame, max_dt: str = "2026-12-03") -> pd.DataFrame:
    """For each (dt, c6), compute strictly PIT (next_open_trade_date <= dt) 60d/180d ZSXQ & solid-report coverage."""
    cols = ["parsed_time", "next_open_trade_date", "tickers", "n_tk", "category", "hardness"]
    ev = pd.read_parquet(W1_EV_PQ, columns=cols)
    pt = ev["parsed_time"].fillna("").astype(str)
    ntd = ev["next_open_trade_date"].fillna("").astype(str)
    m = (ev["n_tk"] >= 1) & (ntd != "") & (ntd <= max_dt) & (pt < (ntd + " 09:25"))
    ev = ev.loc[m].copy()

    cat = ev["category"].fillna("").astype(str)
    hrd = ev["hardness"].fillna("").astype(str)
    is_rep_solid = (cat.isin(["研报纪要", "个股调研"]) | (hrd == "SOLID")).to_numpy(bool)
    is_rep_only = cat.isin(["研报纪要", "个股调研"]).to_numpy(bool)

    ev_by_c6: dict[str, tuple[list[int], list[int], list[int]]] = defaultdict(lambda: ([], [], []))
    target_c6 = set(keys_df["c6"].unique().tolist())

    for ntd_s, tk_s, rs, ro in zip(ntd.loc[m], ev["tickers"].astype(str), is_rep_solid, is_rep_only):
        ord_d = datetime.date.fromisoformat(ntd_s).toordinal()
        for tk in tk_s.split(","):
            c6 = tk.strip()[:6].zfill(6) if tk.strip() else ""
            if c6 in target_c6:
                ev_by_c6[c6][0].append(ord_d)
                ev_by_c6[c6][1].append(1 if rs else 0)
                ev_by_c6[c6][2].append(1 if ro else 0)

    for c6 in ev_by_c6:
        ods, rss, ros = ev_by_c6[c6]
        order = sorted(range(len(ods)), key=lambda i: ods[i])
        ev_by_c6[c6] = ([ods[i] for i in order], [rss[i] for i in order], [ros[i] for i in order])

    n = len(keys_df)
    cov60 = np.zeros(n, dtype=np.int32)
    cov180 = np.zeros(n, dtype=np.int32)
    rep60 = np.zeros(n, dtype=np.int32)
    rep180 = np.zeros(n, dtype=np.int32)
    days180 = np.zeros(n, dtype=np.int32)

    dt_ord_cache = {d: datetime.date.fromisoformat(d).toordinal() for d in keys_df["dt"].unique()}
    for i, (dt_s, c6) in enumerate(zip(keys_df["dt"], keys_df["c6"])):
        rec = ev_by_c6.get(c6)
        if not rec:
            continue
        ods, rss, ros = rec
        hi_o = dt_ord_cache[dt_s]
        r_idx = bisect.bisect_right(ods, hi_o)
        l60 = bisect.bisect_left(ods, hi_o - 60)
        l180 = bisect.bisect_left(ods, hi_o - 180)
        if r_idx > l60:
            cov60[i] = r_idx - l60
            rep60[i] = sum(rss[l60:r_idx])
        if r_idx > l180:
            cov180[i] = r_idx - l180
            rep180[i] = sum(rss[l180:r_idx])
            days180[i] = len(set(ods[l180:r_idx]))

    return pd.DataFrame({
        "zsxq_cov_60d": cov60,
        "zsxq_cov_180d": cov180,
        "zsxq_rep_solid_60d": rep60,
        "zsxq_rep_solid_180d": rep180,
        "zsxq_days_180d": days180,
    }, index=keys_df.index)


def compute_broker_reports_180d_pit(keys_df: pd.DataFrame, max_dt: str = "2026-12-03") -> np.ndarray:
    """Strictly PIT (publish_date < dt) trailing 180-day broker research report count per stock."""
    br = pd.read_parquet(BROKER_PQ, columns=["publish_date", "code"])
    br["pdt"] = br["publish_date"].astype(str).str[:10]
    br["c6"] = br["code"].astype(str).str[:6].str.zfill(6)
    target_c6 = set(keys_df["c6"].unique().tolist())
    br = br[(br["pdt"] <= max_dt) & (br["c6"].isin(target_c6))].copy()
    ev_by_c6: dict[str, list[int]] = defaultdict(list)
    for c6, pdt in zip(br["c6"], br["pdt"]):
        ev_by_c6[c6].append(datetime.date.fromisoformat(pdt).toordinal())
    for c6 in ev_by_c6:
        ev_by_c6[c6].sort()

    out = np.zeros(len(keys_df), dtype=np.int32)
    dt_ord_cache = {d: datetime.date.fromisoformat(d).toordinal() for d in keys_df["dt"].unique()}
    for i, (dt_s, c6) in enumerate(zip(keys_df["dt"], keys_df["c6"])):
        ods = ev_by_c6.get(c6)
        if not ods:
            continue
        hi_o = dt_ord_cache[dt_s] - 1
        r_idx = bisect.bisect_right(ods, hi_o)
        l180 = bisect.bisect_left(ods, hi_o - 180)
        if r_idx > l180:
            out[i] = r_idx - l180
    return out

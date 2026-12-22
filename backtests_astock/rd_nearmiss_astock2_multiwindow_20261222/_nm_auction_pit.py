#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_nm_auction_pit.py — Pure PIT T0 09:25 auction sector Top1/Top3 & a_daily spot-check helper."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
A_DAILY = SIM / "data/cn_hk_price_db/a_daily.parquet"


def build_pit_auction_ranks(
    l3_info: dict[str, dict[str, Any]],
    min_date: str = "2024-12-20",
    max_date: str = "2026-12-21",
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Compute strict PIT T0 09:25 L3 & L1 auction open_ret Top1/Top3 + per-stock open_ret table."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]
    df = pd.read_parquet(
        A_DAILY,
        columns=cols,
        filters=[("date", ">=", pd.Timestamp(min_date)), ("date", "<=", pd.Timestamp(max_date))],
    )
    df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
    df["code6"] = df["ticker"].astype(str).str[:6]

    # Verify qfq_factor formula on rows where qfq_factor != 1.0 (zero sign assumption)
    chk = df[(df["qfq_factor"].notna()) & (df["qfq_factor"] > 0) & ((df["qfq_factor"] - 1.0).abs() > 0.01)].head(200)
    if len(chk) > 0:
        err_div = ((chk["close"] / chk["qfq_factor"] - chk["adj_close"]).abs() / chk["adj_close"].clip(lower=1e-6)).median()
        err_mul = ((chk["close"] * chk["qfq_factor"] - chk["adj_close"]).abs() / chk["adj_close"].clip(lower=1e-6)).median()
        use_div = bool(err_div <= err_mul)
    else:
        use_div = True
    qf = df["qfq_factor"].replace(0, np.nan).fillna(1.0)
    df["adj_open"] = df["open"] / qf if use_div else df["open"] * qf
    df["adj_high"] = df["high"] / qf if use_div else df["high"] * qf
    df["adj_low"] = df["low"] / qf if use_div else df["low"] * qf
    df["adj_close_calc"] = df["close"] / qf if use_div else df["close"] * qf

    df = df.sort_values(["code6", "dt"]).reset_index(drop=True)
    df["prev_adj_close"] = df.groupby("code6")["adj_close_calc"].shift(1)
    df["open_ret"] = df["adj_open"] / df["prev_adj_close"] - 1.0
    df["close_ret"] = df["adj_close_calc"] / df["prev_adj_close"] - 1.0
    df["is_yizi"] = (df["adj_open"] == df["adj_low"]) & (df["adj_open"] == df["adj_high"]) & (df["open_ret"] >= 0.095)

    # Filter to 2025+ valid open_ret for L3/L1 auction ranking
    sub = df[(df["dt"] >= "2025-01-01") & df["open_ret"].between(-0.22, 0.22)].copy()
    sub["or_clip"] = sub["open_ret"].clip(-0.20, 0.20)

    # Map code6 -> list of (l3_id, l1_name)
    rows_m = []
    for l3_id, info in l3_info.items():
        l1 = info["l1"]
        for c in info["codes"]:
            rows_m.append((str(c).zfill(6), l3_id, l1))
    mdf = pd.DataFrame(rows_m, columns=["code6", "l3_id", "l1"])

    # L3 auction mean open_ret (PIT at 09:25:00 on dt)
    j3 = sub[["dt", "code6", "or_clip"]].merge(mdf[["code6", "l3_id"]].drop_duplicates(), on="code6", how="inner")
    g3 = j3.groupby(["dt", "l3_id"], as_index=False).agg(mean_or=("or_clip", "mean"), n_stk=("or_clip", "count"))
    g3 = g3[g3["n_stk"] >= 3].sort_values(["dt", "mean_or"], ascending=[True, False])

    # L1 auction mean open_ret (deduplicated per code6 per L1)
    j1 = sub[["dt", "code6", "or_clip"]].merge(mdf[["code6", "l1"]].drop_duplicates(), on="code6", how="inner")
    g1 = j1.groupby(["dt", "l1"], as_index=False).agg(mean_or=("or_clip", "mean"), n_stk=("or_clip", "count"))
    g1 = g1[g1["n_stk"] >= 5].sort_values(["dt", "mean_or"], ascending=[True, False])

    auc_by_dt: dict[str, dict[str, Any]] = {}
    for dt, grp in g3.groupby("dt", sort=False):
        top3 = grp["l3_id"].head(3).tolist()
        auc_by_dt[dt] = {"l3_top1": set(top3[:1]), "l3_top3": set(top3), "l1_top1": set(), "l1_top3": set()}
    for dt, grp in g1.groupby("dt", sort=False):
        top3 = grp["l1"].head(3).tolist()
        auc_by_dt.setdefault(dt, {"l3_top1": set(), "l3_top3": set(), "l1_top1": set(), "l1_top3": set()})
        auc_by_dt[dt]["l1_top1"] = set(top3[:1])
        auc_by_dt[dt]["l1_top3"] = set(top3)

    spot_df = df[df["dt"] >= "2025-01-01"][["dt", "code6", "open_ret", "close_ret", "is_yizi", "qfq_factor"]].copy()
    return auc_by_dt, spot_df

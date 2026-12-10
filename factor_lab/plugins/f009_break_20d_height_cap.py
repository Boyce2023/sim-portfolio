#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f009_break_20d_height_cap.py — Standardized Factor Plugin F009: Breaking 20-Day Market Max Streak Cap (96阿明)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F009",
    "name": "突破近20日全市场最高连板高度压制(96阿明)",
    "date": "2026-12-10",
    "hypothesis": "个股昨日连板高度站上或临近前20交易日([T-21..T-2])全市场非ST主板最高连板天花板，突破空间压制，溢价高于仍受制于前高2板以上的中低位股",
    "expected_dir": "POS",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": [],
    "factor_cols": [
        "prev_20d_mkt_max_streak", "stk_t1", "mkt_space_ratio",
        "stk_minus_cap", "is_break_20d_cap", "is_near_20d_cap", "is_trapped_below_cap",
    ],
    "ortho_key": "mkt_space_ratio",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 0.50),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal PIT computation of [T-21..T-2] non-ST 10cm max streak cap and stock position."""
    sfc = sfc.reset_index(drop=True)
    m10 = sfc["mkt"].isin(["SH10", "SZ10"]) & (~sfc["is_st"].fillna(False)) & (sfc["listed_days"].fillna(0) > 20)
    dmax_s = sfc.loc[m10].groupby("date")["streak"].max()
    dts = sorted(sfc["date"].unique())
    s_arr = np.array([float(dmax_s.get(d, 0.0)) for d in dts], dtype=float)
    cap_map = {dts[t]: float(np.max(s_arr[max(0, t - 21) : t - 1])) for t in range(2, len(dts))}
    cap = sfc["date"].map(cap_map).to_numpy(float)

    g = sfc.groupby("code6", sort=False)
    stk_t1 = g["streak"].shift(1).fillna(0.0).to_numpy(float)
    zt_t1 = g["is_zt"].shift(1).astype("boolean").fillna(False).to_numpy(bool)
    valid = np.isfinite(cap) & (cap >= 1.0)
    ratio = np.where(valid, stk_t1 / np.maximum(cap, 1.0), np.nan)
    diff = np.where(valid, stk_t1 - cap, np.nan)

    out = sfc.copy()
    out["prev_20d_mkt_max_streak"] = cap
    out["stk_t1"] = stk_t1
    out["mkt_space_ratio"] = ratio
    out["stk_minus_cap"] = diff
    out["is_break_20d_cap"] = (valid & zt_t1 & (stk_t1 >= cap)).astype(float)
    out["is_near_20d_cap"] = (valid & zt_t1 & (stk_t1 == (cap - 1.0))).astype(float)
    out["is_trapped_below_cap"] = (valid & zt_t1 & (stk_t1 <= (cap - 2.0))).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("破20日高度上限(streak>=cap)", lambda s: s["is_break_20d_cap"] >= 1.0),
    ("临近20日上限(streak==cap-1)", lambda s: s["is_near_20d_cap"] >= 1.0),
    ("破或临近上限(streak>=cap-1)", lambda s: (s["is_break_20d_cap"] >= 1.0) | (s["is_near_20d_cap"] >= 1.0)),
    ("受压制低位(streak<=cap-2)", lambda s: s["is_trapped_below_cap"] >= 1.0),
    ("空间比>=0.60(逼近或破顶)", lambda s: s["mkt_space_ratio"] >= 0.60),
    ("空间比0.30-0.60(中位)", lambda s: (s["mkt_space_ratio"] >= 0.30) & (s["mkt_space_ratio"] < 0.60)),
    ("空间比<0.30(低位受压)", lambda s: s["mkt_space_ratio"] < 0.30),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    if strat == "4to5":
        hit = (_arr(df, dt_col, lu, "is_break_20d_cap") >= 1.0) | (_arr(df, dt_col, lu, "is_near_20d_cap") >= 1.0)
        steps = (5.0, 10.0, 15.0, 25.0)
    else:
        thr = {"1to2": 0.14, "2to3": 0.28, "3to4": 0.42}[strat]
        r = _arr(df, dt_col, lu, "mkt_space_ratio")
        hit = np.isfinite(r) & (r >= thr)
        steps = (10.0, 20.0, 35.0) if strat == "1to2" else (5.0, 10.0, 20.0)
    w = hit.astype(float)
    return [(f"POS_+{int(s)}", w * s) for s in steps] + [(f"REV_-{int(s)}", -w * s) for s in steps] + [("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    r = _arr(df, "dt", lu, "mkt_space_ratio")
    hit = np.isfinite(r) & (r >= 0.15)
    w = hit.astype(float)
    steps = (3.0, 5.0, 8.0, 12.0)
    return [(f"POS_+{int(s)}", w * s) for s in steps] + [(f"REV_-{int(s)}", -w * s) for s in steps] + [("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""example_d0_washout.py — Reference plugin (F002: Pre-Board-1 1-Day Deep Washout <= -7%)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F002",
    "name": "首板前1天深跌洗盘(D0<=-7%)",
    "date": "2026-12-10",
    "hypothesis": "首板前一天盘中或收盘深跌-7%以下洗出恐慌筹码，次日涨停确认主力承接，检验能否作正向加分或反向扣分纳入现役策略打分表",
    "expected_dir": "MIXED_BY_BOARD",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "factor_cols": ["d0_ret", "d0_low"],
    "ortho_key": "d0_low",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x <= -0.07),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 computation of D0 (day before current streak's Board 1) ret & low_ret."""
    sfc = sfc.reset_index(drop=True)
    d0_ret = np.full(len(sfc), np.nan, dtype=float)
    d0_low = np.full(len(sfc), np.nan, dtype=float)
    for _, g in sfc.groupby("code6", sort=False):
        idx = g.index.to_numpy()
        pc = g["pre_close"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        low_r = np.where(pc > 0, lo / pc - 1.0, np.nan)
        for j in range(2, len(idx)):
            s = j - 1
            k = int(stk[s]) if (is_zt[s] and stk[s] >= 1) else 1
            d0 = s - k
            if d0 >= 0:
                d0_ret[idx[j]] = ret[d0]
                d0_low[idx[j]] = low_r[d0]
    out = sfc.copy()
    out["d0_ret"] = d0_ret
    out["d0_low"] = d0_low
    return out


GATE1_BUCKETS_10 = [
    ("D0收跌<=-7%", lambda s: s["d0_ret"] <= -0.07),
    ("D0盘中<=-7%", lambda s: s["d0_low"] <= -0.07),
    ("D0盘中<=-7%且拉回", lambda s: (s["d0_low"] <= -0.07) & (s["d0_ret"] > -0.07)),
    ("D0收跌-5%至-2%", lambda s: (s["d0_ret"] > -0.05) & (s["d0_ret"] <= -0.02)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10 + [
    ("D0收跌<=-10%", lambda s: s["d0_ret"] <= -0.10),
    ("D0盘中<=-10%", lambda s: s["d0_low"] <= -0.10),
]


def _get_arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, np.nan) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    r, lo = _get_arr(df, dt_col, lu, "d0_ret"), _get_arr(df, dt_col, lu, "d0_low")
    if strat == "1to2":
        return [
            ("REV_RET7_-15", np.where(r <= -0.07, -15.0, 0.0)),
            ("REV_RET7_-25", np.where(r <= -0.07, -25.0, 0.0)),
            ("REV_RET7_-40", np.where(r <= -0.07, -40.0, 0.0)),
            ("REV_RET7_VETO", np.where(r <= -0.07, -999.0, 0.0)),
            ("POS_RET7_+15", np.where(r <= -0.07, 15.0, 0.0)),
        ]
    return [
        ("REV_LOW7_-10", np.where(lo <= -0.07, -10.0, 0.0)),
        ("REV_LOW7_VETO", np.where(lo <= -0.07, -999.0, 0.0)),
        ("POS_LOW7_+10", np.where(lo <= -0.07, 10.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    r, lo = _get_arr(df, "dt", lu, "d0_ret"), _get_arr(df, "dt", lu, "d0_low")
    return [
        ("POS_LOW7_+3", np.where(lo <= -0.07, 3.0, 0.0)),
        ("POS_LOW7_+5", np.where(lo <= -0.07, 5.0, 0.0)),
        ("POS_LOW7_+8", np.where(lo <= -0.07, 8.0, 0.0)),
        ("REV_LOW7_-5", np.where(lo <= -0.07, -5.0, 0.0)),
        ("REV_LOW7_-10", np.where(lo <= -0.07, -10.0, 0.0)),
        ("REV_LOW7_VETO", np.where(lo <= -0.07, -999.0, 0.0)),
    ]

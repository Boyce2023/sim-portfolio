#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f034_yizi_open_leak_turn_surge.py — F034 (米开朗基瑞): T-1 Limit-Up Open Leak (T-Board) With Heavy Volume."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F034", "name": "高位一字开盘漏单放量T字板转折(米开朗基瑞)", "date": "2026-12-10",
    "hypothesis": "米开朗基瑞独门避坑：T-1一字涨停开盘(open_ret>=+9.5%)但未能封死一字、盘中漏单放量(is_yizi=0且reopen>=1且换手>=1.5x20日均)形成放量T字板，意味着一致转分歧大资金派发",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["reopen_cnt", "turn_20d_mean"], "factor_cols": ["t1_yizi_leak_vol", "t1_yizi_leak_hi"],
    "ortho_key": "t1_yizi_leak_vol", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    op1 = g["open_ret"].shift(1).fillna(0.0).astype(float)
    yz1 = g["is_yizi"].shift(1).fillna(False).astype(bool)
    reo1 = g["reopen_cnt"].shift(1).fillna(0).astype(float)
    stk1 = g["streak"].shift(1).fillna(0).astype(int)
    tr = (g["turn_pct"].shift(1).fillna(0.0).astype(float) / g["turn_20d_mean"].shift(1).astype(float).replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    leak = (op1 >= 0.095) & (~yz1) & (reo1 >= 1) & (tr >= 1.5)
    out["t1_yizi_leak_vol"] = leak.astype(float)
    out["t1_yizi_leak_hi"] = (leak & (stk1 >= 2)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("昨涨停开盘漏单放量T字板", lambda s: s["t1_yizi_leak_vol"] >= 1.0),
    ("高位(>=2板)一字漏单放量T字板", lambda s: s["t1_yizi_leak_hi"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_yizi_leak_vol") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_yizi_leak_vol") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f027_dormant_dredge_no_memory_veto.py — F027 (延边刺客): Dormant Dead Stock Sudden Board (Zero 60D Memory)."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F027", "name": "深水休眠零记忆死股突发连板否决(延边刺客)", "date": "2026-12-10",
    "hypothesis": "延边刺客独门逻辑：过去60天在本次连板前从未涨停过(zt_cnt_60d==streak)、且60日跌幅为负、股价仍在60日均线下方、无前50公募背书的死股突发拉板，缺乏资金记忆易一日游",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["zt_cnt_60d", "ret_60d", "dist_ma60", "top50_pm_cnt"], "factor_cols": ["t1_dormant_dredge", "t1_zero_mem60"],
    "ortho_key": "t1_dormant_dredge", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    stk1 = g["streak"].shift(1).fillna(0).astype(int)
    zc60 = g["zt_cnt_60d"].shift(1).fillna(0).astype(int)
    r60 = g["ret_60d"].shift(1).fillna(0.0).astype(float)
    d60 = g["dist_ma60"].shift(1).fillna(0.0).astype(float)
    pm50 = g["top50_pm_cnt"].shift(1).fillna(0).astype(int)
    zm = zt1 & ((zc60 - stk1) <= 0)
    out["t1_zero_mem60"] = zm.astype(float)
    out["t1_dormant_dredge"] = (zm & (r60 < 0.0) & (d60 < 0.0) & (pm50 == 0)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("60日零涨停记忆突发板", lambda s: s["t1_zero_mem60"] >= 1.0),
    ("深水MA60下无公募零记忆死股板", lambda s: s["t1_dormant_dredge"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_dormant_dredge") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_dormant_dredge") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

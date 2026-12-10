#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f016_lhb_lasa_retail_takeover.py — F016: T-1 LHB Lasa Retail Takeover Ratio (Defense KOL Reverse-Audit #1)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F016",
    "name": "昨龙虎榜拉萨散户接盘占比过高(防守专才核心避坑)",
    "date": "2026-12-10",
    "hypothesis": "防守专才精准避开大跌股的T-1头号龙虎榜特征是东方财富拉萨散户席位买入占比飙高(中位11.4% vs 看多5.0%)，检验T-1拉萨接盘占比>=12%/15%/20%作为反向扣分或否决因子能否稳定过滤高位接盘大面",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["lhb_listed", "lhb_lasa_buy_pct"],
    "factor_cols": ["t1_lasa_pct", "t1_lasa_hi12", "t1_lasa_hi18"],
    "ortho_key": "t1_lasa_hi12",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    t1_lasa = g["lhb_lasa_buy_pct"].shift(1).fillna(0.0).astype(float)
    out["t1_lasa_pct"] = t1_lasa
    out["t1_lasa_hi12"] = (t1_lasa >= 12.0).astype(float)
    out["t1_lasa_hi18"] = (t1_lasa >= 18.0).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("T-1拉萨买入占比>=12%", lambda s: s["t1_lasa_pct"] >= 12.0),
    ("T-1拉萨买入占比>=18%", lambda s: s["t1_lasa_pct"] >= 18.0),
    ("T-1拉萨买入占比>=25%", lambda s: s["t1_lasa_pct"] >= 25.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_lasa_hi12") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_lasa_hi12") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

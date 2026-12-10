#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f035_extended_ma20_stretch_crash.py — F035 (杭城小七哥+赵大野): Extreme 20D Overextension Above MA20."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F035", "name": "高位20日超涨偏离MA20拉伸透支(小七哥+赵大野)", "date": "2026-12-10",
    "hypothesis": "杭城小七哥与赵大野均警惕高位拉伸过度：T-1满足20日累计涨幅>=45%且股价偏离20日均线>=25%(极度远离中期均线)时均值回归压力骤增，检验反向扣分/否决效应",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["ret_20d", "dist_ma20", "float_mv_yi"], "factor_cols": ["t1_ma20_stretch", "t1_ma20_stretch_hi"],
    "ortho_key": "t1_ma20_stretch", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    r20 = g["ret_20d"].shift(1).fillna(0.0).astype(float)
    d20 = g["dist_ma20"].shift(1).fillna(0.0).astype(float)
    out["t1_ma20_stretch"] = ((r20 >= 0.45) & (d20 >= 0.25)).astype(float)
    out["t1_ma20_stretch_hi"] = ((r20 >= 0.70) & (d20 >= 0.35)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("20日涨>=45%且偏离MA20>=25%", lambda s: s["t1_ma20_stretch"] >= 1.0),
    ("20日涨>=70%且偏离MA20>=35%", lambda s: s["t1_ma20_stretch_hi"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_ma20_stretch") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_ma20_stretch") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

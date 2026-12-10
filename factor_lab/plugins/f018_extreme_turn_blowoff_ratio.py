#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f018_extreme_turn_blowoff_ratio.py — F018: T-1 Extreme Turnover Ratio vs 20D Mean (Blowoff Exhaustion)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F018",
    "name": "昨相对20日均换手爆量透支倍数(单日筹码透支避坑)",
    "date": "2026-12-10",
    "hypothesis": "防守专才看空避坑股的T-1相对20日均换手倍数显著偏高，检验T-1换手率达到自身20日均换手4倍以上(爆量透支)时，次日是否易出现筹码断层回落(区别于绝对换手和F008连续两日放量)",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["turn_20d_mean"],
    "factor_cols": ["t1_turn_ratio20", "t1_blowoff_4x", "t1_blowoff_6x"],
    "ortho_key": "t1_blowoff_4x",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    t1_turn = g["turn_pct"].shift(1).fillna(0.0).astype(float)
    t1_ma20 = g["turn_20d_mean"].shift(1).astype(float).replace(0.0, np.nan)
    tr = (t1_turn / t1_ma20).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    out["t1_turn_ratio20"] = tr
    out["t1_blowoff_4x"] = (tr >= 4.0).astype(float)
    out["t1_blowoff_6x"] = (tr >= 6.0).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("T-1换手/20日均>=4x", lambda s: s["t1_blowoff_4x"] >= 1.0),
    ("T-1换手/20日均>=6x", lambda s: s["t1_blowoff_6x"] >= 1.0),
    ("T-1温和换手1.2x至2.5x", lambda s: (s["t1_turn_ratio20"] >= 1.2) & (s["t1_turn_ratio20"] <= 2.5)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_blowoff_4x") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_blowoff_4x") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

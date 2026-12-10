#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f026_shrinking_yizi_airpocket.py — F026 (小宝1105+酒馆老李+延边刺客): Low-Turnover Consecutive Yizi Air-Pocket."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F026", "name": "连板缩量一字无换手筹码断层陷阱(小宝+老李+延边)", "date": "2026-12-10",
    "hypothesis": "小宝1105、酒馆老李与延边刺客共性避坑：连板>=2且昨日一字封板换手不足自身20日均换手50%(筹码零交换)，开板接力极易遭遇无承接断层A杀",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["turn_20d_mean"], "factor_cols": ["t1_yizi_airpocket", "t1_yizi_2d_streak"],
    "ortho_key": "t1_yizi_airpocket", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    yz1 = g["is_yizi"].shift(1).fillna(False).astype(bool)
    yz2 = g["is_yizi"].shift(2).fillna(False).astype(bool)
    stk1 = g["streak"].shift(1).fillna(0).astype(int)
    t1 = g["turn_pct"].shift(1).fillna(0.0).astype(float)
    tm20 = g["turn_20d_mean"].shift(1).astype(float).replace(0.0, np.nan)
    tr = (t1 / tm20).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    out["t1_yizi_airpocket"] = (yz1 & (stk1 >= 2) & (tr < 0.50)).astype(float)
    out["t1_yizi_2d_streak"] = (yz1 & yz2 & (stk1 >= 2)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("昨>=2板缩量一字(换手<0.5x20d)", lambda s: s["t1_yizi_airpocket"] >= 1.0),
    ("连续两日一字封板", lambda s: s["t1_yizi_2d_streak"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_yizi_airpocket") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_yizi_airpocket") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f036_mkt_yizi_cnt_extreme_regime.py — F036 (延边刺客): Market-Wide T-1 Yizi Count Sentiment Extreme Gate."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F036", "name": "全市场一字板家数极端情绪开关(延边刺客)", "date": "2026-12-10",
    "hypothesis": "延边刺客把全市场一字涨停总家数当作情绪强弱硬锚：T-1全市场一字板>=15家代表强共识主升/高潮，<=2家代表极冷退潮，双向检验全市场一字家数极端区间的策略效应",
    "expected_dir": "POS", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": [], "factor_cols": ["t1_mkt_yizi_cnt", "t1_yizi_hot15", "t1_yizi_cold2"],
    "ortho_key": "t1_yizi_hot15", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    daily_yz = out.groupby("date")["is_yizi"].sum().sort_index()
    yz_t1 = daily_yz.shift(1).fillna(0.0)
    out["t1_mkt_yizi_cnt"] = out["date"].map(yz_t1).fillna(0.0).astype(float)
    out["t1_yizi_hot15"] = (out["t1_mkt_yizi_cnt"] >= 15.0).astype(float)
    out["t1_yizi_cold2"] = (out["t1_mkt_yizi_cnt"] <= 2.0).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("昨全市场一字板>=15家(高潮强共识)", lambda s: s["t1_yizi_hot15"] >= 1.0),
    ("昨全市场一字板<=2家(极冷弱情绪)", lambda s: s["t1_yizi_cold2"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_yizi_hot15") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_yizi_hot15") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

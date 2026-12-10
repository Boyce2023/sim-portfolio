#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f038_deep_dd20_active_rebound_vs_knife.py — F038 (小土堆+翔宇): Active Stock Deep Drawdown From 20D High."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F038", "name": "前期活跃老龙深撤20日高点>=10%反抽接飞刀检验(小土堆+翔宇)", "date": "2026-12-10",
    "hypothesis": "翔宇研股与小土堆爆金币警惕老周期人气股深撤反抽接飞刀：近20日涨停>=2次但昨日收盘仍较20日高点回撤>=10%(套牢盘沉重)，检验反抽板是二波起爆还是出货诱多",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["dd_from_20d_high"], "factor_cols": ["t1_deep_dd10_act", "t1_near_hi_act"],
    "ortho_key": "t1_deep_dd10_act", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    dd = g["dd_from_20d_high"].shift(1).fillna(0.0).astype(float)
    zc = g["zt_cnt_20d"].shift(1).fillna(0).astype(int)
    out["t1_deep_dd10_act"] = ((zc >= 2) & (dd <= -0.10)).astype(float)
    out["t1_near_hi_act"] = ((zc >= 2) & (dd >= -0.02)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("活跃股(20d涨停>=2)深撤高点<=-10%", lambda s: s["t1_deep_dd10_act"] >= 1.0),
    ("活跃股(20d涨停>=2)贴20日新高(>=-2%)", lambda s: s["t1_near_hi_act"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_deep_dd10_act") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_deep_dd10_act") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

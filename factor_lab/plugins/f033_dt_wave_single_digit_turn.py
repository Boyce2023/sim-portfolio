#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f033_dt_wave_single_digit_turn.py — F033 (毕老师2014+牧成雪): Post-DT-Wave Single-Digit Clearance Turn."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F033", "name": "跌停潮回落个位数右侧拐点(毕老师2014+牧成雪)", "date": "2026-12-10",
    "hypothesis": "毕老师2014独门大盘择时铁律：T-5至T-2日内曾出现全市场跌停>=10家(跌停潮)，而T-1日跌停家数骤降至个位数(<=9家)视为恐慌出清右侧拐点，检验此时顺势接力的正向增益",
    "expected_dir": "POS", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": [], "factor_cols": ["t1_mkt_dt_cnt", "dt_single_digit_turn", "t1_dt_surge15"],
    "ortho_key": "dt_single_digit_turn", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    daily_dt = out.groupby("date")["is_dt"].sum().sort_index()
    dt_t1 = daily_dt.shift(1).fillna(0)
    prev4_max = daily_dt.shift(2).rolling(4, min_periods=1).max().fillna(0)
    turn = ((dt_t1 <= 9) & (prev4_max >= 10)).astype(float)
    surge = (dt_t1 >= 15).astype(float)
    out["t1_mkt_dt_cnt"] = out["date"].map(dt_t1).fillna(0.0).astype(float)
    out["dt_single_digit_turn"] = out["date"].map(turn).fillna(0.0).astype(float)
    out["t1_dt_surge15"] = out["date"].map(surge).fillna(0.0).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("跌停潮(>=10)后昨回落个位数(<=9)", lambda s: s["dt_single_digit_turn"] >= 1.0),
    ("昨全市场跌停>=15家(仍在跌停潮)", lambda s: s["t1_dt_surge15"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "dt_single_digit_turn") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "dt_single_digit_turn") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

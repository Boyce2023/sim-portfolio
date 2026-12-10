#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f022_consec_2d_long_lower_shadow.py — F022 (玫瑰抓龙头): Consecutive 2-Day Deep Intraday Dip-Recovery Exhaustion."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F022", "name": "连续两日深水大长腿承接脱力反转(玫瑰抓龙头)", "date": "2026-12-10",
    "hypothesis": "玫瑰抓龙头独门避坑：连续两日盘中深跌(<=-3.5%)后强行拉起大长腿(收盘较日低>=+5%)代表主力连续护盘消耗过大，次日承接脱力易突发补跌",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": [], "factor_cols": ["t1_long_leg", "t1_consec2_long_leg"],
    "ortho_key": "t1_long_leg", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    lo = out["low"].astype(float).replace(0.0, np.nan)
    pc = out["pre_close"].astype(float).replace(0.0, np.nan)
    cl = out["close"].astype(float)
    leg = (((lo / pc) - 1.0 <= -0.035) & ((cl / lo) - 1.0 >= 0.05)).fillna(False)
    out["_leg"] = leg
    g2 = out.groupby("code6", sort=False)
    l1 = g2["_leg"].shift(1).fillna(False).astype(bool)
    l2 = g2["_leg"].shift(2).fillna(False).astype(bool)
    out["t1_long_leg"] = l1.astype(float)
    out["t1_consec2_long_leg"] = (l1 & l2).astype(float)
    out.drop(columns=["_leg"], inplace=True)
    return out


GATE1_BUCKETS_10 = [
    ("T-1单日深水大长腿(低<=-3.5%拉>=5%)", lambda s: s["t1_long_leg"] >= 1.0),
    ("T-1与T-2连续两日深水大长腿", lambda s: s["t1_consec2_long_leg"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_long_leg") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_long_leg") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

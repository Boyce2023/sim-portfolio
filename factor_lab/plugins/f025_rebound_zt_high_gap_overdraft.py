#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f025_rebound_zt_high_gap_overdraft.py — F025 (风一样的胖刺猬): Rebound 1st-Board High-Gap (>=+4%) Overdraft."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F025", "name": "断板反包首板次日高开>=4%透支陷阱(胖刺猬)", "date": "2026-12-10",
    "hypothesis": "风一样的胖刺猬独门避坑：前期已多次涨停的活跃老龙断板后做反包首板(streak=1且ret_10d>=20%)，次日若非一字大幅高开>=+4%，获利盘密集砸盘极易见顶",
    "expected_dir": "REV", "time_class": "B_0925竞价(含T日open_ret)", "is_sparse_event": False,
    "extra_sfc_cols": ["ret_10d"], "factor_cols": ["t1_rebound_1b", "rebound_1b_gap4"],
    "ortho_key": "rebound_1b_gap4", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    stk1 = g["streak"].shift(1).fillna(0).astype(int)
    zc2 = g["zt_cnt_20d"].shift(2).fillna(0).astype(int)
    r10 = g["ret_10d"].shift(1).fillna(0.0).astype(float)
    reb = zt1 & (stk1 == 1) & (zc2 >= 1) & (r10 >= 0.20)
    op0 = out["open_ret"].fillna(0.0).astype(float)
    out["t1_rebound_1b"] = reb.astype(float)
    out["rebound_1b_gap4"] = (reb & (op0 >= 0.04) & (op0 < 0.095)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("活跃股反包首板(全开盘)", lambda s: s["t1_rebound_1b"] >= 1.0),
    ("活跃股反包首板+次日高开>=4%", lambda s: s["rebound_1b_gap4"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "rebound_1b_gap4") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "rebound_1b_gap4") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

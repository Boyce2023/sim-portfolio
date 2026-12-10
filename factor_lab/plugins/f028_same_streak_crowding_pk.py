#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f028_same_streak_crowding_pk.py — F028 (九凤盘龙+短狙作手): Same-Streak Tier Multi-Stock PK Crowding."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F028", "name": "同连板身位多强PK内卷拥挤度(九凤盘龙+短狙作手)", "date": "2026-12-10",
    "hypothesis": "九凤盘龙与短狙作手强调同身位接力拥挤度：当昨日全市场与目标股处于完全相同连板高度(streak>=2)的涨停股>=4家时，次日资金分流血拼PK导致晋级率骤降",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": [], "factor_cols": ["t1_same_stk_cnt", "t1_pk_crowd4", "t1_pk_sole"],
    "ortho_key": "t1_pk_crowd4", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    stk1 = g["streak"].shift(1).fillna(0).astype(int)
    tmp = pd.DataFrame({"date": out["date"], "stk1": np.where(zt1, stk1, -1)})
    cnt = tmp.groupby(["date", "stk1"])["stk1"].transform("size")
    cnt = np.where(zt1 & (stk1 >= 1), cnt, 0).astype(float)
    out["t1_same_stk_cnt"] = cnt
    out["t1_pk_crowd4"] = ((stk1 >= 2) & (cnt >= 4)).astype(float)
    out["t1_pk_sole"] = ((stk1 >= 2) & (cnt == 1)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("同身位>=4家内卷PK(>=2板)", lambda s: s["t1_pk_crowd4"] >= 1.0),
    ("同身位唯一独苗(>=2板,cnt=1)", lambda s: s["t1_pk_sole"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    key = "t1_same_stk_cnt"
    arr = _arr(df, dt_col, lu, key)
    hit = (arr >= 50) if strat == "1to2" else (arr >= 4)
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_pk_crowd4") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f029_high_open_intraday_dump_neg.py — F029 (翔宇研股): T-1 High-Open Heavy-Vol Intraday Dump Hangover."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F029", "name": "昨高开低走放量真阴线与前日阴线残留负反馈(翔宇研股)", "date": "2026-12-10",
    "hypothesis": "翔宇研股独门避坑：人气股(近20日涨停>=2)前一日或T-2出现高开>=2%后放量高开低走(intraday_ret<=-3%且换手>=1.5x均换手)留下密集套牢盘，次日接力易遭解套砸盘",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["intraday_ret", "turn_20d_mean"], "factor_cols": ["t1_ho_dump", "t2_ho_dump_before_zt"],
    "ortho_key": "t2_ho_dump_before_zt", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    op = out["open_ret"].fillna(0.0).astype(float)
    ir = out["intraday_ret"].fillna(0.0).astype(float)
    tr = (out["turn_pct"].fillna(0.0).astype(float) / out["turn_20d_mean"].astype(float).replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    dump = (op >= 0.02) & (ir <= -0.03) & (tr >= 1.5)
    out["_dump"] = dump
    g = out.groupby("code6", sort=False)
    d1 = g["_dump"].shift(1).fillna(False).astype(bool)
    d2 = g["_dump"].shift(2).fillna(False).astype(bool)
    d3 = g["_dump"].shift(3).fillna(False).astype(bool)
    zc = g["zt_cnt_20d"].shift(1).fillna(0).astype(int)
    out["t1_ho_dump"] = (d1 & (zc >= 2)).astype(float)
    out["t2_ho_dump_before_zt"] = ((d1 | d2 | d3) & (zc >= 1)).astype(float)
    out.drop(columns=["_dump"], inplace=True)
    return out


GATE1_BUCKETS_10 = [
    ("T-1高开低走放量阴线", lambda s: s["t1_ho_dump"] >= 1.0),
    ("近3日曾现高开低走放量套牢阴线", lambda s: s["t2_ho_dump_before_zt"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t2_ho_dump_before_zt") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t2_ho_dump_before_zt") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

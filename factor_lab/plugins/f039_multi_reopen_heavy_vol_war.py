#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f039_multi_reopen_heavy_vol_war.py — F039 (酒馆老李): Multi-Reopen (>=2) Heavy-Volume Bull/Bear Exhaustion."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F039", "name": "昨多次炸板(>=2次)叠加放量混战耗竭(酒馆老李)", "date": "2026-12-10",
    "hypothesis": "酒馆老李独门避坑：涨停股在T-1盘中反复炸板>=2次且成交额>=1.8倍20日均额，说明多空筹码剧烈混战耗竭，检验作为反向扣分/否决因子的三期效应",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["reopen_cnt", "amt_20d_mean"], "factor_cols": ["t1_multi_reopen_vol", "t1_multi_reopen_hi"],
    "ortho_key": "t1_multi_reopen_vol", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    reo = g["reopen_cnt"].shift(1).fillna(0).astype(float)
    stk = g["streak"].shift(1).fillna(0).astype(int)
    amt = g["amt_yi"].shift(1).fillna(0.0).astype(float)
    am20 = g["amt_20d_mean"].shift(1).astype(float).replace(0.0, np.nan)
    vr = (amt / am20).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    hit = zt1 & (reo >= 2) & (vr >= 1.8)
    out["t1_multi_reopen_vol"] = hit.astype(float)
    out["t1_multi_reopen_hi"] = (hit & (stk >= 2)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("昨多次炸板(>=2)且放量>=1.8x(全梯队)", lambda s: s["t1_multi_reopen_vol"] >= 1.0),
    ("高位(>=2板)多次炸板且放量>=1.8x", lambda s: s["t1_multi_reopen_hi"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_multi_reopen_vol") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_multi_reopen_vol") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f019_margin_leverage_overheat.py — F019: T-1 Margin Buying Crowding & Net Leverage Spike."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F019",
    "name": "昨两融买入占比过热与单日融资净飙升(杠杆拥挤)",
    "date": "2026-12-10",
    "hypothesis": "高连板/高热标的在T-1出现融资买入占成交额>=12%且融资净买入占成交额>=2%(散户杠杆蜂拥追高)时，次日分歧踩踏风险显著放大，检验作为正向或反向因子的全市场与单策略效应",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["rz_amt_share", "rzjme_yi"],
    "factor_cols": ["t1_rz_share", "t1_rz_overheat", "t1_rz_outflow"],
    "ortho_key": "t1_rz_overheat",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    rzs = g["rz_amt_share"].shift(1).fillna(0.0).astype(float)
    rzj = g["rzjme_yi"].shift(1).fillna(0.0).astype(float)
    amt = g["amt_yi"].shift(1).astype(float).replace(0.0, np.nan)
    net_pct = (rzj / amt).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["t1_rz_share"] = rzs
    out["t1_rz_overheat"] = ((rzs >= 0.12) & (net_pct >= 0.02)).astype(float)
    out["t1_rz_outflow"] = (net_pct <= -0.02).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("T-1融资占比>=12%且净买>=2%", lambda s: s["t1_rz_overheat"] >= 1.0),
    ("T-1融资占比>=15%", lambda s: s["t1_rz_share"] >= 0.15),
    ("T-1融资净流出<=-2%", lambda s: s["t1_rz_outflow"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_rz_overheat") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_rz_overheat") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f037_zero_inst_high_price_retail.py — F037 (小宝1105+亿百万实盘): Zero-Institution High-Price/Tiny-Float Board."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F037", "name": "无机构公募背书高价微盘连板淘汰(小宝+亿百万)", "date": "2026-12-10",
    "hypothesis": "小宝1105与亿百万实盘均厌恶无机构审美票：T-1完全无公募持仓(fund_cnt=0)且无龙虎榜机构净买(<=0)，同时股价>=25元或自由流通<=15亿的纯小资金庄股连板易突发流动性崩塌",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["fund_cnt_strict_pit", "top50_pm_cnt", "lhb_inst_net_yi"], "factor_cols": ["t1_no_inst_hi_px", "t1_no_inst_any"],
    "ortho_key": "t1_no_inst_hi_px", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    fc = g["fund_cnt_strict_pit"].shift(1).fillna(0).astype(float)
    pm = g["top50_pm_cnt"].shift(1).fillna(0).astype(float)
    ins = g["lhb_inst_net_yi"].shift(1).fillna(0.0).astype(float)
    cl = g["close"].shift(1).fillna(0.0).astype(float)
    rf = g["real_free_mcap_yi"].shift(1).fillna(99.0).astype(float)
    no_inst = (fc == 0) & (pm == 0) & (ins <= 0.0)
    out["t1_no_inst_any"] = no_inst.astype(float)
    out["t1_no_inst_hi_px"] = (no_inst & ((cl >= 25.0) | (rf <= 15.0))).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("零公募零机构+高价(>=25)或微盘(<=15亿)", lambda s: s["t1_no_inst_hi_px"] >= 1.0),
    ("零公募零机构(全价格)", lambda s: s["t1_no_inst_any"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_no_inst_hi_px") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_no_inst_hi_px") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f023_seal_ratio_expansion_collapse.py — F023 (朱雀路作手+南山游龙): T-1 vs T-2 Seal-Ratio Expansion/Collapse."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F023", "name": "连板封成比扩张vs骤降比值(朱雀路+南山游龙)", "date": "2026-12-10",
    "hypothesis": "朱雀路作手强调连板封成比扩张(>T-2且>=0.03)代表合力增强，南山游龙强调连续封板后封成比骤降(<=T-2的0.35倍)代表承接降温，双向检验封成比变化率",
    "expected_dir": "POS", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["seal_ratio"], "factor_cols": ["t1_seal_expand", "t1_seal_collapse"],
    "ortho_key": "t1_seal_expand", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    sr1 = g["seal_ratio"].shift(1).fillna(0.0).astype(float)
    sr2 = g["seal_ratio"].shift(2).fillna(0.0).astype(float)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    stk1 = g["streak"].shift(1).fillna(0).astype(int)
    out["t1_seal_expand"] = (zt1 & (stk1 >= 2) & (sr1 > sr2 * 1.25) & (sr1 >= 0.05)).astype(float)
    out["t1_seal_collapse"] = (zt1 & (stk1 >= 2) & (sr2 >= 0.05) & (sr1 <= sr2 * 0.35)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("连板封成比扩张(>1.25x且>=0.05)", lambda s: s["t1_seal_expand"] >= 1.0),
    ("连板封成比骤降(<=0.35x)", lambda s: s["t1_seal_collapse"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_seal_expand") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_seal_expand") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f031_high_freq_zt60_memory_gene.py — F031 (板神看盘+七板吃饭): 60-Day High-Frequency Board Memory Gene."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F031", "name": "60日高频涨停活跃基因与午后板豁免(板神+七板吃饭)", "date": "2026-12-10",
    "hypothesis": "板神看盘与七板吃饭强调资金记忆基因：近60日累计涨停>=4次且包含此前独立波段(zt_cnt_60d>streak)的老妖/高辨识度活跃股，市场记忆深、承接强于普通股",
    "expected_dir": "POS", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["zt_cnt_60d", "first_seal_hhmm"], "factor_cols": ["t1_mem_gene4", "t1_pm_seal_mem"],
    "ortho_key": "t1_mem_gene4", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    stk = g["streak"].shift(1).fillna(0).astype(int)
    zc60 = g["zt_cnt_60d"].shift(1).fillna(0).astype(int)
    fsh = g["first_seal_hhmm"].shift(1).fillna(0).astype(float)
    out["t1_mem_gene4"] = (zt1 & (zc60 >= 4) & ((zc60 - stk) >= 1)).astype(float)
    out["t1_pm_seal_mem"] = (zt1 & (stk == 1) & (fsh >= 1300) & (zc60 >= 3)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("60日高频涨停记忆基因(>=4次含前波)", lambda s: s["t1_mem_gene4"] >= 1.0),
    ("午后首板+60日记忆基因(>=3次)", lambda s: s["t1_pm_seal_mem"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_mem_gene4") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_mem_gene4") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

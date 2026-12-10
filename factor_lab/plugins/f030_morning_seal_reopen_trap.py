#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f030_morning_seal_reopen_trap.py — F030 (作手阿意): T-1 Morning Seal (<=11:30) That Reopened Intraday."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F030", "name": "早盘封板后盘中炸板回封承压陷阱(作手阿意)", "date": "2026-12-10",
    "hypothesis": "作手阿意独门避坑：T-1早盘11:30前首封但盘中出现炸板(reopen_cnt>=1)后再回封，说明早盘封单强度不足遭先手砸盘，检验作为反向扣分/否决因子的三期效应",
    "expected_dir": "REV", "time_class": "A_盘前固定(T-1收盘可算)", "is_sparse_event": False,
    "extra_sfc_cols": ["first_seal_hhmm", "reopen_cnt"], "factor_cols": ["t1_am_seal_reopen", "t1_am_seal_reopen_hi"],
    "ortho_key": "t1_am_seal_reopen", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    fsh = g["first_seal_hhmm"].shift(1).fillna(9999).astype(float)
    reo = g["reopen_cnt"].shift(1).fillna(0).astype(float)
    stk = g["streak"].shift(1).fillna(0).astype(int)
    hit = zt1 & (fsh > 900) & (fsh <= 1130) & (reo >= 1)
    out["t1_am_seal_reopen"] = hit.astype(float)
    out["t1_am_seal_reopen_hi"] = (hit & (stk >= 2)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("早盘封板盘中炸板回封(全梯队)", lambda s: s["t1_am_seal_reopen"] >= 1.0),
    ("高连板(>=2)早盘封板炸板回封", lambda s: s["t1_am_seal_reopen_hi"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_am_seal_reopen") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_am_seal_reopen") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

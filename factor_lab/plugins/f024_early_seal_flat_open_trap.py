#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f024_early_seal_flat_open_trap.py — F024 (主升龙头空空龙): T-1 Early Clean Seal (<=09:40, 0 Reopen) + Weak/Flat T Open."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F024", "name": "昨09:40前零炸板秒板今平低开塌陷(主升龙头空空龙)", "date": "2026-12-10",
    "hypothesis": "主升龙头空空龙独门避坑：昨09:40前秒板且全天零炸板的高预期强板，今早竞价反常平开或低开(open_ret<=+1.5%)说明场外资金不买账、预期塌陷，检验反向否决/扣分效应",
    "expected_dir": "REV", "time_class": "B_0925竞价(含T日open_ret)", "is_sparse_event": False,
    "extra_sfc_cols": ["first_seal_hhmm", "reopen_cnt"], "factor_cols": ["t1_early_clean", "early_seal_flat_open"],
    "ortho_key": "early_seal_flat_open", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    zt1 = g["is_zt"].shift(1).fillna(False).astype(bool)
    fsh = g["first_seal_hhmm"].shift(1).fillna(9999).astype(float)
    reo = g["reopen_cnt"].shift(1).fillna(9).astype(float)
    ec = zt1 & (fsh > 900) & (fsh <= 940) & (reo == 0)
    op0 = out["open_ret"].fillna(0.0).astype(float)
    out["t1_early_clean"] = ec.astype(float)
    out["early_seal_flat_open"] = (ec & (op0 <= 0.015) & (op0 >= -0.06)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("昨09:40前零炸板秒板(全开盘)", lambda s: s["t1_early_clean"] >= 1.0),
    ("昨秒板+今反常平低开(<=+1.5%)", lambda s: s["early_seal_flat_open"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "early_seal_flat_open") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "early_seal_flat_open") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

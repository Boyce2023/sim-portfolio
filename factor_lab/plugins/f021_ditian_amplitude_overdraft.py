#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f021_ditian_amplitude_overdraft.py — F021 (候猎寻龙+米开朗基瑞): T-1 Ground-to-Ceiling / Extreme Intraday Amplitude Overdraft."""
from __future__ import annotations
from typing import Any
import numpy as np, pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F021", "name": "昨地天板与巨幅日内振幅透支次日弱开(候猎+米开朗基瑞)", "date": "2026-12-10",
    "hypothesis": "候猎寻龙与米开朗基瑞独门避坑：T-1出现地天板或巨幅低开深水拉涨停(日内振幅>=14%或低开<=-4%且日内拉升>=10%)透支买盘动能，次日尤其弱开(<+2%)极易反杀",
    "expected_dir": "REV", "time_class": "B_0925竞价(含T日open_ret)", "is_sparse_event": False,
    "extra_sfc_cols": ["intraday_ret"], "factor_cols": ["t1_amp_hi", "t1_ditian_weak_open"],
    "ortho_key": "t1_amp_hi", "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    out = sfc.reset_index(drop=True).copy()
    g = out.groupby("code6", sort=False)
    hi_t1 = g["high"].shift(1).astype(float)
    lo_t1 = g["low"].shift(1).astype(float).replace(0.0, np.nan)
    op_t1 = g["open_ret"].shift(1).fillna(0.0).astype(float)
    in_t1 = g["intraday_ret"].shift(1).fillna(0.0).astype(float)
    amp = ((hi_t1 / lo_t1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ditian = ((amp >= 0.14) | ((op_t1 <= -0.04) & (in_t1 >= 0.10)))
    op_t0 = out["open_ret"].fillna(0.0).astype(float)
    out["t1_amp_hi"] = ditian.astype(float)
    out["t1_ditian_weak_open"] = (ditian & (op_t0 < 0.02)).astype(float)
    return out


GATE1_BUCKETS_10 = [
    ("T-1巨振幅/地天板透支(amp>=14%)", lambda s: s["t1_amp_hi"] >= 1.0),
    ("T-1巨振幅且今早弱开(<+2%)", lambda s: s["t1_ditian_weak_open"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(df[dt_col].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_amp_hi") >= 1.0
    if strat == "1to2":
        return [("POS_+15", np.where(hit, 15.0, 0.0)), ("POS_+30", np.where(hit, 30.0, 0.0)), ("POS_+45", np.where(hit, 45.0, 0.0)),
                ("REV_-15", np.where(hit, -15.0, 0.0)), ("REV_-30", np.where(hit, -30.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]
    return [("POS_+4", np.where(hit, 4.0, 0.0)), ("POS_+8", np.where(hit, 8.0, 0.0)), ("POS_+12", np.where(hit, 12.0, 0.0)),
            ("REV_-4", np.where(hit, -4.0, 0.0)), ("REV_-8", np.where(hit, -8.0, 0.0)), ("REV_-12", np.where(hit, -12.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_amp_hi") >= 1.0
    return [("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)), ("POS_+9", np.where(hit, 9.0, 0.0)),
            ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)), ("REV_-9", np.where(hit, -9.0, 0.0)), ("REV_VETO", np.where(hit, -999.0, 0.0))]

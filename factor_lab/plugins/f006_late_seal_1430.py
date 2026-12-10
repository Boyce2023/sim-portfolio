#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f006_late_seal_1430.py — Factor F006: T-1 Late-Day Sneaky/Forced ZT Seal (>=14:30 / >=14:00 & Reopen) (延边刺客)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F006",
    "name": "T-1尾盘14:30后偷袭封板/烂板晚封",
    "date": "2026-12-10",
    "hypothesis": "前一日14:30后才勉强偷袭封板(含14:00后伴随开板回封)的个股筹码未经充分日内承接检验、主买决心弱，次日晋级易被砸盘兑现，检验其作负向扣分/否决因子的有效性",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["first_seal_hhmm", "reopen_cnt"],
    "factor_cols": [
        "t1_late_seal_1430",
        "t1_late_seal_1400",
        "t1_late_reopen",
        "t1_reopen_ge2_1330",
        "t1_seal_hhmm_or0",
    ],
    "ortho_key": "t1_late_seal_1430",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 late-seal & reopen features mapped onto buy-day row j."""
    sfc = sfc.reset_index(drop=True)
    n_all = len(sfc)
    c6 = sfc["code6"].to_numpy()
    same = np.zeros(n_all, dtype=bool)
    same[1:] = (c6[1:] == c6[:-1])

    zt_t = sfc["is_zt"].fillna(False).to_numpy(bool)
    hhmm_raw = pd.to_numeric(sfc["first_seal_hhmm"], errors="coerce").to_numpy(float)
    reop_raw = pd.to_numeric(sfc["reopen_cnt"], errors="coerce").fillna(0.0).to_numpy(float)

    t1_zt = np.where(same, np.roll(zt_t, 1), False)
    t1_hh = np.where(same, np.roll(hhmm_raw, 1), np.nan)
    t1_ro = np.where(same, np.roll(reop_raw, 1), 0.0)

    valid_hh = (~t1_zt) | np.isfinite(t1_hh)
    l1430 = np.where(same & valid_hh, (t1_zt & (t1_hh >= 1430)).astype(float), np.nan)
    l1400 = np.where(same & valid_hh, (t1_zt & (t1_hh >= 1400)).astype(float), np.nan)
    l_reop = np.where(same & valid_hh, (t1_zt & (t1_hh >= 1400) & (t1_ro >= 1)).astype(float), np.nan)
    l_ro2 = np.where(same & valid_hh, (t1_zt & (t1_hh >= 1330) & (t1_ro >= 2)).astype(float), np.nan)
    hh_or0 = np.where(same & valid_hh, np.where(t1_zt, t1_hh, 0.0), np.nan)

    out = sfc.copy()
    out["t1_late_seal_1430"] = l1430
    out["t1_late_seal_1400"] = l1400
    out["t1_late_reopen"] = l_reop
    out["t1_reopen_ge2_1330"] = l_ro2
    out["t1_seal_hhmm_or0"] = hh_or0
    return out


GATE1_BUCKETS_10 = [
    ("T-1尾盘偷袭封板(>=1430)", lambda s: s["t1_late_seal_1430"] >= 1.0),
    ("T-1午后晚封(1400-1429)", lambda s: (s["t1_late_seal_1400"] >= 1.0) & (s["t1_late_seal_1430"] < 1.0)),
    ("T-1下午晚封全集(>=1400)", lambda s: s["t1_late_seal_1400"] >= 1.0),
    ("T-1晚封且烂板(>=1400且reopen>=1)", lambda s: s["t1_late_reopen"] >= 1.0),
    ("T-1非早封多次烂板(>=1330且reopen>=2)", lambda s: s["t1_reopen_ge2_1330"] >= 1.0),
    ("T-1早盘强封对照(0925-1000)", lambda s: (s["t1_seal_hhmm_or0"] >= 925) & (s["t1_seal_hhmm_or0"] < 1000)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "t1_late_seal_1430") >= 1.0
    if strat == "1to2":
        return [
            ("POS_+10", np.where(hit, 10.0, 0.0)), ("POS_+25", np.where(hit, 25.0, 0.0)),
            ("REV_-10", np.where(hit, -10.0, 0.0)), ("REV_-25", np.where(hit, -25.0, 0.0)),
            ("REV_VETO", np.where(hit, -999.0, 0.0)),
        ]
    return [
        ("POS_+5", np.where(hit, 5.0, 0.0)), ("POS_+15", np.where(hit, 15.0, 0.0)),
        ("REV_-5", np.where(hit, -5.0, 0.0)), ("REV_-15", np.where(hit, -15.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "t1_late_seal_1430") >= 1.0
    return [
        ("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)),
        ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]

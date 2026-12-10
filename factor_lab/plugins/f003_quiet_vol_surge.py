#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f003_quiet_vol_surge.py — Standardized Factor Plugin F003: Quiet-Base Sudden Volume-Surge Up-Day (Non-ZT) Before Board 1."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F003",
    "name": "首板前长期缩量突放量上涨未涨停(张家界试盘阳)",
    "date": "2026-12-10",
    "hypothesis": "长期缩量横盘低位股在首板前一天突然出现2倍以上放量上涨但未涨停(先手试盘吸筹)，次日直接涨停启动，检验能否作为正/反向因子纳入现役S4.4各策略打分表",
    "expected_dir": "POS",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["dist_ma60"],
    "factor_cols": ["d0_vr10", "d0_quiet_surge", "d0_quiet_surge_low"],
    "ortho_key": "d0_quiet_surge",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 computation of D0 (day before Board 1) quiet-base volume surge up-day."""
    sfc = sfc.reset_index(drop=True)
    n_all = len(sfc)
    d0_vr10 = np.full(n_all, np.nan, dtype=float)
    d0_qs = np.zeros(n_all, dtype=float)
    d0_qs_low = np.zeros(n_all, dtype=float)

    for _, g in sfc.groupby("code6", sort=False):
        idx = g.index.to_numpy()
        n = len(idx)
        if n < 22:
            continue
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        dma60 = g["dist_ma60"].fillna(0.0).to_numpy(float)
        cs_amt = np.concatenate([[0.0], np.cumsum(amt)])
        cs_zt = np.concatenate([[0], np.cumsum(is_zt.astype(int))])
        for j in range(21, n):
            s = j - 1
            k = int(stk[s]) if (is_zt[s] and stk[s] >= 1) else 1
            d0 = s - k
            if d0 < 20:
                continue
            ma10_pre = (cs_amt[d0] - cs_amt[d0 - 10]) / 10.0
            ma20_pre = (cs_amt[d0] - cs_amt[d0 - 20]) / 20.0
            if ma10_pre <= 0.05 or ma20_pre <= 0.05:
                continue
            vr = amt[d0] / ma10_pre
            d0_vr10[idx[j]] = vr
            zt_pre10 = int(cs_zt[d0] - cs_zt[d0 - 10])
            quiet10 = (float(np.max(amt[d0 - 10:d0])) < 1.8 * ma20_pre)
            is_qs = (not is_zt[d0]) and (ret[d0] >= 0.015) and (vr >= 2.0) and (zt_pre10 == 0) and quiet10
            if is_qs:
                d0_qs[idx[j]] = 1.0
                if dma60[d0] < 0.0:
                    d0_qs_low[idx[j]] = 1.0
    out = sfc.copy()
    out["d0_vr10"] = d0_vr10
    out["d0_quiet_surge"] = d0_qs
    out["d0_quiet_surge_low"] = d0_qs_low
    return out


GATE1_BUCKETS_10 = [
    ("D0静默突放量阳(vr>=2x,涨>=1.5%)", lambda s: s["d0_quiet_surge"] >= 1.0),
    ("D0低位MA60下静默突放量阳", lambda s: s["d0_quiet_surge_low"] >= 1.0),
    ("D0强突放量阳(vr>=3x且静默)", lambda s: (s["d0_quiet_surge"] >= 1.0) & (s["d0_vr10"] >= 3.0)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "d0_quiet_surge") >= 1.0
    if strat == "1to2":
        return [
            ("POS_+15", np.where(hit, 15.0, 0.0)),
            ("POS_+30", np.where(hit, 30.0, 0.0)),
            ("POS_+45(抵消d0扣分)", np.where(hit, 45.0, 0.0)),
            ("REV_-15", np.where(hit, -15.0, 0.0)),
            ("REV_VETO", np.where(hit, -999.0, 0.0)),
        ]
    return [
        ("POS_+5", np.where(hit, 5.0, 0.0)),
        ("POS_+10", np.where(hit, 10.0, 0.0)),
        ("REV_-5", np.where(hit, -5.0, 0.0)),
        ("REV_-10", np.where(hit, -10.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "d0_quiet_surge") >= 1.0
    return [
        ("POS_+3", np.where(hit, 3.0, 0.0)),
        ("POS_+5", np.where(hit, 5.0, 0.0)),
        ("POS_+8", np.where(hit, 8.0, 0.0)),
        ("REV_-3", np.where(hit, -3.0, 0.0)),
        ("REV_-5", np.where(hit, -5.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]

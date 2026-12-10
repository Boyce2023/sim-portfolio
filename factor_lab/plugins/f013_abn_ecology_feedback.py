#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f013_abn_ecology_feedback.py — Standardized Factor Plugin F013: Rolling 5D High-Board / 10d100% ABN Negative Feedback Ecology Switch."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F013",
    "name": "近5日高标与异动次日反馈生态开关(候猎寻龙/庄哥说股)",
    "date": "2026-12-10",
    "hypothesis": "候猎寻龙/庄哥说股规则：前5个交易日(截至T-1收盘)市场4板及以上高标或10日100%异动股次日平均收益<=-2.5%或大面率(<= -5%或跌停)>=50%时，高位接力负反馈生态极差，高标接力(3进4/4进5/2进3)应降分或空仓回避。",
    "expected_dir": "REV",
    "time_class": "A_盘前固定(T-1收盘可算)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["ret_10d"],
    "factor_cols": [
        "abn_5d_avg_ret",
        "abn_5d_loss5_rate",
        "abn_5d_n",
        "abn_neg_eco",
        "abn_neg_mild",
    ],
    "ortho_key": "abn_neg_eco",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 market-level rolling 5D high-board/abn next-day feedback."""
    sfc = sfc.reset_index(drop=True)
    dts = sorted(sfc["date"].astype(str).str[:10].unique().tolist())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}

    # Identify stocks on t that were streak>=4 or ret_10d>=1.0 on consecutive prior trading day t-1
    dt_s = sfc["date"].astype(str).str[:10]
    prev_dt = sfc.groupby("code6", sort=False)["date"].shift(1).astype(str).str[:10]
    prev_stk = sfc.groupby("code6", sort=False)["streak"].shift(1).fillna(0).to_numpy(int)
    prev_r10 = sfc.groupby("code6", sort=False)["ret_10d"].shift(1).fillna(0.0).to_numpy(float)
    prev_st = sfc.groupby("code6", sort=False)["is_st"].shift(1).fillna(True).to_numpy(bool)
    prev_ld = sfc.groupby("code6", sort=False)["listed_days"].shift(1).fillna(0).to_numpy(int)
    consec = (prev_dt.to_numpy() == dt_s.map(d2prev).fillna("").to_numpy())
    cur_ok = (~sfc["is_st"].fillna(False).to_numpy(bool)) & (sfc["amt_yi"].fillna(0.0).to_numpy(float) > 0)

    qual = consec & cur_ok & (~prev_st) & (prev_ld > 20) & ((prev_stk >= 4) | (prev_r10 >= 1.0))
    ret_arr = sfc["ret"].fillna(0.0).to_numpy(float)
    loss5_arr = ((ret_arr <= -0.05) | sfc["is_dt"].fillna(False).to_numpy(bool)).astype(float)

    q_df = pd.DataFrame({
        "date": dt_s.to_numpy()[qual],
        "ret": ret_arr[qual],
        "loss5": loss5_arr[qual],
    })
    d_agg = (
        q_df.groupby("date", sort=False)
        .agg(n=("ret", "count"), sum_ret=("ret", "sum"), sum_l5=("loss5", "sum"))
        .reindex(dts, fill_value=0.0)
    )

    r5_n = d_agg["n"].rolling(5, min_periods=1).sum()
    r5_avg = d_agg["sum_ret"].rolling(5, min_periods=1).sum() / r5_n.replace(0.0, np.nan)
    r5_l5 = d_agg["sum_l5"].rolling(5, min_periods=1).sum() / r5_n.replace(0.0, np.nan)

    # Shift(1) so buy date T0 only sees feedback settled strictly up to T-1 close
    t1_n = r5_n.shift(1).fillna(0.0)
    t1_avg = r5_avg.shift(1).fillna(0.0)
    t1_l5 = r5_l5.shift(1).fillna(0.0)
    t1_neg = ((t1_n >= 3.0) & ((t1_avg <= -0.025) | (t1_l5 >= 0.50))).astype(float)
    t1_mild = ((t1_n >= 3.0) & ((t1_avg <= -0.010) | (t1_l5 >= 0.40))).astype(float)

    out = sfc.copy()
    out["abn_5d_avg_ret"] = dt_s.map(t1_avg.to_dict()).fillna(0.0).to_numpy(float)
    out["abn_5d_loss5_rate"] = dt_s.map(t1_l5.to_dict()).fillna(0.0).to_numpy(float)
    out["abn_5d_n"] = dt_s.map(t1_n.to_dict()).fillna(0.0).to_numpy(float)
    out["abn_neg_eco"] = dt_s.map(t1_neg.to_dict()).fillna(0.0).to_numpy(float)
    out["abn_neg_mild"] = dt_s.map(t1_mild.to_dict()).fillna(0.0).to_numpy(float)
    return out


GATE1_BUCKETS_10 = [
    ("强负反馈生态(近5日高标均跌<=-2.5%或大面>=50%)", lambda s: s["abn_neg_eco"] >= 1.0),
    ("温和负反馈(近5日高标均跌<=-1%或大面>=40%)", lambda s: s["abn_neg_mild"] >= 1.0),
    ("强负反馈大面率>=50%", lambda s: (s["abn_5d_n"] >= 3.0) & (s["abn_5d_loss5_rate"] >= 0.50)),
    ("正反馈生态(近5日高标均涨>=+2%且大面<30%)", lambda s: (s["abn_5d_n"] >= 3.0) & (s["abn_5d_avg_ret"] >= 0.02) & (s["abn_5d_loss5_rate"] < 0.30)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "abn_neg_eco") >= 1.0
    if strat == "1to2":
        return [
            ("REV_-10", np.where(hit, -10.0, 0.0)),
            ("REV_-20", np.where(hit, -20.0, 0.0)),
            ("REV_-40", np.where(hit, -40.0, 0.0)),
            ("REV_VETO", np.where(hit, -999.0, 0.0)),
            ("POS_+10", np.where(hit, 10.0, 0.0)),
            ("POS_+20", np.where(hit, 20.0, 0.0)),
        ]
    return [
        ("REV_-5", np.where(hit, -5.0, 0.0)),
        ("REV_-10", np.where(hit, -10.0, 0.0)),
        ("REV_-20", np.where(hit, -20.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
        ("POS_+5", np.where(hit, 5.0, 0.0)),
        ("POS_+10", np.where(hit, 10.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, "dt", lu, "abn_neg_eco") >= 1.0
    return [
        ("REV_-3", np.where(hit, -3.0, 0.0)),
        ("REV_-5", np.where(hit, -5.0, 0.0)),
        ("REV_-10", np.where(hit, -10.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
        ("POS_+3", np.where(hit, 3.0, 0.0)),
        ("POS_+5", np.where(hit, 5.0, 0.0)),
    ]

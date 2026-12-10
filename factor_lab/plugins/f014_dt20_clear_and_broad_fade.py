#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f014_dt20_clear_and_broad_fade.py — Standardized Factor Plugin F014: DT>=20 Clearing Turn & Non-Crash Broad Rebound Fade."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

IDX_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/s44_index_klines_cache.json")

FACTOR_META: dict[str, Any] = {
    "fid": "F014",
    "name": "跌停>=20出清转折与无大跌普反次日高开衰减(南山游龙)",
    "date": "2026-12-10",
    "hypothesis": "南山游龙市场节奏信号：1) T-2或T-1非ST跌停>=20家且T0 09:25开盘跌停<=0.5*T-1跌停(或T-1跌停<0.5*T-2跌停)，老周期恐慌出清拐点，接力胜率与溢价提升；2) T-1未大跌(60日回撤>-6%)却普反(非北交所上涨>=78%)，次日预期分歧，追高开应衰减。",
    "expected_dir": "MIXED",
    "time_class": "B_0925竞价(T-1市场宽度+T0开盘跌停可得)",
    "is_sparse_event": False,
    "extra_sfc_cols": [],
    "factor_cols": [
        "dt20_clearing_turn",
        "dt20_turn_open",
        "broad_rebound_fade",
        "broad_fade_high_open",
        "broad_rebound_fade_sha",
    ],
    "ortho_key": "dt20_clearing_turn",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def _load_idx_dd60(key: str) -> pd.Series:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))[key]
    s = pd.Series(
        {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()},
        dtype=float,
    ).sort_index()
    return s / s.rolling(60, min_periods=20).max() - 1.0


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal market-breadth regime signals up to T-1 close + T0 09:25 open limit-downs."""
    sfc = sfc.reset_index(drop=True)
    dt_s = sfc["date"].astype(str).str[:10]
    dts = sorted(dt_s.unique().tolist())

    nonst = (~sfc["is_st"].fillna(False)) & (sfc["listed_days"].fillna(0) > 20) & (sfc["amt_yi"].fillna(0.0) > 0)
    mkt_arr = sfc["mkt"].astype(str)
    op_r = sfc["open_ret"].fillna(0.0)
    open_dt_mask = nonst & (
        (mkt_arr.isin(("SH10", "SZ10")) & (op_r <= -0.095))
        | ((mkt_arr == "20cm") & (op_r <= -0.195))
    )
    close_dt_mask = nonst & sfc["is_dt"].fillna(False)
    up_mask = nonst & (sfc["ret"].fillna(0.0) > 0.0)

    tmp = pd.DataFrame({
        "date": dt_s,
        "nonst": nonst.astype(float),
        "close_dt": close_dt_mask.astype(float),
        "open_dt": open_dt_mask.astype(float),
        "up": up_mask.astype(float),
    })
    daily = tmp.groupby("date", sort=False).sum().reindex(dts, fill_value=0.0)
    up_ratio = daily["up"] / daily["nonst"].replace(0.0, np.nan)

    dt_t1 = daily["close_dt"].shift(1).fillna(0.0)
    dt_t2 = daily["close_dt"].shift(2).fillna(0.0)
    odt_t0 = daily["open_dt"].fillna(0.0)

    turn_open = ((dt_t1 >= 20.0) & (odt_t0 <= 0.5 * dt_t1)).astype(float)
    turn_lag = ((dt_t2 >= 20.0) & (dt_t1 < 0.5 * dt_t2)).astype(float)
    clearing_turn = (((dt_t2 >= 20.0) | (dt_t1 >= 20.0)) & ((odt_t0 <= 0.5 * dt_t1) | ((dt_t2 >= 20.0) & (dt_t1 < 0.5 * dt_t2)))).astype(float)

    # Non-crash broad rebound on T-1
    dd60_c300 = _load_idx_dd60("sh000300").reindex(dts).shift(1).fillna(-1.0)
    dd60_sha = _load_idx_dd60("sh000002").reindex(dts).shift(1).fillna(-1.0)
    up_t1 = up_ratio.shift(1).fillna(0.0)
    broad_fade_c300 = ((up_t1 >= 0.78) & (dd60_c300 > -0.06)).astype(float)
    broad_fade_sha = ((up_t1 >= 0.78) & (dd60_sha > -0.06)).astype(float)

    out = sfc.copy()
    out["dt20_clearing_turn"] = dt_s.map(clearing_turn.to_dict()).fillna(0.0).to_numpy(float)
    out["dt20_turn_open"] = dt_s.map(turn_open.to_dict()).fillna(0.0).to_numpy(float)
    bf_arr = dt_s.map(broad_fade_c300.to_dict()).fillna(0.0).to_numpy(float)
    out["broad_rebound_fade"] = bf_arr
    out["broad_fade_high_open"] = ((bf_arr >= 1.0) & (op_r.to_numpy(float) >= 0.03)).astype(float)
    out["broad_rebound_fade_sha"] = dt_s.map(broad_fade_sha.to_dict()).fillna(0.0).to_numpy(float)
    return out


GATE1_BUCKETS_10 = [
    ("跌停>=20出清拐点(T-2/T-1>=20且跌停腰斩)", lambda s: s["dt20_clearing_turn"] >= 1.0),
    ("T-1跌停>=20且T0开盘跌停腰斩", lambda s: s["dt20_turn_open"] >= 1.0),
    ("无大跌普反次日(T-1涨>=78%且300回撤>-6%)", lambda s: s["broad_rebound_fade"] >= 1.0),
    ("无大跌普反次日追高开(T0开盘>=3%)", lambda s: s["broad_fade_high_open"] >= 1.0),
    ("无大跌普反次日(上证A指回撤>-6%)", lambda s: s["broad_rebound_fade_sha"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    ct = _arr(df, dt_col, lu, "dt20_clearing_turn") >= 1.0
    if strat == "1to2":
        return [
            ("POS_+10", np.where(ct, 10.0, 0.0)),
            ("POS_+20", np.where(ct, 20.0, 0.0)),
            ("POS_+35", np.where(ct, 35.0, 0.0)),
            ("REV_-10", np.where(ct, -10.0, 0.0)),
            ("REV_-20", np.where(ct, -20.0, 0.0)),
            ("REV_VETO", np.where(ct, -999.0, 0.0)),
        ]
    return [
        ("POS_+5", np.where(ct, 5.0, 0.0)),
        ("POS_+10", np.where(ct, 10.0, 0.0)),
        ("POS_+20", np.where(ct, 20.0, 0.0)),
        ("REV_-5", np.where(ct, -5.0, 0.0)),
        ("REV_-10", np.where(ct, -10.0, 0.0)),
        ("REV_VETO", np.where(ct, -999.0, 0.0)),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    ct = _arr(df, "dt", lu, "dt20_clearing_turn") >= 1.0
    return [
        ("POS_+3", np.where(ct, 3.0, 0.0)),
        ("POS_+5", np.where(ct, 5.0, 0.0)),
        ("POS_+8", np.where(ct, 8.0, 0.0)),
        ("REV_-3", np.where(ct, -3.0, 0.0)),
        ("REV_-5", np.where(ct, -5.0, 0.0)),
        ("REV_VETO", np.where(ct, -999.0, 0.0)),
    ]

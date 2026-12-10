#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f007_index_resonance_matrix.py — Factor F007: T-1 Stock-vs-CSI300 x T0 09:25 Index Open Matrix (杭城小七哥)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CSI300_OHLC = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/factor_lab/cache_sh000300_ohlc.json")

FACTOR_META: dict[str, Any] = {
    "fid": "F007",
    "name": "T-1逆指数/共振指数 x T0 09:25大盘高开背离矩阵",
    "date": "2026-12-10",
    "hypothesis": "1)T-1逆指数大涨(idx<=-0.5%)而T0 09:25大盘高开反弹(>=+0.3%)时逆指数抱团股预期落空；2)T-1顺指数共振大涨(idx>=+0.5%)且T0大盘高开修复却自身低开杀跌(open_ret<-1%)为典型背叛弱股；检验该负向矩阵能否作减分/否决因子",
    "expected_dir": "REV",
    "time_class": "B_0925竞价(T-1收盘+T0 09:25开盘可得)",
    "is_sparse_event": False,
    "extra_sfc_cols": [],
    "factor_cols": [
        "t1_idx_ret",
        "t0_idx_open_ret",
        "f007_anti_idx_trapped",
        "f007_idx_res_betray",
        "f007_idx_res_confirm",
        "f007_bad_matrix",
    ],
    "ortho_key": "f007_bad_matrix",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly PIT T-1 CSI300 close return & T0 09:25 CSI300 open return matrix."""
    sfc = sfc.reset_index(drop=True)
    n_all = len(sfc)
    dts = sfc["date"].to_numpy()
    c6 = sfc["code6"].to_numpy()
    max_dt = str(dts.max()) if n_all else "2099-12-31"

    raw = json.loads(CSI300_OHLC.read_text(encoding="utf-8"))
    odts = sorted(d for d in raw.keys() if d <= max_dt)
    idx_ret_mp: dict[str, float] = {}
    idx_open_mp: dict[str, float] = {}
    for i in range(1, len(odts)):
        d, dp = odts[i], odts[i - 1]
        pc = float(raw[dp]["close"])
        if pc > 0.0:
            idx_ret_mp[d] = float(raw[d]["close"]) / pc - 1.0
            idx_open_mp[d] = float(raw[d]["open"]) / pc - 1.0

    same = np.zeros(n_all, dtype=bool)
    same[1:] = (c6[1:] == c6[:-1])
    dt_t1 = np.where(same, np.roll(dts, 1), "")
    ret_t1 = np.where(same, np.roll(sfc["ret"].fillna(0.0).to_numpy(float), 1), np.nan)
    op_t0 = sfc["open_ret"].fillna(np.nan).to_numpy(float)

    t1_idx_r = np.array([idx_ret_mp.get(str(d), np.nan) for d in dt_t1], dtype=float)
    t0_idx_or = np.array([idx_open_mp.get(str(d), np.nan) for d in dts], dtype=float)

    anti_trap = (same & (ret_t1 >= 0.05) & (t1_idx_r <= -0.005) & (t0_idx_or >= 0.003)).astype(float)
    res_betray = (same & (ret_t1 >= 0.05) & (t1_idx_r >= 0.005) & (t0_idx_or >= 0.003) & (op_t0 < -0.01)).astype(float)
    res_conf = (same & (ret_t1 >= 0.05) & (t1_idx_r >= 0.005) & (t0_idx_or >= 0.003) & (op_t0 >= 0.01)).astype(float)
    bad_mat = np.where((anti_trap >= 1.0) | (res_betray >= 1.0), 1.0, 0.0)

    valid = same & np.isfinite(t1_idx_r) & np.isfinite(t0_idx_or)
    out = sfc.copy()
    out["t1_idx_ret"] = np.where(valid, t1_idx_r, np.nan)
    out["t0_idx_open_ret"] = np.where(valid, t0_idx_or, np.nan)
    out["f007_anti_idx_trapped"] = np.where(valid, anti_trap, np.nan)
    out["f007_idx_res_betray"] = np.where(valid, res_betray, np.nan)
    out["f007_idx_res_confirm"] = np.where(valid, res_conf, np.nan)
    out["f007_bad_matrix"] = np.where(valid, bad_mat, np.nan)
    return out


GATE1_BUCKETS_10 = [
    ("逆指数抱团被大盘高开反抽(anti_trapped)", lambda s: s["f007_anti_idx_trapped"] >= 1.0),
    ("顺指数共振次日大盘高开却杀跌(res_betray)", lambda s: s["f007_idx_res_betray"] >= 1.0),
    ("小七哥负向双杀矩阵(trapped或betray)", lambda s: s["f007_bad_matrix"] >= 1.0),
    ("顺指数共振+T0双高开确认(res_confirm)", lambda s: s["f007_idx_res_confirm"] >= 1.0),
    ("T-1逆指数大涨+T0大盘续跌(<= -0.3%)", lambda s: (s["t1_idx_ret"] <= -0.005) & (s["t0_idx_open_ret"] <= -0.003)),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    hit = _arr(df, dt_col, lu, "f007_bad_matrix") >= 1.0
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
    hit = _arr(df, "dt", lu, "f007_bad_matrix") >= 1.0
    return [
        ("POS_+3", np.where(hit, 3.0, 0.0)), ("POS_+6", np.where(hit, 6.0, 0.0)),
        ("REV_-3", np.where(hit, -3.0, 0.0)), ("REV_-6", np.where(hit, -6.0, 0.0)),
        ("REV_VETO", np.where(hit, -999.0, 0.0)),
    ]

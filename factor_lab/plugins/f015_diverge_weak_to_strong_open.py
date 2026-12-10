#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""f015_diverge_weak_to_strong_open.py — Standardized Factor Plugin F015: T-1 Divergence + T0 0..3.5% Weak-to-Strong Open vs >6% Overheat."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTOR_META: dict[str, Any] = {
    "fid": "F015",
    "name": "T-1分歧后T0温和弱转强[0%,+3.5%]与一致高开(>6%)分化",
    "date": "2026-12-10",
    "hypothesis": "淘股吧18,313条KOL观点审计唯一四季度全正setup(weak_to_strong)及唯一正收益开盘桶(0%~+3%)：个股T-1充分分歧换手/炸板/放量后，次日09:25小幅红开[0%,+3.5%]完成弱转强承接最有效；若直接过热高开>+6%则一致透支接盘应扣分。",
    "expected_dir": "POS",
    "time_class": "B_0925竞价(T-1分歧+T0开盘可得)",
    "is_sparse_event": False,
    "extra_sfc_cols": ["reopen_cnt", "intraday_ret", "amt_20d_mean"],
    "factor_cols": [
        "t1_diverge",
        "div_wts_open",
        "div_overheat_gt6",
        "div_open_bucket",
    ],
    "ortho_key": "div_wts_open",
    "ortho_event_fn": lambda x: np.isfinite(x) & (x >= 1.0),
}


def compute_sfc_factor(sfc: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal T-1 divergence + T0 09:25 open_ret bucket."""
    sfc = sfc.reset_index(drop=True)
    reopen = sfc["reopen_cnt"].fillna(0).to_numpy(float)
    turn = sfc["turn_pct"].fillna(0.0).to_numpy(float)
    is_zt = sfc["is_zt"].fillna(False).to_numpy(bool)
    zt20 = sfc["zt_cnt_20d"].fillna(0).to_numpy(int)
    iret = sfc["intraday_ret"].fillna(0.0).to_numpy(float)
    amt = sfc["amt_yi"].fillna(0.0).to_numpy(float)
    amt20 = sfc["amt_20d_mean"].fillna(0.0).to_numpy(float)

    div_raw = (
        (reopen >= 1.0)
        | (turn >= 18.0)
        | ((~is_zt) & (zt20 >= 2) & (iret < 0.02))
        | ((amt20 > 0.0) & (amt >= 1.8 * amt20))
    ).astype(float)

    tmp = pd.DataFrame({"code6": sfc["code6"], "div_raw": div_raw})
    t1_div = tmp.groupby("code6", sort=False)["div_raw"].shift(1).fillna(0.0).to_numpy(float)

    op_r = sfc["open_ret"].fillna(0.0).to_numpy(float)
    wts = ((t1_div >= 1.0) & (op_r >= 0.0) & (op_r <= 0.035)).astype(float)
    over6 = ((t1_div >= 1.0) & (op_r > 0.06)).astype(float)

    bkt = np.zeros(len(sfc), dtype=float)
    m_div = t1_div >= 1.0
    bkt[m_div & (op_r < 0.0)] = -1.0
    bkt[wts >= 1.0] = 1.0
    bkt[m_div & (op_r > 0.035) & (op_r <= 0.06)] = 2.0
    bkt[over6 >= 1.0] = 3.0

    out = sfc.copy()
    out["t1_diverge"] = t1_div
    out["div_wts_open"] = wts
    out["div_overheat_gt6"] = over6
    out["div_open_bucket"] = bkt
    return out


GATE1_BUCKETS_10 = [
    ("T-1分歧总集", lambda s: s["t1_diverge"] >= 1.0),
    ("分歧弱转强温和红开[0%,+3.5%]", lambda s: s["div_wts_open"] >= 1.0),
    ("分歧次日低开(<0%)", lambda s: s["div_open_bucket"] == -1.0),
    ("分歧次日中幅高开(3.5%,+6%]", lambda s: s["div_open_bucket"] == 2.0),
    ("分歧次日一致过热高开(>6%)", lambda s: s["div_overheat_gt6"] >= 1.0),
]
GATE1_BUCKETS_20 = GATE1_BUCKETS_10 + [
    ("20cm分歧高开(>10%)", lambda s: (s["t1_diverge"] >= 1.0) & (s["open_ret"] > 0.10)),
]


def _arr(df: pd.DataFrame, dt_col: str, lu: dict, key: str) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, 0.0) for d, c in zip(bds, c6s)], dtype=float)


def make_deltas_10cm(strat: str, df: pd.DataFrame, dt_col: str, lu: dict) -> list[tuple[str, np.ndarray]]:
    wts = _arr(df, dt_col, lu, "div_wts_open") >= 1.0
    ov6 = _arr(df, dt_col, lu, "div_overheat_gt6") >= 1.0
    sig = np.where(wts, 1.0, np.where(ov6, -1.0, 0.0))
    if strat == "1to2":
        return [
            ("POS_+10", sig * 10.0),
            ("POS_+20", sig * 20.0),
            ("POS_+30", sig * 30.0),
            ("POS_+20_VETO_OV6", np.where(ov6, -999.0, np.where(wts, 20.0, 0.0))),
            ("REV_-10", sig * -10.0),
            ("REV_-20", sig * -20.0),
        ]
    return [
        ("POS_+5", sig * 5.0),
        ("POS_+10", sig * 10.0),
        ("POS_+15", sig * 15.0),
        ("POS_+10_VETO_OV6", np.where(ov6, -999.0, np.where(wts, 10.0, 0.0))),
        ("REV_-5", sig * -5.0),
        ("REV_-10", sig * -10.0),
    ]


def make_deltas_20cm(leg: str, df: pd.DataFrame, lu: dict) -> list[tuple[str, np.ndarray]]:
    wts = _arr(df, "dt", lu, "div_wts_open") >= 1.0
    ov6 = _arr(df, "dt", lu, "div_overheat_gt6") >= 1.0
    sig = np.where(wts, 1.0, np.where(ov6, -1.0, 0.0))
    return [
        ("POS_+3", sig * 3.0),
        ("POS_+5", sig * 5.0),
        ("POS_+8", sig * 8.0),
        ("POS_+5_VETO_OV6", np.where(ov6, -999.0, np.where(wts, 5.0, 0.0))),
        ("REV_-3", sig * -3.0),
        ("REV_-5", sig * -5.0),
    ]

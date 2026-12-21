#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_step3_rankers.py — Pure-PIT intra-sector ranking functions (zero future leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rk(s: pd.Series) -> np.ndarray:
    """Intra-sector normalized rank in [0, 1] (higher = better)."""
    if len(s) <= 1:
        return np.ones(len(s), dtype=float)
    return s.rank(method="average", na_option="bottom").to_numpy(float) / float(len(s))


def select_by_rule(sub: pd.DataFrame, rule: str, top_k: int = 1) -> list[str] | None:
    if sub.empty:
        return None
    df = sub
    if rule == "Y01_ZT60":
        sc = df["zt_cnt_60d"].fillna(0).to_numpy(float) * 100.0 + _rk(df["vr_5d"])
    elif rule == "Y02_ZT120":
        sc = df["zt_cnt_120d"].fillna(0).to_numpy(float) * 100.0 + _rk(df["vr_5d"])
    elif rule == "Y03_ZT250":
        sc = df["zt_cnt_250d"].fillna(0).to_numpy(float) * 100.0 + _rk(df["vr_5d"])
    elif rule == "Y04_STREAK120":
        sc = df["max_streak_120d"].fillna(0).to_numpy(float) * 100.0 + _rk(df["zt_cnt_120d"])
    elif rule == "Y05_WAVE_ELO":
        sc = df["wave_elo_score"].fillna(-1e9).to_numpy(float) * 10.0 + _rk(df["zt_cnt_120d"])
    elif rule == "L01_T0_RET":
        sc = df["ret"].fillna(-1.0).to_numpy(float)
    elif rule == "L02_RET5D":
        sc = df["ret_5d"].fillna(-1.0).to_numpy(float)
    elif rule == "L03_REPACK_RET":
        sc = df["repack_t0"].fillna(False).to_numpy(float) * 10.0 + _rk(df["ret"])
    elif rule == "L04_HIGH_POS20":
        sc = df["pos20"].fillna(0.0).to_numpy(float)
    elif rule == "L05_LOW_POS20":
        sc = -df["pos20"].fillna(1.0).to_numpy(float)
    elif rule == "F01_VR5D":
        sc = df["vr_5d"].fillna(0.0).to_numpy(float)
    elif rule == "F02_VR20_T0":
        sc = df["vr20"].fillna(0.0).to_numpy(float)
    elif rule == "F03_AMT_T0":
        sc = df["amt_yi"].fillna(0.0).to_numpy(float)
    elif rule == "F04_RUSH5D":
        sc = df["rush_5d"].fillna(-1.0).to_numpy(float)
    elif rule == "F05_LHB_YZ5D":
        sc = df["lhb_yz_5d_yi"].fillna(0.0).to_numpy(float) * 100.0 + _rk(df["rush_5d"])
    elif rule == "B01_20CM_PRIO":
        sc = df["is_20cm"].to_numpy(float) * 100.0 + 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["vr_5d"])
    elif rule == "B01b_20CM_STRICT":
        d20 = df[df["is_20cm"]]
        if d20.empty: return None
        df = d20
        sc = 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["vr_5d"])
    elif rule == "B02_10CM_ONLY":
        d10 = df[~df["is_20cm"]]
        if d10.empty: return None
        df = d10
        sc = 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["vr_5d"])
    elif rule == "M01_EX_MICRO":
        d2 = df[~df["is_microcap_pit"]]
        if not d2.empty: df = d2
        sc = 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["ret"])
    elif rule == "M02_EX_MEGA":
        d2 = df[~df["is_megacap_pit"]]
        if not d2.empty: df = d2
        sc = 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["ret"])
    elif rule == "M03_MID_SWEET":
        d2 = df[(df["float_mv_yi"] >= 25.0) & (df["float_mv_yi"] <= 200.0)]
        if not d2.empty: df = d2
        sc = 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["ret"])
    elif rule == "M04_SMALL_MCAP":
        sc = -df["float_mv_yi"].fillna(1e9).to_numpy(float)
    elif rule == "M05_LARGE_MCAP":
        sc = df["float_mv_yi"].fillna(0.0).to_numpy(float)
    elif rule == "C01_ZT120_T0RET":
        sc = 0.5 * _rk(df["zt_cnt_120d"]) + 0.5 * _rk(df["ret"])
    elif rule == "C02_ZT120_VR5_RUSH":
        sc = 0.4 * _rk(df["zt_cnt_120d"]) + 0.3 * _rk(df["vr_5d"]) + 0.3 * _rk(df["rush_5d"])
    elif rule == "C03_ELO_RET_VR5":
        sc = 0.35 * _rk(df["wave_elo_score"]) + 0.35 * _rk(df["ret"]) + 0.30 * _rk(df["vr_5d"])
    elif rule == "C04_ZT120_RET_EXMIC":
        d2 = df[~df["is_microcap_pit"]]
        if not d2.empty: df = d2
        sc = 0.4 * _rk(df["zt_cnt_120d"]) + 0.3 * _rk(df["ret"]) + 0.3 * _rk(df["vr_5d"])
    elif rule == "C05_ZT120_RET_MID":
        d2 = df[(~df["is_microcap_pit"]) & (~df["is_megacap_pit"])]
        if not d2.empty: df = d2
        sc = 0.4 * _rk(df["zt_cnt_120d"]) + 0.3 * _rk(df["ret"]) + 0.3 * _rk(df["vr_5d"])
    elif rule == "C06_20CM_RET_ZT60":
        sc = 0.35 * df["is_20cm"].to_numpy(float) + 0.35 * _rk(df["ret"]) + 0.30 * _rk(df["zt_cnt_60d"])
    else:
        raise ValueError(rule)
    idx = np.argsort(-sc, kind="mergesort")[:top_k]
    return df["code6"].iloc[idx].tolist()

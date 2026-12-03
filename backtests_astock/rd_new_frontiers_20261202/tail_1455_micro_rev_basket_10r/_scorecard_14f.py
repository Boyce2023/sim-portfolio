#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""S_MR_14F: Strictly causal 14-factor orthogonal 0-100 scorecard (max |r| <= 0.62 in IS) + regime signals."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _factors_lib import _cs_rank, _pct, _rmean, _rsum


# Weights calibrated strictly on IS_train (2020-08-24..2022-06-30) T+3 demeaned excess returns
S_MR_14F_SPEC: list[tuple[str, int, str]] = [
    ("d1_low_rebound", -6, "日内低点反弹幅度(close/low-1), 越贴近低点反转越强"),
    ("d1_ret2", -7, "近2日累计收益率, 温和错杀回撤"),
    ("d1_open_gap", +3, "今日高开/低开缺口, 剔除低开砸盘陷阱"),
    ("d2_log_amt_t", -11, "当日成交额对数, 避免放量派发"),
    ("d2_amp_ma5", +2, "近5日平均振幅, 维持弹性"),
    ("d2_amt_ratio_60", +3, "相对60日量能比, 温和换手不过热"),
    ("d3_reb_lo20", +9, "相对20日低点位置, 企稳非无底深渊"),
    ("d3_prev_zt_5d", -12, "近5日涨停次数, 避开刚爆炒回落"),
    ("d4_log_float_mv", +10, "流通市值对数, 防极小微盘踩踏"),
    ("d4_bp_mrq", +4, "PIT市净率倒数(BP), 估值托底"),
    ("d4_ep_ttm", +4, "PIT市盈率倒数(EP), 盈利托底"),
    ("d5_rel_sw2_10d", -7, "近10日跑输SW2行业偏离度, 行业内补涨错杀"),
    ("d5_sw2_r5", +2, "SW2行业近5日景气度, 强板块里找错杀"),
    ("d6_lhb_lhasa_5d", -20, "近5日(<=t-1)龙虎榜拉萨散户占比惩罚"),
]


def compute_scorecard_and_regime(
    d: dict[str, Any],
    a: dict[str, Any],
    max_ti: int | None = None,
    min_amt: float = 5e7,
    weights_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    T_use = d["T"] if max_ti is None else (max_ti + 1)
    ht = d["has_trade"][:T_use]
    ac = d["adj_close_ff"][:T_use]
    ah = d["adj_high"][:T_use]
    al = d["adj_low"][:T_use]
    amt = np.where(ht, d["amt"][:T_use], np.nan).astype(np.float32)

    r1 = np.where(ht, d["ret1"][:T_use], np.nan).astype(np.float32)
    r2 = _pct(ac, 2)
    r10 = _pct(ac, 10)
    ogap = np.where(ht, d["open_gap"][:T_use], np.nan).astype(np.float32)
    low_reb = np.where(ht & (al > 0), ac / al - 1.0, np.nan).astype(np.float32)
    amp = np.where(ht & (d["prev_adj_c"][:T_use] > 0), (ah - al) / d["prev_adj_c"][:T_use], np.nan).astype(np.float32)
    amp_ma5 = _rmean(amp, 5, 2)
    amt_ma60 = _rmean(amt, 60, 10)
    amt_r60 = amt / np.maximum(amt_ma60, 1.0)
    lo20 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(20, min_periods=5).min().to_numpy(dtype=np.float32)
    reb_lo20 = ac / np.maximum(lo20, 1e-6) - 1.0
    prev_zt_5d = _rsum(d["is_zt"][:T_use].astype(np.float32), 5, 1)

    fmv = d["float_mv"][:T_use]
    pb, pe = d["pb_mrq"][:T_use], d["pe_ttm"][:T_use]
    bp = np.where(np.isfinite(pb) & (np.abs(pb) > 0.05), 1.0 / pb, 0.0).astype(np.float32)
    ep = np.where(np.isfinite(pe) & (np.abs(pe) > 0.1), 1.0 / pe, 0.0).astype(np.float32)

    sw2 = np.clip(a["sw2"][:T_use], 0, a["sw2_ew"].shape[1] - 1)
    sw_r5 = np.take_along_axis(a["sw2_r5"][:T_use], sw2, axis=1)
    sw_r10 = np.take_along_axis(a["sw2_r10"][:T_use], sw2, axis=1)
    rel_sw2_10d = r10 - sw_r10

    lf = a["lhb_flag"][:T_use]
    ll = a["lhb_lhasa"][:T_use]
    lf_5 = _rsum(lf, 5, 1)
    lhb_lhasa_5d = _rsum(ll * lf, 5, 1) / np.maximum(lf_5, 1.0)

    raw_f = {
        "d1_low_rebound": low_reb,
        "d1_ret2": r2,
        "d1_open_gap": ogap,
        "d2_log_amt_t": np.log1p(np.maximum(amt / 1e8, 0.0)).astype(np.float32),
        "d2_amp_ma5": amp_ma5,
        "d2_amt_ratio_60": amt_r60,
        "d3_reb_lo20": reb_lo20,
        "d3_prev_zt_5d": prev_zt_5d,
        "d4_log_float_mv": np.log1p(np.maximum(fmv, 0.0)).astype(np.float32),
        "d4_bp_mrq": bp,
        "d4_ep_ttm": ep,
        "d5_rel_sw2_10d": rel_sw2_10d,
        "d5_sw2_r5": sw_r5,
        "d6_lhb_lhasa_5d": lhb_lhasa_5d,
    }

    elig = (
        ht
        & (~d["is_st"][:T_use])
        & (d["days_listed"][:T_use] >= 60)
        & (~d["is_zt"][:T_use])
        & (~d["is_dt"][:T_use])
        & (d["amt"][:T_use] >= min_amt)
        & (a["tox_30d"][:T_use] == 0)
        & (a["reg_30d"][:T_use] == 0)
        & (a["pre_bear_30d"][:T_use] == 0)
    )

    w_map = {k: float(w) for k, w, _ in S_MR_14F_SPEC}
    if weights_override:
        w_map.update(weights_override)

    rnks = {k: (_cs_rank(v, elig) - 0.5) for k, v in raw_f.items()}
    raw_sc = np.zeros((T_use, d["N"]), dtype=np.float32)
    for k, w in w_map.items():
        if w != 0.0:
            raw_sc += w * np.nan_to_num(rnks[k], nan=0.0)
    score = np.clip(50.0 + 2.8 * raw_sc, 0.0, 100.0).astype(np.float32)

    # Market regime arrays strictly causal up to T_use
    ht_m = ht & (~d["is_st"][:T_use]) & (d["days_listed"][:T_use] >= 60) & np.isfinite(d["ret1"][:T_use])
    n_act = np.maximum(1, np.sum(ht_m, axis=1))
    mkt_ew = np.sum(np.where(ht_m, d["ret1"][:T_use], 0.0), axis=1) / n_act
    mkt_ew3 = pd.Series(mkt_ew).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    mkt_ew5 = pd.Series(mkt_ew).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    mkt_ew10 = pd.Series(mkt_ew).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    mkt_dt = np.sum(ht_m & d["is_dt"][:T_use], axis=1).astype(np.int32)
    mkt_dt3 = pd.Series(mkt_dt).rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    mkt_up = (np.sum(ht_m & (d["ret1"][:T_use] > 0), axis=1) / n_act).astype(np.float32)
    c1000_r5 = _pct(d["csi1000_c"][:T_use], 5)

    return {
        "score": score,
        "elig": elig,
        "rnks": rnks,
        "mkt_ew": mkt_ew,
        "mkt_ew3": mkt_ew3,
        "mkt_ew5": mkt_ew5,
        "mkt_ew10": mkt_ew10,
        "mkt_dt": mkt_dt,
        "mkt_dt3": mkt_dt3,
        "mkt_up": mkt_up,
        "c1000_r5": c1000_r5,
    }

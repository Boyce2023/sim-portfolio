#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_tr_nodes.py — Unified causal 5m entry rules (dips + intraday strength + 10:40/13:45/tail)."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ALL_NODE_RULES = [
    "B0_0925_OpenDirect",
    "E1_OpenDip_ReclaimVWAP", "E2_Push3_AboveVWAP", "E3_StrongOpen_HoldVWAP",
    "D_AM_DipMA5",
    "L1_DropFromOpen_3pct", "L2_DropFromOpen_5pct", "L3_PanicReversalBar",
    "L4a_Touch_PIT_MA5", "L4b_Touch_PIT_MA10",
    "L5_MidAM_1030_1115_Dip", "L6_PM_1330_1430_Dip", "L7_TailPanic_1430_1445",
    "L8_DeepGreen_ReclaimVWAP",
    "M1_BreakAMHigh", "M2_DipVWAP_Turn", "M3_VolSurge_Trend",
    "N_1040_Strong", "N_1345_Strong",
    "P1_PM_BreakAMHigh", "P2_PM_VWAP_Reclaim_1345", "P3_TailStrong_1430_1445",
    "C1_ChasePop",
]


def calc_zt_px(pre_close: float, mkt: str) -> float:
    mult = 1.20 if mkt == "20cm" else 1.10
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def calc_dt_px(pre_close: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def eval_all_nodes_causal(
    arr: np.ndarray,
    pre_close: float,
    open_px: float,
    mkt: str,
    t1_avm20_yuan: float,
    is_curve: np.ndarray,
    t1_adj_close: float,
    t1_ma5_adj: float,
    t1_ma10_adj: float,
    today_adj_mult: float,
    params: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    p = params or {}
    is20 = (mkt == "20cm")
    e2_lo = p.get("e2_lo", 0.03 if is20 else 0.02)
    e2_hi = p.get("e2_hi", 0.09 if is20 else 0.06)
    e2_vm = p.get("e2_vm", 1.2)
    e3_ol = p.get("e3_ol", 0.01 if is20 else 0.005)
    e3_oh = p.get("e3_oh", 0.06)
    e3_vm = p.get("e3_vm", 1.2)
    m1_hi = p.get("m1_hi", 0.12 if is20 else 0.07)
    m2_tol = p.get("m2_tol", 1.005)
    m2_hi = p.get("m2_hi", 0.12 if is20 else 0.07)
    m3_vm = p.get("m3_vm", 2.0)
    m3_lo = p.get("m3_lo", 0.02 if is20 else 0.01)
    m3_hi = p.get("m3_hi", 0.11 if is20 else 0.07)
    p1_hi = p.get("p1_hi", 0.13 if is20 else 0.075)
    p2_lo = p.get("p2_lo", 0.01 if is20 else 0.005)
    p2_hi = p.get("p2_hi", 0.09 if is20 else 0.06)
    p2_vm = p.get("p2_vm", 1.5)
    p3_clv = p.get("p3_clv", 0.80)
    p3_lo = p.get("p3_lo", 0.03 if is20 else 0.02)
    p3_hi = p.get("p3_hi", 0.13 if is20 else 0.07)

    hh, op, hi, lo, cl, vol, amt = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_amt, cum_vol = np.cumsum(amt), np.cumsum(vol)
    vwap = np.where(cum_vol > 0.0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    hi_sf, lo_sf = np.maximum.accumulate(hi), np.minimum.accumulate(lo)
    first_hi, am_hi = float(np.max(hi[:9])), float(np.max(hi[:24]))
    zt_cut = calc_zt_px(pre_close, mkt) - 0.005
    dt_cut = calc_dt_px(pre_close, mkt) + 0.005
    op_ret = open_px / pre_close - 1.0
    ma5_pit = (t1_ma5_adj / today_adj_mult) if (np.isfinite(t1_ma5_adj) and today_adj_mult > 0) else np.nan
    ma10_pit = (t1_ma10_adj / today_adj_mult) if (np.isfinite(t1_ma10_adj) and today_adj_mult > 0) else np.nan
    abv_ma5 = np.isfinite(ma5_pit) and (t1_adj_close >= t1_ma5_adj * 0.995)
    abv_ma10 = np.isfinite(ma10_pit) and (t1_adj_close >= t1_ma10_adj * 0.995)

    res: dict[str, dict[str, Any]] = {
        "B0_0925_OpenDirect": {
            "status": "MISS_ZT" if (open_px <= 0.0 or open_px >= zt_cut) else "FILL",
            "sig_hhmm": 925, "buy_hhmm": 925, "buy_px": float(open_px),
        }
    }

    def _try_fill(rule: str, t: int) -> None:
        o1, h1, l1, v1 = float(op[t + 1]), float(hi[t + 1]), float(lo[t + 1]), float(vol[t + 1])
        unbuy = (cl[t] >= zt_cut) or (o1 <= 0.0) or (v1 <= 0.0) or (o1 >= zt_cut) or (o1 == h1 == l1 >= zt_cut)
        res[rule] = {
            "status": "MISS_ZT" if unbuy else "FILL",
            "sig_hhmm": int(hh[t]), "buy_hhmm": int(hh[t + 1]), "buy_px": o1,
        }

    for t in range(47):
        if vol[t] <= 0.0:
            continue
        ht = int(hh[t])
        ct, ot, lt, at, vt = float(cl[t]), float(op[t]), float(lo[t]), float(amt[t]), float(vwap[t])
        ret_t = ct / pre_close - 1.0
        op_d = ct / open_px - 1.0
        if "C1_ChasePop" not in res and 935 <= ht <= 1445 and ret_t >= 0.03 and ct > vt and ct > ot:
            _try_fill("C1_ChasePop", t)
        if 935 <= ht <= 1015:
            if "E1_OpenDip_ReclaimVWAP" not in res and (open_px < pre_close or lo_sf[t] < pre_close) and ct > pre_close and ct > vt and ct > open_px:
                _try_fill("E1_OpenDip_ReclaimVWAP", t)
            if 935 <= ht <= 955 and "E2_Push3_AboveVWAP" not in res:
                if e2_lo <= ret_t <= e2_hi and ct > vt and float(cum_amt[t]) >= e2_vm * t1_avm20_yuan * float(is_curve[t]):
                    _try_fill("E2_Push3_AboveVWAP", t)
            if 945 <= ht <= 1015 and t >= 2 and "E3_StrongOpen_HoldVWAP" not in res:
                if e3_ol <= op_ret <= e3_oh and bool(np.all(cl[:t + 1] >= vwap[:t + 1] * 0.995)) and ct > vt and ct > float(np.max(hi[:t])) and ret_t <= m1_hi and at >= e3_vm * float(np.mean(amt[1:t])):
                    _try_fill("E3_StrongOpen_HoldVWAP", t)
        if 935 <= ht <= 1125:
            if "L1_DropFromOpen_3pct" not in res and op_d <= p.get("l1_op", -0.03) and ret_t <= p.get("l1_ret", -0.02):
                _try_fill("L1_DropFromOpen_3pct", t)
            if "L2_DropFromOpen_5pct" not in res and (op_d <= p.get("l2_op", -0.05) or ret_t <= p.get("l2_ret", -0.06)):
                _try_fill("L2_DropFromOpen_5pct", t)
            if "L3_PanicReversalBar" not in res and t >= 2 and ht >= 945:
                if (lo_sf[t] / pre_close - 1.0 <= -0.04) and (lo_sf[t] / open_px - 1.0 <= -0.025) and ct > ot and vol[t] >= 1.5 * float(np.mean(vol[:t])) and op_d <= -0.01:
                    _try_fill("L3_PanicReversalBar", t)
            hit_ma5 = abv_ma5 and (lt <= ma5_pit * p.get("ma5_tol", 1.003)) and (ct > dt_cut) and (ret_t <= p.get("ma5_cap", 0.01))
            hit_ma10 = abv_ma10 and (lt <= ma10_pit * 1.005) and (ct > dt_cut) and (ret_t <= 0.01)
            if "L4a_Touch_PIT_MA5" not in res and hit_ma5:
                _try_fill("L4a_Touch_PIT_MA5", t)
            if "L4b_Touch_PIT_MA10" not in res and hit_ma10:
                _try_fill("L4b_Touch_PIT_MA10", t)
            if "D_AM_DipMA5" not in res and ht <= 1120 and hit_ma5 and ct > ot:
                _try_fill("D_AM_DipMA5", t)
        if 1015 <= ht <= 1120 and t >= 8:
            if ht >= 1020 and t >= 9 and "M1_BreakAMHigh" not in res and ct > first_hi and ct > float(np.max(hi[:t])) and ct > vt and ret_t <= m1_hi:
                _try_fill("M1_BreakAMHigh", t)
            if "M2_DipVWAP_Turn" not in res and (lt <= vt * m2_tol or lo[t - 1] <= vwap[t - 1] * m2_tol) and ct > ot and ct > vt and ct > pre_close and ret_t <= m2_hi:
                _try_fill("M2_DipVWAP_Turn", t)
            if "M3_VolSurge_Trend" not in res and at >= m3_vm * float(np.mean(amt[:t])) and ct > ot and ct > vt and m3_lo <= ret_t <= m3_hi:
                _try_fill("M3_VolSurge_Trend", t)
            if 1035 <= ht <= 1045 and "N_1040_Strong" not in res and ct > vt and ct > pre_close and ct > ot and ret_t <= m1_hi:
                _try_fill("N_1040_Strong", t)
            if 1025 <= ht <= 1120 and t >= 10 and "L5_MidAM_1030_1115_Dip" not in res and ret_t <= -0.04 and (ct / vt - 1.0 <= -0.02) and ct > ot and lt >= lo[t - 1]:
                _try_fill("L5_MidAM_1030_1115_Dip", t)
        if 1305 <= ht <= 1445:
            if ht <= 1435 and t >= 24 and "P1_PM_BreakAMHigh" not in res and ct > am_hi and ct > vt and ret_t <= p1_hi:
                _try_fill("P1_PM_BreakAMHigh", t)
            if 1330 <= ht <= 1430 and t >= 29 and "P2_PM_VWAP_Reclaim_1345" not in res and ct > vt and ct > ot and p2_lo <= ret_t <= p2_hi and at >= p2_vm * float(np.mean(amt[:t])):
                _try_fill("P2_PM_VWAP_Reclaim_1345", t)
            if 1340 <= ht <= 1350 and "N_1345_Strong" not in res and ct > vt and ct > pre_close and ct > ot and ret_t <= p1_hi:
                _try_fill("N_1345_Strong", t)
            if 1330 <= ht <= 1430 and "L6_PM_1330_1430_Dip" not in res and ret_t <= -0.04 and (ct / vt - 1.0 <= -0.02):
                _try_fill("L6_PM_1330_1430_Dip", t)
            if ht >= 1430:
                if "P3_TailStrong_1430_1445" not in res:
                    span = float(hi_sf[t] - lo_sf[t])
                    clv = (ct - float(lo_sf[t])) / span if span > 1e-9 else 0.5
                    if clv >= p3_clv and ct > vt and p3_lo <= ret_t <= p3_hi and ct < zt_cut:
                        _try_fill("P3_TailStrong_1430_1445", t)
                if "L7_TailPanic_1430_1445" not in res and ct > dt_cut:
                    in_rng = (-0.16 <= ret_t <= -0.05) if is20 else (-0.09 <= ret_t <= -0.04)
                    if in_rng:
                        _try_fill("L7_TailPanic_1430_1445", t)
        if 940 <= ht <= 1445 and t >= 1 and "L8_DeepGreen_ReclaimVWAP" not in res:
            if (lo_sf[t] / pre_close - 1.0 <= -0.04) and ct >= vt * 0.998 and ct > ot and ret_t <= 0.01:
                _try_fill("L8_DeepGreen_ReclaimVWAP", t)
    return res

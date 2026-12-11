#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b2_signals.py — T-1 PIT sub-pools, IS intraday vol curve & 10 causal entry nodes."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

NODE_RULES = [
    "B0_0925_OpenDirect",
    "E1_OpenDip_ReclaimVWAP", "E2_Push3_AboveVWAP", "E3_StrongOpen_HoldVWAP",
    "M1_BreakAMHigh", "M2_DipVWAP_Turn", "M3_VolSurge_Trend",
    "P1_PM_BreakAMHigh", "P2_PM_VWAP_Reclaim_1345", "P3_TailStrong_1430_1445",
]


def calc_zt_px(pre_close: float) -> float:
    return float(np.floor(pre_close * 1.20 * 100.0 + 0.5 + 1e-9) / 100.0)


def calc_dt_px(pre_close: float) -> float:
    return float(np.floor(pre_close * 0.80 * 100.0 + 0.5 + 1e-9) / 100.0)


def build_subpool_masks(m: pd.DataFrame) -> dict[str, pd.Series]:
    """Build strictly T-1 PIT sub-pools (both EO0 primary and IncEO1 sensitivity)."""
    clean_base = (
        m["has_5m_clean"].fillna(False)
        & (~m["is_st"].fillna(True))
        & (~m["t1_is_st"].fillna(True))
        & (m["listed_days"].fillna(0) >= 30)
        & (~m["t1_is_zt"].fillna(True))
        & (m["t1_ret"].fillna(99.0) < 0.195)
        & (~m["t1_zdjk_active"].fillna(False))
        & (m["t1_reg_letter_10d"].fillna(0) == 0)
        & (~m["t1_tox_90d"].fillna(False))
        & (m["t1_date"].fillna("") < m["date"])
    )
    eo0 = clean_base & (m["is_exit_only"] == 0)
    u1_cond = (
        (m["t1_amt_yi"] >= 5.0) & (m["t1_float_mv_yi"] >= 50.0)
        & (m["t1_adj_close"] > m["t1_ma10_adj"])
        & (m["t1_ma5_adj"] > m["t1_ma20_adj"])
        & (m["t1_ret_20d"] > 0.10)
    )
    u2_cond = (
        (m["t1_amt_yi"] >= 10.0) & (m["t1_float_mv_yi"] >= 80.0)
        & (m["t1_adj_close"] > m["t1_ma5_adj"])
        & (m["t1_ma5_adj"] > m["t1_ma10_adj"])
        & (m["t1_ma10_adj"] > m["t1_ma20_adj"])
        & ((m["t1_fund_cnt_strict_pit"] >= 5) | (m["t1_top50_pm_curr_yr_cnt"] >= 1))
    )
    u3_cond = (
        ((m["t1_ret_10d"] >= 0.10) | (m["t1_ret_20d"] >= 0.15))
        & (m["t1_adj_close"] > m["t1_ma20_adj"])
        & (m["t1_amt_yi"] >= 3.0)
        & m["t1_ret"].between(-0.06, 0.01)
    )
    u4_cond = u1_cond & (m["t1_sw2_rk_nb"] <= 26)
    return {
        "U0_AllQueue": eo0,
        "U1_InstTrend_5E": eo0 & u1_cond,
        "U2_InstTrend_10E_Core": eo0 & u2_cond,
        "U3_TrendPullback": eo0 & u3_cond,
        "U4_SectorLeader": eo0 & u4_cond,
        "U4b_SectorCore": eo0 & u2_cond & (m["t1_sw2_rk_nb"] <= 26),
        "U0_All46k_IncEO1": clean_base,
        "U3_Pullback_IncEO1": clean_base & u3_cond,
    }


def compute_is_vol_curve(bars: dict[tuple[str, str], np.ndarray], eo0_keys: set[tuple[str, str]]) -> np.ndarray:
    """Calibrate mean cumulative intraday amount fraction strictly on 2021-2023 IS EO0 bars."""
    acc = np.zeros(48, dtype=np.float64)
    cnt = 0
    for (c6, dt), arr in bars.items():
        if dt > "2023-12-31" or (c6, dt) not in eo0_keys:
            continue
        tot = float(np.sum(arr[:, 6]))
        if tot <= 0.0:
            continue
        acc += np.cumsum(arr[:, 6]) / tot
        cnt += 1
    assert cnt > 1000, f"Too few IS days for vol curve: {cnt}"
    return acc / float(cnt)


def eval_10nodes_causal(
    arr: np.ndarray,
    pre_close: float,
    open_px: float,
    t1_avm20_yuan: float,
    is_curve: np.ndarray,
    params: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Strictly causal bar[0..t] evaluation -> bar[t+1].open execution with ZT guard."""
    p = params or {}
    e2_lo, e2_hi, e2_vm = p.get("e2_lo", 0.03), p.get("e2_hi", 0.09), p.get("e2_vm", 1.2)
    e3_ol, e3_oh, e3_vm = p.get("e3_ol", 0.01), p.get("e3_oh", 0.06), p.get("e3_vm", 1.2)
    m1_hi, m2_tol, m2_hi = p.get("m1_hi", 0.12), p.get("m2_tol", 1.005), p.get("m2_hi", 0.12)
    m3_vm, m3_lo, m3_hi = p.get("m3_vm", 2.0), p.get("m3_lo", 0.02), p.get("m3_hi", 0.11)
    p1_hi, p2_lo, p2_hi, p2_vm = p.get("p1_hi", 0.13), p.get("p2_lo", 0.01), p.get("p2_hi", 0.09), p.get("p2_vm", 1.5)
    p3_clv, p3_lo, p3_hi = p.get("p3_clv", 0.80), p.get("p3_lo", 0.03), p.get("p3_hi", 0.13)

    hh = arr[:, 0]
    op, hi, lo, cl, vol, amt = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_amt = np.cumsum(amt)
    cum_vol = np.cumsum(vol)
    vwap = np.where(cum_vol > 0.0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    hi_sf = np.maximum.accumulate(hi)
    lo_sf = np.minimum.accumulate(lo)
    first_hi = float(np.max(hi[:9]))
    am_hi = float(np.max(hi[:24]))
    zt_cut = calc_zt_px(pre_close) - 0.005
    op_ret = open_px / pre_close - 1.0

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
        ct, lt, at, vt = float(cl[t]), float(lo[t]), float(amt[t]), float(vwap[t])
        ret_t = ct / pre_close - 1.0
        if 935 <= ht <= 1015:
            if "E1_OpenDip_ReclaimVWAP" not in res and (open_px < pre_close or lo_sf[t] < pre_close) and ct > pre_close and ct > vt and ct > open_px:
                _try_fill("E1_OpenDip_ReclaimVWAP", t)
            if 935 <= ht <= 955 and "E2_Push3_AboveVWAP" not in res:
                if e2_lo <= ret_t <= e2_hi and ct > vt and float(cum_amt[t]) >= e2_vm * t1_avm20_yuan * float(is_curve[t]):
                    _try_fill("E2_Push3_AboveVWAP", t)
            if 945 <= ht <= 1015 and t >= 2 and "E3_StrongOpen_HoldVWAP" not in res:
                if e3_ol <= op_ret <= e3_oh and bool(np.all(cl[:t + 1] >= vwap[:t + 1] * 0.995)) and ct > vt and ct > float(np.max(hi[:t])) and ret_t <= 0.12 and at >= e3_vm * float(np.mean(amt[1:t])):
                    _try_fill("E3_StrongOpen_HoldVWAP", t)
        elif 1015 <= ht <= 1120 and t >= 8:
            if ht >= 1020 and t >= 9 and "M1_BreakAMHigh" not in res and ct > first_hi and ct > float(np.max(hi[:t])) and ct > vt and ret_t <= m1_hi:
                _try_fill("M1_BreakAMHigh", t)
            if "M2_DipVWAP_Turn" not in res and (lt <= vt * m2_tol or lo[t - 1] <= vwap[t - 1] * m2_tol) and ct > op[t] and ct > vt and ct > pre_close and ret_t <= m2_hi:
                _try_fill("M2_DipVWAP_Turn", t)
            if "M3_VolSurge_Trend" not in res and at >= m3_vm * float(np.mean(amt[:t])) and ct > op[t] and ct > vt and m3_lo <= ret_t <= m3_hi:
                _try_fill("M3_VolSurge_Trend", t)
        elif 1305 <= ht <= 1445:
            if ht <= 1435 and t >= 24 and "P1_PM_BreakAMHigh" not in res and ct > am_hi and ct > vt and ret_t <= p1_hi:
                _try_fill("P1_PM_BreakAMHigh", t)
            if 1330 <= ht <= 1430 and t >= 29 and "P2_PM_VWAP_Reclaim_1345" not in res and ct > vt and ct > op[t] and p2_lo <= ret_t <= p2_hi and at >= p2_vm * float(np.mean(amt[:t])):
                _try_fill("P2_PM_VWAP_Reclaim_1345", t)
            if ht >= 1430 and "P3_TailStrong_1430_1445" not in res:
                span = float(hi_sf[t] - lo_sf[t])
                clv = (ct - float(lo_sf[t])) / span if span > 1e-9 else 0.5
                if clv >= p3_clv and ct > vt and p3_lo <= ret_t <= p3_hi and ct < zt_cut:
                    _try_fill("P3_TailStrong_1430_1445", t)
    return res

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b3_signals.py — Strict PIT T-1 sub-pools & causal 5m dip-entry node rules."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

NODE_RULES = [
    "B0_0925_OpenDirect", "C1_ChasePop",
    "L1_DropFromOpen_3pct", "L2_DropFromOpen_5pct", "L3_PanicReversalBar",
    "L4_Touch_PIT_MA5_MA10", "L4a_Touch_PIT_MA5", "L4b_Touch_PIT_MA10",
    "L5_MidAM_1030_1115_Dip", "L6_PM_1330_1430_Dip",
    "L7_TailPanic_1430_1445", "L8_DeepGreen_ReclaimVWAP",
]


def calc_zt_px(pre_close: float, mkt: str) -> float:
    mult = 1.20 if mkt == "20cm" else 1.10
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def calc_dt_px(pre_close: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def build_subpool_masks(m: pd.DataFrame) -> dict[str, pd.Series]:
    """Strictly T-1 PIT sub-pool stratification on P1_D_CORE30_DIP (eo=0)."""
    clean_eo0 = (
        (m["is_exit_only"] == 0)
        & m["has_5m_clean"].fillna(False)
        & (~m["is_st"].fillna(True))
        & (~m["t1_is_st"].fillna(True))
        & (m["listed_days"].fillna(0) >= 30)
        & (~m["t1_zdjk_active"].fillna(False))
        & (m["t1_reg_letter_10d"].fillna(0) == 0)
        & (~m["t1_tox_90d"].fillna(False))
        & (m["t1_date"].fillna("") < m["date"])
    )
    amt30 = m["t1_amt_yi"].fillna(0.0) >= 30.0
    d1 = clean_eo0 & amt30 & ((m["t1_ret"].fillna(-9.0) >= 0.05) | m["t1_is_zt"].fillna(False))
    d2 = clean_eo0 & ((m["t1_ret_10d"].fillna(-9.0) >= 0.10) | (m["t1_ret_20d"].fillna(-9.0) >= 0.15)) & (m["t1_adj_close"] > m["t1_ma20_adj"]) & (m["t1_ret"].fillna(9.0) <= 0.0)
    d3 = clean_eo0 & amt30 & (m["t1_adj_close"] > m["t1_ma10_adj"]) & (m["t1_ma5_adj"] > m["t1_ma20_adj"])
    is_10 = m["mkt"].isin(["SH10", "SZ10"])
    is_20 = m["mkt"] == "20cm"
    return {
        "D0_AllCore30": clean_eo0,
        "D1_StrongUp_FirstDip": d1,
        "D2_Pullback_2ndWash": d2,
        "D2b_Pullback_Amt30": d2 & amt30,
        "D3_TrendCore_MA5_10": d3,
        "D4a_Breadth_lt35": clean_eo0 & (m["t1_adv_pct"] < 35.0),
        "D4b_Breadth_lt25": clean_eo0 & (m["t1_adv_pct"] < 25.0),
        "D4c_Breadth_ge35": clean_eo0 & (m["t1_adv_pct"] >= 35.0),
        "D4d_Core30_Breadth_lt35": clean_eo0 & amt30 & (m["t1_adv_pct"] < 35.0),
        "D5a_10cm_All": clean_eo0 & is_10,
        "D5a_10cm_Amt30": clean_eo0 & is_10 & amt30,
        "D5b_20cm_All": clean_eo0 & is_20,
        "D5b_20cm_Amt30": clean_eo0 & is_20 & amt30,
    }


def eval_dip_nodes_causal(
    arr: np.ndarray,
    pre_close: float,
    open_px: float,
    mkt: str,
    t1_adj_close: float,
    t1_ma5_adj: float,
    t1_ma10_adj: float,
    today_adj_mult: float,
    params: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Strictly causal bar[0..t] evaluation -> bar[t+1].open fill with ZT/DT accounting."""
    p = params or {}
    l1_op, l1_ret = p.get("l1_op", -0.03), p.get("l1_ret", -0.02)
    l2_op, l2_ret = p.get("l2_op", -0.05), p.get("l2_ret", -0.06)
    l3_ret, l3_op, l3_vm, l3_cap = p.get("l3_ret", -0.04), p.get("l3_op", -0.025), p.get("l3_vm", 1.5), p.get("l3_cap", -0.01)
    l5_ret, l5_vw = p.get("l5_ret", -0.04), p.get("l5_vw", -0.02)
    l6_ret, l6_vw = p.get("l6_ret", -0.04), p.get("l6_vw", -0.02)
    l7_10_lo, l7_10_hi = p.get("l7_10_lo", -0.09), p.get("l7_10_hi", -0.04)
    l7_20_lo, l7_20_hi = p.get("l7_20_lo", -0.16), p.get("l7_20_hi", -0.05)
    l8_dip, l8_cap = p.get("l8_dip", -0.04), p.get("l8_cap", 0.01)

    hh, op, lo, cl, vol, amt = arr[:, 0], arr[:, 1], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_amt, cum_vol = np.cumsum(amt), np.cumsum(vol)
    vwap = np.where(cum_vol > 0.0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    lo_sf = np.minimum.accumulate(lo)
    zt_cut = calc_zt_px(pre_close, mkt) - 0.005
    dt_cut = calc_dt_px(pre_close, mkt) + 0.005
    ma5_pit = (t1_ma5_adj / today_adj_mult) if (np.isfinite(t1_ma5_adj) and today_adj_mult > 0) else np.nan
    ma10_pit = (t1_ma10_adj / today_adj_mult) if (np.isfinite(t1_ma10_adj) and today_adj_mult > 0) else np.nan
    abv_ma5 = np.isfinite(ma5_pit) and (t1_adj_close >= t1_ma5_adj * 0.995)
    abv_ma10 = np.isfinite(ma10_pit) and (t1_adj_close >= t1_ma10_adj * 0.995)

    res: dict[str, dict[str, Any]] = {
        "B0_0925_OpenDirect": {
            "status": "MISS_ZT" if (open_px <= 0.0 or open_px >= zt_cut) else "FILL",
            "sig_hhmm": 925, "buy_hhmm": 925, "buy_px": float(open_px),
            "dt_touch": bool(open_px <= dt_cut), "dt_locked": bool(open_px <= dt_cut),
        }
    }

    def _try_fill(rule: str, t: int) -> None:
        o1, v1 = float(op[t + 1]), float(vol[t + 1])
        unbuy = (cl[t] >= zt_cut) or (o1 <= 0.0) or (v1 <= 0.0) or (o1 >= zt_cut)
        res[rule] = {
            "status": "MISS_ZT" if unbuy else "FILL",
            "sig_hhmm": int(hh[t]), "buy_hhmm": int(hh[t + 1]), "buy_px": o1,
            "dt_touch": bool((cl[t] <= dt_cut) or (o1 <= dt_cut)),
            "dt_locked": bool((cl[t] <= dt_cut) and (o1 <= dt_cut)),
        }

    for t in range(47):
        if vol[t] <= 0.0:
            continue
        ht, ct, ot, lt, vt = int(hh[t]), float(cl[t]), float(op[t]), float(lo[t]), float(vwap[t])
        ret_t = ct / pre_close - 1.0
        op_d = ct / open_px - 1.0
        if "C1_ChasePop" not in res and 935 <= ht <= 1445 and ret_t >= 0.03 and ct > vt and ct > ot:
            _try_fill("C1_ChasePop", t)
        if 935 <= ht <= 1125:
            if "L1_DropFromOpen_3pct" not in res and op_d <= l1_op and ret_t <= l1_ret:
                _try_fill("L1_DropFromOpen_3pct", t)
            if "L2_DropFromOpen_5pct" not in res and (op_d <= l2_op or ret_t <= l2_ret):
                _try_fill("L2_DropFromOpen_5pct", t)
            if "L3_PanicReversalBar" not in res and t >= 2 and ht >= 945:
                if (lo_sf[t] / pre_close - 1.0 <= l3_ret) and (lo_sf[t] / open_px - 1.0 <= l3_op) and ct > ot and vol[t] >= l3_vm * float(np.mean(vol[:t])) and op_d <= l3_cap:
                    _try_fill("L3_PanicReversalBar", t)
            hit_ma5 = abv_ma5 and (lt <= ma5_pit * 1.003) and (ct > dt_cut) and (ret_t <= 0.01)
            hit_ma10 = abv_ma10 and (lt <= ma10_pit * 1.005) and (ct > dt_cut) and (ret_t <= 0.01)
            if "L4a_Touch_PIT_MA5" not in res and hit_ma5:
                _try_fill("L4a_Touch_PIT_MA5", t)
            if "L4b_Touch_PIT_MA10" not in res and hit_ma10:
                _try_fill("L4b_Touch_PIT_MA10", t)
            if "L4_Touch_PIT_MA5_MA10" not in res and (hit_ma5 or hit_ma10):
                _try_fill("L4_Touch_PIT_MA5_MA10", t)
        if 1025 <= ht <= 1120 and t >= 10 and "L5_MidAM_1030_1115_Dip" not in res:
            if ret_t <= l5_ret and (ct / vt - 1.0 <= l5_vw) and ct > ot and lt >= lo[t - 1]:
                _try_fill("L5_MidAM_1030_1115_Dip", t)
        if 1330 <= ht <= 1430 and "L6_PM_1330_1430_Dip" not in res:
            if ret_t <= l6_ret and (ct / vt - 1.0 <= l6_vw):
                _try_fill("L6_PM_1330_1430_Dip", t)
        if 1430 <= ht <= 1445 and "L7_TailPanic_1430_1445" not in res and ct > dt_cut:
            in_rng = (l7_20_lo <= ret_t <= l7_20_hi) if mkt == "20cm" else (l7_10_lo <= ret_t <= l7_10_hi)
            if in_rng:
                _try_fill("L7_TailPanic_1430_1445", t)
        if 940 <= ht <= 1445 and t >= 1 and "L8_DeepGreen_ReclaimVWAP" not in res:
            if (lo_sf[t] / pre_close - 1.0 <= l8_dip) and ct >= vt * 0.998 and ct > ot and ret_t <= l8_cap:
                _try_fill("L8_DeepGreen_ReclaimVWAP", t)
    return res

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b4_signals.py — Strict PIT T-1 sub-pools & causal 5m two-way entry nodes for P1_C_LAIWUYING."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

NODE_RULES = [
    "B0_0925_OpenDirect",
    "L1_DropFromOpen_2_5pct",
    "L2_DeepDip_4pct",
    "L3_PanicReversalBar",
    "L4_Touch_PIT_MA5",
    "L5_TailDip_1430_1445",
    "E1_DipOpen_TurnRedVWAP",
    "E2_MidAM_1040_Break",
    "E3_PM_1345_Reclaim",
    "E4_TailStrong_1435",
]


def calc_zt_px(pre_close: float, mkt: str) -> float:
    mult = 1.20 if mkt == "20cm" else 1.10
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def calc_dt_px(pre_close: float, mkt: str) -> float:
    mult = 0.80 if mkt == "20cm" else 0.90
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def build_subpool_masks(m: pd.DataFrame) -> dict[str, pd.Series]:
    """Strictly T-1 PIT sub-pool stratification on P1_C_LAIWUYING (eo=0)."""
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
        & (m["pre_close"] > 0)
        & (m["open"] > 0)
        & (m["close"] > 0)
    )
    is_10 = m["mkt"].isin(["SH10", "SZ10"])
    is_20 = m["mkt"] == "20cm"
    t1_zt_10 = m["t1_is_zt"].fillna(False) | (m["t1_ret"].fillna(-9.0) >= 0.095)
    t1_zt_20 = m["t1_is_zt"].fillna(False) | (m["t1_ret"].fillna(-9.0) >= 0.195)
    cont_vol = (m["t1_amt_ratio_20d"].fillna(0.0) >= 1.5) & (m["t2_amt_ratio_20d"].fillna(0.0) >= 1.2)
    strong_mom = m["t1_ret20_pct_rk"].fillna(0.0) >= 0.96

    comp = (
        m["t1_ret_20d"].where(clean_eo0).groupby(m["date"]).rank(pct=True).fillna(0.0)
        + m["t1_amt_ratio_20d"].where(clean_eo0).groupby(m["date"]).rank(pct=True).fillna(0.0)
    )
    daily_rk = comp.where(clean_eo0).groupby(m["date"]).rank(ascending=False, method="first")

    lhb_yz = m["t1_lhb_youzi_net_yi"].fillna(-999.0) > 0.0
    lhb_low_lasa = m["t1_lhb_listed"].fillna(False) & (m["t1_lhb_lasa_buy_pct"].fillna(999.0) < 15.0)
    flat_dip = m["open_ret"].between(-0.03, 0.01)

    return {
        "C0_AllQueue": clean_eo0,
        "C1_NonZT_10cm": clean_eo0 & is_10 & (~t1_zt_10) & strong_mom & cont_vol,
        "C1b_NonZT_10cm_All": clean_eo0 & is_10 & (~t1_zt_10),
        "C2_NonZT_20cm": clean_eo0 & is_20 & (~t1_zt_20),
        "C3_PriorZT_10cm": clean_eo0 & is_10 & t1_zt_10,
        "C4_LHB_Youzi": clean_eo0 & (lhb_yz | lhb_low_lasa),
        "C4a_LHB_YouziPos": clean_eo0 & lhb_yz,
        "C5_Strict_Top1": clean_eo0 & (daily_rk <= 1.0),
        "C5b_Strict_Top3": clean_eo0 & (daily_rk <= 3.0),
        "C6_FlatDipOpen": clean_eo0 & flat_dip,
        "C6b_NonZT_10cm_FlatDip": clean_eo0 & is_10 & (~t1_zt_10) & cont_vol & flat_dip,
        "C7a_Breadth_lt35": clean_eo0 & (m["t1_adv_pct"] < 35.0),
        "C7b_Breadth_ge35": clean_eo0 & (m["t1_adv_pct"] >= 35.0),
    }


def eval_laiwuying_nodes_causal(
    arr: np.ndarray,
    pre_close: float,
    open_px: float,
    mkt: str,
    t1_adj_close: float,
    t1_ma5_adj: float,
    today_adj_mult: float,
    params: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Strictly causal bar[0..t] evaluation -> bar[t+1].open fill with ZT/DT accounting."""
    p = params or {}
    l1_op = p.get("l1_op", -0.025)
    l2_ret, l2_op = p.get("l2_ret", -0.04), p.get("l2_op", -0.02)
    l3_ret, l3_op, l3_vm, l3_cap = p.get("l3_ret", -0.03), p.get("l3_op", -0.02), p.get("l3_vm", 1.5), p.get("l3_cap", -0.005)
    l5_lo, l5_hi = p.get("l5_lo", -0.08), p.get("l5_hi", -0.03)
    e1_op_lo, e1_op_hi = p.get("e1_op_lo", -0.035), p.get("e1_op_hi", 0.01)
    e2_hi = p.get("e2_hi", 0.13 if mkt == "20cm" else 0.08)
    e3_vm = p.get("e3_vm", 1.2)
    e3_hi = p.get("e3_hi", 0.13 if mkt == "20cm" else 0.08)
    e4_clv_tol, e4_ret = p.get("e4_clv_tol", 0.992), p.get("e4_ret", 0.02)
    excl_bar0_l3 = bool(p.get("excl_bar0_l3", False))

    hh, op, hi, lo, cl, vol, amt = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_amt, cum_vol = np.cumsum(amt), np.cumsum(vol)
    vwap = np.where(cum_vol > 0.0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    hi_sf = np.maximum.accumulate(hi)
    lo_sf = np.minimum.accumulate(lo)
    zt_cut = calc_zt_px(pre_close, mkt) - 0.005
    dt_cut = calc_dt_px(pre_close, mkt) + 0.005
    op_ret = open_px / pre_close - 1.0
    ma5_pit = (t1_ma5_adj / today_adj_mult) if (np.isfinite(t1_ma5_adj) and today_adj_mult > 0) else np.nan
    abv_ma5 = np.isfinite(ma5_pit) and (t1_adj_close >= t1_ma5_adj * 0.995)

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

    e1_cap = 0.15 if mkt == "20cm" else 0.08
    for t in range(47):
        if vol[t] <= 0.0:
            continue
        ht, ct, ot, lt, vt = int(hh[t]), float(cl[t]), float(op[t]), float(lo[t]), float(vwap[t])
        ret_t = ct / pre_close - 1.0
        op_d = ct / open_px - 1.0

        # Contrarian dip track
        if 935 <= ht <= 1445:
            if "L1_DropFromOpen_2_5pct" not in res and op_d <= l1_op and ct > dt_cut:
                _try_fill("L1_DropFromOpen_2_5pct", t)
            if "L2_DeepDip_4pct" not in res and ret_t <= l2_ret and op_d <= l2_op:
                _try_fill("L2_DeepDip_4pct", t)
            if "L3_PanicReversalBar" not in res and t >= 2 and ht >= 945:
                v_hist = vol[1:t] if excl_bar0_l3 else vol[:t]
                v_mean = float(np.mean(v_hist)) if len(v_hist) else 0.0
                if v_mean > 0.0 and (lo_sf[t] / pre_close - 1.0 <= l3_ret) and (lo_sf[t] / open_px - 1.0 <= l3_op) and ct > ot and vol[t] >= l3_vm * v_mean and op_d <= l3_cap:
                    _try_fill("L3_PanicReversalBar", t)
            if "L4_Touch_PIT_MA5" not in res and abv_ma5 and (lt <= ma5_pit * 1.003) and ct > dt_cut and ret_t <= 0.02:
                _try_fill("L4_Touch_PIT_MA5", t)
        if 1430 <= ht <= 1445 and "L5_TailDip_1430_1445" not in res:
            if ct > dt_cut and (l5_lo <= ret_t <= l5_hi):
                _try_fill("L5_TailDip_1430_1445", t)

        # Confirmation / strength track
        if 935 <= ht <= 1015 and "E1_DipOpen_TurnRedVWAP" not in res:
            if (e1_op_lo <= op_ret <= e1_op_hi) and ret_t > 0.0 and ct > vt and ct > ot and ret_t <= e1_cap:
                _try_fill("E1_DipOpen_TurnRedVWAP", t)
        if 1015 <= ht <= 1115 and t >= 8 and "E2_MidAM_1040_Break" not in res:
            if ct > float(np.max(hi[:t])) and ct > vt and ct > ot and ret_t <= e2_hi:
                _try_fill("E2_MidAM_1040_Break", t)
        if 1330 <= ht <= 1430 and t >= 29 and "E3_PM_1345_Reclaim" not in res:
            v_mean = float(np.mean(vol[1:t])) if t > 1 else float(vol[0])
            if v_mean > 0.0 and bool(np.any(cl[:t] < vwap[:t])) and ct > vt and ct > ot and vol[t] >= e3_vm * v_mean and ret_t <= e3_hi:
                _try_fill("E3_PM_1345_Reclaim", t)
        if 1430 <= ht <= 1445 and "E4_TailStrong_1435" not in res:
            if ct >= hi_sf[t] * e4_clv_tol and ct > vt and ret_t >= e4_ret and ct < zt_cut:
                _try_fill("E4_TailStrong_1435", t)

    return res

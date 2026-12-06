#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_u31_scorers_v2.py — Frozen V2 continuous pwl() scorer (Base_4in1 + A1_L2_bnd + A2_dist + A2_nd + A4_fake, tuned_dof=14 <= 15)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

BASE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_unified_3in1_amp_20261204")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc_base  # noqa: E402

V2_CFG: dict[str, float] = {
    **sc_base.DEFAULT_CFG,
    "w_a1_mr": 1.5,       # 8. A1_L2_bnd: mainline reflexivity + 09:25 sector auction bounded L2 ranking
    "w_a2_dist": 9.0,     # 9. A2_dist: high-pos + climax-vol + weak-open L2 distribution penalty
    "w_a2_nd": 2.5,       # 10. A2_nd: zsxq_v2 hard-good-news negative divergence penalty (L2 & L3)
    "w_a4_fake": 8.0,     # 11. A4_fake: spike_fade x (no 4Y PM) x (low zsxq) fake-inst penalty
    "w_a3_light": 1.8,    # (ablated/pruned out in DEV)
}

BASE_4IN1_ACT = {"P1_short", "P2_cross", "P3a_L2", "P4_v11"}
V2_FINAL_ACT = {"A1_L2_bnd", "A2_dist", "A2_nd", "A4_fake"}


def _col_or_zero(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(np.float64)


def compute_v2_deltas(
    df: pd.DataFrame,
    leg: str,
    cfg: dict[str, float],
    active_v2: set[str],
    v2_mult: np.ndarray | None = None,
) -> np.ndarray:
    vm = v2_mult if v2_mult is not None else np.ones(6, dtype=np.float64)
    n = len(df)
    delta = np.zeros(n, dtype=np.float64)

    # A1: mainline reflexivity (t4 + info60) + 09:25 sector auction rank (raw for L2/L3 ablation; bounded handled in builder)
    if ("A1_mr" in active_v2) or ("A1_L2_only" in active_v2 and leg == "L2"):
        t4 = _col_or_zero(df, "mr_eff_t4", 35.0)
        inf60 = _col_or_zero(df, "mr_eff_info60", 25.0)
        rk0925 = _col_or_zero(df, "sw2_0925_comp_rk", 0.5)
        amt_prev = _col_or_zero(df, "prev_amt_yi", 0.0)
        bps_prev = _col_or_zero(df, "prev_stk_amt_mkt_bps", 0.0)
        is_core = (amt_prev >= 20.0) | (bps_prev >= 15.0)
        if leg == "L2":
            s_a1 = (
                0.40 * pdl.pwl(t4, [25.0, 45.0, 62.0 * vm[0], 80.0], [-0.8, 0.0, 0.7, 1.1])
                + 0.35 * pdl.pwl(inf60, [10.0, 28.0, 48.0, 75.0], [-0.5, 0.0, 0.7, 1.0])
                + 0.25 * pdl.pwl(rk0925, [0.30, 0.60, 0.80, 0.95], [-0.5, 0.0, 0.7, 1.0])
            )
            s_a1 = np.where(is_core & (s_a1 < 0.0), 0.0, s_a1)
            delta += cfg["w_a1_mr"] * vm[1] * s_a1
        elif leg == "L3":
            s_a1_l3 = (
                0.65 * pdl.pwl(rk0925, [0.30, 0.60, 0.80, 0.95], [-0.4, 0.0, 0.7, 1.0])
                + 0.35 * pdl.pwl(t4, [20.0, 45.0, 65.0, 82.0], [-0.3, 0.0, 0.6, 0.9])
            )
            s_a1_l3 = np.where(is_core & (s_a1_l3 < 0.0), 0.0, s_a1_l3)
            delta += 0.6 * cfg["w_a1_mr"] * vm[1] * s_a1_l3

    # A2-1: High-position + climax volume + weak-open institutional distribution penalty (L2)
    if "A2_dist" in active_v2 and leg == "L2":
        r60 = np.maximum(_col_or_zero(df, "sfc_prev_ret_60d", 0.0), _col_or_zero(df, "prev_ret_20d", 0.0))
        amtr = _col_or_zero(df, "prev_amt_ratio_20d", 1.0)
        rt = _col_or_zero(df, "prev_real_turn", 0.0)
        op = _col_or_zero(df, "open_ret", 0.0)
        pos_hi = pdl.pwl(r60, [0.35, 0.50 * vm[2], 0.95], [0.0, 0.7, 1.0])
        vol_clx = 0.55 * pdl.pwl(amtr, [1.8, 2.7, 3.6], [0.0, 0.65, 1.0]) + 0.45 * pdl.pwl(rt, [18.0, 28.0, 45.0], [0.0, 0.65, 1.0])
        wk_op = pdl.pwl(op, [-0.06, 0.008, 0.022], [1.0, 0.8, 0.0])
        delta -= cfg["w_a2_dist"] * vm[3] * pos_hi * vol_clx * wk_op

    # A2-2: zsxq_v2 hard-good-news negative divergence penalty (L2 & L3)
    if ("A2_nd" in active_v2) or ("A2_nd_L2" in active_v2 and leg == "L2"):
        nd3 = _col_or_zero(df, "zs_eff_negdiv_3d_sum", 0.0)
        nd1 = _col_or_zero(df, "zs_eff_negdiv_day", 0.0)
        if leg == "L2":
            pen_nd = 0.65 * pdl.pwl(nd3, [0.0, 1.0, 2.0], [0.0, 0.6, 1.0]) + 0.35 * nd1
            delta -= cfg["w_a2_nd"] * vm[4] * pen_nd
        elif leg == "L3":
            delta -= 0.7 * cfg["w_a2_nd"] * vm[4] * nd1

    # A3: 4-item preopen light-chip continuous adjustment on L2 (kept for ablation)
    if "A3_light" in active_v2 and leg == "L2":
        r20 = _col_or_zero(df, "prev_ret_20d", 0.0)
        amt_p = _col_or_zero(df, "prev_amt_yi", 15.0)
        amtr = _col_or_zero(df, "prev_amt_ratio_20d", 1.5)
        op = _col_or_zero(df, "open_ret", 0.0)
        s_r20 = pdl.pwl(r20, [-0.05, 0.05, 0.30, 0.55, 0.95], [-0.3, 0.4, 0.5, 0.0, -0.5])
        s_amt = pdl.pwl(amt_p, [5.0, 15.0, 30.0, 60.0], [0.5, 0.4, 0.0, -0.5])
        s_act = pdl.pwl(amtr, [0.8, 1.3, 2.2, 3.0, 4.2], [-0.5, 0.6, 0.8, 0.0, -0.6])
        s_op = pdl.pwl(op, [-0.07, -0.02, 0.03, 0.055, 0.11], [-0.4, 0.4, 0.5, 0.0, -1.0])
        delta += cfg["w_a3_light"] * (0.20 * s_r20 + 0.25 * s_amt + 0.30 * s_act + 0.25 * s_op)

    # A4: Fake-inst interaction penalty (spike_fade x no 4Y PM base x low zsxq) on L2
    if "A4_fake" in active_v2 and leg == "L2":
        spf = _col_or_zero(df, "spike_fade_250d", 0.0)
        pm4 = _col_or_zero(df, "pm4y_q_ge1", 0.0)
        zr60 = _col_or_zero(df, "zsxq_rep_solid_60d", 0.0)
        sp_r = pdl.pwl(spf, [0.0, 1.0, 2.0, 3.0], [0.0, 0.6, 1.0, 1.25])
        no_pm = pdl.pwl(pm4, [0.0, 1.0, 2.0], [1.0, 0.35, 0.0])
        low_z = pdl.pwl(zr60, [0.0, 6.0, 15.0, 30.0], [1.0, 0.75, 0.25, 0.0])
        delta -= cfg["w_a4_fake"] * vm[5] * sp_r * no_pm * (0.35 + 0.65 * low_z)

    return delta


def build_v2_candidates(
    d: dict[str, Any],
    norm_stats: dict[str, tuple[float, float]],
    cfg: dict[str, float] | None = None,
    active_v2: set[str] | None = None,
    exit_mode: str = "v11_4b_hybrid",
    l3_select_mode: str = "batch_1125_1400",
    p_mult: np.ndarray | None = None,
    v2_mult: np.ndarray | None = None,
    return_all_scored: bool = False,
) -> pd.DataFrame:
    c = {**V2_CFG, **(cfg or {})}
    act_p = BASE_4IN1_ACT
    act_v2 = active_v2 if active_v2 is not None else set()
    pm = p_mult if p_mult is not None else np.ones(8, dtype=np.float64)
    vm = v2_mult if v2_mult is not None else np.ones(6, dtype=np.float64)
    thr_u = float(c["thr_uni"])
    frames = []

    # L1: Morning LowOpen
    l1 = d["l1"].copy()
    thr1, sd1 = norm_stats["L1"]
    l1["base_score"] = 70.0 + (l1["score_l1"].to_numpy(float) - thr1) / sd1 * 10.0
    l1["score_uni"] = l1["base_score"] + sc_base._compute_pillar_deltas(l1, "L1", c, act_p, pm)
    l1["ret_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_ret_030"], l1["simp_ret_030"]) if exit_mode == "v11_4b_hybrid" else (l1["t1_ret_030"] if exit_mode == "t1_close" else l1["simp_ret_030"])
    l1["ed_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_exit_date"], l1["simp_exit_date"]) if exit_mode == "v11_4b_hybrid" else (l1["t1_exit_date"] if exit_mode == "t1_close" else l1["simp_exit_date"])
    l1_f = l1 if return_all_scored else l1[l1["score_uni"] >= thr_u]
    frames.append(pd.DataFrame({
        "dt": l1_f["dt"], "exit_dt": l1_f["ed_use"], "hhmm": 925, "c6": l1_f["c6"],
        "name": l1_f["name"], "ret_gross": (1.0 + l1_f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": l1_f["score_uni"], "tie_bps": l1_f["prev_stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l1_f["adj_open"], "leg": "L1_LowOpen",
    }))

    # L2: Morning Inst
    l2 = d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0.0) >= 0.8].copy()
    thr2, sd2 = norm_stats["L2"]
    l2["base_score"] = 70.0 + (l2["score_l2"].to_numpy(float) - thr2) / sd2 * 10.0 + c["l2_shift"]
    sc2_arr = l2["base_score"].to_numpy(float) + sc_base._compute_pillar_deltas(l2, "L2", c, act_p, pm) + compute_v2_deltas(l2, "L2", c, act_v2 - {"A1_L2_bnd", "A3_L2_bnd"}, vm)
    if "A1_L2_bnd" in act_v2:
        el2 = sc2_arr >= thr_u
        n1 = compute_v2_deltas(l2, "L2", c, {"A1_L2_only"}, vm)
        sc2_arr = np.where(el2, np.maximum(sc2_arr + n1, thr_u + 0.01), sc2_arr)
    if "A3_L2_bnd" in act_v2:
        el2 = sc2_arr >= thr_u
        n3 = compute_v2_deltas(l2, "L2", c, {"A3_light"}, vm)
        sc2_arr = np.where(el2, np.maximum(sc2_arr + n3, thr_u + 0.01), sc2_arr)
    l2["score_uni"] = sc2_arr
    l2["ret_use"] = l2["t1_ret_030"] if exit_mode == "t1_close" else l2["simp_ret_030"]
    l2["ed_use"] = l2["t1_exit_date"] if exit_mode == "t1_close" else l2["simp_exit_date"]
    l2_f = l2 if return_all_scored else l2[l2["score_uni"] >= thr_u]
    frames.append(pd.DataFrame({
        "dt": l2_f["dt"], "exit_dt": l2_f["ed_use"], "hhmm": 925, "c6": l2_f["c6"],
        "name": l2_f["name"], "ret_gross": (1.0 + l2_f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": l2_f["score_uni"], "tie_bps": l2_f["stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l2_f["adj_open"], "leg": "L2_Inst",
    }))

    # L3: Intraday 5m
    l3 = d["l3"].copy()
    thr3, sd3 = norm_stats["L3"]
    l3["base_score"] = 70.0 + (l3["score_pruned"].to_numpy(float) - thr3) / sd3 * 10.0
    l3["score_uni"] = l3["base_score"] + sc_base._compute_pillar_deltas(l3, "L3", c, act_p, pm) + compute_v2_deltas(l3, "L3", c, act_v2, vm)
    l3["ret_use"] = l3["ret_t1_close"] if exit_mode == "t1_close" else l3["ret_ztride"]
    l3["ed_use"] = l3["exit_dt_t1"] if exit_mode == "t1_close" else l3["exit_dt_ztride"]
    l3_f = l3 if return_all_scored else l3[l3["score_uni"] >= thr_u].copy()
    if not return_all_scored:
        if l3_select_mode == "daily_top1":
            l3_f = l3_f.sort_values(["dt", "score_uni", "prev_stk_amt_mkt_bps"], ascending=[True, False, False]).drop_duplicates("dt", keep="first")
        elif l3_select_mode == "batch_1125_1400":
            l3_f = l3_f[l3_f["buy_bar_hhmm"] <= 1405].copy()
            l3_f["_batch"] = np.where(l3_f["buy_bar_hhmm"] <= 1125, 1125, 1400)
            l3_f = l3_f.sort_values(["dt", "_batch", "score_uni", "prev_stk_amt_mkt_bps"], ascending=[True, True, False, False]).drop_duplicates(["dt", "_batch"], keep="first")
    frames.append(pd.DataFrame({
        "dt": l3_f["dt"], "exit_dt": l3_f["ed_use"], "hhmm": l3_f["buy_bar_hhmm"].astype(int), "c6": l3_f["c6"],
        "name": l3_f["c6"], "ret_gross": l3_f["ret_use"],
        "score": l3_f["score_uni"], "tie_bps": l3_f["prev_stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l3_f["buy_ao"], "leg": "L3_Intraday5m",
    }))

    # L4: V1.1 DeepOpen
    l4 = d["l4"].copy()
    thr4, sd4 = norm_stats["L4"]
    l4["base_score"] = 70.0 + c["w_l4_v11"] * pm[7] * (l4["v11_score"].to_numpy(float) - thr4) / sd4 * 10.0
    l4["score_uni"] = l4["base_score"] + 0.5 * sc_base._compute_pillar_deltas(l4, "L4", c, act_p - {"P2_cross"}, pm)
    l4["ret_use"] = l4["v11_4b_ret_030"] if exit_mode == "v11_4b_hybrid" else (l4["t1_ret_030"] if exit_mode == "t1_close" else l4["simp_ret_030"])
    l4["ed_use"] = l4["v11_4b_exit_date"] if exit_mode == "v11_4b_hybrid" else (l4["t1_exit_date"] if exit_mode == "t1_close" else l4["simp_exit_date"])
    l4_f = l4 if return_all_scored else l4[l4["score_uni"] >= thr_u]
    frames.append(pd.DataFrame({
        "dt": l4_f["dt"], "exit_dt": l4_f["ed_use"], "hhmm": 925, "c6": l4_f["c6"],
        "name": l4_f["name"], "ret_gross": (1.0 + l4_f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": l4_f["score_uni"], "tie_bps": l4_f["stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l4_f["adj_open"], "leg": "L4_V11_DeepOpen",
    }))

    uni = pd.concat(frames, ignore_index=True)
    uni = uni.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    uni = uni.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    return uni

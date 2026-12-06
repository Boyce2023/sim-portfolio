#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_u31_scorers.py — Unified 4-leg continuous pwl() scorer with 5-pillar ablation switches (tuned_dof = 10 <= 15, zero ML)."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _u31_data_lib import DEV_HI, pwl  # noqa: E402

# 10 tunable DOFs (<= 15 limit for V3 logic track):
DEFAULT_CFG: dict[str, float] = {
    "w_p1_short": 2.2,     # 1. Pillar 1a: 1-3d healthy relay vs 5d crowded
    "w_p1_revive": 1.6,    # (ablated/pruned out in final)
    "w_p2_10to20": 2.2,    # 2. Pillar 2a: same-theme 10cm 2board+ & seal strength -> 20cm (L2/L3)
    "w_p2_yizi_siph": 1.2, # 3. Pillar 2b: 09:25 10cm yizi siphon penalty on L1 low-open
    "w_p3a_fund4y": 2.5,   # 4. Pillar 3a: 4Y Top50-PM + Fund>=2 whitelist x ZSXQ60 on L2 Inst
    "w_p3b_us_div": 3.5,   # (ablated/pruned out in final)
    "us_corr_cut": 0.18,   # (ablated/pruned out in final)
    "w_l4_v11": 1.0,       # 5. Pillar 4: astock2 V1.1 DeepOpen weight multiplier
    "l2_shift": 0.5,       # 6. Morning Inst leg priority offset
    "thr_uni": 70.0,       # 7. Global unified continuous entry threshold
}
# Note: Final Pruned model uses 7 active tuned DOFs (w_p1_short, w_p2_10to20, w_p2_yizi_siph,
# w_p3a_fund4y, w_l4_v11, l2_shift, thr_uni) + 3 base leg DEV scales = 10 <= 15!


def compute_dev_norm_stats(d: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Compute strictly 2025 DEV threshold & scale for L1, L2, L3, L4 (zero OOS leakage)."""
    l1_dev = d["l1"][d["l1"]["dt"] <= DEV_HI]["score_l1"].to_numpy(float)
    q_l1 = 1.0 - 48.0 / max(1.0, float(len(l1_dev)))
    thr_l1 = float(np.quantile(l1_dev, q_l1))
    sd_l1 = max(1.0, float(np.std(l1_dev)))

    l2_inst = d["l2_all"][(d["l2_all"]["dt"] <= DEV_HI) & (d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0) >= 0.8)]["score_l2"].to_numpy(float)
    thr_l2 = 4.5
    sd_l2 = max(1.0, float(np.std(l2_inst)))

    l3_dev = d["l3"][d["l3"]["dt"] <= DEV_HI]["score_pruned"].to_numpy(float)
    thr_l3 = float(np.quantile(l3_dev, 0.80))
    sd_l3 = max(1.0, float(np.std(l3_dev)))

    l4_dev = d["l4"][d["l4"]["dt"] <= DEV_HI]["v11_score"].to_numpy(float)
    thr_l4 = 76.0
    sd_l4 = max(1.0, float(np.std(l4_dev)))

    return {"L1": (thr_l1, sd_l1), "L2": (thr_l2, sd_l2), "L3": (thr_l3, sd_l3), "L4": (thr_l4, sd_l4)}


def _compute_pillar_deltas(df: pd.DataFrame, leg: str, cfg: dict[str, float], active: set[str], p_mult: np.ndarray | None = None) -> np.ndarray:
    pm = p_mult if p_mult is not None else np.ones(8, dtype=np.float64)
    n = len(df)
    delta = np.zeros(n, dtype=np.float64)

    # Pillar 1a: Short-term 1..5d continuity (2..3d healthy relay vs 5d crowded)
    if "P1_short" in active:
        act5 = df["kpl_active_5d"].fillna(0.0).to_numpy(float)
        mon5 = df["zsxq_mon_5d"].fillna(0.0).to_numpy(float)
        s_relay = pwl(act5, [0.0, 1.0, 2.5 * pm[0], 4.0, 5.0], [-0.4, 0.3, 1.0, 0.0, -1.0])
        s_flow = pwl(mon5, [-0.02, 0.0, 0.015 * pm[1]], [-0.8, 0.0, 1.0])
        delta += cfg["w_p1_short"] * pm[2] * (0.65 * s_relay + 0.35 * s_flow)

    # Pillar 1b: Medium-term 30..120d old-theme revival memory
    if "P1_revive" in active:
        hp = df["hist_peak_zt_30_120"].fillna(0.0).to_numpy(float)
        cool = df["cool_zt_days"].fillna(0.0).to_numpy(float)
        rev_sig = pwl(hp, [0.0, 2.0, 4.0, 8.0], [-0.8, 0.0, 0.8, 1.2]) * pwl(cool, [0.0, 3.0, 10.0, 25.0], [0.2, 0.8, 1.0, 1.0])
        delta += cfg["w_p1_revive"] * rev_sig

    # Pillar 2: Cross-board 10cm -> 20cm resonance
    if "P2_cross" in active:
        c2p = df["t1_10cm_2plus_cnt"].fillna(0.0).to_numpy(float)
        seal = df["t1_10cm_seal_mean"].fillna(0.0).to_numpy(float)
        yz09 = df["t0_0925_10cm_yizi_cnt"].fillna(0.0).to_numpy(float)
        if leg in ("L2", "L3"):
            cb_sc = 0.7 * pwl(c2p, [0.0, 1.0, 3.0 * pm[3], 6.0], [-0.6, 0.6, 1.0, 1.2]) + 0.3 * pwl(seal, [0.0, 0.15, 0.40], [-0.2, 0.5, 1.0])
            delta += cfg["w_p2_10to20"] * pm[4] * cb_sc
        else:
            delta -= cfg["w_p2_yizi_siph"] * pm[5] * pwl(yz09, [0.0, 1.0, 3.0], [0.0, 0.6, 1.2])

    # Pillar 3a: 4Y Top50-PM + Fund>=2 whitelist x ZSXQ60 x mcap
    if ("P3a_fund4y" in active) or ("P3a_L2" in active and leg == "L2"):
        pm4 = df["pm4y_q_ge1"].fillna(0.0).to_numpy(float)
        f4 = df["fund4y_q_ge2"].fillna(0.0).to_numpy(float)
        zr60 = df["zsxq_rep_solid_60d"].fillna(0.0).to_numpy(float) if "zsxq_rep_solid_60d" in df.columns else df["is_sol_60d"].fillna(0.0).to_numpy(float)
        m_pct = df["mcap_pct_20cm"].fillna(0.5).to_numpy(float)
        pm_sc = pwl(pm4, [0.0, 1.0, 2.0, 5.0, 10.0], [-0.8, -0.3, 0.8, 1.2, 1.4])
        f4_sc = pwl(f4, [0.0, 2.0, 6.0, 12.0], [-1.2, 0.0, 0.5, 0.8])
        z_mult = pwl(zr60, [0.0, 3.0, 10.0], [0.4, 0.9, 1.2]) * (0.6 + 0.6 * m_pct)
        delta += cfg["w_p3a_fund4y"] * pm[6] * (0.7 * pm_sc + 0.3 * f4_sc) * z_mult

    # Pillar 3b: US tech bear selective dynamic-corr diversion (never hardcode industry names)
    if ("P3b_usdiv" in active) or ("P3b_Morn" in active and leg in ("L1", "L2")):
        smh_ma = df["smh_vs_ma20"].fillna(0.0).to_numpy(float)
        smh_dd = df["smh_dd20"].fillna(0.0).to_numpy(float)
        ucorr = df["dyn_us_corr_60d"].fillna(0.0).to_numpy(float)
        mkt_vol = df["mkt_amt_ratio_20d"].fillna(1.0).to_numpy(float)
        bear_sev = pwl(smh_ma, [-0.09, -0.025, 0.0], [1.0, 0.5, 0.0]) * pwl(smh_dd, [-0.15, -0.06, -0.02], [1.0, 0.5, 0.0])
        corr_mult = pwl(ucorr, [-0.10, cfg["us_corr_cut"], 0.45], [0.0, 0.5, 1.4])
        dom_shield = np.where((ucorr < cfg["us_corr_cut"]) & (mkt_vol >= 0.98) & (bear_sev > 0), 1.0, 0.0)
        if leg == "L3":
            delta += cfg["w_p3b_us_div"] * bear_sev * (0.8 * dom_shield - 0.5 * corr_mult)
        else:
            delta -= cfg["w_p3b_us_div"] * bear_sev * corr_mult
            delta += 0.6 * bear_sev * dom_shield

    return delta


def build_unified_candidates(
    d: dict[str, Any],
    norm_stats: dict[str, tuple[float, float]],
    cfg: dict[str, float] | None = None,
    active_pillars: set[str] | None = None,
    exit_mode: str = "v11_4b_hybrid",  # "t1_close" | "simp_ztride" | "v11_4b_hybrid"
    l3_select_mode: str = "batch_1125_1400",  # "fifo_all" | "batch_1125_1400" | "daily_top1"
    include_l4: bool = True,
    p_mult: np.ndarray | None = None,
    return_all_scored: bool = False,
) -> pd.DataFrame:
    """Build unified 20cm candidate dataframe across Legs 1, 2, 3 (+ optional Leg 4 V1.1)."""
    c = {**DEFAULT_CFG, **(cfg or {})}
    act = active_pillars if active_pillars is not None else set()
    pm = p_mult if p_mult is not None else np.ones(8, dtype=np.float64)

    frames = []

    # Leg 1: Morning low-open continuous
    l1 = d["l1"].copy()
    thr1, sd1 = norm_stats["L1"]
    l1["base_score"] = 70.0 + (l1["score_l1"].to_numpy(float) - thr1) / sd1 * 10.0
    l1["score_uni"] = l1["base_score"] + _compute_pillar_deltas(l1, "L1", c, act, pm)
    if exit_mode == "t1_close":
        l1["ret_use"] = l1["t1_ret_030"]; l1["ed_use"] = l1["t1_exit_date"]
    elif exit_mode == "v11_4b_hybrid":
        l1["ret_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_ret_030"], l1["simp_ret_030"])
        l1["ed_use"] = np.where(l1["open_ret"].between(-0.10, -0.03), l1["v11_4b_exit_date"], l1["simp_exit_date"])
    else:
        l1["ret_use"] = l1["simp_ret_030"]; l1["ed_use"] = l1["simp_exit_date"]
    l1_f = l1 if return_all_scored else l1[l1["score_uni"] >= c["thr_uni"]]
    frames.append(pd.DataFrame({
        "dt": l1_f["dt"], "exit_dt": l1_f["ed_use"], "hhmm": 925, "c6": l1_f["c6"],
        "name": l1_f["name"], "ret_gross": (1.0 + l1_f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": l1_f["score_uni"], "tie_bps": l1_f["prev_stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l1_f["adj_open"], "leg": "L1_LowOpen",
    }))

    # Leg 2: Morning Inst (>= 0.8yi, continuous Pillar 3a boost)
    l2 = d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0.0) >= 0.8].copy()
    thr2, sd2 = norm_stats["L2"]
    l2["base_score"] = 70.0 + (l2["score_l2"].to_numpy(float) - thr2) / sd2 * 10.0 + c["l2_shift"]
    l2["score_uni"] = l2["base_score"] + _compute_pillar_deltas(l2, "L2", c, act, pm)
    if exit_mode == "t1_close":
        l2["ret_use"] = l2["t1_ret_030"]; l2["ed_use"] = l2["t1_exit_date"]
    else:
        l2["ret_use"] = l2["simp_ret_030"]; l2["ed_use"] = l2["simp_exit_date"]
    l2_f = l2 if return_all_scored else l2[l2["score_uni"] >= c["thr_uni"]]
    frames.append(pd.DataFrame({
        "dt": l2_f["dt"], "exit_dt": l2_f["ed_use"], "hhmm": 925, "c6": l2_f["c6"],
        "name": l2_f["name"], "ret_gross": (1.0 + l2_f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": l2_f["score_uni"], "tie_bps": l2_f["stk_amt_mkt_bps"].fillna(0.0),
        "buy_ao": l2_f["adj_open"], "leg": "L2_Inst",
    }))

    # Leg 3: Intraday 5m
    l3 = d["l3"].copy()
    thr3, sd3 = norm_stats["L3"]
    l3["base_score"] = 70.0 + (l3["score_pruned"].to_numpy(float) - thr3) / sd3 * 10.0
    l3["score_uni"] = l3["base_score"] + _compute_pillar_deltas(l3, "L3", c, act, pm)
    if exit_mode == "t1_close":
        l3["ret_use"] = l3["ret_t1_close"]; l3["ed_use"] = l3["exit_dt_t1"]
    else:
        l3["ret_use"] = l3["ret_ztride"]; l3["ed_use"] = l3["exit_dt_ztride"]
    l3_f = l3 if return_all_scored else l3[l3["score_uni"] >= c["thr_uni"]].copy()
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

    # Leg 4: astock2 V1.1 DeepOpen
    if include_l4 and ("P4_v11" in act):
        l4 = d["l4"].copy()
        thr4, sd4 = norm_stats["L4"]
        l4["base_score"] = 70.0 + c["w_l4_v11"] * pm[7] * (l4["v11_score"].to_numpy(float) - thr4) / sd4 * 10.0
        l4["score_uni"] = l4["base_score"] + 0.5 * _compute_pillar_deltas(l4, "L4", c, act - {"P2_cross"}, pm)
        if exit_mode == "t1_close":
            l4["ret_use"] = l4["t1_ret_030"]; l4["ed_use"] = l4["t1_exit_date"]
        elif exit_mode == "v11_4b_hybrid":
            l4["ret_use"] = l4["v11_4b_ret_030"]; l4["ed_use"] = l4["v11_4b_exit_date"]
        else:
            l4["ret_use"] = l4["simp_ret_030"]; l4["ed_use"] = l4["simp_exit_date"]
        l4_f = l4 if return_all_scored else l4[l4["score_uni"] >= c["thr_uni"]]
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

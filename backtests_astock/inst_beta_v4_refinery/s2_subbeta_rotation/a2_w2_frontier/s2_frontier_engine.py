#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_frontier_engine.py
Core 4-State Cross-Domain Simulation Engine for Strategy 2 (V4-S2-A2-W2Frontier).
Strictly causal open-executable simulation matching `s2_final_redteam_gatekeeper.py` 1:1.
Supports:
  - State-differentiated scoring across W2A 8 sub-pillars + W1A SW2/SW3 DNA + W0-3 3-layer + PM new faces
  - State-differentiated entry concentration (Slots 1/2/3/4), score thresholds, & open-gap filters
  - State-differentiated AsymTail + Ratchet Lock + W6_Sniper + IndRep P95 exits
  - Dual-Rail (Shield x Burst) portfolio blending & Leave-One-Out ablations
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import S2FrontierEnv, cost_pair


def _eval_w6_and_ind(env: S2FrontierEnv, t: int, j: int, ret_c: float, c_t: float, use_w6: bool, use_ind: bool) -> tuple[bool, str]:
    """Strictly causal EOD T evaluation of W6_Sniper blow-off + W1A SW2 IndRep 95th escape."""
    if t >= 2647:
        return False, ""
    if use_ind:
        s2_id = int(env.sw2[t, j])
        if 0 <= s2_id < env.w1a_sw2["ind_rep_crowding_p95_flag"].shape[1]:
            esc = float(np.nan_to_num(env.w1a_sw2["ind_rep_crowding_escape_alarm"][t, s2_id], nan=0.0))
            p95 = float(np.nan_to_num(env.w1a_sw2["ind_rep_crowding_p95_flag"][t, s2_id], nan=0.0))
            if esc >= 1.0 and ret_c >= 0.05:
                return True, "IND_REP_ESCAPE"
            if p95 >= 1.0 and ret_c >= 0.20 and not env.ab10[t, j]:
                return True, "IND_REP_P95_BRK"
    if not use_w6:
        return False, ""

    w6 = env.w6
    xq5 = int(w6["xq_cnt_5d"][t, j])
    gb5 = int(w6["gb_cnt_5d"][t, j])
    gb_euph = float(w6["gb_euph_ratio_5d"][t, j])
    turn = float(w6["turn"][t, j])
    amt_r = float(np.nan_to_num(w6["amt_ratio_20d"][t, j], nan=1.0))
    ret10 = float(np.nan_to_num(w6["ret_10d"][t, j], nan=0.0))
    ret30 = float(np.nan_to_num(w6["ret_30d"][t, j], nan=0.0))
    ret60 = float(np.nan_to_num(w6["ret_60d"][t, j], nan=0.0))
    ush = float(np.nan_to_num(w6["upper_shadow_pct"][t, j], nan=0.0))
    pm_n = int(w6["pm_n_hold"][t, j])
    pm_chg = float(w6["pm_weight_chg_pp"][t, j])
    gm_qoq = float(w6["gm_q_qoq"][t, j])
    cl_qoq = float(w6["contract_liab_qoq_pit"][t, j])
    obc = int(w6["open_board_count"][t, j])
    late14 = int(w6["late_seal_1400"][t, j])
    r1 = float(c_t / env.ac_ff[t - 1, j] - 1.0) if (t > 0 and np.isfinite(env.ac_ff[t - 1, j]) and env.ac_ff[t - 1, j] > 0) else 0.0
    below_ma10 = not bool(env.ab10[t, j])

    pm_cut = (pm_n >= 1) and (pm_chg < -1.0)
    fund_crack = (np.isfinite(gm_qoq) and gm_qoq < -0.015) or (np.isfinite(cl_qoq) and cl_qoq < -0.10)

    if (xq5 >= 2) and ((amt_r >= 2.0) or (r1 <= -0.02) or (ush >= 0.03) or (turn >= 0.10)):
        return True, "W6_XQ_CLIMAX"
    if (ret60 >= 1.00 or ret_c >= 0.45) and (amt_r >= 2.5) and (r1 <= -0.04):
        return True, "W6_CLIMAX_DUMP"
    if (obc == 1 and amt_r >= 2.5 and (ret_c >= 0.25 or ret60 >= 0.80)) or (late14 == 1 and ret_c >= 0.35):
        return True, "W6_ZT_EXHAUST"
    if (gb5 >= 3) and (gb_euph >= 0.25) and ((r1 <= -0.02) or (turn >= 0.10) or below_ma10):
        return True, "W6_GB_EUPH"
    if (pm_cut and below_ma10) or (fund_crack and below_ma10 and turn >= 0.08):
        return True, "W6_PM_FUND_BRK"
    if (ret10 >= 0.65 or ret30 >= 1.35) and (r1 <= -0.02) and (turn >= 0.10):
        return True, "W6_ANOM_COOL"
    return False, ""


def _score_mode_candidates(
    env: S2FrontierEnv,
    t_sig: int,
    t_cur: int,
    mode: str,
    cands: np.ndarray,
    cfg: dict,
    abl: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute strictly causal stock + sector scores for the given regime operating mode.
    Returns sorted (candidate_indices, scores) filtered by hygiene, open-gap, & score_min.
    """
    if len(cands) == 0 or t_sig >= 2647:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

    use_w1a_desoe = abl.get("use_w1a_desoe", True)
    use_w03 = abl.get("use_w03", True)
    use_ind_veto = abl.get("use_ind_veto", True)
    use_pm_new = abl.get("use_pm_new", True)
    use_pm_fund = abl.get("use_pm_fund", True)
    use_fwd_order = abl.get("use_fwd_order", True)
    use_val_scis = abl.get("use_val_scis", True)
    use_cap_ldr = abl.get("use_cap_ldr", True)
    use_nf_anti = abl.get("use_nf_anti", True)
    use_def_tech = abl.get("use_def_tech", True)
    use_sw_br = abl.get("use_sw_br", True)
    use_d7 = abl.get("use_d7", True)

    # Pull W1A SW2/SW3 sector attributes strictly at t_sig
    sw2_des20 = np.nan_to_num(env.w1a_sw2["desoe_strength_20d"][t_sig], nan=0.0)
    sw2_pma20 = np.nan_to_num(env.w1a_sw2["pct_above_ma20"][t_sig], nan=0.5)
    sw2_pmac5 = np.nan_to_num(env.w1a_sw2["pct_above_ma20_chg5d"][t_sig], nan=0.0)
    sw2_fl120 = np.nan_to_num(env.w1a_sw2["flash_share_120d"][t_sig], nan=0.0)
    sw2_ovsh = np.nan_to_num(env.w1a_sw2["overnight_share"][t_sig], nan=0.0)
    sw2_brfc = np.nan_to_num(env.w1a_sw2["broker_first_cov_share"][t_sig], nan=0.0)
    sw2_l3 = np.nan_to_num(env.w1a_sw2["inst_lead_minus_retail_lag_3layer"][t_sig], nan=0.0)
    sw2_gold = np.nan_to_num(env.w1a_sw2["early_inst_golden_flag"][t_sig], nan=0.0)
    sw2_rlag = np.nan_to_num(env.w1a_sw2["retail_lag_pct_rank"][t_sig], nan=0.5)
    sw2_p95 = np.nan_to_num(env.w1a_sw2["ind_rep_crowding_p95_flag"][t_sig], nan=0.0)
    sw2_esc = np.nan_to_num(env.w1a_sw2["ind_rep_crowding_escape_alarm"][t_sig], nan=0.0)
    sw2_sr20 = np.nan_to_num(env.w1a_sw2["ex_top3_ew_ret_20d"][t_sig], nan=0.0)
    sw2_n2y = np.nan_to_num(env.w1a_sw2["n_stocks_amt20_ge2y"][t_sig], nan=0.0)

    sw2_elig = (sw2_n2y >= 3)
    if use_ind_veto:
        sw2_elig = sw2_elig & (sw2_esc < 1.0) & (~((sw2_p95 >= 1.0) & (sw2_rlag >= 0.70))) & (sw2_rlag < 0.88)

    sw2_score_vec = (
        (0.35 * np.clip(sw2_des20 * 3.0, -0.5, 1.5) if use_w1a_desoe else 0.0)
        + 0.15 * np.clip(sw2_pmac5 * 4.0, -0.3, 0.8)
        + ((0.25 * np.clip(sw2_l3, -0.5, 1.5) + 0.20 * sw2_gold + 0.15 * np.clip(sw2_brfc * 5.0, 0.0, 1.0)
            + 0.15 * np.clip(sw2_fl120 * 40.0, 0.0, 1.0) + 0.10 * np.clip(sw2_ovsh * 2.0, 0.0, 0.8)) if use_w03 else 0.0)
    )

    s2_ids = env.sw2[t_sig, cands]
    s3_ids = env.sw3[t_sig, cands]
    k2 = sw2_des20.shape[0]
    k3 = env.w1a_sw3["desoe_strength_20d"].shape[1]
    s2c = np.clip(s2_ids, 0, k2 - 1)
    s3c = np.clip(s3_ids, 0, k3 - 1)
    has_s2 = (s2_ids >= 0) & (s2_ids != env.sv["unk2"])
    has_s3 = (s3_ids >= 0) & (s3_ids != env.sv["unk3"])

    des2 = np.where(has_s2, sw2_des20[s2c], 0.0) if use_w1a_desoe else np.zeros(len(cands))
    des3 = np.where(has_s3, np.nan_to_num(env.w1a_sw3["desoe_strength_20d"][t_sig, s3c], nan=0.0), 0.0) if use_w1a_desoe else np.zeros(len(cands))
    sr20 = np.where(has_s2, sw2_sr20[s2c], 0.0)
    pma20 = np.where(has_s2, sw2_pma20[s2c], 0.5)
    pma_c5 = np.where(has_s2, sw2_pmac5[s2c], 0.0)
    n2y = np.where(has_s2, sw2_n2y[s2c], 0.0)
    fl120 = np.where(has_s2, sw2_fl120[s2c], 0.0) if use_w03 else np.zeros(len(cands))
    ovsh = np.where(has_s2, sw2_ovsh[s2c], 0.0) if use_w03 else np.zeros(len(cands))
    brfc = np.where(has_s2, sw2_brfc[s2c], 0.0) if use_w03 else np.zeros(len(cands))
    l3 = np.where(has_s2, sw2_l3[s2c], 0.0) if use_w03 else np.zeros(len(cands))
    gold = np.where(has_s2, sw2_gold[s2c], 0.0) if use_w03 else np.zeros(len(cands))
    rlag = np.where(has_s2, sw2_rlag[s2c], 0.5) if use_w03 else np.full(len(cands), 0.5)
    p95 = np.where(has_s2, sw2_p95[s2c], 0.0)
    esc = np.where(has_s2, sw2_esc[s2c], 0.0)

    # Stock-level open gap (strictly causal at t_cur 09:25 open) & technicals at t_sig
    ao_c = env.ao[t_cur, cands]
    ac_prev = env.ac_ff[t_sig, cands]
    gap = np.where((ac_prev > 0) & np.isfinite(ao_c), ao_c / ac_prev - 1.0, 999.0)
    gap_lo = float(cfg.get("gap_lo", -0.04))
    gap_hi = float(cfg.get("gap_hi", 0.055))
    gap_ok = (gap >= gap_lo) & (gap <= gap_hi)

    pe_v = env.pe[t_sig, cands]
    fmv_v = np.nan_to_num(env.fmv[t_sig, cands], nan=50.0)
    r5_v = np.nan_to_num(env.r5[t_sig, cands], nan=0.0)
    r20_v = np.nan_to_num(env.r20[t_sig, cands], nan=0.0)
    ab20_v = env.ab20[t_sig, cands]
    ab10_v = env.ab10[t_sig, cands]
    mid_bell = np.exp(-0.5 * ((np.log1p(np.maximum(fmv_v, 10.0)) - np.log1p(220.0)) / 0.85) ** 2)

    # Pull 8 orthogonal float16 sub-pillars
    p_pm = np.asarray(env.pillars["pm_fund"][t_sig, cands], np.float64) if use_pm_fund else np.zeros(len(cands))
    p_ord = np.asarray(env.pillars["fwd_order"][t_sig, cands], np.float64) if use_fwd_order else np.zeros(len(cands))
    p_val = np.asarray(env.pillars["val_scis"][t_sig, cands], np.float64) if use_val_scis else np.zeros(len(cands))
    p_cap = np.asarray(env.pillars["cap_ldr"][t_sig, cands], np.float64) if use_cap_ldr else np.zeros(len(cands))
    p_nf = np.asarray(env.pillars["nf_anti"][t_sig, cands], np.float64) if use_nf_anti else np.zeros(len(cands))
    p_def = np.asarray(env.pillars["def_tech"][t_sig, cands], np.float64) if use_def_tech else np.zeros(len(cands))
    p_br = np.asarray(env.pillars["sw_br"][t_sig, cands], np.float64) if use_sw_br else np.zeros(len(cands))
    p_d7 = np.asarray(env.pillars["d7_cat"][t_sig, cands], np.float64) if (use_d7 and t_sig >= env.i21_ev) else np.zeros(len(cands))
    pm_new = ((env.pm_new_entry[t_sig, cands] > 0) | (env.pm_heavy_add[t_sig, cands] > 0)).astype(np.float64) if use_pm_new else np.zeros(len(cands))

    no_overheat = np.ones(len(cands), dtype=bool)
    if use_ind_veto:
        no_overheat = (esc < 1.0) & (~((p95 >= 1.0) & (rlag >= 0.70))) & (rlag < 0.88)

    sec_sc = (
        0.35 * np.clip(des2 * 3.0, -0.5, 1.5)
        + 0.20 * np.clip(des3 * 3.0, -0.5, 1.5)
        + 0.15 * np.clip(pma_c5 * 4.0, -0.3, 0.8)
        + 0.25 * np.clip(l3, -0.5, 1.5)
        + 0.20 * gold
        + 0.15 * np.clip(brfc * 5.0, 0.0, 1.0)
        + 0.15 * np.clip(fl120 * 40.0, 0.0, 1.0)
        + 0.10 * np.clip(ovsh * 2.0, 0.0, 0.8)
    )

    def _top_k_sw2_mask(elig_arr: np.ndarray, k_top: int) -> np.ndarray:
        if k_top <= 0 or k_top >= k2:
            return np.ones(len(cands), dtype=bool)
        elig_ids = np.flatnonzero(elig_arr & (np.arange(k2) != env.sv["unk2"]))
        if len(elig_ids) == 0:
            return np.zeros(len(cands), dtype=bool)
        top_ids = elig_ids[np.argsort(-sw2_score_vec[elig_ids])[:k_top]]
        return np.isin(s2_ids, top_ids)

    if mode == "MODE_1_UNIPOLAR":
        mc = cfg.get("m1", {})
        pe_max = float(mc.get("pe_max", 90.0))
        r20_max = float(mc.get("r20_max", 0.18))
        r5_max = float(mc.get("r5_max", 0.06))
        pma_min = float(mc.get("pma_min", 0.40))
        sc_min = float(mc.get("score_min", 0.35))
        use_sec = bool(mc.get("use_sec_gate", True))
        top_k_sw2 = int(mc.get("top_k_sw2", 0))
        w_sec = float(mc.get("w_sec", 0.45))
        w_mid = float(mc.get("w_mid", 0.0))
        w_pm = float(mc.get("w_pm", 1.15))
        w_ord = float(mc.get("w_ord", 1.00))
        w_cap = float(mc.get("w_cap", 0.55))
        w_val = float(mc.get("w_val", 0.40))
        w_nf = float(mc.get("w_nf", 0.30))
        w_br = float(mc.get("w_br", 0.0))
        w_d7 = float(mc.get("w_d7", 0.65))

        sw2_pool_ok = sw2_elig & (sw2_sr20 >= -0.05) & (sw2_sr20 <= 0.22) & (sw2_pma20 >= pma_min)
        top_sw2_ok = _top_k_sw2_mask(sw2_pool_ok, top_k_sw2)
        sec_ok = (n2y >= 3) & no_overheat & ((~use_sec) | ((sr20 >= -0.05) & (sr20 <= 0.22) & (pma20 >= pma_min))) & top_sw2_ok
        stk_ok = gap_ok & (pe_v > 0) & (pe_v < pe_max) & ab20_v & (r5_v <= r5_max) & (r20_v <= r20_max)
        mask = sec_ok & stk_ok
        sc = (
            w_pm * p_pm + w_ord * p_ord + w_cap * p_cap + w_val * p_val + w_nf * p_nf + w_br * p_br + w_d7 * p_d7 + 0.20 * pm_new
            + w_mid * (mid_bell - 0.5) + w_sec * sec_sc
        )

    elif mode == "MODE_2A_BULL":
        mc = cfg.get("m2a", {})
        pe_max = float(mc.get("pe_max", 80.0))
        r20_max = float(mc.get("r20_max", 0.16))
        r5_max = float(mc.get("r5_max", 0.05))
        sc_min = float(mc.get("score_min", 0.30))
        top_k_sw2 = int(mc.get("top_k_sw2", 0))
        w_sec = float(mc.get("w_sec", 0.40))
        w_mid = float(mc.get("w_mid", 0.0))
        w_pm = float(mc.get("w_pm", 1.10))
        w_ord = float(mc.get("w_ord", 0.90))
        w_cap = float(mc.get("w_cap", 0.60))
        w_val = float(mc.get("w_val", 0.55))
        w_nf = float(mc.get("w_nf", 0.35))
        w_br = float(mc.get("w_br", 0.0))
        w_d7 = float(mc.get("w_d7", 0.60))

        sw2_pool_ok = sw2_elig & (sw2_sr20 >= -0.05) & (sw2_sr20 <= 0.20) & (sw2_pma20 >= 0.38)
        top_sw2_ok = _top_k_sw2_mask(sw2_pool_ok, top_k_sw2)
        sec_ok = (n2y >= 3) & no_overheat & (sr20 >= -0.05) & (sr20 <= 0.20) & (pma20 >= 0.38) & top_sw2_ok
        stk_ok = gap_ok & (pe_v > 0) & (pe_v < pe_max) & ab20_v & (r5_v <= r5_max) & (r20_v <= r20_max)
        mask = sec_ok & stk_ok
        sc = (
            w_pm * p_pm + w_ord * p_ord + w_cap * p_cap + w_val * p_val + w_nf * p_nf + w_br * p_br + w_d7 * p_d7 + 0.18 * pm_new
            + w_mid * (mid_bell - 0.5) + w_sec * sec_sc
        )

    elif mode == "MODE_2B_CHOP":
        mc = cfg.get("m2b", {})
        pe_max = float(mc.get("pe_max", 70.0))
        r20_max = float(mc.get("r20_max", 0.10))
        r5_max = float(mc.get("r5_max", 0.04))
        sc_min = float(mc.get("score_min", 0.40))
        top_k_sw2 = int(mc.get("top_k_sw2", 0))

        sw2_pool_ok = sw2_elig & (sw2_sr20 <= 0.12)
        top_sw2_ok = _top_k_sw2_mask(sw2_pool_ok, top_k_sw2)
        sec_ok = (n2y >= 3) & no_overheat & (sr20 <= 0.12) & top_sw2_ok
        stk_ok = gap_ok & (pe_v > 0) & (pe_v < pe_max) & (r5_v <= r5_max) & (r20_v <= r20_max)
        if mc.get("req_ab20", False):
            stk_ok = stk_ok & ab20_v
        mask = sec_ok & stk_ok
        sc = (
            0.70 * p_pm + 0.85 * p_ord + 0.80 * p_val + 0.70 * p_nf + 0.80 * p_def + 0.75 * p_d7 + 0.15 * pm_new
            + 0.35 * sec_sc
        )

    elif mode in ("MODE_3_PHARMA", "MODE_3_CONS", "MODE_3_DIV"):
        mc = cfg.get("m3", {})
        sc_min = float(mc.get("score_min", -0.10))
        if mode == "MODE_3_PHARMA":
            sec_m = (env.sw1[t_sig, cands] == env.m1["医药生物"])
        elif mode == "MODE_3_CONS":
            sec_m = np.isin(env.sw1[t_sig, cands], [env.m1["食品饮料"], env.m1["家用电器"]])
        else:
            sec_m = np.isin(env.sw1[t_sig, cands], [env.m1["银行"], env.m1["煤炭"], env.m1["公用事业"], env.m1["石油石化"]])
        stk_ok = gap_ok & sec_m & (pe_v > 0) & (pe_v < 85.0) & (r5_v <= 0.045)
        mask = stk_ok
        sc = 1.00 * p_pm + 0.90 * p_ord + 0.80 * p_br + 0.65 * p_cap + 0.40 * p_val + 0.15 * pm_new

    elif mode == "MODE_TMT_OVERSOLD":
        mc = cfg.get("mtmt", {})
        sc_min = float(mc.get("score_min", 0.30))
        tmt_ids = [env.m1["电子"], env.m1["通信"], env.m1["计算机"], env.m1["传媒"]]
        sec_m = np.isin(env.sw1[t_sig, cands], tmt_ids)
        stk_ok = gap_ok & sec_m & no_overheat & (pe_v > 0) & (pe_v < 120.0) & (r5_v <= 0.05) & (r20_v <= 0.05)
        if mc.get("req_ab10", False):
            stk_ok = stk_ok & ab10_v
        mask = stk_ok
        sc = (
            1.15 * p_def + 0.95 * p_val + 0.85 * p_ord + 0.70 * p_nf + 0.55 * p_pm + 0.55 * p_br + 0.60 * p_d7
            + 0.40 * sec_sc
        )

    else:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

    mask = mask & (sc >= sc_min)
    idx_ok = np.flatnonzero(mask)
    if len(idx_ok) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    sel_j = cands[idx_ok]
    sel_sc = sc[idx_ok]
    ord_i = np.argsort(-sel_sc, kind="mergesort")
    return sel_j[ord_i].astype(np.int32), sel_sc[ord_i].astype(np.float64)


def simulate_s2_frontier(
    env: S2FrontierEnv,
    cfg: dict,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    abl: dict | None = None,
) -> dict:
    """
    Strictly causal daily-MTM open-executable portfolio simulator.
    Guarantees total active alloc_frac <= 1.0 on every day, matching gatekeeper.py 1:1.
    """
    ab = dict(abl or {})
    use_w6 = bool(ab.get("use_w6", cfg.get("use_w6", True)))
    use_ind_exit = bool(ab.get("use_ind_exit", cfg.get("use_ind_exit", True)))

    T = env.T
    dates = env.dates
    sw2_names = env.sv["sw2"]
    states = env.states
    s3_sub = env.s3_sub
    tmt_ov = env.tmt_ov_gate
    tmt_r20 = env.tmt_ret20_t1

    slots_cfg = cfg.get("slots", {})
    exits_cfg = cfg.get("exits", {})
    enable_m2a = bool(ab.get("enable_m2a", cfg.get("enable_m2a", True)))
    enable_m2b = bool(ab.get("enable_m2b", cfg.get("enable_m2b", True)))
    enable_m3 = bool(ab.get("enable_m3", cfg.get("enable_m3", True)))
    enable_mtmt = bool(ab.get("enable_mtmt", cfg.get("enable_mtmt", False)))
    mtmt_in_bear = bool(cfg.get("mtmt_in_bear", False))
    mtmt_stab_r5 = float(cfg.get("mtmt_stab_r5", -99.0))
    bear_cut_weak = bool(ab.get("bear_cut_weak", cfg.get("bear_cut_weak", False)))

    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    last_entry_by_mode: dict[str, int] = {}

    daily_nav = np.ones(T, dtype=np.float64)
    nav_cur = 1.0

    for t in range(T):
        d_cur = str(dates[t])
        daily_pnl = 0.0

        # 1. Process exits scheduled for today's open (or DELIST_END / DtDefer)
        if t > 0:
            still = []
            for p in positions:
                j = p["j"]
                li = int(env.last_idx[j])
                if p["pending_exit"]:
                    can_sell = bool(env.sell_ok[t, j])
                    is_delist = (li >= 0 and t >= li)
                    if can_sell or is_delist:
                        if can_sell and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0:
                            px_x = float(env.ao[t, j])
                            rsn_fin = p["exit_reason"]
                        else:
                            px_x = float(env.ac_ff[min(t, max(0, li)), j])
                            rsn_fin = "DELIST_END"
                        px_net = px_x * (1.0 - sell_cost)
                        r_d = px_net / max(p["prev_val"], 1e-12) - 1.0
                        daily_pnl += p["alloc_frac"] * r_d
                        ret_tot = px_net / p["entry_px"] - 1.0
                        trades.append({
                            "config_id": cfg.get("config_id", "S2_FRONTIER"),
                            "signal_date": str(dates[p["signal_t"]]),
                            "entry_date": str(dates[p["entry_t"]]),
                            "exit_date": d_cur,
                            "ticker": str(env.tickers[j]),
                            "name": str(env.tickers[j]),
                            "sw2": p["sw2_name"],
                            "state": p["entry_state"],
                            "mode": p["mode"],
                            "hold_days": t - p["entry_t"],
                            "reason": rsn_fin,
                            "alloc_frac": round(p["alloc_frac"], 6),
                            "ret": round(float(ret_tot), 6),
                            "score": round(p["score"], 4),
                            "dt_defer_days": int(p["dt_defer_days"]),
                        })
                        cooldown_until[j] = t + (2 if rsn_fin.startswith(("Fixed", "ASYM_BASE", "RATCHET")) else 4)
                    else:
                        p["dt_defer_days"] += 1
                        px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
                        r_d = px_c / max(p["prev_val"], 1e-12) - 1.0
                        daily_pnl += p["alloc_frac"] * r_d
                        p["prev_val"] = px_c
                        still.append(p)
                else:
                    still.append(p)
            positions = still

        # 2. If last day of sample, force EOD_OPEN close on all open positions
        if t == T - 1:
            for p in positions:
                j = p["j"]
                px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
                px_net = px_c * (1.0 - sell_cost)
                r_d = px_net / max(p["prev_val"], 1e-12) - 1.0
                daily_pnl += p["alloc_frac"] * r_d
                ret_tot = px_net / p["entry_px"] - 1.0
                trades.append({
                    "config_id": cfg.get("config_id", "S2_FRONTIER"),
                    "signal_date": str(dates[p["signal_t"]]),
                    "entry_date": str(dates[p["entry_t"]]),
                    "exit_date": d_cur,
                    "ticker": str(env.tickers[j]),
                    "name": str(env.tickers[j]),
                    "sw2": p["sw2_name"],
                    "state": p["entry_state"],
                    "mode": p["mode"],
                    "hold_days": t - p["entry_t"] + 1,
                    "reason": "EOD_OPEN",
                    "alloc_frac": round(p["alloc_frac"], 6),
                    "ret": round(float(ret_tot), 6),
                    "score": round(p["score"], 4),
                    "dt_defer_days": int(p["dt_defer_days"]),
                })
            nav_cur *= (1.0 + daily_pnl)
            daily_nav[t] = nav_cur
            break

        # 3. Determine target operating mode on t (using strictly *_t1 state from t-1!)
        if t > 0:
            t_sig = t - 1
            st = str(states[t])
            bull_broad = (env.csi300_ab60_t1[t] == 1.0) or (env.all_a_ab60_t1[t] >= 0.48)
            is_ov = (tmt_ov[t] == 1) and (tmt_r20[t] >= -0.35) and (float(env.reg_df["tmt_ret5_t1"].iloc[t] or 0.0) >= mtmt_stab_r5)

            eff_mode = "CASH"
            if st == "STATE_1_UNIPOLAR_MAINLINE":
                eff_mode = "MODE_1_UNIPOLAR"
            elif st == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                if enable_m3:
                    subm = str(s3_sub[t])
                    eff_mode = "MODE_3_CONS" if subm == "CONS_OVERRIDE" else ("MODE_3_DIV" if subm == "DIV_FLOOR" else "MODE_3_PHARMA")
            elif st == "STATE_2_FAST_ROTATION":
                if enable_mtmt and is_ov and (not bull_broad):
                    eff_mode = "MODE_TMT_OVERSOLD"
                elif bull_broad and enable_m2a:
                    eff_mode = "MODE_2A_BULL"
                elif enable_m2b:
                    eff_mode = "MODE_2B_CHOP"
            elif st == "STATE_4_BEAR_FREEZE_CASH":
                if enable_mtmt and mtmt_in_bear and is_ov:
                    eff_mode = "MODE_TMT_OVERSOLD"

            if eff_mode != "CASH":
                sl_spec = slots_cfg.get(eff_mode, {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1})
                max_s = int(sl_spec["max_s"])
                w_slot = float(sl_spec["w_slot"])
                cad = int(sl_spec.get("cad", 5))
                max_per_day = int(sl_spec.get("max_per_day", 1))
                max_per_sw2 = int(sl_spec.get("max_per_sw2", 1))

                used_alloc = sum(p["alloc_frac"] for p in positions)
                mode_occ = sum(1 for p in positions if p["mode"] == eff_mode)
                free_alloc = max(0.0, 1.0 - used_alloc)
                last_e = last_entry_by_mode.get(eff_mode, -999)

                if mode_occ < max_s and free_alloc >= min(w_slot, 0.15) - 1e-6 and (t - last_e >= cad):
                    cands = np.flatnonzero(env.sig_liq[t_sig] & env.buy_ok[t])
                    held_j = {p["j"] for p in positions}
                    if len(held_j):
                        cands = cands[~np.isin(cands, list(held_j))]
                    if len(cands) > 0:
                        cands = np.array([c for c in cands if cooldown_until.get(int(c), -1) <= t], dtype=np.int32)

                    sel_j, sel_sc = _score_mode_candidates(env, t_sig, t, eff_mode, cands, cfg, ab)
                    if len(sel_j) > 0:
                        sw2_cnt: dict[int, int] = {}
                        for p in positions:
                            sw2_cnt[p["sw2_id"]] = sw2_cnt.get(p["sw2_id"], 0) + 1
                        need = min(max_s - mode_occ, max_per_day)
                        entered = 0
                        for cj, sc_val in zip(sel_j, sel_sc):
                            cj = int(cj)
                            sid = int(env.sw2[t_sig, cj])
                            if max_per_sw2 > 0 and sw2_cnt.get(sid, 0) >= max_per_sw2:
                                continue
                            af = min(w_slot, free_alloc)
                            if af < 0.10:
                                break
                            ao_e = float(env.ao[t, cj])
                            if not np.isfinite(ao_e) or ao_e <= 0:
                                continue
                            entry_px = ao_e * (1.0 + buy_cost)
                            positions.append({
                                "j": cj,
                                "signal_t": t_sig,
                                "entry_t": t,
                                "entry_px": entry_px,
                                "prev_val": entry_px,
                                "peak_c": float(env.ac_ff[t, cj]) if np.isfinite(env.ac_ff[t, cj]) else ao_e,
                                "peak_ret": 0.0,
                                "below_ma_streak": 0,
                                "promoted": False,
                                "pending_exit": False,
                                "exit_reason": "",
                                "alloc_frac": af,
                                "entry_state": st,
                                "mode": eff_mode,
                                "sw2_id": sid,
                                "sw2_name": str(sw2_names[sid]) if sid < len(sw2_names) else "未知",
                                "score": float(sc_val),
                                "dt_defer_days": 0,
                            })
                            free_alloc -= af
                            sw2_cnt[sid] = sw2_cnt.get(sid, 0) + 1
                            entered += 1
                            if entered >= need or free_alloc < 0.10:
                                break
                        if entered > 0:
                            last_entry_by_mode[eff_mode] = t

        # 4. Daily MTM update for ALL active positions (still open at EOD t)
        for p in positions:
            j = p["j"]
            c_t = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
            r_d = c_t / max(p["prev_val"], 1e-12) - 1.0
            daily_pnl += p["alloc_frac"] * r_d
            p["prev_val"] = c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t
            cur_ret = c_t / p["entry_px"] - 1.0
            if cur_ret > p["peak_ret"]:
                p["peak_ret"] = cur_ret

        nav_cur *= (1.0 + daily_pnl)
        daily_nav[t] = nav_cur

        # 5. EOD Exit Check for t+1 open execution
        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            li = int(env.last_idx[j])
            if li >= 0 and t >= li - 1 and li < T - 1:
                p["pending_exit"] = True
                p["exit_reason"] = "DELIST_END"
                continue

            hold_d = t - p["entry_t"] + 1
            c_t = float(env.ac_ff[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = p["peak_ret"]
            ep = exits_cfg.get(p["mode"], {"type": "Fixed", "H": 20})
            etype = ep.get("type", "Fixed")

            trig = False
            reason = ""
            if p["mode"].startswith("MODE_3"):
                tgt_h = int(ep.get("H", 5))
                if hold_d >= tgt_h:
                    trig, reason = True, f"TIME_{tgt_h}D"
                elif t + 1 < T and tmt_r20[t + 1] < -0.08:
                    trig, reason = True, "TMT_OVERSOLD_REV_TECH"
            elif etype == "Fixed":
                tgt_h = int(ep.get("H", 20))
                s_min = float(ep.get("sniper_min_ret", 0.15))
                if (use_w6 or use_ind_exit) and ret_c >= s_min:
                    hit, rsn = _eval_w6_and_ind(env, t, j, ret_c, c_t, use_w6, use_ind_exit)
                    if hit:
                        trig, reason = True, rsn
                if not trig and hold_d >= tgt_h:
                    trig, reason = True, f"Fixed_{tgt_h}d"
            else:
                # AsymTail + Ratchet Lock + W6_Sniper
                chk_d = int(ep.get("chk_day", 18))
                promo_ret = float(ep.get("promo_ret", 0.06))
                floor_ret = float(ep.get("floor_ret", 0.04))
                trail = float(ep.get("trail", 0.16))
                max_h = int(ep.get("max_hold", 60))
                cat_sl = float(ep.get("cat_sl", 0.99))
                s_min = float(ep.get("sniper_min_ret", 0.15))
                r1_trig = float(ep.get("ratch_trig", 9.99))
                r1_floor = float(ep.get("ratch_floor", 0.015))
                req_ma_promo = bool(ep.get("req_ma_promo", True))
                ma_conf = int(ep.get("ma_conf", 2))

                if ret_c <= -cat_sl:
                    trig, reason = True, "ASYM_CAT_SL"
                elif bear_cut_weak and (t + 1 < T) and (str(states[t + 1]) == "STATE_4_BEAR_FREEZE_CASH") and (not p["promoted"]) and hold_d >= 5 and ret_c < 0.03 and (not env.ab20[t, j]):
                    trig, reason = True, "BEAR_CUT_WEAK"
                elif (use_w6 or use_ind_exit) and ret_c >= max(s_min, 0.15 if not p["promoted"] else s_min):
                    hit, rsn = _eval_w6_and_ind(env, t, j, ret_c, c_t, use_w6, use_ind_exit)
                    if hit:
                        trig, reason = True, rsn

                if not trig and peak_ret >= r1_trig and ret_c <= r1_floor:
                    trig, reason = True, "RATCHET_LOCK"

                if not trig and not p["promoted"] and hold_d >= chk_d:
                    ma_ok = True if (not req_ma_promo) else bool(env.ab20[t, j] or env.ab10[t, j])
                    if ret_c >= promo_ret and ma_ok:
                        p["promoted"] = True
                        p["below_ma_streak"] = 0
                    else:
                        trig, reason = True, f"ASYM_BASE_{chk_d}d"

                if not trig and p["promoted"]:
                    eff_floor = floor_ret
                    if peak_ret >= 0.35:
                        eff_floor = max(eff_floor, 0.15)
                    if peak_ret >= 0.65:
                        eff_floor = max(eff_floor, 0.32)
                    if ret_c <= eff_floor:
                        trig, reason = True, f"ASYM_FLOOR_{int(round(eff_floor*100))}"
                    elif c_t <= peak_c * (1.0 - trail):
                        trig, reason = True, f"ASYM_TRAIL_{int(round(trail*100))}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"ASYM_MAX_{max_h}d"
                    elif ma_conf > 0:
                        p["below_ma_streak"] = 0 if env.ab20[t, j] else (p["below_ma_streak"] + 1)
                        if p["below_ma_streak"] >= ma_conf and ret_c < 0.45:
                            trig, reason = True, "ASYM_MA20"

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    tr_df = pd.DataFrame(trades)
    if not tr_df.empty:
        # keep internal integer indices for fast exact MTM window stats; strip before final CSV if desired
        pass
    return {"nav": daily_nav, "trades": tr_df}


def summarize_window(env: S2FrontierEnv, sim: dict, d0: str, d1: str, buy_cost: float = 0.00125, sell_cost: float = 0.00175) -> dict:
    """Exact gatekeeper.py-aligned window statistics (entry_date in [d0, d1])."""
    dates = env.dates
    idx = np.flatnonzero((dates >= d0) & (dates <= d1))
    if len(idx) < 2:
        return {}
    sub_dates = dates[idx]
    d_to_i = {str(d): i for i, d in enumerate(sub_dates)}
    T_sub = len(sub_dates)
    last_sub_d = str(sub_dates[-1])

    c0 = float(env.csi300_close[idx[0] - 1]) if idx[0] > 0 else float(env.csi300_open[idx[0]])
    c1 = float(env.csi300_close[idx[-1]])
    c_ret = (c1 / max(c0, 1e-9) - 1.0) * 100.0

    tr_df = sim["trades"]
    if tr_df.empty:
        return {"n": 0, "ret": 0.0, "csi300": round(c_ret, 1), "excess": round(-c_ret, 1), "wr": None, "mean": None, "pl": None, "mdd": 0.0, "sharpe": 0.0, "ex1": 0.0, "ex2": 0.0, "ex3": 0.0}
    tr_sub = tr_df[(tr_df["entry_date"] >= d0) & (tr_df["entry_date"] <= d1)]
    if tr_sub.empty:
        return {"n": 0, "ret": 0.0, "csi300": round(c_ret, 1), "excess": round(-c_ret, 1), "wr": None, "mean": None, "pl": None, "mdd": 0.0, "sharpe": 0.0, "ex1": 0.0, "ex2": 0.0, "ex3": 0.0}

    if not hasattr(env, "_tk_to_j"):
        env._tk_to_j = {str(t): j for j, t in enumerate(env.tickers)}
        env._d_to_t = {str(d): i for i, d in enumerate(env.dates)}
    tk2j = env._tk_to_j
    d2t = env._d_to_t

    daily_pnl = np.zeros(T_sub, dtype=np.float64)
    daily_alloc = np.zeros(T_sub, dtype=np.float64)

    for r in tr_sub.itertuples(index=False):
        j = tk2j.get(str(r.ticker))
        t_e = d2t.get(str(r.entry_date))
        if j is None or t_e is None:
            continue
        xd = str(r.exit_date)
        rsn = str(r.reason)
        af = float(r.alloc_frac)
        is_eod_open = (rsn == "EOD_OPEN") or (rsn == "DELIST_END")
        xd_eff = xd if xd <= last_sub_d else last_sub_d
        t_x_eff = d2t.get(xd_eff)
        if t_x_eff is None:
            t_x_eff = int(np.searchsorted(dates, xd_eff, side="right")) - 1

        entry_px = float(env.ao[t_e, j]) * (1.0 + buy_cost)
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue
        prev_val = entry_px
        li = int(env.last_idx[j])
        t_lim = min(t_x_eff, li if li >= 0 else t_x_eff)
        for t in range(t_e, t_lim + 1):
            ds = str(dates[t])
            i_d = d_to_i.get(ds)
            if i_d is None:
                continue
            if ds == xd_eff and not is_eod_open and xd <= last_sub_d and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0:
                px_now = float(env.ao[t, j]) * (1.0 - sell_cost)
                r_d = px_now / max(prev_val, 1e-12) - 1.0
                daily_pnl[i_d] += af * r_d
                daily_alloc[i_d] += af
                break
            else:
                px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else prev_val
                if ds == xd_eff and (is_eod_open or xd > last_sub_d):
                    px_c = px_c * (1.0 - sell_cost)
                r_d = px_c / max(prev_val, 1e-12) - 1.0
                daily_pnl[i_d] += af * r_d
                daily_alloc[i_d] += af
                prev_val = px_c

    scale = np.where(daily_alloc > 1.001, 1.0 / np.maximum(daily_alloc, 1.0), 1.0)
    port_r = daily_pnl * scale
    nav = np.cumprod(1.0 + port_r)
    tot_ret = float(nav[-1] - 1.0) * 100.0

    r_arr = tr_sub["ret"].to_numpy(np.float64)
    afs = tr_sub["alloc_frac"].to_numpy(np.float64)
    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr <= 0]
    wr = float(np.mean(r_arr > 0) * 100.0)
    pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(float(np.mean(losses))) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))
    dd = np.concatenate(([1.0], nav)) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd)) * 100.0

    mu_d = float(np.mean(port_r))
    sd_d = float(np.std(port_r, ddof=1)) if len(port_r) > 1 else 0.0
    sharpe = (mu_d / sd_d * np.sqrt(252.0)) if sd_d > 1e-9 else 0.0

    def _ex_top_k(k_top: int) -> float:
        if len(r_arr) <= k_top:
            return 0.0
        fac = float(nav[-1])
        for ti in np.argsort(-r_arr)[:k_top]:
            fac /= max(0.05, 1.0 + float(afs[ti]) * float(r_arr[ti]))
        return round((fac - 1.0) * 100.0, 1)

    return {
        "n": int(len(tr_sub)),
        "ret": round(tot_ret, 1),
        "csi300": round(c_ret, 1),
        "excess": round(tot_ret - c_ret, 1),
        "wr": round(wr, 1),
        "mean": round(float(np.mean(r_arr) * 100.0), 2),
        "pl": round(pl, 2),
        "mdd": round(mdd, 1),
        "sharpe": round(sharpe, 2),
        "ex1": _ex_top_k(1),
        "ex2": _ex_top_k(2),
        "ex3": _ex_top_k(3),
    }


def summarize_is_only(env: S2FrontierEnv, sim: dict, buy_cost: float = 0.00125, sell_cost: float = 0.00175) -> dict:
    """Strictly IS (2016-2023) + year-by-year 2016..2023 summary (ZERO 2024+ peeking!)."""
    out = {
        "IS_16_23": summarize_window(env, sim, "2016-01-04", "2023-12-31", buy_cost, sell_cost),
        "IS_21_23": summarize_window(env, sim, "2021-01-04", "2023-12-31", buy_cost, sell_cost),
        "years": {},
    }
    for yr in range(2016, 2024):
        out["years"][str(yr)] = summarize_window(env, sim, f"{yr}-01-01", f"{yr}-12-31", buy_cost, sell_cost)
    return out


def summarize_full_blind(env: S2FrontierEnv, sim: dict, buy_cost: float = 0.00125, sell_cost: float = 0.00175) -> dict:
    """Full 2016-2026 evaluation across IS1623, OOS2426, IS1624, OOS2526, Full10Y, and annual 2016..2026."""
    last_d = str(env.dates[-1])
    out = {
        "IS_16_23": summarize_window(env, sim, "2016-01-04", "2023-12-31", buy_cost, sell_cost),
        "OOS_24_26": summarize_window(env, sim, "2024-01-02", last_d, buy_cost, sell_cost),
        "IS_16_24": summarize_window(env, sim, "2016-01-04", "2024-12-31", buy_cost, sell_cost),
        "OOS_25_26": summarize_window(env, sim, "2025-01-02", last_d, buy_cost, sell_cost),
        "Full_10Y": summarize_window(env, sim, "2016-01-04", last_d, buy_cost, sell_cost),
        "years": {},
    }
    for yr in range(2016, 2027):
        y1 = f"{yr}-12-31" if yr < 2026 else last_d
        out["years"][str(yr)] = summarize_window(env, sim, f"{yr}-01-01", y1, buy_cost, sell_cost)
    return out


def build_dual_rail_blend(sim_shield: dict, sim_burst: dict, w_shield: float, blend_id: str) -> dict:
    """Combines Shield (w_shield) and Burst (1 - w_shield) into a single gatekeeper-compatible ledger."""
    ta = sim_shield["trades"].copy()
    tb = sim_burst["trades"].copy()
    if not ta.empty:
        ta["alloc_frac"] = (ta["alloc_frac"].astype(np.float64) * w_shield).round(6)
        ta["leg"] = "Shield"
    if not tb.empty:
        tb["alloc_frac"] = (tb["alloc_frac"].astype(np.float64) * (1.0 - w_shield)).round(6)
        tb["leg"] = "Burst"
    tr = pd.concat([x for x in (ta, tb) if not x.empty], ignore_index=True)
    if not tr.empty:
        tr["config_id"] = blend_id
        tr = tr.sort_values(["entry_date", "leg", "ticker"]).reset_index(drop=True)
    return {"nav": None, "trades": tr}

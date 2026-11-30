#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3a_supp_ablation_matrix.py
Systematic headless ablation & OOS/pre-AI validation across all 5 dimensions:
  0. Task 3 Industry-Bias Purge (V4.0 vs ban_semi vs dynamic policy vs pure 160-cache agnostic)
  1. Gap 2 Exhaustive 12,720 Pair & 6,000 Triple Agnostic Nonlinear Collaborators
  2. Emergency Instruction #2a: IS-locked Inverted-U (-|rank - mu_IS*|) sweet-spot folding
  3. Emergency Instruction #2b: MA20 premature-exit ablation (keep W6 Sniper + trailing stop)
  4. Gap 1 Weekly1000 IS-locked Anti-Fake-Bottom Regime Shields & F152/F148 Trigger check
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules
assert "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
S1_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"
SUPP_DIR = S1_DIR / "s1_supp_pair_triple_and_weekly1000"
DYN_CACHE = SUPP_DIR / "_dyn_policy_cache"

sys.path.insert(0, str(SUPP_DIR))
sys.path.insert(0, str(SEAL_DIR))
sys.path.insert(0, str(S1_DIR / "a2_crossdomain_master"))

from supp_engine import SuppEnv, build_meta_for_dyn_cache, simulate_supp
from s1_grand_seal_engine import rss_mb
from w567a_sim_engine import compute_metrics
from wave2_burst_engine import summarize_wave2
from wave2_burst_experiment import _cost_pair
from cd_helpers import build_blend_sim

EP_W6 = {
    "chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15,
    "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2,
    "heat_tighten": False, "w6_sniper": True, "w6_shield": False, "w6_mode": "full",
}
PRUNED_ABL = {"use_w2c_scissor": False, "use_w2c_anti150": False}

W2B_SHIELD_V4 = {
    "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18,
    "d1_hl_techref_x_rd_cl": 0.20,
    "d6_scis_us_minus_stk_20d": 0.15,
}
W2B_BURST_V4 = {
    "d1_hl_techref_x_rd_cl": 0.35,
    "d6_us_semi_20d_x_a_semi_dd": 0.55,
}

# Pure industry-agnostic weights
W2B_SH_ZERO_FIXED = {
    "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18,
    "d6_scis_us_minus_stk_20d": 0.15,
}
W2B_SH_AGNOSTIC_CORE = {
    "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.20,
    "d6_scis_us_minus_stk_20d": 0.18,
    "d1_ns_ma_x_midcap": 0.12,
}
W2B_BU_AGNOSTIC_CORE = {
    "d6_scis_us_minus_stk_20d": 0.35,
    "d4_ix_net_auth_x_mr40": 0.25,
    "d1_ns_ma_x_midcap": 0.20,
}


def run_supp_cfg(env: SuppEnv, cfg: dict, bps: int = 30) -> dict:
    bc, sc = _cost_pair(bps)
    return simulate_supp(
        env,
        trigger_name=cfg.get("trigger", "Ladder_S1_F616"),
        archetype=cfg.get("archetype", "D20_W03_Shield"),
        entry_mode=cfg["entry_mode"],
        slot_mode=cfg["slot_mode"],
        gap_lo=cfg.get("gap_lo", -0.025),
        gap_hi=cfg.get("gap_hi", 0.055),
        exit_mode=cfg.get("exit_mode", "AsymTail_D10_P12_F8_T15"),
        exit_params=cfg.get("exit_params", EP_W6),
        stage2_archetype=cfg.get("stage2_archetype"),
        abl_cfg=cfg.get("abl_cfg"),
        w2b_s1_weights=cfg.get("w2b_s1_weights"),
        w2b_s2_weights=cfg.get("w2b_s2_weights"),
        coop_s1_terms=cfg.get("coop_s1_terms"),
        coop_s2_terms=cfg.get("coop_s2_terms"),
        shield_mode=cfg.get("shield_mode"),
        buy_cost=bc,
        sell_cost=sc,
    )


def eval_dual(env: SuppEnv, name: str, group: str, sh_cfg: dict, bu_cfg: dict, agnostic: bool, note: str) -> dict:
    s30_sh = run_supp_cfg(env, sh_cfg, 30)
    s30_bu = run_supp_cfg(env, bu_cfg, 30)
    s30_dr = build_blend_sim(env, s30_sh, s30_bu, 0.25, False)
    s80_sh = run_supp_cfg(env, sh_cfg, 80)
    s80_bu = run_supp_cfg(env, bu_cfg, 80)
    s80_dr = build_blend_sim(env, s80_sh, s80_bu, 0.25, False)

    st30 = summarize_wave2(env, s30_dr)
    st80 = summarize_wave2(env, s80_dr)
    pre_ai = compute_metrics(env, s30_dr, "2020-01-02", "2022-12-31")
    yr26 = st30.get("Annual", {}).get("2026", {}) or {}
    yr24 = st30.get("Annual", {}).get("2024", {}) or {}
    yr25 = st30.get("Annual", {}).get("2025", {}) or {}
    f10 = st30.get("Full_10Y", {}) or {}
    f80 = st80.get("Full_10Y", {}) or {}
    is1623 = st30.get("IS_16_23", {}) or {}
    is1624 = st30.get("IS_16_24", {}) or {}
    oos24 = st30.get("OOS_24_26", {}) or {}
    oos25 = st30.get("OOS_25_26", {}) or {}
    r10 = float(f10.get("ret_pct") or 0.0)
    r80 = float(f80.get("ret_pct") or 0.0)
    return {
        "group": group, "config_id": name, "industry_agnostic": agnostic,
        "n_trades": f10.get("n_trades", 0),
        "IS1623_wr": is1623.get("wr_pct"), "IS1623_ret": is1623.get("ret_pct"), "IS1623_mdd": is1623.get("mdd_pct"),
        "PreAI_20_22_n": pre_ai.get("n_trades", 0), "PreAI_20_22_wr": pre_ai.get("wr_pct"), "PreAI_20_22_ret": pre_ai.get("ret_pct"),
        "IS1624_ret": is1624.get("ret_pct"),
        "OOS2426_wr": oos24.get("wr_pct"), "OOS2426_ret": oos24.get("ret_pct"), "OOS2426_mdd": oos24.get("mdd_pct"),
        "OOS2526_wr": oos25.get("wr_pct"), "OOS2526_ret": oos25.get("ret_pct"),
        "yr24_ret": yr24.get("ret_pct"), "yr25_ret": yr25.get("ret_pct"),
        "yr26_wr": yr26.get("wr_pct"), "yr26_ret": yr26.get("ret_pct"), "yr26_mdd": yr26.get("mdd_pct"),
        "Full10Y_wr": f10.get("wr_pct"), "Full10Y_ret": r10, "Full10Y_ex2": f10.get("ex_top2_pct"),
        "Full10Y_pl": f10.get("pl_ratio"), "Full10Y_mdd": f10.get("mdd_pct"),
        "bps80_ret": r80, "retent_80_pct": round(r80 / r10 * 100.0, 1) if r10 > 0 else None,
        "note": note,
    }


def base_pair(w_sh=None, w_bu_s1=None, w_bu_s2=None, c_sh=None, c_bu_s1=None, c_bu_s2=None, ep=None, shield=None, trig="Ladder_S1_F616"):
    ep_u = ep or EP_W6
    sh = {
        "trigger": trig, "archetype": "D20_W03_Shield", "stage2_archetype": None,
        "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1",
        "exit_params": ep_u, "abl_cfg": None,
        "w2b_s1_weights": w_sh, "w2b_s2_weights": None,
        "coop_s1_terms": c_sh, "coop_s2_terms": None,
        "shield_mode": shield,
    }
    bu = {
        "trigger": trig, "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
        "entry_mode": "TwoStage_Relay", "slot_mode": "DynSlot_1_2",
        "exit_params": ep_u, "abl_cfg": PRUNED_ABL,
        "w2b_s1_weights": w_bu_s1, "w2b_s2_weights": w_bu_s2,
        "coop_s1_terms": c_bu_s1, "coop_s2_terms": c_bu_s2,
        "shield_mode": shield,
    }
    return sh, bu


def main() -> None:
    t0 = time.time()
    if (DYN_CACHE / "d1_ns_match_x_dd120.npy").exists() and not (DYN_CACHE / "_meta.json").exists():
        build_meta_for_dyn_cache(DYN_CACHE, cutoff=None)

    env = SuppEnv(dyn_policy_cache=DYN_CACHE if (DYN_CACHE / "_meta.json").exists() else None)
    print(f"[SuppEnv Loaded] T={env.T} N={env.N} dyn={env.dyn_names} | RSS={rss_mb()} MB", flush=True)

    rows = []

    # ------------------------------------------------------------------
    # GROUP 0: TASK 3 INDUSTRY-BIAS AUDIT
    # ------------------------------------------------------------------
    specs_g0 = [
        ("V4_0_SEALED", False, *base_pair(w_sh=W2B_SHIELD_V4, w_bu_s2=W2B_BURST_V4), "Exact sealed DUAL_RAIL_25_75_V4_FINAL"),
        ("T3_BAN_SEMI_ONLY", False, *base_pair(w_sh=W2B_SHIELD_V4, w_bu_s2={"d1_hl_techref_x_rd_cl": 0.35}), "Drop d6_us_semi_20d_x_a_semi_dd only (keep techref)"),
        ("T3_ZERO_FIXED_NO_ADD", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2=None), "Drop BOTH d6_us_semi & d1_hl_techref (pure baseline)"),
        ("T3_DYN_POLICY_NS_MATCH", True, *base_pair(
            w_sh={**W2B_SH_ZERO_FIXED, "d1_ns_match_x_dd120": 0.20},
            w_bu_s2={"d1_ns_match_x_dd120": 0.35, "d6_scis_us_minus_stk_20d": 0.45},
        ), "Replace techref->d1_ns_match_x_dd120 & semi->d6_scis_us_minus_stk_20d"),
        ("T3_DYN_POLICY_P3_GREEN", True, *base_pair(
            w_sh={**W2B_SH_ZERO_FIXED, "d1_p3_green_x_dd120": 0.20},
            w_bu_s2={"d1_p3_green_x_dd120": 0.25, "d1_p3_green_x_cl_yoy": 0.20, "d6_scis_us_minus_stk_20d": 0.45},
        ), "Replace techref->P3 dynamic multi-sector green & semi->own US peer"),
        ("T3_AGNOSTIC_CORE_W2B", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2=W2B_BU_AGNOSTIC_CORE), "Pure 160-cache agnostic W2B core (US peer+NetAuth+M&A midcap)"),
    ]
    for nm, ag, shc, buc, nt in specs_g0:
        rows.append(eval_dual(env, nm, "G0_TASK3_BIAS", shc, buc, ag, nt))

    # ------------------------------------------------------------------
    # GROUP 1: GAP 2 PAIR & TRIPLE NONLINEAR COLLABORATORS (100% AGNOSTIC)
    # ------------------------------------------------------------------
    coop_p1_s2 = [{"op": "MUL", "factors": ["d1_oversold_ret_40d", "d2_sw2_gold_x_mr40"], "weight": 0.45, "fallback_single": True}]
    coop_p2_s1 = [{"op": "MUL", "factors": ["d1_ix_skip250_20_x_dd60", "h_S1_D3_07_Beta_Amplified_Oversold_Score"], "weight": 0.30}]
    coop_p3_s1 = [{"op": "ADD", "factors": ["d1_dry_amt_5_20", "h_S1_D3_07_Beta_Amplified_Oversold_Score"], "weight": 0.25}]
    coop_p4_s2 = [{"op": "MUL", "factors": ["d1_oversold_ret_40d", "d4_ix_ir_surge_x_mr40"], "weight": 0.45, "fallback_single": True}]
    coop_p5_s2 = [{"op": "MUL", "factors": ["d6_d6_cross_market_composite", "d4_ix_ir_surge_x_mr40"], "weight": 0.45, "fallback_single": True}]
    coop_p6_s2 = [{"op": "MUL", "factors": ["d8_beta_dn_star50_120d", "d2_sw2_gold_x_dd120"], "weight": 0.45, "fallback_single": True}]

    coop_t1 = [{"op": "GEOM3", "factors": ["d8_beta_dn_star50_120d", "d1_ns_ma_x_midcap", "d2_sub_heat_x_dd120"], "weight": 0.50, "fallback_active": True}]
    coop_t2 = [{"op": "GATE_PAIR_C", "gate_pair": ["d1_neg_bias_ma120", "d4_ix_net_auth_x_mr40"], "target": "d8_beta_dn_star50_120d", "weight": 0.50}]
    coop_t3 = [{"op": "MUL3", "factors": ["d8_beta_dn_chx_120d", "d2_sw2_lmr_x_dd120", "d1_ix_mr40_x_dd40"], "weight": 0.60, "fallback_active": True}]
    coop_t4 = [{"op": "MUL3", "factors": ["d1_oversold_ret_40d", "d2_sw2_lmr_x_dd120", "d8_beta_dn_star50_120d"], "weight": 0.60, "fallback_active": True}]
    coop_t5_dual_s2 = [
        {"op": "GEOM3", "factors": ["d8_beta_dn_star50_120d", "d1_ns_ma_x_midcap", "d2_sub_heat_x_dd120"], "weight": 0.40, "fallback_active": True},
        {"op": "MUL", "factors": ["d1_oversold_ret_40d", "d2_sw2_gold_x_mr40"], "weight": 0.35, "fallback_single": True},
    ]

    specs_g1 = [
        ("G1_P1_OVS40_SW2GOLD", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_p1_s2), "MUL(ovs40, sw2_gold*mr40) in S2"),
        ("G1_P2_SKIP250_D307", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_sh=coop_p2_s1, c_bu_s2=coop_p2_s1), "MUL(skip250_20, h_S1_D3_07) in S1+S2"),
        ("G1_P3_DRY5_D307_10Y", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2=W2B_BU_AGNOSTIC_CORE, c_sh=coop_p3_s1, c_bu_s1=coop_p3_s1), "10Y DarkHorse ADD(dry_amt_5_20, h_S1_D3_07) + Agnostic Core"),
        ("G1_P4_OVS40_IRSURGE", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_p4_s2), "MUL(ovs40, ir_surge*mr40) in S2"),
        ("G1_P5_XMKT_IRSURGE", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_p5_s2), "MUL(cross_mkt, ir_surge*mr40) in S2"),
        ("G1_P6_BETA50_SW2GOLD", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_p6_s2), "MUL(beta_star50, sw2_gold*dd120) in S2"),
        ("G1_T1_GEOM3_NSMA_SUB", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_t1), "GEOM3(beta50, ns_ma_midcap, sub_heat) IS=0.279"),
        ("G1_T2_GATE_MA120_AUTH", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_t2), "GATE_PAIR_C(ma120, net_auth, beta50) IS=0.230"),
        ("G1_T3_MUL3_CHX_LMR", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_t3), "MUL3(beta_chx, sw2_lmr, mr40_dd40)"),
        ("G1_T4_MUL3_OVS_LMR", True, *base_pair(w_sh=W2B_SH_ZERO_FIXED, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_bu_s2=coop_t4), "MUL3(ovs40, sw2_lmr, beta50)"),
        ("G1_T5_COOP_FUSION", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35, "d1_ns_match_x_dd120": 0.20}, c_sh=coop_p3_s1, c_bu_s2=coop_t5_dual_s2), "DynPolicy + Dry5*D307 + GEOM3 + MUL(ovs40,sw2gold)"),
    ]
    for nm, ag, shc, buc, nt in specs_g1:
        rows.append(eval_dual(env, nm, "G1_PAIR_TRIPLE", shc, buc, ag, nt))

    # ------------------------------------------------------------------
    # GROUP 2: INSTRUCTION #2A — IS-LOCKED INVERTED-U (-|rk - mu_IS*|)
    # ------------------------------------------------------------------
    iu_turn = [{"op": "INV_U_RAW", "field": "w6_turn", "mu": 0.50, "weight": 0.30}]
    iu_s2 = [
        {"op": "INV_U_RAW", "field": "w6_gm_qoq", "mu": 0.70, "weight": 0.30},
        {"op": "INV_U_RAW", "field": "fmv", "mu": 0.40, "weight": 0.25},
        {"op": "INV_U_RAW", "field": "w6_turn", "mu": 0.50, "weight": 0.25},
    ]
    iu_steel = [
        {"op": "INV_U_STEEL", "factor": "d3_br_lead_xq_lag_x_dd60", "mu": 0.50, "weight": 0.30},
        {"op": "INV_U_STEEL", "factor": "d1_br_sh30_x_dd60", "mu": 0.50, "weight": 0.25},
    ]
    specs_g2 = [
        ("G2_IU_TURN_ON_AGNOSTIC", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2=W2B_BU_AGNOSTIC_CORE, c_sh=iu_turn, c_bu_s1=iu_turn, c_bu_s2=iu_turn), "+INV_U(w6_turn, mu=0.50)"),
        ("G2_IU_GM_FMV_TURN_S2", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2=W2B_BU_AGNOSTIC_CORE, c_sh=iu_turn, c_bu_s2=iu_s2), "+INV_U(gm_qoq@0.70, fmv@0.40, turn@0.50) S2"),
        ("G2_IU_STEEL_BR_LEAD", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2=W2B_BU_AGNOSTIC_CORE, c_sh=iu_steel, c_bu_s2=iu_steel), "+INV_U(d3_br_lead_xq_lag, d1_br_sh30) @0.50"),
        ("G2_IU_COMBO_PLUS_T1", True, *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2={"d6_scis_us_minus_stk_20d": 0.35}, c_sh=iu_turn, c_bu_s2=coop_t1 + iu_s2), "GEOM3 Triple + Inverted-U S2 sweet spots"),
    ]
    for nm, ag, shc, buc, nt in specs_g2:
        rows.append(eval_dual(env, nm, "G2_INVERTED_U", shc, buc, ag, nt))

    # ------------------------------------------------------------------
    # GROUP 3: INSTRUCTION #2B — MA20 EXIT ABLATION (KEEP W6 SNIPER + TRAIL)
    # ------------------------------------------------------------------
    ep_variants = [
        ("G3_V40_NO_EXIT_MA", False, {**EP_W6, "exit_ma": None}, W2B_SHIELD_V4, W2B_BURST_V4, "V4.0 + exit_ma=None (keep W6 Sniper + 15% trail)"),
        ("G3_V40_EXIT_MA30", False, {**EP_W6, "exit_ma": "MA30"}, W2B_SHIELD_V4, W2B_BURST_V4, "V4.0 + exit_ma=MA30"),
        ("G3_V40_NO_MA_W6SHIELD", False, {**EP_W6, "exit_ma": None, "w6_shield": True, "w6_shield_max_trail": 0.24}, W2B_SHIELD_V4, W2B_BURST_V4, "V4.0 + exit_ma=None + w6_shield=True (24% quiet trail)"),
        ("G3_V40_NO_MA_T18", False, {**EP_W6, "exit_ma": None, "trail": 0.18}, W2B_SHIELD_V4, W2B_BURST_V4, "V4.0 + exit_ma=None + trail=18%"),
        ("G3_V40_NO_PROMO_NO_EXIT_MA", False, {**EP_W6, "promo_ma": None, "exit_ma": None}, W2B_SHIELD_V4, W2B_BURST_V4, "V4.0 + promo_ma=None & exit_ma=None"),
        ("G3_AG_NO_EXIT_MA", True, {**EP_W6, "exit_ma": None}, W2B_SH_AGNOSTIC_CORE, W2B_BU_AGNOSTIC_CORE, "Agnostic Core + exit_ma=None"),
        ("G3_AG_NO_MA_W6SHIELD", True, {**EP_W6, "exit_ma": None, "w6_shield": True, "w6_shield_max_trail": 0.24}, W2B_SH_AGNOSTIC_CORE, W2B_BU_AGNOSTIC_CORE, "Agnostic Core + exit_ma=None + w6_shield=True"),
    ]
    for nm, ag, epv, wsh, wbu, nt in ep_variants:
        rows.append(eval_dual(env, nm, "G3_MA20_EXIT", *base_pair(w_sh=wsh, w_bu_s2=wbu, ep=epv), ag, nt))

    # ------------------------------------------------------------------
    # GROUP 4: GAP 1 — WEEKLY 1000 & NT12 SHIELDS + F152 TRIGGER
    # ------------------------------------------------------------------
    shield_modes = [
        ("W1_INJ195_NWP_SKIP", "IS q10 wp_inject<1.95% & net_wp<0 -> Skip"),
        ("W1_INJ195_NWP_HALF", "IS q10 wp_inject<1.95% & net_wp<0 -> 50% size"),
        ("W2_NWP_SURV2_SKIP", "IS stress net_wp<0 & surv_w30>=2 -> Skip"),
        ("W2_NWP_SURV2_OR_INJ190_SKIP", "(net_wp<0 & surv>=2) | (inj<1.90 & nwp<0) -> Skip"),
        ("W3_NT_F154_COMPOUND_SKIP", "W1 | W2 | (net_wp<0 & NT_min5d<=-50B) -> Skip"),
        ("W4_INJ20_OR_F154_HALF", "W2/F154 -> Skip; W1 -> 50% size"),
    ]
    for sm, nt in shield_modes:
        rows.append(eval_dual(env, f"G4_V40_{sm}", "G4_WEEKLY_SHIELD", *base_pair(w_sh=W2B_SHIELD_V4, w_bu_s2=W2B_BURST_V4, shield=sm), False, f"V4.0 + {nt}"))
        rows.append(eval_dual(env, f"G4_AG_{sm}", "G4_WEEKLY_SHIELD", *base_pair(w_sh=W2B_SH_AGNOSTIC_CORE, w_bu_s2=W2B_BU_AGNOSTIC_CORE, shield=sm), True, f"Agnostic + {nt}"))

    # F152 & F148 trigger check
    rows.append(eval_dual(env, "G4_TRIG_PLUS_F152_V40", "G4_NT_TRIGGER", *base_pair(w_sh=W2B_SHIELD_V4, w_bu_s2=W2B_BURST_V4, trig="Ladder_Plus_F152"), False, "Ladder_S1_F616 | F152_sync"))
    rows.append(eval_dual(env, "G4_TRIG_PLUS_F148_V40", "G4_NT_TRIGGER", *base_pair(w_sh=W2B_SHIELD_V4, w_bu_s2=W2B_BURST_V4, trig="Ladder_Plus_F148"), False, "Ladder_S1_F616 | F148_80B_dd"))
    rows.append(eval_dual(env, "G4_TRIG_F152_PLUS_W1_SKIP", "G4_NT_TRIGGER", *base_pair(w_sh=W2B_SHIELD_V4, w_bu_s2=W2B_BURST_V4, trig="Ladder_Plus_F152", shield="W1_INJ195_NWP_SKIP"), False, "Ladder|F152 + W1 shield"))

    df_out = pd.DataFrame(rows)
    out_csv = SUPP_DIR / "step3a_ablation_leaderboard.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[Step 3a Done] {len(df_out)} configs -> {out_csv} in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    show_c = ["group", "config_id", "industry_agnostic", "n_trades", "IS1623_wr", "IS1623_ret", "PreAI_20_22_ret", "OOS2426_wr", "OOS2426_ret", "yr24_ret", "yr25_ret", "yr26_ret", "yr26_mdd", "Full10Y_wr", "Full10Y_ret", "Full10Y_ex2", "Full10Y_mdd", "retent_80_pct"]
    print(df_out[show_c].to_string(index=False))


if __name__ == "__main__":
    main()

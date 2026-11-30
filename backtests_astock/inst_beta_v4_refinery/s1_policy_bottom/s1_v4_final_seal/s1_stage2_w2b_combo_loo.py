#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_stage2_w2b_combo_loo.py
Stage 2: Multi-Component W2B + h_S1_D1_02 Combination, Plateau Check (±18%),
80bps Stress, Dual-Rail Blends, and Strict IS-Locked Selection.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_grand_seal_engine import (
    SEAL_DIR, GrandSealEnv, _cost_pair, compute_ex_topk, rss_mb, simulate_grand_seal, summarize_wave2,
)
from wave2_burst_experiment import blend_nav_annual, summarize_blend


def check_plateau(env: GrandSealEnv, cfg: dict) -> tuple[bool, float, float]:
    ep = dict(cfg.get("exit_params") or {})
    p_vars = [
        ("gap_m18", {**cfg, "gap_lo": round(cfg["gap_lo"] * 0.82, 4), "gap_hi": round(cfg["gap_hi"] * 0.82, 4)}),
        ("gap_p18", {**cfg, "gap_lo": round(cfg["gap_lo"] * 1.18, 4), "gap_hi": round(cfg["gap_hi"] * 1.18, 4)}),
    ]
    if cfg["exit_mode"].startswith("AsymTail_"):
        p_vars.append(("exit_m18", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 0.82, 4), "trail": round(ep["trail"] * 0.82, 4)}}))
        p_vars.append(("exit_p18", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 1.18, 4), "trail": round(ep["trail"] * 1.18, 4)}}))
        p_vars.append(("chk_9d", {**cfg, "exit_params": {**ep, "chk_day": max(7, int(ep["chk_day"]) - 1)}}))
        p_vars.append(("chk_12d", {**cfg, "exit_params": {**ep, "chk_day": int(ep["chk_day"]) + 2}}))
    else:
        p_vars.append(("btrail_m18", {**cfg, "exit_params": {**ep, "bull_trail": round(ep["bull_trail"] * 0.82, 4)}}))
        p_vars.append(("btrail_p18", {**cfg, "exit_params": {**ep, "bull_trail": round(ep["bull_trail"] * 1.18, 4)}}))

    bc30, sc30 = _cost_pair(30)
    base = simulate_grand_seal(
        env, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
        gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
        stage2_archetype=cfg.get("stage2_archetype"), abl_cfg=cfg.get("abl_cfg"),
        w2b_s1_weights=cfg.get("w2b_s1_weights"), w2b_s2_weights=cfg.get("w2b_s2_weights"),
        w3b_s1_recipe=cfg.get("w3b_s1_recipe"), w3b_s2_recipe=cfg.get("w3b_s2_recipe"),
        rwt5_super_thr=cfg.get("rwt5_super_thr"), rwt5_s2_thr=cfg.get("rwt5_s2_thr"),
        buy_cost=bc30, sell_cost=sc30, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
    )
    base_wr = float(summarize_wave2(env, base)["Full_10Y"].get("wr_pct") or 0.0)
    plat_ok, min_r, min_wr = True, 9999.0, 100.0
    for _, pc in p_vars:
        sp = simulate_grand_seal(
            env, pc["trigger"], pc["archetype"], entry_mode=pc["entry_mode"], slot_mode=pc["slot_mode"],
            gap_lo=pc["gap_lo"], gap_hi=pc["gap_hi"], exit_mode=pc["exit_mode"], exit_params=pc.get("exit_params"),
            stage2_archetype=pc.get("stage2_archetype"), abl_cfg=pc.get("abl_cfg"),
            w2b_s1_weights=pc.get("w2b_s1_weights"), w2b_s2_weights=pc.get("w2b_s2_weights"),
            w3b_s1_recipe=pc.get("w3b_s1_recipe"), w3b_s2_recipe=pc.get("w3b_s2_recipe"),
            rwt5_super_thr=pc.get("rwt5_super_thr"), rwt5_s2_thr=pc.get("rwt5_s2_thr"),
            buy_cost=bc30, sell_cost=sc30, min_relay_up=pc.get("min_relay_up", 0.65), relay_gap=pc.get("relay_gap", 5),
        )
        st = summarize_wave2(env, sp)
        isr = float(st["IS_16_23"].get("ret_pct") or 0.0)
        fr = float(st["Full_10Y"].get("ret_pct") or 0.0)
        fwr = float(st["Full_10Y"].get("wr_pct") or 0.0)
        min_r = min(min_r, fr); min_wr = min(min_wr, fwr)
        if isr <= 0.0 or fr <= 0.0 or (base_wr - fwr > 18.0):
            plat_ok = False
    return plat_ok, round(min_r, 1), round(min_wr, 1)


def eval_cfg(env: GrandSealEnv, role: str, cid: str, cfg: dict) -> dict:
    bc30, sc30 = _cost_pair(30)
    bc80, sc80 = _cost_pair(80)
    sim30 = simulate_grand_seal(
        env, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
        gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
        stage2_archetype=cfg.get("stage2_archetype"), abl_cfg=cfg.get("abl_cfg"),
        w2b_s1_weights=cfg.get("w2b_s1_weights"), w2b_s2_weights=cfg.get("w2b_s2_weights"),
        w3b_s1_recipe=cfg.get("w3b_s1_recipe"), w3b_s2_recipe=cfg.get("w3b_s2_recipe"),
        rwt5_super_thr=cfg.get("rwt5_super_thr"), rwt5_s2_thr=cfg.get("rwt5_s2_thr"),
        buy_cost=bc30, sell_cost=sc30, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
    )
    sim80 = simulate_grand_seal(
        env, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
        gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
        stage2_archetype=cfg.get("stage2_archetype"), abl_cfg=cfg.get("abl_cfg"),
        w2b_s1_weights=cfg.get("w2b_s1_weights"), w2b_s2_weights=cfg.get("w2b_s2_weights"),
        w3b_s1_recipe=cfg.get("w3b_s1_recipe"), w3b_s2_recipe=cfg.get("w3b_s2_recipe"),
        rwt5_super_thr=cfg.get("rwt5_super_thr"), rwt5_s2_thr=cfg.get("rwt5_s2_thr"),
        buy_cost=bc80, sell_cost=sc80, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
    )
    st30 = summarize_wave2(env, sim30)
    st80 = summarize_wave2(env, sim80)
    r30 = float(st30["Full_10Y"].get("ret_pct") or 0.0)
    r80 = float(st80["Full_10Y"].get("ret_pct") or 0.0)
    return {
        "role": role, "cid": cid, "cfg": cfg, "sim30": sim30, "sim80": sim80, "st30": st30, "st80": st80,
        "row": {
            "role": role, "cid": cid,
            "n": st30["Full_10Y"].get("n_trades", 0),
            "IS1623_wr": st30["IS_16_23"].get("wr_pct"), "IS1623_ret": st30["IS_16_23"].get("ret_pct"),
            "IS1624_wr": st30["IS_16_24"].get("wr_pct"), "IS1624_ret": st30["IS_16_24"].get("ret_pct"), "IS1624_ex2": st30["IS_16_24"].get("ex_top2_pct"),
            "OOS2426_wr": st30["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st30["OOS_24_26"].get("ret_pct"),
            "OOS2526_wr": st30["OOS_25_26"].get("wr_pct"), "OOS2526_ret": st30["OOS_25_26"].get("ret_pct"),
            "yr24": st30["Annual"]["2024"].get("ret_pct"), "yr25": st30["Annual"]["2025"].get("ret_pct"), "yr26": st30["Annual"]["2026"].get("ret_pct"),
            "Full10Y_wr": st30["Full_10Y"].get("wr_pct"), "Full10Y_ret": r30, "Full10Y_ex2": st30["Full_10Y"].get("ex_top2_pct"),
            "Full10Y_pl": st30["Full_10Y"].get("pl_ratio"), "Full10Y_mdd": st30["Full_10Y"].get("mdd_pct"),
            "bps80_wr": st80["Full_10Y"].get("wr_pct"), "bps80_ret": r80,
            "retent_80": round(r80 / r30 * 100.0, 1) if r30 > 1e-6 else 0.0,
        },
    }


def main() -> None:
    t0 = time.time()
    env = GrandSealEnv()
    ep_w6 = {
        "chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15,
        "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2,
        "heat_tighten": False, "w6_sniper": True, "w6_shield": False, "w6_mode": "full",
    }
    pruned_abl = {"use_w2c_scissor": False, "use_w2c_anti150": False}

    # Check d1_hl_techref_x_rd_cl active dates for transparency
    a_tr = env.w2b["d1_hl_techref_x_rd_cl"]
    nz_tr = np.flatnonzero(np.sum(np.isfinite(a_tr), axis=1) >= 10)
    print(f"d1_hl_techref_x_rd_cl active from {env.dates[nz_tr[0]]} to {env.dates[nz_tr[-1]]} ({len(nz_tr)} days)")

    # =========================================================================
    # 1. SHIELD COMBO CANDIDATES (Strictly from Stage 1 IS Winners)
    # =========================================================================
    sh_base_cfg = {
        "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": None,
        "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
        "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": ep_w6, "min_relay_up": 0.65, "relay_gap": 5,
    }
    sh_combos = [
        ("SH_BASE", None),
        ("SH_D307", {"h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.25}),
        ("SH_TECHREF", {"d1_hl_techref_x_rd_cl": 0.25}),
        ("SH_SCIS_US", {"d6_scis_us_minus_stk_20d": 0.25}),
        ("SH_D307_TECHREF", {"h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.22, "d1_hl_techref_x_rd_cl": 0.22}),
        ("SH_D307_SCISUS", {"h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18, "d6_scis_us_minus_stk_20d": 0.18}),
        ("SH_D307_TECHREF_SCISUS", {"h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18, "d1_hl_techref_x_rd_cl": 0.20, "d6_scis_us_minus_stk_20d": 0.15}),
        ("SH_D307_TECHREF_SCISHK", {"h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.20, "d1_hl_techref_x_rd_cl": 0.20, "d6_scis_hk_minus_stk_20d": 0.20}),
        ("SH_TECHREF_NSSEMI", {"d1_hl_techref_x_rd_cl": 0.22, "d1_ns_semi_x_hardtech_dd": 0.22}),
        ("SH_4F_STEEL", {"h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18, "d1_hl_techref_x_rd_cl": 0.20, "d6_scis_us_minus_stk_20d": 0.15, "d6_scis_hk_minus_stk_20d": 0.15}),
    ]
    sh_results = []
    for cid, w2b in sh_combos:
        cfg = {**sh_base_cfg, "w2b_s1_weights": w2b}
        res = eval_cfg(env, "SHIELD", cid, cfg)
        plat, pr, pwr = check_plateau(env, cfg)
        res["row"]["plat"] = plat; res["row"]["plat_min_ret"] = pr; res["row"]["plat_min_wr"] = pwr
        sh_results.append(res)

    print("\n=== STAGE 2 SHIELD COMBO RESULTS ===")
    print(pd.DataFrame([r["row"] for r in sh_results])[["cid", "n", "IS1623_wr", "IS1623_ret", "IS1624_wr", "IS1624_ret", "OOS2426_wr", "OOS2426_ret", "yr25", "yr26", "Full10Y_wr", "Full10Y_ret", "Full10Y_ex2", "bps80_wr", "bps80_ret", "retent_80", "plat"]].to_string(index=False))

    # =========================================================================
    # 2. BURST COMBO CANDIDATES (Strictly from Stage 1 IS Winners)
    # =========================================================================
    bu_base_cfg = {
        "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
        "entry_mode": "TwoStage_Relay", "slot_mode": "DynSlot_1_2", "gap_lo": -0.025, "gap_hi": 0.055,
        "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": ep_w6, "abl_cfg": pruned_abl,
        "min_relay_up": 0.65, "relay_gap": 5,
    }
    bu_combos = [
        ("BU_BASE", None, None, None),
        ("BU_TECHREF_BOTH", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35}, None),
        ("BU_USSEMI_S2", None, {"d6_us_semi_20d_x_a_semi_dd": 0.65}, None),
        ("BU_D306_S2", None, {"h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.65}, None),
        ("BU_TECHREF_USSEMI", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.55}, None),
        ("BU_TECHREF_D306", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.55}, None),
        ("BU_TECHREF_USSEMI_XQ", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.55, "d5_xq_vs_20cm_stealth": 0.30}, None),
        ("BU_TECHREF_USSEMI_D306", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.45, "h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.40}, None),
        ("BU_TECHREF_USSEMI_ICEXQ", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.45, "d5_ice_xq_x_prevldr": 0.35}, None),
        ("BU_4F_W2B", {"d1_hl_techref_x_rd_cl": 0.22, "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.15}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.45, "d5_xq_vs_20cm_stealth": 0.25, "h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.35}, None),
        ("BU_BASE_RWT15", None, None, 15.0),
        ("BU_BASE_RWT20", None, None, 20.0),
        ("BU_BASE_RWT25", None, None, 25.0),
        ("BU_TECHREF_USSEMI_RWT15", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.55}, 15.0),
        ("BU_TECHREF_USSEMI_RWT20", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.55}, 20.0),
        ("BU_TECHREF_USSEMI_RWT25", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.55}, 25.0),
        ("BU_TECHREF_BOTH_RWT20", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35}, 20.0),
        ("BU_TECHREF_USSEMI_XQ_RWT20", {"d1_hl_techref_x_rd_cl": 0.22}, {"d1_hl_techref_x_rd_cl": 0.35, "d6_us_semi_20d_x_a_semi_dd": 0.55, "d5_xq_vs_20cm_stealth": 0.30}, 20.0),
    ]
    bu_results = []
    for cid, w1, w2, rwt_s in bu_combos:
        cfg = {**bu_base_cfg, "w2b_s1_weights": w1, "w2b_s2_weights": w2, "rwt5_super_thr": rwt_s}
        res = eval_cfg(env, "BURST", cid, cfg)
        plat, pr, pwr = check_plateau(env, cfg)
        res["row"]["plat"] = plat; res["row"]["plat_min_ret"] = pr; res["row"]["plat_min_wr"] = pwr
        bu_results.append(res)

    print("\n=== STAGE 2 BURST COMBO RESULTS ===")
    print(pd.DataFrame([r["row"] for r in bu_results])[["cid", "n", "IS1623_wr", "IS1623_ret", "IS1624_wr", "IS1624_ret", "OOS2426_wr", "OOS2426_ret", "yr24", "yr25", "yr26", "Full10Y_wr", "Full10Y_ret", "Full10Y_ex2", "bps80_wr", "bps80_ret", "retent_80", "plat"]].to_string(index=False))

    # =========================================================================
    # 3. W3B PEARLS + W2B
    # =========================================================================
    w3b_c1_p5 = {
        "name": "W3B_C1_P5", "universe": "U_Strict20_Ov",
        "weights": {"d1_dry_turn_5_60": 0.2667, "d5_ix_gm_inflect_x_dd120": 0.1733, "d6_ix_rzmre5_x_dd60": 0.2133, "d2_ix_pm_x_light_x_dd120": 0.1867, "d5_ix_rev_ps_scis_x_dd120": 0.16},
        "fusion_mode": "geom", "renorm_mode": "per_stock", "w03_tilt": 0.15,
    }
    w3b_s1c_p5 = {
        "name": "W3B_S1C_P5", "universe": "U_Adap20_Ov",
        "weights": {"d8_hist_rebound_x_dd120": 0.353, "d5_ix_cl_yoy_x_dd60": 0.2353, "d1_dry_turn_5_60": 0.1566, "d2_eps_rev_30v90": 0.1276, "d3_clean_anti_150yi_x_prevldr": 0.1276},
        "fusion_mode": "geom", "renorm_mode": "era_neutral", "w03_tilt": 0.15,
    }
    ep_w3b_reg = {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}
    ep_w3b_asym = {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 55, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.15, "w6_shield_max_trail": 0.22}

    w3b_cfgs = [
        ("W3B_C1_BASE", {"trigger": "F6_16", "archetype": "", "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050, "exit_mode": "RegimeAdapt_S0", "exit_params": ep_w3b_reg, "w3b_s1_recipe": w3b_c1_p5, "w2b_s1_weights": None, "min_relay_up": 0.65, "relay_gap": 5}),
        ("W3B_C1_W2B", {"trigger": "F6_16", "archetype": "", "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050, "exit_mode": "RegimeAdapt_S0", "exit_params": ep_w3b_reg, "w3b_s1_recipe": w3b_c1_p5, "w2b_s1_weights": {"d2_sw2_gold_x_mr40": 0.20, "d4_ix_net_auth_x_mr40": 0.18}, "min_relay_up": 0.65, "relay_gap": 5}),
        ("W3B_S1C_BASE", {"trigger": "S1_EOD_ge60_causal", "archetype": "", "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050, "exit_mode": "AsymTail_W6_Sniper", "exit_params": ep_w3b_asym, "w3b_s1_recipe": w3b_s1c_p5, "w2b_s1_weights": None, "min_relay_up": 0.65, "relay_gap": 5}),
        ("W3B_S1C_D306", {"trigger": "S1_EOD_ge60_causal", "archetype": "", "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050, "exit_mode": "AsymTail_W6_Sniper", "exit_params": ep_w3b_asym, "w3b_s1_recipe": w3b_s1c_p5, "w2b_s1_weights": {"h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.22}, "min_relay_up": 0.65, "relay_gap": 5}),
        ("W3B_S1C_D306_ICEXQ", {"trigger": "S1_EOD_ge60_causal", "archetype": "", "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050, "exit_mode": "AsymTail_W6_Sniper", "exit_params": ep_w3b_asym, "w3b_s1_recipe": w3b_s1c_p5, "w2b_s1_weights": {"h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.20, "d5_ice_xq_x_prevldr": 0.18}, "min_relay_up": 0.65, "relay_gap": 5}),
    ]
    w3b_results = []
    for cid, cfg in w3b_cfgs:
        res = eval_cfg(env, "W3B", cid, cfg)
        plat, pr, pwr = check_plateau(env, cfg)
        res["row"]["plat"] = plat
        w3b_results.append(res)

    print("\n=== STAGE 2 W3B + W2B RESULTS ===")
    print(pd.DataFrame([r["row"] for r in w3b_results])[["cid", "n", "IS1623_wr", "IS1623_ret", "IS1624_wr", "IS1624_ret", "OOS2426_wr", "OOS2426_ret", "yr24", "yr25", "yr26", "Full10Y_wr", "Full10Y_ret", "Full10Y_ex2", "bps80_wr", "bps80_ret", "retent_80", "plat"]].to_string(index=False))

    # =========================================================================
    # 4. DUAL-RAIL BLENDS across Top Shield x Top Burst (strictly plat=True!)
    # =========================================================================
    sh_map = {r["cid"]: r for r in sh_results if r["row"]["plat"]}
    bu_map = {r["cid"]: r for r in bu_results if r["row"]["plat"]}
    w3_map = {r["cid"]: r for r in w3b_results if r["row"]["plat"]}

    blend_rows = []
    sh_picks = ["SH_BASE", "SH_D307", "SH_TECHREF", "SH_D307_TECHREF", "SH_D307_SCISUS", "SH_D307_TECHREF_SCISUS", "SH_4F_STEEL"]
    bu_picks = ["BU_BASE", "BU_TECHREF_BOTH", "BU_USSEMI_S2", "BU_TECHREF_USSEMI", "BU_TECHREF_USSEMI_XQ", "BU_TECHREF_USSEMI_D306", "BU_BASE_RWT15", "BU_TECHREF_USSEMI_RWT20"]
    for sk in sh_picks:
        if sk not in sh_map: continue
        for bk in bu_picks:
            if bk not in bu_map: continue
            sa, sb = sh_map[sk], bu_map[bk]
            for wa in (0.25, 0.30, 0.35):
                b30 = summarize_blend(env, sa["sim30"], sb["sim30"], wa, False)
                b80 = summarize_blend(env, sa["sim80"], sb["sim80"], wa, False)
                f30, f80 = b30["Full_10Y"], b80["Full_10Y"]
                r30, r80 = float(f30["ret_pct"]), float(f80["ret_pct"])
                blend_rows.append({
                    "blend": f"{sk}x{bk}_{int(wa*100)}_{int((1-wa)*100)}",
                    "n": f30["n_trades"],
                    "IS1623_wr": b30["IS_16_23"]["wr_pct"], "IS1623_ret": b30["IS_16_23"]["ret_pct"],
                    "IS1624_wr": b30["IS_16_24"]["wr_pct"], "IS1624_ret": b30["IS_16_24"]["ret_pct"], "IS1624_ex2": b30["IS_16_24"]["ex_top2_pct"],
                    "OOS2426_wr": b30["OOS_24_26"]["wr_pct"], "OOS2426_ret": b30["OOS_24_26"]["ret_pct"],
                    "OOS2526_wr": b30["OOS_25_26"]["wr_pct"], "OOS2526_ret": b30["OOS_25_26"]["ret_pct"],
                    "yr24": b30["yr24"]["ret_pct"], "yr25": b30["yr25"]["ret_pct"], "yr26": b30["yr26"]["ret_pct"],
                    "Full10Y_wr": f30["wr_pct"], "Full10Y_ret": r30, "Full10Y_ex2": f30["ex_top2_pct"], "MDD": f30["mdd_pct"],
                    "bps80_wr": f80["wr_pct"], "bps80_ret": r80,
                    "retent_80": round(r80 / r30 * 100.0, 1) if r30 > 1e-6 else 0.0,
                })

    # Also test Shield x W3B_S1C_D306_ICEXQ and W3B_C1_W2B x Burst
    for sk, sa in [("SH_D307_TECHREF", sh_map.get("SH_D307_TECHREF")), ("W3B_C1_W2B", w3_map.get("W3B_C1_W2B"))]:
        if sa is None: continue
        for bk, sb in [("W3B_S1C_D306_ICEXQ", w3_map.get("W3B_S1C_D306_ICEXQ")), ("BU_TECHREF_USSEMI", bu_map.get("BU_TECHREF_USSEMI"))]:
            if sb is None: continue
            for wa in (0.25, 0.35, 0.50):
                b30 = summarize_blend(env, sa["sim30"], sb["sim30"], wa, False)
                b80 = summarize_blend(env, sa["sim80"], sb["sim80"], wa, False)
                f30, f80 = b30["Full_10Y"], b80["Full_10Y"]
                r30, r80 = float(f30["ret_pct"]), float(f80["ret_pct"])
                blend_rows.append({
                    "blend": f"{sk}x{bk}_{int(wa*100)}_{int((1-wa)*100)}",
                    "n": f30["n_trades"],
                    "IS1623_wr": b30["IS_16_23"]["wr_pct"], "IS1623_ret": b30["IS_16_23"]["ret_pct"],
                    "IS1624_wr": b30["IS_16_24"]["wr_pct"], "IS1624_ret": b30["IS_16_24"]["ret_pct"], "IS1624_ex2": b30["IS_16_24"]["ex_top2_pct"],
                    "OOS2426_wr": b30["OOS_24_26"]["wr_pct"], "OOS2426_ret": b30["OOS_24_26"]["ret_pct"],
                    "OOS2526_wr": b30["OOS_25_26"]["wr_pct"], "OOS2526_ret": b30["OOS_25_26"]["ret_pct"],
                    "yr24": b30["yr24"]["ret_pct"], "yr25": b30["yr25"]["ret_pct"], "yr26": b30["yr26"]["ret_pct"],
                    "Full10Y_wr": f30["wr_pct"], "Full10Y_ret": r30, "Full10Y_ex2": f30["ex_top2_pct"], "MDD": f30["mdd_pct"],
                    "bps80_wr": f80["wr_pct"], "bps80_ret": r80,
                    "retent_80": round(r80 / r30 * 100.0, 1) if r30 > 1e-6 else 0.0,
                })

    df_bl = pd.DataFrame(blend_rows).sort_values(["IS1624_ret", "IS1624_wr"], ascending=False)
    df_bl.to_csv(SEAL_DIR / "_stage2_blends.csv", index=False)
    print(f"\n=== TOP 25 DUAL-RAIL BLENDS (Sorted strictly by IS1624_ret) [{time.time()-t0:.1f}s | RSS={rss_mb()} MB] ===")
    print(df_bl.head(25).to_string(index=False))


if __name__ == "__main__":
    main()

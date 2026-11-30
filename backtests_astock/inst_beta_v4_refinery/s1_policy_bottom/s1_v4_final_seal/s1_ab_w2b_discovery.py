#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_ab_w2b_discovery.py
Systematic A/B Incremental Absorption of W2B Top 60 Steel Factors + h_S1_D1_02 Regime Timing
on top of A2_CrossDomain_Master & W3B Parsimonious 5F Champions.
Evaluates IS_16_23, IS_16_24, OOS_24_26, OOS_25_26, Full_10Y, ex_top2, and 80bps retention.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_grand_seal_engine import (
    SEAL_DIR, GrandSealEnv, _cost_pair, compute_ex_topk, rss_mb, simulate_grand_seal, summarize_wave2,
)
from wave2_burst_experiment import summarize_blend

W2B_CANDIDATES = [
    # Prompt-highlighted + Orthogonal Cluster Leaders across all 7 domains
    "d1_route3_tech_policy_named",
    "d1_ns_semi_x_hardtech_dd",
    "d1_p2_surp_x_hardtech",
    "d1_rwt5_x_mr40_dd120",
    "d1_hl_techref_x_rd_cl",
    "d1_hl_mareform_x_mid_tech",
    "d1_hl_ipopause_x_subnew",
    "d1_route_phase2_day4_15_tech",
    "d1_ns_ma_x_midcap",
    "d2_sw2_gold_x_dd120",
    "d2_sw2_lmr_x_dd120",
    "d2_res_sw2_hz60_x_mr40_dd120",
    "d2_sw2_gold_x_mr40",
    "h_S1_D3_07_Beta_Amplified_Oversold_Score",
    "h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion",
    "d4_ix_net_auth_x_mr40",
    "d4_ix_ir_surge_x_dd60",
    "d4b_br_eps_rev_x_dd60",
    "d4c_mainop_top_gm_x_ht_rev",
    "d4c_ir_concept_x_dd60",
    "d5_xq_vs_20cm_stealth",
    "d5_ice_xq_x_prevldr",
    "d5_xq_quiet_before_storm",
    "d6_scis_hk_minus_stk_20d",
    "d6_scis_us_minus_stk_20d",
    "d6_us_semi_20d_x_a_semi_dd",
    "d6_us_boom20_x_stk_dd60",
    "d6_us_cloud_20d_x_a_sw_dd",
]


def _rec_row(fam: str, label: str, st30: dict, st80: dict | None = None) -> dict:
    f30 = st30["Full_10Y"]
    is23 = st30["IS_16_23"]
    is24 = st30["IS_16_24"]
    o24 = st30["OOS_24_26"]
    o25 = st30["OOS_25_26"]
    ann = st30.get("Annual") or {}
    y24 = ann.get("2024") or st30.get("yr24") or {}
    y25 = ann.get("2025") or st30.get("yr25") or {}
    y26 = ann.get("2026") or st30.get("yr26") or {}
    f80 = st80["Full_10Y"] if st80 else {}
    r30 = float(f30.get("ret_pct") or 0.0)
    r80 = float(f80.get("ret_pct") or 0.0) if st80 else None
    retent = round(r80 / r30 * 100.0, 1) if (r80 is not None and r30 > 1e-6) else None
    return {
        "family": fam,
        "variant": label,
        "n": f30.get("n_trades", 0),
        "IS1623_wr": is23.get("wr_pct"),
        "IS1623_ret": is23.get("ret_pct"),
        "IS1623_ex2": is23.get("ex_top2_pct"),
        "IS1624_wr": is24.get("wr_pct"),
        "IS1624_ret": is24.get("ret_pct"),
        "IS1624_ex2": is24.get("ex_top2_pct"),
        "OOS2426_wr": o24.get("wr_pct"),
        "OOS2426_ret": o24.get("ret_pct"),
        "OOS2526_wr": o25.get("wr_pct"),
        "OOS2526_ret": o25.get("ret_pct"),
        "yr24_ret": y24.get("ret_pct"),
        "yr25_ret": y25.get("ret_pct"),
        "yr26_ret": y26.get("ret_pct"),
        "Full10Y_wr": f30.get("wr_pct"),
        "Full10Y_ret": f30.get("ret_pct"),
        "Full10Y_ex2": f30.get("ex_top2_pct"),
        "Full10Y_pl": f30.get("pl_ratio"),
        "Full10Y_mdd": f30.get("mdd_pct"),
        "Full10Y_sharpe": f30.get("sharpe"),
        "bps80_wr": f80.get("wr_pct") if st80 else None,
        "bps80_ret": r80,
        "retent_80": retent,
    }


def main() -> None:
    t0 = time.time()
    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    env = GrandSealEnv()
    bc30, sc30 = _cost_pair(30)
    bc80, sc80 = _cost_pair(80)

    ep_w6 = {
        "chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15,
        "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2,
        "heat_tighten": False, "w6_sniper": True, "w6_shield": False, "w6_mode": "full",
    }
    pruned_abl = {"use_w2c_scissor": False, "use_w2c_anti150": False}

    w3b_c1_p5 = {
        "name": "W3B_C1_P5",
        "universe": "U_Strict20_Ov",
        "weights": {
            "d1_dry_turn_5_60": 0.2667, "d5_ix_gm_inflect_x_dd120": 0.1733,
            "d6_ix_rzmre5_x_dd60": 0.2133, "d2_ix_pm_x_light_x_dd120": 0.1867,
            "d5_ix_rev_ps_scis_x_dd120": 0.16,
        },
        "fusion_mode": "geom", "renorm_mode": "per_stock", "w03_tilt": 0.15,
    }
    w3b_s1c_p5 = {
        "name": "W3B_S1C_P5",
        "universe": "U_Adap20_Ov",
        "weights": {
            "d8_hist_rebound_x_dd120": 0.353, "d5_ix_cl_yoy_x_dd60": 0.2353,
            "d1_dry_turn_5_60": 0.1566, "d2_eps_rev_30v90": 0.1276,
            "d3_clean_anti_150yi_x_prevldr": 0.1276,
        },
        "fusion_mode": "geom", "renorm_mode": "era_neutral", "w03_tilt": 0.15,
    }
    ep_w3b_reg = {
        "dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12,
        "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05,
    }
    ep_w3b_asym = {
        "chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 55,
        "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2,
        "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.15, "w6_shield_max_trail": 0.22,
    }

    rows = []

    # 1. Baselines (Exact Parity)
    sim_sh_base = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "ClusterRelay_Win5", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
    sim_sh_base_80 = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "ClusterRelay_Win5", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, buy_cost=bc80, sell_cost=sc80, min_relay_up=0.65, relay_gap=5)
    rows.append(_rec_row("A2_SHIELD", "BASELINE", summarize_wave2(env, sim_sh_base), summarize_wave2(env, sim_sh_base_80)))

    sim_sh_bak = simulate_grand_seal(env, "S1_EOD_ge60_causal", "D20_W03_Shield", "ClusterRelay_Win5", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.60, relay_gap=4)
    sim_sh_bak_80 = simulate_grand_seal(env, "S1_EOD_ge60_causal", "D20_W03_Shield", "ClusterRelay_Win5", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, buy_cost=bc80, sell_cost=sc80, min_relay_up=0.60, relay_gap=4)
    rows.append(_rec_row("A2_SHIELD_CAUSAL", "BASELINE", summarize_wave2(env, sim_sh_bak), summarize_wave2(env, sim_sh_bak_80)))

    sim_bu_base = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
    sim_bu_base_80 = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, buy_cost=bc80, sell_cost=sc80, min_relay_up=0.65, relay_gap=5)
    rows.append(_rec_row("A2_BURST_DYNSLOT", "BASELINE", summarize_wave2(env, sim_bu_base), summarize_wave2(env, sim_bu_base_80)))

    sim_bu_s1 = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="UX2_Purified_Burst20", buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
    sim_bu_s1_80 = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="UX2_Purified_Burst20", buy_cost=bc80, sell_cost=sc80, min_relay_up=0.65, relay_gap=5)
    rows.append(_rec_row("A2_BURST_SLOTS1", "BASELINE", summarize_wave2(env, sim_bu_s1), summarize_wave2(env, sim_bu_s1_80)))

    sim_c1p5 = simulate_grand_seal(env, "F6_16", "", "ClusterRelay_Win5", "Slots_1", -0.025, 0.050, "RegimeAdapt_S0", ep_w3b_reg, w3b_s1_recipe=w3b_c1_p5, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
    sim_c1p5_80 = simulate_grand_seal(env, "F6_16", "", "ClusterRelay_Win5", "Slots_1", -0.025, 0.050, "RegimeAdapt_S0", ep_w3b_reg, w3b_s1_recipe=w3b_c1_p5, buy_cost=bc80, sell_cost=sc80, min_relay_up=0.65, relay_gap=5)
    rows.append(_rec_row("W3B_C1_P5", "BASELINE", summarize_wave2(env, sim_c1p5), summarize_wave2(env, sim_c1p5_80)))

    sim_s1cp5 = simulate_grand_seal(env, "S1_EOD_ge60_causal", "", "ClusterRelay_Win5", "Slots_1", -0.025, 0.050, "AsymTail_W6_Sniper", ep_w3b_asym, w3b_s1_recipe=w3b_s1c_p5, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
    sim_s1cp5_80 = simulate_grand_seal(env, "S1_EOD_ge60_causal", "", "ClusterRelay_Win5", "Slots_1", -0.025, 0.050, "AsymTail_W6_Sniper", ep_w3b_asym, w3b_s1_recipe=w3b_s1c_p5, buy_cost=bc80, sell_cost=sc80, min_relay_up=0.65, relay_gap=5)
    rows.append(_rec_row("W3B_S1C_P5", "BASELINE", summarize_wave2(env, sim_s1cp5), summarize_wave2(env, sim_s1cp5_80)))

    # Dual-Rail baseline
    rows.append(_rec_row("DUAL_RAIL_25_75", "BASELINE_A2", summarize_blend(env, sim_sh_base, sim_bu_base, 0.25, False), summarize_blend(env, sim_sh_base_80, sim_bu_base_80, 0.25, False)))

    # 2. Single-Factor W2B A/B on A2_SHIELD
    for fn in W2B_CANDIDATES:
        for wt in (0.25, 0.55):
            s = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "ClusterRelay_Win5", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, w2b_s1_weights={fn: wt}, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
            rows.append(_rec_row("A2_SHIELD", f"+{fn}@{wt}", summarize_wave2(env, s)))

    # 3. Single-Factor W2B A/B on A2_BURST_DYNSLOT (Stage2 only AND Both)
    for fn in W2B_CANDIDATES:
        for wt in (0.35, 0.70):
            s_s2 = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, w2b_s1_weights=None, w2b_s2_weights={fn: wt}, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
            rows.append(_rec_row("A2_BURST_S2ONLY", f"+{fn}@{wt}", summarize_wave2(env, s_s2)))
            s_both = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, w2b_s1_weights={fn: wt * 0.6}, w2b_s2_weights={fn: wt}, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
            rows.append(_rec_row("A2_BURST_BOTH", f"+{fn}@{wt}", summarize_wave2(env, s_both)))

    # 4. Single-Factor W2B A/B on W3B_C1_P5 and W3B_S1C_P5
    for fn in W2B_CANDIDATES:
        s1 = simulate_grand_seal(env, "F6_16", "", "ClusterRelay_Win5", "Slots_1", -0.025, 0.050, "RegimeAdapt_S0", ep_w3b_reg, w3b_s1_recipe=w3b_c1_p5, w2b_s1_weights={fn: 0.22}, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
        rows.append(_rec_row("W3B_C1_P5", f"+{fn}@0.22", summarize_wave2(env, s1)))
        s2 = simulate_grand_seal(env, "S1_EOD_ge60_causal", "", "ClusterRelay_Win5", "Slots_1", -0.025, 0.050, "AsymTail_W6_Sniper", ep_w3b_asym, w3b_s1_recipe=w3b_s1c_p5, w2b_s1_weights={fn: 0.22}, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
        rows.append(_rec_row("W3B_S1C_P5", f"+{fn}@0.22", summarize_wave2(env, s2)))

    # 5. h_S1_D1_02 Regime Timing Experiments on A2_BURST_DYNSLOT & A2_SHIELD
    for thr in (15.0, 20.0, 25.0, 30.0, 40.0):
        s_sup = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, rwt5_super_thr=thr, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
        rows.append(_rec_row("TIMING_RWT5_SUPER", f"rwt5_super>={thr:.0f}", summarize_wave2(env, s_sup)))
    for thr in (15.0, 20.0, 25.0, 35.0):
        s_s2t = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, rwt5_s2_thr=thr, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
        rows.append(_rec_row("TIMING_RWT5_S2", f"rwt5_s2>={thr:.0f}", summarize_wave2(env, s_s2t)))
    for thr in (5.0, 10.0, 15.0):
        s_gt = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "TwoStage_Relay", "DynSlot_1_2", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, stage2_archetype="CD4_UX2_W2AC", abl_cfg=pruned_abl, rwt5_gate_thr=thr, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
        rows.append(_rec_row("TIMING_RWT5_GATE_BURST", f"rwt5_gate>={thr:.0f}", summarize_wave2(env, s_gt)))
        s_gt_sh = simulate_grand_seal(env, "Ladder_S1_F616", "D20_W03_Shield", "ClusterRelay_Win5", "Slots_1", -0.025, 0.055, "AsymTail_D10_P12_F8_T15", ep_w6, rwt5_gate_thr=thr, buy_cost=bc30, sell_cost=sc30, min_relay_up=0.65, relay_gap=5)
        rows.append(_rec_row("TIMING_RWT5_GATE_SHIELD", f"rwt5_gate>={thr:.0f}", summarize_wave2(env, s_gt_sh)))

    df = pd.DataFrame(rows)
    df.to_csv(SEAL_DIR / "_ab_w2b_discovery.csv", index=False)
    print(f"[AB Discovery DONE] {len(df)} runs in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")

    # Print clear comparison of variants beating BASELINE in IS AND Full
    for fam in ("A2_SHIELD", "A2_BURST_S2ONLY", "A2_BURST_BOTH", "W3B_C1_P5", "W3B_S1C_P5", "TIMING_RWT5_SUPER", "TIMING_RWT5_S2", "TIMING_RWT5_GATE_BURST", "TIMING_RWT5_GATE_SHIELD"):
        base_fam = "A2_BURST_DYNSLOT" if "BURST" in fam or "RWT5_S" in fam else ("A2_SHIELD" if "SHIELD" in fam else fam)
        b_row = df[(df["family"] == base_fam) & (df["variant"] == "BASELINE")].iloc[0]
        sub = df[df["family"] == fam].copy()
        # Winners strictly >= baseline IS1624_ret or IS1623_ret AND >= baseline Full10Y_ret & wr
        sub["d_IS23"] = sub["IS1623_ret"] - b_row["IS1623_ret"]
        sub["d_IS24"] = sub["IS1624_ret"] - b_row["IS1624_ret"]
        sub["d_Full"] = sub["Full10Y_ret"] - b_row["Full10Y_ret"]
        sub["d_WR"] = sub["Full10Y_wr"] - b_row["Full10Y_wr"]
        sub["d_ex2"] = sub["Full10Y_ex2"] - b_row["Full10Y_ex2"]
        sub["d_OOS24"] = sub["OOS2426_ret"] - b_row["OOS2426_ret"]
        winners = sub[(sub["d_IS24"] > 0) | (sub["d_IS23"] > 0) | (sub["d_WR"] > 0)].sort_values(["d_WR", "d_Full"], ascending=False)
        print(f"\n=== {fam} (BASE: n={b_row['n']} WR={b_row['Full10Y_wr']}% Ret={b_row['Full10Y_ret']}% ex2={b_row['Full10Y_ex2']}% IS23={b_row['IS1623_ret']}% IS24={b_row['IS1624_ret']}% OOS24={b_row['OOS2426_ret']}%) ===")
        if winners.empty:
            print("  No positive variants.")
        else:
            print(winners[["variant", "n", "IS1623_wr", "IS1623_ret", "IS1624_wr", "IS1624_ret", "OOS2426_wr", "OOS2426_ret", "Full10Y_wr", "Full10Y_ret", "Full10Y_ex2", "d_IS24", "d_Full", "d_WR", "d_ex2"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()

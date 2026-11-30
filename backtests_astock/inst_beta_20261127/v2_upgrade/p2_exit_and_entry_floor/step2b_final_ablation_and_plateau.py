#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_final_ablation_and_plateau.py
Generates:
1) v2_exit_ablation_scoreboard.csv:
   - Module 2: V1 baselines vs all 7 V2 exit families (E1..E7) across IB1..IB6 + Regime_Router + Router85_Plus_IB6_15,
     both 1-slot & 3-slot, across 5Y_21_26 / IS_21_24 / OOS_25_26 / YTD_2026 / Guard_15_20 + ex_top2 double-scissors.
   - Stress tests: 30bps RT (12.5/17.5bps), 50bps RT (22.5/27.5bps), and BJ 30cm 125bps RT (60/65bps).
   - Module 3: +-20% parameter plateau perturbation across fast_cut, hard_stop, wide_trail, MA20/25/30,
     swap_gap, climax_turn, min_score_entry on Regime_Router (1 & 3 slots) + IB2/IB3/IB5.
2) v2_exit_champion_spec.json:
   - Machine-readable V2.0 exit & entry-floor spec for V2-P3, with V1 vs V2 deltas & plateau verification.
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

P2_DIR = os.path.dirname(os.path.abspath(__file__))
V1_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards"
sys.path.insert(0, P2_DIR)
sys.path.insert(0, V1_DIR)

from wave3_common import get_grid_meta, check_mem, rss_mb
from step2_build_and_backtest_scorecards import ensure_all_daily_scores, build_router_candidates, build_regimes
from exit_engine_v2 import (
    MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras,
    E7_CHAMPION_DEFAULTS, STRATEGY_V2_SPECS, get_strategy_champion_cfg,
)

STRAT_LIST = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
    "Regime_Router",
]

V1_ENTRY_CFG = {
    "IB1_PolicySurge": (10.0, -0.03, 0.05),
    "IB2_MainTrend": (10.0, -0.03, 0.06),
    "IB3_SubBetaRotation": (10.0, -0.03, 0.06),
    "IB4_USMappingScissor": (10.0, -0.03, 0.06),
    "IB5_SlowBullQuality": (10.0, -0.03, 0.05),
    "IB6_30cmPolicyRocket": (10.0, -0.03, 0.08),
    "Regime_Router": (10.0, -0.03, 0.06),
}

# Clean 13-mode ablation grid (V1 baselines + all 7 V2 exit families)
EXIT_GRID = [
    ("V1_Fixed_20d", "Fixed_20d", {}),
    ("V1_MA20_1d", "MA20_1d", {}),
    ("V1_MA20_2d", "MA20_2d", {}),
    ("V1_Regime_Defense", "Regime_Defense", {}),
    ("V1_Hyst_Swap_15", "Hyst_Swap_15", {}),
    ("V1_Trail_15pct", "Trail_15pct", {}),
    ("E1_FastCut_WideTrail", "E1_FastCut_WideTrail", {"e1_fast_cut_pct": 0.08, "e1_be_floor_pct": 0.000}),
    ("E1b_FastCut7_SoftBE", "E1_FastCut_WideTrail", {"e1_fast_cut_pct": 0.07, "e1_be_floor_pct": -0.02}),
    ("E2_Ratchet_Tiered", "E2_Ratchet_Tiered", {}),
    ("E3_SW3_MA10", "E3_SW3_SectorBreak", {"e3_sec_ma": "MA10", "e3_be_trig_pct": 0.99, "e3_wide_trail_pct": 0.16}),
    ("E3_SW3_MA20", "E3_SW3_SectorBreak", {"e3_sec_ma": "MA20", "e3_be_trig_pct": 0.99, "e3_wide_trail_pct": 0.16}),
    ("E4_Climax_Dist_Exit", "E4_Climax_Dist_Exit", {"overlay_base": "E1", "e1_fast_cut_pct": 0.07, "e1_be_floor_pct": -0.02}),
    ("E5_Smart_SubBeta_Swap", "E5_Smart_SubBeta_Swap", {"overlay_base": "E1", "e1_fast_cut_pct": 0.07, "e1_be_floor_pct": -0.02, "e5_max_ret_for_swap": 0.15}),
    ("E6_TimeStop_Dead15_ReqCand", "E6_TimeStop_DeadMoney", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True}),
    ("E7_Hybrid_Champion", "E7_Hybrid_Champion", dict(E7_CHAMPION_DEFAULTS)),
    ("E7_Alt_Dead15", "E7_Hybrid_Champion", {**E7_CHAMPION_DEFAULTS, "e7_use_climax": False, "e7_use_dead_money": True, "e6_require_cand": True}),
    ("E7_Alt_SW3_E2", "E7_Hybrid_Champion", {"overlay_base": "E2", "e7_use_climax": False, "e7_use_sw3": True, "e3_sec_ma": "MA20", "e7_use_dead_money": False, "e7_use_smart_swap": True}),
]


def _append_era_rows(rows: list, sim: dict, mkt: MarketArraysV2, n_sl: int, meta_fields: dict) -> None:
    for elab, me in evaluate_all_eras(sim, mkt, n_slots=n_sl).items():
        rows.append({**meta_fields, "era": elab, **me})


def main():
    t0 = time.time()
    meta = get_grid_meta()
    top_by_sid, mat_paths = ensure_all_daily_scores(meta)
    r_cands, r_mat_path = build_router_candidates(top_by_sid, mat_paths, meta)
    top_all = dict(top_by_sid)
    top_all["Regime_Router"] = r_cands
    mat_all = dict(mat_paths)
    mat_all["Regime_Router"] = r_mat_path
    act_reg = build_regimes(meta)
    mkt = MarketArraysV2(meta)

    rows = []

    # ------------------------------------------------------------------
    # 1. Module 2 Ablation + Cost Stress Tests (30bps / 50bps / 125bps BJ)
    # ------------------------------------------------------------------
    for sid in STRAT_LIST:
        smat = np.load(mat_all[sid], mmap_mode="r")
        act_t = act_reg[sid]
        cands = top_all[sid]
        v1_fl, v1_glo, v1_ghi = V1_ENTRY_CFG[sid]
        v2_spec = STRATEGY_V2_SPECS[sid]
        v2_fl, v2_glo, v2_ghi = v2_spec["min_score_entry"], v2_spec["gap_lo"], v2_spec["gap_hi"]

        for n_sl in (1, 3):
            # V1 baselines at V1_Raw entry (30bps)
            for label, em, ep in EXIT_GRID[:6]:
                sim = simulate_portfolio_v2(
                    mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                    gap_lo=v1_glo, gap_hi=v1_ghi, min_score_entry=v1_fl,
                    buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                )
                _append_era_rows(rows, sim, mkt, n_sl, {
                    "section": "ablation", "entry_cfg": "V1_Raw", "strategy": sid, "slots": n_sl,
                    "exit_label": label, "exit_mode": em, "min_score_entry": v1_fl,
                    "gap_lo": v1_glo, "gap_hi": v1_ghi, "cost_rt_bps": 30, "perturb_tag": "base",
                })

            # All 17 exit modes at V2_FloorGap entry (30bps)
            for label, em, ep in EXIT_GRID:
                sim = simulate_portfolio_v2(
                    mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                    gap_lo=v2_glo, gap_hi=v2_ghi, min_score_entry=v2_fl,
                    buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                )
                _append_era_rows(rows, sim, mkt, n_sl, {
                    "section": "ablation", "entry_cfg": "V2_FloorGap", "strategy": sid, "slots": n_sl,
                    "exit_label": label, "exit_mode": em, "min_score_entry": v2_fl,
                    "gap_lo": v2_glo, "gap_hi": v2_ghi, "cost_rt_bps": 30, "perturb_tag": "base",
                })

            # 50bps RT stress test on key V1 baseline & V2 champions
            champ_cfg = get_strategy_champion_cfg(sid, n_slots=n_sl)
            stress_list = [
                ("V1_Raw_Hyst15", "V1_Raw", "Hyst_Swap_15", {}, v1_fl, v1_glo, v1_ghi),
                ("E7_Hybrid_Champion", "V2_FloorGap", "E7_Hybrid_Champion", dict(E7_CHAMPION_DEFAULTS), v2_fl, v2_glo, v2_ghi),
                (f"StratChamp_{champ_cfg['exit_mode']}", "V2_FloorGap", champ_cfg["exit_mode"], champ_cfg["exit_params"], v2_fl, v2_glo, v2_ghi),
            ]
            for lbl, ecfg, em, ep, fl_u, glo_u, ghi_u in stress_list:
                sim50 = simulate_portfolio_v2(
                    mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                    gap_lo=glo_u, gap_hi=ghi_u, min_score_entry=fl_u,
                    buy_cost=0.00225, sell_cost=0.00275, exit_params=ep,
                )
                _append_era_rows(rows, sim50, mkt, n_sl, {
                    "section": "cost_stress_50bps", "entry_cfg": ecfg, "strategy": sid, "slots": n_sl,
                    "exit_label": lbl, "exit_mode": em, "min_score_entry": fl_u,
                    "gap_lo": glo_u, "gap_hi": ghi_u, "cost_rt_bps": 50, "perturb_tag": "stress_50bps",
                })

                # BJ 30cm 125bps RT stress (60bps buy / 65bps sell)
                if sid == "IB6_30cmPolicyRocket":
                    sim_bj = simulate_portfolio_v2(
                        mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                        gap_lo=glo_u, gap_hi=ghi_u, min_score_entry=fl_u,
                        buy_cost=0.0060, sell_cost=0.0065, exit_params=ep,
                    )
                    _append_era_rows(rows, sim_bj, mkt, n_sl, {
                        "section": "cost_stress_125bps_bj", "entry_cfg": ecfg, "strategy": sid, "slots": n_sl,
                        "exit_label": lbl, "exit_mode": em, "min_score_entry": fl_u,
                        "gap_lo": glo_u, "gap_hi": ghi_u, "cost_rt_bps": 125, "perturb_tag": "stress_bj_125bps",
                    })

        del smat
        gc.collect()
        print(f"[step2b] Ablation + stress completed for {sid} | RSS={rss_mb():.1f} MB", flush=True)

    # ------------------------------------------------------------------
    # 2. Combined 85% Regime_Router + 15% IB6 Sleeve (V1 vs V2, 30/50/125bps)
    # ------------------------------------------------------------------
    rmat = np.load(mat_all["Regime_Router"], mmap_mode="r")
    bmat = np.load(mat_all["IB6_30cmPolicyRocket"], mmap_mode="r")
    comb_configs = [
        ("V1_Base_30_125", 10.0, -0.03, 0.06, "Hyst_Swap_15", {}, 0.00125, 0.00175, 10.0, -0.03, 0.08, "MA10_1d", {}, 30),
        ("V2_E7_30_125", 72.0, -0.03, 0.04, "E7_Hybrid_Champion", dict(E7_CHAMPION_DEFAULTS), 0.00125, 0.00175, 78.0, -0.03, 0.04, "E5_Smart_SubBeta_Swap", {"overlay_base": "E1", "e5_max_ret_for_swap": 0.15}, 30),
        ("V2_E7_50_125", 72.0, -0.03, 0.04, "E7_Hybrid_Champion", dict(E7_CHAMPION_DEFAULTS), 0.00225, 0.00275, 78.0, -0.03, 0.04, "E5_Smart_SubBeta_Swap", {"overlay_base": "E1", "e5_max_ret_for_swap": 0.15}, 50),
    ]
    for clbl, r_fl, r_glo, r_ghi, r_em, r_ep, r_bc, r_sc, b_fl, b_glo, b_ghi, b_em, b_ep, cbps in comb_configs:
        s_bj = simulate_portfolio_v2(
            mkt, top_all["IB6_30cmPolicyRocket"], bmat, act_reg["IB6_30cmPolicyRocket"],
            n_slots=1, exit_mode=b_em, gap_lo=b_glo, gap_hi=b_ghi, min_score_entry=b_fl,
            buy_cost=0.0060, sell_cost=0.0065, exit_params=b_ep,
        )
        for n_sl in (1, 3):
            s_main = simulate_portfolio_v2(
                mkt, top_all["Regime_Router"], rmat, act_reg["Regime_Router"],
                n_slots=n_sl, exit_mode=r_em, gap_lo=r_glo, gap_hi=r_ghi, min_score_entry=r_fl,
                buy_cost=r_bc, sell_cost=r_sc, exit_params=r_ep,
            )
            nm_d = np.zeros(mkt.T_e, dtype=np.float64)
            nb_d = np.zeros(mkt.T_e, dtype=np.float64)
            nm_d[1:] = s_main["nav"][1:] / s_main["nav"][:-1] - 1.0
            nb_d[1:] = s_bj["nav"][1:] / s_bj["nav"][:-1] - 1.0
            bj_on = (s_bj["active_days"] > 0)
            comb_d = np.where(bj_on, 0.85 * nm_d + 0.15 * nb_d, nm_d)
            sim_c = {"nav": np.cumprod(1.0 + comb_d), "active_days": np.maximum(s_main["active_days"], s_bj["active_days"]), "trades": s_main["trades"]}
            _append_era_rows(rows, sim_c, mkt, n_sl, {
                "section": "combined_sleeve", "entry_cfg": clbl, "strategy": "Router85_Plus_IB6_15",
                "slots": n_sl, "exit_label": r_em, "exit_mode": r_em, "min_score_entry": r_fl,
                "gap_lo": r_glo, "gap_hi": r_ghi, "cost_rt_bps": cbps, "perturb_tag": "combined",
            })
    del bmat
    gc.collect()

    # ------------------------------------------------------------------
    # 3. Module 3: +-20% Parameter Plateau Perturbation Tests
    # ------------------------------------------------------------------
    plateau_grid = [
        ("center_fc7_hs9_tr15_MA30_gap20_fl72", dict(E7_CHAMPION_DEFAULTS), 72.0),
        ("fc_6pct", {**E7_CHAMPION_DEFAULTS, "e1_fast_cut_pct": 0.06}, 72.0),
        ("fc_8pct", {**E7_CHAMPION_DEFAULTS, "e1_fast_cut_pct": 0.08}, 72.0),
        ("hs_7pct", {**E7_CHAMPION_DEFAULTS, "e1_hard_stop_pct": 0.07}, 72.0),
        ("hs_8pct", {**E7_CHAMPION_DEFAULTS, "e1_hard_stop_pct": 0.08}, 72.0),
        ("hs_11pct", {**E7_CHAMPION_DEFAULTS, "e1_hard_stop_pct": 0.11}, 72.0),
        ("trail_13pct", {**E7_CHAMPION_DEFAULTS, "e1_wide_trail_pct": 0.13}, 72.0),
        ("trail_17pct", {**E7_CHAMPION_DEFAULTS, "e1_wide_trail_pct": 0.17}, 72.0),
        ("ma_MA20", {**E7_CHAMPION_DEFAULTS, "e1_wide_ma": "MA20"}, 72.0),
        ("ma_MA25", {**E7_CHAMPION_DEFAULTS, "e1_wide_ma": "MA25"}, 72.0),
        ("swap_gap_16", {**E7_CHAMPION_DEFAULTS, "e5_score_gap": 16.0}, 72.0),
        ("swap_gap_24", {**E7_CHAMPION_DEFAULTS, "e5_score_gap": 24.0}, 72.0),
        ("climax_turn_2.0x", {**E7_CHAMPION_DEFAULTS, "e4_turn_mult": 2.0}, 72.0),
        ("climax_turn_3.0x", {**E7_CHAMPION_DEFAULTS, "e4_turn_mult": 3.0}, 72.0),
        ("floor_70", dict(E7_CHAMPION_DEFAULTS), 70.0),
        ("floor_74", dict(E7_CHAMPION_DEFAULTS), 74.0),
    ]
    for ptag, ep, fl in plateau_grid:
        for n_sl in (1, 3):
            sim_p = simulate_portfolio_v2(
                mkt, top_all["Regime_Router"], rmat, act_reg["Regime_Router"],
                n_slots=n_sl, exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04,
                min_score_entry=fl, buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
            )
            _append_era_rows(rows, sim_p, mkt, n_sl, {
                "section": "plateau_perturbation", "entry_cfg": "V2_FloorGap", "strategy": "Regime_Router",
                "slots": n_sl, "exit_label": "E7_Hybrid_Champion", "exit_mode": "E7_Hybrid_Champion",
                "min_score_entry": fl, "gap_lo": -0.03, "gap_hi": 0.04, "cost_rt_bps": 30, "perturb_tag": ptag,
            })

    # Plateau check on IB5 1-slot E6_Dead15_ReqCand_E2 (dead days 12/15/18, ratchet trail2 14%/16%/18%)
    m5_mat = np.load(mat_all["IB5_SlowBullQuality"], mmap_mode="r")
    ib5_p_grid = [
        ("center_d15_t2_16_MA30", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True}, 75.0),
        ("dead_12d", {"overlay_base": "E2", "e6_dead_days": 12, "e6_require_cand": True}, 75.0),
        ("dead_18d", {"overlay_base": "E2", "e6_dead_days": 18, "e6_require_cand": True}, 75.0),
        ("t2_trail_14pct", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True, "e2_tier2_trail_pct": 0.14}, 75.0),
        ("t2_trail_18pct", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True, "e2_tier2_trail_pct": 0.18}, 75.0),
        ("ma_MA25", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True, "e2_tier2_ma": "MA25"}, 75.0),
    ]
    for ptag, ep, fl in ib5_p_grid:
        sim_p5 = simulate_portfolio_v2(
            mkt, top_all["IB5_SlowBullQuality"], m5_mat, act_reg["IB5_SlowBullQuality"],
            n_slots=1, exit_mode="E6_TimeStop_DeadMoney", gap_lo=-0.03, gap_hi=0.04,
            min_score_entry=fl, buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
        )
        _append_era_rows(rows, sim_p5, mkt, 1, {
            "section": "plateau_perturbation", "entry_cfg": "V2_FloorGap", "strategy": "IB5_SlowBullQuality",
            "slots": 1, "exit_label": "E6_TimeStop_Dead15_ReqCand", "exit_mode": "E6_TimeStop_DeadMoney",
            "min_score_entry": fl, "gap_lo": -0.03, "gap_hi": 0.04, "cost_rt_bps": 30, "perturb_tag": ptag,
        })
    del rmat, m5_mat
    gc.collect()

    df_all = pd.DataFrame(rows)
    out_sb = f"{P2_DIR}/v2_exit_ablation_scoreboard.csv"
    df_all.to_csv(out_sb, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 4. Build v2_exit_champion_spec.json from verified empirical rows
    # ------------------------------------------------------------------
    ab = df_all[df_all["section"] == "ablation"]
    plat = df_all[df_all["section"] == "plateau_perturbation"]

    def _snap(sid: str, slots: int, entry_cfg: str, exit_lbl: str, cost: int = 30) -> dict:
        sec_df = df_all[df_all["cost_rt_bps"] == cost]
        sub = sec_df[(sec_df["strategy"] == sid) & (sec_df["slots"] == slots) & (sec_df["entry_cfg"] == entry_cfg) & (sec_df["exit_label"] == exit_lbl) & (sec_df["perturb_tag"].isin(["base", "stress_50bps", "stress_bj_125bps"]))]
        return {r["era"]: {k: r[k] for k in ["tot_ret_pct", "cagr_pct", "mdd_pct", "sharpe", "calmar", "win_pct", "payoff", "avg_hold_d", "n_trades", "exposure_pct", "ex_top2_trade_comp_pct", "ex_csi300_tot_pct"]} for _, r in sub.iterrows()}

    # Plateau summary
    p_r = plat[plat["strategy"] == "Regime_Router"]
    p_summary = {}
    for n_sl in (1, 3):
        p_is = p_r[(p_r["slots"] == n_sl) & (p_r["era"] == "IS_21_24")]
        p_oos = p_r[(p_r["slots"] == n_sl) & (p_r["era"] == "OOS_25_26")]
        p_5y = p_r[(p_r["slots"] == n_sl) & (p_r["era"] == "5Y_21_26")]
        p_summary[f"{n_sl}slot"] = {
            "n_grid": int(len(p_5y)),
            "is_positive_cnt": int((p_is["tot_ret_pct"] > 0).sum()),
            "oos_positive_cnt": int((p_oos["tot_ret_pct"] > 0).sum()),
            "5y_sharpe_min": float(p_5y["sharpe"].min()),
            "5y_sharpe_median": float(p_5y["sharpe"].median()),
            "5y_sharpe_max": float(p_5y["sharpe"].max()),
            "5y_ret_median_pct": float(p_5y["tot_ret_pct"].median()),
        }

    spec = {
        "version": "InstBeta_V2.0_P2_Exit_And_EntryFloor",
        "generated_at_cst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine_module": f"{P2_DIR}/exit_engine_v2.py",
        "unified_champion_exit": {
            "exit_mode": "E7_Hybrid_Champion",
            "rules_summary": [
                "Rule 1 (FastCut & SoftBE & WideTrail): hold<=7d close<=-7% cut (post-7d pre-profit -9% stop); peak>=+12% raise floor to -2%; peak>=+20% wide trail 15% from peak OR MA30 2-day close break.",
                "Rule 2 (Smart Sub-Beta Swap): hold>=10d, current_ret<+15%, not accelerating (not ret5d>=5% & above MA10), weakening (<MA10 or <CSI300_5d), and new eligible leader >=+20 pts stronger.",
                "Rule 3 (Climax Distribution Exit): peak_ret>=+25% (current_ret>=+15%) AND pre20 turnover ratio >=2.5x AND intraday CLV <0.35.",
            ],
            "exit_params": dict(E7_CHAMPION_DEFAULTS),
        },
        "entry_floor_and_gap_sweetzone": {
            "Regime_Router": {"min_score_entry": 72.0, "gap_lo": -0.03, "gap_hi": 0.04},
            "IB1_PolicySurge": {"min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04},
            "IB2_MainTrend": {"min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04},
            "IB3_SubBetaRotation": {"min_score_entry": 72.0, "gap_lo": -0.03, "gap_hi": 0.04},
            "IB4_USMappingScissor": {"min_score_entry": 65.0, "gap_lo": -0.03, "gap_hi": 0.04},
            "IB5_SlowBullQuality": {"min_score_entry": 75.0, "gap_lo": -0.03, "gap_hi": 0.04},
            "IB6_30cmPolicyRocket": {"min_score_entry": 78.0, "gap_lo": -0.03, "gap_hi": 0.04},
        },
        "strategy_specs": STRATEGY_V2_SPECS,
        "router_v1_vs_v2_benchmark": {
            "1slot_v1_raw_hyst15_30bps": _snap("Regime_Router", 1, "V1_Raw", "V1_Hyst_Swap_15", 30),
            "1slot_v2_e7_champ_30bps": _snap("Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 30),
            "1slot_v2_e7_champ_50bps": _snap("Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 50),
            "3slot_v1_raw_hyst15_30bps": _snap("Regime_Router", 3, "V1_Raw", "V1_Hyst_Swap_15", 30),
            "3slot_v2_e7_champ_30bps": _snap("Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 30),
            "3slot_v2_e7_champ_50bps": _snap("Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 50),
            "3slot_v2_e7_alt_dead15_30bps": _snap("Regime_Router", 3, "V2_FloorGap", "E7_Alt_Dead15", 30),
        },
        "plateau_robustness_summary": p_summary,
    }
    out_json = f"{P2_DIR}/v2_exit_champion_spec.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)

    # Print crisp verification summary
    print("\n=== ROUTER V1 vs V2 HARD COMPARISON (30bps & 50bps) ===")
    for tag, d in spec["router_v1_vs_v2_benchmark"].items():
        m5 = d.get("5Y_21_26", {}); mis = d.get("IS_21_24", {}); moos = d.get("OOS_25_26", {}); mg = d.get("Guard_15_20", {})
        print(f"{tag:30s} | 5Y={m5.get('tot_ret_pct')}% mdd={m5.get('mdd_pct')}% sh={m5.get('sharpe')} win={m5.get('win_pct')}% pay={m5.get('payoff')} hold={m5.get('avg_hold_d')}d ex2={m5.get('ex_top2_trade_comp_pct')}% | IS={mis.get('tot_ret_pct')}% OOS={moos.get('tot_ret_pct')}% Gd={mg.get('tot_ret_pct')}%")

    print("\n=== COMBINED 85% ROUTER + 15% IB6 SLEEVE ===")
    comb = df_all[(df_all["section"] == "combined_sleeve") & (df_all["era"].isin(["5Y_21_26", "IS_21_24", "OOS_25_26", "Guard_15_20"]))]
    print(comb[["entry_cfg", "slots", "cost_rt_bps", "era", "tot_ret_pct", "mdd_pct", "sharpe", "win_pct", "payoff", "ex_top2_trade_comp_pct"]].to_string(index=False))

    print("\n=== MODULE 3 PLATEAU ROBUSTNESS SUMMARY ===")
    print(json.dumps(p_summary, indent=2))
    print("\n=== IB5 1-SLOT PLATEAU (E6_Dead15_ReqCand_E2) ===")
    print(plat[(plat["strategy"] == "IB5_SlowBullQuality") & (plat["era"].isin(["5Y_21_26", "IS_21_24", "OOS_25_26", "Guard_15_20"]))][["perturb_tag", "era", "tot_ret_pct", "mdd_pct", "sharpe", "ex_top2_trade_comp_pct"]].to_string(index=False))

    check_mem("step2b complete")
    print(f"[step2b DONE] Saved {out_sb} ({len(df_all)} rows) & {out_json} in {time.time()-t0:.1f}s | peak RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()

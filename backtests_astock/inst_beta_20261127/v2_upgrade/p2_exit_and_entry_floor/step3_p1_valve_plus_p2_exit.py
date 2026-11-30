#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_p1_valve_plus_p2_exit.py
Full empirical integration of V2-P1 (V2_Valve_E & V2_Valve_H with board gates + cash exit + DynTier)
and V2-P2 (Absolute Score Floor + [-3%, +4%] Gap Sweet-Zone + 7 Exit Families E1..E7).
Outputs / updates:
1) v2_entry_score_floor_audit.csv (appends P1 valve floor & gap sweeps cleanly with valve_mode column)
2) v2_exit_ablation_scoreboard.csv (appends full P1+P2 ablation, 50bps/125bps stress, combined sleeve, & +-20% plateau)
3) v2_exit_champion_spec.json (updates with unified P1_Valve + P2_Exit specs & comparisons)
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
    MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras, load_p1_valves,
    E7_CHAMPION_DEFAULTS, STRATEGY_V2_WITH_P1_VALVE_SPECS, get_strategy_champion_cfg, ERAS_STD,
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

V1_GAP = {
    "IB1_PolicySurge": (-0.03, 0.05),
    "IB2_MainTrend": (-0.03, 0.06),
    "IB3_SubBetaRotation": (-0.03, 0.06),
    "IB4_USMappingScissor": (-0.03, 0.06),
    "IB5_SlowBullQuality": (-0.03, 0.05),
    "IB6_30cmPolicyRocket": (-0.03, 0.08),
    "Regime_Router": (-0.03, 0.06),
}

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
    act_v1 = build_regimes(meta)
    mkt = MarketArraysV2(meta)
    p1 = load_p1_valves(meta, act_v1)

    ib5_cands = top_all["IB5_SlowBullQuality"]
    ib5_smat = np.load(mat_all["IB5_SlowBullQuality"], mmap_mode="r")

    valve_configs = [
        ("V2_Valve_E_Cash1d", p1["gates_e"], None, None, None, True, 1),
        ("V2_Valve_H_Cash1d", p1["gates_h"], None, None, None, True, 1),
        ("V2_Valve_H_DynTier", p1["gates_h"], p1["valve_h_tier"], ib5_cands, ib5_smat, True, 1),
    ]

    # ------------------------------------------------------------------
    # 1. P1 Valve Entry Score Floor & Gap Audit (Router & Key Sub-Strats)
    # ------------------------------------------------------------------
    fl_rows = []
    rmat = np.load(mat_all["Regime_Router"], mmap_mode="r")
    for vtag, vgates, tier_arg, t1c, t1s, vcash, vconf in valve_configs:
        for sid in STRAT_LIST:
            if vtag == "V2_Valve_H_DynTier" and sid != "Regime_Router":
                continue
            smat = rmat if sid == "Regime_Router" else np.load(mat_all[sid], mmap_mode="r")
            gate = vgates[sid]
            use_cash = vcash if sid != "IB5_SlowBullQuality" else False
            for n_sl in (1, 3):
                for fl in [10.0, 60.0, 62.0, 64.0, 65.0, 66.0, 68.0, 70.0, 72.0, 75.0, 78.0]:
                    if sid != "Regime_Router" and fl in (62.0, 64.0, 66.0):
                        continue
                    for em in ["Hyst_Swap_15", "E7_Hybrid_Champion"]:
                        if sid != "Regime_Router" and em == "Hyst_Swap_15" and fl not in (10.0, 65.0, 70.0, 75.0):
                            continue
                        sim = simulate_portfolio_v2(
                            mkt, top_all[sid], smat, gate, n_slots=n_sl, exit_mode=em,
                            gap_lo=-0.03, gap_hi=0.04 if fl > 10 else V1_GAP[sid][1], min_score_entry=fl,
                            buy_cost=0.00125, sell_cost=0.00175,
                            valve_cash_exit=use_cash, valve_off_confirm_days=vconf,
                            tier_t=tier_arg, tier1_cands=t1c, tier1_smat=t1s,
                            board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                        )
                        _append_era_rows(fl_rows, sim, mkt, n_sl, {
                            "audit_type": "p1_valve_score_floor_sweep",
                            "valve_mode": vtag, "strategy": sid, "slots": n_sl, "exit_mode": em,
                            "min_score_entry": fl, "gap_lo": -0.03, "gap_hi": 0.04 if fl > 10 else V1_GAP[sid][1],
                        })
            if sid != "Regime_Router":
                del smat
    del rmat
    gc.collect()

    # Merge cleanly with V1_Orig_Valve floor audit
    df_fl_old = pd.read_csv(f"{P2_DIR}/v2_entry_score_floor_audit.csv")
    if "valve_mode" not in df_fl_old.columns:
        df_fl_old.insert(1, "valve_mode", "V1_Orig_Valve")
    else:
        df_fl_old = df_fl_old[df_fl_old["valve_mode"] == "V1_Orig_Valve"]
    df_fl_merged = pd.concat([df_fl_old, pd.DataFrame(fl_rows)], ignore_index=True, sort=False)
    df_fl_merged.to_csv(f"{P2_DIR}/v2_entry_score_floor_audit.csv", index=False, encoding="utf-8-sig")
    print(f"[step3] Updated v2_entry_score_floor_audit.csv ({len(df_fl_merged)} rows) | RSS={rss_mb():.1f} MB", flush=True)

    # ------------------------------------------------------------------
    # 2. P1 Valve + P2 Exit Ablation + 50bps/125bps Stress + Combined Sleeve + Plateau
    # ------------------------------------------------------------------
    sb_rows = []
    for vtag, vgates, tier_arg, t1c, t1s, vcash, vconf in valve_configs:
        for sid in STRAT_LIST:
            if vtag == "V2_Valve_H_DynTier" and sid != "Regime_Router":
                continue
            smat = np.load(mat_all[sid], mmap_mode="r")
            gate = vgates[sid]
            use_cash = vcash if sid != "IB5_SlowBullQuality" else False
            v2_spec = STRATEGY_V2_WITH_P1_VALVE_SPECS[sid]
            v2_fl, v2_glo, v2_ghi = v2_spec["min_score_entry"], v2_spec["gap_lo"], v2_spec["gap_hi"]
            v1_glo, v1_ghi = V1_GAP[sid]

            for n_sl in (1, 3):
                # Control: P1 Valve + V1_Raw (floor=10, V1_gap, Hyst_Swap_15 / Regime_Defense / Fixed_20d)
                for label, em, ep in EXIT_GRID[:6]:
                    sim_raw = simulate_portfolio_v2(
                        mkt, top_all[sid], smat, gate, n_slots=n_sl, exit_mode=em,
                        gap_lo=v1_glo, gap_hi=v1_ghi, min_score_entry=10.0,
                        buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                        valve_cash_exit=use_cash, valve_off_confirm_days=vconf,
                        tier_t=tier_arg, tier1_cands=t1c, tier1_smat=t1s,
                        board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                    )
                    _append_era_rows(sb_rows, sim_raw, mkt, n_sl, {
                        "section": "ablation", "valve_mode": vtag, "entry_cfg": "V1_Raw",
                        "strategy": sid, "slots": n_sl, "exit_label": label, "exit_mode": em,
                        "min_score_entry": 10.0, "gap_lo": v1_glo, "gap_hi": v1_ghi,
                        "cost_rt_bps": 30, "perturb_tag": "base",
                    })

                # Full 17-exit grid at P2 V2_FloorGap on top of P1 Valve
                for label, em, ep in EXIT_GRID:
                    sim_v2 = simulate_portfolio_v2(
                        mkt, top_all[sid], smat, gate, n_slots=n_sl, exit_mode=em,
                        gap_lo=v2_glo, gap_hi=v2_ghi, min_score_entry=v2_fl,
                        buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                        valve_cash_exit=use_cash, valve_off_confirm_days=vconf,
                        tier_t=tier_arg, tier1_cands=t1c, tier1_smat=t1s,
                        board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                    )
                    _append_era_rows(sb_rows, sim_v2, mkt, n_sl, {
                        "section": "ablation", "valve_mode": vtag, "entry_cfg": "V2_FloorGap",
                        "strategy": sid, "slots": n_sl, "exit_label": label, "exit_mode": em,
                        "min_score_entry": v2_fl, "gap_lo": v2_glo, "gap_hi": v2_ghi,
                        "cost_rt_bps": 30, "perturb_tag": "base",
                    })

                # 50bps RT stress & BJ 125bps stress
                for lbl, ecfg, em, ep, fl_u, glo_u, ghi_u in [
                    ("V1_Raw_Hyst15", "V1_Raw", "Hyst_Swap_15", {}, 10.0, v1_glo, v1_ghi),
                    ("E7_Hybrid_Champion", "V2_FloorGap", "E7_Hybrid_Champion", dict(E7_CHAMPION_DEFAULTS), v2_fl, v2_glo, v2_ghi),
                ]:
                    sim50 = simulate_portfolio_v2(
                        mkt, top_all[sid], smat, gate, n_slots=n_sl, exit_mode=em,
                        gap_lo=glo_u, gap_hi=ghi_u, min_score_entry=fl_u,
                        buy_cost=0.00225, sell_cost=0.00275, exit_params=ep,
                        valve_cash_exit=use_cash, valve_off_confirm_days=vconf,
                        tier_t=tier_arg, tier1_cands=t1c, tier1_smat=t1s,
                        board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                    )
                    _append_era_rows(sb_rows, sim50, mkt, n_sl, {
                        "section": "cost_stress_50bps", "valve_mode": vtag, "entry_cfg": ecfg,
                        "strategy": sid, "slots": n_sl, "exit_label": lbl, "exit_mode": em,
                        "min_score_entry": fl_u, "gap_lo": glo_u, "gap_hi": ghi_u,
                        "cost_rt_bps": 50, "perturb_tag": "stress_50bps",
                    })
                    if sid == "IB6_30cmPolicyRocket":
                        sim_bj = simulate_portfolio_v2(
                            mkt, top_all[sid], smat, gate, n_slots=n_sl, exit_mode=em,
                            gap_lo=glo_u, gap_hi=ghi_u, min_score_entry=fl_u,
                            buy_cost=0.0060, sell_cost=0.0065, exit_params=ep,
                            valve_cash_exit=use_cash, valve_off_confirm_days=vconf,
                            board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                        )
                        _append_era_rows(sb_rows, sim_bj, mkt, n_sl, {
                            "section": "cost_stress_125bps_bj", "valve_mode": vtag, "entry_cfg": ecfg,
                            "strategy": sid, "slots": n_sl, "exit_label": lbl, "exit_mode": em,
                            "min_score_entry": fl_u, "gap_lo": glo_u, "gap_hi": ghi_u,
                            "cost_rt_bps": 125, "perturb_tag": "stress_bj_125bps",
                        })

            del smat
            gc.collect()
        print(f"[step3] Finished {vtag} | RSS={rss_mb():.1f} MB", flush=True)

    # Combined 85% Router + 15% IB6 Sleeve under Valve_E & Valve_H
    rmat = np.load(mat_all["Regime_Router"], mmap_mode="r")
    bmat = np.load(mat_all["IB6_30cmPolicyRocket"], mmap_mode="r")
    for vtag, vgates, tier_arg, t1c, t1s, vcash, vconf in valve_configs:
        s_bj = simulate_portfolio_v2(
            mkt, top_all["IB6_30cmPolicyRocket"], bmat, p1["gates_h"]["IB6_30cmPolicyRocket"],
            n_slots=1, exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=78.0,
            buy_cost=0.0060, sell_cost=0.0065, exit_params=dict(E7_CHAMPION_DEFAULTS),
            valve_cash_exit=True, valve_off_confirm_days=1,
            board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
        )
        for lbl, em, fl, glo, ghi, bc, sc, cbps in [
            ("P1_V1Exit_30_125", "Hyst_Swap_15", 10.0, -0.03, 0.06, 0.00125, 0.00175, 30),
            ("P1_P2_E7_30_125", "E7_Hybrid_Champion", 65.0, -0.03, 0.04, 0.00125, 0.00175, 30),
            ("P1_P2_E7_50_125", "E7_Hybrid_Champion", 65.0, -0.03, 0.04, 0.00225, 0.00275, 50),
        ]:
            for n_sl in (1, 3):
                s_main = simulate_portfolio_v2(
                    mkt, top_all["Regime_Router"], rmat, vgates["Regime_Router"],
                    n_slots=n_sl, exit_mode=em, gap_lo=glo, gap_hi=ghi, min_score_entry=fl,
                    buy_cost=bc, sell_cost=sc, exit_params=dict(E7_CHAMPION_DEFAULTS) if em == "E7_Hybrid_Champion" else {},
                    valve_cash_exit=vcash, valve_off_confirm_days=vconf,
                    tier_t=tier_arg, tier1_cands=t1c, tier1_smat=t1s,
                    board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                )
                nm_d = np.zeros(mkt.T_e, dtype=np.float64)
                nb_d = np.zeros(mkt.T_e, dtype=np.float64)
                nm_d[1:] = s_main["nav"][1:] / s_main["nav"][:-1] - 1.0
                nb_d[1:] = s_bj["nav"][1:] / s_bj["nav"][:-1] - 1.0
                bj_on = (s_bj["active_days"] > 0)
                comb_d = np.where(bj_on, 0.85 * nm_d + 0.15 * nb_d, nm_d)
                sim_c = {"nav": np.cumprod(1.0 + comb_d), "active_days": np.maximum(s_main["active_days"], s_bj["active_days"]), "trades": s_main["trades"]}
                _append_era_rows(sb_rows, sim_c, mkt, n_sl, {
                    "section": "combined_sleeve", "valve_mode": vtag, "entry_cfg": lbl,
                    "strategy": "Router85_Plus_IB6_15", "slots": n_sl, "exit_label": em, "exit_mode": em,
                    "min_score_entry": fl, "gap_lo": glo, "gap_hi": ghi, "cost_rt_bps": cbps, "perturb_tag": "combined",
                })
    del bmat

    # ------------------------------------------------------------------
    # 3. Module 3: +-20% Parameter Plateau on ValveH_Cash1d, ValveH_DynTier, ValveE_Cash1d
    # ------------------------------------------------------------------
    plateau_grid = [
        ("center_fc7_hs9_tr15_MA30_gap20_fl65", dict(E7_CHAMPION_DEFAULTS), 65.0),
        ("fc_6pct", {**E7_CHAMPION_DEFAULTS, "e1_fast_cut_pct": 0.06}, 65.0),
        ("fc_8pct", {**E7_CHAMPION_DEFAULTS, "e1_fast_cut_pct": 0.08}, 65.0),
        ("hs_7pct", {**E7_CHAMPION_DEFAULTS, "e1_hard_stop_pct": 0.07}, 65.0),
        ("hs_8pct", {**E7_CHAMPION_DEFAULTS, "e1_hard_stop_pct": 0.08}, 65.0),
        ("hs_11pct", {**E7_CHAMPION_DEFAULTS, "e1_hard_stop_pct": 0.11}, 65.0),
        ("trail_13pct", {**E7_CHAMPION_DEFAULTS, "e1_wide_trail_pct": 0.13}, 65.0),
        ("trail_17pct", {**E7_CHAMPION_DEFAULTS, "e1_wide_trail_pct": 0.17}, 65.0),
        ("ma_MA20", {**E7_CHAMPION_DEFAULTS, "e1_wide_ma": "MA20"}, 65.0),
        ("ma_MA25", {**E7_CHAMPION_DEFAULTS, "e1_wide_ma": "MA25"}, 65.0),
        ("swap_gap_16", {**E7_CHAMPION_DEFAULTS, "e5_score_gap": 16.0}, 65.0),
        ("swap_gap_24", {**E7_CHAMPION_DEFAULTS, "e5_score_gap": 24.0}, 65.0),
        ("climax_turn_2.0x", {**E7_CHAMPION_DEFAULTS, "e4_turn_mult": 2.0}, 65.0),
        ("climax_turn_3.0x", {**E7_CHAMPION_DEFAULTS, "e4_turn_mult": 3.0}, 65.0),
        ("floor_62", dict(E7_CHAMPION_DEFAULTS), 62.0),
        ("floor_64", dict(E7_CHAMPION_DEFAULTS), 64.0),
        ("floor_68", dict(E7_CHAMPION_DEFAULTS), 68.0),
        ("floor_70", dict(E7_CHAMPION_DEFAULTS), 70.0),
    ]
    for vtag, vgates, tier_arg, t1c, t1s, vcash, vconf in valve_configs:
        for ptag, ep, fl in plateau_grid:
            for n_sl in (1, 3):
                sim_p = simulate_portfolio_v2(
                    mkt, top_all["Regime_Router"], rmat, vgates["Regime_Router"],
                    n_slots=n_sl, exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04,
                    min_score_entry=fl, buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                    valve_cash_exit=vcash, valve_off_confirm_days=vconf,
                    tier_t=tier_arg, tier1_cands=t1c, tier1_smat=t1s,
                    board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                )
                _append_era_rows(sb_rows, sim_p, mkt, n_sl, {
                    "section": "plateau_perturbation", "valve_mode": vtag, "entry_cfg": "V2_FloorGap",
                    "strategy": "Regime_Router", "slots": n_sl, "exit_label": "E7_Hybrid_Champion",
                    "exit_mode": "E7_Hybrid_Champion", "min_score_entry": fl, "gap_lo": -0.03,
                    "gap_hi": 0.04, "cost_rt_bps": 30, "perturb_tag": ptag,
                })
    del rmat, ib5_smat
    gc.collect()

    # Merge cleanly with V1_Orig_Valve rows in v2_exit_ablation_scoreboard.csv
    df_sb_old = pd.read_csv(f"{P2_DIR}/v2_exit_ablation_scoreboard.csv")
    if "valve_mode" not in df_sb_old.columns:
        df_sb_old.insert(1, "valve_mode", "V1_Orig_Valve")
    else:
        df_sb_old = df_sb_old[df_sb_old["valve_mode"] == "V1_Orig_Valve"]
    df_sb_merged = pd.concat([df_sb_old, pd.DataFrame(sb_rows)], ignore_index=True, sort=False)
    out_sb = f"{P2_DIR}/v2_exit_ablation_scoreboard.csv"
    df_sb_merged.to_csv(out_sb, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 4. Update v2_exit_champion_spec.json with full P1 + P2 Benchmarks & Plateaus
    # ------------------------------------------------------------------
    def _snap(vmode: str, sid: str, slots: int, entry_cfg: str, exit_lbl: str, cost: int = 30) -> dict:
        sub = df_sb_merged[
            (df_sb_merged["valve_mode"] == vmode)
            & (df_sb_merged["strategy"] == sid)
            & (df_sb_merged["slots"] == slots)
            & (df_sb_merged["entry_cfg"] == entry_cfg)
            & (df_sb_merged["exit_label"] == exit_lbl)
            & (df_sb_merged["cost_rt_bps"] == cost)
            & (df_sb_merged["perturb_tag"].isin(["base", "stress_50bps", "stress_bj_125bps", "combined"]))
        ]
        return {r["era"]: {k: r[k] for k in ["tot_ret_pct", "cagr_pct", "mdd_pct", "sharpe", "calmar", "win_pct", "payoff", "avg_hold_d", "n_trades", "exposure_pct", "ex_top2_trade_comp_pct", "ex_csi300_tot_pct"]} for _, r in sub.iterrows()}

    plat_all = df_sb_merged[df_sb_merged["section"] == "plateau_perturbation"]
    p_summary = {}
    for vmode in ["V1_Orig_Valve", "V2_Valve_E_Cash1d", "V2_Valve_H_Cash1d", "V2_Valve_H_DynTier"]:
        pr = plat_all[(plat_all["valve_mode"] == vmode) & (plat_all["strategy"] == "Regime_Router")]
        p_summary[vmode] = {}
        for n_sl in (1, 3):
            p_is = pr[(pr["slots"] == n_sl) & (pr["era"] == "IS_21_24")]
            p_oos = pr[(pr["slots"] == n_sl) & (pr["era"] == "OOS_25_26")]
            p_5y = pr[(pr["slots"] == n_sl) & (pr["era"] == "5Y_21_26")]
            p_summary[vmode][f"{n_sl}slot"] = {
                "n_grid": int(len(p_5y)),
                "is_positive_cnt": int((p_is["tot_ret_pct"] > 0).sum()),
                "oos_positive_cnt": int((p_oos["tot_ret_pct"] > 0).sum()),
                "5y_sharpe_min": float(p_5y["sharpe"].min()),
                "5y_sharpe_median": float(p_5y["sharpe"].median()),
                "5y_sharpe_max": float(p_5y["sharpe"].max()),
                "5y_ret_median_pct": float(p_5y["tot_ret_pct"].median()),
                "5y_mdd_median_pct": float(p_5y["mdd_pct"].median()),
            }

    with open(f"{P2_DIR}/v2_exit_champion_spec.json", encoding="utf-8") as f:
        spec = json.load(f)

    spec["generated_at_cst"] = time.strftime("%Y-%m-%d %H:%M:%S")
    spec["p1_valve_parquet"] = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet"
    spec["strategy_specs_with_p1_valve"] = STRATEGY_V2_WITH_P1_VALVE_SPECS
    spec["p1_plus_p2_router_benchmark"] = {
        "1slot_V1Valve_V1Exit_30bps": _snap("V1_Orig_Valve", "Regime_Router", 1, "V1_Raw", "V1_Hyst_Swap_15", 30),
        "1slot_V1Valve_V2E7_30bps": _snap("V1_Orig_Valve", "Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 30),
        "1slot_ValveH_Cash1d_V1Exit_30bps": _snap("V2_Valve_H_Cash1d", "Regime_Router", 1, "V1_Raw", "V1_Hyst_Swap_15", 30),
        "1slot_ValveH_Cash1d_V2E7_30bps": _snap("V2_Valve_H_Cash1d", "Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 30),
        "1slot_ValveH_Cash1d_V2E7_50bps": _snap("V2_Valve_H_Cash1d", "Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 50),
        "1slot_ValveE_Cash1d_V2E7_30bps": _snap("V2_Valve_E_Cash1d", "Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 30),
        "1slot_ValveE_Cash1d_V2E7_50bps": _snap("V2_Valve_E_Cash1d", "Regime_Router", 1, "V2_FloorGap", "E7_Hybrid_Champion", 50),
        "3slot_V1Valve_V1Exit_30bps": _snap("V1_Orig_Valve", "Regime_Router", 3, "V1_Raw", "V1_Hyst_Swap_15", 30),
        "3slot_ValveE_Cash1d_V1Exit_30bps": _snap("V2_Valve_E_Cash1d", "Regime_Router", 3, "V1_Raw", "V1_Hyst_Swap_15", 30),
        "3slot_ValveE_Cash1d_V2E7_30bps": _snap("V2_Valve_E_Cash1d", "Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 30),
        "3slot_ValveE_Cash1d_V2E7_50bps": _snap("V2_Valve_E_Cash1d", "Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 50),
        "3slot_ValveH_Cash1d_V2E7_30bps": _snap("V2_Valve_H_Cash1d", "Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 30),
        "3slot_ValveH_Cash1d_V2E7_SW3_30bps": _snap("V2_Valve_H_Cash1d", "Regime_Router", 3, "V2_FloorGap", "E7_Alt_SW3_E2", 30),
        "3slot_ValveH_DynTier_V1Exit_30bps": _snap("V2_Valve_H_DynTier", "Regime_Router", 3, "V1_Raw", "V1_Hyst_Swap_15", 30),
        "3slot_ValveH_DynTier_V2E7_30bps": _snap("V2_Valve_H_DynTier", "Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 30),
        "3slot_ValveH_DynTier_V2E7_50bps": _snap("V2_Valve_H_DynTier", "Regime_Router", 3, "V2_FloorGap", "E7_Hybrid_Champion", 50),
    }
    spec["plateau_robustness_by_valve"] = p_summary
    with open(f"{P2_DIR}/v2_exit_champion_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)

    print("\n=== FULL P1+P2 ROUTER HARD COMPARISON ===")
    for k, d in spec["p1_plus_p2_router_benchmark"].items():
        m5 = d.get("5Y_21_26", {}); mis = d.get("IS_21_24", {}); moos = d.get("OOS_25_26", {}); mg = d.get("Guard_15_20", {})
        print(f"{k:36s} | 5Y={m5.get('tot_ret_pct')}% mdd={m5.get('mdd_pct')}% sh={m5.get('sharpe')} cal={m5.get('calmar')} win={m5.get('win_pct')}% pay={m5.get('payoff')} h={m5.get('avg_hold_d')}d ex2={m5.get('ex_top2_trade_comp_pct')}% | IS={mis.get('tot_ret_pct')}% OOS={moos.get('tot_ret_pct')}% Gd={mg.get('tot_ret_pct')}%")

    print("\n=== COMBINED 85% ROUTER + 15% IB6 (P1 VALVE + P2 E7) ===")
    comb = df_sb_merged[(df_sb_merged["section"] == "combined_sleeve") & (df_sb_merged["valve_mode"] != "V1_Orig_Valve") & (df_sb_merged["era"].isin(["5Y_21_26", "IS_21_24", "OOS_25_26", "Guard_15_20"]))]
    print(comb[["valve_mode", "entry_cfg", "slots", "cost_rt_bps", "era", "tot_ret_pct", "mdd_pct", "sharpe", "win_pct", "ex_top2_trade_comp_pct"]].to_string(index=False))

    print("\n=== PLATEAU ROBUSTNESS ACROSS ALL VALVES ===")
    print(json.dumps(p_summary, indent=2))

    check_mem("step3 complete")
    print(f"[step3 DONE] Total rows={len(df_sb_merged)} in {time.time()-t0:.1f}s | peak RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()

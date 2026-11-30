#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2a_exit_tournament.py
Comprehensive Module 2 tournament across all 7 strategies (IB1..IB6 + Regime_Router),
1-slot & 3-slot, comparing V1.0 baselines vs 7 V2.0 exit families (with clean E1 vs E2 overlay ablation),
across IS (2021-2024), OOS (2025-2026), 5Y (2021-2026), YTD_2026, Guard (2015-2020), and ex_top2.
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, time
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
from exit_engine_v2 import MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras

STRAT_LIST = [
    "IB1_PolicySurge",
    "IB2_MainTrend",
    "IB3_SubBetaRotation",
    "IB4_USMappingScissor",
    "IB5_SlowBullQuality",
    "IB6_30cmPolicyRocket",
    "Regime_Router",
]

# Clean floor & sweet-zone config per strategy (from Module 1, keeping V1 raw 10.0 as explicit control!)
V2_ENTRY_CFG = {
    "IB1_PolicySurge": (75.0, -0.03, 0.04),
    "IB2_MainTrend": (75.0, -0.03, 0.04),
    "IB3_SubBetaRotation": (72.0, -0.03, 0.04),
    "IB4_USMappingScissor": (65.0, -0.03, 0.04),
    "IB5_SlowBullQuality": (75.0, -0.03, 0.04),
    "IB6_30cmPolicyRocket": (75.0, -0.03, 0.04),
    "Regime_Router": (72.0, -0.03, 0.04),
}

V1_ENTRY_CFG = {
    "IB1_PolicySurge": (10.0, -0.03, 0.05),
    "IB2_MainTrend": (10.0, -0.03, 0.06),
    "IB3_SubBetaRotation": (10.0, -0.03, 0.06),
    "IB4_USMappingScissor": (10.0, -0.03, 0.06),
    "IB5_SlowBullQuality": (10.0, -0.03, 0.05),
    "IB6_30cmPolicyRocket": (10.0, -0.03, 0.08),
    "Regime_Router": (10.0, -0.03, 0.06),
}

EXIT_SPECS = [
    # V1 Baselines
    ("V1_Fixed_20d", "Fixed_20d", {}),
    ("V1_MA20_1d", "MA20_1d", {}),
    ("V1_MA20_2d", "MA20_2d", {}),
    ("V1_Regime_Defense", "Regime_Defense", {}),
    ("V1_Hyst_Swap_15", "Hyst_Swap_15", {}),
    ("V1_Trail_15pct", "Trail_15pct", {}),
    # V2 6 Families (prior to E7 synthesis)
    ("E1_FastCut_WideTrail", "E1_FastCut_WideTrail", {"e1_fast_cut_pct": 0.08, "e1_be_floor_pct": 0.000}),
    ("E1b_FastCut7_SoftBE", "E1_FastCut_WideTrail", {"e1_fast_cut_pct": 0.07, "e1_be_floor_pct": -0.02}),
    ("E2_Ratchet_Tiered", "E2_Ratchet_Tiered", {}),
    ("E3_SW3_MA10", "E3_SW3_SectorBreak", {"e3_sec_ma": "MA10", "e3_be_trig_pct": 0.99, "e3_wide_trail_pct": 0.16}),
    ("E3_SW3_MA20", "E3_SW3_SectorBreak", {"e3_sec_ma": "MA20", "e3_be_trig_pct": 0.99, "e3_wide_trail_pct": 0.16}),
    ("E4_Climax_on_E1", "E4_Climax_Dist_Exit", {"overlay_base": "E1"}),
    ("E4_Climax_on_E2", "E4_Climax_Dist_Exit", {"overlay_base": "E2"}),
    ("E5_Swap_on_E1", "E5_Smart_SubBeta_Swap", {"overlay_base": "E1", "e5_max_ret_for_swap": 0.15}),
    ("E5_Swap_on_E2_15", "E5_Smart_SubBeta_Swap", {"overlay_base": "E2", "e5_max_ret_for_swap": 0.15}),
    ("E5_Swap_on_E2_25", "E5_Smart_SubBeta_Swap", {"overlay_base": "E2", "e5_max_ret_for_swap": 0.25}),
    ("E6_Dead10_on_E2", "E6_TimeStop_DeadMoney", {"overlay_base": "E2", "e6_dead_days": 10, "e6_require_cand": False}),
    ("E6_Dead15_on_E2", "E6_TimeStop_DeadMoney", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": False}),
    ("E6_Dead15_ReqCand_E2", "E6_TimeStop_DeadMoney", {"overlay_base": "E2", "e6_dead_days": 15, "e6_require_cand": True}),
]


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
    for sid in STRAT_LIST:
        smat = np.load(mat_all[sid], mmap_mode="r")
        act_t = act_reg[sid]
        cands = top_all[sid]

        # Test BOTH V1 raw entry (10.0) and V2 entry floor+gap on key modes, and all 19 exit specs on V2 entry!
        v1_fl, v1_glo, v1_ghi = V1_ENTRY_CFG[sid]
        v2_fl, v2_glo, v2_ghi = V2_ENTRY_CFG[sid]

        for n_sl in (1, 3):
            # V1 baselines at raw floor=10
            for label, em, ep in EXIT_SPECS[:6]:
                sim = simulate_portfolio_v2(
                    mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                    gap_lo=v1_glo, gap_hi=v1_ghi, min_score_entry=v1_fl,
                    buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                )
                for elab, me in evaluate_all_eras(sim, mkt, n_slots=n_sl).items():
                    rows.append({
                        "entry_cfg": "V1_Raw", "strategy": sid, "slots": n_sl,
                        "exit_label": label, "exit_mode": em,
                        "min_score_entry": v1_fl, "gap_lo": v1_glo, "gap_hi": v1_ghi,
                        "cost_rt_bps": 30, "era": elab, **me,
                    })

            # All 19 exit specs at V2 entry floor + gap sweet-zone
            for label, em, ep in EXIT_SPECS:
                sim = simulate_portfolio_v2(
                    mkt, cands, smat, act_t, n_slots=n_sl, exit_mode=em,
                    gap_lo=v2_glo, gap_hi=v2_ghi, min_score_entry=v2_fl,
                    buy_cost=0.00125, sell_cost=0.00175, exit_params=ep,
                )
                for elab, me in evaluate_all_eras(sim, mkt, n_slots=n_sl).items():
                    rows.append({
                        "entry_cfg": "V2_FloorGap", "strategy": sid, "slots": n_sl,
                        "exit_label": label, "exit_mode": em,
                        "min_score_entry": v2_fl, "gap_lo": v2_glo, "gap_hi": v2_ghi,
                        "cost_rt_bps": 30, "era": elab, **me,
                    })

        del smat
        gc.collect()
        print(f"[step2a] Finished {sid} | RSS={rss_mb():.1f} MB", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(f"{P2_DIR}/_cache/step2a_tournament_raw.parquet", index=False)

    # Print crisp IS / OOS / 5Y / Guard comparison for Regime_Router, IB2, IB3, IB4, IB5, IB1, IB6
    for n_sl in (1, 3):
        print(f"\n==================== TOURNAMENT SUMMARY ({n_sl}-SLOT, V2_FloorGap vs V1_Raw) ====================")
        for sid in STRAT_LIST:
            sub = df[(df["strategy"] == sid) & (df["slots"] == n_sl)]
            s5 = sub[sub["era"] == "5Y_21_26"][["entry_cfg", "exit_label", "tot_ret_pct", "mdd_pct", "sharpe", "calmar", "win_pct", "payoff", "avg_hold_d", "n_trades", "ex_top2_trade_comp_pct"]]
            sis = sub[sub["era"] == "IS_21_24"][["entry_cfg", "exit_label", "tot_ret_pct", "sharpe"]].rename(columns={"tot_ret_pct": "is_ret", "sharpe": "is_sh"})
            soos = sub[sub["era"] == "OOS_25_26"][["entry_cfg", "exit_label", "tot_ret_pct", "sharpe"]].rename(columns={"tot_ret_pct": "oos_ret", "sharpe": "oos_sh"})
            sguard = sub[sub["era"] == "Guard_15_20"][["entry_cfg", "exit_label", "tot_ret_pct"]].rename(columns={"tot_ret_pct": "guard_ret"})
            m = s5.merge(sis, on=["entry_cfg", "exit_label"]).merge(soos, on=["entry_cfg", "exit_label"]).merge(sguard, on=["entry_cfg", "exit_label"])
            m = m.sort_values("sharpe", ascending=False)
            print(f"\n--- {sid} ({n_sl}-slot) ---")
            print(m.head(14).to_string(index=False))

    check_mem("step2a complete")
    print(f"[step2a DONE] rows={len(df)}, elapsed={time.time()-t0:.1f}s | peak RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()

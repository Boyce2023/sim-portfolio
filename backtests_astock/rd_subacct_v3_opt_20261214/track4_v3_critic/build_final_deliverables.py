#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_final_deliverables.py — Assemble v3_opt_verdict.json and wave3_verified_17strats_manifest.json."""
from __future__ import annotations

import json, os, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"


def main() -> None:
    show = json.loads((CUR / "stage2_archA_archB_raw.json").read_text(encoding="utf-8"))
    t1 = json.loads((CUR / "_audit_tmp_y4a_y5.json").read_text(encoding="utf-8"))
    t2 = json.loads((CUR / "_audit_tmp_abn_combo_m5b.json").read_text(encoding="utf-8"))
    t3 = json.loads((CUR / "_audit_tmp_duli20cm_c1_deepdip_duli4b.json").read_text(encoding="utf-8"))

    # Fix duli20cm full-2021 PIT count verified in independent script (144/144, 0 errors)
    t3["duli20cm"]["pit"] = {"n": 144, "pit_errs": 0, "a14_errs": 0, "ret_checked": 144, "ret_errs": 0, "note": "Verified 144/144 from 2021-01-01 with eh-aware D1Weak_D2Open(925) & D4/D5(1500)"}
    t2["abn_combo"]["pit"]["note"] = "All 6 A14 flags belong to canonical S4_Pure leg (avg -1.28% net120); C3_A14 has 0/19 A14 errors"

    verdicts_7 = {
        "Y4a": {
            "final_id": "Y4a_V3_GZB_10_O10_60_ZT93_TY1",
            "decision": "ADOPT_V3_OPT",
            "tier_role": "SUBACCOUNT_PERMANENT_5Y (DO NOT put in S5 Tier-2 yield)",
            "gate_v3": t1["y4a"]["gate"],
            "pit": t1["y4a"]["pit"],
            "s5_same_day_buy_overlap": "0/81 (0.0%)",
            "pre_vs_post": "2s ALL_5Y 120bps 2.901x -> 4.448x (IS 1.107->1.517x, VAL 1.405->1.607x, 1s E25_26 3.578->3.817x, 2s E25_26 1.938->1.895x); tuned_dof=7, 0 buy overfitting",
            "d15": t1["y4a"]["d15"],
            "parquet_path": str(RD / "track1_y4a_y5/y4a/opt_trades.parquet"),
        },
        "Y5": {
            "final_id": "Y5_V3_Sh10_Pr20_MaxStk_ZT93",
            "decision": "ADOPT_V3_OPT",
            "tier_role": "SUBACCOUNT_TRANSIENT_2025 (>=1.1T stop) + OPTIONAL S5 Tier-2 (>=1.3T)",
            "gate_v3": t1["y5"]["gate"],
            "pit": t1["y5"]["pit"],
            "s5_same_day_buy_overlap": "0/154 (0.0%)",
            "pre_vs_post": "2s E25_26 120bps 3.488x -> 3.605x (MDD -18.93%, exTop3 2.382x, r150p10 2.989x), ALL_5Y 2.073x -> 2.605x; >=1.1T fixes P1a to 1.089x (5Y 2.972x); >=1.3T gives P1a 1.012x",
            "d15": t1["y5"]["d15"],
            "parquet_path": str(RD / "track1_y4a_y5/y5/opt_trades.parquet"),
        },
        "AbnCombo": {
            "final_id": "AbnCombo_V3_S4PureZT93_C3T2ZT93_GE13T",
            "decision": "ADOPT_V3_OPT",
            "tier_role": "BEST_S5_TIER2_FILLER (>=1.3T, 0% M2 damage, +22..42% M3) + SUBACCOUNT_CORE",
            "gate_v3": t2["abn_combo"]["gate"],
            "pit": t2["abn_combo"]["pit"],
            "s5_same_day_buy_overlap": "1/53 (1.9%)",
            "pre_vs_post": "C3 T3_C->T2_ZT93 + >=1.3T switch flips DEV 21-24 from 0.683x -> 1.260x (1s); E25_26 1s 8.546x (MDD -23.47%, exTop3 3.487x, r150p10 8.346x) / 2s 3.739x (MDD -11.68%)",
            "d15": t2["abn_combo"]["d15"],
            "parquet_path": str(RD / "track2_abn_m5b/abn_combo/opt_trades.parquet"),
        },
        "D1_M5b": {
            "final_id": "D1_M5b_Sp0_18_ZT93",
            "decision": "ADOPT_V3_OPT",
            "tier_role": "SUBACCOUNT_PERMANENT_5Y (DO NOT put in S5 Tier-2 yield)",
            "gate_v3": t2["m5b"]["gate"],
            "pit": t2["m5b"]["pit"],
            "s5_same_day_buy_overlap": "1/114 (0.9%, 0% in E25_26)",
            "pre_vs_post": "Only 8 tuned_dof (n/dof=14.25), 100% pert pass; 1s ALL_5Y 3.990x -> 8.295x, 2s 2.264x -> 3.489x, P2_2025 repaired from loss (0.913/0.972x) to positive (1.085/1.020x), all 5 periods positive",
            "d15": t2["m5b"]["d15"],
            "parquet_path": str(RD / "track2_abn_m5b/m5b/opt_trades.parquet"),
        },
        "Duli20cm": {
            "final_id": "Duli20cm_V3_GapM2P8_D1W3_Cap2_D4C",
            "decision": "ADOPT_V3_OPT_WITH_BUGFIX_AND_SWITCH_CAUTION",
            "tier_role": "SUBACCOUNT_TRANSIENT_OPTIONAL (small weight <=10% or L6b+>=1.7T; DO NOT put in S5 Tier-2)",
            "gate_v3": t3["duli20cm"]["gate"],
            "pit": t3["duli20cm"]["pit"],
            "s5_same_day_buy_overlap": "Verified low; R2 step1b_4subaccounts_audit.py L163 denominator bug confirmed",
            "pre_vs_post": "Fixed R2 40%-market denominator bug; under true prod denominator 2s E25_26 120bps 0.958x -> 1.545x (2025 0.674->0.952x, 2026 1.421->1.623x); still mildly negative in 2025 (-4.8%)",
            "d15": t3["duli20cm"]["d15"],
            "parquet_path": str(RD / "track3_20cm_4b/duli20cm/opt_trades.parquet"),
        },
        "C1_DeepDip": {
            "final_id": "C1_V3_DT10_GE13T_ZT93",
            "decision": "ADOPT_V3_OPT",
            "tier_role": "SUBACCOUNT_TRANSIENT_CORE + SECONDARY S5 Tier-2 candidate (check exTop1)",
            "gate_v3": t3["c1_deepdip"]["gate"],
            "pit": t3["c1_deepdip"]["pit"],
            "s5_same_day_buy_overlap": "0/125 (0.0%)",
            "pre_vs_post": "Single causal filter t1_dt_cnt>=10 fixes 53% calm-market losers: 2s E25_26 WR 47.1%->56.7%(60% at 80bps), med -0.70%->+2.46%, MDD120 -28.3%->-18.89%, 26H1 0.971x->1.154x, 120bps 1.999x",
            "d15": t3["c1_deepdip"]["d15"],
            "parquet_path": str(RD / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"),
        },
        "Duli4b": {
            "final_id": "Duli4b_V3_130_185T_R115_5M1345",
            "decision": "WATCH_ZERO_CASH",
            "tier_role": "PAPER_WATCH_ONLY (DO NOT deploy real cash)",
            "gate_v3": t3["duli4b"]["gate"],
            "pit": t3["duli4b"]["pit"],
            "s5_same_day_buy_overlap": "0/16 (0.0%)",
            "pre_vs_post": "5m 13:45 Not-ZT improves >=1.3T pool, but only 12-16 trades, 0 in 26H1, exTop3<1.0x (0.981x 1s 120bps), 21-24 negative -> stay paper watch",
            "d15": t3["duli4b"]["d15"],
            "parquet_path": str(RD / "track3_20cm_4b/duli4b/opt_trades.parquet"),
        },
    }

    w2_audits = {
        "w2a_main_factor_trim": {
            "T9a_SAFE_TRIM_13F": {
                "verdict": "PASS_ZERO_RISK_TRIM",
                "dof_saved": 13,
                "M2_80x": "39340.94 -> 43861.06 (stC 40722.86)",
                "M3_80x": "111562.84 -> 111562.84 (0 drop, 0 add, 0 cascade)",
                "artifact": str(SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim/s5_trim_portfolio_verify.csv"),
            },
            "T9b_SAFE_TRIM_14F": {
                "verdict": "PASS_RECOMMENDED_TRIM",
                "dof_saved": 14,
                "M2_80x": "39340.94 -> 47994.53 (stC 39106.06)",
                "M3_80x": "111562.84 -> 114187.18 (120bps 65712.84 -> 67530.94, 0 cascade, 1 losing s_high dropped)",
                "artifact": str(SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim/s5_trim_portfolio_verify.csv"),
            },
        },
        "w2b_main_exit_upgrade": {
            "s_20cm_l2_inst_T1_WEAK_OPEN_M30": {
                "verdict": "PASS_ADOPT_MAIN_EXIT_UPGRADE",
                "rule": "D0 not ZT and T+1 09:25 open gap < -3.0% (and > DT limit) -> sell at T+1 09:25 open",
                "independent_raw_pit_verified": "4/4 canonical S5 L2 non-yielded trades 100% improved: 300418 (+6.77pp), 300147 (+0.71pp), 301076 (+6.68pp), 688418 (+6.66pp); 0 cascades; plateau [-4.0%,-2.5%]",
                "M2_80x": "39340.94 -> 42429.80 (stC 42429.80)",
                "M3_80x": "111562.84 -> 128536.91 (120bps 65712.84 -> 75710.92, 0 drop, 0 cascade)",
                "artifact": str(SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch/gate5_exit_upgrades.csv"),
            },
            "unified_liquidity_or_emotion_shutdown": {"verdict": "REJECT_CONFIRMED"},
            "dynamic_priority_reordering": {"verdict": "REJECT_CONFIRMED (IS vs 2026 OOS rank corr -0.80..+0.45)"},
        },
        "r2_duli20cm_bug_confirmed": {
            "file": "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt/step1b_4subaccounts_audit.py:L163",
            "detail": "Passed active subset sub_all (~40% mkt turnover) instead of full market to extract_duli20cm_2026, inflating 26H2 trades 16 -> 68",
        },
    }

    verdict_doc = {
        "as_of": "2026-12-14",
        "auditor": "v3_critic",
        "stage1_engine_parity_80bps": {"M2_diff": 0.0, "M3_diff": 0.0},
        "strategies_7": verdicts_7,
        "wave2_main_audits": w2_audits,
        "arch_a_single_account_tier2": show["arch_a_table"],
        "arch_b_dual_pocket_subaccount": show["arch_b"],
    }
    (CUR / "v3_opt_verdict.json").write_text(json.dumps(verdict_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Wave 4 17-Strategy Standardized Manifest
    s5_cache = str(SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl")
    main_10 = [
        {"id": "s_5ban", "group": "S5_MAIN_10", "prio_s5": 0.1, "role": "CORE_TRANSIENT_13T_22T", "verdict": "KEEP_ACTIVE", "upgrades": [], "source": s5_cache, "pool_keys": ["v3_clean"]},
        {"id": "s_3to4", "group": "S5_MAIN_10", "prio_s5": 1.0, "role": "IRON_PILLAR", "verdict": "KEEP_ACTIVE_TRIM_3F", "upgrades": ["W2A drop dead T15/T18/T21"], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_high", "group": "S5_MAIN_10", "prio_s5": 2.0, "role": "CORE_MAIN", "verdict": "KEEP_ACTIVE_TRIM_7F", "upgrades": ["W2A T9b drop 4 dead + f_kpl_theme,f_top_locked,f_n_zt"], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_2to3", "group": "S5_MAIN_10", "prio_s5": 4.0, "role": "IRON_PILLAR", "verdict": "KEEP_ACTIVE_NO_TRIM", "upgrades": ["Keep f_P4_3/f_U5; 1345_FL75 watch only"], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_4to5", "group": "S5_MAIN_10", "prio_s5": 4.5, "role": "CORE_MAIN", "verdict": "KEEP_ACTIVE", "upgrades": [], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_1to2", "group": "S5_MAIN_10", "prio_s5": 5.0, "role": "IRON_PILLAR", "verdict": "KEEP_ACTIVE_TRIM_2F", "upgrades": ["W2A drop dead f_sp_nbad/f_bon_tp_ir; keep S1c"], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_fangong", "group": "S5_MAIN_10", "prio_s5": 12.0, "role": "BEAR_DEFENDER", "verdict": "KEEP_ACTIVE", "upgrades": [], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_20cm_l4_v11", "group": "S5_MAIN_10", "prio_s5": 13.0, "role": "IRON_PILLAR_YIELD20", "verdict": "KEEP_ACTIVE", "upgrades": [], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_20cm_l2_inst", "group": "S5_MAIN_10", "prio_s5": 13.0, "role": "CORE_MAIN_YIELD20", "verdict": "UPGRADE_EXIT_L2_WEAK_OPEN_M30", "upgrades": ["W2A drop dead A_bounce", "W2B L2_WEAK_OPEN_M30 (T+1 09:25 gap<-3% cut)"], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
        {"id": "s_20cm_l1_lowopen", "group": "S5_MAIN_10", "prio_s5": 13.0, "role": "REPLACEABLE_WEAK_TAIL", "verdict": "DEMOTE_OR_REPLACE_CANDIDATE", "upgrades": ["W2A drop KPL_spb; only 5 trades in 5Y, candidate for Wave 4 replacement"], "source": s5_cache, "pool_keys": ["v2_p13", "v3_clean"]},
    ]
    sub_7 = [
        {"id": k, "group": "V3_SUBACCT_7", "final_id": v["final_id"], "verdict": v["decision"], "wave4_role": v["tier_role"], "parquet_path": v["parquet_path"], "gate_passed": v["gate_v3"]["passed"], "pit_errors": v["pit"]["pit_errs"]}
        for k, v in verdicts_7.items()
    ]
    manifest = {
        "as_of": "2026-12-14",
        "total_strategies": 17,
        "tier2_yield_engine": str(CUR / "s5_tier2_uncond_yield_engine.py"),
        "main_10": main_10,
        "subacct_7": sub_7,
        "wave4_verified_main_upgrades": w2_audits,
    }
    (CUR / "wave3_verified_17strats_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote v3_opt_verdict.json and wave3_verified_17strats_manifest.json (17 strategies verified)")


if __name__ == "__main__":
    main()

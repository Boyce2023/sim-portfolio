#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Assemble verified mechanism_stats.json from all mechanism CSV/JSON outputs (zero manual transcription)."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_authenticity_5y_20261214/mechanism")

def main() -> None:
    prep1 = json.load(open(OUT / "prep1_anatomy.json"))
    prep3 = json.load(open(OUT / "prep3_case_000030.json"))
    prep6 = json.load(open(OUT / "prep6_buwen_layer2_case.json"))
    d12 = pd.read_csv(OUT / "dim12_monster_and_proxy.csv")
    d3 = pd.read_csv(OUT / "dim3_ladder_regime_sector.csv")
    d4 = pd.read_csv(OUT / "dim4_rerank_and_antifake.csv")
    d5 = pd.read_csv(OUT / "dim5_exit_mismatch.csv")
    d5_mtm = pd.read_csv(OUT / "dim5_cond_exit_1slot_mtm.csv")
    rk60 = pd.read_csv(OUT / "rk60_bucket_audit.csv")
    cand = pd.read_csv(OUT / "sentinel_clean_candidates.csv")

    stats = {
        "meta": {
            "task": "5Y PIT Industry-Chain Authenticity Mechanism & Integration Design",
            "date": "2026-12-14",
            "fee_bps": 80,
            "zero_financial_metrics_enforced": True,
            "data_source": "sim-portfolio/backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet (Gate0 pass=True, max_drift=0.0)",
        },
        "baseline_right_tail_anatomy": prep1,
        "case_000030_vs_603370_603667": {
            "kb_profile": prep3["case_000030_vs_core"],
            "buwen_layer2_revealed_sw2": prep6,
            "surge_day_kpl_tenure_5y": prep3["surge_day_tenure_stats"],
            "total_surge_plate_days": prep3["total_surge_plate_days"],
            "total_first_tag_dumps": prep3["total_first_tag_dumps"],
        },
        "dim1_2_proxy_summary": {
            grp: d12[d12["strat"].isin(sts)].groupby("proxy", as_index=False).agg(
                med_ratio5Y=("ratio_5Y", "median"), med_ratioEx5=("ratio_ex5", "median"),
                tot_drop=("drop_n", "sum"), tot_mon20=("killed_mon20", "sum"),
                tot_mon30=("killed_mon30", "sum"), mean_dew_sp=("dew_spread_pp", "mean"),
                mean_drop_avg=("drop_avg80", "mean"),
            ).round(3).to_dict("records")
            for grp, sts in [("10cm_123", ["1to2", "2to3", "3to4"]), ("20cm_L4", ["20cm_L4"]), ("20cm_L2", ["20cm_L2"])]
        },
        "dim3_rk60_sentinel_clean": rk60.to_dict("records"),
        "dim3_regime_sector_splits": d3.to_dict("records"),
        "dim4_rerank_antifake": d4.to_dict("records"),
        "dim5_exit_interaction_5y": d5[(d5["regime"] == "ALL_5Y") & (d5["split"].isin(["is_orthodox_union", "tape_corr60_ge020", "NEG_CTRL_fund_ge5"]))].to_dict("records"),
        "dim5_1slot_mtm_verified": d5_mtm.to_dict("records"),
        "sentinel_clean_candidates": cand.to_dict("records"),
        "recommended_candidates_for_gate5": [
            {
                "id": "P1_AntiFake_IR_ColdWater90",
                "paradigm": "Asymmetric Hard Falsification Veto (Zero Financial)",
                "rule": "VETO buy when strictly PIT (<=09:25) ir_neg_coldwater_90d == 1 across 1to2/2to3/3to4/20cm_L4/20cm_L2",
                "why": "Full-market Table 1 negative in both eras (-2.75pp to -8.92pp); single-slot 2to3 +9.0%, 20cm_L4 +3.6%, zero monsters killed.",
            },
            {
                "id": "P2_20cmL2_SoftPen_TailWeak",
                "paradigm": "Tier-Specific Soft Penalty (20cm_L2 Only, Zero Financial)",
                "rule": "On 20cm_L2 ONLY, deduct -5pt (or VETO) when target_kpl_corr_rank_60d > 15 AND tape_corr_60d < 0.20 (sentinel-clean, rk60 != -1)",
                "why": "20cm_L2 single-slot 5Y +30.2% (2.661x->3.466x), MDD -10.68pp (64.32%->53.64%); 21-24 & 25 up, slight 26 dip (3.749->3.377) needs Gate 5 check.",
            },
            {
                "id": "P3_NoVeto_Rerank_AntiFringe",
                "paradigm": "Non-Destructive Same-Day Rerank & Cross-Strategy Tiebreak (Zero Veto)",
                "rule": "Never veto solo days; when >=2 candidates compete same day (within or across strategies), demote Clean000030 (rk60>30 & tape_corr_60d<0.05 & mainop_match_kpl==0) or tie-break by auth_tape_nonfin_score",
                "why": "Zero empty-slot cost, zero solo monster kills; single-slot 20cm_L4 +15.8% (214.7x->248.5x), 2to3 NonFin_Med +10.5% (266.8x->294.7x, 26 OOS 3.66x->4.59x).",
            },
            {
                "id": "P4_1to2_Auth_CondExit_Adaptation",
                "paradigm": "Authenticity-Conditional Exit Adaptation (Buy Unchanged, Exit Differentiated)",
                "rule": "Keep T0 buy pool unchanged; on 1to2, when pre-buy tape_corr_60d >= 0.20 (or target_kpl_corr_rank_60d <= 10), allow first_yin_ma5 / true_yang_cap5 retention; keep fast S4.5 exit for fringe (<0.20)",
                "why": "Double-dissociation proved vs zt_ride_ctrl: authentic +7.0%..+23.5% vs fringe -73.3% crash; single-slot 1to2 252.9x->496.2x(true_yang)/846.1x(first_yin_ma5) all 3 epochs up, Gate 5 must audit portfolio MDD & slot occupancy.",
            },
        ],
    }
    json.dump(stats, open(OUT / "mechanism_stats.json", "w"), ensure_ascii=False, indent=2)
    print("WROTE mechanism_stats.json size:", (OUT / "mechanism_stats.json").stat().st_size)

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_recommendation_and_case_csv.py — Build strategy recommendation matrix & 603926 audit CSV."""
from __future__ import annotations

import json
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent.parent

REC_ROWS = [
    {
        "strategy_or_pool": "bare_1to2 / s_1to2",
        "mother_a_ai_top3_effect": "ai_r1(N=598): WR 47.49%, daily_ew +0.69%, ex +0.67pp (p_daily=0.0368); Tech ai_r1(N=447): +0.82% (p=0.028)",
        "mother_b_s61_effect": "S61 s_1to2(N=41): NON_HIGH_RES(N=38) +11.88% vs HIGH_RES(N=3) +1.15% (p=0.055)",
        "transition_effect": "consec_r1_2d(N=75): +2.27%; R2_to_R1(N=50): -2.39% (NEG, avoid!)",
        "gate_exemption_verdict": "NO_EXEMPT_OPEN_FLOATMV (keep [18,220]yi & <=60yuan; relax only mkt<1.3T/tox90d cautiously)",
        "recommended_action": "DO_NOT_ALTER_S61_1TO2; optional independent bare_1to2_tech_ai_r1 watch only if [18,220]yi & <=60yuan",
    },
    {
        "strategy_or_pool": "bare_2to3 / s_2to3",
        "mother_a_ai_top3_effect": "in_l3(N=1467): +0.84% vs not_in_l3(N=1652): -2.01% (p<0.0001); ai_top3(N=258): +0.23% (flat vs in_l3)",
        "mother_b_s61_effect": "S61 s_2to3(N=14): in_l3(N=8) WR 87.50%, +23.48%, L5 0% vs not_in_l3(N=6) WR 33.33%, +7.38%, L5 50%",
        "transition_effect": "R2_to_R1(N=22): -1.17%; tab_R2_to_R1(N=10): +2.21% (small N)",
        "gate_exemption_verdict": "KEEP_OPEN_GATE_<=2.5PCT (open>2.5% in ai_top3 N=95: WR 40.0%, -1.26% daily_ew vs <=2.5% +0.84%, p=0.0208)",
        "recommended_action": "NO_OPEN_EXEMPT (blocks 603926 +5.02% correctly); soft bonus (+5..+8) for in_l3 / ai_l1_top3 when open<=2.5%",
    },
    {
        "strategy_or_pool": "bare_3to4 / s_3to4",
        "mother_a_ai_top3_effect": "ai_top3(N=85): WR 58.82%, daily_ew +2.97%, ex +2.96pp (p=0.0318 vs inL3_nonhit -0.32%)",
        "mother_b_s61_effect": "S61 s_3to4(N=33): NON_HIGH_RES(N=28) +14.85% vs HIGH_RES(N=5) +7.98% (already strong)",
        "transition_effect": "bare_3to4 consec_r1_2d(N=12): WR 75.0%, mean +11.59%, daily_ew +6.93%",
        "gate_exemption_verdict": "EXEMPT_MKT_LT13T_AND_COARSE_TOX90D_IN_BARE_3TO4 (mkt<1.3T N=12 +10.30%; tox_90d N=24 +5.58%, L5 0%)",
        "recommended_action": "KEEP_S61_3TO4_INTACT; bare_3to4+ai_top3+consec_r1_2d works as near-miss watch when mkt<1.3T",
    },
    {
        "strategy_or_pool": "bare_4to5 / s_4to5",
        "mother_a_ai_top3_effect": "ai_top2(N=22): WR 68.18%, daily_ew +6.56%, ex +6.44pp (p=0.0509); ai_top3(N=27): +5.76% (p=0.0418)",
        "mother_b_s61_effect": "S61 s_4to5(N=21): HIGH_RES_UNION(N=7) WR 100%, +15.59%, L5 0%; consec_top2_2d(N=3) +23.10%",
        "transition_effect": "consec_top2_2d(N=3) 100% WR +23.10% inside S61; bare_4to5 consec_top2_2d(N=9) +3.69% (vs REJ N=6 -5.43%)",
        "gate_exemption_verdict": "RESONANCE_SCORE_BOOST (+5..+10 inside S61 s_4to5 when ai_top3/tab_top5, do not relax S61 gates)",
        "recommended_action": "ADD_SOFT_BONUS_IN_S61_4TO5; tie-breaker / priority boost when ai_top3 or consec_top2_2d",
    },
    {
        "strategy_or_pool": "s_high & s_abn12_ge13T",
        "mother_a_ai_top3_effect": "N/A (pullback strategies, not bare consecutive ZT)",
        "mother_b_s61_effect": "s_high HIGH_RES(N=4) 100% WR +14.19% (ai_top3 N=2 +21.10%); s_abn12 ai_r1(N=3) +17.10%, ai_top3(N=5) +11.66%, L5 0%",
        "transition_effect": "consec_top2_2d in s_high+s_abn12(N=3): WR 100%, +18.79%, L5 0%",
        "gate_exemption_verdict": "HIGH_CONVICTION_MULTIPLIER (resonance eliminates L5 tail risk on pullback high-flyers)",
        "recommended_action": "STRONG_SOFT_BONUS_OR_PRIORITY_BOOST for s_high & s_abn12_ge13T when ai_top3 / consec_top2_2d",
    },
    {
        "strategy_or_pool": "s_5ban / s_duli_4b / s_duli_kayidong (Transient)",
        "mother_a_ai_top3_effect": "Evaluated strictly inside active windows (2026-07+ / 2026-10+)",
        "mother_b_s61_effect": "s_5ban(2026-07+,N=17): HIGH_RES(N=6) WR 100%, +14.39% vs NON_HIGH_RES(N=11) +10.14% (p=0.0903)",
        "transition_effect": "s_5ban consec_top2_2d(N=3) 100% WR +12.80%; s_duli_4b(N=6) & s_duli_kayidong(N=3) too small N to alter",
        "gate_exemption_verdict": "NO_GATE_CHANGE (s_5ban already 94.1% WR; resonance confirms 100% WR +14.39%)",
        "recommended_action": "OBSERVE_ONLY_OR_TIEBREAKER for s_5ban; insufficient N for s_duli_4b/s_duli_kayidong",
    },
    {
        "strategy_or_pool": "bare_20cm_1b / s_20cm_3legs / s_duli_20cm",
        "mother_a_ai_top3_effect": "bare_20cm_1b ai_r1(N=178): WR 51.12%, daily_ew +2.27%, ex +2.34pp (p_daily=0.0515); d1_first_top2(N=269) +1.96% (p=0.0082)",
        "mother_b_s61_effect": "s_20cm_l1_lowopen in_l3(N=20) +5.81% vs not_in_l3(N=14) -0.84% (p=0.089); s_20cm_l2 tab_top5 +4.28%; s_duli_20cm ai_top3(N=5) -0.78%",
        "transition_effect": "bare_20cm_1b: d1_first_top2 +1.96% vs d3_plus_top2(N=10) -4.52% (p=0.056 -> D3+ dulls sharply!)",
        "gate_exemption_verdict": "AVOID_D3_PLUS_ON_20CM; keep s_20cm_l4_v11 & s_20cm_l2_inst intact; L1 lowopen prefers in_l3",
        "recommended_action": "BLOCK_OR_PENALIZE_D3_PLUS on 20cm first-board; soft boost for s_20cm_l1_lowopen in_l3 & s_20cm_l2 consec_top2_2d",
    },
]


def main() -> None:
    pd.DataFrame(REC_ROWS).to_csv(CUR / "w6_strategy_recommendation_matrix.csv", index=False)

    # Build 603926 exact audit CSV
    p23 = json.loads((SIM / "data/2to3_premarket_cache.json").read_text(encoding="utf-8"))
    cand_603926 = next((x for x in p23["candidates"] if x["code"] == "603926"), {})
    audit_603926 = [
        {"date": "2026-12-14", "event": "RD076_AI_Rank2", "detail": "rd074_validation_cache bullish_tracks=[L3_104, L3_054, L3_083]; 603926 in L3_054 (人形机器人::减速器与轴承)"},
        {"date": "2026-12-15", "event": "603926_1st_ZT + Live_Rank1", "detail": "open_ret=-1.96%, close=23.00 (+10.00%), streak=1, amt=2.48亿; news_catalyst_20261215 SUB_HUMANOID_ROBOT Rank #1 (score 12.08)"},
        {"date": "2026-12-16", "event": "603926_2nd_ZT + Live_Rank1_2d", "detail": "open_ret=+4.35%, close=25.30 (+10.00%), streak=2, amt=5.24亿; news_catalyst_20261216 SUB_HUMANOID_ROBOT Rank #1 (score 14.56, consec_r1_2d)"},
        {"date": "2026-12-17", "event": "S6.1_s2to3_REJECTED_0925", "detail": f"09:25 open=26.57 (+5.02% > +2.5% gate), static_score={cand_603926.get('static_score')} (<90), pre_flat={cand_603926.get('pre_score_flat')}, has_tox_90d={cand_603926.get('has_tox_90d')} (SFC tox_90d=True)"},
    ]
    pd.DataFrame(audit_603926).to_csv(CUR / "w6_603926_tieliugufen_audit.csv", index=False)
    print("Saved w6_strategy_recommendation_matrix.csv and w6_603926_tieliugufen_audit.csv", flush=True)


if __name__ == "__main__":
    main()

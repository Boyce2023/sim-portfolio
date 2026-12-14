#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_gate5_verdict.py — Assemble verified s5_gate5_verdict.json (including F078_DRAFT) from CSV SSOTs."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

CUR = Path(__file__).resolve().parent


def _extract_bundle(df: pd.DataFrame, tag: str) -> dict:
    r = df[df["tag"] == tag].iloc[0].to_dict()
    return {
        k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
        for k, v in r.items()
    }


def main() -> None:
    s = pd.read_csv(CUR / "s5_gate5_summary.csv")
    pit = pd.read_csv(CUR / "s5_redteam_pit_audit.csv", dtype={"code6": str})
    f078_summary = (
        "S5三档量能开关+严格NO_PROMOTE普遍性终裁(80/120bps,零财务零yfinance):"
        "1)NO_PROMOTE锁每策略Rank1根除25/12/19钧达抢槽神剑事故;"
        "2)极简正交3件套BND4_Lean3_Ortho(ANC+E02+S1c@T3_PROG_05_10_15)在1.2-1.4/1.6-1.8/1.9-2.1T"
        "七点高原100%不变,P1a 0%伤(8923.1x),0级联,M3 190755.1x(120bps 113729x,WR 81.2%,ex1 +10.05%,st1 169418x,Y3 12.54Mx),"
        "增强4件套BND4_REF3_P13(+REF3[0.5/1.0/1.0])升至M3 194579.8x(120bps 116009x,Y3 12.79Mx,0级联,dlr 5/6)且2to3单腿WR 48%->71.4%/中位数-0.52%->+16.86%;"
        "3)红军拆穿E10致26/07/15误砍药易购+9.44%解锁万邦医药+28.91%级联(BND2去级联M3跌至189021x/26H2跌至12.39x<基准,"
        "BND3去级联177322x),E01在>=1.3T与ANC零增量且1.3T全开误砍来伊份+20.58%,reopen0<1.3T靠2级联,S1c<1.3T破stTop1;"
        "4)副仓s_abn12准入砍S3only留S4_Pure(26H2 1槽8笔WR 87.5%/1.5399x/120bps 1.4910x,须锁同股不连日重买),"
        "原型A(26H2 1槽11笔1.6569x但前3期全败且9/25后仅2单)列WATCH_SUB,主仓20宽口径建议20退20留0(附20退19留L1_thr690对照)。"
    )
    verdict = {
        "schema_version": "s5_gate5_verdict_v1",
        "as_of_date": "2026-12-11",
        "live_abn12_check": "2026-12-14",
        "gate5_arbiter": "PASS_WITH_REDTEAM_CORRECTIONS",
        "F078_DRAFT": {
            "fid": "F078_DRAFT",
            "date": "2026-12-14",
            "name": "S5_GATE5_3TIER_NOPROMOTE_AND_SUBACCOUNT_SIGN_OFF",
            "time_class": "A_T-1_PIT + B_0925_NO_PROMOTE + D_0935_S1C_EXIT",
            "verdict": "PROD_READY_S5(BND4_CORE_AND_BND4_REF3_PLUS + ABN12_S4_PURE)",
            "gates_passed": ["Gate0", "Gate1", "Gate2", "Gate3", "Gate4", "Gate5_RedTeam"],
            "summary": f078_summary,
            "artifact_dir": "sim-portfolio/backtests_astock/rd_s5_3tier_nopromote_20261214/gate5_s5/",
        },
        "final_classification": {
            "PROD_READY_S5_MAIN": {
                "recommended_minimal_core": "BND4_Lean3_Ortho",
                "recommended_enhanced_4item": "BND4_PLUS_REF3_P13",
                "metrics_base": _extract_bundle(s, "00_BASE"),
                "metrics_bnd4_core": _extract_bundle(s, "BND4_Lean3_Ortho"),
                "metrics_bnd4_ref3_hyb": _extract_bundle(s, "BND4_PLUS_REF3_HYB"),
            },
            "PROD_READY_SUB": [
                {
                    "id": "s_abn12_S4_Pure",
                    "action": "RETIRE S3only (ds_zt 3..5); PURIFY s_abn12 to S4_Pure (ds_zt 1..2, open [-3.5%, +3.5%], YelK1 ds_zt<=2)",
                    "live_guard_required": "Enforce 1-slot lock skipping same-stock ds_zt=2 signal when ds_zt=1 position is held until 15:00",
                    "metrics_26H2_incl_603232": {"pool_n": 11, "s1_n": 8, "s1_wr%": 87.5, "s1_nav80x": 1.5399, "s1_nav120x": 1.4910, "s1_st1_80x": 1.3518},
                    "kill_switch": ["2 consecutive limit-down or <-8% losses", "5-trade mean <0% or rolling 10-trade WR <55%", "5 consecutive market days <1.3T"],
                }
            ],
            "WIDE_K1_DECISION": {
                "recommended": "RETIRE_ALL_20_KEEP_0 (Narrow_Only)",
                "alternative_comparison": "RETIRE_19_KEEP_1 (L1_thr690 only)",
                "why_retire_all_20": "L1_thr690 5Y pool n=17 WR=41.2%, median=-2.31%, stTop1=0.9218x<1.0; 24/11-26/12 3/10 WR; 0 zero-narrow picks in 2026 (1Y=948.68x & 26H2=12.79x identical to Narrow_Only); 2025 delta only 285.00x vs 283.71x (+0.45%).",
            },
            "WATCH_SUB": [
                {"id": "ProtoA_PA1_Surge18_NonYZ", "reason": "26H2 s1_n=11 WR=81.8% 1.6569x(120bps 1.5849x, st1 1.4652x), clean PIT; but 21-24(0.0076x)/2025(0.8103x)/26H1(1.0509x) failed, 12/14 clustered Jul-Sep 2026, only 2 triggers after 2026-09-25, 11/14 busy-main overlap -> monitor paper shadow only until 2027 Q1."},
                {"id": "G2_2to3_reopen0_lt13T", "reason": "P1a jump depends on 2 M2 cascades (301185, 301302); 0 incremental value >=1.3T over ANC."},
                {"id": "G2_1to2_S1c_lt13T", "reason": "M2 stTop1=38786x < Base 39448x (002292 -8.04pp); keep S1c active ONLY >=1.3T where it is 3/3 positive."},
                {"id": "G2_4to5_youzi_neg_lt13T", "reason": "0 triggers in 2025-2026 M3."},
                {"id": "Core30_MA5", "reason": "26H2 0.9123x (29.2% WR), lock watch until 2027-01-10."},
            ],
            "REJECT": [
                {"id": "BND1_E01", "reason": "0-trade redundant with ANC >=1.3T; stacking ANC+E01 at full AMT_13T drops 603777 (+20.583%)."},
                {"id": "BND2_E10", "reason": "Stacks with E02 to drop winner 300937 (+9.441%) and rely on 301520 (+28.908%) cascade; stripCasc M3=189021x < BND4 190755x, P4 stCasc=12.39x < Base 12.79x, L4 leg falls 12.64x->11.28x."},
                {"id": "BND3_E03_r5_and_veto", "reason": "M2 swaps winner 688303->300570 (-1.06%), M3 depends on 301520 cascade (stCasc=177322x < BND4)."},
                {"id": "REORDER_mode", "reason": "Causes 2025/12/19 002865 (+5.83%) to hijack 002361 (+58.14%), crashing M3 to ~94k-98kx."},
                {"id": "E07_3to4mrsurge_4to5lasa_4to5ma60_2to3turnlt8_S2c_buy_ProtoBCD", "reason": "Fail universality (drop_loss_ratio <50% or multi-year negative alpha)."},
            ],
        },
    }
    verdict["executable_production_spec"] = {
        "slot_rule": {
            "mode": "NO_PROMOTE",
            "live_target": "sim-portfolio/scripts/run_s44_morning_pipeline.py + strategy caches",
            "behavior": "Compute baseline S4.5+F061 score and lock Rank #1 per strategy FIRST; apply S5 T-1 turnover-switched penalty to Rank #1; if Rank #1 falls below pass threshold, emit EMPTY for that strategy slot and NEVER promote Rank #2.",
        },
        "turnover_switch_spec": {
            "source_fn": "s44_rules_engine.compute_mkt_amt_t1(sig_date)['mkt_amt_t']",
            "formula": "SH10+SZ10+20cm_amt_yi / 10000.0 (excl BJ & ETF)",
            "tiers_T": [1.3, 1.7, 2.0],
            "weights_05_10_10": {"lt_1.3T": 0.0, "1.3_1.7T": 0.5, "1.7_2.0T": 1.0, "ge_2.0T": 1.0},
            "weights_05_10_15": {"lt_1.3T": 0.0, "1.3_1.7T": 0.5, "1.7_2.0T": 1.0, "ge_2.0T": 1.5},
        },
        "rules_main_prod_ready": [
            {
                "id": "G1_ANC_2to3", "sid": "s_2to3", "tier": "CORE_3ITEM",
                "target": "fast_2to3_today.py::evaluate_2to3_candidate (Rank-1 check)",
                "feature": "authenticity_pit_5y.parquet[date=buy_date]::auth_tape_nonfin_score",
                "condition": "is_nan(v) or v <= 40.715728759765625",
                "delta": "-10.0 * weights_05_10_10(mkt_amt_t1)", "pass_thr": 90.0,
            },
            {
                "id": "G1_E02_L4", "sid": "s_20cm_l4_v11", "tier": "CORE_3ITEM",
                "target": "fast_20cm_ranglu_today.py::score_l4_v11 (Rank-1 check)",
                "feature": "authenticity_pit_5y.parquet[date=buy_date]::mainop_match_rev_pct",
                "condition": "v > 0 (continuous linear penalty)",
                "delta": "-8.0 * clip(v / 0.18644429296255208, 0.0, 1.0) * weights_05_10_15(mkt_amt_t1)", "pass_thr": 70.0,
            },
            {
                "id": "G2_1to2_S1c", "sid": "s_1to2", "tier": "CORE_3ITEM",
                "target": "astock_intraday_check.py (T+1 09:35 intraday alert when mkt_amt_t1>=1.3T)",
                "feature": "strict_cleaned_defect (tox_90d/reg_10d/zdjk pre T+1 09:25) + T+1 09:35 bar < zt_px - 0.01",
                "action": "exit at next tradable bar open (09:40, only if > dt_px + 0.005) when buy-day mkt_amt_t1 >= 1.3T",
            },
            {
                "id": "G1_REF3_2to3", "sid": "s_2to3", "tier": "ENHANCED_4TH_OPTIONAL",
                "target": "fast_2to3_today.py::evaluate_2to3_candidate (Rank-1 check)",
                "feature": "authenticity_pit_5y.parquet[date=buy_date]::rev_top1_kpl_corr_20d",
                "condition": "clip((v - 0.4957034051418304) / 0.3148983657360077, 0.0, 1.0) >= 0.75 (i.e. v >= 0.73187718)",
                "delta": "-10.0 * weights_05_10_10(mkt_amt_t1)", "pass_thr": 90.0,
            },
        ],
        "rules_sub_and_wide": {
            "s_abn12": "Switch run_s44_morning_pipeline.py & order router from s3_triggered -> s4_triggered (ds_zt in [1,2], open [-3.5%,+3.5%], YelK1 ds_zt<=2); add 1-slot open-position guard blocking consecutive ds_zt=2 same-stock signal.",
            "wide_k1": "Set s45_wide_band_rules.json list2_wide_fallback_pool_k1=[] (20 retire 20 keep 0 Narrow_Only; fallback option keeps L1_thr690 only).",
            "watch_sub": "Optionally log ProtoA PA1 (SH10/SZ10 non-ST streak==3, ~sig_yizi, ~tox/reg/zdjk, min_abn_space>18%, sw2 mr_amt_surge_20d>=1.8) in morning pipeline watch section with 0 capital until 2027 Q1.",
        },
    }
    p_rows = s[s["group"].isin(["PLATEAU_SINGLE", "PLATEAU_3TIER"])][["tag", "t1_T", "t2_T", "t3_T", "P1a_80x", "Y3_80x", "Y3_stC80x", "M3_80x", "M3_120x", "M3_stC80x", "M3_wr", "M3_dlr", "casc_M3"]].to_dict("records")
    verdict["plateau_verification"] = p_rows
    verdict["pit_audit_summary"] = {
        "total_audited_rows": int(len(pit)),
        "by_track": {str(k): int(v) for k, v in pit["track"].value_counts().to_dict().items()},
        "track1_flags": int((pit[pit["track"] == "Track1"]["redteam_flags"] != "CLEAN").sum()),
        "s1c_5m_parity": "6/6 trades directly from all_strategies_5m_complete_pit.parquet, o940 > dt_px, max ret diff <= 0.0004%, 0 post-09:25 notice leaks",
        "proto_a_reg_letter_note": "2026-09-03 605577 (+40.72%) had reg_letter published 2026-09-03 19:00:00 (post-buy, PIT-clean) and was already FIFO-blocked by 2026-09-02 000560.",
        "abn12_overlap_note": "S4_Pure 11 26H2 rows collapse to 8 unique 1-slot FIFO trades due to consecutive-day same-stock overlap (002084, 601086, 001219); 603232 2026-12-11->12-14 (-13.48%) had 2026-08-19 share-reduction plan.",
    }
    (CUR / "s5_gate5_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT JSON WRITTEN]", CUR / "s5_gate5_verdict.json", "size=", (CUR / "s5_gate5_verdict.json").stat().st_size)


if __name__ == "__main__":
    main()

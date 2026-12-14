#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_final_deliverables.py — Export era_gate5_verdict.json (w/ F077_DRAFT) & clean summary CSVs."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent


def main() -> None:
    base_j = json.loads((CUR / "baseline_5seg_s45_f061.json").read_text(encoding="utf-8"))
    df_all = pd.read_csv(CUR / "gate5_all_results.csv")
    df_cln = pd.read_csv(CUR / "gate5_clean_pkgs_results.csv")
    df_pit = pd.read_csv(CUR / "redteam_top_pit_audit.csv")
    df_comb = pd.concat([df_all, df_cln], ignore_index=True)

    # 1. Clean Summary CSV (BASE + ALL_TIME + AMT_13T + AMT_14T)
    summ = df_comb[df_comb["track"].isin(["ALL_TIME", "AMT_13T", "AMT_14T"]) | (df_comb["group"] == "BASE")].copy()
    summ.to_csv(CUR / "era_gate5_summary.csv", index=False)

    # 2. Clean 1.1T..1.5T Plateau CSV
    plat_prefixes = (
        "ANC_", "E03_", "E02_", "E05_", "E01_",
        "PKG1_Core4_PureSwitch_", "PKG2_Core5_SW_F013_", "PKG3_MultiDim_Full8_",
        "G5_CLEAN_A_ANC_E02_", "G5_CLEAN_B_ANC_E03_", "G5_CLEAN_C_ANC_E02_E10_",
    )
    plat = df_comb[df_comb["tag"].str.startswith(plat_prefixes)].copy()
    plat.to_csv(CUR / "era_gate5_plateau.csv", index=False)

    def _pick(tag: str) -> dict[str, Any]:
        sub = df_comb[df_comb["tag"] == tag]
        return sub.iloc[0].to_dict() if not sub.empty else {}

    indiv_verdicts = {
        "ANC_2to3_auth_nf_pen10": {
            "verdict": "ERA_PASS_WATCH_S5",
            "tier": "TIER1_CORE_ZERO_CASCADE",
            "mechanism": "D5_Auth_Vol",
            "switch": "mkt_amt_t1 >= 1.3T (plateau 1.1T..1.4T)",
            "reason": "ALL_TIME在21至24Q3崩塌-32.9%, 挂>=1.3T开关后P1a零伤(8923.1x), 24Q4/25/26/26H2四段均砍亏单且0级联, M3 142155x->157868x(+11.05%, 120bps +11.95%, stTop1 148612x +4.54%), 26OOS +9.22%(stTop1 +2.81%), 唯全仓仅动4笔留待S5升级。",
            "all_time": _pick("ANC_ALL_TIME"),
            "amt_13t": _pick("ANC_AMT_13T"),
            "amt_14t": _pick("ANC_AMT_14T"),
        },
        "E03_L4_sw_match_kpl_rev5": {
            "verdict": "ERA_PASS_WATCH_S5",
            "tier": "TIER1_HIGH_ELASTICITY_WATCH",
            "mechanism": "D5_Auth_Vol",
            "switch": "mkt_amt_t1 >= 1.3T (plateau 1.1T..1.5T)",
            "reason": "ALL_TIME在P1a伤-17.4%, 挂>=1.1T..1.5T全五档P1a零伤(8923.1x), 2025 +6.3%(0级联, st1 +1.2%)、2026 +32.6%(stCasc +2.9%, st1 +2.9%)、M3 +41.0%(stCasc 155485x +9.4%)。红军挑刺: 26H2误砍+9.44%药易购靠次日级联+28.91%万邦医药翻红(26H2去级联11.69x), 且同时剥级联与朗科(-11.19%)略低于基线(138.1Kx), 24Q4零触发, 定WATCH。",
            "all_time": _pick("E03_ALL_TIME"),
            "amt_13t": _pick("E03_AMT_13T"),
            "amt_14t": _pick("E03_AMT_14T"),
        },
        "E02_L4_mainop_rev_pct_rev8": {
            "verdict": "ERA_WATCH_THIN",
            "tier": "TIER2_THIN_ZERO_CASCADE",
            "mechanism": "D5_Auth_Vol",
            "switch": "mkt_amt_t1 >= 1.3T",
            "reason": "ALL_TIME伤P1a -4.3%, 挂>=1.3T开关后P1a零伤、0级联、M3 +12.6%(160058x), 但全仓M3仅动1笔(26/03/19砍朗科科技-11.19%), 24Q4与2025零触发, 样本过薄仅可与ANC组合观察。",
            "all_time": _pick("E02_ALL_TIME"),
            "amt_13t": _pick("E02_AMT_13T"),
        },
        "E10_L4_lhb_quant_ratio_pen3": {
            "verdict": "ERA_WATCH_THIN",
            "tier": "TIER2_THIN_ZERO_CASCADE",
            "mechanism": "D1_Quant_Chip",
            "switch": "mkt_amt_t1 >= 1.3T",
            "reason": "ALL_TIME伤P1a -12.3%, 挂>=1.3T开关后P1a零伤、0级联、2025 +6.3%(圣邦->福瑞1笔置换), 但24Q4与2026零触发, 全仓仅动1笔置换, 样本过薄定薄观察。",
            "all_time": _pick("E10_ALL_TIME"),
            "amt_13t": _pick("E10_AMT_13T"),
        },
        "E01_2to3_kpl_focus_180d": {
            "verdict": "FAIL_SLOT_EVICTION",
            "reason": "全仓2025-12-19触发致命跨策略挤占: 压低未触发2to3头牌后放出钧达股份(+5.83%)挤掉高弹性1to2神剑股份(+58.14%), 砸穿2025(-34.2%, 283.7x->186.8x)与M3(-30.0%)。",
            "amt_13t": _pick("E01_AMT_13T"),
        },
        "E05_3to4_lhb_inst_veto_high": {
            "verdict": "FAIL_CASCADE_MIRAGE",
            "reason": "纯级联幻觉+T3误杀: M3虽名义+64.9%, 但砍掉的6笔3to4中3赢3亏(含+12.64%远大控股、+7.24%山子高科, 砍单均益-0.27%), 全部暴涨源于6笔偶然级联(含+30.63%大有能源), 去级联后2025反低于基线(281.0x < 283.7x)。",
            "amt_13t": _pick("E05_AMT_13T"),
        },
        "E04_L1_broker_org_180d": {
            "verdict": "FAIL_PRIORITY_STARVED",
            "reason": "全仓L1低优先级仅成交0笔(2025)与2笔(2026), E04在2026误砍+10.23%宏景科技致M3亏-9.3%。",
            "amt_13t": _pick("E04_AMT_13T"),
        },
        "E06_L1_F013_abn_neg_eco": {
            "verdict": "FAIL_ZERO_TRIG_FULLPORT",
            "reason": "全仓M3触发0笔(d/a/c=0/0/0), L1低优先级下对全仓零贡献。",
            "amt_13t": _pick("E06_AMT_13T"),
        },
        "E07_2to3_fund_cnt_pit": {
            "verdict": "FAIL_SLOT_EVICTION",
            "reason": "同E01触发2025-12-19跨策略挤占神剑股份, 砸穿2025(-35.2%)与M3(-25.9%, stCasc -38.9%)。",
            "amt_13t": _pick("E07_AMT_13T"),
        },
        "E08_L4_mr_reflex_pen8": {
            "verdict": "FAIL_ZERO_ALPHA_FULLPORT",
            "reason": "全仓M3净值完全持平(142154.5x -> 142154.5x), 零增量收益。",
            "amt_13t": _pick("E08_AMT_13T"),
        },
        "E09_L1_amt_20d_mean_pen3": {
            "verdict": "FAIL_PRIORITY_STARVED",
            "reason": "全仓2026误砍2笔L1盈利单, 砸穿2026 OOS(-18.5%)与M3(-18.5%)。",
            "amt_13t": _pick("E09_AMT_13T"),
        },
        "REF1_3to4_lhb_5d_inst_nz": {
            "verdict": "FAIL_COLLAPSE",
            "reason": "旧案F061_S2挂1.3T开关后仍砸穿24Q4(-22.6%)、2026 OOS(-30.6%)与M3(-22.2%, stCasc -60.0%)。",
            "amt_13t": _pick("REF1_AMT_13T"),
        },
        "REF2_L1_fund_hold_pit": {"verdict": "FAIL_ZERO_TRIG_FULLPORT", "reason": "全仓M3 0笔变动。", "amt_13t": _pick("REF2_AMT_13T")},
        "REF3_2to3_rev_kpl_c20": {"verdict": "FAIL_SLOT_EVICTION", "reason": "全仓触发2025-12-19挤占神剑股份, M3砸穿-33.9%。", "amt_13t": _pick("REF3_AMT_13T")},
    }

    pkg_verdicts = {
        "PKG1_Core4_PureSwitch": {"verdict": "FAIL_STRIPCASC_COLLAPSE", "reason": "名义M3 +33.0%全靠E05级联掩盖E01 2025崩盘, 去级联M3塌至93642x(-34.1%)。", "amt_13t": _pick("PKG1_Core4_PureSwitch_AMT_13T")},
        "PKG2_Core5_SW_F013": {"verdict": "FAIL_STRIPCASC_COLLAPSE", "reason": "名义M3 +53.6%, 去级联M3塌至83917x(-41.0%)。", "amt_13t": _pick("PKG2_Core5_SW_F013_AMT_13T")},
        "PKG3_MultiDim_Full8": {"verdict": "FAIL_STRIPCASC_COLLAPSE", "reason": "名义M3 +62.2%, 去级联M3塌至94733x(-33.4%)。", "amt_13t": _pick("PKG3_MultiDim_Full8_AMT_13T")},
        "G5_CLEAN_A_ANC_E02": {
            "verdict": "ERA_PASS_WATCH_S5_PRIMARY",
            "reason": "最干净零级联升级包(2to3 ANC + L4 E02 @ mkt_amt_t1>=1.3T): P1a零伤(8923.1x), 2025 +1.7%, 2026 OOS +23.0%(st1 +9.2%), 26H2 +5.2%, M3 177750x(+25.04%, 120bps +26.56%, 0级联, stTop1 157868x +11.05%), 1.1T..1.5T五档全过stTop1平滑高原。",
            "all_time": _pick("G5_CLEAN_A_ANC_E02_ALL_TIME"),
            "amt_13t": _pick("G5_CLEAN_A_ANC_E02_AMT_13T"),
            "amt_14t": _pick("G5_CLEAN_A_ANC_E02_AMT_14T"),
        },
        "G5_CLEAN_B_ANC_E03": {
            "verdict": "ERA_PASS_WATCH_S5_ALT",
            "reason": "高弹性双因子包(2to3 ANC + L4 E03 @ mkt_amt_t1>=1.3T): P1a零伤, 2025 +8.1%(0级联, st1 +2.4%), 2026 OOS +44.8%(stCasc +12.4%), M3 222589x(+56.6%, 120bps +58.5%, stCasc 172672x +21.5%), 1.1T..1.5T五档stCasc全胜基线; 仅含1笔26H2级联需跟踪。",
            "all_time": _pick("G5_CLEAN_B_ANC_E03_ALL_TIME"),
            "amt_13t": _pick("G5_CLEAN_B_ANC_E03_AMT_13T"),
            "amt_14t": _pick("G5_CLEAN_B_ANC_E03_AMT_14T"),
        },
        "G5_CLEAN_C_ANC_E02_E10": {
            "verdict": "ERA_PASS_WATCH_S5_AGGR",
            "reason": "三因子包(2to3 ANC + L4 E02 + L4 E10 @ mkt_amt_t1>=1.3T): P1a零伤, 2025 +19.3%(0级联, st1 +12.2%), 2026 OOS +50.1%(stCasc +16.4%), M3 254569x(+79.1%, 120bps +82.0%, stCasc 197480x +38.9%); 因L4叠扣-11分引入药易购->万邦医药级联, 自由度高于CLEAN_A。",
            "amt_13t": _pick("G5_CLEAN_C_ANC_E02_E10_AMT_13T"),
        },
    }

    f077_draft = {
        "fid": "F077",
        "date": "2026-12-14",
        "name": "新旧时代分化因子全景挖掘与物理量能开关(mkt_amt_t1>=1.3T)S5预研",
        "category": "Era_Regime_Switch_NonFin",
        "source_dir": "sim-portfolio/backtests_astock/rd_era_divergence_2025_2026_20261214/",
        "status": "WATCH_S5",
        "live_change": False,
        "verdict_code": "ERA_PASS_WATCH_S5",
        "baseline_s45_f061": {
            "P1a_21_24Q3_80x": 8923.12, "P1b_24Q4_80x": 4.42, "P2_2025_80x": 283.71,
            "P3_2026_OOS_80x": 501.05, "P4_26H2_80x": 12.79,
            "M2_80x": 39447.71, "M2_120x": 18832.44, "M3_80x": 142154.45, "M3_120x": 83394.31,
        },
        "physical_switch": {
            "rule": "mkt_amt_t1 >= 1.3T (T-1全A成交额>=13000亿)",
            "coverage_pct": {"P1a_21_24Q3": 0.7, "P1b_24Q4": 89.4, "P2_2025": 77.2, "P3_2026_OOS": 99.5, "P4_26H2": 99.1},
            "plateau_verified": "1.1T..1.5T smooth plateau verified with 0.00% P1a damage on 1.2T..1.5T",
        },
        "watch_s5_survivors": ["ANC(2to3 auth_tape_nonfin_score<=40.72 -10)", "E03(L4 sw_match_kpl==1 -5)", "E02(L4 mainop_match_rev_pct REV -8)", "E10(L4 lhb_quant_net_ratio PEN_LOW -3)"],
        "recommended_s5_package": "G5_CLEAN_A (ANC+E02 @ >=1.3T: 0 cascade, P1a 0.00% dmg, M3 +25.04% / 120bps +26.56% / stTop1 +11.05%, 26OOS +23.0% / stTop1 +9.2%, 1.1T..1.5T all pass stTop1)",
        "rejected_mirages": [
            "E01/E07/REF3 (2to3 2025-12-19 cross-strategy slot eviction of 1to2 神剑股份 +58.14%, M3 -26%~-34%)",
            "E05 (3to4 lhb_inst VETO_HIGH: 100% 6-trade cascade mirage, dropped 3 winners avg -0.27%, 2025 stCasc < base)",
            "E04/E06/E09/REF2 (L1 priority-starved in full portfolio: 0 trades in 2025, 0~2 trades in 2026)",
            "PKG1/PKG2/PKG3 (M3 stripCasc collapsed -33.4% to -41.0%)",
        ],
        "pit_audit": "9/9 extreme marginal trades verified strictly sig_date < buy_date & notice_ts < buy_date 09:25:00 & t0_is_yizi=0; zero financial/valuation indicators.",
    }

    verdict = {
        "audit_date": "2026-12-14",
        "auditor": "era-gate5-critic",
        "baseline_locked": base_j,
        "individual_verdicts": indiv_verdicts,
        "package_verdicts": pkg_verdicts,
        "redteam_pit_audit": df_pit.to_dict("records"),
        "F077_DRAFT": f077_draft,
    }
    (CUR / "era_gate5_verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EXPORTED] era_gate5_verdict.json, era_gate5_summary.csv ({len(summ)} rows), era_gate5_plateau.csv ({len(plat)} rows)")


if __name__ == "__main__":
    main()

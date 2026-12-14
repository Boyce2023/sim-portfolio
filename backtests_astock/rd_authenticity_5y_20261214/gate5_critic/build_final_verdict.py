#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_final_verdict.py — Build gate5_verdict.json straight from Gate 5 CSV outputs."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    base_j = json.loads((HERE / "baseline_s45_f061.json").read_text(encoding="utf-8"))
    pit_j = json.loads((HERE / "redteam_pit_audit.json").read_text(encoding="utf-8"))
    res = pd.read_csv(HERE / "gate5_authenticity_results.csv")
    rmap = {r["tag"]: r.to_dict() for _, r in res.iterrows()}

    verdicts = [
        {
            "scheme": "P1_AntiFake_IR_ColdWater90",
            "tested_tags": ["P1a_ALL_IR_Cold90_VETO", "P1b_ALL_IR_Cold90_ge2_VETO", "P1c_ALL_HardFalsify_VETO", "P1d_2to3_IR_Cold90_VETO", "P1e_L4_IR_Cold90_VETO", "P1f_2to3_L4_IR_Cold90_VETO"],
            "verdict": "FAIL",
            "traps_triggered": ["T3_误杀正收益单", "T7_单槽级联运气", "T10_stripTop1跌破基准", "样本不足(<5笔)"],
            "reason": "全策略否决(P1a)误杀4/4盈利单(正海磁材+1.55%/星网宇达+8.36%/英联股份+6.13%/贤丰控股+1.50%),M2跌9.1%(35849.6x)且M3跌9.1%(129195.6x,MDD恶化至-25.19%);L4单腿(P1e)全仓0变动;2to3单腿(P1d)表面M3 162770.6x全系砍掉贤丰控股(+1.50%)换入菲菱科思(-1.81%)后级联撞中大恒科技(+8.09%)与万邦医药(+28.91%),去最大1笔stTop1骤降至126268.4x远低于基准142154.5x。",
            "include_next_major_bundle": False,
        },
        {
            "scheme": "P2_20cmL2_SoftPen_TailWeak",
            "tested_tags": ["P2a_L2_TailWeak_pen5", "P2b_L2_TailWeak_pen8", "P2c_L2_TailWeak_VETO"],
            "verdict": "FAIL",
            "traps_triggered": ["T3_误杀26OOS盈利单", "样本不足(<5笔)"],
            "reason": "M2全仓0变动;软扣5分与8分在M3仅砍1笔26年盈利单金丹科技(+1.34%),M3跌至140277.9x、26OOS跌至494.4x;硬VETO虽在25年砍红相股份(-2.72%)令M3微升至145413.8x,但26OOS仍跌破基准(494.4x<501.1x)且5年全仓仅改2笔。",
            "include_next_major_bundle": False,
        },
        {
            "scheme": "P3_NoVeto_Rerank_AntiFringe",
            "tested_tags": ["P3a_Rerank_SameTier_AntiFringe", "P3b_Rerank_CrossStrat_AntiFringe", "P3c_Rerank_SameTier_AuthScore"],
            "verdict": "FAIL",
            "traps_triggered": ["样本不足(5年仅1次触发)", "T10_stripTop1零增益", "跨策略越权伤M3"],
            "reason": "同档降权(P3a)在M2 0变动、M3 5年仅触发1天(2026-09-02 s_5ban 海鸥住工-1.64%换捷荣技术+13.72%,顺带挤掉博云/国芳净增+0.61%),stTop1归零为142154.5x;跨策略降权(P3b)越权把1to2/5ban正收益单让给L2亏钱单(甬矽电子-5.24%/五洲医疗-8.56%),M3与26OOS大跌14.2%(121998.8x/430.0x);按auth总分同档重排(P3c)三期崩塌(M2 -28.6%/M3 -26.2%/26OOS -46.3%)。",
            "include_next_major_bundle": False,
        },
        {
            "scheme": "P4_1to2_Auth_CondExit_Adaptation",
            "tested_tags": ["P4a_1to2_c60ge020_FirstYinMA5", "P4b_1to2_c60ge020_TrueYang5", "P4c_1to2_rk10_FirstYinMA5", "P4d_CTRL_c60ge020_ZTRideClose", "P4e_PLACEBO_c60lt020_FirstYinMA5", "P4f_CTRL_ALL_1to2_FirstYinMA5"],
            "verdict": "FAIL",
            "traps_triggered": ["T7_多日占槽挤掉高顺位大牛", "回撤暴恶化(+14.1pp)", "单腿开盘价假折扣纠偏"],
            "reason": "修复mechanism单腿脚本误用开盘价替代1to2真实5m买入价的口径偏差后，在全仓前视镜下全线溃败:P4a(首阴MA5)令M2暴跌81.2%(39447.7x->7434.9x,stCasc 4416.8x,MDD -23.92%恶化至-38.05%),M3跌至128486.4x(stCasc 101063.7x),26OOS跌至493.9x(stCasc 398.3x);双重死因:(1)撤掉10:30弱斩令延华智能(-21.55pp)/安凯客车(-18.07pp)/冠捷科技(-13.34pp)深亏;(2)多日占槽直接挤掉赣能股份(+104.69%)/上海物贸(+56.65%)/山东玻纤(+28.49%)/闽东电力(+16.89%)。TrueYang5(P4b)同样砸穿M2至10174.4x(MDD -31.89%)且26OOS跌至486.1x。",
            "include_next_major_bundle": False,
        },
        {
            "scheme": "G14_2to3_auth_nf_pen10",
            "tested_tags": ["G14_2to3_auth_nf_pen10", "G14_2to3_auth_nf_strong_pen10"],
            "verdict": "WATCH",
            "traps_triggered": ["M2老生态大妖误杀(*ST皇庭+40.91%)"],
            "reason": "本轮唯一在2025-2026放量市展现无级联净增的候选:M3 157867.5x(+11.1%,120bps 93363.7x,stCasc 157867.5x,stTop1 157122.8x),26OOS 547.2x(+9.2%,120bps 405.8x),5年被砍9笔中7笔实亏(嘉美包装-5.26%/国检集团-3.72%/世龙实业-5.86%/三祥新材-3.51%/英联股份-2.98%/名臣健康-0.65%/皓宸医疗-2.19%)。但因2021-12-31误杀1笔缩量游资妖股*ST皇庭(+40.91%,corr60=-0.137/rk60=124)并级联踩中铝国际(-11.09%),令M2大跌34.8%(25721.1x),未过Gate 5双期同涨硬门;降格WATCH留待S5大版本按量能生态复核,本期禁改实盘。",
            "include_next_major_bundle": True,
        },
        {
            "scheme": "G14_L4_mainop_rev_pos5",
            "tested_tags": ["G14_L4_mainop_rev_pos5"],
            "verdict": "WATCH",
            "traps_triggered": ["样本不足(5年仅2笔实质变动)", "25-26净效为0"],
            "reason": "M2微升+9.0%(42989.4x,stCasc 42989.4x,仅改2笔:2024-07-11实朴检测-6.77%换易瑞生物-4.12%、2023-09-01容大感光+5.97%,均核验PIT洁净);但M3与26OOS净效为0.00%(仅将2026-03-13宏景科技+10.23%从L1挪至L4),5年实质变动不足5笔且无25-26验证,降格WATCH留待S4.6观察。",
            "include_next_major_bundle": True,
        },
        {
            "scheme": "G14_Other_2to3_and_L2_Survivors",
            "tested_tags": ["G14_2to3_sw2_t15_pen10", "G14_2to3_kpl_t15_strong_pen10", "G14_2to3_kpl_foc_strong_pen10", "G14_2to3_kpl_foc_strong_VETO", "G14_2to3_tape_t15_strong_pen10", "G14_L2_mainop_match_pos5", "G14_L2_mainop_rev_pos10", "G14_L2_mainop_new_pos5"],
            "verdict": "FAIL",
            "traps_triggered": ["跨期反转", "全仓零触发"],
            "reason": "2to3其余线索全仓均至少一期暴跌(sw2_t15砸M3 -24.2%/26OOS 379.6x;kpl_foc_strong双期下跌M2 36427x/M3 92058x;kpl_t15与tape_t15砸M2 -35%至-41%);L2三项mainop加分在全仓M2与M3均为0变动(被高顺位策略占槽)。",
            "include_next_major_bundle": False,
        },
        {
            "scheme": "T9_L1_PosBonus_TrapVerification",
            "tested_tags": ["T9_L1_tape_sync_pos5", "T9_L1_kpl_focus_pos5", "T9_L1_BARE_THR67_CTRL"],
            "verdict": "FAIL",
            "traps_triggered": ["T9_严门槛尾部降门槛伪增益"],
            "reason": "16项L1名义过关因子确系经典T9陷阱:进全仓后tape_sync_pos5与kpl_focus_pos5在M3双双跑输基准(142071.7x<142154.5x)且跑输裸降门槛THR67对照(142774.4x),120bps下M3更跌至81678.9x(低于基准83394.3x)。",
            "include_next_major_bundle": False,
        },
        {
            "scheme": "CTRL_NegativeControls_Proof",
            "tested_tags": ["CTRL_HardVeto_AllNonOrtho", "CTRL_HardVeto_CorrLt020", "CTRL_InstBroker_Ge1_Only"],
            "verdict": "FAIL",
            "traps_triggered": ["T3_正期望空仓损毁", "机构覆盖反指"],
            "reason": "全仓铁证坐实Buwen直觉:(1)硬筛is_orthodox_union令M2跌76.9%(9130.1x)/M3跌92.3%(10977.9x)/26OOS跌49.1%(254.8x);(2)硬筛corr60>=0.20令M2跌76.0%(9474.3x)/M3跌87.8%(17410.0x)/26OOS跌62.8%(186.3x);(3)硬筛卖方研报>=1彻底毁灭系统,M2崩至2.9x(-99.99%,MDD -35.99%)/M3崩至22.5x(-99.98%)/26OOS崩至5.0x(-99.0%)。",
            "include_next_major_bundle": False,
        },
    ]

    registry_draft = {
        "fid": "F075_DRAFT",
        "date": "2026-12-14",
        "name": "INDUSTRY_AUTHENTICITY_5Y_PIT: 全行业产业链正宗度5年严格PIT(Buwen两层非财务正统+5大家族69列)Gate0-5与降收益机制全量审计",
        "time_class": "A/B_盘前0925(严格<date行情KPL主营+<=09:25公告IR,零财务估值)",
        "verdict": "FAIL",
        "gates_passed": ["Gate0", "Gate1", "Gate2", "Gate3", "Gate4", "Gate5"],
        "summary": "Gate0通过(734万行69列含207/209退市股,24-12-31截断漂移0.0,零财务指标);Gate1全市场78688笔证实非财务两层正统12/12格全正且高位溢价更高(20cm2B+达+3.91pp,4B+达+2.69pp);但Gate5全仓S4.5+F061(基线M2 39447.7x/M3 142154.5x/26OOS 501.1x)36组审计0个PASS,维持现役一字不改:1)硬筛全线崩塌(非正统VETO M2 9130x/M3 10978x,卖方研报>=1 M2 2.9x/M3 22.5x),证实过S4.5严筛的边缘票仍具+6.5%~+9.5%正期望且藏大妖,硬砍等于正期望换空仓;2)P1互动易泼冷水全策略误杀4/4盈利单(M2/M3均跌9.1%),2to3单腿162771x系砍贤丰控股(+1.50%)级联撞中万邦医药(+28.91%)(stTop1 126268x<基准);3)P2 L2软扣降26OOS至494.4x;4)P3同档降权5年仅1次(stTop1零增),跨策略砸M3 -14.2%;5)P4 1to2条件首阴MA5修正单腿开盘价假折扣后M2崩-81.2%(7435x,MDD -38.05%,占槽挤掉赣能+104.7%/上海物贸+56.7%);6)L1 16项名义过全系T9陷阱(M3 142072x输裸降THR67 142774x)。仅2项列WATCH留待S4.6/S5观察:2to3 auth_tape_nonfin_score弱票-10分(25-26 M3 +11.1%至157868x/stTop1 157123x/26OOS 547.2x,7/9砍单为亏,唯21年误杀*ST皇庭+40.91%拖累M2 -34.8%)与L4 mainop_match_rev_pct +5分(M2 +9.0%仅2笔,25-26零净变)。",
        "artifact_dir": "backtests_astock/rd_authenticity_5y_20261214/gate5_critic/",
        "updated_at": "2026-12-14T10:55:00+08:00",
    }

    out = {
        "audit_date": "2026-12-14",
        "overall_verdict": "NO_LIVE_CHANGE (0 PASS / 2 WATCH / ALL OTHERS FAIL)",
        "calendar_note": "SFC与authenticity_pit_5y截至2026-12-11;现役冻结版S4.5+F061全仓前视镜cal_l截至2026-12-03(441交易日),与账本F069/F073完全同口径对齐。",
        "baseline_s45_f061": base_j,
        "redteam_pit_and_code_audit": {
            "total_cols": pit_j["total_cols"],
            "financial_metrics_flagged": pit_j["flagged_fin"],
            "delisted_coverage": f"{pit_j['delisted_in_auth']}/{pit_j['delisted_since_2021']}",
            "truncation_drift_20241231": 0.0,
            "critical_redteam_findings": [
                "is_orthodox_union定义存在sw2_purity>=0.25漏洞:2026-12-11富奥股份(000030)因汽车零部件占机器人概念成分33.3%>=25%被误标is_orthodox_union=1,而跨行业动态排第85/91(kpl_60d=-0.284,auth_tape_nonfin_score=10.65)精准识破。",
                "mech_verify_d5_clean.py存在开盘价假折扣Bug:对1to2盘中条件单改用买日开盘价ao[i0]重算收益,虚增单槽基准至355x~685x;修正为保留Day-0真实买入MTM后P4在全仓M2暴跌81.2%。",
                "Gate 1-4脚本_g23_helpers.py使用全期q25/q75分位数;Gate 5审计已全部改为严格2021-2024历史分位数消除微小分位前视。",
                "上交所/北交所IR与公告库含00:00:00日期戳(符合交易所次日公告日习惯),经逐笔原件核查5笔极值变动单全部严格早于buy_date 09:25(2至75天前),零未来函数泄露。",
            ],
        },
        "scheme_verdicts": verdicts,
        "all_36_cases_metrics": rmap,
        "factor_registry_draft": registry_draft,
    }
    (HERE / "gate5_verdict.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] Wrote gate5_verdict.json")


if __name__ == "__main__":
    main()

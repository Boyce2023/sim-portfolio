#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""export_final_verdict.py — Export machine-verified relay_gate5_verdict.json & registry draft."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent


def main() -> None:
    met = pd.read_csv(CUR / "relay_gate5_metrics.csv")
    pit_df = pd.read_csv(CUR / "pit_5m_audit_1to2_20trades.csv")
    inv = json.loads((CUR / "baseline_cross_ladder_inventory.json").read_text(encoding="utf-8"))

    verdicts = {
        "S1_1to2_L2b_TRUEDEF_0935": {
            "verdict": "WATCH",
            "reason": "零级联三期双费率全涨(M2 +2.53%/M3 +5.30%/26OOS +4.94%), 但含2笔良性公告误标(冠捷科技风险评估报告/成飞集成事前认可函)且M2去单笔最大改善天娱数科后跌破基准(37210.7x<39447.7x), 全仓仅动7笔。",
        },
        "S1c_1to2_CLEAN_TOX_0935": {
            "verdict": "WATCH",
            "reason": "清洗良性公告后零级联三期仍全涨(M2 +0.80%/M3 +5.30%/26OOS +4.94%, 5/6改善, M3/26去Top1改善仍正), 安慰剂与反假说对照全败证实机制真实; 但全仓5年仅触发6笔(M2 3笔去天娱数科跌至36580.3x), 留待S4.6大版本联检与统一毒丸正则修复(补入立案告知书/减持预披露), 本轮不单独改实盘。",
        },
        "S2c_1to2_CLEAN_TOX_1030": {
            "verdict": "WATCH",
            "reason": "零新增卖出分支(仅在现役M1 10:30豁免里剔除真硬伤), 零级联三期全涨(M2 +3.22%/M3 +1.02%/26OOS +0.67%, 不误伤奥飞娱乐), 但全仓仅动4笔(M2 2笔/M3 2笔)未满5笔准入门槛, 同列S4.6观察项。",
        },
        "S3_1to2_01_DROP_M1": {"verdict": "FAIL", "reason": "删现役M1使M3降1.68%(139767.2x<142154.5x), M2去级联基本持平(+0.19%), 现役M1应保留。"},
        "S4_3to4_L3_DEFECT_1030": {"verdict": "FAIL", "reason": "2025中毅达在S4.5+F061全仓根本未被买入, 5年全仓仅动2023惠发食品1笔且净亏3.69pp, 拖累M2至38075.9x(-3.48%)。"},
        "S5_JOINT_1to2L2b_3to4L3": {"verdict": "FAIL", "reason": "受3to4 L3拖累, M2跌破基准(39041.1x<39447.7x)。"},
        "S6_1to2_CTRL_ALL_0935": {"verdict": "FAIL", "reason": "安慰剂对照: 全体1to2用09:35弱走砸穿M2(-15.5%, MDD -34.55%)、M3(-40.2%)与26OOS(-10.6%)。"},
        "S7_1to2_L8_OPENHI_0925": {"verdict": "FAIL", "reason": "反假说对照: 竞价高开被2to3窗挡住09:25直走砸穿M3(-16.3%)与26OOS(-16.3%), 证实高开出窗是坐轿子强票。"},
        "B1_BUY_1to2_psz15_m10": {"verdict": "FAIL", "reason": "买点端前瞻扣分在M2小跌(-0.54%)、M3零改, 且未过Gate 2/3。"},
        "B2_BUY_1to2_tox90_veto": {"verdict": "FAIL", "reason": "陷阱T3实证: 买点T0否决90日毒丸砸穿M2(-18.6%)、M3(-47.2%)与26OOS(-39.1%)。"},
    }

    registry_draft = {
        "fid": "F074_DRAFT",
        "date": "2026-12-14",
        "name": "CROSS_LADDER_RELAY_BUY_SELL_5Y_PIT: 连板买卖点跨梯队相互参考(1to2->2to3/2to3->3to4/3to4->4to5)卖树动态改造与买点前瞻5年全量PIT及Gate5终裁",
        "time_class": "D_持仓卖点(T+1 09:25与5m盘中) + A/B_买点前瞻(<=T0 09:25)",
        "verdict": "WATCH",
        "gates_passed": ["Gate0_PIT_ZeroLeak", "Gate1_Anatomy", "Gate5_Audit"],
        "summary": "1)现役基线核实: 仅1to2卖点有M1局部豁免、2to3卖点有>+9.2%窗口上沿止盈、4to5买点有上游left_gene(+12), 其余买卖点均无跨梯队打分联动。2)红军审计证实零T+1盘后/09:30后未来函数、5m价格与跌停顺延真实(误差<=0.5bps), 但抓出两项正则隐患: clean_2to3_5y误把冠捷科技风险评估报告与成飞集成事前认可函标成毒丸, 而线上f23.TOX_RE(收到立案)漏抓电科数字/云内动力「收到证监会立案告知书」。3)反差假说与买点端定论: 1to2高开出2to3窗21笔实为52.4%封板/均益+14.84%强票(09:25斩仓砸穿M3 -16.3%); 17项买点前瞻138组全FAIL Gate2/3(T0否决毒丸砸穿M3 -47.2%, 陷阱T3); 3to4 L3_DEFECT在全仓S4.5+F061未买中毅达仅动惠发食品1笔亏3.69pp判FAIL; 删现役M1使M3降1.68%判FAIL。4)唯一保留WATCH(S4.6联检观察, 本轮不改实盘): 1to2清洗版真硬伤09:35弱走(S1c)零级联三期双费率全涨(M2 39447.7x->39762.5x +0.80%, M3 142154.5x->149689.0x +5.30%, 26OOS 501.05x->525.78x +4.94%, 5/6改善, M3去Top1仍+1.16%, 安慰剂全体09:35崩至M3 -40.2%), 极简版仅在M1剔除硬伤(S2c)零新增分支亦三期全涨(M2 +3.22%/M3 +1.02%/26OOS +0.67%); 但全仓仅触发6笔/4笔且S1c在M2去天娱数科(+8.40pp)后跌破基准(36580.3x), 按T10纪律暂定WATCH留待S4.6统一正则升级时联检。",
        "artifact_dir": "backtests_astock/rd_cross_ladder_relay_20261214/gate5_critic/",
        "updated_at": "2026-12-14T10:35:00+08:00",
    }

    out = {
        "overall_verdict": "WATCH_NO_LIVE_CHANGE",
        "existing_s45_cross_ladder": inv["existing_cross_ladder"],
        "pit_and_5m_redteam_audit": {
            "t1_post_0925_leak_count": 0,
            "post_0930_feature_leak_count": 0,
            "all_20_notices_known_before_t0_0925": True,
            "all_20_0940_open_sellable_gt_dtpx": True,
            "max_5m_ret_recompute_err": round(float(pit_df["ret_err"].dropna().max()), 6),
            "fallback_5m_bars_verified_count": 4,
            "regex_findings": [
                "clean_2to3_5y.parquet has_tox_90d falsely flagged 3 benign routine filings (000727 财务公司风险评估报告, 002190 独立董事事前认可函, 002055 募集资金专项核查报告)",
                "fast_2to3_today.py TOX_RE uses '收到立案' which misses '收到中国证券监督管理委员会立案告知书' (600850 电科数字, 000903 云内动力)",
            ],
            "w2a_vs_relaysim_1to2_parity_root_cause": "Single trade 2024-09-06 600650 锦江在线 (-8.89% W2A 10:35 vs -17.96% RelaySim DtDefer next open) explains 252.90x -> 227.91x; Gate 5 used ceteris-paribus delta overrides on exact S4.5+F061 baseline (0.00% parity drift).",
        },
        "gate5_verdicts": verdicts,
        "gate5_metrics_table": met.to_dict("records"),
        "factor_registry_draft": registry_draft,
    }
    (CUR / "relay_gate5_verdict.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[SAVED] relay_gate5_verdict.json", flush=True)


if __name__ == "__main__":
    main()

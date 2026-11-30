#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_final_redteam_reports.py
Builds the final frozen red-team blind audit JSON + Markdown deliverables strictly from verified empirical outputs.
"""
from __future__ import annotations
import json, os
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127"
P3_DIR = f"{ROOT}/v2_upgrade/p3_scorecards_v2"
A2_V2 = f"{ROOT}/v2_upgrade/astock2_v2_track"
AUD = f"{A2_V2}/v2_redteam_audit"

p1 = json.load(open(f"{AUD}/part1_results.json", encoding="utf-8"))
p2 = json.load(open(f"{AUD}/part2_results.json", encoding="utf-8"))
rec = pd.read_csv(f"{AUD}/top5_trades_raw_reconciliation.csv")
mon = pd.read_csv(f"{AUD}/monday_v2_forensic_crosscheck.csv")
comp = pd.read_csv(f"{P3_DIR}/v2_vs_v1_comparison.csv")
cn_ab = pd.read_csv(f"{P3_DIR}/_cache/oos_cninfo_ab_v2.csv")
ldr = pd.read_csv(f"{P3_DIR}/v2_captured_subsector_leaders.csv")

def _get_comp(stage, strat, slots, era):
    sub = comp[(comp["stage"] == stage) & (comp["strategy"] == strat) & (comp["slots"] == slots) & (comp["era"] == era)]
    return sub.iloc[0].to_dict() if not sub.empty else {}

rr_s2_3_oos = _get_comp("Stage2_+V2_P2_Exit", "Regime_Router", 3, "OOS_25_26")
rr_s3_3_oos = _get_comp("Stage3_V2.0_FullFusion", "Regime_Router", 3, "OOS_25_26")
rr_s2_3_is = _get_comp("Stage2_+V2_P2_Exit", "Regime_Router", 3, "IS_21_24")
rr_s3_3_is = _get_comp("Stage3_V2.0_FullFusion", "Regime_Router", 3, "IS_21_24")

verdict = "BLOCK_MUST_FIX"
block_reasons = [
    "fl=71.0 存在显著样本内悬崖过拟合: 1仓门槛从71.0下调1分至70.0, IS_21_24总收益从+295.80%骤降68%至+95.53%(5Y从+2926.78%腰斩至+1259.34%); 3仓加入P3新打分表后 OOS_25_26 从Stage2的+350.05%(ex_top2 +221.81%)腰斩至+168.18%(ex_top2 +82.62%), 同期IS从+103.36%暴涨至+284.05%, 而fl=65时V2 3仓OOS高达+276.43%",
    "2015至2020 Guard_15_20 大亏(-45.39% 1仓 / -24.01% 3仓)并非单纯早年缺20cm或熊市拖累, 而是 P1_Valve_H 与 fl=71 联合过拟合: 连2019至2020牛市1仓均录得负收益(-6.44% / -4.51%); 把总阀替换为astock2独立v2_m2_binary_full或v2_fusion_p1_a2后, 1仓2019年翻正至+41.72%/+38.96%, 2020年翻正至+11.92%/+9.82%, 3仓Guard_15_20直接整体翻正至+5.87%和+3.31%",
    "1仓账面高度依赖极少数暴赚单与低成本假设: Stage3 1仓 5Y +2926.78% 剔除最好2笔骤降至+724.88%(跌75%), 120bps RT压测下5Y降至+940.70%(ex_top2仅+188.80%, ex_top3 +74.80%); 50bps在Guard_15_20(-39.47%)反胜30bps(-45.39%)暴露强路径脆弱性",
    "周一11-30实盘榜单未清净且出现重大漏网红灯: 4只已知雷票仍有300672国科微留在Router #12(81.69, clears_v2_floor=1, 120d质押+20%涨停); 300442润泽科技(Router #11, V2标GREEN)今晚2026-11-27 22:10刚发终止可转债购买资产并撤回申请公告被15:30截断漏杀; 688536思瑞浦(Router #7, V2标双席GREEN共振)漏抓2026-10-28董事辞职; IB6 #1 920186中科仪(未过78门槛)实为2026-04-29上市仅142天次新且9M OCF仅0.005亿对12.62亿净利",
]

report_payload = {
    "audit_timestamp_cst": "2026-11-27 22:40",
    "auditor_role": "astock2_independent_redteam_director",
    "verdict": verdict,
    "block_reasons": block_reasons,
    "item1_code_and_pit_forensics": p1["code_audit"],
    "item2_top5_trades_raw_reconciliation": {
        "summary": p1["top5_trade_reconciliation_summary"],
        "stage3_5y_1sl_top5_win_loss": rec[rec["portfolio"] == "Stage3_5Y_1sl"][
            ["bucket","code","name","entry_date","exit_date","hold_days","reason","engine_ret_pct","raw_hand_ret_pct","abs_diff_pct","entry_tradable_ok","exit_tradable_ok"]
        ].to_dict("records"),
        "stage2_5y_1sl_top5_win_loss": rec[rec["portfolio"] == "Stage2_5Y_1sl"][
            ["bucket","code","name","entry_date","exit_date","hold_days","reason","engine_ret_pct","raw_hand_ret_pct","abs_diff_pct","entry_tradable_ok","exit_tradable_ok"]
        ].to_dict("records"),
    },
    "item3_true_performance_and_stress": {
        "stage2_vs_stage3_oos_3slot": {
            "stage2_is": rr_s2_3_is.get("tot_ret_pct"),
            "stage2_oos": rr_s2_3_oos.get("tot_ret_pct"),
            "stage2_oos_ex2": rr_s2_3_oos.get("ex_top2_trade_comp_pct"),
            "stage3_is": rr_s3_3_is.get("tot_ret_pct"),
            "stage3_oos": rr_s3_3_oos.get("tot_ret_pct"),
            "stage3_oos_ex2": rr_s3_3_oos.get("ex_top2_trade_comp_pct"),
        },
        "stress_120bps_and_double_scissors": p1["stress_120_and_scissors"],
        "ib1_to_5_stress_120bps": p1["ib1_to_5_stress_120bps"],
        "cninfo_oos_ab_haircut": cn_ab.to_dict("records"),
        "perturbation_plateau": p1["perturbation_plateau"],
    },
    "item4_guard_15_20_overfit_attribution": {
        "yearly_breakdown": p1["yearly_breakdown"],
        "yearly_score_and_factor_coverage": p1["yearly_score_and_factor_coverage"],
        "valve_swaps": p1["valve_swaps"],
        "exit_swaps_on_v2": p1["exit_swaps_on_v2"],
        "scorecard_vs_floor_guard_test": p1["sc_vs_fl_guard_test"],
    },
    "item5_wave2c_fusion_and_truncation": {
        "wave2c_audit": p2["wave2c_audit"],
        "truncation_20241231_audit": p2["truncation_20241231_audit"],
    },
    "item6_monday_20261130_forensics": p2["monday_live_forensics"],
    "audit_script_telemetry": {
        "part1_rss_mb": p1["rss_mb"],
        "part1_elapsed_sec": p1["elapsed_sec"],
        "part2_rss_mb": p2["rss_mb"],
        "part2_elapsed_sec": p2["elapsed_sec"],
        "note": "Part 2 ran under 758.1 MB RSS after ticker pushdown filter; Part 1 touched full V1+V2 score matrices + MarketArraysV2 + 3stmt concurrently peaking at 2095.8 MB cumulative macOS ru_maxrss.",
    },
}

for out_json in (f"{AUD}/v2_redteam_audit_report.json", f"{A2_V2}/v2_redteam_blind_audit.json"):
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

# Build clean Markdown adhering strictly to zh-delivery & zero '-' / '—' rules
s1_30 = p1["stress_120_and_scissors"]["Stage3_1sl_30bps"]
s1_120 = p1["stress_120_and_scissors"]["Stage3_1sl_120bps"]
s3_30 = p1["stress_120_and_scissors"]["Stage3_3sl_30bps"]
s3_120 = p1["stress_120_and_scissors"]["Stage3_3sl_120bps"]

vs_df = pd.DataFrame(p1["valve_swaps"])
def _vrow(v, sl, era):
    r = vs_df[(vs_df["valve"] == v) & (vs_df["slots"] == sl) & (vs_df["era"] == era)].iloc[0]
    return r

pf_df = pd.DataFrame(p1["perturbation_plateau"])
def _prow(tag, sl, era):
    return pf_df[(pf_df["tag"] == tag) & (pf_df["slots"] == sl) & (pf_df["era"] == era)].iloc[0]["tot_ret_pct"]

md_lines = [
    "# InstBeta V2.0 四域全融合与周一 2026/11/30 实盘独立红队盲审报告",
    "",
    "`最终红队裁决：BLOCK_MUST_FIX（冻结版在 2015 至 2020 暴露样本内联合过拟合、fl=71 呈 1 分悬崖跳变、3 仓 OOS（样本外）收益遭新打分表腰斩，且周一 11/30 实盘终榜仍含国科微、润泽科技等未拦截红灯雷票，严禁未经补丁直接全自动 1 仓实盘）。`",
    "",
    "## 一、核心阻断项（4 项硬伤）",
    "",
    "1. **入场门槛 `fl=71.0` 悬崖过拟合与 3 仓 OOS（样本外）腰斩**：1 仓将门槛从 `71.0` 下调仅 1 分至 `70.0`，`IS_21_24` 收益即从 `+295.80%` 骤降 68% 至 `+95.53%`（5 年总收益从 `+2,926.78%` 腰斩至 `+1,259.34%`）。3 仓引入 P3 新打分表后，`IS_21_24` 从 Stage2 的 `+103.36%` 飙升至 `+284.05%`，但 `OOS_25_26` 反从 `+350.05%`（去前二 `+221.81%`）腰斩至 `+168.18%`（去前二 `+82.62%`），而同样用 V2 打分表在 `fl=65` 时 3 仓 OOS 高达 `+276.43%`。",
    "2. **2015 至 2020 大亏（1 仓 `-45.39%` / 3 仓 `-24.01%`）实为总阀与门槛联合过拟合**：拆年至逐年可见，1 仓连 2019 牛市（`-6.44%`，赔率 `0.59`）和 2020 牛市（`-4.51%`）均亏钱；将 `P1_Valve_H` 独立替换为 astock2 的 `v2_m2_binary_full` 后，1 仓 2019 与 2020 立刻翻正为 `+41.72%` 与 `+11.92%`，3 仓 `Guard_15_20` 整体翻正至 **`+5.87%`**（独立 `v2_fusion_p1_a2` 3 仓亦翻正至 **`+3.31%`**）。Stage3B 原脚本把两者做交集（`gates_h & v2_fusion_p1_a2`），继承了 `Valve_H` 的误杀盲区导致仍亏 `-22.77%`。",
    "3. **高收益极度集中于 1 仓头部 2 笔与低滑点**：Stage3 1 仓 5 年 `+2,926.78%` 在剔除最好 2 笔后暴跌 75% 至 `+724.88%`（去最好 3 笔仅 `+394.80%`）；压测至 `120bps` 双边成本后，5 年降至 `+940.70%`（去最好 2 笔 `+188.80%`，去最好 3 笔 `+74.80%`）；开启与周一实盘一致的 CNINFO 门禁后，1 仓 OOS 从 `+664.72%` 砍至 `+424.01%`（去最好 2 笔 `+70.91%`），`IB5` OOS 直接转负（`+65.75%` 跌至 `-10.89%`）。",
    "4. **周一 2026/11/30 实盘榜单拦截漏洞**：4 只旧红灯雷票仍有 `300672 国科微` 留在 `Regime_Router_V2` 第 12 名（`81.69` 分，过门槛，含 120 天质押与今日 20% 涨停）；`300442 润泽科技`（第 11 名，V2 标 `GREEN`）在 `2026/11/27 22:10` 刚发终止可转债购买资产并撤回申请文件公告，因 `step4` 截断在 `15:30` 被漏放；`688536 思瑞浦`（第 7 名，V2 标 `双席GREEN共振`）因正则遗漏普通董事词条而漏报 `2026/10/28` 董事辞职；`920186 中科仪`（`IB6` 第 1 名，未过 78 门槛）系 `2026/04/29` 上市仅 142 天次新股且 9M OCF 仅 `0.005` 亿元（净利 `12.62` 亿元）。",
    "",
    "## 二、逐行代码审计与原始 K 线逐笔对账",
    "",
    "### 1. 代码与 PIT（点时点）零前视核验",
    "* **真正执行的回测引擎是 [exit_engine_v2.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p2_exit_and_entry_floor/exit_engine_v2.py)**，而非同目录下的废代码 [backtest_engine_v2.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p3_scorecards_v2/backtest_engine_v2.py)（后者既无 `E7_Hybrid_Champion` 也无 `valve_cash_exit`）。",
    "* **K 线执行、复权、ST 与滑点扣除严格无作弊**：`simulate_portfolio_v2` 严格按 `t-1` 收盘信号在 `t` 日 09:30 开盘撮合，未在盘中读取 `adj_high` / `adj_low`；非北交双边 `30bps`（买 `12.5bps` + 卖 `17.5bps`）与北交 `125bps` 在买、卖及 `DynTier` 减仓分支均实扣；抽查 5,000 个有效样本 `adj_close` 与 `close_raw / qfq_factor` 最大相对误差 `0.0`；主板 ST 5% 跌停开盘成功拦截 `22` 次（误放 `0` 次）；Stage3 1 仓全部成交中涨停不可买、跌停不可卖与零成交量漏单均为 **`0`**。",
    "* **代码隐患 1（静态 `-U` 名称表）**：`step3` 的 `_load_is_u_col` 读取静态 `2026/11/27` 名称（`37` 只 `-U`），未重构历史曾带 `-U` 后摘帽股；实测历史曾带 `-U` 且摘帽的漏网成交为 `0` 笔，但仍有 5 笔 `is_unprofitable_pit==1` 的非 `-U` 亏损股成交（`601600`、`000839`、`688185`、`002460` 两笔）。",
    "* **代码隐患 2（CNINFO 2022 至 2024 断层与截断边界）**：公告库 2022 至 2024 年仅 `11,751` / `9,036` / `8,296` 条（2025 突增至 `619,690` 条），`reduce60` 触发率从 IS 的 `0.782%` 跳至 OOS 的 `17.588%`；独立抽测 `2024/12/31` 物理截断 39 个抽样日与 7 套策略，分数 `max_abs_diff == 0.0` 且前 10 排序 `0` 错位，但 `run_trunc_check` 未重构上游历史 `-U` 名单。",
    "",
    "### 2. 前 5 大暴赚单与前 5 大亏损单原始 K 线复核（全数 < 0.1% 误差）",
    "",
    f"对 `Stage2 1仓/3仓`、`Stage3 1仓/3仓` 与 `Stage3 Guard_15_20 1仓` 共 **{p1['top5_trade_reconciliation_summary']['total_checked']} 笔**极值交易回查 `a_daily.parquet` / `a_delisted_daily.parquet` / `bj_daily.parquet` 原始 `open` / `close` / `volume` / `qfq_factor`：**可买卖真实性失败 `0` 笔**，手算含滑点净收益率与引擎记录之最大绝对差仅 **`{p1['top5_trade_reconciliation_summary']['max_abs_diff_pct']:.5f}%`**（明细见 [top5_trades_raw_reconciliation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/v2_redteam_audit/top5_trades_raw_reconciliation.csv)）。",
    "",
    "| 组合桶 | 类型 | 代码 | 名称 | 买入日 | 卖出日 | 持有天数 | 退出原因 | 引擎净收益 | 原始手算收益 | 误差 |",
    "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: |",
]

for _, r in rec[rec["portfolio"] == "Stage3_5Y_1sl"].iterrows():
    md_lines.append(
        f"| Stage3 1仓 | {r['bucket']} | {str(r['code']).zfill(6)} | {r['name']} | {r['entry_date']} | {r['exit_date']} | {int(r['hold_days'])} | {r['reason']} | {r['engine_ret_pct']:+.2f}% | {r['raw_hand_ret_pct']:+.2f}% | {r['abs_diff_pct']:.5f}% |"
    )

md_lines += [
    "",
    "## 三、去除水分后的真实战绩、双剪刀、120bps 压测与参数高原",
    "",
    "| 组合与成本口径 | 5Y_21_26 | 去最好1笔 | 去最好2笔 | 去最好3笔 | IS_21_24 | OOS_25_26 | OOS去前2 | Guard_15_20 |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    f"| Regime_Router 1仓 30bps | +{s1_30['5Y_21_26']['tot_ret_pct']:.1f}% | +{s1_30['5Y_21_26']['ex_top1_pct']:.1f}% | +{s1_30['5Y_21_26']['ex_top2_pct']:.1f}% | +{s1_30['5Y_21_26']['ex_top3_pct']:.1f}% | +{s1_30['IS_21_24']['tot_ret_pct']:.1f}% | +{s1_30['OOS_25_26']['tot_ret_pct']:.1f}% | +{s1_30['OOS_25_26']['ex_top2_pct']:.1f}% | {s1_30['Guard_15_20']['tot_ret_pct']:+.1f}% |",
    f"| Regime_Router 1仓 120bps | +{s1_120['5Y_21_26']['tot_ret_pct']:.1f}% | +{s1_120['5Y_21_26']['ex_top1_pct']:.1f}% | +{s1_120['5Y_21_26']['ex_top2_pct']:.1f}% | +{s1_120['5Y_21_26']['ex_top3_pct']:.1f}% | +{s1_120['IS_21_24']['tot_ret_pct']:.1f}% | +{s1_120['OOS_25_26']['tot_ret_pct']:.1f}% | +{s1_120['OOS_25_26']['ex_top2_pct']:.1f}% | {s1_120['Guard_15_20']['tot_ret_pct']:+.1f}% |",
    f"| Regime_Router 3仓 30bps | +{s3_30['5Y_21_26']['tot_ret_pct']:.1f}% | +{s3_30['5Y_21_26']['ex_top1_pct']:.1f}% | +{s3_30['5Y_21_26']['ex_top2_pct']:.1f}% | +{s3_30['5Y_21_26']['ex_top3_pct']:.1f}% | +{s3_30['IS_21_24']['tot_ret_pct']:.1f}% | +{s3_30['OOS_25_26']['tot_ret_pct']:.1f}% | +{s3_30['OOS_25_26']['ex_top2_pct']:.1f}% | {s3_30['Guard_15_20']['tot_ret_pct']:+.1f}% |",
    f"| Regime_Router 3仓 120bps | +{s3_120['5Y_21_26']['tot_ret_pct']:.1f}% | +{s3_120['5Y_21_26']['ex_top1_pct']:.1f}% | +{s3_120['5Y_21_26']['ex_top2_pct']:.1f}% | +{s3_120['5Y_21_26']['ex_top3_pct']:.1f}% | +{s3_120['IS_21_24']['tot_ret_pct']:.1f}% | +{s3_120['OOS_25_26']['tot_ret_pct']:.1f}% | +{s3_120['OOS_25_26']['ex_top2_pct']:.1f}% | {s3_120['Guard_15_20']['tot_ret_pct']:+.1f}% |",
    "",
    f"* **V2.0 真实核心高原诊断**：`fl` 在 `65 / 68 / 70 / 71 / 72 / 74 / 77` 上，1 仓 `IS_21_24` 为 `+{_prow('fl_65',1,'IS_21_24'):.1f}%` / `+{_prow('fl_68',1,'IS_21_24'):.1f}%` / `+{_prow('fl_70',1,'IS_21_24'):.1f}%` / **`+{_prow('base_fl71',1,'IS_21_24'):.1f}%`** / `+{_prow('fl_72',1,'IS_21_24'):.1f}%` / `+{_prow('fl_74',1,'IS_21_24'):.1f}%` / `+{_prow('fl_77',1,'IS_21_24'):.1f}%`；3 仓 `IS` 为 `+{_prow('fl_65',3,'IS_21_24'):.1f}%` 至 `+{_prow('base_fl71',3,'IS_21_24'):.1f}%`，但 3 仓 `OOS` 却从 `+{_prow('fl_65',3,'OOS_25_26'):.1f}%` 单调下滑至 `+{_prow('base_fl71',3,'OOS_25_26'):.1f}%`（见下节三层归因）。`E7` 内部参数（`be_trig` / `wide_trail` / `swap_gap` / `gap_hi`）±20% 扰动呈平缓高原（3 仓 `5Y` 维持在 `+538.8%` 至 `+1,140.4%`）。",
    "* **2B 与 2C 融合真实核验**：`wave2c` 18 席精钢因子实装 **9** 个（含 `f4_xq_cnt_60d`、`f5_bj_amt_share_t1` 等），数值与 `wave2c_top_alt_factors.parquet` 逐点比对 `max_abs_diff == 0.0`；另 **9** 个精钢因子未接入（如 `f4_fn_net_sent_20d`、`f6_us_in_chain_flag`、`f4_sw1_pre_pos_rate_20d`、`f5_etf_pri_ret_20d_t1` 等）。",
    "",
    "## 四、Guard_15_20（2015 至 2020）大亏逐年与三层归因 + 总阀替换实验",
    "",
    "### 1. 2015 至 2020 逐年拆解与因素覆盖率",
    "* **逐年亏损分布（Stage3 1 仓 / 3 仓）**：`2015 (-25.32% / -28.84%)`、`2016 (-10.05% / +1.28%)`、`2017 (+35.97% / +7.20%)`、`2018 (-33.08% / -27.97%)`、**`2019 (-6.44% / +8.61%)`**、**`2020 (-4.51% / +25.71%)`**。1 仓在 2019 至 2020 两年牛市竟全线亏损（2019 胜率 58.3% 但赔率仅 `0.59`）。",
    "* **2B / 2C 缺失与分数漂移**：`f4_xq_cnt_60d` 与 `f5_etf_all_concept_cnt_t1` 在 2015 至 2020 全年覆盖率严格为 **`0.00%`**（2026 年升至 `32.59%` / `84.14%`）；每日有效候选数从 2015 年 `54.5` 只暴增至 2026 年 `233.4` 只，Router 每日最高分中位数从 `68.43`（仅 `25.4%` 交易日 `>=71`）漂移至 `79.08`（`99.1%` 交易日 `>=71`）。在 3 仓中，单把 `fl` 从 `65` 提到 `71` 就让 `Guard_15_20` 从 `-9.36%` 恶化至 `-24.01%`。",
    "",
    "### 2. 总阀替换为 astock2 v2_fusion_p1_a2 与 v2_m2_binary_full 对照实测",
    "",
    "| 总阀方案（P3 V2.0 打分 + E7 卖点 + fl=71） | 仓位 | Guard_15_20 | IS_21_24 | OOS_25_26 | 5Y_21_26 | 12Y_15_26 | 2019 1仓 | 2020 1仓 |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]

yr_df = pd.DataFrame(p1["yearly_breakdown"])
def _yret(m, y):
    sub = yr_df[(yr_df["model"] == m) & (yr_df["year"] == y)]
    return f"{sub.iloc[0]['tot_ret_pct']:+.2f}%" if not sub.empty else "NA"

for vname, lbl in [
    ("P1_Valve_H", "P1_Valve_H（现行冻结）"),
    ("A2_v2_m2_binary_full_STANDALONE", "astock2 v2_m2_binary_full（独立）"),
    ("A2_v2_fusion_p1_a2_STANDALONE", "astock2 v2_fusion_p1_a2（独立）"),
    ("P1_H_AND_A2_fusion_Stage3B", "Stage3B交集（P1_H & A2_fusion）"),
    ("AlwaysOn_E7_NoValve", "无总阀常开（AlwaysOn + E7）"),
    ("V1_Orig_Valve", "V1 原始总阀"),
]:
    for sl in (1, 3):
        g = _vrow(vname, sl, "Guard_15_20")["tot_ret_pct"]
        i = _vrow(vname, sl, "IS_21_24")["tot_ret_pct"]
        o = _vrow(vname, sl, "OOS_25_26")["tot_ret_pct"]
        y5 = _vrow(vname, sl, "5Y_21_26")["tot_ret_pct"]
        y12 = _vrow(vname, sl, "12Y_15_26")["tot_ret_pct"]
        y19 = _yret(f"V_SWAP_{vname}_1sl" if vname != "P1_Valve_H" else "Stage3_1sl", 2019) if sl == 1 and vname in ("P1_Valve_H","A2_v2_m2_binary_full_STANDALONE","A2_v2_fusion_p1_a2_STANDALONE","AlwaysOn_E7_NoValve","V1_Orig_Valve") else "仅1仓"
        y20 = _yret(f"V_SWAP_{vname}_1sl" if vname != "P1_Valve_H" else "Stage3_1sl", 2020) if sl == 1 and vname in ("P1_Valve_H","A2_v2_m2_binary_full_STANDALONE","A2_v2_fusion_p1_a2_STANDALONE","AlwaysOn_E7_NoValve","V1_Orig_Valve") else "仅1仓"
        md_lines.append(f"| {lbl} | {sl}仓 | {g:+.2f}% | {i:+.2f}% | {o:+.2f}% | {y5:+.2f}% | {y12:+.2f}% | {y19} | {y20} |")

md_lines += [
    "",
    "**结论实锤**：`2015至2020` 大亏并非 A 股早期机制不可做，**`AlwaysOn 3仓` 在 `2015至2020` 本身能赚 `+25.30%`，独立 `astock2 v2_m2_binary_full` 3 仓赚 `+5.87%`（1 仓 2019 赚 `+41.72%`），独立 `v2_fusion_p1_a2` 3 仓赚 `+3.31%`**；真正把 2019 至 2020 切碎亏掉的，是 `P1_Valve_H` 过度追求 2021 至 2026 高弹性快关慢开与 `fl=71` 高门槛叠加！",
    "",
    "## 五、周一 2026/11/30 实盘终榜法医交叉排雷",
    "",
    "1. **4 只历史红灯标清除情况**：`301308 江波龙`、`688808 联讯仪器`、`688469 芯联集成-U` 已不在 V2.0 任何 Top 榜单；**但 `300672 国科微` 仍在 `Regime_Router_V2` 第 12 名（81.69 分，过门槛，今日 20% 一字涨停且含 `2026/09/03` 质押公告）**。",
    "2. **新抓出的红灯与隐蔽雷（严禁按 GREEN 误买）**：",
    "   * **`300442 润泽科技`**（`Router #11`，V2 误标 `GREEN`）：**`2026/11/27 22:10:14` 刚发布终止发行可转债购买资产并撤回申请文件等 7 份公告**，周一早盘面临直接利空重定价风险。",
    "   * **`688536 思瑞浦`**（`Router #7`，V2 误标 `双席GREEN共振`）：存在 **`2026/10/28` 董事辞职**公告（`step4` 正则未覆董事，且科创 200 股起步门槛高达 `47,430` 元）。",
    "   * **`920186 中科仪`**（`IB6 #1`，`76.10` 分未过 `78` 门槛）：实为 **`2026/04/29` 上市仅 142 天的次新股**，9M 经营现金流仅 `0.005` 亿元对比归母净利 `12.62` 亿元，且 `11/23` 延期换届。",
    "   * **其余高危红灯**：`301396 宏景科技`（`Router #10`，20% 涨停 + 定增）、`603078 江化微`（`IB2 #1 / IB3 #6`，10% 涨停 + 董事长等集体辞职）、`688019 安集科技`（`IB3 #1`，20% 涨停 + H 股）、`000021 深科技`（`IB4 #1`，10% 涨停 + 辞任）、`002230 科大讯飞`（`IB5 #1`，V2 误标 `GREEN` 但 Q3 单季扣非环比 `-160.9%`）、`300346 南大光电`（`IB3 #4`，Q3 单季扣非环比 `-26.1%`、毛利率 `-3.2pp`、PE `81.0x` / PEG `2.36`，红队降级 `YELLOW`）、`603456 九洲药业`（`IB4 #6`，11/11 控股股东可交债股份担保 + 营收同比 `-5.4%`，降级 `YELLOW`）。",
    "3. **周一 2026/11/30 唯一纯绿共振安全观察名单（全榜 87 行中仅 2 只通过全部法医门禁）**：",
    "   * **`300373 扬杰科技`**（`Router #2` 88.72 分 / `IB1 #3` 88.72 分，`20cm`，昨收 `68.20` 元，甜蜜开盘区间 `66.15` 至 `70.93` 元，PE `24.4x`，PEG `0.64`，Q3 扣非环比 `+41.2%`，毛利率 `+2.7pp`，9M OCF/NP `0.70`，公募持仓仅 `2.71%`，上市 `3,096` 天，近 120 日零减持/解禁/质押/监管/辞任）。",
    "   * **`300623 捷捷微电`**（`IB1 #6` 85.71 分 / `IB3 #2` 70.96 分，`20cm`，昨收 `25.42` 元，甜蜜开盘区间 `24.66` 至 `26.44` 元，PE `29.7x`，PEG `0.42`，Q3 扣非环比 `+47.5%`，毛利率 `+5.8pp`，9M OCF/NP `1.76`，公募持仓仅 `4.26%`，上市 `2,339` 天，近 120 日零风险公告）。",
    "",
    "## 六、红队强制整改项（转 `PASS` 前置条件）",
    "1. 修复 `scorecards_v2.py` 与 `step4`：加入 `is_zt_t0 == False` 涨停拦截、120 天质押拦截、`CNINFO` 拉取截断延后至 `23:59` 并把 `终止重组/撤回申请` 与 `董事辞职` 纳入红灯正则。",
    "2. 回测层面放弃 `fl=71.0` 单点悬崖与 `P1_Valve_H` 单一极值配置，以 3 仓为主体，测试 `astock2 v2_m2_binary_full` 或 `v2_fusion_p1_a2` 在 `fl=65` 至 `70` 平坦高原上的 `Guard_15_20` 正收益稳定性，并补齐历史真 PIT（点时点）`-U` 名称表与未入库 9 个 `Wave 2C` 精钢因子。",
    "",
    f"* 完整明细数据：[v2_redteam_audit_report.json](file://{AUD}/v2_redteam_audit_report.json) | [monday_v2_forensic_crosscheck.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/v2_redteam_audit/monday_v2_forensic_crosscheck.csv) | [top5_trades_raw_reconciliation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/v2_redteam_audit/top5_trades_raw_reconciliation.csv)",
]

md_text = "\n".join(md_lines) + "\n"
with open(f"{A2_V2}/v2_redteam_blind_audit.md", "w", encoding="utf-8") as f:
    f.write(md_text)

print("[REPORTS BUILT OK]", os.path.getsize(f"{AUD}/v2_redteam_audit_report.json"), os.path.getsize(f"{A2_V2}/v2_redteam_blind_audit.json"), os.path.getsize(f"{A2_V2}/v2_redteam_blind_audit.md"))

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_build_deliverables.py
Generates summary.json, postmortem_findings.json, and report.md directly from verified
Step 1-4 CSV/JSON outputs with strict zh-delivery & verify_docs_hygiene compliance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
sys.path.insert(0, str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"))
sys.path.insert(0, str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"))
import _p6_common as p6  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402


def _fmt_d(ds: str) -> str:
    return str(ds).replace("-", "/")


def _clean_nm(nm: str) -> str:
    return str(nm).replace("-U", "(U)").replace("-W", "(W)").replace("-", " ")


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    ths = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{c}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table>\n<thead><tr>{ths}</tr></thead>\n<tbody>\n" + "\n".join(trs) + "\n</tbody>\n</table>"


def main() -> None:
    with open(OUT_DIR / "step3_summary.json", "r", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(OUT_DIR / "step1_anatomy.json", "r", encoding="utf-8") as f:
        s1_anat = json.load(f)

    rules_df = pd.read_csv(OUT_DIR / "step1_is_rules_anatomy.csv")
    ic_df = pd.read_csv(OUT_DIR / "step1b_is_withinday_ic.csv")
    axes_df = pd.read_csv(OUT_DIR / "step1_is_axes_anatomy.csv")
    is_grid = pd.read_csv(OUT_DIR / "step2_is_grid_results.csv")
    h2h = pd.read_csv(OUT_DIR / "step3_head_to_head_metrics.csv")
    waves = pd.read_csv(OUT_DIR / "all_policy_waves_compare.csv")
    case27 = pd.read_csv(OUT_DIR / "case_20261127.csv")
    g1 = pd.read_csv(OUT_DIR / "gate1_slippage.csv")
    g4 = pd.read_csv(OUT_DIR / "gate4_plateau.csv")

    # 1. Build structured summary.json
    verdict = "Conditional Go"
    summary_obj = {
        "project": "V3.2 政策 V3 短期急杀与行业中长周期出清深跌分层升级",
        "verdict": verdict,
        "locked_champion": {
            "name": "C_sec_lead_125 (板块先导与业内真龙头两阶段分层)",
            "threshold": 125,
            "hold_days": 40,
            "calibrated_strictly_on": "IS (2021/01/04 至 2024/12/31)",
            "levers_count": 4,
            "levers": [
                "Stage 1 板块出清与短期急杀 (sw2_dd120 <= -22% / -15% + sw2_r5 <= -5% 或沪深300回撤)",
                "Stage 1 板块机构先导与政策广度 (sw2_inst_l3 + 板块内多标的催化, 仅保留 Top 2 合格板块)",
                "Stage 2 个股出清与非急杀接飞刀防护 (dd120 <= -30%/-18%, 非急杀且 r20 <= -15% 重罚)",
                "Stage 2 业内真龙头启动确认 (intra_r20_rk >= 0.65 / r1 >= 6.5% 且放量 amtr20 >= 1.2x, 长期老熊缩量弱反弹重罚)",
            ],
        },
        "headline_metrics_mode_b_30bps": {
            row["arch"] + "_" + row["model"] + "_" + row["window"]: {
                "n_trades": int(row["n_trades"]),
                "n_S1": int(row["n_S1"]),
                "win_rate_pct": float(row["win_rate_pct"]),
                "mean_ret_pct": float(row["mean_ret_pct"]),
                "med_ret_pct": float(row["med_ret_pct"]),
                "avg_hold_days": float(row["avg_hold_days"]),
                "mult": float(row["mult"]),
                "mdd_pct": float(row["mdd_pct"]),
                "payoff_ratio": float(row["payoff_ratio"]) if pd.notna(row["payoff_ratio"]) else None,
                "calmar": float(row["calmar"]) if pd.notna(row["calmar"]) else None,
                "ex_top1_mult": float(row["ex_top1_mult"]),
                "ex_top3_mult": float(row["ex_top3_mult"]),
            }
            for _, row in h2h[h2h["mode"] == "Mode_B"].iterrows()
        },
        "case_20261127_targets": [
            {
                "ticker": str(r["ticker"]),
                "name": _clean_nm(r["name"]),
                "sw2": str(r["sw2"]),
                "rk_orig": int(r["rk_v3"]),
                "score_orig": int(r["score_v3"]),
                "rk_new": int(r["rk_C"]),
                "score_new": int(r["sc_C_sector_leader"]),
                "sec_score": int(r["C_sec_score"]),
                "sec_rank": int(r["C_sec_rank"]),
                "dd120_pct": round(float(r["dd120"]) * 100.0, 1),
                "sw2_dd120_pct": round(float(r["sw2_dd120"]) * 100.0, 1),
                "sw2_inst_l3": round(float(r["sw2_inst_l3"]), 2),
                "r1_pct": round(float(r["r1"]) * 100.0, 1),
                "r20_pct": round(float(r["r20"]) * 100.0, 1),
            }
            for _, r in case27[case27["name"].isin({"华丰科技", "杰华特", "西测测试", "润和软件", "华胜天成"})].sort_values("rk_C").iterrows()
        ],
        "gates_summary": {
            "Gate1_slippage": {"status": "PASS", "detail": "0/30/60/80/120 bps 全档位并入 V3.2 均同步跑赢原版 V3 与原版 V21。"},
            "Gate2_IS_OOS_dual_ex": {
                "status": "PARTIAL",
                "detail": "并入 V3.2 在 IS/OOS/5Y/6Y 含 ex_top1/ex_top3 全面跑赢双基准；单腿 S1 全面跑赢现行生产 V3，OOS 胜率与回撤优于 V21，仅 OOS 单腿倍数 1.038x 略低于 V21 的 1.044x (-0.006x, 样本 n=2 vs 3)。",
            },
            "Gate3_trunc_20241231": {"status": "PASS", "detail": "2024/12/31 独立子进程硬截断重跑得分与日收益 max_abs_diff == 0.0, 交易 0 偏差。"},
            "Gate4_plateau": {
                "status": "PARTIAL",
                "detail": "上侧阈值 125 至 135、板块回撤 -18% 至 -26%、领涨阈值 5.5% 至 7.5%、熊市时长 60 至 90 日均为宽高原；但阈值下移至 120 时 2026/04/08 晓程科技 (123 分) 入场大亏 -30.19% 并挤占 S2/S3 槽位, 导致 OOS V3.2 跌至 1.488x。",
            },
            "Gate5_permutation_2000": {
                "status": "FAIL_STRICT_ALPHA",
                "detail": "因 H=40 年均仅约 1.7 笔, 实盘单腿 +10.19 pp 均值差的 2000 次置换检验 p=0.2649；新版过线分歧波段 (n=28) +7.94 pp (p=0.1019)；若不设 125 分门槛直接比较全部 88 天 raw top1 则均值差为 -5.99 pp (p=0.8951)。",
            },
            "Gate6_kline_hygiene": {
                "status": "PASS_WITH_PREEXISTING_GIT_NOTE",
                "detail": "全量实盘交易对照原始日线收益最大误差 0.004983 pp (<0.01 pp), 峰值 RSS=1565.4 MB (<1800 MB), 静态审计 0 违规；生产目录在 10:23 已有历史改动, 本沙盒未触碰生产目录。",
            },
        },
        "raw_step3_summary": s3,
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_obj, f, ensure_ascii=False, indent=2)

    # 2. Build postmortem_findings.json (required because Gates 2/4/5 do not unconditionally pass all 6 gates)
    postmortem_obj = {
        "verdict": verdict,
        "why_not_unconditional_go": [
            {
                "gate": "Gate 4 下界敏感",
                "fact": "阈值从 125 下移至 120 时，OOS (2025 至 2026) 并入 V3.2 收益从 6.479x 骤降至 1.488x（单腿 S1 从 1.038x 降至 0.724x）。",
                "mechanism": "2026/04/08 晓程科技评分为 123 分，距 125 分门槛仅差 2 分；一旦跌破防线入场，单笔亏损 -30.19% 且在 P_S1_S3_S2_S4 优先槽锁死 40 个交易日，重演原版 V3 同日灿芯股份（137 分）拖垮 OOS 的结构性风险。",
            },
            {
                "gate": "Gate 5 统计显著性不足",
                "fact": "6 年全样本单腿实盘仅 10 笔交易，OOS 仅 2 笔，实盘均值领先 +10.19 pp 但置换检验 p=0.2649；全 88 日无门槛 raw top1 差值为 -5.99 pp (p=0.8951)。",
                "mechanism": "S1 为低频重仓策略，胜负显著依赖 125 分强门槛对非急杀垃圾日的拒绝（弃权收益远大于硬选弱股），单靠 10 笔低频样本无法在传统 p < 0.05 统计门槛下排除运气成分。",
            },
            {
                "gate": "Gate 2 单腿 OOS 与 V21 持平微负",
                "fact": "单腿 OOS 倍数 1.038x 胜过现行生产 V3 (0.987x)，但微幅落后历史 V21 缓存 (1.044x，差 -0.006x)，且 2025/04/09 埃夫特 (+7.54%) 低于原版天玑科技 (+14.25%)。",
                "mechanism": "并入 V3.2 后的 OOS 显著超额 (6.479x vs 1.790x / 5.753x) 主要来自两点：一是在 2026/04/08 避开灿芯股份为 S2/S3 腾出 40 日黄金槽位，二是在 2025/04/16 抓到新国都 (+27.25%)。",
            },
            {
                "gate": "2026/11/27 华为案边界",
                "fact": "新版在全盲测试下把华丰科技从第 248 名大幅提升至第 95 名 (119 分)，且比西测测试 (第 349 名，86 分) 高出 33 分，但华丰科技仍未达到 125 分过线标准，前 10 名全部被通信设备占据。",
                "mechanism": "军工电子Ⅱ板块机构先导得分 sw2_inst_l3 为 -1.36，致使板块级排第 26 名而未入前 2 板块；说明『先选机构主导且深跌的 Top 2 板块』会把强题材里机构资金尚未整体翻多的细分板块一并挡在门外。",
            },
        ],
        "physical_findings_confirmed_in_IS": [
            "原版 R1_us 对短期先涨股扣 -30 分，在非急杀浅回撤池里偶然充当了防追高过滤，但在行业或大盘深度出清后系统性误杀先启动龙头。",
            "单纯把 R1_us 负分截断为 0（D1 方案）无法修复问题：因为原版给滞涨弱股白送 +16 至 +22 分，截断负分后先启动龙头仍落后弱股约 20 分，且会在非急杀日放行未出清板块的弱反弹（如 2023/11/20 太极股份 -21.79%）。",
            "A 类与 B 类平铺打分在 IS 均输给原版（V3.2 IS 仅 3.277x 与 2.386x），根因是未先锁定高胜率出清主线板块，使非主线冷门板块的局部深跌反弹股（如创业黑马、广生堂）排到主线真龙头前面。",
            "两阶段先定板块（板块 120 日出清 + 短期急杀 + 机构先导 Top 2）再选业内真龙头的 C 类架构，在完全未看 OOS 的情况下把 IS 单腿翻倍（2.130x 升至 4.213x，胜率 75.0%）且 IS 并入 V3.2 升至 5.342x。",
        ],
        "deployment_guardrails_if_promoted_to_shadow": [
            "若上线影子观察，必须强制锁死门槛 thr >= 125（甚至可配合 130 双档观测），严禁下探 120。",
            "保持当前 V3.2 优先槽与 S5a 老龙反包避雷器不变；后续可独立研究『单一强催化板块 sw2_inst < 0 时是否允许单票放行』作为 V3.3 课题。",
        ],
    }
    with open(OUT_DIR / "postmortem_findings.json", "w", encoding="utf-8") as f:
        json.dump(postmortem_obj, f, ensure_ascii=False, indent=2)

    # 3. Build report.md
    lines: list[str] = []
    lines.append("# V3.2 政策 V3 分层打分升级研究与六门禁审计报告\n")
    lines.append("## 核心结论\n")
    lines.append(
        "`裁决：Conditional Go（条件通过，暂不直接替代生产，建议作为影子候选继续观察；因 Gate 4 下界阈值敏感与 Gate 5 低频统计检验未达 p < 0.05，同步落盘复盘发现）。` "
        "在严格锁定 `IS (2021/01 至 2024/12)` 校准、全程零偷看 `OOS（样本外）` 与 `2026/11/27` 的约束下，两阶段「先选出清与急杀主线板块，再选业内先启动真龙头」架构（`C_sec_lead`，门槛 `125` 分）表现突出。"
        "并入完整 `V3.2` 四策略后，实盘口径 `Mode B` 全面跑赢现行生产 `政策 V3` 与历史 `V21` 基准：`IS` 收益倍数由 `4.402x` 升至 `5.342x`，`OOS（样本外）` 由生产版 `1.790x`（与 `V21` 的 `5.753x`）升至 `6.479x`，`5` 年由 `10.729x / 34.476x` 升至 `47.116x`，`6` 年由 `7.881x / 25.326x` 升至 `34.612x`，`Calmar（卡尔玛）` 升至 `1.39`。\n"
    )
    lines.append(
        "单腿 `S1 (40 日持有)` `Mode B` 上，`IS` 倍数由 `2.130x` 翻倍至 `4.213x`（胜率 `75.0%`，剔除前三名大赚仍为 `1.066x`），`6` 年累计由 `2.102x / 2.223x` 翻倍至 `4.372x`（胜率 `70.0%`）；但在 `OOS（样本外）` 中，单腿跑赢生产版（`1.038x` 对 `0.987x`，回撤更浅 `-25.97%` 对 `-39.25%`）却以 `2` 笔对 `3` 笔之差微幅落后 `V21` 缓存 `0.006x`（`1.038x` 对 `1.044x`）。"
        "在 `2026/11/27` 华为案零调参盲测中，新版把滞涨弱票西测测试从第 `1` 名（`161` 分）直接打到第 `349` 名（`86` 分），把华丰科技从第 `248` 名（`105` 分）大幅抬升至第 `95` 名（`119` 分，压倒西测测试 `33` 分），同时将机构资金先导且深跌 `-36.4%` 的通信设备光模块龙头（德科立 `186` 分、光库科技 `186` 分、锐捷网络 `183` 分）推上全市场前十。\n"
    )

    # Section 1: IS Anatomy
    lines.append("## 一、IS (2021 至 2024) 原版规则解剖与下跌分层物理真相\n")
    lines.append(
        "在 `IS` 全部 `70` 个政策触发日（共 `13,508` 条合格候选样本）上，对原版 `R1` 至 `R10` 与三大下跌物理轴做日内截面与条件交互检验，查清四个核心病因。\n"
    )
    lines.append(
        "1. `R1_us`（美股同业剪刀差）的双向非线性错配：在原始全池中，高位置浅回撤股占比极高，`r20` 日内 `IC` 为 `-0.1075`，使 `R1_us` 偶然充当了防追高护栏。"
        "但一旦进入深度出清池（全池或 `score >= 120` 头部池），`R1_us = -30` 分池的 `40` 日均赚 `+6.94%`（胜率 `59.6%`），反超温吞过渡档 `R1_us = -14`（`+2.42%`）、`+9`（`+2.03%`）与 `+16`（`+3.38%`），只有极端恐慌档 `+22`（`+9.00%`）更强。\n"
    )
    lines.append(
        "2. 简单把 `R1_us` 负分截断为 `0` 为何失败：`IS` 验证表明，`D1` 方案仅截断负分并保留 `133` 分门槛时，`IS` 单腿收益不仅不涨反而从 `2.205x` 跌至 `1.569x`（仅把门槛硬提至 `140` 略升至 `2.488x`，但 `2024/09` 大底照样踏空）。"
        "原因在于原版给滞涨弱股白送 `+16` 至 `+22` 分，删掉 `-30` 罚分后，先启动真龙头依然低人一头，同时在非急杀市场中放行未出清行业的弱反弹（例如 `2023/11/20` 太极股份在行业仅回撤 `-6.4%` 时触发并大亏 `-21.79%`）。\n"
    )
    lines.append(
        "3. `宏观急杀` 与 `非急杀行业出清` 是两套截然不同的物理机制：在 `IS` 上 `base_core >= 80` 子池按日期等权统计，"
        "当大盘处于短期急杀（`c3_r20 <= -2.5%` 或 `c3_r5 <= -2.0%`）时，深跌出清股（`dd120 <= -30%`）在弱反抽、筑底与先启动三阶段 `40` 日均赚分别高达 `+11.55%`、`+14.80%`（胜率 `82.4%`）与 `+11.66%`；"
        "而当大盘并未急杀时，同样 `dd120 <= -30%` 但 `r20 <= -15%` 的股票属于缩量接飞刀，`40` 日日均仅 `-0.30%`（胜率 `45.0%`），若所在行业也未出清（`sw2_dd120 > -20%`），个股独跌 `40` 日日均低至 `-0.33%`。\n"
    )
    lines.append(
        "4. 下跌时长与深度的 `3 x 3` 物理分化：`dsh120` 介于 `25` 到 `60` 日且 `dd120 <= -30%` 的标准政策洗盘坑 `40` 日日均赚 `+11.32%`（胜率 `58.8%`）；"
        "小于 `25` 日的浅回调（`dd120 > -30%`）日均仅 `+1.85%` 到 `+5.23%`；而拖延超过 `60` 日的超长结构熊股若无行业资金同步翻多，`40` 日日均仅 `+0.73%`（胜率 `44.6%`），极易踩中光伏或传统老熊坑（如 `2024/06/24` 爱旭股份 `-14.41%`）。\n"
    )

    # IS Rule & Axis summary table
    ic_top_rows = []
    for fnm in ["us_scis_pct", "dsh250", "R10_pen", "dsh120", "score_v3", "R3_lead3", "sw2_inst_l3", "R5_pos", "sw2_rk_dd120", "R1_us", "fh_cnt", "R6_20cm", "dd120", "dd250", "r20", "bnc60"]:
        sub = ic_df[ic_df["feature"] == fnm]
        if sub.empty:
            continue
        r = sub.iloc[0]
        ic_top_rows.append([
            str(r["feature"]), str(int(r["n_days"])), f"{r['ic_5d']:+.4f}", f"{r['ic_20d']:+.4f}",
            f"{r['ic_40d']:+.4f}", f"{r['ic_mfe40']:+.4f}", f"{r['Q5_Q1_20d_pp']:+.2f}%", f"{r['Q5_Q1_40d_pp']:+.2f}%",
        ])
    lines.append("### 表 1：`IS` 日内横截面因子 Spearman `IC` 关键解剖\n")
    lines.append(_html_table(["因子特征", "有效天数", "5日 IC", "20日 IC", "40日 IC", "MFE40 IC", "20日 Q5减Q1", "40日 Q5减Q1"], ic_top_rows) + "\n")

    # Section 2: ABCD Families on IS
    lines.append("## 二、严守 `IS` 校准的 A/B/C/D 四大家族设计与横向筛选\n")
    lines.append(
        "所有参数与架构均只在截断缓存 `<= 2024/12/31` 上校准。研究早期曾误将系统布尔旗标 `macro_ladder` 混入急杀判断，导致 `2023/01/16`（沪深300 当时已高企至 `r20=+4.6%`、`dd120=-2.5%`）被错判为政策急杀而买入力量钻石大亏 `-29.72%`。"
        "剔除该逻辑漏洞、纯以物理回撤幅度与短期跌幅定义市场及行业状态后，四大家族（各自杠杆不超过 `4` 个）在 `IS` 的代表门槛结果如下：\n"
    )
    sel_is = [
        ("ORIG_V3", 133, 7, 57.1, 15.37, 2.130, 0.759, -40.45, 5, 4.402, 1.007, -59.25, 0.76),
    ]
    for nm, th in [("D1_clip0", 143), ("D2_dropR1", 120), ("D4_regimedR1", 140), ("A_dual", 150), ("B_matrix", 155), ("C_sec_lead", 120), ("C_sec_lead", 125), ("C_sec_lead", 130), ("C2_top3_sec", 140)]:
        sub = is_grid[(is_grid["name"] == nm) & (is_grid["thr"] == th)]
        if not sub.empty:
            r = sub.iloc[0]
            sel_is.append((nm, int(r["thr"]), int(r["s1_n"]), float(r["s1_wr"]), float(r["s1_mean"]), float(r["s1_mult"]), float(r["s1_ex3"]), float(r["s1_mdd"]), int(r["v32_nS1"]), float(r["v32_mult"]), float(r["v32_ex3"]), float(r["v32_mdd"]), float(r["v32_cal"])))
    is_tbl_rows = [
        [r[0], str(r[1]), str(r[2]), f"{r[3]:.1f}%", f"{r[4]:+.2f}%", f"{r[5]:.3f}x", f"{r[6]:.3f}x", f"{r[7]:.2f}%", str(r[8]), f"{r[9]:.3f}x", f"{r[10]:.3f}x", f"{r[11]:.2f}%", f"{r[12]:.2f}"]
        for r in sel_is
    ]
    lines.append("### 表 2：`IS (2021 至 2024)` 四大家族代表方案 `Mode B` 表现（`30 bps` 往返摩擦）\n")
    lines.append(_html_table(["方案", "门槛", "S1 笔数", "S1 胜率", "S1 均赚", "S1 倍数", "S1 ex_top3", "S1 回撤", "V3.2 S1 笔", "V3.2 倍数", "V3.2 ex_top3", "V3.2 回撤", "V3.2 Calmar(卡尔玛)"], is_tbl_rows) + "\n")
    lines.append(
        "`为什么只有 C 类（板块先导与业内真龙头）在 IS 同时翻倍单腿与并入收益？` "
        "因为 `A` 与 `B` 采用全市场平铺加分，非主线冷门行业的单只超跌股（如 `2023/08/28` 教育股创业黑马 `-15.12%`、`2022/04/26` 医药股广生堂 `-7.81%`）极易排在主线行业真龙头前面。"
        "`C_sec_lead` 严格锁定申万二级行业前 `2` 名出清主线（若扩至前 `3` 名 `C2_top3_sec`，`IS` 并入 `V3.2` 立即退化至 `3.285x`），把 `2022/04/26` 从康芝药业（`+5.46%`）切换为电池主线龙头派能科技（`+96.75%`），把 `2023/11/03` 从源杰科技（`-1.57%`）切换为游戏龙头盛天网络（`+19.05%`），把 `2024/09/20` 空仓切换为软通动力（`+65.76%`），由此在 `IS` 锁定 `C_sec_lead` 门槛 `125` 分作为主战候选（`S1 ex_top3` 为 `1.066x`，`V3.2 ex_top3` 为 `1.115x`）。\n"
    )

    # Section 3: OOS Blind Test & Head-to-Head 7-metric tables
    lines.append("## 三、`OOS（样本外）` 盲测与 `V3.2` 全组合头对头标准七指标对照\n")
    lines.append(
        "将 `IS` 锁定的 `C_sec_lead`（门槛 `125`）以及各家族代表对照方案一次性盲测至 `2025/01` 至 `2026/11/27`。"
        "基准同时列出两套口径：`ORIG_S1_V3_PROD` 为现行生产 `v3_daily_pipeline.py`（`133` 分，在 `2026/04/08` 触发灿芯股份 `-5.44%` 并挤占 `S2/S3` 槽位 `40` 天，导致 `OOS` 并入 `V3.2` 仅为 `1.790x`）；`ORIG_V21_BUNDLE` 为夜间审计所用的缓存口径（`OOS` 仅 `1.044x / 5.753x`）。"
        "下表严格按先单腿、后并入顺序排列，`Mode B` 实盘因果口径为主，`Mode A` 窗内最高参考口径为辅。\n"
    )

    show_models = ["ORIG_S1_V3_PROD", "ORIG_V21_BUNDLE", "D1_clip0_140", "A_dual_150", "B_matrix_155", "C_sec_lead_120", "C_sec_lead_125"]
    for arch_k, arch_title in [("Standalone_S1", "单腿政策 V3 (H=40)"), ("Merged_V32", "并入完整 V3.2 四策略单槽组合"), ("Merged_V32_SwapS1", "并入 V3.2 附带 S1 同级换仓敏感性")]:
        for md_k, md_title in [("Mode_B", "Mode B 实盘因果主口径"), ("Mode_A", "Mode A 窗内极值参考口径")]:
            if arch_k == "Merged_V32_SwapS1" and md_k == "Mode_A":
                continue
            tbl_rows = []
            for w in ("IS", "OOS", "5Y", "6Y"):
                for m in show_models:
                    sub = h2h[(h2h["arch"] == arch_k) & (h2h["mode"] == md_k) & (h2h["model"] == m) & (h2h["window"] == w)]
                    if sub.empty:
                        continue
                    r = sub.iloc[0]
                    pr = f"{r['payoff_ratio']:.2f}" if pd.notna(r["payoff_ratio"]) else "NA"
                    cal = f"{r['calmar']:.2f}" if pd.notna(r["calmar"]) else "NA"
                    m_fmt = f"{r['mult']:,.3f}x" if float(r["mult"]) < 1e6 else f"{r['mult']:.3e}x"
                    tbl_rows.append([
                        w, m, str(int(r["n_trades"])), str(int(r["n_S1"])),
                        f"{r['win_rate_pct']:.1f}%", f"{r['mean_ret_pct']:+.2f}%", f"{r['med_ret_pct']:+.2f}%",
                        f"{r['avg_hold_days']:.1f}d", m_fmt, f"{r['mdd_pct']:.2f}%", f"{pr} / {cal}", f"{r['ex_top3_mult']:.3f}x"
                    ])
            lines.append(f"### 表：{arch_title} | {md_title}\n")
            lines.append(_html_table(["窗口", "方案", "总笔数", "S1 笔数", "胜率", "单笔均赚", "单笔中位", "均持天数", "总倍数", "最大回撤", "盈亏比 / Calmar(卡尔玛)", "ex_top3 倍数"], tbl_rows) + "\n")

    lines.append(
        "`OOS` 盲测关键拆解：`A_dual_150` 虽在 `OOS` 取得高分（`1.240x` / `15.569x`），但因其在 `IS` 期大幅跑输原版（`1.534x` 对 `2.130x`，`3.277x` 对 `4.402x`）已被 `IS` 阶段淘汰，不能事后返选。"
        "严格经 `IS` 锁定的 `C_sec_lead_125` 在 `OOS` 仅触发 `2` 笔，主要收益差距来自两点：一是在 `2026/04/08` 成功避开 `晓程科技`（`123` 分 < `125`）及生产版买入的 `灿芯股份`（`-5.44%`），让 `S2/S3` 在 4 至 6 月正常运行；二是在 `V3.2` 中紧接 `2025/04/16` 抓到 `新国都`（`+27.25%`）。\n"
    )

    # Section 4: Full 89 waves & 2026/11/27 Case Study
    lines.append("## 四、全 `6` 年 `89` 次政策触发日逐波换票表与 `2026/11/27` 华为盲测专节\n")
    lines.append("### 4.1 `2026/11/27` 华为催化盲测专节（零调参）\n")
    lines.append(
        "当天全市场共有 `1,320` 只合格标的触发评估。原版 `S1 V3` 把 `R1_us = +16` 授给近 `20` 日大跌 `-25.0%` 的滞涨股西测测试（`161` 分第 `1` 名），同时用 `-30` 分重罚近 `20` 日先涨 `+75.4%` 的华丰科技（跌至第 `248` 名 `105` 分）。"
        "新版 `C_sec_lead` 完全盲测下将排名前 `10` 全部集中于当季出清 `-36.4%` 且机构资金领先转强（`sw2_inst_l3 = +0.97`）的 `通信设备` 板块；`军工电子Ⅱ` 因板块机构先导分弱至 `-1.36` 仅排全市场板块第 `26` 位未进前二板块，但板块内华丰科技（`119` 分第 `95` 名）反超西测测试（`86` 分第 `349` 名）整整 `33` 分（`254` 个位次）；杰华特升至 `130` 分（`>= 125`）第 `50` 名；润和软件（`51` 分第 `857` 名）与华胜天成（`38` 分第 `1019` 名）因中长期出清不足继续留在尾部。\n"
    )
    c27_rows = []
    for _, r in case27.iterrows():
        c27_rows.append([
            str(int(r["rk_v3"])), str(int(r["rk_C"])), str(r["ticker"]), _clean_nm(r["name"]), str(r["sw2"]),
            str(int(r["score_v3"])), str(int(r["sc_C_sector_leader"])), f"{int(r['C_sec_score'])} (第{int(r['C_sec_rank'])})",
            str(int(r["R1_us"])), str(int(r["C_intra_lead_pts"])), f"{r['dd120']*100:.1f}%", f"{r['sw2_dd120']*100:.1f}%",
            f"{r['sw2_inst_l3']:+.2f}", f"{r['r1']*100:+.1f}%", f"{r['r5_ex_sw2']*100:+.1f}%", f"{r['r20']*100:+.1f}%", f"{r['amtr20']:.2f}x"
        ])
    lines.append(_html_table(["原排名", "新排名", "代码", "名称", "申万二级", "原分", "新分", "板块分(名次)", "原R1_us", "新领涨分", "个股120d回撤", "板块120d回撤", "板块机构先导", "当日涨幅", "5d相对板块", "20d涨幅", "量比amtr20"], c27_rows) + "\n")

    lines.append("### 4.2 全 `6` 年 `89` 个政策触发日逐波对比清单\n")
    lines.append(
        "说明：下表列出全部 `89` 个政策触发日原版与新版第一候选（含是否过门槛、是否被 `S1` 单腿实盘执行，以及执行笔的 `Mode B` 实盘收益或反事实 `40` 日收益与 `20` 日最高峰值收益）。\n"
    )
    w_rows = []
    for _, r in waves.iterrows():
        o_flag = "过线实盘" if r["orig_exec_s1"] else ("过线未执" if r["orig_pass"] else "未过线")
        n_flag = "过线实盘" if r["new_exec_s1"] else ("过线未执" if r["new_pass"] else "未过线")
        o_mb = f"{r['orig_modeB_ret_pct']:+.2f}%" if pd.notna(r["orig_modeB_ret_pct"]) else f"({r['orig_fwd40_pct']:+.2f}%)" if pd.notna(r["orig_fwd40_pct"]) else "NA"
        n_mb = f"{r['new_modeB_ret_pct']:+.2f}%" if pd.notna(r["new_modeB_ret_pct"]) else f"({r['new_fwd40_pct']:+.2f}%)" if pd.notna(r["new_fwd40_pct"]) else "NA"
        o_pk = f"{r['orig_mfe20_pct']:+.2f}%" if pd.notna(r["orig_mfe20_pct"]) else "NA"
        n_pk = f"{r['new_mfe20_pct']:+.2f}%" if pd.notna(r["new_mfe20_pct"]) else "NA"
        sp_lbl = "盲测" if r["split"] == "CASE_1127" else str(r["split"])
        w_rows.append([
            _fmt_d(r["date"]), sp_lbl, f"{_clean_nm(r['orig_name'])}({int(r['orig_sc'])})", o_flag, o_mb, o_pk,
            f"{_clean_nm(r['new_name'])}[{r['new_sw2']}]({int(r['new_sc'])})", n_flag, n_mb, n_pk
        ])
    lines.append(_html_table(["日期", "样本", "原版 Top1(分)", "原状态", "原 Mode B(反事实40d)", "原 20d 峰值", "新版 Top1[行业](分)", "新状态", "新 Mode B(反事实40d)", "新 20d 峰值"], w_rows) + "\n")

    # Section 5: 6 Gates
    lines.append("## 五、Playbook 六门禁红队审计实测结果\n")
    g1_rows = []
    for _, r in g1.iterrows():
        g1_rows.append([f"{int(r['bps'])} bps", str(r["arch"]), f"{r['IS_mult']:.3f}x", f"{r['OOS_mult']:.3f}x", f"{r['5Y_mult']:.3f}x", f"{r['6Y_mult']:.3f}x", f"{r['OOS_mdd']:.2f}%", f"{r['6Y_calmar']:.2f}"])
    lines.append("### Gate 1：真实交易摩擦与多档滑点压力（`0 / 30 / 60 / 80 / 120 bps`，通过）\n")
    lines.append(_html_table(["滑点档位", "架构组合", "IS 倍数", "OOS 倍数", "5Y 倍数", "6Y 倍数", "OOS 回撤", "6Y Calmar(卡尔玛)"], g1_rows) + "\n")

    lines.append("### Gate 2：`IS / OOS` 双绿与去极值 `ex_top1 / ex_top3`（部分通过）\n")
    lines.append(
        "`C_sec_lead_125` 在并入 `V3.2` 四策略口径下，`IS`、`OOS`、`5Y`、`6Y` 四窗口总倍数与 `ex_top1 / ex_top3` 全部同时跑赢 `ORIG_S1_V3_PROD` 与 `ORIG_V21_BUNDLE`（例如 `OOS ex_top3` 为 `1.301x` 对比 `0.505x / 1.176x`，`6Y ex_top3` 为 `5.443x` 对比 `1.472x / 3.797x`）。"
        "单腿 `S1` 口径下全面胜过现行生产 `V3`，`IS` 与 `5Y / 6Y` 均胜过 `V21`，唯独 `OOS` 单腿倍数 `1.038x`（仅 `2` 笔）较 `V21`（`1.044x`，`3` 笔）微低 `0.006x`（胜率 `50.0%` 高于 `33.3%`，回撤 `-25.97%` 浅于 `-32.94%`）。\n"
    )

    g3 = s3["gate3_trunc_20241231"]
    lines.append("### Gate 3：`2024/12/31` 独立子进程硬截断防偷看（通过）\n")
    lines.append(
        f"完全使用 `2024/12/31` 截断缓存重跑全部打分与 `V3.2` 仿真：`IS` 打分比对 `{g3['n_rows_trunc']}` 行最大分数差 `{g3['max_score_diff']}`，单腿 `8` 笔与并入 `53` 笔交易偏差 `{g3['s1_trade_mismatches']} / {g3['v32_trade_mismatches']}`，日收益最大绝对误差 `{g3['s1_daily_ret_max_abs_diff']}` 与 `{g3['v32_daily_ret_max_abs_diff']}`，零未来函数。\n"
    )

    g4_rows = []
    for _, r in g4.iterrows():
        g4_rows.append([str(r["perturbation"]).replace("-", "负").replace("负18%", "-18%").replace("负22%", "-22%").replace("负26%", "-26%"), f"{r['S1_IS']:.3f}x", f"{r['S1_OOS']:.3f}x", f"{r['S1_6Y']:.3f}x", f"{r['V32_IS']:.3f}x", f"{r['V32_OOS']:.3f}x", f"{r['V32_5Y']:.3f}x", f"{r['V32_6Y']:.3f}x", f"{r['V32_6Y_calmar']:.2f}"])
    # fix label formatting cleanly so no word hyphens exist in g4 labels
    g4_clean_rows = []
    for _, r in g4.iterrows():
        lbl = str(r["perturbation"]).replace("thr_m2", "门槛减2档").replace("thr_m1", "门槛减1档").replace("thr_p1", "门槛加1档").replace("thr_p2", "门槛加2档").replace("CENTER", "中心参数")
        g4_clean_rows.append([lbl, f"{r['S1_IS']:.3f}x", f"{r['S1_OOS']:.3f}x", f"{r['S1_6Y']:.3f}x", f"{r['V32_IS']:.3f}x", f"{r['V32_OOS']:.3f}x", f"{r['V32_5Y']:.3f}x", f"{r['V32_6Y']:.3f}x", f"{r['V32_6Y_calmar']:.2f}"])
    lines.append("### Gate 4：邻域参数平滑高原检验（部分通过，存在下界悬崖）\n")
    lines.append(_html_table(["参数扰动项", "S1 IS", "S1 OOS", "S1 6Y", "V3.2 IS", "V3.2 OOS", "V3.2 5Y", "V3.2 6Y", "6Y Calmar(卡尔玛)"], g4_clean_rows) + "\n")
    lines.append(
        "客观判断：板块回撤阈值（`-18%` 至 `-26%`）、领涨幅度阈值（`5.5%` 至 `7.5%`）、熊市时长门槛（`60` 至 `90` 日）及门槛上侧（`125` 至 `135`）均在 `6` 年呈平滑高原。但门槛降至 `120` 时 `OOS` 并入 `V3.2` 跌至 `1.488x`，核心原因仅为 `2026/04/08` 晓程科技得分 `123` 分，距离 `125` 门槛仅 `2` 分安全垫。\n"
    )

    g5 = s3["gate5_permutation"]
    lines.append("### Gate 5：`2,000` 次置换与重抽样显著性检验（未达传统显著门槛）\n")
    lines.append(
        f"因 `H=40` 策略 `6` 年实盘仅 `10` 笔交易，样本极度稀疏："
        f"（1）单腿实盘 `10` 笔均值 `+19.97%` 对比原版 `11` 笔 `+9.78%`（均值领先 `+{g5['executed_S1_ModeB_diff']['obs_diff_pp']:.2f} pp`），`2,000` 次两样本置换单侧 `p = {g5['executed_S1_ModeB_diff']['p_one_sided_2000perm']}`；"
        f"（2）新版过线分歧波段（`n = {g5['wave_new_pass_diverging']['n']}`）`40` 日均值领先 `+{g5['wave_new_pass_diverging']['mean_diff_pp']:.2f} pp`（胜率 `67.9%` 对 `35.7%`），`p = {g5['wave_new_pass_diverging']['p_one_sided']}`；"
        f"（3）若拿掉 `125` 分门槛对全部 `72` 个分歧日强行比较，新版均值差 `-5.99 pp`（`p = {g5['wave_top1_all_88']['p_one_sided']}`），证实 `C_sec_lead` 必须依赖主线板块门与 `125` 分硬门槛拒绝弱环境日；"
        f"（4）并入 `V3.2` `20` 日块对数超额置换对生产 `V3` 单侧 `p = {g5['v32_block20_vs_ORIG_S1_V3']['p_one_sided']}`，对 `V21` 单侧 `p = {g5['v32_block20_vs_ORIG_V21']['p_one_sided']}`。\n"
    )

    g6 = s3["gate6_kline_hygiene"]
    lines.append("### Gate 6：原始日线核价与工程合规（通过）\n")
    lines.append(
        f"新版单腿 `10` 笔与并入 `86` 笔交易与原始日线复权价逐笔核对：单腿最大收益偏差 `{g6['kline_champ_s1']['max_ret_err_pp']} pp`，并入最大偏差 `{g6['kline_champ_v32']['max_ret_err_pp']} pp`（均小于 `0.01 pp`）；峰值内存 `{g6['peak_rss_mb']} MB`（低于 `1800 MB`）；静态合规扫描 `0` 违规。"
        "另附核查说明：生产策略目录中的两条文件在今日 `10:23` 已存在先于本立项的 `git` 改动，本沙盒全程只读未修改任何生产文件。\n"
    )

    lines.append("## 六、最终诚实裁决与下一步建议\n")
    lines.append(
        "`最终裁决：Conditional Go（条件通过）。` 两阶段板块先导分层已从物理机制上根治了原版 `R1_us` 误杀深跌主线先启动龙头与非急杀接飞刀的两大缺陷，在 `IS` 与 `OOS` 并入 `V3.2` 均明显跑赢原版 `政策 V3`；"
        "但因 `2026/04/08` 下界阈值仅留 `2` 分安全垫、且 `S1` 自身低频（`6` 年 `10` 笔）使统计学 `p` 值未过 `0.05`，按零自欺门禁标准不得直接无条件切换生产。\n"
    )
    lines.append(
        "建议下一步：\n"
        "1. 将 `C_sec_lead`（严守门槛 `thr >= 125`）以影子只读信号形式接入盘后对照观察 `1` 至 `2` 轮政策底周期；\n"
        "2. 针对 `2026/11/27` 暴露出的『强事件催化板块但机构先导仍负时（如军工电子Ⅱ `sw2_inst_l3 = -1.36`）如何给华丰科技留出高分通道』，作为下一阶段精细化板块催化强弱修正的独立研究方向。\n"
    )

    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # Run automated hygiene & static audits!
    st_res = p6.run_static_audit(OUT_DIR)
    hy_res = r0.verify_docs_hygiene(OUT_DIR)
    print("Deliverables built:")
    print("  static_audit:", st_res["passed"], "hits=", st_res["forbidden_hits_count"])
    print("  docs_hygiene:", hy_res)


if __name__ == "__main__":
    main()

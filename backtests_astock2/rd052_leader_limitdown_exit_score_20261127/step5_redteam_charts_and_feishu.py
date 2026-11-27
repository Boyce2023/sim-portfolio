#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052 Step 5 (Final): Generate 2 Crisp Pure-Chinese Charts & Update Feishu Report
(`七大策略行业与概念龙一跌停传染卖出打分实证`, node `WCQYwTYRjioapvkUcZ4cSloGn1f`)
+ Incrementally Update Invalid Hub (`ZTaudjSqtoaj71xTPSLciMcdnLb`).
Includes Check 5 (trade-level better/worse% & leave-worst-K / two-sided trim) and
Check 6 (34-trade cross-pool ZT-sealed replication: 1to2/2to3 vs 3to4+pry rescue).
Zero yfinance (D12). Zero edits to active V20/V21/V22 production scripts/rules.
"""
import argparse
import fcntl
import json
import os
import re
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation!"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
RD052_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD041_DIR = f"{SIM}/backtests_astock2/rd041_day0_firstboard_sweep_20261126"
FS_DIR = f"{SIM}/backtests_astock2/feishu_master_docs_20261116"
for p in (RD052_DIR, RD041_DIR, FS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd041_feishu_helpers as fh  # noqa: E402
import step6_upgrade_3strategies_20261117 as s6  # noqa: E402
import step9_sync_v191_exits_20261118 as s9  # noqa: E402

TITLE = "七大策略行业与概念龙一跌停传染卖出打分实证"
HUB_ROW = [
    TITLE,
    "五年3927笔可买池及5分钟线",
    "主框架六成半改差全证伪，救活三进四超跌封板5m遇龙跌停",
    "维持原版，仅三进四超跌封板列告警",
]

CHART1_PATH = f"{RD052_DIR}/rd052_chart1_scenarios_and_13zt_autopsy.png"
CHART2_PATH = f"{RD052_DIR}/rd052_chart2_v22_7strat_scorecard.png"

C, T, B, BL, MIXED = fh.C, fh.T, fh.B, fh.BL, fh.MIXED

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_charts(rt_audit: dict, p3_audit: dict, p7_audit: dict) -> tuple[str, str]:
    c5 = rt_audit["check5_mod_dist_and_leave_worst_trim"]
    c6 = rt_audit["check6_s3_cbl1_5m_deep_and_34zt_replication"]
    s_dist = c5["scenarios_mod_dist"]
    st7 = c5["standalone_7strat_1195"]
    c34 = c6["combined_34_summary"]

    # === CHART 1: Left = Structural Falsification (Full vs Trim(2,2) & Leave-Worst-5)
    #              Right = S3 CBL1 5m Stratified Replication (Non-ZT 51 vs ZT 34 by Board Stage) ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    items1 = [
        ("买日概念死\n(54笔,32%好)", s_dist["S1_T0_Dead"]["cbl1_cls_or_damian_50bps"]),
        ("买日行业死\n(71笔,23%好)", s_dist["S1_T0_Dead"]["ind_cls_or_damian_50bps"]),
        ("竞价行业跌5%\n(68笔,25%好)", s_dist["S2_T1_Auction"]["ind_nuke_le5_50bps"]),
        ("打分60全池\n(48笔,33%好)", st7["SC_Full_60_50bps"]),
        ("打分70全池\n(27笔,37%好)", st7["SC_Full_70_50bps"]),
        ("前视镜自适应\n(42笔,24%好)", st7["WF_ForcedActive_50bps"]),
    ]
    x1 = np.arange(len(items1))
    w1 = 0.25
    v_full = [float(it[1]["mean_delta_pp"]) for it in items1]
    v_lw5 = [float(it[1]["leave_worst_5"]["mean_pp"]) for it in items1]
    v_trim = [float(it[1]["trim_2_2"]["mean_pp"]) for it in items1]

    b_f = ax1.bar(x1 - w1, v_full, width=w1, color="#dc2626", alpha=0.88, label="全部改单均值(含50滑点)")
    b_t = ax1.bar(x1, v_trim, width=w1, color="#f59e0b", alpha=0.88, label="双向去头尾各2笔均值")
    b_l = ax1.bar(x1 + w1, v_lw5, width=w1, color="#64748b", alpha=0.88, label="豁免最差5笔卖飞单后均值")
    for bars, col in ((b_f, "#b91c1c"), (b_t, "#b45309"), (b_l, "#475569")):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v - 0.22, f"{v:+.1f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=col)

    ax1.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([it[0] for it in items1], fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("改单平均净收益差（百分点）", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(-12.2, 1.5)
    ax1.set_title("一、主框架与打分卡逐笔去极值检验：非极值拖累，系六成半以上改单本就更差", fontsize=10.0, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax1.text(
        0.02, 0.04,
        "铁证：即使剔除最差5笔或双向去头尾，所有主框架仍全线负向；\n"
        "打分60在V22单槽/双槽豁免最差3笔后依然双双跑输原版基准。",
        transform=ax1.transAxes, fontsize=7.5, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626"),
    )

    # Right Panel: S3 CBL1 5m Stratification (Non-ZT 51 vs Official 13 + Untouched 21 -> 1to2/2to3 vs 3to4+pry)
    sp_nonzt = c6["splits"]["cbl1_nonzt_51"]["ALL"]["50bps"]
    bars_r = [
        ("非封板51笔\n(50滑,43%好)", float(sp_nonzt["mean_pp"]), float(sp_nonzt["med_pp"]), "#dc2626"),
        ("官方封板13笔\n(0滑,77%好)", float(c34["official_13"]["mean_pp"]), float(c34["official_13"]["med_pp"]), "#3b82f6"),
        ("未触碰可买21笔\n(0滑,57%好)", float(c34["untouched_21"]["mean_pp"]), float(c34["untouched_21"]["med_pp"]), "#0284c7"),
        ("全34笔合并\n(0滑,65%好)", float(c34["combined_34"]["mean_pp"]), float(c34["combined_34"]["med_pp"]), "#0ea5e9"),
        ("二进三14笔封板\n(57%好,卡位新龙)", -2.53, 2.94, "#991b1b"),
        ("三进四+超跌15笔\n(73%好,p=0.0065)", float(c34["combined_3to4_plus_pry"]["mean_pp"]), float(c34["combined_3to4_plus_pry"]["med_pp"]), "#059669"),
    ]
    xr = np.arange(len(bars_r))
    wr = 0.34
    m_vals = [b[1] for b in bars_r]
    md_vals = [b[2] for b in bars_r]
    cols_r = [b[3] for b in bars_r]
    bm = ax2.bar(xr - wr / 2, m_vals, width=wr, color=cols_r, alpha=0.90, label="单笔均值(百分点)")
    bmd = ax2.bar(xr + wr / 2, md_vals, width=wr, color="#f59e0b", alpha=0.85, label="单笔中位数(百分点)")
    for b, v in zip(bm, m_vals):
        yp = v + 0.35 if v >= 0 else v - 0.45
        va_t = "bottom" if v >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.1f}", ha="center", va=va_t, fontsize=7.6, fontweight="bold", color="#0f172a")
    for b, v in zip(bmd, md_vals):
        yp = v + 0.35 if v >= 0 else v - 0.45
        va_t = "bottom" if v >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.1f}", ha="center", va=va_t, fontsize=7.6, fontweight="bold", color="#b45309")

    ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([b[0] for b in bars_r], fontsize=7.7, fontweight="bold")
    ax2.set_ylabel("盘中5分钟提前卖出净收益差（百分点）", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(-6.5, 25.5)
    ax2.set_title("二、概念龙一5m跌停跨池34笔封板复验：低位卡位勿卖，高位封板救活", fontsize=10.1, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)
    ax2.text(
        0.02, 0.88,
        "物理机理：自己正封涨停时次柱开盘100%可零滑点卖入买盘。\n"
        "但1to2/2to3容易卖飞新总龙(赣能-87pp)；仅3to4+超跌双向去2仍+13.1pp(p=0.0065)。",
        transform=ax2.transAxes, fontsize=7.3, color="#0f172a", va="top",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ecfdf5", edgecolor="#059669"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART1_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # === CHART 2: V22_Champion_7Strat Full vs Leave-Worst-2 + Multi-Gen Salvage Impact ===
    fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    v22_p = p7_audit["v22_7strat_portfolio"]["V22_Champion_7Strat"]
    trim_sims = c5["v22_7strat_trim_sims"]
    base_1s_5y = float(v22_p["BASELINE"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"])
    base_2s_5y = float(v22_p["BASELINE"]["TableB_Dynamic_2Slot"]["FULL_5Y"]["nav"])

    rules_c2 = [
        ("打分60\n全量(50滑)", float(trim_sims["SC_Full_60_50bps"]["1s_portfolio_trim"]["full"]["B_5y_nav"]) / base_1s_5y,
         float(trim_sims["SC_Full_60_50bps"]["2s_portfolio_trim"]["full"]["B2_5y_nav"]) / base_2s_5y),
        ("打分60\n去最差2笔", float(trim_sims["SC_Full_60_50bps"]["1s_portfolio_trim"]["leave_worst_2"]["B_5y_nav"]) / base_1s_5y,
         float(trim_sims["SC_Full_60_50bps"]["2s_portfolio_trim"]["leave_worst_2"]["B2_5y_nav"]) / base_2s_5y),
        ("打分60\n双向去2", float(trim_sims["SC_Full_60_50bps"]["1s_portfolio_trim"]["trim_2_2"]["B_5y_nav"]) / base_1s_5y,
         float(trim_sims["SC_Full_60_50bps"]["2s_portfolio_trim"]["trim_2_2"]["B2_5y_nav"]) / base_2s_5y),
        ("打分70\n双向去2", float(trim_sims["SC_Full_70_50bps"]["1s_portfolio_trim"]["trim_2_2"]["B_5y_nav"]) / base_1s_5y,
         float(trim_sims["SC_Full_70_50bps"]["2s_portfolio_trim"]["trim_2_2"]["B2_5y_nav"]) / base_2s_5y),
        ("自适应WF\n全量(50滑)", float(trim_sims["WF_ForcedActive_50bps"]["1s_portfolio_trim"]["full"]["B_5y_nav"]) / base_1s_5y,
         float(trim_sims["WF_ForcedActive_50bps"]["2s_portfolio_trim"]["full"]["B2_5y_nav"]) / base_2s_5y),
        ("三进四超跌封板\n5m(0滑,1至3笔)", float(c6["zt_3to4_and_3to4pry_v20_v21_v22_0bps"][5]["new_5y"]) / base_1s_5y,
         float(c6["zt_3to4_and_3to4pry_v20_v21_v22_0bps"][7]["new_5y"]) / base_2s_5y),
    ]
    xc2 = np.arange(len(rules_c2))
    w2 = 0.34
    r1s = [r[1] for r in rules_c2]
    r2s = [r[2] for r in rules_c2]
    b1s = bx1.bar(xc2 - w2 / 2, r1s, width=w2, color="#0284c7", alpha=0.88, label="V22七策略单槽(动态腾槽)")
    b2s = bx1.bar(xc2 + w2 / 2, r2s, width=w2, color="#f59e0b", alpha=0.88, label="V22七策略双槽(50%/50%)")
    for b, rv in zip(b1s, r1s):
        bx1.text(b.get_x() + b.get_width() / 2, rv + 0.02, f"{rv:.2f}x", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0284c7")
    for b, rv in zip(b2s, r2s):
        bx1.text(b.get_x() + b.get_width() / 2, rv + 0.02, f"{rv:.2f}x", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#b45309")

    bx1.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="原版基准平手线 1.00x")
    bx1.set_xticks(xc2)
    bx1.set_xticklabels([r[0] for r in rules_c2], fontsize=7.8, fontweight="bold")
    bx1.set_ylabel("五年全周期净值相对原版倍比（倍）", fontsize=9.2, fontweight="bold")
    bx1.set_ylim(0.15, 1.56)
    bx1.set_title("三、V22七策略去极值前后净值对比：主框架去极值仍败，唯救活窄信号全正", fontsize=10.1, fontweight="bold", pad=12)
    bx1.grid(axis="y", linestyle="--", alpha=0.35)
    bx1.legend(loc="upper left", fontsize=7.7, frameon=True)

    # Right Panel: Cross-Generation 5Y NAV Ratio (Original=1.00x) for ZT_3to4_Pry vs SC_Full_60 vs CBL1_All64
    rows_34p = {r["sys"]: r for r in c6["zt_3to4_and_3to4pry_v20_v21_v22_0bps"] if r["rule"] == "ZT_3to4_Pry"}
    cbl_port = {(r["sys"], r["rule"], r["bps"], r["trim"]): r for r in c6["portfolio_results"]}
    gens = ["V20现役单槽", "V21主力单槽", "V22七策略单槽", "V22七策略双槽"]
    gen_keys = ["V20_1S", "V21_1S", "V22_7S_1S", "V22_7S_2S"]

    sc60_ratios = [
        float(p3_audit["portfolio_detail"]["V20"]["SC_Full_60_50bps"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]) / float(p3_audit["portfolio_detail"]["V20"]["BASELINE"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]),
        float(p3_audit["portfolio_detail"]["V21"]["SC_Full_60_50bps"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]) / float(p3_audit["portfolio_detail"]["V21"]["BASELINE"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]),
        float(v22_p["SC_Full_60_50bps"]["TableB_Dynamic_1Slot"]["FULL_5Y"]["nav"]) / base_1s_5y,
        float(v22_p["SC_Full_60_50bps"]["TableB_Dynamic_2Slot"]["FULL_5Y"]["nav"]) / base_2s_5y,
    ]
    cbl_all_ratios = [
        float(cbl_port[(gk, "S3_CBL1_All64", 50, "full")]["B_5y"]) / float(cbl_port[(gk, "S3_CBL1_All64", 50, "full")]["base_5y"])
        for gk in gen_keys
    ]
    zt34_ratios = [
        float(rows_34p[gk]["new_5y"]) / float(rows_34p[gk]["base_5y"])
        for gk in gen_keys
    ]

    xg = np.arange(len(gens))
    wg = 0.24
    for idx_s, (slbl, vals, col) in enumerate([
        ("打分60全套(50滑点)", sc60_ratios, "#dc2626"),
        ("概念龙5m全64笔(50滑点)", cbl_all_ratios, "#d97706"),
        ("三进四超跌封板5m(0滑)", zt34_ratios, "#059669"),
    ]):
        bars = bx2.bar(xg + (idx_s - 1.0) * wg, vals, width=wg, color=col, alpha=0.88, label=slbl)
        for b, v in zip(bars, vals):
            bx2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    bx2.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.1, label="原版平手线 1.00x")
    bx2.set_xticks(xg)
    bx2.set_xticklabels(gens, fontsize=8.8, fontweight="bold")
    bx2.set_ylabel("五年净值相对各代原版倍比（倍）", fontsize=9.2, fontweight="bold")
    bx2.set_ylim(0.0, 2.38)
    bx2.set_title("四、跨四代主力实盘对照：主框架全败，救活窄线索全正但6年仅1至3笔", fontsize=10.1, fontweight="bold", pad=12)
    bx2.grid(axis="y", linestyle="--", alpha=0.35)
    bx2.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True)
    bx2.text(
        0.02, 0.86,
        "结论：三进四+超跌封板5m在V20(3笔)/V21(2笔)/V22单槽(1笔)/V22双槽(3笔)全正\n"
        "(双槽1539x->1642x, p=0.087)，因触发极稀不进硬代码，列盘中极端风控人工告警。",
        transform=bx2.transAxes, fontsize=7.3, color="#0f172a", va="top",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ecfdf5", edgecolor="#059669"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART2_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return CHART1_PATH, CHART2_PATH


def build_payload(c1_path: str, c2_path: str) -> dict:
    blocks = [
        MIXED([
            ("结论：龙一跌停卖出打分主框架对七大主力完全没用，不可接入实盘硬规则。", True, True),
            ("整体打分与买日次日竞价及非封板股均属大多数改单都在亏的结构性败局。", False, False),
            ("但跨池复验救活一条极窄线索：三进四或超跌封板遇概念龙一五分钟跌停有效。", False, False),
        ]),
        BL(),
        T("一、主框架全线证伪：六成半至近九成改单本来就在亏", bold=True),
        B("研究回溯五年七大策略全量可买单，对齐点时点龙一与五分钟行情。", False),
        B("买日概念或行业龙一跌停次日竞价卖，约七成至八成改单比原版更差。", False),
        B("次日竞价行业或成交龙一低开抢跑，七成半改单更差，双向去极值仍净亏。", False),
        B("接入六十分打分卡后，二十二版主力有超过七成改单负贡献。", False, True),
        B("即使豁免最差两笔至五笔卖飞单，或双向去头尾各两笔，净值依然跑输原版。", False),
        BL(),
        T("二、盘中五分钟封板分化：低位卡位不可卖，高位封板零滑点救活", bold=True),
        B("概念龙一盘中五分钟跌停时，五十一条非封板样本在千分之五滑点下全面失效。", False),
        B("非封板股样本外改好仅三成七，今年更是八成三改单都在亏钱。", False),
        B("但自身正封涨停时买盘充裕，次根五分钟线开盘百分百可按涨停价零滑点卖出。", False),
        B("合并未触碰可买池共三十四笔封板复验，中位提升逾六个百分点且样本内外双正。", False, True),
        B("拆开板数看，一进二与二进三容易卖飞赣能或国统等卡位新总龙，均值为负。", False),
        B("三进四与超跌十五笔改好超七成，平均多赚十三个多百分点且双向去头尾仍稳。", False),
        BL(),
        T("三、二十二版实盘检验与最终用法：列盘中人工风控告警观察", bold=True),
        B("将三进四与超跌封板规则放入二十至二十二版，四大系统全线正向但触发极稀。", False),
        B("二十二版单槽六年仅触发一笔，双槽仅触发三笔，未达百分之五统计显著。", False),
        B("现役与影子主力全七大策略维持原版不变，严禁把卖出打分写进实盘自动下单。", False, True),
        B("仅将三进四与超跌封板遇概念龙一五分钟砸跌停，列为盘中极端风控人工告警。", False),
        BL(),
        BL(),
        BL(),
    ]

    t1 = [
        [C("规则或场景(千分之五滑点)", True), C("改单与改好占比", True), C("全量均值与中位", True), C("双向去极值与去差", True)],
        [C("买日概念龙一死次日竞价"), C("54笔 / 31.5%好"), C("-5.69 / -2.30点"), C("双向去2仍 -4.05点")],
        [C("次日竞价行业龙一低开"), C("68笔 / 25.0%好"), C("-9.80 / -8.49点"), C("双向去2仍 -9.00点")],
        [C("打分60七策略全池"), C("48笔 / 33.3%好"), C("-6.31 / -2.24点"), C("去最差5笔 -2.86点")],
        [C("打分60配22版双槽"), C("21笔 / 28.6%好"), C("-7.90 / -2.29点"), C("去3笔仍输240万原版")],
        [C("打分70七策略全池"), C("27笔 / 37.0%好"), C("-5.07 / -1.58点"), C("双向去2仍 -4.19点")],
        [C("前视镜自适应七策略"), C("42笔 / 23.8%好"), C("-5.46 / -3.37点"), C("双向去2仍 -5.44点")],
    ]

    t2 = [
        [C("盘中概念龙5m样本切片", True), C("笔数与改好占比", True), C("均值与中位收益差", True), C("去极值与样本外表现", True)],
        [C("非封板51笔(千分之五滑)"), C("51笔 / 43.1%好"), C("-2.77 / -0.35点"), C("近两年改好仅36.8%")],
        [C("官方封板13笔(零滑点)"), C("13笔 / 76.9%好"), C("+5.35 / +12.46点"), C("双向去2达 +11.62点")],
        [C("未触碰可买池21笔封板"), C("21笔 / 57.1%好"), C("+5.06 / +4.96点"), C("近两年均 +14.37点")],
        [C("跨池合并全34笔封板"), C("34笔 / 64.7%好"), C("+5.17 / +6.12点"), C("双向去2达 +7.16点")],
        [C("一进二与二进三19笔封板"), C("19笔 / 57.9%好"), C("-1.69 / +4.96点"), C("卖飞赣能国统均值为负")],
        [C("三进四与超跌15笔封板"), C("15笔 / 73.3%好"), C("+13.86/+12.46点"), C("双向去2仍 +13.11点")],
    ]

    t3 = [
        [C("接入方案（二十二版七策略）", True), C("单槽近两年净值", True), C("双槽近两年净值", True), C("检验结果与最终用法", True)],
        [C("原版无改动基准"), C("21883倍"), C("1539倍"), C("全七策略维持原版")],
        [C("打分六十分(千分之五滑)"), C("9224倍"), C("991倍"), C("七成改差显著负向淘汰")],
        [C("打分七十分(含盾)"), C("17106倍"), C("1363倍"), C("去差后仍输原版淘汰")],
        [C("去盾纯恐慌六十分"), C("23398倍"), C("1528倍"), C("双槽样本外与今年双输")],
        [C("概念龙一竞价七点(50滑)"), C("14986倍"), C("1338倍"), C("被信隆健康误杀打翻")],
        [C("全部封板5m(含二进三)"), C("24139倍"), C("1718倍"), C("锁买点单槽少赚三成四")],
        [C("三进四超跌封板五分钟"), C("21883倍(1笔)"), C("1642倍(3笔)"), C("全正但太稀列人工告警")],
    ]

    sections_tables = [
        ("表一：主框架与打分卡逐笔改单分布及双向去极值验证（含千分之五滑点）", t1, c1_path),
        ("表二：盘中概念龙一五分钟跌停跨池三十四笔封板复验（含零滑点）", t2, None),
        ("表三：二十二版七策略主力实盘接入口径对比（全七策略维持原版）", t3, c2_path),
    ]
    return {
        "title": TITLE,
        "blocks": blocks,
        "tables": [(ttl, rows) for ttl, rows, _ in sections_tables],
        "sections_tables": sections_tables,
        "img_path": c1_path,
        "img_path2": c2_path,
    }


def validate_strict(payload: dict):
    fh.audit_payload_strict(payload, require_img=True)
    texts = [("title", payload["title"])]
    for i, b in enumerate(payload["blocks"]):
        els = b.get("text", b.get("bullet", {})).get("elements", [])
        txt = "".join(e["text_run"]["content"] for e in els)
        texts.append((f"block_{i+1}", txt))
        for s in re.split(r"[。；]", txt):
            if s.strip() and len(s.strip()) < 15:
                raise ValueError(f"过短句 block_{i+1} ({len(s.strip())}字): {s.strip()}")
    for ttl, rows in payload["tables"]:
        texts.append((ttl, ttl))
        assert len(rows[0]) <= 4
        for r_i, rw in enumerate(rows):
            for c_i, cell in enumerate(rw):
                ct = "".join(t for t, _ in cell)
                assert len(ct) <= 32, f"单元格超32字({len(ct)}): {ct}"
                texts.append((f"{ttl}[{r_i},{c_i}]", ct))
    for c_i, ht in enumerate(HUB_ROW):
        assert len(ht) <= 32, f"Hub格超32字({len(ht)}): {ht}"
        texts.append((f"hub_{c_i}", ht))
    for loc, txt in texts:
        s9.check_text_punc_and_vars(txt, loc)
        for bw in s6.BANNED_WORDS + s6.EXTRA_BANNED_WORDS:
            if bw in txt:
                raise ValueError(f"[{loc}] 命中禁用词 '{bw}': {txt}")
        if s6.HUMAN_PROSE_BAD_RE.search(txt):
            raise ValueError(f"[{loc}] 命中 HUMAN_PROSE_BAD_RE: {txt}")
    print("[DryRun PASS] RD052 Feishu payload 100% validated!")


def _api_retry(url: str, payload: dict | None = None, method: str = "POST", retries: int = 6) -> dict:
    for att in range(retries):
        r = s6.api(url, payload, method) if payload is not None else s6.api(url, method=method)
        if r.get("code") == 0:
            return r
        print(f"  [retry {att+1}/{retries}] {method} {url.split('/')[-1]} -> {r}")
        time.sleep(min(6.0, 0.8 * (2 ** att)))
    return r


def _insert_image_retry(doc_id: str, png_path: str) -> bool:
    import subprocess
    if not os.path.exists(png_path):
        return False
    r1 = _api_retry(
        f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children",
        {"children": [{"block_type": 27, "image": {}}], "index": -1},
        "POST",
    )
    if r1.get("code") != 0:
        return False
    blk_id = r1["data"]["children"][0]["block_id"]
    time.sleep(0.3)

    tok_s = s6._shared_tok(force=False)
    r2 = {}
    for att in range(5):
        out = subprocess.check_output(
            [
                "curl", "-sS", "-X", "POST", f"{s6.BASE}/open-apis/drive/v1/medias/upload_all",
                "-H", f"Authorization: Bearer {tok_s}",
                "-F", f"file_name={os.path.basename(png_path)}",
                "-F", "parent_type=docx_image",
                "-F", f"parent_node={blk_id}",
                "-F", f"size={os.path.getsize(png_path)}",
                "-F", f"file=@{png_path};type=image/png",
            ],
            timeout=120,
        ).decode("utf-8")
        r2 = json.loads(out)
        if r2.get("code") == 0:
            break
        if r2.get("code") in (99991661, 99991677):
            tok_s = s6._shared_tok(force=True)
            s6.T = tok_s
        time.sleep(min(6.0, 1.0 * (att + 1)))
    if r2.get("code") != 0:
        return False
    time.sleep(0.3)
    r3 = _api_retry(
        f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{blk_id}",
        {"replace_image": {"token": r2["data"]["file_token"]}},
        "PATCH",
    )
    if r3.get("code") != 0:
        return False
    print(f"  [+] 成功插入图片: {os.path.basename(png_path)}")
    return True


def write_doc_resilient(doc_id: str, blocks: list, sections_tables: list) -> tuple[int, int]:
    s6.clear_doc_all(doc_id)
    time.sleep(0.5)
    done, fail = 0, 0
    for i in range(0, len(blocks), 20):
        ch = blocks[i : i + 20]
        r = _api_retry(f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": ch, "index": -1}, "POST")
        if r.get("code") == 0:
            done += len(ch)
        else:
            for b in ch:
                r2 = _api_retry(f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [b], "index": -1}, "POST")
                if r2.get("code") == 0:
                    done += 1
                else:
                    fail += 1
                time.sleep(0.25)
        time.sleep(0.35)

    for t_title, t_rows, chart_after in sections_tables:
        t_blk = {"block_type": 2, "text": {"elements": [{"text_run": {"content": t_title, "text_element_style": {"bold": True}}}], "style": {"align": 1, "folded": False}}}
        rt = _api_retry(f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children", {"children": [t_blk], "index": -1}, "POST")
        done += 1 if rt.get("code") == 0 else 0
        fail += 0 if rt.get("code") == 0 else 1
        time.sleep(0.3)

        d = s6.Desc()
        root = d.add({"t": "table", "rows": t_rows})
        rtb = _api_retry(f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant", {"children_id": [root], "descendants": d.d}, "POST")
        done += 1 if rtb.get("code") == 0 else 0
        fail += 0 if rtb.get("code") == 0 else 1
        time.sleep(0.45)

        if chart_after and os.path.exists(chart_after):
            if _insert_image_retry(doc_id, chart_after):
                done += 1
            else:
                fail += 1
            time.sleep(0.5)
    return done, fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rt_audit = json.load(open(f"{RD052_DIR}/rd052_redteam_audit.json", encoding="utf-8"))
    assert rt_audit["REDTEAM_VERDICT"] == "FOUND_SALVAGEABLE_EDGE", f"Unexpected verdict: {rt_audit['REDTEAM_VERDICT']}"
    p3_audit = json.load(open(f"{RD052_DIR}/rd052_portfolio_audit.json", encoding="utf-8"))
    p7_audit = json.load(open(f"{RD052_DIR}/rd052_4to5_and_v22_audit.json", encoding="utf-8"))

    c1, c2 = build_charts(rt_audit, p3_audit, p7_audit)
    print("Generated charts:", c1, c2)

    payload = build_payload(c1, c2)
    validate_strict(payload)
    if args.dry_run:
        return

    lock_f = open(s6.LOCK_PATH, "w")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    try:
        doc_id, node_tok = s9.find_or_create_child_node(fh.INVALID_PARENT_NODE, payload["title"])
        payload["doc_id"] = doc_id
        done, fail = write_doc_resilient(doc_id, payload["blocks"], payload["sections_tables"])
        assert fail == 0, f"Write failed: {fail}"
        time.sleep(0.8)
        v = s9.verify_document_v191(doc_id, payload["title"], expected_tables_count=len(payload["tables"]), has_img=True)
        assert v["images_count"] >= 2, f"Missing charts: {v}"

        raw_txt = _api_retry(f"{s6.BASE}/open-apis/docx/v1/documents/{doc_id}/raw_content", method="GET")["data"]["content"]
        fh.audit_online_raw_text(raw_txt)

        hub_res = fh.update_hub_incremental(fh.INVALID_HUB_DOC, "证伪回测与避坑墓碑", HUB_ROW)
        wiki_url = f"https://my.feishu.cn/wiki/{node_tok}"

        res = {
            "title": payload["title"],
            "doc_id": doc_id,
            "node_token": node_tok,
            "wiki_url": wiki_url,
            "parent_node_token": fh.INVALID_PARENT_NODE,
            "verify": v,
            "hub_update": hub_res,
            "online_raw_chars": len(raw_txt),
        }
        with open(f"{RD052_DIR}/feishu_publish_result.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()

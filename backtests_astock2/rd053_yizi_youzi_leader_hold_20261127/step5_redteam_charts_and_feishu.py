#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD053 Step 5: Generate 2 Crisp Pure-Chinese Charts (using corrected 50%/50% 2-Slot data)
& Publish Strict Feishu Report (`七大策略一字板游资龙一持仓双向影响实证`) to Invalid Library
(`QiDewdTkJiquokkbbo6cWr3Fn6f`) + Incrementally Update Invalid Hub (`ZTaudjSqtoaj71xTPSLciMcdnLb`)
with concurrent-conflict retry.
Zero yfinance (D12). Zero edits to active V20/V21/V22 production scripts/rules.
"""
from __future__ import annotations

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
RD053_DIR = f"{SIM}/backtests_astock2/rd053_yizi_youzi_leader_hold_20261127"
RD041_DIR = f"{SIM}/backtests_astock2/rd041_day0_firstboard_sweep_20261126"
FS_DIR = f"{SIM}/backtests_astock2/feishu_master_docs_20261116"
for p in (RD053_DIR, RD041_DIR, FS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd041_feishu_helpers as fh  # noqa: E402
import step6_upgrade_3strategies_20261117 as s6  # noqa: E402
import step9_sync_v191_exits_20261118 as s9  # noqa: E402

TITLE = "七大策略一字板游资龙一持仓双向影响实证"
HUB_ROW = [
    TITLE,
    "五年七策略1195笔及5分钟",
    "双向规则整体败北，仅五分钟急跌留小样本观察",
    "七策略维持原版，仅记六笔小样本观察线索",
]

CHART1_PATH = f"{RD053_DIR}/rd053_chart1_bidir_and_arm3_autopsy.png"
CHART2_PATH = f"{RD053_DIR}/rd053_chart2_v22_1slot_2slot_5050.png"

C, T, B, BL, MIXED = fh.C, fh.T, fh.B, fh.BL, fh.MIXED

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_charts(rt_audit: dict, rob_df: pd.DataFrame, port_df: pd.DataFrame, b2_df: pd.DataFrame) -> tuple[str, str]:
    # === CHART 1: Left = Bidirectional Rules Per-Trade Better% & Ex-Worst-3 Mean Delta
    #              Right = ARM3 Small-Sample Autopsy (1-Slot n=6 & Clean 50/50 2-Slot n=11, 50bps) ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    def _rob(rule_nm: str, strat: str = "ALL7"):
        r = rob_df[(rob_df["pool"] == "OFFICIAL_1195") & (rob_df["rule"] == rule_nm) & (rob_df["strategy"] == strat) & (rob_df["window"] == "FULL")].iloc[0]
        return float(r["better_pct"]), float(r["delta_mean_pp"]), float(r["delta_ex_w3_pp"]) if pd.notna(r["delta_ex_w3_pp"]) else float(r["delta_median_pp"]), int(r["n_mod"])

    left_specs = [
        ("买日总龙死\n次日竞价逃", "2A_T1_StateE_MYZ_DeadT0_NoKW", "ALL7"),
        ("同题材低开\n全池竞价逃", "2A_T1_CYZ_C_LowNuke_ALL", "ALL7"),
        ("同题材盘中\n破开板逃生", "2B_5m_CYZ_Crack_FirstOpen_Early", "ALL7"),
        ("格局延卖\n留过夜T+2", "D1_CYZ_A_ExtT1Cls_to_T2Open", "ALL7"),
        ("高位五板以上\n早盘延收盘", "D1_CYZ_A5p_Delay0925_to_T1Cls", "ALL7"),
        ("2至4板一字\n早盘延收盘", "D1_CYZ_A34_Delay0925_to_T1Cls", "ALL7"),
    ]
    lbls1, betters1, means1, ex3s1, ns1 = [], [], [], [], []
    for lbl, rnm, st in left_specs:
        bp, dm, ex3, nm = _rob(rnm, st)
        lbls1.append(f"{lbl}\n({nm}笔)")
        betters1.append(bp)
        means1.append(dm)
        ex3s1.append(ex3)
        ns1.append(nm)

    x1 = np.arange(len(lbls1))
    w1 = 0.34
    b_m = ax1.bar(x1 - w1 / 2, means1, width=w1, color=["#dc2626" if v < 0 else "#0284c7" for v in means1], alpha=0.88, label="全集单笔均值差（百分点）")
    b_e = ax1.bar(x1 + w1 / 2, ex3s1, width=w1, color=["#f87171" if v < 0 else "#38bdf8" for v in ex3s1], alpha=0.88, label="踢最差3笔后均值差（百分点）")
    for idx_i, (bm, be, bp) in enumerate(zip(b_m, b_e, betters1)):
        vm = bm.get_height()
        ve = be.get_height()
        ax1.text(bm.get_x() + bm.get_width() / 2, vm + (0.28 if vm >= 0 else -0.30), f"{vm:+.2f}", ha="center", va="bottom" if vm >= 0 else "top", fontsize=7.3, fontweight="bold", color="#0f172a")
        ax1.text(be.get_x() + be.get_width() / 2, ve + (0.28 if ve >= 0 else -0.30), f"{ve:+.2f}", ha="center", va="bottom" if ve >= 0 else "top", fontsize=7.3, fontweight="bold", color="#475569")
        top_y = max(vm, ve, 0.0) + 1.05
        ax1.text(x1[idx_i], top_y, f"改好{bp:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b45309" if bp < 50 else "#0369a1")

    ax1.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbls1, fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("单笔改卖相对原版收益差（百分点）", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(-13.8, 6.8)
    ax1.set_title("一、一字板游资龙一双向规则拆解：过夜延卖与低开抢跑多数改单本就错", fontsize=10.2, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax1.text(
        0.02, 0.025,
        "红队逐笔真相：延卖过夜改好仅14.1%、五板以上延卖37.5%(中位-0.61pp)、总龙死无盾逃15.8%；\n"
        "多数规则踢最差3笔后仍全面为负。2至4板早盘延卖虽改好66.7%，接入主力仍拖累净值。",
        transform=ax1.transAxes, fontsize=7.2, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f8fafc", edgecolor="#94a3b8"),
    )

    # Right Panel: ARM3 Small-Sample & Outlier Autopsy (50bps realistic slippage)
    a1s = rt_audit["check3_outliers_and_arm3_autopsy"]["arm3_1s_autopsy"]
    a2s_list = rt_audit["check1_table_b2_5050_correction"]["arm3_2s_detail"]["slip_50bps"]["locked_mods_list"]
    d2s_is50 = float(np.mean([x["delta_pp"] for x in a2s_list if x["window"] == "IS"]))
    d2s_all50 = float(np.mean([x["delta_pp"] for x in a2s_list]))
    d2s_s50 = np.sort([x["delta_pp"] for x in a2s_list])
    d2s_ex1 = float(np.mean(d2s_s50[:-1]))
    d2s_ex2 = float(np.mean(d2s_s50[:-2]))

    bars_r = [
        ("单槽全集\n(5年仅6笔)", float(a1s["all_50bps"]["mean_delta_pp"]), "#0284c7"),
        ("单槽去最优\n(去恒久退)", float(a1s["ex_best1_hengjiu_50bps"]["mean_delta_pp"]), "#3b82f6"),
        ("单槽去前2优\n(余4笔)", float(a1s["ex_best2_50bps"]["mean_delta_pp"]), "#dc2626"),
        ("双槽样本内\n(21至24年5笔)", d2s_is50, "#991b1b"),
        ("双槽去前2优\n(余9笔)", d2s_ex2, "#dc2626"),
        ("双槽去中毅达\n(余10笔)", d2s_ex1, "#f59e0b"),
        ("双槽全集\n(50/50 11笔)", d2s_all50, "#059669"),
    ]
    xr = np.arange(len(bars_r))
    vals_r = [b[1] for b in bars_r]
    cols_r = [b[2] for b in bars_r]
    lbls_r = [b[0] for b in bars_r]
    bars2 = ax2.bar(xr, vals_r, width=0.52, color=cols_r, alpha=0.88)
    for b, v in zip(bars2, vals_r):
        yp = v + 0.16 if v >= 0 else v - 0.20
        va_t = "bottom" if v >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.2f}pp", ha="center", va=va_t, fontsize=7.6, fontweight="bold", color="#0f172a")

    ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(lbls_r, fontsize=7.8, fontweight="bold")
    ax2.set_ylabel("单笔提前逃生净收益差（百分点，含50滑点）", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(-3.1, 4.9)
    ax2.set_title("二、五分钟急跌逃生(带盾)小样本拆解：样本过少且依赖单笔极值", fontsize=10.2, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.text(
        0.02, 0.82,
        "红队极值审查(含千分之五滑点)：单槽五年仅6笔(检验p=0.95)，去前2优即转负(-0.42pp)；\n"
        "修正50%/50%双槽样本内5笔亏-1.93pp且拉大回撤，五年统计检验p=0.61未过关。",
        transform=ax2.transAxes, fontsize=7.4, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#fffbeb", edgecolor="#f59e0b"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART1_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # === CHART 2: Left = V22_7Strat 1-Slot vs Corrected 50/50 2-Slot 5Y NAV Ratio (@ 50bps)
    #              Right = Cross-Generation 5Y Daily MTM Sharpe (@ 50bps) ===
    fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    def _get_1s(sys_name: str, arm_name: str, slip: int, col: str) -> float:
        r = port_df[(port_df["system"] == sys_name) & (port_df["table"] == "B1_Dynamic_1Slot") & (port_df["arm"] == arm_name) & (port_df["slip_bps"] == slip) & (port_df["window"] == "FULL_5Y")].iloc[0]
        return float(r[col])

    def _get_2s(arm_name: str, slip: int, col: str) -> float:
        r = b2_df[(b2_df["arm"] == arm_name) & (b2_df["slip_bps"] == slip) & (b2_df["window"] == "FULL_5Y")].iloc[0]
        return float(r[col])

    base_1s_5y = _get_1s("V22_7Strat", "BASE", 0, "nav")
    base_2s_5y = _get_2s("BASE", 0, "nav_5050")

    arm_specs = [
        ("纯格局延卖\n(2至4板)", "ARM1_PureHoldExtend"),
        ("紧缩逃生\n(5m破红)", "ARM2_PureEscape_Tight"),
        ("急跌逃生\n(5m急跌+盾)", "ARM3_PureEscape_Broad"),
        ("紧缩双向\n(延卖+破红)", "ARM4_Bidir_Tight"),
        ("宽松双向\n(延卖+急跌)", "ARM5_Bidir_Broad"),
        ("前视镜因果\n自适应", "ARM6_WF_Expanding_Causal"),
    ]
    xc2 = np.arange(len(arm_specs))
    w2 = 0.34
    r1s = [_get_1s("V22_7Strat", a, 50, "nav") / base_1s_5y for _, a in arm_specs]
    r2s = [_get_2s(a, 50, "nav_5050") / base_2s_5y for _, a in arm_specs]

    b1s = bx1.bar(xc2 - w2 / 2, r1s, width=w2, color="#0284c7", alpha=0.88, label="V22七策略单槽(动态腾槽)")
    b2s = bx1.bar(xc2 + w2 / 2, r2s, width=w2, color="#f59e0b", alpha=0.88, label="V22七策略修正双槽(严格50%/50%)")
    for b, rv in zip(b1s, r1s):
        bx1.text(b.get_x() + b.get_width() / 2, rv + 0.006, f"{rv:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0284c7")
    for b, rv in zip(b2s, r2s):
        bx1.text(b.get_x() + b.get_width() / 2, rv + 0.006, f"{rv:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b45309")

    bx1.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="原版基准平手线 1.00x")
    bx1.set_xticks(xc2)
    bx1.set_xticklabels([x[0] for x in arm_specs], fontsize=8.0, fontweight="bold")
    bx1.set_ylabel("五年净值相对原版基准倍比（倍，含50滑点）", fontsize=9.2, fontweight="bold")
    bx1.set_ylim(0.84, 1.24)
    bx1.set_title("三、V22七策略单槽与修正双槽(50%/50%)五年净值倍比：无一方案通过检验", fontsize=10.1, fontweight="bold", pad=12)
    bx1.grid(axis="y", linestyle="--", alpha=0.35)
    bx1.legend(loc="upper left", fontsize=7.6, frameon=True)
    bx1.text(
        0.02, 0.03,
        "双槽50%/50%勘误后基准=220万倍(回撤15.72%)；急跌逃生(1.08x)虽略高但将回撤从15.72%放大至18.22%，\n"
        "且因果自适应在单槽反输至0.95x(p=0.78)，双槽50%/50%检验p=0.61同样未过关。",
        transform=bx1.transAxes, fontsize=7.4, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626"),
    )

    # Right Panel: Cross-Gen 5Y Daily MTM Sharpe @ 50bps
    gens = ["V20现役", "V21主力", "V22七策略单槽", "V22修正双槽(50/50)"]
    arm_lines = [
        ("原版无改动基准", "BASE", 0, "#0f172a"),
        ("纯格局延卖(50滑)", "ARM1_PureHoldExtend", 50, "#64748b"),
        ("急跌逃生+盾(50滑)", "ARM3_PureEscape_Broad", 50, "#0284c7"),
        ("宽松双向(50滑)", "ARM5_Bidir_Broad", 50, "#d97706"),
        ("前视镜因果(50滑)", "ARM6_WF_Expanding_Causal", 50, "#7c3aed"),
    ]
    xg = np.arange(len(gens))
    wg = 0.15
    for idx_a, (albl, akey, sp, col) in enumerate(arm_lines):
        sh_vals = [
            _get_1s("V20", akey, sp, "sharpe"),
            _get_1s("V21", akey, sp, "sharpe"),
            _get_1s("V22_7Strat", akey, sp, "sharpe"),
            _get_2s(akey, sp, "sharpe"),
        ]
        bars = bx2.bar(xg + (idx_a - 2.0) * wg, sh_vals, width=wg, color=col, alpha=0.88, label=albl)
        for b, sv in zip(bars, sh_vals):
            bx2.text(b.get_x() + b.get_width() / 2, sv + 0.04, f"{sv:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    bx2.set_xticks(xg)
    bx2.set_xticklabels(gens, fontsize=8.8, fontweight="bold")
    bx2.set_ylabel("五年全周期真实每日盯市年化夏普", fontsize=9.2, fontweight="bold")
    bx2.set_ylim(4.2, 6.6)
    bx2.set_title("四、跨代全组合五年夏普对照：延卖与双向均拉低夏普，急跌逃生无显著增量", fontsize=10.0, fontweight="bold", pad=12)
    bx2.grid(axis="y", linestyle="--", alpha=0.35)
    bx2.legend(loc="upper left", fontsize=7.6, frameon=True, ncol=2)

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART2_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return CHART1_PATH, CHART2_PATH


def build_payload(c1_path: str, c2_path: str) -> dict:
    blocks = [
        MIXED([
            ("结论：一字板游资龙一持仓双向规则对七大主力没用，不可接入实盘硬规则。", True, True),
            ("格局延卖过夜与竞价低开抢跑多数改单本就错，踢掉极值后依然全线亏钱。", False, False),
            ("唯一正向的五分钟急跌逃生五年仅六笔，依赖单笔极值且未过检验，暂作观察。", False, False),
        ]),
        BL(),
        T("一、一字板游资龙一双层结构：表面共振显著，实则双向规则全线失灵", bold=True),
        B("回溯五年七大策略一千一百九十五笔实盘交易，对齐同题材与全场最高一字龙。", False),
        B("同题材一字龙早盘继续顶死一字时，持仓股次日高开 +0.86% 且涨停率较高。", False),
        B("但将格局延卖留至第三天早盘卖出，六十四笔仅 14.1% 改好且净差 -2.69%。", False, True),
        B("若在五板以上高潮段延迟早盘卖点，八笔仅 37.5% 改好且中位差 -0.61%。", False),
        B("买日总龙死亡次日无盾逃生二百零九笔，仅 15.8% 改好且平均暴跌近一成。", False),
        BL(),
        T("二、早盘竞价低开与盘中炸板逃生拆解：卖飞卡位新龙且滑点放大亏损", bold=True),
        B("同题材一字龙次日竞价低开直接抢跑卖出，五十七笔平均反亏 5.14 个百分点。", False),
        B("原因是老一字龙分歧低开时，资金往往切换至自身持仓完成卡位晋级新龙。", False, True),
        B("典例如赣能股份次日卖飞反少赚九成以上，海王生物同样提前卖飞七成涨幅。", False),
        B("盘中五分钟一旦炸板开板就全仓卖出，四十笔平均少赚四点三个百分点以上。", False),
        BL(),
        T("三、唯一小样本观察与七策略终审：双槽修正五五分仓后全线均未过关", bold=True),
        B("同题材五分钟急跌破位加盾在全七策略单槽五年仅触发六笔，检验完全不显著。", False),
        B("单槽六笔含恒久退与奥飞娱乐对冲，去掉最好两笔后扣滑点均值即刻转负。", False, True),
        B("修正双槽五五分仓算法后基准净值二百二十万倍，回撤十五点七二个百分点。", False),
        B("急跌逃生在修正双槽样本内五笔反亏且拉大回撤，五年检验仍未过百分之五门槛。", False),
        B("前视镜因果自适应在单槽反输原版，终裁永久证伪硬规则且全七策略维持不动。", False),
        BL(),
        BL(),
        BL(),
    ]

    t1 = [
        [C("双向规则与切片", True), C("触发笔数", True), C("改好占比", True), C("去极值后真相", True)],
        [C("格局延卖留过夜(同题材)"), C("64笔"), C("14.1%"), C("均值 -2.69%，去3仍 -2.01%")],
        [C("五板以上早盘延卖(同题材)"), C("8笔"), C("37.5%"), C("均值 -2.36%，中位 -0.61%")],
        [C("买日总龙死无盾次日逃"), C("209笔"), C("15.8%"), C("均值 -9.99%，去3仍 -9.60%")],
        [C("同题材竞价低开全池逃"), C("57笔"), C("42.1%"), C("均值 -5.14%，常卖飞卡位新龙")],
        [C("同题材五分钟破开板全逃"), C("40笔"), C("40.0%"), C("均值 -4.31%，去3仍 -2.53%")],
        [C("急跌破位带盾(单槽观察)"), C("6笔"), C("83.3%"), C("50滑+2.65%，去前2优即转负")],
    ]

    t2 = [
        [C("V22七策略(千分之五滑点)", True), C("单槽五年倍数", True), C("修正双槽倍数", True), C("双槽回撤与终裁", True)],
        [C("原版无改动基准"), C("41.66亿倍"), C("219.8万倍"), C("回撤15.72%，维持原版")],
        [C("纯格局延卖(2至4板)"), C("38.29亿倍"), C("224.7万倍"), C("单槽反输且检验无效")],
        [C("紧缩五分钟破红逃生"), C("43.03亿倍"), C("225.2万倍"), C("五年仅1至2笔淘汰")],
        [C("五分钟急跌带盾逃生"), C("47.56亿倍"), C("237.1万倍"), C("回撤扩至18.22%，样本过小")],
        [C("宽松双向叠加(延卖+逃)"), C("43.72亿倍"), C("242.3万倍"), C("样本内大亏且回撤恶化")],
        [C("前视镜因果自适应"), C("39.44亿倍"), C("229.6万倍"), C("单槽输原版，双槽不显著")],
    ]

    sections_tables = [
        ("表一：一字板游资龙一双向规则改好占比与去极值拆解（全七策略官方池）", t1, c1_path),
        ("表二：二十二版七策略单槽与修正双槽（严格五五分仓）五年净值对照", t2, c2_path),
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
    print("[DryRun PASS] RD053 Feishu payload 100% validated!")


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


def update_hub_with_retry(max_tries: int = 3) -> dict:
    last_err = None
    for att in range(max_tries):
        try:
            # Always re-read live Hub blocks inside fh.update_hub_incremental before appending +1
            return fh.update_hub_incremental(fh.INVALID_HUB_DOC, "证伪回测与避坑墓碑", HUB_ROW)
        except Exception as e:
            last_err = e
            print(f"  [Hub retry {att+1}/{max_tries}] {e}")
            time.sleep(1.5 * (att + 1))
    raise RuntimeError(f"Hub update failed after {max_tries} attempts: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rt_audit = json.load(open(f"{RD053_DIR}/rd053_redteam_audit.json", encoding="utf-8"))
    assert rt_audit["REDTEAM_VERDICT"] == "PASS_FALSIFIED_WITH_SMALL_OBS", f"Unexpected verdict: {rt_audit['REDTEAM_VERDICT']}"
    rob_df = pd.read_csv(f"{RD053_DIR}/rd053_outlier_robustness_all_rules.csv")
    port_df = pd.read_csv(f"{RD053_DIR}/rd053_portfolio_results.csv")
    b2_df = pd.read_csv(f"{RD053_DIR}/rd053_redteam_table_b2_5050.csv")

    c1, c2 = build_charts(rt_audit, rob_df, port_df, b2_df)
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

        hub_res = update_hub_with_retry(max_tries=3)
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
        with open(f"{RD053_DIR}/feishu_publish_result.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()

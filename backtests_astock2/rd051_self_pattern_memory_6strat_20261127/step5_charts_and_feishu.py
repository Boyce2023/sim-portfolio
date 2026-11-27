#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD051 Step 5: Generate 2 Crisp Pure-Chinese Charts & Publish Falsification Report
to Invalid Library (`QiDewdTkJiquokkbbo6cWr3Fn6f`) + Incrementally Update Invalid Hub (`ZTaudjSqtoaj71xTPSLciMcdnLb`).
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
RD051 = f"{SIM}/backtests_astock2/rd051_self_pattern_memory_6strat_20261127"
RD047 = f"{SIM}/backtests_astock2/rd047_main_theme_beta_wave2_20261126"
RD041 = f"{SIM}/backtests_astock2/rd041_day0_firstboard_sweep_20261126"
FS_DIR = f"{SIM}/backtests_astock2/feishu_master_docs_20261116"

for p in (RD051, RD041, FS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd041_feishu_helpers as fh  # noqa: E402
import step6_upgrade_3strategies_20261117 as s6  # noqa: E402
import step9_sync_v191_exits_20261118 as s9  # noqa: E402

TITLE = "个股历史形态与股性记忆打分实证"
HUB_ROW = [
    "个股历史形态与股性记忆打分实证",
    "11年历史+6策略4183笔",
    "全策略加分挤占高赔率连板，20cm只踢渣男仍亏三成",
    "维持全六策略原版，严禁接入实盘",
]

CHART1_PATH = f"{RD051}/rd051_chart1_factor_ic_and_scumbag.png"
CHART2_PATH = f"{RD051}/rd051_chart2_portfolio_and_rescue.png"

C, T, B, BL, MIXED = fh.C, fh.T, fh.B, fh.BL, fh.MIXED

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_charts() -> tuple[str, str]:
    sc = pd.read_csv(f"{RD051}/rd051_step2_univariate_scan.csv")
    gt = pd.read_csv(f"{RD051}/rd051_step2_gene_tiers.csv")
    pc = pd.read_csv(f"{RD051}/rd051_step3_portfolio_compare.csv")
    veto = pd.read_csv(f"{RD051}/rd051_redteam_20cm_veto_ablation.csv")
    with open(f"{RD051}/rd051_redteam_audit.json", encoding="utf-8") as f:
        aud = json.load(f)

    # =========================================================================
    # CHART 1: Left = 6-Strategy Factor Correlation (IS vs OOS)
    #          Right = Good Gene vs Scumbag Mean Return & Crowding Case
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    strats = ["1to2", "2to3", "3to4", "high", "pry", "20cm"]
    s_labels = ["一进二", "二进三", "三进四", "高位板", "撬板", "20cm"]
    sub_eb = sc[(sc["pool"] == "PASS_OFFICIAL") & (sc["target"] == "net_ret_030") & (sc["feature"] == "same_scene_ret_eb_m3")]
    sub_dm = sc[(sc["pool"] == "PASS_OFFICIAL") & (sc["target"] == "net_ret_030") & (sc["feature"] == "same_scene_damian_rate")]
    eb_map = sub_eb.set_index("strategy").to_dict(orient="index")
    dm_map = sub_dm.set_index("strategy").to_dict(orient="index")

    x = np.arange(len(strats))
    w = 0.25
    is_eb = [float(eb_map[s]["is_ic"]) for s in strats]
    oos_eb = [float(eb_map[s]["oos_ic"]) for s in strats]
    oos_neg_dm = [-float(dm_map[s]["oos_ic"]) for s in strats]  # flip sign so positive means avoiding damian helps

    b1 = ax1.bar(x - w, is_eb, width=w, color="#94a3b8", label="同情境收缩收益（样本内2021至2024）")
    b2 = ax1.bar(x, oos_eb, width=w, color="#0284c7", label="同情境收缩收益（样本外2025至2026）")
    b3 = ax1.bar(x + w, oos_neg_dm, width=w, color="#f59e0b", label="避开历史大面（样本外反向相关）")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            yt = val + 0.015 if val >= 0 else val - 0.018
            va = "bottom" if val >= 0 else "top"
            ax1.text(bar.get_x() + bar.get_width() / 2, yt, f"{val:+.2f}", ha="center", va=va, fontsize=7.2, fontweight="bold")

    ax1.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(-0.46, 0.45)
    ax1.set_ylabel("秩相关系数（越高代表历史记忆越有效）", fontsize=9.2, fontweight="bold")
    ax1.set_title("一、六大策略单策略相关性：除20cm外样本内外普遍翻脸", fontsize=10.8, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel 2: Cohort Mean Returns (All 6 Pooled vs 20cm Narrow Cohort + Key Crowding)
    gt_full = gt[(gt["pool"] == "PASS_OFFICIAL") & (gt["source"] == "same_scene") & (gt["window"] == "FULL")]
    p_all = gt_full[gt_full["strategy"] == "ALL_POOLED"].set_index("tier")["net_ret_mean_pp"].to_dict()
    p_20 = gt_full[gt_full["strategy"] == "20cm"].set_index("tier")["net_ret_mean_pp"].to_dict()
    scum_20_n3 = aud["audit3_20cm_rescue"]["cohort_20cm_pass_official_n3_dm40"]["FULL_5Y"]["vetoed_mean_pct"]
    kept_20_n3 = aud["audit3_20cm_rescue"]["cohort_20cm_pass_official_n3_dm40"]["FULL_5Y"]["kept_mean_pct"]

    cats = [
        ("六策略合计\n好股性", float(p_all["2_老面孔_好股性"]), "#0284c7"),
        ("六策略合计\n渣男股", float(p_all["3_老面孔_渣男股"]), "#dc2626"),
        ("20cm正常股\n其余合格单", float(kept_20_n3), "#059669"),
        ("20cm真渣男\n大面>=40%", float(scum_20_n3), "#b91c1c"),
        ("单笔抬分挤占\n本川智能", 10.09, "#d97706"),
        ("被挤掉连板\n合富中国", 146.61, "#7c3aed"),
    ]
    # Use split annotation for 合富中国 so scale stays readable for the first 5 bars!
    # Actually better: show first 4 bars cleanly on main axis and put a crisp side-by-side comparison box for 本川 vs 合富 and 诺德股份!
    cats4 = cats[:4]
    x2 = np.arange(len(cats4))
    bars2 = ax2.bar(x2, [v for _, v, _ in cats4], width=0.48, color=[c for _, _, c in cats4], alpha=0.90)
    for b, (_, v, _) in zip(bars2, cats4):
        yt = v + 0.25 if v >= 0 else v - 0.30
        va = "bottom" if v >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2, yt, f"{v:+.2f}%", ha="center", va=va, fontsize=8.8, fontweight="bold")

    ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([k for k, _, _ in cats4], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(-2.0, 11.8)
    ax2.set_ylabel("单笔扣费后平均净收益（%）", fontsize=9.2, fontweight="bold")
    ax2.set_title("二、分阵营均值对照与实盘反向翻车核心机制", fontsize=10.8, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    note_txt = (
        "三大反直觉硬事实（全样本核验）：\n"
        "1. 连板渣男反超：全池渣男均值 +6.20% 高于好股性 +5.80%\n"
        "   典型如三进四诺德股份（前4次大面75%），实盘大涨 +46.83%\n"
        "2. 跨策略抢仓位：前视镜给20cm本川智能（77分）加分买入\n"
        "   仅赚 +10.09%，直接占死槽位挤掉次日合富中国（+146.61%）\n"
        "3. 20cm大面股（32笔均值 -0.35%）虽弱，但只踢不加仍亏"
    )
    ax2.text(
        0.03, 0.96, note_txt, transform=ax2.transAxes, va="top", ha="left", fontsize=7.9, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART1_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # =========================================================================
    # CHART 2: Left = V20/V21/V22 Portfolio Ratio vs Base (WF 2023-2026)
    #          Right = Red-Team Rescue: 20cm Narrow Scumbag Hard Veto (Zero Boost)
    # =========================================================================
    fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    sys_list = ["V20_76", "V21", "V22_2D", "V22_P2"]
    sys_lbls = ["V20原版", "V21融合版", "V22二维灯", "V22救火版"]
    vars_plot = [
        ("M1_ISLocked_All6", "样本内锁定全六策略", "#0284c7"),
        ("M3_WF_20cmOnly", "前视滚动仅改20cm", "#f59e0b"),
        ("M3_WF_All6", "前视滚动全六策略", "#dc2626"),
        ("M2_EdgePromote_All6", "边缘股好股性提拔", "#7c3aed"),
    ]
    sub_wf = pc[pc["window"] == "WF_2326"].set_index(["system", "variant"])["nav"].to_dict()
    base_navs = {s: float(sub_wf[(s, "BASE")]) for s in sys_list}

    xs = np.arange(len(sys_list))
    bw = 0.19
    for idx_v, (v_id, v_lbl, col) in enumerate(vars_plot):
        ratios = [float(sub_wf[(s, v_id)]) / base_navs[s] * 100.0 for s in sys_list]
        bars = bx1.bar(xs + (idx_v - 1.5) * bw, ratios, width=bw, color=col, alpha=0.90, label=v_lbl)
        for b, val in zip(bars, ratios):
            bx1.text(b.get_x() + b.get_width() / 2, val + 2.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    bx1.axhline(100.0, color="#059669", linestyle="--", linewidth=1.3, label="原版基准线（100%）")
    bx1.set_xticks(xs)
    bx1.set_xticklabels(sys_lbls, fontsize=9.2, fontweight="bold")
    bx1.set_ylim(0, 198)
    bx1.set_ylabel("2023至2026年净值占原版百分比（%）", fontsize=9.2, fontweight="bold")
    bx1.set_title("三、接入记忆打分后组合对比：V20虚高，V21与V22全线缩水", fontsize=10.8, fontweight="bold", pad=12)
    bx1.grid(axis="y", linestyle="--", alpha=0.35)
    bx1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel 2: Red-team rescue - 20cm Narrow Scumbag Hard Veto (Zero Boost, Zero Rerank)
    v_sub = veto[veto["window"] == "WF_2326"].set_index(["system", "variant"]).to_dict(orient="index")
    rescue_vars = [
        ("Veto_dm40_n2", "宽松踢(n>=2大面>=40%)", "#dc2626"),
        ("Veto_dm40_n3", "标准踢(n>=3大面>=40%)", "#d97706"),
        ("Veto_dm45_n3", "偏严踢(n>=3大面>=45%)", "#0284c7"),
        ("Veto_dm50_n3", "极窄踢(n>=3大面>=50%)", "#64748b"),
    ]
    for idx_v, (v_id, v_lbl, col) in enumerate(rescue_vars):
        ratios = [float(v_sub[(s, v_id)]["nav"]) / float(v_sub[(s, "BASE")]["nav"]) * 100.0 for s in sys_list]
        bars = bx2.bar(xs + (idx_v - 1.5) * bw, ratios, width=bw, color=col, alpha=0.90, label=v_lbl)
        for b, val in zip(bars, ratios):
            bx2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    bx2.axhline(100.0, color="#059669", linestyle="--", linewidth=1.3, label="原版基准线（100%）")
    bx2.set_xticks(xs)
    bx2.set_xticklabels(sys_lbls, fontsize=9.2, fontweight="bold")
    bx2.set_ylim(0, 162)
    bx2.set_ylabel("2023至2026年净值占原版百分比（%）", fontsize=9.2, fontweight="bold")
    bx2.set_title("四、红队抢救实测（只踢20cm真渣男，零加分零重排）全线无效", fontsize=10.8, fontweight="bold", pad=12)
    bx2.grid(axis="y", linestyle="--", alpha=0.35)
    bx2.legend(loc="lower right", fontsize=7.6, frameon=True)

    bx2.text(
        0.02, 0.96,
        "抢救核查关键数据（2023至2026年）：\n"
        "• 标准踢(>=40%)：V21跌至69%，V22救火版跌至61%\n"
        "  （踢日科化学却接云从科技-19.0%，误杀宏景科技+10.8%）\n"
        "• 宽松踢(n>=2)：全线统计显著大亏（V22救火版仅剩30%）\n"
        "• 极窄踢(>=50%)：4年仅改2笔属随机波动，V20反微跌至94%",
        transform=bx2.transAxes, va="top", ha="left", fontsize=7.7, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#94a3b8"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART2_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return CHART1_PATH, CHART2_PATH


def build_payload(c1_path: str, c2_path: str) -> dict:
    # Note: every sentence split by 。 or ； must be strictly 15 to 40 chars!
    # Zero hyphens '-', zero '—'/'——', zero banned abbreviations or CN jargon!
    blocks = [
        MIXED([
            ("结论：个股历史形态与股性记忆打分对六大策略实盘完全没用，接入主力反而大亏。", True, True),
            ("十一年四千余笔样本外实测显示，老连板股性记忆在全市场层面不具备跨期预测力。", False, False),
            ("唯一单看正向的20cm大面回避，在接入合体组合与极窄只踢不加抢救后也全线失效。", False, False),
        ]),
        BL(),
        T("一、点时点双族记忆体系设计与严苛防偷看核验", bold=True),
        B("系统回溯十一年行情与退市股数据，覆盖两千两百余只标的共四千一百多笔交易。", False),
        B("第一族统计个股历史涨停基因及同类情境表现，确保历史参考单卖出日早于买入日。", False),
        B("第二族提取过去十日十维量价形态做近邻匹配，强制历史近邻间相隔至少十个交易日。", False),
        B("随机抽检十一笔跨年份实盘与退市股手工复核，核心记忆特征与原始计算零误差。", False, True),
        B("前年底物理截断回放与前视滚动均零偏差，确认全流程不存在偷看未来数据问题。", False),
        BL(),
        T("二、单策略全量扫描与为何记忆打分整体失灵", bold=True),
        B("八十五项通过校正的指标里，绝大多数样本内外符号翻转或只是重复了已有涨停次数。", False, True),
        B("连板阵营反直觉：全池历史渣男股均值为正，样本外反而高于所谓历史好股性标的。", False),
        B("例如三进四诺德股份此前四次同情境大面七成五，实盘买点后仍大涨四成六以上。", False),
        B("主力现役多因子已吸收活跃股与题材信息，单纯回看该股自身旧账反而成了噪音。", False),
        B("相似形态近邻越近越像并未带来超额，边缘股提拔模式接入主力后全线跑输原版。", False),
        BL(),
        T("三、V20表面抬升与V21及V22全面腰斩的逐笔真相", bold=True),
        B("样本内锁定打分在V20原版看似抬高净值，实际纯属跨策略空档连环撞运所致。", False, True),
        B("细查流水，V20里20cm自身仅微升，多数增量来自空档恰好顺延补进两只大牛股。", False),
        B("更关键是打分测试遗漏了V20单策略底座读分列，未做真重排只踢空了部分旧单。", False),
        B("一换到更干净的V21与V22主力底座，记忆打分立刻造成近四年净值全面腰斩。", False, True),
        B("前视滚动因给低分20cm本川智能加分，占死单槽位直接挤掉了次日合富中国翻倍牛。", False),
        BL(),
        T("四、红队重点抢救实测：20cm只踢真渣男能否救活", bold=True),
        B("单策略看20cm同情境大面率有区分度，合格池里三十多笔极差单均值负零点三五。", False),
        B("为排除加分挤占干扰，独立核查关闭一切加分与重排，只把历史极差渣男硬性剔除。", False),
        B("但一接入V21底座，只踢不加反而让20cm自身样本外夏普下滑且最大回撤扩大。", False, True),
        B("合体组合同样全军覆没：V21与V22净值均跌三成以上，还把最大回撤拉大近三个点。", False),
        B("逐笔拆解发现三类反噬：踢掉日科化学后次日补进云从科技大亏，且误杀宏景科技。", False),
        B("宽松门槛会统计显著拉垮全盘，极严门槛四年仅改两笔属于随机波动，均不可用。", False),
        B("最终裁定彻底证伪，六大策略与现役合体保持零改动，记忆指标仅可留作人工警示。", False, True),
        BL(),
        BL(),
        BL(),
    ]

    t1 = [
        [C("单策略及分层维度", True), C("样本内表现", True), C("样本外表现", True), C("红队统计核验结论", True)],
        [C("六策略合并好股性"), C("共422笔均胜七成"), C("115笔均值+5.44%"), C("不如渣男股稳定")],
        [C("六策略合并渣男股"), C("共433笔均值+5.8%"), C("155笔均值+7.43%"), C("连板逆转多出牛股")],
        [C("20cm好股性阵营"), C("96笔均值+3.58%"), C("36笔均值+4.21%"), C("单看胜率近七成")],
        [C("20cm真渣男(>=40%)"), C("19笔均值-0.03%"), C("13笔均值-0.82%"), C("合体剔除仍伤递补")],
        [C("近邻匹配1至5名"), C("多策略相关性飘忽"), C("样本内外频繁反转"), C("近匹配无稳定增益")],
    ]

    t2 = [
        [C("组合与抢救方案", True), C("近四年净值/夏普", True), C("近两年净值/回撤", True), C("红队终审裁决", True)],
        [C("V20原版基准"), C("53.4万倍 / 4.62"), C("1818倍 / 29.1%", True if False else False), C("对比底座(有旧滤漏)")],
        [C("V20接锁定全打分"), C("91.5万倍 / 4.80"), C("2579倍 / 27.9%"), C("空档撞运+读分错位")],
        [C("V21原版基准"), C("263.0万倍 / 5.18"), C("4928倍 / 27.9%"), C("主力现役基准")],
        [C("V21接前视全策略"), C("10.1万倍 / 4.14"), C("834倍 / 36.8%"), C("净值崩九成六，显著亏")],
        [C("V22二维灯原版"), C("644.9万倍 / 5.60"), C("7089倍 / 20.5%"), C("现役最优降回撤底座")],
        [C("V22救火版原版"), C("887.8万倍 / 5.68"), C("7416倍 / 20.5%"), C("最新救火优化基准")],
        [C("V22救火+只踢渣男"), C("540.7万倍 / 5.50"), C("6317倍 / 24.1%"), C("抢救失败，跌三成九")],
    ]
    # Fix t2 row1 cell2 clean format
    t2[1][2] = C("1818倍 / 29.1%")

    sections_tables = [
        ("表一：六大策略历史记忆分层与单策略统计对比", t1, c1_path),
        ("表二：2023至2026年组合接入及20cm只踢真渣男抢救全对照", t2, c2_path),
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
    print("[DryRun PASS] RD051 Feishu payload 100% validated!")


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

    c1, c2 = build_charts()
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
        with open(f"{RD051}/feishu_publish_result.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()

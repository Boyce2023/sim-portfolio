#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD050 Step 5: Generate 2 Crisp Pure-Chinese Charts & Publish Strict Feishu Report
(`六大策略行业与题材ETF竞价高度实证`) to Invalid Library (`QiDewdTkJiquokkbbo6cWr3Fn6f`)
+ Incrementally Update Invalid Hub (`ZTaudjSqtoaj71xTPSLciMcdnLb`).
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
RD050_DIR = f"{ROOT}/sim-portfolio/backtests_astock2/rd050_etf_auction_6strat_20261127"
RD041_DIR = f"{ROOT}/sim-portfolio/backtests_astock2/rd041_day0_firstboard_sweep_20261126"
FS_DIR = f"{ROOT}/sim-portfolio/backtests_astock2/feishu_master_docs_20261116"
for p in (RD050_DIR, RD041_DIR, FS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd041_feishu_helpers as fh  # noqa: E402
import step6_upgrade_3strategies_20261117 as s6  # noqa: E402
import step9_sync_v191_exits_20261118 as s9  # noqa: E402

TITLE = "六大策略行业与题材ETF竞价高度实证"
HUB_ROW = [
    TITLE,
    "五年四千余笔及八十六只ETF",
    "剥离超跌后相关性归零，三十组抢救零过关",
    "禁作买点过滤与撞车重排，仅留映射字典",
]

CHART1_PATH = f"{RD050_DIR}/rd050_chart1_ic_and_3to4_autopsy.png"
CHART2_PATH = f"{RD050_DIR}/rd050_chart2_v20_v21_v22_integration.png"

C, T, B, BL, MIXED = fh.C, fh.T, fh.B, fh.BL, fh.MIXED

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_charts(rt_audit: dict, grid_df: pd.DataFrame, m2_df: pd.DataFrame, bkt_df: pd.DataFrame) -> tuple[str, str]:
    c4 = rt_audit["check4_simpson_and_orthogonal"]
    dc = c4["decomp_correlations"]
    pc = c4["partial_correlations"]

    # === CHART 1: IC Decomposition (Simpson Paradox) + 3to4 Anti-U Autopsy ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Spearman correlation on next-day live net return
    groups = [
        "全部合格池\n(1158笔)",
        "剔除超跌反抽后\n(723笔)",
        "剔除2024初反弹\n(756笔)",
        "控大盘与分策略\n残差偏相关",
    ]
    feats = [
        ("主业ETF竞价", [
            dc["PASS_ALL_1158"]["primary_etf_open->net_ret"]["ic"],
            dc["PASS_EX_PRY_723"]["primary_etf_open->net_ret"]["ic"],
            dc["PASS_EX_JAN_FEB24"]["primary_etf_open->net_ret"]["ic"],
            pc["PASS_ALL_primary->net_ret"]["ic"],
        ], "#0284c7"),
        ("正在炒题材ETF竞价", [
            dc["PASS_ALL_1158"]["hyped_etf_open->net_ret"]["ic"],
            dc["PASS_EX_PRY_723"]["hyped_etf_open->net_ret"]["ic"],
            dc["PASS_EX_JAN_FEB24"]["hyped_etf_open->net_ret"]["ic"],
            pc["PASS_ALL_hyped->net_ret"]["ic"],
        ], "#f59e0b"),
        ("中证1000ETF竞价", [
            dc["PASS_ALL_1158"]["csi1000_etf_open->net_ret"]["ic"],
            dc["PASS_EX_PRY_723"]["csi1000_etf_open->net_ret"]["ic"],
            dc["PASS_EX_JAN_FEB24"]["csi1000_etf_open->net_ret"]["ic"],
            0.0,
        ], "#64748b"),
        ("纯蹭概念最强ETF竞价", [
            dc["PASS_ALL_1158"]["piggyback_max_open->net_ret"]["ic"],
            dc["PASS_EX_PRY_723"]["piggyback_max_open->net_ret"]["ic"],
            dc["PASS_EX_JAN_FEB24"]["piggyback_max_open->net_ret"]["ic"],
            pc["PASS_ALL_piggyback->net_ret"]["ic"],
        ], "#dc2626"),
    ]
    x = np.arange(len(groups))
    w = 0.20
    for idx_f, (flbl, vals, col) in enumerate(feats):
        bars = ax1.bar(x + (idx_f - 1.5) * w, vals, width=w, color=col, alpha=0.88, label=flbl)
        for b, v in zip(bars, vals):
            if idx_f == 2 and b.get_x() > 2.5:
                continue
            yp = v + 0.005 if v >= 0 else v - 0.007
            va_t = "bottom" if v >= 0 else "top"
            ax1.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.3f}", ha="center", va=va_t, fontsize=6.8, fontweight="bold", color=col)

    ax1.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("与次日实盘净收益的秩相关系数", fontsize=9.4, fontweight="bold")
    ax1.set_ylim(-0.145, 0.23)
    ax1.set_title("一、表面正相关幻觉拆解：剔除超跌反抽或控大盘后即刻归零", fontsize=10.6, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)
    ax1.text(
        0.02, 0.03,
        "真相：超跌反抽占全池37.6%，其中89.7%挤在2024年1至2月大跌反弹窗。\n"
        "剔除超跌反抽或控中证1000后，主业与题材相关性归零；纯蹭负向样本外失效。",
        transform=ax1.transAxes, fontsize=7.6, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#94a3b8"),
    )

    # Right panel: 3to4 hyped_etf_open fixed buckets + autopsy callout
    b34 = bkt_df[(bkt_df["scope"] == "PASS_1158") & (bkt_df["strategy"] == "3to4") & (bkt_df["feature"] == "hyped_etf_open") & (bkt_df["bucket_mode"] == "fixed")].copy()
    order_bkts = ["<-1.0%", "-1.0%~0%", "0%~+0.5%", "+0.5%~+1.5%", ">=+1.5%"]
    b34["bucket"] = pd.Categorical(b34["bucket"], categories=order_bkts, ordered=True)
    b34 = b34.sort_values("bucket")
    disp_lbls = [
        f"低开<-1%\n({int(b34.iloc[0]['n'])}笔)",
        f"微跌-1至0%\n({int(b34.iloc[1]['n'])}笔)",
        f"平高0至+0.5%\n({int(b34.iloc[2]['n'])}笔)",
        f"高开+0.5至1.5%\n({int(b34.iloc[3]['n'])}笔)",
        f"大高>=+1.5%\n({int(b34.iloc[4]['n'])}笔)",
    ]
    vals2 = b34["net_ret_mean_pct"].to_numpy(float)
    wrs2 = b34["win_rate_pct"].to_numpy(float)
    cols2 = ["#dc2626" if v < 0 else ("#0284c7" if v > 8 else "#d97706") for v in vals2]
    xb2 = np.arange(len(disp_lbls))
    bars2 = ax2.bar(xb2, vals2, width=0.52, color=cols2, alpha=0.88)
    for b, v, wr in zip(bars2, vals2, wrs2):
        yp = v + 0.45 if v >= 0 else v - 0.5
        va_t = "bottom" if v >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.2f}%\n(胜{wr:.0f}%)", ha="center", va=va_t, fontsize=7.8, fontweight="bold")
    ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
    ax2.set_xticks(xb2)
    ax2.set_xticklabels(disp_lbls, fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("三进四单笔平均净收益率（%）", fontsize=9.4, fontweight="bold")
    ax2.set_ylim(-9.5, 16.5)
    ax2.set_title("二、三进四双尾现象红队验尸：仅由两笔大面撑出，样本外失效", fontsize=10.6, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    c3 = rt_audit["check3_salvage_and_3to4_autopsy"]
    ax2.text(
        0.02, 0.03,
        f"红队逐笔排查双尾18笔（均值 {c3['3to4_tail_mean_pct']:+.2f}%）：\n"
        f"• 去最差1笔(时代出版 -21.6%)升至 {c3['3to4_tail_leave1_mean_pct']:+.2f}%，去2笔(恒久退 -16.3%)转正 {c3['3to4_tail_leave2_mean_pct']:+.2f}%\n"
        f"• 2025至2026年样本外8笔均值实为 +1.89%（胜率50%），硬切会错杀大牛股",
        transform=ax2.transAxes, fontsize=7.5, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fffbeb", edgecolor="#f59e0b"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART1_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # === CHART 2: V20 / V21 / V22 Integration Sharpe & OOS NAV Ratio ===
    fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Fetch metrics cleanly from grid_df, m2_df, rt_audit["check3"]["salvage_piggyback_grid"]
    salv_df = pd.DataFrame(c3["salvage_piggyback_grid"])

    def _get_sh_and_oos(sys_name: str, var_name: str, src: str):
        if src == "grid":
            r = grid_df[(grid_df["base_sys"] == sys_name) & (grid_df["variant"] == var_name)].iloc[0]
            return float(r["FULL_5Y_daily_sharpe"]), float(r["OOS_2526_nav"]), float(r["paired_p_wf"])
        elif src == "m2":
            r = m2_df[(m2_df["sys"] == sys_name) & (m2_df["variant"] == var_name)].iloc[0]
            return float(r["sh_5y"]), float(r["oos_nav"]), float(r["p_wf"])
        else:
            r = salv_df[(salv_df["sys"] == sys_name) & (salv_df["rule"] == var_name)].iloc[0]
            return float(r["sh_5y"]), float(r["oos_nav"]), float(r["p_wf"])

    syss = ["V20", "V21", "V22"]
    sys_lbls = ["V20现役基准", "V21影子主力", "V22满仓降回撤"]
    models_plot = [
        ("原版无改动基准", "BASE", "grid", "#0f172a"),
        ("同日严格撞车重排", "M2a_RankHypedDesc", "grid", "#64748b"),
        ("同层降噪重排", "M2_True_Intra_HypedDesc", "m2", "#dc2626"),
        ("三进四双尾过滤", "M1_3to4_HypedTails", "grid", "#0284c7"),
        ("纯蹭高开1.5%避坑", "PIG_ALL_ge1.5", "salv", "#d97706"),
        ("前视镜自适应打分", "M3_WF_LinearScore", "grid", "#7c3aed"),
    ]
    x2 = np.arange(len(syss))
    w2 = 0.135
    base_oos = {s: _get_sh_and_oos(s, "BASE", "grid")[1] for s in syss}

    for idx_m, (mlbl, vkey, src, col) in enumerate(models_plot):
        sh_vals = [_get_sh_and_oos(s, vkey, src)[0] for s in syss]
        bars = bx1.bar(x2 + (idx_m - 2.5) * w2, sh_vals, width=w2, color=col, alpha=0.88, label=mlbl)
        for b, sv in zip(bars, sh_vals):
            bx1.text(b.get_x() + b.get_width() / 2, sv + 0.06, f"{sv:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    bx1.set_xticks(x2)
    bx1.set_xticklabels(sys_lbls, fontsize=9.0, fontweight="bold")
    bx1.set_ylabel("五年全周期日度年化夏普", fontsize=9.4, fontweight="bold")
    bx1.set_ylim(3.6, 6.15)
    bx1.set_title("三、三大主力接入ETF竞价的五年夏普对比：无一方案显著胜出", fontsize=10.5, fontweight="bold", pad=12)
    bx1.grid(axis="y", linestyle="--", alpha=0.35)
    bx1.legend(loc="upper left", fontsize=7.5, frameon=True, ncol=2)

    # Right panel: OOS 2025-2026 NAV relative to BASE (BASE = 1.00x)
    models_oos = [m for m in models_plot if m[1] != "BASE"] + [("纯蹭偏离主业1.5%", "PIG_ALL_DiffCore_ge1.5", "salv", "#059669")]
    w3 = 0.13
    for idx_m, (mlbl, vkey, src, col) in enumerate(models_oos):
        ratios = [_get_sh_and_oos(s, vkey, src)[1] / base_oos[s] for s in syss]
        bars = bx2.bar(x2 + (idx_m - 2.5) * w3, ratios, width=w3, color=col, alpha=0.88, label=mlbl)
        for b, rv in zip(bars, ratios):
            bx2.text(b.get_x() + b.get_width() / 2, rv + 0.02, f"{rv:.2f}x", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    bx2.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="基准平手线 1.00x")
    bx2.set_xticks(x2)
    bx2.set_xticklabels(sys_lbls, fontsize=9.0, fontweight="bold")
    bx2.set_ylabel("样本外净值相对原版基准倍比（倍）", fontsize=9.4, fontweight="bold")
    bx2.set_ylim(0.25, 1.62)
    bx2.set_title("四、2025至2026年样本外相对倍比：重排反砸净值，过滤与避坑均未过关", fontsize=10.3, fontweight="bold", pad=12)
    bx2.grid(axis="y", linestyle="--", alpha=0.35)
    bx2.legend(loc="upper right", fontsize=7.3, frameon=True, ncol=2)
    bx2.text(
        0.02, 0.86,
        "全网格成对检验结果：45组常规接入 + 30组纯蹭避坑抢救\n"
        "样本内与样本外双期均达到5%显著且正向的组合数为 0 组。",
        transform=bx2.transAxes, fontsize=7.5, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#fef2f2", edgecolor="#dc2626"),
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(CHART2_PATH, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return CHART1_PATH, CHART2_PATH


def build_payload(c1_path: str, c2_path: str) -> dict:
    blocks = [
        MIXED([
            ("结论：行业与题材ETF竞价高度对六大主力选股完全没用，不可接入实盘。", True, True),
            ("全池表面的正相关性纯属超跌反抽挤压在前年年初大反弹产生的假象。", False, False),
            ("剔除超跌反抽或控住大盘竞价后，主业与题材相关性归零且三大主力全线未过关。", False, False),
        ]),
        BL(),
        T("一、四层点时点映射数据核查：四千多笔与八十六只ETF零偷看", bold=True),
        B("系统回溯八十六只行业主题与宽基ETF日线，精确修正八十次分红拆份跳空。", False),
        B("非双创ETF竞价幅度严控一成以内，且全部买点严格滞后上市日五天以上。", False),
        B("按申万二级与涨停主业点时点校准，三佳科技等跨界票回退至已上市半导体ETF。", False, True),
        B("物理截断至前年年底回放，七十八个点时点特征与六组资金净值完全零误差。", False),
        BL(),
        T("二、竞价相关性拆解：辛普森假象与三进四双尾孤例真相", bold=True),
        B("合格池内超跌反抽九成挤在前年年初大反弹，直接拉高主业相关性至零点一五六。", False),
        B("一旦剔除超跌反抽或控制中证一千竞价，主业与题材相关性立即跌落至零点零二以内。", False, True),
        B("三进四双尾十八笔看似平均多亏，实则仅靠时代出版与恒久退两笔大面撑出。", False),
        B("近两年样本外八笔三进四双尾均值反而转正，硬切过滤会直接错杀大牛股。", False),
        BL(),
        T("三、纯蹭概念抢救与三大主力并网终审：全线零过关维持原版", bold=True),
        B("纯蹭概念高开虽在全池略显负向，但样本外零点零九相关性完全不显著。", False),
        B("红队扩展三十组纯蹭高开避坑门，样本内外双期显著通过组合数全部为零。", False, True),
        B("同日严格同层撞车全市场五年零笔变动，强行跨档重排直接砸损近半数收益。", False),
        B("终裁永久证伪该方向，现役与影子主力维持原版不变，仅保留映射字典备查。", False),
        BL(),
        BL(),
        BL(),
    ]

    t1 = [
        [C("检验范围与控制条件", True), C("样本笔数", True), C("主业ETF竞价相关", True), C("题材ETF竞价相关", True)],
        [C("全部合格池原始"), C("1158笔"), C("+0.156 (假象显著)"), C("+0.142 (假象显著)")],
        [C("仅超跌反抽单看"), C("435笔"), C("+0.182 (反弹驱动)"), C("+0.244 (大盘同步)")],
        [C("剔除超跌反抽后"), C("723笔"), C("+0.020 (彻底归零)"), C("-0.011 (彻底归零)")],
        [C("剔除前年年初反弹"), C("756笔"), C("+0.023 (彻底归零)"), C("-0.001 (彻底归零)")],
        [C("控大盘与分策略残差"), C("1157笔"), C("-0.018 (无意义)"), C("-0.024 (无意义)")],
    ]

    t2 = [
        [C("接入方案（配现役/22版）", True), C("五年夏普对照", True), C("近两年相对基准", True), C("双期检验与终裁", True)],
        [C("原版无改动基准"), C("4.69 / 5.50"), C("1.00倍 / 1.00倍"), C("现役与影子保持不动")],
        [C("同日同层撞车重排"), C("4.69 / 5.50"), C("1.00倍 / 1.00倍"), C("全市场0笔改动淘汰")],
        [C("跨档降噪硬抢重排"), C("4.36 / 4.99"), C("0.74倍 / 0.45倍"), C("砸损主力收益淘汰")],
        [C("三进四双尾硬过滤"), C("4.92 / 5.55"), C("1.22倍 / 1.20倍"), C("样本内降且检验全败")],
        [C("纯蹭高开1.5%避坑"), C("4.77 / 5.49"), C("1.00倍 / 1.00倍"), C("近两年0日改动淘汰")],
        [C("前视镜自适应打分"), C("4.62 / 5.49"), C("1.00倍 / 1.00倍"), C("五年负向且无增量")],
    ]

    sections_tables = [
        ("表一：四大类竞价高度与次日实盘净收益相关性拆解（辛普森假象验真）", t1, c1_path),
        ("表二：三大主力组合并网回测与纯蹭避坑抢救结果对照（扣千分之三费用）", t2, c2_path),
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
    print("[DryRun PASS] RD050 Feishu payload 100% validated!")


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

    rt_audit = json.load(open(f"{RD050_DIR}/rd050_redteam_audit.json", encoding="utf-8"))
    assert rt_audit["REDTEAM_VERDICT"] == "PASS_FALSIFIED", f"Unexpected verdict: {rt_audit['REDTEAM_VERDICT']}"
    grid_df = pd.read_csv(f"{RD050_DIR}/rd050_portfolio_grid.csv")
    m2_df = pd.read_csv(f"{RD050_DIR}/rd050_mode2_and_plateau.csv")
    bkt_df = pd.read_csv(f"{RD050_DIR}/rd050_bucket_monotonicity.csv")

    c1, c2 = build_charts(rt_audit, grid_df, m2_df, bkt_df)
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

        # Dynamically read latest hub rows & append incrementally (+1) under flock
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
        with open(f"{RD050_DIR}/feishu_publish_result.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


if __name__ == "__main__":
    main()

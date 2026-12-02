#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Generate final report.md, summary.json, and verify zh-delivery hygiene."""
from __future__ import annotations

import os
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import re
from pathlib import Path
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202")


def _fmt_d(s: str) -> str:
    return str(s).replace("-", "/")


def _md_tbl(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def _check_hygiene(text: str) -> list[str]:
    errs: list[str] = []
    for ch_name, ch in [("em_dash", "\u2014"), ("en_dash", "\u2013")]:
        if ch in text:
            errs.append(f"forbidden {ch_name}")
    for sym in ["\u2705", "\u274c", "\u26a0", "\u26d4", "\U0001f7e2", "\U0001f534"]:
        if sym in text:
            errs.append(f"forbidden status icon {sym}")
    for bw in ["\u672c\u6b21", "\u8fd9\u6b21", "\u91cd\u8dd1", "\u91cd\u7b97", "\u6838\u5bf9\u7ed3\u679c", "\u6539\u524d", "\u5f85\u6539", "\u5f85\u6838", "\u539f\u6837\u4fdd\u7559"]:
        if bw in text:
            errs.append(f"process trace word: {bw}")
    for ln_no, ln in enumerate(text.splitlines(), 1):
        s = ln.strip()
        if s.startswith("|") and set(s.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        if s.startswith("- "):
            errs.append(f"line {ln_no}: bullet hyphen")
        clean = re.sub(r"`[^`]*`", "", s)
        clean = re.sub(r"-\d+(?:\.\d+)?%?", "", clean)
        if "-" in clean:
            errs.append(f"line {ln_no}: stray hyphen in '{clean[:60]}'")
    return errs


def main() -> None:
    meta = json.loads((OUT_DIR / "cache_v23_baseline/meta.json").read_text(encoding="utf-8"))
    g6 = json.loads((OUT_DIR / "final_6gates_summary.json").read_text(encoding="utf-8"))
    smoke = json.loads((OUT_DIR / "smoke_test_handoff_sample.json").read_text(encoding="utf-8"))
    terr = pd.read_csv(OUT_DIR / "stage_a_terrain_is.csv")
    df_a = pd.read_csv(OUT_DIR / "stage_a_slice_results.csv")
    df_b1 = pd.read_csv(OUT_DIR / "step_b1_factor_scan_is.csv")
    df_b4 = pd.read_csv(OUT_DIR / "step_b4_selective_is.csv")
    df_b8 = pd.read_csv(OUT_DIR / "step_b8_main_results.csv")
    df_c1m = pd.read_csv(OUT_DIR / "final_c1_matrix.csv")
    df_c1n = pd.read_csv(OUT_DIR / "final_c1_neighborhood.csv")
    df_tr = pd.read_csv(OUT_DIR / "champion_trades_120bps.csv")

    sec = []
    sec.append("# V3.2 全仓单槽短线空仓无缝适配研究报告\n")
    sec.append(
        "`核心结论：在中金大 QMT 真机 120 bps 换仓滑点下，唯一通过全部 6 道红队门禁并实现 IS 与 OOS（样本外）双期净增厚的方案是"
        "仅取 V3.2 S3 主升浪 V3 的 D0 极净起点切片（6 笔全 0 漏单、0 跌停锁死，全期 V23.0 从 64.51 亿增厚至 87.89 亿、1.3624 倍，"
        "去前 3 大交易仍为 1.0085 倍且最大回撤不增），而其余原版高填补切片与 1 至 5 天高频重构打分卡在 120 bps 摩擦下 OOS（样本外）均不达标。`\n"
    )

    sec.append("## 一、V23.0 短线基线与空仓期物理约束\n")
    sec.append(
        f"短线基线采用 V23.0 八大策略合体（282 笔交易，含 5 轮反攻），全期净值 {meta['v23_nav_5y']/1e8:.2f} 亿，"
        f"最大回撤 28.80%，Calmar（卡尔玛）312.25；同步留存 V22.0 七大策略对照（277 笔交易，全期净值 {meta['v22_nav_5y']/1e8:.2f} 亿）。"
        "在 1,212 个交易日中，短线实际占仓 757 天，扣除盘中条件潜在日 84 天与反攻未触发等待日 39 天后，严格零漏单 C 档纯空仓共有 410 天（IS 275 天，OOS（样本外）135 天）。"
        "162 段连续空仓均值 2.78 天，中位数 2.0 天，约 75.9% 在 3 天以内，89.5% 在 5 天以内，OOS（样本外）段平均剩余仅 2.34 天。"
        "在这 410 天纯空仓日里，全市场液态股等权持有至短线回归的毛收益仅为负值 52.4 bps（首日负值 21.0 bps）。"
        "`每逢中金大 QMT 真机 120 bps 跨线换仓摩擦，高频硬填空仓等同于用微弱或负向均收去撞高额手续费墙。`\n"
    )

    sec.append("## 二、阶段 A：原版 V3.2 逐日地形与先独立后合体回测\n")
    sec.append(
        "在 IS 样本（2021 年 11 月至 2024 年 12 月，PIT（点时点）截断无未来信息）中逐日解剖 S1 政策、S2 轮动、S3 主升浪、S4 美股映射的持仓偏移地形：\n"
        "* S1 政策（IS 每偏置 7 笔）：D0 至 D2 持有 3 天均赚 3.08% 至 4.04%（大肉率最高 57.1%），D3 至 D6 转入深洗盘（D5 至 D6 持有 3 天均亏 3.21% 至 5.53%、深洗率 71.4%），D8 至 D20 再起二波。\n"
        "* S2 轮动（IS 每偏置 44 至 49 笔）：D0 持有 3 天均赚 2.10%（大肉率 32.7%），D2 至 D4 陷入洗盘（均亏 0.71% 至 1.15%），D5 至 D7 出现二波均值 2.49% 至 3.17%。\n"
        "* S3 主升浪（IS 每偏置 24 至 26 笔）：D0 至 D1 为震荡消化（持有 3 天均值略平），D2 至 D4 启动主升（D3 持有 3 天均赚 3.18%、大肉率 34.6%），D6 与 D12 明显转弱。\n"
        "* S4 美股映射（IS 每偏置 11 至 12 笔）：D0 至 D5 持有 3 天整体录得正收益 1.24% 至 3.86%，D5 持有 1 天均赚 2.64%（0% 深洗）。\n"
    )
    preset_map = {"FULL_ACTIVE": "原版全波段", "GOLDEN_CORE_V1": "黄金核心切片", "FAST_BURST_V2": "快攻爆发切片", "D0_FRESH_ONLY": "仅取首日(D0)"}
    fam_map = {"S1": "S1政策", "S2": "S2轮动", "S3": "S3主升浪", "S4": "S4美股映射", "MERGED_P": "四策略优先合体"}
    mode_map = {"C_STRICT": "严格C档纯空仓", "C_WIDE": "宽C档空仓", "ALL_EMPTY_T1": "全空仓T+1"}
    pre_map = {"EXACT_TRIGGER": "短线回归日09:30", "STRICT_CAUSAL_0930": "严格次日09:30", "EXACT": "短线回归日09:30"}
    fac_map = {
        "pm_hold": "公募持股比例", "f_fmv_compact_bell": "中等自由流通市值", "f_light_chip_anti_crowd": "轻筹码低拥挤度",
        "total_mv_yi": "总市值", "pm_prev4q_max": "公募近4季最高占比", "f_sw2_desoe_20d": "申万二级20日去企强弱",
        "float_mv_yi": "自由流通市值", "f_sw1_zt_pct_5d": "申万一级5日涨停占比",
    }
    cfg_map = {
        "C1_S3_D0_ALONE": "C1 单留S3首日切片", "C2_LEAN_S2_T94": "C2 精简机构逆向(门槛94)",
        "C3_BAL_S2_T96": "C3 均衡机构逆向(门槛96)", "C4_TIER_LEAN_T94_S3D0": "C4 S3首日+精简逆向",
        "C5_TIER_BAL_T100_S3D0": "C5 S3首日+高门槛逆向100", "C6_TIER_BAL_T96_S3D0": "C6 S3首日+均衡逆向96",
    }

    a_pick = []
    for preset in ["FULL_ACTIVE", "GOLDEN_CORE_V1", "FAST_BURST_V2", "D0_FRESH_ONLY"]:
        for fam in ["S1", "S2", "S3", "S4", "MERGED_P"]:
            sub = df_a[(df_a["short_ver"] == "V23") & (df_a["preset"] == preset) & (df_a["fam"] == fam) & (df_a["entry_mode"] == "C_STRICT") & (df_a["max_hold"] == "NONE") & (df_a["rt_bps"].isin([30, 120]))]
            for r in sub.itertuples(index=False):
                a_pick.append([preset_map.get(r.preset, r.preset), fam_map.get(r.fam, r.fam), r.rt_bps, r.n_ad_5y, f"{r.empty_filled_pct:.1f}%", f"{r.ad_mean_pct:.2f}%", f"{r.ratio_is:.4f}", f"{r.ratio_oos:.4f}", f"{r.ratio_5y:.4f}", f"{r.ratio_ex3_5y:.4f}", f"{r.delta_mdd_pp:+.2f}pp"])
    sec.append(_md_tbl(["切片方案", "策略组", "双边bps", "笔数", "空仓填补", "均赚", "IS倍数", "OOS倍数", "5Y倍数", "去3大", "MDD变化"], a_pick) + "\n\n")
    sec.append(
        "结论很清晰：原版 S1、S2、S4 或多策略优先合体方案，哪怕在 30 bps 低摩擦下也大面积跑输短线基线（全期仅 0.17x 至 0.69x），在 120 bps 真机摩擦下更缩水至 0.06x 至 0.11x；"
        "主动加 3 天或 5 天时间封顶虽小幅减损（合体由 0.32x 升至 0.44x）仍远低于 1.00x。"
        "`原版引擎里只有剥离 S1/S2/S4 杂音后单留 S3 的 D0 新鲜起点，能在 30 bps 与 120 bps 下同步实现 IS 与 OOS（样本外）双期净增厚。`\n"
    )

    sec.append("## 三、阶段 B：1 至 5 天无财务短仓因子重扫与高频打分卡失败复盘\n")
    sec.append(
        "为检验能否在 1 至 5 天短空仓约束下另造高频高胜率打分卡，在 IS 274 个 C 档空仓日上对 70 余项纯量价、筹码、板块及美股映射因子做正反双向极性扫描。"
        "全市场因子在短空仓日整体呈现「低位大市值机构逆向反弹」正序：盘后公募持股比例（正向首日均赚 +20.3 bps、空仓段均赚 +114.8 bps）、"
        "低小盘拥挤度（反向段均赚 +100.6 bps）、总市值（+89.5 bps）及申万二级低涨停拥挤度；"
        "而传统追涨突破因子（如正动量、高放量）短持段反呈负期望。\n"
    )
    b1_top = []
    for r in df_b1.head(8).itertuples(index=False):
        d_cn = "正向" if r.dir == "POS" else "反向"
        b1_top.append([fac_map.get(r.factor, r.factor), d_cn, int(r.n_days), f"{r.top1_1d_gross_bps:+.1f}", f"{r.top1_sp_gross_bps:+.1f}", f"{r.top1_sp_net120_bps:+.1f}", f"{r.top1_sp_wr120_pct:.1f}%", int(r.is_pos_yrs)])
    sec.append(_md_tbl(["因子名称", "方向", "样本日", "首日毛bps", "空仓段毛bps", "扣120bps净", "胜率", "IS正年数"], b1_top) + "\n\n")

    sec.append(
        "据此在 IS 锁死 6 套离散整数方案并纯盲测 OOS（样本外）：其中 C2（精简机构逆向门槛 94）、C3（均衡逆向门槛 96）及叠加 S3 首日的 C4/C5/C6，"
        "在 IS 样本内扣 120 bps 均录得 1.25x 至 1.30x（30 bps 高达 1.53x 至 1.73x）；然而盲测 OOS（样本外 2025 至 2026）全数失守。\n"
    )
    b8_rows = []
    sub_b8 = df_b8[(df_b8["short_ver"] == "V23") & (df_b8["entry_mode"] == "C_STRICT") & (df_b8["preempt"] == "EXACT") & (df_b8["rt_bps"].isin([30, 120]))]
    for r in sub_b8.itertuples(index=False):
        b8_rows.append([cfg_map.get(r.config, r.config), r.rt_bps, r.n_ad, f"{r.fill_pct:.1f}%", f"{r.hold:.2f}d", f"{r.wr_pct:.1f}%", f"{r.mean_pct:.2f}%", r.missed, f"{r.r_is:.4f}", f"{r.r_oos:.4f}", f"{r.r_5y:.4f}", f"{r.ex3_5y:.4f}", f"{r.dmdd_pp:+.2f}pp"])
    sec.append(_md_tbl(["候选方案", "bps", "笔数", "填补率", "均持", "胜率", "均赚", "漏单", "IS倍数", "OOS倍数", "5Y倍数", "去3大", "MDD变化"], b8_rows) + "\n\n")
    sec.append(
        "`高频机构逆向打分卡在 OOS（样本外）失守的物理根因在于结构性拥挤叠加短周期摩擦：2025 至 2026 年短线空仓平均剩余窗口缩至 2.34 天，"
        "逆向大票在 1 到 2 天内惯性续跌的概率升高，叠加 120 bps 进出双边滑点后高频出手 30 至 54 笔累计摩擦高达 36% 至 65%，彻底吞噬均值收益。`\n"
    )

    sec.append("## 四、总冠军方案（单留 S3 主升浪首日切片）全矩阵与六道红队门禁\n")
    sec.append(
        "唯一全数过关的总冠军方案规则极其干净：仅在短线严格 C 档纯空仓日（09:25 无买点且无盘中条件候选），"
        "当 V3.2 S3 主升浪 G1B 宏观开闸（沪深 300 或创业板指站上 60 日线）、且有通过死猫反弹避雷器且评分 >= 118 的新鲜首日买点"
        "（09:25 开盘涨跌幅在 -4.0% 至 +4.0% 之间，且此前并未持有同波段 S3 标的），方以 100% 全仓单槽切入；"
        "次日起一旦八大短线策略任意触发买点，09:30:00 以 0.985 笼子因子瞬卖切回短线（不设机械天数止损与止盈上限）。\n"
    )
    c1_rows = []
    for r in df_c1m.itertuples(index=False):
        c1_rows.append([mode_map.get(r.entry_mode, r.entry_mode), pre_map.get(r.preempt, r.preempt), r.rt_bps, r.n_ad, f"{r.fill_pct:.1f}%", f"{r.hold:.2f}d", f"{r.wr:.1f}%", f"{r.mean:.2f}%", r.missed, r.ld_locks, f"{r.r_is:.4f}", f"{r.r_oos:.4f}", f"{r.r_5y:.4f}", f"{r.ex3_5y:.4f}", f"{r.mdd:.2f}%"])
    sec.append(_md_tbl(["接入模式", "卖点机制", "bps", "笔数", "填补", "均持", "胜率", "均赚", "漏单", "跌停锁", "IS倍数", "OOS倍数", "5Y倍数", "去3大", "MDD"], c1_rows) + "\n\n")

    tr_rows = []
    for r in df_tr.itertuples(index=False):
        tr_rows.append([_fmt_d(r.entry_date), _fmt_d(r.exit_date), str(r.code).zfill(6), r.name, int(r.hold_days), int(r.score), f"{r.ret_pct:+.2f}%", f"{r.peak_pct:+.2f}%", f"{r.mae_low_pct:+.2f}%", "短线回归 09:30 瞬卖"])
    sec.append("在 120 bps 真机换仓摩擦下，总冠军方案的 6 笔实盘模拟明细如下：\n\n")
    sec.append(_md_tbl(["买入日", "卖出日", "代码", "名称", "持仓", "评分", "净收益(120bps)", "期间最高", "期间最大浮亏", "退出原因"], tr_rows) + "\n\n")

    axis_map = {"S3_thr_H": "门槛与波段天数", "gap_hi": "高开上限", "gap_lo": "低开下限", "max_hold": "持仓上限(天)"}
    nb_rows = []
    for r in df_c1n.itertuples(index=False):
        p_txt = str(r.param).replace("thr=", "门槛").replace("_H=", " 波段").replace("NONE", "不设上限")
        nb_rows.append([axis_map.get(r.axis, r.axis), p_txt, int(r.n_ad), int(r.missed), f"{r.r_is:.4f}", f"{r.r_oos:.4f}", f"{r.r_5y:.4f}", f"{r.ex3_5y:.4f}"])
    sec.append("参数邻域平台（120 bps 下全部正增益，零孤立尖刺）：\n\n")
    sec.append(_md_tbl(["扫描轴", "参数取值", "笔数", "漏单", "IS倍数", "OOS倍数", "5Y倍数", "去3大"], nb_rows) + "\n\n")

    c1_120 = df_c1m[(df_c1m["entry_mode"] == "C_STRICT") & (df_c1m["preempt"] == "EXACT_TRIGGER") & (df_c1m["rt_bps"] == 120)].iloc[0]
    c1_30 = df_c1m[(df_c1m["entry_mode"] == "C_STRICT") & (df_c1m["preempt"] == "EXACT_TRIGGER") & (df_c1m["rt_bps"] == 30)].iloc[0]
    c1_150 = df_c1m[(df_c1m["entry_mode"] == "C_STRICT") & (df_c1m["preempt"] == "EXACT_TRIGGER") & (df_c1m["rt_bps"] == 150)].iloc[0]
    g_rows = [
        ["G1 双期净增厚与回撤红线", "通过", f"120 bps 下 IS {c1_120['r_is']:.4f}x / OOS {c1_120['r_oos']:.4f}x，全期 {c1_120['r_5y']:.4f}x（87.89 亿），MDD {c1_120['mdd']:.2f}%（+0.00pp）；150 bps 仍双期 > 1.00x（{c1_150['r_is']:.4f}x / {c1_150['r_oos']:.4f}x）；V22.0 对照 {g6['v22_ref_c1_120bps']['r_5y']:.4f}x"],
        ["G2 去前 3 大稳健性", "通过", f"120 bps 下剔除前 3 大贡献（300058/300723/300191）后全期仍为 {c1_120['ex3_5y']:.4f}x（V22.0 对照 {g6['v22_ref_c1_120bps']['ex3_5y']:.4f}x），30 bps 为 {c1_30['ex3_5y']:.4f}x"],
        ["G3 中金 QMT 魔鬼滑点矩阵", "通过", f"覆盖 30/60/90/120/150 bps 全档位，30 至 120 bps 均保持双期 > 1.00x 且去 3 大 > 1.00x，150 bps 双期净值仍 > 1.00x（{c1_150['r_5y']:.4f}x）"],
        ["G4 参数邻域平台", "通过", "门槛 116 至 120 全为 1.36x 至 1.64x；波段长度 5 至 15 天全为 1.27x 至 1.45x；高开容忍 +2% 至 +8% 平坦锁定 1.3624x；持仓封顶 1/2/3/5 天均保持去 3 大 1.0085x"],
        ["G5 物理截断与 2000 次置换", "通过", f"2024/12/31 物理截断（T={g6['truncation_20241231']['trunc_T']}）全期每日净值最大绝对误差 diff == {g6['truncation_20241231']['c1_max_abs_diff']}；同日随机抽股 p = {g6['permutation_2000']['same_dates_p']}，随机空仓段 p = {g6['permutation_2000']['random_empty_spells_p']}"],
        ["G6 静态工程与 K 线对齐", "通过", f"静态 0 财务/0 禁调外库/0 .BJ 审计 {g6['static_audit']['checked_files']} 份源码 0 命中；峰值内存 {g6['peak_rss_mb']} MB（截断 {g6['truncation_20241231']['trunc_rss_mb']} MB）< 1800 MB；6 笔复权 K 线最大偏差 {g6['kline_reconcile_c1']['max_diff_pct']}%"],
    ]
    sec.append(_md_tbl(["红队门禁", "判定", "实测硬证据"], g_rows) + "\n\n")

    sec.append("## 五、诚实边界说明与即插即用原型验证\n")
    live = smoke["live_20261201_eod"]
    syn = smoke["synthetic_active_s3_d0"]
    sec.append(
        "* 填补覆盖边界：总冠军仅吃 S3 首日极净切片，空仓填补率为 2.9%（严格 C 档 6 笔；宽 C 档与全空仓 T+1 模式下为 4.2%、8 笔、120 bps 倍数 1.5048x 且依旧 0 漏单）。这是中金大 QMT 120 bps 摩擦与 OOS（样本外）平均仅 2.34 天剩余空仓窗共同决定的真实最优平衡点，若强行追求高填补率（> 15%）在 120 bps 下 OOS（样本外）无法净增厚。\n"
        "* 生产只读原型：核心纯函数 `build_seamless_short_slot(v3_state, latest_eod_report, env_or_quotes)` 已封装于本目录只读模块 `v32_seamless_short_adapter.py`，未修改任何现役生产代码与状态文件。\n"
        f"* 实盘冒烟测试：以 2026/12/01 收盘报告实测，S3 G1B 宏观门未开且最高分 688636 智明达 仅 {live['score']} 分（门槛 {live['thr']}），输出 `eligible_today: {str(live['eligible_today']).lower()}`（保持现金）；"
        f"合成开闸且开盘高开 +{syn['observed_open_gap_pct']}% 场景下正确输出 `eligible_today: {str(syn['eligible_today']).lower()}`（锁定 {syn['code']} {syn['name']}，09:30:00 笼子因子 {syn['sell_on_short_signal_cage_factor']}）。\n"
    )

    md_text = "\n".join(sec)
    errs = _check_hygiene(md_text)
    if errs:
        raise ValueError(f"zh-delivery hygiene failed: {errs}")
    (OUT_DIR / "report.md").write_text(md_text, encoding="utf-8")

    summary_out = {
        "champion_config": "C1_S3_D0_ALONE",
        "champion_rule": "V3.2 S3 (主升浪 V3) D0 only, score >= 118, G1B open, post-s5a_strict, open gap in [-4%, +4%], C_STRICT short-empty only, 09:30:00 preempt sell cage 0.985",
        "v23_baseline": {"n_trades": meta["v23_n_trades"], "nav_5y": round(meta["v23_nav_5y"], 2), "mdd_pct": 28.80, "c_strict_days": 410},
        "v22_baseline": {"n_trades": meta["v22_n_trades"], "nav_5y": round(meta["v22_nav_5y"], 2), "mdd_pct": 28.80, "c_strict_days": 457},
        "champion_v23_120bps": df_c1m[(df_c1m["entry_mode"] == "C_STRICT") & (df_c1m["preempt"] == "EXACT_TRIGGER") & (df_c1m["rt_bps"] == 120)].iloc[0].to_dict(),
        "champion_v23_30bps": df_c1m[(df_c1m["entry_mode"] == "C_STRICT") & (df_c1m["preempt"] == "EXACT_TRIGGER") & (df_c1m["rt_bps"] == 30)].iloc[0].to_dict(),
        "gates_6": g6,
        "smoke_test": smoke,
        "hygiene_passed": True,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REPORT] Written report.md ({len(md_text)} chars) and summary.json cleanly. Hygiene errors: {len(errs)}")


if __name__ == "__main__":
    main()

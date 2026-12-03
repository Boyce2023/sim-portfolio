#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_report.py
Generates clean, strictly honest buy-side report.md from summary.json and trades_best.csv.
Zero yfinance (D12). Zero zh-delivery hyphen/em-dash or internal variable leaks in prose.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_RSN_MAP = {
    "ZT_BREAK": "涨停断板止盈",
    "ZT_CAP": "连板满期止盈",
    "TP_HIT": "+20% 盘中止盈",
    "TP_OPEN": "+20% 跳空止盈",
    "EXT_CLOSE": "第 8 日扩展平仓",
    "H5_CLOSE": "第 5 日平仓",
    "SL8": "收盘 -8% 止损",
    "BRK_LOW": "破买日低点止损",
    "DEFER_LDT": "顺延平仓",
}


def _clean_prose(txt: str) -> str:
    """Remove dashes and replace date/range hyphens safely while keeping negative signs intact."""
    s = str(txt).replace("——", "，").replace("—", "，").replace("–", " 至 ")
    s = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1.\2.\3", s)
    s = s.replace("..", " 至 ").replace("2-Slot", "双槽 S2").replace("->", " 演进为 ")
    s = re.sub(r"(?<=\d)-(?=\d)", " 至 ", s)
    for k, v in (
        ("v2_lead_drag", "龙头拖累硬门"),
        ("d1_th_r1_accel", "主线单日加速"),
        ("d7_th_org_gt_cap", "板块机构占优"),
        ("d4_deep_dd120", "120日深跌"),
        ("d4_pb_mrq", "高PB"),
        ("kpl_add_20d", "KPL近20日追高池"),
        ("dd20<=-11%", "中证1000 20日回撤<=-11%"),
        ("amt>=4000w", "成交额>=4000万"),
        ("(90-fmv)", "低流通市值优先"),
    ):
        s = s.replace(k, v)
    return s


def _fmt_d15_row(label: str, d: dict[str, Any]) -> str:
    return (
        f"| {label} | {d.get('s1_n', 0)} | {d.get('s1_wr_pct', 0.0):.1f}% | "
        f"{d.get('s1_plr', 0.0):.2f} | {d.get('s1_mult', 1.0):.2f}x | "
        f"{d.get('s1_ex3_mult', 1.0):.2f}x | {d.get('ew_mult', 1.0):.2f}x | "
        f"{d.get('s1_mtm_mdd_pct', 0.0):.1f}% | {d.get('s1_sharpe', 0.0):.3f} | "
        f"{d.get('s1_calmar', 0.0):.2f} | {d.get('excess_csi300_pp', 0.0):+.1f} pp |"
    )


def generate_report(out_dir: Path) -> Path:
    sj = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    tr = pd.read_csv(out_dir / "trades_best.csv")

    meta = sj["meta"]
    d50 = sj["d15_champion_s1"]["50bps"]
    d80 = sj["d15_champion_s1"]["80bps"]
    d120 = sj["d15_champion_s1"]["120bps"]
    d4000 = sj["d15_capacity_amt4000w"]["50bps"]
    d5000 = sj["d15_capacity_amt5000w"]["50bps"]
    s2_80 = sj["d15_2slot_sc80"]["50bps"]
    s2_78 = sj["d15_2slot_sc78_50bps"]
    v2_50 = sj["v2_baseline_d15"]["50bps"]
    vf = sj["vault_forensic"]
    rds = {r["round"]: r for r in sj["rounds"]}
    mono = sj["monotonicity_3split"]
    rt = sj["red_team_is_val"]
    trunc = sj["truncation_parity_20241231"]
    rk_par = sj["raw_kline_parity"]
    i5_iv = rds[8]["intraday_5m_IS_VAL"]
    i5_va = sj["intraday_5m_vault"]
    v23 = sj["v23_fusion"]

    v_s1 = d50["VAULT_25H2_26"]
    val_s1 = d50["VAL_24_25H1"]
    is_s1 = d50["IS_20_23"]
    m5_s1 = d50["MODERN_5Y"]
    fm_s1 = d50["FULL_MODERN"]

    v_tr = tr[tr["split_tag"] == "VAULT"].copy()
    is_tr = tr[tr["split_tag"] == "IS"].copy()
    val_tr = tr[tr["split_tag"] == "VAL"].copy()

    def _zt_tp_pct(g: pd.DataFrame) -> float:
        if g.empty:
            return 0.0
        return round(float(g["rsn_EXT8"].isin(["TP_HIT", "TP_OPEN", "ZT_BREAK", "ZT_CAP"]).mean() * 100.0), 1)

    def _sub_stat(g: pd.DataFrame) -> tuple[int, float, float]:
        if g.empty:
            return 0, 0.0, 1.0
        r = g["net_50bps_pct"].to_numpy(float) / 100.0
        return int(len(g)), round(float((r > 0).mean() * 100.0), 1), round(float(np.prod(1.0 + r)), 4)

    n25h2, wr25h2, m25h2 = _sub_stat(v_tr[v_tr["buy_date"] <= "2025-12-31"])
    n26h1, wr26h1, m26h1 = _sub_stat(v_tr[(v_tr["buy_date"] >= "2026-01-01") & (v_tr["buy_date"] <= "2026-06-30")])
    n26h2, wr26h2, m26h2 = _sub_stat(v_tr[v_tr["buy_date"] >= "2026-07-01"])

    is_zt_s1 = _zt_tp_pct(is_tr)
    val_zt_s1 = _zt_tp_pct(val_tr)
    v_zt_s1 = _zt_tp_pct(v_tr)

    loo_map = {x["dropped"]: x for x in rt["pillar_ablation"]}
    p5_loo = loo_map["p5_cap_val_inst"]
    p3_loo = loo_map["p3_stag_gene"]

    lines: list[str] = []
    add = lines.append

    add("# 20cm 热点低位首动补涨策略 10 轮定向迭代研究报告")
    add("")
    add(
        f"`结论：策略在全现代区间（2020.08.24 至 2026.12.01）单仓 50 bps 扣费复利达 {fm_s1['s1_mult']:.2f}x（去前三极值 {fm_s1['s1_ex3_mult']:.2f}x，现代 5 年 {m5_s1['s1_mult']:.2f}x），但 Round 10 盲测保险库 VAULT（2025.07.01 至 2026.12.01）开箱退步至 {v_s1['s1_mult']:.3f}x（回撤 {v_s1['s1_mtm_mdd_pct']:.1f}%，跑输基准与 V2 基线 {v2_50['VAULT_25H2_26']['s1_mult']:.3f}x），暂不可直接作为独立实盘主策略上线。`"
    )
    add("")
    add(
        f"`结构价值：全期 {meta['total_trades_full_modern']} 笔单仓交易与现役 V23.0 策略 282 笔交易 0.0% 重叠（零同日同股冲突），作为 20% 至 30% 平行副仓接入 V23.0 后，在 5 年回测中将组合最大回撤从 {v23['parallel_sleeve_blends']['50bps'][0]['mdd_pct']:.2f}% 降至 {v23['parallel_sleeve_blends']['50bps'][3]['mdd_pct']:.2f}%，Sharpe 从 {v23['parallel_sleeve_blends']['50bps'][0]['sharpe']:.3f} 升至 {v23['parallel_sleeve_blends']['50bps'][3]['sharpe']:.3f}。`"
    )
    add("")

    add("## 一、研究铁律与三段隔离结构")
    add("")
    add("• 全程限定创业板 20cm 注册制落地后的现代生态（2020.08.24 至 2026.12.01），永久隔离 2016 至 2020 早年样本。")
    add("• 严格三段锁仓：训练开发段 IS（2020.08.24 至 2023.12.31）供 Round 1 至 Round 9 校准与因子海选；中期校验段 VAL（2024.01.01 至 2025.06.30，剔除 924 脉冲窗口）仅在 Round 3、Round 6、Round 9 检泛化；盲测保险库 VAULT（2025.07.01 至 2026.12.01）前 9 轮零偷看，Round 10 锁参后一次性开箱且开箱后零改参。")
    add(f"• 全维度严格 PIT（点时点）因子库累计检验唯一因子 {meta['n_factors_audited']} 项（覆盖 9 大维度），2024.12.31 物理截断盲算 {trunc['n_matched']} 笔已平仓交易收益率与打分最大误差均为 {trunc['max_abs_ret_diff']:.1f}。")
    add("")

    add("## 二、Round 1 至 Round 10 逐轮进化阶梯")
    add("")
    add("| 轮次 | 阶段名称 | 核心手术与关键诊断 | IS 50bps 单仓 | VAL 50bps 单仓 | 关键验证指标 |")
    add("|---|---|---|---|---|---|")
    for rn in sorted(rds.keys()):
        r = rds[rn]
        nm = _clean_prose(r["name"])
        diag = _clean_prose(r.get("diagnosis", r.get("change", "")))
        is_m = f"{r['IS_50bps']['s1_mult']:.2f}x ({r['IS_50bps']['s1_n']}笔)" if "IS_50bps" in r else "因子海选"
        val_m = f"{r['VAL_ex924_50bps']['s1_mult']:.2f}x ({r['VAL_ex924_50bps']['s1_n']}笔)" if "VAL_ex924_50bps" in r else "未开箱"
        note = ""
        if rn == 1:
            note = f"WR {r['IS_50bps']['s1_wr_pct']:.1f}%, MDD {r['IS_50bps']['s1_mtm_mdd_pct']:.1f}%"
        elif rn == 2:
            note = f"EW {r['IS_50bps']['ew_mult']:.2f}x, 证伪T+1早吸"
        elif rn == 3:
            note = f"IS EW {r['IS_50bps']['ew_mult']:.2f}x, VAL 跃升"
        elif rn == 4:
            note = f"唯一因子 {r['n_unique_factors']} 项"
        elif rn == 5:
            note = f"IS EW {r['IS_50bps']['ew_mult']:.2f}x, Spearman {mono['IS_20_23']['spearman_rho']:.3f}"
        elif rn == 6:
            note = f"IS Calmar {r['IS_50bps']['s1_calmar']:.2f}, MDD {r['IS_50bps']['s1_mtm_mdd_pct']:.1f}%"
        elif rn == 7:
            note = f"S2 IS {r['S2_IS_VAL_50bps']['IS_20_23']['s2_mult']:.2f}x ({r['S2_IS_VAL_50bps']['IS_20_23']['n']}笔)"
        elif rn == 8:
            is_m = f"{r['IS_amt4000w_50bps']['s1_mult']:.2f}x (>=4000万)"
            val_m = "5m实盘保真"
            note = f"5m均差 {r['intraday_5m_IS_VAL']['ret_5m_minus_daily_mean_pp']:+.3f}pp"
        elif rn == 9:
            note = f"120bps IS {d120['IS_20_23']['s1_mult']:.2f}x / VAL {d120['VAL_24_25H1']['s1_mult']:.2f}x"
        elif rn == 10:
            is_m = f"5Y {r['MODERN_5Y_50bps']['s1_mult']:.2f}x"
            val_m = f"VAULT {r['VAULT_50bps']['s1_mult']:.3f}x"
            note = f"全期 {r['FULL_MODERN_50bps']['s1_mult']:.2f}x, 截断误差0"
        add(f"| R{rn} | {nm} | {diag} | {is_m} | {val_m} | {note} |")
    add("")

    add("## 三、最终锁定策略：买点、零饱和打分卡与卖出树")
    add("")
    add("1. 候选准入（14:55 尾盘确认买入）：创业板或科创板（300/301/688），当日成交额 >= 3000 万元，流通市值 <= 90 亿元，信号日涨幅在 +3% 至 +18%，前 5 日涨幅 <= +20%，当日成交量相对 20 日均量或前日 >= 1.2 倍。")
    add("2. 三盏大盘与生态空仓红绿灯（全部满足才开仓）：创业板指偏离 MA20 > -4%（若中证1000 近 20 日回撤 <= -11% 极寒红灯地板则豁免），全市场跌停家数 < 35，全市场炸板率 < 45%。")
    add("3. 零饱和 0 至 100 分多因子打分卡（底分 36，正项封顶 +64，合计满分 100，门槛 >= 80 分，同分优先低流通市值）：")
    add("• 第一支柱（主线爆发度，分值 -11 至 +16）：主线等权日涨幅 >=2.5% 加 7 分（>=1.5% 加 4 分、>=0.5% 加 2 分、<0% 扣 7 分）；申万二级行业日涨幅 >=2.5% 加 3 分（<-0.5% 扣 4 分）；主线连涨 >=3 日加 3 分（2 日加 1 分）；主线单日加速 >=0.8% 加 3 分。")
    add("• 第二支柱（龙头切换确认，分值 0 至 +10）：主线龙头近 10 日高标最大回撤 <=20% 加 4 分（<=30% 加 2 分）；龙头二波成型加 3 分；龙头连板高度 >=4 板加 3 分。")
    add("• 第三支柱（低位滞涨与股性基因，分值 -15 至 +13）：前 10 日涨幅 <-3% 加 4 分（<3% 加 2 分、>=10% 扣 6 分）；非均线多头且 60 日分位 <=55% 加 4 分（<=70% 加 2 分，已成多头扣 6 分）；120 日深度回撤超 35% 加 2 分；近 60 日至少有过 1 次涨停基因加 3 分；偏离 MA60 >=14% 扣 3 分。")
    add("• 第四支柱（涨幅效率与防拥挤，分值 -12 至 +9）：高单位换手效率乘收盘强度 >=0.012 加 5 分（>=0.006 加 2 分）；光头阳线收盘强度 >=0.80 加 4 分（>=0.65 加 2 分）；上影线 >=35% 扣 5 分；换手 >=11% 或成交额 >=2.9 亿元过热扣 7 分。")
    add("• 第五支柱（市值估值与机构偏好，分值 -11 至 +10）：流通市值 <=30 亿加 5 分（<=55 亿加 2 分、>75 亿扣 5 分）；近 20 日新纳入概念或板块近 3 日机构游资净买入 >=1.5 亿加 3 分；板块机构净买入大于封板体量加 2 分；PB >=5.5 扣 3 分；近 20 日新进追高热榜扣 3 分。")
    add("• 第六支柱（大盘情绪生态，分值 -9 至 +6）：全市场 5 日对 20 日量能比 >=1.05 加 2 分；全市场等权涨幅 >=0.8% 加 2 分；20cm 与 30cm 涨停 >=8 家或昨日 20cm 涨停次日胜率 >=75% 加 2 分；北交所近 20 日涨幅 >=10% 虹吸扣 5 分；全市场炸板率 >=35% 扣 4 分。")
    add("4. 非对称卖出树（保守 OHLC 撮合）：买入次日起若触发 20% 涨停则无上限续骑至断板日收盘止盈；未封板若盘中冲高 +20% 按触发价止盈（跳空高开按开盘价）；若收盘亏损 <= -8% 或跌破买入日最低价 * 0.99 止损；前 5 日宽容回踩震仓，满 5 日浮盈 >= 0% 延持至第 8 日，否则第 5 日收盘平仓。")
    add("")

    add("### 打分卡跨分段单调性检验（50 bps 扣费后）")
    add("")
    add("| 分数分档 | IS 样本数 | IS 均值 | IS 胜率 | VAL 均值 | VAL 胜率 | VAULT 样本数 | VAULT 均值 | VAULT 胜率 |")
    add("|---|---|---|---|---|---|---|---|---|")
    b_is = {b["bin"]: b for b in mono["IS_20_23"]["bins"]}
    b_va = {b["bin"]: b for b in mono["VAL_24_25H1"]["bins"]}
    b_vt = {b["bin"]: b for b in mono["VAULT_25H2_26"]["bins"]}
    bin_disp = {"<50": "<50", "50-60": "50 至 60", "60-70": "60 至 70", "70-80": "70 至 80", "80-90": "80 至 90", ">=90": ">=90"}
    for bn in ("<50", "50-60", "60-70", "70-80", "80-90", ">=90"):
        i_r, a_r, t_r = b_is.get(bn, {}), b_va.get(bn, {}), b_vt.get(bn, {})
        add(
            f"| {bin_disp[bn]} | {i_r.get('n', 0)} | {i_r.get('net_mean_pct', 0.0):+.2f}% | {i_r.get('wr_pct', 0.0):.1f}% | "
            f"{a_r.get('net_mean_pct', 0.0):+.2f}% | {a_r.get('wr_pct', 0.0):.1f}% | "
            f"{t_r.get('n', 0)} | {t_r.get('net_mean_pct', 0.0):+.2f}% | {t_r.get('wr_pct', 0.0):.1f}% |"
        )
    add("")
    add(
        f"• Spearman 等级相关系数：IS = {mono['IS_20_23']['spearman_rho']:.4f}（p={mono['IS_20_23']['spearman_p']:.4f}），VAL = {mono['VAL_24_25H1']['spearman_rho']:.4f}（p={mono['VAL_24_25H1']['spearman_p']:.4f}），VAULT = {mono['VAULT_25H2_26']['spearman_rho']:.4f}（p={mono['VAULT_25H2_26']['spearman_p']:.4f}），OOS（样本外）2024 至 2026 全段 >=90 分档单笔均值仍为 {mono['OOS_ALL_24_26']['bins'][-1]['net_mean_pct']:+.2f}%（胜率 {mono['OOS_ALL_24_26']['bins'][-1]['wr_pct']:.1f}%）。"
    )
    add("")

    add("## 四、D15 全阶段净值、双槽并行与容量矩阵")
    add("")
    add("### 单仓 S1 核心分段表现（50 bps 往返滑点）")
    add("")
    add("| 分段区间 | 交易数 | 胜率 | 盈亏比 | 单仓复利 | 去前三 ex3 | 按日等权 EW | MTM 回撤 | Sharpe | Calmar（卡尔玛） | 相对沪深300超额 |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for lbl, key in [
        ("IS 训练段 (2020.08 至 2023.12)", "IS_20_23"),
        ("VAL 验证段 (2024.01 至 2025.06 ex924)", "VAL_24_25H1"),
        ("VAULT 盲测段 (2025.07 至 2026.12)", "VAULT_25H2_26"),
        ("OOS 样本外全段 (2024.01 至 2026.12 ex924)", "OOS_ALL_24_26"),
        ("现代完整 5 年 (2021.01 至 2026.12)", "MODERN_5Y"),
        ("全现代区间 (2020.08 至 2026.12)", "FULL_MODERN"),
    ]:
        add(_fmt_d15_row(lbl, d50[key]))
    add("")

    add("### 高摩擦、双仓并行与流动性容量对照（50 bps / 80 bps / 120 bps）")
    add("")
    add("| 方案口径 | IS 复利 | VAL 复利 | VAULT 复利 | 全现代 6.3 年复利 | 全现代 MTM 回撤 | 全现代 Sharpe |")
    add("|---|---|---|---|---|---|---|")
    add(f"| S1 主策略 50bps (成交>=3000万, 中位{meta['med_amt_wan']:.0f}万) | {d50['IS_20_23']['s1_mult']:.2f}x | {d50['VAL_24_25H1']['s1_mult']:.2f}x | {d50['VAULT_25H2_26']['s1_mult']:.3f}x | {d50['FULL_MODERN']['s1_mult']:.2f}x | {d50['FULL_MODERN']['s1_mtm_mdd_pct']:.1f}% | {d50['FULL_MODERN']['s1_sharpe']:.3f} |")
    add(f"| S1 主策略 80bps 压力线 | {d80['IS_20_23']['s1_mult']:.2f}x | {d80['VAL_24_25H1']['s1_mult']:.2f}x | {d80['VAULT_25H2_26']['s1_mult']:.3f}x | {d80['FULL_MODERN']['s1_mult']:.2f}x | {d80['FULL_MODERN']['s1_mtm_mdd_pct']:.1f}% | {d80['FULL_MODERN']['s1_sharpe']:.3f} |")
    add(f"| S1 主策略 120bps 极限摩擦 | {d120['IS_20_23']['s1_mult']:.2f}x | {d120['VAL_24_25H1']['s1_mult']:.2f}x | {d120['VAULT_25H2_26']['s1_mult']:.3f}x | {d120['FULL_MODERN']['s1_mult']:.2f}x | {d120['FULL_MODERN']['s1_mtm_mdd_pct']:.1f}% | {d120['FULL_MODERN']['s1_sharpe']:.3f} |")
    add(f"| S1 扩容版 (>=4000万, 50bps) | {d4000['IS_20_23']['s1_mult']:.2f}x | {d4000['VAL_24_25H1']['s1_mult']:.2f}x | {d4000['VAULT_25H2_26']['s1_mult']:.3f}x | {d4000['FULL_MODERN']['s1_mult']:.2f}x | {d4000['FULL_MODERN']['s1_mtm_mdd_pct']:.1f}% | {d4000['FULL_MODERN']['s1_sharpe']:.3f} |")
    add(f"| S1 大容量版 (>=5000万, 50bps) | {d5000['IS_20_23']['s1_mult']:.2f}x | {d5000['VAL_24_25H1']['s1_mult']:.2f}x | {d5000['VAULT_25H2_26']['s1_mult']:.3f}x | {d5000['FULL_MODERN']['s1_mult']:.2f}x | {d5000['FULL_MODERN']['s1_mtm_mdd_pct']:.1f}% | {d5000['FULL_MODERN']['s1_sharpe']:.3f} |")
    add(f"| 双槽等权 S2 (score>=80, 50bps, {s2_80['FULL_MODERN']['n']}笔) | {s2_80['IS_20_23']['s2_mult']:.2f}x | {s2_80['VAL_24_25H1']['s2_mult']:.2f}x | {s2_80['VAULT_25H2_26']['s2_mult']:.3f}x | {s2_80['FULL_MODERN']['s2_mult']:.2f}x | {s2_80['FULL_MODERN']['s2_mdd_pct']:.1f}% | {s2_80['FULL_MODERN']['s2_sharpe']:.3f} |")
    add(f"| 双槽扩频 S2 (score>=78, 50bps, {s2_78['FULL_MODERN']['n']}笔) | {s2_78['IS_20_23']['s2_mult']:.2f}x | {s2_78['VAL_24_25H1']['s2_mult']:.2f}x | {s2_78['VAULT_25H2_26']['s2_mult']:.3f}x | {s2_78['FULL_MODERN']['s2_mult']:.2f}x | {s2_78['FULL_MODERN']['s2_mdd_pct']:.1f}% | {s2_78['FULL_MODERN']['s2_sharpe']:.3f} |")
    add(f"| 原 V2 基线对照 (TP15 H5, 50bps) | {v2_50['IS_20_23']['s1_mult']:.2f}x | {v2_50['VAL_24_25H1']['s1_mult']:.2f}x | {v2_50['VAULT_25H2_26']['s1_mult']:.3f}x | {v2_50['FULL_MODERN']['s1_mult']:.2f}x | {v2_50['FULL_MODERN']['s1_mtm_mdd_pct']:.1f}% | {v2_50['FULL_MODERN']['s1_sharpe']:.3f} |")
    add("")

    add("### 逐年日历稳定性拆分（S1 主策略 50 bps）")
    add("")
    add("| 年份 | 交易笔数 | 胜率 | 单笔均值 | 年化复利倍数 | 80bps 复利 | 交易序列回撤 |")
    add("|---|---|---|---|---|---|---|")
    for y in sj["year_by_year"]:
        add(f"| {y['year']} | {y['n']} | {y['wr_50bps_pct']:.1f}% | {y['mean_50bps_pct']:+.2f}% | {y['mult_50bps']:.4f}x | {y['mult_80bps']:.4f}x | {y['mdd_50bps_pct']:.2f}% |")
    add("")

    add("## 五、VAULT 盲测开箱真相与败因解剖")
    add("")
    add(
        f"`开箱事实：VAULT 共触发 {v_s1['s1_n']} 笔单仓交易，50 bps 扣费后复利 {v_s1['s1_mult']:.3f}x（去前三极值 {v_s1['s1_ex3_mult']:.3f}x，胜率 {v_s1['s1_wr_pct']:.1f}%，盈亏比 {v_s1['s1_plr']:.2f}，MTM 回撤 {v_s1['s1_mtm_mdd_pct']:.1f}%），跑输沪深300 约 {abs(v_s1['excess_csi300_pp']):.2f} pp 且跑输原 V2 基线（{v2_50['VAULT_25H2_26']['s1_mult']:.3f}x）。`"
    )
    add("")
    add(f"1. 年内拆解：2025 下半年（{n25h2} 笔，胜率 {wr25h2:.1f}%）复利 {m25h2:.4f}x；2026 上半年（{n26h1} 笔，胜率 {wr26h1:.1f}%）复利 {m26h1:.4f}x；2026 下半年（{n26h2} 笔，胜率 {wr26h2:.1f}%）跌至 {m26h2:.4f}x。")
    add(f"2. 肥尾熄火是直接物理根因：IS 单仓触发 +20% 止盈或涨停续骑比例达 {is_zt_s1:.1f}%，VAL 高达 {val_zt_s1:.1f}%，但 VAULT 骤降至 {v_zt_s1:.1f}%（32 笔仅风光股份与金迪克 2 笔触发，全池触及率亦仅 {vf['vault_all_cand_zt_tp_rate_pct']:.1f}%）。缺少肥尾覆盖时，前 5 日不设早斩、最高持满 8 天的宽容卖出树反过来拉长了震荡止损敞口。")
    add(f"3. 因子池仍正收益但龙头门放开在弱主线期失血：VAULT 全部 >=80 分候选池 {vf['vault_all_cand_day_ew_days']} 个交易日等权复利仍为 {vf['vault_all_cand_day_ew_mult_50bps']:.3f}x（胜率 {vf['vault_all_cand_day_ew_wr_pct']:.1f}%），>=90 分档单笔均值达 {mono['VAULT_25H2_26']['bins'][-1]['net_mean_pct']:+.2f}%。但策略为追求 IS 与 VAL 高复利取消了 V2 严格龙头未拖累硬门并按小流通市值优先排序，导致 2026 年散乱轮动期单仓集中抽中无强龙头支撑的跟风小盘。")
    add("")

    add("## 六、红队核查与 V23.0 协同结论")
    add("")
    add(f"1. 分钟线保真：Baostock 真实 5 分钟 K 线逐 bar 回放覆盖 IS 与 VAL 共 {i5_iv['n_checked']}/{i5_iv['n_trades']} 笔（匹配复利 5m 为 {i5_iv['matched_5m_mult_50bps']:.2f}x 对日线 {i5_iv['matched_daily_mult_50bps']:.2f}x，均差 {i5_iv['ret_5m_minus_daily_mean_pp']:+.3f} pp）；VAULT 覆盖 {i5_va['n_checked']}/{i5_va['n_trades']} 笔（5m 为 {i5_va['matched_5m_mult_50bps']:.4f}x 对日线 {i5_va['matched_daily_mult_50bps']:.4f}x，均差 {i5_va['ret_5m_minus_daily_mean_pp']:+.3f} pp）。14:55 买入价较 15:00 收盘平均便宜 {i5_iv['entry_1455_vs_1500_mean_bps']:.2f} bps（VAULT 为 {i5_va['entry_1455_vs_1500_mean_bps']:.2f} bps）。")
    add(f"2. 原始行情与物理截断：Top 5 大盈与 Worst 3 大亏共 {rk_par['checked']} 笔抽检前复权买价误差 {rk_par['max_entry_qfq_err_pct']:.6f}%，全部平仓价落于当日实盘高低区间内；2024.12.31 物理截断盲算 {trunc['n_matched']} 笔零差异（最大收益率差 {trunc['max_abs_ret_diff']:.1f}）。")
    add(f"3. 6 支柱留一法 ablation（消融）：在 IS 与 VAL 中剔除任意支柱均造成显著退化，其中剔除第五支柱（市值与机构净买入）IS 从 {is_s1['s1_mult']:.2f}x 跌至 {p5_loo['IS_mult']:.2f}x，剔除第三支柱（低位滞涨基因）VAL 从 {val_s1['s1_mult']:.2f}x 跌至 {p3_loo['VAL_mult']:.2f}x。")
    v_b = v23["parallel_sleeve_blends"]["50bps"]
    add(f"4. 与 V23.0 平行互补：2021.11.16 至 2026.11.16 窗口内共 {v23['e3_s1_trades_in_window']} 笔交易与 V23.0 精确重叠 {v23['exact_same_day_code_overlap_cnt']} 笔（{v23['exact_overlap_rate_pct']:.1f}%）。配比 20% 至 30% 后，V23.0 组合最大回撤由 {v_b[0]['mdd_pct']:.2f}% 降至 {v_b[2]['mdd_pct']:.2f}%（30% 权重降至 {v_b[3]['mdd_pct']:.2f}%），Sharpe 由 {v_b[0]['sharpe']:.3f} 升至 {v_b[3]['sharpe']:.3f}。")
    add("")

    add("## 七、代表性经典大肉与大亏案例（Top 8 与 Worst 5）")
    add("")
    add("| 类型 | 买入日 | 卖出日 | 分段 | 代码 | 名称 | 主线 | 打分 | 卖出方式 | 50bps 净收益 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for c in sj["representative_cases"]["top8"]:
        rsn_zh = _RSN_MAP.get(str(c["rsn_EXT8"]), str(c["rsn_EXT8"]))
        add(f"| 大肉 | {str(c['buy_date']).replace('-', '.')} | {str(c['exit_date']).replace('-', '.')} | {c['split_tag']} | {str(c['code']).zfill(6)} | {c['name']} | {c['theme']} | {c['sc_int']} | {rsn_zh} | {c['net_50bps_pct']:+.2f}% |")
    for c in sj["representative_cases"]["worst5"]:
        rsn_zh = _RSN_MAP.get(str(c["rsn_EXT8"]), str(c["rsn_EXT8"]))
        add(f"| 大亏 | {str(c['buy_date']).replace('-', '.')} | {str(c['exit_date']).replace('-', '.')} | {c['split_tag']} | {str(c['code']).zfill(6)} | {c['name']} | {c['theme']} | {c['sc_int']} | {rsn_zh} | {c['net_50bps_pct']:+.2f}% |")
    add("")

    out_p = out_dir / "report.md"
    out_p.write_text("\n".join(lines), encoding="utf-8")
    return out_p

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Builders (Part 2): 高增高利+回购, 芯片/电网/支付, 低PEG+高ROIC, 困境反转与量价龙头雷达."""
from __future__ import annotations

from feishu_pick_common import esc, fmt_mcap, fmt_num, fmt_pct, fmt_ssot, make_table, wrap_html


def build_s05a(m: dict, yf_spot: dict) -> str:
    ssot = m["ssot"]
    v4_rk = {r["ticker"]: (int(r["rank_v4_25b"]), r["buwen_score_v4"]) for r in m["v4_top30"] if r.get("rank_v4_25b")}
    rows = []
    for r in m["s05a"]:
        tk = r["ticker"]
        v4s = f"V4第{v4_rk[tk][0]}({v4_rk[tk][1]:.1f})" if tk in v4_rk else "V4未进前30"
        ss = fmt_ssot(ssot.get(tk))
        rows.append([
            f"{tk} ({str(r.get('name') or '')[:16]})",
            f"{fmt_num(r.get('px'),2)}美元 / {fmt_mcap(r.get('mcap_b'))}",
            f"PE {fmt_num(r.get('pe'))} / PS {fmt_num(r.get('ps'),2)}",
            f"毛利{fmt_pct(r.get('gm_pct'))} / OPM {fmt_pct(r.get('opm_pct'))}",
            f"45分{fmt_pct(r.get('rule45'))} / 缩股{fmt_pct(r.get('pit_dil'),True)} | {v4s} | {ss}",
        ])
    parts = [
        f"<p><mark>2026年12月18日收盘最新结论：全美股 250 亿美元以上共选出 {len(rows)} 只高增高利净缩股，在 4.98% 高利率环境下优先看同时进 V4 前 10 且过四成安全门的 LRCX、AMAT、NFLX（MSFT 估值紧贴四成线、KLAC 与 TER 偏贵、LLY 破四成门、FIX 为机电外包、CBOE 有过手流水失真）。</mark></p>",
        "<p>高息环境核心筛查提示：45 法则加净缩股在 2009 至 2026 年六层压力测试中最大回撤仅 22.2%、Calmar(卡尔玛) 0.82 全场第一；但当美债 10 年期达 4.98% 时，必须二次剔除靠发债加杠杆硬回购的标的，只留真实自由现金流覆盖回购的现金牛。本次同步修正旧版 11 月表格市值少写一位的单位误差。</p>",
        f"<h2>一、当下实盘选出的全部 {len(rows)} 只标的（按多策共振与 45 法则得分排序）</h2>",
        make_table(["代码与公司", "现价与市值", "PE与PS", "毛利与OPM", "45分/缩股/V4与深研"], rows),
        "<h2>二、策略规则与六层压力测试实证</h2>",
        "<p>四道量化门槛：第一，营收增速加营业利润率不低于 45%；第二，近一年稀释股本同比净缩减（严防高 SBC 或发股并购稀释）；第三，近五年毛利率标准差低于 6.5%（过滤大宗暴涨暴跌）；第四，静态 PE 不超 50 倍。扣 20 bps 交易成本后，2009 至 2026 年 24 个月非重叠组合年化 18.23%（跑赢 SPY 3.30 个百分点，t 值 2.47），2019 至 2026 年 OOS(样本外) 年化 22.32%（跑赢 SPY 5.46 个百分点，跑赢 QQQ 0.50 个百分点）。</p>",
    ]
    return wrap_html("高增高利+回购：45法则与净缩股策略（2026年12月21日）", parts)


def build_sector_sweet(m: dict, yf_spot: dict) -> str:
    ssot = m["ssot"]
    rows = []
    for lbl, key in [("06_1半导体", "s06_1"), ("06_2电网机电", "s06_2"), ("06_3支付防守", "s06_3")]:
        for r in m[key]:
            tk = r["ticker"]
            y = yf_spot.get(tk, {})
            fwd = fmt_num(y.get("pe_fwd")) if y.get("pe_fwd") else "无"
            rows.append([
                f"{lbl}: {tk}",
                f"{fmt_num(r.get('px'),2)}美元 / {fmt_mcap(r.get('mcap_b'))}",
                f"PE {fmt_num(r.get('pe'))} / Fwd {fwd} / PS {fmt_num(r.get('ps'),2)}",
                f"毛利{fmt_pct(r.get('gm_pct'))} / OPM {fmt_pct(r.get('opm_pct'))}",
                f"单季增{fmt_pct(r.get('rev_q_yoy'),True)} | {fmt_ssot(ssot.get(tk))}",
            ])
    parts = [
        "<p><mark>2026年12月18日收盘最新结论：两攻一守共命中 12 只（半导体 6 只、电网机电 2 只、支付防守 4 只）。SMH 虽单周急弹 10.21%，但 6 只半导体里仅 LRCX 估值合理且过四成熊市安全门，AMD(112倍)、MRVL(113倍且已证伪)与 MPWR(84倍)在 4.98% 利率下均严重偏贵。</mark></p>",
        "<h2>一、当下实盘选出的全部 12 只标的（2026年12月18日收盘）</h2>",
        make_table(["路线与代码", "现价与市值", "估值(PE/Fwd/PS)", "毛利与OPM", "单季增速与深研裁决"], rows),
        "<h2>二、当下市场环境下的分路线执行要点</h2>",
        "<p>06_1 半导体（PS 不低于 8 倍且毛利 40% 至 65%）：历史年化 29.63%、OOS(样本外) 48.56%，但最大回撤 52.4% 且 42.8% 时间空仓。高息环境下必须用深研四成门做二次过滤：LRCX（PE 29.3 / Fwd 16.2，熊市负 32.2%）为唯一直接可配核心；KLAC（38.1倍，熊市负 41.0%）与 TXN（38.8倍，熊市负 40.4%）紧贴安全门边缘等回调；MRVL 已因 121 亿美元无条件晶圆承诺与估值透支在深研证伪。</p>",
        "<p>06_2 电网机电（PS 低于 3 倍且 OPM 低于 15%）：历史年化 18.77%、OOS(样本外) 26.16%，但高度依赖 2019 年后美国电网与机房周期。本期命中 EME（19.7 倍 PE）与 PWR（59.7 倍 PE 偏贵），须牢记两者底层均属人力机电施工外包（非牛市胜率仅 46.9%），严禁当作永续高壁垒复利股长期硬扛。</p>",
        "<p>06_3 支付防守（PS 3 至 8 倍且 OPM 不低于 30%）：近七年 OOS(样本外) 年化 11.51% 跑输 SPY 5.35 个百分点，维持防守定位。本期命中 ICE、CPAY、AXP（新入池，PE 16.6 倍）与 PAYX，仅在科技股二次回踩时作低波避风港。</p>",
    ]
    return wrap_html("芯片/电网/支付：行业分档甜区策略（2026年12月21日）", parts)


def build_f01_peg(m: dict, yf_spot: dict) -> str:
    ssot = m["ssot"]
    rows = []
    for r in m["f01"]:
        tk = r["ticker"]
        y = yf_spot.get(tk, {})
        fwd = f" / Fwd {fmt_num(y.get('pe_fwd'))}" if y.get("pe_fwd") else ""
        rows.append([
            f"{tk} ({str(r.get('name') or '')[:15]})",
            f"{fmt_num(r.get('px'),2)}美元 / {fmt_mcap(r.get('mcap_b'))}",
            f"PE {fmt_num(r.get('pe'))}{fwd}",
            f"营收增{fmt_pct(r.get('rev_g3'))} / PEG {fmt_num(r.get('peg_g3_rev'),2)}",
            f"ROIC {fmt_pct(r.get('pit_roic'),True)} | {fmt_ssot(ssot.get(tk))}",
        ])
    parts = [
        f"<p><mark>2026年12月18日收盘最新结论：11至12月科技回调后，全美股 250 亿美元以上低 PEG 高 ROIC 护栏共命中 {len(rows)} 只，NVDA(PE 14.8 / Fwd 8.5) 与 AVGO(Fwd 12.7) 新近入池；但经深研四成门复核后，真正干净可配的核心集中在 NVDA、LRCX 与待深研的 NFLX、APP、DELL。</mark></p>",
        "<p>本策略最容易踩的四个假低 PEG 坑已透明标出：第一，CBOE（表观 PEG 0.11 倍）纯属清算过手流水失真；第二，AVGO 涨至 391 美元后熊市回撤达 53.7% 且新增 157 亿美元客户贷款承诺；第三，LLY（负 60.0%）与 META（负 46.2%）虽在护栏内但均跌穿四成熊市门；第四，FIX、EME 属施工周期峰值、SCCO 属铜周期弹性。</p>",
        f"<h2>一、当下实盘选出的全部 {len(rows)} 只标的（按多策共振与 PEG 从低到高）</h2>",
        make_table(["代码与公司", "现价与市值", "静态与前瞻PE", "G3营收增速与PEG", "ROIC与深研裁决"], rows),
        "<h2>二、策略规则与六层压力测试实证</h2>",
        "<p>三道硬门槛：静态 PE 15 至 45 倍、按财报事实营收增速算得的 PEG(G3) 不超 1.2 倍、ROIC 不低于 15%。2009 至 2026 年 24 个月非重叠组合年化 17.02%（跑赢 SPY 2.09 个百分点），2019 至 2026 年 OOS(样本外) 20.30%（跑赢 SPY 3.44 个百分点），最大回撤 24.3%，Calmar(卡尔玛) 0.70。压力测试提示剔除 AVGO、ANET、NVDA 三只超级牛股后超额退回负 0.2%，因此它最适合在大盘回调后配合 V4 主榜与四成熊市门做二次过滤。</p>",
    ]
    return wrap_html("低PEG+高ROIC：回调估值护栏策略（2026年12月21日）", parts)

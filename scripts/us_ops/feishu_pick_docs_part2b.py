#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Builder (Part 2B): 困境反转与量价龙头雷达 (NewStrat B4_6 + DragonPV + DragonV2)."""
from __future__ import annotations

from feishu_pick_common import esc, fmt_mcap, fmt_num, fmt_pct, fmt_ssot, make_table, wrap_html


def build_new_and_pv_radar(m: dict, yf_spot: dict) -> str:
    ssot = m["ssot"]
    parts = [
        "<p><mark>2026年12月21日核心盘面警告：截至 12月18日收盘，SPY 收 727.39 仍低于 200 日年线 731.55 约 0.6%，纯量价主升开关 DragonPV 当前处于熊市防御关闭态（GATE OFF），当下严禁按纯量价追高开仓；本页实际可跟踪的主线是基本面周期低谷反转新策略（B4_6 铁通主线）。</mark></p>",
        "<h2>一、基本面周期低谷反转新策略（B4_6 铁通主线 + 三条辅线，共 38 只）</h2>",
        "<p>这套新策略经红队全量防过拟合审计（剔黑名单泄露、极端单笔、多重检验与样本外净超额）定级：B4_6 全周期非大宗低谷反转获全票铁通（IRON PASS），OOS(样本外) 组合年化 21.08%，跑赢 SPY 6.41 个百分点、跑赢 QQQ 1.96 个百分点，最大回撤仅 20.8%，Sharpe 0.99；辅线 B1_5 半导体高PE谷底反转 OOS 年化 33.8%（回撤 31.1%）、B4_5 科技硬件低谷反转 OOS 22.07%（回撤 25.7%）、A2_4 软件递延收入拐点 OOS 19.31%（回撤 41.7%）。</p>",
        "<h3>1.1 三策共同命中高弹性股（11 只）与 B4_6 双策核心（7 只）</h3>",
    ]
    ns_rows = []
    for r in m["new_strat"][:18]:
        tk = r["ticker"]
        y = yf_spot.get(tk, {})
        fwd = f" / Fwd {fmt_num(y.get('pe_fwd'))}" if y.get("pe_fwd") else ""
        hit_s = str(r.get("new_strategies_hit") or "").replace("(IRON_PASS)", "铁通").replace("(SLEEVE)", "辅线")
        ns_rows.append([
            tk,
            f"{fmt_num(r.get('px'),2)}美元 / {fmt_mcap(r.get('mcap_b'))}",
            f"PE {fmt_num(r.get('pe'))}{fwd}",
            f"单季增{fmt_pct(r.get('rev_q_yoy'),True)} | {hit_s}",
            fmt_ssot(ssot.get(tk)),
        ])
    parts.append(make_table(["代码", "现价与市值", "静态与前瞻PE", "单季增速与命中路线", "深研裁决与排险"], ns_rows))
    parts.append("<p>当下 4.98% 美债利率下的分层建议：优先锁定同时在 V4 前 7 且通过四成熊市安全门的 AMAT（25.9倍PE）、LRCX（29.3倍PE）与 NVDA（14.8倍PE）；硬件端 DELL（14.9倍PE，单季增 103.4%）与 UI（29.5倍PE）可作为重点补研对象；LSCC（595倍PE）、MRVL（113倍PE且已证伪）、ALAB（96倍PE）与 AVGO（熊市负 53.7%且含大额客户贷款承诺）在当前高息期切忌盲目追高。</p>")

    parts.extend([
        "<h2>二、纯量价与 V2 龙头雷达（DragonPV + DragonV2，截至 2026年12月18日）</h2>",
        "<p>纯量价主升浪（DragonPV US S3 A）：历史 10 槽持有 252 日组合年化 16.08%（跑赢 SPY 2.96 个百分点，回撤 31.5%），内置 SPY 200 日年线熊市保护门。因为 12月18日 SPY 收 727.39 低于年线 731.55，当前大盘门处于关闭态（GATE OFF），以下前 10 只量价高分股仅作备选观察，等 SPY 站回 731.55 以上再重新启用。</p>",
    ])
    pv_rows = []
    for r in m["dragon_pv_latest"][:10]:
        tk = r["ticker"]
        pv_rows.append([
            tk,
            f"量价分 {fmt_num(r.get('signal_score'),0)}",
            f"{fmt_num(r.get('yf_px'),2)}美元 / {fmt_mcap(r.get('yf_mcap_b'))}",
            f"20日{fmt_pct(r.get('r20_pct'))} / 63日{fmt_pct(r.get('r63_pct'))}",
            str(r.get("fund_overlap_detail") or "纯量价独苗"),
        ])
    parts.append(make_table(["备选代码(当前关门)", "量价评分", "现价与市值", "阶段涨幅", "与基本面策略重叠"], pv_rows))

    parts.append("<p>DragonV2 600 因子主升大榜（V2 MainWave Grand）：红队审计证实仅宽池冷却版（Broad Cooldown）过铁通，1 年净大牛率 20.04%（较同波动率对照组高 6.13 个百分点，p 值 0.0016），2 年净大牛率 17.39%（高 4.96 个百分点，p 值 0.0117）；10 槽固定持有版与纯股记忆版未过全量红队，仅作辅助观察。12月18日最新达 90 分线的 6 只观察股明显集中在医药、炼化与防守支付（ILMN、RVMD、VLO、CPAY、WST、TWLO），侧面印证当下高利率下资金偏防御轮动。</p>")
    v2_rows = []
    for r in m["dragon_v2_latest"][:10]:
        tk = r["ticker"]
        p90 = "达90分线" if r.get("pass_grand_t90") else "未达线观察"
        v2_rows.append([
            f"{tk} ({p90})",
            f"总分{fmt_num(r.get('score_grand'),0)} / 融合{fmt_num(r.get('score_fused'),0)}",
            f"{fmt_num(r.get('yf_px'),2)}美元 / {fmt_mcap(r.get('yf_mcap_b'))}",
            f"20日{fmt_pct(r.get('r20_pct'))} / 63日{fmt_pct(r.get('r63_pct'))}",
            f"4Active:{'是' if r.get('in_fund_4active') else '否'} / B4_6:{'是' if r.get('in_fund_b4_6') else '否'}",
        ])
    parts.append(make_table(["代码与门槛状态", "V2量价得分", "现价与市值", "阶段涨幅", "基本面共振"], v2_rows))
    return wrap_html("困境反转与量价龙头雷达（2026年12月21日）", parts)

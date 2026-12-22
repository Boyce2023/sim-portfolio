#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Builders (Part 1B): V4 双层选股（主榜与发现雷达） and 排雷与参考."""
from __future__ import annotations

from feishu_pick_common import esc, fmt_mcap, fmt_num, fmt_pct, fmt_ssot, make_table, wrap_html


def build_v4_doc(m: dict, yf_spot: dict) -> str:
    ssot = m["ssot"]
    held = set(m["held_tickers"])
    parts = [
        "<p><mark>V4 双层体系总结论（截至 2026年12月18日收盘）：覆盖 100 亿美元以上美股与外国龙头共 740 只（250 亿美元以上 405 只，外国 20F/40F/6K 龙头 13 只）。主榜前 10 名为 NVDA、MSFT、ASML、INTU、AMAT、TSM、LRCX、GOOG、NFLX、MA，同时独立发现雷达输出 17 只 250 亿美元以上双桶共振线索。</mark></p>",
        "<h2>一、体系架构与 30 年真实回测战绩（含近 5 年弱点披露）</h2>",
        "<p>层一 V4 Core 为四维等权稳态复利主榜：P1 质量与资本配置、P2 创新护城河与内生增长、P3 38 位成长与长牛基金经理并集仓位线、P4 抗跌估值与瓶颈所有者盈余，叠加连续 G5 风险扣分（整套模型共 22 条平滑曲线，零硬断崖、零永久黑名单）。仓位按 S1 超额分线性加权（前 15 名，单股封顶 15%）。</p>",
    ]
    bt_rows = [
        ["头部200池（Causal Top200）", "年化16.98%(跑赢SPY 6.79pp)", "盲测年化20.35%(跑赢SPY 5.89pp)", "近5年11.58%(跑赢SPY 0.12pp)", "30年最大回撤47.3%，盲测回撤36.4%"],
        ["250亿美元池（V2 25B Equiv）", "年化13.27%(跑赢SPY 3.08pp)", "盲测年化20.74%(跑赢SPY 6.28pp)", "近5年10.58%(跑输SPY 0.88pp)", "盲测Calmar(卡尔玛) 0.56，月胜率67.2%"],
        ["100亿美元池（Eq10B）", "年化15.88%(跑赢SPY 5.68pp)", "盲测年化21.37%(跑赢SPY 6.91pp)", "近5年11.59%(跑赢SPY 0.14pp)", "盲测Sharpe 1.13，15个历史切分日零漂移"],
    ]
    parts.append(make_table(["市值池口径", "30年全期(1996至2026)", "盲测OOS(2017至2026)", "近5年真实表现", "回撤与稳定性核验"], bt_rows))
    parts.append("<p>诚实说明弱点：近 5 年（含 2022 暴力加息杀估值与后期超大盘极致抱团）V4 主榜收益与标普 500 基本持平，说明纯量化打分在高息估值切换期仍需叠加深研四成熊市安全门与发现雷达，不能机械照单全买。</p>")

    parts.append("<h2>二、V4 Core 250 亿美元以上前 25 名实盘主榜（2026年12月18日收盘）</h2>")
    t1_rows = []
    for r in m["v4_top30"][:25]:
        tk = r["ticker"]
        tag = " [持仓]" if tk in held else (" [外企]" if r.get("is_foreign_xbrl") else "")
        wt = r.get("s1_target_weight_25b_pct")
        wt_s = f"{wt:.1f}%" if wt and wt > 0 else "观察"
        p4_s = f"{fmt_num(r.get('P1_v4'),0)}/{fmt_num(r.get('P2_v4'),0)}/{fmt_num(r.get('P3_v4'),0)}/{fmt_num(r.get('P4_v4'),0)}"
        wflag = r.get("side_panel_watch_flags") or "无"
        ss_txt = fmt_ssot(ssot.get(tk))
        t1_rows.append([
            f"第{int(r['rank_v4_25b'])} {tk}{tag}",
            f"{r['buwen_score_v4']:.2f} / 权重{wt_s}",
            f"{fmt_num(r.get('close_latest'),2)}美元 / {fmt_mcap(r.get('mcap_live_b'))}",
            f"四维 {p4_s}",
            f"{ss_txt} | 标签:{wflag}",
        ])
    parts.append(make_table(["排名与代码", "V4总分与S1权重", "现价与市值", "P1/P2/P3/P4", "深研裁决与风险标签"], t1_rows))

    parts.append("<h2>三、13 家外国龙头透明入榜全清单（20F / 40F / 6K）</h2>")
    fpi_rows = []
    for r in m["v4_foreign"]:
        tk = r["ticker"]
        rk = f"第{int(r['rank_v4_25b'])}" if r.get("rank_v4_25b") else "未进25B"
        fpi_rows.append([
            f"{tk} ({rk})",
            f"{fmt_num(r.get('buwen_score_v4'),2)}分",
            f"{fmt_num(r.get('close_latest'),2)}美元 / {fmt_mcap(r.get('mcap_live_b'))}",
            f"{r.get('form') or '无'} 截至{r.get('end_dt') or '无'}",
            fmt_ssot(ssot.get(tk)),
        ])
    parts.append(make_table(["外国龙头与排名", "V4得分", "现价与市值", "财报来源与截止日", "深研裁决"], fpi_rows))

    parts.append("<h2>四、层二：V4 发现雷达双桶共振高赔率线索（250 亿美元以上，共 17 只）</h2>")
    parts.append("<p>发现雷达专门捕捉主榜因为历史盈利尚薄或估值偏高而漏掉的三类高弹性标的：B1 S曲线盈利拐点、B2 现金订单积压跳涨（剔金融浮存与大宗）、B3 顶级大佬重仓加码与外国龙头，仅供选题深研，不混入主榜排序。</p>")
    rad_rows = []
    for r in m["v4_radar_25b_top25"]:
        if (r.get("n_buckets") or 0) < 2:
            continue
        tk = r["ticker"]
        rad_rows.append([
            tk,
            f"{fmt_num(r.get('close_latest'),2)}美元 / {fmt_mcap(r.get('mcap_live_b'))}",
            f"V4 {fmt_num(r.get('buwen_score_v4'),1)}分",
            str(r.get("radar_buckets") or ""),
            fmt_ssot(ssot.get(tk)),
        ])
    parts.append(make_table(["代码", "现价与市值", "V4参考分", "双桶命中来源", "深研裁决与排险"], rad_rows))

    parts.append("<h2>五、当前 10 只美股持仓 V4 对标摘要（纯信息对照，不含交易指令）</h2>")
    hold_rows = [
        ["NVDA (24.3%)", "V4第1(86.74)", "141.22美元 / 3.39万亿美元", "T2 持有不追高(熊市负38.6%)", "同赛道前三：NVDA / ASML / AMAT"],
        ["MSFT (4.5%)", "V4第2(86.09)", "452.15美元 / 3.37万亿美元", "T3 估值偏贵(熊市负40.1%)", "同赛道前三：MSFT / INTU / FICO"],
        ["LRCX (18.7%)", "V4第7(81.12)", "197.18美元 / 2476亿美元", "T2 核心持有(熊市负32.2%)", "同赛道前三：NVDA / ASML / AMAT"],
        ["LLY (14.1%)", "V4第20(77.08)", "1315.00美元 / 1.18万亿美元", "T4 破四成安全门(负60.0%)", "带利润率见顶预警标签"],
        ["NTRA (47.8%)", "V4第215(55.43)", "313.08美元 / 451亿美元", "T1 核心持有(熊市负32.9%)", "进发现雷达B1+B3双桶；含SBC提示"],
        ["NET (4.7%)", "V4第288(50.54)", "374.83美元 / 1339亿美元", "未入库(12/14签86亿AI大单)", "含SBC提示，需补深研模型"],
        ["U (8.6%) / GH (15.1%)", "V4 42.79 / 38.31", "49.94 / 175.98美元", "U未入库 / GH深研证伪(T4)", "100亿至250亿档，均低于250亿主池"],
        ["IAG (32.7%) / SPCX (3.6%)", "无V4分", "17.04 / 154.00美元", "未入库", "IAG低于100亿池；SPCX数据不足"],
    ]
    parts.append(make_table(["当前持仓与仓位", "V4排名与得分", "现价与市值", "深研裁决", "同赛道对标与提示"], hold_rows))
    return wrap_html("V4 双层选股：全市场主榜与独立发现雷达（2026年12月21日）", parts)


def build_antifraud_hub(m: dict, yf_spot: dict) -> str:
    parts = [
        "<p><mark>2026年12月21日更新说明：本目录保留原有「财报防伪（121股原表）」与「但斌持仓参考」两篇子文档不变，并在本页新增 12月最新上线的四行业财务清洗口径与 2026 Q3/Q4 财报季新暴露的六大高危会计与估值陷阱。</mark></p>",
        "<h2>一、12月最新实盘暴露的六大典型会计与估值陷阱（选股必核）</h2>",
    ]
    trap_rows = [
        ["Broadcom (AVGO)", "客户融资与表外担保放大", "FY26 10K Note 14 在 720 亿美元残值担保之外，新增 157 亿美元客户延迟提款贷款承诺与 55 亿 SPE 违约担保；涨至 391 美元后熊市回撤负 53.7%"],
        ["Micron (MU) / 存储链", "周期顶峰假低 PE 诱饵", "单季营收暴增 366%，前瞻 PE 低至 3.9 倍，但 2027 年 HBM 供给过剩风险未消，客观熊市底价 467 美元（回撤 42.1%），切忌按 3.9 倍线性外推"],
        ["GE Vernova (GEV)", "客户预收款虚高自由现金流", "9M26 表观自由现金流 153 亿美元中包含 195 亿美元客户预收押金流入，还原真实利润与长交期瓶颈后现价熊市回撤 47.0%"],
        ["Cboe (CBOE)", "过手清算流水压低表观 PEG", "财报总营收混入清算过手流水，导致量化筛查算出 0.11 倍虚假低 PEG，必须按净营收与营业利润增速重算"],
        ["MPWR / 科技软件链", "高额未摊销 SBC 剪刀差", "MPWR 7月新授绩效股将未摊销 SBC 推至 8.16 亿美元，严重拉大 GAAP 与 Non GAAP 盈利差距；所有科技股必须将全额 SBC 视同现金成本扣除"],
        ["Tempus (TEM) / 烧钱生科", "软件资本化掩盖真实失血", "资本化软件 9 个月暴涨 6.7 倍掩盖经营亏损；AI 制药概念 5 家烧钱公司 3 年合计失血 42 亿美元，选股只认扣 SBC 真自由现金流"],
    ]
    parts.append(make_table(["典型案例", "会计或估值失真类型", "一手财报核验事实与规避原则"], trap_rows))
    parts.extend([
        "<h2>二、12月已代码化上线的四行业统一财务清洗规则</h2>",
        "<p>为了避免用同一把尺子误杀不同商业模式，V4 选股底层已强制接入分行业财务清洗模块：第一，金融与地产统一改走 PB 与 PE 口径，不拿毛利率卡脖子；第二，非科技并购密集型公司统一看剔除商誉后的有形资本回报率（roic ex goodwill）；第三，全市场同步核验现金收款增速、真实自由现金流净利比与资本开支折旧比；第四，半导体与电力等瓶颈赛道加看扣 SBC 后的所有者盈余收益率。</p>",
        "<h2>三、下属两篇完整参考子文档</h2>",
        "<p>子文档一保留全池 121 只美股四年年报与季报原数防伪审计明细，适合逐只回查过手流水与增发股本稀释历史。子文档二「但斌持仓参考」及「但斌逐季持仓与集中度实测」保留东方港湾海外 13F 集中度实证与 2021 至 2022 加息期教训，用来校准当前 4.98% 美债利率下的仓位纪律。</p>",
    ])
    return wrap_html("财务防伪与持仓参考（2026年12月21日更新）", parts)

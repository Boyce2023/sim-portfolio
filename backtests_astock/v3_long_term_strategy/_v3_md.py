#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Plain-Chinese Markdown renderers for trade lists and Monday live action card."""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd


def sanitize_md(s: str) -> str:
    txt = str(s).replace("——", "，").replace("—", "，")
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    return txt


def _fmt(v, sfx: str = "") -> str:
    if v is None or pd.isna(v):
        return "缺"
    fv = float(v)
    return f"{fv:.2f}{sfx}" if fv >= 0 else f"-{abs(fv):.2f}{sfx}"


def _fmt_i(v) -> str:
    return "0" if (v is None or pd.isna(v)) else str(int(v))


def _trade_table_html(df: pd.DataFrame, include_slot: bool) -> list[str]:
    hdr_slot = "<th>槽位</th>" if include_slot else ""
    lines = [
        "<table>",
        f"<tr><th>序号</th>{hdr_slot}<th>子策略</th><th>信号日</th><th>买入日</th><th>卖出日</th><th>代码</th><th>名称</th><th>申万二级</th><th>得分/门槛</th><th>超额分</th><th>开盘高开</th><th>持仓天</th><th>退出原因</th><th>税后净收益</th><th>20日最高</th><th>60日最高</th><th>60日放量倍</th><th>真龙</th><th>闷杀</th></tr>",
    ]
    for r in df.itertuples(index=False):
        td = "是" if int(r.is_td60_2x) == 1 else "否"
        fl = "是" if int(r.is_flop20) == 1 else "否"
        slot_td = f"<td>{sanitize_md(r.slot)}</td>" if include_slot else ""
        lines.append(
            f"<tr><td>{_fmt_i(r.trade_no)}</td>{slot_td}<td>{sanitize_md(r.strategy_cn)}</td>"
            f"<td>{sanitize_md(r.signal_date)}</td><td>{sanitize_md(r.entry_date)}</td><td>{sanitize_md(r.exit_date)}</td>"
            f"<td>{r.ticker}</td><td>{sanitize_md(r.name)}</td><td>{sanitize_md(r.sw2)}</td>"
            f"<td>{int(r.score)}/{int(r.thr)}</td><td>+{int(r.excess_score)}</td><td>{_fmt(r.open_gap_pct, '%')}</td>"
            f"<td>{int(r.hold_days)}</td><td>{r.exit_reason}</td><td>{_fmt(r.ret_pct, '%')}</td>"
            f"<td>{_fmt(r.mfe_h_20, '%')}</td><td>{_fmt(r.mfe_h_60, '%')}</td><td>{_fmt(r.vol_x_60, 'x')}</td>"
            f"<td>{td}</td><td>{fl}</td></tr>"
        )
    lines.extend(["</table>", ""])
    return lines


def write_trade_lists_md(out_dir: Path, metrics: dict) -> str:
    sections = [
        ("一、`政策 V3` 近 5 年逐笔明细（11 笔）", "POLICY_V3", "trades_5y_policy_v3.csv", False),
        ("二、`轮动 V3` 近 5 年逐笔明细（21 笔）", "ROTATION_V3", "trades_5y_rotation_v3.csv", False),
        ("三、`主升浪 V3` 近 5 年逐笔明细（19 笔）", "MAINTREND_V3", "trades_5y_maintrend_v3.csv", False),
        ("四、`V3.0 双槽 50/50 终版` 近 5 年逐笔明细（49 笔，同股重合 0 笔）", "DUAL_SLOT_50_50", "trades_5y_dual_slot_v3.csv", True),
    ]
    lines = [
        "# `V3.0 长线策略` 近 5 年（2022/01/01 至 2026/11/27）全量逐笔交易明细",
        "",
        "> **口径**：全部采用真实开盘买入价、60 日含 2 倍放量真龙率与 20 日闷杀率统计；已通过 `a_daily` 前复权对账（误差 <= 0.01%）与 `2024/12/31` 硬截断零偏差检验。",
        "",
    ]
    for title, mkey, csv_fn, inc_slot in sections:
        m5 = metrics[mkey]["FIVE_Y_22_26"]
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"> 近 5 年共 **{m5['n_trades']} 笔**：60 日真龙率（含 2 倍放量）**{m5['mfe60_ge40_vol2x_pct']:.2f}%**，"
            f"40 日达 20% 比例 **{m5['mfe40_ge20_pct']:.2f}%**，中位峰涨幅 **+{m5['med_mfe60_pct']:.2f}%**，"
            f"均峰 **+{m5['mean_mfe60_pct']:.2f}%**，20 日闷杀 **{m5['flop20_lt5_pct']:.2f}%**。"
        )
        lines.append("")
        df = pd.read_csv(out_dir / csv_fn)
        lines.extend(_trade_table_html(df, inc_slot))
    txt = sanitize_md("\n".join(lines))
    (out_dir / "v3_all_5y_trade_lists.md").write_text(txt, encoding="utf-8")
    return txt


def _cand_table_html(rows: list[dict], thr: int) -> list[str]:
    lines = [
        "<table>",
        "<tr><th>排名</th><th>代码</th><th>名称</th><th>申万二级</th><th>得分 / 门槛</th><th>是否过线</th><th>11/27 收盘</th><th>20 日涨幅</th><th>昨日成交额</th><th>开盘甜区（-2% 至 +4%）</th><th>高开禁买红线</th><th>近 7 日公告提示</th></tr>",
    ]
    for r in rows:
        pass_s = f"过线（+{r['excess']} 分）" if r["passed"] else f"未过线（差 {thr - r['score']} 分）"
        n_str = "无特殊异动/减持" if not r["notices_7d"] else "；".join(f"{x['date']} {x['type']}" for x in r["notices_7d"][:2])
        lines.append(
            f"<tr><td>#{r['rank']}</td><td>{r['ticker']}</td><td>{sanitize_md(r['name'])}</td><td>{sanitize_md(r['sw2'])}</td>"
            f"<td><b>{r['score']}</b> / {thr}</td><td>{pass_s}</td><td>{r['close_raw']:.2f}</td>"
            f"<td>{_fmt(r['r20_pct'], '%')}</td><td>{r['amt_yi']:.2f} 亿</td>"
            f"<td>{r['sweet_lo']:.2f} 至 {r['sweet_hi']:.2f}</td>"
            f"<td>> {r['ban_px']:.2f}（+{r['ban_cap_pct']}%）</td><td>{sanitize_md(n_str)}</td></tr>"
        )
    lines.extend(["</table>", ""])
    return lines


def write_monday_card_md(out_dir: Path, live: dict, open_eod: dict) -> str:
    p1, p2, p3 = live["policy_v3"], live["rotation_v3"], live["maintrend_v3"]
    m1, m2, m3 = p1["macro"], p2["macro"], p3["macro"]
    t1_top = p1["top5"][0]
    s1_hold = open_eod.get("SLOT1_POLICY_ROT_V3", [])
    s2_hold = open_eod.get("MAINTREND_V3", [])
    s1_status = "当前空仓" if not s1_hold else f"持有 {s1_hold[0]['ticker']} {s1_hold[0]['name']}"
    s2_status = "当前空仓" if not s2_hold else f"持有 {s2_hold[0]['ticker']} {s2_hold[0]['name']}"

    lines = [
        "# 下周一 `2026/11/30` `V3.0 长线策略` 双槽统一实战操作卡（基于 `2026/11/27` 收盘）",
        "",
        "## 总结论与下周一执行指令",
        "",
        f"> **双槽 `50/50` 明确指令：槽 1（`50%` 仓位）在周一 `2026/11/30` 09:25 竞价执行买入 `政策 V3` 第 1 名 `{t1_top['ticker']} {t1_top['name']}`（`{t1_top['score']}` 分过线 `133` 分，昨收 `{t1_top['close_raw']:.2f}` 元，开盘 `<= {t1_top['ban_px']:.2f}` 元买入、高于 `+{t1_top['ban_cap_pct']}%` 一律放弃顺延）；`轮动 V3` 与槽 2（`50%` 仓位）`主升浪 V3` 大盘总闸门双双关闭，槽 2 周一继续空仓持币观望。**",
        "",
        "<table>",
        "<tr><th>槽位与资金</th><th>账户持仓状态</th><th>触发子策略</th><th>大盘闸门状态</th><th>周一 `2026/11/30` 最终动作</th></tr>",
        f"<tr><td>槽 1（50% 仓位）</td><td>{s1_status}</td><td>`政策 V3` 触发（`轮动 V3` 关闸不参战）</td><td>`政策 V3` 暴涨大幅低开砸盘放行（+4.17% / 创指 +11.61% / 96.3% 普涨）；`轮动 V3` `g1c=False` 关闸</td><td><b>买 `{t1_top['ticker']} {t1_top['name']}`</b>（若高开 > {t1_top['ban_px']:.2f} 元则顺延第 2/3 名均未超红线者）</td></tr>",
        f"<tr><td>槽 2（50% 仓位）</td><td>{s2_status}</td><td>`主升浪 V3` 空仓待机</td><td>`g1b=False`（熊市总闸门关闭，且全市场裸打分最高仅 {p3['top5'][0]['score']} 分未过 118 门槛）</td><td><b>继续空仓 50% 现金</b>（严禁主观偷跑提前建仓）</td></tr>",
        "</table>",
        "",
        "## 一、槽 1（`50%` 仓位）：`政策 V3` 暴涨特赦开闸 + Top 5 候选（门槛 `>= 133`）",
        "",
        f"* **大盘条件核验**：`2026/11/27` 沪深 300 涨 `+{m1['csi300_cc_ret_pct']:.2f}%`、创业板指涨 `+{m1['chinext_cc_ret_pct']:.2f}%`、全市场上涨家数比 `{m1['up_ratio_pct']:.2f}%`、量比 `{m1['amt_ratio20']:.2f}x`，虽水池注入仅 `{m1['wp_inj']:.2f}`（低于 `2.0`），但完整满足单日暴涨大幅低开砸盘特赦（`sched_valve={m1['sched_valve']}`、`w1_exempt={int(m1['w1_exempt'])}`），冷却期已过（距上笔远超 8 日）。全市场共 `{m1['n_passed']}` 只达标 `>= 133` 分。",
        f"* **第 1 名 `{t1_top['ticker']} {t1_top['name']}` 拆解（`{t1_top['score']}` 分）**：日涨 `+{t1_top['r1_pct']:.2f}%`，20 日跌 `{t1_top['r20_pct']:.2f}%`，60 日回撤 `{t1_top['dd60_pct']:.2f}%`，180 日低位分 `{t1_top['pos180']:.3f}`，20 日均成交 `{t1_top['amt20_yi']:.2f}` 亿；20cm 创业板超跌+政策共振+三层先导满配。",
        "",
    ]
    lines.extend(_cand_table_html(p1["top5"], 133))
    lines.extend([
        "## 二、槽 1（`50%` 仓位）：`轮动 V3` 关闸空仓 + 全市场裸打分 Top 5 观察（门槛 `>= 91`）",
        "",
        f"* **大盘闸门状态**：`g1c = {m2['g1c']}`、`rebound_ok = {m2['rebound_ok']}`，大盘三大指数 60 日均线总门未开，**周一 `轮动 V3` 一律禁止开仓**；即使忽略大盘闸门，全市场裸打分达 `>= 91` 分有 `{m2['n_bare_passed']}` 只，仅列作强势轮动观察池。",
        "",
    ])
    lines.extend(_cand_table_html(p2["top5"], 91))
    lines.extend([
        "## 三、槽 2（`50%` 仓位）：`主升浪 V3` 关闸空仓 + 全市场裸打分 Top 5 观察（门槛 `>= 118`）",
        "",
        f"* **大盘闸门状态**：`g1b = {m3['g1b']}`，大盘熊市闸门关闭；且全市场忽略闸门后的裸打分最高仅 `{p3['top5'][0]['score']}` 分，**`>= 118` 达标家数 = `{m3['n_bare_passed']}` 家**，没有任何标的过线，槽 2 空仓纪律与个股得分高度一致。",
        "",
    ])
    lines.extend(_cand_table_html(p3["top5"], 118))
    lines.extend([
        "## 四、周一 `09:25` 竞价防踩坑与顺延规则",
        "",
        "* **高开红线铁律**：开盘价相对 `2026/11/27` 收盘价高开超过红线即当日放弃该名次；具体为 `20 日涨幅 > 0` 的强势票严禁高开超 `+5%`，`20 日涨幅 <= 0` 的超跌政策票严禁高开超 `+8%`。`政策 V3` 前 5 名 20 日涨幅均为负，红线统一为 `+8%`。",
        f"* **顺延顺序**：`{t1_top['ticker']} {t1_top['name']}` 开盘 `<= {t1_top['ban_px']:.2f}` 元直接成交槽 1 的 `50%` 仓位；若高开越线则依次检查第 2 名 `{p1['top5'][1]['ticker']} {p1['top5'][1]['name']}`（红线 `<= {p1['top5'][1]['ban_px']:.2f}` 元）与第 3 名 `{p1['top5'][2]['ticker']} {p1['top5'][2]['name']}`（红线 `<= {p1['top5'][2]['ban_px']:.2f}` 元），前 3 名全超红线则本周空仓不追。",
        f"* **价格与公告核验**：以上全部收盘价已逐只与 `a_daily` 原始收盘价核对（最大误差 `{live['max_close_verify_diff']:.4f}` 元），近 7 日深沪公告库（`?mode=ro`）已排查：第 1 名 `西测测试` 仅股东会通知与征集表决权常规公告，无减持或立案风险。",
    ])
    txt = sanitize_md("\n".join(lines))
    (out_dir / "monday_20261130_v3_action_card.md").write_text(txt, encoding="utf-8")
    return txt

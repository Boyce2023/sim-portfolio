#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_report.py — Package summary.json and high-density report.md from Modules 1-5 caches."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204")
CACHE = OUT_DIR / "_cache"


def _fmt_cell(ep_d: dict[str, Any], hkey: str = "h1_030", h80: str = "h1_080") -> str:
    if not ep_d or ep_d.get("n", 0) == 0 or hkey not in ep_d:
        return "n=0"
    v = ep_d[hkey]
    v80 = ep_d.get(h80, {})
    m80 = v80.get("mean", "-")
    return f"n={ep_d['n']:,} | op={ep_d.get('open_pct', 0):+.2f}% | {v['mean']:+.2f}% (80bps {m80:+.2f}%) | ex={v['ex_raw']:+.2f}% | WR={v['wr']:.1f}%"


def _table(rows: list[tuple[str, dict[str, Any]]], hkey: str = "h1_030", h80: str = "h1_080", extra_h: str = "h3_030") -> str:
    lines = [
        f"| 分组 / 条件 | 2025 DEV ({hkey} / 80bps / vs raw / WR) | 2026 BLIND OOS ({hkey} / 80bps / vs raw / WR) | {extra_h} (2025 / 2026 vs raw) |",
        "|---|---|---|---|",
    ]
    for label, b in rows:
        d25 = b.get("DEV_2025", {})
        d26 = b.get("BLIND_OOS_2026", {})
        c25 = _fmt_cell(d25, hkey, h80)
        c26 = _fmt_cell(d26, hkey, h80)
        e25 = d25.get(extra_h, {})
        e26 = d26.get(extra_h, {})
        ex_s = f"{e25.get('mean', '-')}% (ex {e25.get('ex_raw', '-')}) / {e26.get('mean', '-')}% (ex {e26.get('ex_raw', '-')})"
        lines.append(f"| `{label}` | {c25} | {c26} | {ex_s} |")
    return "\n".join(lines)


def main() -> None:
    d123 = json.loads((CACHE / "mod123.json").read_text(encoding="utf-8"))
    d45 = json.loads((CACHE / "mod45.json").read_text(encoding="utf-8"))
    d5x = json.loads((CACHE / "mod5_extra.json").read_text(encoding="utf-8"))

    # Merge sharpened Module 5 into summary
    d45["module5"]["overnight_bearish_sharpened"] = d5x
    summary = {
        "meta": {
            "source_messages": 186744,
            "pit_ok_messages": 186501,
            "dev_period": "2025-02-13..2025-12-31",
            "blind_oos_period": "2026-01-01..2026-12-03",
            "fee_modes": ["30bps", "80bps"],
            "tradable_universe": "SH/SZ non-ST, listed_days>5, non-yizi_open, is_dt_exact deferred, zero .BJ",
        },
        **d123,
        **d45,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md: list[str] = []
    md.append("# ZSXQ 1.8年全量事件研究图谱 (2025 DEV vs 2026 BLIND OOS)\n")
    md.append("- 数据范围: `186,744` 条 ZSXQ 原始帖 (`186,501` 条严格通过 `parsed_time < next_open_trade_date 09:25` PIT 门禁)，合并 `a_daily` + `a_delisted_daily` (`qfq_factor` 前复权，剔除 `.BJ` / `ST` / 上市`<=5`日 / `09:25` 一字涨停，跌停顺延)。")
    md.append("- 样本切分: **DEV = 2025-02-13..2025-12-31** vs **BLIND_OOS = 2026-01-01..2026-12-03**；所有收益均以 `T0 09:25` 开盘买入、扣除 `30bps` 与 `80bps` 双边费用计算，超额 `ex` 为同日匹配 ZSXQ 原始股票池均值 (`matched raw pool excess`)。\n")

    md.append("## 一、基准池对照 (Raw Baseline)")
    md.append(_table([
        ("全量过夜提到股 (n_tk>=1)", summary["raw_pool_baseline"]),
        ("聚焦过夜提到股 (1<=n_tk<=5)", summary["module1"]["focused_baseline"]),
    ], "h1_030", "h1_080", "h5_030"))
    md.append("")

    md.append("## 二、模块一：数字量级与业绩阶梯 (多大的数字、财报才有效)")
    m1 = summary["module1"]
    md.append("### 1. 订单金额 (`亿`) 与涨价幅度 (`%`) 阶梯 (`T+1` & `T+5`)")
    md.append(_table([
        ("订单 <1亿", m1["order_size"]["order_lt1"]),
        ("订单 1-5亿", m1["order_size"]["order_1_5"]),
        ("订单 5-20亿", m1["order_size"]["order_5_20"]),
        ("订单 >=20亿", m1["order_size"]["order_ge20"]),
        ("涨价 <5%", m1["price_hike"]["price_lt5"]),
        ("涨价 5-15%", m1["price_hike"]["price_5_15"]),
        ("涨价 15-30%", m1["price_hike"]["price_15_30"]),
        ("涨价 >=30%", m1["price_hike"]["price_ge30"]),
        ("涨价函 / 调价通知", m1["price_hike"]["kw_price_letter"]),
        ("断供 / 停产 / 减产", m1["price_hike"]["kw_halt_cutoff"]),
        ("缺货 / 紧缺 / 排单", m1["price_hike"]["kw_shortage"]),
    ], "h1_030", "h1_080", "h5_030"))
    md.append("")
    md.append("### 2. 业绩增速、产能扩张与资金流交叉验证 (`T+1` & `T+5`)")
    md.append(_table([
        ("业绩同比 30-50%", m1["earnings"]["earn_30_50"]),
        ("业绩同比 50-100%", m1["earnings"]["earn_50_100"]),
        ("业绩同比 >=100%", m1["earnings"]["earn_ge100"]),
        ("业绩扭亏", m1["earnings"]["earn_turnaround"]),
        ("业绩超预期", m1["earnings"]["earn_beat"]),
        ("产能/订单翻倍", m1["capacity_capex"]["cap_double"]),
        ("满产/排单/紧缺扩产", m1["capacity_capex"]["cap_full_queue"]),
        ("扩产投资 >=5亿", m1["capacity_capex"]["cap_invest_ge5"]),
        ("涨价+前日放量收涨+温和开盘", m1["flow_crosscheck"]["price_any__prev_flow_plus_open"]),
        ("涨价+无资金+低开", m1["flow_crosscheck"]["price_any__no_flow_weak_open"]),
    ], "h1_030", "h1_080", "h5_030"))
    md.append("")

    md.append("## 三、模块二：信息硬度谱 (扎实信息 vs 飘忽信息)")
    m2 = summary["module2"]
    md.append(_table([
        ("SOLID 全部 (有硬数字+强信源)", m2["SOLID_all"]),
        ("MID 中性一般", m2["MID_all"]),
        ("FLAKY 飘忽全部", m2["FLAKY_all"]),
        ("SOLID + 一线大厂产业链", m2["SOLID_tier1"]),
        ("SOLID + OCR长图表(>100字)", m2["SOLID_ocr100"]),
        ("SOLID + 涨价/订单频道", m2["SOLID_price_order"]),
        ("FLAKY 明确传闻/小作文", m2["FLAKY_rumor"]),
        ("FLAKY 无数字纯口号", m2["FLAKY_hype_nonum"]),
        ("SOLID + 真实资金确认", m2["SOLID_flow_conf"]),
        ("SOLID + 无资金低开", m2["SOLID_no_flow"]),
    ], "h1_030", "h1_080", "h5_030"))
    md.append("")

    md.append("## 四、模块三：海外催化时段矩阵 (什么赛道在什么时段有效)")
    m3 = summary["module3"]
    md.append("### 1. 过夜海外赛道总览 (`T+1` & `T+3`)")
    ov_names = [
        ("Nvidia/GPU/光模块/CPO", "ov_nvda_aihw"),
        ("OpenAI/AI应用/大模型", "ov_openai_app"),
        ("Tesla/人形机器人/智驾", "ov_tesla_robot"),
        ("TSMC/CoWoS/HBM/半导体", "ov_tsmc_semi"),
        ("Apple/果链/端侧", "ov_apple_chain"),
        ("美债/Fed/关税/原油黄金", "ov_macro_comm"),
    ]
    md.append(_table([(lbl, m3["overnight_by_domain"][k]) for lbl, k in ov_names], "h1_030", "h1_080", "h3_030"))
    md.append("")
    md.append("### 2. 关键赛道 x 精确时段切片 (盘后 `15:00-24:00` vs 凌晨 `00:00-07:30` vs 盘前 `07:30-09:25` vs 盘中次日)")
    win_rows = []
    for lbl, k in ov_names:
        for tw in ("15:00-24:00", "00:00-07:30", "07:30-09:25"):
            win_rows.append((f"{lbl} | {tw}", m3["overnight_domain_x_window"][k][tw]))
        for tw in ("09:30-11:30", "13:00-15:00"):
            win_rows.append((f"{lbl} | 盘中{tw}->次日", m3["intraday_by_domain_window"][k][tw]))
    md.append(_table(win_rows, "h1_030", "h1_080", "h3_030"))
    md.append("")

    md.append("## 五、模块四：注意力衰减半衰期曲线 (说多久市场就没反应了)")
    m4 = summary["module4"]
    days = ["Day1", "Day2", "Day3", "Day4-5", "Day6-10", "Day11+"]
    md.append("### 1. 个股脉冲波次衰减 (沉默>10交易日后首次重提为 Day 1)")
    md.append(_table([(f"个股脉冲 {d}", m4["stock_episode_decay_postburn"][d]) for d in days], "h1_030", "h1_080", "h3_030"))
    md.append("")
    md.append("### 2. 个股60日累计热度 & 题材主线持续性对照")
    decay_extra = [(f"60日累计 {d}", m4["stock_60d_freq_decay_postburn"][d]) for d in days]
    decay_extra += [(f"题材主线爆发 {d}", m4["theme_burst_decay_postburn"][d]) for d in days]
    decay_extra += [
        ("早段Day1-2 + 放量高开确认", m4["stock_decay_x_flow"]["Day1_2__flow_ok"]),
        ("尾段Day6+ + 放量高开确认", m4["stock_decay_x_flow"]["Day6_plus__flow_ok"]),
    ]
    md.append(_table(decay_extra, "h1_030", "h1_080", "h3_030"))
    md.append("")

    md.append("## 六、模块五：负面与派发信号图谱 (什么情况是真下跌)")
    m5 = summary["module5"]
    md.append("### 1. 过夜负面与利好出货模式 (`T+1` & `T+5`)")
    neg_rows = [
        ("原始避雷风险分类 (noise对照)", m5["overnight_bearish_patterns"]["5a_raw_cat_risk"]),
        ("减持/问询/立案 (非bullish)", m5["overnight_bearish_sharpened"]["reg_nonbull"]),
        ("砍单/不及预期 (非bullish)", m5["overnight_bearish_sharpened"]["cut_nonbull"]),
        ("辟谣/澄清 (非bullish)", m5["overnight_bearish_sharpened"]["debunk_nonbull"]),
        ("5日涨>=15%+利好+昨日放量>=2.5x收跌", m5["overnight_bearish_sharpened"]["dump_r5_15_t1_vol25_red"]),
        ("5日涨>=25%+利好+昨日放量>=2x盘中跌>=3%", m5["overnight_bearish_sharpened"]["dump_r5_25_vol2_red3"]),
        ("5日涨>=15%+利好+今日低开(未放巨量砸)", m5["overnight_bearish_patterns"]["5d_rally15_bull_t0_weak_open"]),
        ("5日涨>=15%+利好+今日高开>=3%", m5["overnight_bearish_patterns"]["5d_rally15_bull_t0_high_open_ge3"]),
    ]
    md.append(_table(neg_rows, "h1_030", "h1_080", "h5_030"))
    md.append("")
    md.append("### 2. 盘中发帖滞后检验 (发帖当日D涨幅分布与次日D+1表现)")
    lag = m5["intraday_lag_dist"]
    md.append(
        f"- **2025 DEV** (n={lag['DEV_2025']['n_stock_days']:,}): 发帖当日已涨`>=5%`占比 **{lag['DEV_2025']['pct_d_ge5']}%** (其中涨停 `{lag['DEV_2025']['pct_d_zt']}%`)，`3-5%`占 `{lag['DEV_2025']['pct_d_3_5']}%`，`<3%`占 `{lag['DEV_2025']['pct_d_lt3']}%` (收跌 `{lag['DEV_2025']['pct_d_neg']}%`)，当日均涨 `{lag['DEV_2025']['mean_d_ret_pct']:+.2f}%`。"
    )
    md.append(
        f"- **2026 BLIND OOS** (n={lag['BLIND_OOS_2026']['n_stock_days']:,}): 发帖当日已涨`>=5%`占比 **{lag['BLIND_OOS_2026']['pct_d_ge5']}%** (其中涨停 `{lag['BLIND_OOS_2026']['pct_d_zt']}%`)，`3-5%`占 `{lag['BLIND_OOS_2026']['pct_d_3_5']}%`，`<3%`占 `{lag['BLIND_OOS_2026']['pct_d_lt3']}%` (收跌 `{lag['BLIND_OOS_2026']['pct_d_neg']}%`)，当日均涨 `{lag['BLIND_OOS_2026']['mean_d_ret_pct']:+.2f}%`。\n"
    )
    in_rows = [
        ("盘中全部 -> 次日开盘买", m5["intraday_next_day_outcomes"]["intra_all"]),
        ("当日已涨停 -> 次日开盘买", m5["intraday_next_day_outcomes"]["intra_d_zt"]),
        ("当日已涨>=5% -> 次日开盘买", m5["intraday_next_day_outcomes"]["intra_d_ge5"]),
        ("当日涨3-5% -> 次日开盘买", m5["intraday_next_day_outcomes"]["intra_d_3_5"]),
        ("当日涨0-3% -> 次日开盘买", m5["intraday_next_day_outcomes"]["intra_d_0_3"]),
        ("当日收跌<0% -> 次日开盘买", m5["intraday_next_day_outcomes"]["intra_d_neg"]),
        ("早盘09:30-11:30且涨<3%", m5["intraday_next_day_outcomes"]["intra_am_early_lt3"]),
        ("午盘13:00-15:00且已涨>=5%", m5["intraday_next_day_outcomes"]["intra_pm_late_ge5"]),
    ]
    md.append(_table(in_rows, "h1_030", "h1_080", "h3_030"))
    md.append("")

    (OUT_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'summary.json'} and {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()

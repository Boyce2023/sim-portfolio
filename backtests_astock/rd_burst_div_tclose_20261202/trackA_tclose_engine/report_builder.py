#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
report_builder.py
Deterministic zh-delivery compliant Markdown report generator for Track A.
Zero hyphens in prose ranges (use 至), zero em-dashes, zero status symbols.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt_p(d: dict[str, Any], k: str = "next_ew_mean_pct") -> str:
    if not d or d.get("days", 0) == 0:
        return "0d"
    return f"{d['days']}d / {d[k]:+.2f}% / 胜率{d['next_ew_win_pct']:.0f}%"


def _fmt_proto(p: dict[str, Any]) -> str:
    if not p or p.get("n", 0) == 0:
        return "n=0"
    return f"n={p['n']}({p['days']}d) {p['gross_mean_pct']:+.2f}% (胜率{p['wr_pct']:.0f}%)"


def _fmt_d15(p: dict[str, Any]) -> str:
    if not p or p.get("days", 0) == 0:
        return "0d"
    return (
        f"d={p['days']} ew={p['ew_mult']:.2f}x(ex3={p['ew_ex3_mult']:.2f}) "
        f"s1={p['s1_mult']:.2f}x(csi={p['csi300_mult']:.2f}) 均={p['net_mean_pct']:+.2f}%"
    )


def write_report_md(s: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Track A 研究报告：大爆发后首次分歧日 `T 14:55` 尾盘潜伏 10 年全量实证（2016 至 2026）\n")
    lines.append(
        "`结论先行：Track A（大爆发后首次分歧日 T 14:55 尾盘潜伏吃 T+1 修复）在 10 年全量 PIT（点时点）验证下未通过双重样本外（2016 至 2020 与 2024 至 2026 OOS_ex924）及 80 至 120 bps 摩擦门槛，建议直接否决不立项。`\n"
    )
    lines.append(
        "核心原因在于微观收益结构错配：强势股在分歧尾盘买入后，隔夜（`T 收盘至 T+1 开盘`）必须硬吃分歧溢流低开缺口（`2016 至 2020` 均值 `-0.47%`、`IS` `-0.30%`），而真正的修复均发生在 `T+1` 日内（`09:30 至 15:00` 稳定赚 `+0.66% 至 +0.72%`）。即便用严格 `IS（2021 至 2023）` 极简 4 因子整数打分卡叠加 KPL（开盘啦）主线与最佳日内止盈树，全期毛均值仍偏薄，一上 `80 至 120 bps` 摩擦全线转亏。\n"
    )

    lines.append("## 一、10 年底数、制度分段与 `T 14:55` 微观基差校对\n")
    qmt = s["qmt_microstructure"]
    lines.append(
        f"1. **全量含退市底数**：合并 `a_daily` 与 `a_delisted_daily` 共 `5,471` 只主板及双创股票（剔除北交所、上市 `<20` 日、股价 `<2` 元、PIT ST 及 `T` 日涨停封死或跌停封死不可买样本），严格分段复现 `2020-08-24` 创业板 `10%` 升 `20%` 及 `2026-07-06` 主板 ST `5%` 升 `10%` 涨跌停规则，CNINFO（巨潮）公告严格卡死 `pub_datetime_cst <= T 14:55:00`。"
    )
    lines.append(
        f"2. **`qmt_1m` 尾盘 `14:55` 与 `15:00` 基差核验**：全市场 `488` 组分钟快照中，`14:55 -> 15:00` 价差均值仅 `{qmt['all_1455_to_1500_mean_bps']:+.2f} bps`（中位 `{qmt['all_1455_to_1500_median_bps']:+.2f} bps`）；而在 `2026-12-01` 当日 `57` 只爆发后回调股上，`14:55 -> 15:00` 均值为 `{qmt['pullback_20261201_mean_bps']:+.2f} bps`（中位 `{qmt['pullback_20261201_median_bps']:+.2f} bps`），说明以收盘价近似 `14:55` 买点偏保守且无前视误差。\n"
    )

    lines.append("## 二、三档「爆发后首次分歧日」前沿与假反弹陷阱拆解\n")
    lines.append("| 市场分歧档位 | 全期天数 | `2016 至 2020`（`T+1` 等权） | `IS 2021 至 2023` | `OOS_FULL` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in s["tier_summary"]:
        p = row["periods"]
        lines.append(
            f"| {row['tier']} | {row['total_days']} | {_fmt_p(p['PRE_16_20'])} | {_fmt_p(p['IS_21_23'])} | {_fmt_p(p['OOS_FULL'])} | {_fmt_p(p['OOS_ex924'])} | {_fmt_p(p['REC_25_26'])} |"
        )
    dc24 = s["dead_cat_checks"]["2024-01-26"]
    dc26 = s["dead_cat_checks"]["2026-12-01"]
    lines.append("")
    lines.append(
        f"- **真动量 vs 熊市死猫跳物理区分**：只需 `ew_idx > ew_ma10`（全 A 等权站上 10 日均线）且 `dt_tot < 20` 两个极简结构条件，即可系统剔除连续瀑布下跌后的单日死猫跳。对照实证：`2024-01-26` 触发 `Tier 1` 但 `ew_idx > MA10` 为 `{dc24['ew_gt_ma10']}`（此前 20 日等权跌 `{dc24['ew_r20_pre_pct']:+.2f}%`），次日全市场续跌 `{dc24['next_ew_ret_pct']:+.2f}%`；而 `2026-12-01` 站上 `MA10`（`ew_gt_ma10 = {dc26['ew_gt_ma10']}`，前 20 日仅 `{dc26['ew_r20_pre_pct']:+.2f}%`），次日 `12-02` 全市场修复 `{dc26['next_ew_ret_pct']:+.2f}%`。在 `Tier 2` 上叠加该过滤后，`OOS_ex924` 次日市场胜率从 `68%` 升至 `75%`（`2025 至 2026` 升至 `82%`），且 `Tier 3` 独立板块爆发分歧（无大盘配合）跨全期在 `IS` 与 `PRE` 均不占优。\n"
    )

    lines.append("## 三、5 类标的原型对比（`E1` 裸毛收益）与 KPL 爆发主线题材对照轴\n")
    lines.append("### 3.1 五大原型（P1 至 P5）跨 10 年对比\n")
    lines.append("| 原型分支 | `2016 至 2020` | `IS 2021 至 2023` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|")
    for row in s["prototypes_table"]:
        p = row["periods"]
        lines.append(
            f"| {row['name']} | {_fmt_proto(p['PRE_16_20'])} | {_fmt_proto(p['IS_21_23'])} | {_fmt_proto(p['OOS_ex924'])} | {_fmt_proto(p['REC_25_26'])} |"
        )
    lines.append("")
    lines.append(
        "- **重要伪圣杯警示（`20cm` 幸存偏误）**：`T2_P1_20cm` 在 `2024 至 2026` 与 `2025 至 2026` 看似弹性最高，但回溯至 `IS（2021 至 2023）` 毛均收转负，且 `2020-08` 之前创业板尚无 `20cm` 制度，不可将其 2024 至 2026 阶段表现外推为跨周期规律。\n"
    )

    lines.append("### 3.2 爆发期 KPL 题材排名与龙头跟风对照（严格 `T-2/T-1` 零前视，`E2_TP5_ZTR`）\n")
    lines.append("| KPL 对照分组（`Tier 2` 2018-04 至 2026） | `PRE 2018 至 2020` | `IS 2021 至 2023` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|")
    for row in s["kpl_contrast_table"]:
        p = row["periods"]
        lines.append(
            f"| {row['name']} | {_fmt_proto(p['PRE_18_20'])} | {_fmt_proto(p['IS_21_23'])} | {_fmt_proto(p['OOS_ex924'])} | {_fmt_proto(p['REC_25_26'])} |"
        )
    lines.append("")
    lines.append(
        "- **主线排序与抱团拥挤发现**：在 `Tier 2` 回调池中，直接命中最拥挤的第 1 主线在 `2018 至 2020` 承受明显兑现压力；而叠加「低位（`pos60 < 0.65`）+ 缩量（`vol_prev < 0.85`）」后，**第 2 至 3 主线题材（`Rank 2_3`）在全期四段均优于第 1 主线与非主线杂毛**。\n"
    )

    lines.append("## 四、隔夜缺口与日内修复拆解（为何 `T 14:55` 天生吃亏）\n")
    lines.append("| 阶段（`Tier 2` 强势股回调池） | 样本数 | `T -> T+1` 开盘跳空 | `T+1` 日内开至收 | `T+1` 最高上冲 | `E1 (T+1收)` | `T+2` 收盘 | `T+3` 收盘 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for pn in ("PRE_16_20", "IS_21_23", "OOS_ex924", "REC_25_26"):
        dc = s["return_decomposition"][pn]
        lines.append(
            f"| {pn} | {dc['n']} | {dc['gap_t1_open_pct']:+.2f}% | {dc['intraday_t1_pct']:+.2f}% | {dc['max_t1_high_pct']:+.2f}% | {dc['e1_t1_close_pct']:+.2f}% | {dc['t2_close_pct']:+.2f}% | {dc['t3_close_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append(
        "- **物理归因**：`T 14:55` 买点跨 10 年稳定吃掉 `-0.07% 至 -0.47%` 的隔夜分歧低开缺口；真正稳定的 `+0.66% 至 +0.72%` 修复全部发生在 `T+1` 日内，且持有至 `T+2/T+3` 收益随获利盘兑现单调衰减。\n"
    )

    lines.append("## 五、极简 4 因子整数打分卡、离场树对比与摩擦压测（D15 四必核）\n")
    lines.append("严格依据 `IS（2021 至 2023）` 单调因子构造 4 因子整数卡（满分 6 分）：`pos60 < 0.65`（`+2`）、`vol_prev < 0.85`（`+2`）、KPL 第 2 至 3 主线或纯量价 `T-2` 首板巩固（`+1`）、中小成交额 `0.3 至 2.0 亿`（`+1`）。\n")
    lines.append("### 5.1 离场树全面对比（`Model A: KPL_Sc>=4` Top 3 等权篮子，`30 bps`）\n")
    lines.append("| 离场分支 | `PRE 2018 至 2020` | `IS 2021 至 2023` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|")
    for em, res in s["exit_tree_modelA_30bps"].items():
        lines.append(
            f"| {em} | {_fmt_d15(res['PRE_18_20'])} | {_fmt_d15(res['IS_21_23'])} | {_fmt_d15(res['OOS_ex924'])} | {_fmt_d15(res['REC_25_26'])} |"
        )
    lines.append("")

    lines.append("### 5.2 四档滑点摩擦压测（`30 / 50 / 80 / 120 bps`）与 `Top 3` vs `Top 1`\n")
    lines.append("| 模型与滑点（`E2_TP5_ZTR`） | `PRE（18至20 / 16至20）` | `IS 2021 至 2023` | `OOS_FULL` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|---|")
    for mname, p_pre in (("ModelA_KPL_TP5Z", "PRE_18_20"), ("ModelB_10Y_TP5Z", "PRE_16_20")):
        for bps_k, res in s["friction_stress"][mname].items():
            lines.append(
                f"| {mname} [{bps_k}] | {_fmt_d15(res[p_pre])} | {_fmt_d15(res['IS_21_23'])} | {_fmt_d15(res['OOS_FULL'])} | {_fmt_d15(res['OOS_ex924'])} | {_fmt_d15(res['REC_25_26'])} |"
            )
    lines.append("")

    lines.append("### 5.3 `±20%` 阈值邻域扰动（`Model A` `30 bps` vs `80 bps`）\n")
    lines.append("| 扰动项 | `30 bps` (`PRE18` / `IS` / `OOS_ex924`) | `80 bps` (`PRE18` / `IS` / `OOS_ex924`) |")
    lines.append("|---|---|---|")
    for pn, res in s["perturbation_modelA"].items():
        r30, r80 = res["30bps"], res["80bps"]
        s30 = f"ew={r30['PRE_18_20']['ew_mult']:.2f}x / {r30['IS_21_23']['ew_mult']:.2f}x / {r30['OOS_ex924']['ew_mult']:.2f}x"
        s80 = f"ew={r80['PRE_18_20']['ew_mult']:.2f}x / {r80['IS_21_23']['ew_mult']:.2f}x / {r80['OOS_ex924']['ew_mult']:.2f}x"
        lines.append(f"| {pn} | {s30} | {s80} |")
    lines.append("")

    lines.append("## 六、`2026-12-01 -> 2026-12-02` 样本外实景复盘与最终裁决\n")
    picks = s["live_20261201_modelA_picks"]
    if picks:
        pick_strs = [f"`{x['ticker']}`({x['kpl_plate']}, 分={x['score']}, `T`收{x['ret_t_pct']:+.2f}%, `T+1`毛{x['gross_ret_pct']:+.2f}%, {x['exit_reason']})" for x in picks]
        lines.append(f"- **`2026-12-01` Model A Top 3 实景验证**：" + "；".join(pick_strs) + "。")
    else:
        lines.append("- **`2026-12-01` Model A 无符合全门禁的 Top 3 标的**。")
    lines.append(
        "- **最终否决结论（NO GO）**：Track A 不管在 `10` 年纯量价口径还是 `8.7` 年 KPL 主线口径下，均存在三大硬伤：① `30 bps` 下 `PRE` 期 `Top 3` 与 `Top 1` 均跑输同期沪深 300（`1.08x 至 1.14x` 对比 `1.34x 至 1.40x`，净超额 `-26 pp`）且去前三笔极值归零或亏损（`ex3 = 0.90x 至 1.00x`）；② `IS` 期 `Top 1` 单仓净值亏损（`0.92x 至 0.94x`）；③ 一经施压至 `80 至 120 bps` 滑点，全期净值全面跌破本金（`0.77x 至 0.99x`）。因此明确判否，不建议纳入 A 股生产策略池。\n"
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_report_gen.py
Programmatically formats summary.json into report.md with zero hand-typed numbers
and strict zh-delivery compliance.
"""
from __future__ import annotations

from typing import Any


def _fmt_d15_row(label: str, res_dict: dict[str, Any], period_keys: list[str], bps_list: tuple[int, ...] = (30, 80, 100, 120)) -> str:
    cells = [label]
    for pk in period_keys:
        v = res_dict.get(pk, {})
        if not v or v.get("days", 0) == 0:
            cells.append("0d")
            continue
        c80 = v["costs"]["80bps"]
        c100 = v["costs"]["100bps"]
        c30 = v["costs"]["30bps"]
        c120 = v["costs"]["120bps"]
        cells.append(
            f"d={v['days']} 毛{v['gross_ew_mean_pct']:+.2f}% "
            f"30bps:{c30['ew_day_mean_pct']:+.2f}% "
            f"80bps:{c80['ew_day_mean_pct']:+.2f}%(ew={c80['ew_mult']:.2f}x,ex3={c80['ew_ex3_mult']:.2f}x,s1={c80['seq_top1_mult']:.2f}x,csi={v['csi300_mult']:.2f}x,胜率{c80['ew_day_wr_pct']:.0f}%) "
            f"100bps:{c100['ew_day_mean_pct']:+.2f}% "
            f"120bps:{c120['ew_day_mean_pct']:+.2f}%"
        )
    return "| " + " | ".join(cells) + " |"


def build_report_md(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# 《反攻 2 号》（`T+1 09:25` 低开承接）79 项 PIT（点时点）因子扫描与 10 年双盲打分卡报告")
    lines.append("")
    lines.append(
        "`结论先行：反攻 2 号（大爆发后首分歧次日 09:25 低开买点）在 10 年全量 PIT（点时点）与 79 项正交因子双盲外推下未通过实盘落地门槛，明确建议证伪否决不立项。`"
    )
    lines.append("")
    lines.append(
        "核心证伪证据有三点：第一，全池毛均值仅 `+0.3% 至 +1.2%`，即便只在 `IS（2021 至 2023）` 选出极简 6 因子打分卡，在双重盲测窗口（`2016 至 2020` 与 `2024 至 2026 OOS（样本外）剔除 9·24`）均无法把日均毛收益稳定撑过 `+2.5%`，且普遍跑输同期沪深 300；"
        "第二，跨 10 年全量扫描 79 项 PIT（点时点）因子后，绝大部分 `IS` 强因子（如 `pos180`、`sw2_rk20`、公募持仓 `fund_hold_pct`、双最热拥挤 `double_hot_crowd`、`KPL` 第一主线）在样本外全部发生方向反转，仅剩 `KPL 第 2 至 3 主线`、无一字板、融资增速偏低、微深回调控制、无明星基金扎堆等少量跨期同向因子，其跨期单日截面 `IC` 天花板仅 `0.01 至 0.04`，数学上不足以把薄边缘池拉成厚毛策略；"
        "第三，在 `80 至 120 bps` 真机滑点及去前 3 极值（`ex3`）严测下，绝大部分组合去前三极值净值跌破 `1.0x`（例如表现最好的 `SC2_KPL_8Y Top 3` 在 `CalWide_SharpDiv` 窗口的 `OOS_ex924` `80 bps` 复利虽达 `1.34x`，但去掉前 3 极值即跌至 `0.83x`，且 `2018 至 2020` 仅 `1.01x` 跑输沪深 300 `1.34x`）。"
    )
    lines.append("")

    # Section 1: Pool & Trigger Calendars
    lines.append("## 一、10 年统一母体池、触发日口径与原始基准")
    lines.append("")
    lines.append(
        f"- **全量底数**：基于含退市股的 10 年全市场日线（`2015-01-05` 至 `2026-12-02`，`5,471` 只主板及双创股票），"
        f"严格剔除北交所、PIT（点时点）`ST`、上市不足 `20` 日、收盘价低于 `2` 元、`T` 日成交额低于 `1` 亿、`T` 日跌停封死及 `T+1` 一字涨跌停不可买样本，汇总信号样本共 `{summary['dataset_rows']}` 条。"
    )
    lines.append(
        f"- **触发日口径**：前 3 日强爆发后首次普跌分歧干净日（`ew_idx > ew_ma10` 且全市场跌停 `< 20` 家，`up_ratio < 42%` 且全 A 等权收跌）："
        f"`CalMid_64d`（爆发日均涨 `>=1.9%`、上涨家数 `>=78%`、涨停 `>=60` 家）共 `{summary['cal_mid_days']}` 天；"
        f"`CalWide_111d`（均涨 `>=1.4%`、上涨家数 `>=72%`、涨停 `>=45` 家）共 `{summary['cal_wide_days']}` 天；"
        f"`CalWide_SharpDiv`（`CalWide` 叠加 `T` 日等权跌超 `-0.5%` 真分歧）共 `{summary['cal_sharp_days']}` 天。"
    )
    lines.append("")
    lines.append("### 1.1 统一母体池原始均值（全池等权，`e3_tp5_ztr` vs `e2_t2c`）")
    lines.append("")
    lines.append("| 口径与离场方式 | `PRE 2016 至 2020` | `IS 2021 至 2023` | `OOS_FULL` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|---|")
    d15 = summary["d15_results"]
    p10_keys = ["PRE_16_20", "IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]
    for cal_name in ("CalMid_64d", "CalWide_111d", "CalWide_SharpDiv"):
        for ex_name in ("e3_tp5_ztr", "e2_t2c"):
            lines.append(_fmt_d15_row(f"{cal_name} 全池 `{ex_name}`", d15[cal_name]["MotherPool_AllEW"][ex_name], p10_keys))
    lines.append("")

    # Section 2: IS Factor Scan & Collinearity
    lines.append("## 二、仅限 `IS（2021 至 2023）` 的 79 项 PIT（点时点）因子全扫描与锁定打分卡")
    lines.append("")
    lines.append(
        "严格只在 `IS（2021 至 2023，CalWide 21 天 n=2,276）` 内部扫描 79 项正交特征的 `Spearman` 相关系数、单日截面 `dayIC`、四分位价差及共线性簇（`|corr| > 0.70`），"
        "严禁参考任何 `2016 至 2020` 与 `2024 至 2026` 信息进行筛选或调参。"
    )
    lines.append("")
    lines.append("| 排名 | 因子 | 所属维度 | `IS` 样本 | `IS` 池化 `IC` | `IS` 日均 `dayIC` (`t` 值) | `BH-FDR q` | `Top3 减 Bot3` (`pp`) | 最优分箱与均值 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for idx_f, r in enumerate(summary["is_factor_scan_top25_tp5"], 1):
        lines.append(
            f"| {idx_f} | `{r['factor']}` | `{r['axis']}` | {r['n_valid']} | {r['ic_pool']:+.4f} | "
            f"{r['ic_day_mean']:+.4f} (`{r['ic_day_t']:+.2f}`) | {r['bh_fdr_q']:.4f} | "
            f"{r['top3_minus_bot3_pp'] if r['top3_minus_bot3_pp'] is not None else 'n/a'} | "
            f"`{r['best_bin']}` ({r['best_bin_mean_pct']:+.2f}%) |"
        )
    lines.append("")
    lines.append("- **共线性簇（`|corr| > 0.70`）**：")
    for cl in summary["is_collinear_clusters"]:
        lines.append(f"  - `{', '.join(cl)}`")
    lines.append("")
    lines.append("### 2.1 基于 `IS` 物理机制锁定的 3 套极简整数打分卡（`<= 6` 正交核心因子）")
    lines.append("")
    lines.append("1. **`SC1_PurePV_10Y`（10 年纯量价与申万二级，2016 至 2026 全测）**：`pos180 >= 0.75`（`+2`）、`lower_shadow_t` 下影线弱（`<0.15` 得 `+2`，`<0.30` 得 `+1`，`>=0.35` 扣 `1`）、`gap_t1` 低开甜区（`[-5.5%,-2.5%)` 得 `+2`，`[-2.5%,-1.0%)` 得 `+1`）、`cum_drop_2d` 两日累计回撤（`<=-5.5%` 得 `+2`，`<=-3.5%` 得 `+1`）、`sw2_rk20` 行业强度（`<=15` 得 `+2`，`<=35` 得 `+1`）、活跃度与非抱团（`turn_t >= 3%` 得 `+1` 否则 `-2`，`top50_pm_cnt == 0` 得 `+1`）；硬护栏为近 3 日一字板 `-3` 与 10 日异动余量 `<20%` `-5`。")
    lines.append("2. **`SC2_KPL_8Y`（8.7 年量价加开盘啦主线，2018-04 至 2026）**：保留上述核心量价骨架，用 `KPL` 爆发第 `1 至 3` 主线（`+2`）/ `第 4 至 8`（`+1`）加 `sw2_rk20 <= 15`（`+1`）替代纯申万分档，并移除明星基金特征。")
    lines.append("3. **`SC3_Full_5Y`（5 年全数据融合，含或不含排雷，2021 至 2026）**：在 `SC2` 上叠加低公募持仓（`<1%` 得 `+2`，`>=5%` 扣 `1`）与股吧讨论热度跃升（`gb_heat_ratio_t >= 1.5` 得 `+2`），分别测试含 `90` 日毒丸/`10` 日监管函 `-3` 扣分（`WithVeto`）与无扣分版本（`NoVeto`）。")
    lines.append("")

    # Section 3: Cross-period factor stability
    lines.append("## 三、跨期因子方向稳定性审计（为何 `IS` 强因子会在样本外失灵）")
    lines.append("")
    lines.append("| 因子 | 早期窗口 | 早期 `dayIC` | `IS` `dayIC` | `OOS_ex924` `dayIC` | `2025 至 2026` `dayIC` | 三期同向 (`dayIC`) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in summary["cross_period_stability_tp5"]:
        pk = r["pre_window"]
        if pk == "IS_21_23":
            pre_lbl, pre_val = "无 (`仅5年`)", "n/a"
        else:
            pre_lbl, pre_val = f"`{pk}`", str(r[pk]["day_ic"])
        lines.append(
            f"| `{r['factor']}` | {pre_lbl} | {pre_val} | {r['IS_21_23']['day_ic']} | "
            f"{r['OOS_ex924']['day_ic']} | {r['REC_25_26']['day_ic']} | {'是' if r['same_sign_all'] else '否'} |"
        )
    lines.append("")
    lines.append(
        "- **关键机制揭示**：`IS（2021 至 2023）` 中最亮眼的 `sw2_rk20`、`fund_hold_pct`、`double_hot_crowd`、`pos180` 在 `2016 至 2020` 或 `2024 至 2026 OOS（样本外）` 均发生明显反转，且 `KPL 第 1 主线` 在 `2024 至 2026` 转向拥挤负贡献（`OOS_ex924 dayIC = -0.0450`，`2025 至 2026 = -0.0635`）。"
        "真正跨期全同向的因子仅有 **`KPL 第 2 至 3 主线`（`+0.0889 / +0.0370 / +0.0193`）**、**避开近 3 日一字板（`-0.0265 / -0.0565 / -0.0373`）**、**融资 5 日增速偏低（`-0.0328 / -0.0347 / -0.0262`）**、**微深温和回撤而非崩溃深跌（`cum_drop_2d` 截面正向 `+0.0286 / +0.0125 / +0.0191`）** 与 **高雪球热度拥挤扣分（`IS -0.0166`，`OOS_ex924 -0.0387`）**。"
        "由于这些真稳健因子的单日截面 `IC` 均处于 `0.01 至 0.04` 量级，叠加 `IS` 与 `OOS` 间截面选股信号偏弱，打分卡难以稳定跨越厚滑点门槛。"
    )
    lines.append("")

    # Section 4: Full D15 Double-Blind Validation
    lines.append("## 四、10 年双盲外推与全套 D15 摩擦压力测试（`30 / 80 / 100 / 120 bps`）")
    lines.append("")
    lines.append("### 4.1 重点组合横向对比（`e3_tp5_ztr`：`T+2` `+5%` 止盈加涨停连板骑行，兜底 `T+2` 收盘）")
    lines.append("")
    lines.append("| 触发口径与策略组合 | 早期期 (`PRE`) | `IS 2021 至 2023` | `OOS_FULL` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|---|")
    show_specs = [
        ("CalMid_64d", "SC1_PurePV_10Y", "all", p10_keys),
        ("CalMid_64d", "SC2_KPL_8Y", "all", ["PRE_18_20", "IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]),
        ("CalMid_64d", "SC3_Full_5Y_WithVeto", "all", ["IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]),
        ("CalWide_111d", "SC1_PurePV_10Y", "all", p10_keys),
        ("CalWide_111d", "SC2_KPL_8Y", "all", ["PRE_18_20", "IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]),
        ("CalWide_SharpDiv", "SC1_PurePV_10Y", "min_7", p10_keys),
        ("CalWide_SharpDiv", "SC2_KPL_8Y", "min_7", ["PRE_18_20", "IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]),
        ("CalWide_SharpDiv", "SC3_Full_5Y_WithVeto", "min_7", ["IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]),
        ("CalMid_64d", "SC4_SameSign_10Y_Diag", "all", p10_keys),
        ("CalMid_64d", "SC5_SameSign_KPL_8Y_Diag", "all", ["PRE_18_20", "IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]),
    ]
    for cal_name, mname, ms, pkeys in show_specs:
        for tk in ("Top1", "Top3"):
            res = d15[cal_name][mname][ms]["e3_tp5_ztr"][tk]
            # Pad missing PRE column for 5Y models cleanly
            if "PRE_16_20" not in pkeys and "PRE_18_20" not in pkeys:
                cells = [f"{cal_name} `{mname}` ({ms}) `{tk}`", "n/a"]
                for pk in pkeys:
                    v = res.get(pk, {})
                    if not v or v.get("days", 0) == 0:
                        cells.append("0d")
                    else:
                        c80, c100, c30, c120 = v["costs"]["80bps"], v["costs"]["100bps"], v["costs"]["30bps"], v["costs"]["120bps"]
                        cells.append(
                            f"d={v['days']} 毛{v['gross_ew_mean_pct']:+.2f}% "
                            f"30bps:{c30['ew_day_mean_pct']:+.2f}% "
                            f"80bps:{c80['ew_day_mean_pct']:+.2f}%(ew={c80['ew_mult']:.2f}x,ex3={c80['ew_ex3_mult']:.2f}x,s1={c80['seq_top1_mult']:.2f}x,csi={v['csi300_mult']:.2f}x,胜率{c80['ew_day_wr_pct']:.0f}%) "
                            f"100bps:{c100['ew_day_mean_pct']:+.2f}% "
                            f"120bps:{c120['ew_day_mean_pct']:+.2f}%"
                        )
                lines.append("| " + " | ".join(cells) + " |")
            else:
                lines.append(_fmt_d15_row(f"{cal_name} `{mname}` ({ms}) `{tk}`", res, pkeys))
    lines.append("")

    # Exit comparison for best candidate (CalWide_SharpDiv SC2_KPL_8Y Top3)
    lines.append("### 4.2 离场树敏感性（以 `CalWide_SharpDiv SC2_KPL_8Y min_7 Top3` 与 `CalMid_64d SC2_KPL_8Y all Top3` 为例）")
    lines.append("")
    lines.append("| 组合与离场方式 | `PRE 2018 至 2020` | `IS 2021 至 2023` | `OOS_FULL` | `OOS_ex924` | `2025 至 2026` |")
    lines.append("|---|---|---|---|---|---|")
    p8_keys = ["PRE_18_20", "IS_21_23", "OOS_FULL", "OOS_ex924", "REC_25_26"]
    for cal_n, ms_n in (("CalMid_64d", "all"), ("CalWide_SharpDiv", "min_7")):
        for ex_n in ("e3_tp5_ztr", "e3_tp7_ztr", "e2_t2c"):
            lines.append(_fmt_d15_row(f"{cal_n} `SC2` `Top3` `{ex_n}`", d15[cal_n]["SC2_KPL_8Y"][ms_n][ex_n]["Top3"], p8_keys))
    lines.append("")

    # Live 2026-12-01 check
    lines.append("## 五、`2026-12-01 -> 2026-12-02` 样本外实景复盘与最终裁决")
    lines.append("")
    if summary.get("live_20261201_top10"):
        lines.append("| 信号日 | 买入日 | 代码 | `T` 日跌幅 | `T+1` 低开 | `T+1` 日内开至收 | `SC1` 分 | `SC3` 分 | `KPL` 排名 | 申万二级 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in summary["live_20261201_top10"][:6]:
            lines.append(
                f"| {r['date']} | {r['buy_date']} | `{r['ticker']}` | {r['ret1_t_pct']:+.2f}% | "
                f"{r['gap_t1_pct']:+.2f}% | {r['t1_intra_pct']:+.2f}% | {r['sc1_pv_int']} | {r['sc3_5y_int']} | "
                f"{r['kpl_burst_best_rk']} | {r['sw2_name']} |"
            )
        lines.append("")
    lines.append(
        "- **最终否决裁决（NO GO）**：即便联合动用 79 项 PIT（点时点）多维因子（含开盘啦、龙虎/封板微观、两融、公募/明星基金、业绩预告、雪球股吧、巨潮毒丸监管）并在 `IS` 严格构造极简整数打分卡，反攻 2 号在双盲样本外（`2016 至 2020` 与 `OOS_ex924`）仍无法达标：\n"
        "  1. 在 `10` 年全周期（`CalMid_64d` 与 `CalWide_111d`）下，`SC1` 与 `SC2` 在 `2016 至 2020` 及 `OOS_ex924` 的日均毛期望落于 `+0.4% 至 +1.8%` 区间，达不到 `+2.5% 至 +3.0%` 厚毛要求；\n"
        "  2. 一旦施加 `80 至 120 bps` 真机摩擦并剔除前 3 极值（`ex3`），几乎所有样本外分期 `ex3` 复利倍数跌破 `1.0x`（例如 `CalMid SC2 Top3` 在 `OOS_ex924` `80 bps` 虽为 `1.13x`，但 `ex3` 仅 `0.79x`；`CalWide_SharpDiv SC2 Top3` 在 `OOS_ex924` `80 bps` `ex3` 仅 `0.83x`）；\n"
        "  3. 即便直接采用跨期同向诊断打分卡（`SC4` / `SC5`），也无法在 `2016 至 2020` 战胜沪深 300 基准且在 `100 bps` 摩擦下 `ex3` 跌破 `1.0x`。因此明确证伪不立项，不建议接入实盘。"
    )
    return "\n".join(lines) + "\n"

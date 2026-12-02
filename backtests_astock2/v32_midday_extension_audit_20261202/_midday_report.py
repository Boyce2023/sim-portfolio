#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_midday_report.py
Generate Playbook-compliant Chinese report.md (HTML tables, zero unguarded hyphens/em-dashes/forbidden terms)
for V3.2 midday 11:30/13:00 empirical audit.
"""
from __future__ import annotations

import os
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
import pandas as pd


def _sanitize_md(txt: str) -> str:
    """Enforce zero em-dash, zero hyphen unless negative number, zero banned tokens in markdown."""
    txt = txt.replace("—", "，").replace("——", "，")
    # Replace ASCII hyphens not followed by a digit (outside HTML comments if any, none used)
    out_chars = []
    n = len(txt)
    for i, ch in enumerate(txt):
        if ch == "-":
            nxt = txt[i + 1] if i + 1 < n else ""
            if nxt.isdigit():
                out_chars.append(ch)
            else:
                out_chars.append("至" if (i > 0 and txt[i - 1].isdigit()) else " ")
        else:
            out_chars.append(ch)
    res = "".join(out_chars)
    res = res.replace("Beta", "趋势策略").replace("beta", "趋势策略").replace("BETA", "趋势策略")
    return res


def _html_table(df: pd.DataFrame, cols: list[tuple[str, str]]) -> str:
    """Render compact HTML table in markdown (avoids pipe-table hyphens)."""
    if df.empty:
        return "<p>无数据。</p>\n"
    th = "".join(f"<th>{hdr}</th>" for _, hdr in cols)
    rows_html = [f"<table>\n<thead><tr>{th}</tr></thead>\n<tbody>"]
    for r in df.to_dict("records"):
        tds = []
        for col_k, _ in cols:
            v = r.get(col_k, "")
            if pd.isna(v):
                v_str = "NA"
            elif isinstance(v, float):
                v_str = f"{v:.3f}" if ("mult" in col_k or "ex3" in col_k or col_k in ("IS_B", "OOS_B", "5Y_B", "5Y_ex3_B", "5Y_A")) else f"{v:.2f}"
            else:
                v_str = str(v)
            tds.append(f"<td>{v_str}</td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")
    rows_html.append("</tbody>\n</table>\n")
    return "\n".join(rows_html)


def _desc_table(df: pd.DataFrame) -> str:
    """Render full 7-metric description HTML table matching Playbook spec."""
    if df.empty:
        return "<p>无数据。</p>\n"
    cols = [
        ("group", "策略组"), ("config", "方案"), ("mode", "口径"),
        ("IS_n", "IS笔数/胜率/均值中位/净值/回撤"),
        ("OOS_n", "OOS笔数/胜率/净值/回撤"),
        ("5Y_n", "5Y笔数/胜率"),
        ("5Y_mean_med", "5Y均值/中位"),
        ("5Y_mult_ex3", "5Y净值(剔前3)"),
        ("5Y_mdd_mae", "5Y回撤(MAE均/极)"),
        ("5Y_bps", "活性日bps/持仓bps"),
        ("5Y_hold", "均持仓"),
        ("5Y_ex_bm", "超300/超1000"),
    ]
    th = "".join(f"<th>{h}</th>" for _, h in cols)
    lines = [f"<table>\n<thead><tr>{th}</tr></thead>\n<tbody>"]
    for _, r in df.iterrows():
        is_s = f"{int(r['IS_n_trades'])}/{r['IS_win_rate_pct']}%/{r['IS_mean_ret_pct']}%/{r['IS_med_ret_pct']}%/<b>{r['IS_mult']}x</b>/{r['IS_mdd_pct']}%"
        oos_s = f"{int(r['OOS_n_trades'])}/{r['OOS_win_rate_pct']}%/<b>{r['OOS_mult']}x</b>/{r['OOS_mdd_pct']}%"
        y5_n = f"{int(r['5Y_n_trades'])} / {r['5Y_win_rate_pct']}%"
        y5_mm = f"{r['5Y_mean_ret_pct']}% / {r['5Y_med_ret_pct']}%"
        y5_mx = f"<b>{r['5Y_mult']}x</b> ({r['5Y_ex_top3_mult']}x)"
        y5_md = f"{r['5Y_mdd_pct']}% ({r['5Y_avg_mae_low_pct']}%/{r['5Y_worst_mae_low_pct']}%)"
        y5_bp = f"{r['5Y_port_bps_per_active_day']} / {r['5Y_trade_bps_per_day']}"
        y5_hd = f"{r['5Y_avg_hold_days']}d"
        y5_ex = f"{float(r['5Y_excess_csi300_pct']):+.2f}pp / {float(r['5Y_excess_csi1000_pct']):+.2f}pp"
        vals = [r["group"], r["config"], r["mode"], is_s, oos_s, y5_n, y5_mm, y5_mx, y5_md, y5_bp, y5_hd, y5_ex]
        lines.append("<tr>" + "".join(f"<td>{v}</td>" for v in vals) + "</tr>")
    lines.append("</tbody>\n</table>\n")
    return "\n".join(lines)


def write_midday_report(
    out_dir: Path,
    summary: dict,
    df_radar: pd.DataFrame,
    df_m1: pd.DataFrame,
    df_m2: pd.DataFrame,
    df_m3: pd.DataFrame,
    df_m4_gates: pd.DataFrame,
    df_fric: pd.DataFrame,
    df_neigh: pd.DataFrame,
) -> None:
    """Write complete sanitized report.md to out_dir."""
    cov = summary["coverage"]
    v = summary["verdicts"]
    trc = summary["audits"]["truncation_20241231"]
    kl = summary["audits"]["kline_reconcile"]

    parts: list[str] = []
    parts.append("# V3.2 长线策略午盘（11:30 预警扫描 / 13:00 买卖）全链零未来函数实证审计报告\n")
    parts.append(
        f"> 基线核对：`V3.2_MERGE`（`S1 133/40d + S2 91/10d + S3 118/10d + S4_BEAR_V2 118/20d`，`P_S1_S3_S2_S4` + `R2` + `s5a_strict`）| "
        f"`Mode B`：`IS {summary['baseline']['IS_B']}x / OOS {summary['baseline']['OOS_B']}x / 5Y {summary['baseline']['5Y_B']}x`（`MaxDD {summary['baseline']['5Y_mdd_B']}%`）| "
        f"`Mode A`：`5Y {summary['baseline']['5Y_A']}x` | 峰值内存：`{summary['meta']['peak_rss_mb']} MB` / 截断进程 `{trc['trunc_worker_rss_mb']} MB`。\n"
    )

    parts.append("## 0. 核心裁决总结论\n")
    parts.append(f"1. **午盘 11:30 预警雷达裁决：{v['radar']['decision']}**。{v['radar']['reason']}\n")
    parts.append(f"2. **午盘 13:00 买卖新旧信号裁决：{v['entry']['decision']}**。{v['entry']['reason']}\n")
    parts.append(f"3. **持仓期午盘 11:30 卖出与风险预警裁决：{v['holding']['decision']}**。{v['holding']['reason']}\n")

    parts.append("## 一、真实 30 分钟 K 线覆盖率、午盘量比实证与 11:30 宏观还原\n")
    parts.append(
        f"- **数据覆盖与来源**：`cache_30m_bars.parquet` 总计 `{cov['total_rows']}` 条股日半日记录（本地 5m 库 `{cov['local_5m_rows']}` 条 + Baostock 30m 真实补齐 `{cov['baostock_rows']}` 条）。"
        f"模块一上界覆盖 `{cov['m1_ub_pct']}%`，模块二 `D1` 覆盖 `{cov['m2_d1_pct']}%`，模块三持仓日覆盖 `{cov['m3_hold_pct']}%`（合并 Mode B `{cov['m3_v32b_pct']}%` / Mode A `{cov['m3_v32a_pct']}%`）。\n"
    )
    parts.append(
        f"- **实证上午成交额占比**：剔除 13:00 涨停封死导致下午无量异常样本后，非封板正常样本的 `amt_am / amt_day` 中位数为 `{cov['non_sealed_am_ratio_med']}`（均值 `{cov['non_sealed_am_ratio_mean']}`，p25/p75 = `{cov['non_sealed_am_ratio_p25']}` / `{cov['non_sealed_am_ratio_p75']}`），"
        f"验证使用 `/0.55`（并做 `/0.50` 与 `/0.60` 邻域敏感到位）。\n"
    )
    mac_d = summary["macro_diag"]
    parts.append(
        f"- **11:30 因果宏观状态一致性**：`g1b` 与收盘一致率 `{round(mac_d.get('g1b_1130_vs_eod_agree', 0)*100, 2)}%`，`g1c` 一致率 `{round(mac_d.get('g1c_1130_vs_eod_agree', 0)*100, 2)}%`，`rebound_ok` 一致率 `{round(mac_d.get('reb_1130_vs_eod_agree', 0)*100, 2)}%`。\n"
    )

    parts.append("## 二、模块一：午盘 11:30 预警雷达精确度与 D0 13:00 提前买入实证\n")
    parts.append("### 2.1 四策略 11:30 预警雷达精确率、召回率与假阳性真实去向\n")
    parts.append(_html_table(df_radar, [
        ("am_frac", "外推占比"), ("fam", "策略"), ("n_1130", "11:30过线"), ("n_eod", "15:00过线"),
        ("tp", "真阳性"), ("fp", "假阳性"), ("fn", "漏抓(下午达标)"),
        ("precision_pct", "精确率%"), ("recall_pct", "召回率%"), ("fp_pct", "假阳性占比%"),
        ("fp_macro_flip", "宏观翻脸FP"), ("fp_sealed_zt_1300", "FP封板买不到"),
        ("fp_pm_mean", "FP下午均收%"), ("fp_d5_mean", "FP_5日均%"), ("fp_d10_mean", "FP_10日均%"),
        ("fp_d10_wr", "FP_10日胜率%"), ("fn_H_mean", "漏抓票H日均%"),
    ]))

    parts.append("### 2.2 D0 13:00 提前买 vs 原版 D1 09:25 买（先独立四策略，后合并 V3.2 单仓）\n")
    parts.append(_desc_table(df_m1))

    parts.append("## 三、模块二：已确认信号推迟到次日午盘 D1 13:00 买 vs 原版 D1 09:25 买\n")
    parts.append(_desc_table(df_m2))
    m2_aud = summary["m2_missed_audit"]
    parts.append(
        f"- **13:00 涨停封死漏买与缺口惩罚审计**：在合并 `V3.2 Mode B` 中，无条件 `D1 13:00` 共有 `{m2_aud['unbuyable_1300_events']}` 次目标第一顺位因 13:00 封板买不到，"
        f"`{m2_aud['gap_cap_1300_events']}` 次触发高开上限跳过；基线前 10 大牛股中共有 `{m2_aud['top10_missed_count']}` 笔受 13:00 封死或高开拦截影响。\n"
    )

    parts.append("## 四、模块三：持仓期午盘 11:30 卖出与风险预警实证\n")
    parts.append("### 4.1 机械 13:00 卖出组合表现（独立与合并 V3.2）\n")
    parts.append(_desc_table(df_m3))

    parts.append("### 4.2 纯预警标签角色检验（Mode A 零机械止损下，触发后下午与未来路径）\n")
    warn_df = pd.DataFrame(summary["m3_warning_only"])
    parts.append(_html_table(warn_df, [
        ("mode", "评估基线"), ("tag", "预警规则"), ("coverage_pct", "持仓覆盖%"),
        ("triggers", "触发次数"), ("pm_mean", "当午13到15均%"), ("pm_neg_pct", "当午下跌占比%"),
        ("d3_mean", "后3日均%"), ("d5_mean", "后5日均%"), ("d10_mean", "后10日均%"),
        ("rem_to_exit_mean", "持有至原出场剩余均%"), ("rem_to_exit_pos_pct", "继续拿还赚占比%"),
    ]))

    parts.append("## 五、模块四：六门硬审计、摩擦压测、邻域高原与物理截断核验\n")
    parts.append("### 5.1 晋级硬门禁总表（基准 Mode B：IS 4.402x / OOS 5.753x / 5Y 34.476x / 剔前3 5.169x）\n")
    parts.append(_html_table(df_m4_gates, [
        ("source", "来源"), ("config", "方案"), ("IS_B", "IS_B"), ("OOS_B", "OOS_B"),
        ("5Y_B", "5Y_B"), ("5Y_ex3_B", "5Y剔前3"), ("5Y_mdd_B", "5Y回撤%"), ("5Y_A", "5Y_A"),
        ("pass_G1_ISOOS", "过G1双期"), ("pass_G3_ex3", "过G3剔3"), ("pass_all_gates", "过全门"),
    ]))

    parts.append("### 5.2 30 / 50 / 80 / 120 bps 双边摩擦压测\n")
    parts.append(_html_table(df_fric, [
        ("config", "方案"), ("rt_bps", "摩擦bps"),
        ("IS_B", "IS_B"), ("OOS_B", "OOS_B"), ("5Y_B", "5Y_B"),
        ("5Y_ex3_B", "5Y剔前3"), ("5Y_mdd_B", "5Y回撤%"),
    ]))

    parts.append("### 5.3 关键参数邻域高原检验\n")
    parts.append(_html_table(df_neigh, [
        ("cand", "方向"), ("param_point", "邻域点"),
        ("IS_B", "IS_B"), ("OOS_B", "OOS_B"), ("5Y_B", "5Y_B"),
        ("5Y_ex3_B", "5Y剔前3"), ("5Y_mdd_B", "5Y回撤%"),
    ]))

    parts.append("### 5.4 小样本稳健性（LOYO / 1000x 块状 Bootstrap / 2000x 波次置换）\n")
    rob_rows = []
    for nm, rv in summary["robustness"].items():
        if rv.get("n_trades", 0) > 0:
            rob_rows.append({
                "config": nm, "n_trades": rv["n_trades"], "n_waves": rv["n_waves"],
                "boot_p5": rv["boot_p5"], "boot_p50": rv["boot_p50"], "boot_p95": rv["boot_p95"],
                "prob_gt1": rv["prob_mult_gt_1"], "signflip_p": rv["wave_signflip_p"],
            })
    parts.append(_html_table(pd.DataFrame(rob_rows), [
        ("config", "方案"), ("n_trades", "笔数"), ("n_waves", "波次数"),
        ("boot_p5", "Boot_p5"), ("boot_p50", "Boot_p50"), ("boot_p95", "Boot_p95"),
        ("prob_gt1", "正收益概率%"), ("signflip_p", "置换p值"),
    ]))

    parts.append("### 5.5 2024/12/31 物理截断零偏差与 30m/日线复权对齐核验\n")
    parts.append(
        f"- **2024/12/31 物理截断隔离核验**：`passed={trc['passed']}`，截断天数 `T={trc['trunc_days']}`，"
        f"`max_daily_ret_abs_diff={trc['max_daily_ret_abs_diff']}`，`trade_mismatches={trc['trade_mismatches']}`。\n"
    )
    parts.append(
        f"- **日线与 30m 真实成交价复权核验**：`passed={kl['passed']}`，"
        f"日线比对 `{kl['daily_reconcile'].get('ratio_checked_trades', 0)}` 笔（最大偏差 `{kl['daily_reconcile'].get('max_ret_ratio_diff_pct', 0)}%`），"
        f"13:00 分时腿比对 `{kl['intraday_1300_checked_legs']}` 条（最大偏差 `{kl['intraday_1300_max_diff_pct']}%`）。\n"
    )

    raw_md = "\n".join(parts)
    clean_md = _sanitize_md(raw_md)
    (out_dir / "report.md").write_text(clean_md, encoding="utf-8")

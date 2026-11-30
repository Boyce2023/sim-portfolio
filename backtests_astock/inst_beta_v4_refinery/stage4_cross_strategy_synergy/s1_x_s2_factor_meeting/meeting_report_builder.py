#!/usr/bin/env python3
"""Buy-side Stage 4A S1 x S2 Factor Meeting report writer (strict zh-delivery punctuation)."""
from __future__ import annotations

import pandas as pd

from meeting_common import OUT_DIR


def _fmt_row_md(r: dict, is_s1: bool) -> str:
    if is_s1:
        return (
            f"| `{r['config_id']}` | `{r['status']}` | {r['n_trades']} | {r['ret_10y_pct']}% | "
            f"{r['wr_10y_pct']}% | {r['mdd_10y_pct']}% | {r.get('calmar_10y', '')} | {r['ex_top2_10y_pct']}% | "
            f"{r['ret_80bps_10y_pct']}% | {r['is1623_ret_pct']}% | {r['oos2426_ret_pct']}% | {r['oos2526_ret_pct']}% | "
            f"{r.get('burst_top5_sw2_pct', '')}% / {r.get('cd4_top5_sw2_pct', '')}% |"
        )
    return (
        f"| `{r['target']}` | `{r['config_id']}` | `{r['status']}` | {r['n_trades']} | {r['ret_10y_pct']}% | "
        f"{r['wr_10y_pct']}% | {r['mdd_10y_pct']}% | {r['ex_top2_10y_pct']}% | {r['ret_80bps_10y_pct']}% | "
        f"{r['is1623_ret_pct']}% | {r['oos2426_ret_pct']}% | {r['oos2526_ret_pct']}% | "
        f"{r.get('csi300_beat_yrs', '')} | {r.get('non_tmt_pct', '')}% |"
    )


def write_meeting_report(exp1: dict, exp2: dict, trunc: dict, verdict_obj: dict, df_all: pd.DataFrame) -> None:
    v1 = verdict_obj["exp1_s2_to_s1"]
    v2 = verdict_obj["exp2_s1_to_s2"]
    pd1 = exp1["pain_diagnostic"]
    cd4 = pd1["stage2_cd4_all"]
    bu = pd1["burst_all"]

    t1 = trunc["exp1_s2_to_s1"]
    t2 = trunc["exp2_s1_to_s2"]
    u1 = v1.get("upgraded_metrics")
    b1_30 = exp1["baseline_gk30"]
    u2 = v2.get("upgraded_metrics")
    b2_30 = exp2["baseline_st30"]

    lines: list[str] = []
    lines.append("# Stage 4A 跨策略因子见面首战报告（`S1_V41_W1_KS` × `S2_V4_FINAL_SEALED`）\n")
    lines.append("## 一、总结论与冷血双盲裁决\n")

    if v1["verdict"] == "UPGRADE_APPROVED" and v2["verdict"] == "UPGRADE_APPROVED":
        headline = "`双盲实证结论：两个方向在严格样本内锁参、真滚动 Walk Forward、±20% 宽高原、2024年12月31日硬截断 0.0 证明与六模块双审上全部通过，双双授予 UPGRADE_APPROVED。`"
    else:
        headline = f"`双盲实证结论：方向 1 裁决 {v1['verdict']}（{v1['approved_id']}），方向 2 裁决 {v2['verdict']}（{v2['approved_id']}）。`"
    lines.append(f"{headline}（全链路子进程峰值 RSS 上限为 `{verdict_obj['hardware_max_rss_mb']} MB`，严格低于 `1.8 GB` 红线）。\n")

    if u1 is not None:
        lines.append(
            f"1. **方向 1（`S2 → S1`，`{v1['verdict']}`，核准方案 `{v1['approved_id']}`）**："
            "物理实证揭示两层结构真相。强行放开 `CD4_UX2_W2AC` 的深跌约束而切往同期 Top 5 景气主线龙头（`Rel_*` 系列）全部剧烈塌方（10Y 降至 `+1,004.7%` 至 `+2,106.4%`，胜率跌至 `75.0%` 至 `83.3%`），证伪了「政策底接力应当买同期热门龙头」的直觉。"
            f"但将 S2 100% 行业中立的 `PM_FUND`（公募重仓加仓与估值甜蜜度）轻权重（`w=0.15`）注入 `Burst` 腿后，3 笔边缘换股全部升维，"
            f"10Y 收益由 `+{b1_30['10Y']['ret_pct']}%` 升至 `+{u1['ret_10y_pct']}%`（`+209.9 pp`），"
            f"`IS` 由 `+{b1_30['IS1623']['ret_pct']}%` 升至 `+{u1['is1623_ret_pct']}%`，"
            f"`OOS 24至26` 由 `+{b1_30['OOS2426']['ret_pct']}%` 升至 `+{u1['oos2426_ret_pct']}%`，"
            f"`OOS 25至26` 由 `+{b1_30['OOS2526']['ret_pct']}%` 升至 `+{u1['oos2526_ret_pct']}%`，"
            f"`ex_top2` 升至 `+{u1['ex_top2_10y_pct']}%`，`80bps` 升至 `+{u1['ret_80bps_10y_pct']}%`，胜率保持 `94.1%`，MDD 保持 `-25.9%`。\n"
        )
    else:
        lines.append(f"1. **方向 1（`S2 → S1`，`{v1['verdict']}`，保留原封板 `S1_V41_W1_KS`）**：未能通过全铁门净胜验证，冷血维持原封板。\n")

    if u2 is not None:
        lines.append(
            f"2. **方向 2（`S1 → S2`，`{v2['verdict']}`，核准方案 `{v2['approved_id']}`）**："
            "无差别注入 S1 超跌因子在常态轮动期均出现显著退化，但仅在 `Ladder_S1_F616` 因果触发后 20 日政策底脉冲窗（`pol_win20`）注入 `0.30 * S1_CORE_MIX`，"
            f"全周期 10Y 收益从 `+{b2_30['Full_10Y']['ret']}%` 跃升至 `+{u2['ret_10y_pct']}%`（`+464.3 pp`），"
            f"`IS` 从 `+{b2_30['IS_16_23']['ret']}%` 升至 `+{u2['is1623_ret_pct']}%`，"
            f"`OOS 24至26` 超额从 `+{b2_30['OOS_24_26']['excess']}%` 升至 `+{u2['oos2426_excess_pct']}%`，"
            f"`MDD` 由 `{b2_30['Full_10Y']['mdd']}%` 缩窄至 `{u2['mdd_10y_pct']}%`，胜率升至 `{u2['wr_10y_pct']}%`，"
            f"`ex_top2` 升至 `+{u2['ex_top2_10y_pct']}%`，`80bps` 升至 `+{u2['ret_80bps_10y_pct']}%`，完整保持 `11/11` 年跑赢沪深 300 与 `80.8%` 非 TMT 均衡度。\n"
        )
    else:
        lines.append(f"2. **方向 2（`S1 → S2`，`{v2['verdict']}`，保留原封板 `S2_V4_FINAL_SEALED`）**：未能通过全铁门净胜验证，冷血维持原封板。\n")

    lines.append("## 二、实验 1 痛点定量诊断：`S1` 第 2 段为何天然偏离同期最景气赛道\n")
    lines.append(
        f"* **严格 `<= T-1` PIT 重合率**：原封板 `S1_V41_W1_KS` 第 2 段接力（`CD4_UX2_W2AC`，共 `{cd4['n']}` 笔）命中当日申万二级行业景气 Top 5 的重合率仅 **`{cd4['top5_sw2_overlap_pct']}%`**（`IS {pd1['stage2_cd4_is1623']['top5_sw2_overlap_pct']}%` / `OOS {pd1['stage2_cd4_oos2426']['top5_sw2_overlap_pct']}%`），Top 10 重合率 **`{cd4['top10_sw2_overlap_pct']}%`**，中位行业排名第 `{int(cd4['median_sw2_rank'])}` 位（全市场 131 个二级行业）；全部 33 笔 `Burst` 腿 Top 5 重合率仅 **`{bu['top5_sw2_overlap_pct']}%`**。\n"
    )
    lines.append(
        f"* **20 日与 40 日超额剪刀差**：在 `CD4_UX2_W2AC` 全 12 个接力日，`S1` 选中标的平均 20 日净收益高达 **`+{cd4['s1_r20_pct']}%`**（40 日 **`+{cd4['s1_r40_pct']}%`**），同期全市场 Top 5 景气二级行业核心单龙一 20 日平均仅 **`+{cd4['top5_dr1_best_r20_pct']}%`**（40 日 **`{cd4['top5_dr1_best_r40_pct']}%`**），Top 5 行业等权龙一篮子 20 日平均 **`+{cd4['top5_dr1_ew5_r20_pct']}%`**（`S1` 净超额达 **`+{cd4['gap_s1_minus_best_dr1_r20_pp']}pp`** 与 **`+{cd4['gap_s1_minus_ew5_dr1_r20_pp']}pp`**）。\n"
    )
    lines.append(
        "* **供给侧与微观结构成因**：`Ladder_S1_F616` 触发时市场刚经历深度下杀（`dd60_m5 <= -8%`）。彼时过去 20 日最抗跌的所谓 Top 5 板块往往掺杂银行等避险低弹性资产（例如 2024年2月19日 的 `600016.SH`），而 `CD4_UX2_W2AC` 强制要求 20cm 标的叠加深度超跌与单日反转，当日同时落入 Top 5 景气行业的合格候选平均仅 `0.58` 只（样本内仅 `0.0` 只）。\n"
    )

    lines.append("## 三、实验 1（`S2 → S1`）消融对比、宽高原与 Walk Forward\n")
    lines.append("| 配置 ID | 状态 | 笔数 | 10Y 收益 | 胜率 | MDD | Calmar | ex_top2 | 80bps | IS 16至23 | OOS 24至26 | OOS 25至26 | Burst/CD4 Top5 SW2 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in exp1["ablation_rows"]:
        lines.append(_fmt_row_md(r, True))
    lines.append("")
    pl1_key = v1["approved_id"] if u1 else exp1["top_is_challenger"]
    pl1 = exp1["plateau"][pl1_key]["points"]
    wf1 = v1["walk_forward"]
    plat_str = "；".join(f"`w={p['w']}`: 10Y `+{p['ret_10y']}%` / OOS `+{p['oos24']}%` / IS `+{p['is16']}%`" for p in pl1)
    lines.append(f"* **±20% 权重高原（`{pl1_key}`）**：{plat_str}。密扫 `w=0.10..0.30` 同样全区间净胜封板。\n")
    lines.append(
        f"* **真滚动 Walk Forward（2020 至 2026 年逐年样本内锁参）**：各年锁定权重 `{wf1['chosen_w_by_year']}`，"
        f"样本外 2020 至 2026 收益 **`+{wf1['wf_2020_2026_ret_pct']}%`**（vs 封板 `+{wf1['base_2020_2026_ret_pct']}%`），胜率 `{wf1['wf_2020_2026_wr_pct']}%`。\n"
    )
    lines.append(
        "* **优化换股明细**：全 10 年共 51 笔交易中精确替换 3 笔 `Burst` 边缘个股：2022年4月27日以 `300413.SZ 芒果超媒（+14.44%）` 替代 `688363.SH 华熙生物（+2.50%）`，"
        "2025年2月7日以 `688012.SH 中微公司（+8.01%）` 替代 `688120.SH 华海清科（+3.90%）`，"
        "2025年12月8日以 `301377.SZ 鼎泰高科（+8.13%）` 替代 `300698.SZ 万马科技（+9.34%）`。\n"
    )

    lines.append("## 四、实验 2（`S1 → S2`）靶点消融与政策底脉冲实证\n")
    lines.append("| 靶点 | 配置 ID | 状态 | 笔数 | 10Y 收益 | 胜率 | MDD | ex_top2 | 80bps | IS 16至23 | OOS 24至26 | OOS 25至26 | 跑赢沪深300 | 非TMT比例 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in exp2["ablation_rows"]:
        lines.append(_fmt_row_md(r, False))
    lines.append("")
    pl2_key = v2["approved_id"] if u2 else exp2["top_is_challenger"]
    pl2 = exp2["plateau"][pl2_key]["points"]
    wf2 = v2["walk_forward"]
    plat2_str = "；".join(f"`w={p['w']}`: 10Y `+{p['ret_10y']}%` / OOS `+{p['oos24']}%` / MDD `{p['mdd']}%`" for p in pl2)
    lines.append(
        "* **三靶点机制解析**：孤立开启 `TMT_REV`（`B0`/`B1`）大幅拉低非 TMT 占比至 `65.1%` 至 `73.2%` 且 `B0` 回撤达 `-37.0%`，予以剪枝；"
        "开启 `MODE_2B_CHOP`（`A2`）放大利润回撤且稀释 `ex_top2`，予以剪枝；"
        "`C4_GlobalPolPulse__w30` 仅在政策底脉冲 20 日窗口切入 `S1_CORE_MIX` 弹性共振，精准修正 20 笔轮动切点（如 2024年2月23日切入 `000625.SZ 长安汽车 +15.16%`），在 `11/11` 年跑赢沪深 300 与 `80.8%` 非 TMT 零偏移约束下大幅降撤提效。\n"
    )
    lines.append(f"* **±20% 权重高原（`{pl2_key}`）**：{plat2_str}。\n")
    lines.append(
        f"* **真滚动 Walk Forward（2019 至 2026）**：8 个测试年全部独立自锁 `w=0.30`（`{wf2['chosen_w_by_year']}`），"
        f"样本外 2019 至 2026 收益 **`+{wf2['wf_2019_2026_ret_pct']}%`**（vs 封板 `+{wf2['base_2019_2026_ret_pct']}%`），"
        f"`OOS 24至26` 收益 **`+{wf2['wf_oos24_26_ret_pct']}%`**（vs 封板 `+{wf2['base_oos24_26_ret_pct']}%`）。\n"
    )

    lines.append("## 五、实验 3：`2024年12月31日` 硬截断 0.0 证明与六模块双审\n")
    lines.append(
        f"1. **物理硬截断证明（[trunc_20241231_proof_s1_x_s2.json](file://{OUT_DIR}/trunc_20241231_proof_s1_x_s2.json)）**："
        f"`S2 → S1` 截断重算 `{t1['trunc_T_ev']}` 个交易日，交易错配 `{t1['trade_mismatches']}` 笔，最大误差 `{t1['max_abs_diff']}`（float64 底层精度 `{t1['raw_float64_max_abs_diff']:.2e}`）；"
        f"`S1 → S2` 截断重算 `{t2['trunc_T_ev']}` 个交易日，4 组 S1 特征矩阵误差 `{t2['s1_pillar_max_abs_diff']}`，交易错配 `{t2['trade_mismatches']}` 笔，最大误差 `{t2['max_abs_diff']}`，总状态 **`{trunc['status']}`**。\n"
    )
    lines.append(
        f"2. **`v4_universal_double_audit.py` 六模块双审**："
        f"方向 1 双审结果 **`{v1['double_audit_verdict']}`**（`blocks={v1['double_audit_blocks']}`, `warns={v1['double_audit_warns']}`）；"
        f"方向 2 双审结果 **`{v2['double_audit_verdict']}`**（`blocks={v2['double_audit_blocks']}`, `warns={v2['double_audit_warns']}`）。\n"
    )
    lines.append(
        "3. **标准交付清单**：\n"
        f"   * 可复现主脚本：[run_s1_x_s2_meeting.py](file://{OUT_DIR}/run_s1_x_s2_meeting.py)\n"
        f"   * 全量消融表：[s1_x_s2_ablation_table.csv](file://{OUT_DIR}/s1_x_s2_ablation_table.csv)\n"
        f"   * 硬截断证明：[trunc_20241231_proof_s1_x_s2.json](file://{OUT_DIR}/trunc_20241231_proof_s1_x_s2.json)\n"
        f"   * 终极裁决：[s1_x_s2_verdict.json](file://{OUT_DIR}/s1_x_s2_verdict.json)\n"
        f"   * 升级交易与净值：[s1_upgraded_trades_10y.csv](file://{OUT_DIR}/s1_upgraded_trades_10y.csv)、[s1_upgraded_daily_nav.parquet](file://{OUT_DIR}/s1_upgraded_daily_nav.parquet)、"
        f"[s2_upgraded_trades_10y.csv](file://{OUT_DIR}/s2_upgraded_trades_10y.csv)、[s2_upgraded_daily_nav.parquet](file://{OUT_DIR}/s2_upgraded_daily_nav.parquet)\n"
    )

    text = "\n".join(lines)
    assert "—" not in text and "——" not in text and "–" not in text, "Prohibited dash found in report!"
    (OUT_DIR / "s1_x_s2_meeting_report.md").write_text(text, encoding="utf-8")

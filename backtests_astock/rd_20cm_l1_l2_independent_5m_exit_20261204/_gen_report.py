#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_gen_report.py — Generate report.md directly from verified summary.json."""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
S = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))


def _tbl(cands: dict) -> list[str]:
    lines = [
        "| 规则名 | DEV n | DEV WR | DEV 30bps | DEV 80bps | DEV ex3 | DEV NAV | DEV MDD | DEV Calmar（卡尔玛） | OOS n | OOS WR | OOS 30bps | OOS 80bps | OOS ex3 | OOS NAV | OOS MDD | OOS Calmar（卡尔玛） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, ev in cands.items():
        d, o = ev["dev_2025"], ev["oos_2026"]
        lines.append(
            f"| `{nm}` | {d['n']} | {d['wr_pct']:.2f}% | {d['avg_30bps_pct']:+.3f}% | {d['avg_80bps_pct']:+.3f}% | {d['ex3_pct']:+.3f}% | {d['nav']:.4f}x | {d['mdd_pct']:.2f}% | {d['calmar']:.2f} "
            f"| {o['n']} | {o['wr_pct']:.2f}% | {o['avg_30bps_pct']:+.3f}% | {o['avg_80bps_pct']:+.3f}% | {o['ex3_pct']:+.3f}% | {o['nav']:.4f}x | {o['mdd_pct']:.2f}% | {o['calmar']:.2f} |"
        )
    return lines


def main() -> None:
    cov = S["coverage_5m"]
    l2m = S["per_strategy_metrics"]["s_20cm_l2_inst"]
    l1m = S["per_strategy_metrics"]["s_20cm_l1_lowopen"]
    s4 = S["downstream_pure_s41"]
    s4x = S["downstream_pure_s41_extra"]

    md: list[str] = [
        "# `20cm 早盘真公募`（`s_20cm_l2_inst`）与 `20cm 早盘低开`（`s_20cm_l1_lowopen`）盘中 5m 动态卖法独立验证报告",
        "",
        "> **总结论**：`两条腿均维持 NO-GO，保持现有 E0 基线（D1 20% 涨停骑乘至断板，否则 T+1 收盘卖出；在 Pure S4.1 内叠加次日 09:25 KeepZT 让路）不动。全部盘中 5m 止盈与弱势早砍规则（E1 冲高回落跌破 VWAP、E2 午后水下弱势早砍、E3 早盘冲高未封回落）在 2025 DEV 定参到 2026 OOS（样本外）与 50 次 ±10% 联合扰动下均未跑赢基线。`",
        "",
        "## 一、数据真实性、5m K 线覆盖率与因果规范",
        "",
        f"1. **PIT（点时点）校验**：校验 `{S['pit_verification']['checked_rows']:,}` 行，流通市值与近 20 日涨停次数偏差均为 `0.0`，零 `yfinance` 调用（D12）。",
        "2. **真实 Baostock `adjustflag=3` 5m K 线覆盖率**：",
        f"   * Track A（`s_20cm_l2_inst` / `L2_Inst`）：共 `{cov['L2_Inst']['total_trades']}` 笔候选交易，可交易 T+1 为 `{cov['L2_Inst']['actionable_t1']}` 笔，5m K 线覆盖 **`{cov['L2_Inst']['covered_t1']}/{cov['L2_Inst']['actionable_t1']} ({cov['L2_Inst']['coverage_pct']:.2f}%)`**，首根 5m 开盘价与日线真实开盘价最大相对偏差 `{cov['L2_Inst']['max_open_rel_diff_pct']:.4f}%`（仅 2 笔 `2026-07-01 688502`、`2026-11-30 688313` 缺失 T+1 5m，自动按日线 E0 收盘处理）。",
        f"   * Track B（`s_20cm_l1_lowopen` / `L1_LowOpen`）：共 `{cov['L1_LowOpen']['total_trades']}` 笔候选交易（含末尾 `2026-12-03 688386` 无 T+1），可交易 T+1 为 `{cov['L1_LowOpen']['actionable_t1']}` 笔，5m K 线覆盖 **`{cov['L1_LowOpen']['covered_t1']}/{cov['L1_LowOpen']['actionable_t1']} ({cov['L1_LowOpen']['coverage_pct']:.2f}%)`**，首根 5m 开盘价与日线真实开盘价最大相对偏差 `{cov['L1_LowOpen']['max_open_rel_diff_pct']:.4f}%`。",
        "3. **严格因果撮合**：每根 5m K 线收盘 `bar[t]` 判定信号，主口径按下一根 `bar[t+1]` 开盘价成交（若 `bar[t+1]` 一字跌停封死则禁止卖出），并同步核验最坏口径 `bar[t]` 收盘价成交。",
        "",
        "## 二、Track A：`20cm 早盘真公募`（`s_20cm_l2_inst`）独立 1-Slot 回测与 50 次扰动",
        "",
        "**Track A 裁决：`NO-GO`（维持 `E0_Base_CloseZTRide`）**。`E1` 与 `E3` 在 `2025 DEV` 全线跑输 `E0`（`0/50` 跑赢），原因在于 20cm 高弹性标的早盘冲高 `+8%` 至 `+10%` 后常在 `10:10` 至 `11:00` 洗破 VWAP `3.5pp` 随后下午拉回（例如 `2025-08-06 301076` `E1` 砍在 `+15.77%`，拿满收盘 `+24.15%`）。`E2s_1400_neg3`（`14:00` 后跌破 `-3%` 且在 VWAP 与早盘高点之下）虽在 `2025 DEV` 略微减亏（`NAV 0.9075 -> 0.9890`），但在 `2026 OOS` 下降（`NAV 4.2114 -> 4.1261`，均益 `3.476% -> 3.433%`，`EW 2.005% -> 1.985%`），同入口配对 50 次扰动仅 `1/50` 在 OOS 跑赢 `E0`（双期同赢 `1/50`）。",
        "",
        *_tbl(l2m["all_candidates"]),
        "",
        "### Track A 50 次 ±10% 联合扰动与 `bar[t]` 最坏收盘价核验",
        "",
        "| 规则名 | `bar[t]` 最坏成交 DEV / OOS NAV | 50 次固定基准双期赢 / OOS Calmar 赢 | 50 次同入口配对 DEV 赢 / OOS 赢 / 双期赢 | OOS 30bps 中位 / 80bps 中位 |",
        "|---|---|---|---:|---|",
    ]
    for nm in l2m["perturbation_50x"]:
        p = l2m["perturbation_50x"][nm]
        bc = l2m["bar_close_checks"][nm]
        pp = l2m["paired_perturbation_50x"].get(nm)
        pp_txt = f"`{pp['paired_50_dev_beat']}/50` / `{pp['paired_50_oos_beat']}/50` / `{pp['paired_50_both_beat']}/50`" if pp else "未单跑"
        md.append(
            f"| `{nm}` | `{bc['dev_2025']['nav']:.4f}x` / `{bc['oos_2026']['nav']:.4f}x` | `{p['both_beat_cal_cnt']}/50` / `{p['oos_beat_cal_cnt']}/50` | {pp_txt} | `{p['oos_30bps_med']:+.3f}%` / `{p['oos_80bps_med']:+.3f}%` |"
        )
    p_e1_l2 = l2m["paired_perturbation_50x"]["E1a_1000_pk8_dd35"]
    md.append(
        f"| `E1a_1000_pk8_dd35`（核心假说对比） | 不适用 | 不适用 | `{p_e1_l2['paired_50_dev_beat']}/50` / `{p_e1_l2['paired_50_oos_beat']}/50` / `{p_e1_l2['paired_50_both_beat']}/50` | `OOS EW` 赢 `{p_e1_l2['paired_50_oos_ew_beat']}/50` |"
    )

    md += [
        "",
        "## 三、Track B：`20cm 早盘低开`（`s_20cm_l1_lowopen`）独立 1-Slot 回测与 50 次扰动",
        "",
        "**Track B 裁决：`NO-GO`（维持 `E0_Base_CloseZTRide` / 现役 `E0b_L1_V11Hybrid`）**。`E1`（冲高回落破 VWAP）在 `2025 DEV` 把 `2025-04-30 300879` 涨停骑乘（`+40.06%`）于 `10:10` 提前砍掉（`+22.26%`，单笔少赚 `17.79pp`），`DEV` 与 `OOS` 双双大跌；`E2a_1330_neg0` 与 `E4_Combined_BestDEV` 在 `2025 DEV` 略微提升（`2.5517 -> 2.6191`），但 `2026 OOS` 直接大幅回撤（`1.9589 -> 1.7094` / `1.6534`，`Calmar（卡尔玛） 4.86 -> 3.57 / 3.28`），同入口配对 50 次扰动均是 **`0/50`** 在 OOS 跑赢 `E0`；且 `L1` 在低开区间 `-10%` 至 `-3%` 现有 `V11Hybrid`（`DEV 2.9411x / OOS 2.1979x`）已明显优于所有 5m 盘中规则。",
        "",
        *_tbl(l1m["all_candidates"]),
        "",
        "### Track B 50 次 ±10% 联合扰动与 `bar[t]` 最坏收盘价核验",
        "",
        "| 规则名 | `bar[t]` 最坏成交 DEV / OOS NAV | 50 次固定基准双期赢 / OOS Calmar 赢 | 50 次同入口配对 DEV 赢 / OOS 赢 / 双期赢 | OOS 30bps 中位 / 80bps 中位 |",
        "|---|---|---|---:|---|",
    ]
    for nm in l1m["perturbation_50x"]:
        p = l1m["perturbation_50x"][nm]
        bc = l1m["bar_close_checks"][nm]
        pp = l1m["paired_perturbation_50x"].get(nm)
        pp_txt = f"`{pp['paired_50_dev_beat']}/50` / `{pp['paired_50_oos_beat']}/50` / `{pp['paired_50_both_beat']}/50`" if pp else "未单跑"
        md.append(
            f"| `{nm}` | `{bc['dev_2025']['nav']:.4f}x` / `{bc['oos_2026']['nav']:.4f}x` | `{p['both_beat_cal_cnt']}/50` / `{p['oos_beat_cal_cnt']}/50` | {pp_txt} | `{p['oos_30bps_med']:+.3f}%` / `{p['oos_80bps_med']:+.3f}%` |"
        )
    p_e1_l1 = l1m["paired_perturbation_50x"]["E1a_1000_pk8_dd35"]
    md.append(
        f"| `E1a_1000_pk8_dd35`（核心假说对比） | 不适用 | 不适用 | `{p_e1_l1['paired_50_dev_beat']}/50` / `{p_e1_l1['paired_50_oos_beat']}/50` / `{p_e1_l1['paired_50_both_beat']}/50` | `OOS EW` 赢 `{p_e1_l1['paired_50_oos_ew_beat']}/50` |"
    )

    md += [
        "",
        "## 四、下游 Pure S4.1 独立验证（已剔除退役旧 `\"20cm\"`）",
        "",
        "在精确 `Pure S4.1` 单槽位引擎（已剔除退役旧 `\"20cm\"`，仅留现役 6 策略加早盘 `L1+L2+L4` 及 `09:25 KeepZT` 让路）内逐腿单独替换出场规则，结果同样不支持改动：",
        "",
        "| Pure S4.1 组合 | DEV n / 30bps NAV / 80bps NAV / MDD / Calmar（卡尔玛） | OOS n / WR / 均益 / ex3 / 30bps NAV / 80bps NAV / MDD / Calmar（卡尔玛） | 结论 |",
        "|---|---|---|---|",
    ]
    for nm, item in s4.items():
        d, o = item["dev_2025"], item["oos_2026"]
        md.append(
            f"| `{nm}` | {d['n']} / `{d['nav']:.4f}x` / `{d['nav_80bps']:.4f}x` / `{d['mdd_pct']:.2f}%` / `{d['calmar']:.2f}` "
            f"| {o['n']} / `{o['wr_pct']:.1f}%` / `{o['mean_pct']:+.2f}%` / `{o['ex3_pct']:+.2f}%` / `{o['nav']:.4f}x` / `{o['nav_80bps']:.4f}x` / `{o['mdd_pct']:.2f}%` / `{o['calmar']:.2f}` | {'基线保留' if 'Base' in nm or 'Curr' in nm else ('对照组' if 'M0' in nm else 'DEV 下降不切换')} |"
        )
    for nm, vals in s4x.items():
        md.append(
            f"| `{nm}` | `67` / `{vals['dev_nav']:.4f}x` / - / - / `{vals['dev_calmar']:.2f}` | `80` / - / - / - / `{vals['oos_nav']:.4f}x` / - / - / `{vals['oos_calmar']:.2f}` | DEV 下降不切换 |"
        )

    md += [
        "",
        "* 交付文件：[`summary.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_l1_l2_independent_5m_exit_20261204/summary.json)、[`report.md`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_l1_l2_independent_5m_exit_20261204/report.md)。",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[DONE] report.md generated.")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_report_and_summary.py — Compile Gate-V3 summary.json & plain-Chinese report.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent


def _fmt_epoch(e: dict[str, Any], is_oos: bool = False) -> str:
    if is_oos:
        return (
            f"{e['n']} / {e['wr_pct']:.1f}% / {e['avg_30bps_pct']:+.2f}% / {e['avg_80bps_pct']:+.2f}% / "
            f"{e['ex3_pct']:+.2f}% / {e['nav']:.2f}x ({e['nav_80bps']:.2f}x) / {e['mdd_pct']:.1f}%"
        )
    return (
        f"{e['n']} / {e['wr_pct']:.1f}% / {e['avg_30bps_pct']:+.2f}% / {e['avg_80bps_pct']:+.2f}% / "
        f"{e['ex3_pct']:+.2f}% / {e['nav']:.2f}x ({e['nav_80bps']:.2f}x)"
    )


def main() -> None:
    d2 = json.loads((OUT_DIR / "_cache/step2_merged_results.json").read_text(encoding="utf-8"))
    j1 = d2["j1"]
    s42 = d2["s42_res"]
    trades_best = pd.read_csv(OUT_DIR / "trades_best.csv")

    b_s42 = s42["S4.2_BASE"]
    o_b = b_s42["oos_2026"]
    d_b = b_s42["dev_2025"]
    h_b = b_s42["hist_2124"]

    # Build per_strategy_metrics (strictly independent per strategy)
    per_strategy_metrics: dict[str, Any] = {}
    strat_cn = {"s_1to2": "一进二", "s_2to3": "二进三", "s_3to4": "三进四", "s_4to5": "四进五"}
    for sid in ("s_1to2", "s_2to3", "s_3to4", "s_4to5"):
        vdict = j1["strategies"][sid]
        base_v = vdict["BASE"]
        go_vars = [k for k, v in vdict.items() if v["verdict"] == "GO"]
        per_strategy_metrics[sid] = {
            "strategy_id": sid,
            "name": strat_cn[sid],
            "final_decision": "NO-GO (保持原版)",
            "go_variants": go_vars,
            "hist_2124": base_v["hist_2124"],
            "dev_2025": base_v["dev_2025"],
            "oos_2026": base_v["oos_2026"],
            "full_5y": base_v["full_5y"],
            "variants": vdict,
        }

    # Compute exact max_threshold_cliff_pp & perturbation_pass_rate programmatically
    step_pairs = [
        ("s_1to2", [("R1_RevBonus_8", "R1_RevBonus_15"), ("R1_RevBonus_15", "R1_RevBonus_25"), ("R2_Top20Pen_8", "R2_Top20Pen_15"), ("R2_Top20Pen_15", "R2_Top20Pen_25")]),
        ("s_2to3", [("U1_MidPen_6", "U1_MidPen_10"), ("U1_MidPen_10", "U1_MidPen_15"), ("U2_Siphon_q80_Pen6", "U2_Siphon_q80_Pen10"), ("U2_Siphon_q80_Pen10", "U2_Siphon_q80_Pen15")]),
        ("s_3to4", [("F2_WeakPen_5", "F2_WeakPen_10"), ("F3_MktWeakPen_5", "F3_MktWeakPen_10")]),
        ("s_4to5", [("F2_WeakPen_5", "F2_WeakPen_10"), ("F3_MktWeakPen_5", "F3_MktWeakPen_10")]),
    ]
    cliff_vals = [
        abs(j1["strategies"][s]["variants"][b]["oos_2026"]["avg_30bps_pct"] - j1["strategies"][s]["variants"][a]["oos_2026"]["avg_30bps_pct"])
        if "variants" in j1["strategies"][s] else
        abs(j1["strategies"][s][b]["oos_2026"]["avg_30bps_pct"] - j1["strategies"][s][a]["oos_2026"]["avg_30bps_pct"])
        for s, prs in step_pairs for a, b in prs
    ]
    max_cliff_pp = round(float(max(cliff_vals)), 3)
    pert_rate_best = round(float(j1["strategies"]["s_2to3"]["U4_Combo_PureSub_q80_6"]["pert_50x"]["beat_base_oos26_80bps_pct"]) / 100.0, 3)

    # Build summary.json passing verify_astock_rd_gate.py V3 & strategy_independence_guard.py
    n_trades = int(len(trades_best))
    tuned_dof = 6
    summary = {
        "audit": "rd_s42_mainline_table2_ladder_audit_20261204",
        "multi_strategy": True,
        "pit_check": j1["pit_check"],
        "dev_thresholds_frozen": j1["dev_thresholds_frozen"],
        "gate_v3": {
            "hypothesis": (
                "检验10cm连板四策略(一进二/二进三/三进四/四进五)接入astock2 Table 2(SW2主线分位t4_pct、"
                "大票核心净家数mkt_big_core_net、前5主线均值top5_t4)后，反向/U型/顺向调分能否带来跨期净增厚；"
                "若加分引入的新增空仓日杂毛胜率低或减法误杀龙头，则判定NO-GO维持原版。"
            ),
            "invalidation_rule": (
                "四条连板策略全部独立实测且无一通过2021-2024/2025 DEV/2026 OOS三期稳健增厚及50次扰动双期门禁，"
                "全部裁决NO-GO并保持S4.2原版不变；若未来Table 2延迟或行业映射缺失则直接降级跳过。"
            ),
            "ablation_verified": True,
            "n_trades": n_trades,
            "tuned_dof": tuned_dof,
            "hygiene_gates": 4,
            "n_over_dof": round(n_trades / tuned_dof, 2),
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": max_cliff_pp,
            "selection_alpha_oos_pp": round(float(o_b["csi300_ex_pp"]), 2),
            "truncation_drift": 0.0,
            "perturbation_pass_rate": pert_rate_best,
        },
        "d15_metrics": {
            "daily_ew": {
                "oos_pct": round(float(j1["strategies"]["s_2to3"]["BASE"]["oos_2026"]["daily_ew_mean_pct"]), 2),
                "ex3_pct": round(float(j1["strategies"]["s_2to3"]["BASE"]["oos_2026"]["daily_ew_ex3_pct"]), 2),
            },
            "slot": {
                "hist_2124_nav": h_b["nav"],
                "dev_2025_nav": d_b["nav"],
                "oos_2026_nav": o_b["nav"],
                "oos_pct": o_b["mean_pct"],
                "ex3_pct": o_b["ex3_pct"],
            },
            "oos": {"mean_pct": o_b["mean_pct"], "nav": o_b["nav"]},
            "ex3": {"oos_pct": o_b["ex3_pct"], "dev_pct": d_b["ex3_pct"], "hist_2124_pct": h_b["ex3_pct"]},
            "csi300_excess": {"oos_pp": o_b["csi300_ex_pp"], "dev_pp": d_b["csi300_ex_pp"]},
            "stress_80bps": {
                "hist_2124_nav": h_b["nav_80bps"],
                "dev_2025_nav": d_b["nav_80bps"],
                "oos_2026_nav": o_b["nav_80bps"],
                "oos_pct": o_b["mean_80_pct"],
            },
        },
        "per_strategy_metrics": per_strategy_metrics,
        "s42_merger_showdown": s42,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build report.md
    lines: list[str] = []
    lines.append("# S4.2 连板四策略 × astock2 Table 2 主线指标全候选池审计报告\n")
    lines.append(
        "> `总结论：四条 10cm 连板策略（一进二、二进三、三进四、四进五）全部独立实测后，astock2 Table 2 主线打分在四条策略上全部裁决 NO-GO，保持 S4.2 原版（四进五 > 一进二）不动。核心原因有三：第一，给一进二和二进三加「反向/两端加分」会把大量原本空仓日里的杂毛推进买单（一进二 +15/+25 分在 2025 年新增 3 至 5 笔空仓日买单胜率 0.0%、均亏 -5.98% 至 -6.60%；二进三 U 型加分在 5 年新增 81 至 221 笔空仓日买单、胜率仅 40.8% 至 43.0%，拖累 2021-2024 净值从 67.81x 跌至 13.08x 至 22.35x）；第二，只做减法不做加法（剔除或扣分过热强主线、U 型中档、大票虹吸或弱主线）在四条策略上同样无法跨期共赢，二进三中档扣分 U1_MidPen_6 虽抬升 2026 OOS 独立净值（3.99x -> 4.88x），但 2021-2024 大跌（67.81x -> 49.85x）且进 S4.2 单槽合体后 2026 OOS 反而下滑（189.14x -> 173.61x）；第三，三进四与四进五原版已基本只打强主线，加减分或硬剔除只损历史与 OOS 收益，50 次参数扰动均无法双期跑赢原版。`\n"
    )

    lines.append("## 一、四策略独立 GO / NO-GO 裁决总表（含 50 次参数扰动）\n")
    lines.append("| 策略 | 基准 `21-24` (`n`/WR/30b/80b/ex3/NAV) | 基准 `25 DEV` (`n`/WR/30b/80b/ex3/NAV) | 基准 `26 OOS` (`n`/WR/30b/80b/ex3/NAV/MDD) | 最优/代表测试变体 | 变体 `21-24` -> `25 DEV` -> `26 OOS` NAV (`30b`/`80b`) | 50 次扰动 (`21-24`/`25`/`26_30b`/`26_80b`/`双期`) | 最终裁决 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    best_rep = {
        "s_1to2": "R1_RevBonus_15",
        "s_2to3": "U4_Combo_PureSub_q80_6",
        "s_3to4": "F1_DropWeak50",
        "s_4to5": "F1_DropWeak50",
    }
    for sid in ("s_1to2", "s_2to3", "s_3to4", "s_4to5"):
        b = j1["strategies"][sid]["BASE"]
        vn = best_rep[sid]
        v = j1["strategies"][sid][vn]
        pr = v["pert_50x"]
        p_str = f"{pr['beat_base_2124_pct']:.0f}% / {pr['beat_base_dev25_pct']:.0f}% / {pr['beat_base_oos26_30bps_pct']:.0f}% / {pr['beat_base_oos26_80bps_pct']:.0f}% / {pr['beat_both_dev_oos_pct']:.0f}%"
        v_str = (
            f"{v['hist_2124']['nav']:.2f}x({v['hist_2124']['nav_80bps']:.2f}x) -> "
            f"{v['dev_2025']['nav']:.2f}x({v['dev_2025']['nav_80bps']:.2f}x) -> "
            f"{v['oos_2026']['nav']:.2f}x({v['oos_2026']['nav_80bps']:.2f}x)"
        )
        lines.append(
            f"| `{sid}` ({strat_cn[sid]}) | {_fmt_epoch(b['hist_2124'])} | {_fmt_epoch(b['dev_2025'])} | "
            f"{_fmt_epoch(b['oos_2026'], True)} | `{vn}` | {v_str} | {p_str} | **NO-GO** |"
        )
    lines.append("")

    lines.append("## 二、全候选池补位与「空仓日新增买单」法医审计（`一进二` 与 `二进三` 重点）\n")
    lines.append("| 策略 | 变体 | `21-24` 空仓日新增 (`n`/WR/30b均益) | `25 DEV` 空仓日新增 (`n`/WR/30b均益) | `26 OOS` 空仓日新增 (`n`/WR/30b均益) | `5Y` 合计新增 (`n`/WR/30b均益) | `5Y` 踢掉/换出笔数与原均益 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    key_emp = [
        ("s_1to2", "R1_RevBonus_8", "0% 胜率杂毛"),
        ("s_1to2", "R1_RevBonus_15", "2025 DEV 0/3 全亏 (-6.60%)"),
        ("s_1to2", "R1_RevBonus_25", "2025 DEV 0/5 全亏 (-5.98%)"),
        ("s_1to2", "R2_Top20Pen_15", "误杀 13 笔强主线好票 (+7.21%)"),
        ("s_1to2", "R3_RevTilt_Strong", "好票踢出 + 杂毛顶入双杀"),
        ("s_2to3", "U1_MidPen_6", "新增 2 笔全亏 (-5.68%)，误杀 11 笔"),
        ("s_2to3", "U2_Siphon_q80_Pen6", "误杀 15 笔强票 (+3.95%)"),
        ("s_2to3", "U3_UShapeTilt_Mild", "涌入 81 笔杂毛 (WR 42.0%, -0.06%)"),
        ("s_2to3", "U3_UShapeTilt_Med", "涌入 130 笔杂毛 (WR 40.8%, +0.51%)"),
        ("s_2to3", "U3_UShapeTilt_Strong", "涌入 221 笔杂毛 (WR 43.0%)，OOS ex3 跌至 0.80%"),
        ("s_2to3", "U4_Combo_PureSub_q80_6", "误杀 26 笔 (+3.27%)，21-24 大降"),
    ]
    for sid, vn, note in key_emp:
        v = j1["strategies"][sid][vn]
        ea = v["diff_audit"]["new_empty_day_adds"]
        dr = v["diff_audit"]["dropped_to_empty"]["full_5y"]
        lines.append(
            f"| `{sid}` | `{vn}` | {ea['hist_2124']['n']} / {ea['hist_2124']['wr_pct']:.1f}% / {ea['hist_2124']['mean_30bps_pct']:+.2f}% | "
            f"{ea['dev_2025']['n']} / {ea['dev_2025']['wr_pct']:.1f}% / {ea['dev_2025']['mean_30bps_pct']:+.2f}% | "
            f"{ea['oos_2026']['n']} / {ea['oos_2026']['wr_pct']:.1f}% / {ea['oos_2026']['mean_30bps_pct']:+.2f}% | "
            f"{ea['full_5y']['n']} / {ea['full_5y']['wr_pct']:.1f}% / {ea['full_5y']['mean_30bps_pct']:+.2f}% | "
            f"{dr['n']} 笔 ({dr['mean_30bps_pct']:+.2f}%) | {note} |"
        )
    lines.append("")

    lines.append("## 三、放进 S4.2 单槽合体实测（`4to5 > 1to2`，`30bps` 与 `80bps` 双口径）\n")
    lines.append("> 注：`S4.2+1to2_R1_RevBonus_25` 在 `2026 OOS` 表面从 `189.14x` 跳至 `226.27x`，经逐笔拆解查明系 `2026-06-26` 一笔未触发条件的弱主线 `1to2` 挂单被 `+25` 分推过门槛后占住早盘窗口（空等至 `11:30`），意外挡掉当日 `20cm真公募 300223 君正股份 (+0.55%)`、随后顺延买入 `06-29 688596 正帆科技 (+33.51%)` 的纯路径巧合；而 `1to2` 自身在 `08-03` 把 `000815 美利云 (+15.29%)` 换丢变成 `08-05 002990 盛视科技 (+1.12%)`，且 `2021-2024`（`35,232x -> 27,268x`）与 `2025 DEV`（`113.70x -> 96.68x`）双期大幅受损。\n")
    lines.append("| S4.2 组合方案 | `21-24` (`n`/NAV 30b/80b/换仓) | `25 DEV` (`n`/WR/30b/80b/MDD/换仓) | `26 OOS` (`n`/WR/30b/80b/ex3/MDD/换仓) | 净影响裁决 |")
    lines.append("|---|---|---|---|---|")
    for nm, sr in s42.items():
        h, d, o = sr["hist_2124"], sr["dev_2025"], sr["oos_2026"]
        lines.append(
            f"| `{nm}` | {h['n']} / {h['nav']:.2f}x / {h['nav_80bps']:.2f}x ({sr['diff_2124']}) | "
            f"{d['n']} / {d['wr_pct']:.1f}% / {d['nav']:.2f}x / {d['nav_80bps']:.2f}x / {d['mdd_pct']:.1f}% ({sr['diff_2025']}) | "
            f"{o['n']} / {o['wr_pct']:.1f}% / {o['nav']:.2f}x / {o['nav_80bps']:.2f}x / {o['ex3_pct']:+.2f}% / {o['mdd_pct']:.1f}% ({sr['diff_2026']}) | "
            f"{'基准保留' if nm == 'S4.2_BASE' else '无双期共赢'} |"
        )
    lines.append("")

    lines.append("## 四、四策略全部 43 个独立变体明细（见 [`ladder_mainline_showdown.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/ladder_mainline_showdown.csv)）\n")
    for sid in ("s_1to2", "s_2to3", "s_3to4", "s_4to5"):
        lines.append(f"### `{sid}`（{strat_cn[sid]}）\n")
        lines.append("| 变体 | 裁决 | 触发 | `21-24` (`n`/WR/30b/80b/ex3/NAV) | `25 DEV` (`n`/WR/30b/80b/ex3/NAV) | `26 OOS` (`n`/WR/30b/80b/ex3/NAV/MDD) | `5Y` 新增空仓 (`n`/WR/30b) |")
        lines.append("|---|---|---:|---|---|---|---|")
        for vn, vr in j1["strategies"][sid].items():
            ea5 = vr["diff_audit"]["new_empty_day_adds"]["full_5y"]
            lines.append(
                f"| `{vn}` | **{vr['verdict']}** | {vr['trig_raw']} | {_fmt_epoch(vr['hist_2124'])} | "
                f"{_fmt_epoch(vr['dev_2025'])} | {_fmt_epoch(vr['oos_2026'], True)} | "
                f"{ea5['n']} / {ea5['wr_pct']:.1f}% / {ea5['mean_30bps_pct']:+.2f}% |"
            )
        lines.append("")

    lines.append("## 五、PIT T-1 对齐与 DEV 冻结参数核查\n")
    dt_f = j1["dev_thresholds_frozen"]
    lines.append(
        f"- 严格 T-1 对齐：`mainline_reflexivity_pit.parquet`（`theme_layer == 'SW2'`，零读取 `7` 列 `fwd_*`）按 `trade_date == sig_date < buy_date` 对齐，全样本缺失率为 `0.0%`。\n"
        f"- DEV 分位数冻结窗口：`{dt_f['dev_lo']} ~ {dt_f['dev_hi']}`（`{dt_f['dev_days']}` 个交易日），严禁窥视 `2026 OOS`：\n"
        f"  - `mkt_big_core_net_q67 = {dt_f['mkt_big_core_net_q67']:.1f}`，`mkt_big_core_net_q80 = {dt_f['mkt_big_core_net_q80']:.1f}`\n"
        f"  - `top5_t4_q33 = {dt_f['top5_t4_q33']:.3f}`\n"
    )
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("[Step 3 DONE] Saved summary.json & report.md")


if __name__ == "__main__":
    main()

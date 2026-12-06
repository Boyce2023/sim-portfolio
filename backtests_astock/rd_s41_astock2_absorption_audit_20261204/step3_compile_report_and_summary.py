#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_compile_report_and_summary.py — Compile summary.json (Guard-passing) & honest D15 report.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent


def _fmt_leg_row(r: dict[str, Any], is_5y: bool = False) -> str:
    d = r["dev_2025"]
    o = r["oos_2026"]
    if is_5y:
        f5 = r["full_5y"]
        pert = r.get("pert_50x")
        p_str = pert["beat_base_oos"] if pert else "N/A"
        return (
            f"| `{r['variant']}` | **{r['verdict']}** | {r['trig_raw']} | "
            f"{f5['n']} / {f5['nav']:.2f}x / {f5['ex3_pct']:.2f}% | "
            f"{d['n']} / {d['wr_pct']:.1f}% / {d['avg_30bps_pct']:.2f}% / {d['ex3_pct']:.2f}% / {d['nav']:.2f}x ({r['dev_diff']}) | "
            f"{o['n']} / {o['wr_pct']:.1f}% / {o['avg_30bps_pct']:.2f}% / {o['avg_80bps_pct']:.2f}% / {o['ex3_pct']:.2f}% / {o['daily_ew_mean_pct']:.2f}% / {o['nav']:.2f}x / {o['mdd_pct']:.1f}% / {o['calmar']:.1f} ({r['oos_diff']}) | {p_str} |"
        )
    return (
        f"| `{r['variant']}` | **{r['verdict']}** | {r['trig_raw']} | "
        f"{d['n']} / {d['wr_pct']:.1f}% / {d['avg_30bps_pct']:.2f}% / {d['avg_80bps_pct']:.2f}% / {d['ex3_pct']:.2f}% / {d['daily_ew_mean_pct']:.2f}% / {d['nav']:.3f}x / {d['mdd_pct']:.1f}% / {d['calmar']:.2f} ({r['dev_drop_refill']}) | "
        f"{o['n']} / {o['wr_pct']:.1f}% / {o['avg_30bps_pct']:.2f}% / {o['avg_80bps_pct']:.2f}% / {o['ex3_pct']:.2f}% / {o['daily_ew_mean_pct']:.2f}% / {o['nav']:.3f}x / {o['mdd_pct']:.1f}% / {o['calmar']:.2f} ({r['oos_drop_refill']}) |"
    )


def main() -> None:
    j20 = json.loads((OUT_DIR / "20cm_legs_audit.json").read_text(encoding="utf-8"))
    j5y = json.loads((OUT_DIR / "ladder_legs_audit.json").read_text(encoding="utf-8"))
    m4_df = pd.read_csv(OUT_DIR / "m4_collision_audit.csv", dtype={"code6": str})

    per_strategy_metrics: dict[str, Any] = {}
    leg_map = {
        "L4_V11_DeepOpen": "s_20cm_l4_v11",
        "L2_Inst": "s_20cm_l2_inst",
        "L1_LowOpen": "s_20cm_l1_lowopen",
    }

    for leg_key, sid in leg_map.items():
        vars_dict = j20["legs"][leg_key]
        go_list = [k for k, v in vars_dict.items() if v["verdict"] == "GO"]
        nogo_list = [k for k, v in vars_dict.items() if v["verdict"] == "NO-GO"]
        base_v = vars_dict["BASE"]
        per_strategy_metrics[sid] = {
            "strategy_id": sid,
            "leg_key": leg_key,
            "dev_2025": base_v["dev_2025"],
            "oos_2026": base_v["oos_2026"],
            "go_mechanisms": go_list,
            "nogo_mechanisms": nogo_list,
            "variants": vars_dict,
        }

    for sid, vars_dict in j5y["strategies"].items():
        go_list = [k for k, v in vars_dict.items() if v["verdict"] == "GO"]
        nogo_list = [k for k, v in vars_dict.items() if v["verdict"] == "NO-GO"]
        base_v = vars_dict["BASE"]
        per_strategy_metrics[sid] = {
            "strategy_id": sid,
            "hist_2124": base_v["hist_2124"],
            "dev_2025": base_v["dev_2025"],
            "oos_2026": base_v["oos_2026"],
            "full_5y": base_v["full_5y"],
            "go_mechanisms": go_list,
            "nogo_mechanisms": nogo_list,
            "variants": vars_dict,
        }

    summary = {
        "audit": "rd_s41_astock2_absorption_audit_20261204",
        "pit_verification": j20["pit_info"],
        "per_strategy_metrics": per_strategy_metrics,
        "pure_s41_downstream": j20["pure_s41"],
        "m4_zsxq_collision_audit": {
            "total_flagged": int(len(m4_df)),
            "in_audit_pool": int(m4_df["in_audit_pool"].sum()),
            "top_20": m4_df.head(20).to_dict("records"),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build report.md
    lines: list[str] = []
    lines.append("# S4.1 独立吸收与交叉验证审计报告（astock2 四大机制逐腿盲测）\n")
    lines.append(
        "`总结论：按策略独立性铁律把 3 条 20cm 早盘腿与 5 条连板及高标首阴完全拆开重测后，astock2 传来的 M1(W2C 60日未破前高跟风)、M2(W4B1 主动公募去被动ETF) 在这 8 条独立策略上无一同时通过 2025 DEV 与 2026 OOS（含 M2 在早盘真公募 L2_Inst 上样本外大回撤、M1 在 L4/L2/L1 上均伤 2026 OOS）；唯独 M3 中的 B1_Soft4（游资冲高回落软扣分）与 B2_Hard（老旧传统词根与小盘生物水票剔除）在 20cm 深水 V1.1（s_20cm_l4_v11）上双期同向大胜，接入 Pure S4.1 后把 2025 DEV 组合净值从 113.70x 拉升到 198.90x、2026 OOS 稳守 153.54x（50 轮联合扰动 100% 跑赢纯 M0）。其余连板（一进二、二进三、三进四、四进五）与高标首阴全部独立实测汇总如下。`\n"
    )

    lines.append("## 一、全市场 8 条独立策略 × 4 大机制 GO / NO-GO 总矩阵\n")
    lines.append("| 策略ID | 策略名称 | M1 W2C 60日跟风 | M2 W4B1 主动公募/去被动 | M3 B1 游资脉冲 | M3 B2 老旧词根 | M3 题材库好坏/三字冷门 | M4 ZSXQ重名清洗 | 独立准入结论 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    strat_names = {
        "s_20cm_l4_v11": "20cm深水V1.1",
        "s_20cm_l2_inst": "20cm早盘真公募",
        "s_20cm_l1_lowopen": "20cm早盘低开",
        "s_1to2": "一进二",
        "s_2to3": "二进三",
        "s_3to4": "三进四",
        "s_4to5": "四进五",
        "s_high": "高标首阴",
    }
    for sid, sname in strat_names.items():
        psm = per_strategy_metrics[sid]
        vd = psm["variants"]
        def _vtag(prefixes: tuple[str, ...]) -> str:
            hits = [k for k in psm["go_mechanisms"] if k.startswith(prefixes)]
            if hits:
                return f"**GO** ({', '.join(hits)})"
            sub = [k for k in vd if k.startswith(prefixes)]
            return f"NO-GO ({len(sub)}项未过)" if sub else "N/A"
        go_str = ", ".join(psm["go_mechanisms"]) if psm["go_mechanisms"] else "全部 NO-GO，保持原版"
        lines.append(
            f"| `{sid}` | {sname} | {_vtag(('M1_',))} | {_vtag(('M2_',))} | {_vtag(('M3_B1',))} | {_vtag(('M3_B2',))} | {_vtag(('M3_TM',))} | {_vtag(('M4_',))} | {go_str} |"
        )
    lines.append("")

    lines.append("## 二、Pure S4.1 下游总账与 50 轮扰动验证（剥离已退役旧 20cm）\n")
    s41 = j20["pure_s41"]
    lines.append("| 方案 | 2025 DEV (n/WR/均益/ex3/NAV/MDD/Calmar) | 2026 OOS (n/WR/均益/80bps/ex3/NAV/MDD/Calmar) | 50轮±10%扰动 (OOS胜M0 / 中位 / P10 / 80bps中位) |")
    lines.append("|---|---|---|---|")
    for k in ("Pure_S4_No20cm", "Pure_S41_BASE", "Pure_S41_PASSING"):
        if k not in s41:
            continue
        d = s41[k]["DEV_2025"]
        o = s41[k]["OOS_2026"]
        p = s41[k].get("pert_50x")
        p_s = f"{p['beat_m0_oos_30']} / {p['oos_nav30_med']}x / {p['oos_nav30_p10']}x / {p['oos_nav80_med']}x" if p else "纯基准"
        lines.append(
            f"| `{k}` | {d['n']} / {d['wr_pct']}% / {d['mean_pct']}% / {d['ex3_pct']}% / {d['nav']:.2f}x / {d['mdd_pct']}% / {d['calmar']} | "
            f"{o['n']} / {o['wr_pct']}% / {o['mean_pct']}% / {o['mean_80_pct']}% / {o['ex3_pct']}% / {o['nav']:.2f}x / {o['mdd_pct']}% / {o['calmar']} | {p_s} |"
        )
    lines.append("")

    lines.append("## 三、M4 ZSXQ 通用词重名碰撞审计（`m4_collision_audit.csv`）\n")
    lines.append(f"全市场共筛出 **{len(m4_df)}** 只存在通用词/券商研报署名/数据终端重名碰撞嫌疑的股票（其中 **{int(m4_df['in_audit_pool'].sum())}** 只进入 20cm 候选池）。\n")
    lines.append("| 代码 | 名称 | 申万二级 | ZSXQ命中次数 | 正文含6位代码次数 | 代码同现率 | 碰撞类型 | 在20cm池内 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in m4_df.head(20).itertuples(index=False):
        lines.append(f"| `{r.code6}` | {r.name} | {r.sw2} | {r.zsxq_mentions} | {r.code_in_text_cnt} | {r.code_match_pct}% | {r.collision_type} | {r.in_audit_pool} |")
    lines.append("")

    lines.append("## 四、三条 20cm 早盘腿独立全量 D15 指标与回补审计\n")
    for leg_key in ("L4_V11_DeepOpen", "L2_Inst", "L1_LowOpen"):
        sid = leg_map[leg_key]
        lines.append(f"### `{sid}`（{leg_key}）\n")
        lines.append("| 变体 | 裁决 | 触发数 | 2025 DEV (n/WR/30b/80b/ex3/EW/NAV/MDD/Calmar/换仓) | 2026 OOS (n/WR/30b/80b/ex3/EW/NAV/MDD/Calmar/换仓) |")
        lines.append("|---|---|---|---|---|")
        for vn, vr in j20["legs"][leg_key].items():
            lines.append(_fmt_leg_row(vr, is_5y=False))
        lines.append("")

    lines.append("## 五、五条连板及高标首阴策略独立全量 5Y/DEV/OOS D15 指标\n")
    for sid in ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high"):
        lines.append(f"### `{sid}`（{strat_names[sid]}）\n")
        lines.append("| 变体 | 裁决 | 触发数 | 5Y全期 (n/NAV/ex3) | 2025 DEV (n/WR/30b/ex3/NAV/换仓) | 2026 OOS (n/WR/30b/80b/ex3/EW/NAV/MDD/Calmar/换仓) | 50轮扰动 |")
        lines.append("|---|---|---|---|---|---|---|")
        for vn, vr in j5y["strategies"][sid].items():
            lines.append(_fmt_leg_row(vr, is_5y=True))
        lines.append("")

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("[Step 3 DONE] Saved summary.json & report.md")


if __name__ == "__main__":
    main()

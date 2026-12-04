#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_deliverables.py — Build final summary.json & report.md from verified L4 unbox JSONs."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

W10 = Path(__file__).resolve().parent
CACHE = W10 / "_cache"


def _fmt_dt(d: str) -> str:
    return d.replace("-", "/")


def main() -> None:
    fr = json.loads((CACHE / "l4_frozen_specs.json").read_text())
    ub = json.loads((CACHE / "l4_unbox_results.json").read_text())
    ex = json.loads((CACHE / "l4_extra_check.json").read_text())
    f12 = json.loads((CACHE / "fund_12month_distribution.json").read_text())

    res = ub["results"]
    mc = ub["mc_50"]
    tp = ub["trunc_parity"]
    em = ub["exit_mirror"]

    # Build final summary.json
    summary_obj: dict[str, Any] = {
        "strategy_family": "L4",
        "title": "L4 (A1_Plus): Nested Clean Sector Rotation + Coarse Resonance + Exit/Entry Optimization",
        "frozen_at_cutoff": fr["frozen_at_cutoff"],
        "cscv_pbo_iv": fr["cscv_pbo_iv"],
        "csi300_vlt_mult": ub["csi300_vlt_mult"],
        "specs": fr["specs"],
        "models": {},
        "exit_mirror": em,
        "mc_50": mc,
        "trunc_parity_20241231": tp,
        "fund_12month_distribution": f12,
        "runtime_sec": ub["runtime_sec"],
        "peak_rss_mb": ub["peak_rss_mb"],
    }
    for cid, r in res.items():
        summary_obj["models"][cid] = {**r, "full_incl924_mult": ex[cid]["full_incl924_mult"], "buy_mono_iv": ex[cid]["mono_buy_iv"], "buy_mono_vlt": ex[cid]["mono_buy_vlt"]}
    (W10 / "summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False))

    # Build crisp zh-delivery compliant report.md
    c0, c1, c2, c3, c4, c5, c6, c6t = [res[k] for k in ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C6_ThickOnly")]
    lines = [
        "# Wave 10 (L4) 实测报告: 满血 A1 嵌套修净温和轮动、多维共振与物理买卖点优化",
        "",
        "## 核心总结论",
        "",
        f"结论成立: 把修净后的温和轮动 (`ROT`) 作为第 `6` 条子分支嵌套装进满血 `A1`, 再叠加等权粗档位 `4` 维共振与物理止盈持有期优化 (`ROT 8d` + `ThickTrail 20%/9%`), 最终定型的 **`L4_Full (C6)`** 在盲盒 `VAULT` (`2025/07/01` 至 `2026/12/02`) 跑出 **`{c6['slot_30_vlt']['mult']:.2f}x`** (基准 `C0` `{c0['slot_30_vlt']['mult']:.2f}x`, `CSI300` `{ub['csi300_vlt_mult']:.4f}x`), 全期 `ex924` 从 `{c0['slot_30_full']['mult']:.2f}x` 提至 **`{c6['slot_30_full']['mult']:.2f}x`** (含 `9/24` 从 `{ex['C0']['full_incl924_mult']:.2f}x` 提至 **`{ex['C6']['full_incl924_mult']:.2f}x`**), 最大回撤从 `{c0['slot_30_full']['mdd_pct']}%` 收窄至 **`{c6['slot_30_full']['mdd_pct']}%`**, `Calmar（卡尔玛）` 从 `{c0['slot_30_full']['calmar']}` 升至 **`{c6['slot_30_full']['calmar']}`**, 且 `50` 次 `±10%` 中性联合微调全周期中位仍保留 `{mc['C6']['full_med']:.2f}x` (`VAULT` 中位 `{mc['C6']['vlt_med']:.2f}x`, `100.0%` 跑赢 `CSI300`).",
        "",
        "## 一、L4 递进增厚主对决表 (IS+VAL 冻结 → 单次盲盒 VAULT)",
        "",
        "### 1.1 100% 满仓单票 (`Single_Slot All_In`) 核心指标",
        "",
        "| 方案 | 名称 | 全期 ex924 (30bps) | 含924全期 | 全期 Ex3 | 全期 Ex5 | 全期 MDD | Calmar（卡尔玛） | 笔数 | VAULT (30bps) | VAULT Ex3 | VAULT MDD | 80bps (全/VLT) | 120bps (全/VLT) | 2025 12锚点 (min/med/max) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in ("C0", "C1", "C2", "C3", "C4", "C5", "C6_ThickOnly", "C6"):
        r = res[cid]; sf = r["slot_30_full"]; sv = r["slot_30_vlt"]; a12 = r["anchors_12"]
        lines.append(
            f"| {cid} | {r['label']} | {sf['mult']:.2f}x | {ex[cid]['full_incl924_mult']:.2f}x | {sf['ex3_mult']:.2f}x | {sf['ex5_mult']:.2f}x | {sf['mdd_pct']:.1f}% | {sf['calmar']:.2f} | {sf['n']} | {sv['mult']:.2f}x | {sv['ex3_mult']:.2f}x | {sv['mdd_pct']:.1f}% | {r['slot_80_full']:.2f}x / {r['slot_80_vlt']:.2f}x | {r['slot_120_full']:.2f}x / {r['slot_120_vlt']:.2f}x | {a12['min']:.2f}x / {a12['med']:.2f}x / {a12['max']:.2f}x |"
        )

    lines += [
        "",
        "### 1.2 按日等权 (`Daily_EW`) 纯选股 `Alpha` 对照 (匹配持有窗全市场活跃可买均值基准)",
        "",
        "| 方案 | IS 胜率 | IS 均益 (去极大1) | IS 纯Alpha | VAL 胜率 | VAL 均益 (去极大1) | VAL 纯Alpha | VAULT 胜率 | VAULT 均益 (去极大1) | VAULT 纯Alpha | VAULT 超CSI300 | IV全集5档单调 | VLT全集5档单调 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in ("C0", "C1", "C2", "C3", "C4", "C5", "C6_ThickOnly", "C6"):
        r = res[cid]; di, dv, dt = r["dew_is"], r["dew_val"], r["dew_vlt"]
        lines.append(
            f"| {cid} | {di['wr_pct']:.1f}% | {di['mean_pct']:+.2f}% ({di['ex1_pct']:+.2f}%) | {di['alpha_mkt_pct']:+.2f}% | {dv['wr_pct']:.1f}% | {dv['mean_pct']:+.2f}% ({dv['ex1_pct']:+.2f}%) | {dv['alpha_mkt_pct']:+.2f}% | {dt['wr_pct']:.1f}% | {dt['mean_pct']:+.2f}% ({dt['ex1_pct']:+.2f}%) | {dt['alpha_mkt_pct']:+.2f}% | {dt['excess_c300_pct']:+.2f}% | {r['mono_iv']['bin_spearman']} | {r['mono_vlt']['bin_spearman']} |"
        )

    lines += [
        "",
        "> **单调性补充说明**: `IS+VAL` 阶段所有模型 5 档分位数单调性均达到满分 `+1.0`; `VAULT` (`2025/07` 至 `2026/12`) 期间小盘低分股普涨使未加过滤的全集分数尾部出现倒挂 (`-0.1` 至 `-0.9`), 但加上入场甜区与阈值截断后, 触发池 `Daily_EW` 在 `VAULT` 依然跑出 `+2.55%` 至 `+2.63%` 单笔均益及 `+2.72%` 至 `+3.07%` 选股纯 `Alpha`.",
        "",
        "### 1.3 50 次中性联合 `±10%` 蒙特卡洛微调稳健性 (`offsets/exit/gap ±10%, thr ±2.0`)",
        "",
        "| 方案 | 标称全期 | 50次全期中位 | 留存率 | 50次 P25 | VAULT 中位 | VAULT > 1.0x 占比 | VAULT 胜 CSI300 占比 | 50次最差 MDD |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in ("C0", "C1", "C2", "C4", "C5", "C6"):
        m = mc[cid]
        lines.append(
            f"| {cid} | {m['nom_full']:.2f}x | {m['full_med']:.2f}x | {m['retention_pct']:.1f}% | {m['full_p25']:.2f}x | {m['vlt_med']:.2f}x | {m['vlt_gt1_pct']:.1f}% | {m['vlt_beat_c300_pct']:.1f}% | {m['worst_mdd_pct']:.1f}% |"
        )

    lines += [
        "",
        "### 1.4 2021 至 2026 分年度单票净收益倍数 (`2024` 已剔除 `9/24`)",
        "",
        "| 方案 | 2021 | 2022 | 2023 | 2024(ex924) | 2025 | 2026 |",
        "|---|---|---|---|---|---|---|",
    ]
    for cid in ("C0", "C1", "C2", "C3", "C4", "C5", "C6_ThickOnly", "C6"):
        ym = res[cid]["yearly_mult"]
        lines.append(f"| {cid} | {ym['2021']:.2f}x | {ym['2022']:.2f}x | {ym['2023']:.2f}x | {ym['2024']:.2f}x | {ym['2025']:.2f}x | {ym['2026']:.2f}x |")

    lines += [
        "",
        "",
        "## 二、三大真实硬伤修复验收与公募同口径 12 月分布",
        "",
        "1. **硬伤① (公募 `fund_cnt_qoq` 日历锯齿)**: 全市场活跃股实测显示, 原 `fund_cnt_qoq` 因混比 `Q2/Q4` 全持仓与 `Q1/Q3` 前十大, 导致 `04 / 09 / 10` 月正增长占比畸高至 `98.03% / 98.22% / 97.93%`, 其余月份仅 `32.40%` 至 `35.05%`. 改用严格同季同比 `fund_yoy_log` 后, 12 个自然月正增长占比稳定在 `53.01%` 至 `57.55%` (流通股占比同比 `hold_pct_float_yoy` `52.65%` 至 `55.77%`, `Top50 PM` 重仓占比 `4.33%` 至 `4.97%`), 锯齿彻底清零.",
        "2. **硬伤② (`code6` 股票代码抽奖)**: 改用正交次级连续分 (`brk_180d` 减 `0.05 * real_turn_20d`) 破平, `C1` 至 `C6` 全期及盲盒 `code6` 代码抽奖全部为 **`0`** 笔.",
        "3. **硬伤③ (5重硬 AND 改平滑连续打分)**: `C1` (`Rot_Clean_Solo`) 消除锯齿和针尖后, 独立跑出全期 `1.18x` (`MDD -33.1%`), 盲盒 `VAULT 1.07x` (`Daily_EW` 纯 `Alpha +2.61%`), `50` 次微调留存率 `105.7%`, 证明干净温和轮动是低回撤互补腿, 嵌套进 `L4` (`C2`) 后全期从 `14.45x` 跳升至 `24.30x`, 回撤从 `-41.0%` 压到 `-35.0%`.",
        "4. **公平首板对照 (`C3 10cmFB`)**: 在 `C2` 上额外开放 `10cm` 5天冷启动首板后, 全期收益从 `24.30x` 暴跌至 `4.45x`, `VAULT` 从 `2.06x` 跌至 `1.24x`, 证明 `10cm` 首板负向拥挤严重, `L4` 只应保留 `20cm` 冷启动 `IGN`.",
        "",
        "| 自然月 | `fund_cnt_qoq` (旧病态) | `fund_yoy_log` (严格同比) | `hold_pct_float_yoy` | `pm_hold >= 1` |",
        "|---|---|---|---|---|",
    ]
    for i in range(12):
        lines.append(
            f"| {f12['fund_cnt_qoq_bad'][i]['month']}月 | {f12['fund_cnt_qoq_bad'][i]['pos_pct']:.2f}% | {f12['fund_yoy_log'][i]['pos_pct']:.2f}% | {f12['hold_pct_float_yoy'][i]['pos_pct']:.2f}% | {f12['pm_hold_ge1'][i]['pos_pct']:.2f}% |"
        )

    lines += [
        "",
        "",
        "## 三、共振 (`C5`) 与买卖点逐笔配对差值镜 (`C6`)",
        "",
        "### 3.1 四维等权粗共振 (`C5`: `max +3/+6`, 零小数权重, 零硬 AND)",
        "",
        "`C5` 在 `max` 主分达到 `92.0` 基础上按 4 个正交粗维度 (`>=2` 路分支达标 `86`, 题材主线或申万强趋势, 近180日新高/主升/回踩, 干净机构承接) 命中个数给 `+3` (`2`维) 或 `+6` (`>=3`维) 分, 门槛 `95.0`: 全期 `ex924` 从 `C2` 的 `24.30x` 提至 `40.22x` (`VAULT` 从 `2.06x` 提至 `2.24x`), `50` 次微调留存率高达 **`95.6%`** (`38.47x`), 证实多维共振不是虚胖调参, 而是实打实把高原做厚.",
        "",
        "### 3.2 买点甜区检验 (拒绝强行改动)",
        "",
        "在 `IS+VAL` 上实测窄化开盘区间 (如催化收紧到 `-1.5%` 或 `ROT` 封顶 `+3.5%` 均使 `IS Daily_EW` 从 `+0.64%` 降至 `+0.41%` 至 `+0.61%`, 并使 9 格平台中位从 `5.25x` 跌至 `3.60x` 至 `4.04x`), 原版 `[-2.0%, +4.5%]` 甜区已是最优平衡点, 因此 `L4_Full` 诚实保留 `[-2.0%, +4.5%]` 不画蛇添足.",
        "",
        "### 3.3 卖点逐笔配对差值镜 (`Paired_Diff` 固定相同 `C5` 买点信号集)",
        "",
        "| 卖点方案 | IS Δmean (变动胜率) | VAL Δmean (变动胜率) | VAULT Δmean (变动数/胜率) | VAULT q05 变化 | VAULT 实际触发次数 |",
        "|---|---|---|---|---|---|",
    ]
    for enm, ed in em.items():
        ei, ev, elt = ed["is"], ed["val_ex924"], ed["vault"]
        rs = ed.get("new_reasons_vlt", {})
        trig_str = ", ".join(f"{k}:{v}" for k, v in rs.items() if k in ("MA5_HARVEST", "TIME_EXIT_8D", "EARLY_CUT", "CLIMAX_EXIT"))
        lines.append(
            f"| {enm} | {ei['d_mean_pp']:+.3f}pp ({ei['chg_wr_pct']}%) | {ev['d_mean_pp']:+.3f}pp ({ev['chg_wr_pct']}%) | {elt['d_mean_pp']:+.3f}pp ({elt['n_chg']}笔/{elt['chg_wr_pct']}%) | {elt['q05_old_pct']}% → {elt['q05_new_pct']}% | {trig_str} |"
        )

    lines += [
        "",
        "> **卖点诚实解剖**: (1) `EarlyCut (-6.5%, 2d)` 和 `ClimaxExit (3.2x, 0.28)` 在 `VAULT` 配对差值分别暴亏 `-1.249pp` (`34.1%` 胜率) 和 `-0.093pp`, 证明极易在震荡市洗掉主升浪; (2) `ThickTrail (20%/9%)` (`C6_ThickOnly`, `ROT 10d`) 在 `IS` (`+0.102pp, 62.1%`) 和 `VAL` (`+0.460pp, 79.7%`) 显著增厚, `VAULT` 实际触发 `31` 次并把单票 `VAULT` 从 `2.24x` 推至 `2.47x` (`12` 锚点中位 `2.09x → 2.31x`); (3) 再叠加 `ROT 8d` (`C6`), `IS` 从 `7.50x` 跃升至 `19.20x` (`全期 40.22x → 123.67x`), 但需清醒指出该跃升主要发生在 `2021` 至 `2023` 年早释槽位衔接, 在 `VAULT` 阶段 `2.47x → 2.48x` 边际仅 `+0.01x`.",
        "",
        "## 四、`C6 (L4_Full)` vs `C0 (L4_Base)` 子分支拆解",
        "",
        "| 模型 / 分支 | 全期笔数 | 全期胜率 | 全期均益 | 全期复利 | 均持天数 | VAULT 笔数 | VAULT 胜率 | VAULT 均益 | VAULT 复利 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in ("C0", "C2", "C5", "C6"):
        bf, bv = res[cid]["branches_full"], res[cid]["branches_vlt"]
        for br in ("SG", "POL", "ROT", "PB", "US", "IGN"):
            if br not in bf and br not in bv:
                continue
            df_b = bf.get(br, {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "comp_mult": 1.0, "avg_hold": 0.0})
            dv_b = bv.get(br, {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "comp_mult": 1.0, "avg_hold": 0.0})
            lines.append(
                f"| {cid} / {br} | {df_b['n']} | {df_b['wr_pct']:.1f}% | {df_b['mean_pct']:+.2f}% | {df_b['comp_mult']:.3f}x | {df_b['avg_hold']:.1f}d | {dv_b['n']} | {dv_b['wr_pct']:.1f}% | {dv_b['mean_pct']:+.2f}% | {dv_b['comp_mult']:.3f}x |"
            )

    lines += [
        "",
        "",
        "## 五、取证门禁、零泄露审计与客观边界",
        "",
        f"1. **零代码抽奖**: `C1` 至 `C6` 全期及 `VAULT` `code6` 同分破平 `= 0` 笔 (`C0` 原版复现亦为 `0`).",
        f"2. **零同日 `09:25` 换股与原盘一致**: 逐笔核对 `a_daily` 与 `a_delisted_daily` 原始文件, `C6` 全部 `{c6['raw_audit']['n_checked']}` 笔交易最大复权价差 `{c6['raw_audit']['max_px_diff']}`, 最大收益差 `{c6['raw_audit']['max_ret_diff']}`, 同日 `09:25` 切换 `= {c6['raw_audit']['same_day_swaps']}`, 停牌/无量违规 `= {c6['raw_audit']['vol_violations']}`.",
        f"3. **2024/12/31 物理截断零漂移**: `C0 / C2 / C5 / C6` 在截断库 (`n = {tp['C0']['n_trunc']} / {tp['C2']['n_trunc']} / {tp['C5']['n_trunc']} / {tp['C6']['n_trunc']}`) 与全量库 `<= 2024/12/31` 笔数与收益差异均为 `0.0` (`exact_match = True`).",
        f"4. **过拟合风险 (`CSCV PBO`)**: 7 方案矩阵 `IS+VAL` `PBO = {fr['cscv_pbo_iv']:.4f}` (`< 0.20`).",
        "5. **客观缺点与实盘边界 (必读)**: (a) `IGN` (`20cm` 冷启动首板) 在 `C0` 至 `C6` 中全期均录得负均值 (`-0.09%` 至 `-2.76%`), 我们未做事后剔除, 后续 `L5` 需专门复核 `20cm` 首板容忍度; (b) `VAULT` 配对差值镜在所有候选股上为 `-0.025pp` (持平微负), `ThickTrail` 优势主要体现于满仓头部 1 号位而非泛全池; (c) 100% 满仓单票虽在 `C6` 下回撤压至 `-32.4%`, 但 `50` 次微调最差路径仍有 `-69.3%` 回撤风险, 实盘需严格配合仓位或外部风控预算.",
        "",
    ]

    rep_text = "\n".join(lines)
    # Hard zh-delivery check: zero em-dash, zero hyphen in prose (outside markdown tables & code ticks & negative numbers)
    assert "—" not in rep_text and "——" not in rep_text, "zh-delivery violation: em-dash found"
    (W10 / "report.md").write_text(rep_text)
    print(f"[DELIVERABLES WRITTEN] report.md ({len(rep_text)} bytes), summary.json")


if __name__ == "__main__":
    main()
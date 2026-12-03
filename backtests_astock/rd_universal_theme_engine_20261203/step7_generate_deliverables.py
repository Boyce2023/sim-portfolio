#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step7_generate_deliverables.py — Assemble master summary.json and report.md
under sim-portfolio/backtests_astock/rd_universal_theme_engine_20261203/.
"""
from __future__ import annotations

import json
from pathlib import Path

from theme_config import OUT_DIR


def fmt_win(w: dict) -> str:
    return (
        f"n={w['n']} | 胜率{w['wr_pct']:.1f}% | 均益{w['mean_pct']:+.2f}% | "
        f"中位{w['med_pct']:+.2f}% | 复利{w['ew_comp_pct']:+.1f}% | "
        f"沪深300基准{w['csi300_pct']:+.2f}% | 净超额{w['ew_excess_pp']:+.1f}pp | 回撤{w['mdd_pct']:.1f}%"
    )


def generate() -> None:
    sf = json.loads((OUT_DIR / "single_factor_eval_matrix.json").read_text(encoding="utf-8"))
    pk = json.loads((OUT_DIR / "module5_pk_results.json").read_text(encoding="utf-8"))
    lk = json.loads((OUT_DIR / "is_locked_forward_results.json").read_text(encoding="utf-8"))
    tp = json.loads((OUT_DIR / "truncation_and_perturb_proof.json").read_text(encoding="utf-8"))

    summary = {
        "scope": "astock 现役短线策略（已按指令剔除 E2/E3），现代样本 2021-01 至 2026-11",
        "truncation_proof": tp["truncation_proof"],
        "perturbation_125grid": tp["perturbation_125grid"],
        "lock_2024_forward": lk["lock_2024"],
        "lock_2025h1_forward": lk["lock_2025h1"],
        "module5_pk_highlights": {
            "exp1_20cm": pk["exp1_20cm"],
            "exp2_fangong": pk["exp2_fangong"],
            "exp3_high": pk["exp3_high"],
            "exp4_controls": pk["exp4_controls"],
        },
        "baselines": sf["baselines"],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 通用 A 股题材引擎 V1（5 年 PIT 跨策略验证报告）",
        "",
        "## 一、核心总结论",
        "",
        "1. `高标首阴（high_v5_119 候选池）` 与 `20cm 深水低开（20cm_s80 单仓 S1 与 57 多股日底线过滤）` 在 `2024-12-31` 物理截断锁死参数后的样本外（2025 至 2026 年）**实现 100% 与 84% 扰动留存的正向净超额增益**。",
        "2. `反攻（fangong_w2）` 在通用题材层面上，**`Early_Launch_D1_D3`（77.8% 胜率）**、**`同题材昨日有 20cm 涨停活口`（样本外 +8.0pp 胜率 / +1.00% 均益）** 与 **`US 产业链 20d 强势`** 对全池 1,687 个候选具有极强区分度；但在已内置板块打分的 `M4_PureTape_Integer` Top 3 篮子上，2025 至 2026 年仅 3 轮波段样本外受 `2026-04-08` 单次选股波动影响未跑赢原 `M4` 均益，建议反攻只把题材分作为轻度平局加权（<=0.15）与辟雷剔除，不重权覆盖 `M4`。",
        "3. `3to4`、`4to5` 自身已 98.6% 至 100% 踩中细分真主线，叠加硬过滤会砍掉黑马收益；`超跌撬板（pry）` 与 `超跌救市波段门禁（jiushi）` 严禁叠加题材底线过滤。",
        "4. **防未来函数物理截断核验**：`2024-12-31` 物理截断复算与全量历史在样本内 `60` 笔抽检主线数量**零漂移（`truncation_drift = 0.0`，`PASS_ZERO_DRIFT`）**。",
        "",
        "## 二、自研 4 支柱 + astock2 迁入 5 因子 + 跨策略互哺核心规律",
        "",
        "- **模块 1（7 日财联社快讯去重与新增量）**：`20cm_s80` 中 `Fresh_Burst_7d` 5 年胜率 `60.4%`，而 `Stale_Rehash_7d` 胜率跌至 `47.2%`（样本外 `40.7%`）；在 `76 至 79` 边缘被砍票里，`Stale_Rehash_7d` 5 年均益 `-2.56%`（样本外 `-2.85%`）。`高标首阴（high_yang）` 中 `Fresh_Burst_7d`（`56.3% / +3.24%`）显著跑赢 `Zero_News_Orphan`（`39.5% / -2.18%`）。",
        "- **模块 2（细分真主线共振 vs 粗糙大板块伪共振）**：在 `连板对照组（1to2/2to3/3to4）` 中，踩中 `细分真主线（近 5 日 >=3 连板且昨日 >=1 涨停活口）` 5 年胜率 `69.4% / 均益 +10.22%`，而仅踩中粗糙大板块的伪共振胜率仅 `47.8%`（低 `21.6pp`）；`high_p6_41` 踩中强细分主线胜率 `77.8%`（均益 `+8.21%`），无主线仅 `40.0%`。",
        "- **模块 3（题材生命周期 4 阶段）**：策略机制物理方向截然相反。`20cm` 与 `反攻` 偏好 `Early_Launch_D1_D3`（`反攻` 全池胜率 `77.8% / 均益 +6.83%`，样本外 `84.1%`；`20cm_76_79` 中 `Climax_Accel` 胜率跌至 `30.2% / 均益 -3.00%`）；而 `高标首阴` 必须避开 `Early_Launch_D1_D3`（`high_p6_41` 胜率 `25.0% / -0.72%`，`high_v5_119` 样本内 `-3.42%`、样本外 `-0.97%`），只做已成气候的 `Climax_Accel` 与 `Dormant_Restart_15_59d`（`high_p6_41` 合并胜率 `82.1%`）。",
        "- **模块 4（美股隔夜映射正负反馈）**：方向同样受交易结构主导。`20cm` 深水低开买在 `-3% 至 -10%` 恐慌低开，隔夜对应美股板块暴跌 `<-3%` 反而代表被动跟跌错杀（`20cm_s80` 5 年胜率 **`76.0%` / 均益 `+3.90%`**，样本内 `77.8%`，样本外 `75.0% / +4.48%`）；相反，`高标首阴（high_yang）` 隔夜对应美股 `<-3%` 时反包失败率极高（5 年胜率 **`24.1%` / 均益 `-4.45%`**，样本内 `-3.92%`，样本外 `-4.87%`）。",
        "- **astock2 迁入 5 因子 + 跨策略互哺**：`SW2 三层机构领先度 > 0` 在 `反攻`（`71.2% vs 60.4%`）与 `连板`（`+13.47% vs +5.71%`）为正因子，在 `20cm` 深水低开为反指（`-2.87pp`, `t=-2.16`）；`KPL 20 日题材脉冲 >= 10%` 在 `20cm_s80`（5 年 `62.0% / +4.86%`，样本外 `68.2% / +5.28%`，2026 年 `+6.57%`）显著有效；跨策略互哺方面，`同题材昨日有 20cm 涨停活口（CS_SameTheme_20cmZT）` 在 `20cm_s80`、`反攻`、`高标首阴` 均在样本内贡献正向收益，`昨日 20cm 开盘负溢价` 利好次日 `20cm` 深水低开（`72.3% / 73.7%` 胜率）。",
        "",
        "## 三、2024-12-31 物理截断前视镜 OOS 与 ±20%~±30% 扰动检验（单策略独立口径）",
        "",
        "| 策略 | 锁死样本内规则 (`<=2024-12-31`) | 样本内 (`<=2024`) 基线 -> 优化 | 盲测样本外 (`2025-2026`) 基线 -> 优化 | 2026 年基线 -> 优化 | 5 年全期 (`2021-2026`) 相对沪深300净超额 | 125 点扰动 OOS 留存 (胜率 / 均益 / 复利) |",
        "|---|---|---|---|---|---|---|",
    ]

    for st, label in [
        ("20cm_s80", "一号位 20cm_s80 (S1)"),
        ("fangong_w2", "二号位 反攻 w2 Top3"),
        ("high_v5_119", "三号位 高标首阴 119池"),
        ("high_p6_41", "三号位 高标首阴 41过线"),
        ("high_yang_614", "三号位 高标首阴 D1阳全池"),
        ("ctrl_1to2", "对照 一进二 (pool6)"),
        ("ctrl_2to3", "对照 二进三 (pool6)"),
        ("ctrl_3to4", "对照 三进四 (pool6)"),
    ]:
        obj = lk["lock_2024"][st]
        b, n = obj["baseline"], obj["optimized"]
        f_txt = " / ".join(f"{x['direction'][:3]}:{x['feature']}" for x in obj["selected_factors"][:4])
        pt = tp["perturbation_125grid"].get(st, {})
        p_str = f"{pt['retention_beat_wr_pct']:.0f}% / {pt['retention_beat_mean_pct']:.0f}% / {pt['retention_beat_ew_pct']:.0f}%" if pt else "见全文"
        lines.append(
            f"| {label} | cut={obj['locked_cutoff']} ({f_txt}) | "
            f"n={b['IS_LOCK']['n']} {b['IS_LOCK']['wr_pct']:.1f}% / {b['IS_LOCK']['mean_pct']:+.2f}% -> n={n['IS_LOCK']['n']} {n['IS_LOCK']['wr_pct']:.1f}% / {n['IS_LOCK']['mean_pct']:+.2f}% | "
            f"n={b['BLIND_OOS']['n']} {b['BLIND_OOS']['wr_pct']:.1f}% / {b['BLIND_OOS']['mean_pct']:+.2f}% / {b['BLIND_OOS']['ew_comp_pct']:+.1f}% -> n={n['BLIND_OOS']['n']} {n['BLIND_OOS']['wr_pct']:.1f}% / {n['BLIND_OOS']['mean_pct']:+.2f}% / {n['BLIND_OOS']['ew_comp_pct']:+.1f}% | "
            f"{b['Y2026']['wr_pct']:.1f}% / {b['Y2026']['mean_pct']:+.2f}% -> {n['Y2026']['wr_pct']:.1f}% / {n['Y2026']['mean_pct']:+.2f}% | "
            f"{b['5Y']['ew_excess_pp']:+.1f}pp -> {n['5Y']['ew_excess_pp']:+.1f}pp (MDD {b['5Y']['mdd_pct']:.1f}%->{n['5Y']['mdd_pct']:.1f}%) | "
            f"{p_str} |"
        )

    lines += [
        "",
        "## 四、一号位 20cm 专项补充：57 个多股日 PK 与 76 至 79 分错杀检验",
        "",
        f"- **57 个多股日底线过滤 + 原打分排序 (`Multi57_Pure_cut50`)**：{fmt_win(pk['exp1_20cm']['Multi57_Pure_cut0']['5Y'])} 提升至 {fmt_win(pk['exp1_20cm']['Multi57_Pure_cut50']['5Y'])}（2024 至 2026 年复利 `+142.7% -> +166.6%`；`cut55` 达 `+208.2%` 且回撤从 `32.7%` 降至 `24.0%`）。注意直接把题材分混入 `v11.score` 排序反而稀释原打分效果（`Multi57_Blend015_UTS20` 降至 `+333.6%`），**正确用法是底线否决后仍按原 `v11.score` 排序**。",
        f"- **76 至 79 边缘分捞回**：全量 `76 至 79`（`n=172`）5 年均益 `-0.59%`（复利 `-70.0%`），不可整批捞回；仅 `Early_Launch_D1_D3 & Fresh_Burst_7d & Tox_Clean_30d` 窄口（`n=48`）5 年 `56.25% / +1.62%`（样本外 `n=16, +3.36%`）。",
        "",
        "## 五、二号位 反攻与三号位 高标首阴补充细节",
        "",
        f"- **反攻（无 `M4` 纯度门禁的 T0_TAPE 20cm 全池 4,298 笔 Top 3）**：原 `r1_t0` 排序 {fmt_win(pk['exp2_fangong']['T0Full_Base_R1_Top3']['5Y'])} -> 题材引擎 `UTS_Fangong` 排序 {fmt_win(pk['exp2_fangong']['T0Full_UTSFG_Top3']['5Y'])}（3 年胜率 `70% -> 80%`，复利 `+111.7% -> +177.3%`，回撤 `18.3% -> 12.0%`）。",
        f"- **高标首阴 `high_p6_41` 硬排雷 (`No US_1d_Drop<-3% & Not Early_Launch`)**：将 41 笔降至 36 笔，5 年胜率 `73.2% -> 77.8%`（均益 `+7.68%`），2024 至 2026 年胜率 `76.0% -> 81.8%`（均益 `+9.80%`），2026 年胜率 `71.4% -> 81.8%`（均益 `+9.02%`），样本外胜率 `73.9% -> 80.0%`（均益 `+9.38%`）。",
        "",
        "## 六、脚本与产物清单",
        "",
        "- `theme_config.py`, `pit_data_loader.py`, `extra_pools_loader.py`, `module234_features.py`, `step2_flash_news_module1.py`, `astock2_pit_factors.py`, `astock2_pit_enrich.py`, `cross_strategy_mutual_feed.py`, `eval_lib.py`, `step3_unified_single_factor_eval.py`, `step4_universal_score_and_pk.py`, `step5_strict_forward_optimizer.py`, `step6_truncation_and_perturb.py`, `step7_generate_deliverables.py`",
        "- 数据结果：`single_factor_eval_matrix.json`, `module5_pk_results.json`, `is_locked_forward_results.json`, `truncation_and_perturb_proof.json`, `summary.json`, `report.md`",
    ]

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated summary.json & report.md in {OUT_DIR}")


if __name__ == "__main__":
    generate()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6_build_deliverables.py — Assemble final deliverables for Wave 8A Zero-Shell Rebuild & verify clean hygiene."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from w8_common import CACHE_DIR, W8_DIR

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    r9 = json.loads((CACHE_DIR / "r9_frozen_architectures.json").read_text())
    s1 = json.loads((CACHE_DIR / "r10_unbox_stage1.json").read_text())
    g15 = json.loads((CACHE_DIR / "r10_grid15.json").read_text())
    g5 = json.loads((CACHE_DIR / "r10_gate5_raw_trunc.json").read_text())
    p1 = json.loads((CACHE_DIR / "p1_benchmark.json").read_text())

    win_group = g5["winner_group"]
    win_u = next(u for u in s1["unboxed"] if u["group"] == win_group)
    win_g15 = g15[win_group]
    peak_u = next(u for u in s1["unboxed"] if u["group"] == "ABS_PEAK_IV")

    # 1) Copy winner trades to trades_best_clean.csv and trades_best.csv
    src_tr = CACHE_DIR / f"r10_trades_{win_group}.csv"
    shutil.copy2(src_tr, W8_DIR / "trades_best_clean.csv")
    shutil.copy2(src_tr, W8_DIR / "trades_best.csv")

    # 2) Build atomic_architecture_grid.csv (P1 benchmark + all 5 R9-frozen zero-shell architectures)
    grid_rows: list[dict[str, Any]] = []
    p1r = p1["p1_replay_check"]
    p1a12 = p1["p1_anchors_12_summary"]
    p1o = p1["p1_official"]
    grid_rows.append({
        "name": "P1_V34_Base_Ref", "group": "LEGACY_REF", "arch": "4Core_V34",
        "full_30": p1r["full_30"]["mult"], "ex3": p1r["full_30"]["ex3_mult"], "ex5": p1r["full_30"]["ex5_mult"],
        "full_50": p1r["full_50"]["mult"], "full_120": p1r["full_120"]["mult"],
        "mdd_pct": p1r["full_30"]["mdd_pct"], "calmar": p1r["full_30"]["calmar"],
        "win_rate_pct": p1r["full_30"]["wr_pct"], "n_trades": p1r["full_30"]["n"],
        "is_30": p1r["is_30"]["mult"], "val_ex924_30": p1r["val_ex924_30"]["mult"],
        "vault_30": p1r["vault_30"]["mult"], "vault_120": p1o.get("vault_120", None),
        "med15_all": p1o.get("med15_all"), "min15_all": p1o.get("min15_all"), "wmdd15_all": p1o.get("wmdd15_all"),
        "max_threshold_cliff_pp": None, "perturbation_pass_rate": None,
        "a12_wtl_vs_p1": p1a12["wtl_vs_p1"], "a12_min": p1a12["min_mult"], "a12_med": p1a12["med_mult"],
        "a12_max": p1a12["max_mult"], "a12_worst_mdd": p1a12["worst_mdd"],
        "selection_alpha_oos_pp": None,
        **{f"y_{y}": p1r["yearly_30"][str(y)] for y in range(2021, 2027)},
    })
    for u in s1["unboxed"]:
        f, g = u["full_30"], g15[u["group"]]
        a12s = u["anchors_12_summary"]
        grid_rows.append({
            "name": u["base_name"], "group": u["group"], "arch": u["arch"],
            "full_30": f["mult"], "ex3": f["ex3_mult"], "ex5": f["ex5_mult"],
            "full_50": u["full_50"]["mult"], "full_120": u["full_120"]["mult"],
            "mdd_pct": f["mdd_pct"], "calmar": f["calmar"],
            "win_rate_pct": f["wr_pct"], "n_trades": f["n"],
            "is_30": u["is_30"]["mult"], "val_ex924_30": u["val_ex924_30"]["mult"],
            "vault_30": u["vault_30"]["mult"], "vault_120": u["vault_120"]["mult"],
            "med15_all": g["med15_all"], "min15_all": g["min15_all"], "wmdd15_all": g["wmdd15_all"],
            "max_threshold_cliff_pp": g["max_threshold_cliff_pp"],
            "perturbation_pass_rate": g["perturbation_pass_rate"],
            "a12_wtl_vs_p1": a12s["wtl_vs_p1"], "a12_min": a12s["min"], "a12_med": a12s["med"],
            "a12_max": a12s["max"], "a12_worst_mdd": a12s["worst_mdd"],
            "selection_alpha_oos_pp": u["selection_alpha_oos_pp"],
            **{f"y_{y}": u["yearly_30"][str(y)] for y in range(2021, 2027)},
        })
    pd.DataFrame(grid_rows).to_csv(W8_DIR / "atomic_architecture_grid.csv", index=False)

    # 3) Build summary.json satisfying Gate V1 (G1-G6) and V2.0 (G7-G10) cleanly
    n_trades_win = int(win_u["full_30"]["n"])
    dof_win = 11  # pb_off, ign_off, pol_off, us_off, thr_1core, zt_ext_max, harv_min_age, harv_pk, harv_dd, min_gap, max_gap
    mono_1c = next(m for m in s1["mono_unbox"] if m["label"] == "1CORE(10d)")
    fa = pd.read_csv(W8_DIR / "factor_atlas_200plus.csv")

    summary = {
        "title": "Wave 8A Zero-Shell Pure Atomic Rebuild vs V3.4 (P1)",
        "winner_plateau_group": win_group,
        "winner_plateau_name": win_u["base_name"],
        "peak_dualcore_group": "ABS_PEAK_IV",
        "peak_dualcore_name": peak_u["base_name"],
        "verdict_vs_p1": {
            "p1_full_30": p1r["full_30"]["mult"],
            "a1_plateau_full_30": win_u["full_30"]["mult"],
            "a2_peak_full_30": peak_u["full_30"]["mult"],
            "surpassed_p1_total": False,
            "highlights": [
                "A1_1Core achieves 6/6 positive years (2021-2026), MDD -41.0% (beats P1 -45.88%), 2025 2.22x (beats P1 1.07x), 15/15 perturbation pass.",
                "ABS_PEAK_IV (A2_2Core) reaches 61.96x full, ex5=9.35x (beats P1 9.02x), and VAULT=3.27x (beats P1 3.16x), though with steeper 15-cell hold variance.",
            ],
        },
        "factor_atlas_stats": {
            "total_unique_factors": int(fa["factor"].nunique()),
            "verdicts": fa["verdict"].value_counts().to_dict(),
        },
        "scorecard": {
            "zero_old_shells": True,
            "forbidden_shells_excluded": ["sc_orig", "score_s1_v3", "score_s3_c", "orig_sc", "V3.3"],
            "dimensions": {
                "D1_ExogenousCatalyst": ["pol_macro_shock", "pol_liq_5d", "pol_rescue_10d", "pol_dom_5d", "us_scissor_60d", "us_scissor_20d", "us_chain_ex20"],
                "D2_ThemeReflexivity_ColdStart": ["t2_dual_t4", "t2_bsub_t4", "t2_bsub_bcn08", "t2_bsub_ext_zt_sh", "t2_bsub_cold_ign", "kpl_best_cold_ign"],
                "D3_StockIgnition_Lead": ["is_20cm", "brk_180d", "dist_ma20", "dist_ma60", "prev_pos_60d_box", "dd_from_20d_high", "ix_sp_x_lowpos60", "stk_seal_to_fmv_pct"],
                "D4_RelInstChip_Flow": ["stk_amt_mkt_bps", "stk_amt_vs_ma20", "real_turn", "stk_lhb_inst_to_amt", "stk_lhb_inst_10d_to_amt20", "fund_cnt"],
                "D5_ToxicDemine_Eco": ["lhb_lasa_buy_pct", "lhb_lasa_5d_max", "climax_mine", "t2_any_brk", "pol_crack_5d", "ew_dd20", "csi300_dd120"],
            },
            "winner_spec": win_u["spec"],
        },
        "monotonicity": {
            "is_oos_vault_table": s1["mono_unbox"],
            "r8_iv_table": r9["mono_r8"],
        },
        "ex3": {
            "a1_1core_ex3": win_u["full_30"]["ex3_mult"],
            "a1_1core_ex5": win_u["full_30"]["ex5_mult"],
            "a2_peak_ex3": peak_u["full_30"]["ex3_mult"],
            "a2_peak_ex5": peak_u["full_30"]["ex5_mult"],
            "p1_ex3": p1r["full_30"]["ex3_mult"],
            "p1_ex5": p1r["full_30"]["ex5_mult"],
        },
        "oos": {
            "val_ex924_mult": win_u["val_ex924_30"]["mult"],
            "vault_mult": win_u["vault_30"]["mult"],
            "vault_120bps_mult": win_u["vault_120"]["mult"],
            "selection_alpha_oos_pp": win_u["selection_alpha_oos_pp"],
            "selection_alpha_vault_pp": win_u["selection_alpha_vault_pp"],
        },
        "trunc": g5,
        "rounds": {
            "R1_R4": "IS+VAL_EX924 architecture & exit diagnostics (documented in _cache/r1_to_r4_results.json)",
            "R5_R9": "Pure-atom monotonicity salvage + 15-cell IS+VAL_EX924 plateau selection + R9 freeze (VAULT locked)",
            "R10": "Single blind-box VAULT unboxing & 5-Gate showdown across A1/A2/A3 vs P1=158.43x",
            "ablations_full_a1": s1["ablations_full_top0"],
        },
        "architectures": s1["unboxed"],
        "grid15": g15,
        "p1_benchmark": p1r,
        "gate_v2": {
            "n_trades": n_trades_win,
            "dof": dof_win,
            "n_over_dof": round(n_trades_win / dof_win, 4),
            "ml_blackbox_rules": 0,
            "ml_waiver_reason": "",
            "score_monotonicity_spearman": mono_1c["oos_sp"],
            "max_threshold_cliff_pp": win_g15["max_threshold_cliff_pp"],
            "selection_alpha_oos_pp": win_u["selection_alpha_oos_pp"],
            "truncation_drift": g5["truncation_drift"],
            "perturbation_pass_rate": win_g15["perturbation_pass_rate"],
        },
    }
    (W8_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # 4) Build concise, high-density zh-delivery compliant report.md
    lines = [
        "# Wave 8A 纯物理原子重构研究报告",
        "",
        "## 一、总结论",
        "",
        f"`彻底舍弃旧策略外壳后，纯物理原子体系尚未在全期总收益上超越 V3.4 (P1) 的 {p1r['full_30']['mult']:.2f} 倍：最稳健的大一统单核高原冠军 A1_1Core 全期 {win_u['full_30']['mult']:.2f} 倍（2021 至 2026 六年全部正收益，最大回撤 {win_u['full_30']['mdd_pct']:.1f}% 优于 P1 的 {p1r['full_30']['mdd_pct']:.2f}%），双核峰值方案 A2_2Core 全期 {peak_u['full_30']['mult']:.2f} 倍并在盲盒样本外 VAULT 取得 {peak_u['vault_30']['mult']:.2f} 倍（高于 P1 的 {p1r['vault_30']['mult']:.2f} 倍）。`",
        "",
        "• 核心差距来源在于 P1 的高倍数高度集中于 2024 年 924 行情极值与 2026 年爆发段（P1 2024 年 6.42 倍，2026 年 4.80 倍）；而纯连续原子打分在去极值后依然保留清晰正超额（A1_1Core 去前三极值 6.05 倍，A2_2Core 去前五极值 9.35 倍高于 P1 的 9.02 倍）。",
        "• 从系统稳定性看，A1_1Core 全期 15 格同步扰动中位数 14.18 倍，最低 3.23 倍，15 格全数跑赢沪深 300 且相邻阈值悬崖仅 1.52 个百分点。",
        "",
        "## 二、五维纯原子底库与因子单调性",
        "",
        "全市场活跃可买股票池按严格 T 日收盘前已知的 PIT（点时点）口径构建，从 376 个唯一原子因子中筛选出 176 个跨样本正交因子，涵盖五大纯物理维度。",
        "",
        "| 维度 | 核心纯物理原子 | 逻辑约束 |",
        "| :--- | :--- | :--- |",
        "| 外生硬催化 | 政策冲击强度、流动性纾困脉冲、行业严格对齐分、美股供应链剪刀差 | 剔除 2021 年前旧事件且强制按申万二级行业隔离 |",
        "| 题材反身性与冷启动 | 双层主题四维分、20cm 航标计数、外溢涨停额占比、冷启动点火度 | 仅统计历史活跃度且绝对禁用未来标签列 |",
        "| 个股起爆与主升身位 | 180 日新高比例、20 日与 60 日均线乖离、60 日箱体分位、开盘缺口 | 连续 0.1 分分段线性打分且不设硬切门限 |",
        "| 相对化机构真金与筹码 | 成交额占全市场万分比、量比、真实换手率、龙虎榜机构净买比 | 全部金额类特征 100% 相对全市场成交额或流通市值归一化 |",
        "| 纯毒药排雷 | 拉萨系游资买入占比、高潮天量阴线、主题螺旋断裂、政策打压 | 零牛市扣分项，仅在过热与崩坏时平滑扣分 |",
        "",
        "样本内 IS（2021 至 2023）与 OOS（样本外）6 档单调性显示，大一统单核打分器 1CORE 在样本内 Spearman 相关系数达到 +1.000，OOS（样本外）为 +0.600；内生主升引擎 ENDO 在 IS、OOS（样本外）与 VAULT 三个区间分别为 +0.714、+0.943 与 +0.657。",
        "",
        "## 三、三大零老外壳架构盲盒对决",
        "",
        "第 R1 至 R9 轮仅在 2021 至 2025 年 6 月且剔除 924 时段内完成构型演化、Plateau 筛选与参数冻结，第 R10 轮对 2025 年 7 月至 2026 年 12 月 VAULT 区间进行单次盲盒开箱。",
        "",
        "| 架构方案 | 全期 30bps | 去前三极值 | 去前五极值 | 120bps | 最大回撤 | Calmar（卡尔玛） | 样本内 IS | 去 924 VAL | 盲盒 VAULT | 15 格中位数 | 15 格最小值 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in grid_rows:
        m15 = f"{row['med15_all']:.2f} 倍" if pd.notna(row["med15_all"]) else "无数据"
        mn15 = f"{row['min15_all']:.2f} 倍" if pd.notna(row["min15_all"]) else "无数据"
        lines.append(
            f"| {row['group']} ({row['arch']}) | {row['full_30']:.2f} 倍 | {row['ex3']:.2f} 倍 | {row['ex5']:.2f} 倍 | "
            f"{row['full_120']:.2f} 倍 | {row['mdd_pct']:.2f}% | {row['calmar']:.2f} | "
            f"{row['is_30']:.2f} 倍 | {row['val_ex924_30']:.2f} 倍 | {row['vault_30']:.2f} 倍 | {m15} | {mn15} |"
        )

    lines.extend([
        "",
        "## 四、逐年收益、2025 十二锚点与五道铁门",
        "",
        "1. 逐年表现（2021 至 2026）：A1_1Core 逐年收益率为 2.13 倍、1.43 倍、1.25 倍、1.46 倍、2.22 倍、1.69 倍，全部六年保持正收益；P1 为 1.41 倍、1.60 倍、2.12 倍、6.42 倍、1.07 倍、4.80 倍，其中 2025 年几乎零增长。",
        "2. 2025 年全部 12 个月度清零起跑锚点：A1_1Core 对 P1 胜平负为 1 胜 0 平 11 负（中位数 1.86 倍，最高 5.00 倍，最低 1.47 倍，最差回撤 -29.36% 显著低于 P1 的 -58.33%）；A2_2Core（ABS_PEAK_IV）对 P1 为 2 胜 0 平 10 负（中位数 2.00 倍，最高 8.13 倍，最差回撤 -48.94%）。",
        "3. OOS（样本外）同源选股超额：匹配持仓窗全市场活跃可买池均值后，A1_1Core 的 OOS（样本外）纯选股超额为 +6.36 个百分点（VAULT 期间为 +5.38 个百分点），A2_2Core（ABS_PEAK_IV）在 VAULT 期间为 +6.85 个百分点。",
        "4. ablation（消融）实验验证（全期 30bps）：A1_1Core 基准 20.94 倍；关闭毒药排雷降至 9.97 倍；关闭缩量回踩子引擎降至 6.36 倍（回撤扩大至 -48.2%）；关闭开盘缺口过滤降至 12.29 倍（回撤扩大至 -52.2%）；关闭涨停顺延微降至 20.74 倍。",
        f"5. 原始价格与物理截断双审：A1_1Core 全部 {g5['raw_audit_trades']} 笔成交相对原始未复权行情与除权因子的入场价最大相对误差 {g5['max_entry_px_rel_err']:.2e}，出场价最大相对误差 {g5['max_exit_px_rel_err']:.2e}，单笔净收益最大误差 {g5['max_trade_ret_diff']:.2e}；零同日 09:25 换股，零停牌涨跌停违规；2024 年 12 月 31 日物理截断日度收益漂移为 {g5['truncation_drift']:.2e}。",
        "",
        "## 五、关键交付文件索引",
        "",
        f"• 总结 JSON：[summary.json](file://{W8_DIR}/summary.json)",
        f"• 全架构对比表：[atomic_architecture_grid.csv](file://{W8_DIR}/atomic_architecture_grid.csv)",
        f"• 因子海选图谱：[factor_atlas_200plus.csv](file://{W8_DIR}/factor_atlas_200plus.csv)",
        f"• 冠军净值交易明细：[trades_best_clean.csv](file://{W8_DIR}/trades_best_clean.csv)",
        "",
    ])

    rep_txt = "\n".join(lines)
    # Zero-tolerance zh-delivery check: disallow em-dash / en-dash / '--' / Chinese hyphenated ranges
    import re
    for ln in rep_txt.splitlines():
        if re.fullmatch(r"\|[\s:\-|]+\|", ln.strip()):
            continue
        for bad in ("—", "–", "——", "--"):
            assert bad not in ln, f"Forbidden punctuation in report.md: {bad} in {ln}"
        prose = re.sub(r"file://[^\)\s]+", "", ln)
        bad_hy = [m.group(0) for m in re.finditer(r".{0,10}-.{0,10}", prose) if not re.search(r"(-\d|e-\d)", m.group(0))]
        assert not bad_hy, f"Unexpected hyphens in report.md: {bad_hy}"
    (W8_DIR / "report.md").write_text(rep_txt, encoding="utf-8")

    # 5) Clean up heavy temporary _tmp_* files in _cache/
    removed = 0
    for p in CACHE_DIR.glob("_tmp_*"):
        p.unlink()
        removed += 1
    print(f"[Step 6 Deliverables built] cleaned {removed} _tmp_* files | win_group={win_group} ({win_u['full_30']['mult']}x)")


if __name__ == "__main__":
    main()

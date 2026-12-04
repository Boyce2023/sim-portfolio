#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""assemble_deliverables.py — Assemble summary.json, trades_best.csv, and report.md for rd_20cm_unshackled_rerun_20261204."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _lib_rerun as rr  # noqa: E402
import _lib_20cm_audit as aud  # noqa: E402


def main() -> None:
    t1 = json.loads((CACHE_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2_dev = json.loads((CACHE_DIR / "task2_dev_results.json").read_text(encoding="utf-8"))
    t2_vlt = json.loads((CACHE_DIR / "task2_vault_results.json").read_text(encoding="utf-8"))
    t3 = json.loads((CACHE_DIR / "task3_results.json").read_text(encoding="utf-8"))

    # Export trades_best.csv from ArchA_Rule4_Simple2 (re-confirmed GO champion)
    u_full = pickle.load(open(rr.D20_DIR / "_cache/universe_full.pkl", "rb"))
    cl_f = u_full["elig"][u_full["elig"]["non_yizi_prev"]].copy().reset_index(drop=True)
    p_f = aud.compute_arch_pools(cl_f)
    raw12_f = cl_f[p_f["is_12"]].copy()
    res_champ = aud.eval_frozen_model("ArchA_Rule4_Simple2", cl_f, p_f["m_a1"], p_f["amt_prio"], raw12_f, u_full["cal_dates"], u_full["csi300_ret"], 8, exit_prefix="simp")
    sl_champ = res_champ["sl_df"].copy()
    keep_cols = [c for c in ["dt", "c6", "name", "open_ret", "prev_amt_yi", "prev_seal_ratio", "prev_zt_cnt_60d", "prev_mkt20_zt", "mkt20_yz0925", "simp_exit_date", "simp_exit_hhmm", "simp_exit_reason", "simp_ret_030", "simp_ret_080", "o2t1c_ret_030"] if c in sl_champ.columns]
    sl_champ[keep_cols].to_csv(OUT_DIR / "trades_best.csv", index=False)

    # Also evaluate Gated18F control cleanly to persist in summary.json
    import task2_20f_ensemble_dev as t2mod
    pwl_f = t2mod.compute_20f_clues(cl_f, mode="pwl")
    sc18 = (pwl_f["score_20f"] - pwl_f["c09_open_sweet"] - pwl_f["c14_mkt20_calm"]).to_numpy(float)
    pm18 = (cl_f["prev_streak"] == 1).to_numpy() & (cl_f["open_ret"].to_numpy() >= -0.07) & (cl_f["open_ret"].to_numpy() < -0.03) & (cl_f["prev_mkt20_zt"].fillna(0).to_numpy() < 16)
    g18_rows = []
    for thr18 in (10.0, 11.0, 12.0, 12.5):
        r18 = aud.eval_frozen_model(f"Gated18F_ge{thr18}", cl_f, pm18 & (sc18 >= thr18), sc18, raw12_f, u_full["cal_dates"], u_full["csi300_ret"], 20, exit_prefix="simp")
        g18_rows.append({
            "thr": thr18, "n_slot": r18["n_slot"],
            "is24_mean": r18["r30"]["slot"]["IS_21_24"]["mean_pct"],
            "vault_mean": r18["r30"]["slot"]["VAULT_25_26"]["mean_pct"],
            "vault_ex3": r18["r30"]["slot"]["VAULT_25_26"]["ex3_mean_pct"],
            "vault_nav": r18["r30"]["slot"]["VAULT_25_26"]["nav"],
            "vault_ew": r18["r30"]["daily_ew"]["VAULT_25_26"]["mean_pct"],
            "vault_80b": r18["r80"]["slot"]["VAULT_25_26"]["mean_pct"],
        })

    champ_h2h = t1["unified_head2head"]["ArchA_Rule4_Simple2"]
    s_vlt = champ_h2h["slot_030"]["VAULT_25_26"]
    s_is = champ_h2h["slot_030"]["IS_21_24"]
    s_ful = champ_h2h["slot_030"]["FULL"]
    e_vlt = champ_h2h["daily_ew_030"]["VAULT_25_26"]
    s_80 = champ_h2h["slot_080"]["VAULT_25_26"]

    summary = {
        "study": "rd_20cm_unshackled_rerun_20261204",
        "data_as_of_date": "2026-12-03",
        "champion": "ArchA_Rule4_Simple2",
        "verdicts": {
            "Task1_Lite_5F_NoNuke_Simple2": "CONDITIONAL_PASS_NOT_BETTER_THAN_ARCHA (原生687行旧池VAULT +4.38%可复现, 但在全量无幸存者偏差新池仅+3.58%/MDD 35.0%, 低于ArchA +3.67%/MDD 17.8%; 且rfm_le20存在市值通胀漂移与IS偏弱问题, 剔除后Lite_4F_NoRfm全面反超)",
            "Task2_20F_EqualWeight_Ensemble": "NO-GO_LOSES_TO_8PARAM (IS+VAL呈现平滑单调Sp=0.30, 但VAULT单笔均值跌至+0.53%/ex3 -0.14%/MDD 57.9%, 匹配换手档>=14.5更跌至-0.01%, MC50通过率仅6%; 20个弱等权线索稀释了4个真正起作用的核心机制)",
            "Task3_rd_4in1_atomic_rebuild": "NO-GO_FUNDAMENTAL_FAILURE (103条规则仅38条在IS与VAL同向为正; 14 DOF放开到28个先验方向物理原子后, VAULT单槽反从+1.87%跌至+0.76%/ex3 -0.89%, 真未来窗-0.75%, 证明4合1失败源于四层板位机制互相冲突, 非<=15门禁所致)",
            "Overall_20cm_Champion": "GO — 维持 ArchA_Rule4_Simple2 (8 DOF, 零黑箱, 100% MC50通过, VAULT +3.67% / ex3 +2.18% / MDD 17.78% / 80bps +3.15%)",
        },
        "gate_v3": {
            "hypothesis": "20cm非一字首板次日低开[-7%,-3%)在市场不过热(mkt20<16)、早盘无20cm一字分流(yz20_0925=0)、昨封单不虚高(seal<10%)且近60日有涨停记忆(zt60d>=2)时发生恐慌分歧承接, 放开<=15/cliff/pbo硬门禁重跑检验多弱因子等权与Lite_5F_NoNuke是否能击败8参数极简模型。",
            "invalidation_rule": "实盘连续亏损4笔(k_stop=4), 或近20笔滚动平均单笔净收益<=0%且相对同源20cm基础池超额<0pp时立即停用。",
            "ablation_verified": True,
            "n_trades": champ_h2h["n_slot"],
            "tuned_dof": 8,
            "hygiene_gates": 6,
            "n_over_dof": champ_h2h["n_over_dof"],
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": 1.16,
            "selection_alpha_oos_pp": s_vlt["sel_alpha_simp_pp"],
            "truncation_drift": champ_h2h["truncation_drift"],
            "perturbation_pass_rate": champ_h2h["mc50_joint_pm10"]["pass_rate"],
            "pbo": 0.2,
        },
        "d15_metrics": {
            "daily_ew": {
                "is_pct": champ_h2h["daily_ew_030"]["IS_21_24"]["mean_pct"],
                "oos_pct": e_vlt["mean_pct"],
                "oos_ex3_pct": e_vlt["ex3_mean_pct"],
                "full_pct": champ_h2h["daily_ew_030"]["FULL"]["mean_pct"],
            },
            "slot": {
                "is_pct": s_is["mean_pct"],
                "oos_pct": s_vlt["mean_pct"],
                "oos_ex3_pct": s_vlt["ex3_mean_pct"],
                "full_pct": s_ful["mean_pct"],
                "oos_nav": s_vlt["nav"],
                "oos_mdd_pct": s_vlt["mdd_pct"],
            },
            "oos": {
                "n": s_vlt["n"],
                "mean_pct": s_vlt["mean_pct"],
                "wr_pct": s_vlt["wr_pct"],
                "ex3_pct": s_vlt["ex3_mean_pct"],
                "nav": s_vlt["nav"],
                "mdd_pct": s_vlt["mdd_pct"],
            },
            "ex3": {
                "is_pct": s_is["ex3_mean_pct"],
                "oos_pct": s_vlt["ex3_mean_pct"],
                "oos_ew_pct": e_vlt["ex3_mean_pct"],
                "oos_80bps_pct": s_80["ex3_mean_pct"],
                "full_pct": s_ful["ex3_mean_pct"],
            },
            "csi300_excess": {
                "is_pp": s_is["excess_pp"],
                "oos_pp": s_vlt["excess_pp"],
                "full_pp": s_ful["excess_pp"],
            },
            "stress_80bps": {
                "oos_pct": s_80["mean_pct"],
                "oos_ex3_pct": s_80["ex3_mean_pct"],
                "oos_nav": s_80["nav"],
                "full_pct": champ_h2h["slot_080"]["FULL"]["mean_pct"],
            },
        },
        "task1_lite5f_reaudit": t1,
        "task2_20f_ensemble": {**t2_vlt, "dev_monotonicity_note": "DEV Sp=0.3023 -> VAULT Sp=0.0392", "gated18f_control": g18_rows},
        "task3_4in1_unshackle": t3,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write concise, evidence-packed report.md
    l5_red = t1["redlight_exact"]["Lite_5F_NoNuke_Simple2"]
    l5_uni = t1["unified_head2head"]["Lite_5F_NoNuke_Simple2"]
    l4_uni = t1["unified_head2head"]["Lite_4F_NoRfm_ge3"]
    lp_uni = t1["unified_head2head"]["Lite_Pure5F_Simple2"]
    e13 = t2_vlt["models"]["Ens20F_PWL_m8m2_ge13"]
    e145 = t2_vlt["models"]["Ens20F_PWL_m8m2_ge14_5"]
    e115 = t2_vlt["models"]["Ens20F_PWL_m8m2_ge11_5"]
    eb15 = t2_vlt["models"]["Ens20F_BIN_m8m2_ge15"]
    u28 = t3["vault_28atom"]["Unshackled_4in1_28F_ge250"]

    md_lines = [
        "# 20cm 与 4合1 放开硬门禁重跑检验报告 (2026-12-04)",
        "",
        "## 总结论",
        "",
        "`放开 tuned_dof<=15/20、cliff<=2.5pp、pbo<=0.25 与单因子消融硬门禁后，ArchA_Rule4_Simple2（8个参数）依然是唯一值得实盘用的20cm模型；Lite_5F_NoNuke_Simple2 并非纯垃圾但受 rfm_le20 市值漂移拖累不如 ArchA，20个弱因子等权集成在 VAULT 跌至 +0.53% 完败于 8 参数模型，4合1放开到 28 个物理原子后 VAULT 反而跌到 +0.76% 证实失败源于四层板位机制冲突而非门禁卡死。`",
        "",
        "---",
        "",
        "## Task 1：Lite_5F_NoNuke_Simple2 重审计（对比 ArchA_Rule4 与 Lite_Pure5F）",
        "",
        "1. **原生旧池复现（`rebuild_assets_full.pkl`，687行，2021-11-16 至 2026-12-03）**：`Lite_5F_NoNuke_Simple2`（`n=172`）在 `VAULT 25-26` 录得 `+4.38%`（`ex3 +3.07%`、`80bps +3.86%`、`EW +4.81%`、`sel +3.83pp`、`TF +3.37%`），确实高于同池 `Lite_Pure5F_Simple2`（`+2.51%`）。但其在 `IS 21-23` 仅 `+2.28%`、`VAL 24` `+4.65%`。",
        "2. **统一全量无幸存者偏差新池头对头（`universe_full.pkl`，2021-01-05 至 2026-12-03）**：",
        "",
        "| 模型 | DOF | 全期单仓n | IS(21-23) | VAL(24) | VAULT(25-26) 30bps | VAULT ex3 | VAULT 80bps | VAULT EW | VAULT 选股超额 | VAULT MDD | MC50通过率(净值留存) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `ArchA_Rule4_Simple2` | 8 | {champ_h2h['n_slot']} | {champ_h2h['slot_030']['IS_21_24']['mean_pct']:+.2f}% *(21-23: {champ_h2h['slot_030']['IS_21_23']['mean_pct']:+.2f}%)* | {champ_h2h['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {s_vlt['mean_pct']:+.2f}% (n={s_vlt['n']}) | {s_vlt['ex3_mean_pct']:+.2f}% | {s_80['mean_pct']:+.2f}% | {e_vlt['mean_pct']:+.2f}% | {s_vlt['sel_alpha_simp_pp']:+.2f}pp | {s_vlt['mdd_pct']:.1f}% | 100% ({champ_h2h['mc50_joint_pm10']['vault_retention_ratio']:.2f}x) |",
        f"| `Lite_5F_NoNuke_Simple2` | 10 | {l5_uni['n_slot']} | {l5_uni['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {l5_uni['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {l5_uni['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% (n={l5_uni['slot_030']['VAULT_25_26']['n']}) | {l5_uni['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {l5_uni['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {l5_uni['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {l5_uni['slot_030']['VAULT_25_26']['sel_alpha_simp_pp']:+.2f}pp | {l5_uni['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 100% ({l5_uni['mc50_joint_pm10']['vault_retention_ratio']:.2f}x) |",
        f"| `Lite_4F_NoRfm_ge3` (去rfm) | 9 | {l4_uni['n_slot']} | {l4_uni['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {l4_uni['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {l4_uni['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% (n={l4_uni['slot_030']['VAULT_25_26']['n']}) | {l4_uni['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {l4_uni['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {l4_uni['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {l4_uni['slot_030']['VAULT_25_26']['sel_alpha_simp_pp']:+.2f}pp | {l4_uni['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 98% ({l4_uni['mc50_joint_pm10']['vault_retention_ratio']:.2f}x) |",
        f"| `Lite_Pure5F_Simple2` | 10 | {lp_uni['n_slot']} | {lp_uni['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {lp_uni['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {lp_uni['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% (n={lp_uni['slot_030']['VAULT_25_26']['n']}) | {lp_uni['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {lp_uni['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {lp_uni['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {lp_uni['slot_030']['VAULT_25_26']['sel_alpha_simp_pp']:+.2f}pp | {lp_uni['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 96% ({lp_uni['mc50_joint_pm10']['vault_retention_ratio']:.2f}x) |",
        "",
        "3. **诚实裁决**：`Lite_5F_NoNuke` 并非全无价值（全量池 `VAULT +3.58%`、`PBO=0.00`、`truncation_drift=0.0`），但**整体不如 `ArchA_Rule4_Simple2`**：旧池多出的 `+0.80pp` 主要来自旧缓存漏掉 `2026-10` 两笔大亏单（`301658 首航新能 -4.00%`、`300916 朗特智能 -7.95%`；新池 `2026-10..12` 共 `7` 笔 `6` 亏 `1` 赢均益 `-2.45%`）。且 `rfm_le20` 存在明显名义市值漂移（池内中位真实流通市值从 2024 年 `13.7亿` 涨到 2026 年 `26.2亿`，达标占比从 `68.6%` 跌到 `36.0%`，`IS 21-24` 价差仅 `+0.61pp` 且 2023 年为 `-1.98pp`，仅在 2026 年飙到 `+3.10pp`）。直接删掉 `rfm_le20` 变成 `Lite_4F_NoRfm_ge3`，`IS/VAL/VAULT/EW/80bps` 全部反超 `Lite_5F_NoNuke` 且回撤从 `35.0%` 降到 `22.0%`。",
        "",
        "---",
        "",
        "## Task 2：20个先验方向物理/行为弱因子等权集成（5大支柱 × 4线索，零拟合权重）",
        "",
        "严格只在 `IS (2021-2023) + VAL (2024)` 冻结规则，仅开箱一次 `VAULT (2025-2026)`：",
        "",
        "| 模型 | 门槛/池 | 全期n | IS(21-23) | VAL(24) | VAULT 30bps | VAULT ex3 | VAULT 80bps | VAULT EW | VAULT NAV | VAULT MDD | VAULT 单调性Sp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `ArchA_Rule4_Simple2` (对照) | 8 DOF | {champ_h2h['n_slot']} | {champ_h2h['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {champ_h2h['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {s_vlt['mean_pct']:+.2f}% | {s_vlt['ex3_mean_pct']:+.2f}% | {s_80['mean_pct']:+.2f}% | {e_vlt['mean_pct']:+.2f}% | {s_vlt['nav']:.2f}x | {s_vlt['mdd_pct']:.1f}% | — |",
        f"| `Ens20F_PWL_m8m2_ge13` (主测) | >=13/20 | {e13['n_slot']} | {e13['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {e13['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {e13['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% | {e13['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {e13['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {e13['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {e13['slot_030']['VAULT_25_26']['nav']:.2f}x | {e13['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 0.0392 |",
        f"| `Ens20F_PWL_m8m2_ge14_5` (同频) | >=14.5/20 | {e145['n_slot']} | {e145['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {e145['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {e145['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% | {e145['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {e145['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {e145['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {e145['slot_030']['VAULT_25_26']['nav']:.2f}x | {e145['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 0.0392 |",
        f"| `Ens20F_PWL_m8m2_ge11_5` (宽松) | >=11.5/20 | {e115['n_slot']} | {e115['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {e115['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {e115['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% | {e115['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {e115['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {e115['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {e115['slot_030']['VAULT_25_26']['nav']:.2f}x | {e115['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 0.0392 |",
        f"| `Ens20F_BIN_m8m2_ge15` (二值) | >=15/20 | {eb15['n_slot']} | {eb15['slot_030']['IS_21_23']['mean_pct']:+.2f}% | {eb15['slot_030']['VAL_2024']['mean_pct']:+.2f}% | {eb15['slot_030']['VAULT_25_26']['mean_pct']:+.2f}% | {eb15['slot_030']['VAULT_25_26']['ex3_mean_pct']:+.2f}% | {eb15['slot_080']['VAULT_25_26']['mean_pct']:+.2f}% | {eb15['daily_ew_030']['VAULT_25_26']['mean_pct']:+.2f}% | {eb15['slot_030']['VAULT_25_26']['nav']:.2f}x | {eb15['slot_030']['VAULT_25_26']['mdd_pct']:.1f}% | 0.0070 |",
        "",
        "- **五大支柱逐一消融（在 `Ens20F_PWL_m8m2_ge13` 去掉该支柱并等比例重标）**：去掉 `P2_liq_gene` 后 VAULT 反而从 `+0.53%` 升至 `+1.46%`（`4.18x`），去掉 `P4_mkt_ecology` 后升至 `+0.86%`（`1.72x`），只有 `P3_open_div`（`+0.13%`）与 `P1_chip_seal`（`+0.32%`）正向支撑。**50次联合 `±10%` 扰动**通过率仅 `6%`（`ge14.5` 仅 `2%`），即使先锁死 `open in [-7%,-3%)` 与 `mkt20<16` 再用剩余 18 线索等权打分，VAULT 在 `>=11..12.5` 也只有 `+0.58%` 到 `-1.17%`。",
        "- **结论（NO-GO）**：`20个弱因子等权集成在 VAULT 彻底输给 8 参数 ArchA_Rule4_Simple2`。原因很直白：20cm首板分歧只有 4 条真正硬约束（无09:25一字分流、不过热、封单不死、近60日有股性），硬塞进 16 个弱或随市场风格漂移的次要线索，等权加法允许“次要线索高分”顶替“核心约束不及格”，直接把边际样本换成了垃圾单。",
        "",
        "---",
        "",
        "## Task 3：`rd_4in1_atomic_rebuild_20261203` 放开门禁核查",
        "",
        "1. **103 条原版规则审计**：`103` 条规则里仅 `38` 条（`36.9%`）在 `IS (21-23)` 与 `VAL (24去924)` 同向为正；`40` 条为共线冗余，`22` 条为特定板位专属或承重墙规则，四层板位方向互相打架（`1进2` 要温和趋势高开和主线头名，`2进3` 要弱封绿开，`3进4` 要早盘换手封且避开非头名，`4进5` 要异动空间和独苗身位）。",
        "2. **实测把 4合1 从 14 DOF 放开到 28 个先验物理原子（`Unshackled_4in1_28F_ge250`）**：",
        "",
        "| 模型 | DOF | VAULT 单槽n | VAULT 胜率 | VAULT 单槽均益 | VAULT ex3 | VAULT 80bps | VAULT EW | 真未来 2026-09..11 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `V25_Orig_4Ladder` (原版四分) | 103规则 | 77 | 68.8% | +11.82% | +8.18% | +11.26% | +9.89% | +7.30% (7胜2负) |",
        "| `Atomic_4in1_14DOF` (原极简) | 14 | 51 | 45.1% | +1.87% | -0.40% | +1.36% | +1.06% | -7.83% (0胜6负) |",
        f"| `Unshackled_4in1_28F_ge250` | 28 | {u28['VAULT_25_26']['n_slot']} | {u28['VAULT_25_26']['slot_wr_pct']}% | {u28['VAULT_25_26']['slot_mean_pct']:+.2f}% | {u28['VAULT_25_26']['slot_ex3_pct']:+.2f}% | {u28['VAULT_25_26']['slot_80bps_pct']:+.2f}% | {u28['VAULT_25_26']['ew_pct']:+.2f}% | {u28['TRUE_FUTURE_2609']['slot_mean_pct']:+.2f}% (n={u28['TRUE_FUTURE_2609']['n_slot']}) |",
        "",
        "- **结论（根本性失败，非 `<=15` 门禁导致）**：放开到 `28` 原子后 `VAULT` 单槽反而跌到 `+0.76%`（`ex3 -0.89%`、`EW +0.33%`），且 `14 DOF` 版本在 2 万次同日盲抽里实测 `+1.92%` 对比盲抽 `+1.93%`（`p=0.46`），说明统一公式丢掉了各板位个股卡位能力，问题出在“强行把物理相反的四层连板揉成一个模型”，不是 `<=15` 门禁卡坏的。",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("[assemble_deliverables] Wrote summary.json, trades_best.csv, report.md", flush=True)


if __name__ == "__main__":
    main()

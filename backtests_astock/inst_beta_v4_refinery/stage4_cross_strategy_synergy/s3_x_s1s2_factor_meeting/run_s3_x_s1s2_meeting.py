#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Stage 4B Master Orchestrator: Cross-Strategy Factor Meeting (S3_V4_FINAL_SEALED x S1_upgraded / S2_upgraded).

Usage:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 /opt/homebrew/bin/python3.13 run_s3_x_s1s2_meeting.py --phase all
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 /opt/homebrew/bin/python3.13 run_s3_x_s1s2_meeting.py --phase finalize
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_common_s3 import (
    OUT_DIR,
    S3_A2_DIR,
    S3_SEAL_DIR,
    S3_W567A_DIR,
    STAGE4A_DIR,
    rss_mb,
    save_json,
)

if str(S3_W567A_DIR) not in sys.path:
    sys.path.insert(0, str(S3_W567A_DIR))


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def _run_py(script_name: str, args_list: list[str] | None = None) -> None:
    cmd = ["nice", "-n", "10", sys.executable, str(OUT_DIR / script_name)] + (args_list or [])
    p = subprocess.run(cmd, env=_sub_env(), check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Phase script {script_name} {args_list or []} exited with code {p.returncode}")


def _compute_a3_capital_sweep() -> list[dict]:
    """Exact NAV-level capital-blend diagnostics for S3_V4_FINAL_SEALED x S3_A2_Challenger."""
    import w567a_core as wc

    n_s3 = pd.read_parquet(S3_SEAL_DIR / "s3_v4_final_daily_nav.parquet")
    n_a2 = pd.read_parquet(S3_A2_DIR / "a2_s3_frontier_daily_nav.parquet")
    dates = n_s3["date"].astype(str).to_numpy()
    if "csi300_ret" in n_s3.columns:
        csi_ret = n_s3["csi300_ret"].to_numpy(np.float64)
    else:
        _, csi_ret, _ = wc.load_macro_and_benchmark(dates, cutoff_date=None)

    r_s3 = n_s3["ret"].to_numpy(np.float64)
    r_a2 = n_a2["ret"].to_numpy(np.float64)
    e_s3 = n_s3["exposure"].to_numpy(np.float64)
    e_a2 = n_a2["exposure"].to_numpy(np.float64)
    corr_full = round(float(np.corrcoef(r_s3, r_a2)[0, 1]), 4)

    rows = []
    for w in (1.00, 0.80, 0.75, 0.70, 0.60, 0.50, 0.00):
        r = w * r_s3 + (1.0 - w) * r_a2
        e = w * e_s3 + (1.0 - w) * e_a2
        w10 = wc._window_stats(dates, r, csi_ret, e, "2016-01-01", "2099-12-31")
        wis = wc._window_stats(dates, r, csi_ret, e, "2016-01-01", "2023-12-31")
        wo24 = wc._window_stats(dates, r, csi_ret, e, "2024-01-01", "2099-12-31")
        wo25 = wc._window_stats(dates, r, csi_ret, e, "2025-01-01", "2099-12-31")
        rows.append({
            "w_s3": round(w, 2),
            "w_a2": round(1.0 - w, 2),
            "daily_ret_corr": corr_full,
            "y10_ret_pct": round(w10["ret_pct"], 2),
            "y10_cagr_pct": round(w10["cagr_pct"], 2),
            "y10_mdd_pct": round(w10["mdd_pct"], 2),
            "y10_calmar": round(w10["calmar"], 3),
            "is_cagr_pct": round(wis["cagr_pct"], 2),
            "is_calmar": round(wis["calmar"], 3),
            "oos24_cagr_pct": round(wo24["cagr_pct"], 2),
            "oos24_mdd_pct": round(wo24["mdd_pct"], 2),
            "oos24_calmar": round(wo24["calmar"], 3),
            "oos25_cagr_pct": round(wo25["cagr_pct"], 2),
        })
    return rows


def _build_unified_ablation_table() -> pd.DataFrame:
    """Merge Dir A, Dir B1, and Dir B2 ablation tables without conflating CAGR vs window return units."""
    df_a = pd.read_csv(OUT_DIR / "_dir_a_ablation.csv")
    df_b1 = pd.read_csv(OUT_DIR / "_dir_b1_ablation.csv")
    df_b2 = pd.read_csv(OUT_DIR / "_dir_b2_ablation.csv")

    records: list[dict] = []
    for _, r in df_a.iterrows():
        records.append({
            "phase_dir": "Direction_A",
            "sub_direction": r["direction"],
            "target_strategy": "S3_MainTrendLeader",
            "config_id": r["config_id"],
            "family": r["family"],
            "is_locked": bool(r["is_locked"]),
            "status": r["status"],
            "metric_unit": "CAGR_pct",
            "n_trades": int(r["n_legs"]),
            "y10_ret_pct": float(r["y10_ret"]),
            "y10_cagr_pct": float(r["y10_cagr"]),
            "wr_pct": float(r["wr_pct"]),
            "mdd_pct": float(r["y10_mdd"]),
            "calmar_10y": float(r["y10_calmar"]),
            "is1623_cagr_pct": float(r["is_cagr"]),
            "is1623_ret_pct": None,
            "is1623_calmar": float(r["is_calmar"]),
            "oos2426_cagr_pct": float(r["oos24_cagr"]),
            "oos2426_ret_pct": None,
            "oos2426_calmar": float(r["oos24_calmar"]),
            "oos2526_cagr_pct": float(r["oos25_cagr"]),
            "oos2526_ret_pct": None,
            "bps80_10y_cagr_pct": float(r["bps80_10y_cagr"]),
            "bps80_10y_ret_pct": None,
            "ex_top2_10y_cagr_pct": float(r["ex_top2_10y_cagr"]),
            "ex_top2_10y_ret_pct": None,
            "era6_or_yrs": f"{int(r['era6_beat_csi_cnt'])}/6 eras ({int(r['yr11_beat_csi_cnt'])}/11 yrs)",
            "non_tmt_or_tmt": f"TMT={float(r['tmt_share_pct']):.1f}%",
            "note": str(r["note"]),
        })

    for _, r in df_b1.iterrows():
        records.append({
            "phase_dir": "Direction_B1",
            "sub_direction": "B1_S3_Into_S1_Upgraded",
            "target_strategy": "S1_PolicyBottom_Upgraded",
            "config_id": r["config_id"],
            "family": r["family"],
            "is_locked": bool(r["is_locked"]),
            "status": r["status"],
            "metric_unit": "WindowRet_pct",
            "n_trades": int(r["n_trades"]),
            "y10_ret_pct": float(r["ret_10y_pct"]),
            "y10_cagr_pct": None,
            "wr_pct": float(r["wr_10y_pct"]),
            "mdd_pct": float(r["mdd_10y_pct"]),
            "calmar_10y": float(r["calmar_10y"]),
            "is1623_cagr_pct": None,
            "is1623_ret_pct": float(r["is1623_ret_pct"]),
            "is1623_calmar": float(r["is1623_calmar"]),
            "oos2426_cagr_pct": None,
            "oos2426_ret_pct": float(r["oos2426_ret_pct"]),
            "oos2426_calmar": None,
            "oos2526_cagr_pct": None,
            "oos2526_ret_pct": float(r["oos2526_ret_pct"]),
            "bps80_10y_cagr_pct": None,
            "bps80_10y_ret_pct": float(r["ret_80bps_10y_pct"]),
            "ex_top2_10y_cagr_pct": None,
            "ex_top2_10y_ret_pct": float(r["ex_top2_10y_pct"]),
            "era6_or_yrs": "IS_WR=" + str(r["is1623_wr_pct"]) + "%",
            "non_tmt_or_tmt": "OOS_WR=" + str(r["oos2426_wr_pct"]) + "%",
            "note": str(r["note"]),
        })

    for _, r in df_b2.iterrows():
        records.append({
            "phase_dir": "Direction_B2",
            "sub_direction": "B2_S3_Into_S2_Upgraded",
            "target_strategy": "S2_SubBetaRotation_Upgraded",
            "config_id": r["config_id"],
            "family": r["family"],
            "is_locked": bool(r["is_locked"]),
            "status": r["status"],
            "metric_unit": "WindowRet_pct",
            "n_trades": int(r["n_trades"]),
            "y10_ret_pct": float(r["ret_10y_pct"]),
            "y10_cagr_pct": None,
            "wr_pct": float(r["wr_10y_pct"]),
            "mdd_pct": float(r["mdd_10y_pct"]),
            "calmar_10y": None,
            "is1623_cagr_pct": None,
            "is1623_ret_pct": float(r["is1623_ret_pct"]),
            "is1623_calmar": None,
            "oos2426_cagr_pct": None,
            "oos2426_ret_pct": float(r["oos2426_ret_pct"]),
            "oos2426_calmar": None,
            "oos2526_cagr_pct": None,
            "oos2526_ret_pct": float(r["oos2526_ret_pct"]),
            "bps80_10y_cagr_pct": None,
            "bps80_10y_ret_pct": float(r["ret_80bps_10y_pct"]),
            "ex_top2_10y_cagr_pct": None,
            "ex_top2_10y_ret_pct": float(r["ex_top2_10y_pct"]),
            "era6_or_yrs": str(r["csi300_beat_yrs"]) + " yrs",
            "non_tmt_or_tmt": "nonTMT=" + str(r["non_tmt_pct"]) + "%",
            "note": str(r["note"]),
        })

    df_all = pd.DataFrame(records)
    df_all.to_csv(OUT_DIR / "s3_x_s1s2_ablation_table.csv", index=False)
    return df_all


def _write_report(
    da: dict,
    db1: dict,
    db2: dict,
    a3_sweep: list[dict],
    trunc: dict,
    uda_s3: dict,
    verdict_obj: dict,
) -> None:
    """Write zh-delivery compliant Stage 4B report (zero hyphens/dashes in Chinese prose)."""
    lines: list[str] = []
    lines.append("# Stage 4B 跨策略因子见面终战报告（`S3_V4_FINAL_SEALED` × `S1_upgraded` / `S2_upgraded`）\n")
    lines.append("## 一、总结论与冷血裁决\n")
    lines.append(
        "`双盲终审总结论：方向 A（S1/S2 与 A2 Ballast 赋能 S3）全部三路及方向 B（S3 反向赋能 S1_upgraded 与 S2_upgraded）全部两路，在严格样本内锁参、OOS 样本外、±20% 权重高原与真滚动 Walk Forward 联合铁门下均未能全面净胜既有封板，五路一律冷血剪枝并维持三策略既有最强版本（S1 +3,027.4% / S2 +4,122.7% / S3 +2,701.3%）。`\n"
    )
    lines.append(
        f"* **物理一致性与硬件监控**：全部 5 路跨策略管线均通过独立子进程 `2024年12月31日` 物理硬截断验证（`max_abs_diff = {trunc['max_abs_diff']}`，`trade_mismatches = {trunc['trade_mismatches']}`）；"
        f"最终推荐交付 Stage 5 的三大策略中，`S3_V4_FINAL_SEALED` 在 Stage 4B 现场复跑 `v4_universal_double_audit.py` 六模块双审全部 `PASS`（`0 BLOCK / 0 WARN`），`S1_upgraded` 与 `S2_upgraded` 已在 Stage 4A 全部 `PASS`（`0 BLOCK / 0 WARN`）。全流程单进程峰值 RSS 最高 **`{verdict_obj['hardware_max_rss_mb']} MB`**（严格低于 `1.8 GB` 硬件上限）。\n"
    )

    lines.append("| 方向与子实验 | 靶点策略 | 裁决状态 | 样本内最强挑战者 | 核心死因与物理证据 |")
    lines.append("|---|---|---|---|---|")
    sv = da["sub_verdicts"]
    a1m = sv["A1_S2_Into_S3"]["top_metrics"]
    a2m = sv["A2_S1_PolPulse_Into_S3"]["top_metrics"]
    lines.append(
        f"| 方向 A1（`S2 → S3`） | `S3_V4_FINAL_SEALED` | `FALSIFIED_PRUNE_KEEP_SEALED` | `{sv['A1_S2_Into_S3']['top_is_challenger']}` | "
        f"IS CAGR `{a1m['is_cagr']}%` 低于基准 `34.65%`，10Y Calmar 由 `1.456` 降至 `{a1m['y10_calmar']}`，OOS24 CAGR `{a1m['oos24_cagr']}%` 低于基准 `45.00%` |"
    )
    lines.append(
        f"| 方向 A2（`S1 PolPulse → S3`） | `S3_V4_FINAL_SEALED` | `FALSIFIED_PRUNE_KEEP_SEALED` | `{sv['A2_S1_PolPulse_Into_S3']['top_is_challenger']}` | "
        f"底背离超跌因子与主线高动量冲突，IS CAGR `{a2m['is_cagr']}%` 与 OOS24 CAGR `{a2m['oos24_cagr']}%` 双双退化（10Y Calmar 降至 `{a2m['y10_calmar']}`） |"
    )
    lines.append(
        f"| 方向 A3（`S3 × A2 Ballast`） | `S3_V4_FINAL_SEALED` | `FALSIFIED_PRUNE_KEEP_SEALED` | `A3_Cap_S3xA2Chal__w80` / `w70` | "
        "资金层 `70/30` 虽将 10Y MDD 压至 `-20.77%` 且 10Y Calmar 升至 `1.587`，但 OOS24 CAGR 稀释至 `35.78%` 且 OOS24 Calmar `1.722` 低于基准 `1.755` |"
    )
    lines.append(
        f"| 方向 B1（`S3 → S1_upgraded`） | `FuseBurst__S2_PM_FUND__w15` | `FALSIFIED_PRUNE_KEEP_SEALED` | `{db1['top_is_challenger']}` / `w10` | "
        "`w10` 在样本内 `2016至2023` 与 `2024` 零换股，全部涨幅源自 `2026年7月21日` 单笔换股；`w15` 致 IS 胜率跌破门槛（`91.7%` 降至 `87.5%`，10Y 胜率 `92.2%`） |"
    )
    lines.append(
        f"| 方向 B2（`S3 → S2_upgraded`） | `C4_GlobalPolPulse__w30` | `FALSIFIED_PRUNE_KEEP_SEALED` | `{db2['top_is_challenger']}` | "
        "全 18 族无一同时胜出，IS 最强方案 OOS24 跌至 `+144.7%`（低于基准 `+168.8%`），OOS 最强 `SFCF21` 样本内跑输基准（`+1,465.9%` vs `+1,471.0%`） |\n"
    )

    lines.append("## 二、方向 A（`S1/S2 + A2 Ballast → S3`）复现与三路消融\n")
    bs3 = da["baseline_s3"]
    ba2 = da["baseline_a2"]
    lines.append(
        f"* **基准 100% 精准复现**：`S3_V4_FINAL_SEALED` 精确复现 `exact={da['s3_repro_exact']}`，"
        f"`10Y +{bs3['y10_ret']}%`（CAGR `{bs3['y10_cagr']}%`，MDD `{bs3['y10_mdd']}%`，Calmar `{bs3['y10_calmar']}`，"
        f"IS CAGR `{bs3['is_cagr']}%` / Calmar `{bs3['is_calmar']}`，OOS24 CAGR `{bs3['oos24_cagr']}%` / Calmar `{bs3['oos24_calmar']}`，`6/6` 时代跑赢沪深 300）。"
        f"`S3_A2_CHALLENGER` 精确复现 `exact={da['a2_repro_exact']}`，`10Y +{ba2['y10_ret']}%`（CAGR `{ba2['y10_cagr']}%`，MDD `{ba2['y10_mdd']}%`，Calmar `{ba2['y10_calmar']}`）。\n"
    )
    lines.append(
        "* **方向 A1 与 A2 失灵的供给侧解释**：S3 双轨已将申万一级动量与中立基本面加速高度耦合（Rail A / Rail B），"
        "再掺入 S2 横截面公募估值权重或 S1 深度超跌均值回归信号会模糊动量主线领先度，在全 20 个 IS 锁参族中无一在 IS 与 OOS 同步净胜，且全市场 Walk Forward 均为 `False`。\n"
    )
    lines.append("### 方向 A3（`S3_V4_FINAL_SEALED` × `A2_Challenger`）跨配比资本与槽位融合敏感性\n")
    lines.append(f"两轨日频收益全周期相关系数仅 **`{a3_sweep[0]['daily_ret_corr']}`**，槽位级强行合并会导致选股与风控信号互相踩踏（`A3_Slot_S3F_A2B_3G3B_H150` 虽在 IS 获高 Calmar `1.984`，但 OOS24 CAGR 暴跌至 `20.32%`）。资金层配比对照如下：\n")
    lines.append("| S3 权重 | A2 权重 | 10Y 总收益 | 10Y CAGR | 10Y MDD | 10Y Calmar | IS CAGR (Calmar) | OOS24 CAGR (Calmar) | OOS25 CAGR |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in a3_sweep:
        lines.append(
            f"| {row['w_s3']:.2f} | {row['w_a2']:.2f} | `+{row['y10_ret_pct']}%` | `{row['y10_cagr_pct']}%` | "
            f"`{row['y10_mdd_pct']}%` | `{row['y10_calmar']}` | `{row['is_cagr_pct']}% ({row['is_calmar']})` | "
            f"`{row['oos24_cagr_pct']}% ({row['oos24_calmar']})` | `{row['oos25_cagr_pct']}%` |"
        )
    lines.append("")
    lines.append(
        "`70/30` 融合虽将 10Y MDD 压至 `-20.77%` 并把 10Y Calmar 推升至 `1.587`，但付出了 10Y 收益下降 `805.5 pp` 且 **OOS 2024至2026 Calmar 反降（`1.722` < 基准 `1.755`）、OOS24 CAGR 缩水 `9.22 pp`** 的代价。"
        "由于 Stage 5 本身即负责在策略之间配置资金与压舱资产，在单一 S3 引擎内掺入低弹性轨属于降维稀释，故剪枝保留纯血 `S3_V4_FINAL_SEALED`。\n"
    )

    lines.append("## 三、方向 B（`S3` 顶级钢因子反向赋能 `S1_upgraded` 与 `S2_upgraded`）\n")
    b1b = db1["baseline_gk30"]
    b2b = db2["baseline_st30"]
    lines.append(
        f"* **方向 B1（`S3 → S1_upgraded`）单笔幻觉排雷**：完整复现 `S1_upgraded`（`exact={db1['baseline_exact_match']}`，`10Y +{b1b['10Y']['ret_pct']}%`，IS `+{b1b['IS1623']['ret_pct']}%`，OOS24 `+{b1b['OOS2426']['ret_pct']}%`，WR `{b1b['10Y']['wr_pct']}%`）。"
        "在 7 组 10Y 全覆盖中立 S3 钢因子 × 2 作用域 × 3 权重（42 套方案）中，所有 14 族 IS 锁参胜者全部被剪枝。"
        "其中最值得警惕的假象出现在 `B1_AllBurst__S3_W2A_EV_GP_ORD`："
        "`w=0.10` 看似把 10Y 收益推至 `+4,205.7%`（OOS24 `+939.3%`），但逐笔比对发现其在 **`2016年1月4日` 至 `2024年12月31日` 之间与原封板相比零换股**（IS 收益同为 `+304.7%`），全部增量仅来自 `2026年7月21日` 将 `688248.SH 南网科技（+6.58%）` 替换为 `300951.SZ 博硕科技（+140.28%）` 这一笔孤立样本外运气；"
        "而 `w=0.15` 虽在全周期显示 `+4,129.9%`，却在 `2023年12月29日` 多换入一笔亏损股 `300438.SZ 鹏辉能源（-2.11%）`，导致 IS 胜率跌至 `87.5%`、10Y 胜率跌至 `92.2%`（触犯胜率红线）。依据冷血反过拟合铁律，直接拒批升级。\n"
    )
    lines.append(
        f"* **方向 B2（`S3 → S2_upgraded`）双向排斥实证**：完整复现 `S2_upgraded`（`exact={db2['baseline_exact_match']}`，`10Y +{b2b['Full_10Y']['ret']}%`，IS `+{b2b['IS_16_23']['ret']}%`，OOS24 `+{b2b['OOS_24_26']['excess']}%` 超额，MDD `{b2b['Full_10Y']['mdd']}%`，`11/11` 年跑赢沪深 300，`80.8%` 非 TMT）。"
        "在 3 注入方式 × 6 组 S3 钢因子 × 3 权重（54 套方案）中，所有 18 个 IS 锁参冠军无一跨线："
        "IS 最高 `B2_BothRerank__S3_W2A_NEWFACE__w10`（IS `+1,596.3%` > `+1,471.0%`）在样本外退化至 OOS24 `+144.7%`（10Y `+4,050.7%` < `+4,122.7%`），Walk Forward 同样跑输原封板（`2019至2026` `+3,122.3%` vs `+3,148.3%`）；"
        "样本外收益看似较高的 `B2_BurstPre__S3_W2A_SFCF21__w10`（10Y `+4,935.7%`）则在样本内直接跑输（IS `+1,465.9%` < `+1,471.0%`）。S2 经 Stage 4A 脉冲赋能后结构已饱和，不再强凑加法。\n"
    )

    lines.append("## 四、`2024年12月31日` 物理硬截断 0.0 证明、双审与 Stage 5 唯一读取指针\n")
    ta, tb1, tb2 = trunc["direction_a"], trunc["direction_b1"], trunc["direction_b2"]
    lines.append(
        f"1. **全链路物理硬截断证明（[trunc_20241231_proof_s3_x_s1s2.json](file://{OUT_DIR}/trunc_20241231_proof_s3_x_s1s2.json)）**：\n"
        f"   * 方向 A（含 S3 原版、A1 申万二级景气、A2 政策脉冲、`80/20` 资金融合，截断至 `{ta['trunc_dates']}` 日）：`trade_mismatches = {ta['trade_mismatches']}`，`max_abs_diff = {ta['max_abs_diff']}`（float64 底层最大精度偏差 `{ta['raw_float64_max_abs_diff']:.2e}`）。\n"
        f"   * 方向 B1（物理切片 S1 + S2 柱 + S3 W2A + KillSwitch，截断至 `{tb1['trunc_dates']}` 日）：`trade_mismatches = {tb1['trade_mismatches']}`，`max_abs_diff = {tb1['max_abs_diff']}`（底层 `{tb1['raw_float64_max_abs_diff']:.2e}`）。\n"
        f"   * 方向 B2（物理重算 S2 柱 + S1/S3 float16 矩阵 + KillSwitch，截断至 `{tb2['trunc_dates']}` 日）：`trade_mismatches = {tb2['trade_mismatches']}`，`max_abs_diff = {tb2['max_abs_diff']}`（底层 `{tb2['raw_float64_max_abs_diff']:.2e}`）。\n"
    )
    lines.append(
        f"2. **`v4_universal_double_audit.py` 六模块双审验证**："
        f"`S3_V4_FINAL_SEALED` 现场复审 **`{uda_s3['overall_verdict']}`**（`blocks={uda_s3['block_reasons']}`, `warns={uda_s3['warn_reasons']}`）；"
        "`S1_upgraded` 与 `S2_upgraded` 均已在 Stage 4A 通过六模块 **`PASS`**（`0 BLOCK / 0 WARN`）。\n"
    )
    rec = verdict_obj["recommended_stage5_inputs"]
    lines.append("3. **Stage 5 唯一应读取的最终三策略绝对路径指针**：\n")
    for k_lbl, item in rec.items():
        if k_lbl == "optional_a2_ballast_challenger":
            lines.append(f"   * 可选压舱参考 `{k_lbl}`：`{item['trades_10y']}` / `{item['daily_nav']}`")
        else:
            lines.append(f"   * **`{k_lbl}`**（`{item['config_id']}`, `{item['status']}`）：交易 `{item['trades_10y']}`；净值 `{item['daily_nav']}`")
    lines.append("")
    lines.append("4. **Stage 4B 落盘文件清单**：\n")
    for fname in (
        "run_s3_x_s1s2_meeting.py",
        "s3_x_s1s2_ablation_table.csv",
        "trunc_20241231_proof_s3_x_s1s2.json",
        "s3_x_s1s2_verdict.json",
        "s3_x_s1s2_meeting_report.md",
    ):
        lines.append(f"   * [{fname}](file://{OUT_DIR}/{fname})")

    text = "\n".join(lines)
    assert "—" not in text and "——" not in text and "–" not in text, "Prohibited dash found in report!"
    # Check zero hyphens inside Chinese narrative segments outside backticks, URLs/paths, and table pipes
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("|") and set(stripped) <= set("|-: "):
            continue
        in_bt = False
        for ch_idx, ch in enumerate(line):
            if ch == "`":
                in_bt = not in_bt
            elif ch == "-" and not in_bt:
                # Allow file URLs or markdown bullet list prefix `- ` or path strings
                ctx = line[max(0, ch_idx - 15) : min(len(line), ch_idx + 15)]
                if "file://" not in ctx and "sim-portfolio" not in ctx and "backtests_astock" not in ctx and "stage4" not in ctx and "astock" not in ctx and ".csv" not in line and ".json" not in line and ".py" not in line and ".md" not in line:
                    raise AssertionError(f"Prohibited hyphen '-' in Chinese prose on line {lineno}: {line}")
    (OUT_DIR / "s3_x_s1s2_meeting_report.md").write_text(text, encoding="utf-8")


def finalize_meeting() -> dict:
    da = json.loads((OUT_DIR / "_dir_a_results.json").read_text(encoding="utf-8"))
    db1 = json.loads((OUT_DIR / "_dir_b1_results.json").read_text(encoding="utf-8"))
    db2 = json.loads((OUT_DIR / "_dir_b2_results.json").read_text(encoding="utf-8"))
    trunc = json.loads((OUT_DIR / "trunc_20241231_proof_s3_x_s1s2.json").read_text(encoding="utf-8"))
    uda_s3 = json.loads((OUT_DIR / "_uda_kept_s3_final_sealed.json").read_text(encoding="utf-8"))
    s4a = json.loads((STAGE4A_DIR / "s1_x_s2_verdict.json").read_text(encoding="utf-8"))

    assert trunc["status"] == "PASS" and trunc["max_abs_diff"] == 0.0 and trunc["trade_mismatches"] == 0
    assert uda_s3["overall_verdict"] == "PASS" and not uda_s3["block_reasons"] and not uda_s3["warn_reasons"]

    df_all = _build_unified_ablation_table()
    a3_sweep = _compute_a3_capital_sweep()

    # Build final Stage 5 absolute path pointers dynamically from approval verdicts
    s1_trades = str((OUT_DIR / "s1_upgraded_trades_10y.csv") if db1["approved_id"] else (STAGE4A_DIR / "s1_upgraded_trades_10y.csv"))
    s1_nav = str((OUT_DIR / "s1_upgraded_daily_nav.parquet") if db1["approved_id"] else (STAGE4A_DIR / "s1_upgraded_daily_nav.parquet"))
    s2_trades = str((OUT_DIR / "s2_upgraded_trades_10y.csv") if db2["approved_id"] else (STAGE4A_DIR / "s2_upgraded_trades_10y.csv"))
    s2_nav = str((OUT_DIR / "s2_upgraded_daily_nav.parquet") if db2["approved_id"] else (STAGE4A_DIR / "s2_upgraded_daily_nav.parquet"))
    s3_trades = str((OUT_DIR / "s3_upgraded_trades_10y.csv") if da["approved_id"] else (S3_SEAL_DIR / "s3_v4_final_trades_10y.csv"))
    s3_nav = str((OUT_DIR / "s3_upgraded_daily_nav.parquet") if da["approved_id"] else (S3_SEAL_DIR / "s3_v4_final_daily_nav.parquet"))

    for p_str in (s1_trades, s1_nav, s2_trades, s2_nav, s3_trades, s3_nav):
        assert Path(p_str).exists(), f"Missing Stage 5 input file: {p_str}"

    # Remove ephemeral temporary dirs cleanly while preserving required reproducibility caches
    for tmp_p in OUT_DIR.glob("_tmp_tr24_*"):
        if tmp_p.is_dir():
            shutil.rmtree(tmp_p, ignore_errors=True)

    max_rss = max(
        float(da["peak_rss_mb"]),
        float(db1["peak_rss_mb"]),
        float(db2["peak_rss_mb"]),
        float(trunc["peak_rss_mb"]),
        float(uda_s3["worker_peak_rss_mb"]),
        rss_mb(),
    )
    assert max_rss < 1843.2, f"Hardware RSS limit exceeded: {max_rss} MB >= 1843.2 MB"

    verdict_obj = {
        "schema_version": "stage4b_s3_x_s1s2_verdict_v1",
        "direction_a_s1s2a2_to_s3": {
            "verdict": da["verdict"],
            "approved_id": da["approved_id"],
            "s3_repro_exact": da["s3_repro_exact"],
            "a2_repro_exact": da["a2_repro_exact"],
            "sub_verdicts": da["sub_verdicts"],
            "a3_capital_blend_sweep": a3_sweep,
            "peak_rss_mb": da["peak_rss_mb"],
        },
        "direction_b1_s3_to_s1_upgraded": {
            "verdict": db1["verdict"],
            "approved_id": db1["approved_id"],
            "s1_upgraded_repro_exact": db1["baseline_exact_match"],
            "top_is_challenger": db1["top_is_challenger"],
            "forensic_note": (
                "EV_GP_ORD w10 had 0 IS/2024 trade changes (IS=+304.7% tie), with entire 10Y jump (+3027.4%->+4205.7%) "
                "coming from 1 single 2026-07-21 swap (688248.SH +6.58% -> 300951.SZ +140.28%). "
                "w15 introduced 1 losing 2023-12-29 trade (300438.SZ -2.11%), cutting IS WR 91.7%->87.5% and 10Y WR 94.1%->92.2%."
            ),
            "plateau": db1["plateau"],
            "walk_forward": db1["walk_forward"],
            "peak_rss_mb": db1["peak_rss_mb"],
        },
        "direction_b2_s3_to_s2_upgraded": {
            "verdict": db2["verdict"],
            "approved_id": db2["approved_id"],
            "s2_upgraded_repro_exact": db2["baseline_exact_match"],
            "top_is_challenger": db2["top_is_challenger"],
            "plateau": db2["plateau"],
            "walk_forward": db2["walk_forward"],
            "peak_rss_mb": db2["peak_rss_mb"],
        },
        "double_audit_verification": {
            "S3_V4_FINAL_SEALED": {
                "overall_verdict": uda_s3["overall_verdict"],
                "blocks": uda_s3["block_reasons"],
                "warns": uda_s3["warn_reasons"],
                "modules": {k: v.get("status") for k, v in uda_s3["modules"].items()},
                "worker_peak_rss_mb": uda_s3["worker_peak_rss_mb"],
            },
            "S1_upgraded_stage4a": {
                "config_id": s4a["exp1_s2_to_s1"]["approved_id"],
                "overall_verdict": s4a["exp1_s2_to_s1"]["double_audit_verdict"],
                "blocks": s4a["exp1_s2_to_s1"]["double_audit_blocks"],
                "warns": s4a["exp1_s2_to_s1"]["double_audit_warns"],
            },
            "S2_upgraded_stage4a": {
                "config_id": s4a["exp2_s1_to_s2"]["approved_id"],
                "overall_verdict": s4a["exp2_s1_to_s2"]["double_audit_verdict"],
                "blocks": s4a["exp2_s1_to_s2"]["double_audit_blocks"],
                "warns": s4a["exp2_s1_to_s2"]["double_audit_warns"],
            },
        },
        "truncation_proof_20241231": {
            "status": trunc["status"],
            "max_abs_diff": trunc["max_abs_diff"],
            "raw_float64_max_abs_diff": trunc["raw_float64_max_abs_diff"],
            "trade_mismatches": trunc["trade_mismatches"],
            "peak_rss_mb": trunc["peak_rss_mb"],
        },
        "recommended_stage5_inputs": {
            "S1_PolicyBottom": {
                "status": "UPGRADE_APPROVED_V42" if db1["approved_id"] else "KEEP_STAGE4A_UPGRADED_V411",
                "config_id": db1["approved_id"] or s4a["exp1_s2_to_s1"]["approved_id"],
                "trades_10y": s1_trades,
                "daily_nav": s1_nav,
            },
            "S2_SubBetaRotation": {
                "status": "UPGRADE_APPROVED_V42" if db2["approved_id"] else "KEEP_STAGE4A_UPGRADED_V41",
                "config_id": db2["approved_id"] or s4a["exp2_s1_to_s2"]["approved_id"],
                "trades_10y": s2_trades,
                "daily_nav": s2_nav,
            },
            "S3_MainTrendLeader": {
                "status": "UPGRADE_APPROVED_V42" if da["approved_id"] else "KEEP_S3_V4_FINAL_SEALED",
                "config_id": da["approved_id"] or "S3_V4_FINAL_SEALED",
                "trades_10y": s3_trades,
                "daily_nav": s3_nav,
                "sealed_configs_json": str(S3_SEAL_DIR / "_s3_v4_sealed_configs.json"),
                "final_spec_json": str(S3_SEAL_DIR / "s3_v4_final_spec.json"),
            },
            "optional_a2_ballast_challenger": {
                "status": "STAGE5_OPTIONAL_BALLAST",
                "config_id": "DUAL_3G3B_50_50_ASYM_C3B_H",
                "trades_10y": str(S3_A2_DIR / "a2_s3_frontier_trades_10y.csv"),
                "daily_nav": str(S3_A2_DIR / "a2_s3_frontier_daily_nav.parquet"),
            },
        },
        "ablation_rows_total": int(len(df_all)),
        "hardware_max_rss_mb": round(max_rss, 1),
    }

    save_json(OUT_DIR / "s3_x_s1s2_verdict.json", verdict_obj)
    _write_report(da, db1, db2, a3_sweep, trunc, uda_s3, verdict_obj)
    print(
        f"[Stage 4B Finalized] A={da['verdict']} B1={db1['verdict']} B2={db2['verdict']} | "
        f"trunc={trunc['status']} diff={trunc['max_abs_diff']} | S3_UDA={uda_s3['overall_verdict']} | max_RSS={max_rss} MB",
        flush=True,
    )
    return verdict_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["dir_a", "dir_b1", "dir_b2", "trunc_audit", "finalize", "all"])
    args = ap.parse_args()

    t0 = time.time()
    if args.phase in ("dir_a", "all"):
        _run_py("dir_a_s3_feeder.py")
    if args.phase in ("dir_b1", "all"):
        _run_py("dir_b1_s3_to_s1.py")
    if args.phase in ("dir_b2", "all"):
        _run_py("dir_b2_s3_to_s2.py")
    if args.phase in ("trunc_audit", "all"):
        _run_py("audit_and_trunc_stage4b.py", ["--phase", "all"])
    if args.phase in ("finalize", "all"):
        finalize_meeting()
    print(f"[run_s3_x_s1s2_meeting] phase={args.phase} finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

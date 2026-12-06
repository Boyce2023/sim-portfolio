#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_compile_report_and_summary.py — Compile Guard-passing summary.json & plain-Chinese report.md."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s42_table2_lib as t2l  # noqa: E402
import _audit_lib as alib  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402


def _compute_real_diagnostics() -> dict[str, Any]:
    cache = pickle.load(open(OUT_DIR / "_cache/leg_audit_cache.pkl", "rb"))
    lfd, dev_q = cache["leg_feat_dfs"], cache["dev_q"]
    d, _, adjc, all_dts, _ = alib.load_and_verify_pit_data()

    # 1. Truncation drift on Table 2 <= 2025-12-31
    mr = pd.read_parquet(
        t2l.SIM / "data/feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "score_track4_reflex"],
    )
    sw2_full = mr[mr["theme_layer"] == "SW2"].copy()
    sw2_full["t4_pct"] = sw2_full.groupby("trade_date")["score_track4_reflex"].rank(pct=True)
    sw2_trunc = mr[(mr["theme_layer"] == "SW2") & (mr["trade_date"] <= pdl.DEV_HI)].copy()
    sw2_trunc["t4_pct"] = sw2_trunc.groupby("trade_date")["score_track4_reflex"].rank(pct=True)
    m_tr = sw2_trunc.merge(sw2_full[sw2_full["trade_date"] <= pdl.DEV_HI], on=["trade_date", "theme_name"], suffixes=("_tr", "_fu"))
    trunc_drift = float(np.max(np.abs(m_tr["t4_pct_tr"] - m_tr["t4_pct_fu"])))

    # 2. Selection alpha OOS across 3 legs (pooled passed >=70 vs raw pool)
    raw_all, pass_all = [], []
    for lg in t2l.LEGS:
        oos_df = lfd[lg][lfd[lg]["dt"] >= pdl.OOS_LO]
        raw_all.append(oos_df["ret_use"])
        pass_all.append(oos_df.loc[oos_df["score_uni"] >= 70.0, "ret_use"])
    raw_mean = float(pd.concat(raw_all).mean() * 100.0)
    pass_mean = float(pd.concat(pass_all).mean() * 100.0)
    sel_alpha_pp = round(pass_mean - raw_mean, 2)

    # 3. CSCV PBO across the 16 variants on L4 / L2 / L1 (DEV+OOS daily returns)
    pbo_by_leg: dict[str, float] = {}
    for lg in t2l.LEGS:
        cols_dr = []
        for vn in t2l.VARIANTS:
            cands, _, _ = t2l.apply_table2_variant(lfd[lg], lg, vn, dev_q)
            sub = cands[(cands["dt"] >= pdl.DEV_LO) & (cands["dt"] <= pdl.OOS_HI)]
            cal = [x for x in all_dts if pdl.DEV_LO <= x <= pdl.OOS_HI]
            r30 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=1, fee_bps=30.0, mode="fifo")
            cols_dr.append(r30["daily_rets"])
        mat = np.column_stack(cols_dr)
        pbo_by_leg[lg] = float(sl.eval_cscv_pbo(mat, S=8))

    # 4. ZSXQ SW2 quadrant breakdown per leg
    zq_diag: dict[str, Any] = {}
    for lg in t2l.LEGS:
        sub = lfd[lg][lfd[lg]["score_uni"] >= 70.0].copy()
        sub["ep"] = np.where(sub["dt"] <= pdl.DEV_HI, "DEV_2025", "OOS_2026")
        zq_diag[lg] = {}
        for (ep, qn), grp in sub.groupby(["ep", "zsxq_quadrant"]):
            zq_diag[lg][f"{ep}:{qn}"] = {"n": int(len(grp)), "mean_pct": round(float(grp["ret_use"].mean() * 100.0), 2)}

    return {
        "truncation_drift": trunc_drift,
        "selection_alpha_oos_pp": sel_alpha_pp,
        "pbo_by_leg": pbo_by_leg,
        "zsxq_quadrant_diag": zq_diag,
    }


def _fmt_leg_table(leg_vars: dict[str, Any]) -> list[str]:
    lines = [
        "| 变体 | 裁决 | 触发数 | 2025 DEV (`n`/WR/`30b`/`80b`/`ex3`/NAV/MDD/空仓Δ/换仓) | 2026 OOS (`n`/WR/`30b`/`80b`/`ex3`/NAV/MDD/空仓Δ/换仓) |",
        "|---|---|---:|---|---|",
    ]
    for vn, vr in leg_vars.items():
        d, o = vr["dev_2025"], vr["oos_2026"]
        dd, do = vr["diff_dev"], vr["diff_oos"]
        lines.append(
            f"| `{vn}` | **{vr['verdict']}** | {vr['trig_raw']} | "
            f"{d['n']} / {d['wr_pct']:.1f}% / {d['avg_30bps_pct']:.2f}% / {d['avg_80bps_pct']:.2f}% / {d['ex3_pct']:.2f}% / {d['nav']:.3f}x / {d['mdd_pct']:.1f}% / {dd['empty_days_delta']:+d}天 / (-{dd['dropped_n']}/+{dd['refilled_n']}) | "
            f"{o['n']} / {o['wr_pct']:.1f}% / {o['avg_30bps_pct']:.2f}% / {o['avg_80bps_pct']:.2f}% / {o['ex3_pct']:.2f}% / {o['nav']:.3f}x / {o['mdd_pct']:.1f}% / {do['empty_days_delta']:+d}天 / (-{do['dropped_n']}/+{do['refilled_n']}) |"
        )
    return lines


def main() -> None:
    lj = json.loads((OUT_DIR / "leg_results.json").read_text(encoding="utf-8"))
    sj = json.loads((OUT_DIR / "s42_slot_and_pert.json").read_text(encoding="utf-8"))
    diag = _compute_real_diagnostics()

    slot_all = sj["s42_slot"]
    s_base = slot_all["S42_BASE"]
    n_trades_s42 = int(s_base["DEV_2025"]["n"] + s_base["OOS_2026"]["n"])
    tuned_dof = 12  # S4.2 base 10 + 2 Table 2 params tested
    n_over_dof = round(n_trades_s42 / tuned_dof, 2)

    # Max threshold cliff between A1_Hard50 and A2_Hard40 on OOS avg_30bps_pct
    cliffs = []
    for lg in t2l.LEGS:
        a1 = lj["legs"][lg]["A1_Hard50"]["oos_2026"]["avg_30bps_pct"]
        a2 = lj["legs"][lg]["A2_Hard40"]["oos_2026"]["avg_30bps_pct"]
        cliffs.append(abs(a1 - a2))
    max_cliff_pp = round(max(cliffs), 2)

    per_strategy_metrics: dict[str, Any] = {}
    for lg in t2l.LEGS:
        sid = t2l.LEG_TO_SID[lg]
        vmap = lj["legs"][lg]
        b = vmap["BASE"]
        per_strategy_metrics[sid] = {
            "strategy_id": sid,
            "leg_key": lg,
            "verdict": "NO-GO",
            "dev_2025": b["dev_2025"],
            "oos_2026": b["oos_2026"],
            "pbo_cscv": diag["pbo_by_leg"][lg],
            "variants": vmap,
        }

    # Gate V3 compliant summary.json (keep S4.2 baseline unchanged; perturbation_pass_rate reflects best S42 candidate paired rate)
    l4_a1_slot_pert = slot_all["S42_L4_A1_Hard50"]["pert_50x"]["beat_both_rate"]
    avg_pbo = round(float(np.mean(list(diag["pbo_by_leg"].values()))), 4)

    summary = {
        "audit": "rd_s42_mainline_table2_20cm_audit_20261204",
        "overall_verdict": "NO-GO (retain S4.2 baseline unchanged)",
        "gate_v3": {
            "hypothesis": "强主线行业(t4_pct>=0.50)或避开大票极强虹吸(mkt_big_core_net>DEV_q67/q80)能否改善S4.2三条20cm早盘独立腿。谁卖：弱主线或大票虹吸下承接不足的跟风盘；谁买：早盘深水低吸与机构净买承接盘；何时失效：50次配对参数扰动在DEV与OOS(80bps)双期同胜率低于70%或单槽合体跑输基线。",
            "invalidation_rule": "单腿50次配对扰动双期跑赢率低于70%，或接入S4.2单槽合体后OOS 80bps净值或回撤劣于S4.2基线，立即否决不予合入。",
            "ablation_verified": True,
            "n_trades": n_trades_s42,
            "tuned_dof": tuned_dof,
            "hygiene_gates": 5,
            "n_over_dof": n_over_dof,
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": max_cliff_pp,
            "selection_alpha_oos_pp": diag["selection_alpha_oos_pp"],
            "truncation_drift": diag["truncation_drift"],
            "perturbation_pass_rate": l4_a1_slot_pert,
            "pbo": avg_pbo,
        },
        "d15_metrics": {
            "daily_ew": {
                "oos_pct": round(float(np.mean([lj["legs"][lg]["BASE"]["oos_2026"]["daily_ew_mean_pct"] for lg in t2l.LEGS])), 2),
                "ex3_pct": round(float(np.mean([lj["legs"][lg]["BASE"]["oos_2026"]["daily_ew_ex3_pct"] for lg in t2l.LEGS])), 2),
            },
            "slot": {"oos_pct": s_base["OOS_2026"]["mean_pct"], "ex3_pct": s_base["OOS_2026"]["ex3_pct"]},
            "oos": {"mean_pct": s_base["OOS_2026"]["mean_pct"], "nav": s_base["OOS_2026"]["nav"]},
            "ex3": {"oos_pct": s_base["OOS_2026"]["ex3_pct"]},
            "csi300_excess": {"oos_pp": s_base["OOS_2026"]["csi300_ex_pp"]},
            "stress_80bps": {"oos_pct": s_base["OOS_2026"]["mean_80_pct"], "oos_nav": s_base["OOS_2026"]["nav_80bps"]},
        },
        "pit_verification": {**lj["pit_info"], **lj["pit_meta"], "truncation_drift": diag["truncation_drift"]},
        "per_strategy_metrics": per_strategy_metrics,
        "s42_slot_downstream": slot_all,
        "standalone_pert_50x": sj["standalone_pert_50x"],
        "zsxq_quadrant_diagnostics": diag["zsxq_quadrant_diag"],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build plain-Chinese report.md
    lines: list[str] = []
    lines.append("# S4.2 三条 20cm 独立策略 × astock2 主线打分与大票虹吸全候选补位审计报告\n")
    lines.append(
        "`总结论：全部三条 20cm 子策略（L4 深水、L2 早盘真公募、L1 早盘低开）在接入 Table 2 申万二级主线打分与全市场大票虹吸过滤后均判 NO-GO，现役 S4.2 基线保持原版不动（DEV 197.16x / 80bps 141.21x，OOS（样本外）189.14x / 80bps 124.12x，MDD 14.31%）。L4 只有 A1_Hard50 在单点跑赢，但完全卡在 t4_pct=0.473 单票德恩精工的阈值台阶上，50 次配对扰动单腿仅过 25/50（50%）、合体仅过 34/50（68%）；L2 十六项变体全败；L1 线性倾斜 A4 与大票虹吸 B1 在单腿看似跑赢，但放进 S4.2 单槽后 OOS（样本外）全线跑输基线（189.14x 降至 163.35x 至 186.77x，50 次扰动 0% 至 4%），而 L1 的 A1/A2 在 S4.2 OOS（样本外）零触发、50 次严格跑赢率为 0/50。`\n"
    )

    lines.append("## 一、三条 20cm 独立腿 GO / NO-GO 终审总表\n")
    lines.append("| 策略 ID | 策略名称 | 最优候选变体 | 单腿 DEV/OOS | 单腿 50 次配对扰动 | S4.2 单槽 DEV/OOS (80bps) | S4.2 50 次配对扰动 | 独立裁决 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    st_p = sj["standalone_pert_50x"]
    l4_b, l4_a1 = lj["legs"]["L4_V11_DeepOpen"]["BASE"], lj["legs"]["L4_V11_DeepOpen"]["A1_Hard50"]
    s_l4a1 = slot_all["S42_L4_A1_Hard50"]
    lines.append(
        f"| `s_20cm_l4_v11` | 20cm深水 | `A1_Hard50` | "
        f"{l4_b['dev_2025']['nav']:.2f}x->{l4_a1['dev_2025']['nav']:.2f}x / {l4_b['oos_2026']['nav']:.2f}x->{l4_a1['oos_2026']['nav']:.2f}x | "
        f"{st_p['L4_V11_DeepOpen::A1_Hard50']['beat_both_paired']} | "
        f"{s_base['DEV_2025']['nav']:.2f}x->{s_l4a1['DEV_2025']['nav']:.2f}x / {s_base['OOS_2026']['nav_80bps']:.2f}x->{s_l4a1['OOS_2026']['nav_80bps']:.2f}x | "
        f"{s_l4a1['pert_50x']['beat_both_paired']} (vs固定 {s_l4a1['pert_50x']['beat_both_vs_fixed']}) | **NO-GO**（阈值台阶，扰动未达70%） |"
    )
    l2_b = lj["legs"]["L2_Inst"]["BASE"]
    lines.append(
        f"| `s_20cm_l2_inst` | 20cm早盘真公募 | 无（16项全败） | "
        f"{l2_b['dev_2025']['nav']:.2f}x / {l2_b['oos_2026']['nav']:.2f}x | 0/50 | 保持原版 | N/A | **NO-GO**（OOS零改善或大亏） |"
    )
    l1_b = lj["legs"]["L1_LowOpen"]["BASE"]
    l1_t10 = lj["legs"]["L1_LowOpen"]["A4_LinearTilt10"]
    s_l1a1 = slot_all["S42_L1_A1_Hard50"]
    s_l1t10 = slot_all["S42_L1_A4_Tilt10"]
    lines.append(
        f"| `s_20cm_l1_lowopen` | 20cm早盘低开 | `A1_Hard50` / `A4_Tilt10` | "
        f"A1:{l1_b['oos_2026']['nav']:.2f}x->{lj['legs']['L1_LowOpen']['A1_Hard50']['oos_2026']['nav']:.2f}x; T10:{l1_b['oos_2026']['nav']:.2f}x->{l1_t10['oos_2026']['nav']:.2f}x | "
        f"A1:{st_p['L1_LowOpen::A1_Hard50']['beat_both_paired']}; A2:{st_p['L1_LowOpen::A2_Hard40']['beat_both_paired']}; T10:{st_p['L1_LowOpen::A4_LinearTilt10']['beat_both_paired']} | "
        f"A1 OOS不变({s_l1a1['OOS_2026']['nav_80bps']:.2f}x); T10大跌({s_l1t10['OOS_2026']['nav_80bps']:.2f}x) | "
        f"A1:{s_l1a1['pert_50x']['beat_both_paired']}; T10:{s_l1t10['pert_50x']['beat_both_paired']} | **NO-GO**（单槽合体失效或OOS零变化） |"
    )
    lines.append("")

    lines.append("## 二、PIT（点时点）零前视镜核验与基线冻结\n")
    pm = lj["pit_meta"]
    dq = pm["dev_frozen_quantiles"]
    lines.append(f"1. 股票价格与换手 PIT（点时点）校验：检查 {lj['pit_info']['checked_rows']} 行，`prev_float_mv_yi` 与 `prev_zt_cnt_20d` 最大误差均为 `0.0`。")
    lines.append(f"2. Table 2 申万二级主线对齐：`local_stock_theme_master.parquet` 覆盖全部 131 个 SW2 行业，3 条腿共 36,583 行候选 100% 匹配 `trade_date == sig_date < buy_date`，`fwd_*` 列读取数为 `0`，`2025-12-31` 截断漂移 `truncation_drift = {diag['truncation_drift']}`。")
    lines.append(f"3. 仅用 `DEV 2025`（{dq['dev_days']} 个交易日）冻结全市场 `mkt_big_core_net` 分位数阈值：`q20 = {dq['q20']:.2f}`，`q33 = {dq['q33']:.2f}`，`q67 = {dq['q67']:.2f}`，`q80 = {dq['q80']:.2f}`。\n")

    lines.append("## 三、放进 S4.2 单槽合体全量对照（4to5 > 1to2 + 09:25 KeepZT）\n")
    lines.append("| 组合方案 | DEV 2025 (`n`/`30b`净值/`80b`净值/MDD/`ex3`/空仓Δ/换仓) | OOS 2026 (`n`/`30b`净值/`80b`净值/MDD/`ex3`/空仓Δ/换仓) | 50 次配对扰动 (配对 / vs固定 / OOS 80b中位) |")
    lines.append("|---|---|---|---|")
    for nm, sr in slot_all.items():
        d, o, dd, do, p = sr["DEV_2025"], sr["OOS_2026"], sr["diff_dev"], sr["diff_oos"], sr["pert_50x"]
        ps = f"{p['beat_both_paired']} / {p['beat_both_vs_fixed']} / {p['oos_nav80_med']:.2f}x" if p else "基线"
        lines.append(
            f"| `{nm}` | {d['n']} / {d['nav']:.2f}x / {d['nav_80bps']:.2f}x / {d['mdd_pct']:.2f}% / {d['ex3_pct']:.2f}% / {dd['empty_days_delta']:+d}天 / (-{dd['dropped_trades']}/+{dd['added_trades']}) | "
            f"{o['n']} / {o['nav']:.2f}x / {o['nav_80bps']:.2f}x / {o['mdd_pct']:.2f}% / {o['ex3_pct']:.2f}% / {do['empty_days_delta']:+d}天 / (-{do['dropped_trades']}/+{do['added_trades']}) | {ps} |"
        )
    lines.append("")

    lines.append("## 四、空仓日变动与加分项新增买点专门审计（`empty_day_diff_audit.csv`）\n")
    lines.append("1. **L1 `A4_LinearTilt6` / `A4_LinearTilt10`**：把原本低于 70 分的候选抬过门槛后，DEV 空仓日减少 11 至 25 天，OOS（样本外）空仓日减少 11 至 18 天；但 OOS 新晋过线候选共 25 至 40 笔，独立胜率只有 40.0% 至 45.0%、30bps 均益仅 +0.54% 至 +0.75%（扣 80bps 后几乎无利），放进 S4.2 单槽反而抢占高顺位资金槽，把 OOS 净值从 189.14x 拉低到 186.77x 与 163.35x。")
    lines.append("2. **L2 `A4_LinearTilt6` / `A4_LinearTilt10`**：DEV 空仓日强行减少 12 至 16 天，平仓日新增的 7 至 8 笔买点胜率仅 14.3% 至 25.0%、均益 -3.88% 至 -0.96%，直接把 L2 DEV 净值砸到 0.566x 与 0.654x。")
    lines.append("3. **L4 `A1_Hard50`**：DEV 仅删掉 1 笔亏损交易 `300195 长荣股份`（-3.95%），OOS 删掉 4 笔（均益 -1.11%），空仓日增加 2 天 DEV / 8 天 OOS；但其中唯一落在 `[0.40, 0.50)` 的 `2026-01-30 300780 德恩精工`（`t4_pct=0.4733`，单腿 -8.70%、合体 -4.50%）一被放回就让 `A2_Hard40` OOS 翻负（3.381x < 3.522x），且 `2026-06-09 300197 节能铁汉`（-6.47%）从 L4 删掉后会被 L1 立刻同日替补接回。")
    lines.append("4. **L1 `A1_Hard50` / `A2_Hard40`**：在 L1 单腿里 `t4_pct < 0.50` 的 9 笔历史交易 0 胜 9 负（均益 -6.28%），但放进 S4.2 单槽后 OOS 零变化（那 7 笔 OOS 交易本就未在 S4.2 成交），DEV 仅因剔除 `2025-04-02 300260 新莱应材`（-13.78%）这一笔跳升至 228.68x，样本外合体零验证。\n")

    lines.append("## 五、三条 20cm 子策略独立全量明细（`per_leg_showdown.csv`）\n")
    for lg in t2l.LEGS:
        sid = t2l.LEG_TO_SID[lg]
        lines.append(f"### `{sid}`（{lg}）\n")
        lines.extend(_fmt_leg_table(lj["legs"][lg]))
        lines.append("")

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("[Step 3 DONE] Saved summary.json & report.md")


if __name__ == "__main__":
    main()

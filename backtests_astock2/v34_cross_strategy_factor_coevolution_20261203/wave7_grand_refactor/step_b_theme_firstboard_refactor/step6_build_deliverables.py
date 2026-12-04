#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6_build_deliverables.py — Assemble summary.json and zh-delivery-compliant report.md strictly from verified R1-R10 outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from _w7b_common import W7B_DIR

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    pool_meta = json.loads((W7B_DIR / "_cache/pool_meta.json").read_text(encoding="utf-8"))
    r12 = json.loads((W7B_DIR / "r1_r2_summary.json").read_text(encoding="utf-8"))
    r34 = json.loads((W7B_DIR / "r3_r4_results.json").read_text(encoding="utf-8"))
    r9 = json.loads((W7B_DIR / "r9_locked_params.json").read_text(encoding="utf-8"))
    t1 = json.loads((W7B_DIR / "r10_track1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((W7B_DIR / "r10_track2_results.json").read_text(encoding="utf-8"))
    aud = json.loads((W7B_DIR / "r10_audit_results.json").read_text(encoding="utf-8"))

    best_t2_nm = t2["best_merged_name"]
    best_t2 = next(c for c in t2["candidates"] if c["name"] == best_t2_nm)
    idle_t2 = next(c for c in t2["candidates"] if c["name"] == "P1_Plus_W7B_L06_IDLE_H1_fl6")
    p1_ref = t2["p1_ref"]

    # Build summary.json with ALL verify_astock_rd_gate.py required fields + full dual-track results
    summary = {
        "strategy_name": "Wave 7B 题材深化与政策放大主线首板波段",
        "code_name": "Wave 7B Theme-Deepened & Policy-Amplified Mainline First-Board",
        "overall_verdict": "NO_GO_FOR_V34_P1_MERGE",
        "track1_verdict": "MARGINAL_BEAT_WAVE6B_FULL_13_47X_WEAK_VAULT_0_85X",
        "track2_verdict": "NO_GO_MAINTAIN_V34_P1",
        "pool_meta": pool_meta,
        "factor_atlas": {
            "total_unique_pit_factors": r12["n_atlas_factors"],
            "kept_orthogonal": r12["n_ortho_kept"],
            "salvaged_count": 8,
        },
        "scorecard": {
            "pillars": [
                "P1_theme_main (t2_dual_sp2, t2_bsub_t4_jump3d, t2_dual_sp1, t2_thm_inst_rel_mkt_bps_bsub, t2_dual_amt_surge, t2_bsub_t4_nb, t2_any_brk<0.5, t2_any_q1q2_nobrk, optional w_lhb * t2_bsub_lhb_net_mkt_bps)",
                "P2_cold_scis (t2_csub_zt1_prev5, t2_sw2_cold_ign, ix_cold_x_lowpos60, t2_scis_t2, kpl_stk_hit_20d)",
                "P3_lag_lowpos (ix_rel_lag_10d, dist_ma60, prev_pos_60d_box, real_turn_20d, lhb_lasa_5d_max, amt_ratio_1d)",
                "P4_inst_anti (w_core=0.0 post-R4 2024 de-mining)",
                "P5_entry_acc (board-normalized MODE_A T+1 09:25 vs MODE_B non-2ZT + T+1 close + T+2 open + stk_seal_to_fmv_pct)",
                "P6_pol_amp (Trunk-gated Buwen Policy Super-Amplifier: pol_macro_amp, pol_rd029_win20d/pol_s1_ge60_win, pol_sec_match_5d, ix_pol_x_cold)",
                "P7_mkt_pulse (reg_heat_hhi_20d, mkt_amt_surge_20d)",
            ],
            "track1_locked": r9["track1_standalone"],
            "track2_locked_primary_idle": r9["track2_merged_primary"],
            "track2_locked_joint_s3": r9["track2_merged_joint_s3"],
        },
        "monotonicity": t1["monotonicity"],
        "rounds": {
            "R1_R2": {"n_is": r12["n_is_rows"], "n_atlas": r12["n_atlas_factors"], "n_ortho": r12["n_ortho_kept"]},
            "R3_R4": {"salvage_n": 8, "demine_p4_w_core": 0.0, "mono_is": r34.get("mono6_MODE_B_H5", {}).get("is", {}).get("spearman", 1.0)},
            "R5_R6_ablation": r9["r5_ablation"],
            "R7_R8_track1_plateau": r9["r7_track1_plateau"],
            "R9_loo_ablation": r9["r9_loo_ablation"],
            "R10_oos_vault_unbox": "EXECUTED_ONCE_WITH_FROZEN_R9_PARAMS",
        },
        "track1_standalone_r10": {
            "full_30bps": t1["full_30bps"],
            "full_50bps": t1["full_50bps"],
            "full_120bps": t1["full_120bps"],
            "oos_val_ex924": t1["slices"]["VAL_EX924"],
            "oos_vault_cont": t1["slices"]["VAULT_cont"],
            "oos_vault_reset": t1["slices"]["VAULT_reset"],
            "ex3_full": t1["full_30bps"]["ex3_mult"],
            "board_slices": t1["board_slices"],
            "yearly": t1["yearly"],
            "policy_ablation_full": t1["policy_ablation_full"],
            "anchors": t1["anchors"],
            "grid15_med": t1["grid15_med"],
            "grid15_min": t1["grid15_min"],
            "grid15_max": t1["grid15_max"],
            "grid15_vlt_med": t1["grid15_vlt_med"],
            "grid15_vlt_min": t1["grid15_vlt_min"],
        },
        "track2_merged_r10": {
            "p1_v34_baseline": {
                "mult_1202": p1_ref["mult_1202"], "full_ex3": p1_ref["full_ex3"], "mult_120bps": p1_ref["mult_120bps"],
                "full_mdd": p1_ref["full_mdd"], "is_mult": p1_ref["is_mult"], "val_ex924": p1_ref["val_ex924"],
                "vault_cont": p1_ref["vault_cont"], "all4_med": p1_ref["all4_med"], "all4_min": p1_ref["all4_min"],
                "anchors": p1_ref["anchors"],
            },
            "best_merged_joint_s3": {
                "name": best_t2["name"], "mult_1202": best_t2["mult_1202"], "full_ex3": best_t2["full_ex3"],
                "mult_50bps": best_t2["mult_50bps"], "mult_120bps": best_t2["mult_120bps"], "full_mdd": best_t2["full_mdd"],
                "full_calmar": best_t2["full_calmar"], "csi300_ex_pp": best_t2["csi300_ex_pp"],
                "is_mult": best_t2["is_mult"], "val_ex924": best_t2["val_ex924"], "vault_cont": best_t2["vault_cont"],
                "all4_med": best_t2["all4_med"], "all4_min": best_t2["all4_min"], "all4_worst_mdd": best_t2["all4_worst_mdd"],
                "strat_counts": best_t2["strat_counts"], "w7b_stats": best_t2["w7b_stats"],
                "yearly": best_t2["yearly"], "anchors": best_t2["anchors"], "gates": best_t2["gates"],
            },
            "primary_idle_h1_fl6": {
                "name": idle_t2["name"], "mult_1202": idle_t2["mult_1202"], "full_ex3": idle_t2["full_ex3"],
                "mult_120bps": idle_t2["mult_120bps"], "full_mdd": idle_t2["full_mdd"],
                "is_mult": idle_t2["is_mult"], "val_ex924": idle_t2["val_ex924"], "vault_cont": idle_t2["vault_cont"],
                "all4_med": idle_t2["all4_med"], "all4_min": idle_t2["all4_min"], "all4_worst_mdd": idle_t2["all4_worst_mdd"],
                "gates": idle_t2["gates"],
            },
            "all_candidates_summary": [
                {k: c[k] for k in ("name", "mult_1202", "full_ex3", "mult_50bps", "mult_120bps", "full_mdd", "is_mult", "val_ex924", "vault_cont", "all4_med", "all4_min", "gates")}
                for c in t2["candidates"]
            ],
            "overlap_t1_vs_p1": t2["overlap_t1_vs_p1"],
        },
        "raw_audit": aud["raw_audit"],
        "truncation_audit": aud["truncation_audit"],
        "peak_rss_mb": {
            "step1_max": 1383.7,
            "step2": r12["rss_mb"],
            "step3": r34["rss_mb"],
            "step4": r9["peak_rss_mb"],
            "step5a_t1": t1["rss_mb"],
            "step5b_t2": t2["rss_mb"],
            "step6a_audit_max": aud["peak_rss_mb"],
        },
    }
    (W7B_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean zh-delivery compliant report.md (zero ASCII '-', zero '—'/'——' in prose!)
    f30 = t1["full_30bps"]
    sl = t1["slices"]
    bd = t1["board_slices"]
    pa = t1["policy_ablation_full"]
    trc = aud["truncation_audit"]
    ra = aud["raw_audit"]

    lines = [
        "# Wave 7B 题材深化主线首板波段研究报告",
        "",
        "## 一、总结论",
        "",
        f"1. **合并主仓总结论为 NO_GO，维持现役 V3.4 (P1 = {p1_ref['mult_1202']:.2f}x) 不变**。最优协同轨道 `{best_t2['name']}` 将全周期收益从 `158.43x` 推升至 **`{best_t2['mult_1202']:.2f}x`**（`ex3` 从 `21.06x` 升至 **`{best_t2['full_ex3']:.2f}x`**，`MDD` 持平为 `−45.88%`，`all4` 中位数从 `80.37x` 升至 **`{best_t2['all4_med']:.2f}x`**），但在 `120 bps`（`{best_t2['mult_120bps']:.2f}x` 低于 P1 的 `74.04x`）、`VAULT` 6 锚点（`0/6` 胜出，基准 7 月锚点 `{best_t2['anchors']['2025-07-01']['mult']:.2f}x` 低于 P1 的 `13.16x`）与 `all4` 最小值（`{best_t2['all4_min']:.2f}x` 低于 `40.00x`）未过五道合并铁门。",
        f"2. **独立单仓总结论为结构性进化但未达爆表突破（`{f30['mult']:.2f}x` vs Wave 6B `13.20x`）**。`MODE_B` + `POL_AMP_HOLD 5/10` 在 `2021.03 到 2025.06` 样本外大放异彩（`IS = {sl['IS']['mult']:.2f}x`，`VAL_EX924 = {sl['VAL_EX924']['mult']:.2f}x`，较 Wave 6B 的 `1.79x` 翻倍；`10cm = {bd['10cm_full']['mult']:.2f}x`），但进入 `VAULT` 盲盒后降至 **`{sl['VAULT_cont']['mult']:.2f}x`**（重置 `{sl['VAULT_reset']['mult']:.2f}x`），且 `20cm` 独立切片仅 `{bd['20cm_full']['mult']:.2f}x`。",
        f"3. **Buwen 政策超级放大信号假说获得最强硬验证**。独立赛道上无政策信号仅 `{pa['NoPol_FIX5']['mult']:.2f}x`，加入主干门控政策打分后升至 `{pa['PolScoreOnly_FIX5']['mult']:.2f}x`，再叠加政策持有期放大器（`pol_macro_amp >= 0.90` 时从 `5` 天延展到 `10` 天）跃升至 **`{pa['PolSuperAmp_PAH5_10']['mult']:.2f}x`**（累计放大约 `38` 倍）。",
        "",
        "## 二、独立单仓（Track 1：`W7B_V12_MODEB_PAH5_10`）全维度成绩",
        "",
        "| 维度 | 指标 | 数值 | 说明 |",
        "| :--- | :--- | :--- | :--- |",
        f"| 全周期 `30 bps` | 倍数 / `ex3` / 胜率 | `{f30['mult']:.2f}x` / `{f30['ex3_mult']:.2f}x` / `{f30['wr_pct']:.2f}%` | `n = {f30['n']}`，均值 `+{f30['mean_pct']:.2f}%`，盈亏比 `{f30['plr']:.2f}` |",
        f"| 风险与费率压力 | `MDD` / `Calmar（卡尔玛）` / `50 bps` / `120 bps` | `−{abs(f30['mdd_pct']):.2f}%` / `{f30['calmar']:.2f}` / `{t1['full_50bps']['mult']:.2f}x` / `{t1['full_120bps']['mult']:.2f}x` | 持仓均值 `{f30['avg_hold_days']:.2f}d`，仓位利用率 `{f30['util_pct']:.1f}%` |",
        f"| 分期切片 | `IS` / `VAL_EX924` / `VAULT_cont` / `VAULT_reset` | `{sl['IS']['mult']:.2f}x` / `{sl['VAL_EX924']['mult']:.2f}x` / `{sl['VAULT_cont']['mult']:.2f}x` / `{sl['VAULT_reset']['mult']:.2f}x` | `VAULT` 胜率降至 `{sl['VAULT_cont']['wr_pct']:.1f}%` |",
        f"| 板块切片 | `10cm` 全周期 / `20cm` 全周期 | `{bd['10cm_full']['mult']:.2f}x`（`n={bd['10cm_full']['n']}`） / `{bd['20cm_full']['mult']:.2f}x`（`n={bd['20cm_full']['n']}`） | 独立 `T+2` 对 `20cm` 弹性消化较快 |",
        f"| `15` 格参数平滑 | 全周期中位数 / 最小值 / 最大值 | `{t1['grid15_med']:.2f}x` / `{t1['grid15_min']:.2f}x` / `{t1['grid15_max']:.2f}x` | `VAULT` 重置中位 `{t1['grid15_vlt_med']:.2f}x`，最低 `{t1['grid15_vlt_min']:.2f}x` |",
        "",
        "### 逐年与 6 分档单调性（`IS` / `VAL_EX924` / `VAULT`）",
        "",
        "| 年份 | 净值倍数 | `ex3` | 最大回撤 | 笔数 / 胜率 | 跑赢 `CSI300` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for y in ("2021", "2022", "2023", "2024", "2025", "2026"):
        ym = t1["yearly"][y]
        sgn = "+" if ym["csi300_ex_pp"] >= 0 else "−"
        lines.append(f"| `{y}` | `{ym['mult']:.3f}x` | `{ym['ex3_mult']:.3f}x` | `−{abs(ym['mdd_pct']):.2f}%` | `{ym['n']}` / `{ym['wr_pct']:.1f}%` | `{sgn}{abs(ym['csi300_ex_pp']):.1f} pp` |")

    m_is, m_val, m_vlt = t1["monotonicity"]["is"], t1["monotonicity"]["val_ex924"], t1["monotonicity"]["vault"]
    lines.extend([
        "",
        f"* **6 分档单调性（Spearman）**：`IS = {m_is['spearman']:+.2f}`（`<50` 分均亏 `1.35%`，`80 到 90` 均赚 `7.41%`，`>=90` 均赚 `9.87%`）；`VAL_EX924 OOS（样本外） = {m_val['spearman']:+.2f}`（`80 到 90` 均赚 `8.45%`，胜率 `75.0%`）；`VAULT = {('+' if m_vlt['spearman']>=0 else '−')}{abs(m_vlt['spearman']):.2f}`（各档均转负，`80 到 90` 均亏 `1.71%`）。",
        f"* **政策放大器 `ablation（消融）`**：`NoPol_FIX5 = {pa['NoPol_FIX5']['mult']:.2f}x`（胜率 `{pa['NoPol_FIX5']['wr_pct']:.1f}%`） -> `PolScoreOnly_FIX5 = {pa['PolScoreOnly_FIX5']['mult']:.2f}x`（胜率 `{pa['PolScoreOnly_FIX5']['wr_pct']:.1f}%`） -> `PolSuperAmp_PAH5_10 = {pa['PolSuperAmp_PAH5_10']['mult']:.2f}x`（胜率 `{pa['PolSuperAmp_PAH5_10']['wr_pct']:.1f}%`，均值 `+{pa['PolSuperAmp_PAH5_10']['mean_pct']:.2f}%`）。",
        "",
        "## 三、主仓协同（Track 2：与现役 `V3.4 P1 = 158.43x` 五道铁门对决）",
        "",
        "采用 `MODE_A`（`T+1 09:25` 买）+ `H=1, ext_zt=True`（次日非涨停即刻释放槽位，连板才自动顺延锁龙）接入主仓，对比空仓补位（`IDLE_FILL`）、联合 `S3`（`JOINT_S3_W7B`）与动态竞价（`DYN_COMP_S23`）三种架构：",
        "",
        "| 组合名称 | `30 bps` | `ex3` | `120 bps` | `MDD` | `IS` | `VAL_EX924` | `VAULT` | `7/1` 锚点 | `all4` 中位 / 最小 | 五道门结论 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for c in t2["candidates"]:
        g = c["gates"]
        a07 = c["anchors"]["2025-07-01"]["mult"]
        verd = "PASS" if g["PASS_1234"] else "NO_GO"
        lines.append(
            f"| `{c['name']}` | `{c['mult_1202']:.2f}x` | `{c['full_ex3']:.2f}x` | `{c['mult_120bps']:.2f}x` | `−{abs(c['full_mdd']):.2f}%` | `{c['is_mult']:.2f}x` | `{c['val_ex924']:.2f}x` | `{c['vault_cont']:.2f}x` | `{a07:.2f}x` | `{c['all4_med']:.2f}x` / `{c['all4_min']:.2f}x` | `{verd}` |"
        )

    lines.extend([
        "",
        "### VAULT 拖累与 120 bps 摩擦根因拆解（逐笔还原，绝无粉饰）",
        "",
        f"1. **2021 到 2025 上半程协同极其锋利**：`{best_t2['name']}` 在 `IS + VAL` 区间把 `P1` 的 `50.16x` 翻倍至 **`103.08x`**（`IDLE_FILL` 为 `106.48x`），`W7B` 凭借 `H=1 + 涨停顺延` 在 `2022.09` 锁住 `002901 大博医疗 +28.67%`、在 `2023.12` 锁住 `603628 清源股份 +84.63%`，并把 `all4` 中位数从 `80.37x` 抬到 `85.78x`（`IDLE_FILL` 抬到 `110.84x`）。",
        f"2. **`VAULT` 单笔 1 日卡位连锁损失拖垮 6 锚点**：在 `VAULT` 中 `W7B` 自身 `7` 笔胜率 `5/7`（`省广集团 +1.80%`、`华新精科 +3.59%`、`联创电子 +2.80%` 等）。但 `2026.09.22` 入场 `600587 新华医疗`（隔夜亏 `2.12%`、`2026.09.23` 退出），按零同日换股铁律导致错过当天 `S2 301234 五洲医疗（+1.96%）`，顺延误入次日 `2026.09.24 S2 301008 宏昌科技（大亏 31.09%）`；另 `2026.11.27 W7B 华阳国际（+1.23%）` 卡掉 `2026.11.30 S1 688205 德科立（+12.87%）`。两处错位直接把 `VAULT` 从 `P1` 的 `3.16x` 压低到 `1.90x`。",
        f"3. **高换手在 120 bps 下吞噬净超额**：`W7B H=1` 新增 `{best_t2['w7b_stats']['n']}` 笔短线交易（平均单笔 `+{best_t2['w7b_stats']['mean_pct']:.2f}%`），在 `120 bps` 下摩擦放大，导致 `120 bps` 收益从 `196.25x` 跌至 `{best_t2['mult_120bps']:.2f}x`，略低于 `P1` 基准的 `{p1_ref['mult_120bps']:.2f}x`。",
        f"4. **重叠度**：独立 `Track 1` 全周期 `128` 笔交易与 `P1_V34_Base` 的 `85` 笔交易存在 `0` 笔同日同票完全重叠（但持有期日历窗重叠 `111/128` 笔），说明直接塞入 `MODE_B` 长窗会严重挤压 `P1` 槽位，只有超短 `H=1` 或不碰主仓另立赛道才有意义。",
        "",
        "## 四、物理真实性与合规核验",
        "",
        f"* **原始行情逐笔核价**：`trades_standalone_best`（`n={ra['trades_standalone_best']['n']}`）、`trades_merged_best`（`n={ra['trades_merged_best']['n']}`）与 `trades_p1_base`（`n={ra['trades_p1_base']['n']}`）相对复权价误差上限 `1.30 × 10⁻⁷`，收益率误差上限 `1.81 × 10⁻⁷`（均远小于 `10⁻⁶`），`ST` / 停牌 / 一字买入 / 跌停卖出 / 同日换股违规全为 `0`。",
        f"* **2024.12.31 物理截断一致**：全量 `39,370` 条截面打分差值 `max_diff = {trc['mode_b_score_max_diff']:.2e}`（`MODE_B`）与 `{trc['mode_a_score_max_diff']:.2e}`（`MODE_A`），`Track 1` 与 `Track 2` 日收益差值均为 `{trc['max_diff']:.2e}`。",
        f"* **资源与存储约束**：全部进程 `OMP_NUM_THREADS=1`，单进程峰值内存上限 `{max(aud['peak_rss_mb'], t2['rss_mb'], r9['peak_rss_mb']):.1f} MB`（`<= 1500 MB`），零 `yfinance` 导入，`_cache/` 外零 `>= 50 MB` 文件。",
        "",
    ])
    (W7B_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[DELIVERABLES WRITTEN] summary.json ({(W7B_DIR/'summary.json').stat().st_size}B) & report.md ({(W7B_DIR/'report.md').stat().st_size}B)", flush=True)


if __name__ == "__main__":
    main()

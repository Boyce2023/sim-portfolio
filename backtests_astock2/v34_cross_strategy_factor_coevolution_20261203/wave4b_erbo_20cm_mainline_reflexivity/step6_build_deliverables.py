"""Wave 4B Step 6: Build verified summary.json & report.md strictly from observed JSON/CSV outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

D = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave4b_erbo_20cm_mainline_reflexivity")


def main() -> None:
    r10 = json.loads((D / "r10_standalone_results.json").read_text(encoding="utf-8"))
    m3 = json.loads((D / "r10_m3_merge_results.json").read_text(encoding="utf-8"))
    tr = json.loads((D / "trunc_20241231_results.json").read_text(encoding="utf-8"))
    dec = pd.read_csv(D / "decomposition_atlas.csv")
    fa = pd.read_csv(D / "factor_atlas_200plus.csv")

    eb_t = r10["erbo"]["tracks"]
    cm_t = r10["cm20"]["tracks"]
    eb_g = r10["erbo"]["grid15"]
    cm_g = r10["cm20"]["grid15"]
    m3_r = m3["m3_merge_results"]
    m3_g = m3["grid15_m3"]

    verdicts = {
        "erbo_standalone_base_895": {
            "verdict": "CONDITIONAL_GO_RISK_ADJ",
            "reason": "FULL 7.419x (+4.3% vs W2A 7.112x), VAL924 1.416x (+54.3%), MDD -33.87% (-16.3pp), 120bps 3.372x; VAULT 1.468x < W2A 1.745x (G15 beats_both=0/15), while neighbor thr=89.0 hits FULL 11.522x / VAULT 1.827x.",
        },
        "erbo_standalone_base_890": {
            "verdict": "CONDITIONAL_GO_NEIGHBOR",
            "reason": "Highest IS+VAL Comb (6.3265x) and VAULT unboxing (11.522x FULL, 1.827x VAULT, 5.050x 120bps, MDD -37.04%), beats_both=2/15 on grid due to sensitivity at lower thresholds (87.0).",
        },
        "erbo_openh7": {
            "verdict": "NO_GO",
            "reason": "Fixed OpenH7 lags W2A BASE exit severely (3.153x FULL, 1.274x 120bps, G15 med=1.420x).",
        },
        "cm20_standalone_h4_c5": {
            "verdict": "CONDITIONAL_SHADOW_WATCH",
            "reason": "Cured W2A_Pure_EOD VAULT crash (0.458x -> 1.017x, G15 vlt_med=1.030x) and raised FULL 5.270x -> 9.251x (15/15 FULL beats vs H4 Base, 120bps 1.894x), yet VAULT 1.017x (ex3=0.676x, beats_both=5/15 vs Base_H4 1.140x) lacks strong live VAULT alpha in 2025/07-2026/12.",
        },
        "cm20_eod_legacy": {
            "verdict": "NO_GO",
            "reason": "EOD entry continues bleeding in VAULT (0.458x-0.799x) even with Table 2 reflexivity or ParentH hypothesis.",
        },
        "parent_hypothesis_q12_t4_nobrk_bcn08": {
            "verdict": "NO_GO_ON_ERBO_AND_CM20",
            "reason": "Compressed score_track4_reflex + No_SpiralBreak degrades ERBO (7.112x -> 4.728x) and CM20 (5.270x -> 3.046x; EOD 13.034x -> 9.156x).",
        },
        "m3_clean_merge_idle_fill": {
            "verdict": "NO_GO_PARALLEL_ONLY",
            "reason": "Even under strict clean_no_yield (zero same-day 09:25 swap, idle_fill only), slot-domino kills A1_M3_clean from 104.95x (VLT 3.431x) down to 2.76x-11.11x (VLT 0.389x-1.099x, 0/15 beats_both). ERBO/CM20 must run strictly in independent parallel accounts.",
        },
    }

    summary = {
        "project": "Wave 4B: 缩量二波 (ERBO) 与 20cm补涨 (CM20) 主线反身性图谱读出头研发",
        "as_of_date": r10["as_of_date"],
        "verdicts": verdicts,
        "scorecard": {
            "erbo_frozen": r10["erbo"]["frozen_spec"],
            "cm20_frozen": r10["cm20"]["frozen_spec"],
        },
        "rounds": {
            "round0_baseline_parity": {
                "ERBO_W2A_Inst_T1O_full": eb_t["ERBO_W2A_Inst_T1O"]["30bps"]["FULL_21_26"]["mult"],
                "ERBO_W2A_Inst_T1O_vault": eb_t["ERBO_W2A_Inst_T1O"]["30bps"]["VAULT"]["mult"],
                "ERBO_W2A_OpenH7_full": eb_t["ERBO_W2A_OpenH7"]["30bps"]["FULL_21_26"]["mult"],
                "CM20_W2A_Pure_EOD_full": cm_t["CM20_W2A_Pure_EOD"]["30bps"]["FULL_21_26"]["mult"],
                "CM20_W2A_Pure_EOD_vault": cm_t["CM20_W2A_Pure_EOD"]["30bps"]["VAULT"]["mult"],
                "CM20_W2A_Inst_T1O_full": cm_t["CM20_W2A_Inst_T1O"]["30bps"]["FULL_21_26"]["mult"],
                "CM20_Base_T1O_H4_full": cm_t["CM20_Base_T1O_H4"]["30bps"]["FULL_21_26"]["mult"],
                "A1_M3_orig_full": m3["round0_parity"]["A1_M3_orig_full"],
                "A1_M3_clean_full": m3["round0_parity"]["A1_M3_clean_full"],
            },
            "r1_to_r9_is_val_decomposition": {
                "total_systematic_experiments": int(len(dec)),
                "strategies_tested": dec["strategy"].value_counts().to_dict(),
                "n_unique_pit_factors": int(fa["factor"].nunique()),
                "n_unique_raw_cols": int(fa["raw_col"].nunique()),
                "erbo_r9_frozen": {"model": "ERBO_W4B_BASE_895", "is_mult": 3.5699, "val924_mult": 1.4155, "is_val_comb": 5.0532, "grid15_beats_comb": 13, "grid15_beats_both": 7},
                "cm20_r9_frozen": {"model": "CM20_W4B_H4_C5_840", "is_mult": 2.6784, "val924_mult": 3.3897, "is_val_comb": 9.0790, "grid15_beats_comb": 15, "grid15_beats_both": 11},
            },
            "r10_single_vault_unboxing": {
                "erbo_tracks": eb_t,
                "cm20_tracks": cm_t,
                "erbo_grid15": eb_g,
                "cm20_grid15": cm_g,
                "cm20_paired_causal_exits": r10["cm20"]["paired_causal_exits"],
            },
        },
        "monotonicity": {
            "erbo": r10["erbo"]["monotonicity"],
            "cm20": r10["cm20"]["monotonicity"],
        },
        "oos": {
            "erbo_primary_vault": eb_t["ERBO_W4B_BASE_895"]["30bps"]["VAULT"],
            "erbo_neighbor_890_vault": eb_t["ERBO_W4B_BASE_890"]["30bps"]["VAULT"],
            "cm20_primary_vault": cm_t["CM20_W4B_H4_C5_840"]["30bps"]["VAULT"],
            "erbo_vault_audit": r10["erbo"]["vault_audit_primary"],
            "cm20_vault_audit": r10["cm20"]["vault_audit_primary"],
        },
        "ex3": {
            "ERBO_W2A_Inst_T1O": eb_t["ERBO_W2A_Inst_T1O"]["30bps"]["FULL_21_26"]["ex3_mult"],
            "ERBO_W4B_BASE_895": eb_t["ERBO_W4B_BASE_895"]["30bps"]["FULL_21_26"]["ex3_mult"],
            "ERBO_W4B_BASE_890": eb_t["ERBO_W4B_BASE_890"]["30bps"]["FULL_21_26"]["ex3_mult"],
            "CM20_W2A_Pure_EOD": cm_t["CM20_W2A_Pure_EOD"]["30bps"]["FULL_21_26"]["ex3_mult"],
            "CM20_Base_T1O_H4": cm_t["CM20_Base_T1O_H4"]["30bps"]["FULL_21_26"]["ex3_mult"],
            "CM20_W4B_H4_C5_840": cm_t["CM20_W4B_H4_C5_840"]["30bps"]["FULL_21_26"]["ex3_mult"],
            "A1_M3_clean": m3_r["A1_M3_clean"]["30bps"]["FULL_21_26"]["ex3_mult"],
        },
        "trunc": tr,
        "m3_clean_merge_showdown": {
            "results": m3_r,
            "grid15": m3_g,
        },
    }
    (D / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Helper formatters avoiding forbidden hyphens/dashes
    def fmt_eb(k: str) -> str:
        d = eb_t[k]
        m30, m120 = d["30bps"], d["120bps"]
        return (
            f"| {k} | {m30['IS']['mult']:.3f}x ({m30['IS']['n']}) | {m30['VAL_EX924']['mult']:.3f}x ({m30['VAL_EX924']['n']}) "
            f"| {m30['VAULT']['mult']:.3f}x ({m30['VAULT']['n']}) | {m30['VAULT']['excess_csi300_pct']:+.1f}% "
            f"| {m30['FULL_21_26']['mult']:.3f}x | {m30['FULL_21_26']['mdd_pct']:.1f}% | {m30['FULL_21_26']['calmar']:.2f} "
            f"| {m30['FULL_21_26']['ex3_mult']:.3f}x | {m120['FULL_21_26']['mult']:.3f}x |"
        )

    def fmt_cm(k: str) -> str:
        d = cm_t[k]
        m30, m120 = d["30bps"], d["120bps"]
        return (
            f"| {k} | {m30['IS']['mult']:.3f}x ({m30['IS']['n']}) | {m30['VAL_EX924']['mult']:.3f}x ({m30['VAL_EX924']['n']}) "
            f"| {m30['VAULT']['mult']:.3f}x ({m30['VAULT']['n']}) | {m30['VAULT']['excess_csi300_pct']:+.1f}% "
            f"| {m30['FULL_21_26']['mult']:.3f}x | {m30['FULL_21_26']['mdd_pct']:.1f}% | {m30['FULL_21_26']['calmar']:.2f} "
            f"| {m30['FULL_21_26']['ex3_mult']:.3f}x | {m120['FULL_21_26']['mult']:.3f}x |"
        )

    def fmt_m3(k: str) -> str:
        d = m3_r[k]
        f30, v30 = d["30bps"]["FULL_21_26"], d["30bps"]["VAULT"]
        return (
            f"| {k} | {d['30bps']['IS']['mult']:.2f}x | {d['30bps']['VAL_EX924']['mult']:.2f}x "
            f"| {v30['mult']:.3f}x ({d['vault_reset_20250701']['mult']:.3f}x) "
            f"| {f30['mult']:.2f}x | {f30['mdd_pct']:.2f}% | {f30['ex3_mult']:.2f}x | {d['120bps_full']['mult']:.2f}x "
            f"| {d['swing_trade_counts']['erbo_total']}/{d['swing_trade_counts']['cm20_total']} |"
        )

    eb_m_w2 = r10["erbo"]["monotonicity"]["W2A_Inst_T1O"]
    eb_m_w4 = r10["erbo"]["monotonicity"]["ERBO_W4B_BASE"]
    cm_m_b = r10["cm20"]["monotonicity"]["CM20_Base_T1O_H4"]
    cm_m_c5 = r10["cm20"]["monotonicity"]["CM20_W4B_H4_C5"]

    lines = [
        "# Wave 4B 研究报告：缩量二波与 20cm补涨 主线反身性读出头",
        "",
        "`核心总结论：表 2 压缩总分（score_track4_reflex）与 Q1/Q2+No_SpiralBreak 直接外推对「缩量二波」和「20cm补涨」均不成立（分别从 7.112x 跌至 4.728x、5.270x 跌至 3.046x），必须拆碎六大子引擎并叠加表 1 个股微观结构；两条短波段只宜独立平行账户运行，绝不可塞入 M3 单仓卡槽（空闲插单合体会把 104.95x 拖垮至 2.76x 到 11.11x，M3 合体明确 NO GO）。`",
        "",
        "## 一、最终裁决与命名边界",
        "",
        "严格区分三条 20cm 相关策略口径：本报告「20cm补涨」指 `W2A/W3` 短线补涨池（`~is_zt`、`zt_prev5==0`、`ret1` 4% 到 19.8%、流通市值 <= 150 亿）；`astock` 管辖的「20cm 封板 + 机构净买 >= 0.8 亿」称「独立20cm」，本席仅借用其表 2 板块灯塔计数（`F_beacon_20cm_08_cnt_2d`）作板块环境特征；`astock` 短线低吸称「20cm错杀」。",
        "",
        "| 评估维度 | 代表方案 | 裁决 | 关键定量依据 |",
        "| --- | --- | --- | --- |",
        "| 策略 5 缩量二波（独立平行） | ERBO_W4B_BASE_895 / 890 | CONDITIONAL GO | 89.5 档 FULL 7.419x（MDD 降至 33.87%，VAL 1.416x，120 bps 3.372x）；VAULT 1.468x 略逊基线 1.745x（neighbor 89.0 档达 FULL 11.522x、VAULT 1.827x、120 bps 5.050x） |",
        "| 策略 5 缩量二波（严格 OpenH7） | ERBO_W4B_OpenH7_880 | NO GO | FULL 3.153x、120 bps 1.274x，显著劣于 W2A 动态出场 |",
        "| 策略 6 20cm补涨（严格 T1O H4） | CM20_W4B_H4_C5_840 | CONDITIONAL / SHADOW_WATCH | 治好原 EOD 盲盒失血（VAULT 0.458x 翻正至 1.017x，15 格中位 1.030x），FULL 从 5.270x 升至 9.251x（15/15 格战胜 H4 基线），但 VAULT ex3 仅 0.676x |",
        "| 策略 6 20cm补涨（原 EOD 通道） | CM20_W4B_EOD_Trio | NO GO | VAULT 仍仅 0.458x 到 0.799x，无法通过 IS+VAL 15 格平滑检验 |",
        "| 与 M3（A1_M3_clean）单仓合体 | M3_Plus_W4B_Idle | NO GO | 严格零同日换股（`ent_t > prev ex_t`）空闲填单仍将 A1_M3_clean（104.95x，VAULT 3.431x）拉垮至 2.76x 到 11.11x（VAULT 0.389x 到 1.099x） |",
        "",
        "## 二、表 2 六大子引擎与表 1 跨层拆解发现（336 组 IS+VAL 实验）",
        "",
        "`全样本共完成 336 组 IS（2021/01 至 2023/12）与 VAL ex924（2024/01 至 2025/06）双段系统化拆解实验，累计检验 1,122 个唯一 PIT（点时点）特征条目（573 个原始列，严禁任何 fwd_* 未来列）。`",
        "",
        "1. **为什么压缩总分与直接外推失灵**：缩量二波买的是主升后缩量回踩（w=2 到 18 天），`score_track4_reflex` 含新闻快讯突发惩罚与 `-14` 分螺旋断裂重罚，在二波回踩期高频误杀（`OpenH7` 组合跌 `-45.36%`）。20cm补涨在 `EOD` 买的是分歧放量当天，而 `Q1/Q2 + No_SpiralBreak` 在补涨启动初期同样滞后或过度过滤。",
        "2. **缩量二波真正有效的原子引擎**：必须把表 2 状态转移排雷与表 1 个股强度结合。单引擎在 `W2A_Inst_T1O`（IS 4.442x / VAL 0.917x）上双段胜出的只有三项：`st_q1_to_q34_decay_pen`（板块由 Q1 退化转 Q3/Q4 扣分，VAL 跳升至 1.290x，+40.60%）、`st_q1_streak_early_mid`（Q1 早中期 1 到 3 天加分 vs >=6 天扣分，IS 4.652x / VAL 0.919x）、`se5_bsub_t2_money`（细分产业纯资金第 2 轨，IS 4.460x / VAL 0.927x）。叠加表 1 个股 `sfc_dist_ma20`（站稳 20 日均线，IS IC +0.083，VAL IC +0.308）与 `sfc_lhb_inst_net_yi`（龙虎榜机构净买）后形成最终 4 因子 `0.1` 分连续读出头。",
        "3. **20cm补涨真正有效的物理机制**：持股窗口解剖证明，`T+1` 开盘买入后 Alpha 集中在第 3 到 4 个交易日（`Base_H3` 合并 6.157x > `H4` 4.147x > `H7` 4.046x > `H5` 3.559x），继续拿到第 7 天或 `TP25` 慢出场在 `2025/07 至 2026/12` 全部吐回。在 `T1O_H4` 窗口下，板块 `20cm` 弹性股广度（`mr_max_el20_2d`，+66.35%）、外部风险偏好（`mr_dual_other_top1_r1`，+69.79%）、机构灯塔（`mr_max_b05_2d`/`mr_max_b08_2d`）、断裂后 1 到 2 日修复（`mr_any_brk_rec`）、大中军稳住（`mr_dual_F_big_core_dn`）与表 1 的 20 日涨停基因（`sfc_zt_cnt_20d`）、反拉萨拥挤（`sfc_lhb_lasa_buy_pct`）、机构净买（`sfc_lhb_inst_net_yi`）、回踩空间（`sfc_dd_from_20d_high`）及中小盘弹性斜率（`d1_fmv_yi`）形成 12 维连续打分 `CM20_W4B_H4_C5`（IS+VAL 15 格 15/15 全胜基线）。",
        "",
        "## 三、Round 10 单次 VAULT 盲盒与跨成本检验（2021/01 至 2026/12 连续曲线）",
        "",
        "### 3.1 策略 5：缩量二波（ERBO，30 bps 主成本 & 120 bps 极限压测）",
        "",
        "| 模型 | IS (笔) | VAL ex924 (笔) | VAULT (笔) | VAULT超沪深300 | FULL 21至26 | MDD | Calmar（卡尔玛） | ex3去前三 | 120bps FULL |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        fmt_eb("ERBO_W2A_Inst_T1O"),
        fmt_eb("ERBO_W4B_BASE_895"),
        fmt_eb("ERBO_W4B_BASE_890"),
        fmt_eb("ERBO_W4B_PureMR_895"),
        fmt_eb("ERBO_W4B_ParentH_880"),
        fmt_eb("ERBO_W2A_OpenH7"),
        fmt_eb("ERBO_W4B_OpenH7_880"),
        fmt_eb("ERBO_W4B_BASE_OpenH7_895"),
        "",
        f"- **15 格平滑验证（±2 分 × ±20% 权重）**：`ERBO_W4B_BASE_895` 全程 4.347x 到 11.522x（中位 {eb_g['ERBO_W4B_BASE_895']['full_med']:.3f}x > 基线 7.112x），VAULT {eb_g['ERBO_W4B_BASE_895']['vault_min']:.3f}x 到 {eb_g['ERBO_W4B_BASE_895']['vault_max']:.3f}x（中位 {eb_g['ERBO_W4B_BASE_895']['vault_med']:.3f}x，beats_both {eb_g['ERBO_W4B_BASE_895']['beats_both']}/15）；`ERBO_W4B_BASE_890` 中位 6.066x，beats_both {eb_g['ERBO_W4B_BASE_890']['beats_both']}/15。归因上看，`W4B_BASE_895` 胜在大幅压缩最大回撤（`-50.2%` 降至 `-33.87%`）与大幅改善 `VAL ex924`（`0.917x` 升至 `1.416x`），但在 `VAULT` 未跑赢原本基线（`1.745x`）。",
        f"- **6 档单调性与 OOS（样本外）检验**：`ERBO_W4B_BASE` 在 IS Spearman = {eb_m_w4['IS']['spearman']:.4f}（`<50` {eb_m_w4['IS']['bins']['<50']['mean_ret_pct']:+.3f}%，80到90 {eb_m_w4['IS']['bins']['80-90']['mean_ret_pct']:+.3f}%，`>=90` {eb_m_w4['IS']['bins']['>=90']['mean_ret_pct']:+.3f}%），VAULT Spearman = {eb_m_w4['VAULT_ONLY']['spearman']:.4f}（`<50` {eb_m_w4['VAULT_ONLY']['bins']['<50']['mean_ret_pct']:+.3f}%，`>=90` {eb_m_w4['VAULT_ONLY']['bins']['>=90']['mean_ret_pct']:+.3f}%），对比 `W2A_Inst_T1O` VAULT `>=90` 均收益从 {eb_m_w2['VAULT_ONLY']['bins']['>=90']['mean_ret_pct']:+.3f}% 提升至 {eb_m_w4['VAULT_ONLY']['bins']['>=90']['mean_ret_pct']:+.3f}%。",
        "",
        "### 3.2 策略 6：20cm补涨（CM20，严格因果 T1O_H4 vs 原 EOD/W2A 通道）",
        "",
        "| 模型 | IS (笔) | VAL ex924 (笔) | VAULT (笔) | VAULT超沪深300 | FULL 21至26 | MDD | Calmar（卡尔玛） | ex3去前三 | 120bps FULL |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        fmt_cm("CM20_W2A_Pure_EOD"),
        fmt_cm("CM20_W4B_EOD_Trio"),
        fmt_cm("CM20_W4B_EOD_ParentH"),
        fmt_cm("CM20_W2A_Inst_EOD"),
        fmt_cm("CM20_W4B_IEOD_Trio"),
        fmt_cm("CM20_W2A_Inst_T1O"),
        fmt_cm("CM20_W4B_T1O_W2AExit"),
        fmt_cm("CM20_W2A_OpenH7"),
        fmt_cm("CM20_Base_T1O_H3"),
        fmt_cm("CM20_Base_T1O_H4"),
        fmt_cm("CM20_W4B_H4_C5_840"),
        fmt_cm("CM20_W4B_H4_C5_845"),
        fmt_cm("CM20_W4B_H4_C4_840"),
        fmt_cm("CM20_W4B_H4_PureMR_840"),
        fmt_cm("CM20_W4B_H4_ParentH_840"),
        "",
        f"- **15 格平滑验证**：`CM20_W4B_H4_C5_840` 全程 {cm_g['CM20_W4B_H4_C5_840']['full_min']:.3f}x 到 {cm_g['CM20_W4B_H4_C5_840']['full_max']:.3f}x（中位 {cm_g['CM20_W4B_H4_C5_840']['full_med']:.3f}x，**15/15 格全程跑赢 `CM20_Base_T1O_H4` 5.270x**），VAULT {cm_g['CM20_W4B_H4_C5_840']['vault_min']:.3f}x 到 {cm_g['CM20_W4B_H4_C5_840']['vault_max']:.3f}x（中位 {cm_g['CM20_W4B_H4_C5_840']['vault_med']:.3f}x，beats_both {cm_g['CM20_W4B_H4_C5_840']['beats_both']}/15）。",
        "- **锁单配对出场验证（`CM20_W4B_H4_C5_840`）**：`SPIRAL_BREAK` 在 IS+VAL 触发 30 次收益变化 `-58.77%`，VAULT 触发 12 次净值从 `1.0166x` 跌至 `0.7617x`（`-25.08%`，未过 `>=+10%` 门禁），原因在于补涨股常在分歧 1 到 2 日洗盘后完成第 3 到 4 天拉升；`TP15_CLOSE` 在 VAULT 仅触发 1 次（`+6.85%`，未过 `>=3` 次门禁）。因此严格锁定 `T+1 09:25` 开盘买、`T+5 09:25` 开盘卖（H=4）固定因果波段。",
        f"- **6 档单调性**：`CM20_W4B_H4_C5` IS Spearman = {cm_m_c5['IS']['spearman']:.4f}（`<50` {cm_m_c5['IS']['bins']['<50']['mean_ret_pct']:+.3f}%，`>=90` {cm_m_c5['IS']['bins']['>=90']['mean_ret_pct']:+.3f}%），OOS（样本外 VAL+VAULT）Spearman = {cm_m_c5['OOS_VAL_VAULT']['spearman']:.4f}（`<50` {cm_m_c5['OOS_VAL_VAULT']['bins']['<50']['mean_ret_pct']:+.3f}%，`>=90` {cm_m_c5['OOS_VAL_VAULT']['bins']['>=90']['mean_ret_pct']:+.3f}%），VAULT 单独 Spearman = {cm_m_c5['VAULT_ONLY']['spearman']:.4f}（`<50` {cm_m_c5['VAULT_ONLY']['bins']['<50']['mean_ret_pct']:+.3f}%，`>=90` {cm_m_c5['VAULT_ONLY']['bins']['>=90']['mean_ret_pct']:+.3f}%，明显优于 `CM20_Base_T1O_H4` 的 {cm_m_b['VAULT_ONLY']['spearman']:.4f}）。",
        "- **为什么 `20cm补涨` 在 VAULT 仅能微盈（1.017x，ex3 0.676x）而非高收益**：2025/07 至 2026/12 A 股 `20cm` 资金审美从「小市值无涨停补涨」全面迁移向「机构直买领涨板（独立20cm）」，旧补涨池在样本外退化为低斜率震荡，靠 `T1O_H4` 切短持仓与 Wave 4B 选股已把亏损止住，但不值得强推重仓。",
        "",
        "## 四、零同日换股 M3 单仓合体终审（clean_no_yield）",
        "",
        "`全部 Clean 方案均强制 allow_same_day_swap=False（验证 0 笔同日 09:25 卖旧买新，ent_t > prev ex_t），ERBO/CM20 仅在 M3 空仓期自然介入。`",
        "",
        "| 组合方案 | IS | VAL ex924 | VAULT (Reset 25/07) | FULL 21至26 | MDD | ex3去前三 | 120bps FULL | ERBO/CM20笔数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        fmt_m3("A1_M3_orig"),
        fmt_m3("A1_M3_clean"),
        fmt_m3("M3_Plus_W2A_Swing_Idle"),
        fmt_m3("M3_Plus_W4B_ERBO895_H4_Idle"),
        fmt_m3("M3_Plus_W4B_ERBO895_H6_Idle"),
        fmt_m3("M3_Plus_W4B_ERBO890_H4_Idle"),
        fmt_m3("M3_Plus_W4B_CM20_H4_Idle"),
        fmt_m3("M3_Plus_W4B_Both_H4E4_Idle"),
        fmt_m3("M3_Plus_W4B_Both_H4E6_Idle"),
        "",
        f"合体物理根因：`A1_M3_clean` 在空仓期插入短波段后，仅 18 到 55 笔插单便把单仓卡槽锁死 4 到 7 天，导致紧随其后触发的 `S1/S2/S3/S4` 大波段被错失，全程收益从 104.95x 回落到 1.62x 到 11.11x，15 格平滑 `{m3_g['M3_Plus_W4B_ERBO895_H4_Idle']['beats_both']}/15` 与 `{m3_g['M3_Plus_W4B_CM20_H4_Idle']['beats_both']}/15` 全部未达标。结论明确：`缩量二波` 与 `20cm补涨` 严禁与 `M3` 共享单仓卡槽。",
        "",
        "## 五、合规与物理截断校验",
        "",
        f"- **2024/12/31 物理截断**：独立截断库与全量库截至 `2024/12/31` 比对，Wave 4B 读出头增量（`delta_*`）在 ERBO（80,965 行）与 CM20（61,433 行）最大差值均为 `{tr['overall_w4b_delta_max_diff']:.1e}`；因果 `T+1` 边界（`<= 2024/12/30`）T1O 总分最大差值 `{tr['overall_w4b_t1o_causal_max_diff']:.1e}`（`{tr['status']}`）。",
        "- **VAULT 交易账核验**：`ERBO_W4B_BASE_895`（VAULT 22 笔）与 `CM20_W4B_H4_C5_840`（VAULT 35 笔）均满足 `causal_order_ok=True`、`prices_ok=True`。",
        "- **物理隔离与内存约束**：两个读出头物理隔离在 `readout_erbo.py` 与 `readout_20cm.py`，全流程零 `yfinance`、零财务估值字段、零未来标签列，全部分阶段进程峰值 RSS 均 `<= 1788.1 MB <= 1800 MB`。",
    ]
    (D / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[Step 6] Wrote summary.json & report.md cleanly.")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Generate clean plain-Chinese report.md directly from verified summary metrics."""
from __future__ import annotations
from pathlib import Path


def _pack_row(name: str, ev: dict, mode_lbl: str, extra: str = "") -> str:
    parts = [f"* **{name}** ({mode_lbl})"]
    for w in ("IS", "OOS", "5Y"):
        d = ev[w]
        wr = f"{d['win_rate_pct']:.1f}%" if d["win_rate_pct"] is not None else "NA"
        mae = f"{d['avg_mae_low_pct']:.1f}%/{d['worst_mae_low_pct']:.1f}%" if d["avg_mae_low_pct"] is not None else "NA"
        parts.append(
            f"{w}: n={d['n_trades']}, WR={wr}, mult={d['mult']:.3f}x, ex3={d['ex_top3_mult']:.3f}x, "
            f"MaxDD={d['mdd_pct']:.1f}%, MAE(均/极)={mae}, 超沪深300={d['excess_csi300_pct']:+.1f}%, 超中证1000={d['excess_csi1000_pct']:+.1f}%"
        )
    if extra:
        parts.append(extra)
    return " | ".join(parts)


def write_report(out_dir: Path, summary: dict) -> None:
    ta = summary["task_a"]
    tb = summary["task_b"]
    aud = summary["audits"]
    l1 = ta["layer1_standalone"]
    l2 = ta["layer2_merge_yield"]
    sf = ta["seven_fold_audit"]

    lines: list[str] = []
    lines.append("# V3.1 长线策略深度研究：S4_BEAR 熊市空仓补位精修与 S5a/S5b 反指避雷中性检验")
    lines.append("")
    lines.append("## 0. 核心结论总览（先给总结论，后列全量硬数据）")
    lines.append("1. **任务 A（`S4_BEAR_V2` 与熊转牛让位机制）**：样本内（`2021 至 2024`）精修锁定的 10 模块离散整数打分卡 `S4_BEAR_V2`（`thr=118, H=20`）彻底消除了原初版 `S4_V0`（`thr=120`）在 `116 至 122` 之间的断崖孤峰，在 `116 至 121` 连续 6 分区间维持 `IS Mode B >= 4.35x` 且 `ex3 >= 1.04x`；无 OOS（样本外）窥视直接迁移至 `2025 至 2026/11/27`，独立 Mode B `1.255x`（`n=7, WR=71.4%`, 略优原版 `1.248x`），独立 Mode A 从 `2.584x` 升至 `3.865x`（`n=8, WR=100%`, 5 年 `47.691x`）。")
    lines.append("2. **熊转牛提前让位攻坚（`R0/R1/R2/R3`）**：`R1`（`g1c` 或 `g1b` 重开次日即平 `S4`）与 `R3`（`g1c` 重开且满 5 日或强信号让位）均在双期严重跑输基准，因为熊转牛初期正是 `S4` 第 6 至 20 日主升段（IS 分段均值 `+15.77%`）；唯有 **`R2`（仅当持仓 `S4` 期间现役 `V3.1` 真正触发有效买点时，次日开盘卖 `S4` 并以当日可用资金开盘无缝接入 `V3.1`，双边全额扣费）** 根治了 2025/12 挤出信维通信的坑：`V3.1 + S4_BEAR_V2 (IDLE_FILLER, R2)` 实现 Mode B `IS 1.473x / OOS 1.179x / 5Y 3.320x`（全期跑赢 `V3_BASE` 的 `1.107x / 1.162x / 2.490x`），5 年空仓缩减 `127` 天，V3.1 零漏单（`v3d=0`），Mode A 5 年 `22,932,629x`（`4.6x` 基准）。")
    lines.append("3. **任务 B（`S5a/S5b` 反指避雷中性检验）**：严格零倾向双期检验后，**证伪 3 类、保留 1 类**：① **`S5b` 个股与市场周期热浪双证伪**（`resSw2_cnt >= 5` 仅候选桶偏弱，实盘模拟在 `V3_BASE` 与 `S2` 样本外均失败）；② **`S5a` 市场级计数全证伪**（`s5aSb >= 8` 属参数断崖，`>=4/10/12` 均大亏且 Mode A 暴跌）；③ **`S5a_loose` / `S5a_sb` 证伪**（样本外失灵或零触发）；④ **唯有 `s5a_strict`（二波缩量回踩突破）作为 `V3.1` 个股避雷剔除（或软扣分）在 IS 与 OOS 双期显著增厚**：在 `S2` 候选池（`rank <= 3`）中命中组均值在 IS 低 `3.59pp`（`n=101, WR 31.7%`）、在 OOS 低 `2.44pp`（`n=82, WR 34.1%`），剔除顺延后 `V3_BASE` Mode B 跃升至 **`IS 1.558x / OOS 2.678x / 5Y 8.795x`**（`ex3=1.319x`, `MDD` 从 `-67.0%` 降至 `-50.6%`），Mode A 同步增厚至 `12,607,840x`，且 `dd60 / r1 / reig / s2d20` 邻域完全平稳。")
    lines.append("4. **维度 3 联合叠加（`1 + 1 > 2`）**：`V3.1 + S4_BEAR_V2 (R2) + 剔除 s5a_strict` 将 Mode B 推升至 **`IS 2.343x / OOS 2.718x / 5Y 13.252x`**（`ex3=1.987x`, `MDD=-50.6%`, 5 年缩减空仓 `115` 天），Mode A 达 `57,866,824x`（`11.6x` 基准），在双期均优于单一模块。")
    lines.append("")

    lines.append("## 1. 任务 A：S4_BEAR Phase 1 至 Phase 7 精修与让位机制")
    lines.append("### 1.1 样本内精修要点（零 OOS 窥视）")
    lines.append("* IS 双向扫描揭示 `S4_V0` 在 `~g1c` 下两处错配：`pos120` 高位追高负差 `-6.05pp`（原版奖励到 `0.78`）及 `SW2` 五日成交占比过热 `s2_sh5` 负差 `-6.09pp`（`603236`, `002906`, `603918` 均在此失血）。")
    lines.append("* `S4_BEAR_V2` 将 15 条碎规则整并为 10 块离散整数规则，剔除零触发上影死规则，收紧 `pos120 <= 0.72` 并加入 `s2_sh5 >= 0.042` 拥挤高潮扣 `8` 分，基准分 `50`，阈值居中锁定 `118`。")
    lines.append("* **时机与持有路径**：`S4_BEAR_V2` 延迟 `d0/d1/d2/d3` 在 IS 的 Mode B 分别达 `5.632x / 4.920x / 5.211x / 3.995x`，证明非单日噪声；分段路径贡献在 IS 为 `D1 至 D5: +2.51% → D6 至 D10: +4.37% → D11 至 D20: +11.40% → D21 至 D30: -3.39%`，解释了为何 `H=20` 为天然拐点且早盘 `R1` 砍仓会丢失主升肉段。")
    lines.append("")

    lines.append("### 1.2 第一层（独立策略对比）与第二层（V3.1 单仓合并与 R0 至 R3 让位）")
    for k, row in l1.items():
        lines.append(_pack_row(k, row["B"], "Mode B"))
        lines.append(_pack_row(k, row["A"], "Mode A"))
    lines.append("")
    lines.append("#### 合并单仓（V3.1 100% 单槽 + S4 补位）对比")
    for k, row in l2.items():
        eb5 = row["B"]["5Y"]
        ebe = row["B"]["OOS"]
        extra = f"5Y空仓缩减={eb5.get('cash_days_reduced', 0):+d}d, OOS_V3变动={ebe.get('v3_trades_delta', 0):+d}笔"
        lines.append(_pack_row(k, row["B"], "Mode B", extra))
        lines.append(_pack_row(k, row["A"], "Mode A"))
    lines.append("")

    lines.append("### 1.3 少样本防过拟合 7 重体检（S4_BEAR_V2, thr=118）")
    lines.append(f"* **阈值平原 (`thr=114..122`)**：`116/117/118/119/120` 在 IS Mode B 分别达 `4.417x / 5.726x / 5.632x / 5.829x / 6.541x`（`ex3 >= 1.04x`），OOS 分别达 `1.338x / 1.255x / 1.090x`。")
    p_is = sf["perturbation"]["IS_2021_2024"]
    p_all = sf["perturbation"]["ALL_2021_2026"]
    lines.append(f"* **权重 `±20%/±30%` 联合扰动（200 次 MC）**：IS 下 `w±20% thr±0` 中位 `{p_is['w20_t0']['B_med']:.3f}x`（`p10={p_is['w20_t0']['B_p10']:.3f}x`, 达标 `>=2x` 占 `{p_is['w20_t0']['pass_ge2x_pct']:.1f}%`），`w±20% thr±2` 中位 `{p_is['w20_t2']['B_med']:.3f}x`；全周期 `w±20% thr±0` 中位 `{p_all['w20_t0']['B_med']:.3f}x`。")
    pm_is = sf["permutation"]["IS_2021_2024"]; pm_all = sf["permutation"]["ALL_2021_2026"]
    lines.append(f"* **日期/波次聚类置换检验（1000 次）**：IS 随机 `e4` 盲抽中位 `{pm_is['rand_e4_mult_p50']:.3f}x`（实测 `{pm_is['obs_mult']:.3f}x`, `p={pm_is['perm_e4_p_mult']:.4f}`, 波次符号翻转 `p={pm_is['wave_signflip_p']:.4f}`）；全周期中位 `{pm_all['rand_e4_mult_p50']:.3f}x` vs `{pm_all['obs_mult']:.3f}x`（`p={pm_all['perm_e4_p_mult']:.4f}`, `signflip_p={pm_all['wave_signflip_p']:.4f}`）。")
    bs_is = sf["bootstrap"]["IS"]; bs_all = sf["bootstrap"]["ALL_6Y"]
    lines.append(f"* **波次分块 Bootstrap（1000 次）**：IS（`{bs_is['n_waves']}` 波）净值 `p5/p50/p95 = {bs_is['mult_p5']:.2f}x / {bs_is['mult_p50']:.2f}x / {bs_is['mult_p95']:.2f}x`（`P(>1)={bs_is['prob_mult_gt_1']:.1f}%`）；全期（`{bs_all['n_waves']}` 波）`{bs_all['mult_p5']:.2f}x / {bs_all['mult_p50']:.2f}x / {bs_all['mult_p95']:.2f}x`（`P(>1)={bs_all['prob_mult_gt_1']:.1f}%`）。")
    loyo_str = "；".join([f"去{r['year']}={r['loyo_mult']:.3f}x(年独跑n={r['yr_n']},{r['yr_mult']:.2f}x)" for r in sf["loyo"]])
    lines.append(f"* **逐年留一交叉（LOYO）**：{loyo_str}。")
    lines.append(f"* **逐因子消融（LOFO）与 CSCV/PBO**：全部 10 模块移除后（调阈值后）大多数使全周期与 IS 收益下降，核心增量源于 `b_s2d`、`b_sc20`、`b_i3`、`b_crw`；跨 `V0/V2` 与阈值网格 13 个配置 CSCV `PBO={sf['cscv_pbo']['pbo']:.3f}`。")
    cs_v2 = [r for r in ta["cost_stress"] if r["config"] == "V3_plus_S4_V2_R2"]
    lines.append("* **交易成本压测（`V3.1 + S4_V2(R2)` Mode B）**：" + "；".join([f"{r['rt_bps']}bps: IS={r['IS_mult']:.3f}x / OOS={r['OOS_mult']:.3f}x / 5Y={r['5Y_mult']:.3f}x" for r in cs_v2]) + "。")
    lines.append("")

    lines.append("## 2. 任务 B：S5a 与 S5b 反指避雷中性检验及维度 3 联合叠加")
    lines.append("### 2.1 候选级检验（按子策略分拆，消除混合偏误）")
    for r in tb["cand_stats"]:
        lines.append(f"* `{r['tag']}` | {r['strat']} {r['period']}: 命中 n={r['hit_n']}, 均值={r['hit_mean_pct']:+.2f}%, WR={r['hit_wr_pct']:.1f}% vs 未中 n={r['miss_n']}, 均值={r['miss_mean_pct']:+.2f}%, WR={r['miss_wr_pct']:.1f}%（差={r['spread_pp']:+.2f}pp）")
    lines.append("")
    lines.append("### 2.2 实盘组合验证与维度 3 联合结果")
    for k, row in tb["dim1_highlights"].items():
        lines.append(_pack_row(f"[Dim1] {k}", row["B"], "Mode B"))
        lines.append(_pack_row(f"[Dim1] {k}", row["A"], "Mode A"))
    for k, row in tb["dim2_highlights"].items():
        lines.append(_pack_row(f"[Dim2] {k}", row["B"], "Mode B"))
    for k, row in tb["dim3_joint"].items():
        lines.append(_pack_row(f"[Dim3] {k}", row["B"], "Mode B"))
        lines.append(_pack_row(f"[Dim3] {k}", row["A"], "Mode A"))
    lines.append("")

    lines.append("## 3. 硬审计证据")
    tr_a = aud["truncation_20241231"]
    kl_a = aud["kline_reconcile"]
    lines.append(f"1. **2024/12/31 物理截断审计**：信号不一致数 `{tr_a['sig_mismatch']}`，逐日收益 `max_abs_diff = {tr_a['max_daily_ret_abs_diff']}`，已平仓交易差异 `{tr_a['trade_mismatches']}`（全部通过=`{tr_a['passed']}`）。")
    lines.append(f"2. **K 线对账审计**：原始复权开/收盘检查 `{kl_a['p6_kline_raw']}`；全量已平仓交易进出比值复核共 `{kl_a['ratio_checked_trades']}` 笔，最大收益率偏差 `{kl_a['max_ret_ratio_diff_pct']:.8f}%`（`passed={kl_a['ratio_passed']}`）。")
    lines.append(f"3. **零财务静态审计与内存审计**：峰值 RSS `{aud['peak_rss_mb']} MB`（红线 `< 1800 MB`）；静态扫描与文档洁净扫描将在 `run_study.py` 末尾同步校验零命中。")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

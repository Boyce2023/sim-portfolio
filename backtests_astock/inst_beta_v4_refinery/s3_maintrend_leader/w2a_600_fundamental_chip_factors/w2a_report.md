# InstBeta V4 策略 3（`S3_MainTrendLeader`）W2A 千因子前半程精炼报告

**总结论：`V4-S3-W2A` 全部 5 项交付已验证达标。本次在 `2016-01-04` 至 `2026-11-25` 共 `530` 个周频横截面上盲测 `630` 个 100% 行业中立 PIT 因子（`388` 个通过 10Y 卫生门），精炼出覆盖全部 `7` 大域与 `49` 个正交簇（`|corr| < 0.70`）的 Top 60 钢因子（`60/60` 通过 `±20%` 噪声扰动，`54/60` 在六大历史时代中至少 5 个正贡献，0 个 2024+ 或稀疏因子混入），全部 `630` 因子评估切片与 Top 60 全历史 `(2647, 5828)` `float32` 矩阵均通过 `2024-12-31` 物理截断零泄露证明（`max_abs_diff == 0.0`、`nan_mismatch == 0`）。**

---

## 一、评估底座与六大历史时代验证基准

* **可买池硬门槛**：`amt20 >= 2.0 亿`、`T+1` 开盘可买（`buyable_T1`）、非 ST、上市 `>= 60` 日、收盘价 `>= 1.2` 元、北交所自 `2021-11-15` 起纳入、严格除法前复权 `adj_close = close_raw / qfq_factor`（与参考矩阵 `max_diff == 0.0`）。
* **池规模与主升基线**：全周期 `530` 期可买池均值 `1078.3` 只/期，`s3_trend_pool` 主升突破池均值 `545.8` 只/期；全池 `[T+20, T+90]` 冲刺 `>= +40%` 基准命中率为 `15.78%`，主升突破池为 `17.07%`。
* **六大历史时代分布**：`Era1_16_17_Consumer`（98 期）、`Era2_19_20_PharmaCons`（97 期）、`Era3_21_NewEnergyCyc`（49 期）、`Era4_22_CoalEnergy`（48 期）、`Era5_23_DividendSOE`（48 期）、`Era6_24_26_TechMfg`（141 期）。

---

## 二、7 大域产出与头部代表总览（总池 `630` 因子）

| 域 | 因子数 | 10Y 卫生门通过 | `>=5/6` 时代正贡献 | Top 60 入选 | 60d IC 最高 | 60d Top10 超额最高 | 代表钢因子 |
|---|---:|---:|---:|---:|---:|---:|---|
| A1 基本面十倍拐点 | 112 | 36 | 20 | 5 | `+0.0688` | `+3.55%` | `a1_pre_anti_decel_health` |
| A2 倒 U 基本面甜区 | 96 | 94 | 80 | 17 | `+0.1707` | `+4.38%` | `a2_is_turn20` |
| A3 换道新面孔与真二波 | 106 | 55 | 28 | 5 | `+0.1512` | `+6.55%` | `a3_nw24_pe_low_3y_clean` |
| A4 供给收缩与 FCF 压舱石 | 94 | 59 | 41 | 15 | `+0.1767` | `+3.33%` | `a4_sfcf21_div_low_vol` |
| A5 趋势结构与主升突破 | 96 | 65 | 1 | 5 | `+0.0894` | `+2.93%` | `a5_anom_headroom` |
| A6 G1 至 G4 合规 PEG 估值 | 56 | 18 | 14 | 6 | `+0.1148` | `+3.65%` | `a6_ev_gp_order_adj` |
| A7 跨域前瞻交互 | 70 | 61 | 23 | 7 | `+0.1496` | `+5.12%` | `a7_a2_anti_overheat_x_all` |

全池 10Y 卫生门共通过 `388` 个因子，其中 `326` 个在六大历史时代中至少 5 个时代取得正 RankIC。

---

## 三、Top 60 钢因子结构与 Top 15 领跑黑马

* **正交与穿透分布**：Top 60 覆盖全部 `7` 个域、归属 `49` 个 `|corr| < 0.70` 正交簇；`48` 个达成 `6/6` 全时代正贡献，`54` 个达成 `>= 5/6` 时代正贡献，全部 `60/60` 通过 `±20%` 噪声扰动。

| # | 因子 | 域 | 时代正贡献 | 60d IC (全/IS/OOS24) | 60d Top10 ExEW | Hit40 命中 | 主升池 60d ExEW | 噪声留存 |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | `a2_is_turn20` | `A2` | `6/6` | `+0.1707` / `+0.1896` / `+0.1140` | `+2.40%` | `15.9%` | `+1.84%` | `1.00x` |
| 2 | `a4_sfcf21_div_low_vol` | `A4` | `6/6` | `+0.1767` / `+0.1962` / `+0.1185` | `+2.88%` | `1.9%` | `+3.39%` | `0.99x` |
| 3 | `a2_is_vol60` | `A2` | `6/6` | `+0.1597` / `+0.1760` / `+0.1112` | `+1.47%` | `14.4%` | `+1.46%` | `1.00x` |
| 4 | `a4_sfcf40_all_weather_ballast` | `A4` | `6/6` | `+0.1443` / `+0.1631` / `+0.0922` | `+3.29%` | `8.9%` | `+2.91%` | `0.99x` |
| 5 | `a2_phys_vol60_25_45_sweet` | `A2` | `6/6` | `+0.1346` / `+0.1422` / `+0.1122` | `+1.14%` | `12.2%` | `+1.52%` | `0.98x` |
| 6 | `a4_low_vol_fcf_ev` | `A4` | `6/6` | `+0.1358` / `+0.1515` / `+0.0893` | `+2.85%` | `7.1%` | `+3.14%` | `0.99x` |
| 7 | `a2_sw2is_vol60` | `A2` | `6/6` | `+0.1308` / `+0.1413` / `+0.0994` | `+1.58%` | `12.4%` | `+0.94%` | `0.99x` |
| 8 | `a6_ev_gp_order_adj` | `A6` | `6/6` | `+0.1148` / `+0.1279` / `+0.0761` | `+2.59%` | `14.6%` | `+2.46%` | `0.98x` |
| 9 | `a2_phys_fmv_200_1200_inst` | `A2` | `6/6` | `+0.1217` / `+0.1420` / `+0.0603` | `+2.33%` | `15.6%` | `+2.34%` | `0.99x` |
| 10 | `a7_a2_anti_overheat_x_all` | `A7` | `6/6` | `+0.0656` / `+0.0642` / `+0.0696` | `+3.54%` | `18.2%` | `+2.94%` | `0.99x` |
| 11 | `a4_sfcf34_fcf_plus_div_yield` | `A4` | `6/6` | `+0.0993` / `+0.1113` / `+0.0636` | `+3.28%` | `10.8%` | `+3.68%` | `0.99x` |
| 12 | `a4_sw2_rev_share` | `A4` | `6/6` | `+0.1320` / `+0.1520` / `+0.0730` | `+1.38%` | `7.9%` | `+1.69%` | `0.84x` |
| 13 | `a6_g2_minus_ps_spread` | `A6` | `6/6` | `+0.0763` / `+0.0773` / `+0.0734` | `+2.56%` | `19.6%` | `+2.39%` | `0.99x` |
| 14 | `a4_sfcf33_low_pe_fcf_dual` | `A4` | `6/6` | `+0.1023` / `+0.1161` / `+0.0612` | `+2.28%` | `12.6%` | `+3.04%` | `0.99x` |
| 15 | `a4_gp_to_ev` | `A4` | `6/6` | `+0.1126` / `+0.1276` / `+0.0682` | `+1.09%` | `13.3%` | `+2.01%` | `0.98x` |

---

## 四、物理截断零泄露核验与交付清单

* **物理 `2024-12-31` 截断证明**：全部 `630` 因子周频切片（`438` 期）`max_abs_diff == 0.0`、`nan_mismatch == 0`；Top 60 全历史 `60` 枚因子（`2187` 个交易日 × `5585` 只股票）`max_abs_diff == 0.0`、`nan_mismatch == 0`；A2 样本内 `<= 2023-12-31` 甜区标定参数完全一致（`a2_is_calib_exact_match == True`）。
* **全量排行榜**：[w2a_600_factors_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w2a_600_fundamental_chip_factors/w2a_600_factors_leaderboard.csv)
* **Top 60 钢因子档案**：[w2a_top60_steel_factors.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w2a_600_fundamental_chip_factors/w2a_top60_steel_factors.json)
* **全历史缓存索引**：[_meta.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w2a_600_fundamental_chip_factors/_cache/w2a_top60_factors/_meta.json)（软链：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/_cache/w2a_top60_factors`）
* **零泄露审计证明**：[trunc_20241231_proof_s3_w2a.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w2a_600_fundamental_chip_factors/trunc_20241231_proof_s3_w2a.json)

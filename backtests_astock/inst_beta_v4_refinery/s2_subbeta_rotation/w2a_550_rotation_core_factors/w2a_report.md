# InstBeta V4 策略 2（`S2_SubBetaRotation`）第 2A 波千因子海选报告

**总结论：`V4-S2-W2A` 已在 `04:06 CST` 前全部达标封盘。本次在 `2016-01-04` 至 `2026-11-26` 全市场每 `5` 个交易日 `530` 个轮动横截面上盲测了 `587` 个严格 PIT 单因子，选出覆盖全部 `8` 大域与 `51` 个正交簇的 Top 60 钢因子（`60/60` 通过 `±20%` 噪声扰动，`60` 份 `(2647, 5828)` 全历史矩阵已缓存并软链），全量 `587` 因子切片与 Top 60 全历史矩阵全部通过 `2024-12-31` 物理截断零差异证明（`max_abs_diff == 0.0`、`nan_mismatch == 0`），单进程峰值 RSS 全程 `<= 1460.6 MB`。**

---

## 一、实盘可买池与市场状态切分（严格无未来泄露）

* **入池硬门槛**：`amt20 >= 2.0 亿`（`auction.db` 实盘流动性门）、剔除 ST / 停牌 / `T+1` 一字涨停（`buyable_T1`）/ 北交所 / 上市 `< 60` 日 / 收盘价 `< 1.2` 元 / 严格 PIT 未盈利科创板 `-U`（`pit_unprofitable_star.npy`）。
* **可买池均值**：全周期 `530` 期平均 `1067.9` 只/期（`Guard 16–20` 共 `244` 期均值 `661.5` 只，`IS 21–24` 共 `194` 期均值 `1123.1` 只，`OOS 25–26` 共 `92` 期均值 `2029.2` 只）。
* **因果状态切分**：按滚动 `SW2` 领先板块留存度 `Jacc5`、Top3 收益剪刀差与成交额 HHI 实时区分 **单极主线期 `Unipolar`（`339` 期：Guard `154` / IS `126` / OOS `59`）** 与 **快轮期 `FastRot`（`191` 期：Guard `90` / IS `68` / OOS `33`）**，已通过 `2024-12-31` 物理截断零差异核验（`regime_trunc_20241231_pass == true`）。
* **同期基准（`T+1` 开盘至 `T+H` 收盘扣 `30 bps` 净收益）**：
  * 全周期 `10d` / `20d`：`CSI300` 均值 `+0.18%`（`51.7% WR`）/ `+0.34%`（`51.5% WR`）；等权可买池 `pool_ew` 均值 `-0.38%`（`45.6% WR`）/ `-0.45%`（`44.3% WR`）。
  * `Unipolar` `20d`：`CSI300` `+0.51%`（`52.7% WR`），`pool_ew` `-0.42%`（`43.5% WR`）。
  * `FastRot` `20d`：`CSI300` `+0.04%`（`49.5% WR`），`pool_ew` `-0.49%`（`45.8% WR`）。

---

## 二、8 大域盲测总览（共 `587` 因子，`372` 个通过卫生门）

| 域 | 总数 | 卫生通过 | 最高评分 | 20d Top5 最高净收益 | `Unipolar` 20d 最高 | `FastRot` 20d 最高 | 代表钢因子 |
|----|------|----------|----------|---------------------|---------------------|--------------------|------------|
| `D1` 去央国企 `SW2/SW3` 起爆扩散 | `96` | `71` | `4.26` | `+0.13%` | `+0.41%` | `+0.31%` | `d1_sw2_br_ma20_chg10` |
| `D2` 行业真龙与微结构 | `84` | `50` | `20.06` | `+0.54%` | `+0.65%` | `+0.35%` | `d2_cap_log_fmv` |
| `D3` `S3_D5` 反滞后旧王与新面孔 | `74` | `36` | `7.49` | `+0.38%` | `+0.06%` | `+0.93%` | `d3_nf_non_crowd_x_dbl_inflect` |
| `D4` `E_DUAL` 双引擎公募与次新拐点 | `74` | `57` | `16.25` | `+1.82%` | `+2.34%` | `+1.59%` | `d4_pm_w_chg_1q` |
| `D5` 前瞻三表加速与估值剪刀差 | `74` | `64` | `16.74` | `+0.86%` | `+1.12%` | `+0.75%` | `d5_pre_implied_ep` |
| `D6` 两融活跃锁筹与盘口微结构 | `61` | `39` | `11.33` | `+0.50%` | `+0.52%` | `+2.89%` | `d6_rzye_to_amt20` |
| `D7` 严格 PIT 概念首纳与主营匹配（2021+） | `64` | `32` | `12.53` | `+0.82%` | `+0.24%` | `+1.84%` | `d7_ir_qa_cnt_30d` |
| `D8` 美股链映射与防守抗跌切换 | `60` | `23` | `16.15` | `+0.40%` | `+0.59%` | `+2.29%` | `d8_def_rotate_back_tech_core` |

---

## 三、核心实证发现与 Top 15 钢因子

1. **无条件广度 RankIC 会误选尾部接飞刀，买方评分必须对齐 Top5 可买超额**：单纯追求高 IC 会选出 `d8_us_ex_minus_stk_20d`（`IC +0.0816`，但 `20d Top5` 均值 `-1.42%`）；对齐 Top5 净收益与超额收益后，`d4_pm_w_chg_1q`（`20d Top5 +1.82%`，相对可买池超额 `+2.25%`，`Unipolar +2.34%`）、`d4_pm_cnt_chg_1q`（`+1.53%`，`55.7% WR`）、`d5_pre_implied_ep`（`+0.86%`，`IC +0.0659`）成为真正可交易的高胜率底座。
2. **快轮期与主线期结构分化显著**：`Unipolar` 主线期公募增配斜率、半年度低基数与业绩预告惊喜（`D4`、`D5`、`D1` 广度增量）领先；`FastRot` 快轮期由散户恐慌情绪（`d6_gb_panic_ratio` `+2.89%`、`59.5% WR`）、互动易密集调研实锤（`d7_ir_qa_cnt_30d` `+1.84%`、`30d Top10 64.0% WR`）、TMT 深跌切回科技（`d8_def_rotate_back_tech_core` `+1.35%`、`62.5% WR`）及次新双拐点（`d3_nf_non_crowd_x_dbl_inflect` `+0.93%`）主导。
3. **Top 60 领域与正交簇覆盖**：Top 60 钢因子均匀覆盖全部 `8` 大域（`D5` `27` 个、`D4` `11` 个、`D7` `6` 个、`D8` `5` 个、`D1` `5` 个、`D2` `2` 个、`D6` `2` 个、`D3` `2` 个），横跨 `51` 个绝对 Spearman 相关系数 `< 0.70` 的正交簇，全部 `60/60` 通过 `±20%` 噪声扰动测试。

---

## 四、铁门验收清单与交付路径

* **全量排行榜**：[w2a_550_factors_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w2a_550_rotation_core_factors/w2a_550_factors_leaderboard.csv)
* **Top 60 钢因子档案**：[w2a_top60_steel_factors.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w2a_550_rotation_core_factors/w2a_top60_steel_factors.json)
* **2024-12-31 物理截断证明**：[trunc_20241231_proof_s2_w2a.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w2a_550_rotation_core_factors/trunc_20241231_proof_s2_w2a.json)（`587` 因子切片 `max_abs_diff = 0.0`、`nan_mismatch = 0`；Top 60 全历史 `2187` 天 × `5585` 只股票 `max_abs_diff = 0.0`、`nan_mismatch = 0`）
* **全历史 `(2647, 5828)` 缓存与共享软链**：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/_cache/w2a_top60_factors`（含 `60` 份 `.npy` 与 `_meta.json`）

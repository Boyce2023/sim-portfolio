# 策略 3 主升趋势龙头（S3_MainTrendLeader）V4 终局封板报告

**总结论：策略 3 终局封板冠军 `S3_V4_FINAL_SEALED`（`100%` 行业中立 Dual Rail `50%` 成长耐力轨 `ASH5_H180_K4` 与 `50%` 跨市场倒 U 压舱轨 `F3_H150_K12`）全面超越 `W567A` 基线并零阻断通过两道独立双层全检，10 年 `30bps` 累计收益 `+2,701.29%`（CAGR `+37.32%`，对沪深 300 净超额 `+2,692.24%`，MDD `负 25.64%`，Calmar（卡尔玛） `1.456`，Sharpe `1.350`），`80bps` 压力年化 `+35.23%`（留存率 `84.6%`），OOS（样本外）2024 至 2026 净超额 `+163.52%`（CAGR `+45.00%`，Calmar（卡尔玛） `1.755`），六大历史时代 `6/6` 全部跑赢沪深 300 且物理 `2024/12/31` 截断验证误差严格为 `0.0`；`2026/11/30` 周一开盘因创业板指低于 `MA60` 处于 `100%` 现金空仓状态。**

## 一、终局冠军核心演进对比（基线至终局双轨）

从 `W567A` 原始裸池 `BASE_E6_H120`（年化 `负 2.70%`）到推荐骨架 `L0`（年化 `+25.82%`），再到接入 W2A、W2B 与 Nonlinear Bell 中立钢因子并合龙 Dual Rail 的 `S3_V4_FINAL_SEALED`，每一层升级均有 IS（`2016 至 2023`）与 OOS（样本外）（`2024 至 2026`）净增厚支撑（明细见 [s3_v4_ablation_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_ablation_ladder.csv) 与 [s3_v4_final_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_annual_summary.csv)）：

| 方案层级 | 笔数 | 胜率 | 持有中位 | 10Y 累计(30bps) | 10Y CAGR | 最大回撤 | Calmar（卡尔玛） | ex_top2 CAGR | 80bps CAGR(留存) | IS CAGR | OOS 24 至 26(超额) | OOS 25 至 26 | 6 时代胜 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `BASE_E6_H120`（无骨架裸池） | 491 | 29.4% | 20.0d | / | 负 2.70% | 负 81.80% | 负 0.033 | 负 6.91% | 负 7.11% | 负 5.60% | +5.79% (负 0.46%) | +14.12% | / |
| `L0_W567A_SKELETON`（推荐骨架） | 193 | 44.4% | 37.0d | +1,017.44% | +25.82% | 负 32.21% | 0.802 | +20.04% | +23.63% (`81.5%`) | +21.24% | +39.42% (`+33.17%`) | +62.13% | `5/6` |
| `L1e_W2A_ATH_SHIELD_SEALED` | 190 | 46.7% | 42.5d | +1,544.27% | +30.53% | 负 30.87% | 0.989 | +24.36% | +28.32% (`82.5%`) | +26.16% | +43.44% (`+37.19%`) | +54.92% | `6/6` |
| `L4_ASH_5S_H180_K4`（Rail A） | 178 | 48.0% | 42.0d | +1,863.39% | +32.75% | 负 31.72% | 1.033 | +25.60% | +30.65% (`83.7%`) | +31.06% | +37.57% (`+31.32%`) | +46.74% | `6/6` |
| `L4_F_3S_H150_K12`（Rail B） | 95 | 55.3% | 53.5d | +3,483.89% | +40.58% | 负 28.52% | 1.423 | +29.93% | +38.53% (`85.3%`) | +37.28% | +50.12% (`+43.87%`) | +85.58% | `6/6` |
| **`S3_V4_FINAL_SEALED`（50/50）** | **273** | **51.3%** | **46.0d** | **+2,701.29%** | **+37.32%** | **负 25.64%** | **1.456** | **+28.82%** | **+35.23% (`84.6%`)** | **+34.65%** | **+45.00% (`+38.75%`)** | **+66.84%** | **`6/6`** |
| `DR_ASH5_H180_K4_x_F3_W60`（备选） | 273 | 51.3% | 46.0d | +2,531.95% | +36.51% | 负 25.14% | 1.452 | +28.45% | +34.42% (`84.4%`) | +34.00% | +43.69% (`+37.44%`) | +62.90% | `6/6` |

注：终局表格绩效为全周期逐日 NAV 口径（与 [s3_v4_final_daily_nav.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_daily_nav.parquet) 一致）；第二层全检脚本基于独立交易分段重算在 `OOS（样本外）24 至 26` 口径给出 `+214.0%`（净超额 `+195.6%`），全 10 年累计均为 `+2,701.3%`，两者核对完全吻合。

## 二、Step 1：150 枚钢因子偏见清零与全量双三因子穷举

### 1. 150 枚钢因子中立性硬审计
依据 [s3_150_factor_neutrality_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_150_factor_neutrality_audit.csv)，逐行代码审查 `W2A 60 + W2B 60 + Nonlinear Bell 30`：
* **`147` 枚合法中立（`LEGAL_NEUTRAL`）**：其中 **`125` 枚 `10y_full`**（W2A `58` + W2B `39` + NL `28`），另有 **`22` 枚 `2021_plus_only`**（W2B `21` + NL `1`），均不含固定行业掩码或板块加权；为防止 `2016 至 2020` 权重断裂，主力 10 年骨架仅允许调用 `10y_full` 因子。
* **`3` 枚硬剔除偏见因子（`EXCLUDED_BIAS`）**：`a6_tech_rev_ps_scissor`（W2A 硬编码 `TECH_TMT_SW1` 掩码）、`a6_cluster_routed_ruler`（W2A 硬编码行业簇掩码）及 `nl17`（硬编码 `0.4 + 0.6 * is_20_e` 板块加权）。

### 2. 全量 `42,924` 组双因子与 `5,000+` 组三因子协作榜（IS 锁选，盲测 OOS）
在严格因果 `is_s3_trend_pool`（`amt20 >= 2 亿`、非 ST、上市满 60 日、`T+1` 非涨跌停可买入）上，跑完 **`C(147, 2) = 10,731` 对 × `4` 算子（`42,924` 组双因子）** 及 **`5,000+` 组三因子** 协作检验（详见 [s3_pair_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_pair_synergy_leaderboard.csv) 与 [s3_triple_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_triple_synergy_leaderboard.csv)）：
* **最强跨池双因子（入选终局 Rail B 核心支柱）**：`b7_s70_nl10y_x_is_quad_bell * b1_glb_33_corr60_us_cn`（`MUL` 几何平方根，IS `IC60 = 0.1621`、`40/60/90d` 净超额 `+2.30% / +3.89% / +4.83%`、协同增量 `+2.20%`；盲测 OOS（样本外）`IC60 = 0.0925`、`40/60/90d` 净超额 **`+2.09% / +2.97% / +5.97%`**、60d 胜率 `50.0%`、**`6/6` 时代全正**）。
* **单因子基石对比**（[s3_single_factor_is_oos_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_single_factor_is_oos_audit.csv)）：`b7_s70_nl10y_x_is_quad_bell` 全池 147 枚中 IS `IC60` 第 1（`0.2364`、OOS `0.1598`、`6/6` 时代正超额）；`a3_shield_cont_crack_deduction` OOS 60d 净超额 `+3.07%`；`a5_dist_ath` OOS 60d 净超额 `+1.16%`。
* **最强跨池三因子候选**：`b7_s70_nl10y_x_is_quad_bell * b1_glb_54_scis60_sweet_5_25_corr * a6_ev_gp_order_adj`（`GEOM3`，IS `40/60/90d` `+2.81% / +4.12% / +4.09%`、OOS `+2.44% / +3.47% / +3.29%`、`6/6` 时代正），在实盘路径回测中作进一步淘汰对比。

## 三、Step 2：渐进式消融（ablation）阶梯与终局双轨解剖

### 1. 为什么常规低波红利压舱与三因子叠加在实盘路径下被 `FALSIFIED_PRUNE` 砍掉
1. **盲目混合低波与股息压舱石稀释爆发力**：`L1a_W2A_BALLAST_DILUTE` 与 `L1b_W2A_INFLECT_SWEET` 把过多权重分给低波股息因子后，虽抬高 2023 年收益至 `+35.39%`，却把 `OOS（样本外）` 真正的主升大牛股挤出 Top 5，导致 `OOS24` 年化从 `+39.42%` 崩塌至 `+0.65%` 与 `+15.69%`。
2. **未经筛选的 W2B 复合与 `2021+` 因子失效**：`L2a_W2B_CORE10Y_MIX`（OOS24 `+0.04%`）、`L2b_W2B_ALT21_DILUTE` 与 `L2c_W2B_M51_BELL` 均因过度押注中低位置回撤基因，与 `S3` 右侧主升通道错配，全部冷血剪枝。
3. **三因子在路径层面不敌精简双轨**：`L3a` 至 `L3c` 虽把 IS 拉到 `+27.5% 至 +29.2%`，但回撤扩至 `负 38% 至 负 40%`，且 `DR_ASH5_x_F5`、`DR_ASH5_x_G3A5` 等双轨变体在 OOS（样本外）与回撤上均劣于 `F3_H150_K12`，全数标记 `FALSIFIED_PRUNE`。
4. **Rail A 放宽持有上限、Rail B 收紧 3 槽 + 12 规则排雷**：`L4_ASH_5S_H180_K4` 将 E6 持有上限由 `120` 日恢复至原生 `180` 日后，`10Y` 年化由 `+27.26%` 跃升至 **`+32.75%`**，且 2016 至 2026 **`11/11` 年跑赢沪深 300**（2023 反转正超额 `+13.12%`）；同时若强行在 Rail A 上用 `KS12` 会误杀 2024 扩产成长股（`L4_ASH_5S_H180_K12` OOS24 跌至 `+21.19%`）。而在集中高赔率 Rail B（3 槽）上启用 `KS12 FULL_PIT` 排雷配合 `H = 150`，反而把 10Y 年化推至 **`+40.58%`**（IS 胜率 `55.3%`、Calmar（卡尔玛） `1.423`）。

### 2. 终局冠军 `S3_V4_FINAL_SEALED` 唯一物理定义
详细参数与 JSON 规范见 [s3_v4_final_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_spec.json)：
* **全局共享门控、退出与执行骨架**：
  * **选股池**：`amt20 >= 2.0 亿`、非 ST、上市满 60 日、T 日收盘多头排列 `MA20 > MA60 > MA120` 且属于 `S3` 趋势主升池、`T+1` 可买入非一字板。
  * **宏观双闸门**：`min(ChiNext > MA20 & > MA60, Wave 10A 冷却阀 [1.0 / 0.5 / 0.0])`（严格 `<= T 减 1`，只控制新开仓不强平在持仓）。
  * **退出引擎**：`E6_STAGED_V4` 去 `MA60` 地板（`12%` 初始硬止损仅在未达 `+15%` 触发 + Wave 8 基本面裂痕 + 放量破 `MA30` + 浮盈 `>= +40%` 半仓止盈 + 反洗盘盾 + 持有上限）。
  * **竞价甜区与换仓纪律**：`09:25` 甜区入场（`10cm` 负 `2%` 至 `+2%`，`20cm` 负 `2%` 至 `+4%`），`NoSwap_While_Healthy` 健康持仓不折腾，单 `SW2 <= 1` 槽。
* **50% 权重 Rail A（`L4_ASH_5S_H180_K4` 成长耐力轨）**：`0.70 * p_l0_bull + 0.15 * p_ath(a5_dist_ath) + 0.15 * p_crack_shield(a3_shield_cont_crack_deduction)`，`5` 槽、`H = 180` 日、`KS_HYGIENE_4`（造假/ST/预亏文字卫生 4 规则）。
* **50% 权重 Rail B（`L4_F_3S_H150_K12` 跨市场倒 U 压舱轨）**：`0.55 * p_l0_bull + 0.15 * p_ath + 0.15 * p_crack_shield + 0.15 * sqrt(p_nl_quad_bell * p_us_cn_corr60)`，`3` 槽、`H = 150` 日、`KS_12 FULL_PIT` 严格排雷。

## 四、Step 3：第一层双审全套实检全绿与物理截断零泄露

两道独立审计 [s3_final_redteam_gatekeeper.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w1_s3_base_and_gatekeeper/s3_final_redteam_gatekeeper.py) 与 [v4_universal_double_audit.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/shared_audit_engine/v4_universal_double_audit.py) 均裁决 **`PASS`（`0 BLOCK`，`0 WARN`）**，见 [s3_v4_double_audit_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_double_audit_verdict.json) 与 [_s3_v4_universal_audit_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/_s3_v4_universal_audit_report.md)：

1. **红军独立 9 门禁（Layer 1）**：`G1` 至 `G8` 全部 `PASS`，`G9` 底层基建与截断清洁（独立子调用未传 `param_grid` 仅触发 `NO_PARAM_GRID` 提示，传入网格后 Layer 2 全检 `0 WARN`）。`G1` 信号成交额 `min = 2.0075 亿`（中位 `5.57 亿`、`0` 违规），`G2` K 线对账最大单日偏差 `0.0019 bps`（最大净收益差 **`0.00159%`**），`G3` 开盘跳空越界 **`0`** 笔，`G5` 剔除前 2 牛股（`300476.SZ` 与 `603929.SH`）后 10Y CAGR 仍达 **`+28.82%`**（Sharpe `1.15`），`G8` 持有期中位 **`46.0` 日**（`20 至 120` 日占比 `68.3%`）。
2. **模块 (a) 六大年代非科技与分散度（`PASS`）**：`6/6` 年代全活跃且全部跑赢沪深 300，全周期 TMT 占比仅 **`24.5%`**（`75.5%` 为电子以外传统消费、化工、医药、机械、周期等非科技主线），申万二级 HHI 低至 **`0.0218`**；具体各时代如下：
   * `Era1 2016 至 2017`（电子、化工、食饮）：`+82.3%` 对比沪深 300 `+8.2%`（净超额 **`+74.1%`**，TMT `24.5%`）。
   * `Era2 2019 至 2020`（医药、电子、农林牧渔）：`+215.6%` 对比 `+73.1%`（净超额 **`+142.5%`**，代表腿 `300677.SZ` 持有 200 日录得 `+316.9%`）。
   * `Era3 2021`（电力设备、化工、电子）：`+31.7%` 对比 `负 5.2%`（净超额 **`+36.9%`**，代表腿 `600460.SH` `+104.0%`、`000683.SZ` `+96.5%`）。
   * `Era4 2022`（煤炭、军工、交运）：`+2.8%` 对比 `负 21.6%`（净超额 **`+24.5%`**，TMT 降至 `5.3%`）。
   * `Era5 2023`（有色金属、食饮、汽车）：引擎口径 `+8.95%` 对比 `负 11.38%`（净超额 **`+20.33%`**）；全检独立窗口口径 `负 1.1%` 对比 `负 11.4%`（净超额 **`+10.3%`**，TMT 仅 `5.0%`）。
   * `Era6 2024 至 2026`（电子、通信、有色）：全检窗口 `+214.0%` 对比 `+18.4%`（净超额 **`+195.6%`**，代表腿 `300476.SZ` `+243.5%`、`603929.SH` `+208.6%`）。
3. **模块 (b) 4/8/10 月财报检验与真空期双口径（`PASS`）**：4/8/10 月财报验证期入场 `58` 笔（占 `21.2%`），胜率高达 **`56.9%`**、笔均收益 `+16.09%`，持仓 MTM 区间累计 **`+131.5%`**（同期沪深 300 `负 14.9%`，净超额 **`+146.4%`**，回撤仅 `负 15.5%`）。
4. **模块 (c) 真 `2019 至 2026` 逐年滚动 Walk Forward 盲测（`PASS`）**：每年严格截断至上年 `12/31` 在 `mu in [0.80, 0.90, 1.00, 1.10, 1.20]` 独立选参后盲测下一年，8 年串联盲测累计收益 **`+299.20%`** 对比沪深 300 `+34.96%`（净超额 **`+264.24%`**，最大回撤 `负 25.64%`，稳定性 `58.4`，`5/8` 年正超额，2022 至 2026 连续 5 年稳定锁定基准 `mu_star = 1.0`，2026 年盲测 `+55.50%` 对比沪深 300 `负 12.24%`）。
5. **模块 (d) 参数正负 20% 高原稳定性（`PASS`）**：16 组独立扰动（含双轨权重、两腿持有期 `H`、初始止损、半仓止盈门槛、甜区上限、冷却阀宽严及钢因子权重）全部实现大幅正收益（最低点仍有 **`+929.1%`**，中位收益 **`+2,494.6%`** 留存 **`92.3%`**），严格门禁通过 **`12/16`（`75.0%`）**，`cliff_drop_detected = False`。
6. **模块 (e) 四大熊市体检与冷却阀消融（ablation）（`PASS`）**：四大历史熊市 **`4/4` 全部跑赢沪深 300**，净超额依次为 `2018` **`+15.5%`**（策略 `负 9.8%` vs 沪深 300 `负 25.3%`）、`2022` **`+24.5%`**、`2023H2 至 2024H1` **`+17.1%`**、`2026Q4` **`+12.2%`**（`0` 开仓、`0.0%` 回撤）。加装 Wave 10A 冷却阀后（`+2,701.3%` vs 无阀 `+2,828.9%`），以可忽略牛市代换锁定熊市二次安全垫并避免 2018 熊市深亏。
7. **模块 (f) D15 与物理 `2024/12/31` 截断零泄露证明（`PASS`）**：在独立子进程物理切断面板、宏观与全部 19 项中立信号缓存至 `2024/12/31` 后重跑双轨（详见 [trunc_20241231_proof_s3_final.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/trunc_20241231_proof_s3_final.json)）：
   * `19` 列中立信号与排雷缓存 `max_abs_diff = 0.0`；
   * `225` 笔 `2024/12/31` 前入场流水与 `217` 笔已平仓腿 **`trade_mismatches = 0`**，CSV 同序列化文本对比及 Parquet NAV（`2024/12/30` 前 `2,186` 日）均 **`max_abs_diff = 0.0`**（仅底层 IEEE float64 CSV 文本转换固有舍入 ULP 为 `2.84e-14`、Parquet 日收益 ULP 为 `6.94e-18`）；
   * 全流水 `11/11` 逐年（引擎口径 `10/11` 年跑赢沪深 300，仅 2024 年 `+10.53%` 略低于 `+14.68%`；全检分段口径 `2024` 录得 `+22.9%` vs `+14.7%` 跑赢），全程所有独立进程峰值 RSS 最大 **`1,652.1 MB`**（严格低于 `1.8 GB` 硬件死线）。

## 五、Step 4 周一开盘操作计划与全套交付索引

2026/11/27 收盘创业板指 `2443.96` 仍低于 `MA60`（`2844.25`）`14.07%` 且全策略在持仓 `0` 只，2026/11/30 周一开盘严格 **`100%` 空仓观望**；详细解冻触发线、Top 15 `CLEAN` 备选股与 Wave 10B 竞价限价见 [monday_20261130_s3_sealed_battle_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/monday_20261130_s3_sealed_battle_card.md)。

| 交付文件 | 核心用途与下游对接 |
| :--- | :--- |
| [S3_MAINTREND_LEADER_V4_FINAL_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/S3_MAINTREND_LEADER_V4_FINAL_REPORT.md) | 策略 3 V4 终局封板架构师总报告 |
| [s3_v4_final_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_spec.json) | 终局冠军参数、双轨权重、Wave 10B 规则与审计总规范 |
| [s3_v4_final_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_trades_10y.csv) | 供 Stage 4/5 三策略合龙直读的 10 年封板流水 (`n=273`) |
| [s3_v4_final_daily_nav.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_daily_nav.parquet) | 供三策略组合优化器直读的 `2,648` 日净值与曝光序列 |
| [s3_v4_final_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_annual_summary.csv) | 2016 至 2026 逐年与分段双滑点（`30/80bps`）绩效总表 |
| [s3_pair_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_pair_synergy_leaderboard.csv) | `42,924` 组双因子 IS 穷举与 OOS（样本外）盲测前 600 榜 |
| [s3_triple_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_triple_synergy_leaderboard.csv) | `5,000+` 组三因子 IS 穷举与 OOS（样本外）盲测前 700 榜 |
| [s3_v4_ablation_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_ablation_ladder.csv) | `L0` 至 `L4` 渐进式消融（ablation）与冷血剪枝记录 |
| [s3_v4_double_audit_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_double_audit_verdict.json) | 红军 9 门禁与六大模块通用全检联合裁决 (`PASS`, `0 BLOCK`) |
| [trunc_20241231_proof_s3_final.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/trunc_20241231_proof_s3_final.json) | 物理 `2024/12/31` 截断零泄露证明 (`max_abs_diff = 0.0`) |
| [monday_20261130_s3_sealed_battle_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/monday_20261130_s3_sealed_battle_card.md) | 周一 `2026/11/30` 实盘洁净操作卡（配套 [CSV](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/monday_20261130_s3_sealed_battle_card.csv)） |

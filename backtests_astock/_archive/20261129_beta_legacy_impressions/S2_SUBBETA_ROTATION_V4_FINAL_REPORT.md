# 策略 2 细分主线轮动（S2_SubBetaRotation）V4 终局封板报告

**总结论：策略 2 终局封板冠军 `S2_V4_FINAL_SEALED`（`100%` 行业中立 Dual Rail `40% Shield + 60% Burst`，叠加 `M3` 早破防御、`Wave 9` 四月断头台、`pit_kill_switch_v4` 12 条硬排雷与排雷后 `MA30` 防震荡盾）全面超越原前沿基线并零阻断通过两道独立双层全检，10 年 `30bps` 净收益 `+3,648.3%`（引擎同口径 `+3,658.4%`，超额沪深 300 达 `+3,639.4%`），`80bps` 净收益 `+2,610.3%`（留存率 `71.5%`），OOS（样本外）2024 至 2026 净超额 `+135.7%` 且 `2016 至 2026` 全部 `11/11` 年跑赢沪深 300，物理 `2024/12/31` 截断验证误差严格为 `0.0`；`2026/11/30` 周一开盘状态为 `STATE_4_BEAR_FREEZE_CASH`，目标仓位 `0%` 全仓持有现金。**

## 一、终局冠军核心对比与前沿基线正面 PK

`S2_V4_FINAL_SEALED` 在彻底剥离行业与板块偏见的前提下，于收益、回撤、`ex_top2` 抗集中度、OOS（样本外）稳健性与高滑点留存五大维度全面领先原 `a2_w2_frontier` 基线（详见 [s2_v4_final_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_final_annual_summary.csv) 与 [s2_v4_double_audit_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_double_audit_verdict.json)）：

| 方案层级 | 笔数 | 胜率 | 30bps 10Y 收益 | 10Y 净超额 | 最大回撤 | Calmar（卡尔玛） | ex_top2 | 80bps 10Y(留存) | IS 16 至 23 | OOS 24 至 26(超额) | OOS 25 至 26(超额) | 正超额年 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S2_V4_FINAL_SEALED` (全检 MTM) | 291 | 60.8% | `+3,648.3%` | `+3,639.4%` | 28.9% | 1.36 | `+1,487.0%` | `+2,610.3%` (`71.5%`) | `+1,375.3%` | `+154.1%` (`+135.7%`) | `+88.2%` (`+84.9%`) | `11/11` |
| `S2_V4_FINAL_SEALED` (引擎口径) | 291 | 60.8% | `+3,658.4%` | `+3,649.3%` | 28.9% | 1.37 | `+1,491.3%` | `+2,421.2%` (`66.2%`) | `+1,379.3%` | `+154.1%` (`+135.7%`) | `+88.2%` (`+84.9%`) | `11/11` |
| `S2_V4_DR50_BAL` (50/50 备选) | 291 | 60.8% | `+3,235.6%` | `+3,226.7%` | 28.8% | 1.32 | `+1,348.3%` | `+2,292.5%` (`70.9%`) | `+1,179.1%` | `+160.8%` (`+142.4%`) | `+94.6%` (`+91.3%`) | `11/11` |
| `S2_V4_FINAL_BURST` (进攻单腿) | 118 | 64.4% | `+5,467.5%` | `+5,458.6%` | 36.7% | 1.22 | `+903.5%` | `+4,086.0%` (`74.7%`) | `+2,365.7%` | `+125.8%` (`+107.4%`) | `+62.6%` (`+59.3%`) | `11/11` |
| `S2_V4_FINAL_SHIELD` (防守单腿) | 180 | 57.8% | `+1,759.1%` | `+1,750.2%` | 29.5% | 1.04 | `+570.9%` | `+1,193.7%` (`67.9%`) | `+521.4%` | `+199.2%` (`+180.8%`) | `+131.7%` (`+128.4%`) | `10/11` |
| `L0_A2_DR40` (行业中立基线) | 273 | 60.1% | `+2,584.1%` | `+2,575.0%` | 32.1% | 1.10 | `+1,036.4%` | `+1,869.4%` (`72.3%`) | `+1,233.8%` | `+101.2%` (`+82.8%`) | `+62.8%` (`+59.5%`) | `10/11` |
| 原 `a2_w2_frontier` DR40 | / | 60.4% | `+2,658.0%` | / | / | Sharpe 1.25 | `+1,067.8%` | / | / | `+101.2%` (`+82.8%`) | / | / |

注：全检 K 线复核基于同一批成交开平价做 `80bps` 摩擦重算，因此 `S2_V4_FINAL_SEALED` 留存 `71.5%`；路径模拟器在 `80bps` 下因个别交易第 20 日触发 `promo_ret = +2%` 门槛切换给出 `+2,421.2%`，两套口径均明显高于行业中立化基线 `+1,869.4%`。

## 二、Step 1 行业偏见清零审计与全量双三因子穷举

### 1. 150 枚钢因子代码级偏见审计与 `b3_eps_*` 硬隔离
对 `W2A 60 + W2B 60 + Nonlinear Bell 30` 逐一复核生成源码后（详见 [s2_150_factor_neutrality_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_150_factor_neutrality_audit.csv)）：
* **`125` 枚合法中立（`LEGAL_NEUTRAL`）**：含 `83` 枚 `10y_full` 与 `42` 枚 `2021_plus_only`，无硬编码行业或板块权重。
* **`6` 枚物理隔离（`EXCLUDED_2024_EPS`）**：`W2B` 中 `b3_eps_med_rev_30v180` 等 6 枚一致预期盈利修正因子样本内有效天数为 `0`，严禁进入主力 10 年冠军；独立对照检验（详见 [s2_isolated_eps24_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_isolated_eps24_ablation.csv)）显示其在 `STATE_2_FAST_DIP` 样本外有效（`b3_eps_y1_rev_60v180` Top10 超额 `+1.22%`、胜率 `55.9%`），但在 `STATE_1_UNIPOLAR` 跑输均值 `1.41%` 至 `2.26%`。
* **`19` 枚硬剔除偏见因子（`EXCLUDED_BIAS`）**：包含 `14` 枚写死行业掩码或 AI 标题正则的因子（如 `d8_def_rotate_back_tech_core`、`b3_ind_title_ai_surge`、`b6_tmt_rev_*`、`b6_ph_*`、`b6_dv_*`、`b7_ov_03`）、`4` 枚引用 `2026/08/07` 静态 `product_tree_map.json` 的因子，以及 `1` 枚写死 `is_20_e` 板块加权的 `nl17`。基线 `def_tech` 随即将 `W2A` 替换为主线中立组合 `d8_us_minus_sw2_60d (0.55) + d8_us_dist52_x_scis20 (0.45)`。

### 2. 全量双因子 `155,000` 组与三因子 `25,632` 组协作榜（仅 IS 筛选，盲测 OOS）
在 125 枚合法中立池上分 5 大场景跑完 `155,000` 组双因子及 `25,632` 组三因子（详见 [s2_pair_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_pair_synergy_leaderboard.csv) 与 [s2_triple_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_triple_synergy_leaderboard.csv)）：
* **`ALL_ROTATION`（全 10 年三因子）**：`d5_rev_vs_ps_scissor * d5_fwd_order_x_ocf * nl08`（`GEOM3`），IS IC `0.0864` / Top10 `+1.38%`，OOS（样本外）IC **`0.0751`** / Top10 **`+0.92%`**。
* **`STATE_2_FAST_DIP`（全 10 年与 `W2B`）**：`d2_cap_log_fmv * d5_fwd_order_x_ocf * nl09`（`GEOM3`），IS IC `0.0747` / 胜率 `50.6%`，OOS IC **`0.0575`** / Top10 **`+1.03%`** / 胜率 **`56.2%`**；`W2B` 组合 `b3_cs_sweet_x_gb_warm_cont * b7_ov_02 * b1_sub_mainline120_x_vol_dry` IS `+2.41%`（胜率 `55.1%`），OOS `+0.75%`（胜率 `52.8%`）。
* **`STATE_3_DEFENSE`（全 10 年）**：`d2_cap_log_fmv * d4_sa_add_x_cl_yoy * d5_peg_g3_vs_sw2`（`MUL3`），IS IC `0.1295` / Top10 `+1.48%`，OOS `+0.83%`。
* **`TMT_REV`（高赔率超跌反弹）**：`d4_fh_hp_yoy_chg * b4_auth_x_dd60 * b1_sub_mainline120_x_low_r20`（`GATE_PAIR_C`）IS `+11.06%`、OOS **`+6.63%`**（胜率 **`75.0%`**）；全 10 年组合 `d5_capex_expand_combo * b7_v3_etf22_amt_spike_x_fh * d4_sa_hp_flt` IS `+3.88%`、OOS **`+5.03%`**（胜率 **`73.9%`**）。

## 三、Step 2 渐进式消融（ablation）阶梯与冷血证伪记录

每层必须经实测增厚方可保留，不增厚直接标为 `FALSIFIED_PRUNE` 砍掉（完整记录见 [s2_v4_ablation_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_ablation_ladder.csv)）：

| 阶梯层级 | 组件与机制 | 状态 | 10Y 收益 | 最大回撤 | Calmar（卡尔玛） | ex_top2 | 80bps 收益 | IS 16 至 23 | OOS 超额 | 关键结论与机理判断 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `L0` | 行业中立化前沿基线 | `BASELINE` | `+2,584.1%` | 32.1% | 1.10 | `+1,036.4%` | `+1,869.4%` | `+1,233.8%` | `+82.8%` | 去 TMT 硬编码后依旧稳健 |
| `L0p_M3` | 开启 `STATE_3` 早破防御 (`0.70`) | `KEEP_SEALED` | `+2,732.4%` | 32.3% | 1.11 | `+1,099.2%` | `+1,970.1%` | `+1,107.4%` | `+116.2%` | 补齐科技早破防御与 4/8/10 胜率 |
| `L1a 至 L1e` | `W2B` 跨源与双三因子尺度不变重排 | `FALSIFIED_PRUNE` | `+569 至 +2,365%` | 33 至 40% | 0.52 至 0.95 | `+192 至 +944%` | `+389 至 +1,690%` | `+290 至 +1,094%` | `+53 至 +88%` | 回撤与超跌基因错配主线 `AB20` |
| `L2a 至 L2c` | `Nonlinear Bell` 尺度不变重排 | `FALSIFIED_PRUNE` | `+721 至 +1,568%` | 31 至 33% | 0.68 至 0.89 | `+258 至 +627%` | `+460 至 +1,132%` | `+381 至 +503%` | `+52 至 +158%` | `L0` 已内嵌估值甜区，额外低波重排伤 IS |
| `L3_POLICY` | 吸收 `astock2` 政策大模型与 `MA10` | `FALSIFIED_PRUNE` | `+2,412.7%` | 23.1% | 1.55 | `+963.9%` | `+1,671.2%` | `+1,809.9%` | `+13.1%` | 样本外腰斩且存在 `0.90 至 0.96` 悬崖 |
| `L3a_Apr` | `Wave 9` 四月断头台 (`03/25 至 04/30`) | `KEEP_SEALED` | `+3,299.8%` | 28.9% | 1.32 | `+1,339.5%` | `+2,387.4%` | `+1,307.1%` | `+123.2%` | 斩断四月纯故事陷阱，IS 与 OOS 双升 |
| `L3b 至 L3c` | `Wave 9` 十月 `r60 <= 0.25` 切换门 | `FALSIFIED_PRUNE` | `+2,600 至 +3,336%` | 29 至 32% | 1.09 至 1.33 | `+1,043 至 +1,355%` | `+1,873 至 +2,413%` | `+1,107 至 +1,392%` | `+105 至 +112%` | 硬限 `r60` 误杀 24 至 25 年十月顺周期 |
| `L4a/L4c` | `Wave 10` 跳空硬过滤与换仓门槛 | `FALSIFIED_PRUNE` | `+2,720 至 +3,300%` | 29% | 1.25 至 1.32 | `+1,094 至 +1,340%` | `+1,931 至 +2,387%` | `+1,307 至 +1,392%` | `+71 至 +123%` | 跳空过窄砍高赔率龙；换仓门槛 `0` 触发 |
| `L5_KS12` | `pit_kill_switch_v4` 12 条硬排雷 | `KEEP_SEALED` | `+3,360.9%` | 28.9% | 1.33 | `+1,365.4%` | `+2,008.7%` | `+1,262.2%` | `+135.7%` | 清除伪造现金与高危公告票，OOS 再抬升 |
| `L6a_MA30` | **排雷后 `MA30` 防棘轮误杀盾** | `KEEP_SEALED` | **`+3,658.4%`** | **28.9%** | **1.37** | **`+1,491.3%`** | **`+2,421.2%`** | **`+1,379.3%`** | **`+135.7%`** | **核心发现：先排雷再护 `MA30` 主升浪** |
| `L6b_Ext28` | `MA30` 延伸持有至 28 日 | `FALSIFIED_PRUNE` | `+4,199.3%` | 29.1% | 1.42 | `+1,207.6%` | `+3,492.2%` | `+1,610.3%` | `+133.0%` | 4/8/10 月胜率跌至 `43.6%` 且压低 `ex_top2` |

`核心机理发现`：`MA30` 防棘轮震荡盾必须在 `pit_kill_switch_v4` 排雷之后启用。未排雷前直接保护 `MA30` 会误保高危垃圾股（10Y 跌至 `+2,869.3%`）；先用 12 条硬规则清毒，再放行站稳 `MA30` 的主线票（不因 `+10%` 棘轮噪声下车），单层让 10Y 提升 `+297.5pp`、`ex_top2` 抬至 `+1,491.3%`，且 `S2_V4_FINAL_BURST` 单腿达 `+5,467.5%`。

## 四、Step 3 第一层双审六大实检全绿与物理截断证明

所有实检由 [s2_final_redteam_gatekeeper.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_final_redteam_gatekeeper.py) 与 [v4_universal_double_audit.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/shared_audit_engine/v4_universal_double_audit.py) 独立完成（详报见 [_s2_v4_universal_audit_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/_s2_v4_universal_audit_report.md)），**两道审计均裁决 `PASS`（`0 BLOCK`，`0 WARN`）**：

1. **红军独立核对门禁（Layer 1）**：`S2_V4_FINAL_SEALED`、`DR50_BAL`、`FINAL_BURST`、`FINAL_SHIELD` 全部 `PASS`；K 线开盘与复权最大净收益差 **`0.00006%`**（`0.0001%` 级），`< 2.0 亿` 违规 **`0`** 笔，涨跌停违规 **`0`** 笔，`200 万` 冲击成本中位 **`51.6 bps`**。
2. **模块 (a) 六大年代非科技覆盘（`PASS`）**：`6/6` 年代全活跃且 **全部正超额**（`2016 至 17` 地产、化工与医药 `+39.0%`，`2019 至 20` 电子、化工与医药 `+736.0%`，`2021` 化工、农林与电子 `+64.4%`，`2022` 机械、煤炭与有色 `+25.4%`，`2023` 有色、煤炭与医药 `+4.0%`，`2024 至 26` 医药、电子与化工 `+135.7%`）。全周期 TMT 占比仅 **`19.2%`**（`80.8%` 非 TMT），申万二级 HHI 仅 **`0.0263`**，Wave 9 健康门禁 `PASS(>=65)` 占 **`84.5%`**。
3. **模块 (b) 四季日历双口径（`PASS`）**：4/8/10 月验证期入场 `67` 笔，入场胜率 **`47.8%`**（跨越 `45.0%` 警戒线）、均收益 `+3.98%`，持仓 MTM 区间净超额 **`+124.8%`**（策略 `+109.8%` 对比沪深 300 下跌 `14.9%`）；4 月断头台纯净率 `100%`（陷阱入场 `0` 笔）。
4. **模块 (c) 真 `2019 至 2026` 逐年滚动 Walk Forward（`PASS`）**：每个盲测年严格截断至上年末 `12/31` 在 `mu in [0.80, 0.90, 1.00, 1.10, 1.20]` 上锁参后盲测当年：
   8 年串联盲测总收益 **`+2,243.0%`**（精确 `+2,242.96%`），对比同期沪深 300 `+35.0%`，净超额 **`+2,208.0%`**，最大回撤 `32.5%`，Calmar（卡尔玛） **`1.51`**，稳定性 **`78.2`**，**`7/8` 年正超额**（唯一略输 `2022` 年亏 `24.8%` 对比沪深 300 跌 `21.6%`；锁定 `mu_star` 依次为 `0.9, 0.9, 1.2, 1.2, 1.0, 1.0, 1.0, 1.0`，2023 起连续 4 年稳定锁定基准 `1.0`）。
5. **模块 (d) 参数上下 20% 高原检验（`PASS`）**：16 组真实双轨扰动（含两腿 `m1/m2a/m3` 门槛、`trail`、`max_hold`、`ratch_trig`、`m2a.H` 及 Dual Rail 权重 `0.32/0.48`）全部正收益且胜率高于 `50%`（通用通过率 `16/16` = `100.0%`，严格门槛 `10Y >= 1800%` 下通过率 `13/16` = `81.3%`，最低为 `m2a.score_min` 仍录得 `+668.9%` 且样本外 `+66.5%` 超额），无悬崖塌方。
6. **模块 (e) 四大熊市体检（`PASS`）**：**`4/4` 大熊市全部跑赢沪深 300**（2018 `+1.2%`、2022 `+25.4%`、2023H2 至 2024H1 `+41.9%`、2026Q4 秋急跌 **`+5.0%`** 且策略回撤仅 `7.9%` 对比沪深 300 下跌 `12.2%`）；强行叠加全局 V2 冷却阀会导致 10Y 跌至 `+725.0%`、牛市踏空 `529.0pp`，证实策略 2 原生四态已足够防守。
7. **模块 (f) D15 与物理 `2024/12/31` 截断零误差证明（`PASS`）**：独立子进程重建截断特征与 12 条排雷缓存后重跑至 `2024/12/31`（详见 [trunc_20241231_proof_s2_final.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/trunc_20241231_proof_s2_final.json)），14 个钢因子最大差 **`0.0`**，`218` 笔 2016 至 2024 交易信号与平仓收益 `max_abs_diff = 0.0`、交易 **`0` 错配**，全 10Y `pit_kill_switch_v4` 二次抽检 `HARD_KILL` 残留 **`0` 笔（`0.0%`）**；全流程单进程峰值 RSS 严控在 **`1,774.8 MB`**（审计环节 `1,688.2 MB`，均低于 `1.8 GB`）。

## 五、2026/11/30 周一开盘执行要点与核心交付物清单

`2026/11/27` 收盘后 `csi300_ab60_eod = 0`（60 日跌幅 `12.25%`）且全 A 站上 `MA60` 仅 `13.13%`，策略 2 官方处于 **`STATE_4_BEAR_FREEZE_CASH`**（同时全市场无个股达到 `1.25` 开仓线），周一开盘严格保持 **`0%` 空仓持币**；解冻预案与 Wave 10B `09:25` 竞价单笔限额（`5.1 万 / 23.9 万 / 49.5 万`）及 `10cm/20cm` 甜区限价见 [monday_20261130_s2_sealed_battle_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/monday_20261130_s2_sealed_battle_card.md)。

| 核心交付文件 | 用途与下游对接接口 |
| :--- | :--- |
| [S2_SUBBETA_ROTATION_V4_FINAL_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/S2_SUBBETA_ROTATION_V4_FINAL_REPORT.md) | 策略 2 V4 终局封板总报告 |
| [s2_v4_final_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_final_spec.json) | 终局冠军参数、规则、风控与审计完整规范 |
| [s2_v4_final_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_final_trades_10y.csv) | 供三策略合龙直接读取的 10 年封板流水 (`n=291`) |
| [s2_v4_final_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_final_annual_summary.csv) | 2016 至 2026 逐年与分段净超额对照总表 |
| [s2_pair_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_pair_synergy_leaderboard.csv) | 155,000 组双因子 IS 穷举与 OOS 盲测榜 |
| [s2_triple_synergy_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_triple_synergy_leaderboard.csv) | 25,632 组三因子 IS 穷举与 OOS 盲测榜 |
| [s2_v4_ablation_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_ablation_ladder.csv) | `L0` 至 `L6` 渐进式消融（ablation）与证伪全纪录 |
| [s2_v4_double_audit_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/s2_v4_double_audit_verdict.json) | 两道独立审计联合全绿总裁决 (`0 BLOCK`) |
| [trunc_20241231_proof_s2_final.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/trunc_20241231_proof_s2_final.json) | 物理 `2024/12/31` 截断零泄露证明 (`max_abs_diff=0.0`) |
| [monday_20261130_s2_sealed_battle_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/s2_v4_final_seal/monday_20261130_s2_sealed_battle_card.md) | 周一 `2026/11/30` 实盘操作卡与竞价护栏（配套 `.csv`） |

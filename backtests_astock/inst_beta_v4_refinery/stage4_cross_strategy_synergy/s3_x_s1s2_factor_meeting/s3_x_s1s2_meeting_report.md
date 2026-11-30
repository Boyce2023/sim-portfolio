# Stage 4B 跨策略因子见面终战报告（`S3_V4_FINAL_SEALED` × `S1_upgraded` / `S2_upgraded`）

## 一、总结论与冷血裁决

`双盲终审总结论：方向 A（S1/S2 与 A2 Ballast 赋能 S3）全部三路及方向 B（S3 反向赋能 S1_upgraded 与 S2_upgraded）全部两路，在严格样本内锁参、OOS 样本外、±20% 权重高原与真滚动 Walk Forward 联合铁门下均未能全面净胜既有封板，五路一律冷血剪枝并维持三策略既有最强版本（S1 +3,027.4% / S2 +4,122.7% / S3 +2,701.3%）。`

* **物理一致性与硬件监控**：全部 5 路跨策略管线均通过独立子进程 `2024年12月31日` 物理硬截断验证（`max_abs_diff = 0.0`，`trade_mismatches = 0`）；最终推荐交付 Stage 5 的三大策略中，`S3_V4_FINAL_SEALED` 在 Stage 4B 现场复跑 `v4_universal_double_audit.py` 六模块双审全部 `PASS`（`0 BLOCK / 0 WARN`），`S1_upgraded` 与 `S2_upgraded` 已在 Stage 4A 全部 `PASS`（`0 BLOCK / 0 WARN`）。全流程单进程峰值 RSS 最高 **`1786.7 MB`**（严格低于 `1.8 GB` 硬件上限）。

| 方向与子实验 | 靶点策略 | 裁决状态 | 样本内最强挑战者 | 核心死因与物理证据 |
|---|---|---|---|---|
| 方向 A1（`S2 → S3`） | `S3_V4_FINAL_SEALED` | `FALSIFIED_PRUNE_KEEP_SEALED` | `A1_RailA__S2_SW2_PROSP__w20` | IS CAGR `34.62%` 低于基准 `34.65%`，10Y Calmar 由 `1.456` 降至 `1.14`，OOS24 CAGR `30.95%` 低于基准 `45.00%` |
| 方向 A2（`S1 PolPulse → S3`） | `S3_V4_FINAL_SEALED` | `FALSIFIED_PRUNE_KEEP_SEALED` | `A2_RailA_PW20__S1_RES_10Y__w10` | 底背离超跌因子与主线高动量冲突，IS CAGR `33.37%` 与 OOS24 CAGR `34.1%` 双双退化（10Y Calmar 降至 `1.234`） |
| 方向 A3（`S3 × A2 Ballast`） | `S3_V4_FINAL_SEALED` | `FALSIFIED_PRUNE_KEEP_SEALED` | `A3_Cap_S3xA2Chal__w80` / `w70` | 资金层 `70/30` 虽将 10Y MDD 压至 `-20.77%` 且 10Y Calmar 升至 `1.587`，但 OOS24 CAGR 稀释至 `35.78%` 且 OOS24 Calmar `1.722` 低于基准 `1.755` |
| 方向 B1（`S3 → S1_upgraded`） | `FuseBurst__S2_PM_FUND__w15` | `FALSIFIED_PRUNE_KEEP_SEALED` | `B1_AllBurst__S3_W2A_EV_GP_ORD__w15` / `w10` | `w10` 在样本内 `2016至2023` 与 `2024` 零换股，全部涨幅源自 `2026年7月21日` 单笔换股；`w15` 致 IS 胜率跌破门槛（`91.7%` 降至 `87.5%`，10Y 胜率 `92.2%`） |
| 方向 B2（`S3 → S2_upgraded`） | `C4_GlobalPolPulse__w30` | `FALSIFIED_PRUNE_KEEP_SEALED` | `B2_BothRerank__S3_W2A_NEWFACE__w10` | 全 18 族无一同时胜出，IS 最强方案 OOS24 跌至 `+144.7%`（低于基准 `+168.8%`），OOS 最强 `SFCF21` 样本内跑输基准（`+1,465.9%` vs `+1,471.0%`） |

## 二、方向 A（`S1/S2 + A2 Ballast → S3`）复现与三路消融

* **基准 100% 精准复现**：`S3_V4_FINAL_SEALED` 精确复现 `exact=True`，`10Y +2701.29%`（CAGR `37.32%`，MDD `-25.64%`，Calmar `1.456`，IS CAGR `34.65%` / Calmar `1.535`，OOS24 CAGR `45.0%` / Calmar `1.755`，`6/6` 时代跑赢沪深 300）。`S3_A2_CHALLENGER` 精确复现 `exact=True`，`10Y +659.18%`（CAGR `21.28%`，MDD `-20.09%`，Calmar `1.059`）。

* **方向 A1 与 A2 失灵的供给侧解释**：S3 双轨已将申万一级动量与中立基本面加速高度耦合（Rail A / Rail B），再掺入 S2 横截面公募估值权重或 S1 深度超跌均值回归信号会模糊动量主线领先度，在全 20 个 IS 锁参族中无一在 IS 与 OOS 同步净胜，且全市场 Walk Forward 均为 `False`。

### 方向 A3（`S3_V4_FINAL_SEALED` × `A2_Challenger`）跨配比资本与槽位融合敏感性

两轨日频收益全周期相关系数仅 **`0.5601`**，槽位级强行合并会导致选股与风控信号互相踩踏（`A3_Slot_S3F_A2B_3G3B_H150` 虽在 IS 获高 Calmar `1.984`，但 OOS24 CAGR 暴跌至 `20.32%`）。资金层配比对照如下：

| S3 权重 | A2 权重 | 10Y 总收益 | 10Y CAGR | 10Y MDD | 10Y Calmar | IS CAGR (Calmar) | OOS24 CAGR (Calmar) | OOS25 CAGR |
|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.00 | `+2701.29%` | `37.32%` | `-25.64%` | `1.456` | `34.65% (1.535)` | `45.0% (1.755)` | `66.84%` |
| 0.80 | 0.20 | `+2145.75%` | `34.46%` | `-22.41%` | `1.538` | `32.9% (1.569)` | `38.89% (1.735)` | `57.13%` |
| 0.75 | 0.25 | `+2018.39%` | `33.72%` | `-21.59%` | `1.562` | `32.43% (1.57)` | `37.34% (1.729)` | `54.69%` |
| 0.70 | 0.30 | `+1895.77%` | `32.96%` | `-20.77%` | `1.587` | `31.96% (1.57)` | `35.78% (1.722)` | `52.25%` |
| 0.60 | 0.40 | `+1664.76%` | `31.41%` | `-19.75%` | `1.59` | `30.98% (1.568)` | `32.63% (1.707)` | `47.38%` |
| 0.50 | 0.50 | `+1452.69%` | `29.82%` | `-19.31%` | `1.544` | `29.96% (1.551)` | `29.45% (1.689)` | `42.51%` |
| 0.00 | 1.00 | `+659.18%` | `21.28%` | `-20.09%` | `1.059` | `24.29% (1.209)` | `13.31% (0.998)` | `18.66%` |

`70/30` 融合虽将 10Y MDD 压至 `-20.77%` 并把 10Y Calmar 推升至 `1.587`，但付出了 10Y 收益下降 `805.5 pp` 且 **OOS 2024至2026 Calmar 反降（`1.722` < 基准 `1.755`）、OOS24 CAGR 缩水 `9.22 pp`** 的代价。由于 Stage 5 本身即负责在策略之间配置资金与压舱资产，在单一 S3 引擎内掺入低弹性轨属于降维稀释，故剪枝保留纯血 `S3_V4_FINAL_SEALED`。

## 三、方向 B（`S3` 顶级钢因子反向赋能 `S1_upgraded` 与 `S2_upgraded`）

* **方向 B1（`S3 → S1_upgraded`）单笔幻觉排雷**：完整复现 `S1_upgraded`（`exact=True`，`10Y +3027.4%`，IS `+304.7%`，OOS24 `+654.9%`，WR `94.1%`）。在 7 组 10Y 全覆盖中立 S3 钢因子 × 2 作用域 × 3 权重（42 套方案）中，所有 14 族 IS 锁参胜者全部被剪枝。其中最值得警惕的假象出现在 `B1_AllBurst__S3_W2A_EV_GP_ORD`：`w=0.10` 看似把 10Y 收益推至 `+4,205.7%`（OOS24 `+939.3%`），但逐笔比对发现其在 **`2016年1月4日` 至 `2024年12月31日` 之间与原封板相比零换股**（IS 收益同为 `+304.7%`），全部增量仅来自 `2026年7月21日` 将 `688248.SH 南网科技（+6.58%）` 替换为 `300951.SZ 博硕科技（+140.28%）` 这一笔孤立样本外运气；而 `w=0.15` 虽在全周期显示 `+4,129.9%`，却在 `2023年12月29日` 多换入一笔亏损股 `300438.SZ 鹏辉能源（-2.11%）`，导致 IS 胜率跌至 `87.5%`、10Y 胜率跌至 `92.2%`（触犯胜率红线）。依据冷血反过拟合铁律，直接拒批升级。

* **方向 B2（`S3 → S2_upgraded`）双向排斥实证**：完整复现 `S2_upgraded`（`exact=True`，`10Y +4122.7%`，IS `+1471.0%`，OOS24 `+150.4%` 超额，MDD `-26.8%`，`11/11` 年跑赢沪深 300，`80.8%` 非 TMT）。在 3 注入方式 × 6 组 S3 钢因子 × 3 权重（54 套方案）中，所有 18 个 IS 锁参冠军无一跨线：IS 最高 `B2_BothRerank__S3_W2A_NEWFACE__w10`（IS `+1,596.3%` > `+1,471.0%`）在样本外退化至 OOS24 `+144.7%`（10Y `+4,050.7%` < `+4,122.7%`），Walk Forward 同样跑输原封板（`2019至2026` `+3,122.3%` vs `+3,148.3%`）；样本外收益看似较高的 `B2_BurstPre__S3_W2A_SFCF21__w10`（10Y `+4,935.7%`）则在样本内直接跑输（IS `+1,465.9%` < `+1,471.0%`）。S2 经 Stage 4A 脉冲赋能后结构已饱和，不再强凑加法。

## 四、`2024年12月31日` 物理硬截断 0.0 证明、双审与 Stage 5 唯一读取指针

1. **全链路物理硬截断证明（[trunc_20241231_proof_s3_x_s1s2.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/trunc_20241231_proof_s3_x_s1s2.json)）**：
   * 方向 A（含 S3 原版、A1 申万二级景气、A2 政策脉冲、`80/20` 资金融合，截断至 `2187` 日）：`trade_mismatches = 0`，`max_abs_diff = 0.0`（float64 底层最大精度偏差 `2.84e-14`）。
   * 方向 B1（物理切片 S1 + S2 柱 + S3 W2A + KillSwitch，截断至 `2187` 日）：`trade_mismatches = 0`，`max_abs_diff = 0.0`（底层 `9.71e-17`）。
   * 方向 B2（物理重算 S2 柱 + S1/S3 float16 矩阵 + KillSwitch，截断至 `2187` 日）：`trade_mismatches = 0`，`max_abs_diff = 0.0`（底层 `0.00e+00`）。

2. **`v4_universal_double_audit.py` 六模块双审验证**：`S3_V4_FINAL_SEALED` 现场复审 **`PASS`**（`blocks=[]`, `warns=[]`）；`S1_upgraded` 与 `S2_upgraded` 均已在 Stage 4A 通过六模块 **`PASS`**（`0 BLOCK / 0 WARN`）。

3. **Stage 5 唯一应读取的最终三策略绝对路径指针**：

   * **`S1_PolicyBottom`**（`FuseBurst__S2_PM_FUND__w15`, `KEEP_STAGE4A_UPGRADED_V411`）：交易 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_trades_10y.csv`；净值 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_daily_nav.parquet`
   * **`S2_SubBetaRotation`**（`C4_GlobalPolPulse__w30`, `KEEP_STAGE4A_UPGRADED_V41`）：交易 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_trades_10y.csv`；净值 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_daily_nav.parquet`
   * **`S3_MainTrendLeader`**（`S3_V4_FINAL_SEALED`, `KEEP_S3_V4_FINAL_SEALED`）：交易 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_trades_10y.csv`；净值 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_daily_nav.parquet`
   * 可选压舱参考 `optional_a2_ballast_challenger`：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/a2_s3_frontier_challenger/a2_s3_frontier_trades_10y.csv` / `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/a2_s3_frontier_challenger/a2_s3_frontier_daily_nav.parquet`

4. **Stage 4B 落盘文件清单**：

   * [run_s3_x_s1s2_meeting.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/run_s3_x_s1s2_meeting.py)
   * [s3_x_s1s2_ablation_table.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/s3_x_s1s2_ablation_table.csv)
   * [trunc_20241231_proof_s3_x_s1s2.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/trunc_20241231_proof_s3_x_s1s2.json)
   * [s3_x_s1s2_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/s3_x_s1s2_verdict.json)
   * [s3_x_s1s2_meeting_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/s3_x_s1s2_meeting_report.md)
# InstBeta V4 终局三策略合龙总装、双层全检与实盘生产封板总报告

**终局裁决：`INSTBETA_V4_GRAND_CHAMPION`（范式 B 年度再平衡多策略 `FOA` 架构：`30% S1 + 40% S2 + 30% S3`）以 `0 BLOCK / 0 WARN` 全绿通过第二层 `6` 大模块联合双审及 `2024/12/31` 物理硬截断 `0.0` 零泄露验证，10 年 `30bps` 累计收益 `+4,903.34%`（年化 `+43.20%`、超额沪深 300 达 `+4,894.29pp`），最大回撤仅 `负15.51%`，Calmar（卡尔玛）高达 `2.78`，Sharpe `2.01`，OOS（样本外）`2024 至 2026` 收益 `+317.45%`（超额 `+299.04pp`），`80bps` 重滑点留存率 `80.7%`（收益 `+3,956.07%`），`2016 至 2026` 全部 `11/11` 年跑赢沪深 300；同期伴随冠军 `INSTBETA_V4_DYNAMIC_SLOT_CHAMPION`（范式 A 共享 `5` 槽 `SCORE_RANK`）亦以 `0 BLOCK / 0 WARN` 与 `0.0` 截断通过全检（`+4,094.17%`，最大回撤 `负27.65%`）；全生产系统与 `V22.0` 游资 100% 物理隔离，`2026/11/30` 周一三轨全线 `0%` 空仓观望，`0` 持仓 `100.00 万` 现金待命。**


## 一、上游入口核验与全系统物理隔离边界

1. **Stage 4B 检查点核验**：经实时检查 `sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s3_x_s1s2_factor_meeting/s3_x_s1s2_verdict.json` 尚未落盘存在。故本终局总装直接采用已双审封板的三大上游正统输入：
   * **`S1`（政策底极速反转 · Stage 4A 核准升级版）**：`FuseBurst__S2_PM_FUND__w15`（[s1_upgraded_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_trades_10y.csv)，`51` 腿 / `36` 笔合并入场，10 年 `+3,027.4%`、胜率 `94.1%`、回撤 `负25.9%`）。
   * **`S2`（细分主线轮动 · Stage 4A 核准升级版）**：`C4_GlobalPolPulse__w30`（[s2_upgraded_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_trades_10y.csv)，`291` 腿 / `204` 笔合并入场，10 年 `+4,122.7%`、胜率 `61.9%`、回撤 `负26.8%`、`11/11` 年跑赢沪深 300、`80.8%` 非 TMT）。
   * **`S3`（主升趋势龙头 · 双冠军同场对照）**：主力冠军 `S3_V4_FINAL_SEALED`（[s3_v4_final_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal/s3_v4_final_trades_10y.csv)，`273` 腿 / `218` 笔合并入场，10 年 `+2,701.3%`、胜率 `51.3%`、盈亏比 `3.52`、回撤 `负25.64%`），并列对比低波挑战者 `A2_S3_FRONTIER`（[a2_s3_frontier_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/a2_s3_frontier_challenger/a2_s3_frontier_trades_10y.csv)，`224` 腿，10 年 `+659.2%`、回撤 `负20.02%`）。
2. **硬红线 100% 兑现**：全程零接触任何 `V22.0` 文件或账本（`isolation_guard = "INSTBETA_V4_ONLY_NO_V22"`）；零 `akshare`、零 `yfinance`；全部 SQLite 只读 `?mode=ro`；复权严格执行 `close / qfq_factor`；单线程执行 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`；全程任意子进程峰值内存最高 **`1,725.7 MB`**（严格低于 `1.8 GB` 硬件死线）。


## 二、单策略封板版 vs Stage 5 合龙冠军全景终局对照（D15 `30/80bps`）

严格按照 `IS 2016 至 2023` 年 `IS_Ret * IS_Calmar` 锁定冠军并在 `OOS（样本外） 2024 至 2026` 盲测检验（详见 [stage5_tournament_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_tournament_leaderboard.csv) 与 [stage5_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_annual_summary.csv)）：

| 策略 / 合龙层级 | 架构与核心口径 | 笔(腿)数 | 胜率 | 盈亏比 | 10Y 收益(30bps) | 年化 CAGR | 最大回撤 | Calmar（卡尔玛） | Sharpe | IS 16至23 | OOS 24至26(超额) | 80bps 收益(留存) | ex_top2 10Y | 胜沪深300 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `S1_V41_W1_KS` (原封板) | W1 防假底 + KS12 | 51 | 94.1% | 13.90 | +2,817.5% | / | 负25.9% | 1.40 | 1.42 | +287.7% | +635.2% (+621.5pp) | +2,550.7% (90.5%) | +1,173.2% | 8/11 |
| `S1_UPGRADED` (Stage 4A) | 注入 `S2 PM_FUND w15` | 51 | 94.1% | 14.24 | +3,027.4% | +37.15% | 负25.9% | 1.43 | 1.43 | +305.4% | +671.4% (+653.0pp) | +2,742.5% (90.6%) | +1,264.8% | 8/11 |
| `S2_V4_FINAL_SEALED` (原封板) | 100%中立 DualRail + MA30 | 291 | 60.8% | 1.86 | +3,648.3% | / | 负28.9% | 1.36 | 1.38 | +1,375.3% | +154.1% (+135.7pp) | +2,610.3% (71.5%) | +1,487.0% | 11/11 |
| `S2_UPGRADED` (Stage 4A) | 注入 `pol_win20 w30` | 291 | 61.9% | 1.85 | +4,111.3% | +40.95% | 负26.8% | 1.53 | 1.39 | +1,466.8% | +168.8% (+150.4pp) | +2,949.4% (71.7%) | +1,683.1% | 11/11 |
| `S3_V4_FINAL_SEALED` (主力) | `ASH5_H180` + `F3_H150` | 273 | 51.3% | 3.52 | +2,701.3% | +35.78% | 负25.6% | 1.40 | 1.33 | +893.6% | +181.9% (+163.5pp) | +2,284.4% (84.6%) | +1,610.6% | 10/11 |
| `A2_S3_FRONTIER` (挑战者) | 低波补充双轨 | 224 | 50.9% | 2.55 | +659.2% | +20.44% | 负20.0% | 1.02 | 1.10 | +435.1% | +41.9% (+23.5pp) | +543.1% (82.4%) | +416.3% | 9/11 |
| `PA_S5_SCORE_RANK` (伴随冠军) | 范式 A 共享 5 槽 `SW2<=1` | 293 | 56.0% | 2.68 | +4,094.2% | +40.90% | 负27.7% | 1.48 | 1.50 | +1,335.3% | +192.2% (+173.8pp) | +3,127.8% (76.4%) | +1,828.5% | 11/11 |
| **`PB_ANN_30_40_30` (总冠军)** | **范式 B 年平衡 `30/40/30`** | **615** | **59.8%** | **2.65** | **+4,903.3%** | **+43.20%** | **负15.5%** | **2.78** | **2.01** | **+1,098.5%** | **+317.5% (+299.0pp)** | **+3,956.1% (80.7%)** | **+4,157.8%** | **11/11** |

注：`S2_UPGRADED` 官宣净值收益为 `+4,122.7%`，同口径 K 线日线复核为 `+4,111.3%`；`PB_ANN_30_40_30` 若直接合成三条官方 `parquet` 净值序列则达 `+4,909.2%`。单边 10 年最重度测试下，总冠军 **`PB_ANN_30_40_30` 将最大回撤从单策略 `负25.6% 至 负26.8%` 腰斩至 `负15.51%`，将 Calmar（卡尔玛）推升近翻倍至 `2.78`，且将 `ex_top2` 抬至前所未有的 `+4,157.84%`**。


## 三、Step 1：V22.0 式冲突日优先级锦标赛与两大合龙范式 PK

### 3.1 三策略信号冲突精确盘点（10 年 `2,648` 交易日实测）

详见 [stage5_conflict_day_analysis.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_conflict_day_analysis.csv)：
1. **同日入场碰撞**：10 年内共有 **`24` 个交易日**出现多策略同日发车撞车，其中 `S2 + S3` 撞车 **`21` 天**、`S1 + S2` 撞车 `2` 天（`2023/01/17`、`2025/12/08`）、`S1 + S3` 撞车 `1` 天（`2026/04/09`）。单日最多同日涌入 `7` 只标的（`2024/09/25`）。
2. **持仓期空间挤压（核心矛盾）**：由于 `S3` 中位持仓达 `46` 天（上限 `180` 天），三策略同时在仓重叠日极高：`S1 & S2` 重叠 `317` 天、`S1 & S3` 重叠 `399` 天、`S2 & S3` 重叠高达 **`1,789` 天**、三策略同时持仓 **`312` 天**。全市场并发标的总数超过 `3 / 4 / 5` 只的天数分别高达 **`2,098 / 1,958 / 1,734` 天**，最高单日并发 **`15` 只**！

### 3.2 范式 A（共享槽位池）全部 6 种静态排序 vs `DYNAMIC_5STATE` vs `SCORE_RANK`

在 `5` 槽、`cooling_valve = False`、`SW2 <= 1`、`Super = 99` 标准控制变量下横评（`6` 种静态排列 + `DYNAMIC_5STATE` + `SCORE_RANK`）：

| 优先级排列 (`5` 槽 `SW2<=1`) | 入选腿数 | 满槽漏单 | 胜率 | 10Y 收益 | 最大回撤 | Calmar（卡尔玛） | IS 16至23 | OOS 24至26 | S2 净收益对比(入选 vs 漏单) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`SCORE_RANK` (跨池统一分位)** | **293** | **142** | **56.0%** | **+4,094.17%** | **负27.65%** | **1.48** | **+1,335.31%** | **+192.21%** | 高分位跨策略抢跑占优 |
| **`S1 > S2 > S3`** | **302** | **135** | **55.6%** | **+4,059.02%** | **负25.62%** | **1.59** | **+1,208.76%** | **+217.78%** | **入选 120 笔(`+7.11%`) 胜 漏单 84 笔(`+4.00%`)** |
| `S2 > S1 > S3` / `S2 > S3 > S1` | 302 | 135至136 | 55.6% | +4,059.02% | 负25.62% | 1.59 | +1,208.76% | +217.78% | `S1` 触发日与 `S2` 多属不同窗口，效果几乎一致 |
| `DYNAMIC_5STATE` (Wave 11B 动态五态) | 300 | 135 | 55.7% | +2,798.10% | 负27.65% | 1.31 | +835.98% | +209.63% | 入选 `S2` 仅 `116` 笔(`+4.37%`) 逊于漏单 `88` 笔(`+7.76%`) |
| `S1 > S3 > S2` / `S3 > S1 > S2` / `S3 > S2 > S1` | 297 | 138至139 | 54.9% | +2,646.10% | 负27.65% | 1.28 | +843.51% | +191.05% | **`S3` 优先比 `S2` 优先少赚 `1,412.9pp`！** |

**核心物理规律拆解**：
1. **为什么 `S1 > S2 > S3` 碾压 `S3` 优先和 `DYNAMIC_5STATE`达 `+1,261pp 至 +1,413pp`？** 因为 `S1`（20日，胜率 `94.1%`）与 `S2`（15日，胜率 `61.9%`）属于高资金周转引擎，而 `S3` 动辄持仓 `46 至 180` 日。一旦在 `S3_UNIPOLAR` 或 `S4_DEF` 状态把 `S3` 排在 `S2` 前面，长周期慢票会把 `5` 个共享槽位锁死数月，导致 `S2` 漏掉 12 笔高爆发短脉冲（`S2` 均收益从 `+7.11%` 塌陷至 `+4.17%`）。
2. **槽位数（`2 / 3 / 4 / 5` 槽）与风控约束 ablation（消融）**：
   * `S1 > S2 > S3` 下：`2` 槽 `+11,419.1%`（但回撤 `负41.02%`，漏单 `300` 笔）；`3` 槽 `+6,799.5%`（回撤 `负32.09%`，`OOS24 +396.7%`）；`4` 槽 `+3,312.6%`（回撤 `负30.15%`）；`5` 槽收益稳居 `+4,059.0%` 且回撤收敛至 `负25.62%`。
   * `SW2 <= 1` 虽比不设限（`sw99 +6,441.7%` / 回撤 `负31.46%`）牺牲部分集中涨幅，却将 `5` 槽最大回撤压低 `5.84pp` 防止单一行业暴雷。
   * 启用路由器级全局冷却阀（`cv=True`）对 `PA_S5_SCORE_RANK` 与 `PA_S5_S1S2S3` 均造成显著减损（10Y 分别由 `+4,094.2%` 与 `+4,059.0%` 暴跌至 `+1,839.7%` 与 `+1,914.6%`），印证三策略原生风控（`S1 W1`、`S2 4-State`、`S3 ChiNext>MA60 & W10A`）已足够防守，严禁外挂强制清仓冷却阀。
   * 同理，替换为低波 `A2_S3_FRONTIER`（`PA_A2_S5_S1S2S3_cv0` `+2,579.0%`、回撤 `负23.75%`，或 `PB_A2_ANN_30_40_30` `+3,390.8%`、回撤 `负16.28%`）均不如主力 `S3_V4_FINAL_SEALED`。

### 3.3 为什么范式 B（`PB_ANN_30_40_30`）最终夺冠压倒范式 A？

范式 B 同样全部在 `100%` 隔离的 `S1/S2/S3` 上游上运行，测试了 `20+` 组风险预算与再平衡频率：
1. **消除 `1,958` 天拥堵漏单损失，彻底释放分散红利**：范式 A 即使扩展到 `5` 槽仍被迫丢弃 `135 至 142` 笔有效开仓，`ex_top2` 仅 `+1,828.5%`；范式 B `30/40/30` 允许 `615` 笔信号全员独立按各自最优槽位与资金池执行（`S1` 单票 `7.5%`、`S2` 单票 `20.0%`、`S3` 单票 `3.75%`），最大单一持仓权重不超过 `22.5%`，`ex_top2` 飙升至 **`+4,157.84%`**（超越范式 A `2.27` 倍！）。
2. **回撤腰斩与跨年份全胜统治力**：年度再平衡保留年内强趋势轨道复利，10 年收益 **`+4,903.34%`**（对比恒定权重 `+4,054.17%` 增厚 `+849.2pp`），全周期最大回撤压死在 **`负15.51%`**（比任何范式 A 降低超 `10pp`！），Calmar（卡尔玛） **`2.78`** 领先范式 A（`1.48 至 1.59`）整整一个数量级。在 `IS 2016 至 2023` 年 `min_w >= 25%` 均衡配置组中 `PB_ANN_30_40_30` 以 `IS_Score = 2,581.5` 锁定第一，盲测 `OOS 24至26` 更斩获 **`+317.45%`**（`2024` `+88.64%` / `2025` `+60.71%` / `2026` `+37.70%` 对比沪深 300 跌 `12.24%`）。


## 四、Step 2：第二层全套双审（`v4_universal_double_audit.py`）与物理截断 `0.0` 证明

由 [step2_double_audit_and_trunc_proof.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/step2_double_audit_and_trunc_proof.py) 对总冠军 **`INSTBETA_V4_GRAND_CHAMPION` (`PB_ANN_30_40_30`)** 与伴随冠军 **`INSTBETA_V4_DYNAMIC_SLOT_CHAMPION` (`PA_S5_SCORE_RANK`)** 从头重跑完整六大审计模块与 `2024/12/31` 物理截断（见 [stage5_grand_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_grand_verdict.json) 与 [trunc_20241231_proof_stage5_grand.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/trunc_20241231_proof_stage5_grand.json)）：

| 审计模块 | `INSTBETA_V4_GRAND_CHAMPION` (`PB_ANN_30_40_30`) | `INSTBETA_V4_DYNAMIC_SLOT_CHAMPION` (`PA_S5_SCORE_RANK`) |
| :--- | :--- | :--- |
| **总裁决** | **`PASS` (`0 BLOCK / 0 WARN`)** | **`PASS` (`0 BLOCK / 0 WARN`)** |
| **(a) 六大历史时代与 TMT 占比** | **`PASS`** · `6/6` 时代全活跃全正超额；TMT 占比 **`23.6%`**（`76.4%` 非科技）；申万二级 HHI **`0.0202`** | **`PASS`** · `6/6` 时代全活跃全正超额；TMT 占比 **`23.2%`**；申万二级 HHI **`0.0191`** |
| **(b) 4/8/10 月财报与真空期** | **`PASS`** · 4/8/10 月入场 `135` 笔（胜率 `60.0%`、均收益 `+13.30%`），持仓超额 **`+144.6%`** | **`PASS`** · 4/8/10 月入场 `80` 笔（胜率 `55.0%`），持仓超额 **`+165.3%`** |
| **(c) 真 `2019 至 2026` Walk Forward** | **`PASS`** · 每年严格截断 `<= (Y减1)/12/31` 选权重，8 年盲测 **`+3,528.43%`**（超额 **`+3,493.48%`**），MDD `负14.68%`，Calmar（卡尔玛） `3.93`，**`8/8` 年正超额** | **`PASS`** · 每年严格截断选 `(priority, slots)`，8 年盲测 **`+1,815.12%`**（超额 **`+1,780.16%`**），MDD `负27.65%`，Calmar（卡尔玛） `1.64`，**`8/8` 年正超额** |
| **(d) 参数 `±20%` 高原稳定性** | **`PASS`** · `15/15`（`100.0%`）全通过，邻域最小留存 `99.2%`，零悬崖 | **`PASS`** · `14/14`（`100.0%`）全通过，最小留存 `68.3%`，零悬崖 |
| **(e) 四大熊市与冷却阀 ablation（消融）** | **`PASS`** · `4/4` 熊市全胜沪深 300（2018 `+13.6%` / 2022 `+49.1%` / 23至24H1 `+49.8%` / 26Q4 `+9.3%`）；强加全局冷却阀会自废武功跌至 `+644.9%` | **`PASS`** · `4/4` 熊市全胜沪深 300（2018 `+18.6%` / 2022 `+58.2%` / 23至24H1 `+30.6%` / 26Q4 `+9.3%`）；强加全局冷却阀跌至 `+1,839.7%` |
| **(f) D15、`amt20`、K线与排雷** | **`PASS`** · K 线最大差 `0.00159%`，`amt20<2亿` `0` 违规，涨跌停 `0` 违规，`daily_nav_recon = 0.0` | **`PASS`** · K 线最大差 `0.00000%`，`amt20<2亿` `0` 违规，涨跌停 `0` 违规，`daily_nav_recon = 0.0` |
| **物理 `2024/12/31` 硬截断证明** | **`PASS`** · `468` 已平仓腿 + `11` 在持槽 **`trade_mismatches = 0`**、**`slot_mismatches = 0`**、**`max_abs_diff = 0.0`** | **`PASS`** · `219` 已平仓腿 + `5` 在持槽 **`trade_mismatches = 0`**、**`slot_mismatches = 0`**、**`max_abs_diff = 0.0`**（仅日收益 float64 1 位 ULP `6.94e-18`） |
| **内存死线（`< 1.8 GB`）** | 峰值 **`1,470.4 MB`**（截断子进程 `1,103.7 MB`） | 峰值 **`1,291.9 MB`**（截断子进程 `828.7 MB`） |

### 逐年绩效实测总表（`INSTBETA_V4_GRAND_CHAMPION` · `PB_ANN_30_40_30` · `2016 至 2026`）

| 年份或区间 | 腿数 | 胜率 | 30bps 年再平衡收益 | 沪深 300 | 净超额 | 最大回撤 | Calmar（卡尔玛） | Sharpe | 平均仓位 | 80bps 年再平衡收益 | 恒定权重 30bps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2016` | 56 | 46.4% | +8.06% | 负11.16% | **+19.22pp** | 负6.06% | 1.32 | 0.78 | 45.2% | +6.31% | +7.93% |
| `2017` | 56 | 78.6% | +35.82% | +21.78% | **+14.05pp** | 负4.33% | 8.22 | 3.10 | 46.4% | +33.23% | +33.81% |
| `2018` | 34 | 23.5% | 负8.23% | 负25.31% | **+17.08pp** | 负15.51% | 负0.53 | 负0.74 | 30.8% | 负9.21% | 负7.90% |
| `2019` | 43 | 74.4% | +94.92% | +36.07% | **+58.85pp** | 负8.34% | 11.31 | 3.33 | 63.6% | +92.24% | +78.80% |
| `2020` | 54 | 75.9% | +122.68% | +27.21% | **+95.47pp** | 负12.72% | 9.64 | 3.20 | 64.9% | +117.71% | +109.65% |
| `2021` | 53 | 60.4% | +41.79% | 负5.20% | **+46.99pp** | 负11.36% | 3.68 | 1.67 | 63.8% | +39.27% | +45.84% |
| `2022` | 47 | 51.1% | +28.35% | 负21.63% | **+49.98pp** | 负6.79% | 4.20 | 1.90 | 33.3% | +26.72% | +23.78% |
| `2023` | 54 | 55.6% | +12.65% | 负11.38% | **+24.03pp** | 负6.50% | 1.96 | 1.09 | 46.2% | +10.33% | +12.11% |
| `2024` | 83 | 63.9% | +88.64% | +14.68% | **+73.95pp** | 负7.38% | 12.08 | 2.76 | 51.3% | +83.27% | +78.54% |
| `2025` | 89 | 60.7% | +60.71% | +17.66% | **+43.05pp** | 负7.76% | 7.82 | 2.63 | 63.0% | +55.88% | +65.99% |
| `2026` (至11/27) | 46 | 52.2% | +37.70% | 负12.24% | **+49.94pp** | 负14.90% | 2.88 | 1.50 | 45.5% | +35.49% | +38.92% |
| **`IS 2016至2023`** | **397** | **59.7%** | **+1,098.53%** | **负7.91%** | **+1,106.45pp** | **负15.51%** | **2.35** | **1.92** | **49.3%** | **+947.87%** | **+908.98%** |
| **`OOS 2024至2026`** | **218** | **60.1%** | **+317.45%** | **+18.42%** | **+299.04pp** | **负14.90%** | **4.29** | **2.26** | **53.5%** | **+287.08%** | **+311.72%** |
| **`OOS 2025至2026`** | **135** | **57.8%** | **+121.30%** | **+3.26%** | **+118.05pp** | **负14.90%** | **3.49** | **1.98** | **54.7%** | **+111.20%** | **+130.60%** |
| **`Full 10Y`** | **615** | **59.8%** | **+4,903.34%** | **+9.05%** | **+4,894.29pp** | **负15.51%** | **2.78** | **2.01** | **50.4%** | **+3,956.07%** | **+4,054.17%** |


## 五、Step 3：轻量化生产封板架构与周一 `2026/11/30` 实战调度

1. **生产级配置文件与秒级入口落盘**：
   * 生产总配置 [instbeta_v4_prod_config.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_prod_config.json) 锁定 `30% S1 + 40% S2 + 30% S3`（`PB_ANN_30_40_30`）与伴随 `PA_S5_SCORE_RANK` 参数及 Wave 10B 拆单上限。
   * 一键盘前脚本 [run_instbeta_v4_daily_premarket.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/run_instbeta_v4_daily_premarket.py) 实测 **`0.565 秒`**完成（远快于 `5.0 秒` SLA）、峰值内存仅 **`433.1 MB`**，零触碰 `V22.0`、零自动下单。
   * 影子账本 [instbeta_v4_shadow_ledger.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_shadow_ledger.json) 保持洁净 **`0`** 持仓、**`1,000,000.00 元`**全额现金待命。
2. **周一 `2026/11/30` 三策略联合指令与 Wave 13B 交叉排雷结论**（详卡见 [monday_20261130_instbeta_v4_combined_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/monday_20261130_instbeta_v4_combined_card.md)）：
   * **全线 `0%` 空仓观望**：`S1` 触发日频共振与 W1B 快速重启，但被 W1 周频水池红灯（12 月注入 `1.7527% < 1.95%`、净水池 `负0.1391`）一票熔断；`S2` 处 `STATE_4_BEAR_FREEZE_CASH`（沪深 300 低于 MA60 且 60 日跌 `12.25%`、全 A 站上 MA60 仅 `13.13%`）；`S3` 因创业板指 `2443.96` 低于 MA60 `2844.25` 达 `负14.07%` 锁仓 `HOLD_100PCT_CASH`。
   * **37 只唯一候补交叉排雷**：`full_pit` 只读衔接 `cninfo` 周五深夜与周末 `< 09:20` 公告及雪球后，精准拦截 **`2`** 只 `HARD_KILL`（`688205 德科立` `KS_03/KS_04`、`301308 江波龙` `KS_03/07/09/10` 命中 Wave 13B 屏蔽榜），标示 **`3`** 只 `SOFT_WARN`（`300870 欧陆通`、`688668 鼎通科技`、`002138 顺络电子`），保留 `32` 只洁净标的，并聚焦出 `688002 睿创微纳`（`S2 #8` & `Wave 13B #1` 半导体黄金区）、`601225 陕西煤业`（`S3 #2` & `Wave 13B #7` 煤炭开采黄金区）、`600803 新奥股份`（`S3 #15` 燃气Ⅱ黄金区）、`688123/688233/688048/300623`（半导体黄金区）、`600428 中远海特`（`Wave 13B #16`）与跨轨 `601919 中远海控` 作为后续解冻优先备选。
   * **竞价执行纪律**：严格执行 `09:25` 单笔容量上限（`2 至 5 亿` 限 `5.1 万`、`5 至 10 亿` 限 `23.9 万`、`10 至 20 亿` 限 `49.5 万`、`20 亿以上` 限 `99.9 万`），超额部分拆入 `09:30 至 09:45` 连续竞价按甜区限价接回。


## 六、全套 Stage 5 交付物索引

| 交付文件 | 核心用途 |
| :--- | :--- |
| [INSTBETA_V4_GRAND_FINAL_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/INSTBETA_V4_GRAND_FINAL_REPORT.md) | Stage 5 终局总装、锦标赛与双审总报告（本文） |
| [stage5_grand_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_grand_verdict.json) | 终局双冠军第二层全检与截断联合 JSON 裁决 |
| [trunc_20241231_proof_stage5_grand.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/trunc_20241231_proof_stage5_grand.json) | 物理 `2024/12/31` 硬截断 `0.0` 零泄露双证明 |
| [stage5_tournament_leaderboard.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_tournament_leaderboard.csv) | 195 组范式 A/B、排列、槽位与冷却阀全量排行榜 |
| [stage5_conflict_day_analysis.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_conflict_day_analysis.csv) | 24 个同日撞车日明细与全周期入选漏单对照 |
| [stage5_grand_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_grand_trades_10y.csv) & [stage5_grand_daily_nav.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_grand_daily_nav.parquet) | 终局总冠军 `615` 腿交易流水与 `2,648` 日净值序列 |
| [stage5_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/stage5_annual_summary.csv) | `2016 至 2026` 逐年与 `IS/OOS` 分段绩效总表 |
| [instbeta_v4_prod_config.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_prod_config.json) | 轻量生产实盘总配置（锁定 `PB_ANN_30_40_30`） |
| [run_instbeta_v4_daily_premarket.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/run_instbeta_v4_daily_premarket.py) | `0.565s` 一键每日盘前排雷与操作卡生产入口 |
| [monday_20261130_instbeta_v4_combined_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/monday_20261130_instbeta_v4_combined_card.md) | 周一 `2026/11/30` 终局三策略联合操作卡（双份同步存档） |
| [instbeta_v4_shadow_ledger.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_shadow_ledger.json) | 物理隔离 `0` 持仓、`100` 万现金待命影子账本 |

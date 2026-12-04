# Wave 8B 排错清零与二阶段原子重构总结报告

## 核心裁决

`最终裁决：NO GO，维持现役 V3.4 (P1 = 158.43x) 生产基准不变。` 彻底修复 Wave 7A 政策放大器的两处底层缺陷、摘除 Wave 7C 拖累项 `S2_L20_DM_Soft`、用 Wave 7A `92` 个黄金正交原子重构 Wave 7B 题材冷启动首板并检验轮动与主升浪分拆重融后，R9 锁定的 `15` 套候选架构在 R10 盲盒 `VAULT`（`2025/07/01` 至 `2026/12/02`）中 `0` 套同时通过五道合并铁门；所有实验均通过原始复权行情零误差校验、`2024/12/31` 物理截断零漂移校验与零同日换股审计。

## 一、Round 0 基线复现与全维度 `PIT（点时点）` 因子库

* **Round 0 基线精确复现**：现役 `V3.4 (P1)` 全周期（`2021/01/04` 至 `2026/12/02`）`30 bps` 净复利 **`158.4283x`**（`85` 笔，胜率 `58.82%`，去前三极值 `ex3 = 21.06x`，去前五极值 `ex5 = 9.02x`，`120 bps = 74.04x`，最大回撤 `45.88%`，`Calmar（卡尔玛） = 2.95`），`IS = 4.78x`，去 `924` `VAL = 5.39x`，连续盲盒 `VAULT = 3.16x`（`ex3 = 0.77x`），`2025/07/01` 清零锚点 **`13.16x`**，`2025` 年 `12` 个月度清零锚点中位 **`4.47x`**（极小 `3.52x`，最差锚点回撤 `58.33%`），`all4` 扰动中位 `80.37x` / 极小 `27.90x`。
* **795 因子全维度 `PIT（点时点）` 扫描**（[factor_atlas_200plus.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/factor_atlas_200plus.csv)）：严格在 `IS + VAL_EX924`（`<= 2025/06/30`）评估 `795` 个唯一因子（`3,024` 条记录，覆盖 `S1` 至 `S4` 与 `W7B_ModeA` / `W7B_ModeB`），其中 `902` 条达双期同向有效（`KEEP_BOOST` / `KEEP_DEMINE`），包括 `32` 条来自 Wave 7B 的冷启动与龙一卡位因子（`ix_pol_x_cold` 双期正有效 `IC +0.0547 / +0.0913`，`ix_cold_x_lowpos60` `+0.0464 / +0.0455`，`kpl_stk_hit_20d` 与 `kpl_best_early_ratio` 呈稳定过热排雷负效）。

## 二、攻关一：政策放大器排错重审（机制 A 与机制 B vs 锁单配对净收益）

1. **两处底层缺陷彻底修复验证**：
   * 剔除 `pub_d < 2021/01/04` 历史事件共 `372` 条，消除 `ti=0`（`2021/01/04`）宏观得分异常堆叠。
   * 取消宽泛关键词与 `tm > 0` 负分旁路，强制单条政策净正向（`ev_pos > ev_neg` 且 `R >= 0`）、`named_sectors_joined` 与个股 `SW2` 或 `SUB_THEME` 位掩码严格交集或 `S1` 同板块触发对齐，且要求并集硬门 `pol_clean_super >= 3.0` 与 `pol_clean_sec > 0`。单元测试确认 `M0623`（现代服务业与新型消费座谈会）仅映射消费物流文化板块（零命中半导体与电子化学品），`M0389` / `M0592` / `M0624` 净负向事件全数拦截。
2. **清洁版机制 A（固定延持 `12` 至 `20` 天高原）与机制 B（入场小幅加权 + 趋势健康顺延）实测**：

| 政策机制与持有天数 | 全周期 `30 bps` (`ex3`) | `120 bps` | 全周期回撤 | `VAL_EX924` | 连续 `VAULT` | 锁单配对（零多米诺）净倍数与胜比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 基准 `P1`（`10d`） | `158.43x (21.06x)` | `74.04x` | `45.88%` | `5.39x` | `3.16x` | 基准 `1.000x`（`85` 笔） |
| 清洁 `S2` 机制 A `12d` | `189.92x (22.44x)` | `88.76x` | `55.43%` | `5.06x` | `4.53x` | `87.60x`（`0.554x`，命中 `0/13` 胜，均益负 `0.49%` 降至负 `4.84%`） |
| 清洁 `S2` 机制 A `14d` | `250.07x (33.25x)` | `120.07x` | `44.77%` | `5.73x` | `7.28x` | `130.53x`（`0.825x`，命中 `4/13` 胜，均益负 `0.49%` 降至负 `0.92%`） |
| 清洁 `S2` 机制 A `15d` | `268.51x (35.70x)` | `130.09x` | `49.25%` | `9.20x` | `5.19x` | `103.69x`（`0.656x`，命中 `4/13` 胜，均益负 `0.49%` 降至负 `2.83%`） |
| 清洁 `S2` 机制 A `16d` | `354.30x (47.11x)` | `170.12x` | `49.08%` | `9.02x` | `6.53x` | `104.26x`（`0.659x`，命中 `4/13` 胜，均益负 `0.49%` 降至负 `2.55%`） |
| 清洁 `S2` 机制 A `18d` | `234.30x (31.15x)` | `112.50x` | `58.33%` | `7.68x` | `5.08x` | `102.24x`（`0.646x`，命中 `2/13` 胜，均益负 `0.49%` 降至负 `1.73%`） |
| 清洁 `S2` 机制 A `20d` | `139.61x (18.56x)` | `70.12x` | `51.60%` | `5.47x` | `3.06x` | `84.60x`（`0.535x`，命中 `4/13` 胜，均益负 `0.49%` 降至负 `3.07%`） |
| 清洁 `S2+S3` 机制 A `15d` | `109.94x (14.62x)` | `54.23x` | `51.12%` | `3.77x` | `5.19x` | `57.38x`（`0.363x`，命中 `4/18` 胜，均益 `+3.54%` 降至负 `1.60%`） |
| 清洁 `S2` 机制 B 趋势健康 `15d` | `198.41x (22.77x)` | `91.07x` | `55.43%` | `4.72x` | `3.55x` | `216.28x`（含全仓收获止盈；命中 `1/13` 胜，均益负 `0.49%` 至负 `0.65%`） |

`核心物理实锤`：彻底修净两处漏洞后，无论 `S2` 单放还是 `S2+S3` 双放，机制 A 在 `12` 至 `20` 天全部持有期上锁单配对净贡献均显著小于 `1.0x`（`0.363x` 至 `0.825x`），自由跑高倍率依然主要源于槽位多米诺换股效应；机制 B（第 10 天仅放行未破 `MA5` 且未螺旋断裂的盈利头寸）成功止住了锁单亏钱出血（均益由负 `2.83%` 收敛至负 `0.65%`），但自由跑下 `2025/07/01` 锚点落至 `6.54x`（对比 `P1` `13.16x`）且回撤扩大至 `55.43%`。

## 三、R10 盲盒五道铁门决战总表（对比 `V3.4 P1 = 158.43x`）

R1 至 R9 严格锁死 `VAULT`（`<= 2025/06/30`），锁定 `15` 套候选架构单次开箱 `VAULT`（完整 `16` 行台账见 [synthesis_showdown.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/synthesis_showdown.csv)）：

| 架构名称 | 类型 | `IS` | `VAL` 去 924 | 连续 `VAULT` | 全周期 `30bps` | `ex3` | `ex5` | `120bps` | 最大回撤 | `Calmar` | `07/01` 锚点 | `12` 月锚胜/平/负（中位 / 最差回撤） | `all4` 中位 / 极小 | 裁决 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`P1_V34_Base`** | **现役基准** | **4.78x** | **5.39x** | **3.16x** | **158.43x** | **21.06x** | **9.02x** | **74.04x** | **45.88%** | **2.95** | **13.16x** | **基准（4.47x / 58.3%）** | **80.37x / 27.90x** | **保留** |
| `W8B_CleanC_NoL20_HarvZTE` | 摘L20净底座 | 6.08x | 4.93x | 3.16x | 183.89x | 24.45x | 10.47x | 84.41x | 45.88% | 3.12 | 13.94x | 3 / 0 / 9（4.57x / 47.4%） | **167.01x / 107.69x** | FAIL |
| `W8B_CleanPol_S2_ModeA_H15` | 清洁政策A | 2.89x | 9.20x | 5.19x | 268.51x | 35.70x | 13.37x | 130.09x | 49.25% | 3.24 | 13.91x | 8 / 0 / 4（5.94x / 58.3%） | 139.41x / 60.32x | FAIL |
| `W8B_CleanPol_S2_ModeB_Trend15` | 清洁政策B | 6.08x | 4.72x | 3.55x | 180.78x | 20.75x | 7.25x | 83.73x | 55.43% | 2.26 | 6.54x | 5 / 0 / 7（4.20x / 55.4%） | 121.22x / 80.44x | FAIL |
| `R6_JointS23_U_S3Trend15` | 轮动主升联评 | 7.84x | 4.28x | 2.13x | 119.99x | 15.95x | 7.06x | 55.58x | 40.61% | 2.87 | 4.67x | 0 / 0 / 12（2.23x / 60.6%） | 124.52x / 77.31x | FAIL |
| `R6_3Core_NoS2_S1_S3_W7B_S4` | 去轮动三核 | 7.18x | 1.66x | 0.65x | 14.52x | 2.60x | 1.15x | 4.93x | 59.03% | 0.90 | 0.66x | 0 / 0 / 12（0.67x / 56.8%） | 39.53x / 3.18x | FAIL |
| `R7_E1_ModeA77_H3Fl4_NoPolExt` | 重构E1无延持 | **7.79x** | **7.12x** | 0.66x | 71.39x | 9.98x | 4.42x | 28.12x | 59.11% | 1.88 | 2.92x | 0 / 0 / 12（0.84x / 66.4%） | 53.78x / 24.63x | FAIL |
| `R7_E1_ModeA77_H3Fl4_TrendS3W7B` | 重构E1趋势延 | 7.17x | 6.83x | 0.65x | 61.86x | 8.65x | 3.83x | 24.81x | 59.11% | 1.78 | 3.38x | 0 / 0 / 12（1.06x / 65.3%） | 61.32x / 32.76x | FAIL |
| `R7_E1_ModeA77_S2S3Pol15_Trend` | E1全政策趋势 | 7.17x | 6.83x | 0.99x | 96.51x | 13.50x | 5.10x | 38.70x | 51.99% | 2.32 | 1.69x | 0 / 0 / 12（1.13x / 65.3%） | 93.17x / 43.21x | FAIL |
| `R8_4Core_JointS23_E1ModeA77` | 四核联合重融 | **9.80x** | 4.47x | 0.72x | 63.73x | 8.91x | 3.94x | 25.56x | 53.70% | 1.87 | 1.90x | 0 / 0 / 12（1.13x / 60.6%） | 87.25x / 40.89x | FAIL |
| `R8_E1_ModeB84_H4Fl4_Trend` | 高门ModeB | 2.34x | 5.75x | **7.14x** | 115.22x | 19.55x | 8.80x | 47.47x | 50.55% | 2.49 | **29.68x** | **12 / 0 / 0（6.78x / 54.1%）** | 107.93x / 2.91x | FAIL |

## 四、攻关二与攻关三关键发现

1. **摘除 `S2_L20_DM_Soft` 的纯底座效应（`W8B_CleanC_NoL20_HarvZTE`）**：
   * 去除 `S2_L20_DM_Soft` 后，`W8B_CleanC_NoL20_HarvZTE` 在全周期（`183.89x`）、`ex3`（`24.45x`）、`ex5`（`10.47x`）、`120 bps`（`84.41x`）、最大回撤（`45.88%`）、`07/01` 锚点（`13.94x`）、`12` 月锚中位（`4.57x`）与最差锚点回撤（`47.4%`）以及 `all4` 极小值（**`107.69x`**）均优于 `P1`。
   * 但因 `S1` / `S3` / `S4` 排雷仍使 `VAL_EX924` 略逊 `P1`（`4.93x` vs `5.39x`）且在 `2025` 年 `1` 月等 `9` 个月度锚点微弱跑输 `P1`（`3/0/9`），仍未越过五道全胜门。
2. **Wave 7B 题材冷启动与龙一首板重构暴露周期结构差**：
   * 用 `92` 黄金原子与冷启动及龙一卡位重建的 `W8B` 首板打分卡，在 `IS` 与 `VAL_EX924` 均跑出完美 **`+1.0000`** 六分位 Spearman 单调性（`Mode A`：`IS +7.32%`、`VAL +6.48%`；`Mode B`：`IS +3.21%`、`VAL +6.64%`）。
   * 但进入 `VAULT` 盲盒后，首板因子截面单调性显著衰减（`Mode A VAULT bin Spearman +0.0857`、`Mode B +0.1429`）；`Mode A`（`T+1 09:25`）在 `2021` 至 `2025/06` 将 `IV` 推升至 `107.93x`，却在 `VAULT` 拖累全线主仓至 `0.66x`；高阈值 `Mode B`（`T+2 09:25`，`thr=84`）则在 `VAULT` 实现 `12/0/0` 全胜与 `29.68x`，却在 `IS` 仅 `2.34x` 且 `all4` 极小跌至 `2.91x`。两者跨期互补却无法在同一套参数下同时通吃 `2021` 至 `2026`。
3. **`S2`（轮动）与 `S3`（主升浪）分拆重融实测**：
   * 用 `92` 个黄金通用与排雷原子构造共享底分并在 `S2` 与 `S3` 间动态竞价（`R6_JointS23_U_S3Trend15` 与 `R8_4Core_JointS23_E1ModeA77`）在 `IS + VAL` 显著抬升 `all4` 下限至 `50.44x`，但放宽 `S2` 抢占 `S3`（`S2:S3` 由 `49:18` 变为 `58:9`）后在 `VAULT` 明显跑输（`4.67x` vs `13.16x`）；完全删除 `S2` 的三核架构同样跌至 `14.52x`，证明 `P1` 既有 `S1 > S3 > S2 > S4` 绝对优先级在全周期更稳健。

## 五、物理真实性与合规核验

* **原始行情逐笔核价**：对比原始 `a_daily.parquet` 与 `a_delisted_daily.parquet`，`P1_V34_Base`（`85` 笔）最大相对价差 `1.178 × 10⁻⁷`、收益率误差 `1.805 × 10⁻⁷`；`R8_E1_ModeB84_H4Fl4_Trend`（`99` 笔）最大相对价差 `1.167 × 10⁻⁷`、收益率误差 `1.805 × 10⁻⁷`，ST、停牌、一字买、跌停强卖与同日 `09:25` 换股违规全为 `0`。
* **`2024/12/31` 物理截断复算**：全量 `969` 个交易日回放，`P1_V34_Base`、`W8B_CleanC_NoL20_HarvZTE` 与 `R8_E1_ModeB84_H4Fl4_Trend` 日收益率最大绝对漂移均为精确 **`0.0`**。
* **资源隔离与门禁合规**：全部进程 `OMP_NUM_THREADS=1`，单进程峰值内存均控制在 `1593.9 MB <= 1600 MB`，零 `yfinance` 与未来列使用，`_cache/` 总占用 `77.1 KB`（零 `>= 50 MB` 缓存），留存生产交易表为现役 `V3.4 P1`（[trades_best_clean.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/trades_best_clean.csv)）；`verify_astock_rd_gate.py`（V2.0 模式，`gate_v2`：`n/dof=4.47`，`ml_rules=0`，`OOS（样本外）` Spearman `0.2849`，阈值断崖 `2.28 pp`，`OOS（样本外）` 选股超额 `+5.23 pp`，截断漂移 `0.0`，扰动通过率 `1.000`）全部通过。

## 六、交付文件清单

* 架构对比总表：[synthesis_showdown.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/synthesis_showdown.csv)
* 795 因子全维度库：[factor_atlas_200plus.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/factor_atlas_200plus.csv)
* 现役留存交易明细（`V3.4 P1`）：[trades_best_clean.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/trades_best_clean.csv)
* 结构化汇总结果：[summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_b_bugfree_atomic_synthesis/summary.json)

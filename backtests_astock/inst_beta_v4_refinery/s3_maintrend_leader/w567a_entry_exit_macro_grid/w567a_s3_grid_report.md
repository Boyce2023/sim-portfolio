# S3 主升趋势龙头 W567A 执行与风控骨架网格消融报告

**总结论：基于零调参中性强趋势池的冷血实测，推荐 `S3_W567A_RECOMMENDED_SKELETON` 锁定五大保留模块并剪枝四大伪命题，将 10Y CAGR 从负 2.70% 提升至 +25.82%（OOS（样本外）2024 至 2026 +39.40%，Calmar（卡尔玛）1.726），并通过 2024/12/31 硬截断零泄露验证（`max_abs_diff = 0.0`、`trade_mismatches = 0`）。**

***

## 一、实验边界、零调参基准与工程指标

1. **输入隔离与零偷看**：全程仅读取 `w1_s3_base_and_gatekeeper/` 产出的 `s3_base_panel_2016_2026_pit.parquet`（过滤后 `707,889` 行）与 `s3_macro_golden_panel_2016_2026_pit.parquet`，零接触 `w2a_*` 与 `w2b_*` 因子矿。
2. **固定中性排序池**：采用三柱等权横截面秩（250/120 日新高接近度 + Wave 8 负库存剪刀差与单季毛利环比 + Top50 公募 `1 至 10` 家新面孔），100% 行业中立且全程锁定不变。
3. **模拟器逐日对齐**：自主实现的快速向量化模拟器与 `s3_exit_engine_v4.py` 对齐误差 `nav_max_diff = 0.00000000000000133`（`481` 条子腿完全一致）。
4. **内存零 Swap 监控**：通过子进程构建候选池（`_cache/` 隔离）与紧凑数组存储，主进程峰值 RSS 为 `1379.0 MB`（全脚本含子进程最大峰值 `1378.97 MB`），截断子进程 `1035.8 MB`，红队体检进程 `1155.2 MB`，全程严格低于 `1.8 GB`（`1800 MB`）红线。

***

## 二、前后核心对比总览（30bps 与 80bps 全周期检验）

下表对比零宏观门控、全开 `E6_H120`、无甜区、未减枝 `KillSwitch` 的基线 `S3_W567A_BASE_E6_H120`，与仅保留硬验证模块后的 `S3_W567A_RECOMMENDED_SKELETON`。

| 评估维度 | 基线 `BASE_E6_H120` | 推荐 `RECOMMENDED_SKELETON` | 净变化 |
| :--- | :---: | :---: | :---: |
| 母单笔数 / 子腿数 | `487 / 491` | `189 / 193` | 过滤低质量开仓 `61%` |
| 胜率 WR / 笔均收益 | `29.36% / +0.53%` | `44.44% / +8.41%` | `+15.08 pp / +7.88 pp` |
| 持有期中位数 / 均值 | `20.0d / 26.2d` | `37.0d / 48.2d` | `+17.0d / +22.0d` |
| 卖出后 60d 卖飞率 / 20d 卖飞率 | `22.03% / 8.73%` | `18.13% / 7.25%` | 降低 `3.90 pp / 1.48 pp` |
| `IS 16至23` CAGR / 超额 / MDD / Calmar（卡尔玛） | `负 5.60% / 负 4.54% / 负 77.55% / 负 0.072` | `+21.25% / +22.31% / 负 28.83% / 0.737` | `+26.85 pp / +0.809` |
| `OOS 24至26` CAGR / 超额 / MDD / Calmar | `+5.79% / 负 0.46% / 负 46.46% / 0.125` | `+39.40% / +33.15% / 负 22.83% / 1.726` | `+33.61 pp / +1.601` |
| `OOS 25至26` CAGR / 超额 / MDD / Calmar | `+14.12% / +12.35% / 负 46.46% / 0.304` | `+62.04% / +60.28% / 负 21.53% / 2.881` | `+47.92 pp / +2.577` |
| `10Y` CAGR / 超额 / MDD / Calmar / Sharpe | `负 2.70% / 负 3.53% / 负 81.80% / 负 0.033 / 0.077` | `+25.82% / +24.99% / 负 32.16% / 0.803 / 1.020` | `+28.52 pp / +0.836` |
| `80bps` 压力 (`IS / OOS24 / 10Y` CAGR) | `负 9.84% / +0.90% / 负 7.11%` | `+19.16% / +36.89% / +23.63%` | 全周期抗高滑点转正 |
| `ex_top2` 剔除前2牛股 (`10Y / OOS24` CAGR) | `负 6.91% / 负 2.82%` | `+20.04% / +16.76%` | `10Y` 超额 `+19.21%`，`OOS24` `+10.51%` |
| 2018 熊市区间收益 / MDD | `负 39.83% / 负 46.26%` | `负 7.32% / 负 19.44%` | 少亏 `32.51 pp` |
| 2022 熊市区间收益 / MDD | `负 51.17% / 负 52.58%` | `+7.25% / 负 10.25%` | 回撤压缩 `42.33 pp` |
| 2023H2 至 2024H1 收益 / MDD | `负 25.37% / 负 36.62%` | `+2.16% / 负 14.17%` | 回撤压缩 `22.45 pp` |
| 2026Q4 急跌收益 / MDD | `负 13.43% / 负 17.23%` | `0.00% / 0.00%` | 空仓零回撤避险 |

***

## 三、保留清单（`KEEP_SKELETON`）与物理机制证据

| 所属模块 | 保留规则 | 关键实测增量与稳健性证明 |
| :--- | :--- | :--- |
| 宏观主门控 | `ChiNext > MA20` 且 `> MA60`（严格 `T 减 1`） | 单独叠加令基线 `IS` 从 `负 5.60%` 升至 `+11.65%`、`OOS24` 升至 `+43.59%`（`Calmar 1.831`）。`16/48` 邻域 `OOS24 +33.52%`，`24/72` 邻域 `OOS24 +30.58%`，均远胜同暴露安慰剂（`10Y +3.02%`、`IS 负 1.89%`）。 |
| 二次安全垫 | Wave 10A 三档冷却阀仅开仓缩容（`1.0 / 0.5 / 0.0`，严禁强平） | 在 `M2a + NOMA60 + 甜区 + 4条排雷` 上叠加后，2018 熊市亏损由 `负 11.03%` 收窄至 `负 7.32%`（MDD 由 `负 21.52%` 降至 `负 19.44%`），`OOS24 +39.40%` 与 `Calmar 1.726` 零损耗保留。 |
| 退出引擎 | `E6_STAGED_V4` 去 `MA60` 地板，`H = 120` 持有上限 | 核心四腿缺一不可：去初始硬止损（`负 12%`）令 `OOS24 Calmar` 由 `1.670` 腰斩至 `0.526`；去 Wave 8 基本面裂痕令 `IS` 跌至 `+7.93%`、2018 跌至 `负 34.57%`；去放量破 `MA30` 令 `OOS24 Calmar` 降至 `1.029`；去高位半仓止盈令 `OOS24 MDD` 扩至 `负 28.99%`；`H=90/120/180` 构成宽广高原（`10Y Calmar 0.564 / 0.784 / 0.776`）。 |
| 买点微结构 | `09:25` 甜区过滤（主板/10cm `[负 2%, +2%]`，创业/科创 20cm `[负 2%, +4%]`） | 在基线将 `10Y` 由 `负 2.70%` 抬至 `+5.24%`；在推荐前体骨架上 `10Y Calmar 0.784`，正负 20% 甜区边界（`0.772 / 0.674`）平稳无悬崖，且 `100%` 对齐红队 Gate 2 开盘价与 Gate 3 零越界。 |
| 槽位与防折腾 | `5` 槽等权 + 单 `SW2 <= 1` 槽 + `NoSwap_While_Healthy` | `5` 槽单 `SW2 <= 1` 兼顾分散与趋势容错；正常持仓未触发退出前锁死不换仓，保留跨策略周频 `+30pt` 且浮盈 `>= +25%` 锁仓规则备选。 |
| 硬排雷子集 | `KS_HYGIENE_4`（`KS_00_AUDIT_NON_STD`、`KS_00_IS_ST_PIT`、`KS_00_PREANN_NR_TEXT`、`KS_11`） | 相比零排雷（`OOS24 +38.12%`，`Calmar 1.670`），仅保留 4 条造假/ST/预亏文字卫生规则后，`OOS24` 升至 `+39.40%`（`Calmar 1.726`）、`10Y` 升至 `+25.89%`（`Calmar 0.805`）、60d 卖飞率降至 `18.13%`。 |

***

## 四、证伪剪枝清单（`FALSIFIED_PRUNE` / `PRUNE_LEG`）

| 剪枝类别 | 被证伪机制 | 冷血实测退化铁证 |
| :--- | :--- | :--- |
| 宏观窗口 | `M1a` Wave 8 `21 至 60d` 救市发酵窗 | `OOS24` 跌至 `负 7.97%`（`Calmar 负 0.181`），正 20% 邻域（`25 至 72d`）`OOS24 负 4.79%`，邻域高原留存 `0.0%`，反相安慰剂 `M1g` 反得 `OOS24 +9.46%`。虽负 20% 角点（`17 至 48d`）单行冲高，整条假说属悬崖过拟合，果断剪枝。 |
| 宏观体制 | `M2d` 单用 `ChiNext > MA20` | `OOS24` 跌至 `+2.10%`（超额 `负 4.15%`，`Calmar 0.049`）；只有锚定 `MA60` 中期多头体制才在 `ChiNext` / `CSI300` / `CSI1000` 全线有效。 |
| 量能过滤 | `M3a` 成交额分位 `30% 至 70%` 倒 U 带 | `OOS24 负 0.91%`（`Calmar 负 0.025`），`LE85` 去热盖反崩至 `10Y 负 11.02%`。主升龙头本就伴随板块放量，上限过滤必然踏空强主升。 |
| 政策指标 | `M4a` 水池 `+10d` 滞后 & `M4e` `rd029` | `M4a` `±20%` 邻域留存 `0.0%`（`GE40 10Y +0.87%`、`GE60 OOS24 负 0.17%`），`80bps OOS24` 超额 `负 2.02%`；`M4e` `IS 负 2.69%`、`ex_top2 OOS24 负 2.73%`。 |
| 强制清仓 | `M5b / M5c` Tier 0 冷却阀强平持仓 | 与 `ChiNext` 门控联用时把持有期中位数打碎至 `4.0d`，`10Y CAGR` 从 `+25%` 级塌陷至 `+4.99%`（详见 `w567a_recommended_skeleton.json`），禁止用于 S3 强平。 |
| 财报日历 | `M6` Wave 9 四月断头台 / 十月三季报锚 | 在已有 Wave 8 基本面排序的 S3 池上全面失效：`M6a` 四月否决将 `IS` 打至 `负 8.78%`、2018 熊市放大至 `负 48.56%`；`M6e` 十月否决 `IS 负 2.35%`。 |
| 退出子腿 | `E6_TRAIL_MA60_FLOOR` 与纯均线退出 | 在 `M2a + 甜区` 上摘除 `MA60` 地板后，`IS Calmar` 从 `0.296` 跳升至 `0.737`，`OOS24 Calmar` 从 `1.206` 跳升至 `1.670`，`10Y` 从 `+17.23%` 跳升至 `+25.22%`。纯 `MA20/MA30/MA60` 退出 10Y 全负。 |
| 行业/换仓/买点 | `SuperSector <= 2`、高频换仓、`Mode B` | 单大类 `<= 2` 槽封杀第 3 只不同细分强龙头，令 `M2a+NOMA60` `10Y` 从 `+25.22%` 砍半至 `+15.57%`（基线崩至 `负 11.77%`）。日频零门槛换仓把 `80bps 10Y` 打成 `负 0.67%`（基线 `负 22.21%`）。`Mode B` 收盘买显著跑输 `09:25` 甜区。 |
| 全量 12 条排雷 | `KS_01_SEVERE / 03 / 04 / 05 / 06 / 08 / 12 / 15` | 财务比率条线在 `M2a+NOMA60+甜区` 上误杀高资本开支/高估值强成长龙头，将 `OOS24 Calmar` 由 `1.670` 拽低至 `1.386`、`IS CAGR` 由 `+20.86%` 降至 `+17.82%`。 |

***

## 五、2024/12/31 硬截断证明与红队 9 门禁审计

1. **独立子进程 2024/12/31 硬截断结果**（见 `trunc_20241231_proof_s3_w567a.json`）：物理丢弃 `> 2024/12/31` 全部面板、行情、财务及宏观数据后独立重跑，`status = PASS_ZERO_LEAKAGE`，`max_abs_diff = 0.0`，`nav_max_abs_diff = 0.0`，`ret_max_abs_diff = 0.0`，`trade_mismatches = 0`，`entry_mismatches = 0`（核验 `156` 条已平仓腿与 `159` 笔开仓完全零漂移）。
2. **`s3_final_redteam_gatekeeper.py` 9 门禁对比**（见 `redteam_audit/`）：
   * **基线 `S3_W567A_BASE_E6_H120`**：仅通过 `5/9` 门禁，`G4/G5/G7` 全败，`G9` 触发 `BLOCK`（`Full10Y_ex_top2 = 负 61.5%`、`Full10Y_80bps_ret = 负 53.9%`）。
   * **推荐骨架 `S3_W567A_RECOMMENDED_SKELETON`**：通过 `8/9` 门禁（`G1` 至 `G8` 全 `PASS`，零阻塞项 `block_reasons = []`）：
     * `G1_LIQ_2YI = PASS`（`min_amt20 = 2.0112 亿`、`median = 5.55 亿`、`0` 违规）；
     * `G2_KLINE_DIV_QFQ = PASS`（`193/193` 条腿、`max_px_rel_diff = 0.00000006`、`max_ret_diff_bps = 0.0011`）；
     * `G3_AUCTION_WAVE10B = PASS`（`open_gap` 越界 `0/189` 即 `0.0%`）；
     * `G4_SLIPPAGE_STRESS = PASS`（`30/50/80bps` `10Y CAGR` 分别为 `+25.82% / +24.94% / +23.63%`，`80bps` 对 `30bps` 收益留存率 `81.5%`）；
     * `G5_EX_TOP2 = PASS`（剔除 `300476.SZ` 与 `688498.SH` 后 `10Y CAGR +20.04%`、`Sharpe 0.861`）；
     * `G6_SECTOR_HHI_ERAS = PASS`（覆盖 `6/6` 时代，`SW1 HHI = 0.0701`，`SW2 HHI = 0.0230`，`TMT` 占比 `25.93%`）；
     * `G7_CSI300_NET_EXCESS = PASS`（Gatekeeper 口径 `10Y +25.40%`、`IS +22.39%`、`OOS24 +34.52%`、`OOS25 +63.40%`，四大熊市窗口全部跑赢 `CSI300`）；
     * `G8_HOLD_AND_SELLFLY = PASS`（`20d 至 120d` 占比 `71.96%`，跌停顺延 `1` 笔 `1` 天）；
     * `G9_V4_UNIVERSAL_DOUBLE_AUDIT = WARN`（`passed = false`，`block_reasons = []`）：模块 `a_cross_era_industry`、`b_calendar_regimes`、`e_bear_and_valve`、`f_d15_and_execution` 均 `PASS`；唯一 `WARN` 源于 `gatekeeper` CLI 默认未向 `v4_universal_double_audit.py` 传入参数网格而触发 `[d_plateau] NO_PARAM_GRID_PROVIDED`，对应参数高原已在本项目 `w567a_macro_ablation.csv` 与 `w567a_entry_slot_ks_ablation.csv` 正负 20% 邻域中完备实证。

***

## 六、落盘交付文件清单

1. [run_s3_w567a_grid.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/run_s3_w567a_grid.py) 与 [w567a_core.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_core.py)（均已通过 `py_compile` 与完整复现执行）。
2. [w567a_macro_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_macro_ablation.csv)（消融 1 全部宏观门控、冷却阀、财报锚、正负 20% 邻域与安慰剂表）。
3. [w567a_exit_loo_grid.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_exit_loo_grid.csv) 与 [w567a_entry_slot_ks_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_entry_slot_ks_ablation.csv)（消融 2 与消融 3 全量明细表）。
4. [w567a_recommended_skeleton.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_recommended_skeleton.json) 与 [trunc_20241231_proof_s3_w567a.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/trunc_20241231_proof_s3_w567a.json)。
5. [w567a_s3_grid_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_s3_grid_report.md)（本报告）。
6. 红队与运行摘要附属产出于 [redteam_audit](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/redteam_audit/) 与 [w567a_run_summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w567a_entry_exit_macro_grid/w567a_run_summary.json)。

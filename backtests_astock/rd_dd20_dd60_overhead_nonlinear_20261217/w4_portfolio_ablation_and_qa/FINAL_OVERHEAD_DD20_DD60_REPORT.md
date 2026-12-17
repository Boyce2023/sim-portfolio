# `dd20 / dd60` 套牢盘非线性分档、裸池前波与 `astock2` 共振终审定版报告

**总结论：经对 5 路研究产出执行因果性、IS/OOS 方向一致性、`S6.1` 单仓轮动 + 去运气检验（`Luck-Strip`）、参数扰动及原始 K 线逐笔复算 6 项硬审，准予进生产的 `dd20/dd60` 非线性扣分只有 3 项：`s_3to4` 中度套牢陷阱净扣 `15` 分（须严格使用收盘口径 `pos20_cc <= 0.50`）、`s_20cm_l1_lowopen` 60 日老峰过滤（`days_since_peak_60d > 20` 扣 `4` 分或叠 `dd60_hl > -25%` 扣 `10` 分）、以及 `s_1to2` 深跌断崖与 `600103` 同构套牢扣 `45` 分（修正 `fast_1to2_today.py` 单调加 `+97` 分漏洞，但明确否决 W1 原版 `Nonlin_C_PureDD` 因其在 `S6.1` 导致 M2 回撤恶化至 `-37.72%` 且 M3 暴跌 `34%`）；三项联合使 `S6.1` 5 年净值从 `2.113e9x` 升至 `3.718e9x` 至 `5.208e9x`（`M2` 从 `22,766.7x` 升至 `39,486.8x` 至 `55,315.3x`，去运气均超 `42,137x`，`M2` 回撤从 `-25.14%` 缩至 `-22.70%`，`M3` 稳升至 `94,152.7x`，`Ext26` 从 `593.1x` 升至 `848.2x`）。此外，W5 实证证伪了「前 10 日有板后继续慢涨蓄势」直觉（中低位全面输给板后回落洗盘），W6 证伪了裸短线 `R2_to_R1`（胜率 `35.6%` 均亏 `-1.35%`）并确认 `603926 铁流股份` `+5.02%` 高开拦截完全正确。**

---

## 一、三张终审裁决清单（准予进生产 / 仅做观察预警 / 明确否决）

### 1.1 准予进生产的非线性分档扣分清单（全过 IS、OOS、`S6.1`、Luck-Strip 与扰动检验）

| 策略 | 适用期 / 口径 | 精确分档与条件（严格 `ws_date < sig_date`） | 非线性扣分 / 动作 | 现役代码防重与实施红线 | 预期单策略与 `S6.1` 改善（`120bps`） |
|---|---|---|---|---|---|
| **`s_3to4`** | 常驻 5 年 | `dd20_hl ∈ [-25%, -10%]` 且 **`pos20_cc <= 0.50`**；`dd20_hl > -10%` 或 `< -25%` 维持 `0` 扣分 | **取消 `U01 +5` 并倒扣 `10` 分（相对现役净扣 `15` 分）** | **重大核查发现**：现役 [live_3to4_v40_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/live_3to4_v40_engine.py#L780-L782) 的 `U01` 实为高低价 `pos20_hl`，若直接按 `pos20_hl <= 0.50` 扣分会在 DEW 误杀 `002580 圣阳股份 (+43.06%)`；实盘实施**必须新增收盘口径 `pos20_cc`** | 单策略 IS `11.29% -> 14.28%`、OOS `13.35% -> 15.45%`；`S6.1` `M2 22,767x -> 34,327x`（去运气 `36,631x`，MDD `-25.14% -> -23.11%`）、`M3 92,805x -> 94,153x`（去运气 `95,890x`）、`Ext26 593.1x -> 848.2x` |
| **`s_20cm_l1_lowopen`** | 常驻 5 年（70 分体系） | 基准方案：`days_since_peak_60d > 20`；进阶方案：`days_since_peak_60d > 20` 且 **`dd60_hl > -25%`**（豁免深跌复位） | 基准扣 `4.0` 分；进阶扣 `10.0` 分或硬过滤 | 现役 [fast_20cm_ranglu_today.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/fast_20cm_ranglu_today.py) 无 `days_since_peak_60d` 或 `dd60`，零重复 | 基准方案：`S6.1 M2 22,767x -> 24,796x`（去运气 `casc=0`）、`M3 92,805x`、5Y DEW `+6.078% -> +6.154%`；进阶方案精准锁 10 笔老峰浅洗（WR `20%`, `-5.20%`, `p=0.0045`），`M2 24,014x`、M3 DEW 升至 `+6.902%` |
| **`s_1to2`** | 常驻 5 年（304.8 门槛） | 核心底线：`dd20_hl < -35%`；`600103` 同构重套陷阱：`dd20_hl ∈ [-35%, -25%)` 且 `runup_20d_hl >= 25%` 且 `overhead_amt_ratio_20d >= 85%`（黄金带 `-25..-18%` `0` 扣分） | 满足任一档扣 **`45` 分**（或仅对 `dd20_hl < -35%` 硬否决） | 修正 [fast_1to2_today.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/fast_1to2_today.py#L1431-L1434) 对深跌无上限给 `+97` 分漏洞；**严禁照搬 W1 `Nonlin_C_PureDD` 全砍 `dd60 < -25%`** | 仅 `dd20 < -35%`：`M2 22,767x -> 24,046x`（去运气 `24,046x`）、`M3 92,805x`；叠 `600103` 重套条件：`IS` 压出 9 笔均亏 `-3.17%`、`OOS` 压出 2 笔均亏 `-0.90%`，`M2 -> 33,684x`（去运气 `28,535x`）、`M3 92,805x` |

- **三项联合 `S6.1` 综合效果（[qa_s61_joint_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/qa_s61_joint_ablation.csv) 与 [qa_s61_final_approved.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/qa_s61_final_approved.csv)）**：
  - 保守组合 `J4`（`1to2 dd20<-35%` + `3to4 中度陷阱 -15` + `L1 days60>20 -4`）：`M2 39,486.8x`（去运气 `42,137.6x`，MDD `-22.70%`），`M3 94,152.7x`（去运气 `95,890.4x`，MDD `-26.37%`），5Y `3.718e9x`（80bps `1.312e10x`，跑赢 HS300 5Y `0.8347x`），`Ext26 848.2x`，DEW 5Y `+6.365%`。
  - 完整组合 `F_Joint`（`1to2` 含 `600103` 重套 `-45` + `3to4 -15` + `L1 -4`）：`M2 55,315.3x`（去运气 `50,004.4x`，MDD `-22.70%`，Calmar `138.2`），`M3 94,152.7x`（去运气 `95,890.4x`），5Y `5.208e9x`（80bps `1.823e10x`），`2026H2 11.66x`（WR `79.5%`），`Ext26 848.2x`（WR `84.0%`），DEW 5Y `+6.412%`。

### 1.2 仅做观察预警 / 软加分清单（不进现役硬拦截或回撤扣分）

| 标的 / 策略 | 信号定义 | 实证依据与限制 | 处置方式 |
|---|---|---|---|
| **`s_2to3` 深回撤** | `dd20_hl < -25%`（`-35..-25%:-5`、`<-35%:-10`） | IS `N=6` WR `33.3%` `-3.63%`，但 OOS 仅 `N=1`（`000032 深桑达A +27.67%`）直接反转；轻扣 `-5/-10` 在 `S6.1` M3 零剔除 | 仅作盘前预警标签，不入硬门 |
| **`s_duli_20cm`（暂态）** | `dd20_hl > -15%`（锁 `2026-07+`） | 与主过滤 `runup20 < 30%` 互补，补抓 `300017 网宿科技 (-7.83%)` 与 `688300 联瑞新材 (-10.02%)`，但适用期仅 `N=10` 小样本且上半年会误杀主升牛股 | 主硬门仍用 `runup20 < 30%`，`dd20_hl > -15%` 作预警与缩仓提示 |
| **`s_20cm_l2_inst`** | `overhead_amt_ratio_60d >= 50%` 且 `runup20 < 30%` | IS(`-1.87%`) 与 OOS(`-1.16%`, `p=0.035`) 同向偏弱，但 `S6.1` 扣 `6` 分错杀 `科新机电`/`宇树科技` 使 M3 跌至 `78,518x`（MDD `-31.02%`） | 仅作软预警，严禁硬扣 |
| **`astock2` 赛道共振** | `S6.1` `s_high` / `s_abn12_ge13T` / `s_4to5` / `s_5ban` 命中 `ai_top3` 或 `consec_top2_2d`；`s_2to3` `in_l3`（限开盘 `<= +2.5%`） | 2025 至 2026 两年（472 日）内 `S61` 叠 `consec_top2_2d`（`N=14`）胜率 `92.86%`、均收 `+14.07%`、`L5 0%`（`p=0.0193`）；`s_high + s_abn12` 叠 `ai_r1`/`consec_top2_2d` `100%` 胜率 | 仅限撞车优先排序或软加分，不改现役 5 年硬门槛；探讨放宽 `mkt < 1.3T` 与细化 `tox_90d` |

### 1.3 明确否决清单（跨期反转、误杀强股或虚假运气）

1. **否决 W1 `1to2_Nonlin_C_PureDD` 与 `1to2_Nonlin_B_ReclaimDual` 直接进生产**：两者对 `dd60_hl < -25%` 与无条件 `dd20_hl < -25%` 扣 `20` 至 `60` 分，在 `S6.1` 压出 `2024-02-19 002779 中坚科技 (+21.1%)` 换入 `s_fangong (-0.4%)` 导致 **M2 MDD 从 `-25.14%` 恶化至 `-37.72%`**，同时在 OOS 压出 `000510 新金路 (+8.3%)`、`600744 华银电力 (+20.5%)`、`002297 博云新材 (+3.8%)` 使 **M3 从 `92,804.9x` 暴跌至 `61,516.4x`（去运气 `66,580.9x`）、`Ext26` 从 `593.1x` 跌至 `435.5x`**。
2. **否决 `s_4to5`（N=36）与 `s_high`（N=30）任何回撤扣分**：`s_4to5` IS `-18..-10%` 亏 `-0.97%` 到 OOS 反转为 `+17.99%`（WR `83.3%`），硬切使 M3 跌 `38%`；`s_high` 扣分错杀 `英洛华`/`利君股份`，M2 去运气与 M3 双损。
3. **否决对 `s_fangong` 与 `s_abn12` 扣回撤分**：两者机制与实证均欢迎深跌/回撤（`s_fangong dd60<-35%` 23 笔 WR `95.7%` `+13.61%`；`s_abn12_ge13T dd20 ∈ [-18%,-10%]` `+15.11%` 优于浅回撤 `+4.80%`）。
4. **否决 `s_20cm_l4_v11`（IS/OOS 完全反转）与 `s_20cm_l2_inst` 回撤硬切**：`L4` 将 IS 条件放进 `S6.1` 使 M3 腰斩 `64%`（`92,805x -> 33,502x`）；`L2` `dd60 mid` 在 IS 仅 `N=1` 且 `S6.1` `116,165x` 经 `strip_luck` 证伪为换入 `北方长龙 (+37.2%)` 的 1 笔串联运气。
5. **否决「前 10 日涨停后继续慢涨蓄势」加分直觉（W5）**：无论裸池（77,905 笔）还是现役池，控异动空间 `>25%` 后中低位 `post_zt_cum_ret > 0%` 仍全面输给板后回落洗盘 `<=0%`（现役 `s_2to3` 回落组 `N=19` WR `89.5%` `+13.86%`，`20cm` `+4.86%` vs 慢涨 `>5%` `+0.39%`）。
6. **否决裸短线 `R2_to_R1`（昨第 2 今第 1）追涨与 `s_2to3` 高开豁免（W6）**：裸短线 `R2_to_R1`（`N=87`）胜率 `35.63%`、日等权 `-1.35%`（`2026H2 -2.91%`），`20cm` 连 3 日以上前 2（`d3_plus_top2`）跌至 `-4.52%`；二进三高开 `> +2.5%` 即使叠 `ai_top3`（`N=95`）仍亏 `-1.26%`（`L5 38.95%`），`2026-12-17 603926 铁流股份`（`+5.02%` 高开、静态 `61` 分）拦截完全正确。

---

## 二、6 项独立硬审明细与跨路径一致性核查

1. **(a) 严格因果与零重复计分**：
   - 核查共用底座 [s61_overhead_features_all.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/s61_overhead_features_all.parquet) 全 `976` 行：`ws_date >= sig_date` 为 `0`，核心特征 `NaN` 为 `0`；仅 `s_duli_4b` `6` 笔因 `14:55` 尾盘买入出现 `sig_date == buy_date`，W6 已强制回退使用 `T-1` 盘后赛道排名，W5 裸池 `77,905` 笔 `ws_date >= sig_date` 与 `sig_date >= buy_date` 均为 `0`。
   - 生产源码共线性核查：捕获 `live_3to4_v40_engine.py` `U01` 实为 `pos20_hl` 而非 W2 所用 `pos20_cc`；核实 `fast_1to2_today.py` L1431-1434 对 `dd20 <= 0.86` 等单调加 `+97` 分的源码根因；核实 `fast_20cm_ranglu_today.py` 与 `days_since_peak_60d` 零共线。
2. **(b) IS (`2021..2024`) -> OOS (`2025..2026`) 一致性**：否决了全部 IS 有效但 OOS 反转方案（`L4`、`s_4to5`、`s_2to3` 硬切、`1to2 dd60 < -25%` 全扣、`L2 dd60`）。
3. **(c) `S6.1` 单仓轮动 + `Luck-Strip` 完整对照（含 `80bps`、`120bps`、Calmar、HS300 净超额、DEW）**：完整数值表见 [qa_s61_joint_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/qa_s61_joint_ablation.csv) 与 [qa_s61_final_approved.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/qa_s61_final_approved.csv)，所有推荐方案经 `strip_luck_vs_ref` 验证均非 1 笔烂票撞上串联牛股的假红利。
4. **(d) 参数扰动稳健性**：
   - `s_3to4`：`[-22%,-12%] -12` 分（M2 `32,924x` / M3 `97,167x`）、`[-25%,-10%] -15` 分（M2 `34,327x` / M3 `94,153x`）、`pos20_cc <= 0.45 / 0.50 / 0.52` 均优于基线；边界扩至 `[-28%,-8%] -18` 分会误伤 `002929`/`000678` 级联使 M3 降至 `80,385x`，故严格锁死 `[-25%,-10%]` 与 `pos20_cc <= 0.50`。
   - `s_1to2` `600103` 重套条件：`oh20 >= 0.80 / 0.85 / 0.90` 三档在 M2 均达 `30,455x` 至 `33,684x`（去运气 `28,535x` 至 `30,455x`）、M3 均稳守 `92,805x`。
   - `s_20cm_l1_lowopen`：`days60 > 17 / > 20` 扰动全稳。
5. **(e) 原始 K 线逐笔复算防伪（0 误差）**：
   - 由 W4 独立读取 `stock_flow_chip_pit.parquet`（使用 `price / qfq_factor` 精确复权口径）对 `13` 笔被截/大扣分历史代表股（[qa_kline_spotcheck.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/qa_kline_spotcheck.csv)）及今日 `2026-12-17 600103 青山纸业`（`ws_date=2026-12-15`）逐日复算：`dd20_hl` 最大误差 `4.92e-08`、`dd60_hl` `3.92e-08`、`overhead_amt_ratio_20d` `9.89e-08`、`days_since_peak_60d` 误差 `0`；`600103` 精确复算为 `dd20_hl=-27.23%`、`dd60_hl=-27.23%`、`runup20_hl=+47.99%`、`overhead_amt_ratio_20d=96.93%`。
6. **(f) 常驻 vs 暂态红线**：4 条独立暂态策略（`s_5ban` `N=17`、`s_duli_20cm` `N=10*`、`s_duli_4b` `N=6*`、`s_duli_kayidong` `N=3*`）严守 `2026-07+`/`2026-10+` 适用期、零 5 年与 M2 回测，均诚实标小样本，无误加回撤硬滤。

---

## 三、交付文件索引

- 终审脚本与结果（[w4_portfolio_ablation_and_qa/](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/)）：`step1_qa_audit_and_kline.py`、`_qa_s61_variants.py`、`step2_s61_joint_ablation_and_sensitivity.py`、`step2b_refine_checks.py`、`step3_final_joint_check.py`、`qa_kline_spotcheck.csv`、`qa_s61_joint_ablation.csv`、`qa_s61_joint_diffs.csv`、`qa_s61_refine_checks.csv`、`qa_s61_final_approved.csv`、`FINAL_OVERHEAD_DD20_DD60_REPORT.md`。
- 五路原始报告索引：[W1_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w1_1to2_2to3_and_features/W1_REPORT.md) | [W2_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w2_3to4_4to5_high_abn_transient/W2_REPORT.md) | [W3_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w3_20cm_three_legs/W3_REPORT.md) | [W5_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w5_raw_universe_prewave_stepup/W5_REPORT.md) | [W6_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w6_astock2_track_rank_resonance/W6_REPORT.md)。

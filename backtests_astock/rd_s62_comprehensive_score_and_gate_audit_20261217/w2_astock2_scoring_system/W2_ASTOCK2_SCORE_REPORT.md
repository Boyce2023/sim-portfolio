# W2：`astock2` 板块排名（Top 1 / Top 2 / Top 3）共振分数制度设计与全池回测报告

> **总结论（先给结论）**：在严格 `T` 日盘后 `rd076` 排名对齐 `T+1` 买入、且用 `in_l3_nonhit` 剥离 221 池静态偏差后，**`S6.1` 现役单仓主仓的打分门槛建议保持原样，严禁把近线边缘票强行提拔进 `S6.1` 抢单仓槽位**。原因很直接：虽然在独立近线边缘池（`N=1,301`，原亏 `-0.31%`）里，叠加科技表 A 的 AI Top 2（统一比例 `+8%` 加分：`100` 分制 `+8`、`70` 分制 `+5.6`、`300` 分制 `+24`）能把 `13` 笔被拒票拉正至胜率 `76.92%`、均收 `+6.11%`（`2025 IS +6.97%`、`2026 OOS +5.11%`、去 Top 2 仍 `+2.58%`、`L8 0%`），并单独改善 `s_20cm_l2_inst`（`4.38x -> 5.82x`）与 `s_2to3`（限 `<=+2.5%`：`6.78x -> 7.48x`），但一旦放进 `S6.1` 单仓，由于 `S6.1` 本身单笔均收高达 `+7.7%`，近线票（哪怕降级为仅填闲置现金日 `CashFill`）仍会占用单槽从而堵死次日 `s_3to4` 或 `20cm` 强股，使 `F_Joint` 的 `2026 OOS` 净值从 `515.56x` 跌至 `348.33x`（常规加分）或 `492.15x`（`CashFill`）。全部分析中唯一在 `S6.1` 不伤 `OOS` 且显著增厚的机制是「**保护 `s_5ban` 与 `s_duli_20cm` 前提下的同梯队同阶段撞车优先权（`CProt_aiTop2`）**」，使 `F_Joint` 两年净值从 `94,152.74x` 升至 `135,562.29x`（去运气同为 `135,562.29x`，`MDD -26.37%` 不变），但因全两年仅触发 `2` 次换手且全在 `2025 IS`（`2026 OOS` 换手 `0` 次），按反过拟合纪律列为灰色边界项交由 Buwen 拍板。

---

## 一、三栏终审裁决清单（全候选透明摊开）

### 栏①【硬过关，建议进 S6.2 生产】

1. **暂无通过全部反过拟合死线的新增改分项，现役 `S6.1` 评分门槛与结构保持原样**。具体依据：所有近线提拔方案（机制 A）、同策略重排（机制 B）、跨梯队抢槽（机制 C5~C9）及负向扣分（机制 D），均未能同时满足「`2025 IS` 与 `2026 OOS` 双向正增益 + `S6.1` 单仓 `Luck-Strip` 去运气后仍升 + 去 Top 2 极值仍为正」。

### 栏②【灰色边界 / 机制有理但样本或 OOS 碰撞不足，交 Buwen 拍板】

1. **候选 1：`S6.1` 保护高标下的同梯队同阶段撞车优先权（`CProt_aiTop2` / `CProt_consecTop2`）**
   1. **规则定义（1 参数）**：不改任何策略门槛与分数，仅在同梯队（`10cm` 内或 `20cm` 内）且同开盘阶段撞车时，优先选择命中 `rd076` AI Top 2（或 `consec_top2_2d`）的票；**绝不挤占 `s_5ban` 与 `s_duli_20cm`（优先级 `<1.0`）**。
   2. **正面收益数据（`120bps`）**：`P0_Base` 下 `M3_2Y` 从 `92,804.90x` 升至 `133,621.65x`（`IS_25` `217.06x -> 312.53x`）；`F_Joint` 下 `M3_2Y` 从 `94,152.74x` 升至 `135,562.29x`（`IS_25` `182.62x -> 262.94x`），去运气 `casc_M3` 同为 `135,562.29x`，`MDD` 维持 `-26.37%`。`CProt_consecTop2` 则升至 `102,641.65x`（`+9.0%`）。
   3. **风险与样本短板**：全两年仅发生 `2` 次换手，且**全部集中在 `2025 IS`**（`2025-02-13` `s_high 000818 航锦科技 +16.6%` 替换 `s_3to4 000785 居然智家 +6.9%`；`2025-08-05` `s_20cm_l1 301357 北方长龙 +37.2%` 替换 `s_20cm_l2 300584 海辰药业 +3.9%`），**`2026 OOS` 与 `Ext26` 换手数为 `0`（`515.56x` 与 `848.17x` 均持平）**。若不保护 `s_5ban`（`C1_withinTier`），`2026-08-27` 会误把 `000017 深中华A`（`+19.0%`）换成 `s_4to5 003040 楚天龙`（`+3.7%`），使 `OOS_2026` 跌至 `479.27x`。
2. **候选 2：独立分仓 / 多槽场景下，科技表 A + AI Top 2 统一比例 `+8%` 加分（`100pt:+8 / 70pt:+5.6 / 300pt:+24`）**
   1. **规则定义（1 套统一比例，禁按 8 策略各自拟合）**：仅对 `is_table_a_stock` 且 `ai_top2`（排除 `R2_to_R1` 更稳）在对应分制下加 `+8%` 比例分（`s_2to3` 严守高开 `<=+2.5%` 硬门）。
   2. **正面收益数据**：在 `N=1,301` 近线边缘池（基准亏 `-0.31%`，`in_l3` 非命中近零）中，`ai_top2` 全池 `N=92` 胜率 `53.26%` 均收 `+2.62%`（`trim2 +1.95%`，`p=0.0078`，`BH-FDR q=0.0568`）；落到 `+8%` 比例提拔且限科技表 A 时，`N=13` 胜率 `76.92%` 均收 `+6.11%`（`IS_2025` `N=7` `71.4% +6.97%`；`OOS_2026` `N=6` `83.3% +5.11%`；去 Top 2 仍 `+2.58%`；`L8 0%`）。在**独立单策略回测**上显著改善 `s_20cm_l2_inst`（`71 -> 73` 笔，`4.38x -> 5.59x..5.82x`，`MDD -31.60% -> -22.22%`）与 `s_2to3`（`24 -> 26` 笔，`6.78x -> 7.48x`）。
   3. **为何不可直接进 `S6.1` 单仓**：放进 `S6.1` 后 `F_Joint` `OOS_2026` 从 `515.56x` 跌至 `348.33x`（常规加分）或 `492.15x`（降级 `CashFill`）。具体伤掉的 4 笔主仓交易全部可查：`2026-03-12` 提拔 `s_1to2 002150 正泰电源(+4.8%)` 堵死次日 `301396 宏景科技(+9.8%)`；`2026-08-06` 提拔 `s_2to3 002990 盛视科技(+7.0%)` 堵死次日 `s_3to4 002552 宝鼎科技(+15.0%)`；`2026-08-12` 提拔 `s_1to2 603009 北特科技(-2.9%)` 堵死当日 `20cm_l2 301520 万邦医药(+23.6%)`。即使不限定科技表，非科技 `2026-07-03` 提拔 `s_2to3 603505 金石资源` 直接亏损 `-17.2%`。

### 栏③【明确反向或纯噪音，建议不动】

1. **常规近线提拔全部进 `S6.1`（`A1..A11`）**：全线导致 `OOS_2026` 与 `Ext26` 净值下滑 `13%` 至 `41%`。
2. **`s_1to2` / `s_3to4` / `s_4to5` / `s_high` 单独近线提拔**：`s_1to2` 近线 `ai_top2`（`N=4`）仍亏 `-0.99%`；`s_3to4` 与 `s_high` 近线命中 `ai_top3` 均为 `0` 笔；`s_4to5` 近线 `ai_top2`（`N=3`）去 Top 2 均亏 `-7.53%`。
3. **跨梯队抢槽（`C5..C9`）**：允许低顺位 `20cm` 抢 `10cm` 槽位，导致 `casc_M3` 去运气净值从 `94,152.74x` 暴跌至 `26,022x..36,348x`，`IS` 与 `OOS` 双双恶化。
4. **负向扣分（`D1` / `D2`）**：对非 `L3` 池扣 `3%` 在 `S6.1` 零变动（`94,152.74x`）；对 `ai_avoid` / `R2_to_R1` 扣 `5%` 仅多踢 `1` 笔近线，与纯正加分无差异。
5. **同策略多票重排（`Mech B`）**：在 `S6.1` 单仓内 `0` 笔换手；仅 `s_20cm_l2_inst` 独立多候补日（`32` 天）中有 `2~5` 次换手提升 `+0.55..+0.77pp`。
6. **裸 `R2_to_R1` 追高**：近线仅 `N=6` 且已由 W6 证实裸池胜率仅 `35.63%` 均亏 `-1.35%`。

---

## 二、`rd076` 口径审计与近线边缘候选池全量实证

1. **`rd076` 每日 JSON 与静态 `l3_core_pools_latest.json` 偏差审计（[w2_l3_mapping_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_l3_mapping_audit.csv)）**：
   1. `rd076` `472` 日数据包每日平均展示 `57.2` 条细池，其中 `468/472` 天与 `l3_core_pools_latest.json`（`2026-12-15` 更新）的细池成分家数存在差异，与 `2026-12-14` 版相比更是 `472/472` 天存在家数差异（例如 `2026-12-14` 包内 `L3_054` 为 `25` 家而新版静态 JSON 为 `23` 家）。
   2. 差异物理原因有二：`rd074_sources.py` 在每日计算时动态过滤 `listed_days > 5`、`amt_yi > 0`、`~is_st`、`mkt != 30cm`，且 `l3_core_pools_latest.json` 于 `12-15` 迭代过一轮成分；同时 `rd076` 包内高标龙头均已脱敏为 `[高标]`，**不含个股代码**，故所有个股归属只能以 `l3_core_pools_latest.json` 为准并在池内做 `in_l3_nonhit` 对照剥离静态偏差。
2. **近线边缘池信号扫描（`N=1,301`，距门槛 `<=25` 分、`1to2` `<=35` 分，[w2_mech_a_near_threshold_resonance.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_mech_a_near_threshold_resonance.csv)）**：

| 信号 / 对照组 | `ALL_2Y` (`N`, 胜率, 均收, 去Top2, `L8`, `p` / `BH-q`) | `IS_2025` (`N`, 胜率, 均收, 去Top2) | `OOS_2026` (`N`, 胜率, 均收, 去Top2) | `OOS_2026H2` (`N`, 胜率, 均收) |
|---|---|---|---|---|
| `_NEAR_BASE` (全近线基准) | `1301`, `39.66%`, `-0.31%`, `-0.40%`, `17.37%` | `551`, `37.02%`, `-0.53%`, `-0.76%` | `750`, `41.60%`, `-0.14%`, `-0.25%` | `325`, `39.38%`, `-0.68%` |
| `_IN_L3_ALL` (221池基准) | `633`, `41.55%`, `+0.09%`, `-0.11%`, `15.48%`, `p=0.176` | `231`, `38.10%`, `+0.18%`, `-0.36%` | `402`, `43.53%`, `+0.03%`, `-0.17%` | `183`, `41.53%`, `-0.52%` |
| **`ai_r1`** (AI 第 1 名) | `50`, `56.00%`, **`+3.90%`**, `+2.70%`, `10.00%`, `p=0.011 / q=0.057` | `16`, `50.00%`, `+5.12%`, `+1.62%` | `34`, `58.82%`, `+3.32%`, `+2.05%` | `20`, `65.00%`, **`+4.07%`** |
| **`ai_top2`** (AI 前 2 名) | `92`, `53.26%`, **`+2.62%`**, `+1.95%`, `8.70%`, `p=0.008 / q=0.057` | `33`, `48.48%`, `+2.85%`, `+1.13%` | `59`, `55.93%`, `+2.49%`, `+1.60%` | `33`, `60.61%`, `+2.16%` |
| **`ai_top2_tech`** (科技前 2) | `72`, `54.17%`, `+2.53%`, `+1.67%`, **`6.94%`**, `p=0.021 / q=0.057` | `26`, `50.00%`, `+1.95%`, `+0.32%` | `46`, `56.52%`, `+2.85%`, `+1.72%` | 尾部极少 `L8` |
| `ai_top3` (AI 前 3 名) | `125`, `48.00%`, `+1.72%`, `+1.16%`, `9.60%`, `p=0.041 / q=0.059` | `48`, `43.75%`, `+1.82%`, `+0.61%` | `77`, `50.65%`, `+1.65%`, `+0.79%` | `40`, `57.50%`, `+0.93%` |
| `d1_first_top2` (首进前 2) | `69`, `56.52%`, `+2.57%`, `+1.67%`, `8.70%`, `p=0.031 / q=0.058` | `27`, `48.15%`, `+2.52%`, `+0.35%` | `42`, `61.90%`, `+2.60%`, `+1.35%` | 同向正收益 |
| `consec_top2_2d` (连 2 日前 2) | `23`, `43.48%`, `+2.77%`, `+0.94%`, `8.70%`, `p=0.158 / q=0.194` | `6`, `50.00%`, `+4.35%`, `-0.58%` | `17`, `41.18%`, `+2.21%`, `+0.30%` | 样本较小 |

---

## 三、`S6.1` 单仓消融汇总与统一比例分值表

1. **`S6.1`（`P0_Base` 与 `F_Joint` 双底座，`120bps` / `80bps` + `Luck-Strip` + 去 Top 2 汇总，[w2_s61_ablation_results.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_s61_ablation_results.csv) 与 [w2_s61_cashfill_and_protected_c.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_s61_cashfill_and_protected_c.csv)）**：

| 底座与方案 | `n_tr` | `WR120%` | `M3_2Y` (`80bps` / `120bps`) | `casc_M3` (去运气) | `trim2_M3` (去Top2) | `IS_2025` | `OOS_2026` | `Ext26` (`120bps`) | `MDD%` | `Calmar` | `DEW均%` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_Joint / 00_Base` | `137` | `79.6%` | `163,120x` / **`94,152.7x`** | `94,152.7x` | `50,520.9x` | `182.62x` | **`515.56x`** | **`848.17x`** | `-26.37%` | `2,029.6` | `+6.866%` |
| `F_Joint / A7_aiTop2Tech_p8` | `136` | `78.7%` | `109,764x` / `63,612.2x` | `63,612.2x` | `34,133.4x` | `182.62x` | `348.33x` | `573.05x` | `-26.37%` | `1,635.9` | `+6.820%` |
| `F_Joint / CF_aiTop2Tech_p8` | `137` | `79.6%` | `N/A` / `89,877.2x` | `89,877.2x` | `N/A` | `182.62x` | `492.15x` | `809.66x` | `-26.37%` | `N/A` | `N/A` |
| `F_Joint / B1_rerank_tb` | `137` | `79.6%` | `163,120x` / `94,152.7x` | `94,152.7x` | `50,520.9x` | `182.62x` | `515.56x` | `848.17x` | `-26.37%` | `2,029.6` | `+6.866%` |
| **`F_Joint / CProt_aiTop2`** | `137` | `79.6%` | `N/A` / **`135,562.3x`** | **`135,562.3x`** | `N/A` | **`262.94x`** | **`515.56x`** | **`848.17x`** | `-26.37%` | `N/A` | `N/A` |
| `F_Joint / CProt_consecTop2` | `137` | `79.6%` | `177,827x` / `102,641.7x` | `102,641.7x` | `55,076.0x` | `199.09x` | `515.56x` | `848.17x` | `-26.37%` | `2,128.2` | `+6.866%` |
| `F_Joint / C1_withinTier` | `139` | `79.1%` | `258,052x` / `147,152.4x` | `152,109.5x` | `78,959.8x` | `307.04x` | `479.27x` | `682.52x` | `-26.37%` | `2,594.2` | `+6.866%` |
| `F_Joint / C5_crossTier` | `142` | `77.5%` | `200,816x` / `113,133.3x` | `94,022.6x` | `60,705.6x` | `245.22x` | `461.36x` | `657.02x` | `-26.37%` | `2,245.2` | `+6.866%` |
| `P0_Base / 00_Base` | `138` | `79.0%` | `161,438x` / `92,804.9x` | `92,804.9x` | `49,797.7x` | `217.06x` | `427.55x` | `593.10x` | `-26.37%` | `2,013.6` | `+6.716%` |
| `P0_Base / CProt_aiTop2` | `138` | `79.0%` | `N/A` / `133,621.6x` | `133,621.6x` | `N/A` | `312.53x` | `427.55x` | `593.10x` | `-26.37%` | `N/A` | `N/A` |

2. **8 策略统一比例分值表与独立/合仓定夺（[w2_strategy_score_table.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_strategy_score_table.csv)）**：
   1. 按 Buwen 统一比例规范（`100` 分制基准 `+8` 分 = `70` 分制 `+5.6` 分 = `300` 分制 `+24` 分；`+5%` 扰动对应 `+5 / +3.5 / +15`），**`S6.1` 单仓下 8 策略一律保持现役门槛（加 `0` 分进门槛）**，仅 `CProt_aiTop2` 撞车平局/同梯队优胜权列栏②待拍板。
   2. 若未来开通**独立多槽子策略或观测信号**：仅 **`s_20cm_l2_inst`（`+5.6` 分，仅科技表 A，独立从 `4.38x -> 5.59x`）**、**`s_2to3`（`+8` 分，严守开盘 `<=+2.5%` 硬门，仅科技表 A，独立从 `6.78x -> 7.48x`）**、**`s_20cm_l4_v11`（`+5.6` 分，仅科技表 A，独立从 `7.50x -> 7.80x`）** 表现偏正；`s_1to2`、`s_3to4`、`s_4to5`、`s_high` 严禁近线加分。

---

## 四、22 笔真实个股抽检核验（`rd076` + `SFC` 开盘可买性 + 5m 真实卖点）

全量 `22` 笔抽检明细见 [w2_case_spotcheck.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_case_spotcheck.csv)（`22/22` 笔 `T+1` 均非一字且可买），关键代表股如下：
1. **`300870 欧陆通`（`2025-02-24`，`s_20cm_l1_lowopen` 提拔）**：`2025-02-21` 盘后 `rd076` `L3_010` 排名第 `2`，分差 `-3.01`（`66.99 vs 70.0`），次日低开 `-4.42%` 可买，5m 与池内收益精准一致 `+8.12%`。
2. **`688244 永信至诚`（`2026-09-29`，`s_20cm_l1_lowopen` 提拔）**：`2026-09-28` 盘后 `L3_052` 排名第 `1`，分差 `-4.01`，次日低开 `-3.13%`，5m 核验收益精准一致 `+16.58%`。
3. **`002990 盛视科技`（`2026-08-06`，`s_2to3` 提拔堵车负例）**：`2026-08-05` 盘后 `L3_016` 排名第 `2`，分差 `-5.00`，虽本身 5m 赚 `+7.39%`，但在 `S6.1` 单仓内直接挤掉次日 `s_3to4 002552 宝鼎科技`（`+15.0%`）。
4. **`603505 金石资源`（`2026-07-03`，非科技 `s_2to3` 提拔负例）**：`L3_135` 排名第 `1`，分差 `-4.00`，次日开 `-1.03%`，5m 核验暴亏 `-16.83%`，直接验证非科技表不能随意提拔。
5. **`000818 航锦科技`（`2025-02-13`）vs `000785 居然智家`（`CProt_aiTop2` 正例）**：同为 `10cm` 同阶段撞车，`000818`（`s_high`）命中 `AI Rank 1` 替换未命中的 `000785`（`s_3to4`），`+6.17% -> +17.05%`（5m 核验 `+17.91%`）。
6. **`000017 深中华A`（`2026-08-27`，未保护 `s_5ban` 误杀负例）**：若不保护 `s_5ban`，`s_4to5 003040 楚天龙`（`AI Rank 1`，5m `+4.15%`）会挤掉当日 `s_5ban 000017 深中华A`（开 `+1.16%`，`S6.1` 实赚 `+19.52%`）。

---

## 五、交付物清单

1. 报告：[W2_ASTOCK2_SCORE_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/W2_ASTOCK2_SCORE_REPORT.md)
2. 核心数据表：[w2_l3_mapping_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_l3_mapping_audit.csv)、[w2_mech_a_near_threshold_resonance.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_mech_a_near_threshold_resonance.csv)、[w2_mech_a_bonus_grid_promoted.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_mech_a_bonus_grid_promoted.csv)、[w2_mech_b_same_strategy_rerank.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_mech_b_same_strategy_rerank.csv)、[w2_mech_d_pos_vs_neg.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_mech_d_pos_vs_neg.csv)、[w2_standalone_strategy_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_standalone_strategy_ablation.csv)、[w2_s61_ablation_results.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_s61_ablation_results.csv)、[w2_s61_trade_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_s61_trade_diffs.csv)、[w2_s61_cashfill_and_protected_c.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_s61_cashfill_and_protected_c.csv)、[w2_strategy_score_table.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_strategy_score_table.csv)、[w2_case_spotcheck.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/w2_case_spotcheck.csv)
3. 复现脚本：[_w2_common.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/_w2_common.py)、[_w2_pool_builders.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/_w2_pool_builders.py)、[_w2_s61_sim.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/_w2_s61_sim.py)、[step0_audit_l3_and_build_pools.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/step0_audit_l3_and_build_pools.py)、[step1_mechanisms_a_b_d.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/step1_mechanisms_a_b_d.py)、[step2_s61_portfolio_ablation.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/step2_s61_portfolio_ablation.py)、[step2b_cashfill_and_standalone.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/step2b_cashfill_and_standalone.py)、[step3_case_audit_and_perturb.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/step3_case_audit_and_perturb.py)

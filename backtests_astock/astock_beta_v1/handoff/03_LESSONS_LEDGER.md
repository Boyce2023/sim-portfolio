# 已证实有效与失败的经验账本

> **核验说明**：以下每条均对照硬盘真实文件摘取数字并标注证据文件路径。未找到独立落盘文件或独立对照统计表支撑的部分，均已明确标注「未核实」，零编造。

## 一、已证实有效的经验（5 项）

### 1. 四级容量漏斗与解锁大龙头市值上限
* **结论**：必须先卡一级与二级行业成交容量门（`SW1` 成交占比 `>= 5%`、`SW2` 成交占比 `>= 1.5%` 且日均成交满 2 亿股票数 `>= 8` 只），并彻底放开大龙头市值与成交额上限，才能真正抓住主流板块的大中军龙头。
* **关键数据**：
  * 加容量门且解锁上限的 `A1_CapGated_SW1_SW2_CoreDragon`（无机械止损 `EX3_Pure_NoStop`，2022 至 2026 年 19 笔）：年化 `+29.63%`（累计 `+239.53%`），胜率 `36.84%`，盈亏比 `5.24`，最大回撤 `负 67.24%`；触发日 Top 1 命中经典真龙 `3` 次、Top 3 命中 `5` 次（含 `2024/02/19`、`2025/06/09`、`2026/11/27` 选中 `300394.SZ 天孚通信`），`2024/12/31` 物理截断验证 `0` 错配。
  * 对照组：同框架受控小盘偏置组 `B1_Orig_Uncapped_Control`（21 笔）年化仅 `+1.23%`（累计 `+5.93%`），盈亏比 `1.87`，经典真龙命中 `0` 次；无容量门的严格四级漏斗 `A1_Strict4L_SW1Top1_SW2Top1`（22 笔）年化 `负 18.47%`（累计 `负 61.79%`）。
* **证据文件**：[research_4layer_capacity_gated.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_capacity_gated.json)、[research_4layer_cascade_vs_flat.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_cascade_vs_flat.json)。

### 2. 200 只真龙头纯盘面规律
* **结论**：不靠任何财务指标，200 只真龙头在启动位置、资金热度剪刀差与均线斜率卖点上与假突破、慢股显著分离。具体为：买入只取中枢右侧（`pos_120d` 甜区大致对应 `55% 至 85%`，避开 `90%` 以上透支高位）、偏好机构先手减散户后手（`inst_lead_minus_retail_lag_3layer > 0`）、卖出必须要求跌破 20 日线且 20 日线 5 日斜率转负。
* **关键数据**：
  * 样本构成：2022 至 2026 年 20 个季度共 `200` 只季度前 10 真龙头（IS 120 只 + `OOS（样本外）` 80 只），对照 `2,595` 只慢股底、`2,595` 只防守慢股与 `2,481` 只假突破。
  * **中枢右侧区间**：真龙头启动时 `pos_120d` 中位数 `76.09%`（25 至 75 分位 `61.82% 至 86.38%`），`pos_250d` 中位数 `74.15%`（25 至 75 分位 `50.40% 至 86.15%`）；假突破启动时 `pos_120d` 中位数已透支至 `90.71%`（慢股底为 `53.86%`）。代码与方案将此实证区间归纳为 `55% 至 85%` 中枢右侧甜区。
  * **机构先手减散户后手**：`inst_lead_minus_retail_lag_3layer` 真龙头中位数 `+0.1970`（`inst_ind_lead_z_3layer` 中位数 `+0.2642`），假突破组中位数为 `负 0.0749`。同时 `94.5%` 真龙头启动时 `n_top_pm_hold` 为 `0`（中位数与 75 分位均 `0` 家）。
  * **20 日线斜率转负卖点**：单纯跌破 20 日线（`EX2_MA20_Close`）在 200 只真龙头上中位净收益仅 `+6.93%`（均值 `+51.38%`，早期洗盘震出率 `72.5%`）；加上 20 日线 5 日斜率转负条件后（`EX3_MA20_SlopeNeg_Break`），中位净收益跃升至 `+68.14%`（均值 `+93.80%`），中位利润捕获率由 `3.68%` 升至 `42.32%`，早期洗盘震出率降至 `46.5%`。
* **证据文件**：[research_nofin_leader_dna.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_nofin_leader_dna.json)。

### 3. 核爆日豁免（打破慢频注资水池红灯滞后）
* **结论**：慢频周度注资水池指标存在 5 日滞后，单靠它会在低位十年级放量普涨首日亮红灯踏空；必须叠加纯大盘物理核爆豁免规则，同时把高位脉冲与假底挡在门外。
* **关键数据**：
  * 豁免三门槛：`(沪深 300 涨 >= +3.5% 且上涨率 >= 94% 或 创业板涨 >= +7.0% 且上涨率 >= 92%) 且 20 日量比 >= 1.20x`；前 5 日沪深 300 累计涨幅 `<= +3.0%`；大盘 60 日回撤 `<= 负 5.0%`。
  * 实测边界：上周五 `2026/11/27` 沪深 300 涨 `+4.17%`、创业板 `+11.61%`、上涨率 `96.52%`（零财务版口径 `96.3%`）、量比 `1.24x`、前 5 日 `负 2.12%`、60 日回撤 `负 12.15%`，全条件通过豁免；`2026/11/04`（沪深 300 `+2.31%`、上涨率 `82.98%`）被严格拒掉（后 20 日跌 `负 13.33%`）；`2024/09/30`（前 5 日 `+15.70%`、60 日回撤 `0.0%`）被严格拦截（后 20 日跌 `负 8.16%`）。
* **证据文件**：[v5_s1_surge_exemption_audit.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot/v5_s1_surge_exemption_audit.json)、[V5_S1_SINGLE_SLOT_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot/V5_S1_SINGLE_SLOT_REPORT.md)、[V51_S1_NOFIN_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/V51_S1_NOFIN_REPORT.md)。

### 4. V6 游资时间尺度拉长实验（只成立一半）
* **结论**：将游资规则拉长 10 至 30 倍，在 15 至 20 个交易日（`15x` 至 `20x`）尺度预测力最强（30 日开始衰减）；由于日内 10% 涨停锁筹物理墙在月度尺度消失，仅「极端超跌板块卡位撬板」与「高潮情绪拥挤熔断」可迁移，「高标首阴反包」「二进三多波接力」「无容量门平台突破」全部失效。
* **关键数据**：
  * 尺度规律（7 大原型、234 枚纯非财务因子、49 组四倍尺对齐家族）：`15x` 全样本 60 日 `OOS（样本外）` `|RankIC|` 达 `0.0517`、`|ICIR60|` 达 `0.4612`；`20x` 全样本 `|IC40|` 达 `0.0655`、`|IC60|` 达 `0.0594`，正向 11 组 `IC60 OOS（样本外）` 达 `+0.0408`；`30x` 样本外 `|IC60|` 降至 `0.0486`。
  * 可迁移机制：`V6_PRY_SNIPER_10X`（`10x` 极端超跌撬板）10 年 12 笔累计 `+127.92%`（超额 `+118.87%`，胜率 `75.0%`，最大回撤 `负 18.66%`），近 5 年 6 笔 `+36.87%`（胜率 `66.7%`，回撤 `负 10.76%`，但仓位暴露仅 `4.8%`）；高潮熔断因子 `g_xq_surge_s20` 60 日 `OOS（样本外）` IC 达 `负 0.0925`（`ICIR 负 1.8419`），拉萨席位 `g_lhb_lhasa_crowd_s10` 60 日 `OOS（样本外）` IC 达 `负 0.0810`。
  * 失效机制：高标首阴反包（原型 C）裸池 60 日 IS `负 2.96%` / `OOS（样本外）` `负 1.36%`，加容量门单仓仍亏 `负 80.11%`；二进三多波接力（原型 B）裸池 60 日 IS `负 3.22%` / `OOS（样本外）` `负 1.90%`；无容量门平台突破（原型 A 裸突）单仓 10 年亏 `负 73.98%` 至 `负 90.38%`。双轮原型 `V6_DUAL_FRACTAL` 近 5 年 30 笔 `+111.26%`，胜率 `40.0%`，最大回撤 `负 48.70%`。
* **证据文件**：[V6_FRACTAL_YOUZI_BETA_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/V6_FRACTAL_YOUZI_BETA_REPORT.md)、[v6_fractal_summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/v6_fractal_summary.json)。

### 5. 2026 年 8 月光通信情境对比案例（只作测试样本，禁用于拟合）
* **结论**：2026 年 8 月初大跌后反攻窗口，筹码极轻且前期深洗后率先点火的太辰光、天孚通信走出主升暴涨，而公募二季报重仓极度拥挤、前期未洗透的中际旭创、新易盛在短暂反弹后持续走弱。同时需注意 2025 年 8 月主升中段老龙头反而大涨，该规律存在行情阶段边界，且本案例严格只作情境样本，不得用于拟合打分规则。
* **关键数据（截至 2026/08/03 基准）**：
  * 轻筹码洗透组：`太辰光` 前 60 日最大回撤 `负 57.7%`，Top 50 公募仅 `2 只` 升至 `3 只`（重仓 `6.6 亿`），8/3 涨 `+3.94%`、8/4 涨 `+12.92%`，后 10 日 `+63.6%`、后 40 日 `+82.5%`；`天孚通信` 前 60 日回撤 `负 49.1%`，Top 50 公募由 `59 只` 腰斩洗至 `28 只`（`92.3 亿`），8/3 涨 `+5.55%`、8/4 涨 `+17.45%`，后 10 日 `+58.8%`、后 40 日 `+42.1%`。
  * 重仓拥挤组：`中际旭创` 前 60 日回撤仅 `负 34.7%`，Top 50 公募由 `150 只` 增至 `191 只`（`630.5 亿`），后 40 日 `负 9.9%`；`新易盛` 前 60 日回撤仅 `负 35.4%`，Top 50 公募由 `150 只` 增至 `164 只`（`615.3 亿`），后 40 日 `负 0.3%`。
  * 核验状态说明：`inst_beta_v4_refinery/` 下**独立案例研究 JSON 或报告文件：未核实**（未单独成文落盘，上述硬数据仅留存于原会话脚本输出 [transcript_full.jsonl](file:///Users/huaichuaibeimeng/.gemini/antigravity/brain/05cd5d74-51d9-4909-ae24-4391f01374e1/.system_generated/logs/transcript_full.jsonl) 第 14013、14018、14023 行）；另 [research_4layer_cascade_vs_flat.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_cascade_vs_flat.json) `W8_2026_08`（2026/08/03）记录旧四级漏斗当时错选传媒股 `000676.SZ 智度股份`（后 60 日 `负 11.35%`）；方案 V1 第八节第 4 条已明定该案例「只作第 6 条两种情境测试样本，不用来拟合」。
* **证据文件**：[ASTOCK_BETA_PLAN_V1.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/ASTOCK_BETA_PLAN_V1.md)（第八节第 4 条）、[research_4layer_cascade_vs_flat.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_cascade_vs_flat.json)（`W8_2026_08`）、[transcript_full.jsonl](file:///Users/huaichuaibeimeng/.gemini/antigravity/brain/05cd5d74-51d9-4909-ae24-4391f01374e1/.system_generated/logs/transcript_full.jsonl)（第 14013 至 14023 行；独立成文报告未核实）。

## 二、已证实失败的经验（9 项）

### 1. V5 策略 3 用自由现金流与低 PE 与低波选股（买成银行煤炭，大幅跑输真龙头）
* **结论**：保留 `FCF/EV`、`1/PE` 与 60 日低波双核选股虽能靠慢股刷出高胜率，但完全背离 A 股 Beta 抓大弹性主升龙头的目标，单笔涨幅远远落后同期全市场第 1 名。
* **关键数据**：V5 策略 3（`V5_S3_SINGLE_SLOT_SNIPER`）近 5 年 14 笔交易（重度落入煤炭、银行、交运）总胜率 `78.6%`、累计 `+413.01%`，但**单笔均值仅 `+12.38%`（约 `+12.4%`）**；同期可买池第 1 名单笔均值高达 **`+216.4%`**，平均每笔落后同期第 1 名 **`204.0` 个百分点**。
* **证据文件**：[v5_s3_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot/v5_s3_spec.json)（记录 `mean_ret_pct = 12.38`）、[V5_S3_SINGLE_SLOT_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot/V5_S3_SINGLE_SLOT_REPORT.md)、[v51_s3_nofin_gap_benchmark.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot_nofin/v51_s3_nofin_gap_benchmark.json)（`prev_v5_s3_comparison` 明确记录 `12.4` vs `216.4`）。

### 2. 负 12% 机械紧止损误杀主升洗盘
* **结论**：大弹性龙头启动初期常伴随剧烈洗盘回撤，叠加 `负 10%` 至 `负 12%` 窄幅机械价格止损会在正确方向上把大牛股提前洗下车，压低胜率或大幅损耗长周期复利（注意：若选股本身未过滤高波题材垃圾股，仅拆止损也会吃深回撤，需靠选股结构与趋势斜率卖点共同解决）。
* **关键数据**：
  * 在已做对四级容量漏斗与解锁上限的 `A1_CapGated_SW1_SW2_CoreDragon` 上，纯趋势无止损 `EX3_Pure_NoStop` 近 5 年年化 `+29.63%`（累计 `+239.53%`，胜率 `36.84%`）；加上 `负 12%` 机械止损（`EX3_With_Neg12Stop`）后年化降为 `+27.63%`（累计 `+215.54%`，胜率降至 `33.33%`，多触发止损 2 笔）。
  * 在 `V5.1_S2_NOFIN` 消融测试中，把 `MA20` 斜率破位换成 `负 10%` 窄止损，10 年收益暴跌 `115.1` 个百分点（由 `+651.3%` 跌至 `+536.2%`），最大回撤反而由 `负 36.6%` 恶化至 `负 42.1%`。
  * 诚实边界：`负 12%` 单项在全历史下具体「误杀真龙逐笔清单」**未核实**（未单独存成专表，且在部分未做容量门控的旧实验 `B1_Cap15_SW2Top1_UnlockedIgn` 中 `EX3_With_Neg12Stop` 年化暂时高于无止损，说明必须「先选对真龙 + 再去紧止损」）。
* **证据文件**：[research_4layer_capacity_gated.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_capacity_gated.json)、[V51_S2_NOFIN_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/V51_S2_NOFIN_REPORT.md)、[V5_S3_SINGLE_SLOT_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot/V5_S3_SINGLE_SLOT_REPORT.md)。

### 3. 多槽分仓摊薄弹性与收益
* **结论**：在 A 股 Beta 狙击强主线场景下，多槽分散会把第一名真主线的仓位摊薄进次优标的，大幅拉低全周期收益。方案 V1 已硬锁 `max_slots = 1` 单仓满仓。
* **关键数据**：
  * 策略 1 口径：多槽/双轨 `V4.1`（42 笔）近 5 年累计 `+1,856.8%`；改单槽 100% 满仓唯一第 1 名 `V5_S1`（19 笔）近 5 年累计跃升至 `+3,832.3%`。同在 V4 策略 1 进攻腿中，单槽 `BURST_SLOTS1_V4` 10 年收益 `+4,389.0%`（胜率 `87.5%`），显著高于 `DynSlot_1_2` 多槽 `BURST_V4_A` 的 `+1,957.8%`。
  * 合龙路由口径：同为 `S1 > S2 > S3`，`2 槽` 10 年收益 `+11,419.1%`，扩至 `5 槽` 后跌至 `+4,059.0%`（漏单与摊薄并存）。
* **证据文件**：[V5_S1_SINGLE_SLOT_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot/V5_S1_SINGLE_SLOT_REPORT.md)、[S1_POLICY_BOTTOM_V4_FINAL_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/S1_POLICY_BOTTOM_V4_FINAL_REPORT.md)、[INSTBETA_V4_GRAND_FINAL_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod/INSTBETA_V4_GRAND_FINAL_REPORT.md)。

### 4. 连续标准分（zscore）黑盒选股
* **结论**：用横截面 `zscore_row` 线性加权合成连续总分，既无法让交易者 3 秒看清某只票为什么入选、哪条项加减了几分，也容易在去掉某几列后静默丢失政策方向匹配等核心逻辑，违背方案 V1 硬规格。
* **关键数据与证据**：`V5.1_S1_NOFIN`（[run_v51_s1_nofin.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/run_v51_s1_nofin.py) 第 367、382、387、737、745 行）全程采用 `zscore_row(...)` 连续标准分合成 `sc`，虽跑出近 5 年 `+1,150.1%`，但丢失了政策大模型方向匹配且完全不透明。**「离散透明打分卡 vs 连续标准分黑盒」的定量对比收益差异：未核实**（目前硬盘尚无透明打分卡版定型回测可对比，正由方案 V1 新会话重做）。
* **证据文件**：[run_v51_s1_nofin.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/run_v51_s1_nofin.py)、[V51_S1_NOFIN_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/V51_S1_NOFIN_REPORT.md)、[ASTOCK_BETA_PLAN_V1.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/ASTOCK_BETA_PLAN_V1.md)（第十节第 1 条）。

### 5. V5.1 策略 2（去财务轮动版）胜率仅 55%、0 笔进同期前 20
* **结论**：`V5.1_S2_NOFIN` 虽然近 5 年净收益 `+141.2%` 看似为正，但几乎全靠个别波段撑场、单笔平均完全抓不到市场核心龙头，属典型低质量「平庸波段」，未通过龙头对标门禁。
* **关键数据**：近 5 年（2022 至 2026）共 `20` 笔，胜率 **`55.0%`**，收益 `+141.2%`（80bps `+118.3%`），最大回撤 `负 35.5%`，盈亏比 `2.43`；剔除前 2 大牛股后近 5 年收益转为 **`负 1.2%`**；同期全市场前 20 强命中率 **`0.0%`**（`stock_in_top20_rate_pct = 0.0`），本策略单笔均收仅 **`+6.2%`**，同期全市场第 1 名均收 `+109.5%`、前 5 名均收 `+84.3%`、前 20 名均收 `+58.4%`。
* **证据文件**：[v51_s2_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/v51_s2_spec.json)、[v51_s2_annual_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/v51_s2_annual_5y.csv)、[V51_S2_NOFIN_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/V51_S2_NOFIN_REPORT.md)。

### 6. 小市值上限挡掉大龙头
* **结论**：把「轻筹码」曲解为死卡小市值、对流通市值超过 `400` 亿与成交额超过 `12` 亿的大中军重重扣分，不仅会买进缺乏持续性的小盘假突破，还会直接把真正的大容量核心龙头挡在门外。
* **关键数据**：
  * `run_4layer_capacity_gated.py` 中旧控制组 `B1_Orig_Uncapped_Control` 对 `float_mv_yi > 400` 亿扣 `0.35` 分、对 `amt20 > 12` 亿持续扣分且限制 `pm_hold_arr < 6`，结果近 5 年年化仅 **`+1.23%`**、经典真龙命中 **`0` 次**；解锁大龙头市值上限并加容量门后，`A1_CapGated_SW1_SW2_CoreDragon` 年化跃至 **`+29.63%`**、Top 1 命中 **`3` 次**（含 `天孚通信`）。
  * V6 突破池 `P_A_Brk60` 检验同样证实：最轻小市值前 20% 样本内 60 日反而亏损 **`负 4.42%`**（`OOS（样本外）负 2.81%`），放开市值后的大中军组 20 日超额为 **`+0.92%`**（`OOS（样本外）+1.01%`）。
* **证据文件**：[run_4layer_capacity_gated.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/run_4layer_capacity_gated.py)（第 630 至 646 行）、[research_4layer_capacity_gated.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_capacity_gated.json)、[V6_FRACTAL_YOUZI_BETA_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/V6_FRACTAL_YOUZI_BETA_REPORT.md)（第 34 行）。

### 7. 子板块不设容量门被小板块劫持
* **结论**：二级或三级子板块如果不设全市场成交占比底线与最低流动性股数门，仅靠涨幅或宽度排序，极易在反弹或震荡日被仅有 3 至 6 只股、全市场成交占比不足 0.5% 的边缘冷门小板块劫持榜首，导致主线彻底跑偏。
* **关键数据**：
  * `2026/11/27` 盘后 `v51_s3_nofin_spec.json` 实测（`top_sw2_eod` 无容量门榜）：排第 1 的是`纺织制造`（成交占比仅 **`0.15%`**，仅 **`3`** 只流动性股，得分 `0.8754`），第 2 是`小家电`（成交占比 **`0.45%`**，仅 **`6`** 只股），第 4 是`专业服务`（成交占比 **`0.13%`**，仅 **`3`** 只股）；加上 `SW1 >= 5%`、`SW2 >= 1.5%` 且 `n_liq >= 8` 容量门后，正确锁定主线`电子 → 半导体`。
  * 10 年对比：未加容量门的严格四级漏斗 `A1_Strict4L`（`research_4layer_cascade_vs_flat.json`）近 5 年 22 笔年化 `负 18.47%`（累计 `负 61.79%`，回撤 `负 80.17%`），补上容量门后 `A1_CapGated` 翻盘至年化 `+29.63%`。
* **证据文件**：[v51_s3_nofin_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot_nofin/v51_s3_nofin_spec.json)（`monday_2026_11_30_signal`）、[research_4layer_cascade_vs_flat.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_cascade_vs_flat.json)、[research_4layer_capacity_gated.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_4layer_capacity_gated.json)。

### 8. 把公募家数当重权或硬门槛
* **结论**：公募季报披露天然滞后，极速真龙启动时往往尚未进入 Top 50 公募前十大重仓；把「公募家数」当成选股主权重或硬门槛，要么在单因子排序里买进基本面平庸的小众滞涨股，要么直接踢掉真龙头。公募持仓只能作高拥挤避雷扣分与事后审美对照。
* **关键数据**：
  * `research_nofin_leader_dna.json` 显示 200 只真龙头启动时 `94.5%` 尚未出现 Top 50 公募持仓（`n_top_pm_hold` 中位数与 75 分位均为 `0` 家）。
  * `V5_S3_SINGLE_SLOT_REPORT.md` 裸奔消融显示：公募甜区单因子 `rk_pm_fp` 单独排序时 10 年胜率 `30.4%`，近 5 年胜率跌至 **`12.5%`**、收益 **`负 77.01%`**、最大回撤 `负 77.98%`。
  * `V5.1_S3` 消融显示（`Abl_4Stage_Uptrend_P1_Hard1to6PM`）：硬加 `1 至 6` 家公募正向偏置后，近 5 年胜率由 `53.3%` 降至 `46.7%`；`V5.1_S2` 中若将 0 公募强制放大权重（`0.70` 分），10 年收益跌至 `+38.9%`、胜率跌至 `37.1%`。
* **证据文件**：[research_nofin_leader_dna.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/research_nofin_leader_dna.json)、[V5_S3_SINGLE_SLOT_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot/V5_S3_SINGLE_SLOT_REPORT.md)、[v51_s3_nofin_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot_nofin/v51_s3_nofin_spec.json)、[V51_S2_NOFIN_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/V51_S2_NOFIN_REPORT.md)。

### 9. V5.1 策略 1 去财务后胜率从 89.5% 降至 66.7%
* **结论**：彻底切除 `KS_12` 财务排雷与公募盈利改善因子后，策略 1 暴露出此前高胜率有相当比例依靠财务防雷过滤低质反弹股支撑，纯盘面版亟需补回政策大模型方向匹配、核爆精细规则与透明打分卡结构约束。
* **关键数据**：原含财务版本 `V5_S1` 近 5 年 19 笔胜率 **`89.5%`**、累计收益 **`+3,832.3%`**（盈亏比 `13.66`，回撤 `负 26.2%`）；100% 物理去财务版 `V5.1_S1_NOFIN`（`V51_S1_NOFIN_PM10`）近 5 年 18 笔胜率降至 **`66.7%`**、累计收益降至 **`+1,150.1%`**（净超额 `+1,167.9%`，回撤 `负 24.3%`，盈亏比 `6.54`，`2023` 与 `2025` 年胜率均掉至 `50.0%`；11 年全样本 29 笔胜率 `65.5%`、收益 `+1,667.9%`）。
* **证据文件**：[v51_s1_main_summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/v51_s1_main_summary.json)、[V51_S1_NOFIN_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin/V51_S1_NOFIN_REPORT.md)、[V5_S1_SINGLE_SLOT_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot/V5_S1_SINGLE_SLOT_REPORT.md)。

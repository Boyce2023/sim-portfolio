# InstBeta V4 策略三 Stage 1 纯底层 PIT（点时点）底座、`E6` 退出引擎与红队终审官交付报告

**总结论：策略三 Stage 1 全部四大核心产物已交付落盘，`2024/12/31` 物理硬截断核验实现 `max_abs_diff = 0.0`、`nan_mask_mismatches = 0`、`trade_mismatches = 0` 的全量零泄漏通过；全部独立子进程峰值 RSS 稳定在 `497.6 MB` 至 `1544.7 MB`（严格低于 `1.8 GB` 硬件上限，零 Swap）。**

本阶段严格遵守纪律边界，仅预建纯底层 PIT（点时点）数据底座、可复用 `E6` 防卖飞退出引擎与独立九门禁红队终审官，未进行任何策略三参数寻优。零调参朴素基准示例（`250` 日新高叠加多头排列）专门用于验证底座、`E6` 状态机与红队链路可运行，九门禁结果明确呈现“基建与零泄漏全绿（`4/9`，`all_infra_gates_passed = True`）、未经因子筛选的朴素策略表现被诚实阻断（`overall_verdict = BLOCK`）”的双层验收效果。

---

## 一、核心产物清单与单进程峰值 RSS 实测

全部产物位于专属目录 `sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w1_s3_base_and_gatekeeper/`，全流程环境变量强制 `ARROW_DEFAULT_MEMORY_POOL=system OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` 并以 `nice -n 10` 运行，无 `akshare` 或 `yfinance` 导入，全部 SQLite 连接采用 `?mode=ro` 只读模式。

| 产物模块 | 核心输出文件 | 关键规模与数值 | 单进程峰值 RSS | 状态 |
| :--- | :--- | :--- | ---: | :--- |
| 产物 1a：宏观黄金期日频面板 | `s3_macro_golden_panel_2016_2026_pit.parquet` | `2,648` 日 × `1,551` 列（`4.93 MB`），覆盖 `2016/01/04` 至 `2026/11/27` | `497.6 MB` | 已通过 |
| 产物 1b：十年主升趋势宽表 | `s3_base_panel_2016_2026_pit.parquet` | `6,565,930` 行 × `186` 列（`1,548.19 MB`），`5,828` 只含退市与北交所标的 | `1,482.6 MB` | 已通过 |
| 产物 1 底层组装器（Stage 2b） | `s3_sources_stage.py` 与 `s3_social_broker_heat.py` | 估值分片、`FlatAsofStore`、SW2 热度与雪球股吧 `<= 15:00` 流式汇总 | `1,269.4 MB` | 已通过 |
| 产物 2：`E6` 防卖飞退出引擎 | `s3_exit_engine_v4.py` 与 `s3_exit_smoke_summary.json` | 支持 `E6_STAGED_V4` 与 `E0_FIXED_HOLD`，朴素冒烟 `511` 组母交易 / `516` 条腿 | `1,216.2 MB` | 已通过 |
| 产物 3：九门禁红队终审官 | `s3_final_redteam_gatekeeper.py` 与双层审计产物 | `9` 大门禁 + `v4_universal_double_audit.py` 隔离子进程 | `1,219.3 MB` / `1,544.7 MB` | 已通过 |
| 产物 4：`2024/12/31` 硬截断铁证 | `trunc_20241231_proof_s3_w1.json` | `4,737,661` 行 × `184` 列 + `1,551` 宏观列 + `418` 笔交易全部 `0.0` 误差 | `1,367.5 MB` | `PASS_ZERO_LEAKAGE` |

---

## 二、7 条强制 PIT（点时点）数据卫生断言实证

每轮构建 `s3_base_panel_2016_2026_pit.parquet` 均执行 `s3_pit_hygiene.py` 中的代码级断言并落盘至 `s3_base_panel_audit.json`：

1. **复权除法与退市规则**：`a_daily.parquet` 与 `bj_daily.parquet`（含北交所补丁）全部校验 `adj_close = close / qfq_factor`（`689009.SH` 存托凭证早期 `qfq_factor` 为 `NaN` 时 `adj_close` 同为 `NaN` 且 `has_trade = False`），实测最大绝对误差 `div_qfq_max_diff = 0.0`；`a_delisted_daily.parquet` 原始 `qfq_factor != 1.0` 行数为 `0`，随后针对 `123` 只存在送转股退市标的按因果除权事件还原前复权价。
2. **三张表 YTD 差分与重述保留**：`a_three_statements_pit_2015_2026.parquet` 共 `240,332` 行，`is_restated == 1` 的 `209,860` 行全部保留，`NOTICE_DATE <= T`。单季 `_q` 拆分、`TTM`、同比 YoY 与环比 QoQ 均按同股票严格校验历史季度 `notice_int <= 当前 notice_int`，彻底隔绝跨年补发中报或一季报插入导致的时间错位。
3. **业绩预告口径与发布日**：`a_earnings_preannounce_pit_2015_2026.parquet` 强制过滤 `PREDICT_FINANCE == '归属于上市公司股东的净利润'`（`74,954` 行，`NOTICE_DATE <= T`），并与截止公告日可见的 `np_ytd_yoy` 计算同比降速百分点。
4. **公募与 Top50 PM 防错配**：`a_fund_holdings_pit_2015_2026.parquet`（`159,542` 行）与 `top50_pm_holdings_2016_2026_pit.parquet` 叠加 `aux_2015` 共 `206,287` 行，均严格按 `pit_avail_date <= T` 对齐。环比对比限定前十大口径或半年度全持仓序列（`fund_cnt_semi`、`hold_pct_float_semi`）；Top50 机构名录严格滞后一自然年，新面孔标志 `is_fresh_face_pit` 严格基于过去 `4` 季历史最大值构造，并将 `2015` 年持仓标的与全局公募披露日历一并纳入基准索引。
5. **研报覆盖与拥挤度因果门**：`a_broker_reports_5y_pit.parquet`（`101,863` 行，剔除头豹研究院）禁用 `eps_pred_y0/y1/y2` 算跨年增速，严格按 `publish_date <= T-1` 汇总滚动覆盖、首次覆盖、上调计数及全覆盖底池滚动 `250` 日历史 `95` 分位拥挤度。
6. **雪球与股吧 `<= 15:00` 因果切片**：经 `?mode=ro` 读取 `xueqiu_guba_5y_pit.db`，雪球（`123,349` 条，覆盖 `2016/01/04` 至 `2026/11/13`）与股吧（`7,536,304` 条，覆盖 `2020/01/02` 至 `2026/11/12`）均逐条断言 `created_time_str <= T 15:00:00` 与 `pub_time <= T 15:00:00`，按 `15:00` 前落当日、盘后顺延至下一交易日处理并精确标注覆盖区间旗标。
7. **宏观黄金期面板因果剥离**：直接调用 `build_causal_policy_panel` 并在面板层强制剔除 `master_weekly`（`24` 列）、`p2_targets`（`49` 列）与 `p3_targets`（`36` 列）全部 `tgt_*`/`fwd_*` 目标列，输出 `1,551` 列（含 `gw_w8_golden_window`、`gw__rescue_0_20d`、`gw__rescue_21_60d`、`gw__amt250_sweet_30_70`、`dmp_amt_pct_250d`、`rd029__S2_4Gate_DynExit_w` 等核心因果特征）。

---

## 三、十年主升趋势宽表结构与行业映射说明

`s3_base_panel_2016_2026_pit.parquet` 覆盖 `2016/01/04` 至 `2026/11/27` 共 `2,648` 个交易日、`5,828` 只证券，其中流动物料行（`amt20 >= 2.0 亿`）`2,933,488` 行，主升趋势候选行（`is_s3_trend_pool`）`1,083,970` 行。全宽表采用以下准入条件：

* 满足 `amt20 >= 2.0 亿` 或处于前序 `200` 个交易日内任意满足 `amt20 >= 2.0 亿`、`is_non_st`、`days_listed >= 60` 且 `adj_close >= MA60` 种子的因果续存窗内，确保主升阶段中段缩量回踩期间不会断档。
* 全部浮点指标以 `float32` 紧凑落盘（价格核心指标通过高精 `float64` 中间量计算后落盘 `float32`），涵盖四大板块共 `186` 列：
  1. **趋势形态与量价基准**：复权开高低收、涨跌停一字 `unbuyable_open`/`unsellable_open`、`MA5/10/20/30/60/120/250`、`ma20_slope5`/`ma60_slope10`、多头排列旗标、距 `120d/250d` 高低点幅度、洗盘缩量比 `washout_dn_up_amt_ratio`、`turn_shrink_5v20`、`float_mv_yi`/`total_mv_yi`、`peTTM_pit`/`pbMRQ_pit`/`psTTM_pit`（`2026/11/27` 当日估值采用严格因果 `close[T]/close[T-1]` 缩放接续），以及按申万 `2014` 前缀（`2021/07/30` 前 `5,080` 条全覆盖）与申万 `2021` 无缝衔接的 `sw1_name`/`sw2_name`/`is_tmt`。
  2. **宏观政策黄金期**：按交易日对齐 `44` 项核心宏观指标（创业板/沪深300/中证1000 均线趋势、政策救市后 `0` 至 `20` 日与 `21` 至 `60` 日黄金窗、全市场成交额 `250d` 分位与 `30%` 至 `70%` 甜区标志、市场广度 `pct_above_ma20/60`、滞后 `10` 日月度水池与 `rd029` 政策信号）。
  3. **Wave 8 基本面与旧王裂痕**：单季营收与扣非净利同比/环比、扣非占净利比、单季毛利率及变化、负库存剪刀差 `neg_inv_scissors`（`rev_q_yoy - inv_yoy`）、库存与营收背离 `inv_minus_rev_yoy`、存货周转同比变动、费用率压缩 `opex_ratio_q_yoy`/`qoq`、单季与 TTM `CapEx/Rev`、合同负债增速、`OCF/净利`、`peg_pit_g3` 与旧王估值裂痕标志 `w8_old_king_trap_flag`。
  4. **Top50 PM 新面孔与 3 层热度拥挤**：`top50_pm_cnt`/`qoq`/`yoy`、`top50_pm_net_reduce_cnt`（专供 `E6` `>= 11` 家减仓退出）、`is_fresh_face_pit`、公募全市场 `fund_cnt`/`yoy`/`semi`、申万二级行研 `indrep_30d_cnt/p95`、`w03_3layer_heat`（`2021+` 标注可用标志，此前严格为 `NaN`）、个股研报、雪球及股吧 `95` 分位拥挤指标。

---

## 四、`E6` 防卖飞退出引擎实现与零调参冒烟表现

`s3_exit_engine_v4.py` 忠实实现 `s3_exit_rules_v4.json` 状态机，支持单笔追踪 `simulate_e6_trade` 与多槽位组合回测 `run_s3_portfolio_with_e6`，支持在 `E6_STAGED_V4`、`E0_FIXED_HOLD` 及任意退出子腿开关之间自由切换：

1. **严格次日开盘与跌停递延（`DtDefer`）**：全部触发信号在收盘 `T` 判定，次日 `T+1` 开盘执行；若次日开盘跌停无法卖出或停牌缺巴，自动顺延至下一个可卖出开盘日，彻底杜绝一字跌停偷看与虚构成交。
2. **三层核心状态机逻辑**：
   * **初始试错止损层**：持有未曾触发过半仓锁利且此前浮盈 `< +15%` 时，启用 `-12%` 硬止损砍假突破。
   * **高位防卖飞半仓止盈层**：浮盈 `>= +40%` 且命中雪球 `95` 分位拥挤（`E6_TRIM01_XQ_CROWD`）、股吧爆发（`E6_TRIM02_GUBA_EUPH`）、行业研报拥挤（`E6_TRIM03_INDREP_P95`）或破 `MA10` 放量顶背离时，次日开盘先卖半仓 `50%` 锁利。
   * **核心趋势死拿与基本面裂痕退出层**：剩余半仓放宽并守 `MA60` 趋势底线；缩量回踩（`amt < 0.7 * amt20` 且窄幅回撤）开启洗盘免疫盾（`washout_shield`）；触发 Top50 PM 净减仓 `>= 11` 家（`E6_EXIT01_PM_11PLUS_CUT`）、负库存剪刀差裂痕（`E6_EXIT02_INV_SCISSORS`）、预告大幅减速/恶化（`E6_EXIT03_PREANN_DECEL`）、毛利率环比滑坡 `> 2pp`（`E6_EXIT04_GM_CRACK`）、放量破 `MA30`（`E6_EXIT05_HV_BREAK_MA30`）或最大持有 `180` 天安全阀时全仓清仓。

### 零调参基准示例（`250` 日新高 + `MA20 > MA60 > MA120`）冒烟表现对比

| 对照模式 | 母交易 / 腿数 | 胜率 | 均笔收益 | 持有中位数 / 均值 | 年化收益（`30bps`） | Sharpe | 最大回撤 | 期末净值 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `E6_STAGED_V4` | `511` / `516` | `26.03%` | `-1.67%` | `17.0` 日 / `24.42` 日 | `-23.44%` | `-0.492` | `-97.15%` | `0.0604` |
| `E0_FIXED_60D` | `216` / `216` | `38.43%` | `-3.48%` | `60.0` 日 / `60.23` 日 | `-17.64%` | `-0.318` | `-90.34%` | `0.1302` |

`E6` 状态机在冒烟测试中全部核心腿真实触发并正常运转：触发 `5` 笔半仓止盈（`XQ_CROWD: 2`、`INDREP_P95: 2`、`GUBA_EUPH: 1`，余仓较首卖均值差 `-25.19%` 验证锁利有效）、跌停递延 `21` 交易日（涉及 `16` 笔交易）、洗盘免疫盾触发 `2,880` 交易日；最终退出原因覆盖 `E6_EARLY_STOP_12PCT`（`232`）、`E6_TRAIL_MA60_FLOOR`（`126`）、`E6_EXIT05_HV_BREAK_MA30`（`60`）、`E6_EXIT04_GM_CRACK`（`38`）、`E6_EXIT02_INV_SCISSORS`（`26`）、`E6_EXIT03_PREANN_DECEL`（`21`）、`EOD_OPEN`（`5`）、`E6_EXIT01_PM_11PLUS_CUT`（`2`）与 `E6_HORIZON_180D`（`1`）。

---

## 五、九门禁独立红队终审与 `2024/12/31` 硬截断零泄漏铁证

`s3_final_redteam_gatekeeper.py` 集成策略三专属 `9` 大门禁并隔离调用 `shared_audit_engine/v4_universal_double_audit.py`，对朴素冒烟样本端到端审校结果如下：

| 门禁编号与名称 | 门禁性质 | 冒烟实测核心指标 | 门禁裁决 |
| :--- | :--- | :--- | :---: |
| `G1_LIQ_2YI` | 流动性与上市门槛 | `511` 笔入场最小 `amt20 = 2.0573 亿`（中位数 `13.81 亿`），违规 `0` 笔 | `PASS` |
| `G2_KLINE_DIV_QFQ` | K 线除法复权一致性 | `516` 条腿零缺失，最大相对开盘价差 `6e-8`（`< 0.01%`），最大收益差 `0.0018 bps` | `PASS` |
| `G3_AUCTION_WAVE10B` | `09:25` 竞价容量与拆单 | Wave 10B 限额 `P10 = 5.1 万` / 中位 `49.5 万`，高开中位数 `-0.15%`，盘口核验 `8` 笔 | `PASS` |
| `G4_SLIPPAGE_STRESS` | `30 / 50 / 80 bps` 滑点严压 | 年化收益 `-23.44%` / `-24.91%` / `-27.06%`，净超额 `-23.86%` 至 `-27.49%` | `FAIL` |
| `G5_EX_TOP2` | 剔除前二极值大牛稳健性 | 剔除 `300476.SZ` 与 `300718.SZ` 后年化 `-26.63%`，净超额 `-27.05%` | `FAIL` |
| `G6_SECTOR_HHI_ERAS` | 行业集中度与六大主线覆盖 | `SW1 HHI = 0.0528`，`SW2 HHI = 0.0158`，TMT 占比 `27.59%`，`6/6` 主线全覆盖 | `PASS` |
| `G7_CSI300_NET_EXCESS` | 全区间与四熊市净超额 | `10Y` `-23.86%`、`IS16_23` `-28.85%`、`OOS（样本外）24_26` `-6.84%`、`OOS（样本外）25_26` `+15.09%` | `FAIL` |
| `G8_HOLD_AND_SELLFLY` | 持仓周期与卖飞率审计 | 持仓中位数 `17.0` 日（`20` 至 `120` 日占比 `45.79%`），卖后 `20d` 飞 `>=30%` 率 `6.89%` / `60d` `21.44%` | `FAIL` |
| `G9_V4_UNIVERSAL_DOUBLE_AUDIT` | 通用双层审计 + `2024` 截断 | 基建干净（K线差 `0.00113%`，日净值核对最大差 `0.001159`，违规 `0`，截断 `PASS`），策略 `BLOCK` | `BLOCK`（基建 `PASS`） |

`2024/12/31` 物理硬截断双盲验证由独立子进程运行 `run_trunc_20241231_proof.py` 完成：

1. **宏观黄金面板比对**：截断至 `2024/12/31` 的 `2,187` 行 × `1,551` 共有列逐行逐列比对，`max_abs_diff = 0.0`，`nan_mask_mismatches = 0`。
2. **主升趋势宽表比对**：`4,737,661` 行 × `184` 共有列逐分片精确比对，`keys_exact_match = True`，`max_abs_diff = 0.0`，`nan_mask_mismatches = 0`。
3. **`E6` 冒烟交易与日净值比对**：截断前 `418` 笔完整了结腿、`421` 笔开仓序列及 `2024/12/30` 及之前全量日频净值与收益率实现 `trade_mismatches = 0`、`entry_mismatches = 0`、`nav_max_abs_diff = 0.0`、`ret_max_abs_diff = 0.0`（截断最后一日 `2024/12/31` 因测试结束强制 `EOD_OPEN` 平仓扣除交易费带来 `0.000143` 期末清算差）。

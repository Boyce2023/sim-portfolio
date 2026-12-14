# RD068 Wave 0B 工程漏洞修复与零漏算平价门禁验证报告

**总结论**：Wave 0 确诊的 6 项 P0 结构漏洞与 30 处 `P0_FATAL_SILENT_CORRUPTION` 已全部修完并过全套实测门禁。`verify_l53_live_parity.py` 25 个跨年份严格日 100% 对齐，最大分数偏差 `0.000007`，`2024-12-31` 物理截断漂移 `0.000000`，`v3_daily_pipeline.py --eod --no-push` 在 `2026-12-14` 正常绿灯出票 `60/60`，`v3_live_state.json` 持仓账本零改动。

## 一、备份与账本边界核验

- 改前备份目录：`sim-portfolio/backtests_astock/v3_long_term_strategy/_archive/20261214_before_rd068_parity_fix/`，已完整归档 `l41_live_engine.py`、`l46_rules.py`、`l48_attention_rules.py`、`l53_track_guard.py`、`live_auction_scan.py`、`v3_daily_pipeline.py`、`v3_data_feed.py`、`verify_l53_live_parity.py` 共 8 个生产文件。
- 账本保护核验：`sim-portfolio/backtests_astock/v3_long_term_strategy/v3_live_state.json` 保持 `strategy_version="L5.3"`、`slot1.position=null`、`last_s1_signal_date="2026-11-27"`，未改动任何策略超参数或交易规则。
- 工程约束：`OMP_NUM_THREADS=1`、`assert "yfinance" not in sys.modules`、SQLite `?mode=ro` 全部满足。

## 二、6 大结构改造验证明细

| 序号 | 改造模块 | 核心改动 | 实测验证结果 |
|---|---|---|---|
| 1 | `l53_track_guard.py` | 读 `stock_wave_elo_pit_5y.parquet` 过滤 `stock_ml_rank == 1` 并按 `["code6", "d", "snapshot_type"]` 取 `keep="last"`；实盘切换 `ML_LIVE_PQ` 前强制校验 `live_as_of_date == target_date`；实盘 `elo_lag_td > 3` 标 `critical=True` | 全 25 个严格日与 8 个审计日 `miss_mismatches=0`（`2025-09-05`、`2026-11-30` 完全一致）；Fault3 过期注入触发 `RED_SCAN_FAULT` |
| 2 | `l46_rules.py` + `l48_attention_rules.py` | `PB dma20` 改到 `W4A` 与 `L4.8`/`L5.0` 之后执行，扣除项改用未舍入 `np.interp`；保留 `apply_pb_dma20_band` 在 `nonpol_vol1d_veto` 之前统一收敛 | `2024-10-30 300458` 偏差由 `0.004529` 降至 `0.000003`；`2026-05-28 300903` 偏差降至 `0.000002`；`2021-06-25 300077` 召回入池 |
| 3 | `l46_rules.py` `ZSXQ-B6` + 7 文件 30 处 P0 | `_build_zsxq_b6_day_ctx` 按 `as_of_date <= target_date` 过滤，出现 `ov_asof > target_date` 或缺表损坏直接 `critical=True`；清理全 30 处 `P0_FATAL_SILENT_CORRUPTION` 并接入 `RED_SCAN_FAULT` 清空 `pending_buys` 与 `pending_upgrades` | `2026-11-30..12-02` `ZSXQ-B6` 全部 `OK`；Fault1/Fault2 注入均阻断为 `RED_SCAN_FAULT` 且 0 漏算 |
| 4 | `live_auction_scan.py` + `l51_wideband_helper.py` | 取消 `open_px -> cur_px` 回退；`buys[0]` 缺行情报 `red_fault=True` 阻断顺延；`09:25` 甜区过滤与 `A1c` 排序后重检 `check_0925_nonpol_miss2_veto`；买卖两端改用 `Decimal` `ROUND_HALF_UP` 至 `0.01`（`ST` 改前缀匹配） | `2025-09-05` 跳过 `688559` 后 `300757 miss=2` 触发整日 `CASH`；Fault4a/4b/4c 全过 |
| 5 | `v3_daily_pipeline.py` + `live_auction_scan.py` | 接入 `verify_catalog_factor_coverage`，逐项核验 `astock2_strategy_catalog.json` 现役 `60` 项因子与 `20` 项门禁，打印 `[FACTOR_COVERAGE]` 状态行，缺失即强制 `RED_SCAN_FAULT` | `2026-12-14` `--eod` 输出 `verified=60/60 \| missing=0 \| gates=20/20 \| status=GREEN` |
| 6 | `verify_l53_live_parity.py` | 升级为 4 套件强平价门禁：Suite A 25 严格日、Suite B 8 冻结差异审计日、Suite C `2024-12-31` 截断验证、Suite D 4 项故障注入，分期子进程隔离内存 | 全部硬断言通过：`max_sc_diff=0.000007`、`trunc_drift=0.000000`、`Peak RSS=1784.7 MB` |

## 三、30 处 `P0_FATAL_SILENT_CORRUPTION` 清剿统计

依据 `w0_silent_faults_audit.json`，7 个生产文件的 30 处 P0 隐蔽吞错与假绿灯已全部改为显式 `Fail-Closed`：

1. `l41_live_engine.py`（4 处，原行号 `192`、`228`、`1250`、`1251`）：取消 `_load_c300_series` 实盘过期静默前向填充；取消 `_load_strict_policy_ctx` 解析 `LIVE_EVENTS_JSON` 异常吞错；`policy_events` 空值及 `us_chains` 滞后超 5 天均标 `critical=True`。
2. `l46_rules.py`（7 处，原行号 `242`、`267`、`969`、`972`、`977`、`982`、`1472`）：`_query_zsxq_l47_day` 窗口内缺表或读表异常标 `critical=True`；`_build_zsxq_b6_day_ctx` 缺表、读错、空表与未来 `PIT（点时点）` 全部阻断并置 `critical=True`；`_extract_day_b1_candidates` 的 `cninfo_notices` 滞后校验并联动 `RED_SCAN_FAULT`。
3. `l48_attention_rules.py`（6 处，原行号 `80`、`290`、`320`、`341`、`377`、`401`）：`_query_zsxq_day`、`_query_hn_day`、`_load_inst_survey_index`、`_query_inst_survey_day`、`_load_block_trade_index`、`_query_block_trade_day` 取消掩码并返回 `critical=True` 错误状态。
4. `l53_track_guard.py`（4 处，原行号 `24`、`69`、`98`、`109`）：修复 `stock_ml_rank == 1` 去重、实盘 `ML_LIVE_PQ` 时效对齐、`elo_lag_td > 3` 强阻断，并新增 `check_0925_nonpol_miss2_veto` 供 `09:25` 后置重检。
5. `v3_daily_pipeline.py`（4 处，原行号 `790`、`819`、`839`、`841`）：`_maybe_sync_attention_pit` 与 `run_eod` 对 `attention_pit_sync`、`l53_track_guard`、`zsxq_b6_overlay`、`zsxq_l47` 透传 `critical=True`，任一故障时标记 `RED_SCAN_FAULT`、清空买卖挂单并置顶红色飞书告警。
6. `live_auction_scan.py`（2 处，原行号 `50`、`252`）：`_fetch_qt_rich_quotes` 记录失败分片并在 `buys[0]` 缺行情时触发 `red_fault=True` 阻断；`pick_0925_slot` 取消 `open_px` 回退、用 `Decimal` `ROUND_HALF_UP` 算涨跌停并在剔除后重检 `L5.3`。
7. `v3_data_feed.py`（3 处，原行号 `618`、`719`、`727`）：`load_us_baskets_r20` 与 `load_us_chains_s4` 在滞后超 7 天或空表时置 `critical=True`；`_build_live_policy_llm` 缺文件直接置 `critical=True`。

## 四、强平价回归与故障注入结果（`verify_l53_live_parity.py`）

- **Suite A（25 个跨年份严格日）**：`25/25 PASS`，覆盖 `2021-04-28` 至 `2026-11-26`，包含 `6` 次 `L5.3 veto` 命中与 `12` 次 `POL T4` 扣分；`cov_fails=0`、`extra_factors=0`、`miss_mismatches=0`、`max_sc_diff=0.000007`、`0925_Top1` 全数 100% 匹配（含 `2025-09-05` 后置重检转 `CASH` 与 `2024-10-30 300458` 偏差 `0.000003`）。
- **Suite B（8 个旧冻结母盘上游差异日，显式审计不掩盖）**：
  - `2021-06-21` 与 `2021-06-25`（`300077` 召回 `L=1/B=1`）：静态 `local_stock_theme_master` 差异 `10/58 = 0.172414`。
  - `2026-05-28`（`300903` 召回，偏差 `0.000002`）：实时比旧冻结母盘多出 `688766`，源于 `inst_survey_pit_2021_2026` 机构调研增量。
  - `2026-11-25` 与 `2026-11-27`：`miss_streak` 100% 对齐，候选集合一致，`0.129991` 与 `0.180009` 偏差源于上游 `sw2_dd120` 快照更新。
  - `2026-11-30` 至 `2026-12-02`：`ZSXQ-B6` 全绿且 `miss_streak` 100% 对齐，偏差源于上游 `pol_crack_5d` 由冻结态 `3.0` 更新为 `1.0`。
- **Suite C（`2024-12-31` 物理截断防偷看）**：`2024-10-30` 全样本集与 `2024-12-31` 物理截断集完全一致，`truncation_drift = 0.00000000`。
- **Suite D（4 项 `Fail-Closed` 故障注入单测）**：
  1. 缺失核心因子 `table1_flow_chip` 立即返回 `RED_SCAN_FAULT` 且 `missing > 0`。
  2. 注入 `as_of_date="2099-01-01"` 未来 `ZSXQ-B6` 触发 `FUTURE_PIT_BLOCKED` 与 `critical=True`。
  3. 实盘注入 `elo_lag_td > 3` 与过期 `ML_LIVE_PQ` 触发 `critical=True` 并阻断出票。
  4. `09:25` 注入 `open_px == 0` 禁止回退昨收/现价并判停牌；`buys[0]` 缺行情触发 `red_fault=True` 禁止顺延；`Decimal` `ROUND_HALF_UP` 核验 `10.05*1.10=11.06`、`10.03*1.20=12.04`、`STTest=10.55/9.55` 全部通过。

## 五、3 项必跑终测命令实测结果

```text
1) /opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py (exit=0)
Summary: strict_dates=25/25 PASS | cov_fails=0 | extra_factors=0 | miss_mismatches=0 | veto_hits=6 | pol_t4_hits=12 | max_sc_diff=0.000007 | trunc_drift=0.000000 | Peak RSS=1784.7 MB (worker_max=1807.7 MB)
L53_POL_HYB_PARITY_ALL_PASS

2) /opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py --eod --no-push (exit=0)
[FACTOR_COVERAGE] verified=60/60 | missing=0 | gates=20/20 | upstream_dates=t1=2026-12-14,t2=2026-12-14,elo=2026-12-11,ml=2026-12-11,zsxq=2026-12-14,b6=2026-12-14 | status=GREEN
[L5.3 EOD] as_of=2026-12-14 | rss=1480.2MB | slot1(100%)=BUY_POL | passed=22/37 (m1_blk=0,lw_blk=0,m2_veto=0,t4_pen=0) | POL=22/36 US=0/0 SG=0/0 PB=0/0 | news=OK(2026-12-14) | zsxq=SKIP_EOD_MORNING_ONLY
(latest_eod_report.json: status=GREEN, critical_feed_errors=[], pending_buys=22, top1=300394 天孚通信 score=128.070007)

3) /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock2_catalog_ctl.py check (exit=0)
ASTOCK2 CATALOG CHECK PASS: 32 strategies | 5 LIVE_PROD (140 factors, 42 gates) | 9 RETIRED locked | v3_live_state=L5.3 & FROZEN_L53_SPEC=L53_POL_HYB 100% matched.
```

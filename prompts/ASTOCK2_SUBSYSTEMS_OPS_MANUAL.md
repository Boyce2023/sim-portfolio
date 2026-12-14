<!--
Status: ACTIVE
Owner: astock2
Trigger: 维护每日主线Top5、政策底同步、知识星球主题、82赛道主线/Wave Elo或大宗期货定时任务与跨席接口时必读
CodeGate: sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py
Last-Verified: 2026-12-14
-->

# astock2 周边在役子系统标准运维手册（L1）

本手册覆盖 `astock2` 负责、但在长线策略主手册之外独立运行的五大在役子系统（含早期稳定任务与近期新建基础服务），彻底消除「靠脑子记路径、时刻表和依赖」。

## 一、全量 LaunchAgent 节拍与脚本真源总表

| 定时任务 plist | 实际排期（CST） | 入口脚本 | 核心产出与下游消费方 |
|---|---|---|---|
| `~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist` | 周一至周五 `09:25` 与 `15:05` | `sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh` | 写 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json`，由 `L5.3` `mainline_news_helper.py` 只读挂载 |
| `~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist` | 周一至周五 `19:45` | `sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh` | 刷新政策事件与国家队面板 `output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet` 与 `daily_market_panel_v2_latest.parquet`，供 `L5.3` `POL` 分支只读 |
| `~/Library/LaunchAgents/com.claude.astock2-v3-daily-eod.plist` | 周一至周五 `20:30` 与 `08:10` | `sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py` | 跑 `L5.3` 收盘与早盘复扫，刷新 `latest_eod_report.json` 与 `v3_live_state.json`，静默零推或有操作推飞书 |
| `~/Library/LaunchAgents/com.claude.astock2-v3-daily-0925.plist` | 周一至周五 `09:25` | `sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py` | 读取 `latest_eod_report.json` 与 QMT `09:25` 快照，输出竞价 `A1c` 重排与买点甜区提醒 |
| `~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist` | 交易日盘中滚动（09:00起） | `sim-portfolio/scripts/zsxq_l47_daily_refresh.py` | 增量更新知识星球主题覆盖层 `sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet`，供 `L5.3` `ZSXQ_B6` 读取 |
| `~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist` | 每日 `07:55` 与 `16:10` | `scripts/feishu_commodities_slice_hub.py` | 生成大宗商品与期货飞书切片看板（外盘走 `yf`，国内期货走 `akshare`/本地库，严禁 `yfinance` 拉 A 股） |

## 二、五大子系统核心接口与自检规则

1. **每日主线催化与题材 Top5**（`sim-portfolio/backtests_astock2/daily_theme_top5_journal/`）：
   - `run_daily_theme_top5.sh` 在 `09:25` 与 `15:05` 依次调用 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/daily_theme_top5_scanner.py`（扫描当日主线题材 Top5）与 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/build_news_catalyst_json.py`（15:05 槽位汇总），产出 `latest_news_catalyst.json`。
   - 强契约：下游 `mainline_news_helper.py` 仅作只读展示与避雷提示，严禁反向改写 `L5.3` 机械打分；若 `news_date` 落后超 1 交易日会在报告标注 `lag_days`。
2. **政策底与国家队监控**（`sim-portfolio/backtests_astock2/csrc_policy_model/`）：
   - `run_policy_daily_eod_sync.sh` 串行驱动 5 个活跃子脚本：`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py`（国家队监控）、`sim-portfolio/backtests_astock2/csrc_policy_model/auto_policy_news_ingest.py`（政策快讯抓取）、`sim-portfolio/backtests_astock2/csrc_policy_model/policy_polymarket_ingest_v2.py`（政策事件与 `daily_market_panel_v2_latest.parquet` 刷新）、`sim-portfolio/backtests_astock2/csrc_policy_model/policy_polymarket_board.py`（政策看板生成）及 `sim-portfolio/backtests_astock2/china_policy_macro_rd027/run_tool1_waterpool_regime_dashboard.py`（水池宏观状态面板），完成后非阻塞链式触发 `v3_daily_pipeline.py --eod --notify`。
   - 强契约：必须早于 `20:30` 收盘跑分完成（排在 `19:45`），日志路径 `/Users/huaichuaibeimeng/buwen-data/logs/launchd/com.claude.astock2-policy-daily-sync.out`。
3. **知识星球主题与早盘影子**（`sim-portfolio/scripts/zsxq_l47_daily_refresh.py` + `sim-portfolio/backtests_astock/v3_long_term_strategy/v3_zsxq_shadow.py`）：
   - `zsxq_pit_theme_overlay.parquet` 带严格 `as_of` 时间戳；`l46_rules.py` 强制拦截 `ov_asof > target_date` 防未来泄漏。
   - `v3_zsxq_shadow.py` 零权重影子仅在 `08:10` 早盘复扫运行，晚间收盘自动跳过。
4. **全 A 独立 82 赛道主线、Wave Elo 与题材认知库**：
   - 真源目录 `sim-portfolio/data/mainline_master/`：机器字段契约 `sim-portfolio/data/mainline_master/SCHEMA_CONTRACT.json`（锁死 `ticker`/`code6`、`core_tier`/`primary_core_tier` 与 PIT 边界），含 5 年严格 PIT 表 `all_a_mainline_pit_5y.parquet`（严禁覆盖历史行）、现役主表 `all_a_mainline_live_master.parquet` 与 `all_a_mainline_live_master.json`、手覆写表 `buwen_mainline_overrides.json`、以及供 `L5.3` 护栏使用的 `stock_wave_elo_pit_5y.parquet`（落后 `a_daily` 超 3 交易日在 `l53_track_guard.py` 与 `verify_astock_rd_gate.py --check-wave-elo` 触发黄灯预警）。
   - 命令行真源：`sim-portfolio/scripts/mainline_master_ops.py`（查主线/赛道/覆写）与 `sim-portfolio/scripts/stock_subsector_kb_ops.py`（只读秒查 `sim-portfolio/data/stock_subsector_kb.json`）。
   - `L5.3` 护栏契约（`sim-portfolio/backtests_astock/v3_long_term_strategy/l53_track_guard.py`）：历史回测对账日期（`<= 2026-12-11`）强制只读 `all_a_mainline_pit_5y.parquet`，实盘（`>= 2026-12-14`）叠加 `all_a_mainline_live_master.parquet`；全市场成交额实时从当日行情矩阵汇总，不因静态表滞后失效。
   - 买家基因与风格雷达（只读研究参考，不直接替 `L5.3` 下单）：`sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214/track_buyer_dna_pit_5y.parquet` 与 `market_style_radar_pit_5y.parquet`（使用 `sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet` 半年度流通盘占比 `hold_pct_float`，禁止仅看基金家数）。
5. **大宗期货与短线协作工具**：
   - 大宗期货研究档案归于 `sim-portfolio/backtests_astock2/commodities_leadlag_10y_20261123/` 与 `sim-portfolio/backtests_astock2/extreme_commodities_3ring_20261125/`；飞书切片由 `scripts/feishu_commodities_slice_hub.py` 驱动。
   - 协助短线的只读出题与评分脚本（不改短线主引擎）：`sim-portfolio/backtests_astock2/live_daily_question_builder.py`、`sim-portfolio/backtests_astock2/score_3to4_v31_card.py`、`sim-portfolio/scripts/rd_master_trading_data_sync.py`、`sim-portfolio/scripts/sync_attention_factors_pit.py`。

## 三、32G 内存与飞书资产防误操作红线

1. 重度回测（预计内存 `> 6GB`）必须套用 `infra/heavy_backtest_lock.py --label <名> --log /tmp/<名>.log -- <命令>` 排队单跑，读大 parquet 一律显式传 `columns=[...]`，单线程环境变量 `OMP_NUM_THREADS=1` 与 `ARROW_DEFAULT_MEMORY_POOL=system`。
2. 飞书长线知识库唯一清单为 `sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json`（总表索引在 `sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`）；修改文档遵循局部精准更新，禁止无故清库。

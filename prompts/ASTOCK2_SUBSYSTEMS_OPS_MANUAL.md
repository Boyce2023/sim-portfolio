<!--
Status: ACTIVE
Owner: astock2
Trigger: 维护每日主线Top5、政策底同步、知识星球主题、82赛道主线/Wave Elo、机器总账或大宗期货定时任务时必读
CodeGate: sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l54_live_parity.py
Last-Verified: 2026-12-15
-->

# astock2 周边在役子系统标准运维手册（L1）

本手册覆盖 `astock2` 负责、但在长线策略主手册之外独立运行的在役子系统与总账/波段运维工具，彻底消除「靠脑子记路径、时刻表和依赖」。

## 一、全量 LaunchAgent 节拍与脚本真源总表

| 定时任务 plist | 实际排期（CST） | 入口脚本 | 核心产出与下游消费方 |
|---|---|---|---|
| `~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist` | 周一至周五 `09:25` 与 `15:05` | `sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh` | 写 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json`，由 `L5.4` `mainline_news_helper.py` 只读挂载 |
| `~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist` | 周一至周五 `19:45` | `sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh` | 刷新政策事件与国家队面板 `output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet` 与 `daily_market_panel_v2_latest.parquet`，供 `L5.4` `POL` 分支只读 |
| `~/Library/LaunchAgents/com.claude.astock2-v3-daily-eod.plist` | 周一至周五 `20:30` 与 `08:10` | `sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py` | 跑 `L5.4`（含 `l54_polpure_filler` 与因果让路）收盘与早盘复扫，刷新 `latest_eod_report.json` 与 `v3_live_state.json` |
| `~/Library/LaunchAgents/com.claude.astock2-v3-daily-0925.plist` | 周一至周五 `09:25` | `sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py` | 读取 `latest_eod_report.json` 与 QMT `09:25` 快照，输出竞价 `A1c` 重排、买点甜区与让路换仓指令 |
| `~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist` | 交易日盘中滚动（09:00起） | `sim-portfolio/scripts/zsxq_l47_daily_refresh.py` | 增量更新知识星球主题覆盖层 `sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet`，供 `L5.4` `ZSXQ_B6` 读取 |
| `~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist` | 每日 `07:55` 与 `16:10` | `scripts/feishu_commodities_slice_hub.py` | 生成大宗商品与期货飞书切片看板（外盘走 `yf`，国内期货走 `akshare`/本地库，严禁 `yfinance` 拉 A 股） |

## 二、核心子系统接口、机器总账与自检规则

1. **每日主线催化与题材 Top5**（`sim-portfolio/backtests_astock2/daily_theme_top5_journal/`）：
   - `run_daily_theme_top5.sh` 在 `09:25` 与 `15:05` 依次调用 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/daily_theme_top5_scanner.py`（扫描当日主线题材 Top5）与 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/build_news_catalyst_json.py`（15:05 槽位汇总），产出 `latest_news_catalyst.json`。
   - 强契约：下游 `mainline_news_helper.py` 仅作只读展示与避雷提示，严禁反向改写 `L5.4` 机械打分；若 `news_date` 落后超 1 交易日会在报告标注 `lag_days`。
2. **政策底监控、语义去重与政策分布报警（`policy_calibration_guard`）**（`sim-portfolio/backtests_astock2/csrc_policy_model/`）：
   - `run_policy_daily_eod_sync.sh` 串行驱动 5 个活跃子脚本：`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py`、`auto_policy_news_ingest.py`、`policy_polymarket_ingest_v2.py`、`policy_polymarket_board.py` 及 `sim-portfolio/backtests_astock2/china_policy_macro_rd027/run_tool1_waterpool_regime_dashboard.py`，完成后非阻塞链式触发 `v3_daily_pipeline.py --eod --notify`。
   - 去重口径：`sim-portfolio/backtests_astock2/csrc_policy_model/auto_policy_news_ingest.py` 内置 `_semantic_dedup_key` 语义去重与 `reclean_live_store`（政治局/国常会/交易所重点监控按 ISO 周同权威级归并，央行/证监会同日归并，盘后 `>=15:00` 严格顺延下一交易日，防止同事件多渠道刷屏把政策冲击分虚高）。
   - 分布报警：`v3_daily_pipeline.py` 内置 `policy_calibration_guard` 实时核对政策面板 `rescue_10d`（历史 P99 阈值 `16.5`）与 `liq_5d`（历史 P99 阈值 `10.5`），任一越界即输出 `WARN_POLICY_DRIFT` 报警提示核查去重与事件口径。
   - 强契约：必须早于 `20:30` 收盘跑分完成（排在 `19:45`），日志路径 `/Users/huaichuaibeimeng/buwen-data/logs/launchd/com.claude.astock2-policy-daily-sync.out`。
3. **知识星球主题与早盘影子**（`sim-portfolio/scripts/zsxq_l47_daily_refresh.py` + `sim-portfolio/backtests_astock/v3_long_term_strategy/v3_zsxq_shadow.py`）：
   - `zsxq_pit_theme_overlay.parquet` 带严格 `as_of` 时间戳；`l46_rules.py` 强制拦截 `ov_asof > target_date` 防未来泄漏。
   - `v3_zsxq_shadow.py` 零权重影子仅在 `08:10` 早盘复扫运行，晚间收盘自动跳过。
4. **全 A 独立 82 赛道主线、Wave Elo 与题材认知库**：
   - 真源目录 `sim-portfolio/data/mainline_master/`：机器字段契约 `sim-portfolio/data/mainline_master/SCHEMA_CONTRACT.json`（锁死 `ticker`/`code6`、`core_tier`/`primary_core_tier` 与 PIT 边界），含 5 年严格 PIT 表 `all_a_mainline_pit_5y.parquet`（严禁覆盖历史行）、现役主表 `all_a_mainline_live_master.parquet` 与 `all_a_mainline_live_master.json`、手覆写表 `buwen_mainline_overrides.json`、以及供 `L5.3` 护栏使用的 `stock_wave_elo_pit_5y.parquet`（落后 `a_daily` 超 3 交易日在 `l53_track_guard.py` 与 `verify_astock_rd_gate.py --check-wave-elo` 触发黄灯预警）。
   - 命令行真源：`sim-portfolio/scripts/mainline_master_ops.py`（查主线/赛道/覆写）与 `sim-portfolio/scripts/stock_subsector_kb_ops.py`（只读秒查 `sim-portfolio/data/stock_subsector_kb.json`）。
   - `L5.4` 护栏契约（`sim-portfolio/backtests_astock/v3_long_term_strategy/l53_track_guard.py`）：历史回测对账日期（`<= 2026-12-11`）强制只读 `all_a_mainline_pit_5y.parquet`，实盘（`>= 2026-12-14`）叠加 `all_a_mainline_live_master.parquet`；全市场成交额实时从当日行情矩阵汇总。
   - 零重合主升浪与龙一龙二计算（`sim-portfolio/scripts/sector_playbook_calc.py`）：`detect_rd064_waves` 从近 `10` 天（`lookback=10`）板块与超额共振低点起涨（涨幅达 `9%` 且相对全市场超额达 `4%` 确认成浪，实盘主表按 `9%/3.5%`、不足 3 波降级 `6%/2%`），当从波段高点回撤达 `6.8%`（`close_dd=-0.068`）或连续 `10` 个交易日不创新高（`stale_days=10`）时判定波段结束，严格强断言相邻波次零重合（`next.start_date >= prev.confirm_end`），并在每个细分池强制置顶标出最新一波龙 1 和龙 2（`rk_1 <= 2`，标注 `最新波龙1` / `最新波龙2`）。
   - 买家基因与风格雷达（只读研究参考，不直接替 `L5.4` 下单）：`sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214/track_buyer_dna_pit_5y.parquet` 与 `market_style_radar_pit_5y.parquet`（使用 `sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet` 半年度流通盘占比 `hold_pct_float`，禁止仅看基金家数）。
5. **策略机器总账 CLI**（`sim-portfolio/data/astock2_strategy_catalog.json` + `sim-portfolio/scripts/astock2_catalog_ctl.py`）：
   - 唯一机器总账记录全部 33 条策略（6 条 `LIVE_PROD` 含 `155` 项因子与 `45` 项门禁配置、去重后对应运行时 `[FACTOR_COVERAGE]` `73/73` 与 `23/23`、10 条永久退役锁定 `RETIRED`、其余研发候选与只读雷达）。
   - 三个常用命令：`astock2_catalog_ctl.py status`（按层列出全部分支与优先级）、`astock2_catalog_ctl.py factors [id]`（查看现役必填因子与阈值）、`astock2_catalog_ctl.py check`（校验 `v3_live_state.json`、`FROZEN_L54_SPEC`、`LIVE_PROD` 集合与退役锁，任何脚本改动或升级后必跑且须 `exit=0`）。
6. **大宗期货与短线协作工具**：
   - 大宗期货研究档案归于 `sim-portfolio/backtests_astock2/commodities_leadlag_10y_20261123/` 与 `sim-portfolio/backtests_astock2/extreme_commodities_3ring_20261125/`；飞书切片由 `scripts/feishu_commodities_slice_hub.py` 驱动。
   - 协助短线的只读出题与评分脚本（不改短线主引擎）：`sim-portfolio/backtests_astock2/live_daily_question_builder.py`、`sim-portfolio/backtests_astock2/score_3to4_v31_card.py`、`sim-portfolio/scripts/rd_master_trading_data_sync.py`、`sim-portfolio/scripts/sync_attention_factors_pit.py`。

## 三、32G 内存与飞书资产防误操作红线

1. 重度回测（预计内存 `> 6GB`）必须套用 `infra/heavy_backtest_lock.py --label <名> --log /tmp/<名>.log -- <命令>` 排队单跑，读大 parquet 一律显式传 `columns=[...]`，单线程环境变量 `OMP_NUM_THREADS=1` 与 `ARROW_DEFAULT_MEMORY_POOL=system`。
2. 飞书长线知识库唯一清单为 `sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json`（总表索引在 `sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`）；修改文档遵循局部精准更新，禁止无故清库。

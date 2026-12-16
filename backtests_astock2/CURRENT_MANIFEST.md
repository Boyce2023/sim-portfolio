<!--
Status: ACTIVE
Owner: astock2
Trigger: 进入 astock2 221细池赛道前视镜生产运维、盘后定时推送、政策底、主线催化或大宗期货任务时必读
CodeGate: sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.py --slot eod --dry-run
Last-Verified: 2026-12-16
-->

# astock2 唯一真源清单（221 细池纯赛道前视镜 + 研发基建）
1. 定位：按 2026-12-15 Buwen 新宪法，专职 A 股 `32 行业 / 221 细分核心池` 每日盘后纯赛道前视镜分析与飞书推送（严格只做近 2 年 2025 至 2026 验证、零个股推荐、零线性公式、科技/非科技独立双表+全市场快讯研报游资三路非偏科数据源），兼管政策底、每日板块前 5 与大宗期货。原 `L5.4` 个股选股定时推送已退役归档。
2. 现行赛道前视镜生产代码：`sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.py`、`l3_packet_builder.py`、`rd074_sources.py`、`prompt_and_parser.py`、`history_ledger.py`、`run_daily_l3_track_analyst.sh`；运行状态与归档：`latest_l3_track_state.json`、`daily_picks_ledger.jsonl`、`archive/`；零估值行情探针与实盘纠偏样本本：`sim-portfolio/backtests_astock2/tools/astock_tape_probe.py`、`sim-portfolio/backtests_astock2/buwen_astock_decision_cases.md`；底层 221 细池真源：`sim-portfolio/data/mainline_master/l3_core_pools_latest.json`。
3. 历史退役个股策略档案（只读保留待命、定时已停）：`sim-portfolio/backtests_astock/v3_long_term_strategy/`（原 `L5.4` 定时任务 `com.claude.astock2-v3-daily-eod` 与 `com.claude.astock2-v3-daily-0925` 已卸载并移入 `~/Library/LaunchAgents/_disabled_20261215_l54_stockpick/`）。
4. 终审全量回测档案（近 2 年 472/472 日、有知识星球 433 交易日 100% 全量、纯 T+1 开盘）：`sim-portfolio/backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/rd076_full_2y_report.md`（主验收报告，含 3 档拆报与连榜实测）；历史抽样探索目录：`rd074_dual_table_allnews_20261215/`、`rd073_allsector_221_ai_track_20261215/`、`rd072_final221_ai_track_analyst_20261215/`（仅留档，严禁作全量口径）。
5. 现役定时任务：`~/Library/LaunchAgents/com.claude.astock2-l3-track-analyst.plist`（工作日 21:20 盘后初版 + 09:10 盘前定稿，含隔夜星球/快讯/淘股吧）、`~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist`（09:27/15:05）、`~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist`（19:45）、`~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist`（含 08:58 盘前 + 盘中/盘后高频无配额）、`~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist`（07:55/16:10）。
7. 研发裁判与因子库：`sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_referee_ext.py`、`sim-portfolio/l51_factor_lab/run_l51_factor_audit.py`、`sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl`、`sim-portfolio/backtests_shared_ledger.md`。
8. 82 赛道主线与波段：`sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet`、`sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet`、`sim-portfolio/data/mainline_master/stock_wave_elo_pit_5y.parquet`、`sim-portfolio/data/mainline_master/buwen_mainline_overrides.json`、`sim-portfolio/scripts/mainline_master_ops.py`、`sim-portfolio/scripts/sector_playbook_calc.py`。
9. 每日主线催化与政策：`sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh`、`sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json`、`sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh`、`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py`。
10. 题材认知与知识星球：`sim-portfolio/scripts/stock_subsector_kb_ops.py`、`sim-portfolio/data/stock_subsector_kb.json`、`sim-portfolio/scripts/zsxq_l47_daily_refresh.py`、`sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet`。
11. 大宗期货与出题协作：`scripts/feishu_commodities_slice_hub.py`、`sim-portfolio/backtests_astock2/live_daily_question_builder.py`、`sim-portfolio/backtests_astock2/score_3to4_v31_card.py`、`sim-portfolio/scripts/rd_master_trading_data_sync.py`、`sim-portfolio/scripts/sync_attention_factors_pit.py`。
12. 只读公共底表：`sim-portfolio/data/cn_hk_price_db/a_daily.parquet`、`sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet`、`sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet`、`sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet`、`sim-portfolio/data/all_strategies_5m_complete_pit.parquet`、`sim-portfolio/data/wave2_astock2_5m_pit.parquet`、`sim-portfolio/data/astock_community_5y_pit.db`。
13. 飞书与能力路由：`sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json`、`sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`、`docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`、`infra/heavy_backtest_lock.py`。

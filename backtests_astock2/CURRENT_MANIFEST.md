<!--
Status: ACTIVE
Owner: astock2
Trigger: 进入 astock2 长线研发、L5.4 生产运维、大宗期货、82赛道主线或每日主线催化任务时必读
CodeGate: sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l54_live_parity.py
Last-Verified: 2026-12-15
-->

# astock2 唯一真源清单（L5.4 长线与研发基建）
1. 定位：负责 A 股 `L5.4`（`L54_POL_HYB_POLPURE_15D`）单仓 100% 长线策略（与 `astock` 短线及 `us` 美股彻底隔离），兼管政策底、82 赛道主线与 Wave Elo、每日主线催化、知识星球主题与大宗期货。
2. 现行 L1 手册：`sim-portfolio/prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md`、`sim-portfolio/prompts/ASTOCK_LONG_TERM_NEW_FACTOR_SOP.md`、`sim-portfolio/prompts/ASTOCK2_SUBSYSTEMS_OPS_MANUAL.md`；短线共用 `sim-portfolio/prompts/ASTOCK_NEW_FACTOR_SOP.md`；冷参考 `sim-portfolio/prompts/ASTOCK_ATOMIC_DECOMPOSITION_REBUILD_MANUAL.md`。
3. `L5.4` 生产代码：`sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py`、`l46_rules.py`、`l48_attention_rules.py`、`l53_track_guard.py`、`l54_polpure_filler.py`、`refresh_mainline_wave_elo_daily.py`、`_atomic_io.py`、`mainline_news_helper.py`、`v3_daily_pipeline.py`、`live_auction_scan.py`。
4. 状态、总账与门禁：`sim-portfolio/backtests_astock/v3_long_term_strategy/v3_live_state.json`、`sim-portfolio/backtests_astock/v3_long_term_strategy/latest_eod_report.json`、`sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l54_live_parity.py`、`sim-portfolio/data/astock2_strategy_catalog.json`、`sim-portfolio/scripts/astock2_catalog_ctl.py`。
5. 终审档案：`sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/RD068_GRAND_MARATHON_AND_PARITY_FINAL_REPORT.md`、`sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/l54_upgrade_verification.md`。
6. 定时任务：`~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist`（09:27/15:05）、`~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist`（19:45）、`~/Library/LaunchAgents/com.claude.astock2-v3-daily-eod.plist`（21:40/08:40）、`~/Library/LaunchAgents/com.claude.astock2-v3-daily-0925.plist`（09:25）、`~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist`（6次/日）、`~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist`（07:55/16:10）。
7. 研发裁判与因子库：`sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_referee_ext.py`、`sim-portfolio/l51_factor_lab/run_l51_factor_audit.py`、`sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl`、`sim-portfolio/backtests_shared_ledger.md`。
8. 82 赛道主线与波段：`sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet`、`sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet`、`sim-portfolio/data/mainline_master/stock_wave_elo_pit_5y.parquet`、`sim-portfolio/data/mainline_master/buwen_mainline_overrides.json`、`sim-portfolio/scripts/mainline_master_ops.py`、`sim-portfolio/scripts/sector_playbook_calc.py`。
9. 每日主线催化与政策：`sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh`、`sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json`、`sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh`、`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py`。
10. 题材认知与知识星球：`sim-portfolio/scripts/stock_subsector_kb_ops.py`、`sim-portfolio/data/stock_subsector_kb.json`、`sim-portfolio/scripts/zsxq_l47_daily_refresh.py`、`sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet`。
11. 大宗期货与出题协作：`scripts/feishu_commodities_slice_hub.py`、`sim-portfolio/backtests_astock2/live_daily_question_builder.py`、`sim-portfolio/backtests_astock2/score_3to4_v31_card.py`、`sim-portfolio/scripts/rd_master_trading_data_sync.py`、`sim-portfolio/scripts/sync_attention_factors_pit.py`。
12. 只读公共底表：`sim-portfolio/data/cn_hk_price_db/a_daily.parquet`、`sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet`、`sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet`、`sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet`、`sim-portfolio/data/all_strategies_5m_complete_pit.parquet`、`sim-portfolio/data/wave2_astock2_5m_pit.parquet`、`sim-portfolio/data/astock_community_5y_pit.db`。
13. 飞书与能力路由：`sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json`、`sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`、`docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`、`infra/heavy_backtest_lock.py`。

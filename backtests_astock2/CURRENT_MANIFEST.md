<!--
Status: ACTIVE
Owner: astock2
Trigger: 进入 astock2 长线研发、L5.3 生产运维、大宗期货、82赛道主线或每日主线催化任务时必读
CodeGate: sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py
Last-Verified: 2026-12-14
-->

# astock2 唯一真源清单（L5.3 长线与研发基建）
1. 定位：负责 A 股 `L5.3`（`L53_POL_HYB`）单仓 100% 长线策略（与 `astock` 短线及 `us` 美股彻底隔离），兼管政策底、82 赛道主线与 Wave Elo、每日主线催化、知识星球主题与大宗期货。
2. 现行 L1 手册：`sim-portfolio/prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md`、`sim-portfolio/prompts/ASTOCK_LONG_TERM_NEW_FACTOR_SOP.md`、`sim-portfolio/prompts/ASTOCK2_SUBSYSTEMS_OPS_MANUAL.md`；短线共用 `sim-portfolio/prompts/ASTOCK_NEW_FACTOR_SOP.md`；冷参考 `sim-portfolio/prompts/ASTOCK_ATOMIC_DECOMPOSITION_REBUILD_MANUAL.md`。
3. `L5.3` 生产代码：`sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py`、`sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py`、`sim-portfolio/backtests_astock/v3_long_term_strategy/l48_attention_rules.py`、`sim-portfolio/backtests_astock/v3_long_term_strategy/l53_track_guard.py`、`sim-portfolio/backtests_astock/v3_long_term_strategy/mainline_news_helper.py`、`sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py`、`sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py`。
4. 状态与门禁：`sim-portfolio/backtests_astock/v3_long_term_strategy/v3_live_state.json`、`sim-portfolio/backtests_astock/v3_long_term_strategy/latest_eod_report.json`、`sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py`（实盘误差 `<1e-4`）。
5. 定时任务：`~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist`（15:05）、`~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist`（19:45）、`~/Library/LaunchAgents/com.claude.astock2-v3-daily-eod.plist`（20:30 与 08:10）、`~/Library/LaunchAgents/com.claude.astock2-v3-daily-0925.plist`（09:25）、`~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist`、`~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist`（07:55 与 16:10）。
6. 研发裁判与因子库：`sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_referee_ext.py`、`sim-portfolio/l51_factor_lab/run_l51_factor_audit.py`、`sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl`、`sim-portfolio/backtests_shared_ledger.md`。
7. 82 赛道主线与 Wave Elo：`sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet`、`sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet`、`sim-portfolio/data/mainline_master/all_a_mainline_live_master.json`、`sim-portfolio/data/mainline_master/stock_wave_elo_pit_5y.parquet`、`sim-portfolio/data/mainline_master/buwen_mainline_overrides.json`、`sim-portfolio/scripts/mainline_master_ops.py`。
8. 每日主线催化与政策：`sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh`、`sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json`、`sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh`、`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py`。
9. 题材认知与知识星球：`sim-portfolio/scripts/stock_subsector_kb_ops.py`、`sim-portfolio/data/stock_subsector_kb.json`、`sim-portfolio/scripts/zsxq_l47_daily_refresh.py`、`sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet`。
10. 大宗期货与出题协作：`scripts/feishu_commodities_slice_hub.py`、`sim-portfolio/backtests_astock2/live_daily_question_builder.py`、`sim-portfolio/backtests_astock2/score_3to4_v31_card.py`、`sim-portfolio/scripts/rd_master_trading_data_sync.py`、`sim-portfolio/scripts/sync_attention_factors_pit.py`。
11. 只读公共底表：`sim-portfolio/data/cn_hk_price_db/a_daily.parquet`、`sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet`、`sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet`、`sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet`、`sim-portfolio/data/astock_community_5y_pit.db`（SQLite 均 `?mode=ro`）。
12. 飞书与能力路由：`sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json`、`sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`、`docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`、`infra/heavy_backtest_lock.py`。

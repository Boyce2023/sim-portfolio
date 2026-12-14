<!--
Status: ACTIVE
Owner: astock2
Trigger: 进入 astock2 长线研发、L5.2 生产运维、大宗期货或每日主线催化任务时必读
CodeGate: sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l52_live_parity.py
Last-Verified: 2026-12-14
-->

# astock2 唯一真源清单（L5.2 长线与研发基建）
1. 定位：负责 A 股 `L5.2`（`L52_CORE_CLEAN`）单仓 100% 长线策略（与短线机械账、美股慢账彻底分开），兼管政策底、大宗期货、每日主线催化与题材细分子板块认知库。
2. 现行主手册：`sim-portfolio/prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md` 与 `sim-portfolio/prompts/ASTOCK_LONG_TERM_NEW_FACTOR_SOP.md`（工具库 `sim-portfolio/l51_factor_lab/`）；短线新因子共用 `sim-portfolio/prompts/ASTOCK_NEW_FACTOR_SOP.md` 与 `sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl`；原子方法论冷参考 `sim-portfolio/prompts/ASTOCK_ATOMIC_DECOMPOSITION_REBUILD_MANUAL.md`。
3. `L5.2` 生产目录：`sim-portfolio/backtests_astock/v3_long_term_strategy/`（四分支 `POL`/`US`/`SG`/`PB`，无 `ROT`，含 `POL` 孤苗 `n>=2`、非 `POL` 首爆量观望、`PB` 20日线 `[-3%,+8%]` 单区间 15 分与 `PIT（点时点）` 注意力规则）。
4. 生产脚本与状态：`sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py`、`l46_rules.py`、`l48_attention_rules.py`、`mainline_news_helper.py`、`v3_daily_pipeline.py`、`live_auction_scan.py`、`v3_live_state.json`、`latest_eod_report.json`。
5. 一致性门禁与归档：`sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l52_live_parity.py`（实盘与回测误差 `<1e-4`）；切换前 `L5.1` 备份在 `_archive/20261211_l51_before_l52/`。
6. 长线研发与裁判：`sim-portfolio/backtests_astock2/l50_ground_up_20261209/`（核心裁判 `l50_referee_ext.py`、`l50_data_gate.py`、`l50_px_builder.py`、`l50_feature_builders.py`）。
7. 每日主线催化：`sim-portfolio/backtests_astock2/daily_theme_top5_journal/build_news_catalyst_json.py` 产出 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json`（由 `sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh` 每日 15:05 驱动，已挂入 `L5.2` 报告）。
8. 长线定时任务：`~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist`（19:45）、`~/Library/LaunchAgents/com.claude.astock2-v3-daily-eod.plist`（20:30 与 08:05）、`~/Library/LaunchAgents/com.claude.astock2-v3-daily-0925.plist`（09:25）、`~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist`（15:05）。
9. 政策与大宗目录：`sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh`、`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py`，大宗研究在 `commodities_leadlag_10y_20261123/` 与 `extreme_commodities_3ring_20261125/`。
10. 出题与短线协作：`sim-portfolio/backtests_astock2/live_daily_question_builder.py`、`ths_watchlist_sync.py`、`build_v18_trainer_data.py`、`build_3to4_trainers.py`；三进四评分卡片 `sim-portfolio/backtests_astock2/score_3to4_v31_card.py`（对齐 `sim-portfolio/scripts/live_3to4_v40_engine.py`）。
11. 只读公共底表：`sim-portfolio/data/all_strategies_5m_complete_pit.parquet`、`sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet`、`sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet`、`sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl`、`sim-portfolio/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db`、`sim-portfolio/backtest/2026-08-24-daban/notices.db`、`sim-portfolio/data/astock_community_5y_pit.db`（现役实时社区库；冻结历史归档 `xueqiu_guba_5y_pit.db` 仅 `<=2026-11-13` 历史窗只读，SQLite 均强制 `?mode=ro`）。
12. 盘前盘后同步：`sim-portfolio/scripts/rd_master_trading_data_sync.py` 与 `sim-portfolio/scripts/sync_attention_factors_pit.py`。
13. 课题账本与飞书保护：`sim-portfolio/backtests_shared_ledger.md`、`sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`（旧版文件归入 `_archive/`）。
14. 题材细分子板块只读入口与平台能力路由：`sim-portfolio/scripts/stock_subsector_kb_ops.py lookup <code6[,code6...]> [--oneline|--full]`（零锁只读秒查 `sim-portfolio/data/stock_subsector_kb.json`，800 票含 626 票知识星球核验，供 `astock` 等全席直调）；本地知识星球/专家录音走 `infra/google_ai/transcribe_audio.py --input <file> --translate-zh`（2026-12-14 已实测跑通，严禁上传受限访谈）；批量因子与赛道扇出优先用 `run_workflow`，展示优先 `generative_ui`（详查 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`）。
15. 全 A 独立主线归类与 5 年 PIT 三维排位大表（2026-12-14 5/5 红队验收全绿）：真源目录 `sim-portfolio/data/mainline_master/`（`all_a_mainline_pit_5y.parquet` 38.2 万行/5,449 股含 218 退市、`all_a_mainline_live_master.parquet/.json` 5,231 股、`stock_track_3d_corr_pit.parquet` 178 万行、`track_track_3d_corr_pit.parquet` 33.6 万行、`mainline_wave_regime_pit.parquet`、`buwen_mainline_overrides.json`），秒查与热更 CLI `sim-portfolio/scripts/mainline_master_ops.py`（`stock/mainline/pit/regime/corr/override/stats`），完整构建与红队报告归档于 `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/`。

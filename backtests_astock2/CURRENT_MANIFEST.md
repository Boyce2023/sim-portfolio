# astock2 现行唯一真源清单（CURRENT MANIFEST · 2026/12/09 同步）
* **核心定位**：A 股 `L5.0` 长线策略唯一主责（100% 与短线 `V23.0` 及美股慢账隔离）+ 成熟回测/政策底/大宗期货/每日主线新闻催化基建；日常巡检与运维由 `astock3` 协防。
* **L5.0 长线生产唯一真源**：`../backtests_astock/v3_long_term_strategy/`（`L5_CORE_CLEAN` 单仓 100%，含 `l41_live_engine.py`、`l46_rules.py`、`l48_attention_rules.py`、`mainline_news_helper.py`、`v3_daily_pipeline.py`、`live_auction_scan.py`、`verify_l50_live_parity.py`、`v3_live_state.json`；切换前 `L4.8` 备份归档于 `_archive/20261209_l48_before_l50/`；全套研发归档于 `l50_ground_up_20261209/`）。
* **每日主线与新闻催化真源**：`daily_theme_top5_journal/build_news_catalyst_json.py` 产出 `latest_news_catalyst.json`（由 `run_daily_theme_top5.sh` 15:05 驱动，已自动挂载到 `L5.0` 盘后与 09:25 报告）。
* **长线标准总开发书**：`../prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md`（12+1 路数据源、7 大脚本契约、Phase 0 至 9 流水线与 10 项上线门禁）。
* **三个长线 LaunchAgents**：`com.claude.astock2-policy-daily-sync.plist`（19:45 政策同步链式触发 EOD）、`com.claude.astock2-v3-daily-eod.plist`（20:30 收盘 + 08:35 早盘含 ZSXQ+）、`com.claude.astock2-v3-daily-0925.plist`（09:25 竞价实扫）。
* **每日自动出题与三大刷题机**：`live_daily_question_builder.py`（配 `ths_watchlist_sync.py` 扫同花顺置顶，产出 `今日题.html`；本地优先 K 线防超时）、`build_v18_trainer_data.py`、`build_3to4_trainers.py` 产出 `最新交付题库/`。
* **监管政策 26 年底座（RD010 / RD026 / RD027）**：`csrc_policy_model/`（`run_policy_daily_eod_sync.sh` + `csrc_national_team_monitor.py`）+ `output/csrc_policy_100factors_20261114/` + `output/china_policy_macro_rd027_20261125/`。
* **大宗商品与股期联动研究（RD021 / RD028）**：`commodities_leadlag_10y_20261123/`、`extreme_commodities_3ring_20261125/`（飞书大宗底座 `scripts/feishu_commodities_slice_hub.py` 归 `main`）。
* **短线协作与已移交生产底座**：`score_3to4_v31_card.py`（对齐 `../scripts/live_3to4_v40_engine.py`）；四进五（RD048 Pos5）与超跌撬板（V2.1）均已并入短线 `V23.0` 实盘归 `astock` 统管。
* **五大 PIT 只读库唯一真源（SQLite 强制 `?mode=ro`）**：`../data/all_strategies_5m_complete_pit.parquet`（全 5 年 5m 唯一真源；旧 `data_5y/firstboard_5m_5y_pit.db` 止于 2023/08 仅留档）、`data_5y/cninfo_ir_qa_5y_pit.db`、`../backtest/2026-08-24-daban/notices.db`、`../data/xueqiu_guba_5y_pit.db`、`../data/kpl_plates_2018_2026_merged.jsonl`。
* **盘后盘前增量管线**：`../scripts/rd_master_trading_data_sync.py`（由 `com.claude.1to2-premarket-sync.plist` 在 18:25 / 21:30 / 09:00 / 09:12 驱动）。
* **课题防撞与飞书清单**：`../backtests_shared_ledger.md` + `feishu_master_docs_20261116/feishu_master_manifest.json`（29 份 `PROTECTED_DOCS` 严禁覆写）。
* **全员十条铁律与历史归档区**：`ASTOCK2_ALLHANDS_10_IRON_LAWS_CHECKLIST.md`；旧版统一入 `_archive/YYYYMMDD_说明/`（新上旧退）。

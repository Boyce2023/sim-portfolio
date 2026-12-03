# `sim-portfolio` 现役唯一真源清单（`CURRENT_MANIFEST.md` · 2026-12-01 V23.0）

1. **双账总纲与持仓 SSOT**：`CLAUDE.md` | 唯一账本 `portfolio_state.json`（只读视图 `session_view_us.json` / `session_view_cn.json`）
2. **美股慢账真源（`us`）**：`strategy_us.md` | `US_HANDOFF.md`（11月千万美元冻结定版） | `config/us_thesis_invalidation.json` | `data/t19_verdicts.jsonl`
3. **美股现役核心脚本**：`scripts/us_daily_data_sync.py`（+ `scripts/us_ops/` + `data/us_data_health_status.json`） | `scripts/us_thesis_review.py` | `scripts/us_ous_scanner.py` | `scripts/us_peg_calculator.py` | `yf`
4. **美股跨目录现役体检表**：`/Users/huaichuaibeimeng/claude-projects/output/pick_30y_overhaul_20261111/clean_121_true_financials_audit_20261113.csv`
5. **美股飞书真源**：《财报纪要 / 2026Q3 财报季专区》`7702350621394947083`（节点 `N6v9wJ59BioybdkYOaucbl9HnUf`） | 《真财报防伪体检与去水分名单》`Hadcw8LVpiaU6TkThSVchIcTn8b`
6. **A股机械账真源（`astock`/`astock2`）**：`strategy_astock.md`（V23.0八策略总纲） | `backtests_shared_ledger.md` | `backtests_astock/` | `backtests_astock2/`
7. **A股八大现役生产脚本**：`scripts/fast_1to2_today.py`（V20） | `scripts/fast_2to3_today.py`（V2.1） | `scripts/fast_3to4_today.py`（V4.1） | `scripts/fast_4to5_today.py`（V22） | `scripts/fast_pry_today.py`（V2.1） | `scripts/fast_20cm_deepopen_today.py`（V1.1） | `scripts/fast_high_dragon_today.py`（V5.1） | `scripts/fast_fangong_today.py`（V23反攻）
8. **A股统筹与实盘主力引擎**：`scripts/fast_v22_shadow_today.py`（V22总控 + `fast_rd049_regime_today.py` + `fast_five_board_today.py`） | `scripts/daily_3strategies_score_report.py`（V23八策略并列日报） | `scripts/astock_intraday_check.py` | `scripts/rd_master_trading_data_sync.py` | `scripts/execute_trade.py`
9. **V22/V23 合体真账与工程对账**：`backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv` | `backtests_astock/v22_fangong_scorecard_20261201/reports/w3_redteam_final_audit.md` | `data/shadow_v22_ledger.jsonl`
10. **挂载保护禁移项**：`scripts/us_daily_data_sync.py`、`scripts/us_ops/us_fundamentals_sync.py`、`scripts/us_sentinel_daemon.py`、`scripts/us_morning_rebalance_ping.sh`、`scripts/rd_master_trading_data_sync.py`（LaunchAgents 挂载中，零自动下单）
11. **最新归档游标**：`_archive/20261201_v22_before_v23_fangong/` | `_archive/20261116_us_legacy_root/` | `scripts/_archive/20261116_us_bak/`
12. **A股新策略孪生开发手册（唯一标准）**：短线 `prompts/ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md` | 长线 `prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md`
13. **美股冷热分家硬规范（2026-12-02）**：热底座仅留 `data/us_price_db/`、`data/us_fundamentals_30y_permanent/` 4主表与 `data/us_jump_tracker_cache/`；新课题 `>=50MB` 中间表一律进 `cold_data/`，可重算缓存进 `_cache/`，严禁入 `.git` 或跨目录硬引用历史回测大表（总规范见 `docs/90_内部_给Claude读/COLD_ARCHIVE_STORAGE_CONVENTION.md`）

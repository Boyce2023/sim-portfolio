# `sim-portfolio` 现役唯一真源清单（`CURRENT_MANIFEST.md` · 2026-12-03 S4.0 / V25.0）
1. **双账总纲与持仓 SSOT**：`CLAUDE.md` | 唯一账本 `portfolio_state.json`（只读视图 `session_view_us.json` / `session_view_cn.json`）
2. **美股慢账真源（`us`）**：`strategy_us.md` | `US_HANDOFF.md`（11月千万美元冻结定版） | `config/us_thesis_invalidation.json` | `data/t19_verdicts.jsonl`
3. **美股现役脚本与检查表**：`scripts/us_daily_data_sync.py`（+ `scripts/us_ops/` + `data/us_data_health_status.json`） | `us_thesis_review.py` | `us_ous_scanner.py` | `us_peg_calculator.py` | `/Users/huaichuaibeimeng/claude-projects/output/pick_30y_overhaul_20261111/clean_121_true_financials_audit_20261113.csv`
4. **美股飞书真源**：《财报纪要 / 2026Q3 财报季专区》`7702350621394947083`（节点 `N6v9wJ59BioybdkYOaucbl9HnUf`） | 《真财报防伪检查与去水分名单》`Hadcw8LVpiaU6TkThSVchIcTn8b`
5. **A股机械账与特征底子（`V25.0`）**：`strategy_astock.md` | `backtests_shared_ledger.md` | Table1 `data/feature_store/stock_flow_chip_pit.parquet` | Table2 `data/feature_store/mainline_reflexivity_pit.parquet`
6. **A股七大现役策略引擎（`V25.0`）**：`scripts/fast_1to2_today.py` | `fast_2to3_today.py` | `fast_3to4_today.py`（去`m4_4way_bl15`） | `fast_4to5_today.py` | `fast_20cm_deepopen_today.py` | `fast_high_dragon_today.py` | `fast_fangong_today.py`（`fast_pry_today.py`已退役）
7. **A股 `V25.0` 统筹与双核雷达**：`scripts/fast_v22_shadow_today.py`（+ `fast_rd049_regime_today.py` + `fast_five_board_today.py`） | `daily_3strategies_score_report.py` | `astock_intraday_check.py` | `dual_core_temp_radar.py`（Table 2 共振挂接）
8. **`V25.0` AutoJSON 全自动链路**：`scripts/v25_auto_signal_json_emitter.py`（薄包装 `v231_auto_signal_json_emitter.py`） | `render_v24_param_block.py` | `qmt/v25_modular/`（7模块源码 `src/` + `build_bundle.py` -> `dist/v25_bigqmt_autojson_executor.py` 同步 `v24_modular/dist/`，`DRY_RUN=True`） | `scripts/test_v25_autojson_pipeline.py`
9. **冻结兜底执行器（禁改）**：`qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py`（SHA256 `e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229`） | `qmt/qmt_live_observer_v2.py`
10. **V22/V23/V25 真账与对账**：`backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv` | `backtests_astock/v22_fangong_scorecard_20261201/reports/w3_redteam_final_audit.md` | `data/shadow_v22_ledger.jsonl`
11. **挂载保护禁移项**：`scripts/us_daily_data_sync.py`、`scripts/us_ops/us_fundamentals_sync.py`、`scripts/us_sentinel_daemon.py`、`scripts/us_morning_rebalance_ping.sh`、`scripts/rd_master_trading_data_sync.py`（LaunchAgents 挂载中，零自动下单）
12. **最新归档游标**：`_archive/20261201_v22_before_v23_fangong/` | `_archive/20261116_us_legacy_root/` | `scripts/_archive/20261116_us_bak/`
13. **A股新策略孪生开发手册**：短线 `prompts/ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md`（V3.0） + 规则 `scripts/verify_astock_rd_gate.py`（V3.0） | 长线 `prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md`
14. **美股冷热分家硬规范（2026-12-02）**：热底子仅留 `data/us_price_db/`、`data/us_fundamentals_30y_permanent/` 与 `data/us_jump_tracker_cache/`；`>=50MB` 中间表进 `cold_data/`，可重算缓存进 `_cache/`（总规范见 `docs/90_内部_给Claude读/COLD_ARCHIVE_STORAGE_CONVENTION.md`）

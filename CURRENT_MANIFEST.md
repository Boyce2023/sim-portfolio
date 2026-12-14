<!-- Status: ACTIVE | Owner: astock | Trigger: 查找A股短线S5.0现行手册与唯一真源 | CodeGate: infra/verify_manuals.py | Last-Verified: 2026-12-14 -->
# `sim-portfolio` 现役唯一真源清单（`S5.0 / V25.0` · 2026-12-14）
1. **双账 SSOT**：`portfolio_state.json`（`scripts/portfolio_io.py`）| 只读视图 `session_view_cn.json` / `session_view_us.json`
2. **A股短线现行手册（`S5.0`）**：`strategy_astock.md` | `prompts/ASTOCK_NEW_FACTOR_SOP.md` | `prompts/ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md` | `prompts/data-interfaces.md` | `prompts/astock_pm_rd_charter.md`
3. **共享 PIT 特征库**：`data/feature_store/stock_flow_chip_pit.parquet` | `data/feature_store/mainline_reflexivity_pit.parquet` | `scripts/astock_attention_pit_helper.py` | `scripts/sync_margin_pit_incremental.py`
4. **S5.0 全局防线、三档不顶位引擎与日检**：`scripts/s44_rules_engine.py` | `scripts/s5_regime_engine.py` | `data/s45_wide_band_rules.json` | `scripts/run_s44_morning_pipeline.py` | `scripts/audit_live_data_interfaces.py` | `scripts/test_s44_live.py`
5. **主仓 10 席（Tier 0 五板 + 主仓 9）与独立副仓引擎**：`scripts/fast_1to2_today.py` | `fast_2to3_today.py` | `fast_3to4_today.py` | `fast_4to5_today.py` | `fast_high_dragon_today.py` | `fast_fangong_today.py` | `fast_20cm_ranglu_today.py` | `fast_five_board_today.py` | `fast_s44_abn12_today.py` | `duli_4b_tail_scanner.py`
6. **统筹日报与雷达**：`scripts/fast_v22_shadow_today.py` | `fast_rd049_regime_today.py` | `daily_3strategies_score_report.py` | `astock_intraday_check.py` | `dual_core_temp_radar.py` | `core30_ma5_subaccount_scanner.py`
7. **AutoJSON 与大 QMT 执行链**：`scripts/s4_auto_signal_json_emitter.py` | `qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py` | `qmt/v25_modular/dist/v25_bigqmt_autojson_executor.py` | 兜底禁改 `qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py`
8. **新因子库与研发门禁**：`factor_lab/run_factor_audit.py` | `factor_lab/FACTOR_REGISTRY.md` | `scripts/verify_astock_rd_gate.py` | `scripts/strategy_independence_guard.py` | `scripts/test_s5_regime_engine.py`
9. **淘股吧与飞书同步**：`scripts/sync_tgb_kol_live.py` | `data/tgb_kol_roster.json` | `scripts/backfill_tgb_v1_views.py` | `scripts/publish_feishu_s5_wiki.py`
10. **美股慢账入口（`us` 管辖）**：`strategy_us.md` | `US_HANDOFF.md` | `config/us_thesis_invalidation.json` | `data/t19_verdicts.jsonl` | `scripts/us_daily_data_sync.py`
11. **挂载保护禁移项**：`scripts/rd_master_trading_data_sync.py` | `us_daily_data_sync.py` | `us_sentinel_daemon.py` | `us_morning_rebalance_ping.sh`
12. **归档游标**：`prompts/_archive/20261210_manual_hygiene/` | `backtests_astock/_archive/20261210_manual_hygiene/` | `_archive/20261201_v22_before_v23_fangong/`

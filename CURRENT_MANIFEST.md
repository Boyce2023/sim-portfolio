<!--
Status: ACTIVE
Owner: astock
Trigger: 查找A股短线S6.2现行手册、脚本与唯一真源时
CodeGate: infra/verify_manuals.py
Last-Verified: 2026-12-23
-->
# `sim-portfolio` 现役唯一真源清单（`S6.2 / V25.4` 含 QMT `V25.5` 原生尾盘四板 · 13+1 席主仓）
1. **双账与回测 SSOT**：`portfolio_state.json` | `data/astock_strategy_catalog.json`（`scripts/astock_catalog_ctl.py`）| `data/s4_strategy_registry.json` | `data/backtest_ssot/s62_5y_portfolio_ssot.pkl`（`scripts/load_s62_backtest_ssot.py`）
2. **A股短线 L1 手册**：`strategy_astock.md` | `prompts/ASTOCK_DAILY_OPS_AND_CATALOG_MANUAL.md` | `prompts/ASTOCK_PULL_TOMORROW_ALL_SOP.md` | `prompts/ASTOCK_STRATEGY_UPGRADE_CUTOVER_SOP.md` | `prompts/ASTOCK_NEW_FACTOR_SOP.md` | `prompts/ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md` | `prompts/data-interfaces.md` | `prompts/astock_pm_rd_charter.md` | `docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md`
3. **S6.2 核心引擎与日检**：`scripts/cn_trading_calendar.py` | `scripts/astock_deterministic_preflight.py` | `scripts/astock_pit_loader.py` | `scripts/astock_pit_news_search.py` | `scripts/astock_qmt_screenshot_ocr.py` | `scripts/s44_rules_engine.py` | `scripts/s5_regime_engine.py` | `scripts/independent_regime_guard.py` | `scripts/astock_mac/astock2_resonance.py` | `scripts/run_s44_morning_pipeline.py` | `scripts/verify_astock_live_parity.py` | `scripts/test_s6_engineering_stress.py` | `scripts/test_s44_live.py` | `scripts/test_qmt_v253_execution_stress.py` | `qmt/v25_modular/test_tail_d4b_native.py`
4. **策略执行、雷达与对账**：`scripts/pull_tomorrow_all_candidates.py` | `scripts/fast_{1to2,2to3,3to4,4to5,high_dragon,fangong,20cm_ranglu,five_board,s44_abn12,duli_kayidong}_today.py` | `scripts/duli_4b_tail_scanner.py` | `scripts/astock_intraday_check.py` | `scripts/s45_eod_closeout.py`
5. **QMT 桥接与盘前同步**：`scripts/s4_auto_signal_json_emitter.py` | `scripts/render_v24_param_block.py` | `scripts/qmt_bridge_daily_ingest.py` | `qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py` | `scripts/rd_master_trading_data_sync.py` | `scripts/zt_pool_snapshot.py` | `scripts/kpl_archive.py`
6. **特征库、门禁与共享工具**：`data/feature_store/stock_flow_chip_pit.parquet` | `factor_lab/run_factor_audit.py` | `scripts/verify_astock_rd_gate.py` | `scripts/strategy_independence_guard.py` | `infra/heavy_backtest_lock.py` | `infra/find_tool.py` | `scripts/publish_feishu_s5_wiki.py`
7. **美股慢账（`us` 管辖）与挂载保护**：`strategy_us.md` | `docs/90_内部_给Claude读/CURRENT_MANIFEST_US.md` | `docs/90_内部_给Claude读/US_OPS_AND_DATA_MANUAL.md` | `scripts/us_daily_data_sync.py` | `scripts/us_sentinel_daemon.py` | `scripts/push_all.sh`

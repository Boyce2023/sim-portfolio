<!--
Status: ACTIVE
Owner: astock
Trigger: 查找A股短线S4.5现行手册、脚本、特征库、执行器与SSOT路径时
CodeGate: infra/verify_manuals.py
Last-Verified: 2026-12-10
-->

# `sim-portfolio` 现役唯一真源清单（`S4.5 / V25.0` · 2026-12-10）
1. **双账与持仓 SSOT**：`sim-portfolio/portfolio_state.json`（读写唯一入口 `sim-portfolio/scripts/portfolio_io.py`，只读视图 `sim-portfolio/session_view_cn.json` / `sim-portfolio/session_view_us.json`）
2. **A股短线现行手册（`S4.5`）**：`sim-portfolio/strategy_astock.md` | `sim-portfolio/prompts/ASTOCK_NEW_FACTOR_SOP.md` | `sim-portfolio/prompts/ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md` | `sim-portfolio/prompts/data-interfaces.md` | `sim-portfolio/prompts/astock_pm_rd_charter.md`
3. **共享 PIT 特征库与关注度**：`sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet` | `sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet` | `sim-portfolio/scripts/astock_attention_pit_helper.py` | `sim-portfolio/scripts/sync_margin_pit_incremental.py`
4. **S4.5 全局规则、宽口径配置与早盘自检**：`sim-portfolio/scripts/s44_rules_engine.py` | `sim-portfolio/data/s45_wide_band_rules.json` | `sim-portfolio/scripts/run_s44_morning_pipeline.py` | `sim-portfolio/scripts/audit_live_data_interfaces.py` | `sim-portfolio/scripts/test_s44_live.py`
5. **A股 11 主仓 + 副仓策略引擎**：`sim-portfolio/scripts/fast_1to2_today.py` | `sim-portfolio/scripts/fast_2to3_today.py` | `sim-portfolio/scripts/fast_3to4_today.py` | `sim-portfolio/scripts/fast_4to5_today.py` | `sim-portfolio/scripts/fast_high_dragon_today.py` | `sim-portfolio/scripts/fast_fangong_today.py` | `sim-portfolio/scripts/fast_20cm_ranglu_today.py` | `sim-portfolio/scripts/fast_five_board_today.py` | `sim-portfolio/scripts/fast_s44_abn12_today.py`
6. **统筹日报与双核雷达**：`sim-portfolio/scripts/fast_v22_shadow_today.py` | `sim-portfolio/scripts/fast_rd049_regime_today.py` | `sim-portfolio/scripts/daily_3strategies_score_report.py` | `sim-portfolio/scripts/astock_intraday_check.py` | `sim-portfolio/scripts/dual_core_temp_radar.py`
7. **AutoJSON 与大 QMT 执行链**：`sim-portfolio/scripts/s4_auto_signal_json_emitter.py` | `sim-portfolio/qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py` | `sim-portfolio/qmt/v25_modular/dist/v25_bigqmt_autojson_executor.py` | 兜底禁改 `sim-portfolio/qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py`
8. **新因子工具箱与研发门禁**：`sim-portfolio/factor_lab/run_factor_audit.py` | `sim-portfolio/factor_lab/FACTOR_REGISTRY.md` | `sim-portfolio/scripts/verify_astock_rd_gate.py` | `sim-portfolio/scripts/strategy_independence_guard.py`
9. **淘股吧 V1 与社区管线**：`sim-portfolio/scripts/sync_tgb_kol_live.py` | `sim-portfolio/data/tgb_kol_roster.json` | `sim-portfolio/scripts/backfill_tgb_v1_views.py`
10. **美股慢账入口（`us` 管辖）**：`sim-portfolio/strategy_us.md` | `sim-portfolio/US_HANDOFF.md` | `sim-portfolio/config/us_thesis_invalidation.json` | `sim-portfolio/data/t19_verdicts.jsonl` | `sim-portfolio/scripts/us_daily_data_sync.py`
11. **挂载保护禁移项**：`sim-portfolio/scripts/rd_master_trading_data_sync.py` | `sim-portfolio/scripts/us_daily_data_sync.py` | `sim-portfolio/scripts/us_sentinel_daemon.py` | `sim-portfolio/scripts/us_morning_rebalance_ping.sh`
12. **归档游标**：`sim-portfolio/prompts/_archive/20261210_manual_hygiene/` | `sim-portfolio/backtests_astock/_archive/20261210_manual_hygiene/` | `sim-portfolio/_archive/20261201_v22_before_v23_fangong/`

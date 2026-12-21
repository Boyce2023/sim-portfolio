#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Manifest of all active A-share live data sources, feature tables, and scripts (S4.4 + L5.1)."""
from pathlib import Path

SIM = Path(__file__).resolve().parent.parent
ROOT = SIM.parent

# (name, path, kind, date_col, severity_if_stale, max_lag_bdays, min_last_rows)
# severity: 'P0' = live trading core; 'P1' = aux/slow/degraded
SOURCE_SPECS = [
    ("a_daily", SIM / "data/cn_hk_price_db/a_daily.parquet", "pq", "date", "P0", 1, 5000),
    ("table1_flow_chip", SIM / "data/feature_store/stock_flow_chip_pit.parquet", "pq", "date", "P0", 1, 5000),
    ("table2_reflexivity", SIM / "data/feature_store/mainline_reflexivity_pit.parquet", "pq", "trade_date", "P0", 1, 180),
    ("zsxq_stock_pit", SIM / "data/feature_store/zsxq_stock_pit_features.parquet", "pq", "trade_date", "P0", 1, 5000),
    ("zsxq_theme_pit", SIM / "data/feature_store/zsxq_theme_pit_features.parquet", "pq", "trade_date", "P0", 1, 180),
    ("zsxq_clean_pit", SIM / "backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet", "pq_live", "date", "P0", 1, 50),
    ("zsxq_unified_ssot", SIM / "data/zsxq_unified_ssot_pit.parquet", "pq_live", "date", "P0", 1, 50),
    ("zsxq_ssot_status", SIM / "data/zsxq_ssot_status.json", "json", "as_of_date", "P0", 1, 1),
    ("zsxq_theme_events", SIM / "data/zsxq_pit_theme_events.parquet", "pq", "activation_date", "P0", 1, 50),
    ("zsxq_theme_overlay", SIM / "data/feature_store/zsxq_pit_theme_overlay.parquet", "pq", "as_of_date", "P0", 1, 1000),
    ("margin_pit", SIM / "data/a_margin_pit_2015_2026.parquet", "pq", "pit_avail_date", "P0", 1, 3500),
    ("flash_news_delta", SIM / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet", "pq_live", "pub_datetime_cst", "P0", 1, 100),
    ("em_reports_delta", SIM / "backtests_astock/v3_long_term_strategy/_live_cache/em_reports_delta.parquet", "pq_live", "publish_date", "P0", 2, 5),
    ("broker_reports_5y", SIM / "data/a_broker_reports_5y_pit.parquet", "pq", "publish_date", "P0", 2, 3),
    ("holder_num_pit", SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet", "pq", "pit_avail_date", "P0", 2, 5),
    ("block_trade_pit", SIM / "data/attention_pit/block_trade_pit_2021_2026.parquet", "pq", "pit_avail_date", "P0", 1, 15),
    ("inst_survey_pit", SIM / "data/attention_pit/inst_survey_pit_2021_2026.parquet", "pq", "pit_avail_date", "P0", 2, 10),
    ("retail_hot_rank", SIM / "data/attention_pit/retail_hot_rank_daily.parquet", "pq", "pit_avail_date", "P1", 2, 80),
    ("us_all_daily", SIM / "data/us_price_db/all_daily.parquet", "pq_us", "date", "P0", 2, 1000),
    ("us_qqq", SIM / "data/us_price_db/benchmarks/QQQ.parquet", "pq_us_idx", "", "P0", 2, 1),
    ("us_smh", SIM / "data/us_price_db/sectors/SMH.parquet", "pq_us_idx", "", "P0", 2, 1),
    ("us_soxx", SIM / "data/us_price_db/sectors/SOXX.parquet", "pq_us_idx", "", "P0", 2, 1),
    ("policy_market_panel", ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet", "pq", "date", "P0", 1, 1),
    ("policy_events_v2", ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet", "pq", "event_date", "P1", 10, 1),
    ("cninfo_db", SIM / "data/cninfo_notices_5y_pit.db", "sqlite", "notices:pub_datetime_cst", "P0", 1, 300),
    ("zt_micro_db", SIM / "data/zt_micro_tape_5y_pit.db", "sqlite", "zt_micro_tape:trade_date", "P0", 1, 15),
    ("youzi_catalyst_memory", SIM / "data/mainline_master/stock_youzi_catalyst_memory_5y_pit.parquet", "pq", "trade_date", "P1", 1, 15),
    ("ir_qa_db", SIM / "data/cninfo_ir_qa_5y_pit.db", "sqlite", "ir_qa:pub_datetime_cst", "P1", 2, 1),
    ("kpl_merged", SIM / "data/kpl_plates_2018_2026_merged.jsonl", "jsonl", "date", "P0", 1, 1),
    ("kpl_v2", ROOT / "news-dashboard/output/kpl_plates_v2.jsonl", "jsonl", "date", "P0", 1, 1),
    ("kpl_zdjk", SIM / "data/kpl/zdjk", "zdjk_dir", "", "P0", 1, 1),
    ("kpl_severe_his", SIM / "data/kpl/severe_his.json", "json", "updated", "P0", 1, 1),
    ("tgb_kol_latest", SIM / "data/tgb_kol_today_latest.json", "tgb_json", "", "P0", 1, 1),
    ("l3_track_state", SIM / "backtests_astock2/l3_track_analyst_prod/latest_l3_track_state.json", "json", "trade_date", "P0", 1, 1),
    ("l50_news_catalyst", SIM / "backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json", "json", "date", "P0", 1, 1),
    ("s44_morning_latest", SIM / "data/s44_morning_latest.json", "json", "sig_date", "P0", 1, 1),
    ("cache_1to2", SIM / "data/1to2_premarket_cache.json", "json", "d1_date", "P0", 1, 1),
    ("cache_2to3", SIM / "data/2to3_premarket_cache.json", "json", "sig_date", "P0", 1, 1),
    ("cache_3to4", SIM / "data/3to4_premarket_cache.json", "json", "d3_date", "P0", 1, 1),
    ("cache_4to5", SIM / "data/4to5_premarket_cache.json", "json", "sig_date", "P0", 1, 1),
    ("cache_high_dragon", SIM / "data/high_dragon_premarket_cache.json", "json", "as_of_d1", "P0", 1, 1),
    ("qmt_m1_archive", SIM / "data/qmt_daily_1m_archive.parquet", "pq_ymd", "trade_date", "P1", 0, 20000),
    ("qmt_tick_archive", SIM / "data/qmt_daily_3s_ticks_archive.parquet", "pq_ymd", "trade_date", "P1", 0, 100000),
]

# Publication grace windows (CST HHMM): before deadline on today's trading day, evaluate against cal[-2]
READY_AFTER_HHMM = {
    "zsxq_clean_pit": 2115,
    "zsxq_unified_ssot": 2115,
    "zsxq_ssot_status": 2115,
    "zsxq_theme_events": 2115,
    "zsxq_theme_overlay": 2115,
    "zsxq_stock_pit": 2115,
    "zsxq_theme_pit": 2115,
    "table1_flow_chip": 2115,
    "table2_reflexivity": 2115,
    "l3_track_state": 2130,
    "l50_news_catalyst": 2115,
    "qmt_m1_archive": 1525,
    "qmt_tick_archive": 1525,
    "margin_pit": 845,
    "cninfo_db": 2115,
}

# Tables with 20-trading-day median row-count drop detection (< max(min_rows, 0.35 * med20))
DROP_GUARD_SOURCES = {
    "a_daily": "P0",
    "table1_flow_chip": "P0",
    "table2_reflexivity": "P0",
    "zsxq_stock_pit": "P0",
    "zsxq_theme_pit": "P0",
    "zsxq_clean_pit": "P1",
    "zsxq_unified_ssot": "P1",
    "zsxq_theme_events": "P1",
    "margin_pit": "P0",
    "flash_news_delta": "P0",
    "holder_num_pit": "P1",
    "block_trade_pit": "P1",
    "inst_survey_pit": "P1",
    "retail_hot_rank": "P1",
    "us_all_daily": "P0",
    "cninfo_db": "P0",
    "zt_micro_db": "P1",
    "qmt_m1_archive": "P0",
    "qmt_tick_archive": "P0",
}

CORE_GUARD_DOMAINS = (
    "www.tgb.cn", "image.tgb.cn", "wx.zsxq.com", "api.zsxq.com", "images.zsxq.com",
    "xueqiu.com", "guba.eastmoney.com", "datacenter-web.eastmoney.com",
    "np-anotice-stock.eastmoney.com", "reportapi.eastmoney.com",
    "emappdata.eastmoney.com", "push2delay.eastmoney.com",
    "data.10jqka.com.cn", "www.cninfo.com.cn",
    "web.ifzq.gtimg.cn", "qt.gtimg.cn", "hq.sinajs.cn", "zhibo.sina.com.cn",
)

# Feature tables checked for column-level silent-null / all-zero drift on latest trading day
# (name, path, date_col, ignore_prefixes_tuple)
DRIFT_TABLES = [
    ("table1_flow_chip", SIM / "data/feature_store/stock_flow_chip_pit.parquet", "date", ("fwd_",)),
    ("table2_reflexivity", SIM / "data/feature_store/mainline_reflexivity_pit.parquet", "trade_date", ("fwd_",)),
    ("zsxq_stock_pit", SIM / "data/feature_store/zsxq_stock_pit_features.parquet", "trade_date", ("fwd_",)),
    ("zsxq_theme_pit", SIM / "data/feature_store/zsxq_theme_pit_features.parquet", "trade_date", ("fwd_",)),
]

# Active A-share production scripts (must NEVER import yfinance, must have valid syntax)
ACTIVE_ASHARE_SCRIPTS = [
    SIM / "scripts/run_s44_morning_pipeline.py",
    SIM / "scripts/s44_rules_engine.py",
    SIM / "scripts/fast_s44_abn12_today.py",
    SIM / "scripts/fast_tgb_mainline_today.py",
    SIM / "scripts/fast_1to2_today.py",
    SIM / "scripts/fast_2to3_today.py",
    SIM / "scripts/fast_3to4_today.py",
    SIM / "scripts/fast_4to5_today.py",
    SIM / "scripts/fast_high_dragon_today.py",
    SIM / "scripts/fast_20cm_ranglu_today.py",
    SIM / "scripts/fast_five_board_today.py",
    SIM / "scripts/fast_fangong_today.py",
    SIM / "scripts/fast_26q4_special_today.py",
    SIM / "scripts/fast_v22_shadow_today.py",
    SIM / "scripts/duli_4b_tail_scanner.py",
    SIM / "scripts/core30_ma5_subaccount_scanner.py",
    SIM / "scripts/s45_eod_closeout.py",
    SIM / "scripts/s5_regime_engine.py",
    SIM / "scripts/s45_morning_watchlist_helper.py",
    SIM / "scripts/render_v24_param_block.py",
    SIM / "scripts/dual_core_temp_radar.py",
    SIM / "scripts/live_3to4_v40_engine.py",
    SIM / "scripts/daily_3strategies_score_report.py",
    SIM / "scripts/v231_auto_signal_json_emitter.py",
    SIM / "scripts/astock_intraday_check.py",
    *sorted((SIM / "scripts/astock_mac").glob("*.py")),
    SIM / "scripts/rd_master_trading_data_sync.py",
    SIM / "scripts/build_shared_feature_store.py",
    SIM / "scripts/update_mainline_reflexivity_table2.py",
    SIM / "scripts/build_youzi_catalyst_memory_pit.py",
    SIM / "scripts/sync_tgb_kol_live.py",
    SIM / "scripts/sync_margin_pit_incremental.py",
    SIM / "scripts/zsxq_l47_daily_refresh.py",
    SIM / "scripts/sync_zsxq_unified_ssot.py",
    SIM / "scripts/query_zsxq_ssot.py",
    SIM / "scripts/verify_wechat_brief.py",
    SIM / "scripts/sync_attention_factors_pit.py",
    SIM / "backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py",
    SIM / "backtests_astock/v3_long_term_strategy/v3_data_feed.py",
    SIM / "backtests_astock/v3_long_term_strategy/l41_live_engine.py",
    SIM / "backtests_astock/v3_long_term_strategy/l46_rules.py",
    SIM / "backtests_astock/v3_long_term_strategy/l48_attention_rules.py",
    SIM / "backtests_astock/v3_long_term_strategy/live_auction_scan.py",
    SIM / "backtests_astock/v3_long_term_strategy/mainline_news_helper.py",
]

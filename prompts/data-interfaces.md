<!--
Status: ACTIVE
Owner: astock
Trigger: 调用或修改A股数据源、脚本接口、盘前缓存、特征库或淘股吧管线时
CodeGate: sim-portfolio/scripts/audit_live_data_interfaces.py
Last-Verified: 2026-12-22
-->

# A 股现役交易系统 · 数据源与脚本接口清单（`S6.2 / V25.4` 含 QMT `V25.5`）

> 核实自现役 `S6.2 / V25.4`（含 QMT `V25.5` 原生尾盘四板）代码；改了脚本签名、字段或数据源，同一轮同步更新本文件。通用平台路由、661+ 工具速查（`infra/find_tool.py "<关键词>"`）、重回测队列（`infra/heavy_backtest_lock.py`）与全员共享能力见 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`、`docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md` 与 `docs/90_内部_给Claude读/MANUAL_MAIN_INFRA_AND_OPS.md`，本文件仅记 `astock` 专属封装与接口。历史已退役接口已归档至 `sim-portfolio/prompts/_archive/20261210_manual_hygiene/data-interfaces_retired_v20_full_20261210.md`。

## 一、底层数据源、解释器与绝对铁律

1. **解释器永久锁死 `/opt/homebrew/bin/python3.13`**（带 `pandas` 与 `pyarrow`；`/usr/bin/python3` 为 `3.9.6` 缺 `pyarrow` 读不了 parquet）。换解释器前先跑 `-c "import pandas, pyarrow"` 验证。
2. **D12 零 `yfinance` 与唯一交易日历**：A 股价格、市值、股本与涨跌停价一律走 `sim-portfolio/scripts/astock_data_layer.py`（东财 `push2delay` 主源 + 腾讯 `qt.gtimg` 自动兜底，强制直连防代理拦断）或 `sim-portfolio/scripts/cn_free_data.py`（腾讯+新浪双源互校，接管已停用的 `iFinD`，原 `sim-portfolio/scripts/ifind_data_layer.py` 保留兼容外壳）。涨跌停价优先读腾讯字段 `[47]`/`[48]`；指数代码必带交易所前缀（`sh000300`/`sz399107` 等），失败返回 `{"_error": msg}`。全部脚本的 CN/US 交易日与 2026 至 2027+ 法定节假日判定统一调用 `sim-portfolio/scripts/cn_trading_calendar.py`（`is_cn_trading_day`/`next_cn_trading_day`/`prev_cn_trading_day`），严禁裸用 `weekday() >= 5`。
3. **三处接口硬坑**：① `09:15` 前禁调 `get_full_market()` / `get_tradable_market()`（会静默返回空列表）；② 腾讯接口 `688/689` 科创板成交量单位为**股**，`300/301` 与主板为**手**（差 100 倍），严禁直接裸混算换手率；③ 全部 SQLite 连接强制 `sqlite3.connect(f"file:{path}?mode=ro", uri=True)` 只读。
4. **`astock_data_layer.py` 常用函数**：`get_batch_prices(codes)`、`get_single_price(code)`、`get_full_market(sort_by='f3', descending=True)`（含行业 `industry` 与腾讯批量兜底）、`get_limit_up_stocks()`、`get_market_stats()`、`get_index_quotes(indices)`、`bare_code(s)`、`to_secid(code)`（含沪市 ETF 50/51/52/56/58 修正）、`get_top10_free_lock_pct(code)`、`calc_real_free_metrics(code, fmv, amt_yi)`。
5. **持仓 SSOT 与下单唯一入口**：
   - `sim-portfolio/scripts/portfolio_io.py`：`load_portfolio()`、`save_portfolio(pf, reason, auto_sync=True)`（唯一合法写 `sim-portfolio/portfolio_state.json`，自动刷新 `session_view_cn.json` 与本地快照）、`revert_trades(ids, reason)`。严禁手改 `portfolio_state.json`。
   - `sim-portfolio/scripts/execute_trade.py`：仅限 Buwen 本轮明确「执行/go」且用真实最新价调用（T0 铁律），动态加载 `sim-portfolio/data/astock_strategy_catalog.json` 校验 13+1 条 `S6.2` 主仓（`LIVE_PROD`）与 `STAGING_PENDING` 待定策略合法策略 ID、同票跨策略互斥锁与卖出口径一致。

## 二、S6.2 核心规则、盘前机械自检与现役策略引擎（均在 `sim-portfolio/scripts/`）

| 仓库相对路径 | 核心用途与关键参数 |
|---|---|
| `sim-portfolio/scripts/cn_trading_calendar.py` | CN/US 唯一交易日历真源（2026 至 2027+ 法定节假日历，零 `yfinance`），供全部实盘脚本、`rd_master_trading_data_sync.py` 与 `wake_session.py --cn-trading-day` 统一调用 |
| `sim-portfolio/scripts/astock_deterministic_preflight.py` | `--mode premarket\|eod\|auto` / `--post-bus`：零 token 盘前/收盘一键机械自检（核齐 5 份盘前缓存日期、QMT 快照、明日卖单 7 契约必填字段与守卫、昨收盘 `eod_done`），客观行情摘要写入 `ashare` 隔离缓存（TTL 24h，零估值字段），stdout `<= 2KB` |
| `sim-portfolio/scripts/s44_rules_engine.py` | S6.2 全局只读防线：`A4_SPACE30_VETO_LE_PCT = 18.0`（`A4 <= 18%` 否决）、`load_zdjk_pit`、`load_reg_pit`、`compute_abn_spaces_with_reset`、`compute_mkt_ice_3d_max`、`compute_mkt_amt_t1`（含 `s_5ban [1.3T,2.2T)`、`s_duli_20cm >= 1.7T`、`s_duli_4b` `[1.30T,1.85T]` 且 20 日量比 `<=1.15`）、`filter_and_rank_s44`（13+1 席主仓固定顺位）、`is_wide_k1_enabled()`（`False`） |
| `sim-portfolio/scripts/s5_regime_engine.py` | S6.2 实盘 PIT 三档量能开关（`<1.3T:0 / [1.3T,1.7T):0.5x / [1.7T,2.0T):1.0x / >=2.0T:1.5x`）、`NO_PROMOTE` 引擎（`G1_ANC_2to3`/`G1_REF3_2to3`/`G1_E02_L4`/`G2_1to2_S1c`）、`Prototype A` 观察扫描与全策略适用期字典 `STRATEGY_EFFECTIVE_PERIODS` |
| `sim-portfolio/data/s45_wide_band_rules.json` | 生产规则真源：主仓宽口径全部退役（`list2_wide_fallback_pool_k1: []`）、固定顺位锁与副仓规则配置 |
| `sim-portfolio/scripts/run_s44_morning_pipeline.py` & `sim-portfolio/scripts/s45_morning_watchlist_helper.py` | `--premarket` / `--live` / `--json`：S6.2 早盘总控、34 项健康灯（写 `s44_morning_latest.json`）、全顺位盘前待盯清单、反事实分差、持仓卖点守卫 `check_live_sell_plan_guard` 与淘股吧共振摘要 |
| `sim-portfolio/scripts/fast_{1to2,2to3,3to4,4to5,high_dragon,fangong,20cm_ranglu}_today.py` | 7 条常驻策略引擎（`5年常驻`，`fast_1to2` 与 `fast_high_dragon` 已清零 `.iterrows()`，全部只读 SQLite `?mode=ro`，宽口径均已退役） |
| `sim-portfolio/scripts/fast_{five_board,duli_kayidong,s44_abn12}_today.py` & `sim-portfolio/scripts/duli_4b_tail_scanner.py` | 独立与暂态策略线：独立五板 `P0.1`（`[1.3T,2.2T)` + 问 `astock2` 核真板块）、独立卡异动 `P0.2`、控异动双引擎 `s_abn12`（同股锁 `s_abn12_active_pos.json`）、尾盘 `14:55` 独立四板 `s_duli_4b`（`compute_d4b_morning_candidates()` 早盘自动注入 `TAIL_D4B_CANDS` 给 QMT V25.5 原生执行，并支持 `--live --emit-json` 盘尾核验） |
| `sim-portfolio/scripts/core30_ma5_subaccount_scanner.py` & `sim-portfolio/scripts/dual_core_temp_radar.py` | 观察与独立小副仓：`core30_ma5` 零资金观察池（`T-1 adv_pct < 35%`、`amt >= 30亿`、次日低开 `<=-0.5%` 回踩 `MA5` 观察，绝不进 QMT）与 2 号独立副仓 `s_duli_20cm`（`>=1.7T`）；国家队/救市核查强制唯一入口 `sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py` |
| `sim-portfolio/scripts/fast_v22_shadow_today.py` & `sim-portfolio/scripts/fast_shadow_4piece_today.py` | 总控仲裁、`RD049` 五档灯、`daily_3strategies_score_report.py` 日报；只读影子 `fast_shadow_4piece_today.py` 已全面切换 Polars 流式下推且清零 `iterrows`（`--verify-rd038` `diff=0`） |
| `sim-portfolio/scripts/astock_intraday_check.py` | `CODE [--strategy ...] [--json]`：接入 `infra/async_http_client.py` HTTP/2 单池并发复用（自动回退线程池），只读核查严重异动（10日100%/30日200%/98%/93%）与全策略盘中卖树 |
| `sim-portfolio/scripts/s4_auto_signal_json_emitter.py`、`sim-portfolio/scripts/render_v24_param_block.py` & `sim-portfolio/scripts/s45_eod_closeout.py` | QMT V25.4/V25.5 发射器、参数块生成器（`copy_text_verified()` 强制 `LANG/LC_ALL=en_US.UTF-8` 并 `pbpaste` 双哨兵回读，大 QMT 执行器严禁 `import threading`）与收盘对账/自动停泊写 `tomorrow_sell_plan.json`（7 契约必填字段，收盘静默登记 `session_bus_ack`）；配套 `test_qmt_v253_execution_stress.py`（9 项）、`qmt/v25_modular/test_tail_d4b_native.py`（8 项原生尾盘四板）与 `test_astock_hypothesis_properties.py`（9 属性 540 样例） |
| `sim-portfolio/data/backtest_ssot/s62_5y_portfolio_ssot.pkl` & `sim-portfolio/scripts/astock_pit_loader.py` | S6.2 唯一 5 年组合回测真源（`SHA256` 锁）与只读 Polars/DuckDB + Pandera PIT 加载器：`load_sfc_pit`、`load_adaily_pit`（含退市）、`load_5m_pit` + `assert_no_future_5m_filter`（禁按未来日过滤 5m 覆盖）、`load_s62_ssot`、`query_parquet_sql`（4GB 上限动态线程）与 `run_parallel_sweep`（M5 8 核扫参，小任务 `<=2` 自动退单核） |
| `sim-portfolio/scripts/astock_pit_news_search.py` & `sim-portfolio/scripts/astock_qmt_screenshot_ocr.py` | 本地只读辅助工具（带 P0 零降质硬锁）：① PIT 公告/快讯混合检索强传 `as_of_pit`，每条命中贴 `LOCATE_ONLY` 标签，结论前必调 `fetch_full_record(doc_id)` 拉只读 SQLite 完整原文；② QMT/涨幅表本地 MLX OCR 强贴 `INDEX_ASSIST_ONLY` 标签，退化直接 `ok=False` 返码 `3`，严禁跳过原图裁决实盘数字 |
| `sim-portfolio/scripts/astock_mac/` | Mac 端模块化内部包（12 子模块：`common`、`astock2_resonance`、`emitter_{config,buy,sell,yield,output}`、`intraday_rules`、`shadow_{config,cards,evaluators,parity}`）；入口脚本保持 100% 兼容导出 |

## 三、共享 PIT 特征库、关注度、增量同步与全量巡检

1. **全 A 共享只读特征库（`sim-portfolio/data/feature_store/`）**：
   - 表 1 `sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet`（62 列，2021 起全市场含退市，按 `(date, code6)` 升序，元数据 `feature_store_meta.json`）与表 2 `sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet`（主线反身性状态），均严禁写入任何特定策略公式或财务估值字段。
   - 建造脚本 `sim-portfolio/scripts/build_shared_feature_store.py`（`--mode full` / `--mode incremental --inc-days 5`，原子替换）。
2. **基础行情、公告、龙虎榜、开盘啦与 5m 真源**：
   - 日线与 5m：`sim-portfolio/data/cn_hk_price_db/a_daily.parquet` + `a_delisted_daily.parquet`、`sim-portfolio/data/all_strategies_5m_complete_pit.parquet`。
   - 只读 SQLite（强制 `?mode=ro`）：`sim-portfolio/data/cninfo_notices_5y_pit.db`、`sim-portfolio/backtest/2026-08-24-daban/notices.db`、`sim-portfolio/data/zt_micro_tape_5y_pit.db`、`sim-portfolio/data/xueqiu_guba_5y_pit.db`、`sim-portfolio/data/astock_community_5y_pit.db`、`sim-portfolio/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db`。
   - 题材、锁仓、龙虎榜与异动：`sim-portfolio/data/stock_subsector_kb.json`（800 股细分环节与盘面联动事实库，`astock2` 维护，按 6 位代码读 `stocks[code6]` 定位业务环节与 `market_core_tier`）、`sim-portfolio/data/mainline_master/stock_youzi_catalyst_memory_5y_pit.parquet` & `stock_youzi_catalyst_memory_latest.{parquet,json}`（全 A 5 年严格 PIT 历史涨停题材记忆库，由 `sim-portfolio/scripts/build_youzi_catalyst_memory_pit.py` 随 `rd_incremental_sources.py` 日更，含 `catalyst_tags`/`theme_concentration_hhi`/`is_multi_theme_switcher`/`memory_archetype`/`top_catalysts_json`，支持 `--query-tag <词>` 与 `--query-code <代码>` 秒查）、`sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl`、`sim-portfolio/data/local_stock_theme_master.parquet`、`sim-portfolio/data/buwen_theme_taxonomy.json`、`sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet` & `lhb_sell.parquet`、`sim-portfolio/backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json`、`sim-portfolio/data/kpl/`（由 `sim-portfolio/scripts/kpl_archive.py` 每日 `09:45`/`14:40`/`15:25` 拉取）。
   - 盘前总同步与行业晨报：`sim-portfolio/scripts/rd_master_trading_data_sync.py` + `rd_incremental_sources.py`（`com.claude.1to2-premarket-sync.plist` 每日 4 轮：`18:25`、`21:30`、`07:50`、`09:12` 更新日线、公告 `sync_notices_db.py`、龙虎榜与盘前缓存，写 `sim-portfolio/data/rd_data_health_status.json`，异常写 `signals/pending/URGENT_RD_DATA_ALERT.json` `[runtime-created]`）；`sim-portfolio/scripts/industry_earnings_brief.py` 随晨报写 `sim-portfolio/data/industry_earnings_latest.json` `[runtime-created]`。
3. **C2 只读关注度辅助（`sim-portfolio/scripts/astock_attention_pit_helper.py`）**：
   - `load_2to3_survey_org60(sig_date, codes)`：读 `sim-portfolio/data/attention_pit/inst_survey_pit_2021_2026.parquet`（`pit_avail_date <= sig_date` 近 60 自然日），专供 `fast_2to3_today.py`。
   - `load_l2_attention_pit(sig_date, codes)`：读 `sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet`（严格同口径中报/年报全持仓与季报前十大分别对比，禁跨口径）、`sim-portfolio/data/attention_pit/holder_num_pit_2021_2026.parquet`、`sim-portfolio/data/a_broker_reports_5y_pit.parquet`，专供 `fast_20cm_ranglu_today.py` 的 `s_20cm_l2_inst`。
4. **两融增量、知识星球唯一增量真源与 43 项全栈接口巡检**：
   - `sim-portfolio/scripts/sync_margin_pit_incremental.py`：纯东财 `RPTA_WEB_RZRQ_GGMX` HTTP，原子更新 `sim-portfolio/data/a_margin_pit_2015_2026.parquet`（11 列，`pit_avail_date` 次一交易日口径），挂接 `com.claude.margin-pit-sync.plist`（工作日 `21:05`/`09:00`）及 `astock3` 早盘班 B 补数批次。
   - 知识星球唯一每日增量真源（2026-12-14 收口）：`sim-portfolio/data/zsxq_unified_ssot_pit.parquet`（合并历史清洗库、每日增量帖子全文与研报链接，按 `(date, parsed_time, topic_hash)` 升序），状态文件 `sim-portfolio/data/zsxq_ssot_status.json`（标明 `as_of_date` 与 `latest_parsed_time`），增量构建 `sim-portfolio/scripts/sync_zsxq_unified_ssot.py`（已挂接 `zsxq_l47_daily_refresh.py` 盘中与盘后），统一只读检索入口 `sim-portfolio/scripts/query_zsxq_ssot.py`（支持 `--status`/`--ticker`/`--keyword`/`--keywords`/`--since`/`--days`/`--reports-only`/`--json`）。
   - `sim-portfolio/scripts/audit_live_data_interfaces.py` + `sim-portfolio/scripts/audit_live_data_specs.py`：只读巡检全量 S6.2 数据源、4 张特征表末日列级空值/全零漂移及全量 S6.2 现役脚本（含 `duli_4b_tail_scanner.py`、`core30_ma5_subaccount_scanner.py`、`s45_eod_closeout.py`、`s5_regime_engine.py`、`s45_morning_watchlist_helper.py`、`render_v24_param_block.py`、`cn_trading_calendar.py`）AST 与 D12 零 `yfinance` 硬核验，输出 `sim-portfolio/data/live_data_interface_audit.json`（`0=全绿 / 1=P1提醒 / 2=P0阻断`）。

## 四、淘股吧 V1 图文/跟帖/结构化观点管线与新因子工具箱

1. **淘股吧每日无头采集（`sim-portfolio/scripts/sync_tgb_kol_live.py` + `tgb_kol_parser_lib.py`）**：
   - 分层名录 `sim-portfolio/data/tgb_kol_roster.json`；独立无头 Playwright 目录 `~/.claude/browser-profiles/astock_headless_profile`（`headless=True` 零抢屏，遇 `AliyunCaptcha` 立刻退出码 3 绝不绕过），工作日 `21:00`（`--mode postclose`）与 `09:00`（`--mode premarket`）运行。
   - 实时表：`sim-portfolio/data/tgb_kol_live_posts_fulltext.parquet`、`sim-portfolio/data/tgb_kol_live_signals.parquet`、`sim-portfolio/data/tgb_kol_today_latest.json`。
2. **淘股吧 V1 OCR + 跟帖 + 可回测三表**：
   - `sim-portfolio/scripts/tgb_headless_helper.py` + `tgb_media_ocr.py`（主帖真图与免费楼主跟帖 OCR，Apple Vision M5）；`sim-portfolio/scripts/tgb_alias_llm_resolver.py` + `backfill_tgb_v1_views.py`（走 `claude-headless` `gemini-4-hydrogen-medium`，断点缓存 `sim-portfolio/data/tgb_kol_structured_views_cache.jsonl`）。
   - 三张可回测真源：`sim-portfolio/data/tgb_kol_atomic_fragments.parquet`（不可变原文/图/评论片段，含 `pub_dt` 与 `tradable_at_open <= 09:24:00`）、`sim-portfolio/data/tgb_kol_structured_views.parquet`（个股观点、立场、外号、触发条件与复盘标记）、`sim-portfolio/data/tgb_kol_market_theme_views.parquet`（大盘情绪、量能阈值与主线观点）。
   - 三维独立分档记分卡真源（2026-12-13 定版）：`sim-portfolio/data/tgb_kol_confidence_scorecard.json`（schema `tgb_kol_confidence_scorecard_v1`），由 `sim-portfolio/scripts/tgb_kol_scorecard_lib.py` 与 `sim-portfolio/backtests_astock/taoguba_kol_v1_accuracy_audit_20261210/run_tgb_v1_4track_audit.py` 滚动生成（建议每周五盘后 `stock_flow_chip_pit.parquet` 更新后重跑）；含 30 位游资在进攻看多（`attack_bull`）、避坑看空（`avoid_bear`）、大盘节奏（`regime_timing`）三条线的独立四档（`A/B/C/D`）、D15 日期等权近 30 日与全期去极值指标、`allow_in_list` 准入开关与即用 `badge` 标签。
3. **新因子标准化工具箱（`sim-portfolio/factor_lab/`）**：
   - 配套手册 `sim-portfolio/prompts/ASTOCK_NEW_FACTOR_SOP.md`；引擎 `sim-portfolio/factor_lab/factor_test_kit.py`（封装 `_kit_core.py`/`_kit_gate1.py`/`_kit_gate234.py`/`_kit_gate5.py`）与一键入口 `sim-portfolio/factor_lab/run_factor_audit.py --plugin <plugin.py> [--gates 0,1,23,4] [--register]`；双席永久登记账本 `sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl` 与 `FACTOR_REGISTRY.md`。
   - 平台原生能力路由（详见 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`）：超 3 路多因子三轨批量回测优先走原生 `run_workflow`（主会话只收 `<2KB` 终表）；盘后连板漏斗与次日卖树展示优先用原生 `generative_ui`；知识星球本地音频纪要转写走 `infra/google_ai/transcribe_audio.py <file> --translate-zh`。

## 五、Nexus 跨会话总线与 SSOT 优先级

- 通用零 token 签收总线（`infra/session_bus_ack.py`）与物理隔离缓存（`infra/isolated_cache_hub.py`）见 `MANUAL_MAIN_INFRA_AND_OPS.md`；业务信号总线根目录 `~/.claude/nexus/`（消费脚本 `sim-portfolio/scripts/consume_signals.py --workstream trading_astock`），发信号严禁携带持仓/资金（`sim-portfolio/scripts/verify_isolation.py` 硬拦）。
- **冲突裁决优先级**：`sim-portfolio/portfolio_state.json`（持仓真相） ＞ `~/.claude/nexus/truth/`（脚本结构化） ＞ `memory/`（规则知识）。

<!--
Status: ACTIVE
Owner: astock2
Trigger: 维护 221 细池赛道前视镜、每日主线Top5、政策底同步、知识星球主题、5m仓库与工具链、82赛道/Wave Elo 或大宗期货定时任务时必读
CodeGate: sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.py
Last-Verified: 2026-12-19
-->

# astock2 在役生产子系统与工具链运维手册（L1）

本手册覆盖 `astock2` 现役全部生产定时任务、政策底与反相关买卖点子系统、以及 Wave 1 至 4 零降质工程工具链；共享基础设施（32G 内存锁、原子写、并发政策、离线缓存与 `auto_code_gate`）统一交叉引用 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md` 与 `docs/90_内部_给Claude读/MANUAL_MAIN_INFRA_AND_OPS.md`，不再重复展开。

## 一、全量在役 LaunchAgent 节拍与脚本真源总表

| 定时任务 plist | 实际排期（CST） | 入口脚本 | 核心产出与边界 |
|---|---|---|---|
| `~/Library/LaunchAgents/com.claude.astock2-l3-track-analyst.plist` | 工作日 `21:20`（盘后初版+卖点）、`09:10`（盘前隔夜更新）、`09:26`（竞价二元 `能买`/`先等` 定稿） | `sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.sh` | 221 细池纯赛道前视镜与反相关/缓买/卖点推送（Polars streaming + NumPy 直散，零个股推荐、零估值）；原 `L5.4` 定时已停并归档至 `~/Library/LaunchAgents/_disabled_20261215_l54_stockpick/` |
| `~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist` | 工作日 `09:27` 与 `15:05`（错峰避让 09:25 竞价） | `sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh` | 写 `latest_news_catalyst.json`（经 `cn_trading_calendar.py` 节假日门与 PID 原子写） |
| `~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist` | 工作日 `19:45` | `sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh` | 刷新政策事件/国家队面板与 `refresh_mainline_wave_elo_daily.py`（已移除退役 `L5.4` 预热） |
| `~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist` | 交易日 `08:58` 盘前 + 盘中/盘后滚动 | `sim-portfolio/scripts/zsxq_l47_daily_refresh.py` | 增量刷新 `zsxq_pit_theme_overlay.parquet` 与隔夜星球语料 |
| `~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist` | 每日 `07:55` 与 `16:10` | `scripts/feishu_commodities_slice_hub.py` | 大宗商品与期货飞书切片看板（外盘走 `yf`，A 股与国内期货严禁 `yfinance`） |

## 二、核心在役子系统与新工具链

1. **221 细池纯赛道前视镜与反相关买卖点引擎（`sim-portfolio/backtests_astock2/l3_track_analyst_prod/`）**：
   - 真源脚本：`run_daily_l3_track_analyst.py`、`l3_packet_builder.py`、`rd074_sources.py`、`prompt_and_parser.py`、`history_ledger.py`、`anti_corr_radar.py`、`entry_action_grader.py`；目录全部清零 `iterrows` 与裸 `pd.read_parquet`（统一 Polars streaming 下推 + NumPy 零 pivot 直散 + SFC 30日分块，数据流峰内存 `745 MB`、`09:26` 竞价 `478 MB`、`diff=0`）。
   - 分类与决策契约：严格对齐 `sim-portfolio/data/mainline_master/l3_core_pools_latest.json` 7 大类/32 L1/221 L3；`09:26` 只输出二元 `能买` / `先等`（433日全量验真），并维护 `dip_watch_queue.json`（3日内先跌后收阳 `>+0.3%` 企稳重接）与 `hold_watch_queue.json`（盈利 `>=4%` 遇对手盘超额 `>=+1.0%` 卖半、连 2 日破 MA5 清仓）。
2. **政策底与国家队监控（`sim-portfolio/backtests_astock2/csrc_policy_model/`）**：
   - `run_policy_daily_eod_sync.sh` 串行驱动 `csrc_national_team_monitor.py`、`auto_policy_news_ingest.py`、`policy_polymarket_ingest_v2.py`、`policy_polymarket_board.py`、`run_tool1_waterpool_regime_dashboard.py` 与 `refresh_mainline_wave_elo_daily.py`。
   - 工程加固：全目录 15 文件 27 处 `iterrows` 已清零（`diff=0`）；`auto_policy_news_ingest.py` 接入 `infra/async_http_client.py`（HTTP/2 并发提速 `3.47x`）与 `infra/web_clean_fetch.py`，并加 **P0 防丢段硬锁**（对比 BS4 完整容器 `cnt_bd` 与清洗结果强制取更完整正文，零丢失政策段落）。
3. **零降质确定性与 5m 仓库工具链（`sim-portfolio/backtests_astock2/tools/` 与 `sim-portfolio/scripts/`）**：
   - `sim-portfolio/backtests_astock2/tools/astock_tape_probe.py`：A 股零估值行情探针（只看催化、位置、竞价、容量与弹性）。
   - `sim-portfolio/backtests_astock2/tools/cn_5m_warehouse_duckdb.py`：全 A 2 年 5m 分片仓库 DuckDB 虚拟视图（`bars_5m` / `bars_5m_active` 过滤停牌 `close=0`）+ Pandera 防 BaoStock `10,000/20,000` 行静默截断校验 + `infra/parallel_compute_policy.py` M5 自适应多核调度。
   - `sim-portfolio/backtests_astock2/tools/astock2_deterministic_pack.py`：零 LLM 赛道日度广度快照 + 5m 仓库健康 CLI（约 `0.57s / 294 MB / stdout <= 2KB`），只写入 `infra/isolated_cache_hub.py` 的 `domain="ashare"` 物理隔离缓存（零估值字段，供 A 股三席复用，物理隔离 `us` 域）。
   - `sim-portfolio/backtests_astock2/tools/astock2_pit_corpus_search.py`：基于 `infra/local_hybrid_search.py`（`domain="ashare"`, `astock2_community_policy`）的近 2 年 ZSXQ/TGB/政策 PIT 检索定位器；**P0 硬锁**：仅作文档定位器，严禁以片段替代原文，任何结论必须经 `--get-full <doc_id>` 或直读源 Parquet 核对完整未截断原文。
   - `sim-portfolio/scripts/build_full_a_5m_2y_warehouse.py`：断点续传 5m 全库拉取脚本，BaoStock 并发硬锁 `<= 4`、超时 `120s` 且写入前强制核对行数与截止日；**严禁任何换 IP 或代理方式绕过黑名单**。
4. **82 赛道主线、Wave Elo、总账与大宗期货**：
   - 主线与波段真源：`sim-portfolio/data/mainline_master/`（`SCHEMA_CONTRACT.json`、`all_a_mainline_pit_5y.parquet`、`all_a_mainline_live_master.parquet`、`stock_wave_elo_pit_5y.parquet`、`buwen_mainline_overrides.json`），命令行入口 `mainline_master_ops.py`、`stock_subsector_kb_ops.py`、`sector_playbook_calc.py`。
   - 策略机器总账：`sim-portfolio/data/astock2_strategy_catalog.json` + `sim-portfolio/scripts/astock2_catalog_ctl.py`；大宗期货与短线协作：`scripts/feishu_commodities_slice_hub.py`、`live_daily_question_builder.py`、`score_3to4_v31_card.py`、`sync_attention_factors_pit.py`。

## 三、P0 零降质与共享运维硬锁

1. 共享基建规范（重回测锁、原子写、节假日门、缓存隔离与代码门禁）统一遵循 `docs/90_内部_给Claude读/MANUAL_MAIN_INFRA_AND_OPS.md` 与 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`；凡新建或改动脚本必过 `python3 infra/auto_code_gate.py <文件>` 且保持策略输出 `diff=0`。
2. `2026-12-19` P0 质量与合规硬红线：① 只保留 100% 零质量损失纯提速，严禁牺牲完整度；② 严禁只看标题/检索片段不读政策或公告完整原文；③ `rtk` 严禁用于压缩回测数值表、验收报告与报错栈；④ 永久严禁任何脚本或 agent 访问小红书（`xiaohongshu.com` / `xhs`）。
3. 飞书知识库清单：`sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json` 与 `sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`，改稿遵循局部精准更新。

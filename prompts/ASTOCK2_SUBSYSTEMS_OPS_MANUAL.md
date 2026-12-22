<!--
Status: ACTIVE
Owner: astock2
Trigger: 维护 221 细池赛道前视镜、每日主线Top5、政策底同步、知识星球主题、5m仓库与工具链、82赛道/Wave Elo 或大宗期货定时任务时必读
CodeGate: sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.py
Last-Verified: 2026-12-22
-->

# astock2 在役生产子系统与工具链运维手册（L1）

本手册覆盖 `astock2` 现役全部生产定时任务、221 赛道与分赛道选股、国家队救市监控、子行业知识库契约及零降质工程工具链；共享基础设施（32G 内存锁 `infra/heavy_backtest_lock.py`、工具检索 `infra/find_tool.py`、跨席能力清单 `docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md`、原子写、离线缓存与 `auto_code_gate`）统一交叉引用 `PLATFORM_CAPABILITY_ROUTER.md` 与 `MANUAL_MAIN_INFRA_AND_OPS.md`。

## 一、全量在役定时节拍与脚本真源总表

| 定时任务 plist / 常驻排期 | 实际排期（CST） | 入口脚本 | 核心产出与边界 |
|---|---|---|---|
| `~/Library/LaunchAgents/com.claude.astock2-l3-track-analyst.plist` | 工作日 `21:20`（盘后初版+30日结算）、`09:10`（隔夜更新+派单 `research`）、`09:26`（G8-V2 三档竞价定稿） | `sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.sh` | 221 细池赛道前视镜 + G8-V2 六柱 S/A/B 分档 + 分赛道 Top-3 插件/兜底 + 自动记账（零老 L / 零估值）；前台同步配有 `09:12`、`09:26`、`21:23` 三条常驻推送；原 `L5.4` 定时已停并归档 |
| `~/Library/LaunchAgents/com.claude.astock2-daily-theme-top5.plist` | 工作日 `09:27` 与 `15:05`（错峰避让 09:25 竞价） | `sim-portfolio/backtests_astock2/daily_theme_top5_journal/run_daily_theme_top5.sh` | 写 `latest_news_catalyst.json`（经 `cn_trading_calendar.py` 节假日门与 PID 原子写） |
| `~/Library/LaunchAgents/com.claude.astock2-policy-daily-sync.plist` | 工作日 `19:45` | `sim-portfolio/backtests_astock2/csrc_policy_model/run_policy_daily_eod_sync.sh` | 刷新政策事件/国家队面板与 `refresh_mainline_wave_elo_daily.py` |
| `~/Library/LaunchAgents/com.claude.zsxq-intraday-sync.plist` | 交易日 `08:58` 盘前 + 盘中/盘后滚动 | `sim-portfolio/scripts/zsxq_l47_daily_refresh.py` | 增量刷新 `zsxq_pit_theme_overlay.parquet` 与隔夜星球语料 |
| `~/Library/LaunchAgents/com.newsdashboard.commoditiesslice.plist` | 每日 `07:55` 与 `16:10` | `scripts/feishu_commodities_slice_hub.py` | 大宗商品与期货飞书切片看板（外盘走 `yf`，A 股与国内期货严禁 `yfinance`） |

## 二、核心在役子系统与新工具链

1. **221 细池赛道前视镜 + G8-V2 三档 + 分赛道 Top-3 选股（`sim-portfolio/backtests_astock2/l3_track_analyst_prod/`）**：
   - 真源脚本：`run_daily_l3_track_analyst.py`、`l3_packet_builder.py`、`rd074_sources.py`、`prompt_and_parser.py`、`history_ledger.py`、`anti_corr_radar.py`、`entry_action_grader.py`（G8-V2 六柱 S/A/B 三档 + 等权 5 柱跟踪 + 共振副线 + 定稿排版器）、`live_forward_ledger.py`（`09:26` 自动记账、`eod` 结算 `120 bps` 并生成 `latest_30d_table.md`）、`sector_stock_picker.py`（注册表 `sim-portfolio/backtests_astock2/l3_track_analyst_prod/sector_pickers/registry.json` 路由 `robotics_v2.py` / `daxiaofei_v1.py` / `jiadian_chuhai_v1.py` + 无插件赛道零估值流动性兜底前 3）。
   - 分类、派单与定稿契约：严格对齐 `sim-portfolio/data/mainline_master/l3_core_pools_latest.json` 7 大类/32 L1/221 L3；每日 `09:10` 自动将前 3 板块幂等派单给 `research` + `astock3` 走完整全 A 筛选、LOO 校验、飞书双轨更新与入库（严禁自动打开同花顺；Buwen 要求点开时用 `sim-portfolio/scripts/ths_recent_browse.py`）；`09:26` / `21:23` 前台报告严格按「当日 1/2/3 名加粗标题 + 无表头 HTML `<table><tbody>` 3 行个股表 + 6 柱一行 + 过去 30 个交易日直接展开保留表头」输出。
2. **国家队救市监控与政策底（`sim-portfolio/backtests_astock2/csrc_policy_model/`）**：
   - 唯一标准单入口：`sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py`（默认全量 22 宽基+16 权重+4 期指+3 层机构赎回+10 日资金流 Markdown 看板及完整性自检，支持 `--timeline` 查逐分钟/5 分钟扫货脉冲、`--json`、`--verify-only`），完整规范见 `sim-portfolio/backtests_astock2/NATIONAL_TEAM_RESCUE_MONITOR_MANUAL.md`；底层引擎为 `csrc_national_team_monitor.py`、`csrc_v3_rescue_scorer.py`（盘中已补齐 5m 跨队脉冲与二队全池冷门壳放量分）、`csrc_rescue_report_fmt.py`。
   - 事故硬拦截：`~/.claude/hooks/capability_router_hook.py` 与 `~/.claude/hooks/role_rules/rules_astock2.py` 已硬拦截任何手写 `qt.gtimg.cn` 查宽基 ETF 临时脚本，严禁拿半天成交量直接除以全天均值。
   - 盘后同步：`run_policy_daily_eod_sync.sh` 串行驱动国家队监控、`auto_policy_news_ingest.py`（HTTP/2 + BS4 防丢段硬锁）、`policy_polymarket_ingest_v2.py`、`policy_polymarket_board.py`、`run_tool1_waterpool_regime_dashboard.py` 与 `refresh_mainline_wave_elo_daily.py`。
3. **零降质确定性与 5m 仓库工具链（`sim-portfolio/backtests_astock2/tools/` 与 `sim-portfolio/scripts/`）**：
   - `sim-portfolio/backtests_astock2/tools/astock_tape_probe.py`：A 股零估值行情探针（只看催化、位置、竞价、容量与弹性）。
   - `sim-portfolio/backtests_astock2/tools/cn_5m_warehouse_duckdb.py`：全 A 2 年 5m 分片仓库 DuckDB 虚拟视图（`bars_5m` / `bars_5m_active` 过滤停牌 `close=0`）+ Pandera 防 BaoStock `10,000/20,000` 行静默截断校验 + `infra/parallel_compute_policy.py` M5 自适应多核调度。
   - `sim-portfolio/backtests_astock2/tools/astock2_deterministic_pack.py`：零 LLM 赛道日度广度快照 + 5m 仓库健康 CLI（约 `0.57s / 294 MB / stdout <= 2KB`），只写入 `infra/isolated_cache_hub.py` 的 `domain="ashare"` 物理隔离缓存（零估值字段，供 A 股三席复用，物理隔离 `us` 域）。
   - `sim-portfolio/backtests_astock2/tools/astock2_pit_corpus_search.py`：基于 `infra/local_hybrid_search.py`（`domain="ashare"`, `astock2_community_policy`）的近 2 年 ZSXQ/TGB/政策 PIT 检索定位器；**P0 硬锁**：仅作文档定位器，严禁以片段替代原文，任何结论必须经 `--get-full <doc_id>` 或直读源 Parquet 核对完整未截断原文。
   - `sim-portfolio/scripts/build_full_a_5m_2y_warehouse.py`：断点续传 5m 全库拉取脚本，BaoStock 并发硬锁 `<= 4`、超时 `120s` 且写入前强制核对行数与截止日；**严禁任何换 IP 或代理方式绕过黑名单**。
4. **82 赛道主线、子行业知识库契约、独立五板协作与大宗期货**：
   - 主线与波段真源：`sim-portfolio/data/mainline_master/`（`SCHEMA_CONTRACT.json`、`all_a_mainline_pit_5y.parquet`、`all_a_mainline_live_master.parquet`、`stock_wave_elo_pit_5y.parquet`、`buwen_mainline_overrides.json`），命令行入口 `mainline_master_ops.py`、`sector_playbook_calc.py`。
   - `stock_subsector_kb` 刷新契约（对齐 `infra/data_contracts.json`）：真源 `sim-portfolio/data/stock_subsector_kb.json`，由 `astock2` 维护、供 `astock`/`astock3`/`research` 消费，**周度刷新硬线 `max_age_hours = 192`**，统一经 `sim-portfolio/scripts/stock_subsector_kb_ops.py` 原子读写并带锁防并发破坏。
   - 独立五板跨席核查（2026-12-17 铁律）：配合 `astock` 的 `astock_mac.astock2_resonance.annotate_stock_astock2_track()`，凡独立五板候选（尤其吃监管函）推送前由 `astock2` 核实 221 细池真实产业板块属性并明示给 Buwen。
   - 策略机器总账与大宗期货：`sim-portfolio/data/astock2_strategy_catalog.json` + `sim-portfolio/scripts/astock2_catalog_ctl.py`、`scripts/feishu_commodities_slice_hub.py`、`live_daily_question_builder.py`、`score_3to4_v31_card.py`、`sync_attention_factors_pit.py`。

## 三、P0 零降质与共享运维硬锁

1. 共享基建规范（重回测包 `infra/heavy_backtest_lock.py`、原子写、节假日门、缓存隔离与代码门禁）统一遵循 `docs/90_内部_给Claude读/MANUAL_MAIN_INFRA_AND_OPS.md` 与 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`；凡新建或改动脚本必过 `python3 infra/auto_code_gate.py <文件>` 且保持策略输出 `diff=0`。
2. `2026-12-22` P0 质量与合规硬红线：① A 股非 ST 标的严禁因亏损/连亏/负毛利屏蔽出池或剔除；② 汇报进度只报已完/总数、当前步与实测速度，严禁画饼式 ETA；③ 严禁只看检索片段不读政策或公告完整原文；④ `rtk` 严禁用于压缩回测数值表与报错栈；⑤ 严禁任何脚本或 agent 访问受禁第三方社交站点（由 `capability_router_hook.py` 硬拦截）。
3. 飞书双轨硬锁：任何赛道池飞书更新必须走 `sim-portfolio/scripts/feishu_l3_dual_track_sync.py`（局部手术 + 蓝字与下划线 Dual Guard，严禁整页覆写）；知识库索引见 `sim-portfolio/backtests_astock2/feishu_v3_long_term_docs_20261202/feishu_v3_long_term_manifest.json` 与 `sim-portfolio/backtests_astock2/feishu_master_docs_20261116/feishu_master_manifest.json`。

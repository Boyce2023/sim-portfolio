<!--
Status: ACTIVE
Owner: us
Trigger: 新建或恢复 us 会话、查美股机器真源与现役定时脚本时必读
CodeGate: infra/verify_manuals.py
Last-Verified: 2026-12-10
-->

# 美股慢账系统交接入口（纯 SSOT 指针版）

只留主权边界与机器真源指针，不手写动态持仓、净值或旧版本名。

## 一、主权与改仓红线
- 账户重置本金 `1,000` 万美元（基准日 `2026-11-06` 收盘：`SPY 735.29` / `QQQ 656.10`），由 Buwen 全权接管，永久冻结自动调仓与 Railway 推送。
- 仅当 Buwen 本轮明示「执行」或「go」时，方可调 `sim-portfolio/scripts/execute_trade.py` 记账。
- 实时持仓、现金与杠杆一律直读 `sim-portfolio/portfolio_state.json`（衍生只读视图 `sim-portfolio/session_view_us.json`；涨跌按净值相对 `1,000` 万实算）。

## 二、现役文档与机器真源（SSOT）
- 策略准则：`sim-portfolio/strategy_us.md`
- 活认知与时间口径：`memory/buwen_us_stock_brain.md`（商业模式偏好仅作风险标签，不屏蔽硬件与海外龙头）
- 论点与证伪：`sim-portfolio/config/us_thesis_invalidation.json`
- 研究基本面库：`sim-portfolio/data/us_research_verdicts_ssot.json`
- V4 实盘与周报：`sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv`、`sim-portfolio/data/us_v4_live/weekly_v4_portfolio_peer_brief.md`
- 三行决策卡：`sim-portfolio/data/t19_verdicts.jsonl`
- 行情与财务健康：`sim-portfolio/data/us_data_health_status.json`、`sim-portfolio/data/us_fundamentals_health_status.json`、`sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_incremental_post_20261109.parquet`
- 盘外异动队列：`sim-portfolio/data/research_refresh_queue.jsonl` `[runtime-created]`
- 飞书财报空间：《财报纪要 / 2026Q3 财报季专区》ID `7702350621394947083`

## 三、现役脚本与定时任务
- 全时段取价：`sim-portfolio/scripts/us_market_utils.py`（非正盘调 `fetch_us_23x5_live_quotes()`，美东 `20:00 至 21:00` 休市 1 小时）
- 日更行情雷达：`sim-portfolio/scripts/us_daily_data_sync.py`（`com.claude.us-daily-sync.plist`）
- 周更基本面与 V4：`sim-portfolio/scripts/us_ops/us_fundamentals_sync.py`（`com.claude.us-fundamentals-sync.plist`，含 `--refresh-xbrl --refresh-v4`）
- 反处置盲审：`sim-portfolio/scripts/us_thesis_review.py`
- Polymarket 预警：`sim-portfolio/scripts/us_ops/us_polymarket_sentinel.py`（`com.claude.us-polymarket-sentinel.plist`，每 30 分钟扫财报前利空突跌与重仓治理/FOMC 大盘，仅提醒不交易）
- 遗留守护：`com.claude.us-sentinel-daemon.plist` 与 `com.claude.us-morning-rebalance.plist` 禁擅自卸载，仅静默监控零下单。

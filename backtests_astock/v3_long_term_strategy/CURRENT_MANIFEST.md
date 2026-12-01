# `V3.0 长线策略` 领地唯一真源清单（CURRENT_MANIFEST · 2026/11/30 日常化终版）

* **正式定位**：A 股长线三策略双槽 `50/50` 并行终版，与 V22.0 游资打板策略物理隔离，各自独立运行。
* **双槽 `50/50` 架构**：槽 1（`50%`）运行 `政策 V3`（门槛 `>= 133`，最长 `20` 交易日）+ `轮动 V3`（门槛 `>= 91`）；槽 2（`50%`）运行 `主升浪 V3`（门槛 `>= 118`）；同日空仓按 `A3b` 超额分差竞价，持仓互不强抢。
* **增量数据底座**：`v3_data_feed.py` 基于 `a_daily.parquet` 最新交易日流式算完纯量价筹码特征，增量抓取东财研报、美股篮子、CNINFO 公告与社区舆情，显式记录逐源状态。
* **每日收盘与实盘账本**：`v3_daily_pipeline.py` 与 `v3_live_state.json` 于周一至周五 `19:55` 自动跑分、输出 `latest_eod_report.json` 与 `latest_eod_candidates.csv`，仅在触发买卖或关键源异常时推送飞书。
* **每日竞价实扫**：`live_auction_scan.py` 于周一至周五 `09:25` 读 `latest_eod_report.json`，无单静默秒退，有单按第 1 名向下核验涨停、高开红线与深水警示后推送。
* **双常驻后台**：两份 Mon 至 Fri `LaunchAgents`（`19:55` 收盘扫描 + `09:25` 竞价实扫）独立常驻运行，不依赖 VS Code；总封板与零会计审计入口为 `run_v3_long_term_seal.py`。
* **手册与历史档**：`V3_0_SCORECARD_MANUAL.md`、`monday_20261130_v3_action_card.md`、`v3_all_5y_trade_lists.md`、`summary.json` 及 5 份近 5 年成交明细 CSV。
* **唯一硬约束**：纯量价资金结构与事件驱动，零三表会计指标、零人工限高与静止过滤；所有价格来自 `a_daily` 前复权体系。

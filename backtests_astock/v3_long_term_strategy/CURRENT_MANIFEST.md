# `L4.7` 长线全仓终版唯一真源清单（CURRENT_MANIFEST · 2026/12/04 正式定版）

* **正式定位**：A 股长线全仓终版 **`L4.7`**（方案 A 完整合体），在 `L4.6.1` 五大核心模块之上，正式封装 `4` 项零作用减法、知识星球反向排坑（`5` 日风险提示避坑 + 近 `90` 日极度拥挤 `140` 档避险，带断更自动放行保护）、温和轮动狭义消费排第 `1` 名整天空仓（不顺延买第 `2` 名）、以及杰普特式空仓大盘普跌带砸灵活补买（`T+2` 正式入单仓队列），`100%` 全仓轮动。
* **终版绩效与轻量化五项硬核验**：近 `5` 年复利 **`720.72` 倍**（双边 `120 bps` **`350.76` 倍**、去前 `3` 笔 **`183.42` 倍**），近 `4` 年 **`300.84` 倍**，近 `3` 年 **`29.66` 倍**（超沪深 300 `+2847.1%`），近一年半 OOS（样本外）**`7.14` 倍**（`120 bps` **`6.07` 倍**，超沪深 300 **`+610.5%`**），最大回撤压至 **`24.78%`**，Calmar（卡尔玛）**`8.30`**，胜率 **`77.8%`**；`2024` 年底截断零误差。
* **空仓大盘带砸补买（T+2 正式规则）**：仅当空仓、冷静期过且当日无正常新信号（非消费空仓日）时，若昨日非弱托底第 `1` 名今日开盘至收盘跌超 `4%` 且全市场涨家比低于 `30%`（历史 `18` 次胜率 `88.9%`、均赚 `+12.02%`），自动生成次日 `09:25` `BUY_T2_CATCHUP` 买单（甜区 `-5%` 至 `+4.5%`，平高开胜率 `78.6%` 优于低开 `57.7%`）。
* **独立只读外层参考**：`apply_buwen_macro_overlay()`（宏观认知叠加）与 `check_boc_defense_switch()`（银行防守切换提示）。
* **核心脚本与定时任务**：`l46_rules.py` + `l41_live_engine.py` + `l41_theme_taxonomy.py` + `v3_daily_pipeline.py`（`20:30` / `08:35`）+ `live_auction_scan.py`（`09:25`）；`v3_live_state.json` 当前为干净空仓 `CASH`。
* **新增日更数据源（交 `astock3`，断更自动放行不阻塞）**：`sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet` 与 `sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet`。
* **文档与运维交接**：飞书终版手册 `https://my.feishu.cn/wiki/YJKvwE9wSiPSVmkfJd8cNTIpnmc`；总合成表 `sim-portfolio/backtests_astock2/l47_grand_synthesis_20261204/grand_synthesis.csv`；运维交接 `L46_OPS_DATA_HANDOFF_FOR_ASTOCK3.md`。
* **历史备份与回滚**：`L4.6.1` 切前备份于 `~/.claude/nexus/backups/2026-12-04/v3_long_term_strategy_l461_pre_l47/`；`L4.6` 与 `L4.5` 备份均完整留存。

<!--
Status: COLD_REFERENCE
Owner: research
Trigger: 历史早期研究笔记模板参考（已被STANDARD_MANUAL_*与双本账手册取代，非开机必读）
CodeGate: none
Last-Verified: 2026-12-22
-->

# Daily Review YYYY-MM-DD

> **数据真源**：`sim-portfolio/portfolio_state.json`（唯一持仓 SSOT）+ 美港股 `yf` + A 股 `astock_data_layer`（严禁 `yfinance` 取 A 股）
> **双本账隔离**：A 股走 `sim-portfolio/strategy_astock.md`（纯机械账，非 ST 严禁因连亏/亏损屏蔽）；美股走 `sim-portfolio/strategy_us.md`（慢账，程序已切除价格止损，只看基本面证伪三问）。

## 市场环境
[1 至 3 句大白话结论先行：VIX 方向 / 美债利率 / 风险偏好 / A 股情绪。]

## 组合表现

| 市场 | 总资产 | 初始资本 | 今日 P&L | 今日 % | 累计 P&L | 累计 % | 现金 % | 杠杆 |
|---|---|---|---|---|---|---|---|---|
| A 股 (CNY) | | | | | | | | |
| US (USD) | | | | | | | | |

**基准对比（D15 必须减同期基准报净超额）**：

| 指数 | 今日 % | 累计 % | 组合净超额 |
|---|---|---|---|
| SPY | | | |
| QQQ | | | |
| 沪深 300 | | | |

## A 股持仓（从 `portfolio_state.json` 动态读取，按 `strategy_astock.md` 执行）

| 标的 | 代码 | 股数 | 成本价 | 收盘 | 今日 % | 市值 | 累计 P&L | 仓位 % | 规则状态 |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |

## US 持仓（从 `portfolio_state.json` 动态读取，按 `strategy_us.md` 慢账复核，无价格止损）

| 标的 | 股数 | 成本价 | 收盘 | 今日 % | 市值 | 累计 P&L | 仓位 % | F9 Tier | 基本面证伪线 |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |

## 今日交易与复盘

| 时间 | 市场 | 操作 | 标的 | 股数 | 价格 | 触发依据 |
|---|---|---|---|---|---|---|
| | | | | | | |

- **美股新建仓前置检查**：已完成 `docs/90_内部_给Claude读/STANDARD_MANUAL_SINGLE_STOCK_RESEARCH.md` 研究、40% Bear Case 过滤、`G1` 至 `G4` `PEG` 校验与 `T19` 三行卡交接；未经用户本轮明确授权禁调交易脚本（`T0`）。
- **做对了 / 做错了 / 规则冲突**：只写事实与证据，新数据推翻旧结论第一句直接承认。

## 研究线索与明日催化

| 时间 (CST / ET) | 事件 | 影响标的 | 核对项 |
|---|---|---|---|
| | | | 财报 BMO/AMC 以 `8-K` 与会议原日为准 |

- **待刷新过时模型**：读 `sim-portfolio/data/us_stale_model_priority_latest.json`（`P0` 至 `P4` 队列）。
- **A 股板块过池**：读 `sim-portfolio/scripts/sector_review_runner.py`（严禁因亏损屏蔽非 ST，单条一次给齐）。

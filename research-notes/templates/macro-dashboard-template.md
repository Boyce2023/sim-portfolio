<!--
Status: COLD_REFERENCE
Owner: research
Trigger: 历史早期宏观仪表盘模板参考（已被STANDARD_MANUAL_*取代，非开机必读）
CodeGate: none
Last-Verified: 2026-12-22
-->

# 宏观研判 [YYYY-MM-DD]

> **数据来源**：`fred_macro_series`（`personal-suite` MCP）+ `dataskretch/scripts/macro_hard_data.py` + `yf macro`（A 股指数与人民币联动走 `astock_data_layer`，严禁 `yfinance` 取 A 股）。

## 关键指标快照

| 指标 | 当前值 | 较上周 | 较上月 | 方向 | 对现持仓影响 |
|---|---|---|---|---|---|
| **VIX** | | | | | |
| **DXY** | | | | | |
| **UST 10Y** | | | | | |
| **UST 2Y** | | | | | |
| **10Y 减 2Y 利差** | | | | | |
| **WTI 原油** | | | | | |
| **黄金** | | | | | |
| **BTC** | | | | | |
| **SPY / QQQ** | | | | | |
| **沪深 300** | | | | | |
| **USDCNY** | | | | | |

## 30 天内关键宏观事件

| 日期 (CST / ET) | 事件 | 影响方向 | 对应持仓 |
|---|---|---|---|
| | FOMC 会议 / 声明 | | 从 `portfolio_state.json` 读取 |
| | CPI / 非农 | | |
| | 财政部拍卖 / 政策窗口 | | |

## 情景推演（只写有用信息，不求凑满四格）

| 情景 | 触发条件 | 对持仓的一阶/二阶影响 | 动作 |
|---|---|---|---|
| 基础 | | | |
| 再通胀 / 高利率 | | | |
| 衰退 / 避险 | | | |

## 对当前持仓的三层含义（Q5）
1. 一阶发生了什么：[直接事实与官方来源]
2. 二阶对持仓的影响：[按 `sim-portfolio/portfolio_state.json` 实时持仓逐项映射，严禁写死过期个股]
3. 三阶该做什么：[遵守双本账隔离：A 股纯机械 `strategy_astock.md`，美股慢账 `strategy_us.md` 无价格止损]

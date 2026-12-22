<!--
Status: COLD_REFERENCE
Owner: research
Trigger: 历史早期研究笔记模板参考（已被STANDARD_MANUAL_SINGLE_STOCK_RESEARCH.md取代，非开机必读）
CodeGate: none
Last-Verified: 2026-12-22
-->

# {TICKER} {Company Name} | Research Note

> 现役正式个股研究一律走 `docs/90_内部_给Claude读/STANDARD_MANUAL_SINGLE_STOCK_RESEARCH.md`（9 路 `Model="pro"` DAG，默认只交飞书图文与 Excel）。本页仅作轻量单票备忘参考。

## Profile
- **Sector**:
- **Market Cap**: （美港股走 `yf`，A 股走 `astock_data_layer`，严禁 `yfinance` 取 A 股）
- **F9 Tier**: T1 / T2 / T3 / T4（`Bear Case > 40%` 直接 `T4/D` 排除做多）
- **Position Status**: HELD / WATCHLIST / EXITED / EXCLUDED（非 ST A 股严禁因连亏/亏损屏蔽）
- **Book Rule**: 美股走 `sim-portfolio/strategy_us.md`（慢账，程序已切除价格止损，只看基本面证伪三问）

## Judgment History
> 每次分析先读此表。新数据与旧结论冲突时，第一句话直接承认冲突并修正。

| Date | Price | Conclusion | F9 Tier | Key Change |
|---|---|---|---|---|
| YYYY-MM-DD | $XXX | ... | T1/T2/T3/T4 | what changed |

## Current Thesis
- **One-liner**: （预期差赌点一句话）
- **Catalyst**: [date + event，事件日以 8-K/会议原日为准]
- **Bear Case**: [downside %] → F9 Tier: T1 / T2 / T3 / T4（`<= 40%` 过门）
- **Falsification Trigger**: [量化基本面证伪条件，美股不设价格止损]

## Key Metrics (D8 合规)
> `PEG` 为美股唯一主标尺，`Fwd PE` 严禁单用；`G` 必标来源（`G1` 指引 / `G2` 长协订单 / `G3` TTM / `G4` 产业链）。卖方一致预期与目标价严禁作估值论据。

| Metric | Value | Source | Date |
|---|---|---|---|
| Fwd PE | | `yf` / `sec-edgar` MCP | |
| PEG (`G1` 至 `G4` 来源) | | | |
| EV/EBITDA | | | |
| Rev Growth YoY | | | |
| FCF minus SBC | | | |
| Gross Margin | | | |

## Price & Thesis Timeline

| Date | Price | Event | Note |
|---|---|---|---|
| YYYY-MM-DD | $XXX | Review / Catalyst / Earnings | ... |

## Lessons
-

## Next Review Trigger
- [事件 / 财报披露日 / 量化基本面证伪线]

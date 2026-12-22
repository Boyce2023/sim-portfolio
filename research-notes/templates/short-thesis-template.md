<!--
Status: COLD_REFERENCE
Owner: research
Trigger: 历史早期做空笔记模板参考（已被STANDARD_MANUAL_SINGLE_STOCK_RESEARCH.md取代，非开机必读）
CodeGate: none
Last-Verified: 2026-12-22
-->

# SHORT: [TICKER] [YYYY-MM-DD]

> **正式重研入口**：涉及深度研究与财务建模一律执行 `docs/90_内部_给Claude读/STANDARD_MANUAL_SINGLE_STOCK_RESEARCH.md`。严禁将卖方目标价或一致预期作估值论据（`D8`）。数据取自 `sec-edgar` MCP 与 `yf`（A 股走 `astock_data_layer`，禁 `yfinance`）。

## Bear Thesis（一句话）
> [财务、供给或商业恶化的具体因果链，不能只写「感觉贵」]

## 核心催化与错位点
| 项目 | 内容 |
|---|---|
| 核心催化剂 | [具体事件] |
| 催化剂原日（`8-K` / 会议原日） | [YYYY-MM-DD] |
| 市场未定价的错位 | [量、价、毛利或会计口径哪一步错了] |

## 定量核验（扣全额 `SBC` 与一次性项目）
| 指标 | 数值 | 来源 / 日期 |
|---|---|---|
| 当前价 | | `yf` |
| Bull Case 上行风险 % | | |
| GAAP 净利 vs Non-GAAP 差异 | | 查附注一次性项与 `SBC` |
| FCF minus SBC | | |
| 营收 / 毛利率趋势 | | |
| Short interest / Days to cover | | |

## 财务质量与结构性弱点
1. [可核验的财务或客户集中度弱点]
2. [供给扩张、降价或技术替代证据]
3. [治理或资本配置污点（历史配售、关联交易、减持性质 `P/S` vs `F`）]

## 历史类比（必列至少 2 条失效边界）
| 历史类比 | 像在哪 | 失效边界 |
|---|---|---|
| | | |

## 风险与风控检查
- [ ] 已查 `sec-edgar` MCP `10-K`/`10-Q`/`8-K`/`Form 4` 一手原件
- [ ] 跨口径对比对齐四问（时间、范围、单位、来源级别）
- [ ] 已核查 Squeeze 风险（Short interest、流动性、潜在利多催化）
- [ ] 差异与缺口如实标注「无公开数据」，未强行凑平
- [ ] 未经本轮明确授权不执行任何交易（`T0`）

## 结论（待 PM 拍板）
- **判断**：做空候选 / PASS
- **证伪与认错条件**：[具体数据触发线]

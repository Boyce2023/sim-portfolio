<!--
Status: COLD_REFERENCE
Owner: research
Trigger: 历史早期研究笔记模板参考（已被STANDARD_MANUAL_*取代，非开机必读）
CodeGate: none
Last-Verified: 2026-12-10
-->

# SHORT: [TICKER] — [YYYY-MM-DD]

> **方向**: 做空 | **状态**: RESEARCH / READY / PASS
> **分析师**: Remote Agent | **审核**: Buwen Deng

---

## Bear Thesis (一句话)
> [为什么这只股票会跌？一句话，不能是"感觉贵"]

---

## 为什么现在做空

| 项目 | 内容 |
|------|------|
| 核心催化剂 | [具体事件] |
| 催化剂日期 | [YYYY-MM-DD] — 必须30天内 |
| 已price in程度 | [卖方覆盖X/X看空，共识PT $X vs 现价 $X] |
| 做空edge | [市场错在哪里？] |

---

## 定量分析

| 指标 | 数值 | 来源/日期 |
|------|------|---------|
| 当前价 | $ (yf实时验证) | yf price [TICKER] / [日期] |
| 空头目标价 | $ (-X%) | |
| **反向止损价** | **$ (+15% = $X)** | **超过止损立即平仓** |
| Bull case upside risk% | X% | **⚠️ >20% = 不做空（硬规则）** |
| GAAP P/E | x (vs 行业均值 Xx) | |
| non-GAAP P/E | x | |
| GAAP vs non-GAAP差距 | X% | [是否有费用操纵迹象?] |
| FCF yield | % | |
| Revenue growth (YoY) | % → % (加速/减速) | |
| Short interest | X% of float | |
| Days to cover | X天 | [Squeeze风险评估] |

---

## 关键数据点

### 财务质量检查
| 项目 | 数值 | 信号 |
|------|------|------|
| GAAP vs non-GAAP P/E差距 | | 红旗/正常 |
| FCF yield | | 红旗/正常 |
| Revenue growth trend | | 加速/减速/停滞 |
| Gross margin trend | | 扩张/收缩 |
| Guidance vs Consensus gap | | 超预期/不及 |
| 卖方目标价 vs 现价 | | 上行/下行空间 |

### 结构性弱点
1. [弱点1: 具体、可量化]
2. [弱点2]
3. [弱点3]

---

## 类比攻防 (F5 — 做空版)

| 历史类比 | 类似点 | 差异点 (可能失效原因) |
|---------|-------|-----------------|
| [类比1 — 曾经做空成功案例] | | |
| [类比2] | | |

---

## 做空检查表

- [ ] Thesis够强 (不是"感觉贵"，有具体财务/运营恶化证据)
- [ ] 催化剂30天内有明确日期
- [ ] Bull case upside risk < 20% (硬规则)
- [ ] 仓位 ≤ 10% (做空最大仓位)
- [ ] Short interest < 20% of float (squeeze风险可控)
- [ ] Days to cover < 5天
- [ ] 止损价已确认 (+15%反向止损)
- [ ] 不在财报前1天进场 (gap风险)
- [ ] 卖方共识目标价低于现价 (下行空间有支撑)
- [ ] 流动性检查 (ADV足够，不是小盘难平仓)

**做空资格**: 全部PASS才建仓 | 失败项: [列出]

---

## If-Then 操作预案

```
IF 催化剂触发(日期X, 事件Y) THEN 进场做空X股 @ 市价
IF 催化剂前价格上涨>5% THEN 不追，等回落再评估
IF 止损触发(+15% = $X) THEN 立即平仓，不等待
IF 目标价达到(-X% = $X) THEN 平仓一半，移止损至成本
IF 意外利多出现(合同/收购/业绩超预期) THEN 立即平仓
```

---

## 情景分析

| 情景 | 概率% | 价格区间 | 盈亏 |
|------|------|---------|------|
| Bear (thesis兑现) | % | $X - $X | +X% |
| Base (小幅下跌) | % | $X - $X | +X% |
| Bull (thesis错误) | % | $X - $X | -X% |
| 极端Bull (squeeze) | % | $X+ | -X%+ |

期望值 = [计算: 各情景概率×盈亏加权]

---

## 结论

**决策**: SHORT / PASS

| 项目 | 内容 |
|------|------|
| 建议仓位 | X% ($X) |
| 入场价区间 | $X - $X |
| 反向止损 | $X (+15%) |
| 目标价 | $X (-X%) |
| 持有期预期 | X天/X周 (事件驱动，不长持) |
| 催化剂有效窗口 | [YYYY-MM-DD] ± 5天 |

**一句话决策理由**: [填写]

---

*模板版本: v1.0 | 2026-05-18 | Bear case >20% upside risk = 硬否决*

# A股 Beta 投资 V1 公共底座（`common/`）使用说明

本目录为策略 1、策略 2、策略 3 共享的零财务、零估值、零未来函数公共评估与数据底座。

## 1. 产出文件清单

| 文件 | 用途 | 关键说明 |
|---|---|---|
| `policy_llm_source.json` | 政策大模型信号文件定位与口径说明 | 记录 268 列事件源 `master_events_v2_20261125.parquet` 与严格 `PIT（点时点）` 日频展开表 `w1b_daily_pit_panel_2016_2026.parquet` |
| `dragon_calendar_2020_2026.parquet` / `.csv` | 2020/01 至 2026/11 每月前 5 大龙头事件日历（共 83 个月、415 条） | 非 ST、非北交所、信号前 20 日均成交额 `>= 2` 亿，按当月首日开盘到末日收盘 `close / qfq_factor` 复权排序 |
| `recall_eval.py` | 龙头事件召回率评估脚本 | 支持命令行与 Python `import` 调用，输出整体及 2020 至 2026 分年召回率 |
| `trade_metrics.py` | 单笔持有期对标与真龙命中评估脚本 | 支持命令行与 Python `import` 调用，计算分位数、真龙命中（前 5%）、同期第 1 / 前 5 中位 / 前 20 中位及差距 |
| `build_common_base.py` | 底座缓存与日历构建脚本 | 从 `a_daily.parquet` 与 `a_delisted_daily.parquet` 构建内存映射缓存 `_cache/` 与龙头日历 |
| `WORKLOG.md` | 构建与验证日志 | 记录数据核验、参数决策、冒烟测试结果与下一步建议 |

## 2. `recall_eval.py` 用法

### 2.1 输入格式
交易清单 CSV 或 Parquet 至少包含三列：`ticker`、`entry_date`、`exit_date`（支持 `300308.SZ` 或 `300308` 简码，`YYYY-MM-DD` 日期）。在某自然月内持有该股满 5 个交易日（`entry_date <= d < exit_date`）即算抓到该月龙头事件。

### 2.2 命令行调用
```bash
/opt/homebrew/bin/python3.13 common/recall_eval.py \
  --trades path/to/trades.csv \
  --min-hold-days 5 \
  --out path/to/recall_result.json
```

### 2.3 Python `import` 调用
```python
import sys
sys.path.insert(0, "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/common")
from recall_eval import evaluate_recall

res = evaluate_recall("path/to/trades.csv", min_hold_days=5)
print(res["recall_rate_pct"], res["by_year"])
```

## 3. `trade_metrics.py` 用法

### 3.1 口径说明
1. 价格复权：统一使用 `adj = price / qfq_factor`（前复权除法，与 `a_daily.parquet` 的 `adj_close` 零误差一致）。
2. 收益计算：持仓区间 `[entry_date 开盘, exit_date 开盘]`，双向合计扣除千分之三（`fee_round_trip=0.003`）手续费。
3. 同期可买池：以 `entry_date` 盘前已知状态筛选非 ST（来自 `a_valuation_isst_pit_2015_2026.parquet` 的 `isST` 字段）、非北交所、信号前 20 个交易日均成交额 `>= 2` 亿且当日开盘有效成交的标的。
4. 真龙定义：单笔收益在同期可买池内分位数 `>= 95.0`（排名前 5%）。

### 3.2 命令行调用
```bash
/opt/homebrew/bin/python3.13 common/trade_metrics.py \
  --trades path/to/trades.csv \
  --fee-rt 0.003 \
  --out-json path/to/metrics.json \
  --out-csv path/to/metrics_trades.csv
```

### 3.3 Python `import` 调用
```python
import sys
sys.path.insert(0, "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/common")
from trade_metrics import evaluate_trades

res = evaluate_trades("path/to/trades.csv", fee_round_trip=0.003)
print(res["summary_2020_2026"])
```

## 4. 重要纪律提示

1. 历史名称仅作展示：`dragon_calendar_2020_2026` 里个别早年非 ST 龙头在 2025 或 2026 年被戴帽后名称带 `ST`（如 2024/08 的 `600811.SH` 当月 `isST==0`），`isST` 严格以历史当日 `PIT（点时点）` 标记为准，严禁用股票名称文本过滤历史池。
2. 全脚本严禁出现任何财务估值字段与 `yfinance` / `akshare` 调用。

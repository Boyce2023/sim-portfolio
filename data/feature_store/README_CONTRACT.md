# A股共享只读特征基模底座契约规范 (`sim-portfolio/data/feature_store/`)

> **定位**：面向 `astock`（短线机械多策略）与 `astock2`（含 V3.3 长线/主题策略）双席共享的 **100% 客观只读 `PIT（点时点）` 原始事实底座**。
> **核心原则**：共享层只沉淀客观市场事实；所有策略打分、阈值筛选、开关裁决、仓位与止盈止损规则 `100%` 物理隔离在各自策略脚本内。

---

## 一、三大绝对红线（全席零容忍）

1. **严禁策略污染共享表**：`feature_store/` 严禁写入任何策略专属打分公式、过滤门槛、高低开上限或选股偏见。
2. **严禁财务与估值字段**：表 1 仅保留客观量价、筹码、封板微观盘口、龙虎榜、两融、监管公告与纯客观机构家数，绝不写入 `PE`/`PB`/`PS`/业绩预告等财务估值字段。
3. **严格 `PIT（点时点）` 零未来函数**：每行 `(date, code6)` 仅含 `<= date` 收盘/盘后客观可见事实：
   - 监管/风险/毒丸公告：`pub_datetime_cst <= f"{date} 23:59:59"`；
   - 龙虎榜：按 `TRADE_ID` 与席位去重（消除同一席位同日买卖双榜重复及 1 日/3 日榜重复计总）；
   - 两融数据：严格按 `pit_avail_date == date` 挂载（交易所 `T+1` 早盘公布 `T` 日数据，绝不前视），且 `rz_amt_share` 分母取对应两融交易日本日成交额；
   - 股东锁仓与公募与 Top 50 基金经理持仓家数：严格按 `notice_date <= date` 与 `max(holding.pit_avail_date, roster_unlock_date) <= date` 挂载。

---

## 二、运维调度与零侵入原则

- **表 1 全量与增量建造脚本**：`sim-portfolio/scripts/build_shared_feature_store.py`
  - 全量重算：`/opt/homebrew/bin/python3.13 sim-portfolio/scripts/build_shared_feature_store.py --mode full`
  - 增量刷新：`/opt/homebrew/bin/python3.13 sim-portfolio/scripts/build_shared_feature_store.py --mode incremental`（仅重算近 5 个交易日并与历史部分原子合并，实测耗时 `< 15` 秒且两次连跑 `100%` `idempotent（幂等）`）。
- **表 2 全量与增量建造脚本**：`sim-portfolio/scripts/update_mainline_reflexivity_table2.py`
  - 增量刷新（默认）：`/opt/homebrew/bin/python3.13 sim-portfolio/scripts/update_mainline_reflexivity_table2.py --mode incremental`（内置 `95` 个交易日回溯暖身窗口，确保 `60d` 滚动 Z-score、`10d` 催化波次与 `5d` 扩散接力零边界偏差；仅重算并原子替换表 2 尾部最近 `5` 个交易日及追加新交易日，实测耗时 `< 10` 秒且两次连跑 `100%` `idempotent（幂等）`）。
  - 全量重算：`/opt/homebrew/bin/python3.13 sim-portfolio/scripts/update_mainline_reflexivity_table2.py --mode full`
- **盘后联动挂接**：`build_shared_feature_store.py --mode incremental` 后续链入 `rd_master_trading_data_sync.py` 每日 `18:25` 盘后同步尾部执行，**不另建独立 `LaunchAgent`**（表 2 可由同步主控或运维链路紧随其后调用 `--mode incremental` 保持同日更新）。
- **元数据与可观测性**：每次写盘同步原子更新 `sim-portfolio/data/feature_store/feature_store_meta.json`，表 1 信息位于顶层字段，表 2 元数据位于 `"table2"` 块（含 `path`、`rows`、`cols`、`data_as_of_date`、`updated_at`、`sha256`、`elapsed_sec`、`source_max_dates` 及防坏数据 `warnings`）。

---

## 三、表 1：`stock_flow_chip_pit.parquet`（全 A 资金与个股筹码基模）

- **粒度与主键**：`(date, code6)` 联合唯一，按 `(date, code6)` 升序存储（ZSTD `compression_level=1` 压缩，`row_group_size=500000`）。
- **覆盖范围**：全市场 4 板（`SH10`、`SZ10`、`20cm`、`30cm`，含退市标的防幸存者偏差），`2021-01-01`（`30cm` 自北交所开市 `2021-11-15` 起）至最新交易日，仅保留有效成交日（`amount > 0`）。

### 字段字典（共 64 列）

#### 1. 标识与市场状态（7 列）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `date` | `string` | `YYYY-MM-DD` | 交易日（升序） |
| `code6` | `string` | 6 位数字 | 证券代码 |
| `name` | `string` | 文本 | 截至 `date` 盘后 `PIT（点时点）` 证券简称 |
| `mkt` | `string` | `SH10`/`SZ10`/`20cm`/`30cm` | 板块与涨跌幅制度分类 |
| `board_type` | `string` | 同 `mkt` | 与 `mkt` 一致（兼容 `astock2` 调用口径） |
| `is_st` | `bool` | 布尔 | `PIT（点时点）` ST / `*ST` / 退市风险警示标记 |
| `listed_days` | `int32` | 交易日数 | 自上市首日（`30cm` 自 `2021-11-15`）累计有成交交易日数 |

#### 2. 基础量价与真实自由流通市值（15 列）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `open`, `high`, `low`, `close` | `float32` | 元 | 当日未复权开高低收价格 |
| `pre_close` | `float32` | 元 | 当日除权基准昨收（`prev_adj_close * qfq_factor`） |
| `adj_close` | `float32` | 元 | 前复权收盘价 |
| `qfq_factor` | `float32` | 倍数 | `close / adj_close` |
| `ret` | `float32` | 比例 | 日涨跌幅（`adj_close / prev_adj_close - 1`） |
| `open_ret` | `float32` | 比例 | 开盘跳空幅度（`open / pre_close - 1`） |
| `intraday_ret` | `float32` | 比例 | 日内开盘至收盘涨跌幅（`close / open - 1`） |
| `amt_yi` | `float32` | 亿元 | 当日成交额 |
| `turn_pct` | `float32` | `%` | 当日账面换手率（`0` 至 `100`） |
| `float_mv_yi` | `float32` | 亿元 | 当日账面自由流通市值 |
| `lock_top10_pct` | `float32` | `%`（可空） | 严格 `notice_date <= date` 的前十大流通股东锁仓占比 |
| `real_free_mcap_yi` | `float32` | 亿元（可空） | 真实自由流通市值 `float_mv_yi * (1 - lock_top10_pct / 100)` |

#### 3. 中频趋势与筹码状态（`astock2` V3.3 联合共建 · 10 列）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d` | `float32` | 比例 | 5 / 10 / 20 / 60 个交易日复权累计涨跌幅 |
| `dd_from_20d_high` | `float32` | 比例 | 相对近 20 日复权最高价回撤（`<= 0`） |
| `dist_ma5`, `dist_ma20`, `dist_ma60` | `float32` | 比例 | 收盘价相对 5 / 20 / 60 日均线偏离度 |
| `turn_20d_mean` | `float32` | `%` | 近 20 个交易日平均账面换手率 |
| `amt_20d_mean` | `float32` | 亿元 | 近 20 个交易日平均成交额 |

#### 4. 涨跌停与微观盘口（9 列）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `is_zt` | `bool` | 布尔 | 非 ST 且过新股无限制期后收盘涨停 |
| `is_yizi` | `bool` | 布尔 | 涨停且开盘与最低均封死涨停价 |
| `is_dt` | `bool` | 布尔 | 非 ST 且过新股无限制期后收盘跌停 |
| `streak` | `int16` | 整数 | 截至当日连续涨停板数 |
| `zt_cnt_20d`, `zt_cnt_60d` | `int16` | 整数 | 近 20 / 60 个交易日涨停次数 |
| `seal_ratio` | `float32` | 比例（可空） | 封单金额 / 当日成交额（来自 `zt_micro_tape_5y_pit.db`） |
| `first_seal_hhmm` | `int16` | `HHMM`（可空） | 首次封板时间（如 `930`、`1452`） |
| `reopen_cnt` | `int16` | 整数（可空） | 涨停盘中开板次数 |

#### 5. 龙虎榜资金席位拆解（7 列）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `lhb_listed` | `bool` | 布尔 | 当日是否上龙虎榜（已剔除投资者分类汇总行与买卖双榜重复） |
| `lhb_inst_net_yi` | `float32` | 亿元（可空） | 机构专用净买入（单日与多日 `TRADE_ID` 取单榜最大值防双算） |
| `lhb_inst_net_1d_yi` | `float32` | 亿元（可空） | 仅 1 日龙虎榜机构专用净买入 |
| `lhb_youzi_net_yi` | `float32` | 亿元（可空） | 活跃知名游资席位净买入（1 日榜优先，无则回退 3 日榜） |
| `lhb_quant_net_yi` | `float32` | 亿元（可空） | 量化席位净买入（1 日榜优先，无则回退 3 日榜） |
| `lhb_lasa_buy_pct` | `float32` | `%`（可空） | 拉萨/山南/昌都散户席位买额占龙虎榜总买额百分比（`0` 至 `100`） |
| `lhb_north_net_yi` | `float32` | 亿元（可空） | 沪深股通专用席位净买入（1 日榜优先，无则回退 3 日榜） |

#### 6. 两融杠杆资金（5 列 · 严格 `pit_avail_date == date`）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `margin_elig` | `bool`（可空） | 布尔 | 截至 `date` 公布的上一两融交易日是否为两融标的（超出两融源最大日为 `<NA>`） |
| `rzye_yi` | `float32` | 亿元（可空） | 融资余额 |
| `rzmre_yi` | `float32` | 亿元（可空） | 融资买入额 |
| `rzjme_yi` | `float32` | 亿元（可空） | 融资净买入额 |
| `rz_amt_share` | `float32` | 比例（可空） | `rzmre` 占对应两融交易日成交额比例（`0` 至 `1`） |

#### 7. 监管与毒性公告事件（5 列 · 严格 `<= date 23:59:59`）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `reg_risk_10d` | `int16` | 整数 | 近 10 个自然日内股票交易/波动风险提示公告次数 |
| `reg_letter_10d` | `int16` | 整数 | 近 10 个自然日内监管工作函/监管函/关注函及异常波动交易问询函（剔除回复/撤销/定增发行专项说明）次数 |
| `halt_10d` | `int16` | 整数 | 近 10 个自然日内停牌核查公告次数 |
| `zdjk_active` | `bool` | 布尔 | 当日是否处于交易所/KPL 重点监控有效区间（按披露日 `fdt <= date`） |
| `tox_90d` | `bool` | 布尔 | 近 90 个自然日内是否触发减持预披露/立案/退市/重大风险毒丸正则 |

#### 8. 纯客观公募与 Top 50 基金经理持仓家数（6 列 · 严格 `pit_avail_date <= date`）
| 字段名 | 类型 | 单位/取值 | 口径说明 |
|---|---|---|---|
| `fund_cnt` | `int32` | 家数 | 截至 `date` 已披露最新季报/年报的公募基金持仓家数（沿用历史 `searchsorted` 兼容列，零改动现网） |
| `fund_cnt_qoq` | `int32` | 家数变化 | 公募持仓家数环比变动 |
| `fund_hold_pct_float` | `float32` | `%` | 公募合计持仓占流通股比例 |
| `top50_pm_cnt` | `int16` | 家数 | 截至 `date` 严格无前视历史累计年度（`2016..前一年`）Top 50 主动权益基金经理最新季报重仓持有家数（兼容列，零改动现网） |
| `fund_cnt_strict_pit` | `int32` | 家数 | 严格按全市场最新一期季报/年报披露波次重置：当期未出现于公募重仓池的标的强制归 `0`（修复跨季清仓滞留旧值问题） |
| `top50_pm_curr_yr_cnt` | `int16` | 家数 | 严格仅取上一自然年（`int(date[:4]) - 1`）当届 50 只 Top 50 基金在最新全市场季报波次中的重仓家数（清仓即归 `0`） |

---

## 四、表 2：`mainline_reflexivity_pit.parquet`（主线与多波次反身性基模）

- **状态**：已建设落盘至 `sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet`（共 `84` 列：4 个主键标识列 + `65` 个核心客观特征列 + 7 个仅限离线评估的 `fwd_*` 列 + 8 个四轨评分与象限列）。
- **契约定位**：同样恪守 `100%` 只读 `PIT（点时点）` 铁律，按 `(trade_date, theme_layer, theme_id)` 覆盖申万二级 `SW2`（131 个行业）与细分产业链 `SUB_THEME`（60 个板块），提供纯客观主线强弱、板块梯队完整度、资讯/电报/互动易共振热度与反身性扩散度事实，供 `astock` 与 `astock2` 只读接入（策略读取时务必剔除 `fwd_*` 评估列）。
- **增量刷新命令行**：
  - 默认增量（推荐每日盘后运行）：`/opt/homebrew/bin/python3.13 sim-portfolio/scripts/update_mainline_reflexivity_table2.py --mode incremental`
  - 全量重建：`/opt/homebrew/bin/python3.13 sim-portfolio/scripts/update_mainline_reflexivity_table2.py --mode full`
- **防坏数据守卫**：若 `a_daily` 缺失、回退至表 2 已有最大日期之前，或产出校验异常，脚本自动中止写盘并将错误原因记录到 `feature_store_meta.json["table2"]["warnings"]`，绝不写空或破坏现有表 2；若某资讯库或两融源临时滞后，亦在 `warnings` 明确标出并平稳降级。

---

## 五、只读接入示例

```python
import pyarrow.parquet as pq

# 示例 1：仅按需读取近 1 年所需列（内存友好，<0.2秒）
tbl = pq.read_table(
    "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet",
    columns=["date", "code6", "mkt", "is_st", "close", "ret", "amt_yi", "is_zt", "streak", "lhb_inst_net_yi", "zdjk_active"],
    filters=[("date", ">=", "2026-01-01")],
)
df = tbl.to_pandas()
```

## 六、双核暂态红利只读雷达

- **脚本**：`sim-portfolio/scripts/dual_core_temp_radar.py [--asof YYYY-MM-DD] [--json]`
- **架构**：直接从 `stock_flow_chip_pit.parquet` 读取（`< 3` 秒完成），内部独立封装核 1（深市避函独立五板）与核 2（`20cm` 涨停 + 龙虎榜机构净买 `>= 0.8` 亿）的因果开关与在持跟踪逻辑，严格与底层共享底座物理隔离。

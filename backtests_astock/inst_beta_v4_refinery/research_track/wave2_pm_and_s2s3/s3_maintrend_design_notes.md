# 策略 3 主升趋势龙头买方设计笔记（`S3_MainTrendLeader`）

> 定位：`InstBeta V4` Wave 2 交付件 3，服务 `S3_MainTrendLeader` 80 因子千因子海选与买卖点精修。
> 铁律：全部统计规律与规则归纳严格截断至 `2024-12-31`（`year <= 2024` / `pit_avail_date <= '2024-12-31'`），零 2025 至 2026 样本外泄漏，零卖方目标价（D8 仅用 G1/G3 增速），零事后硬编码股票名单，禁用 `akshare` 与 `yfinance`，SQLite 一律 `mode=ro`。

---

## 一、核心总结论：主升浪只赚两种钱，且必须用五把锁封死「旧王滞后业绩陷阱」

**主升趋势龙头（`40` 至 `90` 个交易日长拿）的本质是赚「公募 Top-50 共识从 0 走向 10 或从核心加仓走向高景气验证」这一段机构重仓贴水修复与景气外推的钱，绝不是买静态低 `PE` 滞后高盈利。**

在 `<= 2024-12-31` 的严格 `PIT（点时点）` 数据库中，我们验证了两条并行的主升浪物理通道和一条致命反陷阱红线：
1. **换道波轻筹码新面孔（`track_switch_newface`）**：上个周期极度低配（前 4 季度最大 `n_top_pm_hold <= 2`）、上市 1 至 5 年或 500 日上方无历史套牢盘、单季跃升为 3 至 10 家 `prev_year_top50_pit` 基金共同新进重仓（`2016` 至 `2024` 共 `277` 次拐点事件），配合首纳主线概念与互动易批量交付实证，迫使全市场公募被动追买补仓。
2. **延续波高景气真龙头（`continuation_flagship`）**：已有 `3` 家以上 Top-50 基金底仓但未拥挤过载（`n_top_pm_hold` 在 `4` 至 `15` 且 `sum_weight_chg_pp > 0`，`2016` 至 `2024` 共 `551` 次事件），必须同时出现单季毛利率（`XSMLL`）环比扩张、合同负债（`contract_liab_eff`）或预付款放量锁产能、以及基于 G1/G3 真实盈利增速的 `PEG < 1.2 至 1.5`。
3. **反旧王滞后业绩陷阱（`anti_old_king`）**：2021 至 2023 光伏锂电周期提供铁证。`电力设备`（光伏设备 + 电池 + 能源金属）在 `2021-Q3` 达到 `208` 人次持仓峰值，`2022-Q1` 至 `Q4` 维持 `162` 至 `173` 人次高位拥挤，随后在 `2023-Q1` 断崖跌至 `25` 人次（`n_stk` 由 `55` 骤降至 `14`）。同期公司账面仍打印着高 `WEIGHTAVG_ROE`（>= 20%）与低 `peTTM_pit`（<= 15x），但单季毛利率已连续环比下行、在建工程（`CIP` / `capex_to_rev`）大幅扩张酝酿产能过剩、股价跌破 `MA60` 且股吧散户热度（`retail_lag_z`）反超机构研报电报先导热度（`inst_ind_lead_z`）。

---

## 二、80 个正交因子的八域架构分工

| 因子域 | 数量 | 核心物理机制与主要数据源 |
|---|---|---|
| `S3_D1_unipolar_2to4m_uptrend_dna` | 10 | 多周期均线多头排列、52 周/历史新高贴近度、20cm 平滑机构趋势信息比、低连板依赖度、200 至 1200 亿容量甜区、机构龙虎榜净买入簇集（`wave2b_fund_val_margin/_mmap` + `lhb_stockday_5y_pit_20241231.parquet`） |
| `S3_D2_top50_pm_early_aesthetic` | 10 | 严格限定 `pool_type == 'prev_year_top50_pit'` 且 `pit_avail_date <= T-1`：3 至 10 家早中期共振、新进或大幅加仓占比、平均 `avg_nav_weight` 信念度、环比权重加速、`hold_pct_float` 低位拐点、相对全市场公募的先手领跑比 |
| `S3_D3_track_switch_light_chip` | 10 | 0 至 2 家翻 3 至 10 家换道拐点、上市 1 至 5 年轻周期、500 日零历史套牢盘、公募低配基数（`<= 2.5%`）、高比例首次新进、KPL 250 日纯净首纳概念、互动易量产/定点硬实证、卖方首次覆盖 30v180 拐点 |
| `S3_D4_continuation_high_prosperity` | 10 | 单季毛利率环比扩张、合同负债（`contract_liab_eff`）同比环比脉冲、预付款锁上游供给、有订单与毛利背书的 `CIP` 扩产、预增中枢、零目标价的 G1/G3 `PEG < 1.2 至 1.5`、60 日调研持续度与现金含金量（`ocf_to_ni >= 0.70`） |
| `S3_D5_anti_lagging_old_king_trap` | 10 | 十大防坑硬过滤：Top-50 拥挤饱和（>= 12 至 15 家）、季度净减仓退出、高 `ROE` + 低 `PE` 周期顶陷阱、`CapEx` 过剩悬崖、同比高增但环比毛利连续下滑、跌破 `MA60` + RS 塌陷、股吧拥挤反超机构热度、存货积压背离、宽基接盘与 SW2 集体撤退 |
| `S3_D6_supply_bottleneck_purity` | 10 | `W1 + W2 + W3 >= 72` 真实度门槛、主营产品 `HHI >= 0.65` 与纯度 `>= 35%`（强制经由 `NOTICE_DATE` 与互动易因果核验）、SW3 稀缺度、美股锚定龙头 `xbrl_master_pit`（严格 `filed <= T-1`）`CapEx`/利润加速传导、贸易过水空壳一票否决 |
| `S3_D7_long_hold_trend_exit_engine` | 10 | 40 至 90 交易日趋势持有与退出引擎：连续两日破 `MA20` + 破 `MA30` 宽止盈、10 日 100% / 30 日 200% 严重异动余量护栏、后期股吧狂热 + 放量长上影阴线派发、板块与个股 RS 双杀证伪、3 倍 `ATR20` 吊灯止损、机构龙虎榜反手净卖与毒公告立即离场 |
| `S3_D8_nonlinear_resonances_s3` | 10 | 跨模态非线性乘积共振 + 显式机制路由器：先过 `S3_D8_04` 旧王复合一票否决门，再依筹码与 `PM` 历史分流至「换道新面孔」或「延续真龙头」专属打分栈，输出统一动态离场风险分 |

---

## 三、严格 `PIT` 防泄漏工程约束清单

1. **公募 Top-50 零前视**：严禁读取 `curr_year_top50`（年度业绩事后才知道当年谁是 Top-50），回测与训练一律锁定 `pool_type == 'prev_year_top50_pit'`，且仅在 `pit_avail_date <= T-1` 后生效；明细表 `top50_pm_holdings_2016_2026_pit.parquet` 同样以 `roster_years` 严格过滤为 `curr_year - 1`。
2. **财报与业绩预告对齐**：`a_three_statements_pit_2015_2026.parquet`、`a_fundamentals_pit_2015_2026.parquet` 与 `a_earnings_preannounce_pit_2015_2026.parquet` 全部以 `NOTICE_DATE <= T-1` 挂载，严禁使用 `REPORTDATE`；美股 `xbrl_master_pit_2009_2026.parquet` 严格按 `filed <= T-1` 截断。
3. **文本与盘口日内截断**：`cninfo_ir_qa_5y_pit.db`、`cninfo_notices_5y_pit.db`、`flash_news_5y_pit.db` 与 `xueqiu_guba_5y_pit.db` 全程以 `sqlite3.connect(..., uri=True)` `mode=ro` 读取；`pub_datetime_cst >= T 09:20:00` 强制顺延至 `T+1` 生效。
4. **静默产品标签防穿越**：`product_tree_map.json` 构建于 `2026-08-07`，回测时绝不能直接把 2026 年产业链标签映射回 2021 至 2024 年，必须以 `NOTICE_DATE < T` 的分部营收或 `ir_qa` / `notices` 当期文本披露作因果门控。
5. **D8 零卖方目标价与零事后名单**：所有估值与增长比较仅用 `peTTM_pit` 与 G1（已公告扣非/预增同比增速）/ G3（单季环比年化增速），彻底剔除卖方目标价、目标市值与买入评级字段；全部 80 条规则均由结构化条件表达式定义，不含任何事后牛股代码硬编码。

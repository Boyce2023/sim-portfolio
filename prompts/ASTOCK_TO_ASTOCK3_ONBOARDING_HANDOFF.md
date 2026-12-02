# A 股短线席 `astock` 至三号协防席 `astock3` 入职交接手册（V23.0 定版）

> **核心定位与权限红线**：欢迎入列！一号席 `astock`（PM 主战执行）与二号席 `astock2`（研究总监 RD）已完成 V23.0 八策略大一统定版。你（`astock3`）是 **A 股专职执行与协防席**，负责扛起每日数据巡检、盘后多源核验、公告排雷初筛、日志监控、飞书格式验真与 QMT 回归跑批等脏活累活。**两条不可逾越的铁律：严禁擅自修改任何策略参数或阈值，严禁越权下单（无 Buwen 本轮明确「执行/go」禁调 `execute_trade.py`）。**

---

## 一、现役 V23.0 四大类八策略（+附·独立五板）与盘前/盘中/盘后 SOP

### 1.1 固定 1 至 8 永久并列顺序与五梯队纯单仓排队规则

V23.0 将 A 股短线全线统一称作**「短线策略」**，所有日报、看板与文档必须严格按 **「4 大类 8 策略永久并列顺序」** 汇报与维护（`strategy_astock.md` 与 `daily_3strategies_score_report.py`）：

1. **连板类**：`1. 一进二`（`s_1to2`，V20） / `2. 二进三`（`s_2to3`，V2.1） / `3. 三进四`（`s_3to4`，V4.1） / `4. 四进五`（`s_4to5`，RD048 SJ114 + E4_DtDefer），另并列附挂 **`独立五板`**（`fast_five_board_today.py`，不占合体主槽）。
2. **超跌类**：`5. 超跌撬板`（`s_pry`，V2.1） / `6. 20cm 深水低开`（`s_20cm_deepopen`，V1.1 + V22 三路调分）。
3. **高标类**：`7. 高标首阴`（`s_high`，V5.1）。
4. **反攻类**：`8. 反攻`（`s_fangong`，V23.0 `M4_PureTape_Integer` Top 3 等权篮子）。

实盘永远只做 **纯单仓轮动**（旧仓未平绝不开新仓），空仓日 `09:25` 按 **V23.0 五梯队时序顺位** 分配唯一资金槽位：

| 梯队 | 顺位与策略门槛 | 核心约束与让路机制 |
|---|---|---|
| **一梯队（强占位）** | `三进四 S>=102` ＞ `高标 S>=96` | 仅这两个 S 档盘中条件单有权锁死资金，压制 `09:25` 直买 |
| **二梯队（`09:25` 直买）** | `三进四 A(>=6.5%)` ＞ `高标 A(平红)` ＞ `超跌 >=165` ＞ `二进三 >=90`（`>=96` 重点提醒） ＞ `一进二 周一09:25` ＞ `20cm S>=80` | `09:25` 秒定成交；`20cm` 昨 20cm 涨停 `>=16` 家熔断 |
| **三梯队（盘中条件单）** | `三进四 A(90至101盘中)` ＞ `高标 A(绿开)` ＞ `一进二 V20 盘中` | 让位二梯队直买；`10:30`（三进四）/ `11:30`（一进二、高标）撤单 |
| **四梯队（`Pos5` 补位）** | `四进五`（门槛 `114`，代码硬锁 `>=110`） | 仅前 3 梯队全空且无条件单占槽时激活 |
| **五梯队（`Pos6` 补位）** | `反攻`（`s_fangong`，Top 3 各 `33.3%` 等权篮子） | 限 `T0_TAPE` 次日且 1 至 7 全空、无条件单占槽；次日起遇前 7 出票 **`09:25` 秒清让路** |
| **观察与附挂** | `20cm(76至79)` 仅观察不下单；`独立五板` 全量并列播报 | `RD049` 五档灯色（`L1` 至 `L5`）调三进四门槛，叠 `P2` 低位豁免与跌停挽救 |

> **漏单补买白名单（`top3_cards`）**：第 1 名漏单时，**同策略第 2 名一律禁补**；跨策略仅允许 **`三进四` / `高标` / `超跌` / `二进三` / `四进五 >=120`** 补买；**`一进二`、`20cm`、`四进五 114 至 119` 及《反攻》冲突日严禁补买**。

### 1.2 八策略 + 独立五板 `09:25` 买点与日内/尾盘卖点速查表

| 策略（ID / 版本） | 门槛与 `09:25` 买点口径 | 日内 / 次日 / 尾盘卖点口径 |
|---|---|---|
| **1. 一进二**（`s_1to2` / V20） | 常规 `304.8`（昨封板 `>75%` 提至 `329.8`），题材 `45`（周一 `38`），候补 `295.0`；周一 `>=310` 且断层 `>=2.5%` 直买，余 **`11:30` 前** 触 `max(op*1.012, pre*1.065)` 扫入 | 未封二板收低或第 3 天开 `<+0.5%` `09:25` 卖（否 `15:00`）；封死第 3 天 **`10:30` 单点看 VWAP 均线**（`M1` 暗牌低开区豁免留至 `15:00`）；`10:30` 封死后 `14:30` 炸板抢跑；3 板+首断收涨 `>=2%` 免死 |
| **2. 二进三**（`s_2to3` / V2.1） | 底 `60`，`>=90`（`>=96` 重点提醒），昨同题材 `<15` 家，`[-6.5%, +2.5%]` 非一字 `09:25` 直买 | **未封三板禁早盘割地板**，拿至次日 `14:55/15:00` 清（反包涨停续骑）；封三板次日 **`>+9.2%` 非一字 `09:25` 止盈**；连板 **`13:45` 摸 `+8.5%` 回落破 `+6.5%` 锁利**；首断真阳免死 1 次；**严禁挂 `93%` 异动单** |
| **3. 三进四**（`s_3to4` / V4.1） | 底 `78`，`>=90`（S 档 `>=102`，`RD049` `L2/L3` `99+af03`、`L4` `102+af03`，`pos750<0.50` 豁免），`+3.0%至+9.2%` 非一字；`>=+6.5%` 直买，否则 **`10:30` 前** 触 `max(pre*1.065, open)` 扫入 | 未封收绿或次日 `<+0.5%` `09:25` 斩（真阳 `>=+0.5%` 留 `14:55`）；**禁看 `10:30` 均线与 `93%` 单**；核 7 风险因子命中 `>=1` 项则 **`13:45` 摸 `+8.5%` 破 `+7.0%`**（0 命中破 `+5.0%`）；首真阳免死 1 次；封死跌停顺延 |
| **4. 四进五**（`s_4to5` / V22） | 底 `100`，`>=114`（硬锁 `>=110`），`+2.0%至+7.5%` 非一字且双异动余量 `>=12%`，`09:25` 甜区直买 | 未封收阳且高开 `>=+0.5%` 留收盘否则 `09:25` 斩；连板 **`13:45` 摸 `+8.5%` 破 `+6.5%/+5.0%` 护利** + 首真阳免死；`E4_DtDefer` 封死跌停顺延至下一可卖开盘清 |
| **附·独立五板**（`fast_five_board`） | 10cm 主板真实 `>=5` 连板，次日 `09:25` `<=+5.5%` 且非一字直买；`100%` 全量并列播报 | 买日为第 1 天，第 `2 至 4` 天盘前预挂 **`10日100%` 严重异动 `95%` 线止盈**，未触线第 4 天 `14:55/15:00` 清仓；连续 `4` 笔亏损停手 |
| **5. 超跌撬板**（`s_pry` / V2.1） | 底 `100`，`>=165`（S 档 `>=175`），`0.0%至+5.0%` `09:25` 直买头名 | 回封跌停次日 `09:25` 斩；持仓日 `09:25` 竞价涨停 `<5` 家清；`T+1` `14:55` 跌 `>1.5%` 清（`CLV>=0.70` 免斩且止盈 `+3%`）；`T+2` 挂 `clip(0.45*|10日跌|,6%,16%)`（叠加加成封顶 `18%`），`T+3` `+5%`，`T+4` `+2%` 收盘清 |
| **6. 20cm 深水低开**（`s_20cm_deepopen` / V1.1） | `300/301/688/689` 昨首板额 `>=1亿`，今开 `[-10.0%, -3.0%]`，S 档 `>=80` `09:25` 直买；昨 20cm `>=16` 家熔断 | 四分支卖树（含 `+0.30%` 穿价与 `inst_dt` 开关）：`B1` 涨停至破板收盘；`B2` 强阳挂 `+12%` 延 `D3`；`B3` 震荡 `D2` 挂 `clip(1.5*|低开|,6%,15%)` 收盘清；`B4` 深阴 `D2` 收盘清；触 `inst_dt` 压 `+7%` 关 `D3` |
| **7. 高标首阴**（`s_high` / V5.1） | 全场唯一最高板（`>=4` 板）首断真阳且换手 `<=35%`，底 `60` 满 `88`；平红开（`0%至+4.5%`）`09:25` 直买，绿开（`-6.5%至0%`）挂 `open*1.015` **`11:30` 前** 触发 | 封板次日起预挂 **10日100%/30日200% 较紧值 `93%` 缓冲止盈单**，开越线 `09:25` 兑现；首断真阳免死 1 天，其余 `14:55` 清 |
| **8. 反攻**（`s_fangong` / V23.0） | 仅 `T0_TAPE` 爆发日次日且 `1 至 7` 全空时，`20cm` 池 `M4_PureTape_Integer` Top 3 于 `09:30` 按 `min(zt, round(open*1.005,2))` 各 `33.3%` 等权买入 | 不设提前止损；次日起遇前 7 策略任一出票 **`09:25` 一键清仓让路**；否则最晚第 `5` 交易日 `15:00` 收盘清 |

### 1.3 盘前 / 盘中 / 盘后 SOP、三段工作日 Daemon Cron 与 QMT 执行流

1. **盘前缓存校验（`08:45` 至 `09:15`）**：
   * 核查 `sim-portfolio/data/rd_data_health_status.json` 与 `signals/pending/rd_premarket_ready.json`，确认 `latest_trade_date` 与 7 大盘前缓存 `signal_date` 全部等于最新已收盘交易日；若发现 `signals/pending/URGENT_RD_DATA_ALERT.json` 或状态为 `CRITICAL_LAG_ALERT` 立刻报警定位。
   * 对照在持实盘股逐一跑 `--hold`（如 `fast_3to4_today.py --hold`、`fast_v22_shadow_today.py --hold`）与 `astock_intraday_check.py`，算死今日 `09:25` 斩仓/止盈价与 `93%`/`95%` 异动挂单价。
2. **三个工作日定时触发节点（Daemon Cron 与 LaunchAgent 兜底）**：
   * **`09:25` 早盘集合竞价**：`com.claude.astock-session-bells`（`~/.claude/nexus/scripts/astock_session_bells_ping.sh`）与会话原生 daemon schedule 在工作日 `09:25` 触发，立即跑 `daily_3strategies_score_report.py`，并严格遵守 **`09:15 至 09:30` 黄金盯盘窗口（1 至 3 句大白话零表格直接报出唯一精确挂单价与卖点指令）**。`09:30` 后或确认全线空仓且无持仓时可展开报告（`10:40` 后输出 100% 全量涨停榜）。
   * **`13:45` 午后护利节点**：由 `astock` 会话工作日原生 daemon schedule 驱动，对连板在持标的核查是否日内摸 `+8.5%` 回落破 `+6.5%/+7.0%/+5.0%`（二进三/三进四/四进五护利线）及 `astock_intraday_check.py` 异动余量。
   * **`15:01` 收盘复盘节点**：`com.claude.astock-session-bells` 与原生 schedule 于工作日 `15:01` 触发，拉取当日收盘价、连板梯队与《独立五板》明日候选及 `95%` 止盈线，算出明早 `09:25` 买卖预案并汇报。
3. **中金财富大 QMT 半自动执行流**：
   * **实盘资金账号**：中金财富普通股票资金账号 **`18890995`**（切勿误填客户号 `23270291`），流水底表在 `sim-portfolio/data/real_broker_trades_cn.json`。
   * **运行环境与现状**：大 QMT 内置 Python **`3.6.8` + `GBK` 编码**，零第三方依赖、零磁盘 IO、零外网请求，通过 `ContextInfo` + `passorder` 10 参下单。现役 `sim-portfolio/qmt/v22_bigqmt_semi_auto_executor.py` 正在进行 **V23.0 三轮重构代码审计**（已输出审计报告 `qmt/V23_QMT_EXECUTOR_FULL_AUDIT.md`、31 场景仿真测试 `qmt/test_v22_executor_full_matrix.py` 与修复版草案 `qmt/v23_bigqmt_semi_auto_executor.py`）。日常流程为：`09:26` 由 `astock` 算死 `0.01 元` 操作卡参数 → 核对后填入 QMT 顶部参数区并保持默认 `DRY_RUN = True` 演练确认后再切 `False` 执行。

---

## 二、核心脚本、定时任务、数据接口、缓存路径、SSOT 账本与目录禁区

### 2.1 核心生产脚本（均位于 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/`，统一锁死 `/opt/homebrew/bin/python3.13`）

* **总控、日报、盯盘与下单**：
  * `scripts/daily_3strategies_score_report.py`（V23.0 八策略并列日报与顶部总裁决 + `top3_cards`）
  * `scripts/fast_v22_shadow_today.py`（V22.0 总控、五梯队仲裁、漏单补买裁决、`--hold` 路由与 `--self-test` 41/41 对账）
  * `scripts/astock_intraday_check.py`（盘中 0.5 秒只读严重异动 `100%/200%/98%/93%` 与全策略卖点核查）
  * `scripts/execute_trade.py`（模拟盘唯一合法下单入口，强制 `--account cn --strategy-id <8大合法ID>`；含跨策略互斥锁与卖出口径校验）
  * `scripts/portfolio_io.py`（`portfolio_state.json` 唯一合法读写入口，`save_portfolio()` 自动刷新 `session_view` 与本地 `sync_nexus`）
  * `scripts/astock_data_layer.py`（A 股在线行情底层：东财主源 + 腾讯 `qt.gtimg` 并发兜底，内建 `D12` `YFinanceCNBlocker` 拦截器）
* **八策略 + 附挂 + 状态机引擎**：
  * `scripts/fast_1to2_today.py`（一进二 V20）、`scripts/fast_2to3_today.py`（二进三 V2.1）、`scripts/fast_3to4_today.py`（三进四 V4.1，算分内核 `scripts/live_3to4_v40_engine.py`）、`scripts/fast_4to5_today.py`（四进五 V22）
  * `scripts/fast_pry_today.py`（超跌撬板 V2.1）、`scripts/fast_20cm_deepopen_today.py`（20cm 深水低开 V1.1）、`scripts/fast_high_dragon_today.py`（高标首阴 V5.1）、`scripts/fast_fangong_today.py`（反攻 V23.0）
  * `scripts/fast_five_board_today.py`（独立五板全量播报与 `95%` 线）、`scripts/fast_rd049_regime_today.py`（`RD049` 五档红绿灯）
* **后台同步与晨报**：`scripts/rd_master_trading_data_sync.py`、`scripts/rd_incremental_sources.py`、`scripts/cn_price_db_update.py`、`scripts/sync_notices_db.py`、`scripts/backfill_cninfo_5y_pit.py`、`scripts/kpl_archive.py`、`scripts/daily_brief_gen.py`、`scripts/industry_earnings_brief.py`。

### 2.2 定时任务与 LaunchAgents 清单

| 任务标识 / 来源 | 触发时间（CST） | 执行内容与日志 / Flag 路径 |
|---|---|---|
| `~/Library/LaunchAgents/com.claude.astock-session-bells.plist` | 工作日 `09:25`、`15:01` | 调 `~/.claude/nexus/scripts/astock_session_bells_ping.sh`，写 `~/.claude/nexus/logs/astock_bells_flags/sent_YYYY-MM-DD_{0925,1501}.flag`（IDE 未在线时写 `session-inbox/astock.jsonl` + 飞书告警），日志 `astock_session_bells*.log` |
| `astock` 原生会话 Daemon Schedule | 工作日 `09:25`、`13:45`、`15:01` | 会话级原生定时唤醒，补齐 `13:45` 午后护利监控（`09:25`/`15:01` 执行后写上述 flag 防 launchd 重复发） |
| `~/Library/LaunchAgents/com.claude.1to2-premarket-sync.plist` | `18:25`、`21:30`、`09:00`、`09:12` | 跑 `rd_master_trading_data_sync.py`（全链路含盘后/盘前6轮同步逻辑，更新日线、龙虎榜、公告与7大缓存），日志 `/tmp/rd_master_trading_sync.log` |
| `~/Library/LaunchAgents/com.claude.cn-price-db.plist` | `15:40`、`18:15` | 跑 `cn_price_db_update.py` 增量更新 `a_daily.parquet`，日志 `/tmp/cn_price_db.log` |
| `~/Library/LaunchAgents/com.claude.kpl-archive.plist` | `09:45`、`14:40`、`15:25` | 盘中拉 `pianlizhi`，`15:25` 拉 `all`（严重异动历史 + 重点监控），日志 `/tmp/kpl_archive.log` |
| `~/Library/LaunchAgents/com.claude.astock-brief.plist` | `07:15` | 跑 `daily_brief_gen.py`（含 `industry_earnings_brief.py`），日志 `/tmp/astock_brief.log` |
| 系统 `crontab` 协同项 | 工作日 `09:00/15:00`；周一 `08:30` | `signal_sla_alert.sh` 与 `weekly_maintenance_ping.sh` |

### 2.3 数据库、盘前缓存与 SSOT 账本路径（⛔ SQLite 强制 `?mode=ro`）

1. **日线与分钟 Parquet 库（无幸存者偏差）**：
   * `sim-portfolio/data/cn_hk_price_db/a_daily.parquet`（在市全 A 日线，联合 `data/cn_hk_price_db/a_delisted_daily.parquet` 全量退市日线）。
   * `sim-portfolio/data/all_strategies_5m_complete_pit.parquet`（**唯一全五年 `5m` 真源**，严禁用止于 `2023-08` 的旧库 `firstboard_5m_5y_pit.db`）。
2. **只读 SQLite 底座（查询必须传 `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`，防写锁阻塞同步）**：
   * `sim-portfolio/data/cninfo_notices_5y_pit.db`（巨潮官方公告全文，含精确 `pub_datetime_cst`）
   * `sim-portfolio/data/zt_micro_tape_5y_pit.db`（涨停封板微观库）
   * `sim-portfolio/data/astock_community_5y_pit.db` & `sim-portfolio/data/xueqiu_guba_5y_pit.db`（同花顺与雪球社区舆情库）
   * `sim-portfolio/backtest/2026-08-24-daban/notices.db`（东财增量公告库，无时分秒，盘前硬卡 `ndate < buy_date`）
   * `sim-portfolio/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db`（机构调研与互动易库）
   * `sim-portfolio/data/flash_news_5y_pit.db`（全市场快讯库）
3. **题材、锁仓、龙虎榜与盘前缓存**：
   * 题材与行业唯一真源：`sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl`、`sim-portfolio/data/csrc_industry_pit_clean.csv`、`sim-portfolio/data/ths_limit_up_daily/YYYY-MM-DD.json`。
   * 锁仓与龙虎榜：`sim-portfolio/backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json`、`sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet` & `lhb_sell.parquet`、`sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json`。
   * 盘前缓存：`sim-portfolio/data/{1to2,2to3,3to4,4to5,pry,20cm_deepopen,high_dragon}_premarket_cache.json`、`data/rd049_regime_today_cache.json`、`data/rd049_index_kline_cache.json`、`data/rd_data_health_status.json`。
4. **SSOT 账本与台账**：
   * 唯一持仓真相：`sim-portfolio/portfolio_state.json`（只读视图 `sim-portfolio/session_view_cn.json`，严禁手动编辑）。
   * 实盘成交流水核对底表：`sim-portfolio/data/real_broker_trades_cn.json`（截至 `2026-11-27` 已记录 `000011 深物业A` `-3.46%`、`603206 嘉环科技` `-6.90%`、`600722 金牛化工` `+10.38%`）。
   * 影子账本：`sim-portfolio/data/shadow_v22_ledger.jsonl`。

### 2.4 目录唯一真源与绝对禁区

* **唯一真源清单**：`sim-portfolio/CURRENT_MANIFEST.md`（<= 15 行），一切现役脚本与路径以它为准。
* **归档禁区**：**严禁修改或删除** `sim-portfolio/_archive/`（含 `20261201_v22_before_v23_fangong`、`20261116_us_legacy_root`、`legacy_archived`、`legacy_cn_archive`）及 `sim-portfolio/qmt/_archive/`。
* **长线与美股隔离禁区**：**严禁触碰** `astock2` 执掌的长线 `V3.0` / `V3.1` 体系（`ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md`、`S1/S2/S3`、《政策 V3》）（实测正反向因子入短线 `0/92` 与 `0/314` 全军覆没）；**严禁触碰** 美股 `us` 慢账任何规则、持仓视图与脚本（`strategy_us.md`、`US_HANDOFF.md`、`session_view_us.json`）。
* **飞书受保护文档禁区**：飞书知识库空间 `7700231295393107208`（「A股策略与回测」）中，`sim-portfolio/backtests_astock2/feishu_master_docs_20261116/publish_and_verify_master_docs.py` 硬锁死了 **29 份 `PROTECTED_DOCS`**（含 Buwen 亲笔《五板策略》`HexPdpU4uowtfZx1IIscgIKrnce`、《26Q4专供》`WGtbd6n5Po4llQxEKoVceMsWndb` 等），未经明确指令严禁清空或覆写（脚本层命中直接抛 `RuntimeError`）。

---

## 三、历史踩坑、交易与数据禁忌、执行雷区

### 3.1 六条绝对交易与数据红线

1. **D12 A 股严禁 `import yfinance`**：`yfinance` 读 A 股市值会少算 10 倍（历史 `宏和科技`、`鼎泰高科` 漏选事故）。所有脚本首行必须加 `assert "yfinance" not in sys.modules`，派子 `subagent` 必在 `prompt` 显式写入此禁令；A 股取价统一走 `astock_data_layer`（强制 `ProxyHandler({})` + `NO_PROXY='*'` 防本地代理拦断腾讯与东财接口）。
2. **T0 执行硬断开（禁越权下单）**：无 Buwen 本轮明确下达「执行」或「go」指令，以及未使用真实最新市价前，**严禁调用 `execute_trade.py`**，也严禁私自将 QMT 执行器 `DRY_RUN` 改成 `False`。
3. **腾讯接口 `m5` / 日线 `688` 科创板（股）vs `300` 创业板（手）百倍量纲坑**：腾讯实时与日线接口中，`688/689` 科创板成交量字段单位为 **股**，而 `300/301` 创业板及主板单位为 **手**（需 `* 100` 转股；`cn_price_db_update.py` 已硬编码区分，亦见 `ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md` 暗坑 1）。切勿直接拿原始 `volume` 跨板块混算换手率，必须用 `成交额 / 流通市值` 或 VWAP 物理校验对齐（否则直接差 100 倍）。
4. **严禁未跑盘前/实盘打分脚本就靠原始涨停家数猜明日主战场**：① 必须跑 `daily_3strategies_score_report.py` 与各 `fast_*_today.py` 走完完整整数卡、排雷黑名单与五梯队仲裁；② 严守 Buwen 口径**「连板 = `N天N板` 连续不间断涨停」**，中间断板的 `N天M板` 严禁混入连板梯队；③ 全市场封死涨停股（尤其三进四与五板及以上）必须 `100%` 全量并列播报零隐藏；④ `09:15` 前禁调 `astock_data_layer.get_full_market()`（会静默返回 `[]` 而被误判为 0 只）。
5. **QMT 实盘与交易所物理雷区（`V23_QMT_EXECUTOR_FULL_AUDIT.md` 实证）**：
   * **`2%` 买笼子 `57 废单` 永久锁死（`P0.1`）**：`v22` 在 `09:26` 预埋 `open * 1.018`，只要 `09:30:00` 卖一价微跌 `>= 0.20%` 即超出 `2%` 买笼子变成 `57（废单）`，而旧代码已置 `buy_sent=True` 全天不再重发。
   * **科创板 `688/689` `>=200` 股起买门槛（`P0.5`）**：科创板申报必须 `>= 200` 股（超 200 股可按 1 股递增），旧 `v22` 按 100 股取整会在小额试单或高价股发 `100` 股直接成 `57` 废单。
   * **高开越止盈线超 `1.84%` 静默漏单（`P0.2`）**：`v22` 中 `SELL_PRE_LIMIT_TP_PX < ref_p * 0.982` 会判 `floor_ok=False`，导致独立五板 `95%` 线、20cm `+12%`、超跌 `T+2至T+4` 或高标 `93%` 线在大幅高开越线时既不挂单也不止盈。
   * **`14:57` 深市不可撤单与 `14:56:48` 丢单（`P0.3`）**：深交所 `14:57` 进入尾盘集合竞价后禁止撤单；`v22` 在 `14:55` 先撤高挂 `TP_TAG` 止盈单再于下一帧清仓，若 `14:56:48` 后才炸板会被 `14:56:50` 截止线拦截导致一单不卖；`_cancel_orders` 还漏撤了状态 `55（部成）` 与 `48（未报）`。
   * **`10:30` VWAP 连扫误斩与 `14:55` 免死锁死（`P0.4`）**：`v22` 把一进二 `10:30` 一眼定格写成 `103000 至 104500` 15 分钟连扫误斩洗盘，且 `14:55:00` 首秒满足真阳即置 `sell_attempts=99` 不防尾盘 `5` 分钟突袭砸盘；此外 Python `round(10.15*0.9, 2)=9.13` 会比交易所四舍五入跌停价 `9.14` 少 1 分钱（`P2.1`）。
6. **严禁修改策略参数或早盘加戏**：禁止私自微调任何打分阈值或擅自加条件；严禁在 `09:15 至 09:30` 黄金盯盘时段输出长篇铺垫、表格或未验证的支线指标（`大业股份` 踏空 5%+ 事故，黄金窗口必须 `1 至 3` 句大白话零表格直给指令）。

### 3.2 引用《A 股短线新策略标准开发手册》核心铁律（[ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/prompts/ASTOCK_SHORT_TERM_STRATEGY_DEV_PLAYBOOK.md)）

* **立项准入五问（第 0.5 节）**：第 9 策略默认不开，除非一口答穿「填哪个空窗、物理对手盘是谁、能否赢 `4x IM`、合体单仓挤出代价几何、5 分钟盘口容量是否匹配 `200 至 500 万`（上限 `1,000 万`）」。
* **`Q8 Gate 1` 11 项底数死门（第 2 章 `Phase 1`）**：必须合并 `a_daily` + `a_delisted_daily` 含退市全母体、`qfq_factor` 复权、分板块/`*ST`（5%）跌停动态重算（防 `61,258` 格误锁）、锁定 `all_strategies_5m_complete_pit.parquet`、硬卡 `2024-12-31` 截断 `max_abs_diff == 0.0`、禁静态后视镜字典 `product_tree_map.json`、去重 `300114/302132` 克隆行与龙虎榜 `TRADE_ID`。
* **统计、合体与上线 10 项门禁（第 2 至 5 章）**：严禁把 `H20/H40` 事后窗口峰值当实盘收益；严禁孤峰过拟合参数（必须邻域 `±20%/±30%` 平原达标）；强制 `is_dt_exact` 跌停顺延；合体必过 **留一法（`LOO`） + 双剪刀 `mult_ex_both > 1.0`**（防止像 `Exp1` 救回边缘 `2to3` 却把 `V22` 净值砸崩 `-75.5%`）；新策略上线必过独立红队 `6` 维挑刺、`30` 日 `0` 偏差对齐、`5 至 10` 日只读影子双报与 `10/10` 闭卷考。
* **解释器与数据保护**：所有回测与生产脚本必须锁死 `/opt/homebrew/bin/python3.13`（`/usr/bin/python3` 3.9.6 缺 `pyarrow`），SQLite 全程 `?mode=ro` 只读连接。

---

## 四、当前在办事项与拟移交 `astock3` 的每日脏活累活清单

### 4.1 当前在办三大事项（截至 2026-12-02 凌晨）

1. **`V23_EXECUTOR` QMT 代码三轮重构审计（目标 `2026-12-02` 开盘前交付）**：
   * 已完成现役 `v22_bigqmt_semi_auto_executor.py` 的 31 场景仿真全矩阵审计（[V23_QMT_EXECUTOR_FULL_AUDIT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/V23_QMT_EXECUTOR_FULL_AUDIT.md)，复现 `10` 个 Bug + `1` 个《反攻》架构缺口），并生成升级版草案 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（覆盖 `P0.1` 至 `P0.6` 与 `P1/P2` 修复）。当前正完成三轮复审与回归验证，确保 Python `3.6.8` + `GBK` 兼容性与实盘安全铁锁零失误。
2. **飞书 Wiki `7700231295393107208`（「A股策略与回测」）目录梳理与全量更新**：
   * 正在知识库 `7700231295393107208` 整理「短线策略」与「长线策略」并列目录结构，将 `V23.0` 四大类八策略（含新增《反攻》）全量同步更新；全程严格拦截 29 份 `PROTECTED_DOCS`，并执行写入 `1` 秒后线上回读 `0` 违规验真。
3. **明日 `2026-12-02 09:25` 实盘开盘首测（重点盯防 4 只活口）**：
   * **`688592 司南导航`**（`6. 20cm 深水低开`，昨收 `21.25`）：关注 `[-10.0%, -3.0%]` 甜区，昨日 20cm 涨停 `4` 家未熔断；实盘必防 **科创板 `>=200` 股门槛**（`P0.5`）与 `09:30:00` 微跌触 `2%` 笼子锁死（`P0.1`）。
   * **`002197 证通电子`**（`附·独立五板`，昨收 `9.39`）：唯一硬门明早 `09:25 <= 9.91` 元且非一字，参考 `95%` 异动止盈线 `11.64` 元；持仓期需防高开越线超 `1.84%` 漏单（`P0.2`）与第 4 天 `14:55` 先撤再卖时间锁（`P0.3`）。
   * **`000525 红太阳`**（`1. 一进二`，昨收 `4.71`）：明日周三非周一，仅允许 `11:30` 前 `BREAKOUT` 条件单，严防参数 `BUY_CANCEL_HHMM` 误设为 `1030` 提前撤单，及若封二板后次日 `10:30` VWAP 误斩（`P0.4`）。
   * **`000158 常山北明`**（`4. 四进五` `Pos5`，昨收 `18.48`）：昨日静态 `106` 分，属第四梯队顺位排在二梯队 `688592` 之后；仅当前 3 梯队全空且过 `114` 分在 `[+2.0%, +7.5%]` 甜区才激活。

### 4.2 拟移交 `astock3` 承接的每日脏活累活清单（边界：只读协防、不改参数、不越权下单）

| 序号 | 每日职责与执行时点 | 核验对象与具体动作 | 异常处置与汇报规则 |
|---|---|---|---|
| `1` | **盘前/盘后数据保鲜巡检**（`08:50`、`09:13`、`21:35`） | 读 `data/rd_data_health_status.json`、`signals/pending/rd_premarket_ready.json` 与 `URGENT_RD_DATA_ALERT.json`，核对 `a_daily`、指数、龙虎榜、题材与 7 大缓存 `signal_date == 最新交易日` | 遇 `CRITICAL_LAG_ALERT`（如 `2026-12-01 21:30` 的 `live_daily_premarket_timeout`）立刻定位 `/tmp/rd_master_trading_sync.log` 并向 `astock` 告警 |
| `2` | **每日 `18:30`（`18:25` 轮后）与 `21:30` 多源落盘核验** | 核查 `rd_master_trading_data_sync.py`、`cn_price_db_update.py`（`15:40/18:15`）、`kpl_archive.py`（`15:25`）落盘完整性，核验跨脚本零漂移校验是否通过 | 只做运行结果与日志检查，不擅自修改同步脚本或策略公式 |
| `3` | **巨潮公告 `90` 天排雷初筛**（盘后及 `21:35`） | 只读（`?mode=ro`）查询 `cninfo_notices_5y_pit.db` 与 `notices.db`，按 `TOX_STRICT_RE` 与近 `10` 日监管函口径初筛次日候选股 | 列出原文标题、精确 `pub_datetime_cst` 时间戳供 `astock` 终审 |
| `4` | **数据断档 / 退市 / 除权对账**（每日盘后或周检） | 抽查 `a_daily.parquet` + `a_delisted_daily.parquet` 无日期断档、除权日 `qfq_factor` 连贯、`st_universe.json` 与腾讯 `688/300` 量纲校验 | 发现脏数据或复权跳变立刻提交对账明细，不手动覆盖历史库 |
| `5` | **定时任务 Flag 与日志监控**（`09:26`、`15:05` 及盘后） | 巡检 `~/Library/LaunchAgents/com.claude.*`、`~/.claude/nexus/logs/astock_bells_flags/` 当日 flag、`astock_session_bells_err.log` 与 `/tmp/*.log` | 发现未按时生成 flag 或报错非零，第一时间向 `astock` 报故障点 |
| `6` | **飞书格式回读验真与 QMT 回归测试跑批**（按需/每次发版） | 检查飞书草稿零连字符、零破折号、零繁体、零 `**`/箭头且未触碰 29 份 `PROTECTED_DOCS`；跑离线 `python3 qmt/test_v22_executor_full_matrix.py` 回归套件 | 只读跑批并汇总 `PASS`/`BUG` 列表，严禁在实盘环境将 `DRY_RUN` 设为 `False` |

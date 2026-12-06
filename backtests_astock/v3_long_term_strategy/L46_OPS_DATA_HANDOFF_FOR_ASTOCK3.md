# L4.6.1 终版封装长线策略全量数据采集、运维与代码交接清单（报备 astock3）

更新日期：2026/12/04（晚间终版封装定稿） | 责任分工：`astock2` 负责策略研发、规则迭代与参数定版；`astock3` 负责全部底层数据采集更新、定时任务巡检、QMT 实盘持仓同步与执行。

## 一、astock3 必读核心文档与代码真源
1. 飞书终版手册：`https://my.feishu.cn/wiki/YJKvwE9wSiPSVmkfJd8cNTIpnmc`
2. 本地正式策略手册：`sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204/L4_6_STRATEGY_MANUAL.md`
3. 终版审计与 100 次扰动报告：`sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204/report.md`
4. 实盘上线核心代码目录：`sim-portfolio/backtests_astock/v3_long_term_strategy/`
   - `l46_rules.py`（L4.6 唯一核心打分规则 + 宏观叠加 + 银行防守开关）
   - `l41_live_engine.py`（行情、公告与特征环境加载器）
   - `l41_theme_taxonomy.py`（申万行业与美股板块映射表）
   - `v3_daily_pipeline.py`（每日 `20:30` 收盘与次日 `08:35` 早盘复扫入口）
   - `live_auction_scan.py`（每日 `09:25` 集合竞价主线重排与最终买点扫描）
   - `v3_live_state.json`（长线单仓持仓状态账本）
   - `CURRENT_MANIFEST.md`（唯一真源清单）
5. 本地全市场题材解析器：`sim-portfolio/scripts/buwen_theme_resolver.py`（修改 `buwen_theme_taxonomy.json` 后跑 `--build` 重建全市场题材主表）
6. 回滚备份目录：`~/.claude/nexus/backups/2026-12-04/v3_long_term_strategy_l45_pre_l46/`

## 二、L4.6 每日与定期依赖的全部数据清单（由 astock3 统一维护更新）

| 优先级 | 数据文件 / 接口 | 所需更新频率 | 核心用途 | 检查标准 |
|---|---|---|---|---|
| 每日必更 | `sim-portfolio/data/cn_hk_price_db/a_daily.parquet` | 每个交易日 17:30 至 18:30 | A 股全市场 5800+ 只前复权/不复权日线、成交额、换手率 | 最新日期等于当日交易日，行数 >= 5100 |
| 每日必更 | `sim-portfolio/data/us_price_db/all_daily.parquet` | 每个交易日早 07:30 至 08:15 | 美股科技硬件映射（Nvidia/AVGO/TSM/MU/LITE 等）与深跌反抽解锁 | 最新日期等于前一美股交易日 |
| 每日必更 | `sim-portfolio/data/cninfo_notices_5y_pit.db` | 每交易日收盘后 + 早 08:25 | 巨潮 90 日减持/立案/风险提示硬过滤与早盘隔夜突发公告排查 | SQLite 只读校验，最新公告时间覆盖当日 |
| 每日必更 | `sim-portfolio/data/zt_micro_tape_5y_pit.db` | 每个交易日收盘后 18:20 前 | 涨停板微观封单、一字板、炸板率与板块连板情绪 | 最新交易日完整入库 |
| 每日必更 | `sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet` | 每个交易日收盘后 18:30 前 | 主线热度、板块强弱与资金反身性特征 | `max(date)` 等于当日交易日 |
| 每日必更 | `output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet` + `daily_market_panel_v2_latest.parquet` | 每个交易日收盘后与早盘（`astock2-policy-daily-sync`） | **L4.6.1 新增**：`+2` 级硬政策事件与大盘涨家比/基准涨幅（驱动 `PF7b` 托底与反攻区分门，缺失自动回退日线） | 最新日期等于当日交易日 |
| 每日盘中 | `sim-portfolio/qmt/qmt_bridge/full_market_0925_YYYYMMDD.json` | 每个交易日 09:25:05 前 | QMT 全市场 5200+ 只 09:25 集合竞价快照（A1c 主线前 20% 排序） | 缺失时脚本自动回退腾讯全市场，须监控 QMT 优先率 |
| 每日盘中 | `sim-portfolio/qmt/qmt_bridge/live_account_snapshot.json` | 交易日实时 | 实盘账户 `18890995` 真实持仓、可用资金与成交同步 | 与 `v3_live_state.json` 对账，防账实脱节 |
| 每日早盘 | 知识星球当日快讯（`v3_zsxq_shadow.py`） | 每个交易日 08:35 | 只做 0 权重标注展示与撞词排查，不改机械分 | 过 `m4_collision_audit.csv` 49 只撞词黑名单 |
| 每周/事件 | `sim-portfolio/data/buwen_theme_taxonomy.json` + `local_stock_theme_master.parquet` | Buwen 新增个股定性后即时更新 | 细分题材 20 日强弱差（W4A 核心输入，5848 只全市场覆盖） | 改完 JSON 必跑 `buwen_theme_resolver.py --build` |
| 每周/事件 | `sim-portfolio/data/buwen_stock_knowledge.json` | Buwen 宏观判断变化时即时更新 | 外层只读宏观加分/避坑提示（`live_market_view`），不改机械分 | `astock` 与 `astock2` 共享同一文件 |
| 每季必更 | `sim-portfolio/data/top50_pm_holdings_2016_2026_pit.parquet` + `top50_pm_roster_by_year_2016_2026.parquet` | 每季公募基金季报/中报/年报披露后 | 主动公募前 50 基金经理持仓（W5B 主动机构确认，严禁用 qoq 差值） | 严格 PIT（点时点）公告日入库 |
| 每季必更 | `sim-portfolio/data/v3_deps/sw_2021_pit_clean.parquet` + `sim-portfolio/data/a_concept_business_pit.parquet` + `sim-portfolio/data/pit_reg_tox_notices_5y_complete.parquet` | 每月/每季 | 申万行业 PIT 归属、概念主营文本与历史监管风险底库 | 保持 PIT（点时点）口径无回填污染 |
| 静态/同步 | `sim-portfolio/backtests_astock/rd_s41_astock2_absorption_audit_20261204/m4_collision_audit.csv` | 新增撞词股时更新 | 49 只知识星球撞词黑名单（如 300024 机器人、300033 同花顺） | `astock` 与 `astock2` 共享 |

## 三、每日定时任务与执行时间轴（LaunchAgents）
1. `17:30 至 18:30`：`astock3` 确保 `a_daily`、`cninfo`、`zt_micro_tape`、`mainline_reflexivity` 全部更新至当日。
2. `20:30`（`com.claude.astock2-v3-daily-eod.plist`）：跑 `v3_daily_pipeline.py --eod --notify`，产出 `latest_eod_report.json` 与 `handoff_for_0925`（供 `astock` 统一读数）。
3. `次日 08:20`（`astock3` 新增前置常驻任务）：抢在 `08:35` 前核验美股 `all_daily.parquet`、增量补齐隔夜巨潮公告库，并检测 `buwen_theme_taxonomy.json` 变更自动重建 `local_stock_theme_master.parquet`。
4. `次日 08:35`（`com.claude.astock2-v3-daily-eod.plist`）：早盘复扫隔夜突发风险公告与知识星球快讯，若原拟买标的踩雷则自动撤单提醒。
5. `次日 09:25`（`com.claude.astock2-v3-daily-0925.plist`）：跑 `live_auction_scan.py --daily --notify`，拉取 QMT 全市场 09:25 竞价快照，结合开盘甜区 `[-2.0%, +4.5%]` 输出最终买点。

## 四、当前已对齐状态（2026/12/04 晚终版封装）
1. **状态表已清空对齐**：`v3_live_state.json` 已按 Buwen 指令清空旧的 `301306 西测测试` 为干净空仓 `CASH`，当前实盘 QMT 账户 `18890995` 持有短线 `300287 飞利信`（Buwen 周一 12/07 拟卖出换股）。
2. **终版已实跑上线**：现网已封箱升级为 `L4.6.1 (T10_Lean4_Spread_PF7b)`，含 5 个验证通过核心模块 + 3 个只读外层辅助（宏观叠加、银行防守开关、首日大跌超 4% 次日空仓捡漏提示）。今日 12/04 收盘过线 `0` 只（周一 09:25 长线空仓无新买点），周一晚 `20:30` 出新过线票后周二 `09:25` 直接接管。
3. **单账户互不踩踏铁律**：长线 `L4.6` 已盈利 `>= +10%` 或涨停或沿 5 日线走强时，短线不得挤占；仅银行防守仓或持有满 5 天滞涨（`< +5%`）的轮动仓可在 `09:25` 让位给短线顶配信号。

---

## L4.7 全仓终版升级补充（2026-12-04 23:58 已切现网）

1. **现网版本升级**：`v3_long_term_strategy/` 已由 `L4.6.1` 正式升级为 **`L4.7`**（方案 A 完整合体：新增 4 项冗余减法 + 知识星球 5 日风险提示与近 90 日 140 档拥挤避险 + 温和轮动狭义消费排第 1 名整天空仓 + 空仓大盘普跌带砸补买 T+2 正式入队列）。
2. **新增 2 个知识星球日更文件（带断更自动放行保护，断更绝不阻塞主流程）**：
   * `sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet`（需日更 `risk_alert_5d_cnt` 与 `eod_avail_flag`，当前最新 `2026-12-04`）
   * `sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet`（需日更近 90 日 `tickers` 与 `pit_ok`，当前最新 `2026-12-04`）
3. **当前最新收盘状态（`2026-12-04`）**：`v3_live_state.json` 为空仓 `CASH`，`latest_eod_report.json` 已触发 `slot1_action = BUY_T2_CATCHUP`，下周一 `2026-12-07 09:25` 拟补买队列第 1 名为 `688025.SH 杰普特`（昨日第 1 名，今日开收 `-7.74%`、全市场涨家比 `8.6%`）。
4. **回滚备份**：`L4.6.1` 切前完整备份位于 `~/.claude/nexus/backups/2026-12-04/v3_long_term_strategy_l461_pre_l47/`。

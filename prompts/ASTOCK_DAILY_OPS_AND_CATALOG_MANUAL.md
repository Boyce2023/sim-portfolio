<!--
Status: ACTIVE
Owner: astock
Trigger: 盘前/集合竞价/盘中/收盘自动化排障、实盘对账、QMT桥接或查询全部策略层级与状态时
CodeGate: sim-portfolio/scripts/astock_catalog_ctl.py
Last-Verified: 2026-12-14
-->

# A股短线日频运维、QMT 执行与唯一策略总账手册（S5.0 / V25.0）

> 补齐此前散落在 LaunchAgents 与脚本里的古早及近期在役资产：覆盖 5 档交易日闹钟、盘前缓存、集合竞价发射、QMT 桥接、盘中卖树、收盘对账与机器策略总账。严禁在本手册写入任何动态持仓或流水战报（一律读 `sim-portfolio/portfolio_state.json`）。

## 一、机器策略总账与四层互斥架构（告别靠脑子记策略）

1. **唯一机器真源**：`sim-portfolio/data/astock_strategy_catalog.json`（与 `sim-portfolio/data/s4_strategy_registry.json` 由 `sim-portfolio/scripts/astock_catalog_ctl.py check` 强制对账）。
2. **四层严格互斥定义**（废除「独立策略 vs 副仓」模糊混叫）：
   - `L1_MAIN_CORE`：1 号主钱袋强占位核心（`s_5ban` 零梯队 + 主仓 6 核心，绝不给低顺位让路）。
   - `L2_MAIN_YIELD`：1 号主钱袋尾部空仓让路层（吃主仓空仓日，次日 `09:25` 给 `L1` 让路；现役为 `20cm` 让路三腿）。
   - `L3_SUB_ACCOUNT`：2 号独立钱袋分账副仓（绝不碰 1 号主钱袋槽位）。
   - `L4_WATCH`：零资金观察池（每日通报盯数据，绝不进 QMT 自动单）。
3. **强制生命周期门禁**：每条策略必标 `stage`（`IDEA` / `RAW_DISCOVERY` / `V3_OPT_IN_PROGRESS` / `V3_GATE_PASSED` / `LIVE_PROD` / `RETIRED`）与 `v3_gate` 布尔值；凡 `v3_gate == false` 一律为半成品，严禁当成品报上线配比。
4. **查询铁律**：凡回答任何策略归属、顺位、开关或让路规则，先跑 `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_catalog_ctl.py status`，严禁凭长对话记忆背诵。

## 二、工作日 5 档交易闹钟与自动化脚本拓扑

全部由 macOS `launchd` 定时驱动，通过 `~/.claude/nexus/scripts/wake_session.py` 唤醒 `astock` 并写幂等日戳文件（`~/.claude/nexus/logs/astock_bells_flags/sent_{TODAY}_{HHMM}.flag` `[runtime-created]`）：

| 触发时段 | LaunchAgent / 提示词入口 | 核心执行脚本 | 核心动作与产出 |
|---|---|---|---|
| `07:15` | `com.claude.astock-brief.plist` | `sim-portfolio/scripts/daily_brief_gen.py` | 盘前晨报生成 |
| 每日 4 轮（`18:25`/`21:30`/`08:00`/`09:12`） | `com.claude.1to2-premarket-sync.plist` | `sim-portfolio/scripts/rd_master_trading_data_sync.py` | 更新日线、公告、龙虎榜与盘前缓存，写 `sim-portfolio/data/rd_data_health_status.json` |
| `08:00` | `com.claude.astock-0800-premarket.plist`（`sim-portfolio/prompts/s45_wake_prompts/0800_premarket.txt`） | `sim-portfolio/scripts/run_s44_morning_pipeline.py`、`sim-portfolio/scripts/audit_live_data_interfaces.py` | 43 源健康检查、盘前全顺位待盯清单、反事实分差、持仓次日卖点树与 `14:55` 独立四板预告 |
| `09:25` | `com.claude.astock-0925-auction.plist`（`sim-portfolio/prompts/s45_wake_prompts/0925_auction.txt`） | `sim-portfolio/scripts/run_s44_morning_pipeline.py`、`sim-portfolio/scripts/s4_auto_signal_json_emitter.py` | `09:25` 集合竞价实况裁决，纯窄口径直出大 QMT 剪贴板参数块与信号 JSON（`09:15` 至 `09:30` 严守 1 至 3 句大白话秒回） |
| `13:45` | `com.claude.astock-1345-intraday.plist`（`sim-portfolio/prompts/s45_wake_prompts/1345_intraday.txt`） | `sim-portfolio/scripts/astock_intraday_check.py` | 午后护利（`+8.5%/+6.5%` 或 `+8.0%`）、二次炸板破 VWAP 与 `93%`/`98%` 严重异动监控 |
| `14:55` | `com.claude.astock-1455-tail.plist`（`sim-portfolio/prompts/s45_wake_prompts/1455_tail.txt`） | `sim-portfolio/scripts/duli_4b_tail_scanner.py` | 尾盘扫描独立四板候选并通报 `T-1` 量能过热警示 |
| `15:01` | `com.claude.astock-1501-eod.plist`（`sim-portfolio/prompts/s45_wake_prompts/1501_eod.txt`） | `sim-portfolio/scripts/s45_eod_closeout.py` | 收盘实盘/模拟盘双账对账、生成次日卖点计划 `tomorrow_sell_plan.json` `[runtime-created]` 与盘后复盘 |
| `09:45`/`14:40`/`15:25`/`15:30` | `com.claude.kpl-archive.plist`、`com.claude.zt-pool.plist`、`com.claude.qmt-bridge-ingest.plist`、`com.claude.astock-refresh.plist` | `sim-portfolio/scripts/kpl_archive.py`、`sim-portfolio/scripts/zt_pool_snapshot.py`、`sim-portfolio/scripts/qmt_bridge_daily_ingest.py`、`sim-portfolio/scripts/push_all.sh` | 开盘啦归档、涨停池快照、Windows 大 QMT 桥接回灌与公网同步 |

## 三、大 QMT 执行链、实盘对账与防呆红线

1. **QMT 实盘执行器**：现役主执行器为 `sim-portfolio/qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py`（兜底禁改 `sim-portfolio/qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py`）；Windows 端严禁大 QMT 直读 UNC 网络路径，只允许单向写日志镜像回 Mac，由 `sim-portfolio/scripts/qmt_bridge_daily_ingest.py` 定时入库对账。
2. **交易与隔离硬门**：模拟盘记账统一走 `sim-portfolio/scripts/execute_trade.py`（须满足 T0 三问本轮明确授权 + 真实市价）；跨席发信号必须过 `sim-portfolio/scripts/verify_isolation.py`（零持仓/资金泄露）。
3. **每日与每周必跑自检**：
   - 策略与代码门禁：`sim-portfolio/scripts/test_s44_live.py`、`sim-portfolio/scripts/test_s5_regime_engine.py`、`sim-portfolio/scripts/strategy_independence_guard.py`、`sim-portfolio/scripts/astock_catalog_ctl.py check`。
   - 手册与数据门禁：`infra/verify_manuals.py --owner astock`（要求 `0 errors`）、`sim-portfolio/scripts/audit_live_data_interfaces.py`（43 源全绿）。
   - 回测防假阴性红线：凡测 `10cm` 策略的次日 `09:25` 让路，严禁直接复用仅认 `20cm` 字典的旧让路分支，必须断言 `yield_evs > 0` 与全品种价格覆盖率 `== 100%`。

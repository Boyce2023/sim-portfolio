<!--
Status: ACTIVE
Owner: astock
Trigger: 盘前/集合竞价/盘中/收盘自动化排障、实盘对账、QMT桥接或查询全部策略层级与状态时
CodeGate: sim-portfolio/scripts/astock_catalog_ctl.py
Last-Verified: 2026-12-23
-->

# A股短线日频运维、QMT 执行与唯一策略总账手册（S6.2 / V25.4 含 QMT V25.5 原生尾盘四板）

> 覆盖交易日闹钟、零 token 机械预检、集合竞价发射、QMT V25.4/V25.5 桥接、盘中卖树、收盘对账与机器策略总账。通用平台能力路由、661+ 小工具速查（`infra/find_tool.py "<关键词>"`）与全局基建见 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`、`docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md` 与 `docs/90_内部_给Claude读/MANUAL_MAIN_INFRA_AND_OPS.md`；严禁写入任何动态持仓或流水战报（一律读 `sim-portfolio/portfolio_state.json`）。

## 一、机器策略总账与四层互斥架构（告别靠脑子记策略）

1. **唯一机器真源**：`sim-portfolio/data/astock_strategy_catalog.json`（与 `sim-portfolio/data/s4_strategy_registry.json` 由 `sim-portfolio/scripts/astock_catalog_ctl.py check` 强制对账）。
2. **四层严格互斥定义**（废除「独立策略 vs 副仓」模糊混叫）：
   - `L1_MAIN_CORE`：1 号主钱袋强占位核心 8 席（零梯队 `s_5ban` `P0.1`、`s_duli_kayidong` `P0.2` + 主仓 6 核心，绝不给低顺位让路）。
   - `L2_MAIN_YIELD`：1 号主钱袋尾部空仓让路层（吃主仓空仓日，次日 `09:25` 给高顺位让路；S6.2 现役 13+1 席主仓策略（含独立卡异动 P0.2 与末尾 astock2 科技 Top2 让位可调整尾槽），尾部为 `20cm` 让路三腿 `KeepZT` > `控异动双引擎 V3 (s_abn12)` `plan_A` 无条件让路 > `独立四板 (s_duli_4b)` `14:55` 空仓尾盘直买，次日 `09:25` `plan_A` 无条件让路，不让路则 `13:45` 未封涨停自动清仓，其中 `L2` 含 `L2_M30` 弱开斩仓）。
   - `STAGING_PENDING`：待定策略/等待区（原副仓与原观察池全部合并归拢，未进主仓，绝不碰主仓槽位、绝不向 Buwen 日常推送、绝不进 QMT 自动单）。
3. **强制生命周期门禁**：每条策略必标 `stage`（`IDEA` / `RAW_DISCOVERY` / `V3_OPT_IN_PROGRESS` / `V3_GATE_PASSED` / `LIVE_PROD` / `RETIRED`）与 `v3_gate` 布尔值；凡 `v3_gate == false` 一律为半成品，严禁当成品报上线配比。
4. **查询铁律**：凡回答任何策略归属、顺位、开关或让路规则，先跑 `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_catalog_ctl.py status`，严禁凭长对话记忆背诵；凡 Buwen 触发「明天早上拉一下票（全量的）」标准全量拉票，一律跑 `sim-portfolio/scripts/pull_tomorrow_all_candidates.py` 并按 `sim-portfolio/prompts/ASTOCK_PULL_TOMORROW_ALL_SOP.md` 只输出**现役实盘策略**精简三段版（绝不推 L4 观察池或废票墙）。

## 二、工作日 5 档交易闹钟与自动化脚本拓扑

全部由 macOS `launchd` 定时驱动，通过 `~/.claude/nexus/scripts/wake_session.py --cn-trading-day`（底层调用 `sim-portfolio/scripts/cn_trading_calendar.py` 2026 至 2027+ 法定节假日历，彻底取代裸 `weekday() >= 5`）唤醒 `astock` 并写幂等日戳文件（`~/.claude/nexus/logs/astock_bells_flags/sent_{TODAY}_{HHMM}.flag` `[runtime-created]`）；所有交易日脚本与 `launchd` 任务统一以 `sim-portfolio/scripts/cn_trading_calendar.py` 为 CN/US 交易日唯一真源：

| 触发时段 | LaunchAgent / 提示词入口 | 核心执行脚本 | 核心动作与产出 |
|---|---|---|---|
| `07:15` | `com.claude.astock-brief.plist` | `sim-portfolio/scripts/daily_brief_gen.py` | 盘前晨报生成 |
| 每日 4 轮（`18:25`/`21:30`/`07:50`/`09:12`） | `com.claude.1to2-premarket-sync.plist` | `sim-portfolio/scripts/rd_master_trading_data_sync.py` | 更新日线、公告、龙虎榜与 5 路在役盘前缓存（现役主仓 `s3_4to5` 阻断式 SLA 强校验，CN 节假日自动早退跳过），写 `sim-portfolio/data/rd_data_health_status.json` |
| `08:00` | `com.claude.astock-0800-premarket.plist`（`sim-portfolio/prompts/s45_wake_prompts/0800_premarket.txt`） | `sim-portfolio/scripts/astock_deterministic_preflight.py`、`sim-portfolio/scripts/run_s44_morning_pipeline.py`、`sim-portfolio/scripts/audit_live_data_interfaces.py` | 零 token 机械核齐 5 份盘前缓存/QMT 快照/明日卖单 7 必填字段/昨收盘回执并写入 `ashare` 隔离缓存（静默 `session_bus_ack` 不唤醒 `main`），输出 S6.2 全量理论过线标的表格（不筛高概率、只报涨幅 `%` 禁裸股价）、持仓卖点树与 `14:55` 独立四板预告；见独立五板必问 `astock2` 核实真板块 |
| `09:25` | `com.claude.astock-0925-auction.plist`（`sim-portfolio/prompts/s45_wake_prompts/0925_auction.txt`） | `sim-portfolio/scripts/run_s44_morning_pipeline.py`、`sim-portfolio/scripts/s4_auto_signal_json_emitter.py`、`sim-portfolio/scripts/render_v24_param_block.py` | `09:25` 集合竞价实况裁决，纯窄口径直出含 `TAIL_D4B_CANDS` 的 QMT V25.5 剪贴板参数块（`copy_text_verified()` 强制 UTF-8 回读校验，早盘一次粘贴即覆全天早盘与 `14:54/14:54:50` 原生尾盘四板；`09:15` 至 `09:30` 严守 1 至 3 句大白话秒回、只报涨幅 `%` 禁裸股价） |
| `13:45` | `com.claude.astock-1345-intraday.plist`（`sim-portfolio/prompts/s45_wake_prompts/1345_intraday.txt`） | `sim-portfolio/scripts/astock_intraday_check.py` | HTTP/2 并发只读午后护利（`+8.5%/+6.5%` 或 `+8.0%`）、二次炸板破 VWAP、独立四板 `13:45` 未封涨停自动清仓核验与 `93%`/`98%` 严重异动监控 |
| `14:55` | `com.claude.astock-1455-tail.plist`（`sim-portfolio/prompts/s45_wake_prompts/1455_tail.txt`） | `sim-portfolio/scripts/duli_4b_tail_scanner.py` | 尾盘终审独立四板候选并核对实盘快照与 `s4_live.log` 原生 `TAIL_D4B` 执行态（V25.5 已在 `14:54:00` 停泊换仓/`14:54:50` 空仓直买自动触发，早盘若已手动清停泊仓自动切空仓模式，不需二次复制），仅在需手动补单时辅发 `TAIL_DIRECT` 信号 JSON |
| `15:01` | `com.claude.astock-1501-eod.plist`（`sim-portfolio/prompts/s45_wake_prompts/1501_eod.txt`） | `sim-portfolio/scripts/s45_eod_closeout.py`、`sim-portfolio/scripts/astock_deterministic_preflight.py` | 收盘双账对账、按契约 7 必填字段生成次日 `tomorrow_sell_plan.json` `[runtime-created]`（手工持仓自动停泊 `manual_astock2_park`）与 `eod_done`，静默登记 `session_bus_ack`，并按 SOP 全量表格展示明日现役实盘策略理论可能过线标的（含尾盘独立四板，绝不推 L4 观察池），只报涨幅 `%` 禁裸股价 |
| `09:45`/`14:40`/`15:25` | `com.claude.kpl-archive.plist`、`com.claude.zt-pool.plist`、`com.claude.qmt-bridge-ingest.plist` | `sim-portfolio/scripts/kpl_archive.py`、`sim-portfolio/scripts/zt_pool_snapshot.py`、`sim-portfolio/scripts/qmt_bridge_daily_ingest.py` | 开盘啦归档、涨停池快照与 Windows 大 QMT 桥接回灌（`qmt_bridge_daily_ingest.py` 合并早盘卖出归因与 `14:55` 尾盘 `TAIL_DIRECT` 归因；`sim-portfolio/scripts/push_all.sh` 已退出 `launchd` 自动调度，仅按 S10 在 Buwen 明说 `push` 时手动执行） |

## 三、大 QMT 执行链、实盘对账与防呆红线

1. **QMT 实盘执行器**：现役主执行器为 `sim-portfolio/qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py`（V25.5 模块化构建，严格单线程白名单 `{"datetime","json","math","os"}` 严禁 `import threading`，含开盘 `09:30:15` 后 `3s` `bid1` 上行暂缓下行即发卖、`manual_astock2_park` 停泊托管与黑名单保护、早盘一次粘贴驱动的原生 `TAIL_D4B` 尾盘四板（`AUTO_JSON_ENABLED=False` 下 `14:54:00` 换仓/`14:54:50` 空仓直买，停泊早卖自动切空仓）、`13:45` `CLOSE_1345_NOT_ZT` 与 `09:25` `plan_A` 防笼子让路；兜底禁改冻结版 `sim-portfolio/qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py`）；Windows 端严禁大 QMT 文件读盘，只允许 `"wb"` 单向写 `s4_live.log` 回 Mac，全量代码同步放共享盘防 RDP 剪贴板丢包，Mac 模拟仅算前置筛选须经 Windows 真机启动读 `s4_live.log` 验收。
2. **交易、隔离、报盘与救市零降质硬门**：模拟盘记账统一走 `sim-portfolio/scripts/execute_trade.py`（须满足 T0 本轮明确授权 + 真实市价）；跨席发信号必须过 `sim-portfolio/scripts/verify_isolation.py`；例行回执统一走 `infra/session_bus_ack.py post` 不唤醒 `main`。**汇报与防错铁律**：① 对外报盘一律只说涨幅 `%` 禁报裸股价（元），除非 Buwen 明确问价或 QMT 参数块必需；② 问救市/国家队/护盘第一条命令必直接跑 `sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py`（底层封装 `csrc_national_team_monitor.py`，严禁手写 `qt.gtimg.cn` 查宽基）；③ A 股任何过池与复盘永久禁因亏损/连亏屏蔽非 ST 股；④ 报任务进度只报真实已完/总数、当前步与实测速率，估不准直说没法估禁画饼 ETA；⑤ `astock_qmt_screenshot_ocr.py` 仅作索引辅助、`astock_pit_news_search.py` 下结论前必调 `fetch_full_record()` 读原文、遇 fail/`WARN` 禁 `rtk` 必须看完整原输出。
3. **每日与每周必跑自检**：
   - 策略与代码门禁：`sim-portfolio/scripts/astock_deterministic_preflight.py`、`sim-portfolio/scripts/verify_astock_live_parity.py`（接入 `08:00` 自动盘前）、`sim-portfolio/scripts/test_qmt_v253_execution_stress.py`（`9` 项 QMT 压测）、`sim-portfolio/qmt/v25_modular/test_tail_d4b_native.py`（`8` 项 V25.5 原生尾盘四板回归）、`sim-portfolio/scripts/test_astock_hypothesis_properties.py`（`9` 属性 `540` 样例）、`sim-portfolio/scripts/test_s6_engineering_stress.py`（`16` 项 S6.2 压测）、`sim-portfolio/scripts/test_v25_autojson_pipeline.py`、`sim-portfolio/scripts/test_s44_live.py`、`sim-portfolio/scripts/test_s5_regime_engine.py`、`sim-portfolio/scripts/strategy_independence_guard.py`、`sim-portfolio/scripts/astock_catalog_ctl.py check`、改码后必过 `infra/auto_code_gate.py`。
   - 重度回测队列与工具速查：凡 `>6GB` 重回测强制套 `/opt/homebrew/bin/python3.13 infra/heavy_backtest_lock.py --label <tag> -- <cmd>` 防 32GB Mac Swap 抖动；找现成脚本先跑 `/opt/homebrew/bin/python3.13 infra/find_tool.py "<关键词>"`。
   - 手册与数据门禁：`infra/verify_manuals.py --owner astock`（要求 `0 errors`）、`sim-portfolio/scripts/audit_live_data_interfaces.py`（全量 S6.2 数据源与现役脚本全绿）。
   - 回测防假阴性红线：凡测 `10cm` 策略的次日 `09:25` 让路，严禁直接复用仅认 `20cm` 字典的旧让路分支，必须断言 `yield_evs > 0` 与全品种价格覆盖率 `== 100%`。

## 四、S6.2 实盘工程防错、多轮 Debug 与上线门禁规范

### 1. 多轮工程 Debug 与独立红队标准流程（重大改动必走三轮）
1. **第一轮（分文件隔离查改）**：按核心调度发射、连板主策略、尾部与盘中监控、测试门禁拆开文件所有权并行排查修改，严禁两路改同一文件。
2. **第二轮（实跑建缓存加对抗红队）**：必须真跑全部 5 份策略 `--build-cache`（不只跑读旧缓存的 `--premarket`，防局部变量或初始化崩溃漏网），并派独立只读高阶红队专门击穿新改代码。
3. **第三轮（清零加复验）**：红队打出的每条 P0/P1 全部补写对应自动化回归用例进 `sim-portfolio/scripts/test_s6_engineering_stress.py`，全量重跑直到红队给出 `ALL_CLEAR`；结项前必须逐份核查 5 份真实盘前缓存、`sim-portfolio/portfolio_state.json`、`sim-portfolio/qmt/qmt_bridge/daily_order_signal.json` 与 `s4_bigqmt_autojson_executor.py` 未被测试污染。

### 2. 已踩实锤的 10 条实盘工程铁律（严禁复发）
1. **异常一律 fail-closed**：`A1` 至 `A4`、`NO_PROMOTE`、`s_high` 熔断、公告库、账号空仓检查（`volume > 0`）任何异常或缺失一律拦单报错，严禁 `except: pass` 或 `return True` 假放行。
2. **字典键维度严格对齐**：`defaultdict(list)` 查表必核元组维数（如 `fast_high_dragon_today.py` 龙虎榜 `(dt, c6, tid)` 3 元组绝不可误查 2 元组，防静默清空龙虎榜）。
3. **全路径同步接线**：凡新增熔断、扣分、不顶位或弱退规则（`s_high preW1`、`s_2to3 S5.0`、`s_1to2 S1c`），必须同步打通单策略脚本、`fast_v22_shadow_today.py`、`v231_auto_signal_json_emitter.py`、`run_s44_morning_pipeline.py` 与 `astock_intraday_check.py`。
4. **三处固定顺位 100% 统一**：`fast_v22_shadow_today.py`、`v231_auto_signal_json_emitter.py` 与 `s44_rules_engine.py` 统一遵守 `S6.2` 固定顺位，绝不允许 `s_4to5` 抢跑 `s_3to4`/`s_high`/`s_2to3`；高顺位熔断暂停时必须正常顺延给低顺位，绝不早退空仓。
5. **毒丸与监管函严格分离**：全线毒丸正则必含 `立案告知书`，先判纯毒丸再对监管问询函单独去良性回复，严禁把问询函回复或普通异常波动风险提示混进 90 天毒丸误杀（`S4_Pure` 需 `reg_risk>0`，严禁对其误加含风险提示的 `tox90`）；公告截止用 `buy_date 09:25:00` 覆盖买日盘前新毒丸。
6. **多日单与让路卖点必须落实到发射器**：`s_abn12` `C3_A14` 第 1 个可卖日显式设 `SELL_1455_MODE="NONE"`、到期日设 `"CLOSE_NOT_ZT"`，并由 `s_abn12_active_pos.json`、实盘快照、卖单计划三源维护同股锁；`L2_M30` 腾讯拉昨收失败回退 `stock_flow_chip_pit.parquet` 昨收；`_lookup_prev_ret_safe` 仅对 `30/68` 20cm 映射 `0.20` 且核对精确 `T-1`。
7. **拒读无日期卖单与盘前假报价**：`tomorrow_sell_plan.json` 严校 `plan_date == trade_date`；腾讯实时报价必校 `f[30]` 落入 `q_dt > sig_date` 且 `q_hhmm >= "0925"`、强制 `f[5] > 0`（严禁回退 `last_px` 造假 `open_ret=0`）；晚间盘前推算目标买日而非硬用当天日期。
8. **并发线程禁导 `astock_data_layer`**：并发跑管线时导入 `astock_data_layer` 会向 `sys.modules` 注入 `yfinance` 触发 D12 断言炸掉主策略，一律改用纯腾讯直连。
9. **兼容 `portfolio_state.json` 列表持仓**：`accounts.a_share.positions` 为 `list`，读取持仓必须同时兼容 `list` 与 `dict`，杜绝缺卖单时 `09:25` 抛 `AttributeError`。
10. **测试与盘中写回防污染真实文件**：`09:12` 后复算写回 `high_dragon_premarket_cache.json` 必须核验 `cb_paused` 键与候选代码集一致；`test_v25_autojson_pipeline.py` 与 `test_s6_engineering_stress.py` 必须隔离 `BRIDGE_DIR` 与临时目录，跑完后仓库根目录零残留。

### 3. 老文档归档与大矩阵清理规程
1. 作废老文档先查零引用后移入 `sim-portfolio/_archive/YYYYMMDD_说明/`（严禁直接删除），并过 `infra/verify_manuals.py --owner astock`。
2. 历史回测无引用 `.pkl`/`.npz`/`.parquet` 矩阵文件交给 `main` 走 `infra/quarantine_backtest_caches.py` 隔离清理，保留全部报告与现役白名单依赖。

## 五、全员共享能力复用索引（对齐 `SHARED_CAPABILITIES_CATALOG.md`）

1. **总目录入口**：遇跨席工程、飞书、Excel、爬虫、OCR 或门禁问题，先查 [SHARED_CAPABILITIES_CATALOG.md](../../docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md)（严格守 A 股机械与美股慢账隔离，仅复用通用工程与只读数据）。
2. **本席高频复用的 5 项跨席绝活**：
   - 游资题材记忆与 HHI 复核：`sim-portfolio/scripts/build_youzi_catalyst_memory_pit.py --query-code <6位码>`（`astock3` 维护，只读消费 `stock_youzi_catalyst_memory_5y_pit.parquet`）；
   - 大表盘后切片提速：`sim-portfolio/backtests_astock2/tools/cn_5m_warehouse_duckdb.py`（DuckDB 下推过滤 5m 大表）与 Polars `partition_by` + `infra/parallel_compute_policy.py`；
   - 委婉澄清公告原文核验：`~/.claude/session-remote/parse_personal_doc.py` 配 `sim-portfolio/scripts/astock_pit_news_search.py`（先定位主键再调 `fetch_full_record()` 读原文）；
   - 改码质量门禁：`infra/auto_code_gate.py` 与 `infra/pre_commit_quality_gate.py`（配本席 `verify_astock_live_parity.py` 与 `test_astock_hypothesis_properties.py`）；
   - 飞书与 Excel 无损备查：飞书改页先看蓝字 Dual Guard（`text_color in (4,5,6)` 跳过、`pick_feishu_native_core.py` 宽表折叠 `fields=[3]`），改用户 Excel 走 AppleScript + XML 哈希校验不跑 `openpyxl.save()`；剪贴板统一传 `LANG/LC_ALL=en_US.UTF-8` 并回读双哨兵。
3. **近期已落地改进项（2026-12-22 结项）**：① 已在 `render_v24_param_block.py` 落地 `copy_text_verified()` 强制 `LANG/LC_ALL=en_US.UTF-8` 并经 `pbpaste` 双哨兵回读永久根治剪贴板截断；② 已对齐 `score_3to4_v31_card.py` 消除 S6.2 漂移；③ 已上线 QMT V25.5 原生尾盘四板（单次早盘粘贴覆全天）并经 `18890995` 真机验证。

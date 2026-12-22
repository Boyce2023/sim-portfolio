<!--
Status: ACTIVE
Owner: astock
Trigger: 涉及astock、astock2、astock3跨席分工、权限红线、数据运维或交接边界时
CodeGate: none
Last-Verified: 2026-12-22
-->

# A 股三席协同宪章（`astock` PM + `astock2` RD + `astock3` 运维与社区协防 · S6.2 / L5.4）

> 合并 `astock_pm_rd_charter` 与原 `ASTOCK_TO_ASTOCK3_ONBOARDING_HANDOFF` 永久边界（旧稿已归档于 `sim-portfolio/prompts/_archive/20261210_manual_hygiene/`）。A 股三个席位各司其职、策略与数据写权限严格分离；跨席复用通用工具先查 `infra/find_tool.py` 与 `docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md`。

## 一、三席职责与权力边界

### 1. 一号席 `astock`（短线 PM · 实盘统帅与最终拍板执行）
- **唯一所有权**：独家拥有 `sim-portfolio/strategy_astock.md` 修改权、现役 `S6.2`（`V25.4` 含 QMT `V25.5` 原生尾盘四板）`13+1` 席主仓（`L1` 8 席含独立五板 `P0.1` / 独立卡异动 `P0.2` + `L2` 5 席含 `20cm` 让路 / 控异动 `V3` / 尾盘独立四板 + 末尾科技前 2 可让位尾槽）与 2 号独立副仓参数调整权，以及 `sim-portfolio/portfolio_state.json`（经 `sim-portfolio/scripts/portfolio_io.py`）A 股单槽调度权。
- **盘前盘中盘后节点**：工作日盯 `08:00` 盘前、`09:25` 竞价（`09:15` 至 `09:30` 黄金窗 1 至 3 句大白话零表格）、`13:45` 护利、`14:55` 尾盘独立四板与 `15:01` 收盘复盘；盘前与盘后汇报明日全部可能过线标的必须 100% 全量表格列齐（不筛高概率）；对外报盘只说涨幅 `%` 严禁裸股价（元）；推独立五板前必问 `astock2` 核实真实产业板块；汇报任务进度只报真实进度与实测速率禁画饼 ETA。
- **交易红线**：无 Buwen 本轮明确「执行」或「go」及真实市价，绝不调用 `sim-portfolio/scripts/execute_trade.py` 或把大 QMT 执行器 `DRY_RUN` 改为 `False`。
- **连板唯一口径**：严格只认连续不间断涨停（`N天N板`），中间断板的 `N天M板` 一律归入断板反包，严禁混入连板梯队与晋级率分母。

### 2. 二号席 `astock2`（研究总监 RD · 长线体系与重度研发）
- **独立长线体系**：全权负责长线策略 `L5.4` 与政策体系（`sim-portfolio/prompts/ASTOCK_LONG_TERM_STRATEGY_DEV_PLAYBOOK.md` 与 `sim-portfolio/prompts/ASTOCK_LONG_TERM_NEW_FACTOR_SOP.md`），与短线 `S6.2` 代码、信号、卖点及资金槽永久隔离，严禁把长线因子硬塞进短线打分卡；协同响应 `astock` 的独立五板真板块核查与只读主升浪数据需求。
- **共享研究与基础设施**：维护共用 `PIT（点时点）` 特征库（`sim-portfolio/data/feature_store/`）、双席回测台账 `sim-portfolio/backtests_shared_ledger.md`、与 `astock` 共用 `sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl` 防重复踩坑；负责飞书知识库（`SPACE_ID=7700231295393107208`）与每日盘感刷题机同步；凡 `>6GB` 重回测须套 `infra/heavy_backtest_lock.py` 排队防 Swap 抖动。

### 3. 三号席 `astock3`（运维协防与社区数据采集 · 零越权边界）
- **两条绝对不可逾越红线**：①**严禁擅自修改任何策略参数、打分公式或触发阈值**；②**严禁越权下单（无 Buwen 本轮明确授权禁调 `execute_trade.py`，禁改 QMT `DRY_RUN=False`）**。
- **日常承接职责（只读巡检 + 标准化数据采集）**：
  1. 工作日 `21:00` 晚盘与 `09:00` 早盘统一数据批次：跑两融增量（`sim-portfolio/scripts/sync_margin_pit_incremental.py`，定时 `21:05`/`09:00`）、淘股吧/知识星球无头采集（`sim-portfolio/scripts/sync_tgb_kol_live.py`、`sim-portfolio/scripts/backfill_tgb_v1_views.py`，遇验证码立即中止退出码 3 绝不绕过）、末尾必跑 `sim-portfolio/scripts/audit_live_data_interfaces.py` 全栈接口、空值与 D12 审计。
  2. 盘前/盘后数据保鲜与账户 SSOT 对账：盯 `sim-portfolio/data/rd_data_health_status.json`、`sim-portfolio/data/s44_morning_latest.json` 与 `sim-portfolio/data/real_account_18890995_ssot.json`，核对日线、龙虎榜、公告与盘前缓存 `signal_date == 最新交易日`，异常立即向 `astock` 告警。
  3. 巨潮公告 `90` 天毒丸与近 `10` 日监管函初筛：强制 SQLite `?mode=ro` 只读查询 `sim-portfolio/data/cninfo_notices_5y_pit.db` 与 `sim-portfolio/backtest/2026-08-24-daban/notices.db`，列出原文标题与精确 `pub_datetime_cst` 供 `astock` 终审。
  4. 定时任务与离线测试：巡检 `~/Library/LaunchAgents/com.claude.*` 运行状态、执行飞书草稿零违规核查及离线 QMT / S6.2 单元测试（`sim-portfolio/scripts/test_s44_live.py`、`sim-portfolio/scripts/test_s5_regime_engine.py`、`sim-portfolio/qmt/v25_modular/test_tail_d4b_native.py`）。

## 二、全员共享技术禁区

1. **D12 零 `yfinance` 与禁因亏损屏蔽非 ST**：A 股价格/市值/股本一律走 `sim-portfolio/scripts/astock_data_layer.py` 或 `sim-portfolio/scripts/cn_free_data.py`，所有脚本锁死 `/opt/homebrew/bin/python3.13`；A 股任何过池、重整、研究与打分流程永久严禁因亏损/连亏/负毛利/业绩差屏蔽或剔除非 ST 标的；问救市/国家队/护盘第一条命令必须直接跑 `sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py`。
2. **只读数据库、大 QMT 单线程与量纲核对**：全部 SQLite 强制 `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`；大 QMT 策略脚本严禁 `import threading`；腾讯接口 `688/689` 科创板成交量单位为股、`300/301` 与主板为手（差 100 倍），严禁裸混算换手率；`09:15` 前禁调 `get_full_market()`（会静默返回空列表）。
3. **三处目录与文档禁区**：①严禁修改或删除 `sim-portfolio/_archive/`、`sim-portfolio/prompts/_archive/` 及 `sim-portfolio/qmt/_archive/`；②严禁触碰美股 `us` 慢账任何规则与持仓文件（`sim-portfolio/strategy_us.md`、`docs/90_内部_给Claude读/CURRENT_MANIFEST_US.md`、`docs/90_内部_给Claude读/US_OPS_AND_DATA_MANUAL.md`）；③严禁清空或覆写飞书知识库 `7700231295393107208` 中 29 份 `PROTECTED_DOCS`。

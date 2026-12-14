<!--
Status: ACTIVE
Owner: us
Trigger: 进入美股慢账研究、个股评估、持仓复核或调仓前必读
CodeGate: sim-portfolio/scripts/us_thesis_review.py
Last-Verified: 2026-12-14
-->

# 美股投资策略与慢账运行准则

## 一、主权冻结与两本账边界（最高优先级）

1. **主权移交与零自动调仓**：美股千万美元账户由 Buwen 全权接管，永久冻结一切 Agent 自动与半自动调仓，远端 Railway 推送保持禁用。
2. **唯一合法改仓条件（`T0`）**：仅当 Buwen 在本轮对话中明确指定标的、数量或比例并说出「执行」或「go」时，方可调用 `sim-portfolio/scripts/execute_trade.py` 代为记账。实时持仓、现金与杠杆一律直读 `sim-portfolio/portfolio_state.json`（注意 `positions` 为 `list`，禁调 `.items()`），手册不记录静态快照。
3. **美股慢账铁律**：A 股与美股彻底分账。美股取消机械价格止损（跌破成本不自动砍仓，浮亏超 `15%` 仅触发基本面三问复核）。
4. **唯一合法卖出理由**：① 基本面论点被事实证伪（订单取消、份额丢失、技术替代或核心壁垒破坏）；② 核心催化兑现且市场预期打满；③ 换入风险收益比明显更优的标的。
5. **估值与防伪红线（`D8`）**：只允许使用标明 `G1` 至 `G4` 硬出处的 `PEG`（`G1` 公司指引 / `G2` 订单长协 / `G3` TTM 事实 / `G4` 产业链交叉），禁单用 `Fwd PE` 或引卖方目标价；同步核验毛利/营业利润同比（`>=10%` 防过路费假营收）与稀释股本同比（`<=5%` 防摊薄）。

## 二、现役触发器与代码门禁

| 编号 | 触发场景 | 执行动作 | 现役代码落点 |
|---|---|---|---|
| `T9` | 盘后例行复核或审视持仓 | 盖住成本与浮盈亏做反处置盲审，核对供给壁垒、盈利驱动与前瞻催化，退出码必须为 `0` | `sim-portfolio/scripts/us_thesis_review.py` + `sim-portfolio/config/us_thesis_invalidation.json` |
| `T12` | 卖出个股致总杠杆低于 `1.80x` | 仅提示杠杆水位及需补足敞口，是否补买 `QQQ`/`SPY` 或主动降杠杆由 Buwen 拍板，不自动买 | `sim-portfolio/scripts/execute_trade.py` |
| `T19` | 收到 `research` 三行决策卡 | 对照实时持仓给出「买或不买，若买换出哪只」的二元裁决，追加写入 `sim-portfolio/data/t19_verdicts.jsonl`，禁写「继续观察」 | `sim-portfolio/data/t19_verdicts.jsonl` |

## 三、取价、原件核查与跨席协同

1. **全时段取价与北京时间口径**：美股常规收盘与历史库统一读 `sim-portfolio/data/us_price_db/all_daily.parquet` 或 `sim-portfolio/scripts/us_market_utils.py`；非正盘（夜盘/盘前/盘后）必须调用 `us_market_utils.fetch_us_23x5_live_quotes()`，禁止把盘后旧价误报为实时夜盘价。所有美股事件一律换算为精确「北京时间 X 月 X 日 HH:MM」。
2. **外部检索量级校验**：调 `SEC EDGAR`、`13F` 或财报接口时，先核命中条数是否合常识，偏少立刻拆查参数语法；`13F` 必做单价中位数防千美元量纲错位。
3. **一手原件与飞书真源**：评个股与财报必先查飞书《财报纪要 / 2026Q3 财报季专区》（活跃空间 `7702350621394947083`，经 `us_market_utils.list_feishu_q3_earnings_nodes()` 读取）及本地模型；归因业绩异动必看原表前三项金额。
4. **运维排班与调仓四步同步**：全部在役脚本、9 个 LaunchAgent 排班、交易闸门与跨席协议收口于 `docs/90_内部_给Claude读/US_OPS_AND_DATA_MANUAL.md`，总入口清单见 `docs/90_内部_给Claude读/CURRENT_MANIFEST_US.md`。每次新开仓或清仓同一轮必同步更新 `sim-portfolio/config/us_thesis_invalidation.json`（清仓移入 `closed_positions_archive`）、补齐 `sim-portfolio/config/unified_theme_map.json`、涉及 T4 覆写或新卡时补录 `sim-portfolio/data/t19_verdicts.jsonl`（带 `ts` 字段），并跑通 `sim-portfolio/scripts/us_thesis_review.py`（退出码 `0`）与 `sim-portfolio/scripts/session_view.py`。
5. **每日早盘跨席同步**：美股交易日次日早上将隔夜指数、美债、板块分化与重大催化整理错峰同步 `research` 与 `pick`（标明无需回复）。
6. **平台原生能力与 Google AI 工具强制路由（2026-12-14，详见 `PLATFORM_CAPABILITY_ROUTER.md`）**：查美股 `8-K`/`10-Q`/`Form 4`/`XBRL` 优先调 `sec-edgar` MCP（`analyze_8k`、`analyze_form4_transactions`、`compare_periods`、`get_financials`）；查医药临床试验、文献与美联储宏观序列优先调 `personal-suite` MCP（`clinical_trials_search`、`pubmed_literature_search`、`fred_macro_series`）；海外财报电话会与 CEO 演讲视频优先用 `infra/google_ai/youtube_intel.py`（带 `[MM:SS]` 原话与 `G1` 指引），本地音频用 `infra/google_ai/transcribe_audio.py --translate-zh`；前 5 重仓跨 4 季 `10-Q` 口径漂移用 `infra/google_ai/notebooklm_bridge.py`（硬过滤 `thirdbridge`），百页原件用 `gemini_web_tools.py`，回查历史错题用 `semantic_vault.py search`；汇报组合杠杆、多维筛选与情景对比优先用原生 `generative_ui`。日常排班含周二至周六 `07:30` `com.claude.us-daily-sync`（末尾已串行接入 8 秒 `us_v4_weekly_refresh.py` 消除工作日 V4 滞后）及周六 `07:45` `com.buwen.us-sat-price-sync`（补齐周五美股收盘价入账）。`gdrive`/`gsheets` 仅在用户发链接时只读，`banana3`/`computer_use`/`tts`/`live_voice` 排除不碰。

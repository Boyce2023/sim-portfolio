# 美股慢账系统总交接（US_HANDOFF · 2026年11月16日现役唯一真值版）

`美股千万美元账户自2026年11月9日起由Buwen全权接管并永久冻结自动调仓，本文件第1行起即为现役权威状态。`

> 历史归档：2026年6月早期版本（原 §§1 至 5）已按 S15 制度拆入 `sim-portfolio/_archive/20261116_us_legacy_root/US_HANDOFF_20260616_s1_to_s5_archived.md`。

## 一、账户主权、冻结铁律与最新账面锚点

1. **主权移交与操作全停（最高优先级）**：
   - 美股账户初始本金重置为 `$10,000,000.00`，由 Buwen 本人全权接管，永久冻结一切自动与半自动调仓。
   - **唯一合法改仓条件（`T0` 硬锁）**：仅当 Buwen 本轮在对话中明确指定标的代码、买卖数量或比例并下达执行指令时，方可调用 `scripts/execute_trade.py` 代为记账保存；未经本轮明示严禁触碰持仓。
   - **远端推送禁令**：`/Users/huaichuaibeimeng/claude-projects/nexus-package` 的远端推送已锁死为 `DISABLED_PER_BUWEN_20261109`，严禁触发 Railway 推送。
2. **现役持仓（当前 12 只）与账面核对口径**：
   - 唯一真源：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/portfolio_state.json`（只读衍生视图 `sim-portfolio/session_view_us.json`；注意 `positions` 为数组 `list`，严禁调 `.items()`；任何汇报前必重读 SSOT 加 `yf` 最新价）。
   - 现役 12 只持仓以 `portfolio_state.json` 为唯一真源（2026年11月24日建仓 `LRCX`，12月1日清仓 `HALO`、减仓 6% `AAPL` 并重仓黄金 `IAG` 与 `RGLD`；当前涵盖生命科学 `NTRA/LLY`、黄金 `IAG/RGLD`、AI 边缘网安 `NET`、半导体 `LRCX/TSM/NVDA`、大科技 `MSFT/AAPL`、太空与能源 `SPCX/LNG`）。
   - 截至 `2026-11-16` 盘前快照视图：`total_assets = $10,322,805.81`，`total_invested = $17,154,670.32`（杠杆 `1.66x`），融资现金 `-$6,831,864.51`。
   - 已知缓存字段说明：顶层 `us.return_pct` 仅在交易执行时刷新，净值真实涨跌一律按 `(total_assets / 10,000,000 - 1)` 实算；`T12` 自动补宽基 ETF 条款在接管冻结期内不自动触发。
3. **遗留定时脚本限制**：
   - `com.claude.us-morning-rebalance.plist` 与 `com.claude.us-sentinel-daemon.plist` 仍在系统 `LaunchAgents` 挂载，未经 Buwen 明示严禁自行卸载 `plist` 或移走对应脚本；收到其唤醒消息一律仅作静默监控核验、零自动交易。

## 二、现役核心资产、飞书真源与跨席协同契约

1. **现役规则与配置**：
   - 慢账准则：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/strategy_us.md`
   - 证伪条件配置：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/config/us_thesis_invalidation.json`
   - 清单游标：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/CURRENT_MANIFEST.md`
   - Buwen 美股活认知与选股边界字典：`memory/buwen_us_stock_brain.md`（永久排除 FIX/EME 人力外包施工、纯创新药、SPGI 等利率周期票；后续重点看 VRT/GEV 设备；看好黄金重仓；记录 NTRA/LNG 认知锚点）。
   - **美股 `23/5` 交易与实时取价规则（2026年12月6日起生效）**：夜盘 `21:00至04:00 ET`（冬令时 CST `10:00至17:00`）、盘前 `04:00至09:30 ET`、正盘 `09:30至16:00 ET`、盘后 `16:00至20:00 ET`，每日仅 `20:00至21:00 ET` 休市 1 小时。`yfinance` 暂不返回夜盘实时价，非正盘查价必须统一调用 `us_market_utils.fetch_us_23x5_live_quotes()`（Sina US 批量 + Nasdaq API 回退，带精确 EST 时间戳），禁止把周五盘后旧价误报为当前夜盘价。
   - 模型锁定：主会话与 `workflows/judge-refresh.js` 锁定 `gemini-4-neon-high`，后台子任务走 `claude-headless`（`gemini-4-hydrogen-medium` 或 `high`，禁用 `low`）。
2. **飞书知识库与真财报防伪底表**：
   - 《2026Q3 财报》空间：`space_id = "7614873368775544429"`（评任何美股个股前必先核查该空间既有季报与电话会底册，遵循 `LLY` 八段平铺格式、每表 `<=5` 列、零折叠框）。
   - 《选股与策略》空间（`space_id = "7681220535547743183"`）下《真财报防伪体检与去水分名单》：`node_token = "Hadcw8LVpiaU6TkThSVchIcTn8b"`，对应本地现役底表 `/Users/huaichuaibeimeng/claude-projects/output/pick_30y_overhaul_20261111/clean_121_true_financials_audit_20261113.csv`。
   - 估值与防伪硬门（`D8` 加 11-13 中游防假营收检查）：唯一允许使用标明 `G1` 至 `G4` 硬出处的 `PEG`（严禁单用 `Fwd PE` 或引卖方一致预期）；必须同步核验毛利或营业利润同比增速（`>=10%`，防 `EPD`/`OKE` 商品过路费假营收）及稀释总股本同比增速（`<=5%`，防增发摊薄）。
3. **跨席对接契约（2026年11月16日七席宪章定版）**：
   - **`pick` 至 `us`**：默认只看 `PIT（点时点）` 正式榜 `output/us_quant_value_scorecard_30y_20261115/v20_final_production/v21_05b_formal_board_pure_pit.csv`（按 `overfit_audit_pick_astock_20261116.md` 审计结论，`K10` 已淘汰、`K5` 未过 `HLZ t>=3` 与 `DSR>=95%` 仅作候选参考，入池前必过 `us` 独立 `D8` 与 `clean_121` 真财报防伪验算），禁直读 `xbrl_master_enriched` 静态估值列做回测，按 2026年12月7日 Buwen 口径纠偏取消「永久排除名单」硬屏蔽：所有硬件、云与海外硬科技全量透明汇报，商业模式偏好（如不碰 MEP 人力外包 `FIX`/`EME`、单管线创新药、利率周期交易所）仅作风险提示标签，详见 `memory/buwen_us_stock_brain.md`。
   - **`research` 至 `us`（`T19` 三行决策卡）**：接卡后在下一复核日对照当前 11 只持仓，给出「买或不买，若买建议换出哪只已兑现或低性价比持仓供 Buwen 拍板」的二元裁决并追加保存至 `sim-portfolio/data/t19_verdicts.jsonl`，禁写「继续观察」或「等回调」。

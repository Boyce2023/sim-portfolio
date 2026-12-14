<!--
Status: ACTIVE
Owner: us
Trigger: 新建或恢复 us 会话时兼容过渡入口（已收口至 CURRENT_MANIFEST_US.md，待 AGENTS.md 切换指针后按 7 天规则归档）
CodeGate: infra/verify_manuals.py
Last-Verified: 2026-12-14
-->

# 美股慢账交接过渡指针（已收口至正式手册）

按 `docs/90_内部_给Claude读/MANUAL_META_STANDARD.md` 7 天交接文档规矩，本文件全部长期规矩、脚本排班与数据契约已正式吸收至 L1/L2 手册；本文件仅作兼容指针保留，待 `AGENTS.md` `S11` 与 Session Boot 切换完成后整份归档。

- L2 唯一入口清单：`docs/90_内部_给Claude读/CURRENT_MANIFEST_US.md`
- L1 策略与主权红线：`sim-portfolio/strategy_us.md`
- L1 运维、排班与数据契约全手册：`docs/90_内部_给Claude读/US_OPS_AND_DATA_MANUAL.md`
- 活认知与时间/归因口径：`~/.claude/projects/-Users-huaichuaibeimeng-claude-projects/memory/buwen_us_stock_brain.md`
- 唯一账本真源：`sim-portfolio/portfolio_state.json`（重置本金 `1,000` 万美元，基准日 `2026-11-06` 收盘 `SPY 735.29` / `QQQ 656.10`；严守 T0 零自动调仓与零未授权推送）

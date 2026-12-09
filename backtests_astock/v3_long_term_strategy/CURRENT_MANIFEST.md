# `L4.8` 长线全仓终版唯一真源清单（CURRENT_MANIFEST · 2026/12/09 正式定版）

* **正式定位**：A 股长线全仓终版 **`L4.8`（`L4.8_S5_HNVETO_NOBT`）**，在 `L4.7` 基础上叠加五分支定制资金关注度（知识星球沉寂让位 + 分支研报/机构龙虎榜加减分 + 公募拥挤惩罚与头部基金经理进攻加分 + `PB` 股东户数单期大增 `>= +10%` 拉黑），已移除无门槛 `POL` 机构大宗扣分，`100%` 全仓轮动。
* **终版绩效与硬核验（2026-12-09 全通）**：全期复利 **`1,327.80x`**（`120 bps` **`640.42x`**、最大回撤 **`-24.78%`**、Calmar（卡尔玛）**`9.65`**），`DEV 5Y` **`285.44x`**、`Z25` **`14.41x`**、`2026 OOS（样本外）` **`4.65x`**（`VLT` **`7.41x`**），等权全期 **`31.49x`**（`EW VLT 3.24x`）；`trunc_2024-12-31` 截断 `56/56` 笔零误差；5 关键日实盘与回测对齐 `max_diff <= 4.93e-07`。
* **空仓大盘带砸补买（T+2 正式规则）**：沿用 `L4.7` 机制（空仓且非消费空仓日，昨日非弱托底第 `1` 名次日开盘至收盘跌超 `4%` 且全市场涨家比 `< 30%`，次日 `09:25` 生成 `BUY_T2_CATCHUP`）。
* **核心脚本与定时任务**：`l48_attention_rules.py` + `l46_rules.py` + `l41_live_engine.py` + `l41_theme_taxonomy.py` + `v3_daily_pipeline.py`（`20:30` / `08:35`）+ `live_auction_scan.py`（`09:25`，含过线前 3 名与非科创第 1 名播报）；`v3_live_state.json` 当前为空仓 `CASH`。
* **L4.8 上游数据源（日更 `lag=0d`，断更自动放行）**：`zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet`、`a_broker_reports_5y_pit.parquet` + `_live_cache/em_reports_delta.parquet`、`clean_lhb_5y.parquet` + `feature_store/stock_flow_chip_pit.parquet`、`a_fund_holdings_pit_2015_2026.parquet`、`v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet`、`attention_pit/holder_num_pit_2021_2026.parquet`、`feature_store/zsxq_pit_theme_overlay.parquet`（已修复早盘 `ov_asof` 严守上一收盘日）。
* **历史备份与回滚**：切前备份位于 `~/.claude/nexus/backups/l47_to_l48_20261209/` 与 `~/.claude/nexus/backups/l48_remove_bt_20261209/`；`L4.6.1`/`L4.6`/`L4.5` 备份完整留存。

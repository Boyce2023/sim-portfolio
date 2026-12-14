# L5.4 实盘升级与 L5.1 宽口径清理验收报告（2026-12-15 CST）

结论：已完成 `L5.4`（`L54_POL_HYB_POLPURE_15D`）全套实盘升级与 `L5.1 Wideband Backup` 清理，全部 5 项强制终测均以 `exit=0` 实测通过。`verify_l54_live_parity.py` 验证 25 个严格日、7 个历史补位日、4 个因果让路日、2024-12-31 双重物理截断与 12 项 fail closed 故障注入全部零异常通过；现网 `v3_live_state.json` 保持 `slot1.position=null` 空仓并完成版本切换。

## 一、备份归档与 L5.1 宽口径清理

1. 改写前已将待改生产脚本、配置与总账备份至 `sim-portfolio/backtests_astock/v3_long_term_strategy/_archive/20261215_before_l54_upgrade/`（共 27 个文件，含 `l51_wideband_helper.py` 与旧版 `v3_live_state.json`）。
2. 原路径 `sim-portfolio/backtests_astock/v3_long_term_strategy/l51_wideband_helper.py` 已删除，`l48_attention_rules.py`、`v3_daily_pipeline.py`、`live_auction_scan.py` 中的全部引用已清除。
3. 核验命令 `rg -ni "l51_wideband|wideband|wb_h|wide_cand|wide_0925|wb_line|wb_0925" sim-portfolio/backtests_astock/v3_long_term_strategy/ -g '!*_archive*' -g '!latest_eod_report.json'` 返回 `GREP_RC=1`（0 条残留）。

## 二、核心改造清单

1. 新建补位引擎 [l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py)：复刻 `L6_POL_PURE 15D`（`exit_mode=l52_trail`，`n>=2` 共振）全部 17 项条件与 5 项打分；复用 `l53_track_guard.py` 的 `stock_ml_rank==1` 去重与 `ML_LIVE_PQ` 时效核验；`2026-12-11` 内直读 `daily_l2_ignition_5y_pit.parquet`，`>=2026-12-14` 实时按权重计算 `daily_l2_r1`；`lock_top10_pct` 季度披露缺失上限设为 `0.40`（实测 `2021-04-28=0.2888`、`2024-02-22=0.0548`、`2026-06-12=0.0614`、`2026-12-14=0.0026`）。
2. 规则与因果让路集成：
   (1) [l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py)：新增 `FROZEN_L54_SPEC`（`strategy_version="L5.4"`，`model_id="L54_POL_HYB_POLPURE_15D"`），按指令取消 `F_DM_LASA5`（`enable_dm_lasa5=False`）并保持 `G_PF7B_PM0`、`F_DM_LASA1` 与 `FROZEN_L53_SPEC` 不变；升级 `verify_catalog_factor_coverage` 覆盖 `L5.4` 全量 73 个因子与 23 道门禁。
   (2) [l41_live_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py)：`base_hold_map` 补充 `"L6_POL_PURE": 15`。
   (3) [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py)：新增 `CAUSAL_YIELD_NEXT_OPEN`（`STRICT_PURE_EOD_TG` 收盘触发）与 `BUY_L54_FILLER`（`L5.3` 空仓日启用补位），合并 `filler_res["factor_stats"]` 写入因子自检。
   (4) [live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py)：支持 `BUY_L54_FILLER`（`[-2.0%, +4.5%]` 甜区与 `Decimal ROUND_HALF_UP` 一字涨停校验）及 `CAUSAL_YIELD_NEXT_OPEN`（旧补位股跌停封死/停牌拦截转 `HOLD_KEEP`、行情或风控字段缺失转 `RED_SCAN_FAULT` 并清空买/换仓提示、新 `L5.3` 走 `A1c` 与 `check_0925_nonpol_miss2_veto`）。
   (5) [v3_live_state.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_live_state.json)：`slot1.position` 保持 `null`，更新 `strategy_version="L5.4"`、`strategy_spec="L54_POL_HYB_POLPURE_15D"`、`architecture="SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D"`、`slot1_is_filler=false`、`causal_yield_pending=null`。
3. 总账与门禁脚本：更新 [astock2_strategy_catalog.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/astock2_strategy_catalog.json) 与 [astock2_catalog_ctl.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/astock2_catalog_ctl.py)，新建 [verify_l54_live_parity.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l54_live_parity.py)。

## 三、5 项强制终测实跑结果（最终版本 `exit=0`）

1. **`verify_l54_live_parity.py`（`exit=0`，`1m55s`）**：
   (1) Suite A（25 严格零漂移日）：`25/25 PASS`，全日期因子覆盖 `73/73` 且门禁 `23/23` `GREEN`，`veto_hits=6`、`pol_t4_hits=12`、`max_sc_diff=0.000007`，`09:25 Top1` 命中 `25/25`。
   (2) Suite B（8 冻结面板审校日）：按实盘上游差异口径显式记录不掩盖（`2021-06-21` 至 `2026-12-02`）。
   (3) Suite E1（7 历史补位日）：`7/7 PASS`，`73/73` 覆盖全绿、`09:25 Top1` `7/7` 完全一致（`300443`/`688390`/`300429`/`300624`/`600711`/`600711`/`301358`），`max_fill_diff=0.000001`。
   (4) Suite E2（4 历史因果让路日）：`4/4 PASS`，全部触发 `CAUSAL_YIELD_SWAP` 且换入新主线 `100%` 匹配（`600256(US)`、`300261(US)`、`002916(US)`、`688141(SG)`）；其中 `2022-02-08`、`2026-04-01`、`2026-06-15` 分差 `<= 0.000002`，`2022-10-14` 因 `2025-02-13` 前静态题材底表（`PRE_WINDOW static_theme_master`）存在显式 `0.333336` 分差（不影响 `Top1`）。注：因历史缓存 `stock_theme_pit_20261202.npz` 已在 `23:11` 被清理，离线真值提取器在内存中只读回退 `stock_theme_pit_20241231.npz` 验证。
   (5) Suite C（`2024-12-31` 物理截断）：`main=0.00000000`、`filler=0.00000000`。
   (6) Suite D（12 项红队 B 与 fail closed 注入）：全部通过（含 `l54_polpure_filler` 缺列/高缺失/陈旧 `ML_LIVE_PQ`、`CAUSAL_YIELD_NEXT_OPEN` 行情故障清空提示、跌停锁死与停牌 `HOLD_KEEP`、`2026-07-06` ST `5%/10%` 涨跌停 `Decimal ROUND_HALF_UP` 切换）。
   (7) 内存峰值：`Peak RSS=108.7 MB`，`worker_max=1678.8 MB`（均 `< 1800 MB`）。
2. **`verify_l53_live_parity.py`（`exit=0`，`1m25s`）**：`L53_POL_HYB_PARITY_ALL_PASS`（`25/25 PASS`，`max_sc_diff=0.000007`，`trunc_drift=0.000000`，`Peak RSS=121.9 MB`，`worker_max=1679.5 MB`）。
3. **`v3_daily_pipeline.py --eod --no-push`（`exit=0`，与第 4 项串联总耗时 `20s`）**：`[FACTOR_COVERAGE] verified=73/73 | missing=0 | gates=23/23 | upstream_dates=t1=2026-12-14,t2=2026-12-14,elo=2026-12-11,ml=2026-12-11,zsxq=2026-12-14,b6=2026-12-14 | status=GREEN`；`[L5.4 EOD] as_of=2026-12-14 | rss=1480.3MB | slot1(100%)=BUY_POL | passed=22/37 (l54_fill=0)`。
4. **`live_auction_scan.py --daily --dry-run`（`exit=0`）**：`[FACTOR_COVERAGE] verified=73/73 | missing=0 | gates=23/23 | status=GREEN`，输出 `L5.4`（`SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D`）首名 `300394 天孚通信` 竞价提示。
5. **`astock2_catalog_ctl.py check`（`exit=0`）**：`ASTOCK2 CATALOG CHECK PASS: 33 strategies | 6 LIVE_PROD (155 factors, 45 gates) | 10 RETIRED locked | v3_live_state=L5.4 & FROZEN_L54_SPEC=L54_POL_HYB_POLPURE_15D 100% matched.`


## 四、红队 4 P1 + 4 P2 彻底封口复测（2026-12-15 01:05 CST）

全部 4 组实锤 P1 与 4 项 P2 均已在生产脚本修完，且 6 项强制终测全部实跑 `exit=0` 通过：

1. **P1-1（`factor_stats` 全量覆盖与 `abps`/`clv` 入表）**：[l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py) 在 `el20` 全母体上计算并写入 `abps`、`clv`、`real_turn`、`lhb_lasa_buy_pct`、`pos60`、`mainline_core_tier`、`wave_elo_score`、`ew_dd20`、`mkt_up`、`is_financial`、`ml_any_t12`、`daily_l2_r1`；[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py) 的 `verify_catalog_factor_coverage` 对 `L5.4` 必检因子显式强检 `fname in fstats`（传空 `factor_stats={}` 报错 `verified=16/73 RED_SCAN_FAULT`，单删 19 个 `L5.4` 因子任意 1 个均 19/19 检出）。
2. **P1-2（取消硬编码 `null_pct=0.0` 与 `pos60` 全母体统计）**：`fin_codes` 少于 50 只、`t12_map`/`live_t12` 为空、`ew_dd20`/`mkt_up` 非有限值或越界均触发 `critical=True` 并据实置 `null_pct=1.0`；`pos60` 改在 `el20` 全母体统计（实测 `2026-12-14` `5014/5014` 有效，`null_pct=0.0`），消除漏斗 `n=0` 假通过。
3. **P1-3（`_compute_px_mkt_context_t` 缺日期防护）**：`target_date not in d2i_m` 时返回 `(nan, nan)` 触发 fail closed `RED_SCAN_FAULT`，不再抛未捕获 `KeyError`。
4. **P1-4（`09:25` 缺失 `l45_a1c_ctx` 强阻断）**：[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py) 移除 `a1c_needed` 对 `a1c_ctx` 的依赖，[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py) 对 `stage="0925"` 同样强检 `a1c_ctx`，缺失即触发 `MISSING_A1C_EOD_CTX` 与 `RED_SCAN_FAULT`。
5. **4 项 P2 清理**：[l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py) 删除 `_parse_live_l2_weights` 死循环并补 `pd.notna()` 保护；[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py) 新增同股自换分支 `HOLD_UPGRADE_SAME_STOCK`；[v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py) 同步 `_build_handoff_for_0925`（`must_sell_today=True` 与让路摘要）、`_infer_entry_meta`（补查 `pending_yields`）及飞书 `L5.4` 文案；物理删除 `__pycache__/l51_wideband_helper.cpython-313.pyc`。

### 6 项终测全绿实测结果（`exit=0`）
1. `l54_redteam_audit.py`：`PASS_ZERO_P0_P1 | PASS=27/28 | P0=0 P1=0 P2=1`（唯一 P2 项为只读外部表 `ML_LIVE_PQ` 无 `stock_ml_rank` 键的静态 schema 提示）。
2. `verify_l54_live_parity.py`：`L54_POL_HYB_POLPURE_PARITY_ALL_PASS`（`25/25` + `7/7` + `4/4` + 双截断 `0.000000` + Suite D `12/12`，`Peak RSS=114.8 MB`，`worker_max=1680.0 MB < 1800 MB`）。
3. `verify_l53_live_parity.py`：`L53_POL_HYB_PARITY_ALL_PASS`（`25/25`，`max_sc_diff=0.000007`，`trunc_drift=0.000000`，`Peak RSS=127.0 MB`，`worker_max=1685.9 MB`）。
4. `v3_daily_pipeline.py --eod --no-push`：`2026-12-14` `[FACTOR_COVERAGE] verified=73/73 | missing=0 | gates=23/23 | status=GREEN`（`slot1(100%)=BUY_POL`，`passed=22/37`）。
5. `live_auction_scan.py --daily --dry-run`：`[FACTOR_COVERAGE] verified=73/73 | missing=0 | gates=23/23 | status=GREEN`（`valid_open=5016`，`#1 300394 天孚通信`）。
6. `astock2_catalog_ctl.py check`：`exit=0`（`33 strategies | 6 LIVE_PROD (155 factors, 45 gates) | 10 RETIRED locked`）。

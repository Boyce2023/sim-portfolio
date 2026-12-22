<!--
Status: ACTIVE
Owner: astock
Trigger: 总策略换代、新增或退役子策略、升级QMT执行器或切换回测底池与归档旧文件时
CodeGate: sim-portfolio/scripts/verify_astock_live_parity.py
Last-Verified: 2026-12-22
-->

# A 股短线策略换代、全面切换与旧版归档操作手册（`S6.2 / V25.4` 含 QMT `V25.5` 定版）

> **核心铁律**：策略版本一旦升级（如 `S6.1` 升级至 `S6.2`），同一轮必须把**实盘代码、QMT 执行器、策略总账、定时提示词、5 年唯一回测底池与旧文件归档**一次性切干净；绝不允许实盘跑新版、回测还挂着旧底池或旧链接残留在线上目录里污染后续通道。

## 一、为什么必须按本手册切干净（历史事故教训）

1. **`2026-12-17` 博菲电气旧池事故**：实盘 `S6.1` 已上线 `独立卡异动`（`P0.2`）、`独立四板`（`P15.0`）、`独立五板一字<=2` 与 `一进二 S1c`，但回测仍沿用 `S6.0` 时期的旧底池 `portfolio_pools_enriched.pkl`，导致 `2025` 年混入 5 笔超窗口五板、`2026-12-08` 错把 `博菲电气 -> 慧博云通` 当成新规则改动。
2. **铁律**：凡没完成下面 6 步并过 `verify_astock_live_parity.py`（含回测底池版本号与 `SHA256` 强校验），不算换代完成。

## 二、策略换代 6 步标准流水线（按顺序逐项打勾）

### 第 1 步：先切生产代码、执行器与双总账（唯一真源对齐）
1. 修改策略打分与风控脚本，更新 `sim-portfolio/scripts/astock_mac/emitter_config.py` 的 `DISPLAY_VERSION` 与 `SYSTEM_VERSION`（同步 `sim-portfolio/scripts/run_s44_morning_pipeline.py` 与 `sim-portfolio/scripts/s44_rules_engine.py`）。
2. 若涉及 QMT 执行器更新，改 `sim-portfolio/qmt/v25_modular/src/`（大 QMT 严守纯单线程白名单 `{"datetime","json","math","os"}`，严禁 `import threading`），跑 `build_bundle.py` 过 5 项构建门禁与 `verify_modular.py` / `test_tail_d4b_native.py`，产物同步至目标路径并验 `SHA256` 一致（严禁触碰冻结兜底版 `v24_bigqmt_bundled_executor.py`），Mac 模拟仅算前置筛选，必须经 Windows 真机启动读 `s4_live.log` 验零报错。
3. 同步更新唯一策略双总账：`sim-portfolio/data/astock_strategy_catalog.json` 与 `sim-portfolio/data/s4_strategy_registry.json`（含版本号、时间戳、退役清单与让路策略），跑 `astock_catalog_ctl.py check` 与 `strategy_independence_guard.py` 验绿。

### 第 2 步：当场重建唯一 5 年回测底池（禁沿用旧版 `.pkl`）
1. 运行 `/opt/homebrew/bin/python3.13 infra/heavy_backtest_lock.py --label build_s62_ssot -- /opt/homebrew/bin/python3.13 sim-portfolio/scripts/build_s62_backtest_ssot.py`（凡 `>6GB` 重回测或底池重建统一套全局排他锁防 Swap 抖动，未来换代按新版本更新），生成并锁定唯一底池目录 `sim-portfolio/data/backtest_ssot/` 下的三件套：
   - 唯一底池 `.pkl`（如 `s62_5y_portfolio_ssot.pkl`）
   - 清单与校验和 `s62_ssot_manifest.json`（版本号必须等于总账 `version`、带 `pkl_sha256`）
   - 完整 5 年逐笔明细 `s62_5y_full_trades_120bps.csv` 与 `旧版 -> 新版` 全量差异表
2. **底池 6 项硬完整性零容忍校验**：`untrig == 0`、`5ban_pre2607 == 0`、`kd_pre2610 == 0`、`d4b_pre2610 == 0`、`abn_pre25 == 0`、`date_overlaps == 0`；全部策略名展开为中文实名，严禁留 `tier2_fill` 这种黑盒标签。
3. **新旧口径强制拆分**：换代汇报必须把「旧池滞后补齐」和「真新规则改动」物理拆开，同时过 `Luck-Strip` 去运气校验与近 1 个月逐笔核对实盘，严禁混报。
4. 后续一切回测、研究与 swarm 统一只走 `sim-portfolio/scripts/load_s62_backtest_ssot.py` 读取唯一底池，严禁再从 `backtests_astock/` 散落旧目录拼池子。

### 第 3 步：全仓库扫描并归档所有旧文件与旧链接（先 `rg` 后挪）
1. 挪动任何旧文件前，先用 `rg` 扫一遍 `sim-portfolio/scripts/`、`sim-portfolio/tests/`、`sim-portfolio/qmt/v25_modular/` 与 `~/Library/LaunchAgents/`，确认**零现役调用方**。
2. 按目录统一归档至带日期戳的 `_archive/YYYYMMDD_<版本>_cutover/`，严禁留在现役目录里干扰通道：
   - 旧版回测底池 `.pkl` -> `sim-portfolio/backtests_astock/_archive/YYYYMMDD_pre_<版本>_legacy_pools/`
   - 旧版 QMT 副本、测试 JSON、旧版审计脚本 -> `sim-portfolio/qmt/_archive/YYYYMMDD_<版本>_cutover/`
   - 已彻底无调用方的退役脚本 -> `sim-portfolio/scripts/_archive/YYYYMMDD_<版本>_cutover/`
   - 已退役策略遗留的日频缓存/观察 JSON -> `sim-portfolio/data/_archive/YYYYMMDD_retired_*/`
3. 严禁归档或删除仍在被现役脚本读取的共享底层数据（如 `sandbox_lab/index_klines_5y_cache.json`、`v3_long_term_strategy/_live_cache/`、冻结版 `v24_bigqmt_bundled_executor.py`）。

### 第 4 步：全链条版本文字与定时通道同步
1. `sim-portfolio/strategy_astock.md`（严守 `< 20,000` 字节红线）
2. `sim-portfolio/CURRENT_MANIFEST.md`（严守 `<= 15` 行红线）
3. `sim-portfolio/prompts/ASTOCK_DAILY_OPS_AND_CATALOG_MANUAL.md` 与 `sim-portfolio/prompts/data-interfaces.md`
4. `sim-portfolio/prompts/s45_wake_prompts/*.txt`（6 档工作日闹钟提示词）
5. `~/.claude/hooks/role_rules/rules_astock.py`（席位钩子版本与纪律同步）

### 第 5 步：升级门禁代码，让版本漂移在盘前自动报红
1. 更新 `sim-portfolio/scripts/verify_astock_live_parity.py` 的版本号、必含/禁含因子清单与 `check_backtest_ssot_parity()`（自动校验底池 `version == catalog.version`、`SHA256` 与 6 项完整性）。
2. 同步更新单元测试的版本断言（`test_s6_engineering_stress.py`、`test_s44_live.py`、`test_v25_autojson_pipeline.py`）。

### 第 6 步：全量回归验绿（缺一不可，全部 `exit 0` 才算收工）
1. `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/verify_astock_live_parity.py`（`errors=0`）
2. `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_catalog_ctl.py check`
3. `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/test_v25_autojson_pipeline.py`
4. `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/test_s6_engineering_stress.py`
5. `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/test_s44_live.py`
6. `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/test_qmt_v253_execution_stress.py`
7. `/opt/homebrew/bin/python3.13 sim-portfolio/qmt/v25_modular/test_tail_d4b_native.py`（8/8 原生尾盘四板回归）
8. `/opt/homebrew/bin/python3.13 infra/verify_manuals.py --owner astock`（`0 errors`）

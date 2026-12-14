# RD068 L5.4 生产代码上线前独立敌对红队复查报告（2026-12-15 CST）

最终裁决：`BLOCK_FIX_FIRST`（`0` 个 P0、`4` 组实锤 P1、`4` 项 P2，全部已用独立脚本现场复现并给出精确行号与补丁清单）。

说明：本次红队审计严格只读，未修改任何生产文件。核心策略逻辑、17 项补位门禁、`15D l52_trail` 补位持仓退出跟踪、`CAUSAL_YIELD_NEXT_OPEN` 次日 09:25 主体切换、`F_DM_LASA5` 清理、`L5.1 wideband` 源码清理与 `v3_live_state.json` 空仓状态均已实测通过（0 个 P0）。阻断上线的原因集中在 4 组实锤 P1 门禁绕过与未捕获异常漏洞，修完重跑回归即可放行封板。

复现脚本：[l54_redteam_audit.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/l54_redteam_audit.py) | 机器汇总：[l54_redteam_audit_summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/l54_redteam_audit_summary.json)

## 一、7 大狙击项总览

| 狙击项 | 结论 | 核心实测结果 |
|---|---|---|
| 1. `l54_polpure_filler.py` 数学与 PIT | **BLOCK (P1)** | 17 项门禁与打分 100% 对齐离线，`daily_l2_r1` 82 赛道实时公式误差 `2.14e-8`；但实锤复现 2 组 P1（缺日期 `KeyError` 崩溃 + 空金融/空主线/`NaN` 市场指标硬编码假通过） |
| 2. 因果让路与 `15D l52_trail` 执行 | **BLOCK (P1)** | 补位持仓 `15D` 退出（3 笔历史非让路全中 + ThickTrail + ZT-Ride 15d/18d + 退出优先于让路）与 09:25 跌停/停牌/高开超 `+4.5%`/`miss>=2` 拦截/`RED_SCAN_FAULT` 清空均通过；但复现 1 组 P1（09:25 缺失 `l45_a1c_ctx` 静默跳过 A1c 且报 GREEN） |
| 3. `F_DM_LASA5` 删除与 `L5.1` 清理 | **PASS (含1 P2)** | `G_PF7B_PM0`、`F_DM_LASA1`、`FROZEN_L53_SPEC` 与备份 diff 为零；总账与 `FROZEN_L54_SPEC` 已清除 `lhb_lasa_5d_max`；源码与 LaunchAgent 零 `l51_wideband` 残留（仅 `__pycache__` 残余 1 个 `.pyc`） |
| 4. `v3_live_state.json` 安全性 | **PASS** | `slot1.position` 仍为 `null`，字段完整，旧版 L5.3 状态经 `_normalize_state` 兼容零报错 |
| 5. `[FACTOR_COVERAGE]` 73/73 与 23/23 真实性 | **BLOCK (P1)** | 3 个新门禁可正常报红；但实锤复现严重绕过：`abps`/`clv` 从未写入 `factor_stats`，传空 `factor_stats={}` 仍返回 `73/73 GREEN`，单删任意 1 个 L5.4 因子（19/19）全漏检 |
| 6. 独立实跑回归与边缘场景单测 | **PASS** | `verify_l54_live_parity.py`（`exit=0`，25/25 + 7/7 + 4/4 + 双截断 `0.000000`）、`astock2_catalog_ctl.py check`（`exit=0`）、`live_auction_scan.py --daily --dry-run`（`exit=0`）全过；28 项新增红队单测定位出全部 P1/P2 |

## 二、4 组实锤 P1（必须先修再放行）

### P1-1：`verify_catalog_factor_coverage` 缺键假通过 + `abps`/`clv` 未写入 `factor_stats`
- **位置**：
  - [l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L2380-L2395)
  - [l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py#L421-L442) 与 [l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py#L566-L574)
- **现场复现**：
  1. `latest_eod_report.json`（`2026-12-14`）中 `abps` 和 `clv` 完全不在 `factor_stats` 里，但覆盖自检仍打印 `verified=73/73 | status=GREEN`。
  2. 给 `verify_catalog_factor_coverage` 传入空 `factor_stats={}`，仍返回 `verified=73/73 | missing=0 | gates=23/23 | status=GREEN`。
  3. 逐个从 `factor_stats` 删掉 `l54_polpure_filler` 的 19 个必检因子，19/19 全部漏检（因为只要 `_FACTOR_FEED_DEPS` 非空，`elif fname not in fstats and (not deps):` 永远不触发）。
- **补丁方案**：
  1. 在 `l54_polpure_filler.py` 中对全市场 `el20` 真实计算并写入 `fstats["abps"]`、`fstats["clv"]`、`fstats["real_turn"]`、`fstats["ew_dd20"]`、`fstats["mkt_up"]`、`fstats["pos60"]`（对 `el20` 样本检查 `ah/al` 满 20 根的有效率，不再只统计 `ret20<=-10%` 漏斗后的极少数股票）。
  2. 在 `l46_rules.py` 的 `verify_catalog_factor_coverage` 中，显式列出不进入 `factor_stats` 的非数值/上下文型因子白名单（如 `best_comp_rk`、`wave_elo_miss_streak`、`wave_elo_score`、`mainline_core_tier`、`mkt_amt_yi` 及由 `l48` 独立 feed 校验的关注度因子），其余全部因子在 `stage == "EOD"`（以及 `res_l46["factor_stats"]` 存在时）强制要求 `fname in fstats`，缺键直接报 `MISSING_FACTOR_STAT:{fname}` 触发 `RED_SCAN_FAULT`！

### P1-2：`l54_polpure_filler.py` 四项字段硬编码 `null_pct=0.0`，空表或 `NaN` 不触发 `RED_SCAN_FAULT`
- **位置**：[l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py#L443-L451) 与 [l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py#L566-L574)
- **现场复现**：
  1. 注入 `fin_codes=set()`（如行业名变更导致金融股集合为空）-> `critical=False`，`fstats["is_financial"]={'n': 0, 'null_pct': 0.0}`，金融股零拦截放行。
  2. 注入 `t12_map={}` 且 `live_t12={}` -> `critical=False`，`fstats["ml_any_t12"]={'n': 0, 'null_pct': 0.0}`。
  3. 注入 `ew_dd20=NaN, mkt_up=NaN` -> `critical=False`，`fstats["mkt_up"]={'n': 1, 'null_pct': 0.0}`。
- **补丁方案**：
  1. 若 `len(fin_codes) < 50`（正常约 135 只银行/非银）追加 `errs.append(f"EMPTY_FIN_CODES:{len(fin_codes)}")`，`fstats["is_financial"]["null_pct"] = 0.0 if len(fin_codes) >= 50 else 1.0`。
  2. 若 `len(t12_map) == 0`（或实盘日 `len(live_t12) == 0`）追加 `errs.append("EMPTY_ML_T12")`，`fstats["ml_any_t12"]["null_pct"] = 0.0 if n_t12 > 0 else 1.0`。
  3. 校验 `np.isfinite(ew_dd20) and np.isfinite(mkt_up) and (0.0 <= mkt_up <= 1.0)`，不满足则追加 `errs.append(...)` 并置 `fstats["ew_dd20"]["null_pct"]=1.0`、`fstats["mkt_up"]["null_pct"]=1.0`。

### P1-3：`_compute_px_mkt_context_t` 缺 `d not in d2i_m` 保护，直接抛 `KeyError` 崩溃
- **位置**：[l54_polpure_filler.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l54_polpure_filler.py#L248-L311)
- **现场复现**：当 `a_daily.parquet` 存在（前 35 日有数据）但缺失 `target_date`（`2026-12-15`）时，跳过 `if not frames:` 回退，L308 `t_idx = int(d2i_m[d])` 抛出未捕获 `KeyError('2026-12-15')`。
- **补丁方案**：在 L308 前判断 `if d not in d2i_m:`，返回 `(float("nan"), float("nan"))`（配合 P1-2 触发 `RED_SCAN_FAULT` fail-closed，绝不裸奔崩进程）。

### P1-4：`09:25` 阶段 `l45_a1c_ctx` 缺失时静默绕过 A1c 重排且报 `73/73 GREEN`
- **位置**：
  - [live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L799-L811)
  - [l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L2384-L2390)
- **现场复现**：在 `CAUSAL_YIELD_NEXT_OPEN` 场景下将 `rep["l45_a1c_ctx"]` 设为 `None`，`live_auction_scan.py` 的 `a1c_needed` 算成 `False` -> `a1c_ok=True`，直接以未做 A1c 重排的顺序输出 `CAUSAL_YIELD_SWAP`，且 `factor_coverage_0925` 返回 `GREEN`！
- **补丁方案**：
  1. `live_auction_scan.py` L799 将 `a1c_ctx` 从 `a1c_needed` 条件中移除：`a1c_needed = bool(is_l45 and ((buys and (not buys[0].get("is_t2_catchup")) and (not is_filler_buy_day)) or yield_all_cands))`。
  2. `a1c_ok` 增加 `bool(a1c_ctx and len(a1c_ctx.get("codes") or []) > 0)`，缺失时 `a1c_err_s = "MISSING_A1C_EOD_CTX"`，直接触发 `RED_SCAN_FAULT` 阻断出票与换仓。

## 三、4 项 P2 建议顺手清理

1. **`l54_polpure_filler.py:64-82, 145-146` 死代码清理**：`all_a_mainline_live_master.parquet` 的 `mainlines_json` 中无 `stock_ml_rank` 字段（`0/5231` 命中），目前靠回退 `primary_l2_id`/`secondary_l2_id` 生效（与 `items[:2]` 0/5231 偏差）；建议删掉死循环并改用 `pd.notna()` 防止未来 `NaN` 变成 `"nan"`。
2. **`live_auction_scan.py:697-709` 同股自换防护**：若旧补位股与新 L5.3 头名为同一代码（`old_c6 == picked["code"]`），当前会提示卖旧再买回同一只股；建议增加同股分支转 `UPGRADE_IN_PLACE`（不卖出，直接切为主线持仓）。
3. **`v3_daily_pipeline.py:1357-1372, 207-222, 744, 1118-1134` 文案与契约同步**：`CAUSAL_YIELD_NEXT_OPEN` 日 `_build_handoff_for_0925` 应置 `must_sell_today=True` 并在 `one_line_summary` 写明让路换仓；`_infer_entry_meta` 补查 `pending_yields`；L744/L1118-1134 飞书文案中的 `"L5.3"` 统一改为 `"L5.4"`。
4. **`__pycache__/l51_wideband_helper.cpython-313.pyc` 清理**：删除旧字节码文件，彻底清零残留。

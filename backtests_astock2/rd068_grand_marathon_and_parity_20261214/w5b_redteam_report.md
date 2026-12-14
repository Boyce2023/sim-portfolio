# RD068 Wave 5 双盲红队 B 独立反过拟合终审与生产代码审计报告

`总结论：Wave 6 必须先封口 Wave 0B 残余 3 项 P0 生产漏洞，主钱袋继续锁定 L5.3 单仓 100%；M1_15D 判先影子实盘验证（STAGE_SHADOW_FIRST），M1_12D 与 NONPOL_DD6R5（M2/M3）彻底否决，L5.1 宽口径立即退役，BUNDLE_3 仅建议删 F_DM_LASA5，T2_V2 仅限独立副账观察。`

本审计全程严格双盲，零查阅红队 A 结论，零修改任何生产文件。所有量化复算与故障复现均由 [w5b_code_overfit_audit.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w5b_code_overfit_audit.py) 独立产出（汇总见 [w5b_audit_metrics.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w5b_audit_metrics.json) 与 [w5b_final_disposition.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w5b_final_disposition.json)）。实跑 [verify_l53_live_parity.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py)（`exit=0`，`25/25 PASS`，`Peak RSS=1776.4 MB`）与 [astock2_catalog_ctl.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/astock2_catalog_ctl.py) `check`（`exit=0`，`32` 条策略 `100%` 匹配），同时独立检出 `8` 项测试未覆盖的真实生产漏洞。

## 一、审定一：Wave 4 冠军方案反过拟合与统计实质终审

### 1. `M1_15D` vs `M1_12D`（`L5.3 + L6_POL_PURE` 因果让路补位）

**终审裁决**：`M1_15D` 判 **`STAGE_SHADOW_FIRST`**（锁定 `15D l52_trail`）；`M1_12D` 判 **`REJECT_PEAK_CHASE`**。

| 检验维度（实盘 `5m 09:35` 口径） | `M1_15D` (`n=7` 补位 / `4` 次让路) | `M1_12D` (`n=7` 补位 / `3` 次让路) | 独立红队判读 |
|---|---:|---:|---|
| 全部 7 笔净乘数 (`80 / 120 / 200bps`) | `1.4665 / 1.4260 / 1.3483x` | `1.5723 / 1.5289 / 1.4453x` | 含真实 `09:35` 换仓滑点均正增厚 |
| 剔除最肥 1 笔 (`120 / 200bps`) | `1.2555 / 1.1966x` | `1.2661 / 1.2066x` | 删最强单笔后依然稳正 |
| 剔除最肥 2 笔 (`120 / 200bps`) | **`1.1145 / 1.0707x`** | `1.1019 / 1.0586x` | **删前 2 笔后 `15D` 反超 `12D`** |
| 剔除最肥 3 笔 (`80 / 120bps`) | `1.0125 / 0.9964x` | `1.0010 / 0.9852x` | 连删 3 笔仍守住盈亏线附近 |
| 极端全逆向 `+250bps` 滑点 (`120bps` 全部 / `exTop2`) | `1.3255 / 1.0359x` | `1.4135 / 1.0188x` | 去掉 2026 负滑点运气仍为正 |
| 单侧 t 检验 / 二项胜率 p 值 | `t=2.008 (p=0.0457)` / `p=0.2266` | `t=1.973 (p=0.0479)` / `p=0.2266` | 样本仅 7 笔，统计功效偏薄 |
| 10,000 次 Bootstrap `120bps` 胜率 (`95% CI`) | `95.97%` (`[0.9602, 2.0123]`) | `98.01%` (`[1.0187, 2.3449]`) | `15D` 下界略触 `1.0` 以下 |

核心理由：
1. **为什么不直接判 `APPROVE_LIVE_L54`**？6 年仅 `7` 笔补位与 `4` 次让路（年均 `1.17` 笔），二项胜率检验 `p = 0.2266`，Bootstrap `95% CI` 下界为 `0.9602`。更关键的是实盘风险：`2022` 年两次让路在 `09:25` 到 `09:35` 短短 `5` 分钟内分别滑掉 **`+277.3bps`**（`600256 广汇能源`）和 **`+304.9bps`**（`300261 雅本化学`）。如果旧补位股早盘一字跌停卖不出，或者新主线股 `09:30` 秒封涨停买不进，单账户满仓换股会直接卡死。因此必须先修完 Wave 0B 生产漏洞，再跑影子实盘观察 `2` 至 `3` 次真实让路执行情况，确认无卡顿后再转正 `L5.4`。
2. **为什么否决 `12D` 锁定 `15D`**？`12D` 相比 `15D` 的 `+7.2%` 收益差全部来自 `DEV25` 的 `3` 笔交易提前 `3` 天离场的短期噪音（`固德威 +2.26pp`、`强力新材 +7.20pp`、`万兴科技 +3.29pp`，而 `盛屯矿业` 反亏 `负8.13pp`），并刚好避开 `雅本化学 +304.9bps` 换仓滑点。在 `OOS26` 上两者完全一致（均为 `5.27x`），剔除最肥 `2` 笔后 `12D` 反而输给 `15D`（`1.1019x < 1.1145x`），且 `15D` 与 `L5.3 POL` 原生持仓期一致，不增加新自由度。
3. **影子阶段红灯停机线**：连续 `3` 次让路实测滑点 `> 150bps`，或出现 `1` 次旧补位股 `09:25` 跌停卖不出 / 新主线股 `09:35` 前封板踏空，立即中止转正。

### 2. `M2 / M3` 的 `NONPOL_DD6R5` 开关

**终审裁决**：**`REJECT_THIN_SAMPLE`**（彻底否决，不进入实盘主钱袋；连带淘汰 `M3` 组合）。

四条硬证伪证据：
1. **单仓仅 `n = 1` 孤例**：全期 `6` 年在 `100%` 单仓 `1S` 上只删了唯一 `1` 笔交易（`2024/07/10 300433 蓝思科技 负7.62%`），`OOS26` 触发 **`0` 笔**（`4.52x` 零变化）。
2. **等权 `n = 3` 统计完全随机**：`EW` 6 年只删 `3` 笔（`蓝思科技 负7.62%`、`铂科新材 负13.70%`、`2026/06/10 中控技术 +12.41%`），均值 `负2.97%`、标准差 `13.66%`、双侧检验 **`t = 负0.377`，`p = 0.7427`**，纯随机波动。
3. **`OOS26` 与 `2Slot` 双向倒亏**：删掉 `2026` 唯一命中的 `中控技术 (+12.41%)`，导致 `OOS26 EW` 从 `2.61x` 跌至 `2.57x`，`FULL 2S` 从 `73.90x` 跌至 `70.04x`，`MC50 OOS26` 胜率仅 **`14.0%`**。
4. **参数存在陡峭悬崖**：在 `w4c_summary.json` 的二维扫描中，`dd_thr = 负6%` 下只需把 `r5_thr` 微调 `+1%`（从 `0%` 到 `+1%`），`L5.3 FULL 1S80` 就从 `478.78x` 摔至 **`408.99x`（跑输 `442.31x` 基线）**，`OOS26 1S` 跌至 **`3.86x`**；去掉 `r5` 直接腰斩至 **`242.82x`**。属于典型的单笔避雷过拟合。

### 3. `BUNDLE_3_LASA_PF7B` 与 `L5.1 Wideband Backup` 退役的源码耦合核验

逐行核查 `v3_long_term_strategy/*.py` 与 [astock2_strategy_catalog.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/astock2_strategy_catalog.json) 后，给出拆分裁决：

1. **`L5.1 Wideband Backup` 判 `APPROVE_RETIRE_NOW`**：`2023` 至 `2026` 整四年零触发，独立收益 `0.96x`，与窄口径核心 `L5.3` 零逻辑耦合。Wave 6 直接归档 [l51_wideband_helper.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l51_wideband_helper.py)，清理 [l48_attention_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l48_attention_rules.py#L796-L803)、[v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L43)（及行 `745 至 749`、`1056`、`1113`）、[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L22)（及行 `528 至 532`、`710 至 719`、`764`），并将目录中 `l51_wideband_backup` 改为 `RETIRED`。
2. **`BUNDLE_3_LASA_PF7B` 判 `SPLIT_KEEP_LASA1_PF7B_OPTIONAL_DELETE_LASA5`（发现 2 处 Wave 4A 漏报的致命代码耦合！）**：
   - **`G_PF7B_PM0` 严禁整块误删（建议保留）**：第一，[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L1650-L1653) 计算的 `policy_counter_gate`（`has_p2_5td / bench_ret_t / up_ratio_t`）被 [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L904-L905) 的 `check_t2_bigdrop_catchup` 直接读取，一旦整段删掉会静默打断 `POL T+2` 补买；第二，`pm1_cnt` 与 `aux["pm_ctx"]` 仍被 [l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L1701-L1708) 的 `W5B` 美股反抽模块强依赖。且全母盘触发 `6,079` 次，保留不增加额外数据源成本。
   - **`F_DM_LASA1` 建议保留**：`lhb_lasa_buy_pct` 仍被 `G_LASA_SAFE`（[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L1206)）和 4D 共振 `dim4`（[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L1314)）共用，删掉 `demine` 扣分省不下任何数据加载开销，反而撤掉了大票例外带（`abps >= 6 & fc >= 20 & 16 < lasa <= 48`）内唯一的散户拥挤罚分兜底。
   - **`F_DM_LASA5` 无隐蔽耦合（可选安全单删）**：若 Wave 6 确需精简，可单独删除 `lhb_lasa_5d_max`（[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L1209) 及行 `1450`、`1533`、`2168`），但必须同步删除 `astock2_strategy_catalog.json` 全部 `4` 个 `LIVE_PROD` 分支中的 `lhb_lasa_5d_max`，否则自检立即报 `RED_SCAN_FAULT`。

### 4. 独立 2 号副账户 `T2_V2_DD6R5_17T_5D` 与全部 32 条策略处置总览

**终审裁决**：`T2_V2_DD6R5_17T_5D` 判 **`OPTIONAL_SUB_ACCOUNT_SHADOW_ONLY`**（严禁进 1 号主钱袋、严禁拆 `2Slot`，仅限另开独立 2 号副账户极小仓或影子观察）。

1. **硬数据露短**：在 `2Slot 120bps` 下全面输给纯 `L5.3`（`57.22x < 60.04x`，最大回撤从 `负22.00%` 恶化至 `负27.06%`，`OOS26` 从 `2.56x` 跌至 `2.36x`）；独立单跑 `120bps` 仅 `2.89x`（年化 `19.7%`）、最大回撤 **`负33.15%`**、**`Calmar（卡尔玛）= 0.59`**（`80bps` 也仅 `0.76`），`26H2_exJul` 仅 `1.06x`。
2. **第一性原理对照**：`80/20` 双账户年度再平衡将 `M1` 回撤从 `负30.13%` 压到 `负22.18%`，绝大部分回撤降幅来自「把 `20%` 资金抽离主仓」。单把 `20%` 放进零风险货基/现金就能把最大回撤压到约 `负24%` 且零股票尾部回撤与零盯盘成本。`T2_V2` 仅适合在「全A成交长期维持 `>= 1.7T` + 接受独立副账单独承受 `负33%` 回撤 + 坚持年度再平衡」时作可选观察。
3. **生效期与红灯停机线**：生效期为 `全A成交额 >= 1.7T 且满足 DD6R5（非金融）`；红灯停机线为「独立副账最大回撤 `<= 负20%` 或近 `20` 笔胜率 `< 45%` 或全A日均成交连续 `20` 交易日 `< 1.5T`」即刻空仓停机。
4. **全部 32 条目录策略唯一处置总表**：已在 [w5b_final_disposition.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w5b_final_disposition.json) 的 `all_32_strategies_disposition` 逐条落位（`5` 条 `LIVE_PROD` 守核心并修 P0、`1` 条 `rd067_l6_pol_pure` 转 `15D` 影子、`1` 条 `l51_wideband_backup` 立即退役、`5` 条已证伪研究项归档转 `RETIRED`、`1` 条 `rd062_t2_l2pb_v2` 限副账观察、`6` 条研究项留只读/禁入 `1S`、`4` 条雷达保持只读、`9` 条原 `RETIRED` 保持锁定）。

## 二、审定二：Wave 0B 生产代码逐行敌对审计（发现 8 项实锤残余漏洞）

静态扫描全套 `9` 个生产文件确认：`0` 处 `import yfinance`，`0` 处非 `?mode=ro` 的 SQLite 连接。但逐行代码审阅 + 只读运行时故障注入实测，**确证 Wave 0B 仍残余 `3` 项 P0 级必封漏洞、`3` 项 P1 级假核验/新规漂移漏洞与 `2` 项 P2 级卫生/测试盲区**，必须由 Wave 6 优先封口再谈任何策略升级：

### 1. P0 级必封漏洞（3 项，均已代码级复现）

1. **`W0B_RESIDUAL_P0_1`（实盘崩溃）**：[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L169-L179) 与行 `534`。
   - **根因**：Wave 0B 在 `_fetch_qt_rich_quotes` 失败时写入 `out["__fetch_errors__"] = {"errors": failed_chunks}`（不含 `"source"` 键），但 `fetch_fresh_quotes` 第 `170` 行直接遍历 `qt_rich.items()`，在第 `178` 行执行 `cur["source"] = qr["source"]`，**只要腾讯任意分片超时就会直接抛 `KeyError: 'source'` 崩溃**（已由 `w5b_code_overfit_audit.py` 复现），而且就算不崩也会把 `"errors"` 键过滤丢弃导致第 `534` 行 `fetch_errs` 恒为空！
   - **Wave 6 修复补丁**：在 `live_auction_scan.py` 第 `170` 行循环第一句加入：
     ```python
     if str(c).startswith("__"):
         quotes[c] = qr
         continue
     ```
2. **`W0B_RESIDUAL_P0_2`（飞书买卖指令矛盾与假清空）**：[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L457-L461) 与行 `706-712`。
   - **根因**：第 `706` 行在 `fc_0925` 失败（如 `A1c valid_open < 3500`）或 `fetch_errs` 非空时，只用 `parts.insert(0, 红色告警)` 在头部插了一句话，**没有清除 `parts` 里第 `646` 行已经拼好的「优先顺位买入 XXX」文本**！同时第 `707` 行只拦 `action == "BUY"` 漏掉了 `UPGRADE_SWITCH`，第 `459` 行 `eod_red_fault` 未清空 `s4_watch_cands`。
   - **Wave 6 修复补丁**：第 `459` 行补 `s4_watch_cands = []`；第 `706` 行触发阻断时将 `action in ("BUY", "UPGRADE_SWITCH")` 均改 `RED_SCAN_FAULT`、置空 `picked`，并在非卖出日直接重写 `parts = [红色阻断告警]` 彻底抹去买入建议句。
3. **`W0B_RESIDUAL_P0_3`（L5.3 排序偏差误杀 `POL` + `09:25` 缺字段静默放行）**：[l53_track_guard.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l53_track_guard.py#L117-L138) 与行 `188-212`，联动 [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L922-L939)。
   - **根因**：第一，第 `188` 行 EOD 排序只看 `(-passed, -non_dead, -score, ...)` **忽略了 `POL` 高层级优先权**，实测同日 `SG 115分 (miss=2)` 与 `POL 105分 (miss=0)` 共存时，EOD 会直接把整日所有 `passed`（含 `POL`）全部清零为空仓；而且在 `09:25` 甜区过滤前就把其余候选清空，若 EOD 非 POL 头名次日高开超 `+4.5%` 剔除，原本可买的第 `2` 名会被误杀。第二，`check_0925_nonpol_miss2_veto` 在候选缺失 `wave_elo_miss_streak`（例如 `v3_daily_pipeline.py:922` 构造的 `T2_CATCHUP` 买单完全没写该字段）或 `mkt_amt_yi <= 0` 时静默按 `0` 放行。
   - **Wave 6 修复补丁**：EOD 第 `188` 行排序补入 `POL` 优先键 `-int(str(x.get("branch") or "") == "POL")`，并在 `T2_CATCHUP` 构造处补齐 `wave_elo_miss_streak`；`check_0925_nonpol_miss2_veto` 在 `l53_enabled=True` 且非 `POL` 缺失 `wave_elo_miss_streak` 或 `mkt_amt_yi <= 0` 时显式返回 `red_fault` 而非静默放行。

### 2. P1 与 P2 级残余漏洞（5 项）

4. **`W0B_RESIDUAL_P1_4`（假 `60/60` 与假 `gates=20/20` 核验）**：[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L2166-L2308) 与 [l41_live_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py#L1065-L1080)。
   - **根因**：① `gates=20/20` 是硬编码 `len(req_gates)`，未核验任何一条门禁；② `cninfo_notices` 不在 `_FACTOR_FEED_DEPS`，已复现 `cninfo_notices.critical=True` 时 `verify_catalog_factor_coverage` 仍返 `GREEN`；③ `stage="0925"` 时缺失 `feed_status` 静默跳过，传空字典 `{}` 仍返 `60/60 GREEN`；④ `l41_live_engine.py:1065-1080` 在入 `env` 前已对 Table 1 核心列全部执行 `np.nan_to_num(..., nan=0.0)`，导致 `factor_stats` 的 `null_pct` 对 Table 1 核心列永远为 `0.0`。
   - **修复补丁**：给 `verify_catalog_factor_coverage` 增加门禁依赖表（含 `G_TOX_90D -> cninfo_notices`），`0925` 阶段同样检查 `MISSING_FEED`；在 `l41_live_engine.py` 读入 Table 1 时先统计原始 `raw_null_pct` 再做 `nan_to_num` 透传给 `factor_stats`。
5. **`W0B_RESIDUAL_P1_5`（主板 ST 涨跌停 2026/07/06 新规漂移）**：[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L35-L48)。
   - **根因**：`_calc_limit_prices` 硬编码主板 ST 为 `5%`（`1.05 / 0.95`），未对齐 `2026/07/06` 起主板 ST 涨跌停放宽至 `10%` 的新规（与 `l46_rules.py:1384` 及 `l41_live_engine.py:1107` 冲突）。若现网持仓在 `2026/07/06` 后戴帽 ST 且低开 `负6%`，`live_auction_scan.py:587` 会误报一字跌停封死。
   - **修复补丁**：`_calc_limit_prices` 新增 `trade_date: str` 参数，仅 `trade_date < "2026-07-06"` 时主板 ST 取 `1.05 / 0.95`，否则统一取 `1.10 / 0.90`。
6. **`W0B_RESIDUAL_P1_6`（全市场 `A1c` 静默丢分片与停牌股 `open_gap_pct` 回退污染）**：[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L532-L535)、行 `554-557` 与行 `592-595`。
   - **根因**：`_fetch_tencent_full_market` 第 `534` 行仍保留静默 `except Exception: continue`，丢分片零告警；第 `554` 与 `592` 行在停牌无开盘价（`open_p == 0`）时仍写 `eff_open = open_p if open_p > 0 else px/last_p`，把虚假 `0.00%` 涨幅塞进 `l45_0925_preview`。
   - **修复补丁**：停牌时 `open_gap_pct` 严格置 `None`；记录 `failed_chunks` 并在 `> 0` 时写入 `a1c_src_meta` 联动 `RED_SCAN_FAULT`。
7. **`W0B_RESIDUAL_P2_7`（次要源假绿灯与回放时效）**：[l41_live_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py#L1275)（`kpl_zt_theme` 硬编码 `"OK"` 与 `critical: False`）及 [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L948)（`attach_zsxq_pit_themes` 未传 `target_date=as_of`）。另 `v3_data_feed.py` 仍有若干旧 V3.4 函数写 `critical: False`，当前 L5.3 实盘未走该旧主链路，列作低优清理项。
8. **`W0B_RESIDUAL_P2_8`（`verify_l53_live_parity.py` 5 项自我安慰盲区）**：[verify_l53_live_parity.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py#L119)、行 `181-225` 与行 `282`。
   - 盲区包括：① 第 `282` 行对 `2025-09-05` 硬编码豁免 `set_eq`；② Suite D 只测隔离函数，从未端到端测 `fetch_fresh_quotes`、`scan_daily` 与 `run_eod` 的 `RED_SCAN_FAULT` 清单与文案阻断（所以完全漏过了 P0 崩溃漏洞 `BUG-1` 与文案矛盾 `BUG-2`）；③ 第 `223` 行仍在断言 `ST 5%`；④ 未测 `cninfo_notices` 与 `l48` 断更；⑤ `/tmp/l53_parity_off_truth_v1.parquet` 缓存未绑定脚本修改时间或哈希。

## 三、Wave 6 唯一实盘可执行清单（按严苛顺序）

1. **第一步（立刻执行，P0 封口）**：修复上述 `3` 项 P0 与 `3` 项 P1 生产漏洞（含 `fetch_fresh_quotes` `KeyError` 崩溃、09:25 飞书矛盾文案、`l53_track_guard` EOD 排序保护 `POL` 与 `09:25` 缺字段防静默、主板 ST `2026/07/06` `10%` 新规、`verify_catalog_factor_coverage` 真实门禁与 `raw_null_pct`），并扩写 `verify_l53_live_parity.py` Suite D 端到端单测重跑全绿。
2. **第二步（立刻执行，安全减法）**：退役清理 `L5.1 Wideband Backup`（4 文件 + catalog 转 `RETIRED`）；将已证伪的 `5` 条研究项在 `astock2_strategy_catalog.json` 中统一归档转 `RETIRED`；`BUNDLE_3` 暂保留 `F_DM_LASA1` 与 `G_PF7B_PM0`，仅按需单删 `F_DM_LASA5` 并同步改目录。
3. **第三步（先影子后转正）**：主钱袋维持 `L5.3` 单仓 `100%` 不变；以只读影子模式上线 `L6_POL_PURE (15D l52_trail)` 的 EOD 提示与 `09:25 -> 09:35` 让路记录，累计观测 `2` 至 `3` 次真实让路滑点 `<= 150bps` 且零卡顿后再拍板升级 `L5.4`。彻底否决 `NONPOL_DD6R5`（`M2/M3`）、`M1_12D`、`PB15`、所有动态切换和主仓拆双槽。

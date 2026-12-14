# RD068 Wave 3 中盘独立红队审定与统一回测引擎平价锁定报告

`总结论：L6_POL_PURE 叠加因果次日让路（09:25 卖旧票、09:30/09:35 买 L5.3）全过 6 项红队审计并批准进 Wave 4，BO_BOTH_PB15_ONLY 揪出 688313 仕佳光子 avm20=2.00 针尖孤峰（Joint50 单仓中位摔至 388.57x 低于基线）拦截降为 HOLD_WATCH，POL_MSHK>=1.8 证实系 2026 年 11 月政策爬虫重复入库通胀伪信号直接 KILL_NOW，统一裁判引擎 w3_unified_engine.py 15/15 项自测与前波 100% 对齐锁定。`

## 一、统一回测裁判引擎 `w3_unified_engine.py` 锁定与平价自测

已将 Wave 4 四路并行必须强制复用的唯一回测裁判写死为 [w3_unified_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_unified_engine.py)，并通过 `--selftest` 全项平价验证（`EXIT=0`，`26.4s`）：

1. **母盘与截断零漂移**：合并 `l50_master_panel_2021_2026` 与重建 `L4.8` 后的 `l50_sanity_20261208`（`FULL = 2021/01/04 至 2026/12/08`，`1,437` 交易日，`1,653,261` 行）；`2024/12/31` 物理截断漂移 `d52 / d53 / d53h / d_elo` 全为 `0.0`，零 `.BJ`、零表 2 前瞻 `fwd_*` 7 列、零财务估值列、零 `yfinance`。
2. **硬核价格与涨跌停断言**：内置 `calc_limit_prices_decimal`（严格 `Decimal ROUND_HALF_UP` 按 `10% / 20% / *ST 5%` 算精准涨跌停）与 `lookup_open_px_strict`（代码、日期或价格缺失直接抛 `KeyError`，严禁 `dict.get` 静默跳过）。对现役 `L5.3` 全期 `60` 笔单仓交易回查原生 `a_daily + a_delisted_daily`，买卖端涨跌停与停牌违规数为 `0 / 60`。
3. **现役 `L5.3` 基线 100% 数值对齐（`15/15 PASS`）**：`nDays = 243`；`DEV25 EW80 / 2S80 / 1S80 = 59.29x / 27.82x / 104.63x`；`OOS26 = 2.61x / 2.66x / 4.52x`；`FULL = 154.71x / 73.90x / 442.31x`；直接剥离 `FULL EW80 dEx3 = 100.00x`、`FULL 1S80 dEx3 = 154.74x`（`dEx5 = 88.04x`，对照重跑 `rerunEx3 = 150.67x`）；`1S_Px_Cov = 100.0%`。
4. **三大模拟器与四硬数工具全封装**：内置 `sim_ew`、`sim_2slot`、`sim_1slot`（显式区分 `none` / `theoretical_same0925` / `causal_eod_same0925` / `causal_eod_0930_override` / `causal_eod_no_sameday_swap`）、`sim_dual_sleeve`、去级联运气分解 `decompose_1s_delta`、`mc50_staggered_1s` 与 `run_joint50_perturbation`。

## 二、三大重度疑点穿透审计（[w3_midgame_audit.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_midgame_audit.py)）

### 1. `L6_POL_PURE + NextDayYield`：零未来函数、零级联运气、但实盘必须走 `09:25` 卖旧 + `09:30/09:35` 买新（裁决：`APPROVE_FOR_W4`）

1. **核心验真全绿**：`2024/12/31` 物理截断漂移 `0.0`；价格覆盖率 `100.0%`（`134/134` 次查价零缺失）；`Decimal ROUND_HALF_UP` 原盘核查 `67` 笔成交（`60` 笔 `L5.3` + `7` 笔 `L6_POL_PURE`）买卖端涨跌停与停牌违规 **`0` 笔**。
2. **红队自查两处隐蔽前提（EOD 偷看与同日 `09:25` 换股）**：
   - **检验 A（剥离 `t+1` 缺口偷看）**：Wave 2B 原代码用 `l53_pool` 建 `l53_by_sig`，隐含提前知道次日 `09:25` 缺口是否合格。改用严格因果的当日收盘 `sc53_pol_hyb >= 95.0`（全期共 `270` 个收盘信号日，其中 `27` 日次日因缺口或涨停未买成）触发让路后，实测误让路 `false_alarm = 0` 次，与理论版结果完全一致（`665.51x`）。
   - **检验 B（同日 `09:25` 资金约束与真实 `5m` 成交核验）**：A 股 `100%` 单票现金在 `09:25:00` 集合竞价卖出旧票后，资金在 `09:25:01` 即刻可用，不能在同秒 `09:25:00` 竞价买入新票，只能挂 **`09:30:00` 连续竞价开盘** 买入；若强行禁止当日再买（`CAUSAL_NO_SAMEDAY_SWAP`），则让路当天反而错过 `L5.3`，全期 `1S80` 跌至 `285.4x`。对全部 `4` 次让路日调取真实 `5m` 并集数据（`4/4` `100%` 覆盖）并按更保守的 **`09:35` 第 2 根开盘价** 买入换入的 `L5.3` 标的（`2022/02/09 600256 +277.3bps`、`2022/10/17 300261 +304.9bps`、`2026/04/02 002916 负89.3bps`、`2026/06/16 688141 负225.2bps`）：**`80bps` 下 `DEV25 1S = 131.72x`、`OOS26 1S = 5.27x`、`FULL 1S = 648.66x`、`direct_exTop3 = 226.93x`（基线 `154.74x`）；`120bps` 下 `FULL 1S = 496.13x`（基线 `347.91x`）**！

| 执行模式 | `DEV25 1S80` | `OOS26 1S80` | `FULL 1S` (`80/120/150/200bps`) | `direct_exTop3` (`rerunEx3`) | 补位 / 让路 / 误报 / 漏单 |
|---|---:|---:|---|---|---|
| 现役 `L5.3` 基线 | `104.63x` | `4.52x` | `442.3 / 347.9 / 290.6 / 215.3x` | `154.7x` (`150.7x`) | `0 / 0 / 0 / 0` |
| `NOYIELD`（不让路） | `108.30x` | `3.97x` | `401.6 / 310.9 / 256.6 / 186.3x` | `140.5x` (`136.8x`) | `7 / 0 / 0 / 5` |
| `CAUSAL_EOD_SAME0925` | `139.50x` | `5.10x` | `665.5 / 509.0 / 416.3 / 297.8x` | `232.8x` (`226.7x`) | `7 / 4 / 0 / 0` |
| `CAUSAL_EOD_SLIP50` (+50bps) | `138.12x` | `5.05x` | `652.4 / 499.0 / 408.1 / 291.9x` | `228.2x` (`226.7x`) | `7 / 4 / 0 / 0` |
| **`CAUSAL_5M_0935`（实盘真实价）** | **`131.72x`** | **`5.27x`** | **`648.7 / 496.1x`** (`80/120bps`) | **`226.9x`** (`120bps: 175.7x`) | **`7 / 4 / 0 / 0`** |
| `CAUSAL_NO_SAMEDAY_SWAP` | `103.99x` | `2.94x` | `285.4 / 221.0 / 182.3 / 132.4x` | `99.9x` (`97.2x`) | `7 / 4 / 0 / 0` |

3. **零级联运气与宽高原证明**：`decompose_1s_delta` 证实 `60/60` 笔 `L5.3` 买单零错位（`clock_cascade_shift_ratio = 1.0000`），全部 `+50.46%` 增厚纯来自 `7` 笔空仓补位（`5` 胜 `2` 负：`2022/01/27 金雷股份 负2.05% 让路`、`2022/09/21 固德威 +13.10% 让路`、`2024/02/23 强力新材 +14.04%`、`2024/04/24 万兴科技 负5.46%`、`2024/06/11 盛屯矿业 +11.63%`、`2026/03/25 盛屯矿业 +12.30% 让路`、`2026/06/15 湖南裕能 +0.49% 让路`）。`MC50` 错位开局胜基线率 **`100.0%`**（中位 `665.51x`，`P10 = 534.07x`）；`Joint50` `±10%` 联合微调 `FULL 1S80` 中位 `553.35x`（留存 **`83.1%`**，`OOS26` 留存 **`100.0%`**）。唯一风险提示为样本偏薄（`7` 笔补位、`4` 次让路），交由 Wave 4B/4D 与 Wave 5 逐笔复审。

### 2. `BO_BOTH_PB15_ONLY`：揪出单股 `avm20=2.00` 针尖孤峰与单槽级联拖累（裁决：拦截降为 `HOLD_WATCH`，禁入单仓主线）

1. **因果合规过关**：拉出全部 `25` 笔 `PB`（含 `22` 笔变动）逐笔核验，全部 `25/25` 严格在 `d` 日收盘触发、`d+1` 日开盘成交（`strict_d1_open = True`），`Decimal ROUND_HALF_UP` 零涨跌停违规。
2. **三项致命红队拦截铁证**：
   - **铁证 1（`BLOWOFF` 6 年只触发 `3` 次且 `OOS26` 触发 `0` 次，全靠 `688313 仕佳光子` 踩在 `avm20 = 2.00` 刀锋上）**：`3` 次 `BLOWOFF` 分别为 `2021/10/19 运达股份`、`2021/10/20 运达股份`（同一只票连着两天！）与 `2025/08/12 688313 仕佳光子`（`avm20 = 2.00`，`+29.14% -> +44.48%`）。只要在 `Joint50 ±10%` 扰动中把 `bo_avm` 从 `2.00` 微调到 `2.01+`，`仕佳光子` 立刻失效退化成纯 15 日占槽，导致 **`Joint50 FULL 1S80` 中位直接摔成 `388.57x`（`P10 = 288.42x`），大幅低于现役基线 `442.31x`**！这是教科书级的单股针尖孤峰。
   - **铁证 2（`OOS26` 仅 `3` 笔 `PB`，`100%` 靠 `300903 科翔股份 +40.62%` 单票撑起）**：`OOS26` 三笔配对差值分别为 `上海新阳 +4.16pp`、`光库科技 负0.97pp`、`科翔股份 +40.62pp`。剔最大 `1` 笔后 `OOS26` 骤降至 `+1.596pp`（仅剩 `2` 笔），剔最大 `2` 笔直接转负 **`负0.972pp`**（`DEV25` 剔最大 `1/2` 笔为 `+2.698pp / +0.969pp`）。
   - **铁证 3（`DEV25` 三口径全输且单槽存在显著负级联）**：`DEV25` 的 `EW80 (58.14 vs 59.29)`、`2S80 (25.00 vs 27.82)`、`1S80 (100.68 vs 104.63)` 三口径全低于现役基线！`decompose_1s_delta` 显示 `PB` 多持 `5` 天把 `5` 笔非 `PB` 单槽交易挤移（如 `2024/11/08 中文在线` 拖到 `11/29` 挤飞了 `300024 机器人 +23.79%`，换进 `600415 负1.22%` 与 `688256 负6.00%`），导致 `clock_cascade_shift_ratio = 0.6375`（单槽排期净损 `36.25%`），全靠 `仕佳光子` 与 `科翔股份` 两笔暴利才在表观掩盖成 `497.38x`。
3. **处置**：因 `FULL EW80` 在 `Joint50` 下中位 `171.17x`（留存 `101.0%`）说明 `PB 15d` 在等权/多槽确有慢热价值，故**严禁进入 `100%` 单仓主线**，降级 `HOLD_WATCH`（仅可在 Wave 4D 作为 `2Slot` 对照参考）。

### 3. `POL_MSHK >= 1.8` 过热过滤：实锤为 2026 年 11 月政策爬虫重复堆叠伪信号（裁决：`KILL_NOW`）

1. **8 个日期全部摊牌（`DEV25` 仅 `1` 日、`OOS26` `7` 日全扎堆 `2026/11`）**：`2021` 至 `2025` 整整五年 `1,212` 个交易日里，仅 **`2022/03/22`（`300031 宝通科技 负16.58%`, `mshk = 2.028`）** 出现 `1` 次；`2026/01` 至 `2026/10` 整整十个月 **`0` 次**；其余 **`7/8` 全部集中在 `2026/11/03, 04, 05, 06, 09, 10, 27`**（`mshk` 飙至 `2.60` 至 `4.75`，`pol_liq_5d` 飙至 `15.7` 至 `17.2`，`pol_rescue_10d` 飙至 `19.2` 至 `19.7`）。
2. **上游 `master_events_v2_latest.parquet` 实锤爬虫通胀**：`2026/01` 至 `2026/09` 月均仅 **`2.56` 条政策事件**（`2, 2, 4, 3, 3, 2, 4, 1, 2`），但 **`2026/11` 突增至 `21` 条（暴涨 `8.2` 倍，创 `12` 年单月最高）**。核对原表发现，同一件事（「三部门支持资本市场两项工具座谈会 / 第三批 1000 亿互换便利 + 回购增持再贷款」）在 `11/02` 至 `11/04` 被 `B11+E16`、`D04`、`A24+D04+E16`、`D04` 重复录入 **`4` 条 `res=2, liq=2` 重磅事件**，外加 `live_v2_20261125` 叠入 `6` 条，人为顶爆 `pol_macro_shock`。
3. **零单槽价值**：过滤 `mshk >= 1.8` 后 `FULL 2S80 = 73.90x`、`FULL 1S80 = 442.31x` 与现役基线完全不变。直接 **`KILL_NOW`**（严禁进策略规则；归口上游 `csrc_policy_model` 做同事件去重与单日上限工程治理）。


## 三、其余全部候选逐一红队裁决总表（统一引擎 `w3_unified_engine.py` 实测）

| 候选对象 | 红队硬核复核事实（`80bps` / `direct_exTop3`） | 最终裁决 | Wave 4 归属 |
|---|---|---|---|
| `L5.3_POL_HYB`（现役） | `FULL EW/2S/1S = 154.71 / 73.90 / 442.31x`，`dEx3 = 154.74x`，`Decimal` 涨跌停 `0` 违规 | **`KEEP_CORE`** | 全四路唯一基准 |
| `L6_POL_PURE + Causal Yield` | 因果 EOD 触发零误报；真实 `5m 09:35` 换买 `FULL 1S = 648.66x` (`120bps 496.13x`)、`OOS26 5.27x`、`dEx3 226.93x`、`J50 83.1%`、零级联 | **`APPROVE_FOR_W4`** | **Wave 4B + 4D** |
| `T2_V2_DD6R5_17T_5D` | 独立 `FULL EW/2S/1S = 2.69/3.30/3.65x` (`dEx3 1.71x`, `OOS26 1S 1.93x`)；`80/20` 双独立账户把 `FULL MDD` 从 `负30.1%` 压至 `负21.3%`（`Calmar 6.80`）；完胜 `L6_INST` 的 `186` 次撞单 | **`APPROVE_FOR_W4`** | **仅限 Wave 4D (`2Slot`/独立副账，禁入 `1S`)** |
| `SW_DD6_OR_R5` (`NONPOL`) | `DEV25 1S 104.63 -> 113.25x`，`FULL EW 154.71 -> 175.39x`，`FULL 1S 442.31 -> 478.78x`，`OOS26 1S 4.52x` 不变（`EW` 微降 `2.61 -> 2.57x`） | **`APPROVE_FOR_W4`** | **Wave 4C（需过 `Joint50` 与去级联证伪）** |
| Wave 2A **6 项 LOO 优先联检因子** | `G_L50_POL_KICK`（`raw 1,735, dPass +105`）、`F_ATT_ZSXQ_SIL`（`raw 80,271, dPass +5`）、`F_DM_LASA1`（`25,511`）、`F_DM_LASA5`（`65,697`）、`G_PF7B_PM0`（`6,079`）、`F_DM_CLIMAX`（`27,925, dPass +2`）；均有 `5..24` 处现役源码依赖，严禁单腿盲删 | **`APPROVE_FOR_W4`** | **Wave 4A（在 `L5.3` 与 `L5.3+POLPURE` 完整架构内联合验证）** |
| `BO_BOTH_PB15_ONLY` | `BLOWOFF` 6 年仅触发 `3` 次（`OOS26 0` 次），全靠 `仕佳光子 avm20=2.00` 针尖峰；`J50 1S80` 中位摔至 `388.57x < 442.31x`；`DEV25` 三口径全输；单槽负级联 `0.6375` | **`HOLD_WATCH`** | 禁入 `1S`；仅作 W4D `2Slot` 对照（W4B 可核验平滑版） |
| `AWH_13_20T` | `DEV25` 与 `2Slot (90.49x)` 强，但 `OOS26` `10` 次换票均亏 `负5.80pp`（胜率 `20%`），拖低 `OOS26 EW (2.43x)` 且 `OOS26 1S` 零增益（`4.52x`） | **`HOLD_WATCH`** | 禁入 `1S`；仅作 W4D `2Slot` 对照 |
| `US_GAP_WIDE` | `OOS26` 仅 `2` 笔过薄，`FULL 1S80`（`442.31x`）与 `OOS26 1S80`（`4.52x`）零变化 | **`HOLD_WATCH`** | 不入 Wave 4 |
| `F4_LOW_BASE_ZT_STRICT`（已实测 `3d/5d` 让路） | 缩短至 `3d` 独立失效（`1S = 1.00x, dEx3 = 0.56x`），拼 `L5.3` 因果让路跌至 `400.93x`（`OOS26 4.10x`）；`5d close_n` 因果让路虽把 `DEV1S` 提至 `123.45x`、`FULL` 至 `488.72x`，但 **`OOS26 1S` 仍从 `4.52x` 跌至 `4.24x`**；`5d fast_trail` 摔至 `337.07x`；`10d` 摔至 `286.61x` | **`KILL_NOW`（补位） / `HOLD_WATCH`（独立 `10d`）** | 不入 Wave 4（全部持有期均拖累 `OOS26 1S`） |
| `POL_MSHK >= 1.8` | `DEV25` 仅 `n=1`，`OOS26` `7` 日全在 `2026/11` 政策爬虫重复堆叠期（事件量暴涨 `8.2` 倍），且对 `2S/1S` 零影响 | **`KILL_NOW`** | 禁入 Wave 4（转上游去重工程修） |
| `SG_CLN_GAP_LE35` | 6 年 `243` 笔 `L5.3 Top1` 中**仅删掉 `1` 笔**（`2026/06/25 301611 珂玛科技 +4.25% 缺口 负7.49%`），`2S/1S` 零变化，系典型 `n=1` 事后过拟合 | **`KILL_NOW`** | 禁入 Wave 4 |
| `US_H15_CLOSE` | 并入 `L5.3` 后把 `FULL 1S80` 从 `442.31x` 砸烂至 **`187.18x`（暴跌 `57.7%`）** | **`KILL_NOW`** | 禁入 Wave 4 |
| `L6_INST` (`17T_NC_15L`) | `FULL 1S80 = 0.96x`（`dEx3 0.46x`）、`26H2_exJul = 0.74x`、拖垮 `L5.3 1S` 至 `311.39x`，且与 `T2_V2` 重撞 `186` 次全面落败 | **`KILL_NOW`** | 禁入 Wave 4 |
| `L6_YOUZI` (`13_20T_FT5`) | `OOS26 EW = 0.70x`（跑输基准 `16.9%`）、`OOS26 1S = 0.64x`、拖低 `L5.3 OOS26 1S` 至 `3.51x`（`负22.3%`） | **`KILL_NOW`** | 禁入 Wave 4 |
| `L5.1 Wideband Backup` | 6 年仅 `5` 笔、`2025` 与 `2026` 零触发、均益 `负3.71%`、对 `L5.3 2S/1S/OOS26` 零贡献 | **`KILL_NOW`（确认 `RETIRE`）** | W4A 确认清理零回归 |

## 四、Wave 4 四路唯一审定实验清单（详见 `w3_approved_manifest.json`）

Wave 4 四名 worker 必须统一 `import w3_unified_engine as eng`，严禁另起炉灶、严禁用 `rerunEx3` 替代 `direct_exTop3`、严禁 `dict.get` 静默跳价、严禁用同秒 `09:25` 理论换股冒充实盘收益：

1. **Wave 4A（因子联合消融与退役核验）**：在 `L5.3` 与 `L5.3 + L6_POL_PURE (Causal 09:35)` 完整合体架构下，对 Wave 2A 的 `6` 项 LOO 优先因子做单删与打包联删测试（严防 `astock` 教训 #2 连环踩雷），并确认清理 `L5.1 Wideband` 零回归。
2. **Wave 4B（空仓补位、因果让路与优先级终极对决）**：锁定 `L5.3 + L6_POL_PURE` 的严格因果让路（`09:25` 卖旧 + `5m 09:30/09:35` 买新及 `+30/50bps` 滑点，对照 `NoYield` 与 `NoSameDaySwap`），扫描 `L6_POL_PURE` 持有期 `10d/12d/15d` 与 `Joint50`，复核合体架构下分支优先级与平滑 `PB15` 压力测试。
3. **Wave 4C（宏观开关与动态时代切换 OOS 证伪）**：深度压测 `SW_DD6_OR_R5 (NONPOL)`（含 `Joint50`、去级联、`80/120/150/200bps`）、确认 `Track Guard 1.1T/1.3T/1.5T` 高原、检验 `POL >= 2.0T` 软降权与动态切换的 `OOS26` 证伪（严禁再测已毙的 `POL_MSHK >= 1.8`）。
4. **Wave 4D（仓位架构、去级联运气与实盘四硬数总榜）**：对比 `100%` 主单仓决赛方案 vs `2Slot` 去噪基准 vs 独立主副账户（`L5.3 1S + T2_V2 1S` `80/20`、`70/30`、`50/50`），输出全套 `80/120/150/200bps`、`direct_exTop1/3/5` vs `rerunEx3`、`ex924` vs `incl924`、`MC50` 与 `decompose_1s_delta` 总表，直供 Wave 5 双盲红队终审。

## 五、Wave 3 硬产出清单（零修改生产文件）

- 统一锁定回测引擎：[w3_unified_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_unified_engine.py)（`--selftest` `15/15 PASS`, `EXIT=0`）
- 中盘红队取证脚本：[w3_midgame_audit.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_midgame_audit.py)（`EXIT=0`）
- 结构化取证数据包：[w3_midgame_audit_summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_midgame_audit_summary.json)
- Wave 4 审定实验清单：[w3_approved_manifest.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_approved_manifest.json)
- 本红队审定报告：[w3_midgame_redteam_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_midgame_redteam_report.md)

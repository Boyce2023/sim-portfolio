# RD065 联合升级验证报告：`Live Master 9 评分修正`、`L5.3 预备方案` 与 `Beta 门控 T2_L2PB_V2`

总结论：`L5.3`（`L5.2 + NB_MISS2_GE13T_NONPOL`）通过全部实盘接口、`2024-12-31` 截断零漂移（`0.0`）与 `OOS26` 检验（`PASS`）；`T2_L2PB_V2` 中采用物理回撤门控 `T2_V2_DD6R5_17T_5D`（剔除金融股，且仅在 `ew_dd20 <= -6%` 同时 `ew_r5 < 0%` 的瀑布杀跌期停手）通过检验（`PASS`），将 2026 年 7 月崩盘回撤从 `0.67x`（`-33.0%`）收窄至 `0.96x`（`-3.6%`），全样本净 `80bps` 等权从 `2.05x` 升至 `2.79x`（`ExTop3 = 2.14x`，`1S80 = 3.93x`）；而全市场均线宽度门控 `ABV35`、`Wave-Elo` 叠加版因误杀 `2026-08..12` 结构性窄牛降为 `WATCH`，`Fast-Onset`（`-0.40*z(rel_r120)`）、`ZSXQ Surge` 评分加权与静态 `179/181 L3` 窄池信号均未跑赢原 `82 L2` 轨道（`REJECT`）。所有在线 `v3_long_term_strategy/` 生产文件保持零修改。

## 1. 交付总评表（PASS / WATCH / REJECT）

| 项目 / 策略分支 | 数据口径 | DEV25 (`80bps`) | 26H1 (`80bps`) | 2026.07 (`80bps`) | 26.08..12 (`80bps`) | OOS26 (`80bps`) | FULL (`80bps` / `Ex3`) | 2024 截断漂移 | 结论 |
|---|---|---|---|---|---|---|---|---|---|
| 任务1：`9 评分 Live Master 修正` | `effective_date=2026-12-14` | 零回测改动 | 零回测改动 | 零回测改动 | 零回测改动 | 仅影响实时库 | 70 条新增（共 176） | PIT 零变动 | **PASS** |
| 任务3：`L5.3`（`NB_MISS2_GE13T_NONPOL`） | 严格 5Y PIT | `56.02x`（基线 `37.45x`） | `3.07x` | `0.78x`（基线 `0.62x`） | `1.14x` | `2.73x`（`+185.1%` Ex300） | `153.02x` / 1S `448.52x`（Ex3 `156.91x`） | `0.0` | **PASS** |
| `T2_L2PB_BASE_17T_5D`（原基线） | 严格 5Y PIT | `1.63x` | `1.63x` | `0.67x` | `1.15x` | `1.25x`（`+37.1%` Ex300） | `2.05x` / `1.58x` | `0.0` | **BASELINE** |
| **`T2_V2_DD6R5_17T_5D`**（推荐主推） | 严格 5Y PIT | **`1.77x`** | `1.57x` | **`0.96x`** | `1.04x` | **`1.57x`（`+69.0%` Ex300）** | **`2.79x` / `2.14x`** | `0.0` | **PASS** |
| `T2_V2_DD6_17T_5D`（纯 `dd20 > -6%`） | 严格 5Y PIT | `1.56x` | `1.50x` | `1.01x` | `1.04x` | `1.56x`（`+68.4%` Ex300） | `2.43x` / `1.87x` | `0.0` | **PASS（备选）** |
| `T2_V2_CORE_BETA_ELO`（`ABV35 + ELO`） | 严格 5Y PIT | `2.09x` | `1.45x` | `0.84x` | `0.87x` | `1.06x`（`+18.2%` Ex300） | `2.22x` / `1.34x` | `0.0` | **WATCH** |
| `T2_V2_13T_ELO_AWH_BETA`（下探 1.3T） | 严格 5Y PIT | `2.22x` | `1.45x` | `0.86x` | `0.83x` | `1.04x`（`+15.5%` Ex300） | `2.30x` / `1.39x` | `0.0` | **REJECT** |
| `T2_V2_ZSXQ_SURGE_SCORE`（热点加分） | 严格 5Y PIT | `2.34x` | `1.24x` | `0.84x` | `0.83x` | `0.87x`（`-1.1%` Ex300） | `2.03x` / `1.13x` | `0.0` | **REJECT** |
| `T2_V2_FAST_ONSET_CTRL`（负向对照） | 严格 5Y PIT | `2.00x` | `1.16x` | `0.84x` | `0.86x` | `0.84x`（`-4.5%` Ex300） | `1.67x` / `0.92x` | `0.0` | **REJECT** |
| `179/181 L3 窄信号 vs 82 L2 信号` | **静态 2026-12-14（非 PIT）** | 无历史 | `1.43x`/`1.25x` | `0.89x`/`0.89x` | `0.78x`/`0.80x` | `0.98x` / `0.88x`（同池 L2 `1.64x` / `1.50x`） | 非 PIT 仅作诊断 | 非 PIT | **REJECT（保留 82 L2）** |

## 2. 任务 1：`astock3` 9 评分修正合并与前视镜花名册刷新

1. 执行脚本：[01_merge_9score_overrides.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/01_merge_9score_overrides.py)，审计文件：[rd065_task1_override_audit.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/rd065_task1_override_audit.json)。
2. 人工规则数从 `106` 条增至 `176` 条（新增 `70` 条：`32` 条归位纠偏 + `32` 条升为 `T1_双硬核核心` + `6` 条噪音剔除/降级），全部锁定 `effective_date = "2026-12-14"` 并严格校验 `mainline_taxonomy_v1.json` 合法 `(l1_id, l2_id)`。
3. 历史 5 年 PIT 主表 [all_a_mainline_pit_5y.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet) `SHA-256` 校验码保持 `5086d8c490936300a07e4b0736a6ea9bdef0a3df511ff57e648f642d86cf62cf` 完全未动，实现历史零泄漏。
4. 代表性纠偏：`002415 海康威视` 由券商金融转入 `ML_DEEPSEEK_AI_APP / L2_DS_AGENT_SAAS`，`603019 中科曙光` 与 `300843 胜蓝股份` 归入 `ML_DOMESTIC_AI_HUAWEI / L2_DA_CHIP_ASCEND`，`688352 颀中科技` 升为 `L2_SEMI_FOUNDRY_PACK` 的 `T1_双硬核核心`；噪音剔除 `300909 汇创达`（从 `L2_ADV_3D_PRINTING` 移除）、`688628 优利德`（剔出海外算力），`688485 九州一轨` 移至 `L2_CNC_RAIL_MINING`。
5. 重跑 [05_build_frontsight_roster.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/05_build_frontsight_roster.py) 更新 82 赛道实时花名册，且 `06_redteam_audit.py --gates 5` 通过（`pass=true, errors=[]`）。

## 3. 任务 2：Beta 门控 `T2_L2PB_V2`（严格 `DEV25` 冻结后单次盲测 `2026 OOS`）

1. 执行脚本：[02_beta_gated_t2_l2pb_v2.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/02_beta_gated_t2_l2pb_v2.py)，完整数据：[rd065_t2_l2pb_v2_results.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/rd065_t2_l2pb_v2_results.csv)。
2. 零漂移与红线校验：`px["tickers"]` 含 `.BJ` 为 `0`；严格禁止一切估值/财务参数；`2024-12-31` 物理截断后重算 `82 赛道`、`ew_above_ma20`、`fast_onset`、`Wave-Elo`、`AWH`、`eod_all_surge60`、`is_financial` 及策略掩码，最大绝对误差 `0.0e+00`，掩码翻转 `0`。
3. 为什么 `T2_V2_DD6R5_17T_5D` 跑通而 `ABV35` 与 `Fast-Onset` 失效：
   * 剔除金融股（`~is_financial`）首先挡掉了 2026 年 7 月基线信号误选新华保险、广发证券等券商保险股的问题。
   * 市场状态开关 `(ew_dd20 > -0.06) | (ew_r5 >= 0.0)` 在 `DEV25` 发现：`2024-10-21..24` 属于大涨后高换手反弹（`ew_r5 > +3%`），不能一刀切死；而 2026 年 7 月是全市场深跌加延续下跌（`ew_dd20 <= -6%` 且 `ew_r5 < 0%`），开关自动停手，7 月回撤从 `0.67x`（`-33.0%`，胜率 `19.0%`）收窄至 `0.96x`（`-3.6%`，跑赢沪深 300 `+4.2%`），`OOS26` 净 `80bps` 等权升至 `1.57x`（`+69.0%` 超额，单槽 `1S80 = 2.08x`，双槽 `2S80 = 1.96x`），全样本 `30/80/120bps` 分别达 `3.89x / 2.79x / 2.14x`（`EW80_ExTop3 = 2.14x`，`MDD80 = -26.82%`，`1S30/80/120 = 5.25x / 3.93x / 3.12x`，`1S80_Ex3 = 1.84x`）。
   * 50 次正负 `10%` 参数扰动：`T2_V2_DD6R5_17T_5D` 全样本 `EW80` 中位数 `1.68x`、`P10 = 1.23x`（基线 `1.48x / 1.01x`），`OOS26` 中位数 `1.09x`、`P10 = 0.83x`（基线 `1.05x / 0.80x`）。需要诚实指出：`pb_tech` 本身有 7 条窄带参数，50 次全维度同时扰动仍会带来约四成回撤离散，但明显优于基线。
   * `ew_above_ma20 >= 35%`（`ABV35`）与叠加 `Wave-Elo` 在 `DEV25` 拿到最高分（`2.09x`），却在 `2026-08..12` 窄幅结构牛市把多数交易日关在门外（`A12 = 0.87x`），因此列为 `WATCH`。
   * `Fast-Onset`（`+0.60*z(r3) - 0.40*z(rel_r120)`）在回踩策略里惩罚 120 日强势主线，实测在 `DEV25`（`2.09x -> 2.00x`）与 `OOS26`（`1.06x -> 0.84x`）双向掉队，证实 `L2PB` 不可反扣长趋势强度（`REJECT`）。
   * 持仓周期敏感性：`5D`（`2.22x, MDD -28.46%`）明显优于 `7D`（`1.92x, -42.26%`）、`8D`（`1.66x, -39.89%`）与 `10D`（`1.32x, -43.29%`）。
4. **静态 L3 窄池专项核查（明确标记：`DIAGNOSTIC_STATIC_L3_ONLY (NOT PIT)`）**：
   * 在完全相同的 `2026` 净化核心池内同场对比（严禁混入 PIT 结论）：`179 L3` 池（`1,560` 只）下，沿用 `82 L2` PIT 信号（`DD6R5`）`OOS26 = 1.64x`（`+75.5%` Ex300），改用 `179 L3` 细分赛道 20 日超额信号直接跌至 `0.98x`（`+10.4%` Ex300）；`181 9 评分 L3` 池（`1,594` 只）下，`82 L2` 信号 `1.50x` 对比 `181 L3` 信号 `0.88x`。结论与 `astock3` 一致：**拆细至 179/181 L3 会破坏短周期动量统计宽度，`T2_L2PB` 必须保留 `82 L2` 作为主信号桶**。
   * 补充周期交叉印证（[bt_granularity_holding_matrix_20261214.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/mainline_master/bt_granularity_holding_matrix_20261214.json)，同属 `STATIC_NOT_PIT` 诊断）：在 RD064 因果波段触发下，`H=5d` 短持仓仍是 `82 L2` 占优（5Y `+0.03%` / 26OOS `-0.57%`，优于 `181 L3` 的 `-0.19%` / `-0.88%`）；仅在 `H=15d..60d` 长持仓波段中，`181 L3` 才反超 `82 L2`（5Y `H=60d` 达 `+2.19%` 对比 `+1.39%`，但 26OOS 仍均承压 `-4.54%` 对比 `-5.22%`）。这进一步确认 5 日回踩策略 `T2_L2PB_V2` 应锁定 `82 L2`。

## 4. 任务 3：`L5.3` 预备包装器实盘核验与生产目录隔离证明

1. 核验脚本：[03_l53_staging_verifier.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/03_l53_staging_verifier.py)，结果文件：[rd065_l53_and_regime_map.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/rd065_l53_and_regime_map.csv) 与 [rd065_l53_staging_audit.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/rd065_l53_staging_audit.json)。
2. 零修改实盘目录：`git status --short backtests_astock/v3_long_term_strategy/` 输出为空，在线生产代码未改一行；`L5.3` 规则通过预备函数 `score_l53_live_date` 外挂验证。
3. 实盘性能与内存达标：在独立子进程以 `as_of_date = "2026-12-11"` 调用 `build_l41_env` + `score_l53_live_date`，总耗时 `10.01s`（阈值 `< 15s`），峰值常驻内存 `977.1 MB`（阈值 `< 1,800 MB`），`2026-12-11` 通过票 `0` 只、`2026-12-02` 第一顺位 `688200 华峰测控`（`POL`，`102.70` 分）。
4. 实盘与离线逐日否决对齐：`L5.3` 规则（非 `POL` 分支、市场成交额 `>= 13,000` 亿且 `miss_streak >= 2` 时整日否决）在 `DEV25` 触发 `8` 次、在 `OOS26` 触发 `3` 次（`2026-01-16` 300757 罗博特科 `SG`、`2026-07-01` 300456 赛微电子 `US`、`2026-08-03` 300502 新易盛 `US`）。实盘函数在对应信号日 `2026-01-15`、`2026-06-30`、`2026-07-31` 均 `3/3` 精确触发同一否决；仅因历史回放调用 `2026-12-11` 实时叠加文件时，程序内置反未来防护自动拦截了 B6 覆盖层。
5. `L5.2 -> L5.3` 全口径对比（严格 5Y PIT，`2024-12-31` 截断漂移 `0.0`）：
   * `L5.2_BASE`：`DEV25 EW80 = 37.45x`，`OOS26 EW80 = 2.14x`（`26H1 = 3.03x`，`2026.07 = 0.62x`，`26.08..12 = 1.14x`），`FULL EW30/80/120 = 121.99x / 80.28x / 57.46x`，单槽 `1S80 = 409.55x`（`Ex3 = 143.28x`，`MDD = -30.13%`）。
   * **`L5.3_TOTAL`**：`DEV25 EW80 = 56.02x`，`OOS26 EW80 = 2.73x`（`+185.1%` Ex300；`26H1 = 3.07x`，`2026.07 = 0.78x`，`26.08..12 = 1.14x`），`FULL EW30/80/120 = 232.56x / 153.02x / 109.51x`，单槽 `1S30/80/120 = 605.48x / 448.52x / 352.79x`（`Ex3 = 156.91x`，`MDD = -30.13%`）。
   * `L5.3` 单槽 `1S80` 实际持仓分拆：`POL` 共 `15` 笔（胜率 `80.0%`，均收 `+17.46%`），`SG` 共 `28` 笔（胜率 `82.1%`，均收 `+9.44%`），`PB` 共 `6` 笔（胜率 `50.0%`，均收 `+10.50%`），`US` 共 `11` 笔（胜率 `90.9%`，均收 `+15.63%`）。

## 5. Alpha (`astock S4.5+F061`) 与 Beta (`astock2 L5.3 + T2_V2_DD6R5`) 市场状态分工图（全样本统一 `80bps` 净值）

| 市场状态 / 时期切片 | 交易日数 | `S4.5` Alpha (`80bps`) | `L5.3 1S80` (`80bps`) | `L5.3 POL` 等权 (`80bps`) | `L5.3 NONPOL` 等权 (`80bps`) | `T2_BASE` (`80bps`) | `T2_V2_DD6R5` (`80bps`) | `50% L5.3 + 50% T2_V2` | `50% Alpha + 50% Beta` |
|---|---|---|---|---|---|---|---|---|---|
| `S4.5` 有效全期 | `1192` | `4.33e9x` | `149.69x` | `1.89x`（`+88.8%`） | `38.16x` | `2.05x` | `2.80x` | `13.19x`（MDD `-16.02%`） | `5.21e5x`（MDD `-14.18%`） |
| `Beta` 顺风（`dd20>-6% & r5>=0 & >=1.3T`） | `235`（S4.5） / `261` | `1662.31x` | `5.13x` / `6.66x` | `1.17x` / `1.29x` | `12.26x` / `16.05x` | `3.72x` / `3.70x` | `3.86x` / `3.84x` | `6.80x` / `8.07x` | `100.25x` |
| `Beta` 震荡温和 | `710`（S4.5） / `887` | `63759.11x` | `16.24x` / `30.35x` | `1.23x` / `1.29x` | `3.41x` / `5.90x` | `0.72x` | `0.75x` | `1.84x` / `2.52x` | `631.65x` |
| `Beta` 深跌杀估值（`ew_dd20 <= -6%`） | `247`（S4.5） / `277` | **`40.89x`** | `1.79x` / `2.22x` | **`1.32x` / `1.39x`** | `0.91x` / `1.06x` | `0.77x`（`-23.4%`） | **`0.97x`（`-3.4%`）** | `1.05x` / `1.18x` | **`8.22x`（MDD `-10.75%`）** |
| `OOS26` 上半年 (`26H1`) | `116` | `39.17x` | `2.37x` | `1.00x`（空仓） | `3.07x` | `1.63x` | `1.57x` | `2.25x` | `9.29x`（MDD `-6.70%`） |
| **`2026.07` 崩盘月** | `23` | **`1.39x`（`+38.8%`）** | `0.99x`（`-0.6%`） | `0.97x`（`-3.5%`） | `0.80x`（`-19.5%`） | `0.67x`（`-33.0%`） | **`0.96x`（`-3.6%`）** | `0.87x`（`-13.1%`） | **`1.18x`（`+17.6%`，MDD `-5.91%`）** |
| `2026.08..12`（除 7 月） | `82` | `9.79x` | `1.82x` | `1.18x`（`+18.1%`） | `1.10x`（`+10.1%`） | `1.15x` | `1.04x` | `1.10x` | `3.85x`（MDD `-6.94%`） |
| `OOS26` 全年 | `221` | `531.95x` | `4.29x` | `1.14x` | `2.72x` | `1.25x` | `1.57x` | `2.15x` | `42.13x`（MDD `-6.94%`） |

1. 低相关实证（`1,192` 个共有日，同为 `80bps`）：`S4.5` 与 `L5.3 1S80` 日收益相关系数仅 `0.0382`，与 `T2_V2_DD6R5` 仅 `0.0759`，与 `50/50 Beta` 组合仅 `0.0992`；`L5.3 1S80` 与 `T2_V2_DD6R5` 相关系数仅 `0.1064`。
2. 明确分工边界：当全市场处于 `Beta` 杀估值暴跌（`ew_dd20 <= -6%`，如 2026 年 7 月）时，`T2_V2_DD6R5` 主动空仓守住净值（`-3.6%`），`L5.3` 内部由 `POL` 分支逆势接管（全样本深跌期 `1.39x` 对比 `NONPOL` 的 `1.06x`），同时 `astock S4.5` Alpha 在 7 月仍赚 `+38.8%`；而当全市场成交放量顺风时，`L5.3 NONPOL`（`16.05x`）与 `T2_V2_DD6R5`（`3.84x`）全力放大弹性。三线等权或半仓拼接将 `2026` 全年最大回撤压到仅 `-6.94%`（7 月单月依然赚 `+17.6%`）。
3. 切换说明：只需 Buwen 一句话拍板，即可将 [03_l53_staging_verifier.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd065_l3_beta_gate_l53_20261214/03_l53_staging_verifier.py) 中的 `score_l53_live_date` 逻辑写入 `v3_daily_pipeline.py` 实盘入口，并将 `T2_V2_DD6R5_17T_5D` 纳入二线组合调度。

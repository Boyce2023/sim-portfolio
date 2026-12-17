# S6.2 一次性生产代码改动施工蓝图（W6 交付给 `astock`）

> 本蓝图仅作施工规范，`w6_s62_joint_qa` 未改动任何现役生产文件。拿到 Buwen 拍板后，由 `astock` 按本清单一次性修改全部评分与风控脚本并跑完回归测试。

---

## 一、已批与第一栏必改清单（直接进 `S6.2` 生产）

### 1. 合入 W4 已批 `OH3` 3 项套牢扣分（注意与现役因子防重）

* **一进二 `s_1to2`**：`sim-portfolio/scripts/fast_1to2_today.py`（函数 `evaluate_1to2_v19_df` `L2475至L2689`，总分 `df["tot"]` `L2645` 与 `df["tot_no_t3"]` `L2647`）
  * 改动：严格复用 `rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa/_qa_s61_variants.py` 的 `dd20_hl` 非线性套牢扣分公式叠加至 `tot` 与 `tot_no_t3`。
  * 防重校验：严禁再叠 W1 `bias20_pre`（与 `dd20_hl` 相关系数 `0.7945`）。
* **三进四 `s_3to4`**：`sim-portfolio/scripts/live_3to4_v40_engine.py`（`_calc_3to4_v40_core_score` `L173至L258`）
  * 改动：按 `OH3` 冻结规格增加 `pos20_cc <= 0.50` 扣 `15` 分规则（须用严格收盘价口径 `pos20_cc`，严禁混用高低点口径 `pos20_hl`）。
  * 防重校验：核对 `L248至L252` 原有 `U01`（`pos20_d0 <= 0.50` 加 `5` 分），按 `OH3_F_Joint` 同口径对齐，严禁两套 `pos20` 口径打架。
* **20cm `L1`**：`sim-portfolio/scripts/fast_20cm_ranglu_today.py`（函数 `score_l1_lowopen` `L1255至L1357`，综合分 `sc_uni` `L1332`）
  * 改动：在 `sc_uni` 叠加 `OH3 L1_Pen4` 线性套牢扣分。
  * 防重校验：严禁再叠 W1 `stepup_20d > 5%`（与 `overhead_amt_ratio_60d` 共线性 `-0.7594`）或 W9 `dP2` 反转。

### 2. [A1] 三进四清理 4 项零增量死因子

* 目标文件：`sim-portfolio/scripts/live_3to4_v40_engine.py`（函数 `_calc_3to4_v40_core_score` `L173至L258`）
* 改动内容：物理移除 `T09`（`L194至L197` 换手封板 `+3`）、`T15`（`L231至L232` 队友核按钮 `-10`）、`T18`（`L240至L241` 沪深300急杀 `-8`）、`T21`（`L221至L222` 拉萨扎堆 `-5`，**保留 `L219至L220` `T05` 零拉萨 `+4`**）。
* 测试验证：IS（2021至2024）应精准剔除 `2023-05-08 603533 掌阅科技 (-1.57%)`，其余 OOS（样本外）交易零变动。

### 3. [A2] 三进四影子对齐 `S4.5` 拆掉过时 `RD049+P2` 门禁

* 目标文件 1：`sim-portfolio/scripts/fast_v22_shadow_today.py`（`L60`、`L359`、`L372至L373`、`L397`、`L478至L485`）
* 目标文件 2：`sim-portfolio/scripts/astock_mac/shadow_evaluators.py`（函数 `eval_3to4_shadow` `L123至L215`）
* 改动内容：停止用 `RD049`（`min_34_rd049`、`af03_req`）拦截 `s_3to4` 且移除 `P2 pos750 < 0.50` 挽救分支（`L171至L175` 改为 `pass_v22 = pass_v21`，纯 `sc_v >= 90` 与骨架门控）。同步保留 `shadow_config.py` 或清理无效 `v22_diffs` 告警（`L211至L214`）。

### 4. [A3] 全市场毒丸正则统一纠偏为 `TOX_TRUE_EVIL_RE`

* 目标文件 1：`sim-portfolio/scripts/fast_4to5_today.py`（`L77至L79` `TOX_STRICT_RE`）
* 目标文件 2：`sim-portfolio/scripts/live_3to4_v40_engine.py`（`L150` `TOX_RE`）
* 目标文件 3：上游生成 `stock_flow_chip_pit.parquet` 中 `tox_90d` 字段的脚本与 `sim-portfolio/scripts/fast_20cm_ranglu_today.py`（`L956` `allow_tox`）
* 统一正则规格（`TOX_TRUE_EVIL_RE`）：
  * **拦截项（真毒丸）**：`(?:减持.*(?:计划|预披露)|(?:计划|预披露).*减持|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市|问询函|关注函|监管工作函)`（澄清公告限 `4` 日内）。
  * **强制豁免项（严禁误杀）**：`(?:不减持|承诺不减持|终止减持|提前终止减持|减持.*(?:完成|结果|完毕)|实施完毕|回复|回函|取消|撤销|解除|不予|股票交易风险提示|业绩预告)`。
* 策略开关锁定：`fast_20cm_ranglu_today.py` 中 `score_l4_v11`（`L1005`）保持 `allow_tox=True`（吃纠偏红利），**`score_l2_inst`（`L1147`）强制死锁 `allow_tox=False`**（严禁采纳 W5 误加毒丸）。
### 5. [A4] 现网已对齐条目确认（只核验不动逻辑）

* `sim-portfolio/scripts/s5_regime_engine.py`（`check_s5_1to2_s1c_flag` `L1094至L1115`）：确认全期无日期门槛执行 `amt_t >= 1.3T` 并与 `fast_1to2_today.py`（`L2432至L2439`、`L2731至L2735`）打通。
* `sim-portfolio/scripts/dual_core_temp_radar.py`（`L267`、`L375` `yizi_in_first5 >= 3` 及 `L522至L546` 沪深开关）：确认已生效，不做回退。

### 6. [A5] `20cm` 物理死特征清理与上游 `zsxq` 修复

* 目标文件：`sim-portfolio/scripts/fast_20cm_ranglu_today.py`
  * `PARAMS_L2_INST`（`L117至L118`）与 `score_l2_inst`（`L1177` `w_micro_pen` / `L1183` `w_zsxq_fund`）：清理 `L2_C_micro` 与 `L2_D_zsxq` 等 W8 核实零触发/物理死特征（含 `L1235至L1240` 冗余遥测字段）。
  * `score_l1_lowopen`（`L1273`、`L1314至L1318`）：移除永久零触发的 `elig_b` 死分支。
* 上游数据工单：核修 `zsxq_stock_pit_features.parquet` 生产链路（当前 20cm 全量 `894,120` 行 `eod_repeat_ratio` 最小为 `1.000`，`<=0.5` 计数为 `0`），修复前禁止在打分器启用任何依赖 `eod_repeat_ratio<=0.5` 的加分项。

### 7. [A6] W2 `astock2` Top2 保护优先制度（`CProt_aiTop2`，仅近 2 年现行有效）

* 目标文件：`sim-portfolio/scripts/astock_mac/emitter_buy.py`（主仓裁决与顺位段 `L701至L726`、`L880至L920`）及上游 `rd076` 盘后特征表读取模块。
* 因果硬规格：
  * 必须严格读取 **`T` 日盘后已收盘生成**的 `rd076` 排名与 `in_l3_nonhit` 标签，严禁使用 `T+1` 日内行情反推。
  * 触发逻辑：当今日主仓候选同时命中 `rd076` 科技方向 `in_l3_nonhit` 且 `ai_rank in (1, 2)` 时，启用 `CProt_aiTop2` 低顺位保护（在同门禁候选排序中免被次优低排位替代；参考样本：`2025-02-13 000818 航锦科技`、`2025-08-05 301357 北方长龙`）。
  * 严禁上线 `CF_aiTop2Tech_p8`（实测 2026 OOS 净值从 `540.4x` 降至 `515.9x`），严禁将 `astock2` 外推至 5 年回测结论。

---

## 二、第二栏灰区可配置开关（默认关闭 `False`，等 Buwen 拍板后再改 `True`）

* **[G1] 二进三坏形态软扣**：`sim-portfolio/scripts/fast_2to3_today.py` 函数 `evaluate_2to3_candidate`（`L251` 起）新增配置常量 `W1_2TO3_SHALLOW_SLOW_PEN = False`；若拍板开启，当首板前满足 `ret_pre20 >= 0.20` 且 `dd20_hl > -0.10` 时扣 `8.0` 分（仅 IS 有效，OOS 样本 `0`）。
* **[G3] 控异动 `S4_Pure` 拆 `<1.3T` 门**：`sim-portfolio/scripts/fast_s44_abn12_today.py`（`L156` `vol_gate_ok`）新增开关 `ABN12_S4_ALLOW_LT13T = False`；`C3_A14` 继续强制 `>= 1.3T`。

---

## 三、不可触碰护城河与上线前回归必测清单

1. **三项代码死锁禁改**：
   * `sim-portfolio/scripts/fast_20cm_ranglu_today.py` `PARAMS_L4_V11["l4_require_margin_elig"] = True`（`L99`、`L1030至L1032`）加断言死锁，严禁降级为软扣。
   * `fast_20cm_ranglu_today.py` `score_l2_inst`（`L1147`）锁定 `allow_tox=False`。
   * `sim-portfolio/scripts/s44_rules_engine.py`（`L44至L52`、`L650至L720`）与 `astock_mac/emitter_buy.py`（`L854至L872`）的 4 条暂态策略有效窗口（`2026-07+` / `2026-10+`）严禁改写或外推。
2. **上线后必跑验证单测与实盘校验**：
   * 正则单元样本校验：`TOX_TRUE_EVIL_RE` 对 `300502 新易盛`（减持实施完毕）、`688500 慧辰股份`（提前终止减持）、`688808 联讯仪器`（业绩预增）必须返回 `False`；对 `301076 新瀚新材`（减持预披露）、`603700 宁水集团`、`300804 广康生化` 必须返回 `True`。
   * 全量工程护栏测试：`verify_astock_live_parity.py`、`test_s6_engineering_stress.py`、`test_s44_live.py`、`test_s41_yield_and_independence.py`、`test_v25_autojson_pipeline.py` 全部 `exit 0`。

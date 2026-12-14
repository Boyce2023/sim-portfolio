# RD068 Wave 0 工程防漏算与实盘回测平价取证报告

> **总结论**：生产主链路（`sim-portfolio/backtests_astock/v3_long_term_strategy/`）与离线 `L53_POL_HYB` 回测裁判之间存在 **6 项 P0 级结构性不一致** 与 **30 处 `P0_FATAL_SILENT_CORRUPTION` 静默吞错/假绿灯**。在 `34` 个跨年多分支样本日（`2021-04-28` 至 `2026-12-08`，共 `304` 条股票-交易日记录）实测中：全局绝对总分最大偏差 **`19.496610`**（`L5.2` 为 **`13.030000`**），`7/34` 个交易日候选集不一致，`9/34` 个交易日 `09:25` 买单 Top-1 与离线买池 Top-1 不一致，`13` 条样本 `wave_elo_miss_streak` 错配，`52` 条样本 `t2_dual_t4` 漂移。所有 10 个核心生产脚本共检出 **`454`** 条异常处理/`fillna`/`critical` 屏蔽/字典默认值风险点（**`30` 个 P0**、**`125` 个 P1**、**`299` 个 P2**）。

---

## 一、核心取证汇总指标（`w0_parity_diff_table.csv` 实测）

| 核验维度 | 实测结果 | 代表性失真样本 |
|---|---|---|
| 抽检日期 / 股票行 | `34` 日 / `304` 行（`23` 个非空信号日） | 覆盖 `2021-2026` 全部 `POL`/`US`/`SG`/`PB`/`L5.3 veto`/`POL T4`/近期实盘周 |
| `abs(live_sc53 - off_sc53h) > 1e-4` | **`63 / 304`** 行，最大 **`19.496610`** | `2026-05-28 300903`（`89.73` vs `109.23`）；`2021-06-25 300077`（`83.52` vs `98.64`） |
| `abs(live_sc52 - off_sc52) > 1e-4` | **`62 / 304`** 行，最大 **`13.030000`** | `2026-11-30 688783`（`101.54` vs `88.51`）；`2026-12-01 002008`（`99.59` vs `90.59`） |
| EOD 候选集不一致（`set_eq == False`） | **`7 / 34`** 日（`35` 行进出差） | `2021-06-25`, `2025-09-05`, `2026-05-28`, `2026-11-30`, `2026-12-01`, `2026-12-02`, `2026-12-08` |
| `09:25 T1O` Top-1 != 离线可买 Top-1 | **`9 / 34`** 日 | `2025-09-05`（实盘买 `300757` vs 离线空仓），`2025-04-11`（`300433` vs `300432`），`2026-12-01/02/08` |
| `wave_elo_miss_streak` 错配 | **`13 / 304`** 行 | `2025-09-05 300757`（`0` vs `2`），`2026-11-30 002851`（`6` vs `0`），`2026-11-25 002603`（`10` vs `1`） |
| `t2_dual_t4` 漂移（`> 0.01`） | **`52 / 304`** 行 | `2026-12-08 300855`（`35.60` vs `19.23`），`688795`（`30.58` vs `27.08`） |

---

## 二、逐疑点根因取证

### 1. 为什么 `verify_l52_live_parity.py` 放宽 `d_diff < 0.25` 而不是 `<= 1e-4`？（及隐藏 `15~19.5` 分漏票 bug）

1. **`pwl()` 两位小数截断 vs `np.interp` 未截断（`~0.0045` 分）**：
   - `l46_rules.py:279` 对 `pwl()` 统一 `np.round(..., 2)`；离线 `stage1_experiments.py:31` 与 `verify_l52_live_parity.py:86` 对旧版 `PB dist_ma20` 使用未舍入的 `np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])`。
   - 实证：`2024-10-30 300458`（`dist_ma20=0.060955`）在 `L5.1` 完全一致（`125.354858`, `diff=0.000000`），进入 `L5.2` 后产生精确差值 **`0.004529`**（`13.904531 - 13.90`）。
2. **`fine_sub_buw` 使用了实时更新的静态全表而非历史快照（`0.172414` 分）**：
   - `l46_rules.py:600-644`（`_load_stock_th_mat`）读取当前最新 `local_stock_theme_master.parquet` 与 `sw_2021_pit_clean.parquet`，其 `buwen_override`/`buwen_knowledge` 覆盖了历史截面。
   - 实证：`2021-06-21` 上 `300379`（`US`）、`300568`（`SG`）、`688005`（`PB`）在 `feat_d` 零差异情况下，`live_fine_sub` 均比离线 `sc_l48` 隐含值少 1 个子主题排名分位（`58` 个活跃子主题中的 `1/58 * 0.5 * 20 = 10/58 = 0.172414`），直接导致 `0.172414` 分差；`2026-01-28 300236` 为 `0.045057`，均恰好压在 `< 0.25` 阈值下。
3. **隐藏结构性大坑：`PB dma20` 替换顺序错位导致 `15.12` 与 `19.50` 分漏票**：
   - 离线 `stage1_experiments.py:35` 先在旧 `pb_dma20` 下判定 `sc_l48 >= 95.0` 并注入 `w4a_adj` 与 `l48_delta`，最后再做 `- old_pb + new_pb`。
   - 生产 `l46_rules.py:1231-1248, 1630-1643` 直接在 `_score_b1_arrays` 内把 `old_pb` 换成 `new_pb`（`dist_ma20 > 0.08` 归零），再拿降分后的 `sc` 去过 `sc >= 95.0` 门槛，导致 `w4a_adj` 与 `l48_delta` 全被跳过。
   - 实证：`2021-06-25 300077 国民技术`（`83.515` vs `98.639`，差 **`15.1242`**）与 `2026-05-28 300903 科翔股份`（`89.730` vs `109.227`，差 **`19.4966`**）被实盘直接漏掉，离线双双入选 Top-1。

### 2. 为什么 `verify_l53_live_parity.py` 掩盖了所有严重分差？

- **盲区 1（行 75）**：仅校验增量差 `abs((lp53[c] - lp52[c]) - (off_sc53h - off_sc52)) < 1e-4`。任何同时作用于 `L5.2` 与 `L5.3` 的漂移（`pol_crack_5d` `+4.0..+9.0` 分、`fine_sub_buw`、`PB` 门槛漏票、`t2_dual_t4`、`b6` 失活）在 `lp53 - lp52` 中**完全抵消**。
- **盲区 2（行 58-59）**：`overlay_pq=None` 触发 `FUTURE_PIT_BLOCKED` 退回 `BASE`，未做真正的 `ZSXQ-B6` 核对；且 `apply_t1_open_filter=False`，未测次日 `09:25` A1c 排序与缺口过滤后置逻辑。
- **盲区 3（行 47, 67-78）**：仅抽 `9` 天（截至 `2026-12-02`，漏掉 `2025-09-05` 及 `2026-12-03..12-14`），只比 Top-1 代码是否相等，不校验 `set(lp53) == set(off_all)`、绝对总分 `abs(lp53 - off53h)`、TopN 排序与单因子向量（例如 `2026-11-27 300418` 实盘少 `3.50` 分、`301200` `miss_streak` 错为 `1` vs `0` 全部被 Top-1 一致掩盖）。

### 3. `l53_track_guard.py`、`v3_daily_pipeline.py`、`live_auction_scan.py` 实盘真漏洞

1. **P0：`l53_track_guard.py:24-33, 63` 未过滤 `stock_ml_rank == 1` 且未去重，随机抓到副主线 `miss_streak`**：
   - `stock_wave_elo_pit_5y.parquet` 对同一 `(as_of_date, code6)` 存多条主线记录；离线 `04_wave_elo_strategy_backtest.py:553-555` 严格过滤 `stock_ml_rank == 1` 并按 `snapshot_type` 排序去重；生产 `l53_track_guard.py:24` 连 `stock_ml_rank` 列都没读，`_lookup_elo` (`L63`) 的 `bisect_right` 永远取文件顺序最后一条。
   - **实盘灾难实证**：`2025-09-05 300757 罗博特科` 主线 `rank=1` 为 `miss_streak=2`（`elo=1107.86`，应触发 `L5.3` 全天否决空仓），生产却读到副主线 `miss_streak=0` 放行；`2026-11-30 002851 麦格米特` 反被读成 **`miss_streak=6`**（主线实为 `0`）；`2026-11-25 002603 以岭药业` 错读为 `10`（实为 `1`）；`2026-12-02 688028 沃尔德` 错读为 `3`（实为 `0`）；`2026-12-14` `latest_eod_candidates.csv` 中 `002850`（`3`）、`600160`（`5`）、`600732`（`3`）同理存在串行读取风险。
2. **P0：`v3_daily_pipeline.py:823, 841` 与 `l46_rules.py:966-984` 的 `ZSXQ-B6` 覆盖表未来时间戳崩溃**：
   - `v3_daily_pipeline.py:823` 调用 `score_l46_date` 未传 `overlay_pq`，`l46_rules.py:966` 读取单快照 `zsxq_pit_theme_overlay.parquet`。在 `2026-12-14` 早盘重刷 `as_of=2026-12-11`（git commit `ca04c0731`）时，文件已被写成 `ov_asof=2026-12-14 > 2026-12-11`，触发 `FUTURE_PIT_BLOCKED` 并静默退回 `BASE`，而 `v3_daily_pipeline.py:841` 强写 `"critical": False`，使 `critical_feed_errors` 仍为空列表 `[]`。
3. **P0：EOD 先做 `L5.3` 否决、次日 `09:25` 跳空剔除后不重算 `L5.3`（Order-of-Operations 倒置）**：
   - 离线 `04_l60_synthesizer.py` 先按 `buyable_t1o == 1`、`gap in [-2.0, +4.5]` 与 A1c `tier` 选出可买池 `orig_top1` 再执行 `nonpol_miss2_veto`；生产在 EOD (`l46_rules.py:1793`, `l53_track_guard.py:109`) 按未加 A1c `tier` 的 `-score` 对全池做 `nonpol_miss2_veto`，次日 `live_auction_scan.py:426-432, 512` 重算 A1c 并踢出高开/涨停票后，**从未重新执行 `L5.3` 否决检查**。
   - **实证**：`2025-09-05` `688559 海目星`（`111.67`, `miss=0`）EOD 排在 `300757 罗博特科`（`111.56`, `miss=2`）之前；次日 `09:25` `688559` 高开 `+5.20%` 超甜区被跳过，实盘顺延买入 `300757`，而离线当天已因 `300757` 成为可买 Top-1 触发 `L5.3` 整日空仓。
4. **P0：`live_auction_scan.py:251-269` 缺少 `Decimal ROUND_HALF_UP` 精确涨跌停校验与 `open_px` 回退风险**：
   - `L252` `px = open_px if open_px > 0 else cur_px` 在停牌/无集合竞价成交时可能误用昨收或现价；`L258` 使用粗略百分比 `lim = 19.5 if is_20cm(code) else 9.8` 而非 `Decimal(str(base)) * Decimal('1.10'/'1.20')` 的 `ROUND_HALF_UP` 精确涨停价；卖出分支（`L479-493`）也未校验精确跌停封死。
5. **P0：`pol_crack_5d` 与 `t2_dual_t4` 上游特征表漂移（`+4.0..+9.0` 分级联失真）**：
   - `l50_master_panel` 与 `l50_sanity_20261208` 冻结时保存 `pol_crack_5d = 3.0`，而当前 `master_events_v2_latest.parquet` 在 `2026-11-30..2026-12-08` 仅算出 `pol_crack_5d = 1.0`（`l41_live_engine.py` 与 `_w8_policy_us_lib.py` 今日重算同为 `1.0`），导致 `POL` 少扣 `4.0` 分。在 `2026-12-01 002008` 上，`+4.0` 分把 `90.59` 推过 `92.0` 共振门槛再解锁 `+3.0` 分并过 `95.0` 解锁 `l50 +2.0` 分，形成 **`+9.00` 分级联虚高**；在 `2026-12-02` 导致实盘产出 `14` 只 `POL` 而离线为 `0` 只；同时 `2026-12-08` 实盘 `300855 图南股份` `t2_dual_t4 = 35.60` vs `l50_sanity` `19.23`（`+16.37`），`688795 摩尔线程` `30.58` vs `27.08`。
6. **P1：`l53_track_guard.py:69` 切换 `ML_LIVE_PQ` 无时效门禁**：`target_date >= "2026-12-14"` 无条件信任 `all_a_mainline_live_master.parquet`，未校其 `live_as_of_date == target_date`。
---

## 三、受影响样本日与代表标的清单（全部来自 `w0_parity_diff_table.csv`）

| 日期 | 偏差类型 | Live EOD / T1O Top1 | 离线 Buy Top1 | 最大分差 | 物理根因 |
|---|---|---|---|---:|---|
| `2021-06-21` | `0.1724` 分差 | `688005` / `688005` | `688005` | `0.172414` | `fine_sub_buw` 使用最新 `local_stock_theme_master` 造成 1 个子主题排名偏差（`10/58`） |
| `2021-06-25` | **漏票** (`set_eq=False`) | `CASH` / `CASH` | `300077 国民技术` | `15.124226` | `l46_rules` 先按 `new_pb=0` 降分再过 `95.0` 门，跳过 `w4a` 与 `l48` 加分 |
| `2024-10-30` | `pwl` 舍入差 | `300458` / `300458` | `300458` | `0.004529` | `l46_rules:279` `pwl` 舍入 2 位小数 vs `stage1_experiments:31` 未舍入 `np.interp` |
| `2025-04-11` | `T1O Top1` 不一致 | `300433` / `300433` | `300432 富临精工` | `0.000000` | `2025-04-11` `300433` `t1_gap=+7.04%` 超 `+4.5%` 甜区，`live_t1o` 含 `apply_t1_open_filter` 未过滤 `gap`（由 `09:25` 跳过） |
| `2025-09-05` | **P0 Veto 失灵** | `688559` / `688559` | `CASH`（全天否决） | `0.001239` | `l53_track_guard` 抓错 `300757` 副主线 `miss=0`（主线实为 `2`）；且 `688559` 次日 `+5.20%` 跳过后 `09:25` 不重算 `L5.3` |
| `2026-05-28` | **漏票+错换** (`set_eq=False`) | `688766` / `688766` | `300903 科翔股份` | `19.496610` | `300903` 因 `PB dma20` 先降分漏掉（`89.73` vs `109.23`）；`688766` `sv30=52`/`bt60=0.145` 仅 live 有值 |
| `2026-11-27` | 局部得分+`miss` 错配 | `300037` / `300037` | `300037` | `3.500003` | `300418` `sc_l48` 历史快照差 `3.50` 分；`301200` `miss_streak` 错读 `1` vs `0` |
| `2026-11-30` | **`POL` 虚高+多选 `11` 票** | `688498` / `688498` | `688498` | `13.029999` | `pol_crack_5d=1.0` vs `3.0`（`+4.0` 分）+ `Future PIT` 阻断 `B6`（`688783` `+13.03`）；`002851` `miss` 错读 `6` vs `0` |
| `2026-12-01` | **全军虚选** (`2` vs `0`) | `300568` / `300568` | `CASH` | `9.000000` | `002008` 因 `pol_crack_5d` `+4.0` 连锁冲破 `92/95`（`90.59 -> 99.59`）；`300568` `miss` 错读 `2` vs `1` |
| `2026-12-02` | **全军虚选** (`14` vs `0`) | `688200` / `688200` | `CASH` | `0.000000` | `live POL` 全过线 `14` 只而离线全为 `NONE`（`pol_crack_5d` 与历史 `sc_l48` 差异）；`688028` `miss` `3` vs `0` |
| `2026-12-08` | **虚选+`t4` 漂移** (`2` vs `0`) | `688795` / `688795` | `CASH` | `3.999997` | `300855` `pol_crack_5d` `+4.0` 分且 `t2_dual_t4` 为 `35.60` vs `19.23`；`688795` 实盘过线而离线无入选 |

---

## 四、全量静默吞错与 `fillna` 审计汇总（详见 `w0_silent_faults_audit.json`）

| 生产脚本 | 总条数 | `P0_FATAL_SILENT_CORRUPTION` | `P1_RISK_DRIFT` | `P2_SAFE_OPTIONAL` | 核心 P0 风险点 |
|---|---:|---:|---:|---:|---|
| `l41_live_engine.py` | 88 | **4** | 26 | 58 | `_load_c300_series` L192 吞错 `ffill`；L228 吞 `LIVE_EVENTS_JSON`；L1250-1251 `policy_events`/`us_chains` 强写 `critical=False` |
| `l46_rules.py` | 84 | **7** | 15 | 62 | L242/L267 `_query_zsxq_l47_day` 吞错放行；L969/972/977/982 `ZSXQ-B6` 缺失/坏表/未来PIT全静默放行；L1472 `cninfo` `critical=False` |
| `l48_attention_rules.py` | 32 | **6** | 12 | 14 | L80 `zsxq_clean STALE_DISABLED` 标 `critical=False`；L290 `hn` 滞后；L320/341/377/401 `sv`/`bt` 吞错与缺表均归零且不阻断 |
| `l53_track_guard.py` | 18 | **4** | 9 | 5 | L24 未滤 `stock_ml_rank==1` 且未去重；L69 `ML_LIVE_PQ` 无日期校验；L98 `elo_lag>3` 仅告警不阻断；L109 EOD 排序先于 A1c/gap |
| `v3_daily_pipeline.py` | 53 | **4** | 11 | 38 | L790/L819/L839/L841 把 `attention_pit_sync`、`l53_track_guard`、`zsxq_b6_overlay` 全强制写死 `critical=False` |
| `live_auction_scan.py` | 26 | **2** | 9 | 15 | L50 腾讯行情分片失败静默 `continue`；L252-269 用 `open_px->cur_px` 且缺 `Decimal ROUND_HALF_UP` 涨跌停价，缺 `09:25` 后置 `L5.3` 重检 |
| `v3_data_feed.py` | 116 | **3** | 40 | 73 | L618/L719 `us_baskets`/`us_chains_s4` 超 7 天 `WARN_STALE` 仍 `critical=False`；L727 `policy_events ERROR_MISSING` 仍 `critical=False` |
| `v34_stage2b_feed.py` | 14 | 0 | 1 | 13 | L337-342/463-469 已实现 `critical=True`；仅 L503 `_fetch_yf_cli_history` 静默返回 `[]` |
| `v3_zsxq_shadow.py` | 19 | 0 | 0 | 19 | `zero_weight=True` 影子模块，断线跳过安全 |
| `mainline_news_helper.py` | 4 | 0 | 2 | 2 | 仅展示标签，滞后风险已标注 |
| **合计** | **454** | **30** | **125** | **299** | **所有 30 个 P0 必须在生产链路全部改为 Fail-Closed** |

---

## 五、精确补丁清单与零漏算门禁（`RED_SCAN_FAULT`）设计规格

1. **补丁 1（`l53_track_guard.py:24-33, 67-70`）**：
   - 读取 `stock_wave_elo_pit_5y.parquet` 必须带 `columns=[..., "stock_ml_rank", "snapshot_type"]`，过滤 `stock_ml_rank == 1`，按 `["code6", "d", "snapshot_type"]` 排序并 `drop_duplicates(["code6", "d"], keep="last")`。
   - `_lookup_ml` 切换 `ML_LIVE_PQ` 前先核对 `ML_LIVE_PQ` 的 `live_as_of_date == target_date`，否则降级 `ML_PIT_PQ` 并标 `critical=True`。
2. **补丁 2（`l46_rules.py:1231-1248, 1630-1643, 1775`）**：
   - 将 `PB dma20` 替换拆回与离线一致的两阶段，或对齐 `L5_CORE_CLEAN` 统一顺序；统一 `pwl` 与 `np.interp` 精度为 `4` 位或统一 `2` 位。
3. **补丁 3（`l46_rules.py:966-985` + `v3_daily_pipeline.py:823, 841`）**：
   - 把 `zsxq_pit_theme_overlay.parquet` 改为按 `as_of_date` 多日 PIT 历史追加存储并按 `as_of_date <= target_date` 取最新快照；若 `ov_asof > target_date` 或缺失/损坏且处于实盘模式，直接置 `critical=True` 并抛 `RED_SCAN_FAULT`。
4. **补丁 4（`live_auction_scan.py:251-277, 426-432, 479-493`）**：
   - `09:25` 对 `buys` 剔除涨停与超 `[-2.0%, +4.5%]` 甜区股票、并完成 A1c `tier` 排序后，**必须立即对剩余可买池的首位 `top1` 重新运行 `L5.3 nonpol_miss2_veto`**，命中即转整日 `CASH` 并拦截 `wide_0925_hits`。
   - 取消 `open_px -> cur_px` 回退，强制用 `Decimal(str(base)).quantize` + `ROUND_HALF_UP` 计算精确涨跌停价（`10%`/`20%`/ST `5%`），买卖两端均需检测涨跌停封死；`buys[0]` 缺少 `09:25` 行情时阻断顺延并触发 `RED_SCAN_FAULT` 告警。
5. **补丁 5（全链路 `RED_SCAN_FAULT` Fail-Closed 零漏算门禁）**：
   - 删除 `v3_daily_pipeline.py:819,832,839,841`、`l48_attention_rules.py:80,290,341,401`、`l46_rules.py:242,267,969-982,1472`、`l41_live_engine.py:1250-1251`、`v3_data_feed.py:618,719,727` 的全部假 `"critical": False`。
   - 凡 `critical_feed_errors` 非空（任一核心源缺失、解析异常、`FUTURE_PIT_BLOCKED`、滞后超阈值、`ELO_LAG > 3`、非 `POL` 候选 `miss_streak` 缺失），`run_eod` 必须立即把当日报告标为 `RED_SCAN_FAULT`、禁止产出任何 `pending_buys`/`pending_upgrades` 并向飞书发送红色故障告警。
6. **补丁 6（重造平价门禁 `verify_l53_live_parity.py`）**：
   - 将单日增量校验升级为全量门禁：① 校验 `abs(live_sc53 - off_sc53h) <= 1e-4`、② `set(live_passed) == set(off_passed)`、③ TopN 排序与 `T+1` `apply_t1_open_filter=True` 实盘可买 Top-1 一致、④ 单因子向量（`t2_dual_t4`, `pol_crack_5d`, `fine_sub_buw`, `wave_elo_miss_streak`, `mainline_core_tier`）逐一断言零漂移。

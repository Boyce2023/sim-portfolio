# InstBeta V4 共享排雷与双层全检基础设施总说明书

**总结论：两套可复用核心引擎已在专属目录 `shared_audit_engine` 封装封板，全部 7 条 PIT（点时点）数据卫生断言与 `2024年12月31日` 硬截断测试均以 `0.0` 误差通过；20 条排雷子规则经十年全市场及 `S1 V4` / `S2 DR40` 实盘交易单检定，锁定 `12` 条 `HARD_KILL` 硬否决白名单与 `8` 条 `SOFT_WARN` 提示项，通用双层审计引擎 `v4_universal_double_audit.py` 在 `S1 V4`（`8.31s` / `878.8 MB`）与 `S2 DR40`（`9.72s` / `1133.7 MB`）上全套端到端跑通。**

## 一、交付文件与运行资源约束实测

| 交付文件 | 定位与职责 | 最新实测耗时 | 单进程峰值 RSS |
| :--- | :--- | ---: | ---: |
| `pit_kill_switch_v4.py` | PIT（点时点）基本面与公告及拥挤度排雷引擎 | 建库 `26.52s`（全库）/ `19.56s`（截断） | `1534.9 MB` / `1381.0 MB` |
| `v4_universal_double_audit.py` | 单策略与三策略合龙通用六模块双层全检引擎 | `8.31s`（S1）/ `9.72s`（S2） | `878.8 MB` / `1133.7 MB` |
| `run_killswitch_10y_validation.py` | 十年全市场流动性池与实盘消融（ablation）校准脚本 | `58.1s` | `1766.7 MB` |
| `calibrated_rules_v4.json` | 实证自动锁定 `12` 条 `HARD_KILL` 与 `8` 条 `SOFT_WARN` 配置 | 自动生成 | 不适用 |
| `trunc_20241231_proof_killswitch.json` | `39,752` 对样本 `2024年12月31日` 截断一致性证明 | `max_abs_diff == 0.0` | `PASS` |
| `kill_switch_10y_validation.md` / `.json` | 20 条排雷规则 IS / OOS（样本外）/ 密集期与组合消融实证报告 | 已落盘 | 已核验 |
| `smoke_audit_s1_v4.md` / `.json` | `S1 V4`（`DUAL_RAIL_25_75_V4_FINAL`，59 笔）端到端全检报告 | 已落盘 | `878.8 MB` |
| `smoke_audit_s2_dr40.md` / `.json` | `S2 DR40`（`S2_DR40_SHDA_x_BSTB`，273 笔）端到端全检报告 | 已落盘 | `1133.7 MB` |

• 全线脚本严守 `OMP_NUM_THREADS=1` 与 `OPENBLAS_NUM_THREADS=1`，禁用 `akshare` 与 `yfinance`，所有 SQLite 一律 `?mode=ro` 只读打开，峰值 RSS 全部低于 `1.8 GB`（`1800 MB`）红线。

## 二、标准 Python 调用接口与命令行用法

### 1. 排雷引擎 `pit_kill_switch_v4.py` 接口

• **回测建库接口**：`build_pit_kill_switch_cache(cache_dir=None, as_of_cutoff_date=None, force_rebuild=False)`，生成内存映射轻量缓存（默认全库 `_cache_killswitch`，支持传入截断日期做物理隔离盲测）。
• **回测批量判定接口**：`get_kill_switch_flags(trade_dates, codes, mode="full_pit", cache_dir=None, as_of_cutoff_date=None, hard_kill_rules=None, notice_lookback_days=180)`。其中 `mode="fundamental_only"` 跑十年连续基本面与结构层，`mode="full_pit"` 叠加公告治理与供给层。
• **每日 09:25 实盘入口**：`evaluate_live_candidates(as_of_dt_cst, codes, notice_lookback_days=180, mode="full_pit", live_db_refresh=True)`，实时以 `?mode=ro` 刷新 `cninfo`（严格执行 `< 09:20` 可用时刻）与雪球帖子，返回逐票 `HARD_KILL` / `SOFT_WARN` / `CLEAN` 裁决及证据摘要。

### 2. 双层全检引擎 `v4_universal_double_audit.py` 接口

• **Python 入口**：`run_double_audit(trades_df, config_id="", daily_nav_df=None, param_grid_df=None, valve_ablation_navs=None, wf_spec=None, trunc_proof_json=None, base_bps=30, strategy_scope="auto", run_kill_switch_check=True, out_json=None, out_md=None)`。
• **通用滚动盲测框架**：`run_walk_forward_audit(years, fit_fn, eval_fn, fixed_is_nav_df=None, context=None)`，强制每步训练截断至 `(Y 减 1)年12月31日`，盲测下一年 `Y` 并拼接连续盲测净值。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 /opt/homebrew/bin/python3.13 \
  v4_universal_double_audit.py \
  --trades-csv <trades.csv> --config-id <CONFIG_ID> \
  --param-grid <grid.csv_or_json> --trunc-json <trunc.json> \
  --run-wf-demo --out-json audit.json --out-md audit.md
```

## 三、7 条底层 PIT（点时点）卫生断言与 75 倍公告断层审计

• **行情前复权铁律**：`a_daily` 与 `bj_daily` 验证 `close / qfq_factor == adj_close` 最大误差为 `0.0`，`a_delisted_daily` 的 `qfq_factor != 1.0` 行数为 `0`（审计端对 `qfq_factor == 1.0` 的退市股对齐 `W2B_RAW/qfq_factor.npy` 还原拆股）。
• **三表与重述铁律**：`a_three_statements_pit_2015_2026` 保留 `is_restated == 1` 共 `209,860` 行（占比约 87.3%），严格在同财年且 `NOTICE_DATE <= T` 下差分出真单季 `_q` 与 `TTM`。
• **业绩预告去重铁律**：`a_earnings_preannounce_pit_2015_2026` 先过滤 `PREDICT_FINANCE == '归属于上市公司股东的净利润'`，从 `151,500` 行精准收缩至 `74,954` 行。
• **公告时间窗修复与 75 倍密度断层**：重算 `cninfo_notices_5y_pit.db`（`1,026,474` 行）后，直接拦截并后移 `9,291` 行 `>= 09:20` 错标当日可用的盘后及盘中公告（`trade_date_avail` 累计重算变更 `56,676` 行）。同时审计显示 `cninfo` 年度覆盖存在 `75 倍断层`（2021 年 `52,830` 条，2022 至 2024 年仅 `11,751` / `9,036` / `8,296` 条，2025 年跃升至 `619,690` 条，2026 年至 11月27日 达 `323,774` 条）；因此引擎物理拆分基本面十年连续层与 2025 年起密集公告层。

## 四、Wave 9 排雷规则吸收与十年实证定级（留存 12 硬否决 / 降级 8 提示）

引擎完整整合 Wave 9 `KS_01` 至 `KS_15`（含精确行业豁免）及 4 条结构化基础卫生检查共 `20` 条子规则。在 `2016至2026` 全市场 `amt20 >= 2亿`（`483,688` 条样本，IS `2016至2023` 与 OOS（样本外）`2024至2026` 拆开）检验下：

• **实证锁定 12 条 `HARD_KILL` 白名单**：`KS_00_IS_ST_PIT`（ST 硬红线）、`KS_00_AUDIT_NON_STD`（非标审计，60d 超额 `负6.25%` / 跌25% Lift `1.693x` / 误杀 `0.65%`）、`KS_00_PREANN_NR_TEXT`（非经文字虚增，60d 超额 `负1.82%` / 误杀 `0.67%`）、`KS_01_SEVERE`（深度毛利悬崖环比跌8pp且同比跌5pp，60d 超额 `负2.17%` / Lift `1.206x` / 误杀 `2.82%`）、`KS_03`（死库存暴增+失血，60d Lift `1.311x` / 误杀 `1.40%`）、`KS_04`（连续两季+TTM现金流出血，Lift `1.283x` / 误杀 `3.35%`）、`KS_05`（预收驱动型行业合同负债塌方，60d 超额 `负3.18%` / Lift `1.212x` / 误杀 `1.88%`）、`KS_06`（非经常性损益虚增且公用交运高现金流豁免，60d 超额 `负1.44%` / 误杀 `2.46%`）、`KS_08`（高负债现金枯竭且金融公用基建豁免，60d 超额 `负3.74%` / 跌25% Lift `1.563x` / 误杀 `1.31%`）、`KS_11`（立案/警示函/退市风险及走弱非融资问询，2025+ 跌25% Lift `1.196x` / 误杀 `4.41%`）、`KS_12`（低流通小于 25% 巨额解禁或上市周年悬崖，60d 超额 `负6.59%` / 跌25% Lift `2.089x` / 误杀 `0.22%`）、`KS_15`（Top50 公募抱团减仓或涨停散户雪球毒药，60d 超额 `负11.63%` / 跌25% Lift **`3.415x`** / 误杀 **`0.10%`**）。
• **实证自动降级 8 条 `SOFT_WARN` 项**：`KS_00_PREANN_LOSS_CUT`（真牛股误杀 `5.22% > 4.5%`）、`KS_01`（毛利跌6pp阈值误杀 `4.62% > 4.5%`）、`KS_02`（加入 `ret120 >= 0` 豁免后全市场非ST样本暴跌 Lift `1.025x / 0.85x` 增量不足）、`KS_07`（常规计提减值公告导致误杀 `4.54% > 4.5%`）、`KS_09`（高管辞职集群密集期 Lift `0.988x / 1.044x`）、`KS_10`（实控人减持窗口误杀 `4.76% > 4.5%`）、`KS_13`（终止重组/质押密集期超额 `+0.99%` 增量不足）、`KS_14`（周期高增长低PE阈值 Lift `0.901x` 仅作警示）。
• **实盘组合层消融增益**：加载锁定白名单后，`S1 V4`（`59` 笔中拦掉 `5` 笔，被拦均收益 `负3.21%` 对比干净 `17.68%`）十年总收益由 `+1758.5%` 升至 **`+1982.7%`**（OOS（样本外）24至26 由 `+384.3%` 升至 **`+461.4%`**），最大回撤由 `负35.9%` 大幅收敛至 **`负25.7%`**，Calmar（卡尔玛）由 `0.86` 跃升至 **`1.25`**；`S2 DR40`（`273` 笔中拦掉 `6` 笔，被拦均收益 `负3.46%` 对比干净 `+5.35%`）十年总收益由 `+2658.0%` 升至 **`+2935.3%`**，胜率由 `60.4%` 升至 **`61.0%`**，Calmar（卡尔玛）由 `1.11` 升至 **`1.15`**。

## 五、通用双层全检与 `S1 V4` / `S2 DR40` 端到端冒烟结论

• **完整覆盖六大强制模块**：跨年代六大主线与 TMT 集中度护栏（内嵌 Wave 9 0至100 分健康门禁）、财报验证期/真空期与 Wave 9 四季分布（含 4月断头台核验）、可插拔严格因果滚动 Walk Forward 框架（含内置示范测试）、参数正负20%高原稳定性（兼容成分股腿锚点留存核算）、四大熊市区段与 V2 冷却阀反事实消融（ablation）、D15 四必核与 K 线开盘/`amt20`/`auction.db` 集合竞价/`80bps` 压力/`ex_top2`/`2024年12月31日` 截断门禁。
• **`S1 V4` 冒烟体检**：模块 `(a)`（活跃 `5/6` 年代，TMT `49.2%`）、`(b)`（4/8/10月 18 笔胜率 `88.9%`，持仓净超额 `+113.2%`）、`(d)`（高原 `19/19` 100% 通过，中位留存 `97.5%`）、`(e)`（2022熊市 `+109.6%` 超额，2023H2至2024H1 `+88.5%` 超额）、`(f)`（80bps 留存 `88.9%`，`ex_top2 +711.0%`，`2024截断 PASS`）全部 **`PASS`**；因作为 20cm 超跌反转策略，其 Wave 9 0至100 趋势健康门禁中位分 `48.0`。
• **`S2 DR40` 冒烟体检**：模块 `(a)`（活跃 **`6/6` 全时代**，TMT 仅 `24.2%`，SW2 HHI `0.026`；Wave 9 健康门禁中位分 **`79.0`**，`>=65` 占 `80.2%`，`<45` 仅 8 笔且均亏 `负3.31%`）、`(b)`（4/8/10月持仓净超额 `+101.2%`）、`(d)`（`19/24` 79.2% 通过）、`(e)`（四大熊市全部跑赢沪深300）、`(f)`（10Y `+2658.0%`，`OOS +101.2%` 超额 `+82.8%`，80bps 留存 `71.4%`，`ex_top2 +1067.8%`，`2024截断 PASS`）全部 **`PASS`**。两项测试中唯一 `WARN` 均来自内置 `run_builtin_wf_demo` 基准择时示范回调（实际合龙或单策略接入策略自身 `fit_fn` 与 `eval_fn` 即可得出策略自身滚动盲测结论）。

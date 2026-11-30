# A股 Beta 投资交接包（2026/11/28 23:20 打包）

> 给接手模型：请按下面顺序从头读完再动手。Buwen 原话优先级最高，其次是方案 V1，再次是本包里的总结。

## 阅读顺序
1. `ASTOCK_BETA_PLAN_V1.md`：唯一需求规格（Buwen 拍板版）。
2. `handoff/01_BUWEN_VERBATIM_48H.md`：Buwen 两天原话 182 条，逐字。
3. `handoff/02_CORE_INTENTS_AND_DECISIONS.md`：核心意图、拍板结论、配合问题复盘。
4. `handoff/03_LESSONS_LEDGER.md`：已证实有效 5 条与失败 9 条，附证据路径。
5. `handoff/05_V1_SCORECARDS_RESULTS.md`：三张 V1 浅版打分卡结果、共同病根、下一步优先级。
6. 三张卡各自的 `scorecard.md` 与 `WORKLOG.md`：
   1. `s1_policy_card/`（策略 1 政策底暴涨）
   2. `s2_rotation_card/`（策略 2 细分轮动）
   3. `s3_maintrend_card/`（策略 3 主升浪）
7. `common/README.md` 与 `common/WORKLOG.md`：龙头日历、`trade_metrics.py`、`recall_eval.py`、政策大模型文件位置。
8. `handoff/04_ASSET_INDEX.md`：硬盘素材索引（含禁用的财务缓存清单）。

## 不可违反的红线
1. 零财务、零估值、零现金牛、零低波（AGENTS.md D8 只适用美股）。
2. 打分制：底分、离散加减分、绝对门槛、一票否决、专属卖点树。禁止连续标准分黑盒。
3. 单仓满仓。不设机械紧止损。只展示近 5 年。
4. 调参 2020 至 2024，盲测 2025 至 2026，通过后用 2020 至 2026 重调定版。
5. 零未来函数：2024/12/31 截断重跑 `max_abs_diff == 0.0`。也不要拿事后已知赢家拟合规则。
6. 与 V22.0 游资账物理隔离。

## 配合纪律
1. 只交过门禁的成品，中途进度一句话。
2. Buwen 的新想法进待测清单，下一版统一合并，不插进正在跑的任务。
3. 结论被新数据推翻时第一句直说。

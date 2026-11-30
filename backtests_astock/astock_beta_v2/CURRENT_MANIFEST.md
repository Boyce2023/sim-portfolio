> **已于 2026/11/29 升级封板为 `V3.0 长线策略`，现行唯一真源见 `sim-portfolio/backtests_astock/v3_long_term_strategy/CURRENT_MANIFEST.md`。**

# A 股 Beta 策略领地唯一真源清单（CURRENT_MANIFEST · 2026-11-29）

* **正式定名与定位**：**政策（S1）/ 轮动（S2）/ 主升浪（S3）**，参考 V22.0 游资策略结构并行运行、物理隔离。
* **唯一评估北极星**：只看买点**真龙命中率（60 日最高涨幅 >= 40% 且含 2 倍爆量）**、**40 日 >= 20% 达标率**、**单笔最大涨幅（中位数/均值/明细）**与**充足笔数**（卖点由 Buwen 主观把关，不以机械闭环复利或回撤否决高真龙买点）。
* **四级红线**：零财务、零估值、零现金牛、零低波、零涨幅上限、剔除北交所、2021 至 2026 窗口（2021 至 2024 锁参，2025 至 2026 零偷看盲测，2024-12-31 零截断差）。
* **当前唯一现行代码与报告**：
  * 政策：`astock_beta_v2/s1_policy_card_v21/`（下一步结合政策大模型极简 2 条离散或强正则线性打分升级）
  * 轮动：`astock_beta_v2/s2_rotation_card_v21/`
  * 主升浪：`astock_beta_v2/s3_maintrend_card_v21/`
  * 合并与交叉验证：`astock_beta_v2/grand_portfolio_v2/`、`astock_beta_v2/cross_strategy_polarity_matrix/`
  * 宽基指数专项：`astock_beta_v2/index_inclusion_study/`
* **已证伪归档清单（不再复测）**：开盘啦新概念首次纳入（见光死）、纳入科创50（40 日 -6.08%，真龙率 0%）、北交所 30cm、R11 反突破扣分、无条件公募重罚 -24、少样本非线性树/多项式拟合（过拟合落差 -1.08）。
* **旧版归档位置**：`sim-portfolio/backtests_astock/_archive/20261129_beta_legacy_impressions/`（底层共享缓存暂留原地供现行脚本读取，不作为策略结论引用）。

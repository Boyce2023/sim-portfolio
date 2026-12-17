# W3 买点实操滑点、+1.5% 预埋重验与逆向选择 / 急换仓双边账报告

**总结论**：现行 **`09:26` 预埋 `+1.5%` 叠 `09:30:03` 保险 B 上限 `+3.5%` 仍是全 S6.1 `OPEN_DIRECT` 直买策略的最优均衡解，不可把预埋降档到 `+0.0%` 或 `+0.5%`，也不必拉高到 `+1.8%`**。在 S6.1 纯正 1m 样本（`N=114`，含 `38.6 bps` 盘口点差）上，挂低到 `+0.0% / +0.5%` 虽把成交滑点压低至 `-19.0 / +15.9 bps`，但会漏掉 `11.4% / 8.8%` 的高收益强股（漏单均值 **`+9.93% / +11.36%`**，100% 为正收益，逆向选择差高达 `-2.34% / -4.21%`），把全信号期望收益拉低至 `+6.72% / +6.52%`；现行 `+1.5%` + 保险 B `+3.5%` 成交率 **`100.0%`**，滑点 `+69.1 bps`，全信号期望收益达到最高的 **`+6.93%`**（且比不预埋等到 `09:30:03` 再下单的 `+6.89%` 少付 `4.2 bps` 滑点）。若把预埋拉到 `+1.8%`，`09:30:00` 触发 2% 笼子 `57` 废单率（保险 A）会从 `7.02%` 跳升到 **`10.53%`**（实盘单仓样本更从 `5.21%` 跳到 `8.33%`）。分策略看，**`20cm 深水 L4`（`+1.0%` 即 100% 成交，+3.5% 追单多余）可收紧追价上限至 `+2.0%`，而 `s_5ban`（独立五板）、`s_high`、`s_4to5`、`s_fangong` 必须保留 `+3.5%` 保险 B**。急换仓双边总账证明：老仓开盘卖单最多只能等 **`3 秒`（`09:30:03` 挂 `bid2` + `BUY_SWAP_INCREMENTAL=True` 边卖边买，双边净赚 `+3.1 至 +5.7 bps`；硬红线不超 `6 秒`）**；一旦卖单拖到 `9 至 15 秒` 以上或关闭边卖边买，新买单涨停封死与踏空损失（1m 口径 `60s` 达 **`-169 bps`**，约 `2.8 bps/秒`）会彻底吞噬卖单省下的滑点，双边净亏 `-15.2 至 -119.1 bps`。

---

## 一、对 12 月 2 日两份既有研究的审计结论

核查 [qmt_1y_microstructure_audit_20261202](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/qmt_1y_microstructure_audit_20261202/report.md) 与 [open_miss_pullback_audit_20261202](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/open_miss_pullback_audit_20261202/report.md) 的脚本与报告，详见 [t1_sample_bias_comparison.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t1_sample_bias_comparison.csv) 与 [t1_repro_and_gaps_1m.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t1_repro_and_gaps_1m.csv)，查出以下 4 项实质缺陷：

1. **样本结构严重过时与遗漏 S6.1 核心策略**：12 月 2 日研究的 `CANON_0925_IDS`（1 年 1m `N=87`）仍包含已在 S6.1 彻底退役的 `超跌撬板 s_pry`，且将 `独立五板` 历史全市场样本（`G3_Base_All` 5 年 255 笔）混入分析；同时**完全漏算 S6.1 五大新主力和新暂态策略**：`s_20cm_l2_inst`（5 年 143 笔 / 近 1 年 64 笔，占 S6.1 V3 权重第一，在旧 `qmt_1y_1m_bars` 仅覆盖 3 笔）、`s_20cm_l1_lowopen`（5 年 54 笔 / 近 1 年 21 笔）、`s_abn12 控异动`（5 年 79 笔 / `>=1.3T` 50 笔）、`s_duli_20cm`（2026-07+ 10 笔）、`s_duli_kayidong`（2026-10+ 3 笔）与 `s_duli_4b`（2026-10+ 6 笔）。
2. **缺失预埋溢价阶梯与逆向选择检验**：`prop_cde.py` 的 `sim_prop_c_m1` 硬编码只测了 `+1.5%` 预埋，从未测算 `+0.0%`、`+0.5%`、`+1.0%`、`+1.8%` 的成交率、踏空均值与逆向选择价差；`open_miss_pullback_audit` 场景 B 也只看 `09:35` 后回踩，未做 `09:26` 预埋梯度的买到 vs 漏单对比。
3. **2% 价格笼子与撤单解冻延迟处理偏乐观**：`prop_cde.py` 在 1m 模拟中把 `09:30:03` 保险 B 简算成当分钟 `(ask_o1 + c1)/2` 直接成交，忽略了发单后 `>=3 秒` 撤单解冻延迟以及追单后的 2% 笼子上限；在 22 股日 3s Tick 模拟中只校验 `ask1` 价格，完全忽略了 `askv1` 挂单厚度（当时档案缺 `ask2..ask5`）。`open_miss_pullback_audit` 场景 B 测 `+25%` 追价上限时也未扣 2% 笼子及 `3to4` / `4to5` 涨停排不进的限制。
4. **用旧 87 笔样本补跑完整阶梯的修正结果**：在旧样本 `N=87`（含 `38.6 bps` 点差）补跑完整阶梯后，可见 `pre_0.0` 虽成交滑点 `-18.2 bps`，但漏单 8 笔均值 `+10.53%`（已买均值 `+7.56%`，逆向选择 `-2.98%`），期望收益仅 `+6.86%`；`pre_1.8` 保险 A 笼子废单率从 `+1.5%` 的 `5.75%` 飙升至 **`9.20%`**。

---

## 二、重测 `OPEN_DIRECT` 预埋阶梯、实盘五档扫单与逆向选择（100% 纯 S6.1 样本）

严格隔离 S6.1 实盘策略买点（4 条独立暂态策略严守适用期：`s_5ban` / `s_duli_20cm` 仅测 `2026-07+`，`s_duli_kayidong` / `s_duli_4b` 仅测 `2026-10+`，绝不跑 5 年与无关杂股）。全部 3s 盘口均以 `1 手 = 100 股` 严格撮合五档深度（按实盘 23.4 万与 50 万两档资金）。

### 2.1 高频 1 分钟线全 S6.1 样本阶梯（`S61_pool_1m_OD`，`N=114`，含 `38.6 bps` 实盘点差）

来源：[t2_open_direct_1m_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_1m_ladder.csv)。

| 挂单策略 | 成交率 | 保险 A (笼子废单) | 保险 B 触发 | 平均滑点 (bps) | 买到票均值 | 漏单票均值 | 逆向选择差 (买减漏) | 全信号期望净收益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pre_0.0` 无追 | 88.60% (101/114) | 0.00% | 0.00% | -19.0 | +7.59% | **+9.93%** | -2.34% | +6.72% |
| `pre_0.5` 无追 | 91.23% (104/114) | 2.63% | 0.00% | +15.9 | +7.15% | **+11.36%** | -4.21% | +6.52% |
| `pre_1.0` 无追 | 96.49% (110/114) | 6.14% | 0.00% | +41.1 | +7.07% | **+11.98%** | -4.91% | +6.82% |
| `pre_1.5` 无追 | 98.25% (112/114) | 7.02% | 0.00% | +55.6 | +6.94% | **+15.13%** | -8.19% | +6.82% |
| `pre_1.8` 无追 | 98.25% (112/114) | **10.53%** | 0.00% | +60.1 | +6.89% | **+15.13%** | -8.24% | +6.77% |
| `pre_1.5` + 保险 B `+2.0%` | 98.25% (112/114) | 7.02% | 10.53% | +55.8 | +6.94% | **+15.13%** | -8.19% | +6.82% |
| **`pre_1.5` + 保险 B `+3.5%` (现行)** | **100.00%** (114/114) | **7.02%** | 19.30% | **+69.1** | +6.93% | 无漏单 | 无漏单 | **+6.93%** |
| `pre_1.5` + 保险 B 不限 | 100.00% (114/114) | 7.02% | 19.30% | +72.2 | +6.90% | 无漏单 | 无漏单 | +6.90% |
| `pre_1.8` + 保险 B `+3.5%` | 100.00% (114/114) | **10.53%** | 13.16% | +67.9 | +6.94% | 无漏单 | 无漏单 | +6.94% |
| `09:30:03` 现买上限 `+2.0%` | 99.12% (113/114) | 0.00% | 0.00% | +59.1 | +6.94% | **+19.52%** | -12.58% | +6.87% |
| `09:30:03` 现买上限 `+3.5%` | 100.00% (114/114) | 0.00% | 0.00% | +73.3 | +6.89% | 无漏单 | 无漏单 | +6.89% |

**核心发现**：
1. **逆向选择铁证**：凡是把预埋降到 `+0.0%` 至 `+1.0%` 甚至只守 `+1.5%` 不开保险 B，漏掉的 2 到 13 笔标的均值高达 **`+9.93% 至 +15.13%`**（胜率 `92.3% 至 100.0%`），而买到的标的收益被严重拉低，导致期望净收益全部低于现行方案。
2. **为什么不选 `+1.8%`**：只要 `09:30:00` 开盘卖一稍微下探 `0.21%` 以上，`+1.8%` 就会撞破 `ask1 * 1.02` 笼子而被交易所拒单（触发 `57` 废单与 3 秒解冻延迟）。实测中 `+1.8%` 的保险 A 触发率在全池跃升至 **`10.53%`**（在 S6.1 实盘槽位 `N=96` 零点差检验中甚至高达 **`17.71%`**，是 `+1.5%` 的两倍以上）。`+1.5%` 留出 `0.5%` 向下缓冲，兼顾首秒防漏与最低废单。
3. **为什么保留 `09:26` 预埋而不等 `09:30:03` 实盘买**：不预埋等到 `09:30:03` 再追，哪怕开到 `+3.5%` 上限，也会多付 **`+4.2 bps`** 滑点（`+73.3` 对 `+69.1 bps`；在实盘槽位 `N=96` 零点差下更差 **`+14.1 bps`**），因为首秒开盘集合竞价余温中就能成交约八成不需追价的标的。

### 2.2 真实 3 秒五档盘口与 `ask1 / ask2 / ask5` 对比（`N=20` S6.1 实盘样本）

来源：[t2_open_direct_3s_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_3s_ladder.csv) 与 [t2_open_direct_3s_details.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_3s_details.csv)。

* **预埋阶梯与逆向选择（23.4 万体量，`N=20`）**：`pre_0.0` 成交率跌至 **`85.0%`**，漏掉 `688809`（`+19.17%`）与 `301052`（`+2.70%`），期望收益仅 **`+3.90%`**；`pre_0.5` 漏掉 2 笔，成交率 `90.0%`；`pre_1.0` 起达到 `100.0%` 成交，而现行 `pre_1.5 + InsB3.5` 滑点均值 `+36.9 bps`、期望收益 `+4.22%`（在纯 5 档 12 月 11 笔样本中滑点 `-9.0 bps`，因包含多只低开波动股）。
* **实盘 `09:30:03` 按 `ask1 / ask2 / ask5` 挂单差异**：在 `23.4 万` 资金体量下，按 `ask1` 或 `ask2` 挂单的一次性足额成交率仅 **`85.0%`**（5 档 12 月子集为 `90.91%`），而挂 `ask5`（受 2% 笼子与 `+3.5%` 上限约束）一次足额成交率提升到 **`90.0%`**（5 档子集 **`100.0%`**），且均滑点仅比 `ask1` 多 `1.7 bps`（`+38.5` 对 `+36.8 bps`）。实盘交割单对照：`2026-12-03 300287` 开盘 `4.44`，`+1.5%`（`+0.06` 托底）预埋在 `4.51`，`09:30:00` 实盘扫过 `ask1=4.50`（`9291` 手）与 `ask2=4.51`，与模拟器一致；`2026-12-11 000030` 开盘 `4.01`，`09:30:00` 直接封死 `4.08`（`+1.75%`），`pre_1.5` 限价 `4.07` 未成而触发 `09:30:25` 保险 B 成交在 `4.08`。

### 2.3 五年 5 分钟线大样本验真（常驻全池 `N=683` / 实盘槽位 `N=638`）

来源：[t2_open_direct_5m_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_5m_ladder.csv)。由于 5 分钟 K 线 `b1_open` 几乎恒等于 `daily_open`，必须避免“碰开盘即成交”假象：
* 当严格要求 `pre_0.0` 必须首 5m 破开盘或午后回踩开盘才成交时，全 5 年 `N=683`（OOS 2024+ `N=426`）成交率仅 **`85.80%`**（OOS **`82.63%`**），漏掉的 `97` 笔（OOS `74` 笔）一去不回头大牛股均值高达 **`+11.07%`**（OOS **`+11.43%`**，胜率 `86.49%`），逆向选择差 **`-6.74%`**，使期望收益从 `+4.88%`（OOS `+5.82%`）暴跌至 **`+3.72%`**（OOS `+4.25%`）。
* 进一步对首根 5m 不回头火箭统计：全池 `14.2%` 从未回踩 `<= +0.0%`（均收 `+11.07%`），`10.7%` 从未回踩 `<= +1.5%`（均收 **`+11.50%`**），`5.4%` 从未回踩 `<= +3.5%`（均收 **`+13.16%`**）。**死守低价挂单几乎必丢最肥的主升段。**

---

## 三、分策略买点拆解、`BREAKOUT` 与尾盘 `独立四板` 核查

来源：[t3_per_strategy_open_direct.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_per_strategy_open_direct.csv)、[t3_per_strategy_1m.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_per_strategy_1m.csv)、[t3_breakout_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_breakout_audit.csv)、[t3_tail_direct_duli4b.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_tail_direct_duli4b.csv)。

### 3.1 `OPEN_DIRECT` 分策略差异化建议（是否需要不同预埋或上限？）

| 策略 | 适用期与样本量 | 挂 `0.0%` 踏空风险与逆向选择 | `1m` 上 `+1.5%` vs 保险 B 表现 | 实操建议参数 |
| :--- | :--- | :--- | :--- | :--- |
| **`20cm 深水 L4`** | 常驻 5Y `N=192` / 1m `N=27` | 5m 漏 28 笔均 **`+10.22%`**（买到仅 `+1.59%`，差 `-8.63%`） | `1m` 上 **`pre_1.0` 已 100% 成交**（滑 `+58.3bps`，期望 `+4.00%`）；`+3.5%` 保险 B 多付 `+22.3bps` 仅收 `+3.77%` | **预埋 `+1.2%` 至 `+1.5%`，追价上限可收紧至 `+2.0%`** |
| **`20cm 真公募 L2`** | 常驻 5Y `N=145` / 1m `N=3` | 5m 挂 `0.0%` 买到均亏 **`-0.15%`**，漏 18 笔均 **`+8.93%`**（差 `-9.08%`） | 5m 靠 pre-bury 从 `-0.13%` 扭正至 `+0.59%`；大票公募买法温和 | **保留 `pre_1.5` + 上限 `+2.5%`（不宜死守 `0%`）** |
| **`20cm 低开 L1`** | 常驻 5Y `N=53` / 1m `N=9` | 5m 漏 10 笔均 `+8.56%`；1m 漏 2 笔均 `+12.09%` | 1m 上 `pre_1.0` 起 100% 成交（期望 `+7.74%`） | **保留 `pre_1.5` + 上限 `+2.5%`** |
| **`二进三 s_2to3`** | 常驻 5Y `N=95` / 1m `N=16` | 5m 漏 6 笔均 **`+17.64%`**（差 `-10.46%`） | 1m 上 `pre_0.5` 已 100% 成交（滑 `+6.4bps`），`InsB3.5` 仅多付 `+5.7bps` | **保留 `pre_1.5` + `+2.5%至+3.5%`** |
| **`四进五 s_4to5`** | 常驻 5Y `N=37` / 1m `N=11` | 5m 漏 7 笔均 **`+14.78%`**，期望从 `+7.72%` 跳至 `+10.10%` | 1m 上 `pre_1.0` 仍漏 1 笔，`pre_1.5` 达 100%；开 `+3.5%` 会把部分强票滑点拉至 `77.6bps` | **保留 `pre_1.5` + `+3.5%`**（防高胜率连板踏空） |
| **`控异动 s_abn12`** | 常驻 5Y `N=72` (`>=1.3T` `N=46`) / 1m `N=8` | 5m `>=1.3T` 漏 8 笔均 `+9.84%`，期望 `+5.10% -> +6.39%` | 1m 上 `pre_0.5` 已全成，但 5m 大样本证明不可降到 `0%` | **保留 `pre_1.5` + `+2.5%至+3.5%`** |
| **`反攻篮子 s_fangong`** | 常驻 5Y `N=52` 腿 / 1m `N=5` | 5m 漏 6 腿均 **`+23.18%`（100% 胜率）**，差 `-14.97%` | 现行 `BUY_BASKET_MAX_CHASE_PCT = 3.0%` 完美兜住，切勿退回旧版 `0.5%` | **维持 `pre_1.5` + 篮子上限 `+3.0%`** |
| **`高标首阴 s_high`** | 常驻 5Y `N=17` / 1m `N=8` | 1m 上 `pre_0.0` 仅成交 `75.0%` | 必须开到 `InsB +3.5%` 才能把 1m 成交率从 `87.5%` 推至 `100.0%`（期望 `+8.71% -> +9.38%`） | **必须保留 `pre_1.5` + `+3.5%`** |
| **`独立五板 s_5ban`** | **暂态 `2026-07+`** 5m `N=37` / 1m `N=24` | 5m 漏 6 笔均 **`+16.53%`（100% 胜率）**；1m `pre_1.5` 无追仍漏 1 笔 **`+19.52%`** | 1m 上 **37.5%** 触发保险 B，`pre_1.5 + InsB3.5` 把期望从 `+5.43%` 拉升到 **`+6.11%`** | **绝对必须保留 `pre_1.5` + `+3.5%`** |
| **`独立20cm`** | **暂态 `2026-07+`** 5m `N=17` / 1m `N=2` | 5m `pre_0.0` 漏 4 笔反亏 `-0.12%`（小样本波动） | 样本较小（`N=17`），开盘波动大但深水/温和居多 | **维持 `pre_1.5` + 上限 `+2.5%`（标明小样本）** |
| **`独立卡异动`** | **暂态 `2026-10+`** `N=3`（极小样本） | `N=3` 全部在 1m `pre_1.0` 内全成 | 2026-12-08 `603232`、12-10 `002268` 在 3s 库滑点平稳（`pre_1.5` 均 `+45.4 bps`） | **维持 `pre_1.5` + `+3.5%`（`N=3` 暂态）** |

### 3.2 盘中突破单（`BREAKOUT`）与 `BUY_BREAKOUT_CHASE_ONCE` 必要性

* **1 年 1 分钟线（`N=30`：`s_1to2` 18 / `s_3to4` 7 / `s_high` 5）**：触发分钟已有 `13.3%` 首 Tick 跳空越过触发价，`36.7%`（`s_3to4` 高达 `57.1%`）冲超 `+2%` 笼子上限，`23.3%` 触发分钟直接封死涨停。静态 `+2%` 笼子可成交 `93.3%`（均滑点 `+41.8 bps`），漏掉的 2 笔 `s_1to2`（`600076`、`605488`）因 1 分钟内直接封死涨停而单次补追也无法买进。
* **5 年 5 分钟线大样本（`N=130`：`s_1to2` 78 / `s_3to4` 38 / `s_high` 14）**：静态 `+2%` 笼子成交率仅 `79.2%`，而开启 **`BUY_BREAKOUT_CHASE_ONCE=True`** 后，在触发瞬间穿出 `+2%` 笼子但未封死涨停的 **`7` 笔强票（`5.4%`，原始均收益高达 `+12.15%`！）被单次补追成功救回**，成交率升至 `84.6%`，滑点仅微增 `5.2 bps`（`+14.8 -> +20.0 bps`），全信号期望收益从 `+4.74%` 跃升至 **`+5.34%`（净赚 `+60 bps`）**。**结论：`BUY_BREAKOUT_CHASE_ONCE=True` 必须保留。**

### 3.3 尾盘 `独立四板`（`14:55 TAIL_DIRECT`，`2026-10+` 适用期 `N=6`）

* 6 笔适用期样本均成功买入（`14:55` 收盘价相对当日收盘价均滑点 **`+61.1 bps`**，因部分标的 `14:55` 至 `15:00` 小幅回落；其中 `000678` `-40.8 bps`，`002148` `+148.0 bps`）。
* 在 3s 五档档案实测的 2 笔（`2026-12-10 000521`、`2026-12-11 601579`）：`14:55:00` 挂 `23.4 万` 扫五档成交滑点分别为 **`0.0 bps`** 与 **`+21.9 bps`**（相对当日收盘价），流动性极厚、一次全成，现行 `14:54:50` 接入 + `14:57` 收盘集合竞价兜底机制稳健（注：`N=6` 属小样本暂态）。

---

## 四、急换仓（`OPEN_DIRECT` 边卖边买）双边总账与硬红线

联动 [W1 报告](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w1_sell_3s_orderbook/W1_REPORT.md) 卖单 3s 曲线，结合本席测算的买侧延迟衰减（[t4_buy_delay_3s_s61.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_buy_delay_3s_s61.csv)、[t4_buy_delay_1m_s61.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_buy_delay_1m_s61.csv)、[t4_bilateral_swap_ledger.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_bilateral_swap_ledger.csv)）：

1. **买侧延迟衰减速度**：
   * 在 S6.1 1m `OPEN_DIRECT` 全样本（`N=114`）上，从 `09:30`（期望 `+6.93%`）推迟到 `09:31:00`（60s）才买，涨停封死率升至 `3.51%`，超 `+3.5%` 追价上限飙至 `26.32%`，单次机会期望收益暴跌至 `+5.24%`（**60 秒损失 `169.0 bps`，即每秒约 `2.82 bps`**）。
   * 在 S6.1 3s 实盘样本（`N=20`）上，`0s` 预埋滑点 `+36.9 bps`，延至 `9s` 滑点升至 `+48.3 bps`（`+11.4 bps`），`15s` 跳至 `+75.0 bps`（`+38.1 bps`，且 `5.0%` 超 `+3.5%`），`30s` 达 `+93.3 bps`（`+56.4 bps`）。在 W1 同源 T-1 涨停次日池（`N=932`）上，买侧涨停锁死率从 `0s` 的 `1.07%` 逐秒爬升至 `6s 1.72%`、`15s 2.68%`、`60s 4.51%`，超 `+3.5%` 比例从 `0.32%` 飙至 `6s 2.58%`、`15s 4.18%`、`60s 8.91%`。
2. **双边急换仓净总账（25 万体量，对比 `09:30:00` 直砸笼子基准）**：

| 急换仓执行方案 | 老仓等待 (秒) | 新买单实际延后 (秒) | 卖单省回滑点 (bps, W1层B / 层A) | 买单延迟+佣金总代价 (ref3s / 1m缩放 bps) | 双边净总账 (ref3s / 1m缩放 bps) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `09:30:00` 砸笼子 | 0s | 2s | 0.00 / 0.00 | 5.6 / 5.6 | -5.6 / -5.6 |
| **`09:30:03` 挂 `bid2` + 边卖边买** | **3s** | **4s** (首笔79%成交即买) | **+18.41 / +31.69** | 12.7 / 15.3 | **+5.7 / +3.1** |
| `09:30:03` 挂 `bid2` 但等100%卖完 | 3s | 9s (平均6s+解冻2s) | +18.41 / +31.69 | 16.5 / 25.3 | +1.9 / **-6.9** |
| `09:30:06` 挂 `bid2` + 边卖边买 | 6s | 7s | +25.93 / +32.33 | 17.8 / 23.7 | +8.1 / +2.2 |
| `09:30:06` 挂 `bid2` 但等100%卖完 | 6s | 12s | +25.93 / +32.33 | 20.7 / 33.8 | +5.3 / **-7.9** |
| `09:30:09` 挂 `bid2` 等100%卖完 | 9s | 15s | +27.03 / — | 24.8 / 42.2 | +2.2 / **-15.2** |
| `09:30:15` 挂 `bid2` 等100%卖完 | 15s | 20s | +28.33 / **-38.48** | 27.3 / 56.3 | +1.0 / **-28.0** |
| `09:30:30` 挂 `bid2` 等100%卖完 | 30s | 35s | +22.09 / — | 36.0 / 98.6 | **-13.9 / -76.5** |

3. **急换仓卖单硬红线**：
   * **当新买单是 `OPEN_DIRECT` 时，老仓卖单最长只允许在 `09:30:03`（软上限 `09:30:06`）发起 `bid2`，绝对禁止拖到 `>= 9 秒`，且硬兜底强制清仓线必须设在 `09:30:09 至 09:30:12`！**
   * **必须开启 `BUY_SWAP_INCREMENTAL = True`（单笔回笼 `>= 10,000` 元即滚动先买）**：因为 W1 实证 `09:30:03 bid2` 一次卖完率达 `79.17%`，开启边卖边买只需多付 `~4 bps` 佣金，就能把约八成新买单锁在 `09:30:04 至 09:30:06` 进场（双边净赚 `+3.1 至 +5.7 bps`）；若关闭边卖边买死等最后 20% 余量卖完，买单必然延后到 `9 至 12 秒`，双边立刻转负（`-6.9 至 -7.9 bps`）。
   * **强接力快封新买单豁免**：若新买单为极易秒板的 `s_5ban` / `s_4to5` / `s_3to4`，且老仓本就是 `09:25` 弱开斩仓（`SELL_0925_CUT_BELOW`），**应优先在 `09:25` 集合竞价一次性出清老仓**，换取新买单 `09:26` 预埋 `0 秒` 零延迟进场。

---

## 五、产出文件清单

全部代码与数据均位于 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/`：
* 核心加载与审计脚本：[common_s61_loader.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/common_s61_loader.py)、[task1_audit_prior.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/task1_audit_prior.py)、[task2_3_buy_ladder_and_strategies.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/task2_3_buy_ladder_and_strategies.py)、[task4_swap_bilateral_ledger.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/task4_swap_bilateral_ledger.py)
* 任务 1 审计表：[t1_sample_bias_comparison.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t1_sample_bias_comparison.csv)、[t1_repro_and_gaps_1m.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t1_repro_and_gaps_1m.csv)
* 任务 2 阶梯与逆向选择表：[t2_open_direct_3s_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_3s_ladder.csv)、[t2_open_direct_3s_details.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_3s_details.csv)、[t2_open_direct_1m_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_1m_ladder.csv)、[t2_open_direct_5m_ladder.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t2_open_direct_5m_ladder.csv)
* 任务 3 分策略、突破与尾盘表：[t3_per_strategy_open_direct.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_per_strategy_open_direct.csv)、[t3_per_strategy_1m.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_per_strategy_1m.csv)、[t3_breakout_audit.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_breakout_audit.csv)、[t3_breakout_5m_details.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_breakout_5m_details.csv)、[t3_tail_direct_duli4b.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t3_tail_direct_duli4b.csv)
* 任务 4 急换仓双边总账表：[t4_bilateral_swap_ledger.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_bilateral_swap_ledger.csv)、[t4_buy_delay_3s_s61.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_buy_delay_3s_s61.csv)、[t4_buy_delay_3s_ref_zt936.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_buy_delay_3s_ref_zt936.csv)、[t4_buy_delay_1m_s61.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_buy_delay_1m_s61.csv)、[t4_s61_swap_collisions.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w3_buy_execution_audit/t4_s61_swap_collisions.csv)

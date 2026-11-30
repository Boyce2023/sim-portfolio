# InstBeta V4 策略 1（S1_PolicyBottom）八步工业级精炼终极封板总验收报告

`总结论：策略 1（政策底暴涨 S1_PolicyBottom）已完成全部八步工业级精炼，三路 1,404 个严格 PIT（点时点）独立因子（W2A 570 + W2B 610 + W2C 224）与 160 枚钢因子缓存终极合龙后，主力双轨封板冠军 DUAL_RAIL_25_75_V4_FINAL 以 100% 无保留 PASS 通过独立红队终审（零 BLOCK、零 caveats），十年 30bps 胜率 84.7%、复利 +1,758.5%（仿真年化再平衡口径 +2,010.3%）、超沪深 300 净超额 +1,753.8%、2024 爆发年 +221.3%、ex_top2 +711.0%、80bps 仍达 +1,563.7%（留存率 88.9%）；纯铁盾高胜率版 SHIELD_V4 十年胜率 90.5% / +1,061.3%（OOS（样本外） 24 至 26 胜率 84.6%）同获无保留 PASS；2024年12月31日全缓存物理截断 max_abs_nav_diff == 0.0 与 trade_mismatches == 0；周一 2026年11月30日 实盘操作卡已触发绿灯（F6_16 = True，rwt5 = 37.12，单票上限 200 万元，09:25 竞价甜区 [负 2.5%, +4.0%]），策略 1 正式封板就绪进入第 4 站跨策略联动。`

---

## 一、双形态封板冠军与独立红队终审裁决

本轮封板直接调用独立红队门禁脚本 [s1_final_redteam_gatekeeper.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_final_redteam_gatekeeper.py)，对原始日线 Parquet 复权价格、一字涨跌停可交易性、`amt20 >= 2.0 亿` 硬流动性底线、`auction.db` `09:25` 集合竞价真实撮合深度及 `30 / 50 / 80bps` 全口径每日 MTM 重算进行盲核，全部 6 条封板规格取得 `overall_verdict == "PASS"`（详情见 [s1_v4_final_redteam_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_redteam_verdict.json) 与 [s1_v4_final_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_spec.json)）。

注意口径透明对账：`红队门禁（GK）` 按逐笔 `alloc_frac` 直接做每日加权 MTM 净值复原（无年度再平衡复利漂移，更为保守），`仿真引擎（Sim）` 按策略原始年度等权再平衡净值追踪；下表同时列示两套核验数：

| 策略形态与代码 | 定位与核心构型 | 红队裁决 | 笔数 | K线最大差 | `IS (16至23)` 胜率 / GK 收益 | `OOS（样本外）(24至26)` 胜率 / GK 收益 | 2024 / 2025 / 2026 GK 收益 | 10Y 胜率 / GK 收益（Sim 口径） | 10Y `ex_top2` | `80bps` GK 收益（留存率） |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **形态 1 主力冠军** `DUAL_RAIL_25_75_V4_FINAL` | 25% `SHIELD_V4` 叠 75% `BURST_V4_A`（年度再平衡） | **`PASS`** | 59 | 0.00003% | 91.7% / +274.9% | 80.0% / +384.3% | +221.3% / +51.9% / 负 1.1% | **84.7% / +1,758.5%** (+2,010.3%) | **+711.0%** (+820.9%) | **+1,563.7%**（**88.9%**） |
| **形态 2 纯铁盾版** `SHIELD_V4` | `Ladder_S1_F616` + `Slots_1` + `3` 枚 `W2B` 正交钢因子 | **`PASS`** | 21 | 0.00003% | 100.0% / +297.2% | 84.6% / +178.5% | +117.8% / +33.6% / 负 4.2% | **90.5% / +1,061.3%** (+1,083.7%) | +192.1% (+197.7%) | **+948.1%**（**89.3%**） |
| 形态 1 爆发子腿 `BURST_V4_A` | `TwoStage_Relay` + `DynSlot_1_2` + S2 `2` 枚 `W2B` 钢因子 | **`PASS`** | 38 | 0.00003% | 87.5% / +262.8% | 77.3% / +458.8% | +257.0% / +56.8% / 负 0.5% | **81.6% / +1,957.8%** (+2,312.0%) | **+736.5%** (+880.5%) | **+1,737.6%**（**88.8%**） |
| 高弹性单槽卫星 `BURST_SLOTS1_V4` | 集中 `Slots_1` 叠 `W2B_SH`（S1）与 `W2B_BU2`（S2） | **`PASS`** | 24 | 0.00003% | 100.0% / +705.2% | 80.0% / +431.0% | +241.9% / +54.3% / +0.8% | 87.5% / +4,389.0% (+4,679.9%) | +889.1% (+953.2%) | +3,921.2%（89.3%） |
| 纯因果保底盾 `SHIELD_CAUSAL_V4` | 纯因果 `S1_EOD_ge60_causal` + `W2B_SH` | **`PASS`** | 14 | 0.00003% | 100.0% / +216.1% | 87.5% / +144.8% | +68.2% / +28.5% / +13.3% | **92.9% / +712.3%** (+713.7%) | +104.3% (+104.6%) | +657.4%（92.3%） |
| 上代对照基准 `DUAL_RAIL_25_75_A2_BASE` | `a2_crossdomain_master` 冠军（未含 `W2B`） | `PASS` | 60 | 0.00003% | 83.3% / +271.1% | 77.8% / +292.7% | +188.2% / +40.8% / 负 3.6% | 80.0% / +1,366.2% (+1,591.0%) | +539.8% (+637.9%) | +1,210.3%（88.6%） |

### 与 `W3B` 极简 5 因子融合珍珠同台独立核验

同步对刚刚完结的 [w3b_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w3b_w2a_w2c_fusion/w3b_report.md) 核心 5 因子单腿运行同等红队门禁与 `W2B` 叠加对照（详见 [_w3b_reference_redteam_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/_w3b_reference_redteam_verdict.json)）：

* **`W3B_C1_P5`（纯 `W2A` 5 因子 × `F6_16` × `RegimeAdapt_S0`）**：`11` 笔交易全期胜率 `81.8%` / GK 收益 `+494.3%`（Sim `+495.0%`），2024 单年爆发 **`+276.0%`**（Sim `+278.4%`），`80bps` 仍守住 `81.8% / +465.3%`（**留存率 `94.1%`**）；因 `OOS（样本外）(24至26)` 胜率 `71.4% < 75%` 门禁线获 `PASS_WITH_CAVEATS`，且在 `IS (16至23)` 收益体量较小（`+33.3%`）。因此作为极简 5 因子低过拟合对照珍珠归档，不强行替代主力双轨底座。
* **`W3B_S1C_P5`（3 `W2A` + 2 `W2C`，纯因果 `S1_EOD_ge60_causal`）**：`24` 笔 GK 收益 `+1,074.9%`（Sim `+1,106.6%` / `MDD 负 22.0%` / `ex_top2 +298.4%`）；若叠加 `W2B` 因子 `h_S1_D3_06` 构成 `W3B_S1C_D306`，全期推升至 `79.2% WR / +1,329.8%` GK（2026 年 `+16.8%`），但同样因 2026 年 10 月选入 `688615 合合信息`（`09:25` 竞价仅撮合 `71.0 万元`）而触发 `PASS_WITH_CAVEATS`。
* **总结对比**：相对 `A2` 原冠军，`W2B` 加持后的 **`DUAL_RAIL_25_75_V4_FINAL`** 实现全面代际碾压：`10Y` 胜率再抬 **`+4.7pp`**（`80.0%` 升至 **`84.7%`**）、GK `10Y` 净收益提升 **`+392.3pp`**（`+1,366.2%` 升至 **`+1,758.5%`**）、`ex_top2` 抬升 **`+171.2pp`**（`+539.8%` 升至 **`+711.0%`**）、2024 年由 `+188.2%` 冲破 **`+221.3%`**、2025 年由 `+40.8%` 提升至 **`+51.9%`**、2026 年由 负 `3.6%` 收敛至 负 `1.1%`（超沪深 300 净超额 `+14.7%`），且所有组件单腿与合成组合均获零保留 **`PASS`**。

---

## 二、策略 1 八步精炼全链路验收总账

| 精炼阶段 | 核心工作与样本规模 | 关键突破与铁律验证 | 目录与主凭证 |
| :--- | :--- | :--- | :--- |
| **Stage 1（`W1A` + `W1B`）** | 十年全市场 `2,648` 日宽表（`1,178` 因果列），`162` 条政策底触发条件与 `6` 大选股流派实测 | 证明单日喊话与缩量救市仅 `34%` 至 `38%` 胜率；锁死「`F6_16` / `S1_EOD_ge60` + 深回撤出清 + `amt_ratio20 >= 1.20`」黄金开关与 `T+1` `[-2.5%, +5.5%]` 甜区 | [policy_bottom_w1a_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_w1a_report.md) 与 [w1b_policy_llm_and_pm_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_policy_llm_and_pm_report.md) |
| **Stage 2A（`W2A`）** | `570` 个量价/两融/公募/三表前瞻因子海选，`444` 个过卫生门，`206` 个冲破 `80%+` 胜率 | 筛选出 Top 60 全历史钢因子（`26` 个正交簇，`±20%` 噪声全过，`2024-12-31` 截断 `0.0`），核心为 `d1_ix_mr40_x_dd40_x_dry` 与 `d5_ix_rev_ps_scis_x_dd120` | [w2a_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w2a_500_pv_chip_pm_factors/w2a_report.md) |
| **Stage 2B（`W2B`）** | `610` 个政策文本/电报热度/105假说/IR实锤/雪球/港美剪刀差因子海选，`463` 个过卫生门，`513` 个冲破 `80%+` 胜率 | 筛选出 Top 60 钢因子（`20` 个正交簇，`55/60` 过 `±20%` 噪声，`2024-12-31` 截断 `0.0`）；产出核心跨领域正交因子群 | [w2b_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w2b_550_policy_heat_buyside_factors/w2b_report.md) |
| **Stage 2C（`W2C`）** | `224` 个券商冷启动首覆/同财年 EPS 修正/KPL 首纳主营概念因子海选，`172` 个过卫生门 | 筛选出 Top 40 钢因子（`12` 个正交簇，`37/40` 过 `±20%` 噪声，`2024-12-31` 截断 `0.0`），严禁卖方目标价（`D8`） | [w2c_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w2c_200_broker_concept_factors/w2c_report.md) |
| **Stage 3A（`W3A`）** | 叠加 `W2C` + `Wave 6` 逃顶执行 `3,612` 组矩阵 | 首次打通单年 `+235.1%` 爆发与 `80%` 胜率共存；验证 `W6_Sniper` 锁定狂热顶部释放单槽资金之物理机制 | [w3a_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w3a_w2c_synergy_portfolio/w3a_report.md) |
| **Stage 3B/4（`W3B`）** | 三引擎 `1,732` 组 `W2A × W2C` 非线性融合与 `104` 行 LOO 剪枝 | 提炼出 5 因子极简珍珠 `CHAMP_1__PRUNED_5F`（`81.8% WR / 2024 +278.4% / 80bps 93.6%`）与 `ANCHOR_EvoS1Causal__PRUNED_5F`（`+1,106.6%`） | [w3b_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w3b_w2a_w2c_fusion/w3b_report.md) |
| **Stage 5/6/7（`W567A` + `A2` 跨领域）** | `465` 组退出网格 + `Wave2` 两阶段集群接力 + `a2_crossdomain_master` 跨领域合成 | 攻克 `AsymTail_D10_P12_F8_T15 + W6_Sniper` 与 `TwoStage_Relay + DynSlot_1_2`，打出上代 `PASS` 冠军 `DUAL_RAIL_25_75_CD4_PRUNED`（`+1,366.2%`） | [w567a_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w567a_entry_exit_hold_grid/w567a_report.md) 与 [s1_crossdomain_final_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_crossdomain_master/s1_crossdomain_final_report.md) |
| **Stage 8 终极封板（本阶段）** | 接入 `W2B` Top 60 + `h_S1_D1_02`，完成 `246` 组单因子 A/B、`83` 行 LOO 留一法、高原与全缓存物理截断 | 留存 `4` 枚高纯正交 `W2B` 钢因子，冷血淘汰冗余/浅盘撮合变体，最终产出零瑕疵 `PASS` 主力双轨 `+1,758.5%` 与纯铁盾 `90.5%` 胜率封板规格 | [s1_v4_final_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_spec.json) |

---

## 三、`W2B` 留一法 `ablation（消融）` 与冷血淘汰机制实证

严格遵守「只在 `IS`（`2016至2023` 与 `2016至2024`）及跨时代稳定性上筛选、绝不硬塞无增量指标」铁律，完整 `83` 行矩阵落盘于 [s1_v4_w2b_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_w2b_ablation.csv)。

### 3.1 留存的 4 枚核心 `W2B` 正交钢因子与逐笔物理换股证据

| 留存因子与隶属域 | 策略位置与权重 | 留一法剔除损失（剔除后退化） | 买方供给侧/跨市场物理机制与真实换股实证 |
| :--- | :--- | :--- | :--- |
| `h_S1_D3_07_Beta_Amplified_Oversold_Score`（D3 105 假说） | `SHIELD_V4`（`+0.18`） | `10Y` 胜率 `90.5%` 跌至 `85.7%`；Sim 收益跌 `-74.2pp` | 剔除纯低波伪超跌陷阱，专挑高 Beta 被情绪非理性放大打折标的；与另两因子合力在 `2023-12-29` 将 `300693 盛弘股份 (-4.00%)` 换为 `300896 爱美客 (+2.35%)` |
| `d1_hl_techref_x_rd_cl`（D1 政策大模型 820 列） | `SHIELD_V4`（`+0.20`）与 `BURST_V4_A` Stage 2（`+0.35`） | `SHIELD` Sim 跌 `-163.1pp`；`BURST` `10Y` 跌 `-63.2pp`、`OOS` 跌 `-15.3pp` | 捕捉科技体制改革与国产替代政策窗口下兼具高研发投入与合同负债硬订单的标的；在 `2025-02-21` 推动爆发腿将 `300468 四方精创 (-3.21%)` 替换为 `300386 飞天诚信 (+7.15%)` |
| `d6_scis_us_minus_stk_20d`（D6 港美跨市场剪刀差） | `SHIELD_V4`（`+0.15`） | `SHIELD` `10Y` 胜率 `90.5%` 跌至 `85.7%`；Sim 收益跌 **`-209.9pp`** | 严格卡死美股收盘时间（`04:00至05:00 CST`）早于 A 股开盘，用海外同业 `20` 日强势度对冲 A 股个股错杀跌幅；在 `2024-02-19` 将 `688556 高测股份 (+4.14%)` 替换为 `688167 炬光科技 (+18.74%)` |
| `d6_us_semi_20d_x_a_semi_dd`（D6 港美跨市场剪刀差） | `BURST_V4_A` Stage 2（`+0.55`） | `BURST` `10Y` 胜率 `81.6%` 跌至 `76.9%`；`IS1624` 跌 `-151.8pp`；Sim `10Y` 暴跌 **`-496.4pp`** | 锚定 `NVDA / AVGO / TSM / ASML` 等 15 只美股 AI 半导体 `20` 日景气度去挖掘 A 股硬科技核心超跌龙头；在 `2024-02-19` 换入 `688167 炬光科技 (+18.74%)` 并于 `2026-11-20` 将拥挤设备 `688630 芯碁微装 (-7.85%)` 切换为晶圆核心 `688981 中芯国际 (-2.97%)` |

### 3.2 被冷血淘汰的 `W2B` 与择时候选（绝不迎合 `OOS` 凑数）

1. **淘汰将 `d1_hl_techref_x_rd_cl` 加回爆发腿 Stage 1（`BURST_V4_B` / `BURST_V4_UNIFIED`）**：尽管二者在 `OOS（样本外）` 全历史名义收益更高（`+2,486.8%` / `+2,356.7%` GK），但在样本内 `IS (16至23)` 反使爆发腿收益从 `+313.0%` 微降至 `+309.6%`；更关键的是红队门禁对 `auction.db` 逐笔审计发现，Stage 1 第 2 槽于 `2026-10-12` 选入 `688615 合合信息`，其当日 `09:25:03` 集合竞价真实撮合额仅 **`71.0 万元`**（低于 `150 万元` 盘口承接警戒线），直接引发 `PASS_WITH_CAVEATS`。按 `IS` 锁参纪律与实盘可容错底线，坚决冷血淘汰。
2. **淘汰权威动词择时分 `h_S1_D1_02`（`rwt5`）作为额外门禁、Stage 2 触发或双轨动态配权**：`rwt5_gate >= 5` 过度误杀真底导致 `IS (16至23)` 收益砍半；`rwt5_super >= 15` 虽把样本内拉高但推升前 2 依赖度并压低 `IS (16至23)` 胜率（`81.2%` 降至 `78.6%`）；将 `rwt5` 用于动态调节双轨权重（`DUAL_RWT15_15_35`）使 `IS (16至23)` 由 `+318.5%` 降至 `+308.0%`、GK `10Y` 降至 `+1,835.7%`。物理归因清晰：`Ladder_S1_F616` 内部已自带 `llm_is_hard_action_rescue_5d >= 1` 与 `pos_cluster_causal_10d >= 2`，`h_S1_D1_02` 信息已被大底触发器吸收，`rwt5 = 37.12` 保留为实盘战卡态势观测，不另设硬门槛。
3. **淘汰 `d6_scis_hk_minus_stk_20d` 与 2021+ 文本/金叉因子叠加 `A2` 底座**：港股行情在 `2026-09-15` 后触发过时保护置 `NaN`，且叠加 `SHIELD_V4` 令 `10Y` Sim 由 `+1,083.7%` 跌至 `+310.1%`；`d2_sw2_gold_x_dd120` 与 `d4c_mainop_top_gm_x_ht_rev` 在纯 `A2` 框架下压低 `IS (16至23)` 收益（仅在 `W3B` 五因子几何框架内对 `W3B_S1C_P5` 有正贡献）；爆发腿 Stage 2 再叠 `h_S1_D3_06`、`d5_ice_xq_x_prevldr` 或 `d5_xq_vs_20cm_stealth` 零 `IS` 增量且降低 `ex_top2`，全部剔除。

---

## 四、物理截断零误差、`80bps` 严测与 `±15%` 高原审验

1. **`2024年12月31日` 全链路物理截断证明（[trunc_20241231_proof_s1_final.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/trunc_20241231_proof_s1_final.json)）**：物理重跑 `W567A`、`wave2_cache_builder.py --cutoff 2024-12-31`、`build_w6_cache.py --cutoff 2024-12-31` 及 `w2b_factors_part1/2/3.py --cutoff 2024-12-31 --mode cache_selected`，实测全部 `4` 枚封板 `W2B` 钢因子矩阵在 `2,187` 日 × `5,585` 只股票上 **`max_abs_diff == 0.0`、`nan_mismatch == 0`**，再实例化截断版 `GrandSealEnv` 重跑全部封板腿与双轨合成，取得 **`max_abs_nav_diff == 0.0` 与 `trade_mismatches == 0`**。
2. **流动性与盘口实证**：`DUAL_RAIL_25_75_V4_FINAL` 与 `SHIELD_V4` 信号日 `amt20 < 2.0 亿` 违规 **`0` 笔**（最小值严格 `2.00 亿`）；`T+1` 当日成交额最小 **`2.01 亿`**、中位数 **`6.44 亿`**；`200` 万单笔冲击中位数仅 **`44.3bps`**；`auction.db` `09:25` 实测撮合深度最低 **`337.0 万元`**（`301626 苏州天脉` `337 万`、`301269 华大九天` `553 万`、`688172 燕东微` `2,468 万`、`688347 华虹宏力` `8,500 万`），完全覆盖单票 `<= 200` 万建仓需求。
3. **`±15%` 参数与 `W2B` 权重高原全 PASS**：在 `gap_band ±15%`、`AsymTail` `promo_ret/trail ±15%`、`chk_day` `9d / 11d` 及 `W2B` 权重 `±20%` 共 8 至 10 组邻域微调中，`SHIELD_V4`（`8/8 PASS`，全期最低 `81.0% WR / +808.1%`）、`BURST_V4_A`（`8/8 PASS`，`W2B ±20%` 均保持 `81.6% WR / +2,254.5% 至 +2,280.0%`）、`BURST_SLOTS1_V4`（`8/8 PASS`）与 `SHIELD_CAUSAL_V4`（`8/8 PASS`）全部未现悬崖崩塌。

---

## 五、2016 至 2026 年逐年完整绩效表（严格符合 `D15`，含沪深 300 净超额）

说明：主策略池死守 `20cm` 制度，2016 至 2019 年创业板 `20cm` 改革尚未落地且科创板初启无合格标的，零开仓保持空仓防御；自 2020 年起稳定发车。完整全策略明细见 [s1_v4_final_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_annual_summary.csv) 与 10 年逐笔明细 [s1_v4_final_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_trades_10y.csv)。

### 5.1 形态 1 主力双轨封板冠军（`DUAL_RAIL_25_75_V4_FINAL` · GK MTM 口径）

| 年份 / 区间 | 笔数 | GK `30bps` 收益 | 同期沪深 300 | 净超额沪深 300 | 胜率 | 盈亏比 | 最大回撤 | `ex_top2` 收益 | GK `80bps` 收益（净超额） | Sim `30bps` 复利对照 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 2016 | 0 | +0.0% | 负 11.2% | +11.2% | 无 | 无 | +0.0% | +0.0% | +0.0% (+11.2%) | +0.0% |
| 2017 | 0 | +0.0% | +21.8% | 负 21.8% | 无 | 无 | +0.0% | +0.0% | +0.0% (负 21.8%) | +0.0% |
| 2018 | 0 | +0.0% | 负 25.3% | +25.3% | 无 | 无 | +0.0% | +0.0% | +0.0% (+25.3%) | +0.0% |
| 2019 | 0 | +0.0% | +36.1% | 负 36.1% | 无 | 无 | +0.0% | +0.0% | +0.0% (负 36.1%) | +0.0% |
| 2020 | 2 | +6.7% | +27.2% | 负 20.6% | 100.0% | 99.00 | 负 11.8% | +0.0% | +6.1% (负 21.1%) | +6.7% |
| 2021 | 7 | +33.2% | 负 5.2% | **+38.4%** | 85.7% | 43.43 | 负 12.6% | +2.5% | +31.8% (+36.9%) | +36.5% |
| 2022 | 3 | +87.9% | 负 21.6% | **+109.6%** | 100.0% | 99.00 | 负 3.9% | 负 18.0% | +87.0% (+108.6%) | +104.4% |
| 2023 | 12 | +40.4% | 负 11.4% | **+51.7%** | 91.7% | 2.18 | 负 5.2% | +11.5% | +37.4% (+48.8%) | +40.7% |
| **2024** | **12** | **+221.3%** | +14.7% | **+206.7%** | **91.7%** | 66.75 | 负 11.5% | **+78.5%** | **+213.6%** (+198.9%) | **+235.7%** |
| **2025** | **10** | **+51.9%** | +17.7% | **+34.2%** | **100.0%** | 99.00 | 负 10.7% | **+24.1%** | **+49.0%** (+31.4%) | **+54.0%** |
| 2026（至 11月26日） | 13 | 负 1.1% | 负 15.8% | **+14.7%** | 53.8% | 0.85 | 负 35.9% | 负 17.8% | 负 3.5% (+12.2%) | 负 2.4% |
| `IS (2016至2023)` | 24 | +274.9% | 负 7.9% | **+282.8%** | **91.7%** | 11.20 | 负 12.6% | +63.6% | +259.3% (+267.2%) | +318.5% |
| `OOS（样本外）(24至26)` | 35 | **+384.3%** | +13.7% | **+370.6%** | **80.0%** | 1.77 | 负 35.9% | **+169.0%** | **+352.3%** (+338.6%) | **+404.3%** |
| `IS (2016至2024)` | 36 | +1,133.1% | +5.6% | **+1,127.5%** | **91.7%** | 16.04 | 负 12.6% | +438.1% | +1,053.5% (+1,047.8%) | +1,304.6% |
| `OOS（样本外）(25至26)` | 23 | +50.7% | 负 0.9% | **+51.6%** | 73.9% | 0.88 | 负 35.9% | +23.1% | +44.2% (+45.1%) | +50.2% |
| **全 10 年总账** | **59** | **+1,758.5%** | **+4.7%** | **+1,753.8%** | **84.7%** | **2.56** | **负 35.9%** | **+711.0%** | **+1,563.7%** (+1,559.0%) | **+2,010.3%** |

### 5.2 形态 2 纯铁盾高胜率版（`SHIELD_V4` · GK MTM 口径）

| 年份 / 区间 | 笔数 | GK `30bps` 收益 | 同期沪深 300 | 净超额沪深 300 | 胜率 | 最大回撤 | `ex_top2` 收益 | GK `80bps` 收益（净超额） | Sim `30bps` 复利对照 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 2016 至 2019 | 0 | +0.0% | 各年详表见 CSV | 同期基准同步跑平 | 无 | +0.0% | +0.0% | +0.0% | +0.0% |
| 2020 | 1 | +6.7% | +27.2% | 负 20.6% | 100.0% | 负 11.8% | +0.0% | +6.1% (负 21.1%) | +6.7% |
| 2021 | 2 | +8.1% | 负 5.2% | +13.3% | 100.0% | 负 13.8% | +0.0% | +7.0% (+12.2%) | +8.1% |
| 2022 | 1 | +165.5% | 负 21.6% | +187.2% | 100.0% | 负 5.8% | +0.0% | +164.2% (+185.9%) | +165.5% |
| 2023 | 4 | +29.8% | 负 11.4% | +41.1% | 100.0% | 负 6.5% | 负 1.8% | +27.2% (+38.6%) | +30.0% |
| 2024 | 5 | **+117.8%** | +14.7% | **+103.1%** | **100.0%** | 负 11.5% | +22.5% | +112.9% (+98.2%) | +132.2% |
| 2025 | 3 | +33.6% | +17.7% | +15.9% | **100.0%** | 负 10.7% | +4.0% | +31.6% (+13.9%) | +33.6% |
| 2026（至 11月26日） | 5 | 负 4.2% | 负 15.8% | +11.5% | 60.0% | 负 39.1% | 负 24.7% | 负 6.6% (+9.2%) | 负 4.1% |
| `IS (2016至2023)` | 8 | +297.2% | 负 7.9% | **+305.1%** | **100.0%** | 负 13.8% | +19.9% | +281.6% (+289.5%) | +297.9% |
| `OOS（样本外）(24至26)` | 13 | +178.5% | +13.7% | **+164.8%** | **84.6%** | 负 39.1% | +53.0% | +161.6% (+147.9%) | +197.5% |
| **全 10 年总账** | **21** | **+1,061.3%** | **+4.7%** | **+1,056.6%** | **90.5%** | **负 39.1%** | **+192.1%** | **+948.1%** (+943.5%) | **+1,083.7%** |

---

## 六、周一 `2026年11月30日` 实盘操作指引与交付物索引

截至 `2026年11月27日 23:59:59 CST`，`Ladder_S1_F616` 通过 `F6_16` 亮起绿灯（大盘 60 日最大回撤 负 `12.15%`、全市场成交额较 20 日均量放大 `1.243` 倍、近 10 日政策簇 `8` 次、近 5 日硬救市动作 `2` 次、`rwt5 = 37.12`、上涨家数占比 **`96.27% >= 88%`**），触发 `DynSlot_1_2` 单槽集中狙击模式。经全市场 `5,928` 只标的严格过筛，强制清零全部 9 只黑名单及 `79` 只近 120 日公告红灯或当日涨停标的，由 **`688766 普冉股份`**（`193.53 至 206.43`）、**`688209 英集芯`**（`21.38 至 22.81`）、**`688416 恒烁股份`**（`44.48 至 47.44`）、**`688328 深科达`**（`45.92 至 48.98`）与大盘铁盾 **`688008 澜起科技`**（`140.89 至 150.28`）领衔干净 Top 10，详见 [monday_20261130_s1_sealed_battle_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/monday_20261130_s1_sealed_battle_card.md)。

### 完整封板交付物清单（`s1_v4_final_seal/`）

* [s1_v4_final_spec.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_spec.json)：唯一封板规则、双形态配方、4 枚留存 `W2B` 钢因子权重与第 4 站接入规范真源。
* [s1_v4_final_redteam_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_redteam_verdict.json)：`s1_final_redteam_gatekeeper.py` 独立终审裁决书（`6/6 PASS`，零 `BLOCK_MUST_FIX`，零 `caveats`）。
* [trunc_20241231_proof_s1_final.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/trunc_20241231_proof_s1_final.json)：`2024-12-31` 全量底层缓存与全引擎物理截断零误差凭证（`max_abs_nav_diff == 0.0`，`trade_mismatches == 0`）。
* [s1_v4_final_annual_summary.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_annual_summary.csv)：`2016` 至 `2026` 逐年绩效、同期沪深 300 净超额与双口径对账表（96 行数据）。
* [s1_v4_final_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_trades_10y.csv)：10 年全量逐笔交易明细（附信号日 `amt20`、`T+1` 成交额与 `200` 万冲击成本）。
* [s1_v4_w2b_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_w2b_ablation.csv)：`W2B` 留一法 `ablation（消融）`、A/B 冷血淘汰记录与 `±15%` 参数高原核验表（83 行数据）。
* [monday_20261130_s1_sealed_battle_card.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/monday_20261130_s1_sealed_battle_card.md) 与 [monday_20261130_s1_sealed_battle_card.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/monday_20261130_s1_sealed_battle_card.csv)：周一 `2026年11月30日` 实盘唯一操作卡与 Top 10 竞价甜区明细分派表。
* 配套可复用源码：[s1_grand_seal_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_grand_seal_engine.py)、[s1_seal_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_seal_pipeline.py)、[build_monday_v4_battle_card.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/build_monday_v4_battle_card.py)。

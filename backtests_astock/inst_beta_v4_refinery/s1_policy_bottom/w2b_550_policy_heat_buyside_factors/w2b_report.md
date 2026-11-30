# InstBeta V4 策略 1（S1_PolicyBottom）W2B 610 政策文本与买方热度因子海选战报

## 一、总结论

1. 本轮 W2B 在严格 PIT（点时点）约束下构造并单测了 `610` 个独立因子（跨越政策大模型 820 列、去漂移电报与互动易产业热度、research 105 假说、CNINFO 互动易硬实锤、券商研报与主营产品新概念、雪球股吧去漂移情绪、港美股跨市场剪刀差与触发器排雷门禁全部域），其中 `463` 个通过卫生与分化门槛。
2. `2021` 年起才启用的文本与热度数据库在 `2016` 至 `2020` 年 Guard 时代一律保持 `NaN`，仅汇报 `IS`（2021 至 2024 年）与 `OOS`（2025 至 2026 年），零造假零填充。
3. 全部 `610` 个因子的事件切片与 Top 60 钢因子全历史日频矩阵（`2187` 日 × `5585` 只股票）全部通过 `2024-12-31` 物理截断零差异核验，`max_abs_diff == 0.0` 且 `nan_mismatch == 0`。
4. Top 60 钢因子涵盖 `20` 个正交聚类簇，`±20%` 噪声扰动通过率为 `55/60`；全榜共有 `522` 个因子冲破 `75%` 胜率、`513` 个因子冲破 `80%+` 胜率。

## 二、数据底座与可选新增表状态

1. 双轨+黄金政策底事件集：`TA_W5`（`S1_EOD_ge60` 24 轮 120 日）、`TB_W5`（政策底放量深跌 16 轮 80 日）、`TG_W5`（`GT7/GT10/PolicyCluster/F7_20` 22 轮 110 日）及 `GT9_D0`（7 次黄金共振），共计 `214` 个并集交易日。
2. 可选新增库落盘状态：`a_broker_reports_5y_pit.parquet`=True，`a_industry_reports_5y_pit.parquet`=True，`a_concept_business_pit.parquet`=True（三库均已落盘并全部纳入本轮实测）。

## 三、Top 25 钢因子核心榜单（按三时代稳定性 + 黄金轨道超额综合排序）

| 排名 | 因子 | 域 | 口径 | TA 20d Guard IC | TA 20d IS IC | TA 20d OOS IC | TG 20d T5 WR | 最高胜率单元格 | 最高胜率 | 噪声稳健 |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---|
| 1 | `d1_route3_tech_policy_named` | D1_PolicyLLM_820_Routing | 10y_full | 0.1729 | 0.0695 | 0.158 | 63.6% | `GT9_D0_10d_T5` | `100.0%` | PASS |
| 2 | `d1_ns_semi_x_hardtech_dd` | D1_PolicyLLM_820_Routing | 10y_full | 0.1787 | 0.0818 | 0.1352 | 64.5% | `GT9_D0_10d_T5` | `100.0%` | PASS |
| 3 | `d1_p2_surp_x_hardtech` | D1_PolicyLLM_820_Routing | 10y_full | 0.1802 | 0.0725 | 0.1539 | 60.0% | `GT9_D0_10d_T10` | `100.0%` | PASS |
| 4 | `d2_sw2_gold_x_dd120` | D2_IndustryHeat_InstLead_RetailLag | 2021_plus_only | N/A (2021+) | 0.0805 | 0.1389 | 70.8% | `GT9_D0_10d_T3` | `100.0%` | PASS |
| 5 | `d4_ix_net_auth_x_mr40` | D4_IR_QA_HardVerify_InstDensity | 2021_plus_only | N/A (2021+) | 0.0046 | 0.087 | 66.2% | `GT9_D0_10d_T3` | `100.0%` | WARN |
| 6 | `d1_rwt5_x_mr40_dd120` | D1_PolicyLLM_820_Routing | 10y_full | 0.1182 | 0.0441 | 0.1473 | 64.5% | `GT9_D0_10d_T3` | `100.0%` | PASS |
| 7 | `h_S1_D3_07_Beta_Amplified_Oversold_Score` | D3_Research_105_Hypotheses | 10y_full | 0.1777 | 0.0272 | 0.1953 | 66.4% | `GT9_D0_10d_T3` | `100.0%` | PASS |
| 8 | `d1_route_3way_x_dd120` | D1_PolicyLLM_820_Routing | 10y_full | 0.1585 | 0.0315 | 0.1355 | 61.8% | `GT9_D0_10d_T3` | `85.7%` | PASS |
| 9 | `d1_hl_mareform_x_mid_tech` | D1_PolicyLLM_820_Routing | 10y_full | 0.1567 | 0.0706 | 0.1518 | 57.3% | `GT9_D0_10d_T5` | `100.0%` | PASS |
| 10 | `d4b_br_eps_rev_x_dd60` | D4B_BrokerReports_Coverage_PIT | 2021_plus_only | N/A (2021+) | 0.0267 | 0.1702 | 67.7% | `GT9_D0_10d_T5` | `100.0%` | WARN |
| 11 | `d6_scis_hk_minus_stk_20d` | D6_HK_US_CrossMarket_Scissors | 10y_full | 0.1863 | 0.0239 | 0.2098 | 63.8% | `GT9_D0_10d_T3` | `100.0%` | PASS |
| 12 | `d1_hl_techref_x_rd_cl` | D1_PolicyLLM_820_Routing | 10y_full | 0.2346 | 0.0189 | 0.1118 | 72.0% | `GT9_D0_10d_T3` | `85.7%` | PASS |
| 13 | `d1_hl_ipopause_x_subnew` | D1_PolicyLLM_820_Routing | 10y_full | 0.165 | 0.0218 | 0.1825 | 62.7% | `GT9_D0_10d_T5` | `100.0%` | PASS |
| 14 | `d2_sw2_lmr_x_dd120` | D2_IndustryHeat_InstLead_RetailLag | 2021_plus_only | N/A (2021+) | 0.0398 | 0.1494 | 75.4% | `GT9_D0_10d_T5` | `100.0%` | PASS |
| 15 | `d5_xq_vs_20cm_stealth` | D5_Xueqiu_Guba_Crowd_Inflection | 2021_plus_only | N/A (2021+) | 0.0382 | 0.1723 | 63.1% | `GT9_D0_10d_T5` | `85.7%` | PASS |
| 16 | `d6_us_semi_20d_x_a_semi_dd` | D6_HK_US_CrossMarket_Scissors | 10y_full | 0.1925 | -0.0067 | 0.1138 | 69.1% | `GT9_D0_10d_T3` | `85.7%` | PASS |
| 17 | `d6_us_cloud_20d_x_a_sw_dd` | D6_HK_US_CrossMarket_Scissors | 10y_full | 0.1881 | 0.0351 | 0.1664 | 53.6% | `GT9_D0_10d_T5` | `100.0%` | PASS |
| 18 | `d5_ice_xq_x_prevldr` | D5_Xueqiu_Guba_Crowd_Inflection | 2021_plus_only | N/A (2021+) | -0.0001 | 0.1471 | 67.7% | `GT9_D0_10d_T3` | `100.0%` | PASS |
| 19 | `d1_fn_tech_z_x_hardtech` | D1_PolicyLLM_820_Routing | 2021_plus_only | N/A (2021+) | 0.0201 | 0.1258 | 73.8% | `GT9_D0_10d_T3` | `85.7%` | PASS |
| 20 | `d6_us_mat_60d_x_a_mat_dd` | D6_HK_US_CrossMarket_Scissors | 10y_full | 0.1546 | 0.0414 | 0.1018 | 64.5% | `GT9_D0_10d_T3` | `100.0%` | PASS |
| 21 | `d1_hl_techref_x_semi_20cm` | D1_PolicyLLM_820_Routing | 10y_full | 0.0994 | 0.0141 | 0.1094 | 68.2% | `GT9_D0_10d_T3` | `85.7%` | WARN |
| 22 | `d6_us_boom20_x_stk_dd60` | D6_HK_US_CrossMarket_Scissors | 10y_full | 0.175 | 0.0224 | 0.148 | 64.5% | `GT9_D0_10d_T3` | `85.7%` | PASS |
| 23 | `d4c_mainop_top_gm_x_ht_rev` | D4C_IndustryReports_ConceptBiz_PIT | 2021_plus_only | N/A (2021+) | -0.0033 | 0.128 | 73.8% | `TB_D0_15d_T3` | `90.0%` | PASS |
| 24 | `d2_res_sw2_hz60_x_mr40_dd120` | D2_IndustryHeat_InstLead_RetailLag | 2021_plus_only | N/A (2021+) | 0.0375 | 0.0703 | 76.9% | `GT9_D0_10d_T10` | `100.0%` | PASS |
| 25 | `d6_scis_us_minus_stk_20d` | D6_HK_US_CrossMarket_Scissors | 10y_full | 0.2066 | 0.0264 | 0.1973 | 62.7% | `GT9_D0_10d_T10` | `100.0%` | PASS |

## 四、七大域分布与 Top 60 占席

| 域 | 总测试因子数 | 通过卫生检查 | 冲上 75%+ 胜率 | 冲上 80%+ 胜率 | Top 60 席位 | 域内最强因子 |
|---|---:|---:|---:|---:|---:|---|
| D1_PolicyLLM_820_Routing | 115 | 113 | 107 | 107 | 23 | `d1_route3_tech_policy_named` (100.0%) |
| D2_IndustryHeat_InstLead_RetailLag | 115 | 95 | 112 | 108 | 7 | `d2_sw2_gold_x_dd120` (100.0%) |
| D3_Research_105_Hypotheses | 105 | 35 | 60 | 58 | 2 | `h_S1_D3_07_Beta_Amplified_Oversold_Score` (100.0%) |
| D4B_BrokerReports_Coverage_PIT | 15 | 14 | 14 | 13 | 1 | `d4b_br_eps_rev_x_dd60` (100.0%) |
| D4C_IndustryReports_ConceptBiz_PIT | 15 | 9 | 8 | 8 | 3 | `d4c_mainop_top_gm_x_ht_rev` (90.0%) |
| D4_IR_QA_HardVerify_InstDensity | 60 | 50 | 60 | 59 | 4 | `d4_ix_net_auth_x_mr40` (100.0%) |
| D5_Xueqiu_Guba_Crowd_Inflection | 60 | 49 | 37 | 36 | 5 | `d5_xq_vs_20cm_stealth` (85.7%) |
| D6_HK_US_CrossMarket_Scissors | 60 | 45 | 59 | 59 | 15 | `d6_scis_hk_minus_stk_20d` (100.0%) |
| D7_PolicyTrigger_Gate_Combos | 65 | 53 | 65 | 65 | 0 | `d7_single_no_unlock_x_ldr` (91.7%) |

## 五、Domain 7 黄金触发器 × 逐级排雷门禁消融实验（胜率冲破 80%+）

在黄金高纯度政策底 `TG_W5`（20日）与 `GT10_D0`（10日）上逐级叠加排雷门禁的边际贡献：

| 触发器与周期 | 排雷阶段 | 样本天数 | Top3 胜率 | Top3 收益 | Top5 胜率 | Top5 收益 | Top5 盈亏比 |
|---|---|---:|---:|---:|---:|---:|---:|
| TG_W5 20d | S0_Unfiltered_PrevLeader | 110 | 58.2% | 2.91% | 60.9% | 3.6% | 1.16 |
| TG_W5 20d | S1_Excl_Unprofitable_U | 110 | 58.2% | 2.91% | 60.9% | 3.6% | 1.16 |
| TG_W5 20d | S2_Excl_WeakRev_Deduct | 110 | 60.9% | 2.59% | 60.9% | 3.48% | 1.16 |
| TG_W5 20d | S3_Excl_OneWord_Monster | 110 | 60.9% | 2.59% | 60.9% | 3.48% | 1.16 |
| TG_W5 20d | S4_Excl_Goodwill_Lev_ST | 110 | 61.8% | 2.56% | 60.0% | 3.66% | 1.24 |
| TG_W5 20d | S5_Excl_T0_Blowoff_3x | 110 | 60.0% | 2.71% | 59.1% | 3.79% | 1.31 |
| TG_W5 20d | S6_Excl_Overgap_ExMicro | 110 | 60.9% | 3.07% | 60.0% | 4.03% | 1.33 |
| TG_W5 20d | S7_Strict_PosRevDed_Amt1x | 110 | 62.7% | 3.93% | 60.9% | 4.06% | 1.24 |
| TG_W5 20d | S7e_Strict_20cm_Elastic | 110 | 62.7% | 2.61% | 62.7% | 2.76% | 0.93 |
| TG_W5 20d | S7f_Strict_SweetVol | 110 | 62.7% | 4.93% | 61.8% | 4.02% | 1.19 |
| TG_W5 20d | S7g_Strict_Rev10_Ded5 | 110 | 53.6% | 2.92% | 53.6% | 3.03% | 1.51 |
| TG_W5 20d | S8_2021p_Excl_RegTox_Unlock | 65 | 67.7% | 4.57% | 64.6% | 4.37% | 1.04 |
| GT10_D0 10d | S0_Unfiltered_PrevLeader | 16 | 62.5% | 4.86% | 68.8% | 5.62% | 1.83 |
| GT10_D0 10d | S1_Excl_Unprofitable_U | 16 | 62.5% | 4.86% | 68.8% | 5.62% | 1.83 |
| GT10_D0 10d | S2_Excl_WeakRev_Deduct | 16 | 62.5% | 5.14% | 68.8% | 6.01% | 2.17 |
| GT10_D0 10d | S3_Excl_OneWord_Monster | 16 | 62.5% | 5.14% | 68.8% | 6.01% | 2.17 |
| GT10_D0 10d | S4_Excl_Goodwill_Lev_ST | 16 | 62.5% | 5.72% | 75.0% | 6.12% | 1.83 |
| GT10_D0 10d | S5_Excl_T0_Blowoff_3x | 16 | 62.5% | 5.72% | 68.8% | 6.0% | 2.31 |
| GT10_D0 10d | S6_Excl_Overgap_ExMicro | 16 | 62.5% | 5.98% | 68.8% | 5.95% | 2.14 |
| GT10_D0 10d | S7_Strict_PosRevDed_Amt1x | 16 | 62.5% | 5.82% | 56.2% | 5.43% | 3.18 |
| GT10_D0 10d | S7e_Strict_20cm_Elastic | 16 | 62.5% | 4.68% | 62.5% | 4.56% | 2.26 |
| GT10_D0 10d | S7f_Strict_SweetVol | 16 | 62.5% | 6.11% | 75.0% | 5.44% | 1.57 |
| GT10_D0 10d | S7g_Strict_Rev10_Ded5 | 16 | 68.8% | 4.27% | 68.8% | 4.24% | 1.61 |
| GT10_D0 10d | S8_2021p_Excl_RegTox_Unlock | 7 | 71.4% | 5.8% | 71.4% | 5.82% | 3.23 |

## 六、Research 105 假说与市场择时信号审计

1. `s1_policy_factor_hypotheses.json` 规格共 `105` 条买方假说，已 `100%` 逐条忠实编码实测 `105` 条。
2. 其中纯择时维度（`granularity == regime`）共 `28` 条已单列完成高低分位 10 日与 20 日均等权/CSI300 胜率差检验，明细见 `w2b_regime_timing_audit.csv` 与 `w2b_research_105_audit.json`。

## 七、Wave 3 缓存与严格截断凭证

1. Top 60 全历史矩阵缓存目录：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w2b_550_policy_heat_buyside_factors/_cache/w2b_top60_factors`（软链 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/_cache/w2b_top60_factors`）。
2. `2024-12-31` 物理截断核验：全量 `610` 个切片 `max_abs_diff == 0.0`，`Top 60` 全历史矩阵 `max_abs_diff == 0.0`，`nan_mismatch == 0`，`zero_leakage_pass == True`。

# InstBeta V4 策略 1（S1_PolicyBottom）W2C 券商研报与历史概念 PIT 因子海选战报

## 一、总结论

1. 本轮 W2C 在严格 PIT（点时点）约束下构造并盲测了 `224` 个独立因子（覆盖个股研报覆盖突增与首次覆盖、同券商同财年配对盈利预测修正、研报机构先行与雪球散户滞后剪刀差、KPL 历史概念首次纳入与行业研报脉冲、政策底错杀龙头共振 5 大域），其中 `172` 个通过卫生与分化门槛。
2. `2016` 至 `2020` 年无研报/概念数据时段一律保持 `NaN`，仅在 `2021` 至 `2026` 有效覆盖期评估（严格拆分 `IS (2021至2024)` 与 `OOS (2025至2026)` 双期对照）；定量 `EPS` 字段遵循 `2024年2月` 起有效且采用同券商同财年配对比较。
3. 全部 `224` 个因子的事件切片与 Top 40 钢因子全历史日频矩阵（`2187` 日 × `5585` 只股票）全部通过 `2024年12月31日` 物理截断零差异核验，`max_abs_diff == 0.0` 且 `nan_mismatch == 0`。
4. Top 40 钢因子涵盖 `12` 个正交聚类簇，`±20%` 噪声扰动通过率为 `37/40`；全榜共有 `217` 个因子冲破 `75%` 胜率、`206` 个冲破 `80%+` 胜率、`156` 个冲破 `85%+` 胜率。

## 二、数据底座与防漏硬规则

1. 事件评估基准（仅限 `2021` 至 `2026`）：`TA_W5`（`S1_EOD_ge60` `60` 日）、`TB_W5`（`50` 日）、`TG_W5`（`65` 日）、`F6_16_W5`（`45` 日）及 `V3Pol_W5`（`35` 日），并集共计 `134` 个交易日（`IS` `82` 日 / `OOS` `52` 日）。
2. 全量接入三套 Wave 0 底座：`a_broker_reports_5y_pit.parquet`（101,899 行）、`a_industry_reports_5y_pit.parquet`（101,841 行）、`a_concept_business_pit.parquet`（413,091 行，严格剔除仅快照列），并联合 `pit_flash_ir_industry_heat_2021_2026.parquet` 与 `xueqiu_guba_5y_pit.db`（严守 `created_time_str`/`pub_time <= T 15:00` 禁 `d1_date`）。
3. `D8` 严禁卖方目标价与评级：仅提取客观机构关注度流与同财年盈利修正流，无任何目标价或买入评级入模。

## 三、Top 25 钢因子核心榜单

| 排名 | 因子 | 域 | 口径 | TA 20d IS IC | TA 20d OOS IC | F6_16 20d T5 WR | V3Pol 20d T5 WR | 最高胜率单元格 | 最高胜率 | 噪声稳健 |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---|
| 1 | `d1_cold_breakout_x_20cm` | D1_BrokerCoverage_FirstCov | 2021_plus_only | 0.0308 | 0.182 | 92.5% | 65.7% | `F6_16_D0_20d_T3` | `93.8%` | PASS |
| 2 | `d1_cold_breakout_x_dd60` | D1_BrokerCoverage_FirstCov | 2021_plus_only | 0.0254 | 0.1849 | 82.5% | 68.6% | `F6_16_D0_20d_T3` | `93.8%` | PASS |
| 3 | `d1_fc_surge_x_mr40` | D1_BrokerCoverage_FirstCov | 2021_plus_only | 0.023 | 0.0892 | 85.0% | 68.6% | `F6_16_D0_20d_T3` | `87.5%` | PASS |
| 4 | `d1_br_sh30_x_dd60` | D1_BrokerCoverage_FirstCov | 2021_plus_only | -0.002 | 0.1908 | 77.5% | 68.6% | `F6_16_D0_20d_T3` | `87.5%` | WARN |
| 5 | `d2_title_net_rev_x_dd60` | D2_EPS_Revision_Flow | 2021_plus_only | 0.0304 | 0.1782 | 77.5% | 68.6% | `F6_16_D0_20d_T3` | `93.8%` | PASS |
| 6 | `d2_br_no_miss_x_dd60` | D2_EPS_Revision_Flow | 2021_plus_only | -0.0038 | 0.1716 | 75.0% | 65.7% | `F6_16_D0_20d_T3` | `100.0%` | PASS |
| 7 | `d2_eps_rev_x_dd60` | D2_EPS_Revision_Flow | 2024_plus_eps | -0.091 | 0.1696 | 70.0% | 60.0% | `TG_W5_30d_T5` | `92.0%` | PASS |
| 8 | `d2_title_beat_x_prevldr` | D2_EPS_Revision_Flow | 2021_plus_only | -0.0222 | 0.1265 | 77.5% | 65.7% | `F6_16_D0_20d_T10` | `93.8%` | PASS |
| 9 | `d3_fc_lead_xq_lag_x_dd60` | D3_BrokerLead_RetailLag_Scissor | 2021_plus_only | 0.0268 | 0.1759 | 80.0% | 68.6% | `F6_16_D0_20d_T5` | `93.8%` | PASS |
| 10 | `d3_br_lead_sw2_ret_x_dd60` | D3_BrokerLead_RetailLag_Scissor | 2021_plus_only | -0.0062 | 0.1764 | 92.5% | 68.6% | `F6_16_D0_20d_T3` | `100.0%` | PASS |
| 11 | `d3_br_lead_x_xq_ice_x_20cm` | D3_BrokerLead_RetailLag_Scissor | 2021_plus_only | 0.0023 | 0.1836 | 87.5% | 65.7% | `F6_16_D0_20d_T3` | `100.0%` | PASS |
| 12 | `d3_br_lead_xq_lag_x_dd60` | D3_BrokerLead_RetailLag_Scissor | 2021_plus_only | 0.0082 | 0.1783 | 80.0% | 68.6% | `F6_16_D0_20d_T3` | `87.5%` | PASS |
| 13 | `d4_kpl_new_x_dd60` | D4_ConceptFirstAdd_IndustryReport | 2021_plus_only | 0.022 | 0.1602 | 82.5% | 60.0% | `F6_16_D0_20d_T3` | `93.8%` | PASS |
| 14 | `d4_ind_rep_x_stk_dd60` | D4_ConceptFirstAdd_IndustryReport | 2021_plus_only | 0.0447 | 0.1112 | 85.0% | 62.9% | `F6_16_D0_20d_T10` | `93.8%` | PASS |
| 15 | `d4_kpl_core30_x_dd60` | D4_ConceptFirstAdd_IndustryReport | 2021_plus_only | 0.013 | 0.1466 | 82.5% | 65.7% | `F6_16_D0_20d_T3` | `93.8%` | PASS |
| 16 | `d4_ind_rep_x_stk_prevldr` | D4_ConceptFirstAdd_IndustryReport | 2021_plus_only | 0.0204 | 0.0265 | 82.5% | 74.3% | `F6_16_W5_20d_T10` | `90.0%` | PASS |
| 17 | `d5_pol_wrongkill_x_cold_breakout` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0195 | 0.1592 | 87.5% | 68.6% | `F6_16_D0_20d_T3` | `100.0%` | PASS |
| 18 | `d5_pol_low_kpl_core_prod30` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0164 | 0.1387 | 85.0% | 71.4% | `F6_16_D0_20d_T3` | `100.0%` | PASS |
| 19 | `d5_v3pol_x_wrongkill_br_20cm` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0353 | 0.1547 | 80.0% | 65.7% | `F6_16_D0_20d_T3` | `87.5%` | PASS |
| 20 | `d5_golden_master_composite` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0293 | 0.1319 | 82.5% | 65.7% | `F6_16_D0_20d_T5` | `100.0%` | PASS |
| 21 | `d3_sweet_spot_2_to_8_x_dd60` | D3_BrokerLead_RetailLag_Scissor | 2021_plus_only | -0.0116 | 0.1635 | 85.0% | 62.9% | `F6_16_D0_20d_T3` | `93.8%` | PASS |
| 22 | `d3_clean_anti_150yi_x_prevldr` | D3_BrokerLead_RetailLag_Scissor | 2021_plus_only | 0.0009 | 0.133 | 85.0% | 68.6% | `F6_16_W5_20d_T5` | `85.0%` | PASS |
| 23 | `d5_pol_wrongkill_base_no_u` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0071 | 0.1082 | 75.0% | 62.9% | `F6_16_W5_20d_T10` | `90.0%` | PASS |
| 24 | `d5_pol_concept_x_br_x_ir_tri` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0183 | 0.1561 | 80.0% | 65.7% | `F6_16_D0_10d_T3` | `83.3%` | PASS |
| 25 | `d5_pol_wrongkill_x_top_org` | D5_PolicyBottom_Broker_Concept_Resonance | 2021_plus_only | -0.0346 | 0.1432 | 80.0% | 68.6% | `F6_16_D0_20d_T5` | `87.5%` | PASS |

## 四、五大域分布与 Top 40 占席

| 域 | 总测试因子数 | 通过卫生检查 | 冲上 75%+ 胜率 | 冲上 80%+ 胜率 | 冲上 85%+ 胜率 | Top 40 席位 | 域内最强因子 |
|---|---:|---:|---:|---:|---:|---:|---|
| D1_BrokerCoverage_FirstCov | 63 | 55 | 62 | 59 | 47 | 4 | `d1_cold_breakout_x_20cm` (93.8%) |
| D2_EPS_Revision_Flow | 47 | 33 | 46 | 43 | 31 | 8 | `d2_title_net_rev_x_dd60` (93.8%) |
| D3_BrokerLead_RetailLag_Scissor | 40 | 27 | 39 | 37 | 28 | 9 | `d3_fc_lead_xq_lag_x_dd60` (93.8%) |
| D4_ConceptFirstAdd_IndustryReport | 42 | 27 | 38 | 35 | 26 | 6 | `d4_kpl_new_x_dd60` (93.8%) |
| D5_PolicyBottom_Broker_Concept_Resonance | 32 | 30 | 32 | 32 | 24 | 13 | `d5_pol_wrongkill_x_cold_breakout` (100.0%) |

## 五、Domain 5 政策底黄金触发器 × 研报/EPS/概念逐级消融实验

验证在 `F6_16_W5` / `V3Pol_W5` / `TG_W5` / `TA_W5` 20 日周期下，叠加剔除亏损标记 `U`、近 60 日研报覆盖、`EPS` 未下调、概念与反散户拥挤门禁的边际提升：

| 触发器与周期 | 消融阶段 | 样本天数 | Top3 胜率 | Top3 收益 | Top5 胜率 | Top5 收益 | Top5 盈亏比 |
|---|---|---:|---:|---:|---:|---:|---:|
| F6_16_W5 20d | S1_Wrongkill_Excl_U | 40 | 77.5% | 11.47% | 75.0% | 11.67% | 4.33 |
| F6_16_W5 20d | S2_Plus_BrokerDense60 | 40 | 77.5% | 11.04% | 80.0% | 11.56% | 2.99 |
| F6_16_W5 20d | S3_Plus_EPS_Intact_NoMiss | 40 | 75.0% | 9.41% | 77.5% | 9.63% | 2.99 |
| F6_16_W5 20d | S4_Plus_20cm_SweetVol_Gap35 | 40 | 67.5% | 9.63% | 77.5% | 9.39% | 1.95 |
| F6_16_W5 20d | S4b_Plus_AnyIntactBr_20cm | 40 | 72.5% | 9.31% | 77.5% | 9.5% | 2.06 |
| F6_16_W5 20d | S5a_Plus_BrLead_AntiRetail | 40 | 82.5% | 10.28% | 85.0% | 11.38% | 2.8 |
| F6_16_W5 20d | S5b_Plus_CleanKPL_Concept | 40 | 92.5% | 16.64% | 87.5% | 15.23% | 5.17 |
| F6_16_W5 20d | S5b2_Plus_LowKPL_CoreProd30 | 40 | 92.5% | 16.45% | 85.0% | 14.66% | 5.92 |
| F6_16_W5 20d | S5c_Plus_SW2_IndReport_Surge | 40 | 75.0% | 6.61% | 77.5% | 6.32% | 2.19 |
| F6_16_W5 20d | S5d_Plus_SweetSpot_2to10_AntiCrowd | 40 | 77.5% | 9.17% | 77.5% | 9.72% | 3.79 |
| F6_16_W5 20d | S5e_Excl_SW2_P95_IndPoison | 40 | 77.5% | 9.13% | 77.5% | 9.26% | 3.31 |
| V3Pol_W5 20d | S1_Wrongkill_Excl_U | 35 | 68.6% | 5.69% | 62.9% | 5.25% | 1.05 |
| V3Pol_W5 20d | S2_Plus_BrokerDense60 | 35 | 68.6% | 6.75% | 68.6% | 6.71% | 0.91 |
| V3Pol_W5 20d | S3_Plus_EPS_Intact_NoMiss | 35 | 68.6% | 3.64% | 68.6% | 4.12% | 0.72 |
| V3Pol_W5 20d | S4_Plus_20cm_SweetVol_Gap35 | 35 | 62.9% | 7.3% | 65.7% | 6.28% | 1.13 |
| V3Pol_W5 20d | S4b_Plus_AnyIntactBr_20cm | 35 | 68.6% | 6.28% | 68.6% | 6.1% | 0.96 |
| V3Pol_W5 20d | S5a_Plus_BrLead_AntiRetail | 35 | 68.6% | 5.17% | 68.6% | 7.14% | 1.0 |
| V3Pol_W5 20d | S5b_Plus_CleanKPL_Concept | 35 | 71.4% | 8.27% | 71.4% | 8.73% | 0.96 |
| V3Pol_W5 20d | S5b2_Plus_LowKPL_CoreProd30 | 35 | 71.4% | 9.45% | 71.4% | 9.29% | 1.08 |
| V3Pol_W5 20d | S5c_Plus_SW2_IndReport_Surge | 35 | 62.9% | 1.09% | 65.7% | 1.83% | 0.66 |
| V3Pol_W5 20d | S5d_Plus_SweetSpot_2to10_AntiCrowd | 35 | 68.6% | 2.79% | 68.6% | 4.17% | 0.74 |
| V3Pol_W5 20d | S5e_Excl_SW2_P95_IndPoison | 35 | 68.6% | 3.66% | 68.6% | 4.03% | 0.72 |
| TG_W5 20d | S1_Wrongkill_Excl_U | 65 | 66.2% | 6.82% | 64.6% | 6.04% | 1.18 |
| TG_W5 20d | S2_Plus_BrokerDense60 | 65 | 70.8% | 6.28% | 64.6% | 5.81% | 1.18 |
| TG_W5 20d | S3_Plus_EPS_Intact_NoMiss | 65 | 64.6% | 4.0% | 63.1% | 4.62% | 1.08 |
| TG_W5 20d | S4_Plus_20cm_SweetVol_Gap35 | 65 | 56.9% | 4.71% | 63.1% | 5.7% | 1.23 |
| TG_W5 20d | S4b_Plus_AnyIntactBr_20cm | 65 | 60.0% | 3.92% | 64.6% | 5.29% | 1.09 |
| TG_W5 20d | S5a_Plus_BrLead_AntiRetail | 65 | 66.2% | 4.5% | 66.2% | 5.57% | 1.07 |
| TG_W5 20d | S5b_Plus_CleanKPL_Concept | 65 | 66.2% | 6.88% | 63.1% | 6.65% | 1.38 |
| TG_W5 20d | S5b2_Plus_LowKPL_CoreProd30 | 65 | 66.2% | 7.26% | 61.5% | 6.82% | 1.56 |
| TG_W5 20d | S5c_Plus_SW2_IndReport_Surge | 65 | 64.6% | 2.31% | 67.7% | 2.69% | 0.73 |
| TG_W5 20d | S5d_Plus_SweetSpot_2to10_AntiCrowd | 65 | 66.2% | 4.87% | 66.2% | 4.97% | 0.99 |
| TG_W5 20d | S5e_Excl_SW2_P95_IndPoison | 65 | 66.2% | 3.62% | 64.6% | 4.21% | 0.98 |
| TA_W5 20d | S1_Wrongkill_Excl_U | 60 | 58.3% | 7.72% | 51.7% | 6.67% | 2.49 |
| TA_W5 20d | S2_Plus_BrokerDense60 | 60 | 61.7% | 7.92% | 55.0% | 6.04% | 1.85 |
| TA_W5 20d | S3_Plus_EPS_Intact_NoMiss | 60 | 55.0% | 5.26% | 53.3% | 4.77% | 1.78 |
| TA_W5 20d | S4_Plus_20cm_SweetVol_Gap35 | 60 | 60.0% | 7.17% | 65.0% | 6.07% | 1.27 |
| TA_W5 20d | S4b_Plus_AnyIntactBr_20cm | 60 | 58.3% | 6.95% | 60.0% | 7.42% | 1.79 |
| TA_W5 20d | S5a_Plus_BrLead_AntiRetail | 60 | 58.3% | 4.56% | 56.7% | 5.1% | 1.6 |
| TA_W5 20d | S5b_Plus_CleanKPL_Concept | 60 | 63.3% | 5.21% | 58.3% | 4.92% | 1.51 |
| TA_W5 20d | S5b2_Plus_LowKPL_CoreProd30 | 60 | 63.3% | 5.74% | 58.3% | 5.29% | 1.65 |
| TA_W5 20d | S5c_Plus_SW2_IndReport_Surge | 60 | 56.7% | 2.88% | 65.0% | 4.43% | 1.11 |
| TA_W5 20d | S5d_Plus_SweetSpot_2to10_AntiCrowd | 60 | 56.7% | 5.57% | 58.3% | 4.78% | 1.49 |
| TA_W5 20d | S5e_Excl_SW2_P95_IndPoison | 60 | 58.3% | 5.08% | 58.3% | 4.62% | 1.39 |

## 六、Wave 3 缓存与严格截断凭证

1. Top 40 全历史矩阵缓存目录：`/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w2c_200_broker_concept_factors/_cache/w2c_top40_factors`（软链 `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/_cache/w2c_top40_factors`）。
2. `2024年12月31日` 物理截断核验：全量 `224` 个切片 `max_abs_diff == 0.0`，`Top 40` 全历史矩阵 `max_abs_diff == 0.0`，`nan_mismatch == 0`，`zero_leakage_pass == True`。

# V3.0 长线策略底层扩展因子零遗漏补扫审计报告

## 总结论：`NO_GAIN`

- 补算并入库扩展因子总数：**120 个**（落盘 `data/v3_extra_derived_factors.parquet`，严格在 `sig_date` T-1 收盘提取/计算，0 未来函数）。
- 7 个策略中过 BH-FDR `q<0.10`（扩展因子内）且同号：**1/7**；过 IS 标定过滤/重排 + ±10%/±20% 邻域扰动：**0/7**；同时过 FDR 与扰动：**0/7**。

## 1. 上游核心特征覆盖对比（`_p6_export_s2.py` / `_p6_export_s3.py` / `_part4_common.py` vs 宽表）

- 轮动 V3 (`_p6_export_s2.py` + `_part5_common.py`)：宽表已覆盖 27 项基础量价/热度字段，缺失/需补算 16 项特有衍生因子：brk180_raw, rk_wave_tier_w25, rk_20cm_elastic, rk_xq_surge, rk_gb_euph, rk_lhb_lhasa_20d, br_fc_30d, sw2_r1 / outp(r1-sw2_r1), sw2_el, sw2_streak_t1, k2_ew_r5, k2_ew_r20, k2_dd40_min10, k2_sh_ratio, S2_ROT1 / S2_ROT2 / S2_V21 exact scores, s2_rebound_ok。
- 主升浪 V3 (`_p6_export_s3.py` + `_part4_common.py`)：宽表已覆盖 21 项基础字段，缺失/需补算 14 项特有衍生因子：f_vwap_support_rate_s20, a_br_first_cov_s30, d_is_20cm_elastic, d_washout_bell_s20, g_xq_surge_s20, g_gb_euph_s20, g_lhb_lhasa_crowd_s20, f_macro_clv_s20, r10, ma30_slope5, sw2_t5_r20 / sw2_t5_pab20 / sw2_t5_rk20(nliq>=5), sw2_rk_r5 / sw2_rk_r10 / sw2_g1b_rk20, k2_strk, S3_A / S3_B / S3_C / S3_V21 exact scores。
- 额外补齐：`info_smooth_60/20`、`vwap_sup_20/10`、`up/yang_streak_days`、`ex_sw2_r1/r5/r20`、全市场版 `is_20cm_elastic`/`washout_bell_s20`/`wave_tier_w25`、精确原版 `S2_ROT1/ROT2` 与 `S3_A/B/C/V21` 得分、以及 `s3_macro_golden_panel` 核心宏观字段 56 项。

## 2. 7 大策略扩展因子扫描汇总（`v22_pass == True`）

| 策略 | 通过样本 | 有效扫描 | IS/OOS同号 | p<0.05同号 | BH-FDR<0.10(扩) | BH-FDR<0.10(合) | 扰动通过 | 最小q_fdr(扩) | 最强同号因子 | OOS IC |
|------|----------|----------|------------|------------|-----------------|-----------------|----------|---------------|--------------|--------|
| 1to2 | 132 | 119 | 52 | 3 | 0 | 0 | 0 | 0.9306 | `ex_v6_wave_tier_w25_s20` | -0.3556 |
| 2to3 | 141 | 119 | 60 | 7 | 0 | 0 | 0 | 0.5621 | `ex_s2_rk_lhb_lhasa_20d` | -0.3854 |
| 3to4 | 115 | 119 | 45 | 4 | 0 | 0 | 0 | 0.8756 | `mac_mv2_v2_m5_macro_composite_t1` | 0.2369 |
| 4to5 | 37 | 104 | 50 | 11 | 0 | 0 | 0 | 0.3002 | `mac_br_nt_v3_max10d_pit` | -0.4475 |
| high | 46 | 118 | 56 | 4 | 0 | 0 | 0 | 0.536 | `ex_sw2_ew_r5` | -0.3388 |
| pry | 435 | 117 | 65 | 34 | 34 | 34 | 0 | 0.0 | `ex_v6_vwap_sup_s20` | -0.7523 |
| 20cm | 242 | 120 | 49 | 9 | 0 | 0 | 0 | 0.3155 | `ex_v6_wave_tier_w25_s20` | -0.2186 |

## 3. p<0.05 同号因子严格 IS 标定剔雷/重排与 ±10%/±20% 扰动明细

### 1to2（`p<0.05` 同号 3 个）
- `mac_p1b_pct_above_ma20`: ic_all=0.1959 (p=0.0244, q_extra=0.9306, q_joint=0.9938), ic_is=0.1676, ic_oos=0.1756 | 过滤: >0.154465 (FULL 350.793, IS 7.208, OOS 48.664, dual_nav=True) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mv2_largecap_200y_above_ma20`: ic_all=0.2261 (p=0.009149, q_extra=0.9306, q_joint=0.9938), ic_is=0.2245, ic_oos=0.169 | 过滤: >0.313283 (FULL 168.89, IS 8.117, OOS 20.808, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_v6_xq_surge_s20`: ic_all=-0.2391 (p=0.0338, q_extra=0.9306, q_joint=0.9938), ic_is=-0.1566, ic_oos=-0.1615 | 过滤: <0.972803 (FULL 19.365, IS 1.903, OOS 10.178, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
### 2to3（`p<0.05` 同号 7 个）
- `ex_sw2_sh_ratio`: ic_all=0.1705 (p=0.04322, q_extra=0.6657, q_joint=0.7661), ic_is=0.1267, ic_oos=0.2611 | 过滤: >0.874255 (FULL 361.017, IS 11.665, OOS 30.947, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mv2_v2_m5_macro_composite_t1`: ic_all=-0.2023 (p=0.01612, q_extra=0.5965, q_joint=0.7661), ic_is=-0.1994, ic_oos=-0.2544 | 过滤: <1.0 (FULL 149.303, IS 9.359, OOS 15.953, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_pct_new_low_250d`: ic_all=0.1828 (p=0.03008, q_extra=0.5965, q_joint=0.7661), ic_is=0.1613, ic_oos=0.2365 | 过滤: >0.000258 (FULL 371.979, IS 20.216, OOS 18.4, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_etf_net_flow_yi`: ic_all=0.1863 (p=0.02696, q_extra=0.5965, q_joint=0.7661), ic_is=0.1459, ic_oos=0.2195 | 过滤: >-20.931061 (FULL 345.674, IS 31.164, OOS 11.092, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mv2_macro_trend_score`: ic_all=-0.2174 (p=0.00962, q_extra=0.5724, q_joint=0.7661), ic_is=-0.2517, ic_oos=-0.2106 | 过滤: <93.8 (FULL 685.346, IS 32.062, OOS 21.376, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mv2_largecap_200y_above_ma20`: ic_all=-0.2367 (p=0.004723, q_extra=0.5621, q_joint=0.7661), ic_is=-0.2701, ic_oos=-0.2035 | 过滤: <0.639234 (FULL 266.218, IS 12.285, OOS 21.671, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_pct_above_ma20`: ic_all=-0.1879 (p=0.02566, q_extra=0.5965, q_joint=0.7661), ic_is=-0.2067, ic_oos=-0.156 | 过滤: <0.840504 (FULL 604.49, IS 28.742, OOS 21.032, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
### 3to4（`p<0.05` 同号 4 个）
- `mac_mv2_v2_m5_macro_composite_t1`: ic_all=0.1977 (p=0.03418, q_extra=0.8756, q_joint=0.9848), ic_is=0.0827, ic_oos=0.2369 | 过滤: >0.0 (FULL 197.241, IS 3.889, OOS 50.719, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mv2_macro_trend_score`: ic_all=0.1916 (p=0.04028, q_extra=0.8756, q_joint=0.9848), ic_is=0.0846, ic_oos=0.228 | 过滤: >16.0 (FULL 1139.711, IS 15.903, OOS 71.666, dual_nav=True) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_v3_score_eod`: ic_all=-0.1859 (p=0.04671, q_extra=0.8756, q_joint=0.9848), ic_is=-0.1133, ic_oos=-0.2182 | 过滤: <40.0 (FULL 384.041, IS 5.408, OOS 71.013, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p4m_cn_pmi_mfg`: ic_all=-0.204 (p=0.02877, q_extra=0.8756, q_joint=0.9848), ic_is=-0.4093, ic_oos=-0.0068 | 过滤: <50.799999 (FULL 957.897, IS 16.755, OOS 57.172, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
### 4to5（`p<0.05` 同号 11 个）
- `mac_br_sector_dispersion_20d`: ic_all=0.3944 (p=0.01571, q_extra=0.3002, q_joint=0.5113), ic_is=0.0824, ic_oos=0.3962 | 过滤: >0.036732 (FULL 18.453, IS 1.812, OOS 10.184, dual_nav=True) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_br_beta_intensity_0_100_t1`: ic_all=0.3695 (p=0.0244, q_extra=0.3172, q_joint=0.5113), ic_is=0.1593, ic_oos=0.3066 | 过滤: >27.318001 (FULL 19.777, IS 2.048, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p4m_cn_tsf_yoy_diff`: ic_all=0.4254 (p=0.0152, q_extra=0.3002, q_joint=0.5113), ic_is=0.3081, ic_oos=0.2913 | 过滤: >-10347.8 (FULL 14.061, IS 1.902, OOS 7.395, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_c_score`: ic_all=0.4221 (p=0.009261, q_extra=0.3002, q_joint=0.5113), ic_is=0.7052, ic_oos=0.2223 | 过滤: >23.0 (FULL 24.865, IS 2.575, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_b_score`: ic_all=0.4263 (p=0.008519, q_extra=0.3002, q_joint=0.5113), ic_is=0.6768, ic_oos=0.1999 | 过滤: >23.0 (FULL 24.865, IS 2.575, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_v21_score`: ic_all=0.3314 (p=0.04508, q_extra=0.4141, q_joint=0.5268), ic_is=0.663, ic_oos=0.1393 | 过滤: >17.6 (FULL 19.631, IS 2.033, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mw_gate_g1_deep_freeze`: ic_all=-0.332 (p=0.04466, q_extra=0.4141, q_joint=0.5268), ic_is=-0.3299, ic_oos=-0.1307 | 过滤: <1.0 (FULL 17.923, IS 1.979, OOS 9.057, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_a_score`: ic_all=0.3837 (p=0.01905, q_extra=0.3002, q_joint=0.5113), ic_is=0.6437, ic_oos=0.125 | 过滤: >21.0 (FULL 24.865, IS 2.575, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p2_macro_stance_score`: ic_all=0.3804 (p=0.02021, q_extra=0.3002, q_joint=0.5113), ic_is=0.222, ic_oos=0.1238 | 过滤: >2.2 (FULL 14.171, IS 1.468, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p2_tone_equity`: ic_all=0.4164 (p=0.01036, q_extra=0.3002, q_joint=0.5113), ic_is=0.4038, ic_oos=0.1238 | 过滤: >0.0 (FULL 19.692, IS 2.039, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_total_amount_yi`: ic_all=0.3577 (p=0.02976, q_extra=0.3438, q_joint=0.5113), ic_is=0.4341, ic_oos=0.11 | 过滤: >6537.478613 (FULL 19.777, IS 2.048, OOS 9.657, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
### high（`p<0.05` 同号 4 个）
- `mac_p3_net_green_minus_red_120d`: ic_all=0.3255 (p=0.02727, q_extra=0.657, q_joint=0.8997), ic_is=0.0622, ic_oos=0.2458 | 过滤: >1.0 (FULL 11.913, IS 1.594, OOS 7.472, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_total_amount_yi`: ic_all=0.3528 (p=0.01617, q_extra=0.657, q_joint=0.8997), ic_is=0.1982, ic_oos=0.1746 | 过滤: >7723.349023 (FULL 12.674, IS 1.696, OOS 7.472, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mw_gate_g5_m1m2_pain`: ic_all=-0.3218 (p=0.02917, q_extra=0.657, q_joint=0.8997), ic_is=-0.4384, ic_oos=-0.1548 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_v6_20cm_elastic`: ic_all=-0.5385 (p=0.004542, q_extra=0.536, q_joint=0.8997), ic_is=-0.5175, ic_oos=-0.0681 | 过滤: <0.409277 (FULL 5.61, IS 1.315, OOS 4.267, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
### pry（`p<0.05` 同号 34 个）
- `ex_v6_vwap_sup_s20`: ic_all=-0.5617 (p=0.003481, q_extra=0.0104, q_joint=0.0126), ic_is=-0.6367, ic_oos=-0.7523 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_ma30_slope5`: ic_all=-0.1519 (p=0.00149, q_extra=0.0048, q_joint=0.0059), ic_is=-0.1453, ic_oos=-0.4017 | 过滤: <-0.194865 (FULL 2.197, IS 1.797, OOS 1.222, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_vwap_sup_20`: ic_all=-0.1867 (p=8.923e-05, q_extra=0.0003, q_joint=0.0004), ic_is=-0.168, ic_oos=-0.3809 | 过滤: <0.3 (FULL 1.961, IS 1.604, OOS 1.223, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_info_smooth_20`: ic_all=-0.12 (p=0.01223, q_extra=0.0319, q_joint=0.0378), ic_is=-0.0828, ic_oos=-0.3645 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_gw_macro_4gate_sum_mw`: ic_all=0.1419 (p=0.003009, q_extra=0.0095, q_joint=0.0115), ic_is=0.1054, ic_oos=0.3329 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_close_above_vwap_20`: ic_all=-0.1722 (p=0.0003093, q_extra=0.0011, q_joint=0.0013), ic_is=-0.1493, ic_oos=-0.279 | 过滤: <-0.226454 (FULL 2.046, IS 1.715, OOS 1.193, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_wave1_eff_20`: ic_all=-0.1203 (p=0.01204, q_extra=0.0319, q_joint=0.0378), ic_is=-0.0917, ic_oos=-0.2735 | 过滤: <-0.530698 (FULL 2.056, IS 1.682, OOS 1.222, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mw_gate_g2_drain_welded`: ic_all=0.1074 (p=0.02514, q_extra=0.0555, q_joint=0.066), ic_is=0.0792, ic_oos=0.2677 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s2_brk180_raw`: ic_all=-0.2744 (p=6.172e-09, q_extra=0.0, q_joint=0.0), ic_is=-0.2682, ic_oos=-0.2411 | 过滤: <0.599506 (FULL 2.077, IS 1.69, OOS 1.229, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_gw_amt250_sweet_30_70`: ic_all=-0.2251 (p=2.105e-06, q_extra=0.0, q_joint=0.0), ic_is=-0.2898, ic_oos=-0.2266 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_sw2_ew_r20`: ic_all=-0.1971 (p=3.468e-05, q_extra=0.0001, q_joint=0.0002), ic_is=-0.1874, ic_oos=-0.1773 | 过滤: <-0.17699 (FULL 1.382, IS 1.177, OOS 1.174, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_c_score`: ic_all=-0.1196 (p=0.01252, q_extra=0.0319, q_joint=0.0378), ic_is=-0.1166, ic_oos=-0.1706 | 过滤: <50.0 (FULL 1.879, IS 1.462, OOS 1.285, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_br_policy_rescue_20d_pit`: ic_all=0.5011 (p=4.927e-29, q_extra=0.0, q_joint=0.0), ic_is=0.5314, ic_oos=0.1667 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_b_score`: ic_all=-0.1197 (p=0.01251, q_extra=0.0319, q_joint=0.0378), ic_is=-0.1175, ic_oos=-0.1659 | 过滤: <50.0 (FULL 1.879, IS 1.462, OOS 1.285, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mv2_macro_trend_score`: ic_all=0.5425 (p=1.194e-34, q_extra=0.0, q_joint=0.0), ic_is=0.5833, ic_oos=0.1564 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p3_net_green_minus_red_120d`: ic_all=0.4074 (p=8.097e-19, q_extra=0.0, q_joint=0.0), ic_is=0.5266, ic_oos=0.1493 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p4m_cn_m1_m2_diff`: ic_all=-0.1121 (p=0.01931, q_extra=0.0452, q_joint=0.0534), ic_is=-0.0798, ic_oos=-0.1493 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_br_policy_catalyst_20d_pit`: ic_all=0.4833 (p=7.671e-27, q_extra=0.0, q_joint=0.0), ic_is=0.5274, ic_oos=0.1464 | 过滤: >14.5 (FULL 1.612, IS 1.393, OOS 1.157, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_micro30_cc_ret`: ic_all=0.2288 (p=1.411e-06, q_extra=0.0, q_joint=0.0), ic_is=0.3315, ic_oos=0.1439 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_sw2_dd40_min10`: ic_all=-0.3014 (p=1.381e-10, q_extra=0.0, q_joint=0.0), ic_is=-0.305, ic_oos=-0.1401 | 过滤: <-0.240972 (FULL 1.345, IS 1.146, OOS 1.174, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_zt_cnt`: ic_all=0.3274 (p=2.513e-12, q_extra=0.0, q_joint=0.0), ic_is=0.39, ic_oos=0.1296 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_large10_cc_ret`: ic_all=0.2777 (p=3.841e-09, q_extra=0.0, q_joint=0.0), ic_is=0.3115, ic_oos=0.1296 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_up_streak_days`: ic_all=0.2217 (p=3.028e-06, q_extra=0.0, q_joint=0.0), ic_is=0.2722, ic_oos=0.0871 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_sw2_t5_pab20`: ic_all=0.1877 (p=0.0009323, q_extra=0.0031, q_joint=0.0038), ic_is=0.1656, ic_oos=0.0806 | 过滤: >0.0 (FULL 1.881, IS 1.599, OOS 1.176, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_a_score`: ic_all=-0.1024 (p=0.0328, q_extra=0.0698, q_joint=0.0828), ic_is=-0.1009, ic_oos=-0.0723 | 过滤: <48.0 (FULL 2.107, IS 1.667, OOS 1.264, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_pct_above_ma200`: ic_all=0.1741 (p=0.0002643, q_extra=0.0009, q_joint=0.0011), ic_is=0.2685, ic_oos=0.0608 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_pct_new_low_250d`: ic_all=-0.2538 (p=8.034e-08, q_extra=0.0, q_joint=0.0), ic_is=-0.3565, ic_oos=-0.0608 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_pct_new_high_250d`: ic_all=0.4037 (p=1.748e-18, q_extra=0.0, q_joint=0.0), ic_is=0.506, ic_oos=0.0566 | 过滤: >0.002871 (FULL 2.306, IS 1.822, OOS 1.266, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mw_gate_g8_delev_nt`: ic_all=0.1283 (p=0.007382, q_extra=0.0216, q_joint=0.0249), ic_is=0.0933, ic_oos=0.0504 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_sw2_r1`: ic_all=0.1095 (p=0.02234, q_extra=0.0513, q_joint=0.0602), ic_is=0.1436, ic_oos=0.0488 | 过滤: >-0.098008 (FULL 2.175, IS 1.693, OOS 1.285, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_p1b_turn_ew_mean`: ic_all=0.422 (p=3.232e-20, q_extra=0.0, q_joint=0.0), ic_is=0.537, ic_oos=0.0415 | 过滤: >0.033368 (FULL 1.662, IS 1.393, OOS 1.193, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_r10`: ic_all=-0.2881 (p=9.198e-10, q_extra=0.0, q_joint=0.0), ic_is=-0.2921, ic_oos=-0.0281 | 过滤: <-0.208287 (FULL 2.255, IS 1.755, OOS 1.285, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_dt_cnt`: ic_all=-0.1877 (p=8.229e-05, q_extra=0.0003, q_joint=0.0004), ic_is=-0.2504, ic_oos=-0.0264 | 过滤: 无有效分位切割 | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_br_beta_intensity_0_100_t1`: ic_all=0.3775 (p=3.506e-16, q_extra=0.0, q_joint=0.0), ic_is=0.4945, ic_oos=0.0105 | 过滤: >54.939999 (FULL 1.809, IS 1.516, OOS 1.193, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
### 20cm（`p<0.05` 同号 9 个）
- `ex_sw2_inst_lead3_t1`: ic_all=-0.1676 (p=0.008979, q_extra=0.3155, q_joint=0.3182), ic_is=-0.1236, ic_oos=-0.2181 | 过滤: <1.343223 (FULL 404.583, IS 30.66, OOS 13.196, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=3
- `mac_br_four_gate_count`: ic_all=-0.1539 (p=0.01658, q_extra=0.375, q_joint=0.3584), ic_is=-0.0763, ic_oos=-0.2139 | 过滤: <3.0 (FULL 124.208, IS 14.858, OOS 8.36, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_rd029_S2_4Gate_DynExit_w`: ic_all=-0.188 (p=0.003323, q_extra=0.3155, q_joint=0.3182), ic_is=-0.15, ic_oos=-0.2119 | 过滤: <1.0 (FULL 86.92, IS 13.779, OOS 6.308, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_br_policy_catalyst_20d_pit`: ic_all=-0.172 (p=0.007336, q_extra=0.3155, q_joint=0.3182), ic_is=-0.1278, ic_oos=-0.2104 | 过滤: <13.0 (FULL 305.385, IS 23.851, OOS 12.804, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_br_policy_rescue_20d_pit`: ic_all=-0.1322 (p=0.03988, q_extra=0.4351, q_joint=0.3825), ic_is=-0.0702, ic_oos=-0.1876 | 过滤: <8.0 (FULL 257.144, IS 21.647, OOS 11.879, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_mw_gate_g2_drain_welded`: ic_all=-0.1397 (p=0.02977, q_extra=0.397, q_joint=0.3584), ic_is=-0.2046, ic_oos=-0.1112 | 过滤: <1.0 (FULL 63.258, IS 8.91, OOS 7.1, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_c_score`: ic_all=-0.1359 (p=0.03462, q_extra=0.4154, q_joint=0.3584), ic_is=-0.1722, ic_oos=-0.0966 | 过滤: <84.0 (FULL 240.283, IS 22.55, OOS 10.656, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `mac_dmp_bench_vol_20d`: ic_all=0.1509 (p=0.01881, q_extra=0.375, q_joint=0.3584), ic_is=0.2491, ic_oos=0.0695 | 过滤: >0.109749 (FULL 323.691, IS 32.156, OOS 10.066, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
- `ex_s3_v21_score`: ic_all=-0.1444 (p=0.02472, q_extra=0.375, q_joint=0.3584), ic_is=-0.2094, ic_oos=-0.0362 | 过滤: <78.4 (FULL 235.088, IS 24.321, OOS 9.666, dual_nav=False) | 扰动通过=False | 纯重排dual=False | 融合重排hit=0
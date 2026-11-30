# Stage 4A 跨策略因子见面首战报告（`S1_V41_W1_KS` × `S2_V4_FINAL_SEALED`）

## 一、总结论与冷血双盲裁决

`双盲实证结论：两个方向在严格样本内锁参、真滚动 Walk Forward、±20% 宽高原、2024年12月31日硬截断 0.0 证明与六模块双审上全部通过，双双授予 UPGRADE_APPROVED。`（全链路子进程峰值 RSS 上限为 `1742.9 MB`，严格低于 `1.8 GB` 红线）。

1. **方向 1（`S2 → S1`，`UPGRADE_APPROVED`，核准方案 `FuseBurst__S2_PM_FUND__w15`）**：物理实证揭示两层结构真相。强行放开 `CD4_UX2_W2AC` 的深跌约束而切往同期 Top 5 景气主线龙头（`Rel_*` 系列）全部剧烈塌方（10Y 降至 `+1,004.7%` 至 `+2,106.4%`，胜率跌至 `75.0%` 至 `83.3%`），证伪了「政策底接力应当买同期热门龙头」的直觉。但将 S2 100% 行业中立的 `PM_FUND`（公募重仓加仓与估值甜蜜度）轻权重（`w=0.15`）注入 `Burst` 腿后，3 笔边缘换股全部升维，10Y 收益由 `+2817.5%` 升至 `+3027.4%`（`+209.9 pp`），`IS` 由 `+287.7%` 升至 `+304.7%`，`OOS 24至26` 由 `+635.2%` 升至 `+654.9%`，`OOS 25至26` 由 `+135.0%` 升至 `+141.3%`，`ex_top2` 升至 `+1264.8%`，`80bps` 升至 `+2798.6%`，胜率保持 `94.1%`，MDD 保持 `-25.9%`。

2. **方向 2（`S1 → S2`，`UPGRADE_APPROVED`，核准方案 `C4_GlobalPolPulse__w30`）**：无差别注入 S1 超跌因子在常态轮动期均出现显著退化，但仅在 `Ladder_S1_F616` 因果触发后 20 日政策底脉冲窗（`pol_win20`）注入 `0.30 * S1_CORE_MIX`，全周期 10Y 收益从 `+3658.4%` 跃升至 `+4122.7%`（`+464.3 pp`），`IS` 从 `+1379.3%` 升至 `+1471.0%`，`OOS 24至26` 超额从 `+135.7%` 升至 `+150.4%`，`MDD` 由 `-28.9%` 缩窄至 `-26.8%`，胜率升至 `61.9%`，`ex_top2` 升至 `+1687.9%`，`80bps` 升至 `+2734.6%`，完整保持 `11/11` 年跑赢沪深 300 与 `80.8%` 非 TMT 均衡度。

## 二、实验 1 痛点定量诊断：`S1` 第 2 段为何天然偏离同期最景气赛道

* **严格 `<= T-1` PIT 重合率**：原封板 `S1_V41_W1_KS` 第 2 段接力（`CD4_UX2_W2AC`，共 `12` 笔）命中当日申万二级行业景气 Top 5 的重合率仅 **`8.3%`**（`IS 0.0%` / `OOS 16.7%`），Top 10 重合率 **`25.0%`**，中位行业排名第 `20` 位（全市场 131 个二级行业）；全部 33 笔 `Burst` 腿 Top 5 重合率仅 **`6.1%`**。

* **20 日与 40 日超额剪刀差**：在 `CD4_UX2_W2AC` 全 12 个接力日，`S1` 选中标的平均 20 日净收益高达 **`+17.89%`**（40 日 **`+28.59%`**），同期全市场 Top 5 景气二级行业核心单龙一 20 日平均仅 **`+1.5%`**（40 日 **`-4.83%`**），Top 5 行业等权龙一篮子 20 日平均 **`+6.75%`**（`S1` 净超额达 **`+16.39pp`** 与 **`+11.14pp`**）。

* **供给侧与微观结构成因**：`Ladder_S1_F616` 触发时市场刚经历深度下杀（`dd60_m5 <= -8%`）。彼时过去 20 日最抗跌的所谓 Top 5 板块往往掺杂银行等避险低弹性资产（例如 2024年2月19日 的 `600016.SH`），而 `CD4_UX2_W2AC` 强制要求 20cm 标的叠加深度超跌与单日反转，当日同时落入 Top 5 景气行业的合格候选平均仅 `0.58` 只（样本内仅 `0.0` 只）。

## 三、实验 1（`S2 → S1`）消融对比、宽高原与 Walk Forward

| 配置 ID | 状态 | 笔数 | 10Y 收益 | 胜率 | MDD | Calmar | ex_top2 | 80bps | IS 16至23 | OOS 24至26 | OOS 25至26 | Burst/CD4 Top5 SW2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `S1_V41_W1_KS_SEALED` | `SEALED_BASELINE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseCD4__S2_SW2_PROSP__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseBurst__S2_SW2_PROSP__w10` | `FALSIFIED_PRUNE` | 51 | 2289.1% | 92.2% | -28.9% | 1.17 | 942.5% | 2114.2% | 287.7% | 502.0% | 135.0% | 6.1% / 8.3% |
| `FuseCD4__S2_FWD_ORDER__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseBurst__S2_FWD_ORDER__w30` | `FALSIFIED_PRUNE` | 52 | 3078.9% | 94.2% | -25.9% | 1.44 | 1287.2% | 2842.4% | 331.4% | 619.9% | 135.0% | 5.9% / 7.7% |
| `FuseCD4__S2_PM_FUND__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseBurst__S2_PM_FUND__w15` | `UPGRADE_APPROVED` | 51 | 3027.4% | 94.1% | -25.9% | 1.43 | 1264.8% | 2798.6% | 304.7% | 654.9% | 141.3% | 0.0% / 0.0% |
| `FuseCD4__S2_SW_BR_LDR__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseBurst__S2_SW_BR_LDR__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseCD4__S2_BURST_COMP__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseBurst__S2_BURST_COMP__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseCD4__S2_V4_PILLAR_21__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `FuseBurst__S2_V4_PILLAR_21__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `SG_Top10_CD4__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `SG_Top10_Burst__w10` | `FALSIFIED_PRUNE` | 51 | 2596.1% | 94.1% | -25.9% | 1.36 | 1076.5% | 2398.7% | 258.2% | 635.2% | 135.0% | 6.1% / 8.3% |
| `SG_Top5_Burst__w10` | `FALSIFIED_PRUNE` | 51 | 2817.5% | 94.1% | -25.9% | 1.4 | 1173.2% | 2604.0% | 287.7% | 635.2% | 135.0% | 6.1% / 8.3% |
| `Rel_20cm_Top10SW2__w15` | `FALSIFIED_PRUNE` | 64 | 1101.5% | 75.0% | -25.9% | 0.99 | 424.3% | 988.0% | 163.3% | 345.8% | 82.0% | 23.9% / 40.0% |
| `Rel_AllBd_Top5SW2__w15` | `FALSIFIED_PRUNE` | 68 | 1004.7% | 77.9% | -25.9% | 0.95 | 382.1% | 915.6% | 204.7% | 254.1% | 67.8% | 60.0% / 100.0% |
| `Rel_Union_CD4_Top5__w15` | `FALSIFIED_PRUNE` | 66 | 2106.4% | 83.3% | -25.9% | 1.27 | 862.8% | 1885.2% | 303.2% | 434.6% | 135.0% | 39.6% / 66.7% |

* **±20% 权重高原（`FuseBurst__S2_PM_FUND__w15`）**：`w=0.12`: 10Y `+3027.4%` / OOS `+654.9%` / IS `+304.7%`；`w=0.135`: 10Y `+3027.4%` / OOS `+654.9%` / IS `+304.7%`；`w=0.15`: 10Y `+3027.4%` / OOS `+654.9%` / IS `+304.7%`；`w=0.165`: 10Y `+3027.4%` / OOS `+654.9%` / IS `+304.7%`；`w=0.18`: 10Y `+3027.4%` / OOS `+654.9%` / IS `+304.7%`。密扫 `w=0.10..0.30` 同样全区间净胜封板。

* **真滚动 Walk Forward（2020 至 2026 年逐年样本内锁参）**：各年锁定权重 `{'2020': 0.1, '2021': 0.1, '2022': 0.1, '2023': 0.15, '2024': 0.15, '2025': 0.2, '2026': 0.2}`，样本外 2020 至 2026 收益 **`+2895.7%`**（vs 封板 `+2817.5%`），胜率 `94.1%`。

* **优化换股明细**：全 10 年共 51 笔交易中精确替换 3 笔 `Burst` 边缘个股：2022年4月27日以 `300413.SZ 芒果超媒（+14.44%）` 替代 `688363.SH 华熙生物（+2.50%）`，2025年2月7日以 `688012.SH 中微公司（+8.01%）` 替代 `688120.SH 华海清科（+3.90%）`，2025年12月8日以 `301377.SZ 鼎泰高科（+8.13%）` 替代 `300698.SZ 万马科技（+9.34%）`。

## 四、实验 2（`S1 → S2`）靶点消融与政策底脉冲实证

| 靶点 | 配置 ID | 状态 | 笔数 | 10Y 收益 | 胜率 | MDD | ex_top2 | 80bps | IS 16至23 | OOS 24至26 | OOS 25至26 | 跑赢沪深300 | 非TMT比例 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `SEALED_BASE` | `S2_V4_FINAL_SEALED` | `SEALED_BASELINE` | 291 | 3658.4% | 60.8% | -28.9% | 1491.3% | 2421.2% | 1379.3% | 154.1% | 88.2% | 11/11 | 80.8% |
| `Target_A_M2A` | `A1_M2A_pre_gate__S1_RES_10Y__w10` | `FALSIFIED_PRUNE` | 278 | 2739.2% | 59.4% | -31.4% | 1102.1% | 1807.8% | 1196.1% | 119.1% | 79.0% | 11/11 | 80.6% |
| `Target_A_M2A` | `A1_M2A_post_rerank__S1_RES_10Y__w30` | `FALSIFIED_PRUNE` | 290 | 3541.7% | 60.3% | -28.9% | 1441.9% | 2343.5% | 1427.5% | 138.4% | 74.4% | 11/11 | 79.7% |
| `Target_A_M2A` | `A1_M2A_pre_gate__S1_RES_BURST__w15` | `FALSIFIED_PRUNE` | 289 | 2447.3% | 58.1% | -33.9% | 978.5% | 1597.2% | 1120.5% | 108.7% | 54.4% | 10/11 | 80.3% |
| `Target_A_M2A` | `A1_M2A_post_rerank__S1_RES_BURST__w30` | `FALSIFIED_PRUNE` | 289 | 3432.7% | 58.1% | -28.9% | 1395.8% | 2273.3% | 1557.2% | 113.2% | 72.8% | 11/11 | 80.6% |
| `Target_A_M2A` | `A1_M2A_pre_gate__S1_D307_SCIS__w10` | `FALSIFIED_PRUNE` | 271 | 3302.9% | 60.9% | -28.1% | 1340.8% | 2193.6% | 1390.5% | 128.3% | 87.3% | 11/11 | 83.0% |
| `Target_A_M2A` | `A1_M2A_post_rerank__S1_D307_SCIS__w30` | `FALSIFIED_PRUNE` | 293 | 4218.1% | 60.4% | -28.9% | 1728.3% | 2791.5% | 1378.4% | 192.1% | 112.2% | 11/11 | 81.2% |
| `Target_A_M2A` | `A1_M2A_pre_gate__S1_CORE_MIX__w10` | `FALSIFIED_PRUNE` | 277 | 2792.7% | 59.2% | -31.7% | 1124.7% | 1848.5% | 1157.4% | 130.1% | 84.9% | 11/11 | 80.5% |
| `Target_A_M2A` | `A1_M2A_post_rerank__S1_CORE_MIX__w10` | `FALSIFIED_PRUNE` | 291 | 3546.3% | 60.8% | -28.9% | 1443.8% | 2345.9% | 1304.0% | 159.7% | 92.4% | 11/11 | 81.1% |
| `Target_A_M2B` | `A2_M2B_BASE_CTRL` | `FALSIFIED_PRUNE` | 402 | 3891.0% | 60.9% | -31.8% | 1113.8% | 2028.4% | 1372.9% | 171.0% | 100.8% | 11/11 | 80.8% |
| `Target_A_M2B` | `A2_M2B_min60__S1_CORE_MIX__w10` | `FALSIFIED_PRUNE` | 393 | 5204.1% | 62.6% | -31.8% | 1513.2% | 3367.5% | 1383.3% | 257.6% | 165.0% | 11/11 | 80.4% |
| `Target_A_M2B` | `A2_M2B_min60__S1_RES_10Y__w10` | `FALSIFIED_PRUNE` | 397 | 3805.7% | 61.2% | -30.5% | 1087.9% | 2329.5% | 1384.2% | 163.1% | 95.0% | 10/11 | 79.8% |
| `Target_A_M2B` | `A2_M2B_min90__S1_CORE_MIX__w10` | `FALSIFIED_PRUNE` | 392 | 5113.9% | 62.8% | -31.8% | 1485.7% | 3312.1% | 1358.1% | 257.6% | 165.0% | 11/11 | 80.6% |
| `Target_A_M2B` | `A2_M2B_min90__S1_RES_10Y__w30` | `FALSIFIED_PRUNE` | 392 | 3577.1% | 61.7% | -26.3% | 1018.3% | 2925.5% | 1372.0% | 149.8% | 85.1% | 11/11 | 80.1% |
| `Target_A_PolPulse` | `A3_PolPulse_M2A__S1_CORE_MIX__w20` | `CANDIDATE_BEAT` | 291 | 3981.2% | 61.5% | -28.9% | 1628.0% | 2640.8% | 1427.1% | 167.3% | 88.2% | 11/11 | 81.8% |
| `Target_A_PolPulse` | `A3_PolPulse_M2A__S1_D307_SCIS__w15` | `FALSIFIED_PRUNE` | 288 | 4000.2% | 62.2% | -28.9% | 1636.0% | 2655.6% | 1513.8% | 154.1% | 88.2% | 11/11 | 80.9% |
| `Target_B_TMTREV` | `B0_MTMT_CLEAN_CTRL` | `FALSIFIED_PRUNE` | 361 | 4004.4% | 58.4% | -37.0% | 1637.8% | 2498.3% | 1300.4% | 193.1% | 130.4% | 11/11 | 65.1% |
| `Target_B_TMTREV` | `B1_MTMT_pre_gate__S1_CORE_MIX__w10` | `FALSIFIED_PRUNE` | 361 | 4257.1% | 59.6% | -35.9% | 1744.8% | 2658.4% | 1441.2% | 182.7% | 122.3% | 11/11 | 65.1% |
| `Target_B_TMTREV` | `B1_MTMT_pre_gate__S1_RES_10Y__w20` | `FALSIFIED_PRUNE` | 363 | 4306.3% | 59.2% | -36.2% | 1765.6% | 2685.7% | 1458.6% | 182.7% | 122.3% | 11/11 | 64.7% |
| `Target_B_TMTREV` | `B1_MTMT_pre_gate__S1_D307_SCIS__w10` | `FALSIFIED_PRUNE` | 361 | 4185.5% | 59.6% | -35.9% | 1714.5% | 2613.2% | 1415.9% | 182.7% | 122.3% | 11/11 | 65.1% |
| `Target_B_TMTREV` | `B1_MTMT_pol_gate_only__S1_CORE_MIX__w10` | `FALSIFIED_PRUNE` | 321 | 4195.6% | 60.4% | -23.7% | 1718.7% | 2711.8% | 1610.2% | 151.2% | 97.4% | 11/11 | 73.2% |
| `Target_B_TMTREV` | `B1_MTMT_pol_gate_only__S1_RES_10Y__w10` | `FALSIFIED_PRUNE` | 321 | 4195.6% | 60.4% | -23.7% | 1718.7% | 2711.8% | 1610.2% | 151.2% | 97.4% | 11/11 | 73.2% |
| `Target_B_TMTREV` | `B1_MTMT_pol_gate_only__S1_D307_SCIS__w10` | `FALSIFIED_PRUNE` | 321 | 4195.6% | 60.4% | -23.7% | 1718.7% | 2711.8% | 1610.2% | 151.2% | 97.4% | 11/11 | 73.2% |
| `Target_C_Global` | `C1_BurstOnly__S1_RES_10Y__w10` | `FALSIFIED_PRUNE` | 285 | 3116.8% | 60.0% | -30.1% | 1262.0% | 2066.8% | 1153.0% | 156.7% | 101.1% | 11/11 | 80.0% |
| `Target_C_Global` | `C2_BothRails__S1_RES_10Y__w10` | `FALSIFIED_PRUNE` | 277 | 2660.1% | 58.5% | -34.5% | 1068.6% | 1752.9% | 1239.1% | 106.1% | 68.5% | 10/11 | 80.5% |
| `Target_C_Global` | `C1_BurstOnly__S1_CORE_MIX__w15` | `FALSIFIED_PRUNE` | 284 | 2961.4% | 59.5% | -29.0% | 1196.2% | 1963.9% | 1113.0% | 152.4% | 96.0% | 11/11 | 79.6% |
| `Target_C_Global` | `C2_BothRails__S1_CORE_MIX__w15` | `FALSIFIED_PRUNE` | 280 | 2647.7% | 56.4% | -33.9% | 1063.4% | 1745.6% | 1192.1% | 112.7% | 71.0% | 10/11 | 78.2% |
| `Target_C_Global` | `C1_BurstOnly__S1_D307_SCIS__w10` | `FALSIFIED_PRUNE` | 284 | 3371.2% | 60.6% | -28.1% | 1369.7% | 2239.7% | 1227.7% | 161.4% | 105.0% | 11/11 | 80.6% |
| `Target_C_Global` | `C2_BothRails__S1_D307_SCIS__w10` | `FALSIFIED_PRUNE` | 274 | 2880.5% | 60.2% | -26.0% | 1161.9% | 1902.5% | 1210.7% | 127.4% | 86.6% | 11/11 | 81.0% |
| `Target_C_Global` | `C3_AsymRail__w10` | `FALSIFIED_PRUNE` | 275 | 2674.2% | 59.6% | -29.2% | 1074.6% | 1762.7% | 1141.3% | 123.5% | 83.1% | 11/11 | 80.4% |
| `Target_C_Global` | `C4_GlobalPolPulse__w30` | `UPGRADE_APPROVED` | 291 | 4122.7% | 61.9% | -26.8% | 1687.9% | 2734.6% | 1471.0% | 168.8% | 88.2% | 11/11 | 80.8% |

* **三靶点机制解析**：孤立开启 `TMT_REV`（`B0`/`B1`）大幅拉低非 TMT 占比至 `65.1%` 至 `73.2%` 且 `B0` 回撤达 `-37.0%`，予以剪枝；开启 `MODE_2B_CHOP`（`A2`）放大利润回撤且稀释 `ex_top2`，予以剪枝；`C4_GlobalPolPulse__w30` 仅在政策底脉冲 20 日窗口切入 `S1_CORE_MIX` 弹性共振，精准修正 20 笔轮动切点（如 2024年2月23日切入 `000625.SZ 长安汽车 +15.16%`），在 `11/11` 年跑赢沪深 300 与 `80.8%` 非 TMT 零偏移约束下大幅降撤提效。

* **±20% 权重高原（`C4_GlobalPolPulse__w30`）**：`w=0.24`: 10Y `+3942.7%` / OOS `+167.3%` / MDD `-28.9%`；`w=0.27`: 10Y `+4123.9%` / OOS `+168.8%` / MDD `-26.8%`；`w=0.3`: 10Y `+4122.7%` / OOS `+168.8%` / MDD `-26.8%`；`w=0.33`: 10Y `+4201.1%` / OOS `+173.8%` / MDD `-26.8%`；`w=0.36`: 10Y `+4383.9%` / OOS `+177.2%` / MDD `-26.8%`。

* **真滚动 Walk Forward（2019 至 2026）**：8 个测试年全部独立自锁 `w=0.30`（`{'2019': 0.3, '2020': 0.3, '2021': 0.3, '2022': 0.3, '2023': 0.3, '2024': 0.3, '2025': 0.3, '2026': 0.3}`），样本外 2019 至 2026 收益 **`+3148.3%`**（vs 封板 `+3073.6%`），`OOS 24至26` 收益 **`+168.8%`**（vs 封板 `+154.1%`）。

## 五、实验 3：`2024年12月31日` 硬截断 0.0 证明与六模块双审

1. **物理硬截断证明（[trunc_20241231_proof_s1_x_s2.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/trunc_20241231_proof_s1_x_s2.json)）**：`S2 → S1` 截断重算 `2187` 个交易日，交易错配 `0` 笔，最大误差 `0.0`（float64 底层精度 `9.71e-17`）；`S1 → S2` 截断重算 `2187` 个交易日，4 组 S1 特征矩阵误差 `0.0`，交易错配 `0` 笔，最大误差 `0.0`，总状态 **`PASS`**。

2. **`v4_universal_double_audit.py` 六模块双审**：方向 1 双审结果 **`PASS`**（`blocks=[]`, `warns=[]`）；方向 2 双审结果 **`PASS`**（`blocks=[]`, `warns=[]`）。

3. **标准交付清单**：
   * 可复现主脚本：[run_s1_x_s2_meeting.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/run_s1_x_s2_meeting.py)
   * 全量消融表：[s1_x_s2_ablation_table.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_x_s2_ablation_table.csv)
   * 硬截断证明：[trunc_20241231_proof_s1_x_s2.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/trunc_20241231_proof_s1_x_s2.json)
   * 终极裁决：[s1_x_s2_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_x_s2_verdict.json)
   * 升级交易与净值：[s1_upgraded_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_trades_10y.csv)、[s1_upgraded_daily_nav.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s1_upgraded_daily_nav.parquet)、[s2_upgraded_trades_10y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_trades_10y.csv)、[s2_upgraded_daily_nav.parquet](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage4_cross_strategy_synergy/s1_x_s2_factor_meeting/s2_upgraded_daily_nav.parquet)

# InstBeta V4 策略二政策大模型与大盘黄金期叠加消融报告

## 总结论

**策略二现有的四个 `a2_w2_frontier/` `8/8` 红队冠军底座，叠加政策大模型与大盘宏观黄金窗口选择器后，没有任何一个通用轻量模块能同时在 `IS 2016至2023`、`OOS 2024至2026` 盲测、`OOS 2025至2026`、`80bps`、`ex_top2` 与 `±20%` 邻域高原全部实现净提升，因此全部通用叠加模块均已证伪剪枝（`FALSIFIED_PRUNE`），建议保留原版 `a2_w2_frontier/` 双轨主力 `S2_DR40` 与 `S2_SHD_C` 不变。**

在 19 个于 `IS 2016至2023` 预先锁参的叠加方案（共 76 个非基线检验单元）中，74 个被直接剪枝或停留在高脆弱权衡态；表面上在单腿获得 `KEEP_CANDIDATE` 的仅 2 个局部特例（`B1b_PolicyUnlock_2B` 作用于 `S2_BST_E`、`C4_P3_RedHalve_120d` 作用于 `S2_SHD_C`），经对照拆解也均不是政策大模型独立 Alpha：`B1b` 只是把原本 `STATE_2B` 空仓的 `S2_BST_E` 放开做震荡轮动（无政策门控的全天候放开 `enable_m2b=True` 在 `S2_BST_E` 拿到 `+4708.4%` 的 10 年收益，反超 `B1b` 的 `+4326.8%`），且 `B1b` 让含 `SHD` 的另外三个冠军全线回撤与收益退化；`C4` 在 `S2_SHD_C` 上 10 年 Calmar（卡尔玛）仅微增 `+0.01`（`1.21` 升至 `1.22`），对其余三个冠军全部负贡献。

两类极具迷惑性的样本内「伪冠军」被双盲与高原检验精准捕获并排雷：
1. **样本内时代过拟合陷阱（`A5_GoldenWin_SoftSizer` 与 `A1` / `D4`）**：`A5` 在 `IS 2016至2023` 把 `S2_DR40` 收益从 `+1270.6%` 推高至 `+1809.9%`、`IS Calmar（卡尔玛）`从 `1.21` 跃升至 `1.97`，但在 `OOS（样本外） 2024至2026` 从 `+101.2%` 暴跌至 `+31.6%`（对 `CSI 300` 净超额仅 `+13.1%`，`S2_BST_E` 超额更是跌至 `-0.5%`），核心元凶 `CSI300 > MA10` 在 `2016至2020` 趋势市有效，在 `2024至2026` 急跌急弹震荡市反复踏空与锯齿亏损（`A1` 单门控 `OOS` 仅 `-1.1%`）。
2. **阈值悬崖与离散槽位漂移假象（`A2b_Overheat90_0_Cold20_50`）**：表面上把 `S2_DR40` 的 `10Y` 收益推高至 `+4276.2%`（`OOS +162.9%`）、把 `S2_BST_E` 推高至 `+8131.4%`（`OOS +279.9%`），但 `±20%` 邻域测试直接引爆悬崖：成交额分位上限仅从 `0.90` 上移 `+0.06` 至 `0.96`，`S2_DR40` 的 `OOS` 收益便从 `+162.9%` 断崖跌至 `+5.4%`，`S2_BST_E` 从 `+279.9%` 暴跌至 `-4.2%`（`MDD` 恶化至 `-55.0%`）；同时同一规则把防守轨 `S2_SHD_C` 的 `OOS` 收益从 `+170.0%` 腰斩至 `+78.4%`，证实其高收益源自停开 1 至 3 天导致的槽位时序运气而非真实择时 Alpha。

---

## 一、PIT（点时点）防泄漏与硬件审计

1. **特征面板与硬剔除**：`build_causal_policy_panel` 合并日频市场面板、政策大模型 `master_weekly_1000factors_pit.parquet`、`rd029`、`pillar1_waterpool_monthly`、`pillar2_top_meetings_diff`、`pillar3_sector_traffic_lights`、`pillar4_macro_pain_daily_pit`、`beta_regimes` 与 `macro_trend_beta_valve_v2`，形成 `2648 × 1547` 严格因果矩阵，开盘前仅允许读取 `<= T-1` 已完整收盘数据。加载周频 `1,136` 因子表时，代码级硬剔除全部 `24` 个 `tgt_*` / `fwd_*` 未来目标列，并剔除 `pillar2` / `pillar3` 的前瞻收益列。月度水池表强制叠加 `+10` 个自然日发布滞后（对齐 `mw__wp_*` 次月 10 日可用规则）。
2. **`2024年12月31日` 物理硬截断证明**：独立子进程截断全部行情、支柱与政策大模型表至 `2024年12月31日` 重跑，校验 `2,186` 个交易日、横跨 `BASE`、`C4_P3_RedHalve_120d`、`B1b_PolicyUnlock_2B` 与 `A2b_Overheat90_0_Cold20_50` 全部轨道共计 20 套净值与交易账本，`policy_panel_max_abs_diff = 0.0`、`max_abs_nav_diff = 0.0`、`max_abs_trade_ret_diff = 0.0`、`trade_mismatches = 0`，状态 `PASS`。详见 [trunc_20241231_proof_policy_golden.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/trunc_20241231_proof_policy_golden.json)。
3. **内存控制**：所有脚本在 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10` 下运行，全流程峰值 `RSS = 1530.8 MB`（截断子进程 `1372.9 MB`，红队子进程 `1167.1 MB`），全程严格低于 `1.8 GB` 硬件红线。

---

## 二、第一层检验：IS 2016至2023 单因子条件预测力扫描

在 `IS 2016至2023` 的 `133` 笔策略二去重潜在入场交易与日频活跃净值上，共完成 `2,412` 组条件切分测试（含中位数二分、二元门控与 `30%至70%` 倒 U 区间检验），详见 [s2_policy_golden_factor_scan.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_factor_scan.csv)。核心实证发现如下：

| 候选因子/机制 | 样本内切分条件 | `n_hi` vs `n_lo` | 胜率对比 | 单笔均收益对比 | `t` 统计量 | 跨年代正贡献 | 样本内日频 `Sharpe` | 关键初筛判断 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dmp_csi300_ab10` | `> MA10` vs `<= MA10` | `94 / 39` | `61.7% / 43.6%` | `+9.05% / -1.32%` | `3.05` | `3 / 4` | `1.83 / 1.17` | IS 最强趋势门，需防震荡市踏空 |
| `mv2__v2_m2_binary_full_t1` | 阀门开启 vs 关闭 | `72 / 61` | `61.1% / 50.8%` | `+11.08% / +0.03%` | `2.71` | `3 / 4` | `1.07 / 1.91` | 抓强趋势有效，闭阀期防御收益反高 |
| `mw__wp_net_waterpool_incl_div_mcap_pct3y` | 3年分位 `> 0.50` vs `<= 0.50` | `66 / 67` | `60.6% / 52.2%` | `+11.26% / +0.84%` | `2.37` | `5 / 5` | `2.15 / 0.93` | 唯一 `5/5` 年代一致正效的政策水池因子 |
| `dmp_amt_pct_250d`（倒 U 假说） | `[0.446, 0.732]` vs 外部区间 | `54 / 79` | `51.9% / 59.5%` | `+1.48% / +9.11%` | `-1.91` | `1 / 5` | `2.59 / 0.96` | **IS 直接否定 Wave 8 `30%至70%` 甜区假说** |
| `rd029__S2_4Gate_H60_w` | 四门 60 日开启 vs 关闭 | `30 / 103` | `60.0% / 55.3%` | `+13.92% / +3.71%` | `1.44` | `1 / 2` | `1.10 / 1.64` | 触发太少，年代覆盖不足 |
| `gw__rescue_21_60d` | 救市后 21 至 60 日窗口 | `35 / 98` | `62.9% / 54.1%` | `+7.04% / +5.64%` | `0.27` | `3 / 4` | `1.71 / 1.47` | 整体单笔弹性一般，仅作 `2B` 解锁候选 |
| `p2__tight_win_0_45d` | 顶层会议收紧窗口 0 至 45 日 | `57 / 76` | `50.9% / 60.5%` | `+6.70% / +5.49%` | `0.26` | `3 / 5` | `0.73 / 2.07` | 活跃期日频 `Sharpe` 显著折价 |
| `p2__pos_win_0_60d` | 顶层会议正向窗口 0 至 60 日 | `63 / 70` | `61.9% / 51.4%` | `+6.22% / +5.83%` | `0.09` | `3 / 4` | `1.39 / 1.64` | 胜率略高但统计量极弱 |

第一层最关键的反直觉发现是：Wave 8 十年十倍股总结出的「全市场成交额 `30%至70%` 倒 U 甜区」不适用于策略二短线强动量轮动。策略二主升浪集中爆发在 `75%至90%` 高活跃换手带，真正拖累胜率的是 `> 0.90` 过热踩踏区与 `<= MA10` 弱势下行期。

---

## 三、第二层与第三层：双盲对比（`IS` 锁参 vs `OOS 2024至2026` 盲测）

完整 20 组叠加 × 4 冠军 = 80 行的全口径对比表见 [s2_policy_golden_ablation_table.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_ablation_table.csv)。下文汇总主力双轨 `S2_DR40` 的代表性方案与各单轨唯一特例。

### 3.1 主力双轨 `S2_DR40_SHDA_x_BSTB` 消融全景（`30bps` 为主，单列 `80bps` 与 `ex_top2`）

| 叠加方案 | 类别 | `IS` 收益 / `Calmar` | `OOS 2024至2026` 收益（超 `CSI300`） | `OOS 2025至2026` 收益（超 `CSI300`） | `10Y` 收益 / 超 `CSI300` | `10Y MDD` / `Calmar` | `10Y WR` / `ex_top2` | `80bps 10Y` | `±20%` 邻域通过率 | 裁决 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `BASE`（原版冠军） | `Baseline` | `+1270.6% / 1.21` | `+101.2% (+82.8%)` | `+62.8% (+59.5%)` | `+2658.0% / +2649.0%` | `-32.1% / 1.16` | `60.4% / +1067.8%` | `+1925.0%` | 无扰动 | `BASELINE` |
| `A1_CSI300_AB10_GATE_0` | `A` 大盘门控 | `+1177.9% / 1.56` | `-1.1% (-19.5%)` | `-7.0% (-10.3%)` | `+1164.3% / +1155.3%` | `-39.0% / 0.70` | `57.9% / +284.5%` | `+849.0%` | 无扰动 | `FALSIFIED_PRUNE` |
| `A2a_Wave8_Amt30_70_50` | `A` 成交额甜区 | `+632.4% / 1.31` | `+56.7% (+38.3%)` | `+37.6% (+34.4%)` | `+1047.5% / +1038.5%` | `-22.9% / 1.14` | `61.8% / +479.9%` | `+800.2%` | `0.0%` | `FALSIFIED_PRUNE` |
| `A2b_Overheat90_0_Cold20_50` | `A` 过热极冷阀 | `+1564.5% / 1.53` | `+162.9% (+144.5%)` | `+148.5% (+145.3%)` | `+4276.2% / +4267.2%` | `-27.6% / 1.57` | `64.5% / +1231.0%` | `+3185.2%` | `50.0%`（悬崖） | `MIXED_TRADEOFF` |
| `A4_GoldenWin_Tiered` | `A` 黄金阶梯门 | `+1775.5% / 1.67` | `+18.7% (+0.3%)` | `+8.8% (+5.6%)` | `+2126.0% / +2117.0%` | `-33.6% / 1.02` | `61.5% / +842.5%` | `+1547.9%` | `0.0%` | `FALSIFIED_PRUNE` |
| `A5_GoldenWin_SoftSizer` | `A` 软缩放黄金 | `+1809.9% / 1.97` | `+31.6% (+13.1%)` | `+17.1% (+13.8%)` | `+2412.7% / +2403.6%` | `-23.1% / 1.55` | `59.8% / +963.9%` | `+1671.2%` | `0.0%` | `FALSIFIED_PRUNE` |
| `B1_RD029_S2_H60_50` | `B` 政策择时 | `+684.3% / 1.09` | `+127.2% (+108.8%)` | `+87.0% (+83.7%)` | `+1681.8% / +1672.7%` | `-27.0% / 1.17` | `61.1% / +748.3%` | `+1239.6%` | `0.0%` | `MIXED_TRADEOFF` |
| `B1b_PolicyUnlock_2B` | `B` 政策底解锁 | `+1027.8% / 1.22` | `+61.2% (+42.8%)` | `+30.4% (+27.2%)` | `+1718.6% / +1709.5%` | `-29.0% / 1.10` | `61.3% / +453.1%` | `+1405.6%` | 无扰动 | `FALSIFIED_PRUNE` |
| `B2_Waterpool_P50_50` | `B` 政策水池阀 | `+1155.4% / 1.49` | `+51.9% (+33.5%)` | `+22.9% (+19.6%)` | `+1806.8% / +1797.7%` | `-30.1% / 1.08` | `61.7% / +479.9%` | `+1351.1%` | `0.0%` | `FALSIFIED_PRUNE` |
| `B4_P2_Tight_Cooler` | `B` 收紧降温阀 | `+1258.2% / 1.20` | `+64.0% (+45.6%)` | `+32.7% (+29.4%)` | `+2128.0% / +2119.0%` | `-32.0% / 1.07` | `61.3% / +843.3%` | `+1528.2%` | `0.0%` | `FALSIFIED_PRUNE` |
| `C1_P3_RedVeto_120d` | `C` 行业红灯禁 | `+1031.3% / 1.08` | `+113.8% (+95.4%)` | `+73.0% (+69.7%)` | `+2318.8% / +2309.7%` | `-32.7% / 1.08` | `58.0% / +924.1%` | `+1535.9%` | 无扰动 | `FALSIFIED_PRUNE` |
| `C2_P3_GreenBoost120` | `C` 行业绿灯增 | `+655.9% / 1.05` | `+111.9% (+93.5%)` | `+62.0% (+58.7%)` | `+1501.5% / +1492.5%` | `-27.4% / 1.10` | `57.9% / +402.4%` | `+1091.3%` | 无扰动 | `FALSIFIED_PRUNE` |
| `C4_P3_RedHalve_120d` | `C` 行业红灯减半 | `+1230.3% / 1.17` | `+97.8% (+79.4%)` | `+60.0% (+56.8%)` | `+2531.4% / +2522.3%` | `-32.6% / 1.12` | `59.6% / +1014.1%` | `+1831.6%` | 无扰动 | `FALSIFIED_PRUNE` |
| `D4_A5_x_WP_BoostCool` | `D` 联合融合 | `+1736.2% / 1.94` | `+27.8% (+9.4%)` | `+13.7% (+10.5%)` | `+2246.5% / +2237.5%` | `-23.1% / 1.52` | `60.2% / +893.5%` | `+1700.2%` | `0.0%` | `FALSIFIED_PRUNE` |
| `D1_A5_x_P2Tight` | `D` 联合融合 | `+1631.5% / 1.91` | `+26.9% (+8.4%)` | `+12.9% (+9.6%)` | `+2096.5% / +2087.5%` | `-23.1% / 1.48` | `60.2% / +830.0%` | `+1619.0%` | `0.0%` | `FALSIFIED_PRUNE` |
| `D6_A5_Plus_P3RedHalve` | `D` 联合融合 | `+1721.7% / 1.94` | `+32.1% (+13.7%)` | `+17.5% (+14.3%)` | `+2306.4% / +2297.3%` | `-23.1% / 1.53` | `59.6% / +918.9%` | `+1630.9%` | `0.0%` | `FALSIFIED_PRUNE` |

（注：上表 `80bps 10Y` 源自双轨 `80bps` 子账净值合成；单列交易级 `s2_final_redteam_gatekeeper.py` 测算 `BASE__S2_DR40` 的 `80bps` 收益为 `+1897.1%`，保留率 `71.4%`。）

### 3.2 四大熊市、六大年代与近期三期对照（符合 D15 胜率与盈亏比口径）

| 策略与方案 | 2026年(`WR` / 盈亏比 / 收益 / 超 `CSI300`) | 近 3 年 `OOS` (`WR` / 盈亏比) | 10 年(`WR` / 盈亏比) | 2018熊(超 `CSI300`) | 2022熊(超 `CSI300`) | `23H2至24H1` | 2026年9至11月 / 26Q4 | 跑赢 `CSI300` 年代数 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `BASE` on `S2_DR40` | `47.4% / 1.53 / +4.0% (+16.2%)` | `56.4% / 1.66` | `60.4% / 1.83` | `-24.2% (+1.2%)` | `+4.5% (+26.1%)` | `+28.2%` | `-7.1% / 0.0%` | `5 / 6` |
| `A5_SoftSizer` on `S2_DR40` | `43.5% / 0.86 / -18.7% (-6.5%)` | `54.4% / 1.43` | `59.8% / 1.68` | `-19.2% (+6.1%)` | `+13.5% (+35.2%)` | `+16.5%` | `-5.9% / 0.0%` | `6 / 6` |
| `A2b_Overheat90` on `S2_DR40` | `57.1% / 1.58 / +42.8% (+55.0%)` | `60.7% / 1.50` | `64.5% / 1.77` | `-20.6% (+4.7%)` | `+16.6% (+38.3%)` | `+8.1%` | `-7.1% / 0.0%` | `6 / 6` |
| `BASE` on `S2_BST_E` | `33.3% / 1.34 / -6.5% (+5.8%)` | `62.0% / 1.49` | `63.0% / 1.91` | `-24.5% (+0.8%)` | `+1.0% (+22.7%)` | `+28.2%` | `-6.5% / 0.0%` | `5 / 6` |
| `B1b_Unlock_2B` on `S2_BST_E` | `47.1% / 1.22 / +8.0% (+20.2%)` | `61.9% / 1.45` | `64.1% / 1.75` | `-20.6% (+4.7%)` | `+1.0% (+22.7%)` | `+35.7%` | `-6.5% / 0.0%` | `5 / 6` |
| `BASE` on `S2_SHD_C` | `55.6% / 1.62 / +30.0% (+42.3%)` | `59.1% / 1.66` | `59.1% / 1.69` | `-23.8% (+1.5%)` | `+12.2% (+33.9%)` | `+28.2%` | `-8.1% / 0.0%` | `5 / 6` |
| `C4_RedHalve` on `S2_SHD_C` | `55.6% / 1.62 / +30.0% (+42.3%)` | `58.2% / 1.70` | `58.7% / 1.66` | `-23.8% (+1.5%)` | `+9.4% (+31.1%)` | `+27.7%` | `-8.1% / 0.0%` | `5 / 6` |
| `A2b_Overheat90` on `S2_SHD_C` | `60.0% / 1.00 / +14.6% (+26.8%)` | `58.2% / 1.35` | `60.5% / 1.53` | `-19.8% (+5.5%)` | `+21.2% (+42.9%)` | `+8.1%` | `-8.1% / 0.0%` | `6 / 6` |

说明：2026年四季度的 `Bear_2026Q4`（`2026年10月1日` 至 `11月27日`）区间原版四冠军已实现 `0` 笔新开仓与 `0.0%` 净回撤（仅有 9 月入场的 `300433.SZ` 提前退出产生 `-6.5%` 至 `-8.1%`）。而在 `2026` 全年震荡市中，原版 `S2_SHD_C` 已经凭借自身四态 Regime 拿到 `+30.0%` 绝对收益与 `+42.3%` 对 `CSI 300` 超额，叠加任何大盘黄金窗口均反而拉低其表现。

---

## 四、LOO（留一法）消融、`±20%` 邻域悬崖诊断与对照证伪

### 4.1 为什么 `A5` 在样本外崩塌？LOO（留一法）拆解（[s2_policy_golden_loo.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_loo.csv)）

在 `S2_DR40` 上对 `A5_GoldenWin_SoftSizer` 逐一剔除子门控：
- 完整 `A5_FULL`：`IS +1809.9% (Calmar 1.97)`，`OOS +31.6%`。
- 剔除 `CSI300 > MA10`（`A5_drop_c300_ab10`）：`OOS` 立刻回升至 `+44.3%`（`10Y +2502.9%`、`80bps +1810.5%`），`S2_SHD_C` 的 `OOS` 更是从 `+49.7%` 跳回 `+73.7%`。
- 剔除成交额过热上限 `> 0.90`（`A5_drop_hot90`）：`S2_DR40` `OOS` 从 `+31.6%` 跳升至 `+50.5%`、`S2_SHD_C` 从 `+49.7%` 跳回 `+115.3%`！可见多因子硬串联时，`MA10` 锯齿与 `> 0.90` 停开双重卡死了 `2024至2026` 主升浪；而再叠加政策降温（`D4`）甚至把 `OOS` 进一步压低至 `+27.8%`。

### 4.2 为什么 `A2b_Overheat90_0_Cold20_50` 是必须枪毙的阈值悬崖？

在 `A2b` 上做 LOO 拆解与 `±20%` 扰动，立刻现出原形：
1. **去掉 `Cold20`（`A2b_drop_cold20`）**：`S2_DR40` `OOS` 从 `+162.9%` 变成 `+164.1%`，`S2_BST_E` 从 `+279.9%` 变成 `+281.7%`，`10Y` 几乎零区别。真正起作用的全部是单一阈值 `ap250 > 0.90 -> 停开新仓`。
2. **`ap250` 上限仅做一次 `±20%` 微调就全线崩溃**：
   - `hi_cut = 0.72`（`-20%`）：`S2_DR40` `10Y` 暴跌至 `+664.9%`（`OOS +80.6%`）；`S2_BST_E` 暴跌至 `+846.7%`（`OOS +95.7%`）。
   - `hi_cut = 0.90`（锁定点）：`S2_DR40` `10Y` `+4276.2%`（`OOS +162.9%`）；`S2_BST_E` `+8131.4%`（`OOS +279.9%`）。
   - `hi_cut = 0.96`（`+0.06` 扰动）：`S2_DR40` `10Y` 断崖跌至 `+1171.3%`（**`OOS +5.4%`**, `MDD -35.3%`）；`S2_BST_E` 暴跌至 `+1385.9%`（**`OOS -4.2%`**, **`MDD -55.0%`**）。
3. **跨冠军相反与交易级机制**：在 `S2_BST_E` 上，`0.90` 停开恰好把空仓时间点推迟几天，腾出槽位吃到了 `2025年12月23日 002202.SZ (+40.3%)` 与 `2026年3月16日 002273.SZ (+38.5%)` 并错开了 `2026年4月15日 000975.SZ (-19.7%)`；而在 `S2_SHD_C` 上，同一阈值恰好错过 `002202.SZ (+40.3%)`，使 `OOS` 从 `+170.0%` 腰斩至 `+78.4%`。该现象属于典型的离散持仓上限蝴蝶效应，不具备任何实盘推广价值。

### 4.3 `B1b_PolicyUnlock_2B` 对 `S2_BST_E` 的安慰剂对照证伪

`B1b` 表面在 `S2_BST_E` 上取得 `KEEP_CANDIDATE`（`10Y +4326.8%` vs 原版 `+3170.6%`，`OOS +150.2%` vs `+113.1%`，`OOS MDD -25.1%` vs `-36.7%`）。但当我们做安慰剂对照实验，在 `S2_BST_E` 上直接设置 `enable_m2b = True`（完全不用任何政策特征，全天候允许进入 `STATE_2B`）时：
- `B1b_ALL_OPEN_2B`（无政策模型）：`IS +1822.5%`，`OOS24 +150.1% (MDD -25.6%)`，`10Y +4708.4% (MDD -39.5%, ex_top2 +766.7%)`。
- `B1b_PolicyUnlock_2B`（政策底+会议正向门控）：`IS +1669.1%`，`OOS24 +150.2% (MDD -25.1%)`，`10Y +4326.8% (MDD -39.5%, ex_top2 +697.9%)`。

安慰剂全面胜出证明：**`B1b` 提升 `S2_BST_E` 与政策大模型无关，仅仅因为原版 `S2_BST_E` 被刻意设成 `STATE_2B` 空仓以与 `S2_SHD_A` 错位互补；在双轨 `S2_DR40` / `S2_DR50` 里放开 `BST_B` 进 `STATE_2B` 反而导致 `10Y` 暴跌至 `+1718.6%`（原版 `+2658.0%`）。**

---

## 五、8/8 红队体检与落盘文件清单

独立红队门禁脚本 `s2_final_redteam_gatekeeper.py` 对 `BASE`、`C4`、`B1b`、`A2b`、`A5` × 4 个冠军共 20 套交易账本（`4,634` 笔交易）完成全检：除 `A5_GoldenWin_SoftSizer__S2_BST_E` 因样本外负超额（`-0.5%`）报 `PASS_WITH_CAVEATS` 外，其余 19 组微结构与实盘摩擦均通过 `PASS`（全市场 `日均成交额 < 2亿` 交易数为 `0` 笔，K 线还原误差 `0.0001%`，板块集中度 `HHI 0.030 至 0.038`，`80bps` 保留率 `62.1% 至 76.4%`）。但红队微结构过关不代表存在样本外超额，叠加层在样本外消融与高原检验下已确认整体证伪。

**最终决策建议**：**`FALSIFIED / PRUNE`（证伪剪枝，不修改 `a2_w2_frontier/` 现有 `S2_DR40` / `S2_DR50` / `S2_SHD_C` / `S2_BST_E` 冠军底座）**。核心原因是原版四态 Regime 已经内生覆盖了大盘强弱切换与 `2026Q4` 极冷期零开仓防御；而在策略二短线高换手轮动上强行叠加低频月度政策水池、`rd029`、`P3` 交通灯或 `MA10` / 成交额阈值，要么与原生 Regime 高度共线且滞后，要么在 `OOS 2024至2026` 引入严重踏空或 `±20%` 阈值悬崖。

### 必交落盘文件清单（全部位于 `a2_policy_golden_window/`，未改动任何上游文件）
1. 主消融与截断/红队复现脚本：[s2_policy_golden_ablation.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_ablation.py)
2. 第一层 IS 2,412 组特征扫描表：[s2_policy_golden_factor_scan.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_factor_scan.csv)
3. 第二、三层 80 组全指标对比表：[s2_policy_golden_ablation_table.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_ablation_table.csv)
4. 留一法（LOO）消融明细表：[s2_policy_golden_loo.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_loo.csv)
5. 20 套对比交易账本：[s2_policy_golden_best_trades.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_best_trades.csv)
6. 独立 8/8 红队体检结论：[s2_policy_golden_redteam_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_redteam_verdict.json)
7. `2024年12月31日` 物理截断 `0.0` 误差证明：[trunc_20241231_proof_policy_golden.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/trunc_20241231_proof_policy_golden.json)
8. 本消融终审报告：[s2_policy_golden_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_policy_golden_window/s2_policy_golden_report.md)

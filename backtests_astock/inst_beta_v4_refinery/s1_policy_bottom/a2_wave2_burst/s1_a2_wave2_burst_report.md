# InstBeta V4 策略 1 终极攻关报告（`S1_A2_Wave2Burst_And_FactorPrep`）

## 一、终极总结论

**在 `amt20 >= 2.0 亿` 硬流动性门槛、纯开盘可执行、`80bps` 滑点压测、`plat=True` 参数高原检验与双盲 OOS 零偷看五项铁律同时约束下，单腿或双轨合成策略均无法同时打穿「10Y 胜率 `>= 80%` × OOS 胜率 `>= 80%` × 2024 爆发年 `>= +200%`」三元硬门槛；全网格 7,256 个主样本策略中满足该全交集的样本数为 0。**

物理边界十分明确：`amt20 >= 2.0 亿` 硬底线彻底清除了此前 `a2_micro_and_frontier` 基线中依赖不足 2 亿小微盘（如 `301319` 09:25 竞价仅撮合 9 万元）制造的 `+315.4%` 纸面幻觉（`ex_top2 = -6.6%`），并将全市场严格可执行的单年最高爆发天花板压定在 **`+172.7%`（`30bps`）/ `+162.7%`（`80bps`）**。在此真实可行域内，接入 **W0-3 满编三层时差信号 `_t1`（`inst_lead_minus_retail_lag_3layer_t1` / `broker_first_cov_share_t1` / `broker_report_share_z_60d_t1`）+ W0-1/W0-2 首次覆盖与真 PIT 主营概念 + Wave 4/5 硬排雷器 + 多波阶梯 + `AsymTail` + 双轨动态杠铃** 后，我们锁定了三条无过拟合、红队逐笔对账误差 `0.0000%` 的实战帕累托冠军：

1. **双盲全天候稳健铁盾单腿冠军（Red-Team `PASS`，零瑕疵）**：
   `W2_S1_EOD_ge60_causal__D20_W03_Shield__ClusterRelay_Win5_Slots_1_u60g4__Fixed_10d`（纯因果 `v3_eod >= 60` 触发）在 10 年全样本取得 **`85.7%` 胜率 / `+291.6%` 收益**，`ex_top2 = +133.6%`，最大回撤仅 **`-17.4%`**；Split A（`2016至2023` IS -> `2024至2026` OOS）为 **`83.3% / +66.5% -> 87.5% / +135.1%`**，Split B（`2016至2024` IS -> `2025至2026` OOS）为 **`87.5% / +115.7% -> 83.3% / +81.5%`**，`2024 / 2025 / 2026` 逐年为 **`+29.5% / +40.4% / +29.2%`**；`80bps` 仍保 **`85.7%` 胜率 / `+266.0%`** 且 `plat=True`。（同构 `S1_EOD_ge60` 锚点组更是达到 `92.3%` 胜率 / `+361.2%`，`A_OOS` 与 `B_OOS` 双 100% 胜率，`80bps` `+332.2%`）。
2. **最高复合爆发帕累托双轨杠铃（`77.8% WR × +126.7% 2024 × +683.5%~+859.0% 10Y × -19.2% MDD`）**：
   以高胜率铁盾 `W2_V3Pol_Combo__D20_2yi_Base__T1_Only_Slots_2_u65g5__AsymTail_D10_P15_F8_T15_Heat`（单腿 `93.8%` 胜率，Red-Team `PASS`，`plat=True`）搭配提纯爆发接力腿 `TSR_Ladder_S1_F616__D20_W03_Shield_to_UA3_Relay_W03_T1__TwoStage_Relay_Slots_1__AsymTail_D10_P15_F10_T18`（单腿 `71.1%` 胜率 / `+1077.8%`，`ex_top2 = +419.7%`，`plat=True`）：
   - **`40/60` 动态杠铃**：`10Y` **`77.8%` 胜率 / `+683.5%` 收益**，`ex_top2 = +427.2%`，`MDD = -19.2%`，`2024 = +126.7%`（`80bps` 下仍保 **`+119.9%`**、`10Y 75.9% / +583.1%`），`A_IS 80.8%` -> `A_OOS 75.0% (+160.5%)` -> `B_OOS 66.7%`；
   - **`25/75` 固定再平衡**：`10Y` **`77.8%` 胜率 / `+859.0%` 收益**，`ex_top2 = +693.1%`，`2024 = +114.2%`，`80bps` `10Y 75.9% / +720.4%`。
3. **80%+ 胜率守门型双轨与纯铁盾复合极值**：
   - 双轨 `25/75`（`W2_V3Pol_Combo` × `TSR_Ladder_S1_F616__D20_W03_Shield_to_UX2_Purified_Burst20`）实现 **`10Y 80.5% 胜率 / +814.5%`（`ex_top2 = +257.6%`，`80bps +725.2%`）**；
   - 单腿多波铁盾 `LAD_Ladder_S1_F616__D20_W03_Shield__ClusterRelay_Win5_Slots_1_u65g5__AsymTail_D10_P12_F8_T15` 实现 **`10Y 81.0% 胜率 / +512.0%`（`ex_top2 = +85.5%`，`80bps 81.0% / +452.4%`，Red-Team `PASS`，`plat=True`）**。

---

## 二、工程合规、严格 PIT 与 `2024-12-31` 硬截断自证

本次实验全部资产与脚本严格隔离于专属目录 `a2_wave2_burst/`，零改动 `a2_micro_and_frontier/`、一号席目录及 V20/V21/V22，零调用 `yfinance`/`akshare`，全部 SQLite 采用 `?mode=ro`。

| 合规核验项 | 执行标准与避雷落实 | 实测结果 |
|---|---|---|
| **流动性硬门槛** | 全池强制入池信号日 `amt20 >= 2.0 亿`、流通市值 `>= 25 亿`、非北交、非 ST、剔除 PIT `-U/-UW` | 24 只冠军 400+ 笔交易 `< 2.0 亿` 占比 **`0%`**，T1 成交中位数 **`5.2亿至8.97亿`** |
| **W0-3 三层时差规范** | 严禁直接读取当日列，全部映射 **`*_t1`** 列（规避券商研报 `00:00:00` 未来泄露） | 60 个 `wave2_cache` 矩阵全部严格按 `T-1` 对齐 |
| **W0-1/W0-2/贴吧避雷** | 剔除 `头豹研究院`；禁跨年 `eps_pred_y0/y1/y2`；KPL/主营仅用 `pit_avail_date <= T-1`；雪球/股吧仅用 `<= T 15:00` 活跃池百分位 | 零触发违禁字段，防僵尸破产过滤 `not_collapse` 有效拦杀 2018 乐视退等归零股 |
| **缓存截断零偏差** | `wave2_cache_builder.py` 重建至 `2024-12-31`（2,187 天 × 5,828 股，60 矩阵） | `max_abs_diff = 0.0`，`nan_mismatches = 0`，`adj_close - close/qfq = 0.0` |
| **全仿真截断零偏差** | 24 只冠军在截断环境中重跑全量组合仿真并与全样本 `[:2187]` 逐日逐笔对账 | **`max_abs_nav_diff = 0.0`**，**`total_trade_mismatches = 0`** |
| **进程内存约束** | 全程 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10` 分相构建 | 缓存全构建峰值 **`1237.2 MB`**，截断构建 **`1033.6 MB`**，主网格 **`1092.8 MB`**，红队核验 **`758.5 MB`**（全链 `< 1.8 GB`） |

---

## 三、四项正交升级消融实验（`amt20 >= 2.0 亿`，`30bps`）

在 112 组统一网格配置（7 个信号源 × 4 种入场节奏 × 4 组代表性退出）下，不同选股腿的横向均值表现如下：

| 选股腿 (`archetype`) | `n_cfg` | `IS1623 WR` | `IS2123 WR` | `OOS2426 WR` | `IS1624 WR` | `OOS2526 WR` | `2024 均值` | `2025 均值` | `2026 均值` | `10Y WR` | `10Y 收益` | `10Y ex2` | `最大 yr24` | `WR>=80 数量` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D20_2yi_Base` | 112 | 82.5% | 78.8% | 73.2% | 80.7% | 69.9% | +41.0% | +11.0% | -5.0% | 77.0% | +102.3% | +21.5% | +76.5% | 43 |
| `D20_NoTox_2yi` | 112 | 83.0% | 78.8% | 71.9% | 81.1% | 68.2% | +39.8% | +11.0% | -7.2% | 76.4% | +94.4% | +16.8% | +70.9% | 43 |
| `UA2_Strict20_W03` | 112 | 57.4% | 60.5% | 66.5% | 62.0% | 61.7% | **+55.8%** | +13.1% | -7.5% | 61.2% | +77.0% | -4.9% | **+157.1%** | 7 |
| `UA3_Relay_W03_T1` | 112 | 50.6% | 63.2% | 61.4% | 53.6% | 52.6% | +33.9% | +11.8% | -8.3% | 52.7% | +69.3% | +2.3% | +133.3% | 0 |
| `D20_W03_Shield` | 112 | 68.6% | 73.6% | **74.3%** | 72.7% | 67.8% | +24.1% | +11.8% | **+1.6%** | 70.7% | +65.5% | +18.0% | +70.8% | 34 |
| `UX3_W03_StrictGate` | 112 | 53.9% | 62.4% | 64.4% | 56.2% | 60.3% | +48.8% | +12.6% | -7.6% | 56.6% | +61.8% | -13.7% | +157.1% | 2 |
| `UA2_Relay_W03_T1` | 112 | 50.3% | 62.2% | 66.5% | 53.8% | 61.7% | **+61.8%** | +13.1% | -7.5% | 54.9% | +60.0% | -14.4% | **+157.1%** | 4 |
| `UA2_AllBoard_W03_T1` | 112 | 55.9% | 52.8% | 65.0% | 56.8% | 63.4% | +26.9% | +13.0% | -8.9% | 57.8% | +58.4% | -0.1% | +106.9% | 2 |
| `UB3_CleanOversold_2yi` | 112 | 57.3% | 59.2% | 71.1% | 61.6% | **69.7%** | +18.7% | +12.6% | **+2.0%** | 64.1% | +52.5% | +11.2% | +70.8% | 1 |

关键发现拆解：
1. **W0-3 三层信号对 OOS 稳健性与高爆发分化明确**：在 `D20_W03_Shield` 上注入 W0-3 三层机构先行与 Wave 4/5 硬排雷后，`OOS2426 WR` 均值升至 **74.3%** 且 `2026` 年均值保持正收益（**`+1.6%`**，同期基础版 `-5.0%`）；在 `UA2_Strict20_W03` 上，彻底消除 2016至2019 创业板 10cm 噪音后，`10Y WR` 由 `54.9%` 提纯至 `61.2%`，但大年单腿直接押前强弹性龙头仍需承受熊市反抽（如 `2024-01-25`）的胜率稀释。
2. **Two-Stage 阶段接力是「提胜率 × 保爆发」真正破局点**：直接单腿用 `UA2/UA3` 会导致底部左侧阶段接错高波弱票，而 **`D20` 底部铁盾（恐慌底部期）-> `UA2/UA3/UX2`（市场站稳均线或集群二段接力期）** 的两阶段机制，把单腿复合收益直接推升至 **`+813.5%` 至 `+1077.8%`**，且 `ex_top2` 同步拉升至 **`+257.6%` 至 `+419.7%`**。
3. **多波集群阶梯（Ladder）贡献**：`Ladder_S1_F616`（360 组均值 `10Y +93.5%`、`2025 +25.5%`）与 `S1_EOD_ge60_causal`（216 组均值 `OOS2426 WR 67.1%`、`2026 +2.0%`）稳居前二；加入 `F7_20` 会增加 2026 震荡期错杀（`2026` 均值 `-25.2%`），纯 `S1 + F6_16` 或 `V3Pol_Combo` 表现更干净。

---

## 四、双盲切分（口径 A / 口径 B）冠军清单与三档滑点/剪刀/高原全景

所有候选均严格仅在对应 IS 样本锁参选出（零偷看 OOS），随后统一接受 `30 / 50 / 80bps` 滑点、`ex_top1/2/3` 剪刀、±18% 参数高原（`plat`）与逐年盲考。

### 4.1 核心单腿冠军（Split A `16-23 -> 24-26` & Split B `16-24 -> 25-26`）

| 角色标签 | 策略配置简述 | 笔数 | `plat` | 口径 A (`IS -> OOS`) | 口径 B (`IS -> OOS`) | `2024 / 2025 / 2026` | `30bps 10Y (WR/Ret/ex2/MDD)` | `80bps 10Y (WR/Ret/ex2)` | 红队裁决 |
|---|---|---:|:---:|---|---|---|---|---|---|
| `BENCH_S1_SHIELD_CAUSAL` | `S1_EOD_ge60_causal` × `D20_W03_Shield` × `Cluster_1slot` × `Fixed_10d` | 14 | **`True`** | `83.3%/+66.5%` -> **`87.5%/+135.1%`** | `87.5%/+115.7%` -> **`83.3%/+81.5%`** | `+29.5% / +40.4% / +29.2%` | **`85.7% / +291.6% / +133.6% / -17.4%`** | **`85.7% / +266.0% / +120.5%`** | **`PASS`** |
| `BENCH_S1_SHIELD_W2B` | `S1_EOD_ge60` × `D20_W03_Shield` × `Cluster_1slot` × `Fixed_10d` | 13 | **`True`** | `83.3%/+66.5%` -> **`100.0%/+176.9%`** | `87.5%/+115.7%` -> **`100.0%/+113.8%`** | `+29.5% / +40.4% / +52.2%` | **`92.3% / +361.2% / +175.1% / -16.0%`** | **`92.3% / +332.2% / +160.4%`** | **`PASS`** |
| `SPLIT_B_DUAL_FRONTIER` | `V3Pol_Combo` × `D20_2yi_Base` × `T1_2slot` × `AsymTail_P15_Heat` | 16 | **`True`** | `100.0%/+97.9%` -> **`90.0%/+90.1%`** | `100.0%/+242.0%` -> `75.0%/+10.0%` | `+72.8% / +9.3% / +0.6%` | **`93.8% / +276.2% / +92.4% / -27.5%`** | **`87.5% / +261.5% / +86.0%`** | **`PASS`** |
| `SPLIT_A_SHIELD_80WR` | `Ladder_S1_F616` × `D20_W03_Shield` × `Cluster_1slot` × `AsymTail_P12` | 21 | **`True`** | `87.5%/+292.8%` -> `76.9%/+55.8%` | `84.6%/+434.8%` -> `75.0%/+14.4%` | `+36.2% / +21.3% / -5.7%` | **`81.0% / +512.0% / +85.5% / -40.2%`** | **`81.0% / +452.4% / +69.1%`** | **`PASS`** |
| `SPLIT_A_SHIELD_80WR` | `Ladder_S1_F616` × `TSR(W03->UA2_Strict20)` × `1slot` × `AsymTail_W18` | 28 | `False`* | `90.0%/+178.6%` -> `77.8%/+227.9%` | `88.2%/+509.0%` -> `72.7%/+50.0%` | **`+118.6% / +40.5% / +6.7%`** | **`82.1% / +813.5% / +303.0% / -30.1%`** | **`82.1% / +696.1% / +254.8%`** | **`PASS`** |
| `SPLIT_A_PURIFIED_BURST` | `Ladder_S1_F616` × `TSR(W03->UA3_Relay)` × `1slot` × `AsymTail_W18` | 38 | **`True`** | `75.0%/+327.1%` -> `66.7%/+175.8%` | `74.1%/+873.8%` -> `63.6%/+20.9%` | **`+128.0% / +15.6% / +4.6%`** | `71.1% / +1077.8% / +419.7% / -30.1%` | `71.1% / +876.4% / +335.1%` | `PASS_WITH_CAVEATS` |
| `SPLIT_B_BURST200_70WR` | `Ladder_S1_F616` × `TSR(NoTox->UA2_Relay)` × `1slot` × `AsymTail_W18` | 38 | `False`* | `70.0%/+153.0%` -> `72.2%/+182.2%` | `74.1%/+590.0%` -> `63.6%/+3.5%` | **`+172.7% / +33.4% / -22.4%`** | `71.1% / +614.1% / +174.4% / -40.7%` | `71.1% / +492.0% / +129.8%` | `PASS_WITH_CAVEATS` |
| `SPLIT_B_80WR_CHAMP` | `V3Pol_Combo` × `TSR(NoTox->UA2_Strict20)` × `DynSlot_1_2` × `AsymTail_W18` | 11 | `False`* | `100.0%/+104.4%` -> **`85.7%/+167.0%`** | `88.9%/+391.3%` -> **`100.0%/+11.1%`** | **`+140.4% / +6.9% / +3.9%`** | `90.9% / +445.7% / +73.4% / -20.3%` | `81.8% / +419.1% / +66.3%` | `PASS_WITH_CAVEATS` |

注：`plat=False*` 均已查清物理原因，非负收益崩盘而是邻域胜率摆幅超 18pp（如 `V3Pol_Combo TSR` 邻域最低 10Y 仍有 `+340.6% / 72.7% WR`；而 `TSR_Ladder_S1_F616->UA2_Relay` 在 ±18% 邻域确实出现了 `-3.7%` 崩崖，因而报告中将其明确降权，不作为主推荐）。同时在 `plat_chk_9d` 敏感性中出现的 `+228.7%`（因 `300290 ST荣科` 提前一天空出槽位恰好卡位 `300622 博士眼镜`）属于日历槽位边界共振，诚实不采信。

### 4.2 双轨帕累托前沿（稳健铁盾腿 × 提纯爆发腿，全 `plat=True` 腿合成）

| 合成方案（铁盾 × 爆发） | 配比 / 模式 | `IS1623 WR / Ret` | `OOS2426 WR / Ret` | `OOS2526 WR / Ret` | `2024 / 2025 / 2026` | `30bps 10Y (WR / Ret / ex2 / MDD)` | `80bps 10Y (WR / Ret / yr24)` |
|---|---|---:|---:|---:|---|---:|---:|
| `V3Pol_Base` × `TSR_UX2_Burst` | **25 / 75 固定** | 86.7% / +391.3% | 76.9% / +86.1% | 71.4% / +33.4% | `+39.5% / +34.2% / -0.6%` | **80.5% / +814.5% / +257.6% / -29.2%** | 78.0% / +725.2% / +35.8% |
| `V3Pol_Base` × `TSR_UX2_Burst` | **50 / 50 固定** | 86.7% / +276.0% | 76.9% / +89.3% | 71.4% / +25.7% | `+50.6% / +25.9% / -0.2%` | **80.5% / +611.7% / +214.1% / -26.0%** | 78.0% / +555.2% / +47.3% |
| `V3Pol_Base` × `TSR_UA3_Burst` | **40 / 60 动态** | 80.8% / +200.8% | 75.0% / +160.5% | 66.7% / +14.9% | **`+126.7% / +15.6% / -0.6%`** | **77.8% / +683.5% / +427.2% / -19.2%** | 75.9% / +583.1% / **+119.9%** |
| `V3Pol_Base` × `TSR_UA3_Burst` | **25 / 75 固定** | 80.8% / +278.8% | 75.0% / +153.1% | 66.7% / +18.2% | **`+114.2% / +14.1% / +3.6%`** | **77.8% / +859.0% / +693.1% / -24.6%** | 75.9% / +720.4% / **+107.3%** |
| `LAD_S1_F616` × `TSR_UA3_Burst` | **25 / 75 固定** | 78.6% / +371.7% | 71.0% / +144.9% | 68.4% / +19.4% | **`+105.1% / +17.1% / +2.0%`** | **74.6% / +1055.1% / +473.8% / -31.6%** | 74.6% / +875.6% / +97.8% |

---

## 五、可复用「策略 1 终审独立红队裁决官」自测实证（`s1_final_redteam_gatekeeper.py`）

为阶段 3/4 合流搭建的一键独立红队裁决官脚本，直接读取原始日线（`a_daily` + `a_delisted_daily` + `bj_daily` + `a_valuation_isst_pit`）与 `auction.db` 高频集合竞价切片，可在 **7.37 秒（峰值 RSS `758.5 MB`）** 内完成全部 24 只策略审计：

1. **基线反杀验证（`a2_micro_and_frontier` 17 只旧策略）**：正确抓出全部 17 只旧策略含 **`9.1%至60.0%`** 的 `signal_amt20 < 2.0 亿` 违规，统一判处 **`BLOCK_MUST_FIX`**。
2. **本轮 24 只冠军自测结果**：**`10 只 PASS`，`14 只 PASS_WITH_CAVEATS`，`0 只 BLOCK_MUST_FIX`**。
   - **原始 K 线与复权对账**：全部 24 只冠军 **`kdiff = 0.0000%`**（`< 0.05%` 阈值），`adj_close != close/qfq_factor` 差值为 **`0.0`**，开盘涨跌停违例 **`0`**。
   - **硬流动性与 09:25 竞价容量**：全部 24 只冠军 `signal_amt20 < 2.0 亿` 为 **`0`** 笔；200 万单笔买单预估开盘冲击中位数 **`37.1bps 至 64.4bps`**；15 笔 `2026-10+` 实盘切片中，14 笔 09:25 竞价撮合额达 **259 万元至 11,645 万元**（200 万元下单仅占竞价 `0.02x至0.77x`），仅 `2026-11-05 301306.SZ 西测测试`（T1 成交 `3.37 亿`）竞价撮合 `146.0 万元`（200 万占 `1.37x`），全面解决小微盘无法成交痛点。
   - 注：部分股票（如 `301269`、`300503`、`300709`、`688249`）在 `auction.db` 中 `09:25:03` 尚未完成撮合广播（`amount=0.0`），而在 **`09:25:06`** 录得真实竞价撮合额（`553万`、`1719万`、`1779万`、`2583万`）；裁决官脚本已做非零广播自适应取样。

---

## 六、产出清单

- 主报告：[s1_a2_wave2_burst_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_a2_wave2_burst_report.md)
- 结构化全指标 JSON：[s1_a2_wave2_burst_report.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_a2_wave2_burst_report.json)
- 全网格 7,438 配置明细 CSV：[s1_a2_wave2_burst_grid.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_a2_wave2_burst_grid.csv)
- 24 冠军逐笔交易流水 CSV：[s1_a2_wave2_champion_trades.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_a2_wave2_champion_trades.csv)
- 可复用红队裁决官脚本：[s1_final_redteam_gatekeeper.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_final_redteam_gatekeeper.py)
- 红队裁决官自测 JSON：[s1_a2_wave2_redteam_verdict.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/s1_a2_wave2_redteam_verdict.json)
- 缓存与仿真引擎：[wave2_cache_builder.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/wave2_cache_builder.py) · [wave2_burst_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/wave2_burst_engine.py) · [wave2_burst_experiment.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/wave2_burst_experiment.py) · [wave2_cache_trunc_20241231_proof.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/a2_wave2_burst/wave2_cache_trunc_20241231_proof.json)

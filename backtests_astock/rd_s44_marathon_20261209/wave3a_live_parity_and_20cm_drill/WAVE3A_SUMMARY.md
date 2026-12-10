# Wave 3A 实盘逐行对齐与 20cm 专项审计报告

`总结论：现役实盘脚本 fast_20cm_ranglu_today.py 真实基线 TRUE_LIVE_S43 两年 80bps 净值为 18,565.37x（高出旧缓存 d80_9 基线 13,613.79x 约 36.4%，因实盘早已上线 B1_250、L2 去大盘闸门与翘翘板，且已删除 L1 A2_ALL）；同时实盘现存两处静默查表空置 bug，修补前 S4.4（去 A2）纯新增组合将实盘推至 36,783.26x，修补两处 bug 后推至 48,721.25x（加 Tier0 SZ 后达 76,444.79x，若同步拿掉 L2 A_bear 则为 79,658.76x）；专项审计确认：L1 禁止恢复 A2_ALL（全口径稳定拖累），L2 A_bear 即使在 2021 至 2024 熊市也呈负向（可删），B2_clean 不可放开农与种业豁免（2026 年 9 月 2 日神农种业实盘按 V1.1 出场亏损 1.78% 且 sw2=6），sw2_max_stk>=4..5 为 L1+L4 真高原（仅限 L1+L4，严禁外推至 L2、1进2 与 2进3）。`

---

## 一、Q3.1 现役实盘逐行审计与 TRUE_LIVE_S43 边际归因

### 1.1 现役脚本与旧缓存 `d80_9` 的规则差异核对

逐行读取只读文件 [fast_20cm_ranglu_today.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/fast_20cm_ranglu_today.py) 后，确认旧缓存 `d80_9` 与现役实盘存在三类实质差异：

1. **实盘早已上线但旧缓存缺失的规则**：
   - `L4`：`B1_250` 软扣分（最多扣 8 分）、`B2` 传统与冷门生物医药否决、`C1K_OV`（中证 1000 破 20 日线跳过海外链，`L1` 同样开启）。
   - `L2`：保留 `C2`（同口径公募增 8 家以上否决，股东户数或研报过热扣 5 分保底 `70.01`）；已新增翘翘板 `prev_quad1 +6` 与 `t1_sec_leaders==0 扣 6`；已删除大盘 `tape_g` 扣分、`A_bounce`、`tech_beta`、`B_def`、`k_flk` 与 `C_chip`；仍保留 `A_bear`（`w_us_bear=6.0`）。
   - `L1`：已删除 `A2_ALL`、`kpl_sol7`、`kpl_flk5`、`d10_ret5_rk` 与 `cross_res`。
   - 排序：三条腿各取最高分 1 只后统一按 `score_uni` 混排（无腿间优先级，即等权 `Prio 13.0`）。
2. **现役脚本两处静默查表空置 bug（只读发现，未改生产代码）**：
   - **KPL 列表解析错位**（`_load_kpl_recent` 第 203 行）：`kpl_plates_2018_2026_merged.jsonl` 中股票元素为列表（首项才是 6 位代码），实盘直接 `str(s)` 导致 `stk_plate` 匹配全空，`L1 Branch B` 死掉且 `L2`/`L4` KPL 特征归零。
   - **知识星球题材表层名错配**（`_load_zsxq_context` 第 346 行）：实盘去 `zsxq_theme_pit_features.parquet` 过滤 `theme_layer == "KPL_THEME"`，但该表只有 `SW2` 与 `SUB_THEME` 两层，匹配 0 行导致 `thm_map` 全空（真实 `KPL_THEME` 在 `zsxq_industry_ts_pit.parquet`）。
   - 2025 年 2 月 13 日至 2026 年 12 月 3 日三腿达标总次数的实测对比：`on_disk` 现状为 `L1=6 / L2=57 / L4=137`；仅修 KPL 列表解析为 `L1=6 / L2=102 / L4=139`；两处全修为 `L1=44 / L2=139 / L4=139`。

### 1.2 核心净值对照表：旧缓存基线 vs 真实实盘基线 vs 每项纯新增优化

所有组合均在 2025 年 1 月 2 日至 2026 年 12 月 3 日严格 `PIT（点时点）` 单槽位模拟（同期沪深 300 净值为 `1.0912x`，其中 2025 年 `1.1475x`、2026 年 `0.9509x`）。详细数据见 [q31_bridge_and_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q31_bridge_and_ablation.csv)、[q31_trade_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q31_trade_diffs.csv) 与 [q31_chained_luck_stripped.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q31_chained_luck_stripped.csv)。

| 口径与方案 | 2025 80bps | 2026 80bps | 2026 去前三 | 2Y 80bps | 2Y 30bps | 2Y 去前三 | 2Y MDD | Calmar（卡尔玛） | DROP / ADD（纯桥接） | 链式运气核验 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 旧缓存基线 `d80_9` | 84.08x | 161.91x | 69.68x | 13,613.79x | 29,052.30x | 1,932.69x | 38.79% | 475.86 | 对照组 | 无 |
| 旧缓存 `d80_9 + W1` | 153.54x | 191.65x | 82.48x | 29,425.45x | 62,668.01x | 4,177.40x | 38.79% | 727.74 | 对照组 | 无 |
| **真实实盘 `TRUE_LIVE_S43(on_disk)`** | **123.44x** | **150.40x** | **64.73x** | **18,565.37x** | **36,302.24x** | **2,635.64x** | **38.79%** | **564.64** | **0 / 0（0）** | **真实实盘零点** |
| `(a)` 仅恢复 `L1 A2_ALL` | 123.44x | 136.45x | 58.73x | 16,842.53x | 32,768.27x | 2,391.06x | 38.79% | 535.13 | 1 / 0（0） | 无（纯负向砍盈利） |
| `(b)` `W1 (Ice>=3 + A1..A4)` | 170.73x | 137.99x | 59.39x | 23,559.02x | 45,149.52x | 3,344.57x | 38.79% | 643.86 | 6 / 2（0） | 零桥接；剥 Top1 仍 23,450.05x |
| `(c)` 仅加优先级 `L4>L2>L1` | 123.44x | 185.63x | 79.90x | 22,914.24x | 44,805.91x | 3,253.03x | 38.79% | 634.09 | 1 / 1（0） | 同日直换美埃科技 +15.15% |
| `(d)` 仅 `L1+L4 sw2>=4` | 156.15x | 150.40x | 64.73x | 23,485.22x | 45,462.93x | 3,334.09x | 27.43% | 908.94 | 2 / 0（0） | 零新增纯删亏（云从跌19.44%） |
| `(e)` `L1 W2DT 扣6 + 688 扣4` | 123.44x | 150.40x | 64.73x | 18,565.37x | 36,302.24x | 2,635.64x | 38.79% | 564.64 | 0 / 0（0） | `on_disk` L1 仅 6 笔未命中 |
| **纯新增组合 `b+c+d+e`（无 A2）** | **215.97x** | **170.32x** | **73.30x** | **36,783.26x** | **69,787.74x** | **5,221.96x** | **24.02%** | **1,328.84** | **9 / 3（0）** | **零桥接；剥 Top1 仍 29,802.20x** |
| 纯新增组合 `a+b+c+d+e`（含 A2） | 215.97x | 154.51x | 66.50x | 33,369.83x | 62,994.02x | 4,737.37x | 24.02% | 1,259.47 | 10 / 3（0） | A2 砍掉宏景科技（+10.23%） |
| 修复两处静默 bug（裸基线） | 132.87x | 161.76x | 69.62x | 21,493.31x | 44,148.46x | 3,051.31x | 38.79% | 612.11 | 6 / 14（11） | **有链式运气**（剥全桥接跌至 16,842.94x） |
| 修复两 bug + 仅 `(e)` | 132.87x | 166.08x | 71.48x | 22,068.05x | 45,101.68x | 3,132.90x | 38.79% | 621.07 | 2 / 1（0） | 在修 bug 后 `(e)` 避开优刻得（跌9.22%） |
| **修复两 bug + 组合 `b+c+d+e`** | **233.75x** | **208.43x** | **89.71x** | **48,721.25x** | **97,591.77x** | **6,916.74x** | **24.02%** | **1,551.14** | **10 / 13（10）** | **稳健**（剥全桥接仍 **36,342.75x**，剥 Top1 为 39,244.81x） |
| 修复两 bug + 组合 `a+b+c+d+e` | 233.75x | 189.09x | 81.38x | 44,199.98x | 88,091.38x | 6,274.87x | 24.02% | 1,470.20 | 11 / 13（10） | A2 在修 bug 后仍为纯负向 |
| 叠加 Tier0 SZ（实盘口径基线） | 170.73x | 201.64x | 87.74x | 34,425.53x | 65,250.42x | 4,887.24x | 38.79% | 793.43 | Tier0 对照 | 含 W1 |
| 叠加 Tier0 SZ（`on_disk` + `bcde`） | 215.97x | 248.87x | 108.29x | 53,749.40x | 100,857.76x | 7,630.56x | 24.02% | 1,637.27 | 3 / 1（0） | 零桥接；剥 Top1 为 43,548.35x |
| **叠加 Tier0 SZ（修两 bug + `bcde`）** | **233.75x** | **327.03x** | **142.30x** | **76,444.79x** | **151,443.10x** | **10,852.53x** | **24.02%** | **1,987.28** | **4 / 11（10）** | **稳健**（剥全桥接仍 **53,105.70x**，远超 34,425.53x） |

### 1.3 Q3.1 关键纠偏

1. **真实实盘起点是 `18,565.37x`，不是 `13,613.79x`**：`d80_9` 到 `TRUE_LIVE_S43` 多出来的 36.4% 已经是线上正在运行的成果，绝不能算进 S4.4 新功劳。注：`2026 年 1 月 27 日 网宿科技换优刻得` 在实盘中已经发生；而 `Prio L4>L2>L1` 的真实增量来自 `2026 年 6 月 26 日` 将同日 `L2 帝奥微（跌6.70%）` 换为 `L4 美埃科技（+15.15%）`。
2. **禁止在实盘上恢复 `L1 A2_ALL`**：无论是 `on_disk`（`18,565x` 降至 `16,843x`）、`TRUE_LIVE_W1`（`23,559x` 降至 `21,373x`）还是修完 bug 的 `LIVE_KPL_ZSXQ_FIXED`（`21,493x` 降至 `20,020x`），恢复 `A2_ALL` 都净亏，核心原因是事件状态净扣分直接杀掉了 `2026 年 3 月 13 日 宏景科技（+10.23%）` 与 `2026 年 4 月 2 日 智立方（+11.36%）`。Wave 2B 中 `A2_ALL` 正向只是配合旧 `sol/flk` 算分的局部现象。
3. **仅修两处静默 bug 必须同步配合 `S4.4(bcde)`**：单修 bug 会把净值从 `18,565x` 推到 `21,493x`，但全是靠 11 笔纯桥接链式运气撑起来的（剥掉桥接后反跌至 `16,842.94x`，因为修完 ZSXQ 放出 `2026 年 2 月 13 日 L1 优刻得 跌9.22%` 与 `2025 年 8 月 7 日 新瀚新材 跌9.36%`）。但把修 bug 与 `S4.4(bcde)` 合并后，`sw2>=4` 与 `W2DT/688 扣分` 刚好把优刻得拦掉并换成 `海联讯（+3.80%）`，使得剥掉全部 10 笔纯桥接后仍高达 `36,342.75x`（80bps 两年），真正扎稳收益。

---

## 二、Q3.2 L2 `A_bear` 与 `B2_clean` 农与种业豁免 5 年 IS vs 2026 OOS 消融

### 2.1 `L2 A_bear` 5 年（含 2021 至 2024 熊市）与 S4.3 合盘检验

`结论：L2 的 A_bear 不是熊市防线，可安全删除（0 自由度简化）。即使在 2021 至 2024 年 4 年熊市中，删除 A_bear 在 L2 现役打分（含翘翘板）、无翘翘板版本与旧版 L2_C2_Orig 上均同步抬升净值并降低最大回撤；在 2025 与 2026 OOS 上同样全线正向。`

详细数据见 [q32_l2_abear_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_l2_abear_5y.csv)、[q32_l2_abear_cases.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_l2_abear_cases.csv) 与 [q32_l2_abear_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_l2_abear_s43.csv)。

| 5 年口径与变体 | 2021 至 2024 80bps (N) | 2025 80bps (N) | 2026 OOS 80bps (N) | 5Y 80bps (N) | 5Y 30bps | 5Y 去前三 | 5Y MDD | Calmar（卡尔玛） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L2 现役含翘翘板` 基线 `w=6` | 0.2968x (38) | 0.8644x (43) | 5.2796x (47) | 1.3544x (128) | 2.5776x | 0.6354x | 82.83% | 0.06 |
| `L2 现役含翘翘板` 裸删 `w=0` | 0.3796x (43) | 0.9007x (44) | 5.9956x (50) | 2.0501x (137) | 4.0824x | 0.9618x | 77.11% | 0.17 |
| `L2 现役含翘翘板` IS 重置均值 `w=0` | 0.4146x (37) | 0.9007x (44) | 5.9956x (50) | 2.2388x (131) | 4.3256x | 1.0503x | 75.01% | 0.19 |
| `L2 现役含翘翘板` 减半 `w=3` | 0.3548x (40) | 0.9007x (44) | 5.9956x (50) | 1.9163x (134) | 3.7588x | 0.8990x | 78.61% | 0.15 |
| `L2 现役含翘翘板` 仅重熊 `bsev>=0.5` | 0.3167x (40) | 0.9007x (44) | 5.8622x (48) | 1.6720x (132) | 3.2469x | 0.7844x | 80.91% | 0.11 |
| `L2_C2_Orig` 基线 `w=6` | 0.3403x (36) | 1.1103x (30) | 5.5281x (39) | 2.0885x (105) | 3.5408x | 0.8488x | 76.22% | 0.17 |
| `L2_C2_Orig` 裸删 `w=0` | 0.3480x (37) | 1.1636x (32) | 10.5057x (45) | 4.2536x (114) | 7.5452x | 1.7219x | 74.51% | 0.37 |

**物理归因与 S4.3 合盘实测**：
1. 在全市场 418 只 `L2` 候选中，美股费城半导体承压（`bear_sev > 0`）共有 117 笔；现役打分中被 `A_bear` 直接压到 70 分以下（且 C2 合规）共 12 笔：2021 至 2024 年 7 笔（4 胜 3 负，均值 `+1.39%`，含时代电气 `+8.36%`、绿的谐波 `+12.75%`、心脉医疗 `+4.32%`），2025 年 1 笔（2025 年 9 月 4 日 科新机电 `+4.20%`），2026 年 4 笔（3 胜 1 负，均值 `+1.72%`，含惠城环保 `+11.03%`）。当美股下跌时，A 股公募单日仍净买入 0.8 亿以上的 20cm 首板多为国产替代与内循环方向，无差别用 `SMH` 跌势扣分反而误杀自主可控主线。
2. 在 `TRUE_LIVE_S43(on_disk)` 与 `TRUE_LIVE_W1` 上，由于两处静默 bug 压低了 L2 整体得分，删掉或减半 `A_bear` 净值无变化（维持 `18,565.37x` 与 `23,559.02x`）；但在修完两处 bug 的合盘上，删除 `A_bear` 均零替换多抓住 1 笔 2025 年 9 月 4 日 科新机电（`+4.20%`）：
   - `LIVE_KPL_ZSXQ_FIXED`：`21,493.31x` 升至 `22,396.96x`（2025 年 `132.87x` 升至 `138.46x`）。
   - `FIXED_Combo_bcde`：`48,721.25x` 升至 **`50,769.64x`**（2025 年 `233.75x` 升至 `243.58x`，30bps 两年达 `102,207.40x`，Calmar（卡尔玛）由 `1,551.14` 升至 `1,586.69`）。
   - `FIXED_Tier0 + bcde`：`76,444.79x` 升至 **`79,658.76x`**（30bps 两年 `158,605.65x`，Calmar（卡尔玛）`2,032.80`）。

### 2.2 `B2_clean` 农与种业豁免 5 年 IS vs 2026 OOS 审计

`结论：B2_clean 必须原样保留，绝不可放开农与种业豁免。2026 年 9 月 2 日 300189 神农种业按实盘 V1.1 四分支出场实际亏损 1.78%（且当日 sw2_max_stk=6），放开农与种业豁免会导致 TRUE_LIVE_S43 净值下跌 15.6%（18,565.37x 跌至 15,676.56x）。`

从 `panel20_enriched.parquet` 无删减重建 2021 至 2026 年全部 800 笔 `L4` 候选（含被 `B2` 与关键词黑名单拦截的 29 笔），详细数据见 [q32_b2_agri_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_5y.csv)、[q32_b2_agri_cases.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_cases.csv)、[q32_b2_agri_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_s43.csv) 与 [q32_b2_agri_s43_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_s43_diffs.csv)。

| 口径与方案 | 2021 至 2024 (N) | 2025 (N) | 2026 OOS (N) | 5Y / 2Y 80bps | 5Y / 2Y 30bps | MDD | Calmar（卡尔玛） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L4` 5Y 现役实盘 `B2` | 22.1039x (166) | 3.6323x (40) | 2.9268x (41) | 234.9888x (247) | 813.5201x | 49.50% | 3.06 |
| `L4` 5Y 豁免 `农\|种` | 25.5209x (169) | 3.6323x (40) | **2.8748x (42)** | 266.4912x (251) | 941.3213x | 49.50% | 3.16 |
| `L4` 5Y 完全删除 `B2` | 23.8004x (172) | 3.1541x (42) | 2.8748x (42) | 215.8085x (256) | 781.7015x | 53.45% | 2.76 |
| `TRUE_LIVE_S43` 现役 `B2` | 无 | 123.44x | 150.40x | 18,565.37x | 36,302.24x | 38.79% | 564.64 |
| `TRUE_LIVE_S43` 豁免 `农\|种` | 无 | 123.44x | **127.00x** | **15,676.56x** | **30,653.54x** | 38.79% | 514.37 |
| `TRUE_LIVE_S43` 完全删除 `B2` | 无 | 129.41x | **127.00x** | 16,435.62x | 32,396.96x | 38.79% | 527.96 |
| `FIXED_Combo_bcde` 豁免 `农\|种` | 无 | 233.75x | 208.43x | 48,721.25x | 97,591.77x | 24.02% | 1,551.14 |

**全样本个案解剖**：
1. 2021 至 2026 年 `L4` 被 `RE_TRAD` 拦截且与农业牧业相关的全部个股仅有 11 行次，其中真正达到 `old_score_uni >= 70` 且通过海外链闸门的一共只有 **5 笔**：2021 年 3 月 18 日 神农科技（`+1.31%`）、2022 年 4 月 12 日 神农科技（`+3.65%`）、2024 年 5 月 10 日 美农生物（实属化学制品行业，`+9.95%`，`sw2_max_stk=7`）、2024 年 12 月 11 日 西部牧业（饮料乳品，`+8.51%`，`sw2_max_stk=11`）以及 2026 年 9 月 2 日 神农种业（**亏损 `1.78%`**，`30bps` 亏 `1.28%`，`sw2_max_stk=6`）。
2. 在 `TRUE_LIVE_S43` 中若豁免 `农|种`，2026 年 9 月 2 日买入神农种业不仅自身亏损 `1.78%`，且占用槽位至 9 月 3 日收盘，直接链式挤掉 9 月 3 日 `s_1to2 博云新材（+3.34%）` 与 9 月 7 日 `s_high 国芳集团（+11.32%）`，外加多买 9 月 4 日 `s_2to3 信达地产（亏1.10%）`，纯属负收益且典型单笔过拟合诱饵。另外在 `FIXED_Combo_bcde` 下由于 `sw2_max_stk >= 4` 会自然挡住 `sw2=6` 的神农种业，结果不变，仍无需改写 `B2_clean`。

---

## 三、Q3.3 `sw2_max_stk >= 3 / 4 / 5 / 6` 参数高原与跨策略检验

### 3.1 `L1+L4` 参数高原：5 年与 S4.3 合盘完整检验

`结论：在 L1+L4 上，sw2_max_stk >= 4 与 >= 5 构成双峰宽阔高原（仅 >= 4 同时满足 5 年 IS、2026 OOS 与 S4.3 合盘全面优于不限制），而 >= 3 在 2021 至 2024 年误杀正常 3 板主线票导致 5 年净值腰斩。`

详细数据见 [q33_sw2_plateau_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_sw2_plateau_5y.csv)、[q33_sw2_plateau_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_sw2_plateau_s43.csv) 与 [q33_plateau_s43_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_plateau_s43_diffs.csv)。

| 检验域（80bps） | 不限制 `NoCap` | `sw2>=3` | `sw2>=4`（推荐） | `sw2>=5` | `sw2>=6` | 高原结论 |
|---|---:|---:|---:|---:|---:|---|
| 5Y `L4` 独立（Calmar） | 214.68x (2.98) | 110.59x (2.45) | **264.65x (3.16)** | **317.96x (3.32)** | 270.16x (3.18) | `>=3` 腰斩；`>=4..6` 均显著优于不限制 |
| 5Y `L1` 独立（Calmar） | 8.62x (1.32) | 7.61x (1.50) | **10.34x (1.68)** | **10.09x (1.66)** | 10.09x (1.66) | `>=4` 为全局峰值且 `>=4..6` 高原平滑 |
| 5Y `L1+L4 (Prio4>1)` | 250.90x (3.03) | 95.83x (2.28) | **288.36x (3.15)** | **356.70x (3.33)** | 303.07x (3.19) | `>=4..5` 连续跨 21至24 / 25 / 26 正向 |
| 5Y 三腿混排 `Prio4>2>1` | 474.27x (3.32) | 163.01x (2.48) | 467.46x (3.31) | **652.83x (3.61)** | 554.68x (3.46) | `>=4` 受 2026 L1 一笔略降但 21至24 / 5Y Calmar 稳 |
| `TRUE_LIVE_S43` 2Y | 18,565.37x (38.79%) | 24,031.05x (27.43%) | **23,485.22x (27.43%)** | **23,044.70x (27.43%)** | 18,565.37x (38.79%) | `>=3..5` 高原一致（MDD 降 11.36pp） |
| `TRUE_LIVE_W1` 2Y | 23,559.02x (38.79%) | 29,958.66x (23.23%) | **29,802.20x (24.02%)** | **29,243.19x (24.02%)** | 23,559.02x (38.79%) | `>=3..5` 高原平滑，Calmar 升破 1,170 |
| `LIVE_KPL_ZSXQ_FIXED` 2Y | 21,493.31x (38.79%) | 31,214.46x (27.43%) | **30,505.47x (27.43%)** | 26,679.08x (27.43%) | 21,493.31x (38.79%) | `>=4` 比 `>=5` 多拦下 2026 年 2 月 13 日 优刻得(跌9.22%) |
| `FIXED_W1+Prio+e` 2Y | 39,251.02x (38.79%) | 48,977.03x (23.23%) | **48,721.25x (24.02%)** | **48,721.25x (24.02%)** | 39,251.02x (38.79%) | `>=3..5` 合盘高原极稳（Calmar 1,551 至 1,608） |

### 3.2 跨策略推广审计：`L2`、`s_1to2` 与 `s_2to3` 全部禁止套用 `sw2>=4`

`结论：同板块 sw2_max_stk >= 4 虹吸砍单只属于 L1+L4（低开后排首板）结构特征；直接套用于 L2（20cm 真公募）、s_1to2（10cm 1进2）与 s_2to3（10cm 2进3）在 5 年与 2025 至 2026 合盘上全线负向，严禁推广。`

详细数据见 [q33_cross_strat_buckets.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_cross_strat_buckets.csv) 与 [q33_cross_strat_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_cross_strat_s43.csv)。

| 策略与检验口径 | 5Y `NoCap` | 加 `sw2>=3` | 加 `sw2>=4` | 加 `sw2>=5` | S4.3 `FIXED_Combo_bcde` 影响（`>=4`） | 条件分桶与物理原因 |
|---|---:|---:|---:|---:|---|---|
| **L2（现役含翘翘板 5Y）** | 1.3544x | 0.6665x | 1.2472x | 1.2446x | **48,721.25x 跌至 37,636.04x（跌22.8%）** | 2026 OOS 中 `sw2>=4` 3 笔均值 `+6.27%`（含 8 月 12 日万邦医药 +24.15%），L2 买的是公募大单主导而非后排跟随 |
| **L2（`OrigC2` 5Y）** | 2.0885x | 1.2984x | 1.8802x | 1.9192x | 同上（单日 0 替换重伤） | 同上，2026 OOS `sw2>=4` 2 笔均值 `+13.97%` |
| **s_1to2（10cm 1进2 5Y）** | **252.8962x** | 57.3428x | 125.5151x | 182.9213x | `>=4` 为 0 触发；`>=3` 暴跌至 27,248.05x | 选股池 `sw2>=3` 5 年胜率 `81.2%` 均值 `+10.60%`、`sw2>=4` 胜率 `88.9%`（反而是主线确认信号） |
| **s_2to3（10cm 2进3 5Y）** | **266.8433x** | 219.8664x | 233.7085x | 233.7085x | `>=4` 为 0 触发（48,721.25x 不变） | `sw2>=4` 在 5 年入选仅 3 笔均值 `+9.58%`（胜率 `66.7%`），连板前排不惧同板块高标 |

---

## 四、产出文件清单（全部只读回测产出，生产代码零修改）

1. 镜像引擎与 2025 至 2026 缓存：[_w3a_live_mirror.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/_w3a_live_mirror.py)、[step1_build_live_parity_cache.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/step1_build_live_parity_cache.py)
2. Q3.1 脚本与明细：[step2_q31_marginal_attribution.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/step2_q31_marginal_attribution.py)、[q31_bridge_and_ablation.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q31_bridge_and_ablation.csv)、[q31_trade_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q31_trade_diffs.csv)、[q31_chained_luck_stripped.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q31_chained_luck_stripped.csv)
3. Q3.2 脚本与明细：[step3_q32_l2_abear_and_b2_agri.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/step3_q32_l2_abear_and_b2_agri.py)、[_q32_helpers.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/_q32_helpers.py)、[q32_l2_abear_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_l2_abear_5y.csv)、[q32_l2_abear_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_l2_abear_s43.csv)、[q32_l2_abear_cases.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_l2_abear_cases.csv)、[q32_b2_agri_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_5y.csv)、[q32_b2_agri_cases.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_cases.csv)、[q32_b2_agri_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q32_b2_agri_s43.csv)
4. Q3.3 脚本与明细：[step4_q33_sw2_plateau_cross_strat.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/step4_q33_sw2_plateau_cross_strat.py)、[q33_sw2_plateau_5y.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_sw2_plateau_5y.csv)、[q33_sw2_plateau_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_sw2_plateau_s43.csv)、[q33_cross_strat_buckets.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_cross_strat_buckets.csv)、[q33_cross_strat_s43.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill/q33_cross_strat_s43.csv)

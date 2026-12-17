# 10cm 五大主策略与反攻逐因子留一法敲除消融报告（W7）

`总结论：现役 6 条 10cm 主策略（s_1to2、s_2to3、s_3to4、s_4to5、s_high、s_fangong）共 129 项在役独立因子中，真正通过 5 年 IS 与 OOS 双正、去 Top-2 极值、S6.1 去运气与 BH-FDR 全套红线的可敲除计分因子为 0 项；仅 s_3to4 的 4 项零触发僵尸因子（T15、T18、T21、T09，含 S61_OH3 口径下仍为 0 换手）可安全清理；其余看似改善的因子（如 s_4to5 的 thufri/quant_sell 联合敲除在 M3 塌方 -36.0%，s_2to3 的 P4_3 进 S6.1 M2 跌 -47.1%，s_high 的 f_n_zt 5 年护城河跌 -27.84%）均属伪改善或真护城河，严禁盲目敲除。`

---

## 零、三栏终审裁决总表（全量 129 项实测）

口径说明：基准取 2021 年 11 月 16 日至 2026 年 12 月 3 日 `PIT`（点时点）历史池（`s_high` 截止 2026 年 10 月 29 日，`s_high` 采用 `S6.0` 已删 `f_qu1`/`f_kpl_theme`/`f_top_locked` 口径），同时检验独立单策略（`80bps` 与 `120bps`）及 `S6.1` 单仓轮动仿真（含 `Luck-Strip` 去运气、`Top-2 Win Trim`、日等权 `DEW`、减沪深 300 净超额 `ex300`）。多重检验总计 `N_tests = 129`（BH-FDR 全部 `>= 0.0929`）。

### 0.1 栏①【硬过关建议敲除 / 僵尸因子清理】

1. **实质计分因子敲除：0 项**。没有任何一个在役计分因子满足「IS 不降 + OOS 与 2026 双正 + `S6.1` 去运气不伤 M2/M3/MDD + 去 Top-2 仍正」。
2. **纯僵尸零触发因子清理（4 项，全部位于 `s_3to4` [live_3to4_v40_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/live_3to4_v40_engine.py)）**：

| 策略 | 因子名（源码位置） | 分值机制 | 有效池非零命中（`N=156`） | 独立 5 年变动（80/120bps） | `S6.1` 基线与 `S61_OH3` 变动 | 处置建议 |
|---|---|---|---|---|---|---|
| `s_3to4` | `f_T15_peers_nuke`（L231） | 队友均开 `<-1.5%` 扣 10 | `1`（`>=90` 档 `0` 笔） | `0/0` 笔，`0.00%` | 单删与 4 项联删均 `0/0` 笔，`0.00%` | 僵尸因子可清理（S4.4 已标死项） |
| `s_3to4` | `f_T18_csi_drop`（L240） | 沪深 300 破位扣 8 | `5`（`>=90` 档 `1` 笔） | `0/0` 笔，`0.00%` | 单删与 4 项联删均 `0/0` 笔，`0.00%` | 僵尸因子可清理（S4.4 已标死项） |
| `s_3to4` | `f_T21_lh3`（L221） | 拉萨 `>=3` 家扣 5 | `3`（`>=90` 档 `2` 笔） | `0/0` 笔，`0.00%` | 单删与 4 项联删均 `0/0` 笔，`0.00%` | 僵尸因子可清理（S4.4 已标死项） |
| `s_3to4` | `f_T09_seal_early`（L196） | 09:36 至 10:30 封板加 3 | `51`（`>=90` 档 `28` 笔） | `0/0` 笔，`0.00%` | 单删与 4 项联删均 `0/0` 笔，`0.00%` | 僵尸因子可清理，且无偏母池 2026 反转 `-15.37pp` |

3. **历史已清理项复核确认（5 项）**：`s_1to2` [fast_1to2_today.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/fast_1to2_today.py) 的 `f_sp_nbad`（L1402）与 `f_bon_tp_ir`（L1453）已于 S4.4 移除；`s_high` [fast_high_dragon_today.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/fast_high_dragon_today.py) 的 `f_qu1`、`f_kpl_theme`、`f_top_locked` 已于 S6.0（L1026 至 L1047）置零。

### 0.2 栏②【灰色边界 / 交 Buwen 拍板清单（正反数据全透明）】

下表覆盖全部在部分窗口看似改善、但未过全部防过拟合死线的 17 项因子（均给出 `120bps` 指标与正反换仓细节）：

| 策略 | 因子 | 独立 IS | 独立 OOS | 独立 2026 | 独立 5Y (`80/120`) | 独立 `diff_st2` | 等笔数 `eqN` | `S6.1` M2 (`casc`) | `S6.1` M3 (`casc`) | 关键利弊与换仓事实 |
|---|---|---|---|---|---|---|---|---|---|---|
| `s_fangong` | `fg_sw2_rk` | `+7.42%` | `+0.60%` | `+0.60%` | `+8.06% / +8.06%` | `-44.43%` | `+8.06%` | `+3.4% (+3.4%)` | `0.0% (0.0%)` | 仅 4 浪有收益差（`300316` 替 `300857` `+6.22pp`），OOS 仅 1 浪 `+0.61pp`，`q=0.44` |
| `s_fangong` | `fg_amtr20` | `+6.39%` | `+6.74%` | `+4.76%` | `+13.56% / +13.56%` | `-22.85%` | `+13.56%` | `-2.3% (-2.3%)` | `0.0% (0.0%)` | 独立 8 浪有效，但进 `S6.1` 次日抢占提前平仓使 `2022-10-13` `思瑞浦` 输 `海力风电` |
| `s_fangong` | `fg_is_zt_t0` | `+6.37%` | `+1.89%` | `0.00%` | `+8.37% / +8.37%` | `-19.80%` | `+8.37%` | `0.0% (0.0%)` | `0.0% (0.0%)` | 仅 2 浪收益差（`莱斯信息` 替 `光弘科技`），`S6.1` 无任何变化 |
| `s_fangong` | `fg_m4_t0yz` | `0.00%` | `+5.66%` | `+6.49%` | `+5.66% / +5.66%` | `-11.59%` | `+5.66%` | `0.0% (0.0%)` | `0.0% (0.0%)` | 仅 OOS 3 浪变动（`2025-01-15` 负 `-0.77pp`），`S6.1` 无变化 |
| `s_fangong` | `fg_r1_t0` | `+19.92%` | `-6.18%` | `-5.21%` | `+12.51% / +12.51%` | `-26.19%` | `+12.51%` | `-4.8% (-4.8%)` | `0.0% (0.0%)` | OOS 与 `S6.1 M2` 双负，反攻主涨幅是核心推力不可删 |
| `s_fangong` | `fg_upsh` / `fg_r1_m1` / `fg_sw2_br` | `+3.1%至+3.9%` | `0.00%` | `0.00%` | `+3.12%至+3.89%` | `-25.5%至-1.2%` | `+3.1%至+3.9%` | `-1.6% / +1.4% / 0%` | `0.0% (0.0%)` | OOS 全为 0 改进，`fg_upsh` 在 `S6.1 M2` 偏负 |
| `s_2to3` | `f_P4_3` | `+6.82%` | `+23.83%` | `+17.18%` | `+20.53% / +32.27%` | `-28.98%` | `-69.20%` | `-47.1% (-34.1%)` | `+20.3% (+13.8%)` | 剔除 `*ST皇庭 (+40.9%)` 与 `中马传动 (+21.5%)`，`S6.1 M2` 暴跌且 `2026 -18.1%` |
| `s_2to3` | `f_P3_2` | `-14.52%` | `+51.04%` | `-1.37%` | `+31.22% / +29.11%` | `-19.12%` | `+29.11%` | `-16.1% (-37.0%)` | `-33.5% (-33.5%)` | 仅 2025 偶然占优，IS 与 `S6.1 M2/M3` 全线大亏 |
| `s_2to3` | `f_U5` | `+7.14%` | `0.00%` | `0.00%` | `+8.01% / +7.14%` | `-13.62%` | `+7.14%` | `-6.8% (-6.8%)` | `0.0% (0.0%)` | 仅 IS 变动且 `S6.1 M2` 亏损（放进 `中嘉博创 -7.0%`） |
| `s_2to3` | `f_U4` | `+4.31%` | `-9.18%` | `-9.18%` | `-5.26% / -5.26%` | `-5.26%` | `-5.26%` | `+19.4% (+19.4%)` | `-9.2% (-9.2%)` | IS 放进 `东百集团 (+19.3%)` 但在 M3 换入 `卓郎智能 (-6.1%)` 亏损 |
| `s_4to5` | `f45_env_dow_thufri` | `+49.08%` | `-14.08%` | `+10.47%` | `+30.18% / +28.09%` | `-29.70%` | `+54.39%` | `0.0% (0.0%)` | `+7.6% (+7.6%)` | 2025 大亏 `-22.22%`，且与 `quant_sell` 联合敲除使 `M3` 暴跌 **`-36.0%`** |
| `s_4to5` | `f45_lhb_quant_sell_s45` | `0.00%` | `+8.38%` | `+22.22%` | `+9.26% / +8.38%` | `-11.33%` | `+8.38%` | `0.0% (0.0%)` | `+2.0% (+2.0%)` | 2025 放进 `弘业期货 (-11.3%)`，2026 仅靠 `九阳股份 (+22.2%)` 1 笔 |
| `s_1to2` | `f_auc_plate_yz` | `+4.65%` | `-3.19%` | `-3.19%` | `+0.10% / +1.32%` | `+1.32%` | `-5.21%` | `-7.8% (-7.8%)` | `+2.4% (-2.5%)` | OOS 与 `eqN` 负向，`S6.1 M2 -7.8%` 且 `M3` 去运气反转 `-2.5%` |
| `s_high` | `f_tech` | `0.00%` | `+7.61%` | `0.00%` | `+8.05% / +7.61%` | `0.00%` | `0.00%` | `0.0% (0.0%)` | `0.0% (0.0%)` | 仅 2025 改变 1 笔，`S6.1` 全零变动 |
| `s_high` | `f_early_seal` | `+2.52%` | `0.00%` | `0.00%` | `+2.94% / +2.52%` | `0.00%` | `0.00%` | `+1.4% (+1.4%)` | `0.0% (0.0%)` | 仅 IS 1 笔，OOS 全零贡献 |

### 0.3 栏③【真护城河严禁敲除 / 明确反向建议不动（108 项）】

1. **高标 5 年真护城河与 2026H2 短暂衰减警示（严禁敲除）**：
   - `f_n_zt`（昨日涨停家数）：仅在 `2026H2` 独立回测短暂多出 `+2.77%`（1 笔 `001216 华瓷股份 -2.30%`），但真实 `S6.0` 口径下敲除它导致 **IS `-17.06%`、OOS `-12.99%`、5 年 `-27.84%`，进 `S6.1` 后 M2 去运气 `-22.2%`、M3 `-27.4%`**，属核心环境护城河，严禁敲除。
   - `f_csi5`（5 年 `-11.95%`，`S6.1 M3 -27.4%`）、`f_op2`（5 年 `-14.12%`，`S6.1 M3 -27.4%`）、`f_brk_r10`（5 年 `-39.82%`）、`f_lock_fmcap`（`S6.1 M2 -2.9%`）。
   - `f_lh_heavy`（D1 拉萨买占比 `>=20%` `-10`）、`f_day_surf`（D0 一日游 `-6`）、`sweet_bonus`（`>=88` 后甜区 `+6`）：三者在现有 119 候选池内虽因与其他风控或 `09:25` 同梯队重叠而呈现 `0` 换手，但母池 `f_lh_heavy` 区分度极强（近 1 年 `+5.46pp`），`sweet_bonus` 为高标甜区核心升档机制，**严禁当作僵尸删除**。
2. **各策略其余 100 项正向核心护城河**：敲除后独立 5 年或 `S6.1` M2/M3 显著下滑，全数保持原样。

---

## 一、全 6 策略基线指标与因子盘点

6 条策略独立单槽基线绩效（`80bps` 与 `120bps`，[w7_standalone_loo_all6.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_standalone_loo_all6.csv)）：

| 策略 | 在役打分因子数 | `IS` (`21至24`) | `OOS` (`25至26`) | `2026` | `2026H2` | `5Y` (`80bps` / `120bps`) |
|---|---|---|---|---|---|---|
| `s_1to2` | `34` 活跃（+2 S4.4 已删） | `55` 笔 `7.84x / 6.28x` | `41` 笔 `26.95x / 22.83x` | `21` 笔 `2.12x` | `13` 笔 `1.53x` | `96` 笔 `211.34x / 143.39x` |
| `s_2to3` | `18` 整数 + `ML_cold45` | `72` 笔 `54.22x / 40.54x` | `24` 笔 `5.95x / 5.40x` | `16` 笔 `3.61x` | `8` 笔 `1.37x` | `96` 笔 `322.66x / 218.92x` |
| `s_3to4` | `21`（含 4 僵尸） | `43` 笔 `37.33x / 31.37x` | `32` 笔 `29.55x / 25.97x` | `14` 笔 `2.74x` | `7` 笔 `1.12x` | `75` 笔 `1103.00x / 814.65x` |
| `s_4to5` | `17` | `14` 笔 `2.13x / 2.01x` | `20` 笔 `12.72x / 11.74x` | `12` 笔 `2.26x` | `6` 笔 `1.64x` | `34` 笔 `27.06x / 23.59x` |
| `s_high` | `19` + `sweet`（`S6.0` 口径） | `13` 笔 `1.97x / 1.87x` | `17` 笔 `3.89x / 3.63x` | `11` 笔 `2.26x` | `4` 笔 `1.28x` | `30` 笔 `7.64x / 6.77x` |
| `s_fangong` | `16`（M4 `11` + 5F `5`） | `14` 浪 `4.21x / 3.98x` | `4` 浪 `1.25x / 1.23x` | `3` 浪 `1.25x` | `2` 浪 `1.15x` | `18` 浪 `5.29x / 4.92x` |

---

## 二、联合敲除与共线性塌方验证

`S6.1` 单仓联合仿真覆盖 `P0_S61_Base`（M2 `22,766.7x` MDD `-25.14%`，M3 `92,804.9x` MDD `-26.37%`，DEW 5Y `6.078%`）与 `S61_OH3`（M2 `55,315.3x` MDD `-22.70%`，M3 `94,152.7x` MDD `-26.37%`，DEW 5Y `6.412%`），完整结果见 [w7_s61_portfolio_loo.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_s61_portfolio_loo.csv) 与 [w7_s61_trade_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_s61_trade_diffs.csv)：

1. **`JOINT_4to5_thufri_qsell`（共线性塌方典型）**：单项敲除 `thufri` 或 `quant_sell` 在 M3 分别看似 `+7.6%` 与 `+2.0%`，但**两者同时敲除后在 `S6.1 M3` 暴跌 `-36.0%`**（去运气仍 `-36.0%`，DEW 5Y `-0.056%`）。原因是分数下降区间叠加后于 `2025-05-29` 强行放进 `002366 融发核电 (-14.2%)` 挤出 `300804 广康生化 (+30.4%)`，又于 `2025-06-30` 放进 `001236 弘业期货 (-11.3%)` 挤出 `601606 长城军工 (+13.6%)`。
2. **`JOINT_3to4_4zombies` 与 `JOINT_3to4_OH3_4zombies`（安全验证通过）**：将 `T09`、`T15`、`T18`、`T21` 四项同时置零，无论在 `P0_S61_Base` 还是叠入 W4 新批 `S61_OH3`（`pos20_cc <= 0.50` 净扣 15 分）后，5 年 `0/0` 换手，净值、回撤、DEW 变化均为 `0.00%`。
3. **`JOINT_fg_amtr_zt_swrk`（`s_fangong` 三项联合）**：同时敲除 `fg_amtr20 + fg_is_zt_t0 + fg_sw2_rk`（及再叠 `fg_m4_t0yz`）在 `S6.1 M2` 为 `-0.0%`（`4/4` 换手相互抵消，`DEW 5Y +0.025%`），`M3` 为 `0.0%`。因样本仅 18 浪且受次日抢占影响大，列入栏②供审。
4. **`JOINT_2to3_P43_U5`**：`S6.1 M2` 跌 `-44.2%`（去运气 `-30.5%`），`2026` 跌 `-18.1%`，明确不可删。

---

## 三、代表性进出变动股原始 K 线逐笔核验（14 笔 0 误差）

从 `stock_flow_chip_pit.parquet` 独立读取开盘价、前收盘价与后复权收盘价复算，14 笔跨 6 策略典型变动股开盘涨幅最大绝对误差 **`5.00e-08`**，明细见 [w7_kline_spotcheck.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_kline_spotcheck.csv)：

| 策略 | 测试因子 | 变动 | 买日 | 代码与名称 | K 线开盘涨跌幅 | 池内开盘涨跌幅 | 原始分 / 因子分 | 实盘净收益 `80bps` |
|---|---|---|---|---|---|---|---|---|
| `s_1to2` | `f_auc_plate_yz` | 剔除 | `2022-11-15` | `002737` 葵花药业 | `+7.162%` | `+7.162%` | `305.61 / +10.0` | `-4.06%` |
| `s_1to2` | `f_auc_plate_yz` | 剔除 | `2026-09-14` | `600088` 中视传媒 | `+7.985%` | `+7.985%` | `308.65 / +10.0` | `+2.93%` |
| `s_2to3` | `f_P4_3` | 剔除 | `2021-12-31` | `000056` 皇庭国际 | `+0.000%` | `+0.000%` | `90.00 / +6.0` | `+41.47%` |
| `s_2to3` | `f_P4_3` | 剔除 | `2024-02-01` | `603767` 中马传动 | `-2.254%` | `-2.254%` | `95.00 / +6.0` | `+22.01%` |
| `s_2to3` | `f_P4_3` | 剔除 | `2026-04-09` | `600743` 华远控股 | `+0.457%` | `+0.457%` | `90.00 / +6.0` | `+31.21%` |
| `s_3to4` | `f_T11_ex_reg` | 放进 | `2024-01-29` | `600622` 光大嘉宝 | `+7.443%` | `+7.443%` | `88.00 / -12.0` | `-23.81%` |
| `s_4to5` | `JOINT_thufri_qsell` | 放进 | `2025-05-29` | `002366` 融发核电 | `+3.738%` | `+3.738%` | `111.00 / 0.0` | `-13.82%` |
| `s_4to5` | `f45_lhb_quant_sell_s45` | 放进 | `2025-06-30` | `001236` 弘业期货 | `+4.749%` | `+4.749%` | `111.50 / -2.5` | `-10.97%` |
| `s_4to5` | `f45_env_dow_thufri` | 放进 | `2026-10-09` | `002242` 九阳股份 | `+4.000%` | `+4.000%` | `112.50 / -3.0` | `+22.72%` |
| `s_high` | `f_n_zt` | 剔除 | `2025-05-16` | `002651` 利君股份 | `-5.280%` | `-5.280%` | `95.00 / +10.0` | `+18.59%` |
| `s_high` | `f_n_zt` | 剔除 | `2026-09-24` | `001216` 华瓷股份 | `-0.918%` | `-0.918%` | `94.00 / +10.0` | `-2.30%` |
| `s_fangong` | `fg_sw2_rk` | 剔除 | `2024-09-25` | `300857` 协创数据 | `+1.890%` | `+1.890%` | `77.00 / +3.0` | `+47.23%` |
| `s_fangong` | `fg_sw2_rk` | 放进 | `2024-09-25` | `300316` 晶盛机电 | `+1.090%` | `+1.090%` | `75.00 / +1.0` | `+65.97%` |
| `s_fangong` | `fg_amtr20` | 放进 | `2026-04-09` | `688655` 迅捷兴 | `-1.481%` | `-1.481%` | `88.00 / 0.0` | `+19.17%` |

---

## 四、交付清单

- 主报告：[W7_PRUNE_10CM_REPORT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/W7_PRUNE_10CM_REPORT.md)
- 数据文件：[w7_standalone_loo_all6.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_standalone_loo_all6.csv) | [w7_s61_portfolio_loo.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_s61_portfolio_loo.csv) | [w7_s61_trade_diffs.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_s61_trade_diffs.csv) | [w7_three_column_verdicts.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_three_column_verdicts.csv) | [w7_kline_spotcheck.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/w7_kline_spotcheck.csv)
- 复现脚本：[step1_build_fangong_and_check_parity.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/step1_build_fangong_and_check_parity.py) | [step2_standalone_loo_all6.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/step2_standalone_loo_all6.py) | [step3_s61_portfolio_loo_and_joint.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/step3_s61_portfolio_loo_and_joint.py) | [step4_kline_spotcheck_and_summary.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w7_factor_prune_10cm/step4_kline_spotcheck_and_summary.py)

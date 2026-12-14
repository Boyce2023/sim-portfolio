# RD068 Wave 4A 合体架构因子联合消融与退役核验报告

`总结论：6 项待审因子拆成「3 留 3 删」，G_L50_POL_KICK、F_ATT_ZSXQ_SIL 与 F_DM_CLIMAX 必须保留（KEEP），G_PF7B_PM0、F_DM_LASA1 与 F_DM_LASA5 可安全删除（SAFE_TO_DELETE），L5.1 Wideband Backup 确认零退化退役（RETIRE）。`

## 一、实验一：`L5.3` 与合体基线 100% 平价验证（`W4A_BASE_L53_PARITY`）

通过 [w4a_factor_joint.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w4a_factor_joint.py) 复用统一裁判 [w3_unified_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w3_unified_engine.py) 全量重算（`FULL = 2021/01/04 至 2026/12/08`，`2024/12/31` 物理截断漂移全为 `0.0`，`Decimal ROUND_HALF_UP` 涨跌停 `0` 违规，`1S_Px_Cov = 100%`）：

1. **`L5.3` 重构零漂移**：`compute_multi_loo_arrays(drop_ids=空)` 与 `sc53_pol_hyb` 在 `16` 项核心指标上的最大绝对误差为 **`0.0`**（`nDays = 243`，`DEV25 EW/2S/1S = 59.29x / 27.82x / 104.63x`，`OOS26 = 2.61x / 2.66x / 4.52x`，`FULL = 154.71x / 73.90x / 442.31x`，`FULL 1S 120/150/200bps = 347.91x / 290.58x / 215.25x`，`direct_exTop1/3/5 = 291.20x / 154.74x / 88.04x`，`rerunEx3 = 150.67x`，`incl924 = 640.69x`）。
2. **`L5.3 + L6_POL_PURE (Causal 09:35 5m)` 合体基线对齐**：`nDays = 263`（补位 `7` 笔、让路 `4` 次、`false_alarm = 0`、`main_missed = 0`），`DEV25 1S80 = 131.72x`、`OOS26 1S80 = 5.27x`、`FULL 1S80 = 648.66x`（`120/150/200bps = 496.13x / 405.77x / 290.23x`），`direct_exTop3 = 226.93x`，`MC50` 中位 `648.66x`（`P10 = 520.55x`）。

## 二、实验二：现役 `L5.3` 单删 6 因子全维度核查（`W4A_LOO6_INDIVIDUAL_ON_L53`）

| 因子 ID | 全母盘触发 | 过线触发 / Top1 | `dPass`（加买单） | 漏入买单均值 / 胜率 / 最差 | `EW_ChgT1` | `L5.3 FULL (EW/2S/1S/dEx3)` | `OOS26 1S` | `V3` 依赖数 | 单腿结论 |
|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `G_L50_POL_KICK` | `1,735` | `137 / 0` | `+105` (`+79`) | `+1.62%` / `49.4%` / `负24.05%` | `0` | `154.71 / 73.90 / 442.31 / 154.74x` | `4.52x` | `7` | **`KEEP`** |
| `F_ATT_ZSXQ_SIL` | `80,271` | `22 / 1` | `+5` (`+5`) | `负0.08%` / `20.0%` / `负5.20%` | `0` | `154.71 / 73.90 / 442.31 / 154.74x` | `4.52x` | `18` | **`KEEP`** |
| `F_DM_CLIMAX` | `27,925` | `1 / 0` | `+2` (`+1`) | `+10.22%` / `100.0%` / `+10.22%` | `1` | `157.28 / 73.90 / 442.31 / 154.74x` | `4.52x` | `5` | **`KEEP`** |
| `F_DM_LASA1` | `25,511` | `1 / 0` | `0` (`0`) | 无漏单（90分线以上仍 `0` 漏） | `0` | `154.71 / 73.90 / 442.31 / 154.74x` | `4.52x` | `7` | **`SAFE_TO_DELETE`** |
| `F_DM_LASA5` | `65,697` | `5 / 0` | `0` (`0`) | 无漏单（90分线以上仍 `0` 漏） | `0` | `154.71 / 73.90 / 442.31 / 154.74x` | `4.52x` | `5` | **`SAFE_TO_DELETE`** |
| `G_PF7B_PM0` | `6,079` | `0 / 5` | `0` (`0`) | 无漏单（90分线以上仍 `0` 漏） | `0` | `154.71 / 73.90 / 442.31 / 154.74x` | `4.52x` | `8` | **`SAFE_TO_DELETE`** |

1. **`G_L50_POL_KICK` 绝不能删（`KEEP`）**：单腿看似 `Top1` 不变，实因当天刚好有更高分替代票。一旦去掉就漏入 `105` 条 `POL` 微盘股（`79` 笔次日可买，成交额多在 `2.3` 亿至 `2.9` 亿、`abps` `2.1` 至 `2.9`，胜率仅 `49.4%`、均值 `+1.62%`，如 `300578 会畅科技 负21.33%`、`603703 盛洋科技 负15.85%`、`600330 天通股份 负14.55%`），实盘一旦头名高开踏空就会接盘。
2. **`F_ATT_ZSXQ_SIL` 绝不能删（`KEEP`）**：漏入的 `5` 笔可买单 **全部落在 `2026 OOS`**（`2026/07/24` 至 `2026/11/18`），`4` 负 `1` 胜（胜率 `20.0%`、均值 `负0.08%`，包括 `000528 柳工 负5.20%`、`600666 奥瑞德 负3.40%`、`002223 鱼跃医疗 负0.87%`、`002246 北化股份 负0.85%`）。
3. **`F_DM_CLIMAX` 不应盲删（`KEEP`）**：全母盘触发 `27,925` 次作为尾盘放量避雷阀，删除仅靠 `2024/01/30` 单笔 `n=1` 换单（`公牛集团 +4.2% -> 惠泰医疗 +10.2%`）抬高 `EW`，对 `2S`、`1S` 与 `OOS26` 零帮助，属典型 `n=1` 过拟合。
4. **`G_PF7B_PM0`、`F_DM_LASA1` 与 `F_DM_LASA5` 机制确认**：`G_PF7B_PM0` 在全部 `2,288` 条 `POL` 过线样本中阻塞数为 `0`；`F_DM_LASA1` 上游 `m_safe` 已硬卡 `lasa <= 16`（大市值高关注例外），过线仅打中 `1` 笔（`2022/05/06 万丰奥威 -1.53分`）；`F_DM_LASA5` 过线仅打中 `5` 笔高分 `POL` 票（扣 `0.15` 至 `2.44` 分）。三者向下退至 `90.0` 分线追加漏单数均严格为 **`0`**。

## 三、实验三：合体架构（`L5.3 + L6_POL_PURE Causal 09:35 5m`）联合消融与高原测试

将 `6` 因子逐个与成组放入完整合体架构（`100%` 单仓 + `L6_POL_PURE` 因果收盘触发次日 `09:25` 卖旧 + `5m 09:35` 买 `L5.3`，每次消融同步重算 `eod_main_sig_tis`），专项排查类似 `astock T9b` 的补位连环踩雷与交互放大风险：

| 合体配置（均含 `L6_POL_PURE 09:35`） | `dPass` (`加买单`) | `EW_ChgT1` | `FULL EW80` | `FULL 1S80 (09:35)` | `120bps (09:35)` | `dEx3 (09:35)` | `OOS26 1S` | `FA / 漏单 / 零级联` | `MC50` 中位 (`P10`) | `Joint50 FIX95` 中位 (`OOS26`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `POLPURE_BASE`（基线） | `0 (0)` | `0` | `153.18x` | `648.66x` | `496.13x` | `226.93x` | `5.27x` | `0 / 0 / True` | `648.66x (520.55x)` | `298.05x (3.83x)` |
| `INDIV` 各单删（除 `CLIMAX`） | `+0..+105` | `0` | `153.18x` | `648.66x` | `496.13x` | `226.93x` | `5.27x` | `0 / 0 / True` | 仅在 `BUNDLE` 跑 | `298.05x (3.83x)` |
| `INDIV_F_DM_CLIMAX` | `+2 (+1)` | `1` | `155.82x` | `648.66x` | `496.13x` | `226.93x` | `5.27x` | `0 / 0 / True` | 仅在 `BUNDLE` 跑 | `298.05x (3.83x)` |
| `BUNDLE_ALL6`（6 项全删） | **`+124 (+94)`** | **`2`** | `156.80x` | `648.66x` | `496.13x` | `226.93x` | `5.27x` | `0 / 0 / True` | `648.66x (520.55x)` | `298.05x (3.83x)` |
| `BUNDLE_2_KICK_SIL`（踢微盘+沉默） | **`+122 (+93)`** | **`1`** | `154.15x` | `648.66x` | `496.13x` | `226.93x` | `5.27x` | `0 / 0 / True` | `648.66x (520.55x)` | — |
| `BUNDLE_4_NO_KICK_CLIMAX` | `+5 (+5)` | `0` | `153.18x` | `648.66x` | `496.13x` | `226.93x` | `5.27x` | `0 / 0 / True` | `648.66x (520.55x)` | `298.05x (3.83x)` |
| **`BUNDLE_3_LASA_PF7B`**（拟删 3 项） | **`0 (0)`** | **`0`** | **`153.18x`** | **`648.66x`** | **`496.13x`** | **`226.93x`** | **`5.27x`** | **`0 / 0 / True`** | **`648.66x (520.55x)`** | **`298.05x (3.83x)`** |

1. **交互放大实锤**：单删 `G_L50_POL_KICK` 漏 `105` 条（`79` 买单），单删 `F_ATT_ZSXQ_SIL` 漏 `5` 条，两者各自 `EW_ChgT1 = 0`。但联合删除 `BUNDLE_2_KICK_SIL` 时，过线漏单非但不止累加，反而跳升至 **`+122`（`93` 买单）** 并在 `2026/11/26` 触发 `EW` 换单（`300394 天孚通信 +2.2% -> 300779 惠城环保 +11.8%`）。
2. **`BUNDLE_3_LASA_PF7B`（`F_DM_LASA1` + `F_DM_LASA5` + `G_PF7B_PM0`）零暗雷通关**：在完整合体架构下、`MC50` 错位开局中位 **`648.66x`**（`P10 = 520.55x`）与 `Joint50` `9` 参（固定 `thr=95` 同时 `±10%` 扰动 `L6_POL_PURE` 与 `L5.3` 甜区/持仓）中位 **`298.05x`**（`P10 = 126.92x`，`OOS26 = 3.83x`）与基线 **100% 重合**。额外对照 `VARY95`（`thr` 扰动至 `94.5..95.5`）的 `281.28x` vs `302.49x` 差异经核验来自历史 `<95` 快照重构口径差异（`diff_at_94.5 = 18`），`B3` 在 `force_recon` 口径下退至 `90.0` 分线新增漏单数均为 **`0`**。

## 四、实验四：`L5.1 Wideband Backup` 退役零退化确认与 Wave 6 清理清单

1. **零退化实证**：`L51_WB_STANDALONE` 6 年仅 `5` 笔可买单（`FULL EW = 1.01x`、`2S = 0.89x`、`1S = 0.96x`，**`2025` 与 `2026 OOS` 均 `0` 笔**）。接入现役仅在 `2021/11/22`（`钢研高纳 +1.98%`）与 `2022/07/05`（`鹏辉能源 +15.89%`）补 `2` 日，`2023` 至 `2026` 整四年 **`0` 触发**。清理后 `L5.3`（`73.90x / 442.31x / OOS26 4.52x`）与 `L5.3 + L6_POL_PURE 09:35`（`60.22x / 648.66x / OOS26 5.27x`）全期 `2S / 1S / OOS26` **零退化（差值 `0.00x`）**。
2. **Wave 6 生产代码清理精确位置（`v3_long_term_strategy/`，共 `32` 处引用，本波零修改生产代码）**：
   - [l51_wideband_helper.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l51_wideband_helper.py)：整文件归档至 `_archive/` 退役（行 `3, 18, 82..95, 112..116`）。
   - [l48_attention_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l48_attention_rules.py#L796-L803)：移除 `796` 行 `import` 与 `797-800` 行 `collect_eod_wide_candidates` 调用，将 `803` 行 `n_wide_candidates` / `wide_candidates` 置空或删除。
   - [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L43)：移除 `43` 行 `import`、`745-749` 行 `wb_line` 播报、及 `1056`、`1113` 行 `wide_candidates` 传递。
   - [live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L22)：移除 `22` 行 `import`、`528-532` 行 `wide_cands / wide_codes / wide_cmap`、`710-719` 行 `wide_0925_hits` 扫描与 `764` 行输出字段。

## 五、Wave 4A 最终裁决总表（Wave 6 执行参考）

| 项目 | 唯一结论 | 核心依据与 Wave 6 落地备注 |
|---|---|---|
| `G_L50_POL_KICK` | **`KEEP`** | 拦截 `105` 条（`79` 买单）`2亿` 低关注微盘杂票（胜率 `49.4%`、最差 `负24.05%`），与 `ZSXQ_SIL` 联删漏单跳至 `+122` |
| `F_ATT_ZSXQ_SIL` | **`KEEP`** | 拦截 `5` 笔全在 `2026 OOS` 的沉默弱票（胜率 `20.0%`、均值 `负0.08%`） |
| `F_DM_CLIMAX` | **`KEEP`** | `27,925` 次全母盘尾盘避雷，`dPass=+2` 仅凭 `n=1`（`2024/01/30 惠泰医疗`）换单且对 `2S/1S/OOS26` 零贡献 |
| `F_DM_LASA1` | **`SAFE_TO_DELETE`** | 上游 `m_safe` 已硬卡 `lasa<=16`；`B1` 罚分移除后退至 `90` 分线均 `0` 漏单；注意 Wave 6 须保留 `m_safe` 与 `dim4` 对 `lhb_lasa_buy_pct` 的读取 |
| `F_DM_LASA5` | **`SAFE_TO_DELETE`** | `2,559` 过线样本仅轻扣 `5` 笔高分 `POL` 票，移除后退至 `90` 分线 `0` 漏单，单删与联删 `1S/2S/OOS26/MC50/J50` 零变化 |
| `G_PF7B_PM0` | **`SAFE_TO_DELETE`** | `6` 年 `2,288` 条 `POL` 过线阻塞 `0` 次，`l46_rules.py` `1649-1660` 行及 `v3_daily_pipeline.py` `1109` 行可直接清理 |
| `L5.1 Wideband Backup` | **`RETIRE`** | `2023-2026` 零触发，移除后全口径零退化；按第四节清单清理 `4` 个生产文件 |

产出文件：[w4a_factor_joint.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w4a_factor_joint.py)、[w4a_results.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w4a_results.csv)（`32` 行）、[w4a_summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w4a_summary.json)、[w4a_report.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/w4a_report.md)。

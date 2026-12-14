# RD068 `astock2` 全量工程防漏算改造与 6 波次满仓大考双盲终审总报告（2026-12-14）

> `总裁决：生产链 14 项工程漏洞（Wave 0B 6 项 P0 + 红队 B 复查 8 项残余漏洞）已两轮彻底封口并过 25 日 0.000007 强平价与端到端单测；主钱袋继续锁定现役 L5.3 单仓 100%，批准清理退役 L5.1 宽口径，M1_15D 先影子观测 2 至 3 次真实让路再定 L5.4，彻底否决 M1_12D 与 NONPOL_DD6R5（M2/M3）。`

## 一、工程零漏算改造（两轮 Debug + 敌对红队复检清零）

改前全量备份归档于 `sim-portfolio/backtests_astock/v3_long_term_strategy/_archive/20261214_before_rd068_parity_fix/` 与 `20261214_before_w6_redteamb_seal/`，`v3_live_state.json` 持仓账本零改动。

| 轮次与模块 | 查实的硬漏洞 | 修复与验证结果 |
|---|---|---|
| 事前政策爬虫 | 事件库 36 条堆高冲击分至 `2.94`，盘后新闻偷跑计入当天 | 洗至 13 条（0 重复），冲击分回 `1.28`，加 `policy_calibration_guard` |
| Wave 0B（6 项 P0 + 30 处静默） | `l53_track_guard` 未滤 `stock_ml_rank==1` 抓错副主线；`PB dma20` 先降分漏 15 至 19.5 分票；`09:25` 跳空后不重检 `L5.3` 且 `open_px` 回退 `cur_px`；7 文件 30 处假 `critical=False` | 25 日最大绝对分差从 `19.50` 压至 `0.000007`；`2024/12/31` 截断漂移 `0.000000`；接入 60 因子与 20 门禁覆盖自检 |
| 红队 B 复查与 Wave 6A 封口（8 项残余） | P0-1 `fetch_fresh_quotes` 遇错误抛 `KeyError: 'source'`；P0-2 `RED_SCAN_FAULT` 未清正文买入文案；P0-3 同日 `SG(miss=2)` 误杀 `POL` 且缺 `miss_streak` 静默放行；P1-4 `gates=20/20` 假核验与 `cninfo` 断更漏报；P1-5 漏 2026/07/06 主板 ST 10% 新规；P1-6 A1c 静默跳过与停牌污染；P2-7/8 测试盲区与子进程 1808MB 擦线 | 8 项全部补修：`verify_l53_live_parity.py` 25/25 PASS + Suite D 8/8 回归全过 + `worker_max=1699.4MB < 1800MB`；`v3_daily_pipeline.py --eod` 与 `live_auction_scan.py --daily --dry-run`（`valid_open=5001`）全绿；重跑红队 B `w5b_code_overfit_audit.py` 6/6 复现漏洞清零 |
| 机器策略总账 | 原缺单一真源机器台账与因子清单 | 建立 `sim-portfolio/data/astock2_strategy_catalog.json`（32 条策略、140 因子、42 门禁）与 `astock2_catalog_ctl.py check` 全绿 |

## 二、6 波次满仓大考与双盲 `Neon High` 红队终审结论

统一母盘 `FULL = 2021-01-04..2026-12-08`（`1,437` 日、`1,653,261` 行，含 209/209 退市股、零北交、零表 2 前瞻列、零财务估值、`2024-12-31` 截断漂移 `== 0.0`），全套按 `Decimal ROUND_HALF_UP`、真实 `ex924`（已修正红队 A 揪出的跨 924 单 `300567` 口径）与直接收益剥离 `dEx3/dEx5`（禁替补解锁）核验：

| 方案（100% 单仓满仓） | `DEV25 1S80` | `OOS26 1S80` | `FULL 80/120/150/200bps` | 真实 `ex924 dEx3` | `MDD` | `MC200` 胜基线 | 红队 A（物理） | 红队 B（反过拟合） | 最终唯一处置 |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| `M0_L53_BASE`（现役） | `104.63x` | `4.52x` | `442.3 / 347.9 / 290.6 / 215.3x` | `108.4x` | `-30.1%` | 基准 | `PASS` | `KEEP_LIVE` | **主仓继续现役运行** |
| `M1_15D_0935`（+`L6_POL_PURE` 15d 因果让路） | `131.72x` | `5.27x` | `648.7 / 496.1 / 405.8 / 290.2x` | `159.0x` | `-30.1%` | `100%` | `PASS` | `STAGE_SHADOW` | **先影子实盘跑 2 至 3 次让路再定 L5.4** |
| `M1_12D_0935`（12d 高原版） | `141.15x` | `5.27x` | `695.4 / 531.9 / 435.0 / 311.1x` | `170.5x` | `-30.1%` | `100%` | `PASS` | `REJECT_PEAK` | **否决**（删前 2 肥反输 15D） |
| `M2 / M3`（含 `NONPOL_DD6R5`） | `113.3 / 142.6x` | `4.52 / 5.27x` | `478.8 / 702.2x`（80bps） | `117.3 / 172.1x` | `-26.0%` | `14% / 100%` | `CONDITIONAL` | `REJECT_THIN` | **否决**（6 年单仓仅删 1 笔，`OOS26` 0 笔） |
| `L5.1 Wideband Backup` | `0.96x` | `0 触发` | `2023 至 2026` 零触发 | `—` | `—` | `0%` | `RETIRE` | `RETIRE_NOW` | **待拍板：批准立即清理退役** |
| `BUNDLE_3`（删 3 项 LOO 因子） | 与 M0 全同 | 与 M0 全同 | 与 M0 零漂移 | `108.4x` | `-30.1%` | 全同 | `PASS` | 留 2 仅可删 `LASA5` | **保留 `G_PF7B_PM0`/`F_DM_LASA1`防暗耦合，仅 `F_DM_LASA5` 可选删** |
| `T2_V2`（`>=1.7T` 5d） | `1.90x` | `1.92x`（`MC200 0.98x`） | `3.65 / 2.89 / 2.42 / 1.82x` | `2.07x`（`dEx5 1.24x`） | `-32.1%` | 禁入主仓 | `CONDITIONAL` | `SUB_SHADOW` | **严禁入主仓，仅限 2 号副账影子观察** |

## 三、全部 32 条策略唯一处置与红灯停机线

1. **主钱袋 `LIVE_PROD`（5 条）**：`l53_pol` / `l53_us` / `l53_sg` / `l53_pb` / `l53_track_guard` 全数 `KEEP_CORE`（5 年常驻，`Track Guard` 锁死 `>=1.3T` 高原）。红灯停机线：`FACTOR_COVERAGE` 任一缺失或核心源滞后即刻 `RED_SCAN_FAULT` 停发买单；主仓连续回撤超 `-30%` 或近 10 笔胜率跌破 `40%` 触发全面复审。
2. **影子观察池（`STAGE_SHADOW` / `WATCH_ZERO_CASH`）**：`rd067_l6_pol_pure`（`M1_15D` 影子跟踪：连续 3 次让路滑点 `>150bps` 或出现 1 次跌停卖不出/封板踏空即止步）、`rd062_t2_l2pb_v2`（仅限独立 2 号副账影子，停机线：回撤 `<=-20%`、近 20 笔胜率 `<45%` 或全 A 连续 20 日 `<1.5T`）、`BO_BOTH_PB15_ONLY` / `rd064_awh_midcap_rerank` / `rd067_l6_inst` / `rd067_l6_youzi`（均禁入单仓主钱袋）。
3. **永久退役清理（新增退役 + 原 9 条）**：新增确认彻底退役 `l51_wideband_backup`、`pol_mkt_reaction_guard (POL_MSHK>=1.8)`、`rd058_wave2_reignite`、`rd058_trend_scarcity`、`rd061_tgb_theme_overlay`、`rd067_l6_spillover`、`l50_orthogonal_fillers`（除 `F4` 零资金观察外全清）及全部 18 组 Walk-Forward 动态换序开关。

## 四、待 Buwen 拍板的 3 项策略与清理动作（工程漏洞已全部修完无需再等）

1. **是否批准立刻清理退役 `L5.1 Wideband Backup`**（移除 `l51_wideband_helper.py` 及 4 个文件 32 处零作用引用，实测零退化）？
2. **是否给 `M1_15D`（`L5.3 + L6_POL_PURE 15D` 因果让路）挂零资金影子记录**（先实盘盯 2 至 3 次真实让路滑点再决定是否升 `L5.4`；还是直接暂维持纯 `L5.3`）？
3. **是否顺手删掉唯一零耦合的死因子 `F_DM_LASA5`**（`G_PF7B_PM0` 与 `F_DM_LASA1` 按红队 B 建议保留防暗耦合；若追求 `L5.3` 数学零变动则不动）。

> 完整分波次证据目录：`sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214/`（`w0_parity_forensics_report.md`、`w0_mother_panel_report.md`、`w0b_parity_fix_verification.md`、`w1a/1b/1c`、`w2a/2b`、`w3_midgame_redteam_report.md`、`w4a/4b/4c/4d`、`w5a_redteam_report.md`、`w5b_redteam_report.md`、`w6a_redteamb_seal_verification.md`）。

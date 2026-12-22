<!--
Status: ACTIVE
Owner: astock2
Trigger: 研发或修订 A 股长线/波段策略、221细池赛道前视镜、或新增回测子分支与注意力因子时必读
CodeGate: sim-portfolio/backtests_astock2/l3_track_analyst_prod/run_daily_l3_track_analyst.py
Last-Verified: 2026-12-22
-->

# A 股赛道与长线策略标准开发运维手册（221 细池前视镜 + 分赛道 Top-3 现役）

本手册记录 `astock2` 现役 **221 细池纯赛道前视镜与 G8-V2 三档竞价引擎（`l3_track_analyst_prod/`）**、**分赛道模块化 Top-3 选股体系（`SECTOR_STOCK_PICKER_PLAYBOOK.md`）**、**国家队救市监测体系（`NATIONAL_TEAM_RESCUE_MONITOR_MANUAL.md`）**，以及已退役封存的 **`L5.4` 个股量化研发方法论（`Phase 0` 至 `Phase 9`，只读待命）**。唯一目录清单见 `sim-portfolio/backtests_astock2/CURRENT_MANIFEST.md`，周边子系统与定时排期见 `sim-portfolio/prompts/ASTOCK2_SUBSYSTEMS_OPS_MANUAL.md`，共享平台能力与跨席工具统一交叉引用 `docs/90_内部_给Claude读/PLATFORM_CAPABILITY_ROUTER.md`、`docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md`、`docs/90_内部_给Claude读/MANUAL_MAIN_INFRA_AND_OPS.md` 与 `infra/find_tool.py`。旧版多轮重构模板归于冷参考 `sim-portfolio/prompts/ASTOCK_ATOMIC_DECOMPOSITION_REBUILD_MANUAL.md`。

## 第 0 章：命名边界、反极端实用主义与硬红线

1. 命名与分账边界：现役生产唯一主线为 `221` 细池纯赛道前视镜 + 分赛道 Top-3 模块化插件（彻底从零新建，严禁回引退役的 `L5.1 至 L5.4` 因子）。若未来经 Buwen 拍板重启封存的个股机械线，沿用 `L` 系列编号（`L5.4` 起递增并保留 `_archive/` 备份），永久禁止称呼为「Beta」。长线（`astock2`）与短线机械账（`astock`）及美股慢账（`us`）彻底分开，代码、状态、定时和槽位互不借用。
2. 实盘单票死线：实盘永久执行 `100%` 满仓单票集中持有。研究阶段并行看等权 `EW` 与双槽 `2Slot`，只是为了去掉单仓排期运气噪声，严禁把任何分仓、半仓或双槽摊薄方案写入实盘建议。
3. 两类问题严格分界：研发唯一目标是样本外与未来真实赚钱。遇到异常先分清两类：
   - 硬 Bug（零容忍，直接停手返工）：未来函数（读入表 2 的 `7` 列 `fwd_*` 或盘后数据用于盘前）、口径错算（未复权涨跌停、漏退市股、用 `Q1/Q3` 前十大去比 `Q2/Q4` 全持仓）、同分按代码 `code6` 升序抽奖、单规则 `1D` 假绿灯掩盖联合微调崩盘、调 `±1` 分收益腰斩的针尖孤峰、`2024-12-31` 截断漂移非 `0`。
   - 复核检查项（反极端，不搞洁癖全杀）：样本少时不强求苛刻网格 `100%` 全绿，也不拿短线 `DOF <= 15` 机械砍掉长线健康多因子框架（历史教训：`A1_Lite` 强砍后盲盒跌到 `0.73x`）。只要留一 `ablation（消融）` 为正、`50` 次联合微调中位留存 `>= 60%`、盲盒 `OOS（样本外）` 净超额胜出，就保留。

| 序号 | 十条硬红线 | 必须通过的核验动作 |
|---|---|---|
| 1 | 100% 零财务、零估值、零低波 + 严禁因亏损屏蔽非 ST | 禁 `PE`/`PS`/`PB`/`PEG`/`FCF`/`ROIC`/`ROE`/`EPS`/三表/低波惩罚；A 股非 ST 标的严禁因亏损、连亏或负毛利屏蔽出池或剔出行业表（2026-12-22 铁律） |
| 2 | 零北交所与基础可买洁净门 | 剔 `.BJ`；保留非 `ST`、非停牌、非一字涨停、非 90 日毒丸、非 10 日监控与基础流动性 |
| 3 | 只读公共底表 + 禁 `fwd_*` + 禁 `yfinance` | 源码首行加 `assert "yfinance" not in sys.modules`；禁读表 2 的 `7` 列 `fwd_*`；SQLite 强制 `?mode=ro` |
| 4 | 连续 `pwl()` + 公募同季同比 + 相对化 + 零 `code6` | 金额与市值相对全市场归一化；公募只做同季同比（禁 `fund_cnt_qoq`）；破平用连续正交量 |
| 5 | 研究期三口径并行防排期错觉 | 必用 `l50_referee_ext.py` 同报 `EW`（按日等权）、`2Slot` 与 `Act_1S`（单仓 100%），严禁只报单仓挑好看口径 |
| 6 | 卖点必过固定买单逐笔配对差值镜 | 锁死同一批买入信号算逐笔差值 `Δr_i`，切断早卖几天撞上后面牛股的时钟假象，`IS` 与 `OOS（样本外）` 须同向正增厚 |
| 7 | 实盘 4 硬数压倒 5 年复利神话 | 必报胜率、单笔均益（含去极值 `ExTop3`/`ExTop5`）、`80/120 bps` 高摩擦、相对沪深 300 净超额 |
| 8 | `50` 次联合微调宽高原硬线 | 全部核心偏移、阈值与退出参数同步 `±10%` 扰动 `50` 次，全期与 `OOS（样本外）` 中位留存 `>= 60%` |
| 9 | 单次盲盒开箱与截断零漂移 | `IS` + `VAL` 冻结参数后再对盲盒 `2026 OOS（样本外）` 单次开箱；物理删去未来数据后 `2024-12-31` 截断漂移 `== 0.0` |
| 10 | 规则 `T0` 人工下单硬断开 | 生产脚本全程只读算分与提醒，任何实盘或模拟盘成交变动必须由 `Buwen` 当轮明确确认 |

立项前先答穿五问再写代码：① 填补现役 `L5.4` 哪段收益缺口或空仓窗；② 一句话讲清未来 `5` 至 `20` 天谁被迫让利、谁持续锁筹；③ 在按日等权 `EW` 口径下是否具备真实正 `Alpha`；④ 并入唯一单仓后是否增厚而不挤杀强分支；⑤ 剔 `.BJ` 与一字板、加 `120 bps` 摩擦后是否仍清晰跑赢基准。

## 第 1 章：现役 221 细池纯赛道前视镜与封存 `L5.4` 代码真源

**现役唯一生产系统（`2026-12-15` 起，已迭代至 `2026-12-22` 定稿版）**：`sim-portfolio/backtests_astock2/l3_track_analyst_prod/` 专职 `7 大类 / 32 L1 / 221 L3` 纯赛道前视镜分析、G8-V2 六柱三档竞价定级、分赛道模块化 Top-3 选股与实盘自动记账（零老 L 因子、零财务估值、科技/非科技独立双表 + 全市场快讯/研报/游资/政策无偏源）。所有板块口径严格对齐 `sim-portfolio/data/mainline_master/l3_core_pools_latest.json`（如人形机器人属 `高端制造` 不属 `科技`、黄金珠宝属 `有色` 不属 `消费`）；一切赛道与分赛道策略回测必须走近 2 年（`2025` 至 `2026` 有星球全量）**按 24 个月逐月核验变化与一致性**（严禁只按年度看或抽样），统一报三参数（均涨/中位/见顶时间）、三档（`<5%` / `5至10%` / `>=10%`）加沪深 300 净超额。核心生产模块：
- `run_daily_l3_track_analyst.py` + `l3_packet_builder.py` + `rd074_sources.py` + `anti_corr_radar.py`（PIT 60日反相关跷跷板 + 标志股 + `rel_vr` 雷达，Polars streaming 低内存）；
- `entry_action_grader.py`（C1 叠加 **G8-V2 六柱纯整数三档评分**：`S档 >= +2.5` / `A档 +0.5至+2.0` / `B档 < +0.5` + 等权5柱并轨验证；仅第 1 名赛道分档，第 2/3 名仅当第 1 名为 `S档` 且自身亦达 `S档` 时标 `共振副线`；前沿定时定稿格式锁定为「当日 1/2/3 名加粗标题 + 无表头 HTML `<table><tbody>` 3 行个股表 + 6 柱一行 + 过去 30 个交易日直接展开保留表头」）；
- `sector_stock_picker.py` + `sim-portfolio/backtests_astock2/l3_track_analyst_prod/sector_pickers/registry.json`（现役 3 插件 `robotics_v2.py`、`daxiaofei_v1.py`、`jiadian_chuhai_v1.py`，未建插件赛道自动走零估值流动性兜底前 3，细则见 `sim-portfolio/backtests_astock2/SECTOR_STOCK_PICKER_PLAYBOOK.md`）；
- `live_forward_ledger.py`（`09:26` 自动记账、`eod` 自动按 `120 bps` 净收益结算并刷新 30 日实盘复盘表 `latest_30d_table.md`）；
- `09:10` 自动派单：每日盘前幂等把当日 Top-3 板块派给 `research` + `astock3` 完整跑全 A 筛选、LOO 相关性校验、飞书双轨更新与 `l3_core_pools_latest.json` 入库（**严禁自动打开同花顺**；人工要求「全部点开」时统一用 `sim-portfolio/scripts/ths_recent_browse.py`）。
- 跨席协作硬责：① 凡 `astock` 推送独立五板候选前，必核查 `astock2` 221 细池真板块逻辑并明确回告 Buwen（2026-12-17 铁律）；② 凡问及救市/国家队/护盘，第一条命令必跑 `sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py`（详见 `NATIONAL_TEAM_RESCUE_MONITOR_MANUAL.md`，已入 `capability_router_hook.py` 硬拦截）。

**已退役封存个股引擎（`L5.4` / `L54_POL_HYB_POLPURE_15D`，定时已停、只读待命）**：`L5.4` 承接 `L5.3` 四分支（`POL`/`US`/`SG`/`PB` 无 `ROT` + `PIT（点时点）` 注意力 + 82 赛道双护栏）与 `L6_POL_PURE 15D` 空仓补位；代码归档于 `sim-portfolio/backtests_astock/v3_long_term_strategy/`，定时任务已移入 `~/Library/LaunchAgents/_disabled_20261215_l54_stockpick/`。后续研发裁判与因子验证仍复用 `sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_referee_ext.py` 与 `sim-portfolio/l51_factor_lab/run_l51_factor_audit.py`（总账 `astock2_catalog_ctl.py check` 与 `verify_l54_live_parity.py` 仅在重新启用个股线时校验）。

## 第 2 章：十步标准化研发与验真流水线（`Phase 0` 至 `Phase 9`）

所有基于 `L5.4` 的后续迭代（新因子、新子分支、出场微调）必须按 `Phase 0` 至 `Phase 9` 执行，关键裁判逻辑统一复用 `sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_referee_ext.py`。

| 阶段 | 核心动作 | 过关标准 | 一票否决红线 |
|---|---|---|---|
| `Phase 0` 立项防重 | 答穿立项五问；查 `backtests_shared_ledger.md`、`FACTOR_REGISTRY.md` 与废弃记录墙，并跑 `semantic_vault.py search` 跨词防重 | 讲清资金锁筹逻辑、填补哪段生态缺口、预设失效条件 | 碰财务/估值/低波/`.BJ`/建议分仓/重复测已证伪死路 |
| `Phase 1` 数据洁净 | 加载全母体退市日线、表 1、表 2、`kpl_plates` 与 `?mode=ro` 库；加零 `yfinance` 与禁 `fwd_*` 断言 | `2024-12-31` 截断漂移 `== 0.0`；季报字段 12 月正值极差 `<= 0.35` | 混入表 2 `7` 列 `fwd_*`、读 `yfinance`、未复权涨跌停、`fund_cnt_qoq` 锯齿 |
| `Phase 2` 去风险拆账 | 把物理可买性归入 `hygiene_gates`，真实可调参数如实登记入 `tuned_dof` | 洁净池真龙误杀率 `< 20%`；不拿短线 `DOF <= 15` 机械砍腿 | 非物理硬门误杀超 40% 真龙，或隐藏参数不报 |
| `Phase 3` 消融与平滑 | 逐项做留一 `ablation（消融）`；连续物理量用 `pwl()` 分段线性替代多重硬 `AND` | 保留项留一消融为正；消除阶梯断崖 | 未经消融一刀砍废核心引擎，或用黑箱强拟合 |
| `Phase 4` 巢内嵌套 | 按偏移对齐用 `np.maximum` 并入单核；共振只做合格池粗加分；同分用连续正交量破平 | 同日第一名并列率 `<= 2%`；不挤杀强主升分支 | 外部多槽抢占、靠 `code6` 代码升序抽奖 |
| `Phase 5` 买点与卖点镜 | 验证开盘缺口区间；卖点改动必过固定买单逐笔配对差值 `Δr_i` | `IS` 与 `VAL` 逐笔配对同向正增厚、剔最大 1 笔仍正、变动胜率 `>= 55%` | 靠自由单槽时钟错位幻觉上线未过逐笔配对的卖点 |
| `Phase 6` 联合微调冻结 | 在 `IS` + `VAL` 冻结参数；全部核心参数同步 `±10%` 跑 `50` 次联合蒙特卡洛扰动 | `50` 次联合微调中位留存 `>= 60%` 且 `>= 75%` 邻居跑赢沪深 300 | 调 `±1` 分收益腰斩，或用单规则 `1D` 顶替联合微调 |
| `Phase 7` 单次盲盒验收 | 对严格锁死的盲盒 `OOS（样本外）` 仅开箱一次；用 `l50_referee_ext.py` 出三口径与 4 硬数 | `EW`、`2Slot`、`Act_1S` 均稳健且 `80/120 bps` 与 `ExTop3/ExTop5` 后跑赢基准 | 看完盲盒回头改参再测（如 `L5.1` 的 `SG` 否决在盲盒栽跟头即直接放弃） |
| `Phase 8` 物理取证红队 | 回查原生 `a_daily` + `a_delisted_daily` 价格与复权因子；过 `sim-portfolio/scripts/verify_astock_rd_gate.py` 与独立挑刺 | 原盘核价误差 `< 1e-6`、截断漂移 `== 0.0`、零停牌一字与同日 `09:25` 换股 | 发现未除权误差、`T-2` 双重滞后或线上不支持特征 |
| `Phase 9` 对账与授权切换 | 接入 `v3_long_term_strategy/` 跑 `verify_l54_live_parity.py` 与 `astock2_catalog_ctl.py check`，获 `Buwen` 授权后切换 | `MaxDiff < 1e-4`、`73/73` 因子与 `23/23` 门禁 `GREEN`、`RSS < 1800 MB`、获 `Buwen` 书面拍板 | 擅自切换实盘、静默填 `0` 退化不报警或内存越线 |

## 第 3 章：公共只读底表、口径清洗与永久废弃记录墙

| 公共资产路径 | 用途与 `PIT（点时点）` 边界 | 防错硬要求 |
|---|---|---|
| `sim-portfolio/data/cn_hk_price_db/a_daily.parquet` + `sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet` | 在市加退市全母体日线；`open <= 0` 判停牌，按 `qfq_factor` 算除权涨跌停 | 按 `('ticker', 'date')` 去重；主板 ST `< 2026-07-06` 按 `5%`，`>= 2026-07-06` 按 `10%` 均用 `Decimal ROUND_HALF_UP` |
| `sim-portfolio/data/all_strategies_5m_complete_pit.parquet` ∪ `sim-portfolio/data/wave2_astock2_5m_pit.parquet` | `5m` 核验必须取两者并集（单用前者对长线覆盖仅 `0.7%`） | 只在同一批 `has_5m` 标的上对比；第 `t` 根触发只能取第 `t+1` 根开盘价成交 |
| `sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet` | 底表 1：量价、自由流通市值、龙虎榜、两融、公募持仓 | 零财务估值、零低波惩罚；公募字段严格同季同比 |
| `sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet` | 底表 2：主线题材、净额占比、板块梯队、冷启动共振 | 绝对禁用 `7` 列未来标签 `fwd_ew_ex_1d/2d/5d`、`fwd_oc_ex_1d/2d`、`fwd_zt_cnt_1d`、`fwd_zt_rate_1d` |
| `sim-portfolio/data/kpl_plates_2018_2026_merged.jsonl` | 逐日 `PIT（点时点）` 题材库 | 按信号日读当日已知题材，严禁静态概念表后视镜映射 |
| `sim-portfolio/data/cninfo_notices_5y_pit.db`、`sim-portfolio/data/cninfo_ir_qa_5y_pit.db`、`sim-portfolio/data/zt_micro_tape_5y_pit.db` | 公告、互动易、涨停微观只读库 | `sqlite3.connect` 强制 `?mode=ro&uri=True`；早盘信号严格 `< 买入日 09:25:00` |
| `sim-portfolio/data/us_price_db/all_daily.parquet` + 注意力与新闻催化增量库 | 美股映射日线（早一日对齐）、`sync_attention_factors_pit.py` 产出的 `PIT（点时点）` 注意力数据与 `latest_news_catalyst.json` | 源码首行强制 `assert "yfinance" not in sys.modules`；硬剔 `头豹研究院` |

三大口径清洗与高频暗坑：
1. 公募持仓严格同季同比：`Q1/Q3` 只披露前十大、`Q2/Q4` 披露全持仓，跨季环比（`fund_cnt_qoq`）会在 4/9/10 月造出 98% 正增长假象；必须改用同季同比并验 12 月正值极差 `<= 0.35`。
2. 金额与市值相对全市场归一化：不用绝对亿元死门槛，统一换算为占全市场成交万分比、占全市场自由流通市值比或相对 20 日量比。
3. 零 `code6` 破平与五大暗坑：同分必须用连续正交个股字段破平；时刻提防科创板 `688/689` 股与手 100 倍差、更名克隆行重复（按 `('ticker', 'date')` 去重）、停牌 `open <= 0` 误算 `-100%`、收盘缓存误作开盘、以及 `*_t1` 特征二次错位造成的 `T-2` 双滞后。

永久废弃记录墙（严禁复活或重复立项）：
1. 财务、估值、低波因子入卡，或拿短线 `DOF <= 15` 强砍长线多因子内核、堆 5 重硬 `AND` 针尖孤峰。
2. `ROT` 轮动分支放回主仓、`IGN` 普通 20cm 首板、10cm 冷启动首板塞进长线主核、北交所 `.BJ`、科创 50 成分股调入。
3. 前期已证伪死路：`SG` 热度一票否决（`hn_clean >= 10`）、`POL` `-4%` 至 `-2%` 深开缺口、两融因子变号。
4. 机械均线止损、`EarlyCut (-6.5%, 2d)`、短线《反攻》接入长线政策底、知识星球盘中追高、任何实盘分仓或双槽摊薄、以及用「Beta」称呼长线。
5. `RD062` 至 `RD067` 新证实死路：纯换表用 82 赛道直替 `W4A/T4`、`ROT_V2`、`>=2.0T` 一刀切剔 `fund_full>=300` 公募白马、对未掉队活龙（`miss_streak==0`）按 `lead_cnt>=4` 惩罚、硬砍 `is20` 权重、82 赛道粗化至 32 L1、以及用纯新建 `L6_PURE_NEW` / 独立 `L6_YOUZI` / `L6_INST` 替代主线。
6. `RD068` 新证实永久退役与禁用项：`L5.1 Wideband Backup`（已删除）、`F_DM_LASA5`、`POL_MSHK >= 1.8`、`M1_12D`、`NONPOL_DD6R5`（含 `M2/M3`）、`BO_BOTH_PB15_ONLY`（单仓严禁）、`18` 组动态换序开关、`RD058`（`TrackB/C`）、`RD061`（只读禁入打分）、`L6_SPILLOVER`（`T2_V2` 仅限独立 2 号副账观察，严禁进主仓）。

## 第 4 章：日常运维节拍、P0 零降质工程红线与生产门禁

1. 每日自动运行节拍（全量排期与接口细节见 `sim-portfolio/prompts/ASTOCK2_SUBSYSTEMS_OPS_MANUAL.md`，全部只读、零自动下单）：
   - `09:27` 与 `15:05`：`com.claude.astock2-daily-theme-top5.plist` 刷新每日主线与 `latest_news_catalyst.json`。
   - `19:45`：`com.claude.astock2-policy-daily-sync.plist` 跑政策底/国家队同步并驱动 `refresh_mainline_wave_elo_daily.py`（原 `L5.4` 预热已移除）。
   - `21:20` / `09:10` / `09:26`：`com.claude.astock2-l3-track-analyst.plist` 跑 `221` 细池赛道前视镜与分赛道 Top-3（`21:20` 盘后初版+30日结算、`09:10` 隔夜更新+自动派单 `research`、`09:26` G8-V2 三档竞价定稿）；前台配套 `09:12` / `09:26` / `21:23` 三条常驻定时直推 Buwen。
2. P0 零降质与共享工具边界（`2026-12-22` 全席硬锁；跨席工具查 `infra/find_tool.py` 与 `docs/90_内部_给Claude读/SHARED_CAPABILITIES_CATALOG.md`，底层规范见 `PLATFORM_CAPABILITY_ROUTER.md` 与 `MANUAL_MAIN_INFRA_AND_OPS.md`）：
   - **纯提速零降质与重回测内存锁**：任何工程优化必验证 `diff=0` 并过 `infra/auto_code_gate.py`；预计占内存 `>6GB` 的重回测强制包一层 `infra/heavy_backtest_lock.py`；汇报任务进度只报已完/总数、当前步与实测速度，估不准直说没法估，严禁画饼式安抚 ETA。
   - **严禁片段替原文与抽样替全量**：`tools/astock2_pit_corpus_search.py` 仅作文档定位器，读政策/公告/星球结论必须回溯完整未截断原文（`--get-full` 或直读源表）；`rtk` 严禁用于回测数值表与报错栈；2 年赛道回测禁止抽样。
   - **合规与隔离硬红线**：A 股缓存只用 `isolated_cache_hub` `domain="ashare"` 且禁估值字段；严禁因亏损/连亏/负毛利屏蔽非 ST 标的；飞书改稿强制走 `sim-portfolio/scripts/feishu_l3_dual_track_sync.py` 局部手术+蓝字下划线 Dual Guard（禁整页覆盖）；BaoStock 并发硬锁 `<= 4` 且绝不绕过 IP 黑名单；仅用 Gemini 4 全系模型（主会话 Neon XHigh，子 agent 用 Hydrogen Medium/High 或原生 `flash`/`pro`，禁 Low 档与退役模型）。
3. 量化策略生产切换十项硬门禁（若后续重启个股/波段机械引擎升级，缺一不可）：
   ① `L` 命名与三本账隔离核销、零实盘分仓；② 静态扫描零 `yfinance`、零表 2 `fwd_*`、零财务估值低波、SQLite 全 `?mode=ro`；③ 合并退市日线、零 `.BJ`、主板 ST 按 `2026-07-06` 动态 `5%/10%` `Decimal ROUND_HALF_UP`；④ 公募同季同比与半年度 `hold_pct_float` 占比、相对归一化、零 `code6` 抽奖；⑤ `2024-12-31` 物理截断漂移 `== 0.0` 且原盘核价 `< 1e-6`；⑥ 留一 `ablation（消融）` 为正且不机械砍腿；⑦ 出场改动通过固定买单逐笔配对差值镜，`5m` 核验取完整 5m 库并过 `tools/cn_5m_warehouse_duckdb.py` 零截断自检；⑧ `l50_referee_ext.py` 三口径（`EW`/`2Slot`/`Act_1S`）+ 实盘 4 硬数 + `50` 次联合微调（同剔 `924` 窗）留存 `>= 60%`；⑨ 盲盒 `OOS（样本外）` 单次开箱胜出且独立红队 `PASS`；⑩ 跑通对账门禁与 `auto_code_gate.py`，获 `Buwen` 本轮书面拍板后按新上旧退把旧版归档至 `_archive/YYYYMMDD_说明/` 再切换真源。

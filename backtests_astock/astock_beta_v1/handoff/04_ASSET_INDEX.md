# 硬盘素材与禁用缓存索引

> **原则**：只列路径、实测大小、用途与日期覆盖，不拷贝大文件。所有大小均通过 `ls` 与 `du` 实测；明确标出含财务、估值或低波字段的禁用资产，接手模型严禁读取禁用文件或禁用列。

## 一、`sim-portfolio/data/` 下 A 股相关 Parquet 与核心原始库

### 1. A 股相关 Parquet 清单（共 16 项，含禁用分级）

<table>
<tr><th>文件路径（相对 `sim-portfolio/data/`）</th><th>实测大小</th><th>行列规模</th><th>日期覆盖</th><th>用途与合规状态</th></tr>
<tr><td>`cn_hk_price_db/a_daily.parquet`</td><td>585.06 MB</td><td>16,867,690 × 12</td><td>1990/12/19 至 2026/11/27</td><td>A 股全市场日线行情（可用，前复权须用 `close / qfq_factor`）</td></tr>
<tr><td>`cn_hk_price_db/a_delisted_daily.parquet`</td><td>16.27 MB</td><td>480,688 × 12</td><td>2015/01/05 至 2026/07/16</td><td>A 股退市股日线，防幸存者偏差（可用）</td></tr>
<tr><td>`cn_hk_price_db/bj_daily.parquet`</td><td>9.78 MB</td><td>287,692 × 12</td><td>2011/12/12 至 2026/09/08</td><td>北交所日线，A 股 Beta 常规池多剔除北交所（按规选用）</td></tr>
<tr><td>`cn_hk_price_db/hk_daily.parquet`</td><td>148.14 MB</td><td>8,478,565 × 12</td><td>1998/06/01 至 2026/09/08</td><td>港股日线行情，仅跨市场映射参考（禁止 `yfinance`）</td></tr>
<tr><td>`all_strategies_5m_complete_pit.parquet`</td><td>45.67 MB</td><td>2,538,624 × 11</td><td>2021/01/04 至 2026/11/13</td><td>5 分钟 K 线 `PIT（点时点）` 库（可用）</td></tr>
<tr><td>`cand_5m_bars_v15_complete.parquet`</td><td>45.67 MB</td><td>2,538,624 × 11</td><td>2021/01/04 至 2026/11/13</td><td>候选股 5 分钟 K 线库（可用）</td></tr>
<tr><td>`a_margin_pit_2015_2026.parquet`</td><td>284.51 MB</td><td>6,612,045 × 11</td><td>2015/01/05 至 2026/11/26</td><td>两融余额与净买入 `PIT（点时点）` 数据（可用）</td></tr>
<tr><td>`top50_pm_holdings_2016_2026_pit.parquet`</td><td>4.74 MB</td><td>182,880 × 24</td><td>2015/03/31 至 2026/09/30</td><td>前 50 绩优公募季度持仓（可用，仅作审美对照与高拥挤扣分）</td></tr>
<tr><td>`top50_pm_roster_by_year_2016_2026.parquet`</td><td>0.05 MB</td><td>550 × 15</td><td>2016 至 2026 年</td><td>逐年前 50 绩优公募名单（可用）</td></tr>
<tr><td>`a_fund_holdings_pit_2015_2026.parquet`</td><td>11.80 MB</td><td>159,542 × 21</td><td>2015/03/31 至 2026/09/30</td><td>全市场公募持仓 `PIT（点时点）` 数据（可用）</td></tr>
<tr><td>`pit_flash_ir_industry_heat_2021_2026.parquet`</td><td>55.50 MB</td><td>273,130 × 79</td><td>2021/01/04 至 2026/11/27</td><td>电报、互动易、散户三层去漂移行业热度（可用，须取 `*_t1` 列）</td></tr>
<tr><td>`pit_flash_ir_regime_daily_2021_2026.parquet`</td><td>0.35 MB</td><td>1,430 × 68</td><td>2021/01/04 至 2026/11/27</td><td>三层热度日频大盘环境表（可用）</td></tr>
<tr><td>`a_concept_business_pit.parquet`</td><td>16.12 MB</td><td>413,091 × 17</td><td>2018/04/03 至 2026/11/27</td><td>概念首纳与主营业务 `PIT（点时点）` 库（可用概念首纳列；禁读未来汇总列）</td></tr>
<tr><td>`a_concept_live_snapshot_20261127.parquet`</td><td>5.20 MB</td><td>82,914 × 18</td><td>2026/11/27 快照</td><td>实盘最新概念快照（仅实盘用，历史回测禁用）</td></tr>
<tr><td>`pit_reg_tox_notices_5y_complete.parquet`</td><td>1.79 MB</td><td>44,913 × 4</td><td>2021/10/08 至 2026/11/17</td><td>监管与毒性公告事件库（仅可用治理合规部分）</td></tr>
<tr><td>`a_broker_reports_5y_pit.parquet`</td><td>4.55 MB</td><td>101,899 × 26</td><td>2021/01/02 至 2026/11/27</td><td>个股研报（**部分禁用**：只准用覆盖与首次覆盖计数，严禁 `eps_pred_*` 与 `pe_pred_*`）</td></tr>
<tr><td>`a_industry_reports_5y_pit.parquet`</td><td>5.07 MB</td><td>101,841 × 26</td><td>2021/01/02 至 2026/11/27</td><td>行业研报（**部分禁用**：剔除头豹，严禁 `eps_pred_*` 与 `pe_pred_*`）</td></tr>
<tr><td>`a_valuation_isst_pit_2015_2026.parquet`</td><td>1000.74 MB</td><td>11,681,575 × 20</td><td>2015/01/05 至 2026/11/26</td><td>**部分禁用**：严禁读取估值列，只准读取 `date`/`code`/`ticker`/`float_mv_yi`/`total_mv_yi`/`isST`</td></tr>
<tr><td>`a_three_statements_pit_2015_2026.parquet`</td><td>70.35 MB</td><td>240,332 × 52</td><td>2014/12/31 至 2026/09/30</td><td>**彻底禁用**：三张财务报表数据，A 股 Beta 严禁加载</td></tr>
<tr><td>`a_fundamentals_pit_2015_2026.parquet`</td><td>19.33 MB</td><td>238,314 × 28</td><td>2014/12/31 至 2026/09/30</td><td>**彻底禁用**：财务基本面摘要数据，A 股 Beta 严禁加载</td></tr>
<tr><td>`a_earnings_preannounce_pit_2015_2026.parquet`</td><td>50.72 MB</td><td>151,500 × 22</td><td>2014/12/31 至 2026/12/31</td><td>**彻底禁用**：业绩预告盈利字段，A 股 Beta 严禁加载</td></tr>
</table>

### 2. `sim-portfolio/data/` 下关键 SQLite、原始目录与政策大模型定位
* **SQLite（仅只读 `?mode=ro`）**：`flash_news_5y_pit.db`（6.8G，电报新闻）、`xueqiu_guba_5y_pit.db`（2.1G，雪球与股吧）、`cninfo_ir_qa_5y_pit.db`（361M，互动易问答）、`cninfo_notices_5y_pit.db`（336M，公告治理，2025 年起进入全市场高频覆盖）、`astock_community_5y_pit.db`（304M）、`astock_news_5y_pit.db`（96M）、`zt_micro_tape_5y_pit.db`（56M）。
* **原始目录**：`cn_hk_price_db/`（1.9G）、`auction/`（1.4G）、`xueqiu_concepts_daily/`（17M）、`ths_limit_up_daily/`（1.7M）、`zt_pool/`（1.6M）、`kpl/`（592K）。（注：`us_price_db/` `561M` 与 `us_fundamentals_30y_permanent/` 属美股库，仅美股映射参考或隔离。）
* **政策大模型日频文件定位结果**（详见 [policy_llm_source.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/common/policy_llm_source.json)）：方案中旧路径 `policy_llm_signals_daily_pit.parquet` 不存在；原始 268 列事件源文件为 `/Users/huaichuaibeimeng/claude-projects/output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_20261125.parquet`（667 × 268，含 227 列未来收益列不可直读）；**可直接复用的严格 `PIT（点时点）` 日频展开表**为 `s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet`（11.94 MB，2,648 × 1,178，覆盖 `2016/01/04 至 2026/11/27`）。

## 二、`inst_beta_v4_refinery/` 目录与 V4 因子规模总览（总计 `60G`）

### 1. V4 已测因子总规模与核心目录实测大小
* **`s1_policy_bottom/`（17G）**：累计盲测 `1,404` 个严格 `PIT（点时点）` 独立因子，覆盖 `2016/01/04 至 2026/11/27`（2,648 个交易日）。
  * `w1_data_and_events/`（11M）：`policy_bottom_daily_pit_2016_2026.parquet`（9.60 MB，2,648 × 820）、`policy_bottom_episodes_dna.json`、`policy_bottom_w1a_report.md`。
  * `w1b_policy_llm_and_pm_leaders/`（13M）：`w1b_daily_pit_panel_2016_2026.parquet`（11.94 MB，2,648 × 1,178，含 170 列 `llm_*` 与 225 列 `me_*`）、`golden_policy_triggers_audit.csv`、`w1b_policy_llm_and_pm_report.md`。
  * `w2a_500_pv_chip_pm_factors/`（3.5G，其中 `_cache/` `3.4G`）：测试 `570` 个因子；`w2a_520_factors_leaderboard.csv`（1.3MB）、`w2a_manifest.json`、`w2a_report.md`。
  * `w2b_550_policy_heat_buyside_factors/`（3.5G，其中 `_cache/` `3.4G`）：测试 **`610` 个**政策文本与买方热度因子；`w2b_550_factors_leaderboard.csv`（2.3MB）、`w2b_top60_steel_factors.json`、`w2b_report.md`。
  * `w2c_200_broker_concept_factors/`（2.3G，其中 `_cache/` `2.3G`）：测试 **`224` 个**券商研报与概念首纳因子；`w2c_top40_steel_factors.json`、`w2c_report.md`。
  * `s1_supp_pair_triple_and_weekly1000/`（478M，`_dyn_policy_cache/` `471M`）：包含宏观周频千因子库检验 `weekly1000_policy_audit.csv`（315.6KB，对应 `master_weekly_1000factors_pit.parquet` 共 1,116 × 1,136，剔除未来列后有效 **`1,107` 列** `PIT（点时点）` 宏观因子）、`pair_12720_synergy_leaderboard.csv`、`triple_5000_synergy_leaderboard.csv`、`nt12_and_polymarket_audit.json`。
  * `a2_micro_and_frontier/`（1.5G）、`a2_wave2_burst/`（2.0G）、`a2_crossdomain_master/`（1.2G）、`s1_v4_final_seal/`（612K）、`s1_v41_double_audit_final/`（944K）：含封板规格 `s1_v4_final_spec.json`、`S1_POLICY_BOTTOM_V4_FINAL_REPORT.md`、`S1_V41_DOUBLE_AUDIT_FINAL_REPORT.md`。
* **`s2_subbeta_rotation/`（9.3G）**：累计盲测 `1,227` 个因子（`W2A 587` + `W2B 640`），覆盖 `2016/01/04 至 2026/11/26`。
  * `w1a_60m_mainline_dna/`（337M）：`s2_sw2_sw3_daily_pit_2016_2026.parquet`（323.51 MB，948,528 × 246，申万二三级去拖拽日频面板，纯非财务，可用）。
  * `a2_w1b_regime_and_defense/`（16M）：`s2_4state_regime_2016_2026_pit.parquet`（3.21 MB，2,648 × 211，四态状态机，可用）。
  * `w2a_550_rotation_core_factors/`（3.5G，`_cache/` `3.4G`）：`587` 因子榜单与 Top 60 矩阵、`w2a_report.md`。
  * `w2b_600_heat_report_defense_factors/`（3.5G，`_cache/` `3.4G`）：`640` 因子榜单与 Top 60 矩阵、`w2b_report.md`。
  * `w567a_entry_exit_hold_grid/`（1.3G）、`a2_w2_frontier/`（237M）、`s2_v4_final_seal/`（414M）：`S2_SUBBETA_ROTATION_V4_FINAL_REPORT.md`、`_s2_v4_sealed_configs.json`。
* **`s3_maintrend_leader/`（8.7G）**：累计盲测 `1,272` 个因子（`W2A 630` + `W2B 642`），覆盖 `2016/01/04 至 2026/11/26`。
  * `w1_s3_base_and_gatekeeper/`（1.5G）：`s3_base_panel_2016_2026_pit.parquet`（1,548.19 MB，6,565,930 × 186）、`s3_macro_golden_panel_2016_2026_pit.parquet`（4.93 MB，2,648 × 1,552）。
  * `w2a_600_fundamental_chip_factors/`（3.5G，`_cache/` `3.4G`）：`630` 因子（含财务低波）、`w2a_report.md`。
  * `w2b_600_global_heat_macro_factors/`（3.5G，`_cache/` `3.4G`）：`642` 因子（跨市场/热度/宏观/反拥挤）、`w2b_report.md`。
  * `w567a_entry_exit_macro_grid/`（15M）、`a2_s3_frontier_challenger/`（90M）、`s3_v4_final_seal/`（81M）：`S3_MAINTREND_LEADER_V4_FINAL_REPORT.md`、`_s3_v4_sealed_configs.json`。
* **`nonlinear_u_shape_mine/`（1.8G）**：扫描 `472` 个连续 `PIT（点时点）` 因子（2,832 组），覆盖 `2016/01/04 至 2026/11/26`。
  * 关键文件：`eval_base.npz`（72.7 MB）、`u_shape_nonlinear_gems.csv`（1.0 MB）、`u_shape_audit_report.md`、`scan_summary.json`、`nonlinear_bell_factors_pit/`（1.7G，含 30 个 `(2647, 5828)` 折叠矩阵与 `nonlinear_top30_meta.json`）。
* **`v5_single_slot_sniper/`（14G）**：V5 与 V5.1 单仓研究与策略目录，覆盖 `2016/01/04 至 2026/11/27`。
  * 顶层研究与脚本：`research_4layer_capacity_gated.json`（421 KB）、`run_4layer_capacity_gated.py`、`research_4layer_cascade_vs_flat.json`（523 KB）、`run_4layer_cascade_audit.py`、`research_nofin_leader_dna.json`（259 KB）、`run_nofin_leader_dna.py`。
  * 子目录：`s1_single_slot/`（408K，含 `v5_s1_surge_exemption_audit.json` 与 `V5_S1_SINGLE_SLOT_REPORT.md`）、`s1_single_slot_nofin/`（3.3G，含 `_cache_nofin/` `3.3G`、`v51_s1_main_summary.json`、`V51_S1_NOFIN_REPORT.md`）、`s2_single_slot/`（640K）、`s2_single_slot_nofin/`（8.4G，含 `_cache_nofin_full/` `4.7G`、`_cache_nofin_trunc_20241231/` `3.7G`、`v51_s2_spec.json`、`v51_s2_annual_5y.csv`、`V51_S2_NOFIN_REPORT.md`）、`s3_single_slot/`（338M，含 `_cache_v5_s3_signals.parquet` `327.4 MB`、`v5_s3_spec.json`、`V5_S3_SINGLE_SLOT_REPORT.md`）、`s3_single_slot_nofin/`（2.0G，含 `_panel_cache/` `2.0G`、`v51_s3_nofin_spec.json`、`v51_s3_nofin_gap_benchmark.json`）。
* **`v6_fractal_youzi_beta/`（8.7G）**：游资 10 至 30 倍拉长实验，测试 `234` 枚纯非财务因子，覆盖 `2016/01/04 至 2026/11/27`。
  * 关键文件：`V6_FRACTAL_YOUZI_BETA_REPORT.md`、`v6_fractal_summary.json`、`v6_200plus_factor_scorecard.csv`、`v6_top20_orthogonal_factors.csv`、`v6_exit_tree_grid.csv`、`v6_static_nofin_audit.json`、`v6_phase1_cache.py` 至 `v6_phase4_seal.py`、`v6_static_auditor.py`；缓存目录 `_cache_v6/`（1.9G）与 `_cache_v6_top/`（6.8G，232 个文件）。
* **其他配套目录**：`research_track/`（6.4M）、`shared_audit_engine/`（847M，`v4_universal_double_audit.py` 通用双审引擎与 `_cache_killswitch*`）、`stage4_cross_strategy_synergy/`（348M）、`stage5_final_assembly_and_prod/`（984K，`INSTBETA_V4_GRAND_FINAL_REPORT.md`）、`v5_single_slot_nofin/`（0B 空目录）。

## 三、已禁用缓存与不可再用清单（含财务、估值或低波字段）

1. **彻底禁用（整体含财务、估值或低波字段，严禁作为 A 股 Beta 缓存直读）**：
   * `s1_policy_bottom/w2a_500_pv_chip_pm_factors/_cache/w2a_top60_factors/`（含 `fcf` 等财务字段；`s1_policy_bottom/_cache/` 为指向各波缓存的索引软链目录，同禁）
   * `s1_policy_bottom/w2b_550_policy_heat_buyside_factors/_cache/w2b_top60_factors/` 与 `w2c_200_broker_concept_factors/_cache/w2c_top40_factors/`（含 `eps` 盈利字段）
   * `s2_subbeta_rotation/w2a_550_rotation_core_factors/_cache/w2a_top60_factors/` 与 `w2b_600_heat_report_defense_factors/_cache/w2b_top60_factors/`（含 `fcf`、`gm_q`、`ocf`、`capex`、`eps`）
   * `s3_maintrend_leader/w1_s3_base_and_gatekeeper/s3_base_panel_2016_2026_pit.parquet`（含 `peTTM_pit`、`vol_60d`）与 `s3_macro_golden_panel_2016_2026_pit.parquet`（含全市场 PE/PB 等估值列）
   * `s3_maintrend_leader/w2a_600_fundamental_chip_factors/_cache/w2a_top60_factors/`（含 `fcf`、`ocf`、`roe`）
   * `s3_maintrend_leader/a2_s3_frontier_challenger/_cache_full/a2_pool_cache.parquet`（含 `vol_60d`、`peg`、`ocf`、`fcf`）
   * `v5_single_slot_sniper/s3_single_slot/_cache_v5_s3_signals.parquet`（含 `vol_60d`、`peTTM_pit`、`pbMRQ_pit`、`psTTM_pit`、`peg_pit_g3`、`rev_q_yoy`、`gm_q`、`ocf_to_ni_ttm`）
   * `nonlinear_u_shape_mine/nonlinear_bell_factors_pit/` 与 `eval_base.npz`（混含 `ocf`、`vol_60` 等财务与低波列；若提取其中纯量价因子必须逐个核验剔除全部财务/低波矩阵，严禁整目录直读）
   * `shared_audit_engine/_cache_killswitch*/` 内 `stmt_pit_features.parquet` 与 `preannounce_pit.parquet`（含三表与业绩预告财务排雷字段，A 股 Beta 仅可用纯治理排雷 `NOFIN_GOV_ONLY`）
2. **可安全复用的纯非财务缓存（经 `meta` 与源码扫描零财务命中）**：
   * `v5_single_slot_sniper/s1_single_slot_nofin/_cache_nofin/`（3.3G）
   * `v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full/`（4.7G）与 `_cache_nofin_trunc_20241231/`（3.7G）
   * `v5_single_slot_sniper/s3_single_slot_nofin/_panel_cache/`（2.0G：`nofin_panel.parquet` + `nofin_macro.parquet`）
   * `v6_fractal_youzi_beta/_cache_v6/`（1.9G）与 `_cache_v6_top/`（6.8G）
   * `s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet`（仅限政策文本与大盘量价列）与 `s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet`（申万二三级去拖拽面板）

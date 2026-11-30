# Strategy 2 细分主线轮动研究与因子设计说明（`S2_SubBetaRotation`）

> 对应交付：[`s2_rotation_hypotheses_80.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave2_pm_and_s2s3/s2_rotation_hypotheses_80.json)（8 个正交域 × 10 因子 = 80 个严格 `PIT` 可编程因子）。
> 硬红线：零 `akshare` / 零 `yfinance`；所有 `SQLite` 强制 `mode=ro`；全部经验规律与阈值仅基于 `<= 2024-12-31` 截断集归纳；严守 `D8` 零卖方目标价；零事后个股名单硬编码。

---

## 一、核心结论先行

1. **市场状态决定轮动持仓与胜率上限**：`S2_SubBetaRotation` 不是固定持有 `10` 至 `25` 天的单一动量策略，而是一套受体制门控的轮动系统。在 `<= 2024-12-31` 的 `969` 个交易日里，`pit_flash_ir_regime_daily_2021_2026.parquet` 清晰拆出 `UNIPOLAR_MAINLINE`（`439` 天）与 `FAST_ROTATION`（`239` 天）。前者容许拉满 `Wave-2` 扩散弹性与 `MA5/MA10` 缩量回踩吃满 `+200%+` 机会年；后者必须启用缩仓短打与概念集邮假突破否决。
2. **机构先导 vs 散户滞后是 `S2` 最高纯度的剪刀差**：在 `pit_flash_ir_industry_heat_2021_2026.parquet` 的 `<= 2024-12-31` 训练集（`118,329` 条有效 `SW2` 记录）上，`early_inst_golden_flag_t1 == 1`（`n=6,997`）未来 `20d` 等权收益均值升至 `+1.01%`（基准为 `+0.75%`）；相反，当散户舆情滞后冲顶 `retail_lag_z_t1 > 2.0`（`n=6,114`）时，未来 `5d` 收益塌陷至 `-0.01%`、`20d` 跌至 `+0.32%`，构成最硬的 `S2` 止盈信号。
3. **科技暴跌防守切「医药 > 消费」只在早期窗口成立**：`<= 2024-12-31` 实证显示，仅当科技处于前期高拥挤（`tmt_prior60 > +5%`）且刚跌破短趋势（`tmt_prior10 < -4%` 且破 `MA20`）时，切入医药的 `10d` 胜率击败白酒达 `64.6%`（`n=48`）；一旦拖到 `tmt_prior20 <= -8%`（`n=60`），再追着切医药胜率暴跌至 `26.7%`，此时必须反手触发切回科技进攻（`S3_ROTATE_BACK_TECH`），并保留强消费刺激时改走 `S1B` 白酒/消费的宏观门控。

---

## 二、本地实盘数据库映射与 `PIT（点时点）` 审计摘要

| 数据底座 | 已核验关键字段 | `<= 2024-12-31` 实证特征与注意事项 | `PIT` 防前视规则 |
|---|---|---|---|
| `pit_flash_ir_industry_heat_2021_2026.parquet` | `70` 列（`SW2` `131` 个、`SUB_THEME` `60` 个）；含 `_t1` 预移位列 `inst_lead_minus_retail_lag_t1`、`early_inst_golden_flag_t1`、`flash_x_ir_resonance_t1`、`retail_lag_z_t1`、`mainline_20d_z120_t1` | 训练集 `185,079` 行；注意 `broker_report_avail_flag == 0` 且 `broker_report_share` 全为空，需无缝回落至 `ir_survey_fulltext_5y_pit.db` + `ir_qa` 调研代理 | 直接使用 `T` 日行的 `_t1` 列；非 `_t1` 列（如 `overnight_burst`、`retail_lag_pct_rank`）强制 `shift(1)` |
| `pit_flash_ir_regime_daily_2021_2026.parquet` | `68` 列；`text_regime_t1`、`heat_hhi_20d_t1`、`sw2_heat_hhi_5d/20d`、`top3_jaccard_5d_t1/20d_t1`、`leader_turnover_20d_t1`、`n_unique_top1_20d`、`n_surging_themes_z15` | 训练集 `969` 天：`UNIPOLAR` `439` / `COLD` `280` / `FAST_ROT` `239`；`leader_turnover_20d` 中位 `0.474`、`p90=0.632`；`n_unique_top1_20d` `p90=10` | `_t1` 列直读；EOD 列统一 `shift(1)`；绝不引入全样本分位数 |
| 文本与公告 `SQLite` 库 | `cninfo_ir_qa_5y_pit.db`、`ir_survey_fulltext_5y_pit.db`、`cninfo_notices_5y_pit.db`、`flash_news_5y_pit.db`、`zt_micro_tape_5y_pit.db` | 互动易硬实锤与软推诿存在约 `6.2%` 同文重叠，必须挂载向前 `12` 字否定词窗口；`D8` 严禁提取目标价或评级 | 全部 `SQLite` 只读 `mode=ro`；文本 `pub_datetime_cst < T 09:20:00` 归 `T`，否则 `T+1` |
| 财务、持仓、估值与龙虎榜 | `a_three_statements_pit_2015_2026.parquet`、`a_fund_holdings_pit_2015_2026.parquet`、`top50_pm_holdings_2016_2026_pit.parquet`、`a_valuation_isst_pit_2015_2026.parquet`、`lhb_stockday_5y_pit_20241231.parquet` | 财报与持仓存在跨季披露滞后；龙虎榜盘后 `17:00` 披露；`lhb_lhasa_share` 有效抓散户接盘顶 | 财报按 `NOTICE_DATE < T`；持仓按 `pit_avail_date < T`；估值/龙虎榜/两融按 `date <= T-1` |
| 概念、价格与宏观面板 | `kpl_plates_2018_2026_merged.jsonl`、`a_daily.parquet`、`sw_2021_pit_clean.parquet`、`daily_market_panel_2000_20261125.parquet`、`breadth_daily`、`macro_pain_daily` | 概念首次纳入须由逐日增量快照回溯 `250d` 缺失确认，严禁静态汇总表回填 | 概念 `date <= T-1`；`sw_2021` `start_date <= T-1`；`a_daily` 行情 `date <= T-1` |

---

## 三、八大正交因子域架构（80 因子分工边界）

| 域编号与名称 | 核心职责与交易机制 | 代表性 `P0` 锚点 |
|---|---|---|
| `S2_D1_regime_unipolar_vs_fastrot` (`10`) | 用行业集中度、主题 `Jaccard` 留存率、龙头更替率与半衰期，把市场实时切分为「单极主升」与「电风扇快轮」 | `S2_D1_01`, `S2_D1_03`, `S2_D1_04`, `S2_D1_05`, `S2_D1_10` |
| `S2_D2_inst_lead_retail_lag_heat` (`10`) | 直连 `pit_flash_ir_industry_heat` 的机构/电报/调研领先剪刀差，叠加 `retail_lag_z_t1 >= 2.0` 散户高潮止盈器 | `S2_D2_01`, `S2_D2_02`, `S2_D2_03`, `S2_D2_08`, `S2_D2_09` |
| `S2_D3_concept_first_inclusion` (`10`) | 捕捉 `250d` 真首次纳入 `[T+0, T+15]` 首波放量 + 机构席位红利，硬否决 `>18` 概念集邮杂毛与一日游惯犯 | `S2_D3_01`, `S2_D3_02`, `S2_D3_03`, `S2_D3_07`, `S2_D3_09` |
| `S2_D4_product_ir_authenticity` (`10`) | 分产品 `HHI` 纯度、新产品拆行、毛利研发扩张、`12` 字否定窗口硬实锤净分、首次跨券商覆盖突变（零目标价） | `S2_D4_01`, `S2_D4_03`, `S2_D4_04`, `S2_D4_05`, `S2_D4_08`, `S2_D4_10` |
| `S2_D5_subsector_diffusion_catchup` (`10`) | 旗舰突破后 `Wave-2/Wave-3` 补涨：`3x–10x` 市值弹性比、滞涨放量突破、`Top50 PM` 跨界增持与末期垃圾股否决 | `S2_D5_01`, `S2_D5_02`, `S2_D5_03`, `S2_D5_04`, `S2_D5_10` |
| `S2_D6_tech_crash_defensive_switch` (`10`) | 科技高位早期破位切医药（`64.6%` 胜率）、反腐/强刺激切消费门控、红利底保护及 `tmt20d <= -8%` 反向切回科技 | `S2_D6_01`, `S2_D6_02`, `S2_D6_05`, `S2_D6_06`, `S2_D6_08`, `S2_D6_09` |
| `S2_D7_rotation_micro_and_exit` (`10`) | 剔除一字板锁死、优选 `MA5/MA10` 缩量首次回踩、上影线与拉萨席位派发预警、`SW2` 板块破位快砍与 `1.8×ATR` 锁盈 | `S2_D7_01`, `S2_D7_02`, `S2_D7_04`, `S2_D7_05`, `S2_D7_06`, `S2_D7_09` |
| `S2_D8_nonlinear_resonances_s2` (`10`) | 跨维度非线性共振：四柱高胜率点火、单极机会年倍增、快轮狙击与假突破陷阱、`S2` 盈利且季报达标自然接力升舱 `S3` | `S2_D8_01`, `S2_D8_02`, `S2_D8_04`, `S2_D8_06`, `S2_D8_09`, `S2_D8_10` |

---

## 四、给后续回测工程的硬接口契约

1. **关于 `Wave 0` 三张专项表**：在 `em_research_reports_pit`、`concept_inclusion_history_pit`、`main_product_rev_pit` 未全量并表前，因子 `S2_D2_08`、`S2_D3_01`、`S2_D4_01/02/08/09` 已显式声明实时 `PIT` 代理字段（`ir_survey_fulltext_5y_pit.db`、`kpl_plates` 增量快照、`a_three_statements_pit`），回测代码必须支持自动降级读取而非报错跳过。
2. **严禁截断漂移**：所有 `pct_rank` 与 `zscore` 在 `2024-12-31` 物理截断测试中只准使用严格因果向后滚动窗口，确保 `<= 2024-12-31` 行特征值在全样本与截断样本间字节级一致。

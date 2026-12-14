# 全A独立主线归类与5年PIT三维排位大表 · 上游接口契约（schema_spec.md · v1.1）

> 上游真源文件：
> - 词典：`sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/mainline_taxonomy_v1.json`（v1.2.0：32 个独立 `L1` 大主线 + **82 个中颗粒度 `L2` 赛道**，含机器人 4 赛道与独立 `L2_ADV_3D_PRINTING` 3D打印与增材制造）
> - 细颗粒度对照词典：`sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/mainline_taxonomy_l3_fine.json`（153 个 `L3` 细分环节，专供 `@pit-auditor` 做 `32 L1` vs `82 L2` vs `150+ L3` 同口径 5 年 PIT 回测裁决）
> - 人工覆写真源：`sim-portfolio/data/mainline_master/buwen_mainline_overrides.json`（99 只种子股：44 机器人核心 + 5 DeepSeek 核心 + 5 明确反例降级 + 45 历史跨主线拍板）

---

## 一、全队统一铁律（所有脚本强制遵守）

1. **统一解释器与禁令**：全员一律 `#!/opt/homebrew/bin/python3.13`，严禁 `import yfinance`（D12），所有 SQLite 读取强制 `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`，所有输出文件先写 `.tmp` 再 `os.replace` 原子替换（parquet 统一 `compression="zstd"`）。
2. **彻底摒弃财务估值过滤**：严禁在任何筛选、打分或回测表里使用或写入 `PE`/`PS`/`PB`/`ROE`/`gross_margin`/`target_price`/`rating` 等财务估值或卖方评级字段。主营分产品命中为加分项，缺失绝不淘汰新切入票。
3. **股票母体与 `code6` 标准**：
   - `code6` 统一 6 位纯数字字符串（如 `"000818"`），剔除北交所 `.BJ`（排除后缀 `.BJ` 以及 `code6` 首位为 `8`、`4` 或前两位为 `92` 的北交所代码）。
   - 5 年 PIT 历史表必须保留全部历史在市与已退市 A 股（来源合并 `a_daily.parquet` + `a_delisted_daily.parquet`），并标记 `is_delisted`（bool）。
4. **统一 72 个月度 PIT 截面日历（`as_of_date`）**：
   - 格式严格为 `YYYY-MM-DD` 字符串，直接由 `sim-portfolio/data/cn_hk_price_db/a_daily.parquet` 的 `date` 列取 `2021-01-01` 至 `2026-12-11` 每月最后一个交易日（首日 `2021-01-29`，末日即最新交易日 `2026-12-11`，共 72 个截面）。
   - 统一生成代码片段：
     ```python
     dts = sorted(pd.to_datetime(a_daily["date"]).dt.strftime("%Y-%m-%d").unique())
     by_m = {d[:7]: d for d in dts if d >= "2021-01-01"}
     AS_OF_DATES = [by_m[m] for m in sorted(by_m)]  # len == 72, ends 2026-12-11
     ```
5. **物理截断零漂移 CLI 契约（供 `@pit-auditor` 审计）**：
   - 所有 Thread 2 与 Thread 4 构建脚本必须支持 `--truncate-date YYYY-MM-DD` 与 `--out-dir <path>`（可选，默认输出到正式路径）。
   - 启用 `--truncate-date T` 时：① `AS_OF_DATES` 截断为 `d <= T`；② 所有底层事实源日期列（`pit_avail_date`/`trade_date_avail`/`publish_date`/`pub_dt`/`date`）在读取后第一时间硬过滤 `<= T`；③ `buwen_mainline_overrides.json` 严格按 `effective_date <= as_of_date` 过滤（2024-12-31 截断时自动 0 条生效，保证漂移 `== 0.0`）。
6. **词典正则编译标准**：
   - `RAW:` 开头词条去掉前缀直接编译；纯 ASCII 词条（匹配 `^[A-Za-z0-9\-\+\./\s]+$`）编译时包裹 `(?<![A-Za-z0-9])...(?![A-Za-z0-9])` 并开 `re.IGNORECASE`；中文词直接 `re.escape`。
   - 推荐默认权重：`strict_keywords` = `1.0`、`context_keywords` = `0.35`（若文本无对应 `L1` 或同组 `strict` 命中可再折半）、`exclude_keywords` 命中同句/同文档触发扣减或否决，防止「扫地机器人/工业机器人/黄金周/太空光伏」串台。
   - 每个 `L1` 的完整正则池建议取 `L1 自身词表 ∪ 其下所有 L2 词表`；命中具体 `L2` 赛道同时计入其父级 `L1`。

---

## 二、Thread 2 上游证据与盘面三维张量 Schema（5 年严格 PIT）

所有表统一使用 `as_of_date`（str, YYYY-MM-DD）、`code6`（str, 6位）、`l1_id`（str）、`l1_name`（str）、`l2_id`（str，82 条中颗粒度赛道之一）、`l2_name`（str）。

### 2.1 `@pillar-fund` 输出（买方知识星球 + 主营分产品 + 互动易 + 公告证伪）
1. `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/evidence_pillar1_pit.parquet`
   - 粒度：`(as_of_date, code6, l1_id, l2_id)`，每 `(as_of_date, code6)` 保留 Top 5 候选 `l1_id` 及各自最强 `l2_id`（允许单股在同 `l1_id` 下挂多条高分 `l2_id`，建议 Top 2）。
   - 必需列：
     - `as_of_date` (str), `code6` (str), `l1_id` (str), `l1_name` (str), `l2_id` (str), `l2_name` (str)
     - `mainop_hit_score` (float32, 0..100, `MAINOP_PRODUCT_PIT` 主营分产品持续命中分，缺失为 0.0 不惩罚)
     - `ir_qa_90d_hits` (int32), `ir_qa_180d_hits` (int32), `ir_qa_decay_score` (float32, 0..100, 互动易与概念提及带时间衰减爆发分)
     - `zsxq_90d_hits` (int32), `zsxq_180d_hits` (int32), `zsxq_share` (float32, 0..1, 该主线占该股知识星球总提及比例，2025-02前为0)
     - `zsxq_score` (float32, 0..100, 2025-02 前严格为 0.0 绝不倒灌)
     - `fund_share` (float32, 0..1, 该股 Pillar 1 各主线得分占比)
     - `fund_shift_90d` (float32, 近 90 天相对过去 1 年新切入跃迁增量)
     - `fund_score` (float32, 0..100, Pillar 1 融合主分)
2. `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/debunk_flags_pit.parquet`
   - 粒度：`(as_of_date, code6, l1_id)`（若公告未明指具体主线则 `l1_id="ALL"`）
   - 必需列：`as_of_date` (str), `code6` (str), `l1_id` (str), `debunk_level` (int8: 1=未形成收入/尚未供货, 2=明确澄清不涉及/无相关业务), `debunk_penalty` (float32, 0..40 扣分项), `latest_notice_date` (str, `<= as_of_date`), `debunk_snippet` (str, <=120字)。

### 2.2 `@pillar-sell` 输出（卖方研报 + 机构调研）
- `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/evidence_pillar2_pit.parquet`
  - 粒度：`(as_of_date, code6, l1_id, l2_id)`（每股每截面保留 Top 5 候选主线/赛道）
  - 必需列：
    - `as_of_date` (str), `code6` (str), `l1_id` (str), `l1_name` (str), `l2_id` (str), `l2_name` (str)
    - `cnt_90d` (int32), `cnt_180d` (int32), `cnt_365d` (int32), `n_orgs_180d` (int32, 独立覆盖券商数)
    - `sell_share` (float32, 0..1, 该主线研报占该股总命中研报比例)
    - `sell_shift_ratio` (float32, 近 90 天占比相对过去 1 年跃迁增量)
    - `survey_orgs_90d` (int32), `survey_orgs_180d` (int32, 来自 `inst_survey_pit_2021_2026.parquet`)
    - `sell_score` (float32, 0..100, 结合 `log1p(cnt)` 与 `sell_share` 反大票偏置，零目标价/评级)

### 2.3 `@pillar-hot` 输出（游资淘股吧 + 5年社区 + 低权先验）
- `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/evidence_pillar3_pit.parquet`
  - 粒度：`(as_of_date, code6, l1_id, l2_id)`（每股每截面保留 Top 5 候选主线/赛道）
  - 必需列：
    - `as_of_date` (str), `code6` (str), `l1_id` (str), `l1_name` (str), `l2_id` (str), `l2_name` (str)
    - `mentions_30d` (int32), `mentions_90d` (int32), `mentions_180d` (int32)
    - `n_kols_90d` (int32, 淘股吧游资独立人数，2025-02前为0), `comm_hits_90d` (int32, 雪球股吧+现役社区提及数)
    - `kpl_stay_days_180d` (int32, 开盘啦仅作驻留时长参考，极低权重绝不覆写独立L1/L2)
    - `hot_share` (float32, 0..1, 该主线占该股总热门提及专一度)
    - `hot_score` (float32, 0..100, Pillar 3 游资与社区共识主分)

### 2.4 `@pillar-tape` 输出（盘面跟涨 + 中间赛道日收益矩阵 + 轮动状态）
1. `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/track_daily_exret_pit.parquet`（对齐 #13 约定，供 `@cross-corr-3d` 直接消费）
   - 列：`as_of_date` (str), `level` (`"L1"`/`"L2"`), `l1_id` (str), `track_id` (str, L1填`l1_id`, L2填`l2_id`), `track_name` (str), `trade_date` (str, 过去250交易日 `<= as_of_date`), `raw_ret` (float64), `ex_ret` (float64), `mkt_ew_ret` (float64), `anchor_cnt` (int32)。
2. `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/track_anchor_baskets_pit.parquet`
   - 列：`as_of_date` (str), `level` (`"L1"`/`"L2"`), `l1_id` (str), `track_id` (str), `code6` (str), `anchor_score` (float32)。
3. `sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/evidence_pillar4_tape_pit.parquet`
   - 粒度：`(as_of_date, code6, l1_id, l2_id)`（覆盖全部候选 + 盘面强联动 `L1/L2` Top 5）
   - 必需列：`as_of_date`, `code6`, `l1_id`, `l1_name`, `l2_id`, `l2_name`, `up_mean_ret` (float32), `up_mean_ex` (float32), `up_win_ex` (float32, 0..1), `up_ge5_cnt` (int16), `up_true_zt_cnt` (int16, 10cm>=9.5% / 20cm>=19.5%), `corr_1m` (float32), `corr_3m` (float32), `corr_6m` (float32), `corr_1y` (float32), `peak_20d_corr` (float32), `tape_regime_shift` (float32, `corr_1m - max(corr_6m, corr_1y)`), `tape_score` (float32, 0..100)。
4. `sim-portfolio/data/mainline_master/mainline_wave_regime_pit.parquet`
   - 粒度：`(as_of_date, level, l1_id, track_id)`（`level` 取 `"L1"` 或 `"L2"`）
   - 必需列：`as_of_date`, `level`, `l1_id`, `l1_name`, `track_id`, `track_name`, `ret_1m`, `ret_3m`, `ex_ret_1m`, `ex_ret_3m`, `amt_share_1m` (成交占比), `leader_code6`, `leader_name`, `regime_tag` (`"主升领涨"`/`"强势轮动"`/`"分化震荡"`/`"退潮走弱"`), `rank_in_market` (int16), `rank_within_l1` (int16, L2在所属L1内排名)。

### 2.5 `@cross-corr-3d` 输出（三维交叉相关性张量）
1. `sim-portfolio/data/mainline_master/stock_track_3d_corr_pit.parquet`
   - 粒度：`(as_of_date, code6, l2_id)`，每 `(as_of_date, code6)` 保留相关性最强的 **Top 5 赛道**（覆盖全部 82 条中颗粒度赛道）。
   - 必需列：`as_of_date` (str), `code6` (str), `l1_id` (str), `l1_name` (str), `l2_id` (str), `l2_name` (str), `corr_1m` (float32), `corr_3m` (float32), `corr_6m` (float32), `corr_1y` (float32), `peak_20d_corr` (float32), `up_follow_score` (float32, 0..100), `corr_rank_in_stock` (int8, 1..5), `pure_tape_discovery_flag` (bool, 基本面尚未覆盖但近1M/3M相关性飙升的新切入发现标记)。
2. `sim-portfolio/data/mainline_master/track_track_3d_corr_pit.parquet`
   - 粒度：`(as_of_date, window, track_a, track_b)`，其中 `window` in `("1M", "3M", "6M", "1Y")`，`track_a < track_b` 为 82 条 `l2_id`；保留全部同 `l1_id` 内部对子 + 跨 `l1_id` 中 `|corr| >= 0.25` 的对子。
   - 必需列：`as_of_date` (str), `window` (str), `l1_a` (str), `track_a` (str), `track_a_name` (str), `l1_b` (str), `track_b` (str), `track_b_name` (str), `same_l1` (bool), `corr` (float32), `co_up_rate` (float32, 0..1), `lead_lag_1d` (float32, `corr(track_a(t-1), track_b(t)) - corr(track_a(t), track_b(t-1))`), `cluster_id` (str, 当期动态共振主线簇ID), `cluster_members` (str, 逗号分隔的当期共振赛道簇摘要)。

---

## 三、Thread 3 2026 现役深度非财务基本面库 JSON Schema

三个文件格式完全一致，仅用于 `all_a_mainline_live_master` 现役表，**严禁倒灌进 5 年 PIT 历史截面**：
- `@deep-tech-ai`：`sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/deep_l2_tech_ai_2026.json`（覆盖 `cluster == "tech_ai"` 6 个 L1）
- `@deep-mfg-space`：`sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/deep_l2_mfg_space_2026.json`（覆盖 `cluster == "mfg_space"` 10 个 L1，并覆核 `L2_MED_BCI_AI` 脑机接口）
- `@deep-cyc-cons`：`sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/deep_l2_cyc_cons_2026.json`（覆盖 `cluster == "cyc_cons"` 16 个 L1）

JSON 统一结构（零 PE/PS/PB/ROE/毛利率/目标价）：
```json
{
  "schema_version": "1.1.0",
  "cluster": "tech_ai | mfg_space | cyc_cons",
  "generated_at": "2026-12-14",
  "stocks": {
    "300949": {
      "code6": "300949",
      "name": "奥雅股份",
      "mainline_assignments": [
        {"l1_id": "ML_HUMANOID_ROBOT", "l1_name": "人形机器人与具身智能", "l2_id": "L2_ROB_DATA_TEST_SENSOR", "l2_name": "机器人-数采与测试", "weight": 0.85}
      ],
      "scale_totals": {"rev_2025_yi": 4.34, "np_2025_yi": -1.28, "rev_2026q3_yi": 2.71, "np_2026q3_yi": -0.20},
      "mainline_biz_clue": "财报未单列；知识星球2026-11/12纪要称海外清洗后有效数采产能10万小时/月",
      "customers_suppliers_links": "海外大厂数采订单(O链首选)，接入字节世界模型API；创始人儿子在美国从事机器人行业",
      "exact_part_work": "做物理AI稀缺的海外第一视角高质量真机数据采集(4国15类真实场景)与3D空间模型奥创引擎，解决大模型实操真机数据瓶颈",
      "evidence_sources": ["zsxq", "tgb_kol", "a_concept_business_pit", "robotics_roster"]
    }
  }
}
```
注：单股若同时被两个 cluster 触及（如 `002432` 九安医疗、`001232` 嘉立创、`603112` 华翔股份），`@fusion-eng` 按 `code6` 合并 `mainline_assignments` 并归一化 `weight` 和为 `1.0`，且以 `buwen_mainline_overrides.json` 优先级最高。

---

## 四、Thread 4 总装大表、活认知主表与 Overrides 契约（`@fusion-eng` & `@pit-auditor`）

### 4.1 5 年严格 PIT 回测大表：`sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet`
- 粒度：`(as_of_date, code6, l1_id, l2_id)`，每 `(as_of_date, code6)` 保留 Top 1 至 Top 3 真实归属赛道（双主线/五五开完整保留），全 A 含退市（剔 `.BJ`），72 个月度截面（`2021-01-29` 至 `2026-12-11`）。
- 必需列：
  - 标识：`as_of_date` (str), `code6` (str), `name` (str), `is_delisted` (bool), `l1_id` (str), `l1_name` (str), `l2_id` (str), `l2_name` (str)
  - 产业链非财务融合分：`chain_score` (float32, 0..100, 融合 Pillar 1/2/3 与有效期内 override), `debunk_penalty` (float32, 0..40)
  - 盘面跟涨与三维相关：`tape_score` (float32, 0..100), `up_mean_ret` (float32), `up_mean_ex` (float32), `up_win_ex` (float32), `up_ge5_cnt` (int16), `corr_1m` (float32), `corr_3m` (float32), `corr_6m` (float32), `corr_1y` (float32), `peak_20d_corr` (float32), `pure_tape_discovery_flag` (bool)
  - 双维共振总分与排名：`total_score` (float32, 0..100, 强要求 `chain_score` 与 `tape_score` 共振), `rank_in_l1` (int32, 1..N连续无重号), `rank_in_l2` (int32, 1..M连续无重号), `pct_rank_in_l1` (float32, 0..1)
  - 多主线权重与分层：`stock_ml_rank` (int8, 1..3), `stock_ml_weight` (float32, 同 `(as_of_date, code6)` 求和严格 `== 1.0`), `core_tier` (`"T1_双硬核核心"`/`"T2_中军与新切活票"`/`"T3_弱共振慢票"`/`"T4_边缘观察"`)
  - 动态跃迁与归因：`shift_vs_3m` (float32), `shift_vs_1y` (float32), `source_breakdown` (str, 紧凑 JSON 如 `{"fund":62,"sell":45,"hot":78,"tape":84,"override":0}`)

### 4.2 现役全 A 活认知主表
- 文件：`sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet` 与 `.json`
- 粒度：每只在市 A 股一条档案（5,200+ 股，剔 `.BJ`），除当前 Top 1-3 主线/赛道/权重/排位/三维相关性外，融合 `deep_l2_*_2026.json` 非财务 4 项硬事实、全量生效的 `buwen_mainline_overrides.json`、5 年演进轨迹（`2021 -> 2023 -> 2025 -> 3M前 -> 当下`），以及与申万/开盘啦的差异标记 `vs_sw_diff_flag`、`vs_kpl_diff_flag`。

### 4.3 `buwen_mainline_overrides.json` 增改契约（`mainline_master_ops.py override`）
- 主键为 `code6`（6位字符串），每条必含：`code6`, `name`, `effective_date` (`YYYY-MM-DD`, PIT 严格按 `<= as_of_date` 过滤), `source`, `action` (`"pin_mainlines"`/`"exclude_or_demote"`), `assignments` (`[{"l1_id","l2_id","weight","tier_hint"}]`, `sum(weight)==1.0`), `exclude_l1` (list[str]), `demote_l1` (list[str]), `non_fin_facts` (dict), `buwen_note` (str)。

### 4.4 32 个 L1 与 82 个中颗粒度 L2 赛道集群分工速查
- **`tech_ai`（6 L1 / 19 L2）**：`ML_OVERSEAS_AI_COMPUTE`(4), `ML_DOMESTIC_AI_HUAWEI`(3), `ML_DEEPSEEK_AI_APP`(3), `ML_SEMI_EQUIP_MAT_PACK`(3), `ML_MEMORY_DOMESTIC_IC`(3), `ML_CONSUMER_ELEC_AI_EDGE`(3)。
- **`mfg_space`（10 L1 / 26 L2）**：`ML_HUMANOID_ROBOT`(4: 核心硬件/软件与大脑/整机与总装/数采与测试), `ML_COMMERCIAL_SPACE`(2), `ML_LOW_ALTITUDE_EVTOL`(2), `ML_SOLID_LITHIUM_BATTERY`(3), `ML_STORAGE_GRID_EXPORT`(2), `ML_SOLAR_WIND`(2), `ML_NUCLEAR_FUSION`(2), `ML_AUTO_EV_AD`(3), `ML_QUANTUM_CYBERSEC`(2), `ML_CNC_MACHINERY`(4: 含独立 `L2_ADV_3D_PRINTING` 3D打印与增材制造)（另协同覆核 `L2_MED_BCI_AI` 脑机接口）。
- **`cyc_cons`（16 L1 / 37 L2）**：`ML_GOLD_PRECIOUS`(2), `ML_COPPER_ALUMINUM`(2), `ML_RAREEARTH_MINOR_METAL`(2), `ML_CHEMICAL_MATERIALS`(3), `ML_DEFENSE_MILITARY`(3), `ML_INNOVATIVE_PHARMA_CXO`(2), `ML_MEDTECH_AI_BCI`(3), `ML_CONSUMER_NEW_RETAIL`(3), `ML_TRAVEL_DUTYFREE_RETAIL`(2), `ML_APPLIANCE_HOME_TEXTILE`(2), `ML_REAL_ESTATE_INFRA_DEBT`(2), `ML_BANK_HIGH_DIVIDEND`(2), `ML_BROKER_INSURANCE_FINTECH`(3), `ML_COAL_OIL_GAS`(2), `ML_SHIPPING_LOGISTICS_EXPORT`(2), `ML_SOE_MA_ENV_HYDROGEN`(2)（合计 `19 + 26 + 37 = 82` L2）。

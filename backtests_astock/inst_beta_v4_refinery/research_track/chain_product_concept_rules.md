# 产业链真伪防伪与科技暴跌防守轮动研究规范（Wave 1 Deliverable 2）

> 适用策略：`S2_SubBetaRotation`（细分主线轮动）与 `S3_MainTrendLeader`（主升趋势龙头）
> 严格红线：零 `akshare` / 零 `yfinance`；所有 SQLite 只读 `mode=ro`；严格 `PIT（点时点）` 零前视（`2024-12-31` 截断零差异）；严守 D8 禁止读取或产出任何卖方目标价；绝不硬编码事后股票名单。

---

## 本地数据源盘点与接口对齐清单

本规范所有可编码特征均锚定在经物理核验的本地实盘数据底座；对 Wave 0 尚在回补入库的三张专项表，同步给出「目标全库接口」与「当前已落盘可用 `PIT（点时点）` 代理」双轨映射，绝不虚构不存在的列名。

| 数据域 | 本地已核验路径 | 表名 / 结构 | 关键可用字段与覆盖区间 | PIT 生效规则 |
|---|---|---|---|---|
| 互动易与调研全文 | `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cninfo_ir_qa_5y_pit.db` | `ir_qa` (`42,196` 行) | `sec_code`, `pub_datetime_cst`, `trade_date_avail`, `title`, `full_text`, `text_len`, `fetch_status` (`2021-01-21` 至 `2026-11-30`) | `pub_datetime_cst < T 09:20:00` 归属 `T`，否则 `T+1` |
| 巨潮公告元数据 | `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cninfo_notices_5y_pit.db` | `notices` (`1,026,458` 行) | `sec_code`, `title`, `ann_type`, `pub_datetime_cst`, `trade_date_avail` (`2020-09-14` 至 `2026-11-30`) | 同上，盘后/周末统一顺延至下一交易日 `09:30` |
| 7x24 快讯电报 | `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/flash_news_5y_pit.db` | `flash_news` (`2,449,101` 行) | `source='sina_724'`, `pub_datetime_cst`, `title`, `content` (`2021-01-19` 至 `2026-11-11`) | `< T 09:20:00` 归属 `T` |
| 雪球与股吧舆情 | `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/xueqiu_guba_5y_pit.db` | `xueqiu_posts` (`123,440`), `guba_posts` (`7,536,642`) | `symbol`/`sec_code`, `created_time_str`/`pub_time`, `text`/`title`, `reply_count`, `read_cnt` | 严格按发帖时间戳 `< T 09:20:00` 截断，且须做样本覆盖率掩码 |
| 财报三表与业绩预告 | `a_three_statements_pit_2015_2026.parquet` & `a_earnings_preannounce_pit_2015_2026.parquet` | Parquet (`2015` 至 `2026`) | `NOTICE_DATE`, `gross_margin`, `rd_to_rev`, `capex_to_rev`, `contract_liab_yoy`, `inv_to_rev`, `PREDICT_TYPE`, `ADD_AMP_LOWER` | 仅在 `NOTICE_DATE < T` 后生效，严禁按 `REPORT_DATE` 对齐 |
| 公募季度持仓 | `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet` | Parquet (`2015` 至 `2026`) | `code`, `pit_avail_date`, `fund_cnt`, `hold_pct_float`, `fund_cnt_qoq`, `hold_pct_float_qoq`, `new_inst_entry` | 严格按 `pit_avail_date < T`（季报披露日）生效 |
| 每日估值与市值 | `/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/a_valuation_isst_pit_2015_2026.parquet` | Parquet (`2015` 至 `2026`) | `date`, `code`, `close`, `float_mv_yi`, `total_mv_yi`, `isST`, `peTTM_pit`, `pbMRQ_pit`, `psTTM_pit` | `T-1` 收盘值用于 `T` 决策 |
| 龙虎榜与游资/机构席位 | `lhb_stockday_5y_pit_20241231.parquet` & `lhb_buy.parquet` | Parquet | `dt`, `c6`, `lhb_inst_net_yi`, `lhb_bayes_t2`, `lhb_lhasa_share`, `lhb_on` | 龙虎榜盘后 `17:00` 披露，严格 `T+1` 生效 |
| 概念板块每日池 | `kpl_plates_2018_2026_merged.jsonl` & `kpl_plates_5y_2021_2026_complete.jsonl` | JSONL (`2018` 至 `2026`) | `date`, `plates[].plate`, `plates[].stocks` | 盘后板块统计，严格作为 `T+1` 先验特征 |
| 行业与产品树参考 | `sw_2021_pit_clean.parquet`, `csrc_industry_pit_clean.csv`, `product_tree_map.json` | Parquet / CSV / JSON | `sw1/sw2/sw3`, `start_date`, `tree/node/layer` (`36` 树 `295` 节点) | 行业严格按 `start_date <= T`；`product_tree_map.json` 仅为结构词典参考，入池必须由财报/公告/互动易实锤验证 |
| 宏观与行业指数日频 | `daily_market_panel_2000_20261125.parquet`, `breadth_daily_2005_20261125.parquet`, `macro_pain_daily_2005_20261125.parquet` | Parquet (`2000` 至 `2026`) | `pharma_close`, `baijiu_close`, `cons_opt_close`, `csi_div_close`, `tmt_info_close`, `chinext_close`, `amount_pct_250d`, `cn_cpi_yoy` | 市场价量 `T-1` 收盘可得；宏观月度指标须按统计局发布滞后期对齐 |
| Wave 0 待落盘专项表 | `em_research_reports_pit` (20.4万研报) / `concept_inclusion_history_pit` (10年概念首次纳入) / `main_product_rev_pit` (分产品营收) | Wave 0 在建接口 | 当前未单独落盘成表时，分别由 `ir_qa` 券商调研+`notices` 调研活动、`kpl_plates` 增量首现日、`three_statements` 毛利研发三表代理 | 一旦 Wave 0 落盘即无缝切换直读，零规则改动 |

---

## Part I：买方四维防伪法则（「真切入大主线新面孔」vs「纯蹭概念杂毛」）

核心原则：**新面孔不是靠事后拍脑袋认出来的，而是靠「财务拆行变纯 + 公告互动易硬实锤 + 跨券商覆盖突变 + 概念首次真纳入」四重可证伪证据在 `T` 日前交叉锁定**。只要四维里只有概念蹭热度而缺乏前三维物理/财务印证，一律判为杂毛。

### 第一维：主营分产品结构校验（Product Revenue Purity & Emergence）

买方区分真龙头与贸易贴牌伪成长，第一刀切在利润表和附注的分产品结构，所有判断严格按财报 `NOTICE_DATE`（披露日）次日生效，绝不使用未披露的报告期末数据。

1. **主营前二产品集中度 HHI (`prod_hhi_top2`)**
   - 计算公式：`prod_hhi = sum((rev_i / total_rev)^2)`，前二产品合计占比 `top2_share = (rev_1 + rev_2) / total_rev`。
   - 高纯度门槛：`top2_share >= 0.65` 且与主线相关的核心产品占总营收比例 `mainline_rev_share >= 0.35`（`S3` 瓶颈主升门槛）或近两期新产品占比环比/同比净增 `>= +8 pct`（`S2` 新切入弹性门槛）。
   - 杂毛红线：主线相关产品营收占比 `< 5%` 且无拆行加速趋势，直接归入纯蹭概念。
2. **新细分产品首次拆行披露与增速拐点 (`new_product_split_flag` & `new_prod_yoy_inflect`)**
   - 当公司年报或半年报首次在「分产品营业收入」中单列新产品名称（对比过去 `4` 个半年度报告未出现该细分命名），且单期新产品毛利率 `new_prod_gm >= 25%`、收入增速 `>= +50% YoY`，记为一次**主营结构跃迁事件**（有效期持续 `120` 个交易日）。
3. **毛利率同向扩张 vs 贴牌贸易伪营收识别 (`gm_co_expansion` vs `trading_pass_through_trap`)**
   - 真技术壁垒切入的物理特征是**量利齐升**：`gross_margin` 同比提升 `>= +2.0 pct`（或位于近 5 年 `75%` 分位以上），同时 `rd_to_rev >= 4.0%` 或 `capex_to_rev` 处于扩张通道（`>= 6%`），合同负债同比 `contract_liab_yoy >= +15%`（`a_three_statements_pit_2015_2026.parquet`）。
   - **贴牌/倒卖伪营收一票否决（`trading_pass_through_trap`）**：若单季营收增速 `>= +30%`，但同期 `gross_margin < 12%` 且同比下降、`rd_to_rev < 2.0%`、经营现金流净额/净利润 `ocf_to_ni < 0.3` 且应收/存货周转明显恶化，判定为贸易拼单或低壁垒贴牌，直接从真切入池剔除。

### 第二维：互动易与公告「硬实锤 vs 软推诿」正则词典

基于 `cninfo_ir_qa_5y_pit.db`（42,196 条记录）与 `cninfo_notices_5y_pit.db`（1,026,458 条记录）文本特征，在 `<= 2024-12-31` 样本中（5,000 条抽样）实测：硬实锤命中率为 `19.9%`，软推诿命中率为 `26.6%`，两者同文重叠 `309` 条（约 `6.2%`）。同文重叠证明不能只做全局关键词计数，必须加入**句级否定词窗口**与**双向净分加权**。

1. **硬实锤加分词库（Hard Verification Lexicon）**
   - **量产交付类（权重 `+4.0`）**：`批量出货|批量供货|批量交付|量产交付|正式量产|规模化供货|大批量生产|商业化放量`
   - **定点认证类（权重 `+3.5`）**：`取得定点|获得定点|已定点|定点通知书|中标通知书|认证通过|通过认证|通过.*?验证|进入.*?供应链|大客户导入|完成送样并.*?量产|NMPA.*?获批|FDA.*?获批|CE认证|AEC-Q`
   - **产能满载与扩产类（权重 `+3.0`）**：`满产|满负荷生产|产能利用率[达到超过在]?\s*[89]\d%|供不应求|排产饱满|在手订单充足|订单饱满|项目投产|正式投产|产能爬坡`
   - **硬金额合同与验收类（权重 `+4.5`）**：`签订.*?重大合同|合同金额.*?[万亿]元|中标金额|签约金额|大客户验收|通过验收|已形成.*?(?:批量)?销售|已产生.*?(?:营业)?收入`
2. **软推诿/蹭概念扣分词库（Evasion & Fluff Penalty Lexicon）**
   - **空泛表态类（权重 `-2.5`）**：`积极关注|密切关注|持续关注|保持关注|积极跟踪|探讨合作|推进前期沟通|意向性框架协议`
   - **未成熟阶段类（权重 `-3.5`）**：`送样阶段|样品测试阶段|验证阶段|小批量试产|中试阶段|实验室阶段|尚处于研发|技术储备阶段|距离量产尚需`
   - **微小占比与撇清免责类（权重 `-4.5`）**：`尚未形成.*?(?:收入|营收|规模)|暂未形成.*?(?:收入|销售)|尚未产生利润|占(?:公司)?(?:营业)?收入比例?(?:较|极)小|占比不足\s*[123]%|对.*?(?:业绩|收入)影响较小|未直接供货|暂未直接|无直接合作|不涉及.*?业务|暂无相关业务|存在(?:较大)?不确定性`
3. **句级否定词窗口（Negation Guard Window）与时间衰减**
   - 切分中文句号/分号/换行符形成独立子句；在每个硬实锤命中位置向前 `12` 个字符窗口内检索否定词 `(未|尚未|暂未|没有|并不|不再|取消|终止|未能|难以|尚不具备|暂不)`。一旦命中否定词窗口，**该条硬实锤不仅清零，而且按 `-3.0` 计入软推诿扣分**（彻底拦截「尚未通过大客户认证」「暂未实现批量出货」等假阳性陷阱）。
   - 时间衰减：互动易/调研文本按半衰期 `half_life_days = 30` 个交易日做指数衰减（`exp(-ln(2) * age / 30)`）；重大合同、定点及扩产公告（`cninfo_notices_5y_pit.db`）按半衰期 `half_life_days = 60` 个交易日衰减。

### 第三维：20.4 万条东财研报首次覆盖与跨券商共振（严格执行 D8）

*注：Wave 0 正在推进 20.4 万条东财研报全库入库（接口 `em_research_reports_pit`）；在全库入库前，同步采用 `cninfo_ir_qa_5y_pit.db` 头部买方/券商调研机构家数（`RE_TOP_BROK` + `inst_n`）与 `cninfo_notices_5y_pit.db` (`ann_type='调研活动'`) 构成严格 PIT 等价代理。*

1. **首次覆盖突变条件（Coverage Inflection）**
   - 冷启动底噪：过去 `180` 天 `[T-180, T-31]` 内覆盖研报数 `<= 1` 篇（或头部券商联合调研 `<= 1` 次）。
   - 突变点火：近 `30` 个交易日 `[T-30, T-1]` 内新增不同券商覆盖数 `>= 3` 家（`distinct_broker_cnt_30d >= 3`），且首次出现「深度」「首次覆盖」「拐点」「放量」「切入」标题字眼。
2. **跨券商标题主题词迁移率（Theme Migration Rate）**
   - 将每篇研报标题映射至主线核心词典（如算力/光模块/液冷/PCB/人形机器人/半导体设备/固态电池/创新药 BD），计算近 `30` 天标题包含新主线关键词的研报占比减去过去 `180` 天基线占比：`theme_migration_delta >= 0.50`。当原先被归类为传统制造/消费电子的标的，其研报标题在 `30` 天内出现 `>= 50%` 的主线迁移率时，往往对应供应链二次重估的黄金起爆点。
3. **买方禁区（D8 铁律）**
   - 读取研报文本时，正则脚本强制剔除任何含 `目标价|合理价值|合理估值区间|目标市值|买入评级|增持评级|强烈推荐` 的数值提取，仅抽取**订单上修、客户导入、排产变化、产能瓶颈、单机价值量**五类物理与经营变量。

### 第四维：10 年概念真实首次纳入日防伪法则（True First Concept Inclusion）

在 A 股轮动中，行情软件每天新增的概念映射极其混乱，必须以每日盘后增量截面（本地已验证 `kpl_plates_2018_2026_merged.jsonl` / `kpl_plates_5y_2021_2026_complete.jsonl` 及 Wave 0 10 年概念首次纳入库）做严格 PIT 首次触发日识别，严禁使用任意静态汇总概念表做历史回填。

1. **真新切入首波红利识别（True New Entry）**
   - 当某标的在 `T-1` 日首次进入主线细分板块/概念池（此前 `250` 个交易日从未出现），在纳入窗口 `[T, T+15]` 内若同时满足：
     - **量能确认**：过去 5 日相对 20 日均量比 `amt_ratio_20d >= 1.80`；
     - **资金质量确认**：`lhb_stockday_5y_pit` 出现机构席位净买入（`lhb_inst_net_yi > 0` 且散户席位拉萨占比 `lhb_lhasa_share < 0.35`）；
     - **文本实锤确认**：过去 `45` 天内互动易/公告硬实锤净分 `> 0`。
   - 满足上述三项者，认定为「真新切入首波红利」，允许进入 `S2` 或 `S3` 观察交易池。
2. **概念集邮杂毛与一日游惯犯过滤（Concept Collector & One-Day-Trip Veto）**
   - **概念集邮否决**：在 `T-1` 日时点统计个股当前挂牌活跃热门概念总数 `active_concept_cnt > 18`（东拉西扯蹭热点），且主营前二产品与该新纳入概念无交集，直接扣除 `-25` 分或一票否决。
   - **冲高回落一日游惯犯过滤**：回溯个股过去 `N` 次（`>= 2` 次）新纳入热门概念后 `[T+1, T+5]` 的超额收益，若历史新纳入后 5 日胜率 `< 35%` 或「首日大涨 `>= +5%` 但次日至第五日累跌 `<= -4%`」的冲高回落比例 `>= 70%`，标记为 `concept_collector_fade_trap`，禁止 `S2/S3` 买入。

### 第五部分：综合供应链真伪评分（0 至 100 分）与 S2 / S3 分流规则

总分公式：`Authenticity_Score = clip(W1_Product + W2_IR_Notice + W3_Broker_Survey + W4_Concept_Tape - Penalty_Veto, 0, 100)`

| 维度 | 满分 | 核心打分项（严格 PIT `T-1` 已知） | S3 最低分要求 |
|---|---|---|---|
| **W1 主营分产品纯度** | `30` | `top2_share >= 0.65` (+10)；`new_product_split_flag` 或高增速拐点 (+10)；毛利扩张且非贸易贴牌 (+10) | `>= 18` |
| **W2 互动易/公告实锤** | `30` | 经过否定词窗口与时间衰减后的硬实锤净分映射到 `[0, 30]`；重大合同/满产/大客户定点占主导 | `>= 16` |
| **W3 券商覆盖/调研共振** | `20` | 30 天跨券商首次覆盖/调研 `>= 3` 家 (+12)；标题主线主题词迁移率 `>= 0.50` (+8) | `>= 10` |
| **W4 概念首纳与筹码质量** | `20` | 首次纳入窗口放量 (`amt_ratio_20d >= 1.8`) (+8)；龙虎榜机构净买且非拉萨主导 (+7)；概念数 `<= 12` 专注度 (+5) | `>= 8` |
| **一票否决与硬扣分** | 负项 | 软推诿净负分 (`-15`)；贴牌贸易伪营收 (`-30`)；概念集邮 `> 18` 且一日游惯犯 (`-25`)；监管问询/立案/减持毒药 (`-40`) | 触发毒药直接归零 |

**Strategy 2 vs Strategy 3 分流决策矩阵**：
- **入池 `S3_MainTrendLeader`（主升趋势龙头，持仓 2 至 4 个月）**：`Authenticity_Score >= 72`，且同时满足 `W1 >= 18`（有真业绩与毛利率瓶颈支撑）、`W2 >= 16`（硬实锤落地）、当前 `float_mv_yi >= 60`（具备机构容纳度）且 `peTTM_pit > 0` 或订单放量明确。
- **入池 `S2_SubBetaRotation`（细分主线轮动，持仓 10 至 25 个交易日）**：`52 <= Authenticity_Score < 72`，或者 `Authenticity_Score >= 72` 但属于「刚首次纳入概念 `[T+0, T+15]` + 券商刚首次覆盖 `<= 30d`」的二阶新面孔（先吃 S2 约 1 个月边际弹性重估红利，若后续季报验证 `W1` 达标再自然接力升级为 S3）。
- **彻底剔除（Reject）**：`Authenticity_Score < 52` 或触发任一票否决项，一律视为蹭概念杂毛，禁止交易。

---

## Part II：科技暴跌期（如 7 月回撤）资金切向「医药 > 消费」防守轮动的第一性原理与经验检验

### 1. 买方资金行为的第一性原理（为什么切医药而不是消费/白酒？）

1. **公募成长基金的契约与风格漂移硬约束**：当 AI/TMT 高拥挤交易踩踏暴跌时，全市场主力主动成长基金经理面临双重压力：一是基金契约与风格基准限制其大规模买入高股息煤炭/银行/公用事业（会被机构投资者与销售渠道贴上「风格漂移」标签，甚至触发后续申赎冲击）；二是相对排名赛制下，成长组基金不能空仓死扛，必须在泛成长与新兴产业内部寻找「景气独立、赔率未透支」的避风港。医药（尤其创新药、CXO、高值器械）在风格归因上仍属科技成长/专精特新大类，**合规切仓阻力远低于切红利**。
2. **独立临床与出海 BD 催化不依赖国内 CPI**：消费与白酒是典型的国内总需求与 CPI/商务宴请顺周期资产，批价与渠道库存高度绑定宏观通缩预期；而创新药的 **FDA/NMPA 临床三期读出、海外 Big Pharma BD 授权首付款、核心大单品医保谈判放量**，其定价锚是全球临床未满足需求与研发管线折现，与国内 PPI/CPI 弱复苏几乎零相关。
3. **筹码出清与机构低配容错率**：经过长期集采出清与估值压缩后，医药在公募重仓股中的配置比例往往处于历史低位；科技高拥挤板块哪怕流出 `5%` 的调仓资金，注入低配的医药细分板块就能形成显著的边际买入冲击，容错率远高于仍在消化库存与价格倒挂的传统消费。

### 2. Train 样本（`<= 2024-12-31`）实证检验：必须讲真话的条件规律

我们对 `daily_market_panel_2000_20261125.parquet`、`macro_pain_daily_2005_20261125.parquet` 与 `breadth_daily_2005_20261125.parquet` 在 `<= 2024-12-31` 物理截断集上做了全量日频回测，**结果清楚揭示：「医药 > 消费」只在特定时间窗口与宏观状态下成立，绝不可无脑追跌切换**。

| 实证窗口（Train `<= 2024-12-31`） | 样本数 | `pharma` 表现 | `baijiu` 表现 | `cons_opt` 表现 | `csi_div` 表现 | `tmt_info` 表现 | 医药胜率 (`P(ph>bj)` / `P(ph>co)` / `P(ph>tmt)`) | 核心量化结论 |
|---|---|---|---|---|---|---|---|---|
| **早期高拥挤破位**：`tmt_prior60 > +5%` & `tmt_prior10 < -5%` (2019–2024, Fwd 10d) | `48` | **`+0.57%`** | `-0.56%` | `-0.51%` | `+0.48%` | `-0.65%` | `64.6%` / `60.4%` / `58.3%` | **黄金切换窗**：科技刚从高位破位，医药未来 10 天正收益且全面跑赢白酒与可选消费 |
| **早期高拥挤破位全样本**：`tmt_p60>5% & p10<-4% & <MA20` (Fwd 10d) | `74` | `-0.08%` | `-0.11%` | `-0.74%` | `+0.66%` | `-0.94%` | `55.4%` / `55.4%` / `62.2%` | 医药跑赢 TMT 胜率达 `62.2%`，防守属性有效 |
| **创业板深跌后修复**：`chinext_prior20 < -8%` (2015–2024, Fwd 20d) | `245` | **`+1.47%`** | `+0.97%` | `-0.37%` | `+0.25%` | `+1.44%` | `40.8%` / `58.8%` / `51.0%` | 医药显著跑赢可选消费 (`58.8%`) |
| **2024 年 7 月典型回撤** (`2024-06-20` 至 `2024-07-31`) | 区间 | **`-2.20%`** | `-9.99%` | `-4.11%` | `-5.66%` | `-1.45%` | 医药完胜消费 `>+1.9%` 至 `+7.8%` | 低 CPI 通缩预期下，消费/白酒同步杀跌，医药独立抗跌 |
| **2021 年 7 至 8 月回撤** (`2021-07-01` 至 `2021-08-20`) | 区间 | `-20.12%` | `-25.45%` | `-5.28%` | `-2.10%` | `-1.19%` | 医药小胜白酒 `+5.33%` | 高估值成长共杀期，纯红利最抗跌 |
| **反例警示 1（2023 年 7 月政治局刺激）** (`2023-06-21` 至 `2023-07-31`) | 区间 | `+1.52%` | **`+9.22%`** | `+4.80%` | `+4.72%` | `-4.60%` | 白酒完胜医药 | 遇到强政策宏观刺激+医药反腐黑天鹅，消费弹性反杀医药 |
| **反例警示 2（2023–2024 AI 期深跌后追空）**：`tmt_prior20 < -8%` (Fwd 20d) | `60` | `+0.33%` | `+2.09%` | `+4.32%` | `+1.73%` | **`+4.52%`** | `33.3%` / `20.0%` / **`26.7%`** | **最致命错误**：等 TMT 已跌超 `-8%` 再切医药，恰逢科技报复反弹，医药胜率暴跌至 `26.7%` |
| **反例警示 3（末期过度切换出清）**：`tmt_p20 < -8%` 且 `ph_p20 - tmt_p20 > +4%` (Fwd 20d) | `159` | `-0.31%` | `+0.44%` | `+0.86%` | `-0.36%` | **`+1.47%`** | `40.9%` / `35.8%` / `34.0%` | 防守 trade 已兑现完毕，必须触发**反向切回科技**信号 |

**从实证中提炼出的三条铁律**：
1. **切入必须趁早**：只在科技前期高拥挤（`tmt_prior60 > +5%`、成交额占比高分位）且**刚刚跌破短趋势**（`tmt_prior10 < -4%`、跌破 `MA20`）时触发切换，绝不在 `tmt_prior20 < -8%` 已经跌透后才追着切医药。
2. **必须做宏观/政策门控**：当出现政治局/稳增长强消费刺激信号、或 `cn_cpi_yoy` 与 `retail_sales_yoy` 抬头且出现医药行业整顿/集采超预期负向公告时，自动分流或切换至 `S1B`（消费/红利），避免重演 2023 年 7 月反杀。
3. **医药内部必须再过滤 + 设硬退出门**：切进医药不是买全指躺平，而是优先买有 `S2/S3` 硬实锤（BD 出海/三期临床/业绩预增）的细分；一旦出现 `tmt_prior20 < -8%` 且 `pharma_prior20 - tmt_prior20 > +4%`，无条件解除防守状态，切回科技进攻。

### 3. 严格 PIT 防守切换状态机

```
[S0_TECH_ATTACK: 科技主攻]
   │ 触发条件 (全部满足, T-1 收盘已知):
   │   DEF_01 (TMT/创业板成交额或60日涨幅拥挤) AND DEF_03 (5d/10d破位 < -4% 且跌破 MA20)
   │   AND DEF_05 (科技龙头跌破 MA20 比例抬升 / 连板高度坍塌)
   ▼
   ├──若 DEF_23/24 触发「强内需政策刺激 + 消费资金净流入斜率反超」──▶ [S1B_MACRO_CONS_DIV: 消费/红利轮动]
   │
   ▼ 否则 (常态低CPI + 医药机构低配 + 医药相对资金/调研转向 > 0)
[S1_DEFENSE_PHARMA: 医药进攻性防守 (10-15交易日窗口)]
   │ 仅选医药内部 Part I 评分 >= 52 且具出海/临床/预增催化标的
   │
   ├──若全市场流动性崩塌 (DEF_07 全A跌破MA20 > 75% & 红利超额飙升) ──▶ [S2_DIV_CASH_FLOOR: 降仓+红利避险]
   │
   ▼ 解除与切回进攻条件 (满足任二, T-1 收盘确认):
     DEF_25 (TMT 20日深跌 <= -8% 且医药相对超额 >= +4% 见顶)
     DEF_27 (TMT 成交额占比回落至 250日低位 < 0.35 筹码出清)
     DEF_28 (科技核心龙头重新站上 MA20 且电报/互动易催化斜率转正)
     DEF_29 (医药高标炸板率抬升 / 5日相对 TMT 动量转负)
   ▼
[S3_ROTATE_BACK_TECH: 重回 S2/S3 科技主线]
```

### 4. 30 个可直接编码的严格 PIT 切换因子（`DEF_01` 至 `DEF_30`）

*说明：所有因子严格在 `T-1` 日收盘及 `T 09:20` 前已披露数据计算，下表列明精确公式、方向与本地字段映射（完整机器解析结构见同目录 `chain_product_concept_rules.json`）。*

#### 模块 A：科技拥挤度与早期破位触发器（`DEF_01` 至 `DEF_08`）
1. **`DEF_01_tmt_prior60_crowd`**：`tmt_info_close[T-1] / tmt_info_close[T-61] - 1`（正向，阈值 `> +0.05`；确认科技前期处于高涨幅拥挤区）。
2. **`DEF_02_tmt_turnover_share_pct`**：TMT 行业当日成交额占全 A `total_amount_stk_yi` 之比在过去 `250` 日分位（正向，阈值 `>= 0.80`；资金拥挤见顶警戒）。
3. **`DEF_03_tmt_early_break_10d`**：`tmt_info_close[T-1] / tmt_info_close[T-11] - 1`（负向，阈值 `< -0.04`；早期破位点火，防止等 `-12%` 滞后追空）。
4. **`DEF_04_tmt_ma20_break_flag`**：`1` if `tmt_info_close[T-1] < mean(tmt_info_close[T-20:T])` else `0`，叠加偏离度 `(close - MA20) / MA20`（负向，跌破生命线）。
5. **`DEF_05_chinext_semi_resonance_drop`**：`0.5 * ret_chinext_5d[T-1] + 0.5 * ret_semi_etf_5d[T-1]`（负向，阈值 `< -0.035`；创业板与半导体共振下杀确认）。
6. **`DEF_06_tech_leader_broken_zt`**：TMT/AI 涨停板炸板率 `broken_rate` 与最高连板高度 `max_zt_streak` 近 5 日斜率（正向炸板/负向连板；微观赚钱效应退潮）。
7. **`DEF_07_tech_margin_crowding_rev`**：科技板块融资余额占流通市值比（`a_margin_pit_2015_2026.parquet`）近 5 日净偿还斜率（负向；高杠杆资金踩踏减仓）。
8. **`DEF_08_mkt_breadth_shock`**：全市场站上 `MA20` 比例 `pct_above_ma20`（`breadth_daily`）近 5 日变化与 `amount_pct_250d` 剪刀差（缩量破位确认风险偏好收缩）。

#### 模块 B：医药 vs 消费相对资金迁徙比（`DEF_09` 至 `DEF_16`）
9. **`DEF_09_pharma_vs_cons_5d_amt_shift`**：（医药 SW1 5 日成交额占比变动）减去（食品饮料+家用电器 5 日成交额占比变动）（正向；资金率先流向医药）。
10. **`DEF_10_pharma_vs_baijiu_rel_str_5d`**：`ret_pharma_5d[T-1] - ret_baijiu_5d[T-1]`（正向；近一周医药抗跌/领涨度直接击败白酒）。
11. **`DEF_11_pharma_vs_consopt_rel_str_10d`**：`ret_pharma_10d[T-1] - ret_cons_opt_10d[T-1]`（正向；对比可选消费的 10 日相对超额）。
12. **`DEF_12_pharma_vs_tmt_5d_spread`**：`ret_pharma_5d[T-1] - ret_tmt_info_5d[T-1]`（正向，但在 `> +0.06` 时递减警惕透支；衡量早期资金跷跷板效应）。
13. **`DEF_13_pharma_fund_underweight_pct`**：基于 `a_fund_holdings_pit_2015_2026.parquet` (`pit_avail_date < T`) 计算医药板块公募持仓市值占比的 5 年历史分位（负向；越低配则接盘空间越大、抛压越轻）。
14. **`DEF_14_pharma_vs_cons_fund_qoq_diff`**：公募季报医药环比加仓家数占比减去白酒/消费加仓占比（正向；机构边际调仓方向）。
15. **`DEF_15_pharma_margin_inflow_spread`**：`a_margin_pit` 中医药板块 5 日融资净买入占成交额比减去 TMT 对应值（正向；两融活跃资金切仓方向）。
16. **`DEF_16_pharma_lhb_inst_density`**：`lhb_stockday_5y_pit` 中医药股近 10 日机构净买入上榜次数占全市场机构上榜次数的比例（正向；真机构席位率先试盘医药）。

#### 模块 C：医药催化密度与宏观 CPI/政策反杀门控（`DEF_17` 至 `DEF_24`）
17. **`DEF_17_pharma_preannounce_pos_ratio`**：`a_earnings_preannounce_pit` (`NOTICE_DATE < T`) 过去 30 天医药板块预增/略增/扭亏公告占比减去消费板块占比（正向；财报窗口基本面兑现）。
18. **`DEF_18_pharma_nmpa_bd_notice_density`**：`cninfo_notices_5y_pit.db` 近 20 日医药股命中 `获批|临床试验|注册批件|BD|授权|中标` 公告密度（正向；独立行业催化活跃度）。
19. **`DEF_19_pharma_ir_survey_accel`**：`cninfo_ir_qa_5y_pit.db` 近 15 日医药公司机构调研家数同比/环比增速（正向；卖方/买方研究员切向医药）。
20. **`DEF_20_pharma_flash_bd_sentiment`**：`flash_news_5y_pit.db` 近 10 日医药创新药/出海/BD 正向电报词频减去集采/医保降价/反腐负向词频（正向；避免 2023-07 医药反腐类政策黑天鹅）。
21. **`DEF_21_pharma_antipolicy_veto`**：医药行业监管/反腐/集采降价负向电报+公告 5 日脉冲 Z-score（负向熔断器；超 `+2.5` 标准差立即否决切医药）。
22. **`DEF_22_macro_cpi_ppi_regime`**：`macro_pain_daily` 最新已公布 `cn_cpi_yoy` 与 `cn_ppi_minus_cpi`（负向利好医药相对消费；`CPI < 1.2%` 且弱内需时白酒受压，医药独立逻辑更优）。
23. **`DEF_23_macro_stimulus_cons_override`**：`master_events_v2` / `flash_news` 近 10 日出现「扩大内需|促进消费|政治局稳增长|家电汽车补贴|降准降息超预期」脉冲强度（正向转向 `S1B` 消费；防 2023-07 消费反弹反杀）。
24. **`DEF_24_csi_div_panic_floor_spread`**：`ret_csi_div_10d[T-1] - ret_pharma_10d[T-1]` 与全市场跌破 MA20 比例交互（当红利跑赢医药 `> +4%` 且 `pct_above_ma20 < 0.25` 时进入 `S2` 现金/红利保护，降低医药进攻仓位）。

#### 模块 D：防守退潮与切回科技主线的反向解除信号（`DEF_25` 至 `DEF_30`）
25. **`DEF_25_tmt_oversold_20d_exhaust`**：`tmt_info_close[T-1] / tmt_info_close[T-21] - 1 <= -0.08`（实证显示 `R3` 此区间后 TMT 20 日平均反弹 `+1.47%` 至 `+4.52%`；触发防守解除准备）。
26. **`DEF_26_pharma_excess_over_tmt_peak`**：`ret_pharma_20d[T-1] - ret_tmt_info_20d[T-1] >= +0.04`（结合 `DEF_25` 实证 `P(ph>tmt)` 降至 `34.0%`，证明避险交易拥挤兑现）。
27. **`DEF_27_tmt_turnover_reset_pct`**：TMT 成交额占比从高位回落且处于过去 60 日 `30%` 分位以下（负向，换手出清完毕，抛压枯竭）。
28. **`DEF_28_tmt_leader_reclaim_ma20`**：TMT 成交额前 20 龙头股重新站上 `MA20` 比例近 5 日净增 `>= +20 pct`（科技趋势修复确认，正式切换回 `S2/S3`）。
29. **`DEF_29_pharma_leader_distrib_flag`**：医药板块涨停炸板率近 5 日飙升 `>= 0.35` 或医药板块减持公告（`cninfo_notices` `减持`）与高位股长上影显著放量（防守载体见顶）。
30. **`DEF_30_tech_catalyst_reignite_pulse`**：`flash_news_5y_pit.db` 与 `cninfo_ir_qa_5y_pit.db` 近 5 日 AI/算力/半导体/机器人正面催化与机构调研计数斜率重回正区间（科技新叙事或业绩窗口重启）。

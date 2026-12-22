# 美股持仓 thesis 关键词表（供 broadcast.py 实时读取）

维护者：us session · 最后更新 2026-12-22（对齐现役 11 只美股持仓 + 赛道瓶颈变量）
**用途**：命中任一关键词 → 直接投递到 us inbox，**不走 ticker 匹配，不受 REQUIRE_CTX 约束**。
**判据**：方向未知使一条情报更该投递，不是更该丢。
**维护规则**：清仓或 thesis 变化时同一轮同步改此表；`关键词` 栏**只放精准词与英文逗号**，不放加粗、括号、裸短 ticker 或通用英文词（`dataskretch/broadcast.py` 已对持仓裸 ticker 启大小写敏感匹配，且对 `<=2` 字母与 `_AMBIGUOUS_WORD_TICKERS` 强制要求 `$`/交易所前缀或公司上下文，防 `NET`/`U` 类假阳性）。

| ticker | 权重 | 关键词 | why（落在哪条证伪变量或供给瓶颈上） |
|---|---|---|---|
| NTRA | 48.4% | Signatera, Signatera Genome, MolDX, PAMA, CLFS, RESULTS Act, NCCN guideline, 液体活检, minimal residual disease, Tempus AI, Guardant Reveal, Oncodetect, NeoGenomics | 核心壁垒是 Signatera MRD 临床数据飞轮与医保报销；证伪盯检测量或 ASP 减速、2027-04-01 PAMA 降价节点、以及 TEM/ABT/GH 头对头竞争 |
| IAG | 32.0% | IAMGOLD, Cote Gold, Essakane, Westwood, 布基纳法索, Burkina Faso, Franco-Nevada, 金矿AISC, 全维持成本, gold miner AISC, bullion rally | 高弹性金矿核心看 Cote Gold 放量降本与回购权利金；证伪盯西非 Essakane 停产或政局征收风险及 AISC 失控上行 |
| TEM | 15.0% | Tempus AI, Tempus Labs, Personalis, NeXT Personal, Pathos, 肿瘤多模态数据, 肿瘤测序 | AI 肿瘤测序与多模态医疗数据平台；证伪盯第三方非关联方 Data 现金收入增速、GAAP 营业利润率、MRD 放量与 2027-04-01 PAMA 节点 |
| GH | 14.8% | Guardant Health, Guardant Shield, Shield CRC, Reveal Ultra, Medicare ADLT, TwinStrand, 多癌早筛, 结直肠癌血检, GRAIL Galleri | 液体活检早筛与监控双驱动；证伪盯 Shield 量价或 COGS 停滞、年度烧钱超 3.5 亿美元、及与 NTRA 共享的 CMS/PAMA 医保政策冲击 |
| LLY | 13.7% | Eli Lilly, tirzepatide, Zepbound, Mounjaro, retatrutide, orforglipron, Foundayo, Novo Nordisk, 诺和诺德, Glemway, Wegovy, Medicare IPAY, 减重药降价 | GLP-1 专利与建厂壁垒；证伪盯 2027-01-01 NVO 降价锚点、Glemway 低价自费分流、口服减重药蚕食针剂高毛利与 retatrutide 申报进度 |
| NVDA | 11.9% | Vera Rubin, Blackwell, NVLink, CoWoS, Fleet Intelligence, 芯片安全法案, Chip Security Act, 算力只租不卖, Megaspeed, BIS实体清单, GPU rental, B200租金, Hyperscaler CapEx | AI 算力垄断看机柜全栈与封装锁定；证伪盯北美四云 CapEx 下修、出口管制与芯片追踪立法、租芯会计/DSO 超 68 天与 GAAP 毛利率破 70% |
| U | 9.1% | Unity Vector, Unity Software, AppLovin, AXON, 移动广告ROAS, Silver Lake减持, Unity引擎 | AI 广告引擎反转与运行时数据飞轮；证伪盯 Vector 广告环比放缓、在 ROAS 竞争中被 AppLovin 拉开差距及大股东/高管持续减持 |
| LRCX | 8.9% | Lam Research, 泛林集团, WFE, 晶圆厂设备, 384层NAND, HBM扩产, MATCH Act, MATCH法案, 半导体设备出口管制, Tokyo Electron, Applied Materials, 关键矿产反制 | 前道刻蚀与薄膜沉积看 2027 WFE 周期与 HBM/GAA 强度；证伪盯对华出口管制升级冲击 35% 中国区收入且非华区订单无法补足 |
| NET | 4.9% | Cloudflare, Workers AI, Anycast, 后量子加密, post-quantum cryptography, Zero Trust, AI Gateway, AI网安, 智能路由控本 | 全球边缘网络与 AI 零信任安全载体；证伪盯大客户净留存率 NRR 恶化、86 亿美元 AI 大单 23 亿美元前置 CapEx 兑现节奏 |
| MSFT | 4.4% | Azure毛利率, Microsoft Cloud margin, Maia 300, OpenAI融资, OpenAI信贷, OpenAI算力转向, 欧盟DMA守门人, Copilot企业渗透, Azure增速 | 企业云与智能体分发入口；证伪盯微软云毛利率跌破 60%、为补 FY28 FCF 转负再发超 250 亿美元新债、OpenAI 履约与算力外迁 |
| SPCX | 3.5% | SpaceX, Starship, 星舰试飞, Starlink, 太空算力, 商业航天发射, 可复用火箭, direct-to-cell, orbital data center | 商业航天与太空算力稀缺敞口；证伪盯星舰双回收与商业化运力受阻、卫星互联网或解禁筹码冲击 |

## 跨持仓的宏观变量与赛道跷跷板锚点（命中即投递，不归属单只）

| 关键词 | why |
|---|---|
| 核心PCE, Core PCE, 核心CPI, Core CPI, FOMC加息, rate hike, 美联储加息, 凯文沃什, Kevin Warsh, John Williams, 日本央行加息, BOJ hike | 直接定价 10 年美债 5% 关口，同时决定金矿 IAG 与高久期生物医药/AI 估值锚 |
| 霍尔木兹, Hormuz, 油轮遇袭, 胡塞打击沙特, 布伦特原油突破, 关税听证会, 工业产能过剩关税, 釜山协议, Busan Agreement | 能源通胀冲击与中美芯片/稀土脆弱平衡的核心触发词，联动 IAG、NVDA 与 LRCX |
| AI信用收紧, AI信贷利差, CoreWeave CDS, Oracle CDS, 数据中心融资, Texas电费法案, PJM并网, 电力瓶颈 | 监控 AI 生态高杠杆信用压力与美国本土电网交付时间差，决定算力链与垂直整合大厂的风格分化 |

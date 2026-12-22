#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 Asymmetric Blueprint: 7 Books / 26 L1 / 106 Pools (86 Frontier Fine + 20 Mature >=25B Giants)."""
from __future__ import annotations

BOOKS_V2 = [
    {"book_id": "B01", "title": "01 AI算力与半导体", "bench_etf": "SMH", "priority": 1},
    {"book_id": "B02", "title": "02 数据中心电力、商业航天与高端工业", "bench_etf": "XLI", "priority": 2},
    {"book_id": "B03", "title": "03 创新药、精准诊断与医疗器械", "bench_etf": "XLV", "priority": 3},
    {"book_id": "B04", "title": "04 云平台、AI软件与网络安全", "bench_etf": "IGV", "priority": 4},
    {"book_id": "B05", "title": "05 贵金属、能源与战略资源", "bench_etf": "XLE", "priority": 5},
    {"book_id": "B06", "title": "06 全球品牌消费、零售与出行平台", "bench_etf": "XLY", "priority": 6},
    {"book_id": "B07", "title": "07 金融基建、支付清算与另类资管", "bench_etf": "XLF", "priority": 7},
]

# (pool_id, book_id, l1_id, l1_name, pool_name, pool_type, pool_tier, bench_etf)
# pool_type: "oligopoly" | "ecosystem"
# pool_tier: "FRONTIER_FINE" (1B+ & 0.3B-1B liquid pure-plays) | "MATURE_25B" (strictly >=25B giants in Feishu; 5B-25B in local monitor)
POOLS_V2 = [
    # === B01 AI算力与半导体 (22 pools: 21 Frontier Fine + 1 Mature) ===
    ("B01_L1A_GPU", "B01", "B01_L1A", "AI加速芯片与算力系统", "通用GPU与全栈计算系统", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1A_ASIC", "B01", "B01_L1A", "AI加速芯片与算力系统", "定制ASIC主控芯片", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1A_INTER", "B01", "B01_L1A", "AI加速芯片与算力系统", "高速互连Retimer与SerDes芯片", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1A_ODM", "B01", "B01_L1A", "AI加速芯片与算力系统", "AI服务器ODM整机与机柜制造", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1A_SWCH", "B01", "B01_L1A", "AI加速芯片与算力系统", "高速以太网交换机与企业网络", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_FND", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "先进晶圆代工与CoWoS封装", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_EUV", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "EUV光刻机与掩模检测", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_ETCH", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "前道刻蚀薄膜沉积与清洗设备", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_METR", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "前道良率量测与缺陷检测设备", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_APKG", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "先进封装混合键合与减薄划片设备", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_ATE", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "芯片ATE测试与晶圆老化设备", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1B_MATL", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备材料", "光刻胶特种材料与ABF载板", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1C_HBM", "B01", "B01_L1C", "存储芯片与光铜高速互连", "HBM与DRAM核心存储", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1C_NAND", "B01", "B01_L1C", "存储芯片与光铜高速互连", "NAND闪存与企业级SSD/HDD存储", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1C_OPT", "B01", "B01_L1C", "存储芯片与光铜高速互连", "高速光模块、激光芯片与光DSP", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1C_CPO", "B01", "B01_L1C", "存储芯片与光铜高速互连", "硅光、CPO光引擎与磷化铟衬底前沿", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1C_COPP", "B01", "B01_L1C", "存储芯片与光铜高速互连", "高速铜缆连接器与光纤传输设备", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1D_PWR", "B01", "B01_L1D", "模拟功率、EDA与前沿计算", "AI 48V电源管理与第三代半导体GaN/SiC", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1D_ANA", "B01", "B01_L1D", "模拟功率、EDA与前沿计算", "工业与汽车通用模拟芯片", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1D_RF", "B01", "B01_L1D", "模拟功率、EDA与前沿计算", "射频前端、通信基带与时钟芯片", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1D_EDA", "B01", "B01_L1D", "模拟功率、EDA与前沿计算", "半导体EDA软件与核心IP核", "oligopoly", "FRONTIER_FINE", "SMH"),
    ("B01_L1D_QTM", "B01", "B01_L1D", "模拟功率、EDA与前沿计算", "量子计算与后量子加密硬件", "ecosystem", "FRONTIER_FINE", "SMH"),
    ("B01_L1D_CE", "B01", "B01_L1D", "模拟功率、EDA与前沿计算", "消费电子终端与元器件巨头对照(25B+)", "ecosystem", "MATURE_25B", "QQQ"),

    # === B02 数据中心电力、商业航天与高端工业 (24 pools: 21 Frontier Fine + 3 Mature) ===
    ("B02_L1A_TURB", "B02", "B02_L1A", "数据中心发电、核电与储能", "燃气轮机与重型发电设备", "oligopoly", "FRONTIER_FINE", "XLI"),
    ("B02_L1A_BTM", "B02", "B02_L1A", "数据中心发电、核电与储能", "表后燃气往复机与数据中心备用发电", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1A_FC", "B02", "B02_L1A", "数据中心发电、核电与储能", "固体氧化物燃料电池SOFC与氢能供电", "oligopoly", "FRONTIER_FINE", "XLI"),
    ("B02_L1A_NUC_IPP", "B02", "B02_L1A", "数据中心发电、核电与储能", "市场化核电大电厂与数据中心直供IPP", "oligopoly", "FRONTIER_FINE", "XLU"),
    ("B02_L1A_SMR", "B02", "B02_L1A", "数据中心发电、核电与储能", "SMR小型与微型核反应堆", "oligopoly", "FRONTIER_FINE", "XLU"),
    ("B02_L1A_URAN", "B02", "B02_L1A", "数据中心发电、核电与储能", "铀矿开采与HALEU浓缩核燃料", "ecosystem", "FRONTIER_FINE", "XLU"),
    ("B02_L1A_NUC_EQ", "B02", "B02_L1A", "数据中心发电、核电与储能", "核电特种堆内设备与辐射安全监测", "oligopoly", "FRONTIER_FINE", "XLI"),
    ("B02_L1A_BESS", "B02", "B02_L1A", "数据中心发电、核电与储能", "大型电网储能、锌电池与固态电池", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1A_SOLR", "B02", "B02_L1A", "数据中心发电、核电与储能", "光伏组件、跟踪支架与逆变器", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1B_GRID", "B02", "B02_L1B", "配电、液冷、机房REITs与机电总包", "中高压开关柜、变压器与北美配电", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1B_COOL", "B02", "B02_L1B", "配电、液冷、机房REITs与机电总包", "数据中心液冷、暖通与机房热管理", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1B_DCR", "B02", "B02_L1B", "配电、液冷、机房REITs与机电总包", "AI数据中心REITs与托管机房物业", "oligopoly", "FRONTIER_FINE", "XLI"),
    ("B02_L1B_EPC", "B02", "B02_L1B", "配电、液冷、机房REITs与机电总包", "电网、燃气电站与机房机电总包EPC", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1C_RCKT", "B02", "B02_L1C", "商业航天、低空与防务科技", "商业火箭发射与月球轨道基建", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1C_SAT", "B02", "B02_L1C", "商业航天、低空与防务科技", "低轨卫星通信与对地遥感星座", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1C_DRN", "B02", "B02_L1C", "商业航天、低空与防务科技", "军用无人机、反无人机与防务科技", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1C_EVTL", "B02", "B02_L1C", "商业航天、低空与防务科技", "eVTOL电动垂直起降与低空出行", "oligopoly", "FRONTIER_FINE", "XLI"),
    ("B02_L1C_AERO", "B02", "B02_L1C", "商业航天、低空与防务科技", "航空发动机与垄断航材后市场", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1C_DEF", "B02", "B02_L1C", "商业航天、低空与防务科技", "传统国防军工总装巨头(25B+)", "ecosystem", "MATURE_25B", "XLI"),
    ("B02_L1D_ROBO", "B02", "B02_L1D", "机器人、自动驾驶与工业自动化", "人形、仓储物流与手术/服务机器人", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1D_AV", "B02", "B02_L1D", "机器人、自动驾驶与工业自动化", "自动驾驶系统与激光雷达传感器", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1D_AUTO", "B02", "B02_L1D", "机器人、自动驾驶与工业自动化", "工业自动化、机器视觉与精密流体控制", "ecosystem", "FRONTIER_FINE", "XLI"),
    ("B02_L1E_UTIL", "B02", "B02_L1E", "传统电力、建材与物流巨头对照(25B+)", "传统受监管电力与水务公用巨头(25B+)", "ecosystem", "MATURE_25B", "XLU"),
    ("B02_L1E_MACH", "B02", "B02_L1E", "传统电力、建材与物流巨头对照(25B+)", "工程农机、设备租赁与工业分销巨头(25B+)", "ecosystem", "MATURE_25B", "XLI"),
    ("B02_L1E_MAT_ENV", "B02", "B02_L1E", "传统电力、建材与物流巨头对照(25B+)", "北美固废环保、建筑骨料与钢铁巨头(25B+)", "ecosystem", "MATURE_25B", "XLI"),
    ("B02_L1E_TRAN", "B02", "B02_L1E", "传统电力、建材与物流巨头对照(25B+)", "北美铁路、快递与航运物流巨头(25B+)", "ecosystem", "MATURE_25B", "XLI"),

    # === B03 创新药、精准诊断与医疗器械 (22 pools: 20 Frontier Fine + 2 Mature) ===
    ("B03_L1A_GLP1", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "GLP1代谢减重双雄与二代管线", "oligopoly", "FRONTIER_FINE", "XLV"),
    ("B03_L1A_ONC_COM", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "商业化肿瘤专科与ADC龙头药企", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1A_ADC", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "前沿肿瘤双抗、RAS靶向与细胞疗法", "ecosystem", "FRONTIER_FINE", "XBI"),
    ("B03_L1A_AUTOIM", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "自免、炎症与皮肤免疫创新药", "ecosystem", "FRONTIER_FINE", "XBI"),
    ("B03_L1A_RARE", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "高壁垒孤儿药与罕见病商业化龙头", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1A_CNS", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "中枢神经、精神与神经退行创新药", "ecosystem", "FRONTIER_FINE", "XBI"),
    ("B03_L1A_RNA", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "siRNA、ASO核酸药物与新型疫苗", "ecosystem", "FRONTIER_FINE", "XBI"),
    ("B03_L1A_CRISPR", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "CRISPR基因编辑与体内基因疗法", "ecosystem", "FRONTIER_FINE", "XBI"),
    ("B03_L1A_RAD", "B03", "B03_L1A", "代谢减重、肿瘤与前沿创新药", "核药放射性配体与肿瘤电场治疗", "oligopoly", "FRONTIER_FINE", "XBI"),
    ("B03_L1B_MRD", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "液态活检、实体瘤MRD与分子诊断", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1B_TOOL", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "生命科学上游耗材、分析仪器与基因测序", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1B_CDMO", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "生物药CRDMO、药物递送与灭菌包材", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1B_CLIN", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "临床试验外包CRO与临床前安评", "oligopoly", "FRONTIER_FINE", "XLV"),
    ("B03_L1B_AIBIO", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "AI制药研发与计算生物学平台", "oligopoly", "FRONTIER_FINE", "XBI"),
    ("B03_L1C_SROB", "B03", "B03_L1C", "手术机器人、心血管与消费医疗器械", "手术机器人与骨科微创植入器械", "oligopoly", "FRONTIER_FINE", "XLV"),
    ("B03_L1C_CARD", "B03", "B03_L1C", "手术机器人、心血管与消费医疗器械", "心血管、电生理与结构性心脏器械", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1C_IMG", "B03", "B03_L1C", "手术机器人、心血管与消费医疗器械", "医学影像、消化内镜与急危重症设备", "oligopoly", "FRONTIER_FINE", "XLV"),
    ("B03_L1C_CGM", "B03", "B03_L1C", "手术机器人、心血管与消费医疗器械", "糖尿病CGM连续监测与自动胰岛素泵", "oligopoly", "FRONTIER_FINE", "XLV"),
    ("B03_L1C_OPHT", "B03", "B03_L1C", "手术机器人、心血管与消费医疗器械", "眼科手术器械、隐形眼镜与眼科专科药", "ecosystem", "FRONTIER_FINE", "XLV"),
    ("B03_L1C_CONSMED", "B03", "B03_L1C", "手术机器人、心血管与消费医疗器械", "消费医疗、呼吸机、正畸与数字健康", "oligopoly", "FRONTIER_FINE", "XLV"),
    ("B03_L1D_BIGP", "B03", "B03_L1D", "传统综合大药厂与医保流通巨头(25B+)", "传统综合大药厂与动保巨头对照(25B+)", "ecosystem", "MATURE_25B", "XLV"),
    ("B03_L1D_MCO", "B03", "B03_L1D", "传统综合大药厂与医保流通巨头(25B+)", "医保管理、医院与医药分销巨头(25B+)", "ecosystem", "MATURE_25B", "XLV"),

    # === B04 云平台、AI软件与网络安全 (14 pools: 12 Frontier Fine + 2 Mature) ===
    ("B04_L1A_HYP", "B04", "B04_L1A", "超大规模云、新云与算力矿场", "四层垂直整合超大规模云巨头", "oligopoly", "FRONTIER_FINE", "QQQ"),
    ("B04_L1A_NEO", "B04", "B04_L1A", "超大规模云、新云与算力矿场", "算力云转型与专业新云Neocloud", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1A_MINE", "B04", "B04_L1A", "超大规模云、新云与算力矿场", "比特币矿场转型AIDC算力电力基地", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1B_EDGE", "B04", "B04_L1B", "网络安全与边缘AI网关", "边缘网络与AI流量安全网关", "oligopoly", "FRONTIER_FINE", "IGV"),
    ("B04_L1B_CYB", "B04", "B04_L1B", "网络安全与边缘AI网关", "云原生端到端网络安全与零信任", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1C_DATA", "B04", "B04_L1C", "AI数据云、Agent与垂直软件", "AI数据云、数据库与可观测性", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1C_AGNT", "B04", "B04_L1C", "AI数据云、Agent与垂直软件", "AI Agent、军政决策与后训练数据工程", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1C_CAD", "B04", "B04_L1C", "AI数据云、Agent与垂直软件", "工业建筑CAD与生命科学垂直软件", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1C_FINF", "B04", "B04_L1C", "AI数据云、Agent与垂直软件", "财税合规、法律、房产与商业数据订阅", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1C_VERT", "B04", "B04_L1C", "AI数据云、Agent与垂直软件", "薪酬发薪、政府医疗与垂直行业核心SaaS", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1C_SAAS", "B04", "B04_L1C", "AI数据云、Agent与垂直软件", "传统席位型通用SaaS(跷跷板对照组)", "ecosystem", "FRONTIER_FINE", "IGV"),
    ("B04_L1D_AD", "B04", "B04_L1D", "AI广告、数字媒体与传统IT电信", "AI程序化广告分发与效果营销平台", "ecosystem", "FRONTIER_FINE", "QQQ"),
    ("B04_L1D_GAME", "B04", "B04_L1D", "AI广告、数字媒体与传统IT电信", "互动游戏引擎、UGC社区与全球游戏大厂", "ecosystem", "FRONTIER_FINE", "QQQ"),
    ("B04_L1D_STRM", "B04", "B04_L1D", "AI广告、数字媒体与传统IT电信", "全球流媒体、社交社区与AI在线教育", "ecosystem", "FRONTIER_FINE", "QQQ"),
    ("B04_L1E_MEDIA", "B04", "B04_L1E", "传统传媒、IT咨询与电信铁塔巨头(25B+)", "传统影视传媒、有线电视与广告代理巨头(25B+)", "oligopoly", "MATURE_25B", "QQQ"),
    ("B04_L1E_ITSV", "B04", "B04_L1E", "传统传媒、IT咨询与电信铁塔巨头(25B+)", "IT外包与企业数字化咨询巨头(25B+)", "ecosystem", "MATURE_25B", "IGV"),
    ("B04_L1E_TELC", "B04", "B04_L1E", "传统传媒、IT咨询与电信铁塔巨头(25B+)", "电信运营商与通信铁塔巨头(25B+)", "ecosystem", "MATURE_25B", "XLU"),

    # === B05 贵金属、能源与战略资源 (10 pools: 6 Frontier Fine + 4 Mature) ===
    ("B05_L1A_GOLD", "B05", "B05_L1A", "贵金属矿业与版税收费站", "黄金白银矿企与成长型金矿", "ecosystem", "FRONTIER_FINE", "GDX"),
    ("B05_L1A_ROYL", "B05", "B05_L1A", "贵金属矿业与版税收费站", "贵金属流转与版税收费站", "oligopoly", "FRONTIER_FINE", "GDX"),
    ("B05_L1B_COPP", "B05", "B05_L1B", "铜矿与战略关键金属", "全球大铜矿与伴生关键矿产", "ecosystem", "FRONTIER_FINE", "XLE"),
    ("B05_L1B_STRT", "B05", "B05_L1B", "铜矿与战略关键金属", "锂矿、稀土永磁与战略小金属", "ecosystem", "FRONTIER_FINE", "XLE"),
    ("B05_L1C_LNG", "B05", "B05_L1C", "天然气LNG与管网压缩瓶颈", "美国LNG液化出口与天然气压缩管网", "ecosystem", "FRONTIER_FINE", "XLE"),
    ("B05_L1C_GAS", "B05", "B05_L1C", "天然气LNG与管网压缩瓶颈", "北美干气开采与数据中心气源上游", "ecosystem", "FRONTIER_FINE", "XLE"),
    ("B05_L1D_MAJR", "B05", "B05_L1D", "传统油气与化工巨头对照(25B+)", "全球一体化大油气巨头(25B+)", "ecosystem", "MATURE_25B", "XLE"),
    ("B05_L1D_EPR", "B05", "B05_L1D", "传统油气与化工巨头对照(25B+)", "油气上游开采与炼化巨头(25B+)", "ecosystem", "MATURE_25B", "XLE"),
    ("B05_L1D_OFS", "B05", "B05_L1D", "传统油气与化工巨头对照(25B+)", "全球油田服务与装备寡头(25B+)", "ecosystem", "MATURE_25B", "XLE"),
    ("B05_L1D_CHEM", "B05", "B05_L1D", "传统油气与化工巨头对照(25B+)", "工业气体与特种化工巨头(25B+)", "ecosystem", "MATURE_25B", "XLI"),

    # === B06 全球品牌消费、零售与出行平台 (10 pools: 5 Growth/Platform + 5 Mature >=25B) ===
    ("B06_L1A_ECOM", "B06", "B06_L1A", "全球数字消费、双边平台与顶级品牌", "全球电商平台与独立站SaaS", "ecosystem", "FRONTIER_FINE", "XLY"),
    ("B06_L1A_MOBI", "B06", "B06_L1A", "全球数字消费、双边平台与顶级品牌", "本地生活外卖、网约车与垂直交易平台", "ecosystem", "FRONTIER_FINE", "XLY"),
    ("B06_L1A_TRVL", "B06", "B06_L1A", "全球数字消费、双边平台与顶级品牌", "全球在线旅游OTA与邮轮垄断平台", "ecosystem", "FRONTIER_FINE", "XLY"),
    ("B06_L1A_LIVE", "B06", "B06_L1A", "全球数字消费、双边平台与顶级品牌", "稀缺现场演出、体育IP与线上博彩平台", "ecosystem", "FRONTIER_FINE", "XLY"),
    ("B06_L1A_HBRN", "B06", "B06_L1A", "全球数字消费、双边平台与顶级品牌", "全球顶级奢华与高成长消费品牌", "ecosystem", "FRONTIER_FINE", "XLY"),
    ("B06_L1B_HOSP", "B06", "B06_L1B", "传统零售、酒店航司与日化巨头对照(25B+)", "传统酒店特许、航司与赌场巨头对照(25B+)", "oligopoly", "MATURE_25B", "XLY"),
    ("B06_L1B_RET", "B06", "B06_L1B", "传统零售、酒店航司与日化巨头对照(25B+)", "仓储会员、必选与家居零售巨头(25B+)", "ecosystem", "MATURE_25B", "XLP"),
    ("B06_L1B_AUTO", "B06", "B06_L1B", "传统零售、酒店航司与日化巨头对照(25B+)", "全球整车与汽车后市场巨头对照(25B+)", "ecosystem", "MATURE_25B", "XLY"),
    ("B06_L1B_FOOD", "B06", "B06_L1B", "传统零售、酒店航司与日化巨头对照(25B+)", "全球连锁餐饮与咖啡快休闲巨头(25B+)", "ecosystem", "MATURE_25B", "XLY"),
    ("B06_L1B_APPR", "B06", "B06_L1B", "传统零售、酒店航司与日化巨头对照(25B+)", "全球运动鞋服与快时尚品牌巨头(25B+)", "oligopoly", "MATURE_25B", "XLY"),
    ("B06_L1B_STPL", "B06", "B06_L1B", "传统零售、酒店航司与日化巨头对照(25B+)", "全球食品饮料、烟酒与日化巨头(25B+)", "ecosystem", "MATURE_25B", "XLP"),

    # === B07 金融基建、支付清算与另类资管 (9 pools: 5 Frontier/Monopoly + 4 Mature >=25B) ===
    ("B07_L1A_CRYP", "B07", "B07_L1A", "加密基建、数字金融与金融收费站", "加密交易所、稳定币与链上资产基建", "oligopoly", "FRONTIER_FINE", "XLF"),
    ("B07_L1A_FINT", "B07", "B07_L1A", "加密基建、数字金融与金融收费站", "互联网券商、数字银行与消费金融科技", "ecosystem", "FRONTIER_FINE", "XLF"),
    ("B07_L1A_PAY", "B07", "B07_L1A", "加密基建、数字金融与金融收费站", "全球卡组织与企业支付清算网络", "oligopoly", "FRONTIER_FINE", "XLF"),
    ("B07_L1A_EXCH", "B07", "B07_L1A", "加密基建、数字金融与金融收费站", "金融交易所与大宗衍生品清算垄断", "oligopoly", "FRONTIER_FINE", "XLF"),
    ("B07_L1A_RATE", "B07", "B07_L1A", "加密基建、数字金融与金融收费站", "信用评级、指数授权与金融终端垄断", "oligopoly", "FRONTIER_FINE", "XLF"),
    ("B07_L1B_ALT", "B07", "B07_L1B", "传统银行、资管与地产巨头对照(25B+)", "另类资管、私募信贷与公募巨头(25B+)", "ecosystem", "MATURE_25B", "XLF"),
    ("B07_L1B_BANK", "B07", "B07_L1B", "传统银行、资管与地产巨头对照(25B+)", "全球投行与大型商业银行巨头(25B+)", "ecosystem", "MATURE_25B", "XLF"),
    ("B07_L1B_INS", "B07", "B07_L1B", "传统银行、资管与地产巨头对照(25B+)", "高壁垒财险、寿险与保险经纪巨头(25B+)", "ecosystem", "MATURE_25B", "XLF"),
    ("B07_L1B_REIT", "B07", "B07_L1B", "传统银行、资管与地产巨头对照(25B+)", "传统工业物流与商业收租REITs巨头(25B+)", "ecosystem", "MATURE_25B", "XLF"),
]

POOL_MAP_V2 = {
    p[0]: {
        "pool_id": p[0], "book_id": p[1], "l1_id": p[2], "l1_name": p[3],
        "pool_name": p[4], "pool_type": p[5], "pool_tier": p[6], "bench_etf": p[7],
    }
    for p in POOLS_V2
}
BOOK_MAP_V2 = {b["book_id"]: b for b in BOOKS_V2}

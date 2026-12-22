#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical 7-Book / 22-L1 / 64-Pool US & Global Supply-Bottleneck Blueprint."""
from __future__ import annotations

BOOKS = [
    {"book_id": "B01", "title": "01 AI算力与半导体", "bench_etf": "SMH", "priority": 1},
    {"book_id": "B02", "title": "02 数据中心电力、商业航天与高端工业", "bench_etf": "XLI", "priority": 2},
    {"book_id": "B03", "title": "03 创新药、精准诊断与医疗器械", "bench_etf": "XLV", "priority": 3},
    {"book_id": "B04", "title": "04 云平台、AI软件与网络安全", "bench_etf": "IGV", "priority": 4},
    {"book_id": "B05", "title": "05 贵金属、能源与战略资源", "bench_etf": "XLE", "priority": 5},
    {"book_id": "B06", "title": "06 全球品牌消费、零售与出行平台", "bench_etf": "XLY", "priority": 6},
    {"book_id": "B07", "title": "07 金融基建、支付清算与另类资管", "bench_etf": "XLF", "priority": 7},
]

# (pool_id, book_id, l1_id, l1_name, pool_name, pool_type, bench_etf)
# pool_type: "oligopoly" (1-5 natural monopoly/duopoly, NO intra-pool LOO kickout) | "ecosystem" (>=6, LOO verified)
POOLS = [
    # B01 AI算力与半导体
    ("B01_L1A_GPU", "B01", "B01_L1A", "AI加速芯片与算力系统", "通用GPU与全栈计算系统", "oligopoly", "SMH"),
    ("B01_L1A_ASIC", "B01", "B01_L1A", "AI加速芯片与算力系统", "定制ASIC与高速互连芯片", "ecosystem", "SMH"),
    ("B01_L1A_SRV", "B01", "B01_L1A", "AI加速芯片与算力系统", "AI服务器ODM与网络交换机", "ecosystem", "SMH"),
    ("B01_L1B_FND", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备", "先进晶圆代工与CoWoS封装", "oligopoly", "SMH"),
    ("B01_L1B_EUV", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备", "EUV光刻与掩模检测", "oligopoly", "SMH"),
    ("B01_L1B_WFE", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备", "前道刻蚀薄膜沉积与过程控制", "ecosystem", "SMH"),
    ("B01_L1B_PKG", "B01", "B01_L1B", "晶圆代工、光刻与半导体设备", "先进封装设备ATE测试与材料载板", "ecosystem", "SMH"),
    ("B01_L1C_MEM", "B01", "B01_L1C", "存储芯片与光通信互连", "HBM与DRAM/NAND存储", "oligopoly", "SMH"),
    ("B01_L1C_OPT", "B01", "B01_L1C", "存储芯片与光通信互连", "光模块激光芯片与光纤通信", "ecosystem", "SMH"),
    ("B01_L1D_ANA", "B01", "B01_L1D", "模拟功率芯片、EDA与前沿计算", "电源管理射频与模拟芯片", "ecosystem", "SMH"),
    ("B01_L1D_EDA", "B01", "B01_L1D", "模拟功率芯片、EDA与前沿计算", "半导体EDA与核心IP核", "oligopoly", "SMH"),
    ("B01_L1D_QTM", "B01", "B01_L1D", "模拟功率芯片、EDA与前沿计算", "量子计算与前沿硬件", "oligopoly", "SMH"),
    ("B01_L1D_CE", "B01", "B01_L1D", "模拟功率芯片、EDA与前沿计算", "消费电子终端与精密电子制造", "ecosystem", "QQQ"),

    # B02 数据中心电力、商业航天与高端工业
    ("B02_L1A_TURB", "B02", "B02_L1A", "数据中心发电、燃气轮机与核电", "燃气轮机与重型发电设备", "oligopoly", "XLI"),
    ("B02_L1A_BTM", "B02", "B02_L1A", "数据中心发电、燃气轮机与核电", "表后自发电燃料电池与储能", "ecosystem", "XLI"),
    ("B02_L1A_IPP", "B02", "B02_L1A", "数据中心发电、燃气轮机与核电", "核电运营独立发电商与受监管电网", "ecosystem", "XLU"),
    ("B02_L1A_SMR", "B02", "B02_L1A", "数据中心发电、燃气轮机与核电", "SMR小型核电与核燃料铀矿链", "ecosystem", "XLU"),
    ("B02_L1B_GRID", "B02", "B02_L1B", "中高压配电、液冷与机电总包", "中高压开关柜变压器与北美配电", "ecosystem", "XLI"),
    ("B02_L1B_COOL", "B02", "B02_L1B", "中高压配电、液冷与机电总包", "数据中心液冷暖通与机房热管理", "ecosystem", "XLI"),
    ("B02_L1B_EPC", "B02", "B02_L1B", "中高压配电、液冷与机电总包", "电网与机房机电施工总包EPC", "ecosystem", "XLI"),
    ("B02_L1C_SPC", "B02", "B02_L1C", "商业航天、低空与国防军工", "商业火箭卫星互联网与太空基建", "ecosystem", "XLI"),
    ("B02_L1C_AERO", "B02", "B02_L1C", "商业航天、低空与国防军工", "航空发动机垄断航材与国防巨头", "ecosystem", "XLI"),
    ("B02_L1C_DRN", "B02", "B02_L1C", "商业航天、低空与国防军工", "防务科技无人机与eVTOL低空出行", "ecosystem", "XLI"),
    ("B02_L1D_AUTO", "B02", "B02_L1D", "工业自动化、机械与物流", "工业自动化机器人与精密控制", "ecosystem", "XLI"),
    ("B02_L1D_MACH", "B02", "B02_L1D", "工业自动化、机械与物流", "工程机械建材基建与设备租赁", "ecosystem", "XLI"),
    ("B02_L1D_TRAN", "B02", "B02_L1D", "工业自动化、机械与物流", "北美铁路货运快递与航空物流", "ecosystem", "XLI"),

    # B03 创新药、精准诊断与医疗器械
    ("B03_L1A_GLP1", "B03", "B03_L1A", "代谢减重与高壁垒创新大药", "GLP1代谢双雄与二代减重管线", "oligopoly", "XLV"),
    ("B03_L1A_PHRM", "B03", "B03_L1A", "代谢减重与高壁垒创新大药", "肿瘤自免与罕见病高壁垒药企", "ecosystem", "XLV"),
    ("B03_L1A_BIOT", "B03", "B03_L1A", "代谢减重与高壁垒创新大药", "临床成长型创新生物医药", "ecosystem", "XBI"),
    ("B03_L1B_MRD", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "液态活检实体瘤MRD与精准诊断", "ecosystem", "XLV"),
    ("B03_L1B_TOOL", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "生命科学耗材仪器与基因测序", "ecosystem", "XLV"),
    ("B03_L1B_CRO", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "药物递送包材与CRDMO外包", "ecosystem", "XLV"),
    ("B03_L1B_AIBIO", "B03", "B03_L1B", "液态活检、精准诊断与生命科学工具", "AI制药研发平台", "oligopoly", "XBI"),
    ("B03_L1C_SURG", "B03", "B03_L1C", "手术机器人与高壁垒医疗器械", "手术机器人与心血管骨科器械", "ecosystem", "XLV"),
    ("B03_L1C_CGM", "B03", "B03_L1C", "手术机器人与高壁垒医疗器械", "慢病监测与消费医疗器械", "ecosystem", "XLV"),
    ("B03_L1D_MCO", "B03", "B03_L1D", "医保管理、医疗服务与医药流通", "医保管理医疗服务与医药分销", "ecosystem", "XLV"),

    # B04 云平台、AI软件与网络安全
    ("B04_L1A_HYP", "B04", "B04_L1A", "超大规模云与大模型平台", "四层垂直整合超大规模云巨头", "oligopoly", "QQQ"),
    ("B04_L1A_NEO", "B04", "B04_L1A", "超大规模云与大模型平台", "算力云转型与专业新云Neocloud", "ecosystem", "IGV"),
    ("B04_L1B_EDGE", "B04", "B04_L1B", "网络安全与边缘AI网关", "边缘网络与AI流量网关", "oligopoly", "IGV"),
    ("B04_L1B_CYB", "B04", "B04_L1B", "网络安全与边缘AI网关", "云原生端到端网络安全", "ecosystem", "IGV"),
    ("B04_L1C_DATA", "B04", "B04_L1C", "数据平台、垂直软件与传统SaaS", "数据云可观测性与AI决策软件", "ecosystem", "IGV"),
    ("B04_L1C_VERT", "B04", "B04_L1C", "数据平台、垂直软件与传统SaaS", "财税工程医疗等垂直垄断软件", "ecosystem", "IGV"),
    ("B04_L1C_SAAS", "B04", "B04_L1C", "数据平台、垂直软件与传统SaaS", "传统席位型企业软件与IT咨询", "ecosystem", "IGV"),
    ("B04_L1D_ADGM", "B04", "B04_L1D", "AI广告变现与数字娱乐媒体", "AI广告分发与互动游戏软件", "ecosystem", "QQQ"),
    ("B04_L1D_STRM", "B04", "B04_L1D", "AI广告变现与数字娱乐媒体", "流媒体在线教育与社交内容平台", "ecosystem", "QQQ"),
    ("B04_L1D_TELC", "B04", "B04_L1D", "AI广告变现与数字娱乐媒体", "电信运营商与通信铁塔基建", "ecosystem", "XLU"),

    # B05 贵金属、能源与战略资源
    ("B05_L1A_GOLD", "B05", "B05_L1A", "贵金属矿业与版税收费站", "黄金白银矿企与成长型金矿", "ecosystem", "GDX"),
    ("B05_L1A_ROYL", "B05", "B05_L1A", "贵金属矿业与版税收费站", "贵金属流转与版税收费站", "oligopoly", "GDX"),
    ("B05_L1B_METL", "B05", "B05_L1B", "铜矿、锂稀土与基础化工材料", "铜矿锂矿稀土与战略金属", "ecosystem", "XLE"),
    ("B05_L1B_CHEM", "B05", "B05_L1B", "铜矿、锂稀土与基础化工材料", "工业气体特种化工与包装材料", "ecosystem", "XLI"),
    ("B05_L1C_LNG", "B05", "B05_L1C", "天然气LNG、油气与油服", "美国LNG出口天然气与油气管道", "ecosystem", "XLE"),
    ("B05_L1C_OIL", "B05", "B05_L1C", "天然气LNG、油气与油服", "一体化油气开采炼化与油服", "ecosystem", "XLE"),

    # B06 全球品牌消费、零售与出行平台
    ("B06_L1A_RET", "B06", "B06_L1A", "会员零售、汽配与商业服务", "仓储会员必选与家居连锁零售", "ecosystem", "XLP"),
    ("B06_L1A_AUTO", "B06", "B06_L1A", "会员零售、汽配与商业服务", "汽车后市场整车与复利商业服务", "ecosystem", "XLY"),
    ("B06_L1B_BRND", "B06", "B06_L1B", "全球品牌、体验消费与食品饮料", "全球奢华品牌运动餐饮与烟酒日化", "ecosystem", "XLP"),
    ("B06_L1B_TRVL", "B06", "B06_L1B", "全球品牌、体验消费与食品饮料", "邮轮酒店博彩与全球出行平台", "ecosystem", "XLY"),
    ("B06_L1C_ECOM", "B06", "B06_L1C", "全球电商与双边交易平台", "全球电商本地生活与线上交易平台", "ecosystem", "XLY"),

    # B07 金融基建、支付清算与另类资管
    ("B07_L1A_PAY", "B07", "B07_L1A", "支付清算、交易所与金融数据", "全球卡组织与企业支付清算网络", "ecosystem", "XLF"),
    ("B07_L1A_EXCH", "B07", "B07_L1A", "支付清算、交易所与金融数据", "金融交易所信用评级与指数垄断", "ecosystem", "XLF"),
    ("B07_L1A_FINT", "B07", "B07_L1A", "支付清算、交易所与金融数据", "加密交易数字券商与新型金融科技", "ecosystem", "XLF"),
    ("B07_L1B_ALT", "B07", "B07_L1B", "另类资管、银行与保险地产", "另类资产管理私募信贷与公募龙头", "ecosystem", "XLF"),
    ("B07_L1B_BANK", "B07", "B07_L1B", "另类资管、银行与保险地产", "全球投行大型商行与区域银行", "ecosystem", "XLF"),
    ("B07_L1B_INS", "B07", "B07_L1B", "另类资管、银行与保险地产", "高壁垒财险寿险与保险经纪", "ecosystem", "XLF"),
    ("B07_L1B_REIT", "B07", "B07_L1B", "另类资管、银行与保险地产", "数据中心工业物流与核心REITs", "ecosystem", "XLF"),
]

POOL_MAP = {p[0]: {"pool_id": p[0], "book_id": p[1], "l1_id": p[2], "l1_name": p[3], "pool_name": p[4], "pool_type": p[5], "bench_etf": p[6]} for p in POOLS}
BOOK_MAP = {b["book_id"]: b for b in BOOKS}

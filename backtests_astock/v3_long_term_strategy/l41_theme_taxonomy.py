#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l41_theme_taxonomy.py — Self-contained PIT theme, policy-domain, and US-chain taxonomy for L4.1 (B1).

Zero yfinance (D12). Zero backtest _cache dependencies.
"""
from __future__ import annotations

import re
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SUB_THEME_IDS: tuple[str, ...] = (
    "SUB_OPTICAL_CPO", "SUB_PCB_CCL", "SUB_MLCC_PASSIVE", "SUB_LIQUID_COOLING_DC_POWER",
    "SUB_AI_CHIP_COMPUTE", "SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_IC_DESIGN_SIC",
    "SUB_CONSUMER_ELEC_APPLE", "SUB_HUMANOID_ROBOT", "SUB_AI_AGENT_SAAS",
    "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_COMMERCIAL_SPACE", "SUB_LOW_ALTITUDE_EVTOL",
    "SUB_DEFENSE_AERO", "SUB_EV_OEM", "SUB_AUTO_DRIVING", "SUB_LITHIUM_BATTERY",
    "SUB_SOLID_STATE_BATTERY", "SUB_ENERGY_STORAGE_GRID", "SUB_SOLAR_PV", "SUB_WIND_POWER",
    "SUB_NUCLEAR_FUSION", "SUB_HYDROGEN_GREEN_FUEL", "SUB_OIL_GAS", "SUB_COAL_THERMAL",
    "SUB_COPPER_ALUMINUM", "SUB_GOLD_PRECIOUS", "SUB_RAREEARTH_MINOR_METAL",
    "SUB_CHEMICAL_CYCLICAL", "SUB_SPECIALTY_MATERIALS", "SUB_INNOVATIVE_PHARMA",
    "SUB_CXO_LIFE_SCI", "SUB_TCM_PHARMA_RETAIL", "SUB_MEDTECH_SERVICE", "SUB_BAIJIU",
    "SUB_FOOD_BEV_NEWCONSUME", "SUB_AGRI_HOG_SEED", "SUB_BANK_HIGH_DIVIDEND",
    "SUB_BROKER_FINTECH", "SUB_INSURANCE", "SUB_REAL_ESTATE", "SUB_INFRA_CEMENT",
    "SUB_SHIPPING_EXPORT", "SUB_TRAVEL_AVIATION", "SUB_APPAREL_HOME_APPLIANCE",
    "SUB_GAMING_MEDIA", "SUB_AUTO_PARTS", "SUB_QUANTUM_BCI", "SUB_SILVER_ECONOMY",
    "SUB_DATA_ELEMENT_DIGITAL", "SUB_CYBERSEC_XINCHUANG", "SUB_CNC_AUTOMATION",
    "SUB_RAIL_MACHINERY", "SUB_ENV_CARBON", "SUB_HUAWEI_ECO", "SUB_SOE_MA",
    "SUB_EXPRESS_LOGISTICS", "SUB_EDUCATION", "SUB_FIBER_LASER_COMM",
)

TOX_STRICT_RE = re.compile(
    r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)"
)

POLICY_DOMAINS: tuple[str, ...] = (
    "SEMI", "AI_OPTICAL", "ROBOT_IND", "AERO_LOWALT", "BROKER_FINTECH",
    "NEV_BATTERY", "PHARMA_BIO", "SOE_INFRA_RES", "CONS_SERVICE_RE", "MA_RESTRUCT", "BROAD_TECH",
)

POL_SW2_MAP: dict[str, tuple[str, ...]] = {
    "SEMI": ("半导体", "电子化学品Ⅱ", "元件", "其他电子Ⅱ"),
    "AI_OPTICAL": ("通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "游戏Ⅱ", "数字媒体"),
    "ROBOT_IND": ("自动化设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "轨交设备Ⅱ"),
    "AERO_LOWALT": ("航空装备Ⅱ", "航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ", "地面兵装Ⅱ"),
    "BROKER_FINTECH": ("证券Ⅱ", "多元金融", "保险Ⅱ"),
    "NEV_BATTERY": ("电池", "光伏设备", "风电设备", "电网设备", "电力", "乘用车", "汽车零部件", "商用车"),
    "PHARMA_BIO": ("化学制药", "生物制品", "医疗器械", "医疗服务", "中药Ⅱ", "医药商业"),
    "SOE_INFRA_RES": ("银行", "煤炭开采", "油气开采Ⅱ", "油服工程", "炼化及贸易", "建筑装饰", "基础建设", "铁路公路", "航运港口", "工业金属", "小金属", "贵金属", "化学原料", "钢铁"),
    "CONS_SERVICE_RE": ("房地产开发", "房地产服务", "建筑材料", "装修建材", "家电", "白色家电", "黑色家电", "食品加工", "白酒Ⅱ", "饮料乳品", "一般零售", "旅游及景区", "酒店餐饮", "专业服务", "家居用品", "美容护理", "教育"),
}

DOMAIN_TOKEN_RULES: dict[str, tuple[str, ...]] = {
    "SEMI": ("半导体", "芯片", "集成电路", "存储", "光刻", "硅片", "晶圆", "先进封装", "Chiplet", "电子化学品"),
    "AI_OPTICAL": ("算力", "光模块", "光通信", "CPO", "人工智能", "大模型", "AI", "信创", "软件", "数据要素", "云计算", "量子", "6G", "互联网平台", "游戏传媒"),
    "ROBOT_IND": ("人形机器人", "具身智能", "机器人", "工业互联网", "先进制造", "高端装备", "高端制造", "设备更新", "工业母机", "自动化"),
    "AERO_LOWALT": ("商业航天", "低空经济", "卫星", "军工", "航空", "航天", "大飞机"),
    "BROKER_FINTECH": ("券商", "证券", "金融科技", "互金", "多元金融", "互联网金融", "非银", "财富管理", "创投", "投行"),
    "NEV_BATTERY": ("新能源", "光伏", "锂电", "电池", "储能", "风电", "电网", "碳中和", "碳达峰", "绿色低碳", "特高压", "充电桩", "核电"),
    "PHARMA_BIO": ("医药", "生物医药", "创新药", "生物制造", "医疗", "医美", "CXO", "脑机接口"),
    "SOE_INFRA_RES": ("央企", "国企", "中特估", "中字头", "破净", "银行", "红利", "高股息", "基建", "钢铁", "煤炭", "石油", "有色", "化工", "大宗商品"),
    "CONS_SERVICE_RE": ("现代服务业", "新型消费", "消费", "首发经济", "房地产", "地产", "保交楼", "保障性", "白酒", "家电", "文旅", "旅游", "教培", "餐饮", "零售", "物业"),
    "MA_RESTRUCT": ("并购重组", "吸收合并", "控制权变更", "化债", "并购"),
    "BROAD_TECH": ("硬科技", "新质生产力", "科技创新", "专精特新", "科技板块", "科技龙头", "科技自立自强", "科创成长", "未来产业", "瞪羚", "独角兽"),
}

NEG_TOKEN_RE = re.compile(r"利空|风险|警示|问题股|造假|违规|立案|退市|ST|壳|微盘|过度炒作|高频|量化.*约束|高估值|核查|严监管")
TOP_AUTH = frozenset({
    "POLITBURO", "CENTRAL_FIN_CONF", "CENTRAL_ECON_CONF", "FSDC_VICE_PREMIER",
    "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "PBOC_HARD_TOOL",
    "HUIJIN_NATIONAL_TEAM", "JOINT_MINISTRY_SCIO",
})


US_CHAINS: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU", "SMH", "SOXX"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV", "ROBO"],
    3: ["TSLA", "ENPH", "FSLR", "LIT", "TAN"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN", "XLV", "IBB"],
    6: ["GC_F", "NEM", "AEM", "WPM", "FNV", "RGLD"],
    7: ["LMT", "RTX", "ITA", "PPA"],
    8: ["FCX", "SCCO", "TECK", "AA", "ALB", "SQM", "MP"],
    9: ["CL_F", "XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
}


def wrap_term(term: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9\-\+\./]+", term):
        return rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])"
    return re.escape(term)


def parse_policy_domains(named_sectors: str, title: str, tech_sup: float, ma_sup: float, brk_sup: float) -> set[str]:
    out: set[str] = set()
    raw_txt = str(named_sectors or "").strip()
    tokens = [t.strip() for t in re.split(r"[,，;；、]+", raw_txt) if t.strip()]
    for tok in tokens:
        if NEG_TOKEN_RE.search(tok):
            continue
        for dom, kws in DOMAIN_TOKEN_RULES.items():
            if any(kw in tok for kw in kws):
                out.add(dom)
    if not out and (tech_sup > 0 or ma_sup > 0 or brk_sup > 0) and not NEG_TOKEN_RE.search(str(title or "")):
        tl = str(title or "")
        for dom, kws in DOMAIN_TOKEN_RULES.items():
            if dom != "BROAD_TECH" and any(kw in tl for kw in kws):
                out.add(dom)
    if brk_sup >= 1:
        out.add("BROKER_FINTECH")
    if ma_sup >= 1:
        out.add("MA_RESTRUCT")
    return out


def classify_stock_domains(sw2: str, sub_id: str, kpl_plate: str) -> set[str]:
    doms: set[str] = set()
    s2 = str(sw2 or "")
    for dom, sw_tup in POL_SW2_MAP.items():
        if s2 in sw_tup:
            doms.add(dom)
    txt = f"{sub_id or ''} {kpl_plate or ''}"
    for dom, kws in DOMAIN_TOKEN_RULES.items():
        if dom in ("BROAD_TECH", "MA_RESTRUCT"):
            continue
        if any(kw in txt for kw in kws):
            doms.add(dom)
    if ("SEMI" in txt) or ("CHIP" in txt) or ("IC_" in txt) or ("MEMORY" in txt) or ("PCB" in txt):
        doms.add("SEMI")
    if ("OPTICAL" in txt) or ("CPO" in txt) or ("COMPUTE" in txt) or ("AI_" in txt) or ("LIQUID_COOL" in txt):
        doms.add("AI_OPTICAL")
    if ("ROBOT" in txt) or ("AUTOMATION" in txt):
        doms.add("ROBOT_IND")
    if ("SPACE" in txt) or ("LOW_ALTITUDE" in txt) or ("EVTOL" in txt) or ("DEFENSE" in txt):
        doms.add("AERO_LOWALT")
    if any(d in doms for d in ("SEMI", "AI_OPTICAL", "ROBOT_IND", "AERO_LOWALT")):
        doms.add("BROAD_TECH")
    if any(k in txt for k in ("并购", "重组", "化债", "实控人")):
        doms.add("MA_RESTRUCT")
    return doms


def map_sw2_to_us_cid(sw2: str, sub_id: str = "", kpl_plate: str = "") -> int:
    s2 = str(sw2 or "")
    if s2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"):
        return 0
    if s2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"):
        return 1
    if s2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"):
        return 2
    if s2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"):
        return 3
    if s2 in ("消费电子", "光学光电子"):
        return 4
    if s2 in ("化学制药", "生物制品", "医疗服务", "医疗器械", "中药Ⅱ"):
        return 5
    if s2 == "贵金属":
        return 6
    if s2 in ("航空装备Ⅱ", "航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ"):
        return 7
    if s2 in ("工业金属", "小金属", "能源金属"):
        return 8
    if s2 in ("油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采", "化学原料", "农化制品"):
        return 9
    txt = f"{sub_id} {kpl_plate}"
    if any(k in txt for k in ("算力", "光模块", "光通信", "CPO", "液冷", "AI", "人工智能", "大模型", "服务器")):
        return 0
    if any(k in txt for k in ("芯片", "半导体", "存储", "光刻", "PCB")):
        return 1
    if any(k in txt for k in ("机器人", "电网", "特高压", "自动化", "电力")):
        return 2
    if any(k in txt for k in ("锂电池", "固态电池", "储能", "光伏", "新能源车", "无人驾驶")):
        return 3
    if any(k in txt for k in ("消费电子", "苹果", "果链", "AR", "VR")):
        return 4
    if any(k in txt for k in ("医药", "创新药", "医疗", "CXO")):
        return 5
    if any(k in txt for k in ("SUB_GOLD_PRECIOUS", "黄金", "白银", "贵金属")):
        return 6
    if any(k in txt for k in ("商业航天", "低空", "军工", "卫星", "航空")):
        return 7
    if any(k in txt for k in ("SUB_COPPER_ALUMINUM", "SUB_RAREEARTH_MINOR_METAL", "有色", "稀土", "铜", "铝", "锂矿")):
        return 8
    if any(k in txt for k in ("SUB_OIL_GAS", "SUB_COAL_THERMAL", "SUB_CHEMICAL_CYCLICAL", "油气", "石油", "煤炭", "化工")):
        return 9
    return -1


KPL_TO_SUB: dict[str, list[str]] = {
    "光通信": ["SUB_OPTICAL_CPO", "SUB_FIBER_LASER_COMM"], "CPO": ["SUB_OPTICAL_CPO"], "CPO/MPO": ["SUB_OPTICAL_CPO"],
    "共封装光学": ["SUB_OPTICAL_CPO"], "光模块": ["SUB_OPTICAL_CPO"], "光纤概念": ["SUB_FIBER_LASER_COMM"],
    "PCB概念": ["SUB_PCB_CCL"], "PCB": ["SUB_PCB_CCL"], "PCB概念(PCB)": ["SUB_PCB_CCL"], "PCB设备": ["SUB_PCB_CCL"],
    "PCB铜箔": ["SUB_PCB_CCL"], "覆铜板": ["SUB_PCB_CCL"],
    "华为概念": ["SUB_HUAWEI_ECO"], "华为昇腾": ["SUB_HUAWEI_ECO", "SUB_AI_CHIP_COMPUTE"], "鸿蒙概念": ["SUB_HUAWEI_ECO"],
    "华为海思": ["SUB_HUAWEI_ECO", "SUB_AI_CHIP_COMPUTE"], "华为汽车": ["SUB_HUAWEI_ECO", "SUB_EV_OEM"],
    "汽车类(华为汽车)": ["SUB_HUAWEI_ECO", "SUB_EV_OEM"],
    "芯片": ["SUB_AI_CHIP_COMPUTE", "SUB_SEMI_EQUIP_MAT", "SUB_IC_DESIGN_SIC"],
    "半导体": ["SUB_SEMI_EQUIP_MAT", "SUB_IC_DESIGN_SIC"], "半导体概念": ["SUB_SEMI_EQUIP_MAT", "SUB_IC_DESIGN_SIC"],
    "半导体设备": ["SUB_SEMI_EQUIP_MAT"], "光刻机": ["SUB_SEMI_EQUIP_MAT"], "光刻胶": ["SUB_SEMI_EQUIP_MAT"],
    "先进封装": ["SUB_SEMI_EQUIP_MAT"], "存储": ["SUB_MEMORY_CHIP"], "存储芯片": ["SUB_MEMORY_CHIP"],
    "算力": ["SUB_AI_CHIP_COMPUTE", "SUB_LIQUID_COOLING_DC_POWER"], "算力租赁": ["SUB_AI_CHIP_COMPUTE"],
    "算力调度": ["SUB_AI_CHIP_COMPUTE"], "算力(液冷)": ["SUB_LIQUID_COOLING_DC_POWER", "SUB_AI_CHIP_COMPUTE"],
    "液冷": ["SUB_LIQUID_COOLING_DC_POWER"], "数据中心": ["SUB_LIQUID_COOLING_DC_POWER", "SUB_AI_CHIP_COMPUTE"],
    "东数西算": ["SUB_AI_CHIP_COMPUTE", "SUB_DATA_ELEMENT_DIGITAL"],
    "人工智能": ["SUB_AI_AGENT_SAAS"], "AI应用": ["SUB_AI_AGENT_SAAS"], "AIGC": ["SUB_AI_AGENT_SAAS"],
    "AI语料": ["SUB_AI_AGENT_SAAS"], "大模型": ["SUB_AI_AGENT_SAAS"], "AI智能体": ["SUB_AI_AGENT_SAAS"],
    "AI安全": ["SUB_CYBERSEC_XINCHUANG"], "DeepSeek": ["SUB_AI_AGENT_SAAS"],
    "机器人概念": ["SUB_HUMANOID_ROBOT"], "人形机器人": ["SUB_HUMANOID_ROBOT"], "减速器": ["SUB_HUMANOID_ROBOT"],
    "灵巧手": ["SUB_HUMANOID_ROBOT"], "滚珠丝杠": ["SUB_HUMANOID_ROBOT"],
    "商业航天": ["SUB_COMMERCIAL_SPACE"], "卫星导航": ["SUB_COMMERCIAL_SPACE", "SUB_DEFENSE_AERO"],
    "卫星互联网": ["SUB_COMMERCIAL_SPACE"],
    "低空经济": ["SUB_LOW_ALTITUDE_EVTOL"], "无人机": ["SUB_LOW_ALTITUDE_EVTOL"], "飞行汽车": ["SUB_LOW_ALTITUDE_EVTOL"],
    "军工": ["SUB_DEFENSE_AERO"], "军工概念": ["SUB_DEFENSE_AERO"],
    "医药": ["SUB_INNOVATIVE_PHARMA", "SUB_TCM_PHARMA_RETAIL"], "创新药": ["SUB_INNOVATIVE_PHARMA"],
    "减肥药": ["SUB_INNOVATIVE_PHARMA"], "中药": ["SUB_TCM_PHARMA_RETAIL"], "医疗器械": ["SUB_MEDTECH_SERVICE"],
    "病毒防治": ["SUB_INNOVATIVE_PHARMA"],
    "锂电池": ["SUB_LITHIUM_BATTERY"], "锂矿": ["SUB_LITHIUM_BATTERY"],
    "固态电池": ["SUB_SOLID_STATE_BATTERY"], "钠电池": ["SUB_SOLID_STATE_BATTERY"],
    "储能": ["SUB_ENERGY_STORAGE_GRID"], "智能电网": ["SUB_ENERGY_STORAGE_GRID"], "特高压": ["SUB_ENERGY_STORAGE_GRID"],
    "电网设备": ["SUB_ENERGY_STORAGE_GRID"], "虚拟电厂": ["SUB_ENERGY_STORAGE_GRID"],
    "光伏": ["SUB_SOLAR_PV"], "风电": ["SUB_WIND_POWER"], "核电": ["SUB_NUCLEAR_FUSION"],
    "可控核聚变": ["SUB_NUCLEAR_FUSION"], "氢能源": ["SUB_HYDROGEN_GREEN_FUEL"],
    "稀土永磁": ["SUB_RAREEARTH_MINOR_METAL"], "稀土": ["SUB_RAREEARTH_MINOR_METAL"], "小金属": ["SUB_RAREEARTH_MINOR_METAL"],
    "有色金属": ["SUB_COPPER_ALUMINUM", "SUB_RAREEARTH_MINOR_METAL"], "黄金": ["SUB_GOLD_PRECIOUS"],
    "黄金概念": ["SUB_GOLD_PRECIOUS"], "化工": ["SUB_CHEMICAL_CYCLICAL"], "新材料概念": ["SUB_SPECIALTY_MATERIALS"],
    "新能源汽车": ["SUB_EV_OEM"], "汽车类": ["SUB_EV_OEM"], "汽车零部件": ["SUB_AUTO_PARTS"],
    "智能驾驶": ["SUB_AUTO_DRIVING"], "无人驾驶": ["SUB_AUTO_DRIVING"], "智能驾驶(无人驾驶)": ["SUB_AUTO_DRIVING"],
    "消费电子": ["SUB_CONSUMER_ELEC_APPLE"], "端侧AI": ["SUB_CONSUMER_ELEC_APPLE"], "AI眼镜": ["SUB_CONSUMER_ELEC_APPLE"],
    "数字经济": ["SUB_DATA_ELEMENT_DIGITAL"], "数据要素": ["SUB_DATA_ELEMENT_DIGITAL"],
    "信创": ["SUB_CYBERSEC_XINCHUANG"], "国产软件": ["SUB_CYBERSEC_XINCHUANG"],
    "工业母机": ["SUB_CNC_AUTOMATION"], "新型工业化": ["SUB_CNC_AUTOMATION"],
    "文化传媒": ["SUB_GAMING_MEDIA"], "游戏": ["SUB_GAMING_MEDIA"], "短剧": ["SUB_GAMING_MEDIA"],
    "食品饮料": ["SUB_FOOD_BEV_NEWCONSUME"], "酿酒": ["SUB_BAIJIU"], "酿酒(白酒)": ["SUB_BAIJIU"], "白酒": ["SUB_BAIJIU"],
    "农业": ["SUB_AGRI_HOG_SEED"], "证券": ["SUB_BROKER_FINTECH"], "金融概念": ["SUB_BROKER_FINTECH"],
    "互联网金融": ["SUB_BROKER_FINTECH"], "数字货币": ["SUB_BROKER_FINTECH"],
    "保险": ["SUB_INSURANCE"], "银行": ["SUB_BANK_HIGH_DIVIDEND"], "高股息": ["SUB_BANK_HIGH_DIVIDEND"],
    "房地产": ["SUB_REAL_ESTATE"], "地产链": ["SUB_REAL_ESTATE"], "基础建设": ["SUB_INFRA_CEMENT"],
    "物流": ["SUB_EXPRESS_LOGISTICS"], "快递": ["SUB_EXPRESS_LOGISTICS"],
    "航运": ["SUB_SHIPPING_EXPORT"], "跨境电商": ["SUB_SHIPPING_EXPORT"],
    "旅游": ["SUB_TRAVEL_AVIATION"], "教育": ["SUB_EDUCATION"], "环保": ["SUB_ENV_CARBON"], "碳中和": ["SUB_ENV_CARBON"],
    "石油石化": ["SUB_OIL_GAS"], "天然气": ["SUB_OIL_GAS"],
    "煤炭": ["SUB_COAL_THERMAL"], "电力": ["SUB_COAL_THERMAL"], "绿色电力": ["SUB_COAL_THERMAL"],
    "并购重组": ["SUB_SOE_MA"], "国企改革": ["SUB_SOE_MA"], "中字头": ["SUB_SOE_MA"],
    "零售": ["SUB_FOOD_BEV_NEWCONSUME"], "家用电器": ["SUB_APPAREL_HOME_APPLIANCE"], "家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "服装家纺": ["SUB_APPAREL_HOME_APPLIANCE"], "VR/AR/MR": ["SUB_CONSUMER_ELEC_APPLE"], "虚拟现实": ["SUB_CONSUMER_ELEC_APPLE"],
    "通信": ["SUB_HIGHSPEED_CONNECT_COPPER"], "高速铜缆": ["SUB_HIGHSPEED_CONNECT_COPPER"], "铜连接": ["SUB_HIGHSPEED_CONNECT_COPPER"],
    "5G": ["SUB_OPTICAL_CPO", "SUB_FIBER_LASER_COMM"], "脑机接口": ["SUB_QUANTUM_BCI"], "量子科技": ["SUB_QUANTUM_BCI"],
    "养老产业": ["SUB_SILVER_ECONOMY"], "三胎": ["SUB_SILVER_ECONOMY"], "多胎概念": ["SUB_SILVER_ECONOMY"], "二胎概念": ["SUB_SILVER_ECONOMY"],
    "MLCC": ["SUB_MLCC_PASSIVE"], "被动元件": ["SUB_MLCC_PASSIVE"],
    "轨道交通": ["SUB_RAIL_MACHINERY"], "工程机械": ["SUB_RAIL_MACHINERY"], "CXO": ["SUB_CXO_LIFE_SCI"],
}

MAINOP_STRICT_TERMS: dict[str, list[str]] = {
    "SUB_OPTICAL_CPO": ["光模块", "光通信", "光互联", "有源光器件", "无源光器件", "光收发", "光引擎", "CPO", "硅光"],
    "SUB_PCB_CCL": ["印制电路板", "覆铜板", "PCB", "HDI", "IC载板", "高频高速板"],
    "SUB_MLCC_PASSIVE": ["MLCC", "多层陶瓷电容", "被动元件", "钽电容", "薄膜电容", "电感器", "电解电容"],
    "SUB_LIQUID_COOLING_DC_POWER": ["液冷", "数据中心电源", "服务器电源", "UPS", "温控设备", "HVDC"],
    "SUB_AI_CHIP_COMPUTE": ["AI芯片", "算力芯片", "智能芯片", "加速卡", "GPU", "NPU", "服务器", "智算", "智能计算产品", "云计算", "算力租赁"],
    "SUB_SEMI_EQUIP_MAT": ["光刻胶", "光刻机", "刻蚀", "薄膜沉积", "半导体设备", "晶圆检测", "抛光液", "CMP", "电子特气", "靶材", "掩膜版", "大硅片", "先进封装"],
    "SUB_MEMORY_CHIP": ["存储芯片", "DRAM", "NAND", "Flash", "固态硬盘", "内存", "HBM", "存储模组"],
    "SUB_IC_DESIGN_SIC": ["模拟芯片", "功率半导体", "IGBT", "碳化硅", "SiC", "氮化镓", "MCU", "晶圆代工", "集成电路封测", "分立器件"],
    "SUB_CONSUMER_ELEC_APPLE": ["消费电子", "声学器件", "精密结构件", "折叠屏", "智能穿戴", "XR", "光学模组"],
    "SUB_HUMANOID_ROBOT": ["人形机器人", "具身智能", "谐波减速器", "行星滚柱丝杠", "RV减速器", "灵巧手", "无框力矩电机", "空心杯电机", "六维力传感器"],
    "SUB_AI_AGENT_SAAS": ["大模型", "AIGC", "办公软件", "ERP", "工业软件", "AI应用", "人工智能软件"],
    "SUB_HIGHSPEED_CONNECT_COPPER": ["高速连接器", "高速铜缆", "以太网交换机", "铜连接", "背板连接器"],
    "SUB_COMMERCIAL_SPACE": ["商业航天", "卫星制造", "卫星通信", "低轨卫星", "火箭", "星载", "卫星导航", "相控阵"],
    "SUB_LOW_ALTITUDE_EVTOL": ["低空经济", "无人机", "eVTOL", "飞行汽车"],
    "SUB_DEFENSE_AERO": ["航空发动机", "航发", "导弹", "弹载", "舰载", "机载", "军工电子", "雷达", "航空装备"],
    "SUB_EV_OEM": ["新能源汽车", "乘用车", "整车", "电动车"],
    "SUB_AUTO_DRIVING": ["智能驾驶", "自动驾驶", "激光雷达", "毫米波雷达", "域控制器", "线控底盘"],
    "SUB_LITHIUM_BATTERY": ["动力电池", "锂电池", "磷酸铁锂", "三元正极", "负极材料", "电解液", "锂电隔膜", "碳酸锂", "锂矿"],
    "SUB_SOLID_STATE_BATTERY": ["固态电池", "固态电解质", "钠离子电池", "钠电池"],
    "SUB_ENERGY_STORAGE_GRID": ["储能系统", "储能电池", "逆变器", "特高压", "智能电网", "变压器", "开关柜", "电网自动化"],
    "SUB_SOLAR_PV": ["光伏组件", "光伏电池", "多晶硅", "硅片", "光伏胶膜", "光伏玻璃"],
    "SUB_WIND_POWER": ["风电整机", "风电叶片", "风电塔筒", "海上风电", "海缆"],
    "SUB_NUCLEAR_FUSION": ["核电", "核聚变", "核反应堆", "核级设备"],
    "SUB_HYDROGEN_GREEN_FUEL": ["氢能", "燃料电池", "电解槽", "制氢"],
    "SUB_OIL_GAS": ["原油", "天然气", "油服", "钻井", "油气开采", "煤化工", "石油炼化"],
    "SUB_COAL_THERMAL": ["动力煤", "炼焦煤", "煤炭开采", "火力发电", "水力发电"],
    "SUB_COPPER_ALUMINUM": ["电解铜", "铜矿", "电解铝", "氧化铝", "铝材", "锌锭", "锡"],
    "SUB_GOLD_PRECIOUS": ["黄金", "白银", "合质金", "矿产金"],
    "SUB_RAREEARTH_MINOR_METAL": ["稀土", "钕铁硼", "永磁材料", "氧化镨钕", "钨", "钼", "锑", "锗", "钛"],
    "SUB_CHEMICAL_CYCLICAL": ["MDI", "TDI", "纯碱", "烧碱", "钛白粉", "制冷剂", "磷矿石", "磷化工", "钾肥", "尿素", "涤纶", "氨纶", "维生素"],
    "SUB_SPECIALTY_MATERIALS": ["碳纤维", "芳纶", "聚酰亚胺", "PEEK", "气凝胶", "ePTFE", "特种塑料", "光学膜", "电子布"],
    "SUB_INNOVATIVE_PHARMA": ["创新药", "抗肿瘤药", "单抗", "双抗", "ADC", "化学制剂", "生物制药"],
    "SUB_CXO_LIFE_SCI": ["CXO", "CRO", "CDMO", "医药研发", "基因测序", "合成生物"],
    "SUB_TCM_PHARMA_RETAIL": ["中成药", "中药饮片", "中药配方颗粒", "医药零售", "连锁药房", "医药商业"],
    "SUB_MEDTECH_SERVICE": ["医疗器械", "医学影像", "内窥镜", "体外诊断", "IVD", "高值耗材", "医疗服务"],
    "SUB_BAIJIU": ["白酒", "酱香型", "浓香型"],
    "SUB_FOOD_BEV_NEWCONSUME": ["乳制品", "啤酒", "调味品", "休闲食品", "宠物食品", "潮玩"],
    "SUB_AGRI_HOG_SEED": ["生猪养殖", "肉鸡", "饲料", "种业", "玉米种子", "水稻种子"],
    "SUB_BANK_HIGH_DIVIDEND": ["商业银行", "银行业务", "公司银行业务", "零售银行业务"],
    "SUB_BROKER_FINTECH": ["证券经纪", "投资银行", "金融IT", "炒股软件", "跨境支付"],
    "SUB_INSURANCE": ["人寿保险", "财产保险", "保险业务", "信托", "期货"],
    "SUB_REAL_ESTATE": ["房地产开发", "商品房销售", "物业管理"],
    "SUB_INFRA_CEMENT": ["房屋建设", "基建工程", "水泥", "熟料", "防水材料", "玻璃纤维"],
    "SUB_SHIPPING_EXPORT": ["集装箱航运", "油轮运输", "干散货", "港口", "跨境电商"],
    "SUB_TRAVEL_AVIATION": ["航空客运", "机场运营", "景区", "酒店", "免税"],
    "SUB_APPAREL_HOME_APPLIANCE": ["空调", "冰箱", "洗衣机", "扫地机器人", "定制家居", "品牌服装", "黄金珠宝"],
    "SUB_GAMING_MEDIA": ["网络游戏", "移动游戏", "影视制作", "院线", "广告营销", "出版"],
    "SUB_AUTO_PARTS": ["汽车零部件", "汽车座椅", "热管理", "空气悬架", "轮胎", "压铸件"],
    "SUB_QUANTUM_BCI": ["量子计算", "量子通信", "脑机接口"],
    "SUB_SILVER_ECONOMY": ["养老服务", "辅助生殖", "母婴"],
    "SUB_DATA_ELEMENT_DIGITAL": ["数据要素", "政务IT", "智慧城市", "大数据服务"],
    "SUB_CYBERSEC_XINCHUANG": ["网络安全", "信息安全", "商用密码", "国产操作系统", "国产数据库"],
    "SUB_CNC_AUTOMATION": ["数控机床", "工业机器人", "伺服", "PLC", "工业自动化", "激光加工", "工控"],
    "SUB_RAIL_MACHINERY": ["挖掘机", "起重机", "叉车", "工程机械", "动车组", "轨道交通"],
    "SUB_ENV_CARBON": ["污水处理", "垃圾焚烧", "固废", "再生资源", "环保设备"],
    "SUB_HUAWEI_ECO": ["鸿蒙", "昇腾", "海思", "兆翰"],
    "SUB_SOE_MA": ["园区开发", "投资控股"],
    "SUB_EXPRESS_LOGISTICS": ["快递", "冷链物流", "供应链管理", "货运代理"],
    "SUB_EDUCATION": ["职业教育", "教育培训", "K12"],
    "SUB_FIBER_LASER_COMM": ["光纤光缆", "特种光纤", "光棒", "海底光缆", "激光通信"],
}

SW3_TO_SUB: dict[str, list[str]] = {
    "印制电路板": ["SUB_PCB_CCL"], "被动元件": ["SUB_MLCC_PASSIVE"], "半导体材料": ["SUB_SEMI_EQUIP_MAT"],
    "半导体设备": ["SUB_SEMI_EQUIP_MAT"], "电子化学品Ⅲ": ["SUB_SEMI_EQUIP_MAT"], "数字芯片设计": ["SUB_AI_CHIP_COMPUTE"],
    "模拟芯片设计": ["SUB_IC_DESIGN_SIC"], "分立器件": ["SUB_IC_DESIGN_SIC"], "集成电路制造": ["SUB_IC_DESIGN_SIC"],
    "集成电路封测": ["SUB_IC_DESIGN_SIC"], "机器人": ["SUB_HUMANOID_ROBOT"], "机床工具": ["SUB_CNC_AUTOMATION"],
    "工控设备": ["SUB_CNC_AUTOMATION"], "航天装备Ⅲ": ["SUB_COMMERCIAL_SPACE", "SUB_DEFENSE_AERO"],
    "航空装备Ⅲ": ["SUB_DEFENSE_AERO"], "军工电子Ⅲ": ["SUB_DEFENSE_AERO"], "航海装备Ⅲ": ["SUB_DEFENSE_AERO"],
    "电网自动化设备": ["SUB_ENERGY_STORAGE_GRID"], "输变电设备": ["SUB_ENERGY_STORAGE_GRID"],
    "配电设备": ["SUB_ENERGY_STORAGE_GRID"], "电工仪器仪表": ["SUB_ENERGY_STORAGE_GRID"],
    "锂电池": ["SUB_LITHIUM_BATTERY"], "电池化学品": ["SUB_LITHIUM_BATTERY"],
    "光伏电池组件": ["SUB_SOLAR_PV"], "光伏辅材": ["SUB_SOLAR_PV"], "光伏加工设备": ["SUB_SOLAR_PV"],
    "风电整机": ["SUB_WIND_POWER"], "风电零部件": ["SUB_WIND_POWER"], "稀土": ["SUB_RAREEARTH_MINOR_METAL"],
    "磁性材料": ["SUB_RAREEARTH_MINOR_METAL"], "铜": ["SUB_COPPER_ALUMINUM"], "铝": ["SUB_COPPER_ALUMINUM"],
    "黄金": ["SUB_GOLD_PRECIOUS"], "通信线缆及配套": ["SUB_FIBER_LASER_COMM"], "白酒Ⅲ": ["SUB_BAIJIU"],
    "生猪养殖": ["SUB_AGRI_HOG_SEED"], "游戏Ⅲ": ["SUB_GAMING_MEDIA"], "影视动漫制作": ["SUB_GAMING_MEDIA"],
    "医疗研发外包": ["SUB_CXO_LIFE_SCI"], "中药Ⅲ": ["SUB_TCM_PHARMA_RETAIL"], "化学制剂": ["SUB_INNOVATIVE_PHARMA"],
    "医疗设备": ["SUB_MEDTECH_SERVICE"], "医疗耗材": ["SUB_MEDTECH_SERVICE"], "体外诊断": ["SUB_MEDTECH_SERVICE"],
    "消费电子零部件及组装": ["SUB_CONSUMER_ELEC_APPLE"], "品牌消费电子": ["SUB_CONSUMER_ELEC_APPLE"],
}

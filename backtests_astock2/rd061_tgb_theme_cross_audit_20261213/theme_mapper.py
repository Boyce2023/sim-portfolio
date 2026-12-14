import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
from pathlib import Path
import re

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"))
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))

from l41_theme_taxonomy import KPL_TO_SUB, SUB_THEME_IDS, SW3_TO_SUB  # noqa: E402
from sync_tgb_kol_live import _canon_theme  # noqa: E402

NON_INDUSTRY_KW = (
    "抱团", "羊字辈", "玄学", "老龙", "高标", "高位", "连板", "海峡", "东方系",
    "平潭", "福建", "浙江", "海南", "深圳", "大盘", "指数", "次新", "重组",
    "跨境", "名字", "生肖", "数字", "妖股", "微盘", "小盘", "低位", "补涨",
    "亏钱效应", "情绪", "接力", "反核", "一字", "量化", "北交所", "中字头",
)

RAW_RULES: list[tuple[tuple[str, ...], list[str]]] = [
    (("机器人", "人形", "减速器", "丝杠", "灵巧手", "宇树", "具身", "物理AI", "物理ai"), ["SUB_HUMANOID_ROBOT"]),
    (("商业航天", "航天", "卫星", "火箭", "星链"), ["SUB_COMMERCIAL_SPACE"]),
    (("低空", "无人机", "飞行汽车", "eVTOL"), ["SUB_LOW_ALTITUDE_EVTOL"]),
    (("军工", "国防", "航发", "海工", "舰船", "导弹"), ["SUB_DEFENSE_AERO"]),
    (("光模块", "CPO", "cpo", "光通信", "硅光", "算力硬件", "AI硬件", "ai硬件"), ["SUB_OPTICAL_CPO"]),
    (("光纤", "光缆"), ["SUB_FIBER_LASER_COMM"]),
    (("铜缆", "铜连接", "高速连接", "交换机", "通信"), ["SUB_HIGHSPEED_CONNECT_COPPER"]),
    (("PCB", "pcb", "覆铜板", "电子布", "玻璃基板"), ["SUB_PCB_CCL"]),
    (("液冷", "数据中心", "电源", "柴油发电", "柴发"), ["SUB_LIQUID_COOLING_DC_POWER"]),
    (("存储", "HBM", "hbm", "内存", "闪存", "DRAM"), ["SUB_MEMORY_CHIP"]),
    (("半导体设备", "光刻", "先进封装", "封装", "半导体材料", "半导体"), ["SUB_SEMI_EQUIP_MAT", "SUB_IC_DESIGN_SIC"]),
    (("国产算力", "华为算力", "昇腾", "算力租赁", "算力", "芯片", "国产替代", "GPU", "gpu"), ["SUB_AI_CHIP_COMPUTE"]),
    (("华为", "鸿蒙", "海思"), ["SUB_HUAWEI_ECO"]),
    (("DeepSeek", "Deepseek", "deepseek", "AI应用", "ai应用", "AI视频", "大模型", "人工智能", "智能体", "Sora", "软件", "AI", "ai"), ["SUB_AI_AGENT_SAAS"]),
    (("端侧", "消费电子", "果链", "苹果", "眼镜", "耳机", "手机"), ["SUB_CONSUMER_ELEC_APPLE"]),
    (("网安", "信创", "AI安全", "网络安全", "鸿蒙安全"), ["SUB_CYBERSEC_XINCHUANG"]),
    (("数据要素", "数字经济", "政务"), ["SUB_DATA_ELEMENT_DIGITAL"]),
    (("量子", "脑机"), ["SUB_QUANTUM_BCI"]),
    (("创新药", "减肥药", "医药", "制药", "生物"), ["SUB_INNOVATIVE_PHARMA"]),
    (("CXO", "cxo", "CRO"), ["SUB_CXO_LIFE_SCI"]),
    (("中药", "药房"), ["SUB_TCM_PHARMA_RETAIL"]),
    (("医疗", "器械"), ["SUB_MEDTECH_SERVICE"]),
    (("固态电池", "钠电池"), ["SUB_SOLID_STATE_BATTERY"]),
    (("锂电", "锂矿", "电池", "碳酸锂", "新能源"), ["SUB_LITHIUM_BATTERY"]),
    (("储能", "电网", "特高压", "虚拟电厂"), ["SUB_ENERGY_STORAGE_GRID"]),
    (("光伏", "钙钛矿"), ["SUB_SOLAR_PV"]),
    (("风电", "海风"), ["SUB_WIND_POWER"]),
    (("核电", "核聚变", "可控核"), ["SUB_NUCLEAR_FUSION"]),
    (("氢能", "燃料电池"), ["SUB_HYDROGEN_GREEN_FUEL"]),
    (("电力", "绿电", "热电", "火电", "水电", "煤炭"), ["SUB_COAL_THERMAL"]),
    (("化工", "磷化工", "氟化工", "涨价", "染料", "化肥", "钛白粉", "纯碱"), ["SUB_CHEMICAL_CYCLICAL"]),
    (("稀土", "小金属", "钨", "锑", "钴"), ["SUB_RAREEARTH_MINOR_METAL"]),
    (("黄金", "白银", "贵金属"), ["SUB_GOLD_PRECIOUS"]),
    (("有色", "铜", "铝"), ["SUB_COPPER_ALUMINUM"]),
    (("石油", "油气", "天然气", "油服"), ["SUB_OIL_GAS"]),
    (("传媒", "影视", "游戏", "短剧", "院线", "出版", "文化"), ["SUB_GAMING_MEDIA"]),
    (("旅游", "免税", "航空", "机场", "酒店", "冰雪"), ["SUB_TRAVEL_AVIATION"]),
    (("白酒", "酒"), ["SUB_BAIJIU"]),
    (("农业", "种业", "养殖", "生猪", "畜牧", "水产"), ["SUB_AGRI_HOG_SEED"]),
    (("大消费", "消费", "零售", "食品", "饮料", "百货", "商超", "零食", "宠物", "谷子"), ["SUB_FOOD_BEV_NEWCONSUME"]),
    (("家电", "家居", "服装", "纺织"), ["SUB_APPAREL_HOME_APPLIANCE"]),
    (("生育", "三胎", "养老", "母婴", "银发"), ["SUB_SILVER_ECONOMY"]),
    (("教育", "培训"), ["SUB_EDUCATION"]),
    (("券商", "金融科技", "互金", "数字货币", "稳定币", "跨境支付", "金融"), ["SUB_BROKER_FINTECH"]),
    (("银行", "高股息", "红利"), ["SUB_BANK_HIGH_DIVIDEND"]),
    (("保险", "多元金融"), ["SUB_INSURANCE"]),
    (("地产", "房地产", "城中村", "基建", "水泥", "建材"), ["SUB_REAL_ESTATE", "SUB_INFRA_CEMENT"]),
    (("汽车", "整车", "新能源车", "小米汽车"), ["SUB_EV_OEM"]),
    (("智驾", "无人驾驶", "自动驾驶"), ["SUB_AUTO_DRIVING"]),
    (("汽配", "零部件"), ["SUB_AUTO_PARTS"]),
    (("航运", "港口", "海运", "出海"), ["SUB_SHIPPING_EXPORT"]),
    (("物流", "快递"), ["SUB_EXPRESS_LOGISTICS"]),
    (("环保", "碳中和", "水务"), ["SUB_ENV_CARBON"]),
    (("机床", "工业母机", "自动化", "工控"), ["SUB_CNC_AUTOMATION"]),
    (("工程机械", "轨交", "轨道"), ["SUB_RAIL_MACHINERY"]),
    (("科技", "大科技", "科技线"), ["SUB_AI_CHIP_COMPUTE", "SUB_OPTICAL_CPO", "SUB_SEMI_EQUIP_MAT", "SUB_AI_AGENT_SAAS"]),
    (("并购", "国企改革", "央企"), ["SUB_SOE_MA"]),
    (("新材料", "PEEK", "碳纤维", "材料"), ["SUB_SPECIALTY_MATERIALS"]),
    (("MLCC", "被动元件", "电容"), ["SUB_MLCC_PASSIVE"]),
]


def map_raw_tgb_to_sub_themes(raw_name: str) -> tuple[list[str], bool]:
    """Return (mapped_sub_theme_ids, is_non_industry_sentiment)."""
    s = str(raw_name or "").strip()
    if not s:
        return [], True
    if s in KPL_TO_SUB:
        return list(KPL_TO_SUB[s]), False
    hits: list[str] = []
    for kws, subs in RAW_RULES:
        if any(kw in s for kw in kws):
            for sub in subs:
                if sub not in hits:
                    hits.append(sub)
            if len(hits) >= 2:
                break
    if hits:
        return hits, False
    is_non_ind = any(kw in s for kw in NON_INDUSTRY_KW)
    return [], is_non_ind

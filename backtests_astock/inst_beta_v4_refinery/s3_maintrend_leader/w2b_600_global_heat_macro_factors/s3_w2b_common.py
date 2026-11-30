#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_w2b_common.py
Shared low-RSS (<1.8 GB) utilities, strict PIT grid & raw builders, SW1/2/7-bucket mapper,
timestamp mappers, chunked rolling/ranking engines, and FactorCollector for
InstBeta V4 S3_MainTrendLeader Wave 2B (`V4-S3-W2B`).
ZERO akshare, ZERO yfinance, ZERO hk_daily, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
CNDB_DIR = DATA_DIR / "cn_hk_price_db"
US_DB_DIR = DATA_DIR / "us_price_db"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
PM_DIR = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127"

REFINERY_ROOT = SIM / "backtests_astock/inst_beta_v4_refinery"
NL_DIR = REFINERY_ROOT / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"
NL_SRC_DIR = REFINERY_ROOT / "nonlinear_u_shape_mine"
S1_W1_DIR = REFINERY_ROOT / "s1_policy_bottom/w1_data_and_events"
S3_ROOT = REFINERY_ROOT / "s3_maintrend_leader"
S3_W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
S3_W2B_DIR = S3_ROOT / "w2b_600_global_heat_macro_factors"

RAW_CACHE_FULL = S3_W2B_DIR / "_tmp_raw_full"
TMP_SLICE_DIR = S3_W2B_DIR / "_tmp_eval_slices"
TOP60_CACHE_DIR = S3_W2B_DIR / "_cache/w2b_top60_factors"
S3_SHARED_TOP60 = S3_ROOT / "_cache/w2b_top60_factors"

EVAL_START = "2016-01-04"
EVAL_END = "2026-11-26"
COST_RT = 0.0030
REBAL_STEP = 5
AMT20_FLOOR_YUAN = 2.0e8

BUCKETS = [
    {
        "id": 0, "code": "B1_TECH_SEMI", "name_zh": "科技半导体",
        "etfs": ["SOXX", "SMH", "XLK", "IGV", "SKYY", "CIBR", "HACK", "EWT", "EWY"],
        "commodities": [], "macro_anchor": "QQQ",
        "sw1_list": ["电子", "计算机", "通信", "传媒"],
    },
    {
        "id": 1, "code": "B2_PHARMA_MED", "name_zh": "医药医疗",
        "etfs": ["XBI", "IBB", "XLV", "ARKG"],
        "commodities": [], "macro_anchor": "SPY",
        "sw1_list": ["医药生物", "美容护理"],
    },
    {
        "id": 2, "code": "B3_NEW_ENERGY_GRID", "name_zh": "新能源与电网电力",
        "etfs": ["TAN", "ICLN", "QCLN", "LIT", "XLU", "NLR", "URA"],
        "commodities": ["HG_F", "CL_F"], "macro_anchor": "DFII10",
        "sw1_list": ["电力设备", "公用事业", "环保"],
    },
    {
        "id": 3, "code": "B4_METALS_OIL_CHEM", "name_zh": "黄金铜有色与油气资源",
        "etfs": ["GLD", "GDX", "SLV", "SIL", "COPX", "CPER", "PICK", "REMX", "XLE", "XOP", "OIH", "XLB", "DBC"],
        "commodities": ["GC_F", "SI_F", "HG_F", "ALI_F", "CL_F", "BZ_F", "NG_F"], "macro_anchor": "DX-Y_NYB",
        "sw1_list": ["有色金属", "石油石化", "基础化工", "煤炭", "钢铁"],
    },
    {
        "id": 4, "code": "B5_IND_DEFENSE_HOUSING", "name_zh": "工业制造国防与基建地产链",
        "etfs": ["XLI", "ITA", "PPA", "ROBO", "IYT", "XHB", "ITB", "JETS"],
        "commodities": ["HG_F", "ALI_F"], "macro_anchor": "IWM",
        "sw1_list": ["机械设备", "国防军工", "汽车", "交通运输", "建筑材料", "建筑装饰"],
    },
    {
        "id": 5, "code": "B6_CONSUMER_AGRI", "name_zh": "消费零售与农牧",
        "etfs": ["XLY", "XLP", "XRT", "DBA", "KWEB", "FXI"],
        "commodities": ["ZC_F", "ZS_F", "ZW_F", "LE_F", "HE_F"], "macro_anchor": "DEXCHUS",
        "sw1_list": ["食品饮料", "家用电器", "商贸零售", "社会服务", "纺织服饰", "轻工制造", "农林牧渔"],
    },
    {
        "id": 6, "code": "B7_FIN_VALUE_REIT", "name_zh": "金融银行与红利低波",
        "etfs": ["XLF", "KBE", "KRE", "VNQ", "IYR", "IWD", "USMV", "QUAL", "VLUE", "TLT", "HYG"],
        "commodities": [], "macro_anchor": "T10Y2Y",
        "sw1_list": ["银行", "非银金融", "房地产", "综合"],
    },
]
SW1_TO_BKT = {s1: b["id"] for b in BUCKETS for s1 in b["sw1_list"]}

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
    "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
    "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}

TOP_INST_BROKERS: frozenset[str] = frozenset({
    "中信证券", "中金公司", "华泰证券", "广发证券", "国泰君安", "海通证券",
    "招商证券", "申万宏源", "兴业证券", "长江证券", "东吴证券", "民生证券",
    "国信证券", "中信建投", "浙商证券", "天风证券", "开源证券", "国金证券",
})

IND_TO_SW2_ALIASES: dict[str, list[str]] = {
    "银行Ⅱ": ["国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ"],
    "银行": ["国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ"],
    "材料行业": ["金属新材料", "非金属材料Ⅱ"],
    "电子元件": ["元件", "半导体"],
    "商业百货": ["一般零售"],
    "输配电气": ["电网设备", "其他电源设备Ⅱ"],
    "医药制造": ["化学制药", "生物制品"],
    "汽车行业": ["乘用车", "汽车零部件"],
    "汽车整车": ["乘用车", "商用车"],
    "化工行业": ["化学制品", "化学原料"],
    "机械行业": ["通用设备", "专用设备"],
    "券商信托": ["证券Ⅱ", "多元金融"],
    "互联网服务": ["IT服务Ⅱ", "软件开发"],
    "软件服务": ["软件开发", "IT服务Ⅱ"],
    "通讯行业": ["通信设备", "通信服务"],
    "家用轻工": ["家居用品", "造纸"],
    "电源设备": ["其他电源设备Ⅱ", "电池"],
    "化纤行业": ["化学纤维"],
    "物流行业": ["物流"],
    "交运物流": ["物流"],
    "文化传媒": ["影视院线", "广告营销", "游戏Ⅱ"],
    "旅游酒店": ["旅游及景区", "酒店餐饮"],
    "电力行业": ["电力"],
    "工程建设": ["专业工程", "基础建设"],
    "水泥建材": ["水泥", "装修建材"],
    "石油行业": ["油气开采Ⅱ", "炼化及贸易"],
    "保险": ["保险Ⅱ"],
    "煤炭行业": ["煤炭开采"],
    "酿酒行业": ["白酒Ⅱ", "非白酒"],
    "家电行业": ["白色家电", "黑色家电", "小家电"],
    "食品饮料": ["食品加工", "饮料乳品"],
    "房地产": ["房地产开发"],
    "纺织服装": ["纺织制造", "服装家纺"],
    "航天航空": ["航空装备Ⅱ", "航天装备Ⅱ"],
}

SW2_TO_SUBTHEMES: dict[str, list[str]] = {
    "半导体": ["SUB_SEMI_EQUIP_MAT", "SUB_MEMORY_CHIP", "SUB_AI_CHIP_COMPUTE", "SUB_IC_DESIGN_SIC"],
    "电子化学品Ⅱ": ["SUB_SEMI_EQUIP_MAT"],
    "元件": ["SUB_PCB_CCL", "SUB_MLCC_PASSIVE"],
    "消费电子": ["SUB_CONSUMER_ELEC_APPLE"],
    "光学光电子": ["SUB_CONSUMER_ELEC_APPLE", "SUB_MLCC_PASSIVE"],
    "其他电子Ⅱ": ["SUB_CONSUMER_ELEC_APPLE", "SUB_SEMI_EQUIP_MAT"],
    "通信设备": ["SUB_OPTICAL_CPO", "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_FIBER_LASER_COMM"],
    "通信服务": ["SUB_DATA_ELEMENT_DIGITAL", "SUB_OPTICAL_CPO"],
    "计算机设备": ["SUB_AI_CHIP_COMPUTE", "SUB_CYBERSEC_XINCHUANG"],
    "软件开发": ["SUB_AI_AGENT_SAAS", "SUB_CYBERSEC_XINCHUANG", "SUB_HUAWEI_ECO"],
    "IT服务Ⅱ": ["SUB_DATA_ELEMENT_DIGITAL", "SUB_HUAWEI_ECO", "SUB_AI_AGENT_SAAS"],
    "证券Ⅱ": ["SUB_BROKER_FINTECH"],
    "多元金融": ["SUB_BROKER_FINTECH", "SUB_INSURANCE"],
    "保险Ⅱ": ["SUB_INSURANCE"],
    "国有大型银行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "股份制银行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "城商行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "农商行Ⅱ": ["SUB_BANK_HIGH_DIVIDEND"],
    "电池": ["SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY"],
    "能源金属": ["SUB_LITHIUM_BATTERY"],
    "光伏设备": ["SUB_SOLAR_PV"],
    "风电设备": ["SUB_WIND_POWER"],
    "电网设备": ["SUB_ENERGY_STORAGE_GRID"],
    "其他电源设备Ⅱ": ["SUB_LIQUID_COOLING_DC_POWER", "SUB_ENERGY_STORAGE_GRID"],
    "电机Ⅱ": ["SUB_HUMANOID_ROBOT"],
    "自动化设备": ["SUB_HUMANOID_ROBOT", "SUB_CNC_AUTOMATION"],
    "通用设备": ["SUB_LIQUID_COOLING_DC_POWER", "SUB_CNC_AUTOMATION"],
    "专用设备": ["SUB_SEMI_EQUIP_MAT", "SUB_CNC_AUTOMATION"],
    "轨交设备Ⅱ": ["SUB_RAIL_MACHINERY"],
    "工程机械": ["SUB_RAIL_MACHINERY"],
    "航天装备Ⅱ": ["SUB_COMMERCIAL_SPACE", "SUB_DEFENSE_AERO"],
    "航空装备Ⅱ": ["SUB_LOW_ALTITUDE_EVTOL", "SUB_DEFENSE_AERO"],
    "航海装备Ⅱ": ["SUB_DEFENSE_AERO"],
    "军工电子Ⅱ": ["SUB_DEFENSE_AERO", "SUB_COMMERCIAL_SPACE"],
    "地面兵装Ⅱ": ["SUB_DEFENSE_AERO"],
    "乘用车": ["SUB_EV_OEM"],
    "商用车": ["SUB_EV_OEM"],
    "汽车零部件": ["SUB_AUTO_PARTS", "SUB_AUTO_DRIVING"],
    "汽车服务": ["SUB_AUTO_DRIVING"],
    "化学制药": ["SUB_INNOVATIVE_PHARMA"],
    "生物制品": ["SUB_INNOVATIVE_PHARMA"],
    "医疗服务": ["SUB_CXO_LIFE_SCI", "SUB_MEDTECH_SERVICE"],
    "医疗器械": ["SUB_MEDTECH_SERVICE"],
    "中药Ⅱ": ["SUB_TCM_PHARMA_RETAIL"],
    "医药商业": ["SUB_TCM_PHARMA_RETAIL"],
    "白酒Ⅱ": ["SUB_BAIJIU"],
    "非白酒": ["SUB_FOOD_BEV_NEWCONSUME"],
    "饮料乳品": ["SUB_FOOD_BEV_NEWCONSUME"],
    "食品加工": ["SUB_FOOD_BEV_NEWCONSUME"],
    "休闲食品": ["SUB_FOOD_BEV_NEWCONSUME"],
    "调味发酵品Ⅱ": ["SUB_FOOD_BEV_NEWCONSUME"],
    "养殖业": ["SUB_AGRI_HOG_SEED"],
    "种植业": ["SUB_AGRI_HOG_SEED"],
    "饲料": ["SUB_AGRI_HOG_SEED"],
    "动物保健Ⅱ": ["SUB_AGRI_HOG_SEED"],
    "农产品加工": ["SUB_AGRI_HOG_SEED"],
    "房地产开发": ["SUB_REAL_ESTATE"],
    "房地产服务": ["SUB_REAL_ESTATE"],
    "基础建设": ["SUB_INFRA_CEMENT", "SUB_SOE_MA"],
    "专业工程": ["SUB_INFRA_CEMENT"],
    "水泥": ["SUB_INFRA_CEMENT"],
    "玻璃玻纤": ["SUB_INFRA_CEMENT"],
    "装修建材": ["SUB_INFRA_CEMENT"],
    "装修装饰Ⅱ": ["SUB_REAL_ESTATE", "SUB_INFRA_CEMENT"],
    "油气开采Ⅱ": ["SUB_OIL_GAS"],
    "油服工程": ["SUB_OIL_GAS"],
    "炼化及贸易": ["SUB_OIL_GAS"],
    "燃气Ⅱ": ["SUB_OIL_GAS"],
    "煤炭开采": ["SUB_COAL_THERMAL"],
    "焦炭Ⅱ": ["SUB_COAL_THERMAL"],
    "电力": ["SUB_COAL_THERMAL", "SUB_NUCLEAR_FUSION"],
    "工业金属": ["SUB_COPPER_ALUMINUM"],
    "贵金属": ["SUB_GOLD_PRECIOUS"],
    "小金属": ["SUB_RAREEARTH_MINOR_METAL"],
    "金属新材料": ["SUB_RAREEARTH_MINOR_METAL", "SUB_SPECIALTY_MATERIALS"],
    "化学制品": ["SUB_CHEMICAL_CYCLICAL"],
    "化学原料": ["SUB_CHEMICAL_CYCLICAL"],
    "农化制品": ["SUB_CHEMICAL_CYCLICAL"],
    "化学纤维": ["SUB_CHEMICAL_CYCLICAL"],
    "塑料": ["SUB_SPECIALTY_MATERIALS"],
    "非金属材料Ⅱ": ["SUB_SPECIALTY_MATERIALS"],
    "游戏Ⅱ": ["SUB_GAMING_MEDIA"],
    "影视院线": ["SUB_GAMING_MEDIA"],
    "广告营销": ["SUB_GAMING_MEDIA", "SUB_AI_AGENT_SAAS"],
    "出版": ["SUB_GAMING_MEDIA", "SUB_EDUCATION"],
    "数字媒体": ["SUB_GAMING_MEDIA"],
    "教育": ["SUB_EDUCATION"],
    "旅游及景区": ["SUB_TRAVEL_AVIATION"],
    "旅游零售Ⅱ": ["SUB_TRAVEL_AVIATION"],
    "航空机场": ["SUB_TRAVEL_AVIATION"],
    "酒店餐饮": ["SUB_TRAVEL_AVIATION"],
    "航运港口": ["SUB_SHIPPING_EXPORT"],
    "物流": ["SUB_EXPRESS_LOGISTICS"],
    "互联网电商": ["SUB_SHIPPING_EXPORT"],
    "白色家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "黑色家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "小家电": ["SUB_APPAREL_HOME_APPLIANCE"],
    "厨卫电器": ["SUB_APPAREL_HOME_APPLIANCE"],
    "家电零部件Ⅱ": ["SUB_APPAREL_HOME_APPLIANCE"],
    "家居用品": ["SUB_APPAREL_HOME_APPLIANCE"],
    "服装家纺": ["SUB_APPAREL_HOME_APPLIANCE"],
    "纺织制造": ["SUB_APPAREL_HOME_APPLIANCE"],
    "环境治理": ["SUB_ENV_CARBON"],
    "环保设备Ⅱ": ["SUB_ENV_CARBON"],
    "综合Ⅱ": ["SUB_SOE_MA"],
}

SUBTHEME_KW_PATTERNS: list[tuple[str, str]] = [
    ("SUB_OPTICAL_CPO", r"光模块|CPO|硅光|800G|1\.6T|光芯片|OCS|光引擎"),
    ("SUB_PCB_CCL", r"PCB|印制电路板|覆铜板|HDI|IC载板|M8|电子布"),
    ("SUB_MLCC_PASSIVE", r"MLCC|被动元件|钽电容|薄膜电容|电感"),
    ("SUB_LIQUID_COOLING_DC_POWER", r"液冷|CDU|HVDC|数据中心电源|服务器电源|BBU|柴发"),
    ("SUB_AI_CHIP_COMPUTE", r"AI芯片|算力芯片|GPU|NPU|昇腾|智算|AI服务器|算力租赁"),
    ("SUB_SEMI_EQUIP_MAT", r"光刻机|光刻胶|刻蚀|薄膜沉积|抛光液|电子特气|先进封装|CoWoS|靶材"),
    ("SUB_MEMORY_CHIP", r"存储芯片|HBM|DRAM|NAND|DDR5|闪存|SSD|NOR Flash"),
    ("SUB_IC_DESIGN_SIC", r"模拟芯片|IGBT|碳化硅|SiC|氮化镓|GaN|晶圆代工|MCU"),
    ("SUB_CONSUMER_ELEC_APPLE", r"果链|AI手机|AIPC|折叠屏|AI眼镜|MR|消费电子"),
    ("SUB_HUMANOID_ROBOT", r"人形机器人|具身智能|灵巧手|行星滚柱丝杠|谐波减速器|空心杯电机"),
    ("SUB_AI_AGENT_SAAS", r"大模型|AI应用|AIGC|智能体|AI Agent|DeepSeek|多模态|ERP|工业软件"),
    ("SUB_HIGHSPEED_CONNECT_COPPER", r"高速铜缆|铜连接|AEC|高速连接器|交换机|SerDes"),
    ("SUB_COMMERCIAL_SPACE", r"商业航天|卫星互联网|低轨卫星|火箭|星链|卫星制造|卫星载荷"),
    ("SUB_LOW_ALTITUDE_EVTOL", r"低空经济|eVTOL|飞行汽车|无人机|通用航空"),
    ("SUB_DEFENSE_AERO", r"航空发动机|航发|军工|导弹|雷达|北斗|舰船"),
    ("SUB_EV_OEM", r"新能源汽车|整车|乘用车|电动车|造车新势力|插混"),
    ("SUB_AUTO_DRIVING", r"智能驾驶|自动驾驶|NOA|激光雷达|毫米波雷达|域控制器|线控底盘|智能座舱"),
    ("SUB_LITHIUM_BATTERY", r"动力电池|锂电池|碳酸锂|磷酸铁锂|三元正极|隔膜|电解液|负极材料"),
    ("SUB_SOLID_STATE_BATTERY", r"固态电池|半固态|硫化物电解质|钠离子电池|钠电池"),
    ("SUB_ENERGY_STORAGE_GRID", r"储能|逆变器|PCS|特高压|智能电网|变压器|虚拟电厂"),
    ("SUB_SOLAR_PV", r"光伏|多晶硅|硅片|TOPCon|HJT|BC电池|钙钛矿|光伏胶膜"),
    ("SUB_WIND_POWER", r"风电|海上风电|海缆|塔筒|风电整机|风电叶片"),
    ("SUB_NUCLEAR_FUSION", r"核电|核电机组|SMR|核聚变|托卡马克|超导磁体"),
    ("SUB_HYDROGEN_GREEN_FUEL", r"氢能|绿氢|电解槽|燃料电池|绿氨|绿色甲醇|SAF"),
    ("SUB_OIL_GAS", r"原油|天然气|LNG|页岩油|油服|炼化"),
    ("SUB_COAL_THERMAL", r"动力煤|焦煤|煤电|火电|水电|绿电|容量电价"),
    ("SUB_COPPER_ALUMINUM", r"铜矿|电解铜|电解铝|氧化铝|工业金属"),
    ("SUB_GOLD_PRECIOUS", r"黄金矿|矿产金|金矿|白银|贵金属"),
    ("SUB_RAREEARTH_MINOR_METAL", r"稀土|钕铁硼|永磁|钨|钼|锑|锗|镓|钛"),
    ("SUB_CHEMICAL_CYCLICAL", r"MDI|TDI|纯碱|烧碱|钛白粉|制冷剂|磷化工|钾肥|涤纶|氨纶"),
    ("SUB_SPECIALTY_MATERIALS", r"PEEK|碳纤维|芳纶|聚酰亚胺|石英砂|气凝胶|OLED材料"),
    ("SUB_INNOVATIVE_PHARMA", r"创新药|ADC|双抗|PD-1|GLP-1|减肥药|CAR-T|License-out"),
    ("SUB_CXO_LIFE_SCI", r"CXO|CRO|CDMO|基因测序|合成生物学|培养基"),
    ("SUB_TCM_PHARMA_RETAIL", r"中药|中成药|配方颗粒|连锁药店|医药流通"),
    ("SUB_MEDTECH_SERVICE", r"医疗器械|医学影像|内窥镜|IVD|体外诊断|手术机器人|高值耗材"),
    ("SUB_BAIJIU", r"白酒|酱香|浓香|原浆|茅台"),
    ("SUB_FOOD_BEV_NEWCONSUME", r"乳制品|啤酒|调味品|量贩零食|宠物食品|潮玩|盲盒"),
    ("SUB_AGRI_HOG_SEED", r"生猪养殖|能繁母猪|白羽肉鸡|动物疫苗|转基因|生物育种"),
    ("SUB_BANK_HIGH_DIVIDEND", r"净息差|核心一级资本|高股息|红利|分红率|破净"),
    ("SUB_BROKER_FINTECH", r"证券经纪|两融|投行|互换便利|SFISF|金融科技|跨境支付|数字货币"),
    ("SUB_INSURANCE", r"寿险|财险|NBV|新业务价值|内含价值|险资"),
    ("SUB_REAL_ESTATE", r"房地产|保交楼|城中村|拿地|土拍|物业管理"),
    ("SUB_INFRA_CEMENT", r"基建|水利工程|水泥|玻璃纤维|玻纤|防水材料|管网"),
    ("SUB_SHIPPING_EXPORT", r"航运|集运|油运|散货|港口|跨境电商|海外仓"),
    ("SUB_TRAVEL_AVIATION", r"免税|景区|酒店|民航|航线|机场吞吐"),
    ("SUB_APPAREL_HOME_APPLIANCE", r"空调|冰箱|洗衣机|以旧换新|扫地机器人|定制家居|纺织服装"),
    ("SUB_GAMING_MEDIA", r"游戏版号|手游|短剧|微短剧|电影|院线|AI营销"),
    ("SUB_AUTO_PARTS", r"一体化压铸|热管理|汽车座椅|空气悬架|轮胎|汽配"),
    ("SUB_QUANTUM_BCI", r"量子计算|量子通信|脑机接口|BCI|超导量子"),
    ("SUB_SILVER_ECONOMY", r"银发经济|养老|适老化|辅助生殖|母婴"),
    ("SUB_DATA_ELEMENT_DIGITAL", r"数据要素|数据资产|公共数据|政务IT|数字经济|东数西算"),
    ("SUB_CYBERSEC_XINCHUANG", r"网络安全|商用密码|信创|国产操作系统|国产数据库|鸿蒙PC|自主可控"),
    ("SUB_CNC_AUTOMATION", r"工业母机|数控机床|PLC|伺服|变频器|工控|科学仪器"),
    ("SUB_RAIL_MACHINERY", r"挖掘机|起重机|叉车|盾构机|高铁|轨道交通"),
    ("SUB_ENV_CARBON", r"污水处理|固废|垃圾焚烧|CCER|碳中和|再生资源"),
    ("SUB_HUAWEI_ECO", r"鸿蒙|HarmonyOS|华为海思|昇腾|乾崑|盘古大模型"),
    ("SUB_SOE_MA", r"并购重组|市值管理|一利五率|资产注入|央企改革"),
    ("SUB_EXPRESS_LOGISTICS", r"快递|物流|冷链|即时配送|供应链"),
    ("SUB_EDUCATION", r"职业教育|AI教育|教育信息化|教培"),
    ("SUB_FIBER_LASER_COMM", r"光纤光缆|空芯光纤|激光通信|海底光缆|相干光"),
]

CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "芯片": ("芯片", "半导体", "集成电路", "晶圆", "封装", "光刻", "存储", "MCU", "FPGA"),
    "半导体": ("半导体", "芯片", "集成电路", "硅片", "光刻", "刻蚀", "电子特气"),
    "人工智能": ("人工智能", "AI", "算力", "大模型", "服务器", "软件", "智能", "算法"),
    "算力": ("算力", "服务器", "光模块", "光通信", "液冷", "交换机", "数据中心", "IDC"),
    "光模块": ("光模块", "光通信", "光器件", "CPO", "硅光", "光芯片"),
    "机器人": ("机器人", "减速器", "伺服", "电机", "丝杠", "传感器", "自动化", "工控"),
    "人形机器人": ("机器人", "减速器", "电机", "丝杠", "传感器", "执行器", "自动化"),
    "锂电池": ("锂电", "电池", "正极", "负极", "隔膜", "电解液", "锂", "储能"),
    "固态电池": ("电池", "电解质", "锂电", "正极", "负极", "储能"),
    "光伏": ("光伏", "组件", "硅料", "硅片", "电池片", "逆变器", "胶膜", "太阳能"),
    "储能": ("储能", "逆变器", "PCS", "电池", "电网", "变流器"),
    "汽车零部件": ("汽车", "零部件", "汽配", "压铸", "底盘", "座椅", "热管理", "轮毂", "变速"),
    "新能源汽车": ("新能源", "汽车", "电驱", "电池", "充电", "热管理", "零部件"),
    "无人驾驶": ("智能驾驶", "自动驾驶", "雷达", "域控", "车联网", "汽车电子", "传感器"),
    "医药": ("医药", "制药", "药", "制剂", "原料药", "生物", "医疗", "器械", "CXO"),
    "创新药": ("创新药", "生物药", "单抗", "制剂", "制药", "医药", "研发"),
    "医疗器械": ("医疗器械", "器械", "影像", "诊断", "IVD", "耗材", "手术"),
    "军工": ("军工", "航空", "航天", "雷达", "导弹", "舰船", "防务", "兵器"),
    "商业航天": ("航天", "卫星", "火箭", "雷达", "通信", "军工"),
    "低空经济": ("航空", "无人机", "通航", "飞控", "雷达", "碳纤维"),
    "消费电子": ("消费电子", "声学", "光学", "模组", "精密结构", "PCB", "电路板", "触控"),
    "PCB": ("PCB", "印制电路板", "覆铜板", "电路板", "载板"),
    "液冷": ("液冷", "散热", "温控", "热管理", "服务器", "冷板"),
    "化工": ("化工", "化学", "树脂", "材料", "聚氨酯", "制冷剂", "助剂", "新材料"),
    "稀土": ("稀土", "永磁", "磁材", "钕铁硼", "小金属"),
    "黄金": ("黄金", "矿产金", "金矿", "贵金属"),
    "铜": ("铜", "铜矿", "电解铜", "有色"),
    "数据要素": ("数据", "政务", "信息化", "大数据", "软件", "云"),
    "信创": ("信创", "操作系统", "数据库", "网络安全", "国产", "软件"),
    "华为": ("鸿蒙", "算力", "通信", "服务器", "消费电子", "软件", "ICT"),
    "游戏": ("游戏", "手游", "页游", "互动娱乐", "传媒"),
    "电网": ("电网", "特高压", "变压器", "开关", "电力设备", "继电保护"),
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1780.0) -> float:
    assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
    assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance"
    mb = rss_mb()
    if mb > limit_mb:
        gc.collect()
        mb = rss_mb()
    if mb >= limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB exceeded {limit_mb:.1f} MB at [{tag}]")
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    return mb


def sqlite_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def match_concept_to_products(concept_name: str, prods: list[tuple[str, float]]) -> float:
    if not concept_name or not prods:
        return 0.0
    cn = str(concept_name).strip()
    for suf in ("概念", "板块", "题材", "产业链", "指数", "Ⅱ", "Ⅲ"):
        if cn.endswith(suf) and len(cn) > len(suf) + 1:
            cn = cn[: -len(suf)]
    kws: list[str] = [cn] if len(cn) >= 2 else []
    for key, syn in CONCEPT_SYNONYMS.items():
        if key in concept_name or cn in key:
            kws.extend(syn)
    seen_kw, seen_set = [], set()
    for k in kws:
        if len(k) >= 2 and k not in seen_set:
            seen_set.add(k)
            seen_kw.append(k)
    matched = 0.0
    for p_name, p_pct in prods:
        if not p_name or not np.isfinite(p_pct) or p_pct <= 0.0:
            continue
        ps = str(p_name)
        hit = any(k in ps for k in seen_kw)
        if not hit and len(cn) >= 4:
            hit = any(cn[i : i + 2] in ps for i in range(0, len(cn) - 1))
        if hit:
            matched += float(p_pct)
    return float(min(1.0, matched))


def resolve_universe_coords() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check s3_maintrend_leader/_cache/w2a_top60_factors/ first; fallback to NL_DIR (2647 x 5828)."""
    w2a_cache = S3_ROOT / "_cache/w2a_top60_factors"
    if (w2a_cache / "dates.npy").exists() and (w2a_cache / "codes.npy").exists():
        d_ev = np.array([str(x)[:10] for x in np.load(w2a_cache / "dates.npy", allow_pickle=True)], dtype="<U10")
        codes = np.array([str(x).zfill(6) for x in np.load(w2a_cache / "codes.npy", allow_pickle=True)], dtype="<U6")
        if (w2a_cache / "tickers.npy").exists():
            tickers = np.array([str(x) for x in np.load(w2a_cache / "tickers.npy", allow_pickle=True)], dtype="<U12")
        else:
            nl_tk = np.array([str(x) for x in np.load(NL_DIR / "tickers.npy", allow_pickle=True)], dtype="<U12")
            c_map = {t[:6]: t for t in nl_tk}
            tickers = np.array([c_map[c] for c in codes], dtype="<U12")
        return d_ev, codes, tickers

    d_ev = np.array([str(x)[:10] for x in np.load(NL_DIR / "dates_ev.npy", allow_pickle=True)], dtype="<U10")
    codes = np.array([str(x).zfill(6) for x in np.load(NL_DIR / "codes.npy", allow_pickle=True)], dtype="<U6")
    tickers = np.array([str(x) for x in np.load(NL_DIR / "tickers.npy", allow_pickle=True)], dtype="<U12")
    return d_ev, codes, tickers


def load_raw_ctx(raw_dir: Path) -> dict:
    meta = json.loads((raw_dir / "ctx_meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(raw_dir / "dates_all.npy", allow_pickle=False)
    dates_ev = np.load(raw_dir / "dates_ev.npy", allow_pickle=False)
    codes = np.load(raw_dir / "codes.npy", allow_pickle=False)
    tickers = np.load(raw_dir / "tickers.npy", allow_pickle=False)
    sw_vocab = json.loads((raw_dir / "sw_vocab.json").read_text(encoding="utf-8"))
    return {
        "raw_dir": raw_dir,
        "cutoff": meta["cutoff"],
        "is_truncated": bool(meta["is_truncated"]),
        "i16": int(meta["i16"]),
        "i21_ev": int(meta["i21_ev"]),
        "T_all": int(len(dates_all)),
        "T_ev": int(len(dates_ev)),
        "N": int(len(codes)),
        "dates_all": dates_all,
        "dates_ev": dates_ev,
        "codes": codes,
        "tickers": tickers,
        "sw_vocab": sw_vocab,
        "c6_to_j": {str(c): j for j, c in enumerate(codes)},
        "tk_to_j": {str(t): j for j, t in enumerate(tickers)},
        "d_all_to_i": {str(d): i for i, d in enumerate(dates_all)},
        "d_ev_to_i": {str(d): i for i, d in enumerate(dates_ev)},
    }


def load_arr(ctx: dict, name: str, eval_only: bool = True, out_idx: np.ndarray | None = None, start_ev: int | None = None) -> np.ndarray:
    mm = np.load(ctx["raw_dir"] / f"{name}.npy", mmap_mode="r")
    if mm.shape[0] == ctx["T_ev"]:
        if out_idx is not None:
            return np.array(mm[out_idx], copy=True)
        if start_ev is not None:
            return np.array(mm[max(0, start_ev):], copy=True)
        return np.array(mm, copy=True)
    # Full (T_all, N) array
    i16 = ctx["i16"]
    if out_idx is not None:
        return np.array(mm[i16 + out_idx], copy=True)
    r0 = max(0, i16 + start_ev) if start_ev is not None else (i16 if eval_only else 0)
    return np.array(mm[r0:], copy=True)


def lag_mat(arr: np.ndarray, k: int, fill_val: float = np.nan) -> np.ndarray:
    out = np.full_like(arr, fill_val)
    if k == 0:
        return arr.copy()
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def rolling_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    k = min(w, T)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sub = arr[:, c0:c1]
        fin = np.isfinite(sub)
        vals = np.where(fin, sub, 0.0)
        cs_v = np.empty((T + 1, c1 - c0), dtype=np.float64)
        cs_n = np.empty((T + 1, c1 - c0), dtype=np.int32)
        cs_v[0] = 0.0
        cs_n[0] = 0
        np.cumsum(vals, axis=0, out=cs_v[1:])
        np.cumsum(fin, axis=0, out=cs_n[1:])
        sv = np.empty((T, c1 - c0), dtype=np.float64)
        sn = np.empty((T, c1 - c0), dtype=np.int32)
        sv[:k] = cs_v[1 : k + 1]
        sn[:k] = cs_n[1 : k + 1]
        if T > w:
            sv[w:] = cs_v[w + 1 :] - cs_v[1 : T - w + 1]
            sn[w:] = cs_n[w + 1 :] - cs_n[1 : T - w + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(sn >= mp, sv / np.maximum(sn, 1), np.nan).astype(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    if min_p == 1 and not np.isnan(arr).any():
        T, N = arr.shape
        out = np.empty((T, N), dtype=np.float32)
        k = min(w, T)
        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            cs = np.empty((T + 1, c1 - c0), dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(arr[:, c0:c1], axis=0, out=cs[1:])
            out[:k, c0:c1] = cs[1 : k + 1]
            if T > w:
                out[w:, c0:c1] = cs[w + 1 :] - cs[1 : T - w + 1]
        return out
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 400):
        c1 = min(N, c0 + 400)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).sum().to_numpy(np.float32)
    return out


def rolling_std(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(2, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 300):
        c1 = min(N, c0 + 300)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).std(ddof=1).to_numpy(np.float32)
    return out


def rolling_max(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 300):
        c1 = min(N, c0 + 300)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).max().to_numpy(np.float32)
    return out


def rolling_min(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 2) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 300):
        c1 = min(N, c0 + 300)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).min().to_numpy(np.float32)
    return out


def rolling_rank_pct(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(5, w // 3) if min_p is None else min_p
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    for c0 in range(0, N, 250):
        c1 = min(N, c0 + 250)
        out[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).rolling(w, min_periods=mp).rank(pct=True).to_numpy(np.float32)
    return out


def cs_rank_pct(mat: np.ndarray, active_mask: np.ndarray, min_n: int = 12) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]))
        k = len(cols)
        if k >= min_n:
            out[t, cols] = (rankdata(mat[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def grouped_rank_pct_vec(g: np.ndarray, v: np.ndarray, min_peers: int = 3) -> np.ndarray:
    n = len(v)
    res = np.full(n, np.nan, dtype=np.float32)
    if n < min_peers:
        return res
    ord_idx = np.lexsort((v, g))
    gs = g[ord_idx]
    vs = v[ord_idx]
    g_brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    g_starts = np.concatenate(([0], g_brk))
    g_ends = np.concatenate((g_brk, [n]))
    g_lens = g_ends - g_starts
    g_id = np.repeat(np.arange(len(g_starts)), g_lens)
    elem_glen = g_lens[g_id]
    elem_gstart = g_starts[g_id]
    ord_rank = (np.arange(n, dtype=np.float64) - elem_gstart) + 1.0
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (gs[1:] == gs[:-1]) & (vs[1:] == vs[:-1])
    if np.any(same_prev):
        tie_starts = np.flatnonzero(~same_prev)
        tie_ends = np.concatenate((tie_starts[1:], [n]))
        cs = np.concatenate(([0.0], np.cumsum(ord_rank)))
        tie_means = (cs[tie_ends] - cs[tie_starts]) / (tie_ends - tie_starts)
        avg_rank = np.repeat(tie_means, tie_ends - tie_starts)
    else:
        avg_rank = ord_rank
    pct = np.where(elem_glen >= min_peers, avg_rank / elem_glen, np.nan).astype(np.float32)
    res[ord_idx] = pct
    return res


def within_group_rank_pct(mat: np.ndarray, grp_mat: np.ndarray, active_mask: np.ndarray, unk_id: int = -1, min_peers: int = 3) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (grp_mat[t] >= 0) & (grp_mat[t] != unk_id))
        if len(cols) >= min_peers:
            out[t, cols] = grouped_rank_pct_vec(grp_mat[t, cols].astype(np.int32), mat[t, cols].astype(np.float64), min_peers=min_peers)
    return out


def within_group_rel_diff(mat: np.ndarray, grp_mat: np.ndarray, active_mask: np.ndarray, unk_id: int = -1, n_grp: int = 200) -> np.ndarray:
    T, N = mat.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        cols = np.flatnonzero(active_mask[t] & np.isfinite(mat[t]) & (grp_mat[t] >= 0) & (grp_mat[t] != unk_id))
        if len(cols) < 5:
            continue
        g = grp_mat[t, cols].astype(np.int32)
        v = mat[t, cols].astype(np.float64)
        cnt = np.bincount(g, minlength=n_grp)
        sums = np.bincount(g, weights=v, minlength=n_grp)
        means = np.where(cnt >= 3, sums / np.maximum(cnt, 1), np.nan)
        out[t, cols] = (v - means[g]).astype(np.float32)
    return out


def map_pub_dt_to_idx(pub_arr: np.ndarray, cal_dates: np.ndarray, hhmmss: str = "15:00:00") -> np.ndarray:
    """Strictly PIT alignment: <= hhmmss on trading day -> T, else T+1."""
    n = len(pub_arr)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    s = pd.Series(pub_arr, dtype="string").fillna("")
    d_part = s.str.slice(0, 10).to_numpy(dtype=str)
    t_part = s.str.slice(11, 19).fillna("00:00:00").to_numpy(dtype=str)
    t_part = np.where(np.char.str_len(t_part) < 5, "00:00:00", t_part)
    pos_left = np.searchsorted(cal_dates, d_part, side="left")
    pos_right = np.searchsorted(cal_dates, d_part, side="right")
    n_cal = len(cal_dates)
    is_trd = (pos_left < n_cal) & (cal_dates[np.minimum(pos_left, n_cal - 1)] == d_part)
    le_cut = t_part <= hhmmss
    return np.where(is_trd & le_cut, pos_left, pos_right).astype(np.int32)


def map_report_dt_to_idx(pub_date_arr: np.ndarray, pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
    """
    Strictly PIT alignment for broker & industry reports:
      - `00:00:00` or >= 15:00:00 or non-trading day -> `side='right'` (T+1)!
      - Genuine intraday `00:00:01 .. 14:59:59` on a trading day -> T (`side='left'`).
    """
    n = len(pub_date_arr)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    d_part = pd.Series(pub_date_arr, dtype="string").fillna("").str.slice(0, 10).to_numpy(dtype=str)
    t_part = pd.Series(pub_dt_arr, dtype="string").fillna("").str.slice(11, 19).to_numpy(dtype=str)
    pos_left = np.searchsorted(cal_dates, d_part, side="left")
    pos_right = np.searchsorted(cal_dates, d_part, side="right")
    n_cal = len(cal_dates)
    is_trd = (pos_left < n_cal) & (cal_dates[np.minimum(pos_left, n_cal - 1)] == d_part)
    intraday_known = (t_part > "00:00:00") & (t_part < "15:00:00")
    return np.where(is_trd & intraday_known, pos_left, pos_right).astype(np.int32)


class FactorCollector:
    """
    Collects factors in `slice` or `cache_selected` mode.
    Enforces strict `coverage_tier`:
      - `FULL_10Y_2016_2026`: full 2016-2026 coverage
      - `ALT_5Y_2021_2026`: pre-2021 (`< i21_ev`) masked to `np.nan` (NEVER zero-filled!)
    """
    def __init__(
        self,
        mode: str,
        out_dir: Path,
        eval_ev_indices: np.ndarray | None = None,
        keep_names: set[str] | None = None,
        i21_ev: int = 1218,
        t_start: int = 0,
    ):
        self.mode = mode
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.eval_ev_indices = eval_ev_indices
        self.keep_names = keep_names
        self.i21_ev = int(i21_ev)
        self.t_start = int(t_start)
        self.registry: list[dict] = []
        self._seen: set[str] = set()

    def _mask_pre21(self, arr: np.ndarray, row_ev_indices: np.ndarray | None) -> np.ndarray:
        if row_ev_indices is None:
            pre = np.arange(self.t_start, self.t_start + arr.shape[0], dtype=np.int32) < self.i21_ev
        else:
            pre = row_ev_indices < self.i21_ev
        if pre.any():
            arr = arr.copy()
            arr[pre] = np.nan
        return arr

    def add(
        self,
        name: str,
        domain: str,
        mat_ev: np.ndarray,
        desc: str = "",
        granularity: str = "continuous",
        coverage_tier: str = "FULL_10Y_2016_2026",
        coverage_start_date: str = "2016-01-04",
        direction: int = 1,
    ) -> None:
        if name in self._seen:
            raise ValueError(f"Duplicate factor name: {name}")
        self._seen.add(name)
        if self.keep_names is not None and name not in self.keep_names:
            return
        self.registry.append({
            "factor": name,
            "domain": domain,
            "desc": desc,
            "granularity": granularity,
            "coverage_tier": coverage_tier,
            "coverage_start_date": coverage_start_date,
            "direction": int(direction),
        })
        if self.mode == "slice":
            assert self.eval_ev_indices is not None
            if mat_ev.shape[0] == len(self.eval_ev_indices):
                sl = np.asarray(mat_ev, dtype=np.float32)
            else:
                sl = np.asarray(mat_ev[self.eval_ev_indices], dtype=np.float32)
            if direction == -1:
                sl = (-sl).astype(np.float32)
            if coverage_tier == "ALT_5Y_2021_2026":
                sl = self._mask_pre21(sl, self.eval_ev_indices)
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            arr = np.asarray(mat_ev, dtype=np.float32)
            if direction == -1:
                arr = (-arr).astype(np.float32)
            if coverage_tier == "ALT_5Y_2021_2026":
                arr = self._mask_pre21(arr, None)
            np.save(self.out_dir / f"{name}.npy", arr)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def add_21(
        self,
        name: str,
        domain: str,
        mat_21: np.ndarray,
        desc: str = "",
        granularity: str = "continuous",
        coverage_tier: str = "ALT_5Y_2021_2026",
        coverage_start_date: str = "2021-01-04",
        direction: int = 1,
        T_ev: int = 2647,
        out_idx: np.ndarray | None = None,
    ) -> None:
        if name in self._seen:
            raise ValueError(f"Duplicate factor name: {name}")
        self._seen.add(name)
        if self.keep_names is not None and name not in self.keep_names:
            return
        self.registry.append({
            "factor": name,
            "domain": domain,
            "desc": desc,
            "granularity": granularity,
            "coverage_tier": coverage_tier,
            "coverage_start_date": coverage_start_date,
            "direction": int(direction),
        })
        N = mat_21.shape[1]
        m21 = np.asarray(mat_21, dtype=np.float32)
        if direction == -1:
            m21 = (-m21).astype(np.float32)
        if self.mode == "slice":
            assert self.eval_ev_indices is not None
            sl = np.full((len(self.eval_ev_indices), N), np.nan, dtype=np.float32)
            mask = self.eval_ev_indices >= self.i21_ev
            if mask.any():
                sl[mask] = m21[self.eval_ev_indices[mask] - self.i21_ev]
            np.save(self.out_dir / f"{name}.npy", sl)
        elif self.mode == "cache_selected":
            if out_idx is None:
                arr = np.full((T_ev, N), np.nan, dtype=np.float32)
                arr[self.i21_ev:] = m21
            else:
                arr = np.full((len(out_idx), N), np.nan, dtype=np.float32)
                mask = out_idx >= self.i21_ev
                if mask.any():
                    arr[mask] = m21[out_idx[mask] - self.i21_ev]
            np.save(self.out_dir / f"{name}.npy", arr)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

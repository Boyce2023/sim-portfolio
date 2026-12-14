#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
update_mainline_reflexivity_table2.py — A股共享只读特征基模底座 Table 2 增量/全量构建引擎

产物：
  - sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet (84 列 = 4 ID + 65 核心特征 + 7 评估列 + 8 打分/象限列)
  - sim-portfolio/data/feature_store/feature_store_meta.json (仅原子更新 "table2" 元数据节，绝不覆盖 Table 1 字段)

绝对铁律：
  1. 严禁 import yfinance（D12）；所有 SQLite 强制 ?mode=ro 只读连接；写盘强制 .tmp + os.replace 原子替换。
  2. 严格 PIT 零未来函数：增量模式带 >= 95 个交易日回溯暖身窗口，确保 60d Z-score / 10d 催化波次 / 5d 扩散接力零边界偏差。
  3. 防坏数据守卫：上游 a_daily 异常或新闻/行情源滞后时，记录明确 warnings 至 feature_store_meta.json，绝不把表 2 写空或写崩。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import bisect
import ctypes
import datetime as dt_mod
import fcntl
import gc
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = DATA_DIR / "feature_store"
OUT_PARQ = OUT_DIR / "mainline_reflexivity_pit.parquet"
META_JSON = OUT_DIR / "feature_store_meta.json"

BUILDER_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
SCRIPTS_DIR = SIM / "scripts"
for _p in (str(BUILDER_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w0_3_theme_dictionary as td  # noqa: E402
import w0_3_scanners as sc_mod  # noqa: E402
import theme_engine_v1_pit as te  # noqa: E402

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
LHB_BUY_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
MARGIN_PQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
HEAT_PIT_PQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
FLASH_DELTA_PQ = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet"
IR_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
BROKER_STK_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
BROKER_IND_PQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"
BROKER_DELTA_PQ = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/em_reports_delta.parquet"
NOTICES_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
ZDJK_DIR = DATA_DIR / "kpl/zdjk"
US_ALL_PQ = DATA_DIR / "us_price_db/all_daily.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

ARROW_SCHEMA = pa.schema([
    ("trade_date", pa.string()), ("theme_layer", pa.string()), ("theme_id", pa.string()), ("theme_name", pa.string()),
    ("n_const", pa.int32()), ("amt_yi", pa.float64()), ("mkt_amt_yi", pa.float64()), ("amt_share", pa.float64()),
    ("amt_surge_20d", pa.float64()), ("F_amt_share_1d_chg", pa.float64()), ("F_amt_share_2d_chg", pa.float64()),
    ("F_up_dn_spread_yi", pa.float64()), ("F_up_dn_spread_ratio", pa.float64()), ("F_up_dn_spread_ratio_2d", pa.float64()),
    ("F_up_dn_spread_2d_bps", pa.float64()), ("F_rel_spread_ratio", pa.float64()), ("F_rel_spread_ratio_2d", pa.float64()),
    ("F_big_core_up", pa.int32()), ("F_big_core_up5", pa.int32()), ("F_big_core_dn", pa.int32()),
    ("F_big_core_net", pa.int32()), ("F_big_core_up_2d", pa.int32()), ("F_zt_1d", pa.int32()),
    ("F_zt_breadth_2d", pa.int32()), ("F_20cm_elastic_cnt_2d", pa.int32()), ("F_early_seal_cnt_2d", pa.int32()),
    ("F_early_seal_ratio_2d", pa.float64()), ("F_consec_zt_2d", pa.int32()), ("F_lhb_inst_cnt_2d", pa.int32()),
    ("F_lhb_inst_net_2d_yi", pa.float64()), ("F_beacon_20cm_08_cnt_2d", pa.int32()), ("F_beacon_20cm_05_cnt_2d", pa.int32()),
    ("F_beacon_20cm_08_net_2d_yi", pa.float64()), ("margin_avail_flag", pa.int8()), ("F_margin_net_2d_chg", pa.float64()),
    ("F_rel_strength_1d", pa.float64()), ("F_rel_strength_2d", pa.float64()), ("ex_5d_prior", pa.float64()),
    ("ex_10d_prior", pa.float64()), ("theme_r1", pa.float64()), ("theme_rel_5d", pa.float64()),
    ("theme_rel_10d", pa.float64()), ("other_top1_r1", pa.float64()), ("other_top1_zt_amt_share", pa.float64()),
    ("other_top1_yizi_amt_share", pa.float64()), ("ext_zt_amt_share", pa.float64()), ("ext_yizi_amt_share", pa.float64()),
    ("ext_yizi_cnt", pa.int32()), ("flash_avail_flag", pa.int8()), ("flash_cnt_1d", pa.int32()),
    ("F_flash_1d_z60", pa.float64()), ("F_news_delta_5d", pa.float64()), ("F_news_delta_7d", pa.float64()),
    ("F_ir_cnt_5d", pa.float64()), ("F_ir_z60", pa.float64()), ("F_broker_z60", pa.float64()),
    ("us_ret_1d", pa.float64()), ("F_us_decouple_signal", pa.int32()), ("F_reg_suppression_5d", pa.int32()),
    ("F_rotation_velocity", pa.float64()), ("F_catalyst_waves_10d", pa.int32()), ("F_news_to_flow_spiral", pa.float64()),
    ("F_spiral_break_alert", pa.int32()), ("F_diffusion_new_5d", pa.int32()), ("F_diffusion_relay_5d", pa.float64()),
    ("rk_amt_sh_2d_chg", pa.float64()), ("rk_spread_2d", pa.float64()), ("rk_rel_2d", pa.float64()),
    ("rk_rot_vel", pa.float64()), ("fwd_ew_ex_1d", pa.float64()), ("fwd_ew_ex_2d", pa.float64()),
    ("fwd_ew_ex_5d", pa.float64()), ("fwd_oc_ex_1d", pa.float64()), ("fwd_oc_ex_2d", pa.float64()),
    ("fwd_zt_cnt_1d", pa.int32()), ("fwd_zt_rate_1d", pa.float64()), ("score_track1_info", pa.float64()),
    ("score_track2_money", pa.float64()), ("score_money_no_beacon", pa.float64()), ("quadrant", pa.string()),
    ("score_track3_static", pa.float64()), ("score_track4_reflex", pa.float64()), ("score_t4_no_beacon", pa.float64()),
    ("score_t4_no_brk_pen", pa.float64()),
])

ST_ON_RE = re.compile(r"(?:^(?:\*?ST|S\*?ST)|(?:股票交易|股票)(?:被)?实施(?:退市|其他)风险警示|进入退市整理期)")
ST_REV_RE = re.compile(r"(?:撤销(?:退市|其他)风险警示|股票交易撤销.*风险警示)")
ST_EXC_RE = re.compile(r"(?:可能被实施|不实施|未实施|免于实施|申请撤销)")
REG_RE = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|严重异常波动)")
REG_EXC = re.compile(r"(?:回复|回函|延期|核查意见|复牌|募集资金|监事|独立董事|保荐)")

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

SW2_TO_US_SEC: dict[str, str] = {
    "通信设备": "AI硬件/光模块", "元件": "AI硬件/光模块", "其他电源设备Ⅱ": "AI硬件/光模块",
    "计算机设备": "算力租赁/AI云", "软件开发": "算力租赁/AI云", "IT服务Ⅱ": "算力租赁/AI云",
    "半导体": "半导体设备芯片", "电子化学品Ⅱ": "半导体设备芯片", "其他电子Ⅱ": "半导体设备芯片",
    "自动化设备": "机器人/智驾", "电机Ⅱ": "机器人/智驾", "汽车零部件": "机器人/智驾",
    "乘用车": "机器人/智驾", "电池": "机器人/智驾",
    "航天装备Ⅱ": "商业航天/军工", "航空装备Ⅱ": "商业航天/军工", "军工电子Ⅱ": "商业航天/军工", "地面兵装Ⅱ": "商业航天/军工",
    "化学制药": "医药/创新药", "生物制品": "医药/创新药", "医疗服务": "医药/创新药", "医疗器械": "医药/创新药",
    "贵金属": "有色黄金", "工业金属": "有色黄金", "小金属": "有色黄金", "能源金属": "有色黄金",
    "消费电子": "消费电子/XR", "光学光电子": "消费电子/XR",
    "电网设备": "电力/核电电网", "电力": "电力/核电电网", "光伏设备": "电力/核电电网", "风电设备": "电力/核电电网",
}

SUB_TO_US_SEC: dict[str, str] = {
    "SUB_OPTICAL_CPO": "AI硬件/光模块", "SUB_PCB_CCL": "AI硬件/光模块", "SUB_LIQUID_COOLING_DC_POWER": "AI硬件/光模块",
    "SUB_HIGHSPEED_CONNECT_COPPER": "AI硬件/光模块", "SUB_FIBER_LASER_COMM": "AI硬件/光模块",
    "SUB_AI_CHIP_COMPUTE": "半导体设备芯片", "SUB_SEMI_EQUIP_MAT": "半导体设备芯片", "SUB_MEMORY_CHIP": "半导体设备芯片",
    "SUB_IC_DESIGN_SIC": "半导体设备芯片", "SUB_HUAWEI_ECO": "半导体设备芯片",
    "SUB_AI_AGENT_SAAS": "算力租赁/AI云", "SUB_DATA_ELEMENT_DIGITAL": "算力租赁/AI云", "SUB_CYBERSEC_XINCHUANG": "算力租赁/AI云",
    "SUB_HUMANOID_ROBOT": "机器人/智驾", "SUB_AUTO_DRIVING": "机器人/智驾", "SUB_EV_OEM": "机器人/智驾", "SUB_AUTO_PARTS": "机器人/智驾",
    "SUB_COMMERCIAL_SPACE": "商业航天/军工", "SUB_LOW_ALTITUDE_EVTOL": "商业航天/军工", "SUB_DEFENSE_AERO": "商业航天/军工",
    "SUB_INNOVATIVE_PHARMA": "医药/创新药", "SUB_CXO_LIFE_SCI": "医药/创新药", "SUB_MEDTECH_SERVICE": "医药/创新药",
    "SUB_GOLD_PRECIOUS": "有色黄金", "SUB_COPPER_ALUMINUM": "有色黄金", "SUB_RAREEARTH_MINOR_METAL": "有色黄金",
    "SUB_CONSUMER_ELEC_APPLE": "消费电子/XR",
    "SUB_ENERGY_STORAGE_GRID": "电力/核电电网", "SUB_NUCLEAR_FUSION": "电力/核电电网", "SUB_SOLAR_PV": "电力/核电电网", "SUB_WIND_POWER": "电力/核电电网",
}

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_parquet(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        if tmp.exists():
            tmp.unlink()
        pq.write_table(table, tmp, compression="snappy", use_dictionary=True)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def _atomic_write_json(obj: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        if tmp.exists():
            tmp.unlink()
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def _build_sw2014_crosswalk(sw_df: pd.DataFrame) -> dict[str, str]:
    sw21 = sw_df[sw_df["is_sw2021"]]
    sw14 = sw_df[~sw_df["is_sw2021"]]
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    if m.empty:
        return {}
    cw = m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort"
    ).drop_duplicates("industry_code", keep="first")
    return dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))


def _rolling_z60(arr: np.ndarray, avail: np.ndarray, min_periods: int = 20, min_sd: float = 1e-4) -> np.ndarray:
    """Strictly causal rolling 60-day z-score using [t-60 .. t-1] prior window."""
    T, K = arr.shape
    ok = avail[:, None] & np.isfinite(arr)
    x = np.where(ok, arr, 0.0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)
    out = np.full((T, K), np.nan, dtype=np.float64)
    for t in range(1, T):
        if not avail[t]:
            continue
        hi, lo = t - 1, t - 61
        cnt = cs_k[hi] - (cs_k[lo] if lo >= 0 else 0)
        en = (cnt >= min_periods) & ok[t]
        if np.any(en):
            cf = np.maximum(cnt[en], 1).astype(np.float64)
            mu = (cs_x[hi, en] - (cs_x[lo, en] if lo >= 0 else 0.0)) / cf
            var = np.maximum((cs_x2[hi, en] - (cs_x2[lo, en] if lo >= 0 else 0.0)) / cf - mu * mu, 0.0)
            sd = np.maximum(np.sqrt(var), min_sd)
            out[t, en] = ((x[t, en] - mu) / sd).astype(np.float64)
    return out


def _rolling_mean(arr: np.ndarray, avail: np.ndarray, win: int, min_valid: int = 1) -> np.ndarray:
    T, K = arr.shape
    ok = avail[:, None] & np.isfinite(arr)
    x = np.where(ok, arr, 0.0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    cs_x = np.cumsum(x, axis=0)
    out = np.full((T, K), np.nan, dtype=np.float64)
    for t in range(T):
        if not avail[t]:
            continue
        lo = t - win
        cnt = cs_k[t] - (cs_k[lo] if lo >= 0 else 0)
        s = cs_x[t] - (cs_x[lo] if lo >= 0 else 0.0)
        en = cnt >= min_valid
        if np.any(en):
            out[t, en] = (s[en] / np.maximum(cnt[en], 1)).astype(np.float64)
    return out


def score_panel_all_tracks(df_in: pd.DataFrame) -> pd.DataFrame:
    """Pure causal row-by-row 4-track scoring (0..100) matching step2_scorecard_and_ablation.py."""
    df = df_in.copy()
    n = len(df)

    def gcol(name: str, default: float = 0.0) -> np.ndarray:
        return df[name].fillna(default).to_numpy(dtype=np.float64)

    fl_av = gcol("flash_avail_flag", 0.0) > 0.5
    mg_av = gcol("margin_avail_flag", 0.0) > 0.5

    z7 = np.clip(gcol("F_news_delta_7d", 0.0), 0.0, 3.0) / 3.0
    z1 = np.clip(gcol("F_flash_1d_z60", 0.0), 0.0, 3.0) / 3.0
    irz = np.clip(gcol("F_ir_z60", 0.0), 0.0, 3.0) / 3.0
    brz = np.clip(gcol("F_broker_z60", 0.0), 0.0, 3.0) / 3.0
    cw = np.clip(gcol("F_catalyst_waves_10d", 0.0), 0.0, 4.0) / 4.0
    sc_info = np.where(fl_av, z7 * 35.0 + z1 * 15.0 + cw * 10.0, 0.0) + irz * 25.0 + brz * 15.0
    df["score_track1_info"] = np.round(np.clip(sc_info, 0.0, 100.0), 2)

    w_amt, w_sp, w_bc, w_zt, w_es, w_lhb, w_bcn, w_mg, w_rel = 18.0, 16.0, 12.0, 14.0, 12.0, 12.0, 8.0, 4.0, 4.0
    p_amt = gcol("rk_amt_sh_2d_chg", 0.5) * (w_amt * 0.67) + np.clip((gcol("amt_surge_20d", 1.0) - 1.0) / 0.8, 0.0, 1.0) * (w_amt * 0.33)
    p_sp = np.clip(gcol("F_rel_spread_ratio_2d", 0.0), 0.0, 1.0) * (w_sp * 0.625) + gcol("rk_spread_2d", 0.5) * (w_sp * 0.375)
    bc_up2 = gcol("F_big_core_up_2d", 0.0)
    bc_net = gcol("F_big_core_net", 0.0)
    p_bc = np.clip(bc_up2 / 8.0, 0.0, 1.0) * (w_bc * 0.667) + np.where(bc_net >= 2, w_bc * 0.333, np.where(bc_net > 0, w_bc * 0.167, 0.0))
    p_zt = np.clip(gcol("F_zt_breadth_2d", 0.0) / 10.0, 0.0, 1.0) * (w_zt * 0.571) + np.clip(gcol("F_20cm_elastic_cnt_2d", 0.0) / 5.0, 0.0, 1.0) * (w_zt * 0.429)
    p_es = np.clip(gcol("F_early_seal_ratio_2d", 0.0) / 0.50, 0.0, 1.0) * (w_es * 0.5) + np.clip(gcol("F_consec_zt_2d", 0.0) / 4.0, 0.0, 1.0) * (w_es * 0.5)
    p_lhb = np.clip(gcol("F_lhb_inst_cnt_2d", 0.0) / 4.0, 0.0, 1.0) * (w_lhb * 0.5) + np.clip(gcol("F_lhb_inst_net_2d_yi", 0.0) / 3.0, 0.0, 1.0) * (w_lhb * 0.5)
    b05, b08 = gcol("F_beacon_20cm_05_cnt_2d", 0.0), gcol("F_beacon_20cm_08_cnt_2d", 0.0)
    p_bcn = np.where(b08 >= 2, w_bcn, np.where(b08 >= 1, w_bcn * 0.875, np.where(b05 >= 1, w_bcn * 0.625, 0.0)))
    p_mg = np.where(mg_av, np.clip(gcol("F_margin_net_2d_chg", 0.0) / 0.004, 0.0, 1.0) * w_mg, 0.0)
    p_rel = gcol("rk_rel_2d", 0.5) * w_rel

    raw_m = p_amt + p_sp + p_bc + p_zt + p_es + p_lhb + p_bcn + p_mg + p_rel
    denom_m = w_amt + w_sp + w_bc + w_zt + w_es + w_lhb + w_bcn + np.where(mg_av, w_mg, 0.0) + w_rel
    sc_money = raw_m / np.maximum(denom_m, 1.0) * 100.0
    df["score_track2_money"] = np.round(np.clip(sc_money, 0.0, 100.0), 2)
    df["score_money_no_beacon"] = np.round(np.clip((raw_m - p_bcn) / np.maximum(denom_m - w_bcn, 1.0) * 100.0, 0.0, 100.0), 2)

    amt_sh, amt_chg1, amt_chg2 = gcol("amt_share", 0.0), gcol("F_amt_share_1d_chg", 0.0), gcol("F_amt_share_2d_chg", 0.0)
    sp1, sp2 = gcol("F_up_dn_spread_ratio", 0.0), gcol("F_up_dn_spread_ratio_2d", 0.0)
    rsp1, rsp2 = gcol("F_rel_spread_ratio", 0.0), gcol("F_rel_spread_ratio_2d", 0.0)
    zt2, nd7, f1z, ir_z = gcol("F_zt_breadth_2d", 0.0), gcol("F_news_delta_7d", 0.0), gcol("F_flash_1d_z60", 0.0), gcol("F_ir_z60", 0.0)

    money_strong = (sc_money >= 46.0) & ((amt_chg2 > 0.0) | (rsp2 >= 0.20)) & ((zt2 >= 2.0) | (bc_up2 >= 2.0) | (b05 >= 1.0))
    info_inc = fl_av & ((nd7 >= 0.30) | (f1z >= 0.65) | (ir_z >= 1.0))
    info_hot = fl_av & ((nd7 >= 0.70) | (f1z >= 1.20))
    bleed_cond = ((sp1 <= -0.10) | (bc_net <= -3.0)) & ((amt_chg1 < 0.0) | (rsp1 < 0.0)) & ((amt_sh >= 0.018) | (gcol("amt_surge_20d", 1.0) >= 1.15))

    quad = np.full(n, "Q0_Neutral", dtype=object)
    quad = np.where(bleed_cond, "Q4_BleedSource", quad)
    quad = np.where(info_hot & (~money_strong) & (sp2 <= 0.05) & (rsp2 <= 0.08), "Q3_EmptyNoise", quad)
    quad = np.where(money_strong & (~info_inc), "Q2_StealthFlow", quad)
    quad = np.where(money_strong & info_inc, "Q1_Resonance", quad)
    df["quadrant"] = quad

    q_adj = np.where(quad == "Q1_Resonance", 15.0, np.where(quad == "Q2_StealthFlow", 8.0, np.where(quad == "Q3_EmptyNoise", -18.0, np.where(quad == "Q4_BleedSource", -15.0, 0.0))))
    info_sub = np.where(fl_av, np.clip(nd7 / 2.5, 0.0, 1.0) * 6.0 + np.clip(ir_z / 2.5, 0.0, 1.0) * 2.0 + np.clip(gcol("F_broker_z60", 0.0) / 2.5, 0.0, 1.0) * 2.0, 0.0)
    us_dec = (gcol("F_us_decouple_signal", 0.0) > 0.5).astype(np.float64) * 6.0
    reg_pen = np.where(gcol("F_reg_suppression_5d", 0.0) >= 3.0, -8.0, np.where(gcol("F_reg_suppression_5d", 0.0) >= 1.0, -5.0, 0.0))
    df["score_track3_static"] = np.round(np.clip(sc_money * 0.65 + q_adj + info_sub + us_dec + reg_pen, 0.0, 100.0), 2)

    p_cw = np.clip(np.maximum(gcol("F_catalyst_waves_10d", 0.0) - 1.0, 0.0) / 3.0, 0.0, 1.0) * 7.0
    p_spiral = np.clip(gcol("F_news_to_flow_spiral", 0.0) / 3.0, 0.0, 1.0) * 11.0
    p_diff = np.where(rsp2 > 0.0, np.clip(gcol("F_diffusion_relay_5d", 0.0) / 0.45, 0.0, 1.0) * 7.0, 0.0)
    p_brk = (gcol("F_spiral_break_alert", 0.0) > 0.5).astype(np.float64) * (-14.0)
    q_adj4 = np.where(quad == "Q1_Resonance", 13.0, np.where(quad == "Q2_StealthFlow", 7.0, np.where(quad == "Q3_EmptyNoise", -18.0, np.where(quad == "Q4_BleedSource", -14.0, 0.0))))

    sc_t4 = sc_money * 0.55 + q_adj4 + info_sub * 0.4 + us_dec * 0.7 + reg_pen + p_cw + p_spiral + p_diff + p_brk
    df["score_track4_reflex"] = np.round(np.clip(sc_t4, 0.0, 100.0), 2)
    sc_m_nb = df["score_money_no_beacon"].to_numpy(np.float64)
    df["score_t4_no_beacon"] = np.round(np.clip(sc_m_nb * 0.55 + q_adj4 + info_sub * 0.4 + us_dec * 0.7 + reg_pen + p_cw + p_spiral + p_diff + p_brk, 0.0, 100.0), 2)
    df["score_t4_no_brk_pen"] = np.round(np.clip(sc_t4 - p_brk, 0.0, 100.0), 2)
    return df


def _load_full_calendar(cutoff: str | None) -> list[str]:
    """Read strictly valid A-share (.SH/.SZ) trading dates >= 2021-01-04."""
    if not A_DAILY_PQ.exists():
        return []
    flt = (ds.field("date") >= pd.Timestamp("2021-01-04")) & (ds.field("close") > 0)
    if cutoff:
        flt = flt & (ds.field("date") <= pd.Timestamp(cutoff))
    sh_sz = pc.ends_with(ds.field("ticker"), ".SH") | pc.ends_with(ds.field("ticker"), ".SZ")
    tbl = ds.dataset(A_DAILY_PQ).scanner(columns=["date", "ticker"], filter=flt & sh_sz).to_table()
    if tbl.num_rows == 0:
        return []
    c2 = pc.utf8_slice_codeunits(tbl.column("ticker"), 0, 2)
    c3 = pc.utf8_slice_codeunits(tbl.column("ticker"), 0, 3)
    ok_pfx = pc.or_(
        pc.is_in(c2, value_set=pa.array(["00", "30", "60"])),
        pc.is_in(c3, value_set=pa.array(["688", "689"])),
    )
    dts = tbl.column("date").filter(ok_pfx).unique().to_pylist()
    return sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d in dts if d is not None)


def _filter_ashare_raw(df: pd.DataFrame) -> pd.DataFrame:
    df["c6"] = df["ticker"].astype(str).str[:6]
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df[
        df["ticker"].astype(str).str.endswith((".SH", ".SZ"))
        & df["c6"].str.startswith(("00", "30", "60", "688", "689"))
        & (df["close"] > 0)
    ]

def _load_price_matrices(
    full_cal: list[str],
    win_start_idx: int,
    cutoff: str,
) -> dict[str, Any]:
    cal_win = full_cal[win_start_idx:]
    T_win = len(cal_win)
    d2i_win = {d: i for i, d in enumerate(cal_win)}
    sh_sz = pc.ends_with(ds.field("ticker"), ".SH") | pc.ends_with(ds.field("ticker"), ".SZ")
    base_flt = (ds.field("close") > 0) & sh_sz

    if win_start_idx == 0:
        cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
        flt = (ds.field("date") >= pd.Timestamp("2020-10-15")) & (ds.field("date") <= pd.Timestamp(cutoff)) & base_flt
        p_act = ds.dataset(A_DAILY_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
        p_act["dl"] = 0
        parts = [p_act]
        if A_DELISTED_PQ.exists():
            p_del = ds.dataset(A_DELISTED_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
            if not p_del.empty:
                p_del["dl"] = 1
                parts.append(p_del)
        raw = _filter_ashare_raw(pd.concat(parts, ignore_index=True))
        raw = raw.sort_values(["c6", "dt", "dl"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
        del parts, p_act

        cal_all = sorted(raw["dt"].unique().tolist())
        d2i_all = {d: i for i, d in enumerate(cal_all)}
        codes = sorted(raw["c6"].unique().tolist())
        c2j = {c: j for j, c in enumerate(codes)}
        T_all, N = len(cal_all), len(codes)
        t_off = d2i_all[cal_win[0]]

        ti_a = raw["dt"].map(d2i_all).to_numpy(np.int32)
        jj_a = raw["c6"].map(c2j).to_numpy(np.int32)
        ac_a = np.full((T_all, N), np.nan, dtype=np.float64)
        ao_a = np.full((T_all, N), np.nan, dtype=np.float64)
        ah_a = np.full((T_all, N), np.nan, dtype=np.float64)
        al_a = np.full((T_all, N), np.nan, dtype=np.float64)
        vol_a = np.zeros((T_all, N), dtype=np.float64)
        amt_a = np.zeros((T_all, N), dtype=np.float64)
        ht_a = np.zeros((T_all, N), dtype=bool)

        ac_u = np.where(raw["adj_close"].notna() & (raw["adj_close"].to_numpy(np.float64) > 0),
                        raw["adj_close"].to_numpy(np.float64), raw["close"].to_numpy(np.float64))
        sc_r = ac_u / raw["close"].to_numpy(np.float64)
        ac_a[ti_a, jj_a] = ac_u
        ao_a[ti_a, jj_a] = raw["open"].to_numpy(np.float64) * sc_r
        ah_a[ti_a, jj_a] = raw["high"].to_numpy(np.float64) * sc_r
        al_a[ti_a, jj_a] = raw["low"].to_numpy(np.float64) * sc_r
        vol_a[ti_a, jj_a] = raw["volume"].fillna(0.0).to_numpy(np.float32)
        amt_a[ti_a, jj_a] = raw["amount"].fillna(0.0).to_numpy(np.float32)
        ht_a[ti_a, jj_a] = (raw["volume"].to_numpy(np.float64) > 0) & (raw["open"].to_numpy(np.float64) > 0)
        del raw, ti_a, jj_a, ac_u, sc_r

        ac_ff = pd.DataFrame(ac_a).ffill().to_numpy(np.float32)
        pac_a = np.full((T_all, N), np.nan, dtype=np.float64)
        pac_a[1:] = ac_ff[:-1]
        cum_obs = np.cumsum(ht_a.astype(np.int32), axis=0)
        is_20 = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
        lim_vec = np.where(is_20, 0.20, 0.10)[None, :].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret1_a = np.where(ht_a & (pac_a > 0), ac_a / pac_a - 1.0, np.nan).astype(np.float64)
            op_pct_a = np.where(ht_a & (pac_a > 0), ao_a / pac_a - 1.0, np.nan).astype(np.float64)

        cs_vol = np.cumsum(np.where(ht_a, vol_a, 0.0), axis=0)
        cs_vok = np.cumsum(ht_a.astype(np.int32), axis=0)
        vol_ma5_a = np.full((T_all, N), np.nan, dtype=np.float64)
        for t in range(5, T_all):
            vc = cs_vok[t - 1] - (cs_vok[t - 6] if t >= 6 else 0)
            vs = cs_vol[t - 1] - (cs_vol[t - 6] if t >= 6 else 0.0)
            m = vc >= 3
            vol_ma5_a[t, m] = (vs[m] / vc[m]).astype(np.float64)

        ac, ao, ah, al = ac_a[t_off:], ao_a[t_off:], ah_a[t_off:], al_a[t_off:]
        vol, amt_yi = vol_a[t_off:], (amt_a[t_off:] / 1e8).astype(np.float64)
        ht, ret1, op_pct = ht_a[t_off:], ret1_a[t_off:], op_pct_a[t_off:]
        vol_ma5, list_ok = vol_ma5_a[t_off:], cum_obs[t_off:] >= 20
        del ac_a, ao_a, ah_a, al_a, vol_a, amt_a, ht_a, ac_ff, pac_a, ret1_a, op_pct_a, vol_ma5_a, cs_vol, cs_vok, cum_obs
    else:
        win_start_dt = pd.Timestamp(cal_win[0])
        cols_pre = ["date", "ticker", "open", "close", "adj_close", "volume"]
        flt_pre = (ds.field("date") >= pd.Timestamp("2020-10-15")) & (ds.field("date") < win_start_dt) & base_flt

        def _scan_pre(pq_path: Path, dl_flag: int) -> pd.DataFrame:
            tbl = ds.dataset(pq_path).scanner(columns=cols_pre, filter=flt_pre).to_table()
            if tbl.num_rows == 0:
                return pd.DataFrame()
            c2 = pc.utf8_slice_codeunits(tbl.column("ticker"), 0, 2)
            c3 = pc.utf8_slice_codeunits(tbl.column("ticker"), 0, 3)
            ok = pc.or_(pc.is_in(c2, value_set=pa.array(["00", "30", "60"])), pc.is_in(c3, value_set=pa.array(["688", "689"])))
            tbl = tbl.filter(ok)
            if tbl.num_rows == 0:
                return pd.DataFrame()
            d = tbl.to_pandas()
            d["c6"] = d["ticker"].astype(str).str[:6]
            d["day_i"] = (pd.to_datetime(d["date"]).astype("int64") // 86_400_000_000_000).astype(np.int32)
            d["dl"] = dl_flag
            return d

        pr_parts = [_scan_pre(A_DAILY_PQ, 0)]
        if A_DELISTED_PQ.exists():
            pr_del = _scan_pre(A_DELISTED_PQ, 1)
            if not pr_del.empty:
                pr_parts.append(pr_del)
        raw_pre = pd.concat([p for p in pr_parts if not p.empty], ignore_index=True)
        raw_pre = raw_pre.sort_values(["c6", "day_i", "dl"], kind="mergesort").drop_duplicates(["c6", "day_i"], keep="first")
        raw_pre["_ht"] = ((raw_pre["volume"] > 0) & (raw_pre["open"] > 0)).astype(np.int32)
        raw_pre["_ac_u"] = np.where(
            raw_pre["adj_close"].notna() & (raw_pre["adj_close"].to_numpy(np.float64) > 0),
            raw_pre["adj_close"].to_numpy(np.float64),
            raw_pre["close"].to_numpy(np.float64),
        )
        grp_pre = raw_pre.groupby("c6", sort=False)
        prior_ht_map = grp_pre["_ht"].sum().to_dict()
        last_ac_map = grp_pre["_ac_u"].last().to_dict()
        prior_codes = set(prior_ht_map.keys())
        del pr_parts, raw_pre, grp_pre

        cols_w = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
        flt_w = (ds.field("date") >= win_start_dt) & (ds.field("date") <= pd.Timestamp(cutoff)) & base_flt
        pw_act = ds.dataset(A_DAILY_PQ).scanner(columns=cols_w, filter=flt_w).to_table().to_pandas()
        pw_act["dl"] = 0
        pw_parts = [pw_act]
        if A_DELISTED_PQ.exists():
            pw_del = ds.dataset(A_DELISTED_PQ).scanner(columns=cols_w, filter=flt_w).to_table().to_pandas()
            if not pw_del.empty:
                pw_del["dl"] = 1
                pw_parts.append(pw_del)
        raw = _filter_ashare_raw(pd.concat(pw_parts, ignore_index=True))
        raw = raw.sort_values(["c6", "dt", "dl"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
        del pw_parts, pw_act

        codes = sorted(prior_codes | set(raw["c6"].unique().tolist()))
        c2j = {c: j for j, c in enumerate(codes)}
        N = len(codes)

        ac_a = np.full((T_win + 1, N), np.nan, dtype=np.float64)
        for c6, val in last_ac_map.items():
            ac_a[0, c2j[c6]] = val
        ao_a = np.full((T_win + 1, N), np.nan, dtype=np.float64)
        ah_a = np.full((T_win + 1, N), np.nan, dtype=np.float64)
        al_a = np.full((T_win + 1, N), np.nan, dtype=np.float64)
        vol_a = np.zeros((T_win + 1, N), dtype=np.float64)
        amt_a = np.zeros((T_win + 1, N), dtype=np.float64)
        ht_a = np.zeros((T_win + 1, N), dtype=bool)

        ti_a = raw["dt"].map(d2i_win).to_numpy(np.int32) + 1
        jj_a = raw["c6"].map(c2j).to_numpy(np.int32)
        ac_u = np.where(raw["adj_close"].notna() & (raw["adj_close"].to_numpy(np.float64) > 0),
                        raw["adj_close"].to_numpy(np.float64), raw["close"].to_numpy(np.float64))
        sc_r = ac_u / raw["close"].to_numpy(np.float64)
        ac_a[ti_a, jj_a] = ac_u
        ao_a[ti_a, jj_a] = raw["open"].to_numpy(np.float64) * sc_r
        ah_a[ti_a, jj_a] = raw["high"].to_numpy(np.float64) * sc_r
        al_a[ti_a, jj_a] = raw["low"].to_numpy(np.float64) * sc_r
        vol_a[ti_a, jj_a] = raw["volume"].fillna(0.0).to_numpy(np.float32)
        amt_a[ti_a, jj_a] = raw["amount"].fillna(0.0).to_numpy(np.float32)
        ht_a[ti_a, jj_a] = (raw["volume"].to_numpy(np.float64) > 0) & (raw["open"].to_numpy(np.float64) > 0)
        del raw, ti_a, jj_a, ac_u, sc_r

        ac_ff = pd.DataFrame(ac_a).ffill().to_numpy(np.float32)
        pac_a = np.full((T_win + 1, N), np.nan, dtype=np.float64)
        pac_a[1:] = ac_ff[:-1]
        is_20 = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
        lim_vec = np.where(is_20, 0.20, 0.10)[None, :].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret1 = np.where(ht_a[1:] & (pac_a[1:] > 0), ac_a[1:] / pac_a[1:] - 1.0, np.nan).astype(np.float64)
            op_pct = np.where(ht_a[1:] & (pac_a[1:] > 0), ao_a[1:] / pac_a[1:] - 1.0, np.nan).astype(np.float64)

        ac, ao, ah, al = ac_a[1:], ao_a[1:], ah_a[1:], al_a[1:]
        vol = vol_a[1:]
        amt_yi = (amt_a[1:] / 1e8).astype(np.float64)
        ht = ht_a[1:]

        cs_vol = np.cumsum(np.where(ht, vol, 0.0), axis=0)
        cs_vok = np.cumsum(ht.astype(np.int32), axis=0)
        vol_ma5 = np.full((T_win, N), np.nan, dtype=np.float64)
        for t in range(5, T_win):
            vc = cs_vok[t - 1] - (cs_vok[t - 6] if t >= 6 else 0)
            vs = cs_vol[t - 1] - (cs_vol[t - 6] if t >= 6 else 0.0)
            m = vc >= 3
            vol_ma5[t, m] = (vs[m] / vc[m]).astype(np.float64)

        prior_vec = np.array([prior_ht_map.get(c, 0) for c in codes], dtype=np.int32)
        list_ok = (prior_vec[None, :] + np.cumsum(ht.astype(np.int32), axis=0)) >= 20
        del ac_a, ao_a, ah_a, al_a, vol_a, amt_a, ht_a, ac_ff, pac_a, cs_vol, cs_vok

    gc.collect()
    return {
        "codes": codes, "c2j": c2j, "N": N, "T": T_win, "cal": cal_win, "d2i": d2i_win,
        "ac": ac, "ao": ao, "ah": ah, "al": al, "vol": vol, "amt_yi": amt_yi,
        "ht": ht, "ret1": ret1, "op_pct": op_pct, "vol_ma5": vol_ma5, "list_ok": list_ok,
        "is_20": is_20, "lim_vec": lim_vec,
    }

def _build_window_panel(
    full_cal: list[str],
    win_start_idx: int,
    refresh_start: str,
    cutoff: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], list[str]]:
    """Build SW2 and SUB_THEME panels on [win_start .. cutoff] and return scored slices >= refresh_start."""
    px = _load_price_matrices(full_cal, win_start_idx, cutoff)
    c2j, N, T = px["c2j"], px["N"], px["T"]
    cal, d2i = px["cal"], px["d2i"]
    ac, ao, ah, al, vol, amt_yi = px["ac"], px["ao"], px["ah"], px["al"], px["vol"], px["amt_yi"]
    ht, ret1, op_pct, vol_ma5, list_ok = px["ht"], px["ret1"], px["op_pct"], px["vol_ma5"], px["list_ok"]
    is_20, lim_vec = px["is_20"], px["lim_vec"]

    full_d2i = {d: i for i, d in enumerate(full_cal)}
    full_cal_arr = np.array(full_cal, dtype="<U10")
    T_full = len(full_cal)
    src_max: dict[str, str] = {"a_daily": full_cal[-1]}
    warnings: list[str] = []

    # Forward stock returns (strictly evaluation-only, matched to step1)
    fwd_cc_1d = np.full((T, N), np.nan, dtype=np.float64)
    fwd_cc_2d = np.full((T, N), np.nan, dtype=np.float64)
    fwd_cc_5d = np.full((T, N), np.nan, dtype=np.float64)
    fwd_oc_1d = np.full((T, N), np.nan, dtype=np.float64)
    fwd_oc_2d = np.full((T, N), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if T > 1:
            fwd_cc_1d[:-1] = np.where(ht[:-1] & ht[1:] & (ac[:-1] > 0), ac[1:] / ac[:-1] - 1.0, np.nan)
            fwd_oc_1d[:-1] = np.where(ht[:-1] & ht[1:] & (ao[1:] > 0), ac[1:] / ao[1:] - 1.0, np.nan)
        if T > 2:
            fwd_cc_2d[:-2] = np.where(ht[:-2] & ht[2:] & (ac[:-2] > 0), ac[2:] / ac[:-2] - 1.0, np.nan)
            fwd_oc_2d[:-2] = np.where(ht[:-2] & ht[1:-1] & ht[2:] & (ao[1:-1] > 0), ac[2:] / ao[1:-1] - 1.0, np.nan)
        if T > 5:
            fwd_cc_5d[:-5] = np.where(ht[:-5] & ht[5:] & (ac[:-5] > 0), ac[5:] / ac[:-5] - 1.0, np.nan)

    # CSI300 benchmark
    idx_j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")) if IDX_CACHE_JSON.exists() else {}
    sh300_mp = {k: float(v) for k, v in idx_j.get("sh000300", {}).items() if k <= cutoff}
    src_max["index_klines_sh000300"] = max(sh300_mp.keys()) if sh300_mp else ""
    c300_full = pd.Series([sh300_mp.get(d, np.nan) for d in full_cal], dtype=np.float64).ffill().to_numpy(np.float64)
    c300_1d_full = np.zeros(T_full, dtype=np.float64)
    c300_1d_full[1:] = c300_full[1:] / np.maximum(c300_full[:-1], 1e-6) - 1.0

    # 2. Notices: ST timeline (full history state machine) + Reg alerts (windowed)
    is_st = np.zeros((T, N), dtype=bool)
    reg_cnt_mat = np.zeros((T, N), dtype=np.int16)
    min_reg_scan = (pd.Timestamp(cal[0]) - pd.Timedelta(days=20)).strftime("%Y-%m-%d") if win_start_idx > 0 else "2020-12-20"
    if NOTICES_DB.exists():
        conn_n = sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True)
        n_max_row = conn_n.execute("SELECT max(pub_datetime_cst) FROM notices WHERE substr(pub_datetime_cst, 1, 10) <= ?", (cutoff,)).fetchone()
        src_max["cninfo_notices"] = str(n_max_row[0] or "")[:10] if n_max_row else ""
        st_rows = conn_n.execute(
            "SELECT sec_code, pub_datetime_cst, title, sec_name FROM notices "
            "WHERE substr(pub_datetime_cst, 1, 10) <= ? AND (sec_name LIKE '%ST%' OR title LIKE '%风险警示%' OR title LIKE '%退市整理%')",
            (cutoff,),
        ).fetchall()
        st_events: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for sc, pdt, ttl, snm in st_rows:
            c6 = str(sc or "").zfill(6)
            if c6 not in c2j:
                continue
            pdt_s, ttl_s, snm_s = str(pdt or ""), str(ttl or ""), str(snm or "")
            if ("ST" in snm_s or "退" in snm_s) and not ST_REV_RE.search(ttl_s):
                st_events[c6].append((pdt_s[:10], 1))
            elif ST_ON_RE.search(ttl_s) and not ST_EXC_RE.search(ttl_s):
                st_events[c6].append((pdt_s[:10], 1))
            elif ST_REV_RE.search(ttl_s):
                st_events[c6].append((pdt_s[:10], 0))
        for c6, evs in st_events.items():
            evs.sort(key=lambda x: x[0])
            j = c2j[c6]
            state, idx_e = 0, 0
            for ti_f, d_s in enumerate(full_cal):
                while idx_e < len(evs) and evs[idx_e][0] <= d_s:
                    state = evs[idx_e][1]
                    idx_e += 1
                if state == 1 and ti_f >= win_start_idx:
                    is_st[ti_f - win_start_idx, j] = True

        reg_rows = conn_n.execute(
            "SELECT sec_code, pub_datetime_cst, title FROM notices "
            "WHERE substr(pub_datetime_cst, 1, 10) >= ? AND substr(pub_datetime_cst, 1, 10) <= ? "
            "AND (title LIKE '%监管%' OR title LIKE '%关注函%' OR title LIKE '%重点监控%' OR title LIKE '%停牌核查%' OR title LIKE '%严重异常波动%')",
            (min_reg_scan, cutoff),
        ).fetchall()
        conn_n.close()
        for sc, pdt, ttl in reg_rows:
            c6 = str(sc or "").zfill(6)
            if c6 not in c2j:
                continue
            ttl_s = str(ttl or "")
            if not REG_RE.search(ttl_s) or REG_EXC.search(ttl_s):
                continue
            pdt_s = str(pdt or "")
            dp, tp = pdt_s[:10], pdt_s[11:19] or "00:00:00"
            pl = bisect.bisect_left(full_cal, dp)
            pr = bisect.bisect_right(full_cal, dp)
            ei = pl if (pl < T_full and full_cal[pl] == dp and tp <= "15:00:00") else pr
            if win_start_idx <= ei < T_full:
                reg_cnt_mat[ei - win_start_idx, c2j[c6]] += 1
    else:
        src_max["cninfo_notices"] = ""
        warnings.append("cninfo_notices_db_missing")

    if REG_TOX_PQ.exists():
        rt = pd.read_parquet(REG_TOX_PQ, columns=["sec_code", "pub_datetime_cst", "title"])
        pdt_ser = rt["pub_datetime_cst"].astype(str)
        rt = rt[(pdt_ser.str[:10] >= min_reg_scan) & (pdt_ser.str[:10] <= cutoff)]
        for sc, pdt, ttl in rt.itertuples(index=False):
            c6 = str(sc or "").zfill(6)
            if c6 not in c2j:
                continue
            ttl_s = str(ttl or "")
            if not REG_RE.search(ttl_s) or REG_EXC.search(ttl_s):
                continue
            pdt_s = str(pdt or "")
            dp, tp = pdt_s[:10], pdt_s[11:19] or "00:00:00"
            pl = bisect.bisect_left(full_cal, dp)
            pr = bisect.bisect_right(full_cal, dp)
            ei = pl if (pl < T_full and full_cal[pl] == dp and tp <= "15:00:00") else pr
            if win_start_idx <= ei < T_full:
                reg_cnt_mat[ei - win_start_idx, c2j[c6]] = 1

    if ZDJK_DIR.exists():
        for fn in sorted(os.listdir(ZDJK_DIR)):
            if not fn.endswith(".json") or len(fn) < 13:
                continue
            fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
            if fdt < cal[0] or fdt > cutoff:
                continue
            ti = d2i.get(fdt)
            if ti is not None:
                zd = json.loads((ZDJK_DIR / fn).read_text(encoding="utf-8"))
                for item in zd.get("List", []):
                    c6 = str(item[0]).zfill(6)
                    if c6 in c2j:
                        reg_cnt_mat[ti, c2j[c6]] += 1

    cs_reg = np.cumsum(reg_cnt_mat.astype(np.int32), axis=0)
    reg_5d_mat = np.zeros((T, N), dtype=np.int32)
    for t in range(T):
        reg_5d_mat[t] = cs_reg[t] - (cs_reg[t - 5] if t >= 5 else 0)

    # 3. ZT Micro Tape (need >= 120 trading days before cal[0] for sub-theme ZT tags)
    is_zt = ht & (~is_st) & np.isfinite(ret1) & (ret1 >= lim_vec - 0.004) & (np.abs(ac - ah) <= np.maximum(ah * 1e-4, 1e-4))
    is_early_seal = np.zeros((T, N), dtype=bool)
    is_consec_zt = np.zeros((T, N), dtype=bool)
    zt_tags_daily: dict[tuple[int, int], list[str]] = defaultdict(list)

    if ZT_DB.exists():
        zt_scan_start = full_cal[max(0, win_start_idx - 125)] if win_start_idx > 0 else "2020-07-01"
        conn_z = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
        z_max_row = conn_z.execute("SELECT max(trade_date) FROM zt_micro_tape WHERE trade_date <= ?", (cutoff,)).fetchone()
        src_max["zt_micro_tape"] = str(z_max_row[0] or "")[:10] if z_max_row else ""
        zt_df = pd.read_sql_query(
            "SELECT trade_date, sec_code, first_seal_time, board_count, plate_name, reason_desc "
            "FROM zt_micro_tape WHERE trade_date >= ? AND trade_date <= ?",
            conn_z, params=(zt_scan_start, cutoff),
        )
        conn_z.close()
        for r in zt_df.itertuples(index=False):
            c6 = str(r.sec_code).zfill(6)
            j = c2j.get(c6)
            if j is None:
                continue
            dt_s = str(r.trade_date)[:10]
            ti_f = full_d2i.get(dt_s)
            if ti_f is None:
                continue
            if ti_f >= win_start_idx:
                ti = ti_f - win_start_idx
                is_zt[ti, j] = True
                if str(r.first_seal_time or "15:00:00") <= "10:00:00":
                    is_early_seal[ti, j] = True
                if pd.notna(r.board_count) and int(r.board_count) >= 2:
                    is_consec_zt[ti, j] = True
            raw_txt = f"{r.plate_name or ''}+{str(r.reason_desc or '').split('；')[0]}"
            for part in re.split(r"[+、,，；;()（）]", raw_txt):
                part = part.strip()
                if part in KPL_TO_SUB:
                    zt_tags_daily[(ti_f, j)].extend(KPL_TO_SUB[part])
    else:
        src_max["zt_micro_tape"] = ""
        warnings.append("zt_micro_tape_db_missing")

    is_zt = is_zt & (~is_st)
    is_20_elastic = ht & (~is_st) & is_20[None, :] & ((ret1 >= 0.10) | is_zt)

    # 4. Deduplicated LHB Institution Net Buy & 20cm Beacon
    lhb_inst_net_yi = np.zeros((T, N), dtype=np.float64)
    if LHB_BUY_PQ.exists() and LHB_SELL_PQ.exists():
        cols_l = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
        lb = pd.read_parquet(LHB_BUY_PQ, columns=cols_l)
        ls = pd.read_parquet(LHB_SELL_PQ, columns=cols_l)
        lhb = pd.concat([lb, ls], ignore_index=True)
        del lb, ls
        lhb["dt"] = pd.to_datetime(lhb["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
        lhb_cut = lhb[lhb["dt"] <= cutoff]
        src_max["lhb"] = str(lhb_cut["dt"].max()) if not lhb_cut.empty else ""
        lhb = lhb_cut[lhb_cut["dt"] >= cal[0]].copy()
        del lhb_cut
        lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
        lhb = lhb[lhb["c6"].isin(c2j)].drop_duplicates(["dt", "c6", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
        if not lhb.empty:
            lhb["is_3d"] = lhb["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)
            lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
            inst_rows = lhb[lhb["is_inst"]].groupby(["dt", "c6", "TRADE_ID", "is_3d"])["NET"].sum().reset_index()
            if not inst_rows.empty:
                inst_1d = inst_rows[~inst_rows["is_3d"]].groupby(["dt", "c6"])["NET"].max()
                inst_all = inst_rows.groupby(["dt", "c6"])["NET"].max()
                inst_ser = inst_1d.reindex(inst_all.index).fillna(inst_all)
                for (dt_s, c6), net_v in inst_ser.items():
                    ti = d2i.get(dt_s)
                    j = c2j.get(c6)
                    if ti is not None and j is not None:
                        lhb_inst_net_yi[ti, j] = float(net_v) / 1e8
        del lhb
    else:
        src_max["lhb"] = ""
        warnings.append("lhb_parquet_missing")

    is_inst_buy = lhb_inst_net_yi > 0.0
    is_beacon_08 = is_20[None, :] & is_zt & (lhb_inst_net_yi >= 0.8)
    is_beacon_05 = is_20[None, :] & is_zt & (lhb_inst_net_yi >= 0.5)

    # 5. Margin Trading strictly pit_avail_date <= cutoff
    mg_net_yi = np.zeros((T, N), dtype=np.float64)
    mg_avail = np.zeros(T, dtype=bool)
    if MARGIN_PQ.exists():
        mg_all_dt = ds.dataset(MARGIN_PQ).scanner(
            columns=["pit_avail_date"], filter=ds.field("pit_avail_date") <= cutoff
        ).to_table().column("pit_avail_date").to_pylist()
        src_max["margin_pit_avail"] = max((str(x)[:10] for x in mg_all_dt if x), default="")
        mg = ds.dataset(MARGIN_PQ).scanner(
            columns=["pit_avail_date", "code", "rzjme"],
            filter=(ds.field("pit_avail_date") >= cal[0]) & (ds.field("pit_avail_date") <= cutoff),
        ).to_table().to_pandas()
        if not mg.empty:
            mg["pav"] = mg["pit_avail_date"].astype(str).str[:10]
            mg["c6"] = mg["code"].astype(str).str.zfill(6)
            mg = mg[mg["c6"].isin(c2j)]
            ti_m = mg["pav"].map(d2i)
            valid_m = ti_m.notna()
            if valid_m.any():
                t_m = ti_m[valid_m].to_numpy(np.int32)
                j_m = mg.loc[valid_m, "c6"].map(c2j).to_numpy(np.int32)
                v_m = (mg.loc[valid_m, "rzjme"].fillna(0.0).to_numpy(np.float64) / 1e8).astype(np.float64)
                mg_net_yi[t_m, j_m] = v_m
                mg_avail[np.unique(t_m)] = True
        del mg
    else:
        src_max["margin_pit_avail"] = ""
        warnings.append("margin_parquet_missing")

    # 6. Dual-Layer PIT Stock Memberships: SW2 (131) + SUB_THEME (60)
    sw = pd.read_parquet(SW_PIT_PQ)
    sw_cut = sw[sw["start_date"].astype(str).str[:10] <= cutoff].copy()
    xwalk = _build_sw2014_crosswalk(sw_cut)
    sw_cut["sw2_res"] = sw_cut["sw2"].fillna(sw_cut["industry_code"].map(xwalk))
    sw_cut = sw_cut[sw_cut["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")

    heat_cols = [
        "trade_date", "theme_layer", "theme_name",
        "flash_avail_flag", "flash_cnt", "ir_avail_flag", "ir_cnt_1d",
        "broker_report_avail_flag_t1", "broker_report_share_t1",
    ]
    h_full = pd.read_parquet(HEAT_PIT_PQ, columns=heat_cols)
    h_cut = h_full[h_full["trade_date"].astype(str).str[:10] <= cutoff].copy()
    del h_full
    sw2_list = sorted(h_cut[h_cut["theme_layer"] == "SW2"]["theme_name"].unique().tolist())
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    n_sw2 = len(sw2_list)

    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    sw3_events: dict[int, list[tuple[str, str]]] = defaultdict(list)
    tmp_sw: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for r in sw_cut.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6))
        if j is None:
            continue
        sd_s = str(r.start_date)[:10]
        si = sw2_to_idx.get(str(r.sw2_res))
        if si is not None:
            tmp_sw[j].append((bisect.bisect_left(full_cal, sd_s), si))
        if pd.notna(r.sw3) and str(r.sw3) in SW3_TO_SUB:
            sw3_events[j].append((sd_s, str(r.sw3)))

    for j, lst in tmp_sw.items():
        lst.sort(key=lambda x: x[0])
        for k_i, (ti_s_f, si) in enumerate(lst):
            ti_e_f = lst[k_i + 1][0] if k_i + 1 < len(lst) else T_full
            s, e = max(0, ti_s_f - win_start_idx), min(T, ti_e_f - win_start_idx)
            if e > s:
                stock_sw2[s:e, j] = si

    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_names = [x[1] for x in td.SUB_THEME_DEFS]
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}
    n_sub = len(sub_ids)

    mainop_rx = {
        sub_to_idx[tid]: re.compile("|".join(td._w(t) for t in terms))
        for tid, terms in MAINOP_STRICT_TERMS.items()
    }

    cb = pd.read_parquet(CB_PIT_PQ, columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct"])
    cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= cutoff].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["c6"].isin(c2j)]

    sub_mask_mainop = np.zeros((T, N), dtype=np.uint64)
    cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values(["c6", "pit_avail_date", "report_date"], kind="mergesort")
    item_strs = cb_mp["item_name"].astype(str).tolist()
    item_cache: dict[str, int] = {}
    for s_it in set(item_strs):
        mv = 0
        for si, rx in mainop_rx.items():
            if rx.search(s_it):
                mv |= (1 << si)
        item_cache[s_it] = mv
    ok_arr = (cb_mp["revenue_pct"].isna() | (cb_mp["revenue_pct"] >= 0.12)).to_numpy()
    c6_arr = cb_mp["c6"].to_numpy()
    pav_arr = cb_mp["pit_avail_date"].astype(str).str[:10].to_numpy()
    rdt_arr = cb_mp["report_date"].astype(str).to_numpy()
    mv_arr = [item_cache[s] for s in item_strs]
    pav_ti_cache = {p: bisect.bisect_left(full_cal, p) for p in set(pav_arr)}

    cur_c6 = None
    cur_key = None
    events_m: list[tuple[int, int]] = []
    any_ok, ok_mv, h2_cnt, h2_mv, cur_ti = False, 0, 0, 0, T_full

    def _flush_c6(c6_val: str | None, evs: list[tuple[int, int]]) -> None:
        if c6_val is None or not evs:
            return
        j = c2j[c6_val]
        for k_i, (ti_p_f, m_val) in enumerate(evs):
            ti_e_f = evs[k_i + 1][0] if k_i + 1 < len(evs) else T_full
            s, e = max(0, ti_p_f - win_start_idx), min(T, ti_e_f - win_start_idx)
            if m_val and e > s:
                sub_mask_mainop[s:e, j] |= np.uint64(m_val)

    for c6_v, pav_v, rdt_v, is_ok, mv_v in zip(c6_arr, pav_arr, rdt_arr, ok_arr, mv_arr):
        key = (c6_v, pav_v, rdt_v)
        if key != cur_key:
            if cur_key is not None and cur_ti < T_full:
                events_m.append((cur_ti, ok_mv if any_ok else h2_mv))
            if c6_v != cur_c6:
                _flush_c6(cur_c6, events_m)
                cur_c6 = c6_v
                events_m = []
            cur_key = key
            cur_ti = pav_ti_cache[pav_v]
            any_ok, ok_mv, h2_cnt, h2_mv = False, 0, 0, 0
        if is_ok:
            any_ok = True
            ok_mv |= mv_v
        if h2_cnt < 2:
            h2_mv |= mv_v
            h2_cnt += 1
    if cur_key is not None and cur_ti < T_full:
        events_m.append((cur_ti, ok_mv if any_ok else h2_mv))
    _flush_c6(cur_c6, events_m)

    for j, evs in sw3_events.items():
        evs.sort(key=lambda x: x[0])
        for k_i, (sd_s, sw3_nm) in enumerate(evs):
            ti_s_f = bisect.bisect_left(full_cal, sd_s)
            ti_e_f = bisect.bisect_left(full_cal, evs[k_i + 1][0]) if k_i + 1 < len(evs) else T_full
            m_val = 0
            for tid in SW3_TO_SUB.get(sw3_nm, []):
                m_val |= (1 << sub_to_idx[tid])
            s, e = max(0, ti_s_f - win_start_idx), min(T, ti_e_f - win_start_idx)
            if m_val and e > s:
                sub_mask_mainop[s:e, j] |= np.uint64(m_val)

    for r in cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].itertuples(index=False):
        j = c2j[r.c6]
        ti_s_f = bisect.bisect_left(full_cal, str(r.pit_avail_date)[:10])
        if ti_s_f >= T_full:
            continue
        s, e = max(0, ti_s_f - win_start_idx), min(T, ti_s_f + 500 - win_start_idx)
        if e <= s:
            continue
        m_val = 0
        for part in re.split(r"[+、,，()（）]", str(r.item_name or "")):
            for tid in KPL_TO_SUB.get(part.strip(), []):
                m_val |= (1 << sub_to_idx[tid])
        if m_val:
            sub_mask_mainop[s:e, j] |= np.uint64(m_val)

    kpl_max_dt = ""
    if KPL_JSONL.exists():
        kpl_min_dt = full_cal[max(0, win_start_idx - 185)] if win_start_idx > 0 else "2020-04-01"
        with open(KPL_JSONL, encoding="utf-8") as fk:
            for line in fk:
                if not line.strip():
                    continue
                d = json.loads(line)
                dt_s = str(d.get("date", ""))[:10]
                if dt_s < "2020-04-01" or dt_s > cutoff:
                    continue
                if dt_s > kpl_max_dt:
                    kpl_max_dt = dt_s
                if dt_s < kpl_min_dt and win_start_idx > 0:
                    continue
                ti_k_f = bisect.bisect_left(full_cal, dt_s)
                if ti_k_f >= T_full:
                    continue
                s, e = max(0, ti_k_f - win_start_idx), min(T, ti_k_f + 180 - win_start_idx)
                if e <= s:
                    continue
                for p in d.get("plates", []):
                    tids = KPL_TO_SUB.get(str(p.get("plate", "")).strip(), [])
                    for st in p.get("stocks", []):
                        j = c2j.get(str(st[0]).zfill(6))
                        if j is None:
                            continue
                        sub_s = set(tids)
                        if len(st) > 2 and st[2]:
                            sub_s.update(KPL_TO_SUB.get(str(st[2]).strip(), []))
                        m_val = 0
                        for tid in sub_s:
                            m_val |= (1 << sub_to_idx[tid])
                        if m_val:
                            sub_mask_mainop[s:e, j] |= np.uint64(m_val)
    else:
        warnings.append("kpl_plates_merged_missing")
    src_max["kpl_merged"] = kpl_max_dt

    for (ti_z_f, j), tids in zt_tags_daily.items():
        s, e = max(0, ti_z_f - win_start_idx), min(T, ti_z_f + 120 - win_start_idx)
        if e > s:
            m_val = 0
            for tid in tids:
                m_val |= (1 << sub_to_idx[tid])
            if m_val:
                sub_mask_mainop[s:e, j] |= np.uint64(m_val)

    # Precompute daily market aggregates & stock conditions
    valid_px = ht & (~is_st) & list_ok & np.isfinite(ret1)
    mkt_amt_yi = amt_yi.sum(axis=1).astype(np.float64)
    vp_cnt = valid_px.sum(axis=1)
    mkt_ew_1d = np.where(vp_cnt > 0, np.where(valid_px, ret1, 0.0).sum(axis=1) / np.maximum(vp_cnt, 1), 0.0)

    is_vol_up = valid_px & (ret1 >= 0.02) & np.isfinite(vol_ma5) & (vol > vol_ma5)
    is_vol_dn = valid_px & (ret1 <= -0.02) & np.isfinite(vol_ma5) & (vol > vol_ma5)
    is_big_up = valid_px & (amt_yi >= 15.0) & (ret1 >= 0.03)
    is_big_up5 = valid_px & (amt_yi >= 15.0) & (ret1 >= 0.05)
    is_big_dn = valid_px & (amt_yi >= 15.0) & (ret1 <= -0.03)
    is_strong_5 = valid_px & (ret1 >= 0.05) & np.isfinite(vol_ma5) & (vol >= 1.3 * vol_ma5)

    is_rel_up = valid_px & ((ret1 - mkt_ew_1d[:, None]) >= 0.015) & np.isfinite(vol_ma5) & (vol > vol_ma5)
    is_rel_dn = valid_px & ((ret1 - mkt_ew_1d[:, None]) <= -0.015) & np.isfinite(vol_ma5) & (vol > vol_ma5)
    up_amt_mat = np.where(is_vol_up, amt_yi, 0.0).astype(np.float64)
    dn_amt_mat = np.where(is_vol_dn, amt_yi, 0.0).astype(np.float64)
    rup_amt_mat = np.where(is_rel_up, amt_yi, 0.0).astype(np.float64)
    rdn_amt_mat = np.where(is_rel_dn, amt_yi, 0.0).astype(np.float64)
    tot_amt_mat = np.where(ht & (~is_st), amt_yi, 0.0).astype(np.float64)
    is_yizi_up = is_zt & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & np.isfinite(op_pct) & (op_pct >= lim_vec - 0.004)
    zt_amt_mat = np.where(is_zt, tot_amt_mat, 0.0).astype(np.float64)
    yizi_amt_mat = np.where(is_yizi_up, tot_amt_mat, 0.0).astype(np.float64)
    mkt_zt_amt_yi = zt_amt_mat.sum(axis=1).astype(np.float64)
    mkt_yizi_amt_yi = yizi_amt_mat.sum(axis=1).astype(np.float64)
    mkt_yizi_cnt = is_yizi_up.sum(axis=1).astype(np.int32)

    def aggregate_layer(layer_type: str) -> dict[str, np.ndarray]:
        K = n_sw2 if layer_type == "SW2" else n_sub
        out = {
            "n_const": np.zeros((T, K), dtype=np.int32), "amt_yi": np.zeros((T, K), dtype=np.float64),
            "zt_amt_yi": np.zeros((T, K), dtype=np.float64), "yizi_amt_yi": np.zeros((T, K), dtype=np.float64),
            "yizi_cnt": np.zeros((T, K), dtype=np.int32), "up_amt_yi": np.zeros((T, K), dtype=np.float64),
            "dn_amt_yi": np.zeros((T, K), dtype=np.float64), "rup_amt_yi": np.zeros((T, K), dtype=np.float64),
            "rdn_amt_yi": np.zeros((T, K), dtype=np.float64), "big_up_cnt": np.zeros((T, K), dtype=np.int32),
            "big_up5_cnt": np.zeros((T, K), dtype=np.int32), "big_dn_cnt": np.zeros((T, K), dtype=np.int32),
            "zt_cnt": np.zeros((T, K), dtype=np.int32), "el20_cnt": np.zeros((T, K), dtype=np.int32),
            "early_seal_cnt": np.zeros((T, K), dtype=np.int32), "consec_zt_cnt": np.zeros((T, K), dtype=np.int32),
            "lhb_inst_cnt": np.zeros((T, K), dtype=np.int32), "lhb_inst_net_yi": np.zeros((T, K), dtype=np.float64),
            "beacon08_cnt": np.zeros((T, K), dtype=np.int32), "beacon05_cnt": np.zeros((T, K), dtype=np.int32),
            "beacon08_net_yi": np.zeros((T, K), dtype=np.float64), "mg_net_yi": np.zeros((T, K), dtype=np.float64),
            "reg_5d_cnt": np.zeros((T, K), dtype=np.int32), "ew_ret1": np.full((T, K), np.nan, dtype=np.float64),
            "ew_fwd_cc1": np.full((T, K), np.nan, dtype=np.float64), "ew_fwd_cc2": np.full((T, K), np.nan, dtype=np.float64),
            "ew_fwd_cc5": np.full((T, K), np.nan, dtype=np.float64), "ew_fwd_oc1": np.full((T, K), np.nan, dtype=np.float64),
            "ew_fwd_oc2": np.full((T, K), np.nan, dtype=np.float64), "fwd_zt_cnt1": np.zeros((T, K), dtype=np.int32),
            "new_strong_5d": np.zeros((T, K), dtype=np.int32),
        }
        strong_any = is_strong_5 | is_zt
        strong_5d_cnt = np.zeros((T, N), dtype=np.int32)
        cs_st = np.cumsum(strong_any.astype(np.int32), axis=0)
        for t in range(T):
            strong_5d_cnt[t] = cs_st[t] - (cs_st[t - 5] if t >= 5 else 0)
        was_strong_prior = np.zeros((T, N), dtype=bool)
        was_strong_prior[5:] = strong_any[:-5]
        is_new_strong_5d = (strong_5d_cnt > 0) & (~was_strong_prior)

        if layer_type == "SW2":
            for t in range(T):
                w = stock_sw2[t]
                m_w = w >= 0
                if not np.any(m_w):
                    continue
                m_vp = m_w & valid_px[t]
                ws = w[m_vp]
                out["n_const"][t] = np.bincount(ws, minlength=K)
                for key, mat in (
                    ("amt_yi", tot_amt_mat), ("zt_amt_yi", zt_amt_mat), ("yizi_amt_yi", yizi_amt_mat),
                    ("yizi_cnt", is_yizi_up), ("up_amt_yi", up_amt_mat), ("dn_amt_yi", dn_amt_mat),
                    ("rup_amt_yi", rup_amt_mat), ("rdn_amt_yi", rdn_amt_mat), ("big_up_cnt", is_big_up),
                    ("big_up5_cnt", is_big_up5), ("big_dn_cnt", is_big_dn), ("zt_cnt", is_zt),
                    ("el20_cnt", is_20_elastic), ("early_seal_cnt", is_early_seal), ("consec_zt_cnt", is_consec_zt),
                    ("lhb_inst_cnt", is_inst_buy), ("lhb_inst_net_yi", lhb_inst_net_yi),
                    ("beacon08_cnt", is_beacon_08), ("beacon05_cnt", is_beacon_05),
                    ("new_strong_5d", is_new_strong_5d),
                ):
                    out[key][t] = np.bincount(w[m_w], weights=mat[t, m_w], minlength=K)
                out["beacon08_net_yi"][t] = np.bincount(w[m_w], weights=np.where(is_beacon_08[t, m_w], lhb_inst_net_yi[t, m_w], 0.0), minlength=K)
                if mg_avail[t]:
                    out["mg_net_yi"][t] = np.bincount(w[m_w], weights=mg_net_yi[t, m_w], minlength=K)
                out["reg_5d_cnt"][t] = np.bincount(w[m_w], weights=(reg_5d_mat[t, m_w] > 0), minlength=K)

                r_s = np.bincount(ws, weights=ret1[t, m_vp], minlength=K)
                cnt = out["n_const"][t]
                ok_c = cnt > 0
                out["ew_ret1"][t, ok_c] = r_s[ok_c] / cnt[ok_c]
                for col_out, f_arr in (
                    ("ew_fwd_cc1", fwd_cc_1d), ("ew_fwd_cc2", fwd_cc_2d), ("ew_fwd_cc5", fwd_cc_5d),
                    ("ew_fwd_oc1", fwd_oc_1d), ("ew_fwd_oc2", fwd_oc_2d),
                ):
                    mf = m_w & np.isfinite(f_arr[t])
                    if np.any(mf):
                        cf = np.bincount(w[mf], minlength=K)
                        sf = np.bincount(w[mf], weights=f_arr[t, mf], minlength=K)
                        okf = cf > 0
                        out[col_out][t, okf] = sf[okf] / cf[okf]
                if t + 1 < T:
                    out["fwd_zt_cnt1"][t] = np.bincount(w[m_w], weights=is_zt[t + 1, m_w], minlength=K)
        else:
            for si in range(K):
                mem = (sub_mask_mainop & np.uint64(1 << si)) != 0
                m_vp = mem & valid_px
                cnt = m_vp.sum(axis=1)
                out["n_const"][:, si] = cnt
                out["amt_yi"][:, si] = (tot_amt_mat * mem).sum(axis=1)
                out["zt_amt_yi"][:, si] = (zt_amt_mat * mem).sum(axis=1)
                out["yizi_amt_yi"][:, si] = (yizi_amt_mat * mem).sum(axis=1)
                out["yizi_cnt"][:, si] = (is_yizi_up & mem).sum(axis=1)
                out["up_amt_yi"][:, si] = (up_amt_mat * mem).sum(axis=1)
                out["dn_amt_yi"][:, si] = (dn_amt_mat * mem).sum(axis=1)
                out["rup_amt_yi"][:, si] = (rup_amt_mat * mem).sum(axis=1)
                out["rdn_amt_yi"][:, si] = (rdn_amt_mat * mem).sum(axis=1)
                out["big_up_cnt"][:, si] = (is_big_up & mem).sum(axis=1)
                out["big_up5_cnt"][:, si] = (is_big_up5 & mem).sum(axis=1)
                out["big_dn_cnt"][:, si] = (is_big_dn & mem).sum(axis=1)
                out["zt_cnt"][:, si] = (is_zt & mem).sum(axis=1)
                out["el20_cnt"][:, si] = (is_20_elastic & mem).sum(axis=1)
                out["early_seal_cnt"][:, si] = (is_early_seal & mem).sum(axis=1)
                out["consec_zt_cnt"][:, si] = (is_consec_zt & mem).sum(axis=1)
                out["lhb_inst_cnt"][:, si] = (is_inst_buy & mem).sum(axis=1)
                out["lhb_inst_net_yi"][:, si] = (lhb_inst_net_yi * mem).sum(axis=1)
                out["beacon08_cnt"][:, si] = (is_beacon_08 & mem).sum(axis=1)
                out["beacon05_cnt"][:, si] = (is_beacon_05 & mem).sum(axis=1)
                out["beacon08_net_yi"][:, si] = (lhb_inst_net_yi * (is_beacon_08 & mem)).sum(axis=1)
                out["mg_net_yi"][:, si] = np.where(mg_avail, (mg_net_yi * mem).sum(axis=1), 0.0)
                out["reg_5d_cnt"][:, si] = ((reg_5d_mat > 0) & mem).sum(axis=1)
                out["new_strong_5d"][:, si] = (is_new_strong_5d & mem).sum(axis=1)

                r_s = np.where(m_vp, ret1, 0.0).sum(axis=1)
                ok_c = cnt > 0
                out["ew_ret1"][ok_c, si] = r_s[ok_c] / cnt[ok_c]
                for col_out, f_arr in (
                    ("ew_fwd_cc1", fwd_cc_1d), ("ew_fwd_cc2", fwd_cc_2d), ("ew_fwd_cc5", fwd_cc_5d),
                    ("ew_fwd_oc1", fwd_oc_1d), ("ew_fwd_oc2", fwd_oc_2d),
                ):
                    mf = mem & np.isfinite(f_arr)
                    cf = mf.sum(axis=1)
                    sf = np.where(mf, f_arr, 0.0).sum(axis=1)
                    okf = cf > 0
                    out[col_out][okf, si] = sf[okf] / cf[okf]
                out["fwd_zt_cnt1"][:-1, si] = (is_zt[1:] & mem[:-1]).sum(axis=1)
        return out

    agg_sw2 = aggregate_layer("SW2")
    agg_sub = aggregate_layer("SUB_THEME")

    # 7. News/Flash + IR QA + Broker Report heat <= cutoff
    def extract_hist_heat(layer_name: str, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        K = len(names)
        n2i = {nm: i for i, nm in enumerate(names)}
        fl_cnt = np.zeros((T, K), dtype=np.float64)
        fl_av = np.zeros(T, dtype=bool)
        ir_cnt = np.zeros((T, K), dtype=np.float64)
        br_sh = np.full((T, K), np.nan, dtype=np.float64)
        br_av = np.zeros(T, dtype=bool)
        sub_h = h_cut[(h_cut["theme_layer"] == layer_name) & (h_cut["trade_date"].astype(str).str[:10] >= cal[0])]
        for r in sub_h.itertuples(index=False):
            ti = d2i.get(str(r.trade_date)[:10])
            ki = n2i.get(str(r.theme_name))
            if ti is None or ki is None:
                continue
            if int(r.flash_avail_flag or 0) == 1 and str(r.trade_date)[:10] <= "2026-11-11":
                fl_av[ti] = True
                if pd.notna(r.flash_cnt):
                    fl_cnt[ti, ki] = float(r.flash_cnt)
            if int(r.ir_avail_flag or 0) == 1 and pd.notna(r.ir_cnt_1d):
                ir_cnt[ti, ki] = float(r.ir_cnt_1d)
            if int(r.broker_report_avail_flag_t1 or 0) == 1:
                br_av[ti] = True
                if pd.notna(r.broker_report_share_t1):
                    br_sh[ti, ki] = float(r.broker_report_share_t1)
        return fl_cnt, fl_av, ir_cnt, br_sh, br_av

    fl_sw2, fl_av_sw2, ir_sw2, br_sw2, br_av_sw2 = extract_hist_heat("SW2", sw2_list)
    fl_sub, fl_av_sub, ir_sub, br_sub, br_av_sub = extract_hist_heat("SUB_THEME", sub_names)
    ir_h_mask = h_cut["ir_avail_flag"].fillna(0).astype(int) == 1
    br_h_mask = h_cut["broker_report_avail_flag_t1"].fillna(0).astype(int) == 1
    max_heat_ir_dt = str(h_cut.loc[ir_h_mask, "trade_date"].max())[:10] if ir_h_mask.any() else "2026-11-27"
    src_max["heat_pq_broker"] = str(h_cut.loc[br_h_mask, "trade_date"].max())[:10] if br_h_mask.any() else ""

    sw2_ac, hist_sw2 = None, None
    if cutoff > "2026-11-11" and FLASH_DELTA_PQ.exists():
        rows_fl: list[tuple[str, str, str]] = []
        if cal[0] <= "2026-11-12" and FLASH_DB.exists():
            cf = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
            rows_fl.extend(cf.execute(
                "SELECT pub_datetime_cst, title, content FROM flash_news "
                "WHERE pub_datetime_cst >= '2026-11-11 15:00:00' AND pub_datetime_cst <= ?",
                ("2026-11-11 21:49:05",),
            ).fetchall())
            cf.close()
        fl_d = pd.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst", "title", "content"])
        fl_d = fl_d[fl_d["pub_datetime_cst"].astype(str).str[:10] <= cutoff]
        src_max["flash_news_delta"] = str(fl_d["pub_datetime_cst"].astype(str).max())[:10] if not fl_d.empty else ""
        min_fl_scan = (pd.Timestamp(cal[0]) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
        fl_d = fl_d[fl_d["pub_datetime_cst"].astype(str).str[:10] >= min_fl_scan]
        if not fl_d.empty:
            rows_fl.extend(zip(fl_d["pub_datetime_cst"].astype(str), fl_d["title"].astype(str), fl_d["content"].astype(str)))

        sw2_ac, _, hist_sw2 = td.load_pit_sw2_table(cutoff)
        ac_to_sw2 = {i: sw2_to_idx[nm] for i, nm in enumerate(sw2_ac) if nm in sw2_to_idx}
        lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(True, cutoff, set(hist_sw2.keys()), sw2_ac)
        out_buf = (ctypes.c_int32 * 512)()
        gold_sub_i, gold_sw2_i = sub_to_idx["SUB_GOLD_PRECIOUS"], sw2_to_idx["贵金属"]
        fl_tot_d = np.zeros(T, dtype=np.int32)

        pdts = [str(r[0] or "") for r in rows_fl]
        if pdts:
            dp = np.array([x[:10] for x in pdts], "<U10")
            tp = np.array([x[11:19] or "00:00:00" for x in pdts], "<U8")
            pl = np.searchsorted(full_cal_arr, dp, side="left")
            pr = np.searchsorted(full_cal_arr, dp, side="right")
            is_tr = (pl < T_full) & (full_cal_arr[np.minimum(pl, T_full - 1)] == dp)
            ei_arr = np.where(is_tr & (tp < "15:00:00"), pl, pr).astype(np.int32)

            for ei_f, (pdt, ttl, cnt) in zip(ei_arr, rows_fl):
                if ei_f < win_start_idx or ei_f >= T_full or full_cal[ei_f] <= "2026-11-11":
                    continue
                ti_l = int(ei_f - win_start_idx)
                fl_tot_d[ti_l] += 1
                txt = f"{ttl or ''}\n{cnt or ''}"
                b = txt.encode("utf-8", errors="ignore")
                n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
                subs_h: set[int] = set()
                sw2s_h: set[int] = set()
                d_raw = pdt[:10]
                for k_i in range(n_hits):
                    s_ids, w_ids, sinfo = pat_meta[out_buf[k_i]]
                    if s_ids:
                        subs_h.update(s_ids)
                    for wi_ac in (w_ids or ()):
                        if wi_ac in ac_to_sw2:
                            sw2s_h.add(ac_to_sw2[wi_ac])
                    if sinfo and d_raw >= sinfo[1]:
                        s2_nm = td.resolve_stock_sw2_asof(hist_sw2, sinfo[0], d_raw)
                        if s2_nm in sw2_to_idx:
                            sw2s_h.add(sw2_to_idx[s2_nm])
                if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
                    subs_h.add(gold_sub_i)
                    sw2s_h.add(gold_sw2_i)
                if any(ch in txt for ch in ("(", "（", ".S", ".B")):
                    for mc in sc_mod.RE_CODE6_STRICT.finditer(txt):
                        s2_nm = td.resolve_stock_sw2_asof(hist_sw2, mc.group(1), d_raw)
                        if s2_nm in sw2_to_idx:
                            sw2s_h.add(sw2_to_idx[s2_nm])
                for si in subs_h:
                    fl_sub[ti_l, si] += 1.0
                for wi in sw2s_h:
                    fl_sw2[ti_l, wi] += 1.0
        lib.ac_free(ac_obj)
        for t_i in range(T):
            if cal[t_i] > "2026-11-11" and fl_tot_d[t_i] >= 50:
                fl_av_sw2[t_i] = True
                fl_av_sub[t_i] = True
    elif cutoff > "2026-11-11":
        src_max["flash_news_delta"] = ""
        warnings.append("flash_news_delta_parquet_missing")
    else:
        src_max["flash_news_delta"] = "2026-11-11"

    if IR_DB.exists():
        ci = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
        ir_max_row = ci.execute("SELECT max(pub_datetime_cst) FROM ir_qa WHERE substr(pub_datetime_cst, 1, 10) <= ?", (cutoff,)).fetchone()
        src_max["ir_qa"] = str(ir_max_row[0] or "")[:10] if ir_max_row else ""
        if cutoff > max_heat_ir_dt:
            min_ir_scan = max(f"{max_heat_ir_dt} 15:00:00", (pd.Timestamp(cal[0]) - pd.Timedelta(days=20)).strftime("%Y-%m-%d 00:00:00"))
            ir_rows = ci.execute(
                "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
                "WHERE pub_datetime_cst >= ? AND substr(pub_datetime_cst, 1, 10) <= ?",
                (min_ir_scan, cutoff),
            ).fetchall()
            if ir_rows:
                if sw2_ac is None or hist_sw2 is None:
                    sw2_ac, _, hist_sw2 = td.load_pit_sw2_table(cutoff)
                lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(False, cutoff, set(), sw2_ac)
                out_buf = (ctypes.c_int32 * 512)()
                gold_sub_i = sub_to_idx["SUB_GOLD_PRECIOUS"]
                for sc, pdt, ttl, ftxt in ir_rows:
                    pdt_s = str(pdt or "")
                    dp, tp = pdt_s[:10], pdt_s[11:19] or "00:00:00"
                    pl = bisect.bisect_left(full_cal, dp)
                    pr = bisect.bisect_right(full_cal, dp)
                    ei_f = pl if (pl < T_full and full_cal[pl] == dp and tp < "15:00:00") else pr
                    if ei_f < win_start_idx or ei_f >= T_full or full_cal[ei_f] <= max_heat_ir_dt:
                        continue
                    ei = ei_f - win_start_idx
                    c6 = str(sc or "").zfill(6)
                    s2_nm = td.resolve_stock_sw2_asof(hist_sw2, c6, cal[ei])
                    if s2_nm in sw2_to_idx:
                        ir_sw2[ei, sw2_to_idx[s2_nm]] += 1.0
                    txt = f"{ttl or ''}\n{ftxt or ''}"
                    b = txt.encode("utf-8", errors="ignore")
                    n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
                    subs_h = set()
                    for k_i in range(n_hits):
                        s_ids = pat_meta[out_buf[k_i]][0]
                        if s_ids:
                            subs_h.update(s_ids)
                    if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
                        subs_h.add(gold_sub_i)
                    for si in subs_h:
                        ir_sub[ei, si] += 1.0
                lib.ac_free(ac_obj)
        ci.close()
    else:
        src_max["ir_qa"] = ""
        warnings.append("cninfo_ir_qa_db_missing")

    # 7b. Live Broker Reports Bridge (> max_heat_br_dt, matching build_w0_3_pit_flash_ir_heat.py T-1 5d share)
    max_heat_br_dt = src_max.get("heat_pq_broker", "") or "2026-11-27"
    if cutoff > max_heat_br_dt and (BROKER_STK_PQ.exists() or BROKER_DELTA_PQ.exists()):
        min_br_scan = (pd.Timestamp(max_heat_br_dt) - pd.Timedelta(days=25)).strftime("%Y-%m-%d")
        if sw2_ac is None or hist_sw2 is None:
            sw2_ac, _, hist_sw2 = td.load_pit_sw2_table(cutoff)
        ac_to_sw2_br = {i: sw2_to_idx[nm] for i, nm in enumerate(sw2_ac) if nm in sw2_to_idx}
        lib_br, ac_br, pat_br = sc_mod.build_ac_matcher(False, cutoff, set(), sw2_ac)
        out_buf_br = (ctypes.c_int32 * 512)()
        gold_sub_br, gold_sw2_br = sub_to_idx["SUB_GOLD_PRECIOUS"], sw2_to_idx["贵金属"]
        br_sw2_cnt = np.zeros((T, len(sw2_list)), dtype=np.float64)
        br_sub_cnt = np.zeros((T, len(sub_names)), dtype=np.float64)
        br_tot_d = np.zeros(T, dtype=np.int32)
        seen_ic: set[str] = set()
        max_br_pub = max_heat_br_dt

        stk_frames = []
        for bp in (BROKER_STK_PQ, BROKER_DELTA_PQ):
            if not bp.exists():
                continue
            cols_avail = [c for c in ("publish_date", "code", "name", "title", "industry_name", "info_code") if c in pq.ParquetFile(bp).schema.names]
            dfb = pd.read_parquet(bp, columns=cols_avail)
            dfb["publish_date"] = dfb["publish_date"].astype(str).str[:10]
            dfb = dfb[(dfb["publish_date"] >= min_br_scan) & (dfb["publish_date"] <= cutoff)]
            if not dfb.empty:
                for c_req in ("name", "info_code", "industry_name"):
                    if c_req not in dfb.columns:
                        dfb[c_req] = ""
                stk_frames.append(dfb[["publish_date", "code", "name", "title", "industry_name", "info_code"]])
        if stk_frames:
            df_st_b = pd.concat(stk_frames, ignore_index=True)
            for pdt, code, nm, title, ind, ic in zip(
                df_st_b["publish_date"], df_st_b["code"], df_st_b["name"],
                df_st_b["title"], df_st_b["industry_name"], df_st_b["info_code"],
            ):
                key_ic = str(ic or "").strip() or f"{pdt}|{str(code or '').zfill(6)}|{str(title or '')[:30]}"
                if key_ic in seen_ic:
                    continue
                seen_ic.add(key_ic)
                if pdt > max_br_pub:
                    max_br_pub = pdt
                ei_f = bisect.bisect_left(full_cal, pdt)
                if ei_f < win_start_idx or ei_f >= T_full:
                    continue
                ti_l = ei_f - win_start_idx
                br_tot_d[ti_l] += 1
                c6 = str(code or "").strip().zfill(6)
                sw2s: set[int] = set()
                if len(c6) == 6 and c6.isdigit():
                    s2_nm = td.resolve_stock_sw2_asof(hist_sw2, c6, full_cal[ei_f])
                    if s2_nm in sw2_to_idx:
                        sw2s.add(sw2_to_idx[s2_nm])
                ind_s = str(ind or "").strip()
                txt = f"{title or ''}\n{nm or ''}\n{ind_s}"
                b = txt.encode("utf-8", errors="ignore")
                n_h = lib_br.ac_scan_unique(ac_br, b, len(b), out_buf_br, 512)
                subs, ac_sw2s = set(), set()
                for k_i in range(n_h):
                    s_ids, w_ids, _ = pat_br[out_buf_br[k_i]]
                    if s_ids:
                        subs.update(s_ids)
                    for wi_ac in (w_ids or ()):
                        if wi_ac in ac_to_sw2_br:
                            ac_sw2s.add(ac_to_sw2_br[wi_ac])
                if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
                    subs.add(gold_sub_br)
                    ac_sw2s.add(gold_sw2_br)
                if not sw2s:
                    if ind_s in sw2_to_idx:
                        sw2s.add(sw2_to_idx[ind_s])
                    elif ac_sw2s:
                        sw2s.update(ac_sw2s)
                for wi in sw2s:
                    br_sw2_cnt[ti_l, wi] += 1.0
                for si in subs:
                    br_sub_cnt[ti_l, si] += 1.0

        if BROKER_IND_PQ.exists():
            df_in_b = pd.read_parquet(BROKER_IND_PQ, columns=["publish_date", "title", "industry_name"])
            df_in_b["publish_date"] = df_in_b["publish_date"].astype(str).str[:10]
            df_in_b = df_in_b[(df_in_b["publish_date"] >= min_br_scan) & (df_in_b["publish_date"] <= cutoff)]
            for pdt, title, ind in zip(df_in_b["publish_date"], df_in_b["title"], df_in_b["industry_name"]):
                if pdt > max_br_pub:
                    max_br_pub = pdt
                ei_f = bisect.bisect_left(full_cal, pdt)
                if ei_f < win_start_idx or ei_f >= T_full:
                    continue
                ti_l = ei_f - win_start_idx
                br_tot_d[ti_l] += 1
                ind_s = str(ind or "").strip()
                sw2s = {sw2_to_idx[ind_s]} if ind_s in sw2_to_idx else set()
                txt = f"{title or ''}\n{ind_s}"
                b = txt.encode("utf-8", errors="ignore")
                n_h = lib_br.ac_scan_unique(ac_br, b, len(b), out_buf_br, 512)
                subs = set()
                for k_i in range(n_h):
                    s_ids, w_ids, _ = pat_br[out_buf_br[k_i]]
                    if s_ids:
                        subs.update(s_ids)
                    for wi_ac in (w_ids or ()):
                        if wi_ac in ac_to_sw2_br:
                            sw2s.add(ac_to_sw2_br[wi_ac])
                if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
                    subs.add(gold_sub_br)
                    sw2s.add(gold_sw2_br)
                for wi in sw2s:
                    br_sw2_cnt[ti_l, wi] += 1.0
                for si in subs:
                    br_sub_cnt[ti_l, si] += 1.0
        lib_br.ac_free(ac_br)

        br_day_ok = br_tot_d > 0
        def _roll5_br_sh(cnt_2d: np.ndarray) -> np.ndarray:
            sh_o = np.full_like(cnt_2d, np.nan)
            for ti in range(T):
                if not br_day_ok[ti]:
                    continue
                lo = max(0, ti - 4)
                m_ok = br_day_ok[lo:ti + 1]
                if int(m_ok.sum()) < 3:
                    continue
                rs = cnt_2d[lo:ti + 1][m_ok].sum(axis=0)
                tot = float(rs.sum())
                sh_o[ti] = (rs / tot) if tot > 0.0 else 0.0
            return sh_o

        br_sw2_sh_live = _roll5_br_sh(br_sw2_cnt)
        br_sub_sh_live = _roll5_br_sh(br_sub_cnt)
        for ti in range(1, T):
            if cal[ti] <= max_heat_br_dt:
                continue
            if br_day_ok[ti - 1] and np.any(np.isfinite(br_sw2_sh_live[ti - 1])):
                br_sw2[ti] = br_sw2_sh_live[ti - 1]
                br_av_sw2[ti] = True
            if br_day_ok[ti - 1] and np.any(np.isfinite(br_sub_sh_live[ti - 1])):
                br_sub[ti] = br_sub_sh_live[ti - 1]
                br_av_sub[ti] = True
        src_max["heat_pq_broker"] = max_br_pub

    # 8. US Mapped Sector Overnight Returns (< cutoff)
    us_tks = sorted({t for lst in te.US_SECTOR_BASKETS.values() for t in lst})
    min_us_dt = pd.Timestamp(cal[0]) - pd.Timedelta(days=15) if win_start_idx > 0 else pd.Timestamp("2020-12-01")
    us_df = ds.dataset(US_ALL_PQ).scanner(
        columns=["date", "ticker", "adj_close"],
        filter=ds.field("ticker").isin(us_tks) & (ds.field("date") >= min_us_dt) & (ds.field("date") <= pd.Timestamp(cutoff)),
    ).to_table().to_pandas()
    us_df["dt"] = pd.to_datetime(us_df["date"]).dt.strftime("%Y-%m-%d")
    us_df = us_df[us_df["dt"] < cutoff].sort_values(["ticker", "dt"])
    src_max["us_all_daily"] = str(us_df["dt"].max()) if not us_df.empty else ""
    us_df["ret"] = us_df.groupby("ticker")["adj_close"].pct_change()
    us_sec_daily: dict[str, dict[str, float]] = {}
    all_us_dts: set[str] = set()
    for sec, lst in te.US_SECTOR_BASKETS.items():
        mp = us_df[us_df["ticker"].isin(lst)].dropna(subset=["ret"]).groupby("dt")["ret"].mean().to_dict()
        us_sec_daily[sec] = {str(k): float(v) for k, v in mp.items()}
        all_us_dts.update(us_sec_daily[sec].keys())
    us_dates = sorted(all_us_dts)

    def build_us_ret_mat(names: list[str], mapping: dict[str, str]) -> np.ndarray:
        K = len(names)
        mat = np.full((T, K), np.nan, dtype=np.float64)
        for t_i, d_s in enumerate(cal):
            ix = bisect.bisect_left(us_dates, d_s) - 1
            if ix < 0:
                continue
            udt = us_dates[ix]
            if (dt_mod.date.fromisoformat(d_s) - dt_mod.date.fromisoformat(udt)).days > 4:
                continue
            for ki, nm in enumerate(names):
                sec = mapping.get(nm)
                if sec and udt in us_sec_daily.get(sec, {}):
                    mat[t_i, ki] = us_sec_daily[sec][udt]
        return mat

    us_ret_sw2 = build_us_ret_mat(sw2_list, SW2_TO_US_SEC)
    us_ret_sub = build_us_ret_mat(sub_ids, SUB_TO_US_SEC)

    # Check source freshness warnings
    for k in ("zt_micro_tape", "lhb", "index_klines_sh000300", "cninfo_notices", "kpl_merged", "margin_pit_avail", "ir_qa", "heat_pq_broker"):
        v = src_max.get(k, "")
        if v and v < cutoff:
            warnings.append(f"{k}_lag({v}<{cutoff})")
    if cutoff > "2026-11-11" and (src_max.get("flash_news_delta", "") < cutoff or not fl_av_sw2[-1]):
        warnings.append(f"flash_news_delta_lag({src_max.get('flash_news_delta', '')}<{cutoff},fl_avail_last={bool(fl_av_sw2[-1])})")

    # 9. Compute All Factors per Layer, slice >= refresh_start, and score
    cal_arr = np.array(cal, dtype="<U10")
    all_true = np.ones(T, dtype=bool)

    def finalize_layer(
        layer_type: str, ids: list[str], names: list[str], agg: dict[str, np.ndarray],
        fl_cnt: np.ndarray, fl_av: np.ndarray, ir_cnt: np.ndarray, br_sh: np.ndarray, br_av: np.ndarray,
        us_ret_mat: np.ndarray,
    ) -> pd.DataFrame:
        K = len(names)
        amt = agg["amt_yi"]
        mkt_a = np.maximum(mkt_amt_yi[:, None], 1.0)
        amt_sh = amt / mkt_a
        amt_sh_1d_chg = np.zeros_like(amt_sh)
        amt_sh_1d_chg[1:] = amt_sh[1:] - amt_sh[:-1]

        amt_sh_2d = _rolling_mean(amt_sh, all_true, 2, 1)
        amt_sh_prev5 = np.full_like(amt_sh, np.nan)
        amt_sh_prev5[2:] = _rolling_mean(amt_sh, all_true, 5, 2)[:-2]
        amt_sh_2d_chg = np.where(np.isfinite(amt_sh_2d) & np.isfinite(amt_sh_prev5), amt_sh_2d - amt_sh_prev5, amt_sh_1d_chg)

        amt_20d_prior = np.full_like(amt, np.nan)
        amt_20d_prior[1:] = _rolling_mean(amt, all_true, 20, 5)[:-1]
        amt_surge_20d = np.where(amt_20d_prior > 0.1, amt / np.maximum(amt_20d_prior, 0.1), 1.0)

        spread_yi = agg["up_amt_yi"] - agg["dn_amt_yi"]
        spread_ratio = np.where(amt > 0.1, spread_yi / np.maximum(amt, 0.1), 0.0)
        spread_2d_yi = np.copy(spread_yi)
        spread_2d_yi[1:] += spread_yi[:-1]
        amt_2d = np.copy(amt)
        amt_2d[1:] += amt[:-1]
        spread_ratio_2d = np.where(amt_2d > 0.2, spread_2d_yi / np.maximum(amt_2d, 0.2), 0.0)
        spread_2d_bps = spread_2d_yi / mkt_a * 10000.0
        rel_sp_yi = agg["rup_amt_yi"] - agg["rdn_amt_yi"]
        rel_sp_ratio = np.where(amt > 0.1, rel_sp_yi / np.maximum(amt, 0.1), 0.0)
        rel_sp_2d_yi = np.copy(rel_sp_yi)
        rel_sp_2d_yi[1:] += rel_sp_yi[:-1]
        rel_sp_ratio_2d = np.where(amt_2d > 0.2, rel_sp_2d_yi / np.maximum(amt_2d, 0.2), 0.0)

        big_core_net = (agg["big_up_cnt"] - agg["big_dn_cnt"]).astype(np.int32)
        big_core_up_2d = agg["big_up_cnt"].copy()
        big_core_up_2d[1:] += agg["big_up_cnt"][:-1]

        zt_2d = agg["zt_cnt"].copy(); zt_2d[1:] += agg["zt_cnt"][:-1]
        el20_2d = agg["el20_cnt"].copy(); el20_2d[1:] += agg["el20_cnt"][:-1]
        early_2d = agg["early_seal_cnt"].copy(); early_2d[1:] += agg["early_seal_cnt"][:-1]
        consec_2d = agg["consec_zt_cnt"].copy(); consec_2d[1:] += agg["consec_zt_cnt"][:-1]
        early_seal_ratio_2d = np.where(zt_2d > 0, early_2d / np.maximum(zt_2d, 1), 0.0)

        lhb_inst_cnt_2d = agg["lhb_inst_cnt"].copy(); lhb_inst_cnt_2d[1:] += agg["lhb_inst_cnt"][:-1]
        lhb_inst_net_2d_yi = agg["lhb_inst_net_yi"].copy(); lhb_inst_net_2d_yi[1:] += agg["lhb_inst_net_yi"][:-1]
        beacon08_cnt_2d = agg["beacon08_cnt"].copy(); beacon08_cnt_2d[1:] += agg["beacon08_cnt"][:-1]
        beacon05_cnt_2d = agg["beacon05_cnt"].copy(); beacon05_cnt_2d[1:] += agg["beacon05_cnt"][:-1]
        beacon08_net_2d_yi = agg["beacon08_net_yi"].copy(); beacon08_net_2d_yi[1:] += agg["beacon08_net_yi"][:-1]

        mg_ratio = np.where(mg_avail[:, None] & (amt > 0.5), agg["mg_net_yi"] / np.maximum(amt, 0.5), np.nan)
        mg_2d_ratio = _rolling_mean(mg_ratio, mg_avail, 2, 1)
        mg_10d_prior = np.full_like(mg_ratio, np.nan)
        mg_10d_prior[2:] = _rolling_mean(mg_ratio, mg_avail, 10, 3)[:-2]
        margin_net_2d_chg = np.where(np.isfinite(mg_2d_ratio) & np.isfinite(mg_10d_prior), mg_2d_ratio - mg_10d_prior, np.nan)

        ew1 = agg["ew_ret1"]
        ex_mkt_1d = ew1 - mkt_ew_1d[:, None]
        ex_mkt_2d = np.copy(ex_mkt_1d)
        ex_mkt_2d[1:] = (1.0 + np.nan_to_num(ew1[:-1], nan=0.0)) * (1.0 + np.nan_to_num(ew1[1:], nan=0.0)) - (1.0 + mkt_ew_1d[:-1, None]) * (1.0 + mkt_ew_1d[1:, None])
        ex_mkt_2d[1:] = np.where(np.isfinite(ew1[1:]), ex_mkt_2d[1:], np.nan)

        ew_clean = np.nan_to_num(ew1, nan=0.0)
        ex_5d_prior = np.zeros_like(ew_clean)
        ex_10d_prior = np.zeros_like(ew_clean)
        theme_rel_5d = np.zeros_like(ew_clean)
        theme_rel_10d = np.zeros_like(ew_clean)
        for t in range(T):
            lo5c, lo10c = max(0, t - 4), max(0, t - 9)
            theme_rel_5d[t] = np.prod(1.0 + ew_clean[lo5c:t + 1], axis=0) - np.prod(1.0 + mkt_ew_1d[lo5c:t + 1, None], axis=0)
            theme_rel_10d[t] = np.prod(1.0 + ew_clean[lo10c:t + 1], axis=0) - np.prod(1.0 + mkt_ew_1d[lo10c:t + 1, None], axis=0)
            if t >= 1:
                lo5, lo10 = max(0, t - 5), max(0, t - 10)
                ex_5d_prior[t] = np.prod(1.0 + ew_clean[lo5:t], axis=0) - np.prod(1.0 + mkt_ew_1d[lo5:t, None], axis=0)
                ex_10d_prior[t] = np.prod(1.0 + ew_clean[lo10:t], axis=0) - np.prod(1.0 + mkt_ew_1d[lo10:t, None], axis=0)

        ew_v = np.where((agg["n_const"] >= 5) & np.isfinite(ew1), ew1, -999.0)
        zt_sh = np.where(agg["n_const"] >= 5, agg["zt_amt_yi"] / np.maximum(mkt_amt_yi[:, None], 1.0), -999.0)
        yz_sh = np.where(agg["n_const"] >= 5, agg["yizi_amt_yi"] / np.maximum(mkt_amt_yi[:, None], 1.0), -999.0)

        def _other_max(mat: np.ndarray, floor_v: float) -> np.ndarray:
            idx_m = np.argmax(mat, axis=1)
            top1 = mat[np.arange(T), idx_m]
            tmp = mat.copy()
            tmp[np.arange(T), idx_m] = -999.0
            top2 = np.max(tmp, axis=1)
            raw_o = np.where(np.arange(K)[None, :] == idx_m[:, None], top2[:, None], top1[:, None])
            return np.where(raw_o > -500.0, np.maximum(raw_o, floor_v), 0.0)

        other_top1_r1 = _other_max(ew_v, -1.0)
        other_top1_zt_amt_share = _other_max(zt_sh, 0.0)
        other_top1_yizi_amt_share = _other_max(yz_sh, 0.0)
        ext_zt_amt_share = np.maximum(mkt_zt_amt_yi[:, None] - agg["zt_amt_yi"], 0.0) / np.maximum(mkt_amt_yi[:, None], 1.0)
        ext_yizi_amt_share = np.maximum(mkt_yizi_amt_yi[:, None] - agg["yizi_amt_yi"], 0.0) / np.maximum(mkt_amt_yi[:, None], 1.0)
        ext_yizi_cnt = np.maximum(mkt_yizi_cnt[:, None] - agg["yizi_cnt"], 0)

        fl_tot = np.maximum(fl_cnt.sum(axis=1, keepdims=True), 1.0)
        fl_sh1 = np.where(fl_av[:, None], fl_cnt / fl_tot, np.nan)
        fl_sh5 = _rolling_mean(fl_sh1, fl_av, 5, 3)
        fl_sh7 = _rolling_mean(fl_sh1, fl_av, 7, 3)
        fl_1d_z60 = _rolling_z60(fl_sh1, fl_av, min_periods=20, min_sd=3e-4)
        fl_5d_z60 = _rolling_z60(fl_sh5, fl_av, min_periods=20, min_sd=2e-4)
        fl_7d_z60 = _rolling_z60(fl_sh7, fl_av, min_periods=20, min_sd=2e-4)

        ir_5d = _rolling_mean(ir_cnt, all_true, 5, 1) * 5.0
        ir_z60 = _rolling_z60(ir_5d, all_true, min_periods=20, min_sd=0.3)
        br_z60 = _rolling_z60(br_sh, br_av, min_periods=20, min_sd=1e-3)

        flow_impulse_2d = spread_ratio_2d * 0.5 + np.clip(amt_sh_2d_chg * 100.0, -2.0, 2.0) * 0.25 + np.clip(ex_mkt_2d * 10.0, -1.0, 1.0) * 0.25
        flow_10d_prev = np.zeros_like(flow_impulse_2d)
        flow_10d_prev[2:] = np.nan_to_num(_rolling_mean(spread_ratio, all_true, 10, 3)[:-2], nan=0.0) * 0.5
        rotation_velocity = flow_impulse_2d - flow_10d_prev

        cat_pulse = (np.nan_to_num(fl_1d_z60, nan=0.0) >= 0.70) | (np.nan_to_num(ir_z60, nan=0.0) >= 1.50)
        cat_waves_10d = np.zeros((T, K), dtype=np.int32)
        news_to_flow_spiral = np.zeros((T, K), dtype=np.float64)
        spiral_break_alert = np.zeros((T, K), dtype=np.int32)
        money_pos_day = (spread_ratio >= 0.12) & (np.nan_to_num(ex_mkt_1d, nan=0.0) >= 0.004)
        for t in range(T):
            lo10 = max(0, t - 9)
            for k in range(K):
                w_cnt, last_w, latest_w = 0, -999, -1
                for tt in range(lo10, t + 1):
                    if cat_pulse[tt, k] and (tt - last_w >= 2):
                        w_cnt += 1
                        last_w = tt
                        latest_w = tt
                cat_waves_10d[t, k] = w_cnt
                if latest_w >= max(0, t - 4) and w_cnt >= 1:
                    prior_hi = max(lo10, latest_w)
                    had_prior_flow = any(money_pos_day[tt, k] or zt_2d[tt, k] >= 2 for tt in range(lo10, prior_hi))
                    post_sp = float(np.mean(spread_ratio[latest_w:t + 1, k]))
                    post_ex = float(np.sum(np.nan_to_num(ex_mkt_1d[latest_w:t + 1, k], nan=0.0)))
                    if post_sp > 0.08 and post_ex > 0.005 and amt_surge_20d[t, k] >= 0.95:
                        spiral_val = (1.0 if had_prior_flow else 0.5) + min(w_cnt - 1, 2) * 0.5 + min(post_sp * 2.0, 1.0)
                        news_to_flow_spiral[t, k] = round(spiral_val, 3)
                extended = (ex_5d_prior[t, k] >= 0.05) or (ex_10d_prior[t, k] >= 0.10) or (
                    amt_20d_prior[t, k] >= 0.03 * mkt_amt_yi[t] and amt_surge_20d[t, k] >= 1.3
                )
                bleed_today = (
                    (spread_ratio[t, k] <= -0.12) and (np.nan_to_num(ex_mkt_1d[t, k], nan=0.0) <= -0.005) and (amt_surge_20d[t, k] >= 1.05)
                ) or (agg["big_dn_cnt"][t, k] >= 2)
                if extended and bleed_today:
                    spiral_break_alert[t, k] = 1

        diffusion_ratio_5d = np.where(agg["n_const"] > 0, agg["new_strong_5d"] / np.maximum(agg["n_const"], 1), 0.0)
        us_decouple = ((np.nan_to_num(us_ret_mat, nan=0.0) <= -0.015) & (np.nan_to_num(ex_mkt_2d, nan=0.0) >= 0.015) & (spread_ratio_2d > 0.05)).astype(np.int32)

        def cs_pct_rank(mat: np.ndarray) -> np.ndarray:
            rk = np.full_like(mat, 0.5, dtype=np.float64)
            for t in range(T):
                v = mat[t]
                m = np.isfinite(v) & (agg["n_const"][t] >= 2)
                if m.sum() >= 3:
                    rk[t, m] = pd.Series(np.round(v[m], 9)).rank(pct=True, method="average").to_numpy(np.float32)
            return rk

        rk_amt_sh_chg = cs_pct_rank(amt_sh_2d_chg)
        rk_spread_2d = cs_pct_rank(spread_ratio_2d)
        rk_rel_2d = cs_pct_rank(ex_mkt_2d)
        rk_rot_vel = cs_pct_rank(rotation_velocity)

        t_idx = np.repeat(np.arange(T, dtype=np.int32), K)
        k_idx = np.tile(np.arange(K, dtype=np.int32), T)
        fwd_mkt_2d = np.r_[((1 + mkt_ew_1d[1:-1]) * (1 + mkt_ew_1d[2:]) - 1.0) if T > 2 else np.array([]), np.full(min(2, T), np.nan)][:T, None]
        fwd_mkt_5d = np.r_[
            np.array([np.prod(1 + mkt_ew_1d[t + 1:t + 6]) - 1.0 for t in range(max(0, T - 5))]),
            np.full(min(5, T), np.nan),
        ][:T, None]
        df = pd.DataFrame({
            "trade_date": cal_arr[t_idx],
            "theme_layer": layer_type,
            "theme_id": np.array(ids, dtype=object)[k_idx],
            "theme_name": np.array(names, dtype=object)[k_idx],
            "n_const": agg["n_const"].ravel(),
            "amt_yi": np.round(amt.ravel(), 3),
            "mkt_amt_yi": np.round(np.repeat(mkt_amt_yi, K), 2),
            "amt_share": np.round(amt_sh.ravel(), 6),
            "amt_surge_20d": np.round(amt_surge_20d.ravel(), 4),
            "F_amt_share_1d_chg": np.round(amt_sh_1d_chg.ravel(), 6),
            "F_amt_share_2d_chg": np.round(amt_sh_2d_chg.ravel(), 6),
            "F_up_dn_spread_yi": np.round(spread_yi.ravel(), 3),
            "F_up_dn_spread_ratio": np.round(spread_ratio.ravel(), 4),
            "F_up_dn_spread_ratio_2d": np.round(spread_ratio_2d.ravel(), 4),
            "F_up_dn_spread_2d_bps": np.round(spread_2d_bps.ravel(), 2),
            "F_rel_spread_ratio": np.round(rel_sp_ratio.ravel(), 4),
            "F_rel_spread_ratio_2d": np.round(rel_sp_ratio_2d.ravel(), 4),
            "F_big_core_up": agg["big_up_cnt"].ravel(),
            "F_big_core_up5": agg["big_up5_cnt"].ravel(),
            "F_big_core_dn": agg["big_dn_cnt"].ravel(),
            "F_big_core_net": big_core_net.ravel(),
            "F_big_core_up_2d": big_core_up_2d.ravel(),
            "F_zt_1d": agg["zt_cnt"].ravel(),
            "F_zt_breadth_2d": zt_2d.ravel(),
            "F_20cm_elastic_cnt_2d": el20_2d.ravel(),
            "F_early_seal_cnt_2d": early_2d.ravel(),
            "F_early_seal_ratio_2d": np.round(early_seal_ratio_2d.ravel(), 4),
            "F_consec_zt_2d": consec_2d.ravel(),
            "F_lhb_inst_cnt_2d": lhb_inst_cnt_2d.ravel(),
            "F_lhb_inst_net_2d_yi": np.round(lhb_inst_net_2d_yi.ravel(), 3),
            "F_beacon_20cm_08_cnt_2d": beacon08_cnt_2d.ravel(),
            "F_beacon_20cm_05_cnt_2d": beacon05_cnt_2d.ravel(),
            "F_beacon_20cm_08_net_2d_yi": np.round(beacon08_net_2d_yi.ravel(), 3),
            "margin_avail_flag": np.repeat(mg_avail.astype(np.int8), K),
            "F_margin_net_2d_chg": np.round(margin_net_2d_chg.ravel(), 5),
            "F_rel_strength_1d": np.round(ex_mkt_1d.ravel(), 5),
            "F_rel_strength_2d": np.round(ex_mkt_2d.ravel(), 5),
            "ex_5d_prior": np.round(ex_5d_prior.ravel(), 5),
            "ex_10d_prior": np.round(ex_10d_prior.ravel(), 5),
            "theme_r1": np.round(ew1.ravel(), 5),
            "theme_rel_5d": np.round(theme_rel_5d.ravel(), 5),
            "theme_rel_10d": np.round(theme_rel_10d.ravel(), 5),
            "other_top1_r1": np.round(other_top1_r1.ravel(), 5),
            "other_top1_zt_amt_share": np.round(other_top1_zt_amt_share.ravel(), 5),
            "other_top1_yizi_amt_share": np.round(other_top1_yizi_amt_share.ravel(), 5),
            "ext_zt_amt_share": np.round(ext_zt_amt_share.ravel(), 5),
            "ext_yizi_amt_share": np.round(ext_yizi_amt_share.ravel(), 5),
            "ext_yizi_cnt": ext_yizi_cnt.ravel(),
            "flash_avail_flag": np.repeat(fl_av.astype(np.int8), K),
            "flash_cnt_1d": fl_cnt.ravel().astype(np.int32),
            "F_flash_1d_z60": np.round(fl_1d_z60.ravel(), 4),
            "F_news_delta_5d": np.round(fl_5d_z60.ravel(), 4),
            "F_news_delta_7d": np.round(fl_7d_z60.ravel(), 4),
            "F_ir_cnt_5d": np.round(ir_5d.ravel(), 2),
            "F_ir_z60": np.round(ir_z60.ravel(), 4),
            "F_broker_z60": np.round(br_z60.ravel(), 4),
            "us_ret_1d": np.round(us_ret_mat.ravel(), 5),
            "F_us_decouple_signal": us_decouple.ravel(),
            "F_reg_suppression_5d": agg["reg_5d_cnt"].ravel(),
            "F_rotation_velocity": np.round(rotation_velocity.ravel(), 4),
            "F_catalyst_waves_10d": cat_waves_10d.ravel(),
            "F_news_to_flow_spiral": news_to_flow_spiral.ravel(),
            "F_spiral_break_alert": spiral_break_alert.ravel(),
            "F_diffusion_new_5d": agg["new_strong_5d"].ravel(),
            "F_diffusion_relay_5d": np.round(diffusion_ratio_5d.ravel(), 4),
            "rk_amt_sh_2d_chg": np.round(rk_amt_sh_chg.ravel(), 4),
            "rk_spread_2d": np.round(rk_spread_2d.ravel(), 4),
            "rk_rel_2d": np.round(rk_rel_2d.ravel(), 4),
            "rk_rot_vel": np.round(rk_rot_vel.ravel(), 4),
            "fwd_ew_ex_1d": np.round((agg["ew_fwd_cc1"] - np.r_[mkt_ew_1d[1:], np.nan][:, None]).ravel(), 5),
            "fwd_ew_ex_2d": np.round((agg["ew_fwd_cc2"] - fwd_mkt_2d).ravel(), 5),
            "fwd_ew_ex_5d": np.round((agg["ew_fwd_cc5"] - fwd_mkt_5d).ravel(), 5),
            "fwd_oc_ex_1d": np.round((agg["ew_fwd_oc1"] - np.r_[mkt_ew_1d[1:], np.nan][:, None]).ravel(), 5),
            "fwd_oc_ex_2d": np.round((agg["ew_fwd_oc2"] - fwd_mkt_2d).ravel(), 5),
            "fwd_zt_cnt_1d": agg["fwd_zt_cnt1"].ravel(),
            "fwd_zt_rate_1d": np.round(np.where(agg["n_const"] > 0, agg["fwd_zt_cnt1"] / np.maximum(agg["n_const"], 1), 0.0).ravel(), 5),
        })
        df = df[df["trade_date"] >= refresh_start].reset_index(drop=True)
        return score_panel_all_tracks(df)

    df_sw2 = finalize_layer("SW2", sw2_list, sw2_list, agg_sw2, fl_sw2, fl_av_sw2, ir_sw2, br_sw2, br_av_sw2, us_ret_sw2)
    df_sub = finalize_layer("SUB_THEME", sub_ids, sub_names, agg_sub, fl_sub, fl_av_sub, ir_sub, br_sub, br_av_sub, us_ret_sub)
    return df_sw2, df_sub, src_max, warnings


def _read_meta_safe() -> dict[str, Any]:
    if not META_JSON.exists():
        return {}
    try:
        obj = json.loads(META_JSON.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _write_meta_table2_only(table2_meta: dict[str, Any]) -> None:
    """Update only meta['table2'] in feature_store_meta.json, preserving all Table 1 fields intact."""
    meta = _read_meta_safe()
    meta["table2"] = table2_meta
    _atomic_write_json(meta, META_JSON)


def _run_main_locked(args: argparse.Namespace) -> int:
    t0 = time.time()
    mode = args.mode
    if mode == "incremental" and not OUT_PARQ.exists():
        print("[WARN] Table 2 parquet does not exist; falling back to --mode full", flush=True)
        mode = "full"

    full_cal = _load_full_calendar(args.cutoff)
    if not full_cal:
        msg = "guard_abort: a_daily_missing_or_empty"
        prev = _read_meta_safe().get("table2", {})
        if isinstance(prev, dict):
            prev_w = list(prev.get("warnings", []))
            prev["warnings"] = prev_w + [msg]
            prev["updated_at"] = dt_mod.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _write_meta_table2_only(prev)
        print(f"[ERROR] {msg}; preserving existing Table 2 untouched.", flush=True)
        return 1

    cutoff = full_cal[-1]
    guard_warnings: list[str] = []
    old_num_rows = 0

    if mode == "incremental":
        old_dt_tbl = pq.read_table(OUT_PARQ, columns=["trade_date"])
        old_num_rows = old_dt_tbl.num_rows
        old_dates = sorted(set(old_dt_tbl.column("trade_date").to_pylist()))
        if not old_dates:
            print("[WARN] Existing Table 2 is empty; falling back to --mode full", flush=True)
            mode = "full"
        else:
            old_max = old_dates[-1]
            if cutoff < old_max:
                msg = f"guard_abort: a_daily_max({cutoff}) < existing_table2_max({old_max})"
                prev = _read_meta_safe().get("table2", {})
                if isinstance(prev, dict):
                    prev["warnings"] = [msg]
                    prev["updated_at"] = dt_mod.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    _write_meta_table2_only(prev)
                print(f"[ERROR] {msg}; preserving existing Table 2 untouched.", flush=True)
                return 1
            if cutoff == old_max:
                guard_warnings.append(f"a_daily_unchanged_from_existing({cutoff})")
            n_tail = max(1, min(args.inc_days, len(old_dates)))
            refresh_start = old_dates[-n_tail]
            refresh_idx_full = bisect.bisect_left(full_cal, refresh_start)
            win_start_idx = max(0, refresh_idx_full - max(args.warmup_days, 75))

    if mode == "full":
        refresh_start = full_cal[0]
        win_start_idx = 0

    df_sw2_new, df_sub_new, src_max, src_warnings = _build_window_panel(full_cal, win_start_idx, refresh_start, cutoff)
    warnings = guard_warnings + src_warnings

    # Validate newly computed slice
    if df_sw2_new.empty or df_sub_new.empty:
        msg = f"guard_abort: empty_recomputed_slice(sw2={len(df_sw2_new)}, sub={len(df_sub_new)})"
        prev = _read_meta_safe().get("table2", {})
        if isinstance(prev, dict):
            prev["warnings"] = warnings + [msg]
            prev["updated_at"] = dt_mod.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _write_meta_table2_only(prev)
        print(f"[ERROR] {msg}; preserving existing Table 2 untouched.", flush=True)
        return 1

    if mode == "incremental":
        old_tbl = pq.read_table(OUT_PARQ, filters=[("trade_date", "<", refresh_start)])
        old_df = old_tbl.to_pandas()
        old_sw2 = old_df[old_df["theme_layer"] == "SW2"]
        old_sub = old_df[old_df["theme_layer"] == "SUB_THEME"]
        df_final = pd.concat([old_sw2, df_sw2_new, old_sub, df_sub_new], ignore_index=True)
        del old_tbl, old_df, old_sw2, old_sub
    else:
        df_final = pd.concat([df_sw2_new, df_sub_new], ignore_index=True)

    df_final = df_final[ARROW_SCHEMA.names]
    if len(df_final) == 0 or (mode == "incremental" and len(df_final) < old_num_rows):
        msg = f"guard_abort: row_count_regression(new={len(df_final)} < old={old_num_rows})"
        prev = _read_meta_safe().get("table2", {})
        if isinstance(prev, dict):
            prev["warnings"] = warnings + [msg]
            prev["updated_at"] = dt_mod.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _write_meta_table2_only(prev)
        print(f"[ERROR] {msg}; preserving existing Table 2 untouched.", flush=True)
        return 1

    if df_final.duplicated(["trade_date", "theme_layer", "theme_id"]).any():
        raise RuntimeError("guard_abort: duplicate (trade_date, theme_layer, theme_id) keys detected")

    latest_rows = df_final[df_final["trade_date"] == cutoff]
    if latest_rows["theme_layer"].value_counts().to_dict() != {"SW2": 131, "SUB_THEME": 60}:
        raise RuntimeError(f"guard_abort: unexpected latest day counts: {latest_rows['theme_layer'].value_counts().to_dict()}")

    for f in ARROW_SCHEMA:
        if pa.types.is_floating(f.type):
            arr = df_final[f.name].to_numpy(dtype=np.float64)
            if np.isinf(arr).any():
                raise RuntimeError(f"guard_abort: inf detected in column {f.name}")

    tbl_final = pa.Table.from_pandas(df_final, schema=ARROW_SCHEMA, preserve_index=False)
    _atomic_write_parquet(tbl_final, OUT_PARQ)
    elapsed = round(time.time() - t0, 2)
    file_sha256 = _sha256_file(OUT_PARQ)

    mm_dt = pc.min_max(tbl_final.column("trade_date")).as_py()
    d_min, d_max = str(mm_dt["min"]), str(mm_dt["max"])
    n_days = int(len(pc.unique(tbl_final.column("trade_date"))))
    layer_vc = {str(x["values"]): int(x["counts"]) for x in tbl_final.column("theme_layer").value_counts().to_pylist()}

    table2_meta = {
        "path": "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet",
        "rows": int(tbl_final.num_rows),
        "cols": int(tbl_final.num_columns),
        "core_feature_cols": 65,
        "data_as_of_date": d_max,
        "date_min": d_min,
        "date_max": d_max,
        "trading_days": n_days,
        "layers_row_counts": layer_vc,
        "mode": mode,
        "refreshed_from": refresh_start,
        "updated_at": dt_mod.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sha256": file_sha256,
        "elapsed_sec": elapsed,
        "file_size_mb": round(OUT_PARQ.stat().st_size / (1024 * 1024), 2),
        "source_max_dates": src_max,
        "warnings": warnings,
    }
    _write_meta_table2_only(table2_meta)
    print(
        f"[DONE] table2 mode={mode} | rows={tbl_final.num_rows:,} cols={tbl_final.num_columns} | "
        f"range={d_min}..{d_max} ({n_days}d) | refreshed>={refresh_start} | sha256={file_sha256[:16]}... | "
        f"elapsed={elapsed}s | warnings={warnings}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/refresh shared PIT Table 2: mainline_reflexivity_pit.parquet")
    ap.add_argument("--mode", choices=("incremental", "full"), default="incremental")
    ap.add_argument("--inc-days", type=int, default=5, help="Trailing existing trading days to refresh")
    ap.add_argument("--warmup-days", type=int, default=95, help="Warmup trading days before refresh_start")
    ap.add_argument("--cutoff", default=None, help="Optional YYYY-MM-DD cutoff (default: latest a_daily date)")
    args = ap.parse_args()

    lock_path = DATA_DIR / ".locks" / "feature_store_t2.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            return _run_main_locked(args)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())

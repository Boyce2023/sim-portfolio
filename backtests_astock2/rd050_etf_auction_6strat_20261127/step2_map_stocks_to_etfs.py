#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD050 Step 2: 100% PIT Four-Layer Stock -> ETF Mapping + T0 Daily Outcome Computation.
Layers:
  A. Primary Industry ETF:
     - primary_csrc_pit_etf (pure PIT CSRC)
     - primary_sw_pit_etf   (pure PIT SW2021 in_dt <= eff_sig_dt, fallback pre-2021-07-30 to CSRC)
     - primary_biz_pit_etf  (canonical primary_etf: PIT SW2021 + strictly <= eff_sig_dt zt_micro_tape main-biz refinement)
     - primary_sw_posthoc_etf (latest 2026 SW2021 snapshot for lookahead bias audit ONLY)
  B. Hyped / Active Theme ETF (hyped_etf):
     - Strictly <= eff_sig_dt active plate/theme from pools.plate / zt_micro_tape / kpl_plates (<=10d) / L2_kpl_plate_t1
  C. All Concept ETFs & Pure Piggyback ETFs (all_concept_etfs & piggyback_etfs):
     - Strictly <= eff_sig_dt KPL multi_tag_str & ZT tags (both T-1 only and 180d rolling)
     - piggyback_etfs = all_concept_etfs - {primary_etf, hyped_etf}
  D. Cross-sector consistency, stock-vs-ETF auction gap, and pre-2021 fixed-universe controls.

Also computes exact T0 intraday return, high_vs_open, close>open, and is_zt from a_daily + a_delisted_daily.
Supports --cutoff YYYY-MM-DD for end-to-end physical truncation verification.
Zero yfinance (D12). Peak RSS < 2.2 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import re
import resource
import sqlite3
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd050_etf_auction_6strat_20261127"
POOLS_PATH = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/pools_6strat_master_newfactors_pit.parquet"
BENCH_PATH = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/v20_daily_bench_20210104_20261125.parquet"
CSRC_PATH = f"{SIM}/data/csrc_industry_pit_clean.csv"
SW_STOCK_PATH = f"{SIM}/backtest/2026-10-08-sector/sw_stock.xls"
SW_CODE_PATH = f"{SIM}/backtest/2026-10-08-sector/sw_code.xls"
ZT_DB_PATH = f"{SIM}/data/zt_micro_tape_5y_pit.db"
KPL_PATH = f"{SIM}/data/kpl_plates_2018_2026_merged.jsonl"

GENERIC_TAGS = {
    "", "无", "其他", "ST板块", "次新股", "核准制次新股", "注册制次新股", "新股与次新股",
    "超跌", "超跌反弹", "业绩增长", "一季报增长", "中报增长", "三季报增长", "年报增长",
    "年报预增", "高送转", "送转填权", "填权", "股权转让", "实控人变更", "并购重组",
    "壳资源", "创投", "破净", "摘帽", "ST摘帽", "科创板", "创业板", "深股通", "沪股通",
    "海峡两岸", "西部大开发", "海南", "新疆", "福建", "深圳", "雄安新区", "黑龙江",
    "山东", "四川", "重庆", "上海", "广东", "浙江", "江苏", "安徽", "湖北", "湖南",
    "外贸", "一带一路", "自贸区", "RCEP", "统一大市场", "复牌", "公告", "增持", "回购",
}

# Ordered keyword -> ETF mapping for concepts, themes, and main-business descriptions
# Format: (list_of_keywords, etf_code, theme_family)
CONCEPT_RULES = [
    # Semi / Chips
    (["半导体设备", "光刻机", "光刻胶", "晶圆", "塑封压机", "封装设备", "封测设备", "刻蚀"], "159516", "semi"),
    (["半导体", "芯片", "集成电路", "存储芯片", "HBM", "先进封装", "第三代半导体", "碳化硅", "EDA", "MCU", "IGBT", "摩尔线程"], "512480", "semi"),
    (["科创芯片"], "588200", "semi"),
    # Comms / Optical / Compute
    (["光模块", "CPO", "光通信", "算力", "东数西算", "数据中心", "服务器", "液冷", "通信", "5G", "6G", "光纤", "铜缆", "高速连接", "印制电路板", "PCB", "覆铜板"], "515880", "comms"),
    # Consumer Electronics / Display / Electronics
    (["消费电子", "苹果概念", "苹果链", "果链", "无线耳机", "折叠屏", "智能穿戴", "华为手机", "华为概念", "华为海思", "华为", "AI手机", "AIPC", "AI眼镜", "VR/AR/MR", "虚拟现实", "MR", "AR", "VR"], "159732", "elec"),
    (["面板", "OLED", "LED", "元器件", "电子", "光学光电子", "被动元件", "传感器", "仪器仪表"], "515260", "elec"),
    # AI / Software / Cloud / Data / Fintech
    (["人工智能", "AI应用", "端侧AI", "AIGC", "大模型", "ChatGPT", "Sora", "Kimi", "DeepSeek", "算力租赁", "机器视觉", "脑机接口"], "159819", "ai"),
    (["云计算", "IDC", "云办公"], "516510", "ai"),
    (["大数据", "数据要素", "数字经济", "数据安全", "web3.0", "Web3", "数字藏品"], "515400", "ai"),
    (["信创", "国产软件", "操作系统", "鸿蒙", "华为欧拉", "工业软件", "办公软件", "财税数字化"], "159540", "ai"),
    (["金融科技", "互联网金融", "数字货币", "跨境支付", "区块链", "蚂蚁金服"], "159851", "fintech"),
    (["软件", "IT服务", "网络安全", "计算机", "智慧政务", "智慧城市", "工业互联网", "物联网", "电子政务"], "515230", "ai"),
    # Media / Gaming / Film / Education
    (["游戏", "网游", "手游", "云游戏"], "159869", "media"),
    (["影视", "院线", "短剧", "传媒", "文化传媒", "网红经济", "抖音概念", "元宇宙", "出版", "广告", "文创", "谷子经济", "IP经济", "超高清视频", "体育产业"], "512980", "media"),
    (["教育", "在线教育", "职业教育"], "513360", "media"),
    # Robotics / Industrial Automation / Machinery
    (["机器人", "人形机器人", "减速器", "丝杠", "机器狗", "伺服", "传感器"], "562500", "robot"),
    (["工业母机", "数控机床", "高端制造", "新型工业化", "智能制造", "自动化", "压缩机", "通用设备"], "159667", "mfg"),
    (["工程机械", "挖掘机", "重卡", "叉车"], "560280", "mfg"),
    (["专用设备"], "516320", "mfg"),
    # Defense / Aerospace / Low-Altitude
    (["低空经济", "飞行汽车", "eVTOL", "通用航空", "无人机"], "159378", "defense"),
    (["卫星", "商业航天", "卫星导航", "北斗"], "159206", "defense"),
    (["航空航天", "航天", "大飞机", "航空发动机"], "159638", "defense"),
    (["军工", "国防", "航母", "导弹", "雷达", "兵装", "军民融合", "高端装备"], "512660", "defense"),
    # Auto / EV / Intelligent Driving / Battery
    (["智能驾驶", "无人驾驶", "车路云", "自动驾驶", "智能汽车", "智能座舱"], "515250", "auto"),
    (["汽车零部件", "汽车配件", "汽车类", "汽车整车", "热管理", "一体化压铸", "汽配"], "516110", "auto"),
    (["新能源汽车", "新能源车", "特斯拉", "比亚迪", "华为汽车", "小米汽车", "飞行汽车"], "515030", "auto"),
    (["锂电池", "固态电池", "钠离子电池", "电池", "动力电池", "电解液", "正极", "负极", "隔膜", "锂矿", "锂电"], "159755", "new_energy"),
    (["储能", "充电桩", "换电", "虚拟电厂"], "159566", "new_energy"),
    # Solar / Wind / New Energy / Power / Grid
    (["光伏", "HJT", "TOPCon", "钙钛矿", "逆变器", "硅料", "硅片"], "515790", "new_energy"),
    (["风电", "氢能源", "氢燃料电池", "燃料电池", "新能源", "电气设备", "碳中和", "抽水蓄能", "BIPV"], "516160", "new_energy"),
    (["电网设备", "智能电网", "特高压", "变压器", "电力物联网", "输变电", "开关柜", "电源"], "159326", "power"),
    (["绿色电力", "绿电"], "562550", "power"),
    (["电力", "核电", "火电", "水电", "热力", "可控核聚变", "热电"], "159611", "power"),
    # Cyclicals / Metals / Gold / Rare Earth / Energy / Chem / Materials
    (["黄金", "贵金属", "金矿"], "517520", "cyc"),
    (["稀土", "永磁", "磁材"], "516150", "cyc"),
    (["铜", "铝", "工业有色", "小金属", "钴", "镍", "钼", "钨", "锑", "锡", "有色金属", "有色"], "512400", "cyc"),
    (["煤炭", "焦煤", "焦炭"], "515220", "cyc"),
    (["钢铁", "特钢", "铁矿"], "515210", "cyc"),
    (["石油", "石化", "油气", "天然气", "页岩气", "可燃冰", "煤化工", "油服"], "561360", "cyc"),
    (["化工", "氟化工", "磷化工", "化肥", "农药", "化纤", "钛白粉", "纯碱", "民爆", "染料", "塑料", "聚氨酯", "有机硅"], "516020", "cyc"),
    (["新材料", "非金属材料", "碳纤维", "石墨烯", "金刚石", "超导", "PEEK", "电子特气", "气凝胶"], "516710", "cyc"),
    # Real Estate / Infra / Building Materials / Env / Transport
    (["建材", "水泥", "玻璃", "玻纤", "装配式建筑", "防水"], "159745", "infra"),
    (["房地产", "地产链", "物业", "租售同权", "保障房", "城中村", "新型城镇化"], "512200", "infra"),
    (["基础建设", "基建", "水利", "地下管网", "轨道交通", "高铁", "建筑装饰", "园林", "装修", "工程建设", "雅下水电", "城镇化"], "516950", "infra"),
    (["环保", "水务", "核污染", "污水处理", "固废", "垃圾分类", "土壤修复", "节能环保"], "512580", "infra"),
    (["物流", "快递", "冷链", "统一大市场物流"], "516910", "trans"),
    (["航运", "港口", "交运", "机场", "航空运输", "铁路", "高速公路", "海洋经济", "中俄贸易"], "561320", "trans"),
    # Consumer / Food / Liquor / Appliance / Retail / Tourism
    (["白酒", "酿酒", "啤酒", "黄酒"], "512690", "cons"),
    (["食品饮料", "食品安全", "预制菜", "乳业", "调味品", "休闲食品", "饮料"], "515170", "cons"),
    (["家电", "热泵", "智能家居", "小家电"], "159996", "cons"),
    (["家居", "家具"], "515730", "cons"),
    (["旅游", "酒店", "免税", "餐饮", "冰雪产业", "景区"], "159766", "cons"),
    (["零售", "商业百货", "跨境电商", "电子商务", "服装家纺", "纺织", "美容护理", "化妆品", "医美", "多胎", "二胎", "养老", "宠物", "母婴", "电子烟", "烟草", "大消费", "平台经济", "供销社", "代糖", "包装印刷", "造纸"], "159928", "cons"),
    # Healthcare / Pharma / Devices / TCM
    (["创新药", "生物医药", "减肥药", "CRO", "CAR-T", "重组蛋白", "基因测序"], "159992", "med"),
    (["中药", "中成药"], "560080", "med"),
    (["医疗器械", "体外诊断", "内窥镜", "齿科", "眼科"], "159883", "med"),
    (["医疗", "医疗服务", "民营医院", "互联网医疗"], "512170", "med"),
    (["医药", "病毒防治", "新冠", "流感", "原料药", "化学制药", "医药商业", "辅助生殖", "大麻"], "512010", "med"),
    # Agriculture / Hog
    (["猪肉", "养猪", "养殖", "鸡肉", "水产", "饲料", "宠物食品"], "159865", "agri"),
    (["农业", "转基因", "粮食", "种业", "乡村振兴", "林业", "农机"], "159825", "agri"),
    # Financials / SOE / Dividend
    (["券商", "证券", "参股券商", "金融概念", "多元金融", "期货"], "512000", "fin"),
    (["银行"], "512800", "fin"),
    (["保险", "非银"], "512070", "fin"),
    (["国企改革", "国有企业", "央企", "中字头"], "512950", "fin"),
    (["高股息", "红利"], "515080", "fin"),
]

# SW2021 Level-2 -> ETF mapping (covers all 128 SW2 values cleanly)
SW2_TO_ETF = {
    "半导体": "512480",
    "消费电子": "159732",
    "元件": "515260",
    "光学光电子": "515260",
    "其他电子Ⅱ": "515260",
    "电子化学品Ⅱ": "516710",
    "通信设备": "515880",
    "通信服务": "515050",
    "计算机设备": "512720",
    "IT服务Ⅱ": "512720",
    "软件开发": "515230",
    "广告营销": "512980",
    "影视院线": "516620",
    "出版": "512980",
    "游戏Ⅱ": "159869",
    "数字媒体": "512980",
    "电视广播Ⅱ": "512980",
    "体育Ⅱ": "512980",
    "通用设备": "159667",
    "专用设备": "516320",
    "自动化设备": "562500",
    "工程机械": "560280",
    "轨交设备Ⅱ": "516320",
    "航空装备Ⅱ": "159638",
    "航天装备Ⅱ": "159638",
    "航海装备Ⅱ": "512660",
    "地面兵装Ⅱ": "512660",
    "军工电子Ⅱ": "512660",
    "汽车零部件": "516110",
    "乘用车": "515030",
    "商用车": "516110",
    "汽车服务": "516110",
    "摩托车及其他": "516110",
    "电池": "159755",
    "光伏设备": "515790",
    "风电设备": "516160",
    "电网设备": "159326",
    "其他电源设备Ⅱ": "159566",
    "电机Ⅱ": "562500",
    "电力": "159611",
    "燃气Ⅱ": "561360",
    "工业金属": "560860",
    "贵金属": "517520",
    "小金属": "516150",
    "能源金属": "512400",
    "金属新材料": "516710",
    "非金属材料Ⅱ": "516710",
    "煤炭开采": "515220",
    "焦炭Ⅱ": "515220",
    "普钢": "515210",
    "特钢Ⅱ": "515210",
    "冶钢原料": "515210",
    "油气开采Ⅱ": "561360",
    "油服工程": "561360",
    "炼化及贸易": "561360",
    "化学原料": "516020",
    "化学制品": "516020",
    "化学纤维": "516020",
    "塑料": "516020",
    "橡胶": "516020",
    "农化制品": "516020",
    "装修建材": "159745",
    "水泥": "159745",
    "玻璃玻纤": "159745",
    "房地产开发": "512200",
    "房地产服务": "512200",
    "基础建设": "516950",
    "专业工程": "516950",
    "房屋建设Ⅱ": "516950",
    "装修装饰Ⅱ": "159745",
    "工程咨询服务Ⅱ": "516950",
    "环境治理": "512580",
    "环保设备Ⅱ": "512580",
    "物流": "516910",
    "航运港口": "561320",
    "航空机场": "561320",
    "铁路公路": "561320",
    "白酒Ⅱ": "512690",
    "非白酒": "512690",
    "饮料乳品": "515170",
    "休闲食品": "515170",
    "调味发酵品Ⅱ": "515170",
    "食品加工": "515170",
    "一般零售": "159928",
    "贸易Ⅱ": "159928",
    "互联网电商": "159928",
    "专业连锁Ⅱ": "159928",
    "旅游零售Ⅱ": "159766",
    "白色家电": "159996",
    "黑色家电": "159996",
    "小家电": "159996",
    "厨卫电器": "159996",
    "家电零部件Ⅱ": "159996",
    "照明设备Ⅱ": "159996",
    "家居用品": "515730",
    "包装印刷": "159928",
    "造纸": "159928",
    "文娱用品": "159928",
    "纺织制造": "159928",
    "服装家纺": "159928",
    "饰品": "159928",
    "旅游及景区": "159766",
    "酒店餐饮": "159766",
    "教育": "513360",
    "专业服务": "512720",
    "本地生活服务Ⅱ": "159928",
    "美容护理": "159928",
    "化妆品": "159928",
    "个护用品": "159928",
    "医疗美容": "512170",
    "化学制药": "512010",
    "生物制品": "159992",
    "中药Ⅱ": "560080",
    "医疗器械": "159883",
    "医疗服务": "512170",
    "医药商业": "512010",
    "养殖业": "159865",
    "饲料": "159865",
    "种植业": "159825",
    "农产品加工": "159825",
    "农业综合Ⅱ": "159825",
    "渔业": "159825",
    "林业Ⅱ": "159825",
    "动物保健Ⅱ": "159865",
    "证券Ⅱ": "512000",
    "国有大型银行Ⅱ": "512800",
    "股份制银行Ⅱ": "512800",
    "城商行Ⅱ": "512800",
    "农商行Ⅱ": "512800",
    "保险Ⅱ": "512070",
    "多元金融": "512070",
    "综合Ⅱ": "510500",
}

SW3_OVERRIDES = {
    "半导体设备": "159516",
    "分立器件": "512480",
    "数字芯片设计": "512480",
    "模拟芯片设计": "512480",
    "集成电路封测": "512480",
    "集成电路制造": "512480",
    "半导体材料": "516710",
    "锂电专用设备": "159755",
    "光伏加工设备": "515790",
    "风电零部件": "516160",
    "风电整机": "516160",
    "机床工具": "159667",
    "机器人": "562500",
    "工业机器人": "562500",
    "印刷电路板": "515880",
    "印制电路板": "515880",
    "消费电子零部件及组装": "159732",
    "品牌消费电子": "159732",
    "黄金": "517520",
    "稀土": "516150",
    "磁性材料": "516150",
    "锂": "159755",
    "铜": "560860",
    "铝": "560860",
    "医疗研发外包": "159992",
    "疫苗": "159992",
    "血液制品": "512010",
    "体外诊断": "159883",
    "医疗耗材": "159883",
    "医疗设备": "159883",
}

CSRC_TO_ETF = {
    "C39": "515260",  # 计算机通信电子设备 -> 电子ETF (or refine by name)
    "C38": "516160",  # 电气机械 -> 新能源ETF
    "I65": "515230",  # 软件信息技术 -> 软件ETF
    "C26": "516020",  # 化工 -> 化工ETF
    "C35": "516320",  # 专用设备 -> 高端装备ETF
    "C27": "512010",  # 医药 -> 医药ETF
    "C36": "516110",  # 汽车 -> 汽车ETF
    "C34": "159667",  # 通用设备 -> 工业母机ETF
    "F52": "159928",  # 零售 -> 消费ETF
    "K70": "512200",  # 房地产 -> 房地产ETF
    "L72": "512720",  # 商务服务 -> 计算机ETF (广告/服务等)
    "F51": "159928",  # 批发 -> 消费ETF
    "C33": "515210",  # 金属制品 -> 钢铁ETF
    "D44": "159611",  # 电力热力 -> 电力ETF
    "C29": "516020",  # 橡胶塑料 -> 化工ETF
    "C30": "159745",  # 非金属矿物 -> 建材ETF
    "C32": "512400",  # 有色冶炼 -> 有色金属ETF
    "E48": "516950",  # 土木建筑 -> 基建ETF
    "I64": "512980",  # 互联网 -> 传媒ETF
    "M74": "516950",  # 专业技术服务 -> 基建/工程咨询
    "C40": "515260",  # 仪器仪表 -> 电子ETF
    "C14": "515170",  # 食品制造 -> 食品饮料ETF
    "C13": "159825",  # 农副食品 -> 农业ETF
    "R87": "516620",  # 广播电视电影 -> 影视ETF
    "C17": "159928",  # 纺织 -> 消费ETF
    "R86": "512980",  # 新闻出版 -> 传媒ETF
    "E50": "159745",  # 建筑装饰 -> 建材ETF
    "C18": "159928",  # 服装 -> 消费ETF
    "C37": "512660",  # 铁路船舶航空航天 -> 军工ETF
    "N77": "512580",  # 生态环保 -> 环保ETF
    "C15": "512690",  # 酒饮料 -> 酒ETF
    "J67": "512000",  # 资本市场 -> 券商ETF
    "C22": "159928",  # 造纸 -> 消费ETF
    "N78": "512580",  # 公共设施 -> 环保ETF
    "D45": "561360",  # 燃气 -> 石油ETF
    "C24": "159928",  # 文教工美 -> 消费ETF
    "C28": "516020",  # 化纤 -> 化工ETF
    "C23": "159928",  # 印刷 -> 消费ETF
    "C42": "512580",  # 废弃资源 -> 环保ETF
    "G54": "561320",  # 道路运输 -> 交运ETF
    "A03": "159865",  # 畜牧业 -> 养殖ETF
    "C21": "515730",  # 家具 -> 家居家电ETF
    "C41": "516320",  # 其他制造 -> 高端装备ETF
    "C25": "561360",  # 石油加工 -> 石油ETF
    "G55": "561320",  # 水上运输 -> 交运ETF
    "P83": "513360",  # 教育 -> 教育ETF
    "C19": "159928",  # 皮革制鞋 -> 消费ETF
    "B06": "515220",  # 煤炭开采 -> 煤炭ETF
    "C31": "515210",  # 黑色金属冶炼 -> 钢铁ETF
    "C20": "515730",  # 木材家具 -> 家居家电ETF
    "I63": "515880",  # 电信卫星传输 -> 通信ETF
    "M73": "512010",  # 研究试验 -> 医药ETF/科技
    "Q84": "512170",  # 卫生 -> 医疗ETF
    "G59": "516910",  # 仓储物流 -> 物流ETF
    "E49": "516950",  # 建筑安装 -> 基建ETF
    "B07": "561360",  # 油气开采 -> 石油ETF
    "D46": "512580",  # 水生产供应 -> 环保ETF
    "B09": "512400",  # 有色矿采 -> 有色金属ETF
    "A05": "159825",  # 农林牧渔服务 -> 农业ETF
    "B11": "561360",  # 开采辅助 -> 石油ETF
    "G58": "516910",  # 多式联运 -> 物流ETF
    "H62": "159766",  # 餐饮 -> 旅游ETF
    "G56": "561320",  # 航空运输 -> 交运ETF
    "J69": "512070",  # 其他金融 -> 证券保险ETF
    "E47": "516950",  # 房屋建筑 -> 基建ETF
    "S91": "510500",  # 综合 -> 中证500ETF
    "A04": "159825",  # 渔业 -> 农业ETF
    "A01": "159825",  # 农业 -> 农业ETF
    "J66": "512800",  # 银行 -> 银行ETF
    "R88": "512980",  # 文化艺术 -> 传媒ETF
    "B10": "159745",  # 非金属矿 -> 建材ETF
    "B08": "515210",  # 黑色矿 -> 钢铁ETF
    "L71": "512070",  # 租赁 -> 证券保险ETF
    "C43": "516320",  # 机械修理 -> 高端装备ETF
    "J68": "512070",  # 保险 -> 证券保险ETF
    "H61": "159766",  # 住宿 -> 旅游ETF
    "R89": "512980",  # 体育 -> 传媒ETF
    "A02": "159825",  # 林业 -> 农业ETF
    "M75": "515000",  # 科技推广 -> 科技ETF
    "G60": "516910",  # 邮政 -> 物流ETF
}

ETF_FAMILY = {
    "512480": "semi", "159995": "semi", "588200": "semi", "159516": "semi", "561980": "semi",
    "159732": "elec", "515260": "elec", "159997": "elec", "515000": "tech",
    "515880": "comms", "515050": "comms",
    "159819": "ai", "515070": "ai", "512720": "ai", "515230": "ai", "159852": "ai", "516510": "ai", "515400": "ai", "159540": "ai",
    "159851": "fintech",
    "512980": "media", "159869": "media", "516620": "media", "513360": "media",
    "562500": "robot", "159770": "robot",
    "515250": "auto", "516110": "auto", "515030": "auto",
    "512660": "defense", "512710": "defense", "516320": "mfg", "159638": "defense", "159378": "defense", "159206": "defense", "159667": "mfg", "560280": "mfg",
    "159755": "new_energy", "159566": "new_energy", "515790": "new_energy", "516160": "new_energy",
    "159611": "power", "562550": "power", "159326": "power",
    "512400": "cyc", "560860": "cyc", "517520": "cyc", "516150": "cyc", "515220": "cyc", "515210": "cyc", "561360": "cyc", "159697": "cyc", "516020": "cyc", "159870": "cyc", "516710": "cyc",
    "159745": "infra", "512200": "infra", "516950": "infra", "512580": "infra",
    "561320": "trans", "516910": "trans",
    "515170": "cons", "512690": "cons", "159928": "cons", "159996": "cons", "159766": "cons", "515730": "cons",
    "512010": "med", "512170": "med", "159992": "med", "560080": "med", "159883": "med",
    "159865": "agri", "159825": "agri",
    "512000": "fin", "512880": "fin", "512800": "fin", "512070": "fin", "515080": "fin", "510880": "fin", "512950": "fin",
}


def map_text_to_etf(txt: str) -> str:
    if not txt:
        return ""
    s = str(txt).strip()
    if s in GENERIC_TAGS:
        return ""
    # If multi-tag string, evaluate tokens left-to-right so first listed theme takes precedence
    toks = [t.strip() for t in re.split(r"[,，+、/]", s) if t.strip()]
    for tok in (toks if len(toks) > 1 else [s]):
        if tok in GENERIC_TAGS:
            continue
        for kws, etf_c, _ in CONCEPT_RULES:
            for kw in kws:
                if kw in tok:
                    return etf_c
    return ""


def map_biz_from_text(desc: str, stock_name: str) -> str:
    """Strictly match main business keywords (used ONLY on <= eff_sig_dt zt_micro_tape reason_desc & name)."""
    txt = f"{stock_name} {desc}"
    # Prioritize clear specialized equipment / semiconductor / solar / battery / robotics / defense clues
    for kws, etf_c in [
        (["集成电路", "塑封压机", "半导体", "晶圆", "光刻", "封装设备", "封测设备", "芯片封装", "蚀刻"], "159516"),
        (["芯片设计", "晶圆代工", "功率器件", "存储芯片"], "512480"),
        (["光模块", "光通信", "光器件", "CPO", "算力服务器"], "515880"),
        (["人形机器人", "工业机器人", "减速器", "谐波减速", "RV减速", "丝杠"], "562500"),
        (["光伏设备", "光伏电池", "光伏组件", "光伏硅片", "太阳能电池"], "515790"),
        (["锂电设备", "锂电池", "动力电池", "电池正极", "电池负极", "电解液", "隔膜"], "159755"),
        (["特高压", "智能电网", "输变电", "电力变压器", "高低压开关"], "159326"),
        (["航空发动机", "军工", "导弹", "雷达", "无人机", "航天", "卫星"], "512660"),
        (["数控机床", "工业母机", "精密机床"], "159667"),
        (["消费电子", "苹果", "声学器件", "连接器", "FPC"], "159732"),
    ]:
        for kw in kws:
            if kw in txt:
                return etf_c
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", default="", help="Optional physical truncation cutoff YYYY-MM-DD")
    args = parser.parse_args()
    cutoff = args.cutoff.strip()
    t0 = time.time()

    # Save mapping dictionary artifact
    dict_obj = {
        "generic_excluded_tags": sorted(GENERIC_TAGS),
        "concept_rules": [{"keywords": kws, "etf_code": ec, "family": fam} for kws, ec, fam in CONCEPT_RULES],
        "sw2_to_etf": SW2_TO_ETF,
        "sw3_overrides": SW3_OVERRIDES,
        "csrc_to_etf": CSRC_TO_ETF,
        "etf_family": ETF_FAMILY,
    }
    if not cutoff:
        with open(f"{OUT_DIR}/sector_etf_mapping_dict.json", "w", encoding="utf-8") as f:
            json.dump(dict_obj, f, indent=2, ensure_ascii=False)

    # 1. Load ETF PIT DB (strictly truncated if cutoff specified)
    etf_df = pd.read_parquet(f"{OUT_DIR}/etf_pit_daily.parquet")
    meta_df = pd.read_csv(f"{OUT_DIR}/etf_metadata_audit.csv")
    if cutoff:
        etf_df = etf_df[etf_df["dt"] <= cutoff].copy()

    # Build strict PIT fallback chain & ETF lookup {(dt, code): dict}
    fb_map = {str(r.code).zfill(6): (str(r.fallback_code).split(".")[0].zfill(6) if pd.notna(r.fallback_code) and str(r.fallback_code) else "") for r in meta_df.itertuples(index=False)}
    pre21_set = {str(r.code).zfill(6) for r in meta_df[meta_df["is_pre2021_11"]].itertuples(index=False)}
    etf_names = {str(r.code).zfill(6): r.name for r in meta_df.itertuples(index=False)}

    etf_lu = {}
    for r in etf_df.itertuples(index=False):
        if bool(r.pit_eligible) and pd.notna(r.etf_open_pct):
            etf_lu[(str(r.dt)[:10], str(r.code).zfill(6))] = (
                float(r.etf_open_pct),
                float(r.etf_open_ex_1000) if pd.notna(r.etf_open_ex_1000) else np.nan,
                float(r.etf_open_ex_300) if pd.notna(r.etf_open_ex_300) else np.nan,
                float(r.etf_ret_t1) if pd.notna(r.etf_ret_t1) else np.nan,
                float(r.etf_ret_5d) if pd.notna(r.etf_ret_5d) else np.nan,
                float(r.csi1000_open_pct) if pd.notna(r.csi1000_open_pct) else np.nan,
                float(r.csi300_open_pct) if pd.notna(r.csi300_open_pct) else np.nan,
            )

    def resolve_etf_pit(code_req: str, buy_dt: str, pre21_only: bool = False) -> str:
        c = code_req
        seen = set()
        while c and c not in seen:
            seen.add(c)
            if (not pre21_only or c in pre21_set) and (buy_dt, c) in etf_lu:
                return c
            c = fb_map.get(c, "")
        return ""

    # 2. Load Pools & Benchmark Trading Calendar
    cols_keep = [
        "strategy", "buy_date", "entry_date", "exit_date", "sig_date", "code", "name",
        "base_score", "v20_score", "orig_score", "is_pass_official", "orig_pass",
        "net_ret", "ret", "buy_hhmm", "exit_hhmm", "buy_price", "exit_price",
        "open_pct", "plate", "L2_ind_name_t1", "L2_kpl_plate_t1", "sd_csrc_ind_id",
        "year", "is_oos_split",
    ]
    df = pd.read_parquet(POOLS_PATH, columns=cols_keep)
    df["c6"] = df["code"].astype(str).str.zfill(6)
    df["buy_dt"] = df["buy_date"].astype(str).str[:10]
    if cutoff:
        df = df[df["buy_dt"] <= cutoff].copy().reset_index(drop=True)

    bench = pd.read_parquet(BENCH_PATH)
    trd_dts = sorted(bench["trade_date"].astype(str).str[:10].unique())
    if cutoff:
        trd_dts = [d for d in trd_dts if d <= cutoff]
    dt_to_idx = {d: i for i, d in enumerate(trd_dts)}
    prev_dt_map = {trd_dts[i]: trd_dts[i - 1] for i in range(1, len(trd_dts))}

    has_sig = df["sig_date"].fillna("").astype(str).str.strip() != ""
    df["eff_sig_dt"] = df["sig_date"].astype(str).str[:10].where(has_sig, df["buy_dt"].map(prev_dt_map))

    # 3. Load T0 exact OHLC from a_daily + a_delisted_daily
    print(f"[Step2{' cutoff=' + cutoff if cutoff else ''}] Loading T0 daily bars for {len(df)} rows...")
    needed_codes = sorted(df["c6"].unique())
    tks = sorted({f"{c}.SH" for c in needed_codes} | {f"{c}.SZ" for c in needed_codes})
    needed_pairs = set(zip(df["c6"], df["buy_dt"]))
    needed_prev = {(c, prev_dt_map[d]) for c, d in needed_pairs if d in prev_dt_map}
    all_need = needed_pairs | needed_prev
    max_d_need = cutoff if cutoff else "2026-11-26"
    flt = (ds.field("date") >= pd.Timestamp("2021-01-01")) & (ds.field("date") <= pd.Timestamp(max_d_need)) & ds.field("ticker").isin(tks)
    bar_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close"]
    bars = {}
    for ppath, dl in [(f"{SIM}/data/cn_hk_price_db/a_daily.parquet", 0), (f"{SIM}/data/cn_hk_price_db/a_delisted_daily.parquet", 1)]:
        for batch in ds.dataset(ppath).scanner(columns=bar_cols, filter=flt, batch_size=65536).to_batches():
            dfb = batch.to_pandas()
            if dfb.empty:
                continue
            c6s = dfb["ticker"].str[:6]
            dts = pd.to_datetime(dfb["date"]).dt.strftime("%Y-%m-%d")
            keep = [((c, d) in all_need) for c, d in zip(c6s, dts)]
            if not any(keep):
                continue
            sub = dfb.loc[keep]
            for c, d, op, hi, lo, cl, acl in zip(c6s.loc[keep], dts.loc[keep], sub["open"], sub["high"], sub["low"], sub["close"], sub["adj_close"]):
                if dl == 0 or (c, d) not in bars:
                    bars[(c, d)] = (float(op), float(hi), float(lo), float(cl), float(acl))

    # 4. Load CSRC PIT, SW2021 PIT, ZT micro tape (mode=ro), KPL merged jsonl (strictly <= cutoff)
    csrc = pd.read_csv(CSRC_PATH)
    csrc["c6"] = csrc["code"].astype(str).str[-6:].str.zfill(6)
    csrc_map = {c: g.sort_values("start_date")[["start_date", "end_date", "industry"]].values.tolist() for c, g in csrc.groupby("c6")}

    sw_s = pd.read_excel(SW_STOCK_PATH)
    sw_c = pd.read_excel(SW_CODE_PATH)
    sw_s["c6"] = sw_s["股票代码"].astype(str).str.zfill(6)
    sw_s["in_dt"] = pd.to_datetime(sw_s["计入日期"]).dt.strftime("%Y-%m-%d")
    sw_s = sw_s.merge(sw_c, on="行业代码", how="left")
    sw_valid = sw_s[sw_s["一级行业名称"].notna()].copy()
    if cutoff:
        sw_valid = sw_valid[sw_valid["in_dt"] <= cutoff].copy()
    sw_map = {c: g.sort_values("in_dt")[["in_dt", "一级行业名称", "二级行业名称", "三级行业名称"]].values.tolist() for c, g in sw_valid.groupby("c6")}

    conn = sqlite3.connect(f"file:{ZT_DB_PATH}?mode=ro", uri=True)
    zt_q = "SELECT trade_date, sec_code, plate_name, reason_desc FROM zt_micro_tape"
    if cutoff:
        zt_q += f" WHERE trade_date <= '{cutoff}'"
    zt_df = pd.read_sql_query(zt_q, conn)
    conn.close()
    zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["tdt"] = zt_df["trade_date"].astype(str).str[:10]
    zt_exact = zt_df.groupby(["tdt", "c6"])[["plate_name", "reason_desc"]].first().to_dict("index")
    zt_by_code = {c: g.sort_values("tdt")[["tdt", "plate_name", "reason_desc"]].values.tolist() for c, g in zt_df.groupby("c6")}

    codes_set = set(needed_codes)
    kpl_exact = {}
    kpl_by_code = {}
    with open(KPL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            dt = str(d.get("date", ""))[:10]
            if cutoff and dt > cutoff:
                continue
            for pl in d.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                for st in pl.get("stocks", []):
                    c6 = str(st[0]).strip().zfill(6)
                    if c6 not in codes_set:
                        continue
                    m_pl = str(st[2]).strip() if len(st) > 2 else ""
                    m_tag = str(st[3]).strip() if len(st) > 3 else ""
                    kpl_exact.setdefault((dt, c6), []).append((pname, m_pl, m_tag))
                    kpl_by_code.setdefault(c6, []).append((dt, pname, m_pl, m_tag))

    # 5. Map each of the rows strictly PIT
    out_rows = []
    unmapped_hyped_terms = {}

    for r in df.itertuples(index=False):
        c6 = r.c6
        bdt = r.buy_dt
        sdt = r.eff_sig_dt
        si = dt_to_idx.get(sdt, -1)

        # --- T0 outcomes ---
        b0 = bars.get((c6, bdt))
        bp = bars.get((c6, prev_dt_map.get(bdt, "")))
        if b0 is not None:
            op, hi, lo, cl, acl = b0
            t0_intraday = (cl / op - 1.0) if op > 0 else np.nan
            t0_high_vs_open = (hi / op - 1.0) if op > 0 else np.nan
            t0_close_gt_open = int(cl > op)
            adjf = (acl / cl) if cl > 0 else 1.0
            if bp is not None and bp[4] > 0:
                pre_adj = bp[4]
                t0_pct = (cl * adjf) / pre_adj - 1.0
                lim = 0.20 if c6.startswith(("300", "301", "688", "689")) else 0.10
                t0_is_zt = int((cl * adjf >= pre_adj * (1.0 + lim) - 0.015 * adjf) and (cl >= hi - 1e-6))
            else:
                t0_pct = np.nan
                t0_is_zt = 0
        else:
            t0_intraday = t0_high_vs_open = t0_pct = np.nan
            t0_close_gt_open = t0_is_zt = 0

        # --- Layer A: Primary Industry ---
        # A1. CSRC PIT
        c_recs = [x for x in csrc_map.get(c6, []) if x[0] <= sdt and x[1] >= sdt]
        if not c_recs:
            c_recs = [x for x in csrc_map.get(c6, []) if x[0] <= sdt]
        csrc_ind = str(c_recs[-1][2]) if c_recs else str(r.L2_ind_name_t1)
        csrc_pref = csrc_ind[:3]
        raw_csrc_etf = CSRC_TO_ETF.get(csrc_pref, "510500")
        if csrc_pref == "C39":
            # Disambiguate C39 by stock name or standard C39 electronics/comms
            if any(w in str(r.name) for w in ("芯片", "微", "半导体", "硅", "晶", "中微", "澜起", "兆易")):
                raw_csrc_etf = "512480"
            elif any(w in str(r.name) for w in ("通信", "光", "网", "信", "移", "波")):
                raw_csrc_etf = "515880"
            else:
                raw_csrc_etf = "515260"
        etf_csrc_pit = resolve_etf_pit(raw_csrc_etf, bdt)

        # A2. SW2021 PIT
        sw_recs = [x for x in sw_map.get(c6, []) if x[0] <= sdt]
        if sw_recs:
            _, sw1, sw2, sw3 = sw_recs[-1]
            raw_sw_etf = SW3_OVERRIDES.get(sw3) or SW2_TO_ETF.get(sw2) or raw_csrc_etf
            sw_pit_label = f"{sw1}|{sw2}|{sw3}"
        else:
            sw1, sw2, sw3 = "CSRC_FB", csrc_ind, ""
            raw_sw_etf = raw_csrc_etf
            sw_pit_label = f"CSRC_FB|{csrc_ind}"
        etf_sw_pit = resolve_etf_pit(raw_sw_etf, bdt)

        # A3. Biz-Refined PIT (strictly <= sdt ZT main-business text for generic machinery/materials)
        zt_hist = [x for x in zt_by_code.get(c6, []) if x[0] <= sdt]
        biz_etf_raw = raw_sw_etf
        biz_refined_flag = 0
        if sw2 in ("专用设备", "通用设备", "自动化设备", "其他电子Ⅱ", "塑料", "综合Ⅱ", "化学制品", "金属制品") or not sw_recs:
            desc_concat = " ".join([str(x[2]) for x in zt_hist[-3:]])
            cand_biz = map_biz_from_text(desc_concat, str(r.name))
            if cand_biz:
                biz_etf_raw = cand_biz
                if cand_biz != raw_sw_etf:
                    biz_refined_flag = 1
        etf_biz_pit = resolve_etf_pit(biz_etf_raw, bdt)
        etf_biz_pre21 = resolve_etf_pit(biz_etf_raw, bdt, pre21_only=True)

        # A4. Post-hoc Latest SW2021 snapshot (strictly for lookahead bias diagnostic)
        all_sw_recs = sw_map.get(c6, [])
        if all_sw_recs:
            _, p_sw1, p_sw2, p_sw3 = all_sw_recs[-1]
            raw_posthoc_etf = SW3_OVERRIDES.get(p_sw3) or SW2_TO_ETF.get(p_sw2) or raw_csrc_etf
        else:
            raw_posthoc_etf = raw_sw_etf
        etf_sw_posthoc = resolve_etf_pit(raw_posthoc_etf, bdt)

        # --- Layer B: Hyped / Active Theme ETF (strictly <= sdt) ---
        p_pool = str(r.plate).strip()
        z_ex = zt_exact.get((sdt, c6))
        p_zt = str(z_ex["plate_name"]).strip() if z_ex else ""
        # Extract reason prefix before '；' or ';'
        r_zt = str(z_ex["reason_desc"]) if z_ex else ""
        r_zt_pref = re.split(r"[；;]", r_zt)[0] if r_zt else ""
        k_ex = kpl_exact.get((sdt, c6), [])
        k_10d = [x for x in kpl_by_code.get(c6, []) if x[0] <= sdt and dt_to_idx.get(x[0], -9999) >= si - 10]
        p_l2_kpl = str(r.L2_kpl_plate_t1).strip()

        hyped_cands = []
        if p_pool and p_pool not in GENERIC_TAGS and ("," not in p_pool):
            hyped_cands.append(("pools_plate", p_pool))
        if p_zt and p_zt not in GENERIC_TAGS and ("," not in p_zt):
            hyped_cands.append(("zt_plate", p_zt))
        for tok in re.split(r"[+、,，/]", r_zt_pref):
            tok = tok.strip()
            if tok and tok not in GENERIC_TAGS:
                hyped_cands.append(("zt_reason_prefix", tok))
        for pn, mpl, _ in k_ex:
            if mpl and mpl not in GENERIC_TAGS:
                hyped_cands.append(("kpl_exact_main", mpl))
            if pn and pn not in GENERIC_TAGS:
                hyped_cands.append(("kpl_exact_plate", pn))
        for _, pn, mpl, _ in reversed(k_10d):
            if mpl and mpl not in GENERIC_TAGS:
                hyped_cands.append(("kpl_10d_main", mpl))
            if pn and pn not in GENERIC_TAGS:
                hyped_cands.append(("kpl_10d_plate", pn))
        if p_zt and p_zt not in GENERIC_TAGS and ("," in p_zt):
            for tok in re.split(r"[+、,，/]", p_zt):
                tok = tok.strip()
                if tok and tok not in GENERIC_TAGS:
                    hyped_cands.append(("zt_plate_multi", tok))
        if p_pool and p_pool not in GENERIC_TAGS and ("," in p_pool):
            for tok in re.split(r"[+、,，/]", p_pool):
                tok = tok.strip()
                if tok and tok not in GENERIC_TAGS:
                    hyped_cands.append(("pools_plate_multi", tok))
        if p_l2_kpl and p_l2_kpl not in GENERIC_TAGS:
            for tok in re.split(r"[+、,，/]", p_l2_kpl):
                tok = tok.strip()
                if tok and tok not in GENERIC_TAGS:
                    hyped_cands.append(("l2_kpl_t1", tok))
        # For non-ZT strategies (like pry), also check recent <=60d KPL/ZT main plates strictly <= sdt
        for dt_k, pn, mpl, _ in reversed([x for x in kpl_by_code.get(c6, []) if x[0] <= sdt and dt_to_idx.get(x[0], -9999) >= si - 60]):
            if mpl and mpl not in GENERIC_TAGS:
                hyped_cands.append(("kpl_60d_main", mpl))
            if pn and pn not in GENERIC_TAGS:
                hyped_cands.append(("kpl_60d_plate", pn))
        for dt_z, pnz, rdz in reversed([x for x in zt_hist if dt_to_idx.get(x[0], -9999) >= si - 60]):
            if pnz and str(pnz).strip() not in GENERIC_TAGS:
                hyped_cands.append(("zt_60d_plate", str(pnz).strip()))
            rzp = re.split(r"[；;]", str(rdz))[0]
            for tok in re.split(r"[+、,，/]", rzp):
                tok = tok.strip()
                if tok and tok not in GENERIC_TAGS:
                    hyped_cands.append(("zt_60d_reason", tok))

        hyped_src = "none"
        hyped_label = ""
        hyped_etf_raw = ""
        for src, lbl in hyped_cands:
            mapped = map_text_to_etf(lbl)
            if mapped:
                hyped_src = src
                hyped_label = lbl
                hyped_etf_raw = mapped
                break
            else:
                unmapped_hyped_terms[lbl] = unmapped_hyped_terms.get(lbl, 0) + 1

        etf_hyped = resolve_etf_pit(hyped_etf_raw, bdt) if hyped_etf_raw else ""
        etf_hyped_pre21 = resolve_etf_pit(hyped_etf_raw, bdt, pre21_only=True) if hyped_etf_raw else ""

        # --- Layer C: All Concept ETFs & Pure Piggyback ETFs (strictly <= sdt) ---
        # Window C1: same-day T-1 multi_tag + zt_reason_prefix
        # Window C2: 180-trading-day historical KPL multi_tags + ZT tags
        t1_etfs = set()
        if etf_hyped:
            t1_etfs.add(etf_hyped)
        for tok in re.split(r"[+、,，/]", r_zt_pref):
            m = map_text_to_etf(tok.strip())
            if m:
                rm = resolve_etf_pit(m, bdt)
                if rm:
                    t1_etfs.add(rm)
        for pn, mpl, mtag in k_ex:
            for s_tok in [pn, mpl] + re.split(r"[+、,，/]", mtag):
                m = map_text_to_etf(s_tok.strip())
                if m:
                    rm = resolve_etf_pit(m, bdt)
                    if rm:
                        t1_etfs.add(rm)

        all_etfs = set(t1_etfs)
        if etf_biz_pit:
            all_etfs.add(etf_biz_pit)
        for dt_k, pn, mpl, mtag in kpl_by_code.get(c6, []):
            if dt_k <= sdt and dt_to_idx.get(dt_k, -9999) >= si - 180:
                for s_tok in [pn, mpl] + re.split(r"[+、,，/]", mtag):
                    m = map_text_to_etf(s_tok.strip())
                    if m:
                        rm = resolve_etf_pit(m, bdt)
                        if rm:
                            all_etfs.add(rm)
        for dt_z, pnz, rdz in zt_hist:
            if dt_z <= sdt and dt_to_idx.get(dt_z, -9999) >= si - 180:
                rzp = re.split(r"[；;]", str(rdz))[0]
                for s_tok in [str(pnz)] + re.split(r"[+、,，/]", rzp):
                    m = map_text_to_etf(s_tok.strip())
                    if m:
                        rm = resolve_etf_pit(m, bdt)
                        if rm:
                            all_etfs.add(rm)

        # Piggyback = all_concept_etfs excluding primary & hyped (and also excluding same-code duplicates)
        core_set = {x for x in (etf_biz_pit, etf_hyped) if x}
        piggy_etfs = sorted(all_etfs - core_set)
        all_etfs_sorted = sorted(all_etfs)

        # --- Extract ETF auction features on buy_date ---
        def get_etf_feats(ec: str):
            return etf_lu.get((bdt, ec), (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))

        p_op, p_ex1, p_ex3, p_t1, p_5d, c1000_op, c300_op = get_etf_feats(etf_biz_pit)
        csrc_op, csrc_ex1, _, _, _, _, _ = get_etf_feats(etf_csrc_pit)
        swp_op, swp_ex1, _, _, _, _, _ = get_etf_feats(etf_sw_pit)
        post_op, post_ex1, _, _, _, _, _ = get_etf_feats(etf_sw_posthoc)
        p21_op, p21_ex1, _, _, _, _, _ = get_etf_feats(etf_biz_pre21)

        h_op, h_ex1, h_ex3, h_t1, h_5d, _, _ = get_etf_feats(etf_hyped) if etf_hyped else (np.nan,) * 7
        h21_op, h21_ex1, _, _, _, _, _ = get_etf_feats(etf_hyped_pre21) if etf_hyped_pre21 else (np.nan,) * 7

        # Effective active ETF = hyped if available else primary (stored separately for clean ablation)
        eff_etf = etf_hyped if etf_hyped else etf_biz_pit
        eff_op, eff_ex1, _, _, _, _, _ = get_etf_feats(eff_etf)

        all_ops = [get_etf_feats(e)[0] for e in all_etfs_sorted]
        all_ex1 = [get_etf_feats(e)[1] for e in all_etfs_sorted]
        all_ops = [x for x in all_ops if np.isfinite(x)]
        all_ex1 = [x for x in all_ex1 if np.isfinite(x)]

        pig_ops = [get_etf_feats(e)[0] for e in piggy_etfs]
        pig_ex1 = [get_etf_feats(e)[1] for e in piggy_etfs]
        pig_ops = [x for x in pig_ops if np.isfinite(x)]
        pig_ex1 = [x for x in pig_ex1 if np.isfinite(x)]

        t1_pig_etfs = sorted(t1_etfs - core_set)
        t1_pig_ops = [x for x in (get_etf_feats(e)[0] for e in t1_pig_etfs) if np.isfinite(x)]

        # Layer D: Cross-sector & Gap
        is_hyped_eq_primary = int(etf_hyped == etf_biz_pit) if etf_hyped else np.nan
        is_same_fam = int(ETF_FAMILY.get(etf_hyped, "A") == ETF_FAMILY.get(etf_biz_pit, "B")) if etf_hyped else np.nan
        stock_op = float(r.open_pct)

        out_rows.append({
            "strategy": r.strategy, "buy_date": bdt, "entry_date": str(r.entry_date)[:10],
            "exit_date": str(r.exit_date)[:10], "eff_sig_dt": sdt, "code": c6, "name": r.name,
            "base_score": float(r.base_score), "v20_score": float(r.v20_score), "orig_score": float(r.orig_score),
            "is_pass_official": int(r.is_pass_official), "net_ret": float(r.net_ret), "ret": float(r.ret),
            "open_pct": stock_op, "buy_hhmm": int(r.buy_hhmm), "exit_hhmm": int(r.exit_hhmm),
            "year": int(r.year), "is_oos_split": str(r.is_oos_split),
            # T0 outcomes
            "t0_intraday_ret": t0_intraday, "t0_high_vs_open": t0_high_vs_open,
            "t0_close_gt_open": t0_close_gt_open, "t0_is_zt": t0_is_zt, "t0_pct": t0_pct,
            # Industry labels & ETF codes
            "csrc_ind": csrc_ind, "sw_pit_label": sw_pit_label, "biz_refined_flag": biz_refined_flag,
            "primary_csrc_pit_etf": etf_csrc_pit, "primary_sw_pit_etf": etf_sw_pit,
            "primary_etf": etf_biz_pit, "primary_etf_name": etf_names.get(etf_biz_pit, ""),
            "primary_etf_pre21": etf_biz_pre21, "primary_sw_posthoc_etf": etf_sw_posthoc,
            "hyped_src": hyped_src, "hyped_label": hyped_label,
            "hyped_etf": etf_hyped, "hyped_etf_name": etf_names.get(etf_hyped, ""),
            "hyped_etf_pre21": etf_hyped_pre21,
            "eff_etf": eff_etf,
            "all_concept_etfs": ",".join(all_etfs_sorted), "n_all_etfs": len(all_etfs_sorted),
            "piggyback_etfs": ",".join(piggy_etfs), "n_piggyback_etfs": len(piggy_etfs),
            # Benchmark ETFs
            "csi1000_etf_open": c1000_op, "csi300_etf_open": c300_op,
            # Primary ETF auction metrics
            "primary_etf_open": p_op, "primary_etf_open_ex1000": p_ex1, "primary_etf_open_ex300": p_ex3,
            "primary_etf_ret_t1": p_t1, "primary_etf_ret_5d": p_5d,
            "csrc_pit_open": csrc_op, "csrc_pit_ex1000": csrc_ex1,
            "sw_pit_open": swp_op, "sw_pit_ex1000": swp_ex1,
            "sw_posthoc_open": post_op, "sw_posthoc_ex1000": post_ex1,
            "primary_pre21_open": p21_op, "primary_pre21_ex1000": p21_ex1,
            # Hyped ETF auction metrics
            "hyped_etf_open": h_op, "hyped_etf_open_ex1000": h_ex1, "hyped_etf_open_ex300": h_ex3,
            "hyped_etf_ret_t1": h_t1, "hyped_etf_ret_5d": h_5d,
            "hyped_pre21_open": h21_op, "hyped_pre21_ex1000": h21_ex1,
            "eff_etf_open": eff_op, "eff_etf_open_ex1000": eff_ex1,
            # All concepts & Piggyback metrics
            "all_etf_max_open": max(all_ops) if all_ops else np.nan,
            "all_etf_mean_open": float(np.mean(all_ops)) if all_ops else np.nan,
            "all_etf_min_open": min(all_ops) if all_ops else np.nan,
            "all_etf_max_ex1000": max(all_ex1) if all_ex1 else np.nan,
            "all_etf_mean_ex1000": float(np.mean(all_ex1)) if all_ex1 else np.nan,
            "piggyback_max_open": max(pig_ops) if pig_ops else np.nan,
            "piggyback_mean_open": float(np.mean(pig_ops)) if pig_ops else np.nan,
            "piggyback_min_open": min(pig_ops) if pig_ops else np.nan,
            "piggyback_max_ex1000": max(pig_ex1) if pig_ex1 else np.nan,
            "piggyback_mean_ex1000": float(np.mean(pig_ex1)) if pig_ex1 else np.nan,
            "t1_piggyback_max_open": max(t1_pig_ops) if t1_pig_ops else np.nan,
            # Layer D
            "is_hyped_eq_primary": is_hyped_eq_primary,
            "is_hyped_fam_eq_primary": is_same_fam,
            "hyped_vs_stock_gap": (h_op - stock_op) if np.isfinite(h_op) else np.nan,
            "primary_vs_stock_gap": (p_op - stock_op) if np.isfinite(p_op) else np.nan,
        })

    out_df = pd.DataFrame(out_rows)
    if cutoff:
        out_df.to_parquet(f"{OUT_DIR}/pools_with_etf_features_trunc_{cutoff}.parquet", index=False)
        print(f"[Step2 Trunc {cutoff}] rows={len(out_df)} RSS={round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024),1)}MB")
        return

    out_df.to_parquet(f"{OUT_DIR}/pools_with_etf_features.parquet", index=False)

    # Audit & 20-stock sample verification table
    cov_primary = float(out_df["primary_etf_open"].notna().mean() * 100.0)
    cov_hyped = float(out_df["hyped_etf_open"].notna().mean() * 100.0)
    cov_all = float(out_df["all_etf_max_open"].notna().mean() * 100.0)
    cov_pig = float(out_df["piggyback_max_open"].notna().mean() * 100.0)
    by_strat_cov = {
        st: {
            "n": int(len(g)),
            "primary_pct": round(float(g["primary_etf_open"].notna().mean() * 100), 1),
            "hyped_pct": round(float(g["hyped_etf_open"].notna().mean() * 100), 1),
            "piggyback_pct": round(float(g["piggyback_max_open"].notna().mean() * 100), 1),
        }
        for st, g in out_df.groupby("strategy")
    }
    diff_csrc_sw = int((out_df["primary_csrc_pit_etf"] != out_df["primary_sw_pit_etf"]).sum())
    diff_sw_biz = int((out_df["primary_sw_pit_etf"] != out_df["primary_etf"]).sum())
    diff_sw_posthoc = int((out_df["primary_sw_pit_etf"] != out_df["primary_sw_posthoc_etf"]).sum())

    # Build 20-stock sample audit table (always include 600520 三佳科技 + cross-concept + pass + fail across all 6 strats)
    samp_parts = [out_df[out_df["code"] == "600520"]]
    cross_pass = out_df[(out_df["is_pass_official"] == 1) & (out_df["is_hyped_fam_eq_primary"] == 0) & (out_df["n_piggyback_etfs"] >= 1)]
    if not cross_pass.empty:
        samp_parts.append(cross_pass.drop_duplicates("code").head(10))
    for st in ("1to2", "2to3", "3to4", "high", "pry", "20cm"):
        sub_s = out_df[(out_df["strategy"] == st) & (out_df["code"] != "600520")]
        if not sub_s.empty:
            samp_parts.append(sub_s.head(2))
    samp_df = pd.concat(samp_parts, ignore_index=True).drop_duplicates(subset=["strategy", "buy_date", "code"]).head(25)
    samp_cols = [
        "strategy", "buy_date", "code", "name", "is_pass_official", "csrc_ind", "sw_pit_label",
        "primary_csrc_pit_etf", "primary_sw_pit_etf", "primary_etf", "primary_etf_name",
        "hyped_label", "hyped_etf", "hyped_etf_name", "piggyback_etfs",
        "open_pct", "primary_etf_open", "hyped_etf_open", "piggyback_max_open",
        "t0_intraday_ret", "t0_is_zt", "net_ret",
    ]
    samp_df[samp_cols].to_csv(f"{OUT_DIR}/sample20_stock_etf_mapping.csv", index=False, encoding="utf-8-sig")

    audit = {
        "n_rows": int(len(out_df)),
        "n_official_pass": int(out_df["is_pass_official"].sum()),
        "t0_bar_coverage_pct": round(float(out_df["t0_intraday_ret"].notna().mean() * 100), 2),
        "coverage_primary_pct": round(cov_primary, 2),
        "coverage_hyped_pct": round(cov_hyped, 2),
        "coverage_all_concepts_pct": round(cov_all, 2),
        "coverage_piggyback_pct": round(cov_pig, 2),
        "by_strategy_coverage": by_strat_cov,
        "industry_tier_diffs": {
            "csrc_pit_vs_sw_pit_diff_rows": diff_csrc_sw,
            "sw_pit_vs_biz_pit_diff_rows": diff_sw_biz,
            "sw_pit_vs_posthoc_sw_diff_rows": diff_sw_posthoc,
        },
        "top20_unmapped_hyped_terms": sorted(unmapped_hyped_terms.items(), key=lambda x: -x[1])[:20],
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{OUT_DIR}/q8_step2_mapping_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print("[Step2 AUDIT]", json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()

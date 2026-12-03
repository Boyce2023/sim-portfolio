#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v3_coev_factor_bridge.py — Wave 1B Memory-Lean Zero-Financial PIT Factor Co-Evolution Bridge.
Strict guarantees:
  1. 100% zero financial/valuation/preannounce/mutual-fund quarterly holdings (asserted via BANNED_COL_RE + AST audit).
  2. Zero yfinance / akshare (D12); all SQLite strictly ?mode=ro; zero network calls.
  3. Memory-lean streaming (< 1800 MB Peak RSS) + full end_cutoff physical truncation support.
  4. Unified 226-factor zero-fin PIT enricher + Mode B / Mode A single-slot simulator & D15/monotonicity evaluator.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
import bisect
from collections import defaultdict, deque
from datetime import datetime, timedelta
import gc
import json
import math
import re
import resource
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "akshare" not in sys.modules, "D12 VIOLATION: akshare forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
V3_DEPS = DATA_DIR / "v3_deps"

A_DAILY_PARQ = PRICE_DIR / "a_daily.parquet"
A_DELIST_PARQ = PRICE_DIR / "a_delisted_daily.parquet"
VAL_ISST_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"  # ONLY date, ticker, isST, float_mv_yi
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
SW_PARQ = V3_DEPS / "sw_2021_pit_clean.parquet"
SW_CODE_XLS = SIM / "backtest/2026-10-08-sector/sw_code.xls"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CONCEPT_PIT_PARQ = DATA_DIR / "a_concept_business_pit.parquet"  # ONLY KPL_CONCEPT_FIRST_ADD_PIT
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CLEAN_LHB_PARQ = DATA_DIR / "clean_lhb_5y.parquet"
THS_YOUZI_PARQ = DATA_DIR / "ths_pit_youzi_5y.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
BROKER_PARQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"      # ONLY publish_date, code, org_name, is_first_coverage
IND_REP_PARQ = DATA_DIR / "a_industry_reports_5y_pit.parquet"    # ONLY publish_date, industry_name, org_name
IR_HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
XQ_GB_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
US_ALL_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"
US_SPY_PARQ = DATA_DIR / "us_price_db/benchmarks/SPY.parquet"
TOP10_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
TOP10_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_freeholders_cache.json"
ETF_PARQ = SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet"
PB_PARQ = V3_DEPS / "policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = V3_DEPS / "w1b_daily_pit_panel_2016_2026.parquet"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
V2_MP_LAT = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
V33_STEP5_JSON = SIM / "backtests_astock2/v33_s1_s3_local_pit_theme_20261202/step5_results.json"
S2_ORIG_CSV = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202/_trades_sa_S2_ORIG.csv"

BANNED_COL_RE = re.compile(
    r"(?:^|_)(?:pb|pe|ps|pcf|peg|roe|roa|eps|bps|ebitda|preann|earn|profit|revenue|"
    r"rev_pct|gross_margin|mainop_pct|fund_cnt|fund_pct|fund_hold|top50_pm|pm50|pm_hold|"
    r"pm_new|pm_heavy|pm_prev|fh_sweet|fh_pct|fh_crowded|nav_weight|erp|div_yield)(?:_|$)",
    re.IGNORECASE,
)
BANNED_SRC_RE = re.compile(
    r"(?:yfinance|akshare|a_fund_holdings_pit|top50_pm_quarterly|a_earnings_preannounce|"
    r"a_fundamentals|a_three_statements|MAINOP_PRODUCT_PIT|IR_REPORT_CONCEPT_MENTION_PIT|a_concept_live_snapshot)"
)

IS_START, IS_END = "2021-01-04", "2023-12-31"
VAL_START, VAL_END = "2024-01-01", "2025-06-30"
VAL_924_LO, VAL_924_HI = "2024-09-24", "2024-10-10"
VAULT_START = "2025-07-01"

SW2_SEMI = {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"}
SW2_BRK = {"证券Ⅱ", "多元金融"}
SW2_NEB = {"电池", "光伏设备", "风电设备", "电网设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "乘用车", "汽车零部件"}
SW1_SOE = {"银行", "公用事业", "煤炭", "石油石化", "交通运输", "建筑装饰"}
SW1_RE = {"房地产", "建筑材料", "建筑装饰", "食品饮料", "家用电器", "商贸零售", "社会服务"}

SW2_ETF_MAP = {
    "半导体": "512480", "元件": "515880", "通信设备": "515880", "计算机设备": "512720",
    "软件开发": "512720", "IT服务Ⅱ": "515000", "光学光电子": "512480", "电子化学品Ⅱ": "512480",
    "军工电子Ⅱ": "512660", "航天装备Ⅱ": "512660", "航空装备Ⅱ": "512660", "航海装备Ⅱ": "512660",
    "地面兵装Ⅱ": "512660", "证券Ⅱ": "512880", "多元金融": "512880", "银行": "512800",
    "股份制银行Ⅱ": "512800", "国有大型银行Ⅱ": "512800", "城商行Ⅱ": "512800",
    "电池": "515030", "光伏设备": "515790", "风电设备": "515790", "电网设备": "515790",
    "乘用车": "515030", "汽车零部件": "515030", "化学制药": "512010", "生物制品": "512010",
    "医疗器械": "512010", "医疗服务": "512010", "中药Ⅱ": "512010", "游戏Ⅱ": "512980",
    "影视院线": "512980", "工业金属": "512400", "小金属": "512400", "能源金属": "512400",
    "贵金属": "518880", "煤炭开采": "515220", "油服工程": "515220", "白酒Ⅱ": "512690",
    "食品加工": "512690", "房地产开发": "512200", "自动化设备": "159770", "通用设备": "159770", "专用设备": "159770",
}

US_BASKETS: dict[str, list[str]] = {
    "US_AI_SEMI": ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE", "FN", "SMCI"],
    "US_CLOUD_SW": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "ORCL", "CRM", "PLTR", "CRWD", "PANW"],
    "US_DC_POWER": ["VRT", "ETN", "PWR", "GE", "CEG", "VST"],
    "US_ENERGY": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG"],
    "US_MAT": ["FCX", "NEM", "AA", "ALB", "SQM"],
    "US_PHARMA": ["LLY", "NVO", "AMGN", "GILD", "REGN", "TMO", "DHR", "ISRG", "ABBV"],
    "US_FIN": ["JPM", "GS", "MS", "BLK", "SCHW", "BAC"],
    "US_IND_DEF": ["LMT", "RTX", "NOC", "BA", "CAT", "DE"],
    "US_ADR": ["BABA", "PDD", "JD", "BIDU", "NIO", "LI", "XPEV", "BILI", "TME"],
    "US_EV": ["TSLA", "ALB", "SQM"],
}
US_BASKETS["US_BROAD"] = sorted({t for k, lst in US_BASKETS.items() if k != "US_ADR" for t in lst})
SW1_US = {
    "电子": "US_AI_SEMI", "通信": "US_AI_SEMI", "计算机": "US_CLOUD_SW", "传媒": "US_CLOUD_SW",
    "电力设备": "US_DC_POWER", "机械设备": "US_IND_DEF", "国防军工": "US_IND_DEF", "汽车": "US_EV",
    "医药生物": "US_PHARMA", "石油石化": "US_ENERGY", "煤炭": "US_ENERGY", "有色金属": "US_MAT",
    "基础化工": "US_MAT", "银行": "US_FIN", "非银金融": "US_FIN", "食品饮料": "US_ADR",
    "商贸零售": "US_ADR", "社会服务": "US_ADR", "家用电器": "US_BROAD",
}
SW2_US = {
    "消费电子": "US_CLOUD_SW", "游戏Ⅱ": "US_CLOUD_SW", "广告营销": "US_CLOUD_SW",
    "计算机设备": "US_AI_SEMI", "能源金属": "US_EV", "电池": "US_EV",
    "通用设备": "US_DC_POWER", "专用设备": "US_AI_SEMI",
}
US_CHAINS_S4: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}

def map_sw_to_us_chain_s4(sw1: str, sw2: str) -> int:
    if sw2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"): return 0
    if sw2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"): return 1
    if sw2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"): return 2
    if sw2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"): return 3
    if sw2 in ("消费电子", "光学光电子"): return 4
    if sw2 in ("化学制药", "生物制品", "医疗服务", "医疗器械"): return 5
    if sw2 in ("工业金属", "小金属", "能源金属", "贵金属", "油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采"): return 6
    if sw1 in ("通信", "计算机"): return 0
    if sw1 == "电子": return 1
    if sw1 in ("电力设备", "机械设备"): return 2
    if sw1 == "汽车": return 3
    if sw1 == "医药生物": return 5
    if sw1 in ("有色金属", "石油石化", "煤炭"): return 6
    return -1

SW2014_P4 = {
    "80101": ("农林牧渔", "农林牧渔"), "80102": ("煤炭", "煤炭开采"), "80103": ("基础化工", "化学制品"),
    "80104": ("钢铁", "钢铁"), "80105": ("有色金属", "工业金属"), "80108": ("电子", "半导体"),
    "80111": ("家用电器", "白色家电"), "80112": ("食品饮料", "白酒Ⅱ"), "80113": ("纺织服饰", "服装家纺"),
    "80114": ("轻工制造", "造纸"), "80115": ("医药生物", "化学制药"), "80116": ("公用事业", "电力"),
    "80117": ("交通运输", "物流"), "80118": ("房地产", "房地产开发"), "80120": ("商贸零售", "一般零售"),
    "80121": ("社会服务", "旅游及景区"), "80123": ("综合", "综合"), "80171": ("建筑材料", "水泥"),
    "80172": ("建筑装饰", "基础建设"), "80173": ("电力设备", "电网设备"), "80174": ("国防军工", "航空装备Ⅱ"),
    "80175": ("计算机", "软件开发"), "80176": ("传媒", "影视院线"), "80177": ("通信", "通信设备"),
    "80178": ("银行", "股份制银行Ⅱ"), "80179": ("非银金融", "证券Ⅱ"), "80188": ("汽车", "汽车零部件"),
    "80189": ("机械设备", "通用设备"), "80195": ("煤炭", "煤炭开采"), "80196": ("石油石化", "油服工程"),
    "80197": ("环保", "环境治理"), "80198": ("美容护理", "化妆品"),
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
NOISE_PLATES = frozenset({
    "其他", "ST板块", "ST摘帽", "次新股", "新股与次新股", "新股", "业绩增长", "业绩预增", "年报增长",
    "一季报增长", "中报增长", "三季报增长", "高送转", "送转填权", "再融资", "公告", "资产管理", "专精特新",
    "行业龙头", "超跌", "股权转让", "实控人变更", "国有企业", "并购重组", "科创板", "创投", "壳资源",
    "长三角", "珠三角", "粤港澳", "京津冀", "一带一路", "中字头", "高股息", "人民币贬值受益", "知识产权",
    "昨日连板", "昨日涨停", "昨日触板", "大盘股", "小盘股", "融资融券", "分红", "回购", "复牌", "摘帽",
})
NOISE_RE = re.compile(
    r"预增|增长|年报|季报|中报|壳资源|填权|送转|分红|ST|摘帽|公告|并购|重组|股权|转让|举牌|回购|实控|国资|"
    r"长三角|珠三角|粤港澳|京津冀|一带一路|自贸区|新区|深圳|上海|新疆|西藏|海南|福建|广东|浙江|江苏|四川|北京|"
    r"科创板|创业板|次新|新股|昨日|连板|涨停|跌停|触板|反包|超跌|高股息|中字头|融资融券|大盘|小盘|沪股通|深股通|破净|低价"
)
CSRC_PURE_OUTSIDER = {
    "A01", "A02", "A03", "A04", "A05", "D44", "D45", "D46", "E47", "E48", "E49", "E50",
    "F51", "F52", "G53", "G54", "G55", "G56", "G58", "G59", "H61", "H62", "K70", "L72",
    "N77", "N78", "C13", "C14", "C15", "C17", "C18", "C19", "C20", "C21", "C22",
}
RE_TOP_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|天津东丽开发区二纬路|北京东直门南大街|北京广渠门内大街|"
    r"上海江苏路|上海建国西路|杭州延安路|兴业证券.*陕西分公司|西安朱雀大街|"
    r"南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街)"
)
RE_DAY_SURF = re.compile(
    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|国泰.*宜昌|佛山绿景路|佛山季华六路|佛山季华五路|"
    r"佛山.*路|江阴.*营业部|东吴证券.*苏州|华泰证券.*苏州|国盛.*苏南|苏南分公司|开源.*西安西大街)"
)
RE_QUANT_HD = re.compile(r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通)")
RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")
REG_INC_RE = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|问询函|警示函)")
REG_EXC_RE = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及|取消|撤销|解除|不予)")
IR_DENIAL_RE = re.compile(r"(?:不涉及|暂不涉及|尚无|未布局|没有参与|不存在.*合作|未开展|并未涉及|暂无计划|请以公告为准)")
IR_POS_RE = re.compile(r"(?:已量产|已供货|批量交付|中标|签约|核心供应商|合作推进|订单饱满|产能爬坡|通过验证)")
HARD_NOTICE_PAT = re.compile(r"(重组|收购|股权转让|控制权|实控人变更|资产注入|借壳|重大合同|中标|战略合作|框架协议|投资设立)")
BAD_NOTICE_PAT = re.compile(r"(减持|问询函|监管函|警示函|立案|风险提示|亏损|终止上市|违规|质押|冻结)")
RE_NAME_HARD_TECH = re.compile(r"(?:科技|智能|电子|芯|微|光|通|数|信|软|算|网|云|机|精|电|能|航|军|药|生物|新材|半导体|激光|传感)")
RE_NAME_TRAD = re.compile(r"(?:食品|百货|实业|商贸|纺织|水泥|建设|贸易|地产|酒店|旅游|控股|集团|发展|商业|农|牧|酒|置业|城建|建工|投资|开发)")
RE_NAME_SOE = re.compile(r"(?:^中国|^中[航电煤石油铁车建交船核铝粮海通材矿工化]|^国[投电发网安新能]|^华[电润能建])")


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def audit_zero_fin_df(df: pd.DataFrame, tag: str = "") -> None:
    bad = [c for c in df.columns if BANNED_COL_RE.search(c)]
    assert not bad, f"ZERO-FIN VIOLATION [{tag}]: banned columns {bad}"


def run_static_audit(dir_path: Path) -> dict[str, Any]:
    hits = []
    for p in sorted(dir_path.glob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if p.name == "v3_coev_factor_bridge.py":
            continue
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("yfinance", "akshare"):
                        hits.append(f"{p.name}:import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module in ("yfinance", "akshare"):
                hits.append(f"{p.name}:from {node.module}")
        for ln_no, ln in enumerate(txt.splitlines(), 1):
            if "BANNED_" in ln or "assert" in ln or ln.strip().startswith("#"):
                continue
            m = BANNED_SRC_RE.search(ln)
            if m:
                hits.append(f"{p.name}:{ln_no}:{m.group(0)}")
    return {"passed": len(hits) == 0, "hits": hits}


def roll_mean(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, t_len + 1) - win)
    hi = np.arange(1, t_len + 1)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        sc = cs_c[hi] - cs_c[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c0:c1] = np.where(sc >= mp, (cs_v[hi] - cs_v[lo]) / np.maximum(sc, 1), np.nan).astype(np.float32)
    return out


def roll_sum(mat: np.ndarray, win: int) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo = np.maximum(0, np.arange(1, t_len + 1) - win)
    hi = np.arange(1, t_len + 1)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        sub = mat[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub.astype(np.float64), 0.0)
        cs_v = np.vstack([np.zeros((1, c1 - c0), np.float64), np.cumsum(val, axis=0)])
        cs_c = np.vstack([np.zeros((1, c1 - c0), np.int32), np.cumsum(fin.astype(np.int32), axis=0)])
        out[:, c0:c1] = np.where((cs_c[hi] - cs_c[lo]) > 0, cs_v[hi] - cs_v[lo], np.nan).astype(np.float32)
    return out


def roll_max(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=mp).max().to_numpy(np.float32)
    return out


def roll_min(mat: np.ndarray, win: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, win // 2) if min_p is None else min_p
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).rolling(win, min_periods=mp).min().to_numpy(np.float32)
    return out


def cs_rank_pct(mat: np.ndarray, mask: np.ndarray, out_dtype=np.float32) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=out_dtype)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti])
        cnt = int(ok.sum())
        if cnt < 10:
            continue
        rk = (rankdata(mat[ti, ok].astype(np.float64), method="average") - 0.5) / float(cnt)
        out[ti, ok] = rk.astype(out_dtype)
    return out


def within_group_rank_pct(mat: np.ndarray, grp: np.ndarray, mask: np.ndarray, unk_id: int) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    for ti in range(t_len):
        ok = mask[ti] & np.isfinite(mat[ti]) & (grp[ti] != unk_id) & (grp[ti] >= 0)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        g = grp[ti, idx]
        v = mat[ti, idx].astype(np.float64)
        order = np.lexsort((v, g))
        gs, vs = g[order], v[order]
        brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
        starts, ends = np.r_[0, brk], np.r_[brk, len(gs)]
        r_sorted = np.full(len(gs), 0.5, dtype=np.float64)
        for st, en in zip(starts, ends):
            m = en - st
            if m <= 1:
                continue
            rk = np.arange(m, dtype=np.float64)
            i = 0
            while i < m:
                j = i + 1
                while j < m and vs[st + j] == vs[st + i]:
                    j += 1
                if j - i > 1:
                    rk[i:j] = 0.5 * (i + j - 1)
                i = j
            r_sorted[st:en] = rk / (m - 1)
        out[ti, idx[order]] = r_sorted.astype(np.float32)
    return out


def _hyst_state(raw: np.ndarray, k_on: int = 3, k_off: int = 3) -> np.ndarray:
    out = np.zeros(len(raw), dtype=bool)
    if len(raw) == 0:
        return out
    st, up_c, dn_c = bool(raw[0]), 0, 0
    for i, val in enumerate(raw):
        if bool(val):
            up_c += 1; dn_c = 0
            if not st and up_c >= k_on: st = True
        else:
            dn_c += 1; up_c = 0
            if st and dn_c >= k_off: st = False
        out[i] = st
    return out


def _safe_z_col(s: pd.Series, win: int = 60, min_p: int = 10) -> np.ndarray:
    arr = pd.to_numeric(s, errors="coerce").to_numpy(np.float64)
    ser = pd.Series(arr)
    mu = ser.rolling(win, min_periods=min_p).mean().shift(1).to_numpy(np.float64)
    sd = np.maximum(ser.rolling(win, min_periods=min_p).std(ddof=0).shift(1).to_numpy(np.float64), 1e-6)
    return np.where(np.isfinite(arr) & np.isfinite(mu), (arr - mu) / sd, 0.0)


def load_macro_local(dates_win: np.ndarray, cutoff: str, up_win: np.ndarray, amt_win: np.ndarray) -> dict[str, Any]:
    w1b = pd.read_parquet(W1B_PARQ)
    w1b["date"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["date"] <= cutoff].copy()
    pb = pd.read_parquet(PB_PARQ)
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb[pb["date"] <= cutoff].copy()
    pb_cols = [c for c in pb.columns if c == "date" or c not in w1b.columns]
    base_df = w1b.merge(pb[pb_cols], on="date", how="left").sort_values("date").reset_index(drop=True)
    del w1b, pb

    mp = pd.read_parquet(V2_MP_LAT)
    mp["date"] = mp["date"].astype(str).str[:10]
    mp = mp[mp["date"] <= cutoff].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    base_df = base_df.merge(mp[["date", "total_amount_yi"]], on="date", how="left")

    if cutoff > "2026-11-27":
        extra_dates = sorted({str(d) for d in dates_win if str(d) > "2026-11-27"} | ({str(d) for d in mp["date"] if "2026-11-27" < str(d) <= cutoff}))
        mp_map = mp.set_index("date").to_dict(orient="index") if not mp.empty else {}
        win_u = {str(d): (float(up_win[i]), float(amt_win[i])) for i, d in enumerate(dates_win)}
        ext_rows = []
        for ds in extra_dates:
            r_mp = mp_map.get(ds, {})
            row = {"date": ds}
            for px_k in ("csi300", "chinext", "csi1000", "star50"):
                row[f"{px_k}_open"] = float(r_mp.get(f"{px_k}_open", np.nan))
                row[f"{px_k}_close"] = float(r_mp.get(f"{px_k}_close", np.nan))
            row["dmp_csi300_open"] = row["csi300_open"]; row["dmp_csi300_close"] = row["csi300_close"]
            row["dmp_chinext_close"] = row["chinext_close"]; row["dmp_csi1000_close"] = row["csi1000_close"]
            row["up_ratio"] = float(r_mp["up_ratio"]) if pd.notna(r_mp.get("up_ratio")) else win_u.get(ds, (np.nan, np.nan))[0]
            row["total_amount_yi"] = float(r_mp["total_amount_yi"]) if pd.notna(r_mp.get("total_amount_yi")) else win_u.get(ds, (np.nan, np.nan))[1]
            row["v3_score_eod"] = float(r_mp.get("v3_score_eod", 0.0)) if pd.notna(r_mp.get("v3_score_eod")) else 0.0
            row["v3_score_live"] = float(r_mp.get("v3_score_live", 0.0)) if pd.notna(r_mp.get("v3_score_live")) else 0.0
            ext_rows.append(row)
        df = pd.concat([base_df, pd.DataFrame(ext_rows)], ignore_index=True).sort_values("date").reset_index(drop=True)
        m_post = df["date"] > "2026-11-27"
        for k_idx in ("csi300", "chinext", "star50"):
            if f"{k_idx}_close" in df.columns:
                ret1 = df[f"{k_idx}_close"] / df[f"{k_idx}_close"].shift(1) - 1.0
                df.loc[m_post, f"{k_idx}_cc_ret"] = ret1.loc[m_post]
        df.loc[m_post, "csi300_ret5d"] = (df["csi300_close"] / df["csi300_close"].shift(5) - 1.0).loc[m_post]
        df.loc[m_post, "bench_dd_60d"] = (df["csi300_close"] / df["csi300_close"].rolling(60, min_periods=10).max() - 1.0).loc[m_post]
        df.loc[m_post, "w1b_bench_dd60_min5d"] = df["bench_dd_60d"].rolling(5, min_periods=1).min().loc[m_post]
        amt_s = pd.to_numeric(df["total_amount_yi"], errors="coerce")
        df.loc[m_post, "w1b_amt_ratio20"] = (amt_s / amt_s.rolling(20, min_periods=10).mean().shift(1)).loc[m_post]
        df.loc[m_post, "w1b_v3_max5_eod_or_live"] = np.maximum(
            pd.to_numeric(df["v3_score_eod"], errors="coerce").fillna(0.0).rolling(5, min_periods=1).max(),
            pd.to_numeric(df.get("v3_score_live", 0.0), errors="coerce").fillna(0.0).rolling(5, min_periods=1).max(),
        ).loc[m_post]
        for col in ("llm_ns_semi_ai_tech_10d", "llm_sc_tech_innovation_support_10d", "llm_hl_TECH_BOARD_REFORM_10d",
                    "llm_ns_broker_fintech_10d", "llm_sc_brokerage_investment_bank_10d", "llm_ns_new_energy_bio_10d",
                    "llm_ns_soe_div_bank_10d", "llm_ns_cons_re_10d", "llm_ns_micro_neg_10d", "pos_cluster_causal_10d",
                    "llm_is_hard_action_rescue_5d"):
            if col in df.columns:
                df[col] = df[col].ffill(limit=5)
    else:
        df = base_df

    df["csi300_ma60"] = df["dmp_csi300_close"].rolling(60, min_periods=40).mean()
    df["csi300_ma10"] = df["dmp_csi300_close"].rolling(10, min_periods=7).mean()
    df["chinext_ma60"] = df["dmp_chinext_close"].rolling(60, min_periods=40).mean()
    df["csi1000_ma60"] = df["dmp_csi1000_close"].rolling(60, min_periods=40).mean()
    df["csi1000_ma10"] = df["dmp_csi1000_close"].rolling(10, min_periods=7).mean()
    c3c = df["dmp_csi300_close"].to_numpy(np.float64)
    c1kc = df["dmp_csi1000_close"].to_numpy(np.float64)
    c3_r5_v = np.zeros(len(df)); c3_r5_v[5:] = c3c[5:] / c3c[:-5] - 1.0
    c1k_r5_v = np.zeros(len(df)); c1k_r5_v[5:] = c1kc[5:] / c1kc[:-5] - 1.0
    df["g1b"] = _hyst_state(((df["dmp_chinext_close"] > df["chinext_ma60"]) | (df["dmp_csi300_close"] > df["csi300_ma60"])).to_numpy(), 3, 3)
    df["g1c"] = _hyst_state(((df["dmp_chinext_close"] > df["chinext_ma60"]) | (df["dmp_csi300_close"] > df["csi300_ma60"]) | (df["dmp_csi1000_close"] > df["csi1000_ma60"])).to_numpy(), 3, 3)
    df["rebound_ok"] = (c3c > df["csi300_ma10"].to_numpy()) | (c1kc > df["csi1000_ma10"].to_numpy()) | (c3_r5_v > 0.0) | (c1k_r5_v > 0.0)

    wk = pd.read_parquet(WEEKLY_PARQ, columns=["date_str", "entry_date", "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m"])
    wk["ed_str"] = wk["entry_date"].fillna(wk["date_str"]).astype(str).str[:10]
    wk = wk[wk["ed_str"] <= cutoff].copy()
    wk["dt"] = pd.to_datetime(wk["ed_str"])
    wk = wk.sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["date"])
    df = pd.merge_asof(df, wk[["dt", "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m"]], on="dt", direction="backward")
    del wk, mp

    t_all = len(df)
    v3_eod = df["v3_score_eod"].fillna(0.0).to_numpy(np.float64)
    s1_eod = np.zeros(t_all, dtype=bool); last_s1 = -999
    for i in range(t_all):
        if v3_eod[i] >= 60.0 and i - last_s1 >= 20:
            s1_eod[i] = True; last_s1 = i
    dd5 = df["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy(np.float64)
    ar20 = df["w1b_amt_ratio20"].fillna(0.0).to_numpy(np.float64)
    cl10 = df.get("pos_cluster_causal_10d", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(np.float64)
    hr5 = df.get("llm_is_hard_action_rescue_5d", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(np.float64)
    v3m5 = df["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy(np.float64)
    f616 = (dd5 <= -0.08) & (ar20 >= 1.20) & (cl10 >= 2.0) & ((hr5 >= 1.0) | (v3m5 >= 65.0))
    ladder = s1_eod | f616
    c3_r1 = df["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    chx_r1 = df["chinext_cc_ret"].fillna(0.0).to_numpy(np.float64)
    up_r = df["up_ratio"].fillna(0.0).to_numpy(np.float64)
    bdd60 = df["bench_dd_60d"].fillna(0.0).to_numpy(np.float64)
    c3_prev5 = df["csi300_ret5d"].shift(1).fillna(0.0).to_numpy(np.float64)
    surge = (c3_r1 >= 0.035) & (chx_r1 >= 0.070) & (up_r >= 0.92) & (ar20 >= 1.20) & (c3_prev5 <= 0.030) & (bdd60 <= -0.050)
    wp_inj = df["wp_inject_total_incl_div_mcap_12m"].fillna(0.0).to_numpy(np.float64)
    wp_net = df["wp_net_waterpool_incl_div_mcap_12m"].fillna(-9.0).to_numpy(np.float64)
    w1_scale = np.where((wp_net >= 0.0) & (wp_inj >= 2.0), 1.0, np.where((wp_net >= -0.25) & (wp_inj >= 2.0), 0.5, 0.0))
    w1_exempt = np.where(surge, 1.0, w1_scale)
    sched_valve = np.zeros(t_all, dtype=np.int8)
    for i in range(t_all):
        if ladder[i] and w1_exempt[i] > 0:
            for off in (0, 5, 10):
                if i + off < t_all and w1_exempt[i + off] > 0:
                    sched_valve[i + off] = 1

    def _gc(c): return df[c].fillna(0.0) if c in df.columns else pd.Series(0.0, index=df.index)
    pol_tbl = np.column_stack([
        (_gc("llm_ns_semi_ai_tech_10d") + 0.5 * _gc("llm_sc_tech_innovation_support_10d") + _gc("llm_hl_TECH_BOARD_REFORM_10d")).to_numpy(np.float32),
        (_gc("llm_ns_broker_fintech_10d") + 0.5 * _gc("llm_sc_brokerage_investment_bank_10d")).to_numpy(np.float32),
        _gc("llm_ns_new_energy_bio_10d").to_numpy(np.float32),
        _gc("llm_ns_soe_div_bank_10d").to_numpy(np.float32),
        _gc("llm_ns_cons_re_10d").to_numpy(np.float32),
        _gc("llm_ns_micro_neg_10d").to_numpy(np.float32),
    ]).astype(np.float32)

    df_idx = {str(d): i for i, d in enumerate(df["date"])}
    sel_a = np.asarray([df_idx[str(d)] for d in dates_win], dtype=np.int32)
    c3_s = pd.Series(df["dmp_csi300_close"].ffill().to_numpy(np.float64))
    chx_s = pd.Series(df["dmp_chinext_close"].ffill().to_numpy(np.float64))
    return {
        "csi300_cc_ret": c3_r1[sel_a].astype(np.float32), "chinext_cc_ret": chx_r1[sel_a].astype(np.float32),
        "star50_cc_ret": _gc("star50_cc_ret").to_numpy(np.float32)[sel_a],
        "csi300_r10": (c3_s / c3_s.shift(10) - 1.0).to_numpy(np.float32)[sel_a],
        "chinext_r10": (chx_s / chx_s.shift(10) - 1.0).to_numpy(np.float32)[sel_a],
        "csi300_r30": (c3_s / c3_s.shift(30) - 1.0).to_numpy(np.float32)[sel_a],
        "chinext_r30": (chx_s / chx_s.shift(30) - 1.0).to_numpy(np.float32)[sel_a],
        "up_ratio": up_r[sel_a], "amt_ratio20": ar20[sel_a], "wp_inj": wp_inj[sel_a], "wp_net": wp_net[sel_a],
        "w1_exempt": w1_exempt[sel_a], "sched_valve": sched_valve[sel_a],
        "g1b": df["g1b"].to_numpy(bool)[sel_a], "g1c": df["g1c"].to_numpy(bool)[sel_a], "rebound_ok": df["rebound_ok"].to_numpy(bool)[sel_a],
        "c3c": c3c[sel_a], "c3_r5": (c3_s / c3_s.shift(5) - 1.0).to_numpy(np.float64)[sel_a],
        "c3_r20": (c3_s / c3_s.shift(20) - 1.0).to_numpy(np.float64)[sel_a],
        "c3_dd120": (c3_s / c3_s.rolling(120, min_periods=20).max() - 1.0).to_numpy(np.float64)[sel_a],
        "pol_tbl": pol_tbl[sel_a],
    }


def load_sw2_3layer_heat_local(dates_win: np.ndarray, cutoff: str, sw2_names: list[str]) -> dict[str, np.ndarray]:
    t_len, k2 = len(dates_win), len(sw2_names)
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    d2i = {str(d): i for i, d in enumerate(dates_win)}
    out_cols = {
        "k_inst3_t1": ("inst_lead_minus_retail_lag_3layer_t1", np.nan),
        "k_br_z60_t1": ("broker_report_share_z_60d_t1", np.nan),
        "k_ret_pct": ("retail_lag_pct_rank", np.nan),
        "k_gold_1d_t1": ("early_inst_golden_flag_t1", 0.0),
        "k_ml_z120": ("mainline_20d_z120", np.nan),
        "k_strk": ("top3_streak_days", 0.0),
        "k_strk_t1": ("top3_streak_days_t1", 0.0),
        "k_flash_z20_t1": ("heat_z_20d", np.nan),
        "k_ir_z60_t1": ("ir_surge_z_60d_t1", np.nan),
        "k_inst_rk_t1": ("inst_lead_pct_rank", np.nan),
        "k2_sh_5d": ("flash_share_5d", 0.0),
    }
    mats = {k: np.full((t_len, k2), dv, dtype=np.float32) for k, (_, dv) in out_cols.items()}
    ih = pd.read_parquet(IR_HEAT_PARQ)
    ih = ih[ih["theme_layer"] == "SW2"].copy()
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["d"] <= min(cutoff, "2026-11-27")) & ih["theme_name"].isin(s2i)]
    ti_idx = ih["d"].map(d2i).to_numpy(np.int32)
    ki_idx = ih["theme_name"].map(s2i).to_numpy(np.int32)
    ok_m = ti_idx >= 0
    ti_idx, ki_idx = ti_idx[ok_m], ki_idx[ok_m]
    ih = ih.loc[ok_m]
    for mk, (src_c, _) in out_cols.items():
        if src_c in ih.columns:
            arr = pd.to_numeric(ih[src_c], errors="coerce").to_numpy(np.float32)
            fin = np.isfinite(arr)
            mats[mk][ti_idx[fin], ki_idx[fin]] = arr[fin]
    del ih
    k_ret_pct_t1 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k_ret_pct_t1[1:] = mats["k_ret_pct"][:-1]
    mats["k_ret_pct_t1"] = k_ret_pct_t1
    if cutoff > "2026-11-27":
        for mk in mats:
            mats[mk] = pd.DataFrame(mats[mk]).ffill(limit=5).to_numpy(np.float32)
    mats["k_gold_20d_t1"] = pd.DataFrame(mats.pop("k_gold_1d_t1")).rolling(20, min_periods=1).max().to_numpy(np.float32)
    return mats


def load_gov_all_local(dates_win: np.ndarray, codes: np.ndarray, is_st_mat: np.ndarray, cutoff: str) -> tuple[dict[int, list[tuple[int, list[str]]]], np.ndarray]:
    t_len, n_stk = len(dates_win), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    re_s1_reg = re.compile(r"立案调查|证监会.*调查|涉嫌信息披露违法违规|刑事立案|留置调查")
    re_s1_rex = re.compile(r"最近五年.*处罚|收到.*监管函|问询函|回复|消除|解除|撤回")
    re_s1_del = re.compile(r"退市风险警示|\*ST|终止上市风险|暂停上市|实施退市风险警示")
    re_s1_dex = re.compile(r"撤销退市风险警示|申请撤销|不触发|解除")
    re_s1_ex = re.compile(r"(董事长|总经理|总裁|首席执行官|CEO|核心技术|总工程师|生产总监|技术总监|副总经理|副总裁|董事会秘书|董秘|实际控制人).*(辞职|辞任|离职|留置|被采取强制措施|失联|配合调查)|(留置|采取强制措施|失联|突发辞职).*(董事长|总经理|总裁|CEO|核心技术|副总经理|副总裁|董秘|实际控制人)")
    re_s1_exx = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|任期届满|退休|工作调动|到期|年龄")
    re_s1_red = re.compile(r"(控股股东|实际控制人|第一大股东).*(大宗交易|集中竞价|减持计划|预披露减持|拟减持.*([2-9]|1[0-9])%|减持股份比例达到)")
    re_s1_rdx = re.compile(r"被动稀释|可转债转股|激励|减持时间届满|提前终止|减持计划实施完毕|未减持|完成减持|误操作|回购")
    re_nf_reg = re.compile(r"立案调查|立案告知|被证监会立案|重大违法强制退市|退市风险警示|实施退市风险|终止上市|行政处罚事先告知|行政处罚决定|市场禁入|公开谴责|公开认定|责令改正|移送公安|涉嫌犯罪|被采取留置|实施留置|立案侦查|刑事强制措施|逮捕|刑事拘留")
    re_nf_clr = re.compile(r"撤销退市风险警示|解除留置|立案调查结案|撤回实施退市风险|撤销其他风险警示")
    re_nf_rl = re.compile(r"董事长|副董事长|总经理|总裁|法定代表人|实际控制人|核心技术人员|董秘")
    re_nf_act = re.compile(r"辞职|辞任|离职|解聘|罢免|免职|被留置|失联")
    re_nf_exc = re.compile(r"届满|换届|退休|到龄|工作调动|工作调整|不再兼任|内部职务调整|补选|增补|选举")
    re_nf_rp = re.compile(r"减持计划|预披露.{0,8}减持|拟减持|集中竞价减持计划|大宗交易减持计划")
    re_nf_rc = re.compile(r"控股股东|实际控制人|第一大股东|一致行动人|董事长|总经理")
    re_nf_dn = re.compile(r"减持计划.{0,12}(?:完成|届满|实施完毕|终止|提前终止)|未实施减持|终止减持")
    re_nf_rx = re.compile(r"承诺不减持|自愿不减持|不减持承诺|增持计划|回购")

    def _rel(ttl: str) -> bool:
        return bool(re_s1_reg.search(ttl) or re_s1_del.search(ttl) or re_s1_ex.search(ttl) or re_s1_red.search(ttl) or re_nf_reg.search(ttl) or re_nf_clr.search(ttl) or (re_nf_rl.search(ttl) and re_nf_act.search(ttl)) or re_nf_rp.search(ttl) or re_nf_dn.search(ttl))

    min_d = (datetime.strptime(str(dates_win[0]), "%Y-%m-%d") - timedelta(days=200)).strftime("%Y-%m-%d")
    re_c6 = re.compile(r"(\d{6})")
    seen, kept = set(), []

    def _ing(sc_r, pdt_r, ttl_r):
        ttl = str(ttl_r or "")
        if not _rel(ttl):
            return
        m6 = re_c6.search(str(sc_r or ""))
        if not m6:
            return
        c6 = m6.group(1).zfill(6)
        jv = c2j.get(c6, -1)
        if jv < 0:
            return
        pdt = str(pdt_r or "").strip()
        key = (c6, pdt, ttl)
        if key not in seen:
            seen.add(key); kept.append((jv, pdt, ttl))

    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        cur = con.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) BETWEEN ? AND ?", (min_d, cutoff))
        while (batch := cur.fetchmany(25_000)):
            for sc_r, pdt_r, ttl_r in batch:
                _ing(sc_r, pdt_r, ttl_r)
        con.close()
    if REG_TOX_PARQ.exists():
        rt = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt_d = rt["pub_datetime_cst"].astype(str).str[:10]
        rt = rt[(rt_d >= min_d) & (rt_d <= cutoff)]
        for sc_r, pdt_r, ttl_r in zip(rt["sec_code"], rt["pub_datetime_cst"], rt["title"]):
            _ing(sc_r, pdt_r, ttl_r)
        del rt, rt_d
    del seen

    gov_s1_by_j: dict[int, list[tuple[int, list[str]]]] = {}
    reg_mat = np.zeros((t_len, n_stk), dtype=bool)
    exec_mat = np.zeros((t_len, n_stk), dtype=bool)
    red_mat = np.zeros((t_len, n_stk), dtype=bool)
    if kept:
        ds_a = np.array([r[1][:10] for r in kept], dtype="<U10")
        hm_a = np.array([r[1][11:19] if len(r[1]) >= 19 else "23:59:59" for r in kept], dtype="<U8")
        ti_arr = np.where(hm_a < "09:20:00", np.searchsorted(dates_win, ds_a, side="left"), np.searchsorted(dates_win, ds_a, side="right")).astype(np.int32)
        s1_hit, nf_rows = {}, []
        for (j_v, _pdt, ttl), ti_v in zip(kept, ti_arr.tolist()):
            if 0 <= ti_v < t_len:
                tgs = []
                if re_s1_reg.search(ttl) and not re_s1_rex.search(ttl): tgs.append("GOV_REG_INV")
                if re_s1_del.search(ttl) and not re_s1_dex.search(ttl): tgs.append("GOV_DELIST_RISK")
                if re_s1_ex.search(ttl) and not re_s1_exx.search(ttl): tgs.append("GOV_EXEC_LEAVE")
                if re_s1_red.search(ttl) and not re_s1_rdx.search(ttl): tgs.append("GOV_CTRL_REDUCE")
                if tgs:
                    s1_hit.setdefault((ti_v, j_v), set()).update(tgs)
            if ti_v < t_len:
                ti_c = max(0, ti_v)
                if re_nf_reg.search(ttl) and not re_nf_clr.search(ttl): nf_rows.append((j_v, ti_c, "REG"))
                elif re_nf_clr.search(ttl) and ti_v >= 0: nf_rows.append((j_v, ti_v, "CLR_REG"))
                if re_nf_rl.search(ttl) and re_nf_act.search(ttl) and not re_nf_exc.search(ttl): nf_rows.append((j_v, ti_c, "EXEC"))
                if re_nf_rp.search(ttl) and re_nf_rc.search(ttl) and not re_nf_dn.search(ttl) and not re_nf_rx.search(ttl): nf_rows.append((j_v, ti_c, "RED"))
                elif re_nf_dn.search(ttl) and ti_v >= 0: nf_rows.append((j_v, ti_v, "CLR_RED"))
        for (ti_v, j_v), tgs in s1_hit.items():
            gov_s1_by_j.setdefault(j_v, []).append((ti_v, sorted(tgs)))
        for j_v in gov_s1_by_j:
            gov_s1_by_j[j_v].sort()
        nf_rows.sort(key=lambda x: (x[0], x[1]))
        reg_end, red_end = {}, {}
        for j_v, ti_v, tg in nf_rows:
            if tg == "REG":
                en = min(t_len - 1, ti_v + 59); reg_end[j_v] = max(reg_end.get(j_v, -1), en); reg_mat[ti_v : reg_end[j_v] + 1, j_v] = True
            elif tg == "CLR_REG" and ti_v <= reg_end.get(j_v, -1):
                reg_mat[ti_v : reg_end[j_v] + 1, j_v] = False; reg_end[j_v] = ti_v - 1
            elif tg == "EXEC":
                exec_mat[ti_v : min(t_len, ti_v + 60), j_v] = True
            elif tg == "RED":
                en = min(t_len - 1, ti_v + 119); red_end[j_v] = max(red_end.get(j_v, -1), en); red_mat[ti_v : red_end[j_v] + 1, j_v] = True
            elif tg == "CLR_RED" and ti_v <= red_end.get(j_v, -1):
                red_mat[ti_v : red_end[j_v] + 1, j_v] = False; red_end[j_v] = ti_v - 1
    del kept
    gov_nofin = is_st_mat | reg_mat | exec_mat | red_mat
    del reg_mat, exec_mat, red_mat
    return gov_s1_by_j, gov_nofin


def load_community_matrices_local(dates_win: np.ndarray, codes: np.ndarray, amt_yi: np.ndarray, fmv: np.ndarray, r1: np.ndarray, bt: np.ndarray, is_20cm: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    t_len, n_stk = len(dates_win), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    xq_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    gb_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    gb_euph = np.zeros((t_len, n_stk), dtype=np.float32)
    rx_eu = re.compile(r"翻倍|十倍|龙头|妖股|买爆|梭哈|满仓|牛市|起飞|大肉|涨停|连板|抢筹|主升浪|踏空|封板")
    min_d = (datetime.strptime(str(dates_win[0]), "%Y-%m-%d") - timedelta(days=90)).strftime("%Y-%m-%d")
    cut_ts = f"{cutoff} 15:00:00"
    rx_c6 = re.compile(r"(\d{6})")

    def _add_rows(rows, tmat, emat=None):
        if not rows:
            return
        dp = np.array([str(r[1] or "")[:10] for r in rows], "<U10")
        hp = np.array([str(r[1] or "")[11:19] for r in rows], "<U8")
        ti = np.where(hp > "15:00:00", np.searchsorted(dates_win, dp, side="right"), np.searchsorted(dates_win, dp, side="left"))
        jx = np.array([c2j.get(m.group(1), -1) if (m := rx_c6.search(str(r[0] or ""))) else -1 for r in rows], dtype=np.int32)
        ok = (ti < t_len) & (jx >= 0)
        if np.any(ok):
            np.add.at(tmat, (ti[ok], jx[ok]), 1.0)
            if emat is not None:
                eu = np.array([bool(rx_eu.search(str(r[2] or ""))) for r in rows], dtype=bool)
                ok_e = ok & eu
                if np.any(ok_e):
                    np.add.at(emat, (ti[ok_e], jx[ok_e]), 1.0)

    if XQ_GB_DB.exists() and min_d <= "2026-11-12":
        con1 = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
        end1 = min(cut_ts, "2026-11-12 15:00:00")
        cur1 = con1.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE substr(created_time_str,1,10) >= ? AND created_time_str <= ?", (min_d, end1))
        while (rb := cur1.fetchmany(60_000)):
            _add_rows(rb, xq_cnt)
        cur_g = con1.execute("SELECT sec_code, pub_time, title FROM guba_posts WHERE substr(pub_time,1,10) >= ? AND pub_time <= ?", (min_d, end1))
        while (rb := cur_g.fetchmany(60_000)):
            _add_rows(rb, gb_cnt, gb_euph)
        con1.close()
    if cut_ts > "2026-11-12 15:00:00" and COMM_DB.exists():
        con2 = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
        cur2 = con2.execute("SELECT source, symbol, pub_datetime_cst, title FROM community_posts WHERE pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?", (cut_ts,))
        while (rb := cur2.fetchmany(60_000)):
            _add_rows([(r[1], r[2]) for r in rb if r[0] == "xueqiu"], xq_cnt)
            _add_rows([(r[1], r[2], r[3]) for r in rb if "guba" in str(r[0] or "")], gb_cnt, gb_euph)
        con2.close()

    lo5 = np.maximum(0, np.arange(t_len) - 4); lo60 = np.maximum(0, np.arange(t_len) - 59)
    cs_x = np.vstack([np.zeros((1, n_stk), np.float32), np.cumsum(xq_cnt, axis=0, dtype=np.float64).astype(np.float32)])
    x5 = (cs_x[1:] - cs_x[lo5]).astype(np.float32); x60 = cs_x[1:] - cs_x[lo60]
    xq_surge = ((x5 / 5.0) / np.maximum(x60 / 60.0, 0.2)).astype(np.float32)
    del xq_cnt, cs_x, x60
    cs_g = np.vstack([np.zeros((1, n_stk), np.float32), np.cumsum(gb_cnt, axis=0, dtype=np.float64).astype(np.float32)])
    g5 = cs_g[1:] - cs_g[lo5]
    g60_lag = np.vstack([np.zeros((1, n_stk), np.float32), (cs_g[1:] - cs_g[lo60])[:-1]])
    gb_surge_1v60 = (gb_cnt / np.maximum(g60_lag / 60.0, 0.20)).astype(np.float32)
    del cs_g, gb_cnt, g60_lag
    cs_e = np.vstack([np.zeros((1, n_stk), np.float32), np.cumsum(gb_euph, axis=0, dtype=np.float64).astype(np.float32)])
    gb_euph_5d = np.where(g5 >= 3.0, (cs_e[1:] - cs_e[lo5]) / np.maximum(g5, 1.0), 0.0).astype(np.float32)
    del gb_euph, cs_e, g5
    lim_t = np.where(is_20cm, 0.195, np.where(bt == 2, 0.292, 0.095))[None, :]
    zt_mega = (r1 >= lim_t) & ((fmv >= 150.0) | (amt_yi >= 50.0)) & (xq_surge >= 1.5)
    cs_t = np.vstack([np.zeros((1, n_stk), np.int32), np.cumsum(zt_mega.astype(np.int32), axis=0)])
    trap_5d = ((cs_t[1:] - cs_t[lo5]) > 0).astype(np.int8)
    del zt_mega, cs_t; gc.collect()
    return {"xq_cnt_5d": x5, "xq_surge_5v60": xq_surge, "gb_euph_ratio_5d": gb_euph_5d, "gb_surge_1v60": gb_surge_1v60, "zt_150yi_trap_5d": trap_5d}


def load_us_and_reports_local(dates_ev: np.ndarray, cutoff: str, codes: np.ndarray, sw2: np.ndarray, sw2_names: list[str], unk2: int) -> dict[str, np.ndarray]:
    all_b = sorted({t for lst in US_BASKETS.values() for t in lst})
    all_c = sorted({t for lst in US_CHAINS_S4.values() for t in lst})
    all_tks = sorted(set(all_b) | set(all_c))
    min_d = (datetime.strptime(str(dates_ev[0]), "%Y-%m-%d") - timedelta(days=140)).strftime("%Y-%m-%d")
    pf = pq.ParquetFile(US_ALL_PARQ)
    tk_pa = pa.array(all_tks); ts_lo = pa.scalar(pd.Timestamp(min_d), type=pa.timestamp("ns")); ts_hi = pa.scalar(pd.Timestamp(cutoff), type=pa.timestamp("ns"))
    chunks = []
    for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
        sub = batch.filter(pc.and_(pc.is_in(batch["ticker"], value_set=tk_pa), pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi))))
        if sub.num_rows > 0:
            b = sub.to_pandas(); b["ds"] = b["date"].dt.strftime("%Y-%m-%d"); chunks.append(b[["ds", "ticker", "adj_close"]])
    df_us = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["ds", "ticker", "adj_close"])
    del chunks, pf; pa.default_memory_pool().release_unused()
    if US_SPY_PARQ.exists():
        sp = pd.read_parquet(US_SPY_PARQ).reset_index()
        dc = "date" if "date" in sp.columns else ("Date" if "Date" in sp.columns else sp.columns[0])
        sdt = pd.to_datetime(sp[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype): sdt = sdt.dt.tz_localize(None)
        sp["ds"] = sdt.dt.strftime("%Y-%m-%d")
        sp = sp[(sp["ds"] >= min_d) & (sp["ds"] <= cutoff)].copy()
        pxc = "adj_close" if "adj_close" in sp.columns else "close"
        sp["ticker"] = "SPY"
        df_us = pd.concat([df_us, sp[["ds", "ticker", pxc]].rename(columns={pxc: "adj_close"})], ignore_index=True)

    df_us = df_us.sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="last").reset_index(drop=True)
    t_ev = len(dates_ev)
    aligned = {}
    for tk, sub in df_us.groupby("ticker", sort=False):
        ac_s = pd.to_numeric(sub["adj_close"], errors="coerce")
        r20_s = (ac_s / ac_s.shift(20) - 1.0).to_numpy(np.float32)
        r60_s = (ac_s / ac_s.shift(60) - 1.0).to_numpy(np.float32)
        u_ds = sub["ds"].to_numpy("<U10")
        idx_lt = np.searchsorted(u_ds, dates_ev, side="left") - 1
        ok_i = idx_lt >= 0; safe_i = np.clip(idx_lt, 0, max(len(u_ds) - 1, 0))
        aligned[str(tk)] = {"r20": np.where(ok_i, r20_s[safe_i], np.nan).astype(np.float32), "r60": np.where(ok_i, r60_s[safe_i], np.nan).astype(np.float32)}
    del df_us

    b_names = list(US_BASKETS.keys())
    us_tbl = np.full((t_ev, len(b_names)), np.nan, dtype=np.float32)
    for bi, bn in enumerate(b_names):
        m20 = [aligned[t]["r20"] for t in US_BASKETS[bn] if t in aligned]
        if m20:
            with np.errstate(all="ignore"): us_tbl[:, bi] = np.nanmean(np.vstack(m20), axis=0).astype(np.float32)
    spy_r20 = aligned["SPY"]["r20"] if "SPY" in aligned else np.full(t_ev, np.nan, dtype=np.float32)
    us_s4_r20 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    us_s4_r60 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    for cid, mbs in US_CHAINS_S4.items():
        m20 = [aligned[t]["r20"] for t in mbs if t in aligned]; m60 = [aligned[t]["r60"] for t in mbs if t in aligned]
        with np.errstate(all="ignore"):
            if m20: us_s4_r20[:, cid] = np.nanmean(np.vstack(m20), axis=0).astype(np.float32)
            if m60: us_s4_r60[:, cid] = np.nanmean(np.vstack(m60), axis=0).astype(np.float32)
    us_s4_ex20 = (us_s4_r20 - spy_r20[:, None]).astype(np.float32)

    # Pure coverage counts from broker & industry reports (STRICTLY zero eps/pe/rating!)
    n_stk, k2 = len(codes), len(sw2_names)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}; s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    br_fc = np.zeros((t_ev, n_stk), dtype=np.float32); br_tot = np.zeros((t_ev, n_stk), dtype=np.float32)
    if BROKER_PARQ.exists():
        br = pd.read_parquet(BROKER_PARQ, columns=["publish_date", "code", "is_first_coverage"])
        br["d"] = br["publish_date"].astype(str).str[:10]
        br = br[br["d"] <= cutoff]
        ti = np.searchsorted(dates_ev, br["d"].to_numpy("<U10"), side="left")
        jx = br["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        fc = br["is_first_coverage"].fillna(False).to_numpy(bool)
        ok = (ti < t_ev) & (jx >= 0)
        if np.any(ok):
            np.add.at(br_tot, (ti[ok], jx[ok]), 1.0)
            ok_f = ok & fc
            if np.any(ok_f): np.add.at(br_fc, (ti[ok_f], jx[ok_f]), 1.0)
        del br
    br_fc_30d = roll_sum(br_fc, 30); br_tot_30d = roll_sum(br_tot, 30); br_tot_180d = roll_sum(br_tot, 180)
    br_cov_accel = np.where(np.isfinite(br_tot_30d) & np.isfinite(br_tot_180d), br_tot_30d / np.maximum((br_tot_180d / 6.0), 0.5), 0.0).astype(np.float32)
    del br_fc, br_tot, br_tot_30d, br_tot_180d

    ir_d = np.zeros((t_ev, k2), dtype=np.float32)
    if IND_REP_PARQ.exists():
        ir = pd.read_parquet(IND_REP_PARQ, columns=["publish_date", "industry_name"])
        ir["d"] = ir["publish_date"].astype(str).str[:10]; ir = ir[ir["d"] <= cutoff]
        ti = np.searchsorted(dates_ev, ir["d"].to_numpy("<U10"), side="left")
        ki = ir["industry_name"].astype(str).map(s2i).fillna(-1).to_numpy(np.int32)
        ok = (ti < t_ev) & (ki >= 0)
        if np.any(ok): np.add.at(ir_d, (ti[ok], ki[ok]), 1.0)
        del ir
    ir_30d_k2 = roll_sum(ir_d, 30); del ir_d
    ir_p95_k2 = np.zeros((t_ev, k2), dtype=bool)
    for ti in range(t_ev):
        row = ir_30d_k2[ti]
        pos = row[row > 0]
        if len(pos) >= 5:
            ir_p95_k2[ti] = row >= float(np.percentile(pos, 95))
    ind_rep_p95 = np.zeros((t_ev, n_stk), dtype=bool)
    ind_rep_cnt_30d = np.zeros((t_ev, n_stk), dtype=np.float32)
    valid_s2 = (sw2 >= 0) & (sw2 < k2) & (sw2 != unk2)
    t_g = np.arange(t_ev)[:, None]
    ind_rep_p95[valid_s2] = ir_p95_k2[t_g.repeat(n_stk, axis=1)[valid_s2], sw2[valid_s2]]
    ind_rep_cnt_30d[valid_s2] = ir_30d_k2[t_g.repeat(n_stk, axis=1)[valid_s2], sw2[valid_s2]]
    del ir_30d_k2, ir_p95_k2, valid_s2, t_g
    return {
        "us_tbl": us_tbl, "us_s4_r20": us_s4_r20, "us_s4_r60": us_s4_r60, "us_s4_ex20": us_s4_ex20,
        "br_fc_30d": np.nan_to_num(br_fc_30d, nan=0.0).astype(np.float32),
        "br_cov_accel": np.nan_to_num(br_cov_accel, nan=0.0).astype(np.float32),
        "ind_rep_p95": ind_rep_p95, "ind_rep_cnt_30d": np.nan_to_num(ind_rep_cnt_30d, nan=0.0).astype(np.float32),
    }


def _is_non_bj(tk: str) -> bool:
    if not tk or tk.endswith(".BJ"):
        return False
    c6 = tk[:6]
    return not c6.startswith(("8", "4", "920"))


def ffill_chunked(mat: np.ndarray, limit: int | None = None) -> np.ndarray:
    t_len, n_stk = mat.shape
    out = np.empty((t_len, n_stk), dtype=np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        out[:, c0:c1] = pd.DataFrame(mat[:, c0:c1]).ffill(limit=limit).to_numpy(np.float32)
    return out


def _compute_s2_desoe_local(ht, is_st, r1, r5, r20, amt_y, amt20, amt20v60, fmv, ac_ff, ma20, zt_ev, sw2, unk2, k2):
    t_len, _ = ht.shape
    valid_k = np.zeros((t_len, k2), dtype=bool)
    ex3_r1 = np.full((t_len, k2), np.nan, dtype=np.float64)
    med_r1 = np.full((t_len, k2), np.nan, dtype=np.float64)
    t5a_r1 = np.full((t_len, k2), np.nan, dtype=np.float64)
    ind_amt = np.zeros((t_len, k2), dtype=np.float64)
    pct_ma20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    zt_pct = np.zeros((t_len, k2), dtype=np.float32)
    mkt_amt = np.zeros(t_len, dtype=np.float64)
    k2_r1_ew = np.zeros((t_len, k2), dtype=np.float64)
    k2_lcnt = np.zeros((t_len, k2), dtype=np.int16)
    k2_t5_r20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_ew_r5 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_ew_r20 = np.full((t_len, k2), np.nan, dtype=np.float32)
    k2_t5_nliq5 = np.zeros((t_len, k2), dtype=bool)

    for ti in range(t_len):
        ok_b = ht[ti] & (~is_st[ti]) & np.isfinite(r1[ti])
        ok = ok_b & (sw2[ti] >= 0) & (sw2[ti] != unk2) & (sw2[ti] < k2)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        tot_m = float(np.nansum(amt_y[ti, ok_b]) / 1e8)
        mkt_amt[ti] = tot_m
        gs = sw2[ti, idx]
        fmvs = np.nan_to_num(fmv[ti, idx], nan=0.0)
        order = np.lexsort((-fmvs, gs))
        gs_s, cols = gs[order], idx[order]
        brk = np.flatnonzero(gs_s[1:] != gs_s[:-1]) + 1
        ab20_t = np.isfinite(ac_ff[ti]) & np.isfinite(ma20[ti]) & (ac_ff[ti] > ma20[ti])
        for st_i, en_i in zip(np.r_[0, brk], np.r_[brk, len(gs_s)]):
            gid = int(gs_s[st_i]); cnt = en_i - st_i
            if cnt <= 0:
                continue
            valid_k[ti, gid] = True
            cs = cols[st_i:en_i]
            gr1 = r1[ti, cs].astype(np.float64)
            gam = np.nan_to_num(amt_y[ti, cs].astype(np.float64) / 1e8, nan=0.0)
            ga20 = np.nan_to_num(amt20[ti, cs].astype(np.float64), nan=0.0)
            ex3_r1[ti, gid] = float(np.mean(gr1[min(3, max(0, cnt - 3)) :]))
            med_r1[ti, gid] = float(np.median(gr1))
            k5 = min(5, cnt)
            t5a_r1[ti, gid] = float(np.mean(gr1[np.argpartition(-ga20, k5 - 1)[:k5]]))
            ind_amt[ti, gid] = float(np.sum(gam))
            pct_ma20[ti, gid] = float(np.mean(ab20_t[cs]))
            zt_pct[ti, gid] = float(np.mean(zt_ev[ti, cs]))
            k2_r1_ew[ti, gid] = float(np.mean(gr1))
            lc = int(np.sum(ga20 >= 2.0)); k2_lcnt[ti, gid] = lc
            vr5 = r5[ti, cs][np.isfinite(r5[ti, cs])]; vr20 = r20[ti, cs][np.isfinite(r20[ti, cs])]
            if len(vr5): k2_ew_r5[ti, gid] = float(np.mean(vr5))
            if len(vr20): k2_ew_r20[ti, gid] = float(np.mean(vr20))
            ord_a = cs[np.argsort(-ga20, kind="mergesort")][:k5]
            vt5 = r20[ti, ord_a][np.isfinite(r20[ti, ord_a])]
            if len(vt5) and lc >= 5:
                k2_t5_nliq5[ti, gid] = True
                k2_t5_r20[ti, gid] = float(np.mean(vt5))

    ind_amt_sh = np.where(mkt_amt[:, None] > 1.0, ind_amt / np.maximum(mkt_amt[:, None], 1.0), 0.0)
    def _comp(r1_k, w):
        lg = np.where(valid_k, np.log1p(np.clip(np.nan_to_num(r1_k, nan=0.0), -0.3, 0.3)), 0.0)
        cs_l = np.vstack([np.zeros((1, k2), np.float64), np.cumsum(lg, axis=0)])
        cs_c = np.vstack([np.zeros((1, k2), np.int32), np.cumsum(valid_k.astype(np.int32), axis=0)])
        lo, hi = np.maximum(0, np.arange(1, t_len + 1) - w), np.arange(1, t_len + 1)
        return np.where(valid_k & ((cs_c[hi] - cs_c[lo]) >= max(1, w // 2)), np.expm1(cs_l[hi] - cs_l[lo]), np.nan).astype(np.float32)

    ex3_5, ex3_20 = _comp(ex3_r1, 5), _comp(ex3_r1, 20)
    med_5, med_20 = _comp(med_r1, 5), _comp(med_r1, 20)
    t5a_5, t5a_20 = _comp(t5a_r1, 5), _comp(t5a_r1, 20)
    amt_ma20 = roll_mean(np.where(valid_k, ind_amt.astype(np.float32), np.nan), 20, 10)
    amt_ma60 = roll_mean(np.where(valid_k, ind_amt.astype(np.float32), np.nan), 60, 20)
    sh_5 = roll_mean(np.where(valid_k, ind_amt_sh.astype(np.float32), np.nan), 5, 3)
    sh_60 = roll_mean(np.where(valid_k, ind_amt_sh.astype(np.float32), np.nan), 60, 20)
    a20v60_k = np.where(valid_k & (amt_ma60 > 0), amt_ma20 / np.maximum(amt_ma60, 1e-6), np.nan).astype(np.float32)
    sh_5v60_k = np.where(valid_k & (sh_60 > 0), sh_5 / np.maximum(sh_60, 1e-6), np.nan).astype(np.float32)
    pma20_c5 = np.full((t_len, k2), np.nan, dtype=np.float32)
    pma20_c5[5:] = np.where(valid_k[5:] & valid_k[:-5], pct_ma20[5:] - pct_ma20[:-5], np.nan)
    zt_5d = roll_mean(zt_pct, 5, 3)
    d20_raw = (0.25 * np.nan_to_num(cs_rank_pct(ex3_20, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct(med_20, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct(t5a_20, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct(pct_ma20, valid_k), nan=0.5) + 0.15 * np.nan_to_num(cs_rank_pct(a20v60_k, valid_k), nan=0.5)).astype(np.float32)
    d20_rk = cs_rank_pct(np.where(valid_k & np.isfinite(ex3_20), d20_raw, np.nan).astype(np.float32), valid_k)
    d5_raw = (0.25 * np.nan_to_num(cs_rank_pct(ex3_5, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct(med_5, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct(t5a_5, valid_k), nan=0.5) + 0.20 * np.nan_to_num(cs_rank_pct(sh_5v60_k, valid_k), nan=0.5) + 0.15 * np.nan_to_num(cs_rank_pct(pma20_c5, valid_k), nan=0.5)).astype(np.float32)
    d5_rk = cs_rank_pct(np.where(valid_k & np.isfinite(ex3_5), d5_raw, np.nan).astype(np.float32), valid_k)
    k2_t5_rk20 = np.full((t_len, k2), 999, dtype=np.int16)
    k2_t5_cut = np.full((t_len, 3), np.nan, dtype=np.float32)  # cut5, cut12, cut25
    for ti in range(t_len):
        ks = np.flatnonzero(k2_t5_nliq5[ti] & np.isfinite(k2_t5_r20[ti]))
        if len(ks):
            ord_k = ks[np.argsort(-k2_t5_r20[ti, ks], kind="mergesort")]
            for rk, ki in enumerate(ord_k, 1):
                k2_t5_rk20[ti, ki] = rk
            vals = k2_t5_r20[ti, ord_k]
            k2_t5_cut[ti, 0] = float(vals[min(4, len(vals) - 1)])
            k2_t5_cut[ti, 1] = float(vals[min(11, len(vals) - 1)])
            k2_t5_cut[ti, 2] = float(vals[min(24, len(vals) - 1)])
    return d20_rk, d5_rk, zt_5d, {"k2_r1_ew": k2_r1_ew, "k2_t5_rk20": k2_t5_rk20, "k2_t5_cut": k2_t5_cut, "k2_ew_r5": k2_ew_r5, "k2_ew_r20": k2_ew_r20, "k2_lcnt": k2_lcnt}


def build_core_env(end_cutoff: str = "2026-12-02", start_date: str = "2020-01-02") -> dict[str, Any]:
    ad_pf = pq.ParquetFile(A_DAILY_PARQ)
    day_set: set[int] = set()
    for b in ad_pf.iter_batches(batch_size=350_000, columns=["date"]):
        d_i = pc.divide(pc.cast(b["date"], pa.int64()), 86_400_000_000_000)
        day_set.update(int(x) for x in pc.unique(d_i).to_pylist() if x is not None)
    del ad_pf; pa.default_memory_pool().release_unused()
    lo_day = int(np.datetime64(start_date, "D").astype("int64"))
    cut_day = int(np.datetime64(end_cutoff, "D").astype("int64"))
    win_days_arr = np.array(sorted(d for d in day_set if lo_day <= d <= cut_day), dtype=np.int32)
    dates = np.array([str(np.datetime64(int(d), "D")) for d in win_days_arr], dtype="<U10")
    eff_cut = str(dates[-1]); win_start = str(dates[0]); t_len = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}; day2i = {int(d): i for i, d in enumerate(win_days_arr)}

    pre_dl: dict[str, int] = {}
    tk_set: set[str] = set()
    ts_lo = pa.scalar(pd.Timestamp(win_start), type=pa.timestamp("ns"))
    ts_hi = pa.scalar(pd.Timestamp(eff_cut), type=pa.timestamp("ns"))
    for fp in (A_DAILY_PARQ, A_DELIST_PARQ):
        if not fp.exists(): continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "volume", "close", "qfq_factor"]):
            pre_sub = batch.filter(pc.and_(pc.less(batch["date"], ts_lo), pc.greater(batch["volume"], 0.0)))
            if pre_sub.num_rows > 0:
                for rec in pc.value_counts(pre_sub["ticker"]).to_pylist():
                    tk_k = str(rec["values"])
                    if _is_non_bj(tk_k): pre_dl[tk_k] = pre_dl.get(tk_k, 0) + int(rec["counts"])
            sub = batch.filter(pc.and_(pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)), pc.and_(pc.greater(batch["volume"], 0.0), pc.and_(pc.greater(batch["close"], 0.0), pc.greater(batch["qfq_factor"], 0.0)))))
            if sub.num_rows > 0:
                for tk_u in pc.unique(sub["ticker"]).to_pylist():
                    if _is_non_bj(str(tk_u)): tk_set.add(str(tk_u))
            del pre_sub, sub
        del pf; pa.default_memory_pool().release_unused()

    tickers = np.array(sorted(tk_set), dtype="<U12")
    codes = np.array([str(t)[:6] for t in tickers], dtype="<U6")
    n_stk = len(tickers); t2j = {str(t): j for j, t in enumerate(tickers)}
    bt = np.array([1 if str(t).startswith(("300", "301", "688", "689")) else 0 for t in tickers], dtype=np.int8)
    is_20cm = bt == 1

    ht = np.zeros((t_len, n_stk), dtype=bool)
    op_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    hi_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    lo_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    cl_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    qf_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    vol_s = np.zeros((t_len, n_stk), dtype=np.float32)
    amt_y = np.zeros((t_len, n_stk), dtype=np.float32)
    osh_r = np.full((t_len, n_stk), np.nan, dtype=np.float32)

    for fp in (A_DAILY_PARQ, A_DELIST_PARQ):
        if not fp.exists(): continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=180_000, columns=["date", "ticker", "open", "high", "low", "close", "volume", "amount", "oshare", "qfq_factor"]):
            sub = batch.filter(pc.and_(pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi)), pc.and_(pc.greater(batch["volume"], 0.0), pc.and_(pc.greater(batch["close"], 0.0), pc.greater(batch["qfq_factor"], 0.0)))))
            if sub.num_rows > 0:
                d_i32 = pc.divide(pc.cast(sub["date"], pa.int64()), 86_400_000_000_000).to_numpy(zero_copy_only=False).astype(np.int32)
                ti = np.array([day2i.get(int(dv), -1) for dv in d_i32], dtype=np.int32)
                si = np.array([t2j.get(str(tv), -1) for tv in sub["ticker"].to_pylist()], dtype=np.int32)
                ok = (ti >= 0) & (si >= 0)
                if np.any(ok):
                    tv, sv = ti[ok], si[ok]; ht[tv, sv] = True
                    op_r[tv, sv] = sub["open"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    hi_r[tv, sv] = sub["high"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    lo_r[tv, sv] = sub["low"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    cl_r[tv, sv] = sub["close"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    qf_r[tv, sv] = sub["qfq_factor"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                    vol_s[tv, sv] = np.nan_to_num(sub["volume"].to_numpy(zero_copy_only=False).astype(np.float32)[ok], nan=0.0)
                    amt_y[tv, sv] = np.nan_to_num(sub["amount"].to_numpy(zero_copy_only=False).astype(np.float32)[ok], nan=0.0)
                    osh_r[tv, sv] = sub["oshare"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
            del sub
        del pf; pa.default_memory_pool().release_unused()
    gc.collect()

    ao = (op_r / qf_r).astype(np.float32); ah = (hi_r / qf_r).astype(np.float32)
    al = (lo_r / qf_r).astype(np.float32); ac = (cl_r / qf_r).astype(np.float32)
    del op_r, hi_r, lo_r, qf_r
    ac_ff = ffill_chunked(np.where(ht & (ac > 0), ac, np.nan))
    prev_ac = np.vstack([np.full((1, n_stk), np.nan, np.float32), ac_ff[:-1]])
    ah_raw = np.where(ht & np.isfinite(ah) & (ah > 0), ah, np.nan).astype(np.float32)
    ah_u = np.where(ht & np.isfinite(ah) & (ah > 0), ah, ac_ff).astype(np.float32)
    al_u = np.where(ht & np.isfinite(al) & (al > 0), al, ac_ff).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = np.where(ht & (prev_ac > 0), ac / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)
        op_ret = np.where(ht & (prev_ac > 0), ao / np.maximum(prev_ac, 1e-6) - 1.0, np.nan).astype(np.float32)
    upsh1 = np.where(ht, (ah - np.maximum(ao, ac_ff)) / np.maximum(ah - al, 1e-4), np.nan).astype(np.float32)
    ush_s1 = np.where(ht & np.isfinite(ah) & (prev_ac > 0), np.maximum(0.0, ah - np.maximum(ao, ac_ff)) / np.maximum(prev_ac, 1e-6), np.nan).astype(np.float32)
    clv_t = np.where(ht & ((ah - al) > 1e-5), (ac - al) / np.maximum(ah - al, 1e-5), 0.5).astype(np.float32)
    lsh_t = np.where(ht & ((ah - al) > 1e-5), (np.minimum(ao, ac) - al) / np.maximum(ah - al, 1e-5), 0.0).astype(np.float32)
    amp_t = np.where(ht & (prev_ac > 0), (ah - al) / np.maximum(prev_ac, 1e-6), np.nan).astype(np.float32)
    del ah, al, ac, prev_ac; gc.collect()

    # Pure non-financial ST & float_mv_yi ONLY
    is_st = np.zeros((t_len, n_stk), dtype=bool)
    fmv = np.full((t_len, n_stk), np.nan, dtype=np.float32)
    pf_v = pq.ParquetFile(VAL_ISST_PARQ)
    v_lo_s, v_hi_s = pa.scalar(win_start, type=pa.string()), pa.scalar(min(eff_cut, "2026-11-26"), type=pa.string())
    for b in pf_v.iter_batches(batch_size=300_000, columns=["date", "ticker", "isST", "float_mv_yi"]):
        d_s10 = pc.utf8_slice_codeunits(b["date"], 0, 10)
        sub_b = b.filter(pc.and_(pc.greater_equal(d_s10, v_lo_s), pc.less_equal(d_s10, v_hi_s)))
        if sub_b.num_rows == 0: continue
        tv = np.array([d2i.get(str(d), -1) for d in pc.utf8_slice_codeunits(sub_b["date"], 0, 10).to_pylist()], dtype=np.int32)
        sv = np.array([t2j.get(str(t), -1) for t in sub_b["ticker"].to_pylist()], dtype=np.int32)
        ok = (tv >= 0) & (sv >= 0)
        if np.any(ok):
            is_st[tv[ok], sv[ok]] = np.nan_to_num(sub_b["isST"].to_numpy(zero_copy_only=False), nan=0).astype(bool)[ok]
            fmv[tv[ok], sv[ok]] = sub_b["float_mv_yi"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
    del pf_v; pa.default_memory_pool().release_unused()
    fmv = ffill_chunked(fmv, limit=5); osh_ff = ffill_chunked(osh_r, limit=20); del osh_r
    idx_post26 = int(np.searchsorted(dates, "2026-11-27", side="left"))
    if idx_post26 < t_len:
        today_fp = V3_DEPS / "today_20261127_features.parquet"
        tf_map = {}
        if today_fp.exists():
            tf_df = pd.read_parquet(today_fp, columns=["c6", "float_mv_yi", "is_st_live"])
            for r in tf_df.itertuples(index=False):
                tf_map[str(r.c6).zfill(6)] = (float(r.float_mv_yi or 0.0), int(r.is_st_live or 0))
        st_json_set = set()
        if ST_UNIV_JSON.exists():
            st_obj = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
            if isinstance(st_obj, dict): st_json_set = {str(k)[:6] for k in st_obj}
            elif isinstance(st_obj, list): st_json_set = {str(x)[:6] for x in st_obj}
        for ti_p in range(max(1, idx_post26), t_len):
            is_st[ti_p] = is_st[ti_p - 1]
            calc_fmv = (cl_r[ti_p] * osh_ff[ti_p]) / np.float32(1e8)
            fmv[ti_p] = np.where(np.isfinite(calc_fmv) & (calc_fmv > 0), calc_fmv, fmv[ti_p])
            if str(dates[ti_p]) == "2026-11-27" and tf_map:
                for j, c6 in enumerate(codes):
                    tp = tf_map.get(str(c6))
                    if tp:
                        if tp[0] > 0: fmv[ti_p, j] = np.float32(tp[0])
                        if tp[1]: is_st[ti_p, j] = True
            for j, c6 in enumerate(codes):
                if str(c6) in st_json_set: is_st[ti_p, j] = True
    turn_raw = np.where(ht & (osh_ff > 0) & (vol_s >= 0), (vol_s * 100.0) / np.maximum(osh_ff, 1.0), np.where(ht & (fmv > 0), (amt_y / 1e6) / np.maximum(fmv, 0.1), np.nan)).astype(np.float32)
    del osh_ff, vol_s

    # SW1 / SW2 PIT sectors
    sw_raw = pd.read_parquet(SW_PARQ)
    sw_raw["code"] = sw_raw["code"].astype(str).str.zfill(6)
    sw_raw["sd"] = sw_raw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw_raw["ed"] = sw_raw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_raw = sw_raw[sw_raw["sd"] <= eff_cut].copy()
    ic_s = sw_raw["industry_code"].astype(str).str.strip().tolist()
    s1_s, s2_s = sw_raw["sw1"].tolist(), sw_raw["sw2"].tolist()
    for ii in range(len(sw_raw)):
        if pd.isna(s1_s[ii]) or not s1_s[ii]:
            mp_s = SW2014_P4.get(ic_s[ii][:4], ("未知", "未知")); s1_s[ii] = mp_s[0]
            if pd.isna(s2_s[ii]) or not s2_s[ii]: s2_s[ii] = mp_s[1]
    sw1_names = sorted({str(x) for x in s1_s if pd.notna(x) and x} | {"未知"})
    sw2_names = sorted({str(x) for x in s2_s if pd.notna(x) and x} | {"未知"})
    sw1_id, sw2_id = {n: i for i, n in enumerate(sw1_names)}, {n: i for i, n in enumerate(sw2_names)}
    unk1, unk2 = sw1_id["未知"], sw2_id["未知"]
    c2js = defaultdict(list)
    for idx_m, cd_m in enumerate(codes): c2js[str(cd_m)].append(idx_m)
    sw1 = np.full((t_len, n_stk), unk1, dtype=np.int16)
    sw2 = np.full((t_len, n_stk), unk2, dtype=np.int16)
    for c_v, sd_v, ed_v, v1, v2 in zip(sw_raw["code"], sw_raw["sd"], sw_raw["ed"], s1_s, s2_s):
        js = c2js.get(str(c_v))
        if not js: continue
        i0, i1 = int(np.searchsorted(dates, str(sd_v), side="left")), int(np.searchsorted(dates, str(ed_v), side="right"))
        if i1 > i0:
            v1i, v2i = sw1_id.get(str(v1) if pd.notna(v1) and v1 else "未知", unk1), sw2_id.get(str(v2) if pd.notna(v2) and v2 else "未知", unk2)
            for jm in js: sw1[i0:i1, jm] = v1i; sw2[i0:i1, jm] = v2i
    del sw_raw; gc.collect()
    pre_arr = np.array([pre_dl.get(str(t), 0) for t in tickers], dtype=np.int32)
    dl_mat = pre_arr[None, :] + np.cumsum(ht.astype(np.int32), axis=0)

    up_win = np.array([float(np.mean(r1[ti, ht[ti] & np.isfinite(r1[ti])] > 0)) if np.any(ht[ti] & np.isfinite(r1[ti])) else np.nan for ti in range(t_len)], np.float64)
    amt_win = np.array([float(np.nansum(amt_y[ti, ht[ti]]) / 1e8) for ti in range(t_len)], np.float64)
    macro = load_macro_local(dates, eff_cut, up_win, amt_win)

    def _lag(k): return np.vstack([np.full((k, n_stk), np.nan, np.float32), ac_ff[:-k]])
    r5 = np.where(ht & (_lag(5) > 0), ac_ff / np.maximum(_lag(5), 1e-6) - 1.0, np.nan).astype(np.float32)
    r10 = np.where(ht & (_lag(10) > 0), ac_ff / np.maximum(_lag(10), 1e-6) - 1.0, np.nan).astype(np.float32)
    r20 = np.where(ht & (_lag(20) > 0), ac_ff / np.maximum(_lag(20), 1e-6) - 1.0, np.nan).astype(np.float32)
    r30 = np.where(ht & (_lag(30) > 0), ac_ff / np.maximum(_lag(30), 1e-6) - 1.0, np.nan).astype(np.float32)
    r40 = np.where(ht & (_lag(40) > 0), ac_ff / np.maximum(_lag(40), 1e-6) - 1.0, np.nan).astype(np.float32)
    r60 = np.where(ht & (_lag(60) > 0), ac_ff / np.maximum(_lag(60), 1e-6) - 1.0, np.nan).astype(np.float32)
    ma20 = roll_mean(ac_ff, 20, 12); ma60 = roll_mean(ac_ff, 60, 30)
    ma20_sl5 = np.full((t_len, n_stk), np.nan, np.float32); ma20_sl5[5:] = ma20[5:] - ma20[:-5]
    hi60_c = roll_max(ac_ff, 60, 20); hi60_h = roll_max(ah_u, 60, 1)
    hi120_c = roll_max(ac_ff, 120, 40); hi120_h = roll_max(ah_u, 120, 40)
    hi120_p = roll_max(ah_u, 120, 1); lo120_p = roll_min(al_u, 120, 1)
    hi180 = roll_max(ah_u, 180, 60); lo180 = roll_min(al_u, 180, 60)
    dd60_s1 = (ac_ff / np.maximum(hi60_c, 1e-6) - 1.0).astype(np.float32)
    dd60_h = (ac_ff / np.maximum(hi60_h, 1e-6) - 1.0).astype(np.float32)
    dd120_s1 = (ac_ff / np.maximum(hi120_c, 1e-6) - 1.0).astype(np.float32)
    dd120_h = (ac_ff / np.maximum(hi120_h, 1e-6) - 1.0).astype(np.float32)
    pos120 = np.where((hi120_p > lo120_p) & np.isfinite(ac_ff), (ac_ff - lo120_p) / np.maximum(hi120_p - lo120_p, 1e-6), np.nan).astype(np.float32)
    pos180 = np.where((hi180 > lo180) & np.isfinite(ac_ff), (ac_ff - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)
    brk180 = np.where((hi180 > 0) & np.isfinite(ac_ff), ac_ff / np.maximum(hi180, 1e-6), np.nan).astype(np.float32)
    del hi60_c, hi60_h, hi120_c, hi120_h, hi120_p, lo120_p, hi180, lo180

    # E2 Severe Abnormal Volatility Headroom (both low-anchor & index-deviation bench)
    al10_m = roll_min(al_u, 10, 1); al30_m = roll_min(al_u, 30, 1)
    hr10_pit = (1.0 - (ac_ff / np.maximum(al10_m, 1e-6) - 1.0)).astype(np.float32)
    hr30_pit = (2.0 - (ac_ff / np.maximum(al30_m, 1e-6) - 1.0)).astype(np.float32)
    del al10_m, al30_m
    idx_r10 = np.where(is_20cm[None, :], macro["chinext_r10"][:, None], macro["csi300_r10"][:, None])
    idx_r30 = np.where(is_20cm[None, :], macro["chinext_r30"][:, None], macro["csi300_r30"][:, None])
    hr10_bench_pit = (1.0 - (np.nan_to_num(r10, nan=0.0) - np.nan_to_num(idx_r10, nan=0.0))).astype(np.float32)
    hr30_bench_pit = (2.0 - (np.nan_to_num(r30, nan=0.0) - np.nan_to_num(idx_r30, nan=0.0))).astype(np.float32)
    del r10, r30, idx_r10, idx_r30

    mr40_s1 = roll_max(np.vstack([np.full((15, n_stk), np.nan, np.float32), r40[:-15]]), 235, 40)
    mr40_s3 = roll_max(r40, 250, 40); del r40
    amt_tr = np.where(ht & (amt_y > 0), amt_y, np.nan).astype(np.float32)
    amt_yi_tr = (amt_tr / 1e8).astype(np.float32)
    amt20_yi = roll_mean(amt_yi_tr, 20, 10); amt60_yi = roll_mean(amt_yi_tr, 60, 20)
    amt20v60 = np.where(amt60_yi > 0, amt20_yi / np.maximum(amt60_yi, 1e-6), np.nan).astype(np.float32)
    amtr20 = np.where(amt20_yi > 0, amt_yi_tr / np.maximum(amt20_yi, 1e-6), np.nan).astype(np.float32)
    amt_med_p = np.full((t_len, n_stk), np.nan, np.float32)
    for c0 in range(0, n_stk, 600):
        c1 = min(n_stk, c0 + 600)
        amt_med_p[:, c0:c1] = pd.DataFrame(amt_tr[:, c0:c1]).rolling(20, min_periods=10).median().shift(1).to_numpy(np.float32)
    amt_spk = np.where(ht & np.isfinite(amt_med_p), amt_y / np.maximum(amt_med_p, 1.0), np.nan).astype(np.float32)
    del amt_tr, amt_yi_tr, amt60_yi, amt_med_p

    # E2 shrinkage & wave geometry
    amt20_mx = roll_max(amt_y, 20, 1)
    vol_ratio_pk = np.where(ht & (amt20_mx > 0), amt_y / np.maximum(amt20_mx, 1.0), np.nan).astype(np.float32)
    del amt20_mx
    a5_m = roll_mean(amt_y, 5, 3); a15_m = roll_mean(amt_y, 15, 8)
    vol_ratio_5v20 = np.where(amt20_yi > 0, (a5_m / 1e8) / np.maximum(amt20_yi, 1e-4), np.nan).astype(np.float32)
    vol_compress_5v15 = np.where(a15_m > 0, a5_m / np.maximum(a15_m, 1.0), np.nan).astype(np.float32)
    del a5_m, a15_m
    pull_lsh_mean = roll_mean(lsh_t, 5, 2)
    amp5_m = roll_mean(amp_t, 5, 2)
    amp_ratio = np.where(ht & (amp5_m > 1e-4), amp_t / np.maximum(amp5_m, 1e-4), 1.0).astype(np.float32)
    del amp5_m, amp_t, lsh_t

    ok_r = ht & np.isfinite(r1); r1_0 = np.where(ok_r, r1, 0.0).astype(np.float32)
    def _beta_reg(r_idx, cond_ex, min_p):
        mc = ok_r & np.isfinite(r_idx[:, None]) & cond_ex
        rm = np.where(mc, r_idx[:, None], 0.0).astype(np.float32)
        cnt = roll_sum(mc.astype(np.float32), 120)
        sx, sy = roll_sum(rm, 120), roll_sum(np.where(mc, r1_0, 0.0).astype(np.float32), 120)
        sxx, sxy = roll_sum(rm * rm, 120), roll_sum(rm * r1_0, 120)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx, cxy = sxx / np.maximum(cnt, 1.0) - mx * mx, sxy / np.maximum(cnt, 1.0) - mx * my
        return np.where((cnt >= min_p) & (vx > 1e-7), cxy / np.maximum(vx, 1e-7), np.nan).astype(np.float32)
    beta_c3 = _beta_reg(macro["csi300_cc_ret"], np.ones_like(ok_r), 30)
    beta_st = _beta_reg(macro["star50_cc_ret"], macro["star50_cc_ret"][:, None] < 0.0, 8)
    del ok_r, r1_0; gc.collect()

    lim_ev = np.where(is_st, np.float32(0.05), np.where(is_20cm[None, :], np.float32(0.20), np.float32(0.10)))
    zt_ev = ht & (r1 >= (lim_ev - 0.0025))
    dt_ev = ht & (r1 <= (-lim_ev + 0.0025))
    one_zt = ht & (np.abs(ah_u - al_u) <= np.maximum(ah_u * 1e-4, 1e-4)) & (op_ret >= (lim_ev - 0.0025))
    one_dt = ht & (np.abs(ah_u - al_u) <= np.maximum(ah_u * 1e-4, 1e-4)) & (op_ret <= (-lim_ev + 0.0025))
    zt_open = ht & (op_ret >= (lim_ev - 0.0025))
    buyable_day = ht & (~one_zt) & (op_ret < (lim_ev - 0.0025))
    sellable_day = ht & (~one_dt) & (op_ret > (-lim_ev + 0.0025))
    zt_5d_stock = roll_sum(zt_ev.astype(np.float32), 5)
    zt_20d_stock = roll_sum(zt_ev.astype(np.float32), 20)
    zt_60d_stock = roll_sum(zt_ev.astype(np.float32), 60)
    zt_streak = np.zeros((t_len, n_stk), dtype=np.int16)
    for ti in range(1, t_len):
        zt_streak[ti] = np.where(zt_ev[ti], zt_streak[ti - 1] + 1, 0)
    del lim_ev

    # Market & RD035 ecology
    non_st_tr = ht & (~is_st) & (dl_mat >= 6) & np.isfinite(r1)
    mkt_ew_ret = np.array([float(np.mean(r1[ti, non_st_tr[ti]])) if non_st_tr[ti].any() else 0.0 for ti in range(t_len)], np.float32)
    mkt_ew_r5 = pd.Series(mkt_ew_ret).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    mkt_ew_r10 = pd.Series(mkt_ew_ret).rolling(10, min_periods=1).sum().to_numpy(np.float32)
    mkt_zt_tot = np.sum(zt_ev & non_st_tr, axis=1).astype(np.float32)
    mkt_dt_tot = np.sum(dt_ev & non_st_tr, axis=1).astype(np.float32)
    zt_20_cnt = np.sum(zt_ev & non_st_tr & is_20cm[None, :], axis=1).astype(np.float32)
    touch_zt = ht & non_st_tr & (np.where(ht & np.isfinite(ah_raw), ah_raw / np.maximum(np.vstack([np.full((1, n_stk), np.nan, np.float32), ac_ff[:-1]]), 1e-6) - 1.0, 0.0) >= (np.where(is_20cm[None, :], 0.195, 0.095)))
    mkt_zb_rate = np.where(np.sum(touch_zt, axis=1) > 0, (np.sum(touch_zt, axis=1) - mkt_zt_tot) / np.maximum(np.sum(touch_zt, axis=1), 1.0), 0.25).astype(np.float32)
    mkt_zb_3d = pd.Series(mkt_zb_rate).rolling(3, min_periods=1).mean().to_numpy(np.float32)
    tot_amt_v = np.sum(np.where(ht, amt_y / 1e8, 0.0), axis=1).astype(np.float32)
    mkt_amt_vs_20d = (tot_amt_v / np.maximum(pd.Series(tot_amt_v).rolling(20, min_periods=5).mean().shift(1).to_numpy(np.float32), 1.0)).astype(np.float32)
    mkt_max_streak = np.max(zt_streak, axis=1).astype(np.float32)
    mkt_b2plus_cnt = np.sum(zt_streak >= 2, axis=1).astype(np.float32)
    # RD035 duanban damian proxy (% of yesterday's ZT stocks dropping <= -4% today)
    rd35_damian = np.full(t_len, 15.0, dtype=np.float32)
    for ti in range(1, t_len):
        prev_z = zt_ev[ti - 1] & ht[ti] & np.isfinite(r1[ti])
        if prev_z.sum() >= 3:
            rd35_damian[ti] = float(np.mean(r1[ti, prev_z] <= -0.04) * 100.0)
    del touch_zt, non_st_tr, dt_ev, tot_amt_v

    px_a = np.where(ht & np.isfinite(amt_y), 0.25 * (ao + ah_u + al_u + ac_ff) * amt_y, 0.0).astype(np.float32)
    amt_n = np.where(ht & np.isfinite(amt_y), amt_y, 0.0).astype(np.float32)
    vwap_20 = roll_sum(px_a, 20) / np.maximum(roll_sum(amt_n, 20), 1.0)
    vw_raw = roll_mean((ac_ff >= vwap_20).astype(np.float32), 20)
    gene_20 = roll_sum((r1 >= 0.065).astype(np.float32), 80)
    wb_raw = np.exp(-((dd120_h + 0.42) ** 2) / (2.0 * 0.14 ** 2)) * (1.0 + 0.2 * np.minimum(gene_20, 6.0))
    e20_raw = is_20cm[None, :].astype(np.float32) * (-dd120_h)
    del px_a, amt_n, vwap_20

    gov_s1_by_j, gov_nofin = load_gov_all_local(dates, codes, is_st, eff_cut)
    comm = load_community_matrices_local(dates, codes, amt_y / 1e8, fmv, r1, bt, is_20cm, eff_cut)
    heat = load_sw2_3layer_heat_local(dates, eff_cut, sw2_names)
    us_rep = load_us_and_reports_local(dates, eff_cut, codes, sw2, sw2_names, unk2)
    gc.collect()

    k1, k2 = len(sw1_names), len(sw2_names)
    sw1_amt_sh, sw1_r1 = np.zeros((t_len, k1), np.float32), np.zeros((t_len, k1), np.float32)
    sw2_amt_sh, sw2_r1, sw2_n_liq = np.zeros((t_len, k2), np.float32), np.zeros((t_len, k2), np.float32), np.zeros((t_len, k2), np.int16)
    for ti in range(t_len):
        ok = ht[ti] & (~is_st[ti]) & (dl_mat[ti] >= 60) & np.isfinite(r1[ti])
        if not np.any(ok): continue
        amt_t = np.where(ok, np.maximum(amt_y[ti] / 1e8, 0.0), 0.0).astype(np.float64)
        tot_a = float(np.sum(amt_t)); r1_t = np.where(ok, r1[ti], 0.0).astype(np.float64)
        m1 = ok & (sw1[ti] >= 0) & (sw1[ti] != unk1)
        if np.any(m1) and tot_a > 1.0:
            sw1_amt_sh[ti] = (np.bincount(sw1[ti, m1], weights=amt_t[m1], minlength=k1) / tot_a).astype(np.float32)
            c1_v = np.bincount(sw1[ti, m1], minlength=k1)
            sw1_r1[ti] = np.where(c1_v > 0, np.bincount(sw1[ti, m1], weights=r1_t[m1], minlength=k1) / np.maximum(c1_v, 1), 0.0).astype(np.float32)
        m2 = ok & (sw2[ti] >= 0) & (sw2[ti] != unk2)
        if np.any(m2) and tot_a > 1.0:
            sw2_amt_sh[ti] = (np.bincount(sw2[ti, m2], weights=amt_t[m2], minlength=k2) / tot_a).astype(np.float32)
            c2_v = np.bincount(sw2[ti, m2], minlength=k2)
            sw2_r1[ti] = np.where(c2_v > 0, np.bincount(sw2[ti, m2], weights=r1_t[m2], minlength=k2) / np.maximum(c2_v, 1), 0.0).astype(np.float32)
            m2l = m2 & (amt20_yi[ti] >= 2.0)
            if np.any(m2l): sw2_n_liq[ti] = np.bincount(sw2[ti, m2l], minlength=k2).astype(np.int16)

    def _csw(rm, w):
        lg = np.log1p(np.clip(rm.astype(np.float64), -0.3, 0.3))
        cs = np.vstack([np.zeros((1, rm.shape[1]), np.float64), np.cumsum(lg, axis=0)])
        return np.expm1(cs[1:] - cs[np.maximum(0, np.arange(1, t_len + 1) - w)]).astype(np.float32)
    sw1_r5, sw2_r5, sw2_r20 = _csw(sw1_r1, 5), _csw(sw2_r1, 5), _csw(sw2_r1, 20)
    _sw2_idx = np.ones((t_len, k2), dtype=np.float64) * 100.0
    for _ti in range(1, t_len): _sw2_idx[_ti] = _sw2_idx[_ti - 1] * (1.0 + np.clip(sw2_r1[_ti], -0.25, 0.25))
    _sw2_df = pd.DataFrame(_sw2_idx)
    sw2_r5_s1 = (_sw2_df / _sw2_df.shift(5) - 1.0).to_numpy(np.float64)
    sw2_dd120 = (_sw2_idx / np.maximum(_sw2_df.rolling(120, min_periods=20).max().to_numpy(np.float64), 1e-6) - 1.0).astype(np.float64)
    del _sw2_idx, _sw2_df

    d20_rk, d5_rk, zt_5d, k2_aux = _compute_s2_desoe_local(ht, is_st, r1, r5, r20, amt_y, amt20_yi, amt20v60, fmv, ac_ff, ma20, zt_ev, sw2, unk2, k2)
    pool_s2 = ht & (~is_st) & (dl_mat >= 60) & (cl_r >= 1.2) & (amt20_yi >= 2.0)
    elig_s2 = pool_s2 & (~gov_nofin)
    elig_v6 = ht & (~is_st) & (~gov_nofin) & (dl_mat >= 120) & (amt20_yi >= 2.0) & (~one_zt) & (cl_r > 1.0)
    hit_w = ((r20 >= 0.25) & (ac_ff > ma60)).astype(np.float32); w_cnt = hit_w.copy()
    for kl in range(20, 121, 20): w_cnt[kl:] += hit_w[:-kl]
    wave_raw = w_cnt + np.clip(r20 / 0.25, -0.5, 0.95) * 0.4; del hit_w, w_cnt

    # Exact s5a_strict matrix across all days t
    s5a_strict = np.zeros((t_len, n_stk), dtype=bool)
    amt_sl_lag3 = roll_mean(np.where(ht & (amt_y > 0), amt_y, np.nan), 3, 2)
    amt_3d_lag1 = np.vstack([np.full((1, n_stk), np.nan, np.float32), amt_sl_lag3[:-1]])
    reig_mat = amt_y / np.maximum(amt_3d_lag1, 1.0)
    prev_ah_m = np.vstack([np.full((1, n_stk), np.nan, np.float32), ah_raw[:-1]])
    mr20_7_75 = roll_max(np.vstack([np.full((7, n_stk), np.nan, np.float32), r20[:-7]]), 68, 10)
    m20_up_m = np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60) & np.isfinite(ma20_sl5) & (ma20_sl5 > 0)
    s2d20_m = np.full((t_len, n_stk), np.nan, np.float32)
    vs2 = (sw2 >= 0) & (sw2 < k2) & (sw2 != unk2)
    tg = np.arange(t_len)[:, None].repeat(n_stk, axis=1)
    s2d20_m[vs2] = d20_rk[tg[vs2], sw2[vs2]]
    s5a_strict = (
        ht & buyable_day & (~is_st) & (~gov_nofin) & (dl_mat >= 120) & (cl_r >= 1.2) & (amt20_yi >= 2.5)
        & (np.nan_to_num(zt_5d_stock, nan=0.0) <= 2.0) & np.isfinite(dd60_h) & (dd60_h <= -0.03) & (dd60_h >= -0.16)
        & m20_up_m & (ac_ff >= ma20) & np.isfinite(prev_ah_m) & (ac_ff > prev_ah_m) & (ac_ff > ao)
        & np.isfinite(r1) & (r1 >= 0.03) & np.isfinite(reig_mat) & (reig_mat >= 1.40) & np.isfinite(s2d20_m) & (s2d20_m >= 0.65)
        & (np.nan_to_num(mr20_7_75, nan=0.0) >= 0.20)
    )
    del amt_sl_lag3, amt_3d_lag1, reig_mat, prev_ah_m, mr20_7_75, m20_up_m, s2d20_m, vs2, tg

    b_names = list(US_BASKETS.keys()); u2k = {b: i for i, b in enumerate(b_names)}
    us_idx_sw1 = np.array([u2k[SW1_US.get(nm, "US_BROAD")] for nm in sw1_names], dtype=np.int16)
    us_idx_sw2 = np.array([u2k[SW2_US[nm]] if nm in SW2_US else -1 for nm in sw2_names], dtype=np.int16)
    us_s4_sw1_cid = np.array([map_sw_to_us_chain_s4(nm, "") for nm in sw1_names], dtype=np.int8)
    us_s4_sw2_cid = np.array([map_sw_to_us_chain_s4("", nm) for nm in sw2_names], dtype=np.int8)

    return {
        "cutoff": eff_cut, "dates": dates, "tickers": tickers, "codes": codes, "bt": bt, "is_20cm": is_20cm,
        "sw1": sw1, "sw2": sw2, "sw1_names": sw1_names, "sw2_names": sw2_names, "unk1": unk1, "unk2": unk2,
        "ht": ht, "close_raw": cl_r, "adj_open": ao, "adj_high": ah_u, "ah_raw": ah_raw, "adj_low": al_u, "ac_ff": ac_ff,
        "ma20": ma20, "ma60": ma60, "ma20_sl5": ma20_sl5, "is_st": is_st, "dl": dl_mat, "fmv": fmv, "turn_raw": turn_raw,
        "amt_yi": (amt_y / 1e8).astype(np.float32), "amt20_yi": amt20_yi, "amt20v60": amt20v60, "amt_spk": amt_spk, "amtr20": amtr20,
        "vol_ratio_pk": vol_ratio_pk, "vol_ratio_5v20": vol_ratio_5v20, "vol_compress_5v15": vol_compress_5v15,
        "pull_lsh_mean": pull_lsh_mean, "amp_ratio": amp_ratio, "clv_t": clv_t, "upsh1": upsh1, "ush_s1": ush_s1,
        "r1": r1, "op_ret": op_ret, "r5": r5, "r20": r20, "r60": r60,
        "dd60_s1": dd60_s1, "dd60_h": dd60_h, "dd120_s1": dd120_s1, "dd120_h": dd120_h,
        "pos120": pos120, "pos180": pos180, "brk180": brk180, "mr40_s1": mr40_s1, "mr40_s3": mr40_s3,
        "hr10_pit": hr10_pit, "hr30_pit": hr30_pit, "hr10_bench_pit": hr10_bench_pit, "hr30_bench_pit": hr30_bench_pit,
        "gene_20": gene_20, "beta_c3": beta_c3, "beta_st": beta_st,
        "zt_ev": zt_ev, "one_zt": one_zt, "zt_open": zt_open, "buyable_day": buyable_day, "sellable_day": sellable_day,
        "zt_5d_stock": zt_5d_stock, "zt_20d_stock": zt_20d_stock, "zt_60d_stock": zt_60d_stock, "zt_streak": zt_streak,
        "gov_s1_by_j": gov_s1_by_j, "gov_nofin": gov_nofin, "macro": macro, "s5a_strict": s5a_strict,
        "mkt_ew_ret": mkt_ew_ret, "mkt_ew_r5": mkt_ew_r5, "mkt_ew_r10": mkt_ew_r10,
        "mkt_zt_tot": mkt_zt_tot, "mkt_dt_tot": mkt_dt_tot, "zt_20_cnt": zt_20_cnt,
        "mkt_zb_rate": mkt_zb_rate, "mkt_zb_3d": mkt_zb_3d, "mkt_amt_vs_20d": mkt_amt_vs_20d,
        "mkt_max_streak": mkt_max_streak, "mkt_b2plus_cnt": mkt_b2plus_cnt, "rd35_damian": rd35_damian,
        "us_idx_sw1": us_idx_sw1, "us_idx_sw2": us_idx_sw2, "us_s4_sw1_cid": us_s4_sw1_cid, "us_s4_sw2_cid": us_s4_sw2_cid,
        **us_rep, "sw1_amt_sh": sw1_amt_sh, "sw1_r5": sw1_r5, "sw2_amt_sh": sw2_amt_sh,
        "sw2_r1": sw2_r1, "sw2_r5": sw2_r5, "sw2_r5_s1": sw2_r5_s1, "sw2_dd120": sw2_dd120, "sw2_r20": sw2_r20, "sw2_n_liq": sw2_n_liq,
        "d20_rk": d20_rk, "d5_rk": d5_rk, "zt_5d": zt_5d, **k2_aux, **heat, **comm,
        "elig_s2": elig_s2, "elig_s3": elig_s2,
        "rk_wave": cs_rank_pct(wave_raw, pool_s2), "rk_20cm": cs_rank_pct(e20_raw, pool_s2),
        "f_intra_sw2_r20": within_group_rank_pct(r20, sw2, elig_s2, unk2),
        "f_intra_sw2_r60": within_group_rank_pct(r60, sw2, elig_s2, unk2),
        "f_vwap_s20": cs_rank_pct(vw_raw, elig_v6, np.float16),
        "d_is_20cm_el": cs_rank_pct(e20_raw, elig_v6, np.float16),
        "d_wash_bell": cs_rank_pct(wb_raw, elig_v6, np.float16),
    }


def _s1_gov_blocked_j(gov_s1_by_j: dict, t: int, j: int, win: int = 20) -> bool:
    evs = gov_s1_by_j.get(j)
    if not evs:
        return False
    for eti, _ in evs:
        if (t - win) <= eti <= t:
            return True
    return False


def _replay_kpl_and_concept_pit(env: dict[str, Any], cand_pairs_by_ti: dict[int, set[int]], end_cutoff: str) -> dict[tuple[int, int], dict[str, Any]]:
    """Single chronological causal pass over KPL plates + KPL_CONCEPT_FIRST_ADD_PIT ONLY (zero IR_REPORT_CONCEPT_MENTION_PIT)."""
    dates = env["dates"]; codes = env["codes"]; t_len = len(dates)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    i_21 = int(np.searchsorted(dates, IS_START, side="left"))

    kpl_by_d: dict[str, list[tuple[str, list[int], list[str]]]] = {}
    if KPL_JSONL.exists():
        with open(KPL_JSONL, "r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln); d = str(o.get("date", ""))[:10]
                if not d or d > end_cutoff: continue
                pls = []
                for p in o.get("plates", []):
                    pn = str(p.get("plate", "")).strip()
                    if (not pn) or (pn in NOISE_PLATES) or NOISE_RE.search(pn): continue
                    js, rs = [], []
                    for s in p.get("stocks", []):
                        if not s: continue
                        c6 = str(s[0]).zfill(6)
                        if c6 in c2j:
                            js.append(c2j[c6])
                            rs.append(str(s[2]) if len(s) > 2 else "")
                    if js: pls.append((pn, js, rs))
                if pls: kpl_by_d[d] = pls

    # Strictly KPL_CONCEPT_FIRST_ADD_PIT ONLY (zero IR_REPORT_CONCEPT_MENTION_PIT / MAINOP_PRODUCT_PIT / live_snapshot)
    con_ev = []
    if CONCEPT_PIT_PARQ.exists():
        cb = pd.read_parquet(CONCEPT_PIT_PARQ, columns=["record_type", "pit_avail_date", "code", "item_name", "total_appear_days"])
        cb = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= end_cutoff)].copy()
        cb["d"] = cb["pit_avail_date"].astype(str).str[:10]
        cb["j"] = cb["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        cb["item"] = cb["item_name"].astype(str).str.strip()
        cb = cb[(cb["j"] >= 0) & (~cb["item"].isin(NOISE_PLATES)) & (~cb["item"].str.contains(NOISE_RE, na=False))].sort_values(["d", "j"])
        for r in cb.itertuples(index=False):
            con_ev.append((r.d, int(r.j), r.item, int(r.total_appear_days or 1)))
        del cb

    # Pre-2021 warmup
    kpl_dq: dict[str, deque[tuple[int, set[int]]]] = defaultdict(deque)
    kpl_pulse: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
    pn_streak: dict[str, int] = defaultdict(int)
    pn_last_ti: dict[str, int] = defaultdict(lambda: -999)
    stk_5d: dict[int, deque[int]] = defaultdict(deque)
    stk_20d: dict[int, deque[int]] = defaultdict(deque)
    stk_hist_2y: dict[int, deque[int]] = defaultdict(deque)
    stk_pn_last20: dict[int, dict[str, int]] = defaultdict(dict)
    pit_kpl_cum: dict[str, set[int]] = defaultdict(set)
    stk_concept_hist: dict[int, list[tuple[int, str, int]]] = defaultdict(list)

    pre_d = sorted(d for d in kpl_by_d if d < str(dates[i_21]))
    for idx_p, d_p in enumerate(pre_d):
        ti_neg = idx_p - len(pre_d)
        day_js = set()
        for pn, js, _ in kpl_by_d[d_p]:
            jset = set(js)
            kpl_dq[pn].append((ti_neg, jset))
            kpl_pulse[pn].append((ti_neg, len(jset)))
            pn_streak[pn] = (pn_streak[pn] + 1) if pn_last_ti[pn] == ti_neg - 1 else 1
            pn_last_ti[pn] = ti_neg
            day_js.update(jset)
            if ti_neg >= -5:
                for jj in jset: stk_5d[jj].append(ti_neg)
            for jj in jset:
                stk_pn_last20[jj][pn] = ti_neg
        for jj in day_js:
            stk_20d[jj].append(ti_neg); stk_hist_2y[jj].append(ti_neg)

    c_ptr, n_con = 0, len(con_ev)
    d_start = str(dates[i_21])
    while c_ptr < n_con and con_ev[c_ptr][0] < d_start:
        d_c, j_c, it_c, tad = con_ev[c_ptr]
        pit_kpl_cum[it_c].add(j_c)
        stk_concept_hist[j_c].append((max(-250, -i_21), it_c, tad))
        c_ptr += 1

    ht, st_m, dl_m, a20_m = env["ht"], env["is_st"], env["dl"], env["amt20_yi"]
    ac_m, m20_m, r1_m, r5_m, r10_m = env["ac_ff"], env["ma20"], env["r1"], env["r5"], (env["ac_ff"] / np.maximum(np.vstack([np.full((10, len(codes)), np.nan, np.float32), env["ac_ff"][:-10]]), 1e-6) - 1.0)
    r20_m, zt_m, hr10_m, is20_c = env["r20"], env["zt_ev"], env["hr10_pit"], env["is_20cm"]
    s2_m, i3_m, k2, unk2 = env["sw2"], env["k_inst3_t1"], len(env["sw2_names"]), env["unk2"]
    t5_cut = env["k2_t5_cut"]

    res_map: dict[tuple[int, int], dict[str, Any]] = {}
    for ti in range(i_21, t_len):
        ds = str(dates[ti])
        while c_ptr < n_con and con_ev[c_ptr][0] <= ds:
            _, j_c, it_c, tad = con_ev[c_ptr]
            pit_kpl_cum[it_c].add(j_c); stk_concept_hist[j_c].append((ti, it_c, tad))
            c_ptr += 1

        today_pls = defaultdict(set)
        today_cnt = {}
        for pn, js, _ in kpl_by_d.get(ds, []):
            jset = set(js)
            kpl_dq[pn].append((ti, jset)); kpl_pulse[pn].append((ti, len(jset)))
            pn_streak[pn] = (pn_streak[pn] + 1) if pn_last_ti[pn] == ti - 1 else 1
            pn_last_ti[pn] = ti
            today_cnt[pn] = len(jset)
            for jj in jset:
                today_pls[jj].add(pn); stk_5d[jj].append(ti); stk_pn_last20[jj][pn] = ti
        for jj in today_pls:
            stk_20d[jj].append(ti); stk_hist_2y[jj].append(ti)

        if ti % 20 == 0:
            for pn in list(kpl_dq):
                dq = kpl_dq[pn]
                while dq and dq[0][0] <= ti - 250: dq.popleft()
                if not dq: del kpl_dq[pn]
            for pn in list(kpl_pulse):
                dq = kpl_pulse[pn]
                while dq and dq[0][0] <= ti - 20: dq.popleft()
                if not dq: del kpl_pulse[pn]

        f_js = cand_pairs_by_ti.get(ti)
        if not f_js:
            continue

        act = ht[ti] & (~st_m[ti]) & (dl_m[ti] >= 60)
        liq = act & (a20_m[ti] >= 2.0)
        s2_t = s2_m[ti].astype(np.int32)
        i3_t = np.where((s2_t >= 0) & (s2_t < k2) & (s2_t != unk2), i3_m[ti, np.clip(s2_t, 0, k2 - 1)], np.nan)
        c5, c12, c25 = float(t5_cut[ti, 0]), float(t5_cut[ti, 1]), float(t5_cut[ti, 2])

        # Compute stats ONLY for plates touching candidate stocks f_js
        cand_pns = set()
        for j in f_js:
            cand_pns.update(today_pls.get(j, ()))
            for pn_k, lti in list(stk_pn_last20.get(j, {}).items()):
                if lti <= ti - 20: del stk_pn_last20[j][pn_k]
                else: cand_pns.add(pn_k)

        pn_stats: dict[str, dict[str, Any]] = {}
        for pn in cand_pns:
            dq = kpl_dq.get(pn)
            mem_set = set()
            if dq:
                while dq and dq[0][0] <= ti - 250: dq.popleft()
                for _, s in dq: mem_set.update(s)
            if len(mem_set) < 5: continue
            m_arr = np.fromiter(mem_set, dtype=np.int32)
            m_act = m_arr[act[m_arr]]; m_liq = m_arr[liq[m_arr]]; n_liq = int(len(m_liq))
            if n_liq < 5 or n_liq > 250: continue
            a_liq = np.nan_to_num(a20_m[ti, m_liq], nan=0.0)
            top5_j = m_liq[np.argsort(-a_liq, kind="mergesort")[:min(5, n_liq)]]
            t5_r20 = float(np.nanmean(r20_m[ti, top5_j])) if np.isfinite(r20_m[ti, top5_j]).any() else np.nan
            iv = i3_t[m_liq]; ok_i = np.isfinite(iv) & (a_liq > 0)
            inst_aw = float(np.sum(iv[ok_i] * a_liq[ok_i]) / np.sum(a_liq[ok_i])) if ok_i.any() else np.nan
            pq_d = kpl_pulse.get(pn); c1 = today_cnt.get(pn, 0); c20 = 0
            if pq_d:
                while pq_d and pq_d[0][0] <= ti - 20: pq_d.popleft()
                c20 = sum(cnt for _, cnt in pq_d)
            ew_r5 = float(np.nanmean(r5_m[ti, m_act])) if (len(m_act) and np.isfinite(r5_m[ti, m_act]).any()) else 0.0
            sh20 = float(np.mean(is20_c[m_act])) if len(m_act) else 0.0
            zt_c = int(np.sum(zt_m[ti, m_act])) if len(m_act) else 0
            # Theme dragon metrics
            r10_act = r10_m[ti, m_act]
            if np.isfinite(r10_act).any():
                dr_idx = m_act[int(np.nanargmax(np.nan_to_num(r10_act, nan=-9.0)))]
                dr_r10 = float(r10_m[ti, dr_idx]) if np.isfinite(r10_m[ti, dr_idx]) else 0.0
                dr_hr10 = float(hr10_m[ti, dr_idx]) if np.isfinite(hr10_m[ti, dr_idx]) else 0.5
                dr_w2 = 1.0 if (np.isfinite(r5_m[ti, dr_idx]) and r5_m[ti, dr_idx] > 0 and dr_r10 >= 0.15) else 0.0
            else:
                dr_r10, dr_hr10, dr_w2 = 0.0, 0.5, 0.0
            pn_stats[pn] = {
                "t5_r20": t5_r20, "inst_aw": inst_aw, "n_liq": n_liq, "c1": c1, "c20": c20,
                "streak": pn_streak[pn] if pn_last_ti[pn] == ti else 0,
                "ew_r5": ew_r5, "sh20": sh20, "zt_cnt": zt_c, "dr_r10": dr_r10, "dr_hr10": dr_hr10, "dr_w2": dr_w2,
            }

        for j in f_js:
            dq5 = stk_5d.get(j)
            while dq5 and dq5[0] <= ti - 5: dq5.popleft()
            dq20 = stk_20d.get(j)
            while dq20 and dq20[0] <= ti - 20: dq20.popleft()
            dq2y = stk_hist_2y.get(j)
            while dq2y and dq2y[0] <= ti - 500: dq2y.popleft()
            old_2y = sum(1 for x in dq2y if ti - 500 <= x <= ti - 60) if dq2y else 0
            in1 = len(today_pls.get(j, ())); in5 = min(len(dq5), 5) if dq5 else 0; in20 = min(len(dq20), 20) if dq20 else 0

            # Best active KPL theme matching S3_Theme_SecIn20
            best_k = None; best_st = None; best_pn = ""
            for pn_k, lti in stk_pn_last20.get(j, {}).items():
                if lti <= ti - 20: continue
                st = pn_stats.get(pn_k)
                if st is None or not np.isfinite(st["t5_r20"]): continue
                t5v = st["t5_r20"]; ins = st["inst_aw"] if np.isfinite(st["inst_aw"]) else -1.0
                tier = 2 if (np.isfinite(c5) and t5v >= c5 and ins >= 0.0) else (1 if (np.isfinite(c12) and t5v >= c12 and ins >= 0.0) else 0)
                k = (tier, 1 if ins >= 0.0 else 0, t5v, st["c20"], pn_k)
                if best_k is None or k > best_k: best_k = k; best_st = st; best_pn = pn_k
            act_sec = -10
            if best_st is not None and np.isfinite(best_st["t5_r20"]):
                t5v, ins = best_st["t5_r20"], best_st["inst_aw"]
                pos_i = np.isfinite(ins) and ins >= 0.0
                if np.isfinite(c5) and t5v >= c5 and pos_i: act_sec = 12
                elif np.isfinite(c12) and t5v >= c12 and pos_i: act_sec = 6
                elif np.isfinite(c25) and t5v >= c25: act_sec = 0

            ch = stk_concept_hist.get(j, [])
            c_90 = len({it for t_ev, it, _ in ch if t_ev >= ti - 90})
            c_365 = len({it for t_ev, it, _ in ch if t_ev >= ti - 365})
            c_rec30 = 1 if any(t_ev >= ti - 30 for t_ev, _, _ in ch) else 0
            c_app = max([tad for _, _, tad in ch], default=0)
            res_map[(ti, j)] = {
                "d6_kpl_in1d": float(in1 > 0), "d6_kpl_in5d_cnt": float(in5), "d6_kpl_in20d_cnt": float(in20),
                "d6_kpl_act_sec": float(act_sec), "d6_kpl_act_t5_r20": float(best_st["t5_r20"]) if best_st else np.nan,
                "d6_kpl_act_inst_aw": float(best_st["inst_aw"]) if best_st else np.nan,
                "d6_kpl_theme_cnt_20d": float(best_st["c20"]) if best_st else 0.0,
                "d6_kpl_theme_zt_cnt": float(best_st["zt_cnt"]) if best_st else 0.0,
                "d6_kpl_theme_streak": float(best_st["streak"]) if best_st else 0.0,
                "d6_kpl_theme_20cm_share": float(best_st["sh20"]) if best_st else 0.0,
                "d6_kpl_theme_dragon_r10": float(best_st["dr_r10"]) if best_st else 0.0,
                "d6_kpl_theme_dragon_hr10": float(best_st["dr_hr10"]) if best_st else 0.5,
                "d6_kpl_theme_dragon_wave2": float(best_st["dr_w2"]) if best_st else 0.0,
                "d6_kpl_theme_ew_r5": float(best_st["ew_r5"]) if best_st else 0.0,
                "d6_kpl_old_dragon_2y": float(old_2y),
                "d6_kpl_first_add_90d": float(c_90), "d6_kpl_first_add_365d": float(c_365),
                "d6_kpl_recent_30d": float(c_rec30), "d6_kpl_appear_days": float(c_app),
                "d6_kpl_act_nm": best_pn,
            }
    return res_map


def extract_v33_zf_pools(env: dict[str, Any], end_cutoff: str) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    dates = env["dates"]; t_len, n_stk = env["ht"].shape
    i_21 = int(np.searchsorted(dates, IS_START, side="left"))
    k1, k2 = len(env["sw1_names"]), len(env["sw2_names"])
    unk2 = env["unk2"]
    m = env["macro"]

    s2_semi_f = np.array([nm in SW2_SEMI for nm in env["sw2_names"]], bool)
    s2_brk_f = np.array([nm in SW2_BRK for nm in env["sw2_names"]], bool)
    s2_neb_f = np.array([nm in SW2_NEB for nm in env["sw2_names"]], bool)
    s1_soe_f = np.array([nm in SW1_SOE for nm in env["sw1_names"]], bool)
    s1_re_f = np.array([nm in SW1_RE for nm in env["sw1_names"]], bool)

    s1_rows, s2_rows, s3_rows, s4_rows = [], [], [], []
    cand_pairs_by_ti: dict[int, set[int]] = defaultdict(set)

    # Precompute dsh120 vectorized helper across 120d windows? Compute per-row inside S1 loop (fast!)
    for t in range(i_21, t_len):
        ds = str(dates[t])
        ht_t = env["ht"][t]; st_t = env["is_st"][t]; dl_t = env["dl"][t]
        amt20_t = env["amt20_yi"][t].astype(np.float64); rcl_t = env["close_raw"][t].astype(np.float64)
        r1_t = env["r1"][t].astype(np.float64); r5_t = env["r5"][t].astype(np.float64)
        r20_t = env["r20"][t].astype(np.float64); r60_t = env["r60"][t].astype(np.float64)
        s1_id = env["sw1"][t].astype(np.int32); s2_id = env["sw2"][t].astype(np.int32)
        ok2_all = (s2_id >= 0) & (s2_id < k2) & (s2_id != unk2)

        # ---- S1 Policy Pool (on macro_gate_s1 open days) ----
        mg_s1 = bool(m["sched_valve"][t] != 0 and m["w1_exempt"][t] > 0)
        if mg_s1:
            elig_s1 = ht_t & (~st_t) & (dl_t >= 120) & (amt20_t >= 2.0) & (rcl_t >= 1.2) & np.isfinite(r1_t) & (r1_t >= 0.04) & (env["zt_150yi_trap_5d"][t] == 0)
            cjs1 = np.array([int(j) for j in np.flatnonzero(elig_s1) if not _s1_gov_blocked_j(env["gov_s1_by_j"], t, int(j), 20)], dtype=np.int32)
            if len(cjs1):
                p_row = m["pol_tbl"][t].astype(np.float64)
                pol_sc = p_row[0] * s2_semi_f[np.clip(s2_id, 0, k2 - 1)] + p_row[1] * s2_brk_f[np.clip(s2_id, 0, k2 - 1)] + p_row[2] * s2_neb_f[np.clip(s2_id, 0, k2 - 1)] + p_row[3] * s1_soe_f[np.clip(s1_id, 0, k1 - 1)] + p_row[4] * s1_re_f[np.clip(s1_id, 0, k1 - 1)]
                sw1_sh = env["sw1_amt_sh"][t]; sw2_sh = env["sw2_amt_sh"][t]; sw2_nl = env["sw2_n_liq"][t]
                sw1_r5 = env["sw1_r5"][t]; sw2_r5 = env["sw2_r5"][t]
                top_s1 = {int(x) for x in np.argsort(sw1_r5)[-3:] if sw1_sh[int(x)] >= 0.05}
                top_s2 = {int(x) for x in np.argsort(sw2_r5)[-10:] if sw2_sh[int(x)] >= 0.015 and sw2_nl[int(x)] >= 8}
                us_idx = np.where((s2_id >= 0) & (env["us_idx_sw2"][np.clip(s2_id, 0, k2 - 1)] >= 0), env["us_idx_sw2"][np.clip(s2_id, 0, k2 - 1)], env["us_idx_sw1"][np.clip(s1_id, 0, k1 - 1)])
                us_r20 = env["us_tbl"][t, np.clip(us_idx, 0, env["us_tbl"].shape[1] - 1)].astype(np.float64)
                us_scis = us_r20 - r20_t
                intra_r20 = np.full(n_stk, np.nan, np.float64)
                grp_map = defaultdict(list)
                for j in cjs1.tolist():
                    k2_j = int(s2_id[j])
                    if 0 <= k2_j < k2 and env["sw2_names"][k2_j] != "未知": grp_map[k2_j].append(j)
                for k2_j, j_lst in grp_map.items():
                    if len(j_lst) >= 2:
                        arr_j = np.array([r20_t[jj] for jj in j_lst], np.float64); fin_j = np.isfinite(arr_j)
                        if fin_j.sum() >= 2:
                            rk_j = rankdata(arr_j[fin_j], method="average")
                            for jj, rkv in zip(np.array(j_lst)[fin_j], (rk_j - 1.0) / max(1, int(fin_j.sum()) - 1)): intra_r20[int(jj)] = float(rkv)
                    elif len(j_lst) == 1:
                        intra_r20[j_lst[0]] = 0.5
                c3_r5_r, c3_r20_r, c3_dd120_r = float(m["c3_r5"][t]), float(m["c3_r20"][t]), float(m["c3_dd120"][t])
                c3_r20_f = c3_r20_r if np.isfinite(c3_r20_r) else 0.0; c3_r5_f = c3_r5_r if np.isfinite(c3_r5_r) else 0.0; c3_dd_f = c3_dd120_r if np.isfinite(c3_dd120_r) else 0.0
                sec_mac_dep = (np.isfinite(c3_r20_r) and c3_r20_r <= -0.025) or (np.isfinite(c3_r5_r) and c3_r5_r <= -0.020) or (np.isfinite(c3_dd120_r) and c3_dd120_r <= -0.080)
                sw2_dd_row = env["sw2_dd120"][t]; sw2_r5_row = env["sw2_r5_s1"][t]
                i3_row = env["k_inst3_t1"][t]; g20_row = env["k_gold_20d_t1"][t]; bz60_row = env["k_br_z60_t1"][t]; rp_row = env["k_ret_pct_t1"][t]
                lo120 = max(0, t - 119); ac_win120 = env["ac_ff"][lo120 : t + 1, cjs1]
                base_map, sec_stats = {}, {}
                for idx_c, j in enumerate(cjs1.tolist()):
                    u = us_scis[j]; r1_us = (22 if u >= 0.30 else (16 if u >= 0.20 else (9 if u >= 0.10 else (-14 if u >= 0.0 else -30)))) if np.isfinite(u) else 0
                    k2_j = int(s2_id[j]); il = float(i3_row[k2_j]) if 0 <= k2_j < k2 else np.nan; g20v = float(g20_row[k2_j]) if 0 <= k2_j < k2 else np.nan; bz = float(bz60_row[k2_j]) if 0 <= k2_j < k2 else np.nan
                    p180v = float(env["pos180"][t, j]); low_mid = np.isfinite(p180v) and p180v < 0.65
                    r3_in = (14 if low_mid else 7) if (np.isfinite(il) and (il >= 0.50 or (np.isfinite(g20v) and g20v >= 1))) else (6 if (np.isfinite(il) and il > 0.0) else (-8 if (np.isfinite(il) and il < -0.30) else (4 if (np.isfinite(bz) and bz >= 0.5) else 0)))
                    r4_pol = 12 if pol_sc[j] >= 4.0 else (8 if pol_sc[j] >= 2.0 else (4 if pol_sc[j] > 0.0 else 0))
                    dd60v = float(env["dd60_s1"][t, j]); dd120v = float(env["dd120_s1"][t, j])
                    r5_pos = (12 if (np.isfinite(p180v) and p180v < 0.25) else (6 if (np.isfinite(p180v) and p180v < 0.55) else 0)) + ((10 if dd60v <= -0.35 else (5 if dd60v <= -0.25 else (-6 if dd60v > -0.15 else 0))) if np.isfinite(dd60v) else 0)
                    r6_ig = (10 + (8 if (low_mid and r1_t[j] >= 0.14) else (4 if (low_mid and r1_t[j] >= 0.08) else 0))) if env["is_20cm"][j] else 0
                    bc3v, bdnv = float(env["beta_c3"][t, j]), float(env["beta_st"][t, j])
                    r7_bt = 9 if ((np.isfinite(bc3v) and bc3v >= 1.8) or (np.isfinite(bdnv) and bdnv >= 1.5)) else (5 if ((np.isfinite(bc3v) and bc3v >= 1.3) or (np.isfinite(bdnv) and bdnv >= 1.2)) else (-8 if (np.isfinite(bc3v) and bc3v < 0.9) else 0))
                    mr40v = float(env["mr40_s1"][t, j])
                    r8_sc_zf = ((8 if mr40v >= 0.80 else (4 if mr40v >= 0.50 else 0)) + (6 if (mr40v >= 0.60 and amt20_t[j] >= 8.0) else 0)) if np.isfinite(mr40v) else 0
                    r9_cap = (5 + (5 if (int(s1_id[j]) in top_s1 or k2_j in top_s2) else 0)) if (sw1_sh[s1_id[j]] >= 0.05 and sw2_sh[k2_j] >= 0.015 and sw2_nl[k2_j] >= 8) else 0
                    r10_pen = (-16 if (np.isfinite(p180v) and p180v > 0.90) else (-8 if (np.isfinite(p180v) and p180v > 0.80) else 0))
                    aspkv = float(env["amt_spk"][t, j]); xqv = float(env["xq_surge_5v60"][t, j]); rpv = float(rp_row[k2_j]) if 0 <= k2_j < k2 else np.nan; fmvv = float(env["fmv"][t, j])
                    if ((np.isfinite(p180v) and p180v >= 0.65) or (np.isfinite(dd60v) and dd60v > -0.20)) and np.isfinite(aspkv) and aspkv >= 3.5: r10_pen -= 14
                    if np.isfinite(xqv) and xqv >= 2.5: r10_pen -= 18
                    if np.isfinite(rpv) and rpv >= 0.85: r10_pen -= 10
                    if np.isfinite(fmvv) and fmvv < 25.0: r10_pen -= 12
                    base_core_zf = 50 + r3_in + r4_pol + r6_ig + r7_bt + r8_sc_zf + r9_cap + r10_pen
                    col120 = ac_win120[:, idx_c]
                    dsh120 = float(len(col120) - 1 - int(np.nanargmax(col120))) if np.isfinite(col120).any() else 60.0
                    base_map[j] = (base_core_zf, r1_us, r5_pos, dsh120, r3_in, r4_pol, r6_ig, r7_bt, r8_sc_zf, r9_cap, r10_pen, us_scis[j])
                    if 0 <= k2_j < k2 and env["sw2_names"][k2_j] != "未知" and int(sw2_nl[k2_j]) >= 3:
                        if k2_j not in sec_stats:
                            sec_stats[k2_j] = [float(sw2_dd_row[k2_j]), float(sw2_r5_row[k2_j]), il, float(round(pol_sc[j], 2)), 1]
                        else:
                            sec_stats[k2_j][3] = max(sec_stats[k2_j][3], float(round(pol_sc[j], 2))); sec_stats[k2_j][4] += 1
                sec_rows = []
                for k2_j, (sdd, sr5, sin, spol, snc) in sec_stats.items():
                    s_clr = 14 if (np.isfinite(sdd) and sdd <= -0.22) else (7 if (np.isfinite(sdd) and sdd <= -0.15) else (-10 if ((not sec_mac_dep) and np.isfinite(sdd) and sdd > -0.15) else 0))
                    s_slp = 10 if (np.isfinite(sr5) and sr5 <= -0.05) else (8 if sec_mac_dep else -4)
                    s_ins = 8 if (np.isfinite(sin) and sin >= 0.30) else (2 if (np.isfinite(sin) and sin >= 0.0) else -6)
                    s_pol = 6 if (spol >= 2.0 and snc >= 2) else (2 if spol >= 2.0 else 0)
                    csc = int(s_clr + s_slp + s_ins + s_pol)
                    sec_rows.append(((csc, -sdd if np.isfinite(sdd) else 0.0, 1 if np.isfinite(sin) else 0, sin if np.isfinite(sin) else 0.0), k2_j, csc))
                sec_rows.sort(key=lambda x: x[0], reverse=True)
                sec_map = {k2_j: (csc, rk) for rk, (_, k2_j, csc) in enumerate(sec_rows, 1)}
                for j in cjs1.tolist():
                    bc_zf, r1u, r5p, dsh120, r3i, r4p, r6i, r7b, r8z, r9c, r10p, us_sc_v = base_map[j]
                    k2_j = int(s2_id[j]); c_sec_sc, c_sec_rk = sec_map.get(k2_j, (-20, 99))
                    sw2_r5_f = float(sw2_r5_row[k2_j]) if (0 <= k2_j < k2 and np.isfinite(sw2_r5_row[k2_j])) else 0.0
                    dd120_f = float(env["dd120_s1"][t, j]) if np.isfinite(env["dd120_s1"][t, j]) else 0.0
                    r20_f = float(r20_t[j]) if np.isfinite(r20_t[j]) else 0.0
                    amtr20_f = float(env["amtr20"][t, j]) if np.isfinite(env["amtr20"][t, j]) else 1.0
                    intra_f = float(intra_r20[j]) if np.isfinite(intra_r20[j]) else 0.5
                    r5_ex_f = float(r5_t[j] - sw2_r5_row[k2_j]) if (0 <= k2_j < k2 and np.isfinite(r5_t[j]) and np.isfinite(sw2_r5_row[k2_j])) else 0.0
                    slump_s = (c3_r20_f <= -0.025) or (c3_r5_f <= -0.020) or (sw2_r5_f <= -0.050)
                    fall_k = (not slump_s) and (dd120_f <= -0.30) and (r20_f <= -0.15)
                    c_sec_g = 10 if (c_sec_rk <= 2 and c_sec_sc >= 14) else -40
                    c_stk_c = 12 if dd120_f <= -0.30 else (6 if dd120_f <= -0.18 else 0)
                    c_mac = -14 if fall_k else (10 if slump_s else (4 if c3_dd_f <= -0.08 else -6))
                    c_int = (6 if intra_f >= 0.65 else (3 if r5_ex_f > 0.0 else 0)) + (8 if (r1_t[j] >= 0.065 and amtr20_f >= 1.20) else (-6 if r1_t[j] < 0.055 else 2)) + (-8 if (dsh120 >= 75.0 and r1_t[j] < 0.065) else 0)
                    sc_zf = int(bc_zf + c_sec_g + c_stk_c + c_mac + c_int)
                    cand_pairs_by_ti[t].add(j)
                    s1_rows.append({"date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]), "sw2": env["sw2_names"][k2_j] if 0 <= k2_j < k2 else "未知",
                                    "score_zf_base": sc_zf, "s1_pol_sc": float(round(pol_sc[j], 2)), "s1_c_sec_score": int(c_sec_sc), "s1_c_sec_rank": int(c_sec_rk),
                                    "s1_c_sec_gate": int(c_sec_g), "s1_c_stk_clr": int(c_stk_c), "s1_c_macro": int(c_mac), "s1_c_intra": int(c_int),
                                    "s1_dsh120": float(dsh120), "s1_us_scis": float(us_sc_v) if np.isfinite(us_sc_v) else np.nan,
                                    "s1_r1_us_leg": int(r1u), "s1_r5_pos_leg": int(r5p), "s1_base_core_zf": int(bc_zf), "macro_gate": 1})

        # ---- S2 Rotation Pool ----
        cjs2 = np.flatnonzero(env["elig_s2"][t])
        if len(cjs2):
            s2j = s2_id[cjs2]; ok2j = ok2_all[cjs2]
            il3 = np.full(len(cjs2), np.nan); d20 = np.full(len(cjs2), np.nan); d5 = np.full(len(cjs2), np.nan); zt5 = np.full(len(cjs2), np.nan); sw2_r1_j = np.zeros(len(cjs2))
            il3[ok2j] = env["k_inst3_t1"][t, s2j[ok2j]]; d20[ok2j] = env["d20_rk"][t, s2j[ok2j]]; d5[ok2j] = env["d5_rk"][t, s2j[ok2j]]; zt5[ok2j] = env["zt_5d"][t, s2j[ok2j]]; sw2_r1_j[ok2j] = env["sw2_r1"][t, s2j[ok2j]]
            sw2_el = 0.35 * np.nan_to_num(d20, nan=0.5) + 0.35 * np.nan_to_num(d5, nan=0.5) + 0.15 * np.clip(np.nan_to_num(zt5, nan=0.0) * 10.0, 0.0, 1.0) + 0.15 * np.nan_to_num(np.where(np.isfinite(il3), np.clip((il3 + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
            rkw = env["rk_wave"][t, cjs2]; rk20 = env["rk_20cm"][t, cjs2]; brk180 = env["brk180"][t, cjs2]; a20v60 = env["amt20v60"][t, cjs2]
            r1v = r1_t[cjs2]; amtr = env["amtr20"][t, cjs2]; p180v = env["pos180"][t, cjs2]; up1 = env["upsh1"][t, cjs2]; is20j = env["is_20cm"][cjs2]
            w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
            r2_pt = np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0)) + np.where(a20v60 >= 1.55, 4, 0)
            outp = r1v - sw2_r1_j
            r3_pt = np.where(is20j & (r1v >= 0.06) & (amtr >= 1.3), 10, np.where((r1v >= 0.04) & (outp >= 0.015) & (amtr >= 1.2), 6, np.where((r1v >= 0.02) & (outp >= 0.01) & (amtr >= 1.1), 3, 0)))
            clx = np.where((p180v >= 0.70) & (amtr >= 2.2) & (up1 >= 0.35) & (r1v < 0), -12, 0)
            sc_s2_zf = (60 + w_pts + r2_pt + r3_pt + clx).astype(np.int32)
            tie_s2 = np.nan_to_num(rkw, nan=0.0) + 0.2 * np.nan_to_num(sw2_el, nan=0.5)
            g_s2 = int(bool(m["g1c"][t]) and bool(m["rebound_ok"][t]))
            if g_s2:
                keep2 = sc_s2_zf >= 71
                for k_i in np.flatnonzero(keep2).tolist():
                    j = int(cjs2[k_i]); k2_j = int(s2j[k_i])
                    cand_pairs_by_ti[t].add(j)
                    s2_rows.append({"date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]), "sw2": env["sw2_names"][k2_j] if ok2j[k_i] else "未知",
                                    "score_zf_base": int(sc_s2_zf[k_i]), "s2_w_pts": int(w_pts[k_i]), "s2_r2_pt": int(r2_pt[k_i]), "s2_r3_pt": int(r3_pt[k_i]),
                                    "s2_clx": int(clx[k_i]), "s2_sw2_el": float(sw2_el[k_i]), "s2_tie_orig": float(tie_s2[k_i]), "macro_gate": g_s2})

        # ---- S3 Main-Trend Pool ----
        cjs3 = cjs2  # elig_s3 == elig_s2
        if len(cjs3):
            s3j = s2_id[cjs3]; ok3j = ok2_all[cjs3]
            rlv = np.zeros(len(cjs3)); il3_s = np.full(len(cjs3), np.nan); t5_rk = np.full(len(cjs3), 999, np.int16)
            rlv[ok3j] = env["k_ret_pct"][t, s3j[ok3j]]; il3_s[ok3j] = env["k_inst3_t1"][t, s3j[ok3j]]; t5_rk[ok3j] = env["k2_t5_rk20"][t, s3j[ok3j]]
            p18 = env["pos180"][t, cjs3]; bk18 = env["brk180"][t, cjs3]; fin18 = np.isfinite(bk18) & np.isfinite(p18)
            r1_pt = np.zeros(len(cjs3), np.int32)
            r1_pt[fin18 & (p18 < 0.45)] = 4; r1_pt[fin18 & (p18 >= 0.55) & (p18 <= 0.88)] = 7; r1_pt[fin18 & (bk18 >= 0.88) & (p18 <= 0.92)] = 10
            r1_pt[fin18 & (p18 > 0.92) & (rlv >= 0.70)] -= 10
            i20 = env["f_intra_sw2_r20"][t, cjs3]; i60 = env["f_intra_sw2_r60"][t, cjs3]; fi20 = np.isfinite(i20)
            r2_noamt = np.where(fi20 & (i20 >= 0.85), 8, np.where(fi20 & (i20 >= 0.65), 5, np.where(fi20 & (i20 < 0.45), -4, 0))) + np.where(np.isfinite(i60) & (i60 >= 0.75), 4, 0)
            acv, m20v, m60v, slv = env["ac_ff"][t, cjs3], env["ma20"][t, cjs3], env["ma60"][t, cjs3], env["ma20_sl5"][t, cjs3]
            vwv = np.nan_to_num(env["f_vwap_s20"][t, cjs3].astype(np.float64), nan=0.0)
            ab20 = np.isfinite(m20v) & (acv > m20v); bull = ab20 & np.isfinite(m60v) & np.isfinite(slv) & (m60v < m20v) & (slv > 0)
            r3_trim = np.where(bull, 5, np.where(~ab20, -14, 0)) + np.where(vwv >= 0.76, 3, 0)
            r4_str = np.where(np.isfinite(il3_s), np.where(il3_s >= 0.50, 12, np.where(il3_s > 0.0, 6, -12)), -6)
            e20v = np.nan_to_num(env["d_is_20cm_el"][t, cjs3].astype(np.float64), nan=0.0); wbv = np.nan_to_num(env["d_wash_bell"][t, cjs3].astype(np.float64), nan=0.0)
            r8_pt = np.where(env["is_20cm"][cjs3], 4, 0) + np.where(e20v >= 0.83, 8, 0) + np.where(wbv >= 0.78, 4, 0)
            il_pos = np.isfinite(il3_s) & (il3_s >= 0.0)
            sec_o = np.where((t5_rk <= 5) & il_pos, 12, np.where((t5_rk <= 12) & il_pos, 6, np.where(t5_rk <= 25, 0, -10)))
            sc_s3_zf = (50 + r1_pt + r2_noamt + r3_trim + r4_str + r8_pt + sec_o).astype(np.int32)
            g_s3 = int(bool(m["g1b"][t]))
            if g_s3:
                keep3 = sc_s3_zf >= 78
                for k_i in np.flatnonzero(keep3).tolist():
                    j = int(cjs3[k_i]); k2_j = int(s3j[k_i])
                    cand_pairs_by_ti[t].add(j)
                    s3_rows.append({"date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]), "sw2": env["sw2_names"][k2_j] if ok3j[k_i] else "未知",
                                    "score_zf_base": int(sc_s3_zf[k_i]), "s3_r1_pt": int(r1_pt[k_i]), "s3_r2_noamt": int(r2_noamt[k_i]),
                                    "s3_r3_trim": int(r3_trim[k_i]), "s3_r4_str": int(r4_str[k_i]), "s3_r8_pt": int(r8_pt[k_i]),
                                    "s3_sec_sw2": int(sec_o[k_i]), "s3_t5_rk": int(t5_rk[k_i]), "macro_gate": g_s3})

        # ---- S4 US-Mapping Pool (wide + strict flag) ----
        cid_t = np.where(ok2_all & (env["us_s4_sw2_cid"][np.clip(s2_id, 0, k2 - 1)] >= 0), env["us_s4_sw2_cid"][np.clip(s2_id, 0, k2 - 1)],
                         np.where((s1_id >= 0) & (s1_id < k1), env["us_s4_sw1_cid"][np.clip(s1_id, 0, k1 - 1)], -1))
        has_us = cid_t >= 0; clip_c = np.clip(cid_t, 0, 6)
        us_r20 = np.where(has_us, env["us_s4_r20"][t, clip_c], np.nan); us_r60 = np.where(has_us, env["us_s4_r60"][t, clip_c], np.nan); us_ex20 = np.where(has_us, env["us_s4_ex20"][t, clip_c], np.nan)
        sc20 = us_r20 - np.nan_to_num(r20_t, nan=0.0); sc60 = us_r60 - np.nan_to_num(r60_t, nan=0.0)
        ac_t = env["ac_ff"][t]; ao_t = env["adj_open"][t]; m20_t = env["ma20"][t]; m60_t = env["ma60"][t]; m20s_t = env["ma20_sl5"][t]
        e4_wide = (ht_t & env["buyable_day"][t] & (~st_t) & (~env["gov_nofin"][t]) & (dl_t >= 120) & (rcl_t >= 1.2) & (amt20_t >= 2.0)
                   & (np.nan_to_num(env["zt_5d_stock"][t], nan=0.0) <= 2.0) & has_us & np.isfinite(us_r20) & (us_r20 >= 0.01) & np.isfinite(us_ex20)
                   & (us_ex20 >= -0.01) & (sc20 >= 0.01) & np.isfinite(m20_t) & (ac_t >= m20_t * 0.96) & np.isfinite(r1_t) & (r1_t >= 0.005) & (ac_t > ao_t))
        g_s4 = int(not bool(m["g1c"][t]))
        for j in np.flatnonzero(e4_wide).tolist():
            k2_j = int(s2_id[j]); s20v, ux20v, ur60v, s60v = float(sc20[j]), float(us_ex20[j]), float(us_r60[j]), float(sc60[j])
            i3v = float(env["k_inst3_t1"][t, k2_j]) if ok2_all[j] else np.nan; s2dv = float(env["d20_rk"][t, k2_j]) if ok2_all[j] else np.nan
            in20v = float(env["f_intra_sw2_r20"][t, j]); r1v = float(r1_t[j]); arv = float(env["amtr20"][t, j]); a2060 = float(env["amt20v60"][t, j])
            b_sc20 = 16 if s20v >= 0.22 else (10 if s20v >= 0.12 else 4)
            b_ux20 = 8 if ux20v >= 0.06 else (4 if ux20v >= 0.02 else 0)
            b_us60 = 6 if (np.isfinite(ur60v) and ur60v >= 0.15 and np.isfinite(s60v) and s60v >= 0.10) else 0
            b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
            b_s2d = ((8 if s2dv >= 0.70 else (4 if s2dv >= 0.55 else -6)) if np.isfinite(s2dv) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
            b_ign = (10 if (env["is_20cm"][j] and r1v >= 0.05 and arv >= 1.25) else (7 if (r1v >= 0.03 and arv >= 1.20) else (3 if (r1v >= 0.015 and arv >= 1.10) else 0))) + (4 if (np.isfinite(a2060) and a2060 >= 1.20) else 0)
            b_trd = 6 if (ac_t[j] >= m20_t[j] and np.isfinite(m60_t[j]) and m20_t[j] >= m60_t[j] * 0.97 and np.isfinite(m20s_t[j]) and m20s_t[j] > 0) else (2 if ac_t[j] >= m20_t[j] else 0)
            pv = float(env["pos120"][t, j]) if np.isfinite(env["pos120"][t, j]) else 0.5
            b_pos = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
            sh5v = float(env["k2_sh_5d"][t, k2_j]) if (ok2_all[j] and np.isfinite(env["k2_sh_5d"][t, k2_j])) else 0.0
            b_clm = (-8 if sh5v >= 0.042 else 0) + (-10 if (env["xq_surge_5v60"][t, j] >= 2.5 or env["ind_rep_p95"][t, j]) else 0)
            b_br = 4 if (env["br_fc_30d"][t, j] >= 1 or env["br_cov_accel"][t, j] >= 1.5) else 0
            sc4_zf = int(50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_ign + b_trd + b_pos + b_clm + b_br)
            strict4 = int(amt20_t[j] >= 2.5 and us_r20[j] >= 0.04 and us_ex20[j] >= 0.01 and s20v >= 0.05 and ac_t[j] >= m20_t[j] * 0.99 and r1v >= 0.015)
            cand_pairs_by_ti[t].add(j)
            s4_rows.append({"date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]), "sw2": env["sw2_names"][k2_j] if ok2_all[j] else "未知",
                            "score_zf_base": sc4_zf, "s4_strict_gate": strict4, "s4_us_cid": int(cid_t[j]),
                            "s4_us_r20": float(us_r20[j]), "s4_us_r60": float(ur60v), "s4_us_ex20": float(ux20v),
                            "s4_scis20": float(s20v), "s4_scis60": float(s60v), "macro_gate": g_s4})

    kpl_map = _replay_kpl_and_concept_pit(env, cand_pairs_by_ti, end_cutoff)

    # Compact sim_hub restricted to union of candidate j's + mapping
    uniq_j = np.array(sorted({j for s in cand_pairs_by_ti.values() for j in s}), dtype=np.int32)
    j_old2sub = {int(old_j): i for i, old_j in enumerate(uniq_j)}
    lim_ev = np.where(env["is_st"][:, uniq_j], np.float32(0.05), np.where(env["is_20cm"][uniq_j][None, :], np.float32(0.20), np.float32(0.10)))
    buyable_open = env["ht"][:, uniq_j] & (~env["is_st"][:, uniq_j]) & (~env["one_zt"][:, uniq_j]) & (~env["zt_open"][:, uniq_j]) & (env["adj_open"][:, uniq_j] > 0)
    sellable_open = env["ht"][:, uniq_j] & env["sellable_day"][:, uniq_j] & (env["adj_open"][:, uniq_j] > 0)
    sellable_close = env["ht"][:, uniq_j] & (~(env["r1"][:, uniq_j] <= (-lim_ev + 0.0025)))
    sim_hub = {
        "dates": dates, "d2i": {str(d): i for i, d in enumerate(dates)},
        "tickers": env["tickers"][uniq_j], "codes": env["codes"][uniq_j], "j_old2sub": j_old2sub, "uniq_j": uniq_j,
        "sw2": env["sw2"][:, uniq_j], "sw2_names": env["sw2_names"],
        "ht": env["ht"][:, uniq_j], "adj_open": env["adj_open"][:, uniq_j], "adj_high": env["adj_high"][:, uniq_j],
        "adj_low": env["adj_low"][:, uniq_j], "ac_ff": env["ac_ff"][:, uniq_j], "r20": env["r20"][:, uniq_j],
        "is_20cm": env["is_20cm"][uniq_j], "s5a_strict": env["s5a_strict"][:, uniq_j],
        "buyable_open": buyable_open, "sellable_open": sellable_open, "sellable_close": sellable_close,
        "csi300_cc_ret": m["csi300_cc_ret"], "sched_valve": m["sched_valve"], "w1_exempt": m["w1_exempt"],
        "g1b": m["g1b"], "g1c": m["g1c"], "rebound_ok": m["rebound_ok"],
    }

    pools = {}
    for sname, rows in (("S1", s1_rows), ("S2", s2_rows), ("S3", s3_rows), ("S4", s4_rows)):
        df = pd.DataFrame(rows)
        if not df.empty:
            df["j_sub"] = df["j"].map(j_old2sub).astype(np.int32)
            # Attach KPL_map cols
            k_cols = [k for k in next(iter(kpl_map.values())).keys()] if kpl_map else []
            for kc in k_cols:
                dv = "" if kc == "d6_kpl_act_nm" else np.nan
                df[kc] = [kpl_map.get((int(ti_v), int(j_v)), {}).get(kc, dv) for ti_v, j_v in zip(df["ti"], df["j"])]
            if sname == "S3":
                df["s3_sec_dual"] = np.maximum(df["s3_sec_sw2"].to_numpy(np.int32), np.nan_to_num(df["d6_kpl_act_sec"].to_numpy(np.float64), nan=-10.0).astype(np.int32))
                df["score_theme_secin20_zf"] = df["score_zf_base"].to_numpy(np.int32) - df["s3_sec_sw2"].to_numpy(np.int32) + df["s3_sec_dual"].to_numpy(np.int32)
        pools[sname] = df
    return pools, sim_hub


def get_factor_catalog() -> list[dict[str, str]]:
    """Canonical 226-factor zero-financial PIT atlas catalog across 10 dimensions & 6 source strategies."""
    defs = [
        # D1 (24): Stock Character, Chips & Real Float Turnover [E2/E3]
        ("d1_fmv_yi", "D1_chip_real_turn", "E3", "流通市值(亿元)"),
        ("d1_log_fmv", "D1_chip_real_turn", "E3", "对数流通市值"),
        ("d1_lock10_pct", "D1_chip_real_turn", "E2", "前十大流通股东锁仓比例(%)"),
        ("d1_state_pct", "D1_chip_real_turn", "E2", "国资或国有锁仓比例(%)"),
        ("d1_free_float_ratio", "D1_chip_real_turn", "E2", "真实自由流通比率(1-lock10)"),
        ("d1_real_fmv_yi", "D1_chip_real_turn", "E3", "扣前十大锁仓真实流通市值(亿元)"),
        ("d1_turn_raw", "D1_chip_real_turn", "S2", "原始换手率(%)"),
        ("d1_real_turn", "D1_chip_real_turn", "E2", "扣锁仓真实换手率(%)"),
        ("d1_real_turn_5d", "D1_chip_real_turn", "E2", "5日真实换手率均值(%)"),
        ("d1_real_turn_20d", "D1_chip_real_turn", "E2", "20日真实换手率均值(%)"),
        ("d1_real_turn_ratio", "D1_chip_real_turn", "E2", "当日真实换手较20日比率"),
        ("d1_real_turn_ge25", "D1_chip_real_turn", "E3", "真实换手>=25%过热竭尽雷区"),
        ("d1_close_raw", "D1_chip_real_turn", "E3", "未复权收盘价(元)"),
        ("d1_px_lt15", "D1_chip_real_turn", "E3", "低价股弹性(<15元)"),
        ("d1_px_ge50", "D1_chip_real_turn", "E3", "高价股拥挤惩罚(>=50元)"),
        ("d1_is_20cm", "D1_chip_real_turn", "E3", "20cm双创结构标识"),
        ("d1_is_301", "D1_chip_real_turn", "E3", "301次新创业板标识"),
        ("d1_is_688", "D1_chip_real_turn", "E3", "688科创板标识"),
        ("d1_days_listed", "D1_chip_real_turn", "S1", "上市交易天数"),
        ("d1_amt_yi", "D1_chip_real_turn", "S2", "当日成交额(亿元)"),
        ("d1_amt20_yi", "D1_chip_real_turn", "S1", "20日均成交额(亿元)"),
        ("d1_amt20v60", "D1_chip_real_turn", "S2", "20日均额相对60日放大比"),
        ("d1_amt_spk", "D1_chip_real_turn", "S1", "成交额相对20日中位放量倍数"),
        ("d1_amtr20", "D1_chip_real_turn", "S2", "当日成交额相对20日均值比"),
        # D2 (30): Shrinkage Wave-2, Severe Abnormal Vol Headroom & Washout Geometry [E2]
        ("d2_hr10_pit", "D2_abn_room_wave", "E2", "10日+100%严重异动压线剩余空间(低点锚)"),
        ("d2_hr30_pit", "D2_abn_room_wave", "E2", "30日+200%严重异动压线剩余空间(低点锚)"),
        ("d2_hr10_bench_pit", "D2_abn_room_wave", "E2", "10日相对指数偏离异动剩余空间"),
        ("d2_hr30_bench_pit", "D2_abn_room_wave", "E2", "30日相对指数偏离异动剩余空间"),
        ("d2_hr10_min5", "D2_abn_room_wave", "E2", "近5日最低10日异动空间(压线记忆)"),
        ("d2_hr10_min10", "D2_abn_room_wave", "E2", "近10日最低10日异动空间(波峰压线度)"),
        ("d2_hr10_released", "D2_abn_room_wave", "E2", "异动空间较10日内极值释放量"),
        ("d2_abn_press_flag", "D2_abn_room_wave", "E2", "一波逼近异动线且调整释放强度"),
        ("d2_vol_ratio_pk", "D2_abn_room_wave", "E2", "买日成交额相对20日波峰缩量比"),
        ("d2_vol_ratio_5v20", "D2_abn_room_wave", "E2", "5日均量相对20日均量收缩比"),
        ("d2_vol_compress_5v15", "D2_abn_room_wave", "E2", "5日相对15日量能极致压缩比"),
        ("d2_pull_lsh_mean", "D2_abn_room_wave", "E2", "近5日调整期下影线均值(承接)"),
        ("d2_amp_ratio", "D2_abn_room_wave", "E2", "买日振幅相对5日均值唤醒比"),
        ("d2_clv_t", "D2_abn_room_wave", "E3", "当日收盘K线位置CLV"),
        ("d2_upsh1", "D2_abn_room_wave", "S2", "上影线占振幅比例"),
        ("d2_ush_s1", "D2_abn_room_wave", "S1", "上影线占昨收幅度"),
        ("d2_dist_ma20", "D2_abn_room_wave", "E2", "收盘偏离20日均线乖离率"),
        ("d2_dist_ma60", "D2_abn_room_wave", "E2", "收盘偏离60日均线乖离率"),
        ("d2_ma20_sl5", "D2_abn_room_wave", "S3", "20日均线5日斜率"),
        ("d2_vwap_s20", "D2_abn_room_wave", "S3", "20日均线上方VWAP胜率截面分位"),
        ("d2_dd60_s1", "D2_abn_room_wave", "S1", "60日收盘高点回撤"),
        ("d2_dd60_h", "D2_abn_room_wave", "S3", "60日最高价回撤"),
        ("d2_dd120_s1", "D2_abn_room_wave", "S1", "120日收盘高点回撤"),
        ("d2_dd120_h", "D2_abn_room_wave", "S3", "120日最高价回撤"),
        ("d2_pos120", "D2_abn_room_wave", "S4", "120日价格分位"),
        ("d2_pos180", "D2_abn_room_wave", "S1", "180日价格分位"),
        ("d2_brk180", "D2_abn_room_wave", "S2", "相对180日高点突破比"),
        ("d2_dsh120", "D2_abn_room_wave", "S1", "距120日最高收盘天数"),
        ("d2_wash_bell", "D2_abn_room_wave", "S3", "120日钟形回踩洗盘系数"),
        ("d2_gene_20", "D2_abn_room_wave", "S3", "近80日单日涨幅>=6.5%次数"),
        # D3 (22): Micro Tape, Limit-Up Seal Quality & Momentum Elasticity [E3/S2]
        ("d3_zt_cnt_5d", "D3_micro_zt_mom", "E2", "近5日涨停天数"),
        ("d3_zt_cnt_20d", "D3_micro_zt_mom", "E2", "近20日涨停天数"),
        ("d3_zt_cnt_60d", "D3_micro_zt_mom", "E2", "近60日涨停天数"),
        ("d3_zt_streak", "D3_micro_zt_mom", "E2", "当日连续涨停板数"),
        ("d3_pk_open_cnt_20d", "D3_micro_zt_mom", "E2", "近20日涨停炸板开板换手总次数"),
        ("d3_open_board_1d", "D3_micro_zt_mom", "E3", "当日涨停开板次数"),
        ("d3_first_seal_min", "D3_micro_zt_mom", "E3", "首次封板距09:30分钟数"),
        ("d3_early_seal_935", "D3_micro_zt_mom", "E3", "09:35前早封板标志"),
        ("d3_early_seal_1000", "D3_micro_zt_mom", "E3", "10:00前早封板标志"),
        ("d3_seal_amt_yi", "D3_micro_zt_mom", "E3", "收盘封单金额(亿元)"),
        ("d3_seal_amt_ratio", "D3_micro_zt_mom", "E3", "封单金额占成交额比"),
        ("d3_board_count", "D3_micro_zt_mom", "E3", "微盘口记录连板高度"),
        ("d3_r1", "D3_micro_zt_mom", "S1", "当日涨跌幅"),
        ("d3_op_ret", "D3_micro_zt_mom", "E3", "当日开盘跳空幅度"),
        ("d3_r1_intraday", "D3_micro_zt_mom", "E3", "当日日内阳线涨幅(C/O-1)"),
        ("d3_r5", "D3_micro_zt_mom", "S1", "5日涨跌幅"),
        ("d3_r20", "D3_micro_zt_mom", "S1", "20日涨跌幅"),
        ("d3_r60", "D3_micro_zt_mom", "S4", "60日涨跌幅"),
        ("d3_mr40_s1", "D3_micro_zt_mom", "S1", "滞后15日后过去235日最大40日涨幅"),
        ("d3_mr40_s3", "D3_micro_zt_mom", "S3", "过去250日最大40日涨幅"),
        ("d3_ret_per_turn_x_clv", "D3_micro_zt_mom", "E3", "单位真实换手涨幅效率*CLV"),
        ("d3_rk_wave", "D3_micro_zt_mom", "S2", "波段阶梯加速全市场分位"),
        # D4 (24): Dragon-Tiger List (LHB), Top Youzi, Inst Net Buy & Lhasa [E3/E2]
        ("d4_lhb_flag_1d", "D4_lhb_youzi_inst", "E3", "当日登龙虎榜标志"),
        ("d4_lhb_days_5d", "D4_lhb_youzi_inst", "E3", "近5日登龙虎榜天数"),
        ("d4_lhb_days_20d", "D4_lhb_youzi_inst", "E2", "近20日登龙虎榜天数"),
        ("d4_lhb_net_yi_1d", "D4_lhb_youzi_inst", "E3", "当日龙虎榜净买入(亿元)"),
        ("d4_lhb_net_yi_5d", "D4_lhb_youzi_inst", "E3", "近5日龙虎榜净买入(亿元)"),
        ("d4_lhb_buy_ratio_1d", "D4_lhb_youzi_inst", "E3", "龙虎榜前五买占比总成交额"),
        ("d4_lhb_top_yz_cnt_1d", "D4_lhb_youzi_inst", "E3", "顶级游资席位当日买入个数"),
        ("d4_lhb_top_yz_net_5d", "D4_lhb_youzi_inst", "E3", "近5日顶级游资净买额(亿元)"),
        ("d4_lhb_day_surf_5d", "D4_lhb_youzi_inst", "E3", "近5日一日游席位出现次数"),
        ("d4_lhb_oneday_surf_trap", "D4_lhb_youzi_inst", "E3", "一日游叠高拉萨接盘陷阱标志"),
        ("d4_lhb_quant_net_1d", "D4_lhb_youzi_inst", "E2", "当日量化席位净买额(亿元)"),
        ("d4_lhb_quant_sell_flag", "D4_lhb_youzi_inst", "E2", "近5日量化席位净卖出排雷"),
        ("d4_lhb_org_buy_cnt_1d", "D4_lhb_youzi_inst", "E3", "当日机构专用买入席位数"),
        ("d4_lhb_org_net_yi_1d", "D4_lhb_youzi_inst", "E3", "当日机构专用净买(亿元)"),
        ("d4_lhb_org_net_yi_5d", "D4_lhb_youzi_inst", "E3", "近5日机构专用净买(亿元)"),
        ("d4_lhb_org_sell_2kw_t1", "D4_lhb_youzi_inst", "E2", "T-1机构已出清卖出>=2000万标志"),
        ("d4_lhb_lhasa_ratio_1d", "D4_lhb_youzi_inst", "E3", "当日拉萨天团买入占比"),
        ("d4_lhb_lhasa_max_5d", "D4_lhb_youzi_inst", "E2", "近5日拉萨席位最高占比"),
        ("d4_lhb_lhasa_max_10d", "D4_lhb_youzi_inst", "E2", "近10日拉萨席位最高占比"),
        ("d4_ths_all_inflow_yi", "D4_lhb_youzi_inst", "E3", "同花顺龙虎榜全口径净流入(亿元)"),
        ("d4_ths_cap_inflow_yi", "D4_lhb_youzi_inst", "E3", "同花顺知名游资净流入(亿元)"),
        ("d4_ths_org_inflow_yi", "D4_lhb_youzi_inst", "E3", "同花顺机构席位净流入(亿元)"),
        ("d4_ths_n_icons_5d", "D4_lhb_youzi_inst", "E3", "近5日同花顺游资席位标签总数"),
        ("d4_lhb_inst_minus_lhasa", "D4_lhb_youzi_inst", "E3", "机构游资净买扣拉萨散户净比"),
        # D5 (26): SW1/SW2 Sector Leadership, Drawdown & 3-Layer Inst Heat [S1/S3/S2]
        ("d5_sw2_r1", "D5_sw_sector_heat", "S2", "申万二级当日等权涨跌幅"),
        ("d5_sw2_r5", "D5_sw_sector_heat", "S1", "申万二级5日指数涨跌幅"),
        ("d5_sw2_r20", "D5_sw_sector_heat", "S3", "申万二级20日涨跌幅"),
        ("d5_sw2_dd120", "D5_sw_sector_heat", "S1", "申万二级120日高点回撤"),
        ("d5_sw2_amt_sh", "D5_sw_sector_heat", "S1", "申万二级全市场成交占比"),
        ("d5_sw2_n_liq", "D5_sw_sector_heat", "S1", "申万二级流动性达标股票数"),
        ("d5_sw2_d20_rk", "D5_sw_sector_heat", "S2", "申万二级20日DeSOE强度分位"),
        ("d5_sw2_d5_rk", "D5_sw_sector_heat", "S2", "申万二级5日DeSOE强度分位"),
        ("d5_sw2_zt5d_dens", "D5_sw_sector_heat", "S2", "申万二级5日涨停密度"),
        ("d5_sw2_t5_rk20", "D5_sw_sector_heat", "S3", "申万二级Top5流动股20日涨幅排名"),
        ("d5_c_sec_score", "D5_sw_sector_heat", "S1", "S1两阶段申万二级板块打分"),
        ("d5_c_sec_rank", "D5_sw_sector_heat", "S1", "S1两阶段申万二级板块排名"),
        ("d5_c_sec_gate_pass", "D5_sw_sector_heat", "S1", "S1两阶段板块前2且>=14门控"),
        ("d5_intra_sw2_r20", "D5_sw_sector_heat", "S3", "申万二级内20日涨幅分位"),
        ("d5_intra_sw2_r60", "D5_sw_sector_heat", "S3", "申万二级内60日涨幅分位"),
        ("d5_r1_ex_sw2", "D5_sw_sector_heat", "S2", "个股当日相对申万二级超额"),
        ("d5_r5_ex_sw2", "D5_sw_sector_heat", "S1", "个股5日相对申万二级超额"),
        ("d5_k_inst3_t1", "D5_sw_sector_heat", "S1", "申万二级三层机构先导-散户滞后T-1"),
        ("d5_k_gold_20d_t1", "D5_sw_sector_heat", "S1", "近20日早期机构黄金坑标志"),
        ("d5_k_br_z60_t1", "D5_sw_sector_heat", "S1", "申万二级研报占比60日Z"),
        ("d5_k_ret_pct_t1", "D5_sw_sector_heat", "S3", "申万二级散户滞后拥挤分位T-1"),
        ("d5_k_ml_z120", "D5_sw_sector_heat", "S3", "申万二级20日主线热度120日Z"),
        ("d5_k_strk_t1", "D5_sw_sector_heat", "S3", "申万二级前三热度连榜天数T-1"),
        ("d5_k_flash_z20_t1", "D5_sw_sector_heat", "E2", "申万二级快讯20日截面Z热度"),
        ("d5_sw1_r5", "D5_sw_sector_heat", "S1", "申万一级5日涨跌幅"),
        ("d5_sw2_bottom_inflect", "D5_sw_sector_heat", "S2", "申万二级底部深跌拐点加速标志"),
        # D6 (24): Local PIT KPL Theme Pulse & Concept Purity (NO IR_REPORT) [S3/E3/S1]
        ("d6_kpl_in1d", "D6_kpl_theme_pit", "E3", "当日入选本地KPL题材板块标志"),
        ("d6_kpl_in5d_cnt", "D6_kpl_theme_pit", "E3", "近5日入选KPL题材天数"),
        ("d6_kpl_in20d_cnt", "D6_kpl_theme_pit", "S3", "近20日入选KPL题材天数"),
        ("d6_kpl_act_sec", "D6_kpl_theme_pit", "S3", "KPL20日脉冲活跃题材板块Sec_G5得分"),
        ("d6_kpl_act_t5_r20", "D6_kpl_theme_pit", "S3", "所属KPL题材Top5流动股20日均涨"),
        ("d6_kpl_act_inst_aw", "D6_kpl_theme_pit", "S3", "所属KPL题材成交额加权机构先导分"),
        ("d6_kpl_theme_cnt_20d", "D6_kpl_theme_pit", "S3", "所属KPL题材20日脉冲总席次"),
        ("d6_kpl_theme_zt_cnt", "D6_kpl_theme_pit", "E3", "所属KPL题材当日涨停家数"),
        ("d6_kpl_theme_streak", "D6_kpl_theme_pit", "E3", "所属KPL题材连续上榜天数"),
        ("d6_kpl_theme_20cm_share", "D6_kpl_theme_pit", "E3", "所属KPL题材20cm个股密度"),
        ("d6_kpl_theme_dragon_r10", "D6_kpl_theme_pit", "E3", "所属KPL题材龙一10日涨幅"),
        ("d6_kpl_theme_dragon_hr10", "D6_kpl_theme_pit", "E2", "所属KPL题材龙一10日异动剩余空间"),
        ("d6_kpl_theme_dragon_wave2", "D6_kpl_theme_pit", "E2", "所属KPL题材龙一二波共振标志"),
        ("d6_kpl_theme_ew_r5", "D6_kpl_theme_pit", "S3", "所属KPL题材5日等权涨幅"),
        ("d6_kpl_lag_vs_th5", "D6_kpl_theme_pit", "E3", "个股相对所属KPL题材5日补涨差"),
        ("d6_kpl_lag_vs_dr10", "D6_kpl_theme_pit", "E3", "个股相对KPL龙一10日补涨空间"),
        ("d6_kpl_old_dragon_2y", "D6_kpl_theme_pit", "E2", "过去60至500日KPL历史真妖记忆频次"),
        ("d6_kpl_first_add_90d", "D6_kpl_theme_pit", "E3", "近90日KPL_CONCEPT_FIRST_ADD新增概念数"),
        ("d6_kpl_first_add_365d", "D6_kpl_theme_pit", "E3", "近365日KPL首次新增纯正概念数"),
        ("d6_kpl_recent_30d", "D6_kpl_theme_pit", "E3", "近30日KPL刚新增正宗概念标志"),
        ("d6_kpl_appear_days", "D6_kpl_theme_pit", "E3", "KPL概念历史累计确认天数"),
        ("d6_kpl_purity_ratio", "D6_kpl_theme_pit", "S4", "KPL概念纯正度(少杂多专)"),
        ("d6_s3_sec_dual", "D6_kpl_theme_pit", "S3", "SW2与KPL20日脉冲双轨最大值"),
        ("d6_kpl_20d_pulse_flag", "D6_kpl_theme_pit", "S3", "KPL20日强脉冲正机构确认标志"),
        # D7 (24): US Chain Mapping, Macro Waterpool, Policy & ETFs [S4/S1]
        ("d7_us_s4_cid", "D7_us_macro_etf", "S4", "美股产业链映射ID(0..6)"),
        ("d7_us_s4_r20", "D7_us_macro_etf", "S4", "对应美股产业链20日涨幅"),
        ("d7_us_s4_r60", "D7_us_macro_etf", "S4", "对应美股产业链60日涨幅"),
        ("d7_us_s4_ex20", "D7_us_macro_etf", "S4", "对应美股产业链20日相对SPY超额"),
        ("d7_us_s4_scissor20", "D7_us_macro_etf", "S4", "美股映射20日剪刀差(US-A股)"),
        ("d7_us_s4_scissor60", "D7_us_macro_etf", "S4", "美股映射60日剪刀差"),
        ("d7_us_basket_r20", "D7_us_macro_etf", "S1", "SW映射美股宽篮子20日涨幅"),
        ("d7_us_basket_scissor20", "D7_us_macro_etf", "S1", "SW映射美股篮子20日剪刀差"),
        ("d7_pol_sc", "D7_us_macro_etf", "S1", "个股申万对应政策催化得分"),
        ("d7_pol_semi", "D7_us_macro_etf", "S1", "AI芯片科创政策10日强度"),
        ("d7_pol_brk", "D7_us_macro_etf", "S1", "券商金融政策10日强度"),
        ("d7_pol_neb", "D7_us_macro_etf", "S1", "新能源医药政策10日强度"),
        ("d7_pol_soe", "D7_us_macro_etf", "S1", "央国企红利政策10日强度"),
        ("d7_pol_neg", "D7_us_macro_etf", "S1", "宏观微观负面政策扣分项"),
        ("d7_wp_inj", "D7_us_macro_etf", "S1", "宏观水池12月净投放强度"),
        ("d7_wp_net", "D7_us_macro_etf", "S1", "宏观净水池水位"),
        ("d7_w1_exempt", "D7_us_macro_etf", "S1", "水池豁免门控系数"),
        ("d7_c3_r5", "D7_us_macro_etf", "S1", "沪深300近5日涨跌幅"),
        ("d7_c3_dd120", "D7_us_macro_etf", "S1", "沪深300近120日回撤"),
        ("d7_beta_c3", "D7_us_macro_etf", "S1", "相对沪深300的120日Beta"),
        ("d7_beta_st", "D7_us_macro_etf", "S1", "科创50下跌市下行Beta"),
        ("d7_etf_prim_r1", "D7_us_macro_etf", "E2", "对应行业ETF当日涨跌幅"),
        ("d7_etf_prim_r5", "D7_us_macro_etf", "S4", "对应行业ETF近5日涨跌幅"),
        ("d7_etf_prim_amt_spk", "D7_us_macro_etf", "E2", "对应行业ETF放量脉冲倍数"),
        # D8 (26): Margin, Non-Fin Reg Notices, Denial-Stripped IR QA, Report Coverage & Names [E3/E2/S4]
        ("d8_rzye_yi", "D8_margin_ir_gov", "E2", "融资余额(亿元)"),
        ("d8_rzyezb_pct", "D8_margin_ir_gov", "E2", "融资余额占流通市值拥挤比例(%)"),
        ("d8_rzjme_1d_yi", "D8_margin_ir_gov", "E3", "当日融资净买入(亿元)"),
        ("d8_rzjme_5d_pct_amt", "D8_margin_ir_gov", "E3", "5日融资净买占成交额比"),
        ("d8_rzyezb_ge55", "D8_margin_ir_gov", "E2", "融资占流通市值>=5.5%拥挤排雷"),
        ("d8_reg_notice_30d_cnt", "D8_margin_ir_gov", "E3", "近30日监管函关注函问询函净风险计数"),
        ("d8_hard_notice_30d_cnt", "D8_margin_ir_gov", "E3", "近30日并购中标重大合同非财硬催化公告数"),
        ("d8_bad_notice_30d_cnt", "D8_margin_ir_gov", "E3", "近30日减持问询风险提示负面公告数"),
        ("d8_ir_qa_cnt_30d", "D8_margin_ir_gov", "E3", "近30日互动易问答条数"),
        ("d8_ir_survey_cnt_90d", "D8_margin_ir_gov", "E2", "近90日机构调研纪要次数"),
        ("d8_ir_pos_cnt_30d", "D8_margin_ir_gov", "E3", "近30日去否认后量产供货实质积极回复数"),
        ("d8_ir_denial_cnt_30d", "D8_margin_ir_gov", "E3", "近30日不涉及暂无合作否认回复数"),
        ("d8_br_fc_30d", "D8_margin_ir_gov", "S4", "近30日卖方首次覆盖研报计数(零EPS/PE)"),
        ("d8_br_cov_accel", "D8_margin_ir_gov", "S4", "卖方研报覆盖30日相对180日加速比"),
        ("d8_ind_rep_cnt_30d", "D8_margin_ir_gov", "S4", "申万二级近30日行业研报计数"),
        ("d8_ind_rep_p95", "D8_margin_ir_gov", "S4", "行业研报拥挤P95排雷"),
        ("d8_k2_sh_5d", "D8_margin_ir_gov", "S4", "申万二级近5日快讯热度占比"),
        ("d8_k2_ir_z60_t1", "D8_margin_ir_gov", "S4", "申万二级互动易60日突增Z"),
        ("d8_xq_cnt_5d", "D8_margin_ir_gov", "S1", "雪球近5日讨论数"),
        ("d8_xq_surge_5v60", "D8_margin_ir_gov", "S1", "雪球5日相对60日讨论突增倍数"),
        ("d8_gb_surge_1v60", "D8_margin_ir_gov", "S2", "股吧当日相对60日讨论突增倍数"),
        ("d8_gb_euph_5d", "D8_margin_ir_gov", "S2", "股吧5日亢奋词密度"),
        ("d8_csrc_pure_outsider", "D8_margin_ir_gov", "E2", "证监会传统边缘行业纯局外人属性"),
        ("d8_name_hard_tech", "D8_margin_ir_gov", "E3", "PIT股票简称硬科技基因"),
        ("d8_name_trad_earthy", "D8_margin_ir_gov", "E2", "PIT股票简称传统实业基因"),
        ("d8_name_soe_zhong", "D8_margin_ir_gov", "E2", "PIT股票简称中字头央国企基因"),
        # D9 (14): Market Ecology, Zhaban & Contrarian Shield [E2/E3/S2]
        ("d9_mkt_ew_ret", "D9_market_ecology", "E2", "全市场非ST当日等权涨跌幅"),
        ("d9_mkt_ew_r5", "D9_market_ecology", "E2", "全市场5日等权累计涨跌幅"),
        ("d9_mkt_ew_r10", "D9_market_ecology", "E2", "全市场10日等权累计涨跌幅"),
        ("d9_mkt_zt_tot", "D9_market_ecology", "E3", "全市场当日涨停总数"),
        ("d9_mkt_dt_tot", "D9_market_ecology", "E2", "全市场当日跌停总数"),
        ("d9_mkt_zb_rate", "D9_market_ecology", "E2", "全市场当日炸板率"),
        ("d9_mkt_zb_3d", "D9_market_ecology", "E2", "全市场近3日炸板率均值"),
        ("d9_mkt_amt_vs_20d", "D9_market_ecology", "E2", "全市场成交额相对20日均值比"),
        ("d9_mkt_max_streak", "D9_market_ecology", "E2", "全市场当日最高连板高度"),
        ("d9_mkt_b2plus_cnt", "D9_market_ecology", "E2", "全市场二板以上连板家数"),
        ("d9_mkt_zt20_cnt", "D9_market_ecology", "E3", "全市场当日20cm涨停家数"),
        ("d9_rd35_damian", "D9_market_ecology", "E2", "昨日涨停今日大面亏损率(%)"),
        ("d9_s5a_strict", "D9_market_ecology", "S1", "老龙缩量回踩放量反包死猫跳避雷标志"),
        ("d9_zt_150yi_trap_5d", "D9_market_ecology", "S1", "5日内150亿大票涨停伴雪球暴涨陷阱"),
        # D10 (12): Cross-Strategy Physical Co-Evolution Interactions [CoEv]
        ("d10_coev_s1_hr10_dry", "D10_cross_coev", "E2", "政策深洗*异动空间*(1/(1+真实换手/10))"),
        ("d10_coev_s1_kpl20_clean", "D10_cross_coev", "S3", "KPL20日脉冲板块*正机构*去拉萨陷阱"),
        ("d10_coev_s1_20cm_elastic", "D10_cross_coev", "E3", "20cm*小实流通市值*低位出清启动"),
        ("d10_coev_s2_stealth_wake", "D10_cross_coev", "E2", "暗马唤醒(振幅放大*低真实换手*远离异动*去拉萨)"),
        ("d10_coev_s2_bottom_inflect_lhb", "D10_cross_coev", "S1", "板块底部拐点加速*干净龙虎榜(非顶流拥挤)"),
        ("d10_coev_s2_calm_lock_room", "D10_cross_coev", "E2", "低20日涨停拥挤*充分异动空间*机构先导"),
        ("d10_coev_s3_wave2_washout", "D10_cross_coev", "E2", "缩量二波洗盘吸收(缩量波峰*下影承接*异动空间)"),
        ("d10_coev_s3_kpl_seal_eff", "D10_cross_coev", "E3", "KPL20日脉冲*真实换手效率*干净概念纯度"),
        ("d10_coev_s3_sec_dd_align", "D10_cross_coev", "S1", "板块回撤分层*KPL双轨强共振*低散户滞后"),
        ("d10_coev_s4_us_pure_kpl", "D10_cross_coev", "E3", "美股剪刀差*KPL近期概念纯度*机构友资净买"),
        ("d10_coev_anti_climax_exh", "D10_cross_coev", "E3", "高位放量滞涨/真实换手>=25%/监管函综合排雷"),
        ("d10_coev_eff_x_small_rfm", "D10_cross_coev", "E3", "单位换手涨幅效率*CLV/对数真实流通市值"),
    ]
    return [{"factor": f, "dim": d, "source_strategy": s, "desc": desc} for f, d, s, desc in defs]


def _build_aux_lookup(cand_codes: set[str], dates: np.ndarray, end_cutoff: str) -> dict[str, Any]:
    """Load strictly PIT (<= end_cutoff) aux data ONLY for candidate codes to keep Peak RSS << 1800 MB."""
    d2i = {str(d): i for i, d in enumerate(dates)}
    t_len = len(dates)

    # 1. Top10 Float Lockup
    top10: dict[str, list[tuple[str, float, float]]] = {}
    for jp in (TOP10_JSON, TOP10_CACHE_JSON):
        if not jp.exists(): continue
        obj = json.loads(jp.read_text(encoding="utf-8"))
        for c6, lst in obj.items():
            c6s = str(c6).zfill(6)
            if c6s not in cand_codes or not isinstance(lst, list): continue
            recs = []
            for it in lst:
                if isinstance(it, (list, tuple)) and len(it) >= 4:
                    av, lk, stp = str(it[0])[:10], float(it[2] or 0.0), float(it[3] or 0.0)
                    if av <= end_cutoff: recs.append((av, lk, stp))
                elif isinstance(it, dict):
                    av = str(it.get("pit_avail_date") or it.get("end_date") or "")[:10]
                    lk = float(it.get("top10_float_pct") or it.get("lock_pct") or 0.0)
                    stp = float(it.get("state_pct") or 0.0)
                    if av and av <= end_cutoff: recs.append((av, lk, stp))
            if recs and (c6s not in top10 or len(recs) > len(top10[c6s])):
                recs.sort(key=lambda x: x[0]); top10[c6s] = recs

    # 2. ZT Micro Tape
    zt_by_c: dict[str, dict[int, tuple[float, float, int, int]]] = defaultdict(dict)
    if ZT_TAPE_DB.exists():
        con = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
        cur = con.execute("SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count FROM zt_micro_tape WHERE trade_date <= ?", (end_cutoff,))
        while (rb := cur.fetchmany(50_000)):
            for td, sc, fst, sa, bc, obc in rb:
                c6 = str(sc or "").zfill(6)
                if c6 not in cand_codes: continue
                ti = d2i.get(str(td)[:10], -1)
                if ti < 0: continue
                f_min = 240.0
                if fst and len(str(fst)) >= 5:
                    try:
                        hh, mm = int(str(fst)[:2]), int(str(fst)[3:5])
                        f_min = max(0.0, (hh * 60 + mm) - (9 * 60 + 30) - (90.0 if hh >= 13 else 0.0))
                    except Exception:
                        f_min = 240.0
                zt_by_c[c6][ti] = (f_min, float(sa or 0.0) / 1e8, int(bc or 0), int(obc or 0))
        con.close()

    # 3. Clean LHB + THS Youzi
    lhb_by_c: dict[str, dict[int, tuple[float, float, int, float, int, float, float, int, float, float]]] = defaultdict(dict)
    if CLEAN_LHB_PARQ.exists():
        lhb = pd.read_parquet(CLEAN_LHB_PARQ, columns=["date", "stock_code", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
        lhb["c6"] = lhb["stock_code"].astype(str).str.zfill(6)
        lhb["d"] = lhb["date"].astype(str).str[:10]
        lhb = lhb[lhb["c6"].isin(cand_codes) & (lhb["d"] <= end_cutoff)].copy()
        if not lhb.empty:
            nm_s = lhb["OPERATEDEPT_NAME"].fillna("").astype(str)
            lhb["is_tyz"] = nm_s.str.contains(RE_TOP_YOUZI, regex=True)
            lhb["is_surf"] = nm_s.str.contains(RE_DAY_SURF, regex=True)
            lhb["is_qnt"] = nm_s.str.contains(RE_QUANT_HD, regex=True)
            lhb["is_lhs"] = nm_s.str.contains(RE_LHASA, regex=True)
            lhb["is_org"] = nm_s.str.contains(RE_INST, regex=True)
            lhb["buy"] = pd.to_numeric(lhb["BUY"], errors="coerce").fillna(0.0) / 1e8
            lhb["net"] = pd.to_numeric(lhb["NET"], errors="coerce").fillna(0.0) / 1e8
            lhb["ti"] = lhb["d"].map(d2i).fillna(-1).astype(np.int32)
            lhb = lhb[lhb["ti"] >= 0]
            lhb["tyz_b"] = lhb["is_tyz"].astype(int); lhb["tyz_n"] = np.where(lhb["is_tyz"], lhb["net"], 0.0)
            lhb["srf_c"] = lhb["is_surf"].astype(int); lhb["qnt_n"] = np.where(lhb["is_qnt"], lhb["net"], 0.0)
            lhb["org_b"] = np.where(lhb["is_org"] & (lhb["buy"] > 0), 1, 0); lhb["org_n"] = np.where(lhb["is_org"], lhb["net"], 0.0)
            lhb["lhs_b"] = np.where(lhb["is_lhs"], lhb["buy"], 0.0)
            grp = lhb.groupby(["c6", "ti"], sort=False)[["buy", "net", "tyz_b", "tyz_n", "srf_c", "qnt_n", "org_b", "org_n", "lhs_b"]].sum().reset_index()
            for r in grp.itertuples(index=False):
                lhb_by_c[r.c6][int(r.ti)] = (float(r.buy), float(r.net), int(r.tyz_b), float(r.tyz_n), int(r.srf_c), float(r.qnt_n), float(r.org_n), int(r.org_b), float(r.lhs_b), float(r.lhs_b) / max(float(r.buy), 1e-6))
        del lhb

    ths_by_c: dict[str, dict[int, tuple[float, float, float, int]]] = defaultdict(dict)
    if THS_YOUZI_PARQ.exists():
        th = pd.read_parquet(THS_YOUZI_PARQ, columns=["date", "stock_code", "all_inflow", "cap_inflow", "org_inflow", "n_capital_icons"])
        th["c6"] = th["stock_code"].astype(str).str.zfill(6); th["d"] = th["date"].astype(str).str[:10]
        th = th[th["c6"].isin(cand_codes) & (th["d"] <= end_cutoff)]
        for r in th.itertuples(index=False):
            ti = d2i.get(r.d, -1)
            if ti >= 0:
                ths_by_c[r.c6][ti] = (float(r.all_inflow or 0.0) / 1e8, float(r.cap_inflow or 0.0) / 1e8, float(r.org_inflow or 0.0) / 1e8, int(r.n_capital_icons or 0))
        del th

    # 4. Margin (a_margin_pit)
    mgn_by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if MARGIN_PARQ.exists():
        pf_m = pq.ParquetFile(MARGIN_PARQ)
        m_chunks = []
        c_pa = pa.array(sorted(cand_codes))
        for b in pf_m.iter_batches(batch_size=300_000, columns=["pit_avail_date", "code", "rzye", "rzjme", "rzyezb"]):
            sub = b.filter(pc.is_in(b["code"], value_set=c_pa))
            if sub.num_rows > 0:
                dfm = sub.to_pandas(); dfm["d"] = dfm["pit_avail_date"].astype(str).str[:10]
                m_chunks.append(dfm[dfm["d"] <= end_cutoff][["c6" if "c6" in dfm else "code", "d", "rzye", "rzjme", "rzyezb"]])
        del pf_m; pa.default_memory_pool().release_unused()
        if m_chunks:
            mdf = pd.concat(m_chunks, ignore_index=True).sort_values(["code", "d"]).drop_duplicates(["code", "d"], keep="last")
            for c6, grp in mdf.groupby("code", sort=False):
                mgn_by_c[str(c6).zfill(6)] = (grp["d"].to_numpy("<U10"), pd.to_numeric(grp["rzye"], errors="coerce").fillna(0.0).to_numpy(np.float64) / 1e8,
                                              pd.to_numeric(grp["rzjme"], errors="coerce").fillna(0.0).to_numpy(np.float64) / 1e8,
                                              pd.to_numeric(grp["rzyezb"], errors="coerce").fillna(0.0).to_numpy(np.float64))
            del mdf
        del m_chunks

    # 5. Reg/Hard/Bad Notices + Denial-Stripped IR QA
    not_by_c: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)  # (ti, reg, hard, bad)
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        cur = con.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) BETWEEN '2020-10-01' AND ?", (end_cutoff,))
        while (rb := cur.fetchmany(40_000)):
            for sc, pdt, ttl in rb:
                c6 = str(sc or "").zfill(6)
                if c6 not in cand_codes: continue
                t_s = str(ttl or "")
                rg = 1 if (REG_INC_RE.search(t_s) and not REG_EXC_RE.search(t_s)) else 0
                hd = 1 if HARD_NOTICE_PAT.search(t_s) else 0
                bd = 1 if BAD_NOTICE_PAT.search(t_s) else 0
                if rg or hd or bd:
                    ds = str(pdt or "")[:10]; hm = str(pdt or "")[11:19]
                    ti = int(np.searchsorted(dates, ds, side="left" if hm < "09:20:00" else "right"))
                    if ti < t_len: not_by_c[c6].append((ti, rg, hd, bd))
        con.close()
    if REG_TOX_PARQ.exists():
        rt = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["c6"] = rt["sec_code"].astype(str).str.zfill(6)
        rt = rt[rt["c6"].isin(cand_codes) & (rt["pub_datetime_cst"].astype(str).str[:10] <= end_cutoff)]
        for r in rt.itertuples(index=False):
            t_s = str(r.title or "")
            rg = 1 if (REG_INC_RE.search(t_s) and not REG_EXC_RE.search(t_s)) else 0
            hd = 1 if HARD_NOTICE_PAT.search(t_s) else 0
            bd = 1 if BAD_NOTICE_PAT.search(t_s) else 0
            if rg or hd or bd:
                ds = str(r.pub_datetime_cst or "")[:10]; hm = str(r.pub_datetime_cst or "")[11:19]
                ti = int(np.searchsorted(dates, ds, side="left" if hm < "09:20:00" else "right"))
                if ti < t_len: not_by_c[r.c6].append((ti, rg, hd, bd))
        del rt
    for c6 in not_by_c: not_by_c[c6].sort()

    ir_by_c: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)  # (ti, is_survey, is_pos, is_denial)
    if IR_QA_DB.exists():
        con = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
        cur = con.execute("SELECT sec_code, trade_date_avail, title, full_text FROM ir_qa WHERE trade_date_avail <= ?", (end_cutoff,))
        while (rb := cur.fetchmany(10_000)):
            for sc, td, ttl, txt in rb:
                c6 = str(sc or "").zfill(6)
                if c6 not in cand_codes: continue
                ti = int(np.searchsorted(dates, str(td)[:10], side="left"))
                if ti >= t_len: continue
                ts = str(ttl or "") + " " + str(txt or "")[:600]
                is_sv = 1 if ("调研" in str(ttl or "") or "投资者关系活动" in str(ttl or "")) else 0
                is_dn = 1 if IR_DENIAL_RE.search(ts) else 0
                is_ps = 1 if ((not is_dn) and IR_POS_RE.search(ts)) else 0
                ir_by_c[c6].append((ti, is_sv, is_ps, is_dn))
        con.close()
    for c6 in ir_by_c: ir_by_c[c6].sort()

    # 6. ETF PIT + CSRC PIT Names & Industry
    etf_map: dict[str, dict[str, tuple[float, float, float]]] = defaultdict(dict)  # code6 -> ds -> (r1, r5, amt_spk)
    if ETF_PARQ.exists():
        ef = pd.read_parquet(ETF_PARQ, columns=["dt", "code", "close_qfq", "volume"])
        ef["d"] = ef["dt"].astype(str).str[:10]; ef["c6"] = ef["code"].astype(str).str[:6]
        ef = ef[ef["d"] <= end_cutoff].sort_values(["c6", "d"]).drop_duplicates(["c6", "d"], keep="last")
        for c6, grp in ef.groupby("c6", sort=False):
            cl = pd.to_numeric(grp["close_qfq"], errors="coerce"); vl = pd.to_numeric(grp["volume"], errors="coerce")
            r1 = (cl / cl.shift(1) - 1.0).fillna(0.0).to_numpy(np.float64)
            r5 = (cl / cl.shift(5) - 1.0).fillna(0.0).to_numpy(np.float64)
            v20 = vl.rolling(20, min_periods=5).mean().shift(1).to_numpy(np.float64)
            spk = np.where(v20 > 0, vl.to_numpy(np.float64) / np.maximum(v20, 1.0), 1.0)
            for ds, v1, v5, sp in zip(grp["d"], r1, r5, spk): etf_map[c6][ds] = (float(v1), float(v5), float(sp))
        del ef

    csrc_by_c: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)  # c6 -> [(sd, ed, ind3, name)]
    if CSRC_PIT.exists():
        cs = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "industry", "start_date", "end_date"])
        cs["c6"] = cs["sec_code"].astype(str).str.zfill(6)
        cs = cs[cs["c6"].isin(cand_codes)].copy()
        cs["sd"] = cs["start_date"].astype(str).str[:10]; cs["ed"] = cs["end_date"].fillna("2099-12-31").astype(str).str[:10]
        cs = cs[cs["sd"] <= end_cutoff].sort_values(["c6", "sd"])
        for r in cs.itertuples(index=False):
            csrc_by_c[r.c6].append((r.sd, min(r.ed, end_cutoff), str(r.industry or "")[:3], str(r.code_name or "").strip()))
        del cs

    return {"top10": top10, "zt": zt_by_c, "lhb": lhb_by_c, "ths": ths_by_c, "mgn": mgn_by_c, "not": not_by_c, "ir": ir_by_c, "etf": etf_map, "csrc": csrc_by_c}


def enrich_candidates_226f(df: pd.DataFrame, env: dict[str, Any], end_cutoff: str, aux: dict[str, Any] | None = None) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if aux is None:
        aux = _build_aux_lookup(set(df["code"].astype(str).str.zfill(6).unique()), env["dates"], end_cutoff)

    out = df.copy().reset_index(drop=True)
    n = len(out)
    ti_a = out["ti"].to_numpy(np.int32)
    j_a = out["j"].to_numpy(np.int32)
    c6_a = out["code"].astype(str).str.zfill(6).tolist()
    ds_a = out["date"].astype(str).str[:10].tolist()
    sw2_s = out["sw2"].astype(str).tolist()
    s1_t = env["sw1"][ti_a, j_a].astype(np.int32); s2_t = env["sw2"][ti_a, j_a].astype(np.int32)
    k1, k2 = len(env["sw1_names"]), len(env["sw2_names"]); unk1, unk2 = env["unk1"], env["unk2"]
    ok1 = (s1_t >= 0) & (s1_t < k1) & (s1_t != unk1); ok2 = (s2_t >= 0) & (s2_t < k2) & (s2_t != unk2)
    s1c, s2c = np.clip(s1_t, 0, max(k1 - 1, 0)), np.clip(s2_t, 0, max(k2 - 1, 0))

    # Helper to compute trailing 5d/10d/20d averages at candidate indices using env["dates"]
    def _trail_slice_mean(mat, w):
        res = np.full(n, np.nan, np.float32)
        for i in range(n):
            ti, j = int(ti_a[i]), int(j_a[i])
            sl = mat[max(0, ti - w + 1) : ti + 1, j]
            fin = np.isfinite(sl)
            if fin.any(): res[i] = float(np.mean(sl[fin]))
        return res

    def _trail_slice_min(mat, w):
        res = np.full(n, np.nan, np.float32)
        for i in range(n):
            ti, j = int(ti_a[i]), int(j_a[i])
            sl = mat[max(0, ti - w + 1) : ti + 1, j]
            fin = np.isfinite(sl)
            if fin.any(): res[i] = float(np.min(sl[fin]))
        return res

    # D1 Top10 lockup & real turn
    top10_m = aux["top10"]
    lk_arr = np.full(n, 35.0, np.float64); st_arr = np.zeros(n, np.float64)
    for i, (c6, ds) in enumerate(zip(c6_a, ds_a)):
        lst = top10_m.get(c6)
        if not lst: continue
        av_l = [x[0] for x in lst]
        idx = bisect.bisect_right(av_l, ds) - 1
        if idx >= 0: lk_arr[i] = min(95.0, max(0.0, lst[idx][1])); st_arr[i] = lst[idx][2]
    ff_arr = np.clip(1.0 - lk_arr / 100.0, 0.08, 1.0)
    fmv = env["fmv"][ti_a, j_a].astype(np.float64)
    turn_r = env["turn_raw"][ti_a, j_a].astype(np.float64)
    t5_raw = _trail_slice_mean(env["turn_raw"], 5).astype(np.float64)
    t20_raw = _trail_slice_mean(env["turn_raw"], 20).astype(np.float64)
    real_turn = np.where(np.isfinite(turn_r), turn_r / ff_arr, np.nan)
    real_t5 = np.where(np.isfinite(t5_raw), t5_raw / ff_arr, np.nan)
    real_t20 = np.where(np.isfinite(t20_raw), t20_raw / ff_arr, np.nan)
    rcl = env["close_raw"][ti_a, j_a].astype(np.float64)
    is20 = env["is_20cm"][j_a].astype(np.float64)

    fc: dict[str, Any] = {}
    fc["d1_fmv_yi"] = fmv; fc["d1_log_fmv"] = np.log1p(np.maximum(fmv, 0.0))
    fc["d1_lock10_pct"] = lk_arr; fc["d1_state_pct"] = st_arr; fc["d1_free_float_ratio"] = ff_arr
    fc["d1_real_fmv_yi"] = fmv * ff_arr
    fc["d1_turn_raw"] = turn_r; fc["d1_real_turn"] = real_turn; fc["d1_real_turn_5d"] = real_t5; fc["d1_real_turn_20d"] = real_t20
    fc["d1_real_turn_ratio"] = np.where(np.isfinite(real_t20) & (real_t20 > 0), real_turn / np.maximum(real_t20, 1e-4), 1.0)
    fc["d1_real_turn_ge25"] = (np.nan_to_num(real_turn, nan=0.0) >= 25.0).astype(np.float32)
    fc["d1_close_raw"] = rcl; fc["d1_px_lt15"] = (rcl < 15.0).astype(np.float32); fc["d1_px_ge50"] = (rcl >= 50.0).astype(np.float32)
    fc["d1_is_20cm"] = is20
    fc["d1_is_301"] = np.array([1.0 if c.startswith("301") else 0.0 for c in c6_a], np.float32)
    fc["d1_is_688"] = np.array([1.0 if c.startswith("688") else 0.0 for c in c6_a], np.float32)
    fc["d1_days_listed"] = env["dl"][ti_a, j_a].astype(np.float32)
    fc["d1_amt_yi"] = env["amt_yi"][ti_a, j_a].astype(np.float32)
    fc["d1_amt20_yi"] = env["amt20_yi"][ti_a, j_a].astype(np.float32)
    fc["d1_amt20v60"] = env["amt20v60"][ti_a, j_a].astype(np.float32)
    fc["d1_amt_spk"] = env["amt_spk"][ti_a, j_a].astype(np.float32)
    fc["d1_amtr20"] = env["amtr20"][ti_a, j_a].astype(np.float32)

    # D2 Headroom & Shrinkage
    hr10 = env["hr10_pit"][ti_a, j_a].astype(np.float64)
    hr10_m5 = _trail_slice_min(env["hr10_pit"], 5).astype(np.float64)
    hr10_m10 = _trail_slice_min(env["hr10_pit"], 10).astype(np.float64)
    fc["d2_hr10_pit"] = hr10; fc["d2_hr30_pit"] = env["hr30_pit"][ti_a, j_a].astype(np.float32)
    fc["d2_hr10_bench_pit"] = env["hr10_bench_pit"][ti_a, j_a].astype(np.float32)
    fc["d2_hr30_bench_pit"] = env["hr30_bench_pit"][ti_a, j_a].astype(np.float32)
    fc["d2_hr10_min5"] = hr10_m5; fc["d2_hr10_min10"] = hr10_m10
    fc["d2_hr10_released"] = hr10 - hr10_m10
    fc["d2_abn_press_flag"] = np.clip((0.28 - np.nan_to_num(hr10_m10, nan=0.3)) / 0.28, 0.0, 1.0) * np.clip(hr10, 0.0, 1.0)
    fc["d2_vol_ratio_pk"] = env["vol_ratio_pk"][ti_a, j_a].astype(np.float32)
    fc["d2_vol_ratio_5v20"] = env["vol_ratio_5v20"][ti_a, j_a].astype(np.float32)
    fc["d2_vol_compress_5v15"] = env["vol_compress_5v15"][ti_a, j_a].astype(np.float32)
    fc["d2_pull_lsh_mean"] = env["pull_lsh_mean"][ti_a, j_a].astype(np.float32)
    fc["d2_amp_ratio"] = env["amp_ratio"][ti_a, j_a].astype(np.float32)
    clv = env["clv_t"][ti_a, j_a].astype(np.float64); fc["d2_clv_t"] = clv
    fc["d2_upsh1"] = env["upsh1"][ti_a, j_a].astype(np.float32); fc["d2_ush_s1"] = env["ush_s1"][ti_a, j_a].astype(np.float32)
    acv, m20v, m60v = env["ac_ff"][ti_a, j_a].astype(np.float64), env["ma20"][ti_a, j_a].astype(np.float64), env["ma60"][ti_a, j_a].astype(np.float64)
    fc["d2_dist_ma20"] = np.where(m20v > 0, acv / np.maximum(m20v, 1e-6) - 1.0, np.nan)
    fc["d2_dist_ma60"] = np.where(m60v > 0, acv / np.maximum(m60v, 1e-6) - 1.0, np.nan)
    fc["d2_ma20_sl5"] = env["ma20_sl5"][ti_a, j_a].astype(np.float32)
    fc["d2_vwap_s20"] = env["f_vwap_s20"][ti_a, j_a].astype(np.float32)
    fc["d2_dd60_s1"] = env["dd60_s1"][ti_a, j_a].astype(np.float32); fc["d2_dd60_h"] = env["dd60_h"][ti_a, j_a].astype(np.float32)
    fc["d2_dd120_s1"] = env["dd120_s1"][ti_a, j_a].astype(np.float32); fc["d2_dd120_h"] = env["dd120_h"][ti_a, j_a].astype(np.float32)
    fc["d2_pos120"] = env["pos120"][ti_a, j_a].astype(np.float32); fc["d2_pos180"] = env["pos180"][ti_a, j_a].astype(np.float32)
    fc["d2_brk180"] = env["brk180"][ti_a, j_a].astype(np.float32)
    dsh = np.full(n, 60.0, np.float32)
    for i in range(n):
        ti, j = int(ti_a[i]), int(j_a[i]); col = env["ac_ff"][max(0, ti - 119) : ti + 1, j]
        if np.isfinite(col).any(): dsh[i] = float(len(col) - 1 - int(np.nanargmax(col)))
    fc["d2_dsh120"] = dsh; fc["d2_wash_bell"] = env["d_wash_bell"][ti_a, j_a].astype(np.float32)
    fc["d2_gene_20"] = env["gene_20"][ti_a, j_a].astype(np.float32)

    # D3 ZT Micro Tape & Momentum
    zt_m = aux["zt"]
    ob1, ob20, fsm, es935, es1000, say, bdc = np.zeros(n), np.zeros(n), np.full(n, 240.0), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i, (c6, ti) in enumerate(zip(c6_a, ti_a.tolist())):
        zm = zt_m.get(c6)
        if not zm: continue
        if ti in zm:
            fm, sa, bc, obc = zm[ti]
            fsm[i] = fm; say[i] = sa; bdc[i] = bc; ob1[i] = obc
            es935[i] = 1.0 if fm <= 5.0 else 0.0; es1000[i] = 1.0 if fm <= 30.0 else 0.0
        ob20[i] = sum(v[3] for tk_i, v in zm.items() if ti - 19 <= tk_i <= ti)
    fc["d3_zt_cnt_5d"] = env["zt_5d_stock"][ti_a, j_a].astype(np.float32)
    fc["d3_zt_cnt_20d"] = env["zt_20d_stock"][ti_a, j_a].astype(np.float32)
    fc["d3_zt_cnt_60d"] = env["zt_60d_stock"][ti_a, j_a].astype(np.float32)
    fc["d3_zt_streak"] = env["zt_streak"][ti_a, j_a].astype(np.float32)
    fc["d3_pk_open_cnt_20d"] = ob20; fc["d3_open_board_1d"] = ob1
    fc["d3_first_seal_min"] = fsm; fc["d3_early_seal_935"] = es935; fc["d3_early_seal_1000"] = es1000
    fc["d3_seal_amt_yi"] = say; fc["d3_seal_amt_ratio"] = say / np.maximum(fc["d1_amt_yi"], 0.1)
    fc["d3_board_count"] = bdc
    r1 = env["r1"][ti_a, j_a].astype(np.float64); aov = env["adj_open"][ti_a, j_a].astype(np.float64)
    fc["d3_r1"] = r1; fc["d3_op_ret"] = env["op_ret"][ti_a, j_a].astype(np.float32)
    fc["d3_r1_intraday"] = np.where(aov > 0, acv / np.maximum(aov, 1e-6) - 1.0, 0.0)
    fc["d3_r5"] = env["r5"][ti_a, j_a].astype(np.float32); fc["d3_r20"] = env["r20"][ti_a, j_a].astype(np.float32); fc["d3_r60"] = env["r60"][ti_a, j_a].astype(np.float32)
    fc["d3_mr40_s1"] = env["mr40_s1"][ti_a, j_a].astype(np.float32); fc["d3_mr40_s3"] = env["mr40_s3"][ti_a, j_a].astype(np.float32)
    fc["d3_ret_per_turn_x_clv"] = (r1 / np.maximum(np.nan_to_num(real_turn, nan=1.0), 0.5)) * clv
    fc["d3_rk_wave"] = env["rk_wave"][ti_a, j_a].astype(np.float32)

    # D4 LHB & THS
    lhb_m, ths_m = aux["lhb"], aux["ths"]
    l1, l5, l20, ln1, ln5, lbr, tyc, tyn5, srf5, qn1, qs5, obc1, on1, on5, os_t1, lr1, lrm5, lrm10 = [np.zeros(n) for _ in range(18)]
    ta1, tc1, to1, tni5 = [np.zeros(n) for _ in range(4)]
    amt_y_arr = fc["d1_amt_yi"]
    for i, (c6, ti) in enumerate(zip(c6_a, ti_a.tolist())):
        lm = lhb_m.get(c6)
        if lm:
            if ti in lm:
                b, nt, tb, tn, sc, qn, orgn, orgb, lb, lrat = lm[ti]
                l1[i] = 1.0; ln1[i] = nt; lbr[i] = b / max(float(amt_y_arr[i]), 0.1)
                tyc[i] = tb; qn1[i] = qn; obc1[i] = orgb; on1[i] = orgn; lr1[i] = lrat
            w5 = [v for tk_i, v in lm.items() if ti - 4 <= tk_i <= ti]
            w10 = [v for tk_i, v in lm.items() if ti - 9 <= tk_i <= ti]
            w20 = [v for tk_i, v in lm.items() if ti - 19 <= tk_i <= ti]
            l5[i] = len(w5); l20[i] = len(w20)
            if w5:
                ln5[i] = sum(v[1] for v in w5); tyn5[i] = sum(v[3] for v in w5); srf5[i] = sum(v[4] for v in w5)
                qs5[i] = 1.0 if sum(v[5] for v in w5) <= -0.10 else 0.0
                on5[i] = sum(v[6] for v in w5); lrm5[i] = max(v[9] for v in w5)
            if w10: lrm10[i] = max(v[9] for v in w10)
            if (ti - 1) in lm and lm[ti - 1][6] <= -0.20: os_t1[i] = 1.0
        tm = ths_m.get(c6)
        if tm:
            if ti in tm: ta1[i], tc1[i], to1[i], _ = tm[ti]
            tni5[i] = sum(v[3] for tk_i, v in tm.items() if ti - 4 <= tk_i <= ti)
    fc["d4_lhb_flag_1d"] = l1; fc["d4_lhb_days_5d"] = l5; fc["d4_lhb_days_20d"] = l20
    fc["d4_lhb_net_yi_1d"] = ln1; fc["d4_lhb_net_yi_5d"] = ln5; fc["d4_lhb_buy_ratio_1d"] = lbr
    fc["d4_lhb_top_yz_cnt_1d"] = tyc; fc["d4_lhb_top_yz_net_5d"] = tyn5; fc["d4_lhb_day_surf_5d"] = srf5
    fc["d4_lhb_oneday_surf_trap"] = ((srf5 >= 1.0) & (lrm5 >= 0.20)).astype(np.float32)
    fc["d4_lhb_quant_net_1d"] = qn1; fc["d4_lhb_quant_sell_flag"] = qs5
    fc["d4_lhb_org_buy_cnt_1d"] = obc1; fc["d4_lhb_org_net_yi_1d"] = on1; fc["d4_lhb_org_net_yi_5d"] = on5
    fc["d4_lhb_org_sell_2kw_t1"] = os_t1; fc["d4_lhb_lhasa_ratio_1d"] = lr1
    fc["d4_lhb_lhasa_max_5d"] = lrm5; fc["d4_lhb_lhasa_max_10d"] = lrm10
    fc["d4_ths_all_inflow_yi"] = ta1; fc["d4_ths_cap_inflow_yi"] = tc1; fc["d4_ths_org_inflow_yi"] = to1
    fc["d4_ths_n_icons_5d"] = tni5; fc["d4_lhb_inst_minus_lhasa"] = (on5 + tyn5) - lrm5

    # D5 SW Sectors & 3-layer heat
    fc["d5_sw2_r1"] = np.where(ok2, env["sw2_r1"][ti_a, s2c], 0.0)
    fc["d5_sw2_r5"] = np.where(ok2, env["sw2_r5_s1"][ti_a, s2c], 0.0)
    fc["d5_sw2_r20"] = np.where(ok2, env["sw2_r20"][ti_a, s2c], 0.0)
    sw2dd = np.where(ok2, env["sw2_dd120"][ti_a, s2c], 0.0); fc["d5_sw2_dd120"] = sw2dd
    fc["d5_sw2_amt_sh"] = np.where(ok2, env["sw2_amt_sh"][ti_a, s2c], 0.0)
    fc["d5_sw2_n_liq"] = np.where(ok2, env["sw2_n_liq"][ti_a, s2c], 0.0)
    fc["d5_sw2_d20_rk"] = np.where(ok2, env["d20_rk"][ti_a, s2c], np.nan)
    fc["d5_sw2_d5_rk"] = np.where(ok2, env["d5_rk"][ti_a, s2c], np.nan)
    fc["d5_sw2_zt5d_dens"] = np.where(ok2, env["zt_5d"][ti_a, s2c], 0.0)
    fc["d5_sw2_t5_rk20"] = np.where(ok2, env["k2_t5_rk20"][ti_a, s2c], 999.0)
    if "s1_c_sec_score" in out.columns:
        fc["d5_c_sec_score"] = out["s1_c_sec_score"].to_numpy(np.float32)
        fc["d5_c_sec_rank"] = out["s1_c_sec_rank"].to_numpy(np.float32)
        fc["d5_c_sec_gate_pass"] = ((fc["d5_c_sec_rank"] <= 2) & (fc["d5_c_sec_score"] >= 14)).astype(np.float32)
    else:
        i3v = np.where(ok2, env["k_inst3_t1"][ti_a, s2c], np.nan)
        sec_p = np.where(sw2dd <= -0.22, 14, np.where(sw2dd <= -0.15, 7, 0)) + np.where(fc["d5_sw2_r5"] <= -0.05, 10, 0) + np.where(np.isfinite(i3v) & (i3v >= 0.3), 8, np.where(np.isfinite(i3v) & (i3v >= 0), 2, -6))
        fc["d5_c_sec_score"] = sec_p.astype(np.float32)
        rk_tmp = pd.DataFrame({"ti": ti_a, "sc": sec_p}).groupby("ti")["sc"].rank(ascending=False, method="min").to_numpy(np.float32)
        fc["d5_c_sec_rank"] = rk_tmp
        fc["d5_c_sec_gate_pass"] = ((rk_tmp <= 2) & (sec_p >= 14)).astype(np.float32)
    fc["d5_intra_sw2_r20"] = env["f_intra_sw2_r20"][ti_a, j_a].astype(np.float32)
    fc["d5_intra_sw2_r60"] = env["f_intra_sw2_r60"][ti_a, j_a].astype(np.float32)
    fc["d5_r1_ex_sw2"] = r1 - fc["d5_sw2_r1"]
    fc["d5_r5_ex_sw2"] = fc["d3_r5"] - fc["d5_sw2_r5"]
    fc["d5_k_inst3_t1"] = np.where(ok2, env["k_inst3_t1"][ti_a, s2c], np.nan)
    fc["d5_k_gold_20d_t1"] = np.where(ok2, env["k_gold_20d_t1"][ti_a, s2c], 0.0)
    fc["d5_k_br_z60_t1"] = np.where(ok2, env["k_br_z60_t1"][ti_a, s2c], np.nan)
    fc["d5_k_ret_pct_t1"] = np.where(ok2, env["k_ret_pct_t1"][ti_a, s2c], np.nan)
    fc["d5_k_ml_z120"] = np.where(ok2, env["k_ml_z120"][ti_a, s2c], np.nan)
    fc["d5_k_strk_t1"] = np.where(ok2, env["k_strk_t1"][ti_a, s2c], 0.0)
    fc["d5_k_flash_z20_t1"] = np.where(ok2, env["k_flash_z20_t1"][ti_a, s2c], 0.0)
    fc["d5_sw1_r5"] = np.where(ok1, env["sw1_r5"][ti_a, s1c], 0.0)
    fc["d5_sw2_bottom_inflect"] = ((sw2dd <= -0.12) & (fc["d5_sw2_r5"] > 0.005) & (np.nan_to_num(fc["d5_sw2_d5_rk"], nan=0.5) > np.nan_to_num(fc["d5_sw2_d20_rk"], nan=0.5))).astype(np.float32)

    # D6 KPL Derived
    fc["d6_kpl_lag_vs_th5"] = fc["d3_r5"] - np.nan_to_num(out["d6_kpl_theme_ew_r5"].to_numpy(np.float64), nan=0.0)
    fc["d6_kpl_lag_vs_dr10"] = np.nan_to_num(out["d6_kpl_theme_dragon_r10"].to_numpy(np.float64), nan=0.0) - (acv / np.maximum(env["ac_ff"][np.maximum(0, ti_a - 10), j_a], 1e-6) - 1.0)
    fa365 = out["d6_kpl_first_add_365d"].to_numpy(np.float64)
    fc["d6_kpl_purity_ratio"] = np.where(fa365 > 0, 1.0 / np.maximum(fa365, 1.0), 0.0)
    sw2_sec_pts = np.where((fc["d5_sw2_t5_rk20"] <= 5) & (np.nan_to_num(fc["d5_k_inst3_t1"], nan=-1.0) >= 0), 12.0, np.where((fc["d5_sw2_t5_rk20"] <= 12) & (np.nan_to_num(fc["d5_k_inst3_t1"], nan=-1.0) >= 0), 6.0, np.where(fc["d5_sw2_t5_rk20"] <= 25, 0.0, -10.0)))
    kpl_act_sec = out["d6_kpl_act_sec"].to_numpy(np.float64)
    fc["d6_s3_sec_dual"] = np.maximum(sw2_sec_pts, np.nan_to_num(kpl_act_sec, nan=-10.0))
    fc["d6_kpl_20d_pulse_flag"] = ((out["d6_kpl_in20d_cnt"].to_numpy(np.float64) > 0) & (np.nan_to_num(kpl_act_sec, nan=-10.0) >= 6.0)).astype(np.float32)

    # D7 US Chains, Macro, ETF
    cid_a = np.where(ok2 & (env["us_s4_sw2_cid"][s2c] >= 0), env["us_s4_sw2_cid"][s2c], np.where(ok1, env["us_s4_sw1_cid"][s1c], -1))
    has_c = cid_a >= 0; clp_c = np.clip(cid_a, 0, 6)
    us_r20 = np.where(has_c, env["us_s4_r20"][ti_a, clp_c], np.nan)
    us_r60 = np.where(has_c, env["us_s4_r60"][ti_a, clp_c], np.nan)
    us_ex20 = np.where(has_c, env["us_s4_ex20"][ti_a, clp_c], np.nan)
    fc["d7_us_s4_cid"] = cid_a.astype(np.float32); fc["d7_us_s4_r20"] = us_r20; fc["d7_us_s4_r60"] = us_r60; fc["d7_us_s4_ex20"] = us_ex20
    fc["d7_us_s4_scissor20"] = us_r20 - np.nan_to_num(fc["d3_r20"], nan=0.0)
    fc["d7_us_s4_scissor60"] = us_r60 - np.nan_to_num(fc["d3_r60"], nan=0.0)
    ub_idx = np.where(ok2 & (env["us_idx_sw2"][s2c] >= 0), env["us_idx_sw2"][s2c], env["us_idx_sw1"][s1c])
    ub_r20 = env["us_tbl"][ti_a, np.clip(ub_idx, 0, env["us_tbl"].shape[1] - 1)].astype(np.float64)
    fc["d7_us_basket_r20"] = ub_r20; fc["d7_us_basket_scissor20"] = ub_r20 - np.nan_to_num(fc["d3_r20"], nan=0.0)
    pt = env["macro"]["pol_tbl"][ti_a]
    s2_semi_f = np.array([nm in SW2_SEMI for nm in env["sw2_names"]], bool); s2_brk_f = np.array([nm in SW2_BRK for nm in env["sw2_names"]], bool)
    s2_neb_f = np.array([nm in SW2_NEB for nm in env["sw2_names"]], bool); s1_soe_f = np.array([nm in SW1_SOE for nm in env["sw1_names"]], bool); s1_re_f = np.array([nm in SW1_RE for nm in env["sw1_names"]], bool)
    fc["d7_pol_sc"] = pt[:, 0] * s2_semi_f[s2c] + pt[:, 1] * s2_brk_f[s2c] + pt[:, 2] * s2_neb_f[s2c] + pt[:, 3] * s1_soe_f[s1c] + pt[:, 4] * s1_re_f[s1c]
    fc["d7_pol_semi"] = pt[:, 0]; fc["d7_pol_brk"] = pt[:, 1]; fc["d7_pol_neb"] = pt[:, 2]; fc["d7_pol_soe"] = pt[:, 3]; fc["d7_pol_neg"] = pt[:, 5]
    fc["d7_wp_inj"] = env["macro"]["wp_inj"][ti_a]; fc["d7_wp_net"] = env["macro"]["wp_net"][ti_a]; fc["d7_w1_exempt"] = env["macro"]["w1_exempt"][ti_a]
    fc["d7_c3_r5"] = env["macro"]["c3_r5"][ti_a]; fc["d7_c3_dd120"] = env["macro"]["c3_dd120"][ti_a]
    fc["d7_beta_c3"] = env["beta_c3"][ti_a, j_a].astype(np.float32); fc["d7_beta_st"] = env["beta_st"][ti_a, j_a].astype(np.float32)
    etf_m = aux["etf"]
    er1, er5, espk = np.zeros(n), np.zeros(n), np.ones(n)
    for i, (s2n, ds) in enumerate(zip(sw2_s, ds_a)):
        ec = SW2_ETF_MAP.get(s2n, "510300")
        tp = etf_m.get(ec, {}).get(ds) or etf_m.get("510300", {}).get(ds)
        if tp: er1[i], er5[i], espk[i] = tp
    fc["d7_etf_prim_r1"] = er1; fc["d7_etf_prim_r5"] = er5; fc["d7_etf_prim_amt_spk"] = espk

    # D8 Margin, Notices, IR QA, Reports, Community, CSRC/Name
    mgn_m = aux["mgn"]
    rzy, rzz, rzm1, rzm5 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i, (c6, ds) in enumerate(zip(c6_a, ds_a)):
        mt = mgn_m.get(c6)
        if not mt: continue
        md, ry, rj, rzb = mt
        idx = int(np.searchsorted(md, ds, side="right")) - 1
        if idx >= 0:
            rzy[i] = ry[idx]; rzz[i] = rzb[idx]; rzm1[i] = rj[idx]
            lo = max(0, idx - 4); rzm5[i] = float(np.sum(rj[lo : idx + 1]))
    fc["d8_rzye_yi"] = rzy; fc["d8_rzyezb_pct"] = rzz; fc["d8_rzjme_1d_yi"] = rzm1
    fc["d8_rzjme_5d_pct_amt"] = rzm5 / np.maximum(fc["d1_amt20_yi"] * 5.0, 0.5)
    fc["d8_rzyezb_ge55"] = (rzz >= 5.5).astype(np.float32)

    not_m, ir_m, csrc_m = aux["not"], aux["ir"], aux["csrc"]
    reg30, hrd30, bad30, ir30, sv90, ips30, idn30, csrc_out, nm_ht, nm_tr, nm_soe = [np.zeros(n) for _ in range(11)]
    for i, (c6, ds, ti) in enumerate(zip(c6_a, ds_a, ti_a.tolist())):
        nl = not_m.get(c6)
        if nl:
            lo = bisect.bisect_left(nl, (ti - 29, -1, -1, -1)); hi = bisect.bisect_right(nl, (ti, 9, 9, 9))
            for _, rg, hd, bd in nl[lo:hi]: reg30[i] += rg; hrd30[i] += hd; bad30[i] += bd
        irl = ir_m.get(c6)
        if irl:
            lo9 = bisect.bisect_left(irl, (ti - 89, -1, -1, -1)); hi = bisect.bisect_right(irl, (ti, 9, 9, 9))
            lo3 = bisect.bisect_left(irl, (ti - 29, -1, -1, -1))
            for _, sv, _, _ in irl[lo9:hi]: sv90[i] += sv
            for _, _, ps, dn in irl[lo3:hi]: ir30[i] += 1.0; ips30[i] += ps; idn30[i] += dn
        cl = csrc_m.get(c6)
        if cl:
            nm_u = ""
            for sd_c, ed_c, ic3, nm_c in cl:
                if sd_c <= ds <= ed_c:
                    csrc_out[i] = 1.0 if ic3 in CSRC_PURE_OUTSIDER else 0.0
                    nm_u = nm_c; break
            if not nm_u: nm_u = cl[-1][3]
            if nm_u:
                nm_ht[i] = 1.0 if RE_NAME_HARD_TECH.search(nm_u) else 0.0
                nm_tr[i] = 1.0 if RE_NAME_TRAD.search(nm_u) else 0.0
                nm_soe[i] = 1.0 if RE_NAME_SOE.search(nm_u) else 0.0
    fc["d8_reg_notice_30d_cnt"] = reg30; fc["d8_hard_notice_30d_cnt"] = hrd30; fc["d8_bad_notice_30d_cnt"] = bad30
    fc["d8_ir_qa_cnt_30d"] = ir30; fc["d8_ir_survey_cnt_90d"] = sv90; fc["d8_ir_pos_cnt_30d"] = ips30; fc["d8_ir_denial_cnt_30d"] = idn30
    fc["d8_br_fc_30d"] = env["br_fc_30d"][ti_a, j_a].astype(np.float32)
    fc["d8_br_cov_accel"] = env["br_cov_accel"][ti_a, j_a].astype(np.float32)
    fc["d8_ind_rep_cnt_30d"] = env["ind_rep_cnt_30d"][ti_a, j_a].astype(np.float32)
    fc["d8_ind_rep_p95"] = env["ind_rep_p95"][ti_a, j_a].astype(np.float32)
    fc["d8_k2_sh_5d"] = np.where(ok2, env["k2_sh_5d"][ti_a, s2c], 0.0)
    fc["d8_k2_ir_z60_t1"] = np.where(ok2, env["k_ir_z60_t1"][ti_a, s2c], 0.0)
    fc["d8_xq_cnt_5d"] = env["xq_cnt_5d"][ti_a, j_a].astype(np.float32)
    fc["d8_xq_surge_5v60"] = env["xq_surge_5v60"][ti_a, j_a].astype(np.float32)
    fc["d8_gb_surge_1v60"] = env["gb_surge_1v60"][ti_a, j_a].astype(np.float32)
    fc["d8_gb_euph_5d"] = env["gb_euph_ratio_5d"][ti_a, j_a].astype(np.float32)
    fc["d8_csrc_pure_outsider"] = csrc_out; fc["d8_name_hard_tech"] = nm_ht; fc["d8_name_trad_earthy"] = nm_tr; fc["d8_name_soe_zhong"] = nm_soe

    # D9 Market Ecology
    fc["d9_mkt_ew_ret"] = env["mkt_ew_ret"][ti_a].astype(np.float32)
    fc["d9_mkt_ew_r5"] = env["mkt_ew_r5"][ti_a].astype(np.float32)
    fc["d9_mkt_ew_r10"] = env["mkt_ew_r10"][ti_a].astype(np.float32)
    fc["d9_mkt_zt_tot"] = env["mkt_zt_tot"][ti_a].astype(np.float32)
    fc["d9_mkt_dt_tot"] = env["mkt_dt_tot"][ti_a].astype(np.float32)
    fc["d9_mkt_zb_rate"] = env["mkt_zb_rate"][ti_a].astype(np.float32)
    fc["d9_mkt_zb_3d"] = env["mkt_zb_3d"][ti_a].astype(np.float32)
    fc["d9_mkt_amt_vs_20d"] = env["mkt_amt_vs_20d"][ti_a].astype(np.float32)
    fc["d9_mkt_max_streak"] = env["mkt_max_streak"][ti_a].astype(np.float32)
    fc["d9_mkt_b2plus_cnt"] = env["mkt_b2plus_cnt"][ti_a].astype(np.float32)
    fc["d9_mkt_zt20_cnt"] = env["zt_20_cnt"][ti_a].astype(np.float32)
    fc["d9_rd35_damian"] = env["rd35_damian"][ti_a].astype(np.float32)
    fc["d9_s5a_strict"] = env["s5a_strict"][ti_a, j_a].astype(np.float32)
    fc["d9_zt_150yi_trap_5d"] = env["zt_150yi_trap_5d"][ti_a, j_a].astype(np.float32)

    # D10 Cross-Strategy Co-Evolution Interactions
    rt_s = np.nan_to_num(fc["d1_real_turn"], nan=10.0)
    no_lh = np.clip(1.0 - fc["d4_lhb_lhasa_max_10d"], 0.0, 1.0)
    fc["d10_coev_s1_hr10_dry"] = np.clip(-fc["d2_dd120_s1"], 0.0, 0.5) * np.clip(fc["d2_hr10_pit"], 0.0, 1.0) / (1.0 + rt_s / 10.0)
    fc["d10_coev_s1_kpl20_clean"] = fc["d6_kpl_20d_pulse_flag"] * np.clip(np.nan_to_num(fc["d5_k_inst3_t1"], nan=0.0) + 0.5, 0.0, 1.5) * no_lh
    fc["d10_coev_s1_20cm_elastic"] = fc["d1_is_20cm"] * (1.0 / (1.0 + fc["d1_real_fmv_yi"] / 40.0)) * np.clip(-fc["d2_dd120_s1"], 0.0, 0.5)
    fc["d10_coev_s2_stealth_wake"] = np.clip(fc["d2_amp_ratio"], 0.5, 2.0) * (1.0 / (1.0 + rt_s / 10.0)) * np.clip(fc["d2_hr10_pit"], 0.0, 1.0) * no_lh
    fc["d10_coev_s2_bottom_inflect_lhb"] = fc["d5_sw2_bottom_inflect"] * (1.0 + np.clip(fc["d4_lhb_org_net_yi_5d"] + fc["d4_ths_cap_inflow_yi"], -0.5, 1.0)) * no_lh
    fc["d10_coev_s2_calm_lock_room"] = (1.0 / (1.0 + fc["d3_zt_cnt_20d"])) * np.clip(fc["d2_hr10_pit"], 0.0, 1.0) * np.clip(np.nan_to_num(fc["d5_k_inst3_t1"], nan=0.0) + 0.5, 0.0, 1.5)
    fc["d10_coev_s3_wave2_washout"] = np.clip(1.0 - np.abs(np.nan_to_num(fc["d2_vol_ratio_pk"], nan=0.5) - 0.30), 0.0, 1.0) * np.clip(fc["d2_pull_lsh_mean"], 0.0, 0.6) * np.clip(fc["d2_hr10_pit"], 0.0, 1.0)
    fc["d10_coev_s3_kpl_seal_eff"] = np.clip(out["d6_kpl_in20d_cnt"].to_numpy(np.float64) / 5.0, 0.0, 1.0) * np.clip(fc["d3_ret_per_turn_x_clv"] * 20.0, 0.0, 2.0) * (1.0 / (1.0 + fa365 / 4.0))
    fc["d10_coev_s3_sec_dd_align"] = np.clip(-fc["d5_sw2_dd120"], 0.0, 0.4) * np.clip(fc["d6_s3_sec_dual"] / 12.0, -0.5, 1.0) * (1.0 - np.nan_to_num(fc["d5_k_ret_pct_t1"], nan=0.5))
    fc["d10_coev_s4_us_pure_kpl"] = np.clip(np.nan_to_num(fc["d7_us_s4_scissor20"], nan=0.0), -0.2, 0.6) * (1.0 + 0.3 * out["d6_kpl_recent_30d"].to_numpy(np.float64)) * (1.0 + np.clip(fc["d4_lhb_inst_minus_lhasa"], -0.5, 1.0))
    fc["d10_coev_anti_climax_exh"] = ((fc["d1_real_turn_ge25"] > 0) | (fc["d4_lhb_oneday_surf_trap"] > 0) | (fc["d8_reg_notice_30d_cnt"] >= 1) | ((fc["d2_pos180"] >= 0.70) & (fc["d1_amtr20"] >= 2.2) & (fc["d3_r1"] < 0))).astype(np.float32)
    fc["d10_coev_eff_x_small_rfm"] = np.clip(fc["d3_ret_per_turn_x_clv"] * 50.0, -2.0, 4.0) / np.maximum(np.log1p(fc["d1_real_fmv_yi"]), 1.0)

    df_fc = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in fc.items()}, index=out.index)
    out = pd.concat([out, df_fc], axis=1)
    for col in [c for c in out.columns if c.startswith("d6_") and c != "d6_kpl_act_nm"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    audit_zero_fin_df(out, "enrich_candidates_226f")
    return out


def attach_forward_open_returns(df: pd.DataFrame, sim_hub: dict[str, Any], hold_days: int, rt_bps: float = 30.0) -> pd.DataFrame:
    """Attach strictly causal next-open -> H-day-open forward returns (zero slot conflict) for factor IC & 6-bin monotonicity."""
    out = df.copy()
    c_buy = rt_bps / 20000.0 - 0.00025
    c_sell = rt_bps / 20000.0 + 0.00025
    T = len(sim_hub["dates"])
    bo = sim_hub["buyable_open"]; so = sim_hub["sellable_open"]; ht = sim_hub["ht"]
    ao = sim_hub["adj_open"]; ac = sim_hub["ac_ff"]; r20 = sim_hub["r20"]
    n = len(out)
    fwd_ret = np.full(n, np.nan, dtype=np.float64)
    buyable = np.zeros(n, dtype=bool)
    ti_a = out["ti"].to_numpy(np.int32); js_a = out["j_sub"].to_numpy(np.int32)
    for i in range(n):
        ts, m = int(ti_a[i]), int(js_a[i])
        t_ent = ts + 1
        if t_ent >= T or not bo[t_ent, m]: continue
        px_e = float(ao[t_ent, m]); prev_c = float(ac[ts, m])
        if not (np.isfinite(px_e) and px_e > 0 and np.isfinite(prev_c) and prev_c > 0): continue
        gap = px_e / prev_c - 1.0
        r20_v = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
        if gap > 0.08 or (r20_v > 0 and gap > 0.05): continue
        buyable[i] = True
        ex_t = min(T - 1, t_ent + hold_days)
        while ex_t < T - 1 and not so[ex_t, m]: ex_t += 1
        px_x = float(ao[ex_t, m]) if (so[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0) else float(ac[ex_t, m])
        if np.isfinite(px_x) and px_x > 0:
            fwd_ret[i] = ((1.0 - c_sell) * px_x) / ((1.0 + c_buy) * px_e) - 1.0
    out["fwd_buyable"] = buyable
    out["fwd_ret"] = fwd_ret
    return out


def simulate_single_slot(
    cand_df: pd.DataFrame,
    sim_hub: dict[str, Any],
    score_col: str,
    thr: float,
    hold_days: int,
    rt_bps: float = 30.0,
    mode: str = "B",
    tie_col: str | None = None,
    apply_s5a: bool = True,
    s1_cooldown: int = 0,
    s1_upgrade: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    max_exit_date: str | None = None,
    exclude_924: bool = False,
    extra_filter: np.ndarray | None = None,
    dyn_exit_fn: Callable | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    dates = sim_hub["dates"]; d2i = sim_hub["d2i"]; T = len(dates)
    c_buy = rt_bps / 20000.0 - 0.00025; c_sell = rt_bps / 20000.0 + 0.00025
    t_lo = int(np.searchsorted(dates, start_date or IS_START, side="left"))
    t_hi = int(np.searchsorted(dates, end_date or str(dates[-1]), side="right")) - 1
    t_ex_cap = min(T - 1, int(np.searchsorted(dates, max_exit_date, side="right")) - 1) if max_exit_date else (T - 1)

    m_mask = (cand_df["macro_gate"].to_numpy(int) == 1) & (cand_df[score_col].to_numpy(float) >= thr)
    if extra_filter is not None: m_mask &= extra_filter
    sub = cand_df[m_mask].copy()
    by_ts: dict[int, list[dict]] = defaultdict(list)
    if not sub.empty:
        sub["_tie"] = sub[tie_col].to_numpy(float) if (tie_col and tie_col in sub.columns) else 0.0
        sub = sub.sort_values(["ti", score_col, "_tie", "j"], ascending=[True, False, False, True])
        for r in sub.itertuples(index=False):
            ts = int(r.ti)
            if ts < t_lo or ts > t_hi: continue
            ds_s = str(r.date)
            if exclude_924 and (VAL_924_LO <= ds_s <= VAL_924_HI): continue
            by_ts[ts].append({"m": int(r.j_sub), "j": int(r.j), "ticker": r.ticker, "code": r.code, "sw2": r.sw2, "sc": float(getattr(r, score_col))})

    ht, ao, ah, al, ac = sim_hub["ht"], sim_hub["adj_open"], sim_hub["adj_high"], sim_hub["adj_low"], sim_hub["ac_ff"]
    bo, so, sc_ok, r20, s5a = sim_hub["buyable_open"], sim_hub["sellable_open"], sim_hub["sellable_close"], sim_hub["r20"], sim_hub["s5a_strict"]

    cash = 1.0; pos = None; last_s1_sig = -999; trades = []; daily_rets = []
    ew_day_rets = []

    def _pick(ts: int, t_ent: int, min_sc: float | None = None, min_gap: float = -9.0):
        cands = by_ts.get(ts, [])[:3]
        for rk, c in enumerate(cands, 1):
            if min_sc is not None and c["sc"] <= min_sc: continue
            m = c["m"]
            if apply_s5a and bool(s5a[ts, m]): continue
            if t_ent > t_ex_cap or not bo[t_ent, m]: continue
            px_e = float(ao[t_ent, m]); prev_c = float(ac[ts, m])
            if not (np.isfinite(px_e) and px_e > 0 and np.isfinite(prev_c) and prev_c > 0): continue
            gap = px_e / prev_c - 1.0
            r20_v = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
            if gap < min_gap or gap > 0.08 or (r20_v > 0 and gap > 0.05): continue
            return rk, c, px_e, gap
        return None

    # Precompute daily EW mean return across all buyable signals on each active day
    for ts in sorted(by_ts):
        if ts + 1 > t_ex_cap: continue
        day_r = []
        for c in by_ts[ts]:
            m = c["m"]
            if apply_s5a and bool(s5a[ts, m]): continue
            if not bo[ts + 1, m]: continue
            px_e = float(ao[ts + 1, m]); prev_c = float(ac[ts, m])
            if not (np.isfinite(px_e) and px_e > 0 and np.isfinite(prev_c) and prev_c > 0): continue
            gap = px_e / prev_c - 1.0; r20_v = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
            if gap > 0.08 or (r20_v > 0 and gap > 0.05): continue
            ex_t = min(t_ex_cap, ts + 1 + hold_days)
            while ex_t < t_ex_cap and not so[ex_t, m]: ex_t += 1
            px_x = float(ao[ex_t, m]) if (so[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0) else float(ac[ex_t, m])
            if np.isfinite(px_x) and px_x > 0:
                day_r.append(((1.0 - c_sell) * px_x) / ((1.0 + c_buy) * px_e) - 1.0)
        if day_r: ew_day_rets.append(float(np.mean(day_r)))

    for t in range(max(1, t_lo), t_ex_cap + 1):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        # 1) Exit check at open
        sold_today = False
        if pos is not None:
            m = pos["m"]
            do_sell = pos["pending"] or (t - pos["ent_t"] >= hold_days)
            if mode == "A" and t >= pos["t_peak"]: do_sell = True
            # S1 intra-upgrade switch (1-8d, max 1 per wave, different stock)
            if (not do_sell) and s1_upgrade and pos.get("swaps_done", 0) == 0 and (1 <= t - pos["ent_t"] <= 8):
                pk = _pick(t - 1, t, min_sc=pos["sc"], min_gap=-0.03)
                if pk is not None and pk[1]["m"] != m and so[t, m]:
                    px_x = float(ao[t, m]); proc = pos["sh"] * px_x * (1.0 - c_sell)
                    trades.append({"ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
                                   "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]), "score": pos["sc"], "ret": proc / pos["cb"] - 1.0,
                                   "peak_held": pos["peak_h"], "exit_reason": "UPGRADE_SWITCH"})
                    cash = proc; pos = None; sold_today = True
                    rk, c, px_e, gap = pk; cb = cash
                    if s1_cooldown > 0: last_s1_sig = t - 1
                    w_hi = min(t_ex_cap, t + hold_days); tp = w_hi
                    if mode == "A" and t + 1 <= w_hi:
                        best_ah = -1.0
                        for k in range(t + 1, w_hi + 1):
                            if ht[k, c["m"]] and sc_ok[k, c["m"]] and np.isfinite(ah[k, c["m"]]) and ah[k, c["m"]] > best_ah:
                                best_ah = float(ah[k, c["m"]]); tp = k
                    pos = {"m": c["m"], "ticker": c["ticker"], "code": c["code"], "sw2": c["sw2"], "sig_t": t - 1, "ent_t": t, "px_in": px_e, "cb": cb,
                           "sh": (cb / (1.0 + c_buy)) / px_e, "last_ac": px_e, "peak_h": 0.0, "pending": False, "sc": c["sc"], "t_peak": tp, "rsn": "", "swaps_done": 1}
                    cash = 0.0
            if pos is not None and do_sell:
                can_s = so[t, m] if (mode == "B" or pos["pending"]) else (sc_ok[t, m] or so[t, m])
                if can_s or t == t_ex_cap:
                    if mode == "A" and t == pos["t_peak"] and not pos["pending"] and np.isfinite(ah[t, m]):
                        px_x = float(ah[t, m]); rsn = f"PEAK_IN_{hold_days}D"
                    elif so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                        px_x = float(ao[t, m]); rsn = pos["rsn"] or f"TIME_EXIT_{hold_days}D"
                    else:
                        px_x = float(ac[t, m]); rsn = "END_MARK"
                    proc = pos["sh"] * px_x * (1.0 - c_sell)
                    trades.append({"ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
                                   "exit_date": str(dates[t]), "hold_days": int(max(1, t - pos["ent_t"])), "score": pos["sc"], "ret": proc / pos["cb"] - 1.0,
                                   "peak_held": pos["peak_h"], "exit_reason": rsn})
                    cash = proc; pos = None; sold_today = True
                else:
                    pos["pending"] = True

        # 2) Entry if flat (wait: in Mode B, exiting at open t allows entry at open t? In _v32_sim_engine, last_exit prevents same-open double use, OR let's check!)
        if pos is None and not sold_today and t <= t_hi + 1:
            ts = t - 1
            if ts >= t_lo and (s1_cooldown == 0 or (ts - last_s1_sig >= s1_cooldown)):
                pk = _pick(ts, t)
                if pk is not None:
                    rk, c, px_e, gap = pk; cb = cash
                    if s1_cooldown > 0: last_s1_sig = ts
                    w_hi = min(t_ex_cap, t + hold_days); tp = w_hi
                    if mode == "A" and t + 1 <= w_hi:
                        best_ah = -1.0
                        for k in range(t + 1, w_hi + 1):
                            if ht[k, c["m"]] and sc_ok[k, c["m"]] and np.isfinite(ah[k, c["m"]]) and ah[k, c["m"]] > best_ah:
                                best_ah = float(ah[k, c["m"]]); tp = k
                    pos = {"m": c["m"], "ticker": c["ticker"], "code": c["code"], "sw2": c["sw2"], "sig_t": ts, "ent_t": t, "px_in": px_e, "cb": cb,
                           "sh": (cb / (1.0 + c_buy)) / px_e, "last_ac": px_e, "peak_h": 0.0, "pending": False, "sc": c["sc"], "t_peak": tp, "rsn": ""}
                    cash = 0.0

        # 3) Mark-to-market EOD & dynamic exit arming
        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac[t, m]) if (ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, m]) if (ht[t, m] and np.isfinite(ah[t, m]) and ah[t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac; pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if dyn_exit_fn is not None and (not pos["pending"]) and t > pos["ent_t"]:
                hit_rsn = dyn_exit_fn(pos, t, cur_ac, cur_ah, float(al[t, m]) if ht[t, m] else cur_ac)
                if hit_rsn: pos["pending"] = True; pos["rsn"] = hit_rsn
        else:
            end_eq = cash
        daily_rets.append(end_eq / max(prev_eq, 1e-12) - 1.0)

    tdf = pd.DataFrame(trades)
    dr = np.asarray(daily_rets, dtype=np.float64)
    c3 = sim_hub["csi300_cc_ret"][max(1, t_lo) : t_ex_cap + 1]
    stats = compute_split_stats(tdf, dr, c3, ew_day_rets)
    return tdf, stats


def compute_split_stats(tdf: pd.DataFrame, daily_rets: np.ndarray, csi_rets: np.ndarray, ew_day_rets: list[float] | None = None) -> dict[str, Any]:
    n_tr = len(tdf)
    n_days = len(daily_rets)
    if n_days == 0 or n_tr == 0:
        return {"n_trades": int(n_tr), "win_rate_pct": 0.0, "mean_ret_pct": 0.0, "med_ret_pct": 0.0, "mult": 1.0, "ret_pct": 0.0,
                "cagr_pct": 0.0, "csi300_ret_pct": 0.0, "excess_csi300_pct": 0.0, "mdd_pct": 0.0, "calmar": 0.0, "sharpe": 0.0,
                "avg_hold_days": 0.0, "port_bps_per_day": 0.0, "ex3_mult": 1.0, "ew_mean_pct": 0.0, "payoff_ratio": 0.0}
    rets = tdf["ret"].to_numpy(np.float64)
    eq = np.cumprod(1.0 + daily_rets)
    mult = float(eq[-1]); ret_pct = (mult - 1.0) * 100.0
    yrs = max(n_days / 243.0, 0.05)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0
    pk = np.maximum.accumulate(np.r_[1.0, eq])
    mdd = float(np.min(np.r_[1.0, eq] / pk - 1.0) * 100.0)
    sd = float(np.std(daily_rets, ddof=1)) if n_days > 1 else 0.0
    sharpe = float((np.mean(daily_rets) / sd) * math.sqrt(243.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    c3_clean = np.nan_to_num(csi_rets[:n_days], nan=0.0)
    c3_ret = (float(np.prod(1.0 + c3_clean)) - 1.0) * 100.0
    wins = rets[rets > 0]; loss = rets[rets <= 0]
    payoff = float(np.mean(wins) / abs(np.mean(loss))) if (len(wins) and len(loss) and abs(np.mean(loss)) > 1e-9) else (9.9 if len(wins) else 0.0)
    rs_s = np.sort(rets)
    ex3_m = float(np.prod(1.0 + rs_s[:-3])) if n_tr > 3 else 1.0
    return {
        "n_trades": int(n_tr),
        "win_rate_pct": round(float(np.mean(rets > 0) * 100.0), 2),
        "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2),
        "med_ret_pct": round(float(np.median(rets) * 100.0), 2),
        "mult": round(mult, 3),
        "ret_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "csi300_ret_pct": round(c3_ret, 2),
        "excess_csi300_pct": round(ret_pct - c3_ret, 2),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 2),
        "sharpe": round(sharpe, 2),
        "avg_hold_days": round(float(tdf["hold_days"].mean()), 1),
        "port_bps_per_day": round(float((math.log(max(mult, 1e-9)) / n_days) * 10000.0), 2),
        "ex3_mult": round(ex3_m, 3),
        "ew_mean_pct": round(float(np.mean(ew_day_rets) * 100.0), 2) if ew_day_rets else 0.0,
        "payoff_ratio": round(payoff, 2),
    }


def compute_bin_monotonicity(df: pd.DataFrame, score_col: str, mask: np.ndarray | None = None) -> dict[str, Any]:
    sub = df[mask].copy() if mask is not None else df.copy()
    sub = sub[sub["fwd_buyable"] & np.isfinite(sub["fwd_ret"]) & np.isfinite(sub[score_col])]
    if len(sub) < 20:
        return {"bins": {}, "spearman_r": 0.0, "spearman_p": 1.0, "n": len(sub)}
    sc = sub[score_col].to_numpy(np.float64); r = sub["fwd_ret"].to_numpy(np.float64)
    rho, pval = spearmanr(sc, r)
    edges = [("<50", -999, 50), ("50-60", 50, 60), ("60-70", 60, 70), ("70-80", 70, 80), ("80-90", 80, 90), (">=90", 90, 999)]
    bins = {}
    for lbl, lo, hi in edges:
        m = (sc >= lo) & (sc < hi)
        bins[lbl] = {"n": int(m.sum()), "mean_ret_pct": round(float(np.mean(r[m]) * 100.0), 2) if m.any() else None,
                     "win_rate_pct": round(float(np.mean(r[m] > 0) * 100.0), 1) if m.any() else None}
    return {"bins": bins, "spearman_r": round(float(rho or 0.0), 4), "spearman_p": round(float(pval or 1.0), 6), "n": int(len(sub))}


def simulate_merged_v34(
    strat_cfgs: dict[str, dict[str, Any]],
    sim_hub: dict[str, Any],
    rt_bps: float = 30.0,
    mode: str = "B",
    start_date: str | None = None,
    end_date: str | None = None,
    max_exit_date: str | None = None,
    exclude_924: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merged 4-strategy single-slot simulator: P_S1_S3_S2_S4 priority + S1 8d cooldown & 1-8d swap + S4 R2 yield + s5a_strict."""
    dates = sim_hub["dates"]; T = len(dates)
    c_buy = rt_bps / 20000.0 - 0.00025; c_sell = rt_bps / 20000.0 + 0.00025
    t_lo = int(np.searchsorted(dates, start_date or IS_START, side="left"))
    t_hi = int(np.searchsorted(dates, end_date or str(dates[-1]), side="right")) - 1
    t_ex_cap = min(T - 1, int(np.searchsorted(dates, max_exit_date, side="right")) - 1) if max_exit_date else (T - 1)

    by_ts_fam: dict[str, dict[int, list[dict]]] = {}
    for fam in ("S1", "S3", "S2", "S4"):
        cfg = strat_cfgs[fam]; cdf = cfg["df"]; sc_c = cfg["score_col"]; thr = cfg["thr"]
        m_mask = (cdf["macro_gate"].to_numpy(int) == 1) & (cdf[sc_c].to_numpy(float) >= thr)
        if cfg.get("extra_filter") is not None: m_mask &= cfg["extra_filter"]
        sub = cdf[m_mask].copy()
        fmap: dict[int, list[dict]] = defaultdict(list)
        if not sub.empty:
            tc = cfg.get("tie_col")
            sub["_tie"] = sub[tc].to_numpy(float) if (tc and tc in sub.columns) else 0.0
            sub = sub.sort_values(["ti", sc_c, "_tie", "j"], ascending=[True, False, False, True])
            for r in sub.itertuples(index=False):
                ts = int(r.ti)
                if ts < t_lo or ts > t_hi: continue
                ds_s = str(r.date)
                if exclude_924 and (VAL_924_LO <= ds_s <= VAL_924_HI): continue
                fmap[ts].append({"m": int(r.j_sub), "j": int(r.j), "ticker": r.ticker, "code": r.code, "sw2": r.sw2, "sc": float(getattr(r, sc_c))})
        by_ts_fam[fam] = fmap

    ht, ao, ah, ac = sim_hub["ht"], sim_hub["adj_open"], sim_hub["adj_high"], sim_hub["ac_ff"]
    bo, so, sc_ok, r20, s5a = sim_hub["buyable_open"], sim_hub["sellable_open"], sim_hub["sellable_close"], sim_hub["r20"], sim_hub["s5a_strict"]

    def _try_pick(ts: int, t_ent: int, fam: str, min_sc: float | None = None, min_gap: float = -9.0, ignore_cd: bool = False):
        if fam == "S1" and (not ignore_cd) and (ts - last_s1_sig < 8): return None
        for rk, c in enumerate(by_ts_fam[fam].get(ts, [])[:3], 1):
            if min_sc is not None and c["sc"] <= min_sc: continue
            m = c["m"]
            if fam in ("S1", "S2", "S3") and bool(s5a[ts, m]): continue
            if t_ent > t_ex_cap or not bo[t_ent, m]: continue
            px_e = float(ao[t_ent, m]); prev_c = float(ac[ts, m])
            if not (np.isfinite(px_e) and px_e > 0 and np.isfinite(prev_c) and prev_c > 0): continue
            gap = px_e / prev_c - 1.0; r20_v = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
            if gap < min_gap or gap > 0.08 or (r20_v > 0 and gap > 0.05): continue
            return c, px_e, gap
        return None

    def _open(fam: str, pk, cb: float, t_ent: int, swaps_done: int = 0):
        c, px_e, _ = pk; H = int(strat_cfgs[fam]["H"])
        w_hi = min(t_ex_cap, t_ent + H); tp = w_hi
        if mode == "A" and t_ent + 1 <= w_hi:
            best_ah = -1.0
            for k in range(t_ent + 1, w_hi + 1):
                if ht[k, c["m"]] and sc_ok[k, c["m"]] and np.isfinite(ah[k, c["m"]]) and ah[k, c["m"]] > best_ah:
                    best_ah = float(ah[k, c["m"]]); tp = k
        return {"fam": fam, "m": c["m"], "ticker": c["ticker"], "code": c["code"], "sw2": c["sw2"], "sig_t": t_ent - 1,
                "ent_t": t_ent, "H": H, "px_in": px_e, "cb": cb, "sh": (cb / (1.0 + c_buy)) / px_e,
                "last_ac": px_e, "peak_h": 0.0, "pending": False, "sc": c["sc"], "t_peak": tp, "rsn": "", "swaps_done": swaps_done}

    cash = 1.0; pos = None; last_s1_sig = -999; trades = []; daily_rets = []
    for t in range(max(1, t_lo), t_ex_cap + 1):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        sold_today = False
        if pos is not None:
            m = pos["m"]
            # S4 R2 yield to S1/S3/S2
            if pos["fam"] == "S4" and t > pos["ent_t"] and not pos["pending"] and so[t, m] and t <= t_hi + 1:
                for wf in ("S1", "S3", "S2"):
                    pk_y = _try_pick(t - 1, t, wf)
                    if pk_y is not None:
                        px_x = float(ao[t, m]); proc = pos["sh"] * px_x * (1.0 - c_sell)
                        trades.append({"strat": pos["fam"], "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                       "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]), "score": pos["sc"],
                                       "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": f"YIELD_R2_TO_{wf}"})
                        if wf == "S1": last_s1_sig = t - 1
                        pos = _open(wf, pk_y, proc, t, 0); cash = 0.0; sold_today = True; break
            # S1 1-8d upgrade switch
            if (not sold_today) and pos["fam"] == "S1" and pos["swaps_done"] == 0 and (1 <= t - pos["ent_t"] <= 8) and not pos["pending"] and t <= t_hi + 1:
                pk_s = _try_pick(t - 1, t, "S1", min_sc=pos["sc"], min_gap=-0.03, ignore_cd=True)
                if pk_s is not None and pk_s[0]["m"] != m and so[t, m]:
                    px_x = float(ao[t, m]); proc = pos["sh"] * px_x * (1.0 - c_sell)
                    trades.append({"strat": "S1", "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                   "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]), "score": pos["sc"],
                                   "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": "SWAP_S1_1_8D"})
                    last_s1_sig = t - 1; pos = _open("S1", pk_s, proc, t, 1); cash = 0.0; sold_today = True
            # Normal exit
            if (not sold_today):
                do_sell = pos["pending"] or (t - pos["ent_t"] >= pos["H"]) or (mode == "A" and t >= pos["t_peak"])
                if do_sell:
                    can_s = so[t, m] if (mode == "B" or pos["pending"]) else (sc_ok[t, m] or so[t, m])
                    if can_s or t == t_ex_cap:
                        if mode == "A" and t == pos["t_peak"] and not pos["pending"] and np.isfinite(ah[t, m]):
                            px_x = float(ah[t, m]); rsn = f"PEAK_IN_{pos['H']}D"
                        elif so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                            px_x = float(ao[t, m]); rsn = pos["rsn"] or f"TIME_EXIT_{pos['H']}D"
                        else:
                            px_x = float(ac[t, m]); rsn = "END_MARK"
                        proc = pos["sh"] * px_x * (1.0 - c_sell)
                        trades.append({"strat": pos["fam"], "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                       "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(max(1, t - pos["ent_t"])), "score": pos["sc"],
                                       "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": rsn})
                        cash = proc; pos = None; sold_today = True
                    else:
                        pos["pending"] = True

        if pos is None and not sold_today and t <= t_hi + 1 and (t - 1 >= t_lo):
            for fam in ("S1", "S3", "S2", "S4"):
                pk = _try_pick(t - 1, t, fam)
                if pk is not None:
                    if fam == "S1": last_s1_sig = t - 1
                    pos = _open(fam, pk, cash, t, 0); cash = 0.0; break

        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac[t, m]) if (ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, m]) if (ht[t, m] and np.isfinite(ah[t, m]) and ah[t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac; pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
        else:
            end_eq = cash
        daily_rets.append(end_eq / max(prev_eq, 1e-12) - 1.0)

    tdf = pd.DataFrame(trades); dr = np.asarray(daily_rets, np.float64)
    c3 = sim_hub["csi300_cc_ret"][max(1, t_lo) : t_ex_cap + 1]
    return tdf, compute_split_stats(tdf, dr, c3)


def eval_full_d15_suite(
    cand_df: pd.DataFrame, sim_hub: dict[str, Any], score_col: str, thr: float, hold_days: int,
    tie_col: str | None = None, s1_cooldown: int = 0, s1_upgrade: bool = False,
    open_vault: bool = False, extra_filter: np.ndarray | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    kw = dict(score_col=score_col, thr=thr, hold_days=hold_days, tie_col=tie_col, s1_cooldown=s1_cooldown, s1_upgrade=s1_upgrade, extra_filter=extra_filter)
    _, res["IS"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=IS_START, end_date=IS_END, max_exit_date=IS_END, **kw)
    for yr in ("2021", "2022", "2023"):
        _, res[f"IS_{yr}"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=f"{yr}-01-01", end_date=f"{yr}-12-31", max_exit_date=IS_END, **kw)
    _, res["VAL_RAW"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=VAL_START, end_date=VAL_END, max_exit_date=VAL_END, exclude_924=False, **kw)
    _, res["VAL_EX924"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=VAL_START, end_date=VAL_END, max_exit_date=VAL_END, exclude_924=True, **kw)
    res["IS_MODE_A"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=IS_START, end_date=IS_END, max_exit_date=IS_END, **kw)[1]
    res["VAL_EX924_MODE_A"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=VAL_START, end_date=VAL_END, max_exit_date=VAL_END, exclude_924=True, **kw)[1]
    if open_vault:
        end_v = str(sim_hub["dates"][-1])
        _, res["VAULT"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=VAULT_START, end_date=end_v, **kw)
        res["VAULT_MODE_A"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=VAULT_START, end_date=end_v, **kw)[1]
        t_full, res["FULL_30BPS"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=IS_START, end_date=end_v, **kw)
        res["FULL_50BPS"] = simulate_single_slot(cand_df, sim_hub, rt_bps=50.0, mode="B", start_date=IS_START, end_date=end_v, **kw)[1]
        res["FULL_120BPS"] = simulate_single_slot(cand_df, sim_hub, rt_bps=120.0, mode="B", start_date=IS_START, end_date=end_v, **kw)[1]
        res["FULL_MODE_A"] = simulate_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=IS_START, end_date=end_v, **kw)[1]
        res["trades_full"] = t_full
    return res


def load_v33_prod_reference(sim_hub: dict[str, Any]) -> dict[str, Any]:
    """Compute exact IS / VAL_EX924 / VAULT / FULL split stats from locked V3.3 artifacts (read-only)."""
    dates = sim_hub["dates"]; c3 = sim_hub["csi300_cc_ret"]
    out: dict[str, Any] = {}
    def _eval_tr_list(tr_df: pd.DataFrame) -> dict[str, Any]:
        sub_out = {}
        for lbl, lo, hi, ex9 in (("IS", IS_START, IS_END, False), ("VAL_RAW", VAL_START, VAL_END, False), ("VAL_EX924", VAL_START, VAL_END, True), ("VAULT", VAULT_START, "2026-11-27", False), ("FULL", IS_START, "2026-11-27", False)):
            if tr_df.empty: sub_out[lbl] = {"n_trades": 0, "mult": 1.0}; continue
            m = (tr_df["signal_date"] >= lo) & (tr_df["signal_date"] <= hi)
            if ex9: m &= ~((tr_df["signal_date"] >= VAL_924_LO) & (tr_df["signal_date"] <= VAL_924_HI))
            s = tr_df[m].copy()
            i0 = int(np.searchsorted(dates, lo, side="left")); i1 = int(np.searchsorted(dates, hi, side="right")) - 1
            n_d = max(1, i1 - i0 + 1)
            c3_s = c3[i0 : i1 + 1]
            c3_ret = (float(np.prod(1.0 + np.nan_to_num(c3_s, nan=0.0))) - 1.0) * 100.0
            rets = s["ret"].to_numpy(np.float64) if not s.empty else np.array([], np.float64)
            mult = float(np.prod(1.0 + rets)) if len(rets) else 1.0
            eq_t = np.cumprod(1.0 + rets) if len(rets) else np.array([1.0])
            pk = np.maximum.accumulate(np.r_[1.0, eq_t]); mdd = float(np.min(np.r_[1.0, eq_t] / pk - 1.0) * 100.0)
            rs_s = np.sort(rets); ex3_m = float(np.prod(1.0 + rs_s[:-3])) if len(rets) > 3 else 1.0
            sub_out[lbl] = {
                "n_trades": int(len(rets)),
                "win_rate_pct": round(float(np.mean(rets > 0) * 100.0), 2) if len(rets) else 0.0,
                "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2) if len(rets) else 0.0,
                "med_ret_pct": round(float(np.median(rets) * 100.0), 2) if len(rets) else 0.0,
                "mult": round(mult, 3), "ret_pct": round((mult - 1.0) * 100.0, 2),
                "csi300_ret_pct": round(c3_ret, 2), "excess_csi300_pct": round((mult - 1.0) * 100.0 - c3_ret, 2),
                "mdd_approx_pct": round(mdd, 2), "avg_hold_days": round(float(s["hold_days"].mean()), 1) if len(rets) else 0.0,
                "port_bps_per_day": round(float((math.log(max(mult, 1e-9)) / n_d) * 10000.0), 2),
                "ex3_mult": round(ex3_m, 3),
            }
        return sub_out
    if V33_STEP5_JSON.exists():
        d33 = json.loads(V33_STEP5_JSON.read_text(encoding="utf-8"))
        for k, nm in (("S1_Base_C125", "S1_Prod"), ("S3_Base_118", "S3_Prod"), ("S3_Theme_SecIn20", "S3_Theme_SecIn20"), ("S4_Base_118", "S4_Prod")):
            if k in d33.get("standalone", {}):
                out[nm] = _eval_tr_list(pd.DataFrame(d33["standalone"][k]["Mode_B"].get("trades", [])))
                out[f"{nm}_ModeA"] = _eval_tr_list(pd.DataFrame(d33["standalone"][k]["Mode_A"].get("trades", [])))
        if "V33_Base_SW2" in d33.get("merged", {}):
            out["Merged_V33_Prod"] = _eval_tr_list(pd.DataFrame(d33["merged"]["V33_Base_SW2"]["Mode_B"].get("trades", [])))
    if S2_ORIG_CSV.exists():
        out["S2_Prod"] = _eval_tr_list(pd.read_csv(S2_ORIG_CSV))
    return out


def build_and_cache_wave1b_assets(end_cutoff: str = "2026-12-02", use_cache: bool = True) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    base_dir = Path(__file__).resolve().parent
    cache_dir = base_dir / "track_s1_coev/_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = end_cutoff.replace("-", "")
    sim_p = cache_dir / f"sim_hub_{tag}.npz"
    meta_p = cache_dir / f"sim_meta_{tag}.json"
    pool_ps = {k: cache_dir / f"pool_{k.lower()}_{tag}.parquet" for k in ("S1", "S2", "S3", "S4")}

    if use_cache and sim_p.exists() and meta_p.exists() and all(p.exists() for p in pool_ps.values()):
        npz = np.load(sim_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        sim_hub = {k: npz[k] for k in npz.files}
        sim_hub.update({
            "dates": np.array(meta["dates"], dtype="<U10"),
            "d2i": {d: i for i, d in enumerate(meta["dates"])},
            "tickers": np.array(meta["tickers"], dtype="<U12"),
            "codes": np.array(meta["codes"], dtype="<U6"),
            "sw2_names": meta["sw2_names"],
        })
        pools = {k: pd.read_parquet(p) for k, p in pool_ps.items()}
        print(f"[Cache Hit] cutoff={end_cutoff} rss={rss_mb()}MB")
        return pools, sim_hub

    env = build_core_env(end_cutoff=end_cutoff)
    pools, sim_hub = extract_v33_zf_pools(env, end_cutoff=end_cutoff)
    all_codes = sorted({c for df in pools.values() if not df.empty for c in df["code"].astype(str).str.zfill(6).unique()})
    aux = _build_aux_lookup(set(all_codes), env["dates"], end_cutoff)
    hold_map = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}
    for k in ("S1", "S2", "S3", "S4"):
        if not pools[k].empty:
            pools[k] = enrich_candidates_226f(pools[k], env, end_cutoff, aux=aux)
            pools[k] = attach_forward_open_returns(pools[k], sim_hub, hold_days=hold_map[k], rt_bps=30.0)
            pools[k].to_parquet(pool_ps[k], index=False, compression="zstd")
    del env, aux; gc.collect()

    arr_keys = ["uniq_j", "sw2", "ht", "adj_open", "adj_high", "adj_low", "ac_ff", "r20", "is_20cm", "s5a_strict",
                "buyable_open", "sellable_open", "sellable_close", "csi300_cc_ret", "sched_valve", "w1_exempt", "g1b", "g1c", "rebound_ok"]
    np.savez_compressed(sim_p, **{k: sim_hub[k] for k in arr_keys})
    meta_p.write_text(json.dumps({"dates": sim_hub["dates"].tolist(), "tickers": sim_hub["tickers"].tolist(),
                                  "codes": sim_hub["codes"].tolist(), "sw2_names": sim_hub["sw2_names"]}), encoding="utf-8")
    sz_str = {k: len(v) for k, v in pools.items()}
    print(f"[Built & Cached] cutoff={end_cutoff} rss={rss_mb()}MB sizes={sz_str}")
    return pools, sim_hub


def load_single_track_assets(strat_code: str, end_cutoff: str = "2026-12-02") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Memory-lean single-track loader (Peak RSS ~450-650 MB << 1800 MB)."""
    base_dir = Path(__file__).resolve().parent
    cache_dir = base_dir / "track_s1_coev/_cache"
    tag = end_cutoff.replace("-", "")
    sim_p = cache_dir / f"sim_hub_{tag}.npz"
    meta_p = cache_dir / f"sim_meta_{tag}.json"
    pool_p = cache_dir / f"pool_{strat_code.lower()}_{tag}.parquet"
    if not (sim_p.exists() and meta_p.exists() and pool_p.exists()):
        pools, sh = build_and_cache_wave1b_assets(end_cutoff=end_cutoff, use_cache=True)
        return pools[strat_code], sh
    npz = np.load(sim_p)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    sim_hub = {k: npz[k] for k in npz.files}
    sim_hub.update({
        "dates": np.array(meta["dates"], dtype="<U10"),
        "d2i": {d: i for i, d in enumerate(meta["dates"])},
        "tickers": np.array(meta["tickers"], dtype="<U12"),
        "codes": np.array(meta["codes"], dtype="<U6"),
        "sw2_names": meta["sw2_names"],
    })
    df = pd.read_parquet(pool_p)
    return df, sim_hub


def compute_is_factor_atlas_and_slices(
    df_pool: pd.DataFrame,
    extra_specs: list[dict[str, str]],
    out_csv_path: Path,
    colinear_r: float = 0.65,
    require_macro_gate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute strictly IS (2021-2023) IC, yearly consistency, 3-axis structural slice splits, anti-indicator flags & de-collinearity."""
    m_is = (df_pool["date"] >= IS_START) & (df_pool["date"] <= IS_END) & df_pool["fwd_buyable"] & np.isfinite(df_pool["fwd_ret"])
    if require_macro_gate and int((m_is & (df_pool["macro_gate"] == 1)).sum()) >= 120:
        m_is &= (df_pool["macro_gate"] == 1)
    sub = df_pool[m_is].copy().reset_index(drop=True)
    ret = sub["fwd_ret"].to_numpy(np.float64)
    yr = sub["date"].str[:4].to_numpy()

    # 3-Axis Structural Slices in IS
    ew_r10 = sub["d9_mkt_ew_r10"].to_numpy(np.float64)
    zb_r = sub["d9_mkt_zb_rate"].to_numpy(np.float64)
    is_20 = sub["d1_is_20cm"].to_numpy(np.float64) > 0.5
    rfm = sub["d1_real_fmv_yi"].to_numpy(np.float64)
    sw2dd = sub["d5_sw2_dd120"].to_numpy(np.float64)
    d20rk = np.nan_to_num(sub["d5_sw2_d20_rk"].to_numpy(np.float64), nan=0.5)
    slices = {
        "bull": ew_r10 > 0.02,
        "chop": (ew_r10 >= -0.02) & (ew_r10 <= 0.02),
        "ice": (ew_r10 < -0.02) | (zb_r >= 0.35),
        "b10": ~is_20,
        "b20": is_20,
        "mv_small": rfm < 40.0,
        "mv_midlg": rfm >= 40.0,
        "sec_early": (sw2dd <= -0.15) | (d20rk < 0.65),
        "sec_crowd": (sw2dd > -0.10) | (d20rk >= 0.75),
    }

    def _ic_sp(x: np.ndarray, m_sub: np.ndarray | None = None) -> tuple[float, float]:
        ok = np.isfinite(x) & (m_sub if m_sub is not None else True)
        if ok.sum() < 25 or np.std(x[ok]) < 1e-12:
            return 0.0, 1.0
        rho, pv = spearmanr(x[ok], ret[ok])
        return (round(float(rho), 4) if np.isfinite(rho) else 0.0), (round(float(pv), 6) if np.isfinite(pv) else 1.0)

    cat = get_factor_catalog() + extra_specs
    rows = []
    seen_f = set()
    for item in cat:
        fn = item["factor"]
        if fn in seen_f or fn not in sub.columns:
            continue
        seen_f.add(fn)
        x = pd.to_numeric(sub[fn], errors="coerce").to_numpy(np.float64)
        ic_all, p_all = _ic_sp(x)
        fin = np.isfinite(x)
        spread = 0.0
        if fin.sum() >= 30 and np.std(x[fin]) >= 1e-12:
            q20, q80 = np.quantile(x[fin], [0.20, 0.80])
            if q80 > q20:
                hi_r = ret[fin & (x >= q80)]; lo_r = ret[fin & (x <= q20)]
                if len(hi_r) >= 10 and len(lo_r) >= 10:
                    spread = round(float((np.mean(hi_r) - np.mean(lo_r)) * 100.0), 2)
            elif len(np.unique(x[fin])) <= 4:
                pos_m = fin & (x > np.min(x[fin])); zer_m = fin & (x == np.min(x[fin]))
                if pos_m.sum() >= 8 and zer_m.sum() >= 8:
                    spread = round(float((np.mean(ret[pos_m]) - np.mean(ret[zer_m])) * 100.0), 2)
        ic21, _ = _ic_sp(x, yr == "2021"); ic22, _ = _ic_sp(x, yr == "2022"); ic23, _ = _ic_sp(x, yr == "2023")
        pos_yrs = sum(1 for v in (ic21, ic22, ic23) if v > 0); neg_yrs = sum(1 for v in (ic21, ic22, ic23) if v < 0)
        cons = max(pos_yrs, neg_yrs) >= 2 and abs(ic_all) >= 0.02
        sl_ics = {sk: _ic_sp(x, sm)[0] for sk, sm in slices.items()}
        anti_flag = bool((ic_all <= -0.04 and neg_yrs >= 2) or spread <= -1.2)
        flip_flag = bool(max(sl_ics.values()) >= 0.05 and min(sl_ics.values()) <= -0.04)
        rows.append({
            "factor": fn, "dim": item["dim"], "source_strategy": item["source_strategy"], "desc": item["desc"],
            "n_is": int(fin.sum()), "ic_is": ic_all, "p_is": p_all, "spread_pct": spread,
            "ic_2021": ic21, "ic_2022": ic22, "ic_2023": ic23, "yr_consistent": int(cons),
            **{f"ic_{sk}": sv for sk, sv in sl_ics.items()},
            "is_anti_poison": int(anti_flag), "slice_flip": int(flip_flag),
        })

    adf = pd.DataFrame(rows).sort_values(["is_anti_poison", "ic_is"], ascending=[True, False]).reset_index(drop=True)
    # Greedy IS de-collinearity tagging (|Spearman r| <= colinear_r) ordered by |ic_is|
    ord_abs = adf.reindex(adf["ic_is"].abs().sort_values(ascending=False).index)
    kept_names, mat_kept = [], []
    kept_map = {}
    for fn in ord_abs["factor"].tolist():
        xv = np.nan_to_num(pd.to_numeric(sub[fn], errors="coerce").to_numpy(np.float64), nan=0.0)
        if np.std(xv) < 1e-12:
            kept_map[fn] = 0; continue
        if not mat_kept:
            kept_names.append(fn); mat_kept.append(xv); kept_map[fn] = 1; continue
        # Fast rank correlation vs kept
        max_r = 0.0
        for kv in mat_kept:
            c = np.corrcoef(xv, kv)[0, 1]
            if np.isfinite(c) and abs(c) > max_r: max_r = abs(c)
        if max_r <= colinear_r:
            kept_names.append(fn); mat_kept.append(xv); kept_map[fn] = 1
        else:
            kept_map[fn] = 0
    adf["decollinear_kept"] = adf["factor"].map(kept_map).fillna(0).astype(int)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    adf.to_csv(out_csv_path, index=False)

    slice_summary = {}
    for sk, sm in slices.items():
        if sm.sum() >= 15:
            slice_summary[sk] = {"n": int(sm.sum()), "mean_ret_pct": round(float(np.mean(ret[sm]) * 100.0), 2), "win_rate_pct": round(float(np.mean(ret[sm] > 0) * 100.0), 1)}
    return adf, {"n_is": int(len(sub)), "slices_base": slice_summary, "n_factors": len(adf), "n_decollinear_kept": int(adf["decollinear_kept"].sum())}


def run_anti_ablation_and_slices(
    cand_df: pd.DataFrame, sim_hub: dict[str, Any], pos_col: str, anti_col: str, comb_col: str,
    thr: float, hold_days: int, tie_col: str | None = None, s1_cooldown: int = 0, s1_upgrade: bool = False,
    open_vault: bool = False, extra_filter: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare Positive-Only (calibrated to similar trade count or same pos_thr) vs Positive + Anti-Indicator scorecard."""
    kw = dict(hold_days=hold_days, tie_col=tie_col, s1_cooldown=s1_cooldown, s1_upgrade=s1_upgrade, extra_filter=extra_filter)
    # Positive-Only evaluated at same thr (or calibrated pos_thr yielding comparable IS volume if anti deducts)
    res = {
        "pos_only": eval_full_d15_suite(cand_df, sim_hub, pos_col, thr, open_vault=open_vault, **kw),
        "pos_plus_anti": eval_full_d15_suite(cand_df, sim_hub, comb_col, thr, open_vault=open_vault, **kw),
    }
    # IS structural slice returns for selected trades (pos_plus_anti >= thr)
    m_sel = (cand_df["date"] >= IS_START) & (cand_df["date"] <= IS_END) & (cand_df["macro_gate"] == 1) & (cand_df[comb_col] >= thr) & cand_df["fwd_buyable"] & np.isfinite(cand_df["fwd_ret"])
    if extra_filter is not None: m_sel &= extra_filter
    s_df = cand_df[m_sel]
    slice_perf = {}
    if not s_df.empty:
        masks = {
            "10cm": s_df["d1_is_20cm"] < 0.5, "20cm": s_df["d1_is_20cm"] > 0.5,
            "small_mv_lt40": s_df["d1_real_fmv_yi"] < 40.0, "midlg_mv_ge40": s_df["d1_real_fmv_yi"] >= 40.0,
            "sec_early": (s_df["d5_sw2_dd120"] <= -0.15) | (s_df["d5_sw2_d20_rk"].fillna(0.5) < 0.65),
            "sec_crowd": (s_df["d5_sw2_dd120"] > -0.10) | (s_df["d5_sw2_d20_rk"].fillna(0.5) >= 0.75),
            "mkt_bull": s_df["d9_mkt_ew_r10"] > 0.02, "mkt_ice": s_df["d9_mkt_ew_r10"] < -0.02,
        }
        for k, mk in masks.items():
            ss = s_df.loc[mk, "fwd_ret"].to_numpy(np.float64)
            slice_perf[k] = {"n": int(len(ss)), "mean_ret_pct": round(float(np.mean(ss) * 100.0), 2) if len(ss) else None, "win_rate_pct": round(float(np.mean(ss > 0) * 100.0), 1) if len(ss) else None}
    res["is_selected_slices"] = slice_perf
    return res


def verify_20241231_truncation_parity(
    strat_code: str, score_fn: Callable[[pd.DataFrame], pd.DataFrame], score_col: str, thr: float, hold_days: int,
    full_df: pd.DataFrame, full_sim_hub: dict[str, Any], s1_cooldown: int = 0, s1_upgrade: bool = False,
    tie_col: str | None = None, extra_filter_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Rebuild completely from raw files truncated <= 2024-12-31 and assert 0.0 drift on features, scores & settled trades."""
    df_tr_raw, hub_tr = load_single_track_assets(strat_code, end_cutoff="2024-12-31")
    df_tr = score_fn(df_tr_raw)
    df_fl = score_fn(full_df[full_df["date"] <= "2024-12-31"].copy())
    m = pd.merge(
        df_tr[["date", "code", "score_zf_base", score_col, "fwd_ret"]],
        df_fl[["date", "code", "score_zf_base", score_col, "fwd_ret"]],
        on=["date", "code"], suffixes=("_tr", "_fl"),
    )
    sc_diff = float(np.nanmax(np.abs(m[f"{score_col}_tr"] - m[f"{score_col}_fl"]))) if not m.empty else 0.0
    ef_tr = extra_filter_fn(df_tr) if extra_filter_fn else None
    ef_fl = extra_filter_fn(df_fl) if extra_filter_fn else None
    tr_t, _ = simulate_single_slot(df_tr, hub_tr, score_col, thr, hold_days, 30.0, "B", tie_col, True, s1_cooldown, s1_upgrade, IS_START, "2024-12-16", "2024-12-31", extra_filter=ef_tr)
    tr_f, _ = simulate_single_slot(df_fl, full_sim_hub, score_col, thr, hold_days, 30.0, "B", tie_col, True, s1_cooldown, s1_upgrade, IS_START, "2024-12-16", "2024-12-31", extra_filter=ef_fl)
    ret_diff = 0.0
    if not tr_t.empty and len(tr_t) == len(tr_f):
        ret_diff = float(np.max(np.abs(tr_t["ret"].to_numpy() - tr_f["ret"].to_numpy())))
    elif len(tr_t) != len(tr_f):
        ret_diff = 999.0
    return {
        "cutoff": "2024-12-31", "matched_rows": int(len(m)), "tr_rows": int(len(df_tr)), "fl_rows": int(len(df_fl)),
        "max_score_diff": round(sc_diff, 8), "n_trades_tr": int(len(tr_t)), "n_trades_fl": int(len(tr_f)),
        "max_trade_ret_diff": round(ret_diff, 8), "passed": bool(len(m) == len(df_tr) == len(df_fl) and sc_diff < 1e-6 and ret_diff < 1e-6),
    }


if __name__ == "__main__":
    cut = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    uc = (sys.argv[2] == "1") if len(sys.argv) > 2 else True
    pools, sh = build_and_cache_wave1b_assets(end_cutoff=cut, use_cache=uc)
    print("CATALOG COUNT:", len(get_factor_catalog()), "SIZES:", {k: len(v) for k, v in pools.items()}, "PEAK RSS MB:", rss_mb())

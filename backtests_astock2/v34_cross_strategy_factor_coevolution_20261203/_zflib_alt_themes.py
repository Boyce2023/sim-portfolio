#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_zflib_alt_themes.py — Pure Zero-Financial PIT Theme, KPL Elo, LHB Youzi,
ZT Micro Tape, Shareholder Lockup, Margin, ETF, Denial-Stripped IR QA,
Cross-Sectional Anti-Drift Community, and RD051 Self-Pattern Memory.

Strictly FORBIDS:
  - IR_REPORT_CONCEPT_MENTION_PIT
  - MAINOP_PRODUCT_PIT (financial report revenue breakdown)
  - a_concept_live_snapshot
  - top50_pm / a_fund_holdings / a_earnings_preannounce / a_fundamentals / a_three_statements
  - yfinance
"""
from __future__ import annotations

import bisect
import gc
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from _zflib_core import (
    CNINFO_DB, DATA_DIR, ETF_PARQ, MARGIN_PARQ, ROOT, SIM, SW2_TO_ETF,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CONCEPT_PIT = DATA_DIR / "a_concept_business_pit.parquet"
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
THS_YOUZI_PARQ = DATA_DIR / "ths_pit_youzi_5y.parquet"
CLEAN_LHB_PARQ = DATA_DIR / "clean_lhb_5y.parquet"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
XQ_GB_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
HOLDERS_ALL_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_JSON = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"

META_EXCLUDE_TAGS = {
    "其他", "ST板块", "ST摘帽", "新股与次新股", "次新股", "注册制次新股",
    "次新股(核准制次新股)", "公告", "复牌", "业绩增长", "年报增长",
    "一季报增长", "中报增长", "三季报增长", "高送转", "送转预期", "再融资",
    "超跌", "低价股", "白马股", "独角兽", "科创板", "首批科创板",
    "新三板精选层", "资产管理", "知识产权", "行业龙头", "专精特新",
    "北京市", "江苏省", "长三角", "重庆市", "粤港澳", "粤港澳大湾区",
    "广西壮族自治区", "西藏自治区", "上海", "深圳", "福建", "海南",
    "国有企业", "债转股", "双十一", "治理现代化", "百年庆典", "",
}
NOISE_PLATE_RE = re.compile(
    r"预增|增长|年报|季报|中报|壳资源|填权|送转|分红|ST|摘帽|公告|并购|重组|股权|转让|举牌|回购|实控|国资|"
    r"长三角|珠三角|粤港澳|京津冀|一带一路|自贸区|新区|深圳|上海|新疆|西藏|海南|福建|广东|浙江|江苏|四川|北京|"
    r"科创板|创业板|次新|新股|昨日|连板|涨停|跌停|触板|反包|超跌|高股息|中字头|融资融券|大盘|小盘|沪股通|深股通|破净|低价"
)

CANONICAL_THEMES_RX: dict[str, tuple[set[str], str]] = {
    "芯片半导体": ({"芯片", "半导体", "芯片概念", "光刻机", "光刻胶", "存储芯片", "第三代半导体", "碳化硅", "先进封装", "Chiplet", "国产芯片"}, r"(?:半导体|芯片|集成电路|晶圆|光刻|封测|碳化硅|氮化镓|IGBT|存储|HBM|EDA)"),
    "算力CPO": ({"算力", "东数西算", "CPO", "光通信", "光模块", "液冷", "液冷服务器", "算力租赁", "数据中心", "服务器"}, r"(?:算力|光模块|CPO|光通信|液冷|数据中心|IDC|铜缆|铜连接|服务器电源)"),
    "人工智能": ({"人工智能", "AI", "AIGC", "AI大模型", "ChatGPT概念", "Sora概念"}, r"(?:人工智能|大模型|AIGC|多模态|智能体|Agent|DeepSeek|机器视觉)"),
    "AI应用": ({"AI应用", "AI语料", "AI智能体", "AI营销", "AI医疗", "AI教育", "AI手机", "端侧AI"}, r"(?:AI应用|端侧AI|AI眼镜|AI手机|AI\s*PC|AI医疗|AI教育|AI营销|AI软件)"),
    "机器人": ({"机器人概念", "人形机器人", "减速器", "丝杠", "传感器", "工业机器人", "物理AI"}, r"(?:人形机器人|机器人|减速器|丝杠|灵巧手|传感器|伺服|具身智能)"),
    "低空经济": ({"低空经济", "飞行汽车", "无人机", "通用航空", "eVTOL"}, r"(?:低空经济|eVTOL|飞行汽车|无人机|通用航空)"),
    "商业航天": ({"商业航天", "卫星导航", "卫星互联网", "航天军工", "太空算力"}, r"(?:商业航天|卫星互联网|低轨卫星|火箭|卫星通信|北斗|星网)"),
    "华为鸿蒙": ({"华为概念", "鸿蒙概念", "华为汽车", "华为海思", "华为产业链", "星闪概念", "华为昇腾"}, r"(?:华为|鸿蒙|昇腾|海思|星闪|问界|智界|赛力斯)"),
    "锂电固态": ({"锂电池", "固态电池", "钠电池", "动力电池", "电池回收", "锂矿"}, r"(?:锂电池|固态电池|半固态|钠电池|正极|负极|电解液|隔膜|碳酸锂)"),
    "储能电网": ({"储能", "智能电网", "特高压", "虚拟电厂", "电力设备", "电源"}, r"(?:储能|特高压|智能电网|变压器|逆变器|微电网|虚拟电厂|电力设备)"),
    "新能源汽车": ({"新能源汽车", "汽车类", "特斯拉", "新能源整车", "充电桩", "汽车热管理"}, r"(?:新能源汽车|充电桩|高压快充|换电|热管理|比亚迪|特斯拉)"),
    "汽车零部件": ({"汽车零部件", "一体化压铸", "汽配"}, r"(?:汽车零部件|汽配|一体化压铸|底盘|制动|转向|轴承|齿轮)"),
    "智能驾驶": ({"智能驾驶", "无人驾驶", "汽车电子", "车联网", "智能汽车", "毫米波雷达", "激光雷达"}, r"(?:智能驾驶|自动驾驶|无人驾驶|汽车电子|车路云|激光雷达|毫米波雷达|ADAS)"),
    "消费电子": ({"消费电子", "苹果概念", "折叠屏", "智能穿戴", "VR/AR/MR", "虚拟现实", "MR", "无线耳机"}, r"(?:消费电子|果链|折叠屏|智能穿戴|AR/VR|MR头显|声学|光学镜头)"),
    "PCB元器件": ({"元器件", "印制电路板", "PCB", "覆铜板", "被动元件", "面板", "OLED", "MiniLED"}, r"(?:PCB|印制电路板|覆铜板|电子布|MLCC|连接器|面板|OLED|MiniLED)"),
    "通信": ({"通信", "5G", "6G", "F5G", "通信设备", "物联网"}, r"(?:5G|6G|通信设备|基站|射频|天线|物联网|交换机|路由器)"),
    "数字经济软件": ({"数字经济", "国产软件", "信创", "数据要素", "华为欧拉", "网络安全", "跨境支付", "数字货币", "财税数字化"}, r"(?:信创|国产软件|数据库|操作系统|数据要素|大数据|数字经济|网络安全|工业软件|ERP)"),
    "光伏": ({"光伏", "钙钛矿", "BC电池", "HJT", "TOPCon", "光伏建筑一体化"}, r"(?:光伏|太阳能|钙钛矿|异质结|HJT|TOPCon|光伏胶膜|银浆)"),
    "风电": ({"风电", "海上风电"}, r"(?:风电|海风|海上风电|风电叶片|海缆|风机)"),
    "核电聚变": ({"核电", "可控核聚变", "核污染防治"}, r"(?:核电|核能|可控核聚变|核聚变|核反应堆)"),
    "氢能": ({"氢能源", "燃料电池"}, r"(?:氢能|燃料电池|制氢|电解槽|加氢|储氢)"),
    "工业母机自动化": ({"新型工业化", "工业母机", "机床", "高端制造", "工业互联网", "3D打印", "燃气轮机"}, r"(?:工业母机|数控机床|五轴联动|高端装备|工业互联网|自动化|PLC|3D打印|燃气轮机)"),
    "军工": ({"军工", "大飞机", "军工信息化", "中船系", "海工装备", "成飞概念"}, r"(?:军工|航发|航空发动机|导弹|雷达|海工装备|大飞机|C919|军工电子)"),
    "医药创新药": ({"医药", "病毒防治", "创新药", "中药", "减肥药", "合成生物", "CRO", "基因测序"}, r"(?:创新药|原料药|CXO|CRO|CDMO|生物制药|中药|ADC|GLP-1|多肽|合成生物)"),
    "医疗器械": ({"医疗器械", "医美", "脑机接口"}, r"(?:医疗器械|医学影像|体外诊断|IVD|手术机器人|医美|脑机接口)"),
    "化工新材料": ({"化工", "染料", "钛白粉", "氟化工", "磷化工", "有机硅", "民爆", "碳纤维", "PEEK材料"}, r"(?:PEEK|改性塑料|芳纶|聚酰亚胺|碳纤维|有机硅|氟化工|磷化工|制冷剂|钛白粉|新材料)"),
    "有色稀土": ({"有色金属", "稀土永磁", "黄金", "金属铝", "金属铜", "金属钴", "小金属", "金刚石概念"}, r"(?:稀土|永磁|钕铁硼|铜箔|电解铝|黄金|钨|钼|锑|锗|镓|钴|镍)"),
    "电网电力公用": ({"电力", "绿色电力", "煤炭", "天然气", "石油石化", "环保"}, r"(?:火电|水电|绿电|煤炭|天然气|页岩气|油服|污水处理|环保)"),
    "传媒游戏短剧": ({"文化传媒", "游戏", "元宇宙", "短剧", "影视", "网红经济"}, r"(?:文化传媒|游戏|网游|手游|短剧|影视|动漫|出版|广告营销|元宇宙)"),
    "金融科技券商": ({"证券", "金融概念", "互联网金融", "多元金融", "参股金融"}, r"(?:金融科技|互联网金融|证券IT|券商|支付|跨境支付|数字人民币)"),
    "并购国改": ({"并购重组", "国企改革", "股权转让", "实控人变更", "中字头", "央国企改革"}, r"(?:并购重组|资产重组|资产注入|股权转让|实控人变更|国企改革|央企改革)"),
    "基建轨交工程": ({"基础建设", "工程机械", "轨道交通", "西部大开发", "雅下水电", "一带一路", "水利"}, r"(?:工程机械|盾构机|轨道交通|高铁|基建|水利|水电工程|一带一路)"),
    "地产链家居": ({"地产链", "房地产", "装修家具", "家电"}, r"(?:房地产|物业|装修|家居|白色家电|小家电)"),
    "大消费零售": ({"食品饮料", "酿酒", "零售", "服装家纺", "旅游", "物流", "农业", "宠物经济", "养老概念"}, r"(?:食品|乳制品|调味品|白酒|跨境电商|新零售|宠物|纺织服装)"),
}

IR_DENIAL_RE = re.compile(
    r"(?:暂未涉及|尚未(?:开展|涉及|供货|合作|量产|研发|实现|形成|进入)|"
    r"暂无(?:涉及|相关|合作|业务|计划|订单)|不存在.*?(?:供货|合作|业务)|"
    r"未直接供货|没有涉及|不涉及|未开展|无相关(?:业务|产品|合作)|"
    r"暂未生产|并未涉及|暂未形成|未直接向|不生产|未生产|未供货|无业务往来)"
)
IR_POS_CONFIRM_RE = re.compile(
    r"(?:已(?:量产|供货|交付|中标|签约|批量|投产|应用|进入.*?供应链)|"
    r"已经(?:量产|供货|交付|中标|投产)|批量(?:供货|生产|交付)|"
    r"正在(?:研发|推进|送样|测试|建设)|中标|签署.*?协议|定点通知)"
)
IR_SURVEY_RE = re.compile(r"(?:调研|投资者关系活动)")
RE_CN_ORDER = re.compile(r"(?:中标|重大合同|签约|签署.*合同|获得.*订单|中选)")
RE_CN_BUYBACK = re.compile(r"(?:回购.*股份|实施回购|首次回购|增持.*股份|增持计划|完成增持)")
RE_CN_MA = re.compile(r"(?:重大资产重组|发行股份购买|收购.*股权|资产注入|筹划.*收购)")
RE_CN_TECH = re.compile(r"(?:取得.*专利|新产品|研发.*突破|获批|临床试验|注册证|通过.*认证)")
RE_CN_REDUCE = re.compile(r"(?:减持.*(?:计划|预披露)|(?:计划|预披露).*减持)")
RE_CN_LAW = re.compile(r"(?:立案调查|收到立案|退市风险|违法违规|监管工作函|监管函|关注函|通报批评)")
FN_POS_RE = re.compile(r"(?:拟收购|重大资产重组|中标|大单|重大合同|签约|定点|供货协议|批量供货|量产|获批|投产|突破|涨价|紧缺|爆单)")
FN_NEG_RE = re.compile(r"(?:不涉及|不存在|未筹划|澄清|终止|取消|放弃|减持|预亏|亏损|立案|问询|监管)")

RE_TOP_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|天津东丽开发区二纬路|北京东直门南大街|北京广渠门内大街|"
    r"上海江苏路|上海建国西路|杭州延安路|兴业证券.*陕西分公司|西安朱雀大街|"
    r"南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街|作手新一|章盟主|炒股养家|方新侠|呼家楼|消闲派)"
)
RE_DAY_SURF = re.compile(
    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|国泰.*宜昌|佛山绿景路|佛山季华六路|佛山季华五路|"
    r"佛山.*路|江阴.*营业部|东吴证券.*苏州|华泰证券.*苏州|国盛.*苏南|苏南分公司|开源.*西安西大街|成都.*营业部)"
)
RE_QUANT = re.compile(r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通|量化)")
RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
PIONEER_TERM_RE = re.compile(r"([\u4e00-\u9fa5A-Za-z0-9]{2,6}(?:技术|材料|芯片|器件|电池|系统|模块|光模块|算法|模型|协议|机器人|雷达|卫星|算力|液冷))")

CSRC_HARDTECH_PFX = ("C39", "I65", "C35", "C38", "C37", "C40", "C27", "M73", "M74", "I64")
CSRC_OUTSIDER_PFX = (
    "A01", "A02", "A03", "A04", "A05", "D44", "D45", "D46",
    "E47", "E48", "E49", "E50", "F51", "F52", "G53", "G54", "G55", "G56", "G58", "G59",
    "H61", "H62", "K70", "L72", "N77", "N78",
    "C13", "C14", "C15", "C17", "C18", "C19", "C20", "C21", "C22", "C23", "C24",
)
RE_NAME_TECH = re.compile(r"(?:科技|智能|电子|芯|微|光|通|数|信|软|算|网|云|机|精|电|能|航|军|药|生物|新材|半导体|激光)")
RE_NAME_TRAD = re.compile(r"(?:食品|百货|实业|商贸|纺织|水泥|建设|贸易|地产|酒店|旅游|控股|集团|农|牧|酒|置业|建工|投资)")
RE_NAME_SOE = re.compile(r"(?:^中国|^中[航电煤石油铁车建交船核铝粮海通材矿工化]|^国[投电发网安新能]|^华[电润能建])")
RE_NAME_NUM = re.compile(r"[一二三四五六七八九十百千万亿双]")


def _compile_theme_matchers() -> dict[str, Any]:
    k2t: dict[str, list[str]] = defaultdict(list)
    rx_list: list[tuple[str, re.Pattern[str]]] = []
    for th, (kset, rx) in CANONICAL_THEMES_RX.items():
        for k in kset:
            k2t[k].append(th)
        rx_list.append((th, re.compile(rx, re.IGNORECASE)))
    return {"themes": list(CANONICAL_THEMES_RX.keys()), "k2t": dict(k2t), "rx_list": rx_list}


def _match_plate_themes(plate: str, matchers: dict[str, Any]) -> list[str]:
    p = str(plate or "").strip()
    if not p or p in META_EXCLUDE_TAGS or NOISE_PLATE_RE.search(p):
        return []
    k2t = matchers["k2t"]
    out: list[str] = []
    parts = [p]
    m = re.match(r"^([^\(（]+)[\(（]([^\)）]+)[\)）]$", p)
    if m:
        parts.extend([m.group(1).strip(), m.group(2).strip()])
    for pt in parts:
        for th in k2t.get(pt, ()):
            if th not in out:
                out.append(th)
    if not out:
        for th, rx in matchers["rx_list"]:
            if rx.search(p):
                out.append(th)
    return out


def _match_text_themes(txt: str, matchers: dict[str, Any]) -> list[str]:
    if not txt:
        return []
    return [th for th, rx in matchers["rx_list"] if rx.search(txt)]


def _parse_hhmm_min(fst: Any) -> float:
    s = str(fst or "").strip()
    if ":" in s and len(s) >= 5:
        try:
            hh, mm = int(s[:2]), int(s[3:5])
            return float(hh * 60 + mm)
        except Exception:
            return np.nan
    return np.nan


def _cnt_range(arr: np.ndarray | None, lo: str, hi_incl: str) -> int:
    if arr is None or len(arr) == 0:
        return 0
    return max(0, bisect.bisect_right(arr, hi_incl) - bisect.bisect_left(arr, lo))


def _cs_pct_day(vals: np.ndarray, dates_arr: np.ndarray) -> np.ndarray:
    s = pd.Series(vals, dtype=float)
    return s.groupby(dates_arr).rank(pct=True, method="average").fillna(0.5).to_numpy(np.float32)


def build_alt_theme_context(hub: dict[str, Any], end_cutoff: str) -> dict[str, Any]:
    """
    Build strictly PIT, zero-financial alternative/theme/LHB/KPL/micro-tape context <= end_cutoff.
    Zero IR_REPORT_CONCEPT_MENTION_PIT, zero MAINOP_PRODUCT_PIT, zero a_concept_live_snapshot.
    """
    t0 = time.time()
    dates, codes = hub["dates"], hub["codes"]
    T, N = hub["T"], hub["N"]
    d2i, c2j = hub["d2i"], hub["c2j"]
    matchers = _compile_theme_matchers()
    themes = matchers["themes"]
    K = len(themes)
    th2k = {th: k for k, th in enumerate(themes)}

    def _next_td(dt_s: str) -> int:
        idx = int(np.searchsorted(dates, dt_s, side="right"))
        return idx if idx < T else -1

    def _cur_or_next_td(dt_s: str) -> int:
        idx = int(np.searchsorted(dates, dt_s, side="left"))
        return idx if idx < T else -1

    # 1. BSE 43/83/87 -> 920xxx code map using zero-financial explicit list + 920xxx rule
    bj_c6 = {str(codes[j]) for j in range(N) if hub["board_id"][j] == 4}
    valid_c6 = set(str(c) for c in codes)
    bj_explicit = {
        "835174": "920174", "838163": "920163", "838810": "920810", "834021": "920021",
        "831961": "920961", "830879": "920879", "835305": "920305", "430090": "920090",
        "832023": "920023", "833575": "920575",
    }

    def _resolve_j(raw_c: Any) -> int | None:
        c = str(raw_c or "").strip().zfill(6)
        jj = c2j.get(c)
        if jj is not None:
            return jj
        if c in bj_explicit:
            return c2j.get(bj_explicit[c])
        if c.startswith(("43", "83", "87")):
            cand = "920" + c[-3:]
            if cand in bj_c6 or cand in valid_c6:
                return c2j.get(cand)
        return None

    # 2. KPL filtered plates & KPL_CONCEPT_FIRST_ADD_PIT (strictly NO IR_REPORT_CONCEPT_MENTION_PIT / MAINOP)
    elo = defaultdict(lambda: 100.0)
    plate_hist: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
    stk_kpl_days: dict[int, list[int]] = defaultdict(list)
    stk_elo = np.full((T, N), 100.0, dtype=np.float32)
    stk_kpl_rk = np.full((T, N), 999, dtype=np.int16)
    stk_dying_pulse = np.zeros((T, N), dtype=np.int8)
    kpl_by_dt_filtered: dict[str, list[tuple[str, list[int]]]] = {}
    name_events: dict[int, list[tuple[int, str]]] = defaultdict(list)
    pioneer_first_seen: dict[str, list[int]] = defaultdict(list)

    # Canonical theme matrix links & KPL daily theme ZT
    INF_TI = 999999
    theme_avail_ti = np.full((N, K), INF_TI, dtype=np.int32)
    kpl_fa_ti_by_j: dict[int, list[int]] = defaultdict(list)
    kpl_em_ti_by_j: dict[int, list[int]] = defaultdict(list)

    cb = pd.read_parquet(
        CONCEPT_PIT,
        columns=["record_type", "pit_avail_date", "code", "item_name", "is_emerging_year_add"],
    )
    cb = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= end_cutoff)].copy()
    for r in cb.itertuples(index=False):
        jj = _resolve_j(r.code)
        if jj is None:
            continue
        ti_av = _next_td(str(r.pit_avail_date)[:10])
        if ti_av < 0:
            continue
        kpl_fa_ti_by_j[jj].append(ti_av)
        if bool(r.is_emerging_year_add):
            kpl_em_ti_by_j[jj].append(ti_av)
        for th in _match_plate_themes(str(r.item_name or ""), matchers):
            kk = th2k[th]
            if ti_av < theme_avail_ti[jj, kk]:
                theme_avail_ti[jj, kk] = ti_av
    del cb

    # Load KPL JSONL once
    kpl_raw_by_d: dict[str, list[tuple[str, list[int], list[tuple[int, str, str]]]]] = {}
    with open(KPL_JSONL, encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            ds = str(o.get("date", ""))[:10]
            if not ds or ds > end_cutoff or ds not in d2i:
                continue
            ti_d = d2i[ds]
            pls_d = []
            for pl in o.get("plates", []):
                pn = str(pl.get("plate", "")).strip()
                stks = pl.get("stocks", [])
                if (not pn) or (pn in META_EXCLUDE_TAGS) or NOISE_PLATE_RE.search(pn):
                    continue
                if len(stks) < 5 or len(stks) > 250:
                    continue
                js_p = []
                meta_p = []
                for s in stks:
                    if not s or not s[0]:
                        continue
                    jj = _resolve_j(s[0])
                    if jj is None:
                        continue
                    js_p.append(jj)
                    nm = str(s[1]).strip() if len(s) > 1 else ""
                    rsn = str(s[2]).strip() if len(s) > 2 else ""
                    if nm:
                        name_events[jj].append((ti_d, nm))
                    if rsn:
                        for m in PIONEER_TERM_RE.finditer(rsn):
                            pioneer_first_seen[m.group(1)].append(ti_d)
                    meta_p.append((jj, nm, rsn))
                if js_p:
                    pls_d.append((pn, js_p, meta_p))
            if pls_d:
                kpl_raw_by_d[ds] = pls_d

    # Replay KPL daily Elo & canonical theme links
    th_kpl_zt = np.zeros((T, K), dtype=np.int16)
    for ti_d, ds in enumerate([str(d) for d in dates]):
        pls = kpl_raw_by_d.get(ds)
        if pls:
            pl_scores = []
            for pn, js_p, _ in pls:
                seals = int(np.sum(hub["is_zt"][ti_d, js_p]))
                touches = int(np.sum(hub["touched_zt"][ti_d, js_p]))
                n_2b = int(np.sum(hub["zt_streak"][ti_d, js_p] >= 2))
                if touches > 0:
                    if seals == 0:
                        elo[pn] -= 10.0
                    else:
                        elo[pn] += min(10.0, 5.0 + seals * 1.2)
                        if touches > seals:
                            elo[pn] -= 6.0 * ((touches - seals) / touches)
                else:
                    elo[pn] += 3.0 if n_2b >= 1 else 0.0
                plate_hist[pn].append((ti_d, len(js_p)))
                for jj in js_p:
                    stk_kpl_days[jj].append(ti_d)
                for th in _match_plate_themes(pn, matchers):
                    kk = th2k[th]
                    th_kpl_zt[ti_d, kk] += len(js_p)
                    for jj in js_p:
                        if ti_d < theme_avail_ti[jj, kk]:
                            theme_avail_ti[jj, kk] = ti_d
                c5 = sum(v for t0_p, v in plate_hist[pn] if t0_p >= ti_d - 4)
                past_pk = any((ti_d - 8 <= t0_p <= ti_d - 3) and v >= 6 for t0_p, v in plate_hist[pn])
                dying = 1 if (past_pk and n_2b == 0) else 0
                sc_p = float(elo[pn]) + min(len(js_p), 15) * 1.8 + min(c5, 30) * 0.35
                pl_scores.append((sc_p, pn, js_p, dying))
            pl_scores.sort(key=lambda x: -x[0])
            for rk_i, (_, pn, js_p, dying) in enumerate(pl_scores, 1):
                pe = float(elo[pn])
                for jj in js_p:
                    if pe > stk_elo[ti_d, jj]:
                        stk_elo[ti_d, jj] = pe
                    if rk_i < stk_kpl_rk[ti_d, jj]:
                        stk_kpl_rk[ti_d, jj] = rk_i
                    if dying:
                        stk_dying_pulse[ti_d, jj] = 1
        for pk in list(elo.keys()):
            elo[pk] = 100.0 + (elo[pk] - 100.0) * 0.85
        if ti_d % 20 == 0:
            for pn, dq in list(plate_hist.items()):
                while dq and dq[0][0] <= ti_d - 20:
                    dq.popleft()
                if not dq:
                    del plate_hist[pn]
    del kpl_raw_by_d

    kpl_in_5d = np.zeros((T, N), dtype=np.int8)
    kpl_in_20d = np.zeros((T, N), dtype=np.int8)
    for jj, lst in stk_kpl_days.items():
        arr = np.zeros(T, dtype=np.int8)
        arr[np.unique(lst)] = 1
        s_ser = pd.Series(arr)
        kpl_in_5d[:, jj] = s_ser.rolling(5, min_periods=1).sum().to_numpy(dtype=np.int8)
        kpl_in_20d[:, jj] = np.minimum(120, s_ser.rolling(20, min_periods=1).sum()).to_numpy(dtype=np.int8)
    del stk_kpl_days
    gc.collect()

    # 3. Denial-stripped cninfo_ir_qa_5y_pit.db (?mode=ro)
    ir_pos_dts: dict[str, list[str]] = defaultdict(list)
    ir_den_dts: dict[str, list[str]] = defaultdict(list)
    ir_surv_dts: dict[str, list[str]] = defaultdict(list)
    con_ir = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    for sc, snm, pub_s, ttl, ftxt in con_ir.execute(
        "SELECT sec_code, sec_name, pub_datetime_cst, title, full_text FROM ir_qa WHERE substr(pub_datetime_cst,1,10) <= ?",
        (end_cutoff,),
    ):
        jj = _resolve_j(sc)
        if jj is None or not pub_s:
            continue
        p_s = str(pub_s)[:19]
        c6 = str(codes[jj])
        d_pub = p_s[:10]
        hh = p_s[11:19] if len(p_s) >= 19 else "00:00:00"
        safe_ti = _cur_or_next_td(d_pub) if (d_pub not in d2i) else (_next_td(d_pub) if (hh == "00:00:00" or hh >= "14:45:00") else d2i[d_pub])
        if snm and safe_ti >= 0:
            name_events[jj].append((safe_ti, str(snm).strip()))
        txt = f"{ttl or ''} {str(ftxt or '')[:2500]}"
        if IR_SURVEY_RE.search(str(ttl or "")):
            ir_surv_dts[c6].append(p_s)
        if IR_DENIAL_RE.search(txt):
            ir_den_dts[c6].append(p_s)
        else:
            if IR_POS_CONFIRM_RE.search(txt):
                ir_pos_dts[c6].append(p_s)
            if safe_ti >= 0:
                for th in _match_text_themes(txt, matchers):
                    kk = th2k[th]
                    if safe_ti < theme_avail_ti[jj, kk]:
                        theme_avail_ti[jj, kk] = safe_ti
    con_ir.close()

    # 4. Canonical theme daily return, rank, ZT, and dragon metrics (T x K)
    th_ew_r1 = np.full((T, K), np.nan, dtype=np.float32)
    th_ew_r5 = np.full((T, K), np.nan, dtype=np.float32)
    th_rk_r1 = np.full((T, K), 0.5, dtype=np.float32)
    th_rk_r5 = np.full((T, K), 0.5, dtype=np.float32)
    th_zt_cnt = np.zeros((T, K), dtype=np.int16)
    th_20cm_share = np.zeros((T, K), dtype=np.float32)
    th_c20_peer_zt = np.zeros((T, K), dtype=np.int8)
    th_bj_peer_up = np.zeros((T, K), dtype=np.int8)
    th_dragon_streak = np.zeros((T, K), dtype=np.int16)
    th_dragon_r10 = np.zeros((T, K), dtype=np.float32)
    th_dragon_min_hr10 = np.full((T, K), 1.0, dtype=np.float32)
    th_dragon_wave2 = np.zeros((T, K), dtype=np.int8)

    ret1, ac_ff = hub["ret1"], hub["ac_ff"]
    ht_st_ok = hub["ht"] & (~hub["is_st"]) & (hub["days_listed"] >= 20)
    is_20_j = (hub["board_id"] == 2) | (hub["board_id"] == 3)
    is_bj_j = (hub["board_id"] == 4)
    for kk in range(K):
        av_j = theme_avail_ti[:, kk]
        # stocks linked strictly before ti
        linked_js = np.flatnonzero(av_j < T)
        if len(linked_js) == 0:
            continue
        for ti_d in range(T):
            mem = linked_js[(av_j[linked_js] <= ti_d) & ht_st_ok[ti_d, linked_js]]
            if len(mem) < 3:
                continue
            r1_m = ret1[ti_d, mem]
            fin = np.isfinite(r1_m)
            if fin.sum() >= 3:
                th_ew_r1[ti_d, kk] = float(np.mean(r1_m[fin]))
            z_m = hub["is_zt"][ti_d, mem]
            th_zt_cnt[ti_d, kk] = int(np.sum(z_m))
            mem_20 = mem[is_20_j[mem]]
            if len(mem_20) > 0:
                th_20cm_share[ti_d, kk] = float(np.sum(z_m[is_20_j[mem]])) / max(1.0, float(np.sum(z_m)))
                th_c20_peer_zt[ti_d, kk] = int(np.any(hub["is_zt"][ti_d, mem_20]))
            mem_bj = mem[is_bj_j[mem]]
            if len(mem_bj) > 0:
                th_bj_peer_up[ti_d, kk] = int(np.any(ret1[ti_d, mem_bj] >= 0.15))
            # Dragon metrics inside theme
            str_m = hub["zt_streak"][ti_d, mem]
            th_dragon_streak[ti_d, kk] = int(np.max(str_m))
            if ti_d >= 10:
                p10 = ac_ff[ti_d - 10, mem]
                ok10 = np.isfinite(p10) & (p10 > 0) & np.isfinite(ac_ff[ti_d, mem])
                if ok10.any():
                    th_dragon_r10[ti_d, kk] = float(np.max(ac_ff[ti_d, mem][ok10] / p10[ok10] - 1.0))
            hr_m = hub["hr10_pit"][ti_d, mem]
            if np.isfinite(hr_m).any():
                th_dragon_min_hr10[ti_d, kk] = float(np.nanmin(hr_m))
            # wave2 dragon: any member with zt_streak >= 1 and prior 20d zt >= 2 and d_since_pk >= 2
            th_dragon_wave2[ti_d, kk] = int(np.any((str_m >= 2) & (hub["hr10_pit"][ti_d, mem] <= 0.35)))

    th_idx = np.cumprod(1.0 + np.nan_to_num(th_ew_r1, nan=0.0).astype(np.float64), axis=0)
    th_ew_r5[5:] = (th_idx[5:] / np.maximum(th_idx[:-5], 1e-6) - 1.0).astype(np.float32)
    th_zt_3d = pd.DataFrame(th_zt_cnt).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_zt_5d = pd.DataFrame(th_zt_cnt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_hot_days_5d = pd.DataFrame((th_zt_cnt >= 2).astype(np.int16)).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_hot_streak = np.zeros((T, K), dtype=np.int16)
    for ti_d in range(1, T):
        th_hot_streak[ti_d] = np.where(th_zt_cnt[ti_d] >= 2, th_hot_streak[ti_d - 1] + 1, 0)
    for ti_d in range(T):
        ok1 = np.isfinite(th_ew_r1[ti_d])
        if ok1.sum() >= 3:
            th_rk_r1[ti_d, ok1] = pd.Series(th_ew_r1[ti_d, ok1]).rank(pct=True).to_numpy(np.float32)
        ok5 = np.isfinite(th_ew_r5[ti_d])
        if ok5.sum() >= 3:
            th_rk_r5[ti_d, ok5] = pd.Series(th_ew_r5[ti_d, ok5]).rank(pct=True).to_numpy(np.float32)
    del th_idx

    # 5. ZT micro tape (seal time, open board count, seal amt)
    zt_tape_map: dict[tuple[int, int], tuple[float, int, float]] = {}
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    for tdt, sc, snm, fst, sa, obc, rdesc in con_zt.execute(
        "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, open_board_count, reason_desc "
        "FROM zt_micro_tape WHERE trade_date <= ?", (end_cutoff,),
    ):
        jj = _resolve_j(sc)
        ti_z = d2i.get(str(tdt)[:10], -1)
        if jj is None or ti_z < 0:
            continue
        if snm:
            name_events[jj].append((ti_z, str(snm).strip()))
        if rdesc:
            for m in PIONEER_TERM_RE.finditer(str(rdesc)):
                pioneer_first_seen[m.group(1)].append(ti_z)
        zt_tape_map[(ti_z, jj)] = (_parse_hhmm_min(fst), int(obc or 0), float(sa or 0.0))
    con_zt.close()

    # Build strict PIT stock name timeline
    name_tl: dict[int, tuple[np.ndarray, list[str]]] = {}
    for jj, evs in name_events.items():
        evs.sort(key=lambda x: x[0])
        dt_l, nm_l = [], []
        for t_i, nm_s in evs:
            if dt_l and dt_l[-1] == t_i:
                nm_l[-1] = nm_s
            else:
                dt_l.append(t_i)
                nm_l.append(nm_s)
        name_tl[jj] = (np.asarray(dt_l, dtype=np.int32), nm_l)

    # 6. THS Youzi & Clean LHB 5Y (strictly lagged lookups)
    thy = pd.read_parquet(THS_YOUZI_PARQ, columns=["date", "stock_code", "cap_inflow", "org_inflow", "all_inflow", "n_capital_icons"])
    thy["dt"] = thy["date"].astype(str).str[:10]
    thy = thy[thy["dt"] <= end_cutoff].copy()
    ths_by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    thy["c6"] = thy["stock_code"].astype(str).str.zfill(6)
    thy = thy.sort_values(["c6", "dt"])
    for c6, g in thy.groupby("c6", sort=False):
        ths_by_c[str(c6)] = (
            g["dt"].to_numpy(dtype=str),
            g["cap_inflow"].fillna(0.0).to_numpy(np.float32),
            g["org_inflow"].fillna(0.0).to_numpy(np.float32),
            g["n_capital_icons"].fillna(0.0).to_numpy(np.float32),
        )
    del thy

    lhb_acc: dict[tuple[str, str], list[float]] = {}
    pf_lhb = pq.ParquetFile(CLEAN_LHB_PARQ)
    for batch in pf_lhb.iter_batches(batch_size=80_000, columns=["date", "stock_code", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "side"]):
        lb = batch.to_pandas()
        del batch
        lb["dt"] = lb["date"].astype(str).str[:10]
        lb = lb[lb["dt"] <= end_cutoff].copy()
        if lb.empty:
            continue
        lb["c6"] = lb["stock_code"].astype(str).str.zfill(6)
        op = lb["OPERATEDEPT_NAME"].astype(str)
        lb["is_lhasa"] = op.str.contains(RE_LHASA, na=False).astype(np.float32) * lb["BUY"].fillna(0.0)
        lb["is_top_yz"] = (op.str.contains(RE_TOP_YOUZI, na=False) & (lb["side"] == "B")).astype(np.float32)
        lb["is_surf"] = (op.str.contains(RE_DAY_SURF, na=False) & (lb["side"] == "B")).astype(np.float32)
        lb["is_quant_sell"] = (op.str.contains(RE_QUANT, na=False) & (lb["NET"].fillna(0.0) < 0)).astype(np.float32)
        lb["is_org_sell2k"] = (op.str.contains("机构专用", na=False) & (lb["NET"].fillna(0.0) < -2000e4)).astype(np.float32)
        lb["is_org_buy"] = (op.str.contains("机构专用", na=False) & (lb["NET"].fillna(0.0) > 0)).astype(np.float32)
        lb["buy_tot"] = lb["BUY"].fillna(0.0)
        g_b = lb.groupby(["c6", "dt"], as_index=False).agg(
            lhasa_b=("is_lhasa", "sum"), buy_tot=("buy_tot", "sum"),
            top_yz=("is_top_yz", "max"), surf=("is_surf", "max"),
            q_sell=("is_quant_sell", "max"), org_s2k=("is_org_sell2k", "max"), org_b=("is_org_buy", "max"),
        )
        del lb, op
        for r in g_b.itertuples(index=False):
            key = (str(r.c6), str(r.dt))
            cur = lhb_acc.get(key)
            if cur is None:
                lhb_acc[key] = [float(r.lhasa_b), float(r.buy_tot), float(r.top_yz), float(r.surf), float(r.q_sell), float(r.org_s2k), float(r.org_b)]
            else:
                cur[0] += float(r.lhasa_b); cur[1] += float(r.buy_tot)
                if r.top_yz > cur[2]: cur[2] = float(r.top_yz)
                if r.surf > cur[3]: cur[3] = float(r.surf)
                if r.q_sell > cur[4]: cur[4] = float(r.q_sell)
                if r.org_s2k > cur[5]: cur[5] = float(r.org_s2k)
                if r.org_b > cur[6]: cur[6] = float(r.org_b)
        del g_b
        pa.default_memory_pool().release_unused()
    del pf_lhb
    by_c_lhb: dict[str, list[tuple[str, float, float, float, float, float, float]]] = defaultdict(list)
    for (c6, dt_l), v in lhb_acc.items():
        by_c_lhb[c6].append((dt_l, v[0] / max(v[1], 1.0), v[2], v[3], v[4], v[5], v[6]))
    del lhb_acc
    lhb_by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, lst_l in by_c_lhb.items():
        lst_l.sort(key=lambda x: x[0])
        lhb_by_c[c6] = (
            np.array([x[0] for x in lst_l], dtype="<U10"),
            np.array([x[1] for x in lst_l], dtype=np.float32),
            np.array([x[2] for x in lst_l], dtype=np.float32),
            np.array([x[3] for x in lst_l], dtype=np.float32),
            np.array([x[4] for x in lst_l], dtype=np.float32),
            np.array([x[5] for x in lst_l], dtype=np.float32),
            np.array([x[6] for x in lst_l], dtype=np.float32),
        )
    del by_c_lhb
    gc.collect()

    # 7. Top-10 Floating Shareholder Lockup (stream-parsed to avoid 1.2GB json.loads spike!)
    holders: dict[str, list[tuple[str, float]]] = {}
    if HOLDERS_ALL_JSON.exists():
        raw_a = json.loads(HOLDERS_ALL_JSON.read_text(encoding="utf-8"))
        for c6, lst in raw_a.items():
            c6z = str(c6).zfill(6)
            sr = sorted([(str(x[0])[:10], float(x[2])) for x in lst if len(x) >= 3 and "2000-01-01" <= str(x[0])[:10] <= end_cutoff])
            if sr:
                holders[c6z] = sr
        del raw_a
    if HOLDERS_FREE_JSON.exists():
        dec = json.JSONDecoder()
        buf = ""
        eof = False
        with open(HOLDERS_FREE_JSON, encoding="utf-8") as fh:
            pos = 0
            while True:
                if not eof and len(buf) - pos < 1_048_576:
                    chunk = fh.read(2_097_152)
                    if not chunk:
                        eof = True
                    else:
                        buf = buf[pos:] + chunk
                        pos = 0
                while pos < len(buf) and buf[pos] in " \r\n\t,{":
                    pos += 1
                if pos >= len(buf) or buf[pos] == "}":
                    if eof:
                        break
                    continue
                try:
                    c6_key, p1 = dec.raw_decode(buf, pos)
                    while p1 < len(buf) and buf[p1] in " \r\n\t:":
                        p1 += 1
                    lst_val, p2 = dec.raw_decode(buf, p1)
                    pos = p2
                except json.JSONDecodeError:
                    if eof:
                        break
                    chunk = fh.read(2_097_152)
                    if not chunk:
                        eof = True
                    else:
                        buf = buf[pos:] + chunk
                        pos = 0
                    continue
                c6z = str(c6_key).zfill(6)
                by_ed: dict[str, list[Any]] = {}
                for it in lst_val:
                    nd = str(it.get("NOTICE_DATE") or "")[:10]
                    ed = str(it.get("END_DATE") or "")[:10]
                    rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                    if "2000-01-01" <= nd <= end_cutoff and ed and rt > 0:
                        rec = by_ed.setdefault(ed, [nd, 0.0])
                        rec[0] = min(rec[0], nd)
                        rec[1] += rt
                sr_f = sorted([(v[0], min(95.0, v[1])) for v in by_ed.values()])
                if sr_f and (c6z not in holders or sr_f[-1][0] > holders[c6z][-1][0]):
                    holders[c6z] = sr_f
        gc.collect()

    # 8. Margin trading flow (row-group pruned + compact int32/float32 numpy read -> <80 MB peak!)
    j_chunks, dt_chunks, zb_chunks, jm_chunks = [], [], [], []
    pf_mg = pq.ParquetFile(MARGIN_PARQ)
    rg_ids = []
    for rgi in range(pf_mg.num_row_groups):
        rg_meta = pf_mg.metadata.row_group(rgi)
        keep_rg = True
        for ci in range(rg_meta.num_columns):
            col_m = rg_meta.column(ci)
            if col_m.path_in_schema == "pit_avail_date" and col_m.statistics and col_m.statistics.has_min_max:
                if str(col_m.statistics.max)[:10] < "2020-06-01" or str(col_m.statistics.min)[:10] > end_cutoff:
                    keep_rg = False
        if keep_rg:
            rg_ids.append(rgi)
    if rg_ids:
        for batch in pf_mg.iter_batches(batch_size=80_000, row_groups=rg_ids, columns=["pit_avail_date", "code", "rzyezb", "rzjme"]):
            sub_b = batch.filter(pc.and_(pc.greater_equal(batch["pit_avail_date"], "2020-06-01"), pc.less_equal(batch["pit_avail_date"], end_cutoff)))
            del batch
            if sub_b.num_rows == 0:
                continue
            cs_arr = sub_b["code"].to_numpy(zero_copy_only=False)
            ds_arr = sub_b["pit_avail_date"].to_numpy(zero_copy_only=False)
            zb_arr = np.nan_to_num(sub_b["rzyezb"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
            jm_arr = np.nan_to_num(sub_b["rzjme"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
            del sub_b
            jj_l = np.fromiter((c2j.get(str(c)[:6].zfill(6), -1) for c in cs_arr), dtype=np.int32, count=len(cs_arr))
            keep = jj_l >= 0
            if keep.any():
                ds_k = ds_arr[keep]
                dt_k = np.fromiter((int(str(d)[:4] + str(d)[5:7] + str(d)[8:10]) for d in ds_k), dtype=np.int32, count=len(ds_k))
                j_chunks.append(jj_l[keep])
                dt_chunks.append(dt_k)
                zb_chunks.append(zb_arr[keep])
                jm_chunks.append(jm_arr[keep])
        pa.default_memory_pool().release_unused()
    del pf_mg
    mg_by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if j_chunks:
        j_all = np.concatenate(j_chunks); del j_chunks
        dt_all = np.concatenate(dt_chunks); del dt_chunks
        zb_all = np.concatenate(zb_chunks); del zb_chunks
        jm_all = np.concatenate(jm_chunks); del jm_chunks
        ord_i = np.lexsort((dt_all, j_all))
        j_s, dt_s, zb_s, jm_s = j_all[ord_i], dt_all[ord_i], zb_all[ord_i], jm_all[ord_i]
        del j_all, dt_all, zb_all, jm_all, ord_i
        brk = np.flatnonzero(j_s[1:] != j_s[:-1]) + 1
        starts, ends = np.r_[0, brk], np.r_[brk, len(j_s)]
        for st, en in zip(starts, ends):
            mg_by_c[str(codes[int(j_s[st])])] = (dt_s[st:en].copy(), zb_s[st:en].copy(), jm_s[st:en].copy())
        del j_s, dt_s, zb_s, jm_s
    gc.collect()

    # 9. ETF daily map
    etf_df = pd.read_parquet(ETF_PARQ, columns=["dt", "code", "close_qfq", "prev_close_qfq", "etf_ret_5d", "etf_open_pct", "etf_open_ex_1000"])
    etf_df = etf_df[etf_df["dt"] <= end_cutoff].copy()
    etf_df["ret1"] = etf_df["close_qfq"] / np.maximum(etf_df["prev_close_qfq"], 1e-6) - 1.0
    etf_map = {
        (str(r.dt), str(r.code)): (float(r.ret1), float(r.etf_ret_5d), float(r.etf_open_pct), float(r.etf_open_ex_1000))
        for r in etf_df.itertuples(index=False)
    }
    del etf_df

    # 10. Non-financial CNINFO notices (order/buyback/MA/tech vs reduce/law) & RD051 self memory precomputation
    cn_ord, cn_buy, cn_ma, cn_tech, cn_red, cn_law = [defaultdict(list) for _ in range(6)]
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for sc, pub, tit in con_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2020-06-01' AND substr(pub_datetime_cst,1,10) <= ?", (end_cutoff,)):
        c6 = str(sc or "").zfill(6)
        if not pub:
            continue
        p_s, t_s = str(pub)[:19], str(tit or "")
        if RE_CN_ORDER.search(t_s): cn_ord[c6].append(p_s)
        if RE_CN_BUYBACK.search(t_s): cn_buy[c6].append(p_s)
        if RE_CN_MA.search(t_s): cn_ma[c6].append(p_s)
        if RE_CN_TECH.search(t_s): cn_tech[c6].append(p_s)
        if RE_CN_REDUCE.search(t_s): cn_red[c6].append(p_s)
        if RE_CN_LAW.search(t_s): cn_law[c6].append(p_s)
    con_cn.close()

    def _sdict(mp: dict[str, list[str]]) -> dict[str, np.ndarray]:
        return {k: np.array(sorted(set(v)), dtype=str) for k, v in mp.items()}

    # Community & Xueqiu counts aggregated inside SQLite into compact uint16 (T, N) matrices (63 MB total)
    xq_mat = np.zeros((T, N), dtype=np.uint16)
    gb_mat = np.zeros((T, N), dtype=np.uint16)
    tgb_mat = np.zeros((T, N), dtype=np.uint16)

    def _add_mat(mat: np.ndarray, c6_raw: Any, dt_raw: Any, cnt: int) -> None:
        jj = _resolve_j(str(c6_raw or "")[-6:])
        ti_p = d2i.get(str(dt_raw)[:10], -1)
        if jj is not None and ti_p >= 0:
            mat[ti_p, jj] = min(65535, int(mat[ti_p, jj]) + int(cnt))

    con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    con_xg.execute("PRAGMA cache_size = -8000")
    con_xg.execute("PRAGMA temp_store = FILE")
    for sym, dt_s, cnt in con_xg.execute(
        "SELECT symbol, substr(created_time_str,1,10) AS d, COUNT(*) FROM xueqiu_posts "
        "WHERE created_time_str >= '2020-07-01' AND substr(created_time_str,1,10) <= ? "
        "AND substr(created_time_str,12,8) <= '15:00:00' GROUP BY 1, 2",
        (end_cutoff,),
    ):
        _add_mat(xq_mat, sym, dt_s, cnt)
    for sc, dt_s, cnt in con_xg.execute(
        "SELECT sec_code, CASE WHEN pub_time IS NOT NULL AND length(pub_time)>=10 THEN substr(pub_time,1,10) ELSE d1_date END AS d, COUNT(*) "
        "FROM guba_posts WHERE d1_date >= '2020-07-01' AND d1_date <= ? "
        "AND (pub_time IS NULL OR length(pub_time)<19 OR substr(pub_time,12,8) <= '15:00:00') GROUP BY 1, 2",
        (end_cutoff,),
    ):
        if str(dt_s) <= end_cutoff:
            _add_mat(gb_mat, sc, dt_s, cnt)
    con_xg.close()

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    con_cm.execute("PRAGMA cache_size = -8000")
    con_cm.execute("PRAGMA temp_store = FILE")
    for src, sym, ds_p, cnt in con_cm.execute(
        "SELECT source, symbol, substr(pub_datetime_cst,1,10) AS d, COUNT(*) FROM community_posts "
        "WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst,1,10) <= ? "
        "AND substr(pub_datetime_cst,12,8) <= '15:00:00' GROUP BY 1, 2, 3",
        (end_cutoff,),
    ):
        if src == "xueqiu" and ds_p >= "2026-11-14":
            _add_mat(xq_mat, sym, ds_p, cnt)
        elif src in ("eastmoney_guba", "guba") and (("2024-03-05" <= ds_p <= "2026-10-29") or (ds_p >= "2026-11-11")):
            _add_mat(gb_mat, sym, ds_p, cnt)
        elif src in ("taoguba", "jiuyangongshe"):
            _add_mat(tgb_mat, sym, ds_p, cnt)
    con_cm.close()

    # Subtheme heat map from pit_flash_ir_industry_heat
    subheat_map: dict[tuple[str, str], tuple[float, float]] = {}
    hdf = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "heat_z_20d", "mainline_20d_z120"])
    hdf = hdf[(hdf["theme_layer"] == "SUB_THEME") & (hdf["trade_date"].astype(str).str[:10] <= end_cutoff)]
    for r in hdf.itertuples(index=False):
        subheat_map[(str(r.trade_date)[:10], str(r.theme_name))] = (
            float(r.heat_z_20d) if pd.notna(r.heat_z_20d) else 0.0,
            float(r.mainline_20d_z120) if pd.notna(r.mainline_20d_z120) else 0.0,
        )
    del hdf
    pa.default_memory_pool().release_unused()
    gc.collect()

    print(f"[_zflib_alt_themes] Built alt/theme/LHB/KPL ctx in {time.time()-t0:.1f}s (K={K} themes, cutoff={end_cutoff})")
    return {
        "themes": themes, "th2k": th2k, "theme_avail_ti": theme_avail_ti,
        "th_ew_r1": th_ew_r1, "th_ew_r5": th_ew_r5, "th_rk_r1": th_rk_r1, "th_rk_r5": th_rk_r5,
        "th_zt_cnt": th_zt_cnt, "th_zt_3d": th_zt_3d, "th_zt_5d": th_zt_5d,
        "th_hot_days_5d": th_hot_days_5d, "th_hot_streak": th_hot_streak,
        "th_20cm_share": th_20cm_share, "th_c20_peer_zt": th_c20_peer_zt, "th_bj_peer_up": th_bj_peer_up,
        "th_dragon_streak": th_dragon_streak, "th_dragon_r10": th_dragon_r10,
        "th_dragon_min_hr10": th_dragon_min_hr10, "th_dragon_wave2": th_dragon_wave2,
        "stk_elo": stk_elo, "stk_kpl_rk": stk_kpl_rk,
        "stk_dying_pulse": stk_dying_pulse, "kpl_in_5d": kpl_in_5d, "kpl_in_20d": kpl_in_20d,
        "kpl_fa_ti_by_j": {k: np.array(sorted(v), np.int32) for k, v in kpl_fa_ti_by_j.items()},
        "kpl_em_ti_by_j": {k: np.array(sorted(v), np.int32) for k, v in kpl_em_ti_by_j.items()},
        "ir_pos_dts": _sdict(ir_pos_dts), "ir_den_dts": _sdict(ir_den_dts), "ir_surv_dts": _sdict(ir_surv_dts),
        "zt_tape_map": zt_tape_map, "name_tl": name_tl,
        "ths_by_c": ths_by_c, "lhb_by_c": lhb_by_c, "holders": holders, "mg_by_c": mg_by_c, "etf_map": etf_map,
        "cn_ord": _sdict(cn_ord), "cn_buy": _sdict(cn_buy), "cn_ma": _sdict(cn_ma),
        "cn_tech": _sdict(cn_tech), "cn_red": _sdict(cn_red), "cn_law": _sdict(cn_law),
        "xq_mat": xq_mat, "gb_mat": gb_mat, "tgb_mat": tgb_mat,
        "subheat_map": subheat_map, "csrc_hardtech": CSRC_HARDTECH_PFX, "csrc_outsider": CSRC_OUTSIDER_PFX,
    }


def get_pit_name(alt: dict[str, Any], ti: int, j: int, fallback: str = "") -> str:
    tl = alt["name_tl"].get(j)
    if tl is None:
        return fallback
    tis, nms = tl
    idx = int(np.searchsorted(tis, ti, side="right")) - 1
    return nms[idx] if idx >= 0 else fallback

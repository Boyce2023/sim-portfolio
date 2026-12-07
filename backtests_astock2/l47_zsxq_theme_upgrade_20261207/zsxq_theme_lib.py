#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""zsxq_theme_lib.py — Clean 60-subtheme concept dictionary, US-chain & policy-domain mappings.

Strictly zero yfinance (D12). Uses ONLY concept/product/supply-chain keywords (no peer company names).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
TD_DIR = ROOT / "sim-portfolio/backtests_astock2/v4_wave0_data_builders"
for _p in (str(V3_DIR), str(TD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l41_theme_taxonomy as tax  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402

SUB_THEME_IDS: tuple[str, ...] = tax.SUB_THEME_IDS
SUB_TO_IDX: dict[str, int] = {tid: i for i, tid in enumerate(SUB_THEME_IDS)}
SUB_NAMES: dict[str, str] = {tid: nm for tid, nm, _, _ in td.SUB_THEME_DEFS}

# Canonical 60 SUB_THEME -> 10-bucket US_CHAINS (0..9, -1 for domestic-only)
SUB_TO_US_CID: dict[str, int] = {
    "SUB_OPTICAL_CPO": 0,
    "SUB_LIQUID_COOLING_DC_POWER": 0,
    "SUB_AI_CHIP_COMPUTE": 0,
    "SUB_HIGHSPEED_CONNECT_COPPER": 0,
    "SUB_AI_AGENT_SAAS": 0,
    "SUB_FIBER_LASER_COMM": 0,
    "SUB_HUAWEI_ECO": 0,
    "SUB_DATA_ELEMENT_DIGITAL": 0,
    "SUB_CYBERSEC_XINCHUANG": 0,
    "SUB_SEMI_EQUIP_MAT": 1,
    "SUB_MEMORY_CHIP": 1,
    "SUB_IC_DESIGN_SIC": 1,
    "SUB_PCB_CCL": 1,
    "SUB_MLCC_PASSIVE": 1,
    "SUB_HUMANOID_ROBOT": 2,
    "SUB_ENERGY_STORAGE_GRID": 2,
    "SUB_CNC_AUTOMATION": 2,
    "SUB_RAIL_MACHINERY": 2,
    "SUB_NUCLEAR_FUSION": 2,
    "SUB_EV_OEM": 3,
    "SUB_AUTO_DRIVING": 3,
    "SUB_AUTO_PARTS": 3,
    "SUB_LITHIUM_BATTERY": 3,
    "SUB_SOLID_STATE_BATTERY": 3,
    "SUB_SOLAR_PV": 3,
    "SUB_WIND_POWER": 3,
    "SUB_HYDROGEN_GREEN_FUEL": 3,
    "SUB_CONSUMER_ELEC_APPLE": 4,
    "SUB_INNOVATIVE_PHARMA": 5,
    "SUB_CXO_LIFE_SCI": 5,
    "SUB_TCM_PHARMA_RETAIL": 5,
    "SUB_MEDTECH_SERVICE": 5,
    "SUB_GOLD_PRECIOUS": 6,
    "SUB_COMMERCIAL_SPACE": 7,
    "SUB_LOW_ALTITUDE_EVTOL": 7,
    "SUB_DEFENSE_AERO": 7,
    "SUB_COPPER_ALUMINUM": 8,
    "SUB_RAREEARTH_MINOR_METAL": 8,
    "SUB_OIL_GAS": 9,
    "SUB_COAL_THERMAL": 9,
    "SUB_CHEMICAL_CYCLICAL": 9,
}

# Canonical 60 SUB_THEME -> Policy Domains
SUB_TO_DOMAINS: dict[str, tuple[str, ...]] = {
    "SUB_OPTICAL_CPO": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_LIQUID_COOLING_DC_POWER": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_AI_CHIP_COMPUTE": ("AI_OPTICAL", "SEMI", "BROAD_TECH"),
    "SUB_HIGHSPEED_CONNECT_COPPER": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_AI_AGENT_SAAS": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_FIBER_LASER_COMM": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_HUAWEI_ECO": ("AI_OPTICAL", "SEMI", "BROAD_TECH"),
    "SUB_DATA_ELEMENT_DIGITAL": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_CYBERSEC_XINCHUANG": ("AI_OPTICAL", "BROAD_TECH"),
    "SUB_QUANTUM_BCI": ("AI_OPTICAL", "PHARMA_BIO", "BROAD_TECH"),
    "SUB_PCB_CCL": ("SEMI", "BROAD_TECH"),
    "SUB_MLCC_PASSIVE": ("SEMI", "BROAD_TECH"),
    "SUB_SEMI_EQUIP_MAT": ("SEMI", "BROAD_TECH"),
    "SUB_MEMORY_CHIP": ("SEMI", "BROAD_TECH"),
    "SUB_IC_DESIGN_SIC": ("SEMI", "BROAD_TECH"),
    "SUB_HUMANOID_ROBOT": ("ROBOT_IND", "BROAD_TECH"),
    "SUB_CNC_AUTOMATION": ("ROBOT_IND", "BROAD_TECH"),
    "SUB_RAIL_MACHINERY": ("ROBOT_IND", "SOE_INFRA_RES"),
    "SUB_COMMERCIAL_SPACE": ("AERO_LOWALT", "BROAD_TECH"),
    "SUB_LOW_ALTITUDE_EVTOL": ("AERO_LOWALT", "BROAD_TECH"),
    "SUB_DEFENSE_AERO": ("AERO_LOWALT", "BROAD_TECH"),
    "SUB_EV_OEM": ("NEV_BATTERY",),
    "SUB_AUTO_DRIVING": ("NEV_BATTERY", "BROAD_TECH"),
    "SUB_AUTO_PARTS": ("NEV_BATTERY",),
    "SUB_LITHIUM_BATTERY": ("NEV_BATTERY",),
    "SUB_SOLID_STATE_BATTERY": ("NEV_BATTERY", "BROAD_TECH"),
    "SUB_ENERGY_STORAGE_GRID": ("NEV_BATTERY",),
    "SUB_SOLAR_PV": ("NEV_BATTERY",),
    "SUB_WIND_POWER": ("NEV_BATTERY",),
    "SUB_NUCLEAR_FUSION": ("NEV_BATTERY", "BROAD_TECH"),
    "SUB_HYDROGEN_GREEN_FUEL": ("NEV_BATTERY",),
    "SUB_INNOVATIVE_PHARMA": ("PHARMA_BIO",),
    "SUB_CXO_LIFE_SCI": ("PHARMA_BIO",),
    "SUB_TCM_PHARMA_RETAIL": ("PHARMA_BIO",),
    "SUB_MEDTECH_SERVICE": ("PHARMA_BIO",),
    "SUB_GOLD_PRECIOUS": ("SOE_INFRA_RES",),
    "SUB_COPPER_ALUMINUM": ("SOE_INFRA_RES",),
    "SUB_RAREEARTH_MINOR_METAL": ("SOE_INFRA_RES",),
    "SUB_OIL_GAS": ("SOE_INFRA_RES",),
    "SUB_COAL_THERMAL": ("SOE_INFRA_RES",),
    "SUB_CHEMICAL_CYCLICAL": ("SOE_INFRA_RES",),
    "SUB_BANK_HIGH_DIVIDEND": ("SOE_INFRA_RES",),
    "SUB_INFRA_CEMENT": ("SOE_INFRA_RES",),
    "SUB_SHIPPING_EXPORT": ("SOE_INFRA_RES",),
    "SUB_BROKER_FINTECH": ("BROKER_FINTECH",),
    "SUB_INSURANCE": ("BROKER_FINTECH",),
    "SUB_SOE_MA": ("MA_RESTRUCT", "SOE_INFRA_RES"),
    "SUB_BAIJIU": ("CONS_SERVICE_RE",),
    "SUB_FOOD_BEV_NEWCONSUME": ("CONS_SERVICE_RE",),
    "SUB_REAL_ESTATE": ("CONS_SERVICE_RE",),
    "SUB_TRAVEL_AVIATION": ("CONS_SERVICE_RE",),
    "SUB_APPAREL_HOME_APPLIANCE": ("CONS_SERVICE_RE",),
    "SUB_EDUCATION": ("CONS_SERVICE_RE",),
    "SUB_GAMING_MEDIA": ("AI_OPTICAL",),
}

# Generic machinery/auto/chem/materials SW2s where cross-industry ZSXQ theme overrides SW2 US bucket
GENERIC_OVERRIDE_SW2: frozenset[str] = frozenset({
    "通用设备", "专用设备", "自动化设备", "工程机械", "电机Ⅱ", "电网设备", "电力",
    "汽车零部件", "乘用车", "商用车",
    "化学原料", "农化制品", "电子化学品Ⅱ", "其他电子Ⅱ",
    "其他电源设备Ⅱ", "消费电子", "光学光电子",
})

EXTRA_PEER_NAMES: frozenset[str] = frozenset({
    "三花智控", "拓普集团", "中际旭创", "新易盛", "天孚通信", "胜宏科技", "沪电股份", "工业富联", "寒武纪", "海光信息",
    "北方华创", "中微公司", "宁德时代", "比亚迪", "阳光电源", "隆基绿能", "通威股份", "药明康德", "恒瑞医药", "迈瑞医疗",
    "贵州茅台", "五粮液", "牧原股份", "中信证券", "东方财富", "中国平安", "紫金矿业", "洛阳钼业", "万华化学", "立讯精密",
    "歌尔股份", "蓝思科技", "英维克", "麦格米特", "欧陆通", "源杰科技", "太辰光", "生益科技", "深南电路", "兆易创新",
    "长鑫存储", "长江存储", "中芯国际", "华虹公司", "三环集团", "顺络电子", "汇川技术", "绿的谐波", "鸣志电器", "伯特利",
    "德赛西威", "赛力斯", "理想汽车", "蔚来汽车", "小鹏汽车", "长安汽车", "长城汽车", "吉利汽车", "上汽集团", "广汽集团",
    "江淮汽车", "宇通客车", "小米汽车", "问界", "鸿蒙智行", "礼来", "诺和诺德", "美光科技", "海力士",
    "中国卫星", "中国卫通", "航天电子", "亿航智能", "万丰奥威", "中航沈飞", "航发动力", "中国船舶", "清陶能源", "卫蓝新能源",
    "当升科技", "容百科技", "国电南瑞", "特变电工", "思源电气", "东方电缆", "中天科技", "亨通光电", "长飞光纤", "中国核电",
    "中国广核", "中国石油", "中国海油", "中国石化", "中国神华", "陕西煤业", "山东黄金", "赤峰黄金", "北方稀土", "中国稀土",
    "金力永磁", "巨化股份", "中复神鹰", "光威复材", "百济神州", "信达生物", "康方生物", "联影医疗", "片仔癀", "云南白药",
    "伊利股份", "东鹏饮料", "泡泡玛特", "名创优品", "海天味业", "温氏股份", "招商银行", "工商银行", "建设银行", "农业银行",
    "中国银行", "保利发展", "万科A", "招商蛇口", "海螺水泥", "中国建筑", "中远海控", "中国中免", "美的集团", "格力电器",
    "海尔智家", "石头科技", "科沃斯", "三七互娱", "光线传媒", "分众传媒", "福耀玻璃", "国盾量子", "金山办公", "科大讯飞",
    "顺丰控股", "圆通速递", "申通快递", "韵达股份", "中通快递", "极兔速递", "中公教育", "学大教育", "伟明环保", "格林美",
    "沃尔核材", "神宇股份", "鼎通科技", "瑞可达", "锐捷网络", "盛科通信", "紫光股份", "中兴通讯", "浪潮信息", "中科曙光",
})

OVERRIDES_REPLACE: dict[str, list[str]] = {
    "SUB_GOLD_PRECIOUS": [
        "RAW:黄金(?!周|时代|时段|时间|法则|分割|期|交叉|赛道|十年|发展)",
        "RAW:(?<!真金)白银(?!时代)",
        "金价", "现货黄金", "黄金期货", "伦敦金", "COMEX黄金", "沪金", "央行购金", "黄金股", "矿产金", "合质金",
        "银价", "现货白银", "沪银", "贵金属",
    ],
    "SUB_OIL_GAS": [
        "原油", "布伦特原油", "WTI原油", "国际油价", "石油开采", "页岩油", "海上油气", "石油石化", "石油炼化",
        "油服", "钻井平台", "油气开采", "煤化工", "OPEC", "欧佩克", "液化天然气", "LNG接收站", "天然气开采",
    ],
    "SUB_AI_AGENT_SAAS": [
        "AI应用", "AIGC", "生成式AI", "多模态", "Sora", "AI Agent", "智能体", "ChatGPT", "DeepSeek", "Claude",
        "GPT-4", "GPT-5", "AI语料", "AI搜索", "AI编程", "AI办公", "AI营销", "AI医疗", "智能客服",
        "办公软件", "ERP软件", "工业软件", "人工智能软件", "RAW:(?<!机器人)(?<!具身)(?<!VLA)大模型",
    ],
}

EXTRA_CONCEPTS: dict[str, list[str]] = {
    "SUB_OPTICAL_CPO": ["TOSA", "ROSA", "NPO", "MPO", "MT插芯", "FAU", "光互连", "光器件", "硅光模块", "光芯片", "光模块测试"],
    "SUB_PCB_CCL": ["M7", "M8", "M9", "Q布", "Low-Dk", "低介电", "PCB铜箔", "HVLP", "RTF铜箔", "高速板"],
    "SUB_LIQUID_COOLING_DC_POWER": [
        "燃气轮机", "燃机", "燃气发动机", "燃气发电机", "固态变压器", "HVDC", "800V直流", "算力电源", "AI电源",
        "冷板", "快接头", "液冷板", "液冷散热", "数据中心液冷", "服务器液冷", "机房液冷",
        "柴油发电机", "柴发", "BBU", "超级电容",
    ],
    "SUB_AI_CHIP_COMPUTE": ["AI算力", "算力基建", "算力设备", "超节点", "GB200", "GB300", "Blackwell", "Rubin", "NVLink", "ASIC"],
    "SUB_SEMI_EQUIP_MAT": ["量测设备", "检测设备", "光刻", "刻蚀", "薄膜沉积", "晶圆清洗", "键合设备", "Hybrid Bonding", "混合键合"],
    "SUB_MEMORY_CHIP": ["HBM2", "HBM3", "HBM3E", "HBM4", "NAND Flash", "利基存储", "磁电存储", "企业级SSD"],
    "SUB_HUMANOID_ROBOT": [
        "行星滚柱丝杠", "滚柱丝杠", "滚珠丝杠", "丝杠", "灵巧手", "空心杯电机", "无框力矩电机",
        "六维力传感器", "力传感器", "触觉传感器", "电子皮肤", "物理AI", "Physical AI",
        "具身智能", "人形机器人", "Optimus", "宇树", "智元", "Figure", "关节模组", "执行器",
    ],
    "SUB_COMMERCIAL_SPACE": [
        "商业航天", "卫星互联网", "低轨卫星", "星网", "千帆星座", "GW星座", "可回收火箭", "液体火箭",
        "火箭发射", "卫星通信", "卫星制造", "手机直连卫星", "星链", "Starlink", "SpaceX", "太空算力",
    ],
    "SUB_NUCLEAR_FUSION": ["可控核聚变", "核聚变", "聚变堆", "托卡马克", "人造太阳", "超导磁体", "ITER", "核电", "SMR", "小型堆"],
    "SUB_SOLID_STATE_BATTERY": ["固态电池", "全固态", "半固态", "固态电解质", "硫化物电解质", "氧化物电解质", "硫化锂", "干法电极", "钠离子电池", "钠电池"],
    "SUB_ENERGY_STORAGE_GRID": ["大储", "户储", "工商业储能", "构网型储能", "储能变流器", "特高压", "柔性直流", "柔直", "电网出海", "变压器", "开关柜", "虚拟电厂", "SST", "固态变压器"],
    "SUB_SOLAR_PV": ["RAW:(?<!太空)光伏(?!级)", "钙钛矿", "BC电池", "TOPCon", "HJT", "异质结", "硅料", "硅片", "光伏组件", "光伏胶膜", "光伏银浆", "少银", "无银", "铜浆"],
    "SUB_AUTO_DRIVING": ["智驾", "高阶智驾", "自动驾驶", "FSD", "NOA", "激光雷达", "线控底盘", "Robotaxi", "域控制器"],
    "SUB_CONSUMER_ELEC_APPLE": ["AI眼镜", "智能眼镜", "MR头显", "XR", "折叠屏", "果链", "端侧AI", "AI手机", "AIPC", "AI PC", "液态金属"],
}

BAD_GENERIC: frozenset[str] = frozenset({
    "黄金", "白银", "华为", "特斯拉", "Tesla", "苹果", "Apple", "热管理", "通信",
    "机器视觉", "工业机器人", "天然气", "原油", "石油", "大模型", "出口管制", "机器人", "MR", "光伏",
})


def build_concept_regex_map() -> dict[str, re.Pattern]:
    """Compile clean concept regexes for all 60 SUB_THEME_IDS (excluding stock names)."""
    csrc = pd.read_csv(DATA_DIR / "csrc_industry_pit_clean.csv")
    stock_names = set(
        csrc["code_name"].astype(str).str.replace(r"^(?:\*?ST|PT|N|C|XD|XR|DR)", "", regex=True).str.strip()
    )
    exclude_names = stock_names | EXTRA_PEER_NAMES
    sub_terms: dict[str, list[str]] = {}
    for tid, _, _, raw_terms in td.SUB_THEME_DEFS:
        if tid in OVERRIDES_REPLACE:
            sub_terms[tid] = list(OVERRIDES_REPLACE[tid])
            continue
        merged: list[str] = []
        for t in raw_terms + tax.MAINOP_STRICT_TERMS.get(tid, []) + EXTRA_CONCEPTS.get(tid, []):
            if t in exclude_names or t in BAD_GENERIC:
                continue
            if t not in merged:
                merged.append(t)
        sub_terms[tid] = merged
    return td.compile_keyword_map(sub_terms)


def map_us_cid_with_zsxq(
    sw2: str,
    best_sub_id: str,
    kpl_plate: str,
    zsxq_primary_sub: str = "",
    base_map_fn=None,
) -> int:
    """Resolve 10-bucket US_CID using ZSXQ primary/best_sub when SW2 is unmapped or generic."""
    s2 = str(sw2 or "")
    z_sub = str(zsxq_primary_sub or "")
    b_sub = str(best_sub_id or "")

    # 1. If SW2 is unmapped or generic machinery/auto/chem/materials, prefer active ZSXQ primary sub or SUB_* id
    base_cid = base_map_fn(s2, "", "") if base_map_fn is not None else tax.map_sw2_to_us_cid(s2, "", "")
    if (base_cid < 0) or (s2 in GENERIC_OVERRIDE_SW2):
        if z_sub in SUB_TO_US_CID:
            return int(SUB_TO_US_CID[z_sub])
        if b_sub in SUB_TO_US_CID:
            return int(SUB_TO_US_CID[b_sub])

    if base_cid >= 0:
        return int(base_cid)
    if b_sub in SUB_TO_US_CID:
        return int(SUB_TO_US_CID[b_sub])
    return int(base_map_fn(s2, b_sub, kpl_plate) if base_map_fn is not None else tax.map_sw2_to_us_cid(s2, b_sub, kpl_plate))


def classify_domains_with_zsxq(
    sw2: str,
    best_sub_id: str,
    kpl_plate: str,
    zsxq_subs: list[str] | tuple[str, ...] = (),
) -> set[str]:
    """Classify policy domains combining SW2, best_sub, KPL plate, and active ZSXQ sub-themes."""
    doms = tax.classify_stock_domains(sw2, best_sub_id, kpl_plate)
    for sid in (best_sub_id, *zsxq_subs):
        for d in SUB_TO_DOMAINS.get(str(sid or ""), ()):
            doms.add(d)
    if any(d in doms for d in ("SEMI", "AI_OPTICAL", "ROBOT_IND", "AERO_LOWALT")):
        doms.add("BROAD_TECH")
    return doms


# Tight Sibling Family Merge Table (3 mother concepts + remaining singletons = 56 canonical families)
FAM_MERGE_GROUPS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "FAM_OPTICAL_INTERCONNECT": ("SUB_OPTICAL_CPO", "光通信/CPO/NPO/光纤/铜连接", ("SUB_OPTICAL_CPO", "SUB_FIBER_LASER_COMM", "SUB_HIGHSPEED_CONNECT_COPPER")),
    "FAM_BATTERY_SOLID": ("SUB_LITHIUM_BATTERY", "锂电与固态电池", ("SUB_LITHIUM_BATTERY", "SUB_SOLID_STATE_BATTERY")),
    "FAM_PHARMA_CXO": ("SUB_INNOVATIVE_PHARMA", "创新药与CXO", ("SUB_INNOVATIVE_PHARMA", "SUB_CXO_LIFE_SCI")),
}

SUB_TO_FAM: dict[str, str] = {}
FAM_TO_ANCHOR: dict[str, str] = {}
FAM_TO_MEMBERS: dict[str, tuple[str, ...]] = {}
FAM_NAMES: dict[str, str] = {}
for _fid, (_anc, _fnm, _mbs) in FAM_MERGE_GROUPS.items():
    FAM_TO_ANCHOR[_fid] = _anc
    FAM_TO_MEMBERS[_fid] = _mbs
    FAM_NAMES[_fid] = _fnm
    for _m in _mbs:
        SUB_TO_FAM[_m] = _fid
for _tid in SUB_THEME_IDS:
    if _tid not in SUB_TO_FAM:
        SUB_TO_FAM[_tid] = _tid
        FAM_TO_ANCHOR[_tid] = _tid
        FAM_TO_MEMBERS[_tid] = (_tid,)
        FAM_NAMES[_tid] = SUB_NAMES[_tid]
FAM_IDS: tuple[str, ...] = tuple(dict.fromkeys(SUB_TO_FAM[s] for s in SUB_THEME_IDS))
FAM_TO_IDX: dict[str, int] = {fid: i for i, fid in enumerate(FAM_IDS)}

FAM_NOTE_LABELS: dict[str, str] = {
    "FAM_OPTICAL_INTERCONNECT": "光互联",
    "FAM_BATTERY_SOLID": "锂电固态",
    "FAM_PHARMA_CXO": "创新药CXO",
}
SUB_BRANCH_SHORT: dict[str, str] = {
    "SUB_OPTICAL_CPO": "光模块CPO",
    "SUB_FIBER_LASER_COMM": "光纤激光",
    "SUB_HIGHSPEED_CONNECT_COPPER": "高速铜连",
    "SUB_LITHIUM_BATTERY": "锂电池",
    "SUB_SOLID_STATE_BATTERY": "固态电池",
    "SUB_INNOVATIVE_PHARMA": "创新药",
    "SUB_CXO_LIFE_SCI": "CXO研发",
}


def load_stock_name_aliases() -> dict[str, tuple[str, ...]]:
    """Build code6 -> sorted stock-name aliases from master + CSRC historical PIT names."""
    name_sets: dict[str, set[str]] = {}
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "name"])
    for c, n in zip(tm["code6"].astype(str), tm["name"].astype(str)):
        c6, nm = c.zfill(6), n.strip()
        if nm and nm != "nan":
            name_sets.setdefault(c6, set()).add(nm)
    cs = pd.read_csv(DATA_DIR / "csrc_industry_pit_clean.csv", usecols=["sec_code", "code_name"], dtype=str)
    for c, n in zip(cs["sec_code"].astype(str), cs["code_name"].astype(str)):
        c6, nm = c.zfill(6), n.strip()
        if nm and nm != "nan":
            name_sets.setdefault(c6, set()).add(nm)

    out: dict[str, tuple[str, ...]] = {}
    for c6, nms in name_sets.items():
        al: set[str] = set()
        for nm in nms:
            s = nm.replace(" ", "")
            al.add(s)
            s2 = re.sub(r"^(?:\*?ST|PT|N|C|XD|XR|DR)", "", s)
            if s2:
                al.add(s2)
            if len(s) >= 3 and s[-1] in ("A", "B"):
                al.add(s[:-1])
        out[c6] = tuple(sorted((x for x in al if len(x) >= 2), key=len, reverse=True))
    return out


def order_tickers_by_mention(
    tks: list[str],
    full_text: str,
    stripped_text: str,
    alias_map: dict[str, tuple[str, ...]],
) -> list[str]:
    """Restore exact first-mention order inside post text (since pit_listed_tickers is code6-sorted)."""
    if len(tks) <= 1:
        return tks
    src = full_text if len(full_text) >= len(stripped_text) else stripped_text
    scored: list[tuple[int, int, str]] = []
    for idx, c6 in enumerate(tks):
        p = src.find(c6)
        best = p if p >= 0 else 10**9
        for al in alias_map.get(c6, ()):
            pa = src.find(al)
            if 0 <= pa < best:
                best = pa
        scored.append((best if best < 10**9 else 10**9 + idx, idx, c6))
    scored.sort()
    return [x[2] for x in scored]


def format_sub_branch_note(fid: str, lead_pos_share: float, sub_counts: dict[str, int]) -> str:
    """Format concise mother-mainline + orthodoxy + objective sub-branch weight breakdown."""
    lbl = FAM_NOTE_LABELS.get(fid, FAM_NAMES.get(fid, fid))
    ortho_pct = int(round(lead_pos_share * 100.0))
    items = [(k, v) for k, v in sub_counts.items() if v > 0]
    if not items:
        return f"{lbl}[正统度{ortho_pct}%]"
    tot = sum(v for _, v in items)
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    parts = [
        f"{SUB_BRANCH_SHORT.get(k, SUB_NAMES.get(k, k))} {int(round(v / tot * 100.0))}%"
        for k, v in items
    ]
    return f"{lbl}[正统度{ortho_pct}%]: " + " / ".join(parts)

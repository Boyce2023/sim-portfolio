#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_themes.py
Canonical theme/mainline ontology, strict PIT BJ 43/83/87->920xxx code resolver,
and strictly causal stock-to-theme / new-addition event builders.
Zero a_concept_live_snapshot. All SQLite strictly ?mode=ro.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
CONCEPT_BIZ_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"

# Exclude non-thematic meta/style KPL plates and IR tags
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

# Canonical themes: (kpl_exact_or_sub_set, ir_exact_set, mainop_irqa_regex, heat_subtheme_list)
CANONICAL_THEMES: dict[str, dict[str, Any]] = {
    "芯片半导体": {
        "kpl": {"芯片", "半导体", "芯片概念", "光刻机", "光刻胶", "存储芯片", "第三代半导体", "碳化硅", "先进封装", "Chiplet", "国产芯片"},
        "ir": {"光刻胶", "光刻机", "第三代半导体", "碳化硅", "氮化镓", "IGBT", "芯片封测", "EDA", "中芯国际", "中芯国际概念", "大基金二期", "电子气体"},
        "rx": r"(?:半导体|芯片|集成电路|晶圆|光刻|封测|封装测试|碳化硅|氮化镓|IGBT|存储芯片|DRAM|NAND|HBM|EDA|硅片|光刻胶|抛光液|电子特气)",
        "heat": ["半导体设备材料与光刻", "存储芯片", "模拟功率芯片与晶圆代工"],
    },
    "算力CPO": {
        "kpl": {"算力", "东数西算", "CPO", "光通信", "光模块", "液冷", "液冷服务器", "算力租赁", "数据中心", "服务器"},
        "ir": {"数据中心", "光通信", "边缘计算", "云计算", "液冷"},
        "rx": r"(?:算力|光模块|CPO|光通信|液冷|数据中心|IDC|算力租赁|高速铜缆|铜连接|光芯片|光纤光缆|服务器电源)",
        "heat": ["AI算力与光模块/CPO", "AI芯片与国产算力", "液冷与数据中心电源"],
    },
    "人工智能": {
        "kpl": {"人工智能", "AI", "AIGC", "AI大模型", "ChatGPT概念", "算力", "Sora概念"},
        "ir": {"人工智能", "AIGC", "物理AI", "虚拟人"},
        "rx": r"(?:人工智能|大模型|AIGC|AI大模型|多模态|AI算力|智能体|Agent|ChatGPT|DeepSeek|生成式AI|机器视觉)",
        "heat": ["AI大模型与软件应用"],
    },
    "AI应用": {
        "kpl": {"AI应用", "AIGC", "AI语料", "AI智能体", "AI营销", "AI医疗", "AI教育", "AI手机", "端侧AI"},
        "ir": {"AI应用", "端侧AI", "AI眼镜", "AI玩具", "AIGC"},
        "rx": r"(?:AI应用|端侧AI|AI眼镜|AI手机|AI\s*PC|AI玩具|AI医疗|AI教育|AI营销|AI软件|多模态应用|AI智能体)",
        "heat": ["AI大模型与软件应用", "消费电子与果链/AI终端"],
    },
    "机器人": {
        "kpl": {"机器人概念", "人形机器人", "减速器", "丝杠", "传感器", "工业机器人", "物理AI"},
        "ir": {"机器人概念", "机器视觉", "传感器", "工业4.0", "物理AI"},
        "rx": r"(?:人形机器人|机器人|减速器|谐波减速|行星滚柱丝杠|滚珠丝杠|灵巧手|力矩传感器|六维力|空心杯电机|伺服系统|执行器|具身智能)",
        "heat": ["人形机器人与减速器"],
    },
    "低空经济": {
        "kpl": {"低空经济", "飞行汽车", "无人机", "通用航空", "eVTOL"},
        "ir": {"低空经济", "无人机", "飞行汽车", "通用航空"},
        "rx": r"(?:低空经济|eVTOL|飞行汽车|无人机|通航|通用航空|低空飞行|空中交通)",
        "heat": ["低空经济与无人机"],
    },
    "商业航天": {
        "kpl": {"商业航天", "卫星导航", "卫星互联网", "航天军工", "太空算力"},
        "ir": {"商业航天", "卫星导航", "北斗导航"},
        "rx": r"(?:商业航天|卫星互联网|低轨卫星|火箭|航天器|卫星通信|北斗导航|遥感卫星|星网|可回收火箭)",
        "heat": ["商业航天与卫星互联网", "光纤光缆与卫星激光通信"],
    },
    "华为鸿蒙": {
        "kpl": {"华为概念", "鸿蒙概念", "华为汽车", "华为海思", "华为产业链", "星闪概念", "华为昇腾"},
        "ir": {"华为概念", "华为海思", "HMS", "操作系统"},
        "rx": r"(?:华为|鸿蒙|HarmonyOS|昇腾|海思|鲲鹏|星闪|问界|智界|赛力斯|华为产业链)",
        "heat": ["华为产业链与鸿蒙生态"],
    },
    "锂电固态": {
        "kpl": {"锂电池", "固态电池", "钠电池", "动力电池", "电池回收", "锂矿"},
        "ir": {"锂电池", "磷酸铁锂", "电解液", "钠电池", "超级电容", "钒电池", "柔性电池"},
        "rx": r"(?:锂电池|固态电池|半固态|钠离子电池|钠电池|正极材料|负极材料|电解液|隔膜|复合集流体|复合铜箔|碳酸锂|磷酸铁锂)",
        "heat": ["固态电池与钠电池"],
    },
    "储能电网": {
        "kpl": {"储能", "智能电网", "特高压", "虚拟电厂", "电力设备", "电源"},
        "ir": {"智能电网", "特高压", "数字能源", "光储充一体化", "电力物联网", "变压器"},
        "rx": r"(?:储能|特高压|智能电网|变压器|开关柜|逆变器|微电网|虚拟电厂|配电网|高压开关|电力设备|输变电)",
        "heat": ["储能与特高压电网"],
    },
    "新能源汽车": {
        "kpl": {"新能源汽车", "汽车类", "特斯拉", "新能源整车", "充电桩", "汽车热管理"},
        "ir": {"新能源汽车", "特斯拉", "充电桩", "汽车充电", "换电站", "高压快充", "比亚迪产业链", "北汽新能源", "一汽集团"},
        "rx": r"(?:新能源汽车|电动汽车|充电桩|高压快充|800V|换电|热管理|电动整车|比亚迪|特斯拉|动力总成)",
        "heat": ["新能源汽车与整车"],
    },
    "汽车零部件": {
        "kpl": {"汽车零部件", "一体化压铸", "汽配"},
        "ir": {"汽车零部件", "汽车配件", "一体化压铸", "汽车类", "汽车拆解"},
        "rx": r"(?:汽车零部件|汽车配件|一体化压铸|底盘|制动|转向|轴承|齿轮|车灯|座椅|内饰|精密压铸|铝合金压铸)",
        "heat": ["汽车零部件与一体化压铸"],
    },
    "智能驾驶": {
        "kpl": {"智能驾驶", "无人驾驶", "汽车电子", "车联网", "智能汽车", "毫米波雷达", "激光雷达"},
        "ir": {"智能驾驶", "无人驾驶", "智能汽车", "汽车电子", "车联网", "智慧停车", "胎压监测", "无人物流车"},
        "rx": r"(?:智能驾驶|自动驾驶|无人驾驶|汽车电子|车路云|车联网|激光雷达|毫米波雷达|域控制器|ADAS|线控制动)",
        "heat": ["智能驾驶与汽车电子"],
    },
    "消费电子": {
        "kpl": {"消费电子", "苹果概念", "折叠屏", "智能穿戴", "VR/AR/MR", "虚拟现实", "MR", "无线耳机"},
        "ir": {"消费电子", "智能穿戴", "智能手表", "智能音箱", "VR/AR/MR", "虚拟现实", "无线耳机", "无线充电", "MIM", "TOF", "电子纸"},
        "rx": r"(?:消费电子|苹果产业链|果链|折叠屏|智能手机|智能手表|TWS|AR/VR|MR头显|智能穿戴|声学器件|精密结构件|光学镜头)",
        "heat": ["消费电子与果链/AI终端"],
    },
    "PCB元器件": {
        "kpl": {"元器件", "印制电路板", "PCB", "覆铜板", "被动元件", "面板", "OLED", "MiniLED"},
        "ir": {"元器件", "印制电路板", "覆铜板", "被动元件", "电子布", "LED", "OLED", "Mini LED", "电阻电容", "MEMS"},
        "rx": r"(?:PCB|印制电路板|覆铜板|电子布|电子玻璃纤维|MLCC|电容|电感|连接器|面板|OLED|MiniLED|显示模组)",
        "heat": ["PCB与覆铜板", "MLCC与被动元件"],
    },
    "通信": {
        "kpl": {"通信", "5G", "6G", "F5G", "通信设备", "物联网"},
        "ir": {"通信设备", "物联网", "wifi6", "eSIM", "UWB", "量子通信"},
        "rx": r"(?:5G|6G|通信设备|基站|射频|天线|物联网|光通信|路由器|交换机|通信模块)",
        "heat": ["光纤光缆与卫星激光通信"],
    },
    "数字经济软件": {
        "kpl": {"数字经济", "国产软件", "信创", "数据要素", "华为欧拉", "网络安全", "跨境支付", "数字货币", "财税数字化"},
        "ir": {"数字经济", "大数据", "数字中国", "数字孪生", "网络安全", "国产软件", "区块链", "数据要素", "数字政务", "数字货币", "跨境支付", "财税数字化", "在线办公"},
        "rx": r"(?:信创|国产软件|数据库|操作系统|数据要素|大数据|数字经济|网络安全|工业软件|ERP|财税数字化|数字政务|区块链)",
        "heat": ["数据要素与数字经济"],
    },
    "光伏": {
        "kpl": {"光伏", "钙钛矿", "BC电池", "HJT", "TOPCon", "光伏建筑一体化"},
        "ir": {"光伏概念", "异质结电池", "BIPV", "光热发电", "金刚石切割线"},
        "rx": r"(?:光伏|太阳能电池|组件|硅料|硅片|逆变器|钙钛矿|异质结|HJT|TOPCon|光伏支架|光伏胶膜|银浆)",
        "heat": ["光伏与钙钛矿"],
    },
    "风电": {
        "kpl": {"风电", "海上风电"},
        "ir": {"风电"},
        "rx": r"(?:风电|风力发电|海风|海上风电|风电叶片|风电轴承|塔筒|海缆|风机)",
        "heat": [],
    },
    "核电聚变": {
        "kpl": {"核电", "可控核聚变", "核污染防治"},
        "ir": {"核污染防治"},
        "rx": r"(?:核电|核能|可控核聚变|核聚变|核反应堆|核级|核电阀门|铀)",
        "heat": ["核电与可控核聚变"],
    },
    "氢能": {
        "kpl": {"氢能源", "燃料电池"},
        "ir": {"氢能源", "燃料电池", "氢燃料电池", "储气罐"},
        "rx": r"(?:氢能|氢燃料电池|燃料电池|制氢|电解槽|加氢站|储氢)",
        "heat": ["氢能与绿色燃料"],
    },
    "工业母机自动化": {
        "kpl": {"新型工业化", "工业母机", "机床", "高端制造", "工业互联网", "3D打印", "燃气轮机", "发电机"},
        "ir": {"高端制造", "工业互联网", "新型工业化", "3D打印", "燃气轮机", "发电机", "压缩机", "仪器仪表", "透明工厂"},
        "rx": r"(?:工业母机|数控机床|五轴联动|刀具|高端装备|工业互联网|工业自动化|PLC|3D打印|增材制造|燃气轮机|空压机|精密仪器)",
        "heat": ["工业母机与机床自动化"],
    },
    "军工": {
        "kpl": {"军工", "大飞机", "军工信息化", "中船系", "海工装备", "成飞概念"},
        "ir": {"大飞机", "海工装备", "中船系", "南北船合并"},
        "rx": r"(?:军工|航空发动机|航发|导弹|雷达|军用|舰船|海工装备|大飞机|C919|碳纤维复合材料|军工电子|隐身材料)",
        "heat": ["军工航空航发与海工"],
    },
    "医药创新药": {
        "kpl": {"医药", "病毒防治", "创新药", "中药", "减肥药", "合成生物", "CRO", "基因测序"},
        "ir": {"原料药", "维生素", "基因测序", "检测试剂盒", "病毒防治", "民营医院", "互联网医疗", "幽门螺杆菌", "NMN", "防脱发"},
        "rx": r"(?:创新药|原料药|CXO|CRO|CDMO|生物制药|中药|单抗|ADC|GLP-1|多肽|基因测序|细胞治疗|合成生物|医药研发)",
        "heat": ["CXO与生命科学上游", "创新药与ADC/GLP1", "中药与医药商业"],
    },
    "医疗器械": {
        "kpl": {"医疗器械", "医美", "脑机接口"},
        "ir": {"医疗器械", "医疗器械服务", "脑机接口", "美容护理", "眼科医疗"},
        "rx": r"(?:医疗器械|医学影像|体外诊断|IVD|内窥镜|手术机器人|医美|骨科耗材|脑机接口|康复器械)",
        "heat": ["医疗器械与医疗服务"],
    },
    "化工新材料": {
        "kpl": {"化工", "染料", "钛白粉", "氟化工", "磷化工", "有机硅", "民爆", "碳纤维", "PEEK材料"},
        "ir": {"化工材料", "化学制品", "改性塑料", "碳纤维", "有机硅", "磷化工", "氟化工", "钛白粉", "制冷剂", "分散染料", "石墨烯", "非金属材料", "新材料概念", "碳基材料"},
        "rx": r"(?:特种塑料|PEEK|改性塑料|芳纶|聚酰亚胺|PI膜|碳纤维|有机硅|氟化工|磷化工|制冷剂|钛白粉|精细化工|光引发剂|化工新材料|特种材料)",
        "heat": ["基础化工与涨价周期品", "新材料与特种高分子"],
    },
    "有色稀土": {
        "kpl": {"有色金属", "稀土永磁", "黄金", "金属铝", "金属铜", "金属钴", "小金属", "金刚石概念", "培育钻石"},
        "ir": {"有色金属", "稀土永磁", "电解铝", "铁矿石", "金属镍", "金属钴", "金属铝", "培育钻石", "石墨化", "特种石墨"},
        "rx": r"(?:稀土|永磁|钕铁硼|铜箔|电解铝|黄金|钨|钼|锑|锗|镓|锂矿|钴|镍|特种石墨|碳素|金刚石|培育钻石)",
        "heat": ["稀土与战略小金属"],
    },
    "电网电力公用": {
        "kpl": {"电力", "绿色电力", "煤炭", "天然气", "石油石化", "环保"},
        "ir": {"绿色电力", "碳中和", "天然气", "石油石化", "污水处理", "垃圾发电", "生物质能", "碳交易", "环保"},
        "rx": r"(?:火电|水电|绿电|风电运营|煤炭|天然气|页岩气|油服|污水处理|固废处理|环保工程)",
        "heat": ["煤炭与电力公用", "环保水务与碳中和", "石油天然气与油服"],
    },
    "传媒游戏短剧": {
        "kpl": {"文化传媒", "游戏", "元宇宙", "短剧", "影视", "网红经济", "文创产品"},
        "ir": {"文化传媒", "元宇宙", "云游戏", "手机游戏", "网络直播", "网红经济", "文创产品", "数字藏品", "微信直播"},
        "rx": r"(?:文化传媒|游戏|网游|手游|短剧|微短剧|影视|动漫|出版|广告营销|MCN|IP衍生|元宇宙|VR内容)",
        "heat": ["游戏传媒与短剧影视"],
    },
    "金融科技券商": {
        "kpl": {"证券", "金融概念", "互联网金融", "多元金融", "参股金融"},
        "ir": {"金融科技", "互联网金融", "数字货币"},
        "rx": r"(?:金融科技|互联网金融|证券IT|券商|支付|跨境支付|征信|数字人民币)",
        "heat": ["券商与金融科技", "保险与多元金融"],
    },
    "并购国改": {
        "kpl": {"并购重组", "国企改革", "股权转让", "实控人变更", "中字头", "央国企改革"},
        "ir": {"并购重组", "国企改革", "股权转让", "实控人变更", "中字头", "中特估", "上海国资改革", "壳资源"},
        "rx": r"(?:并购重组|重大资产重组|资产注入|股权转让|实控人变更|国企改革|央企改革)",
        "heat": ["央国企改革与并购重组"],
    },
    "基建轨交工程": {
        "kpl": {"基础建设", "工程机械", "轨道交通", "西部大开发", "雅下水电", "一带一路", "水利"},
        "ir": {"基础建设", "工程机械", "轨道交通", "一带一路", "西部大开发", "川藏铁路", "新型城镇化", "装配式建筑", "水泥建材", "绿色建筑", "建筑材料"},
        "rx": r"(?:工程机械|盾构机|轨道交通|高铁|基建|水利|水电工程|装配式建筑|矿山机械|隧道装备|一带一路)",
        "heat": ["工程机械与轨道交通", "基建工程与水泥建材"],
    },
    "地产链家居": {
        "kpl": {"地产链", "房地产", "装修家具", "家电"},
        "ir": {"房地产", "地产链", "智能家居", "家具制造"},
        "rx": r"(?:房地产|物业|装饰装修|定制家居|智能家居|白色家电|小家电|厨电)",
        "heat": ["房地产与城市更新", "家电家居与纺织服装"],
    },
    "大消费零售": {
        "kpl": {"食品饮料", "酿酒", "零售", "服装家纺", "旅游", "物流", "农业", "宠物经济", "多胎概念", "养老概念", "谷子经济"},
        "ir": {"食品饮料", "新零售", "跨境电商", "电子商务", "冷链物流", "预制菜", "养殖业", "种植业", "转基因", "宠物经济", "养老概念", "首发经济", "体育产业"},
        "rx": r"(?:食品|乳制品|调味品|预制菜|白酒|休闲食品|跨境电商|新零售|冷链|宠物食品|宠物用品|纺织服装|户外运动)",
        "heat": ["大众食品饮料与新消费", "白酒与烈酒", "快递物流与供应链", "生猪养殖与农业种业", "旅游免税与航空机场"],
    },
}


def clean_stock_name(s: str) -> str:
    return re.sub(r"^(\*ST|ST|XD|XR|DR|\?)+", "", str(s or "").strip())


def build_bj_old_to_92_map(bj_c6_set: set[str], mainop_df: pd.DataFrame) -> dict[str, str]:
    """
    Deterministic PIT-safe mapping from historical BSE 43/83/87 codes to unified 920xxx codes
    present in bj_daily.parquet (using MAINOP 920xxx code<->name + BSE 920xxx suffix rule).
    """
    m_bj = mainop_df[mainop_df["code"].isin(bj_c6_set)][["code", "name"]].drop_duplicates()
    name_to_92 = {str(r.name).strip(): str(r.code) for r in m_bj.itertuples(index=False)}
    clean_to_92 = {clean_stock_name(r.name): str(r.code) for r in m_bj.itertuples(index=False)}

    # Explicit verified BSE renames where name changed across 2021-2026
    explicit = {
        "835174": "920174",  # 五新隧装 -> 五新智能
        "838163": "920163",  # 方大股份 -> 方大新材
        "838810": "920810",  # 春光药装 -> 春光智能
        "834021": "920021",  # 流金岁月 -> 流金科技
        "831961": "920961",  # 创远仪器 -> 创远信科
        "830879": "920879",  # 基康仪器 -> 基康技术
        "835305": "920305",  # 云创数据 / *ST云创 -> 920305
        "430090": "920090",  # 同辉信息 -> *ST同辉
        "832023": "920023",  # 田野股份 -> *ST田野
        "833575": "920575",  # 康乐卫士 -> *ST康乐
    }
    res = {}
    for c in bj_c6_set:
        res[c] = c
    for k, v in explicit.items():
        if v in bj_c6_set:
            res[k] = v

    # Helper resolver function stored inside dict/closure
    res["_NAME_TO_92"] = name_to_92
    res["_CLEAN_TO_92"] = clean_to_92
    return res


def resolve_code6(raw_code: str, raw_name: str, bj_map: dict[str, Any], valid_c6_set: set[str]) -> str | None:
    c = str(raw_code or "").strip().zfill(6)
    if c in valid_c6_set:
        return c
    if c in bj_map and isinstance(bj_map[c], str):
        return bj_map[c]
    if c.startswith(("43", "83", "87")):
        nm = str(raw_name or "").strip()
        n92 = bj_map["_NAME_TO_92"].get(nm) or bj_map["_CLEAN_TO_92"].get(clean_stock_name(nm))
        if n92:
            return n92
        cand = "920" + c[-3:]
        if cand in valid_c6_set:
            return cand
    return None


def compile_theme_matchers() -> dict[str, Any]:
    kpl_to_themes: dict[str, list[str]] = defaultdict(list)
    ir_to_themes: dict[str, list[str]] = defaultdict(list)
    heat_to_themes: dict[str, list[str]] = defaultdict(list)
    rx_list: list[tuple[str, re.Pattern[str]]] = []

    for th, cfg in CANONICAL_THEMES.items():
        for k in cfg["kpl"]:
            kpl_to_themes[k].append(th)
        for irk in cfg["ir"]:
            ir_to_themes[irk].append(th)
        for hk in cfg["heat"]:
            heat_to_themes[hk].append(th)
        rx_list.append((th, re.compile(cfg["rx"], re.IGNORECASE)))

    return {
        "themes": list(CANONICAL_THEMES.keys()),
        "kpl_to_themes": dict(kpl_to_themes),
        "ir_to_themes": dict(ir_to_themes),
        "heat_to_themes": dict(heat_to_themes),
        "rx_list": rx_list,
    }


def match_kpl_plate_to_themes(plate_raw: str, matchers: dict[str, Any]) -> list[str]:
    p = str(plate_raw or "").strip()
    if not p or p in META_EXCLUDE_TAGS:
        return []
    k2t = matchers["kpl_to_themes"]
    out = []
    # Check both full plate string and parenthetical inner/outer parts e.g. "锂电池(固态电池)"
    parts = [p]
    m = re.match(r"^([^\(（]+)[\(（]([^\)）]+)[\)）]$", p)
    if m:
        parts.extend([m.group(1).strip(), m.group(2).strip()])
    for pt in parts:
        if pt in k2t:
            for th in k2t[pt]:
                if th not in out:
                    out.append(th)
    if not out:
        for th, rx in matchers["rx_list"]:
            if rx.search(p):
                out.append(th)
    return out


def match_ir_tag_to_themes(tag_raw: str, matchers: dict[str, Any]) -> list[str]:
    t = str(tag_raw or "").strip()
    if not t or t in META_EXCLUDE_TAGS:
        return []
    i2t = matchers["ir_to_themes"]
    out = list(i2t.get(t, []))
    if not out:
        for th, rx in matchers["rx_list"]:
            if rx.search(t):
                out.append(th)
    return out


def match_text_to_themes(txt: str, matchers: dict[str, Any]) -> list[str]:
    if not txt:
        return []
    out = []
    for th, rx in matchers["rx_list"]:
        if rx.search(txt):
            out.append(th)
    return out


def build_pit_theme_universe_and_events(
    dates: np.ndarray,
    valid_c6_set: set[str],
    bj_c6_set: set[str],
    end_cutoff: str | None = None,
) -> dict[str, Any]:
    """
    Constructs strictly causal PIT stock<->theme links and new-addition events:
    1) KPL daily plate map + KPL_CONCEPT_FIRST_ADD_PIT events (Prototype C1)
    2) IR_REPORT_CONCEPT_MENTION_PIT + cninfo_ir_qa_5y_pit.db (Prototype C2, 00:00:00 -> D+1!)
    3) MAINOP_PRODUCT_PIT stock<->theme links
    Returns compact arrays/dicts for fast vectorized backtest.
    """
    dates_list = [str(d)[:10] for d in dates]
    d2i = {d: i for i, d in enumerate(dates_list)}
    T = len(dates_list)

    def next_td_str(dt_str: str) -> str | None:
        # First trading date strictly > dt_str
        idx = int(np.searchsorted(dates, dt_str, side="right"))
        return str(dates[idx]) if idx < T else None

    def cur_or_next_td_str(dt_str: str) -> str | None:
        # First trading date >= dt_str
        idx = int(np.searchsorted(dates, dt_str, side="left"))
        return str(dates[idx]) if idx < T else None

    matchers = compile_theme_matchers()
    cb = pd.read_parquet(CONCEPT_BIZ_PARQ)
    if end_cutoff:
        cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= end_cutoff].copy()

    mainop = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    bj_map = build_bj_old_to_92_map(bj_c6_set, mainop)

    # Stock -> {theme: earliest_avail_ti} for Prototypes A/B
    # Keep track of source separately: kpl_hist, ir_hist, mainop_hist
    link_earliest: dict[tuple[str, str], int] = {}
    link_src_earliest: dict[tuple[str, str, str], int] = {}
    mainop_max_pct: dict[tuple[str, str], tuple[int, float]] = {}

    def _reg_link(c6: str, th: str, avail_dt: str | None, src: str) -> None:
        if not avail_dt:
            return
        ti = d2i.get(avail_dt)
        if ti is None:
            idx = int(np.searchsorted(dates, avail_dt, side="left"))
            if idx >= T:
                return
            ti = idx
        k = (c6, th)
        if k not in link_earliest or ti < link_earliest[k]:
            link_earliest[k] = ti
        ks = (c6, th, src)
        if ks not in link_src_earliest or ti < link_src_earliest[ks]:
            link_src_earliest[ks] = ti

    # 1. MAINOP_PRODUCT_PIT (strictly pit_avail_date)
    noise_mainop = {"其他(补充)", "其他", "其他产品", "其他类", "其中:其他", "其他业务", "其他品种", "其他主营业务",
                    "其他服务", "其他技术服务", "其他收入", "其他业务收入", "销售商品", "产品销售收入", "技术服务"}
    for r in mainop.itertuples(index=False):
        it = str(r.item_name or "").strip()
        if not it or it in noise_mainop:
            continue
        c6 = resolve_code6(r.code, r.name, bj_map, valid_c6_set)
        if not c6:
            continue
        ths = match_text_to_themes(it, matchers)
        if not ths:
            continue
        av_dt = cur_or_next_td_str(str(r.pit_avail_date)[:10])
        if not av_dt:
            continue
        av_ti = d2i[av_dt]
        pct = float(r.revenue_pct) if pd.notna(r.revenue_pct) else 0.0
        for th in ths:
            _reg_link(c6, th, av_dt, "MAINOP")
            prev = mainop_max_pct.get((c6, th))
            if prev is None or (av_ti <= prev[0] and pct > prev[1]) or pct > prev[1]:
                mainop_max_pct[(c6, th)] = (av_ti, pct)

    # 2. KPL_CONCEPT_FIRST_ADD_PIT -> Prototype C1 events + historical KPL membership (available from T+1!)
    kpl_fa = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    c1_events: list[dict[str, Any]] = []
    for r in kpl_fa.itertuples(index=False):
        c6 = resolve_code6(r.code, r.name, bj_map, valid_c6_set)
        if not c6:
            continue
        ths = match_kpl_plate_to_themes(r.item_name, matchers)
        if not ths:
            continue
        fs_dt = str(r.pit_avail_date)[:10]
        # KPL plate add happens EOD on fs_dt (98.5% ZT day); strictly tradable & known from next trading day!
        next_dt = next_td_str(fs_dt)
        if not next_dt:
            continue
        for th in ths:
            _reg_link(c6, th, next_dt, "KPL")
        c1_events.append({
            "code": c6,
            "name": str(r.name or ""),
            "kpl_plate": str(r.item_name or "").strip(),
            "themes": ths,
            "first_seen_date": fs_dt,
            "tradable_t1_date": next_dt,
            "is_emerging_year_add": bool(r.is_emerging_year_add),
            "total_appear_days": int(r.total_appear_days or 1),
        })

    # 3. cninfo_ir_qa_5y_pit.db + IR_REPORT_CONCEPT_MENTION_PIT -> true chronological earliest mention per (c6, theme)
    con_qa = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    q_qa = "SELECT sec_code, sec_name, pub_datetime_cst, trade_date_avail, title, full_text FROM ir_qa"
    if end_cutoff:
        q_qa += f" WHERE substr(pub_datetime_cst, 1, 10) <= '{end_cutoff}'"
    qa_df = pd.read_sql_query(q_qa, con_qa)
    con_qa.close()

    c2_raw_mentions: list[dict[str, Any]] = []

    for r in qa_df.itertuples(index=False):
        c6 = resolve_code6(r.sec_code, r.sec_name, bj_map, valid_c6_set)
        if not c6:
            continue
        pub = str(r.pub_datetime_cst or "")[:19]
        if len(pub) < 10:
            continue
        d_pub = pub[:10]
        hhmmss = pub[11:19] if len(pub) >= 19 else "00:00:00"

        # Strict zero-lookahead timing:
        # - 00:00:00 (date-only SSE/BSE) or >= 14:45:00 -> tradable from next trading day open & EOD!
        # - < 09:25:00 (excluding 00:00:00!) -> tradable same trading day open & EOD!
        # - 09:25:00 .. 14:45:00 -> tradable same trading day EOD (14:55) & next trading day open!
        is_td = d_pub in d2i
        if not is_td:
            safe_open = cur_or_next_td_str(d_pub)
            safe_eod = safe_open
            timing_cls = "NON_TD"
        elif hhmmss == "00:00:00" or hhmmss >= "14:45:00":
            safe_open = next_td_str(d_pub)
            safe_eod = safe_open
            timing_cls = "POST_OR_00"
        elif hhmmss < "09:25:00":
            safe_open = d_pub
            safe_eod = d_pub
            timing_cls = "PRE_0925"
        else:
            safe_open = next_td_str(d_pub)
            safe_eod = d_pub
            timing_cls = "INTRA_0925_1445"

        if not safe_eod:
            continue
        txt = f"{r.title or ''} {str(r.full_text or '')[:3000]}"
        ths = match_text_to_themes(txt, matchers)
        for th in ths:
            _reg_link(c6, th, safe_eod, "IR_QA")
            c2_raw_mentions.append({
                "code": c6,
                "name": str(r.sec_name or ""),
                "theme": th,
                "src": "cninfo_ir_qa_text",
                "pub_datetime_cst": pub,
                "timing_cls": timing_cls,
                "safe_open_date": safe_open,
                "safe_eod_date": safe_eod,
            })

    # 4. Also merge IR_REPORT_CONCEPT_MENTION_PIT (captures broker_report & any structured tags missed by regex)
    ir_rep = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]
    for r in ir_rep.itertuples(index=False):
        c6 = resolve_code6(r.code, r.name, bj_map, valid_c6_set)
        if not c6:
            continue
        ths = match_ir_tag_to_themes(r.item_name, matchers)
        if not ths:
            continue
        dt_s = str(r.pit_avail_date)[:10]
        src_str = str(r.detail_text or "")
        # Broker reports lack exact HH:MM:SS (00:00:00) -> shift to next trading day strictly!
        if src_str.startswith("src=broker_report"):
            safe_dt = next_td_str(dt_s)
            src_lbl = "broker_report"
        else:
            safe_dt = next_td_str(dt_s) if c6.startswith(("60", "68", "92")) else cur_or_next_td_str(dt_s)
            src_lbl = "ir_report_tag"
        if not safe_dt:
            continue
        for th in ths:
            _reg_link(c6, th, safe_dt, "IR_REP")
            c2_raw_mentions.append({
                "code": c6,
                "name": str(r.name or ""),
                "theme": th,
                "src": src_lbl,
                "pub_datetime_cst": dt_s,
                "timing_cls": "IR_REP_SHIFT",
                "safe_open_date": safe_dt,
                "safe_eod_date": safe_dt,
            })

    # Deduplicate chronologically by safe_eod_date so only the TRUE first mention per (code, theme) fires!
    c2_raw_mentions.sort(key=lambda x: (x["safe_eod_date"], x["pub_datetime_cst"], x["src"]))
    c2_seen_pair: set[tuple[str, str]] = set()
    c2_events: list[dict[str, Any]] = []
    for ev in c2_raw_mentions:
        k = (ev["code"], ev["theme"])
        if k not in c2_seen_pair:
            c2_seen_pair.add(k)
            c2_events.append(ev)

    # 5. Parse daily KPL plates mapped to canonical themes
    kpl_daily_theme_zt: dict[tuple[str, str], set[str]] = defaultdict(set)
    kpl_daily_stock_themes: dict[tuple[str, str], list[str]] = defaultdict(list)
    dates_set = set(dates_list)
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            if dt_s not in dates_set:
                continue
            if end_cutoff and dt_s > end_cutoff:
                continue
            for pl in o.get("plates", []):
                ths = match_kpl_plate_to_themes(pl.get("plate", ""), matchers)
                if not ths:
                    continue
                for s in pl.get("stocks", []):
                    if not s or not s[0]:
                        continue
                    c6 = resolve_code6(s[0], s[1] if len(s) > 1 else "", bj_map, valid_c6_set)
                    if not c6:
                        continue
                    for th in ths:
                        kpl_daily_theme_zt[(dt_s, th)].add(c6)
                        if th not in kpl_daily_stock_themes[(dt_s, c6)]:
                            kpl_daily_stock_themes[(dt_s, c6)].append(th)

    # 6. Load pit_flash_ir_industry_heat_2021_2026 mapped to canonical themes
    heat_map: dict[tuple[str, str], tuple[float, float]] = {}
    if HEAT_PARQ.exists():
        hdf = pd.read_parquet(
            HEAT_PARQ,
            columns=["trade_date", "theme_layer", "theme_name", "heat_z_20d", "mainline_20d_z120"],
        )
        hdf = hdf[hdf["theme_layer"] == "SUB_THEME"].copy()
        if end_cutoff:
            hdf = hdf[hdf["trade_date"].astype(str).str[:10] <= end_cutoff]
        h2t = matchers["heat_to_themes"]
        for r in hdf.itertuples(index=False):
            ths = h2t.get(str(r.theme_name), [])
            if not ths:
                continue
            dt_s = str(r.trade_date)[:10]
            hz = float(r.heat_z_20d) if pd.notna(r.heat_z_20d) else 0.0
            mz = float(r.mainline_20d_z120) if pd.notna(r.mainline_20d_z120) else 0.0
            for th in ths:
                prev = heat_map.get((dt_s, th))
                if prev is None or hz > prev[0]:
                    heat_map[(dt_s, th)] = (hz, mz)

    return {
        "themes": matchers["themes"],
        "bj_map": bj_map,
        "link_earliest": link_earliest,
        "link_src_earliest": link_src_earliest,
        "mainop_max_pct": mainop_max_pct,
        "c1_events": c1_events,
        "c2_events": c2_events,
        "kpl_daily_theme_zt": dict(kpl_daily_theme_zt),
        "kpl_daily_stock_themes": dict(kpl_daily_stock_themes),
        "heat_map": heat_map,
    }

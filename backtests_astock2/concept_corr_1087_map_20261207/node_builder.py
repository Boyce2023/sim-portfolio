#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Curate ~93 core mainline & supply-chain sub-nodes from EM snapshot + MAINOP."""
from __future__ import annotations
import re, sys
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

EM_MAINLINE_NODES: dict[str, list[str]] = {
    "Optical_AI": [
        "CPO概念", "光通信模块", "光纤概念", "铜缆高速连接", "液冷服务器",
        "算力概念", "算力租赁", "智算中心（AIDC）", "计算机设备", "AI芯片",
        "华为昇腾", "AI应用", "AI智能体", "国产软件",
    ],
    "PCB_Elec": [
        "印制电路板", "PCB", "消费电子概念", "苹果概念", "AI眼镜", "MLCC", "面板",
    ],
    "Semi": [
        "半导体设备", "半导体材料", "光刻机", "光刻胶", "先进封装", "高带宽内存",
        "存储芯片", "集成电路制造", "集成电路封测", "数字芯片设计", "模拟芯片设计",
        "IGBT概念", "第三代半导体",
    ],
    "Robot_Aero": [
        "人形机器人", "机器人", "机器人执行器", "减速器", "传感器", "机器视觉",
        "工业母机", "智能驾驶", "商业航天", "卫星互联网", "军工电子Ⅲ", "航空装备Ⅲ",
        "低空经济", "飞行汽车(eVTOL)",
    ],
    "NEV_Grid_Nuclear": [
        "锂电池", "固态电池", "锂矿概念", "储能概念", "逆变器", "特高压",
        "智能电网", "电网设备", "可控核聚变", "核能核电", "光伏设备", "风电设备", "新能源车",
    ],
    "Res_Div_Macro": [
        "黄金概念", "黄金", "铜", "工业金属", "稀土永磁", "小金属概念",
        "石油石化", "油服工程", "煤炭开采", "银行", "红利股", "火力发电", "水力发电",
        "证券Ⅱ", "创新药", "医疗研发外包", "减肥药", "白酒Ⅱ", "航运", "跨境电商",
        "房地产开发", "基础化工",
    ],
}

ADMIN_DROP_RE = re.compile(
    r"板块$|一季报|中报|三季报|年报|HS300|上证|中证|深成|深证|创业板综|创业成份|央视50|MSCI|富时罗素|标准普尔|"
    r"AB股|AH股|GDR|ST股|昨日|最近多板|新高|超跌|反转|趋势|题材|热股|重仓|新进|增仓|减仓|养老金|证金持股|大基金持股|"
    r"参股|转债标的|股权|定增|增发|增持|减持|回购|举牌|破净|破发|低价|百元|市净率|市盈率|微利|高成长|大盘|中盘|小盘|微盘|"
    r"价值股|周期股|风格|融资融券|沪股通|深股通|北交所|科创板做市|专精特新|行业龙头|权重股|茅指数|宁组合|中字头|中特估|"
    r"央国企|沪企改革|自贸|特区|新区|京津冀|长江三角|东北振兴|西部大开发|滨海新区|风险提示|连续亏损|近期摘帽|密集调研|外资背景|海外业务|次新股|IPO受益"
)

def build_curated_nodes(snap: pd.DataFrame, cb: pd.DataFrame, valid_tickers: set[str]) -> tuple[dict[str, set[str]], pd.DataFrame, dict]:
    """Return {node_name: set(secucode)}, meta_df, and 1087 board filtering audit stats."""
    all_boards = snap["board_name"].unique().tolist()
    non_admin_boards = [b for b in all_boards if not ADMIN_DROP_RE.search(b)]
    mainop = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values("pit_avail_date").drop_duplicates(["code", "item_name"], keep="last")
    c2sec = dict(zip(snap["code"], snap["secucode"]))
    sec2name = dict(zip(snap["secucode"], snap["name"]))
    non_st = {s for s, n in sec2name.items() if "ST" not in str(n).upper()}

    def _m(pat: str) -> set[str]:
        codes = mainop[mainop["item_name"].astype(str).str.contains(pat, case=False, regex=True)]["code"].unique()
        return {c2sec[c] for c in codes if c in c2sec}

    def _s(pat: str, boards: set[str] | None = None) -> set[str]:
        df = snap if boards is None else snap[snap["board_name"].isin(boards)]
        neg = r"不涉及|暂不|暂未|尚未|未开展|未布局|没有.*业务|无.*产品|并非"
        mask = df["selected_board_reason"].str.contains(pat, case=False, regex=True, na=False) & ~df["selected_board_reason"].str.contains(neg, case=False, regex=True, na=False)
        return set(df.loc[mask, "secucode"])

    pcb_makers = set(snap[snap["board_name"] == "印制电路板"]["secucode"])
    custom_defs: list[tuple[str, str, set[str]]] = [
        ("PCB_Elec", "链_覆铜板(CCL)", _m(r"覆铜板|半固化片|CCL|粘结片") | _s(r"主要产品覆铜板|专注.*覆铜板|从事覆铜板|覆铜板产品直接|电子树脂.*主要应用于覆铜板", {"PCB"})),
        ("PCB_Elec", "链_电子布与玻纤", set(snap[snap["board_name"] == "玻纤制造"]["secucode"]) | _m(r"电子布|电子纱") | _s(r"电子布|电子纱|石英电子布|低介电玻纤|Q布")),
        ("PCB_Elec", "链_PCB铜箔", _m(r"电子电路铜箔|标准铜箔|PCB铜箔|电子铜箔") | _s(r"电子电路铜箔|标准铜箔|PCB铜箔|高频高速.*铜箔|HVLP|RTF|电子铜箔", {"PCB", "印制电路板"})),
        ("PCB_Elec", "链_PCB设备", (_m(r"钻孔类设备|曝光类设备|钻孔紧固工具|PCB.*设备|线路板.*设备") | _s(r"PCB专用设备|PCB钻孔机|PCB.*电镀设备|垂直连续电镀|激光直接成像曝光|直写光刻设备|LDI干膜|PCB激光分板|PCB光刻设备|PCB.*压合工序自动化设备|FPC/PCB贴装设备", {"PCB", "工业母机", "玻璃基板", "机器视觉"})) - pcb_makers),
        ("Optical_AI", "链_光芯片", _m(r"光芯片") | _s(r"(?:CW光源|DFB.*光芯片|EML.*光芯片|硅光.*光芯片|激光器芯片|自研光芯片|高速光芯片|光芯片产品|光芯片研发|光芯片已)", {"CPO概念", "光通信模块", "半导体概念"})),
        ("Optical_AI", "链_数据中心电源HVDC", _m(r"服务器电源|高压直流|数据中心电源") | _s(r"HVDC|巴拿马电源|数据中心电源|服务器电源|智算中心电源|算力电源|BBU电源", {"数据中心", "智算中心（AIDC）", "液冷服务器", "算力概念"})),
        ("Optical_AI", "链_柴发发电机组", _m(r"柴油发电|发电机组") | _s(r"柴油发电机组|柴发.*(?:算力|数据中心|备电)")),
        ("Optical_AI", "链_燃气轮机", _m(r"^燃气轮机|燃气轮机.*(?:叶片|部件|热端|铸件|控制)") | _s(r"燃气轮机.*(?:叶片|铸件|热端|控制系统|整机|国产化|交付|中标|批量)|(?:供货|交付|生产).*燃气轮机")),
        ("Robot_Aero", "链_机器人丝杠", _s(r"(?:行星滚柱|滚珠)?丝杠.*(?:研发|生产|送样|量产|产品|布局|推进|制造|加工设备|核心)|(?:研发|生产|送样|量产|布局).*丝杠", {"人形机器人", "机器人概念", "机器人执行器"})),
    ]

    nodes: dict[str, set[str]] = {}
    meta_rows = []
    for fam, bname_list in EM_MAINLINE_NODES.items():
        for b in bname_list:
            sub = snap[snap["board_name"] == b]
            secs = set(sub["secucode"]) & valid_tickers
            if len(secs) >= 5:
                nodes[b] = secs
                meta_rows.append({
                    "node_name": b, "family": fam, "source": "EM_SNAPSHOT",
                    "n_raw": int(sub["secucode"].nunique()), "n_active_db": len(secs),
                    "n_precise": int(sub["is_precise"].sum()),
                    "sample_members": ",".join(sorted([sec2name.get(s, s) for s in secs])[:8]),
                })
    for fam, cname, raw_secs in custom_defs:
        secs = (raw_secs & valid_tickers & non_st)
        if len(secs) >= 5:
            nodes[cname] = secs
            meta_rows.append({
                "node_name": cname, "family": fam, "source": "MAINOP_PLUS_REASON",
                "n_raw": len(raw_secs), "n_active_db": len(secs), "n_precise": len(secs),
                "sample_members": ",".join(sorted([sec2name.get(s, s) for s in secs])[:8]),
            })
    audit = {
        "raw_em_boards_total": len(all_boards),
        "after_admin_regional_index_filter": len(non_admin_boards),
        "curated_em_nodes_kept": sum(1 for r in meta_rows if r["source"] == "EM_SNAPSHOT"),
        "custom_subchain_nodes_kept": sum(1 for r in meta_rows if r["source"] == "MAINOP_PLUS_REASON"),
        "total_curated_nodes": len(nodes),
    }
    return nodes, pd.DataFrame(meta_rows), audit

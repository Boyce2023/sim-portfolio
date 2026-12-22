#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_nm_kpl_map.py — Auditable KPL plate_name -> astock2 32 L1 track mapper (strict PIT)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"

# Ordered keyword -> set of astock2 L1 track names (aligned to l3_core_pools_latest.json 32 L1s)
KPL_KW_TO_L1: list[tuple[str, tuple[str, ...]]] = [
    ("机器人", ("人形机器人与具身智能",)),
    ("具身智能", ("人形机器人与具身智能",)),
    ("减速器", ("人形机器人与具身智能",)),
    ("丝杠", ("人形机器人与具身智能",)),
    ("脑机接口", ("AI医疗医疗器械与脑机接口",)),
    ("医疗器械", ("AI医疗医疗器械与脑机接口",)),
    ("AI医疗", ("AI医疗医疗器械与脑机接口",)),
    ("医药", ("创新药与CXO",)),
    ("创新药", ("创新药与CXO",)),
    ("疫苗", ("创新药与CXO",)),
    ("病毒防治", ("创新药与CXO",)),
    ("AI应用", ("DeepSeek与AI大模型应用",)),
    ("人工智能", ("DeepSeek与AI大模型应用",)),
    ("物理AI", ("DeepSeek与AI大模型应用",)),
    ("大模型", ("DeepSeek与AI大模型应用",)),
    ("DeepSeek", ("DeepSeek与AI大模型应用",)),
    ("文化传媒", ("DeepSeek与AI大模型应用",)),
    ("算力", ("海外AI算力与光模块", "国产算力与华为昇腾")),
    ("光通信", ("海外AI算力与光模块",)),
    ("光模块", ("海外AI算力与光模块",)),
    ("CPO", ("海外AI算力与光模块",)),
    ("液冷", ("海外AI算力与光模块", "国产算力与华为昇腾")),
    ("华为概念", ("国产算力与华为昇腾",)),
    ("昇腾", ("国产算力与华为昇腾",)),
    ("通信", ("海外AI算力与光模块",)),
    ("芯片", ("半导体设备材料与先进封装", "存储芯片与国产IC")),
    ("半导体", ("半导体设备材料与先进封装", "存储芯片与国产IC")),
    ("存储", ("存储芯片与国产IC",)),
    ("光刻", ("半导体设备材料与先进封装",)),
    ("端侧AI", ("消费电子果链与AI端侧",)),
    ("消费电子", ("消费电子果链与AI端侧",)),
    ("面板", ("消费电子果链与AI端侧",)),
    ("元器件", ("消费电子果链与AI端侧", "半导体设备材料与先进封装")),
    ("商业航天", ("商业航天与卫星互联网",)),
    ("卫星", ("商业航天与卫星互联网",)),
    ("低空经济", ("低空经济与eVTOL",)),
    ("飞行汽车", ("低空经济与eVTOL",)),
    ("军工", ("军工装备",)),
    ("固态电池", ("固态电池与锂电材料",)),
    ("锂电池", ("固态电池与锂电材料",)),
    ("储能", ("储能与电网出海",)),
    ("智能电网", ("储能与电网出海",)),
    ("电力", ("储能与电网出海",)),
    ("电源", ("储能与电网出海",)),
    ("发电机", ("储能与电网出海",)),
    ("光伏", ("光伏与风电",)),
    ("风电", ("光伏与风电",)),
    ("核电", ("可控核聚变与核电",)),
    ("核聚变", ("可控核聚变与核电",)),
    ("数字经济", ("量子计算与网络安全", "DeepSeek与AI大模型应用")),
    ("网络安全", ("量子计算与网络安全",)),
    ("量子", ("量子计算与网络安全",)),
    ("信创", ("量子计算与网络安全",)),
    ("稀土永磁", ("稀土永磁与战略小金属",)),
    ("黄金", ("黄金与白银贵金属",)),
    ("有色金属", ("铜铝工业金属",)),
    ("化工", ("化工涨价与特种新材料",)),
    ("金刚石", ("化工涨价与特种新材料",)),
    ("石油石化", ("煤炭油气与能源开采",)),
    ("煤炭", ("煤炭油气与能源开采",)),
    ("天然气", ("煤炭油气与能源开采",)),
    ("地产链", ("地产链基建与化债",)),
    ("基础建设", ("地产链基建与化债",)),
    ("汽车零部件", ("汽车整车与智能驾驶",)),
    ("汽车", ("汽车整车与智能驾驶",)),
    ("无人驾驶", ("汽车整车与智能驾驶",)),
    ("金融概念", ("券商保险与金融科技",)),
    ("证券", ("券商保险与金融科技",)),
    ("银行", ("银行与高股息红利防守",)),
    ("食品饮料", ("大消费新消费与大众食饮",)),
    ("酿酒", ("大消费新消费与大众食饮",)),
    ("零售", ("文旅免税航空酒店与商贸零售",)),
    ("旅游", ("文旅免税航空酒店与商贸零售",)),
    ("服装家纺", ("家电家居与轻工纺服出海",)),
    ("家电", ("家电家居与轻工纺服出海",)),
    ("外贸", ("航运船舶快递物流与出海制造",)),
    ("航运", ("航运船舶快递物流与出海制造",)),
    ("新型工业化", ("工业母机工控与工程机械",)),
    ("并购重组", ("央国企并购重组与环保氢能",)),
    ("实控人变更", ("央国企并购重组与环保氢能",)),
    ("股权转让", ("央国企并购重组与环保氢能",)),
]


def map_kpl_plate_to_l1s(plate_str: str) -> set[str]:
    if not plate_str or plate_str in ("其他", "ST板块"):
        return set()
    hits: set[str] = set()
    for kw, l1s in KPL_KW_TO_L1:
        if kw in plate_str:
            hits.update(l1s)
    return hits


def load_pit_zt_plate_lookup(min_date: str = "2024-12-15") -> tuple[dict[tuple[str, str], str], dict[str, list[tuple[str, str]]]]:
    """Return exact (sig_date, code6) -> plate_name and per-code sorted history [(dt, plate)] strictly PIT."""
    con = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT trade_date, sec_code, plate_name FROM zt_micro_tape WHERE trade_date >= ? ORDER BY trade_date",
        (min_date,),
    ).fetchall()
    con.close()
    exact: dict[tuple[str, str], str] = {}
    by_code: dict[str, list[tuple[str, str]]] = {}
    for dt, sc, pn in rows:
        d = str(dt)[:10]
        c6 = str(sc)[:6].zfill(6)
        p = str(pn or "").strip()
        if p:
            exact[(d, c6)] = p
            by_code.setdefault(c6, []).append((d, p))
    return exact, by_code


def lookup_pit_plate(code6: str, sig_date: str, exact: dict, by_code: dict, max_lookback_days: int = 7) -> str:
    p = exact.get((sig_date, code6), "")
    if p:
        return p
    hist = by_code.get(code6)
    if not hist:
        return ""
    for d, pl in reversed(hist):
        if d <= sig_date:
            # rough calendar check <= 10 calendar days (~7 trading days)
            if (int(sig_date[:4]) * 365 + int(sig_date[5:7]) * 31 + int(sig_date[8:10])) - (
                int(d[:4]) * 365 + int(d[5:7]) * 31 + int(d[8:10])
            ) <= max_lookback_days + 4:
                return pl
            break
    return ""

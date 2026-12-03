#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_thm_pit_builders.py — Strictly PIT (<= end_cutoff), Zero-Financial Builders for:
  - Dynamic KPL + ZT micro tape concept ledger (M1/M1_X/M3/M4)
  - Universal Theme Engine M2/M3 fine & coarse theme counters + 4-stage lifecycle
  - SW2 & SUB_THEME heat lookup (EOD-safe _t1 news + T price vs T+1 09:25 T-close news)
  - US 9 sector baskets (1d/3d/20d) strictly from us_price_db/all_daily.parquet (Zero yfinance)
SQLite strictly ?mode=ro. Zero MAINOP_PRODUCT_PIT / IR_REPORT_CONCEPT_MENTION_PIT.
"""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
KPL_MERGED = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CB_PIT = DATA_DIR / "a_concept_business_pit.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
US_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"

BUILDER_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
if str(BUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(BUILDER_DIR))
import w0_3_theme_dictionary as td  # noqa: E402

GENERIC_NOISE = {
    "", "其他", "ST板块", "ST摘帽", "摘帽", "*ST", "科创板", "创业板", "北交所", "主板",
    "次新股", "核准制次新股", "注册制次新股", "注册制", "新股", "近端次新",
    "业绩增长", "一季报增长", "中报增长", "三季报增长", "年报增长", "业绩预增",
    "年报预增", "中报预增", "一季报预增", "三季报预增", "季报增长",
    "高送转", "填权", "拟减持", "超跌", "股权转让", "ST", "退市整理",
    "公告", "复牌", "回购", "增持", "举牌", "股权激励", "员工持股", "解禁", "定增", "可转债",
}

TAG_ALIASES = {
    "算力概念": "算力", "机器人概念": "机器人", "存储芯片": "存储",
    "CPO/MPO": "CPO", "共封装光学": "CPO", "人工智能概念": "人工智能",
    "新能源汽车概念": "新能源汽车", "新冠药概念": "新冠药", "固态电池概念": "固态电池",
    "低空经济概念": "低空经济", "商业航天概念": "商业航天", "无人机概念": "无人机",
    "无人驾驶概念": "无人驾驶", "光刻机概念": "光刻机", "半导体概念": "半导体",
    "创新药概念": "创新药", "消费电子概念": "消费电子", "华为概念股": "华为概念",
    "VR/AR/MR": "VR/AR",
}

US_SECTOR_BASKETS: dict[str, list[str]] = {
    "AI硬件/光模块": ["NVDA", "AVGO", "MRVL", "COHR", "LITE", "CIEN", "ANET", "VRT", "SMCI", "AAOI", "CRDO", "ALAB", "CLS", "FN"],
    "算力租赁/AI云": ["MSFT", "AMZN", "GOOGL", "META", "ORCL", "PLTR", "SNOW", "NET", "DDOG", "MDB", "CRM", "NOW"],
    "半导体设备芯片": ["TSM", "ASML", "AMAT", "LRCX", "KLAC", "MU", "AMD", "INTC", "TER", "ARM"],
    "机器人/智驾": ["TSLA", "ISRG", "SYM", "ROK", "CGNX", "MBLY", "AUR", "UBER", "RIVN"],
    "商业航天/军工": ["RKLB", "ASTS", "PL", "LMT", "NOC", "RTX", "KTOS", "AVAV", "LHX", "GD"],
    "医药/创新药": ["LLY", "NVO", "AMGN", "GILD", "REGN", "VRTX", "MRNA", "BIIB", "CRSP", "BNTX", "ALNY", "IONS", "TMO", "DHR"],
    "有色黄金": ["NEM", "AEM", "WPM", "RGLD", "KGC", "FNV", "FCX", "SCCO", "AA", "ALB", "SQM"],
    "消费电子/XR": ["AAPL", "QCOM", "SWKS", "QRVO", "GLW"],
    "电力/核电电网": ["CEG", "VST", "CCJ", "OKLO", "ETN", "PWR", "GEV"],
}

US_THEME_KW_RULES: list[tuple[str, list[str]]] = [
    ("AI硬件/光模块", ["光模块", "CPO", "液冷", "铜缆", "高速连接", "印制电路板", "PCB", "服务器", "算力硬件", "光通信", "AI服务器"]),
    ("算力租赁/AI云", ["算力租赁", "算力", "东数西算", "数据中心", "云计算", "ChatGPT", "AIGC", "大模型", "AI应用", "AI语料", "多模态", "AI智能体", "人工智能", "信创", "国产软件", "软件", "大数据", "华为昇腾", "鸿蒙"]),
    ("半导体设备芯片", ["半导体", "芯片", "光刻机", "光刻胶", "存储", "先进封装", "第三代半导体", "集成电路", "晶圆", "PCB设备", "电子特气"]),
    ("机器人/智驾", ["机器人", "减速器", "灵巧手", "电子皮肤", "机器视觉", "传感器", "丝杠", "无人驾驶", "自动驾驶", "智能驾驶", "车路云", "特斯拉", "汽车零部件", "新能源汽车", "新能源车", "汽车整车", "华为汽车"]),
    ("商业航天/军工", ["商业航天", "卫星导航", "卫星互联网", "航天", "低空经济", "飞行汽车", "无人机", "军工", "航空", "航母", "军民融合"]),
    ("医药/创新药", ["创新药", "医药", "中药", "医疗器械", "新冠药", "新冠检测", "病毒防治", "减肥药", "CXO", "CRO", "生物医药", "基因", "合成生物", "眼科", "医美"]),
    ("有色黄金", ["黄金", "有色金属", "稀土", "金属铜", "铜", "金属铝", "铝", "锂矿", "盐湖提锂", "锂电池", "固态电池", "小金属", "钴", "镍", "白银", "钨", "锑"]),
    ("消费电子/XR", ["消费电子", "苹果概念", "VR/AR", "虚拟现实", "MR", "AI眼镜", "端侧AI", "智能穿戴", "折叠屏", "面板", "OLED", "Mini LED", "华为手机", "华为概念"]),
    ("电力/核电电网", ["核电", "可控核聚变", "特高压", "智能电网", "电网", "虚拟电厂", "电力", "绿色电力", "储能", "光伏", "风电", "海缆"]),
]


def norm_tag(tag: str) -> str:
    t = str(tag).strip()
    if not t:
        return ""
    t = TAG_ALIASES.get(t, t)
    if t.endswith("概念") and len(t) >= 4 and t not in {"华为概念", "苹果概念", "小米概念", "AMD概念"}:
        tc = t[:-2]
        if tc in {"算力", "机器人", "储能", "氢能源", "物联网", "区块链", "元宇宙", "工业母机", "数字货币", "信创", "光刻胶", "稀土永磁"}:
            t = tc
    return "" if t in GENERIC_NOISE else t


def parse_kpl_tags_set(raw_items: list[str]) -> set[str]:
    tags: set[str] = set()
    for raw in raw_items:
        for part in re.split(r"[+、,，]", str(raw or "")):
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^(.+?)[(（](.+?)[)）]$", part)
            if m:
                for p_s in (m.group(1), m.group(2)):
                    nt = norm_tag(p_s)
                    if nt:
                        tags.add(nt)
            else:
                nt = norm_tag(part)
                if nt:
                    tags.add(nt)
    return tags - GENERIC_NOISE


def parse_fine_coarse(coarse_plate: str, primary_tag: str, composite_str: str) -> tuple[list[str], list[str]]:
    fine, coarse = [], []
    cp = norm_tag(coarse_plate)
    if cp:
        coarse.append(cp)
    pt = norm_tag(primary_tag)
    if pt:
        fine.append(pt)
    raw = re.split(r"[；;\n。，：:]", str(composite_str or ""), maxsplit=1)[0].strip()
    if len(raw) <= 45 and not re.search(r"\d{4}年|\d+月\d+日", raw):
        for part in raw.split("+"):
            part = part.strip()
            if not part or len(part) > 18:
                continue
            if "(" in part and part.endswith(")"):
                idx = part.index("(")
                outer = norm_tag(part[:idx])
                inner = norm_tag(part[idx + 1 : -1])
                if outer and outer not in coarse:
                    coarse.append(outer)
                if inner:
                    fine.append(inner)
                elif outer:
                    fine.append(outer)
            else:
                t = norm_tag(part)
                if t:
                    fine.append(t)
    fine = list(dict.fromkeys(fine))
    coarse = list(dict.fromkeys(coarse))
    if not fine and coarse:
        fine = list(coarse)
    return fine, coarse


def map_themes_to_us_sector(fine_themes: list[str], coarse_plates: list[str] | None = None) -> str:
    for pool in (fine_themes, coarse_plates or []):
        for tg in pool:
            for sec, kws in US_THEME_KW_RULES:
                if any(kw in tg for kw in kws):
                    return sec
    return ""


def load_us_sector_baskets(end_cutoff: str) -> tuple[list[str], dict[str, dict[str, tuple[float, float, float]]]]:
    """Load US 9 sector baskets (1d, 3d, 20d) strictly <= end_cutoff without yfinance."""
    all_tks = sorted({t for tks in US_SECTOR_BASKETS.values() for t in tks})
    us = pd.read_parquet(US_PARQ, columns=["date", "ticker", "adj_close"])
    us = us[us["ticker"].isin(all_tks)].copy()
    us["dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    us = us[(us["dt"] >= "2020-10-01") & (us["dt"] <= end_cutoff)].sort_values(["ticker", "dt"])
    us = us.drop_duplicates(["ticker", "dt"], keep="last").reset_index(drop=True)
    g = us.groupby("ticker", sort=False)["adj_close"]
    us["r1"] = g.pct_change(1)
    us["r3"] = g.pct_change(3)
    us["r20"] = g.pct_change(20)

    sec_map: dict[str, dict[str, tuple[float, float, float]]] = {}
    all_dts = set()
    for sec, tks in US_SECTOR_BASKETS.items():
        sub = us[us["ticker"].isin(tks)]
        grp = sub.groupby("dt", sort=True)[["r1", "r3", "r20"]].mean()
        d_m = {}
        for dt_s, row in grp.iterrows():
            r1 = float(row["r1"]) if pd.notna(row["r1"]) else np.nan
            r3 = float(row["r3"]) if pd.notna(row["r3"]) else np.nan
            r20 = float(row["r20"]) if pd.notna(row["r20"]) else np.nan
            d_m[str(dt_s)] = (r1, r3, r20)
            all_dts.add(str(dt_s))
        sec_map[sec] = d_m
    return sorted(all_dts), sec_map

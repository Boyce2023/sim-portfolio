#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
theme_config.py — Configuration, strict PIT noise/normalization rules,
US cross-market sector mapping (defined strictly from <=2024 concepts),
and D15 evaluation utilities for Universal Theme Engine V1.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_universal_theme_engine_20261203"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

KPL_JSONL = SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"
FLASH_DB = SIM / "data/flash_news_5y_pit.db"
CB_PIT_PARQUET = SIM / "data/a_concept_business_pit.parquet"
US_PARQUET = SIM / "data/us_price_db/all_daily.parquet"

V11_20CM_CSV = SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/v11_unified_redteam_attack/final_v11_all_scored_signals.csv"
FUSION_CACHE = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk/_cache"
V23_PKL = FUSION_CACHE / "v23_pools_full.pkl"
PX_PKL = FUSION_CACHE / "px_compact_full.pkl"
E2_CAND_PQ = FUSION_CACHE / "e2_cand_full.parquet"
E3_CAND_PQ = FUSION_CACHE / "e3_cand_full.parquet"
E2_BEST_CSV = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2/trades_best.csv"
E2_HYBRID_CSV = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2/trades_hybrid_r2.csv"
E3_BEST_CSV = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_r2/trades_best.csv"

WINDOWS = [
    ("5Y", "2021-01-01", "2026-11-30"),
    ("3Y_24_26", "2024-01-01", "2026-11-30"),
    ("Y2026", "2026-01-01", "2026-11-30"),
    ("IS_21_24", "2021-01-01", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-11-30"),
]

# Pure administrative, board-status, and earnings-calendar tags (not industry themes)
NOISE_TAGS = {
    "ST板块", "ST摘帽", "*ST", "其他", "科创板", "创业板", "北交所", "主板",
    "次新股", "核准制次新股", "注册制次新股", "注册制", "新股", "近端次新",
    "业绩增长", "一季报增长", "中报增长", "三季报增长", "年报增长",
    "年报预增", "中报预增", "一季报预增", "三季报预增", "季报增长",
    "高送转", "填权", "超跌", "公告", "复牌", "回购", "增持", "举牌",
    "股权激励", "员工持股", "拟减持", "解禁", "定增", "可转债", "摘帽",
}

# Purely morphological aliases across 2021-2026 (keeps 算力租赁 vs 华为昇腾 vs CPO distinct!)
TAG_ALIASES = {
    "算力概念": "算力",
    "机器人概念": "机器人",
    "存储芯片": "存储",
    "CPO/MPO": "CPO",
    "共封装光学": "CPO",
    "人工智能概念": "人工智能",
    "新能源汽车概念": "新能源汽车",
    "新冠药概念": "新冠药",
    "固态电池概念": "固态电池",
    "低空经济概念": "低空经济",
    "商业航天概念": "商业航天",
    "无人机概念": "无人机",
    "无人驾驶概念": "无人驾驶",
    "光刻机概念": "光刻机",
    "半导体概念": "半导体",
    "创新药概念": "创新药",
    "消费电子概念": "消费电子",
    "华为概念股": "华为概念",
    "VR/AR/MR": "VR/AR",
}


def norm_tag(tag: str) -> str:
    t = str(tag).strip()
    if not t:
        return ""
    t = TAG_ALIASES.get(t, t)
    if t.endswith("概念") and len(t) >= 4 and t not in {"华为概念", "苹果概念", "小米概念", "AMD概念"}:
        t_cand = t[:-2]
        if t_cand in {"算力", "机器人", "储能", "氢能源", "物联网", "区块链", "元宇宙", "工业母机", "数字货币", "信创", "光刻胶", "稀土永磁"}:
            t = t_cand
    return "" if t in NOISE_TAGS else t


# Module 4: US Cross-Market Sector Baskets (all tickers verified in us_price_db/all_daily.parquet)
US_SECTOR_BASKETS = {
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

# Deterministic keyword -> US sector priority rules (fine tag first!)
US_THEME_KW_RULES = [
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


def map_themes_to_us_sectors(fine_themes: list[str], coarse_plates: list[str] | None = None) -> list[str]:
    """Map PIT fine themes (fallback coarse plates) to ordered US sector names."""
    matched: list[str] = []
    seen = set()
    for pool in (fine_themes, coarse_plates or []):
        for tg in pool:
            for sec, kws in US_THEME_KW_RULES:
                if sec in seen:
                    continue
                if any(kw in tg for kw in kws):
                    matched.append(sec)
                    seen.add(sec)
        if matched:
            break
    return matched

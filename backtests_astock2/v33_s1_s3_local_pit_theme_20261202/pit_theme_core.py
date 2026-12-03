#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
pit_theme_core.py
Strictly causal local PIT theme state engine (zero static snapshot, zero financial fields).
Combines KPL daily plates (kpl_plates_2018_2026_merged.jsonl) + a_concept_business_pit.parquet
(ONLY KPL_CONCEPT_FIRST_ADD_PIT and IR_REPORT_CONCEPT_MENTION_PIT) strictly <= cutoff_date.
"""
from __future__ import annotations

from collections import defaultdict, deque
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DATA_DIR = SIM / "data"
KPL_MERGED = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CONCEPT_PIT = DATA_DIR / "a_concept_business_pit.parquet"
HEAT_PIT = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"

NOISE_PLATES = frozenset({
    "其他", "ST板块", "ST摘帽", "次新股", "新股与次新股", "新股",
    "业绩增长", "业绩预增", "年报增长", "一季报增长", "中报增长", "三季报增长",
    "高送转", "送转填权", "再融资", "公告", "资产管理", "专精特新", "行业龙头", "超跌",
    "股权转让", "实控人变更", "国有企业", "并购重组", "科创板", "创投", "壳资源",
    "长三角", "珠三角", "粤港澳", "京津冀", "一带一路", "中字头", "高股息",
    "人民币贬值受益", "知识产权", "昨日连板", "昨日涨停", "昨日触板",
    "大盘股", "小盘股", "融资融券", "分红", "回购", "复牌", "摘帽",
})
NOISE_RE = re.compile(
    r"预增|增长|年报|季报|中报|壳资源|填权|送转|分红|ST|摘帽|公告|并购|重组|股权|转让|举牌|回购|实控|国资|"
    r"长三角|珠三角|粤港澳|京津冀|一带一路|自贸区|新区|深圳|上海|新疆|西藏|海南|福建|广东|浙江|江苏|四川|北京|"
    r"科创板|创业板|次新|新股|昨日|连板|涨停|跌停|触板|反包|超跌|高股息|中字头|融资融券|大盘|小盘|沪股通|深股通|破净|低价"
)


def is_noise_plate(pn: str) -> bool:
    return (not pn) or (pn in NOISE_PLATES) or bool(NOISE_RE.search(pn))


def load_pit_theme_sources(cutoff_date: str, codes: np.ndarray) -> dict:
    """Load KPL plates and non-financial PIT concept events strictly <= cutoff_date."""
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    kpl_by_d: dict[str, list[tuple[str, list[int]]]] = {}
    with open(KPL_MERGED, "r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            d = str(o.get("date", ""))[:10]
            if not d or d > cutoff_date:
                continue
            pls = []
            for p in o.get("plates", []):
                pn = str(p.get("plate", "")).strip()
                if is_noise_plate(pn):
                    continue
                js = [c2j[str(s[0]).zfill(6)] for s in p.get("stocks", []) if s and str(s[0]).zfill(6) in c2j]
                if js:
                    pls.append((pn, js))
            if pls:
                kpl_by_d[d] = pls

    pit = pd.read_parquet(
        CONCEPT_PIT,
        columns=["record_type", "pit_avail_date", "mainop_type", "code", "item_name"],
    )
    pit = pit[
        pit["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])
        & (pit["pit_avail_date"].astype(str).str[:10] <= cutoff_date)
    ].copy()
    pit["d"] = pit["pit_avail_date"].astype(str).str[:10]
    pit["c6"] = pit["code"].astype(str).str.zfill(6)
    pit["item"] = pit["item_name"].astype(str).str.strip()
    pit["is_br"] = pit["mainop_type"].astype(str) == "broker_report"
    pit = pit[(~pit["item"].map(is_noise_plate)) & pit["c6"].isin(c2j)]
    pit = pit.sort_values(["d", "c6", "item"]).reset_index(drop=True)

    pit_events: list[tuple[str, int, str, int, bool]] = []
    # (eff_avail_date, j, theme, is_ir, is_br)
    for r in pit.itertuples(index=False):
        pit_events.append((
            r.d,
            c2j[r.c6],
            r.item,
            1 if r.record_type == "IR_REPORT_CONCEPT_MENTION_PIT" else 0,
            bool(r.is_br),
        ))
    del pit
    return {"c2j": c2j, "kpl_by_d": kpl_by_d, "pit_events": pit_events}


def load_sw2_inst_matrix(nf_dir: Path, dates_ev: np.ndarray, cutoff_date: str) -> tuple[np.ndarray, list[str], int]:
    """Load strictly causal SW2 3-layer inst_lead_minus_retail_lag_t1 aligned to dates_ev."""
    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw2_names = list(sw_vocab["sw2"])
    unk2 = int(sw_vocab["unk2"])
    k2 = len(sw2_names)
    s2i = {nm: i for i, nm in enumerate(sw2_names)}
    d2i = {str(d): i for i, d in enumerate(dates_ev)}

    ih = pd.read_parquet(
        HEAT_PIT,
        columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"],
    )
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] <= cutoff_date)]
    mat = np.full((len(dates_ev), k2), np.nan, dtype=np.float32)
    for r in ih.itertuples(index=False):
        ti = d2i.get(r.d, -1)
        ki = s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
            mat[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
    del ih
    return mat, sw2_names, unk2


def map_theme_to_us_chain(theme_name: str) -> int:
    """Fixed a-priori mapping from KPL/IR concept names to the 7 US_CHAINS buckets (0..6, -1=none)."""
    pn = theme_name
    # 0: NVDA/AVGO/TSM/ANET/COHR/LITE/VRT (AI compute, optical, servers, liquid cooling, Huawei AI)
    if any(k in pn for k in ("算力", "光通信", "光模块", "CPO", "液冷", "数据中心", "服务器", "5G", "6G", "云计算", "东数西算", "华为昇腾", "华为海思", "高速铜缆", "交换机", "人工智能", "AIGC", "AI", "大模型")) or ("通信" in pn and "卫星" not in pn):
        return 0
    # 1: ASML/AMAT/LRCX/KLAC/MU (Semiconductors, chips, memory, lithography, PCB/electronic materials)
    if any(k in pn for k in ("芯片", "半导体", "存储", "光刻", "先进封装", "Chiplet", "EDA", "第三代半", "碳化硅", "PCB", "电子化学品", "晶圆", "集成电路", "MCU", "传感器")):
        return 1
    # 2: ETN/PWR/EME/FIX/GEV (Power grid, smart grid, robotics, industrial automation, nuclear, power eq)
    if any(k in pn for k in ("电网", "特高压", "电力", "核电", "虚拟电厂", "机器人", "减速器", "工业母机", "自动化", "机器视觉", "柴发", "燃气轮机", "可控核聚变")):
        return 2
    # 3: TSLA/ENPH/FSLR (EV, autonomous driving, lithium, energy storage, solar, wind)
    if any(k in pn for k in ("锂电池", "固态电池", "储能", "光伏", "风电", "新能源车", "新能源汽车", "汽车", "无人驾驶", "智能驾驶", "充换电", "充电桩", "钠电池")):
        return 3
    # 4: AAPL (Consumer electronics, Apple chain, VR/AR, foldables)
    if any(k in pn for k in ("消费电子", "苹果", "果链", "折叠屏", "MR", "VR", "AR", "智能穿戴", "无线耳机", "AI手机", "AIPC")):
        return 4
    # 5: LLY/NVO/VRTX/REGN (Pharma, biotech, medical devices, CXO)
    if any(k in pn for k in ("医药", "创新药", "中药", "医疗", "减肥药", "GLP", "ADC", "CXO", "合成生物", "基因", "脑机接口", "眼科", "医美")):
        return 5
    # 6: FCX/SCCO/NEM/XOM/CVX (Gold, copper, metals, rare earth, oil, gas, coal)
    if any(k in pn for k in ("黄金", "贵金属", "有色", "稀土", "小金属", "铜", "铝", "锂矿", "煤炭", "油气", "石油", "天然气", "化工", "磷化工", "钛白粉")):
        return 6
    return -1

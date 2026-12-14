#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
theme_engine_v1_pit.py — V23.1 Reusable Strictly-PIT Theme Upgrade Engine (Draft for Production)
==================================================================================================
Covers the 3 approved V23.1 strategy upgrades with unified Point-In-Time (<= T0 / <= T 09:25:00)
feature extraction, zero train-serve skew, and graceful live degradation:
  1. 20cm (s_20cm_deepopen): 4-Factor Supplementary Scorecard (S_20cm_Theme)
     - M1 Pioneer No-Siphon (+4) / Island (-4) / M2 Dead Narrative (-5) / M4 Auction Crash (-6)
     - Filter gate: (base_score + S_20cm_Theme) >= 80; multi-stock day ranking preserves pure base_score
  2. Fangong (s_fangong / jiushi): 5-Factor Supplementary Scorecard (S_Fangong_Theme)
     - M1 Breadth (+2/-2) / Big Yizi (-3) / M2 Narrative Coiled Spring (+2) / M3 Stale >90d (-2) / M4 T0 Yizi (-2)
     - Additive re-ranking: M4_PureTape_Integer + S_Fangong_Theme -> Top 3 Equal-Weight Basket
  3. High Dragon (s_high): Track-1 Dual Mine-Clearing + Track-2 M1 3d Pioneer Share Sweet Zone (4%, 22%]
     - Dual Veto: US mapped sector/chain overnight ret < -3% OR Early_Launch_D1_D3 lifecycle stage
     - M1 Sweet Zone Bonus: +6 score boost applied ONLY to candidates already passing >= 88

Iron Laws:
  - Zero yfinance (D12): reads local Parquet / KPL JSONL / SQLite (mode=ro) / Tencent quotes only.
  - Physical truncation parity: all historical queries filter strictly <= cutoff_date.
  - Zero side-effects on production caches or portfolio_state.json.
"""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
KPL_MERGED_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
KPL_V2_JSONL = ROOT / "news-dashboard/output/kpl_plates_v2.jsonl"
THS_ZT_DIR = DATA_DIR / "ths_limit_up_daily"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
HEAT_PIT_PQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"
FLASH_DELTA_PQ = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet"
US_ALL_PQ = DATA_DIR / "us_price_db/all_daily.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

GENERIC_NOISE = {
    "", "其他", "ST板块", "ST摘帽", "*ST", "摘帽", "次新股", "核准制次新股", "注册制次新股",
    "注册制", "新股", "近端次新", "科创板", "创业板", "北交所", "主板",
    "业绩增长", "一季报增长", "中报增长", "三季报增长", "年报增长",
    "年报预增", "中报预增", "一季报预增", "三季报预增", "季报增长",
    "高送转", "填权", "超跌", "公告", "复牌", "回购", "增持", "举牌",
    "股权激励", "员工持股", "拟减持", "解禁", "定增", "可转债", "ST", "退市整理",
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

US_CHAINS_S4: dict[int, list[str]] = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}


def norm_tag_t1(tag: str) -> str:
    t = str(tag).strip()
    if not t:
        return ""
    t = TAG_ALIASES.get(t, t)
    if t.endswith("概念") and len(t) >= 4 and t not in {"华为概念", "苹果概念", "小米概念", "AMD概念"}:
        t_cand = t[:-2]
        if t_cand in {"算力", "机器人", "储能", "氢能源", "物联网", "区块链", "元宇宙", "工业母机", "数字货币", "信创", "光刻胶", "稀土永磁"}:
            t = t_cand
    return "" if t in GENERIC_NOISE else t


def parse_t2_tags(raw_items: list[str]) -> set[str]:
    tags: set[str] = set()
    for raw in raw_items:
        for part in re.split(r"[+、,，]", str(raw or "")):
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^(.+?)[(（](.+?)[)）]$", part)
            if m:
                tags.add(m.group(1).strip())
                tags.add(m.group(2).strip())
            else:
                tags.add(part)
    return tags - GENERIC_NOISE


def parse_t1_tags(coarse_plate: str, primary_tag: str, composite_str: str) -> tuple[list[str], list[str]]:
    fine, coarse = [], []
    cp = norm_tag_t1(coarse_plate)
    if cp:
        coarse.append(cp)
    pt = norm_tag_t1(primary_tag)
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
                outer = norm_tag_t1(part[:idx])
                inner = norm_tag_t1(part[idx + 1 : -1])
                if outer and outer not in coarse:
                    coarse.append(outer)
                if inner:
                    fine.append(inner)
                elif outer:
                    fine.append(outer)
            else:
                t = norm_tag_t1(part)
                if t:
                    fine.append(t)
    fine = list(dict.fromkeys(fine))
    coarse = list(dict.fromkeys(coarse))
    if not fine and coarse:
        fine = list(coarse)
    return fine, coarse


def map_themes_to_us_sectors(fine_themes: list[str], coarse_plates: list[str] | None = None) -> list[str]:
    matched: list[str] = []
    seen: set[str] = set()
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


def map_theme_to_us_chain(theme_name: str) -> int:
    pn = str(theme_name or "")
    if any(k in pn for k in ("算力", "光通信", "光模块", "CPO", "液冷", "数据中心", "服务器", "5G", "6G", "云计算", "东数西算", "华为昇腾", "华为海思", "高速铜缆", "交换机", "人工智能", "AIGC", "AI", "大模型")) or ("通信" in pn and "卫星" not in pn):
        return 0
    if any(k in pn for k in ("芯片", "半导体", "存储", "光刻", "先进封装", "Chiplet", "EDA", "第三代半", "碳化硅", "PCB", "电子化学品", "晶圆", "集成电路", "MCU", "传感器")):
        return 1
    if any(k in pn for k in ("电网", "特高压", "电力", "核电", "虚拟电厂", "机器人", "减速器", "工业母机", "自动化", "机器视觉", "柴发", "燃气轮机", "可控核聚变")):
        return 2
    if any(k in pn for k in ("锂电池", "固态电池", "储能", "光伏", "风电", "新能源车", "新能源汽车", "汽车", "无人驾驶", "智能驾驶", "充换电", "充电桩", "钠电池")):
        return 3
    if any(k in pn for k in ("消费电子", "苹果", "果链", "折叠屏", "MR", "VR", "AR", "智能穿戴", "无线耳机", "AI手机", "AIPC")):
        return 4
    if any(k in pn for k in ("医药", "创新药", "中药", "医疗", "减肥药", "GLP", "ADC", "CXO", "合成生物", "基因", "脑机接口", "眼科", "医美")):
        return 5
    if any(k in pn for k in ("黄金", "贵金属", "有色", "稀土", "小金属", "铜", "铝", "锂矿", "煤炭", "油气", "石油", "天然气", "化工", "磷化工", "钛白粉")):
        return 6
    return -1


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


def _build_sw2014_crosswalk(sw_df: pd.DataFrame) -> dict[str, str]:
    sw21 = sw_df[sw_df["is_sw2021"]].copy()
    sw14 = sw_df[~sw_df["is_sw2021"]].copy()
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    if m.empty:
        return {}
    cw = m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort").drop_duplicates("industry_code", keep="first")
    return dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))


class ThemeEnginePIT:
    """Strictly causal Point-In-Time (<= cutoff) context for backtesting and live 09:25 execution."""

    def __init__(self, cutoff: str, start_date: str = "2020-08-24", live_mode: bool = False, us_cutoff: str | None = None) -> None:
        self.cutoff = str(cutoff)[:10]
        self.start_date = str(start_date)[:10]
        self.live_mode = bool(live_mode)
        self.us_cutoff = str(us_cutoff)[:10] if us_cutoff else self.cutoff
        self.bridge_error: str | None = None
        self._load_all()

    def _load_all(self) -> None:
        cutoff = self.cutoff
        # 1. SW2 PIT mapping (strictly start_date <= cutoff)
        sw = pd.read_parquet(SW_PIT_PQ)
        sw_cut = sw[sw["start_date"].astype(str).str[:10] <= cutoff].copy()
        xwalk = _build_sw2014_crosswalk(sw_cut)
        sw_cut["sw2_res"] = sw_cut["sw2"].fillna(sw_cut["industry_code"].map(xwalk))
        sw_cut = sw_cut[sw_cut["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")
        self.sw2_hist: dict[str, tuple[list[str], list[str], list[str]]] = {}
        tmp_sw: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for r in sw_cut.itertuples(index=False):
            tmp_sw[str(r.code).zfill(6)].append((str(r.start_date)[:10], str(r.sw1 or ""), str(r.sw2_res)))
        for c6, lst in tmp_sw.items():
            self.sw2_hist[c6] = ([x[0] for x in lst], [x[1] for x in lst], [x[2] for x in lst])

        # 2. A-share daily market matrices strictly <= cutoff
        cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
        flt = (ds.field("date") >= pd.Timestamp(self.start_date)) & (ds.field("date") <= pd.Timestamp(cutoff))
        parts = [ds.dataset(A_DAILY_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()]
        if not self.live_mode and A_DELISTED_PQ.exists():
            d_p = ds.dataset(A_DELISTED_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
            if not d_p.empty:
                parts[0]["dl"] = 0
                d_p["dl"] = 1
                parts.append(d_p)
        else:
            parts[0]["dl"] = 0
        raw = pd.concat(parts, ignore_index=True)
        del parts
        raw["c6"] = raw["ticker"].astype(str).str[:6]
        raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
        raw = raw[
            raw["ticker"].str.endswith((".SH", ".SZ"))
            & raw["c6"].str.startswith(("00", "30", "60", "688", "689"))
            & (raw["close"] > 0)
        ].sort_values(["c6", "dt", "dl"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

        self.cal = sorted(raw["dt"].unique().tolist())
        self.codes = sorted(raw["c6"].unique().tolist())
        self.d2i = {d: i for i, d in enumerate(self.cal)}
        self.c2j = {c: j for j, c in enumerate(self.codes)}
        T, N = len(self.cal), len(self.codes)
        self.T, self.N = T, N

        ti = raw["dt"].map(self.d2i).to_numpy(np.int32)
        jj = raw["c6"].map(self.c2j).to_numpy(np.int32)
        ac = np.full((T, N), np.nan, dtype=np.float32)
        ao = np.full((T, N), np.nan, dtype=np.float32)
        ah = np.full((T, N), np.nan, dtype=np.float32)
        al = np.full((T, N), np.nan, dtype=np.float32)
        amt = np.zeros((T, N), dtype=np.float32)
        ht = np.zeros((T, N), dtype=bool)
        ac_u = np.where(raw["adj_close"].notna() & (raw["adj_close"].to_numpy(np.float64) > 0), raw["adj_close"].to_numpy(np.float64), raw["close"].to_numpy(np.float64))
        sc_r = ac_u / raw["close"].to_numpy(np.float64)
        ac[ti, jj] = ac_u.astype(np.float32)
        ao[ti, jj] = (raw["open"].to_numpy(np.float64) * sc_r).astype(np.float32)
        ah[ti, jj] = (raw["high"].to_numpy(np.float64) * sc_r).astype(np.float32)
        al[ti, jj] = (raw["low"].to_numpy(np.float64) * sc_r).astype(np.float32)
        amt[ti, jj] = raw["amount"].fillna(0.0).to_numpy(np.float32)
        ht[ti, jj] = (raw["volume"].to_numpy(np.float64) > 0) & (raw["open"].to_numpy(np.float64) > 0)
        del raw

        ac_ff = pd.DataFrame(ac).ffill().to_numpy(np.float32)
        pac = np.full((T, N), np.nan, dtype=np.float32)
        pac[1:] = ac_ff[:-1]
        is_20 = np.array([c.startswith(("30", "688", "689")) for c in self.codes], dtype=bool)
        lim = np.where(is_20, 0.20, 0.10)[None, :].astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            op_pct = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
            ret_1d = np.where(ht & (pac > 0), ac / pac - 1.0, np.nan).astype(np.float32)
        self.op_pct = op_pct
        self.amt = amt
        self.ht = ht
        self.is_20 = is_20
        self.is_yizi_open = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_pct >= lim - 0.003)
        self.is_open_zt = ht & (op_pct >= lim - 0.003)
        self.is_zt_px = ht & (ret_1d >= lim - 0.004) & (np.abs(ac - ah) <= np.maximum(ah * 1e-4, 1e-4))
        self._live_ret_1d = ret_1d if (self.live_mode and cutoff > "2026-11-11") else None
        del ac, ao, ah, al, ac_ff, pac, ret_1d

        # 3. KPL + ZT micro tape <= cutoff
        self._load_kpl_zt(cutoff)
        # 4. SW2 flash heat + cross-sectional ret5 rank <= cutoff
        self._load_sw2_heat(cutoff)
        self._live_ret_1d = None
        # 5. US Sector + US_CHAINS_S4 returns strictly <= us_cutoff (prevents leak past buy_date)
        self._load_us_data(self.us_cutoff)

    def _load_kpl_zt(self, cutoff: str) -> None:
        d2i, c2j, T = self.d2i, self.c2j, self.T
        kpl_t2: dict[tuple[str, str], set[str]] = {}
        t1_daily: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        kpl_by_dt: dict[str, list[dict]] = {}
        for kpl_fp in (KPL_MERGED_JSONL, KPL_V2_JSONL):
            if not kpl_fp.exists():
                continue
            with open(kpl_fp, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    dt = str(d.get("date", ""))[:10]
                    if dt < "2021-01-01" or dt > cutoff or dt not in d2i:
                        continue
                    pls = d.get("plates", [])
                    if not pls:
                        continue
                    if dt not in kpl_by_dt or kpl_fp == KPL_V2_JSONL:
                        kpl_by_dt[dt] = pls
        for dt, pls in sorted(kpl_by_dt.items()):
            for p in pls:
                pl = str(p.get("plate", "")).strip()
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    raw_l = [pl, st[2] if len(st) > 2 else "", st[3] if len(st) > 3 else ""]
                    tags = parse_t2_tags(raw_l)
                    if tags:
                        kpl_t2.setdefault((dt, c6), set()).update(tags)
                    fn, co = parse_t1_tags(pl, st[2] if len(st) > 2 else "", st[3] if len(st) > 3 else "")
                    rec = t1_daily[dt].get(c6)
                    if rec is None:
                        t1_daily[dt][c6] = {"board": 1, "fine": fn, "coarse": co}
                    else:
                        rec["fine"] = list(dict.fromkeys(rec["fine"] + fn))
                        rec["coarse"] = list(dict.fromkeys(rec["coarse"] + co))

        conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
        zt_df = pd.read_sql_query(
            "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, board_count, open_board_count, plate_name, reason_desc "
            "FROM zt_micro_tape WHERE trade_date >= '2021-01-01' AND trade_date <= ?",
            conn, params=(cutoff,),
        )
        conn.close()
        zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
        zt_df["dt"] = zt_df["trade_date"].astype(str).str[:10]
        zt_df = zt_df[zt_df["c6"].isin(c2j) & zt_df["dt"].isin(d2i)].copy()
        zt_df = zt_df[~zt_df["sec_name"].fillna("").astype(str).str.contains("ST|退", regex=True)].reset_index(drop=True)

        self.stock_zt_events: dict[str, list[tuple[int, set[str]]]] = defaultdict(list)
        self.concept_daily: list[dict[str, dict[str, Any]]] = [defaultdict(lambda: {
            "zt_cnt": 0, "yizi_cnt": 0, "early_turn_cnt": 0, "big_yizi_cnt": 0,
            "max_board": 0, "pion_w": 0.0, "zt_j": [],
        }) for _ in range(T)]
        self.day_tot_pion_w = np.zeros(T, dtype=np.float64)

        for r in zt_df.itertuples(index=False):
            ti, j = d2i[r.dt], c2j[r.c6]
            fn1, co1 = parse_t1_tags(r.plate_name or "", "", r.reason_desc or "")
            bc_i = 1 if pd.isna(r.board_count) else int(r.board_count)
            rec1 = t1_daily[r.dt].get(r.c6)
            if rec1 is None:
                t1_daily[r.dt][r.c6] = {"board": bc_i, "fine": fn1, "coarse": co1}
            else:
                rec1["board"] = max(rec1["board"], bc_i)
                if fn1: rec1["fine"] = list(dict.fromkeys(rec1["fine"] + fn1))
                if co1: rec1["coarse"] = list(dict.fromkeys(rec1["coarse"] + co1))

            tags = kpl_t2.get((r.dt, r.c6))
            if not tags:
                fb = [str(r.plate_name or "")]
                head = str(r.reason_desc or "").split("；")[0].split(";")[0].strip()
                if 1 <= len(head) <= 18:
                    fb.append(head)
                tags = parse_t2_tags(fb)
            if not tags:
                continue
            self.stock_zt_events[r.c6].append((ti, tags))
            fst = str(r.first_seal_time or "15:00:00")
            obc = 0 if pd.isna(r.open_board_count) else int(r.open_board_count)
            sa = 0.0 if pd.isna(r.seal_amount) else float(r.seal_amount)
            day_amt = float(self.amt[ti, j])
            seal_r = sa / day_amt if day_amt > 1e5 else 0.0
            is_yizi = (fst <= "09:30:00") and (obc == 0)
            is_early_turn = (not is_yizi) and (fst > "09:25:00") and (fst <= "09:45:00")
            is_big_yizi = is_yizi and ((sa >= 1e8) or (seal_r >= 0.30))
            is_hi_board = bc_i >= 3
            pw = 1.5 * float(is_early_turn) + 1.0 * float(is_big_yizi) + 2.0 * float(is_hi_board)
            if pw == 0.0 and fst <= "10:00:00":
                pw = 0.5
            self.day_tot_pion_w[ti] += pw
            cd_t = self.concept_daily[ti]
            for c in tags:
                st = cd_t[c]
                st["zt_cnt"] += 1
                st["yizi_cnt"] += int(is_yizi)
                st["early_turn_cnt"] += int(is_early_turn)
                st["big_yizi_cnt"] += int(is_big_yizi)
                if bc_i > st["max_board"]:
                    st["max_board"] = bc_i
                st["pion_w"] += pw
                st["zt_j"].append(j)

        for c6 in self.stock_zt_events:
            self.stock_zt_events[c6].sort(key=lambda x: x[0])

        # CB fallback <= cutoff
        cb = pd.read_parquet(CB_PIT_PQ, columns=["record_type", "pit_avail_date", "code", "item_name"])
        cb = cb[cb["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])].copy()
        cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
        cb["c6"] = cb["code"].astype(str).str.zfill(6)
        cb = cb[cb["dt"] <= cutoff].sort_values(["c6", "dt", "record_type", "item_name"], kind="mergesort")
        self.cb_fallback_t2: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.cb_fallback_t1: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for r in cb.itertuples(index=False):
            it = str(r.item_name).strip()
            if it not in GENERIC_NOISE and len(it) <= 18:
                self.cb_fallback_t2[r.c6].append((r.dt, it))
            tg1 = norm_tag_t1(r.item_name)
            if tg1:
                self.cb_fallback_t1[r.c6].append((r.dt, tg1))

        # T1 lifecycle timeline (strictly aligned with module234_features)
        self.t1_dates = sorted(t1_daily.keys())
        self.t1_d2i = {d: i for i, d in enumerate(self.t1_dates)}
        self.t1_stock_hist: dict[str, list[tuple[str, list[str], list[str]]]] = defaultdict(list)
        self.t1_fine_zt, self.t1_fine_ge3, self.t1_fine_maxb = [], [], []
        for dt in self.t1_dates:
            fz, fg, fm = Counter(), Counter(), Counter()
            for c6, info in t1_daily[dt].items():
                if info["fine"] or info["coarse"]:
                    self.t1_stock_hist[c6].append((dt, info["fine"], info["coarse"]))
                b = info["board"]
                for f in info["fine"]:
                    fz[f] += 1
                    if b >= 3: fg[f] += 1
                    if b > fm[f]: fm[f] = b
            self.t1_fine_zt.append(fz); self.t1_fine_ge3.append(fg); self.t1_fine_maxb.append(fm)

    def _load_sw2_heat(self, cutoff: str) -> None:
        h = pd.read_parquet(HEAT_PIT_PQ)
        h = h[(h["theme_layer"] == "SW2") & (h["trade_date"].astype(str).str[:10] <= cutoff)].copy()
        self.sw2_lu: dict[tuple[str, str], tuple[int, float, float, float]] = {}
        all_sw2: set[str] = set()
        for r in h.itertuples(index=False):
            s2 = str(r.theme_name)
            dt = str(r.trade_date)[:10]
            all_sw2.add(s2)
            self.sw2_lu[(s2, dt)] = (
                int(r.flash_avail_flag or 0),
                float(r.share_pct_rank_5d) if pd.notna(r.share_pct_rank_5d) else np.nan,
                float(r.heat_z_60d) if pd.notna(r.heat_z_60d) else np.nan,
                float(r.sw2_ew_ret_5d) if pd.notna(r.sw2_ew_ret_5d) else np.nan,
            )

        if self.live_mode and cutoff > "2026-11-11":
            self._bridge_live_sw2_heat(h, cutoff, all_sw2)

        self.sw2_ret5_rk: dict[tuple[str, str], float] = {}
        for dt in self.cal:
            if dt < "2021-01-01":
                continue
            vals = [(s2, self.sw2_lu[(s2, dt)][3]) for s2 in all_sw2 if (s2, dt) in self.sw2_lu and np.isfinite(self.sw2_lu[(s2, dt)][3])]
            if vals:
                vals.sort(key=lambda x: x[1])
                n_r = len(vals)
                for idx_r, (s2, _) in enumerate(vals):
                    self.sw2_ret5_rk[(s2, dt)] = (idx_r + 0.5) / n_r

    def _bridge_live_sw2_heat(self, h_hist: pd.DataFrame, cutoff: str, all_sw2: set[str]) -> None:
        """Extend SW2 M2 flash heat past 2026-11-11 in live mode via flash_news_delta.parquet + AC matcher."""
        try:
            bdir = SIM / "backtests_astock2/v4_wave0_data_builders"
            if str(bdir) not in sys.path:
                sys.path.insert(0, str(bdir))
            import ctypes
            import w0_3_theme_dictionary as td
            import w0_3_scanners as sc_mod

            sw2_list = sorted(all_sw2)
            if not sw2_list or not FLASH_DELTA_PQ.exists():
                return
            s2i = {s: i for i, s in enumerate(sw2_list)}
            k2 = len(sw2_list)
            cal_arr = np.array(self.cal, dtype="<U10")
            m_len = len(cal_arr)
            d2i_l = {d: i for i, d in enumerate(self.cal)}

            fl_cnt = np.zeros((m_len, k2), dtype=np.float64)
            fl_av = np.zeros(m_len, dtype=bool)
            for r in h_hist[h_hist["trade_date"].astype(str).str[:10] <= "2026-11-11"].itertuples(index=False):
                ti = d2i_l.get(str(r.trade_date)[:10], -1)
                ki = s2i.get(str(r.theme_name), -1)
                if ti >= 0 and ki >= 0:
                    if pd.notna(r.flash_cnt):
                        fl_cnt[ti, ki] = float(r.flash_cnt)
                    if int(r.flash_avail_flag or 0) > 0:
                        fl_av[ti] = True

            rows_fl: list[tuple[str, str, str]] = []
            if FLASH_DB.exists():
                cf = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
                rows_fl.extend(cf.execute(
                    "SELECT pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst >= '2026-11-11 15:00:00' AND pub_datetime_cst <= ?",
                    ("2026-11-11 21:49:05",),
                ).fetchall())
                cf.close()
            fl_d = pd.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst", "title", "content"])
            fl_d = fl_d[fl_d["pub_datetime_cst"].astype(str).str[:10] <= cutoff]
            if not fl_d.empty:
                rows_fl.extend(zip(fl_d["pub_datetime_cst"].astype(str), fl_d["title"].astype(str), fl_d["content"].astype(str)))
            if not rows_fl:
                return

            sw2_ac, _, hist_sw2 = td.load_pit_sw2_table(cutoff)
            ac_to_k2 = {i: s2i[nm] for i, nm in enumerate(sw2_ac) if nm in s2i}
            lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(True, cutoff, set(hist_sw2.keys()), sw2_ac)
            out_buf = (ctypes.c_int32 * 512)()
            gold_wi = s2i.get("贵金属", -1)
            fl_tot = np.zeros(m_len, dtype=np.int32)

            pdts = [str(r[0] or "") for r in rows_fl]
            dp = np.array([x[:10] for x in pdts], "<U10")
            tp = np.array([x[11:19] or "00:00:00" for x in pdts], "<U8")
            pl = np.searchsorted(cal_arr, dp, side="left")
            pr = np.searchsorted(cal_arr, dp, side="right")
            is_tr = (pl < m_len) & (cal_arr[np.minimum(pl, m_len - 1)] == dp)
            ei_arr = np.where(is_tr & (tp < "15:00:00"), pl, pr).astype(np.int32)

            for ti_l, (pdt, ttl, cnt) in zip(ei_arr, rows_fl):
                if ti_l >= m_len or str(cal_arr[ti_l]) <= "2026-11-11":
                    continue
                fl_tot[ti_l] += 1
                txt = f"{ttl or ''}\n{cnt or ''}"
                b = txt.encode("utf-8", errors="ignore")
                n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
                sw2s: set[int] = set()
                d_raw = pdt[:10]
                for k_i in range(n_hits):
                    _, w_ids, sinfo = pat_meta[out_buf[k_i]]
                    for wi_ac in (w_ids or ()):
                        if wi_ac in ac_to_k2:
                            sw2s.add(ac_to_k2[wi_ac])
                    if sinfo and d_raw >= sinfo[1]:
                        s2_nm = td.resolve_stock_sw2_asof(hist_sw2, sinfo[0], d_raw)
                        if s2_nm in s2i:
                            sw2s.add(s2i[s2_nm])
                if gold_wi >= 0 and "黄金" in txt and sc_mod.RE_GOLD.search(txt):
                    sw2s.add(gold_wi)
                if any(ch in txt for ch in ("(", "（", ".S", ".B")):
                    for mc in sc_mod.RE_CODE6_STRICT.finditer(txt):
                        s2_nm = td.resolve_stock_sw2_asof(hist_sw2, mc.group(1), d_raw)
                        if s2_nm in s2i:
                            sw2s.add(s2i[s2_nm])
                for wi_g in sw2s:
                    fl_cnt[ti_l, wi_g] += 1.0
            lib.ac_free(ac_obj)

            for di in range(m_len):
                if str(cal_arr[di]) > "2026-11-11":
                    fl_av[di] = fl_tot[di] >= 50

            # 5d rolling share, 60d prior z-score, cross-sectional pct rank
            cs_v = np.cumsum(fl_av.astype(np.int32))
            cs_c = np.cumsum(np.where(fl_av[:, None], fl_cnt, 0.0), axis=0)
            sh5 = np.full((m_len, k2), np.nan, dtype=np.float64)
            for di in range(m_len):
                if not fl_av[di]:
                    continue
                lo = di - 5
                if int(cs_v[di] - (cs_v[lo] if lo >= 0 else 0)) >= 3:
                    rs = cs_c[di] - (cs_c[lo] if lo >= 0 else 0.0)
                    sh5[di] = rs / max(float(rs.sum()), 1.0)

            ok = fl_av[:, None] & np.isfinite(sh5)
            x = np.where(ok, sh5, 0.0)
            cs_k = np.cumsum(ok.astype(np.int32), axis=0)
            cs_x = np.cumsum(x, axis=0)
            cs_x2 = np.cumsum(x * x, axis=0)
            hz60 = np.full((m_len, k2), np.nan, dtype=np.float64)
            for di in range(1, m_len):
                if not fl_av[di]:
                    continue
                hi, lo = di - 1, di - 61
                cnt = cs_k[hi] - (cs_k[lo] if lo >= 0 else 0)
                en = (cnt >= 20) & ok[di]
                if np.any(en):
                    cf = np.maximum(cnt, 1).astype(np.float64)
                    mu = (cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)) / cf
                    var = np.maximum((cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)) / cf - mu * mu, 0.0)
                    sd = np.maximum(np.sqrt(var), 3e-4)
                    hz60[di, en] = (x[di, en] - mu[en]) / sd[en]

            # SW2 5d equal-weight returns past 2026-11-11 (using cached self._live_ret_1d)
            r1d = self._live_ret_1d
            ew1 = np.full((m_len, k2), np.nan, dtype=np.float64)
            if r1d is not None:
                c_sw2_idx = np.array([s2i.get(self._get_sw_asof(c6, cutoff)[1], -1) for c6 in self.codes], dtype=np.int32)
                for di in range(m_len):
                    if str(cal_arr[di]) <= "2026-11-01":
                        continue
                    v_m = self.ht[di] & np.isfinite(r1d[di]) & (c_sw2_idx >= 0)
                    if not np.any(v_m):
                        continue
                    js = np.flatnonzero(v_m)
                    wids = c_sw2_idx[js]
                    sums = np.bincount(wids, weights=r1d[di, js].astype(np.float64), minlength=k2)
                    cnts = np.bincount(wids, minlength=k2)
                    ew1[di] = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)

            for di in range(m_len):
                dt_s = str(cal_arr[di])
                if dt_s <= "2026-11-11" or not fl_av[di]:
                    continue
                rk_s = pd.Series(sh5[di]).rank(pct=True, method="average").to_numpy(float)
                lo5 = max(0, di - 4)
                ew_win = ew1[lo5 : di + 1]
                has_valid_ew = np.any(np.isfinite(ew_win), axis=0)
                ew5_row = np.where(has_valid_ew, np.nanprod(1.0 + ew_win, axis=0) - 1.0, np.nan)
                for ki, s2 in enumerate(sw2_list):
                    prev_t = self.sw2_lu.get((s2, dt_s))
                    ew5_v = prev_t[3] if (prev_t is not None and np.isfinite(prev_t[3])) else float(ew5_row[ki])
                    self.sw2_lu[(s2, dt_s)] = (1, float(rk_s[ki]), float(hz60[di, ki]), ew5_v)
        except Exception as exc:
            self.bridge_error = str(exc)

    def _load_us_data(self, cutoff: str) -> None:
        tks_b = {t for lst in US_SECTOR_BASKETS.values() for t in lst}
        tks_s4 = {t for lst in US_CHAINS_S4.values() for t in lst}
        all_tks = sorted(tks_b | tks_s4)
        us = pd.read_parquet(US_ALL_PQ, columns=["date", "ticker", "adj_close"])
        us = us[us["ticker"].isin(all_tks)].copy()
        us["dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
        us = us[(us["dt"] >= "2020-09-01") & (us["dt"] <= cutoff)].sort_values(["ticker", "dt"])
        us["ret"] = us.groupby("ticker")["adj_close"].pct_change()
        self.us_sec_daily: dict[str, dict[str, float]] = {}
        all_dts: set[str] = set()
        for sec, tks in US_SECTOR_BASKETS.items():
            sub = us[us["ticker"].isin(tks)].dropna(subset=["ret"])
            mp = sub.groupby("dt")["ret"].mean().to_dict()
            self.us_sec_daily[sec] = {str(k): float(v) for k, v in mp.items()}
            all_dts.update(self.us_sec_daily[sec].keys())
        self.us_dates = sorted(all_dts)
        self.us_s4_tk: dict[str, tuple[list[str], np.ndarray]] = {}
        for tk, g in us[us["ticker"].isin(tks_s4)].groupby("ticker", sort=False):
            g = g.drop_duplicates("dt", keep="last").reset_index(drop=True)
            self.us_s4_tk[str(tk)] = (g["dt"].tolist(), g["ret"].to_numpy(float))

    def _get_sw_asof(self, c6: str, dt: str) -> tuple[str, str]:
        rec = self.sw2_hist.get(c6)
        if not rec:
            return "", ""
        dts, s1s, s2s = rec
        pos = bisect.bisect_right(dts, dt) - 1
        return (s1s[pos], s2s[pos]) if pos >= 0 else ("", "")

    def _get_t2_concepts(self, c6: str, t0_idx: int, t0_dt: str) -> set[str]:
        evs = self.stock_zt_events.get(c6, [])
        for ti, tags in reversed(evs):
            if ti == t0_idx: return set(tags)
            if ti < t0_idx: break
        rec: set[str] = set()
        for ti, tags in reversed(evs):
            if t0_idx - 180 <= ti <= t0_idx: rec.update(tags)
            elif ti < t0_idx - 180: break
        if rec:
            return rec
        fb: set[str] = set()
        for ti, tags in reversed(evs):
            if ti <= t0_idx:
                fb.update(tags); break
        for dt_s, it in self.cb_fallback_t2.get(c6, []):
            if dt_s <= t0_dt:
                fb.add(it)
        return fb

    def _get_t1_stage_and_us(self, c6: str, bd: str) -> tuple[str, float, float]:
        t0_pos = bisect.bisect_left(self.t1_dates, bd) - 1
        fine, coarse = [], []
        if t0_pos >= 0:
            prior = [x for x in self.t1_stock_hist.get(c6, []) if x[0] < bd]
            if prior:
                rec = [x for x in prior if self.t1_d2i[x[0]] >= t0_pos - 19]
                use = rec[-3:] if rec else prior[-2:]
                fine = list(dict.fromkeys(t for x in use for t in x[1]))
                coarse = list(dict.fromkeys(t for x in use for t in x[2]))
        if not fine:
            cb_p = [tg for dt, tg in self.cb_fallback_t1.get(c6, []) if dt < bd]
            if cb_p:
                fine = list(dict.fromkeys(cb_p[-5:]))

        # Lifecycle stage strictly <= t0_pos (< bd)
        stage = "Orphan_OneDay_Niche"
        if fine and t0_pos >= 0:
            best_f = max(fine, key=lambda f: (self.t1_fine_zt[t0_pos][f], sum(self.t1_fine_zt[t][f] for t in range(max(0, t0_pos - 4), t0_pos + 1)), f))
            yest_zt = self.t1_fine_zt[t0_pos][best_f]
            r3_max = max((self.t1_fine_zt[k][best_f] for k in range(max(0, t0_pos - 2), t0_pos + 1)), default=0)
            if r3_max >= 2 and yest_zt > 0:
                k = t0_pos
                while k >= 0:
                    if self.t1_fine_zt[k][best_f] >= 2: k -= 1
                    elif k - 1 >= 0 and self.t1_fine_zt[k - 1][best_f] >= 2 and k < t0_pos: k -= 1
                    else: break
                ws = k + 1
                wlen = (t0_pos + 1) - ws
                act10 = sum(1 for t in range(max(0, t0_pos - 9), t0_pos + 1) if self.t1_fine_zt[t][best_f] >= 2)
                mb5 = max((self.t1_fine_maxb[t][best_f] for t in range(max(0, t0_pos - 4), t0_pos + 1)), default=0)
                prev_act = next((t for t in range(ws - 1, max(-1, ws - 180), -1) if self.t1_fine_zt[t][best_f] >= 3 or self.t1_fine_ge3[t][best_f] >= 1), None)
                dgap = (ws - 1 - prev_act) if prev_act is not None else 999
                if wlen <= 3 and 15 <= dgap <= 59:
                    stage = "Dormant_Restart_15_59d"
                elif (wlen >= 4 and mb5 >= 3) or (act10 >= 5 and mb5 >= 3) or (yest_zt >= 6 and mb5 >= 4) or wlen > 3:
                    stage = "Climax_Accel"
                else:
                    stage = "Early_Launch_D1_D3"

        # US overnight ret strictly < bd (<= 4 calendar days, warn if > 2 trading days stale)
        us_secs = map_themes_to_us_sectors(fine, coarse)
        idx_us = bisect.bisect_left(self.us_dates, bd) - 1
        us_ret = np.nan
        if idx_us >= 0 and us_secs:
            us_dt = self.us_dates[idx_us]
            us_td_gap = sum(1 for d_cal in self.cal if us_dt < d_cal < bd)
            if us_td_gap > 2:
                print(
                    f"[WARN theme_engine_v1_pit] us_dt={us_dt} lags buy_date={bd} by {us_td_gap} A-share trading days (>2) for {c6}",
                    file=sys.stderr,
                )
            if (pd.Timestamp(bd) - pd.Timestamp(us_dt)).days <= 4:
                vals = [self.us_sec_daily[s][us_dt] for s in us_secs[:1] if us_dt in self.us_sec_daily[s]]
                if vals:
                    us_ret = float(np.mean(vals))

        # US_CHAINS_S4 1d ret strictly < bd (<= 5 calendar days)
        sw1, sw2 = self._get_sw_asof(c6, bd)
        cid = map_sw_to_us_chain_s4(sw1, sw2)
        if cid < 0 and fine:
            best_f = max(fine, key=lambda f: ((self.t1_fine_zt[t0_pos][f] if t0_pos >= 0 else 0), f))
            cid = map_theme_to_us_chain(best_f)
        us_s4_1d = np.nan
        if cid >= 0:
            v1 = []
            bd_ts = pd.Timestamp(bd)
            for tk in US_CHAINS_S4[cid]:
                tup = self.us_s4_tk.get(tk)
                if not tup: continue
                dts, r1 = tup
                ix = bisect.bisect_left(dts, bd) - 1
                if ix >= 0 and (bd_ts - pd.Timestamp(dts[ix])).days <= 5 and np.isfinite(r1[ix]):
                    v1.append(float(r1[ix]))
            if v1:
                us_s4_1d = float(np.mean(v1))
        return stage, us_ret, us_s4_1d

    def extract_features(self, df_in: pd.DataFrame, code_col: str = "code6", buy_col: str = "buy_date", sig_col: str | None = None, live_open_map: dict[str, float] | None = None) -> pd.DataFrame:
        """Compute full PIT features for a candidate DataFrame strictly <= cutoff."""
        cal, d2i, c2j = self.cal, self.d2i, self.c2j
        prev_dt = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
        cd_list = self.concept_daily
        rows = []

        for r in df_in.itertuples(index=False):
            bdt = str(getattr(r, buy_col))[:10]
            c6 = str(getattr(r, code_col)).split("|")[0].zfill(6)
            if sig_col and getattr(r, sig_col, ""):
                sdt = str(getattr(r, sig_col))[:10]
            elif bdt in prev_dt:
                sdt = prev_dt[bdt]
            else:
                p_i = bisect.bisect_left(cal, bdt) - 1
                sdt = cal[p_i] if p_i >= 0 else ""
            t0_idx = d2i.get(sdt)
            b_idx = d2i.get(bdt)
            if t0_idx is None or c6 not in c2j or ((not self.live_mode) and b_idx is None and live_open_map is None):
                rows.append({"pit_ok": 0, "m1_zt_1d": 0, "m1_early_turn_1d": 0, "m1_big_yizi_1d": 0, "m1_pion_sh_3d": 0.0,
                             "m2_sw2_flash_avail": 0, "m2_sw2_heat_z60": np.nan, "m2_sw2_ew_ret5": np.nan, "m2_sw2_news_minus_px": np.nan,
                             "m3_best_ml_gap": 999, "m4_t0_yizi_cnt": 0, "m4_t1_peer_open_avg": np.nan, "lifecycle_stage": "Orphan_OneDay_Niche",
                             "us_overnight_ret": np.nan, "a2_us_s4_1d": np.nan, "peer_codes": ""})
                continue

            j = c2j[c6]
            tags = self._get_t2_concepts(c6, t0_idx, sdt)
            w3_tot = max(float(sum(self.day_tot_pion_w[max(0, t0_idx - k)] for k in range(3))), 1.0)
            m1_et1 = m1_byz1 = m1_zt1 = 0
            m1_pw3 = m1_sh3 = 0.0
            best_c1, best_c1_z = None, -1
            best_c3, best_c3_z = None, -1

            for c in sorted(tags):
                s0 = cd_list[t0_idx].get(c)
                if s0 is not None:
                    m1_et1 = max(m1_et1, int(s0["early_turn_cnt"]))
                    m1_byz1 = max(m1_byz1, int(s0["big_yizi_cnt"]))
                    m1_zt1 = max(m1_zt1, int(s0["zt_cnt"]))
                    if int(s0["zt_cnt"]) > best_c1_z:
                        best_c1_z, best_c1 = int(s0["zt_cnt"]), c
                pw3, zt3 = 0.0, 0
                for k in range(3):
                    tk = t0_idx - k
                    if tk >= 0 and c in cd_list[tk]:
                        sk = cd_list[tk][c]
                        pw3 += (1.0, 0.7, 0.5)[k] * float(sk["pion_w"])
                        zt3 += int(sk["zt_cnt"])
                if pw3 > m1_pw3:
                    m1_pw3, m1_sh3 = pw3, pw3 / w3_tot
                if zt3 > best_c3_z:
                    best_c3_z, best_c3 = zt3, c

            # M2 SW2 heat strictly on sdt (<= T0)
            _, sw2_nm = self._get_sw_asof(c6, sdt)
            tup_h = self.sw2_lu.get((sw2_nm, sdt)) if sw2_nm else None
            fa = int(tup_h[0]) if tup_h else 0
            fl_rk5 = tup_h[1] if tup_h else np.nan
            hz60 = tup_h[2] if tup_h else np.nan
            ew_r5 = tup_h[3] if tup_h else np.nan
            r5_rk = self.sw2_ret5_rk.get((sw2_nm, sdt), np.nan) if sw2_nm else np.nan
            nmp = (fl_rk5 - r5_rk) if (np.isfinite(fl_rk5) and np.isfinite(r5_rk)) else np.nan

            # M3 Stale concept gap
            best_gap = 999
            for c in sorted(tags):
                s0 = cd_list[t0_idx].get(c)
                if not s0 or int(s0["zt_cnt"]) < 2:
                    continue
                for k in range(1, 121):
                    tk = t0_idx - k
                    if tk < 0: break
                    sk = cd_list[tk].get(c)
                    if sk and (int(sk["zt_cnt"]) >= 8 or int(sk["max_board"]) >= 4):
                        best_gap = min(best_gap, k)
                        break

            # M4 T0 yizi + T+1 09:25 peer open
            c_star = best_c1 if best_c1 is not None else best_c3
            t0_yz, peer_avg, peer_cs = 0, np.nan, []
            if c_star is not None and c_star in cd_list[t0_idx]:
                s_st = cd_list[t0_idx][c_star]
                pjs = [pj for pj in s_st["zt_j"] if pj != j]
                peer_cs = [self.codes[pj] for pj in pjs]
                self_yz = int(self.is_yizi_open[t0_idx, j])
                t0_yz = max(0, int(s_st["yizi_cnt"]) - self_yz)
                if live_open_map is not None:
                    ops = [float(live_open_map[pc]) for pc in peer_cs if pc in live_open_map and np.isfinite(live_open_map[pc])]
                elif b_idx is not None:
                    ops = [float(self.op_pct[b_idx, pj]) for pj in pjs if np.isfinite(self.op_pct[b_idx, pj])]
                else:
                    ops = []
                if ops:
                    peer_avg = float(np.mean(ops))

            stage, us_1d, us_s4_1d = self._get_t1_stage_and_us(c6, bdt)
            rows.append({
                "pit_ok": 1,
                "m1_zt_1d": m1_zt1, "m1_early_turn_1d": m1_et1, "m1_big_yizi_1d": m1_byz1,
                "m1_pion_sh_3d": round(m1_sh3, 6),
                "m2_sw2_flash_avail": fa, "m2_sw2_heat_z60": hz60, "m2_sw2_ew_ret5": ew_r5,
                "m2_sw2_news_minus_px": nmp,
                "m3_best_ml_gap": best_gap,
                "m4_t0_yizi_cnt": t0_yz, "m4_t1_peer_open_avg": peer_avg,
                "lifecycle_stage": stage, "us_overnight_ret": us_1d, "a2_us_s4_1d": us_s4_1d,
                "peer_codes": "|".join(sorted(set(peer_cs))),
            })
        return pd.DataFrame(rows, index=df_in.index)


# =============================================================================
# LOCKED V23.1 STRATEGY SCORERS (Pure, Deterministic, Parameterized for Perturb)
# =============================================================================
def score_20cm_v231(
    df: pd.DataFrame,
    p_et0: int = 4, p_zt0: int = -4, p_dead: int = -5, p_crash: int = -6,
    hz_cut: float = 0.8, px_cut: float = 0.01, cr_cut: float = -0.02,
) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"].fillna(0) == 1).to_numpy(bool)
    zt1 = df["m1_zt_1d"].fillna(0).to_numpy(float)
    et1 = df["m1_early_turn_1d"].fillna(0).to_numpy(float)
    hz = df["m2_sw2_heat_z60"].to_numpy(float)
    px5 = df["m2_sw2_ew_ret5"].to_numpy(float)
    op_avg = df["m4_t1_peer_open_avg"].to_numpy(float)

    s_et0 = np.where((zt1 >= 1) & (et1 == 0), p_et0, 0)
    s_zt0 = np.where(zt1 == 0, p_zt0, 0)
    s_dead = np.where(fa & np.isfinite(hz) & np.isfinite(px5) & (hz >= hz_cut) & (px5 <= px_cut), p_dead, 0)
    s_crash = np.where(np.isfinite(op_avg) & (op_avg < cr_cut), p_crash, 0)
    return pd.Series(s_et0 + s_zt0 + s_dead + s_crash, index=df.index, dtype=float)


def score_fangong_v231(
    df: pd.DataFrame,
    p_zt3: int = 2, p_zt12: int = -2, p_byz: int = -3, p_nmp: int = 2, p_old: int = -2, p_t0yz: int = -2,
    zt_hi: int = 3, nmp_cut: float = 0.30, old_gap: int = 90,
) -> pd.Series:
    fa = (df["m2_sw2_flash_avail"].fillna(0) == 1).to_numpy(bool)
    zt1 = df["m1_zt_1d"].fillna(0).to_numpy(float)
    byz = df["m1_big_yizi_1d"].fillna(0).to_numpy(float)
    nmp = df["m2_sw2_news_minus_px"].to_numpy(float)
    gap = df["m3_best_ml_gap"].fillna(999).to_numpy(float)
    t0yz = df["m4_t0_yizi_cnt"].fillna(0).to_numpy(float)

    s_zt = np.where(zt1 >= zt_hi, p_zt3, np.where((zt1 == 1) | (zt1 == 2), p_zt12, 0))
    s_byz = np.where(byz >= 1, p_byz, 0)
    s_nmp = np.where(fa & np.isfinite(nmp) & (nmp >= nmp_cut), p_nmp, 0)
    s_old = np.where(gap > old_gap, p_old, 0)
    s_t0yz = np.where(t0yz >= 1, p_t0yz, 0)
    return pd.Series(s_zt + s_byz + s_nmp + s_old + s_t0yz, index=df.index, dtype=float)


def eval_high_v231(
    df: pd.DataFrame,
    base_score_col: str = "v20_score",
    us_drop_cut: float = -0.03,
    sh_lo: float = 0.04,
    sh_hi: float = 0.22,
    sweet_bonus: float = 6.0,
) -> pd.DataFrame:
    """Apply Track-1 Dual Mine-Clearing veto + Track-2 M1 sweet-zone bonus (only if base_score >= 88)."""
    us1 = df["us_overnight_ret"].to_numpy(float)
    uss4 = df["a2_us_s4_1d"].to_numpy(float)
    us_drop = (np.isfinite(us1) & (us1 < us_drop_cut)) | (np.isfinite(uss4) & (uss4 < us_drop_cut))
    is_early = (df["lifecycle_stage"].astype(str) == "Early_Launch_D1_D3").to_numpy(bool)
    dual_ok = (~us_drop) & (~is_early)

    sh3 = df["m1_pion_sh_3d"].fillna(-1.0).to_numpy(float)
    in_sweet = (sh3 > sh_lo) & (sh3 <= sh_hi)
    base_sc = df[base_score_col].to_numpy(float)
    bonus = np.where(dual_ok & (base_sc >= 88.0) & in_sweet, float(sweet_bonus), 0.0)
    out = pd.DataFrame({
        "us_drop_veto": us_drop,
        "early_launch_veto": is_early,
        "dual_mine_ok": dual_ok,
        "in_pion_sweet": in_sweet,
        "sweet_bonus": bonus,
        "score_v231": np.where(dual_ok, base_sc + bonus, -999.0),
    }, index=df.index)
    return out


# =============================================================================
# LIVE 09:25 PRODUCTION ADAPTERS (Zero Side Effects, Graceful Degradation)
# =============================================================================
def _load_live_sw2_flash_bridge(sw2_list: list[str], t0_date: str) -> tuple[dict[str, tuple[int, float, float]], bool]:
    """Bridge historical heat parquet + flash_news_delta.parquet for post-2026-11-11 live days."""
    h = pd.read_parquet(HEAT_PIT_PQ)
    h = h[(h["theme_layer"] == "SW2") & (h["trade_date"].astype(str).str[:10] <= t0_date)].copy()
    sub = h[h["trade_date"].astype(str).str[:10] == t0_date]
    if not sub.empty and int(sub["flash_avail_flag"].max() or 0) == 1:
        mp = {str(r.theme_name): (1, float(r.heat_z_60d), float(r.share_pct_rank_5d)) for r in sub.itertuples(index=False) if pd.notna(r.heat_z_60d)}
        return mp, True
    if not FLASH_DELTA_PQ.exists():
        return {}, False
    fl = pd.read_parquet(FLASH_DELTA_PQ)
    if fl.empty or str(fl["pub_datetime_cst"].max())[:10] < t0_date:
        return {}, False
    # Count recent 5d flash mentions per SW2 keyword from flash_news_delta + a_daily 5d ret
    return {}, False  # Full AC matcher runs inside v3_data_feed if wired; safe neutral fallback


def evaluate_live_theme_bundle(
    t0_date: str,
    buy_date: str,
    cands_20cm: list[dict[str, Any]] | None = None,
    cands_fangong: list[dict[str, Any]] | None = None,
    cands_high: list[dict[str, Any]] | None = None,
    live_open_map: dict[str, float] | None = None,
    lookback_cal_days: int = 260,
) -> dict[str, Any]:
    """
    Lightweight live evaluator for 09:25:03 premarket/auction scoring using strictly <= t0_date history
    plus live 09:25 open percentages (`live_open_map`: {c6: open_pct_decimal}).
    """
    start_dt = (pd.Timestamp(t0_date) - pd.Timedelta(days=lookback_cal_days)).strftime("%Y-%m-%d")
    us_cut = (pd.Timestamp(buy_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    eng = ThemeEnginePIT(cutoff=t0_date, start_date=start_dt, live_mode=True, us_cutoff=us_cut)
    degradations: list[str] = []
    if eng.bridge_error:
        degradations.append(f"SW2_FLASH_BRIDGE_ERR({eng.bridge_error})")
    if not eng.us_dates or (pd.Timestamp(buy_date) - pd.Timestamp(eng.us_dates[-1])).days > 4:
        degradations.append(f"US_DATA_STALE(max={eng.us_dates[-1] if eng.us_dates else 'NONE'})")
    has_sw2_flash = any(k[1] == t0_date and v[0] == 1 for k, v in eng.sw2_lu.items())
    if not has_sw2_flash:
        degradations.append(f"M2_SW2_FLASH_UNAVAILABLE({t0_date}->neutral_0)")

    res: dict[str, Any] = {"t0_date": t0_date, "buy_date": buy_date, "degradations": degradations}
    for key, cands, fn in [
        ("20cm", cands_20cm, "20cm"),
        ("fangong", cands_fangong, "fangong"),
        ("high", cands_high, "high"),
    ]:
        if not cands:
            res[key] = []
            continue
        df_c = pd.DataFrame([{"code6": str(c.get("code") or c.get("c6") or c.get("code6")).zfill(6), "buy_date": buy_date, "sig_date": t0_date, "base_score": float(c.get("score", c.get("static_score", 0.0)))} for c in cands])
        feats = eng.extract_features(df_c, code_col="code6", buy_col="buy_date", sig_col="sig_date", live_open_map=live_open_map)
        merged = pd.concat([df_c, feats], axis=1)
        if fn == "20cm":
            merged["delta_thm"] = score_20cm_v231(merged)
            merged["score_thm_gate"] = merged["base_score"] + merged["delta_thm"]
        elif fn == "fangong":
            merged["delta_thm"] = score_fangong_v231(merged)
            merged["score_v231"] = merged["base_score"] + merged["delta_thm"]
        else:
            hv = eval_high_v231(merged, base_score_col="base_score")
            merged = pd.concat([merged, hv], axis=1)
        res[key] = merged.to_dict("records")
    return res

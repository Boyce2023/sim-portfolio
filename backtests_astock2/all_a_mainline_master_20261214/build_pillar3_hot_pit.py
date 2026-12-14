#!/opt/homebrew/bin/python3.13
"""
Pillar 3 (Hot Money + 5Y Community Consensus) Strict PIT Extractor.
Outputs: evidence_pillar3_pit.parquet (zstd, atomic replace).
Strictly zero yfinance, zero financial/valuation fields, SQLite read-only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = os.path.join(REPO_ROOT, "sim-portfolio", "data")
DEFAULT_OUT_DIR = os.path.join(
    REPO_ROOT, "sim-portfolio", "backtests_astock2", "all_a_mainline_master_20261214"
)
TAXONOMY_PATH = os.path.join(DEFAULT_OUT_DIR, "mainline_taxonomy_v1.json")
A_DAILY_PATH = os.path.join(DATA_DIR, "cn_hk_price_db", "a_daily.parquet")
A_DELISTED_PATH = os.path.join(DATA_DIR, "cn_hk_price_db", "a_delisted_daily.parquet")
TGB_STRUCT_PATH = os.path.join(DATA_DIR, "tgb_kol_structured_views.parquet")
TGB_THEME_PATH = os.path.join(DATA_DIR, "tgb_kol_market_theme_views.parquet")
COMM_DB_PATH = os.path.join(DATA_DIR, "astock_community_5y_pit.db")
XQ_GUBA_DB_PATH = os.path.join(DATA_DIR, "xueqiu_guba_5y_pit.db")
KPL_JSONL_PATH = os.path.join(DATA_DIR, "kpl_plates_2018_2026_merged.jsonl")

XQ_GUBA_FREEZE_DATE = "2026-11-13"
HISTORY_START_DATE = "2020-07-01"
EPOCH_DATE = datetime(2000, 1, 1)


def date_str_to_int(d: str) -> int:
    return (datetime.strptime(d[:10], "%Y-%m-%d") - EPOCH_DATE).days


def is_valid_non_bj_ticker(ticker: str) -> Optional[str]:
    if not isinstance(ticker, str) or ticker.endswith(".BJ"):
        return None
    code6 = ticker.split(".")[0]
    if len(code6) != 6 or not code6.isdigit():
        return None
    if code6[0] in ("4", "8") or code6.startswith("92"):
        return None
    return code6


def load_calendar_and_universe(truncate_date: Optional[str]):
    """Load 72 monthly last-trading-day as_of_dates and PIT-safe stock trade-date arrays."""
    a1 = pd.read_parquet(A_DAILY_PATH, columns=["date", "ticker"])
    a2 = pd.read_parquet(A_DELISTED_PATH, columns=["date", "ticker"])
    if truncate_date is not None:
        ts_cut = pd.Timestamp(truncate_date)
        a1 = a1[a1["date"] <= ts_cut]
        a2 = a2[a2["date"] <= ts_cut]
    a1_dates = a1.loc[a1["date"] >= pd.Timestamp("2021-01-01"), "date"].unique()
    dts = sorted(pd.Timestamp(d).strftime("%Y-%m-%d") for d in a1_dates)
    by_m = {d[:7]: d for d in dts}
    as_of_dates = [by_m[m] for m in sorted(by_m)]
    if not as_of_dates:
        raise ValueError(f"No as_of_dates available for truncate_date={truncate_date}")

    df = pd.concat([a1, a2], ignore_index=True)
    df = df[df["date"] >= pd.Timestamp("2018-01-01")]
    # Map unique tickers once for speed
    uniq_t = df["ticker"].unique()
    t_to_code = {t: is_valid_non_bj_ticker(t) for t in uniq_t}
    valid_t = {t for t, c in t_to_code.items() if c is not None}
    df = df[df["ticker"].isin(valid_t)].copy()
    df["code6"] = df["ticker"].map(t_to_code)
    day_ints = (df["date"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=np.int32)
    df["day_int"] = day_ints

    codes_sorted = sorted(df["code6"].unique())
    code_to_idx = {c: i for i, c in enumerate(codes_sorted)}
    # Per code sorted unique day_ints for exact PIT-safe active-universe check
    grp = df.groupby("code6")["day_int"].apply(lambda s: np.sort(s.unique()))
    code_trade_days = [grp[c] for c in codes_sorted]
    return as_of_dates, codes_sorted, code_to_idx, code_trade_days

ASCII_ONLY_RE = re.compile(r"^[A-Za-z0-9\-\+\./\s]+$")
RAW_LOOKAROUND_RE = re.compile(r"\(\?[<!=][^)]*\)")
RAW_ANCHOR_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# Disciplined zero-company-name hot-money colloquial aliases (strictly low-weight, after exclude masking)
HOT_COLLOQUIAL_L1: Dict[str, List[str]] = {
    "ML_HUMANOID_ROBOT": ["机器人概念", "机器人板块", "机器人龙头", "机器人主线", "机器人"],
    "ML_OVERSEAS_AI_COMPUTE": ["AI硬件", "光通信", "算力硬件", "北美算力", "海外算力", "PCB"],
    "ML_DOMESTIC_AI_HUAWEI": ["国产算力", "华为算力", "昇腾算力", "信创"],
    "ML_DEEPSEEK_AI_APP": ["AI应用", "AI智能体", "DeepSeek概念"],
    "ML_SOLID_LITHIUM_BATTERY": ["锂电", "锂电板块"],
    "ML_STORAGE_GRID_EXPORT": ["储能", "大储", "户储", "智能电网", "特高压"],
    "ML_LOW_ALTITUDE_EVTOL": ["低空", "飞行汽车"],
    "ML_COMMERCIAL_SPACE": ["商业火箭", "卫星互联网", "低轨卫星"],
    "ML_NUCLEAR_FUSION": ["核电", "核聚变"],
    "ML_DEFENSE_MILITARY": ["军工", "国防军工", "军贸"],
    "ML_CHEMICAL_MATERIALS": ["化工", "氟化工", "磷化工"],
    "ML_REAL_ESTATE_INFRA_DEBT": ["房地产", "地产链", "地产股", "化债"],
    "ML_COAL_OIL_GAS": ["煤炭", "油气", "石油石化"],
    "ML_CONSUMER_NEW_RETAIL": ["大消费", "新消费", "IP谷子", "谷子经济", "首发经济"],
    "ML_TRAVEL_DUTYFREE_RETAIL": ["商业零售", "商贸零售", "免税店", "旅游酒店", "冰雪经济"],
    "ML_GOLD_PRECIOUS": ["贵金属", "金价", "黄金股", "白银股"],
    "ML_COPPER_ALUMINUM": ["有色金属", "工业金属", "铜涨价", "铜矿", "电解铝"],
    "ML_RAREEARTH_MINOR_METAL": ["小金属", "稀土永磁", "钨价", "锑价", "钼价"],
    "ML_BROKER_INSURANCE_FINTECH": ["大金融", "互金", "互联网金融", "网金", "稳定币"],
    "ML_BANK_HIGH_DIVIDEND": ["银行股", "高股息", "红利板块"],
    "ML_APPLIANCE_HOME_TEXTILE": ["家电", "小家电", "白电", "厨电", "家居"],
    "ML_AUTO_EV_AD": ["汽车零部件", "汽零", "新能源车", "智驾", "无人驾驶"],
    "ML_SHIPPING_LOGISTICS_EXPORT": ["航运", "船舶", "快递", "物流"],
    "ML_SOE_MA_ENV_HYDROGEN": ["并购重组", "环保", "氢能"],
    "ML_MEDTECH_AI_BCI": ["中药", "医疗器械"],
    "ML_CNC_MACHINERY": ["3D打印", "工业母机", "工程机械"],
}
TGB_ONLY_COLLOQUIAL_L1: Dict[str, List[str]] = {
    "ML_DEEPSEEK_AI_APP": ["DS"],
}
EXTRA_ROBOT_EXCLUDES = [
    "工业机器人", "物流机器人", "服务机器人", "焊接机器人", "农业机器人",
    "AGV机器人", "AMR机器人", "医疗机器人", "配药机器人", "送餐机器人",
]


def compile_kw_pattern(kw: str) -> re.Pattern:
    if kw.startswith("RAW:"):
        return re.compile(kw[4:], re.IGNORECASE)
    if ASCII_ONLY_RE.match(kw):
        return re.compile(r"(?<![A-Za-z0-9])" + re.escape(kw) + r"(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(re.escape(kw), re.IGNORECASE)


class FastTaxonomyMatcher:
    """Exact schema_spec.md taxonomy matcher with 2-gram bitmask prefilter."""

    def __init__(self, tax_path: str):
        with open(tax_path, "r", encoding="utf-8") as f:
            tax = json.load(f)
        self.l1_ids: List[str] = []
        self.l1_names: List[str] = []
        self.l2_ids: List[str] = []
        self.l2_names: List[str] = []
        self.l1_default_l2: List[int] = []
        self.l1_specs = []
        by2: Dict[str, Set[Tuple[str, int]]] = defaultdict(set)
        self.always_check_mask = 0

        for l1_idx, ml in enumerate(tax["mainlines"]):
            l1_id = ml["l1_id"]
            self.l1_ids.append(l1_id)
            self.l1_names.append(ml["l1_name"])
            l1_s = [compile_kw_pattern(k) for k in ml.get("strict_keywords", [])]
            l1_c = [compile_kw_pattern(k) for k in ml.get("context_keywords", [])]
            excl_raw = list(ml.get("exclude_keywords", []))
            if l1_id == "ML_HUMANOID_ROBOT":
                excl_raw.extend(EXTRA_ROBOT_EXCLUDES)
            l1_e = [compile_kw_pattern(k) for k in excl_raw]
            colloq_list = HOT_COLLOQUIAL_L1.get(l1_id, [])
            l1_colloq = [compile_kw_pattern(k) for k in colloq_list]
            tgb_colloq_list = TGB_ONLY_COLLOQUIAL_L1.get(l1_id, [])
            l1_tgb_colloq = [compile_kw_pattern(k) for k in tgb_colloq_list]

            all_pos_kws = (
                list(ml.get("strict_keywords", []))
                + list(ml.get("context_keywords", []))
                + colloq_list
                + tgb_colloq_list
            )
            subs = []
            for j, sub in enumerate(ml["subsectors"]):
                l2_idx = len(self.l2_ids)
                self.l2_ids.append(sub["l2_id"])
                self.l2_names.append(sub["l2_name"])
                if j == 0:
                    self.l1_default_l2.append(l2_idx)
                ls = [compile_kw_pattern(k) for k in sub.get("strict_keywords", [])]
                lc = [compile_kw_pattern(k) for k in sub.get("context_keywords", [])]
                le = [compile_kw_pattern(k) for k in sub.get("exclude_keywords", [])]
                subs.append((l2_idx, ls, lc, le))
                all_pos_kws.extend(sub.get("strict_keywords", []))
                all_pos_kws.extend(sub.get("context_keywords", []))

            for kw in all_pos_kws:
                if kw.startswith("RAW:"):
                    cleaned = RAW_LOOKAROUND_RE.sub(" ", kw[4:])
                    m_anc = RAW_ANCHOR_RE.search(cleaned)
                    if m_anc:
                        anc = m_anc.group(0).lower()
                        by2[anc[:2]].add((anc, l1_idx))
                    else:
                        self.always_check_mask |= (1 << l1_idx)
                else:
                    kl = kw.lower()
                    if len(kl) >= 2:
                        by2[kl[:2]].add((kl, l1_idx))
                    else:
                        self.always_check_mask |= (1 << l1_idx)
            self.l1_specs.append((l1_s, l1_c, l1_e, l1_colloq, l1_tgb_colloq, subs))
        self.by2: Dict[str, Tuple[Tuple[str, int], ...]] = {
            k: tuple(v) for k, v in by2.items()
        }

    def match(
        self, text: str, is_tgb: bool = False, is_kpl: bool = False, min_score: float = 0.30
    ) -> Dict[int, Tuple[float, Dict[int, float]]]:
        if not text:
            return {}
        tl = text.lower()
        n = len(tl)
        mask = self.always_check_mask
        by2_get = self.by2.get
        for i in range(n - 1):
            cands = by2_get(tl[i : i + 2])
            if cands is not None:
                for kw, l1_idx in cands:
                    if tl.startswith(kw, i):
                        mask |= (1 << l1_idx)
        if mask == 0:
            return {}
        colloq_w = 0.50 if (is_tgb or is_kpl) else 0.32
        res: Dict[int, Tuple[float, Dict[int, float]]] = {}
        m = mask
        while m:
            lsb = m & -m
            l1_idx = lsb.bit_length() - 1
            m ^= lsb
            l1_s, l1_c, l1_e, l1_colloq, l1_tgb_colloq, subs = self.l1_specs[l1_idx]
            t1 = text
            excl_hit = False
            for er in l1_e:
                if er.search(t1):
                    excl_hit = True
                    t1 = er.sub(" ", t1)
            s_cnt = sum(1 for r in l1_s if r.search(t1))
            c_cnt = sum(1 for r in l1_c if r.search(t1))
            col_cnt = sum(1 for r in l1_colloq if r.search(t1))
            if is_tgb and l1_tgb_colloq:
                col_cnt += sum(1 for r in l1_tgb_colloq if r.search(t1))
            sub_scores: Dict[int, float] = {}
            any_sub_strict = False
            for l2_idx, ls, lc, le in subs:
                t2 = t1
                l2_excl = False
                for er in le:
                    if er.search(t2):
                        l2_excl = True
                        t2 = er.sub(" ", t2)
                ls_cnt = sum(1 for r in ls if r.search(t2))
                lc_cnt = sum(1 for r in lc if r.search(t2))
                if ls_cnt > 0:
                    any_sub_strict = True
                sc2 = ls_cnt * 1.0 + lc_cnt * (0.35 if (ls_cnt > 0 or s_cnt > 0) else 0.175)
                if l2_excl and ls_cnt == 0:
                    sc2 -= 1.0
                if sc2 > 0.0:
                    sub_scores[l2_idx] = sc2
            has_strict = (s_cnt > 0) or any_sub_strict
            c_eff = 0.35 if has_strict else 0.175
            l1_sc = s_cnt * 1.0 + c_cnt * c_eff + col_cnt * colloq_w + sum(sub_scores.values())
            if excl_hit and not has_strict:
                l1_sc -= 1.0
            if l1_sc >= min_score:
                res[l1_idx] = (l1_sc, sub_scores)
        return res
STOCK_CODE_MENTION_RE = re.compile(r"(?:SH|SZ|sh|sz)([036]\d{5})")
TRAILING_NUM_RE = re.compile(r"(\d+)$")
DIGEST_MARKERS = ("TOP20热议股", "社区日报合集", "盘前热点", "热议股社区")


def _extract_focused_text(code6: str, title: str, text: str) -> str:
    """Prevent multi-stock digest posts from cross-contaminating unrelated themes."""
    full = (title + " " + text[:2500]) if (text and text != title) else (title or text or "")
    if not full:
        return ""
    codes_in_post = set(STOCK_CODE_MENTION_RE.findall(full))
    is_digest = (len(codes_in_post) >= 4) or any(m in (title or "") for m in DIGEST_MARKERS)
    if not is_digest:
        return full[:1600]
    snippets: List[str] = []
    start = 0
    while len(snippets) < 3:
        pos = full.find(code6, start)
        if pos == -1:
            break
        snippets.append(full[max(0, pos - 160) : min(len(full), pos + 200)])
        start = pos + 6
    if snippets:
        return " ".join(snippets)
    return (title or "")[:120] if not any(m in (title or "") for m in DIGEST_MARKERS) else ""


def _add_comm_hit(
    comm_bucket: Dict[Tuple[int, int, int], List[float]],
    l2_bucket: Dict[Tuple[int, int, int], float],
    day_int: int,
    code_idx: int,
    matches: Dict[int, Tuple[float, Dict[int, float]]],
    base_w: float,
    is_guba: bool,
) -> None:
    if not matches:
        return
    # Dampen multi-theme posts slightly so single-focus posts stand out
    n_l1 = len(matches)
    spread_pen = 1.0 if n_l1 == 1 else (0.75 if n_l1 == 2 else 0.50)
    for l1_idx, (l1_sc, sub_scores) in matches.items():
        w_eff = base_w * spread_pen * min(1.8, 0.7 + 0.3 * l1_sc)
        key = (day_int, code_idx, l1_idx)
        rec = comm_bucket.get(key)
        if rec is None:
            rec = [0.0, 0.0, 0.0, 0.0]  # [guba_w, guba_cnt, xq_w, xq_cnt]
            comm_bucket[key] = rec
        if is_guba:
            if rec[0] < 5.0:
                rec[0] = min(5.0, rec[0] + w_eff)
            if rec[1] < 10.0:
                rec[1] += 1.0
        else:
            if rec[2] < 15.0:
                rec[2] = min(15.0, rec[2] + w_eff)
            if rec[3] < 8.0:
                rec[3] += 1.0
        if sub_scores:
            tot_sub = sum(sub_scores.values())
            for l2_idx, sc2 in sub_scores.items():
                l2_key = (day_int, code_idx, l2_idx)
                l2_bucket[l2_key] = min(20.0, l2_bucket.get(l2_key, 0.0) + w_eff * (sc2 / tot_sub))

def ingest_community_db(
    matcher: FastTaxonomyMatcher,
    code_to_idx: Dict[str, int],
    eff_end_date: str,
    comm_bucket: Dict[Tuple[int, int, int], List[float]],
    l2_bucket: Dict[Tuple[int, int, int], float],
) -> Tuple[Set[str], Set[str]]:
    seen_guba: Set[str] = set()
    seen_xq: Set[str] = set()
    conn = sqlite3.connect(f"file:{COMM_DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute(
        "SELECT post_id, source, symbol, pub_datetime_cst, title, text, "
        "reply_count, like_count, retweet_count FROM community_posts "
        "WHERE pub_datetime_cst >= ? AND substr(pub_datetime_cst, 1, 10) <= ?",
        (HISTORY_START_DATE, eff_end_date),
    )
    date_cache: Dict[str, int] = {}
    while True:
        rows = cur.fetchmany(25000)
        if not rows:
            break
        for pid, src, sym, pub_dt, title, text, rep, lik, rtw in rows:
            if not pub_dt or len(pub_dt) < 10:
                continue
            dstr = pub_dt[:10]
            if dstr < HISTORY_START_DATE or dstr > eff_end_date:
                continue
            d_int = date_cache.get(dstr)
            if d_int is None:
                try:
                    d_int = date_str_to_int(dstr)
                except ValueError:
                    continue
                date_cache[dstr] = d_int
            is_guba = src in ("eastmoney_guba", "guba")
            if pid:
                m_num = TRAILING_NUM_RE.search(str(pid))
                if m_num:
                    if is_guba:
                        seen_guba.add(m_num.group(1))
                    elif src == "xueqiu":
                        seen_xq.add(m_num.group(1))
            eng = max(0, int(rep or 0)) + max(0, int(lik or 0)) + max(0, int(rtw or 0))
            if sym and sym in code_to_idx:
                c_idx = code_to_idx[sym]
                if is_guba:
                    txt = title if (not text or text == title) else (title + " " + text[:300])
                    base_w = 1.0 * min(1.5, 1.0 + 0.15 * math.log1p(eng))
                    ms = matcher.match(txt, min_score=0.32)
                else:
                    txt = _extract_focused_text(sym, title or "", text or "")
                    base_w = 2.5 * min(2.0, 1.0 + 0.20 * math.log1p(eng))
                    ms = matcher.match(txt, min_score=0.32)
                _add_comm_hit(comm_bucket, l2_bucket, d_int, c_idx, ms, base_w, is_guba)
            elif not sym:
                full = ((title or "") + " " + (text or "")[:3000]).strip()
                codes = [c for c in set(STOCK_CODE_MENTION_RE.findall(full)) if c in code_to_idx]
                if 1 <= len(codes) <= 6:
                    base_w = 2.0 * min(1.8, 1.0 + 0.15 * math.log1p(eng))
                    for c6 in codes:
                        if len(codes) == 1:
                            seg = full[:1200]
                        else:
                            pos = full.find(c6)
                            seg = full[max(0, pos - 120) : min(len(full), pos + 160)]
                        ms = matcher.match(seg, min_score=0.45)
                        _add_comm_hit(comm_bucket, l2_bucket, d_int, code_to_idx[c6], ms, base_w, False)
    conn.close()
    return seen_guba, seen_xq

def ingest_xueqiu_guba_db(
    matcher: FastTaxonomyMatcher,
    code_to_idx: Dict[str, int],
    eff_end_date: str,
    seen_guba: Set[str],
    seen_xq: Set[str],
    comm_bucket: Dict[Tuple[int, int, int], List[float]],
    l2_bucket: Dict[Tuple[int, int, int], float],
) -> Dict[str, int]:
    max_dt = min(eff_end_date, XQ_GUBA_FREEZE_DATE)
    stats = {"xq_scanned": 0, "xq_matched": 0, "guba_scanned": 0, "guba_matched": 0}
    conn = sqlite3.connect(f"file:{XQ_GUBA_DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    date_cache: Dict[str, int] = {}

    # 1. Xueqiu historical posts (never use query_term for PIT safety)
    cur.execute(
        "SELECT post_id, symbol, created_time_str, text, reply_count, retweet_count, fav_count "
        "FROM xueqiu_posts WHERE created_time_str >= ? AND substr(created_time_str, 1, 10) <= ?",
        (HISTORY_START_DATE, max_dt),
    )
    while True:
        rows = cur.fetchmany(20000)
        if not rows:
            break
        for pid, sym, ctime, text, rep, rtw, fav in rows:
            stats["xq_scanned"] += 1
            if str(pid) in seen_xq or sym not in code_to_idx or not ctime or len(ctime) < 10:
                continue
            dstr = ctime[:10]
            if dstr < HISTORY_START_DATE or dstr > max_dt:
                continue
            d_int = date_cache.get(dstr)
            if d_int is None:
                try:
                    d_int = date_str_to_int(dstr)
                except ValueError:
                    continue
                date_cache[dstr] = d_int
            txt = _extract_focused_text(sym, "", text or "")
            ms = matcher.match(txt, min_score=0.32)
            if ms:
                stats["xq_matched"] += 1
                eng = max(0, int(rep or 0)) + max(0, int(rtw or 0)) + max(0, int(fav or 0))
                base_w = 2.5 * min(2.0, 1.0 + 0.20 * math.log1p(eng))
                _add_comm_hit(comm_bucket, l2_bucket, d_int, code_to_idx[sym], ms, base_w, False)

    # 2. Guba historical 7.5M posts (stream in 50k batches, strictly pub_time <= max_dt)
    cur.execute("SELECT post_id, sec_code, pub_time, title, comment_cnt FROM guba_posts")
    while True:
        rows = cur.fetchmany(50000)
        if not rows:
            break
        for pid, sym, ptime, title, ccnt in rows:
            stats["guba_scanned"] += 1
            if not ptime or len(ptime) < 10 or not title:
                continue
            dstr = ptime[:10]
            if dstr < HISTORY_START_DATE or dstr > max_dt:
                continue
            if sym not in code_to_idx or str(pid) in seen_guba:
                continue
            ms = matcher.match(title, min_score=0.32)
            if ms:
                stats["guba_matched"] += 1
                d_int = date_cache.get(dstr)
                if d_int is None:
                    try:
                        d_int = date_str_to_int(dstr)
                    except ValueError:
                        continue
                    date_cache[dstr] = d_int
                base_w = 1.0 * min(1.5, 1.0 + 0.15 * math.log1p(max(0, int(ccnt or 0))))
                _add_comm_hit(comm_bucket, l2_bucket, d_int, code_to_idx[sym], ms, base_w, True)
    conn.close()
    return stats
TIER_WEIGHTS = {
    "core4_strict": 1.5, "core_attack": 1.5, "watch": 1.0,
    "defense_regime": 1.0, "watch_noise": 0.7, "anti5": 0.6, "noise_anti": 0.6,
}
STANCE_WEIGHTS = {
    "bullish_buy": 1.25, "conditional_watch": 1.0,
    "neutral_anchor": 0.9, "sold_exit": 0.65, "bearish_avoid": 0.65,
}


def ingest_tgb_kol(
    matcher: FastTaxonomyMatcher,
    code_to_idx: Dict[str, int],
    eff_end_date: str,
    l2_bucket: Dict[Tuple[int, int, int], float],
):
    df_s = pd.read_parquet(TGB_STRUCT_PATH)
    df_m = pd.read_parquet(TGB_THEME_PATH)
    df_s = df_s[df_s["pub_dt"].str[:10] <= eff_end_date]
    df_m = df_m[df_m["pub_dt"].str[:10] <= eff_end_date]

    m_map: Dict[str, List[dict]] = {}
    for pid, tv_json in zip(df_m["pid"], df_m["theme_views_json"]):
        try:
            m_map[pid] = json.loads(tv_json) if tv_json else []
        except Exception:
            m_map[pid] = []

    tgb_daily: Dict[Tuple[int, int, int], List[float]] = {}
    tgb_kol_events: List[Tuple[int, int, int, int]] = []
    tgb_untagged: List[Tuple[int, int, int, float]] = []
    kol_to_idx: Dict[str, int] = {}
    date_cache: Dict[str, int] = {}

    for r in df_s.itertuples(index=False):
        c6 = str(r.code6 or "")
        if c6 not in code_to_idx:
            continue
        dstr = str(r.pub_dt)[:10]
        if dstr < HISTORY_START_DATE or dstr > eff_end_date:
            continue
        d_int = date_cache.get(dstr)
        if d_int is None:
            d_int = date_str_to_int(dstr)
            date_cache[dstr] = d_int
        c_idx = code_to_idx[c6]
        kol_name = str(r.kol or r.uid or "")
        k_idx = kol_to_idx.setdefault(kol_name, len(kol_to_idx))
        tw = TIER_WEIGHTS.get(str(r.tier), 0.8)
        sw = 1.25 if str(r.conviction) == "core" else STANCE_WEIGHTS.get(str(r.stance), 0.85)
        row_w = 6.0 * tw * sw

        q = str(r.evidence_quote or "")
        ms = matcher.match(q, is_tgb=True, min_score=0.35)
        disc = 1.0
        if not ms:
            tvs = m_map.get(r.pid, [])
            sn = str(r.stock_name or "")
            ap = str(r.alias_phrase or "")
            linked = []
            for tv in tvs:
                tq = str(tv.get("evidence_quote") or "")
                if (sn and sn in tq) or (ap and len(ap) >= 2 and ap in tq) or (
                    len(q) >= 10 and (q[:14] in tq or tq[:14] in q)
                ):
                    linked.append(str(tv.get("theme_name") or "") + " " + tq)
            if linked:
                ms = matcher.match(" ".join(linked), is_tgb=True, min_score=0.35)
                disc = 0.85
            elif len(tvs) == 1:
                t0 = tvs[0]
                ms = matcher.match(
                    str(t0.get("theme_name") or "") + " " + str(t0.get("evidence_quote") or ""),
                    is_tgb=True, min_score=0.35,
                )
                disc = 0.60
        if ms:
            spread = 1.0 if len(ms) == 1 else (0.75 if len(ms) == 2 else 0.50)
            for l1_idx, (l1_sc, sub_scores) in ms.items():
                w_eff = row_w * disc * spread * min(1.5, 0.8 + 0.25 * l1_sc)
                key = (d_int, c_idx, l1_idx)
                rec = tgb_daily.get(key)
                if rec is None:
                    tgb_daily[key] = [w_eff, 1.0]
                else:
                    rec[0] = min(40.0, rec[0] + w_eff)
                    rec[1] += 1.0
                tgb_kol_events.append((d_int, c_idx, l1_idx, k_idx))
                if sub_scores:
                    tot_s = sum(sub_scores.values())
                    for l2_idx, sc2 in sub_scores.items():
                        lk = (d_int, c_idx, l2_idx)
                        l2_bucket[lk] = min(30.0, l2_bucket.get(lk, 0.0) + w_eff * (sc2 / tot_s))
        else:
            tgb_untagged.append((d_int, c_idx, k_idx, row_w))
    return tgb_daily, tgb_kol_events, tgb_untagged

def ingest_kpl_jsonl(
    matcher: FastTaxonomyMatcher,
    code_to_idx: Dict[str, int],
    eff_end_date: str,
    l2_bucket: Dict[Tuple[int, int, int], float],
) -> List[Tuple[int, int, int]]:
    """Map KPL plate/reason through independent taxonomy ONLY for low-weight stay-days feature."""
    seen_day_code_l1: Set[Tuple[int, int, int]] = set()
    date_cache: Dict[str, int] = {}
    with open(KPL_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            dstr = obj.get("date", "")
            if dstr < HISTORY_START_DATE or dstr > eff_end_date:
                continue
            d_int = date_cache.get(dstr)
            if d_int is None:
                d_int = date_str_to_int(dstr)
                date_cache[dstr] = d_int
            for pl in obj.get("plates", []):
                pname = str(pl.get("plate") or "")
                for st in pl.get("stocks", []):
                    if not st:
                        continue
                    c6 = str(st[0])
                    c_idx = code_to_idx.get(c6)
                    if c_idx is None:
                        continue
                    extras = " ".join(str(x) for x in st[2:] if x and x != "无")
                    txt = (pname + " " + extras).strip()
                    ms = matcher.match(txt, is_kpl=True, min_score=0.35)
                    for l1_idx, (_, sub_scores) in ms.items():
                        seen_day_code_l1.add((d_int, c_idx, l1_idx))
                        if sub_scores:
                            tot_s = sum(sub_scores.values())
                            for l2_idx, sc2 in sub_scores.items():
                                lk = (d_int, c_idx, l2_idx)
                                l2_bucket[lk] = min(
                                    30.0, l2_bucket.get(lk, 0.0) + 0.15 * (sc2 / tot_s)
                                )
    res = sorted(seen_day_code_l1)
    return res
def build_cross_sections(
    as_of_dates: List[str],
    codes_sorted: List[str],
    code_trade_days: List[np.ndarray],
    matcher: FastTaxonomyMatcher,
    comm_bucket: Dict[Tuple[int, int, int], List[float]],
    tgb_daily: Dict[Tuple[int, int, int], List[float]],
    tgb_kol_events: List[Tuple[int, int, int, int]],
    tgb_untagged: List[Tuple[int, int, int, float]],
    kpl_list: List[Tuple[int, int, int]],
    l2_bucket: Dict[Tuple[int, int, int], float],
) -> pd.DataFrame:
    from bisect import bisect_right

    l2_to_l1 = []
    for l1_i, spec in enumerate(matcher.l1_specs):
        for l2_i, _, _, _ in spec[5]:
            l2_to_l1.append((l2_i, l1_i))
    l2_parent = [0] * len(matcher.l2_ids)
    for l2_i, l1_i in l2_to_l1:
        l2_parent[l2_i] = l1_i

    comm_ev = sorted(
        (d, c, l1, rec[0] + rec[2], int(rec[1] + rec[3]))
        for (d, c, l1), rec in comm_bucket.items()
    )
    tgb_ev = sorted((d, c, l1, rec[0], int(rec[1])) for (d, c, l1), rec in tgb_daily.items())
    tgb_kol_ev = sorted(tgb_kol_events)
    tgb_unt_ev = sorted(tgb_untagged)
    l2_ev = sorted((d, c, l2, w) for (d, c, l2), w in l2_bucket.items())

    comm_days = [x[0] for x in comm_ev]
    tgb_days = [x[0] for x in tgb_ev]
    kol_days = [x[0] for x in tgb_kol_ev]
    unt_days = [x[0] for x in tgb_unt_ev]
    kpl_days_arr = [x[0] for x in kpl_list]
    l2_days_arr = [x[0] for x in l2_ev]

    out_cols: Dict[str, list] = {
        "as_of_date": [], "code6": [], "l1_id": [], "l1_name": [], "l2_id": [], "l2_name": [],
        "mentions_30d": [], "mentions_90d": [], "mentions_180d": [],
        "n_kols_90d": [], "comm_hits_90d": [], "kpl_stay_days_180d": [],
        "hot_share": [], "hot_score": [],
    }
    for as_of in as_of_dates:
        d_end = date_str_to_int(as_of)
        d_30, d_90, d_180 = d_end - 30, d_end - 90, d_end - 180
        active = bytearray(len(codes_sorted))
        for ci, arr in enumerate(code_trade_days):
            pos = int(np.searchsorted(arr, d_end, side="right")) - 1
            if pos >= 0 and arr[pos] >= d_180:
                active[ci] = 1

        per_code: Dict[int, Dict[int, List[float]]] = defaultdict(dict)
        # rec = [0:comm_w, 1:c30, 2:c90, 3:c180, 4:comm_days90, 5:tgb_w, 6:t30, 7:t90, 8:t180, 9:kpl180]
        for d, ci, l1, w, cnt in comm_ev[bisect_right(comm_days, d_180) : bisect_right(comm_days, d_end)]:
            if not active[ci]:
                continue
            rec = per_code[ci].get(l1)
            if rec is None:
                rec = [0.0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0]
                per_code[ci][l1] = rec
            dec = 1.0 if d > d_30 else (0.55 if d > d_90 else 0.20)
            rec[0] += w * dec
            rec[3] += cnt
            if d > d_90:
                rec[2] += cnt
                rec[4] += 1
            if d > d_30:
                rec[1] += cnt

        for d, ci, l1, w, cnt in tgb_ev[bisect_right(tgb_days, d_180) : bisect_right(tgb_days, d_end)]:
            if not active[ci]:
                continue
            rec = per_code[ci].get(l1)
            if rec is None:
                rec = [0.0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0]
                per_code[ci][l1] = rec
            dec = 1.0 if d > d_30 else (0.55 if d > d_90 else 0.20)
            rec[5] += w * dec
            rec[8] += cnt
            if d > d_90:
                rec[7] += cnt
            if d > d_30:
                rec[6] += cnt

        for d, ci, l1 in kpl_list[bisect_right(kpl_days_arr, d_180) : bisect_right(kpl_days_arr, d_end)]:
            if not active[ci]:
                continue
            rec = per_code[ci].get(l1)
            if rec is None:
                rec = [0.0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0]
                per_code[ci][l1] = rec
            rec[9] += 1

        kols_90: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
        for d, ci, l1, ki in tgb_kol_ev[bisect_right(kol_days, d_90) : bisect_right(kol_days, d_end)]:
            if active[ci]:
                kols_90[(ci, l1)].add(ki)

        l2_sc_map: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(dict)
        for d, ci, l2, w in l2_ev[bisect_right(l2_days_arr, d_180) : bisect_right(l2_days_arr, d_end)]:
            if not active[ci]:
                continue
            dec = 1.0 if d > d_30 else (0.55 if d > d_90 else 0.20)
            p_l1 = l2_parent[l2]
            dmap = l2_sc_map[(ci, p_l1)]
            dmap[l2] = dmap.get(l2, 0.0) + w * dec

        # Strictly-PIT untagged TGB attribution onto established ORGANIC primary mainline <= as_of
        unt_by_code: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
        for d, ci, ki, rw in tgb_unt_ev[bisect_right(unt_days, d_180) : bisect_right(unt_days, d_end)]:
            if active[ci] and ci in per_code:
                unt_by_code[ci].append((d, ki, rw))
        for ci, evs in unt_by_code.items():
            l1_map = per_code[ci]
            # Strictly organic evidence ONLY (ZERO KPL prior allowed to anchor untagged TGB!)
            org_pre = {l1: rec[5] + rec[0] for l1, rec in l1_map.items() if (rec[5] + rec[0]) > 0.0}
            tot_org_pre = sum(org_pre.values())
            if tot_org_pre < 8.0:
                continue
            top_l1, top_v = max(org_pre.items(), key=lambda x: (x[1], -x[0]))
            if (top_v / tot_org_pre) < 0.55:
                continue
            rec = l1_map[top_l1]
            # Cap untagged boost at <= 1.0x of existing organic tagged weight to prevent runaway inflation
            max_add_w = top_v
            added_w = 0.0
            allow_kol_credit = (rec[8] >= 1) or (rec[2] >= 10)
            for d, ki, rw in evs:
                dec = 1.0 if d > d_30 else (0.55 if d > d_90 else 0.20)
                inc_w = rw * 0.50 * dec
                if added_w < max_add_w:
                    take = min(inc_w, max_add_w - added_w)
                    rec[5] += take
                    added_w += take
                if allow_kol_credit:
                    rec[8] += 1
                    if d > d_90:
                        rec[7] += 1
                        kols_90[(ci, top_l1)].add(ki)
                    if d > d_30:
                        rec[6] += 1

        # Compute hot_share & hot_score and retain Top 5 L1 per (as_of, code6)
        for ci in sorted(per_code.keys()):
            l1_map = per_code[ci]
            tot_kpl = sum(r[9] for r in l1_map.values())
            effs: Dict[int, Tuple[float, float]] = {}
            for l1, rec in l1_map.items():
                kd = rec[9]
                kp = 0.30 if kd <= 2 else (0.70 if kd <= 5 else 1.0)
                ek = 0.35 * math.log1p(kd) * kp if kd > 0 else 0.0
                effs[l1] = (rec[5] + rec[0] + ek, kp)
            tot_eff = sum(v[0] for v in effs.values())
            scored = []
            for l1, rec in l1_map.items():
                eff_l1, kp = effs[l1]
                h_share = (eff_l1 / tot_eff) if tot_eff > 0.0 else 0.0
                nk90 = len(kols_90.get((ci, l1), ()))
                tgb_sig = rec[5] + 4.0 * nk90
                comm_sig = rec[0] * (0.65 + 0.35 * min(1.0, rec[4] / 6.0))
                org_sig = tgb_sig + comm_sig
                i_org = 92.0 * (1.0 - math.exp(-(org_sig ** 0.72) / 9.5)) if org_sig > 0.0 else 0.0
                kd = rec[9]
                k_share = (kd / tot_kpl) if tot_kpl > 0 else 0.0
                i_kpl = min(8.0, 2.2 * math.log1p(kd) * kp * k_share) if kd > 0 else 0.0
                p_mult = min(1.0, (h_share / 0.75) ** 0.90) if h_share > 0.0 else 0.0
                h_score = min(100.0, max(0.0, (i_org + i_kpl) * p_mult))
                m30, m90, m180 = int(rec[1] + rec[6]), int(rec[2] + rec[7]), int(rec[3] + rec[8])
                dmap = l2_sc_map.get((ci, l1))
                best_l2 = min(dmap.items(), key=lambda x: (-x[1], x[0]))[0] if dmap else matcher.l1_default_l2[l1]
                scored.append((h_score, m90, kd, l1, best_l2, m30, m180, nk90, int(rec[2]), h_share))
            scored.sort(key=lambda x: (-round(x[0], 6), -x[1], -x[2], x[3]))
            c6 = codes_sorted[ci]
            for h_score, m90, kd, l1, best_l2, m30, m180, nk90, ch90, h_share in scored[:5]:
                out_cols["as_of_date"].append(as_of)
                out_cols["code6"].append(c6)
                out_cols["l1_id"].append(matcher.l1_ids[l1])
                out_cols["l1_name"].append(matcher.l1_names[l1])
                out_cols["l2_id"].append(matcher.l2_ids[best_l2])
                out_cols["l2_name"].append(matcher.l2_names[best_l2])
                out_cols["mentions_30d"].append(m30)
                out_cols["mentions_90d"].append(m90)
                out_cols["mentions_180d"].append(m180)
                out_cols["n_kols_90d"].append(nk90)
                out_cols["comm_hits_90d"].append(ch90)
                out_cols["kpl_stay_days_180d"].append(kd)
                out_cols["hot_share"].append(h_share)
                out_cols["hot_score"].append(h_score)
    return pd.DataFrame(out_cols)

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Pillar 3 Hot-Money & Community PIT table")
    parser.add_argument("--truncate-date", type=str, default=None, help="Hard PIT cutoff YYYY-MM-DD")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--taxonomy", type=str, default=TAXONOMY_PATH, help="Taxonomy JSON path")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    matcher = FastTaxonomyMatcher(args.taxonomy)
    as_of_dates, codes_sorted, code_to_idx, code_trade_days = load_calendar_and_universe(
        args.truncate_date
    )
    eff_end_date = args.truncate_date if args.truncate_date else as_of_dates[-1]
    print(
        f"[Pillar3] taxonomy={len(matcher.l1_ids)} L1 / {len(matcher.l2_ids)} L2 | "
        f"as_of={len(as_of_dates)} ({as_of_dates[0]}..{as_of_dates[-1]}) | "
        f"universe={len(codes_sorted)} | eff_end={eff_end_date}",
        flush=True,
    )

    comm_bucket: Dict[Tuple[int, int, int], List[float]] = {}
    l2_bucket: Dict[Tuple[int, int, int], float] = {}

    t1 = time.time()
    seen_guba, seen_xq = ingest_community_db(
        matcher, code_to_idx, eff_end_date, comm_bucket, l2_bucket
    )
    print(
        f"[Pillar3] community_db done in {time.time()-t1:.1f}s "
        f"(seen_guba={len(seen_guba)}, seen_xq={len(seen_xq)}, buckets={len(comm_bucket)})",
        flush=True,
    )

    t2 = time.time()
    xq_gb_stats = ingest_xueqiu_guba_db(
        matcher, code_to_idx, eff_end_date, seen_guba, seen_xq, comm_bucket, l2_bucket
    )
    seen_guba.clear()
    seen_xq.clear()
    print(
        f"[Pillar3] xueqiu_guba_db done in {time.time()-t2:.1f}s | {xq_gb_stats} | "
        f"buckets={len(comm_bucket)}",
        flush=True,
    )

    t3 = time.time()
    tgb_daily, tgb_kol_ev, tgb_untagged = ingest_tgb_kol(
        matcher, code_to_idx, eff_end_date, l2_bucket
    )
    kpl_list = ingest_kpl_jsonl(matcher, code_to_idx, eff_end_date, l2_bucket)
    print(
        f"[Pillar3] tgb+kpl done in {time.time()-t3:.1f}s | tgb_daily={len(tgb_daily)}, "
        f"tgb_untagged={len(tgb_untagged)}, kpl_day_hits={len(kpl_list)}",
        flush=True,
    )

    t4 = time.time()
    df = build_cross_sections(
        as_of_dates, codes_sorted, code_trade_days, matcher,
        comm_bucket, tgb_daily, tgb_kol_ev, tgb_untagged, kpl_list, l2_bucket,
    )
    # Enforce exact schema_spec.md dtypes
    for col in ("mentions_30d", "mentions_90d", "mentions_180d", "n_kols_90d", "comm_hits_90d", "kpl_stay_days_180d"):
        df[col] = df[col].astype(np.int32)
    for col in ("hot_share", "hot_score"):
        df[col] = df[col].astype(np.float32)

    out_path = os.path.join(args.out_dir, "evidence_pillar3_pit.parquet")
    tmp_path = out_path + f".tmp.{os.getpid()}"
    df.to_parquet(tmp_path, index=False, compression="zstd")
    os.replace(tmp_path, out_path)
    print(
        f"[Pillar3] wrote {out_path} ({len(df):,} rows, {df['code6'].nunique():,} codes, "
        f"{df['as_of_date'].nunique()} dates) in {time.time()-t4:.1f}s | total={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

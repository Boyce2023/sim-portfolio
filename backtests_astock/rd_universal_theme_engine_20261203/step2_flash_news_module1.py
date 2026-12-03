#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_flash_news_module1.py — Module 1: 7-day & 20-day Flash News timeline
deduplication & new-increment vs rehash vs zero-news classifier.
Uses O(1) 2-char prefix hash scanner (~35s over 2.45M rows) + denial/recap filters.
Strictly PIT (<= buy_date 09:25:00). SQLite opened strictly mode=ro.
"""
from __future__ import annotations

import bisect
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

from pit_data_loader import load_daily_zt_ledger
from theme_config import CACHE_DIR, FLASH_DB

RECAP_RE = re.compile(r"(涨停复盘|今日涨停|涨停股|龙虎榜|异常波动|异动公告|连板|封板|主力资金|资金流向|融资融券|收盘点评)")
DENIAL_RE = re.compile(r"(暂未涉及|不涉及|未开展|澄清公告|不属实|无相关业务|无合作|未生产|未供货)")
GEO_NOISE = {
    "上海", "深圳", "浙江", "北京", "湖南", "福建", "江苏", "广东", "成都", "重庆", "海南",
    "新疆", "西藏", "四川", "湖北", "河南", "河北", "山东", "山西", "安徽", "江西", "广西",
    "环保", "物流", "零售", "教育", "农业", "旅游", "医药", "化工", "电力", "汽车", "银行",
    "证券", "保险", "消费", "地产", "水泥", "煤炭", "钢铁", "建筑", "通信", "电子", "传媒",
}


def text_sig(txt: str) -> frozenset[int]:
    clean = re.sub(r"[\s\W_]+", "", txt[:320])
    if len(clean) < 4:
        return frozenset()
    step = 1 if len(clean) <= 60 else 2
    grams = {hash(clean[i : i + 2]) & 0xFFFFFFFF for i in range(0, len(clean) - 1, step)}
    if len(grams) > 28:
        grams = set(sorted(grams)[:28])
    return frozenset(grams)


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return (inter / float(len(a) + len(b) - inter)) if inter else 0.0


def dedup_and_novel(items_24h, items_7d):
    dedup = []
    for dt, sig, is_rec, is_den in items_24h:
        if all(jaccard(sig, d_sig) < 0.45 for _, d_sig, _, _ in dedup):
            dedup.append((dt, sig, is_rec, is_den))
    novel_all, novel_cat, novel_den = 0, 0, 0
    sigs_7d = [s for _, s, _, _ in items_7d]
    for _, sig, is_rec, is_den in dedup:
        if all(jaccard(sig, s7) < 0.40 for s7 in sigs_7d):
            novel_all += 1
            if is_den:
                novel_den += 1
            elif not is_rec:
                novel_cat += 1
    return len(dedup), novel_all, novel_cat, novel_den


def run_module1() -> pd.DataFrame:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "trades_m234_features.parquet")
    _, _, trd_dates = load_daily_zt_ledger()
    d2i = {d: i for i, d in enumerate(trd_dates)}

    name_to_clean = {}
    for nm_raw in df["name"].dropna().unique():
        for nm in str(nm_raw).split("|"):
            nm = nm.replace("Ａ", "A").strip()
            if not nm or nm.isdigit():
                continue
            cn = nm.replace("*ST", "").replace("ST", "").strip()
            name_to_clean[nm] = cn if len(cn) >= 3 else nm

    stock_kws = sorted({v for v in name_to_clean.values() if len(v) >= 3})
    theme_kws = sorted({
        t for ts in df["fine_themes"].dropna().unique()
        for t in str(ts).split("|")
        if t and len(t) >= 2 and t not in GEO_NOISE and (len(t) >= 3 or t in {
            "5G", "6G", "算力", "芯片", "光伏", "储能", "锂矿", "军工", "液冷", "核电", "黄金", "白银", "稀土", "制氢", "氢能", "铜箔", "靶材", "风电", "短剧", "低空",
        })
    })
    stk_set = set(stock_kws)
    thm_set = set(theme_kws)
    pfx = defaultdict(list)
    for kw in stock_kws + theme_kws:
        pfx[kw[:2]].append((kw, len(kw)))
    pfx_keys = set(pfx.keys())
    print(f"[M1] O(1) index: {len(stock_kws)} stocks, {len(theme_kws)} themes, {len(pfx_keys)} prefixes", flush=True)

    stk_hits: dict[str, list[tuple[str, frozenset[int], bool, bool]]] = defaultdict(list)
    thm_hits: dict[str, list[tuple[str, frozenset[int], bool, bool]]] = defaultdict(list)

    conn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    cur = conn.execute(
        "SELECT pub_datetime_cst, title, content FROM flash_news "
        "WHERE pub_datetime_cst >= '2020-12-10 00:00:00' AND pub_datetime_cst <= '2026-11-30 09:25:00' "
        "ORDER BY pub_datetime_cst"
    )
    n_rows = 0
    for dt_str, title, content in cur:
        n_rows += 1
        txt = f"{title or ''} {content or ''}"
        n_len = len(txt)
        matched = set()
        for i in range(min(n_len - 1, 500)):
            bg = txt[i : i + 2]
            if bg in pfx_keys:
                for kw, kl in pfx[bg]:
                    if txt[i : i + kl] == kw:
                        matched.add(kw)
        if matched:
            sig = text_sig(txt)
            is_rec = bool(RECAP_RE.search(txt))
            is_den = bool(DENIAL_RE.search(txt))
            for kw in matched:
                if kw in stk_set:
                    stk_hits[kw].append((dt_str, sig, is_rec, is_den))
                if kw in thm_set:
                    thm_hits[kw].append((dt_str, sig, is_rec, is_den))
        if n_rows % 500000 == 0:
            print(f"  scanned {n_rows} rows ({time.time() - t0:.1f}s)...", flush=True)
    conn.close()
    print(f"[M1] Scanned {n_rows} flash rows in {time.time() - t0:.1f}s", flush=True)

    stk_dts = {k: [x[0] for x in v] for k, v in stk_hits.items()}
    thm_dts = {k: [x[0] for x in v] for k, v in thm_hits.items()}

    def slice_win(hits_map, dts_map, key, lo_s, hi_s):
        arr = hits_map.get(key)
        if not arr:
            return []
        dts = dts_map[key]
        return arr[bisect.bisect_right(dts, lo_s) : bisect.bisect_right(dts, hi_s)]

    m1_rows = []
    for r in df.itertuples(index=False):
        bd = r.buy_date
        bi = d2i.get(bd)
        prev_td = trd_dates[bi - 1] if (bi is not None and bi > 0) else (datetime.strptime(bd, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        t_hi, t_24lo, t_on_lo = f"{bd} 09:25:00", f"{prev_td} 09:25:00", f"{prev_td} 15:00:00"
        dt_b = datetime.strptime(bd, "%Y-%m-%d")
        t_7lo = (dt_b - timedelta(days=8)).strftime("%Y-%m-%d 00:00:00")
        t_20lo = (dt_b - timedelta(days=21)).strftime("%Y-%m-%d 00:00:00")

        s24, s_on, s7, s20 = [], [], [], []
        for nm in str(r.name).split("|"):
            cn = name_to_clean.get(nm.replace("Ａ", "A").strip(), "")
            if cn:
                s24.extend(slice_win(stk_hits, stk_dts, cn, t_24lo, t_hi))
                s_on.extend(slice_win(stk_hits, stk_dts, cn, t_on_lo, t_hi))
                s7.extend(slice_win(stk_hits, stk_dts, cn, t_7lo, t_24lo))
                s20.extend(slice_win(stk_hits, stk_dts, cn, t_20lo, t_24lo))
        s24_d, s24_nov, s24_cat, s24_den = dedup_and_novel(s24, s7)
        s_on_d, s_on_nov, _, _ = dedup_and_novel(s_on, s7)
        s7_days = len({x[0][:10] for x in s7})
        s20_days = len({x[0][:10] for x in s20})

        ths = [t for t in str(r.fine_themes).split("|") if t in thm_hits]
        use_ths = [r.primary_fine] if r.primary_fine in thm_hits else ths[:2]
        t24, t7, t20 = [], [], []
        for th in use_ths:
            t24.extend(slice_win(thm_hits, thm_dts, th, t_24lo, t_hi))
            t7.extend(slice_win(thm_hits, thm_dts, th, t_7lo, t_24lo))
            t20.extend(slice_win(thm_hits, thm_dts, th, t_20lo, t_24lo))
        t24_d, t24_nov, t24_cat, _ = dedup_and_novel(t24, t7)
        t7_d, t7_cnt = len({x[0][:10] for x in t7}), len(t7)
        t20_days = len({x[0][:10] for x in t20})

        if (s24_cat >= 1 and s7_days <= 2) or (s24_nov >= 1 and s24_den == 0 and s7_days <= 1) or (t24_cat >= 2 and t24_d > (t7_cnt / 7.0) * 1.5 and t7_d <= 3):
            regime = "Fresh_Burst_7d"
        elif s7_days >= 3 or (s24_d >= 1 and s24_nov == 0) or t7_d >= 4 or (t20_days >= 12 and s24_cat == 0):
            regime = "Stale_Rehash_7d"
        elif s24_d == 0 and t24_nov == 0:
            regime = "Zero_News_Orphan"
        else:
            regime = "Mid_Normal"

        m1_rows.append({
            "stk_24h_dedup": s24_d, "stk_24h_novel": s24_nov, "stk_24h_cat_novel": s24_cat, "stk_24h_denial": s24_den,
            "stk_on_dedup": s_on_d, "stk_on_novel": s_on_nov,
            "stk_7d_days": s7_days, "stk_20d_days": s20_days,
            "thm_24h_dedup": t24_d, "thm_24h_novel": t24_nov, "thm_24h_cat_novel": t24_cat,
            "thm_7d_days": t7_d, "thm_7d_raw": t7_cnt, "thm_20d_days": t20_days,
            "news_regime_m1": regime,
        })

    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(m1_rows)], axis=1)
    out.to_parquet(CACHE_DIR / "trades_all_features.parquet", index=False)
    print(f"[M1 DONE in {time.time() - t0:.1f}s] Saved {len(out)} rows -> trades_all_features.parquet", flush=True)
    return out


if __name__ == "__main__":
    run_module1()

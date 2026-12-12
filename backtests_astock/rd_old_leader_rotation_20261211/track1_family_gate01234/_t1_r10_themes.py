#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_r10_themes.py — Strictly PIT builders for R10 dynamic themes (Table 2 SUB_THEME & KPL plates)."""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
import numpy as np
import pandas as pd

from _t1_common import CB_PQ, KPL_JL, MR_PQ, SIM, SW_PIT_PQ, ZT_DB

BUILDER_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
SCRIPTS_DIR = SIM / "scripts"
for _p in (str(BUILDER_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w0_3_theme_dictionary as td  # noqa: E402
import update_mainline_reflexivity_table2 as mr2  # noqa: E402

NON_KPL_EXACT = {
    "其他", "公告", "ST板块", "ST摘帽", "摘帽", "次新股", "新股与次新股",
    "业绩增长", "业绩预增", "高送转", "股份回购", "回购", "增持", "无",
}
NON_KPL_SUBSTR = (
    "ST板块", "ST摘帽", "次新股", "业绩增长", "业绩预增", "季报增长",
    "半年报增长", "中报增长", "年报增长", "高送", "回购", "北交所",
)


def _valid_kpl(name: str) -> bool:
    s = name.strip()
    if len(s) < 2 or s in NON_KPL_EXACT:
        return False
    return not any(k in s for k in NON_KPL_SUBSTR)


def split_kpl_plate(raw: str) -> list[str]:
    out = []
    for part in re.split(r"[,+、，；;]", str(raw or "")):
        p = re.sub(r"[（(].*?[）)]", "", part).strip()
        if _valid_kpl(p) and p not in out:
            out.append(p)
    return out


def verify_mr_pit_coverage(cutoff: str = "2026-12-10") -> dict[str, Any]:
    """Audit mainline_reflexivity_pit.parquet non-fwd PIT cleanliness and 2-era coverage."""
    mr = pd.read_parquet(MR_PQ, columns=["trade_date", "theme_layer", "theme_id", "n_const", "F_consec_zt_2d", "score_track4_reflex"])
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr = mr[mr["trade_date"] <= cutoff].copy()
    sub = mr[mr["theme_layer"] == "SUB_THEME"].copy()
    sub["era"] = np.where(sub["trade_date"] < "2025-01-01", "21-24", "25-26")
    return {
        "mr_min_dt": str(mr["trade_date"].min()),
        "mr_max_dt": str(mr["trade_date"].max()),
        "sub_themes": int(sub["theme_id"].nunique()),
        "sub_days_21_24": int(sub[sub["era"] == "21-24"]["trade_date"].nunique()),
        "sub_days_25_26": int(sub[sub["era"] == "25-26"]["trade_date"].nunique()),
        "sub_nonzero_consec_rate_21_24": round(float((sub[sub["era"] == "21-24"]["F_consec_zt_2d"] > 0).mean() * 100.0), 2),
        "sub_nonzero_consec_rate_25_26": round(float((sub[sub["era"] == "25-26"]["F_consec_zt_2d"] > 0).mean() * 100.0), 2),
    }


def build_sub_theme_bitmask(full_cal: list[str], codes: list[str], cutoff: str) -> tuple[list[str], np.ndarray]:
    """Strictly PIT (<= cutoff) 60-SUB_THEME uint64 bitmask (T, N) matching Table 2 builder."""
    T, N = len(full_cal), len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}
    mask = np.zeros((T, N), dtype=np.uint64)

    # 1. MAINOP_PRODUCT_PIT & KPL_CONCEPT_FIRST_ADD_PIT
    cb = pd.read_parquet(CB_PQ, columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct"])
    cb["pav"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["pav"] <= cutoff].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["c6"].isin(c2j)]

    mainop_rx = {sub_to_idx[tid]: re.compile("|".join(td._w(t) for t in terms)) for tid, terms in mr2.MAINOP_STRICT_TERMS.items()}
    cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values(["c6", "pav", "report_date"], kind="mergesort")
    item_cache: dict[str, int] = {}
    for s_it in set(cb_mp["item_name"].astype(str)):
        mv = 0
        for si, rx in mainop_rx.items():
            if rx.search(s_it):
                mv |= (1 << si)
        item_cache[s_it] = mv
    pav_ti = {p: bisect.bisect_left(full_cal, p) for p in set(cb_mp["pav"])}

    cur_c6 = cur_key = None
    evs: list[tuple[int, int]] = []
    any_ok, ok_mv, h2_cnt, h2_mv, cur_ti = False, 0, 0, 0, T
    for c6_v, pav_v, rdt_v, rpct, s_it in zip(
        cb_mp["c6"], cb_mp["pav"], cb_mp["report_date"].astype(str), cb_mp["revenue_pct"], cb_mp["item_name"].astype(str)
    ):
        key = (c6_v, pav_v, rdt_v)
        if key != cur_key:
            if cur_key is not None and cur_ti < T:
                evs.append((cur_ti, ok_mv if any_ok else h2_mv))
            if c6_v != cur_c6:
                if cur_c6 is not None and evs:
                    j = c2j[cur_c6]
                    for ki, (s, mv_v) in enumerate(evs):
                        e = evs[ki + 1][0] if ki + 1 < len(evs) else T
                        if mv_v and e > s:
                            mask[s:e, j] |= np.uint64(mv_v)
                cur_c6, evs = c6_v, []
            cur_key, cur_ti = key, pav_ti[pav_v]
            any_ok = ok_mv = h2_cnt = h2_mv = 0
        mv_v = item_cache[s_it]
        if pd.isna(rpct) or float(rpct) >= 0.12:
            any_ok = True
            ok_mv |= mv_v
        if h2_cnt < 2:
            h2_mv |= mv_v
            h2_cnt += 1
    if cur_key is not None and cur_ti < T:
        evs.append((cur_ti, ok_mv if any_ok else h2_mv))
    if cur_c6 is not None and evs:
        j = c2j[cur_c6]
        for ki, (s, mv_v) in enumerate(evs):
            e = evs[ki + 1][0] if ki + 1 < len(evs) else T
            if mv_v and e > s:
                mask[s:e, j] |= np.uint64(mv_v)

    for r in cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].itertuples(index=False):
        j = c2j[r.c6]
        s = bisect.bisect_left(full_cal, r.pav)
        e = min(T, s + 500)
        if e <= s:
            continue
        mv = 0
        for part in re.split(r"[+、,，()（）]", str(r.item_name or "")):
            for tid in mr2.KPL_TO_SUB.get(part.strip(), []):
                mv |= (1 << sub_to_idx[tid])
        if mv:
            mask[s:e, j] |= np.uint64(mv)
    return sub_ids, mask


def enrich_sub_mask_with_sw3_kpl_zt(
    mask: np.ndarray,
    full_cal: list[str],
    codes: list[str],
    cutoff: str,
) -> tuple[np.ndarray, dict[tuple[str, str], list[str]]]:
    """Add SW3_TO_SUB + KPL_TO_SUB + ZT_DB_TO_SUB to bitmask AND return clean KPL plates per (dt, c6)."""
    T, N = len(full_cal), len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    d2i = {d: i for i, d in enumerate(full_cal)}
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}

    # 2. SW3_TO_SUB strictly start_date <= cutoff
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw3", "start_date"])
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw = sw[(sw["sd"] <= cutoff) & sw["sw3"].notna()].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw = sw[sw["c6"].isin(c2j) & sw["sw3"].astype(str).isin(mr2.SW3_TO_SUB)].sort_values(["c6", "sd"])
    for c6, g in sw.groupby("c6", sort=False):
        j = c2j[c6]
        evs = list(zip(g["sd"].tolist(), g["sw3"].astype(str).tolist()))
        for ki, (sd_s, sw3_nm) in enumerate(evs):
            s = bisect.bisect_left(full_cal, sd_s)
            e = bisect.bisect_left(full_cal, evs[ki + 1][0]) if ki + 1 < len(evs) else T
            mv = 0
            for tid in mr2.SW3_TO_SUB.get(sw3_nm, []):
                mv |= (1 << sub_to_idx[tid])
            if mv and e > s:
                mask[s:e, j] |= np.uint64(mv)

    # 3. KPL_JL (<= cutoff) -> KPL_TO_SUB (180d) & direct KPL plates
    kpl_day_tags: dict[tuple[str, str], list[str]] = defaultdict(list)
    with open(KPL_JL, encoding="utf-8") as fk:
        for ln in fk:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt_s = str(d.get("date", ""))[:10]
            if dt_s < "2019-01-01" or dt_s > cutoff:
                continue
            s = bisect.bisect_left(full_cal, dt_s)
            e = min(T, s + 180)
            for p in d.get("plates", []):
                pn = str(p.get("plate", "")).strip()
                tids_p = mr2.KPL_TO_SUB.get(pn, [])
                clean_p = split_kpl_plate(pn)
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    j = c2j.get(c6)
                    if j is None:
                        continue
                    sub_s = set(tids_p)
                    tags_s = list(clean_p)
                    if len(st) > 2 and st[2]:
                        st2 = str(st[2]).strip()
                        sub_s.update(mr2.KPL_TO_SUB.get(st2, []))
                        for tp in split_kpl_plate(st2):
                            if tp not in tags_s:
                                tags_s.append(tp)
                    if tags_s:
                        cur = kpl_day_tags[(dt_s, c6)]
                        for tp in tags_s:
                            if tp not in cur:
                                cur.append(tp)
                    if sub_s and e > s:
                        mv = 0
                        for tid in sub_s:
                            mv |= (1 << sub_to_idx[tid])
                        mask[s:e, j] |= np.uint64(mv)

    # 4. ZT_DB (mode=ro, <= cutoff) -> KPL_TO_SUB (120d) & fill missing KPL tags
    conn_z = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date <= ?",
        conn_z, params=(cutoff,),
    )
    conn_z.close()
    for r in zt_df.itertuples(index=False):
        c6 = str(r.sec_code).zfill(6)
        j = c2j.get(c6)
        if j is None:
            continue
        dt_s = str(r.trade_date)[:10]
        s = d2i.get(dt_s)
        if s is None:
            continue
        e = min(T, s + 120)
        raw_txt = f"{r.plate_name or ''}+{str(r.reason_desc or '').split('；')[0]}"
        mv = 0
        for part in re.split(r"[+、,，；;()（）]", raw_txt):
            for tid in mr2.KPL_TO_SUB.get(part.strip(), []):
                mv |= (1 << sub_to_idx[tid])
        if mv and e > s:
            mask[s:e, j] |= np.uint64(mv)
        if (dt_s, c6) not in kpl_day_tags and r.plate_name:
            tps = split_kpl_plate(str(r.plate_name))
            if tps:
                kpl_day_tags[(dt_s, c6)] = tps
    return mask, kpl_day_tags

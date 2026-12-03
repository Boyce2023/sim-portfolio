#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_themes.py — Canonical theme ontology, strict PIT code resolver, denial-stripped CNINFO IR QA,
and filtered KPL plate/Elo tracker (filtering plates <5 or >250 stocks).
Zero a_concept_live_snapshot. Zero inst_beta_20261127. All SQLite strictly ?mode=ro.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
R10_DIR = ROOT / "sim-portfolio/backtests_astock/rd_10round_20261202/e3_20cm_ignite_10r"

CONCEPT_BIZ_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
IR_QA_DB = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"

# Explicit denial detector for CNINFO IR Q&A (prevents -22pp false confirmation trap!)
IR_DENIAL_RE = re.compile(
    r"(?:暂未涉及|尚未(?:开展|涉及|供货|合作|量产|研发|实现|形成|进入)|"
    r"暂无(?:涉及|相关|合作|业务|计划|订单)|不存在.*?(?:供货|合作|业务)|"
    r"未直接供货|没有涉及|不涉及|未开展|无相关(?:业务|产品|合作)|"
    r"暂未生产|并未涉及|暂未形成|未直接向|不生产|未生产|未供货|无业务往来)"
)
IR_POS_CONFIRM_RE = re.compile(
    r"(?:已(?:量产|供货|交付|中标|签约|批量|投产|应用|进入.*?供应链)|"
    r"已经(?:量产|供货|交付|中标|投产)|批量(?:供货|生产|交付)|"
    r"正在(?:研发|推进|送样|测试|建设)|中标|签署.*?协议|定点通知)"
)

# Reuse canonical theme dictionaries & matchers from e3r10_themes (zero code duplication!)
if str(R10_DIR) not in sys.path:
    sys.path.append(str(R10_DIR))
from e3r10_themes import (  # noqa: E402
    CANONICAL_THEMES,
    META_EXCLUDE_TAGS,
    build_bj_old_to_92_map,
    clean_stock_name,
    compile_theme_matchers,
    match_ir_tag_to_themes,
    match_kpl_plate_to_themes,
    match_text_to_themes,
    resolve_code6,
)


def build_pit_theme_universe_and_events(
    dates: np.ndarray,
    valid_c6_set: set[str],
    bj_c6_set: set[str],
    end_cutoff: str | None = None,
) -> dict[str, Any]:
    """
    Strictly causal PIT stock<->theme links & anti-drift events:
    1) MAINOP_PRODUCT_PIT
    2) KPL_CONCEPT_FIRST_ADD_PIT (shifted to T+1 tradable date)
    3) cninfo_ir_qa_5y_pit.db with EXPLICIT DENIAL STRIPPING (positive vs denial separated!)
    4) IR_REPORT_CONCEPT_MENTION_PIT (non-negative tags)
    5) Filtered daily KPL plates (excluding meta tags and mega/tiny plates <5 or >250 stocks!)
    """
    dates_list = [str(d)[:10] for d in dates]
    d2i = {d: i for i, d in enumerate(dates_list)}
    T = len(dates_list)

    def next_td_str(dt_str: str) -> str | None:
        idx = int(np.searchsorted(dates, dt_str, side="right"))
        return str(dates[idx]) if idx < T else None

    def cur_or_next_td_str(dt_str: str) -> str | None:
        idx = int(np.searchsorted(dates, dt_str, side="left"))
        return str(dates[idx]) if idx < T else None

    matchers = compile_theme_matchers()
    cb = pd.read_parquet(CONCEPT_BIZ_PARQ)
    if end_cutoff:
        cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= end_cutoff].copy()

    mainop = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    bj_map = build_bj_old_to_92_map(bj_c6_set, mainop)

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

    # 1. MAINOP_PRODUCT_PIT
    noise_mainop = {
        "其他(补充)", "其他", "其他产品", "其他类", "其中:其他", "其他业务", "其他品种",
        "其他主营业务", "其他服务", "其他技术服务", "其他收入", "其他业务收入",
        "销售商品", "产品销售收入", "技术服务",
    }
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
            if prev is None or pct > prev[1]:
                mainop_max_pct[(c6, th)] = (av_ti, pct)

    # 2. KPL_CONCEPT_FIRST_ADD_PIT (known EOD, tradable T+1)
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
        next_dt = next_td_str(fs_dt)
        if not next_dt:
            continue
        for th in ths:
            _reg_link(c6, th, next_dt, "KPL")
        c1_events.append({
            "code": c6, "name": str(r.name or ""), "kpl_plate": str(r.item_name or "").strip(),
            "themes": ths, "first_seen_date": fs_dt, "tradable_t1_date": next_dt,
            "is_emerging_year_add": bool(r.is_emerging_year_add),
            "total_appear_days": int(r.total_appear_days or 1),
        })

    # 3. cninfo_ir_qa_5y_pit.db with DENIAL STRIPPING
    con_qa = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    q_qa = "SELECT sec_code, sec_name, pub_datetime_cst, title, full_text FROM ir_qa"
    if end_cutoff:
        q_qa += f" WHERE substr(pub_datetime_cst, 1, 10) <= '{end_cutoff}'"
    qa_df = pd.read_sql_query(q_qa, con_qa)
    con_qa.close()

    c2_raw_mentions: list[dict[str, Any]] = []
    # Keep per-(c6, safe_eod_ti) QA summary events: (is_denial, is_pos_confirm)
    ir_qa_records: list[tuple[str, str, int, int]] = []  # (code, safe_eod_date, is_denial, is_pos_confirm)

    for r in qa_df.itertuples(index=False):
        c6 = resolve_code6(r.sec_code, r.sec_name, bj_map, valid_c6_set)
        if not c6:
            continue
        pub = str(r.pub_datetime_cst or "")[:19]
        if len(pub) < 10:
            continue
        d_pub = pub[:10]
        hhmmss = pub[11:19] if len(pub) >= 19 else "00:00:00"
        if d_pub not in d2i:
            safe_eod = cur_or_next_td_str(d_pub)
        elif hhmmss == "00:00:00" or hhmmss >= "14:45:00":
            safe_eod = next_td_str(d_pub)
        else:
            safe_eod = d_pub
        if not safe_eod:
            continue

        txt = f"{r.title or ''} {str(r.full_text or '')[:3000]}"
        is_denial = 1 if IR_DENIAL_RE.search(txt) else 0
        is_pos_confirm = 1 if ((not is_denial) and IR_POS_CONFIRM_RE.search(txt)) else 0
        ir_qa_records.append((c6, safe_eod, is_denial, is_pos_confirm))

        # Only register theme links & C2 confirmation events if NOT a denial post!
        if is_denial:
            continue
        ths = match_text_to_themes(txt, matchers)
        for th in ths:
            _reg_link(c6, th, safe_eod, "IR_QA")
            c2_raw_mentions.append({
                "code": c6, "name": str(r.sec_name or ""), "theme": th,
                "src": "cninfo_ir_qa_text", "pub_datetime_cst": pub,
                "safe_eod_date": safe_eod,
            })

    # 4. IR_REPORT_CONCEPT_MENTION_PIT (tags from broker_report / non-QA tags; note IR_QA denials already stripped above)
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
                "code": c6, "name": str(r.name or ""), "theme": th,
                "src": src_lbl, "pub_datetime_cst": dt_s, "safe_eod_date": safe_dt,
            })

    c2_raw_mentions.sort(key=lambda x: (x["safe_eod_date"], x["pub_datetime_cst"], x["src"]))
    c2_seen_pair: set[tuple[str, str]] = set()
    c2_events: list[dict[str, Any]] = []
    for ev in c2_raw_mentions:
        k = (ev["code"], ev["theme"])
        if k not in c2_seen_pair:
            c2_seen_pair.add(k)
            c2_events.append(ev)

    # 5. Parse KPL plates (canonical themes + filtered raw plates 5 <= len <= 250)
    kpl_daily_theme_zt: dict[tuple[str, str], set[str]] = defaultdict(set)
    kpl_daily_stock_themes: dict[tuple[str, str], list[str]] = defaultdict(list)
    kpl_filtered_plates_by_dt: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    dates_set = set(dates_list)
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            if dt_s not in dates_set or (end_cutoff and dt_s > end_cutoff):
                continue
            for pl in o.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                stks = pl.get("stocks", [])
                if (not pname) or (pname in META_EXCLUDE_TAGS):
                    continue
                # Anti-noise filter: exclude tiny (<5) and catch-all mega-plates (>250)
                if len(stks) < 5 or len(stks) > 250:
                    continue
                c6s_day = []
                ths = match_kpl_plate_to_themes(pname, matchers)
                for s in stks:
                    if not s or not s[0]:
                        continue
                    c6 = resolve_code6(s[0], s[1] if len(s) > 1 else "", bj_map, valid_c6_set)
                    if not c6:
                        continue
                    c6s_day.append(c6)
                    for th in ths:
                        kpl_daily_theme_zt[(dt_s, th)].add(c6)
                        if th not in kpl_daily_stock_themes[(dt_s, c6)]:
                            kpl_daily_stock_themes[(dt_s, c6)].append(th)
                if c6s_day:
                    kpl_filtered_plates_by_dt[dt_s].append((pname, c6s_day))

    # 6. Subtheme heat lookup
    heat_map: dict[tuple[str, str], tuple[float, float]] = {}
    if HEAT_PARQ.exists():
        hdf = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "heat_z_20d", "mainline_20d_z120"])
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
        "ir_qa_records": ir_qa_records,
        "kpl_daily_theme_zt": dict(kpl_daily_theme_zt),
        "kpl_daily_stock_themes": dict(kpl_daily_stock_themes),
        "kpl_filtered_plates_by_dt": dict(kpl_filtered_plates_by_dt),
        "heat_map": heat_map,
    }


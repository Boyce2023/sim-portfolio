#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
pit_data_loader.py — Strictly PIT read-only loaders for KPL, ZT Micro Tape,
a_concept_business_pit, US daily prices, and all A-share strategy signal pools.
Zero yfinance (D12). All SQLite connections use mode=ro URI.
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from theme_config import (
    CB_PIT_PARQUET, E2_BEST_CSV, E2_CAND_PQ, E2_HYBRID_CSV,
    E3_BEST_CSV, E3_CAND_PQ, KPL_JSONL, PX_PKL, US_PARQUET,
    V11_20CM_CSV, V23_PKL, ZT_DB, norm_tag,
)


def parse_tags(coarse_plate: str, primary_tag: str, composite_str: str) -> tuple[list[str], list[str]]:
    """Parse KPL/ZT strings into deduplicated (fine_tags, coarse_tags)."""
    import re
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

    # Deduplicate preserving order
    fine = list(dict.fromkeys(fine))
    coarse = list(dict.fromkeys(coarse))
    if not fine and coarse:
        fine = list(coarse)
    return fine, coarse


def load_daily_zt_ledger() -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, list[tuple[str, list[str], list[str]]]], list[str]]:
    """Build daily PIT limit-up ledger and per-stock KPL/ZT tag history (2021-01..2026-11)."""
    daily: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    # 1. KPL JSONL
    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            dt = d["date"]
            if dt < "2021-01-01" or dt > "2026-11-30":
                continue
            for p in d.get("plates", []):
                pname = p["plate"]
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    fine, coarse = parse_tags(pname, st[2], st[3])
                    rec = daily[dt].get(c6)
                    if rec is None:
                        daily[dt][c6] = {"name": str(st[1]), "board": 1, "fine": fine, "coarse": coarse}
                    else:
                        rec["fine"] = list(dict.fromkeys(rec["fine"] + fine))
                        rec["coarse"] = list(dict.fromkeys(rec["coarse"] + coarse))

    # 2. ZT Micro Tape (mode=ro) — brings exact board_count & extends through 2026-11-30
    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    cur = conn.execute(
        "SELECT trade_date, sec_code, sec_name, board_count, plate_name, reason_desc "
        "FROM zt_micro_tape WHERE trade_date >= '2021-01-01' AND trade_date <= '2026-11-30'"
    )
    for dt, code, name, bc, pname, rdesc in cur:
        c6 = str(code).zfill(6)
        fine, coarse = parse_tags(pname or "", "", rdesc or "")
        bc_i = int(bc or 1)
        rec = daily[dt].get(c6)
        if rec is None:
            daily[dt][c6] = {"name": str(name), "board": bc_i, "fine": fine, "coarse": coarse}
        else:
            rec["board"] = max(rec["board"], bc_i)
            if fine:
                rec["fine"] = list(dict.fromkeys(rec["fine"] + fine))
            if coarse:
                rec["coarse"] = list(dict.fromkeys(rec["coarse"] + coarse))
    conn.close()

    trd_dates = sorted(daily.keys())
    stock_hist: dict[str, list[tuple[str, list[str], list[str]]]] = defaultdict(list)
    for dt in trd_dates:
        for c6, info in daily[dt].items():
            if info["fine"] or info["coarse"]:
                stock_hist[c6].append((dt, info["fine"], info["coarse"]))

    return daily, stock_hist, trd_dates


def load_cb_pit_map() -> dict[str, list[tuple[str, str]]]:
    """Load strictly PIT KPL_FIRST_ADD and IR_REPORT_MENTION dates (< buy_date only)."""
    cb = pd.read_parquet(
        CB_PIT_PARQUET,
        columns=["record_type", "pit_avail_date", "code", "item_name"],
    )
    cb = cb[cb["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])].copy()
    cb["code6"] = cb["code"].astype(str).str.zfill(6)
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in cb.sort_values("dt").itertuples(index=False):
        tg = norm_tag(r.item_name)
        if tg:
            cb_map[r.code6].append((r.dt, tg))
    return cb_map


def load_us_returns() -> tuple[list[str], dict[str, dict[str, float]]]:
    """Load US daily split+div adjusted returns by sector basket (2020-12..2026-11)."""
    from theme_config import US_SECTOR_BASKETS

    all_tickers = sorted({t for tks in US_SECTOR_BASKETS.values() for t in tks})
    us = pd.read_parquet(US_PARQUET, columns=["date", "ticker", "adj_close"])
    us = us[us["ticker"].isin(all_tickers)].copy()
    us["date_str"] = us["date"].astype(str).str[:10]
    us = us[(us["date_str"] >= "2020-12-01") & (us["date_str"] <= "2026-11-30")].sort_values(["ticker", "date_str"])
    us["ret"] = us.groupby("ticker")["adj_close"].pct_change()
    us = us.dropna(subset=["ret"])

    sec_daily: dict[str, dict[str, float]] = {}
    all_dates = set()
    for sec, tks in US_SECTOR_BASKETS.items():
        sub = us[us["ticker"].isin(tks)]
        s_map = sub.groupby("date_str")["ret"].mean().to_dict()
        sec_daily[sec] = {str(k): float(v) for k, v in s_map.items()}
        all_dates.update(sec_daily[sec].keys())
    return sorted(all_dates), sec_daily


def load_all_strategy_pools() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load unified modern (2021-01..2026-11) candidate pools + px_compact benchmark."""
    with open(PX_PKL, "rb") as f:
        px = pickle.load(f)
    with open(V23_PKL, "rb") as f:
        v23 = pickle.load(f)

    pools: dict[str, pd.DataFrame] = {}

    # 1. 20cm v11 (all 809 & S>=80)
    df20 = pd.read_csv(V11_20CM_CSV)
    df20["code6"] = df20["c6"].astype(str).str.zfill(6)
    df20["pool"] = "20cm_v11"
    df20["strategy"] = "20cm"
    df20["hold_days"] = df20["hold_bars"].astype(int)
    pools["20cm_v11"] = df20[(df20["buy_date"] >= "2021-01-01") & (df20["buy_date"] <= "2026-11-30")].reset_index(drop=True)

    # 2. V23 pool6, ep45, fangong (030 fee)
    p030 = v23["pools_by_fee"]["030"]
    for k in ("pool6", "ep45", "fangong"):
        df = p030[k].copy()
        df["pool"] = k
        df = df[(df["buy_date"] >= "2021-01-01") & (df["buy_date"] <= "2026-11-30")].reset_index(drop=True)
        pools[k] = df

    # 3. E2 & E3 candidate pools (standard 30bps net_ret, plus 50bps col)
    for nm, pq in [("E2_cand", E2_CAND_PQ), ("E3_cand", E3_CAND_PQ)]:
        df = pd.read_parquet(pq)
        df = df[(df["buy_date"] >= "2021-01-01") & (df["buy_date"] <= "2026-11-30")].reset_index(drop=True)
        df["pool"] = nm
        df["net_ret"] = (1.0 + df["gross_ret"].astype(float)) * 0.997 - 1.0
        df["net_ret_50"] = (1.0 + df["gross_ret"].astype(float)) * 0.995 - 1.0
        pools[nm] = df

    # 4. E2/E3 trades_best & E2_hybrid
    e2b = pd.read_csv(E2_BEST_CSV)
    e2b["buy_date"] = e2b["entry_date"].astype(str).str[:10]
    e2b["code6"] = e2b["code"].astype(str).str.zfill(6)
    e2b["name"] = e2b["pit_name"].astype(str)
    e2b["net_ret"] = e2b["net30_ret_pct"].astype(float) / 100.0
    e2b["strategy"] = "E2_best"
    e2b["pool"] = "E2_best"
    pools["E2_best"] = e2b[(e2b["buy_date"] >= "2021-01-01") & (e2b["buy_date"] <= "2026-11-30")].reset_index(drop=True)

    e2h = pd.read_csv(E2_HYBRID_CSV)
    e2h["buy_date"] = e2h["entry_date"].astype(str).str[:10]
    e2h["code6"] = e2h["code"].astype(str).str.zfill(6)
    e2h["name"] = e2h["pit_name"].astype(str)
    e2h["net_ret"] = e2h["net30_ret_pct"].astype(float) / 100.0
    e2h["strategy"] = "E2_hybrid"
    e2h["pool"] = "E2_hybrid"
    pools["E2_hybrid"] = e2h[(e2h["buy_date"] >= "2021-01-01") & (e2h["buy_date"] <= "2026-11-30")].reset_index(drop=True)

    e3b = pd.read_csv(E3_BEST_CSV)
    e3b["buy_date"] = e3b["buy_date"].astype(str).str[:10]
    e3b["code6"] = e3b["code"].astype(str).str.zfill(6)
    e3b["net_ret"] = e3b["net_50bps"].astype(float)
    e3b["strategy"] = "E3_best"
    e3b["pool"] = "E3_best"
    pools["E3_best"] = e3b[(e3b["buy_date"] >= "2021-01-01") & (e3b["buy_date"] <= "2026-11-30")].reset_index(drop=True)

    # 5. Extra priority pools: fangong full candidates + high_dragon full candidates
    from extra_pools_loader import load_fangong_pools, load_high_dragon_pools
    pools.update(load_fangong_pools())
    pools.update(load_high_dragon_pools())

    return pools, px

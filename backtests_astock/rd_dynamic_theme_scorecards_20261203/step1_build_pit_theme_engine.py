#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_pit_theme_engine.py
Strictly PIT (<= cutoff) builder for the 4 Dynamic Money-First Theme Mechanisms:
  M1: Money-First Reverse Theme Inference (09:30-09:45 turnover, big yizi, >=3 board, cross-strategy)
  M2: News-Without-Price Dead Narrative (SW2 + SUB_THEME flash/IR heat vs price/ZT lag)
  M3: Recent-Memory Mainline Awakening (20-90d mainline -> 8-35d quiet -> T0 re-ignition)
  M4: Auction Overheat & Yizi Exhaustion (T0 yizi + T+1 09:25 peer open_pct >+5% / yizi)

Zero yfinance (D12). SQLite mode=ro. Supports --cutoff for physical truncation zero-drift proof.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import bisect
import json
import pickle
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BUILDER_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
if str(BUILDER_DIR) not in sys.path:
    sys.path.insert(0, str(BUILDER_DIR))
import w0_3_theme_dictionary as td  # noqa: E402

GENERIC_NOISE = {
    "", "其他", "ST板块", "ST摘帽", "摘帽", "次新股", "核准制次新股", "注册制次新股",
    "业绩增长", "一季报增长", "中报增长", "三季报增长", "年报增长", "业绩预增",
    "高送转", "拟减持", "超跌", "股权转让", "ST", "退市整理",
}


def parse_kpl_tags(raw_items: list[str]) -> set[str]:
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


def build_pit_sw2_strict(cutoff: str) -> tuple[list[str], dict[str, list[tuple[str, str]]]]:
    sw = pd.read_parquet(SIM / "data/v3_deps/sw_2021_pit_clean.parquet")
    sw_cut = sw[sw["start_date"].astype(str) <= cutoff].copy()
    xwalk = td.build_sw2014_to_sw2021_crosswalk(sw_cut)
    sw21 = sw_cut[sw_cut["is_sw2021"]]
    sw2_list = sorted(sw21["sw2"].dropna().unique().tolist())
    sw_cut["sw2_res"] = sw_cut["sw2"].fillna(sw_cut["industry_code"].map(xwalk))
    sw_cut = sw_cut[sw_cut["sw2_res"].notna()].sort_values(["code", "start_date"])
    hist: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for c6, sd, s2 in zip(sw_cut["code"], sw_cut["start_date"], sw_cut["sw2_res"]):
        hist[str(c6).zfill(6)].append((str(sd)[:10], str(s2)))
    return sw2_list, dict(hist)


def build_pit_sub_theme_map(cutoff: str) -> dict[str, list[tuple[str, str]]]:
    """Map stock code -> sorted list of (pit_avail_date, sub_theme_id) strictly <= cutoff."""
    sub_regex = td.compile_keyword_map({tid: kws for tid, _, _, kws in td.SUB_THEME_DEFS})
    cb = pd.read_parquet(SIM / "data/a_concept_business_pit.parquet")
    cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= cutoff].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)

    # First map explicit stock names mentioned in SUB_THEME_DEFS
    name_to_subs: dict[str, list[str]] = defaultdict(list)
    for tid, _, _, kws in td.SUB_THEME_DEFS:
        for kw in kws:
            if len(kw) >= 3 and re.fullmatch(r"[\u4e00-\u9fa5A-Za-z0-9]+", kw):
                name_to_subs[kw].append(tid)

    stock_sub_events: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in cb.itertuples(index=False):
        dt_s = str(r.pit_avail_date)[:10]
        nm = str(r.name or "").strip()
        it = str(r.item_name or "").strip()
        if nm in name_to_subs:
            for tid in name_to_subs[nm]:
                stock_sub_events[r.c6].append(("2020-01-01", tid))
        txt = f"{it} {str(r.detail_text or '')}"
        for tid, pat in sub_regex.items():
            if pat.search(txt):
                stock_sub_events[r.c6].append((dt_s, tid))

    out: dict[str, list[tuple[str, str]]] = {}
    for c6, lst in stock_sub_events.items():
        first_seen: dict[str, str] = {}
        for dt_s, tid in lst:
            if tid not in first_seen or dt_s < first_seen[tid]:
                first_seen[tid] = dt_s
        out[c6] = sorted((dt_s, tid) for tid, dt_s in first_seen.items())
    return out


def load_daily_market(cutoff: str) -> dict[str, Any]:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    flt = (ds.field("date") >= pd.Timestamp("2020-08-24")) & (ds.field("date") <= pd.Timestamp(cutoff))
    a1 = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    a2 = ds.dataset(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    a1["dl"], a2["dl"] = 0, 1
    raw = pd.concat([a1, a2], ignore_index=True)
    del a1, a2
    raw["c6"] = raw["ticker"].astype(str).str[:6]
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw[
        raw["ticker"].str.endswith((".SH", ".SZ"))
        & raw["c6"].str.startswith(("00", "30", "60", "688", "689"))
        & (raw["close"] > 0)
    ].copy()
    raw = raw.sort_values(["c6", "dt", "dl"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

    cal = sorted(raw["dt"].unique().tolist())
    codes = sorted(raw["c6"].unique().tolist())
    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(cal), len(codes)

    ti = raw["dt"].map(d2i).to_numpy(np.int32)
    jj = raw["c6"].map(c2j).to_numpy(np.int32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    amt = np.zeros((T, N), dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)

    ac_use = np.where(raw["adj_close"].notna() & (raw["adj_close"].to_numpy(np.float64) > 0), raw["adj_close"].to_numpy(np.float64), raw["close"].to_numpy(np.float64))
    sc_r = ac_use / raw["close"].to_numpy(np.float64)
    ac[ti, jj] = ac_use.astype(np.float32)
    ao[ti, jj] = (raw["open"].to_numpy(np.float64) * sc_r).astype(np.float32)
    ah[ti, jj] = (raw["high"].to_numpy(np.float64) * sc_r).astype(np.float32)
    al[ti, jj] = (raw["low"].to_numpy(np.float64) * sc_r).astype(np.float32)
    amt[ti, jj] = raw["amount"].fillna(0.0).to_numpy(np.float32)
    ht[ti, jj] = (raw["volume"].to_numpy(np.float64) > 0) & (raw["open"].to_numpy(np.float64) > 0)
    del raw

    # Previous close (carrying across suspension days cleanly)
    ac_df = pd.DataFrame(ac)
    ac_ff = ac_df.ffill().to_numpy(np.float32)
    pac = np.full((T, N), np.nan, dtype=np.float32)
    pac[1:] = ac_ff[:-1]

    is_20 = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
    lim = np.where(is_20, 0.20, 0.10)[None, :].astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        op_pct = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
        ret_1d = np.where(ht & (pac > 0), ac / pac - 1.0, np.nan).astype(np.float32)
        ret_5d = np.full((T, N), np.nan, dtype=np.float32)
        ret_10d = np.full((T, N), np.nan, dtype=np.float32)
        ret_5d[5:] = np.where(ht[5:] & (ac_ff[:-5] > 0), ac[5:] / ac_ff[:-5] - 1.0, np.nan)
        ret_10d[10:] = np.where(ht[10:] & (ac_ff[:-10] > 0), ac[10:] / ac_ff[:-10] - 1.0, np.nan)

    is_yizi_open = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_pct >= lim - 0.003)
    is_open_zt = ht & (op_pct >= lim - 0.003)
    is_zt_px = ht & (ret_1d >= lim - 0.004) & (np.abs(ac - ah) <= np.maximum(ah * 1e-4, 1e-4))

    # CSI 300 daily close & return strictly <= cutoff
    idx_j = json.loads((SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text())
    sh300 = {k: float(v) for k, v in idx_j.get("sh000300", {}).items() if k <= cutoff}
    c300_c = np.array([sh300.get(d, np.nan) for d in cal], dtype=np.float64)
    c300_s = pd.Series(c300_c).ffill()
    c300_ret = c300_s.pct_change().fillna(0.0).to_numpy(np.float64)

    return {
        "cal": cal, "d2i": d2i, "codes": codes, "c2j": c2j, "T": T, "N": N,
        "op_pct": op_pct, "ret_1d": ret_1d, "ret_5d": ret_5d, "ret_10d": ret_10d,
        "amt": amt, "ht": ht, "is_20": is_20, "lim": lim,
        "is_yizi_open": is_yizi_open, "is_open_zt": is_open_zt, "is_zt_px": is_zt_px,
        "c300_ret": c300_ret,
    }


def build_zt_kpl_and_concepts(cutoff: str, mkt: dict[str, Any]) -> dict[str, Any]:
    cal, d2i, c2j = mkt["cal"], mkt["d2i"], mkt["c2j"]
    T = mkt["T"]

    # 1. Parse KPL daily stock tags <= cutoff
    kpl_day_tags: dict[tuple[str, str], set[str]] = {}
    with open(SIM / "data/kpl_plates_5y_2021_2026_complete.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            dt = str(d["date"])[:10]
            if dt > cutoff or dt not in d2i:
                continue
            for p in d.get("plates", []):
                pl = str(p.get("plate", "")).strip()
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    raw_l = [pl, st[2] if len(st) > 2 else "", st[3] if len(st) > 3 else ""]
                    tags = parse_kpl_tags(raw_l)
                    if tags:
                        kpl_day_tags.setdefault((dt, c6), set()).update(tags)

    # 2. Read ZT micro tape (SQLite mode=ro) <= cutoff
    conn = sqlite3.connect(f"file:{SIM / 'data/zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, board_count, open_board_count, plate_name, reason_desc "
        "FROM zt_micro_tape WHERE trade_date <= ?",
        conn, params=(cutoff,),
    )
    conn.close()
    zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["dt"] = zt_df["trade_date"].astype(str).str[:10]
    zt_df = zt_df[zt_df["c6"].isin(c2j) & zt_df["dt"].isin(d2i)].copy()
    nm_s = zt_df["sec_name"].fillna("").astype(str)
    zt_df["is_st_nm"] = nm_s.str.contains("ST|退", regex=True)
    zt_df = zt_df[~zt_df["is_st_nm"]].copy().reset_index(drop=True)

    # Build day -> concept stats & stock ZT tag history (strictly <= dt)
    stock_zt_events: dict[str, list[tuple[int, set[str]]]] = defaultdict(list)
    concept_daily: list[dict[str, dict[str, Any]]] = [defaultdict(lambda: {
        "zt_cnt": 0, "yizi_cnt": 0, "early_turn_cnt": 0, "early35_cnt": 0,
        "big_yizi_cnt": 0, "hi_board_cnt": 0, "max_board": 0, "pion_w": 0.0,
        "cm20_cnt": 0, "lb2_cnt": 0, "lb3_cnt": 0, "lb4_cnt": 0, "zt_j": [],
    }) for _ in range(T)]
    day_tot_pion_w = np.zeros(T, dtype=np.float64)
    day_tot_zt = np.zeros(T, dtype=np.int32)
    day_tot_yizi = np.zeros(T, dtype=np.int32)

    for r in zt_df.itertuples(index=False):
        ti = d2i[r.dt]
        j = c2j[r.c6]
        tags = kpl_day_tags.get((r.dt, r.c6))
        if not tags:
            fb = [str(r.plate_name or "")]
            head = str(r.reason_desc or "").split("；")[0].split(";")[0].strip()
            if 1 <= len(head) <= 18:
                fb.append(head)
            tags = parse_kpl_tags(fb)
        if not tags:
            continue

        stock_zt_events[r.c6].append((ti, tags))
        fst = str(r.first_seal_time or "15:00:00")
        obc = 0 if pd.isna(r.open_board_count) else int(r.open_board_count)
        bc = 1 if pd.isna(r.board_count) else int(r.board_count)
        sa = 0.0 if pd.isna(r.seal_amount) else float(r.seal_amount)
        day_amt = float(mkt["amt"][ti, j])
        seal_r = sa / day_amt if day_amt > 1e5 else 0.0
        is_yizi = (fst <= "09:30:00") and (obc == 0)
        is_early_turn = (not is_yizi) and (fst > "09:25:00") and (fst <= "09:45:00")
        is_early35 = (not is_yizi) and (fst > "09:25:00") and (fst <= "09:35:00")
        is_big_yizi = is_yizi and ((sa >= 1e8) or (seal_r >= 0.30))
        is_hi_board = bc >= 3
        pw = 1.5 * float(is_early_turn) + 1.0 * float(is_big_yizi) + 2.0 * float(is_hi_board)
        if pw == 0.0 and fst <= "10:00:00":
            pw = 0.5
        is_20c = bool(mkt["is_20"][j])

        day_tot_pion_w[ti] += pw
        day_tot_zt[ti] += 1
        day_tot_yizi[ti] += int(is_yizi)

        cd_t = concept_daily[ti]
        for c in tags:
            st = cd_t[c]
            st["zt_cnt"] += 1
            st["yizi_cnt"] += int(is_yizi)
            st["early_turn_cnt"] += int(is_early_turn)
            st["early35_cnt"] += int(is_early35)
            st["big_yizi_cnt"] += int(is_big_yizi)
            st["hi_board_cnt"] += int(is_hi_board)
            if bc > st["max_board"]:
                st["max_board"] = bc
            st["pion_w"] += pw
            st["cm20_cnt"] += int(is_20c)
            st["lb2_cnt"] += int(bc == 2)
            st["lb3_cnt"] += int(bc >= 3)
            st["lb4_cnt"] += int(bc >= 4)
            st["zt_j"].append(j)

    # Sort stock_zt_events by ti
    for c6 in stock_zt_events:
        stock_zt_events[c6].sort(key=lambda x: x[0])

    # 3. Also load PIT KPL_CONCEPT_FIRST_ADD_PIT & IR_REPORT_CONCEPT_MENTION_PIT <= cutoff as fallback
    cb = pd.read_parquet(SIM / "data/a_concept_business_pit.parquet")
    cb = cb[cb["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])].copy()
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["dt"] <= cutoff].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb_fallback: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in cb.itertuples(index=False):
        it = str(r.item_name).strip()
        if it not in GENERIC_NOISE and len(it) <= 18:
            cb_fallback[r.c6].append((r.dt, it))
    for c6 in cb_fallback:
        cb_fallback[c6].sort(key=lambda x: x[0])

    # Build concept timeline index for fast M3 lookback: concept -> sorted list of ti where zt_cnt > 0
    concept_ti_hist: dict[str, list[int]] = defaultdict(list)
    for ti in range(T):
        for c in concept_daily[ti]:
            concept_ti_hist[c].append(ti)

    return {
        "concept_daily": concept_daily,
        "concept_ti_hist": dict(concept_ti_hist),
        "day_tot_pion_w": day_tot_pion_w,
        "day_tot_zt": day_tot_zt,
        "day_tot_yizi": day_tot_yizi,
        "stock_zt_events": dict(stock_zt_events),
        "cb_fallback": dict(cb_fallback),
    }


def load_heat_and_sw2(cutoff: str, mkt: dict[str, Any], sw2_hist: dict[str, list[tuple[str, str]]],
                      sub_hist: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    h = pd.read_parquet(SIM / "data/pit_flash_ir_industry_heat_2021_2026.parquet")
    h = h[h["trade_date"].astype(str).str[:10] <= cutoff].copy()

    # Fast dict lookup: (layer, theme_id_or_name, trade_date) -> tuple of metrics
    sw2_lu: dict[tuple[str, str], tuple[float, ...]] = {}
    sub_lu: dict[tuple[str, str], tuple[float, ...]] = {}
    sw2_df = h[h["theme_layer"] == "SW2"]
    for r in sw2_df.itertuples(index=False):
        sw2_lu[(str(r.theme_name), str(r.trade_date)[:10])] = (
            float(r.flash_avail_flag or 0),
            float(r.share_pct_rank_5d) if pd.notna(r.share_pct_rank_5d) else np.nan,
            float(r.heat_z_60d) if pd.notna(r.heat_z_60d) else np.nan,
            float(r.surge_ratio_5d_vs_60d) if pd.notna(r.surge_ratio_5d_vs_60d) else np.nan,
            float(r.ir_surge_z_60d) if pd.notna(r.ir_surge_z_60d) else np.nan,
            float(r.retail_lag_pct_rank) if pd.notna(r.retail_lag_pct_rank) else np.nan,
            float(r.sw2_ew_ret_5d) if pd.notna(r.sw2_ew_ret_5d) else np.nan,
            float(r.sw2_ew_ret_20d) if pd.notna(r.sw2_ew_ret_20d) else np.nan,
            float(r.flash_x_ir_resonance) if pd.notna(r.flash_x_ir_resonance) else np.nan,
        )

    sub_df = h[h["theme_layer"] == "SUB_THEME"]
    for r in sub_df.itertuples(index=False):
        sub_lu[(str(r.theme_id), str(r.trade_date)[:10])] = (
            float(r.flash_avail_flag or 0),
            float(r.share_pct_rank_5d) if pd.notna(r.share_pct_rank_5d) else np.nan,
            float(r.heat_z_60d) if pd.notna(r.heat_z_60d) else np.nan,
            float(r.surge_ratio_5d_vs_60d) if pd.notna(r.surge_ratio_5d_vs_60d) else np.nan,
            float(r.ir_surge_z_60d) if pd.notna(r.ir_surge_z_60d) else np.nan,
            float(r.retail_lag_pct_rank) if pd.notna(r.retail_lag_pct_rank) else np.nan,
        )

    # Precompute SW2 cross-sectional ret5 rank & ZT count per (sw2, dt) strictly from PIT SW2 + mkt
    d2i, cal, c2j = mkt["d2i"], mkt["cal"], mkt["c2j"]
    T, N = mkt["T"], mkt["N"]
    # Map each stock j's SW2 as of cutoff chunks cleanly via binary search
    sw2_by_j: list[tuple[list[str], list[str]]] = [([], []) for _ in range(N)]
    for c6, j in c2j.items():
        lst = sw2_hist.get(c6, [])
        if lst:
            sw2_by_j[j] = ([x[0] for x in lst], [x[1] for x in lst])

    # Compute SW2 daily ZT count & 5d/10d ew ret rank
    sw2_zt_daily: dict[tuple[str, str], int] = defaultdict(int)
    for ti, dt in enumerate(cal):
        if dt < "2020-12-01":
            continue
        zt_js = np.flatnonzero(mkt["is_zt_px"][ti])
        for j in zt_js:
            dts_j, s2s_j = sw2_by_j[j]
            if not dts_j:
                continue
            pos = bisect.bisect_right(dts_j, dt) - 1
            if pos >= 0:
                sw2_zt_daily[(s2s_j[pos], dt)] += 1

    sw2_zt5: dict[tuple[str, str], int] = {}
    sw2_ret5_rk: dict[tuple[str, str], float] = {}
    all_sw2_names = sorted({s2 for (s2, _) in sw2_lu.keys()})
    for ti, dt in enumerate(cal):
        if dt < "2021-01-01":
            continue
        r5_vals = []
        for s2 in all_sw2_names:
            z5 = sum(sw2_zt_daily.get((s2, cal[tk]), 0) for tk in range(max(0, ti - 4), ti + 1))
            sw2_zt5[(s2, dt)] = z5
            tup = sw2_lu.get((s2, dt))
            if tup is not None and np.isfinite(tup[6]):
                r5_vals.append((s2, tup[6]))
        if r5_vals:
            r5_vals.sort(key=lambda x: x[1])
            n_r = len(r5_vals)
            for idx_r, (s2, _) in enumerate(r5_vals):
                sw2_ret5_rk[(s2, dt)] = (idx_r + 0.5) / n_r

    # Compute SUB_THEME 5d equal-weight return & ZT count strictly PIT
    sub_members_by_j: list[tuple[list[str], list[str]]] = [([], []) for _ in range(N)]
    sub_id_to_js: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for c6, j in c2j.items():
        lst = sub_hist.get(c6, [])
        if lst:
            sub_members_by_j[j] = ([x[0] for x in lst], [x[1] for x in lst])
            for dt_s, sid in lst:
                sub_id_to_js[sid].append((dt_s, j))

    return {
        "sw2_lu": sw2_lu, "sub_lu": sub_lu,
        "sw2_zt5": sw2_zt5, "sw2_ret5_rk": sw2_ret5_rk,
        "sw2_by_j": sw2_by_j, "sub_members_by_j": sub_members_by_j,
        "sub_id_to_js": dict(sub_id_to_js),
    }


def get_pit_stock_concepts(c6: str, t0_idx: int, t0_dt: str, zk: dict[str, Any]) -> tuple[set[str], str]:
    """Return strictly PIT concepts as of T0 15:00 + source tier."""
    evs = zk["stock_zt_events"].get(c6, [])
    # 1. Exact T0 ZT tags
    for ti, tags in reversed(evs):
        if ti == t0_idx:
            return set(tags), "T0_ZT"
        if ti < t0_idx:
            break
    # 2. Recent 180 trading days KPL/ZT tags (strictly <= t0_idx)
    recent_tags: set[str] = set()
    for ti, tags in reversed(evs):
        if ti <= t0_idx and ti >= t0_idx - 180:
            recent_tags.update(tags)
        elif ti < t0_idx - 180:
            break
    if recent_tags:
        return recent_tags, "HIST_180D_ZT"
    # 3. Older KPL/ZT tags (<= t0_idx) + PIT KPL/IR concept business additions <= t0_dt
    fb_tags: set[str] = set()
    for ti, tags in reversed(evs):
        if ti <= t0_idx:
            fb_tags.update(tags)
            break
    for dt_s, it in zk["cb_fallback"].get(c6, []):
        if dt_s <= t0_dt:
            fb_tags.add(it)
    if fb_tags:
        return fb_tags, "CB_PIT_FB"
    return set(), "NONE"


def score_candidate_theme_features(
    c6: str, t0_dt: str, buy_dt: str,
    mkt: dict[str, Any], zk: dict[str, Any], hs: dict[str, Any],
) -> dict[str, Any]:
    d2i, c2j = mkt["d2i"], mkt["c2j"]
    t0_idx = d2i.get(t0_dt)
    b_idx = d2i.get(buy_dt)
    if t0_idx is None or b_idx is None or c6 not in c2j:
        return {"pit_ok": 0}
    j = c2j[c6]
    tags, tag_src = get_pit_stock_concepts(c6, t0_idx, t0_dt, zk)

    # === M1: Money-First Reverse Theme Inference (<= T0 15:00) ===
    cd_list = zk["concept_daily"]
    w1_tot = max(float(zk["day_tot_pion_w"][t0_idx]), 1.0)
    w3_tot = max(float(sum(zk["day_tot_pion_w"][max(0, t0_idx - k)] for k in range(3))), 1.0)

    m1_pion_w_1d = 0.0
    m1_pion_sh_1d = 0.0
    m1_pion_w_3d = 0.0
    m1_pion_sh_3d = 0.0
    m1_early_turn_1d = 0
    m1_early_turn_3d = 0
    m1_early35_1d = 0
    m1_big_yizi_1d = 0
    m1_hi_board_1d = 0
    m1_max_board_1d = 0
    m1_max_board_3d = 0
    m1_zt_1d = 0
    m1_zt_3d = 0
    m1_x_20cm_1d = 0
    m1_x_20cm_3d = 0
    m1_x_lb3_1d = 0
    m1_x_lb3_3d = 0
    m1_x_lb2_1d = 0
    m1_zt_5d = 0

    best_c_1d, best_c_1d_zt = None, -1
    best_c_3d, best_c_3d_zt = None, -1

    for c in sorted(tags):
        s0 = cd_list[t0_idx].get(c)
        if s0 is not None:
            pw1 = float(s0["pion_w"])
            if pw1 > m1_pion_w_1d:
                m1_pion_w_1d = pw1
                m1_pion_sh_1d = pw1 / w1_tot
            m1_early_turn_1d = max(m1_early_turn_1d, int(s0["early_turn_cnt"]))
            m1_early35_1d = max(m1_early35_1d, int(s0["early35_cnt"]))
            m1_big_yizi_1d = max(m1_big_yizi_1d, int(s0["big_yizi_cnt"]))
            m1_hi_board_1d = max(m1_hi_board_1d, int(s0["hi_board_cnt"]))
            m1_max_board_1d = max(m1_max_board_1d, int(s0["max_board"]))
            m1_zt_1d = max(m1_zt_1d, int(s0["zt_cnt"]))
            m1_x_20cm_1d = max(m1_x_20cm_1d, int(s0["cm20_cnt"]))
            m1_x_lb3_1d = max(m1_x_lb3_1d, int(s0["lb3_cnt"]))
            m1_x_lb2_1d = max(m1_x_lb2_1d, int(s0["lb2_cnt"]))
            if int(s0["zt_cnt"]) > best_c_1d_zt:
                best_c_1d_zt = int(s0["zt_cnt"])
                best_c_1d = c

        pw3, et3, zt3, mb3, cm20_3, lb3_3 = 0.0, 0, 0, 0, 0, 0
        for k in range(3):
            tk = t0_idx - k
            if tk < 0:
                continue
            sk = cd_list[tk].get(c)
            if sk is not None:
                dec = (1.0, 0.7, 0.5)[k]
                pw3 += dec * float(sk["pion_w"])
                et3 += int(sk["early_turn_cnt"])
                zt3 += int(sk["zt_cnt"])
                mb3 = max(mb3, int(sk["max_board"]))
                cm20_3 += int(sk["cm20_cnt"])
                lb3_3 += int(sk["lb3_cnt"])
        if pw3 > m1_pion_w_3d:
            m1_pion_w_3d = pw3
            m1_pion_sh_3d = pw3 / w3_tot
        m1_early_turn_3d = max(m1_early_turn_3d, et3)
        m1_zt_3d = max(m1_zt_3d, zt3)
        m1_max_board_3d = max(m1_max_board_3d, mb3)
        m1_x_20cm_3d = max(m1_x_20cm_3d, cm20_3)
        m1_x_lb3_3d = max(m1_x_lb3_3d, lb3_3)
        zt5 = sum(int(cd_list[t0_idx - k][c]["zt_cnt"]) for k in range(5) if (t0_idx - k >= 0 and c in cd_list[t0_idx - k]))
        m1_zt_5d = max(m1_zt_5d, zt5)
        if zt3 > best_c_3d_zt:
            best_c_3d_zt = zt3
            best_c_3d = c

    # === M2: News-Without-Price Dead Narrative (<= T0 15:00) ===
    dts_j, s2s_j = hs["sw2_by_j"][j]
    pos_s2 = bisect.bisect_right(dts_j, t0_dt) - 1
    sw2_nm = s2s_j[pos_s2] if pos_s2 >= 0 else None
    tup_sw2 = hs["sw2_lu"].get((sw2_nm, t0_dt)) if sw2_nm else None
    m2_sw2_flash_avail = int(tup_sw2[0]) if tup_sw2 else 0
    m2_sw2_flash_rk5 = tup_sw2[1] if tup_sw2 else np.nan
    m2_sw2_heat_z60 = tup_sw2[2] if tup_sw2 else np.nan
    m2_sw2_surge_5v60 = tup_sw2[3] if tup_sw2 else np.nan
    m2_sw2_ir_z60 = tup_sw2[4] if tup_sw2 else np.nan
    m2_sw2_retail_rk = tup_sw2[5] if tup_sw2 else np.nan
    m2_sw2_ew_ret5 = tup_sw2[6] if tup_sw2 else np.nan
    m2_sw2_ew_ret20 = tup_sw2[7] if tup_sw2 else np.nan
    m2_sw2_flash_x_ir = tup_sw2[8] if tup_sw2 else np.nan
    m2_sw2_ret5_rk = hs["sw2_ret5_rk"].get((sw2_nm, t0_dt), np.nan) if sw2_nm else np.nan
    m2_sw2_zt5 = hs["sw2_zt5"].get((sw2_nm, t0_dt), 0) if sw2_nm else 0
    m2_sw2_news_minus_px = (m2_sw2_flash_rk5 - m2_sw2_ret5_rk) if (np.isfinite(m2_sw2_flash_rk5) and np.isfinite(m2_sw2_ret5_rk)) else np.nan

    # SUB_THEME news heat + SUB_THEME 5d ew_ret & zt5 strictly PIT
    dts_sb, sbs_j = hs["sub_members_by_j"][j]
    sub_ids = [sbs_j[i] for i in range(len(dts_sb)) if dts_sb[i] <= t0_dt]
    m2_sub_flash_rk5, m2_sub_heat_z60, m2_sub_ir_z60 = np.nan, np.nan, np.nan
    m2_sub_ew_ret5, m2_sub_zt5 = np.nan, 0
    best_sub_id = None
    for sid in sorted(sub_ids):
        tsb = hs["sub_lu"].get((sid, t0_dt))
        if tsb is not None:
            if np.isfinite(tsb[1]):
                if (not np.isfinite(m2_sub_flash_rk5)) or (tsb[1] > m2_sub_flash_rk5):
                    m2_sub_flash_rk5 = tsb[1]
                    best_sub_id = sid
            if np.isfinite(tsb[2]):
                m2_sub_heat_z60 = max(m2_sub_heat_z60, tsb[2]) if np.isfinite(m2_sub_heat_z60) else tsb[2]
            if np.isfinite(tsb[4]):
                m2_sub_ir_z60 = max(m2_sub_ir_z60, tsb[4]) if np.isfinite(m2_sub_ir_z60) else tsb[4]
    if best_sub_id is not None:
        mem_js = [pj for dt_s, pj in hs["sub_id_to_js"].get(best_sub_id, []) if dt_s <= t0_dt]
        if mem_js:
            r5s = [float(mkt["ret_5d"][t0_idx, pj]) for pj in mem_js if np.isfinite(mkt["ret_5d"][t0_idx, pj])]
            if r5s:
                m2_sub_ew_ret5 = float(np.mean(r5s))
            m2_sub_zt5 = int(sum(int(mkt["is_zt_px"][max(0, t0_idx - 4):t0_idx + 1, pj].sum()) for pj in mem_js))

    m2_stk_ret5 = float(mkt["ret_5d"][t0_idx, j]) if np.isfinite(mkt["ret_5d"][t0_idx, j]) else np.nan
    m2_stk_ret10 = float(mkt["ret_10d"][t0_idx, j]) if np.isfinite(mkt["ret_10d"][t0_idx, j]) else np.nan

    # === M3: Recent-Memory Mainline Awakening (<= T0 15:00) ===
    m3_awake_strict = 0
    m3_awake_loose = 0
    m3_climax_cont = 0
    m3_best_ml_gap = 999
    m3_best_quiet_streak = 0
    m3_max_zt_20_90 = 0
    m3_max_bd_20_90 = 0
    m3_recent7_max_zt = 0

    for c in sorted(tags):
        s0 = cd_list[t0_idx].get(c)
        zt_now = int(s0["zt_cnt"]) if s0 else 0
        et_now = int(s0["early_turn_cnt"]) if s0 else 0
        if zt_now < 2:
            continue
        # Scan [t0_idx - 120 .. t0_idx - 1]
        ml_gaps_all = []
        ml_20_90 = 0
        ml_15_90 = 0
        mx_zt_20_90 = 0
        mx_bd_20_90 = 0
        rec7_mx_zt = 0
        rec7_mx_bd = 0
        quiet_streak = 0
        still_quiet = True
        for k in range(1, 121):
            tk = t0_idx - k
            if tk < 0:
                break
            sk = cd_list[tk].get(c)
            z_k = int(sk["zt_cnt"]) if sk else 0
            b_k = int(sk["max_board"]) if sk else 0
            if 1 <= k <= 7:
                rec7_mx_zt = max(rec7_mx_zt, z_k)
                rec7_mx_bd = max(rec7_mx_bd, b_k)
            if still_quiet:
                if z_k <= 2 and b_k <= 2:
                    quiet_streak += 1
                else:
                    still_quiet = False
            is_ml_big = (z_k >= 8) or (b_k >= 4)
            is_ml_med = (z_k >= 6) or (b_k >= 4)
            if is_ml_big:
                ml_gaps_all.append(k)
            if 8 <= k <= 90:
                mx_zt_20_90 = max(mx_zt_20_90, z_k)
                mx_bd_20_90 = max(mx_bd_20_90, b_k)
                if is_ml_big:
                    ml_20_90 += 1
                if is_ml_med:
                    ml_15_90 += 1

        gap_first = ml_gaps_all[0] if ml_gaps_all else 999
        m3_best_ml_gap = min(m3_best_ml_gap, gap_first)
        m3_best_quiet_streak = max(m3_best_quiet_streak, quiet_streak)
        m3_max_zt_20_90 = max(m3_max_zt_20_90, mx_zt_20_90)
        m3_max_bd_20_90 = max(m3_max_bd_20_90, mx_bd_20_90)
        m3_recent7_max_zt = max(m3_recent7_max_zt, rec7_mx_zt)

        is_cont = (rec7_mx_zt >= 5) or (rec7_mx_bd >= 4)
        if is_cont:
            m3_climax_cont = 1
        # Strict awakening: recent 20-90d mainline (gap 8..90), quiet >= 8 days before T0, re-ignition today (zt >= 3 or (zt>=2 and early_turn>=1))
        if (ml_20_90 >= 1) and (quiet_streak >= 8) and (not is_cont) and (zt_now >= 3 or (zt_now >= 2 and et_now >= 1)):
            m3_awake_strict = 1
        # Loose awakening: mainline in 8..120d, quiet >= 5 days, re-ignition zt >= 2
        if (ml_15_90 >= 1) and (quiet_streak >= 5) and (not is_cont) and (zt_now >= 2):
            m3_awake_loose = 1

    # === M4: Auction Overheat & Yizi Exhaustion (T0 yizi + T+1 09:25 peer open_pct) ===
    # Primary T0 active concept c_star = best_c_1d (if none, best_c_3d)
    c_star = best_c_1d if best_c_1d is not None else best_c_3d
    m4_t0_yizi_cnt = 0
    m4_t0_peer_cnt = 0
    m4_t1_peer_open_avg = np.nan
    m4_t1_peer_open_max = np.nan
    m4_t1_peer_yizi_cnt = 0
    m4_t1_peer_gt5_cnt = 0
    m4_t1_peer_gt5_ratio = np.nan
    m4_t1_peer_gt3_ratio = np.nan
    m4_t1_peer_neg2_ratio = np.nan

    if c_star is not None:
        s_star = cd_list[t0_idx].get(c_star)
        if s_star is not None:
            peer_js = [pj for pj in s_star["zt_j"] if pj != j]
            m4_t0_peer_cnt = len(peer_js)
            self_yizi = int(mkt["is_yizi_open"][t0_idx, j]) if t0_idx is not None else 0
            m4_t0_yizi_cnt = max(0, int(s_star["yizi_cnt"]) - self_yizi)
            if peer_js:
                ops = [float(mkt["op_pct"][b_idx, pj]) for pj in peer_js if np.isfinite(mkt["op_pct"][b_idx, pj])]
                yzs = [int(mkt["is_open_zt"][b_idx, pj]) for pj in peer_js if mkt["ht"][b_idx, pj]]
                if ops:
                    m4_t1_peer_open_avg = float(np.mean(ops))
                    m4_t1_peer_open_max = float(np.max(ops))
                    m4_t1_peer_gt5_cnt = int(sum(1 for x in ops if x > 0.05))
                    m4_t1_peer_gt5_ratio = float(m4_t1_peer_gt5_cnt / len(ops))
                    m4_t1_peer_gt3_ratio = float(sum(1 for x in ops if x > 0.03) / len(ops))
                    m4_t1_peer_neg2_ratio = float(sum(1 for x in ops if x < -0.02) / len(ops))
                    m4_t1_peer_yizi_cnt = int(sum(yzs))

    # Also compute ALL-tags union peer overheat at T+1 09:25 (for multi-tag stocks)
    all_peer_js = set()
    for c in sorted(tags):
        sc_t = cd_list[t0_idx].get(c)
        if sc_t is not None:
            for pj in sc_t["zt_j"]:
                if pj != j:
                    all_peer_js.add(pj)
    m4_all_peer_cnt = len(all_peer_js)
    m4_all_peer_open_avg = np.nan
    m4_all_peer_gt5_ratio = np.nan
    m4_all_peer_yizi_cnt = 0
    if all_peer_js:
        ops_a = [float(mkt["op_pct"][b_idx, pj]) for pj in sorted(all_peer_js) if np.isfinite(mkt["op_pct"][b_idx, pj])]
        if ops_a:
            m4_all_peer_open_avg = float(np.mean(ops_a))
            m4_all_peer_gt5_ratio = float(sum(1 for x in ops_a if x > 0.05) / len(ops_a))
            m4_all_peer_yizi_cnt = int(sum(int(mkt["is_open_zt"][b_idx, pj]) for pj in all_peer_js if mkt["ht"][b_idx, pj]))

    m4_mkt_yizi_t1 = int(mkt["is_open_zt"][b_idx].sum())
    m4_mkt_yizi_t0 = int(zk["day_tot_yizi"][t0_idx])

    return {
        "pit_ok": 1,
        "tag_src": tag_src,
        "n_tags": len(tags),
        "primary_c": c_star or "",
        "sw2": sw2_nm or "",
        # M1
        "m1_pion_w_1d": round(m1_pion_w_1d, 4),
        "m1_pion_sh_1d": round(m1_pion_sh_1d, 6),
        "m1_pion_w_3d": round(m1_pion_w_3d, 4),
        "m1_pion_sh_3d": round(m1_pion_sh_3d, 6),
        "m1_early_turn_1d": m1_early_turn_1d,
        "m1_early_turn_3d": m1_early_turn_3d,
        "m1_early35_1d": m1_early35_1d,
        "m1_big_yizi_1d": m1_big_yizi_1d,
        "m1_hi_board_1d": m1_hi_board_1d,
        "m1_max_board_1d": m1_max_board_1d,
        "m1_max_board_3d": m1_max_board_3d,
        "m1_zt_1d": m1_zt_1d,
        "m1_zt_3d": m1_zt_3d,
        "m1_zt_5d": m1_zt_5d,
        "m1_x_20cm_1d": m1_x_20cm_1d,
        "m1_x_20cm_3d": m1_x_20cm_3d,
        "m1_x_lb3_1d": m1_x_lb3_1d,
        "m1_x_lb3_3d": m1_x_lb3_3d,
        "m1_x_lb2_1d": m1_x_lb2_1d,
        # M2
        "m2_sw2_flash_avail": m2_sw2_flash_avail,
        "m2_sw2_flash_rk5": m2_sw2_flash_rk5,
        "m2_sw2_heat_z60": m2_sw2_heat_z60,
        "m2_sw2_surge_5v60": m2_sw2_surge_5v60,
        "m2_sw2_ir_z60": m2_sw2_ir_z60,
        "m2_sw2_retail_rk": m2_sw2_retail_rk,
        "m2_sw2_ew_ret5": m2_sw2_ew_ret5,
        "m2_sw2_ew_ret20": m2_sw2_ew_ret20,
        "m2_sw2_flash_x_ir": m2_sw2_flash_x_ir,
        "m2_sw2_ret5_rk": m2_sw2_ret5_rk,
        "m2_sw2_zt5": m2_sw2_zt5,
        "m2_sw2_news_minus_px": m2_sw2_news_minus_px,
        "m2_sub_flash_rk5": m2_sub_flash_rk5,
        "m2_sub_heat_z60": m2_sub_heat_z60,
        "m2_sub_ir_z60": m2_sub_ir_z60,
        "m2_sub_ew_ret5": m2_sub_ew_ret5,
        "m2_sub_zt5": m2_sub_zt5,
        "m2_stk_ret5": m2_stk_ret5,
        "m2_stk_ret10": m2_stk_ret10,
        # M3
        "m3_awake_strict": m3_awake_strict,
        "m3_awake_loose": m3_awake_loose,
        "m3_climax_cont": m3_climax_cont,
        "m3_best_ml_gap": m3_best_ml_gap,
        "m3_best_quiet_streak": m3_best_quiet_streak,
        "m3_max_zt_20_90": m3_max_zt_20_90,
        "m3_max_bd_20_90": m3_max_bd_20_90,
        "m3_recent7_max_zt": m3_recent7_max_zt,
        # M4
        "m4_t0_yizi_cnt": m4_t0_yizi_cnt,
        "m4_t0_peer_cnt": m4_t0_peer_cnt,
        "m4_t1_peer_open_avg": m4_t1_peer_open_avg,
        "m4_t1_peer_open_max": m4_t1_peer_open_max,
        "m4_t1_peer_yizi_cnt": m4_t1_peer_yizi_cnt,
        "m4_t1_peer_gt5_cnt": m4_t1_peer_gt5_cnt,
        "m4_t1_peer_gt5_ratio": m4_t1_peer_gt5_ratio,
        "m4_t1_peer_gt3_ratio": m4_t1_peer_gt3_ratio,
        "m4_t1_peer_neg2_ratio": m4_t1_peer_neg2_ratio,
        "m4_all_peer_cnt": m4_all_peer_cnt,
        "m4_all_peer_open_avg": m4_all_peer_open_avg,
        "m4_all_peer_gt5_ratio": m4_all_peer_gt5_ratio,
        "m4_all_peer_yizi_cnt": m4_all_peer_yizi_cnt,
        "m4_mkt_yizi_t1": m4_mkt_yizi_t1,
        "m4_mkt_yizi_t0": m4_mkt_yizi_t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-25")
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    cutoff = args.cutoff
    t0 = time.time()

    print(f"[Step1:{args.tag}] Building strictly PIT Market & Theme Engine (cutoff={cutoff})...", flush=True)
    sw2_list, sw2_hist = build_pit_sw2_strict(cutoff)
    sub_hist = build_pit_sub_theme_map(cutoff)
    mkt = load_daily_market(cutoff)
    zk = build_zt_kpl_and_concepts(cutoff, mkt)
    hs = load_heat_and_sw2(cutoff, mkt, sw2_hist, sub_hist)

    cal = mkt["cal"]
    prev_dt = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    def _enrich(df_in: pd.DataFrame, code_col: str, buy_col: str, sig_col: str | None = None) -> pd.DataFrame:
        rows = []
        for r in df_in.itertuples(index=False):
            bdt = str(getattr(r, buy_col))[:10]
            if bdt > cutoff:
                continue
            c6 = str(getattr(r, code_col)).zfill(6)
            sdt = str(getattr(r, sig_col))[:10] if (sig_col and str(getattr(r, sig_col))[:10]) else prev_dt.get(bdt, "")
            feat = score_candidate_theme_features(c6, sdt, bdt, mkt, zk, hs)
            rows.append(feat)
        fdf = pd.DataFrame(rows)
        sub = df_in[df_in[buy_col].astype(str).str[:10] <= cutoff].reset_index(drop=True)
        return pd.concat([sub, fdf], axis=1)

    # 1. 20cm v11 (809 signals)
    v11 = pd.read_csv(SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/v11_unified_redteam_attack/final_v11_all_scored_signals.csv")
    v11["c6"] = v11["c6"].astype(str).str.zfill(6)
    e_20cm = _enrich(v11, "c6", "buy_date", "sig_date")

    # 2. Fangong (w2_winner_scores tape17 + union22, p_gate==0 & buyable on T+1)
    w2 = pd.read_parquet(SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    w2["t0_date"] = w2["t0_date"].astype(str).str[:10]
    w2["buy_date"] = w2["buy_date"].astype(str).str[:10]
    fg_sub = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"] | w2["in_union22"])].copy()
    fg_sub["c6"] = fg_sub["code6"].astype(str).str.zfill(6)
    fg_sub = fg_sub.sort_values(["t0_date", "c6", "cohort"]).drop_duplicates(["t0_date", "c6"], keep="first").reset_index(drop=True)
    # Also guard renamed corporate clones (e.g. 302132 duplicating 300114)
    has_300114 = set(fg_sub.loc[fg_sub["c6"] == "300114", "t0_date"].astype(str))
    fg_sub = fg_sub[~((fg_sub["c6"] == "302132") & (fg_sub["t0_date"].astype(str).isin(has_300114)))].reset_index(drop=True)
    # Match exact step0 buyable_open filter
    buy_ok = []
    for r in fg_sub.itertuples(index=False):
        bdt = str(r.buy_date)[:10]
        if bdt > cutoff or bdt not in mkt["d2i"] or r.c6 not in mkt["c2j"]:
            buy_ok.append(False)
            continue
        bi, ji = mkt["d2i"][bdt], mkt["c2j"][r.c6]
        op = float(mkt["op_pct"][bi, ji])
        ok = bool(mkt["ht"][bi, ji]) and (not bool(mkt["is_yizi_open"][bi, ji])) and np.isfinite(op) and (-0.08 <= op <= 0.08)
        buy_ok.append(ok)
    fg_sub = fg_sub[buy_ok].copy().reset_index(drop=True)
    e_fg = _enrich(fg_sub, "c6", "buy_date", "t0_date")

    # 3. High + 1to2 + 2to3 + 3to4 from rd038_master_cache
    cb_m = pickle.load(open(SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb"))
    e_pools = {"20cm": e_20cm, "fangong": e_fg}
    for sk in ("high", "1to2", "2to3", "3to4"):
        dfk = cb_m["pools_ext"][sk].copy()
        if sk == "1to2":
            dfk = dfk[dfk["sim_ok"]].copy()
        dfk["c6"] = dfk["code"].astype(str).str.zfill(6)
        dfk = dfk[dfk["exit_date"].astype(str).str[:10] <= cutoff].copy().reset_index(drop=True)
        e_pools[sk] = _enrich(dfk, "c6", "buy_date", "sig_date" if sk == "2to3" else None)

    # 4. Larger-sample high_shouyin from cand_high_dragon (prev_streak>=3 & ~is_zt_today & pct>open_pct, D2 open -> D2 close & exit_1111)
    hd = pd.read_parquet(SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/cand_high_dragon.parquet")
    hd_sy = hd[(hd["prev_streak"] >= 3) & (~hd["is_zt_today"]) & (hd["pct"] > hd["open_pct"])].copy()
    hd_sy["d1_date"] = hd_sy["buy_date"].astype(str).str[:10]
    hd_sy["d2_buy_date"] = [cal[mkt["d2i"][d] + 1] if (d in mkt["d2i"] and mkt["d2i"][d] + 1 < len(cal)) else "" for d in hd_sy["d1_date"]]
    hd_sy = hd_sy[(hd_sy["d2_buy_date"] != "") & (hd_sy["d2_buy_date"] <= cutoff)].copy().reset_index(drop=True)
    # Simulate D2 open -> D2 close net_ret (0.30% fee) & D2 open -> break close (up to 5d)
    hd_rows = []
    # Load exact adj_open/adj_close for hd_sy codes
    hd_codes = set(hd_sy["code"].astype(str).str.zfill(6))
    for r in hd_sy.itertuples(index=False):
        bdt = r.d2_buy_date
        c6 = str(r.code).zfill(6)
        if bdt not in mkt["d2i"] or c6 not in mkt["c2j"]:
            continue
        bi, ji = mkt["d2i"][bdt], mkt["c2j"][c6]
        if not bool(mkt["ht"][bi, ji]) or bool(mkt["is_yizi_open"][bi, ji]):
            continue
        op = float(mkt["op_pct"][bi, ji])
        r1 = float(mkt["ret_1d"][bi, ji])
        if not (np.isfinite(op) and np.isfinite(r1)) or (op < -0.065 or op > 0.045):
            continue
        # D2 open -> D2 close gross = (1+r1)/(1+op) - 1
        d2_ret = ((1.0 + r1) / (1.0 + op)) * (1.0 - 0.0030) - 1.0
        # 1111 ride: hold while ZT from D2 onward, exit on first non-ZT close (defer DT)
        ei = bi
        cum_g = (1.0 + r1) / (1.0 + op)
        if bool(mkt["is_zt_px"][bi, ji]):
            k = 1
            while bi + k < len(cal) and k <= 5:
                tk = bi + k
                if not bool(mkt["ht"][tk, ji]):
                    k += 1
                    continue
                rk = float(mkt["ret_1d"][tk, ji])
                if np.isfinite(rk):
                    cum_g *= (1.0 + rk)
                if not bool(mkt["is_zt_px"][tk, ji]):
                    ei = tk
                    break
                ei = tk
                k += 1
        ex_dt = cal[ei]
        if ex_dt > cutoff:
            continue
        r1111 = cum_g * (1.0 - 0.0030) - 1.0
        hd_rows.append({
            "c6": c6, "name": str(r.name), "d1_date": r.d1_date, "buy_date": bdt,
            "exit_date": ex_dt, "prev_streak": int(r.prev_streak),
            "sole_max": int(r.prev_streak == r.mkt_max_board_prev),
            "open_pct_d2": round(op * 100.0, 2), "net_ret_d2": d2_ret, "net_ret": r1111,
        })
    hd_df = pd.DataFrame(hd_rows)
    e_pools["high_sy_wide"] = _enrich(hd_df, "c6", "buy_date", "d1_date")

    # 5. 4to5 B6 bought from w2_4to5_enriched_master
    d45 = pd.read_parquet(SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    b6 = d45[d45["B6_auc_sweet_2_7_bought"] == 1].copy()
    b6["c6"] = b6["code"].astype(str).str.zfill(6)
    b6["buy_date"] = b6["buy_date"].astype(str).str[:10]
    b6["exit_date"] = b6["exdt_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"].astype(str).str[:10]
    b6 = b6[b6["exit_date"] <= cutoff].copy().reset_index(drop=True)
    # Convert 20bps -> 30bps fee
    r20 = b6["ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"].to_numpy(float)
    b6["net_ret_030"] = ((1.0 + r20) / 0.9980) * 0.9970 - 1.0
    e_pools["4to5"] = _enrich(b6, "c6", "buy_date", "sig_date")

    # Save benchmarks + enriched pools
    bench = pd.DataFrame({"date": cal, "csi300_ret": mkt["c300_ret"]})
    out_obj = {"cutoff": cutoff, "cal": cal, "bench": bench, "pools": e_pools}
    out_path = CACHE_DIR / f"pit_enriched_{args.tag}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(out_obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[Step1:{args.tag}] Saved {out_path} in {time.time()-t0:.1f}s:")
    for k, dfk in e_pools.items():
        print(f"  {k:13s}: n={len(dfk):4d}, pit_ok={int(dfk['pit_ok'].sum())}/{len(dfk)}, dates={dfk['buy_date'].min()}..{dfk['buy_date'].max()}")


if __name__ == "__main__":
    main()

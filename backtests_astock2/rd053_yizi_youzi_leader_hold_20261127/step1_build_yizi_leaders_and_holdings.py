#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD053 Step 1: Q8 Data Foundation & Strictly PIT Yizi Youzi Leader Mapper (Low-RSS < 1.2 GB).

Identifies two strictly causal (<= d-1 close) layers of "一字板游资龙一" (One-Word Limit-Up Youzi Leaders):
  1) `cyz_` (Same-Concept Yizi Leader): non-self stock in matching KPL / ZT concept themes <= d-1
  2) `myz_` (Market-Wide Space Yizi Leader): highest-board non-self yizi leader across all A-shares

Strict PIT Rules:
  - Zero yfinance (D12).
  - Excludes ST stocks (via PIT zt_micro_tape + kpl_plates + is_st_pit + |ret|>6.5% override).
  - Excludes unopened IPOs within 20 listing days (`list_age <= 20` without prior post-listing open,
    plus strict `list_age <= 5` exclusion).
  - Excludes the holding stock itself (`lc6 != my_c6`).
  - Covers all 7 strategies: Official 1,195 trades (1,158 6-strat + 37 4to5 SJ114_E4_DtDefer)
    and Full Buyable Pool (3,927 6-strat + 37 SJ114 + unique G1_Base_V20_114 extra).
  - Expands each trade across `hold_offset = 0 .. max(orig_exit_offset, 2)` so BOTH
    Direction 1 (Hold Extension to T+1 15:00 / T+2 09:25 / T+2 15:00) and
    Direction 2 (Early Escape at T+1 09:25 / Intraday 5m / T+2+) have exact real bars.
  - Also records State E (`_prev` yizi leader from T0-1 that cracked/big-loss on buy_date T0).
  - Chunked streaming on `stock_day_core_features_pit.parquet` keeps peak RSS strictly < 1.5 GB.
  - Supports `--end-cutoff YYYY-MM-DD` for 2024-12-31 physical truncation zero-leakage proof.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import pickle
import re
import resource
import sqlite3
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD048 = f"{SIM}/backtests_astock2/rd048_4small_gems_polish_integration_20261126"
P3_V22 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
OUT_DIR = f"{SIM}/backtests_astock2/rd053_yizi_youzi_leader_hold_20261127"

CORE_PQ = f"{WAVE1}/stock_day_core_features_pit.parquet"
POOLS_PQ = f"{WAVE1}/pools_6strat_master_newfactors_pit.parquet"
ZT_DB = f"{SIM}/data/zt_micro_tape_5y_pit.db"
KPL_JSONL = f"{SIM}/data/kpl_plates_2018_2026_merged.jsonl"
RD038_CACHE = f"{RD038}/_cache/rd038_master_cache.pkl"
V22_DIRB_PKL = f"{P3_V22}/_cache/v22_dirb_ledgers_full.pkl"
RD048_G1_PQ = f"{RD048}/wave1a_gem1_gem3/rd048_gem1_trades.parquet"

SKIP_PLATES = {"其他", "ST板块", "无", "", "新股与次新股"}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def extract_theme_tokens(raw_plate: str) -> list[str]:
    """Normalize KPL plate or ZT tag string into clean atomic concept themes."""
    if not raw_plate:
        return []
    s = str(raw_plate).strip()
    if s in SKIP_PLATES:
        return []
    tokens = []
    for part in re.split(r"[,，+/、;；]", s):
        part = part.strip()
        if not part or part in SKIP_PLATES:
            continue
        m = re.match(r"^([^()（）]+)[(（]([^()（）]+)[)）]$", part)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            if a and a not in SKIP_PLATES:
                tokens.append(a)
            if b and b not in SKIP_PLATES:
                tokens.append(b)
        else:
            cleaned = re.sub(r"[()（）]", " ", part).strip()
            for sub in cleaned.split():
                if sub and sub not in SKIP_PLATES:
                    tokens.append(sub)
    seen = set()
    out = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def calc_ld_zt_px(prev_close: float, is_20cm: bool, is_30cm: bool, is_st: bool) -> tuple[float, float]:
    """Exact A-share integer-fen ROUND_HALF_UP limit-down and limit-up prices."""
    if not np.isfinite(prev_close) or prev_close <= 0:
        return np.nan, np.nan
    lim = 30 if is_30cm else (20 if is_20cm else (5 if is_st else 10))
    pc_fen = int(round(prev_close * 100.0))
    ld_fen = (pc_fen * (100 - lim) + 50) // 100
    zt_fen = (pc_fen * (100 + lim) + 50) // 100
    return ld_fen / 100.0, zt_fen / 100.0


def load_all_7strat_trades() -> pd.DataFrame:
    """Load 6-strategy pool (3,927 buyable, 1,158 official) + 7th strategy 4to5 (37 official SJ114 + extra)."""
    cols = [
        "strategy", "buy_date", "entry_date", "exit_date", "sig_date", "code", "name",
        "base_score", "v20_score", "orig_score", "is_pass_official", "orig_pass",
        "net_ret", "ret", "buy_hhmm", "exit_hhmm", "buy_price", "exit_price",
        "sim_ok", "open_pct", "hold_bars", "exit_reason", "plate",
        "is_s_tier", "is_v20_slot1", "pool_layer", "year", "era_tag", "is_oos_split",
    ]
    p6 = pd.read_parquet(POOLS_PQ, columns=cols)
    p6["code"] = p6["code"].astype(str).str.zfill(6)
    p6["buy_date"] = p6["buy_date"].astype(str).str[:10]
    p6["exit_date"] = p6["exit_date"].astype(str).str[:10]
    p6["sig_date"] = p6["sig_date"].astype(str).str[:10]
    p6["buy_hhmm"] = pd.to_numeric(p6["buy_hhmm"], errors="coerce").fillna(925).astype(int)
    p6["exit_hhmm"] = pd.to_numeric(p6["exit_hhmm"], errors="coerce").fillna(1500).astype(int)

    buyable6 = p6[(p6["pool_layer"] != "untrig") & (p6["sim_ok"] == 1) & (p6["exit_date"] > p6["buy_date"])].copy()
    buyable6["is_20cm_px_adj"] = buyable6["strategy"] == "20cm"

    with open(RD038_CACHE, "rb") as f:
        cache = pickle.load(f)
    ext_lu = {}
    for st, df in cache["pools_ext"].items():
        for r in df.itertuples(index=False):
            ext_lu[(st, str(r.buy_date)[:10], str(r.code).zfill(6))] = (
                float(r.net_ret_030), float(r.net_ret_050), float(r.net_ret_080), float(r.net_ret_native)
            )
    del cache

    n030, n050, n080, nnat = [], [], [], []
    for r in buyable6.itertuples(index=False):
        v = ext_lu.get((r.strategy, r.buy_date, r.code))
        if v is not None:
            n030.append(v[0]); n050.append(v[1]); n080.append(v[2]); nnat.append(v[3])
        else:
            fee_nat = 0.0030 if r.strategy == "20cm" else 0.0020
            gr = (1.0 + float(r.net_ret)) / (1.0 - fee_nat) - 1.0
            n030.append((1.0 + gr) * 0.997 - 1.0)
            n050.append((1.0 + gr) * 0.995 - 1.0)
            n080.append((1.0 + gr) * 0.992 - 1.0)
            nnat.append(float(r.net_ret))
    buyable6["net_ret_030"] = n030
    buyable6["net_ret_050"] = n050
    buyable6["net_ret_080"] = n080
    buyable6["net_ret_native"] = nnat

    with open(V22_DIRB_PKL, "rb") as f:
        dirb = pickle.load(f)["ledgers"]
    df_sj = dirb["SJ114_E4_DtDefer"]["raw"].copy()
    del dirb
    df_sj["code"] = df_sj["code"].astype(str).str.zfill(6)
    df_sj["buy_date"] = df_sj["buy_date"].astype(str).str[:10]
    df_sj["exit_date"] = df_sj["exit_date"].astype(str).str[:10]

    sj_keys = set(zip(df_sj["buy_date"], df_sj["code"]))
    g1_pq = pd.read_parquet(RD048_G1_PQ)
    g1_extra = g1_pq[(g1_pq["variant"] == "G1_Base_V20_114") & (~g1_pq["is_single_slot"])].copy()
    g1_extra["code"] = g1_extra["code"].astype(str).str.zfill(6)
    g1_extra["buy_date"] = g1_extra["buy_date"].astype(str).str[:10]
    g1_extra["exit_date"] = g1_extra["exit_date"].astype(str).str[:10]
    g1_extra = g1_extra[~g1_extra.apply(lambda r: (r["buy_date"], r["code"]) in sj_keys, axis=1)].copy()

    rows_45 = []
    for src_df, pass_flag, layer_tag in [(df_sj, 1, "4to5_sj114_official"), (g1_extra, 0, "4to5_base_extra")]:
        for r in src_df.itertuples(index=False):
            bp = float(r.buy_price_val) if pd.notna(getattr(r, "buy_price_val", np.nan)) else float(r.buy_price)
            r030 = float(r.net_ret_030)
            mtm_raw = json.loads(r.mtm_pairs_json) if getattr(r, "mtm_pairs_json", "") else []
            rows_45.append({
                "strategy": "4to5",
                "buy_date": r.buy_date,
                "entry_date": r.buy_date,
                "exit_date": r.exit_date,
                "sig_date": r.buy_date,
                "code": r.code,
                "name": str(r.name),
                "base_score": float(r.score),
                "v20_score": float(r.score),
                "orig_score": float(r.score),
                "is_pass_official": pass_flag,
                "orig_pass": pass_flag,
                "net_ret": float(r.net_ret),
                "ret": float(r.net_ret),
                "buy_hhmm": int(getattr(r, "buy_hhmm", 925)),
                "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)),
                "buy_price": bp,
                "exit_price": np.nan,
                "sim_ok": 1,
                "open_pct": float(getattr(r, "open_pct", np.nan)),
                "hold_bars": max(1, len(mtm_raw) - 1),
                "exit_reason": "E4_DtDefer" if pass_flag == 1 else "E4_Base",
                "plate": "",
                "is_s_tier": int(float(r.score) >= 120.0),
                "is_v20_slot1": 0,
                "pool_layer": layer_tag,
                "year": int(r.buy_date[:4]),
                "era_tag": "OOS_2526" if r.buy_date >= "2025-01-01" else "IS_le24",
                "is_oos_split": int(r.buy_date >= "2025-01-01"),
                "is_20cm_px_adj": False,
                "net_ret_030": r030,
                "net_ret_050": float(r.net_ret_050),
                "net_ret_080": float(r.net_ret_080),
                "net_ret_native": float(r.net_ret),
            })

    df_45 = pd.DataFrame(rows_45)
    all_tr = pd.concat([buyable6, df_45], ignore_index=True)
    all_tr = all_tr.sort_values(["buy_date", "strategy", "code"], kind="mergesort").reset_index(drop=True)
    all_tr["trade_uid"] = [f"{r.strategy}|{r.buy_date}|{r.code}" for r in all_tr.itertuples(index=False)]
    gc.collect()
    return all_tr


def build_pit_yizi_market_state(all_tr: pd.DataFrame, end_cutoff: str | None = None) -> dict:
    """
    Chunked low-RSS builder for strictly PIT stock-day bars, yizi leaders, and KPL/ZT maps.
    Keeps ONLY needed rows (holding stock rows + yizi leader rows and their next-day d bars),
    guaranteeing peak RSS strictly < 1.5 GB.
    """
    t0 = time.time()
    holding_codes = set(all_tr["code"].astype(str).str.zfill(6).unique())

    # Pass 1: lightweight scan of (dt, c6) to get full calendar & ALL tickers (zero pre-filter bias)
    print("[Step1] Pass 1: scanning calendar & all tickers ...", flush=True)
    flt_p1 = ds.field("dt") >= "2020-12-01"
    if end_cutoff:
        flt_p1 = flt_p1 & (ds.field("dt") <= end_cutoff)

    cal_set = set()
    cand_c6 = set(holding_codes)
    sc_p1 = ds.dataset(CORE_PQ).scanner(columns=["dt", "c6"], filter=flt_p1, batch_size=262144, use_threads=False)
    for batch in sc_p1.to_batches():
        dfb = batch.to_pandas()
        cal_set.update(dfb["dt"].astype(str).str[:10].unique())
        cand_c6.update(dfb["c6"].astype(str).str.zfill(6).unique())
        del dfb
    pa.default_memory_pool().release_unused()
    gc.collect()

    cal = sorted(cal_set)
    cal_idx = {d: i for i, d in enumerate(cal)}
    cand_list = sorted(cand_c6)
    print(f"  cal={len(cal)} ({cal[0]}..{cal[-1]}), cand_c6={len(cand_list)}, RSS={rss_mb()} MB", flush=True)

    # Load PIT ZT micro tape & KPL plates
    print("[Step1] Loading strictly PIT zt_micro_tape & KPL plates ...", flush=True)
    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    q = "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, board_count, open_board_count, plate_name FROM zt_micro_tape"
    if end_cutoff:
        q += f" WHERE trade_date <= '{end_cutoff}'"
    zt_df = pd.read_sql(q, conn)
    conn.close()
    zt_df["dt"] = zt_df["trade_date"].astype(str).str[:10]
    zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["zt_is_st"] = zt_df["sec_name"].astype(str).str.upper().str.contains("ST", na=False) | (zt_df["plate_name"] == "ST板块")

    kpl_day_plates = {}
    kpl_stock_appear = defaultdict(list)
    kpl_stock_day_tokens = defaultdict(set)
    kpl_st_events = defaultdict(list)

    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt = str(o["date"])[:10]
            if dt < "2020-12-01" or (end_cutoff and dt > end_cutoff):
                continue
            if dt not in cal_idx:
                continue
            plist_raw = o.get("plates", [])
            if not any(p.get("stocks") for p in plist_raw):
                continue
            day_entries = []
            for p in plist_raw:
                pname = str(p.get("plate", "")).strip()
                stks = p.get("stocks", [])
                if not stks:
                    continue
                is_st_bucket = (pname == "ST板块")
                p_tokens = set(extract_theme_tokens(pname))
                non_st_codes = []
                for s in stks:
                    c6 = str(s[0]).zfill(6)
                    sname = str(s[1]).strip() if len(s) > 1 else ""
                    s_is_st = is_st_bucket or ("ST" in sname.upper())
                    kpl_st_events[c6].append((dt, s_is_st))
                    if s_is_st:
                        continue
                    non_st_codes.append(c6)
                    if pname not in SKIP_PLATES:
                        st_toks = set(p_tokens)
                        if len(s) > 2:
                            st_toks.update(extract_theme_tokens(s[2]))
                        if len(s) > 3:
                            st_toks.update(extract_theme_tokens(s[3]))
                        if st_toks:
                            kpl_stock_appear[c6].append((dt, pname, st_toks))
                            kpl_stock_day_tokens[(dt, c6)].update(st_toks)
                if pname not in SKIP_PLATES and non_st_codes:
                    day_entries.append({"plate": pname, "tokens": p_tokens, "codes": non_st_codes})
            kpl_day_plates[dt] = day_entries

    zt_nonst_map = {}
    zt_st_map = {}
    for r in zt_df.itertuples(index=False):
        if r.zt_is_st:
            zt_st_map[(r.dt, r.c6)] = True
            kpl_st_events[r.c6].append((r.dt, True))
        else:
            bc = int(r.board_count) if pd.notna(r.board_count) else 1
            sa = float(r.seal_amount) if pd.notna(r.seal_amount) else 0.0
            fst = str(r.first_seal_time or "").strip()
            obc = int(r.open_board_count) if pd.notna(r.open_board_count) else 99
            pn = str(r.plate_name or "").strip()
            sn = str(r.sec_name or "").strip()
            ptoks = set(extract_theme_tokens(pn))
            zt_nonst_map[(r.dt, r.c6)] = (bc, sa, fst, obc, pn, sn, ptoks)
            kpl_st_events[r.c6].append((r.dt, False))
            if ptoks:
                kpl_stock_appear[r.c6].append((r.dt, pn, ptoks))
                kpl_stock_day_tokens[(r.dt, r.c6)].update(ptoks)
    del zt_df
    gc.collect()

    st_state_by_c6 = {c6: sorted(set(evs)) for c6, evs in kpl_st_events.items()}

    # Precompute exact (dt, c6) pairs needed for holding stocks
    needed_hold_pairs = set()
    for r in all_tr.itertuples(index=False):
        bd, ed, hc6 = r.buy_date, r.exit_date, r.code
        if end_cutoff and bd > end_cutoff:
            continue
        bi = cal_idx.get(bd)
        ei = cal_idx.get(ed)
        if bi is None:
            continue
        max_ti = min(max(ei if ei is not None else bi + 2, bi + 2), len(cal) - 1)
        for ti in range(max(0, bi - 1), max_ti + 1):
            needed_hold_pairs.add((cal[ti], hc6))

    # Compact global store ONLY for retained rows (holding pairs + yizi leader pairs & their next-day bars)
    sd_cols = [
        "dt", "c6", "open", "high", "low", "close", "adj_factor", "prev_close_raw",
        "ret_1d", "is_zt", "is_yizi_zt", "is_st_pit", "amount_yi", "list_age",
    ]
    # Process cand_list in 8 chunks to keep peak RSS strictly < 1.3 GB
    n_chunks = 8
    chunk_sz = (len(cand_list) + n_chunks - 1) // n_chunks

    kept_rows = {}  # (dt, c6) -> compact tuple
    yizi_cands_by_dt = defaultdict(list)

    print(f"[Step1] Streaming {n_chunks} ticker chunks (~{chunk_sz} tickers/chunk) ...", flush=True)
    for ch_i in range(n_chunks):
        sub_codes = cand_list[ch_i * chunk_sz : (ch_i + 1) * chunk_sz]
        if not sub_codes:
            continue
        # Core parquet stores c6 as 6-char string (matching zfill(6))
        flt_ch = flt_p1 & ds.field("c6").isin(sub_codes)
        parts = []
        sc_ch = ds.dataset(CORE_PQ).scanner(columns=sd_cols, filter=flt_ch, batch_size=131072, use_threads=False)
        for batch in sc_ch.to_batches():
            dfb = batch.to_pandas()
            if not dfb.empty:
                parts.append(dfb)
        if not parts:
            continue
        sd = pd.concat(parts, ignore_index=True)
        del parts
        sd["dt"] = sd["dt"].astype(str).str[:10]
        sd["c6"] = sd["c6"].astype(str).str.zfill(6)
        sd = sd.sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)

        post1_opened_bar = (sd["list_age"] >= 2) & ((sd["high"] > sd["low"] + 1e-4) | (sd["is_yizi_zt"] == 0))
        ever_opened_post1 = post1_opened_bar.groupby(sd["c6"], sort=False).cummax().to_numpy(bool)
        age_arr = sd["list_age"].to_numpy(np.int32)
        elig_arr = (age_arr > 5) & ((age_arr > 20) | ever_opened_post1)

        c6_arr = sd["c6"].to_numpy()
        dt_arr = sd["dt"].to_numpy()
        op_arr = sd["open"].to_numpy(np.float64)
        hi_arr = sd["high"].to_numpy(np.float64)
        lo_arr = sd["low"].to_numpy(np.float64)
        cl_arr = sd["close"].to_numpy(np.float64)
        adj_arr = sd["adj_factor"].to_numpy(np.float64)
        pc_arr = sd["prev_close_raw"].to_numpy(np.float64)
        r1_arr = sd["ret_1d"].to_numpy(np.float64)
        amt_arr = sd["amount_yi"].to_numpy(np.float64)
        core_st_arr = sd["is_st_pit"].to_numpy(bool)
        core_yizi_arr = sd["is_yizi_zt"].to_numpy(bool)
        n_sd = len(sd)

        prev_c6 = ""
        prev_dt_idx = -999
        cur_streak = 0
        cur_st = False
        ev_ptr = 0
        cur_evs = []
        prev_quasi_yizi = False
        prev_was_leader = False

        for i in range(n_sd):
            c6 = c6_arr[i]
            dt = dt_arr[i]
            di = cal_idx[dt]
            if c6 != prev_c6:
                prev_c6 = c6
                prev_dt_idx = -999
                cur_streak = 0
                cur_st = False
                cur_evs = st_state_by_c6.get(c6, [])
                ev_ptr = 0
                prev_quasi_yizi = False
                prev_was_leader = False

            while ev_ptr < len(cur_evs) and cur_evs[ev_ptr][0] <= dt:
                cur_st = cur_evs[ev_ptr][1]
                ev_ptr += 1

            if (dt, c6) in zt_st_map:
                is_st_today = True
                cur_st = True
            elif (dt, c6) in zt_nonst_map:
                is_st_today = False
                cur_st = False
            else:
                r1 = r1_arr[i]
                if age_arr[i] > 5 and np.isfinite(r1) and abs(r1) > 6.5:
                    is_st_today = False
                    cur_st = False
                else:
                    is_st_today = cur_st or bool(core_st_arr[i])

            is_20 = c6.startswith(("30", "68"))
            is_30 = c6.startswith(("8", "4", "92"))
            ld_px, zt_px = calc_ld_zt_px(pc_arr[i], is_20, is_30, is_st_today)

            is_zt_today = False
            if not is_st_today and age_arr[i] > 5:
                if (dt, c6) in zt_nonst_map:
                    is_zt_today = True
                elif np.isfinite(zt_px) and cl_arr[i] >= zt_px - 0.005:
                    is_zt_today = True

            if is_zt_today:
                if di == prev_dt_idx + 1 and cur_streak > 0:
                    cur_streak += 1
                else:
                    cur_streak = 1
            else:
                cur_streak = 0

            pure_yz = False
            quasi_yz = False
            if is_zt_today and np.isfinite(zt_px) and zt_px > 0:
                if (op_arr[i] >= zt_px - 0.005) and (lo_arr[i] >= zt_px - 0.005):
                    pure_yz = True
                    quasi_yz = True
                elif bool(core_yizi_arr[i]):
                    pure_yz = True
                    quasi_yz = True
                elif (op_arr[i] >= zt_px * 0.995) and (lo_arr[i] >= zt_px * 0.985):
                    quasi_yz = True
                else:
                    zinfo = zt_nonst_map.get((dt, c6))
                    if zinfo is not None and zinfo[3] == 0 and zinfo[2] and zinfo[2] <= "09:30:05":
                        quasi_yz = True

            prev_was_consec_yizi = (di == prev_dt_idx + 1) and prev_quasi_yizi
            is_yl_today = bool(is_zt_today and cur_streak >= 2 and elig_arr[i] and (not is_st_today) and (quasi_yz or prev_was_consec_yizi))

            # Store row ONLY if needed for holdings OR if it's a yizi leader today OR its previous day was a yizi leader
            keep_this = ((dt, c6) in needed_hold_pairs) or is_yl_today or prev_was_leader
            if keep_this:
                hit_ld = bool((age_arr[i] > 5) and np.isfinite(ld_px) and (lo_arr[i] <= ld_px + 0.005))
                cls_ld = bool((age_arr[i] > 5) and np.isfinite(ld_px) and (cl_arr[i] <= ld_px + 0.005))
                opn_ld = bool((age_arr[i] > 5) and np.isfinite(ld_px) and (op_arr[i] <= ld_px + 0.005))
                yizi_ld = bool((age_arr[i] > 5) and np.isfinite(ld_px) and (hi_arr[i] <= ld_px + 0.005) and (lo_arr[i] <= ld_px + 0.005))
                hit_zt = bool((age_arr[i] > 5) and np.isfinite(zt_px) and (hi_arr[i] >= zt_px - 0.005))
                dd_hi = (cl_arr[i] / hi_arr[i] - 1.0) if hi_arr[i] > 0 else 0.0
                brk_dm = bool(
                    (age_arr[i] > 5) and (not is_zt_today)
                    and (hit_zt or (np.isfinite(pc_arr[i]) and pc_arr[i] > 0 and (hi_arr[i] / pc_arr[i] - 1.0 >= 0.07)))
                    and (dd_hi <= -0.08) and (r1_arr[i] <= -3.0)
                )
                kept_rows[(dt, c6)] = (
                    float(op_arr[i]), float(hi_arr[i]), float(lo_arr[i]), float(cl_arr[i]),
                    float(adj_arr[i]), float(pc_arr[i]), float(r1_arr[i]),
                    float(ld_px), float(zt_px),
                    is_zt_today, pure_yz, quasi_yz,
                    opn_ld, yizi_ld, cls_ld, hit_ld, brk_dm,
                )

            if is_yl_today:
                zinfo = zt_nonst_map.get((dt, c6))
                bc = zinfo[0] if zinfo else int(cur_streak)
                seal_amt = zinfo[1] if zinfo else 0.0
                amt = float(amt_arr[i]) if np.isfinite(amt_arr[i]) else 0.0
                ltoks = set(kpl_stock_day_tokens.get((dt, c6), set()))
                if zinfo and zinfo[6]:
                    ltoks.update(zinfo[6])
                yizi_cands_by_dt[dt].append((
                    int(cur_streak), int(quasi_yz), float(seal_amt), float(amt),
                    int(bc), c6, pure_yz, ltoks,
                ))

            prev_dt_idx = di
            prev_quasi_yizi = quasi_yz
            prev_was_leader = is_yl_today

        del sd
        gc.collect()
        pa.default_memory_pool().release_unused()

    for dt in yizi_cands_by_dt:
        yizi_cands_by_dt[dt].sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)

    print(f"[Step1] Yizi market state built in {time.time()-t0:.1f}s | kept_rows={len(kept_rows):,} | yizi_days={len(yizi_cands_by_dt)} | RSS={rss_mb()} MB", flush=True)
    return {
        "cal": cal, "cal_idx": cal_idx,
        "kept_rows": kept_rows,
        "zt_nonst_map": zt_nonst_map,
        "kpl_day_plates": kpl_day_plates,
        "kpl_stock_appear": kpl_stock_appear,
        "yizi_cands_by_dt": yizi_cands_by_dt,
    }


def resolve_holding_kpl_themes(c6: str, d_prev: str, st_plate_hint: str, ms: dict) -> tuple[set[str], str]:
    """Strictly PIT (<= d_prev) lookup of holding stock's concept themes."""
    cal = ms["cal"]
    cal_idx = ms["cal_idx"]
    di_prev = cal_idx.get(d_prev)
    if di_prev is None:
        return set(), "none"

    appears = ms["kpl_stock_appear"].get(c6, [])
    for win_days, label in [(1, "T-1"), (5, "5d"), (20, "20d"), (60, "60d"), (180, "180d")]:
        lo_dt = cal[max(0, di_prev - win_days + 1)]
        hits = [(dt, pn, toks) for dt, pn, toks in appears if lo_dt <= dt <= d_prev]
        if hits:
            latest_dt = max(h[0] for h in hits)
            toks_out = set()
            for dt, pn, toks in hits:
                if dt == latest_dt or (win_days <= 5):
                    toks_out.update(toks)
            if st_plate_hint and st_plate_hint not in SKIP_PLATES:
                toks_out.update(extract_theme_tokens(st_plate_hint))
            return toks_out, f"KPL_{label}"

    if st_plate_hint and st_plate_hint not in SKIP_PLATES:
        return set(extract_theme_tokens(st_plate_hint)), "POOL_PLATE"
    return set(), "none"


def build_holding_days_dataset(all_tr: pd.DataFrame, ms: dict, end_cutoff: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Expand every trade across [buy_date .. max(exit_date, T+2)] and lock PIT cyz & myz leaders."""
    t0 = time.time()
    cal = ms["cal"]
    cal_idx = ms["cal_idx"]
    kept_rows = ms["kept_rows"]
    yizi_cands_by_dt = ms["yizi_cands_by_dt"]

    df_in = all_tr.copy()
    if end_cutoff:
        df_in = df_in[df_in["buy_date"] <= end_cutoff].copy()

    parity_diffs = []
    rows = []

    def _pick_cyz_and_myz(my_c6: str, ref_dt: str, my_themes: set[str]):
        cands = yizi_cands_by_dt.get(ref_dt, [])
        myz_pick = None
        cyz_pick = None
        cyz_cnt = 0
        cyz_plate = ""
        for item in cands:
            sk, qy, seamt, amt, bc, lc6, pure_yz, ltoks = item
            if lc6 == my_c6:
                continue
            if myz_pick is None:
                myz_pick = item
            if my_themes and (my_themes & ltoks):
                cyz_cnt += 1
                if cyz_pick is None:
                    cyz_pick = item
                    cyz_plate = "|".join(sorted(my_themes & ltoks)[:3])
        return cyz_pick, myz_pick, cyz_cnt, cyz_plate

    def _eval_leader_on_day(pick, ref_d1: str, obs_d: str, plate_lbl: str = "") -> dict:
        if pick is None:
            return {
                "exists": False, "c6": "", "name": "", "plate": "",
                "streak_d1": 0, "bc_d1": 0, "seal_amt_d1": 0.0, "seal_ratio_d1": 0.0, "amt_d1": 0.0,
                "is_pure_yizi_d1": False, "is_quasi_yizi_d1": False, "first_seal_d1": "", "obc_d1": -1,
                "opn_pct_d": np.nan, "ret_1d_d": np.nan, "cl_vs_opn_d": np.nan,
                "zt_px_d": np.nan, "ld_px_d": np.nan, "pc_d": np.nan,
                "is_yizi_cont_open_d": False, "is_zt_d": False, "is_yizi_d": False,
                "cracked_yizi_intraday_d": False, "cracked_yizi_close_d": False, "cracked_yizi_deep_d": False,
                "is_ld_opn_d": False, "cls_ld_d": False, "hit_ld_d": False, "is_broken_damian_d": False,
                "state_0925": "NO_LEADER", "state_eod": "NO_LEADER",
            }
        sk, qy, seamt, amt, bc, lc6, pure1, _ = pick
        z1 = ms["zt_nonst_map"].get((ref_d1, lc6))
        lname = z1[5] if z1 else ""
        fst1 = z1[2] if z1 else ""
        obc1 = z1[3] if z1 else -1
        quasi1 = bool(qy)
        s_ratio1 = (seamt / max(1e6, amt * 1e8)) if (seamt > 0 and amt > 0) else 0.0

        kt = kept_rows.get((obs_d, lc6))
        if kt is None:
            return {
                "exists": True, "c6": lc6, "name": lname, "plate": plate_lbl,
                "streak_d1": int(sk), "bc_d1": int(bc), "seal_amt_d1": float(seamt), "seal_ratio_d1": float(s_ratio1), "amt_d1": float(amt),
                "is_pure_yizi_d1": pure1, "is_quasi_yizi_d1": quasi1, "first_seal_d1": fst1, "obc_d1": int(obc1),
                "opn_pct_d": np.nan, "ret_1d_d": np.nan, "cl_vs_opn_d": np.nan,
                "zt_px_d": np.nan, "ld_px_d": np.nan, "pc_d": np.nan,
                "is_yizi_cont_open_d": False, "is_zt_d": False, "is_yizi_d": False,
                "cracked_yizi_intraday_d": False, "cracked_yizi_close_d": False, "cracked_yizi_deep_d": False,
                "is_ld_opn_d": False, "cls_ld_d": False, "hit_ld_d": False, "is_broken_damian_d": False,
                "state_0925": "HALTED_OR_MISSING", "state_eod": "HALTED_OR_MISSING",
            }

        l_op, l_hi, l_lo, l_cl, l_adj, l_pc, l_r1, l_ld, l_zt, is_zt_d, is_yizi_d, _, is_ld_opn_d, _, cls_ld_d, hit_ld_d, brk_dm_d = kt
        opct = (l_op / l_pc - 1.0) * 100.0 if (np.isfinite(l_pc) and l_pc > 0) else np.nan
        cl_op = (l_cl / l_op - 1.0) * 100.0 if l_op > 0 else np.nan
        is_yizi_cont_open = np.isfinite(l_zt) and (l_op >= l_zt - 0.005)
        cracked_intra = bool(is_yizi_cont_open and np.isfinite(l_zt) and (l_lo < l_zt - 0.005))
        cracked_close = bool(is_yizi_cont_open and (not is_zt_d))
        cracked_deep = bool(cracked_close and ((np.isfinite(l_r1) and l_r1 <= 3.0) or (np.isfinite(l_pc) and l_lo <= l_pc)))

        if is_yizi_cont_open:
            st_925 = "A_YIZI_OPEN"
        elif np.isfinite(opct) and opct > 0.0:
            st_925 = "B_HIGH_OPEN"
        else:
            st_925 = "C_LOW_NUKE_OPEN"

        if is_yizi_cont_open:
            if not cracked_intra and is_zt_d:
                st_eod = "A_YIZI_HELD_ALLDAY"
            elif is_zt_d:
                st_eod = "D_YIZI_CRACK_RESEAL"
            else:
                st_eod = "D_YIZI_CRACK_BROKEN"
        else:
            st_eod = st_925

        return {
            "exists": True, "c6": lc6, "name": lname, "plate": plate_lbl,
            "streak_d1": int(sk), "bc_d1": int(bc), "seal_amt_d1": float(seamt), "seal_ratio_d1": float(s_ratio1), "amt_d1": float(amt),
            "is_pure_yizi_d1": pure1, "is_quasi_yizi_d1": quasi1, "first_seal_d1": fst1, "obc_d1": int(obc1),
            "opn_pct_d": opct, "ret_1d_d": l_r1, "cl_vs_opn_d": cl_op,
            "zt_px_d": l_zt, "ld_px_d": l_ld, "pc_d": l_pc,
            "is_yizi_cont_open_d": is_yizi_cont_open, "is_zt_d": is_zt_d, "is_yizi_d": is_yizi_d,
            "cracked_yizi_intraday_d": cracked_intra, "cracked_yizi_close_d": cracked_close, "cracked_yizi_deep_d": cracked_deep,
            "is_ld_opn_d": is_ld_opn_d, "cls_ld_d": cls_ld_d,
            "hit_ld_d": hit_ld_d, "is_broken_damian_d": brk_dm_d,
            "state_0925": st_925, "state_eod": st_eod,
        }

    for r in df_in.itertuples(index=False):
        c6 = r.code
        bd = r.buy_date
        ed = r.exit_date
        bi = cal_idx.get(bd)
        ei = cal_idx.get(ed)
        if bi is None or bi < 2:
            continue

        max_ti_target = max(ei if ei is not None else bi + 2, bi + 2)
        max_ti_target = min(max_ti_target, len(cal) - 1)
        if end_cutoff:
            cut_i = cal_idx.get(end_cutoff)
            if cut_i is not None:
                max_ti_target = min(max_ti_target, cut_i)

        kb = kept_rows.get((bd, c6))
        if kb is None:
            continue
        adj_b = kb[4]
        buy_px_adj = float(r.buy_price) if bool(r.is_20cm_px_adj) else float(r.buy_price) * adj_b

        if (not end_cutoff or ed <= end_cutoff) and ei is not None and pd.notna(r.exit_price):
            ke = kept_rows.get((ed, c6))
            if ke is not None:
                adj_e = ke[4]
                exit_px_adj = float(r.exit_price) if bool(r.is_20cm_px_adj) else float(r.exit_price) * adj_e
                if buy_px_adj > 0:
                    gr = exit_px_adj / buy_px_adj - 1.0
                    n030_c = (1.0 + gr) * 0.997 - 1.0
                    parity_diffs.append(abs(n030_c - float(r.net_ret_030)))

        st_plate_hint = str(r.plate).strip() if pd.notna(r.plate) else ""

        d_tm1 = cal[bi - 1]
        my_themes_tm1, _ = resolve_holding_kpl_themes(c6, d_tm1, st_plate_hint, ms)
        cyz_prev_pick, myz_prev_pick, _, cyz_prev_plate = _pick_cyz_and_myz(c6, d_tm1, my_themes_tm1)
        cyz_prev_on_t0 = _eval_leader_on_day(cyz_prev_pick, d_tm1, bd, cyz_prev_plate)
        myz_prev_on_t0 = _eval_leader_on_day(myz_prev_pick, d_tm1, bd, "MKT")

        for ti in range(bi, max_ti_target + 1):
            d = cal[ti]
            d1 = cal[ti - 1]
            hold_offset = ti - bi
            km = kept_rows.get((d, c6))
            if km is None:
                continue

            my_opn, my_hi, my_lo, my_cl, my_adj, my_pc, my_ret_1d, my_ld, my_zt, my_is_zt, my_is_yizi_zt, _, my_is_dt_opn, my_is_dt_yizi, my_is_dt_cls, _, _ = km
            my_opn_pct = (my_opn / my_pc - 1.0) * 100.0 if (np.isfinite(my_pc) and my_pc > 0) else np.nan
            my_ret_open_030 = ((my_opn * my_adj / buy_px_adj) * 0.997 - 1.0) if buy_px_adj > 0 else np.nan
            my_ret_cls_030 = ((my_cl * my_adj / buy_px_adj) * 0.997 - 1.0) if buy_px_adj > 0 else np.nan

            my_themes, theme_src = resolve_holding_kpl_themes(c6, d1, st_plate_hint, ms)
            cyz_pick, myz_pick, cyz_cnt, cyz_plate = _pick_cyz_and_myz(c6, d1, my_themes)
            s_cyz = _eval_leader_on_day(cyz_pick, d1, d, cyz_plate)
            s_myz = _eval_leader_on_day(myz_pick, d1, d, "MKT")

            row = {
                "trade_uid": r.trade_uid,
                "strategy": r.strategy,
                "is_pass_official": int(r.is_pass_official),
                "is_v20_slot1": int(r.is_v20_slot1),
                "pool_layer": str(r.pool_layer),
                "buy_date": bd,
                "exit_date": ed,
                "c6": c6,
                "name": str(r.name),
                "buy_hhmm": int(r.buy_hhmm),
                "exit_hhmm": int(r.exit_hhmm),
                "exit_reason": str(r.exit_reason or ""),
                "buy_price": float(r.buy_price),
                "exit_price": float(r.exit_price) if pd.notna(r.exit_price) else np.nan,
                "buy_px_adj": buy_px_adj,
                "is_20cm_px_adj": bool(r.is_20cm_px_adj),
                "net_ret_030": float(r.net_ret_030),
                "net_ret_050": float(r.net_ret_050),
                "net_ret_080": float(r.net_ret_080),
                "net_ret_native": float(r.net_ret_native),
                "v20_score": float(r.v20_score),
                "hold_d": d,
                "d_minus_1": d1,
                "hold_offset": hold_offset,
                "is_buy_day": d == bd,
                "is_exit_day": d == ed,
                "in_orig_window": d <= ed,
                "my_open": my_opn, "my_high": my_hi, "my_low": my_lo, "my_close": my_cl,
                "my_adj": my_adj, "my_pc": my_pc, "my_ld_px": my_ld, "my_zt_px": my_zt,
                "my_open_pct": my_opn_pct, "my_ret_1d": my_ret_1d,
                "my_is_zt": my_is_zt, "my_is_yizi_zt": my_is_yizi_zt,
                "my_is_dt_opn": my_is_dt_opn, "my_is_dt_yizi": my_is_dt_yizi, "my_is_dt_cls": my_is_dt_cls,
                "my_ret_open_030": my_ret_open_030,
                "my_ret_cls_030": my_ret_cls_030,
                "theme_src": theme_src,
                "cyz_cnt_d1": cyz_cnt,
                "t0_cyz_prev_exists": bool(cyz_prev_on_t0["exists"]),
                "t0_cyz_prev_c6": cyz_prev_on_t0["c6"],
                "t0_cyz_prev_streak": cyz_prev_on_t0["streak_d1"],
                "t0_cyz_prev_ret_t0": cyz_prev_on_t0["ret_1d_d"],
                "t0_cyz_prev_broken_t0": bool(cyz_prev_on_t0["exists"] and (not cyz_prev_on_t0["is_zt_d"])),
                "t0_cyz_prev_dead_t0": bool(cyz_prev_on_t0["exists"] and (not cyz_prev_on_t0["is_zt_d"]) and ((pd.notna(cyz_prev_on_t0["ret_1d_d"]) and cyz_prev_on_t0["ret_1d_d"] <= -3.0) or cyz_prev_on_t0["is_broken_damian_d"] or cyz_prev_on_t0["cls_ld_d"])),
                "t0_myz_prev_exists": bool(myz_prev_on_t0["exists"]),
                "t0_myz_prev_c6": myz_prev_on_t0["c6"],
                "t0_myz_prev_streak": myz_prev_on_t0["streak_d1"],
                "t0_myz_prev_ret_t0": myz_prev_on_t0["ret_1d_d"],
                "t0_myz_prev_broken_t0": bool(myz_prev_on_t0["exists"] and (not myz_prev_on_t0["is_zt_d"])),
                "t0_myz_prev_dead_t0": bool(myz_prev_on_t0["exists"] and (not myz_prev_on_t0["is_zt_d"]) and ((pd.notna(myz_prev_on_t0["ret_1d_d"]) and myz_prev_on_t0["ret_1d_d"] <= -3.0) or myz_prev_on_t0["is_broken_damian_d"] or myz_prev_on_t0["cls_ld_d"])),
            }
            for pfx, sdct in [("cyz", s_cyz), ("myz", s_myz)]:
                for k, v in sdct.items():
                    row[f"{pfx}_{k}"] = v
            rows.append(row)

    out_df = pd.DataFrame(rows)
    parity_info = {
        "n_checked": len(parity_diffs),
        "max_abs_diff_net030": float(max(parity_diffs)) if parity_diffs else 0.0,
        "p99_abs_diff_net030": float(np.percentile(parity_diffs, 99)) if parity_diffs else 0.0,
    }
    print(f"[Step1] Built {len(out_df):,} holding-day rows in {time.time()-t0:.1f}s | parity max_diff={parity_info['max_abs_diff_net030']:.6f}", flush=True)
    return out_df, parity_info


def compute_q8_audit(df: pd.DataFrame, ms: dict, parity_info: dict) -> dict:
    """Q8 coverage, leader streak/state breakdown, and liquidity audit."""
    out = {"parity_net030": parity_info}
    yizi_days = ms["yizi_cands_by_dt"]
    all_cands_flat = [item for dt, lst in yizi_days.items() if "2021-01-04" <= dt <= "2026-11-16" for item in lst]
    out["market_yizi_pool_stats"] = {
        "days_with_any_yizi_leader": int(sum(1 for dt in yizi_days if "2021-01-04" <= dt <= "2026-11-16")),
        "total_yizi_leader_stock_days": int(len(all_cands_flat)),
        "streak_ge3_stock_days": int(sum(1 for x in all_cands_flat if x[0] >= 3)),
        "streak_ge5_stock_days": int(sum(1 for x in all_cands_flat if x[0] >= 5)),
    }

    for label, sub in [
        ("official_1195_all7", df[df["is_pass_official"] == 1]),
        ("official_1158_6strat", df[(df["is_pass_official"] == 1) & (df["strategy"] != "4to5")]),
        ("buyable_all", df),
    ]:
        tp1 = sub[sub["hold_offset"] == 1]
        t0 = sub[sub["hold_offset"] == 0]
        by_st = {}
        for st, g in tp1.groupby("strategy"):
            by_st[st] = {
                "n_trades": int(len(g)),
                "cyz_cov_pct": round(float(g["cyz_exists"].mean() * 100.0), 1),
                "cyz_ge3_pct": round(float((g["cyz_streak_d1"] >= 3).mean() * 100.0), 1),
                "myz_cov_pct": round(float(g["myz_exists"].mean() * 100.0), 1),
                "cyz_state_0925": g["cyz_state_0925"].value_counts().to_dict(),
                "myz_state_0925": g["myz_state_0925"].value_counts().to_dict(),
                "cyz_state_eod": g["cyz_state_eod"].value_counts().to_dict(),
                "myz_state_eod": g["myz_state_eod"].value_counts().to_dict(),
            }
        out[label] = {
            "n_trades_t0": int(t0["trade_uid"].nunique()),
            "n_trades_tp1": int(tp1["trade_uid"].nunique()),
            "n_rows": int(len(sub)),
            "tp1_cyz_cov_pct": round(float(tp1["cyz_exists"].mean() * 100.0), 2) if len(tp1) else 0.0,
            "tp1_myz_cov_pct": round(float(tp1["myz_exists"].mean() * 100.0), 2) if len(tp1) else 0.0,
            "tp1_t0_cyz_dead_cnt": int(tp1["t0_cyz_prev_dead_t0"].sum()),
            "tp1_t0_myz_dead_cnt": int(tp1["t0_myz_prev_dead_t0"].sum()),
            "my_dt_yizi_days": int(sub["my_is_dt_yizi"].sum()),
            "my_dt_opn_days": int(sub["my_is_dt_opn"].sum()),
            "my_dt_cls_days": int(sub["my_is_dt_cls"].sum()),
            "by_strategy_tp1": by_st,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-cutoff", default="", help="Optional YYYY-MM-DD physical truncation cutoff")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    cutoff = args.end_cutoff.strip() or None

    all_tr = load_all_7strat_trades()
    ms = build_pit_yizi_market_state(all_tr, end_cutoff=cutoff)
    hold_df, parity_info = build_holding_days_dataset(all_tr, ms, end_cutoff=cutoff)

    if cutoff:
        p_out = f"{OUT_DIR}/_trunc_holding_days_{cutoff.replace('-', '')}.parquet"
        hold_df.to_parquet(p_out, index=False)
        full_df = pd.read_parquet(f"{OUT_DIR}/rd053_holding_days_pit.parquet")
        f_sub = full_df[(full_df["buy_date"] <= cutoff) & (full_df["hold_d"] <= cutoff)].sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
        t_sub = hold_df.sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
        assert len(f_sub) == len(t_sub), f"Row mismatch: {len(f_sub)} vs {len(t_sub)}"
        num_cols = [c for c in f_sub.columns if pd.api.types.is_numeric_dtype(f_sub[c])]
        max_diff = 0.0
        bad_cols = []
        for c in num_cols:
            a = f_sub[c].fillna(-999999.0).to_numpy(float)
            b = t_sub[c].fillna(-999999.0).to_numpy(float)
            d = float(np.max(np.abs(a - b)))
            if d > max_diff:
                max_diff = d
            if d > 1e-9:
                bad_cols.append((c, d))
        str_cols = ["cyz_c6", "myz_c6", "cyz_state_0925", "myz_state_0925", "cyz_state_eod", "myz_state_eod"]
        str_diffs = {c: int((f_sub[c].fillna("") != t_sub[c].fillna("")).sum()) for c in str_cols}
        proof = {
            "cutoff": cutoff,
            "n_rows_compared": int(len(f_sub)),
            "max_abs_diff_numeric": max_diff,
            "bad_numeric_cols": bad_cols,
            "str_diff_counts": str_diffs,
            "peak_rss_mb": rss_mb(),
            "zero_leakage_pass": (max_diff == 0.0) and all(v == 0 for v in str_diffs.values()),
        }
        with open(f"{OUT_DIR}/rd053_step1_truncation_proof.json", "w", encoding="utf-8") as f:
            json.dump(proof, f, ensure_ascii=False, indent=2)
        print("[Step1 Truncation Proof]:", json.dumps(proof, ensure_ascii=False))
        return

    hold_df.to_parquet(f"{OUT_DIR}/rd053_holding_days_pit.parquet", index=False)
    q8 = compute_q8_audit(hold_df, ms, parity_info)
    q8["peak_rss_mb"] = rss_mb()
    with open(f"{OUT_DIR}/rd053_q8_audit.json", "w", encoding="utf-8") as f:
        json.dump(q8, f, ensure_ascii=False, indent=2)
    print(f"[DONE Step1 Low-RSS] rows={len(hold_df):,} | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

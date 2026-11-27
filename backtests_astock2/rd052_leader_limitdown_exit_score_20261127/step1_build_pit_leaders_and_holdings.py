#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052 Step 1: Q8 Data Foundation & Strictly PIT Four-Leader Mapper (Low-RSS Streaming Edition < 1.5 GB).

Constructs a strictly causal (<= d-1) daily holding-path dataset across:
  - Official Passing Pool: 1,158 trades across all 6 strategies (2021-01-20 .. 2026-11-13)
  - Full Buyable Pool:     3,927 trades (for broad-sample robustness validation)

Memory discipline:
  - Streams `stock_day_core_features_pit.parquet` row-group by row-group (`pyarrow.parquet.ParquetFile`),
    converting `c6` & `dt` to compact uint16 indices and packing `(ci << 12) | di` into a sorted `uint32`
    lookup array (`np.searchsorted`, ~28 MB instead of a 3.5 GB Python tuple dict). Peak RSS < 1.5 GB.
  - Zero yfinance (D12).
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
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"

CORE_PQ = f"{WAVE1}/stock_day_core_features_pit.parquet"
POOLS_PQ = f"{WAVE1}/pools_6strat_master_newfactors_pit.parquet"
ZT_DB = f"{SIM}/data/zt_micro_tape_5y_pit.db"
KPL_JSONL = f"{SIM}/data/kpl_plates_2018_2026_merged.jsonl"
CSRC_CSV = f"{SIM}/data/csrc_industry_pit_clean.csv"
RD038_CACHE = f"{RD038}/_cache/rd038_master_cache.pkl"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def extract_theme_tokens(raw_plate: str) -> list[str]:
    """Normalize KPL plate or tag string into clean atomic concept themes."""
    if not raw_plate:
        return []
    s = str(raw_plate).strip()
    if s in ("其他", "ST板块", "无", ""):
        return []
    tokens = []
    for part in re.split(r"[,，+/、]", s):
        part = part.strip()
        if not part or part in ("其他", "ST板块", "无"):
            continue
        m = re.match(r"^([^()（）]+)[(（]([^()（）]+)[)）]$", part)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            if a and a not in ("其他", "ST板块"):
                tokens.append(a)
            if b and b not in ("其他", "ST板块"):
                tokens.append(b)
        else:
            cleaned = re.sub(r"[()（）]", " ", part).strip()
            for sub in cleaned.split():
                if sub and sub not in ("其他", "ST板块", "无"):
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


def load_pools_and_returns() -> tuple[pd.DataFrame, dict]:
    """Load pools_6strat_master_newfactors_pit + exact net_ret_030/050/080 from RD038 cache."""
    cols = [
        "strategy", "buy_date", "entry_date", "exit_date", "sig_date", "code", "name",
        "base_score", "v20_score", "orig_score", "is_pass_official", "orig_pass",
        "net_ret", "ret", "buy_hhmm", "exit_hhmm", "buy_price", "exit_price",
        "sim_ok", "open_pct", "hold_bars", "exit_reason", "plate",
        "is_s_tier", "is_v20_slot1", "pool_layer", "year", "era_tag", "is_oos_split",
        "sd_csrc_ind_id",
    ]
    p6 = pd.read_parquet(POOLS_PQ, columns=cols)
    p6["code"] = p6["code"].astype(str).str.zfill(6)
    p6["buy_date"] = p6["buy_date"].astype(str).str[:10]
    p6["exit_date"] = p6["exit_date"].astype(str).str[:10]
    p6["sig_date"] = p6["sig_date"].astype(str).str[:10]
    p6["buy_hhmm"] = pd.to_numeric(p6["buy_hhmm"], errors="coerce").fillna(925).astype(int)
    p6["exit_hhmm"] = pd.to_numeric(p6["exit_hhmm"], errors="coerce").fillna(1500).astype(int)

    buyable = p6[(p6["pool_layer"] != "untrig") & (p6["sim_ok"] == 1) & (p6["exit_date"] > p6["buy_date"])].copy()
    buyable = buyable.sort_values(["buy_date", "strategy", "code"], kind="mergesort").reset_index(drop=True)
    buyable["trade_uid"] = [f"{r.strategy}|{r.buy_date}|{r.code}" for r in buyable.itertuples(index=False)]

    with open(RD038_CACHE, "rb") as f:
        cache = pickle.load(f)
    ext_lu = {}
    for st, df in cache["pools_ext"].items():
        for r in df.itertuples(index=False):
            ext_lu[(st, str(r.buy_date)[:10], str(r.code).zfill(6))] = (
                float(r.net_ret_030), float(r.net_ret_050), float(r.net_ret_080), float(r.net_ret_native)
            )
    n030, n050, n080, nnat = [], [], [], []
    for r in buyable.itertuples(index=False):
        v = ext_lu.get((r.strategy, r.buy_date, r.code))
        if v is not None:
            n030.append(v[0])
            n050.append(v[1])
            n080.append(v[2])
            nnat.append(v[3])
        else:
            fee_nat = 0.0030 if r.strategy == "20cm" else 0.0020
            gr = (1.0 + float(r.net_ret)) / (1.0 - fee_nat) - 1.0
            n030.append((1.0 + gr) * (1.0 - 0.0030) - 1.0)
            n050.append((1.0 + gr) * (1.0 - 0.0050) - 1.0)
            n080.append((1.0 + gr) * (1.0 - 0.0080) - 1.0)
            nnat.append(float(r.net_ret))
    buyable["net_ret_030"] = n030
    buyable["net_ret_050"] = n050
    buyable["net_ret_080"] = n080
    buyable["net_ret_native"] = nnat
    return buyable, cache


def build_pit_market_state(end_cutoff: str | None = None):
    """Stream stock_day row-group by row-group into compact uint32-indexed numpy arrays (<1.2 GB RSS)."""
    t0 = time.time()
    print("[Step1] Streaming stock_day_core_features_pit row-groups ...", flush=True)
    pf = pq.ParquetFile(CORE_PQ)
    sd_cols = [
        "dt", "c6", "open", "high", "low", "close", "adj_factor", "prev_close_raw",
        "ret_1d", "is_yizi_zt", "amount_yi", "list_age",
    ]

    # Collect compact column chunks per row group (keeping dt/c6 as categorical codes -> zero 7M string bloat)
    all_dts = set()
    all_c6s = set()
    rg_Meta = []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["dt", "c6"])
        dt_s = tbl.column("dt").to_pandas().astype(str).str[:10]
        if end_cutoff:
            m = (dt_s >= "2020-12-01") & (dt_s <= end_cutoff)
        else:
            m = dt_s >= "2020-12-01"
        if m.any():
            c6_s = tbl.column("c6").to_pandas().astype(str).str.zfill(6)
            all_dts.update(dt_s[m].unique())
            all_c6s.update(c6_s[m].unique())
            rg_Meta.append((rg, m.to_numpy(bool)))
        del tbl, dt_s
    pa.default_memory_pool().release_unused()

    cal = sorted(all_dts)
    cal_idx = {d: i for i, d in enumerate(cal)}
    c6_vocab = sorted(all_c6s)
    c6_to_id = {c: i for i, c in enumerate(c6_vocab)}
    n_tot = sum(int(m.sum()) for _, m in rg_Meta)
    print(f"  Total rows={n_tot:,}, dates={len(cal)}, stocks={len(c6_vocab)}, RSS={rss_mb()} MB", flush=True)

    # Pre-allocate compact typed numpy arrays
    keys_u32 = np.empty(n_tot, dtype=np.uint32)
    di_arr = np.empty(n_tot, dtype=np.uint16)
    ci_arr = np.empty(n_tot, dtype=np.uint16)
    op_arr = np.empty(n_tot, dtype=np.float32)
    hi_arr = np.empty(n_tot, dtype=np.float32)
    lo_arr = np.empty(n_tot, dtype=np.float32)
    cl_arr = np.empty(n_tot, dtype=np.float32)
    adj_arr = np.empty(n_tot, dtype=np.float32)
    pc_arr = np.empty(n_tot, dtype=np.float32)
    r1_arr = np.empty(n_tot, dtype=np.float32)
    amt_arr = np.empty(n_tot, dtype=np.float32)
    age_arr = np.empty(n_tot, dtype=np.int32)
    yzt_arr = np.empty(n_tot, dtype=np.int8)

    pos = 0
    for rg, mask in rg_Meta:
        tbl = pf.read_row_group(rg, columns=sd_cols)
        cnt = int(mask.sum())
        dt_sub = tbl.column("dt").to_pandas().astype(str).str[:10].iloc[mask]
        c6_sub = tbl.column("c6").to_pandas().astype(str).str.zfill(6).iloc[mask]
        dis = dt_sub.map(cal_idx).to_numpy(np.uint16)
        cis = c6_sub.map(c6_to_id).to_numpy(np.uint16)
        di_arr[pos : pos + cnt] = dis
        ci_arr[pos : pos + cnt] = cis
        keys_u32[pos : pos + cnt] = (cis.astype(np.uint32) << 12) | dis.astype(np.uint32)
        op_arr[pos : pos + cnt] = tbl.column("open").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        hi_arr[pos : pos + cnt] = tbl.column("high").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        lo_arr[pos : pos + cnt] = tbl.column("low").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        cl_arr[pos : pos + cnt] = tbl.column("close").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        adj_arr[pos : pos + cnt] = tbl.column("adj_factor").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        pc_arr[pos : pos + cnt] = tbl.column("prev_close_raw").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        r1_arr[pos : pos + cnt] = tbl.column("ret_1d").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        amt_arr[pos : pos + cnt] = tbl.column("amount_yi").to_numpy(zero_copy_only=False)[mask].astype(np.float32)
        age_arr[pos : pos + cnt] = tbl.column("list_age").to_numpy(zero_copy_only=False)[mask].astype(np.int32)
        yzt_arr[pos : pos + cnt] = tbl.column("is_yizi_zt").to_numpy(zero_copy_only=False)[mask].astype(np.int8)
        pos += cnt
        del tbl, dt_sub, c6_sub
    pa.default_memory_pool().release_unused()

    # Sort by uint32 key (ci << 12 | di) -> sorted by stock then trading date
    order = np.argsort(keys_u32, kind="mergesort")
    keys_u32 = keys_u32[order]
    di_arr = di_arr[order]
    ci_arr = ci_arr[order]
    op_arr = op_arr[order]
    hi_arr = hi_arr[order]
    lo_arr = lo_arr[order]
    cl_arr = cl_arr[order]
    adj_arr = adj_arr[order]
    pc_arr = pc_arr[order]
    r1_arr = r1_arr[order]
    amt_arr = amt_arr[order]
    age_arr = age_arr[order]
    yzt_arr = yzt_arr[order]
    del order
    gc.collect()
    print(f"  Arrays loaded & sorted, RSS={rss_mb()} MB", flush=True)

    # Load strictly PIT zt_micro_tape & KPL plates
    print("[Step1] Loading strictly PIT zt_micro_tape & KPL plates ...", flush=True)
    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    q = "SELECT trade_date, sec_code, sec_name, board_count, seal_amount, plate_name FROM zt_micro_tape"
    if end_cutoff:
        q += f" WHERE trade_date <= '{end_cutoff}'"
    zt_df = pd.read_sql(q, conn)
    conn.close()
    zt_df["dt"] = zt_df["trade_date"].astype(str).str[:10]
    zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["zt_is_st"] = zt_df["sec_name"].astype(str).str.upper().str.contains("ST", na=False) | (zt_df["plate_name"] == "ST板块")

    kpl_day_plates = {}
    kpl_stock_appear = defaultdict(list)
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
                    if pname not in ("ST板块", "其他", ""):
                        st_toks = set(p_tokens)
                        if len(s) > 2:
                            st_toks.update(extract_theme_tokens(s[2]))
                        if len(s) > 3:
                            st_toks.update(extract_theme_tokens(s[3]))
                        if st_toks:
                            kpl_stock_appear[c6].append((dt, pname, st_toks))
                if pname not in ("ST板块", "其他", "") and non_st_codes:
                    day_entries.append({"plate": pname, "tokens": p_tokens, "codes": non_st_codes})
            kpl_day_plates[dt] = day_entries

    zt_nonst_map = {}
    zt_st_map = {}
    for r in zt_df.itertuples(index=False):
        if r.zt_is_st:
            zt_st_map[(r.dt, r.c6)] = True
            kpl_st_events[r.c6].append((r.dt, True))
        else:
            zt_nonst_map[(r.dt, r.c6)] = (
                int(r.board_count) if pd.notna(r.board_count) else 1,
                float(r.seal_amount) if pd.notna(r.seal_amount) else 0.0,
                str(r.plate_name or ""), str(r.sec_name or ""),
            )
            kpl_st_events[r.c6].append((r.dt, False))
    del zt_df

    # Convert zt_nonst_map & zt_st_map to fast uint32 key sets for the inner loop
    zt_nonst_keys = {(c6_to_id[c] << 12) | cal_idx[d] for (d, c) in zt_nonst_map if c in c6_to_id and d in cal_idx}
    zt_st_keys = {(c6_to_id[c] << 12) | cal_idx[d] for (d, c) in zt_st_map if c in c6_to_id and d in cal_idx}

    st_state_by_ci = {}
    for c6, evs in kpl_st_events.items():
        if c6 in c6_to_id:
            evs_di = sorted({(cal_idx[d], flag) for d, flag in evs if d in cal_idx})
            st_state_by_ci[c6_to_id[c6]] = evs_di

    print("[Step1] Computing causal ever_opened, PIT ST, ZT streak, and LD/ZT prices ...", flush=True)
    is_st_pit_arr = np.zeros(n_tot, dtype=bool)
    is_zt_pit_arr = np.zeros(n_tot, dtype=bool)
    eo_arr = np.zeros(n_tot, dtype=bool)
    streak_pit_arr = np.zeros(n_tot, dtype=np.int16)
    ld_px_arr = np.full(n_tot, np.nan, dtype=np.float64)
    zt_px_arr = np.full(n_tot, np.nan, dtype=np.float64)

    # Precompute prefix 20cm/30cm flags per ci
    is_20_by_ci = np.array([c.startswith(("30", "68")) for c in c6_vocab], dtype=bool)
    is_30_by_ci = np.array([c.startswith(("8", "4", "92")) for c in c6_vocab], dtype=bool)

    prev_ci = -1
    prev_di = -999
    cur_streak = 0
    cur_st = False
    ever_open_flag = False
    ev_ptr = 0
    cur_evs = []

    for i in range(n_tot):
        ci = int(ci_arr[i])
        di = int(di_arr[i])
        k32 = int(keys_u32[i])
        if ci != prev_ci:
            prev_ci = ci
            prev_di = -999
            cur_streak = 0
            cur_st = False
            ever_open_flag = False
            cur_evs = st_state_by_ci.get(ci, [])
            ev_ptr = 0

        if (hi_arr[i] > lo_arr[i] + 1e-4) or (yzt_arr[i] == 0) or (age_arr[i] > 15):
            ever_open_flag = True
        eo_arr[i] = ever_open_flag and (age_arr[i] > 5)

        while ev_ptr < len(cur_evs) and cur_evs[ev_ptr][0] <= di:
            cur_st = cur_evs[ev_ptr][1]
            ev_ptr += 1

        if k32 in zt_st_keys:
            is_st_today = True
            cur_st = True
        elif k32 in zt_nonst_keys:
            is_st_today = False
            cur_st = False
        else:
            r1 = float(r1_arr[i])
            if age_arr[i] > 5 and np.isfinite(r1) and abs(r1) > 6.5:
                is_st_today = False
                cur_st = False
            else:
                is_st_today = cur_st

        is_st_pit_arr[i] = is_st_today
        ld_px, zt_px = calc_ld_zt_px(float(pc_arr[i]), bool(is_20_by_ci[ci]), bool(is_30_by_ci[ci]), is_st_today)
        ld_px_arr[i] = ld_px
        zt_px_arr[i] = zt_px

        is_zt_today = False
        if not is_st_today and age_arr[i] > 5:
            if k32 in zt_nonst_keys:
                is_zt_today = True
            elif np.isfinite(zt_px) and float(cl_arr[i]) >= zt_px - 0.005:
                is_zt_today = True
        is_zt_pit_arr[i] = is_zt_today

        if is_zt_today:
            cur_streak = (cur_streak + 1) if (di == prev_di + 1 and cur_streak > 0) else 1
        else:
            cur_streak = 0
        streak_pit_arr[i] = cur_streak
        prev_di = di

    del yzt_arr
    hit_ld_arr = (age_arr > 5) & np.isfinite(ld_px_arr) & (lo_arr <= ld_px_arr + 0.005)
    cls_ld_arr = (age_arr > 5) & np.isfinite(ld_px_arr) & (cl_arr <= ld_px_arr + 0.005)
    opn_ld_arr = (age_arr > 5) & np.isfinite(ld_px_arr) & (op_arr <= ld_px_arr + 0.005)
    yizi_ld_arr = (age_arr > 5) & np.isfinite(ld_px_arr) & (hi_arr <= ld_px_arr + 0.005) & (lo_arr <= ld_px_arr + 0.005)
    hit_zt_arr = (age_arr > 5) & np.isfinite(zt_px_arr) & (hi_arr >= zt_px_arr - 0.005)
    dd_from_hi = np.where(hi_arr > 0, cl_arr / hi_arr - 1.0, 0.0)
    broken_damian_arr = (
        (age_arr > 5) & (~is_zt_pit_arr)
        & (hit_zt_arr | (np.isfinite(pc_arr) & (pc_arr > 0) & (hi_arr / pc_arr - 1.0 >= 0.07)))
        & (dd_from_hi <= -0.08)
        & (r1_arr <= -3.0)
    )
    broken_zt_only_arr = (age_arr > 5) & hit_zt_arr & (~is_zt_pit_arr)

    # Index ONLY active non-ST opened ZT rows by dt (~86k rows)
    zt_by_dt = defaultdict(list)
    zt_indices = np.flatnonzero(is_zt_pit_arr & eo_arr & (~is_st_pit_arr))
    for idx in zt_indices:
        zt_by_dt[cal[int(di_arr[idx])]].append(int(idx))

    print("[Step1] Loading PIT CSRC industry map ...", flush=True)
    csrc_df = pd.read_csv(CSRC_CSV)
    csrc_df["c6"] = csrc_df["sec_code"].astype(str).str.zfill(6)
    csrc_df["start_date"] = csrc_df["start_date"].astype(str).str[:10]
    csrc_df["end_date"] = csrc_df["end_date"].astype(str).str[:10]
    csrc_intervals = defaultdict(list)
    for r in csrc_df.itertuples(index=False):
        csrc_intervals[r.c6].append((r.start_date, r.end_date, str(r.industry)))

    def get_csrc_ind(c6: str, dt: str) -> str:
        for s_dt, e_dt, ind in csrc_intervals.get(c6, ()):
            if s_dt <= dt <= e_dt:
                return ind
        return ""

    ind_zt_by_dt = defaultdict(lambda: defaultdict(list))
    for dt, idxs in zt_by_dt.items():
        for idx in idxs:
            ind = get_csrc_ind(c6_vocab[int(ci_arr[idx])], dt)
            if ind:
                ind_zt_by_dt[dt][ind].append(idx)

    mkt_leaders_by_dt = {}
    for dt, idxs in zt_by_dt.items():
        scored = []
        for idx in idxs:
            c6 = c6_vocab[int(ci_arr[idx])]
            zinfo = zt_nonst_map.get((dt, c6))
            bc = zinfo[0] if zinfo else int(streak_pit_arr[idx])
            amt = float(amt_arr[idx]) if np.isfinite(amt_arr[idx]) else 0.0
            scored.append((int(streak_pit_arr[idx]), amt, bc, c6, idx))
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        mkt_leaders_by_dt[dt] = scored

    gc.collect()
    print(f"[Step1] Market state built in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    def lookup_idx(dt: str, c6: str):
        ci = c6_to_id.get(c6)
        di = cal_idx.get(dt)
        if ci is None or di is None:
            return None
        k = np.uint32((ci << 12) | di)
        p = int(np.searchsorted(keys_u32, k))
        if p < n_tot and keys_u32[p] == k:
            return p
        return None

    return {
        "cal": cal, "cal_idx": cal_idx, "c6_vocab": c6_vocab, "ci_arr": ci_arr,
        "lookup_idx": lookup_idx,
        "open": op_arr, "high": hi_arr, "low": lo_arr, "close": cl_arr,
        "adj": adj_arr, "pc": pc_arr, "r1": r1_arr, "amt": amt_arr,
        "age": age_arr, "eo": eo_arr,
        "is_st": is_st_pit_arr, "is_zt": is_zt_pit_arr, "streak": streak_pit_arr,
        "ld_px": ld_px_arr, "zt_px": zt_px_arr,
        "hit_ld": hit_ld_arr, "cls_ld": cls_ld_arr, "opn_ld": opn_ld_arr, "yizi_ld": yizi_ld_arr,
        "hit_zt": hit_zt_arr, "broken_damian": broken_damian_arr, "broken_zt": broken_zt_only_arr,
        "zt_nonst_map": zt_nonst_map,
        "kpl_day_plates": kpl_day_plates,
        "kpl_stock_appear": kpl_stock_appear,
        "get_csrc_ind": get_csrc_ind,
        "ind_zt_by_dt": ind_zt_by_dt,
        "mkt_leaders_by_dt": mkt_leaders_by_dt,
    }


def resolve_holding_kpl_themes(c6: str, d_prev: str, st_plate_hint: str, ms: dict) -> tuple[set[str], str]:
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
            if st_plate_hint and st_plate_hint not in ("其他", ""):
                toks_out.update(extract_theme_tokens(st_plate_hint))
            return toks_out, f"KPL_{label}"
    if st_plate_hint and st_plate_hint not in ("其他", ""):
        return set(extract_theme_tokens(st_plate_hint)), "POOL_PLATE"
    return set(), "none"


def build_holding_days_dataset(buyable_df: pd.DataFrame, ms: dict, end_cutoff: str | None = None) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    cal = ms["cal"]
    cal_idx = ms["cal_idx"]
    lookup_idx = ms["lookup_idx"]
    c6_vocab = ms["c6_vocab"]
    ci_arr = ms["ci_arr"]

    df_in = buyable_df[buyable_df["buy_date"] <= end_cutoff].copy() if end_cutoff else buyable_df.copy()
    parity_diffs = []
    rows = []

    for r in df_in.itertuples(index=False):
        c6 = r.code
        bd = r.buy_date
        ed = r.exit_date
        ed_cap = end_cutoff if (end_cutoff and ed > end_cutoff) else ed
        bi = cal_idx.get(bd)
        ei = cal_idx.get(ed_cap)
        if bi is None or ei is None or bi <= 0:
            continue

        idx_b = lookup_idx(bd, c6)
        idx_e = lookup_idx(ed, c6)
        if (not end_cutoff or ed <= end_cutoff) and idx_b is not None and idx_e is not None:
            adj_b = float(ms["adj"][idx_b])
            adj_e = float(ms["adj"][idx_e])
            buy_px_adj = float(r.buy_price) if r.strategy == "20cm" else float(r.buy_price) * adj_b
            exit_px_adj = float(r.exit_price) if r.strategy == "20cm" else float(r.exit_price) * adj_e
            if buy_px_adj > 0:
                gr_calc = exit_px_adj / buy_px_adj - 1.0
                parity_diffs.append(abs(((1.0 + gr_calc) * 0.997 - 1.0) - float(r.net_ret_030)))
        else:
            adj_b = float(ms["adj"][idx_b]) if idx_b is not None else 1.0
            buy_px_adj = float(r.buy_price) if r.strategy == "20cm" else float(r.buy_price) * adj_b

        st_plate_hint = str(r.plate).strip() if pd.notna(r.plate) else ""

        for ti in range(bi, ei + 1):
            d = cal[ti]
            d1 = cal[ti - 1]
            hold_offset = ti - bi
            my_idx = lookup_idx(d, c6)
            if my_idx is None:
                continue

            my_opn = float(ms["open"][my_idx])
            my_hi = float(ms["high"][my_idx])
            my_lo = float(ms["low"][my_idx])
            my_cl = float(ms["close"][my_idx])
            my_adj = float(ms["adj"][my_idx])
            my_pc = float(ms["pc"][my_idx])
            my_ld = float(ms["ld_px"][my_idx])
            my_zt = float(ms["zt_px"][my_idx])
            my_opn_pct = (my_opn / my_pc - 1.0) * 100.0 if (np.isfinite(my_pc) and my_pc > 0) else np.nan
            my_ret_1d = float(ms["r1"][my_idx])
            my_is_zt = bool(ms["is_zt"][my_idx])
            my_is_ld_opn = bool(ms["opn_ld"][my_idx])
            my_is_ld_yizi = bool(ms["yizi_ld"][my_idx])
            my_is_ld_cls = bool(ms["cls_ld"][my_idx])
            my_hit_ld = bool(ms["hit_ld"][my_idx])
            my_ret_from_buy_open_030 = ((my_opn * my_adj / buy_px_adj) * 0.997 - 1.0) if buy_px_adj > 0 else np.nan
            my_ret_from_buy_cls_030 = ((my_cl * my_adj / buy_px_adj) * 0.997 - 1.0) if buy_px_adj > 0 else np.nan

            my_themes, theme_src = resolve_holding_kpl_themes(c6, d1, st_plate_hint, ms)
            matched_plates_d1 = []
            if my_themes:
                for pentry in ms["kpl_day_plates"].get(d1, []):
                    ov = len(my_themes & pentry["tokens"])
                    if ov > 0:
                        peers = [pc6 for pc6 in pentry["codes"] if pc6 != c6]
                        if peers:
                            matched_plates_d1.append((len(peers), ov, pentry["plate"], pentry["tokens"], peers))
            matched_plates_d1.sort(key=lambda x: (x[0], x[1]), reverse=True)

            top1_plate_name = matched_plates_d1[0][2] if matched_plates_d1 else ""
            top2_plate_names = "|".join(x[2] for x in matched_plates_d1[:2])

            def _pick_top_leader(cand_c6s: list[str], dt_ref: str) -> tuple[str, int, float, int]:
                best = None
                for pc6 in cand_c6s:
                    if pc6 == c6:
                        continue
                    pidx = lookup_idx(dt_ref, pc6)
                    if pidx is None or ms["is_st"][pidx] or (not ms["eo"][pidx]) or (not ms["is_zt"][pidx]):
                        continue
                    sk = int(ms["streak"][pidx])
                    amt = float(ms["amt"][pidx]) if np.isfinite(ms["amt"][pidx]) else 0.0
                    zinfo = ms["zt_nonst_map"].get((dt_ref, pc6))
                    bc = zinfo[0] if zinfo else sk
                    cand_tuple = (sk, amt, bc, pc6)
                    if best is None or cand_tuple > best:
                        best = cand_tuple
                return (best[3], best[0], best[1], best[2]) if best is not None else ("", 0, 0.0, 0)

            cbl1_c6, cbl1_sk, cbl1_amt1, cbl1_bc = _pick_top_leader(matched_plates_d1[0][4], d1) if matched_plates_d1 else ("", 0, 0.0, 0)
            top2_peers = list({pc6 for x in matched_plates_d1[:2] for pc6 in x[4]}) if matched_plates_d1 else []
            cbl2_c6, cbl2_sk, cbl2_amt1, cbl2_bc = _pick_top_leader(top2_peers, d1) if top2_peers else ("", 0, 0.0, 0)

            cal_c6, cal_amt1, cal_sk = "", 0.0, 0
            if my_themes:
                recent_plate_peers = set()
                ref_toks = matched_plates_d1[0][3] if matched_plates_d1 else my_themes
                for lb in range(1, 4):
                    if ti - lb < 0:
                        continue
                    d_lb = cal[ti - lb]
                    for pentry in ms["kpl_day_plates"].get(d_lb, []):
                        if ref_toks & pentry["tokens"]:
                            for pc6 in pentry["codes"]:
                                if pc6 != c6:
                                    recent_plate_peers.add(pc6)
                best_amt = None
                for pc6 in recent_plate_peers:
                    pidx = lookup_idx(d1, pc6)
                    if pidx is None or ms["is_st"][pidx] or (not ms["eo"][pidx]):
                        continue
                    amt = float(ms["amt"][pidx]) if np.isfinite(ms["amt"][pidx]) else 0.0
                    sk = int(ms["streak"][pidx])
                    if best_amt is None or (amt, sk) > (best_amt[0], best_amt[1]):
                        best_amt = (amt, sk, pc6)
                if best_amt is not None:
                    cal_c6, cal_amt1, cal_sk = best_amt[2], best_amt[0], best_amt[1]

            plate_peer_n = plate_peer_ld_opn = plate_peer_nuke5 = plate_peer_opn_cnt = 0
            plate_peer_opn_sum = 0.0
            if matched_plates_d1:
                for pc6 in matched_plates_d1[0][4]:
                    pidx_d = lookup_idx(d, pc6)
                    if pidx_d is None or ms["is_st"][pidx_d]:
                        continue
                    plate_peer_n += 1
                    if ms["opn_ld"][pidx_d]:
                        plate_peer_ld_opn += 1
                    p_pc = float(ms["pc"][pidx_d])
                    p_op = float(ms["open"][pidx_d])
                    if np.isfinite(p_pc) and p_pc > 0:
                        opct = (p_op / p_pc - 1.0) * 100.0
                        plate_peer_opn_sum += opct
                        plate_peer_opn_cnt += 1
                        if opct <= -5.0:
                            plate_peer_nuke5 += 1

            my_ind = ms["get_csrc_ind"](c6, d1)
            ind_c6, ind_sk, ind_amt1, ind_mode = "", 0, 0.0, "none"
            if my_ind:
                cand_idxs = [idx for idx in ms["ind_zt_by_dt"].get(d1, {}).get(my_ind, []) if c6_vocab[int(ci_arr[idx])] != c6]
                if cand_idxs:
                    best_i = max(cand_idxs, key=lambda idx: (int(ms["streak"][idx]), float(ms["amt"][idx]) if np.isfinite(ms["amt"][idx]) else 0.0))
                    ind_c6 = c6_vocab[int(ci_arr[best_i])]
                    ind_sk = int(ms["streak"][best_i])
                    ind_amt1 = float(ms["amt"][best_i]) if np.isfinite(ms["amt"][best_i]) else 0.0
                    ind_mode = "active_zt_d1"
                else:
                    seen_c6 = {}
                    for lb in range(2, 6):
                        if ti - lb < 0:
                            continue
                        d_lb = cal[ti - lb]
                        for idx_lb in ms["ind_zt_by_dt"].get(d_lb, {}).get(my_ind, []):
                            pc6 = c6_vocab[int(ci_arr[idx_lb])]
                            if pc6 == c6:
                                continue
                            pidx1 = lookup_idx(d1, pc6)
                            if pidx1 is None or ms["is_st"][pidx1] or (not ms["eo"][pidx1]):
                                continue
                            key_sc = (int(ms["streak"][idx_lb]), float(ms["amt"][pidx1]) if np.isfinite(ms["amt"][pidx1]) else 0.0)
                            if pc6 not in seen_c6 or key_sc > seen_c6[pc6][0]:
                                seen_c6[pc6] = (key_sc, pc6, int(ms["streak"][idx_lb]), float(ms["amt"][pidx1]) if np.isfinite(ms["amt"][pidx1]) else 0.0)
                    if seen_c6:
                        best_fb = max(seen_c6.values(), key=lambda x: x[0])
                        ind_c6, ind_sk, ind_amt1 = best_fb[1], best_fb[2], best_fb[3]
                        ind_mode = "recent5d_zt"

            mkt_c6, mkt_sk, mkt_amt1, mkt_bc = "", 0, 0.0, 0
            for sk, amt, bc, mc6, midx in ms["mkt_leaders_by_dt"].get(d1, []):
                if mc6 != c6:
                    mkt_c6, mkt_sk, mkt_amt1, mkt_bc = mc6, sk, amt, bc
                    break

            def _leader_stats(lc6: str) -> dict:
                if not lc6:
                    return {
                        "c6": "", "name": "", "exists": False,
                        "opn_pct_d": np.nan, "ret_1d_d": np.nan, "dd_hi_d": np.nan,
                        "is_ld_opn_d": False, "is_ld_yizi_d": False, "hit_ld_d": False, "cls_ld_d": False,
                        "is_broken_damian_d": False, "is_broken_zt_d": False, "is_zt_d": False,
                        "ld_px_d": np.nan,
                        "hit_ld_d1": False, "cls_ld_d1": False, "is_broken_damian_d1": False,
                    }
                z1 = ms["zt_nonst_map"].get((d1, lc6))
                lname = z1[3] if z1 else ""
                idx_d = lookup_idx(d, lc6)
                idx_d1 = lookup_idx(d1, lc6)
                if idx_d is None:
                    return {
                        "c6": lc6, "name": lname, "exists": True,
                        "opn_pct_d": np.nan, "ret_1d_d": np.nan, "dd_hi_d": np.nan,
                        "is_ld_opn_d": False, "is_ld_yizi_d": False, "hit_ld_d": False, "cls_ld_d": False,
                        "is_broken_damian_d": False, "is_broken_zt_d": False, "is_zt_d": False,
                        "ld_px_d": np.nan,
                        "hit_ld_d1": bool(ms["hit_ld"][idx_d1]) if idx_d1 is not None else False,
                        "cls_ld_d1": bool(ms["cls_ld"][idx_d1]) if idx_d1 is not None else False,
                        "is_broken_damian_d1": bool(ms["broken_damian"][idx_d1]) if idx_d1 is not None else False,
                    }
                l_pc = float(ms["pc"][idx_d])
                l_op = float(ms["open"][idx_d])
                l_hi = float(ms["high"][idx_d])
                l_cl = float(ms["close"][idx_d])
                opct = (l_op / l_pc - 1.0) * 100.0 if (np.isfinite(l_pc) and l_pc > 0) else np.nan
                dd_hi = (l_cl / l_hi - 1.0) * 100.0 if l_hi > 0 else np.nan
                return {
                    "c6": lc6, "name": lname, "exists": True,
                    "opn_pct_d": opct, "ret_1d_d": float(ms["r1"][idx_d]), "dd_hi_d": dd_hi,
                    "is_ld_opn_d": bool(ms["opn_ld"][idx_d]), "is_ld_yizi_d": bool(ms["yizi_ld"][idx_d]),
                    "hit_ld_d": bool(ms["hit_ld"][idx_d]), "cls_ld_d": bool(ms["cls_ld"][idx_d]),
                    "is_broken_damian_d": bool(ms["broken_damian"][idx_d]),
                    "is_broken_zt_d": bool(ms["broken_zt"][idx_d]),
                    "is_zt_d": bool(ms["is_zt"][idx_d]),
                    "ld_px_d": float(ms["ld_px"][idx_d]),
                    "hit_ld_d1": bool(ms["hit_ld"][idx_d1]) if idx_d1 is not None else False,
                    "cls_ld_d1": bool(ms["cls_ld"][idx_d1]) if idx_d1 is not None else False,
                    "is_broken_damian_d1": bool(ms["broken_damian"][idx_d1]) if idx_d1 is not None else False,
                }

            row = {
                "trade_uid": r.trade_uid, "strategy": r.strategy,
                "is_pass_official": int(r.is_pass_official), "is_v20_slot1": int(r.is_v20_slot1),
                "pool_layer": str(r.pool_layer), "buy_date": bd, "exit_date": ed,
                "c6": c6, "name": str(r.name), "buy_hhmm": int(r.buy_hhmm), "exit_hhmm": int(r.exit_hhmm),
                "exit_reason": str(r.exit_reason or ""), "buy_price": float(r.buy_price), "exit_price": float(r.exit_price),
                "buy_px_adj": buy_px_adj, "net_ret_030": float(r.net_ret_030), "net_ret_050": float(r.net_ret_050),
                "net_ret_080": float(r.net_ret_080), "net_ret_native": float(r.net_ret_native),
                "v20_score": float(r.v20_score), "hold_d": d, "d_minus_1": d1, "hold_offset": hold_offset,
                "is_buy_day": hold_offset == 0, "is_exit_day": d == ed,
                "my_open": my_opn, "my_high": my_hi, "my_low": my_lo, "my_close": my_cl,
                "my_adj": my_adj, "my_pc": my_pc, "my_ld_px": my_ld, "my_zt_px": my_zt,
                "my_open_pct": my_opn_pct, "my_ret_1d": my_ret_1d,
                "my_is_zt": my_is_zt, "my_is_ld_opn": my_is_ld_opn,
                "my_is_ld_yizi": my_is_ld_yizi, "my_is_ld_cls": my_is_ld_cls, "my_hit_ld": my_hit_ld,
                "my_ret_open_030": my_ret_from_buy_open_030, "my_ret_cls_030": my_ret_from_buy_cls_030,
                "theme_src": theme_src, "top1_plate": top1_plate_name, "top2_plates": top2_plate_names, "csrc_ind": my_ind,
                "plate_peer_n": plate_peer_n, "plate_peer_ld_opn": plate_peer_ld_opn, "plate_peer_nuke5": plate_peer_nuke5,
                "plate_peer_opn_mean": (plate_peer_opn_sum / plate_peer_opn_cnt) if plate_peer_opn_cnt else np.nan,
                "cbl1_streak": cbl1_sk, "cbl1_amt1": cbl1_amt1, "cbl1_bc": cbl1_bc,
                "cbl2_streak": cbl2_sk, "cal_streak": cal_sk, "cal_amt1": cal_amt1,
                "ind_streak": ind_sk, "ind_amt1": ind_amt1, "ind_mode": ind_mode,
                "mkt_streak": mkt_sk, "mkt_amt1": mkt_amt1, "mkt_bc": mkt_bc,
            }
            for pfx, lc6 in [("cbl1", cbl1_c6), ("cbl2", cbl2_c6), ("cal", cal_c6), ("ind", ind_c6), ("mkt", mkt_c6)]:
                for k, v in _leader_stats(lc6).items():
                    row[f"{pfx}_{k}"] = v
            rows.append(row)

    out_df = pd.DataFrame(rows)
    parity_info = {
        "n_checked": len(parity_diffs),
        "max_abs_diff_net030": float(max(parity_diffs)) if parity_diffs else 0.0,
        "p99_abs_diff_net030": float(np.percentile(parity_diffs, 99)) if parity_diffs else 0.0,
    }
    print(f"[Step1] Built {len(out_df):,} holding-day rows in {time.time()-t0:.1f}s | parity max_diff={parity_info['max_abs_diff_net030']:.6f} | RSS={rss_mb()} MB", flush=True)
    return out_df, parity_info


def compute_q8_audit(df: pd.DataFrame, parity_info: dict) -> dict:
    out = {"parity_net030": parity_info}
    for label, sub in [("official_1158", df[df["is_pass_official"] == 1]), ("buyable_all", df)]:
        t0_rows = sub[sub["hold_offset"] == 0]
        tp1_rows = sub[sub["hold_offset"] == 1]
        by_st = {}
        for st, g in t0_rows.groupby("strategy"):
            by_st[st] = {
                "n_trades": int(len(g)),
                "cbl1_cov_pct": round(float(g["cbl1_exists"].mean() * 100.0), 1),
                "cbl2_cov_pct": round(float(g["cbl2_exists"].mean() * 100.0), 1),
                "cal_cov_pct": round(float(g["cal_exists"].mean() * 100.0), 1),
                "ind_active_cov_pct": round(float((g["ind_mode"] == "active_zt_d1").mean() * 100.0), 1),
                "ind_total_cov_pct": round(float(g["ind_exists"].mean() * 100.0), 1),
                "mkt_cov_pct": round(float(g["mkt_exists"].mean() * 100.0), 1),
            }
        out[label] = {
            "n_trades": int(t0_rows["trade_uid"].nunique()),
            "n_holding_days": int(len(sub)),
            "t0_coverage": {
                "cbl1_pct": round(float(t0_rows["cbl1_exists"].mean() * 100.0), 2),
                "cbl2_pct": round(float(t0_rows["cbl2_exists"].mean() * 100.0), 2),
                "cal_pct": round(float(t0_rows["cal_exists"].mean() * 100.0), 2),
                "ind_active_pct": round(float((t0_rows["ind_mode"] == "active_zt_d1").mean() * 100.0), 2),
                "ind_total_pct": round(float(t0_rows["ind_exists"].mean() * 100.0), 2),
                "mkt_pct": round(float(t0_rows["mkt_exists"].mean() * 100.0), 2),
                "any_leader_pct": round(float((t0_rows["cbl1_exists"] | t0_rows["cal_exists"] | t0_rows["ind_exists"] | t0_rows["mkt_exists"]).mean() * 100.0), 2),
            },
            "by_strategy_t0": by_st,
            "my_unsellable_ld_yizi_days": int(sub["my_is_ld_yizi"].sum()),
            "my_ld_open_days": int(sub["my_is_ld_opn"].sum()),
            "tp1_rows": int(len(tp1_rows)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-cutoff", default="", help="Optional YYYY-MM-DD physical truncation cutoff")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    cutoff = args.end_cutoff.strip() or None

    buyable_df, _ = load_pools_and_returns()
    ms = build_pit_market_state(end_cutoff=cutoff)
    hold_df, parity_info = build_holding_days_dataset(buyable_df, ms, end_cutoff=cutoff)

    if cutoff:
        p_out = f"{OUT_DIR}/_trunc_holding_days_{cutoff.replace('-', '')}.parquet"
        hold_df.to_parquet(p_out, index=False)
        full_df = pd.read_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet")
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
        str_cols = ["cbl1_c6", "cbl2_c6", "cal_c6", "ind_c6", "mkt_c6", "top1_plate", "csrc_ind"]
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
        with open(f"{OUT_DIR}/rd052_step1_truncation_proof.json", "w", encoding="utf-8") as f:
            json.dump(proof, f, ensure_ascii=False, indent=2)
        print("[Step1 Truncation Proof]:", json.dumps(proof, ensure_ascii=False))
        return

    hold_df.to_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet", index=False)
    q8 = compute_q8_audit(hold_df, parity_info)
    q8["peak_rss_mb"] = rss_mb()
    with open(f"{OUT_DIR}/rd052_q8_audit.json", "w", encoding="utf-8") as f:
        json.dump(q8, f, ensure_ascii=False, indent=2)
    print(f"[DONE Step1 Low-RSS] RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

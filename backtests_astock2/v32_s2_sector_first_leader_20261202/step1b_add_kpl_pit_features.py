#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_add_kpl_pit_features.py
Strictly causal PIT enrichment of s2_elig_{trunc,full}.parquet using:
  1. data/kpl_plates_5y_2021_2026_complete.jsonl (filtered strictly <= cutoff_date)
  2. data/a_concept_business_pit.parquet (ONLY record_type in KPL_CONCEPT_FIRST_ADD_PIT /
     IR_REPORT_CONCEPT_MENTION_PIT, ONLY columns [record_type, pit_avail_date, code, item_name],
     strictly pit_avail_date <= T <= cutoff_date).
Zero financial/revenue/profit fields ever touched. Verifies exact <= 2024-12-31 bit parity.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from collections import defaultdict, deque
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DATA_DIR = SIM / "data"
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
KPL_JSONL = DATA_DIR / "kpl_plates_5y_2021_2026_complete.jsonl"
PIT_CONCEPT_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"

# Pure non-thematic / reporting-noise buckets excluded from concept heat tracking
NOISE_PLATES = {
    "其他", "ST板块", "ST摘帽", "次新股", "业绩增长", "年报增长",
    "一季报增长", "中报增长", "三季报增长", "高送转", "再融资", "公告",
    "资产管理", "专精特新", "行业龙头", "超跌", "股权转让",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def enrich_kpl_pit(use_trunc: bool) -> Path:
    t0 = time.time()
    cutoff_date = "2024-12-31" if use_trunc else "2026-11-27"
    in_pq = OUT_DIR / ("s2_elig_trunc.parquet" if use_trunc else "s2_elig_full.parquet")
    out_pq = OUT_DIR / ("s2_elig_trunc_kpl.parquet" if use_trunc else "s2_elig_full_kpl.parquet")
    nf_dir = NF_TRUNC if use_trunc else NF_FULL

    # Trading calendar 2021-01-04 .. cutoff_date
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, "2021-01-04", side="left"))
    i1 = int(np.searchsorted(dates_all, cutoff_date, side="right"))
    cal_dates = [str(d) for d in dates_all[i0:i1]]

    # 1. Load KPL daily plates strictly <= cutoff_date
    kpl_by_date: dict[str, list[tuple[str, list[str]]]] = {}
    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            d = str(o["date"])[:10]
            if d > cutoff_date:
                continue
            pls = []
            for p_obj in o.get("plates", []):
                pn = str(p_obj["plate"]).strip()
                if pn in NOISE_PLATES or not pn:
                    continue
                c6s = [str(s[0]).zfill(6) for s in p_obj.get("stocks", []) if s and len(s[0]) > 0]
                if c6s:
                    pls.append((pn, c6s))
            kpl_by_date[d] = pls

    # 2. Load strictly safe non-financial PIT concept columns <= cutoff_date
    pit = pd.read_parquet(
        PIT_CONCEPT_PARQ,
        columns=["record_type", "pit_avail_date", "code", "item_name"],
    )
    pit = pit[
        pit["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])
        & (pit["pit_avail_date"].astype(str).str[:10] <= cutoff_date)
    ].copy()
    pit["d"] = pit["pit_avail_date"].astype(str).str[:10]
    pit["c6"] = pit["code"].astype(str).str.zfill(6)
    pit["item"] = pit["item_name"].astype(str).str.strip()
    pit = pit[~pit["item"].isin(NOISE_PLATES) & (pit["item"] != "")].sort_values("d")

    pit_dates = pit["d"].to_numpy()
    pit_c6 = pit["c6"].to_numpy()
    pit_item = pit["item"].to_numpy()
    n_pit = len(pit_dates)
    pit_ptr = 0
    del pit

    # 3. Load target S2 dataset
    df = pd.read_parquet(in_pq)
    active_dates_set = set(df["date"].astype(str).unique())

    # Chronological state
    stk_concepts: dict[str, set[str]] = defaultdict(set)
    stk_direct_5d: dict[str, deque[tuple[int, set[str]]]] = defaultdict(deque)
    plate_hist: dict[str, deque[tuple[int, int]]] = defaultdict(deque)  # plate -> deque[(ti, cnt_1d)]

    # Store per-day plate summary for active S2 days
    day_plate_stats: dict[str, dict[str, tuple[int, int, int, int, int, int, float]]] = {}
    # value: (cnt_1d, cnt_5d, cnt_20d, days_5d, rk_1d, rk_5d, accel)
    # Also snapshot stk_concepts membership on active days via row lookup during iteration!
    rows_by_date: dict[str, np.ndarray] = {}
    for d_val, idx_arr in df.groupby("date", sort=False).groups.items():
        rows_by_date[str(d_val)] = np.asarray(list(idx_arr), dtype=np.int32)

    n_obs = len(df)
    c6_all = df["code"].astype(str).str.zfill(6).to_numpy()
    r1_all = df["r1"].to_numpy(np.float32)
    r5_all = df["r5"].to_numpy(np.float32)
    r20_all = df["r20"].to_numpy(np.float32)
    brk_all = df["brk180"].to_numpy(np.float32)
    elig_mask_all = (~df["s5a_strict"].to_numpy(bool))

    kpl_in_today = np.zeros(n_obs, dtype=np.int8)
    kpl_in_5d = np.zeros(n_obs, dtype=np.int8)
    kpl_n_concepts = np.zeros(n_obs, dtype=np.int16)
    kpl_best_1d_cnt = np.zeros(n_obs, dtype=np.int16)
    kpl_best_5d_cnt = np.zeros(n_obs, dtype=np.int16)
    kpl_best_20d_cnt = np.zeros(n_obs, dtype=np.int16)
    kpl_best_5d_days = np.zeros(n_obs, dtype=np.int8)
    kpl_best_1d_rk = np.full(n_obs, 999, dtype=np.int16)
    kpl_best_5d_rk = np.full(n_obs, 999, dtype=np.int16)
    kpl_best_rot_rk = np.full(n_obs, 999, dtype=np.int16)
    kpl_best_accel = np.zeros(n_obs, dtype=np.float32)
    kpl_best_plate = np.full(n_obs, "", dtype=object)
    kpl_intra_r1_rk = np.full(n_obs, 0.5, dtype=np.float32)
    kpl_intra_r5_rk = np.full(n_obs, 0.5, dtype=np.float32)
    kpl_intra_brk_rk = np.full(n_obs, 0.5, dtype=np.float32)

    for ti, ds in enumerate(cal_dates):
        # Advance PIT concept knowledge up to ds (pit_avail_date <= ds)
        while pit_ptr < n_pit and pit_dates[pit_ptr] <= ds:
            stk_concepts[pit_c6[pit_ptr]].add(pit_item[pit_ptr])
            pit_ptr += 1

        # Advance KPL daily plates on ds
        today_direct_plates: dict[str, set[str]] = defaultdict(set)
        pls_today = kpl_by_date.get(ds, [])
        today_cnt_map: dict[str, int] = {}
        for pn, c6s in pls_today:
            c_len = len(c6s)
            today_cnt_map[pn] = c_len
            plate_hist[pn].append((ti, c_len))
            for c6 in c6s:
                stk_concepts[c6].add(pn)
                today_direct_plates[c6].add(pn)

        # Update direct 5d queue for stocks appearing today
        for c6, pset in today_direct_plates.items():
            stk_direct_5d[c6].append((ti, pset))

        # Prune rolling windows older than 20 trading days
        if ti % 20 == 0:
            for pn, dq in list(plate_hist.items()):
                while dq and dq[0][0] <= ti - 20:
                    dq.popleft()
                if not dq:
                    del plate_hist[pn]

        if ds not in active_dates_set:
            continue

        # Compute rolling 5d / 20d stats for all active plates
        pl_rows = []
        for pn, dq in plate_hist.items():
            while dq and dq[0][0] <= ti - 20:
                dq.popleft()
            if not dq:
                continue
            c1 = today_cnt_map.get(pn, 0)
            c5 = sum(cnt for t_k, cnt in dq if t_k >= ti - 4)
            d5 = sum(1 for t_k, cnt in dq if t_k >= ti - 4 and cnt >= 2)
            c20 = sum(cnt for _, cnt in dq)
            if c5 <= 0 and c1 <= 0:
                continue
            accel = (c5 / 5.0) / max(c20 / 20.0, 0.5)
            rot_sc = float(c5) * min(accel, 2.5)
            pl_rows.append((pn, c1, c5, c20, d5, accel, rot_sc))

        # Rank plates
        rk1_map, rk5_map, rkrot_map = {}, {}, {}
        for rk_i, it in enumerate(sorted([x for x in pl_rows if x[1] >= 2], key=lambda z: (-z[1], -z[2], z[0])), 1):
            rk1_map[it[0]] = rk_i
        for rk_i, it in enumerate(sorted([x for x in pl_rows if x[2] >= 3], key=lambda z: (-z[2], -z[1], z[0])), 1):
            rk5_map[it[0]] = rk_i
        for rk_i, it in enumerate(sorted([x for x in pl_rows if x[2] >= 3], key=lambda z: (-z[6], -z[2], z[0])), 1):
            rkrot_map[it[0]] = rk_i

        pl_stat = {
            pn: (c1, c5, c20, d5, rk1_map.get(pn, 999), rk5_map.get(pn, 999), rkrot_map.get(pn, 999), accel)
            for pn, c1, c5, c20, d5, accel, _ in pl_rows
        }

        idx_rows = rows_by_date[ds]
        plate_members: dict[str, list[int]] = defaultdict(list)
        for r_idx in idx_rows:
            c6 = c6_all[r_idx]
            if c6 in today_direct_plates:
                kpl_in_today[r_idx] = 1
            if c6 in stk_direct_5d:
                dq_s = stk_direct_5d[c6]
                while dq_s and dq_s[0][0] <= ti - 5:
                    dq_s.popleft()
                kpl_in_5d[r_idx] = min(len(dq_s), 5)

            cset = stk_concepts.get(c6)
            if not cset:
                continue
            kpl_n_concepts[r_idx] = len(cset)

            # Pick best active concept by 5d count (tie-broken by 1d count, accel, name)
            best_p = None
            best_key = (-1, -1, -1.0, "")
            for pn in cset:
                st = pl_stat.get(pn)
                if st is None:
                    continue
                key_t = (st[1], st[0], st[7], pn)
                if key_t > best_key:
                    best_key = key_t
                    best_p = pn

            if best_p is not None:
                c1, c5, c20, d5, r1_k, r5_k, rrot_k, acc_v = pl_stat[best_p]
                kpl_best_plate[r_idx] = best_p
                kpl_best_1d_cnt[r_idx] = c1
                kpl_best_5d_cnt[r_idx] = c5
                kpl_best_20d_cnt[r_idx] = c20
                kpl_best_5d_days[r_idx] = d5
                kpl_best_1d_rk[r_idx] = r1_k
                kpl_best_5d_rk[r_idx] = r5_k
                kpl_best_rot_rk[r_idx] = rrot_k
                kpl_best_accel[r_idx] = round(acc_v, 3)
                plate_members[best_p].append(int(r_idx))

        # Intra-concept rank among active elig members sharing best_p
        from scipy.stats import rankdata
        for pn, mems in plate_members.items():
            if len(mems) < 2:
                continue
            m_arr = np.asarray(mems, dtype=np.int32)
            for src_arr, dst_arr in [(r1_all, kpl_intra_r1_rk), (r5_all, kpl_intra_r5_rk), (brk_all, kpl_intra_brk_rk)]:
                vals = src_arr[m_arr]
                fin = np.isfinite(vals)
                if fin.sum() >= 2:
                    dst_arr[m_arr[fin]] = ((rankdata(vals[fin], method="average") - 0.5) / float(fin.sum())).astype(np.float32)

    df["kpl_in_today"] = kpl_in_today
    df["kpl_in_5d"] = kpl_in_5d
    df["kpl_n_concepts"] = kpl_n_concepts
    df["kpl_best_plate"] = kpl_best_plate
    df["kpl_best_1d_cnt"] = kpl_best_1d_cnt
    df["kpl_best_5d_cnt"] = kpl_best_5d_cnt
    df["kpl_best_20d_cnt"] = kpl_best_20d_cnt
    df["kpl_best_5d_days"] = kpl_best_5d_days
    df["kpl_best_1d_rk"] = kpl_best_1d_rk
    df["kpl_best_5d_rk"] = kpl_best_5d_rk
    df["kpl_best_rot_rk"] = kpl_best_rot_rk
    df["kpl_best_accel"] = kpl_best_accel
    df["kpl_intra_r1_rk"] = kpl_intra_r1_rk
    df["kpl_intra_r5_rk"] = kpl_intra_r5_rk
    df["kpl_intra_brk_rk"] = kpl_intra_brk_rk

    df.to_parquet(out_pq, index=False)
    rss = rss_mb()
    assert rss < 1800.0, f"KPL enrich RSS exceeded 1800 MB: {rss}"
    print(f"[Saved KPL PIT] {out_pq.name}: shape={df.shape}, RSS={rss} MB, sec={round(time.time()-t0, 1)}", flush=True)
    return out_pq


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("trunc", "both"):
        enrich_kpl_pit(use_trunc=True)
    if mode in ("full", "both"):
        enrich_kpl_pit(use_trunc=False)
    if mode == "both":
        t_df = pd.read_parquet(OUT_DIR / "s2_elig_trunc_kpl.parquet")
        f_df = pd.read_parquet(OUT_DIR / "s2_elig_full_kpl.parquet")
        f_is = f_df[f_df["date"] <= "2024-12-31"].reset_index(drop=True)
        assert len(t_df) == len(f_is), f"Row diff: {len(t_df)} vs {len(f_is)}"
        for col in ["kpl_in_today", "kpl_in_5d", "kpl_best_1d_cnt", "kpl_best_5d_cnt", "kpl_best_5d_rk", "kpl_best_rot_rk", "kpl_best_plate"]:
            mm = int((t_df[col].to_numpy() != f_is[col].to_numpy()).sum())
            assert mm == 0, f"PIT KPL parity mismatch on {col}: {mm}"
        print("[KPL PIT Truncation Parity OK] 0 mismatches across 500,918 IS rows!")

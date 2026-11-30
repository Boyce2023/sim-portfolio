#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_prepare_v2_feature_cache.py
Builds strictly PIT (2891 x 5828) float32/int8 caches in v2_upgrade/p3_scorecards_v2/_cache/:
1) Exact PIT deduct_np_ttm_yi.npy, np_ttm_yi.npy, is_unprofitable_pit.npy (with 2024-12-31 zero-leakage check)
2) Complete 2015-2026 f5_bj_amt_share_t1.npy & bj30_mkt_share.npy directly from W2B raw (covers BSE patch to 2026-11-26!)
3) astock2 2B alt aces onto (2891 x 5828):
   - 2015-2026 long: f3_insur_cnt, f3_insur_rat, f3_ss_cnt, f3_ss_rat, f3_hk_rat, f3_top10_det_covered,
                       f6_p3_days_since_red, f6_p3_is_red_active_60d
   - 2021-2026 500:  f4_xq_cnt_60d, f4_xq_cnt_20d, f4_xq_cov_flag, f2_pp_ind_net_score_60d,
                     f1_ir_prosperity_ind_rank_60d, f5_etf_all_concept_cnt_t1, f3_lhb_lhasa_share_20d,
                     f3_esop_flag, f3_top10_free_qoq
   - 1C turnaround:  f4_pre_turnaround_60d
Peak RSS < 1.8 GB. Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, gc, json, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common_v2 import (
    DATA_DIR, W2B_MMAP, C1_FAC_DIR, MOD1C_PARQ, ALT_500_PARQ, ALT_LONG_PARQ,
    CACHE_DIR, V2_ALT_DIR, get_grid_meta, check_mem, rss_mb,
)


def _compute_ttm_np_matrices(cutoff: str, dates_all: np.ndarray, codes: np.ndarray, i0: int, T_all: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact PIT TTM PARENT_NETPROFIT & DEDUCT_PARENT_NETPROFIT in Yi Yuan matching Wave 2B gen_f1_core.py."""
    N = len(codes)
    T_e = T_all - i0
    c6_j = {str(c): j for j, c in enumerate(codes)}

    df = pd.read_parquet(
        f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT"],
    )
    df["ntc"] = df["NOTICE_DATE"].astype(str).str.slice(0, 10)
    df = df[df["ntc"] <= cutoff].copy()
    df["avail_idx"] = np.searchsorted(dates_all, df["ntc"].to_numpy(dtype="<U10"), side="right").astype(np.int32)
    df = df[df["avail_idx"] < T_all].copy()
    df["c6"] = df["code"].astype(str).str.zfill(6)
    df["cj"] = df["c6"].map(c6_j).fillna(-1).astype(np.int32)
    df = df[df["cj"] >= 0].copy()
    df["yr"] = df["report_date"].astype(str).str.slice(0, 4).astype(np.int32)
    df["qm"] = df["report_date"].astype(str).str.slice(5, 7).astype(np.int32) // 3
    df = df.sort_values(["cj", "avail_idx", "report_date"]).drop_duplicates(["cj", "avail_idx"], keep="last").reset_index(drop=True)

    c_arr = df["cj"].to_numpy(np.int32)
    a_arr = df["avail_idx"].to_numpy(np.int32)
    yr_arr = df["yr"].to_numpy(np.int32)
    qm_arr = df["qm"].to_numpy(np.int32)
    np_arr = df["PARENT_NETPROFIT"].to_numpy(np.float64)
    dnp_arr = df["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64)

    n_rows = len(df)
    np_ttm_v = np.full(n_rows, np.nan, dtype=np.float32)
    dnp_ttm_v = np.full(n_rows, np.nan, dtype=np.float32)

    prev_c = -1
    hist: dict[tuple[int, int], tuple[float, float]] = {}
    for i in range(n_rows):
        cj = int(c_arr[i])
        if cj != prev_c:
            prev_c = cj
            hist.clear()
        yr, qm = int(yr_arr[i]), int(qm_arr[i])
        hist[(yr, qm)] = (np_arr[i], dnp_arr[i])
        for k, out_arr in ((0, np_ttm_v), (1, dnp_ttm_v)):
            cur = hist[(yr, qm)][k]
            if qm == 4:
                val = cur
            else:
                fy = hist.get((yr - 1, 4))
                sq = hist.get((yr - 1, qm))
                if fy is not None and sq is not None and np.isfinite(cur) and np.isfinite(fy[k]) and np.isfinite(sq[k]):
                    val = cur + fy[k] - sq[k]
                elif np.isfinite(cur):
                    val = cur * (4.0 / qm)
                else:
                    val = np.nan
            if np.isfinite(val):
                out_arr[i] = np.float32(val / 1e8)

    mat_np = np.full((T_e, N), np.nan, dtype=np.float32)
    mat_dnp = np.full((T_e, N), np.nan, dtype=np.float32)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [n_rows]))
    max_stale = 220
    for s, e in zip(starts, ends):
        j = int(c_arr[s])
        ais = a_arr[s:e]
        for k in range(len(ais)):
            lo = int(ais[k])
            hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, lo + max_stale)
            if hi <= i0:
                continue
            lo_e = max(0, lo - i0)
            hi_e = hi - i0
            if np.isfinite(np_ttm_v[s + k]):
                mat_np[lo_e:hi_e, j] = np_ttm_v[s + k]
            if np.isfinite(dnp_ttm_v[s + k]):
                mat_dnp[lo_e:hi_e, j] = dnp_ttm_v[s + k]
    del df
    gc.collect()
    return mat_np, mat_dnp


def build_profitability_and_turnaround(meta: dict) -> None:
    p_np = f"{CACHE_DIR}/np_ttm_yi.npy"
    p_dnp = f"{CACHE_DIR}/deduct_np_ttm_yi.npy"
    p_turn = f"{V2_ALT_DIR}/f4_pre_turnaround_60d.npy"
    p_unprof = f"{CACHE_DIR}/is_unprofitable_pit.npy"
    p_trunc = f"{CACHE_DIR}/trunc_20241231_v2_proof.json"

    dates_all = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/dates.npy")], dtype="<U10")
    i0 = meta["i0_2b"]
    T_all = meta["T_all_2b"]
    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    codes = meta["codes_2b"]

    if not (os.path.exists(p_np) and os.path.exists(p_dnp)):
        print("[step1] Computing exact PIT np_ttm_yi & deduct_np_ttm_yi (2015-2026)...", flush=True)
        mat_np, mat_dnp = _compute_ttm_np_matrices("2026-11-26", dates_all, codes, i0, T_all)
        np.save(p_np, mat_np)
        np.save(p_dnp, mat_dnp)

        # Strict 2024-12-31 truncation zero-leakage proof
        i24_end = int(np.searchsorted(dates_all, "2024-12-31", side="right"))
        i24_e = i24_end - i0
        np24, dnp24 = _compute_ttm_np_matrices("2024-12-31", dates_all[:i24_end], codes, i0, i24_end)
        diff_np = float(np.nanmax(np.abs(np.nan_to_num(mat_np[:i24_e], nan=0.0) - np.nan_to_num(np24, nan=0.0))))
        diff_dnp = float(np.nanmax(np.abs(np.nan_to_num(mat_dnp[:i24_e], nan=0.0) - np.nan_to_num(dnp24, nan=0.0))))
        assert diff_np == 0.0 and diff_dnp == 0.0, f"Truncation leak! {diff_np}, {diff_dnp}"
        json.dump(
            {"trunc_date": "2024-12-31", "np_ttm_max_abs_diff": diff_np, "deduct_np_ttm_max_abs_diff": diff_dnp, "pass": True},
            open(p_trunc, "w"), indent=2,
        )
        print(f"[TRUNCATION 2024-12-31 PASS] max_abs_diff np={diff_np:.6f}, deduct_np={diff_dnp:.6f}", flush=True)
        del mat_np, mat_dnp, np24, dnp24
        gc.collect()
    else:
        print("[step1] np_ttm_yi & deduct_np_ttm_yi already cached.", flush=True)

    if not os.path.exists(p_turn):
        print("[step1] Extracting f4_pre_turnaround_60d from Module 1C...", flush=True)
        c_ord = np.argsort(codes)
        c_sorted = codes[c_ord]
        mat_t = np.full((T_e, N), np.nan, dtype=np.float32)
        pf = pq.ParquetFile(MOD1C_PARQ)
        for b in pf.iter_batches(batch_size=350_000, columns=["dt", "c6", "f4_pre_turnaround_60d"]):
            df = b.to_pandas()
            da = df["dt"].astype(str).str.slice(0, 10).to_numpy(dtype="<U10")
            ca = df["c6"].astype(str).str.zfill(6).to_numpy(dtype="<U6")
            ri = np.searchsorted(dates_ev, da)
            cp = np.searchsorted(c_sorted, ca)
            ok = (ri < T_e) & (cp < N) & (dates_ev[np.minimum(ri, T_e - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
            if ok.any():
                mat_t[ri[ok].astype(np.int32), c_ord[cp[ok]].astype(np.int32)] = df["f4_pre_turnaround_60d"].to_numpy(np.float32)[ok]
            del df, da, ca
            pa.default_memory_pool().release_unused()
        np.save(p_turn, mat_t)
        del mat_t
        gc.collect()

    if not os.path.exists(p_unprof):
        mat_np = np.load(p_np, mmap_mode="r")
        mat_dnp = np.load(p_dnp, mmap_mode="r")
        ep_pit = np.load(f"{W2B_MMAP}/factors/f2_ep_pit.npy", mmap_mode="r")
        turn = np.load(p_turn, mmap_mode="r")
        has_turn = np.nan_to_num(turn, nan=0.0) > 0.5
        # True unprofitable flag: deduct_np_ttm <= 0 (or fallback ep_pit <= 0 if dnp NaN) AND no turnaround preannouncement
        dnp_neg = np.where(np.isfinite(mat_dnp), mat_dnp <= 0.0, np.where(np.isfinite(mat_np), mat_np <= 0.0, np.where(np.isfinite(ep_pit), ep_pit <= 0.0, False)))
        is_unp = (dnp_neg & (~has_turn)).astype(np.int8)
        np.save(p_unprof, is_unp)
        print(f"[step1] Saved is_unprofitable_pit.npy: 2026-11-26 rate={is_unp[-1].mean()*100:.1f}%", flush=True)
        del is_unp
    check_mem("profitability & turnaround")


def build_bj_matrices(meta: dict) -> None:
    p_mkt = f"{CACHE_DIR}/bj30_mkt_share.npy"
    p_stk = f"{V2_ALT_DIR}/f5_bj_amt_share_t1.npy"
    if os.path.exists(p_mkt) and os.path.exists(p_stk):
        print("[step1] BJ share matrices already cached.", flush=True)
        return
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    amt = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[i0:]
    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[i0:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    bj_m = (bt == 2)

    tot_amt_yi = np.nansum(np.where(ht, amt, 0.0), axis=1) / 1e8
    bj_amt_yi = np.nansum(np.where(ht[:, bj_m], amt[:, bj_m], 0.0), axis=1) / 1e8
    bj_mkt_share = (bj_amt_yi / np.maximum(tot_amt_yi, 1.0)).astype(np.float32)
    np.save(p_mkt, bj_mkt_share)

    # Stock-level BJ turnover share (100% covered through 2026-11-26 including BSE patch!)
    stk_bj_sh = np.full((T_e, N), np.nan, dtype=np.float32)
    bj_amt_mat = np.where(ht[:, bj_m], amt[:, bj_m] / np.float32(1e8), np.nan)
    denom = np.maximum(bj_amt_yi[:, None], np.float32(0.1))
    stk_bj_sh[:, bj_m] = np.where(bj_amt_yi[:, None] > 0.05, bj_amt_mat / denom, np.nan).astype(np.float32)
    np.save(p_stk, stk_bj_sh)
    del stk_bj_sh, bj_amt_mat
    gc.collect()
    check_mem("BJ share matrices")


def extract_astock2_alt_matrices(meta: dict) -> None:
    """
    Extract all target astock2 2B alt aces onto (2891 x 5828) float32 grids:
    - Long (2015-2026) from inst_alt_factors_long_2015_2026_pit.parquet
    - 500 (2021-2026) from inst_alt_factors_500_pit.parquet
    """
    long_cols = [
        "f3_insur_cnt", "f3_insur_rat", "f3_ss_cnt", "f3_ss_rat", "f3_hk_rat",
        "f3_top10_det_covered", "f6_p3_days_since_red", "f6_p3_is_red_active_60d",
    ]
    short_cols = [
        "f4_xq_cnt_60d", "f4_xq_cnt_20d", "f4_xq_cov_flag",
        "f2_pp_ind_net_score_60d", "f1_ir_prosperity_ind_rank_60d",
        "f5_etf_all_concept_cnt_t1", "f3_lhb_lhasa_share_20d",
        "f3_esop_flag", "f3_top10_free_qoq",
    ]

    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    codes = meta["codes_2b"]
    c_ord = np.argsort(codes)
    c_sorted = codes[c_ord]

    def _stream_extract(parq_path: str, cols: list[str], tag: str):
        need = [c for c in cols if not os.path.exists(f"{V2_ALT_DIR}/{c}.npy")]
        if not need:
            print(f"[step1] {tag} alt cols already cached ({len(cols)} cols).", flush=True)
            return
        t0 = time.time()
        pf = pq.ParquetFile(parq_path)
        avail = [c for c in need if c in pf.schema_arrow.names]
        for c0 in range(0, len(avail), 6):
            batch_cols = avail[c0 : c0 + 6]
            mats = {c: np.full((T_e, N), np.nan, dtype=np.float32) for c in batch_cols}
            for b in pf.iter_batches(batch_size=300_000, columns=["dt", "c6"] + batch_cols):
                df = b.to_pandas()
                da = df["dt"].astype(str).str.slice(0, 10).to_numpy(dtype="<U10")
                ca = df["c6"].astype(str).str.zfill(6).to_numpy(dtype="<U6")
                ri = np.searchsorted(dates_ev, da)
                cp = np.searchsorted(c_sorted, ca)
                ok = (ri < T_e) & (cp < N) & (dates_ev[np.minimum(ri, T_e - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
                if ok.any():
                    r_i = ri[ok].astype(np.int32)
                    c_i = c_ord[cp[ok]].astype(np.int32)
                    for col in batch_cols:
                        mats[col][r_i, c_i] = df[col].to_numpy(dtype=np.float32)[ok]
                del df, da, ca
                pa.default_memory_pool().release_unused()
            for col in batch_cols:
                np.save(f"{V2_ALT_DIR}/{col}.npy", mats[col])
            del mats
            gc.collect()
            check_mem(f"{tag} batch {c0}..{c0+len(batch_cols)}")
        print(f"[step1] Extracted {len(avail)} {tag} cols in {time.time()-t0:.1f}s", flush=True)

    _stream_extract(ALT_LONG_PARQ, long_cols, "ALT_LONG")
    _stream_extract(ALT_500_PARQ, short_cols, "ALT_500")


def main():
    t0 = time.time()
    meta = get_grid_meta()
    build_profitability_and_turnaround(meta)
    build_bj_matrices(meta)
    extract_astock2_alt_matrices(meta)
    print(f"[step1 COMPLETE] All V2 caches ready in {time.time()-t0:.1f}s | RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_p2b_masks.py: Pass 2B - tradable_T, buyable_T1, and ret_fwd_{10,20,40,60} (RSS < 1.0 GB)."""
from __future__ import annotations
import os, sys, gc, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import check_mem

BSE_LAUNCH, CHINEXT_20CM_DATE, ST_10CM_DATE = "2021-11-15", "2020-08-24", "2026-07-06"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    args = ap.parse_args()
    t0, rdir = time.time(), args.raw_dir

    dates = np.load(f"{rdir}/dates.npy")
    tickers = np.load(f"{rdir}/tickers.npy")
    bt = np.load(f"{rdir}/board_type.npy")
    tk_src = np.load(f"{rdir}/source_db.npy")
    T, N = len(dates), len(tickers)

    ht = np.load(f"{rdir}/has_trade.npy")
    is_st = np.load(f"{rdir}/is_st.npy")
    dl = np.load(f"{rdir}/days_listed.npy")
    cl_r = np.load(f"{rdir}/close_raw.npy")
    ac = np.load(f"{rdir}/adj_close.npy")
    qf = np.load(f"{rdir}/qfq_factor.npy")

    ac_ff = pd.DataFrame(np.where(ht, ac, np.nan)).ffill().values
    prev_ac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    del ac_ff, ac; gc.collect()

    lim = np.full((T, N), 0.10, dtype=np.float32)
    i20, ist, ibse = int(np.searchsorted(dates, CHINEXT_20CM_DATE)), int(np.searchsorted(dates, ST_10CM_DATE)), int(np.searchsorted(dates, BSE_LAUNCH))
    lim[:, np.array([str(t).startswith(("688", "689")) for t in tickers])] = 0.20
    if i20 < T: lim[i20:, np.array([str(t).startswith(("300", "301")) for t in tickers])] = 0.20
    lim[:, bt == 2] = 0.30
    if ist > 0: lim[:min(ist, T)] = np.where((bt[None, :] == 0) & is_st[:min(ist, T)], 0.05, lim[:min(ist, T)])
    prev_ref = prev_ac * qf
    zt_px, dt_px = np.round(prev_ref * (1.0 + lim), 2), np.round(prev_ref * (1.0 - lim), 2)
    del prev_ac, prev_ref, lim, qf; gc.collect()

    bse_ok = np.ones((T, N), dtype=bool)
    if ibse > 0: bse_ok[:min(ibse, T), bt == 2] = False
    trad = ht & (~is_st) & (dl >= 60) & bse_ok & (cl_r >= 1.2)
    np.save(f"{rdir}/tradable_T.npy", trad)
    del is_st, dl, cl_r, bse_ok; gc.collect()

    op = np.load(f"{rdir}/open_raw.npy")
    hi = np.load(f"{rdir}/high_raw.npy")
    lo = np.load(f"{rdir}/low_raw.npy")
    op_zt = np.zeros((T, N), dtype=bool); yz_dn = np.zeros((T, N), dtype=bool); ht_n = np.zeros((T, N), dtype=bool)
    op_zt[:-1] = op[1:] >= (zt_px[1:] - 0.01)
    yz_dn[:-1] = (op[1:] <= dt_px[1:] + 0.01) & (lo[1:] >= hi[1:] - 0.005)
    ht_n[:-1] = ht[1:]
    buy = trad & ht_n & (~op_zt) & (~yz_dn)
    np.save(f"{rdir}/buyable_T1.npy", buy)
    del trad, op, hi, lo, op_zt, yz_dn, ht_n, zt_px, dt_px; gc.collect()

    ac = np.load(f"{rdir}/adj_close.npy")
    ao = np.load(f"{rdir}/adj_open.npy")
    exit_m = pd.DataFrame(np.where(ht, ac, np.nan)).bfill().values.astype(np.float32)
    del ac
    for j in range(N):
        nz = np.flatnonzero(ht[:, j]); lv = nz[-1] if len(nz) > 0 else -1
        if lv < 0: exit_m[:, j] = np.nan
        elif lv < T - 1: exit_m[lv + 1:, j] = exit_m[lv, j] if tk_src[j] == 1 else np.nan
    ao_next = np.full((T, N), np.nan, dtype=np.float32)
    ao_next[:-1] = np.where(buy[:-1], ao[1:], np.nan)
    del buy, ao, ht; gc.collect()

    for H in (10, 20, 40, 60):
        rf = np.full((T, N), np.nan, dtype=np.float32)
        if H + 1 < T:
            with np.errstate(divide="ignore", invalid="ignore"):
                rf[:T - H - 1] = exit_m[H + 1:] / ao_next[:T - H - 1] - 1.0
        np.save(f"{rdir}/ret_fwd_{H}.npy", rf); del rf
    check_mem("step0_p2b_masks")
    print(f"[step0_p2b DONE] elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

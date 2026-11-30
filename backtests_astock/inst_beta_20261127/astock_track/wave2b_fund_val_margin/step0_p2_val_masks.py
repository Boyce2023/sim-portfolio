#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_p2_val_masks.py: Pass 2 - Valuation + exact isST==0 + BSE backfill + buyable_T1 + fwd returns."""
from __future__ import annotations
import os, sys, gc, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1); pa.set_io_thread_count(1)
try: pa.set_memory_pool(pa.system_memory_pool())
except Exception: pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import DATA, check_mem

BSE_LAUNCH, CHINEXT_20CM_DATE, ST_10CM_DATE = "2021-11-15", "2020-08-24", "2026-07-06"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--raw-dir", required=True)
    args = ap.parse_args()
    t0, rdir, cutoff = time.time(), args.raw_dir, args.cutoff

    dates = np.load(f"{rdir}/dates.npy")
    tickers = np.load(f"{rdir}/tickers.npy")
    bt = np.load(f"{rdir}/board_type.npy")
    tk_src = np.load(f"{rdir}/source_db.npy")
    T, N = len(dates), len(tickers)
    dt_i = {str(d): i for i, d in enumerate(dates)}
    c6_j = {str(t)[:6]: j for j, t in enumerate(tickers)}

    # Stream valuation & isST in 2 groups (keeps RSS < 800 MB)
    is_st = np.zeros((T, N), dtype=bool)
    tmv = np.full((T, N), np.nan, dtype=np.float32)
    fmv = np.full((T, N), np.nan, dtype=np.float32)
    pe = np.full((T, N), np.nan, dtype=np.float32)
    pb = np.full((T, N), np.nan, dtype=np.float32)
    ps = np.full((T, N), np.nan, dtype=np.float32)
    pcf = np.full((T, N), np.nan, dtype=np.float32)
    pe_p = np.full((T, N), np.nan, dtype=np.float32)

    cols = ["date", "code", "isST", "total_mv_yi", "float_mv_yi", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "peTTM_pit"]
    for b in pq.ParquetFile(f"{DATA}/a_valuation_isst_pit_2015_2026.parquet").iter_batches(batch_size=350_000, columns=cols):
        df = b.to_pandas()
        df = df[df["date"] <= cutoff]
        if df.empty: continue
        ri = df["date"].map(dt_i); ci = df["code"].map(c6_j)
        ok = ri.notna() & ci.notna()
        if not ok.any(): continue
        r_i, c_i = ri[ok].to_numpy(np.int32), ci[ok].to_numpy(np.int32)
        is_st[r_i, c_i] = (df.loc[ok, "isST"].to_numpy(np.int8) == 1)
        tmv[r_i, c_i] = df.loc[ok, "total_mv_yi"].to_numpy(np.float32)
        fmv[r_i, c_i] = df.loc[ok, "float_mv_yi"].to_numpy(np.float32)
        pe[r_i, c_i] = df.loc[ok, "peTTM"].to_numpy(np.float32)
        pb[r_i, c_i] = df.loc[ok, "pbMRQ"].to_numpy(np.float32)
        ps[r_i, c_i] = df.loc[ok, "psTTM"].to_numpy(np.float32)
        pcf[r_i, c_i] = df.loc[ok, "pcfNcfTTM"].to_numpy(np.float32)
        pe_p[r_i, c_i] = df.loc[ok, "peTTM_pit"].to_numpy(np.float32)
        del df; pa.default_memory_pool().release_unused()
    gc.collect()

    # Backfill BSE (board_type == 2) MV & PIT valuations from 3-statements
    cl_r = np.load(f"{rdir}/close_raw.npy", mmap_mode="r")
    osh_r = np.load(f"{rdir}/oshare.npy", mmap_mode="r")
    bj_cols = np.flatnonzero(bt == 2)
    if len(bj_cols) > 0:
        bj_c6 = {str(tickers[j])[:6]: j for j in bj_cols}
        ts = pd.read_parquet(f"{DATA}/a_three_statements_pit_2015_2026.parquet",
            columns=["code", "report_date", "NOTICE_DATE", "TOTAL_SHARES_PIT", "TOTAL_PARENT_EQUITY",
                     "OPERATE_INCOME", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "NETCASH_OPERATE"])
        ts = ts[ts["code"].isin(bj_c6.keys()) & (ts["NOTICE_DATE"] <= cutoff)].copy()
        if not ts.empty:
            ts["rev_ytd"] = ts["OPERATE_INCOME"].where(ts["OPERATE_INCOME"] > 0, ts["TOTAL_OPERATE_INCOME"])
            q51 = [f"{y}-{md}" for y in range(2014, 2027) for md in ("03-31", "06-30", "09-30", "12-31")]
            qm = {q: i for i, q in enumerate(q51)}
            ts["_qi"] = ts["report_date"].map(qm).astype(np.int32)
            ts["_qn"] = ts["report_date"].str[5:].map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}).astype(np.int8)
            base = ts[["code", "_qi", "PARENT_NETPROFIT", "rev_ytd", "NETCASH_OPERATE"]].rename(
                columns={"PARENT_NETPROFIT": "_np", "rev_ytd": "_rv", "NETCASH_OPERATE": "_oc"})
            p4 = base.copy(); p4["_qi"] += 4; p4 = p4.rename(columns={"_np": "_np4", "_rv": "_rv4", "_oc": "_oc4"})
            ts["_fy_qi"] = ts["_qi"] - ts["_qn"]
            fy = base.rename(columns={"_qi": "_fy_qi", "_np": "_npf", "_rv": "_rvf", "_oc": "_ocf"})
            ts = ts.merge(p4, on=["code", "_qi"], how="left").merge(fy, on=["code", "_fy_qi"], how="left")
            isfy = ts["_qn"] == 4; sc = 4.0 / np.maximum(ts["_qn"], 1)
            ts["np_ttm"] = np.where(isfy, ts["PARENT_NETPROFIT"], np.where(ts["_npf"].notna() & ts["_np4"].notna(), ts["PARENT_NETPROFIT"] + ts["_npf"] - ts["_np4"], ts["PARENT_NETPROFIT"] * sc))
            ts["rv_ttm"] = np.where(isfy, ts["rev_ytd"], np.where(ts["_rvf"].notna() & ts["_rv4"].notna(), ts["rev_ytd"] + ts["_rvf"] - ts["_rv4"], ts["rev_ytd"] * sc))
            ts["oc_ttm"] = np.where(isfy, ts["NETCASH_OPERATE"], np.where(ts["_ocf"].notna() & ts["_oc4"].notna(), ts["NETCASH_OPERATE"] + ts["_ocf"] - ts["_oc4"], ts["NETCASH_OPERATE"] * sc))
            ts["ai"] = np.searchsorted(dates, ts["NOTICE_DATE"].to_numpy(dtype="<U10"), side="right")
            ts = ts[ts["ai"] < T].sort_values(["code", "ai", "report_date"]).drop_duplicates(["code", "ai"], keep="last")
            for c6, g in ts.groupby("code"):
                j = bj_c6[c6]; clj = cl_r[:, j].astype(np.float64); oshj = osh_r[:, j].astype(np.float64)
                tsh = np.full(T, np.nan); eqv = np.full(T, np.nan); npv = np.full(T, np.nan); rvv = np.full(T, np.nan); ocv = np.full(T, np.nan)
                for r in g.itertuples(index=False):
                    a = int(r.ai)
                    if pd.notna(r.TOTAL_SHARES_PIT): tsh[a:] = r.TOTAL_SHARES_PIT
                    if pd.notna(r.TOTAL_PARENT_EQUITY): eqv[a:] = r.TOTAL_PARENT_EQUITY
                    if pd.notna(r.np_ttm): npv[a:] = r.np_ttm
                    if pd.notna(r.rv_ttm): rvv[a:] = r.rv_ttm
                    if pd.notna(r.oc_ttm): ocv[a:] = r.oc_ttm
                eff = np.where(np.isfinite(tsh) & (tsh > 0), tsh, oshj)
                my = clj * eff
                fmv[:, j] = np.where((clj * oshj) > 0, (clj * oshj) / 1e8, np.nan).astype(np.float32)
                tmv[:, j] = np.where(my > 0, my / 1e8, np.nan).astype(np.float32)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pe[:, j] = np.where(np.isfinite(my) & np.isfinite(npv) & (npv != 0), my / npv, np.nan).astype(np.float32)
                    pe_p[:, j] = pe[:, j]
                    pb[:, j] = np.where(np.isfinite(my) & np.isfinite(eqv) & (eqv != 0), my / eqv, np.nan).astype(np.float32)
                    ps[:, j] = np.where(np.isfinite(my) & np.isfinite(rvv) & (rvv > 0), my / rvv, np.nan).astype(np.float32)
                    pcf[:, j] = np.where(np.isfinite(my) & np.isfinite(ocv) & (ocv != 0), my / ocv, np.nan).astype(np.float32)
        del ts; gc.collect()

    np.save(f"{rdir}/is_st.npy", is_st); np.save(f"{rdir}/total_mv_yi.npy", tmv); np.save(f"{rdir}/float_mv_yi.npy", fmv)
    np.save(f"{rdir}/peTTM.npy", pe); np.save(f"{rdir}/pbMRQ.npy", pb); np.save(f"{rdir}/psTTM.npy", ps)
    np.save(f"{rdir}/pcfNcfTTM.npy", pcf); np.save(f"{rdir}/peTTM_pit.npy", pe_p)
    del tmv, fmv, pe, pb, ps, pcf, pe_p; gc.collect()

    # Build tradable_T, buyable_T1, ret_fwd_{10,20,40,60}
    ht = np.load(f"{rdir}/has_trade.npy", mmap_mode="r")
    dl = np.load(f"{rdir}/days_listed.npy", mmap_mode="r")
    op = np.load(f"{rdir}/open_raw.npy", mmap_mode="r")
    hi = np.load(f"{rdir}/high_raw.npy", mmap_mode="r")
    lo = np.load(f"{rdir}/low_raw.npy", mmap_mode="r")
    qf = np.load(f"{rdir}/qfq_factor.npy", mmap_mode="r")
    ac = np.load(f"{rdir}/adj_close.npy", mmap_mode="r")
    ao = np.load(f"{rdir}/adj_open.npy", mmap_mode="r")

    ac_ff = pd.DataFrame(np.where(ht, ac, np.nan)).ffill().values
    prev_ac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    lim = np.full((T, N), 0.10, dtype=np.float32)
    i20, ist, ibse = int(np.searchsorted(dates, CHINEXT_20CM_DATE)), int(np.searchsorted(dates, ST_10CM_DATE)), int(np.searchsorted(dates, BSE_LAUNCH))
    lim[:, np.array([str(t).startswith(("688", "689")) for t in tickers])] = 0.20
    if i20 < T: lim[i20:, np.array([str(t).startswith(("300", "301")) for t in tickers])] = 0.20
    lim[:, bt == 2] = 0.30
    if ist > 0: lim[:min(ist, T)] = np.where((bt[None, :] == 0) & is_st[:min(ist, T)], 0.05, lim[:min(ist, T)])
    prev_ref = prev_ac * qf
    zt_px, dt_px = np.round(prev_ref * (1.0 + lim), 2), np.round(prev_ref * (1.0 - lim), 2)
    bse_ok = np.ones((T, N), dtype=bool)
    if ibse > 0: bse_ok[:min(ibse, T), bt == 2] = False
    trad = np.array(ht) & (~is_st) & (np.array(dl) >= 60) & bse_ok & (np.array(cl_r) >= 1.2)
    np.save(f"{rdir}/tradable_T.npy", trad)
    del ac_ff, prev_ac, lim, prev_ref, is_st; gc.collect()

    op_zt = np.zeros((T, N), dtype=bool); yz_dn = np.zeros((T, N), dtype=bool); ht_n = np.zeros((T, N), dtype=bool)
    op_zt[:-1] = np.array(op[1:]) >= (zt_px[1:] - 0.01)
    yz_dn[:-1] = (np.array(op[1:]) <= dt_px[1:] + 0.01) & (np.array(lo[1:]) >= np.array(hi[1:]) - 0.005)
    ht_n[:-1] = np.array(ht[1:])
    buy = trad & ht_n & (~op_zt) & (~yz_dn)
    np.save(f"{rdir}/buyable_T1.npy", buy)
    del trad, op_zt, yz_dn, ht_n, zt_px, dt_px; gc.collect()

    exit_m = pd.DataFrame(np.where(ht, ac, np.nan)).bfill().values.astype(np.float32)
    ht_a = np.array(ht)
    for j in range(N):
        nz = np.flatnonzero(ht_a[:, j]); lv = nz[-1] if len(nz) > 0 else -1
        if lv < 0: exit_m[:, j] = np.nan
        elif lv < T - 1: exit_m[lv + 1:, j] = exit_m[lv, j] if tk_src[j] == 1 else np.nan
    ao_next = np.full((T, N), np.nan, dtype=np.float32)
    ao_next[:-1] = np.where(buy[:-1], ao[1:], np.nan)
    for H in (10, 20, 40, 60):
        rf = np.full((T, N), np.nan, dtype=np.float32)
        if H + 1 < T:
            with np.errstate(divide="ignore", invalid="ignore"):
                rf[:T - H - 1] = exit_m[H + 1:] / ao_next[:T - H - 1] - 1.0
        np.save(f"{rdir}/ret_fwd_{H}.npy", rf); del rf
    check_mem("step0_p2_val_masks")
    print(f"[step0_p2 DONE] elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

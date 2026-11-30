#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_p1_prices.py: Pass 1 - Ultra-low-RSS (<950MB) streaming builder for price DBs."""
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
from common_2b import DATA, PATCH, check_mem

WARMUP_START = "2014-01-01"

def _collect_meta(cutoff: str):
    c_ts, w_ts = pd.Timestamp(cutoff), pd.Timestamp(WARMUP_START)
    cal_set, tk_src, pre_cnt, first_dt = set(), {}, {}, {}
    srcs = [(f"{DATA}/cn_hk_price_db/a_daily.parquet", 0), (f"{DATA}/cn_hk_price_db/a_delisted_daily.parquet", 1),
            (f"{DATA}/cn_hk_price_db/bj_daily.parquet", 2)]
    if cutoff >= "2026-09-09":
        srcs.append((f"{PATCH}/bj_daily_patch_20260909_20261126.parquet", 2))
    for fp, sid in srcs:
        for b in pq.ParquetFile(fp).iter_batches(batch_size=200_000, columns=["date", "ticker"]):
            df = b.to_pandas()
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df[df["date"] <= c_ts]
            if df.empty: continue
            for tk in df["ticker"].unique(): tk_src.setdefault(str(tk), sid)
            if sid in (0, 1):
                w = df.loc[df["date"] >= w_ts, "date"].unique()
                for d in w: cal_set.add(pd.Timestamp(d).strftime("%Y-%m-%d"))
            pre = df[df["date"] < w_ts]
            if not pre.empty:
                for tk, cnt in pre["ticker"].value_counts().items():
                    pre_cnt[str(tk)] = pre_cnt.get(str(tk), 0) + int(cnt)
            for tk, mdt in df.groupby("ticker")["date"].min().items():
                s, ds = str(tk), pd.Timestamp(mdt).strftime("%Y-%m-%d")
                if s not in first_dt or ds < first_dt[s]: first_dt[s] = ds
            del df
        pa.default_memory_pool().release_unused(); gc.collect()
    return sorted(cal_set), sorted(tk_src.keys()), tk_src, pre_cnt, first_dt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--raw-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.raw_dir, exist_ok=True)
    t0, rdir = time.time(), args.raw_dir
    dates, tickers, tk_src_map, pre_cnt, first_dt = _collect_meta(args.cutoff)
    T, N = len(dates), len(tickers)
    dt_i = {d: i for i, d in enumerate(dates)}
    tk_j = {t: j for j, t in enumerate(tickers)}
    tk_src = np.array([tk_src_map[t] for t in tickers], dtype=np.int8)
    bt = np.zeros(N, dtype=np.int8)
    for j, t in enumerate(tickers):
        if tk_src[j] == 2 or t.startswith(("920", "83", "87", "43")): bt[j] = 2
        elif t.startswith(("300", "301", "688", "689")): bt[j] = 1
    np.save(f"{rdir}/dates.npy", np.array(dates, dtype="<U10"))
    np.save(f"{rdir}/tickers.npy", np.array(tickers, dtype="<U12"))
    np.save(f"{rdir}/codes.npy", np.array([t[:6] for t in tickers], dtype="<U6"))
    np.save(f"{rdir}/source_db.npy", tk_src)
    np.save(f"{rdir}/board_type.npy", bt)

    bj_q0909 = {}
    bjp_p = f"{PATCH}/bj_daily_patch_20260909_20261126.parquet"
    if args.cutoff >= "2026-09-09" and os.path.exists(bjp_p):
        bjp = pd.read_parquet(bjp_p, columns=["date", "ticker", "qfq_factor"]).sort_values(["ticker", "date"]).drop_duplicates("ticker")
        bj_q0909 = {str(tk): (float(q) if pd.notna(q) and q > 0 else 1.0) for tk, q in zip(bjp["ticker"], bjp["qfq_factor"])}
        del bjp

    c_ts, w_ts = pd.Timestamp(args.cutoff), pd.Timestamp(WARMUP_START)
    ad = pd.read_parquet(f"{DATA}/cn_hk_price_db/a_delisted_daily.parquet",
                         columns=["date", "ticker", "open", "high", "low", "close", "volume", "amount", "oshare", "qfq_factor"])
    ad["date"] = pd.to_datetime(ad["date"]).dt.normalize()
    ad = ad[(ad["date"] >= w_ts) & (ad["date"] <= c_ts)].sort_values(["ticker", "date"]).reset_index(drop=True)
    if not ad.empty:
        os_ff = ad.groupby("ticker")["oshare"].ffill()
        pr = ad["close"] / ad.groupby("ticker")["close"].shift(1)
        osr = os_ff / ad.groupby("ticker")["oshare"].shift(1)
        mc = pr * osr
        s1 = (osr > 1.15) & (pr < 0.88) & (mc > 0.75) & (mc < 1.30)
        s2 = (ad["volume"].fillna(0) == 0) & (pr < 0.85) & (~s1)
        sf = np.ones(len(ad), dtype=np.float64); sf[s1.values] = osr[s1].values; sf[s2.values] = (1.0 / pr[s2]).values
        ad["_sf"] = sf; ad["_rc"] = ad.iloc[::-1].groupby("ticker")["_sf"].cumprod().iloc[::-1]
        ad["qfq_factor"] = ad.groupby("ticker")["_rc"].shift(-1).fillna(1.0)
        ad.drop(columns=["_sf", "_rc"], inplace=True)

    def _iter_dfs(cols):
        for batch in pq.ParquetFile(f"{DATA}/cn_hk_price_db/a_daily.parquet").iter_batches(batch_size=180_000, columns=cols):
            d = batch.to_pandas(); d["date"] = pd.to_datetime(d["date"]).dt.normalize()
            d = d[(d["date"] >= w_ts) & (d["date"] <= c_ts)]
            if not d.empty: yield d, False
            del d; pa.default_memory_pool().release_unused()
        if not ad.empty: yield ad[cols], False
        bj = pd.read_parquet(f"{DATA}/cn_hk_price_db/bj_daily.parquet", columns=cols)
        bj["date"] = pd.to_datetime(bj["date"]).dt.normalize()
        bj = bj[(bj["date"] >= w_ts) & (bj["date"] <= c_ts)]
        if not bj.empty: yield bj, False
        del bj
        if args.cutoff >= "2026-09-09" and os.path.exists(bjp_p):
            bp = pd.read_parquet(bjp_p, columns=cols)
            bp["date"] = pd.to_datetime(bp["date"]).dt.normalize()
            bp = bp[(bp["date"] >= pd.Timestamp("2026-09-09")) & (bp["date"] <= c_ts)]
            if not bp.empty: yield bp, True
            del bp

    # Pass A1: close, open, qfq -> save close_raw, open_raw, qfq_factor, adj_open, adj_close, ret_{1,5,10,20}d
    cl = np.full((T, N), np.nan, dtype=np.float32)
    op = np.full((T, N), np.nan, dtype=np.float32)
    qfm = np.full((T, N), np.nan, dtype=np.float32)
    for d, is_bp in _iter_dfs(["date", "ticker", "open", "close", "qfq_factor"]):
        ri = d["date"].dt.strftime("%Y-%m-%d").map(dt_i); ci = d["ticker"].map(tk_j)
        ok = ri.notna() & ci.notna()
        if not ok.any(): continue
        r_i, c_i = ri[ok].to_numpy(np.int32), ci[ok].to_numpy(np.int32)
        qf = pd.to_numeric(d.loc[ok, "qfq_factor"], errors="coerce").fillna(1.0).to_numpy(np.float64)
        qf = np.where(qf > 0, qf, 1.0)
        if is_bp: qf = qf / d.loc[ok, "ticker"].map(bj_q0909).fillna(1.0).to_numpy(np.float64)
        cl[r_i, c_i] = pd.to_numeric(d.loc[ok, "close"], errors="coerce").to_numpy(np.float32)
        op[r_i, c_i] = pd.to_numeric(d.loc[ok, "open"], errors="coerce").to_numpy(np.float32)
        qfm[r_i, c_i] = qf.astype(np.float32)
    np.save(f"{rdir}/close_raw.npy", cl); np.save(f"{rdir}/open_raw.npy", op); np.save(f"{rdir}/qfq_factor.npy", qfm)
    q64 = np.where(qfm > 0, qfm, 1.0).astype(np.float64)
    np.save(f"{rdir}/adj_open.npy", (op.astype(np.float64) / q64).astype(np.float32)); del op
    ac64 = cl.astype(np.float64) / q64
    np.save(f"{rdir}/adj_close.npy", ac64.astype(np.float32))
    del cl, qfm, q64; gc.collect()

    # Pass A2: high, low
    hi = np.full((T, N), np.nan, dtype=np.float32); lo = np.full((T, N), np.nan, dtype=np.float32)
    for d, _ in _iter_dfs(["date", "ticker", "high", "low"]):
        ri = d["date"].dt.strftime("%Y-%m-%d").map(dt_i); ci = d["ticker"].map(tk_j)
        ok = ri.notna() & ci.notna()
        if not ok.any(): continue
        r_i, c_i = ri[ok].to_numpy(np.int32), ci[ok].to_numpy(np.int32)
        hi[r_i, c_i] = pd.to_numeric(d.loc[ok, "high"], errors="coerce").to_numpy(np.float32)
        lo[r_i, c_i] = pd.to_numeric(d.loc[ok, "low"], errors="coerce").to_numpy(np.float32)
    np.save(f"{rdir}/high_raw.npy", hi); np.save(f"{rdir}/low_raw.npy", lo)
    del hi, lo; gc.collect()

    # Pass B: volume, amount, oshare
    vol = np.zeros((T, N), dtype=np.float32); amt = np.zeros((T, N), dtype=np.float32); osh = np.full((T, N), np.nan, dtype=np.float32)
    for d, _ in _iter_dfs(["date", "ticker", "volume", "amount", "oshare"]):
        ri = d["date"].dt.strftime("%Y-%m-%d").map(dt_i); ci = d["ticker"].map(tk_j)
        ok = ri.notna() & ci.notna()
        if not ok.any(): continue
        r_i, c_i = ri[ok].to_numpy(np.int32), ci[ok].to_numpy(np.int32)
        vol[r_i, c_i] = pd.to_numeric(d.loc[ok, "volume"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        amt[r_i, c_i] = pd.to_numeric(d.loc[ok, "amount"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        osh[r_i, c_i] = pd.to_numeric(d.loc[ok, "oshare"], errors="coerce").to_numpy(np.float32)
    del ad; gc.collect()
    osh = pd.DataFrame(osh).ffill().values.astype(np.float32)
    np.save(f"{rdir}/oshare.npy", osh); np.save(f"{rdir}/amount.npy", amt); del osh; gc.collect()

    cl_r = np.load(f"{rdir}/close_raw.npy", mmap_mode="r"); op_r = np.load(f"{rdir}/open_raw.npy", mmap_mode="r")
    ht = (vol > 0) & (amt > 0) & (op_r > 0) & (cl_r > 0)
    np.save(f"{rdir}/has_trade.npy", ht)
    dl = np.cumsum((np.isfinite(cl_r) & (cl_r > 0)).astype(np.int32), axis=0) + np.array([pre_cnt.get(t, 0) for t in tickers], dtype=np.int32)[None, :]
    for j, t in enumerate(tickers):
        if tk_src[j] == 1 and first_dt.get(t, "9999") <= "2015-01-15": dl[:, j] += 250
    np.save(f"{rdir}/days_listed.npy", dl)
    del vol, dl, cl_r, op_r; gc.collect()

    amt_tr = np.where(ht, amt, np.nan); del amt
    np.save(f"{rdir}/amt20.npy", pd.DataFrame(amt_tr).rolling(20, min_periods=10).mean().values.astype(np.float32))
    np.save(f"{rdir}/amt5.npy", pd.DataFrame(amt_tr).rolling(5, min_periods=3).mean().values.astype(np.float32))
    del amt_tr; gc.collect()

    ac_ff = pd.DataFrame(np.where(ht, ac64, np.nan)).ffill().values
    for lag in (1, 5, 10, 20):
        prv = np.full((T, N), np.nan, dtype=np.float64); prv[lag:] = ac_ff[:-lag]
        with np.errstate(divide="ignore", invalid="ignore"):
            rv = np.where(ht & (prv > 0), ac64 / prv - 1.0, np.nan).astype(np.float32)
        np.save(f"{rdir}/ret_{lag}d.npy", rv); del rv, prv
    del ac64, ac_ff, ht; gc.collect()
    check_mem("step0_p1_prices")
    print(f"[step0_p1 DONE] {T}x{N} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

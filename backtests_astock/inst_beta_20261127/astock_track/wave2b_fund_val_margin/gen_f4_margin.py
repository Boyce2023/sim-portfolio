#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f4_margin.py: 42 strictly PIT Margin Trading Leverage factors (2-pass ultra-low RSS < 1.0GB)."""
from __future__ import annotations
import os, sys, gc, json, time, argparse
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
from common_2b import DATA, get_eval_slice, cs_rank_pct, within_sw_rank_pct, register_factors, check_mem

def _load_margin_cols(cutoff: str, dates_all: np.ndarray, codes: np.ndarray, cols: list[str]) -> dict[str, np.ndarray]:
    T_all, N = len(dates_all), len(codes)
    c_ord = np.argsort(codes); c_sorted = codes[c_ord]
    mats = {c: np.full((T_all, N), np.nan, dtype=np.float32) for c in cols}
    for b in pq.ParquetFile(f"{DATA}/a_margin_pit_2015_2026.parquet").iter_batches(batch_size=250_000, columns=["pit_avail_date", "code"] + cols):
        df = b.to_pandas(); df = df[df["pit_avail_date"] <= cutoff]
        if df.empty: continue
        da = df["pit_avail_date"].to_numpy(dtype="<U10"); ca = df["code"].to_numpy(dtype="<U6")
        ri = np.searchsorted(dates_all, da); cp = np.searchsorted(c_sorted, ca)
        ok = (ri < T_all) & (cp < N) & (dates_all[np.minimum(ri, T_all - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
        if ok.any():
            r_i = ri[ok].astype(np.int32); c_i = c_ord[cp[ok]].astype(np.int32)
            for c in cols: mats[c][r_i, c_i] = df[c].to_numpy(np.float32)[ok]
        del df, da, ca; pa.default_memory_pool().release_unused()
    gc.collect()
    return mats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir = time.time(), args.mmap_dir
    rdir, fdir = f"{mdir}/raw", f"{mdir}/factors"
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    N = len(codes)

    items = []
    def _save(k, arr):
        np.save(f"{fdir}/{k}.npy", np.asarray(arr, dtype=np.float32))
        items.append({"factor": k, "kind": "margin"})

    # Pass 1: Balance variables (rzye, rqye, rzyezb)
    m1 = _load_margin_cols(args.cutoff, dates_all, codes, ["rzye", "rqye", "rzyezb"])
    rzye_ff = pd.DataFrame(m1.pop("rzye")).ffill(limit=3).values.astype(np.float32)
    rqye_ff = pd.DataFrame(m1.pop("rqye")).ffill(limit=3).values.astype(np.float32)
    zb = pd.DataFrame(m1.pop("rzyezb")).ffill(limit=3).values[i0:].astype(np.float32)
    del m1; gc.collect()

    _save("f4_rzye_ratio_fmv", zb)
    _save("f4_rzye_log", np.log1p(np.maximum(rzye_ff[i0:], 0.0) / 1e8))
    with np.errstate(divide="ignore", invalid="ignore"):
        _save("f4_rz_rq_ratio", np.where(np.isfinite(rzye_ff[i0:]), np.log1p(np.maximum(rzye_ff[i0:], 0.0) / np.maximum(rqye_ff[i0:], 1e5)), np.nan))
        _save("f4_rqye_ratio_rzye_neg", np.where(rzye_ff[i0:] > 1e6, -np.clip(np.nan_to_num(rqye_ff[i0:], nan=0.0) / rzye_ff[i0:], 0.0, 0.5), np.nan))
    del rqye_ff
    _save("f4_rz_overheat_crowd_neg", np.where(np.isfinite(zb), -np.where(zb > 8.0, np.clip(zb - 8.0, 0.0, 25.0), 0.0), np.nan))

    for w in (5, 10, 20, 60):
        p = np.full((T_all, N), np.nan, dtype=np.float32); p[w:] = rzye_ff[:-w]
        with np.errstate(divide="ignore", invalid="ignore"):
            _save(f"f4_rzye_chg_{w}d", np.where((p > 1e6) & np.isfinite(rzye_ff), np.clip(rzye_ff / p - 1.0, -0.8, 3.0), np.nan)[i0:])
        del p
    r250p = np.full((T_e, N), np.nan, dtype=np.float32); r120m = np.full((T_e, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 1000):
        c1 = min(c0 + 1000, N)
        r250p[:, c0:c1] = pd.DataFrame(rzye_ff[:, c0:c1]).rolling(250, min_periods=60).rank(pct=True).values[i0:].astype(np.float32)
        r120m[:, c0:c1] = pd.DataFrame(rzye_ff[:, c0:c1]).rolling(120, min_periods=40).max().values[i0:].astype(np.float32)
    _save("f4_rzye_250d_pct", r250p); del r250p
    with np.errstate(divide="ignore", invalid="ignore"):
        rzye_hi_ratio = np.where(r120m > 1e6, rzye_ff[i0:] / r120m, np.nan).astype(np.float32)
    del r120m; gc.collect()

    amt = np.load(f"{rdir}/amount.npy")
    amt_lag1 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), amt[:-1]]); del amt
    amt_5 = pd.DataFrame(amt_lag1).rolling(5, min_periods=3).sum().values[i0:].astype(np.float32)
    amt_20_s = pd.DataFrame(amt_lag1).rolling(20, min_periods=10).sum().values[i0:].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        _save("f4_rzye_to_amt20", np.where(amt_20_s > 1e5, np.clip(rzye_ff[i0:] / np.maximum(amt_20_s, 1e6), 0.0, 20.0), np.nan))
    del rzye_ff; gc.collect()

    # Pass 2: Flow variables (rzjme, rzmre)
    m2 = _load_margin_cols(args.cutoff, dates_all, codes, ["rzjme", "rzmre"])
    rzjme = m2.pop("rzjme"); rzmre = m2.pop("rzmre"); del m2

    consec = pd.DataFrame((rzjme > 0).astype(np.float32)).rolling(10, min_periods=5).sum().values[i0:].astype(np.float32)
    _save("f4_rz_consec_net_buy_10d", np.where(np.isfinite(zb), consec, np.nan)); del consec, zb

    fmv = np.load(f"{rdir}/float_mv_yi.npy") * 1e8
    fmv_e = np.vstack([np.full((1, N), np.nan, dtype=np.float32), fmv[:-1]])[i0:]; del fmv
    with np.errstate(divide="ignore", invalid="ignore"):
        _save("f4_rzjme_1d_fmv", np.where(fmv_e > 1e6, np.clip(rzjme[i0:] / fmv_e, -0.05, 0.05), np.nan))
        for w, clp in [(5, 0.1), (10, 0.15), (20, 0.25), (60, 0.4)]:
            s = pd.DataFrame(rzjme).rolling(w, min_periods=max(2, w // 2)).sum().values[i0:].astype(np.float32)
            _save(f"f4_rzjme_{w}d_fmv", np.where(fmv_e > 1e6, np.clip(s / fmv_e, -clp, clp), np.nan))
            if w == 5: _save("f4_rzjme_5d_amt5", np.where(amt_5 > 1e6, np.clip(s / amt_5, -0.3, 0.3), np.nan))
            if w == 20: _save("f4_rzjme_20d_amt20", np.where(amt_20_s > 1e6, np.clip(s / amt_20_s, -0.2, 0.2), np.nan))
            del s
    del rzjme, amt_5, amt_20_s, fmv_e; gc.collect()

    with np.errstate(divide="ignore", invalid="ignore"):
        rzm_sh = np.where((amt_lag1 > 1e5) & np.isfinite(rzmre), np.clip(rzmre / amt_lag1, 0.0, 0.8), np.nan).astype(np.float32)
    del rzmre, amt_lag1; gc.collect()
    _save("f4_rzmre_share_5d", pd.DataFrame(rzm_sh).rolling(5, min_periods=3).mean().values[i0:].astype(np.float32))
    _save("f4_rzmre_share_20d", pd.DataFrame(rzm_sh).rolling(20, min_periods=10).mean().values[i0:].astype(np.float32))
    del rzm_sh; gc.collect()

    ret5 = np.load(f"{rdir}/ret_5d.npy", mmap_mode="r")[i0:]
    ret10 = np.load(f"{rdir}/ret_10d.npy", mmap_mode="r")[i0:]
    ret20 = np.load(f"{rdir}/ret_20d.npy", mmap_mode="r")[i0:]
    trad_e = np.load(f"{rdir}/tradable_T.npy", mmap_mode="r")[i0:].copy()
    sw2_e = np.load(f"{rdir}/sw_l2.npy", mmap_mode="r")[i0:].copy()
    sw3_e = np.load(f"{rdir}/sw_l3.npy", mmap_mode="r")[i0:].copy()
    with open(f"{rdir}/sw_vocab.json", encoding="utf-8") as f: vocab = json.load(f)
    unk2, unk3 = vocab["unk2"], vocab["unk3"]
    surge_d = pd.read_parquet(f"{mdir}/aligned_regimes.parquet")["days_since_surge_start"].fillna(999.0).to_numpy(np.float32)[i0:]

    rz5 = np.load(f"{fdir}/f4_rzjme_5d_fmv.npy"); rz20 = np.load(f"{fdir}/f4_rzjme_20d_fmv.npy")
    rzm5 = np.load(f"{fdir}/f4_rzmre_share_5d.npy")
    _save("f4_rz_accel_5_20", rz5 - rz20 / 4.0)
    _save("f4_rzye_hi_price_div", rzye_hi_ratio - cs_rank_pct(ret20, trad_e))
    _save("f4_rzye_hi_low_ret20", np.where(np.isfinite(rzye_hi_ratio), np.where(rzye_hi_ratio >= 0.98, -np.clip(ret20, -0.3, 0.6), -0.5), np.nan))
    _save("f4_rz_beta_rev_grab_5d", rz5 * (surge_d <= 10.0)[:, None])
    _save("f4_rz_extreme_spike_neg", -(rzm5 * np.clip(ret10, 0.0, 1.0)))
    _save("f4_rz_x_ret_5d", rz5 * np.tanh(ret5 * 10.0))
    _save("f4_rz_stabilize_accum", np.where(np.isfinite(rz20), np.where(np.abs(ret20) < 0.12, rz20, 0.0), np.nan))
    del rzye_hi_ratio, rz5, rz20, rzm5; gc.collect()

    for col in ["f4_rzye_ratio_fmv", "f4_rzjme_5d_fmv", "f4_rzjme_10d_fmv", "f4_rzjme_20d_fmv",
                "f4_rzjme_60d_fmv", "f4_rzye_chg_20d", "f4_rzmre_share_20d", "f4_rzye_hi_price_div"]:
        arr = np.load(f"{fdir}/{col}.npy")
        _save(f"{col}_sw2_pct", within_sw_rank_pct(arr, sw2_e, trad_e, unk2, 4)); del arr
    for col in ["f4_rzye_ratio_fmv", "f4_rzjme_5d_fmv", "f4_rzjme_20d_fmv", "f4_rzye_chg_20d",
                "f4_rzmre_share_20d", "f4_rzye_hi_price_div"]:
        arr = np.load(f"{fdir}/{col}.npy")
        _save(f"{col}_sw3_pct", within_sw_rank_pct(arr, sw3_e, trad_e, unk3, 3)); del arr

    register_factors(f"{mdir}/factor_manifest.json", "F4_Margin_Leverage", items)
    check_mem("gen_f4_margin")
    print(f"[F4 DONE] count={len(items)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_sweep_2b.py: Build parameter perturbation grids (±15% / adjacent windows & thresholds) across families."""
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
from common_2b import DATA, get_eval_slice, check_mem

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir = time.time(), args.mmap_dir
    rdir, fdir, sdir = f"{mdir}/raw", f"{mdir}/factors", f"{mdir}/sweep"
    os.makedirs(sdir, exist_ok=True)
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    N = len(codes)
    dt_i = {str(d): i for i, d in enumerate(dates_all)}
    c6_j = {str(c): j for j, c in enumerate(codes)}
    sw = {}

    # 1. PEG G3 growth floor sweep (1, 3, 5, 10, 15)
    ep_e = np.load(f"{fdir}/f2_ep_ttm.npy", mmap_mode="r")
    dnp_yoy = np.load(f"{fdir}/f1_deduct_np_yoy_q.npy", mmap_mode="r") * 100.0
    sw["PEG_G3_Floor"] = []
    for fl in (1, 3, 5, 10, 15):
        fn = f"sw_peg_g3_floor_{fl}"
        arr = np.where((ep_e > 0) & np.isfinite(dnp_yoy), np.clip((np.clip(dnp_yoy, float(fl), 300.0) * ep_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
        np.save(f"{sdir}/{fn}.npy", arr); del arr
        sw["PEG_G3_Floor"].append({"factor": fn, "param": "growth_floor_pct", "val": fl})

    # 2. Margin net-buy lookback window sweep (3, 5, 10, 15, 20, 30, 60d)
    c_ord = np.argsort(codes); c_sorted = codes[c_ord]
    rzjme = np.full((T_all, N), np.nan, dtype=np.float32)
    for b in pq.ParquetFile(f"{DATA}/a_margin_pit_2015_2026.parquet").iter_batches(batch_size=250_000, columns=["pit_avail_date", "code", "rzjme"]):
        df = b.to_pandas(); df = df[df["pit_avail_date"] <= args.cutoff]
        if df.empty: continue
        da = df["pit_avail_date"].to_numpy(dtype="<U10"); ca = df["code"].to_numpy(dtype="<U6")
        ri = np.searchsorted(dates_all, da); cp = np.searchsorted(c_sorted, ca)
        ok = (ri < T_all) & (cp < N) & (dates_all[np.minimum(ri, T_all - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
        if ok.any(): rzjme[ri[ok].astype(np.int32), c_ord[cp[ok]].astype(np.int32)] = df["rzjme"].to_numpy(np.float32)[ok]
        del df, da, ca; pa.default_memory_pool().release_unused()
    fmv = np.load(f"{rdir}/float_mv_yi.npy", mmap_mode="r") * 1e8
    fmv_e = np.vstack([np.full((1, N), np.nan, dtype=np.float32), fmv[:-1]])[i0:]; del fmv
    sw["Margin_NetBuy_Window"] = []
    for w in (3, 5, 10, 15, 20, 30, 60):
        fn = f"sw_rzjme_{w}d_fmv"
        s = pd.DataFrame(rzjme).rolling(w, min_periods=max(2, w // 2)).sum().values[i0:].astype(np.float32)
        arr = np.where(fmv_e > 1e6, np.clip(s / fmv_e, -0.4, 0.4), np.nan).astype(np.float32)
        np.save(f"{sdir}/{fn}.npy", arr); del s, arr
        sw["Margin_NetBuy_Window"].append({"factor": fn, "param": "window_d", "val": w})
    del rzjme, fmv_e; gc.collect()

    # 3. Preannounce window sweep (20, 30, 45, 60, 90d)
    pred = pd.read_parquet(f"{DATA}/a_earnings_preannounce_pit_2015_2026.parquet", columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[(pred["ntc"] <= args.cutoff) & pred["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈", "减亏"])].copy()
    pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy(dtype="<U10"), side="right")
    pred = pred[pred["ai"] < T_all]
    ev = {c6: g["ai"].to_numpy(np.int32) for c6, g in pred.groupby("c6", sort=False)}
    sw["Preannounce_Pos_Window"] = []
    for w in (20, 30, 45, 60, 90):
        fn = f"sw_pre_pos_{w}d"
        m = np.zeros((T_all, N), dtype=np.float32)
        for c6, ais in ev.items():
            j = c6_j.get(c6)
            if j is None: continue
            for k, ai in enumerate(ais):
                m[ai:min(ais[k + 1] if k + 1 < len(ais) else T_all, ai + w), j] = 1.0
        np.save(f"{sdir}/{fn}.npy", m[i0:]); del m
        sw["Preannounce_Pos_Window"].append({"factor": fn, "param": "window_d", "val": w})
    del pred, ev; gc.collect()

    # 4. Fund low-base ceiling sweep (prev <= 10, 15, 20, 25, 35)
    fh = pd.read_parquet(f"{DATA}/a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt", "prev_yoy_fund_cnt"])
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pit_avail_date"] <= args.cutoff].copy()
    fh["ai"] = np.searchsorted(dates_all, fh["pit_avail_date"].to_numpy(dtype="<U10"), side="right")
    fh = fh[fh["ai"] < T_all].sort_values(["code", "ai", "report_date"]).drop_duplicates(["code", "ai"], keep="last")
    fc_m = np.zeros((T_all, N), dtype=np.float32); py_m = np.zeros((T_all, N), dtype=np.float32)
    for c6, g in fh.groupby("code", sort=False):
        j = c6_j.get(c6)
        if j is None: continue
        ais = g["ai"].to_numpy(np.int32); fcs = g["fund_cnt"].to_numpy(np.float32); pys = g["prev_yoy_fund_cnt"].to_numpy(np.float32)
        for k in range(len(ais)):
            hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, ais[k] + 220)
            fc_m[ais[k]:hi, j] = fcs[k]; py_m[ais[k]:hi, j] = pys[k]
    fc_e, py_e = fc_m[i0:], py_m[i0:]
    del fc_m, py_m, fh; gc.collect()
    lchg = np.log((fc_e + 5.0) / (py_e + 5.0))
    sw["Fund_LowBase_Cap"] = []
    for cap in (10, 15, 20, 25, 35):
        fn = f"sw_fund_lowbase_{cap}"
        wt = np.where((py_e <= float(cap)) & (fc_e >= 15.0), np.clip((fc_e - py_e) / 20.0, 0.0, 2.0), 0.0)
        np.save(f"{sdir}/{fn}.npy", (np.maximum(lchg, 0.0) * (0.3 + wt)).astype(np.float32))
        sw["Fund_LowBase_Cap"].append({"factor": fn, "param": "prev_max_cnt", "val": cap})
    del fc_e, py_e, lchg; gc.collect()

    # 5. Small-Beta SW2 Top quantile threshold sweep (80%, 85%, 90% -> top 20%, 15%, 10%)
    combo2 = np.load(f"{fdir}/f6_sw2_prosperity_combo.npy", mmap_mode="r")
    sw["Sector_TopQ_Thresh"] = []
    for q in (80, 85, 90):
        fn = f"sw_sw2_top_{100-q}pct"
        arr = np.full((T_e, N), np.nan, dtype=np.float32)
        for t in range(T_e):
            v = combo2[t]; ok = np.isfinite(v)
            if ok.sum() >= 30:
                thr = np.percentile(v[ok], float(q))
                arr[t, ok] = (v[ok] >= thr).astype(np.float32)
        np.save(f"{sdir}/{fn}.npy", arr); del arr
        sw["Sector_TopQ_Thresh"].append({"factor": fn, "param": "top_pct", "val": 100 - q})

    with open(f"{mdir}/sweep_registry.json", "w", encoding="utf-8") as f:
        json.dump(sw, f, ensure_ascii=False, indent=2)
    check_mem("gen_sweep_2b")
    print(f"[SWEEP DONE] families={len(sw)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

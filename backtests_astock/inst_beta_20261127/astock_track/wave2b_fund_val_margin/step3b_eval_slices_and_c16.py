#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_eval_slices_and_c16.py: Independent Cap Tiers x Dyn Cap Pct x 3 Boards + Spearman Corr + Classic16 Recall."""
from __future__ import annotations
import os, sys, gc, json, time, warnings
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import OUT_ROOT, get_eval_slice, check_mem, rss_mb
from step3_eval_core import CLASSIC16_T0, eval_pools_chunked

def _dyn_cap_pct(buy, tmv):
    T_e, N = buy.shape
    out = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        cols = np.flatnonzero(buy[t] & np.isfinite(tmv[t]) & (tmv[t] > 0))
        if len(cols) >= 20:
            out[t, cols] = (rankdata(tmv[t, cols], method="average") / float(len(cols))).astype(np.float32)
    return out

def _stream_corr_mat(fpaths: list[str], main_p: np.ndarray, d_idx: np.ndarray) -> np.ndarray:
    """Two-pass low-RSS (<400MB) Spearman correlation over sampled days d_idx."""
    F_cnt = len(fpaths)
    cols_d = [np.flatnonzero(main_p[t]) for t in d_idx]
    means = np.zeros(F_cnt, dtype=np.float32)
    stds = np.ones(F_cnt, dtype=np.float32)
    valid_row = np.zeros(F_cnt, dtype=bool)
    # Pass 1: exact per-factor mean & std across sampled cross-sectional ranks (1 factor at a time)
    tot_k = sum(len(c) for c in cols_d)
    for fi, fp in enumerate(fpaths):
        mat = np.load(fp, mmap_mode="r")
        buf = np.full(tot_k, np.nan, dtype=np.float32); pos = 0
        for t, cols in zip(d_idx, cols_d):
            k = len(cols)
            if k >= 12:
                v = mat[t, cols]; ok = np.isfinite(v)
                if ok.sum() >= 5:
                    r = np.full(k, np.nan, dtype=np.float32)
                    r[ok] = (rankdata(v[ok], method="average") / float(ok.sum())).astype(np.float32)
                    buf[pos:pos + k] = r
            pos += k
        del mat
        ok_b = np.isfinite(buf)
        if ok_b.sum() > 100:
            vf = buf[ok_b].astype(np.float64)
            means[fi] = np.float32(vf.mean()); stds[fi] = np.float32(vf.std() + 1e-12); valid_row[fi] = True
        del buf

    # Pass 2: accumulate F@F.T & Z@Z.T in day chunks (<= 100MB RSS)
    cnt = np.zeros((F_cnt, F_cnt), dtype=np.float64)
    num = np.zeros((F_cnt, F_cnt), dtype=np.float64)
    for c0 in range(0, len(d_idx), 45):
        sub_d = d_idx[c0:c0 + 45]; sub_c = cols_d[c0:c0 + 45]
        K_c = sum(len(c) for c in sub_c)
        if K_c < 10: continue
        S_c = np.full((F_cnt, K_c), np.nan, dtype=np.float32)
        for fi, fp in enumerate(fpaths):
            mat = np.load(fp, mmap_mode="r"); pos = 0
            for t, cols in zip(sub_d, sub_c):
                k = len(cols)
                if k >= 12:
                    v = mat[t, cols]; ok = np.isfinite(v)
                    if ok.sum() >= 5:
                        r = np.full(k, np.nan, dtype=np.float32)
                        r[ok] = (rankdata(v[ok], method="average") / float(ok.sum())).astype(np.float32)
                        S_c[fi, pos:pos + k] = r
                pos += k
            del mat
        fin = np.isfinite(S_c)
        F_b = fin.astype(np.float32)
        Z_b = np.where(fin & valid_row[:, None], (S_c - means[:, None]) / stds[:, None], np.float32(0.0)).astype(np.float32)
        cnt += (F_b @ F_b.T).astype(np.float64)
        num += (Z_b @ Z_b.T).astype(np.float64)
        del S_c, fin, F_b, Z_b; gc.collect()
    c = np.where(cnt >= 300, num / np.maximum(cnt, 1.0), 0.0)
    np.fill_diagonal(c, 1.0)
    return np.clip(c, -1.0, 1.0)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-slices", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    mdir = f"{OUT_ROOT}/_mmap"
    rdir, fdir, edir = f"{mdir}/raw", f"{mdir}/factors", f"{mdir}/eval_cache"
    os.makedirs(edir, exist_ok=True)
    dates_all, _, codes, i0, _, T_e = get_eval_slice(mdir)
    N = len(codes); dates_e = dates_all[i0:]

    reg_df = pd.read_parquet(f"{mdir}/aligned_regimes.parquet").iloc[i0:].reset_index(drop=True)
    d_arr = reg_df["date_str"].to_numpy()
    m_5y = (d_arr >= "2021-01-01") & (d_arr <= "2026-11-26")
    m_1520 = (d_arr >= "2015-01-01") & (d_arr <= "2020-12-31")
    m_beta = reg_df["is_beta_on"].fillna(0).to_numpy() == 1

    mf = json.load(open(f"{mdir}/factor_manifest.json", encoding="utf-8"))
    cands = mf["candidates"]; fnames = [c["factor"] for c in cands]; F = len(fnames)
    fpaths = [f"{fdir}/{fn}.npy" for fn in fnames]

    buy = np.load(f"{rdir}/buyable_T1.npy", mmap_mode="r")[i0:].copy()
    amt20 = np.load(f"{rdir}/amt20.npy", mmap_mode="r")[i0:].copy()
    if not args.skip_slices:
        tmv = np.load(f"{rdir}/total_mv_yi.npy", mmap_mode="r")[i0:].copy()
        bt = np.load(f"{rdir}/board_type.npy", mmap_mode="r")
        tmv_pct = _dyn_cap_pct(buy, tmv)
        slice_masks = {
            "Cap_lt50e": buy & (tmv > 0) & (tmv < 50.0), "Cap_50_100e": buy & (tmv >= 50.0) & (tmv < 100.0),
            "Cap_100_200e": buy & (tmv >= 100.0) & (tmv < 200.0), "Cap_200_500e": buy & (tmv >= 200.0) & (tmv < 500.0),
            "Cap_500_1000e": buy & (tmv >= 500.0) & (tmv < 1000.0), "Cap_1000e_plus": buy & (tmv >= 1000.0),
            "Dyn_ltP50": buy & (tmv_pct < 0.50), "Dyn_P50_70": buy & (tmv_pct >= 0.50) & (tmv_pct < 0.70),
            "Dyn_P70_85": buy & (tmv_pct >= 0.70) & (tmv_pct < 0.85), "Dyn_P85_95": buy & (tmv_pct >= 0.85) & (tmv_pct < 0.95),
            "Dyn_P95_plus": buy & (tmv_pct >= 0.95),
            "Board_10cm": buy & (bt[None, :] == 0), "Board_20cm": buy & (bt[None, :] == 1), "Board_30cm": buy & (bt[None, :] == 2),
            "Board_10cm_amt3": buy & (bt[None, :] == 0) & (amt20 >= 3e8), "Board_20cm_amt15": buy & (bt[None, :] == 1) & (amt20 >= 1.5e8),
            "Board_30cm_amt05": buy & (bt[None, :] == 2) & (amt20 >= 0.5e8),
        }
        del tmv, tmv_pct; gc.collect()

        ret_fwd = {H: np.load(f"{rdir}/ret_fwd_{H}.npy", mmap_mode="r")[i0:] for H in (20, 40)}
        csi_fwd = {H: reg_df[f"csi300_fwd_{H}"].to_numpy(np.float64) for H in (20, 40)}
        lew_z = np.load(f"{rdir}/large_ew_fwd.npz"); lew_fwd = {H: lew_z[f"large_ew_fwd_{H}"][i0:].astype(np.float64) for H in (20, 40)}

        sl_names = list(slice_masks.keys())
        print(f"[step3b] Chunked eval of {len(sl_names)} Cap/Dyn/Board slices (B=135, chunk=125d)...", flush=True)
        res_sl = eval_pools_chunked(
            fpaths, slice_masks, {sn: (20, 40) for sn in sl_names}, {sn: False for sn in sl_names},
            ret_fwd, csi_fwd, lew_fwd, T_e, N, chunk_days=125, batch_sz=135, log_prefix="17slices"
        )
        del slice_masks, ret_fwd; gc.collect()

        sl_rows = []
        for fi, fn in enumerate(fnames):
            r = {"factor": fn, "family": cands[fi]["family"]}
            for sn in sl_names:
                for ek, em in [("5y", m_5y), ("5y_Beta", m_5y & m_beta), ("15_20_Beta", m_1520 & m_beta)]:
                    v20, vt20, v40 = res_sl[sn][20]["ic"][fi, em], res_sl[sn][20]["t5_ew"][fi, em], res_sl[sn][40]["ic"][fi, em]
                    r[f"{sn}_{ek}_H20_IC"] = float(np.nanmean(v20)) if np.any(np.isfinite(v20)) else np.nan
                    r[f"{sn}_{ek}_H20_Top5Ex"] = float(np.nanmean(vt20)) if np.any(np.isfinite(vt20)) else np.nan
                    r[f"{sn}_{ek}_H40_IC"] = float(np.nanmean(v40)) if np.any(np.isfinite(v40)) else np.nan
            ck = ["Cap_lt50e", "Cap_50_100e", "Cap_100_200e", "Cap_200_500e", "Cap_500_1000e", "Cap_1000e_plus"]
            cv = {k: r[f"{k}_5y_Beta_H20_IC"] for k in ck if np.isfinite(r[f"{k}_5y_Beta_H20_IC"])}
            r["best_cap_5yB"] = max(cv, key=cv.get) if cv else ""
            dk = ["Dyn_ltP50", "Dyn_P50_70", "Dyn_P70_85", "Dyn_P85_95", "Dyn_P95_plus"]
            dv = {k: r[f"{k}_5y_Beta_H20_IC"] for k in dk if np.isfinite(r[f"{k}_5y_Beta_H20_IC"])}
            r["best_dyncap_5yB"] = max(dv, key=dv.get) if dv else ""
            bk = ["Board_10cm", "Board_20cm", "Board_30cm"]
            bv = {k: r[f"{k}_5y_Beta_H20_IC"] for k in bk if np.isfinite(r[f"{k}_5y_Beta_H20_IC"])}
            r["best_board_5yB"] = max(bv, key=bv.get) if bv else ""
            sl_rows.append(r)
        pd.DataFrame(sl_rows).to_csv(f"{OUT_ROOT}/dim3_cap_board_slices.csv", index=False)
        del res_sl, sl_rows; gc.collect()
        print(f"  17 slices done in {time.time()-t0:.1f}s | RSS={rss_mb():.1f}MB", flush=True)

    main_p = buy & (amt20 >= 3e8); del buy, amt20; gc.collect()
    corr_5y = _stream_corr_mat(fpaths, main_p, np.flatnonzero(m_5y)[::4])
    corr_full = _stream_corr_mat(fpaths, main_p, np.arange(T_e)[::6])
    np.savez(f"{edir}/corr_matrices.npz", fnames=np.array(fnames), corr_5y=corr_5y, corr_full=corr_full)

    c6_j = {str(c): j for j, c in enumerate(codes)}
    de_s = [str(d) for d in dates_e]; dt_i = {d: i for i, d in enumerate(de_s)}
    e_ts = [dt_i.get(t0s, int(np.searchsorted(de_s, t0s))) for _, _, _, t0s in CLASSIC16_T0]
    c16_js = [c6_j[c] for c, _, _, _ in CLASSIC16_T0]
    c16_tm1 = np.full((F, 16), np.nan, dtype=np.float32)
    c16_pk = np.full((F, 16), np.nan, dtype=np.float32)
    c16_rows = []
    for fi, fn in enumerate(fnames):
        mat = np.load(fpaths[fi], mmap_mode="r")
        tm1_v, t0_v, pk_v = [], [], []
        for jj in range(16):
            et, cj = e_ts[jj], c16_js[jj]
            def _pct_at(tp):
                pc = np.flatnonzero(main_p[tp]); pv = mat[tp, pc]; pv = pv[np.isfinite(pv)]; val = mat[tp, cj]
                if len(pv) < 20 or not np.isfinite(val): return np.nan
                return float((np.sum(pv < val) + 0.5 * max(1, np.sum(pv == val))) / len(pv))
            p1, p0 = _pct_at(max(0, et - 1)), _pct_at(et)
            tm1_v.append(p1); t0_v.append(p0)
            wp = [_pct_at(tt) for tt in range(max(0, et - 5), min(T_e, et + 6))]
            pk = float(np.nanmax(wp)) if np.any(np.isfinite(wp)) else np.nan
            pk_v.append(pk); c16_tm1[fi, jj] = p1; c16_pk[fi, jj] = pk
        c16_rows.append({"factor": fn, "c16_valid_Tm1": int(np.sum(np.isfinite(tm1_v))),
                         "c16_mean_Tm1": float(np.nanmean(tm1_v)), "c16_mean_T0": float(np.nanmean(t0_v)),
                         "c16_valid_peak11": int(np.sum(np.isfinite(pk_v))), "c16_mean_peak11": float(np.nanmean(pk_v)),
                         "c16_hit80_Tm1": int(np.nansum(np.array(tm1_v) >= 0.80)),
                         "c16_hit80_T0": int(np.nansum(np.array(t0_v) >= 0.80)),
                         "c16_hit90_peak11": int(np.nansum(np.array(pk_v) >= 0.90))})
        del mat
    pd.DataFrame(c16_rows).to_csv(f"{OUT_ROOT}/classic16_recall.csv", index=False)
    np.savez(f"{edir}/classic16_detail.npz", fnames=np.array(fnames), tm1=c16_tm1, peak11=c16_pk,
             leaders=np.array([f"{c}_{nm}" for c, nm, _, _ in CLASSIC16_T0]))
    check_mem("step3b_done")
    print(f"[step3b DONE] elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

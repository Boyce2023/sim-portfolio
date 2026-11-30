#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3a_eval_main_and_noise.py: Chunked Main/AllBuy/Inst200/Sweet200_700 eval + RegimeHeatmap + Noise + Sweep + Restatement."""
from __future__ import annotations
import os, sys, gc, json, time, shutil, subprocess, warnings
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import OUT_ROOT, get_eval_slice, check_mem, rss_mb
from step3_eval_core import build_pool_cache, eval_pools_chunked, summarize_series, single_factor_autocorr_noise

HERE = os.path.dirname(os.path.abspath(__file__))

def _write_regime_heatmap(cands, fnames, res_main, res_all, reg_df, m_5y, m_1520, m_beta):
    drv = reg_df["driver_regime"].fillna("").to_numpy()
    pace = reg_df["pace_regime"].fillna("").to_numpy()
    reg_defs = {
        "Near5Y": m_5y, "BetaOn_5y": m_5y & m_beta, "Guardrail_15_20": m_1520, "BetaOn_15_20": m_1520 & m_beta,
        "DRV_POLICY_5y": m_5y & (drv == "POLICY_LIQUIDITY"), "DRV_IND_5y": m_5y & (drv == "INDUSTRY_CYCLE"),
        "DRV_DUAL_5y": m_5y & (drv == "DUAL_ENGINE"), "DRV_NONBETA_5y": m_5y & (drv == "NON_BETA"),
        "PACE_SURGE1_5y": m_5y & (pace == "SURGE_WEEK1"), "PACE_MANIA_5y": m_5y & (pace == "MANIA_BULL"),
        "PACE_SLOW_5y": m_5y & (pace == "SLOW_TREND_BULL"), "PACE_FLAT_5y": m_5y & (pace == "DEFENSIVE_FLAT"),
    }
    rows = []
    for fi, fn in enumerate(fnames):
        rec = {"factor": fn, "family": cands[fi]["family"]}
        for rk, rmask in reg_defs.items():
            for pname, rsrc in [("Main", res_main), ("AllBuy", res_all)]:
                for H in (20, 40):
                    iv, tv = rsrc[H]["ic"][fi][rmask], rsrc[H]["t5_ew"][fi][rmask]
                    rec[f"{pname}_{rk}_H{H}_IC"] = float(np.nanmean(iv)) if np.any(np.isfinite(iv)) else np.nan
                    rec[f"{pname}_{rk}_H{H}_Top5Ex"] = float(np.nanmean(tv)) if np.any(np.isfinite(tv)) else np.nan
        dv = {d: rec[f"Main_DRV_{d}_5y_H20_IC"] for d in ("POLICY", "IND", "DUAL", "NONBETA") if np.isfinite(rec[f"Main_DRV_{d}_5y_H20_IC"])}
        rec["best_drv_5y"] = max(dv, key=dv.get) if dv else ""; rec["best_drv_5y_IC"] = dv.get(rec["best_drv_5y"], np.nan)
        rec["worst_drv_5y"] = min(dv, key=dv.get) if dv else ""; rec["worst_drv_5y_IC"] = dv.get(rec["worst_drv_5y"], np.nan)
        pv = {p: rec[f"Main_PACE_{p}_5y_H20_IC"] for p in ("SURGE1", "MANIA", "SLOW", "FLAT") if np.isfinite(rec[f"Main_PACE_{p}_5y_H20_IC"])}
        rec["best_pace_5y"] = max(pv, key=pv.get) if pv else ""; rec["worst_pace_5y_IC"] = min(pv.values()) if pv else np.nan
        rows.append(rec)
    pd.DataFrame(rows).to_csv(f"{OUT_ROOT}/dim3_regime_heatmap.csv", index=False)

def main():
    t0 = time.time()
    mdir = f"{OUT_ROOT}/_mmap"
    rdir, fdir, edir = f"{mdir}/raw", f"{mdir}/factors", f"{mdir}/eval_cache"
    os.makedirs(edir, exist_ok=True)
    _, _, codes, i0, _, T_e = get_eval_slice(mdir)
    N = len(codes)

    reg_df = pd.read_parquet(f"{mdir}/aligned_regimes.parquet").iloc[i0:].reset_index(drop=True)
    d_arr = reg_df["date_str"].to_numpy()
    ym_arr = reg_df["ym"].to_numpy(); yr_arr = reg_df["year"].to_numpy()
    m_5y = (d_arr >= "2021-01-01") & (d_arr <= "2026-11-26")
    m_is = (d_arr >= "2021-01-01") & (d_arr <= "2024-12-31")
    m_oos = (d_arr >= "2025-01-01") & (d_arr <= "2026-11-26")
    m_1520 = (d_arr >= "2015-01-01") & (d_arr <= "2020-12-31")
    m_beta = reg_df["is_beta_on"].fillna(0).to_numpy() == 1
    eras = [
        ("5y_Beta", m_5y & m_beta, [2021, 2022, 2023, 2024, 2025, 2026]),
        ("5y_All", m_5y, [2021, 2022, 2023, 2024, 2025, 2026]),
        ("IS_21_24_Beta", m_is & m_beta, [2021, 2022, 2023, 2024]),
        ("OOS_25_26_Beta", m_oos & m_beta, [2025, 2026]),
        ("OOS_25_26_All", m_oos, [2025, 2026]),
        ("15_20_Beta", m_1520 & m_beta, [2015, 2016, 2017, 2018, 2019, 2020]),
        ("15_20_All", m_1520, [2015, 2016, 2017, 2018, 2019, 2020]),
        ("FULL_Beta", m_beta, list(range(2015, 2027))),
    ]

    buy = np.load(f"{rdir}/buyable_T1.npy", mmap_mode="r")[i0:].copy()
    amt20 = np.load(f"{rdir}/amt20.npy", mmap_mode="r")[i0:].copy()
    main_pool = buy & (amt20 >= 3e8); del amt20
    tmv = np.load(f"{rdir}/total_mv_yi.npy", mmap_mode="r")[i0:].copy()
    inst200_pool = buy & (tmv >= 200.0)
    sweet_pool = buy & (tmv >= 200.0) & (tmv < 700.0); del tmv; gc.collect()

    ret_fwd = {H: np.load(f"{rdir}/ret_fwd_{H}.npy", mmap_mode="r")[i0:] for H in (10, 20, 40, 60)}
    csi_fwd = {H: reg_df[f"csi300_fwd_{H}"].to_numpy(np.float64) for H in (10, 20, 40, 60)}
    lew_z = np.load(f"{rdir}/large_ew_fwd.npz")
    lew_fwd = {H: lew_z[f"large_ew_fwd_{H}"][i0:].astype(np.float64) for H in (10, 20, 40, 60)}

    mf = json.load(open(f"{mdir}/factor_manifest.json", encoding="utf-8"))
    cands = mf["candidates"]; fnames = [c["factor"] for c in cands]; fpaths = [f"{fdir}/{fn}.npy" for fn in fnames]

    print(f"[step3a] Chunked 4-pool eval ({len(fnames)} factors, B=135, chunk=125d)...", flush=True)
    res_all_pools = eval_pools_chunked(
        fpaths,
        {"Main": main_pool, "AllBuy": buy, "Inst200": inst200_pool, "Sweet200_700": sweet_pool},
        {"Main": (10, 20, 40, 60), "AllBuy": (10, 20, 40, 60), "Inst200": (20, 40), "Sweet200_700": (20, 40)},
        {"Main": True, "AllBuy": False, "Inst200": False, "Sweet200_700": False},
        ret_fwd, csi_fwd, lew_fwd, T_e, N, chunk_days=125, batch_sz=135, log_prefix="4pools"
    )
    res_main = res_all_pools["Main"]; res_all = res_all_pools["AllBuy"]
    res_inst = res_all_pools["Inst200"]; res_sweet = res_all_pools["Sweet200_700"]
    del buy, inst200_pool, sweet_pool, res_all_pools; gc.collect()
    print(f"  4-pool eval done in {time.time()-t0:.1f}s | RSS={rss_mb():.1f}MB", flush=True)

    np.savez(f"{edir}/daily_core_eval.npz", fnames=np.array(fnames),
             m_ic20=res_main[20]["ic"], m_ic40=res_main[40]["ic"], m_t5_20=res_main[20]["t5_ew"], m_t5_40=res_main[40]["t5_ew"],
             a_ic20=res_all[20]["ic"], a_ic40=res_all[40]["ic"], a_t5_20=res_all[20]["t5_ew"], a_t5_40=res_all[40]["t5_ew"])
    _write_regime_heatmap(cands, fnames, res_main, res_all, reg_df, m_5y, m_1520, m_beta)

    print("[step3a] Dim1 volatility + ±15% noise perturbation...", flush=True)
    cache_beta2040 = build_pool_cache(main_pool, ret_fwd, csi_fwd, lew_fwd, (20, 40), None)
    cache_beta2040 = [x for x in cache_beta2040 if (m_5y & m_beta)[x[0]]]
    dim1_rows, yr_rows = [], []
    for fi, c in enumerate(cands):
        fn, fam = c["factor"], c["family"]
        rec = {"factor": fn, "family": fam, "kind": c.get("kind", "")}
        mat = np.load(fpaths[fi])
        rec.update(single_factor_autocorr_noise(mat, main_pool, m_5y, m_1520, cache_beta2040, m_5y & m_beta,
                                                res_main[20]["ic"][fi], res_main[20]["t5_ew"][fi],
                                                res_main[40]["ic"][fi], res_main[40]["t5_ew"][fi]))
        del mat
        for pname, rdict, hs in [("Main", res_main, (10, 20, 40, 60)), ("AllBuy", res_all, (10, 20, 40, 60)),
                                 ("Inst200", res_inst, (20, 40)), ("Sweet200_700", res_sweet, (20, 40))]:
            era_sub = eras[:4] if pname in ("Inst200", "Sweet200_700") else eras
            if pname in ("Inst200", "Sweet200_700"):
                era_sub = [eras[0], eras[2], eras[3], eras[5]]
            for H in hs:
                for ek, em, ylist in era_sub:
                    st = summarize_series(rdict[H]["ic"][fi], rdict[H]["t5_ew"][fi], rdict[H]["t5_lew"][fi],
                                          rdict[H]["t5_300"][fi], rdict[H]["q5_q1"][fi] if "q5_q1" in rdict[H] else None,
                                          em, ym_arr, yr_arr, ylist)
                    for sk, sv in st.items(): rec[f"{pname}_H{H}_{ek}_{sk}"] = sv
        for yr in range(2015, 2027):
            ymk = m_beta & (yr_arr == yr)
            yr_rows.append({"factor": fn, "family": fam, "year": yr,
                            "Main_H20_IC": float(np.nanmean(res_main[20]["ic"][fi, ymk])),
                            "Main_H20_Top5Ex": float(np.nanmean(res_main[20]["t5_ew"][fi, ymk])),
                            "Main_H40_IC": float(np.nanmean(res_main[40]["ic"][fi, ymk]))})
        dim1_rows.append(rec)
        if (fi + 1) % 90 == 0 or (fi + 1) == len(cands):
            gc.collect(); print(f"  dim1+noise {fi+1}/{len(cands)} elapsed={time.time()-t0:.1f}s | RSS={rss_mb():.1f}MB", flush=True)

    pd.DataFrame(dim1_rows).to_csv(f"{OUT_ROOT}/dim1_dim2_noise.csv", index=False)
    pd.DataFrame(yr_rows).to_csv(f"{OUT_ROOT}/dim1_yearly_ic_breakdown.csv", index=False)
    del res_all, res_inst, res_sweet, cache_beta2040, dim1_rows, yr_rows; gc.collect()

    print("[step3a] Param sweep & Restatement Dual-Track...", flush=True)
    sw_reg = json.load(open(f"{mdir}/sweep_registry.json", encoding="utf-8"))
    sw_rows = []
    for fam_s, items in sw_reg.items():
        fps = [f"{mdir}/sweep/{it['factor']}.npy" for it in items]
        r_sw = eval_pools_chunked(fps, {"Main": main_pool}, {"Main": (20, 40)}, {"Main": False},
                                  ret_fwd, csi_fwd, lew_fwd, T_e, N, chunk_days=250, batch_sz=len(fps))["Main"]
        for ii, it in enumerate(items):
            sw_rows.append({"sweep_family": fam_s, "param": it["param"], "val": str(it["val"]), "factor": it["factor"],
                            "H20_IC_5yB": float(np.nanmean(r_sw[20]["ic"][ii, m_5y & m_beta])),
                            "H20_Top5Ex_5yB": float(np.nanmean(r_sw[20]["t5_ew"][ii, m_5y & m_beta])),
                            "H40_IC_5yB": float(np.nanmean(r_sw[40]["ic"][ii, m_5y & m_beta])),
                            "H40_Top5Ex_5yB": float(np.nanmean(r_sw[40]["t5_ew"][ii, m_5y & m_beta])),
                            "H20_IC_15_20B": float(np.nanmean(r_sw[20]["ic"][ii, m_1520 & m_beta]))})
    pd.DataFrame(sw_rows).to_csv(f"{OUT_ROOT}/dim2_param_sweep.csv", index=False)

    f1_raw = [c["factor"] for c in cands if c["family"] == "F1_ThreeStmt_SupplyChain" and c.get("kind") == "raw_3stmt"]
    ep_e = np.load(f"{fdir}/f2_ep_ttm.npy")
    rst_rows = []
    for mode in ("excl_restated", "lag5d"):
        odir = f"{mdir}/factors_{mode}"
        subprocess.run([sys.executable, f"{HERE}/gen_f1_3stmt.py", "--cutoff", "2026-11-26", "--mmap-dir", mdir,
                        "--out-fac-dir", odir, "--restatement-mode", mode, "--skip-sw-ranks"], check=True)
        dnp_m = np.load(f"{odir}/f1_deduct_np_yoy_q.npy") * 100.0
        pg3_m = np.where((ep_e > 0) & np.isfinite(dnp_m), np.clip((np.clip(dnp_m, 1.0, 300.0) * ep_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
        np.save(f"{odir}/f2_peg_g3_inv.npy", pg3_m); del dnp_m, pg3_m
        chk_fns = f1_raw + ["f2_peg_g3_inv"]
        fps = [f"{odir}/{fn}.npy" for fn in chk_fns]
        r_m = eval_pools_chunked(fps, {"Main": main_pool}, {"Main": (20, 40)}, {"Main": False},
                                 ret_fwd, csi_fwd, lew_fwd, T_e, N, chunk_days=250, batch_sz=len(fps))["Main"]
        for ii, fn in enumerate(chk_fns):
            fi = fnames.index(fn)
            b20, b40 = float(np.nanmean(res_main[20]["ic"][fi, m_5y & m_beta])), float(np.nanmean(res_main[40]["ic"][fi, m_5y & m_beta]))
            m20, m40 = float(np.nanmean(r_m[20]["ic"][ii, m_5y & m_beta])), float(np.nanmean(r_m[40]["ic"][ii, m_5y & m_beta]))
            rst_rows.append({"factor": fn, "track": mode, "base_H20_IC_5yB": b20, "track_H20_IC_5yB": m20,
                             "diff_H20": m20 - b20, "base_H40_IC_5yB": b40, "track_H40_IC_5yB": m40, "diff_H40": m40 - b40})
        shutil.rmtree(odir, ignore_errors=True)
    pd.DataFrame(rst_rows).to_csv(f"{OUT_ROOT}/restatement_sensitivity.csv", index=False)
    check_mem("step3a_done")
    print(f"[step3a DONE] elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

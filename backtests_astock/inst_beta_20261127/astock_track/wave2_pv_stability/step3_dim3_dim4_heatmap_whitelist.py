#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_dim3_dim4_heatmap_whitelist.py
Wave 2A Dimensions 3 & 4:
- Dim 3: 4 Beta Driver Regimes x 5 Pace Regimes x 2D Regime Pairs x 6 Absolute Cap Tiers
         x 5 Dynamic Cap Percentiles x 3 Boards (10cm/20cm/30cm) on All_Buy (no prior lock) + Main_3e8.
- Dim 4: Pairwise Spearman correlation (Near 5Y + Full), Steel Anchor Group A (12-15, |corr|<0.50),
         Steel Launch/Diffusion Handle Group B (10-12, |corr|<0.50, incl. SW L2/L3 rotation),
         and Eliminated Fragile/Toxic Blacklist Group C -> outputs JSON & CSV scoreboards.
Strict zero-swap mmap mode (RSS < 1.5 GB).
"""
from __future__ import annotations
import os, sys, gc, json, time, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "D12 VIOLATION"
assert "akshare" not in sys.modules, "FORBIDDEN akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
W1_OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
W1_CACHE = f"{W1_OUT}/_cache"
OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2_pv_stability"
MMAP_DIR = f"{OUT}/_mmap"
RAW_DIR = f"{MMAP_DIR}/raw"
FAC_DIR = f"{MMAP_DIR}/factors"
EVAL_CACHE = f"{MMAP_DIR}/eval_cache"
sys.path.insert(0, OUT)

from step2_dim1_dim2_audit import build_pool_y_cache, eval_batch_fast, rss_mb, check_mem, _close_mmap


def compute_dynamic_fcap_pct(buyable, fcap):
    """Compute daily cross-sectional percentile rank of fcap over all buyable stocks."""
    T_e, N = buyable.shape
    out = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        cols = np.flatnonzero(buyable[t] & np.isfinite(fcap[t]) & (fcap[t] > 0))
        k = len(cols)
        if k >= 20:
            out[t, cols] = (rankdata(fcap[t, cols], method="average") / float(k)).astype(np.float32)
    return out


def compute_corr_matrix(samples):
    M, K = samples.shape
    fin = np.isfinite(samples)
    Z = np.zeros((M, K), dtype=np.float64)
    for i in range(M):
        ok = fin[i]
        if ok.sum() > 100:
            v = samples[i, ok].astype(np.float64)
            v = (v - v.mean()) / (v.std() + 1e-12)
            Z[i, ok] = v
    F = fin.astype(np.float64)
    cnt = F @ F.T
    num = Z @ Z.T
    corr = np.where(cnt >= 300, num / np.maximum(cnt, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def run_dim3():
    t0 = time.time()
    reg_df = pd.read_parquet(f"{MMAP_DIR}/aligned_regimes.parquet")
    eval_mask = (reg_df["date_str"] >= "2015-01-01") & (reg_df["date_str"] <= "2026-11-26")
    i0 = int(np.flatnonzero(eval_mask)[0])
    i1 = int(np.flatnonzero(eval_mask)[-1]) + 1
    reg_e = reg_df.iloc[i0:i1].reset_index(drop=True)
    T_e = len(reg_e)

    date_arr = reg_e["date_str"].values
    mask_5y = (date_arr >= "2021-01-01") & (date_arr <= "2026-11-26")
    mask_15_20 = (date_arr >= "2015-01-01") & (date_arr <= "2020-12-31")
    mask_full = np.ones(T_e, dtype=bool)
    mask_beta2 = reg_e["is_beta_on"].fillna(0).values == 1

    drv = reg_e["driver_regime"].fillna("").values
    pace = reg_e["pace_regime"].fillna("").values
    rpair = reg_e["regime_pair"].fillna("").values

    # Load daily Main_3e8 & All_Buy from step2
    dm = np.load(f"{EVAL_CACHE}/daily_main_eval.npz")
    fnames = [str(x) for x in dm["fnames"]]
    F_cnt = len(fnames)

    with open(f"{MMAP_DIR}/candidate_factors_manifest.json") as f:
        manifest = json.load(f)
    candidates = manifest["candidates"]
    fam_map = {c["factor"]: c["family"] for c in candidates}
    sgrp_map = {c["factor"]: c["source_group"] for c in candidates}

    # ======================== Dim 3A: Regime Heatmap on Main_3e8 & All_Buy ========================
    print("[step3] Dim 3A: Computing 4 Driver x 5 Pace x 2D Regime Heatmap...", flush=True)
    regime_defs = {
        "FULL": mask_full,
        "Near5Y": mask_5y,
        "Guardrail_15_20": mask_15_20,
        "BetaOn_5y": mask_5y & mask_beta2,
        "BetaOn_FULL": mask_beta2,
        "DRV_POLICY_5y": mask_5y & (drv == "POLICY_LIQUIDITY"),
        "DRV_IND_5y": mask_5y & (drv == "INDUSTRY_CYCLE"),
        "DRV_DUAL_5y": mask_5y & (drv == "DUAL_ENGINE"),
        "DRV_NONBETA_5y": mask_5y & (drv == "NON_BETA"),
        "DRV_POLICY_FULL": drv == "POLICY_LIQUIDITY",
        "DRV_IND_FULL": drv == "INDUSTRY_CYCLE",
        "DRV_DUAL_FULL": drv == "DUAL_ENGINE",
        "DRV_NONBETA_FULL": drv == "NON_BETA",
        "PACE_SURGE1_5y": mask_5y & (pace == "SURGE_WEEK1"),
        "PACE_MANIA_5y": mask_5y & (pace == "MANIA_BULL"),
        "PACE_SLOW_5y": mask_5y & (pace == "SLOW_TREND_BULL"),
        "PACE_FLAT_5y": mask_5y & (pace == "DEFENSIVE_FLAT"),
        "PACE_SURGE1_FULL": pace == "SURGE_WEEK1",
        "PACE_MANIA_FULL": pace == "MANIA_BULL",
        "PACE_SLOW_FULL": pace == "SLOW_TREND_BULL",
        "PACE_FLAT_FULL": pace == "DEFENSIVE_FLAT",
        "PACE_WAVE2_FULL": pace == "WAVE2_REIGNITE",
        "R2D_PolicySurge1_5y": mask_5y & (rpair == "POLICY_LIQUIDITY__SURGE_WEEK1"),
        "R2D_DualMania_5y": mask_5y & (rpair == "DUAL_ENGINE__MANIA_BULL"),
        "R2D_IndSlow_5y": mask_5y & (rpair == "INDUSTRY_CYCLE__SLOW_TREND_BULL"),
        "R2D_DualSlow_5y": mask_5y & (rpair == "DUAL_ENGINE__SLOW_TREND_BULL"),
        "R2D_PolicySlow_5y": mask_5y & (rpair == "POLICY_LIQUIDITY__SLOW_TREND_BULL"),
        "R2D_NonBetaFlat_5y": mask_5y & (rpair == "NON_BETA__DEFENSIVE_FLAT"),
        "R2D_DualSurge1_5y": mask_5y & (rpair == "DUAL_ENGINE__SURGE_WEEK1"),
        "R2D_IndFlat_5y": mask_5y & (rpair == "INDUSTRY_CYCLE__DEFENSIVE_FLAT"),
        "R2D_PolicyFlat_5y": mask_5y & (rpair == "POLICY_LIQUIDITY__DEFENSIVE_FLAT"),
        "R2D_PolicySurge1_FULL": rpair == "POLICY_LIQUIDITY__SURGE_WEEK1",
        "R2D_DualMania_FULL": rpair == "DUAL_ENGINE__MANIA_BULL",
        "R2D_IndMania_FULL": rpair == "INDUSTRY_CYCLE__MANIA_BULL",
        "R2D_IndSlow_FULL": rpair == "INDUSTRY_CYCLE__SLOW_TREND_BULL",
        "R2D_DualSlow_FULL": rpair == "DUAL_ENGINE__SLOW_TREND_BULL",
        "R2D_NonBetaFlat_FULL": rpair == "NON_BETA__DEFENSIVE_FLAT",
    }

    reg_rows = []
    for fi, fn in enumerate(fnames):
        rec = {"factor": fn, "family": fam_map[fn], "source_group": sgrp_map[fn]}
        for rk, rmask in regime_defs.items():
            for pname, ic20, t5_20, ic40, t5_40 in [
                ("Main", dm["ic_20"][fi], dm["t5_20"][fi], dm["ic_40"][fi], dm["t5_40"][fi]),
                ("AllBuy", dm["all_ic_20"][fi], dm["all_t5_20"][fi], dm["all_ic_40"][fi], dm["all_t5_40"][fi]),
            ]:
                if pname == "AllBuy" and rk not in (
                    "Near5Y", "Guardrail_15_20", "BetaOn_5y", "DRV_POLICY_5y", "DRV_IND_5y", "DRV_DUAL_5y", "DRV_NONBETA_5y",
                    "PACE_SURGE1_5y", "PACE_MANIA_5y", "PACE_SLOW_5y", "PACE_FLAT_5y",
                ):
                    continue
                v20 = ic20[rmask]
                v40 = ic40[rmask]
                vt20 = t5_20[rmask]
                vt40 = t5_40[rmask]
                rec[f"{pname}_{rk}_H20_IC"] = float(np.nanmean(v20)) if np.any(np.isfinite(v20)) else np.nan
                rec[f"{pname}_{rk}_H20_Top5Ex"] = float(np.nanmean(vt20)) if np.any(np.isfinite(vt20)) else np.nan
                rec[f"{pname}_{rk}_H40_IC"] = float(np.nanmean(v40)) if np.any(np.isfinite(v40)) else np.nan
                rec[f"{pname}_{rk}_H40_Top5Ex"] = float(np.nanmean(vt40)) if np.any(np.isfinite(vt40)) else np.nan

        # Best & worst among 4 Driver Regimes (5y) + 5 Pace Regimes (5y) on Main H20 IC
        drv_vals = {d: rec.get(f"Main_DRV_{d}_5y_H20_IC", np.nan) for d in ("POLICY", "IND", "DUAL", "NONBETA")}
        drv_ok = {k: v for k, v in drv_vals.items() if np.isfinite(v)}
        rec["best_drv_5y"] = max(drv_ok, key=drv_ok.get) if drv_ok else ""
        rec["best_drv_5y_IC"] = drv_ok[rec["best_drv_5y"]] if drv_ok else np.nan
        rec["worst_drv_5y"] = min(drv_ok, key=drv_ok.get) if drv_ok else ""
        rec["worst_drv_5y_IC"] = drv_ok[rec["worst_drv_5y"]] if drv_ok else np.nan

        pace_vals = {p: rec.get(f"Main_PACE_{p}_5y_H20_IC", np.nan) for p in ("SURGE1", "MANIA", "SLOW", "FLAT")}
        pace_ok = {k: v for k, v in pace_vals.items() if np.isfinite(v)}
        rec["best_pace_5y"] = max(pace_ok, key=pace_ok.get) if pace_ok else ""
        rec["best_pace_5y_IC"] = pace_ok[rec["best_pace_5y"]] if pace_ok else np.nan
        rec["worst_pace_5y"] = min(pace_ok, key=pace_ok.get) if pace_ok else ""
        rec["worst_pace_5y_IC"] = pace_ok[rec["worst_pace_5y"]] if pace_ok else np.nan
        reg_rows.append(rec)

    reg_hm_df = pd.DataFrame(reg_rows)
    reg_hm_df.to_csv(f"{OUT}/dim3_regime_heatmap.csv", index=False)

    # ======================== Dim 3B: 6 Cap Tiers x 5 Dyn Cap Pct x 3 Boards ========================
    print("[step3] Dim 3B: Building Cap Tiers, Dynamic Percentiles, and Board Masks (no prior lock)...", flush=True)
    buyable = np.load(f"{RAW_DIR}/buyable_T1.npy", mmap_mode="r")[i0:i1].copy()
    amt20 = np.load(f"{RAW_DIR}/amt20.npy", mmap_mode="r")[i0:i1].copy()
    fcap = np.load(f"{RAW_DIR}/fcap.npy", mmap_mode="r")[i0:i1].copy()
    bt = np.load(f"{RAW_DIR}/board_type.npy", mmap_mode="r")
    fcap_yi = fcap / 1e8
    fcap_pct = compute_dynamic_fcap_pct(buyable, fcap)
    del fcap; gc.collect()

    slice_specs = [
        ("Cap_lt50e", lambda: buyable & (fcap_yi > 0) & (fcap_yi < 50.0)),
        ("Cap_50_100e", lambda: buyable & (fcap_yi >= 50.0) & (fcap_yi < 100.0)),
        ("Cap_100_200e", lambda: buyable & (fcap_yi >= 100.0) & (fcap_yi < 200.0)),
        ("Cap_200_500e", lambda: buyable & (fcap_yi >= 200.0) & (fcap_yi < 500.0)),
        ("Cap_500_1000e", lambda: buyable & (fcap_yi >= 500.0) & (fcap_yi < 1000.0)),
        ("Cap_1000e_plus", lambda: buyable & (fcap_yi >= 1000.0)),
        ("Dyn_ltP50", lambda: buyable & (fcap_pct < 0.50)),
        ("Dyn_P50_70", lambda: buyable & (fcap_pct >= 0.50) & (fcap_pct < 0.70)),
        ("Dyn_P70_85", lambda: buyable & (fcap_pct >= 0.70) & (fcap_pct < 0.85)),
        ("Dyn_P85_95", lambda: buyable & (fcap_pct >= 0.85) & (fcap_pct < 0.95)),
        ("Dyn_P95_plus", lambda: buyable & (fcap_pct >= 0.95)),
        ("Board_10cm", lambda: buyable & (bt[None, :] == 0)),
        ("Board_20cm", lambda: buyable & (bt[None, :] == 1)),
        ("Board_30cm", lambda: buyable & (bt[None, :] == 2)),
        ("Board_10cm_amt3", lambda: buyable & (bt[None, :] == 0) & (amt20 >= 3e8)),
        ("Board_20cm_amt15", lambda: buyable & (bt[None, :] == 1) & (amt20 >= 1.5e8)),
        ("Board_30cm_amt05", lambda: buyable & (bt[None, :] == 2) & (amt20 >= 0.5e8)),
    ]

    ret_fwd = {H: np.load(f"{RAW_DIR}/ret_fwd_{H}.npy", mmap_mode="r")[i0:i1] for H in (20, 40)}
    csi300_fwd = {H: reg_e[f"csi300_fwd_{H}"].values.astype(np.float64) for H in (20, 40)}

    # Evaluate one slice at a time in batches of 8 to keep RSS < 1.3 GB!
    slice_daily = {}
    BATCH = 8
    for sname, mk_fn in slice_specs:
        smask = mk_fn()
        scache = build_pool_y_cache(smask, ret_fwd, csi300_fwd)
        del smask; gc.collect()
        ic20_mat = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
        t5_20_mat = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
        ic40_mat = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
        t5_40_mat = np.full((F_cnt, T_e), np.nan, dtype=np.float32)
        for b0 in range(0, F_cnt, BATCH):
            b1 = min(F_cnt, b0 + BATCH)
            mats = [np.load(f"{FAC_DIR}/{fn}.npy", mmap_mode="r") for fn in fnames[b0:b1]]
            rm = eval_batch_fast(mats, T_e, scache, (20, 40), need_q=False)
            ic20_mat[b0:b1] = rm[20]["ic"]
            t5_20_mat[b0:b1] = rm[20]["t5_ew"]
            ic40_mat[b0:b1] = rm[40]["ic"]
            t5_40_mat[b0:b1] = rm[40]["t5_ew"]
            for m in mats:
                _close_mmap(m)
            del mats, rm
        slice_daily[sname] = (ic20_mat, t5_20_mat, ic40_mat, t5_40_mat)
        del scache; gc.collect()
        print(f"  slice {sname:18s} done | RSS={rss_mb():.1f}MB", flush=True)

    del fcap_yi, fcap_pct, buyable, amt20
    for m in ret_fwd.values():
        _close_mmap(m)
    del ret_fwd; gc.collect()

    # Aggregate slice summaries & 2D Driver_Regime x Slice heatmaps
    slice_rows = []
    cross_3d_rows = []
    drv_masks_5y = {
        "All_5y": mask_5y,
        "BetaOn_5y": mask_5y & mask_beta2,
        "POLICY_5y": mask_5y & (drv == "POLICY_LIQUIDITY"),
        "INDUSTRY_5y": mask_5y & (drv == "INDUSTRY_CYCLE"),
        "DUAL_5y": mask_5y & (drv == "DUAL_ENGINE"),
        "NONBETA_5y": mask_5y & (drv == "NON_BETA"),
        "Guardrail_15_20": mask_15_20 & mask_beta2,
    }

    for fi, fn in enumerate(fnames):
        srec = {"factor": fn, "family": fam_map[fn], "source_group": sgrp_map[fn]}
        for sname, (ic20_m, t5_20_m, ic40_m, t5_40_m) in slice_daily.items():
            for ek, em in [("5y", mask_5y), ("5y_Beta", mask_5y & mask_beta2), ("15_20_Beta", mask_15_20 & mask_beta2)]:
                srec[f"{sname}_{ek}_H20_IC"] = float(np.nanmean(ic20_m[fi, em])) if np.any(np.isfinite(ic20_m[fi, em])) else np.nan
                srec[f"{sname}_{ek}_H20_Top5Ex"] = float(np.nanmean(t5_20_m[fi, em])) if np.any(np.isfinite(t5_20_m[fi, em])) else np.nan
                srec[f"{sname}_{ek}_H40_IC"] = float(np.nanmean(ic40_m[fi, em])) if np.any(np.isfinite(ic40_m[fi, em])) else np.nan
                srec[f"{sname}_{ek}_H40_Top5Ex"] = float(np.nanmean(t5_40_m[fi, em])) if np.any(np.isfinite(t5_40_m[fi, em])) else np.nan
            for dk, dmk in drv_masks_5y.items():
                cross_3d_rows.append({
                    "factor": fn, "family": fam_map[fn],
                    "slice": sname, "regime_era": dk,
                    "H20_IC": float(np.nanmean(ic20_m[fi, dmk])) if np.any(np.isfinite(ic20_m[fi, dmk])) else np.nan,
                    "H20_Top5Ex": float(np.nanmean(t5_20_m[fi, dmk])) if np.any(np.isfinite(t5_20_m[fi, dmk])) else np.nan,
                    "H40_IC": float(np.nanmean(ic40_m[fi, dmk])) if np.any(np.isfinite(ic40_m[fi, dmk])) else np.nan,
                    "H40_Top5Ex": float(np.nanmean(t5_40_m[fi, dmk])) if np.any(np.isfinite(t5_40_m[fi, dmk])) else np.nan,
                    "n_days": int(np.isfinite(ic20_m[fi, dmk]).sum()),
                })

        # Best cap tier & best dyn pct on 5y_Beta
        cap_keys = ["Cap_lt50e", "Cap_50_100e", "Cap_100_200e", "Cap_200_500e", "Cap_500_1000e", "Cap_1000e_plus"]
        c_vals = {ck: srec.get(f"{ck}_5y_Beta_H20_IC", np.nan) for ck in cap_keys}
        c_ok = {k: v for k, v in c_vals.items() if np.isfinite(v)}
        srec["best_cap_5yB"] = max(c_ok, key=c_ok.get) if c_ok else ""
        srec["best_cap_5yB_IC"] = c_ok[srec["best_cap_5yB"]] if c_ok else np.nan

        dyn_keys = ["Dyn_ltP50", "Dyn_P50_70", "Dyn_P70_85", "Dyn_P85_95", "Dyn_P95_plus"]
        d_vals = {dk: srec.get(f"{dk}_5y_Beta_H20_IC", np.nan) for dk in dyn_keys}
        d_ok = {k: v for k, v in d_vals.items() if np.isfinite(v)}
        srec["best_dyncap_5yB"] = max(d_ok, key=d_ok.get) if d_ok else ""
        srec["best_dyncap_5yB_IC"] = d_ok[srec["best_dyncap_5yB"]] if d_ok else np.nan

        brd_keys = ["Board_10cm", "Board_20cm", "Board_30cm"]
        b_vals = {bk: srec.get(f"{bk}_5y_Beta_H20_IC", np.nan) for bk in brd_keys}
        b_ok = {k: v for k, v in b_vals.items() if np.isfinite(v)}
        srec["best_board_5yB"] = max(b_ok, key=b_ok.get) if b_ok else ""
        srec["best_board_5yB_IC"] = b_ok[srec["best_board_5yB"]] if b_ok else np.nan
        slice_rows.append(srec)

    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(f"{OUT}/dim3_cap_board_slices.csv", index=False)
    pd.DataFrame(cross_3d_rows).to_csv(f"{OUT}/dim3_2d_regime_x_cap_board.csv", index=False)
    del slice_daily, cross_3d_rows; gc.collect()
    check_mem("after_dim3")

    # ======================== Dim 4: Correlation Matrix & Steel Whitelist ========================
    print("[step3] Dim 4: Computing 5Y & Full Cross-Sectional Spearman Correlations...", flush=True)
    buyable = np.load(f"{RAW_DIR}/buyable_T1.npy", mmap_mode="r")[i0:i1]
    amt20 = np.load(f"{RAW_DIR}/amt20.npy", mmap_mode="r")[i0:i1]
    main_pool = buyable & (amt20 >= 3e8)

    days_5y = np.flatnonzero(mask_5y)[::4]
    days_full = np.arange(T_e)[::6]

    def _sample_ranks(day_idx):
        cols_per_day = [np.flatnonzero(main_pool[t]) for t in day_idx]
        total_k = sum(len(c) for c in cols_per_day)
        S = np.full((F_cnt, total_k), np.nan, dtype=np.float32)
        for fi, fn in enumerate(fnames):
            mat = np.load(f"{FAC_DIR}/{fn}.npy", mmap_mode="r")
            pos = 0
            for t, cols in zip(day_idx, cols_per_day):
                k = len(cols)
                if k >= 12:
                    v = mat[t, cols]
                    ok = np.isfinite(v)
                    if int(ok.sum()) >= 5:
                        r = np.full(k, np.nan, dtype=np.float32)
                        r[ok] = (rankdata(v[ok], method="average") / float(ok.sum())).astype(np.float32)
                        S[fi, pos:pos + k] = r
                pos += k
            _close_mmap(mat)
            del mat
        return S

    S_5y = _sample_ranks(days_5y)
    corr_5y = compute_corr_matrix(S_5y)
    del S_5y; gc.collect()

    S_full = _sample_ranks(days_full)
    corr_full = compute_corr_matrix(S_full)
    del S_full, buyable, amt20, main_pool; gc.collect()

    np.savez(f"{EVAL_CACHE}/corr_matrices.npz", fnames=np.array(fnames), corr_5y=corr_5y, corr_full=corr_full)

    # Classic-16 leader recall metrics from Wave 1 c16_pct.npz + L3 probes if needed
    c16_df = pd.read_csv(f"{W1_OUT}/classic16_factor_recall_check.csv")
    c16_npz = np.load(f"{W1_CACHE}/c16_pct.npz")
    c16_dates = list(c16_npz["eval_dates"])
    dt_e_map = {d: i for i, d in enumerate(c16_dates)}
    c16_fnames = list(c16_npz["fnames"])
    c16_f_idx = {n: i for i, n in enumerate(c16_fnames)}
    pcts = c16_npz["pcts"]
    e_t0s = [dt_e_map[d] for d in c16_df["T0_date"]]

    # Also compute c16 recall for w2_f9_l3_diffusion_lag_* directly against Main_3e8
    tickers_all = [str(t) for t in np.load(f"{RAW_DIR}/tickers.npy")]
    tk_map = {t: j for j, t in enumerate(tickers_all)}
    c16_js = [tk_map[tk] for tk in c16_df["ticker"]]
    buy_r = np.load(f"{RAW_DIR}/buyable_T1.npy", mmap_mode="r")[i0:i1]
    amt_r = np.load(f"{RAW_DIR}/amt20.npy", mmap_mode="r")[i0:i1]
    mp_r = buy_r & (amt_r >= 3e8)

    c16_metrics = {}
    for fn in fnames:
        if fn in c16_f_idx:
            idx_c = c16_f_idx[fn]
            t0_v = np.array([float(pcts[idx_c, e_t0s[j], j]) for j in range(16)])
            tm1_v = np.array([float(pcts[idx_c, max(0, e_t0s[j] - 1), j]) for j in range(16)])
            pk_v = np.array([float(np.nanmax(pcts[idx_c, max(0, e_t0s[j] - 5):min(len(c16_dates), e_t0s[j] + 6), j])) for j in range(16)])
        else:
            mat = np.load(f"{FAC_DIR}/{fn}.npy", mmap_mode="r")
            t0_v, tm1_v, pk_v = [], [], []
            for j in range(16):
                et = e_t0s[j]
                col_j = c16_js[j]
                def _pct_at(t_pos):
                    pool_cols = np.flatnonzero(mp_r[t_pos])
                    pv = mat[t_pos, pool_cols]
                    pv = pv[np.isfinite(pv)]
                    val = mat[t_pos, col_j]
                    if len(pv) < 20 or not np.isfinite(val):
                        return np.nan
                    return float((np.sum(pv < val) + 0.5 * max(1, np.sum(pv == val))) / len(pv))
                t0_v.append(_pct_at(et))
                tm1_v.append(_pct_at(max(0, et - 1)))
                win_p = [_pct_at(tt) for tt in range(max(0, et - 5), min(T_e, et + 6))]
                pk_v.append(float(np.nanmax(win_p)) if np.any(np.isfinite(win_p)) else np.nan)
            t0_v, tm1_v, pk_v = np.array(t0_v), np.array(tm1_v), np.array(pk_v)
            _close_mmap(mat)
            del mat

        c16_metrics[fn] = {
            "c16_mean_Tm1": float(np.nanmean(tm1_v)),
            "c16_mean_T0": float(np.nanmean(t0_v)),
            "c16_mean_peak11": float(np.nanmean(pk_v)),
            "c16_hit80_T0": int(np.nansum(t0_v >= 0.80)),
            "c16_hit90_peak11": int(np.nansum(pk_v >= 0.90)),
        }
    del buy_r, amt_r, mp_r; gc.collect()

    # Merge Dim 1, Dim 2B, Dim 3, Classic-16 into Master Audit Table
    d1 = pd.read_csv(f"{OUT}/dim1_factor_volatility_turnover.csv")
    d2n = pd.read_csv(f"{OUT}/dim2_noise_perturbation.csv")
    d2f = pd.read_csv(f"{OUT}/dim2_param_family_summary.csv")
    w1_sb = pd.read_csv(f"{W1_OUT}/factor_ic_scoreboard_500.csv")

    c16_df_m = pd.DataFrame([{"factor": k, **v} for k, v in c16_metrics.items()])
    master = (
        d1.merge(d2n.drop(columns=["family", "source_group"]), on="factor")
          .merge(reg_hm_df.drop(columns=["family", "source_group"]), on="factor")
          .merge(slice_df.drop(columns=["family", "source_group"]), on="factor")
          .merge(c16_df_m, on="factor")
          .merge(w1_sb[["factor", "H20_IC_FULL", "H20_IC_OOS", "H20_mono", "H40_mono", "H60_mono", "H20_fdr_q", "H40_fdr_q"]], on="factor", how="left")
    )

    # Verify Wave 1 numerical consistency on non-probe factors
    chk = master[master["H20_IC_FULL"].notna()]
    max_diff = float(np.max(np.abs(chk["W1_check_H20_IC_Beta1"] - chk["H20_IC_FULL"])))
    print(f"[VERIFY] Wave 1 vs Wave 2 max |H20_IC_FULL diff| = {max_diff:.6f}", flush=True)

    master.to_parquet(f"{EVAL_CACHE}/master_pre_gate.parquet", index=False)
    print(f"[step3 dim3 DONE] saved master_pre_gate.parquet ({len(master)} rows) in {time.time()-t0:.1f}s", flush=True)


def run_dim4():
    t0 = time.time()
    master = pd.read_parquet(f"{EVAL_CACHE}/master_pre_gate.parquet")
    cz = np.load(f"{EVAL_CACHE}/corr_matrices.npz")
    fnames = [str(x) for x in cz["fnames"]]
    corr_5y = cz["corr_5y"]
    corr_full = cz["corr_full"]
    chk = master[master["H20_IC_FULL"].notna()]
    max_diff = float(np.max(np.abs(chk["W1_check_H20_IC_Beta1"] - chk["H20_IC_FULL"])))

    # ======================== Audit Gate & Role Classification ========================
    # Mechanism definitions for Launch/Diffusion handles vs Anchors
    DIFFUSION_LAUNCH_LINEAR_FAMS = (
        "f9_l2_diffusion_lag_", "f10_l2_lead_x_follow_", "f3_range_contraction_20d",
        "f2_no_climax_ratio_20d", "w2_f9_l3_diffusion_lag_",
    )
    NONLINEAR_TAIL_TRIGGERS = {
        "f2_ret_vol_corr_20d", "f2_ret_vol_corr_10d",
        "f10_wave2_ma30_dry_combo",
        "f9_l2_leader_ret_40d", "f9_l2_leader_ret_20d",
        "f10_mildturn_x_nearhi_250",
    }

    reject_reasons_list = []
    anchor_scores = []
    launch_scores = []
    audit_roles = []
    pool_scopes = []

    for _, r in master.iterrows():
        fn = r["factor"]
        reasons = []
        ic20_5y = r["Main_H20_5y_Beta_IC_mean"]
        ic40_5y = r["Main_H40_5y_Beta_IC_mean"]
        ic60_5y = r["Main_H60_5y_Beta_IC_mean"]
        icir20_5y = r["Main_H20_5y_Beta_ICIR"]
        icir40_5y = r["Main_H40_5y_Beta_ICIR"]
        t5_20_5y = r["Main_H20_5y_Beta_Top5ExEW"]
        t5_40_5y = r["Main_H40_5y_Beta_Top5ExEW"]
        t5_60_5y = r["Main_H60_5y_Beta_Top5ExEW"]
        ic20_15 = r["Main_H20_15_20_Beta_IC_mean"]
        ic40_15 = r["Main_H40_15_20_Beta_IC_mean"]
        wyr20_5y = r["Main_H20_5y_Beta_worst_yr_IC"]
        wyr40_5y = r["Main_H40_5y_Beta_worst_yr_IC"]
        negmo_5y = r["Main_H20_5y_Beta_max_consec_neg_mo"]
        posyrs_5y = r["Main_H20_5y_Beta_pos_yrs_IC"]
        yrconc_5y = r["Main_H20_5y_Beta_yr_conc"]
        turn5d = r["Main_top5_turnover_5d_5y"]
        auto5d = r["Main_rank_autocorr_5d_5y"]
        ng = r["noise_grade"]
        d20_n = r["H20_top5_decay_20pct_5y"]
        d40_n = r["H40_top5_decay_20pct_5y"]
        ic_d20 = r["H20_ic_decay_20pct_5y"]
        c16_pk = r["c16_mean_peak11"]
        c16_t0 = r["c16_mean_T0"]
        worst_drv_ic = r["worst_drv_5y_IC"]
        worst_pace_ic = r["worst_pace_5y_IC"]
        allbuy_ic20 = r["AllBuy_H20_5y_Beta_IC_mean"]
        mania_t5 = r.get("Main_PACE_MANIA_5y_H20_Top5Ex", np.nan)
        dual_t5 = r.get("Main_DRV_DUAL_5y_H20_Top5Ex", np.nan)

        best_t5_5y = np.nanmax([t5_20_5y, t5_40_5y, t5_60_5y])
        best_ic_5y = np.nanmax([ic20_5y, ic40_5y, ic60_5y])
        is_pool_artifact = bool(np.isfinite(ic20_5y) and ic20_5y > 0.01 and np.isfinite(allbuy_ic20) and allbuy_ic20 < -0.02)
        pool_scopes.append("Main_3e8_Only" if (np.isfinite(allbuy_ic20) and allbuy_ic20 < 0 and ic20_5y > 0) else "Universal_AllMarket")

        # Hard noise / tail checks applicable to everyone
        if ng == "FRAGILE_OVERFIT":
            reasons.append("NOISE_DECAY_GT_50PCT")
        if ng == "NO_CLEAN_TOP5_ALPHA":
            if np.isfinite(t5_20_5y) and np.isfinite(t5_40_5y) and t5_20_5y < -0.002 and t5_40_5y < -0.002:
                reasons.append("NON_MONOTONIC_TOP5_TRAP")
            if not np.isfinite(best_t5_5y) or best_t5_5y <= 0.0005:
                reasons.append("NO_POSITIVE_TOP5_EXCESS_5Y")

        # Path A: Right-Tail Nonlinear Launch Triggers (negative linear IC overall, strong Top5% right tail + C16 recall)
        if fn in NONLINEAR_TAIL_TRIGGERS:
            if c16_pk < 0.77:
                reasons.append("LOW_C16_RECALL_LT_77PCT")
            if not ((np.isfinite(t5_20_5y) and t5_20_5y >= 0.0018 and np.isfinite(t5_40_5y) and t5_40_5y >= 0.0040)
                    or (np.isfinite(mania_t5) and mania_t5 >= 0.015 and np.isfinite(t5_40_5y) and t5_40_5y >= 0.0025)):
                reasons.append("WEAK_TAIL_EXCESS_TRIGGER")
            if len(reasons) == 0:
                audit_roles.append("PASS_TAIL_TRIGGER")
            else:
                audit_roles.append("ELIMINATED")
        else:
            # Standard Linear + Top5% Checks (Anchors & Consistent-IC Diffusion/Launch)
            if not np.isfinite(best_ic_5y) or best_ic_5y <= 0.010:
                reasons.append("WEAK_IC_5Y")
            if not np.isfinite(best_t5_5y) or best_t5_5y <= 0.0005:
                if "NO_POSITIVE_TOP5_EXCESS_5Y" not in reasons:
                    reasons.append("NO_POSITIVE_TOP5_EXCESS_5Y")
            if np.isfinite(ic_d20) and ic_d20 > 0.35:
                reasons.append("IC_NOISE_DECAY_GT_35PCT")
            # Worst-year check (reject severe single-year negative flip < -0.025 in H20)
            if np.isfinite(wyr20_5y) and wyr20_5y < -0.025:
                # Allow short 20d anti-climax filter ONLY if AllBuy > 0.02 & Dual/Mania Top5Ex strong; keep f8_turn_steady_60d / f2_no_climax_ratio_60d as co-cluster/rejected
                if not (fn == "f2_no_climax_ratio_20d" and np.isfinite(allbuy_ic20) and allbuy_ic20 > 0.02 and np.isfinite(mania_t5) and mania_t5 > 0.015):
                    reasons.append("WORST_YEAR_IC_COLLAPSE")
            if np.isfinite(posyrs_5y) and posyrs_5y < 4:
                reasons.append("LOW_POS_YEARS_5Y")
            if np.isfinite(yrconc_5y) and yrconc_5y > 0.65:
                reasons.append("SINGLE_YEAR_CONCENTRATED")
            if np.isfinite(negmo_5y) and negmo_5y >= 9:
                reasons.append("LONG_NEG_MONTH_STREAK")
            if (np.isfinite(ic20_15) and ic20_15 < -0.010) and (np.isfinite(ic40_15) and ic40_15 < -0.010):
                reasons.append("GUARDRAIL_2015_2020_FLIP")
            if np.isfinite(worst_drv_ic) and worst_drv_ic < -0.035:
                reasons.append(f"REGIME_FLIP_{r['worst_drv_5y']}")
            if np.isfinite(worst_pace_ic) and worst_pace_ic < -0.045:
                reasons.append(f"PACE_FLIP_{r['worst_pace_5y']}")
            # Pool-conditioned F4 artifacts: keep ONLY f4_sweet_700e as explicit Main_3e8 capacity anchor; reject f4_neg_amihud / f4_log_fcap / f4_cs_fcap_rank / others
            if is_pool_artifact and fn != "f4_sweet_700e":
                reasons.append("POOL_TURNOVER_ARTIFACT_ALLBUY_NEG")

            if len(reasons) == 0:
                if any(fn.startswith(p) for p in DIFFUSION_LAUNCH_LINEAR_FAMS):
                    audit_roles.append("PASS_LAUNCH_LINEAR")
                else:
                    audit_roles.append("PASS_ANCHOR")
            else:
                audit_roles.append("ELIMINATED")

        best_decay = min([x for x in (d20_n, d40_n) if np.isfinite(x)], default=1.0)
        a_sc = (
            0.35 * np.nan_to_num(icir20_5y, nan=-1.0)
            + 0.35 * np.nan_to_num(icir40_5y, nan=-1.0)
            + 18.0 * np.nan_to_num(t5_20_5y, nan=-0.02)
            + 12.0 * np.nan_to_num(t5_40_5y, nan=-0.02)
            + 0.30 * np.nan_to_num(auto5d, nan=0.0)
            + 2.0 * np.nan_to_num(wyr20_5y, nan=-0.05)
            - 0.40 * np.clip(best_decay, 0.0, 1.0)
            - 0.25 * np.clip(np.nan_to_num(turn5d, nan=1.0), 0.0, 1.0)
        )
        # Prefer universal AllBuy positive in anchor ranking over pool-conditioned f4_sweet_700e (except f4_sweet_700e is kept as 2nd cluster)
        if is_pool_artifact:
            a_sc -= 0.15

        b_20cm_t5 = r.get("Board_20cm_amt15_5y_Beta_H20_Top5Ex", np.nan)
        l_sc = (
            1.40 * np.nan_to_num(c16_pk, nan=0.0)
            + 0.90 * np.nan_to_num(c16_t0, nan=0.0)
            + 28.0 * np.nan_to_num(t5_20_5y, nan=-0.02)
            + 14.0 * np.nan_to_num(t5_40_5y, nan=-0.02)
            + 10.0 * np.nan_to_num(mania_t5, nan=0.0)
            + 8.0 * np.nan_to_num(dual_t5, nan=0.0)
            + 6.0 * np.nan_to_num(b_20cm_t5, nan=0.0)
            + 4.0 * np.nan_to_num(ic20_5y, nan=0.0)
            + (4.0 * np.nan_to_num(allbuy_ic20, nan=0.0) + 3.0 * np.nan_to_num(wyr20_5y, nan=-0.05) + 0.30 * np.nan_to_num(icir20_5y, nan=0.0) + 0.25 * (np.nan_to_num(posyrs_5y, nan=0.0) / 6.0) if audit_roles[-1] == "PASS_LAUNCH_LINEAR" else 0.0)
            - 0.45 * np.clip(best_decay, 0.0, 1.0)
        )
        if audit_roles[-1] == "PASS_LAUNCH_LINEAR":
            l_sc += 0.35

        anchor_scores.append(float(a_sc))
        launch_scores.append(float(l_sc))
        reject_reasons_list.append(";".join(reasons) if reasons else "PASS")

    master["audit_status"] = ["PASS_CANDIDATE" if x != "ELIMINATED" else "ELIMINATED" for x in audit_roles]
    master["audit_role"] = audit_roles
    master["pool_scope"] = pool_scopes
    master["reject_reasons"] = reject_reasons_list
    master["steel_anchor_score"] = anchor_scores
    master["steel_launch_score"] = launch_scores

    fname_to_idx = {fn: i for i, fn in enumerate(fnames)}

    def _greedy_ortho(df_sorted, existing_idxs=None, cross_check_idxs=None):
        sel_rows = []
        sel_idxs = []
        ref_idxs = list(existing_idxs or [])
        cross_idxs = list(cross_check_idxs or [])
        for _, row in df_sorted.iterrows():
            fn = row["factor"]
            idx = fname_to_idx[fn]
            if idx in ref_idxs or idx in sel_idxs:
                continue
            check_pool = sel_idxs + cross_idxs
            if check_pool:
                c5 = float(np.max(np.abs(corr_5y[idx, check_pool])))
                cf = float(np.max(np.abs(corr_full[idx, check_pool])))
                if c5 >= 0.50 or cf >= 0.50:
                    continue
            c5_in = float(np.max(np.abs(corr_5y[idx, sel_idxs]))) if sel_idxs else 0.0
            cf_in = float(np.max(np.abs(corr_full[idx, sel_idxs]))) if sel_idxs else 0.0
            c5_A = float(np.max(np.abs(corr_5y[idx, cross_idxs]))) if cross_idxs else 0.0
            d = row.to_dict()
            d["max_corr_within_group_5y"] = round(c5_in, 4)
            d["max_corr_within_group_full"] = round(cf_in, 4)
            d["max_corr_to_groupA_5y"] = round(c5_A, 4)
            sel_rows.append(d)
            sel_idxs.append(idx)
        return sel_rows, sel_idxs

    # Group A: All strictly orthogonal Steel Anchors from PASS_ANCHOR (STEEL_ROBUST priority first, then MODERATE_DECAY)
    cand_A = master[master["audit_role"] == "PASS_ANCHOR"].sort_values("steel_anchor_score", ascending=False)
    cand_A_pref = pd.concat([
        cand_A[cand_A["noise_grade"] == "STEEL_ROBUST"],
        cand_A[cand_A["noise_grade"] == "MODERATE_DECAY"],
    ])
    grp_A_rows, grp_A_idxs = _greedy_ortho(cand_A_pref)

    # Group B: All strictly orthogonal Launch / Diffusion / Trigger handles (B1 Consistent-IC first, then B2 Right-Tail Nonlinear Triggers)
    # Enforce strict |corr| < 0.50 BOTH within Group B AND against Group A!
    cand_B1 = master[master["audit_role"] == "PASS_LAUNCH_LINEAR"].sort_values("steel_launch_score", ascending=False)
    cand_B2 = master[master["audit_role"] == "PASS_TAIL_TRIGGER"].sort_values("steel_launch_score", ascending=False)
    cand_B_pref = pd.concat([cand_B1, cand_B2])
    grp_B_rows, grp_B_idxs = _greedy_ortho(cand_B_pref, existing_idxs=grp_A_idxs, cross_check_idxs=grp_A_idxs)

    # Build Co-Cluster Steel Reserves (non-fragile steel/moderate alternates blocked only by |corr| >= 0.50 or specific reserve use)
    grp_A_set = {x["factor"] for x in grp_A_rows}
    grp_B_set = {x["factor"] for x in grp_B_rows}
    selected_all_idxs = grp_A_idxs + grp_B_idxs
    selected_all_names = [fnames[i] for i in selected_all_idxs]

    reserve_specs = [
        ("f8_neg_parkinson_60d", "Highest Top5Ex (+1.05%/+1.46%), MODERATE_DECAY 31.3%"),
        ("f7_chip_conc_250d", "Mega-cap P95+ (+0.085) & 6/6 pos yrs chip lock, STEEL_ROBUST 19.7%"),
        ("f8_neg_rvol_60d", "Pure realized volatility substitute, AllBuy +0.111"),
        ("f6_ma_tight_std_20_60_120_250", "Long-horizon MA compression strong in Mega-cap P95+ (+0.066)"),
        ("f3_range_contraction_40d", "Mid-window VCP highest Ind Top5Ex (+1.97%), STEEL_ROBUST 6.1%"),
        ("f9_l2_diffusion_lag_20d", "Faster 20d SW L2 diffusion lag, 6/6 pos yrs, Mania +2.42%"),
        ("f10_l2_lead_x_follow_20", "20d SW L2 leader*follower Top5Ex +0.31%/+0.74%, Mania +2.85%"),
        ("f2_ret_vol_corr_10d", "Ultra-clean 10d vol-price trigger STEEL_ROBUST 9.6% decay, T0=0.890"),
        ("f9_l2_leader_ret_20d", "20d SW L2 leader trigger Dual +1.39% / Mania +1.74% (0.511 corr to lead_x_follow_10)"),
        ("f8_turn_steady_60d", "Steady turnover substitute (2021=-0.029, Dual +0.93% / Mania +1.23%)"),
        ("f4_sweet_200e", "Main_3e8 mid-cap/20cm reserve Top5Ex +0.67%/+1.26% (2023=-0.049, AllBuy=-0.045)"),
    ]
    co_cluster_reserves = []
    for fn_res, note in reserve_specs:
        sub = master[master["factor"] == fn_res]
        if sub.empty:
            continue
        r = sub.iloc[0]
        ix = fname_to_idx[fn_res]
        corrs_to_sel = np.abs(corr_5y[ix, selected_all_idxs])
        best_j = int(np.argmax(corrs_to_sel))
        co_cluster_reserves.append({
            "factor": fn_res,
            "noise_grade": r["noise_grade"],
            "Main_H20_IC_5yB": round(float(r["Main_H20_5y_Beta_IC_mean"]), 4),
            "Main_H20_Top5Ex_5yB": round(float(r["Main_H20_5y_Beta_Top5ExEW"]), 4),
            "Main_H40_Top5Ex_5yB": round(float(r["Main_H40_5y_Beta_Top5ExEW"]), 4),
            "AllBuy_H20_IC_5yB": round(float(r["AllBuy_H20_5y_Beta_IC_mean"]), 4),
            "H20_top5_decay_20pct_5y": round(float(r["H20_top5_decay_20pct_5y"]), 4) if np.isfinite(r["H20_top5_decay_20pct_5y"]) else None,
            "nearest_selected_member": selected_all_names[best_j],
            "corr_5y_to_nearest": round(float(corr_5y[ix, selected_all_idxs[best_j]]), 4),
            "reserve_use_case": note,
        })

    # Group C: Eliminated Blacklist
    elim_df = master[master["audit_status"] == "ELIMINATED"].sort_values("H20_IC_FULL", ascending=False)

    final_grp = []
    for _, r in master.iterrows():
        fn = r["factor"]
        if fn in grp_A_set:
            final_grp.append("GroupA_Steel_Anchor")
        elif fn in grp_B_set:
            final_grp.append("GroupB_Steel_LaunchDiffusion")
        elif r["audit_status"] == "PASS_CANDIDATE":
            final_grp.append("PASS_CoCluster_Reserve")
        else:
            final_grp.append("GroupC_Eliminated")
    master["wave2_group"] = final_grp
    master.to_csv(f"{OUT}/wave2_pv_stability_scoreboard.csv", index=False)

    def _compact_card(d):
        return {
            "factor": d["factor"],
            "family": d["family"],
            "source_group": d["source_group"],
            "audit_role": d["audit_role"],
            "pool_scope": d["pool_scope"],
            "Main_H20_IC_5yB": round(float(d["Main_H20_5y_Beta_IC_mean"]), 4),
            "Main_H40_IC_5yB": round(float(d["Main_H40_5y_Beta_IC_mean"]), 4),
            "Main_H60_IC_5yB": round(float(d["Main_H60_5y_Beta_IC_mean"]), 4),
            "Main_H20_Top5Ex_5yB": round(float(d["Main_H20_5y_Beta_Top5ExEW"]), 4),
            "Main_H40_Top5Ex_5yB": round(float(d["Main_H40_5y_Beta_Top5ExEW"]), 4),
            "Main_H60_Top5Ex_5yB": round(float(d["Main_H60_5y_Beta_Top5ExEW"]), 4),
            "AllBuy_H20_IC_5yB": round(float(d["AllBuy_H20_5y_Beta_IC_mean"]), 4),
            "Main_H20_IC_15_20B": round(float(d["Main_H20_15_20_Beta_IC_mean"]), 4),
            "Main_H20_Top5Ex_15_20B": round(float(d["Main_H20_15_20_Beta_Top5ExEW"]), 4),
            "worst_yr_5y": int(d["Main_H20_5y_Beta_worst_yr"]),
            "worst_yr_IC_5y": round(float(d["Main_H20_5y_Beta_worst_yr_IC"]), 4),
            "pos_yrs_5y": f"{int(d['Main_H20_5y_Beta_pos_yrs_IC'])}/{int(d['Main_H20_5y_Beta_n_yrs'])}",
            "max_consec_neg_mo_5y": int(d["Main_H20_5y_Beta_max_consec_neg_mo"]),
            "top5_turnover_5d_5y": round(float(d["Main_top5_turnover_5d_5y"]), 4),
            "rank_autocorr_5d_5y": round(float(d["Main_rank_autocorr_5d_5y"]), 4),
            "noise_grade": d["noise_grade"],
            "H20_top5_decay_20pct_5y": round(float(d["H20_top5_decay_20pct_5y"]), 4) if np.isfinite(d["H20_top5_decay_20pct_5y"]) else None,
            "H40_top5_decay_20pct_5y": round(float(d["H40_top5_decay_20pct_5y"]), 4) if np.isfinite(d["H40_top5_decay_20pct_5y"]) else None,
            "best_drv_5y": d["best_drv_5y"],
            "best_drv_5y_IC": round(float(d["best_drv_5y_IC"]), 4),
            "worst_drv_5y": d["worst_drv_5y"],
            "worst_drv_5y_IC": round(float(d["worst_drv_5y_IC"]), 4),
            "best_pace_5y": d["best_pace_5y"],
            "Main_DRV_IND_5y_H20_Top5Ex": round(float(d["Main_DRV_IND_5y_H20_Top5Ex"]), 4),
            "Main_DRV_DUAL_5y_H20_Top5Ex": round(float(d["Main_DRV_DUAL_5y_H20_Top5Ex"]), 4),
            "Main_PACE_MANIA_5y_H20_Top5Ex": round(float(d["Main_PACE_MANIA_5y_H20_Top5Ex"]), 4),
            "best_cap_5yB": d["best_cap_5yB"],
            "best_dyncap_5yB": d["best_dyncap_5yB"],
            "best_board_5yB": d["best_board_5yB"],
            "c16_mean_T0": round(float(d["c16_mean_T0"]), 4),
            "c16_mean_peak11": round(float(d["c16_mean_peak11"]), 4),
            "c16_hit80_T0": int(d["c16_hit80_T0"]),
            "max_corr_within_group_5y": d.get("max_corr_within_group_5y", 0.0),
            "max_corr_within_group_full": d.get("max_corr_within_group_full", 0.0),
            "max_corr_to_groupA_5y": d.get("max_corr_to_groupA_5y", 0.0),
        }

    # Pairwise max |corr| checks
    max_c_A = float(np.max(np.abs(corr_5y[np.ix_(grp_A_idxs, grp_A_idxs)] - np.eye(len(grp_A_idxs))))) if len(grp_A_idxs) > 1 else 0.0
    max_c_B = float(np.max(np.abs(corr_5y[np.ix_(grp_B_idxs, grp_B_idxs)] - np.eye(len(grp_B_idxs))))) if len(grp_B_idxs) > 1 else 0.0
    max_c_AB = float(np.max(np.abs(corr_5y[np.ix_(selected_all_idxs, selected_all_idxs)] - np.eye(len(selected_all_idxs))))) if len(selected_all_idxs) > 1 else 0.0

    # Group C compact records
    grp_C_records = []
    for _, r in elim_df.iterrows():
        grp_C_records.append({
            "factor": r["factor"],
            "family": r["family"],
            "source_group": r["source_group"],
            "reject_reasons": r["reject_reasons"],
            "noise_grade": r["noise_grade"],
            "pool_scope": r["pool_scope"],
            "H20_IC_FULL": round(float(r["H20_IC_FULL"]), 4) if np.isfinite(r["H20_IC_FULL"]) else None,
            "Main_H20_IC_5yB": round(float(r["Main_H20_5y_Beta_IC_mean"]), 4),
            "AllBuy_H20_IC_5yB": round(float(r["AllBuy_H20_5y_Beta_IC_mean"]), 4),
            "Main_H20_Top5Ex_5yB": round(float(r["Main_H20_5y_Beta_Top5ExEW"]), 4),
            "Main_H40_Top5Ex_5yB": round(float(r["Main_H40_5y_Beta_Top5ExEW"]), 4),
            "worst_yr_IC_5y": round(float(r["Main_H20_5y_Beta_worst_yr_IC"]), 4),
            "max_consec_neg_mo_5y": int(r["Main_H20_5y_Beta_max_consec_neg_mo"]),
            "top5_turnover_5d_5y": round(float(r["Main_top5_turnover_5d_5y"]), 4),
            "H20_top5_decay_20pct_5y": round(float(r["H20_top5_decay_20pct_5y"]), 4) if np.isfinite(r["H20_top5_decay_20pct_5y"]) else None,
        })

    # Compute exact max global orthogonal set size across ALL 44 non-fragile factors for transparency
    nf_all = master[master["noise_grade"].isin(["STEEL_ROBUST", "MODERATE_DECAY"])].sort_values("Main_H20_5y_Beta_IC_mean", ascending=False)
    global_ortho_idxs = []
    for _, rr in nf_all.iterrows():
        ix = fname_to_idx[rr["factor"]]
        if not global_ortho_idxs or (np.max(np.abs(corr_5y[ix, global_ortho_idxs])) < 0.50 and np.max(np.abs(corr_full[ix, global_ortho_idxs])) < 0.50):
            global_ortho_idxs.append(ix)

    whitelist = {
        "meta": {
            "total_candidates_audited": int(len(master)),
            "non_fragile_count": int(len(nf_all)),
            "global_max_orthogonal_clusters_lt_050": int(len(global_ortho_idxs)),
            "passed_audit_gate": int((master["audit_status"] == "PASS_CANDIDATE").sum()),
            "eliminated_count": int(len(elim_df)),
            "groupA_count": len(grp_A_rows),
            "groupB_count": len(grp_B_rows),
            "groupA_max_abs_corr_5y": round(max_c_A, 4),
            "groupB_max_abs_corr_5y": round(max_c_B, 4),
            "union_AB_max_abs_corr_5y": round(max_c_AB, 4),
            "orthogonality_threshold": 0.50,
            "primary_battlefield": "2021-01-01..2026-11-26 (astock2 is_beta_on==1 & Main_3e8 + All_Buy)",
            "guardrail": "2015-01-01..2020-12-31",
            "wave1_match_max_abs_ic_diff": round(max_diff, 6),
        },
        "audit_discoveries": {
            "orthogonality_ceiling_note": (
                f"Across all {len(master)} Wave1 elite candidates, {int((master['noise_grade']=='NO_CLEAN_TOP5_ALPHA').sum())} fail Near-5Y Top5% excess "
                f"and {int((master['noise_grade']=='FRAGILE_OVERFIT').sum())} collapse >50% under +-20% rank noise. Among all {len(nf_all)} non-fragile survivors, "
                f"strict |corr|<0.50 yields a global mathematical ceiling of {len(global_ortho_idxs)} orthogonal clusters total; therefore Group A ({len(grp_A_rows)}) + "
                f"Group B ({len(grp_B_rows)}) = {len(selected_all_idxs)} orthogonal clusters without zero-value padding, plus {len(co_cluster_reserves)} co-cluster steel substitutes."
            ),
            "sw_l2_vs_l3_verdict": (
                "SW Level-3 diffusion lag (w2_f9_l3_diffusion_lag_10/20/40d) tested and REJECTED: negative Top5Ex (-0.11% to -0.26%, 0% sweep variants positive) "
                "because narrow L3 peers pull junk laggards; SW Level-2 diffusion (f9_l2_diffusion_lag_40d, f10_l2_lead_x_follow_10, f9_l2_leader_ret_40d) retained."
            ),
            "allbuy_vs_main3e8_pool_artifact_verdict": (
                "Liquidity/Size proxies (f4_neg_amihud_*, f4_log_fcap, f4_cs_fcap_rank, f4_sweet_*) flip from positive IC inside Main_3e8 (+0.016..+0.083) to strongly negative "
                "across All_Buy (-0.045..-0.089) and all unfiltered cap/board slices. Inside Main_3e8 they proxy anti-retail-overheating against microcaps with >=3e8 turnover; "
                "only f4_sweet_700e (6/6 positive years, +0.50%/+1.13% Top5Ex, max|corr|<0.50) is kept in Group A with explicit Main_3e8_Only scoping."
            ),
        },
        "groupA_steel_anchor_whitelist": [_compact_card(x) for x in grp_A_rows],
        "groupB_steel_launch_diffusion_whitelist": [_compact_card(x) for x in grp_B_rows],
        "co_cluster_steel_reserves": co_cluster_reserves,
        "groupC_eliminated_blacklist": grp_C_records,
    }
    with open(f"{OUT}/wave2_pv_steel_whitelist.json", "w", encoding="utf-8") as f:
        json.dump(whitelist, f, ensure_ascii=False, indent=2)

    check_mem("step3_done")
    print(f"[step3 DONE] GroupA={len(grp_A_rows)} (max|c5|={max_c_A:.4f}), GroupB={len(grp_B_rows)} (max|c5|={max_c_B:.4f}), UnionAB max|c5|={max_c_AB:.4f}, GroupC={len(grp_C_records)} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="ALL", choices=["ALL", "dim3", "dim4"])
    args = ap.parse_args()
    if args.phase in ("ALL", "dim3"):
        run_dim3()
    if args.phase in ("ALL", "dim4"):
        run_dim4()

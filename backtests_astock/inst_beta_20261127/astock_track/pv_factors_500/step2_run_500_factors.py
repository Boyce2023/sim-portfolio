#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_run_500_factors.py
Supports --worker TAGS (e.g. F1,F2) for 4-way multi-core parallelism on 32GB M5,
and --merge to build F10, apply BH-FDR, and export factor_ic_scoreboard_500.csv.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
CACHE = f"{OUT}/_cache"
sys.path.insert(0, OUT)

from factor_eval_core import FactorEvaluator, bh_fdr
from factors_common import build_base_tensors
from factors_f1_f3 import build_f1, build_f2, build_f3
from factors_f4_f6 import build_f4, build_f5, build_f6
from factors_f7_f10 import build_f7, build_f8, build_f9, build_f10

F10_DEPS = {
    "f4_amt_rank_leap_5_60", "f4_amt_rank_leap_5_20", "f2_smooth_trend_20d",
    "f2_smooth_trend_40d", "f2_smooth_trend_60d", "f2_trend_r2_20d", "f2_trend_r2_60d",
    "f1_down_ex_300_60d", "f1_down_ex_300_120d", "f1_down_pos_hit_60d",
    "f7_low_overhead_turn_60d", "f7_low_overhead_turn_120d", "f7_low_overhead_turn_250d",
    "f7_low_overhead_amt_120d", "f7_low_overhead_amt_250d",
    "f2_mild_turn_accum_40d", "f1_dist_hi_60d", "f1_dist_hi_120d", "f1_dist_hi_250d",
    "f2_obv_slope_20d", "f3_neg_atr_ratio_5_20", "f3_neg_atr_ratio_10_60",
    "f4_self_amt_mult_5_60", "f4_self_amt_mult_1_60", "f3_bb_squeeze_120d",
    "f6_box_brk_bin_20d", "f3_vcp_3stage", "f6_box_brk_cont_60d",
    "f1_ex_300_5d", "f1_ex_300_3d", "f1_ex_300_40d", "f1_ex_300_60d",
    "f4_sweet_350e", "f4_sweet_500e", "f4_sweet_200_700_band",
    "f5_big_nonzt_3p_20d", "f4_cs_amt_rank_20d", "f4_cs_amt_rank_60d",
    "f1_ex_mktmed_5d", "f5_clv_amt_wt_20d", "f5_clv_amt_wt_60d",
    "f9_peer60_ret_10d", "f9_peer60_ret_20d", "f9_peer60_ret_40d",
    "f9_peer60_diffusion_10d", "f9_peer60_diffusion_20d", "f9_peer60_diffusion_40d",
    "f9_l2_leader_ret_10d", "f9_l2_leader_ret_20d",
    "f9_l2_diffusion_lag_10d", "f9_l2_diffusion_lag_20d",
    "f5_nonzt_cumret_20d", "f5_nonzt_cumret_60d", "f4_amihud_improve_10_60",
    "f5_super_nonzt_5p_20d", "f5_tail_rush_20d", "f5_nonzt_newhigh_40d", "f5_intraday_oc_mean_20d",
    "f6_ma_tight_std_5_10_20_60", "f6_ma_tight_rng_5_60", "f6_ma_tight_std_10_20_60_120",
    "f6_mom_accel_20_120", "f6_mom_accel_40_120", "f8_skew_20d", "f8_skew_60d",
    "f1_rs300_dist_hi_60d", "f1_rs300_dist_hi_120d", "f1_neg_down_beta_60d", "f1_neg_down_beta_120d",
    "f3_minervini_score", "f5_board_lim_pct", "f5_board_lim_x_ret20", "f5_20_30cm_x_amtrank",
    "f5_clv_mean_20d", "f5_clv_mean_5d", "f3_wave2_ma20_cont", "f3_wave2_ma10_cont",
    "f3_wave2_ma30_cont", "f3_wave2_engulf_ma20", "f3_pullback_dry_amt_20d", "f8_body_ratio_5d",
    "f2_up_dn_amt_ratio_20d", "f9_l2_ew_ret_20d",
}

BUILDERS = {
    "F1": build_f1, "F2": build_f2, "F3": build_f3,
    "F4": build_f4, "F5": build_f5, "F6": build_f6,
    "F7": build_f7, "F8": build_f8, "F9": build_f9,
}


def record_c16(fdict, eval_t, main_pool_eval, c16_cols, c16_pct_store):
    for fname, (_, _, mat) in fdict.items():
        sub_m = mat[eval_t]
        vals_p = np.where(main_pool_eval, sub_m, np.nan)
        fin_p = np.isfinite(vals_p)
        n_ok = np.sum(fin_p, axis=1)
        v16 = sub_m[:, c16_cols]
        arr_out = np.full((len(eval_t), len(c16_cols)), np.nan, dtype=np.float16)
        ok_days = n_ok >= 20
        for ii in range(len(c16_cols)):
            vi = v16[:, ii:ii + 1]
            fin_i = ok_days & np.isfinite(vi[:, 0])
            if np.any(fin_i):
                with np.errstate(invalid="ignore"):
                    vp = vals_p[fin_i]
                    fp = fin_p[fin_i]
                    cnt_lt = np.sum(fp & (vp < vi[fin_i]), axis=1)
                    cnt_eq = np.sum(fp & (vp == vi[fin_i]), axis=1)
                arr_out[fin_i, ii] = ((cnt_lt + 0.5 * np.maximum(cnt_eq, 1.0)) / n_ok[fin_i]).astype(np.float16)
        c16_pct_store[fname] = arr_out


def run_worker(tags):
    t0 = time.time()
    p = np.load(f"{CACHE}/panel_2d.npz")
    sw_lhb = np.load(f"{CACHE}/sw_lhb.npz")
    reg = pd.read_parquet(f"{CACHE}/regimes.parquet")
    with open(f"{CACHE}/meta_maps.json") as f:
        meta = json.load(f)

    tickers = list(p["tickers"])
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}
    c16_cols = np.array([tk_to_j[c[0]] for c in meta["classic16"]], dtype=np.int32)

    ev = FactorEvaluator(p, reg)
    b = build_base_tensors(p, reg, sw_lhb=sw_lhb)
    eval_t = np.flatnonzero(ev.date_str >= "2015-01-01")
    main_pool_eval = ev.pools["Main_3e8"][eval_t]
    print(f"[worker {tags}] Base ready in {time.time()-t0:.1f}s", flush=True)

    for tag in tags:
        tf = time.time()
        fdict = BUILDERS[tag](b)
        print(f"[{tag}] built {len(fdict)} factors in {time.time()-tf:.1f}s -> evaluating...", flush=True)
        te = time.time()
        corr_store = {}
        c16_pct_store = {}
        df_s = ev.evaluate_batch(fdict, corr_store=corr_store)
        record_c16(fdict, eval_t, main_pool_eval, c16_cols, c16_pct_store)
        df_s.to_csv(f"{CACHE}/part_{tag}.csv", index=False)

        fnames = list(corr_store.keys())
        np.savez(f"{CACHE}/corr_{tag}.npz", fnames=np.array(fnames),
                 samples=np.vstack([corr_store[k] for k in fnames]).astype(np.float32))
        np.savez(f"{CACHE}/c16_{tag}.npz", fnames=np.array(fnames),
                 pcts=np.stack([c16_pct_store[k] for k in fnames], axis=0))

        # Save F10 dependency matrices for this family
        deps_in_tag = {k: fdict[k][2] for k in fdict if k in F10_DEPS}
        if deps_in_tag:
            np.savez(f"{CACHE}/deps_{tag}.npz", **deps_in_tag)
        print(f"[{tag}] DONE in {time.time()-te:.1f}s", flush=True)
        del fdict, corr_store, c16_pct_store, deps_in_tag
        gc.collect()


def run_merge_and_f10():
    t0 = time.time()
    p = np.load(f"{CACHE}/panel_2d.npz")
    sw_lhb = np.load(f"{CACHE}/sw_lhb.npz")
    reg = pd.read_parquet(f"{CACHE}/regimes.parquet")
    with open(f"{CACHE}/meta_maps.json") as f:
        meta = json.load(f)

    tickers = list(p["tickers"])
    tk_to_j = {str(t): j for j, t in enumerate(tickers)}
    c16_cols = np.array([tk_to_j[c[0]] for c in meta["classic16"]], dtype=np.int32)

    ev = FactorEvaluator(p, reg)
    b = build_base_tensors(p, reg, sw_lhb=sw_lhb)
    eval_t = np.flatnonzero(ev.date_str >= "2015-01-01")
    main_pool_eval = ev.pools["Main_3e8"][eval_t]

    # Load F10 deps
    f10_cache = {}
    for tag in ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"):
        dp = f"{CACHE}/deps_{tag}.npz"
        if os.path.exists(dp):
            z = np.load(dp)
            for k in z.files:
                f10_cache[k] = ("DEP", 1, z[k])
    f10 = build_f10(b, f10_cache)
    print(f"[F10] built {len(f10)} factors -> evaluating...", flush=True)
    corr_10, c16_10 = {}, {}
    df_s10 = ev.evaluate_batch(f10, corr_store=corr_10)
    record_c16(f10, eval_t, main_pool_eval, c16_cols, c16_10)
    df_s10.to_csv(f"{CACHE}/part_F10.csv", index=False)
    fn10 = list(corr_10.keys())
    np.savez(f"{CACHE}/corr_F10.npz", fnames=np.array(fn10),
             samples=np.vstack([corr_10[k] for k in fn10]).astype(np.float32))
    np.savez(f"{CACHE}/c16_F10.npz", fnames=np.array(fn10),
             pcts=np.stack([c16_10[k] for k in fn10], axis=0))

    # Merge all 10 families
    all_tags = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]
    sb = pd.concat([pd.read_csv(f"{CACHE}/part_{t}.csv") for t in all_tags], ignore_index=True)
    for H in (10, 20, 40, 60):
        sb[f"H{H}_fdr_q"] = bh_fdr(sb[f"H{H}_pval"].values)
    sb.to_csv(f"{OUT}/factor_ic_scoreboard_500.csv", index=False)

    all_fn, all_sm, all_c16 = [], [], []
    for t in all_tags:
        cz = np.load(f"{CACHE}/corr_{t}.npz")
        c16z = np.load(f"{CACHE}/c16_{t}.npz")
        all_fn.append(cz["fnames"])
        all_sm.append(cz["samples"])
        all_c16.append(c16z["pcts"])

    np.savez(f"{CACHE}/corr_samples.npz", fnames=np.concatenate(all_fn), samples=np.vstack(all_sm))
    np.savez(f"{CACHE}/c16_pct.npz", eval_dates=ev.date_str[eval_t],
             fnames=np.concatenate(all_fn), pcts=np.concatenate(all_c16, axis=0))

    print(f"[MERGE DONE] total factors={len(sb)}, time={time.time()-t0:.1f}s")
    print(sb.groupby("family")[["H20_IC_FULL", "H20_IC_OOS", "H40_IC_FULL", "H40_IC_OOS", "H20_all3_pos"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default="", help="Comma tags e.g. F1,F2")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.worker:
        run_worker([x.strip() for x in args.worker.split(",") if x.strip()])
    elif args.merge:
        run_merge_and_f10()
    else:
        run_worker(["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"])
        run_merge_and_f10()

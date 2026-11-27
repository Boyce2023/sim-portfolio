#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_helpers.py
Exact cross-sectional composite rank evaluation of Top-25 orthogonal factors
on Classic-16 startup windows [T0-5..T0+5] against Main_3e8 & Full Tradable A-share market.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from factors_common import build_base_tensors
from factors_f1_f3 import build_f1, build_f2, build_f3
from factors_f4_f6 import build_f4, build_f5, build_f6
from factors_f7_f10 import build_f7, build_f8, build_f9, build_f10
from step2_run_500_factors import F10_DEPS


def extract_top_matrices(p, sw_lhb, reg, target_names):
    import os
    b = build_base_tensors(p, reg, sw_lhb=sw_lhb)
    tset = set(target_names)
    need_f10 = any(k.startswith("f10_") for k in tset)
    need_fams = {k.split("_")[0] for k in tset}
    mats = {}
    f10_cache = {}
    if need_f10:
        # Load cached deps directly instead of recomputing unused families!
        cache_dir = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500/_cache"
        for tag in ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"):
            dp = f"{cache_dir}/deps_{tag}.npz"
            if os.path.exists(dp):
                z = np.load(dp)
                for k in z.files:
                    f10_cache[k] = ("DEP", 1, z[k])
    fam_map = [
        ("f1", build_f1), ("f2", build_f2), ("f3", build_f3),
        ("f4", build_f4), ("f5", build_f5), ("f6", build_f6),
        ("f7", build_f7), ("f8", build_f8),
    ]
    for pref, fn in fam_map:
        if pref in need_fams:
            fd = fn(b)
            for k, v in fd.items():
                if k in tset:
                    mats[k] = v[2]
    if "f9" in need_fams:
        need_peer = any("peer" in k for k in tset if k.startswith("f9_"))
        fd9 = build_f9(b, skip_peer60=not need_peer)
        for k, v in fd9.items():
            if k in tset:
                mats[k] = v[2]
    if need_f10:
        f10 = build_f10(b, f10_cache)
        for k, v in f10.items():
            if k in tset:
                mats[k] = v[2]
    return b, mats


def compute_exact_composite_ranks(p, sw_lhb, reg, top25_names, classic16_t0):
    """Return dict {(tk, t0_str): metrics} with exact Main_3e8 & All-A composite percentiles."""
    b, mats = extract_top_matrices(p, sw_lhb, reg, top25_names)
    dates = [str(pd.Timestamp(d).date()) for d in pd.to_datetime(p["dates"])]
    dt_idx = {d: i for i, d in enumerate(dates)}
    tickers = [str(t) for t in p["tickers"]]
    tk_idx = {t: i for i, t in enumerate(tickers)}

    trad = p["tradable_T"]
    main_pool = p["buyable_T1"] & (p["amt20"] >= 3e8)
    arr_d = np.array(dates)

    # Collect unique p-indices needed across [T0-5 .. T0+5] for all 16 stocks
    needed_t = set()
    c16_info = []
    for tk, name, role, t0_str in classic16_t0:
        t_t0 = dt_idx.get(t0_str, int(np.searchsorted(arr_d, t0_str)))
        j = tk_idx[tk]
        lo, hi = max(0, t_t0 - 5), min(len(dates), t_t0 + 6)
        for tt in range(lo, hi):
            needed_t.add(tt)
        c16_info.append((tk, j, t_t0, lo, hi))
    all_c16_j = np.array([x[1] for x in c16_info], dtype=np.int64)

    # Also compute Launch-Catalyst subset inside Top-25 (exclude pure low-vol / anti-climax filters so explosive breakouts aren't penalized)
    launch_names = [fn for fn in top25_names if any(fn.startswith(p) for p in (
        "f1_dist_hi", "f3_bb_sq", "f4_sweet", "f4_log_amt", "f5_nonzt_newhigh",
        "f8_gap_ret", "f9_l2_diffusion", "f10_l2_lead", "f10_sweet_rshi", "f10_vcp"
    ))]
    if len(launch_names) < 3:
        launch_names = top25_names

    def _run_subset(f_list):
        c_m, c_a = {}, {}
        min_req = max(2, len(f_list) // 3)
        for t in sorted(needed_t):
            for tag, base_mask, store in [("Main", main_pool[t], c_m), ("All", trad[t], c_a)]:
                cols = np.flatnonzero(base_mask)
                if len(cols) < 20:
                    continue
                eval_cols = np.unique(np.concatenate([cols, all_c16_j]))
                is_in_pool = base_mask[eval_cols]
                score_sum = np.zeros(len(eval_cols), dtype=np.float64)
                wt_cnt = np.zeros(len(eval_cols), dtype=np.float64)
                for fn in f_list:
                    vals = mats[fn][t, eval_cols]
                    pool_v = vals[is_in_pool]
                    ok_p = pool_v[np.isfinite(pool_v)]
                    if len(ok_p) < 20:
                        continue
                    ok_p_sorted = np.sort(ok_p)
                    fin = np.isfinite(vals)
                    if np.any(fin):
                        idx_l = np.searchsorted(ok_p_sorted, vals[fin], side="left")
                        idx_r = np.searchsorted(ok_p_sorted, vals[fin], side="right")
                        pct_v = 0.5 * (idx_l + idx_r) / float(len(ok_p_sorted))
                        score_sum[fin] += pct_v
                        wt_cnt[fin] += 1.0
                comp_raw = np.where(wt_cnt >= min_req, score_sum / np.maximum(wt_cnt, 1.0), np.nan)
                pool_comp = np.sort(comp_raw[is_in_pool & np.isfinite(comp_raw)])
                if len(pool_comp) >= 20:
                    for j in all_c16_j:
                        pos_j = np.searchsorted(eval_cols, j)
                        v_j = comp_raw[pos_j]
                        if np.isfinite(v_j):
                            il = np.searchsorted(pool_comp, v_j, side="left")
                            ir = np.searchsorted(pool_comp, v_j, side="right")
                            store[(t, int(j))] = float(0.5 * (il + ir) / len(pool_comp))
        return c_m, c_a

    comp_main, comp_all = _run_subset(top25_names)
    launch_main, launch_all = _run_subset(launch_names)

    out = {}
    for tk, j, t_t0, lo, hi in c16_info:
        tm1 = max(0, t_t0 - 1)
        win_m = [comp_main.get((tt, int(j)), np.nan) for tt in range(lo, hi)]
        win_a = [comp_all.get((tt, int(j)), np.nan) for tt in range(lo, hi)]
        win_lm = [launch_main.get((tt, int(j)), np.nan) for tt in range(lo, hi)]
        win_la = [launch_all.get((tt, int(j)), np.nan) for tt in range(lo, hi)]
        out[tk] = {
            "comp_rank_Main3e8_Tm1": round(comp_main.get((tm1, int(j)), np.nan) * 100, 2),
            "comp_rank_Main3e8_T0": round(comp_main.get((t_t0, int(j)), np.nan) * 100, 2),
            "comp_rank_Main3e8_peak11d": round(float(np.nanmax(win_m)) * 100, 2) if np.any(np.isfinite(win_m)) else np.nan,
            "comp_rank_AllA_Tm1": round(comp_all.get((tm1, int(j)), np.nan) * 100, 2),
            "comp_rank_AllA_T0": round(comp_all.get((t_t0, int(j)), np.nan) * 100, 2),
            "comp_rank_AllA_peak11d": round(float(np.nanmax(win_a)) * 100, 2) if np.any(np.isfinite(win_a)) else np.nan,
            "launch_rank_Main3e8_Tm1": round(launch_main.get((tm1, int(j)), np.nan) * 100, 2),
            "launch_rank_Main3e8_T0": round(launch_main.get((t_t0, int(j)), np.nan) * 100, 2),
            "launch_rank_Main3e8_peak11d": round(float(np.nanmax(win_lm)) * 100, 2) if np.any(np.isfinite(win_lm)) else np.nan,
            "launch_rank_AllA_T0": round(launch_all.get((t_t0, int(j)), np.nan) * 100, 2),
            "launch_rank_AllA_peak11d": round(float(np.nanmax(win_la)) * 100, 2) if np.any(np.isfinite(win_la)) else np.nan,
        }
    return out

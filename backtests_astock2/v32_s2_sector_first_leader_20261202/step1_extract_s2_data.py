#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_extract_s2_data.py
Memory-lean, two-phase subprocess dataset extractor for Strategy 2 (Rotation V3) upgrades.
Phase 1: loads s2_part5_env, computes causal SW2 + intra-sector + forward outcomes, writes _tmp_p1.parquet.
Phase 2: reads _tmp_p1.parquet in fresh process, streams extra rules & s5a_strict, verifies 100% parity
         with BD/s2_rot1_sigs.parquet, writes s2_elig_{trunc,full}.parquet.
Every subprocess stays strictly < 1800 MB Peak RSS. Zero banned libs, zero accounting features.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import resource
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
for _p in (
    str(V2_ROOT / "v3_part6_grand_merge_shootout"),
    str(V2_ROOT / "v3_part5_s2_softscore_funnel_overhaul"),
    str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s2_rotation_card_v21"),
    str(V2_ROOT / "s2_rotation_card"),
    str(V2_ROOT.parent / "astock_beta_v1/common"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _p6_common as p6  # noqa: E402
import _part5_common as p5  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _run_phase1(use_trunc: bool) -> None:
    t0 = time.time()
    cutoff_date = "2024-12-31" if use_trunc else p6.CUTOFF_DATE
    nf_dir = p6.CACHE_NF_TRUNC if use_trunc else p6.CACHE_NF_FULL
    tmp_ex = OUT_DIR / f"_tmp_ex_{'trunc' if use_trunc else 'full'}"
    p1_pq = OUT_DIR / f"_tmp_p1_{'trunc' if use_trunc else 'full'}.parquet"

    if use_trunc:
        if tmp_ex.exists():
            shutil.rmtree(tmp_ex)
        c21.build_v21_trunc_caches(nf_dir, tmp_ex, cutoff_date=cutoff_date)
        extra_dir = tmp_ex
    else:
        extra_dir = p5.S2_EXTRA_FULL

    env = p5.load_s2_part5_env(nf_dir, extra_dir, cutoff_date=cutoff_date)
    masks = p5.build_hard_masks(env)
    T, N, K2, unk2 = env["T"], env["N"], env["K2"], env["unk2"]
    dates = env["dates"]
    i0_sl, i_end_sl = env["i0"], env["i_end"]

    active_ts = [int(t) for t in np.flatnonzero(env["g1c"] & env["rebound_ok"]) if int(t) + 1 < T]
    print(f"[Phase1 trunc={use_trunc}] active S2 days={len(active_ts)} ({dates[active_ts[0]]}..{dates[active_ts[-1]]}), RSS={rss_mb()} MB", flush=True)

    k2_r1 = np.zeros((T, K2), dtype=np.float64)
    k2_zt1_cnt = np.zeros((T, K2), dtype=np.int16)
    k2_zt5_cnt = np.zeros((T, K2), dtype=np.int16)
    k2_sh1 = env["k2_sh"]
    k2_sh5 = env["k2_sh5_exact"]
    k2_sh_ratio = env["k2_sh_ratio"]
    k2_ew_r3 = env["k2_ew_r3"]
    k2_ew_r5 = env["k2_ew_r5"]
    k2_ew_r20 = env["k2_ew_r20"]
    k2_t5_r20 = env["k2_t5_r20"]
    k2_dd40_min10 = env["k2_dd40_min10"]
    k2_dd40 = env["k2_dd40"]
    k2_pab20 = env["k2_pab20"]
    k2_lcnt = env["k2_lcnt_exact"]
    k2_el_mat = env["k2_el_mat"]
    k2_zt5_pct = np.full((T, K2), np.nan, dtype=np.float32)

    zt_sl = np.asarray(np.load(nf_dir / "zt_flag.npy", mmap_mode="r")[i0_sl:i_end_sl], dtype=np.int16)
    zt5_stk = np.zeros((T, N), dtype=np.int16)
    for lag in range(5):
        if lag == 0:
            zt5_stk += zt_sl
        else:
            zt5_stk[lag:] += zt_sl[:-lag]

    sw2_m = env["sw2"]
    sw1_m = env["sw1"]
    ht_m = env["ht"]
    r1_m = env["r1"]
    is_bj = env["is_bj"]
    zt5_env = env["sw2_zt5"]
    for t in range(T):
        g2t = np.asarray(sw2_m[t], np.int32)
        ok_b = np.asarray(ht_m[t], bool) & (~is_bj) & (g2t >= 0) & (g2t < K2) & (g2t != unk2)
        idx_b = np.flatnonzero(ok_b)
        if len(idx_b):
            g2v = g2t[idx_b]
            k2_zt1_cnt[t] = np.bincount(g2v, weights=zt_sl[t, idx_b], minlength=K2).astype(np.int16)
            k2_zt5_cnt[t] = np.bincount(g2v, weights=zt5_stk[t, idx_b], minlength=K2).astype(np.int16)
            r1v = np.asarray(r1_m[t, idx_b], np.float64)
            fin = np.isfinite(r1v)
            if fin.any():
                c_r = np.bincount(g2v[fin], minlength=K2)
                s_r = np.bincount(g2v[fin], weights=r1v[fin], minlength=K2)
                v2 = c_r > 0
                k2_r1[t, v2] = s_r[v2] / c_r[v2]
            z5v = np.asarray(zt5_env[t, idx_b], np.float64)
            finz = np.isfinite(z5v)
            if finz.any():
                cz = np.bincount(g2v[finz], minlength=K2)
                sz = np.bincount(g2v[finz], weights=z5v[finz], minlength=K2)
                vz = cz > 0
                k2_zt5_pct[t, vz] = (sz[vz] / cz[vz]).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        k2_sh1v5 = np.where(k2_sh5 > 1e-6, k2_sh1 / k2_sh5, 1.0).astype(np.float32)

    k2_rk_r1 = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_r3 = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_r5 = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_r20 = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_el = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_zt5 = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_shr = np.full((T, K2), 999, dtype=np.int16)
    k2_n_valid = np.zeros(T, dtype=np.int16)

    for t in active_ts:
        ok_s = (np.arange(K2) != unk2) & (k2_lcnt[t] >= 5)
        k2_n_valid[t] = int(ok_s.sum())
        for mat_src, rk_dst in [
            (k2_r1, k2_rk_r1), (k2_ew_r3, k2_rk_r3), (k2_ew_r5, k2_rk_r5),
            (k2_ew_r20, k2_rk_r20), (k2_el_mat, k2_rk_el),
            (k2_zt5_pct, k2_rk_zt5), (k2_sh_ratio, k2_rk_shr),
        ]:
            ks = np.flatnonzero(ok_s & np.isfinite(mat_src[t]))
            if len(ks):
                order = ks[np.argsort(-mat_src[t, ks], kind="mergesort")]
                for rnk, ki in enumerate(order, 1):
                    rk_dst[t, ki] = rnk

    ts_list, j_list = [], []
    intra_r1_list, intra_r5_list, intra_r20_list, intra_amt_list, sw2_nelig_list = [], [], [], [], []
    r5_sl = np.load(nf_dir / "r5.npy", mmap_mode="r")[i0_sl:i_end_sl]
    r20_m = env["r20"]
    a20_m = env["a20"]

    for ts in active_ts:
        cjs = np.flatnonzero(masks["elig"][ts])
        if len(cjs) == 0:
            continue
        ts_list.append(np.full(len(cjs), ts, dtype=np.int32))
        j_list.append(cjs.astype(np.int32))

        g2c = np.asarray(sw2_m[ts, cjs], np.int32)
        r1c = np.asarray(r1_m[ts, cjs], np.float64)
        r5c = np.asarray(r5_sl[ts, cjs], np.float64)
        r20c = np.asarray(r20_m[ts, cjs], np.float64)
        a20c = np.asarray(a20_m[ts, cjs], np.float64)

        ir1 = np.full(len(cjs), np.nan, dtype=np.float32)
        ir5 = np.full(len(cjs), np.nan, dtype=np.float32)
        ir20 = np.full(len(cjs), np.nan, dtype=np.float32)
        iamt = np.full(len(cjs), np.nan, dtype=np.float32)
        nel = np.ones(len(cjs), dtype=np.int16)

        for ki in np.unique(g2c):
            if ki < 0 or ki >= K2 or ki == unk2:
                continue
            m_k = g2c == ki
            nel[m_k] = int(m_k.sum())
            for src, dst in [(r1c, ir1), (r5c, ir5), (r20c, ir20), (a20c, iamt)]:
                sub_m = m_k & np.isfinite(src)
                c_s = int(sub_m.sum())
                if c_s >= 2:
                    dst[sub_m] = ((rankdata(src[sub_m], method="average") - 0.5) / float(c_s)).astype(np.float32)
                elif c_s == 1:
                    dst[sub_m] = 0.5

        intra_r1_list.append(ir1); intra_r5_list.append(ir5)
        intra_r20_list.append(ir20); intra_amt_list.append(iamt)
        sw2_nelig_list.append(nel)

    ts_arr = np.concatenate(ts_list)
    j_arr = np.concatenate(j_list)
    n_obs = len(ts_arr)
    del ts_list, j_list

    g2_arr = np.asarray(sw2_m[ts_arr, j_arr], dtype=np.int32)
    g1_arr = np.asarray(sw1_m[ts_arr, j_arr], dtype=np.int32)
    ok2 = (g2_arr >= 0) & (g2_arr < K2) & (g2_arr != unk2)

    def _k2_map(arr_k2: np.ndarray, def_v: float = np.nan) -> np.ndarray:
        out = np.full(n_obs, def_v, dtype=np.float32)
        out[ok2] = arr_k2[ts_arr[ok2], g2_arr[ok2]]
        return out

    def _k2_map_int(arr_k2: np.ndarray, def_v: int = 999) -> np.ndarray:
        out = np.full(n_obs, def_v, dtype=np.int16)
        out[ok2] = arr_k2[ts_arr[ok2], g2_arr[ok2]]
        return out

    ac_v = np.asarray(env["ac"][ts_arr, j_arr], np.float32)
    m20_v = np.asarray(env["ma20"][ts_arr, j_arr], np.float32)
    m60_v = np.asarray(env["ma60"][ts_arr, j_arr], np.float32)
    m20s_v = np.asarray(env["ma20_sl5"][ts_arr, j_arr], np.float32)
    r1_v = np.asarray(r1_m[ts_arr, j_arr], np.float32)
    r3_v = np.asarray(env["r3"][ts_arr, j_arr], np.float32)
    r5_v = np.asarray(r5_sl[ts_arr, j_arr], np.float32)
    r20_v = np.asarray(r20_m[ts_arr, j_arr], np.float32)
    sw2_r1_v = np.asarray(env["sw2_r1"][ts_arr, j_arr], np.float32)
    amtr20_v = np.asarray(env["amtr20"][ts_arr, j_arr], np.float32)
    is_20cm_v = np.asarray(env["is_20cm"][j_arr], bool)
    zt1_v = zt_sl[ts_arr, j_arr].astype(np.int8)
    zt5_v = zt5_stk[ts_arr, j_arr].astype(np.int8)

    cols = {
        "ts": ts_arr, "j": j_arr, "sw1_id": g1_arr, "sw2_id": g2_arr,
        "is_20cm": is_20cm_v, "in_fnl_v21": masks["fnl_v21"][ts_arr, j_arr],
        "ac_gt_ma20": np.isfinite(m20_v) & (ac_v > m20_v),
        "ma20_gt_ma60": np.isfinite(m20_v) & np.isfinite(m60_v) & (m20_v > m60_v),
        "ma20_slope_pos": np.isfinite(m20s_v) & (m20s_v > 0),
        "pos180": np.asarray(env["pos180"][ts_arr, j_arr], np.float32),
        "dd60": np.asarray(env["dd60"][ts_arr, j_arr], np.float32),
        "dd120": np.asarray(env["dd120"][ts_arr, j_arr], np.float32),
        "r1": r1_v, "r3": r3_v, "r5": r5_v, "r20": r20_v, "amtr20": amtr20_v,
        "upsh1": np.asarray(env["upsh1"][ts_arr, j_arr], np.float32),
        "amt20_yi": np.asarray(a20_m[ts_arr, j_arr], np.float32),
        "amount_yi": (np.asarray(env["amt_y"][ts_arr, j_arr], np.float32) / 1e8).astype(np.float32),
        "zt_1d": zt1_v, "zt_5d_stk": zt5_v,
        "sw2_el": np.asarray(env["sw2_el"][ts_arr, j_arr], np.float32),
        "sw2_inst_l3": np.asarray(env["h_lead"][ts_arr, j_arr], np.float32),
        "sw2_streak": np.asarray(env["sw2_streak"][ts_arr, j_arr], np.float32),
        "sw2_sh5": np.asarray(env["sw2_sh5"][ts_arr, j_arr], np.float32),
        "sw2_d5": np.asarray(env["sw2_d5"][ts_arr, j_arr], np.float32),
        "sw2_zt5": np.asarray(env["sw2_zt5"][ts_arr, j_arr], np.float32),
        "sw2_r1": sw2_r1_v, "sw2_r3": _k2_map(k2_ew_r3), "sw2_r5": _k2_map(k2_ew_r5),
        "sw2_r20": _k2_map(k2_ew_r20), "sw2_t5_r20": _k2_map(k2_t5_r20),
        "sw2_dd40": _k2_map(k2_dd40), "sw2_dd40_min10": _k2_map(k2_dd40_min10),
        "sw2_sh_ratio": _k2_map(k2_sh_ratio, 1.0), "sw2_sh1v5": _k2_map(k2_sh1v5, 1.0),
        "sw2_pab20": _k2_map(k2_pab20),
        "sw2_zt1_cnt": _k2_map_int(k2_zt1_cnt, 0), "sw2_zt5_cnt": _k2_map_int(k2_zt5_cnt, 0),
        "sw2_lcnt": _k2_map_int(k2_lcnt, 0), "sw2_n_elig": np.concatenate(sw2_nelig_list),
        "sw2_rk_r1": _k2_map_int(k2_rk_r1), "sw2_rk_r3": _k2_map_int(k2_rk_r3),
        "sw2_rk_r5": _k2_map_int(k2_rk_r5), "sw2_rk_r20": _k2_map_int(k2_rk_r20),
        "sw2_rk_el": _k2_map_int(k2_rk_el), "sw2_rk_zt5": _k2_map_int(k2_rk_zt5),
        "sw2_rk_shr": _k2_map_int(k2_rk_shr),
        "sw2_rk_native": _k2_map_int(env["k2_rk_native"]), "sw2_rk_t5_r20": _k2_map_int(env["k2_rk_t5_r20"]),
        "sw2_n_valid": k2_n_valid[ts_arr],
        "intra_r1_rk": np.concatenate(intra_r1_list), "intra_r5_rk": np.concatenate(intra_r5_list),
        "intra_r20_rk": np.concatenate(intra_r20_list), "intra_amt_rk": np.concatenate(intra_amt_list),
        "r1_ex_sw2": (r1_v - sw2_r1_v).astype(np.float32),
        "r5_ex_sw2": (r5_v - _k2_map(k2_ew_r5, 0.0)).astype(np.float32),
        "r20_ex_sw2": (r20_v - _k2_map(k2_ew_r20, 0.0)).astype(np.float32),
    }

    del masks, r5_sl, zt_sl, zt5_stk, k2_r1, k2_zt1_cnt, k2_zt5_cnt, k2_zt5_pct, k2_sh1v5
    del k2_rk_r1, k2_rk_r3, k2_rk_r5, k2_rk_r20, k2_rk_el, k2_rk_zt5, k2_rk_shr, k2_n_valid
    del intra_r1_list, intra_r5_list, intra_r20_list, intra_amt_list, sw2_nelig_list
    del ac_v, m20_v, m60_v, m20s_v, r3_v, r5_v, zt1_v, zt5_v
    gc.collect()

    # Forward evaluation using lightweight indexing on env arrays
    ht, buy_d, sell_d = env["ht"], env["buy_d"], env["sell_d"]
    ao, ah, ac, pac = env["ao"], env["ah"], env["ac"], env["pac"]
    amt_y, a20 = env["amt_y"], env["a20"]

    last_idx = np.full(N, -1, dtype=np.int32)
    for j in range(N):
        nz = np.flatnonzero(ht[:, j])
        if len(nz) > 0:
            last_idx[j] = int(nz[-1])

    buyable_next = np.zeros(n_obs, dtype=bool)
    gap_pct = np.full(n_obs, np.nan, dtype=np.float32)
    fwd_5 = np.full(n_obs, np.nan, dtype=np.float32)
    fwd_10 = np.full(n_obs, np.nan, dtype=np.float32)
    fwd_20 = np.full(n_obs, np.nan, dtype=np.float32)
    mfe_10 = np.full(n_obs, np.nan, dtype=np.float32)
    mfe_20 = np.full(n_obs, np.nan, dtype=np.float32)
    mfe_60 = np.full(n_obs, np.nan, dtype=np.float32)
    vx_60 = np.full(n_obs, np.nan, dtype=np.float32)

    c_buy, c_sell = 0.00125, 0.00175
    ent_arr = ts_arr + 1
    ht_e = np.asarray(ht[ent_arr, j_arr], bool)
    ao_e = np.asarray(ao[ent_arr, j_arr], np.float32)
    bd_e = np.asarray(buy_d[ent_arr, j_arr], bool)
    ref_e = np.asarray(pac[ent_arr, j_arr], np.float32)
    ok_px = ht_e & np.isfinite(ao_e) & (ao_e > 0)
    ok_ref = ok_px & np.isfinite(ref_e) & (ref_e > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_arr = np.where(ok_ref, ao_e / ref_e - 1.0, np.nan)
    r20_clean = np.where(np.isfinite(r20_v), r20_v, 0.0)
    gap_ok = ok_ref & (~((gap_arr > 0.08) | ((r20_clean > 0.0) & (gap_arr > 0.05))))
    buyable_next = ok_px & bd_e & gap_ok
    gap_pct[ok_ref] = np.round(gap_arr[ok_ref] * 100.0, 2)

    for idx_o in np.flatnonzero(ok_px):
        ts_i = int(ts_arr[idx_o])
        ent_t = ts_i + 1
        j_i = int(j_arr[idx_o])
        px_e = float(ao_e[idx_o])
        j_last = int(last_idx[j_i]) if last_idx[j_i] >= 0 else (T - 1)
        lim_hi = min(j_last, T - 1)

        def _fwd_h(h: int) -> float:
            tgt = min(ent_t + h, lim_hi)
            for k_s in range(tgt, lim_hi + 1):
                if ht[k_s, j_i] and sell_d[k_s, j_i] and np.isfinite(ao[k_s, j_i]) and ao[k_s, j_i] > 0:
                    return ((float(ao[k_s, j_i]) * (1.0 - c_sell)) / (px_e * (1.0 + c_buy)) - 1.0) * 100.0
            ex_p = float(ac[lim_hi, j_i])
            return ((ex_p * (1.0 - c_sell)) / (px_e * (1.0 + c_buy)) - 1.0) * 100.0

        fwd_5[idx_o] = _fwd_h(5)
        fwd_10[idx_o] = _fwd_h(10)
        fwd_20[idx_o] = _fwd_h(20)

        hi60_t = min(T, ent_t + 60)
        ht_s = np.asarray(ht[ent_t:hi60_t, j_i], bool)
        ah_s = np.asarray(ah[ent_t:hi60_t, j_i], np.float32)
        ac_s = np.asarray(ac[ent_t:hi60_t, j_i], np.float32)
        h_seg60 = np.where(ht_s & np.isfinite(ah_s) & (ah_s > 0), ah_s, ac_s)
        if len(h_seg60) >= 1 and np.isfinite(h_seg60).any():
            mfe_60[idx_o] = (float(np.nanmax(h_seg60)) / px_e - 1.0) * 100.0
            n10, n20 = min(10, len(h_seg60)), min(20, len(h_seg60))
            if np.isfinite(h_seg60[:n10]).any():
                mfe_10[idx_o] = (float(np.nanmax(h_seg60[:n10])) / px_e - 1.0) * 100.0
            if np.isfinite(h_seg60[:n20]).any():
                mfe_20[idx_o] = (float(np.nanmax(h_seg60[:n20])) / px_e - 1.0) * 100.0
        pre_amt = float(a20[ts_i, j_i]) * 1e8
        a_seg = amt_y[ent_t:hi60_t, j_i]
        if pre_amt > 0 and np.isfinite(a_seg).any():
            vx_60[idx_o] = float(np.nanmax(a_seg)) / pre_amt

    cols["buyable_next"] = buyable_next
    cols["gap_pct"] = gap_pct
    cols["fwd_5d_net"] = np.round(fwd_5, 2)
    cols["fwd_10d_net"] = np.round(fwd_10, 2)
    cols["fwd_20d_net"] = np.round(fwd_20, 2)
    cols["mfe_10d"] = np.round(mfe_10, 2)
    cols["mfe_20d"] = np.round(mfe_20, 2)
    cols["mfe_60d"] = np.round(mfe_60, 2)
    cols["vx60"] = np.round(vx_60, 2)

    c21.close_s2_v21_env(env)
    del env, ht_e, ao_e, bd_e, ref_e, ok_px, ok_ref, gap_arr, r20_clean, gap_ok
    gc.collect()

    df = pd.DataFrame(cols)
    cols.clear(); del cols; gc.collect()
    df.to_parquet(p1_pq, index=False)
    rss = rss_mb()
    print(f"[Phase1 Done] saved {p1_pq.name} shape={df.shape}, RSS={rss} MB, sec={round(time.time()-t0, 1)}", flush=True)
    assert rss < 1800.0, f"Phase1 RSS exceeded 1800 MB: {rss}"


def _run_phase2(use_trunc: bool) -> None:
    t0 = time.time()
    cutoff_date = "2024-12-31" if use_trunc else p6.CUTOFF_DATE
    nf_dir = p6.CACHE_NF_TRUNC if use_trunc else p6.CACHE_NF_FULL
    tmp_ex = OUT_DIR / f"_tmp_ex_{'trunc' if use_trunc else 'full'}"
    extra_dir = tmp_ex if use_trunc else p5.S2_EXTRA_FULL
    p1_pq = OUT_DIR / f"_tmp_p1_{'trunc' if use_trunc else 'full'}.parquet"
    out_pq = OUT_DIR / ("s2_elig_trunc.parquet" if use_trunc else "s2_elig_full.parquet")
    bd_dir = Path("/tmp/v3_refine_bundle_trunc") if use_trunc else Path("/tmp/v3_refine_bundle_full")

    df = pd.read_parquet(p1_pq)
    ts_arr = df["ts"].to_numpy(np.int32)
    j_arr = df["j"].to_numpy(np.int32)
    n_obs = len(df)

    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0_sl = int(np.searchsorted(dates_all, "2021-01-04", side="left"))
    i_end_sl = int(np.searchsorted(dates_all, cutoff_date, side="right"))
    dates = dates_all[i0_sl:i_end_sl]
    tickers = np.load(nf_dir / "tickers.npy").astype(str)
    codes = np.load(nf_dir / "codes.npy").astype(str)

    import json
    with open(p6.SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names, sw2_names = sw_vocab["sw1"], sw_vocab["sw2"]
    K2 = len(sw2_names)

    def _get_col(fn: str, is_ex: bool) -> np.ndarray:
        p = (extra_dir if is_ex else nf_dir) / fn
        mm = np.load(p, mmap_mode="r")
        arr = np.asarray((mm if is_ex else mm[i0_sl:i_end_sl])[ts_arr, j_arr], np.float32)
        del mm
        return arr

    brk180 = _get_col("brk180_raw.npy", True)
    amt20v60 = _get_col("amt20v60.npy", False)
    amt5v20 = _get_col("amt5v20.npy", False)
    br_fc = _get_col("br_fc_30d.npy", True)
    br_acc = _get_col("f_br_cov_accel.npy", False)
    fh_sq = _get_col("f_fh_sweet_qoq.npy", False)
    pm_nf = _get_col("f_pm_newface_anti_old.npy", False)
    rk_wave = _get_col("rk_wave_tier_w25.npy", True)
    rk_20cm = _get_col("rk_20cm_elastic.npy", True)
    pm_prev4q = _get_col("pm_prev4q_max.npy", False)
    fh_cnt = _get_col("fh_cnt.npy", False)
    sw2_d20_f = _get_col("f_sw2_desoe_20d.npy", False)

    # Exact s5a_strict computed row-by-row over active ts using raw mmaps
    ht_mm = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
    amt_mm = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
    ah_mm = np.load(nf_dir / "adj_high.npy", mmap_mode="r")
    r20_mm = np.load(nf_dir / "r20.npy", mmap_mode="r")
    ac_mm = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(nf_dir / "adj_open.npy", mmap_mode="r")
    m20_mm = np.load(nf_dir / "ma20.npy", mmap_mode="r")
    m60_mm = np.load(nf_dir / "ma60.npy", mmap_mode="r")
    m20s_mm = np.load(nf_dir / "ma20_slope5.npy", mmap_mode="r")
    dd60_mm = np.load(nf_dir / "dd60.npy", mmap_mode="r")
    dl_mm = np.load(nf_dir / "days_listed.npy", mmap_mode="r")

    r1_v = df["r1"].to_numpy(np.float32)
    a20_v = df["amt20_yi"].to_numpy(np.float32)
    zt5_v = df["zt_5d_stk"].to_numpy(np.int8)
    s5a_flag = np.zeros(n_obs, dtype=bool)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        ts_u, ts_idx_inv = np.unique(ts_arr, return_inverse=True)
        for u_i, ts in enumerate(ts_u):
            if ts < 75:
                continue
            g_t = i0_sl + int(ts)
            mask_u = ts_idx_inv == u_i
            js_u = j_arr[mask_u]
            a3_raw = np.where(
                np.asarray(ht_mm[g_t - 3:g_t, js_u], bool) & (np.asarray(amt_mm[g_t - 3:g_t, js_u], np.float32) > 0),
                np.asarray(amt_mm[g_t - 3:g_t, js_u], np.float32), np.nan
            )
            a3_lag = np.where(np.sum(np.isfinite(a3_raw), axis=0) >= 2, np.nanmean(a3_raw, axis=0), np.nan)
            prev_ah = np.asarray(ah_mm[g_t - 1, js_u], np.float32)
            reig = np.asarray(amt_mm[g_t, js_u], np.float32) / np.maximum(a3_lag, 1.0)
            ac_u = np.asarray(ac_mm[g_t, js_u], np.float32)
            ao_u = np.asarray(ao_mm[g_t, js_u], np.float32)
            m20_u = np.asarray(m20_mm[g_t, js_u], np.float32)
            m60_u = np.asarray(m60_mm[g_t, js_u], np.float32)
            m20s_u = np.asarray(m20s_mm[g_t, js_u], np.float32)
            dd60_u = np.asarray(dd60_mm[g_t, js_u], np.float32)
            dl_u = np.asarray(dl_mm[g_t, js_u], np.int32)
            pre = (
                (dl_u >= 120) & (a20_v[mask_u] >= 2.5) & (zt5_v[mask_u] <= 2)
                & np.isfinite(dd60_u) & (dd60_u <= -0.03) & (dd60_u >= -0.16)
                & np.isfinite(m20_u) & np.isfinite(m60_u) & (m20_u > m60_u) & (m20s_u > 0)
                & (ac_u >= m20_u) & np.isfinite(prev_ah) & (ac_u > prev_ah) & (ac_u > ao_u)
                & (r1_v[mask_u] >= 0.03) & np.isfinite(reig) & (reig >= 1.40) & (sw2_d20_f[mask_u] >= 0.65)
            )
            if pre.any():
                r20_sub = np.asarray(r20_mm[g_t - 75:g_t - 7, js_u[pre]], np.float32)
                ok_mr = np.sum(np.isfinite(r20_sub), axis=0) >= 10
                mr_v = np.where(ok_mr, np.nanmax(r20_sub, axis=0), 0.0) >= 0.20
                s5a_flag[np.flatnonzero(mask_u)[pre][mr_v]] = True

    del ht_mm, amt_mm, ah_mm, r20_mm, ac_mm, ao_mm, m20_mm, m60_mm, m20s_mm, dd60_mm, dl_mm
    gc.collect()

    p180 = df["pos180"].to_numpy(np.float32)
    amtr20_v = df["amtr20"].to_numpy(np.float32)
    is_20cm_v = df["is_20cm"].to_numpy(bool)
    sw2_r1_v = df["sw2_r1"].to_numpy(np.float32)
    upsh1_v = df["upsh1"].to_numpy(np.float32)
    sw2_el_v = df["sw2_el"].to_numpy(np.float32)

    w_pts = np.where(rk_wave >= 0.90, 10, np.where(rk_wave >= 0.75, 5, np.where(rk_20cm >= 0.90, 5, 0))).astype(np.int8)
    r2_pt = (np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0)) + np.where(amt20v60 >= 1.55, 4, 0)).astype(np.int8)
    outp = r1_v - sw2_r1_v
    r3_pt = np.where(
        is_20cm_v & (r1_v >= 0.06) & (amtr20_v >= 1.3), 10,
        np.where((r1_v >= 0.04) & (outp >= 0.015) & (amtr20_v >= 1.2), 6,
                 np.where((r1_v >= 0.02) & (outp >= 0.01) & (amtr20_v >= 1.1), 3, 0))
    ).astype(np.int8)
    r5_pt = (np.where(fh_sq >= 0.95, 10, np.where(fh_sq >= 0.78, 6, np.where(fh_sq >= 0.50, 2, 0))) + np.where(pm_nf >= 1.0, 4, 0)).astype(np.int8)
    crd = np.where((pm_prev4q >= 3) | (fh_cnt >= 220), -10, np.where((pm_prev4q >= 2) | (fh_cnt >= 120), -5, 0)).astype(np.int8)
    clx = np.where((p180 >= 0.70) & (amtr20_v >= 2.2) & (upsh1_v >= 0.35) & (r1_v < 0), -12, 0).astype(np.int8)
    sc_orig = (60 + w_pts.astype(np.int16) + r2_pt + r3_pt + r5_pt + crd + clx).astype(np.int16)
    tie_orig = (np.nan_to_num(rk_wave, nan=0.0) + 0.2 * np.nan_to_num(sw2_el_v, nan=0.5)).astype(np.float32)

    df["brk180"] = brk180
    df["amt20v60"] = amt20v60
    df["amt5v20"] = amt5v20
    df["br_fc"] = br_fc
    df["br_acc"] = br_acc
    df["fh_sq"] = fh_sq
    df["pm_nf"] = pm_nf
    df["rk_wave"] = rk_wave
    df["rk_20cm"] = rk_20cm
    df["pm_prev4q"] = pm_prev4q
    df["fh_cnt"] = fh_cnt
    df["sw2_d20"] = sw2_d20_f
    df["s5a_strict"] = s5a_flag
    df["w_pts"] = w_pts
    df["r2_pt"] = r2_pt
    df["r3_pt"] = r3_pt
    df["r5_pt"] = r5_pt
    df["crd"] = crd
    df["clx"] = clx
    df["sc_orig"] = sc_orig
    df["tie_orig"] = tie_orig
    df["intra_brk180_rk"] = df.groupby(["ts", "sw2_id"])["brk180"].rank(pct=True, method="average").fillna(0.5).astype(np.float32)

    pit_names = p6.load_pit_names(cutoff_date)
    ds_arr = dates[ts_arr].astype(str)
    tk_arr = tickers[j_arr].astype(str)
    c6_arr = np.array([str(c).zfill(6) for c in codes[j_arr]], dtype=object)
    g1_arr = df["sw1_id"].to_numpy(np.int32)
    g2_arr = df["sw2_id"].to_numpy(np.int32)

    df.insert(1, "date", ds_arr)
    df.insert(2, "split", np.where(ds_arr <= "2024-12-31", "IS", "OOS"))
    df.insert(4, "ticker", tk_arr)
    df.insert(5, "code", c6_arr)
    df.insert(6, "name", [p6.lookup_pit_name(c6, d, pit_names, tk) for c6, d, tk in zip(c6_arr, ds_arr, tk_arr)])
    df.insert(7, "sw1", [sw1_names[k] if 0 <= k < len(sw1_names) else "未知" for k in g1_arr])
    df.insert(8, "sw2", [sw2_names[k] if 0 <= k < K2 else "未知" for k in g2_arr])

    # Verify 100% bit-for-bit parity with BD/s2_rot1_sigs.parquet
    ref_pq = pd.read_parquet(bd_dir / "s2_rot1_sigs.parquet")
    sub91 = df[df["sc_orig"] >= 91].sort_values(["ts", "sc_orig", "tie_orig"], ascending=[True, False, False])
    top12 = sub91.groupby("ts", sort=False).head(12).reset_index(drop=True)
    assert len(top12) == len(ref_pq), f"Parity row count mismatch: {len(top12)} vs {len(ref_pq)}"
    assert (top12["ticker"].astype(str).values == ref_pq["ticker"].astype(str).values).all(), "Parity ticker mismatch!"
    assert (top12["sc_orig"].to_numpy(int) == ref_pq["score"].to_numpy(int)).all(), "Parity score mismatch!"
    assert (top12["buyable_next"].to_numpy(bool) == ref_pq["buyable_next"].to_numpy(bool)).all(), "Parity buyable mismatch!"
    print(f"[Parity OK] Exact 100% match with {bd_dir.name}/s2_rot1_sigs.parquet ({len(ref_pq)} rows)", flush=True)

    df.to_parquet(out_pq, index=False)
    p1_pq.unlink(missing_ok=True)
    if use_trunc and tmp_ex.exists():
        shutil.rmtree(tmp_ex, ignore_errors=True)
    rss = rss_mb()
    assert rss < 1800.0, f"Phase2 RSS exceeded 1800 MB: {rss}"
    print(f"[Saved] {out_pq.name}: shape={df.shape}, RSS={rss} MB, sec={round(time.time()-t0, 1)}", flush=True)


def extract_s2_dataset(use_trunc: bool) -> None:
    mode_s = "trunc" if use_trunc else "full"
    p1 = subprocess.run([sys.executable, str(Path(__file__).resolve()), mode_s, "--phase1"], check=False)
    assert p1.returncode == 0, "Phase 1 failed"
    p2 = subprocess.run([sys.executable, str(Path(__file__).resolve()), mode_s, "--phase2"], check=False)
    assert p2.returncode == 0, "Phase 2 failed"


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "trunc"
    assert mode in ("trunc", "full")
    if "--phase1" in sys.argv:
        _run_phase1(mode == "trunc")
    elif "--phase2" in sys.argv:
        _run_phase2(mode == "trunc")
    else:
        extract_s2_dataset(mode == "trunc")

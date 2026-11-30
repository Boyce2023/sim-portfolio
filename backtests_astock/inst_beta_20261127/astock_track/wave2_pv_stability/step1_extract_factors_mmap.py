#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_extract_factors_mmap.py
Compute ONLY the ~123 candidate factors and Dimension 2 parameter-sweep variants
in strict per-family isolated mode using mmap_mode="r" (RSS < 1.3 GB).
Supports --only F1,F2,... or runs all sequentially if omitted (recommended via subprocess per family).
"""
from __future__ import annotations
import os, sys, gc, json, time, resource, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
assert "akshare" not in sys.modules, "FORBIDDEN akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
W1_OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
W1_CACHE = f"{W1_OUT}/_cache"
sys.path.insert(0, W1_OUT)

from factor_eval_core import (
    rolling_mean, rolling_sum, rolling_std, rolling_max, rolling_min,
    rolling_median, cs_pct_rank,
)

OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2_pv_stability"
MMAP_DIR = f"{OUT}/_mmap"
RAW_DIR = f"{MMAP_DIR}/raw"
BASE_DIR = f"{MMAP_DIR}/base"
FAC_DIR = f"{MMAP_DIR}/factors"
SWEEP_DIR = f"{MMAP_DIR}/sweep"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1900.0):
    mb = rss_mb()
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb} MB exceeded {limit_mb} MB at {tag}")


def _lag(arr, k):
    out = np.full_like(arr, np.nan)
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def _ret_w(adj_c_ff, w):
    prev = _lag(adj_c_ff, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev > 0, adj_c_ff / prev - 1.0, np.nan).astype(np.float32)


def get_ctx():
    reg_df = pd.read_parquet(f"{MMAP_DIR}/aligned_regimes.parquet")
    eval_idx = np.flatnonzero((reg_df["date_str"] >= "2015-01-01") & (reg_df["date_str"] <= "2026-11-26"))
    i0, i1 = int(eval_idx[0]), int(eval_idx[-1]) + 1
    with open(f"{MMAP_DIR}/candidate_factors_manifest.json") as f:
        manifest = json.load(f)
    targets = {c["factor"] for c in manifest["candidates"]}
    deps_map = {}
    for tag in ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"):
        dp = f"{W1_CACHE}/deps_{tag}.npz"
        if os.path.exists(dp):
            z = np.load(dp)
            for k in z.files:
                deps_map[k] = dp
            z.close()
    return i0, i1, targets, deps_map, manifest


def save_fac(name, full_mat, has_trade, i0, i1, is_target=True, is_sweep=False):
    masked = np.where(has_trade[i0:i1], full_mat[i0:i1], np.nan).astype(np.float32)
    if is_target:
        np.save(f"{FAC_DIR}/{name}.npy", masked)
    if is_sweep:
        np.save(f"{SWEEP_DIR}/{name}.npy", masked)
    del masked


def load_dep(deps_map, k):
    z = np.load(deps_map[k])
    arr = z[k].astype(np.float32)
    z.close()
    return arr


def build_f1(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    bm = np.load(f"{BASE_DIR}/benchmarks_1d.npz")
    T, N = c_ff.shape

    rs_300 = c_ff / np.exp(bm["cl_300"][:, None]).astype(np.float32)
    for w in (20, 60, 120):
        fn = f"f1_rs300_dist_hi_{w}d"
        if fn in targets:
            m = rs_300 / np.maximum(rolling_max(rs_300, w, min_p=w // 2), 1e-6)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del m
    del rs_300; gc.collect()

    rs_med = c_ff / np.exp(bm["cl_med"][:, None]).astype(np.float32)
    for w in (20, 60, 120, 250):
        fnm = f"f1_rsmed_dist_hi_{w}d"
        if fnm in targets:
            m = rs_med / np.maximum(rolling_max(rs_med, w, min_p=w // 2), 1e-6)
            save_fac(fnm, m, has_trade, i0, i1, is_target=True)
            del m
    del rs_med; gc.collect()

    for w in (15, 20, 30, 45, 60, 90, 120, 250, 500):
        fn = f"f1_dist_hi_{w}d"
        is_t = fn in targets
        is_s = w in (15, 20, 30, 45, 60, 90, 120, 250)
        if is_t or is_s:
            hm = np.load(f"{BASE_DIR}/hi_max_{w}.npy", mmap_mode="r")
            m = c_ff / np.maximum(hm, 1e-4)
            save_fac(fn, m, has_trade, i0, i1, is_target=is_t, is_sweep=is_s)
            if is_s:
                sw_items.append(("dist_hi", "window", w, fn))
            del m, hm
    del c_ff; gc.collect()

    r1 = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
    ok_r = np.isfinite(r1)
    r300 = bm["r_300"][:, None]
    r1_0 = np.where(ok_r, r1, 0.0).astype(np.float32)
    rm_0 = np.broadcast_to(r300, (T, N)).astype(np.float32)

    def _cond_beta(mask, w):
        cnt = rolling_sum(mask.astype(np.float32), w, min_p=10)
        sx = rolling_sum(np.where(mask, rm_0, 0.0), w, min_p=10)
        sy = rolling_sum(np.where(mask, r1_0, 0.0), w, min_p=10)
        sxx = rolling_sum(np.where(mask, rm_0 * rm_0, 0.0), w, min_p=10)
        sxy = rolling_sum(np.where(mask, rm_0 * r1_0, 0.0), w, min_p=10)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx = sxx / np.maximum(cnt, 1.0) - mx * mx
        cxy = sxy / np.maximum(cnt, 1.0) - mx * my
        return np.where((cnt >= 10) & (vx > 1e-7), cxy / np.maximum(vx, 1e-7), np.nan).astype(np.float32)

    dn_m = ok_r & (r300 < 0.0)
    bd = _cond_beta(dn_m, 250)
    del dn_m; gc.collect()
    if "f1_neg_down_beta_250d" in targets:
        save_fac("f1_neg_down_beta_250d", -bd, has_trade, i0, i1, is_target=True)

    up_m = ok_r & (r300 > 0.0)
    bu = _cond_beta(up_m, 250)
    del up_m; gc.collect()
    if "f1_beta_asym_250d" in targets:
        save_fac("f1_beta_asym_250d", bu - bd, has_trade, i0, i1, is_target=True)
    del bd, bu, r1_0, rm_0, ok_r, r1, has_trade; gc.collect()
    check_mem("F1")
    return sw_items


def build_f2(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    amt_tr = np.load(f"{BASE_DIR}/amt_tr.npy", mmap_mode="r")
    for w in (20, 45, 60, 90, 120, 150, 180):
        fn = f"f2_no_climax_ratio_{w}d"
        is_t = fn in targets
        is_s = w in (45, 60, 90, 120, 150, 180)
        if is_t or is_s:
            amax = rolling_max(amt_tr, w)
            amed = rolling_median(amt_tr, w)
            m = -np.log(np.maximum(amax, 1.0) / np.maximum(amed, 1.0))
            save_fac(fn, m, has_trade, i0, i1, is_target=is_t, is_sweep=is_s)
            if is_s:
                sw_items.append(("no_climax_ratio", "window", w, fn))
            del amax, amed, m; gc.collect()
    del amt_tr; gc.collect()

    r1 = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
    ok_r = np.isfinite(r1)
    vol0 = np.load(f"{BASE_DIR}/vol_0.npy", mmap_mode="r")
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    tradable = np.load(f"{RAW_DIR}/tradable_T.npy", mmap_mode="r")

    signed_vol = np.where(ok_r, np.sign(r1) * vol0, 0.0).astype(np.float64)
    obv = np.cumsum(signed_vol, axis=0)
    del signed_vol; gc.collect()
    for w in (20, 60):
        fn = f"f2_obv_px_div_{w}d"
        if fn in targets:
            obv_norm = (obv - _lag(obv, w)) / np.maximum(rolling_sum(vol0, w), 1.0)
            rw = _ret_w(c_ff, w)
            m = cs_pct_rank(obv_norm.astype(np.float32), tradable) - cs_pct_rank(rw, tradable)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del obv_norm, rw, m; gc.collect()
    del obv, vol0, c_ff, tradable; gc.collect()

    amt0 = np.load(f"{BASE_DIR}/amt_0.npy", mmap_mode="r")
    amt_ma20 = np.load(f"{BASE_DIR}/amt_ma_20.npy", mmap_mode="r")
    log_amt_rel = np.where(amt0 > 0, np.log(np.maximum(amt0, 1.0) / np.maximum(amt_ma20, 1.0)), np.nan).astype(np.float32)
    r1_df = pd.DataFrame(r1)
    lar_df = pd.DataFrame(log_amt_rel)
    for w in (10, 20):
        fn = f"f2_ret_vol_corr_{w}d"
        if fn in targets:
            m = r1_df.rolling(w, min_periods=max(5, w // 2)).corr(lar_df).values.astype(np.float32)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del m
    del amt0, amt_ma20, log_amt_rel, r1_df, lar_df; gc.collect()

    if "f2_mild_turn_accum_20d" in targets:
        turn_tr = np.load(f"{BASE_DIR}/turn_tr.npy", mmap_mode="r")
        turn_ma60 = rolling_mean(turn_tr, 60, min_p=20)
        mild_acc = (ok_r & (r1 > 0) & (turn_tr >= 0.8 * turn_ma60) & (turn_tr <= 2.5 * turn_ma60)).astype(np.float32)
        m = rolling_mean(mild_acc, 20)
        save_fac("f2_mild_turn_accum_20d", m, has_trade, i0, i1, is_target=True)
        del turn_tr, turn_ma60, mild_acc, m
    del r1, ok_r, has_trade; gc.collect()
    check_mem("F2")
    return sw_items


def build_f3(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")

    atr_pairs_t = [(5, 60), (10, 40), (10, 60), (20, 60), (20, 120)]
    atr_pairs_s = [(5, 20), (10, 40), (15, 60), (20, 60), (15, 90), (20, 100), (20, 120), (25, 150)]
    for a, bw in sorted(set(atr_pairs_t) | set(atr_pairs_s)):
        fn = f"f3_neg_atr_ratio_{a}_{bw}"
        is_t = fn in targets
        is_s = (a, bw) in atr_pairs_s
        aa = np.load(f"{BASE_DIR}/atr_{a}.npy", mmap_mode="r")
        ab = np.load(f"{BASE_DIR}/atr_{bw}.npy", mmap_mode="r")
        m = -aa / np.maximum(ab, 1e-5)
        save_fac(fn, m, has_trade, i0, i1, is_target=is_t, is_sweep=is_s)
        if is_s:
            sw_items.append(("neg_atr_ratio", "pair", f"{a}_{bw}", fn))
        del aa, ab, m
    gc.collect()

    for a, bw in [(10, 40), (10, 60), (20, 60), (20, 120)]:
        fn = f"f3_neg_std_ratio_{a}_{bw}"
        if fn in targets:
            ra = np.load(f"{BASE_DIR}/rstd_{a}.npy", mmap_mode="r")
            rb = np.load(f"{BASE_DIR}/rstd_{bw}.npy", mmap_mode="r")
            m = -ra / np.maximum(rb, 1e-5)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del ra, rb, m
    gc.collect()

    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    h10 = np.load(f"{BASE_DIR}/hi_max_10.npy", mmap_mode="r")
    l10 = np.load(f"{BASE_DIR}/lo_min_10.npy", mmap_mode="r")
    rng10 = (h10 - l10) / np.maximum(c_ff, 1e-4)
    del h10, l10
    for w in (20, 40, 60, 120):
        fn = f"f3_range_contraction_{w}d"
        if fn in targets:
            hw = np.load(f"{BASE_DIR}/hi_max_{w}.npy", mmap_mode="r")
            lw = np.load(f"{BASE_DIR}/lo_min_{w}.npy", mmap_mode="r")
            rng_w = (hw - lw) / np.maximum(c_ff, 1e-4)
            m = -rng10 / np.maximum(rng_w, 1e-5)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del hw, lw, rng_w, m
    del rng10; gc.collect()

    for fn in ("f3_vcp_3stage", "f3_wave2_engulf_ma20"):
        if fn in targets:
            m = load_dep(deps_map, fn)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del m
    gc.collect()

    if "f3_bb_sq_rel_cont_10d" in targets:
        ma20 = np.load(f"{BASE_DIR}/ma_20.npy", mmap_mode="r")
        amt0 = np.load(f"{BASE_DIR}/amt_0.npy", mmap_mode="r")
        amt_ma20 = np.load(f"{BASE_DIR}/amt_ma_20.npy", mmap_mode="r")
        r1 = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
        bb_w20 = 2.0 * rolling_std(c_ff, 20) / np.maximum(ma20, 1e-4)
        bb_min_lag1_5 = rolling_min(_lag(bb_w20, 1), 5, min_p=2)
        bb_med_120 = rolling_median(bb_w20, 120)
        sq_cont = np.clip(-np.log(np.maximum(bb_min_lag1_5, 1e-4) / np.maximum(bb_med_120, 1e-4)), 0.0, 3.0)
        vol_surge = amt0 / np.maximum(amt_ma20, 1.0)
        m = rolling_mean(sq_cont * vol_surge * np.maximum(r1, 0.0), 10, min_p=2)
        save_fac("f3_bb_sq_rel_cont_10d", m, has_trade, i0, i1, is_target=True)
        del ma20, amt0, amt_ma20, r1, bb_w20, bb_min_lag1_5, bb_med_120, sq_cont, vol_surge, m; gc.collect()

    h60 = np.load(f"{BASE_DIR}/hi_max_60.npy", mmap_mode="r")
    amt_ma3 = np.load(f"{BASE_DIR}/amt_ma_3.npy", mmap_mode="r")
    amt_ma20 = np.load(f"{BASE_DIR}/amt_ma_20.npy", mmap_mode="r")
    adj_o = np.load(f"{RAW_DIR}/adj_open.npy", mmap_mode="r")
    dist60 = c_ff / np.maximum(h60, 1e-4)
    dry_lag = np.clip(1.0 - _lag(amt_ma3, 1) / np.maximum(amt_ma20, 1.0), 0.0, 1.0)
    for m_w in (10, 20, 30, 60):
        fn = f"f3_wave2_ma{m_w}_cont"
        if fn in targets:
            maw = np.load(f"{BASE_DIR}/ma_{m_w}.npy", mmap_mode="r")
            prox = np.exp(-(((c_ff / np.maximum(maw, 1e-4)) - 1.0) / 0.03) ** 2)
            mat = np.clip(dist60 - 0.70, 0.0, 0.30) * prox * dry_lag * (c_ff > adj_o).astype(np.float32)
            save_fac(fn, mat, has_trade, i0, i1, is_target=True)
            del maw, prox, mat
    del h60, amt_ma3, amt_ma20, adj_o, dist60, dry_lag, c_ff, has_trade; gc.collect()
    check_mem("F3")
    return sw_items


def build_f4(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    tradable = np.load(f"{RAW_DIR}/tradable_T.npy", mmap_mode="r")
    fcap = np.load(f"{RAW_DIR}/fcap.npy", mmap_mode="r")

    fcap_ok = np.where(fcap > 1e6, fcap, np.nan).astype(np.float32)
    log_fcap = np.log(np.maximum(fcap_ok, 1e6))
    cs_fcap_rk = cs_pct_rank(log_fcap, tradable)

    if "f4_log_fcap" in targets:
        save_fac("f4_log_fcap", log_fcap, has_trade, i0, i1, is_target=True)
    if "f4_cs_fcap_rank" in targets:
        save_fac("f4_cs_fcap_rank", cs_fcap_rk, has_trade, i0, i1, is_target=True)

    for tgt_yi in (200, 300, 350, 500, 700, 1000, 1500):
        fn = f"f4_sweet_{tgt_yi}e"
        m = np.exp(-((log_fcap - np.log(tgt_yi * 1e8)) / 0.70) ** 2).astype(np.float32)
        save_fac(fn, m, has_trade, i0, i1, is_target=(fn in targets), is_sweep=True)
        sw_items.append(("sweet_abs", "center_yi", tgt_yi, fn))
        del m
    for q in (60, 70, 80, 90, 95):
        fn = f"w2_sweet_dyn_P{q}"
        m = np.exp(-((cs_fcap_rk - q / 100.0) / 0.15) ** 2).astype(np.float32)
        save_fac(fn, m, has_trade, i0, i1, is_target=False, is_sweep=True)
        sw_items.append(("sweet_dyn", "pct", q, fn))
        del m

    if "f4_sweet_200_700_band" in targets or "f4_amt20_x_sweet" in targets:
        sb_band = np.exp(-((log_fcap - np.log(380e8)) / 0.85) ** 2).astype(np.float32)
        if "f4_sweet_200_700_band" in targets:
            save_fac("f4_sweet_200_700_band", sb_band, has_trade, i0, i1, is_target=True)
        if "f4_amt20_x_sweet" in targets:
            amt_ma20 = np.load(f"{BASE_DIR}/amt_ma_20.npy", mmap_mode="r")
            rk20 = cs_pct_rank(amt_ma20, tradable)
            save_fac("f4_amt20_x_sweet", rk20 * sb_band, has_trade, i0, i1, is_target=True)
            del amt_ma20, rk20
        del sb_band
    if "f4_log_amt_120d" in targets:
        amt_ma120 = np.load(f"{BASE_DIR}/amt_ma_120.npy", mmap_mode="r")
        save_fac("f4_log_amt_120d", np.log(np.maximum(amt_ma120, 1e4)), has_trade, i0, i1, is_target=True)
        del amt_ma120
    del fcap_ok, log_fcap, cs_fcap_rk, fcap, tradable; gc.collect()

    r1 = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
    amt_tr = np.load(f"{BASE_DIR}/amt_tr.npy", mmap_mode="r")
    amihud_1d = np.where(np.isfinite(r1) & (amt_tr > 0), np.abs(r1) / (amt_tr / 1e8), np.nan).astype(np.float32)
    del r1, amt_tr
    for w in (10, 15, 20, 30, 45, 60, 75, 90):
        fn = f"f4_neg_amihud_{w}d"
        amh_w = rolling_mean(amihud_1d, w, min_p=max(2, w // 2))
        m = -np.log(np.maximum(amh_w, 1e-7))
        save_fac(fn, m, has_trade, i0, i1, is_target=(fn in targets), is_sweep=True)
        sw_items.append(("neg_amihud", "window", w, fn))
        del amh_w, m
    del amihud_1d, has_trade; gc.collect()
    check_mem("F4")
    return sw_items


def build_f5(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    is_zt = np.load(f"{RAW_DIR}/is_zt.npy", mmap_mode="r")
    adj_c = np.load(f"{RAW_DIR}/adj_close.npy", mmap_mode="r")
    non_zt = (~is_zt) & has_trade
    for w in (10, 15, 20, 30, 40, 45, 60, 120):
        fn = f"f5_nonzt_newhigh_{w}d"
        is_t = fn in targets
        is_s = w in (10, 15, 20, 30, 45, 60)
        if is_t or is_s:
            hw = np.load(f"{BASE_DIR}/hi_max_{w}.npy", mmap_mode="r")
            is_nh = (non_zt & (adj_c >= hw * 0.998)).astype(np.float32)
            m = rolling_mean(is_nh, w)
            save_fac(fn, m, has_trade, i0, i1, is_target=is_t, is_sweep=is_s)
            if is_s:
                sw_items.append(("nonzt_newhigh", "window", w, fn))
            del hw, is_nh, m
    del non_zt, is_zt, adj_c, has_trade; gc.collect()
    check_mem("F5")
    return sw_items


def build_f6(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    ma_grps = [
        ("5_10_20", [5, 10, 20], True),
        ("5_10_20_30", [5, 10, 20, 30], True),
        ("5_10_20_60", [5, 10, 20, 60], True),
        ("5_10_20_30_60", [5, 10, 20, 30, 60], True),
        ("10_20_40_60", [10, 20, 40, 60], True),
        ("10_20_60_120", [10, 20, 60, 120], True),
        ("20_60_120_250", [20, 60, 120, 250], False),
    ]
    for gname, ms, is_s in ma_grps:
        fn = f"f6_ma_tight_std_{gname}"
        is_t = fn in targets
        if is_t or is_s:
            k_m = float(len(ms))
            s1 = np.zeros_like(c_ff, dtype=np.float32)
            s2 = np.zeros_like(c_ff, dtype=np.float32)
            for mw in ms:
                maw = np.load(f"{BASE_DIR}/ma_{mw}.npy", mmap_mode="r")
                s1 += maw
                s2 += maw * maw
                del maw
            mu_m = s1 / k_m
            var_m = np.maximum(s2 / k_m - mu_m * mu_m, 0.0)
            m = -np.sqrt(var_m) / np.maximum(c_ff, 1e-4)
            save_fac(fn, m, has_trade, i0, i1, is_target=is_t, is_sweep=is_s)
            if is_s:
                sw_items.append(("ma_tight_std", "group", gname, fn))
            del s1, s2, mu_m, var_m, m; gc.collect()

    if "f6_ma_tight_rng_5_60" in targets:
        ma5 = np.load(f"{BASE_DIR}/ma_5.npy", mmap_mode="r")
        mx_m = ma5[:].copy()
        mn_m = ma5[:].copy()
        del ma5
        for mw in (10, 20, 60):
            maw = np.load(f"{BASE_DIR}/ma_{mw}.npy", mmap_mode="r")
            np.maximum(mx_m, maw, out=mx_m)
            np.minimum(mn_m, maw, out=mn_m)
            del maw
        m = -(mx_m - mn_m) / np.maximum(c_ff, 1e-4)
        save_fac("f6_ma_tight_rng_5_60", m, has_trade, i0, i1, is_target=True)
        del mx_m, mn_m, m; gc.collect()

    for w in (10, 15, 20, 30, 40, 60):
        fn_c = f"f6_box_brk_cont_{w}d"
        hw = np.load(f"{BASE_DIR}/hi_max_{w}.npy", mmap_mode="r")
        lw = np.load(f"{BASE_DIR}/lo_min_{w}.npy", mmap_mode="r")
        hi_lag = _lag(hw, 1)
        lo_lag = _lag(lw, 1)
        rng_lag = (hi_lag - lo_lag) / np.maximum(hi_lag, 1e-4)
        brk_str = c_ff / np.maximum(hi_lag, 1e-4) - 1.0
        mc = brk_str * np.clip(1.0 - rng_lag, 0.0, 1.0)
        save_fac(fn_c, mc, has_trade, i0, i1, is_target=(fn_c in targets), is_sweep=True)
        sw_items.append(("box_brk_cont", "window", w, fn_c))
        if w == 20 and "f6_box_brk_bin_20d" in targets:
            amt0 = np.load(f"{BASE_DIR}/amt_0.npy", mmap_mode="r")
            amt_ma20 = np.load(f"{BASE_DIR}/amt_ma_20.npy", mmap_mode="r")
            vol_r = amt0 / np.maximum(amt_ma20, 1.0)
            brk_bin = (c_ff > hi_lag).astype(np.float32)
            mb = brk_bin * np.clip(1.0 - rng_lag, 0.0, 1.0) * np.minimum(vol_r, 4.0)
            save_fac("f6_box_brk_bin_20d", mb, has_trade, i0, i1, is_target=True)
            del amt0, amt_ma20, vol_r, brk_bin, mb
        del hw, lw, hi_lag, lo_lag, rng_lag, brk_str, mc; gc.collect()

    if "f6_mom_accel_5_20" in targets:
        m = _ret_w(c_ff, 5) / 5.0 - _ret_w(c_ff, 20) / 20.0
        save_fac("f6_mom_accel_5_20", m, has_trade, i0, i1, is_target=True)
        del m
    if "f6_mom_diff_20_60" in targets:
        m = _ret_w(c_ff, 20) - _lag(_ret_w(c_ff, 60), 20)
        save_fac("f6_mom_diff_20_60", m, has_trade, i0, i1, is_target=True)
        del m
    del c_ff, has_trade; gc.collect()
    check_mem("F6")
    return sw_items


def build_f7(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    adj_v = np.load(f"{RAW_DIR}/adj_vwap.npy", mmap_mode="r")
    turn_tr = np.load(f"{BASE_DIR}/turn_tr.npy", mmap_mode="r")
    T, N = c_ff.shape

    turn0 = np.where(has_trade & np.isfinite(turn_tr), turn_tr, 0.0).astype(np.float32)
    vwap_clean = np.where(has_trade & np.isfinite(adj_v), adj_v, c_ff).astype(np.float32)
    del adj_v, turn_tr
    tu_vw = (turn0 * vwap_clean).astype(np.float32)
    tu_vw2 = (turn0 * (vwap_clean ** 2)).astype(np.float32)

    for w in (30, 45, 60, 90, 120, 180, 250):
        fn = f"f7_chip_conc_{w}d"
        tu_c = _lag(rolling_sum(turn0, w, min_p=1), 1)
        tuvw_c = _lag(rolling_sum(tu_vw, w, min_p=1), 1)
        tuvw2_c = _lag(rolling_sum(tu_vw2, w, min_p=1), 1)
        mu_t = tuvw_c / np.maximum(tu_c, 1e-6)
        var_t = np.maximum(tuvw2_c / np.maximum(tu_c, 1e-6) - mu_t ** 2, 0.0)
        cc = np.where((tu_c > 1e-6) & (mu_t > 0), -np.sqrt(var_t) / np.maximum(mu_t, 1e-4), np.nan).astype(np.float32)
        save_fac(fn, cc, has_trade, i0, i1, is_target=(fn in targets), is_sweep=True)
        sw_items.append(("chip_conc", "window", w, fn))
        del tu_c, tuvw_c, tuvw2_c, mu_t, var_t, cc; gc.collect()
    del tu_vw, tu_vw2; gc.collect()

    if any(x in targets for x in ("f7_maxvol_px_ratio_60d", "f7_maxvol_px_ratio_120d", "f7_maxvol_px_ratio_250d")):
        amt0 = np.load(f"{BASE_DIR}/amt_0.npy", mmap_mode="r")
        max_a = amt0[:].copy()
        vw_at_max = vwap_clean.copy()
        for k in range(1, 250):
            better = amt0[:-k] > max_a[k:]
            max_a[k:][better] = amt0[:-k][better]
            vw_at_max[k:][better] = vwap_clean[:-k][better]
            if (k + 1) in (60, 120, 250):
                ws = k + 1
                fn = f"f7_maxvol_px_ratio_{ws}d"
                if fn in targets:
                    pr = np.where(vw_at_max > 0, c_ff / np.maximum(vw_at_max, 1e-4) - 1.0, np.nan).astype(np.float32)
                    save_fac(fn, pr, has_trade, i0, i1, is_target=True)
                    del pr
        del amt0, max_a, vw_at_max; gc.collect()

    if "f7_unlock_surge_120_5d" in targets:
        acc_tu = np.zeros((T, N), dtype=np.float32)
        for k in range(1, 121):
            bel = vwap_clean[:-k] <= c_ff[k:]
            acc_tu[k:] += turn0[:-k] * bel
        tu_c120 = _lag(rolling_sum(turn0, 120, min_p=1), 1)
        lo120 = np.where(tu_c120 > 1e-6, acc_tu / np.maximum(tu_c120, 1e-6), np.nan).astype(np.float32)
        save_fac("f7_unlock_surge_120_5d", lo120 - _lag(lo120, 5), has_trade, i0, i1, is_target=True)
        del acc_tu, tu_c120, lo120; gc.collect()

    if "f7_cyq_profit_d20" in targets:
        cyq = np.copy(vwap_clean)
        cur = np.where(np.isfinite(cyq[0]), cyq[0], 10.0).astype(np.float32)
        for t in range(T):
            w_t = np.minimum(1.0, 2.0 * turn0[t])
            valid_t = has_trade[t] & np.isfinite(vwap_clean[t]) & (vwap_clean[t] > 0)
            init_t = valid_t & (~np.isfinite(cur) | (cur <= 0))
            cur = np.where(init_t, vwap_clean[t], cur)
            cur = np.where(valid_t & (~init_t), w_t * vwap_clean[t] + (1.0 - w_t) * cur, cur)
            cyq[t] = cur
        save_fac("f7_cyq_profit_d20", np.where(cyq > 0, c_ff / cyq - 1.0, np.nan), has_trade, i0, i1, is_target=True)
        del cyq, cur; gc.collect()

    del turn0, vwap_clean, c_ff, has_trade; gc.collect()
    check_mem("F7")
    return sw_items


def build_f8a(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    turn_tr = np.load(f"{BASE_DIR}/turn_tr.npy", mmap_mode="r")
    for w in (15, 20, 30, 45, 60, 75, 90):
        fn = f"f8_turn_steady_{w}d"
        tm = rolling_mean(turn_tr, w)
        ts = rolling_std(turn_tr, w)
        m = -ts / np.maximum(tm, 1e-6)
        save_fac(fn, m, has_trade, i0, i1, is_target=(fn in targets), is_sweep=True)
        sw_items.append(("turn_steady", "window", w, fn))
        del tm, ts, m
    del turn_tr; gc.collect()

    for w in (5, 10, 20, 40, 50, 60, 75, 90, 120):
        fn = f"f8_neg_rvol_{w}d"
        is_t = fn in targets
        is_s = w in (40, 50, 60, 75, 90)
        if is_t or is_s:
            rs = np.load(f"{BASE_DIR}/rstd_{w}.npy", mmap_mode="r")
            m = -rs * np.sqrt(242.0)
            save_fac(fn, m, has_trade, i0, i1, is_target=is_t, is_sweep=is_s)
            if is_s:
                sw_items.append(("rvol", "window", w, fn))
            del rs, m
    gc.collect()

    adj_h = np.load(f"{RAW_DIR}/adj_high.npy", mmap_mode="r")
    adj_l = np.load(f"{RAW_DIR}/adj_low.npy", mmap_mode="r")
    with np.errstate(divide="ignore", invalid="ignore"):
        hl_log_sq = np.where(has_trade & (adj_h > adj_l) & (adj_l > 0), np.log(adj_h / np.maximum(adj_l, 1e-4)) ** 2, np.nan).astype(np.float32)
    del adj_h, adj_l; gc.collect()
    for w in (10, 20, 30, 40, 50, 60, 75, 90):
        fn = f"f8_neg_parkinson_{w}d"
        m = -np.sqrt(np.maximum(rolling_mean(hl_log_sq, w) / (4.0 * np.log(2.0)), 0.0) * 242.0)
        save_fac(fn, m, has_trade, i0, i1, is_target=(fn in targets), is_sweep=True)
        sw_items.append(("parkinson", "window", w, fn))
        del m
    del hl_log_sq, has_trade; gc.collect()
    check_mem("F8A")
    return sw_items


def build_f8b(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    r1 = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
    bm = np.load(f"{BASE_DIR}/benchmarks_1d.npz")
    T, N = r1.shape
    T_e = i1 - i0
    r300 = bm["r_300"][:, None]
    ivol_wins = (15, 20, 25, 45, 60, 75, 90, 120)
    # Use disk-backed memmaps for output so RAM stays < 400 MB!
    ivol_mmaps = {}
    for w in ivol_wins:
        fn = f"f8_neg_ivol_{w}d"
        mm = np.lib.format.open_memmap(f"{SWEEP_DIR}/{fn}.npy", mode="w+", dtype=np.float32, shape=(T_e, N))
        mm[:] = np.nan
        ivol_mmaps[w] = mm

    for j0 in range(0, N, 1500):
        j1 = min(N, j0 + 1500)
        r1_c = r1[:, j0:j1]
        ok_c = np.isfinite(r1_c)
        ht_e = has_trade[i0:i1, j0:j1]
        r1_0 = np.where(ok_c, r1_c, 0.0).astype(np.float64)
        rm_0 = np.where(ok_c, r300, 0.0).astype(np.float64)
        cs_cnt = np.cumsum(ok_c.astype(np.float64), axis=0)
        cs_sx = np.cumsum(rm_0, axis=0)
        cs_sy = np.cumsum(r1_0, axis=0)
        cs_sxx = np.cumsum(rm_0 * rm_0, axis=0)
        cs_syy = np.cumsum(r1_0 * r1_0, axis=0)
        cs_sxy = np.cumsum(rm_0 * r1_0, axis=0)
        del r1_c, ok_c, r1_0, rm_0

        def _win_e(cs, w):
            return (cs[i0:i1] - cs[i0 - w : i1 - w])

        for w in ivol_wins:
            cnt = _win_e(cs_cnt, w)
            mx = _win_e(cs_sx, w) / np.maximum(cnt, 1.0)
            my = _win_e(cs_sy, w) / np.maximum(cnt, 1.0)
            vx = np.maximum(_win_e(cs_sxx, w) / np.maximum(cnt, 1.0) - mx * mx, 1e-9)
            vy = np.maximum(_win_e(cs_syy, w) / np.maximum(cnt, 1.0) - my * my, 1e-9)
            cxy = _win_e(cs_sxy, w) / np.maximum(cnt, 1.0) - mx * my
            r2_m = np.clip((cxy ** 2) / (vx * vy), 0.0, 1.0)
            ivol = np.sqrt(np.maximum(vy * (1.0 - r2_m), 0.0) * 242.0)
            ivol_mmaps[w][:, j0:j1] = np.where(ht_e & (cnt >= 10), -ivol, np.nan).astype(np.float32)
            del cnt, mx, my, vx, vy, cxy, r2_m, ivol
        del cs_cnt, cs_sx, cs_sy, cs_sxx, cs_syy, cs_sxy, ht_e; gc.collect()

    import shutil
    for w in ivol_wins:
        fn = f"f8_neg_ivol_{w}d"
        ivol_mmaps[w].flush()
        del ivol_mmaps[w]
        if fn in targets:
            shutil.copyfile(f"{SWEEP_DIR}/{fn}.npy", f"{FAC_DIR}/{fn}.npy")
        sw_items.append(("ivol", "window", w, fn))
    del ivol_mmaps; gc.collect()

    adj_o = np.load(f"{RAW_DIR}/adj_open.npy", mmap_mode="r")
    prev_c_ff = np.load(f"{BASE_DIR}/prev_c_ff.npy", mmap_mode="r")
    gap_ret = np.where(has_trade & (prev_c_ff > 0), adj_o / np.maximum(prev_c_ff, 1e-4) - 1.0, np.nan).astype(np.float32)
    del prev_c_ff
    for w in (5, 8, 10, 12, 15, 20, 30):
        fn = f"f8_gap_ret_sum_{w}d"
        m = rolling_sum(gap_ret, w)
        save_fac(fn, m, has_trade, i0, i1, is_target=(fn in targets), is_sweep=True)
        sw_items.append(("gap_ret_sum", "window", w, fn))
        del m
    del gap_ret; gc.collect()

    adj_h = np.load(f"{RAW_DIR}/adj_high.npy", mmap_mode="r")
    adj_l = np.load(f"{RAW_DIR}/adj_low.npy", mmap_mode="r")
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    ok_r = np.isfinite(r1)
    rng = np.maximum(adj_h - adj_l, 1e-5)
    lo_shad_ok = np.where(has_trade & ok_r & (r1 > -0.02), (np.minimum(adj_o, c_ff) - adj_l) / rng, np.nan).astype(np.float32)
    for w in (10, 20):
        fn = f"f8_lower_shadow_support_{w}d"
        if fn in targets:
            m = rolling_mean(lo_shad_ok, w, min_p=3)
            save_fac(fn, m, has_trade, i0, i1, is_target=True)
            del m
    del adj_h, adj_l, adj_o, c_ff, rng, lo_shad_ok, r1, ok_r, has_trade; gc.collect()
    check_mem("F8B")
    return sw_items


def build_f9(i0, i1, targets, deps_map):
    sw_items = []
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    tradable = np.load(f"{RAW_DIR}/tradable_T.npy", mmap_mode="r")
    fcap = np.load(f"{RAW_DIR}/fcap.npy", mmap_mode="r")
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    amt_ma5 = np.load(f"{BASE_DIR}/amt_ma_5.npy", mmap_mode="r")
    amt_ma20 = np.load(f"{BASE_DIR}/amt_ma_20.npy", mmap_mode="r")
    T, N = c_ff.shape

    clip_r5 = np.clip(_ret_w(c_ff, 5), 0.0, 0.3)
    clip_as = np.clip(amt_ma5 / np.maximum(amt_ma20, 1.0), 0.0, 4.0)
    del amt_ma5, amt_ma20; gc.collect()

    def build_ind_diffusion(ind_path, prefix, windows, is_w2_probe=False):
        ind_mat = np.load(ind_path, mmap_mode="r")
        n_cat = int(ind_mat.max()) + 1
        ti = np.arange(T)[:, None]
        for w in windows:
            rw = _ret_w(c_ff, w)
            leader = np.full((T, N), np.nan, dtype=np.float32)
            for lid in range(n_cat):
                cols = np.flatnonzero((ind_mat == lid).any(axis=0))
                if len(cols) == 0:
                    continue
                m = ind_mat[:, cols] == lid
                sub_fcap = np.where(m & tradable[:, cols], fcap[:, cols], -1.0)
                k_top = min(3, len(cols))
                top_idx = np.argpartition(sub_fcap, -k_top, axis=1)[:, -k_top:]
                sub_rw = np.where(m & tradable[:, cols], rw[:, cols], np.nan)
                top_rw = sub_rw[ti, top_idx]
                with np.errstate(all="ignore"):
                    ld_v = np.nan_to_num(np.nanmax(top_rw, axis=1), nan=0.0)[:, None]
                leader[:, cols] = np.where(m, ld_v, leader[:, cols])
            fn_lead = f"{prefix}_leader_ret_{w}d"
            if fn_lead in targets:
                save_fac(fn_lead, leader, has_trade, i0, i1, is_target=True)
            fn_diff = f"{prefix}_diffusion_lag_{w}d"
            mat = (leader - rw) * clip_r5 * clip_as
            save_fac(fn_diff, mat, has_trade, i0, i1, is_target=(fn_diff in targets), is_sweep=True)
            sw_items.append(("l3_diffusion_lag" if is_w2_probe else "l2_diffusion_lag", "window", w, fn_diff))
            del rw, leader, mat; gc.collect()
        del ind_mat; gc.collect()

    build_ind_diffusion(f"{RAW_DIR}/sw_l2.npy", "f9_l2", (10, 15, 20, 30, 40, 50, 60), is_w2_probe=False)
    build_ind_diffusion(f"{RAW_DIR}/sw_l3.npy", "w2_f9_l3", (10, 20, 30, 40, 60), is_w2_probe=True)
    del clip_r5, clip_as, c_ff, fcap, tradable; gc.collect()

    if "f9_peer60_diffusion_40d" in targets:
        m = load_dep(deps_map, "f9_peer60_diffusion_40d")
        save_fac("f9_peer60_diffusion_40d", m, has_trade, i0, i1, is_target=True)
        del m
    del has_trade; gc.collect()
    check_mem("F9")
    return sw_items


def build_f10(i0, i1, targets, deps_map):
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    tradable = np.load(f"{RAW_DIR}/tradable_T.npy", mmap_mode="r")
    f10_specs = {
        "f10_macomp_x_accel_20": ("f6_ma_tight_std_5_10_20_60", "f6_mom_accel_20_120"),
        "f10_macomp_x_accel_60": ("f6_ma_tight_std_5_10_20_60", "f6_mom_accel_40_120"),
        "f10_macomp_x_skew_20": ("f6_ma_tight_rng_5_60", "f8_skew_20d"),
        "f10_macomp_x_skew_60": ("f6_ma_tight_std_10_20_60_120", "f8_skew_60d"),
        "f10_sweet_rshi_lowdown_60": ("f4_sweet_200_700_band", "f1_rs300_dist_hi_60d", "f1_neg_down_beta_60d"),
        "f10_sweet_rshi_lowdown_120": ("f4_sweet_200_700_band", "f1_rs300_dist_hi_120d", "f1_neg_down_beta_120d"),
        "f10_mildturn_x_nearhi_60": ("f2_mild_turn_accum_40d", "f1_dist_hi_60d"),
        "f10_mildturn_x_nearhi_120": ("f2_mild_turn_accum_40d", "f1_dist_hi_120d"),
        "f10_mildturn_x_nearhi_250": ("f2_mild_turn_accum_40d", "f1_dist_hi_250d"),
        "f10_l2_lead_x_follow_10": ("f9_l2_leader_ret_10d", "f9_l2_diffusion_lag_10d"),
        "f10_l2_lead_x_follow_20": ("f9_l2_leader_ret_20d", "f9_l2_diffusion_lag_20d"),
        "f10_wave2_ma30_dry_combo": ("f3_wave2_ma30_cont", "f3_pullback_dry_amt_20d", "f1_dist_hi_120d"),
        "f10_squeeze_x_brk_40": ("f3_vcp_3stage", "f6_box_brk_cont_60d"),
        "f10_vcp_x_volsurge_60": ("f3_neg_atr_ratio_10_60", "f4_self_amt_mult_1_60"),
        "f10_policy_rs3_x_sweet500": ("f1_ex_300_3d", "f4_sweet_500e"),
        "f10_policy_rs5_x_sweet350": ("f1_ex_300_5d", "f4_sweet_350e"),
        "f10_peer_lead_x_follow_20": ("f9_peer60_ret_20d", "f9_peer60_diffusion_20d"),
    }
    tr_eval = tradable[i0:i1]
    ht_eval = has_trade[i0:i1]
    active_specs = [(fn, ds) for fn, ds in f10_specs.items() if fn in targets]
    # Count remaining uses per dependency so we can free ranks immediately
    rem_uses = {}
    for _, ds in active_specs:
        for d in ds:
            rem_uses[d] = rem_uses.get(d, 0) + 1
    rk_mem = {}
    for fn, ds in active_specs:
        for d in ds:
            if d not in rk_mem:
                raw_d = load_dep(deps_map, d)
                rk_mem[d] = cs_pct_rank(raw_d[i0:i1], tr_eval)
                del raw_d
        prod = rk_mem[ds[0]].copy()
        for d in ds[1:]:
            prod *= rk_mem[d]
        masked = np.where(ht_eval, prod, np.nan).astype(np.float32)
        np.save(f"{FAC_DIR}/{fn}.npy", masked)
        del prod, masked
        for d in ds:
            rem_uses[d] -= 1
            if rem_uses[d] == 0:
                del rk_mem[d]
        gc.collect()
    del rk_mem, tr_eval, ht_eval, tradable, has_trade; gc.collect()
    check_mem("F10")
    return []


BUILDERS = {
    "F1": build_f1, "F2": build_f2, "F3": build_f3, "F4": build_f4, "F5": build_f5,
    "F6": build_f6, "F7": build_f7, "F8A": build_f8a, "F8B": build_f8b, "F9": build_f9, "F10": build_f10,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="ALL")
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    i0, i1, targets, deps_map, manifest = get_ctx()
    tags = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8A", "F8B", "F9", "F10"] if args.only == "ALL" else [x.strip() for x in args.only.split(",")]

    sw_path = f"{MMAP_DIR}/sweep_registry.json"
    sweep_reg = {}
    if os.path.exists(sw_path) and args.only != "ALL":
        with open(sw_path) as f:
            sweep_reg = json.load(f)

    for tag in tags:
        print(f"[step1:{tag}] start...", flush=True)
        items = BUILDERS[tag](i0, i1, targets, deps_map)
        for fam, pname, pval, fn in items:
            lst = sweep_reg.setdefault(fam, [])
            if not any(x["factor"] == fn for x in lst):
                lst.append({"param": pname, "val": pval, "factor": fn})

    with open(sw_path, "w", encoding="utf-8") as f:
        json.dump(sweep_reg, f, ensure_ascii=False, indent=2)

    if args.finalize or args.only == "ALL":
        missing = [c["factor"] for c in manifest["candidates"] if not os.path.exists(f"{FAC_DIR}/{c['factor']}.npy")]
        assert not missing, f"Missing extracted target factors: {missing}"
        print(f"[step1 FINALIZE OK] {len(manifest['candidates'])} target factors + {sum(len(v) for v in sweep_reg.values())} sweep variants ready.", flush=True)

    print(f"[step1 {args.only} DONE] in {time.time()-t0:.1f}s | peak RSS={rss_mb():.1f}MB", flush=True)


if __name__ == "__main__":
    main()

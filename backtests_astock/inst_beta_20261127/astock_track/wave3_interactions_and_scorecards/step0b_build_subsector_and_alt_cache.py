#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0b_build_subsector_and_alt_cache.py
Builds and caches (strictly PIT up to day t close, float32/int8/bool, peak RSS < 1.8 GB):
1) Remaining 1C red-team trap/accel cols: f2_trap_gm_collapse_h09, f2_trap_cash_diverge_h04, f1_np_qoq
2) 2B PIT alt/notice/IR/LHB cols (2021-2026): f2_reg_tox_120d, f2_not_reduce_60d, f2_not_unlock_20d,
   f2_not_pledge_60d, f2_not_contract_60d, f2_not_capex_60d, f2_not_net_cat_60d,
   f1_ir_prosperity_score_60d, f1_ir_accel_20v60, f3_lhb_inst_net_60d_yi
3) Historical CNINFO executive resignation 45d veto (not_resign_45d.npy) directly from cninfo_notices_5y_pit.db
4) Two-Stage Fine Sub-Industry (SW3 421 + SW2 fallback) Ignition & Within-SW3 Leader matrices:
   sw3_ignit_score.npy, in_sw3_ret20_rank.npy, in_sw3_ret5_rank.npy, in_sw3_fmv_rank.npy, sw3_active_cnt.npy
5) Execution/PV helpers: amt20_60_ratio.npy, amt_spike_t0.npy, ret_20d_pre.npy, zt_cnt_5d.npy,
   bj30_regime.npz, stock_names_map.json
Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, gc, json, sqlite3, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import (
    DATA_DIR, INST_ROOT, W2B_MMAP, MOD1C_PARQ, MON_DIR, CACHE_DIR, C1_FAC_DIR,
    get_grid_meta, load_factor_2b_grid, check_mem, rss_mb
)
from backtest_engine import ensure_exec_cache
sys.path.insert(0, f"{INST_ROOT}/astock2_track")
from t1c_common import map_sw_to_us_chain

ALT_PARQ = f"{INST_ROOT}/astock2_track/inst_alt_factors_500_pit.parquet"
ALT_FAC_DIR = f"{CACHE_DIR}/alt_factors"
os.makedirs(ALT_FAC_DIR, exist_ok=True)


def extract_extra_1c(meta: dict) -> None:
    cols = ["f2_trap_gm_collapse_h09", "f2_trap_cash_diverge_h04", "f1_np_qoq"]
    if all(os.path.exists(f"{C1_FAC_DIR}/{c}.npy") for c in cols):
        print("[step0b] Extra 1C cols already cached.", flush=True)
        return
    t0 = time.time()
    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    codes_2b = meta["codes_2b"]
    c_ord = np.argsort(codes_2b)
    c_sorted = codes_2b[c_ord]

    pf = pq.ParquetFile(MOD1C_PARQ)
    mats = {c: np.full((T_e, N), np.nan, dtype=np.float32) for c in cols}
    for b in pf.iter_batches(batch_size=350_000, columns=["dt", "c6"] + cols):
        df = b.to_pandas()
        da = df["dt"].astype(str).str.slice(0, 10).to_numpy(dtype="<U10")
        ca = df["c6"].astype(str).str.zfill(6).to_numpy(dtype="<U6")
        ri = np.searchsorted(dates_ev, da)
        cp = np.searchsorted(c_sorted, ca)
        ok = (
            (ri < T_e) & (cp < N)
            & (dates_ev[np.minimum(ri, T_e - 1)] == da)
            & (c_sorted[np.minimum(cp, N - 1)] == ca)
        )
        if ok.any():
            r_i = ri[ok].astype(np.int32)
            c_i = c_ord[cp[ok]].astype(np.int32)
            for col in cols:
                mats[col][r_i, c_i] = df[col].to_numpy(dtype=np.float32)[ok]
        del df, da, ca
        pa.default_memory_pool().release_unused()
    for col in cols:
        np.save(f"{C1_FAC_DIR}/{col}.npy", mats[col])
    del mats
    gc.collect()
    check_mem("extra 1C")
    print(f"[step0b] Extracted extra 1C in {time.time()-t0:.1f}s", flush=True)


def extract_alt_2b(meta: dict) -> None:
    cols = [
        "f2_reg_investigate_120d", "f2_reg_warning_120d", "f2_reg_delist_warn_120d",
        "f2_not_reduce_60d", "f2_not_unlock_20d", "f2_not_pledge_60d",
        "f2_not_contract_60d", "f2_not_capex_60d", "f2_not_net_cat_60d",
        "f1_ir_prosperity_score_60d", "f1_ir_accel_20v60", "f3_lhb_inst_net_60d_yi",
    ]
    if all(os.path.exists(f"{ALT_FAC_DIR}/{c}.npy") for c in cols) and os.path.exists(f"{ALT_FAC_DIR}/real_reg_tox_120d.npy"):
        print("[step0b] 2B alt cols already cached.", flush=True)
        return
    t0 = time.time()
    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    codes_2b = meta["codes_2b"]
    c_ord = np.argsort(codes_2b)
    c_sorted = codes_2b[c_ord]

    pf = pq.ParquetFile(ALT_PARQ)
    avail = [c for c in cols if c in pf.schema_arrow.names]
    mats = {c: np.full((T_e, N), np.nan, dtype=np.float32) for c in avail}
    for b in pf.iter_batches(batch_size=350_000, columns=["dt", "c6"] + avail):
        df = b.to_pandas()
        da = df["dt"].astype(str).str.slice(0, 10).to_numpy(dtype="<U10")
        ca = df["c6"].astype(str).str.zfill(6).to_numpy(dtype="<U6")
        ri = np.searchsorted(dates_ev, da)
        cp = np.searchsorted(c_sorted, ca)
        ok = (
            (ri < T_e) & (cp < N)
            & (dates_ev[np.minimum(ri, T_e - 1)] == da)
            & (c_sorted[np.minimum(cp, N - 1)] == ca)
        )
        if ok.any():
            r_i = ri[ok].astype(np.int32)
            c_i = c_ord[cp[ok]].astype(np.int32)
            for col in avail:
                mats[col][r_i, c_i] = df[col].to_numpy(dtype=np.float32)[ok]
        del df, da, ca
        pa.default_memory_pool().release_unused()
    for col in avail:
        np.save(f"{ALT_FAC_DIR}/{col}.npy", mats[col])
    real_tox = (
        np.nan_to_num(mats.get("f2_reg_investigate_120d", 0.0), nan=0.0)
        + np.nan_to_num(mats.get("f2_reg_warning_120d", 0.0), nan=0.0)
        + np.nan_to_num(mats.get("f2_reg_delist_warn_120d", 0.0), nan=0.0)
    ).astype(np.float32)
    np.save(f"{ALT_FAC_DIR}/real_reg_tox_120d.npy", real_tox)
    del mats, real_tox
    gc.collect()
    check_mem("alt 2B")
    print(f"[step0b] Extracted {len(avail)} 2B alt cols + real_reg_tox_120d in {time.time()-t0:.1f}s", flush=True)


def extract_resign_45d(meta: dict) -> None:
    out_p = f"{ALT_FAC_DIR}/not_resign_45d.npy"
    if os.path.exists(out_p):
        print("[step0b] not_resign_45d.npy already cached.", flush=True)
        return
    t0 = time.time()
    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    codes_2b = meta["codes_2b"]
    c2idx = {str(c): j for j, c in enumerate(codes_2b)}

    db_path = f"{DATA_DIR}/cninfo_notices_5y_pit.db"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute("""
        SELECT sec_code, pub_datetime_cst, title
        FROM notices
        WHERE pub_datetime_cst >= '2020-10-01' AND pub_datetime_cst <= '2026-11-26 23:59:59'
          AND (title LIKE '%辞职%' OR title LIKE '%辞任%' OR title LIKE '%变更财务负责人%')
          AND (title LIKE '%财务负责人%' OR title LIKE '%财务总监%' OR title LIKE '%总经理%'
               OR title LIKE '%副总经理%' OR title LIKE '%内审%')
    """).fetchall()
    conn.close()

    mat = np.zeros((T_e, N), dtype=bool)
    # Also scan 30 trading days (~45 calendar days) forward from the first t close where notice is strictly known!
    cnt = 0
    for sc, pub_ts, title in rows:
        c6 = str(sc).zfill(6)
        j = c2idx.get(c6, -1)
        if j < 0:
            continue
        p_dt = str(pub_ts)[:10]
        p_tm = str(pub_ts)[11:19] if len(str(pub_ts)) >= 19 else "23:59:59"
        # Strictly known at day t close only if published <= 15:00 on day t, else starts at t+1!
        idx = int(np.searchsorted(dates_ev, p_dt))
        if idx < T_e and dates_ev[idx] == p_dt and p_tm > "15:00:00":
            idx += 1
        if idx < T_e:
            mat[idx : min(T_e, idx + 31), j] = True
            cnt += 1
    np.save(out_p, mat)
    del mat
    print(f"[step0b] Built not_resign_45d.npy ({cnt} events) in {time.time()-t0:.2f}s", flush=True)


def build_sw3_and_pv_helpers(meta: dict) -> None:
    req = [
        f"{CACHE_DIR}/sw3_ignit_score_v2.flag",
        f"{CACHE_DIR}/sw3_ignit_score.npy",
        f"{CACHE_DIR}/in_sw3_ret20_rank.npy",
        f"{CACHE_DIR}/in_sw3_ret5_rank.npy",
        f"{CACHE_DIR}/in_sw3_fmv_rank.npy",
        f"{CACHE_DIR}/amt20_60_ratio.npy",
        f"{CACHE_DIR}/amt_spike_t0.npy",
        f"{CACHE_DIR}/ret_20d_pre.npy",
        f"{CACHE_DIR}/zt_cnt_5d.npy",
        f"{CACHE_DIR}/bj30_regime.npz",
        f"{CACHE_DIR}/us_chain_id.npy",
    ]
    if all(os.path.exists(p) for p in req):
        print("[step0b] SW3 & PV helpers already cached.", flush=True)
        return

    ensure_exec_cache(meta)
    t0 = time.time()
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    tickers = meta["tickers_2b"]

    # 1) PV helpers: amt20_60_ratio, amt_spike_t0, ret_20d_pre, zt_cnt_5d, bj30_regime
    s0_60 = max(0, i0 - 60)
    off = i0 - s0_60
    ht_sl = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[s0_60:]
    amt_sl = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[s0_60:]
    amt60_mat = pd.DataFrame(np.where(ht_sl & (amt_sl > 0), amt_sl, np.nan)).rolling(60, min_periods=20).mean().values[off:].astype(np.float32)
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:]
    amt_t0 = amt_sl[off:]
    amt20_60 = np.where(amt60_mat > 1e4, amt20 / np.maximum(amt60_mat, 1e4), np.nan).astype(np.float32)
    amt_spike = np.where(amt20 > 1e4, amt_t0 / np.maximum(amt20, 1e4), np.nan).astype(np.float32)
    np.save(f"{CACHE_DIR}/amt20_60_ratio.npy", amt20_60)
    np.save(f"{CACHE_DIR}/amt_spike_t0.npy", amt_spike)
    del amt60_mat, amt20_60, amt_spike, amt_sl, ht_sl
    gc.collect()

    ac_ff = np.load(f"{CACHE_DIR}/adj_c_ff.npy", mmap_mode="r")
    r20_pre = np.full((T_e, N), np.nan, dtype=np.float32)
    r20_pre[21:] = (ac_ff[20:-1] / np.maximum(ac_ff[:-21], 1e-6) - 1.0).astype(np.float32)
    np.save(f"{CACHE_DIR}/ret_20d_pre.npy", r20_pre)
    del r20_pre

    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    is_20 = np.array([t.startswith(("688", "689")) for t in tickers])
    cyb = np.array([t.startswith(("300", "301")) for t in tickers])
    zt_thr = np.full((T_e, N), 0.095, dtype=np.float32)
    zt_thr[:, is_20] = 0.195
    i20 = int(np.searchsorted(dates_ev, "2020-08-24"))
    if i20 < T_e:
        zt_thr[i20:, cyb] = 0.195
    zt_thr[:, bt == 2] = 0.295
    zt_day = (np.nan_to_num(r1d, nan=-1.0) >= zt_thr).astype(np.int8)
    zt_5d = pd.DataFrame(zt_day).rolling(5, min_periods=1).sum().fillna(0).values.astype(np.int8)
    np.save(f"{CACHE_DIR}/zt_cnt_5d.npy", zt_5d)
    del r1d, zt_thr, zt_day, zt_5d
    gc.collect()

    # BJ30 continuous regime proxy directly from W2B raw
    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[i0:]
    r5 = np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:]
    bj_m = (bt == 2)
    bj_amt_yi = np.nansum(np.where(ht[:, bj_m], amt_t0[:, bj_m], 0.0), axis=1) / 1e8
    bj_r5_arr = np.where(ht[:, bj_m], r5[:, bj_m], np.nan)
    with np.errstate(all="ignore"):
        bj_ew_r5 = np.nanmean(bj_r5_arr, axis=1)
    np.savez(f"{CACHE_DIR}/bj30_regime.npz", dates=dates_ev, bj30_amt_yi=bj_amt_yi.astype(np.float32), bj30_ew_ret_5d=bj_ew_r5.astype(np.float32))
    del amt_t0, bj_r5_arr
    check_mem("PV helpers & BJ30")

    # 2) Two-Stage Fine Sub-Industry (SW3 421 + SW2 fallback) Ignition & Within-SW3 Ranks
    print("[step0b] Building SW3 (421) Two-Stage Sub-Industry Ignition & Leader Ranks...", flush=True)
    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:]
    sw2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:]
    sw3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0:]
    r20 = np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:]
    amt5 = np.load(f"{W2B_MMAP}/raw/amt5.npy", mmap_mode="r")[i0:]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:]
    ma20 = np.load(f"{CACHE_DIR}/ma_20.npy", mmap_mode="r")
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]
    sw2_sc = np.load(f"{CACHE_DIR}/sw2_sector_score.npy", mmap_mode="r")
    in_sw2_r20 = np.load(f"{CACHE_DIR}/in_sw2_ret20_rank.npy", mmap_mode="r")

    cl_qoq = np.load(f"{W2B_MMAP}/factors/f1_cl_qoq.npy", mmap_mode="r")
    rev_acc = np.load(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy", mmap_mode="r")
    us_lag = np.load(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy", mmap_mode="r")

    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
        unk2 = int(vocab["unk2"])
        unk3 = int(vocab["unk3"])

    # Fast exact us_chain_id (T_e x N) int8 from sw_l1 + sw_l2
    sw1_arr = np.load(f"{W2B_MMAP}/raw/sw_l1.npy", mmap_mode="r")[i0:]
    n_s1, n_s2 = len(vocab["sw1"]), len(vocab["sw2"])
    lut_us = np.full((n_s1 + 2, n_s2 + 2), -1, dtype=np.int8)
    for i1, s1n in enumerate(vocab["sw1"]):
        for i2, s2n in enumerate(vocab["sw2"]):
            lut_us[i1, i2] = map_sw_to_us_chain(s1n, s2n)
    us_cid = lut_us[np.clip(sw1_arr, 0, n_s1), np.clip(sw2, 0, n_s2)]
    np.save(f"{CACHE_DIR}/us_chain_id.npy", us_cid)
    del sw1_arr, us_cid

    sw3_ignit = np.full((T_e, N), np.nan, dtype=np.float32)
    in_sw3_r20 = np.full((T_e, N), np.nan, dtype=np.float32)
    in_sw3_r5 = np.full((T_e, N), np.nan, dtype=np.float32)
    in_sw3_fmv = np.full((T_e, N), np.nan, dtype=np.float32)

    abv_ma20 = (ac > ma20).astype(np.float32)
    mx_g3 = len(vocab["sw3"]) + 1

    for t in range(T_e):
        g3_t = sw3[t]
        g2_t = sw2[t]
        act = trad[t] & np.isfinite(r20[t])
        cols = np.flatnonzero(act)
        if len(cols) < 50:
            continue

        # Build stock-level prosperity blend on day t
        cq_v = cl_qoq[t, cols]
        ra_v = rev_acc[t, cols]
        ul_v = us_lag[t, cols]
        rk_cq = pd.Series(cq_v).rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
        rk_ra = pd.Series(ra_v).rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
        rk_ul = pd.Series(ul_v).rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
        prosp_t = (0.45 * rk_cq + 0.35 * rk_ra + 0.20 * rk_ul).astype(np.float32)

        df_t = pd.DataFrame({
            "col": cols,
            "g3": g3_t[cols],
            "g2": g2_t[cols],
            "r5": np.nan_to_num(r5[t, cols], nan=0.0),
            "r20": r20[t, cols],
            "amt5": np.nan_to_num(amt5[t, cols], nan=0.0),
            "amt20": np.nan_to_num(amt20[t, cols], nan=0.0),
            "fmv": np.nan_to_num(fmv[t, cols], nan=0.0),
            "abv": abv_ma20[t, cols],
            "prosp": prosp_t,
        })

        # Within-SW3 ranks (only meaningful where g3 != unk3 and group size >= 3)
        sub3 = df_t[df_t["g3"] != unk3]
        if not sub3.empty:
            cnt3 = sub3.groupby("g3")["col"].transform("count")
            valid3 = sub3[cnt3 >= 3]
            if not valid3.empty:
                vc = valid3["col"].to_numpy(dtype=np.int32)
                in_sw3_r20[t, vc] = valid3.groupby("g3")["r20"].rank(pct=True).to_numpy(dtype=np.float32)
                in_sw3_r5[t, vc] = valid3.groupby("g3")["r5"].rank(pct=True).to_numpy(dtype=np.float32)
                in_sw3_fmv[t, vc] = valid3.groupby("g3")["fmv"].rank(pct=True).to_numpy(dtype=np.float32)

                agg = valid3.groupby("g3").agg(
                    cnt=("col", "count"),
                    ew_r5=("r5", "mean"),
                    ew_r20=("r20", "mean"),
                    sum_a5=("amt5", "sum"),
                    sum_a20=("amt20", "sum"),
                    breadth=("abv", "mean"),
                    prosp=("prosp", "mean"),
                )
                agg = agg[(agg["cnt"] >= 4) & (agg["sum_a20"] >= 25e8)].copy()
                if len(agg) >= 10:
                    top3 = valid3.sort_values("fmv", ascending=False).groupby("g3").head(3).groupby("g3")["r20"].mean()
                    agg["leader_r20"] = pd.Series(agg.index.map(top3), index=agg.index).fillna(agg["ew_r20"])
                    agg["amt_leap"] = np.log1p(np.maximum(agg["sum_a5"] / np.maximum(agg["sum_a20"], 1.0), 0.1))
                    s3 = (
                        0.25 * agg["amt_leap"].rank(pct=True)
                        + 0.25 * agg["leader_r20"].rank(pct=True)
                        + 0.20 * agg["breadth"].rank(pct=True)
                        + 0.15 * agg["ew_r5"].rank(pct=True)
                        + 0.15 * agg["prosp"].rank(pct=True)
                    )
                    lut3 = np.full(mx_g3, np.nan, dtype=np.float32)
                    for gid, sv in s3.items():
                        lut3[int(gid)] = float(sv)
                    sw3_ignit[t] = lut3[g3_t]

        # Graceful fallback to SW2 where SW3 is tiny/unknown
        miss_sc = ~np.isfinite(sw3_ignit[t]) & np.isfinite(sw2_sc[t])
        if miss_sc.any():
            sw3_ignit[t, miss_sc] = sw2_sc[t, miss_sc]
        miss_r20 = ~np.isfinite(in_sw3_r20[t]) & np.isfinite(in_sw2_r20[t])
        if miss_r20.any():
            in_sw3_r20[t, miss_r20] = in_sw2_r20[t, miss_r20]

    np.save(f"{CACHE_DIR}/sw3_ignit_score.npy", sw3_ignit)
    np.save(f"{CACHE_DIR}/in_sw3_ret20_rank.npy", in_sw3_r20)
    np.save(f"{CACHE_DIR}/in_sw3_ret5_rank.npy", in_sw3_r5)
    np.save(f"{CACHE_DIR}/in_sw3_fmv_rank.npy", in_sw3_fmv)
    open(f"{CACHE_DIR}/sw3_ignit_score_v2.flag", "w").write("v2")

    del trad, sw2, sw3, r5, r20, amt5, amt20, fmv, ma20, ac, abv_ma20, sw2_sc, in_sw2_r20
    del cl_qoq, rev_acc, us_lag, sw3_ignit, in_sw3_r20, in_sw3_r5, in_sw3_fmv
    gc.collect()
    check_mem("SW3 cache")
    print(f"[step0b] Built SW3 & PV helpers in {time.time()-t0:.1f}s", flush=True)


def build_stock_names_map(meta: dict) -> None:
    out_p = f"{CACHE_DIR}/stock_names_map.json"
    if os.path.exists(out_p):
        return
    names = {}
    org = pd.read_parquet(f"{INST_ROOT}/data_patches/_cache_org_basicinfo.parquet", columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"])
    for c, n in zip(org["SECURITY_CODE"].astype(str).str.zfill(6), org["SECURITY_NAME_ABBR"].astype(str)):
        names[c] = n
    tf = pd.read_parquet(f"{MON_DIR}/today_20261127_features.parquet", columns=["c6", "name"])
    for c, n in zip(tf["c6"].astype(str).str.zfill(6), tf["name"].astype(str)):
        if n and n != "nan":
            names[c] = n
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False)
    print(f"[step0b] Saved stock_names_map.json ({len(names)} tickers)", flush=True)


def main():
    meta = get_grid_meta()
    extract_extra_1c(meta)
    extract_alt_2b(meta)
    extract_resign_45d(meta)
    build_sw3_and_pv_helpers(meta)
    build_stock_names_map(meta)
    print(f"[step0b COMPLETE] peak RSS={rss_mb():.1f}MB", flush=True)


if __name__ == "__main__":
    main()

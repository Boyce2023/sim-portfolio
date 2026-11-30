#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_store_pv_val.py
Low-RSS (<1.1 GB) causal PV, Trend/Breakout, Valuation (_pit), 10Y ex-div `dat12`,
and SW1/SW2/SW3 store builder for S3_MainTrendLeader W2A.
Supports arbitrary `out_idx` (weekly eval slices OR time-chunked daily caching).
ZERO akshare, ZERO yfinance, division QFQ strictly (`close_raw / qfq_factor`).
"""
from __future__ import annotations

import gc
import numpy as np
import pandas as pd

from s3_w2a_common import (
    W2B_RAW,
    DiskArrayStore,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    lag_mat,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank_pct,
    rolling_std,
    rolling_sum,
    sel_rows,
    stream_pit_valuation_extra,
)


def _rolling_r2_log_price(log_ac: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal 2D rolling R^2 of log price against time index [0..w-1] (<60 MB RAM!)."""
    T, N = log_ac.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    if T < w:
        return out
    x = np.arange(w, dtype=np.float64)
    xm = x.mean()
    sxx = float(np.sum((x - xm) ** 2))
    dx = x - xm
    M_w = T - w + 1
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        sub = log_ac[:, c0:c1].astype(np.float64)
        sy = np.zeros((M_w, c1 - c0), dtype=np.float64)
        sy2 = np.zeros((M_w, c1 - c0), dtype=np.float64)
        sxy = np.zeros((M_w, c1 - c0), dtype=np.float64)
        cnt = np.zeros((M_w, c1 - c0), dtype=np.int16)
        for k in range(w):
            yk = sub[k : M_w + k]
            fk = np.isfinite(yk)
            yv = np.where(fk, yk, 0.0)
            cnt += fk
            sy += yv
            sy2 += yv * yv
            sxy += dx[k] * yv
        syy = sy2 - (sy * sy) / float(w)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where((cnt == w) & (syy > 1e-12), (sxy * sxy) / (sxx * syy), np.nan)
        out[w - 1 :, c0:c1] = np.clip(r2, 0.0, 1.0).astype(np.float32)
        del sub, sy, sy2, sxy, cnt, syy, r2
    return out


def _compute_causal_dat12(
    ctx: dict,
    ht_all: np.ndarray,
    ac_ff: np.ndarray,
    tsh_all: np.ndarray,
    out_idx: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Low-RSS column-chunked causal 12m ex-dividend cash payout (yi RMB) strictly <= t.
    Returns (dat12_e, dat12_prev1y_e, dat12_prev2y_e) on `out_idx`.
    """
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    ck, r1 = ctx["col_keep"], ctx["t_end"]
    ev_rows = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    M_out = len(ev_rows)
    d0 = np.zeros((M_out, N), dtype=np.float32)
    d1 = np.zeros((M_out, N), dtype=np.float32)
    d2 = np.zeros((M_out, N), dtype=np.float32)

    mm_rc = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    mm_os = np.load(W2B_RAW / "oshare.npy", mmap_mode="r")

    for c0 in range(0, N, 450):
        c1 = min(N, c0 + 450)
        cols = ck[c0:c1]
        v = ht_all[:, c0:c1]
        rc_raw = np.array(mm_rc[:r1, cols], dtype=np.float64)
        os_raw = np.array(mm_os[:r1, cols], dtype=np.float64) / 1e8
        ts_raw = np.array(tsh_all[:, c0:c1], dtype=np.float64) / 1e8
        ac_c = ac_ff[:, c0:c1].astype(np.float64)

        rc_c = pd.DataFrame(np.where(v & (rc_raw > 0), rc_raw, np.nan)).ffill().to_numpy(np.float64)
        os_c = pd.DataFrame(np.where(v & (os_raw > 0), os_raw, np.nan)).ffill().to_numpy(np.float64)
        ts_c = pd.DataFrame(np.where(np.isfinite(ts_raw) & (ts_raw > 0), ts_raw, np.nan)).ffill().to_numpy(np.float64)
        sh_c = np.where(np.isfinite(ts_c) & (ts_c > 0), ts_c, os_c)
        del rc_raw, os_raw, ts_raw

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where((rc_c > 0) & (ac_c > 0), ac_c / rc_c, np.nan)
            log_r = np.log(ratio)
        d_log = np.zeros_like(log_r)
        d_log[1:] = log_r[1:] - log_r[:-1]

        osh_l1, osh_l5 = lag_mat(os_c, 1), lag_mat(os_c, 5)
        tsh_l1, tsh_l5 = lag_mat(ts_c, 1), lag_mat(ts_c, 5)
        with np.errstate(divide="ignore", invalid="ignore"):
            split_f = (
                (np.nan_to_num(np.abs(os_c / np.maximum(osh_l1, 1e-6) - 1.0), nan=0.0) > 0.025)
                | (np.nan_to_num(np.abs(os_c / np.maximum(osh_l5, 1e-6) - 1.0), nan=0.0) > 0.025)
                | (np.nan_to_num(np.abs(ts_c / np.maximum(tsh_l1, 1e-6) - 1.0), nan=0.0) > 0.025)
                | (np.nan_to_num(np.abs(ts_c / np.maximum(tsh_l5, 1e-6) - 1.0), nan=0.0) > 0.025)
            )
        cash_pct = np.where((d_log > 0.0005) & (d_log <= 0.15) & (~split_f) & v, 1.0 - np.exp(-d_log), 0.0)
        prev_rc = lag_mat(rc_c, 1, fill_val=1.0)
        prev_sh = lag_mat(sh_c, 1, fill_val=1.0)
        d_yi = np.where(cash_pct > 0, cash_pct * prev_rc * prev_sh, 0.0)
        d_yi = np.where(np.isfinite(d_yi) & (d_yi >= 0) & (d_yi < 5000.0), d_yi, 0.0)

        cs = np.cumsum(d_yi, axis=0)
        d12_c = np.zeros_like(cs, dtype=np.float32)
        d12_c[252:] = (cs[252:] - cs[:-252]).astype(np.float32)
        d12_c[:252] = cs[:252].astype(np.float32)
        d0[:, c0:c1] = d12_c[i16:][ev_rows]
        d1[:, c0:c1] = lag_mat(d12_c, 252, fill_val=0.0)[i16:][ev_rows]
        d2[:, c0:c1] = lag_mat(d12_c, 504, fill_val=0.0)[i16:][ev_rows]
        del rc_c, os_c, ts_c, sh_c, ac_c, ratio, log_r, d_log, osh_l1, osh_l5, tsh_l1, tsh_l5, split_f, cash_pct, prev_rc, prev_sh, d_yi, cs, d12_c

    del mm_rc, mm_os
    gc.collect()
    return d0, d1, d2


def build_pv_sw_store(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Sub-stage 1 (<1.35 GB RSS): PV, Trend/Breakout, MAs, R2, Trap Overhead, and SW1/2/3."""
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]

    fl = compute_trad_and_flags(ctx, need_zt=True)
    trad_full = fl["trad_e"]
    trad_base_full = fl["trad_base_e"]
    ht_all = fl["ht_all"]
    ht_full = fl["ht_e"]
    ac_ff = fl["ac_ff"]
    ds.put("trad_e", sel_rows(trad_full, out_idx).copy())
    ds.put("trad_base_e", sel_rows(trad_base_full, out_idx).copy())
    ds.put("ht_e", sel_rows(ht_full, out_idx).copy())
    ds.put("dl_e", sel_rows(fl["dl_e"], out_idx).copy())
    ds.put("amt20_e", sel_rows(fl["amt20_e"], out_idx).copy())
    ds.put("is_st_e", sel_rows(fl["is_st_e"], out_idx).copy())
    ds.put("_daily_ht_all", ht_all)
    ds.put("_daily_ac_ff", ac_ff)

    is_zt_full = fl["is_zt_e"].astype(np.float32)
    is_yz_full = fl["is_yz_e"].astype(np.float32)
    is_20_full = np.broadcast_to((fl["is_kcb"] | False)[None, :], (T_ev, N)).copy()
    i20_ev = int(np.searchsorted(ctx["dates_ev"], "2020-08-24"))
    if i20_ev < T_ev:
        is_20_full[i20_ev:, fl["is_cyb"]] = True
    ds.put("is_20_e", sel_rows(is_20_full, out_idx).astype(np.float32))
    del fl, is_20_full
    ds.put("zt_20_e", sel_rows(rolling_sum(is_zt_full, 20, min_p=1), out_idx).copy())
    ds.put("zt_40_e", sel_rows(rolling_sum(is_zt_full, 40, min_p=1), out_idx).copy())
    ds.put("yz_20_e", sel_rows(rolling_sum(is_yz_full, 20, min_p=1), out_idx).copy())
    del is_zt_full, is_yz_full, trad_full
    ds.put("_daily_trad_base", trad_base_full)
    del trad_base_full
    gc.collect()

    # SW1/SW2/SW3
    sw1_full, sw2_full, sw3_full, vocab = build_sw123_pit(ctx)
    ds.put("sw1_e", sel_rows(sw1_full, out_idx).copy())
    ds.put("sw2_e", sel_rows(sw2_full, out_idx).copy())
    ds.put("sw3_e", sel_rows(sw3_full, out_idx).copy())
    ds.put("_daily_sw2", sw2_full)
    ds.put("_daily_sw3", sw3_full)
    ds.put_meta("vocab", vocab)
    del sw1_full, sw2_full, sw3_full
    gc.collect()

    # Adj close / returns / MAs / highs / lows / R2 one at a time
    ac_full = ac_ff[i16:]
    ds.put("ac_e", sel_rows(ac_full, out_idx).copy())

    for w in (5, 10, 20, 40, 60, 120, 250):
        lg = lag_mat(ac_ff, w)[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where((lg > 0) & ht_full, ac_full / lg - 1.0, np.nan).astype(np.float32)
        ds.put(f"r{w}_e", sel_rows(rw, out_idx).copy())
        if w == 60:
            ds.put("r60_lag20_e", sel_rows(lag_mat(rw, 20), out_idx).copy())
        del lg, rw
    r1_full = load_raw_slice(ctx, "ret_1d", eval_only=True)
    ds.put("r1_e", sel_rows(r1_full, out_idx).copy())
    r1_tr = np.where(ht_full, r1_full, np.nan).astype(np.float32)
    for w in (20, 60, 120):
        vol_w = (rolling_std(r1_tr, w, min_p=max(10, w // 2)) * np.float32(np.sqrt(252.0))).astype(np.float32)
        ds.put(f"vol{w}_e", sel_rows(vol_w, out_idx).copy())
        del vol_w
    r1_dn = np.where(ht_full & np.isfinite(r1_tr), np.minimum(r1_tr, 0.0), np.nan).astype(np.float32)
    ds.put("dnvol60_e", sel_rows((rolling_std(r1_dn, 60, min_p=30) * np.float32(np.sqrt(252.0))).astype(np.float32), out_idx).copy())
    del r1_tr, r1_dn
    gc.collect()

    for m in (5, 10, 20, 30, 60, 120, 250):
        ma = rolling_mean(ac_ff, m, min_p=max(3, m // 2))
        ma_e = ma[i16:]
        ds.put(f"ma{m}_e", sel_rows(ma_e, out_idx).copy())
        if m in (20, 60, 120):
            slp = np.where(lag_mat(ma, 10)[i16:] > 0, ma_e / np.maximum(lag_mat(ma, 10)[i16:], 1e-6) - 1.0, np.nan).astype(np.float32)
            ds.put(f"ma{m}_slp10_e", sel_rows(slp, out_idx).copy())
            del slp
        if m == 60:
            ab60 = np.where(ht_all & np.isfinite(ma), (ac_ff >= ma).astype(np.float32), np.nan).astype(np.float32)
            ds.put("days_below_ma60_250_e", sel_rows(rolling_sum(1.0 - ab60, 250, min_p=60)[i16:], out_idx).copy())
            del ab60
        if m == 20:
            ab20 = np.where(ht_all & np.isfinite(ma), (ac_ff >= 0.98 * ma).astype(np.float32), np.nan).astype(np.float32)
            ds.put("ma20_hold_40_e", sel_rows(rolling_mean(ab20, 40, min_p=20)[i16:], out_idx).copy())
            del ab20
        del ma, ma_e
    gc.collect()

    with np.errstate(divide="ignore", invalid="ignore"):
        log_ac = np.where(ac_ff > 0, np.log(ac_ff), np.nan).astype(np.float32)
    for w in (40, 60):
        ds.put(f"r2_{w}_e", sel_rows(_rolling_r2_log_price(log_ac, w)[i16:], out_idx).copy())
    del log_ac
    gc.collect()

    hi60, lo60 = rolling_max(ac_ff, 60, min_p=20)[i16:], rolling_min(ac_ff, 60, min_p=20)[i16:]
    hi120, lo120 = rolling_max(ac_ff, 120, min_p=40)[i16:], rolling_min(ac_ff, 120, min_p=40)[i16:]
    hi250, lo250 = rolling_max(ac_ff, 250, min_p=60)[i16:], rolling_min(ac_ff, 250, min_p=60)[i16:]
    hi500 = rolling_max(ac_ff, 500, min_p=60)[i16:]
    ath = np.fmax.accumulate(np.where(np.isfinite(ac_ff), ac_ff, -1.0), axis=0)[i16:]
    ds.put("hi60_e", sel_rows(hi60, out_idx).copy()); ds.put("lo60_e", sel_rows(lo60, out_idx).copy())
    ds.put("hi120_e", sel_rows(hi120, out_idx).copy()); ds.put("lo120_e", sel_rows(lo120, out_idx).copy())
    ds.put("hi250_e", sel_rows(hi250, out_idx).copy()); ds.put("lo250_e", sel_rows(lo250, out_idx).copy())
    ds.put("hi500_e", sel_rows(hi500, out_idx).copy())
    ds.put("ath_e", sel_rows(np.where(ath > 0, ath, np.nan).astype(np.float32), out_idx).copy())
    ds.put("hi500_pre60_e", sel_rows(rolling_max(lag_mat(ac_ff, 60), 440, min_p=40)[i16:], out_idx).copy())

    eval_rows_target = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    dd_pt_sl = np.full((len(eval_rows_target), N), np.nan, dtype=np.float32)
    for idx_k, ev_t in enumerate(eval_rows_target):
        t_abs = i16 + int(ev_t)
        w0 = max(0, t_abs - 499)
        seg = ac_ff[w0 : t_abs + 1]
        cols = np.flatnonzero(np.any(np.isfinite(seg), axis=0) & ht_full[ev_t])
        if not len(cols):
            continue
        sub = seg[:, cols]
        pk_pos = np.nanargmax(sub, axis=0)
        pk_val = sub[pk_pos, np.arange(len(cols))]
        rows_ix = np.arange(sub.shape[0])[:, None]
        tr_val = np.nanmin(np.where(rows_ix >= pk_pos[None, :], sub, np.nan), axis=0)
        dd_pt_sl[idx_k, cols] = np.where(pk_val > 0, 1.0 - tr_val / pk_val, np.nan).astype(np.float32)
    ds.put("dd_2y_pt_e", dd_pt_sl)
    del dd_pt_sl, hi60, lo60, hi120, lo120, hi250, lo250, hi500, ath
    gc.collect()

    cr_all = load_raw_slice(ctx, "close_raw", eval_only=False)
    cr_tr = np.where(ht_all & (cr_all > 0), cr_all, np.nan).astype(np.float32)
    min10 = rolling_min(lag_mat(cr_tr, 1), 10, min_p=5)[i16:]
    min30 = rolling_min(lag_mat(cr_tr, 1), 30, min_p=15)[i16:]
    anom_hr = np.minimum(2.0 - cr_all[i16:] / np.maximum(min10, 1e-4), 3.0 - cr_all[i16:] / np.maximum(min30, 1e-4)).astype(np.float32)
    ds.put("anom_headroom_e", sel_rows(anom_hr, out_idx).copy())
    del cr_all, cr_tr, min10, min30, anom_hr
    gc.collect()

    amt_all = load_raw_slice(ctx, "amount", eval_only=False)
    amt_yi = np.where(ht_all & (amt_all > 0), amt_all / np.float32(1e8), np.nan).astype(np.float32)
    del amt_all
    amt5, amt20, amt60 = rolling_mean(amt_yi, 5, min_p=3)[i16:], rolling_mean(amt_yi, 20, min_p=12)[i16:], rolling_mean(amt_yi, 60, min_p=30)[i16:]
    amt_e = amt_yi[i16:]
    ds.put("amt_yi_e", sel_rows(amt_e, out_idx).copy())
    ds.put("amt5_e", sel_rows(amt5, out_idx).copy())
    ds.put("amt60_e", sel_rows(amt60, out_idx).copy())
    ds.put("amt_ratio_20_e", sel_rows((amt_e / np.maximum(amt20, 1e-4)).astype(np.float32), out_idx).copy())
    ds.put("amt5_vs_60_e", sel_rows((amt5 / np.maximum(amt60, 1e-4)).astype(np.float32), out_idx).copy())

    is_dn = np.where(ht_full & np.isfinite(r1_full), (r1_full < 0).astype(np.float32), np.nan)
    is_up = np.where(ht_full & np.isfinite(r1_full), (r1_full > 0).astype(np.float32), np.nan)
    for w in (10, 40):
        adn = rolling_sum(np.nan_to_num(amt_e * is_dn, nan=0.0), w, min_p=4) / np.maximum(rolling_sum(np.nan_to_num(is_dn, nan=0.0), w, min_p=4), 1.0)
        aup = rolling_sum(np.nan_to_num(amt_e * is_up, nan=0.0), w, min_p=4) / np.maximum(rolling_sum(np.nan_to_num(is_up, nan=0.0), w, min_p=4), 1.0)
        ds.put(f"washout_du_{w}_e", sel_rows((adn / np.maximum(aup, 1e-4)).astype(np.float32), out_idx).copy())
        del adn, aup

    trapped_sl = np.full((len(eval_rows_target), N), np.nan, dtype=np.float32)
    amt_clean = np.nan_to_num(amt_yi, nan=0.0)
    for idx_k, ev_t in enumerate(eval_rows_target):
        t_abs = i16 + int(ev_t)
        w0, w1 = max(0, t_abs - 500), max(0, t_abs - 60)
        if w1 <= w0 + 10:
            continue
        cur = ac_ff[t_abs]
        cols = np.flatnonzero(ht_full[ev_t] & np.isfinite(cur))
        if not len(cols):
            continue
        tot_a = np.sum(amt_clean[w0:w1, cols], axis=0)
        above_a = np.sum(np.where(ac_ff[w0:w1, cols] > cur[None, cols], amt_clean[w0:w1, cols], 0.0), axis=0)
        trapped_sl[idx_k, cols] = np.where(tot_a > 1e-4, above_a / np.maximum(tot_a, 1e-4), np.nan).astype(np.float32)
    ds.put("trapped_500_60_e", trapped_sl)
    del trapped_sl, amt_clean, amt_yi, amt5, amt20, amt60, amt_e, is_dn, is_up, r1_full
    gc.collect()

    turn_all = load_raw_slice(ctx, "turn", eval_only=False)
    turn_tr = np.where(ht_all & np.isfinite(turn_all) & (turn_all > 0), turn_all, np.nan).astype(np.float32)
    ds.put("turn_e", sel_rows(turn_tr[i16:], out_idx).copy())
    ds.put("turn20_e", sel_rows(rolling_mean(turn_tr, 20, min_p=10)[i16:], out_idx).copy())
    ds.put("turn_base300_e", sel_rows(rolling_mean(lag_mat(turn_tr, 60), 300, min_p=60)[i16:], out_idx).copy())
    del turn_all, turn_tr, ht_all, ac_ff
    gc.collect()
    check_mem("Store_PV_SW")


def build_val_dat12_store(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Sub-stage 2 (<1.2 GB RSS): Strictly PIT Valuation (_pit), dat12 ex-div, and MV."""
    i16 = ctx["i16"]
    ht_all = ds["_daily_ht_all"]
    ac_ff = ds["_daily_ac_ff"]
    ht_full = ht_all[i16:]

    val_ex = stream_pit_valuation_extra(ctx, cols=("pbMRQ_pit", "psTTM_pit", "total_shares"), out_dir=ds._root)
    tsh_all = val_ex.pop("total_shares")
    d0, d1, d2 = _compute_causal_dat12(ctx, ht_all, ac_ff, tsh_all, out_idx)
    ds.put("dat12_e", d0); ds.put("dat12_p1y_e", d1); ds.put("dat12_p2y_e", d2)
    del d0, d1, d2, tsh_all, ht_all, ac_ff
    (ds._root / "_mm_total_shares.npy").unlink(missing_ok=True)
    ds.pop("_daily_ht_all"); ds.pop("_daily_ac_ff")
    gc.collect()

    pe_full = np.where(ht_full, load_raw_slice(ctx, "peTTM_pit", eval_only=True), np.nan).astype(np.float32)
    ds.put("pe_pit_e", sel_rows(pe_full, out_idx).copy())
    pe_pos = np.where(pe_full > 0, pe_full, np.nan).astype(np.float32)
    pe_hi2y = rolling_max(pe_pos, 500, min_p=30)
    ds.put("pe_comp2y_e", sel_rows(np.where((pe_pos > 0) & (pe_hi2y > 0), 1.0 - pe_pos / pe_hi2y, np.nan).astype(np.float32), out_idx).copy())
    ds.put("pe_pct3y_e", sel_rows(rolling_rank_pct(pe_pos, 750, min_p=60), out_idx).copy())
    del pe_full, pe_pos, pe_hi2y
    gc.collect()

    for vn, col_nm, win_p in [("pb", "pbMRQ_pit", 1215), ("ps", "psTTM_pit", 1215)]:
        raw_mm = val_ex.pop(col_nm)
        raw_arr = np.array(raw_mm[i16:], dtype=np.float32, copy=True)
        del raw_mm
        (ds._root / f"_mm_{col_nm}.npy").unlink(missing_ok=True)
        vp = np.where(ht_full & (raw_arr > 0), raw_arr, np.nan).astype(np.float32)
        ds.put(f"{vn}_pit_e", sel_rows(np.where(ht_full, raw_arr, np.nan).astype(np.float32), out_idx).copy())
        del raw_arr
        vhi = rolling_max(vp, 500, min_p=30)
        ds.put(f"{vn}_comp2y_e", sel_rows(np.where((vp > 0) & (vhi > 0), 1.0 - vp / vhi, np.nan).astype(np.float32), out_idx).copy())
        del vhi
        ds.put(f"{vn}_pct5y_e", sel_rows(rolling_rank_pct(vp, win_p, min_p=60), out_idx).copy())
        del vp
        gc.collect()
    del val_ex, ht_full
    ds.put("fmv_e", load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx))
    ds.put("tmv_e", load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=out_idx))
    check_mem("Store_Val_Dat12")

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
bank_a1_pv_val.py
Builds ~82 strictly PIT continuous Price/Volume/Size/Liquidity/Volatility/Technical/Valuation
raw features across 2016-2026 (`10y_full`), supporting `--mode slice` and `--mode full_select`
with optional `--cutoff 2024-12-31` physical truncation.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from u_common import (
    CACHE_BANK_DIR,
    MINE_DIR,
    W2B_RAW,
    build_sw123_pit,
    check_mem,
    compute_trad_and_amt20_T,
    cs_rel_sw2_diff,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank_pct,
    rolling_std,
    rolling_sum,
    sel_rows,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "full_select"), default="slice")
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--out-dir", default=str(CACHE_BANK_DIR))
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_set = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None

    ctx = load_grid_context(cutoff=cutoff)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    out_idx = np.load(MINE_DIR / "eval_base.npz")["eval_ev_indices"] if args.mode == "slice" else None

    manifest: dict[str, dict] = {}

    def _emit(name: str, mat_ev: np.ndarray, group: str, era_scope: str = "10y_full", already_sliced: bool = False) -> None:
        manifest[name] = {"group": group, "era_scope": era_scope, "source": "bank_a1_pv_val"}
        if keep_set is not None and name not in keep_set:
            return
        sl = (mat_ev if (already_sliced or out_idx is None) else mat_ev[out_idx]).astype(np.float32)
        np.save(out_dir / f"{name}.npy", sl)

    fl = compute_trad_and_amt20_T(ctx)
    ht_all = fl["ht_all"]
    ht_e = fl["ht_e"]
    ac_ff = fl["ac_ff"]
    trad_T = fl["trad_T"]
    trad_amt20_T = fl["trad_amt20_T"]
    amt20_e = fl["amt20_e"]
    del fl
    gc.collect()

    trad_sl = sel_rows(trad_amt20_T, out_idx)
    _, sw2_e, _, vocab = build_sw123_pit(ctx)
    sw2_sl = sel_rows(sw2_e, out_idx)
    unk2, n_sw2 = vocab["unk2"], len(vocab["sw2"])
    del sw2_e
    gc.collect()

    # 1. Size, Price, Liquidity
    fmv_e = load_raw_slice(ctx, "float_mv_yi", eval_only=True)
    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True)
    cl_raw_e = load_raw_slice(ctx, "close_raw", eval_only=True)
    _emit("raw_log_fmv", np.where(ht_e & (fmv_e > 0), np.log1p(fmv_e), np.nan), "Size_Liq")
    _emit("raw_log_tmv", np.where(ht_e & (tmv_e > 0), np.log1p(tmv_e), np.nan), "Size_Liq")
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_float_ratio", np.where(ht_e & (tmv_e > 0), np.clip(fmv_e / tmv_e, 0.0, 1.0), np.nan), "Size_Liq")
    _emit("raw_fmv_rel_sw2", cs_rel_sw2_diff(sel_rows(np.where(ht_e & (fmv_e > 0), np.log1p(fmv_e), np.nan), out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Size_Liq", already_sliced=True)
    _emit("raw_log_amt20", np.where(ht_e & (amt20_e > 0), np.log1p(amt20_e / 1e8), np.nan), "Size_Liq")
    _emit("raw_amt20_yi", np.where(ht_e & (amt20_e > 0), amt20_e / 1e8, np.nan), "Size_Liq")
    _emit("raw_close_raw", np.where(ht_e & (cl_raw_e > 0), cl_raw_e, np.nan), "Size_Liq")
    _emit("raw_close_log", np.where(ht_e & (cl_raw_e > 0), np.log(cl_raw_e), np.nan), "Size_Liq")
    del fmv_e, tmv_e, cl_raw_e
    gc.collect()

    amt_all = load_raw_slice(ctx, "amount")
    amt_tr = np.where(ht_all & (amt_all > 0), amt_all, np.nan).astype(np.float32)
    amt_e = amt_all[i16:].astype(np.float32)
    del amt_all
    amt5_e = rolling_mean(amt_tr, 5, min_p=3)[i16:]
    amt20_mean_all = rolling_mean(amt_tr, 20, min_p=10)
    amt20_pre_e = lag_mat(amt20_mean_all, 1)[i16:]
    amt60_pre_e = lag_mat(rolling_mean(amt_tr, 60, min_p=20), 1)[i16:]
    amt_std20_e = rolling_std(amt_tr, 20, min_p=10)[i16:]
    del amt20_mean_all
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_amt5_yi", np.where(ht_e, amt5_e / 1e8, np.nan), "Size_Liq")
        _emit("raw_amt_r_1v20", np.where(ht_e & (amt20_pre_e > 1e5), amt_e / amt20_pre_e, np.nan), "Size_Liq")
        _emit("raw_amt_r_5v20", np.where(ht_e & (amt20_pre_e > 1e5), amt5_e / amt20_pre_e, np.nan), "Size_Liq")
        _emit("raw_amt_r_5v60", np.where(ht_e & (amt60_pre_e > 1e5), amt5_e / amt60_pre_e, np.nan), "Size_Liq")
        _emit("raw_amt_r_20v60", np.where(ht_e & (amt60_pre_e > 1e5), amt20_e / amt60_pre_e, np.nan), "Size_Liq")
        _emit("raw_amt_cv_20d", np.where(ht_e & (amt20_e > 1e5), amt_std20_e / amt20_e, np.nan), "Size_Liq")
    del amt5_e, amt20_pre_e, amt60_pre_e, amt_std20_e, amt20_e, amt_e
    gc.collect()

    # Turnover & Amihud
    turn_all = load_raw_slice(ctx, "turn")
    turn_tr = np.where(ht_all & np.isfinite(turn_all) & (turn_all >= 0), turn_all, np.nan).astype(np.float32)
    del turn_all
    turn1_e = turn_tr[i16:]
    turn5_e = rolling_mean(turn_tr, 5, min_p=3)[i16:]
    turn20_e = rolling_mean(turn_tr, 20, min_p=10)[i16:]
    turn60_e = rolling_mean(turn_tr, 60, min_p=20)[i16:]
    turn20_pre = lag_mat(rolling_mean(turn_tr, 20, min_p=10), 1)[i16:]
    turn60_pre = lag_mat(rolling_mean(turn_tr, 60, min_p=20), 1)[i16:]
    turn_std20_e = rolling_std(turn_tr, 20, min_p=10)[i16:]
    _emit("raw_turn_1d", np.where(ht_e, turn1_e, np.nan), "Size_Liq")
    _emit("raw_turn_5d", np.where(ht_e, turn5_e, np.nan), "Size_Liq")
    _emit("raw_turn_20d", np.where(ht_e, turn20_e, np.nan), "Size_Liq")
    _emit("raw_turn_60d", np.where(ht_e, turn60_e, np.nan), "Size_Liq")
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_turn_amp_5v20", np.where(ht_e & (turn20_pre > 1e-4), turn5_e / turn20_pre, np.nan), "Size_Liq")
        _emit("raw_turn_amp_5v60", np.where(ht_e & (turn60_pre > 1e-4), turn5_e / turn60_pre, np.nan), "Size_Liq")
        _emit("raw_turn_amp_20v60", np.where(ht_e & (turn60_pre > 1e-4), turn20_e / turn60_pre, np.nan), "Size_Liq")
        _emit("raw_turn_cv_20d", np.where(ht_e & (turn20_e > 1e-4), turn_std20_e / turn20_e, np.nan), "Size_Liq")
    _emit("raw_turn20_rel_sw2", cs_rel_sw2_diff(sel_rows(turn20_e, out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Size_Liq", already_sliced=True)
    del turn_tr, turn1_e, turn5_e, turn20_e, turn60_e, turn20_pre, turn60_pre, turn_std20_e
    gc.collect()

    # 2. Returns, Drawdowns, MAs, Positions
    ac_e = ac_ff[i16:]
    p1_all = lag_mat(ac_ff, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r1_all = np.where(ht_all & (p1_all > 0), ac_ff / p1_all - 1.0, np.nan).astype(np.float32)
    del p1_all
    r1_e = r1_all[i16:]
    _emit("raw_ret_1d", np.where(ht_e, r1_e, np.nan), "Mom_DD")
    with np.errstate(divide="ignore", invalid="ignore"):
        amihud_daily = np.where(ht_all & (amt_tr > 1e5) & np.isfinite(r1_all), np.abs(r1_all) / (amt_tr / 1e8), np.nan).astype(np.float32)
    _emit("raw_amihud_20d", np.where(ht_e, rolling_mean(amihud_daily, 20, min_p=10)[i16:], np.nan), "Size_Liq")
    del amt_tr, amihud_daily
    gc.collect()

    for w in (5, 10, 20, 40, 60, 120, 250):
        lg = lag_mat(ac_ff, w)[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where(ht_e & (lg > 0), ac_e / lg - 1.0, np.nan).astype(np.float32)
        _emit(f"raw_ret_{w}d", rw, "Mom_DD")
        if w in (20, 60):
            _emit(f"raw_ret{w}_rel_sw2", cs_rel_sw2_diff(sel_rows(rw, out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Mom_DD", already_sliced=True)
        del lg, rw

    p20_all = lag_mat(ac_ff, 20)[i16:]
    p120_all = lag_mat(ac_ff, 120)[i16:]
    p250_all = lag_mat(ac_ff, 250)[i16:]
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_ret_skip_120_20", np.where(ht_e & (p120_all > 0), p20_all / p120_all - 1.0, np.nan), "Mom_DD")
        _emit("raw_ret_skip_250_20", np.where(ht_e & (p250_all > 0), p20_all / p250_all - 1.0, np.nan), "Mom_DD")
    del p20_all, p120_all, p250_all

    # MAs & Bias
    ma20_all = rolling_mean(ac_ff, 20, min_p=10)
    ma20_e = ma20_all[i16:]
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_ma_slope_20d", np.where(ht_e & (lag_mat(ma20_all, 5)[i16:] > 0), ma20_e / lag_mat(ma20_all, 5)[i16:] - 1.0, np.nan), "Mom_DD")
    del ma20_all
    for m in (10, 20, 60, 120, 250):
        ma = ma20_e if m == 20 else rolling_mean(ac_ff, m, min_p=max(5, m // 3))[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            _emit(f"raw_bias_ma{m}", np.where(ht_e & (ma > 0), ac_e / ma - 1.0, np.nan), "Mom_DD")
        if m == 60:
            with np.errstate(divide="ignore", invalid="ignore"):
                _emit("raw_ma_spread_20_60", np.where(ht_e & (ma > 0), ma20_e / ma - 1.0, np.nan), "Mom_DD")
        if m != 20:
            del ma
    del ma20_e
    gc.collect()

    # Drawdown from adjusted high & Range position
    hi_raw_all = load_raw_slice(ctx, "high_raw")
    lo_raw_all = load_raw_slice(ctx, "low_raw")
    qf_all = load_raw_slice(ctx, "qfq_factor")
    with np.errstate(divide="ignore", invalid="ignore"):
        ahi_all = np.where(ht_all & (qf_all > 0), hi_raw_all / qf_all, np.nan).astype(np.float32)
        alo_all = np.where(ht_all & (qf_all > 0), lo_raw_all / qf_all, np.nan).astype(np.float32)
    del qf_all
    gc.collect()
    for w in (20, 40, 60, 120, 250):
        hiw = rolling_max(ahi_all, w, min_p=max(5, w // 3))[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            _emit(f"raw_dd_hi_{w}d", np.where(ht_e & (hiw > 0), ac_e / hiw - 1.0, np.nan), "Mom_DD")
        if w in (60, 120, 250):
            low = rolling_min(alo_all, w, min_p=max(5, w // 3))[i16:]
            with np.errstate(divide="ignore", invalid="ignore"):
                _emit(f"raw_pos_{w}d", np.where(ht_e & (hiw > low), np.clip((ac_e - low) / np.maximum(hiw - low, 1e-6), 0.0, 1.0), np.nan), "Mom_DD")
            del low
        del hiw
    gc.collect()

    # ATR, HL range, intraday amp, shadows
    prev_ac_all = lag_mat(ac_ff, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tr_pct = np.where(ht_all & (prev_ac_all > 0), (ahi_all - alo_all) / prev_ac_all, np.nan).astype(np.float32)
    del prev_ac_all
    _emit("raw_atr14_pct", np.where(ht_e, rolling_mean(tr_pct, 14, min_p=7)[i16:], np.nan), "Vol_Tech")
    _emit("raw_atr20_pct", np.where(ht_e, rolling_mean(tr_pct, 20, min_p=10)[i16:], np.nan), "Vol_Tech")
    del tr_pct
    hi20_e = rolling_max(ahi_all, 20, min_p=10)[i16:]
    lo20_e = rolling_min(alo_all, 20, min_p=10)[i16:]
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_hl_range_20d", np.where(ht_e & (ac_e > 0), (hi20_e - lo20_e) / ac_e, np.nan), "Vol_Tech")
    del hi20_e, lo20_e, ahi_all, alo_all

    op_raw_all = load_raw_slice(ctx, "open_raw")
    cl_raw_all = load_raw_slice(ctx, "close_raw")
    rng_raw = np.maximum(hi_raw_all - lo_raw_all, 1e-4)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp1 = np.where(ht_all & (cl_raw_all > 0), (hi_raw_all - lo_raw_all) / cl_raw_all, np.nan).astype(np.float32)
        ush1 = np.where(ht_all, (hi_raw_all - np.maximum(op_raw_all, cl_raw_all)) / rng_raw, np.nan).astype(np.float32)
        lsh1 = np.where(ht_all, (np.minimum(op_raw_all, cl_raw_all) - lo_raw_all) / rng_raw, np.nan).astype(np.float32)
    del hi_raw_all, lo_raw_all, op_raw_all, cl_raw_all, rng_raw
    _emit("raw_intraday_amp_5d", np.where(ht_e, rolling_mean(amp1, 5, min_p=3)[i16:], np.nan), "Vol_Tech")
    _emit("raw_upper_shadow_5d", np.where(ht_e, rolling_mean(ush1, 5, min_p=3)[i16:], np.nan), "Vol_Tech")
    _emit("raw_lower_shadow_5d", np.where(ht_e, rolling_mean(lsh1, 5, min_p=3)[i16:], np.nan), "Vol_Tech")
    del amp1, ush1, lsh1
    gc.collect()

    # 3. Volatility, RSI, Skew, Beta, Idio Vol
    v10 = rolling_std(r1_all, 10, min_p=5)[i16:]
    v20 = rolling_std(r1_all, 20, min_p=10)[i16:]
    v60 = rolling_std(r1_all, 60, min_p=20)[i16:]
    v120 = rolling_std(r1_all, 120, min_p=40)[i16:]
    _emit("raw_vol_10d", np.where(ht_e, v10, np.nan), "Vol_Tech")
    _emit("raw_vol_20d", np.where(ht_e, v20, np.nan), "Vol_Tech")
    _emit("raw_vol_60d", np.where(ht_e, v60, np.nan), "Vol_Tech")
    _emit("raw_vol_120d", np.where(ht_e, v120, np.nan), "Vol_Tech")
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_vol_ratio_10v60", np.where(ht_e & (v60 > 1e-4), v10 / v60, np.nan), "Vol_Tech")
    del v10, v60, v120

    down_sq = np.where(np.isfinite(r1_all), np.minimum(r1_all, 0.0) ** 2, np.nan).astype(np.float32)
    down_vol20 = np.sqrt(np.maximum(rolling_mean(down_sq, 20, min_p=10)[i16:], 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_down_vol_ratio_20d", np.where(ht_e & (v20 > 1e-4), down_vol20 / v20, np.nan), "Vol_Tech")
    del down_sq, down_vol20

    gain_all = np.where(np.isfinite(r1_all), np.maximum(r1_all, 0.0), np.nan).astype(np.float32)
    loss_all = np.where(np.isfinite(r1_all), np.maximum(-r1_all, 0.0), np.nan).astype(np.float32)
    for w in (6, 14):
        ag = rolling_mean(gain_all, w, min_p=max(3, w // 2))[i16:]
        al = rolling_mean(loss_all, w, min_p=max(3, w // 2))[i16:]
        _emit(f"raw_rsi{w}", np.where(ht_e & ((ag + al) > 1e-8), 100.0 * ag / np.maximum(ag + al, 1e-8), np.nan), "Vol_Tech")
        del ag, al
    del gain_all, loss_all

    _emit("raw_up_days_20d", np.where(ht_e, rolling_mean(np.where(np.isfinite(r1_all), (r1_all > 0).astype(np.float32), np.nan), 20, min_p=10)[i16:], np.nan), "Vol_Tech")
    _emit("raw_max_ret_20d", np.where(ht_e, rolling_max(r1_all, 20, min_p=10)[i16:], np.nan), "Vol_Tech")
    _emit("raw_min_ret_20d", np.where(ht_e, rolling_min(r1_all, 20, min_p=10)[i16:], np.nan), "Vol_Tech")

    # Skewness 20d
    mu20_all = rolling_mean(r1_all, 20, min_p=10)
    diff_mu = r1_all - mu20_all
    m3_e = rolling_mean(diff_mu ** 3, 20, min_p=10)[i16:]
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit("raw_skew_20d", np.where(ht_e & (v20 > 1e-4), np.clip(m3_e / (v20 ** 3), -5.0, 5.0), np.nan), "Vol_Tech")
    del mu20_all, diff_mu, m3_e

    # Market Beta (causal <= T cross-sectional EW return) & Idio Vol
    mkt_r1 = np.zeros(T_all, dtype=np.float32)
    for t in range(T_all):
        m = ht_all[t] & np.isfinite(r1_all[t])
        if m.sum() >= 50:
            mkt_r1[t] = float(np.mean(r1_all[t, m]))
    mkt_2d = mkt_r1[:, None]
    rm_prod = r1_all * mkt_2d
    for w in (60, 250):
        cov = rolling_mean(rm_prod, w, min_p=max(20, w // 2))[i16:] - rolling_mean(r1_all, w, min_p=max(20, w // 2))[i16:] * pd.Series(mkt_r1).rolling(w, min_periods=max(20, w // 2)).mean().to_numpy(np.float32)[i16:, None]
        varm = pd.Series(mkt_r1).rolling(w, min_periods=max(20, w // 2)).var(ddof=1).to_numpy(np.float32)[i16:, None]
        beta_w = np.where(ht_e & (varm > 1e-8), np.clip(cov / np.maximum(varm, 1e-8), -2.0, 4.0), np.nan).astype(np.float32)
        _emit(f"raw_beta_mkt_{w}d", beta_w, "Vol_Tech")
        if w == 60:
            varm20 = pd.Series(mkt_r1).rolling(20, min_periods=10).var(ddof=1).to_numpy(np.float32)[i16:, None]
            iv20 = np.sqrt(np.maximum(v20 ** 2 - (beta_w ** 2) * varm20, 0.0))
            _emit("raw_idio_vol_20d", np.where(ht_e & np.isfinite(beta_w), iv20, np.nan), "Vol_Tech")
            del varm20, iv20
        del cov, varm, beta_w
    del rm_prod, mkt_r1, mkt_2d, r1_all, v20
    gc.collect()

    # ZT counts (strict limit-up definition)
    need_zt = (keep_set is None) or any(k.startswith("raw_zt_cnt_") for k in keep_set)
    if need_zt:
        tickers, bt, dates_all = ctx["tickers"], ctx["bt"], ctx["dates_all"]
        ck, r1 = ctx["col_keep"], ctx["t_end"]
        is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
        is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
        i20 = int(np.searchsorted(dates_all, "2020-08-24"))
        ist = int(np.searchsorted(dates_all, "2026-07-06"))
        mm_cl = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
        mm_qf = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
        mm_st = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
        is_zt_all = np.zeros((T_all, N), dtype=np.float32)
        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            cols = ck[c0:c1]
            sub_lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
            sub_lim[:, is_kcb[c0:c1]] = 0.20
            if i20 < T_all:
                sub_lim[i20:, is_cyb[c0:c1]] = 0.20
            sub_lim[:, bt[c0:c1] == 2] = 0.30
            sub_st = np.array(mm_st[:r1, cols], dtype=bool)
            if ist > 0:
                end_st = min(ist, T_all)
                sub_lim[:end_st] = np.where((bt[None, c0:c1] == 0) & sub_st[:end_st], 0.05, sub_lim[:end_st])
            sub_prev = lag_mat(ac_ff[:, c0:c1], 1)
            sub_qf = np.array(mm_qf[:r1, cols], dtype=np.float32)
            sub_cl = np.array(mm_cl[:r1, cols], dtype=np.float32)
            zt_px = np.round(sub_prev * sub_qf * (1.0 + sub_lim), 2)
            is_zt_all[:, c0:c1] = (ht_all[:, c0:c1] & np.isfinite(zt_px) & (sub_cl >= zt_px - 0.01)).astype(np.float32)
        del mm_cl, mm_qf, mm_st
        for w in (20, 60, 250):
            _emit(f"raw_zt_cnt_{w}d", np.where(ht_e, rolling_sum(is_zt_all, w, min_p=1)[i16:], np.nan), "Vol_Tech")
        del is_zt_all
    del ac_ff, ht_all
    gc.collect()

    # 4. Valuations (W2B_RAW, streamed 1 column at a time for ultra-low RSS)
    need_val = (keep_set is None) or any(k.startswith(("raw_pe", "raw_ep", "raw_pb", "raw_bp", "raw_ps", "raw_sp", "raw_pcf", "raw_cfp")) for k in keep_set)
    if need_val:
        with np.errstate(divide="ignore", invalid="ignore"):
            pe = load_raw_slice(ctx, "peTTM_pit", eval_only=True)
            pe_pos = np.where(ht_e & np.isfinite(pe) & (pe > 0) & (pe < 1000.0), pe, np.nan).astype(np.float32)
            ep_all = np.where(ht_e & np.isfinite(pe) & (np.abs(pe) > 0.5), np.clip(1.0 / pe, -0.5, 0.5), np.nan).astype(np.float32)
            del pe
            _emit("raw_pe_pit", pe_pos, "Valuation")
            _emit("raw_ep_pit", ep_all, "Valuation")
            del ep_all
            _emit("raw_pe_pct720", np.where(ht_e, rolling_rank_pct(pe_pos, 720, min_p=80), np.nan), "Valuation")
            _emit("raw_pe_rel_sw2", cs_rel_sw2_diff(sel_rows(pe_pos, out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Valuation", already_sliced=True)
            del pe_pos; gc.collect()

            pb = load_raw_slice(ctx, "pbMRQ", eval_only=True)
            pb_pos = np.where(ht_e & np.isfinite(pb) & (pb > 0) & (pb < 200.0), pb, np.nan).astype(np.float32)
            bp_all = np.where(ht_e & np.isfinite(pb) & (np.abs(pb) > 0.05), np.clip(1.0 / pb, -1.0, 3.0), np.nan).astype(np.float32)
            del pb
            _emit("raw_pb_mrq", pb_pos, "Valuation")
            _emit("raw_bp_mrq", bp_all, "Valuation")
            del bp_all
            _emit("raw_pb_pct720", np.where(ht_e, rolling_rank_pct(pb_pos, 720, min_p=80), np.nan), "Valuation")
            _emit("raw_pb_rel_sw2", cs_rel_sw2_diff(sel_rows(pb_pos, out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Valuation", already_sliced=True)
            del pb_pos; gc.collect()

            ps = load_raw_slice(ctx, "psTTM", eval_only=True)
            ps_pos = np.where(ht_e & np.isfinite(ps) & (ps > 0) & (ps < 300.0), ps, np.nan).astype(np.float32)
            sp_all = np.where(ht_e & np.isfinite(ps) & (ps > 0.02), np.clip(1.0 / ps, 0.0, 5.0), np.nan).astype(np.float32)
            del ps
            _emit("raw_ps_ttm", ps_pos, "Valuation")
            _emit("raw_sp_ttm", sp_all, "Valuation")
            del sp_all
            _emit("raw_ps_pct720", np.where(ht_e, rolling_rank_pct(ps_pos, 720, min_p=80), np.nan), "Valuation")
            _emit("raw_ps_rel_sw2", cs_rel_sw2_diff(sel_rows(ps_pos, out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Valuation", already_sliced=True)
            del ps_pos; gc.collect()

            pcf = load_raw_slice(ctx, "pcfNcfTTM", eval_only=True)
            pcf_pos = np.where(ht_e & np.isfinite(pcf) & (pcf > 0) & (pcf < 500.0), pcf, np.nan).astype(np.float32)
            cfp_all = np.where(ht_e & np.isfinite(pcf) & (np.abs(pcf) > 0.5), np.clip(1.0 / pcf, -0.5, 0.5), np.nan).astype(np.float32)
            del pcf
            _emit("raw_pcf_ttm", pcf_pos, "Valuation")
            _emit("raw_cfp_ttm", cfp_all, "Valuation")
            del pcf_pos, cfp_all; gc.collect()

    man_p = out_dir / "_manifest_bank_a1.json"
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("bank_a1_pv_val")
    print(f"[Bank A1 DONE] {len(manifest)} features in {time.time()-t0:.1f}s (mode={args.mode}, cutoff={cutoff or 'full'})", flush=True)


if __name__ == "__main__":
    main()

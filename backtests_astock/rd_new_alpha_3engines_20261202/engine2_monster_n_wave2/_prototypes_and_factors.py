#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_prototypes_and_factors.py — Stage 1 & Stage 2 for Engine 2:
Builds the strict PIT 10Y Mother Pool across Prototypes 2A, 2B, 2C_ZT, 2C_LV,
attaches 35+ strictly causal PIT factors (known <= T+1 09:25:00),
simulates all exit trees & entry mechanics (Open / BreakK / Daban),
and runs STRICT IS-ONLY (2021-2023) factor atlas scan.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _pit_loader import CACHE_DIR, load_10y_pit_matrix, load_aux_for_codes
from _exits import EXIT_NAMES, build_sell_helpers, simulate_exits_batch

POOL_PARQ = CACHE_DIR / "mother_pool_10y.parquet"


def _max_consec_true(arr: np.ndarray) -> int:
    best, cur = 0, 0
    for x in arr:
        if x:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _extract_common_row(
    d: dict[str, Any],
    proto: str,
    ti: int,
    j: int,
    w: int,
    t_peak: int,
    t_start: int,
    sw2_zt_cnt: np.ndarray,
    sw2_ret1: np.ndarray,
    t1_mkt_gap_med: float,
) -> dict[str, Any]:
    dates = d["dates"]
    t1 = ti + 1
    ds = str(dates[ti])
    b_ds = str(dates[t1])
    c6 = str(d["codes"][j])
    tk = str(d["tickers"][j])

    ao, ah, al, ac = d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    cr, oraw, hraw, lraw = d["close_raw"], d["open_raw"], d["high_raw"], d["low_raw"]
    vol, amt, turn = d["vol"], d["amt"], d["turn_pct"]
    zt_px, dt_px, ref_pc, qfq = d["zt_px"], d["dt_px"], d["ref_prev_c"], d["qfq"]
    ht, is_zt, is_dt, is_ldt = d["has_trade"], d["is_zt"], d["is_dt"], d["is_locked_dt"]

    # Washout slice:
    # For ReboundZT (2A, 2C_ZT): washout is [t_peak+1 .. ti-1] (len w), rebound is ti
    # For LowVolRestart (2B, 2C_LV): washout is [t_peak+1 .. ti] (len w), signal end is ti
    is_rebound_zt = proto in ("P2A_10cm_N_Rebound", "P2C_20cm_ZT_Rebound")
    wo_end = ti if is_rebound_zt else (ti + 1)
    wo_slice = slice(t_peak + 1, wo_end)

    wo_c = ac[wo_slice, j]
    wo_l = al[wo_slice, j]
    wo_o = ao[wo_slice, j]
    wo_r1 = d["ret1"][wo_slice, j]
    wo_dt = is_dt[wo_slice, j]
    wo_vol = vol[wo_slice, j]
    wo_yin = (cr[wo_slice, j] <= oraw[wo_slice, j]) | (wo_r1 < 0)

    peak_c = float(ac[t_peak, j])
    peak_h = float(ah[t_peak, j])
    start_l = float(al[t_start, j])
    mid_axis = 0.5 * (start_l + peak_h)
    pre_start_c = float(ac[t_start - 1, j]) if t_start > 0 and np.isfinite(ac[t_start - 1, j]) else start_l
    streak_gain = (peak_c / pre_start_c - 1.0) if pre_start_c > 0 else np.nan

    streak_vols = vol[t_start : t_peak + 1, j]
    peak_vol_streak = float(np.nanmax(streak_vols)) if len(streak_vols) else float(vol[t_peak, j])
    brk_end = min(ti + 1, t_peak + 2) if is_rebound_zt else (t_peak + 2)
    brk_vols = vol[t_start:brk_end, j]
    peak_vol_brk = float(np.nanmax(brk_vols)) if len(brk_vols) else peak_vol_streak

    wo_max_dd = (float(np.nanmin(wo_l)) / peak_h - 1.0) if (peak_h > 0 and len(wo_l)) else np.nan
    wo_close_dd = (float(np.nanmin(wo_c)) / peak_c - 1.0) if (peak_c > 0 and len(wo_c)) else np.nan

    gap_t1 = float(ao[t1, j] / ac[ti, j] - 1.0)
    hr10_t = float(d["hr10_pit"][ti, j]) if np.isfinite(d["hr10_pit"][ti, j]) else np.nan
    hr30_t = float(d["hr30_pit"][ti, j]) if np.isfinite(d["hr30_pit"][ti, j]) else np.nan
    hr_min_t = float(np.nanmin([hr10_t, hr30_t])) if (np.isfinite(hr10_t) or np.isfinite(hr30_t)) else np.nan
    hr10_t1o = ((1.0 + hr10_t) / (1.0 + gap_t1) - 1.0) if np.isfinite(hr10_t) else np.nan

    # Causal veto <= buy_date 09:25:00
    ds_m90 = (pd.Timestamp(b_ds) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    ds_m10 = (pd.Timestamp(b_ds) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    has_tox, has_reg = 0, 0
    if b_ds >= "2020-09-12":
        if c6 in d["tox_dt_by_code"]:
            arr = d["tox_dt_by_code"][c6]
            has_tox = int(np.searchsorted(arr, b_ds + " 09:25:00", side="right") > np.searchsorted(arr, ds_m90, side="left"))
        if c6 in d["reg_dt_by_code"]:
            arr = d["reg_dt_by_code"][c6]
            has_reg = int(np.searchsorted(arr, b_ds + " 09:25:00", side="right") > np.searchsorted(arr, ds_m10, side="left"))

    # KPL theme persistence: find stock's plates on t_peak, check how many ZT in those plates on day T!
    ko_peak = d["kpl_by_date"].get(str(dates[t_peak]))
    ko_t = d["kpl_by_date"].get(ds)
    kpl_peak_in, kpl_peak_rk, kpl_peak_cnt = 0, 99, 0
    kpl_peak_active_T = 0
    if ko_peak and c6 in ko_peak["code_plates"]:
        kpl_peak_in = 1
        plist = ko_peak["code_plates"][c6]
        kpl_peak_rk = min(p[1] for p in plist)
        kpl_peak_cnt = max(p[2] for p in plist)
        if ko_t:
            for pname, _, _ in plist:
                if pname in ko_t["plates"]:
                    kpl_peak_active_T = max(kpl_peak_active_T, ko_t["plates"][pname][1])
    kpl_t_in, kpl_t_rk, kpl_t_cnt = 0, 99, 0
    if ko_t and c6 in ko_t["code_plates"]:
        kpl_t_in = 1
        plist_t = ko_t["code_plates"][c6]
        kpl_t_rk = min(p[1] for p in plist_t)
        kpl_t_cnt = max(p[2] for p in plist_t)

    # Intraday entry prices on t1 (strictly zero-lookahead, including ALL 炸板!)
    op_raw_t1 = float(oraw[t1, j])
    hi_raw_t1 = float(hraw[t1, j])
    zt_raw_t1 = float(zt_px[t1, j])
    rpc_t1 = float(ref_pc[t1, j])
    qfq_t1 = float(qfq[t1, j])

    trig5_raw = max(op_raw_t1, rpc_t1 * 1.05)
    hit_b5 = int(np.isfinite(trig5_raw) and (trig5_raw <= zt_raw_t1 + 1e-4) and (hi_raw_t1 >= trig5_raw - 1e-4))
    pin_b5 = (trig5_raw / qfq_t1) if (hit_b5 and qfq_t1 > 0) else np.nan

    trig3_raw = max(op_raw_t1, rpc_t1 * 1.03)
    hit_b3 = int(np.isfinite(trig3_raw) and (trig3_raw <= zt_raw_t1 + 1e-4) and (hi_raw_t1 >= trig3_raw - 1e-4))
    pin_b3 = (trig3_raw / qfq_t1) if (hit_b3 and qfq_t1 > 0) else np.nan

    trig8_raw = max(op_raw_t1, rpc_t1 * 1.08)
    hit_b8 = int(np.isfinite(trig8_raw) and (trig8_raw <= zt_raw_t1 + 1e-4) and (hi_raw_t1 >= trig8_raw - 1e-4))
    pin_b8 = (trig8_raw / qfq_t1) if (hit_b8 and qfq_t1 > 0) else np.nan

    hit_dab = int(bool(d["touched_zt"][t1, j]))
    pin_dab = (zt_raw_t1 / qfq_t1) if (hit_dab and qfq_t1 > 0) else np.nan

    ma5_t = float(d["ma5"][ti, j])
    ma10_t = float(d["ma10"][ti, j])
    ma20_t = float(d["ma20"][ti, j])
    ac_t = float(ac[ti, j])
    vol_t = float(vol[ti, j])
    vol_prev = float(vol[ti - 1, j]) if ti > 0 else np.nan

    return {
        "proto": proto,
        "ti": int(ti),
        "t1": int(t1),
        "j": int(j),
        "t_peak": int(t_peak),
        "date": ds,
        "buy_date": b_ds,
        "peak_date": str(dates[t_peak]),
        "code": c6,
        "ticker": tk,
        "is_20cm": int(d["is_20_mat"][ti, j]),
        "is_complete_t2": int(ti + 2 < d["T"]),
        # Geometry & Streak
        "prior_streak": int(d["zt_streak"][t_peak, j]),
        "prior_turn_boards": int(d["turn_zt_streak"][t_peak, j]),
        "prior_ow_boards": int(d["zt_streak"][t_peak, j] - d["turn_zt_streak"][t_peak, j]),
        "streak_gain_pct": float(streak_gain),
        "washout_days": int(w),
        "washout_yin_cnt": int(np.sum(wo_yin)),
        "washout_all_yin": int(np.all(wo_yin)) if len(wo_yin) else 0,
        "washout_had_dt": int(np.any(wo_dt)) if len(wo_dt) else 0,
        "washout_max_dd": float(wo_max_dd),
        "washout_close_dd": float(wo_close_dd),
        "washout_vol_min_ratio": float(np.nanmin(wo_vol) / peak_vol_brk) if (peak_vol_brk > 0 and len(wo_vol)) else np.nan,
        "vol_vs_peak_streak": float(vol_t / peak_vol_streak) if peak_vol_streak > 0 else np.nan,
        "vol_vs_peak_brk": float(vol_t / peak_vol_brk) if peak_vol_brk > 0 else np.nan,
        "vol_rebound_ratio": float(vol_t / vol_prev) if (vol_prev > 0) else np.nan,
        "rebound_vs_peak": float(ac_t / peak_c - 1.0) if peak_c > 0 else np.nan,
        "dist_ma5_t": float(ac_t / ma5_t - 1.0) if ma5_t > 0 else np.nan,
        "dist_ma10_t": float(ac_t / ma10_t - 1.0) if ma10_t > 0 else np.nan,
        "dist_ma20_t": float(ac_t / ma20_t - 1.0) if ma20_t > 0 else np.nan,
        "dist_mid_axis_t": float(ac_t / mid_axis - 1.0) if mid_axis > 0 else np.nan,
        "dist_ma5_t1o": float(ao[t1, j] / ma5_t - 1.0) if ma5_t > 0 else np.nan,
        "dist_ma10_t1o": float(ao[t1, j] / ma10_t - 1.0) if ma10_t > 0 else np.nan,
        "pos20_t": float(d["pos20"][ti, j]),
        "pos60_t": float(d["pos60"][ti, j]),
        "r20_pre_start": float(d["r20"][t_start - 1, j]) if t_start > 0 else np.nan,
        "ret1_t": float(d["ret1"][ti, j]),
        "body_ret_t": float(cr[ti, j] / oraw[ti, j] - 1.0) if oraw[ti, j] > 0 else np.nan,
        "clv_t": float(d["clv"][ti, j]),
        "upper_shadow_t": float(d["upper_shadow"][ti, j]),
        "lower_shadow_t": float(d["lower_shadow"][ti, j]),
        "gap_t1": gap_t1,
        # Severe anomaly & veto
        "hr10_pit_t": hr10_t,
        "hr30_pit_t": hr30_t,
        "hr_min_pit_t": hr_min_t,
        "hr10_pit_t1o": hr10_t1o,
        "has_tox_90d": has_tox,
        "has_reg_10d": has_reg,
        "has_veto_t1": int(has_tox or has_reg),
        # Liquidity & Size
        "float_mv_yi": float(d["float_mv"][ti, j]) if np.isfinite(d["float_mv"][ti, j]) else np.nan,
        "turn_t": float(turn[ti, j]) if np.isfinite(turn[ti, j]) else np.nan,
        "amt_t_yi": float(amt[ti, j]) / 1e8,
        "close_raw_t": float(cr[ti, j]),
        # Theme & Regime
        "kpl_peak_in": kpl_peak_in,
        "kpl_peak_rk": kpl_peak_rk,
        "kpl_peak_cnt": kpl_peak_cnt,
        "kpl_peak_active_T": kpl_peak_active_T,
        "kpl_t_in": kpl_t_in,
        "kpl_t_rk": kpl_t_rk,
        "kpl_t_cnt": kpl_t_cnt,
        "sw2_t_zt_cnt": int(sw2_zt_cnt[j]),
        "sw2_t_ret1": float(sw2_ret1[j]),
        "mkt_zt10_t": int(d["mkt_zt10"][ti]),
        "mkt_zt20_t": int(d["mkt_zt20"][ti]),
        "mkt_dt_tot_t": int(d["mkt_dt_tot"][ti]),
        "mkt_max_streak_t": int(d["mkt_max_streak"][ti]),
        "mkt_ew_ret_t": float(d["mkt_ew_ret"][ti]),
        "mkt_zhaban_rate_t": float(d["mkt_zhaban_rate"][ti]),
        "csi300_r5_t": float(d["csi300_r5"][ti]) if np.isfinite(d["csi300_r5"][ti]) else np.nan,
        "is_monday_t1": int(pd.Timestamp(b_ds).dayofweek == 0),
        "t1_mkt_gap_med": t1_mkt_gap_med,
        # Entry px & intraday triggers
        "p_in_open": float(ao[t1, j]),
        "t1_hit_break3": hit_b3,
        "p_in_break3": float(pin_b3),
        "t1_hit_break5": hit_b5,
        "p_in_break5": float(pin_b5),
        "t1_hit_break8": hit_b8,
        "p_in_break8": float(pin_b8),
        "t1_hit_daban": hit_dab,
        "p_in_daban": float(pin_dab),
        "t1_is_zt": int(bool(ht[t1, j] and is_zt[t1, j])),
        "t1_is_zhaban": int(bool(d["touched_zt"][t1, j] and (not is_zt[t1, j]))),
    }


def build_mother_pool(d: dict[str, Any], use_cache: bool = True) -> pd.DataFrame:
    if use_cache and POOL_PARQ.exists():
        t0 = time.time()
        df = pd.read_parquet(POOL_PARQ)
        print(f"[Pool Cache Hit] Loaded {POOL_PARQ.name} ({len(df)} rows) in {time.time()-t0:.2f}s.")
        return df

    t0 = time.time()
    dates = d["dates"]
    T, N = d["T"], d["N"]
    ht, is_st, dl = d["has_trade"], d["is_st"], d["days_listed"]
    cr, oraw, ao, ac = d["close_raw"], d["open_raw"], d["adj_open"], d["adj_close"]
    vol, amt = d["vol"], d["amt"]
    zt_px, dt_px = d["zt_px"], d["dt_px"]
    is_zt, is_ow_zt, is_ldt = d["is_zt"], d["is_one_word_zt"], d["is_locked_dt"]
    zt_st, st_start = d["zt_streak"], d["streak_start"]
    board_id, is_20_mat = d["board_id"], d["is_20_mat"]
    ma10, al, ah = d["ma10"], d["adj_low"], d["adj_high"]
    sw2, unk2, r1 = d["sw2"], int(d["unk2"]), d["ret1"]

    rows: list[dict[str, Any]] = []
    start_ti = int(np.searchsorted(dates, "2016-01-01"))
    end_ti = T - 1  # need t1 = ti + 1 < T

    for ti in range(start_ti, end_ti):
        t1 = ti + 1
        # Base PIT filters
        base_t = (
            ht[ti] & (~is_st[ti]) & (dl[ti] >= 20) & (cr[ti] >= 2.0) & (amt[ti] >= 5e7)
            & ht[t1] & (~is_st[t1]) & (~is_ow_zt[t1])
            & np.isfinite(ao[t1]) & (ao[t1] > 0)
            & np.isfinite(zt_px[t1]) & (oraw[t1] < zt_px[t1] - 0.005)
            & np.isfinite(dt_px[t1]) & (oraw[t1] > dt_px[t1] + 0.005)
        )
        if not base_t.any():
            continue

        # Precompute SW2 cross-sectional ZT count & avg ret1 on day ti
        g_sw = sw2[ti]
        vb = ht[ti] & (~is_st[ti]) & (dl[ti] >= 6)
        sw2_zt_cnt = np.zeros(N, dtype=np.int16)
        sw2_ret1 = np.full(N, np.nan, dtype=np.float32)
        ok_sw = vb & (g_sw >= 0) & (g_sw != unk2)
        if ok_sw.any():
            for gid in np.unique(g_sw[ok_sw]):
                mg = ok_sw & (g_sw == gid)
                sw2_zt_cnt[mg] = int(np.sum(is_zt[ti] & mg))
                sw2_ret1[mg] = float(np.nanmean(r1[ti, mg]))

        # Market-wide T+1 09:25 open gap median
        with np.errstate(divide="ignore", invalid="ignore"):
            mkt_gaps = ao[t1] / ac[ti] - 1.0
        mg_ok = ht[t1] & (~is_st[t1]) & np.isfinite(mkt_gaps)
        t1_mkt_gap_med = float(np.nanmedian(mkt_gaps[mg_ok])) if mg_ok.any() else 0.0

        # ---- 1) Rebound ZT prototypes: 2A (10cm Mainboard, s>=2, w in 1..3) and 2C_ZT (20cm, s>=1, w in 1..4) ----
        cand_zt = np.flatnonzero(base_t & is_zt[ti] & (~is_ow_zt[ti]))
        for j in cand_zt:
            j = int(j)
            is20 = bool(is_20_mat[ti, j])
            is_mb = bool(board_id[j] == 1)
            if (not is_mb) and (not is20):
                continue
            max_w = 4 if is20 else 3
            min_s = 1 if is20 else 2
            for w in range(1, max_w + 1):
                t_peak = ti - w - 1
                if t_peak < 1:
                    break
                # Washout [t_peak+1 .. ti-1] must have no ZT and all traded
                wo_ht = ht[t_peak + 1 : ti, j]
                wo_zt = is_zt[t_peak + 1 : ti, j]
                if (not np.all(wo_ht)) or np.any(wo_zt):
                    continue
                if zt_st[t_peak, j] < min_s:
                    continue
                wo_ldt = is_ldt[t_peak + 1 : ti, j]
                if np.all(wo_ldt) or _max_consec_true(wo_ldt) >= 2:
                    continue
                # Must actually pull back below peak close at some point during washout
                if float(np.nanmin(ac[t_peak + 1 : ti, j])) >= float(ac[t_peak, j]) * 1.001:
                    continue
                t_start = int(st_start[t_peak, j])
                if t_start < 1:
                    continue
                proto = "P2C_20cm_ZT_Rebound" if is20 else "P2A_10cm_N_Rebound"
                rows.append(_extract_common_row(d, proto, ti, j, w, t_peak, t_start, sw2_zt_cnt, sw2_ret1, t1_mkt_gap_med))
                break

        # ---- 2) Low-Vol Pullback Restart prototypes: 2B (10cm Mainboard, s>=3, w in 2..5) and 2C_LV (20cm, s>=1, w in 2..4) ----
        cand_lv = np.flatnonzero(base_t & (~is_zt[ti]) & (~is_ldt[ti]))
        for j in cand_lv:
            j = int(j)
            is20 = bool(is_20_mat[ti, j])
            is_mb = bool(board_id[j] == 1)
            if (not is_mb) and (not is20):
                continue
            w_rng = (2, 3, 4) if is20 else (2, 3, 4, 5)
            min_s = 1 if is20 else 3
            for w in w_rng:
                t_peak = ti - w
                if t_peak < 1:
                    break
                wo_ht = ht[t_peak + 1 : ti + 1, j]
                wo_zt = is_zt[t_peak + 1 : ti + 1, j]
                if (not np.all(wo_ht)) or np.any(wo_zt):
                    continue
                if zt_st[t_peak, j] < min_s:
                    continue
                wo_ldt = is_ldt[t_peak + 1 : ti + 1, j]
                if _max_consec_true(wo_ldt) >= 2:
                    continue
                t_start = int(st_start[t_peak, j])
                if t_start < 1:
                    continue
                # Volume shrinkage < 55% of peak volume (streak + first break day)
                pk_vol = float(np.nanmax(vol[t_start : t_peak + 2, j]))
                if not (pk_vol > 0 and vol[ti, j] < 0.55 * pk_vol):
                    continue
                # Support intact: close >= min(mid_axis, MA10)
                mid_ax = 0.5 * (float(al[t_start, j]) + float(ah[t_peak, j]))
                m10 = float(ma10[ti, j]) if np.isfinite(ma10[ti, j]) else mid_ax
                sup = min(mid_ax, m10)
                if not (np.isfinite(ac[ti, j]) and ac[ti, j] >= sup):
                    continue
                proto = "P2C_20cm_LV_Restart" if is20 else "P2B_10cm_LV_Restart"
                rows.append(_extract_common_row(d, proto, ti, j, w, t_peak, t_start, sw2_zt_cnt, sw2_ret1, t1_mkt_gap_med))
                break

    df = pd.DataFrame(rows)
    print(f"[Pool Step 1] Raw candidates={len(df)} ({df['proto'].value_counts().to_dict()}) in {time.time()-t0:.1f}s. Attaching Aux PIT data...")

    # Attach Aux PIT data (Top10 Lockup -> real_free_mcap, ZT Micro Tape, LHB, Community Heat)
    cand_codes = set(df["code"].unique())
    aux = load_aux_for_codes(cand_codes)

    # Top10 lockup
    holders = aux["holders"]
    lock_arr = np.full(len(df), 38.0, dtype=np.float64)
    for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
        recs = holders.get(c6)
        if recs:
            best_rep, val = "", np.nan
            for pdt, rdt, lk in recs:
                if pdt <= ds and rdt >= best_rep:
                    best_rep, val = rdt, lk
            if np.isfinite(val):
                lock_arr[idx] = val
    df["lock_top10_pct"] = lock_arr
    df["real_free_mcap_yi"] = df["float_mv_yi"] * (1.0 - np.clip(lock_arr, 0.0, 95.0) / 100.0)
    df["log_real_fmv"] = np.log(np.maximum(df["real_free_mcap_yi"], 0.1))

    # ZT Micro Tape: on signal day T (if ZT) and on t_peak!
    zt_tape = aux["zt_tape"]
    t_seal_m = np.full(len(df), np.nan)
    t_obc = np.full(len(df), np.nan)
    t_seal_r = np.full(len(df), np.nan)
    pk_seal_m = np.full(len(df), np.nan)
    pk_obc = np.full(len(df), np.nan)
    pk_seal_r = np.full(len(df), np.nan)
    for idx, (ds, pds, c6, ti_i, tp_i, j_i) in enumerate(
        zip(df["date"], df["peak_date"], df["code"], df["ti"], df["t_peak"], df["j"])
    ):
        rt = zt_tape.get((ds, c6))
        if rt is not None:
            t_seal_m[idx] = rt[0]
            t_obc[idx] = float(rt[2])
            a_t = float(amt[ti_i, j_i])
            t_seal_r[idx] = rt[1] / a_t if a_t > 0 else np.nan
        rp = zt_tape.get((pds, c6))
        if rp is not None:
            pk_seal_m[idx] = rp[0]
            pk_obc[idx] = float(rp[2])
            a_p = float(amt[tp_i, j_i])
            pk_seal_r[idx] = rp[1] / a_p if a_p > 0 else np.nan
    df["t_first_seal_mins"] = t_seal_m
    df["t_open_board_cnt"] = t_obc
    df["t_seal_amt_ratio"] = t_seal_r
    df["peak_first_seal_mins"] = pk_seal_m
    df["peak_open_board_cnt"] = pk_obc
    df["peak_seal_amt_ratio"] = pk_seal_r

    # LHB stats on T and on t_peak
    lhb_stats = aux["lhb_stats"]
    lhb_cols = [
        ("has_lhb", "lhb_t_has", 0.0),
        ("lh_buy_cnt", "lhb_t_lh_cnt", np.nan),
        ("lh_buy_pct", "lhb_t_lh_buy_pct", np.nan),
        ("inst_net_wan", "lhb_t_inst_net_wan", np.nan),
        ("youzi_net_wan", "lhb_t_youzi_net_wan", np.nan),
        ("daysurf_buy_wan", "lhb_t_daysurf_buy_wan", np.nan),
        ("quant_net_wan", "lhb_t_quant_net_wan", np.nan),
        ("lhb_tot_net_wan", "lhb_t_tot_net_wan", np.nan),
    ]
    arrs_t = {dst: np.full(len(df), fill, dtype=np.float64) for _, dst, fill in lhb_cols}
    pk_lh = np.full(len(df), np.nan)
    pk_inst = np.full(len(df), np.nan)
    pk_yz = np.full(len(df), np.nan)
    for idx, (ds, pds, c6) in enumerate(zip(df["date"], df["peak_date"], df["code"])):
        if ds >= "2021-01-04":
            st_t = lhb_stats.get((ds, c6))
            if st_t:
                for src, dst, _ in lhb_cols:
                    arrs_t[dst][idx] = st_t[src]
        if pds >= "2021-01-04":
            st_p = lhb_stats.get((pds, c6))
            if st_p:
                pk_lh[idx] = st_p["lh_buy_cnt"]
                pk_inst[idx] = st_p["inst_net_wan"]
                pk_yz[idx] = st_p["youzi_net_wan"]
    for _, dst, _ in lhb_cols:
        df[dst] = arrs_t[dst]
    df["lhb_peak_lh_cnt"] = pk_lh
    df["lhb_peak_inst_net_wan"] = pk_inst
    df["lhb_peak_youzi_net_wan"] = pk_yz

    # Community Heat (Xueqiu + Guba strictly <= T 15:00:00)
    xq_pre15, xq_full = aux["xq_pre15"], aux["xq_full"]
    gb_pre15, gb_full = aux["gb_pre15"], aux["gb_full"]
    xq_2d = np.full(len(df), np.nan)
    xq_rat = np.full(len(df), np.nan)
    gb_rat = np.full(len(df), np.nan)
    for idx, (ti_i, c6, ds) in enumerate(zip(df["ti"], df["code"], df["date"])):
        if ds < "2021-01-04":
            continue
        c_2d = xq_pre15.get((c6, ds), 0) + (xq_full.get((c6, str(dates[ti_i - 1])), 0) if ti_i > 0 else 0)
        ma20_xq = np.mean([xq_full.get((c6, str(dates[k])), 0) for k in range(max(0, ti_i - 20), ti_i)]) if ti_i > 0 else 0.0
        xq_2d[idx] = float(c_2d)
        xq_rat[idx] = float(c_2d) / max(2.0 * ma20_xq, 0.5)

        g_2d = gb_pre15.get((c6, ds), 0) + (gb_full.get((c6, str(dates[ti_i - 1])), 0) if ti_i > 0 else 0)
        ma20_gb = np.mean([gb_full.get((c6, str(dates[k])), 0) for k in range(max(0, ti_i - 20), ti_i)]) if ti_i > 0 else 0.0
        gb_rat[idx] = float(g_2d) / max(2.0 * ma20_gb, 1.0)
    df["xq_2d_cnt_t"] = xq_2d
    df["xq_heat_ratio_t"] = xq_rat
    df["gb_heat_ratio_t"] = gb_rat

    # Simulate exits for Open entry on ALL rows, plus Break5 / Break3 / Break8 / Daban where triggered
    print("[Pool Step 2] Simulating 7 exit trees across Open and intraday confirmation modes...")
    sh = build_sell_helpers(d)
    ex_open = simulate_exits_batch(sh, df["ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32), df["p_in_open"].to_numpy(np.float64))
    for k, v in ex_open.items():
        df[f"open_{k}"] = v

    for tag, hit_col, pin_col in (
        ("b3", "t1_hit_break3", "p_in_break3"),
        ("b5", "t1_hit_break5", "p_in_break5"),
        ("b8", "t1_hit_break8", "p_in_break8"),
        ("dab", "t1_hit_daban", "p_in_daban"),
    ):
        m_hit = df[hit_col].to_numpy() == 1
        sub_ex = simulate_exits_batch(
            sh,
            df.loc[m_hit, "ti"].to_numpy(np.int32),
            df.loc[m_hit, "j"].to_numpy(np.int32),
            df.loc[m_hit, pin_col].to_numpy(np.float64),
        )
        for k, v in sub_ex.items():
            full_arr = np.full(len(df), -1 if k.endswith("_ex") else np.nan, dtype=v.dtype)
            full_arr[m_hit] = v
            df[f"{tag}_{k}"] = full_arr

    df.to_parquet(POOL_PARQ, index=False)
    print(f"[Pool Saved] {POOL_PARQ.name} shape={df.shape} in {time.time()-t0:.1f}s.")
    return df


if __name__ == "__main__":
    d = load_10y_pit_matrix(use_cache=True)
    df = build_mother_pool(d, use_cache=False)
    print(df.groupby("proto")[["code"]].count())

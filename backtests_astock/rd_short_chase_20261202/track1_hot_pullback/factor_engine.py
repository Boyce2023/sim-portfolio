#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
factor_engine.py
Broad candidate extraction + >=40 strictly PIT orthogonal factor computation for Track 1.
Zero future leakage: all T indicators <= T 15:00; T+1 indicators strictly <= T+1 09:25 (open_gap)
or intraday trigger confirmation (Route B with conservative high >= trig_px denominator).
"""
from __future__ import annotations

import bisect
import datetime
import time
from typing import Any

import numpy as np
import pandas as pd

from pit_loader import TECH_GROWTH_KW


def _lookup_last_le(dates_arr: np.ndarray, target_dt: str) -> int:
    idx = int(np.searchsorted(dates_arr, target_dt, side="right")) - 1
    return idx


def _has_notice_in_window(sorted_dts: np.ndarray, start_dt: str, end_dt: str) -> bool:
    if len(sorted_dts) == 0:
        return False
    idx_l = int(np.searchsorted(sorted_dts, start_dt, side="left"))
    idx_r = int(np.searchsorted(sorted_dts, end_dt, side="right"))
    return idx_r > idx_l


def extract_broad_candidates(data: dict[str, Any]) -> pd.DataFrame:
    """
    Extract broad superset of 1-day pullback -> T+1 re-acceleration candidates across 2021-01-01..2026-11-30.
    Superset is intentionally wide so we can compare all P1..P4, D1..D4, and Route A / Route B branches cleanly.
    """
    t0_clk = time.time()
    dates = data["dates"]
    tickers = data["tickers"]
    codes = data["codes"]
    board = data["board"]
    T, N = data["T"], data["N"]

    ht = data["has_trade"]
    is_st = data["is_st"]
    dl = data["days_listed"]
    close_raw = data["close_raw"]
    open_raw = data["open_raw"]
    high_raw = data["high_raw"]
    low_raw = data["low_raw"]
    amt = data["amt"]
    is_zt = data["is_zt"]
    is_dt = data["is_dt"]
    zt_px = data["zt_px"]
    is_ow_zt = data["is_one_word_zt"]
    ret1 = data["ret1"]
    open_gap = data["open_gap"]
    upsh = data["upper_shadow_ratio"]

    # Prior strength arrays shifted to T-1
    mg5_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), data["max_gain_5d"][:-1]])
    zt3_prev = np.vstack([np.zeros((1, N), dtype=np.float32), data["zt_cnt_3d"][:-1]])
    mr3_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), data["max_ret_3d"][:-1]])
    mr5_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), data["max_ret_5d"][:-1]])
    r20_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), data["r20"][:-1]])
    r5_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), data["r5"][:-1]])

    # Broad superset mask on T (with buy day t1 = t0 + 1 in [2021-01-04, 2026-11-30])
    i_t1_start = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i_t1_end = int(np.searchsorted(dates, "2026-11-30", side="right")) - 1

    rows_t1 = []
    rows_j = []
    print(f"[Factors 1/3] Scanning broad candidate superset (buy_date {dates[i_t1_start]} .. {dates[i_t1_end]})...")

    for t1 in range(i_t1_start, i_t1_end + 1):
        t0 = t1 - 1
        if t0 < 20:
            continue
        # Basic tradability & universe filters on T and T+1
        m_univ = (
            ht[t0] & ht[t1]
            & (~is_st[t0]) & (~is_st[t1])
            & (close_raw[t0] >= 2.0)
            & (dl[t0] >= 20)
            & (amt[t0] >= 5e7)
            & np.isfinite(zt_px[t1])
            & (open_raw[t1] < zt_px[t1] - 0.005)  # exclude unbuyable ZT open / one-word ZT
            & (~is_ow_zt[t1])
        )
        # Prior strength superset up to T-1
        thr_3d = np.where(board == 2, 0.115, 0.075)
        thr_5d = np.where(board == 2, 0.10, 0.07)
        m_prior = (
            (mg5_prev[t0] >= 0.12)
            | (zt3_prev[t0] >= 1)
            | (mr3_prev[t0] >= thr_3d)
            | ((r20_prev[t0] >= 0.15) & (mr5_prev[t0] >= thr_5d))
        )
        # T day pullback / divergence superset
        m_pull = (
            (~is_zt[t0]) & (~is_dt[t0])
            & (ret1[t0] <= 0.03)
            & ((ret1[t0] < 0.0) | (close_raw[t0] < open_raw[t0]) | (upsh[t0] >= 0.25))
        )
        m_all = m_univ & m_prior & m_pull
        js = np.where(m_all)[0]
        if len(js):
            rows_t1.append(np.full(len(js), t1, dtype=np.int32))
            rows_j.append(js.astype(np.int32))

    t1_arr = np.concatenate(rows_t1)
    j_arr = np.concatenate(rows_j)
    t0_arr = t1_arr - 1
    n_cand = len(t1_arr)
    print(f"[Factors 2/3] Extracted {n_cand:,} broad candidate events. Computing 40+ PIT factors...")

    # Helper arrays
    adj_open = data["adj_open"]
    adj_high = data["adj_high"]
    adj_low = data["adj_low"]
    adj_close = data["adj_close"]
    qfq = data["qfq"]
    ma5 = data["ma5"]
    ma10 = data["ma10"]
    ma20 = data["ma20"]
    ma60 = data["ma60"]
    sw2_names = data["sw2_names"]

    # Base vectorized extraction
    df = pd.DataFrame({
        "t0_idx": t0_arr,
        "t1_idx": t1_arr,
        "j_idx": j_arr,
        "t0_date": dates[t0_arr],
        "buy_date": dates[t1_arr],
        "ticker": tickers[j_arr],
        "code": codes[j_arr],
        "board": board[j_arr],  # 1=10cm, 2=20cm
        # Prices in adj scale for exit sim, and raw prices for trigger checks
        "adj_open_t1": adj_open[t1_arr, j_arr],
        "adj_high_t1": adj_high[t1_arr, j_arr],
        "adj_low_t1": adj_low[t1_arr, j_arr],
        "adj_close_t1": adj_close[t1_arr, j_arr],
        "open_raw_t1": open_raw[t1_arr, j_arr],
        "high_raw_t1": high_raw[t1_arr, j_arr],
        "zt_px_t1": zt_px[t1_arr, j_arr],
        "ref_prev_c_t1": data["ref_prev_c"][t1_arr, j_arr],
        "qfq_t1": qfq[t1_arr, j_arr],
        "adj_open_t0": adj_open[t0_arr, j_arr],
        "adj_high_t0": adj_high[t0_arr, j_arr],
        "adj_low_t0": adj_low[t0_arr, j_arr],
        "adj_close_t0": adj_close[t0_arr, j_arr],
        "adj_high_tm1": adj_high[t0_arr - 1, j_arr],
        "is_zt_t1": is_zt[t1_arr, j_arr],
        # Prior strength flags
        "f_mg5_prev": mg5_prev[t0_arr, j_arr],
        "f_r5_prev": r5_prev[t0_arr, j_arr],
        "f_r20_prev": r20_prev[t0_arr, j_arr],
        "f_zt3d_prev": zt3_prev[t0_arr, j_arr],
        "f_mr3d_prev": mr3_prev[t0_arr, j_arr],
        "f_mr5d_prev": mr5_prev[t0_arr, j_arr],
        "f_zt60d_prev": data["zt_cnt_60d"][t0_arr - 1, j_arr],
        "ma_bull_prev": (
            (adj_close[t0_arr - 1, j_arr] > ma20[t0_arr - 1, j_arr])
            & (ma20[t0_arr - 1, j_arr] > ma60[t0_arr - 1, j_arr])
        ).astype(np.int8),
        # T-day pullback microstructure
        "f_ret_t": ret1[t0_arr, j_arr],
        "f_body_pct_t": data["body_pct"][t0_arr, j_arr],
        "f_vol_prev_ratio": data["vol_prev_ratio"][t0_arr, j_arr],
        "f_vol_ma20_ratio": data["vol_ma20_ratio"][t0_arr, j_arr],
        "f_upper_shadow_t": upsh[t0_arr, j_arr],
        "f_lower_shadow_t": data["lower_shadow_ratio"][t0_arr, j_arr],
        "f_clv_t": data["clv"][t0_arr, j_arr],
        "f_bias_ma5_t": adj_close[t0_arr, j_arr] / np.maximum(ma5[t0_arr, j_arr], 1e-6) - 1.0,
        "f_bias_ma10_t": adj_close[t0_arr, j_arr] / np.maximum(ma10[t0_arr, j_arr], 1e-6) - 1.0,
        "f_bias_ma20_t": adj_close[t0_arr, j_arr] / np.maximum(ma20[t0_arr, j_arr], 1e-6) - 1.0,
        "f_low_vs_ma5_t": adj_low[t0_arr, j_arr] / np.maximum(ma5[t0_arr, j_arr], 1e-6) - 1.0,
        "f_ma_bull_t": (
            (adj_close[t0_arr, j_arr] > ma20[t0_arr, j_arr])
            & (ma20[t0_arr, j_arr] > ma60[t0_arr, j_arr])
        ).astype(np.int8),
        "f_pos20_t": data["pos20"][t0_arr, j_arr],
        "f_pos60_t": data["pos60"][t0_arr, j_arr],
        "f_pos180_t": data["pos180"][t0_arr, j_arr],
        # Chips & liquidity on T
        "f_float_mv_yi": data["float_mv"][t0_arr, j_arr],
        "f_turn_t": data["turn"][t0_arr, j_arr],
        "f_turn_contract": data["turn_contract"][t0_arr, j_arr],
        "f_amt_t_yi": amt[t0_arr, j_arr] / 1e8,
        # Market heat on T
        "f_mkt_amt_ratio20": data["mkt_amt_ratio20"][t0_arr],
        "f_mkt_zt10": data["mkt_zt10"][t0_arr],
        "f_mkt_zt20": data["mkt_zt20"][t0_arr],
        "f_mkt_zt_tot": data["mkt_zt_tot"][t0_arr],
        "f_mkt_dt_cnt": data["mkt_dt_tot"][t0_arr],
        "f_mkt_nuke_cnt": data["mkt_nuke_cnt"][t0_arr],
        "f_mkt_zt_prev_prem": data["mkt_zt_prev_prem"][t0_arr],
        "f_mkt_zt_fail_rate": data["mkt_zt_fail_rate"][t0_arr],
        "f_mkt_up_ratio": data["mkt_up_ratio"][t0_arr],
        "f_idx_csi300_r5": data["idx_csi300_r5"][t0_arr],
        "f_idx_csi1000_r5": data["idx_csi1000_r5"][t0_arr],
        "f_idx_chinext_r5": data["idx_chinext_r5"][t0_arr],
        # SW2 sector factors on T
        "f_sw2_ret20_rank": data["sw2_ret20_rank"][t0_arr, j_arr],
        "f_sw2_ret5_rank": data["sw2_ret5_rank"][t0_arr, j_arr],
        "f_sw2_zt_cnt": data["sw2_zt_cnt"][t0_arr, j_arr],
        "f_sw2_in_r20_rank": data["sw2_in_r20_rank"][t0_arr, j_arr],
        # T+1 auction microstructure
        "f_open_gap_t1": open_gap[t1_arr, j_arr],
        "f_open_vs_t_high": adj_open[t1_arr, j_arr] / np.maximum(adj_high[t0_arr, j_arr], 1e-6) - 1.0,
        "f_open_vs_t_open": adj_open[t1_arr, j_arr] / np.maximum(adj_open[t0_arr, j_arr], 1e-6) - 1.0,
        "f_open_vs_prev_high": adj_open[t1_arr, j_arr] / np.maximum(adj_high[t0_arr - 1, j_arr], 1e-6) - 1.0,
    })

    # Derived traps from Buwen/astock2 notes
    df["f_dead_cat_trap"] = (
        (df["f_pos180_t"] >= 0.70)
        & (df["f_vol_ma20_ratio"] >= 2.2)
        & (df["f_upper_shadow_t"] >= 0.35)
        & (df["f_ret_t"] < 0.0)
    ).astype(np.int8)

    # Loop-computed PIT features (KPL, zt_tape, Top10 lockup, abn_headroom, margin, fund_hold, LHB, CNINFO tox/reg)
    kpl_by_date = data["kpl_by_date"]
    zt_tape_map = data["zt_tape_map"]
    holders_map = data["holders_map"]
    margin_by_code = data["margin_by_code"]
    fund_by_code = data["fund_by_code"]
    lhb_map = data["lhb_map"]
    tox_dates_by_code = data["tox_dates_by_code"]
    reg_dates_by_code = data["reg_dates_by_code"]
    sh_a_idx = data["sh_a_idx"]
    sz_a_idx = data["sz_a_idx"]
    sw2_arr = data["sw2"]

    kpl_zt_cnt = np.zeros(n_cand, dtype=np.int16)
    kpl_best_rk = np.full(n_cand, 99, dtype=np.int16)
    kpl_tech = np.zeros(n_cand, dtype=np.int8)
    prev_board_cnt = np.zeros(n_cand, dtype=np.int16)
    lock_top10 = np.full(n_cand, 38.0, dtype=np.float32)
    abn_headroom = np.ones(n_cand, dtype=np.float32)
    margin_chg_5d = np.zeros(n_cand, dtype=np.float32)
    inst_hold_pct = np.zeros(n_cand, dtype=np.float32)
    lhb_inst_net_3d = np.zeros(n_cand, dtype=np.float32)
    lhb_lhasa_max_3d = np.zeros(n_cand, dtype=np.int16)
    tox_reg_veto = np.zeros(n_cand, dtype=np.int8)

    # Precompute date subtraction offsets for 90d and 10d calendar windows
    dt_90_cache: dict[str, str] = {}
    dt_10_cache: dict[str, str] = {}
    for d_str in np.unique(dates[t1_arr]):
        dt_obj = datetime.date.fromisoformat(str(d_str))
        dt_90_cache[str(d_str)] = (dt_obj - datetime.timedelta(days=90)).isoformat()
        dt_10_cache[str(d_str)] = (dt_obj - datetime.timedelta(days=10)).isoformat()

    # Cache KPL code->plates lookup across [T-3..T]
    for i in range(n_cand):
        t0 = int(t0_arr[i])
        t1 = int(t1_arr[i])
        j = int(j_arr[i])
        c6 = str(codes[j])
        dt_t0 = str(dates[t0])
        dt_t1 = str(dates[t1])

        # 1) KPL plate membership on T or inherited from T-1..T-3 surge days
        plates_cand = set()
        k_t0 = kpl_by_date.get(dt_t0)
        if k_t0:
            for pn, rk, cnt in k_t0["code_plates"].get(c6, []):
                if pn != "其他":
                    plates_cand.add(pn)
        for lag in (1, 2, 3):
            if t0 - lag >= 0:
                k_lag = kpl_by_date.get(str(dates[t0 - lag]))
                if k_lag:
                    for pn, rk, cnt in k_lag["code_plates"].get(c6, []):
                        if pn != "其他":
                            plates_cand.add(pn)
        if k_t0 and plates_cand:
            best_rk_val = 99
            best_cnt_val = 0
            is_tech_v = 0
            for pn in plates_cand:
                info = k_t0["plates"].get(pn)
                if info:
                    rk_p, cnt_p, cset_p = info
                    # Exclude self if self happened to be listed
                    tm_cnt = cnt_p - (1 if c6 in cset_p else 0)
                    if tm_cnt > best_cnt_val:
                        best_cnt_val = tm_cnt
                    if rk_p < best_rk_val:
                        best_rk_val = rk_p
                    if any(kw in pn for kw in TECH_GROWTH_KW):
                        is_tech_v = 1
            kpl_zt_cnt[i] = best_cnt_val
            kpl_best_rk[i] = best_rk_val
            kpl_tech[i] = is_tech_v
        else:
            # Check SW2 name for tech/growth fallback
            sw_nm = str(sw2_names[int(sw2_arr[t0, j])]) if int(sw2_arr[t0, j]) < len(sw2_names) else ""
            if any(kw in sw_nm for kw in TECH_GROWTH_KW):
                kpl_tech[i] = 1

        # 2) Prior 3d consecutive board count from zt_micro_tape (fallback is_zt sum)
        max_bc = 0
        for lag in (1, 2, 3):
            if t0 - lag >= 0:
                tp = zt_tape_map.get((str(dates[t0 - lag]), c6))
                if tp:
                    max_bc = max(max_bc, tp[0])
                elif is_zt[t0 - lag, j]:
                    max_bc = max(max_bc, 1)
        prev_board_cnt[i] = max_bc

        # 3) PIT Top10 lockup <= dt_t0
        h_recs = holders_map.get(c6)
        if h_recs:
            best_h = None
            for nd, rd, lpct in h_recs:
                if nd <= dt_t0:
                    if best_h is None or (rd, nd) > (best_h[1], best_h[0]):
                        best_h = (nd, rd, lpct)
            if best_h is not None:
                lock_top10[i] = best_h[2]

        # 4) Severe abnormal volatility headroom (10d 100% / 30d 200%) at T
        idx_arr = sh_a_idx if c6.startswith("6") else sz_a_idx
        c_t0 = float(adj_close[t0, j])
        idx_t0 = float(idx_arr[t0])
        min_hr = 2.0
        if c_t0 > 0 and idx_t0 > 0:
            for k_w in range(1, min(11, t0 + 1)):
                cb = float(adj_close[t0 - k_w, j])
                ib = float(idx_arr[t0 - k_w])
                if cb > 0 and ib > 0:
                    dev = (c_t0 / cb - 1.0) - (idx_t0 / ib - 1.0)
                    hr10 = 1.00 - dev
                    if hr10 < min_hr:
                        min_hr = hr10
            for k_w in range(1, min(31, t0 + 1)):
                cb = float(adj_close[t0 - k_w, j])
                ib = float(idx_arr[t0 - k_w])
                if cb > 0 and ib > 0:
                    dev = (c_t0 / cb - 1.0) - (idx_t0 / ib - 1.0)
                    hr30 = 2.00 - dev
                    if hr30 < min_hr:
                        min_hr = hr30
        abn_headroom[i] = float(min_hr)

        # 5) PIT Margin 5d change
        m_tup = margin_by_code.get(c6)
        if m_tup is not None and df["f_float_mv_yi"].iat[i] > 0:
            m_dts, m_vals = m_tup
            idx_m = _lookup_last_le(m_dts, dt_t0)
            if idx_m >= 5:
                fmv_yuan = float(df["f_float_mv_yi"].iat[i]) * 1e8
                margin_chg_5d[i] = float((m_vals[idx_m] - m_vals[idx_m - 5]) / fmv_yuan)

        # 6) PIT Fund holding pct
        f_tup = fund_by_code.get(c6)
        if f_tup is not None:
            f_dts, f_pcts, _ = f_tup
            idx_f = _lookup_last_le(f_dts, dt_t0)
            if idx_f >= 0:
                inst_hold_pct[i] = float(f_pcts[idx_f])

        # 7) LHB 3d inst net & Lhasa max
        net_sum = 0.0
        lh_max = 0
        for lag in (0, 1, 2):
            if t0 - lag >= 0:
                lt = lhb_map.get((str(dates[t0 - lag]), c6))
                if lt:
                    net_sum += lt[0]
                    lh_max = max(lh_max, lt[1])
        lhb_inst_net_3d[i] = float(net_sum)
        lhb_lhasa_max_3d[i] = int(lh_max)

        # 8) PIT Tox90 / Reg10 veto <= buy_date (09:25)
        tx_arr = tox_dates_by_code.get(c6)
        rg_arr = reg_dates_by_code.get(c6)
        has_tox = _has_notice_in_window(tx_arr, dt_90_cache[dt_t1], dt_t1) if tx_arr is not None else False
        has_reg = _has_notice_in_window(rg_arr, dt_10_cache[dt_t1], dt_t1) if rg_arr is not None else False
        if has_tox or has_reg:
            tox_reg_veto[i] = 1

    df["f_kpl_zt_cnt_t"] = kpl_zt_cnt
    df["f_kpl_best_rank_t"] = kpl_best_rk
    df["f_kpl_is_top8"] = (kpl_best_rk <= 8).astype(np.int8)
    df["f_kpl_is_top3"] = (kpl_best_rk <= 3).astype(np.int8)
    df["f_kpl_tech_growth"] = kpl_tech
    df["f_double_hot_trap"] = ((df["f_sw2_ret20_rank"] >= 0.85) & (df["f_kpl_is_top8"] == 1)).astype(np.int8)
    df["f_prev_board_cnt"] = prev_board_cnt
    df["f_lock_top10"] = lock_top10
    df["f_real_free_mcap"] = df["f_float_mv_yi"] * np.maximum(0.05, 1.0 - lock_top10 / 100.0)
    df["f_abn_headroom"] = abn_headroom
    df["f_margin_chg_5d"] = margin_chg_5d
    df["f_inst_hold_pct"] = inst_hold_pct
    df["f_lhb_inst_net_3d"] = lhb_inst_net_3d
    df["f_lhb_lhasa_max_3d"] = lhb_lhasa_max_3d
    df["f_tox_reg_veto"] = tox_reg_veto

    print(f"[Factors 3/3] Enriched {n_cand:,} candidates with {len([c for c in df.columns if c.startswith('f_')])} PIT factors in {time.time()-t0_clk:.1f}s.")
    return df

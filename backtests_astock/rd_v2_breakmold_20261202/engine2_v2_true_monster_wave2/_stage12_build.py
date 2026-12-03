#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage12_build.py — Build 10Y PIT True Monster / Dragon Tiered Pool, 5 New Buy Points,
Wave-2 Swing Exits, and Rich Stage-3 Structural/LHB/Heat/Chip Features.
Zero yfinance (D12). Strictly causal PIT. Saves _cold_cache/v2_candidates_10y.parquet.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _wave2_exits import WAVE2_EXITS, build_sell_helpers, simulate_wave2_exit


def _has_notice_in_window(dt_arr: np.ndarray | None, win_start: str, cutoff_dt_hms: str) -> bool:
    if dt_arr is None or len(dt_arr) == 0:
        return False
    idx = bisect.bisect_right(dt_arr, cutoff_dt_hms)
    if idx <= 0:
        return False
    return str(dt_arr[idx - 1])[:10] >= win_start


def precompute_sw2_leader_matrix(hub: dict[str, Any]) -> np.ndarray:
    """For each (t, j), mark True if stock j is #1 leader in a Top-5 SW2 mainline on day t."""
    d = hub["d"]
    sw2p = hub["sw2_panel"]
    T, N = d["T"], d["N"]
    sw2 = d["sw2"]
    unk2 = int(d["unk2"])
    ac = d["adj_close_ff"]
    al = np.where(d["has_trade"], d["adj_low"], np.nan)
    lo15 = pd.DataFrame(al).rolling(15, min_periods=3).min().to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        g15 = np.where(lo15 > 0, ac / lo15 - 1.0, np.nan)

    zt_10d = pd.DataFrame(d["is_zt"].astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    hot_sw2 = (
        (np.minimum(np.minimum(sw2p["sw2_rank_r5"], sw2p["sw2_rank_r10"]), sw2p["sw2_rank_zt5"]) <= 5)
        & (sw2p["sw2_zt5"] >= 3)
    )
    active = d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 30) & (d["close_raw"] >= 2.0)

    is_leader = np.zeros((T, N), dtype=bool)
    for t in range(30, T):
        hot_sectors = np.flatnonzero(hot_sw2[t])
        if len(hot_sectors) == 0:
            continue
        act_t = active[t]
        sw_t = sw2[t]
        g_t = g15[t]
        zt_t = zt_10d[t]
        str_t = d["zt_streak"][t]
        for s in hot_sectors:
            if s == unk2:
                continue
            members = np.flatnonzero(act_t & (sw_t == s) & np.isfinite(g_t) & (g_t >= 0.35) & (zt_t >= 1))
            if len(members) == 0:
                continue
            # Top-1 by 15d wave gain OR top-1 by zt_streak (if >= 2) within this hot SW2
            top_g = members[np.argmax(g_t[members])]
            is_leader[t, top_g] = True
            if str_t[members].max() >= 2:
                top_s = members[np.argmax(str_t[members] * 10.0 + g_t[members])]
                is_leader[t, top_s] = True
    return is_leader


def build_candidates(hub: dict[str, Any], use_cache: bool = True) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_parq = CACHE_DIR / "v2_candidates_10y.parquet"
    if use_cache and out_parq.exists():
        t0 = time.time()
        df = pd.read_parquet(out_parq)
        print(f"[Cand Cache Hit] {out_parq.name}: {len(df)} rows in {time.time()-t0:.2f}s.")
        return df

    t0 = time.time()
    d = hub["d"]
    sh = build_sell_helpers(d)
    sw2p = hub["sw2_panel"]
    fsw = hub["flash_sw2"]
    ths_map = hub["aux_maps"]["ths_map"]
    lhb_map = hub["aux_maps"]["lhb_map"]
    zt_tape = hub["aux_maps"]["zt_tape"]
    stock_names = hub["stock_names"]

    dates = d["dates"]
    codes = d["codes"]
    T, N = d["T"], d["N"]
    amt_rank = hub["amt_rank"]
    amt_ma5 = hub["amt_ma5"]
    amt_ma20 = hub["amt_ma20"]
    vol_ma5 = hub["vol_ma5"]

    print("[Stage1/2 1/4] Precomputing rolling wave features & SW2 mainline leader flags...")
    is_sw2_leader = precompute_sw2_leader_matrix(hub)

    ac = d["adj_close"]
    ac_ff = d["adj_close_ff"]
    ao = d["adj_open"]
    ah = d["adj_high"]
    al = d["adj_low"]
    ht = d["has_trade"]
    vol = d["vol"]
    amt = d["amt"]
    is_zt = d["is_zt"]
    is_dt = d["is_dt"]
    is_20 = d["is_20_mat"]
    ma5, ma10, ma20 = d["ma5"], d["ma10"], d["ma20"]
    ret1 = d["ret1"]
    hr10 = d["hr10_pit"]
    hr30 = d["hr30_pit"]
    clv = d["clv"]
    low_sh = d["lower_shadow"]
    up_sh = d["upper_shadow"]
    turn_pct = d["turn_pct"]
    float_mv = d["float_mv"]
    zt_streak = d["zt_streak"]
    turn_zt_streak = d["turn_zt_streak"]
    mkt_max_streak = d["mkt_max_streak"]
    tox_dict = d["tox_dt_by_code"]
    reg_dict = d["reg_dt_by_code"]
    sw2 = d["sw2"]
    sw2_names = d["sw2_names"]
    unk2 = int(d["unk2"])
    kpl_by_date = d["kpl_by_date"]

    # Date helper for 90d / 10d calendar lookback
    dt_objs = pd.to_datetime(dates)
    d_minus_90 = np.array([(dt - pd.Timedelta(days=90)).strftime("%Y-%m-%d") for dt in dt_objs], dtype=str)
    d_minus_10 = np.array([(dt - pd.Timedelta(days=10)).strftime("%Y-%m-%d") for dt in dt_objs], dtype=str)

    # Precompute peak-date features cleanly
    # For each t in [start_ti .. T-2]: look at pk_t = argmax_{s in [t-18, t-1]} ac_ff[s, j], keep 2 <= t - pk_t <= 15
    start_ti = int(np.searchsorted(dates, "2016-01-04"))
    print(f"[Stage1/2 2/4] Scanning {start_ti}..{T-2} ({dates[start_ti]}..{dates[T-2]}) for True Monsters & 5 Buy Points...")

    # Precompute 21-day trough, 20-day zt count, 10-day streak max, 11-day peak amt/min rank at every pk_t
    al_valid = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan)
    trough_20 = pd.DataFrame(al_valid).shift(1).rolling(20, min_periods=5).min().to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        wave_gain_pk = np.where(trough_20 > 0, ac_ff / trough_20 - 1.0, np.nan).astype(np.float32)

    zt_cnt_20 = pd.DataFrame(is_zt.astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    zt_cnt_10 = pd.DataFrame(is_zt.astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    big_yang = (ret1 >= np.where(is_20, 0.12, 0.08)).astype(np.float32)
    big_yang_20 = pd.DataFrame(big_yang).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    max_str_10 = pd.DataFrame(zt_streak.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int16)
    # Top space flag per day
    is_top_space_day = (zt_streak >= np.maximum(3, mkt_max_streak[:, None] - 1)) & (turn_zt_streak >= 2) & (~is_20)
    top_space_10 = pd.DataFrame(is_top_space_day.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int8) > 0
    abs_top_day = (zt_streak >= np.maximum(3, mkt_max_streak[:, None])) & (turn_zt_streak >= 2) & (~is_20)
    abs_top_10 = pd.DataFrame(abs_top_day.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int8) > 0

    peak_amt_10_yi = (pd.DataFrame(np.where(ht, amt, 0.0)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)) / 1e8
    avg_amt_5_yi = (pd.DataFrame(np.where(ht, amt, np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)) / 1e8
    min_amt_rank_10 = pd.DataFrame(amt_rank.astype(np.float32)).rolling(11, min_periods=1).min().to_numpy(dtype=np.int16)
    peak_vol_10 = pd.DataFrame(np.where(ht, vol, 0.0)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)

    # Tier flags evaluated at EVERY potential peak pk_t
    pk_ok_base = ht & (~d["is_st"]) & (d["days_listed"] >= 30) & (d["close_raw"] >= 2.0) & np.isfinite(wave_gain_pk)
    m_hb_mat = pk_ok_base & np.where(is_20, (max_str_10 >= 2) | (zt_cnt_10 >= 3), (max_str_10 >= 4) | ((max_str_10 >= 3) & top_space_10))
    m_tm_mat = pk_ok_base & (wave_gain_pk >= 0.50) & np.where(is_20, (zt_cnt_20 >= 1) | (big_yang_20 >= 3), zt_cnt_20 >= 2) & (peak_amt_10_yi >= 3.0)
    m_bc_mat = pk_ok_base & (wave_gain_pk >= 0.40) & ((zt_cnt_20 >= 1) | (big_yang_20 >= 2)) & ((peak_amt_10_yi >= 10.0) | (min_amt_rank_10 <= 30)) & (avg_amt_5_yi >= 5.0)
    m_lp_mat = pk_ok_base & is_sw2_leader
    m_any_mat = m_hb_mat | m_tm_mat | m_bc_mat | m_lp_mat

    rows: list[dict[str, Any]] = []
    for t in range(start_ti, T - 1):
        # Active tradable candidates on day t
        act = ht[t] & (~d["is_st"][t]) & (d["days_listed"][t] >= 30) & (d["close_raw"][t] >= 2.0) & (amt[t] >= 5e7)
        js_act = np.flatnonzero(act)
        if len(js_act) == 0:
            continue

        # Window [t-18, t-1]: find peak close index for each active stock
        w_lo = max(20, t - 18)
        win_ac = ac_ff[w_lo:t, js_act]
        # Latest argmax if ties: reverse along axis 0
        rev_idx = np.argmax(win_ac[::-1], axis=0)
        pk_rel = (win_ac.shape[0] - 1) - rev_idx
        pk_t_arr = w_lo + pk_rel
        w_arr = t - pk_t_arr

        valid_w = (w_arr >= 2) & (w_arr <= 15)
        if not valid_w.any():
            continue

        js_w = js_act[valid_w]
        pk_w = pk_t_arr[valid_w]
        w_vals = w_arr[valid_w]

        # Keep only those whose pk_t passes at least one True Monster tier
        is_mon = m_any_mat[pk_w, js_w]
        if not is_mon.any():
            continue

        js_m = js_w[is_mon]
        pk_m = pk_w[is_mon]
        w_m = w_vals[is_mon]

        dt_t = str(dates[t])
        dt_t1 = str(dates[t + 1])
        cut_eod = dt_t + " 14:55:00"
        cut_t1m = dt_t1 + " 09:25:00"
        kpl_t = kpl_by_date.get(dt_t)

        for idx_k in range(len(js_m)):
            j = int(js_m[idx_k])
            pk = int(pk_m[idx_k])
            w = int(w_m[idx_k])

            # Check pullback / buy-point triggers
            c_t = float(ac[t, j])
            o_t = float(ao[t, j])
            h_t = float(ah[t, j])
            l_t = float(al[t, j])
            m5_t = float(ma5[t, j]) if np.isfinite(ma5[t, j]) else c_t
            m10_t = float(ma10[t, j]) if np.isfinite(ma10[t, j]) else c_t
            m20_t = float(ma20[t, j]) if np.isfinite(ma20[t, j]) else c_t
            r1_t = float(ret1[t, j])
            clv_t = float(clv[t, j])
            lsh_t = float(low_sh[t, j])
            zt_t = bool(is_zt[t, j])
            dt_flag_t = bool(is_dt[t, j])
            is20_t = bool(is_20[t, j])
            c_prev = float(ac_ff[t - 1, j])
            m5_prev = float(ma5[t - 1, j]) if np.isfinite(ma5[t - 1, j]) else c_prev
            v_t = float(vol[t, j])
            v_prev = float(vol[t - 1, j])
            pk_vol = float(max(peak_vol_10[pk, j], vol[min(t - 1, pk + 1), j], 1.0))
            v_ratio_pk = v_t / pk_vol
            hr10_t = float(hr10[t, j]) if np.isfinite(hr10[t, j]) else 1.0
            hr30_t = float(hr30[t, j]) if np.isfinite(hr30[t, j]) else 1.0
            min_hr10_wave = float(np.nanmin(hr10[max(0, pk - 5) : min(t, pk + 2), j]))

            # Buyability flags
            can_eod = (not zt_t) and (not dt_flag_t)
            o_t1 = float(ao[t + 1, j])
            oraw_t1 = float(d["open_raw"][t + 1, j])
            ztp_t1 = float(d["zt_px"][t + 1, j])
            dtp_t1 = float(d["dt_px"][t + 1, j])
            can_t1o = (
                bool(ht[t + 1, j])
                and np.isfinite(o_t1) and (o_t1 > 0)
                and np.isfinite(ztp_t1) and (oraw_t1 < ztp_t1 - 0.005)
                and np.isfinite(dtp_t1) and (oraw_t1 > dtp_t1 + 0.005)
            )
            gap_t1 = float(o_t1 / c_t - 1.0) if (can_t1o and c_t > 0) else np.nan

            # 5 Buy Points (broad capture at Stage 2 so variants can be tested cleanly)
            # B1: Low-volume pullback holding MA5/MA10/MA20 EOD
            touch_ma5 = (l_t <= m5_t * 1.02) and (c_t >= m5_t * 0.98)
            touch_ma10 = (l_t <= m10_t * 1.02) and (c_t >= m10_t * 0.98)
            touch_ma20 = (l_t <= m20_t * 1.02) and (c_t >= m20_t * 0.98)
            b1_eod = can_eod and (touch_ma5 or touch_ma10 or touch_ma20) and (v_ratio_pk < 0.45) and ((c_t >= o_t) or (lsh_t >= 0.35)) and (r1_t >= -0.025)

            # B2: Reclaim MA5 with strong bullish candle after pulling back below MA5
            pulled_below_ma5 = bool((ac_ff[pk + 1 : t, j] < ma5[pk + 1 : t, j]).any()) if t > pk + 1 else False
            was_below_m5_prev = (c_prev < m5_prev * 1.005)
            b2_min_r = 0.04 if is20_t else 0.025
            b2_eod = can_eod and pulled_below_ma5 and was_below_m5_prev and (c_t > m5_t) and (c_t > o_t) and (v_t > v_prev) and (r1_t >= b2_min_r)

            # B3: True Monster N-shape Rebound ZT (at least 1 non-ZT day in [pk+1, t-1], ZT on t, buy T+1 open)
            had_non_zt_pull = bool((~is_zt[pk + 1 : t, j]).any()) if t > pk + 1 else False
            b3_zt_t1 = zt_t and had_non_zt_pull and can_t1o

            # B4: Press-Abnormal Restart (near/hit 10d+100% or 30d+200% in wave 1, released back to >=+20%, turn strong)
            b4_eod = (
                can_eod
                and (min_hr10_wave <= 0.15)
                and (hr10_t >= 0.20)
                and (c_t > o_t)
                and (clv_t >= 0.55)
                and (r1_t >= (0.04 if is20_t else 0.025))
            )

            # B5: Big-Capacity Dragon Dip (1st-3rd dip touching/near MA5 or MA10 with support, or T+1 low-open)
            is_bc = bool(m_bc_mat[pk, j])
            b5_eod = is_bc and can_eod and (w <= 8) and (touch_ma5 or touch_ma10) and ((r1_t <= 0.01) or (lsh_t >= 0.30)) and (r1_t >= -0.06)
            b5_t1 = is_bc and can_t1o and (w <= 8) and (r1_t < 0.0) and (-0.06 <= gap_t1 <= 0.005)

            if not (b1_eod or b2_eod or b3_zt_t1 or b4_eod or b5_eod or b5_t1):
                continue

            code = str(codes[j])
            # PIT regulatory/toxic veto flags
            veto_eod = int(
                _has_notice_in_window(tox_dict.get(code), d_minus_90[t], cut_eod)
                or _has_notice_in_window(reg_dict.get(code), d_minus_10[t], cut_eod)
            )
            veto_t1 = int(
                _has_notice_in_window(tox_dict.get(code), d_minus_90[t + 1], cut_t1m)
                or _has_notice_in_window(reg_dict.get(code), d_minus_10[t + 1], cut_t1m)
            )

            # Pullback & Wave-1 structural features (strictly causal <= t!)
            pk_ac = float(ac_ff[pk, j])
            pull_slice_ac = ac_ff[pk + 1 : t + 1, j]
            pull_slice_al = np.where(ht[pk + 1 : t + 1, j], al[pk + 1 : t + 1, j], ac_ff[pk + 1 : t + 1, j])
            pull_slice_ah = np.where(ht[pk + 1 : t + 1, j], ah[pk + 1 : t + 1, j], ac_ff[pk + 1 : t + 1, j])
            pull_min_c = float(np.nanmin(pull_slice_ac))
            pull_min_l = float(np.nanmin(pull_slice_al))
            pull_dd_pct = float(pull_min_c / pk_ac - 1.0)
            wave_gain_v = float(wave_gain_pk[pk, j])
            trough_v = float(trough_20[pk, j])
            wave_abs_rise = pk_ac - trough_v
            retrace_fib = float((pk_ac - pull_min_c) / max(wave_abs_rise, 1e-6))
            rebound_vs_pk = float(c_t / pk_ac - 1.0)

            pull_dt_cnt = int(np.sum(is_dt[pk + 1 : t + 1, j]))
            pull_min_vol_ratio = float(np.nanmin(vol[pk + 1 : t + 1, j]) / pk_vol)
            # Amplitude contraction: avg daily (H-L)/C during pullback vs wave peak 3d
            amp_pull = float(np.nanmean((pull_slice_ah - pull_slice_al) / np.maximum(pull_slice_ac, 1e-6)))
            amp_t = float((h_t - l_t) / max(c_t, 1e-6))
            amp_pk = float(np.nanmean((ah[max(0, pk - 2) : pk + 1, j] - al[max(0, pk - 2) : pk + 1, j]) / np.maximum(ac_ff[max(0, pk - 2) : pk + 1, j], 1e-6)))
            amp_ratio = amp_pull / max(amp_pk, 1e-6)
            ma_bull_align = int((m5_t > m10_t) and (m10_t > m20_t))
            ma10_slope_5d = float(ma10[t, j] / ma10[max(0, t - 5), j] - 1.0) if (np.isfinite(ma10[t, j]) and np.isfinite(ma10[max(0, t - 5), j]) and ma10[max(0, t - 5), j] > 0) else 0.0
            dist_ma5_t = float(c_t / m5_t - 1.0)
            dist_ma10_t = float(c_t / m10_t - 1.0)
            dist_ma20_t = float(c_t / m20_t - 1.0)

            # High-volume fake-yin topping candle check during [pk-1, t-1]
            top_vol_yin = int(
                ((ret1[max(0, pk - 1) : t, j] < -0.02) & (ac_ff[max(0, pk - 1) : t, j] < ao[max(0, pk - 1) : t, j]) & (vol[max(0, pk - 1) : t, j] > 1.8 * vol_ma5[max(0, pk - 1) : t, j])).any()
            )

            # SW2 sector & heat persistence (strictly <= t, flash_sw2 uses *_t1!)
            s_idx = int(sw2[t, j])
            sw2_nm = str(sw2_names[s_idx]) if 0 <= s_idx < len(sw2_names) else "未知"
            if 0 <= s_idx < len(sw2_names) and s_idx != unk2:
                sw2_r5_t = float(sw2p["sw2_r5"][t, s_idx])
                sw2_ex5_t = float(sw2p["sw2_ex5"][t, s_idx])
                sw2_ex3_t = float(sw2p["sw2_ex3"][t, s_idx])
                sw2_zt_3d = float(sw2p["sw2_zt3"][t, s_idx])
                sw2_zt_5d = float(sw2p["sw2_zt5"][t, s_idx])
                sw2_rk_r5 = int(sw2p["sw2_rank_r5"][t, s_idx])
                sw2_rk_r10 = int(sw2p["sw2_rank_r10"][t, s_idx])
                sw2_rk_zt5 = int(sw2p["sw2_rank_zt5"][t, s_idx])
                # Pullback phase SW2 excess (from pk+1 to t)
                sw2_pull_ex = float(np.sum(sw2p["sw2_ew"][pk + 1 : t + 1, s_idx]) - (d["csi300_c"][t] / max(d["csi300_c"][pk], 1e-6) - 1.0))
                fh_heat_z60 = float(fsw["heat_z_60d_t1"][t, s_idx])
                fh_mainline_z = float(fsw["mainline_20d_z120_t1"][t, s_idx])
                fh_ir_z60 = float(fsw["ir_surge_z_60d_t1"][t, s_idx])
                fh_inst_lead = float(fsw["inst_ind_lead_z_t1"][t, s_idx])
                fh_lead_minus_ret = float(fsw["inst_lead_minus_retail_lag_t1"][t, s_idx])
                fh_top3_streak20 = float(fsw["top3_streak_20d_t1"][t, s_idx])
            else:
                sw2_r5_t = sw2_ex5_t = sw2_ex3_t = sw2_zt_3d = sw2_zt_5d = sw2_pull_ex = np.nan
                sw2_rk_r5 = sw2_rk_r10 = sw2_rk_zt5 = 999
                fh_heat_z60 = fh_mainline_z = fh_ir_z60 = fh_inst_lead = fh_lead_minus_ret = fh_top3_streak20 = np.nan

            # KPL plate info on day t (PIT at T)
            kpl_cnt_t = 0
            kpl_top_rk_t = 999
            if kpl_t is not None:
                c_pls = kpl_t["code_plates"].get(code, [])
                if c_pls:
                    kpl_top_rk_t = int(min(x[1] for x in c_pls))
                    kpl_cnt_t = int(max(x[2] for x in c_pls))

            # LHB & THS youzi stats: strictly separate <= t-1 (PIT for EOD 14:55) vs <= t (PIT for T+1 09:25)
            wave_s_lo = max(0, pk - 10)
            lhb_cap_pre_eod = 0.0
            lhb_org_pre_eod = 0.0
            lhb_all_pre_eod = 0.0
            lhb_fam_cnt_eod = 0
            lhb_lhasa_max_eod = 0.0
            lhb_hhi_max_eod = 0.0
            lhb_days_eod = 0
            lhb_reflow_eod = 0  # appeared in pullback [pk+1..t-1] after appearing in wave 1 [<=pk]
            seen_w1 = False
            seen_pull = False
            for u in range(wave_s_lo, t):
                tr_u = ths_map.get((u, j))
                if tr_u is not None:
                    lhb_all_pre_eod += tr_u[0]
                    lhb_cap_pre_eod += tr_u[1]
                    lhb_org_pre_eod += tr_u[3]
                    lhb_fam_cnt_eod += tr_u[5]
                lr_u = lhb_map.get((u, j))
                if lr_u is not None:
                    lhb_days_eod += 1
                    lhb_lhasa_max_eod = max(lhb_lhasa_max_eod, lr_u[0])
                    lhb_hhi_max_eod = max(lhb_hhi_max_eod, lr_u[2])
                    if u <= pk:
                        seen_w1 = True
                    elif lr_u[4] > 0:
                        seen_pull = True
            lhb_reflow_eod = int(seen_w1 and seen_pull)

            # Including day t (PIT only for T+1 09:25 buys!)
            tr_t = ths_map.get((t, j))
            lr_t = lhb_map.get((t, j))
            lhb_cap_incl_t = lhb_cap_pre_eod + (tr_t[1] if tr_t is not None else 0.0)
            lhb_org_incl_t = lhb_org_pre_eod + (tr_t[3] if tr_t is not None else 0.0)
            lhb_t_lhasa = lr_t[0] if lr_t is not None else np.nan
            lhb_t_hhi = lr_t[2] if lr_t is not None else np.nan
            lhb_t_tot_net = lr_t[4] if lr_t is not None else np.nan
            lhb_t_fam = tr_t[5] if tr_t is not None else 0

            # Wave-1 ZT micro tape (fastest seal time & open count during [pk-5, pk])
            seal_mins = []
            ob_cnts = []
            for u in range(max(0, pk - 5), pk + 1):
                zt_u = zt_tape.get((u, j))
                if zt_u is not None:
                    if np.isfinite(zt_u[0]):
                        seal_mins.append(zt_u[0])
                    ob_cnts.append(zt_u[2])
            pk_min_seal_min = float(min(seal_mins)) if seal_mins else np.nan
            pk_tot_open_cnt = int(sum(ob_cnts)) if ob_cnts else 0

            rec: dict[str, Any] = {
                "ti": t, "t1": t + 1, "pk_ti": pk, "j": j,
                "date": dt_t, "t1_date": dt_t1, "pk_date": str(dates[pk]),
                "code": code, "name": stock_names.get(code, code), "sw2": sw2_nm,
                "board_id": int(d["board_id"][j]), "is_20": int(is20_t),
                "w_days": w,
                # Tier flags
                "m_high_board": int(m_hb_mat[pk, j]),
                "m_trend_monster": int(m_tm_mat[pk, j]),
                "m_big_capacity": int(m_bc_mat[pk, j]),
                "m_leader_plate": int(m_lp_mat[pk, j]),
                "m_tier_cnt": int(m_hb_mat[pk, j]) + int(m_tm_mat[pk, j]) + int(m_bc_mat[pk, j]) + int(m_lp_mat[pk, j]),
                # Buy point flags
                "b1_eod": int(b1_eod), "b1_t1": int(b1_eod and can_t1o),
                "b1_ma5": int(touch_ma5), "b1_ma10": int(touch_ma10), "b1_ma20": int(touch_ma20),
                "b2_eod": int(b2_eod),
                "b3_zt_t1": int(b3_zt_t1),
                "b4_eod": int(b4_eod),
                "b5_eod": int(b5_eod), "b5_t1": int(b5_t1),
                "can_eod": int(can_eod), "can_t1o": int(can_t1o),
                "veto_eod": veto_eod, "veto_t1": veto_t1,
                # Price / Wave / Structural features
                "close_raw_t": float(d["close_raw"][t, j]),
                "ret1_t": r1_t, "clv_t": clv_t, "lsh_t": lsh_t, "ush_t": float(up_sh[t, j]),
                "gap_t1": gap_t1,
                "amt_t_yi": float(amt[t, j] / 1e8),
                "amt_rank_t": int(amt_rank[t, j]),
                "wave_peak_amt_yi": float(peak_amt_10_yi[pk, j]),
                "wave_avg_amt5_yi": float(avg_amt_5_yi[pk, j]),
                "wave_min_amt_rank": int(min_amt_rank_10[pk, j]),
                "float_mv_yi": float(float_mv[t, j]) if np.isfinite(float_mv[t, j]) else np.nan,
                "turn_pct_t": float(turn_pct[t, j]) if np.isfinite(turn_pct[t, j]) else np.nan,
                "wave_gain": wave_gain_v,
                "max_streak_pk": int(max_str_10[pk, j]),
                "zt_cnt_20_pk": int(zt_cnt_20[pk, j]),
                "is_top_space": int(top_space_10[pk, j]),
                "is_abs_top_space": int(abs_top_10[pk, j]),
                "pull_dd_pct": pull_dd_pct,
                "retrace_fib": retrace_fib,
                "rebound_vs_pk": rebound_vs_pk,
                "pull_dt_cnt": pull_dt_cnt,
                "vol_ratio_pk": v_ratio_pk,
                "pull_min_vol_ratio": pull_min_vol_ratio,
                "amp_ratio": amp_ratio,
                "amp_t": amp_t,
                "ma_bull_align": ma_bull_align,
                "ma10_slope_5d": ma10_slope_5d,
                "dist_ma5_t": dist_ma5_t, "dist_ma10_t": dist_ma10_t, "dist_ma20_t": dist_ma20_t,
                "hr10_t": hr10_t, "hr30_t": hr30_t, "min_hr10_wave": min_hr10_wave,
                "top_vol_yin": top_vol_yin,
                "pos20_t": float(d["pos20"][t, j]), "pos60_t": float(d["pos60"][t, j]),
                # Sector & Market context
                "sw2_r5_t": sw2_r5_t, "sw2_ex5_t": sw2_ex5_t, "sw2_ex3_t": sw2_ex3_t,
                "sw2_pull_ex": sw2_pull_ex,
                "sw2_zt_3d": sw2_zt_3d, "sw2_zt_5d": sw2_zt_5d,
                "sw2_rk_r5": sw2_rk_r5, "sw2_rk_r10": sw2_rk_r10, "sw2_rk_zt5": sw2_rk_zt5,
                "fh_heat_z60": fh_heat_z60, "fh_mainline_z": fh_mainline_z,
                "fh_ir_z60": fh_ir_z60, "fh_inst_lead": fh_inst_lead,
                "fh_lead_minus_ret": fh_lead_minus_ret, "fh_top3_streak20": fh_top3_streak20,
                "kpl_cnt_t": kpl_cnt_t, "kpl_top_rk_t": kpl_top_rk_t,
                "mkt_zt_tot_t": int(d["mkt_zt_tot"][t]), "mkt_dt_tot_t": int(d["mkt_dt_tot"][t]),
                "mkt_max_str_t": int(mkt_max_streak[t]), "mkt_ew_ret_t": float(d["mkt_ew_ret"][t]),
                "csi300_r5_t": float(d["csi300_r5"][t]) if np.isfinite(d["csi300_r5"][t]) else 0.0,
                # LHB & THS & ZT Tape
                "lhb_days_eod": lhb_days_eod, "lhb_cap_pre_eod": lhb_cap_pre_eod,
                "lhb_org_pre_eod": lhb_org_pre_eod, "lhb_all_pre_eod": lhb_all_pre_eod,
                "lhb_fam_cnt_eod": lhb_fam_cnt_eod, "lhb_lhasa_max_eod": lhb_lhasa_max_eod,
                "lhb_hhi_max_eod": lhb_hhi_max_eod, "lhb_reflow_eod": lhb_reflow_eod,
                "lhb_cap_incl_t": lhb_cap_incl_t, "lhb_org_incl_t": lhb_org_incl_t,
                "lhb_t_lhasa": lhb_t_lhasa, "lhb_t_hhi": lhb_t_hhi,
                "lhb_t_tot_net": lhb_t_tot_net, "lhb_t_fam": lhb_t_fam,
                "pk_min_seal_min": pk_min_seal_min, "pk_tot_open_cnt": pk_tot_open_cnt,
            }

            # Simulate ALL 7 Exits for BOTH EOD entry (if can_eod) and T+1 Open entry (if can_t1o)
            if b1_eod or b2_eod or b4_eod or b5_eod:
                for exm in WAVE2_EXITS:
                    res = simulate_wave2_exit(sh, t, t, j, c_t, exm)
                    rec[f"eod_{exm}_ex"] = res[0] if res else -1
                    rec[f"eod_{exm}_ret"] = res[1] if res else np.nan
                    rec[f"eod_{exm}_rsn"] = res[2] if res else ""
            else:
                for exm in WAVE2_EXITS:
                    rec[f"eod_{exm}_ex"] = -1
                    rec[f"eod_{exm}_ret"] = np.nan
                    rec[f"eod_{exm}_rsn"] = ""

            if (b1_eod and can_t1o) or b3_zt_t1 or b5_t1:
                for exm in WAVE2_EXITS:
                    res = simulate_wave2_exit(sh, t, t + 1, j, o_t1, exm)
                    rec[f"t1o_{exm}_ex"] = res[0] if res else -1
                    rec[f"t1o_{exm}_ret"] = res[1] if res else np.nan
                    rec[f"t1o_{exm}_rsn"] = res[2] if res else ""
            else:
                for exm in WAVE2_EXITS:
                    rec[f"t1o_{exm}_ex"] = -1
                    rec[f"t1o_{exm}_ret"] = np.nan
                    rec[f"t1o_{exm}_rsn"] = ""

            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_parquet(out_parq, index=False)
    print(f"[Stage1/2 Done] Built {len(df)} candidate rows in {time.time()-t0:.1f}s -> {out_parq}")
    return df


if __name__ == "__main__":
    hub = load_hub(use_cache=True)
    df = build_candidates(hub, use_cache=False)
    print("=== Stage 1 Annual Distinct Stock-Day Counts (Clean, Veto=0) ===")
    clean = df[df["veto_eod"] == 0]
    clean_yr = clean.assign(yr=clean["date"].str[:4])
    for col in ["m_high_board", "m_trend_monster", "m_big_capacity", "m_leader_plate"]:
        sub = clean_yr[clean_yr[col] == 1]
        by_y = sub.groupby("yr")["code"].count().to_dict()
        uniq_y = sub.groupby("yr")["code"].nunique().to_dict()
        print(f"  {col:16s}: total={len(sub):5d} | uniq_stocks={sub['code'].nunique():4d} | med_amt={sub['amt_t_yi'].median():.2f}yi | per_yr_obs={by_y}")
    print("Check 6 famous 2024 monsters captured in clean pool:")
    for c in ["600611", "002693", "000158", "002583", "300339", "300641"]:
        sub = df[(df["code"] == c) & (df["date"] >= "2024-04-01") & (df["date"] <= "2024-12-31")]
        print(f"  {c} {sub['name'].iloc[0] if len(sub) else '?'}: {len(sub)} signals ->",
              [(r.date, f"w={r.w_days}", f"B1={r.b1_eod}B2={r.b2_eod}B3={r.b3_zt_t1}B4={r.b4_eod}B5={r.b5_eod}", f"MA10_ret={r.eod_X_MA10_TRAIL_ret:.2%}" if pd.notna(r.eod_X_MA10_TRAIL_ret) else f"T1O={r.t1o_X_MA10_TRAIL_ret:.2%}") for r in sub.head(8).itertuples()])

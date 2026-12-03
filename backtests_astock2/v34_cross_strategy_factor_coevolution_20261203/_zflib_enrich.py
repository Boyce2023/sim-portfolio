#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_zflib_enrich.py — Vectorized 260+ Zero-Financial PIT Factor Enrichment & Nonlinear Interactions.
Strictly causal (<= sig_date for EOD; t1o_* prefixed for T+1 09:25 open-only features).
Zero financials, zero valuations (PB/PE/PS/ROE), zero preannouncements, zero fund holdings.
"""
from __future__ import annotations

import bisect
import sys
from typing import Any

import numpy as np
import pandas as pd

from _zflib_core import (
    SW2_TO_ETF, assert_zero_fin_compliance, map_sw_to_us_chain_s4, roll_max, roll_min, roll_sum,
)
from _zflib_alt_themes import (
    RE_NAME_NUM, RE_NAME_SOE, RE_NAME_TECH, RE_NAME_TRAD, _cnt_range, _cs_pct_day, get_pit_name,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def enrich_zero_fin_factors(
    df_cand: pd.DataFrame,
    env: dict[str, Any],
    mode: str = "general",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Attach ~260+ unique strictly PIT zero-financial factors across 10 dimensions onto `df_cand`.
    `df_cand` must contain `date` (or `sig_date`) and `code` (6-digit) or `ticker`.
    Returns (enriched_df, catalog_df).
    """
    hub, alt = env["hub"], env["alt"]
    T, N = hub["T"], hub["N"]
    dates, codes = hub["dates"], hub["codes"]
    d2i, c2j = hub["d2i"], hub["c2j"]

    out = df_cand.copy().reset_index(drop=True)
    d_col = "sig_date" if "sig_date" in out.columns else "date"
    dates_arr = out[d_col].astype(str).str[:10].to_numpy()
    if "code" in out.columns:
        codes_arr = out["code"].astype(str).str[:6].str.zfill(6).to_numpy()
    else:
        codes_arr = out["ticker"].astype(str).str[:6].str.zfill(6).to_numpy()

    ti_a = np.array([d2i.get(str(d), -1) for d in dates_arr], dtype=np.int32)
    j_a = np.array([c2j.get(str(c), -1) for c in codes_arr], dtype=np.int32)
    valid_m = (ti_a >= 0) & (j_a >= 0)
    if not valid_m.all():
        out = out[valid_m].copy().reset_index(drop=True)
        dates_arr = dates_arr[valid_m]
        codes_arr = codes_arr[valid_m]
        ti_a = ti_a[valid_m]
        j_a = j_a[valid_m]
    n_rows = len(out)

    # Compute rolling candidate helpers strictly on unique stocks `uniq_j` (ZERO dense T x N caching -> low RSS!)
    uniq_j = np.unique(j_a)
    K_j = len(uniq_j)
    j_sub = np.searchsorted(uniq_j, j_a)
    ti_m1 = np.maximum(0, ti_a - 1)

    ht_s = hub["ht"][:, uniq_j]
    ac_s = hub["ac_ff"][:, uniq_j]
    ao_s = hub["ao"][:, uniq_j]
    ah_s = hub["ah_u"][:, uniq_j]
    al_s = hub["al_u"][:, uniq_j]
    amt_s = hub["amt"][:, uniq_j]
    vol_s = hub["vol"][:, uniq_j]
    ret1_s = hub["ret1"][:, uniq_j]

    def _idx_u(mat_u: np.ndarray) -> np.ndarray:
        return mat_u[ti_a, j_sub]

    # Rolling price channels (computed one at a time on K_j stocks to keep RSS < 1.5 GB)
    ah_nan = np.where(ht_s, ah_s, np.nan).astype(np.float32)
    al_nan = np.where(ht_s, al_s, np.nan).astype(np.float32)
    hi20_v = _idx_u(roll_max(ah_nan, 20, 5)); lo20_v = _idx_u(roll_min(al_nan, 20, 5))
    hi60_v = _idx_u(roll_max(ah_nan, 60, 15)); lo60_v = _idx_u(roll_min(al_nan, 60, 15))
    hi120_v = _idx_u(roll_max(ah_nan, 120, 30)); lo120_v = _idx_u(roll_min(al_nan, 120, 30))
    hi180_v = _idx_u(roll_max(ah_nan, 180, 40)); lo180_v = _idx_u(roll_min(al_nan, 180, 40))
    hi750_v = _idx_u(roll_max(ah_nan, 750, 80)); lo750_v = _idx_u(roll_min(al_nan, 750, 80))
    al30_min_v = _idx_u(roll_min(al_nan, 30, 1))
    del ah_nan, al_nan

    # Rolling MAs, amt, vol, volatility, VWAP
    m5_v = _idx_u(pd.DataFrame(ac_s).rolling(5, min_periods=3).mean().to_numpy(np.float32))
    m10_v = _idx_u(pd.DataFrame(ac_s).rolling(10, min_periods=5).mean().to_numpy(np.float32))
    m20_mat = pd.DataFrame(ac_s).rolling(20, min_periods=10).mean().to_numpy(np.float32)
    m20 = _idx_u(m20_mat)
    ma20_sl5_v = np.where(ti_a >= 5, m20 - m20_mat[np.maximum(0, ti_a - 5), j_sub], np.nan).astype(np.float32)
    del m20_mat
    m60 = _idx_u(pd.DataFrame(ac_s).rolling(60, min_periods=20).mean().to_numpy(np.float32))
    amt_nan_s = np.where(ht_s & (amt_s > 0), amt_s, np.nan).astype(np.float32)
    amt20_v = _idx_u(pd.DataFrame(amt_nan_s / 1e8).rolling(20, min_periods=10).mean().to_numpy(np.float32))
    amt60_v = _idx_u(pd.DataFrame(amt_nan_s / 1e8).rolling(60, min_periods=20).mean().to_numpy(np.float32))
    amt_ma5_v = _idx_u(pd.DataFrame(amt_nan_s).rolling(5, min_periods=2).mean().to_numpy(np.float32))
    amt_m3_prev_mat = np.vstack([np.full((1, K_j), np.nan, np.float32), pd.DataFrame(amt_nan_s).rolling(3, min_periods=2).mean().to_numpy(np.float32)[:-1]])
    reig_v = np.where(ht_s[ti_a, j_sub] & (amt_m3_prev_mat[ti_a, j_sub] > 0), amt_s[ti_a, j_sub] / np.maximum(amt_m3_prev_mat[ti_a, j_sub], 1.0), 0.0).astype(np.float32)
    del amt_nan_s, amt_m3_prev_mat

    vol_nan_s = np.where(ht_s & (vol_s > 0), vol_s, np.nan).astype(np.float32)
    vol_ma20_prev_v = _idx_u(np.vstack([np.full((1, K_j), np.nan, np.float32), pd.DataFrame(vol_nan_s).rolling(20, min_periods=5).mean().to_numpy(np.float32)[:-1]]))
    vol_prev_v = vol_s[ti_m1, j_sub] * np.where(ti_a >= 1, 1.0, np.nan)
    del vol_nan_s

    std5_v = _idx_u(pd.DataFrame(ret1_s).rolling(5, min_periods=3).std().to_numpy(np.float32))
    std20_v = _idx_u(pd.DataFrame(ret1_s).rolling(20, min_periods=10).std().to_numpy(np.float32))
    vol_compress_v = np.where(std20_v > 1e-6, std5_v / std20_v, 1.0).astype(np.float32)

    px_a = np.where(ht_s & (amt_s > 0), 0.25 * (ao_s + ah_s + al_s + ac_s) * amt_s, 0.0).astype(np.float32)
    amt_n = np.where(ht_s & (amt_s > 0), amt_s, 0.0).astype(np.float32)
    vwap20_v = _idx_u(roll_sum(px_a, 20)) / np.maximum(_idx_u(roll_sum(amt_n, 20)), 1.0)
    vwap_s20_v = np.where(vwap20_v > 0, ac_s[ti_a, j_sub] / np.maximum(vwap20_v, 1e-6) - 1.0, 0.0).astype(np.float32)
    del px_a, amt_n

    hr10_s = hub["hr10_pit"][:, uniq_j]
    hr10_m5 = _idx_u(pd.DataFrame(hr10_s).rolling(5, min_periods=1).min().to_numpy(np.float32))
    hr10_m10 = _idx_u(pd.DataFrame(hr10_s).rolling(10, min_periods=1).min().to_numpy(np.float32))
    del hr10_s

    zt_u = hub["is_zt"][:, uniq_j].astype(np.float32)
    zt5_v = _idx_u(roll_sum(zt_u, 5)); zt20_v = _idx_u(roll_sum(zt_u, 20))
    zt60_v = _idx_u(roll_sum(zt_u, 60)); zt360_v = _idx_u(roll_sum(zt_u, 360))
    del zt_u
    dt10_v = _idx_u(roll_sum(hub["is_dt"][:, uniq_j].astype(np.float32), 10))

    pac_s = np.vstack([np.full((1, K_j), np.nan, np.float32), ac_s[:-1]])
    amp_day_mat = np.where(ht_s & (pac_s > 0), (ah_s - al_s) / np.maximum(pac_s, 1e-6), np.nan).astype(np.float32)
    amp_day_v = _idx_u(amp_day_mat)
    amp_5d_v = _idx_u(pd.DataFrame(amp_day_mat).rolling(5, min_periods=2).mean().to_numpy(np.float32))
    del pac_s, amp_day_mat

    r20_s = np.vstack([np.full((20, K_j), np.nan, np.float32), np.where(ht_s[20:] & (ac_s[:-20] > 0), ac_s[20:] / np.maximum(ac_s[:-20], 1e-6) - 1.0, np.nan).astype(np.float32)])
    r20_prev75_v = _idx_u(roll_max(np.vstack([np.full((7, K_j), np.nan, np.float32), r20_s[:-7]]), 68, 10))
    del r20_s, ht_s, ac_s, ao_s, ah_s, al_s, amt_s, vol_s, ret1_s

    stk_zt_tis = {int(ju): np.flatnonzero(hub["is_zt"][:, ju] & hub["ht"][:, ju] & (hub["days_listed"][:, ju] > 20) & (np.arange(T) < T - 2)) for ju in uniq_j}

    cols: dict[str, np.ndarray] = {}
    dims: dict[str, str] = {}
    descs: dict[str, str] = {}

    def put(nm: str, arr: Any, dim: str, desc: str = "") -> None:
        cols[nm] = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        dims[nm] = dim
        descs[nm] = desc or nm

    ac, ao, ah, al = hub["ac_ff"], hub["ao"], hub["ah_u"], hub["al_u"]
    sw1, sw2 = hub["sw1"], hub["sw2"]
    sw1_names, sw2_names, unk2 = hub["sw1_names"], hub["sw2_names"], int(hub["unk2"])
    K2 = len(sw2_names)

    # ---------- D1: Price, Chip, Microstructure (49) ----------
    D1 = "D1_price_chip_micro"
    r1 = hub["ret1"][ti_a, j_a]
    ac_v = ac[ti_a, j_a]; ao_v = ao[ti_a, j_a]; ah_v = ah[ti_a, j_a]; al_v = al[ti_a, j_a]
    pac_v = ac[ti_m1, j_a]
    ogap = np.where((ti_a >= 1) & hub["ht"][ti_a, j_a] & (pac_v > 0), ao_v / np.maximum(pac_v, 1e-6) - 1.0, np.nan).astype(np.float32)
    rng_v = np.maximum(ah_v - al_v, 1e-6)
    clv = np.where(ah_v > al_v, (ac_v - al_v) / rng_v, 0.5).astype(np.float32)
    ush = np.where(ah_v > al_v, (ah_v - np.maximum(ao_v, ac_v)) / rng_v, 0.0).astype(np.float32)
    lsh = np.where(ah_v > al_v, (np.minimum(ao_v, ac_v) - al_v) / rng_v, 0.0).astype(np.float32)
    turn = hub["turn_pct"][ti_a, j_a]
    fmv = hub["float_mv"][ti_a, j_a]
    amt_yi = hub["amt"][ti_a, j_a] / 1e8
    amt20 = amt20_v

    def _ret_k(k: int) -> np.ndarray:
        ok_k = (ti_a >= k) & hub["ht"][ti_a, j_a]
        prev = ac[np.maximum(0, ti_a - k), j_a]
        return np.where(ok_k & (prev > 0), ac_v / np.maximum(prev, 1e-6) - 1.0, np.nan).astype(np.float32)

    r3_v = _ret_k(3); r5_v = _ret_k(5); r10_v = _ret_k(10); r20_v = _ret_k(20); r60_v = _ret_k(60)
    r5_prev = np.where(ti_a >= 6, ac[ti_m1, j_a] / np.maximum(ac[np.maximum(0, ti_a - 6), j_a], 1e-6) - 1.0, 0.0)
    r10_prev = np.where(ti_a >= 11, ac[ti_m1, j_a] / np.maximum(ac[np.maximum(0, ti_a - 11), j_a], 1e-6) - 1.0, 0.0)

    def _pos_v(hv: np.ndarray, lv: np.ndarray) -> np.ndarray:
        return np.where(hv > lv, (ac_v - lv) / np.maximum(hv - lv, 1e-6), 0.5)

    pos180 = _pos_v(hi180_v, lo180_v)
    brk180 = ac_v / np.maximum(hi180_v, 1e-6)
    dd60_v = ac_v / np.maximum(hi60_v, 1e-6) - 1.0
    dd120 = ac_v / np.maximum(hi120_v, 1e-6) - 1.0
    dsh120 = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        t_i, j_i = int(ti_a[i]), int(j_a[i])
        lo_i = max(0, t_i - 119)
        sl = ah[lo_i : t_i + 1, j_i]
        if np.isfinite(sl).any():
            dsh120[i] = float(t_i - (lo_i + int(np.nanargmax(sl))))

    put("d1_ret1", r1, D1); put("d1_ret3", r3_v, D1); put("d1_ret5", r5_v, D1)
    put("d1_ret10", r10_v, D1); put("d1_ret20", r20_v, D1); put("d1_ret60", r60_v, D1)
    put("d1_r5_prev", r5_prev, D1); put("d1_r10_prev", r10_prev, D1)
    put("d1_open_gap", ogap, D1); put("d1_ret_minus_gap", r1 - ogap, D1)
    put("d1_clv", clv, D1); put("d1_upper_shadow", ush, D1); put("d1_lower_shadow", lsh, D1)
    put("d1_amp_day", amp_day_v, D1); put("d1_amp_5d", amp_5d_v, D1)
    put("d1_bias_ma5", ac_v / np.maximum(m5_v, 1e-6) - 1.0, D1)
    put("d1_bias_ma10", ac_v / np.maximum(m10_v, 1e-6) - 1.0, D1)
    put("d1_bias_ma20", ac_v / np.maximum(m20, 1e-6) - 1.0, D1)
    put("d1_bias_ma60", ac_v / np.maximum(m60, 1e-6) - 1.0, D1)
    put("d1_ma20_gt_ma60", (m20 > m60).astype(np.float32), D1)
    put("d1_ma20_sl5", ma20_sl5_v, D1)
    put("d1_pos20", _pos_v(hi20_v, lo20_v), D1); put("d1_pos60", _pos_v(hi60_v, lo60_v), D1)
    put("d1_pos120", _pos_v(hi120_v, lo120_v), D1); put("d1_pos180", pos180, D1)
    put("d1_brk180", brk180, D1); put("d1_pos750", _pos_v(hi750_v, lo750_v), D1)
    put("d1_dd20", ac_v / np.maximum(hi20_v, 1e-6) - 1.0, D1)
    put("d1_dd60", dd60_v, D1); put("d1_dd120", dd120, D1)
    put("d1_dsh120", dsh120, D1)
    put("d1_wash_bell", np.exp(-((dsh120 - 42.0) / 18.0) ** 2) * (1.0 - np.clip((pos180 - 0.72) / 0.28, 0.0, 1.0)), D1)
    put("d1_vwap_s20", vwap_s20_v, D1)
    put("d1_close_raw", hub["close_raw"][ti_a, j_a], D1)
    put("d1_fmv_yi", fmv, D1); put("d1_log_fmv", np.log1p(np.maximum(fmv, 0.0)), D1)
    put("d1_amt_yi", amt_yi, D1); put("d1_amt20_yi", amt20, D1)
    put("d1_amt_vs_ma5", hub["amt"][ti_a, j_a] / np.maximum(amt_ma5_v, 1.0), D1)
    put("d1_amt_vs_ma20", amt_yi / np.maximum(amt20, 0.01), D1)
    put("d1_amt20v60", amt20 / np.maximum(amt60_v, 0.01), D1)
    put("d1_vol_prev_ratio", hub["vol"][ti_a, j_a] / np.maximum(vol_prev_v, 1.0), D1)
    put("d1_vol_ma20_ratio", hub["vol"][ti_a, j_a] / np.maximum(vol_ma20_prev_v, 1.0), D1)
    put("d1_vol_compress", vol_compress_v, D1)
    put("d1_turn_pct", turn, D1)

    # Top-10 Floating Shareholder Lockup (non-fund chip lockup)
    lock10 = np.full(n_rows, 45.0, dtype=np.float32)
    holders = alt["holders"]
    for i in range(n_rows):
        hl = holders.get(str(codes_arr[i]))
        if not hl:
            continue
        dt_i = str(dates_arr[i])
        best_v = None
        for nd, lv in hl:
            if nd < dt_i:
                best_v = lv
            else:
                break
        if best_v is not None:
            lock10[i] = float(np.clip(best_v, 0.0, 95.0))
    rfmv = fmv * (1.0 - lock10 / 100.0)
    rturn = np.where(rfmv > 0.1, amt_yi / rfmv * 100.0, turn)
    amtr20_v = amt_yi / np.maximum(amt20, 0.01)
    clx_mine = (pos180 >= 0.70) & (amtr20_v >= 2.2) & (ush >= 0.35) & (r1 < 0.0)
    put("d1_lock10_merged", lock10, D1)
    put("d1_real_free_mcap", rfmv, D1)
    put("d1_real_turn", rturn, D1)
    put("d1_clx_mine", clx_mine.astype(np.float32), D1)

    # ---------- D2: Abnormal Volatility Room, Micro Tape & Board ID (22) ----------
    D2 = "D2_abn_room_wave"
    hr10_v = hub["hr10_pit"][ti_a, j_a]
    hr30_v = (2.00 - (ac_v / np.maximum(al30_min_v, 1e-6) - 1.0)).astype(np.float32)
    put("d2_hr10_t", hr10_v, D2); put("d2_hr30_t", hr30_v, D2)
    put("d2_hr10_min5", hr10_m5, D2); put("d2_hr10_min10", hr10_m10, D2)
    put("d2_hr10_released", hr10_v - hr10_m10, D2)
    put("d2_zt_cnt_5d", zt5_v, D2)
    put("d2_zt_cnt_20d", zt20_v, D2)
    put("d2_zt_cnt_60d", zt60_v, D2)
    put("d2_zt_streak", hub["zt_streak"][ti_a, j_a], D2)
    put("d2_turn_zt_streak", hub["turn_zt_streak"][ti_a, j_a], D2)
    put("d2_dt_cnt_10d", dt10_v, D2)
    put("d2_days_listed", hub["days_listed"][ti_a, j_a], D2)
    put("d2_is_20cm", ((hub["board_id"][j_a] == 2) | (hub["board_id"][j_a] == 3)).astype(np.float32), D2)
    put("d2_is_chinext_301", np.array([str(c).startswith("301") for c in codes_arr], np.float32), D2)
    put("d2_is_star_688", np.array([str(c).startswith(("688", "689")) for c in codes_arr], np.float32), D2)
    put("d2_is_board_601", np.array([str(c).startswith("601") for c in codes_arr], np.float32), D2)
    put("d2_is_board_000", np.array([str(c).startswith("000") for c in codes_arr], np.float32), D2)
    put("d2_is_board_603", np.array([str(c).startswith("603") for c in codes_arr], np.float32), D2)

    seal_min = np.full(n_rows, 900.0, dtype=np.float32)
    ob_cnt = np.zeros(n_rows, dtype=np.float32)
    seal_ratio = np.zeros(n_rows, dtype=np.float32)
    seal_fmv = np.zeros(n_rows, dtype=np.float32)
    zt_map = alt["zt_tape_map"]
    for i in range(n_rows):
        t_i, j_i = int(ti_a[i]), int(j_a[i])
        for u in range(t_i, max(-1, t_i - 10), -1):
            rec = zt_map.get((u, j_i))
            if rec is not None:
                if np.isfinite(rec[0]):
                    seal_min[i] = rec[0]
                ob_cnt[i] = float(rec[1])
                sa_yi = rec[2] / 1e8
                seal_ratio[i] = sa_yi / max(float(amt_yi[i]), 0.1)
                seal_fmv[i] = sa_yi / max(float(rfmv[i]), 1.0)
                break
    put("d2_last_zt_seal_min", seal_min, D2)
    put("d2_last_zt_early_seal", (seal_min <= 585.0).astype(np.float32), D2)
    put("d2_last_zt_open_cnt", ob_cnt, D2)
    put("d2_last_zt_seal_ratio", seal_ratio, D2)
    put("d2_last_zt_seal_fmv", seal_fmv, D2)

    # ---------- D3: LHB Youzi/Inst/Lhasa & Margin Flow (18) ----------
    D3 = "D3_lhb_youzi_inst"
    lhb_days10 = np.zeros(n_rows, np.float32); lhb_lhasa10 = np.zeros(n_rows, np.float32)
    lhb_topyz10 = np.zeros(n_rows, np.float32); lhb_surf10 = np.zeros(n_rows, np.float32)
    lhb_qsell10 = np.zeros(n_rows, np.float32); lhb_orgs10 = np.zeros(n_rows, np.float32)
    lhb_orgb10 = np.zeros(n_rows, np.float32); lhb_lhasa3 = np.zeros(n_rows, np.float32)
    ths_cap10 = np.zeros(n_rows, np.float32); ths_org10 = np.zeros(n_rows, np.float32); ths_ico10 = np.zeros(n_rows, np.float32)
    mg_rzyezb = np.zeros(n_rows, np.float32); mg_rzjme = np.zeros(n_rows, np.float32); mg_elig = np.zeros(n_rows, np.float32)

    lhb_by_c, ths_by_c, mg_by_c = alt["lhb_by_c"], alt["ths_by_c"], alt["mg_by_c"]
    dates_i32 = np.array([int(str(d)[:4] + str(d)[5:7] + str(d)[8:10]) for d in dates], dtype=np.int32)
    for i in range(n_rows):
        c6 = str(codes_arr[i])
        t_i = int(ti_a[i])
        dt_hi = str(dates[t_i])          # strictly < dt_hi for EOD!
        dt_lo10 = str(dates[max(0, t_i - 10)])
        dt_lo3 = str(dates[max(0, t_i - 3)])
        lt = lhb_by_c.get(c6)
        if lt is not None:
            i0 = bisect.bisect_left(lt[0], dt_lo10)
            i1 = bisect.bisect_left(lt[0], dt_hi)
            if i1 > i0:
                lhb_days10[i] = float(i1 - i0)
                lhb_lhasa10[i] = float(np.max(lt[1][i0:i1]))
                lhb_topyz10[i] = float(np.max(lt[2][i0:i1]))
                lhb_surf10[i] = float(np.max(lt[3][i0:i1]))
                lhb_qsell10[i] = float(np.max(lt[4][i0:i1]))
                lhb_orgs10[i] = float(np.max(lt[5][i0:i1]))
                lhb_orgb10[i] = float(np.max(lt[6][i0:i1]))
            j0 = bisect.bisect_left(lt[0], dt_lo3)
            if i1 > j0:
                lhb_lhasa3[i] = float(np.max(lt[1][j0:i1]))
        tt = ths_by_c.get(c6)
        if tt is not None:
            i0 = bisect.bisect_left(tt[0], dt_lo10)
            i1 = bisect.bisect_left(tt[0], dt_hi)
            if i1 > i0:
                ths_cap10[i] = float(np.sum(tt[1][i0:i1])) / 1e4
                ths_org10[i] = float(np.sum(tt[2][i0:i1])) / 1e4
                ths_ico10[i] = float(np.sum(tt[3][i0:i1]))
        mt = mg_by_c.get(c6)
        if mt is not None:
            idx_m = int(np.searchsorted(mt[0], dates_i32[t_i], side="right")) - 1
            if idx_m >= 0:
                mg_elig[i] = 1.0
                mg_rzyezb[i] = float(mt[1][idx_m])
                mg_rzjme[i] = float(mt[2][idx_m]) / max(float(amt_yi[i]) * 1e8, 1.0)

    put("d3_lhb_days_10d", lhb_days10, D3); put("d3_lhasa_max_10d", lhb_lhasa10, D3)
    put("d3_lhasa_max_3d", lhb_lhasa3, D3); put("d3_top_yz_10d", lhb_topyz10, D3)
    put("d3_day_surf_10d", lhb_surf10, D3); put("d3_quant_sell_10d", lhb_qsell10, D3)
    put("d3_org_sell2k_10d", lhb_orgs10, D3); put("d3_org_buy_10d", lhb_orgb10, D3)
    put("d3_ths_cap_in_10d", ths_cap10, D3); put("d3_ths_org_in_10d", ths_org10, D3)
    put("d3_ths_icons_10d", ths_ico10, D3)
    put("d3_lhb_clean_inst", ((lhb_orgb10 > 0) & (lhb_lhasa10 < 0.12)).astype(np.float32), D3)
    put("d3_lhb_surf_trap", ((lhb_surf10 > 0.5) | (lhb_lhasa10 >= 0.25)).astype(np.float32), D3)
    put("d3_margin_elig", mg_elig, D3); put("d3_margin_rzyezb_pct", mg_rzyezb, D3)
    put("d3_margin_rzjme_vs_amt", mg_rzjme, D3)

    # ---------- D4: V3.3 C_sec_lead Two-Stage Sector Lead (19) ----------
    D4 = "D4_v33_c_sec_lead"
    s2_id = sw2[ti_a, j_a].astype(np.int32)
    s1_id = sw1[ti_a, j_a].astype(np.int32)
    ok2 = (s2_id >= 0) & (s2_id < K2) & (s2_id != unk2)
    cs2 = np.clip(s2_id, 0, K2 - 1)

    def _m2(mat: np.ndarray, dv: float = 0.0) -> np.ndarray:
        return np.where(ok2, mat[ti_a, cs2], dv)

    c_sec_sc = _m2(hub["c_sec_score"], -20.0)
    c_sec_rk = _m2(hub["c_sec_rank"], 99.0)
    sw2_r1_v = _m2(hub["sw2_r1"], 0.0); sw2_r5_v = _m2(hub["sw2_r5"], 0.0); sw2_r20_v = _m2(hub["sw2_r20"], 0.0)
    # Intra-sector 20d/60d rank for candidate dates
    intra_r20 = np.full(n_rows, 0.5, dtype=np.float32)
    intra_r60 = np.full(n_rows, 0.5, dtype=np.float32)
    sw2_mem_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for t_u, s_u in set(zip(ti_a.tolist(), s2_id.tolist())):
        if 0 <= s_u < K2 and s_u != unk2:
            ms = np.flatnonzero(hub["ht"][t_u] & (~hub["is_st"][t_u]) & (sw2[t_u] == s_u) & (hub["days_listed"][t_u] >= 20))
            if len(ms) >= 3:
                if t_u >= 20:
                    p20 = ac[t_u - 20, ms]
                    r20_m = np.where((p20 > 0) & np.isfinite(p20), ac[t_u, ms] / np.maximum(p20, 1e-6) - 1.0, np.nan)
                else:
                    r20_m = np.full(len(ms), np.nan, dtype=np.float32)
                if t_u >= 60:
                    p60 = ac[t_u - 60, ms]
                    r60_m = np.where((p60 > 0) & np.isfinite(p60), ac[t_u, ms] / np.maximum(p60, 1e-6) - 1.0, np.nan)
                else:
                    r60_m = np.full(len(ms), np.nan, dtype=np.float32)
                sw2_mem_cache[(t_u, s_u)] = (r20_m, r60_m)
    r20_arr = r20_v
    r60_arr = r60_v
    for i in range(n_rows):
        mc = sw2_mem_cache.get((int(ti_a[i]), int(s2_id[i])))
        if mc is not None:
            if np.isfinite(r20_arr[i]):
                f20 = mc[0][np.isfinite(mc[0])]
                if len(f20) >= 3:
                    intra_r20[i] = float(np.mean(f20 <= r20_arr[i]))
            if np.isfinite(r60_arr[i]):
                f60 = mc[1][np.isfinite(mc[1])]
                if len(f60) >= 3:
                    intra_r60[i] = float(np.mean(f60 <= r60_arr[i]))

    put("d4_c_sec_score", c_sec_sc, D4); put("d4_c_sec_rank", c_sec_rk, D4)
    put("d4_c_sec_top2", ((c_sec_rk <= 2) & (c_sec_sc >= 14)).astype(np.float32), D4)
    put("d4_c_sec_top5", (c_sec_rk <= 5).astype(np.float32), D4)
    put("d4_sw2_dd120", _m2(hub["sw2_dd120"], 0.0), D4)
    put("d4_sw2_r1", sw2_r1_v, D4); put("d4_sw2_r3", _m2(hub["sw2_r3"], 0.0), D4)
    put("d4_sw2_r5", sw2_r5_v, D4); put("d4_sw2_r20", sw2_r20_v, D4)
    put("d4_sw2_zt_today", _m2(hub["sw2_zt"], 0.0), D4); put("d4_sw2_zt5", _m2(hub["sw2_zt5"], 0.0), D4)
    put("d4_sw2_amt_sh5", _m2(hub["sw2_sh5"], 0.0), D4)
    put("d4_sw2_rank_r5", _m2(hub["sw2_rank_r5"], 999.0), D4)
    put("d4_sw2_rank_r20", _m2(hub["sw2_rank_r20"], 999.0), D4)
    put("d4_sw2_t5_rk20", _m2(hub["sw2_t5_rk20"], 999.0), D4)
    put("d4_intra_sw2_r20", intra_r20, D4); put("d4_intra_sw2_r60", intra_r60, D4)
    put("d4_r1_ex_sw2", r1 - sw2_r1_v, D4); put("d4_r5_ex_sw2", r5_v - sw2_r5_v, D4)
    put("d4_r20_ex_sw2", r20_arr - sw2_r20_v, D4)

    # ---------- D5: V3.3 SW2 3-Layer Institutional Heat (13) ----------
    D5 = "D5_v33_sw2_3layer_heat"
    ht_d = hub["heat"]
    inst3_v = _m2(ht_d["k_inst3_t1"], 0.0)
    ret_pct_v = _m2(ht_d["k_ret_pct_t1"], 0.5)
    put("d5_inst3_t1", inst3_v, D5); put("d5_br_z60_t1", _m2(ht_d["k_br_z60_t1"], 0.0), D5)
    put("d5_retail_pct_t1", ret_pct_v, D5); put("d5_gold_1d_t1", _m2(ht_d["k_gold_1d_t1"], 0.0), D5)
    put("d5_gold_20d_t1", _m2(ht_d["k_gold_20d_t1"], 0.0), D5); put("d5_mainline_z120", _m2(ht_d["k_ml_z120"], 0.0), D5)
    put("d5_top3_streak_t1", _m2(ht_d["k_strk_t1"], 0.0), D5); put("d5_flash_sh5_t1", _m2(ht_d["k_flash_5d_t1"], 0.0), D5)
    put("d5_ir_sh5", _m2(ht_d["k_ir_5d"], 0.0), D5); put("d5_inst_lead_z_t1", _m2(ht_d["k_inst_lead_z_t1"], 0.0), D5)
    put("d5_heat_z20", _m2(ht_d["k_heat_z20"], 0.0), D5)
    put("d5_heat_z20_cs", _cs_pct_day(cols["d5_heat_z20"], dates_arr), D5)
    put("d5_inst_lead_cs", _cs_pct_day(cols["d5_inst_lead_z_t1"], dates_arr), D5)

    # ---------- D6: V3.3 US Supply Chain Mapping + S5a + ETF (16) ----------
    D6 = "D6_v33_us_chain_s5a"
    us_pkg = hub["us_pkg"]
    sw2_cid = hub["us_s4_sw2_cid"][cs2]
    sw1_cid = hub["us_s4_sw1_cid"][np.clip(s1_id, 0, len(sw1_names) - 1)]
    cid_v = np.where(ok2 & (sw2_cid >= 0), sw2_cid, sw1_cid)
    has_us = (cid_v >= 0).astype(np.float32)
    ccid = np.clip(cid_v, 0, 6)
    us_r20 = np.where(cid_v >= 0, us_pkg["us_s4_r20"][ti_a, ccid], 0.0)
    us_r60 = np.where(cid_v >= 0, us_pkg["us_s4_r60"][ti_a, ccid], 0.0)
    us_ex20 = np.where(cid_v >= 0, us_pkg["us_s4_ex20"][ti_a, ccid], 0.0)
    bid = hub["us_b_sw1"][np.clip(s1_id, 0, len(sw1_names) - 1)]
    us_b_r20 = np.where(bid >= 0, us_pkg["us_basket_r20"][ti_a, np.clip(bid, 0, len(us_pkg["us_basket_names"]) - 1)], 0.0)

    put("d6_s5a_strict", hub["s5a_strict"][ti_a, j_a].astype(np.float32), D6)
    put("d6_reig_ratio", reig_v, D6)
    put("d6_mr75_r20", r20_prev75_v, D6)
    put("d6_us_has_chain", has_us, D6)
    put("d6_us_chain_r5", np.where(cid_v >= 0, us_pkg["us_s4_r5"][ti_a, ccid], 0.0), D6)
    put("d6_us_chain_r20", us_r20, D6); put("d6_us_chain_r60", us_r60, D6); put("d6_us_chain_ex20", us_ex20, D6)
    put("d6_us_scissor_20d", us_r20 - np.nan_to_num(r20_arr, 0.0), D6)
    put("d6_us_scissor_60d", us_r60 - np.nan_to_num(r60_arr, 0.0), D6)
    put("d6_us_basket_r20", us_b_r20, D6); put("d6_us_basket_scissor", us_b_r20 - np.nan_to_num(r20_arr, 0.0), D6)

    etf_r1 = np.zeros(n_rows, np.float32); etf_r5 = np.zeros(n_rows, np.float32)
    t1o_etf_gap = np.zeros(n_rows, np.float32); t1o_etf_ex1k = np.zeros(n_rows, np.float32)
    etf_map = alt["etf_map"]
    for i in range(n_rows):
        s2nm = sw2_names[int(s2_id[i])] if ok2[i] else ""
        ec = SW2_TO_ETF.get(s2nm, "512100")
        v0 = etf_map.get((str(dates_arr[i]), ec))
        if v0 is not None:
            etf_r1[i], etf_r5[i] = v0[0], v0[1]
        if int(ti_a[i]) + 1 < T:
            v1 = etf_map.get((str(dates[int(ti_a[i]) + 1]), ec))
            if v1 is not None:
                t1o_etf_gap[i], t1o_etf_ex1k[i] = v1[2], v1[3]
    put("d6_etf_prim_r1", etf_r1, D6); put("d6_etf_prim_r5", etf_r5, D6)
    put("d6_stk_vs_etf_5d", cols["d1_ret5"] - etf_r5, D6)
    put("d6_etf22_amt_spike", hub["macro"]["etf22_amt_spike"][ti_a], D6)

    # ---------- D7: Filtered KPL & Theme Dragon Synergy (26) ----------
    D7 = "D7_kpl_theme_dragon"
    stk_elo_5d_v = _idx_u(pd.DataFrame(alt["stk_elo"][:, uniq_j]).rolling(5, min_periods=1).max().to_numpy(np.float32))
    stk_rk_5d_v = _idx_u(pd.DataFrame(alt["stk_kpl_rk"][:, uniq_j]).rolling(5, min_periods=1).min().to_numpy(np.int16))
    put("d7_kpl_elo", alt["stk_elo"][ti_a, j_a], D7)
    put("d7_kpl_elo_5d", stk_elo_5d_v, D7)
    put("d7_kpl_rk", alt["stk_kpl_rk"][ti_a, j_a], D7)
    put("d7_kpl_rk_5d", stk_rk_5d_v, D7)
    put("d7_kpl_in5d", alt["kpl_in_5d"][ti_a, j_a], D7)
    put("d7_kpl_in20d", alt["kpl_in_20d"][ti_a, j_a], D7)
    put("d7_kpl_dying_pulse", alt["stk_dying_pulse"][ti_a, j_a], D7)

    fa20 = np.zeros(n_rows, np.float32); em20 = np.zeros(n_rows, np.float32)
    th_cnt_l = np.zeros(n_rows, np.float32)
    th_r1 = np.zeros(n_rows, np.float32); th_r5 = np.zeros(n_rows, np.float32)
    th_rk1 = np.full(n_rows, 0.5, np.float32); th_rk5 = np.full(n_rows, 0.5, np.float32)
    th_zt1 = np.zeros(n_rows, np.float32); th_zt3 = np.zeros(n_rows, np.float32); th_zt5 = np.zeros(n_rows, np.float32)
    th_hdays = np.zeros(n_rows, np.float32); th_hstrk = np.zeros(n_rows, np.float32)
    th_20sh = np.zeros(n_rows, np.float32); th_c20p = np.zeros(n_rows, np.float32); th_bjp = np.zeros(n_rows, np.float32)
    th_dstr = np.zeros(n_rows, np.float32); th_dr10 = np.zeros(n_rows, np.float32)
    th_dhr = np.full(n_rows, 1.0, np.float32); th_dw2 = np.zeros(n_rows, np.float32)
    best_th_names = [""] * n_rows

    av_ti_mat = alt["theme_avail_ti"]
    for i in range(n_rows):
        t_i, j_i = int(ti_a[i]), int(j_a[i])
        fa_arr = alt["kpl_fa_ti_by_j"].get(j_i)
        if fa_arr is not None:
            fa20[i] = float(bisect.bisect_right(fa_arr, t_i) - bisect.bisect_left(fa_arr, t_i - 20))
        em_arr = alt["kpl_em_ti_by_j"].get(j_i)
        if em_arr is not None:
            em20[i] = float(bisect.bisect_right(em_arr, t_i) - bisect.bisect_left(em_arr, t_i - 20))
        lks = np.flatnonzero(av_ti_mat[j_i] <= t_i)
        th_cnt_l[i] = float(len(lks))
        if len(lks) > 0:
            scs = alt["th_rk_r5"][t_i, lks] * 2.0 + alt["th_rk_r1"][t_i, lks] * 1.5 + alt["th_zt_3d"][t_i, lks] * 0.25 + alt["th_dragon_streak"][t_i, lks] * 0.4
            bk = int(lks[int(np.argmax(scs))])
            best_th_names[i] = alt["themes"][bk]
            th_r1[i] = float(alt["th_ew_r1"][t_i, bk]) if np.isfinite(alt["th_ew_r1"][t_i, bk]) else 0.0
            th_r5[i] = float(alt["th_ew_r5"][t_i, bk]) if np.isfinite(alt["th_ew_r5"][t_i, bk]) else 0.0
            th_rk1[i] = float(alt["th_rk_r1"][t_i, bk]); th_rk5[i] = float(alt["th_rk_r5"][t_i, bk])
            th_zt1[i] = float(alt["th_zt_cnt"][t_i, bk]); th_zt3[i] = float(alt["th_zt_3d"][t_i, bk]); th_zt5[i] = float(alt["th_zt_5d"][t_i, bk])
            th_hdays[i] = float(alt["th_hot_days_5d"][t_i, bk]); th_hstrk[i] = float(alt["th_hot_streak"][t_i, bk])
            th_20sh[i] = float(alt["th_20cm_share"][t_i, bk]); th_c20p[i] = float(alt["th_c20_peer_zt"][t_i, bk]); th_bjp[i] = float(alt["th_bj_peer_up"][t_i, bk])
            th_dstr[i] = float(alt["th_dragon_streak"][t_i, bk]); th_dr10[i] = float(alt["th_dragon_r10"][t_i, bk])
            th_dhr[i] = float(alt["th_dragon_min_hr10"][t_i, bk]); th_dw2[i] = float(alt["th_dragon_wave2"][t_i, bk])

    put("d7_kpl_first_add_20d", fa20, D7); put("d7_kpl_em_add_20d", em20, D7)
    put("d7_th_n_linked", th_cnt_l, D7); put("d7_th_ew_r1", th_r1, D7); put("d7_th_ew_r5", th_r5, D7)
    put("d7_th_rk_r1", th_rk1, D7); put("d7_th_rk_r5", th_rk5, D7)
    put("d7_th_zt_1d", th_zt1, D7); put("d7_th_zt_3d", th_zt3, D7); put("d7_th_zt_5d", th_zt5, D7)
    put("d7_th_hot_days_5d", th_hdays, D7); put("d7_th_hot_streak", th_hstrk, D7)
    put("d7_th_20cm_share", th_20sh, D7); put("d7_th_c20_peer_zt", th_c20p, D7); put("d7_th_bj_peer_up", th_bjp, D7)
    put("d7_th_dragon_streak", th_dstr, D7); put("d7_th_dragon_r10", th_dr10, D7)
    put("d7_th_dragon_min_hr10", th_dhr, D7); put("d7_th_dragon_wave2", th_dw2, D7)
    put("d7_lag_vs_th5", r5_prev - th_r5, D7); put("d7_lag_vs_dragon10", r10_prev - th_dr10, D7)

    # ---------- D8: Denial-Stripped IR QA, Non-Fin Notices, CS Community & PIT Names (26) ----------
    D8 = "D8_ir_notice_alt_cs"
    dt_s = pd.to_datetime(pd.Series(dates_arr))
    s7 = (dt_s - pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d").to_numpy()
    s30 = (dt_s - pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d").to_numpy()
    s90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()

    irp7 = np.zeros(n_rows, np.float32); irp30 = np.zeros(n_rows, np.float32); ird30 = np.zeros(n_rows, np.float32); irs90 = np.zeros(n_rows, np.float32)
    cn_ord = np.zeros(n_rows, np.float32); cn_buy = np.zeros(n_rows, np.float32); cn_ma = np.zeros(n_rows, np.float32)
    cn_tech = np.zeros(n_rows, np.float32); cn_red = np.zeros(n_rows, np.float32); cn_law = np.zeros(n_rows, np.float32)
    xq1 = np.zeros(n_rows, np.float32); xq5 = np.zeros(n_rows, np.float32); gb5 = np.zeros(n_rows, np.float32); tgb5 = np.zeros(n_rows, np.float32)
    nm_tech = np.zeros(n_rows, np.float32); nm_trad = np.zeros(n_rows, np.float32); nm_soe = np.zeros(n_rows, np.float32); nm_num = np.zeros(n_rows, np.float32)
    csrc_ht = np.zeros(n_rows, np.float32); csrc_out = np.zeros(n_rows, np.float32)

    pit_names_out = []
    for i in range(n_rows):
        c6 = str(codes_arr[i])
        t_i, j_i = int(ti_a[i]), int(j_a[i])
        cut = str(dates_arr[i]) + " 14:45:00"
        irp7[i] = _cnt_range(alt["ir_pos_dts"].get(c6), s7[i], cut)
        irp30[i] = _cnt_range(alt["ir_pos_dts"].get(c6), s30[i], cut)
        ird30[i] = _cnt_range(alt["ir_den_dts"].get(c6), s30[i], cut)
        irs90[i] = float(_cnt_range(alt["ir_surv_dts"].get(c6), s90[i], cut) > 0)
        cn_ord[i] = _cnt_range(alt["cn_ord"].get(c6), s30[i], cut)
        cn_buy[i] = _cnt_range(alt["cn_buy"].get(c6), s90[i], cut)
        cn_ma[i] = _cnt_range(alt["cn_ma"].get(c6), s90[i], cut)
        cn_tech[i] = _cnt_range(alt["cn_tech"].get(c6), s90[i], cut)
        cn_red[i] = _cnt_range(alt["cn_red"].get(c6), s90[i], cut)
        cn_law[i] = _cnt_range(alt["cn_law"].get(c6), s90[i], cut)

        xq1[i] = float(alt["xq_mat"][t_i, j_i])
        lo_u = max(0, t_i - 4)
        xq5[i] = float(np.sum(alt["xq_mat"][lo_u : t_i + 1, j_i]))
        gb5[i] = float(np.sum(alt["gb_mat"][lo_u : t_i + 1, j_i]))
        tgb5[i] = float(np.sum(alt["tgb_mat"][lo_u : t_i + 1, j_i]))

        nm = get_pit_name(alt, t_i, j_i, fallback=c6)
        pit_names_out.append(nm)
        nm_tech[i] = float(bool(RE_NAME_TECH.search(nm)))
        nm_trad[i] = float(bool(RE_NAME_TRAD.search(nm)))
        nm_soe[i] = float(bool(RE_NAME_SOE.search(nm)))
        nm_num[i] = float(bool(RE_NAME_NUM.search(nm)))
        cs3 = str(hub["csrc_names"][int(hub["csrc_id"][t_i, j_i])])
        csrc_ht[i] = float(cs3.startswith(alt["csrc_hardtech"]))
        csrc_out[i] = float(cs3.startswith(alt["csrc_outsider"]))

    xq_cs1 = _cs_pct_day(xq1, dates_arr); xq_cs5 = _cs_pct_day(xq5, dates_arr); gb_cs5 = _cs_pct_day(gb5, dates_arr)
    cn_pos_tot = cn_ord + (cn_buy > 0).astype(np.float32) + (cn_ma > 0).astype(np.float32) + (cn_tech > 0).astype(np.float32)
    put("d8_ir_pos_7d", irp7, D8); put("d8_ir_pos_30d", irp30, D8); put("d8_ir_denial_30d", ird30, D8)
    put("d8_ir_pos_ratio_30d", (irp30 + 0.5) / (irp30 + ird30 + 1.0), D8); put("d8_ir_survey_90d", irs90, D8)
    put("d8_cn_order_30d", cn_ord, D8); put("d8_cn_buyback_90d", cn_buy, D8); put("d8_cn_ma_90d", cn_ma, D8)
    put("d8_cn_tech_90d", cn_tech, D8); put("d8_cn_reduce_90d", cn_red, D8); put("d8_cn_law_90d", cn_law, D8)
    put("d8_cn_net_catalyst", cn_pos_tot - 2.0 * (cn_red + cn_law), D8)
    put("d8_xq_cs_1d", xq_cs1, D8); put("d8_xq_cs_5d", xq_cs5, D8); put("d8_gb_cs_5d", gb_cs5, D8)
    put("d8_tgb_jygs_5d", tgb5, D8)
    put("d8_xq_dark_lowpos", ((xq_cs5 < 0.45) & (cols["d1_pos20"] <= 0.45)).astype(np.float32), D8)
    put("d8_xq_crowd_trap", ((xq_cs5 >= 0.80) & (turn >= 12.0)).astype(np.float32), D8)
    put("d8_csrc_hardtech", csrc_ht, D8); put("d8_csrc_outsider", csrc_out, D8)
    put("d8_name_tech", nm_tech, D8); put("d8_name_trad", nm_trad, D8); put("d8_name_soe", nm_soe, D8); put("d8_name_num", nm_num, D8)
    put("d8_old_monster_360d", (zt360_v >= 5).astype(np.float32), D8)
    out["pit_name"] = pit_names_out
    out["best_theme"] = best_th_names

    # ---------- D9: Market Ecology, Policy, BJ 30cm & RD051 Self Memory (27) ----------
    D9 = "D9_market_eco_cross_strat"
    mc = hub["macro"]
    wd = pd.to_datetime(pd.Series(dates_arr)).dt.weekday.to_numpy(np.int32)
    put("d9_mkt_ew_ret", hub["mkt_ew_ret"][ti_a], D9); put("d9_mkt_ew_r5", hub["mkt_ew_r5"][ti_a], D9)
    put("d9_mkt_ew_r10", hub["mkt_ew_r10"][ti_a], D9); put("d9_mkt_ew_vs_ma20", hub["mkt_ew_vs_ma20"][ti_a], D9)
    put("d9_mkt_zt_tot", hub["mkt_zt_tot"][ti_a], D9); put("d9_mkt_dt_tot", hub["mkt_dt_tot"][ti_a], D9)
    put("d9_mkt_zt20_cnt", hub["zt_20_cnt"][ti_a], D9); put("d9_mkt_zb_rate", hub["mkt_zb_rate"][ti_a], D9)
    put("d9_mkt_zb20_rate", hub["zb20_rate"][ti_a], D9); put("d9_mkt_zb_3d", hub["mkt_zb_3d"][ti_a], D9)
    put("d9_mkt_amt_5v20", hub["mkt_amt_5v20"][ti_a], D9); put("d9_mkt_amt_vs_20d", hub["mkt_amt_vs_20d"][ti_a], D9)
    put("d9_mkt_max_streak", hub["mkt_max_streak"][ti_a], D9); put("d9_mkt_b2plus", hub["mkt_b2plus_cnt"][ti_a], D9)
    put("d9_yest_zt20_wr", hub["yest_zt20_wr"][ti_a], D9); put("d9_yest_zt20_prem", hub["yest_zt20_open_prem"][ti_a], D9)
    put("d9_hb2_promo", hub["hb2_promo"][ti_a], D9); put("d9_duanban_damian", hub["duanban_damian"][ti_a], D9)
    put("d9_hb4_repack_10d", hub["hb4_repack_10d"][ti_a], D9); put("d9_rd049_y_eco", hub["rd049_y_eco"][ti_a], D9)
    put("d9_bj_ew_r5", hub["bj_ew_r5"][ti_a], D9); put("d9_bj_ew_r20", hub["bj_ew_r20"][ti_a], D9)
    put("d9_chinext_vs_ma20", mc["chinext_vs_ma20"][ti_a], D9); put("d9_csi1000_dd20", mc["csi1000_dd20"][ti_a], D9)
    put("d9_v33_policy_sc", mc["v3_score_eod"][ti_a], D9); put("d9_w1b_rescue_5d", mc["llm_is_rescue_5d"][ti_a], D9)
    put("d9_w1b_crackdown", mc["llm_is_crackdown_1d"][ti_a], D9); put("d9_weekday_mon", (wd == 0).astype(np.float32), D9)

    # RD051 strictly <= ti - 2
    rd51_n = np.zeros(n_rows, np.float32); rd51_eb = np.zeros(n_rows, np.float32); rd51_wr = np.full(n_rows, 0.5, np.float32)
    for i in range(n_rows):
        t_i, j_i = int(ti_a[i]), int(j_a[i])
        za = stk_zt_tis[j_i]
        zh = za[za <= t_i - 2]
        rd51_n[i] = float(len(zh))
        if len(zh) > 0:
            n1r = ac[zh + 1, j_i] / np.maximum(ac[zh, j_i], 1e-6) - 1.0
            n1r = n1r[np.isfinite(n1r)]
            if len(n1r) > 0:
                m_r = float(np.mean(n1r))
                rd51_eb[i] = float((len(n1r) * m_r) / (len(n1r) + 5.0))
                rd51_wr[i] = float(np.mean(n1r > 0.0))
    put("d9_rd51_zt_n", rd51_n, D9); put("d9_rd51_zt_eb", rd51_eb, D9); put("d9_rd51_zt_wr", rd51_wr, D9)

    # ---------- D10: Nonlinear Bells, Reverse Vectors, CS Ranks & Cross-Strategy Interactions (60+) ----------
    D10 = "D10_nonlin_ortho_inter"
    g = lambda k: cols[k].astype(np.float64)
    put("d10_ret_per_turn_x_clv", (g("d1_ret1") / np.maximum(g("d1_turn_pct"), 0.5)) * g("d1_clv"), D10)
    put("d10_ret_per_rturn_x_clv", (g("d1_ret1") / np.maximum(g("d1_real_turn"), 0.5)) * g("d1_clv"), D10)
    put("d10_anti_crowd_acc_smallrfm", (1.0 - g("d8_xq_cs_5d")) * np.clip(1.0 + g("d1_ret1") * 3.0, 0.0, 2.0) / (1.0 + g("d1_real_free_mcap") / 25.0), D10)
    put("d10_csec_wash_x_inst3", np.clip(-g("d4_sw2_dd120"), 0.0, 0.5) * np.clip(g("d5_inst3_t1") + 1.0, 0.0, 3.0), D10)
    put("d10_us_scissor_x_lowpos", np.clip(g("d6_us_scissor_20d"), -0.3, 0.6) * (1.0 - g("d1_pos180")), D10)
    put("d10_kpl_elo_x_low_crowd", np.log1p(np.maximum(g("d7_kpl_elo_5d") - 95.0, 0.0)) * (1.0 - g("d8_xq_cs_5d")), D10)
    put("d10_dry_x_hr10_x_nolhasa", (1.0 / (1.0 + g("d1_real_turn") / 10.0)) * np.clip(g("d2_hr10_t"), 0.0, 0.8) * (1.0 - g("d3_lhasa_max_10d")), D10)
    put("d10_th_hot_x_lag_x_small", np.clip(g("d7_th_rk_r5"), 0.0, 1.0) * np.clip(-g("d7_lag_vs_th5"), -0.2, 0.4) / (1.0 + g("d1_fmv_yi") / 30.0), D10)
    put("d10_s5a_x_highpos_trap", g("d6_s5a_strict") * (g("d1_pos180") >= 0.65).astype(np.float64), D10)
    put("d10_dying_x_chase_trap", g("d7_kpl_dying_pulse") * (g("d1_r5_prev") > 0.08).astype(np.float64), D10)
    put("d10_ir_confirm_x_csec", (g("d8_ir_pos_ratio_30d") - 0.5) * (1.0 / (1.0 + g("d4_c_sec_rank") / 10.0)), D10)
    put("d10_lock_x_zb_ok", (g("d1_lock10_merged") / 100.0) * np.clip(1.0 - g("d9_mkt_zb_rate") / 0.5, 0.0, 1.0), D10)
    put("d10_c20peer_x_lag5", g("d7_th_c20_peer_zt") * np.clip(-g("d1_r5_prev"), -0.3, 0.3), D10)
    put("d10_bjpeer_x_lag5", g("d7_th_bj_peer_up") * np.clip(-g("d1_r5_prev"), -0.3, 0.3), D10)
    put("d10_intra_lag_x_sw2_strong", (1.0 - g("d4_intra_sw2_r20")) * np.clip(1.0 / (1.0 + g("d4_sw2_rank_r20") / 15.0), 0.0, 1.0), D10)
    put("d10_gold_sw2_x_low_retail", g("d5_gold_20d_t1") * (1.0 - g("d5_retail_pct_t1")), D10)

    # Reverse & Bell vectors
    for col_n in ("d1_real_turn", "d1_pos180", "d1_pos750", "d1_r5_prev", "d1_r10_prev", "d1_bias_ma20", "d1_upper_shadow", "d3_lhasa_max_10d", "d4_c_sec_rank", "d9_mkt_zb_rate", "d7_kpl_rk_5d", "d8_xq_cs_5d", "d9_bj_ew_r20", "d4_intra_sw2_r20"):
        put(f"d10_neg_{col_n}", -g(col_n), D10)

    for col_n, mu, sig, tag in [
        ("d1_real_turn", 10.0, 6.0, "rturn10"),
        ("d1_turn_pct", 5.5, 3.5, "turn5p5"),
        ("d1_pos180", 0.55, 0.22, "pos180_55"),
        ("d1_dsh120", 38.0, 18.0, "dsh120_38"),
        ("d4_sw2_dd120", -0.20, 0.10, "sw2dd_20"),
        ("d2_hr10_t", 0.30, 0.15, "hr10_30"),
        ("d1_clv", 0.78, 0.18, "clv_78"),
        ("d1_fmv_yi", 25.0, 18.0, "fmv_25"),
        ("d1_lock10_merged", 52.0, 20.0, "lock_52"),
        ("d9_mkt_zb_rate", 0.22, 0.10, "zb_22"),
    ]:
        put(f"d10_bell_{tag}", np.exp(-((g(col_n) - mu) / sig) ** 2), D10)

    # Within-day CS rank vectors
    for col_n in ("d1_real_turn", "d1_real_free_mcap", "d1_pos180", "d4_c_sec_score", "d5_inst3_t1", "d6_us_scissor_20d", "d7_kpl_elo_5d", "d7_th_rk_r5", "d10_ret_per_turn_x_clv", "d10_anti_crowd_acc_smallrfm", "d2_hr10_t", "d8_ir_pos_ratio_30d", "d8_cn_net_catalyst", "d9_rd51_zt_eb"):
        put(f"d10_csrk_{col_n}", _cs_pct_day(g(col_n), dates_arr), D10)

    # Explicit T+1 09:25 Open-Only features (strictly prefixed `t1o_`)
    ti_p1 = np.minimum(ti_a + 1, T - 1)
    can_t1o = (ti_a + 1 < T) & hub["buyable_open"][ti_p1, j_a]
    gap_t1 = np.where(can_t1o & (ac_v > 0), hub["ao"][ti_p1, j_a] / np.maximum(ac_v, 1e-6) - 1.0, np.nan)
    put("t1o_can_buy", can_t1o.astype(np.float32), D10, "T+1 09:25 buyable open flag")
    put("t1o_gap_pct", np.nan_to_num(gap_t1, nan=0.0), D10, "T+1 09:25 open gap vs T close")
    put("t1o_etf_gap", t1o_etf_gap, D10, "T+1 09:25 primary SW2 ETF open gap")
    put("t1o_etf_ex1000", t1o_etf_ex1k, D10, "T+1 09:25 ETF open excess vs CSI1000")
    put("t1o_gap_vs_etf", np.nan_to_num(gap_t1, nan=0.0) - t1o_etf_gap, D10, "T+1 09:25 stock gap minus ETF gap")

    feat_df = pd.DataFrame(cols, index=out.index)
    # Remove duplicate col names if any already in `out`
    overlap = [c for c in feat_df.columns if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    res_df = pd.concat([out, feat_df], axis=1)

    assert_zero_fin_compliance(res_df)

    cat_rows = [
        {"factor": fn, "dimension": dims[fn], "description": descs[fn], "t1o_only": int(fn.startswith("t1o_"))}
        for fn in feat_df.columns
    ]
    cat_df = pd.DataFrame(cat_rows)
    return res_df, cat_df

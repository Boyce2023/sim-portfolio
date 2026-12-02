#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_data_and_anatomy.py
1. Extract ALL eligible candidates on all 89 active S1 policy trigger days (2021-01-04 .. 2026-11-27)
   with full causal market/sector/stock drawdown-time-depth & leadership features + forward outcomes.
2. Run complete IS (2021-2024) single-factor & stratified anatomy of R1..R10, short-slump vs
   long-clearance axes, R1_us penalty audit, and top-pick counterfactuals.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"

for _p in (
    str(SIM / "backtests_astock/astock_beta_v2/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/common"),
    str(SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nofin_cache_builder as ncb  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _compute_s5a_mask_at_t(env: scd.S1CardEnv, sw2_r20_mat: np.ndarray, tc: int, amt20v60_row: np.ndarray) -> np.ndarray:
    """Exact s5a_strict mask matching _v32_sim_engine / v3_daily_pipeline at S1CardEnv index tc."""
    N = env.N
    if tc < 75:
        return np.zeros(N, dtype=bool)
    non_bj = env.non_bj
    ht_mm = np.where(np.isfinite(env.mm["raw_close"][tc - 4 : tc + 1]), True, False)  # raw_close > 0 only on trade days
    rc_win = np.asarray(env.mm["raw_close"][tc - 4 : tc + 1], dtype=np.float32)
    ht_win = np.isfinite(rc_win) & (rc_win > 0)
    r1_win = np.asarray(env.mm["ret_1d"][tc - 4 : tc + 1], dtype=np.float32)
    lim = np.full(N, 0.095, dtype=np.float32)
    lim[env.is_20cm] = 0.195
    lim[env.bt == 2] = 0.292
    lim[(~env.is_20cm) & (env.bt != 2) & np.asarray(env.mm["is_st"][tc], bool)] = 0.045
    zt_5d = np.sum(ht_win & np.isfinite(r1_win) & (r1_win >= lim[None, :]), axis=0)

    ht_t = ht_win[-1]
    buy_o = np.asarray(env.mm["buyable_open"][tc], bool)
    # Wait: buyable_open[tc] checks tc+1 open! For s5a_strict at signal day tc, we check elig on tc
    elig = (
        ht_t
        & (~np.asarray(env.mm["is_st"][tc], bool))
        & non_bj
        & (np.asarray(env.mm["days_listed"][tc], np.int32) >= 120)
        & (np.asarray(env.mm["raw_close"][tc], np.float32) >= 1.2)
        & (np.asarray(env.mm["amt20_yi"][tc], np.float32) >= 2.5)
        & (zt_5d <= 2)
    )
    amt_sl = np.asarray(env.mm["amount_yi"][tc - 3 : tc], dtype=np.float32) * np.float32(1e8)
    rc_sl = np.asarray(env.mm["raw_close"][tc - 3 : tc], dtype=np.float32)
    a3_raw = np.where(np.isfinite(rc_sl) & (rc_sl > 0) & (amt_sl > 0), amt_sl, np.nan)
    ok_a3 = np.sum(np.isfinite(a3_raw), axis=0) >= 2
    amt_3d_lag1 = np.full(N, np.nan, dtype=np.float32)
    if np.any(ok_a3):
        amt_3d_lag1[ok_a3] = np.nanmean(a3_raw[:, ok_a3], axis=0).astype(np.float32)
    reig = (np.asarray(env.mm["amount_yi"][tc], np.float32) * np.float32(1e8)) / np.maximum(amt_3d_lag1, np.float32(1.0))
    prev_ah = np.asarray(env.mm["adj_high"][tc - 1], np.float32)
    m20 = np.asarray(env.mm["ma20"][tc], np.float32)
    m20_l5 = np.asarray(env.mm["ma20"][tc - 5], np.float32)
    m60 = np.asarray(env.mm["ma60"][tc], np.float32)
    m20s = m20 - m20_l5
    ac = np.asarray(env.mm["adj_c_ff"][tc], np.float32)
    ao = np.asarray(env.mm["adj_open"][tc], np.float32)
    r1 = np.asarray(env.mm["ret_1d"][tc], np.float32)
    dd60 = np.asarray(env.mm["dd60"][tc], np.float32)
    m20_up = np.isfinite(m20) & np.isfinite(m60) & (m20 > m60) & np.isfinite(m20s) & (m20s > 0)

    # Approximate SW2 20d strength rank using sw2_r20_mat at tc
    n2 = len(env.sw2_names)
    unk2 = env.sw2_names.index("未知") if "未知" in env.sw2_names else -1
    s2_t = np.asarray(env.mm["sw_l2"][tc], np.int32)
    r20_s2 = sw2_r20_mat[tc]
    valid_s2 = np.isfinite(r20_s2) & (np.arange(n2) != unk2) & (np.asarray(env.mm["sw2_n_liq"][tc], np.int32) >= 3)
    s2_rk = np.full(n2, np.nan, dtype=np.float32)
    if valid_s2.sum() >= 5:
        s2_rk[valid_s2] = ((rankdata(r20_s2[valid_s2], method="average") - 0.5) / float(valid_s2.sum())).astype(np.float32)
    s2d20 = np.where((s2_t >= 0) & (s2_t < n2), s2_rk[np.clip(s2_t, 0, n2 - 1)], np.nan)

    e5w_pre = (
        elig
        & np.isfinite(dd60) & (dd60 <= -0.03) & (dd60 >= -0.16)
        & m20_up & (ac >= m20) & np.isfinite(prev_ah) & (ac > prev_ah) & (ac > ao)
        & np.isfinite(r1) & (r1 >= 0.03) & np.isfinite(reig) & (reig >= 1.40)
        & np.isfinite(s2d20) & (s2d20 >= 0.65)
    )
    out = np.zeros(N, dtype=bool)
    r20_hist = np.asarray(env.mm["ret_20d"][max(0, tc - 75) : max(0, tc - 7)], dtype=np.float32)
    for j in np.flatnonzero(e5w_pre).tolist():
        if env.is_gov_blocked(tc, int(j), 0):
            continue
        col = r20_hist[:, j]
        if np.sum(np.isfinite(col)) >= 10 and float(np.nanmax(col)) >= 0.20:
            out[j] = True
    return out


def extract_dataset(cutoff_date: str = "2026-11-27", use_trunc: bool = False) -> pd.DataFrame:
    t0 = time.time()
    if use_trunc:
        trunc_tmp = Path("/tmp/v32_s1_strat_trunc_cache")
        b_dir = trunc_tmp / "base"
        e_dir = trunc_tmp / "extra"
        v_dir = trunc_tmp / "v21"
        if not (v_dir / "pos_180d.npy").exists():
            ncb.build_nofin_cache(b_dir, cutoff_date=cutoff_date)
            scd.build_extra_cache(b_dir, e_dir, cutoff_date=cutoff_date)
            s1v2.ensure_pos180_cache(b_dir, e_dir, v_dir, force=True)
        pos_p = v_dir / "pos_180d.npy"
    else:
        b_dir = s1v2.BASE_CACHE_DIR
        e_dir = s1v2.EXTRA_CACHE_DIR
        pos_p = s1v2.ensure_pos180_cache(b_dir, e_dir, SIM / "backtests_astock/astock_beta_v2/s1_policy_card_v21/_cache_v21_extra")

    env = scd.S1CardEnv(b_dir, e_dir)
    pos_mm = np.load(pos_p, mmap_mode="r")
    pit = s1v2.load_pit_names(cutoff_date)

    # 1. Causal macro index series (CSI300, ChiNext, CSI1000, EW) strictly <= cutoff_date
    w1b = pd.read_parquet(
        W1B_PARQ,
        columns=["date", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close", "dmp_ew_cc_ret"],
    )
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["d"] <= cutoff_date].sort_values("d").drop_duplicates("d")
    w1b = pd.DataFrame({"d": env.dates_ev}).merge(w1b, on="d", how="left")
    c3 = w1b["dmp_csi300_close"].ffill().to_numpy(np.float64)
    chx = w1b["dmp_chinext_close"].ffill().to_numpy(np.float64)
    c1k = w1b["dmp_csi1000_close"].ffill().to_numpy(np.float64)
    ew_r1 = w1b["dmp_ew_cc_ret"].fillna(0.0).to_numpy(np.float64)
    ew_idx = np.cumprod(1.0 + ew_r1)
    del w1b

    def _series_feats(arr: np.ndarray, pfx: str) -> dict[str, np.ndarray]:
        s = pd.Series(arr)
        out = {}
        for k in (1, 5, 10, 20, 60, 120, 250):
            out[f"{pfx}_r{k}"] = (s / s.shift(k) - 1.0).to_numpy(np.float64)
        for k in (20, 60, 120, 250):
            rmax = s.rolling(k, min_periods=min(k, 20)).max()
            out[f"{pfx}_dd{k}"] = (s / rmax - 1.0).to_numpy(np.float64)
        # Days since rolling high (causal)
        dsh60 = np.full(len(arr), np.nan)
        dsh120 = np.full(len(arr), np.nan)
        dsh250 = np.full(len(arr), np.nan)
        for t in range(len(arr)):
            for w, out_a in [(60, dsh60), (120, dsh120), (250, dsh250)]:
                lo = max(0, t - w + 1)
                seg = arr[lo : t + 1]
                if np.isfinite(seg).any():
                    idx_max = int(np.nanargmax(seg))
                    out_a[t] = float((len(seg) - 1) - idx_max)
        out[f"{pfx}_dsh60"] = dsh60
        out[f"{pfx}_dsh120"] = dsh120
        out[f"{pfx}_dsh250"] = dsh250
        return out

    idx_feats = {}
    for pfx, arr in [("c3", c3), ("chx", chx), ("c1k", c1k), ("ew", ew_idx)]:
        idx_feats.update(_series_feats(arr, pfx))

    # 2. Causal SW2 index series from sw2_r1 (strictly causal per day!)
    sw2_r1 = np.asarray(env.mm["sw2_r1"], dtype=np.float64)
    T, K2 = sw2_r1.shape
    sw2_idx = np.ones((T, K2), dtype=np.float64) * 100.0
    for ti in range(1, T):
        sw2_idx[ti] = sw2_idx[ti - 1] * (1.0 + np.clip(sw2_r1[ti], -0.25, 0.25))
    sw2_df = pd.DataFrame(sw2_idx)
    sw2_ret = {}
    for k in (5, 10, 20, 60, 120, 250):
        sw2_ret[k] = (sw2_df / sw2_df.shift(k) - 1.0).to_numpy(np.float64)
    sw2_dd = {}
    sw2_pos = {}
    for k in (20, 60, 120, 250):
        rmx = sw2_df.rolling(k, min_periods=min(k, 20)).max().to_numpy(np.float64)
        rmn = sw2_df.rolling(k, min_periods=min(k, 20)).min().to_numpy(np.float64)
        sw2_dd[k] = sw2_idx / np.maximum(rmx, 1e-6) - 1.0
        sw2_pos[k] = np.where(rmx > rmn, (sw2_idx - rmn) / np.maximum(rmx - rmn, 1e-6), np.nan)
    sw2_pos[180] = (
        (sw2_idx - sw2_df.rolling(180, min_periods=60).min().to_numpy(np.float64))
        / np.maximum(sw2_df.rolling(180, min_periods=60).max().to_numpy(np.float64) - sw2_df.rolling(180, min_periods=60).min().to_numpy(np.float64), 1e-6)
    )
    del sw2_df

    # 3. Active policy trigger dates
    t_start = int(np.searchsorted(env.dates_ev, "2021-01-04", side="left"))
    t_end = int(np.searchsorted(env.dates_ev, cutoff_date, side="right")) - 1
    sched = env.macro["sched_valve"]
    wx = env.macro["w1_exempt"]
    active_tcs = [tc for tc in range(t_start, t_end + 1) if sched[tc] != 0 and wx[tc] > 0]

    unk2 = env.sw2_names.index("未知") if "未知" in env.sw2_names else -1
    rows = []
    c_buy, c_sell = 0.00125, 0.00175

    for tc in active_tcs:
        ds = str(env.dates_ev[tc])
        cands, _ = s1v2.score_day_candidates_v2(env, pos_mm, tc, allow_bj=False)
        if not cands:
            continue

        # Preload day slices
        fh = np.asarray(env.mm["fund_cnt"][tc], dtype=np.float64)
        pm_m4 = np.asarray(env.mm["pm_max4q"][tc], dtype=np.float64)
        dd120 = np.asarray(env.mm["dd120"][tc], dtype=np.float64)
        dd60 = np.asarray(env.mm["dd60"][tc], dtype=np.float64)
        r1 = np.asarray(env.mm["ret_1d"][tc], dtype=np.float64)
        r5 = np.asarray(env.mm["ret_5d"][tc], dtype=np.float64)
        r10 = np.asarray(env.mm["ret_10d"][tc], dtype=np.float64)
        r20 = np.asarray(env.mm["ret_20d"][tc], dtype=np.float64)
        r40 = np.asarray(env.mm["ret_40d"][tc], dtype=np.float64)
        amt_t = np.asarray(env.mm["amount_yi"][tc], dtype=np.float64)
        amt20_t = np.asarray(env.mm["amt20_yi"][tc], dtype=np.float64)
        ac_t = np.asarray(env.mm["adj_c_ff"][tc], dtype=np.float64)
        p120 = np.asarray(env.mm["pos_120d"][tc], dtype=np.float64)
        p180 = np.asarray(pos_mm[tc], dtype=np.float64)
        p250 = np.asarray(env.mm["pos_250d"][tc], dtype=np.float64)
        s2_t = np.asarray(env.mm["sw_l2"][tc], dtype=np.int32)
        s1_t = np.asarray(env.mm["sw_l1"][tc], dtype=np.int32)
        clv = np.asarray(env.mm["clv"][tc], dtype=np.float64)
        ush = np.asarray(env.mm["upper_shadow_pct"][tc], dtype=np.float64)
        rc_t = np.asarray(env.mm["raw_close"][tc], dtype=np.float64)

        # Compute stock-level 60/120/250d causal series ONLY over [tc-260 : tc+1] for candidate j's!
        cand_js = np.array([int(c["j"]) for c in cands], dtype=np.int32)
        lo_250 = max(0, tc - 249)
        lo_120 = max(0, tc - 119)
        lo_60 = max(0, tc - 59)
        ac_win = np.asarray(env.mm["adj_c_ff"][lo_250 : tc + 1, cand_js], dtype=np.float64)
        ah_win = np.asarray(env.mm["adj_high"][lo_250 : tc + 1, cand_js], dtype=np.float64)
        al_win = np.asarray(env.mm["adj_low"][lo_250 : tc + 1, cand_js], dtype=np.float64)
        amt_win = np.asarray(env.mm["amount_yi"][max(0, tc - 59) : tc + 1, cand_js], dtype=np.float64)
        amt60_sub = np.nanmean(np.where(amt_win > 0, amt_win, np.nan), axis=0)
        amt20v60_cand = amt20_t[cand_js] / np.maximum(amt60_sub, 1e-6)
        amtr20_cand = amt_t[cand_js] / np.maximum(amt20_t[cand_js], 1e-6)

        ac_60_lag = np.asarray(env.mm["adj_c_ff"][tc - 60, cand_js], dtype=np.float64) if tc >= 60 else np.full(len(cand_js), np.nan)
        ac_120_lag = np.asarray(env.mm["adj_c_ff"][tc - 120, cand_js], dtype=np.float64) if tc >= 120 else np.full(len(cand_js), np.nan)
        ac_250_lag = np.asarray(env.mm["adj_c_ff"][tc - 250, cand_js], dtype=np.float64) if tc >= 250 else np.full(len(cand_js), np.nan)
        r60_cand = ac_t[cand_js] / np.maximum(ac_60_lag, 1e-6) - 1.0
        r120_cand = ac_t[cand_js] / np.maximum(ac_120_lag, 1e-6) - 1.0
        r250_cand = ac_t[cand_js] / np.maximum(ac_250_lag, 1e-6) - 1.0

        # Drawdown from high & days since high / days since low (using adj_c_ff matching dd60/dd120, plus adj_high/low)
        wlen = ac_win.shape[0]
        hi250_c = np.nanmax(ac_win, axis=0)
        dd250_cand = ac_t[cand_js] / np.maximum(hi250_c, 1e-6) - 1.0
        dd20_cand = ac_t[cand_js] / np.maximum(np.nanmax(ac_win[max(0, wlen - 20):], axis=0), 1e-6) - 1.0
        lo60_c = np.nanmin(ac_win[max(0, wlen - 60):], axis=0)
        lo120_c = np.nanmin(ac_win[max(0, wlen - 120):], axis=0)
        lo250_c = np.nanmin(ac_win, axis=0)
        bnc60_cand = ac_t[cand_js] / np.maximum(lo60_c, 1e-6) - 1.0
        bnc120_cand = ac_t[cand_js] / np.maximum(lo120_c, 1e-6) - 1.0
        bnc250_cand = ac_t[cand_js] / np.maximum(lo250_c, 1e-6) - 1.0

        dsh60_c = np.full(len(cand_js), np.nan)
        dsh120_c = np.full(len(cand_js), np.nan)
        dsh250_c = np.full(len(cand_js), np.nan)
        dsl120_c = np.full(len(cand_js), np.nan)
        for idx_k in range(len(cand_js)):
            col = ac_win[:, idx_k]
            if np.isfinite(col[max(0, wlen - 60):]).any():
                s60 = col[max(0, wlen - 60):]
                dsh60_c[idx_k] = float(len(s60) - 1 - int(np.nanargmax(s60)))
            if np.isfinite(col[max(0, wlen - 120):]).any():
                s120 = col[max(0, wlen - 120):]
                dsh120_c[idx_k] = float(len(s120) - 1 - int(np.nanargmax(s120)))
                dsl120_c[idx_k] = float(len(s120) - 1 - int(np.nanargmin(s120)))
            if np.isfinite(col).any():
                dsh250_c[idx_k] = float(len(col) - 1 - int(np.nanargmax(col)))

        s5a_mask = _compute_s5a_mask_at_t(env, sw2_ret[20], tc, np.zeros(env.N))

        # SW2 cross-sectional ranks on day tc (among valid liquid SW2)
        n_liq_t = np.asarray(env.mm["sw2_n_liq"][tc], dtype=np.int32)
        ash_t = np.asarray(env.mm["sw2_amt_sh"][tc], dtype=np.float64)
        ok_sw2 = (np.arange(K2) != unk2) & (n_liq_t >= 5) & (ash_t >= 0.005)
        sw2_dsh120 = np.full(K2, np.nan)
        sw2_dsh250 = np.full(K2, np.nan)
        for ki in range(K2):
            seg120 = sw2_idx[max(0, tc - 119) : tc + 1, ki]
            seg250 = sw2_idx[max(0, tc - 249) : tc + 1, ki]
            sw2_dsh120[ki] = float(len(seg120) - 1 - int(np.argmax(seg120)))
            sw2_dsh250[ki] = float(len(seg250) - 1 - int(np.argmax(seg250)))

        def _sw2_rk(vec: np.ndarray) -> np.ndarray:
            out = np.full(K2, np.nan)
            m = ok_sw2 & np.isfinite(vec)
            if m.sum() >= 5:
                out[m] = (rankdata(vec[m], method="average") - 0.5) / float(m.sum())
            return out

        rk_sw2_r1 = _sw2_rk(sw2_r1[tc])
        rk_sw2_r5 = _sw2_rk(sw2_ret[5][tc])
        rk_sw2_r20 = _sw2_rk(sw2_ret[20][tc])
        rk_sw2_dd60 = _sw2_rk(-sw2_dd[60][tc])   # higher = deeper drawdown!
        rk_sw2_dd120 = _sw2_rk(-sw2_dd[120][tc])
        rk_sw2_dd250 = _sw2_rk(-sw2_dd[250][tc])

        # Within-SW2 stock ranks across ALL active non-BJ non-ST stocks on day tc (for true intra-sector rank)
        ht_all = np.isfinite(rc_t) & (rc_t > 0)
        act_m = env.non_bj & ht_all & (~np.asarray(env.mm["is_st"][tc], bool)) & (np.asarray(env.mm["days_listed"][tc], np.int32) >= 60)
        intra_r1 = np.full(env.N, np.nan)
        intra_r5 = np.full(env.N, np.nan)
        intra_r20 = np.full(env.N, np.nan)
        for ki in np.unique(s2_t[cand_js]):
            if ki < 0 or ki == unk2:
                continue
            grp_m = act_m & (s2_t == ki)
            for mat_src, out_arr in [(r1, intra_r1), (r5, intra_r5), (r20, intra_r20)]:
                gm = grp_m & np.isfinite(mat_src)
                cnt = int(gm.sum())
                if cnt >= 3:
                    out_arr[gm] = (rankdata(mat_src[gm], method="average") - 0.5) / float(cnt)
                elif cnt >= 1:
                    out_arr[gm] = 0.5

        # Score V3 ranks
        v3_list = []
        for idx_k, c in enumerate(cands):
            j = int(c["j"])
            is_wash_lo = (fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]) and dd120[j] <= -0.30) or (
                fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30
            )
            delta_v3 = 6 if ((not is_wash_lo) and fh[j] > 120) else 0
            sc_v21 = int(c["score"])
            sc_v3 = sc_v21 + delta_v3
            tk_t = c["tie_key"]
            tie_v3 = (sc_v3, tk_t[1], tk_t[2], tk_t[3], tk_t[4])
            v3_list.append((tie_v3, idx_k, j, c, sc_v21, sc_v3, delta_v3))
        v3_list.sort(key=lambda x: x[0], reverse=True)

        for rk_v3, (_, idx_k, j, c, sc_v21, sc_v3, delta_v3) in enumerate(v3_list, 1):
            k2 = int(s2_t[j])
            k1 = int(s1_t[j])
            sw2_nm = env.sw2_names[k2] if 0 <= k2 < K2 else "未知"
            sw1_nm = env.sw1_names[k1] if 0 <= k1 < len(env.sw1_names) else "未知"

            # Next-day execution & forward returns (strictly for evaluation!)
            ent_tc = tc + 1
            buyable_next = False
            gap_pct = np.nan
            fwd_5, fwd_10, fwd_20, fwd_40, mfe_20, mfe_40, mae_40 = [np.nan] * 7
            if ent_tc <= t_end:
                rc_e = float(env.mm["raw_close"][ent_tc, j])
                ao_e = float(env.mm["adj_open"][ent_tc, j])
                bo_e = bool(env.mm["buyable_open"][tc, j])  # buyable_open[tc] == can buy at tc+1 open!
                if np.isfinite(rc_e) and rc_e > 0 and np.isfinite(ao_e) and ao_e > 0 and bo_e:
                    ref_px = float(ac_t[j])
                    if np.isfinite(ref_px) and ref_px > 0:
                        gap = ao_e / ref_px - 1.0
                        r20v = float(r20[j]) if np.isfinite(r20[j]) else 0.0
                        gap_pct = round(gap * 100.0, 2)
                        buyable_next = not (gap > 0.08 or (r20v > 0.0 and gap > 0.05))
                if np.isfinite(ao_e) and ao_e > 0:
                    j_last = int(env.last_idx[j]) if env.last_idx[j] >= 0 else t_end
                    def _fwd_open(h: int) -> float:
                        tgt = min(ent_tc + h, j_last, t_end)
                        # find first sellable open >= tgt
                        for k_s in range(tgt, min(j_last, t_end) + 1):
                            if bool(env.mm["sellable_open"][k_s, j]) and np.isfinite(env.mm["adj_open"][k_s, j]) and env.mm["adj_open"][k_s, j] > 0:
                                ex_p = float(env.mm["adj_open"][k_s, j])
                                return ((ex_p * (1.0 - c_sell)) / (ao_e * (1.0 + c_buy)) - 1.0) * 100.0
                        ex_p = float(env.mm["adj_c_ff"][min(j_last, t_end), j])
                        return ((ex_p * (1.0 - c_sell)) / (ao_e * (1.0 + c_buy)) - 1.0) * 100.0

                    fwd_5 = _fwd_open(5)
                    fwd_10 = _fwd_open(10)
                    fwd_20 = _fwd_open(20)
                    fwd_40 = _fwd_open(40)
                    hi20 = np.asarray(env.mm["adj_high"][ent_tc : min(ent_tc + 20, t_end + 1), j], dtype=np.float64)
                    hi40 = np.asarray(env.mm["adj_high"][ent_tc : min(ent_tc + 40, t_end + 1), j], dtype=np.float64)
                    lo40 = np.asarray(env.mm["adj_low"][ent_tc : min(ent_tc + 40, t_end + 1), j], dtype=np.float64)
                    if np.isfinite(hi20).any():
                        mfe_20 = (float(np.nanmax(hi20)) / ao_e - 1.0) * 100.0
                    if np.isfinite(hi40).any():
                        mfe_40 = (float(np.nanmax(hi40)) / ao_e - 1.0) * 100.0
                    if np.isfinite(lo40).any():
                        mae_40 = (float(np.nanmin(lo40)) / ao_e - 1.0) * 100.0

            bd = c["breakdown"]
            raw = c["raw"]
            row = {
                "tc": int(tc),
                "date": ds,
                "split": "CASE_1127" if ds == "2026-11-27" else ("OOS" if ds >= "2025-01-01" else "IS"),
                "j": int(j),
                "ticker": str(env.tickers[j]),
                "code": str(env.codes[j]),
                "name": s1v2.lookup_pit_name(str(env.codes[j]), ds, pit, str(env.names[j])),
                "sw1": sw1_nm,
                "sw2": sw2_nm,
                "sw2_id": k2,
                "rk_v3": rk_v3,
                "score_v21": sc_v21,
                "score_v3": sc_v3,
                "delta_v3": delta_v3,
                "score_no_r1": sc_v3 - int(bd["R1_us_scissors"]),
                "s5a_strict": bool(s5a_mask[j]),
                "R1_us": int(bd["R1_us_scissors"]),
                "R2_wash": int(bd["R2_light_chip_wash"]) + delta_v3,
                "R2_wash_v21": int(bd["R2_light_chip_wash"]),
                "R3_lead3": int(bd["R3_inst_lead3"]),
                "R4_pol": int(bd["R4_policy_llm"]),
                "R5_pos": int(bd["R5_pos180_dd60"]),
                "R6_20cm": int(bd["R6_20cm_ign"]),
                "R7_bt": int(bd["R7_beta"]),
                "R8_dual": int(bd["R8_dual_scenario"]),
                "R9_cap": int(bd["R9_cap_funnel"]),
                "R10_pen": int(bd["R10_anti_chase_dist"]),
                # Macro features
                "macro_ladder": bool(env.macro["ladder"][tc]),
                "macro_surge": bool(env.macro["surge"][tc]),
                "macro_up_ratio": float(env.macro["up_ratio"][tc]),
                "macro_amt_r20": float(env.macro["amt_ratio20"][tc]),
                "c3_r1": float(idx_feats["c3_r1"][tc]),
                "c3_r5": float(idx_feats["c3_r5"][tc]),
                "c3_r10": float(idx_feats["c3_r10"][tc]),
                "c3_r20": float(idx_feats["c3_r20"][tc]),
                "c3_r60": float(idx_feats["c3_r60"][tc]),
                "c3_r120": float(idx_feats["c3_r120"][tc]),
                "c3_dd20": float(idx_feats["c3_dd20"][tc]),
                "c3_dd60": float(idx_feats["c3_dd60"][tc]),
                "c3_dd120": float(idx_feats["c3_dd120"][tc]),
                "c3_dd250": float(idx_feats["c3_dd250"][tc]),
                "c3_dsh60": float(idx_feats["c3_dsh60"][tc]),
                "c3_dsh120": float(idx_feats["c3_dsh120"][tc]),
                "c3_dsh250": float(idx_feats["c3_dsh250"][tc]),
                "chx_r5": float(idx_feats["chx_r5"][tc]),
                "chx_r10": float(idx_feats["chx_r10"][tc]),
                "chx_r20": float(idx_feats["chx_r20"][tc]),
                "chx_dd60": float(idx_feats["chx_dd60"][tc]),
                "chx_dd120": float(idx_feats["chx_dd120"][tc]),
                "chx_dd250": float(idx_feats["chx_dd250"][tc]),
                "ew_r5": float(idx_feats["ew_r5"][tc]),
                "ew_r10": float(idx_feats["ew_r10"][tc]),
                "ew_r20": float(idx_feats["ew_r20"][tc]),
                "ew_dd60": float(idx_feats["ew_dd60"][tc]),
                "ew_dd120": float(idx_feats["ew_dd120"][tc]),
                "ew_dd250": float(idx_feats["ew_dd250"][tc]),
                # Sector SW2 features
                "sw2_r1": float(sw2_r1[tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_r5": float(sw2_ret[5][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_r10": float(sw2_ret[10][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_r20": float(sw2_ret[20][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_r60": float(sw2_ret[60][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_r120": float(sw2_ret[120][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_r250": float(sw2_ret[250][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_dd20": float(sw2_dd[20][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_dd60": float(sw2_dd[60][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_dd120": float(sw2_dd[120][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_dd250": float(sw2_dd[250][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_dsh120": float(sw2_dsh120[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_dsh250": float(sw2_dsh250[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_pos180": float(sw2_pos[180][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_pos250": float(sw2_pos[250][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_rk_r1": float(rk_sw2_r1[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_rk_r5": float(rk_sw2_r5[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_rk_r20": float(rk_sw2_r20[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_rk_dd60": float(rk_sw2_dd60[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_rk_dd120": float(rk_sw2_dd120[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_rk_dd250": float(rk_sw2_dd250[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_pct_ab20": float(env.mm["sw2_pct_ab20"][tc, k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_amt_sh": float(ash_t[k2]) if 0 <= k2 < K2 else np.nan,
                "sw2_n_liq": int(n_liq_t[k2]) if 0 <= k2 < K2 else 0,
                "sw2_inst_l3": raw["sw2_inst_l3"] if raw["sw2_inst_l3"] is not None else np.nan,
                "sw2_gold20": int(raw["gold20"]),
                # Stock features
                "r1": float(r1[j]),
                "r5": float(r5[j]),
                "r10": float(r10[j]),
                "r20": float(r20[j]) if np.isfinite(r20[j]) else np.nan,
                "r40": float(r40[j]) if np.isfinite(r40[j]) else np.nan,
                "r60": float(r60_cand[idx_k]),
                "r120": float(r120_cand[idx_k]),
                "r250": float(r250_cand[idx_k]),
                "dd20": float(dd20_cand[idx_k]),
                "dd60": float(dd60[j]),
                "dd120": float(dd120[j]),
                "dd250": float(dd250_cand[idx_k]),
                "bnc60": float(bnc60_cand[idx_k]),
                "bnc120": float(bnc120_cand[idx_k]),
                "bnc250": float(bnc250_cand[idx_k]),
                "dsh60": float(dsh60_c[idx_k]),
                "dsh120": float(dsh120_c[idx_k]),
                "dsh250": float(dsh250_c[idx_k]),
                "dsl120": float(dsl120_c[idx_k]),
                "pos120": float(p120[j]),
                "pos180": float(p180[j]),
                "pos250": float(p250[j]),
                "r1_ex_sw2": float(r1[j] - (sw2_r1[tc, k2] if 0 <= k2 < K2 else 0.0)),
                "r5_ex_sw2": float(r5[j] - (sw2_ret[5][tc, k2] if 0 <= k2 < K2 else 0.0)),
                "r20_ex_sw2": float(r20[j] - (sw2_ret[20][tc, k2] if 0 <= k2 < K2 else 0.0)),
                "r1_ex_c3": float(r1[j] - idx_feats["c3_r1"][tc]),
                "r5_ex_c3": float(r5[j] - idx_feats["c3_r5"][tc]),
                "r20_ex_c3": float(r20[j] - idx_feats["c3_r20"][tc]),
                "intra_r1_rk": float(intra_r1[j]),
                "intra_r5_rk": float(intra_r5[j]),
                "intra_r20_rk": float(intra_r20[j]),
                "amtr20": float(amtr20_cand[idx_k]),
                "amt20v60": float(amt20v60_cand[idx_k]),
                "aspk": raw["aspk"] if raw["aspk"] is not None else np.nan,
                "amt20_yi": float(amt20_t[j]),
                "amount_yi": float(amt_t[j]),
                "fmv_yi": raw["fmv_yi"] if raw["fmv_yi"] is not None else np.nan,
                "clv": float(clv[j]),
                "ush": float(ush[j]),
                "fh_cnt": int(fh[j]),
                "pm_max4q": int(pm_m4[j]),
                "mr40_pct": raw["mr40_pct"] if raw["mr40_pct"] is not None else np.nan,
                "bc3": raw["bc3"] if raw["bc3"] is not None else np.nan,
                "pol_sc": raw["pol_sc"],
                "us_scis_pct": raw["us_scis_pct"] if raw["us_scis_pct"] is not None else np.nan,
                "is_20cm": bool(env.is_20cm[j]),
                # Eval fields (T+1 onward)
                "buyable_next": buyable_next,
                "gap_pct": gap_pct,
                "fwd_5d_net": round(fwd_5, 2) if np.isfinite(fwd_5) else np.nan,
                "fwd_10d_net": round(fwd_10, 2) if np.isfinite(fwd_10) else np.nan,
                "fwd_20d_net": round(fwd_20, 2) if np.isfinite(fwd_20) else np.nan,
                "fwd_40d_net": round(fwd_40, 2) if np.isfinite(fwd_40) else np.nan,
                "mfe_20d": round(mfe_20, 2) if np.isfinite(mfe_20) else np.nan,
                "mfe_40d": round(mfe_40, 2) if np.isfinite(mfe_40) else np.nan,
                "mae_40d": round(mae_40, 2) if np.isfinite(mae_40) else np.nan,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    ncb._close_mm(pos_mm)
    env.close()
    gc.collect()
    print(f"[Extract cutoff={cutoff_date} trunc={use_trunc}] rows={len(df)} dates={df['date'].nunique()} RSS={rss_mb()} MB sec={round(time.time()-t0, 1)}")
    return df


def _strat_tbl(sub: pd.DataFrame, col: str, bins: list[tuple[str, pd.Series]]) -> list[dict]:
    out = []
    for lbl, mask in bins:
        g = sub[mask & sub["fwd_40d_net"].notna()]
        if len(g) == 0:
            continue
        out.append({
            "factor": col, "bucket": lbl, "n": int(len(g)),
            "wr_20d": round(float((g["fwd_20d_net"] > 0).mean() * 100.0), 1),
            "wr_40d": round(float((g["fwd_40d_net"] > 0).mean() * 100.0), 1),
            "mean_5d": round(float(g["fwd_5d_net"].mean()), 2),
            "mean_10d": round(float(g["fwd_10d_net"].mean()), 2),
            "mean_20d": round(float(g["fwd_20d_net"].mean()), 2),
            "mean_40d": round(float(g["fwd_40d_net"].mean()), 2),
            "med_40d": round(float(g["fwd_40d_net"].median()), 2),
            "mfe_40d": round(float(g["mfe_40d"].mean()), 2),
        })
    return out


def run_is_anatomy(df: pd.DataFrame) -> dict:
    # STRICTLY IS (2021-2024) ONLY!
    is_df = df[(df["split"] == "IS") & (~df["s5a_strict"])].copy()
    is_buy = is_df[is_df["buyable_next"]].copy()
    is_pass = is_df[is_df["score_v3"] >= 133].copy()
    is_pass_buy = is_buy[is_buy["score_v3"] >= 133].copy()

    print(f"\n=== IS (2021-2024) Pool Summary: all_elig={len(is_df)} (buyable={len(is_buy)}), pass133={len(is_pass)} (buyable={len(is_pass_buy)}) across {is_df['date'].nunique()} policy days ===")

    # 1. R1..R10 Anatomy on IS (all buyable eligible AND score_no_r1 >= 115 near-pass pool)
    near_pool = is_buy[is_buy["score_no_r1"] >= 110].copy()
    rule_tables = []

    rule_specs = [
        ("R1_us", [("22 (>=+30%)", near_pool["R1_us"] == 22), ("16 (+20..30%)", near_pool["R1_us"] == 16), ("9 (+10..20%)", near_pool["R1_us"] == 9), ("0 (missing)", near_pool["R1_us"] == 0), ("-14 (0..10%)", near_pool["R1_us"] == -14), ("-30 (<0%)", near_pool["R1_us"] == -30)]),
        ("R2_wash", [("16 (fh<=50,dd<=-45%)", near_pool["R2_wash"] == 16), ("11 (fh<=50,dd<=-30%)", near_pool["R2_wash"] == 11), ("5 (fh<=80,dd<=-30%)", near_pool["R2_wash"] == 5), ("0 (mid/crowded)", near_pool["R2_wash"] == 0)]),
        ("R3_lead3", [("14 (hi+low_mid)", near_pool["R3_lead3"] == 14), ("7 (hi+high_pos)", near_pool["R3_lead3"] == 7), ("6 (>0)", near_pool["R3_lead3"] == 6), ("0", near_pool["R3_lead3"] == 0), ("-8 (<-0.3)", near_pool["R3_lead3"] == -8)]),
        ("R4_pol", [("12 (>=4)", near_pool["R4_pol"] == 12), ("8 (>=2)", near_pool["R4_pol"] == 8), ("4 (>0)", near_pool["R4_pol"] == 4), ("0", near_pool["R4_pol"] == 0)]),
        ("R5_pos", [("22 (p<0.25&dd<=-35)", near_pool["R5_pos"] == 22), ("11..17", (near_pool["R5_pos"] >= 11) & (near_pool["R5_pos"] <= 17)), ("0..10", (near_pool["R5_pos"] >= 0) & (near_pool["R5_pos"] <= 10)), ("<0", near_pool["R5_pos"] < 0)]),
        ("R6_20cm", [("18 (20cm+14%)", near_pool["R6_20cm"] == 18), ("14 (20cm+8%)", near_pool["R6_20cm"] == 14), ("10 (20cm)", near_pool["R6_20cm"] == 10), ("0 (10cm)", near_pool["R6_20cm"] == 0)]),
        ("R7_bt", [("9 (hi beta)", near_pool["R7_bt"] == 9), ("5 (mid beta)", near_pool["R7_bt"] == 5), ("0", near_pool["R7_bt"] == 0), ("-8 (low beta)", near_pool["R7_bt"] == -8)]),
        ("R8_dual", [(">=14", near_pool["R8_dual"] >= 14), ("4..12", (near_pool["R8_dual"] >= 4) & (near_pool["R8_dual"] < 14)), ("0", near_pool["R8_dual"] == 0)]),
        ("R9_cap", [("10 (top_sec)", near_pool["R9_cap"] == 10), ("5 (cap_ok)", near_pool["R9_cap"] == 5), ("0", near_pool["R9_cap"] == 0)]),
        ("R10_pen", [("0 (clean)", near_pool["R10_pen"] == 0), ("-8..-16", (near_pool["R10_pen"] < 0) & (near_pool["R10_pen"] >= -16)), ("<-16", near_pool["R10_pen"] < -16)]),
    ]
    for col, bins in rule_specs:
        rule_tables.extend(_strat_tbl(near_pool, col, bins))

    # Print R1_us and key rule diagnostics on BOTH all buyable elig AND score_no_r1 >= 110
    print("\n--- [IS] Original Sub-Rules on Near-Pass Pool (score_no_r1 >= 110, buyable) ---")
    rt_df = pd.DataFrame(rule_tables)
    print(rt_df.to_string(index=False))

    # 2. Deep R1_us & R20 Audit across all IS eligible buyable stocks AND high-quality base (score_no_r1 >= 120)
    print("\n--- [IS] R1_us & r20 Stratified on ALL IS Buyable Eligible Stocks (n={}) ---".format(len(is_buy)))
    r1_all_tbl = pd.DataFrame(_strat_tbl(is_buy, "ALL_R1_us", [
        ("R1=+22 (scis>=30%)", is_buy["R1_us"] == 22),
        ("R1=+16 (20..30%)", is_buy["R1_us"] == 16),
        ("R1=+9 (10..20%)", is_buy["R1_us"] == 9),
        ("R1=-14 (0..10%)", is_buy["R1_us"] == -14),
        ("R1=-30 (<0%)", is_buy["R1_us"] == -30),
    ]) + _strat_tbl(is_buy, "ALL_r20", [
        ("r20 <= -25%", is_buy["r20"] <= -0.25),
        ("-25% < r20 <= -10%", (is_buy["r20"] > -0.25) & (is_buy["r20"] <= -0.10)),
        ("-10% < r20 <= 0%", (is_buy["r20"] > -0.10) & (is_buy["r20"] <= 0.0)),
        ("0% < r20 <= +15%", (is_buy["r20"] > 0.0) & (is_buy["r20"] <= 0.15)),
        ("r20 > +15%", is_buy["r20"] > 0.15),
    ]))
    print(r1_all_tbl.to_string(index=False))

    # 3. Three Core Physical Axes in IS (2021-2024):
    #    Axis 1: Macro short slump (c3_r5/r10/r20, c3_dd60/120, c3_dsh120)
    #    Axis 2: Sector medium/long clearance (sw2_dd120, sw2_dd250, sw2_dsh120, sw2_dsh250) vs short slump (sw2_r5, sw2_r20, sw2_rk_r1/r5)
    #    Axis 3: Stock medium/long clearance (dd120, dd250, pos180, dsh120) vs short leadership (r1, r1_ex_sw2, r5_ex_sw2, r20_ex_sw2, intra_r1_rk, intra_r5_rk, intra_r20_rk, amtr20)
    print("\n--- [IS] Three Core Physical Axes on ALL Buyable Eligible & Deep-Cleared Sub-Pool ---")
    axes_rows = []
    # Axis 1: Macro short slump vs macro medium drawdown
    axes_rows.extend(_strat_tbl(is_buy, "MKT_c3_r20", [
        ("c3_r20 <= -5% (急杀)", is_buy["c3_r20"] <= -0.05),
        ("-5% < c3_r20 <= 0%", (is_buy["c3_r20"] > -0.05) & (is_buy["c3_r20"] <= 0.0)),
        ("c3_r20 > 0% (非急杀)", is_buy["c3_r20"] > 0.0),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "MKT_c3_r5", [
        ("c3_r5 <= -2% (5日急杀)", is_buy["c3_r5"] <= -0.02),
        ("-2% < c3_r5 <= +2%", (is_buy["c3_r5"] > -0.02) & (is_buy["c3_r5"] <= 0.02)),
        ("c3_r5 > +2%", is_buy["c3_r5"] > 0.02),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "MKT_c3_dd120", [
        ("c3_dd120 <= -10%", is_buy["c3_dd120"] <= -0.10),
        ("-10% < c3_dd120 <= -5%", (is_buy["c3_dd120"] > -0.10) & (is_buy["c3_dd120"] <= -0.05)),
        ("c3_dd120 > -5%", is_buy["c3_dd120"] > -0.05),
    ]))
    # Axis 2: Sector medium/long clearance & short slump
    axes_rows.extend(_strat_tbl(is_buy, "SW2_dd120", [
        ("sw2_dd120 <= -30% (深度出清)", is_buy["sw2_dd120"] <= -0.30),
        ("-30% < sw2_dd120 <= -18% (中度出清)", (is_buy["sw2_dd120"] > -0.30) & (is_buy["sw2_dd120"] <= -0.18)),
        ("-18% < sw2_dd120 <= -8%", (is_buy["sw2_dd120"] > -0.18) & (is_buy["sw2_dd120"] <= -0.08)),
        ("sw2_dd120 > -8% (浅回撤/高位)", is_buy["sw2_dd120"] > -0.08),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "SW2_dd250", [
        ("sw2_dd250 <= -40%", is_buy["sw2_dd250"] <= -0.40),
        ("-40% < sw2_dd250 <= -25%", (is_buy["sw2_dd250"] > -0.40) & (is_buy["sw2_dd250"] <= -0.25)),
        ("sw2_dd250 > -25%", is_buy["sw2_dd250"] > -0.25),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "SW2_dsh120", [
        ("sw2_dsh120 >= 60d (长出清)", is_buy["sw2_dsh120"] >= 60),
        ("20d <= sw2_dsh120 < 60d (中调)", (is_buy["sw2_dsh120"] >= 20) & (is_buy["sw2_dsh120"] < 60)),
        ("sw2_dsh120 < 20d (短急杀/近期高)", is_buy["sw2_dsh120"] < 20),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "SW2_r5", [
        ("sw2_r5 <= -5% (行业短急杀)", is_buy["sw2_r5"] <= -0.05),
        ("-5% < sw2_r5 <= 0%", (is_buy["sw2_r5"] > -0.05) & (is_buy["sw2_r5"] <= 0.0)),
        ("0% < sw2_r5 <= +5%", (is_buy["sw2_r5"] > 0.0) & (is_buy["sw2_r5"] <= 0.05)),
        ("sw2_r5 > +5% (行业领涨)", is_buy["sw2_r5"] > 0.05),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "SW2_rk_r1", [
        ("sw2_rk_r1 >= 0.80 (当日最强20%行业)", is_buy["sw2_rk_r1"] >= 0.80),
        ("0.50 <= sw2_rk_r1 < 0.80", (is_buy["sw2_rk_r1"] >= 0.50) & (is_buy["sw2_rk_r1"] < 0.80)),
        ("sw2_rk_r1 < 0.50", is_buy["sw2_rk_r1"] < 0.50),
    ]))
    # Axis 3: Stock medium/long clearance & short-term leadership
    axes_rows.extend(_strat_tbl(is_buy, "STK_dd120", [
        ("dd120 <= -45% (深出清)", is_buy["dd120"] <= -0.45),
        ("-45% < dd120 <= -30% (中深出清)", (is_buy["dd120"] > -0.45) & (is_buy["dd120"] <= -0.30)),
        ("-30% < dd120 <= -15%", (is_buy["dd120"] > -0.30) & (is_buy["dd120"] <= -0.15)),
        ("dd120 > -15%", is_buy["dd120"] > -0.15),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "STK_dsh120", [
        ("dsh120 >= 60d", is_buy["dsh120"] >= 60),
        ("20d <= dsh120 < 60d", (is_buy["dsh120"] >= 20) & (is_buy["dsh120"] < 60)),
        ("dsh120 < 20d", is_buy["dsh120"] < 20),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "STK_r5_ex_sw2", [
        ("r5_ex_sw2 >= +5% (先启动领涨)", is_buy["r5_ex_sw2"] >= 0.05),
        ("0% <= r5_ex_sw2 < +5%", (is_buy["r5_ex_sw2"] >= 0.0) & (is_buy["r5_ex_sw2"] < 0.05)),
        ("r5_ex_sw2 < 0% (滞涨弱票)", is_buy["r5_ex_sw2"] < 0.0),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "STK_r20_ex_sw2", [
        ("r20_ex_sw2 >= +10% (20d先行领涨)", is_buy["r20_ex_sw2"] >= 0.10),
        ("0% <= r20_ex_sw2 < +10%", (is_buy["r20_ex_sw2"] >= 0.0) & (is_buy["r20_ex_sw2"] < 0.10)),
        ("-10% <= r20_ex_sw2 < 0%", (is_buy["r20_ex_sw2"] >= -0.10) & (is_buy["r20_ex_sw2"] < 0.0)),
        ("r20_ex_sw2 < -10% (20d滞涨深跌)", is_buy["r20_ex_sw2"] < -0.10),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "STK_intra_r20_rk", [
        ("intra_r20 >= 0.75 (业内强25%)", is_buy["intra_r20_rk"] >= 0.75),
        ("0.40 <= intra_r20 < 0.75", (is_buy["intra_r20_rk"] >= 0.40) & (is_buy["intra_r20_rk"] < 0.75)),
        ("intra_r20 < 0.40 (业内弱40%)", is_buy["intra_r20_rk"] < 0.40),
    ]))
    axes_rows.extend(_strat_tbl(is_buy, "STK_amtr20", [
        ("amtr20 >= 2.0x (倍量启动)", is_buy["amtr20"] >= 2.0),
        ("1.3x <= amtr20 < 2.0x", (is_buy["amtr20"] >= 1.3) & (is_buy["amtr20"] < 2.0)),
        ("amtr20 < 1.3x", is_buy["amtr20"] < 1.3),
    ]))
    ax_df = pd.DataFrame(axes_rows)
    print(ax_df.to_string(index=False))

    # 4. Two-way matrix in IS: (Duration x Depth) AND (Sector/Stock Clearance x First-Mover r20/r5_ex_sw2)
    print("\n--- [IS] Duration (dsh120) x Depth (dd120) Matrix (ALL IS Buyable) ---")
    mat_dur_dep = []
    for dl_nm, dm in [("Short (<25d)", is_buy["dsh120"] < 25), ("Mid (25-60d)", (is_buy["dsh120"] >= 25) & (is_buy["dsh120"] < 60)), ("Long (>=60d)", is_buy["dsh120"] >= 60)]:
        for dp_nm, pm in [("Shallow (>-15%)", is_buy["dd120"] > -0.15), ("Mid (-30..-15%)", (is_buy["dd120"] <= -0.15) & (is_buy["dd120"] > -0.30)), ("Deep (<=-30%)", is_buy["dd120"] <= -0.30)]:
            mat_dur_dep.extend(_strat_tbl(is_buy, f"Dur({dl_nm})xDep({dp_nm})", [(f"{dl_nm} & {dp_nm}", dm & pm)]))
    print(pd.DataFrame(mat_dur_dep).to_string(index=False))

    print("\n--- [IS] Deep Clearance (dd120 <= -30%) x First-Mover Leadership (r20_ex_sw2 / r20) ---")
    deep = is_buy[is_buy["dd120"] <= -0.30]
    mat_clr_ldr = _strat_tbl(deep, "DeepClr_x_r20", [
        ("dd120<=-30% & r20 > 0% (出清后先启动)", deep["r20"] > 0.0),
        ("dd120<=-30% & -15%<=r20<=0% (出清止跌)", (deep["r20"] >= -0.15) & (deep["r20"] <= 0.0)),
        ("dd120<=-30% & r20 < -15% (仍在急杀/滞涨)", deep["r20"] < -0.15),
    ]) + _strat_tbl(deep, "DeepClr_x_r5_ex_sw2", [
        ("dd120<=-30% & r5_ex_sw2 >= +3%", deep["r5_ex_sw2"] >= 0.03),
        ("dd120<=-30% & -3%<=r5_ex_sw2<+3%", (deep["r5_ex_sw2"] >= -0.03) & (deep["r5_ex_sw2"] < 0.03)),
        ("dd120<=-30% & r5_ex_sw2 < -3%", deep["r5_ex_sw2"] < -0.03),
    ]) + _strat_tbl(deep, "DeepClr_x_R1us", [
        ("dd120<=-30% & R1_us >= +9", deep["R1_us"] >= 9),
        ("dd120<=-30% & R1_us == -14", deep["R1_us"] == -14),
        ("dd120<=-30% & R1_us == -30", deep["R1_us"] == -30),
    ])
    print(pd.DataFrame(mat_clr_ldr).to_string(index=False))

    # Save anatomy tables
    rt_df.to_csv(OUT_DIR / "step1_is_rules_anatomy.csv", index=False)
    r1_all_tbl.to_csv(OUT_DIR / "step1_is_r1us_r20_anatomy.csv", index=False)
    ax_df.to_csv(OUT_DIR / "step1_is_axes_anatomy.csv", index=False)
    return {
        "is_elig_n": int(len(is_df)), "is_buy_n": int(len(is_buy)),
        "is_pass_n": int(len(is_pass)), "is_pass_buy_n": int(len(is_pass_buy)),
        "rules_anatomy": rule_tables,
        "r1_all_anatomy": r1_all_tbl.to_dict(orient="records"),
        "axes_anatomy": axes_rows,
        "dur_x_dep": mat_dur_dep,
        "clr_x_ldr": mat_clr_ldr,
    }


def main() -> None:
    df = extract_dataset("2026-11-27", use_trunc=False)
    df.to_parquet(OUT_DIR / "s1_policy_candidates.parquet", index=False)
    res = run_is_anatomy(df)
    (OUT_DIR / "step1_anatomy.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved s1_policy_candidates.parquet ({len(df)} rows) & step1_anatomy.json | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

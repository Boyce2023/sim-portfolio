#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_data_builder.py
Strict PIT 10-year (2016-2026) unified mother pool builder & 55+ PIT factor attacher
for Fangong-2 (Burst -> First Divergence T -> T+1 09:25 Low-Open Rebound).
Zero yfinance (D12). Zero future leakage. All SQLite opened with mode=ro.
"""
from __future__ import annotations

import json
import pickle
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

from _eval_utils import simulate_t1_lowopen_exits

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
PARENT_DIR = Path(__file__).resolve().parent.parent
PKL_PATH = PARENT_DIR / "_tmp_10y.pkl"
LOADER_DIR = SIM / "backtests_astock/rd_burst_div_tclose_20261202/trackA_tclose_engine"

VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
MARGIN_PARQ = DATA / "a_margin_pit_2015_2026.parquet"
FUND_PARQ = DATA / "a_fund_holdings_pit_2015_2026.parquet"
TOP50_PARQ = DATA / "top50_pm_holdings_2016_2026_pit.parquet"
BROKER_PARQ = DATA / "a_broker_reports_5y_pit.parquet"
EARN_PARQ = DATA / "a_earnings_preannounce_pit_2015_2026.parquet"
CONCEPT_PARQ = DATA / "a_concept_business_pit.parquet"
FLASH_HEAT_PARQ = DATA / "pit_flash_ir_industry_heat_2021_2026.parquet"
FLASH_REG_PARQ = DATA / "pit_flash_ir_regime_daily_2021_2026.parquet"
TOP10_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
CSRC_CSV = DATA / "csrc_industry_pit_clean.csv"
XQ_GB_DB = DATA / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA / "astock_community_5y_pit.db"
ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"


def load_base_10y() -> dict[str, Any]:
    if PKL_PATH.exists():
        t0 = time.time()
        with open(PKL_PATH, "rb") as f:
            d = pickle.load(f)
        print(f"[Builder] Loaded _tmp_10y.pkl in {time.time()-t0:.1f}s.")
        return d
    sys.path.insert(0, str(LOADER_DIR))
    import pit_10y_loader as p10
    return p10.load_10y_pit_data("2015-01-05", use_cache=True)


def detect_burst_divergence(
    b_m: np.ndarray, d_m: np.ndarray, max_lag: int = 3, cooldown: int = 3
) -> list[tuple[int, int]]:
    evs: list[tuple[int, int]] = []
    T = len(b_m)
    i = 0
    last_d = -999
    while i < T:
        if b_m[i]:
            j = i
            found = None
            while j < T:
                adv = False
                for k in range(1, max_lag + 1):
                    if j + k >= T:
                        break
                    if b_m[j + k]:
                        j = j + k
                        adv = True
                        break
                    if d_m[j + k]:
                        found = j + k
                        break
                if found is not None or not adv:
                    break
            if found is not None and (found - last_d >= cooldown):
                evs.append((j, found))
                last_d = found
                i = found + 1
                continue
        i += 1
    return evs


def _rolling_mean_prev(mat: np.ndarray, w: int, min_p: int) -> np.ndarray:
    df = pd.DataFrame(mat)
    return df.shift(1).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def _hhmm_to_mins(s: str | None) -> float:
    if not s or len(s) < 5:
        return np.nan
    try:
        hh = int(s[:2])
        mm = int(s[3:5])
        ss = int(s[6:8]) if len(s) >= 8 else 0
        mins = hh * 60 + mm + ss / 60.0
        # 09:30 -> 0, 11:30 -> 120, 13:00 -> 120, 15:00 -> 240
        if mins <= 11 * 60 + 30:
            return max(0.0, mins - (9 * 60 + 30))
        if mins < 13 * 60:
            return 120.0
        return 120.0 + min(120.0, mins - 13 * 60)
    except Exception:
        return np.nan


def build_unified_mother_pool(d: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    dates = d["dates"]
    T, N = d["T"], d["N"]
    d2i = d["d2i"]
    codes = d["codes"]
    tickers = d["tickers"]

    ew_ret, up_r, zt, dt_tot = d["mkt_ew_ret"], d["mkt_up_ratio"], d["mkt_zt_tot"], d["mkt_dt_tot"]
    ew_idx, ew_ma10 = d["ew_idx"], d["ew_ma10"]

    d_div = (up_r < 0.42) & (ew_ret < 0.0)
    clean = (ew_idx > ew_ma10) & (dt_tot < 20)

    cal_mid_raw = [
        (b, t)
        for b, t in detect_burst_divergence((ew_ret >= 0.019) & (up_r >= 0.78) & (zt >= 60), d_div)
        if clean[t] and "2016-01-01" <= str(dates[t]) <= "2026-12-01"
    ]
    cal_wide_raw = [
        (b, t)
        for b, t in detect_burst_divergence((ew_ret >= 0.014) & (up_r >= 0.72) & (zt >= 45), d_div)
        if clean[t] and "2016-01-01" <= str(dates[t]) <= "2026-12-01"
    ]

    mid_map = {t: b for b, t in cal_mid_raw}
    wide_map = {t: b for b, t in cal_wide_raw}
    all_tis = sorted(set(mid_map.keys()) | set(wide_map.keys()))
    print(f"[Builder] Trigger days: Cal_Mid={len(mid_map)}, Cal_Wide={len(wide_map)}, Union={len(all_tis)}")

    # Precompute 2D technical matrices strictly causally
    ht, is_st, dl = d["has_trade"], d["is_st"], d["days_listed"]
    cr, oraw, hraw, lraw = d["close_raw"], d["open_raw"], d["high_raw"], d["low_raw"]
    ao, ah, al, ac = d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    ac_ff = d["adj_close_ff"]
    amt, vol, turn = d["amt"], d["vol"], d["turn"]
    r1, is_zt, is_dt, is_ow_zt, is_ow_dt = (
        d["ret1"], d["is_zt"], d["is_dt"], d["is_one_word_zt"], d["is_one_word"] & d["is_dt"]
    )
    dt_px, zt_px = d["dt_px"], d["zt_px"]
    ma5, ma10, ma20 = d["ma5"], d["ma10"], d["ma20"]
    pos60 = d["pos60"]
    r3, r20 = d["r3"], d["r20"]
    csi300_c = d["csi300_c"]

    # Pre-3d strong masks
    zt_m1 = np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
    zt_m2 = np.vstack([np.zeros((2, N), dtype=bool), is_zt[:-2]])
    zt_m3 = np.vstack([np.zeros((3, N), dtype=bool), is_zt[:-3]])
    zt_123 = zt_m1 | zt_m2 | zt_m3
    zt_cnt_3d = zt_m1.astype(np.int8) + zt_m2.astype(np.int8) + zt_m3.astype(np.int8)
    ow_123 = (
        np.vstack([np.zeros((1, N), dtype=bool), is_ow_zt[:-1]])
        | np.vstack([np.zeros((2, N), dtype=bool), is_ow_zt[:-2]])
        | np.vstack([np.zeros((3, N), dtype=bool), is_ow_zt[:-3]])
    )
    r3_pre = np.vstack([np.full((1, N), np.nan, dtype=np.float32), r3[:-1]])
    r20_pre = np.vstack([np.full((1, N), np.nan, dtype=np.float32), r20[:-1]])
    r1_m1 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), r1[:-1]])

    # pos180 (causal including T)
    hi180 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(180, min_periods=40).max().to_numpy(dtype=np.float32)
    lo180 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(180, min_periods=40).min().to_numpy(dtype=np.float32)
    pos180 = np.where(hi180 > lo180, (ac_ff - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)

    # 60d ZT count up to T
    zt_cnt_60 = pd.DataFrame(is_zt.astype(np.float32)).rolling(60, min_periods=1).sum().to_numpy(dtype=np.int16)

    # Amount & turn moving averages (strictly <= T-1)
    amt_nan = np.where(ht, amt, np.nan)
    amt_ma5_prev = _rolling_mean_prev(amt_nan, 5, 2)
    amt_ma20_prev = _rolling_mean_prev(amt_nan, 20, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        amt_ma5_ratio = np.where(ht & (amt_ma5_prev > 0), amt / amt_ma5_prev, np.nan).astype(np.float32)
        amt_ma20_ratio = np.where(ht & (amt_ma20_prev > 0), amt / amt_ma20_prev, np.nan).astype(np.float32)
    amt20_yi = (amt_ma20_prev / 1e8).astype(np.float32)

    turn_nan = np.where(ht, turn, np.nan)
    turn_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), turn_nan[:-1]])
    turn_ma5_prev = _rolling_mean_prev(turn_nan, 5, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        turn_shrink_prev = np.where(ht & (turn_prev > 0), turn / turn_prev, np.nan).astype(np.float32)
        turn_shrink_ma5 = np.where(ht & (turn_ma5_prev > 0), turn / turn_ma5_prev, np.nan).astype(np.float32)

    # Exact 10-day +100% anomaly headroom vs CSI300 strictly at T close
    hr10_pit = np.full((T, N), np.nan, dtype=np.float32)
    for k in range(1, 11):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), ac_ff[:-k]])
        i_ratio = np.concatenate([np.full(k, np.nan), csi300_c[k:] / csi300_c[:-k]])[:, None]
        lim_px = c_k * (2.0 + (i_ratio - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hr_k = lim_px / np.maximum(ac_ff, 1e-6) - 1.0
        hr10_pit = np.fmin(hr10_pit, hr_k.astype(np.float32))

    # SW2 cross-sectional stats ONLY on trigger days all_tis (fast!)
    sw2 = d["sw2"]
    sw2_names = d["sw2_names"]
    unk2 = int(d["unk2"])
    K2 = len(sw2_names)
    sw2_ret1_day: dict[int, np.ndarray] = {}
    sw2_rk20_day: dict[int, np.ndarray] = {}
    intra_sw2_r5_day: dict[int, np.ndarray] = {}
    valid_base = ht & (~is_st) & (dl >= 20)
    r5 = d["r5"]
    for ti in all_tis:
        vb = valid_base[ti]
        g = sw2[ti]
        ok = vb & (g >= 0) & (g < K2) & (g != unk2)
        sr1 = np.full(N, np.nan, dtype=np.float32)
        srk20 = np.full(N, np.nan, dtype=np.float32)
        ip5 = np.full(N, np.nan, dtype=np.float32)
        if ok.any():
            idx_ok = np.flatnonzero(ok)
            g_ok = g[ok]
            r1_ok = r1[ti, ok]
            r20_ok = r20[ti, ok]
            r5_ok = r5[ti, ok]
            sec_r20 = {}
            for gid in np.unique(g_ok):
                mg = g_ok == gid
                js = idx_ok[mg]
                if mg.sum() >= 3:
                    sr1[js] = float(np.nanmean(r1_ok[mg]))
                    m20 = float(np.nanmean(r20_ok[mg]))
                    if np.isfinite(m20):
                        sec_r20[int(gid)] = m20
                    fin5 = np.isfinite(r5_ok[mg])
                    if fin5.sum() >= 3:
                        ip5[js[fin5]] = (rankdata(r5_ok[mg][fin5], method="average") - 0.5) / float(fin5.sum())
            if sec_r20:
                s_g = sorted(sec_r20.items(), key=lambda kv: -kv[1])
                rmap = {gid: idx_r + 1 for idx_r, (gid, _) in enumerate(s_g)}
                for j_idx in idx_ok:
                    gid = int(sw2[ti, j_idx])
                    if gid in rmap:
                        srk20[j_idx] = float(rmap[gid])
        sw2_ret1_day[ti] = sr1
        sw2_rk20_day[ti] = srk20
        intra_sw2_r5_day[ti] = ip5

    # Extract Mother Pool candidate rows across all_tis
    rows = []
    for ti in all_tis:
        if ti + 1 >= T:
            continue
        t1 = ti + 1
        ds = str(dates[ti])
        b_ds = str(dates[t1])
        base_t = ht[ti] & (~is_st[ti]) & (dl[ti] >= 20) & (cr[ti] >= 2.0) & (amt[ti] >= 1e8) & (~is_dt[ti])
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = ao[t1] / ac[ti] - 1.0
        not_one_dt_t1 = np.isfinite(dt_px[t1]) & (oraw[t1] > dt_px[t1] + 0.005)
        not_one_zt_t1 = (~is_ow_zt[t1]) & np.isfinite(zt_px[t1]) & (oraw[t1] < zt_px[t1] - 0.005)
        buy_t1 = ht[t1] & (~is_st[t1]) & not_one_dt_t1 & not_one_zt_t1 & np.isfinite(ao[t1]) & (ao[t1] > 0) & (gap >= -0.08) & (gap <= -0.005)
        pull_t = np.isfinite(r1[ti]) & (r1[ti] >= -0.095) & (r1[ti] <= -0.005) & (zt_123[ti] | (r3_pre[ti] >= 0.05))
        cand_mask = base_t & buy_t1 & pull_t
        js = np.flatnonzero(cand_mask)

        # Market-wide T+1 09:25 open gap median (observable at 09:25!)
        mkt_op_valid = ht[t1] & (~is_st[t1]) & np.isfinite(gap)
        t1_mkt_gap_med = float(np.nanmedian(gap[mkt_op_valid])) if mkt_op_valid.any() else 0.0

        # KPL burst map across [ti-3, ti-1] and KPL on ti
        kpl_burst_rk_j: dict[int, int] = {}
        kpl_burst_cnt_j: dict[int, int] = defaultdict(int)
        kpl_burst_zt_j: set[int] = set()
        for tb in range(max(0, ti - 3), ti):
            ko = d["kpl_by_date"].get(str(dates[tb]))
            if not ko:
                continue
            for c6, plist in ko["code_plates"].items():
                j_k = d["c2j"].get(c6)
                if j_k is None:
                    continue
                for pname, rk_p, _cnt in plist:
                    kpl_burst_cnt_j[j_k] += 1
                    if j_k not in kpl_burst_rk_j or rk_p < kpl_burst_rk_j[j_k]:
                        kpl_burst_rk_j[j_k] = rk_p
                    if rk_p <= 8 and is_zt[tb, j_k]:
                        kpl_burst_zt_j.add(j_k)

        kpl_t_rk_j: dict[int, int] = {}
        ko_t = d["kpl_by_date"].get(ds)
        if ko_t:
            for c6, plist in ko_t["code_plates"].items():
                j_k = d["c2j"].get(c6)
                if j_k is not None and plist:
                    kpl_t_rk_j[j_k] = min(p[1] for p in plist)

        ds_m90 = (pd.Timestamp(b_ds) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        ds_m10 = (pd.Timestamp(b_ds) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")

        for j in js:
            j = int(j)
            c6 = str(codes[j])
            tk = str(tickers[j])
            g_t1 = float(gap[j])
            ret_t = float(r1[ti, j])
            fmv = float(d["float_mv"][ti, j]) if np.isfinite(d["float_mv"][ti, j]) else np.nan
            amt_t = float(amt[ti, j])
            k_rk = kpl_burst_rk_j.get(j, 99)
            sw_rk = float(sw2_rk20_day[ti][j])
            sw_id = int(sw2[ti, j])
            sw_nm = sw2_names[sw_id] if (0 <= sw_id < K2 and sw_id != unk2) else "UNKNOWN"

            # Causal CNINFO + reg_tox veto <= T+1 09:25:00
            has_tox = False
            if c6 in d["tox_dt_by_code"] and b_ds >= "2020-09-12":
                arr = d["tox_dt_by_code"][c6]
                has_tox = bool(np.searchsorted(arr, b_ds + " 09:25:00", side="right") > np.searchsorted(arr, ds_m90, side="left"))
            has_reg = False
            if c6 in d["reg_dt_by_code"] and b_ds >= "2020-09-12":
                arr = d["reg_dt_by_code"][c6]
                has_reg = bool(np.searchsorted(arr, b_ds + " 09:25:00", side="right") > np.searchsorted(arr, ds_m10, side="left"))

            hr_t = float(hr10_pit[ti, j]) if np.isfinite(hr10_pit[ti, j]) else np.nan
            hr_t1o = ((1.0 + hr_t) / (1.0 + g_t1) - 1.0) if np.isfinite(hr_t) else np.nan

            rows.append({
                "ti": ti,
                "j": j,
                "date": ds,
                "buy_date": b_ds,
                "ticker": tk,
                "code": c6,
                "in_cal_mid": int(ti in mid_map),
                "in_cal_wide": int(ti in wide_map),
                "is_live_incomplete": int(ti + 2 >= T),
                "sw2_name": sw_nm,
                # Axis 1: Price-Volume & Two-Leg Geometry
                "ret1_t": ret_t,
                "gap_t1": g_t1,
                "cum_drop_2d": (1.0 + ret_t) * (1.0 + g_t1) - 1.0,
                "vol_prev_ratio": float(d["vol_prev_ratio"][ti, j]),
                "vol_ma5_ratio": float(d["vol_ma5_ratio"][ti, j]),
                "vol_ma20_ratio": float(d["vol_ma20_ratio"][ti, j]),
                "amt_ma5_ratio": float(amt_ma5_ratio[ti, j]),
                "amt_ma20_ratio": float(amt_ma20_ratio[ti, j]),
                "upper_shadow_t": float(d["upper_shadow_ratio"][ti, j]),
                "lower_shadow_t": float(d["lower_shadow_ratio"][ti, j]),
                "body_ret_t": float(cr[ti, j] / oraw[ti, j] - 1.0) if oraw[ti, j] > 0 else np.nan,
                "clv_t": float(d["clv"][ti, j]),
                "amp_t": float(d["amp_t"][ti, j]),
                "dist_ma5_t": float(ac[ti, j] / ma5[ti, j] - 1.0) if ma5[ti, j] > 0 else np.nan,
                "dist_ma5_t1o": float(ao[t1, j] / ma5[ti, j] - 1.0) if ma5[ti, j] > 0 else np.nan,
                "dist_ma10_t": float(ac[ti, j] / ma10[ti, j] - 1.0) if ma10[ti, j] > 0 else np.nan,
                "dist_ma10_t1o": float(ao[t1, j] / ma10[ti, j] - 1.0) if ma10[ti, j] > 0 else np.nan,
                "dist_ma20_t1o": float(ao[t1, j] / ma20[ti, j] - 1.0) if ma20[ti, j] > 0 else np.nan,
                "pos60": float(pos60[ti, j]),
                "pos180": float(pos180[ti, j]),
                "hr10_pit_t": hr_t,
                "hr10_pit_t1o": hr_t1o,
                "r20_pre": float(r20_pre[ti, j]),
                "ret1_t_m1": float(r1_m1[ti, j]),
                # Axis 2: Chips & Elasticity
                "is_20cm": int(d["is_20_mat"][ti, j]),
                "pre_zt_flag": int(zt_123[ti, j]),
                "r3_pre": float(r3_pre[ti, j]),
                "zt_cnt_3d": int(zt_cnt_3d[ti, j]),
                "has_ow_123": int(ow_123[ti, j]),
                "float_mv_yi": fmv,
                "log_fmv": float(np.log(max(fmv, 0.1))) if np.isfinite(fmv) else np.nan,
                "amt_t_yi": amt_t / 1e8,
                "log_amt_t": float(np.log(max(amt_t / 1e8, 0.01))),
                "amt20_yi": float(amt20_yi[ti, j]),
                "turn_t": float(turn[ti, j]),
                "turn_shrink_prev": float(turn_shrink_prev[ti, j]),
                "turn_shrink_ma5": float(turn_shrink_ma5[ti, j]),
                "zt_cnt_60": int(zt_cnt_60[ti, j]),
                "close_raw_t": float(cr[ti, j]),
                # Axis 3: Theme, Crowding & Market Context
                "kpl_burst_best_rk": int(k_rk),
                "kpl_burst_plate_cnt": int(kpl_burst_cnt_j.get(j, 0)),
                "kpl_burst_is_rk1": int(k_rk == 1),
                "kpl_burst_is_rk2_3": int(2 <= k_rk <= 3),
                "kpl_burst_zt_leader": int(j in kpl_burst_zt_j),
                "kpl_t_best_rk": int(kpl_t_rk_j.get(j, 99)),
                "sw2_rk20": sw_rk,
                "double_hot_crowd": int((k_rk <= 3) and np.isfinite(sw_rk) and (sw_rk <= 15)),
                "rel_sw2_ret_t": ret_t - float(sw2_ret1_day[ti][j]) if np.isfinite(sw2_ret1_day[ti][j]) else np.nan,
                "intra_sw2_r5_pct": float(intra_sw2_r5_day[ti][j]),
                "has_tox_90d": int(has_tox),
                "has_reg_10d": int(has_reg),
                "has_veto_t1": int(has_tox or has_reg),
                "mkt_ew_ret_t": float(ew_ret[ti]),
                "mkt_nuke_cnt_t": int(dt_tot[ti]),
                "mkt_zt_tot_tm1": int(zt[ti - 1]) if ti > 0 else 0,
                "t1_mkt_gap_med": t1_mkt_gap_med,
            })

    df = pd.DataFrame(rows)
    # Deduplicate renamed corporate alias clones (e.g., 300114 vs 302132)
    has_300114 = set(df.loc[df["code"] == "300114", "date"].astype(str))
    df = df.loc[~((df["code"] == "302132") & (df["date"].astype(str).isin(has_300114)))].copy()
    df["_dup_sig"] = (
        df["date"] + "|" + df["ret1_t"].round(5).astype(str) + "|" + df["gap_t1"].round(5).astype(str) + "|" + df["amt_t_yi"].round(3).astype(str)
    )
    df = df.sort_values(["date", "ticker"]).drop_duplicates("_dup_sig", keep="first").drop(columns=["_dup_sig"]).reset_index(drop=True)
    print(f"[Builder] Mother pool rows after dedup: {len(df)} ({time.time()-t0:.1f}s). Attaching 7+ PIT datasets...")

    cand_codes = set(df["code"].unique())
    cand_tickers = set(df["ticker"].unique())
    cand_dates = set(df["date"].unique())

    # 1. Top10 Lockup -> real_free_mcap_yi (strictly pub_date <= T)
    lock_arr = np.full(len(df), 38.0, dtype=np.float64)
    if TOP10_JSON.exists():
        t10 = json.loads(TOP10_JSON.read_text(encoding="utf-8"))
        t10_parsed = {}
        for c6, recs in t10.items():
            if c6.zfill(6) in cand_codes and recs:
                sr = sorted([(str(r[0])[:10], str(r[1])[:10], float(r[2])) for r in recs if len(r) >= 3], key=lambda x: (x[0], x[1]))
                if sr:
                    t10_parsed[c6.zfill(6)] = sr
        for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
            recs = t10_parsed.get(c6)
            if recs:
                best_rep = ""
                val = np.nan
                for pdt, rdt, lk in recs:
                    if pdt <= ds and rdt >= best_rep:
                        best_rep = rdt
                        val = lk
                if np.isfinite(val):
                    lock_arr[idx] = val
    df["lock_top10_pct"] = lock_arr
    df["real_free_mcap_yi"] = df["float_mv_yi"] * (1.0 - np.clip(lock_arr, 0.0, 95.0) / 100.0)
    df["log_real_fmv"] = np.log(np.maximum(df["real_free_mcap_yi"], 0.1))

    # 2. Valuation PIT (peTTM_pit, pbMRQ_pit)
    val_df = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "peTTM_pit", "pbMRQ_pit"])
    val_df = val_df[val_df["ticker"].isin(cand_tickers) & val_df["date"].isin(cand_dates)].drop_duplicates(["date", "ticker"], keep="last")
    df = df.merge(val_df, on=["date", "ticker"], how="left")
    df["ep_ttm_pit"] = np.where(df["peTTM_pit"] > 0, 1.0 / df["peTTM_pit"], 0.0)
    df["is_loss_pit"] = (df["peTTM_pit"] < 0).astype(int)
    del val_df

    # 3. Margin PIT (pit_avail_date <= T, strictly <= T)
    mar_df = pd.read_parquet(MARGIN_PARQ, columns=["pit_avail_date", "code", "rzye", "rzjme", "rzyezb"])
    mar_df["code"] = mar_df["code"].astype(str).str.zfill(6)
    mar_df = mar_df[mar_df["code"].isin(cand_codes)].sort_values(["code", "pit_avail_date"]).reset_index(drop=True)
    mar_by_code = {c: grp for c, grp in mar_df.groupby("code", sort=False)}
    m_rzyezb = np.full(len(df), np.nan, dtype=np.float64)
    m_rzjme_5d_ratio = np.full(len(df), np.nan, dtype=np.float64)
    m_rzye_chg5d = np.full(len(df), np.nan, dtype=np.float64)
    for idx, (c6, ds, a_yi) in enumerate(zip(df["code"], df["date"], df["amt20_yi"])):
        grp = mar_by_code.get(c6)
        if grp is None:
            continue
        pds = grp["pit_avail_date"].to_numpy()
        pos = int(np.searchsorted(pds, ds, side="right")) - 1
        if pos >= 0:
            m_rzyezb[idx] = float(grp["rzyezb"].iloc[pos])
            lo_pos = max(0, pos - 4)
            rz_5d = float(grp["rzjme"].iloc[lo_pos : pos + 1].sum())
            if np.isfinite(a_yi) and a_yi > 0:
                m_rzjme_5d_ratio[idx] = rz_5d / (a_yi * 1e8 * (pos - lo_pos + 1))
            if pos >= 5:
                base_rz = float(grp["rzye"].iloc[pos - 5])
                if base_rz > 0:
                    m_rzye_chg5d[idx] = float(grp["rzye"].iloc[pos] / base_rz - 1.0)
    df["margin_rzyezb"] = m_rzyezb
    df["margin_rzjme_5d_ratio"] = m_rzjme_5d_ratio
    df["margin_rzye_chg5d"] = m_rzye_chg5d
    del mar_df, mar_by_code

    # 4. Fund Holdings PIT (pit_avail_date <= T)
    fnd_df = pd.read_parquet(FUND_PARQ, columns=["code", "report_date", "pit_avail_date", "hold_pct_float", "fund_cnt_qoq"])
    fnd_df["code"] = fnd_df["code"].astype(str).str.zfill(6)
    fnd_df = fnd_df[fnd_df["code"].isin(cand_codes)].sort_values(["code", "pit_avail_date", "report_date"]).reset_index(drop=True)
    fnd_by_code = {c: grp for c, grp in fnd_df.groupby("code", sort=False)}
    f_hp = np.full(len(df), np.nan, dtype=np.float64)
    f_qoq = np.full(len(df), np.nan, dtype=np.float64)
    for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
        grp = fnd_by_code.get(c6)
        if grp is None:
            continue
        pds = grp["pit_avail_date"].to_numpy()
        pos = int(np.searchsorted(pds, ds, side="right")) - 1
        if pos >= 0:
            f_hp[idx] = float(grp["hold_pct_float"].iloc[pos])
            f_qoq[idx] = float(grp["fund_cnt_qoq"].iloc[pos])
    df["fund_hold_pct"] = f_hp
    df["fund_cnt_qoq"] = f_qoq
    del fnd_df, fnd_by_code

    # 5. Top50 Star PM Holdings PIT (pit_avail_date <= T, 2016-2026)
    t50 = pd.read_parquet(TOP50_PARQ, columns=["stock_code", "quarter", "pit_avail_date", "nav_weight_pct", "is_new_or_heavy_add"])
    t50["code"] = t50["stock_code"].astype(str).str.zfill(6)
    t50 = t50[t50["code"].isin(cand_codes)].copy()
    t50_grp = t50.groupby(["code", "pit_avail_date", "quarter"], as_index=False).agg(
        pm_cnt=("nav_weight_pct", "count"),
        pm_wt=("nav_weight_pct", "sum"),
        pm_add=("is_new_or_heavy_add", "sum"),
    ).sort_values(["code", "pit_avail_date", "quarter"])
    t50_by_code = {c: grp for c, grp in t50_grp.groupby("code", sort=False)}
    pm_cnt_arr = np.zeros(len(df), dtype=np.float64)
    pm_wt_arr = np.zeros(len(df), dtype=np.float64)
    for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
        grp = t50_by_code.get(c6)
        if grp is None:
            continue
        pds = grp["pit_avail_date"].to_numpy()
        pos = int(np.searchsorted(pds, ds, side="right")) - 1
        if pos >= 0:
            latest_q = grp["quarter"].iloc[pos]
            sub_q = grp.iloc[: pos + 1]
            sub_q = sub_q[sub_q["quarter"] == latest_q]
            pm_cnt_arr[idx] = float(sub_q["pm_cnt"].sum())
            pm_wt_arr[idx] = float(sub_q["pm_wt"].sum())
    df["top50_pm_cnt"] = pm_cnt_arr
    df["top50_pm_wt_sum"] = pm_wt_arr
    del t50, t50_grp, t50_by_code

    # 6. Earnings Pre-announcement PIT (NOTICE_DATE <= T within 60d)
    ep = pd.read_parquet(EARN_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    ep["code"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep = ep[ep["code"].isin(cand_codes)].copy()
    ep["nd"] = pd.to_datetime(ep["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    ep = ep.sort_values(["code", "nd"])
    ep_by_code = {c: (g["nd"].to_numpy(), g["PREDICT_TYPE"].to_numpy()) for c, g in ep.groupby("code", sort=False)}
    pos_types = {"预增", "扭亏", "略增", "续盈", "减亏"}
    neg_types = {"预减", "首亏", "续亏", "略减", "增亏"}
    ep_pos = np.zeros(len(df), dtype=np.int8)
    ep_neg = np.zeros(len(df), dtype=np.int8)
    for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
        item = ep_by_code.get(c6)
        if item is None:
            continue
        nds, ptypes = item
        ds_m60 = (pd.Timestamp(ds) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        l = int(np.searchsorted(nds, ds_m60, side="left"))
        r = int(np.searchsorted(nds, ds, side="right"))
        if r > l:
            pt = str(ptypes[r - 1])
            if pt in pos_types:
                ep_pos[idx] = 1
            elif pt in neg_types:
                ep_neg[idx] = 1
    df["earn_pre_pos_60d"] = ep_pos
    df["earn_pre_neg_60d"] = ep_neg
    del ep, ep_by_code

    # 7. Concept & Business Purity PIT (pit_avail_date <= T)
    cb = pd.read_parquet(CONCEPT_PARQ, columns=["record_type", "pit_avail_date", "code", "revenue_pct"])
    cb["code"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["code"].isin(cand_codes) & (cb["record_type"] == "MAINOP_PRODUCT_PIT")].sort_values(["code", "pit_avail_date"])
    cb_by_code = {c: (g["pit_avail_date"].to_numpy(), g["revenue_pct"].to_numpy()) for c, g in cb.groupby("code", sort=False)}
    max_rev = np.full(len(df), np.nan, dtype=np.float64)
    for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
        item = cb_by_code.get(c6)
        if item is None:
            continue
        pds, rvs = item
        r = int(np.searchsorted(pds, ds, side="right"))
        if r > 0:
            latest_d = pds[r - 1]
            vals = rvs[(pds == latest_d) & np.isfinite(rvs)]
            if len(vals) > 0:
                max_rev[idx] = float(np.max(vals))
    df["mainop_max_rev_pct"] = max_rev
    del cb, cb_by_code

    # 8. Broker Reports 60d coverage (publish_date <= T, 2021-2026)
    br = pd.read_parquet(BROKER_PARQ, columns=["publish_date", "code"])
    br["code"] = br["code"].astype(str).str.zfill(6)
    br = br[br["code"].isin(cand_codes)].sort_values(["code", "publish_date"])
    br_by_code = {c: g["publish_date"].to_numpy() for c, g in br.groupby("code", sort=False)}
    br_cnt = np.full(len(df), np.nan, dtype=np.float64)
    for idx, (c6, ds) in enumerate(zip(df["code"], df["date"])):
        if ds < "2021-01-01":
            continue
        arr = br_by_code.get(c6)
        if arr is None:
            br_cnt[idx] = 0.0
            continue
        ds_m60 = (pd.Timestamp(ds) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        br_cnt[idx] = float(np.searchsorted(arr, ds, side="right") - np.searchsorted(arr, ds_m60, side="left"))
    df["broker_cov_60d"] = br_cnt
    del br, br_by_code

    # 9. Flash/IR Industry Heat (2021-2026, SW2 layer at T)
    fh = pd.read_parquet(
        FLASH_HEAT_PARQ,
        columns=["trade_date", "theme_layer", "theme_name", "heat_z_60d", "inst_ind_lead_z", "retail_lag_z", "inst_lead_minus_retail_lag"],
    )
    fh = fh[fh["theme_layer"] == "SW2"].drop(columns=["theme_layer"]).rename(
        columns={
            "trade_date": "date",
            "theme_name": "sw2_name",
            "heat_z_60d": "flash_heat_z60",
            "inst_ind_lead_z": "flash_inst_lead_z",
            "retail_lag_z": "flash_retail_lag_z",
            "inst_lead_minus_retail_lag": "flash_inst_minus_retail",
        }
    ).drop_duplicates(["date", "sw2_name"], keep="last")
    df = df.merge(fh, on=["date", "sw2_name"], how="left")
    del fh

    # 10. ZT Micro Tape 5Y (2021-2026, strictly SQLite mode=ro) for Pool A pre-3d ZT quality
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    zt_rows = con_zt.execute(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, board_count FROM zt_micro_tape"
    ).fetchall()
    con_zt.close()
    zt_map: dict[tuple[str, str], tuple[float, float, int, int]] = {}
    for td, sc, fst, sa, obc, bc in zt_rows:
        c6 = str(sc).zfill(6)
        if c6 in cand_codes:
            zt_map[(str(td), c6)] = (_hhmm_to_mins(fst), float(sa or 0.0), int(obc or 0), int(bc or 1))
    seal_mins = np.full(len(df), np.nan, dtype=np.float64)
    seal_ratio = np.full(len(df), np.nan, dtype=np.float64)
    open_cnt = np.full(len(df), np.nan, dtype=np.float64)
    for idx, (ti, j, c6, ds) in enumerate(zip(df["ti"], df["j"], df["code"], df["date"])):
        if ds < "2021-01-04":
            continue
        for lag in (1, 2, 3):
            tb = ti - lag
            if tb < 0:
                break
            tds = str(dates[tb])
            rec = zt_map.get((tds, c6))
            if rec is not None:
                seal_mins[idx] = rec[0]
                a_zt = float(amt[tb, j])
                seal_ratio[idx] = rec[1] / a_zt if a_zt > 0 else np.nan
                open_cnt[idx] = float(rec[2])
                break
    df["zt_pre_seal_mins"] = seal_mins
    df["zt_pre_seal_amt_ratio"] = seal_ratio
    df["zt_pre_open_cnt"] = open_cnt
    del zt_rows, zt_map

    # 11. Xueqiu & Eastmoney Guba PIT Heat (T-1 full + T <= 15:00:00, SQLite mode=ro)
    xq_pre15: dict[tuple[str, str], int] = defaultdict(int)
    xq_full: dict[tuple[str, str], int] = defaultdict(int)
    gb_pre15: dict[tuple[str, str], int] = defaultdict(int)
    gb_full: dict[tuple[str, str], int] = defaultdict(int)
    con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    for sym, ds_p, hms_p in con_xg.execute(
        "SELECT symbol, substr(created_time_str,1,10), substr(created_time_str,12,8) FROM xueqiu_posts WHERE created_time_str >= '2020-11-01' AND created_time_str <= '2026-11-13 23:59:59'"
    ):
        c6 = str(sym)[-6:].zfill(6)
        if c6 in cand_codes:
            xq_full[(c6, ds_p)] += 1
            if hms_p <= "15:00:00":
                xq_pre15[(c6, ds_p)] += 1
    for sc, ds_p, hms_p in con_xg.execute(
        "SELECT sec_code, substr(pub_time,1,10), substr(pub_time,12,8) FROM guba_posts WHERE pub_time >= '2020-11-01' AND pub_time <= '2026-11-12 23:59:59'"
    ):
        c6 = str(sc).zfill(6)
        if c6 in cand_codes:
            gb_full[(c6, ds_p)] += 1
            if hms_p <= "15:00:00":
                gb_pre15[(c6, ds_p)] += 1
    con_xg.close()

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    for src, sym, dt_s in con_cm.execute(
        "SELECT source, symbol, pub_datetime_cst FROM community_posts WHERE source IN ('xueqiu','eastmoney_guba') AND pub_datetime_cst >= '2026-11-13 00:00:00'"
    ):
        c6 = str(sym or "")[-6:].zfill(6)
        if c6 not in cand_codes:
            continue
        ds_p, hms_p = str(dt_s)[:10], str(dt_s)[11:19]
        if src == "xueqiu" and ds_p >= "2026-11-14":
            xq_full[(c6, ds_p)] += 1
            if hms_p <= "15:00:00":
                xq_pre15[(c6, ds_p)] += 1
        elif src == "eastmoney_guba" and ds_p >= "2026-11-13":
            gb_full[(c6, ds_p)] += 1
            if hms_p <= "15:00:00":
                gb_pre15[(c6, ds_p)] += 1
    con_cm.close()

    xq_ratio = np.full(len(df), np.nan, dtype=np.float64)
    gb_ratio = np.full(len(df), np.nan, dtype=np.float64)
    xq_2d_cnt = np.full(len(df), np.nan, dtype=np.float64)
    for idx, (ti, c6, ds) in enumerate(zip(df["ti"], df["code"], df["date"])):
        if ds < "2021-01-04":
            continue
        c_2d = xq_pre15.get((c6, ds), 0) + (xq_full.get((c6, str(dates[ti - 1])), 0) if ti > 0 else 0)
        ma20_xq = np.mean([xq_full.get((c6, str(dates[k])), 0) for k in range(max(0, ti - 20), ti)]) if ti > 0 else 0.0
        xq_2d_cnt[idx] = float(c_2d)
        xq_ratio[idx] = float(c_2d) / max(2.0 * ma20_xq, 0.5)

        g_2d = gb_pre15.get((c6, ds), 0) + (gb_full.get((c6, str(dates[ti - 1])), 0) if ti > 0 else 0)
        ma20_gb = np.mean([gb_full.get((c6, str(dates[k])), 0) for k in range(max(0, ti - 20), ti)]) if ti > 0 else 0.0
        gb_ratio[idx] = float(g_2d) / max(2.0 * ma20_gb, 1.0)
    df["xq_2d_cnt"] = xq_2d_cnt
    df["xq_heat_ratio_t"] = xq_ratio
    df["gb_heat_ratio_t"] = gb_ratio

    # Simulate exits
    ex_res = simulate_t1_lowopen_exits(df["ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32), d)
    for k, v in ex_res.items():
        df[k] = v

    print(f"[Builder Done] Dataset shape={df.shape} ready in {time.time()-t0:.1f}s.")
    return df, {"cal_mid_n": len(mid_map), "cal_wide_n": len(wide_map)}

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_scored_20cm.py — Compute real-time 5m features, amplification factors, and fixed/ZT-ride exits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _lib import CACHE_DIR, DAILY_TRUTH_PQ, PRIOR_CACHE, assert_no_forbidden, pwl  # noqa: E402


def _bar_start_hhmm(bar_end: int) -> int:
    if bar_end == 1305:
        return 1300
    mins = (bar_end // 100) * 60 + (bar_end % 100) - 5
    return (mins // 60) * 100 + (mins % 60)


def build_20cm_scored_pool(keep_post_mode: str = "first") -> pd.DataFrame:
    c20 = pd.read_parquet(CACHE_DIR / "pit_20cm_candidates.parquet")
    b5 = pd.read_parquet(CACHE_DIR / "intraday_5m_20cm_full.parquet")
    truth = pd.read_parquet(DAILY_TRUTH_PQ)
    truth_20 = truth[truth["is_20cm"]].copy()

    # Also attach prev_fund_cnt from pit_panel for inst proxy
    pp_fund = pd.read_parquet(
        Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_pit_upgrade_20261204/_cache/pit_panel_2025_2026.parquet"),
        columns=["dt", "c6", "prev_fund_cnt", "prev_top50_pm_cnt"],
    )
    c20 = c20.merge(pp_fund, on=["dt", "c6"], how="left")
    c20["prev_fund_cnt"] = c20["prev_fund_cnt"].fillna(0.0)
    c20["prev_top50_pm_cnt"] = c20["prev_top50_pm_cnt"].fillna(0.0)

    # Mark stratified Q1..Q5 rows from prior unbiased manifest if present
    man_pq = PRIOR_CACHE / "fetch_manifest.parquet"
    strat_pairs: set[tuple[str, str]] = set()
    if man_pq.exists():
        man = pd.read_parquet(man_pq, columns=["dt", "c6", "sample_type"])
        strat_pairs = set(zip(man.loc[man["sample_type"] == "stratified_q1_q5", "dt"],
                              man.loc[man["sample_type"] == "stratified_q1_q5", "c6"]))

    b5["c6"] = b5["c6"].astype(str).str.zfill(6)
    b5["dt"] = b5["dt"].astype(str).str[:10]
    b5.sort_values(["c6", "dt", "hhmm_int"], inplace=True)
    bars_map: dict[tuple[str, str], np.ndarray] = {}
    for (c6, dt), grp in b5.groupby(["c6", "dt"], sort=False):
        arr = grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
        if len(arr) >= 8:
            bars_map[(c6, dt)] = arr

    truth_20.sort_values(["c6", "dt"], kind="mergesort", inplace=True)
    dts_all = sorted(truth["dt"].unique().tolist())
    d2idx_global = {d: i for i, d in enumerate(dts_all)}
    truth_map: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    by_c: dict[str, tuple[list[str], dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in truth_20.groupby("c6", sort=False):
        ds = grp["dt"].tolist()
        by_c[c6] = (
            ds, {d: i for i, d in enumerate(ds)},
            grp["adj_open"].to_numpy(np.float64),
            grp["adj_c"].to_numpy(np.float64),
            grp["adjf"].to_numpy(np.float64),
            grp["is_dt_exact"].fillna(False).to_numpy(bool),
            grp["is_zt"].fillna(False).to_numpy(bool),
        )
        for r in grp.itertuples(index=False):
            truth_map[(str(r.c6), str(r.dt))] = (float(r.open), float(r.close), float(r.adjf), float(r.pre_c))

    # Filter c20 to rows that have 5m bars
    c20["week"] = pd.to_datetime(c20["dt"]).dt.strftime("%G-W%V")
    c20["is_stratified"] = [((d, c) in strat_pairs) for d, c in zip(c20["dt"], c20["c6"])]
    if keep_post_mode == "first":
        c20 = c20.sort_values(["dt", "c6", "parsed_time", "topic_hash"]).drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    else:
        c20 = c20.sort_values(["dt", "c6", "parsed_time", "topic_hash"]).reset_index(drop=True)

    rows = []
    for r in c20.itertuples(index=False):
        key = (r.c6, r.dt)
        arr = bars_map.get(key)
        tinfo = truth_map.get(key)
        c_pack = by_c.get(r.c6)
        if arr is None or tinfo is None or c_pack is None:
            continue
        d_open, d_close, d_adjf, pre_c = tinfo
        if not (np.isfinite(pre_c) and pre_c > 0 and np.isfinite(d_open) and d_open > 0):
            continue

        arr_orig_open = arr[0, 1]
        if arr_orig_open > 0 and abs(arr_orig_open / d_open - 1.0) > 0.02:
            sc = d_open / arr_orig_open
            arr = arr.copy()
            arr[:, 1:5] *= sc

        post_hhmm = int(r.hhmm_int)
        hh_col = arr[:, 0].astype(int)
        starts = np.array([_bar_start_hhmm(int(h)) for h in hh_col], dtype=int)
        closed_mask = hh_col <= post_hhmm
        buy_candidates = np.where(starts >= post_hhmm)[0]
        if len(buy_candidates) == 0:
            continue
        bi_bar = int(buy_candidates[0])
        buy_open = float(arr[bi_bar, 1])
        buy_low = float(arr[bi_bar, 3])
        buy_close = float(arr[bi_bar, 4])
        if buy_open <= 0:
            continue

        if np.any(closed_mask):
            c_arr = arr[closed_mask]
            close_now = float(c_arr[-1, 4])
            high_sofar = float(np.max(c_arr[:, 2]))
            low_sofar = float(np.min(c_arr[:, 3]))
            cum_vol = float(np.sum(c_arr[:, 5]))
            cum_amt = float(np.sum(c_arr[:, 6]))
            vwap_now = (cum_amt / cum_vol) if cum_vol > 0 else close_now
            if arr_orig_open > 0 and abs(arr_orig_open / d_open - 1.0) > 0.02:
                vwap_now = vwap_now * (d_open / arr_orig_open)
            recent_amt = float(np.mean(c_arr[-min(3, len(c_arr)):, 6]))
        else:
            close_now = d_open
            high_sofar = d_open
            low_sofar = d_open
            vwap_now = d_open
            recent_amt = float(r.prev_amt_yi or 2.0) * 1e8 / 48.0

        # Physical 20cm limit-up unbuyable filter STRICTLY at post time & buy bar open
        zt_px = np.floor(pre_c * 1.20 * 100.0 + 0.5) / 100.0
        if close_now >= zt_px - 0.011 or buy_open >= zt_px - 0.011 or (buy_low >= zt_px - 0.011 and buy_close >= zt_px - 0.011):
            continue

        ret_now = close_now / pre_c - 1.0
        dist_vwap = (close_now - vwap_now) / max(vwap_now, 1e-6)
        day_pos = (close_now - low_sofar) / max(high_sofar - low_sofar, 0.005)
        prev_5m_base = max(float(r.prev_amt_yi or 1.5) * 1e8 / 48.0, 1e5)
        vol_slope = recent_amt / prev_5m_base

        buy_ao = buy_open * d_adjf
        ds, d2i, aos, acs, _, dts_f, zts_f = c_pack
        idx_t = d2i.get(r.dt)
        if idx_t is None:
            continue

        def _get_fixed_exit(horizon: int) -> tuple[float, str]:
            ei = idx_t + horizon
            if ei >= len(ds):
                return np.nan, ""
            g_t = d2idx_global.get(r.dt, -1)
            g_e = d2idx_global.get(ds[ei], -1)
            if g_t < 0 or g_e < 0 or (g_e - g_t) > horizon + 5:
                return np.nan, ""
            while ei + 1 < len(ds) and dts_f[ei]:
                ei += 1
            return float(acs[ei] / buy_ao - 1.0), ds[ei]

        def _get_zt_ride_exit(max_h: int = 5) -> tuple[float, str]:
            # Start at T+1; if T+1 closes at 20cm limit-up, keep holding until first non-ZT close (<= T+max_h)
            ei = idx_t + 1
            if ei >= len(ds):
                return np.nan, ""
            g_t = d2idx_global.get(r.dt, -1)
            if g_t < 0 or (d2idx_global.get(ds[ei], -1) - g_t) > 6:
                return np.nan, ""
            while ei + 1 < len(ds) and (ei - idx_t) < max_h and zts_f[ei]:
                ei += 1
            while ei + 1 < len(ds) and dts_f[ei]:
                ei += 1
            return float(acs[ei] / buy_ao - 1.0), ds[ei]

        ret_t1, ex_t1 = _get_fixed_exit(1)
        ret_t3, ex_t3 = _get_fixed_exit(3)
        ret_t5, ex_t5 = _get_fixed_exit(5)
        ret_ztride, ex_ztride = _get_zt_ride_exit(5)

        rows.append({
            "dt": r.dt, "week": r.week, "c6": r.c6, "parsed_time": r.parsed_time,
            "hhmm_int": post_hhmm, "buy_bar_hhmm": int(arr[bi_bar, 0]),
            "is_stratified": bool(r.is_stratified), "pre_v2_67": float(r.pre_v2_67),
            "category": r.category, "hardness": r.hardness, "n_tk": int(r.n_tk),
            "kpl_plate": r.kpl_plate, "sw2": r.sw2,
            "prev_stk_amt_mkt_bps": float(r.prev_stk_amt_mkt_bps or 0.0),
            "prev_ret_5d": float(r.prev_ret_5d or 0.0),
            "buy_open": buy_open, "buy_ao": buy_ao, "close_now": close_now,
            "ret_now": ret_now, "dist_vwap": dist_vwap, "day_pos": day_pos, "vol_slope": vol_slope,
            "f_focus": float(r.f_focus), "f_scarcity": float(r.f_scarcity),
            "f_solid": float(r.f_solid), "f_resonance": float(r.f_resonance), "f_fresh": float(r.f_fresh),
            "f_kpl_solid": float(r.f_kpl_solid), "f_kpl_acc": float(r.f_kpl_acc),
            "f_roll_1_4w": float(r.f_roll_1_4w), "f_pre_cap": float(r.f_pre_cap),
            "us_tech_dd60": float(r.us_tech_dd60 if np.isfinite(r.us_tech_dd60) else 0.0),
            "us_tech_ma20_dev": float(r.us_tech_ma20_dev if np.isfinite(r.us_tech_ma20_dev) else 0.0),
            "us_tech_ret20": float(r.us_tech_ret20 if np.isfinite(r.us_tech_ret20) else 0.0),
            "is_rpt_60d": float(r.is_rpt_60d), "is_rpt_180d": float(r.is_rpt_180d),
            "is_sol_60d": float(r.is_sol_60d), "brk_cnt_90d": float(r.brk_cnt_90d),
            "prev_fund_cnt": float(r.prev_fund_cnt),
            "prev_real_free_mcap_yi": float(r.prev_real_free_mcap_yi if np.isfinite(r.prev_real_free_mcap_yi) else 30.0),
            "prev_ret_60d": float(r.prev_ret_60d if np.isfinite(r.prev_ret_60d) else 0.0),
            "prev_ret_120d": float(r.prev_ret_120d if np.isfinite(r.prev_ret_120d) else 0.0),
            "prev_ret_250d": float(r.prev_ret_250d if np.isfinite(r.prev_ret_250d) else 0.0),
            "prev_zt20_cnt_60d": float(r.prev_zt20_cnt_60d if np.isfinite(r.prev_zt20_cnt_60d) else 0.0),
            "prev_zt20_cnt_250d": float(r.prev_zt20_cnt_250d if np.isfinite(r.prev_zt20_cnt_250d) else 0.0),
            "intra_theme_tk_sofar": float(r.intra_theme_tk_sofar),
            "intra_theme_solid_sofar": float(r.intra_theme_solid_sofar),
            "ret_t1_close": ret_t1, "exit_dt_t1": ex_t1,
            "ret_t3_close": ret_t3, "exit_dt_t3": ex_t3,
            "ret_t5_close": ret_t5, "exit_dt_t5": ex_t5,
            "ret_ztride": ret_ztride, "exit_dt_ztride": ex_ztride,
        })

    out = pd.DataFrame(rows)
    assert_no_forbidden(out, "scored_20cm_pool")
    out.to_parquet(CACHE_DIR / "scored_20cm_pool.parquet", index=False)
    print(f"[step3] Built scored_20cm_pool: n={len(out):,} (DEV={(out['dt']<='2025-12-31').sum():,}, OOS={(out['dt']>='2026-01-01').sum():,})", flush=True)
    return out


if __name__ == "__main__":
    build_20cm_scored_pool()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_intraday_5m_scoring.py — Align 5m bars strictly <= parsed_time, score, and compute forward returns."""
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

from _lib import CACHE_DIR, pwl  # noqa: E402


def _bar_start_hhmm(bar_end: int) -> int:
    if bar_end == 1305:
        return 1300
    mins = (bar_end // 100) * 60 + (bar_end % 100) - 5
    return (mins // 60) * 100 + (mins % 60)


def build_scored_trades() -> pd.DataFrame:
    cand = pd.read_parquet(CACHE_DIR / "intraday_candidates_pit.parquet")
    man = pd.read_parquet(CACHE_DIR / "fetch_manifest.parquet", columns=["dt", "c6", "sample_type", "week"])
    b5 = pd.read_parquet(CACHE_DIR / "intraday_5m_unbiased.parquet")
    truth = pd.read_parquet(CACHE_DIR / "daily_truth_2025_2026.parquet")

    # Build lookup of 5m arrays per (c6, dt)
    b5["c6"] = b5["c6"].astype(str).str.zfill(6)
    b5["dt"] = b5["dt"].astype(str).str[:10]
    b5.sort_values(["c6", "dt", "hhmm_int"], inplace=True)
    bars_map: dict[tuple[str, str], np.ndarray] = {}
    for (c6, dt), grp in b5.groupby(["c6", "dt"], sort=False):
        arr = grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
        if len(arr) >= 8:
            bars_map[(c6, dt)] = arr

    # Build daily truth lookup per c6 for multi-horizon exits (with is_dt_exact deferral)
    truth.sort_values(["c6", "dt"], kind="mergesort", inplace=True)
    dts_all = sorted(truth["dt"].unique().tolist())
    d2idx_global = {d: i for i, d in enumerate(dts_all)}
    truth_map: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    by_c: dict[str, tuple[list[str], dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in truth.groupby("c6", sort=False):
        ds = grp["dt"].tolist()
        by_c[c6] = (
            ds, {d: i for i, d in enumerate(ds)},
            grp["adj_open"].to_numpy(np.float64),
            grp["adj_c"].to_numpy(np.float64),
            grp["adjf"].to_numpy(np.float64),
            grp["is_dt_exact"].fillna(False).to_numpy(bool),
        )
        for r in grp.itertuples(index=False):
            truth_map[(str(r.c6), str(r.dt))] = (float(r.open), float(r.close), float(r.adjf), float(r.pre_c))

    # Filter candidates to fetched manifest pairs and keep causal FIRST post OR earliest high-info post?
    # Wait: take FIRST post on (dt, c6) for unbiased Q1..Q5, and also test best causal post <= 14:45!
    # Here we keep ALL posts in manifest pairs, then evaluate on first_post (deduped) cleanly.
    sub = cand.merge(man[["dt", "c6", "sample_type", "week"]], on=["dt", "c6"], how="inner").copy()
    # Keep earliest post per (dt, c6) for zero within-day post selection bias
    sub.sort_values(["dt", "c6", "parsed_time", "topic_hash"], inplace=True)
    sub = sub.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

    rows = []
    for r in sub.itertuples(index=False):
        key = (r.c6, r.dt)
        arr = bars_map.get(key)
        tinfo = truth_map.get(key)
        c_pack = by_c.get(r.c6)
        if arr is None or tinfo is None or c_pack is None:
            continue
        d_open, d_close, d_adjf, pre_c = tinfo
        if not (np.isfinite(pre_c) and pre_c > 0 and np.isfinite(d_open) and d_open > 0):
            continue

        # Rescale 5m bars if Baostock unadjusted open differs from daily raw open (e.g. dividend precision)
        if arr[0, 1] > 0 and abs(arr[0, 1] / d_open - 1.0) > 0.02:
            sc = d_open / arr[0, 1]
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
            # If rescaled prices, align vwap with close_now scale
            if arr is not bars_map[key] and arr[0, 1] > 0:
                vwap_now = vwap_now * (d_open / bars_map[key][0, 1])
            recent_amt = float(np.mean(c_arr[-min(3, len(c_arr)):, 6]))
        else:
            close_now = d_open
            high_sofar = d_open
            low_sofar = d_open
            vwap_now = d_open
            recent_amt = float(r.prev_amt_yi or 2.0) * 1e8 / 48.0

        # Physical limit-up unbuyable filter STRICTLY at post time & buy bar open (never peeks at day close!)
        lim_mult = 1.20 if bool(r.is_20cm) else 1.10
        zt_px = np.floor(pre_c * lim_mult * 100.0 + 0.5) / 100.0
        if close_now >= zt_px - 0.011 or buy_open >= zt_px - 0.011 or (buy_low >= zt_px - 0.011 and buy_close >= zt_px - 0.011):
            continue

        # Pillar 3: Real-time 5m Microstructure Continuous Score (0 - 30)
        ret_now = close_now / pre_c - 1.0
        r_norm = ret_now / (0.20 if bool(r.is_20cm) else 0.10)
        f_5m_ret = float(pwl(r_norm, [-0.50, -0.15, 0.10, 0.45, 0.70, 0.95], [0.10, 0.25, 0.70, 1.00, 0.60, 0.15]))
        dist_vwap = (close_now - vwap_now) / max(vwap_now, 1e-6)
        day_pos = (close_now - low_sofar) / max(high_sofar - low_sofar, 0.005)
        f_5m_vwap = 0.6 * float(pwl(dist_vwap, [-0.03, -0.005, 0.005, 0.025, 0.06], [0.10, 0.40, 0.85, 1.00, 0.40])) + 0.4 * float(np.clip(day_pos, 0.0, 1.0))
        prev_5m_base = max(float(r.prev_amt_yi or 1.5) * 1e8 / 48.0, 1e5)
        vol_slope = recent_amt / prev_5m_base
        f_5m_vol = float(np.clip(np.log1p(max(vol_slope, 0.0)) / np.log1p(5.0), 0.0, 1.0))
        score_5m_30 = 10.0 * f_5m_ret + 10.0 * f_5m_vwap + 10.0 * f_5m_vol

        # Exit returns (all adjusted cleanly via buy_ao = buy_open * d_adjf)
        buy_ao = buy_open * d_adjf
        ret_t0_close = d_close / buy_open - 1.0
        ds, d2i, aos, acs, _, dts_f = c_pack
        idx_t = d2i.get(r.dt)
        if idx_t is None:
            continue

        def _get_exit(horizon: int) -> tuple[float, str]:
            ei = idx_t + horizon
            if ei >= len(ds):
                return np.nan, ""
            # Check contiguous calendar (avoid giant suspension jump > 10 trading days)
            g_t = d2idx_global.get(r.dt, -1)
            g_e = d2idx_global.get(ds[ei], -1)
            if g_t < 0 or g_e < 0 or (g_e - g_t) > horizon + 5:
                return np.nan, ""
            while ei + 1 < len(ds) and dts_f[ei]:
                ei += 1
            return float(acs[ei] / buy_ao - 1.0), ds[ei]

        ret_t1_open = float(aos[idx_t + 1] / buy_ao - 1.0) if (idx_t + 1 < len(ds) and d2idx_global.get(ds[idx_t + 1], -99) - d2idx_global.get(r.dt, 0) <= 3) else np.nan
        ret_t1_close, exit_dt_t1 = _get_exit(1)
        ret_t3_close, exit_dt_t3 = _get_exit(3)
        ret_t5_close, exit_dt_t5 = _get_exit(5)

        total_score = float(r.score_info_35) + float(r.score_theme_35) + score_5m_30
        rows.append({
            "dt": r.dt, "week": r.week, "c6": r.c6, "parsed_time": r.parsed_time,
            "hhmm_int": post_hhmm, "buy_bar_hhmm": int(arr[bi_bar, 0]),
            "sample_type": r.sample_type, "is_20cm": bool(r.is_20cm),
            "category": r.category, "hardness": r.hardness, "n_tk": int(r.n_tk),
            "kpl_plate": r.kpl_plate, "sw2": r.sw2,
            "prev_stk_amt_mkt_bps": float(r.prev_stk_amt_mkt_bps or 0.0),
            "prev_is_zt": bool(r.prev_is_zt), "prev_ret_5d": float(r.prev_ret_5d or 0.0),
            "buy_open": buy_open, "close_now": close_now, "ret_now": ret_now,
            "dist_vwap": dist_vwap, "day_pos": day_pos, "vol_slope": vol_slope,
            "f_focus": float(r.f_focus), "f_scarcity": float(r.f_scarcity),
            "f_solid": float(r.f_solid), "f_resonance": float(r.f_resonance), "f_fresh": float(r.f_fresh),
            "f_kpl_solid": float(r.f_kpl_solid), "f_kpl_acc": float(r.f_kpl_acc),
            "f_roll_1_4w": float(r.f_roll_1_4w), "f_pre_cap": float(r.f_pre_cap),
            "f_5m_ret": f_5m_ret, "f_5m_vwap": f_5m_vwap, "f_5m_vol": f_5m_vol,
            "score_info_35": float(r.score_info_35),
            "score_theme_35": float(r.score_theme_35),
            "score_5m_30": score_5m_30,
            "score": total_score,
            "ret_t0_close": ret_t0_close, "ret_t1_open": ret_t1_open,
            "ret_t1_close": ret_t1_close, "ret_t3_close": ret_t3_close, "ret_t5_close": ret_t5_close,
            "exit_dt": exit_dt_t1 if exit_dt_t1 else r.dt,
            "exit_dt_t3": exit_dt_t3, "exit_dt_t5": exit_dt_t5,
        })

    out = pd.DataFrame(rows)
    out.to_parquet(CACHE_DIR / "scored_intraday_trades.parquet", index=False)
    print(f"[step3] Built scored_intraday_trades: n={len(out):,} (strat={(out['sample_type']=='stratified_q1_q5').sum():,}, top={(out['sample_type']=='top_pre5m').sum():,})", flush=True)
    return out


if __name__ == "__main__":
    build_scored_trades()

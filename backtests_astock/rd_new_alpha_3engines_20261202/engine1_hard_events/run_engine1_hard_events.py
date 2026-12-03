#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Engine 1: Hard-Announcement Event-Driven Dual Sub-Strategies (Strictly Causal PIT Backtest)
- Sub-strategy 1A: M&A / Control Change / Restructuring Suspension Resumption
  (BP1: First Non-Yizi Open; BP2: First Open Day Turnover-ZT -> Next-Day Open; BP3: Day1 Non-Yizi High Open)
- Sub-strategy 1B: Earnings Preannounce Positive Surprise Gap-Up PEAD (2016-2026 Strict PIT)

Outputs (exclusive directory):
  sim-portfolio/backtests_astock/rd_new_alpha_3engines_20261202/engine1_hard_events/
    - summary.json
    - trades_best.csv
    - report.md

Zero yfinance (D12). Zero writes outside exclusive output directory. All SQLite opened with ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import gc
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_new_alpha_3engines_20261202/engine1_hard_events"
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
TRD_DAYS_YEAR = 242.0


def round2(x: np.ndarray | float) -> np.ndarray | float:
    return np.floor(np.asarray(x, dtype=np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    eps = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return round(eps[0], 2) if eps else 0.0, round(eps[1], 2) if len(eps) > 1 else 0.0


def load_csi300(cal: list[str]) -> pd.DataFrame:
    c1 = pd.read_parquet(SIM / "output/extreme_commodities_3ring_backtest_20261125/data_cache/csi300.parquet").reset_index()
    c1["dt"] = pd.to_datetime(c1["date"]).dt.strftime("%Y-%m-%d")
    c2 = pd.read_parquet(SIM / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
    c2["dt"] = pd.to_datetime(c2["date"]).dt.strftime("%Y-%m-%d")
    c = pd.concat([c1[["dt", "csi300_open", "csi300_close"]], c2[["dt", "csi300_open", "csi300_close"]]], ignore_index=True)
    c = c.sort_values("dt").drop_duplicates("dt", keep="last")
    c = c.set_index("dt").reindex(cal).ffill().reset_index()
    c["c300_ret1"] = c["csi300_close"] / c["csi300_close"].shift(1) - 1.0
    c["c300_ret5"] = c["csi300_close"] / c["csi300_close"].shift(5) - 1.0
    c["c300_ret20"] = c["csi300_close"] / c["csi300_close"].shift(20) - 1.0
    c["c300_ma60"] = c["csi300_close"].rolling(60, min_periods=20).mean()
    c["c300_above_ma60"] = (c["csi300_close"] > c["c300_ma60"]).astype(int)
    return c


def load_daily_context() -> dict[str, Any]:
    t0 = time.time()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "qfq_factor"]
    ad1 = pd.read_parquet(DATA / "cn_hk_price_db/a_daily.parquet", columns=cols)
    ad2 = pd.read_parquet(DATA / "cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    ad = pd.concat([ad1, ad2], ignore_index=True)
    del ad1, ad2
    gc.collect()

    ad["dt"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad[(ad["dt"] >= "2015-01-01") & (~ad["ticker"].str.endswith(".BJ"))].sort_values(["ticker", "dt"]).drop_duplicates(["ticker", "dt"])
    ad["c6"] = ad["ticker"].str[:6]

    val = pd.read_parquet(
        DATA / "a_valuation_isst_pit_2015_2026.parquet",
        columns=["date", "ticker", "isST", "float_mv_yi", "total_mv_yi", "peTTM_pit"],
    )
    val["dt"] = pd.to_datetime(val["date"]).dt.strftime("%Y-%m-%d")
    val = val[val["dt"] >= "2015-01-01"].drop_duplicates(["ticker", "dt"])
    ad = ad.merge(val[["dt", "ticker", "isST", "float_mv_yi", "total_mv_yi", "peTTM_pit"]], on=["dt", "ticker"], how="left")
    del val
    gc.collect()

    ad["isST"] = ad.groupby("ticker")["isST"].ffill().fillna(0).astype(int)
    for col in ("float_mv_yi", "total_mv_yi", "peTTM_pit"):
        ad[col] = ad.groupby("ticker")[col].ffill()

    cal = sorted(ad.groupby("dt")["ticker"].count().pipe(lambda s: s[s >= 1000]).index.tolist())
    d2i = {d: i for i, d in enumerate(cal)}
    ad["ti"] = ad["dt"].map(d2i)
    ad = ad.dropna(subset=["ti"]).copy()
    ad["ti"] = ad["ti"].astype(int)

    ad = ad[(ad["amount"] > 0) & (ad["volume"] > 0) & (ad["close"] > 0)].sort_values(["ticker", "ti"]).reset_index(drop=True)
    g = ad.groupby("ticker", sort=False)
    ad["row_num"] = g.cumcount()
    ad["prev_ti"] = g["ti"].shift(1)
    ad["prev_dt"] = g["dt"].shift(1)
    ad["gap_td"] = ad["ti"] - ad["prev_ti"] - 1
    ad["pre_ac"] = g["adj_close"].shift(1)
    ad["pre_c_on_t"] = ad["pre_ac"] * ad["qfq_factor"]
    ad["scale"] = ad["adj_close"] / ad["close"]
    ad["ao"] = ad["open"] * ad["scale"]
    ad["ah"] = ad["high"] * ad["scale"]
    ad["al"] = ad["low"] * ad["scale"]
    ad["ac"] = ad["adj_close"]
    ad["gap"] = ad["ao"] / ad["pre_ac"] - 1.0
    ad["ret"] = ad["ac"] / ad["pre_ac"] - 1.0

    is_20 = ad["c6"].str.startswith(("300", "301", "302", "688", "689"))
    is_gem_pre = ad["c6"].str.startswith(("300", "301", "302")) & (ad["dt"] < "2020-08-24")
    ad["lim"] = np.where(is_20 & (~is_gem_pre), 0.20, np.where(ad["isST"] == 1, 0.05, 0.10))
    ad["zt_px"] = round2(ad["pre_c_on_t"] * (1.0 + ad["lim"]))
    ad["dt_px"] = round2(ad["pre_c_on_t"] * (1.0 - ad["lim"]))
    ad["is_zt"] = (ad["close"] >= ad["zt_px"] - 0.005) & (ad["close"] >= ad["high"] - 1e-4)
    ad["is_dt"] = (ad["close"] <= ad["dt_px"] + 0.005) & (ad["close"] <= ad["low"] + 1e-4)
    ad["is_yizi_zt"] = ad["is_zt"] & (ad["open"] >= ad["zt_px"] - 0.005) & (np.abs(ad["high"] - ad["low"]) <= np.maximum(ad["high"] * 1e-4, 1e-4))
    ad["is_yizi_dt"] = ad["is_dt"] & (ad["open"] <= ad["dt_px"] + 0.005) & (np.abs(ad["high"] - ad["low"]) <= np.maximum(ad["high"] * 1e-4, 1e-4))

    ad["ma5_cur"] = g["ac"].rolling(5, min_periods=3).mean().reset_index(level=0, drop=True)
    ad["pre_ret_5d"] = ad["pre_ac"] / g["adj_close"].shift(6) - 1.0
    ad["pre_ret_20d"] = ad["pre_ac"] / g["adj_close"].shift(21) - 1.0
    ad["pre_ret_60d"] = ad["pre_ac"] / g["adj_close"].shift(61) - 1.0
    ad["pre_ret1"] = g["ret"].shift(1)
    ad["pre_float_mv_yi"] = g["float_mv_yi"].shift(1)
    ad["pre_total_mv_yi"] = g["total_mv_yi"].shift(1)
    ad["pre_pe_ttm"] = g["peTTM_pit"].shift(1)
    ad["amt_ma20_pre"] = g["amount"].shift(1).groupby(ad["ticker"], sort=False).rolling(20, min_periods=10).mean().reset_index(level=0, drop=True)
    ad["amt_20d_yi"] = ad["amt_ma20_pre"] / 1e8

    hi180 = g["ah"].shift(1).groupby(ad["ticker"], sort=False).rolling(180, min_periods=40).max().reset_index(level=0, drop=True)
    lo180 = g["al"].shift(1).groupby(ad["ticker"], sort=False).rolling(180, min_periods=40).min().reset_index(level=0, drop=True)
    ad["pos_180d"] = (ad["pre_ac"] - lo180) / np.maximum(1e-6, hi180 - lo180)

    c300 = load_csi300(cal)
    mkt_raw = ad[ad["isST"] == 0].groupby("dt").agg(
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_up_ratio=("ret", lambda s: float((s > 0).mean())),
    ).reindex(cal).fillna(0.0).reset_index().rename(columns={"index": "dt"})
    mkt = mkt_raw.merge(c300, on="dt", how="left")
    for col in ("mkt_zt_cnt", "mkt_up_ratio", "c300_ret1", "c300_ret5", "c300_ret20", "c300_above_ma60"):
        mkt[f"{col}_pre"] = mkt[col].shift(1)

    tks = ad["ticker"].to_numpy()
    starts = np.flatnonzero(np.concatenate([[True], tks[1:] != tks[:-1]]))
    ends = np.concatenate([starts[1:], [len(ad)]])
    tk_bounds = {tks[s]: (int(s), int(e)) for s, e in zip(starts, ends)}
    tk_dt_idx = {k: v for k, v in zip(zip(ad["ticker"], ad["dt"]), range(len(ad)))}
    c6_dt_idx = {k: v for k, v in zip(zip(ad["c6"], ad["dt"]), range(len(ad)))}

    print(f"[Load] Context built in {time.time()-t0:.1f}s ({len(ad)} rows, {len(cal)} trading days)")
    return {
        "ad": ad, "cal": cal, "cal_arr": np.array(cal, dtype="<U10"), "d2i": d2i,
        "mkt": mkt, "tk_bounds": tk_bounds, "tk_dt_idx": tk_dt_idx, "c6_dt_idx": c6_dt_idx,
    }


def trace_trade_mtm(
    ctx: dict[str, Any], bi: int, e: int, exit_mode: str, rt_bps: float
) -> tuple[float, int, str, list[tuple[int, float]], float]:
    ad = ctx["ad"]
    ao = ad["ao"].to_numpy()
    ah = ad["ah"].to_numpy()
    ac = ad["ac"].to_numpy()
    pre_ac = ad["pre_ac"].to_numpy()
    ti_arr = ad["ti"].to_numpy()
    zt = ad["is_zt"].to_numpy()
    dtf = ad["is_dt"].to_numpy()
    ydt = ad["is_yizi_dt"].to_numpy()
    ma5 = ad["ma5_cur"].to_numpy()

    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025
    buy_px = float(ao[bi])
    shares = (1.0 / (1.0 + c_buy)) / buy_px

    def _sell_close(t_i: int) -> tuple[int, float, list[tuple[int, float]]]:
        ti = min(t_i, e - 1)
        while ti < e - 1 and dtf[ti]:
            ti += 1
        segs = []
        prev_eq = 1.0
        for k in range(bi, ti):
            eq_k = shares * float(ac[k])
            segs.append((int(ti_arr[k]), eq_k / prev_eq))
            prev_eq = eq_k
        proc = shares * float(ac[ti]) * (1.0 - c_sell)
        segs.append((int(ti_arr[ti]), proc / prev_eq))
        return int(ti_arr[ti]), proc - 1.0, segs

    def _sell_open(t_i: int) -> tuple[int, float, list[tuple[int, float]]]:
        ti = min(t_i, e - 1)
        while ti < e - 1 and ydt[ti]:
            ti += 1
        segs = []
        prev_eq = 1.0
        for k in range(bi, ti):
            eq_k = shares * float(ac[k])
            segs.append((int(ti_arr[k]), eq_k / prev_eq))
            prev_eq = eq_k
        proc = shares * float(ao[ti]) * (1.0 - c_sell)
        segs.append((int(ti_arr[ti]), proc / prev_eq))
        return int(ti_arr[ti]), proc - 1.0, segs

    if exit_mode == "o1":
        ei_cal, net_r, segs = _sell_open(bi + 1)
        ex_hhmm = "0925"
    elif exit_mode == "c1":
        ei_cal, net_r, segs = _sell_close(bi + 1)
        ex_hhmm = "1500"
    elif exit_mode == "c3":
        ei_cal, net_r, segs = _sell_close(bi + 3)
        ex_hhmm = "1500"
    elif exit_mode == "c5":
        ei_cal, net_r, segs = _sell_close(bi + 5)
        ex_hhmm = "1500"
    elif exit_mode == "e_smart":
        if zt[bi]:
            ti = min(bi + 1, e - 1)
            while ti < e - 1 and zt[ti]:
                ti += 1
            ei_cal, net_r, segs = _sell_close(ti)
            ex_hhmm = "1500"
        elif ac[bi] < ao[bi]:
            ei_cal, net_r, segs = _sell_open(bi + 1)
            ex_hhmm = "0925"
        else:
            ti = min(bi + 1, e - 1)
            while ti < e - 1 and zt[ti]:
                ti += 1
            ei_cal, net_r, segs = _sell_close(ti)
            ex_hhmm = "1500"
    elif exit_mode == "e_zt_else_c1":
        if zt[bi]:
            ti = min(bi + 1, e - 1)
            while ti < e - 1 and zt[ti]:
                ti += 1
            ei_cal, net_r, segs = _sell_close(ti)
        else:
            ei_cal, net_r, segs = _sell_close(bi + 1)
        ex_hhmm = "1500"
    elif exit_mode == "asym5_gap":
        gap_lvl = float(pre_ac[bi])
        ti = min(bi + 5, e - 1)
        for k in range(bi + 1, min(bi + 5, e)):
            if dtf[k]:
                continue
            if ac[k] < gap_lvl or (np.isfinite(ma5[k]) and ac[k] < ma5[k]):
                ti = k
                break
        ei_cal, net_r, segs = _sell_close(ti)
        ex_hhmm = "1500"
    elif exit_mode == "tp12_h5":
        tgt = buy_px * 1.12
        trig = tgt * 1.003
        sold_i, sold_px, ex_hhmm = min(bi + 5, e - 1), np.nan, "1500"
        for k in range(bi + 1, min(bi + 6, e)):
            if not ydt[k] and ao[k] >= trig:
                sold_i, sold_px, ex_hhmm = k, float(ao[k]), "0925"
                break
            if not ydt[k] and ah[k] >= trig:
                sold_i, sold_px, ex_hhmm = k, tgt, "1400"
                break
        if np.isnan(sold_px):
            ei_cal, net_r, segs = _sell_close(bi + 5)
        else:
            segs = []
            prev_eq = 1.0
            for k in range(bi, sold_i):
                eq_k = shares * float(ac[k])
                segs.append((int(ti_arr[k]), eq_k / prev_eq))
                prev_eq = eq_k
            proc = shares * sold_px * (1.0 - c_sell)
            segs.append((int(ti_arr[sold_i]), proc / prev_eq))
            ei_cal, net_r = int(ti_arr[sold_i]), proc - 1.0
    else:
        raise ValueError(exit_mode)

    bi_cal = int(ti_arr[bi])
    c3_arr = ctx["mkt"]["csi300_close"].to_numpy()
    c3_ref = c3_arr[max(0, bi_cal - 1)]
    c3_hold = float(c3_arr[ei_cal] / c3_ref - 1.0) if (c3_ref > 0 and ei_cal < len(c3_arr)) else 0.0
    return float(net_r), int(ei_cal), ex_hhmm, segs, c3_hold


def eval_d15_portfolio(
    ctx: dict[str, Any], trades: pd.DataFrame, exit_mode: str, rt_bps: float,
    rank_col: str, asc: bool = False
) -> dict[str, Any]:
    windows = [
        ("PRE_2016_2020", "2016-01-01", "2020-12-31", False),
        ("IS_2021_2023", "2021-01-01", "2023-12-31", False),
        ("OOS_ALL_2024_2026", "2024-01-01", "2026-11-16", False),
        ("OOS_ex924", "2024-01-01", "2026-11-16", True),
        ("Y2025_2026", "2025-01-01", "2026-11-16", False),
        ("FULL_10Y", "2016-01-01", "2026-11-16", False),
        ("Y21_26_6Y", "2021-01-01", "2026-11-16", False),
    ]
    cal = ctx["cal"]
    cal_arr = ctx["cal_arr"]
    T = len(cal)
    c3_ret = ctx["mkt"]["c300_ret1"].fillna(0.0).to_numpy()

    sim_rows = []
    for r in trades.itertuples(index=False):
        net_r, ei_cal, ex_hhmm, segs, c3_hold = trace_trade_mtm(ctx, int(r.bi), int(r.e), exit_mode, rt_bps)
        sim_rows.append({
            "dt": r.dt, "exit_dt": cal[ei_cal], "bi_cal": int(r.bi_cal), "ei_cal": ei_cal,
            "hold_days": int(ei_cal - int(r.bi_cal) + 1),
            "c6": r.c6, "ticker": r.ticker, "rank_v": float(getattr(r, rank_col, 0.0) or 0.0),
            "net_ret": net_r, "c3_hold": c3_hold, "alpha_trade": net_r - c3_hold,
            "ex_hhmm": ex_hhmm, "segs": segs,
        })
    sdf = pd.DataFrame(sim_rows)
    if sdf.empty:
        return {"n_raw": 0, "windows": {}, "all_trades": sdf}

    sdf = sdf.sort_values(["bi_cal", "rank_v", "c6"], ascending=[True, asc, True]).reset_index(drop=True)

    dr_rot = np.zeros(T, dtype=np.float64)
    rot_trades = []
    busy_until = -1
    for dt_i, g in sdf.groupby("bi_cal", sort=True):
        if dt_i <= busy_until:
            continue
        row = g.iloc[0]
        rot_trades.append(row)
        for ti_s, mult in row["segs"]:
            if 0 <= ti_s < T:
                dr_rot[ti_s] = mult - 1.0
        busy_until = int(row["ei_cal"])
    rot_df = pd.DataFrame(rot_trades)

    slot_busy = [-1, -1, -1]
    dr_slots = [np.zeros(T, dtype=np.float64) for _ in range(3)]
    top3_trades = []
    for dt_i, g in sdf.groupby("bi_cal", sort=True):
        for row in g.head(3).itertuples(index=False):
            assigned = -1
            for si in range(3):
                if dt_i > slot_busy[si]:
                    assigned = si
                    break
            if assigned >= 0:
                slot_busy[assigned] = int(row.ei_cal)
                for ti_s, mult in row.segs:
                    if 0 <= ti_s < T:
                        dr_slots[assigned][ti_s] = mult - 1.0
                top3_trades.append(row._asdict())
    dr_top3 = (dr_slots[0] + dr_slots[1] + dr_slots[2]) / 3.0
    top3_df = pd.DataFrame(top3_trades)

    day_ew = sdf.groupby("dt").agg(
        bi_cal=("bi_cal", "first"),
        day_net=("net_ret", "mean"),
        day_alpha=("alpha_trade", "mean"),
    ).reset_index()

    out_w = {}
    for wnm, lo, hi, ex924 in windows:
        m_cal = (cal_arr >= lo) & (cal_arr <= hi)
        if ex924:
            m_cal = m_cal & ((cal_arr < "2024-09-24") | (cal_arr > "2024-10-09"))
        tw = int(m_cal.sum())
        if tw == 0:
            continue

        def _tr_stats(sub_df: pd.DataFrame, col: str = "net_ret") -> dict[str, Any]:
            m_sub = (sub_df["dt"] >= lo) & (sub_df["dt"] <= hi)
            if ex924:
                m_sub = m_sub & ((sub_df["dt"] < "2024-09-24") | (sub_df["dt"] > "2024-10-09"))
            v = sub_df.loc[m_sub, col].to_numpy(float) if not sub_df.empty else np.array([])
            if len(v) == 0:
                return {"n": 0, "mean_pct": 0.0, "wr_pct": 0.0, "plr": 0.0, "mult": 1.0, "ex3_mean_pct": 0.0, "ex3_mult": 1.0}
            wins_v = v[v > 0]
            loss_v = v[v <= 0]
            plr = float(wins_v.mean() / abs(loss_v.mean())) if (len(wins_v) > 0 and len(loss_v) > 0 and abs(loss_v.mean()) > 1e-9) else (99.0 if len(loss_v) == 0 else 0.0)
            vs = np.sort(v)
            ex3 = vs[:-3] if len(vs) > 3 else np.array([])
            return {
                "n": int(len(v)),
                "mean_pct": round(float(v.mean() * 100.0), 2),
                "med_pct": round(float(np.median(v) * 100.0), 2),
                "wr_pct": round(float((v > 0).mean() * 100.0), 1),
                "plr": round(plr, 2),
                "mult": round(float(np.prod(1.0 + v)), 4),
                "ex3_mean_pct": round(float(ex3.mean() * 100.0), 2) if len(ex3) else 0.0,
                "ex3_mult": round(float(np.prod(1.0 + ex3)), 4) if len(ex3) else 1.0,
            }

        c3_nav = float(np.prod(1.0 + c3_ret[m_cal]))
        c3_pct = (c3_nav - 1.0) * 100.0
        rot_ds = dr_rot[m_cal]
        rot_nav = float(np.prod(1.0 + rot_ds))
        rot_mdd, _ = calc_top2_dd(rot_ds)
        t3_ds = dr_top3[m_cal]
        t3_nav = float(np.prod(1.0 + t3_ds))
        t3_mdd, _ = calc_top2_dd(t3_ds)

        dew_stats = _tr_stats(day_ew, "day_net")
        dew_alpha = _tr_stats(day_ew, "day_alpha")

        out_w[wnm] = {
            "n_cal_days": tw,
            "csi300_pct": round(c3_pct, 2),
            "daily_ew": {**dew_stats, "matched_alpha_mean_pct": dew_alpha["mean_pct"]},
            "rotation": {
                **_tr_stats(rot_df, "net_ret"),
                "cal_nav": round(rot_nav, 4),
                "mdd_pct": rot_mdd,
                "excess_csi300_pp": round((rot_nav - 1.0) * 100.0 - c3_pct, 2),
            },
            "top3_basket": {
                **_tr_stats(top3_df, "net_ret"),
                "cal_nav": round(t3_nav, 4),
                "mdd_pct": t3_mdd,
                "excess_csi300_pp": round((t3_nav - 1.0) * 100.0 - c3_pct, 2),
            },
        }
    return {"n_raw": int(len(sdf)), "n_rot": int(len(rot_df)), "n_top3": int(len(top3_df)), "windows": out_w, "all_trades": sdf}


def simulate_in_v23(ctx: dict[str, Any], trades: pd.DataFrame, exit_mode: str, rt_bps: float, mode: str = "C_STRICT") -> dict[str, Any]:
    """
    Strictly causal V23.0 (282 trades) + Engine 1 integration.
    Modes:
      - C_STRICT: Enter ONLY on C_STRICT empty days (~st_busy & ~intra_pot & ~untrig_waits), preempt if V23 enters later.
      - ALL_EMPTY_PREEMPT: Enter on any ~st_busy & ~st_buy925 day, yield at 09:25 if V23 triggers.
      - STRICT_ZERO_CONFLICT: Oracle benchmark — enter only if T and T+1..T+2 have zero V23 trades/waits/intra.
    """
    meta = json.loads((V23_CACHE / "meta.json").read_text(encoding="utf-8"))
    v23_tr = pd.read_parquet(V23_CACHE / "v23_trades.parquet")
    dr_v23 = np.load(V23_CACHE / "dr_v23.npy")
    bench = pd.read_parquet(V23_CACHE / "cal_benchmarks.parquet")
    cal5 = bench["date"].astype(str).str[:10].tolist()
    cal5_arr = np.array(cal5, dtype="<U10")
    d2i5 = {d: i for i, d in enumerate(cal5)}
    T5 = len(cal5)

    st_by_buy: dict[int, list[dict]] = {}
    st_busy = np.zeros(T5, dtype=bool)
    for r in v23_tr.itertuples(index=False):
        bi, ei = int(r.bi), int(r.ei)
        segs = json.loads(r.segs_json)
        rec = {
            "tid": int(r.tid), "strategy": str(r.strategy), "code6": str(r.code6),
            "buy_date": str(r.buy_date), "exit_date": str(r.exit_date),
            "bi": bi, "ei": ei, "buy_hhmm": float(r.buy_hhmm), "exit_hhmm": float(r.exit_hhmm),
            "net_ret": float(r.net_ret), "seg_map": {int(i): float(m) for i, m in segs if int(i) < T5},
        }
        st_by_buy.setdefault(bi, []).append(rec)
        st_busy[bi : ei + 1] = True

    intra_arr = np.array([d in set(meta["intra_pot_dates"]) for d in cal5], dtype=bool)
    waits_arr = np.array([d in set(meta["v23_waits_dates"]) for d in cal5], dtype=bool)

    sub = trades[(trades["dt"] >= cal5[0]) & (trades["dt"] <= cal5[-1])].copy()
    sub = sub.sort_values(["dt", "yizi_streak", "k_amt_yi"], ascending=[True, False, False])
    cands_by_t5: dict[int, list[dict]] = {}
    for r in sub.itertuples(index=False):
        t5 = d2i5.get(r.dt)
        if t5 is not None:
            cands_by_t5.setdefault(t5, []).append({"bi": int(r.bi), "ticker": r.ticker, "c6": r.c6, "dt": r.dt})

    ad = ctx["ad"]
    tk_dt_idx = ctx["tk_dt_idx"]
    ao = ad["ao"].to_numpy()
    ac = ad["ac"].to_numpy()
    zt = ad["is_zt"].to_numpy()
    dtf = ad["is_dt"].to_numpy()
    ydt = ad["is_yizi_dt"].to_numpy()

    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025

    cash = 1.0
    st_pos = None
    st_eq = 0.0
    e1_pos = None
    daily_ret = np.zeros(T5, dtype=np.float64)
    st_missed = []
    e1_trades = []
    n_dt_locks = 0

    for t in range(T5):
        if st_pos is not None:
            prev_eq = st_eq
        elif e1_pos is not None:
            prev_eq = e1_pos["sh"] * e1_pos["last_ac"]
        else:
            prev_eq = cash

        st_exited_today = False
        if st_pos is not None:
            st_eq *= st_pos["seg_map"].get(t, 1.0)
            if t == st_pos["ei"]:
                prev_eh = st_pos["exit_hhmm"]
                prev_st = st_pos["strategy"]
                cash = st_eq
                st_eq = 0.0
                st_pos = None
                st_exited_today = True
                cands_re = [r for r in st_by_buy.get(t, []) if (r["buy_hhmm"] >= prev_eh if prev_st == "jiushi" else r["buy_hhmm"] > prev_eh)]
                if cands_re:
                    rr = cands_re[0]
                    st_eq = cash * rr["seg_map"].get(t, 1.0)
                    cash = 0.0
                    if t == rr["ei"]:
                        cash, st_eq, st_exited_today = st_eq, 0.0, True
                    else:
                        st_pos, st_exited_today = rr, False

        tr_list = st_by_buy.get(t, []) if (st_pos is None and not st_exited_today) else []
        tr_today = tr_list[0] if tr_list else None

        # Preempt or natural open exit for active e1_pos
        if e1_pos is not None:
            ri = tk_dt_idx.get((e1_pos["ticker"], cal5[t]))
            want_preempt = (tr_today is not None) or (mode == "C_STRICT" and (intra_arr[t] or waits_arr[t]))
            if want_preempt or e1_pos["pending_open_exit"]:
                if ri is not None and (not ydt[ri]):
                    ex_px = float(ao[ri])
                    proc = e1_pos["sh"] * ex_px * (1.0 - c_sell)
                    e1_trades.append({
                        "c6": e1_pos["c6"], "buy_date": e1_pos["buy_date"], "exit_date": cal5[t],
                        "net_ret": proc / e1_pos["cb"] - 1.0,
                        "reason": "PREEMPT_OPEN" if want_preempt else "SMART_RED_OPEN",
                    })
                    cash = proc
                    e1_pos = None
                else:
                    n_dt_locks += 1

        # V23 09:25 entry
        st_handled = False
        if tr_today is not None and tr_today["buy_hhmm"] <= 930.0:
            st_handled = True
            if e1_pos is None:
                st_eq = cash * tr_today["seg_map"].get(t, 1.0)
                cash = 0.0
                if t == tr_today["ei"]:
                    cash, st_eq, st_exited_today = st_eq, 0.0, True
                else:
                    st_pos = tr_today
            else:
                st_missed.append({"date": cal5[t], "strategy": tr_today["strategy"], "code6": tr_today["code6"], "reason": "E1_LOCK"})

        # Engine 1 entry at t 09:25
        if e1_pos is None and st_pos is None and (not st_exited_today) and (not st_handled) and t < T5 - 1:
            allow = True
            if mode == "C_STRICT":
                allow = bool((not st_busy[t]) and (not intra_arr[t]) and (not waits_arr[t]))
            elif mode == "STRICT_ZERO_CONFLICT":
                allow = bool(
                    (not st_busy[t]) and (not intra_arr[t]) and (not waits_arr[t])
                    and (not st_busy[t + 1]) and (not intra_arr[t + 1]) and (not waits_arr[t + 1])
                )
            if allow and t in cands_by_t5:
                c0 = cands_by_t5[t][0]
                bi = c0["bi"]
                px_in = float(ao[bi])
                sh = (cash / (1.0 + c_buy)) / px_in
                e1_pos = {
                    "ticker": c0["ticker"], "c6": c0["c6"], "buy_date": cal5[t], "ent_t": t,
                    "cb": cash, "sh": sh, "last_ac": px_in, "pending_open_exit": False,
                }
                cash = 0.0

        # V23 09:35+ intraday entry
        if tr_today is not None and not st_handled:
            if e1_pos is None:
                st_eq = cash * tr_today["seg_map"].get(t, 1.0)
                cash = 0.0
                if t == tr_today["ei"]:
                    cash, st_eq, st_exited_today = st_eq, 0.0, True
                else:
                    st_pos = tr_today
            else:
                st_missed.append({"date": cal5[t], "strategy": tr_today["strategy"], "code6": tr_today["code6"], "reason": "T1_SAME_DAY_0935"})

        # EOD MTM & exit check
        if st_pos is not None:
            end_eq = st_eq
        elif e1_pos is not None:
            ri = tk_dt_idx.get((e1_pos["ticker"], cal5[t]))
            cur_ac = float(ac[ri]) if ri is not None else e1_pos["last_ac"]
            e1_pos["last_ac"] = cur_ac
            end_eq = e1_pos["sh"] * cur_ac
            held = t - e1_pos["ent_t"]
            if ri is not None:
                if held == 0:
                    if exit_mode == "e_smart" and (not zt[ri]) and (cur_ac < float(ao[ri])):
                        e1_pos["pending_open_exit"] = True
                else:
                    should_close = False
                    if exit_mode == "c1" and held >= 1:
                        should_close = True
                    elif exit_mode == "c3" and held >= 3:
                        should_close = True
                    elif exit_mode in ("e_smart", "e_zt_else_c1") and (not zt[ri]):
                        should_close = True
                    if should_close and (not dtf[ri]):
                        proc = e1_pos["sh"] * cur_ac * (1.0 - c_sell)
                        e1_trades.append({
                            "c6": e1_pos["c6"], "buy_date": e1_pos["buy_date"], "exit_date": cal5[t],
                            "net_ret": proc / e1_pos["cb"] - 1.0, "reason": "EOD_SIGNAL",
                        })
                        cash = proc
                        e1_pos = None
                        end_eq = cash
        else:
            end_eq = cash

        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    wins = [
        ("FULL_5Y", cal5[0], cal5[-1], False),
        ("IS_21_23", cal5[0], "2023-12-31", False),
        ("OOS_24_26", "2024-01-01", cal5[-1], False),
        ("OOS_ex924", "2024-01-01", cal5[-1], True),
        ("Y25_26", "2025-01-01", cal5[-1], False),
    ]
    w_res = {}
    for wnm, lo, hi, ex924 in wins:
        m = (cal5_arr >= lo) & (cal5_arr <= hi)
        if ex924:
            m = m & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-09"))
        ds, db = daily_ret[m], dr_v23[m]
        nav, bnav = float(np.prod(1.0 + ds)), float(np.prod(1.0 + db))
        mdd, _ = calc_top2_dd(ds)
        bmdd, _ = calc_top2_dd(db)
        w_res[wnm] = {
            "nav": round(nav, 4), "base_nav": round(bnav, 4),
            "mult_vs_v23": round(nav / max(1e-12, bnav), 4),
            "mdd_pct": mdd, "base_mdd_pct": bmdd, "delta_mdd_pp": round(mdd - bmdd, 2),
        }
    rets_e1 = np.array([x["net_ret"] for x in e1_trades], dtype=float)
    ex3_e1 = np.sort(rets_e1)[:-3] if len(rets_e1) > 3 else np.array([])
    return {
        "mode": mode, "exit_mode": exit_mode, "rt_bps": rt_bps,
        "n_e1_trades": len(e1_trades), "n_missed_v23": len(st_missed), "n_dt_locks": n_dt_locks,
        "e1_mean_pct": round(float(rets_e1.mean() * 100.0), 2) if len(rets_e1) else 0.0,
        "e1_wr_pct": round(float((rets_e1 > 0).mean() * 100.0), 1) if len(rets_e1) else 0.0,
        "e1_ex3_mult": round(float(np.prod(1.0 + ex3_e1)), 4) if len(ex3_e1) else 1.0,
        "e1_trades": e1_trades, "windows": w_res,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_daily_context()
    ad = ctx["ad"]

    conn_cn = sqlite3.connect(f"file:{DATA}/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    cn = pd.read_sql("""
        SELECT sec_code c6, title, pub_datetime_cst
        FROM notices
        WHERE ann_id NOT LIKE 'em_pred%'
          AND (title LIKE '%复牌%' OR ann_type IN ('复牌公告','交易所停复牌公告')
               OR title LIKE '%重组%' OR title LIKE '%购买资产%' OR title LIKE '%控制权%'
               OR title LIKE '%要约%' OR title LIKE '%收购%' OR title LIKE '%吸收合并%')
    """, conn_cn)
    conn_cn.close()
    cn["pub_dt"] = pd.to_datetime(cn["pub_datetime_cst"].str[:10])
    cn_by_c6 = {k: g for k, g in cn.groupby("c6")}

    conn_zt = sqlite3.connect(f"file:{DATA}/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zmt = pd.read_sql("SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, reason_desc FROM zt_micro_tape", conn_zt)
    conn_zt.close()
    zmt["sec_code"] = zmt["sec_code"].astype(str).str.zfill(6)
    zmt_lk = {(r.trade_date, r.sec_code): r for r in zmt.itertuples(index=False)}

    c6_arr = ad["c6"].to_numpy()
    dt_arr = ad["dt"].to_numpy()
    ti_arr = ad["ti"].to_numpy()
    tk_arr = ad["ticker"].to_numpy()
    ao = ad["ao"].to_numpy()
    pre_ac, gap = ad["pre_ac"].to_numpy(), ad["gap"].to_numpy()
    zt, yz_zt, yz_dt = ad["is_zt"].to_numpy(), ad["is_yizi_zt"].to_numpy(), ad["is_yizi_dt"].to_numpy()
    amt, turn = ad["amount"].to_numpy(), ad["turn"].to_numpy()
    fmv, lim = ad["pre_float_mv_yi"].to_numpy(), ad["lim"].to_numpy()
    r20 = ad["pre_ret_20d"].to_numpy()
    tk_bounds = ctx["tk_bounds"]

    ev_1a_mask = (ad["row_num"] >= 20) & (ad["gap_td"] >= 3) & (ad["dt"] >= "2016-01-01") & (ad["dt"] <= "2026-11-16") & (ad["isST"] == 0)
    rows_1a = []
    for idx in np.flatnonzero(ev_1a_mask):
        tk = tk_arr[idx]
        _, e = tk_bounds[tk]
        c6 = c6_arr[idx]
        res_dt = dt_arr[idx]
        gtd = int(ad["gap_td"].iloc[idx])

        ma_notice = 0
        if c6 in cn_by_c6:
            g_cn = cn_by_c6[c6]
            dd = (pd.Timestamp(res_dt) - g_cn["pub_dt"]).dt.days
            sub_cn = g_cn[(dd >= 0) & (dd <= 25)]
            if not sub_cn.empty and any(k in " ".join(sub_cn["title"].tolist()) for k in ("重组", "购买资产", "控制权", "实际控制人", "要约", "收购", "吸收合并")):
                ma_notice = 1

        def mk_1a_row(bp_type: str, bi: int, yz_st: int, k_amt_yi: float = np.nan, k_turn: float = np.nan, k_dt: str = "") -> dict | None:
            if bi >= e - 1 or yz_zt[bi] or yz_dt[bi] or (not np.isfinite(ao[bi])) or ao[bi] <= 0:
                return None
            buy_px = float(ao[bi])
            pre_s = float(pre_ac[idx])
            fmv_adj = float(fmv[idx]) * (buy_px / pre_s) if (np.isfinite(fmv[idx]) and np.isfinite(pre_s) and pre_s > 0) else np.nan
            zm = zmt_lk.get((k_dt, c6)) if k_dt else None
            reason_ma = int(any(w in str(zm.reason_desc or "") for w in ("重组", "收购", "控制权", "借壳", "实控人", "要约", "资产", "并购"))) if zm else -1
            return {
                "bp_type": bp_type, "bi": int(bi), "e": int(e), "bi_cal": int(ti_arr[bi]),
                "dt": dt_arr[bi], "res_dt": res_dt, "ticker": tk, "c6": c6,
                "gap_td": gtd, "yizi_streak": yz_st, "open_gap": float(gap[bi]),
                "pre_float_mv_yi": fmv_adj, "pre_susp_ret_20d": float(r20[idx]),
                "k_amt_yi": k_amt_yi, "k_turn": k_turn, "is_20cm": int(lim[bi] >= 0.19),
                "ma_notice": ma_notice, "reason_ma": reason_ma,
            }

        if yz_zt[idx]:
            k = int(idx)
            yz_st = 0
            while k < e and yz_zt[k]:
                yz_st += 1
                k += 1
            if k < e:
                r1 = mk_1a_row("BP1_Open", k, yz_st)
                if r1: rows_1a.append(r1)
                if zt[k] and k + 1 < e:
                    r2 = mk_1a_row("BP2_TurnZT", k + 1, yz_st, float(amt[k] / 1e8), float(turn[k]), dt_arr[k])
                    if r2: rows_1a.append(r2)
        else:
            if gap[idx] >= 0.03:
                r3 = mk_1a_row("BP3_Day1High", int(idx), 0)
                if r3: rows_1a.append(r3)

    df1a = pd.DataFrame(rows_1a).sort_values(["bp_type", "ticker", "dt", "res_dt"]).drop_duplicates(["bp_type", "ticker", "dt"], keep="first").reset_index(drop=True)
    df1a = df1a.merge(ctx["mkt"][["dt", "c300_above_ma60_pre", "mkt_zt_cnt_pre"]], on="dt", how="left")

    # --- 1B Panel ---
    ea = pd.read_parquet(DATA / "a_earnings_preannounce_pit_2015_2026.parquet")
    ea["nd_str"] = pd.to_datetime(ea["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    ea["c6"] = ea["SECURITY_CODE"].astype(str).str.zfill(6)
    prio = {"归属于上市公司股东的净利润": 1, "扣除非经常性损益后的净利润": 2, "净利润": 3, "每股收益": 4}
    ea["prio"] = ea["PREDICT_FINANCE"].map(prio).fillna(9)
    ea = ea.sort_values(["c6", "nd_str", "prio"]).drop_duplicates(["c6", "nd_str"]).copy()
    ea = ea[ea["PREDICT_TYPE"].isin(["预增", "略增", "扭亏"]) & (ea["nd_str"] >= "2016-01-01") & (ea["nd_str"] <= "2026-11-16")].copy()
    ea["amp_mid"] = (ea["ADD_AMP_LOWER"].fillna(ea["ADD_AMP_UPPER"]) + ea["ADD_AMP_UPPER"].fillna(ea["ADD_AMP_LOWER"])) / 2.0
    cal = ctx["cal"]
    ea["td_gt"] = ea["nd_str"].map(lambda d: cal[bisect.bisect_right(cal, d)] if bisect.bisect_right(cal, d) < len(cal) else None)
    ea = ea.dropna(subset=["td_gt"]).copy()

    c6_dt_idx = ctx["c6_dt_idx"]
    row_num, isst = ad["row_num"].to_numpy(), ad["isST"].to_numpy()
    r1_pre, r5_pre, pe_arr = ad["pre_ret1"].to_numpy(), ad["pre_ret_5d"].to_numpy(), ad["pre_pe_ttm"].to_numpy()
    rows_1b = []
    for r in ea.itertuples(index=False):
        bi = c6_dt_idx.get((r.c6, r.td_gt))
        if bi is None or row_num[bi] < 30 or isst[bi] == 1 or yz_zt[bi] or yz_dt[bi]:
            continue
        if not np.isfinite(gap[bi]) or gap[bi] < 0.02:
            continue
        tk = tk_arr[bi]
        _, e = tk_bounds[tk]
        if bi >= e - 1:
            continue
        rows_1b.append({
            "bi": int(bi), "e": int(e), "bi_cal": int(ti_arr[bi]),
            "dt": dt_arr[bi], "nd_str": r.nd_str, "ticker": tk, "c6": r.c6,
            "predict_type": r.PREDICT_TYPE, "amp_mid": float(r.amp_mid) if pd.notna(r.amp_mid) else 0.0,
            "open_gap": float(gap[bi]), "is_20cm": int(lim[bi] >= 0.19),
            "pre_ret_1d": float(r1_pre[bi]) if np.isfinite(r1_pre[bi]) else 0.0,
            "pre_ret_5d": float(r5_pre[bi]) if np.isfinite(r5_pre[bi]) else 0.0,
            "pre_ret_20d": float(r20[bi]) if np.isfinite(r20[bi]) else 0.0,
            "pre_pe_ttm": float(pe_arr[bi]) if np.isfinite(pe_arr[bi]) else np.nan,
            "pre_float_mv_yi": float(fmv[bi]) if np.isfinite(fmv[bi]) else np.nan,
        })
    df1b = pd.DataFrame(rows_1b).merge(ctx["mkt"][["dt", "c300_above_ma60_pre", "mkt_zt_cnt_pre"]], on="dt", how="left")

    summary: dict[str, Any] = {
        "meta": {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "counts": {"1A_deduped": df1a["bp_type"].value_counts().to_dict(), "1B_gap_ge2": int(len(df1b))},
    }

    bp1 = df1a[df1a["bp_type"] == "BP1_Open"]
    bp2 = df1a[df1a["bp_type"] == "BP2_TurnZT"]
    bp3 = df1a[df1a["bp_type"] == "BP3_Day1High"]
    bp2_core = bp2[(bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 40.0)].copy()

    summary["sub1a_buypoint_comparison_100bps"] = {
        "BP1_Open_c1": eval_d15_portfolio(ctx, bp1, "c1", 100.0, "yizi_streak")["windows"],
        "BP3_Day1High_c1": eval_d15_portfolio(ctx, bp3, "c1", 100.0, "open_gap")["windows"],
        "BP2_TurnZT_All_c1": eval_d15_portfolio(ctx, bp2, "c1", 100.0, "yizi_streak")["windows"],
        "BP2_TurnZT_Core_c1": eval_d15_portfolio(ctx, bp2_core, "c1", 100.0, "yizi_streak")["windows"],
        "BP2_TurnZT_Core_e_smart": eval_d15_portfolio(ctx, bp2_core, "e_smart", 100.0, "yizi_streak")["windows"],
        "BP2_TurnZT_Core_e_zt_else_c1": eval_d15_portfolio(ctx, bp2_core, "e_zt_else_c1", 100.0, "yizi_streak")["windows"],
        "BP2_TurnZT_Core_c3": eval_d15_portfolio(ctx, bp2_core, "c3", 100.0, "yizi_streak")["windows"],
        "BP2_TurnZT_Core_tp12_h5": eval_d15_portfolio(ctx, bp2_core, "tp12_h5", 100.0, "yizi_streak")["windows"],
        "BP2_TurnZT_Core_NoLimDownOpen_e_smart": eval_d15_portfolio(ctx, bp2_core[bp2_core["open_gap"] > -0.09], "e_smart", 100.0, "yizi_streak")["windows"],
    }

    fric_1a = {}
    for bps in (30, 50, 80, 100, 120):
        fric_1a[f"{bps}bps_e_smart"] = eval_d15_portfolio(ctx, bp2_core, "e_smart", float(bps), "yizi_streak")["windows"]
        fric_1a[f"{bps}bps_c1"] = eval_d15_portfolio(ctx, bp2_core, "c1", float(bps), "yizi_streak")["windows"]
    summary["sub1a_friction_matrix"] = fric_1a

    nb_1a = {}
    for nm, m in [
        ("yizi>=2 & fmv>40", (bp2["yizi_streak"] >= 2) & (bp2["pre_float_mv_yi"] > 40.0)),
        ("yizi>=3 & fmv>40 (BASE)", (bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 40.0)),
        ("yizi>=4 & fmv>40", (bp2["yizi_streak"] >= 4) & (bp2["pre_float_mv_yi"] > 40.0)),
        ("yizi>=3 & fmv>32 (-20%)", (bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 32.0)),
        ("yizi>=3 & fmv>48 (+20%)", (bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 48.0)),
        ("yizi>=3 & fmv>40 & gapTD>=5", (bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 40.0) & (bp2["gap_td"] >= 5)),
        ("yizi>=3 & fmv>40 & amt>=5", (bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 40.0) & (bp2["k_amt_yi"] >= 5.0)),
    ]:
        nb_1a[nm] = eval_d15_portfolio(ctx, bp2[m], "e_smart", 100.0, "yizi_streak")["windows"]
    summary["sub1a_neighborhood_100bps"] = nb_1a

    v23_merge = {}
    for md in ("C_STRICT", "ALL_EMPTY_PREEMPT", "STRICT_ZERO_CONFLICT"):
        for exm in ("e_smart", "c1"):
            for bps in (30, 80, 100, 120):
                v23_merge[f"{md}_{exm}_{bps}bps"] = simulate_in_v23(ctx, bp2_core, exm, float(bps), mode=md)
    summary["sub1a_v23_integration"] = v23_merge

    best_res = eval_d15_portfolio(ctx, bp2_core, "e_smart", 100.0, "yizi_streak")
    v23_c_strict_dates = {r["buy_date"] for r in v23_merge["C_STRICT_e_smart_100bps"]["e1_trades"]}
    v23_pre_dates = {r["buy_date"] for r in v23_merge["ALL_EMPTY_PREEMPT_e_smart_100bps"]["e1_trades"]}
    tr_df = best_res["all_trades"].copy()
    tr_df = tr_df.merge(bp2_core[["dt", "c6", "res_dt", "gap_td", "yizi_streak", "open_gap", "pre_float_mv_yi", "k_amt_yi", "ma_notice", "reason_ma"]], on=["dt", "c6"], how="left")
    tr_df["v23_c_strict"] = tr_df["dt"].isin(v23_c_strict_dates).astype(int)
    tr_df["v23_preempt"] = tr_df["dt"].isin(v23_pre_dates).astype(int)
    tr_df.drop(columns=["segs"], errors="ignore").to_csv(OUT_DIR / "trades_best.csv", index=False)

    b1_27 = df1b[df1b["open_gap"].between(0.02, 0.07)]
    b1_39 = df1b[df1b["open_gap"].between(0.03, 0.09)]
    b1_20 = df1b[df1b["open_gap"].between(0.03, 0.12) & (df1b["is_20cm"] == 1)]
    b1_clean = df1b[df1b["open_gap"].between(0.02, 0.07) & (df1b["pre_ret_1d"] < 0.03) & (df1b["pre_ret_5d"] <= 0.03) & (df1b["pre_pe_ttm"] > 0) & (df1b["pre_pe_ttm"] <= 35)]
    b1_nk = df1b[df1b["open_gap"].between(0.02, 0.07) & (df1b["predict_type"] == "扭亏") & (df1b["pre_ret_1d"] < 0.03)]

    sub1b_res = {}
    for nm, sub_b, exm, bps in [
        ("gap2_7_c5_30bps", b1_27, "c5", 30.0),
        ("gap2_7_c5_100bps", b1_27, "c5", 100.0),
        ("gap2_7_c5_120bps", b1_27, "c5", 120.0),
        ("gap2_7_asym5_100bps", b1_27, "asym5_gap", 100.0),
        ("gap3_9_c5_100bps", b1_39, "c5", 100.0),
        ("gap3_12_20cm_c5_100bps", b1_20, "c5", 100.0),
        ("clean_pe35_c5_100bps", b1_clean, "c5", 100.0),
        ("niukui_fresh_c5_100bps", b1_nk, "c5", 100.0),
    ]:
        sub1b_res[nm] = eval_d15_portfolio(ctx, sub_b, exm, bps, "amp_mid")["windows"]
    summary["sub1b_falsification_matrix"] = sub1b_res

    # Compact PIT factor scan summaries (IS 2021-2023 selection vs blind PRE & OOS_ex924)
    def _scan_table(df_in: pd.DataFrame, conds: list[tuple[str, pd.Series]], exit_m: str, bps: float, rank_c: str) -> dict[str, Any]:
        res = {}
        for fnm, m in conds:
            sub_f = df_in[m.fillna(False)]
            if len(sub_f) == 0:
                continue
            w = eval_d15_portfolio(ctx, sub_f, exit_m, bps, rank_c)["windows"]
            res[fnm] = {
                wk: w[wk]["daily_ew"] for wk in ("PRE_2016_2020", "IS_2021_2023", "OOS_ex924", "Y2025_2026") if wk in w
            }
        return res

    summary["sub1a_bp2_factor_scan_100bps"] = _scan_table(
        bp2,
        [
            ("ALL_BP2", pd.Series(True, index=bp2.index)),
            ("gap_td>=5", bp2["gap_td"] >= 5),
            ("gap_td>=10", bp2["gap_td"] >= 10),
            ("yizi_streak==1", bp2["yizi_streak"] == 1),
            ("yizi_streak>=3", bp2["yizi_streak"] >= 3),
            ("yizi_streak>=4", bp2["yizi_streak"] >= 4),
            ("yizi_streak>=5", bp2["yizi_streak"] >= 5),
            ("open_gap<=+5%", bp2["open_gap"] <= 0.05),
            ("open_gap>0%", bp2["open_gap"] > 0.0),
            ("pre_float_mv>40", bp2["pre_float_mv_yi"] > 40.0),
            ("pre_float_mv<=40", bp2["pre_float_mv_yi"] <= 40.0),
            ("k_amt>=5e8", bp2["k_amt_yi"] >= 5.0),
            ("k_turn<=15%", bp2["k_turn"] <= 15.0),
            ("pre_susp_ret20<=20%", bp2["pre_susp_ret_20d"] <= 0.20),
            ("is_20cm==0", bp2["is_20cm"] == 0),
            ("c300_above_ma60==1", bp2["c300_above_ma60_pre"] == 1),
            ("mkt_zt_cnt>=50", bp2["mkt_zt_cnt_pre"] >= 50),
            ("reason_ma==1", bp2["reason_ma"] == 1),
            ("ma_notice==1", bp2["ma_notice"] == 1),
            ("CORE(yizi>=3&fmv>40)", (bp2["yizi_streak"] >= 3) & (bp2["pre_float_mv_yi"] > 40.0)),
        ],
        "e_smart", 100.0, "yizi_streak",
    )

    summary["sub1b_factor_scan_100bps"] = _scan_table(
        df1b,
        [
            ("gap[2%,7%]", df1b["open_gap"].between(0.02, 0.07)),
            ("gap[3%,9%]", df1b["open_gap"].between(0.03, 0.09)),
            ("gap[3%,12%]&20cm", df1b["open_gap"].between(0.03, 0.12) & (df1b["is_20cm"] == 1)),
            ("predict_type==预增", df1b["predict_type"] == "预增"),
            ("predict_type==扭亏", df1b["predict_type"] == "扭亏"),
            ("predict_type==略增", df1b["predict_type"] == "略增"),
            ("amp_mid>=100%", df1b["amp_mid"] >= 100.0),
            ("pre_ret_1d<3%(fresh)", df1b["pre_ret_1d"] < 0.03),
            ("pre_ret_5d<=3%", df1b["pre_ret_5d"] <= 0.03),
            ("pre_ret_20d<=10%", df1b["pre_ret_20d"] <= 0.10),
            ("pre_pe_ttm<=35", (df1b["pre_pe_ttm"] > 0) & (df1b["pre_pe_ttm"] <= 35.0)),
            ("pre_float_mv<=50", df1b["pre_float_mv_yi"] <= 50.0),
            ("pre_float_mv>200", df1b["pre_float_mv_yi"] > 200.0),
            ("c300_above_ma60==1", df1b["c300_above_ma60_pre"] == 1),
            ("mkt_zt_cnt>=50", df1b["mkt_zt_cnt_pre"] >= 50),
            ("is_20cm==0", df1b["is_20cm"] == 0),
            ("is_20cm==1", df1b["is_20cm"] == 1),
        ],
        "c5", 100.0, "amp_mid",
    )
    summary["meta"]["runtime_sec"] = round(time.time() - t0, 2)

    (OUT_DIR / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Engine1] Done in {time.time()-t0:.1f}s -> {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_build_daily_panel.py — Build strictly PIT stock-level panel for astock2 top-3 tracks (2025-2026)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w4_cross_backtest"
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RD076_JSON = ROOT / "sim-portfolio/backtests_astock2/rd076_full_2y_daily_track_analyst_20261216/rd076_full_2y_summary.json"
L3_JSON = DATA_DIR / "mainline_master/l3_core_pools_latest.json"
SFC_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
WAVE_ELO_PQ = DATA_DIR / "mainline_master/stock_wave_elo_pit_5y.parquet"
CSI_PQ = ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
RD049_IDX_JSON = DATA_DIR / "rd049_index_kline_cache.json"
EVENTS_PQ = OUT_DIR / "pit_events_221.parquet"


def load_l3_pools() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    raw = json.loads(L3_JSON.read_text(encoding="utf-8"))
    l1_to_grp = {l1: g for g, l1s in raw["groups"].items() for l1 in l1s}
    pools: dict[str, dict[str, Any]] = {}
    name_to_id: dict[str, str] = {}
    idx = 1
    for l1, arr in raw["l1_segments"].items():
        for it in arr:
            lid = f"L3_{idx:03d}"
            seg = str(it["seg"]).strip()
            codes = list(dict.fromkeys(str(c).zfill(6) for c in it["codes"]))
            pools[lid] = {"tid": lid, "l1": l1, "seg": seg, "group": l1_to_grp.get(l1, "其他"), "codes": codes}
            name_to_id[seg] = lid
            idx += 1
    return pools, name_to_id


def load_csi300_series(cal: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned (open_arr, close_arr) for cal trading dates."""
    c1 = pd.read_parquet(CSI_PQ)
    c1["dt"] = c1["date"].astype(str).str[:10]
    c1_map_o = dict(zip(c1["dt"], c1["csi300_open"]))
    c1_map_c = dict(zip(c1["dt"], c1["csi300_close"]))
    idx = json.load(open(RD049_IDX_JSON, encoding="utf-8"))["sh000300"]
    o_arr = np.full(len(cal), np.nan, dtype=np.float64)
    c_arr = np.full(len(cal), np.nan, dtype=np.float64)
    for i, dt in enumerate(cal):
        if dt in c1_map_c:
            o_arr[i] = float(c1_map_o[dt])
            c_arr[i] = float(c1_map_c[dt])
        elif dt in idx:
            c_arr[i] = float(idx[dt])
            o_arr[i] = c_arr[i - 1] if (i > 0 and np.isfinite(c_arr[i - 1])) else float(idx[dt])
    return o_arr, c_arr


def build_stock_matrices(codes: list[str]) -> dict[str, Any]:
    cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "close", "pre_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "amt_20d_mean",
        "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d", "lhb_youzi_net_yi", "lhb_inst_net_1d_yi", "tox_90d",
    ]
    df = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=cols, filter=(ds.field("date") >= "2024-07-01") & (ds.field("code6").isin(codes))
    ).to_table().to_pandas()
    cal = sorted(df["date"].astype(str).unique().tolist())
    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(cal), len(codes)
    ti = df["date"].astype(str).map(d2i).to_numpy()
    cj = df["code6"].astype(str).map(c2j).to_numpy()

    mats: dict[str, np.ndarray] = {}
    float_cols = [
        "open", "high", "close", "pre_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20",
        "dist_ma60", "amt_20d_mean", "zt_cnt_20d", "zt_cnt_60d", "lhb_youzi_net_yi", "lhb_inst_net_1d_yi", "streak",
    ]
    for col in float_cols:
        arr = np.full((T, N), np.nan, dtype=np.float32)
        arr[ti, cj] = df[col].to_numpy(dtype=np.float32)
        mats[col] = arr
    for col in ("is_st", "is_zt", "is_yizi", "tox_90d"):
        arr = np.zeros((T, N), dtype=bool)
        arr[ti, cj] = df[col].fillna(False).to_numpy(dtype=bool)
        mats[col] = arr

    is_20cm = np.zeros((T, N), dtype=bool)
    is_20cm[ti, cj] = (df["mkt"] == "20cm").to_numpy(dtype=bool)
    is_30cm = np.zeros((T, N), dtype=bool)
    is_30cm[ti, cj] = (df["mkt"] == "30cm").to_numpy(dtype=bool)
    is_10cm = np.zeros((T, N), dtype=bool)
    is_10cm[ti, cj] = df["mkt"].isin(["SH10", "SZ10"]).to_numpy(dtype=bool)
    listed = np.zeros((T, N), dtype=np.int32)
    listed[ti, cj] = df["listed_days"].fillna(0).to_numpy(dtype=np.int32)
    mats["is_20cm"], mats["is_30cm"], mats["is_10cm"], mats["listed_days"] = is_20cm, is_30cm, is_10cm, listed

    # Valid & buyable masks matching rd076 exact logic
    valid = (
        (~mats["is_st"]) & (~mats["is_30cm"]) & (mats["amt_yi"] > 0) & (mats["listed_days"] > 5)
        & np.isfinite(mats["ret"]) & (mats["open"] > 0) & (mats["close"] > 0) & (mats["pre_close"] > 0)
    )
    unbuy = (
        mats["is_yizi"]
        | (mats["is_10cm"] & (mats["open_ret"] >= 0.095))
        | (mats["is_20cm"] & (mats["open_ret"] >= 0.195))
    )
    mats["valid"] = valid
    mats["buyable"] = valid & (~unbuy)
    mats["intra_ret"] = np.where(valid, mats["close"] / mats["open"] - 1.0, np.nan).astype(np.float32)

    # Precompute strictly PIT 5d zt, 60d max streak, 60d high drawdown (qfq adjusted!)
    qfq = np.where(np.isfinite(mats["qfq_factor"]) & (mats["qfq_factor"] > 0), mats["qfq_factor"], 1.0)
    adj_high = mats["high"] / qfq
    adj_close = mats["close"] / qfq
    zt_5d = np.zeros((T, N), dtype=bool)
    max_streak_60d = np.zeros((T, N), dtype=np.float32)
    dd_60d_hl = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        t0_5 = max(0, t - 4)
        t0_60 = max(0, t - 59)
        zt_5d[t] = mats["is_zt"][t0_5:t + 1].any(axis=0)
        max_streak_60d[t] = np.nanmax(np.where(np.isfinite(mats["streak"][t0_60:t + 1]), mats["streak"][t0_60:t + 1], 0.0), axis=0)
        with np.errstate(all="ignore"):
            hi60 = np.nanmax(adj_high[t0_60:t + 1], axis=0)
        dd_60d_hl[t] = np.where(np.isfinite(hi60) & (hi60 > 0), adj_close[t] / hi60 - 1.0, np.nan)
    mats["zt_5d"], mats["max_streak_60d"], mats["dd_60d_hl"] = zt_5d, max_streak_60d, dd_60d_hl
    return {"cal": cal, "d2i": d2i, "codes": codes, "c2j": c2j, "mats": mats}


def load_wave_elo_pit() -> tuple[list[str], dict[str, dict[str, tuple[float, int, str]]]]:
    we = pd.read_parquet(WAVE_ELO_PQ, columns=["as_of_date", "code6", "wave_elo_score", "lead_cnt", "core_tier"])
    we = we[we["as_of_date"].astype(str) >= "2024-11-01"].copy()
    snaps: dict[str, dict[str, tuple[float, int, str]]] = {}
    for dt_s, grp in we.groupby("as_of_date", sort=True):
        snaps[str(dt_s)] = {
            str(r.code6).zfill(6): (float(r.wave_elo_score), int(r.lead_cnt), str(r.core_tier or ""))
            for r in grp.itertuples(index=False)
        }
    return sorted(snaps.keys()), snaps


def compute_forward_metrics(
    mats: dict[str, np.ndarray],
    ti_sig: int,
    js: np.ndarray,
    csi_o: np.ndarray,
    csi_c: np.ndarray,
) -> dict[str, Any]:
    T = mats["ret"].shape[0]
    avail = T - 1 - ti_sig
    H = min(15, avail)
    n = len(js)
    buy_ti = ti_sig + 1
    buyable = mats["buyable"][buy_ti, js]
    ret_d1 = np.full(n, np.nan, dtype=np.float64)
    ret_d3 = np.full(n, np.nan, dtype=np.float64)
    ret_d5 = np.full(n, np.nan, dtype=np.float64)
    ret_d10 = np.full(n, np.nan, dtype=np.float64)
    ret_d15 = np.full(n, np.nan, dtype=np.float64)
    max15 = np.full(n, np.nan, dtype=np.float64)
    peak_day15 = np.full(n, np.nan, dtype=np.float64)
    dd15 = np.full(n, np.nan, dtype=np.float64)
    live_ret = np.full(n, np.nan, dtype=np.float64)
    live_days = np.full(n, np.nan, dtype=np.float64)
    csi_d5 = csi_d10 = csi_d15 = np.nan
    csi_live = np.full(n, np.nan, dtype=np.float64)

    cum_15 = np.full((15, n), np.nan, dtype=np.float32)
    csi_cum_15 = np.full(15, np.nan, dtype=np.float32)

    if H >= 1 and buyable.any():
        nav = np.ones((H, n), dtype=np.float64)
        nav[0] = 1.0 + np.where(np.isfinite(mats["intra_ret"][buy_ti, js]), mats["intra_ret"][buy_ti, js], 0.0)
        for h in range(1, H):
            r = mats["ret"][buy_ti + h, js]
            nav[h] = nav[h - 1] * (1.0 + np.where(np.isfinite(r), r, 0.0))
        cum_m_all = (nav - 1.0) * 100.0
        cum_15[:H, :] = cum_m_all.astype(np.float32)
        ret_d1 = cum_m_all[0]
        if H >= 3:
            ret_d3 = cum_m_all[2]
        if H >= 5:
            ret_d5 = cum_m_all[4]
        if H >= 10:
            ret_d10 = cum_m_all[9]
        if H >= 15:
            ret_d15 = cum_m_all[14]
            max15 = np.max(cum_m_all, axis=0)
            peak_day15 = np.argmax(cum_m_all, axis=0) + 1.0
            dd15 = np.min(cum_m_all, axis=0)

        co = csi_o[buy_ti]
        if np.isfinite(co) and co > 0:
            for h in range(H):
                if np.isfinite(csi_c[buy_ti + h]):
                    csi_cum_15[h] = float((csi_c[buy_ti + h] / co - 1.0) * 100.0)
            csi_d5 = float(csi_cum_15[4]) if H >= 5 else np.nan
            csi_d10 = float(csi_cum_15[9]) if H >= 10 else np.nan
            csi_d15 = float(csi_cum_15[14]) if H >= 15 else np.nan

        # Live exit: hold up to 15d, exit at close on first h >= 5 (6th held day) where 2 consecutive days below MA5
        for idx in range(n):
            if not buyable[idx]:
                continue
            exit_h = H - 1
            if H >= 6:
                s_nav = nav[:, idx]
                for h in range(5, H):
                    ma5_cur = s_nav[h - 4:h + 1].mean()
                    ma5_prev = s_nav[h - 5:h].mean()
                    if (s_nav[h] < ma5_cur) and (s_nav[h - 1] < ma5_prev):
                        exit_h = h
                        break
            live_ret[idx] = (nav[exit_h, idx] - 1.0) * 100.0
            live_days[idx] = float(exit_h + 1)
            if np.isfinite(co) and co > 0 and np.isfinite(csi_c[buy_ti + exit_h]):
                csi_live[idx] = (csi_c[buy_ti + exit_h] / co - 1.0) * 100.0

    return {
        "buyable": buyable, "open_ret": mats["open_ret"][buy_ti, js] * 100.0,
        "ret_d1": ret_d1, "ret_d3": ret_d3, "ret_d5": ret_d5, "ret_d10": ret_d10, "ret_d15": ret_d15,
        "max15": max15, "peak_day15": peak_day15, "dd15": dd15,
        "live_ret": live_ret, "live_days": live_days,
        "csi_d5": csi_d5, "csi_d10": csi_d10, "csi_d15": csi_d15, "csi_live": csi_live,
        "cum_15": cum_15, "csi_cum_15": csi_cum_15,
    }


def _to_day_int(dt_series: pd.Series) -> np.ndarray:
    return pd.to_datetime(dt_series).values.astype("datetime64[D]").astype(np.int64)


def main() -> None:
    t0 = time.time()
    pools, name_to_id = load_l3_pools()
    all_codes = sorted({c for p in pools.values() for c in p["codes"]})
    sm = build_stock_matrices(all_codes)
    cal, d2i, c2j, mats = sm["cal"], sm["d2i"], sm["c2j"], sm["mats"]
    csi_o, csi_c = load_csi300_series(cal)
    we_dates, we_snaps = load_wave_elo_pit()

    # Load PIT events indexed by code6 -> (pub_day_ints, avail_day_ints, event_types, sub_tags)
    ev_df = pd.read_parquet(EVENTS_PQ)
    ev_df["p_day"] = _to_day_int(ev_df["pub_date"])
    ev_df["a_day"] = _to_day_int(ev_df["trade_date_avail"])
    ev_by_code: dict[str, list[tuple[int, int, str, str]]] = {}
    for r in ev_df.itertuples(index=False):
        ev_by_code.setdefault(r.code6, []).append((int(r.p_day), int(r.a_day), r.event_type, r.sub_tag))

    # Load SSOT + rd076 top3 tids
    ssot = pd.read_parquet(SSOT_PQ)
    rd = json.loads(RD076_JSON.read_text(encoding="utf-8"))
    rd_tids = {r["trade_date"]: [b["tid"] for b in r.get("bullish", [])[:3]] for r in rd["daily_rows"]}

    import bisect
    rows: list[dict[str, Any]] = []
    for sr in ssot.itertuples(index=False):
        dt = str(sr.trade_date)
        if dt not in d2i or int(sr.avail_days) < 1:
            continue
        ti = d2i[dt]
        sig_day = int(pd.Timestamp(dt).to_datetime64().astype("datetime64[D]").astype(np.int64))
        tids = rd_tids.get(dt)
        if not tids:
            tids = [x for x in (sr.l3_id_1, name_to_id.get(str(sr.l3_name_2), ""), name_to_id.get(str(sr.l3_name_3), "")) if x]
        # Latest wave_elo snapshot strictly <= sig_date
        w_pos = bisect.bisect_right(we_dates, dt) - 1
        we_snap = we_snaps[we_dates[w_pos]] if w_pos >= 0 else {}

        for rank_k, tid in enumerate(tids[:3], 1):
            pinfo = pools.get(tid)
            if not pinfo:
                continue
            pcodes = [c for c in pinfo["codes"] if c in c2j]
            js = np.array([c2j[c] for c in pcodes], dtype=np.int32)
            fwd = compute_forward_metrics(mats, ti, js, csi_o, csi_c)

            # Precompute track-level ranks on sig_date (strictly <= sig_date, using valid stocks on sig_date)
            val_t = mats["valid"][ti, js]
            r1_arr = np.where(val_t, mats["ret"][ti, js], np.nan)
            r5_arr = np.where(val_t, mats["ret_5d"][ti, js], np.nan)
            # Rank descending (1 = top performer inside track)
            rk1 = pd.Series(r1_arr).rank(ascending=False, method="min").to_numpy()
            rk5 = pd.Series(r5_arr).rank(ascending=False, method="min").to_numpy()

            for idx_c, c6 in enumerate(pcodes):
                j = js[idx_c]
                if not mats["valid"][ti, j]:
                    continue
                evs = ev_by_code.get(c6, [])
                e1_30 = e1_60 = e1_90 = e1_gov60 = e1_inc60 = e1_av60 = 0
                e2_30 = e2_60 = e2_90 = e2_nom60 = e2_con60 = e2_av60 = 0
                e3_30 = e3_60 = e3_90 = e3_turn60 = e3_y50_60 = e3_y100_60 = e3_av60 = 0
                e4_30 = e4_60 = e4_90 = e4_av60 = 0
                for pd_i, ad_i, et, st in evs:
                    if pd_i > sig_day:
                        continue
                    age = sig_day - pd_i
                    if age > 90:
                        continue
                    av_ok = ad_i <= sig_day
                    if et == "E1":
                        e1_90 += 1
                        if age <= 60:
                            e1_60 += 1
                            if st == "E1_gov_turn": e1_gov60 += 1
                            else: e1_inc60 += 1
                            if av_ok: e1_av60 += 1
                        if age <= 30: e1_30 += 1
                    elif et == "E2":
                        e2_90 += 1
                        if age <= 60:
                            e2_60 += 1
                            if st == "E2_nomination_cust": e2_nom60 += 1
                            else: e2_con60 += 1
                            if av_ok: e2_av60 += 1
                        if age <= 30: e2_30 += 1
                    elif et == "E3":
                        e3_90 += 1
                        if age <= 60:
                            e3_60 += 1
                            if st == "E3_turn_profit": e3_turn60 += 1
                            elif st == "E3_yuzeng100": e3_y100_60 += 1
                            else: e3_y50_60 += 1
                            if av_ok: e3_av60 += 1
                        if age <= 30: e3_30 += 1
                    elif et == "E4":
                        e4_90 += 1
                        if age <= 60:
                            e4_60 += 1
                            if av_ok: e4_av60 += 1
                        if age <= 30: e4_30 += 1

                amt20 = float(mats["amt_20d_mean"][ti, j])
                vr20 = float(mats["amt_yi"][ti, j] / amt20) if (np.isfinite(amt20) and amt20 > 0) else np.nan
                we_val = we_snap.get(c6, (np.nan, 0, ""))
                row_d = {
                    "trade_date": dt, "buy_date": str(sr.buy_date), "ym": str(sr.ym),
                    "has_zsxq": bool(sr.has_zsxq), "c1_buy": bool(sr.c1_buy) if pd.notna(sr.c1_buy) else False,
                    "avail_days": int(sr.avail_days), "track_rank": rank_k,
                    "tid": tid, "l1": pinfo["l1"], "l3": pinfo["seg"], "group": pinfo["group"],
                    "code6": c6, "is_20cm": bool(mats["is_20cm"][ti, j]),
                    "float_mv_yi": float(mats["float_mv_yi"][ti, j]), "amt_20d_mean": amt20, "vr20": vr20,
                    "ret_t0": float(mats["ret"][ti, j] * 100.0), "ret_5d": float(mats["ret_5d"][ti, j] * 100.0),
                    "ret_20d": float(mats["ret_20d"][ti, j] * 100.0), "ret_60d": float(mats["ret_60d"][ti, j] * 100.0),
                    "dd_20d_hl": float(mats["dd_from_20d_high"][ti, j] * 100.0),
                    "dd_60d_hl": float(mats["dd_60d_hl"][ti, j] * 100.0),
                    "dist_ma60": float(mats["dist_ma60"][ti, j] * 100.0),
                    "is_zt_t0": bool(mats["is_zt"][ti, j]), "zt_5d": bool(mats["zt_5d"][ti, j]),
                    "streak_t0": float(mats["streak"][ti, j]), "max_streak_60d": float(mats["max_streak_60d"][ti, j]),
                    "zt_cnt_20d": float(mats["zt_cnt_20d"][ti, j]), "zt_cnt_60d": float(mats["zt_cnt_60d"][ti, j]),
                    "lhb_youzi_net_yi": float(mats["lhb_youzi_net_yi"][ti, j]) if np.isfinite(mats["lhb_youzi_net_yi"][ti, j]) else 0.0,
                    "rk1_in_track": float(rk1[idx_c]), "rk5_in_track": float(rk5[idx_c]),
                    "n_track_valid": int(val_t.sum()),
                    "wave_elo_score": we_val[0], "wave_lead_cnt": we_val[1], "wave_core_tier": we_val[2],
                    "e1_30": e1_30, "e1_60": e1_60, "e1_90": e1_90, "e1_gov60": e1_gov60, "e1_inc60": e1_inc60, "e1_av60": e1_av60,
                    "e2_30": e2_30, "e2_60": e2_60, "e2_90": e2_90, "e2_nom60": e2_nom60, "e2_con60": e2_con60, "e2_av60": e2_av60,
                    "e3_30": e3_30, "e3_60": e3_60, "e3_90": e3_90, "e3_turn60": e3_turn60, "e3_y50_60": e3_y50_60, "e3_y100_60": e3_y100_60, "e3_av60": e3_av60,
                    "e4_30": e4_30, "e4_60": e4_60, "e4_90": e4_90, "e4_av60": e4_av60,
                    "buyable": bool(fwd["buyable"][idx_c]),
                    "t1_open_ret": float(fwd["open_ret"][idx_c]) if np.isfinite(fwd["open_ret"][idx_c]) else np.nan,
                    "ret_d1": float(fwd["ret_d1"][idx_c]), "ret_d3": float(fwd["ret_d3"][idx_c]),
                    "ret_d5": float(fwd["ret_d5"][idx_c]), "ret_d10": float(fwd["ret_d10"][idx_c]),
                    "ret_d15": float(fwd["ret_d15"][idx_c]), "max15": float(fwd["max15"][idx_c]),
                    "peak_day15": float(fwd["peak_day15"][idx_c]), "dd15": float(fwd["dd15"][idx_c]),
                    "live_ret": float(fwd["live_ret"][idx_c]), "live_days": float(fwd["live_days"][idx_c]),
                    "csi_d5": float(fwd["csi_d5"]), "csi_d10": float(fwd["csi_d10"]),
                    "csi_d15": float(fwd["csi_d15"]), "csi_live": float(fwd["csi_live"][idx_c]),
                }
                for h_i in range(15):
                    row_d[f"c{h_i+1:02d}"] = float(fwd["cum_15"][h_i, idx_c])
                    row_d[f"csi_c{h_i+1:02d}"] = float(fwd["csi_cum_15"][h_i])
                rows.append(row_d)

    pdf = pd.DataFrame(rows)
    out_pq = OUT_DIR / "panel_track_stocks_2y.parquet"
    pdf.to_parquet(out_pq, index=False)

    # Reconcile Track-1 EW vs SSOT
    t1_b = pdf[(pdf["track_rank"] == 1) & (pdf["buyable"]) & (pdf["has_zsxq"]) & (pdf["avail_days"] >= 15)]
    ew_day = t1_b.groupby("trade_date", as_index=False)[["ret_d5", "ret_d10"]].mean()
    ss_sub = ssot[ssot["has_zsxq"] & (ssot["avail_days"] >= 15)][["trade_date", "track_d5", "track_d10", "track_max15"]]
    m = ew_day.merge(ss_sub, on="trade_date")
    d5_err = float((m["ret_d5"] - m["track_d5"]).abs().max())
    d10_err = float((m["ret_d10"] - m["track_d10"]).abs().max())
    print(f"[Step2 DONE in {time.time()-t0:.1f}s] rows={len(pdf)}, d5_max_err={d5_err:.4f}pp, d10_max_err={d10_err:.4f}pp", flush=True)


if __name__ == "__main__":
    main()

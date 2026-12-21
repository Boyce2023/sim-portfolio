#!/usr/bin/env python3
"""5Y Strict-PIT Fundamental Event Archetypes x Same-Sector Leader Alpha Backtest.

ZERO traditional financial ratios used: only event change, TAM change, Net Profit change.
Integrates:
  - Strict PIT L1/L2 track membership (all_a_mainline_pit_5y.parquet)
  - Official 221-track benchmark & wave starts (a2_track_daily_bench_5y_pit.parquet,
    a2_track_wave_starts_5y_pit.parquet)
  - Full SH/SZ + delisted daily OHLC (a_daily.parquet + a_delisted_daily.parquet)
Outputs:
  - research_archetype_backtest_results.json
  - research_archetype_summary_tables.csv
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
WORK_DIR = Path(
    "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/"
    "rd_track_leader_alpha_20261221"
)
EVENTS_PATH = WORK_DIR / "research_event_archetypes_5y_pit.parquet"
FLAGS_PATH = WORK_DIR / "research_stock_event_flags_5y_pit.parquet"
A2_BENCH_PATH = WORK_DIR / "a2_track_daily_bench_5y_pit.parquet"
A2_WAVES_PATH = WORK_DIR / "a2_track_wave_starts_5y_pit.parquet"
L3_POOLS_PATH = DATA_DIR / "mainline_master" / "l3_core_pools_latest.json"
OUT_JSON = WORK_DIR / "research_archetype_backtest_results.json"
OUT_CSV = WORK_DIR / "research_archetype_summary_tables.csv"

START_BT = "2021-02-01"
END_BT = "2026-12-18"
HORIZONS = (10, 20, 40, 60)
FRICTION = 0.008  # 80 bps round-trip

PERIODS = {
    "ALL_5Y": ("2021-02-01", "2026-12-18"),
    "P1_2021_2023": ("2021-02-01", "2023-12-29"),
    "P2_2024_2025": ("2024-01-02", "2025-12-31"),
    "R3Y_2024_2026": ("2024-01-02", "2026-12-18"),
    "P3_2026": ("2026-01-05", "2026-12-18"),
    "DENSE_2025_2026": ("2025-01-02", "2026-12-18"),
}

NOTICE_SPARSE_ARCHS = {
    "E3_CONTROL_MA", "E3a_CONTROL_CHANGE", "E3b_MA_ACQ",
    "E4a_CONTRACT_NOTICE", "E5_CAPEX_EXPAND",
    "E6_GOV_INCENTIVE", "E6a_MGMT_CHANGE", "E6b_INCENTIVE", "E6c_BUYBACK",
    "E7c_NOTICE_NEW_PROD",
}


def load_price_matrices() -> dict:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    a1 = pd.read_parquet(DATA_DIR / "cn_hk_price_db" / "a_daily.parquet", columns=cols)
    a1 = a1[(a1["date"] >= "2020-12-15") & (a1["date"] <= END_BT)]
    a2 = pd.read_parquet(DATA_DIR / "cn_hk_price_db" / "a_delisted_daily.parquet", columns=cols)
    a2 = a2[(a2["date"] >= "2020-12-15") & (a2["date"] <= END_BT)]
    ad = pd.concat([a1, a2], ignore_index=True)
    ad["code6"] = ad["ticker"].astype(str).str.slice(0, 6)
    ad["date"] = pd.to_datetime(ad["date"]).to_numpy(dtype="datetime64[D]")
    ad = ad.drop_duplicates(subset=["date", "code6"], keep="first")
    del a1, a2

    dates = np.sort(ad["date"].unique())
    codes = np.sort(ad["code6"].unique())
    n_t, n_s = len(dates), len(codes)
    dt2i = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    cd2j = {str(c): j for j, c in enumerate(codes)}
    ri = np.searchsorted(dates, ad["date"].to_numpy())
    ci = np.searchsorted(codes, ad["code6"].to_numpy())

    def fill(df_src: pd.DataFrame, col: str) -> np.ndarray:
        m = np.full((n_t, n_s), np.nan, dtype=np.float32)
        m[ri, ci] = pd.to_numeric(df_src[col], errors="coerce").to_numpy(dtype=np.float32)
        return m

    o_raw, h_raw, l_raw, c_raw = fill(ad, "open"), fill(ad, "high"), fill(ad, "low"), fill(ad, "close")
    adj_c, vol = fill(ad, "adj_close"), fill(ad, "volume")
    del ad

    # Adjusted open aligned to adj_close scale; keep terminal adj_close ffilled for delisted exit
    adj_ratio = np.where((c_raw > 0) & np.isfinite(adj_c), adj_c / c_raw, np.nan).astype(np.float32)
    adj_o = (o_raw * adj_ratio).astype(np.float32)
    adj_c_ff = pd.DataFrame(adj_c).ffill().to_numpy(dtype=np.float32)
    prev_c_raw = np.vstack([np.full((1, n_s), np.nan, dtype=np.float32), c_raw[:-1]])
    prev_adj_c = np.vstack([np.full((1, n_s), np.nan, dtype=np.float32), adj_c_ff[:-1]])

    is_20cm = np.array([str(c).startswith(("30", "68")) for c in codes], dtype=bool)
    lim_thr = np.where(is_20cm, 0.195, 0.095).astype(np.float32)[None, :]
    open_ret_raw = np.where((prev_c_raw > 0) & np.isfinite(o_raw), o_raw / prev_c_raw - 1.0, np.nan)
    one_word_up = (
        np.isfinite(o_raw) & (o_raw > 0) & (o_raw == h_raw) & (h_raw == l_raw)
        & (open_ret_raw >= lim_thr)
    )
    gap_lim_up = np.isfinite(open_ret_raw) & (open_ret_raw >= lim_thr)
    unbuyable_open = (
        (~np.isfinite(o_raw)) | (o_raw <= 0) | (~np.isfinite(vol)) | (vol <= 0)
        | (~np.isfinite(prev_c_raw)) | (prev_c_raw <= 0) | gap_lim_up
        | (~np.isfinite(adj_o)) | (adj_o <= 0)
    )
    # Also unbuyable close for sensitivity check (limit-up close)
    close_ret_raw = np.where((prev_c_raw > 0) & np.isfinite(c_raw), c_raw / prev_c_raw - 1.0, np.nan)
    unbuyable_close = (
        (~np.isfinite(c_raw)) | (c_raw <= 0) | (~np.isfinite(vol)) | (vol <= 0)
        | (np.isfinite(close_ret_raw) & (close_ret_raw >= lim_thr))
        | (~np.isfinite(adj_c)) | (adj_c <= 0)
    )

    # STRICT: ONLY load isST and market cap (ZERO PE/PB/PS/PCF columns!)
    val = pd.read_parquet(
        DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet",
        columns=["date", "code", "isST", "total_mv_yi"],
    )
    val = val[(val["date"] >= "2020-12-15") & (val["date"] <= END_BT)].copy()
    val["date"] = pd.to_datetime(val["date"]).to_numpy(dtype="datetime64[D]")
    val["code6"] = val["code"].astype(str).str.slice(0, 6).str.zfill(6)
    val = val[val["code6"].isin(cd2j)].drop_duplicates(subset=["date", "code6"], keep="last")
    v_ri = np.searchsorted(dates, val["date"].to_numpy())
    v_ok = (v_ri < n_t) & (dates[np.minimum(v_ri, n_t - 1)] == val["date"].to_numpy())
    val = val.loc[v_ok]
    v_ri = v_ri[v_ok]
    v_ci = np.searchsorted(codes, val["code6"].to_numpy())

    is_st = np.full((n_t, n_s), np.nan, dtype=np.float32)
    mcap = np.full((n_t, n_s), np.nan, dtype=np.float32)
    is_st[v_ri, v_ci] = pd.to_numeric(val["isST"], errors="coerce").to_numpy(dtype=np.float32)
    mcap[v_ri, v_ci] = pd.to_numeric(val["total_mv_yi"], errors="coerce").to_numpy(dtype=np.float32)
    del val
    # Forward-fill isST and scale mcap strictly forward after 2026-11-26 using adj_c_ff
    is_st = pd.DataFrame(is_st).ffill().fillna(0).to_numpy(dtype=bool)
    mcap_df = pd.DataFrame(mcap)
    last_known_mcap = mcap_df.ffill().to_numpy(dtype=np.float32)
    # Track adj_c at the last observed mcap row to adjust price drift cleanly for the 16 trailing days
    mcap_c = np.where(np.isfinite(mcap), adj_c_ff, np.nan).astype(np.float32)
    last_mcap_c = pd.DataFrame(mcap_c).ffill().to_numpy(dtype=np.float32)
    mcap_ff = np.where(
        np.isfinite(mcap), mcap,
        np.where((last_known_mcap > 0) & (last_mcap_c > 0), last_known_mcap * (adj_c_ff / last_mcap_c), last_known_mcap),
    ).astype(np.float32)

    return {
        "dates": dates, "codes": codes, "dt2i": dt2i, "cd2j": cd2j,
        "adj_o": adj_o, "adj_c": adj_c_ff, "prev_adj_c": prev_adj_c,
        "unbuyable_open": unbuyable_open, "one_word_up": one_word_up,
        "unbuyable_close": unbuyable_close, "is_st": is_st, "mcap": mcap_ff,
    }


def load_pit_mainline(px: dict) -> dict:
    ml = pd.read_parquet(
        DATA_DIR / "mainline_master" / "all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l2_id"],
    )
    ml["as_of_date"] = pd.to_datetime(ml["as_of_date"]).to_numpy(dtype="datetime64[D]")
    ml["code6"] = ml["code6"].astype(str).str.slice(0, 6).str.zfill(6)
    ml = ml[ml["code6"].isin(px["cd2j"])].copy()
    snap_dates = np.sort(ml["as_of_date"].unique())
    l1_ids = sorted(ml["l1_id"].dropna().unique())
    l2_ids = sorted(ml["l2_id"].dropna().unique())
    l1_map = {k: i for i, k in enumerate(l1_ids)}
    l2_map = {k: i for i, k in enumerate(l2_ids)}

    n_k, n_s = len(snap_dates), len(px["codes"])
    snap_l1 = np.full((n_k, n_s), -1, dtype=np.int16)
    snap_l2 = np.full((n_k, n_s), -1, dtype=np.int16)
    ki = np.searchsorted(snap_dates, ml["as_of_date"].to_numpy())
    si = np.searchsorted(px["codes"], ml["code6"].to_numpy())
    snap_l1[ki, si] = ml["l1_id"].map(l1_map).fillna(-1).to_numpy(dtype=np.int16)
    snap_l2[ki, si] = ml["l2_id"].map(l2_map).fillna(-1).to_numpy(dtype=np.int16)
    # Build peer index lists per (snap_idx, track_id)
    l1_members: dict[tuple[int, int], np.ndarray] = {}
    l2_members: dict[tuple[int, int], np.ndarray] = {}
    for k in range(n_k):
        row1, row2 = snap_l1[k], snap_l2[k]
        for tid in np.unique(row1):
            if tid >= 0:
                l1_members[(k, int(tid))] = np.flatnonzero(row1 == tid)
        for tid in np.unique(row2):
            if tid >= 0:
                l2_members[(k, int(tid))] = np.flatnonzero(row2 == tid)
    return {
        "snap_dates": snap_dates, "snap_l1": snap_l1, "snap_l2": snap_l2,
        "l1_ids": l1_ids, "l2_ids": l2_ids,
        "l1_members": l1_members, "l2_members": l2_members,
    }


def enrich_events_with_returns(ev: pd.DataFrame, px: dict, ml: dict) -> pd.DataFrame:
    dates, n_t = px["dates"], len(px["dates"])
    ev = ev.copy()
    ev["trade_date"] = pd.to_datetime(ev["trade_date"]).to_numpy(dtype="datetime64[D]")
    ev = ev[(ev["trade_date"] >= np.datetime64(START_BT)) & (ev["trade_date"] <= np.datetime64(END_BT))].copy()
    ev = ev[ev["code6"].isin(px["cd2j"])].copy()
    ev["t_sig"] = np.searchsorted(dates, ev["trade_date"].to_numpy())
    ev = ev[ev["t_sig"] < n_t - 1].copy()  # must have T+1 bar
    ev["s_idx"] = np.searchsorted(px["codes"], ev["code6"].to_numpy())
    ev["t_ent"] = ev["t_sig"] + 1
    ev["buy_date"] = dates[ev["t_ent"].to_numpy()]

    t_sig = ev["t_sig"].to_numpy()
    t_ent = ev["t_ent"].to_numpy()
    s_idx = ev["s_idx"].to_numpy()

    # Strict PIT snapshot index: as_of_date <= trade_date
    k_idx = np.searchsorted(ml["snap_dates"], ev["trade_date"].to_numpy(), side="right") - 1
    ev["snap_idx"] = k_idx
    ev = ev[k_idx >= 0].copy()
    t_sig, t_ent, s_idx, k_idx = (
        ev["t_sig"].to_numpy(), ev["t_ent"].to_numpy(),
        ev["s_idx"].to_numpy(), ev["snap_idx"].to_numpy(),
    )

    ev["l1_idx"] = ml["snap_l1"][k_idx, s_idx]
    ev["l2_idx"] = ml["snap_l2"][k_idx, s_idx]
    ev["is_st_sig"] = px["is_st"][t_sig, s_idx] | px["is_st"][t_ent, s_idx]
    ev["one_word_up"] = px["one_word_up"][t_ent, s_idx]
    ev["unbuyable_open"] = px["unbuyable_open"][t_ent, s_idx]
    ev["unbuyable_close"] = px["unbuyable_close"][t_ent, s_idx]
    ev["mcap_yi"] = px["mcap"][t_sig, s_idx]

    adj_o, adj_c, prev_c = px["adj_o"], px["adj_c"], px["prev_adj_c"]
    o_ent = adj_o[t_ent, s_idx]
    c_ent = adj_c[t_ent, s_idx]
    c_sig = adj_c[t_sig, s_idx]
    c_pre = prev_c[t_sig, s_idx]
    ev["t0_day_ret"] = np.where((c_pre > 0) & np.isfinite(c_sig), c_sig / c_pre - 1.0, np.nan)
    ev["t1_gap"] = np.where((c_sig > 0) & np.isfinite(o_ent), o_ent / c_sig - 1.0, np.nan)

    # Individual stock forward returns from T+1 open (and T+1 close sensitivity + segmented curve)
    for h in (5, 10, 20, 40, 60):
        ok = (t_ent + h) < n_t
        r = np.full(len(ev), np.nan, dtype=np.float32)
        r[ok] = np.where(o_ent[ok] > 0, adj_c[t_ent[ok] + h, s_idx[ok]] / o_ent[ok] - 1.0, np.nan)
        ev[f"ret_{h}d"] = r
    for h in (20, 60):
        ok = (t_ent + h) < n_t
        rc = np.full(len(ev), np.nan, dtype=np.float32)
        rc[ok] = np.where(c_ent[ok] > 0, adj_c[t_ent[ok] + h, s_idx[ok]] / c_ent[ok] - 1.0, np.nan)
        ev[f"ret_c_{h}d"] = rc
    # Segmented curve: D6..D20 and D21..D60
    ok20, ok60 = (t_ent + 20) < n_t, (t_ent + 60) < n_t
    c5 = adj_c[np.minimum(t_ent + 5, n_t - 1), s_idx]
    c20 = adj_c[np.minimum(t_ent + 20, n_t - 1), s_idx]
    c60 = adj_c[np.minimum(t_ent + 60, n_t - 1), s_idx]
    ev["seg_6_20"] = np.where(ok20 & (c5 > 0), c20 / c5 - 1.0, np.nan).astype(np.float32)
    ev["seg_21_60"] = np.where(ok60 & (c20 > 0), c60 / c20 - 1.0, np.nan).astype(np.float32)
    return ev.reset_index(drop=True)


def _compute_track_stats(
    ev: pd.DataFrame, px: dict, members: dict, col_tid: str, prefix: str, min_peers: int
) -> None:
    n = len(ev)
    n_t = len(px["dates"])
    adj_o, adj_c, is_st = px["adj_o"], px["adj_c"], px["is_st"]
    for h in (5, 10, 20, 40, 60):
        ev[f"trk_{prefix}_{h}d"] = np.full(n, np.nan, dtype=np.float32)
        ev[f"ex_{prefix}_{h}d"] = np.full(n, np.nan, dtype=np.float32)
        if h in (20, 60):
            ev[f"pct_{prefix}_{h}d"] = np.full(n, np.nan, dtype=np.float32)
            ev[f"num1_{prefix}_{h}d"] = np.zeros(n, dtype=bool)
            ev[f"npeer_{prefix}_{h}d"] = np.zeros(n, dtype=np.int16)
    ev[f"trk_{prefix}_past5d"] = np.full(n, np.nan, dtype=np.float32)
    ev[f"ex_{prefix}_seg_6_20"] = np.full(n, np.nan, dtype=np.float32)
    ev[f"ex_{prefix}_seg_21_60"] = np.full(n, np.nan, dtype=np.float32)

    t_ent_arr = ev["t_ent"].to_numpy()
    k_arr = ev["snap_idx"].to_numpy()
    tid_arr = ev[col_tid].to_numpy()
    valid = ev.index[(tid_arr >= 0) & (~ev["is_st_sig"].to_numpy())].to_numpy()
    if len(valid) == 0:
        return

    # Group row indices by (t_ent, snap_idx, tid)
    grp_df = pd.DataFrame({"pos": valid, "t_ent": t_ent_arr[valid], "k": k_arr[valid], "tid": tid_arr[valid]})
    ret_cols = {h: ev[f"ret_{h}d"].to_numpy() for h in (5, 10, 20, 40, 60)}
    seg6_col = ev["seg_6_20"].to_numpy()
    seg21_col = ev["seg_21_60"].to_numpy()

    out_trk = {h: ev[f"trk_{prefix}_{h}d"].to_numpy(copy=True) for h in (5, 10, 20, 40, 60)}
    out_ex = {h: ev[f"ex_{prefix}_{h}d"].to_numpy(copy=True) for h in (5, 10, 20, 40, 60)}
    out_pct = {h: ev[f"pct_{prefix}_{h}d"].to_numpy(copy=True) for h in (20, 60)}
    out_num1 = {h: ev[f"num1_{prefix}_{h}d"].to_numpy(copy=True) for h in (20, 60)}
    out_np = {h: ev[f"npeer_{prefix}_{h}d"].to_numpy(copy=True) for h in (20, 60)}
    out_p5 = ev[f"trk_{prefix}_past5d"].to_numpy(copy=True)
    out_s6 = ev[f"ex_{prefix}_seg_6_20"].to_numpy(copy=True)
    out_s21 = ev[f"ex_{prefix}_seg_21_60"].to_numpy(copy=True)

    for key_t, g in grp_df.groupby(["t_ent", "k", "tid"], sort=False):
        assert isinstance(key_t, tuple)
        te_i, k_i, tid_i = int(key_t[0]), int(key_t[1]), int(key_t[2])
        peers = members.get((k_i, tid_i))
        if peers is None or len(peers) < min_peers:
            continue
        p_o = adj_o[te_i, peers]
        ok_p = (~is_st[te_i - 1, peers]) & np.isfinite(p_o) & (p_o > 0)
        p_idx = peers[ok_p]
        if len(p_idx) < min_peers:
            continue
        po = adj_o[te_i, p_idx]
        pos = g["pos"].to_numpy()
        # Causal past 5d track return (up to T_sig close = te_i - 1)
        if te_i >= 6:
            c_t0 = adj_c[te_i - 1, p_idx]
            c_tm5 = adj_c[te_i - 6, p_idx]
            ok5 = np.isfinite(c_t0) & np.isfinite(c_tm5) & (c_tm5 > 0)
            if ok5.any():
                out_p5[pos] = float(np.nanmean(c_t0[ok5] / c_tm5[ok5] - 1.0))

        for h in (5, 10, 20, 40, 60):
            if te_i + h >= n_t:
                continue
            pr = adj_c[te_i + h, p_idx] / po - 1.0
            pr = pr[np.isfinite(pr)]
            if len(pr) < min_peers:
                continue
            mu = float(np.mean(pr))
            sr = ret_cols[h][pos]
            out_trk[h][pos] = mu
            out_ex[h][pos] = sr - mu
            if h in (20, 60):
                p_sorted = np.sort(pr)
                m = float(len(p_sorted))
                mx = float(p_sorted[-1])
                lo = np.searchsorted(p_sorted, sr, side="left")
                hi = np.searchsorted(p_sorted, sr, side="right")
                out_pct[h][pos] = np.where(np.isfinite(sr), 0.5 * (lo + hi) / m, np.nan)
                out_num1[h][pos] = np.isfinite(sr) & (sr >= mx - 1e-6)
                out_np[h][pos] = int(len(p_sorted))

        if te_i + 20 < n_t:
            c5, c20 = adj_c[te_i + 5, p_idx], adj_c[te_i + 20, p_idx]
            ok = np.isfinite(c5) & np.isfinite(c20) & (c5 > 0)
            if ok.sum() >= min_peers:
                out_s6[pos] = seg6_col[pos] - float(np.mean(c20[ok] / c5[ok] - 1.0))
        if te_i + 60 < n_t:
            c20, c60 = adj_c[te_i + 20, p_idx], adj_c[te_i + 60, p_idx]
            ok = np.isfinite(c20) & np.isfinite(c60) & (c20 > 0)
            if ok.sum() >= min_peers:
                out_s21[pos] = seg21_col[pos] - float(np.mean(c60[ok] / c20[ok] - 1.0))

    for h in (5, 10, 20, 40, 60):
        ev[f"trk_{prefix}_{h}d"] = out_trk[h]
        ev[f"ex_{prefix}_{h}d"] = out_ex[h]
        if h in (20, 60):
            ev[f"pct_{prefix}_{h}d"] = out_pct[h]
            ev[f"num1_{prefix}_{h}d"] = out_num1[h]
            ev[f"npeer_{prefix}_{h}d"] = out_np[h]
    ev[f"trk_{prefix}_past5d"] = out_p5
    ev[f"ex_{prefix}_seg_6_20"] = out_s6
    ev[f"ex_{prefix}_seg_21_60"] = out_s21


def summarize_slice(df: pd.DataFrame, prefix: str = "l1") -> dict:
    n_tot = int(len(df))
    if n_tot == 0:
        return {"n": 0}
    n_yizi = int(df["one_word_up"].sum())
    n_unbuy = int(df["unbuyable_open"].sum())
    d = df[~df["unbuyable_open"]].copy()
    if len(d) == 0:
        return {"n": n_tot, "n_unbuy": n_unbuy, "n_yizi": n_yizi, "n_buyable": 0}
    res: dict = {
        "n_raw": n_tot,
        "n_yizi": n_yizi,
        "n_unbuy": n_unbuy,
        "unbuy_pct": round(100.0 * n_unbuy / n_tot, 2),
        "n_buyable": int(len(d)),
        "t0_day_ret_pct": _mean_pct(d["t0_day_ret"]),
        "t1_gap_pct": _mean_pct(d["t1_gap"]),
    }
    for h in (5, 10, 20, 40, 60):
        raw_s = d[f"ret_{h}d"].dropna()
        ex_s = d[f"ex_{prefix}_{h}d"].dropna()
        if len(raw_s) == 0:
            continue
        res[f"n_{h}d"] = int(len(ex_s))
        res[f"raw_{h}d"] = round(float(raw_s.mean() * 100.0), 3)
        res[f"ex_{h}d"] = round(float(ex_s.mean() * 100.0), 3) if len(ex_s) else None
        if len(ex_s):
            # Date-equal-weight mean (D15 anti-cluster)
            deq = d.loc[ex_s.index].groupby("trade_date")[f"ex_{prefix}_{h}d"].mean()
            res[f"ex_deq_{h}d"] = round(float(deq.mean() * 100.0), 3)
            res[f"win_vs_trk_{h}d"] = round(float((ex_s > 0).mean() * 100.0), 2)
            wins = ex_s[ex_s > 0]
            loss = ex_s[ex_s < 0]
            res[f"payoff_ex_{h}d"] = round(float(wins.mean() / abs(loss.mean())), 3) if len(wins) and len(loss) else None
            # L2 excess alongside L1
            ex2 = d[f"ex_l2_{h}d"].dropna()
            if len(ex2):
                res[f"ex_l2_{h}d"] = round(float(ex2.mean() * 100.0), 3)
    for h in (20, 60):
        pc = d[f"pct_{prefix}_{h}d"].dropna()
        if len(pc):
            res[f"top20_{h}d"] = round(float((pc >= 0.80).mean() * 100.0), 2)
            res[f"top10_{h}d"] = round(float((pc >= 0.90).mean() * 100.0), 2)
            res[f"num1_{h}d"] = round(float(d.loc[pc.index, f"num1_{prefix}_{h}d"].mean() * 100.0), 2)
            res[f"avg_npeer_{h}d"] = round(float(d.loc[pc.index, f"npeer_{prefix}_{h}d"].mean()), 1)
    # Segmented sell-the-news curve
    res["seg_1_5_raw"] = _mean_pct(d["ret_5d"])
    res["seg_1_5_ex"] = _mean_pct(d[f"ex_{prefix}_5d"])
    res["seg_6_20_raw"] = _mean_pct(d["seg_6_20"])
    res["seg_6_20_ex"] = _mean_pct(d[f"ex_{prefix}_seg_6_20"])
    res["seg_21_60_raw"] = _mean_pct(d["seg_21_60"])
    res["seg_21_60_ex"] = _mean_pct(d[f"ex_{prefix}_seg_21_60"])
    # T+1 close sensitivity
    dc = df[~df["unbuyable_close"]]
    for h in (20, 60):
        rc = dc[f"ret_c_{h}d"].dropna()
        trk = dc[f"trk_{prefix}_{h}d"].loc[rc.index]
        if len(rc):
            res[f"t1close_raw_{h}d"] = round(float(rc.mean() * 100.0), 3)
            res[f"t1close_ex_{h}d"] = round(float((rc - trk).dropna().mean() * 100.0), 3) if trk.notna().any() else None
    return res


def _mean_pct(s: pd.Series) -> float | None:
    s = s.dropna()
    return round(float(s.mean() * 100.0), 3) if len(s) else None


def run_rotation_portfolio(df: pd.DataFrame, all_dates: np.ndarray, hold_h: int = 20, max_slots: int = 5) -> dict:
    """D15 non-overlapping multi-slot & date-equal-weight rotation net of 80bps vs same-L1 benchmark."""
    d = df[(~df["unbuyable_open"]) & df[f"ret_{hold_h}d"].notna() & df[f"trk_l1_{hold_h}d"].notna()].copy()
    if len(d) < 20:
        return {"n_trades": int(len(d))}
    d = d.sort_values(["buy_date", "strength"], ascending=[True, False])
    # Single-slot & 5-slot rotation (staggered by slot availability date)
    out = {}
    for label, n_slots in (("single_slot", 1), ("slots_5", max_slots)):
        slot_free = [np.datetime64("1900-01-01")] * n_slots
        slot_eq = [1.0] * n_slots
        slot_bm = [1.0] * n_slots
        trades_net, trades_bm = [], []
        for bd, g in d.groupby("buy_date", sort=True):
            bd64 = np.datetime64(bd, "D")
            free_i = [i for i in range(n_slots) if slot_free[i] <= bd64]
            if not free_i:
                continue
            picks = g.head(len(free_i))
            for k_i, (_, row) in enumerate(picks.iterrows()):
                si = free_i[k_i]
                r_net = float(row[f"ret_{hold_h}d"]) - FRICTION
                r_bm = float(row[f"trk_l1_{hold_h}d"])
                slot_eq[si] *= max(0.05, 1.0 + r_net)
                slot_bm[si] *= max(0.05, 1.0 + r_bm)
                # Free after hold_h trading days
                ti = int(row["t_ent"]) + hold_h
                slot_free[si] = all_dates[min(ti, len(all_dates) - 1)]
                trades_net.append(r_net)
                trades_bm.append(r_bm)
        eq_mean = float(np.mean(slot_eq))
        bm_mean = float(np.mean(slot_bm))
        tn = np.array(trades_net)
        tb = np.array(trades_bm)
        # Trade-sequence max drawdown & Calmar approx on cumulative equal-weight slot avg
        cum = np.cumprod(1.0 + (tn - tb) / n_slots)
        peak = np.maximum.accumulate(cum)
        dd = float(np.min(cum / peak - 1.0)) if len(cum) else 0.0
        out[label] = {
            "n_trades": int(len(tn)),
            "cum_net_ret_pct": round((eq_mean - 1.0) * 100.0, 2),
            "cum_trk_bm_pct": round((bm_mean - 1.0) * 100.0, 2),
            "net_excess_cum_pct": round((eq_mean - bm_mean) * 100.0, 2),
            "avg_trade_net_ex_pct": round(float(np.mean(tn - tb) * 100.0), 3),
            "excess_win_pct": round(float(np.mean(tn > tb) * 100.0), 2),
            "excess_mdd_pct": round(dd * 100.0, 2),
        }
    return out


def attach_event_lookback_flags(ev: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal prior-60td archetype flags (e1..e8) from research_stock_event_flags_5y_pit.parquet."""
    fl_cols = ["trade_date", "code6"] + [f"e{i}_60d" for i in range(1, 9)] + [f"e{i}_30d" for i in range(1, 9)]
    fl = pd.read_parquet(FLAGS_PATH, columns=fl_cols)
    fl["trade_date"] = pd.to_datetime(fl["trade_date"]).to_numpy(dtype="datetime64[D]")
    merged = ev.merge(fl, on=["trade_date", "code6"], how="left")
    for i in range(1, 9):
        merged[f"e{i}_60d"] = merged[f"e{i}_60d"].fillna(0).astype(np.int8)
        merged[f"e{i}_30d"] = merged[f"e{i}_30d"].fillna(0).astype(np.int8)
    merged["n_arch_60d"] = sum(merged[f"e{i}_60d"] for i in range(1, 9))
    merged["n_arch_30d"] = sum(merged[f"e{i}_30d"] for i in range(1, 9))
    return merged


def evaluate_a2_221_wave_starts(px: dict) -> dict:
    """Align 100% with astock2 official 221-track wave-start benchmark (4,355 starts & 266 C1 buy days)."""
    pools_raw = json.loads(L3_POOLS_PATH.read_text(encoding="utf-8"))
    seg_to_codes = {
        s["seg"]: [str(c)[:6].zfill(6) for c in s["codes"]]
        for segs in pools_raw["l1_segments"].values()
        for s in segs
    }
    ws = pd.read_parquet(A2_WAVES_PATH)
    ws["trade_date"] = pd.to_datetime(ws["trade_date"]).to_numpy(dtype="datetime64[D]")
    fl = pd.read_parquet(
        FLAGS_PATH,
        columns=["trade_date", "code6"] + [f"e{i}_30d" for i in range(1, 9)] + [f"e{i}_60d" for i in range(1, 9)],
    )
    fl["trade_date"] = pd.to_datetime(fl["trade_date"]).to_numpy(dtype="datetime64[D]")
    fl["n_arch_60d"] = sum(fl[f"e{i}_60d"].astype(np.int8) for i in range(1, 9))
    # Build (l3_name, code6) table
    l3_rows = [(seg, c) for seg, cs in seg_to_codes.items() for c in cs if c in px["cd2j"]]
    l3_df = pd.DataFrame(l3_rows, columns=pd.Index(["l3_name", "code6"])).drop_duplicates()

    dates = px["dates"]
    n_t = len(dates)
    adj_o, adj_c = px["adj_o"], px["adj_c"]
    unbuy, is_st = px["unbuyable_open"], px["is_st"]
    cd2j = px["cd2j"]

    ws_sub = ws[ws["is_wave_start"] | ws["is_2y_l3_top1"]].copy()
    ws_sub["t_sig"] = np.searchsorted(dates, ws_sub["trade_date"].to_numpy())
    ws_sub = ws_sub[ws_sub["t_sig"] < n_t - 1].copy()
    ws_sub["t_ent"] = ws_sub["t_sig"] + 1

    # Expand wave starts x member stocks
    panel = ws_sub[[
        "trade_date", "t_sig", "t_ent", "l3_name", "is_wave_start",
        "is_2y_l3_top1", "is_2y_c1_buy",
        "track_ret_10d", "track_ret_20d", "track_ret_40d", "track_ret_60d",
        "mkt_ret_10d", "mkt_ret_20d", "mkt_ret_40d", "mkt_ret_60d",
    ]].merge(l3_df, on="l3_name", how="inner")
    panel["s_idx"] = panel["code6"].map(cd2j).astype(np.int32)
    t_sig = panel["t_sig"].to_numpy()
    t_ent = panel["t_ent"].to_numpy()
    s_idx = panel["s_idx"].to_numpy()
    panel["is_st"] = is_st[t_sig, s_idx] | is_st[t_ent, s_idx]
    panel["unbuy"] = unbuy[t_ent, s_idx]
    panel = panel[(~panel["is_st"]) & (~panel["unbuy"])].copy()
    t_ent = panel["t_ent"].to_numpy()
    s_idx = panel["s_idx"].to_numpy()
    o_ent = adj_o[t_ent, s_idx]
    for h in HORIZONS:
        ok = (t_ent + h) < n_t
        r = np.full(len(panel), np.nan, dtype=np.float32)
        r[ok] = np.where(o_ent[ok] > 0, (adj_c[t_ent[ok] + h, s_idx[ok]] / o_ent[ok] - 1.0) * 100.0, np.nan)
        panel[f"stk_ret_{h}d"] = r
        panel[f"ex_l3_{h}d"] = r - panel[f"track_ret_{h}d"].to_numpy(dtype=np.float32)
        panel[f"ex_mkt_{h}d"] = r - panel[f"mkt_ret_{h}d"].to_numpy(dtype=np.float32)

    panel = panel.merge(fl, on=["trade_date", "code6"], how="left")
    for i in range(1, 9):
        panel[f"e{i}_30d"] = panel[f"e{i}_30d"].fillna(0).astype(np.int8)
        panel[f"e{i}_60d"] = panel[f"e{i}_60d"].fillna(0).astype(np.int8)
    panel["n_arch_60d"] = panel["n_arch_60d"].fillna(0).astype(np.int8)
    panel["any_60d"] = (panel["n_arch_60d"] > 0).astype(np.int8)
    panel["e1_e6_60d"] = ((panel["e1_60d"] == 1) & (panel["e6_60d"] == 1)).astype(np.int8)
    panel["e7_e4_60d"] = ((panel["e7_60d"] == 1) & (panel["e4_60d"] == 1)).astype(np.int8)
    panel["multi2_60d"] = (panel["n_arch_60d"] >= 2).astype(np.int8)
    panel["yr"] = pd.to_datetime(panel["trade_date"]).dt.year

    subsets = {
        "WAVE_START_ALL_4355": panel[panel["is_wave_start"]],
        "WAVE_START_2021_2023": panel[panel["is_wave_start"] & (panel["yr"] <= 2023)],
        "WAVE_START_2024_2025": panel[panel["is_wave_start"] & (panel["yr"].isin([2024, 2025]))],
        "WAVE_START_2026": panel[panel["is_wave_start"] & (panel["yr"] == 2026)],
        "L3_TOP1_475": panel[panel["is_2y_l3_top1"]],
        "C1_BUY_266": panel[panel["is_2y_c1_buy"] == True],  # noqa: E712
    }
    flag_defs = [
        ("NO_EVENT_60d", "n_arch_60d == 0"),
        ("ANY_EVENT_60d", "any_60d == 1"),
        ("E1_60d", "e1_60d == 1"), ("E2_60d", "e2_60d == 1"),
        ("E3_60d", "e3_60d == 1"), ("E4_60d", "e4_60d == 1"),
        ("E5_60d", "e5_60d == 1"), ("E6_60d", "e6_60d == 1"),
        ("E7_60d", "e7_60d == 1"), ("E8_60d", "e8_60d == 1"),
        ("E1_30d", "e1_30d == 1"), ("E2_30d", "e2_30d == 1"),
        ("E7_30d", "e7_30d == 1"), ("E8_30d", "e8_30d == 1"),
        ("E1_PLUS_E6_60d", "e1_e6_60d == 1"), ("E7_PLUS_E4_60d", "e7_e4_60d == 1"),
        ("MULTI_2PLUS_60d", "multi2_60d == 1"),
    ]
    out: dict = {"caveat": "l3_core_pools_latest.json is current 221-pool taxonomy; treat 2021-2024 L3 pool membership as cross-team reference alongside primary strict-PIT L1/L2."}
    for sname, sdf in subsets.items():
        s_res: dict = {"n_wave_pairs": int(sdf[["trade_date", "l3_name"]].drop_duplicates().shape[0])}
        p80_s = sdf.groupby(["trade_date", "l3_name"])["stk_ret_20d"].transform("quantile", 0.80)
        p90_s = sdf.groupby(["trade_date", "l3_name"])["stk_ret_20d"].transform("quantile", 0.90)
        for fname, expr in flag_defs:
            sub = sdf.query(expr)
            if len(sub) < 10:
                s_res[fname] = {"n": int(len(sub))}
                continue
            r: dict = {"n": int(len(sub))}
            for h in HORIZONS:
                ex_l3 = sub[f"ex_l3_{h}d"].dropna()
                ex_mk = sub[f"ex_mkt_{h}d"].dropna()
                sr = sub[f"stk_ret_{h}d"].dropna()
                if len(ex_l3):
                    r[f"raw_{h}d"] = round(float(sr.mean()), 3)
                    r[f"ex_l3_{h}d"] = round(float(ex_l3.mean()), 3)
                    r[f"ex_mkt_{h}d"] = round(float(ex_mk.mean()), 3) if len(ex_mk) else None
                    r[f"win_l3_{h}d"] = round(float((ex_l3 > 0).mean() * 100.0), 2)
            ok20 = sub["stk_ret_20d"].notna()
            if ok20.any():
                idx_ok = sub.index[ok20]
                r["top20_in_wave_20d"] = round(float((sub.loc[idx_ok, "stk_ret_20d"] >= p80_s.loc[idx_ok] - 1e-6).mean() * 100.0), 2)
                r["top10_in_wave_20d"] = round(float((sub.loc[idx_ok, "stk_ret_20d"] >= p90_s.loc[idx_ok] - 1e-6).mean() * 100.0), 2)
            s_res[fname] = r
        out[sname] = s_res
    return out


def attach_a2_daily_bench(ev: pd.DataFrame) -> pd.DataFrame:
    """Attach official astock2 221-track benchmark (track_ret_Nd, mkt_ret_Nd) via primary l3 pool."""
    pools_raw = json.loads(L3_POOLS_PATH.read_text(encoding="utf-8"))
    code_to_l3: dict[str, str] = {}
    for segs in pools_raw["l1_segments"].values():
        for s in segs:
            seg = s["seg"]
            for c in s["codes"]:
                code_to_l3.setdefault(str(c)[:6].zfill(6), seg)
    ev["l3_name_a2"] = ev["code6"].map(code_to_l3)
    bm_cols = [
        "trade_date", "l3_name", "is_wave_start", "is_2y_l3_top1", "is_2y_c1_buy",
        "track_ret_10d", "track_ret_20d", "track_ret_40d", "track_ret_60d",
        "mkt_ret_10d", "mkt_ret_20d", "mkt_ret_40d", "mkt_ret_60d",
    ]
    bm = pd.read_parquet(A2_BENCH_PATH, columns=bm_cols)
    bm["trade_date"] = pd.to_datetime(bm["trade_date"]).to_numpy(dtype="datetime64[D]")
    bm = bm.rename(columns={"l3_name": "l3_name_a2"})
    m = ev.merge(bm, on=["trade_date", "l3_name_a2"], how="left")
    for h in HORIZONS:
        m[f"ex_a2_l3_{h}d"] = m[f"ret_{h}d"] * 100.0 - m[f"track_ret_{h}d"]
        m[f"ex_a2_mkt_{h}d"] = m[f"ret_{h}d"] * 100.0 - m[f"mkt_ret_{h}d"]
    return m


def _a2_bench_summary(df: pd.DataFrame) -> dict:
    d = df[~df["unbuyable_open"]]
    res: dict = {}
    for h in HORIZONS:
        el = d[f"ex_a2_l3_{h}d"].dropna()
        em = d[f"ex_a2_mkt_{h}d"].dropna()
        if len(el):
            res[f"n_l3_{h}d"] = int(len(el))
            res[f"ex_a2_l3_{h}d"] = round(float(el.mean()), 3)
            res[f"win_a2_l3_{h}d"] = round(float((el > 0).mean() * 100.0), 2)
        if len(em):
            res[f"ex_a2_mkt_{h}d"] = round(float(em.mean()), 3)
    return res


def main() -> None:
    t0 = time.perf_counter()
    px = load_price_matrices()
    ml = load_pit_mainline(px)
    ev_raw = pd.read_parquet(EVENTS_PATH)
    ev = enrich_events_with_returns(ev_raw, px, ml)
    ev = ev[~ev["is_st_sig"]].reset_index(drop=True)  # exclude ST strictly
    print(f"Loaded px={px['adj_c'].shape}, events(non-ST)={len(ev)} in {time.perf_counter()-t0:.1f}s")

    _compute_track_stats(ev, px, ml["l1_members"], "l1_idx", "l1", min_peers=5)
    _compute_track_stats(ev, px, ml["l2_members"], "l2_idx", "l2", min_peers=5)
    ev = attach_event_lookback_flags(ev)
    ev = attach_a2_daily_bench(ev)
    print(f"Computed L1/L2/A2 benchmarks in {time.perf_counter()-t0:.1f}s")

    # Size tier (strictly PIT total_mv_yi at signal day close)
    mc = ev["mcap_yi"]
    ev["size_tier"] = np.select(
        [mc < 30.0, (mc >= 30.0) & (mc < 150.0), (mc >= 150.0) & (mc < 500.0), mc >= 500.0],
        ["micro_<30yi", "mid_30_150yi", "core_150_500yi", "big_>500yi"],
        default="unknown",
    )

    results: dict = {
        "meta": {
            "date_range": [START_BT, END_BT],
            "n_stocks_incl_delisted": int(len(px["codes"])),
            "n_events_non_st": int(len(ev)),
            "friction_round_trip_bps": 80,
            "zero_traditional_ratios": True,
            "notice_sparse_2022_2024_warning": sorted(NOTICE_SPARSE_ARCHS),
            "a2_l3_taxonomy_caveat": "l3_core_pools_latest.json is current 221-pool taxonomy; L1/L2 from all_a_mainline_pit_5y.parquet is 100% strict PIT.",
        },
        "archetypes": {},
        "sub_types": {},
        "combos": {},
        "size_tiers_by_archetype": {},
        "track_wave_conditioning_pit_l1": {},
        "rotation_portfolios": {},
        "a2_221_wave_starts": {},
    }
    csv_rows: list[dict] = []

    def eval_group(df_g: pd.DataFrame, name: str, store: dict, do_rot: bool = False) -> None:
        entry: dict = {"sparse_notice_2022_2024": name in NOTICE_SPARSE_ARCHS, "periods": {}}
        for pn, (lo, hi) in PERIODS.items():
            sub = df_g[(df_g["trade_date"] >= np.datetime64(lo)) & (df_g["trade_date"] <= np.datetime64(hi))]
            s = summarize_slice(sub, "l1")
            if s.get("n_buyable", 0) >= 10:
                s["a2_bench"] = _a2_bench_summary(sub)
            entry["periods"][pn] = s
            if pn in ("ALL_5Y", "P1_2021_2023", "P2_2024_2025", "R3Y_2024_2026", "P3_2026", "DENSE_2025_2026") and s.get("n_buyable", 0) > 0:
                csv_rows.append({"group": name, "period": pn, **{k: v for k, v in s.items() if k != "a2_bench"}})
        store[name] = entry
        if do_rot:
            results["rotation_portfolios"][name] = {
                "ALL_5Y_20d": run_rotation_portfolio(df_g, px["dates"], hold_h=20, max_slots=5),
                "DENSE_2025_2026_20d": run_rotation_portfolio(df_g[df_g["trade_date"] >= np.datetime64("2025-01-02")], px["dates"], hold_h=20, max_slots=5),
                "ALL_5Y_40d": run_rotation_portfolio(df_g, px["dates"], hold_h=40, max_slots=5),
            }

    for arch in sorted(ev["archetype"].unique()):
        sub = ev[ev["archetype"] == arch]
        eval_group(sub, arch, results["archetypes"], do_rot=True)
        # Size tier split (use ALL_5Y for full-5Y archs, DENSE_2025_2026 for sparse notice archs)
        sz_base = sub[sub["trade_date"] >= np.datetime64("2025-01-02")] if arch in NOTICE_SPARSE_ARCHS else sub
        sz_map = {}
        for tier in ("micro_<30yi", "mid_30_150yi", "core_150_500yi", "big_>500yi"):
            sz_map[tier] = summarize_slice(sz_base[sz_base["size_tier"] == tier], "l1")
        results["size_tiers_by_archetype"][arch] = {
            "window": "DENSE_2025_2026" if arch in NOTICE_SPARSE_ARCHS else "ALL_5Y",
            "tiers": sz_map,
        }
        # Track-wave conditioning (causal past5d >= +3% vs diagnostic fwd20d >= +5%)
        results["track_wave_conditioning_pit_l1"][arch] = {
            "causal_trk_past5d_ge_3pct": summarize_slice(sz_base[sz_base["trk_l1_past5d"] >= 0.03], "l1"),
            "causal_trk_past5d_lt_0pct": summarize_slice(sz_base[sz_base["trk_l1_past5d"] < 0.0], "l1"),
            "diag_only_trk_fwd20d_ge_5pct": summarize_slice(sz_base[sz_base["trk_l1_20d"] >= 0.05], "l1"),
        }

    for st_name in sorted(ev["sub_type"].unique()):
        eval_group(ev[ev["sub_type"] == st_name], st_name, results["sub_types"], do_rot=False)

    # Deduplicate to 1 row per (trade_date, code6) for clean combo evaluation
    ev_u = ev.sort_values(["trade_date", "code6", "strength"], ascending=[True, True, False]).drop_duplicates(["trade_date", "code6"])
    combo_defs = {
        "COMBO_E1_PLUS_E6_60d": (ev_u["e1_60d"] == 1) & (ev_u["e6_60d"] == 1),
        "COMBO_E7_PLUS_E4_60d": (ev_u["e7_60d"] == 1) & (ev_u["e4_60d"] == 1),
        "COMBO_E3_PLUS_E7_60d": (ev_u["e3_60d"] == 1) & (ev_u["e7_60d"] == 1),
        "COMBO_E1_PLUS_E8_60d": (ev_u["e1_60d"] == 1) & (ev_u["e8_60d"] == 1),
        "COMBO_E2_PLUS_E8_60d": (ev_u["e2_60d"] == 1) & (ev_u["e8_60d"] == 1),
        "COMBO_E1_PLUS_E7_60d": (ev_u["e1_60d"] == 1) & (ev_u["e7_60d"] == 1),
        "COMBO_E1_PLUS_E4_60d": (ev_u["e1_60d"] == 1) & (ev_u["e4_60d"] == 1),
        "COMBO_MULTI_2PLUS_60d": ev_u["n_arch_60d"] >= 2,
        "COMBO_MULTI_3PLUS_60d": ev_u["n_arch_60d"] >= 3,
        "COMBO_ANY_MIDCAP_30_150": ev_u["size_tier"] == "mid_30_150yi",
        "COMBO_E1_MIDCAP": (ev_u["e1_30d"] == 1) & (ev_u["size_tier"] == "mid_30_150yi"),
        "COMBO_E7_E4_MIDCAP": (ev_u["e7_60d"] == 1) & (ev_u["e4_60d"] == 1) & (ev_u["size_tier"] == "mid_30_150yi"),
        "COMBO_ANY_PLUS_TRK_PAST5_GE3": ev_u["trk_l1_past5d"] >= 0.03,
        "COMBO_E1_PLUS_TRK_PAST5_GE3": (ev_u["e1_60d"] == 1) & (ev_u["trk_l1_past5d"] >= 0.03),
    }
    for cname, mask in combo_defs.items():
        eval_group(ev_u[mask], cname, results["combos"], do_rot=(cname in ("COMBO_E1_PLUS_E6_60d", "COMBO_E7_PLUS_E4_60d", "COMBO_MULTI_3PLUS_60d", "COMBO_E1_PLUS_E8_60d")))

    # Official astock2 221-track wave-start conditioning
    results["a2_221_wave_starts"] = evaluate_a2_221_wave_starts(px)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"DONE in {time.perf_counter()-t0:.1f}s -> {OUT_JSON.name}, {OUT_CSV.name}")


if __name__ == "__main__":
    main()

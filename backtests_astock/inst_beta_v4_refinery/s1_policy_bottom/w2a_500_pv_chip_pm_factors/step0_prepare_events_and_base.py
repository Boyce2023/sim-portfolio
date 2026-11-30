#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_events_and_base.py
Constructs Track A (RD029 S1_EOD_ge60 2016-2026 + 5-day entry windows) and
Track B (Policy LLM + National Team V3 + Deep Oversold + Super Volume Thrust)
policy-bottom evaluation cohorts, extracts strictly realizable T+1 09:30 open -> T+H close
forward returns (5d, 10d, 15d, 20d, 30d) net of 30bps round-trip friction, and saves
`w2a_events_tracks.json` + `w2a_eval_base.npz`.
Also runs 2024-12-31 causal verification on Track B event triggers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2a_common import (
    COST_RT,
    RD029_DIR,
    W1_DIR,
    W2A_DIR,
    check_mem,
    load_grid_context,
    load_raw_slice,
)


def build_track_b_dates(pb: pd.DataFrame, valid_w2b_set: set[str], cutoff: str | None = None) -> list[str]:
    """
    Purely causal Track B: Deep Oversold + (Dual Policy/V3>=60 + Super Volume OR Heavy V3>=65) + Thrust.
    Uses ONLY causal columns from `policy_bottom_daily_pit_2016_2026.parquet` (already 2024-12-31 proofed).
    """
    sub = pb[pb["date"].isin(valid_w2b_set)].copy()
    if cutoff is not None:
        sub = sub[sub["date"] <= cutoff].copy()
    sub = sub.sort_values("date").reset_index(drop=True)
    dates = sub["date"].tolist()

    dd60_min5 = sub["bench_dd_60d"].rolling(5, min_periods=1).min().fillna(0.0).to_numpy()
    ew_dd60_min5 = sub["ew_dd60"].rolling(5, min_periods=1).min().fillna(0.0).to_numpy()
    pct_ma20_min5 = sub["pct_above_ma20"].rolling(5, min_periods=1).min().fillna(0.5).to_numpy()
    dt5 = sub["dt_cnt_5d_max"].fillna(0.0).to_numpy()

    v3_eod = sub["v3_score_eod"].fillna(0.0).to_numpy()
    v3_m5 = np.maximum(sub["v3_eod_max_5d"].fillna(0.0).to_numpy(), sub["v3_live_max_5d"].fillna(0.0).to_numpy())
    me_rw_5d = sub["me_t_rescue_weight_5d"].fillna(0.0).to_numpy()
    me_res_5d = sub["me_t_is_rescue_5d"].fillna(0.0).to_numpy()

    amt_r20 = sub["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    amt_j1d = sub["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    etf_spk = sub["etf_max_spike"].fillna(1.0).to_numpy()
    up_r = sub["up_ratio"].fillna(0.5).to_numpy()
    c300_ret20 = sub["csi300_ret20d"].fillna(0.0).to_numpy()

    ov_deep6 = (dd60_min5 <= -0.06) | (ew_dd60_min5 <= -0.08) | (pct_ma20_min5 <= 0.25) | (dt5 >= 40.0)
    ov_deep8 = (dd60_min5 <= -0.08) | (ew_dd60_min5 <= -0.10) | (pct_ma20_min5 <= 0.22) | (dt5 >= 50.0)
    not_hot = c300_ret20 < 0.08
    pol_v3_60 = v3_m5 >= 60.0
    pol_dual = pol_v3_60 & ((me_res_5d >= 1.0) | (me_rw_5d >= 6.0))
    vol_super = (amt_r20 >= 1.20) | (amt_j1d >= 1.30) | (etf_spk >= 1.80)

    mask = (
        (pol_dual & ov_deep6 & (vol_super | (v3_eod >= 65.0)) & (up_r >= 0.65) & not_hot)
        | ((v3_eod >= 65.0) & ov_deep8 & (up_r >= 0.65) & not_hot)
    )

    eps, last = [], -999
    for i in np.flatnonzero(mask):
        if i - last >= 10:
            eps.append(dates[i])
            last = i
    return eps


def expand_win5(eps: list[str], dates_ev: np.ndarray, d_ev_to_i: dict[str, int]) -> list[str]:
    win = set()
    T_ev = len(dates_ev)
    for d in eps:
        i0 = d_ev_to_i.get(d)
        if i0 is None:
            continue
        for k in range(i0, min(T_ev, i0 + 5)):
            win.add(str(dates_ev[k]))
    return sorted(win)


def main() -> None:
    t0 = time.time()
    W2A_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_grid_context(cutoff=None)
    dates_ev = ctx["dates_ev"]
    d_ev_to_i = ctx["d_ev_to_i"]
    T_ev, N = ctx["T_ev"], ctx["N"]

    pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    w2b_set = set(str(d) for d in dates_ev)

    # Track A: RD029 S1_EOD_ge60 all 2016-2026 signal dates
    tl = pd.read_csv(RD029_DIR / "rd029_trades_ledger.csv")
    ta_raw = tl[(tl["strategy"] == "S1_EOD_ge60") & (tl["signal_date"] >= "2016-01-01")]["signal_date"].tolist()
    ta_day0 = sorted([d for d in ta_raw if d in d_ev_to_i])
    ta_win5 = expand_win5(ta_day0, dates_ev, d_ev_to_i)

    # Track B: Policy LLM + V3 + Deep Oversold + Super Volume
    tb_day0 = build_track_b_dates(pb, w2b_set, cutoff=None)
    tb_win5 = expand_win5(tb_day0, dates_ev, d_ev_to_i)

    # 2024-12-31 truncation parity on Track B
    tb_trunc24 = build_track_b_dates(pb, w2b_set, cutoff="2024-12-31")
    tb_pre25_full = [d for d in tb_day0 if d <= "2024-12-31"]
    assert tb_trunc24 == tb_pre25_full, f"Track B 2024-12-31 leak: {tb_trunc24} vs {tb_pre25_full}"

    union_dates = sorted(set(ta_win5) | set(tb_win5))
    eval_ev_indices = np.array([d_ev_to_i[d] for d in union_dates], dtype=np.int32)
    u_d2i = {d: i for i, d in enumerate(union_dates)}
    M = len(union_dates)
    print(
        f"[Step0] Track A: Day0={len(ta_day0)}, Win5={len(ta_win5)} | "
        f"Track B: Day0={len(tb_day0)}, Win5={len(tb_win5)} | Union={M} dates",
        flush=True,
    )

    # Compute exact realizable forward returns & masks on union_dates
    ht = load_raw_slice(ctx, "has_trade", eval_only=True)
    ac = load_raw_slice(ctx, "adj_close", eval_only=True)
    ao = load_raw_slice(ctx, "adj_open", eval_only=True)
    buy = load_raw_slice(ctx, "buyable_T1", eval_only=True)
    fmv = load_raw_slice(ctx, "float_mv_yi", eval_only=True)
    amt20 = load_raw_slice(ctx, "amt20", eval_only=True)
    bt = ctx["bt"]

    exit_m = pd.DataFrame(np.where(ht, ac, np.nan)).bfill().to_numpy(dtype=np.float32)
    del ac
    # Keep delisted tail untouched after last trading day -> NaN if never traded again
    for j in range(N):
        nz = np.flatnonzero(ht[:, j])
        if len(nz) == 0:
            exit_m[:, j] = np.nan
        elif nz[-1] < T_ev - 1:
            exit_m[nz[-1] + 1 :, j] = np.nan
    del ht

    horizons = (5, 10, 15, 20, 30)
    eval_pool = np.zeros((M, N), dtype=bool)
    fwd_net = {H: np.full((M, N), np.nan, dtype=np.float32) for H in horizons}
    t1_gap = np.full((M, N), np.nan, dtype=np.float32)

    ac_raw = load_raw_slice(ctx, "adj_close", eval_only=True)
    non_bj = (bt != 2)[None, :]
    for m_i, ev_i in enumerate(eval_ev_indices):
        t1 = int(ev_i) + 1
        if t1 >= T_ev:
            continue
        op1 = ao[t1]
        c0_px = ac_raw[ev_i]
        m_ok = (
            buy[ev_i]
            & (bt != 2)
            & np.isfinite(fmv[ev_i]) & (fmv[ev_i] >= 20.0)
            & np.isfinite(amt20[ev_i]) & (amt20[ev_i] >= 5e7)
            & np.isfinite(op1) & (op1 > 0)
        )
        eval_pool[m_i] = m_ok
        t1_gap[m_i] = np.where(m_ok & np.isfinite(c0_px) & (c0_px > 0), op1 / c0_px - 1.0, np.nan)
        for H in horizons:
            ex_i = int(ev_i) + H
            if ex_i < T_ev:
                ex_px = exit_m[ex_i]
                valid_h = m_ok & np.isfinite(ex_px) & (ex_px > 0)
                fwd_net[H][m_i] = np.where(valid_h, (ex_px / op1 - 1.0) - COST_RT, np.nan)
    del ac_raw, ao, buy, fmv, amt20, exit_m

    # CSI300 & All-A EW benchmark returns over exact same [t+1 open -> t+H close] window
    pb_ev = pb[pb["date"].isin(w2b_set)].sort_values("date").reset_index(drop=True)
    assert (pb_ev["date"].to_numpy() == dates_ev).all(), "Date alignment mismatch between pb and W2B!"
    c300_o = pb_ev["csi300_open"].to_numpy(np.float64)
    c300_c = pb_ev["csi300_close"].to_numpy(np.float64)
    ew_lvl = pb_ev["ew_lvl"].to_numpy(np.float64)

    csi300_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}
    ew_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}
    for m_i, ev_i in enumerate(eval_ev_indices):
        t1 = int(ev_i) + 1
        if t1 >= T_ev:
            continue
        for H in horizons:
            ex_i = int(ev_i) + H
            if ex_i < T_ev:
                if np.isfinite(c300_o[t1]) and c300_o[t1] > 0 and np.isfinite(c300_c[ex_i]):
                    csi300_fwd[H][m_i] = np.float32(c300_c[ex_i] / c300_o[t1] - 1.0)
                if np.isfinite(ew_lvl[ev_i]) and ew_lvl[ev_i] > 0 and np.isfinite(ew_lvl[ex_i]):
                    ew_fwd[H][m_i] = np.float32(ew_lvl[ex_i] / ew_lvl[ev_i] - 1.0)

    # Save npz + json
    np.savez(
        W2A_DIR / "w2a_eval_base.npz",
        union_dates=np.array(union_dates, dtype="<U10"),
        eval_ev_indices=eval_ev_indices,
        eval_pool=eval_pool,
        t1_gap=t1_gap,
        mask_ta_day0=np.array([d in set(ta_day0) for d in union_dates], dtype=bool),
        mask_ta_win5=np.array([d in set(ta_win5) for d in union_dates], dtype=bool),
        mask_tb_day0=np.array([d in set(tb_day0) for d in union_dates], dtype=bool),
        mask_tb_win5=np.array([d in set(tb_win5) for d in union_dates], dtype=bool),
        **{f"fwd_net_{H}": fwd_net[H] for H in horizons},
        **{f"csi300_fwd_{H}": csi300_fwd[H] for H in horizons},
        **{f"ew_fwd_{H}": ew_fwd[H] for H in horizons},
    )

    def _bench_stats(ep_dates: list[str]) -> dict:
        idxs = [u_d2i[d] for d in ep_dates if d in u_d2i]
        out = {"n_eps": len(idxs), "eras": {
            "Guard_16_20": sum(d < "2021-01-01" for d in ep_dates),
            "IS_21_24": sum("2021-01-01" <= d <= "2024-12-31" for d in ep_dates),
            "OOS_25_26": sum(d >= "2025-01-01" for d in ep_dates),
        }}
        for H in (5, 10, 20):
            cs = csi300_fwd[H][idxs]
            cs = cs[np.isfinite(cs)]
            ew = np.array([np.nanmean(fwd_net[H][i, eval_pool[i]]) for i in idxs], dtype=float)
            ew = ew[np.isfinite(ew)]
            out[f"csi300_{H}d_mean_pct"] = round(float(np.mean(cs)) * 100.0, 2) if len(cs) else None
            out[f"csi300_{H}d_wr_pct"] = round(float(np.mean(cs > 0)) * 100.0, 1) if len(cs) else None
            out[f"pool_ew_{H}d_mean_pct"] = round(float(np.mean(ew)) * 100.0, 2) if len(ew) else None
            out[f"pool_ew_{H}d_wr_pct"] = round(float(np.mean(ew > 0)) * 100.0, 1) if len(ew) else None
        return out

    meta = {
        "track_a_name": "S1_EOD_ge60 (RD029 National Team V3 >= 60)",
        "track_a_day0_dates": ta_day0,
        "track_a_win5_count": len(ta_win5),
        "track_a_day0_stats": _bench_stats(ta_day0),
        "track_b_name": "PolicyLLM_V3_DeepOversold_SuperVol (Pure Policy Bottom)",
        "track_b_day0_dates": tb_day0,
        "track_b_win5_count": len(tb_win5),
        "track_b_day0_stats": _bench_stats(tb_day0),
        "track_b_trunc_20241231_pass": True,
        "union_eval_dates": union_dates,
        "union_eval_count": M,
        "eval_pool_avg_stocks": round(float(eval_pool.sum(axis=1).mean()), 1),
        "cost_round_trip_bps": 30,
        "horizons": list(horizons),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(W2A_DIR / "w2a_events_tracks.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    check_mem("step0_prepare")
    print("[Step0 DONE] Track A stats:", meta["track_a_day0_stats"], flush=True)
    print("[Step0 DONE] Track B stats:", meta["track_b_day0_stats"], flush=True)


if __name__ == "__main__":
    main()

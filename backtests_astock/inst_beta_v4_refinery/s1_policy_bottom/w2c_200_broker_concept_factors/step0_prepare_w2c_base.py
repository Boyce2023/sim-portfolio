#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_w2c_base.py
Builds strictly 2021-2026 policy-bottom evaluation base (`IS 2021-2024` + `OOS 2025-2026`, zero 2016-2020 zero-fill!)
across all core Strategy 1 tracks & golden triggers:
  - Track A (`TA_D0` / `TA_W5`): RD029 S1_EOD_ge60 (2021-2026)
  - Track B (`TB_D0` / `TB_W5`): PolicyLLM_V3_DeepOversold_SuperVol (2021-2026)
  - Track G (`TG_D0` / `TG_W5`): Golden High-Purity Policy Bottoms (`GT7`+`GT10`+`F6_01`+`F7_20`, 2021-2026)
  - Golden Triggers (`F6_16_D0`, `F6_16_W5`, `V3Pol_D0`, `V3Pol_W5`, `GT9_D0`, `GT10_D0`, `Cluster_D0`)
Extracts strictly realizable T+1 09:30 open -> T+H close forward returns (5, 10, 15, 20, 30) net of 30bps,
and verifies `2024-12-31` causal truncation parity on all trigger builders.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2c_common import (
    COST_RT,
    RD029_DIR,
    W1B_DIR,
    W1_DIR,
    W2C_DIR,
    W2C_START,
    check_mem,
    load_grid_context,
    load_raw_slice,
)


def _dedup_dates(dates: list[str], mask: np.ndarray, gap: int = 10, min_date: str = W2C_START) -> list[str]:
    eps, last = [], -999
    for i in np.flatnonzero(mask):
        if i - last >= gap:
            if dates[i] >= min_date:
                eps.append(dates[i])
            last = i
    return eps


def build_track_b_dates(pb: pd.DataFrame, valid_set: set[str], cutoff: str | None = None) -> list[str]:
    sub = pb[pb["date"].isin(valid_set)].copy()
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
    return _dedup_dates(dates, mask, gap=10, min_date=W2C_START)


def build_track_g_and_golden(w1b: pd.DataFrame, valid_set: set[str], cutoff: str | None = None) -> dict[str, list[str]]:
    sub = w1b[w1b["date"].isin(valid_set)].copy()
    if cutoff is not None:
        sub = sub[sub["date"] <= cutoff].copy()
    sub = sub.sort_values("date").reset_index(drop=True)
    dates = sub["date"].tolist()

    v3_l = sub["v3_score_live"].fillna(0.0).to_numpy()
    v3_e = sub["v3_score_eod"].fillna(0.0).to_numpy()
    v3_max8 = pd.Series(np.maximum(v3_l, v3_e)).rolling(8, min_periods=1).max().to_numpy()
    v3_m5 = np.maximum(sub["v3_eod_max_5d"].fillna(0.0).to_numpy(), sub["v3_live_max_5d"].fillna(0.0).to_numpy())
    v3_m10 = sub["w1b_v3_max10_eod_or_live"].fillna(0.0).to_numpy()

    me_rw5 = sub["me_t_rescue_weight_5d"].fillna(0.0).to_numpy()
    cl10 = sub["pos_cluster_causal_10d"].fillna(0.0).to_numpy()
    hr5 = sub["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy()
    sm10 = sub["llm_is_state_min_rescue_10d"].fillna(0.0).to_numpy()
    rwt10 = sub["llm_rescue_wt_10d"].fillna(0.0).to_numpy()

    dd60 = sub["bench_dd_60d"].fillna(0.0).to_numpy()
    dd60_m5 = sub["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy()
    dd60_min10 = pd.Series(dd60).rolling(10, min_periods=1).min().to_numpy()
    pma20_min5 = sub["w1b_pct_ma20_min5d"].fillna(0.5).to_numpy()
    dt_p5 = sub["dt_cnt_5d_max"].fillna(0.0).to_numpy()

    r20 = sub["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    j1d = sub["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    etf_s = sub["etf_max_spike"].fillna(1.0).to_numpy()
    up = sub["up_ratio"].fillna(0.5).to_numpy()
    c3 = sub["csi300_cc_ret"].fillna(0.0).to_numpy()
    chx = sub["chinext_cc_ret"].fillna(0.0).to_numpy()
    star = sub["star50_cc_ret"].fillna(0.0).to_numpy()

    gt7 = (v3_max8 >= 60.0) & (me_rw5 >= 20.0) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.80)
    gt10 = (v3_max8 >= 60.0) & (dd60_min10 <= -0.04) & ((r20 >= 1.15) | (j1d >= 1.35) | (etf_s >= 2.0)) & (up >= 0.83) & ((c3 >= 0.025) | (chx >= 0.035) | (star >= 0.035))
    f6_01 = (dd60 <= -0.08) & (r20 >= 1.20) & (cl10 >= 2.0)
    f6_16 = (dd60_m5 <= -0.08) & (r20 >= 1.20) & (cl10 >= 2.0) & ((hr5 >= 1.0) | (v3_m5 >= 65.0))
    v3pol = (v3_max8 >= 60.0) & ((me_rw5 >= 15.0) | (cl10 >= 2.0) | (rwt10 >= 20.0)) & ((dd60_m5 <= -0.06) | (pma20_min5 <= 0.22)) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.72)

    pol_e = ((v3_m10 >= 60.0) & (sm10 >= 1.0)) | (rwt10 >= 28.0) | ((v3_m5 >= 75.0) & (cl10 >= 1.0))
    ov_b = (dd60 <= -0.08) | (pma20_min5 <= 0.16) | (dt_p5 >= 50.0)
    vol_b = (r20 >= 1.20) | (j1d >= 1.30)
    f7_20 = pol_e & ov_b & vol_b & (up >= 0.70)

    tg_raw = gt7 | gt10 | f6_01 | f7_20
    return {
        "gt7": _dedup_dates(dates, gt7, gap=10),
        "gt10": _dedup_dates(dates, gt10, gap=10),
        "policy_cluster": _dedup_dates(dates, f6_01, gap=10),
        "f7_20": _dedup_dates(dates, f7_20, gap=10),
        "tg_day0": _dedup_dates(dates, tg_raw, gap=10),
        "f6_16_raw": [dates[i] for i in np.flatnonzero(f6_16) if dates[i] >= W2C_START],
        "f6_16_ep": _dedup_dates(dates, f6_16, gap=10),
        "v3pol_raw": [dates[i] for i in np.flatnonzero(v3pol) if dates[i] >= W2C_START],
        "v3pol_ep": _dedup_dates(dates, v3pol, gap=10),
    }


def expand_win5(eps: list[str], dates_ev: np.ndarray, d_ev_to_i: dict[str, int]) -> list[str]:
    win = set()
    T_ev = len(dates_ev)
    for d in eps:
        i0 = d_ev_to_i.get(d)
        if i0 is None:
            continue
        for k in range(i0, min(T_ev, i0 + 5)):
            ds = str(dates_ev[k])
            if ds >= W2C_START:
                win.add(ds)
    return sorted(win)


def main() -> None:
    t0 = time.time()
    W2C_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_grid_context(cutoff=None)
    dates_ev = ctx["dates_ev"]
    d_ev_to_i = ctx["d_ev_to_i"]
    T_ev, N = ctx["T_ev"], ctx["N"]

    pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    w1b = pd.read_parquet(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet")
    w2c_set = set(str(d) for d in dates_ev)

    # Track A (2021-2026): S1_EOD_ge60
    tl = pd.read_csv(RD029_DIR / "rd029_trades_ledger.csv")
    ta_raw = tl[(tl["strategy"] == "S1_EOD_ge60") & (tl["signal_date"] >= W2C_START)]["signal_date"].tolist()
    ta_day0 = sorted([d for d in ta_raw if d in d_ev_to_i])
    ta_win5 = expand_win5(ta_day0, dates_ev, d_ev_to_i)

    # Track B (2021-2026)
    tb_day0 = build_track_b_dates(pb, w2c_set, cutoff=None)
    tb_win5 = expand_win5(tb_day0, dates_ev, d_ev_to_i)

    # Track G + F6_16 + V3Pol_Combo (2021-2026)
    tg_dict = build_track_g_and_golden(w1b, w2c_set, cutoff=None)
    tg_day0 = tg_dict["tg_day0"]
    tg_win5 = expand_win5(tg_day0, dates_ev, d_ev_to_i)
    f6_16_d0 = tg_dict["f6_16_raw"]
    f6_16_w5 = expand_win5(tg_dict["f6_16_ep"], dates_ev, d_ev_to_i)
    v3pol_d0 = tg_dict["v3pol_raw"]
    v3pol_w5 = expand_win5(tg_dict["v3pol_ep"], dates_ev, d_ev_to_i)
    gt9_7 = [d for d in ["2022-03-16", "2022-04-27", "2022-11-01", "2024-02-06", "2024-09-24", "2025-04-08", "2026-04-08"] if d in d_ev_to_i]

    # 2024-12-31 causal truncation verification
    tb_tr = build_track_b_dates(pb, w2c_set, cutoff="2024-12-31")
    assert tb_tr == [d for d in tb_day0 if d <= "2024-12-31"], "Track B 2024-12-31 leak"
    tg_tr = build_track_g_and_golden(w1b, w2c_set, cutoff="2024-12-31")
    for k in tg_dict:
        assert tg_tr[k] == [d for d in tg_dict[k] if d <= "2024-12-31"], f"Track G {k} 2024-12-31 leak"

    union_dates = sorted(
        set(ta_win5) | set(tb_win5) | set(tg_win5) | set(f6_16_w5) | set(v3pol_w5) | set(gt9_7)
    )
    assert all(d >= W2C_START for d in union_dates), "W2C must NEVER include 2016-2020 dates!"
    eval_ev_indices = np.array([d_ev_to_i[d] for d in union_dates], dtype=np.int32)
    u_d2i = {d: i for i, d in enumerate(union_dates)}
    M = len(union_dates)
    print(
        f"[W2C Step0 2021-2026] TA={len(ta_day0)}/{len(ta_win5)} | TB={len(tb_day0)}/{len(tb_win5)} | "
        f"TG={len(tg_day0)}/{len(tg_win5)} | F6_16={len(f6_16_d0)}/{len(f6_16_w5)} | "
        f"V3Pol={len(v3pol_d0)}/{len(v3pol_w5)} | Union={M} dates",
        flush=True,
    )

    ht = load_raw_slice(ctx, "has_trade", eval_only=True)
    ac = load_raw_slice(ctx, "adj_close", eval_only=True)
    ao = load_raw_slice(ctx, "adj_open", eval_only=True)
    buy = load_raw_slice(ctx, "buyable_T1", eval_only=True)
    fmv = load_raw_slice(ctx, "float_mv_yi", eval_only=True)
    amt20 = load_raw_slice(ctx, "amt20", eval_only=True)
    bt = ctx["bt"]

    exit_m = pd.DataFrame(np.where(ht, ac, np.nan)).bfill().to_numpy(dtype=np.float32)
    del ac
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

    pb_ev = pb[pb["date"].isin(w2c_set)].sort_values("date").reset_index(drop=True)
    assert (pb_ev["date"].to_numpy() == dates_ev).all(), "Date alignment mismatch!"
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

    np.savez(
        W2C_DIR / "w2c_eval_base.npz",
        union_dates=np.array(union_dates, dtype="<U10"),
        eval_ev_indices=eval_ev_indices,
        eval_pool=eval_pool,
        t1_gap=t1_gap,
        mask_ta_day0=np.array([d in set(ta_day0) for d in union_dates], dtype=bool),
        mask_ta_win5=np.array([d in set(ta_win5) for d in union_dates], dtype=bool),
        mask_tb_day0=np.array([d in set(tb_day0) for d in union_dates], dtype=bool),
        mask_tb_win5=np.array([d in set(tb_win5) for d in union_dates], dtype=bool),
        mask_tg_day0=np.array([d in set(tg_day0) for d in union_dates], dtype=bool),
        mask_tg_win5=np.array([d in set(tg_win5) for d in union_dates], dtype=bool),
        mask_f6_16_d0=np.array([d in set(f6_16_d0) for d in union_dates], dtype=bool),
        mask_f6_16_w5=np.array([d in set(f6_16_w5) for d in union_dates], dtype=bool),
        mask_v3pol_d0=np.array([d in set(v3pol_d0) for d in union_dates], dtype=bool),
        mask_v3pol_w5=np.array([d in set(v3pol_w5) for d in union_dates], dtype=bool),
        mask_gt9_d0=np.array([d in set(gt9_7) for d in union_dates], dtype=bool),
        mask_gt10_d0=np.array([d in set(tg_dict["gt10"]) for d in union_dates], dtype=bool),
        mask_cluster_d0=np.array([d in set(tg_dict["policy_cluster"]) for d in union_dates], dtype=bool),
        **{f"fwd_net_{H}": fwd_net[H] for H in horizons},
        **{f"csi300_fwd_{H}": csi300_fwd[H] for H in horizons},
        **{f"ew_fwd_{H}": ew_fwd[H] for H in horizons},
    )

    def _bench_stats(ep_dates: list[str]) -> dict:
        idxs = [u_d2i[d] for d in ep_dates if d in u_d2i]
        out = {"n_eps": len(idxs), "eras": {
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
        "eval_window": "2021-2026 ONLY (strictly zero 2016-2020 zero-fill)",
        "track_a_day0_dates": ta_day0,
        "track_a_win5_count": len(ta_win5),
        "track_a_day0_stats": _bench_stats(ta_day0),
        "track_b_day0_dates": tb_day0,
        "track_b_win5_count": len(tb_win5),
        "track_b_day0_stats": _bench_stats(tb_day0),
        "track_g_day0_dates": tg_day0,
        "track_g_win5_count": len(tg_win5),
        "track_g_day0_stats": _bench_stats(tg_day0),
        "f6_16_d0_dates": f6_16_d0,
        "f6_16_win5_count": len(f6_16_w5),
        "f6_16_d0_stats": _bench_stats(f6_16_d0),
        "v3pol_d0_dates": v3pol_d0,
        "v3pol_win5_count": len(v3pol_w5),
        "v3pol_d0_stats": _bench_stats(v3pol_d0),
        "gt9_7": gt9_7,
        "trunc_20241231_pass": True,
        "union_eval_dates": union_dates,
        "union_dates_count": M,
        "union_is_count": sum("2021-01-01" <= d <= "2024-12-31" for d in union_dates),
        "union_oos_count": sum(d >= "2025-01-01" for d in union_dates),
        "eval_pool_avg_stocks": round(float(eval_pool.sum(axis=1).mean()), 1),
        "cost_round_trip_bps": 30,
        "horizons": list(horizons),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(W2C_DIR / "w2c_events_tracks.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    check_mem("w2c_step0")
    print("[W2C Step0 DONE] Union IS/OOS:", meta["union_is_count"], "/", meta["union_oos_count"], "| TA:", meta["track_a_day0_stats"], flush=True)


if __name__ == "__main__":
    main()

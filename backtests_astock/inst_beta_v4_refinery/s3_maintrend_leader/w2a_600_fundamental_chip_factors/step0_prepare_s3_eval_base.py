#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_s3_eval_base.py
Constructs the strictly PIT weekly cross-sectional evaluation base for Strategy 3 (`S3_MainTrendLeader`)
across 2016-01-04 .. 2026-11-26 (`REBAL_STEP = 5`):
  - Hard liquidity gate: amt20 >= 2.0e8 (2.0 亿), non-ST, days_listed >= 60, close_raw >= 1.2,
    BSE (`bt == 2`) included from 2021-11-15 onward, `buyable_T1` at T+1 open.
  - Division QFQ strictly (`adj_close = close_raw / qfq_factor`, `adj_open = open_raw / qfq_factor`).
  - Exact realizable `[T+1 adj_open -> T+H adj_close]` net returns (`H in 20, 40, 60, 90`) minus 30 bps,
    plus `fwd_max_40_90` (for >=40% main-trend capture rate) and `s3_trend_pool` breakout mask.
  - Strictly causal `2024-12-31` truncation check for `trad_e` and `s3_trend_pool`.
Outputs `s3_w2a_eval_base.npz` and `s3_w2a_eval_summary.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2a_common import (
    COST_RT,
    ERA_DEFS,
    REBAL_STEP,
    S1_W1_DIR,
    W2A_DIR,
    W2B_RAW,
    check_mem,
    compute_trad_and_flags,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
)


def _compute_s3_trend_pool(ctx: dict, trad_e: np.ndarray, ac_ff: np.ndarray) -> np.ndarray:
    i16, T_ev = ctx["i16"], ctx["T_ev"]
    ac_e = ac_ff[i16:]
    ma20 = rolling_mean(ac_ff, 20, min_p=15)[i16:]
    ma60 = rolling_mean(ac_ff, 60, min_p=40)[i16:]
    ma120 = rolling_mean(ac_ff, 120, min_p=80)[i16:]
    hi60 = rolling_max(ac_ff, 60, min_p=20)[i16:]
    # Breakout / primary-uptrend pool aligned with S3 Stage 1 & Wave 8/12
    pool = (
        trad_e
        & np.isfinite(ac_e) & np.isfinite(ma20) & np.isfinite(ma60)
        & (ac_e > ma60) & (ma20 >= 0.98 * ma60)
        & ((ac_e >= 0.92 * hi60) | (np.isfinite(ma120) & (ma60 > ma120)))
    )
    del ac_e, ma20, ma60, ma120, hi60
    return pool


def main() -> None:
    t0 = time.time()
    W2A_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_grid_context(cutoff=None)
    dates_ev, dates_all = ctx["dates_ev"], ctx["dates_all"]
    i16, T_ev, N = ctx["i16"], ctx["T_ev"], ctx["N"]

    eval_ev_indices = np.arange(0, T_ev, REBAL_STEP, dtype=np.int32)
    union_dates = dates_ev[eval_ev_indices]
    M = len(eval_ev_indices)

    fl = compute_trad_and_flags(ctx, need_zt=False)
    trad_e = fl["trad_e"]
    ht_e = fl["ht_e"]
    ac_ff = fl["ac_ff"]
    ac_ff_ev = ac_ff[i16:]
    del fl

    # Verify exact division-QFQ parity vs W2B_RAW/adj_close.npy
    ac_raw_ref = load_raw_slice(ctx, "adj_close", eval_only=True)
    m_ref = ht_e & np.isfinite(ac_ff_ev) & np.isfinite(ac_raw_ref)
    qfq_max_diff = float(np.max(np.abs(ac_ff_ev[m_ref] - ac_raw_ref[m_ref]))) if m_ref.any() else 0.0
    assert qfq_max_diff < 1e-4, f"Division QFQ drift {qfq_max_diff}"
    del ac_raw_ref, m_ref

    s3_trend_daily = _compute_s3_trend_pool(ctx, trad_e, ac_ff)

    # Physical 2024-12-31 truncation parity check on causal trad_e and s3_trend_daily
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    fl_tr = compute_trad_and_flags(ctx_tr, need_zt=False)
    trend_tr = _compute_s3_trend_pool(ctx_tr, fl_tr["trad_e"], fl_tr["ac_ff"])
    T_tr, ck_tr = ctx_tr["T_ev"], ctx_tr["col_keep"]
    assert np.array_equal(trad_e[:T_tr, ck_tr], fl_tr["trad_e"]), "trad_e 2024-12-31 leak!"
    assert np.array_equal(s3_trend_daily[:T_tr, ck_tr], trend_tr), "s3_trend_pool 2024-12-31 leak!"
    del ctx_tr, fl_tr, trend_tr
    check_mem("Step0_after_trunc_check")

    # Exit price matrix with delisted tail guard
    exit_m = pd.DataFrame(np.where(ht_e, ac_ff_ev, np.nan)).bfill().to_numpy(dtype=np.float32)
    for j in range(N):
        nz = np.flatnonzero(ht_e[:, j])
        if len(nz) == 0:
            exit_m[:, j] = np.nan
        elif nz[-1] < T_ev - 1:
            exit_m[nz[-1] + 1 :, j] = np.nan

    # Division-QFQ adj_open = open_raw / qfq_factor
    op_raw_e = load_raw_slice(ctx, "open_raw", eval_only=True).astype(np.float64)
    qf_e = load_raw_slice(ctx, "qfq_factor", eval_only=True).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ao_e = np.where(ht_e & np.isfinite(qf_e) & (qf_e > 0), op_raw_e / qf_e, np.nan).astype(np.float32)
    del op_raw_e, qf_e, ht_e

    buy_e = load_raw_slice(ctx, "buyable_T1", eval_only=True)
    horizons = (20, 40, 60, 90)
    eval_pool = np.zeros((M, N), dtype=bool)
    s3_trend_pool = s3_trend_daily[eval_ev_indices].copy()
    fwd_net = {H: np.full((M, N), np.nan, dtype=np.float32) for H in horizons}
    fwd_max_20_90 = np.full((M, N), np.nan, dtype=np.float32)
    del s3_trend_daily

    for m_i, ev_i in enumerate(eval_ev_indices):
        t1 = int(ev_i) + 1
        if t1 >= T_ev:
            continue
        op1 = ao_e[t1]
        m_ok = trad_e[ev_i] & buy_e[ev_i] & np.isfinite(op1) & (op1 > 0)
        eval_pool[m_i] = m_ok
        s3_trend_pool[m_i] = s3_trend_pool[m_i] & m_ok
        for H in horizons:
            ex_i = int(ev_i) + H
            if ex_i < T_ev:
                ex_px = exit_m[ex_i]
                vh = m_ok & np.isfinite(ex_px) & (ex_px > 0)
                fwd_net[H][m_i] = np.where(vh, (ex_px / op1 - 1.0) - COST_RT, np.nan)
        # Peak closing gain across [T+20 .. min(T+90, T_ev-1)] from T+1 adj_open (only if full 60d+ window exists)
        if int(ev_i) + 60 < T_ev:
            hi_win = min(T_ev, int(ev_i) + 91)
            mx_px = np.nanmax(ac_ff_ev[int(ev_i) + 20 : hi_win], axis=0)
            vhm = m_ok & np.isfinite(mx_px) & (mx_px > 0)
            fwd_max_20_90[m_i] = np.where(vhm, (mx_px / op1 - 1.0) - COST_RT, np.nan)

    del ao_e, ac_ff_ev, ac_ff, buy_e, trad_e, exit_m

    pb = pd.read_parquet(S1_W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    pb_ev = pd.DataFrame({"date": dates_ev}).merge(pb, on="date", how="left")
    c300_o = pb_ev["csi300_open"].to_numpy(np.float64)
    c300_c = pb_ev["csi300_close"].to_numpy(np.float64)
    ew_lvl = pb_ev["ew_lvl"].to_numpy(np.float64)

    csi300_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}
    ew_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}
    pool_ew_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}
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
                rf = fwd_net[H][m_i, eval_pool[m_i]]
                fin = np.isfinite(rf)
                if fin.any():
                    pool_ew_fwd[H][m_i] = np.float32(np.mean(rf[fin]))

    era_masks = {ename: (union_dates >= d0) & (union_dates <= d1) for ename, d0, d1 in ERA_DEFS}
    np.savez(
        W2A_DIR / "s3_w2a_eval_base.npz",
        union_dates=union_dates,
        eval_ev_indices=eval_ev_indices,
        eval_pool=eval_pool,
        s3_trend_pool=s3_trend_pool,
        fwd_max_20_90=fwd_max_20_90,
        mask_all=np.ones(M, dtype=bool),
        mask_is_16_23=union_dates <= "2023-12-31",
        mask_oos_24_26=union_dates >= "2024-01-01",
        mask_oos_25_26=union_dates >= "2025-01-01",
        **{f"mask_{k}": v for k, v in era_masks.items()},
        **{f"fwd_net_{H}": fwd_net[H] for H in horizons},
        **{f"csi300_fwd_{H}": csi300_fwd[H] for H in horizons},
        **{f"ew_fwd_{H}": ew_fwd[H] for H in horizons},
        **{f"pool_ew_fwd_{H}": pool_ew_fwd[H] for H in horizons},
    )

    hit40_base = float(np.nanmean(fwd_max_20_90[s3_trend_pool] >= 0.40) * 100.0) if s3_trend_pool.any() else 0.0
    hit40_all = float(np.nanmean(fwd_max_20_90[eval_pool] >= 0.40) * 100.0) if eval_pool.any() else 0.0
    summary = {
        "rebalance_step_days": REBAL_STEP,
        "total_eval_dates": M,
        "date_range": [str(union_dates[0]), str(union_dates[-1])],
        "qfq_div_max_diff": round(qfq_max_diff, 8),
        "trunc_20241231_step0_pass": True,
        "amt20_gate_yi": 2.0,
        "avg_liq_pool_stocks": round(float(eval_pool.sum(axis=1).mean()), 1),
        "avg_s3_trend_pool_stocks": round(float(s3_trend_pool.sum(axis=1).mean()), 1),
        "base_hit40_liq_pool_pct": round(hit40_all, 2),
        "base_hit40_s3_trend_pool_pct": round(hit40_base, 2),
        "era_date_counts": {k: int(v.sum()) for k, v in era_masks.items()},
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": check_mem("Step0_complete"),
    }
    (W2A_DIR / "s3_w2a_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Step0 DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_s2_eval_base.py
Constructs the strictly PIT 5-day/weekly cross-sectional evaluation base for Strategy 2
(S2_SubBetaRotation) across 2016-01-04 .. 2026-11-26:
  - Hard liquidity gate: amt20 >= 2.0e8 (2.0亿, auction.db real trading gate)
  - Excludes ST / suspended / T+1 one-word limit-up (`buyable_T1`) / BSE (`bt==2`) /
    listed < 60d / close < 1.2 / strict PIT unprofitable `-U` (`pit_unprofitable_star.npy`)
  - Exact realizable [T+1 09:30 open -> T+H close] net returns (H in 10, 15, 20, 30) minus 30bps
  - Strictly causal 10-year `Unipolar` vs `FastRot` market regime classification (verified 0.0 diff under 2024-12-31 truncation!)
  - Outputs `s2_w2a_eval_base.npz` and `s2_w2a_regime_summary.json`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2a_common import (
    COST_RT,
    REBAL_STEP,
    S1_W1_DIR,
    W2A_DIR,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    load_grid_context,
    load_pit_unprofitable_star,
    load_raw_slice,
)


def compute_causal_rotation_regime(
    ctx: dict,
    sw2_e: np.ndarray,
    unk2: int,
    n_sw2: int,
    trad_e: np.ndarray,
    r20_e: np.ndarray,
    amt20_e: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal 10-year SW2 persistence & dominance regime detector (`<= T`).
    Returns (is_unipolar, jacc5_sm, top3_spr_sm, sw2_hhi_sm).
    """
    T_ev = ctx["T_ev"]
    sw2_amt_sh = np.zeros((T_ev, n_sw2), dtype=np.float64)
    sw2_r20 = np.full((T_ev, n_sw2), np.nan, dtype=np.float64)

    for t in range(T_ev):
        ok = trad_e[t] & np.isfinite(r20_e[t]) & (sw2_e[t] != unk2) & (sw2_e[t] >= 0) & np.isfinite(amt20_e[t]) & (amt20_e[t] >= 1e8)
        if not ok.any():
            continue
        g = sw2_e[t, ok].astype(np.int32)
        cnt = np.bincount(g, minlength=n_sw2)
        s_a = np.bincount(g, weights=amt20_e[t, ok].astype(np.float64), minlength=n_sw2)
        s_r = np.bincount(g, weights=r20_e[t, ok].astype(np.float64), minlength=n_sw2)
        tot = s_a.sum()
        if tot > 0:
            sw2_amt_sh[t] = s_a / tot
        v = cnt >= 4
        sw2_r20[t, v] = s_r[v] / cnt[v]

    hhi = np.sum(sw2_amt_sh ** 2, axis=1)
    top3_spr = np.full(T_ev, np.nan, dtype=np.float64)
    top5_sets = []
    for t in range(T_ev):
        row = sw2_r20[t]
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) < 15:
            top5_sets.append(set())
            continue
        ord_f = fin[np.argsort(-row[fin])]
        top5_sets.append(set(ord_f[:5].tolist()))
        top3_spr[t] = float(np.mean(row[ord_f[:3]]) - np.median(row[fin]))

    jacc5 = np.full(T_ev, np.nan, dtype=np.float64)
    for t in range(5, T_ev):
        a, b = top5_sets[t], top5_sets[t - 5]
        if a and b:
            jacc5[t] = len(a & b) / float(len(a | b))

    jacc_sm = pd.Series(jacc5).rolling(5, min_periods=1).mean().fillna(0.0).to_numpy(np.float32)
    spr_sm = pd.Series(top3_spr).rolling(5, min_periods=1).mean().fillna(0.0).to_numpy(np.float32)
    hhi_sm = pd.Series(hhi).rolling(5, min_periods=1).mean().fillna(0.0).to_numpy(np.float32)

    is_unipolar = (jacc_sm >= 0.30) | ((spr_sm >= 0.215) & (jacc_sm >= 0.23)) | ((hhi_sm >= 0.027) & (spr_sm >= 0.17))
    return is_unipolar, jacc_sm, spr_sm, hhi_sm


def main() -> None:
    t0 = time.time()
    W2A_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_grid_context(cutoff=None)
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]

    eval_ev_indices = np.arange(0, T_ev, REBAL_STEP, dtype=np.int32)
    union_dates = dates_ev[eval_ev_indices]
    M = len(eval_ev_indices)

    fl = compute_trad_and_flags(ctx, need_zt=False)
    trad_e = fl["trad_e"]
    ht_e = fl["ht_e"]
    ac_ff_ev = fl["ac_ff"][ctx["i16"]:]
    del fl

    pit_u = load_pit_unprofitable_star(ctx)
    sw1_e, sw2_e, _, vocab = build_sw123_pit(ctx)
    r20_e = load_raw_slice(ctx, "ret_20d", eval_only=True)
    amt20_e = load_raw_slice(ctx, "amt20", eval_only=True)

    is_uni_full, jacc_sm, spr_sm, hhi_sm = compute_causal_rotation_regime(
        ctx, sw2_e, vocab["unk2"], len(vocab["sw2"]), trad_e, r20_e, amt20_e
    )
    mask_unipolar = is_uni_full[eval_ev_indices]
    mask_fastrot = ~mask_unipolar

    # Truncation parity check for regime classifier on 2024-12-31
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    fl_tr = compute_trad_and_flags(ctx_tr, need_zt=False)
    _, sw2_tr, _, v_tr = build_sw123_pit(ctx_tr)
    r20_tr = load_raw_slice(ctx_tr, "ret_20d", eval_only=True)
    amt20_tr = load_raw_slice(ctx_tr, "amt20", eval_only=True)
    uni_tr, jacc_tr, spr_tr, hhi_tr = compute_causal_rotation_regime(
        ctx_tr, sw2_tr, v_tr["unk2"], len(v_tr["sw2"]), fl_tr["trad_e"], r20_tr, amt20_tr
    )
    T_tr = ctx_tr["T_ev"]
    assert np.array_equal(is_uni_full[:T_tr], uni_tr), "Regime mask 2024-12-31 leak!"
    assert float(np.max(np.abs(jacc_sm[:T_tr] - jacc_tr))) == 0.0
    assert float(np.max(np.abs(spr_sm[:T_tr] - spr_tr))) == 0.0
    assert float(np.max(np.abs(hhi_sm[:T_tr] - hhi_tr))) == 0.0
    del ctx_tr, fl_tr, sw2_tr, r20_tr, amt20_tr, uni_tr, jacc_tr, spr_tr, hhi_tr
    del sw1_e, sw2_e, r20_e

    # Compute exit price matrix with delisted tail guard
    exit_m = pd.DataFrame(np.where(ht_e, ac_ff_ev, np.nan)).bfill().to_numpy(dtype=np.float32)
    for j in range(N):
        nz = np.flatnonzero(ht_e[:, j])
        if len(nz) == 0:
            exit_m[:, j] = np.nan
        elif nz[-1] < T_ev - 1:
            exit_m[nz[-1] + 1:, j] = np.nan
    del ht_e

    ao_e = load_raw_slice(ctx, "adj_open", eval_only=True)
    buy_e = load_raw_slice(ctx, "buyable_T1", eval_only=True)
    bt = ctx["bt"]

    horizons = (10, 15, 20, 30)
    eval_pool = np.zeros((M, N), dtype=bool)
    fwd_net = {H: np.full((M, N), np.nan, dtype=np.float32) for H in horizons}
    t1_gap = np.full((M, N), np.nan, dtype=np.float32)

    for m_i, ev_i in enumerate(eval_ev_indices):
        t1 = int(ev_i) + 1
        if t1 >= T_ev:
            continue
        op1 = ao_e[t1]
        c0_px = ac_ff_ev[ev_i]
        m_ok = (
            trad_e[ev_i]
            & buy_e[ev_i]
            & (bt != 2)
            & (pit_u[ev_i] == 0)
            & np.isfinite(amt20_e[ev_i]) & (amt20_e[ev_i] >= 2.0e8)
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
    del ao_e, ac_ff_ev, buy_e, amt20_e, pit_u, trad_e, exit_m

    # CSI300 & All-A EW benchmarks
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
                row_f = fwd_net[H][m_i, eval_pool[m_i]]
                fin = np.isfinite(row_f)
                if fin.any():
                    pool_ew_fwd[H][m_i] = np.float32(np.mean(row_f[fin]))

    np.savez(
        W2A_DIR / "s2_w2a_eval_base.npz",
        union_dates=union_dates,
        eval_ev_indices=eval_ev_indices,
        eval_pool=eval_pool,
        t1_gap=t1_gap,
        mask_all=np.ones(M, dtype=bool),
        mask_unipolar=mask_unipolar,
        mask_fastrot=mask_fastrot,
        is_unipolar_daily=is_uni_full,
        sw2_jacc5_daily=jacc_sm,
        sw2_top3_spr_daily=spr_sm,
        sw2_hhi_daily=hhi_sm,
        **{f"fwd_net_{H}": fwd_net[H] for H in horizons},
        **{f"csi300_fwd_{H}": csi300_fwd[H] for H in horizons},
        **{f"ew_fwd_{H}": ew_fwd[H] for H in horizons},
        **{f"pool_ew_fwd_{H}": pool_ew_fwd[H] for H in horizons},
    )

    eras = {
        "All": np.ones(M, dtype=bool),
        "Guard": union_dates <= "2020-12-31",
        "IS": (union_dates >= "2021-01-01") & (union_dates <= "2024-12-31"),
        "OOS": union_dates >= "2025-01-01",
    }
    reg_summary = {
        "rebalance_step_days": REBAL_STEP,
        "total_eval_dates": M,
        "amt20_gate_yi": 2.0,
        "pool_avg_stocks_all": round(float(eval_pool.sum(axis=1).mean()), 1),
        "pool_avg_stocks_guard": round(float(eval_pool[eras["Guard"]].sum(axis=1).mean()), 1),
        "pool_avg_stocks_is": round(float(eval_pool[eras["IS"]].sum(axis=1).mean()), 1),
        "pool_avg_stocks_oos": round(float(eval_pool[eras["OOS"]].sum(axis=1).mean()), 1),
        "regime_trunc_20241231_pass": True,
        "era_regime_counts": {},
        "benchmarks": {},
    }
    for e_nm, em in eras.items():
        reg_summary["era_regime_counts"][e_nm] = {
            "total": int(em.sum()),
            "Unipolar": int((em & mask_unipolar).sum()),
            "FastRot": int((em & mask_fastrot).sum()),
        }
    for r_nm, rm in [("All", np.ones(M, bool)), ("Unipolar", mask_unipolar), ("FastRot", mask_fastrot)]:
        b = {}
        for H in horizons:
            cs = csi300_fwd[H][rm]; cs = cs[np.isfinite(cs)]
            pe = pool_ew_fwd[H][rm]; pe = pe[np.isfinite(pe)]
            b[f"csi300_{H}d_mean_pct"] = round(float(np.mean(cs)) * 100.0, 2) if len(cs) else None
            b[f"csi300_{H}d_wr_pct"] = round(float(np.mean(cs > 0)) * 100.0, 1) if len(cs) else None
            b[f"pool_ew_{H}d_mean_pct"] = round(float(np.mean(pe)) * 100.0, 2) if len(pe) else None
            b[f"pool_ew_{H}d_wr_pct"] = round(float(np.mean(pe > 0)) * 100.0, 1) if len(pe) else None
        reg_summary["benchmarks"][r_nm] = b
    reg_summary["elapsed_sec"] = round(time.time() - t0, 1)

    with open(W2A_DIR / "s2_w2a_regime_summary.json", "w", encoding="utf-8") as f:
        json.dump(reg_summary, f, ensure_ascii=False, indent=2)

    check_mem("step0_s2_base")
    print("[Step0 DONE]", json.dumps(reg_summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

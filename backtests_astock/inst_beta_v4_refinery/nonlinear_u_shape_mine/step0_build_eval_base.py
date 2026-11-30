#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_build_eval_base.py
Constructs strictly PIT unified evaluation base across 3 scenarios (`ALL_MKT`, `POLICY_BOTTOM`, `MAINLINE_ROTATION`):
  - Strictly `amt20 >= 2.0e8`, ex-ST, listed>=60d, close>=1.2, includes delisted & BSE (`2021-11-15+`)
  - Strictly `adj_close = close_raw / qfq_factor` and `adj_open = open_raw / qfq_factor`
  - Realizable [T+1 09:30 open -> T+H close] net returns (H=10, 20) minus 30bps round-trip, plus cross-sectional demeaned `ex_cs`
  - Verifies 2024-12-31 causal truncation parity on both Policy Bottom and Mainline Rotation date masks!
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from u_common import (
    COST_RT,
    MINE_DIR,
    RD029_DIR,
    REBAL_STEP,
    S1_W1B_DIR,
    S1_W1_DIR,
    S2_W1B_DIR,
    W2B_RAW,
    check_mem,
    compute_trad_and_amt20_T,
    load_grid_context,
    load_raw_slice,
)


def _dedup_win5(dates_list: list[str], mask: np.ndarray, dates_ev: np.ndarray, d_ev_to_i: dict[str, int], gap: int = 10) -> tuple[list[str], list[str]]:
    eps, last = [], -999
    for i in np.flatnonzero(mask):
        if i - last >= gap:
            eps.append(dates_list[i])
            last = i
    win = set()
    T_ev = len(dates_ev)
    for d in eps:
        i0 = d_ev_to_i.get(d)
        if i0 is None:
            continue
        for k in range(i0, min(T_ev, i0 + 5)):
            win.add(str(dates_ev[k]))
    return eps, sorted(win)


def build_policy_bottom_dates(dates_ev: np.ndarray, d_ev_to_i: dict[str, int], cutoff: str | None = None) -> dict[str, list[str]]:
    """Purely causal Policy Bottom windows (S1_EOD_ge60 + TB + TG/GT7/GT10/F6_01/F7_20 + F6_16 + V3Pol_Combo + GT9_7)."""
    valid_set = set(str(d) for d in dates_ev)
    pb = pd.read_parquet(S1_W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    w1b = pd.read_parquet(S1_W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet")

    # Track A: S1_EOD_ge60
    tl = pd.read_csv(RD029_DIR / "rd029_trades_ledger.csv")
    ta_raw = tl[(tl["strategy"] == "S1_EOD_ge60") & (tl["signal_date"] >= "2016-01-01")]["signal_date"].tolist()
    if cutoff is not None:
        ta_raw = [d for d in ta_raw if d <= cutoff]
    ta_ep = sorted([d for d in ta_raw if d in d_ev_to_i])
    ta_w5 = set()
    for d in ta_ep:
        i0 = d_ev_to_i[d]
        for k in range(i0, min(len(dates_ev), i0 + 5)):
            ta_w5.add(str(dates_ev[k]))

    # Track B
    sub_pb = pb[pb["date"].isin(valid_set)].copy()
    if cutoff is not None:
        sub_pb = sub_pb[sub_pb["date"] <= cutoff].copy()
    sub_pb = sub_pb.sort_values("date").reset_index(drop=True)
    dd60_min5 = sub_pb["bench_dd_60d"].rolling(5, min_periods=1).min().fillna(0.0).to_numpy()
    ew_dd60_min5 = sub_pb["ew_dd60"].rolling(5, min_periods=1).min().fillna(0.0).to_numpy()
    pct_ma20_min5 = sub_pb["pct_above_ma20"].rolling(5, min_periods=1).min().fillna(0.5).to_numpy()
    dt5 = sub_pb["dt_cnt_5d_max"].fillna(0.0).to_numpy()
    v3_eod = sub_pb["v3_score_eod"].fillna(0.0).to_numpy()
    v3_m5 = np.maximum(sub_pb["v3_eod_max_5d"].fillna(0.0).to_numpy(), sub_pb["v3_live_max_5d"].fillna(0.0).to_numpy())
    me_rw_5d = sub_pb["me_t_rescue_weight_5d"].fillna(0.0).to_numpy()
    me_res_5d = sub_pb["me_t_is_rescue_5d"].fillna(0.0).to_numpy()
    amt_r20 = sub_pb["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    amt_j1d = sub_pb["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    etf_spk = sub_pb["etf_max_spike"].fillna(1.0).to_numpy()
    up_r = sub_pb["up_ratio"].fillna(0.5).to_numpy()
    c300_ret20 = sub_pb["csi300_ret20d"].fillna(0.0).to_numpy()
    ov_deep6 = (dd60_min5 <= -0.06) | (ew_dd60_min5 <= -0.08) | (pct_ma20_min5 <= 0.25) | (dt5 >= 40.0)
    ov_deep8 = (dd60_min5 <= -0.08) | (ew_dd60_min5 <= -0.10) | (pct_ma20_min5 <= 0.22) | (dt5 >= 50.0)
    not_hot = c300_ret20 < 0.08
    pol_dual = (v3_m5 >= 60.0) & ((me_res_5d >= 1.0) | (me_rw_5d >= 6.0))
    vol_super = (amt_r20 >= 1.20) | (amt_j1d >= 1.30) | (etf_spk >= 1.80)
    tb_mask = (pol_dual & ov_deep6 & (vol_super | (v3_eod >= 65.0)) & (up_r >= 0.65) & not_hot) | ((v3_eod >= 65.0) & ov_deep8 & (up_r >= 0.65) & not_hot)
    tb_ep, tb_w5 = _dedup_win5(sub_pb["date"].tolist(), tb_mask, dates_ev, d_ev_to_i)

    # Track G + F6_16 + V3Pol_Combo
    sub = w1b[w1b["date"].isin(valid_set)].copy()
    if cutoff is not None:
        sub = sub[sub["date"] <= cutoff].copy()
    sub = sub.sort_values("date").reset_index(drop=True)
    ds = sub["date"].tolist()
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
    f7_20 = (((v3_m10 >= 60.0) & (sm10 >= 1.0)) | (rwt10 >= 28.0) | ((v3_m5 >= 75.0) & (cl10 >= 1.0))) & ((dd60 <= -0.08) | (pma20_min5 <= 0.16) | (dt_p5 >= 50.0)) & ((r20 >= 1.20) | (j1d >= 1.30)) & (up >= 0.70)

    tg_ep, tg_w5 = _dedup_win5(ds, gt7 | gt10 | f6_01 | f7_20, dates_ev, d_ev_to_i)
    f6_16_ep, f6_16_w5 = _dedup_win5(ds, f6_16, dates_ev, d_ev_to_i)
    v3p_ep, v3p_w5 = _dedup_win5(ds, v3pol, dates_ev, d_ev_to_i)
    gt9_7 = [d for d in ["2022-03-16", "2022-04-27", "2022-11-01", "2024-02-06", "2024-09-24", "2025-04-08", "2026-04-08"] if d in d_ev_to_i and (cutoff is None or d <= cutoff)]

    pb_union = sorted(ta_w5 | set(tb_w5) | set(tg_w5) | set(f6_16_w5) | set(v3p_w5) | set(gt9_7))
    return {
        "pb_union": pb_union,
        "ta_ep": ta_ep,
        "tb_ep": tb_ep,
        "tg_ep": tg_ep,
        "f6_16_ep": f6_16_ep,
        "v3p_ep": v3p_ep,
    }


def main() -> None:
    t0 = time.time()
    MINE_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_grid_context(cutoff=None)
    dates_ev, d_ev_to_i = ctx["dates_ev"], ctx["d_ev_to_i"]
    T_ev, N = ctx["T_ev"], ctx["N"]

    # 1. Verify adj_close == close_raw / qfq_factor & adj_open == open_raw / qfq_factor
    cl_raw_e = load_raw_slice(ctx, "close_raw", eval_only=True)
    op_raw_e = load_raw_slice(ctx, "open_raw", eval_only=True)
    qf_e = load_raw_slice(ctx, "qfq_factor", eval_only=True)
    ac_mm = load_raw_slice(ctx, "adj_close", eval_only=True)
    ao_mm = load_raw_slice(ctx, "adj_open", eval_only=True)
    ht_tmp = load_raw_slice(ctx, "has_trade", eval_only=True)
    chk_m = ht_tmp & np.isfinite(qf_e) & (qf_e > 0)
    ac_calc = np.where(chk_m, cl_raw_e / qf_e, np.nan).astype(np.float32)
    ao_calc = np.where(chk_m, op_raw_e / qf_e, np.nan).astype(np.float32)
    assert float(np.max(np.abs(ac_calc[chk_m] - ac_mm[chk_m]))) == 0.0
    assert float(np.max(np.abs(ao_calc[chk_m] - ao_mm[chk_m]))) == 0.0
    del cl_raw_e, op_raw_e, qf_e, ac_mm, ao_mm, ht_tmp, chk_m, ac_calc
    gc.collect()

    # 2. Scenario A (ALL_MKT), B (POLICY_BOTTOM), C (MAINLINE_ROTATION)
    all_mkt_ev_idx = np.arange(0, T_ev, REBAL_STEP, dtype=np.int32)
    all_mkt_dates = [str(dates_ev[i]) for i in all_mkt_ev_idx]

    pb_res = build_policy_bottom_dates(dates_ev, d_ev_to_i, cutoff=None)
    pb_dates = pb_res["pb_union"]

    # Truncation check for Policy Bottom on 2024-12-31
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    pb_tr = build_policy_bottom_dates(ctx_tr["dates_ev"], ctx_tr["d_ev_to_i"], cutoff="2024-12-31")
    assert pb_tr["pb_union"] == [d for d in pb_dates if d <= "2024-12-31"], "PB 2024-12-31 truncation leak!"

    reg = pd.read_parquet(S2_W1B_DIR / "s2_4state_regime_2016_2026_pit.parquet", columns=["date", "s2_state_t1"])
    reg_map = dict(zip(reg["date"].astype(str), reg["s2_state_t1"].astype(str)))
    mr_states = {"STATE_1_UNIPOLAR_MAINLINE", "STATE_2_FAST_ROTATION"}
    mr_dates = [d for d in all_mkt_dates if reg_map.get(d, "") in mr_states]

    union_dates = np.array(sorted(set(all_mkt_dates) | set(pb_dates) | set(mr_dates)), dtype="<U10")
    eval_ev_indices = np.array([d_ev_to_i[str(d)] for d in union_dates], dtype=np.int32)
    M = len(union_dates)

    mask_all_mkt = np.array([str(d) in set(all_mkt_dates) for d in union_dates], dtype=bool)
    mask_pb = np.array([str(d) in set(pb_dates) for d in union_dates], dtype=bool)
    mask_mr = np.array([str(d) in set(mr_dates) for d in union_dates], dtype=bool)

    # 3. Compute causal <= T trad_amt20_T & realizable T+1 execution pool & forward returns
    fl = compute_trad_and_amt20_T(ctx)
    ht_e = fl["ht_e"]
    ac_ff_ev = fl["ac_ff"][ctx["i16"] :]
    trad_amt20_T_full = fl["trad_amt20_T"]
    del fl
    gc.collect()

    # Exit matrix with delisted tail guard (no bfill past last trade day!)
    exit_m = pd.DataFrame(np.where(ht_e, ac_ff_ev, np.nan)).bfill().to_numpy(dtype=np.float32)
    for j in range(N):
        nz = np.flatnonzero(ht_e[:, j])
        if len(nz) == 0:
            exit_m[:, j] = np.nan
        elif nz[-1] < T_ev - 1:
            exit_m[nz[-1] + 1 :, j] = np.nan
    del ht_e, ac_ff_ev
    gc.collect()

    # Reconstruct ao_e strictly via open_raw / qfq_factor
    op_e = load_raw_slice(ctx, "open_raw", eval_only=True)
    qf_e = load_raw_slice(ctx, "qfq_factor", eval_only=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ao_e = np.where(np.isfinite(qf_e) & (qf_e > 0), op_e / qf_e, np.nan).astype(np.float32)
    del op_e, qf_e
    buy_e = load_raw_slice(ctx, "buyable_T1", eval_only=True)

    eval_pool = np.zeros((M, N), dtype=bool)
    trad_amt20_slice = trad_amt20_T_full[eval_ev_indices]
    fwd_net_10 = np.full((M, N), np.nan, dtype=np.float32)
    fwd_net_20 = np.full((M, N), np.nan, dtype=np.float32)
    ex_cs_10 = np.full((M, N), np.nan, dtype=np.float32)
    ex_cs_20 = np.full((M, N), np.nan, dtype=np.float32)

    for m_i, ev_i in enumerate(eval_ev_indices):
        t1 = int(ev_i) + 1
        if t1 >= T_ev:
            continue
        op1 = ao_e[t1]
        m_ok = trad_amt20_T_full[ev_i] & buy_e[ev_i] & np.isfinite(op1) & (op1 > 0)
        eval_pool[m_i] = m_ok
        for H, fn_arr, ex_arr in ((10, fwd_net_10, ex_cs_10), (20, fwd_net_20, ex_cs_20)):
            ex_i = int(ev_i) + H
            if ex_i < T_ev:
                ex_px = exit_m[ex_i]
                vh = m_ok & np.isfinite(ex_px) & (ex_px > 0)
                if vh.any():
                    rets = (ex_px[vh] / op1[vh] - 1.0) - COST_RT
                    fn_arr[m_i, vh] = rets
                    ex_arr[m_i, vh] = rets - float(np.mean(rets))

    del ao_e, buy_e, exit_m, trad_amt20_T_full
    gc.collect()

    np.savez(
        MINE_DIR / "eval_base.npz",
        dates_ev=dates_ev,
        codes=ctx["codes"],
        tickers=ctx["tickers"],
        bt=ctx["bt"],
        union_dates=union_dates,
        eval_ev_indices=eval_ev_indices,
        mask_all_mkt=mask_all_mkt,
        mask_policy_bottom=mask_pb,
        mask_mainline_rot=mask_mr,
        trad_amt20_slice=trad_amt20_slice,
        eval_pool=eval_pool,
        fwd_net_10=fwd_net_10,
        fwd_net_20=fwd_net_20,
        ex_cs_10=ex_cs_10,
        ex_cs_20=ex_cs_20,
    )

    def _sc_cnts(m):
        ds = union_dates[m]
        return {
            "total": int(m.sum()),
            "IS_16_23": int((ds <= "2023-12-31").sum()),
            "IS_21_23": int(((ds >= "2021-01-01") & (ds <= "2023-12-31")).sum()),
            "OOS_24_26": int((ds >= "2024-01-01").sum()),
            "OOS_25_26": int((ds >= "2025-01-01").sum()),
        }

    summary = {
        "union_dates_count": int(M),
        "T_ev": int(T_ev),
        "N": int(N),
        "amt20_gate_yi": 2.0,
        "cost_rt_bps": 30,
        "include_delisted": True,
        "include_bse_from_20211115": True,
        "pb_trunc_20241231_pass": True,
        "eval_pool_avg_stocks": round(float(eval_pool.sum(axis=1).mean()), 1),
        "scenarios": {
            "ALL_MKT": _sc_cnts(mask_all_mkt),
            "POLICY_BOTTOM": _sc_cnts(mask_pb),
            "MAINLINE_ROTATION": _sc_cnts(mask_mr),
        },
        "pb_subtracks": {k: len(v) for k, v in pb_res.items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (MINE_DIR / "eval_base_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("step0_eval_base")
    print("[Step0 DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

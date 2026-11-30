#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_run_v21_backtest_and_audit.py
InstBeta V2.1 Final Backtest, Plateau Verification, Valve Replacement & Truncation Audit:
1) Scores full (2891 x 5828) matrix using `scorecards_v21.py` & strictly PIT `pit_unprofitable_star.npy`
   in 4 low-RSS subprocess chunks (<1.5 GB each).
2) Verifies strict `2024-12-31` physical truncation parity (`max_abs_diff == 0.000000`, `top10_mismatches == 0`)
   using upstream `pit_unprofitable_star_20241231.npy` + truncated feature handles.
3) Evaluates Regime_Router_V21 (`fl=65.0` primary; plus `fl=63 / 65 / 67` plateau & `71` cliff contrast)
   with 3-slot institutional primary + 1-slot control across `v2_fusion_p1_a2` vs `v2_m2_binary_full`
   (zero Valve_H intersection!) + `P1_Valve_H` (V2.0 baseline) + `V1` baseline,
   with `30bps / 50bps / 120bps` cost stress + `ex_top1/2/3` double-scissors + `ex_csi300`.
4) Bridges `IB6_V2` directly to `astock2_v2_track/ib6_v2_engine.py` (`f5_bj_amt_share` overheat escape +
   `80bps / 120bps` RT stress) and computes `Router85_Plus_IB6V2_15`.
5) Runs OOS 2025-2026 CNINFO Safety Shield A/B ablation (`use_cninfo_gates=True` vs `False`).
Outputs:
  - inst_beta_scorecards_v21.json
  - v21_final_backtest_summary.csv
  - v21_plateau_and_trunc_audit.json

Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, argparse, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

P4_DIR = os.path.dirname(os.path.abspath(__file__))
INST = os.path.dirname(os.path.dirname(P4_DIR))
W3_DIR = f"{INST}/astock_track/wave3_interactions_and_scorecards"
P2_DIR = f"{INST}/v2_upgrade/p2_exit_and_entry_floor"
P3_DIR = f"{INST}/v2_upgrade/p3_scorecards_v2"
A2_V2_DIR = f"{INST}/v2_upgrade/astock2_v2_track"
for _p in (P4_DIR, P3_DIR, P2_DIR, W3_DIR, A2_V2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common_v21 import (
    W2A_MMAP, W2B_MMAP, W3_CACHE, C1_FAC_DIR, W3_ALT_DIR, V2_ALT_DIR,
    P3_CACHE, A2_VALVE_PARQ, P1_VALVE_PARQ, CACHE_DIR, V21_SCORE_DIR, OUT_DIR,
    get_grid_meta, check_mem, rss_mb,
)
from scorecards_v21 import (
    STRAT_IDS_V21, SCORECARD_METADATA_V21,
    score_day_all_strategies_v21, compute_router_day_v21,
)
from step2_build_and_backtest_scorecards import ensure_all_daily_scores, build_router_candidates, build_regimes
from exit_engine_v2 import (
    MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras, load_p1_valves,
    get_strategy_champion_cfg, E7_CHAMPION_DEFAULTS,
)
from ib6_v2_engine import compute_bj30_scores, compute_bj30_switches, simulate_bj30_portfolio
from step3_backtest_ib6_v2 import build_cand_dict, build_exec_map, eval_all_windows

SCORE_FLAG_V21 = f"{V21_SCORE_DIR}/scores_v21_full_ready.flag"
ALL_STRATS_WITH_ROUTER = STRAT_IDS_V21 + ["Regime_Router"]


def _open_feature_handles_v21(meta: dict, cutoff_t: int | None = None, pit_u_path: str | None = None) -> dict:
    """Open strictly mmap'd read-only feature handles (optional truncation <= cutoff_t)."""
    i0 = meta["i0_2b"]
    T_e = meta["T_e"] if cutoff_t is None else (cutoff_t + 1)
    T_2b_end = i0 + T_e

    def _r(p, off=0):
        arr = np.load(p, mmap_mode="r")
        return arr[off:off + T_e]

    u_p = pit_u_path if pit_u_path is not None else f"{CACHE_DIR}/pit_unprofitable_star.npy"
    return {
        "trad": np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:T_2b_end],
        "is_st": np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:T_2b_end],
        "bt": np.load(f"{W2B_MMAP}/raw/board_type.npy"),
        "ldays": np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0:T_2b_end],
        "fmv": np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:T_2b_end],
        "amt20": np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:T_2b_end],
        "amt20_60": _r(f"{W3_CACHE}/amt20_60_ratio.npy"),
        "amt_spk": _r(f"{W3_CACHE}/amt_spike_t0.npy"),
        "zt_5d": _r(f"{W3_CACHE}/zt_cnt_5d.npy"),
        "r1d": np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:T_2b_end],
        "r5d": np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:T_2b_end],
        "r20d": np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:T_2b_end],
        "r20_pre": _r(f"{W3_CACHE}/ret_20d_pre.npy"),
        "ac": np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:T_2b_end],
        "ma20": _r(f"{W3_CACHE}/ma_20.npy"),
        "ma60": _r(f"{W3_CACHE}/ma_60.npy"),
        "pit_u_star": _r(u_p),
        "hp": _r(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy"),
        "reg_tox": _r(f"{W3_ALT_DIR}/real_reg_tox_120d.npy"),
        "unlock20": _r(f"{W3_ALT_DIR}/f2_not_unlock_20d.npy"),
        "reduce60": _r(f"{W3_ALT_DIR}/f2_not_reduce_60d.npy"),
        "pledge60": _r(f"{W3_ALT_DIR}/f2_not_pledge_60d.npy"),
        "not_ctr": _r(f"{W3_ALT_DIR}/f2_not_contract_60d.npy"),
        "ir_prosp": _r(f"{W3_ALT_DIR}/f1_ir_prosperity_score_60d.npy"),
        "lhb60": _r(f"{W3_ALT_DIR}/f3_lhb_inst_net_60d_yi.npy"),
        "resign45": _r(f"{W3_ALT_DIR}/not_resign_45d.npy"),
        "gm_trap": _r(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy"),
        "gm_qoq": _r(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy"),
        "ocf_np": _r(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy"),
        "np_qoq": _r(f"{C1_FAC_DIR}/f1_np_qoq.npy"),
        "cl_qoq": _r(f"{W2B_MMAP}/factors/f1_cl_qoq.npy"),
        "rev_acc": _r(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy"),
        "rev_qy": _r(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy"),
        "eps_qy": _r(f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy"),
        "gp3y": _r(f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy"),
        "sciss": _r(f"{C1_FAC_DIR}/f3_rev_vs_ps_scissor_a03.npy"),
        "pbroe": _r(f"{C1_FAC_DIR}/f3_cheap_pb_roe_resid.npy"),
        "fcf": _r(f"{W2B_MMAP}/factors/f1_fcf_to_rev_ttm.npy"),
        "pre_pos": _r(f"{C1_FAC_DIR}/f4_pre_pos_60d.npy"),
        "rz_amt20": _r(f"{W2B_MMAP}/factors/f4_rzye_to_amt20.npy"),
        "ac_hp": _r(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy"),
        "ac_qoq": _r(f"{C1_FAC_DIR}/f6_anti_crowd_cnt_qoq.npy"),
        "sw2_lag": _r(f"{W2B_MMAP}/factors/f6_sw2_combo_x_lag20.npy"),
        "sw3_sc": _r(f"{W3_CACHE}/sw3_ignit_score.npy"),
        "sw2_sc": _r(f"{W3_CACHE}/sw2_sector_score.npy"),
        "in3_r20": _r(f"{W3_CACHE}/in_sw3_ret20_rank.npy"),
        "in3_r5": _r(f"{W3_CACHE}/in_sw3_ret5_rank.npy"),
        "in3_fmv": _r(f"{W3_CACHE}/in_sw3_fmv_rank.npy"),
        "us_cid": _r(f"{W3_CACHE}/us_chain_id.npy"),
        "us20": _r(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy"),
        "us60": _r(f"{C1_FAC_DIR}/f5_us_lag_scissor_60d.npy"),
        "aiopt": _r(f"{C1_FAC_DIR}/f5_ai_optic_ex20_x_ai.npy"),
        "w2a_ivol": _r(f"{W2A_MMAP}/factors/f8_neg_ivol_60d.npy"),
        "w2a_noc120": _r(f"{W2A_MMAP}/factors/f2_no_climax_ratio_120d.npy"),
        "w2a_noc20": _r(f"{W2A_MMAP}/factors/f2_no_climax_ratio_20d.npy"),
        "w2a_rvc20": _r(f"{W2A_MMAP}/factors/f2_ret_vol_corr_20d.npy"),
        "w2a_w2dry": _r(f"{W2A_MMAP}/factors/f10_wave2_ma30_dry_combo.npy"),
        "w2a_chip250": _r(f"{W2A_MMAP}/factors/f7_chip_conc_250d.npy"),
        "w2a_diff40": _r(f"{W2A_MMAP}/factors/f9_l2_diffusion_lag_40d.npy"),
        "w2b_pre_ep": _r(f"{W2B_MMAP}/factors/f5_pre_implied_ep.npy"),
        "w2b_sw3_prosp": _r(f"{W2B_MMAP}/factors/f6_sw3_prosperity_combo.npy"),
        "w2b_dbl_inf": _r(f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy"),
        "w2b_cfp_sw2": _r(f"{W2B_MMAP}/factors/f2_cfp_ttm_sw2_pct.npy"),
        "w2b_rev_ps": _r(f"{W2B_MMAP}/factors/f2_rev_vs_ps_scissors.npy"),
        "w2c_xq60": _r(f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy"),
        "w2c_con": _r(f"{V2_ALT_DIR}/f5_etf_all_concept_cnt_t1.npy"),
        "w2c_stketf": _r(f"{V2_ALT_DIR}/f5_stk_minus_pri_etf_60d_t1.npy"),
        "w2c_ir_br": _r(f"{V2_ALT_DIR}/f1_ir_breadth_in_sw2_20d.npy"),
        "w2c_np_strk": _r(f"{V2_ALT_DIR}/f1_np_accel_streak.npy"),
        "w2c_vix": _r(f"{V2_ALT_DIR}/f6_rd049_us_vix_x_tech.npy"),
        "w2c_bj_sh": _r(f"{V2_ALT_DIR}/f5_bj_amt_share_t1.npy"),
        "w2c_bj_lag5": _r(f"{V2_ALT_DIR}/f5_stk_vs_20cm_leader_lag_5d.npy"),
    }


def _build_day_vec_v21(h: dict, meta: dict, is_kcb: np.ndarray, is_cyb: np.ndarray, i20_idx: int, t: int, use_cninfo_gates: bool) -> dict:
    N = meta["N"]
    map_2a = meta["map_2a_to_2b"]
    is_bj = (h["bt"] == 2)
    is_20_t = is_kcb | (is_cyb if t >= i20_idx else False)
    zt_thr = np.where(is_bj, 0.295, np.where(is_20_t, 0.195, 0.095))
    r1_t = h["r1d"][t]
    is_zt_t = np.nan_to_num(r1_t, copy=True, nan=-1.0) >= zt_thr
    c_t, m20_t, m60_t = h["ac"][t], h["ma20"][t], h["ma60"][t]

    def _r2a(mat2a):
        out = np.full(N, np.nan, dtype=np.float32)
        out[map_2a] = mat2a[t]
        return out

    zeros_n = np.zeros(N, dtype=np.float32)
    return {
        "tradable_T": h["trad"][t],
        "is_st": h["is_st"][t],
        "is_bj": is_bj,
        "is_20cm": is_20_t,
        "days_listed": h["ldays"][t],
        "float_mv_yi": h["fmv"][t],
        "amt20_yi": h["amt20"][t] / np.float32(1e8),
        "amt20_60_ratio": h["amt20_60"][t],
        "amt_spike_t0": h["amt_spk"][t],
        "zt_cnt_5d": h["zt_5d"][t],
        "is_zt_t0": is_zt_t,
        "ret_1d": r1_t,
        "ret_5d": h["r5d"][t],
        "ret_20d": h["r20d"][t],
        "ret_20d_pre": h["r20_pre"][t],
        "c_ma20": np.where((m20_t > 0) & np.isfinite(c_t), c_t / m20_t - 1.0, np.nan).astype(np.float32),
        "c_ma60": np.where((m60_t > 0) & np.isfinite(c_t), c_t / m60_t - 1.0, np.nan).astype(np.float32),
        "is_u_pit": (h["pit_u_star"][t] == 1),
        "hold_pct_float": h["hp"][t],
        "f2_reg_tox_120d": h["reg_tox"][t],
        "f2_not_unlock_20d": h["unlock20"][t],
        "f2_not_reduce_60d": h["reduce60"][t],
        "f2_not_pledge_120d": h["pledge60"][t] if use_cninfo_gates else zeros_n,
        "f2_term_abort_120d": zeros_n,
        "f2_not_xunjia_120d": zeros_n,
        "f2_not_contract_60d": h["not_ctr"][t] if use_cninfo_gates else zeros_n,
        "f1_ir_prosperity_score_60d": h["ir_prosp"][t],
        "f3_lhb_inst_net_60d_yi": h["lhb60"][t],
        "not_resign_45d": h["resign45"][t],
        "f2_trap_gm_collapse_h09": h["gm_trap"][t],
        "f2_gm_q_chg_qoq": h["gm_qoq"][t],
        "f2_ocf_ttm_to_np_ttm": h["ocf_np"][t],
        "f1_np_qoq": h["np_qoq"][t],
        "f1_cl_qoq": h["cl_qoq"][t],
        "f1_rev_yoy_chg_ytd": h["rev_acc"][t],
        "f1_rev_q_yoy": h["rev_qy"][t],
        "f1_deduct_eps_yoy": h["eps_qy"][t],
        "f3_gp_yield_pct_3y": h["gp3y"][t],
        "f3_rev_vs_ps_scissor_a03": h["sciss"][t],
        "f3_cheap_pb_roe_resid": h["pbroe"][t],
        "f1_fcf_to_rev_ttm": h["fcf"][t],
        "f4_pre_pos_60d": h["pre_pos"][t],
        "f4_rzye_to_amt20": h["rz_amt20"][t],
        "f6_anti_crowd_hp": h["ac_hp"][t],
        "f6_anti_crowd_cnt_qoq": h["ac_qoq"][t],
        "f6_sw2_combo_x_lag20": h["sw2_lag"][t],
        "sw3_ignit_score": h["sw3_sc"][t],
        "sw2_sector_score": h["sw2_sc"][t],
        "in_sw3_ret20_rank": h["in3_r20"][t],
        "in_sw3_ret5_rank": h["in3_r5"][t],
        "in_sw3_fmv_rank": h["in3_fmv"][t],
        "us_chain_id": h["us_cid"][t],
        "f5_us_lag_scissor_20d": h["us20"][t],
        "f5_us_lag_scissor_60d": h["us60"][t],
        "f5_ai_optic_ex20_x_ai": h["aiopt"][t],
        "f8_neg_ivol_60d": _r2a(h["w2a_ivol"]),
        "f2_no_climax_ratio_120d": _r2a(h["w2a_noc120"]),
        "f2_no_climax_ratio_20d": _r2a(h["w2a_noc20"]),
        "f2_ret_vol_corr_20d": _r2a(h["w2a_rvc20"]),
        "f10_wave2_ma30_dry_combo": _r2a(h["w2a_w2dry"]),
        "f7_chip_conc_250d": _r2a(h["w2a_chip250"]),
        "f9_l2_diffusion_lag_40d": _r2a(h["w2a_diff40"]),
        "f5_pre_implied_ep": h["w2b_pre_ep"][t],
        "f6_sw3_prosperity_combo": h["w2b_sw3_prosp"][t],
        "f1_dbl_inflect_score": h["w2b_dbl_inf"][t],
        "f2_cfp_ttm_sw2_pct": h["w2b_cfp_sw2"][t],
        "f2_rev_vs_ps_scissors": h["w2b_rev_ps"][t],
        "f4_xq_cnt_60d": h["w2c_xq60"][t],
        "f5_etf_all_concept_cnt_t1": h["w2c_con"][t],
        "f5_stk_minus_pri_etf_60d_t1": h["w2c_stketf"][t],
        "f1_ir_breadth_in_sw2_20d": h["w2c_ir_br"][t],
        "f1_np_accel_streak": h["w2c_np_strk"][t],
        "f6_rd049_us_vix_x_tech": h["w2c_vix"][t],
        "f5_bj_amt_share_t1": h["w2c_bj_sh"][t],
        "f5_stk_vs_20cm_leader_lag_5d": h["w2c_bj_lag5"][t],
    }


def run_score_chunk(chunk_idx: int, n_chunks: int = 4) -> None:
    t0 = time.time()
    meta = get_grid_meta()
    T_e, N, dates = meta["T_e"], meta["N"], meta["dates_ev"]
    step = (T_e + n_chunks - 1) // n_chunks
    t_start = chunk_idx * step
    t_end = min(T_e, (chunk_idx + 1) * step)

    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))

    drv = meta["reg_df"]["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()

    h = _open_feature_handles_v21(meta)
    mmaps = {
        sid: np.load(f"{V21_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r+")
        for sid in ALL_STRATS_WITH_ROUTER
    }
    top_chunk = {sid: [] for sid in ALL_STRATS_WITH_ROUTER}

    for t in range(t_start, t_end):
        v = _build_day_vec_v21(h, meta, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
        cands, fulls = score_day_all_strategies_v21(v, top_k=30, use_cninfo_gates=False)
        rc_day, r_full = compute_router_day_v21(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in STRAT_IDS_V21:
            mmaps[sid][t] = fulls[sid]
            top_chunk[sid].append(cands[sid])
        mmaps["Regime_Router"][t] = r_full
        top_chunk["Regime_Router"].append(rc_day)

    for sid in ALL_STRATS_WITH_ROUTER:
        mmaps[sid].flush()
        del mmaps[sid]
        cols_l = [c for c, _ in top_chunk[sid]]
        sc_l = [s for _, s in top_chunk[sid]]
        ptr = np.zeros(len(cols_l) + 1, dtype=np.int32)
        for idx_t, c in enumerate(cols_l):
            ptr[idx_t + 1] = ptr[idx_t] + len(c)
        cols_f = np.concatenate(cols_l).astype(np.int32) if ptr[-1] > 0 else np.empty(0, dtype=np.int32)
        sc_f = np.concatenate(sc_l).astype(np.float32) if ptr[-1] > 0 else np.empty(0, dtype=np.float32)
        np.savez(f"{V21_SCORE_DIR}/{sid}_chunk_{chunk_idx}.npz", cols=cols_f, scores=sc_f, ptr=ptr, t_start=t_start, t_end=t_end)

    check_mem(f"score_v21 chunk_{chunk_idx} [{t_start}..{t_end})")
    print(f"[SCORE-V21 CHUNK {chunk_idx}] [{t_start}..{t_end}) done in {time.time()-t0:.1f}s", flush=True)


def run_trunc_check() -> None:
    """Verify exact 2024-12-31 physical truncation parity across PIT -U, all 6 scorecards, Router V2.1, & IB6_V2."""
    meta = get_grid_meta()
    dates = meta["dates_ev"]
    t_cut = int(np.searchsorted(dates, "2024-12-31"))
    assert str(dates[t_cut]) == "2024-12-31"
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))
    drv = meta["reg_df"]["driver_regime"].iloc[:t_cut + 1].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].iloc[:t_cut + 1].fillna("DEFENSIVE_FLAT").to_numpy()

    h_trunc = _open_feature_handles_v21(
        meta, cutoff_t=t_cut, pit_u_path=f"{CACHE_DIR}/pit_unprofitable_star_20241231.npy"
    )
    sample_ts = sorted(set(
        list(range(max(0, t_cut - 29), t_cut + 1))
        + [int(np.searchsorted(dates, d)) for d in (
            "2015-06-15", "2018-10-19", "2019-03-04", "2020-07-06",
            "2021-07-15", "2022-04-27", "2023-05-12", "2024-02-06", "2024-09-24"
        )]
    ))

    diffs = {sid: 0.0 for sid in ALL_STRATS_WITH_ROUTER}
    top10_mm = 0
    mmaps = {sid: np.load(f"{V21_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r") for sid in ALL_STRATS_WITH_ROUTER}
    for t in sample_ts:
        v = _build_day_vec_v21(h_trunc, meta, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
        _, fulls = score_day_all_strategies_v21(v, top_k=30, use_cninfo_gates=False)
        r_cands, r_full = compute_router_day_v21(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in STRAT_IDS_V21:
            diffs[sid] = max(diffs[sid], float(np.max(np.abs(fulls[sid] - mmaps[sid][t]))))
        diffs["Regime_Router"] = max(diffs["Regime_Router"], float(np.max(np.abs(r_full - mmaps["Regime_Router"][t]))))

        bt_row = mmaps["Regime_Router"][t]
        pos_bt = np.flatnonzero(bt_row > 0)
        if len(pos_bt) > 0:
            ord_bt = pos_bt[np.argsort(-bt_row[pos_bt], kind="mergesort")[:10]]
            if not np.array_equal(ord_bt, r_cands[0][:10]):
                top10_mm += 1

    # Also check IB6_V2 & A2 valve 2024-12-31 truncation parity
    feat_full = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_features_full.parquet")
    feat_tr = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_features_trunc_20241231.parquet")
    sc_full = compute_bj30_scores(feat_full, min_amt20=0.5)
    sc_tr = compute_bj30_scores(feat_tr, min_amt20=0.5)
    sc_pre = sc_full[sc_full["dt"] <= "2024-12-31"].sort_values(["dt", "c6"]).reset_index(drop=True)
    sc_tr_s = sc_tr.sort_values(["dt", "c6"]).reset_index(drop=True)
    a, b = sc_pre["ib6_v2_score"].to_numpy(float), sc_tr_s["ib6_v2_score"].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    ib6_diff = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
    assert int(np.sum(np.isnan(a) != np.isnan(b))) == 0 and ib6_diff == 0.0

    max_all = max(max(diffs.values()), ib6_diff)
    assert max_all == 0.0 and top10_mm == 0, f"2024-12-31 truncation parity failed: {diffs}, top10_mm={top10_mm}"
    pit_proof = json.load(open(f"{CACHE_DIR}/trunc_20241231_pit_star_u_proof.json", encoding="utf-8"))
    proof = {
        "cutoff_date": "2024-12-31",
        "cutoff_t": t_cut,
        "checked_days": len(sample_ts),
        "pit_star_u_trunc_max_abs_diff": pit_proof["max_abs_diff"],
        "max_abs_diff_all": max_all,
        "ib6_v2_trunc_max_abs_diff": ib6_diff,
        "top10_order_mismatches": top10_mm,
        "per_strategy_max_abs_diff": diffs,
        "status": "PASS",
    }
    with open(f"{CACHE_DIR}/trunc_20241231_v21_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    check_mem("trunc_20241231_v21")
    print(f"[TRUNC 2024-12-31 V2.1 PASS] checked={len(sample_ts)} days, max_abs_diff={max_all:.6f}, top10_mm={top10_mm}", flush=True)


def _load_top30(npz_path: str, T_e: int) -> list[tuple[np.ndarray, np.ndarray]]:
    z = np.load(npz_path)
    cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
    return [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_e)]


def _calc_metrics_ext(sim_res: dict, mkt: MarketArraysV2, dates: np.ndarray, start: str, end: str, n_slots: int) -> dict:
    mask = (dates >= start) & (dates <= end)
    idx = np.flatnonzero(mask)
    if len(idx) < 5:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0:i1 + 1] / max(base_nav, 1e-12)
    tot = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0) if yrs > 0 else np.nan
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1:i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    mdd = float(np.min(np.concatenate(([1.0], sub_nav)) / pk - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    exp = float((sim_res["active_days"][i0:i1 + 1] > 0).mean() * 100.0)
    tr = sim_res["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if (tr is not None and not tr.empty) else pd.DataFrame()
    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        win_p = float((r_arr > 0).mean() * 100.0)
        pay = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        rs = np.sort(r_arr)
        ex1 = float(np.prod(1.0 + rs[:-1] / float(n_slots)) - 1.0) if len(rs) > 1 else 0.0
        ex2 = float(np.prod(1.0 + rs[:-2] / float(n_slots)) - 1.0) if len(rs) > 2 else ex1
        ex3 = float(np.prod(1.0 + rs[:-3] / float(n_slots)) - 1.0) if len(rs) > 3 else ex2
        avg_hold = float(tr_e["hold_days"].mean())
    else:
        win_p, pay, ex1, ex2, ex3, avg_hold = 0.0, np.nan, 0.0, 0.0, 0.0, 0.0

    c300 = mkt.bm["csi300_close"]
    b_base = c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]
    b_tot = float(c300[i1] / max(b_base, 1e-9) - 1.0)
    return {
        "tot_ret_pct": round(tot * 100.0, 2),
        "ex_csi300_pct": round((tot - b_tot) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "exposure_pct": round(exp, 1),
        "n_trades": int(len(tr_e)),
        "win_pct": round(win_p, 1),
        "payoff": round(pay, 2) if np.isfinite(pay) else None,
        "avg_hold_d": round(avg_hold, 1),
        "ex_top1_pct": round(ex1 * 100.0, 2),
        "ex_top2_pct": round(ex2 * 100.0, 2),
        "ex_top3_pct": round(ex3 * 100.0, 2),
    }


def _comb_85_15_by_date(sim_main: dict, dates_main: np.ndarray, d_bj: pd.DataFrame) -> dict:
    """Align 85% main Router + 15% IB6_V2 daily returns by exact calendar date."""
    nm = np.zeros_like(sim_main["nav"])
    nm[1:] = sim_main["nav"][1:] / sim_main["nav"][:-1] - 1.0

    bj_map_r = {}
    bj_map_on = {}
    if not d_bj.empty:
        nc = d_bj["nav_close"].to_numpy(float)
        dts = d_bj["date"].to_numpy(str)
        npos = d_bj["n_pos"].to_numpy(int)
        sws = d_bj["sw"].to_numpy(int)
        bj_rets = np.zeros_like(nc)
        bj_rets[1:] = nc[1:] / np.maximum(nc[:-1], 1e-12) - 1.0
        for dt_s, r_v, np_v, sw_v in zip(dts, bj_rets, npos, sws):
            bj_map_r[str(dt_s)] = float(r_v)
            bj_map_on[str(dt_s)] = int(np_v > 0 or sw_v > 0)

    comb_r = np.zeros_like(nm)
    act_d = np.array(sim_main["active_days"], copy=True)
    for t, dt_s in enumerate(dates_main):
        if bj_map_on.get(str(dt_s), 0) > 0:
            comb_r[t] = 0.85 * nm[t] + 0.15 * bj_map_r.get(str(dt_s), 0.0)
            act_d[t] = max(int(act_d[t]), 1)
        else:
            comb_r[t] = nm[t]
    return {"nav": np.cumprod(1.0 + comb_r), "active_days": act_d, "trades": sim_main["trades"]}


def run_oos_cninfo_ab() -> None:
    """2025-2026 OOS CNINFO + ZT + Pledge Safety Shield A/B Ablation on V2.1 (low-RSS isolated process)."""
    import shutil
    t0 = time.time()
    meta = get_grid_meta()
    T_e, N, dates = meta["T_e"], meta["N"], meta["dates_ev"]
    i25 = int(np.searchsorted(dates, "2025-01-02"))
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))
    drv = meta["reg_df"]["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()

    tmp_cn_dir = f"{CACHE_DIR}/_tmp_oos_cn"
    os.makedirs(tmp_cn_dir, exist_ok=True)
    oos_strats = ["Regime_Router", "IB1_PolicySurge", "IB2_MainTrend", "IB3_SubBetaRotation", "IB4_USMappingScissor", "IB5_SlowBullQuality"]

    h = _open_feature_handles_v21(meta)
    cands_cn = {sid: [(np.empty(0, np.int32), np.empty(0, np.float32)) for _ in range(i25)] for sid in oos_strats}
    mats_cn_mm = {
        sid: np.lib.format.open_memmap(f"{tmp_cn_dir}/{sid}_cn.npy", mode="w+", dtype=np.float32, shape=(T_e, N))
        for sid in oos_strats
    }
    for t in range(i25, T_e):
        v = _build_day_vec_v21(h, meta, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=True)
        cands, fulls = score_day_all_strategies_v21(v, top_k=30, use_cninfo_gates=True)
        rc_d, r_f = compute_router_day_v21(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in oos_strats:
            if sid == "Regime_Router":
                mats_cn_mm[sid][t] = r_f
                cands_cn[sid].append(rc_d)
            else:
                mats_cn_mm[sid][t] = fulls[sid]
                cands_cn[sid].append(cands[sid])
    for sid in oos_strats:
        mats_cn_mm[sid].flush()
    del mats_cn_mm, h
    gc.collect()
    check_mem("oos_cninfo_ab_phase1_score")

    mkt = MarketArraysV2(meta)
    a2_vp = pd.read_parquet(A2_VALVE_PARQ, columns=["date", "v2_fusion_p1_a2"])
    a2_m = pd.DataFrame({"date": dates}).merge(a2_vp, on="date", how="left")
    fus_gate = (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)
    fus_gate[:i25] = False

    rows = []
    for sid in oos_strats:
        c_no = _load_top30(f"{V21_SCORE_DIR}/{sid}_top30.npz", T_e)
        m_no = np.load(f"{V21_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r")
        m_cn = np.load(f"{tmp_cn_dir}/{sid}_cn.npy", mmap_mode="r")
        cfg = get_strategy_champion_cfg(sid, 3, "V2_Valve_H")
        fl = 65.0 if sid == "Regime_Router" else cfg["min_score_entry"]
        for mode_lbl, c_u, m_u in [("Off_Baseline", c_no, m_no), ("On_CNINFO_V21_Shield", cands_cn[sid], m_cn)]:
            sim = simulate_portfolio_v2(
                mkt, c_u, m_u, fus_gate, n_slots=3,
                exit_mode=cfg["exit_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                min_score_entry=fl, buy_cost=0.00125, sell_cost=0.00175,
                exit_params=cfg["exit_params"], valve_cash_exit=True, valve_off_confirm_days=1,
            )
            ev = _calc_metrics_ext(sim, mkt, dates, "2025-01-02", "2026-11-26", 3)
            rows.append({"strategy": sid, "slots": 3, "cninfo_gate": mode_lbl, **ev})
            print(f"  [OOS CNINFO V21] {sid:20s} 3sl {mode_lbl:20s} | OOS={ev['tot_ret_pct']:+6.1f}% ex2={ev['ex_top2_pct']:+6.1f}% MDD={ev['mdd_pct']:5.1f}% Sh={ev['sharpe']:4.2f}", flush=True)
        del c_no, m_no, m_cn
        gc.collect()

    shutil.rmtree(tmp_cn_dir, ignore_errors=True)
    with open(f"{CACHE_DIR}/oos_cninfo_ab_v21.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    check_mem("oos_cninfo_ab_phase2_sim")
    print(f"[OOS-CNINFO-AB V21 COMPLETE] {len(rows)} rows in {time.time()-t0:.1f}s", flush=True)


def run_backtests_and_audit() -> None:
    t0 = time.time()
    meta = get_grid_meta()
    T_e, N, dates = meta["T_e"], meta["N"], meta["dates_ev"]
    act_v1 = build_regimes(meta)
    mkt = MarketArraysV2(meta)
    p1 = load_p1_valves(meta, act_v1)

    a2_vp = pd.read_parquet(A2_VALVE_PARQ)
    a2_m = pd.DataFrame({"date": dates}).merge(
        a2_vp[["date", "v2_fusion_p1_a2", "v2_m2_binary_full"]], on="date", how="left"
    )
    fus_gt05 = (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)
    fus_gt00 = (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.0)
    fus_tier = np.where(
        a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() >= 0.99, 2,
        np.where(a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() >= 0.49, 1, 0),
    ).astype(np.int8)
    m2_full = (a2_m["v2_m2_binary_full"].fillna(0).to_numpy() > 0.5)

    top_r = _load_top30(f"{V21_SCORE_DIR}/Regime_Router_top30.npz", T_e)
    mat_r = np.load(f"{V21_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")

    eras = [
        ("Guard_15_20", "2015-01-05", "2020-12-31"),
        ("IS_21_24", "2021-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", "2026-11-26"),
        ("5Y_21_26", "2021-01-04", "2026-11-26"),
        ("12Y_15_26", "2015-01-05", "2026-11-26"),
        ("YTD_2026", "2026-01-05", "2026-11-26"),
    ]

    rows = []

    def _rec(group: str, valve_lbl: str, strat: str, sl: int, fl: float, cbps: int, sim_o: dict, em: str = "E7_Hybrid_Champion"):
        for ek, es, ee in eras:
            m = _calc_metrics_ext(sim_o, mkt, dates, es, ee, sl)
            if m:
                rows.append({
                    "group": group, "valve": valve_lbl, "strategy": strat, "slots": sl,
                    "entry_floor": fl, "exit_mode": em, "cost_rt_bps": cbps, "era": ek, **m,
                })

    # 1) Plateau Verification (fl = 63, 65, 67 + 71 reference) across both standalone A2 valves (3sl & 1sl)
    print("\n=== 1) V2.1 PLATEAU (fl=63/65/67 vs 71) & VALVE COMPARISON (3sl Primary + 1sl) ===", flush=True)
    plateau_rows = []
    valve_specs = [
        ("v2_fusion_p1_a2", fus_gt05, True, False, None),
        ("v2_fusion_p1_a2_tiered", fus_gt00, True, False, fus_tier),
        ("v2_m2_binary_full", m2_full, True, False, None),
        ("P1_Valve_H_V20_Ref", p1["gates_h"]["Regime_Router"], True, True, None),
    ]
    for v_lbl, v_gate, v_cash, use_bg, v_tier in valve_specs:
        for sl in (3, 1):
            for fl in (63.0, 65.0, 67.0, 71.0):
                if v_lbl == "P1_Valve_H_V20_Ref" and fl not in (65.0, 71.0):
                    continue
                if v_lbl == "v2_fusion_p1_a2_tiered" and fl != 65.0:
                    continue
                cost_list = [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275), (120, 0.00575, 0.00625)] if fl == 65.0 else [(30, 0.00125, 0.00175)]
                for cbps, bc, sc in cost_list:
                    sim = simulate_portfolio_v2(
                        mkt, top_r, mat_r, v_gate, n_slots=sl,
                        exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=fl,
                        buy_cost=bc, sell_cost=sc, exit_params=dict(E7_CHAMPION_DEFAULTS),
                        valve_cash_exit=v_cash, valve_off_confirm_days=1,
                        tier_t=v_tier,
                        board_gates=p1["board_gates"] if use_bg else None,
                        stock_board_id=p1["stock_board_id"] if use_bg else None,
                    )
                    grp = "V21_Primary" if (v_lbl == "v2_fusion_p1_a2" and fl == 65.0) else ("V21_Plateau" if fl in (63.0, 65.0, 67.0) else "Cliff_Ref")
                    _rec(grp, v_lbl, "Regime_Router_V21", sl, fl, cbps, sim)
                    if cbps == 30:
                        g = _calc_metrics_ext(sim, mkt, dates, "2015-01-05", "2020-12-31", sl)
                        i_m = _calc_metrics_ext(sim, mkt, dates, "2021-01-04", "2024-12-31", sl)
                        o_m = _calc_metrics_ext(sim, mkt, dates, "2025-01-02", "2026-11-26", sl)
                        y5 = _calc_metrics_ext(sim, mkt, dates, "2021-01-04", "2026-11-26", sl)
                        y12 = _calc_metrics_ext(sim, mkt, dates, "2015-01-05", "2026-11-26", sl)
                        plateau_rows.append({
                            "valve": v_lbl, "slots": sl, "fl": fl,
                            "Guard_15_20_pct": g["tot_ret_pct"], "Guard_Sharpe": g["sharpe"], "Guard_MDD": g["mdd_pct"],
                            "IS_21_24_pct": i_m["tot_ret_pct"], "OOS_25_26_pct": o_m["tot_ret_pct"], "OOS_ex2_pct": o_m["ex_top2_pct"],
                            "5Y_21_26_pct": y5["tot_ret_pct"], "5Y_ex2_pct": y5["ex_top2_pct"], "5Y_MDD": y5["mdd_pct"], "5Y_Sharpe": y5["sharpe"],
                            "12Y_15_26_pct": y12["tot_ret_pct"],
                            "all_3_eras_pos": bool(g["tot_ret_pct"] > 0 and i_m["tot_ret_pct"] > 0 and o_m["tot_ret_pct"] > 0),
                        })
                        print(f"  {v_lbl:22s} | {sl}sl | fl={fl:4.1f} | Guard={g['tot_ret_pct']:+6.2f}% | IS={i_m['tot_ret_pct']:+6.2f}% | OOS={o_m['tot_ret_pct']:+6.2f}% (ex2={o_m['ex_top2_pct']:+6.2f}%) | 5Y={y5['tot_ret_pct']:+6.2f}% (Sh={y5['sharpe']:4.2f}) | 3Pos={g['tot_ret_pct']>0 and i_m['tot_ret_pct']>0 and o_m['tot_ret_pct']>0}", flush=True)

    del p1, act_v1
    gc.collect()

    # 2) Specialist IB1..IB5 under primary `v2_fusion_p1_a2` vs `v2_m2_binary_full` (loaded one-by-one for low RSS)
    print("\n=== 2) IB1..IB5 STANDALONE UNDER A2 VALVES ===", flush=True)
    for sid in ["IB1_PolicySurge", "IB2_MainTrend", "IB3_SubBetaRotation", "IB4_USMappingScissor", "IB5_SlowBullQuality"]:
        top_s = _load_top30(f"{V21_SCORE_DIR}/{sid}_top30.npz", T_e)
        mat_s = np.load(f"{V21_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r")
        for v_lbl, v_gate in [("v2_fusion_p1_a2", fus_gt05), ("v2_m2_binary_full", m2_full)]:
            for sl in (3, 1):
                cfg = get_strategy_champion_cfg(sid, sl, "V2_Valve_H")
                for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
                    sim_s = simulate_portfolio_v2(
                        mkt, top_s, mat_s, v_gate, n_slots=sl,
                        exit_mode=cfg["exit_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                        min_score_entry=cfg["min_score_entry"], buy_cost=bc, sell_cost=sc,
                        exit_params=cfg["exit_params"], valve_cash_exit=True, valve_off_confirm_days=1,
                    )
                    _rec("IB_Specialist", v_lbl, sid, sl, cfg["min_score_entry"], cbps, sim_s, em=cfg["exit_mode"])
        del top_s, mat_s
        gc.collect()

    # 3) Bridge IB6_V2 (astock2 ib6_v2_engine.py with f5_bj_amt_share escape lock + 80bps / 120bps)
    print("\n=== 3) IB6_V2 30CM SATELLITE (astock2 ib6_v2_engine + f5_bj_amt_share Escape Radar) ===", flush=True)
    feat_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_features_full.parquet")
    ex_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_exec_full.parquet")
    p1_s = pd.read_parquet(P1_VALVE_PARQ, columns=["date", "valve_e", "valve_e_30cm"])
    valve_bj = a2_vp.merge(p1_s, on="date", how="left")
    sc_bj = compute_bj30_scores(feat_bj, min_amt20=0.5)
    sw_bj = compute_bj30_switches(valve_bj)
    dates_bj = sw_bj["date"].tolist()
    esc_map = dict(zip(sw_bj["date"], sw_bj["bj_escape_lock"].astype(int)))
    exec_bj = build_exec_map(ex_bj)
    cands_bj = build_cand_dict(sc_bj, "ib6_v2_score")

    ib6_v2_summary = {}
    bj_navs = {}
    for sw_col, sw_name in [("sw_a2_ma10_esc", "v2_m2_ma10_esc"), ("sw_fus_ma10_esc", "v2_fusion_ma10_esc")]:
        swm = dict(zip(sw_bj["date"], sw_bj[sw_col].astype(int)))
        for exm in ["Trail_15pct", "MA10_1d"]:
            for cbps, c1w in [(80, 0.0040), (120, 0.0060)]:
                d_df, tr_df = simulate_bj30_portfolio(dates_bj, swm, esc_map, cands_bj, exec_bj, 2, exm, c1w, 0.0, True, True)
                res_w = eval_all_windows(d_df, tr_df)
                ib6_v2_summary[f"{sw_name}__{exm}__{cbps}bps"] = res_w
                if exm == "Trail_15pct" and cbps == 80:
                    bj_navs[sw_name] = d_df
                for wn_src, wn_dst in [("IS_21_24", "IS_21_24"), ("OOS_25_26", "OOS_25_26"), ("Full_5Y", "5Y_21_26"), ("YTD_2026", "YTD_2026")]:
                    rw = res_w[wn_src]
                    rows.append({
                        "group": "IB6_V2_30cm_Satellite", "valve": sw_name, "strategy": "IB6_V2_30cm",
                        "slots": 2, "entry_floor": 0.0, "exit_mode": f"{exm}+EscRadar", "cost_rt_bps": cbps,
                        "era": wn_dst, "tot_ret_pct": rw["tot_pct"], "ex_csi300_pct": np.nan,
                        "cagr_pct": rw["cagr_pct"], "mdd_pct": rw["mdd_pct"], "sharpe": rw["sharpe"],
                        "calmar": rw["calmar"], "exposure_pct": rw["exp_pct"], "n_trades": rw["n_trades"],
                        "win_pct": rw["win_pct"], "payoff": rw["pl_ratio"], "avg_hold_d": np.nan,
                        "ex_top1_pct": np.nan, "ex_top2_pct": np.nan, "ex_top3_pct": np.nan,
                    })
                print(f"  IB6_V2 {sw_name:18s} {exm:11s} {cbps:3d}bps | IS={res_w['IS_21_24']['tot_pct']:+6.1f}% OOS={res_w['OOS_25_26']['tot_pct']:+6.1f}% 5Y={res_w['Full_5Y']['tot_pct']:+6.1f}% (MDD={res_w['Full_5Y']['mdd_pct']:5.1f}%,C={res_w['Full_5Y']['calmar']:4.2f})", flush=True)

    del feat_bj, ex_bj, p1_s, valve_bj, sc_bj, sw_bj, exec_bj, cands_bj, a2_vp
    gc.collect()

    # 4) Router85_Plus_IB6V2_15 Portfolio Blend (3-slot fl=65 + IB6_V2 Trail_15pct 80bps)
    for v_lbl, v_gate, bj_key in [
        ("v2_fusion_p1_a2", fus_gt05, "v2_fusion_ma10_esc"),
        ("v2_m2_binary_full", m2_full, "v2_m2_ma10_esc"),
    ]:
        for sl in (3, 1):
            for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275), (120, 0.00575, 0.00625)]:
                sim_main = simulate_portfolio_v2(
                    mkt, top_r, mat_r, v_gate, n_slots=sl,
                    exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0,
                    buy_cost=bc, sell_cost=sc, exit_params=dict(E7_CHAMPION_DEFAULTS),
                    valve_cash_exit=True, valve_off_confirm_days=1,
                )
                comb = _comb_85_15_by_date(sim_main, dates, bj_navs[bj_key])
                _rec("V21_Combined_85_15", v_lbl, "Router85_Plus_IB6V2_15", sl, 65.0, cbps, comb, em="E7+IB6V2_Trail15")

    del top_r, mat_r, bj_navs, mkt
    gc.collect()

    # 5) Load OOS 2025-2026 CNINFO Shield A/B computed in isolated subprocess
    cninfo_ab_p = f"{CACHE_DIR}/oos_cninfo_ab_v21.json"
    assert os.path.exists(cninfo_ab_p), "Run --oos-cninfo-ab before --backtest!"
    cninfo_ab = json.load(open(cninfo_ab_p, encoding="utf-8"))

    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(f"{OUT_DIR}/v21_final_backtest_summary.csv", index=False, encoding="utf-8-sig")

    trunc_proof = json.load(open(f"{CACHE_DIR}/trunc_20241231_v21_proof.json", encoding="utf-8"))
    pit_u_proof = json.load(open(f"{CACHE_DIR}/trunc_20241231_pit_star_u_proof.json", encoding="utf-8"))

    # Select winning primary valve on 3-slot fl=65 across Guard/IS/OOS positivity & 5Y Sharpe
    p3_rows = [r for r in plateau_rows if r["slots"] == 3 and r["fl"] == 65.0 and r["valve"] in ("v2_fusion_p1_a2", "v2_m2_binary_full")]
    winner_valve = max(p3_rows, key=lambda r: (1 if r["all_3_eras_pos"] else 0, r["5Y_Sharpe"], r["5Y_21_26_pct"]))["valve"]

    audit_json = {
        "version": "InstBeta_V2.1_Final",
        "primary_config": {
            "strategy": "Regime_Router_V21",
            "primary_slots": 3,
            "entry_floor": 65.0,
            "plateau_points_tested": [63.0, 65.0, 67.0],
            "winning_primary_valve": winner_valve,
            "robust_control_valve": "v2_m2_binary_full",
            "ib6_satellite": "astock2 ib6_v2_engine.py (sw_a2_ma10_esc / sw_fus_ma10_esc + Trail_15pct + f5_bj_amt_share escape radar)",
        },
        "truncation_2024_12_31_proof": trunc_proof,
        "pit_unprofitable_star_audit": pit_u_proof,
        "plateau_and_valve_comparison": plateau_rows,
        "ib6_v2_satellite_summary": ib6_v2_summary,
        "oos_2025_2026_cninfo_ab": cninfo_ab,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{OUT_DIR}/v21_plateau_and_trunc_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_json, f, ensure_ascii=False, indent=2)

    meta_out = dict(SCORECARD_METADATA_V21)
    meta_out["empirical_primary_valve_selected"] = winner_valve
    meta_out["v21_plateau_summary_3slot"] = [r for r in plateau_rows if r["slots"] == 3]
    with open(f"{OUT_DIR}/inst_beta_scorecards_v21.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)

    check_mem("run_backtests_and_audit_v21")
    print(f"\n[STEP2-V21 COMPLETE] Winner valve={winner_valve} | Saved summary ({len(df_sum)} rows) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-chunk", type=int, default=None)
    ap.add_argument("--trunc-check", action="store_true")
    ap.add_argument("--oos-cninfo-ab", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--force-rescore", action="store_true")
    args = ap.parse_args()

    if args.score_chunk is not None:
        run_score_chunk(args.score_chunk, 4)
        return
    if args.trunc_check:
        run_trunc_check()
        return
    if args.oos_cninfo_ab:
        run_oos_cninfo_ab()
        return
    if args.backtest:
        run_backtests_and_audit()
        return

    meta = get_grid_meta()
    T_e, N = meta["T_e"], meta["N"]
    ready = (not args.force_rescore) and os.path.exists(SCORE_FLAG_V21) and all(
        os.path.exists(f"{V21_SCORE_DIR}/{sid}_mat.npy") and os.path.exists(f"{V21_SCORE_DIR}/{sid}_top30.npz")
        for sid in ALL_STRATS_WITH_ROUTER
    )
    if not ready:
        for sid in ALL_STRATS_WITH_ROUTER:
            mm = np.lib.format.open_memmap(f"{V21_SCORE_DIR}/{sid}_mat.npy", mode="w+", dtype=np.float32, shape=(T_e, N))
            del mm
        for ck in range(4):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--score-chunk", str(ck)], check=True)
        for sid in ALL_STRATS_WITH_ROUTER:
            all_c, all_s = [], []
            for ck in range(4):
                p = f"{V21_SCORE_DIR}/{sid}_chunk_{ck}.npz"
                z = np.load(p)
                cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
                for k in range(len(ptr) - 1):
                    all_c.append(cols[ptr[k]:ptr[k + 1]])
                    all_s.append(scs[ptr[k]:ptr[k + 1]])
                os.remove(p)
            ptr_full = np.zeros(len(all_c) + 1, dtype=np.int32)
            for idx_t, c in enumerate(all_c):
                ptr_full[idx_t + 1] = ptr_full[idx_t] + len(c)
            np.savez(
                f"{V21_SCORE_DIR}/{sid}_top30.npz",
                cols=np.concatenate(all_c).astype(np.int32) if ptr_full[-1] > 0 else np.empty(0, np.int32),
                scores=np.concatenate(all_s).astype(np.float32) if ptr_full[-1] > 0 else np.empty(0, np.float32),
                ptr=ptr_full,
            )
        with open(SCORE_FLAG_V21, "w") as f:
            f.write("v2.1_pit_u_plateau65_ok")

    subprocess.run([sys.executable, os.path.abspath(__file__), "--trunc-check"], check=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--oos-cninfo-ab"], check=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--backtest"], check=True)


if __name__ == "__main__":
    main()

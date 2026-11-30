#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_run_v2_backtest_and_audit.py
Full low-RSS (<1.5 GB per subprocess) InstBeta V2.0 historical scoring, 4-Stage Additive
Attribution backtest, 2024-12-31 truncation parity proof, 2025-2026 equal-density CNINFO
red-team A/B ablation, MacroValve v2_fusion_p1_a2 Guard_15_20 test, and >=60% SW3 Leader
Capture audit.

Outputs in p3_scorecards_v2/:
  - _cache/scores_v2/{IB1..IB6,Regime_Router}_mat.npy & _top30.npz
  - _cache/trunc_20241231_v2_scorecards_proof.json
  - v2_vs_v1_comparison.csv
  - v2_captured_subsector_leaders.csv
  - v2_ablation_audit.csv (consolidated with P1+P2 zero-mean ablation)

Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, gc, json, time, argparse, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

P3_DIR = os.path.dirname(os.path.abspath(__file__))
INST = os.path.dirname(os.path.dirname(P3_DIR))
W3_DIR = f"{INST}/astock_track/wave3_interactions_and_scorecards"
P2_DIR = f"{INST}/v2_upgrade/p2_exit_and_entry_floor"
sys.path.insert(0, P3_DIR)
sys.path.insert(0, W3_DIR)
sys.path.insert(0, P2_DIR)

from _common_v2 import (
    W2A_MMAP, W2B_MMAP, W3_CACHE, C1_FAC_DIR, W3_ALT_DIR, V2_ALT_DIR,
    CACHE_DIR, V2_SCORE_DIR, OUT_DIR, MON_DIR, get_grid_meta, check_mem, rss_mb,
)
from scorecards_v2 import STRAT_IDS_V2, score_day_all_strategies_v2, compute_router_day_v2
from step2_build_and_backtest_scorecards import ensure_all_daily_scores, build_router_candidates, build_regimes
from exit_engine_v2 import (
    MarketArraysV2, simulate_portfolio_v2, evaluate_all_eras, load_p1_valves,
    get_strategy_champion_cfg, E7_CHAMPION_DEFAULTS,
)

SCORE_FLAG_V2 = f"{V2_SCORE_DIR}/scores_v2_full_ready.flag"
ALL_STRATS_WITH_ROUTER = STRAT_IDS_V2 + ["Regime_Router"]


def _load_is_u_col(codes_2b: np.ndarray) -> np.ndarray:
    nm = json.load(open(f"{W3_CACHE}/stock_names_map.json", encoding="utf-8"))
    tf = pd.read_parquet(f"{MON_DIR}/today_20261127_features.parquet", columns=["c6", "name"])
    u_set = {k for k, v in nm.items() if "-U" in str(v)} | set(
        tf[tf["name"].astype(str).str.contains("-U")]["c6"].astype(str).str.zfill(6)
    )
    return np.array([str(c) in u_set for c in codes_2b], dtype=bool)


def _open_feature_handles(meta: dict, cutoff_t: int | None = None) -> dict:
    """Open strictly mmap'd read-only feature handles (optional truncation <= cutoff_t)."""
    i0 = meta["i0_2b"]
    T_e = meta["T_e"] if cutoff_t is None else (cutoff_t + 1)
    T_2b_end = i0 + T_e

    def _r(p, off=0):
        arr = np.load(p, mmap_mode="r")
        return arr[off:off + T_e]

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
        "is_unprof": _r(f"{CACHE_DIR}/is_unprofitable_pit.npy"),
        "hp": _r(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy"),
        "reg_tox": _r(f"{W3_ALT_DIR}/real_reg_tox_120d.npy"),
        "unlock20": _r(f"{W3_ALT_DIR}/f2_not_unlock_20d.npy"),
        "reduce60": _r(f"{W3_ALT_DIR}/f2_not_reduce_60d.npy"),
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
        # Wave 2B additions
        "w2b_pre_ep": _r(f"{W2B_MMAP}/factors/f5_pre_implied_ep.npy"),
        "w2b_sw3_prosp": _r(f"{W2B_MMAP}/factors/f6_sw3_prosperity_combo.npy"),
        "w2b_dbl_inf": _r(f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy"),
        "w2b_cfp_sw2": _r(f"{W2B_MMAP}/factors/f2_cfp_ttm_sw2_pct.npy"),
        "w2b_rev_ps": _r(f"{W2B_MMAP}/factors/f2_rev_vs_ps_scissors.npy"),
        # Wave 2C orthogonal alt additions
        "w2c_xq60": _r(f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy"),
        "w2c_con": _r(f"{V2_ALT_DIR}/f5_etf_all_concept_cnt_t1.npy"),
        "w2c_stketf": _r(f"{V2_ALT_DIR}/f5_stk_minus_pri_etf_60d_t1.npy"),
        "w2c_ir_br": _r(f"{V2_ALT_DIR}/f1_ir_breadth_in_sw2_20d.npy"),
        "w2c_np_strk": _r(f"{V2_ALT_DIR}/f1_np_accel_streak.npy"),
        "w2c_vix": _r(f"{V2_ALT_DIR}/f6_rd049_us_vix_x_tech.npy"),
        "w2c_bj_sh": _r(f"{V2_ALT_DIR}/f5_bj_amt_share_t1.npy"),
        "w2c_bj_lag5": _r(f"{V2_ALT_DIR}/f5_stk_vs_20cm_leader_lag_5d.npy"),
    }


def _build_day_vec(h: dict, meta: dict, is_u_col: np.ndarray, is_kcb: np.ndarray, is_cyb: np.ndarray, i20_idx: int, t: int, use_cninfo_gates: bool) -> dict:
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
        "is_u_pit": (h["is_unprof"][t] == 1) & is_u_col,
        "hold_pct_float": h["hp"][t],
        "f2_reg_tox_120d": h["reg_tox"][t],
        "f2_not_unlock_20d": h["unlock20"][t],
        "f2_not_reduce_60d": h["reduce60"][t],
        "f2_not_contract_60d": h["not_ctr"][t] if use_cninfo_gates else np.zeros(N, dtype=np.float32),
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
    is_u_col = _load_is_u_col(meta["codes_2b"])

    drv = meta["reg_df"]["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()

    h = _open_feature_handles(meta)
    mmaps = {
        sid: np.load(f"{V2_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r+")
        for sid in ALL_STRATS_WITH_ROUTER
    }
    top_chunk = {sid: [] for sid in ALL_STRATS_WITH_ROUTER}

    for t in range(t_start, t_end):
        v = _build_day_vec(h, meta, is_u_col, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
        cands, fulls = score_day_all_strategies_v2(v, top_k=30, use_cninfo_gates=False)
        rc_day, r_full = compute_router_day_v2(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in STRAT_IDS_V2:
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
        np.savez(f"{V2_SCORE_DIR}/{sid}_chunk_{chunk_idx}.npz", cols=cols_f, scores=sc_f, ptr=ptr, t_start=t_start, t_end=t_end)

    check_mem(f"score_v2 chunk_{chunk_idx} [{t_start}..{t_end})")
    print(f"[SCORE-V2 CHUNK {chunk_idx}] [{t_start}..{t_end}) done in {time.time()-t0:.1f}s", flush=True)


def run_trunc_check() -> None:
    """Verify exact 2024-12-31 physical truncation parity across all 6 scorecards + Router V2."""
    meta = get_grid_meta()
    dates = meta["dates_ev"]
    t_cut = int(np.searchsorted(dates, "2024-12-31"))
    assert str(dates[t_cut]) == "2024-12-31"
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))
    is_u_col = _load_is_u_col(meta["codes_2b"])
    drv = meta["reg_df"]["driver_regime"].iloc[:t_cut + 1].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].iloc[:t_cut + 1].fillna("DEFENSIVE_FLAT").to_numpy()

    h_trunc = _open_feature_handles(meta, cutoff_t=t_cut)
    sample_ts = list(range(max(0, t_cut - 29), t_cut + 1)) + [
        int(np.searchsorted(dates, d)) for d in ("2018-10-19", "2021-07-15", "2023-05-12", "2024-09-24")
    ]
    sample_ts = sorted(set(sample_ts))

    diffs = {sid: 0.0 for sid in ALL_STRATS_WITH_ROUTER}
    mmaps = {sid: np.load(f"{V2_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r") for sid in ALL_STRATS_WITH_ROUTER}
    for t in sample_ts:
        v = _build_day_vec(h_trunc, meta, is_u_col, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=False)
        _, fulls = score_day_all_strategies_v2(v, top_k=30, use_cninfo_gates=False)
        _, r_full = compute_router_day_v2(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in STRAT_IDS_V2:
            diffs[sid] = max(diffs[sid], float(np.max(np.abs(fulls[sid] - mmaps[sid][t]))))
        diffs["Regime_Router"] = max(diffs["Regime_Router"], float(np.max(np.abs(r_full - mmaps["Regime_Router"][t]))))

    max_all = max(diffs.values())
    assert max_all == 0.0, f"2024-12-31 truncation parity failed: {diffs}"
    proof = {
        "cutoff_date": "2024-12-31",
        "cutoff_t": t_cut,
        "checked_days": len(sample_ts),
        "max_abs_diff_all": max_all,
        "per_strategy_max_abs_diff": diffs,
        "status": "PASS",
    }
    with open(f"{CACHE_DIR}/trunc_20241231_v2_scorecards_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    check_mem("trunc_20241231_v2_scorecards")
    print(f"[TRUNC 2024-12-31 PASS] checked={len(sample_ts)} days, max_abs_diff={max_all:.6f}", flush=True)


def run_oos_cninfo_ab() -> None:
    """2025-2026 Equal-Density CNINFO Red-Team Notice Blacklist A/B Ablation on V2.0."""
    meta = get_grid_meta()
    T_e, N, dates = meta["T_e"], meta["N"], meta["dates_ev"]
    i25 = int(np.searchsorted(dates, "2025-01-02"))
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))
    is_u_col = _load_is_u_col(meta["codes_2b"])
    drv = meta["reg_df"]["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = meta["reg_df"]["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()
    h = _open_feature_handles(meta)

    cands_cn = {sid: [(np.empty(0, np.int32), np.empty(0, np.float32)) for _ in range(i25)] for sid in ALL_STRATS_WITH_ROUTER}
    mats_cn = {sid: np.full((T_e, N), -1e4, dtype=np.float32) for sid in ALL_STRATS_WITH_ROUTER}
    for t in range(i25, T_e):
        v = _build_day_vec(h, meta, is_u_col, is_kcb, is_cyb, i20_idx, t, use_cninfo_gates=True)
        cands, fulls = score_day_all_strategies_v2(v, top_k=30, use_cninfo_gates=True)
        rc_d, r_f = compute_router_day_v2(fulls, str(drv[t]), str(pace[t]), top_k=30)
        for sid in STRAT_IDS_V2:
            mats_cn[sid][t] = fulls[sid]
            cands_cn[sid].append(cands[sid])
        mats_cn["Regime_Router"][t] = r_f
        cands_cn["Regime_Router"].append(rc_d)
    del h
    gc.collect()

    act_v1 = build_regimes(meta)
    mkt = MarketArraysV2(meta)
    p1 = load_p1_valves(meta, act_v1)

    def _load_cands_nocn(sid):
        z = np.load(f"{V2_SCORE_DIR}/{sid}_top30.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        return [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_e)]

    rows = []
    for sid in ALL_STRATS_WITH_ROUTER:
        c_no = _load_cands_nocn(sid)
        m_no = np.load(f"{V2_SCORE_DIR}/{sid}_mat.npy", mmap_mode="r")
        cfg = get_strategy_champion_cfg(sid, 1, "V2_Valve_H")
        fl = 71.0 if sid == "Regime_Router" else cfg["min_score_entry"]
        bc, sc_c = (0.0060, 0.0065) if sid == "IB6_30cmPolicyRocket" else (0.00125, 0.00175)
        gate_oos = p1["gates_h"][sid].copy()
        gate_oos[:i25] = False

        for mode_lbl, c_u, m_u in [("Off_Baseline", c_no, m_no), ("On_CNINFO_RedTeam", cands_cn[sid], mats_cn[sid])]:
            sim = simulate_portfolio_v2(
                mkt, c_u, m_u, gate_oos, n_slots=1,
                exit_mode=cfg["exit_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                min_score_entry=fl, buy_cost=bc, sell_cost=sc_c,
                exit_params=cfg["exit_params"], valve_cash_exit=cfg["valve_cash_exit"],
                valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
            )
            ev = evaluate_all_eras(sim, mkt, 1, eras=[("OOS_25_26", "2025-01-02", "2026-11-26")])["OOS_25_26"]
            rows.append({"strategy": sid, "cninfo_gate": mode_lbl, **ev})
            print(f"  [OOS CNINFO AB] {sid:21s} {mode_lbl:18s} | OOS={ev['tot_ret_pct']:+6.1f}% MDD={ev['mdd_pct']:5.1f}% Sh={ev['sharpe']:4.2f} Win={ev['win_pct']:4.1f}% n={ev['n_trades']}", flush=True)
        del m_no

    pd.DataFrame(rows).to_csv(f"{CACHE_DIR}/oos_cninfo_ab_v2.csv", index=False, encoding="utf-8-sig")
    check_mem("oos_cninfo_ab_v2")


def _load_top30(npz_path: str, T_e: int) -> list[tuple[np.ndarray, np.ndarray]]:
    z = np.load(npz_path)
    cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
    return [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(T_e)]


def _comb_85_15(s_main: dict, s_bj: dict) -> dict:
    nm_d = np.zeros_like(s_main["nav"])
    nm_d[1:] = s_main["nav"][1:] / s_main["nav"][:-1] - 1.0
    nb_d = np.zeros_like(s_bj["nav"])
    nb_d[1:] = s_bj["nav"][1:] / s_bj["nav"][:-1] - 1.0
    bj_on = (s_bj["active_days"] > 0)
    comb_d = np.where(bj_on, 0.85 * nm_d + 0.15 * nb_d, nm_d)
    return {"nav": np.cumprod(1.0 + comb_d), "active_days": np.maximum(s_main["active_days"], s_bj["active_days"]), "trades": s_main["trades"]}


def run_backtests_and_audit() -> None:
    t0 = time.time()
    meta = get_grid_meta()
    T_e, N, dates = meta["T_e"], meta["N"], meta["dates_ev"]
    i21 = int(np.searchsorted(dates, "2021-01-04"))

    top_v1, mat_v1 = ensure_all_daily_scores(meta)
    r_cands_v1, r_mat_v1 = build_router_candidates(top_v1, mat_v1, meta)
    act_v1 = build_regimes(meta)
    mkt = MarketArraysV2(meta)
    p1 = load_p1_valves(meta, act_v1)

    # Load astock2 v2_fusion_p1_a2 macro valve for Guard_15_20 verification
    a2_vp = pd.read_parquet(f"{INST}/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet")
    a2_m = pd.DataFrame({"date": dates}).merge(a2_vp[["date", "v2_fusion_p1_a2"]], on="date", how="left")
    fus_a2 = (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)

    # Load V2 top30 + scores_v2 mmaps
    top_v2 = {sid: _load_top30(f"{V2_SCORE_DIR}/{sid}_top30.npz", T_e) for sid in ALL_STRATS_WITH_ROUTER}
    mat_v2 = {sid: f"{V2_SCORE_DIR}/{sid}_mat.npy" for sid in ALL_STRATS_WITH_ROUTER}

    v1_exit_cfg = {
        "Regime_Router": ("Hyst_Swap_15", {}, [-0.03, 0.06]),
        "IB1_PolicySurge": ("Fixed_20d", {}, [-0.03, 0.05]),
        "IB2_MainTrend": ("MA20_1d", {}, [-0.03, 0.06]),
        "IB3_SubBetaRotation": ("Regime_Defense", {}, [-0.03, 0.06]),
        "IB4_USMappingScissor": ("Trail_12pct", {}, [-0.03, 0.06]),
        "IB5_SlowBullQuality": ("Regime_Defense", {}, [-0.03, 0.05]),
        "IB6_30cmPolicyRocket": ("MA10_1d", {}, [-0.03, 0.08]),
    }

    rows = []
    router_v2_1sl_trades = None
    router_v2_3sl_trades = None
    all_v2_1sl_trades = []

    def _add_rows(stage: str, infra: str, strat: str, sl: int, em: str, fl: float, gap: tuple, cbps: int, sim_obj: dict):
        ev = evaluate_all_eras(sim_obj, mkt, sl)
        for era_k, md in ev.items():
            rows.append({
                "stage": stage, "infra": infra, "strategy": strat, "slots": sl,
                "exit_mode": em, "min_score_entry": fl, "gap_lo": gap[0], "gap_hi": gap[1],
                "cost_rt_bps": cbps, "era": era_k, **md,
            })

    # 1) 4-Stage Additive Attribution per Strategy (Stage0 V1 -> Stage1 +P1 -> Stage2 +P2 -> Stage3 +P3 V2.0)
    print("\n=== 4-STAGE ADDITIVE ATTRIBUTION (V1 -> +P1 -> +P2 -> +P3 V2.0) ===", flush=True)
    for sid in ALL_STRATS_WITH_ROUTER:
        m_v1 = np.load(r_mat_v1 if sid == "Regime_Router" else mat_v1[sid], mmap_mode="r")
        c_v1 = r_cands_v1 if sid == "Regime_Router" else top_v1[sid]
        m_v2 = np.load(mat_v2[sid], mmap_mode="r")
        c_v2 = top_v2[sid]

        v1_em, v1_ep, v1_gap = v1_exit_cfg[sid]
        bc_base, sc_base = (0.0060, 0.0065) if sid == "IB6_30cmPolicyRocket" else (0.00125, 0.00175)
        cbps_base = 125 if sid == "IB6_30cmPolicyRocket" else 30

        for sl in (1, 3):
            cfg2 = get_strategy_champion_cfg(sid, sl, "V2_Valve_H")
            fl2_v1 = cfg2["min_score_entry"]
            fl2_v2 = 71.0 if sid == "Regime_Router" else cfg2["min_score_entry"]

            # Stage 0: V1.0 Baseline
            s0 = simulate_portfolio_v2(
                mkt, c_v1, m_v1, act_v1[sid], n_slots=sl, exit_mode=v1_em,
                gap_lo=v1_gap[0], gap_hi=v1_gap[1], min_score_entry=10.0,
                buy_cost=bc_base, sell_cost=sc_base, exit_params=v1_ep, valve_cash_exit=False,
            )
            _add_rows("Stage0_V1_Baseline", "V1_Orig_Valve+V1_Exit", sid, sl, v1_em, 10.0, tuple(v1_gap), cbps_base, s0)

            # Stage 1: +V2-P1 Valve_H (keeps V1 scorecards + V1 exits)
            s1 = simulate_portfolio_v2(
                mkt, c_v1, m_v1, p1["gates_h"][sid], n_slots=sl, exit_mode=v1_em,
                gap_lo=v1_gap[0], gap_hi=v1_gap[1], min_score_entry=10.0,
                buy_cost=bc_base, sell_cost=sc_base, exit_params=v1_ep, valve_cash_exit=True,
                valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
            )
            _add_rows("Stage1_+V2_P1_Valve", "V2_Valve_H_Cash1d+V1_Exit", sid, sl, v1_em, 10.0, tuple(v1_gap), cbps_base, s1)

            # Stage 2: +V2-P2 Exit & Floor (V1 scorecards + V2_Valve_H + P2 Exit)
            s2 = simulate_portfolio_v2(
                mkt, c_v1, m_v1, p1["gates_h"][sid], n_slots=sl, exit_mode=cfg2["exit_mode"],
                gap_lo=cfg2["gap_lo"], gap_hi=cfg2["gap_hi"], min_score_entry=fl2_v1,
                buy_cost=bc_base, sell_cost=sc_base, exit_params=cfg2["exit_params"],
                valve_cash_exit=cfg2["valve_cash_exit"], valve_off_confirm_days=1,
                board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
            )
            _add_rows("Stage2_+V2_P2_Exit", "V2_Valve_H_Cash1d+P2_E7", sid, sl, cfg2["exit_mode"], fl2_v1, (cfg2["gap_lo"], cfg2["gap_hi"]), cbps_base, s2)

            # Stage 3: +V2-P3 InstBeta V2.0 Full Fusion (30bps / 125bps BJ)
            s3 = simulate_portfolio_v2(
                mkt, c_v2, m_v2, p1["gates_h"][sid], n_slots=sl, exit_mode=cfg2["exit_mode"],
                gap_lo=cfg2["gap_lo"], gap_hi=cfg2["gap_hi"], min_score_entry=fl2_v2,
                buy_cost=bc_base, sell_cost=sc_base, exit_params=cfg2["exit_params"],
                valve_cash_exit=cfg2["valve_cash_exit"], valve_off_confirm_days=1,
                board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
            )
            _add_rows("Stage3_V2.0_FullFusion", "V2_Valve_H_Cash1d+P2_E7", sid, sl, cfg2["exit_mode"], fl2_v2, (cfg2["gap_lo"], cfg2["gap_hi"]), cbps_base, s3)

            if sl == 1 and sid != "Regime_Router" and not s3["trades"].empty:
                tdf = s3["trades"].copy()
                tdf["strategy"] = sid
                all_v2_1sl_trades.append(tdf)
            if sid == "Regime_Router" and sl == 1:
                router_v2_1sl_trades = s3["trades"].copy()
                router_v2_1sl_trades["strategy"] = "Regime_Router_1sl"
            if sid == "Regime_Router" and sl == 3:
                router_v2_3sl_trades = s3["trades"].copy()
                router_v2_3sl_trades["strategy"] = "Regime_Router_3sl"

            # Print summary
            def _f5(sim_o):
                return evaluate_all_eras(sim_o, mkt, sl, eras=[("5Y_21_26", "2021-01-04", "2026-11-26")])["5Y_21_26"]
            m0, m1, m2, m3 = _f5(s0), _f5(s1), _f5(s2), _f5(s3)
            print(f"  {sid:20s} {sl}sl | S0={m0['tot_ret_pct']:+7.1f}% -> S1={m1['tot_ret_pct']:+7.1f}% -> S2={m2['tot_ret_pct']:+7.1f}% -> S3_V2={m3['tot_ret_pct']:+7.1f}% (MDD={m3['mdd_pct']:5.1f}% Sh={m3['sharpe']:4.2f} ex2={m3['ex_top2_trade_comp_pct']:+6.1f}%)", flush=True)

            # Stress tests: 50bps RT for non-BJ, 30bps normal for BJ
            if sid != "IB6_30cmPolicyRocket":
                s3_50 = simulate_portfolio_v2(
                    mkt, c_v2, m_v2, p1["gates_h"][sid], n_slots=sl, exit_mode=cfg2["exit_mode"],
                    gap_lo=cfg2["gap_lo"], gap_hi=cfg2["gap_hi"], min_score_entry=fl2_v2,
                    buy_cost=0.00225, sell_cost=0.00275, exit_params=cfg2["exit_params"],
                    valve_cash_exit=cfg2["valve_cash_exit"], valve_off_confirm_days=1,
                    board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                )
                _add_rows("Stage3_Stress50bps", "V2_Valve_H_Cash1d+P2_E7", sid, sl, cfg2["exit_mode"], fl2_v2, (cfg2["gap_lo"], cfg2["gap_hi"]), 50, s3_50)
            else:
                s3_30 = simulate_portfolio_v2(
                    mkt, c_v2, m_v2, p1["gates_h"][sid], n_slots=sl, exit_mode=cfg2["exit_mode"],
                    gap_lo=cfg2["gap_lo"], gap_hi=cfg2["gap_hi"], min_score_entry=fl2_v2,
                    buy_cost=0.00125, sell_cost=0.00175, exit_params=cfg2["exit_params"],
                    valve_cash_exit=cfg2["valve_cash_exit"], valve_off_confirm_days=1,
                    board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
                )
                _add_rows("Stage3_Base30bps_BJ", "V2_Valve_H_Cash1d+P2_E7", sid, sl, cfg2["exit_mode"], fl2_v2, (cfg2["gap_lo"], cfg2["gap_hi"]), 30, s3_30)

        del m_v1, m_v2

    # 2) Special Variants: DynTier, Router85_Plus_IB6_15 (V0 vs V2), and MacroValve v2_fusion_p1_a2 (Guard_15_20 check!)
    r_m1 = np.load(r_mat_v1, mmap_mode="r"); r_m2 = np.load(mat_v2["Regime_Router"], mmap_mode="r")
    m5_v1 = np.load(mat_v1["IB5_SlowBullQuality"], mmap_mode="r"); m5_v2 = np.load(mat_v2["IB5_SlowBullQuality"], mmap_mode="r")
    b_m1 = np.load(mat_v1["IB6_30cmPolicyRocket"], mmap_mode="r"); b_m2 = np.load(mat_v2["IB6_30cmPolicyRocket"], mmap_mode="r")

    # 2a) DynTier 3-slot on Regime_Router V2 vs V1(P1+P2)
    s_dyn_s2 = simulate_portfolio_v2(
        mkt, r_cands_v1, r_m1, p1["gates_h"]["Regime_Router"], n_slots=3, exit_mode="E7_Hybrid_Champion",
        gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0, buy_cost=0.00125, sell_cost=0.00175,
        exit_params=dict(E7_CHAMPION_DEFAULTS), valve_cash_exit=True, valve_off_confirm_days=1,
        tier_t=p1["valve_h_tier"], tier1_cands=top_v1["IB5_SlowBullQuality"], tier1_smat=m5_v1,
        board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
    )
    _add_rows("Stage2_+V2_P2_Exit_DynTier", "V2_Valve_H_DynTier+P2_E7", "Regime_Router", 3, "E7_Hybrid_Champion_DynTier", 65.0, (-0.03, 0.04), 30, s_dyn_s2)

    s_dyn_s3 = simulate_portfolio_v2(
        mkt, top_v2["Regime_Router"], r_m2, p1["gates_h"]["Regime_Router"], n_slots=3, exit_mode="E7_Hybrid_Champion",
        gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0, buy_cost=0.00125, sell_cost=0.00175,
        exit_params=dict(E7_CHAMPION_DEFAULTS), valve_cash_exit=True, valve_off_confirm_days=1,
        tier_t=p1["valve_h_tier"], tier1_cands=top_v2["IB5_SlowBullQuality"], tier1_smat=m5_v2,
        board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
    )
    _add_rows("Stage3_V2.0_DynTier", "V2_Valve_H_DynTier+P2_E7", "Regime_Router", 3, "E7_Hybrid_Champion_DynTier", 71.0, (-0.03, 0.04), 30, s_dyn_s3)

    # 2b) Router85_Plus_IB6_15 (Stage 0 vs Stage 2 vs Stage 3 at 30/50 + 125bps BJ)
    for sl in (1, 3):
        # Stage 0
        s0_r = simulate_portfolio_v2(mkt, r_cands_v1, r_m1, act_v1["Regime_Router"], n_slots=sl, exit_mode="Hyst_Swap_15", gap_lo=-0.03, gap_hi=0.06, min_score_entry=10.0, buy_cost=0.00125, sell_cost=0.00175, valve_cash_exit=False)
        s0_b = simulate_portfolio_v2(mkt, top_v1["IB6_30cmPolicyRocket"], b_m1, act_v1["IB6_30cmPolicyRocket"], n_slots=sl, exit_mode="MA10_1d", gap_lo=-0.03, gap_hi=0.08, min_score_entry=10.0, buy_cost=0.0060, sell_cost=0.0065, valve_cash_exit=False)
        _add_rows("Stage0_V1_Baseline", "V1_Orig_Valve+V1_Exit", "Router85_Plus_IB6_15", sl, "Hyst15+MA10_1d", 10.0, (-0.03, 0.06), 30, _comb_85_15(s0_r, s0_b))

        # Stage 3 V2.0 (30bps/125bps & 50bps/125bps)
        for cb_m, bc_m, sc_m in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
            s3_r = simulate_portfolio_v2(mkt, top_v2["Regime_Router"], r_m2, p1["gates_h"]["Regime_Router"], n_slots=sl, exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0, buy_cost=bc_m, sell_cost=sc_m, exit_params=dict(E7_CHAMPION_DEFAULTS), valve_cash_exit=True, valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
            s3_b = simulate_portfolio_v2(mkt, top_v2["IB6_30cmPolicyRocket"], b_m2, p1["gates_h"]["IB6_30cmPolicyRocket"], n_slots=sl, exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=78.0, buy_cost=0.0060, sell_cost=0.0065, exit_params=dict(E7_CHAMPION_DEFAULTS), valve_cash_exit=True, valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"])
            _add_rows("Stage3_V2.0_FullFusion" if cb_m == 30 else "Stage3_Stress50bps", "V2_Valve_H_Cash1d+P2_E7", "Router85_Plus_IB6_15", sl, "E7_Hybrid_Champion", 71.0, (-0.03, 0.04), cb_m, _comb_85_15(s3_r, s3_b))

    # 2c) Stage 3B: MacroValve v2_fusion_p1_a2 (astock2 macro + P1 valve intersection -> verify Guard_15_20!)
    for sl in (1, 3):
        sa2 = simulate_portfolio_v2(
            mkt, top_v2["Regime_Router"], r_m2, p1["gates_h"]["Regime_Router"] & fus_a2, n_slots=sl,
            exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=71.0,
            buy_cost=0.00125, sell_cost=0.00175, exit_params=dict(E7_CHAMPION_DEFAULTS),
            valve_cash_exit=True, valve_off_confirm_days=1, board_gates=p1["board_gates"], stock_board_id=p1["stock_board_id"],
        )
        _add_rows("Stage3B_MacroValve_P1A2", "v2_fusion_p1_a2+P2_E7", "Regime_Router", sl, "E7_Hybrid_Champion", 71.0, (-0.03, 0.04), 30, sa2)
        ea2 = evaluate_all_eras(sa2, mkt, sl)
        print(f"  [MacroValve v2_fusion_p1_a2] Router {sl}sl | 5Y={ea2['5Y_21_26']['tot_ret_pct']:+6.1f}% MDD={ea2['5Y_21_26']['mdd_pct']:5.1f}% Sh={ea2['5Y_21_26']['sharpe']:4.2f} | Guard_15_20={ea2['Guard_15_20']['tot_ret_pct']:+6.1f}% (MDD={ea2['Guard_15_20']['mdd_pct']:5.1f}% Sh={ea2['Guard_15_20']['sharpe']:4.2f})", flush=True)

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(f"{OUT_DIR}/v2_vs_v1_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"[SAVED] v2_vs_v1_comparison.csv ({len(df_comp)} rows)", flush=True)

    # 3) >=60% SW3 Subsector #1 Leader Capture Audit & CSV
    lr_df = pd.read_csv(f"{W3_DIR}/subsector_60pct_leaders_recall_2021_2026.csv")
    c_map = {str(c): j for j, c in enumerate(meta["codes_2b"])}
    d_map = {str(d): t for t, d in enumerate(dates)}
    true_waves = [
        (c_map[str(r["code"]).zfill(6)], d_map[str(r["wave_start_date"])], r)
        for _, r in lr_df.iterrows()
        if str(r["code"]).zfill(6) in c_map and str(r["wave_start_date"]) in d_map
    ]

    def _calc_recall(top_d: dict, k_cut: int) -> int:
        hits = {}
        for s in STRAT_IDS_V2:
            cl = top_d[s]
            for t in range(i21, T_e):
                for cj in cl[t][0][:k_cut]:
                    hits.setdefault(int(cj), []).append(t)
        return sum(1 for j, tw, _ in true_waves if any(tw - 5 <= st <= tw + 35 for st in hits.get(j, [])))

    v1_top3 = _calc_recall(top_v1, 3); v2_top3 = _calc_recall(top_v2, 3)
    v1_top5 = _calc_recall(top_v1, 5); v2_top5 = _calc_recall(top_v2, 5)

    # Actual bought waves across V2 Regime_Router + standalone V2 strategies
    bought_all = pd.concat([router_v2_1sl_trades, router_v2_3sl_trades] + all_v2_1sl_trades, ignore_index=True)
    bought_all = bought_all[bought_all["entry_t"] >= i21].copy()
    bought_map = {}
    for _, tr in bought_all.iterrows():
        bought_map.setdefault(int(tr["j"]), []).append(int(tr["entry_t"]))
    v2_bought = sum(1 for j, tw, _ in true_waves if any(tw - 5 <= et <= tw + 35 for et in bought_map.get(j, [])))

    # Union signal top-3 OR bought
    hits_u = {}
    for s in STRAT_IDS_V2:
        cl = top_v2[s]
        for t in range(i21, T_e):
            for cj in cl[t][0][:3]:
                hits_u.setdefault(int(cj), []).append(t)
    for j, ets in bought_map.items():
        hits_u.setdefault(j, []).extend(ets)
    v2_comb = sum(1 for j, tw, _ in true_waves if any(tw - 5 <= st <= tw + 35 for st in hits_u.get(j, [])))

    print(f"[LEADER-RECALL >=60% SW3] V1 Top3={v1_top3}/{len(true_waves)} ({v1_top3/len(true_waves)*100:.1f}%) -> V2 Top3={v2_top3}/{len(true_waves)} ({v2_top3/len(true_waves)*100:.1f}%) | V1 Top5={v1_top5} -> V2 Top5={v2_top5} ({v2_top5/len(true_waves)*100:.1f}%) | V2 Bought={v2_bought} | V2 Combined={v2_comb}/{len(true_waves)} ({v2_comb/len(true_waves)*100:.1f}%)", flush=True)

    # Build captured trade catalog (all V2 Regime_Router & V2 standalone trades >= +18% in 2021-2026)
    nm_map = json.load(open(f"{W3_CACHE}/stock_names_map.json", encoding="utf-8"))
    sw = pd.read_parquet(f"{INST}/data_patches/sw_2021_pit_clean.parquet", columns=["code", "sw3"])
    sw["c6"] = sw["code"].astype(str).str[-6:]
    sw3_map = sw.drop_duplicates("c6", keep="last").set_index("c6")["sw3"].to_dict()

    cap_rows = []
    # Summary rows first
    cap_rows.append({
        "row_type": "RECALL_SUMMARY", "strategy": "V1_Baseline", "c6": "SUMMARY",
        "name": f"Top3={v1_top3}/{len(true_waves)} ({v1_top3/len(true_waves)*100:.1f}%)",
        "sw3": f"Top5={v1_top5}/{len(true_waves)} ({v1_top5/len(true_waves)*100:.1f}%)",
        "entry_date": "2021-01-04", "exit_date": "2026-11-26", "hold_days": 0,
        "net_ret_pct": round(v1_top3 / len(true_waves) * 100.0, 2), "exit_reason": "Top3_Signal_Recall",
    })
    cap_rows.append({
        "row_type": "RECALL_SUMMARY", "strategy": "V2_FullFusion", "c6": "SUMMARY",
        "name": f"Top3={v2_top3}/{len(true_waves)} ({v2_top3/len(true_waves)*100:.1f}%)",
        "sw3": f"Top5={v2_top5}/{len(true_waves)} ({v2_top5/len(true_waves)*100:.1f}%)|Bought={v2_bought}|Comb={v2_comb}",
        "entry_date": "2021-01-04", "exit_date": "2026-11-26", "hold_days": 0,
        "net_ret_pct": round(v2_top3 / len(true_waves) * 100.0, 2), "exit_reason": "Top3_Signal_Recall",
    })

    big_tr = bought_all[bought_all["ret"] >= 0.18].sort_values("ret", ascending=False)
    for _, tr in big_tr.iterrows():
        j = int(tr["j"])
        c6 = str(meta["codes_2b"][j]).zfill(6)
        cap_rows.append({
            "row_type": "CAPTURED_LEADER_TRADE",
            "strategy": str(tr["strategy"]),
            "c6": c6,
            "name": nm_map.get(c6, c6),
            "sw3": sw3_map.get(c6, ""),
            "entry_date": str(dates[int(tr["entry_t"])]),
            "exit_date": str(dates[int(tr["exit_t"])]),
            "hold_days": int(tr["hold_days"]),
            "net_ret_pct": round(float(tr["ret"]) * 100.0, 2),
            "exit_reason": str(tr["reason"]),
        })
    pd.DataFrame(cap_rows).to_csv(f"{OUT_DIR}/v2_captured_subsector_leaders.csv", index=False, encoding="utf-8-sig")
    print(f"[SAVED] v2_captured_subsector_leaders.csv ({len(cap_rows)} rows, {len(big_tr)} trades >= +18%)", flush=True)

    # 4) Consolidate v2_ablation_audit.csv cleanly (keep V2_Infra rows + append clean P1+P2 zero-mean ablation!)
    p_orig = f"{OUT_DIR}/v2_ablation_audit.csv"
    p_zm = f"{CACHE_DIR}/v2_p1p2_clean_ablation_v2.csv"
    if os.path.exists(p_orig) and os.path.exists(p_zm):
        d1 = pd.read_csv(p_orig)
        d1 = d1[d1.get("infra", pd.Series([""]*len(d1))) != "P1_P2_ZeroMean_Clean"].copy()
        d1["ablation_stage"] = "Stage_Initial_SingleDomain"
        d2 = pd.read_csv(p_zm)
        d2_norm = pd.DataFrame({
            "variant": "P1P2_ZM_" + d2["factor"].astype(str),
            "infra": "P1_P2_ZeroMean_Clean",
            "strategy": d2["strategy"],
            "exit_mode": "P2_Champion",
            "5Y_cagr": d2["5Y_tot"],
            "5Y_mdd": d2["MDD"],
            "5Y_sharpe": d2["Sharpe"],
            "5Y_calmar": d2["d5Y"],
            "5Y_win": d2["dSh"],
            "5Y_n": np.nan,
            "IS_cagr": d2["dIS"],
            "IS_mdd": np.nan,
            "IS_sharpe": np.nan,
            "OOS_cagr": d2["dOOS"],
            "OOS_mdd": np.nan,
            "OOS_sharpe": np.nan,
            "ex_top2_5Y": d2["ex2"],
            "ablation_stage": "P1_P2_ZeroMean_Clean",
        })
        pd.concat([d1, d2_norm], ignore_index=True).to_csv(p_orig, index=False, encoding="utf-8-sig")
        print(f"[SAVED] consolidated v2_ablation_audit.csv ({len(d1) + len(d2_norm)} rows)", flush=True)

    check_mem("run_backtests_and_audit")
    print(f"[STEP3 COMPLETE] Elapsed {time.time()-t0:.1f}s", flush=True)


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
    ready = (not args.force_rescore) and os.path.exists(SCORE_FLAG_V2) and all(
        os.path.exists(f"{V2_SCORE_DIR}/{sid}_mat.npy") and os.path.exists(f"{V2_SCORE_DIR}/{sid}_top30.npz")
        for sid in ALL_STRATS_WITH_ROUTER
    )
    if not ready:
        for sid in ALL_STRATS_WITH_ROUTER:
            mm = np.lib.format.open_memmap(f"{V2_SCORE_DIR}/{sid}_mat.npy", mode="w+", dtype=np.float32, shape=(T_e, N))
            del mm
        for ck in range(4):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--score-chunk", str(ck)], check=True)
        for sid in ALL_STRATS_WITH_ROUTER:
            all_c, all_s = [], []
            for ck in range(4):
                p = f"{V2_SCORE_DIR}/{sid}_chunk_{ck}.npz"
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
                f"{V2_SCORE_DIR}/{sid}_top30.npz",
                cols=np.concatenate(all_c).astype(np.int32) if ptr_full[-1] > 0 else np.empty(0, np.int32),
                scores=np.concatenate(all_s).astype(np.float32) if ptr_full[-1] > 0 else np.empty(0, np.float32),
                ptr=ptr_full,
            )
        with open(SCORE_FLAG_V2, "w") as f:
            f.write("v2.0_full_fusion_ok")

    subprocess.run([sys.executable, os.path.abspath(__file__), "--trunc-check"], check=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--oos-cninfo-ab"], check=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--backtest"], check=True)


if __name__ == "__main__":
    main()

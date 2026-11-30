#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_build_and_backtest_scorecards.py
Chunked low-RSS (<1.6 GB) daily scoring (use_cninfo_gates=False for uniform 2015-2026 density),
strict open-only execution backtests (asymmetric 5bps stamp duty: 12.5/17.5 bps = 30bps RT,
50bps RT stress, plus 60bps one-way = 125bps RT 30cm BSE stress), and standalone
2025-2026 Equal-Density CNINFO Red-Team A/B Ablation!
Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, gc, json, time, subprocess
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import (
    W2A_MMAP, W2B_MMAP, OUT_DIR, CACHE_DIR, C1_FAC_DIR,
    get_grid_meta, check_mem, rss_mb
)
from backtest_engine import MarketArrays, simulate_portfolio, compute_era_metrics
from scorecard_definitions import STRAT_IDS, SCORECARD_METADATA, score_day_all_strategies

ALT_FAC_DIR = f"{CACHE_DIR}/alt_factors"
SCORE_DIR = f"{CACHE_DIR}/scores"
os.makedirs(SCORE_DIR, exist_ok=True)
SCORE_FLAG = f"{SCORE_DIR}/scores_v2_nocninfo.flag"


def _score_chunk(chunk_idx: int, n_chunks: int = 4, use_cninfo_gates: bool = False, s_min: int | None = None, s_max: int | None = None) -> None:
    """Score a contiguous date slice [t0..t1) in an isolated process so peak RSS < 1.3 GB."""
    meta = get_grid_meta()
    T_e, N = meta["T_e"], meta["N"]
    i0 = meta["i0_2b"]
    dates_ev = meta["dates_ev"]
    tickers_2b = meta["tickers_2b"]
    map_2a_to_2b = meta["map_2a_to_2b"]

    if s_min is not None and s_max is not None:
        t_start, t_end = s_min, s_max
        out_tag = "oos_cninfo_ab"
    else:
        step = (T_e + n_chunks - 1) // n_chunks
        t_start = chunk_idx * step
        t_end = min(T_e, (chunk_idx + 1) * step)
        out_tag = f"chunk_{chunk_idx}"

    trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:]
    is_st = np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:]
    bt = np.load(f"{W2B_MMAP}/raw/board_type.npy")
    is_bj = (bt == 2)
    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers_2b])
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers_2b])
    i20_idx = int(np.searchsorted(dates_ev, "2020-08-24"))

    ldays = np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0:]
    fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:]
    amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:]
    amt20_60 = np.load(f"{CACHE_DIR}/amt20_60_ratio.npy", mmap_mode="r")
    amt_spk = np.load(f"{CACHE_DIR}/amt_spike_t0.npy", mmap_mode="r")
    zt_5d = np.load(f"{CACHE_DIR}/zt_cnt_5d.npy", mmap_mode="r")
    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:]
    r5d = np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:]
    r20d = np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:]
    r20_pre = np.load(f"{CACHE_DIR}/ret_20d_pre.npy", mmap_mode="r")
    ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]
    ma20 = np.load(f"{CACHE_DIR}/ma_20.npy", mmap_mode="r")
    ma60 = np.load(f"{CACHE_DIR}/ma_60.npy", mmap_mode="r")

    hp = np.load(f"{C1_FAC_DIR}/f6_fund_hold_pct_float.npy", mmap_mode="r")
    reg_tox = np.load(f"{ALT_FAC_DIR}/real_reg_tox_120d.npy", mmap_mode="r")
    unlock20 = np.load(f"{ALT_FAC_DIR}/f2_not_unlock_20d.npy", mmap_mode="r")
    reduce60 = np.load(f"{ALT_FAC_DIR}/f2_not_reduce_60d.npy", mmap_mode="r")
    not_ctr = np.load(f"{ALT_FAC_DIR}/f2_not_contract_60d.npy", mmap_mode="r")
    ir_prosp = np.load(f"{ALT_FAC_DIR}/f1_ir_prosperity_score_60d.npy", mmap_mode="r")
    lhb60 = np.load(f"{ALT_FAC_DIR}/f3_lhb_inst_net_60d_yi.npy", mmap_mode="r")
    resign45 = np.load(f"{ALT_FAC_DIR}/not_resign_45d.npy", mmap_mode="r")
    gm_trap = np.load(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy", mmap_mode="r")
    gm_qoq = np.load(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy", mmap_mode="r")
    ocf_np = np.load(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy", mmap_mode="r")
    np_qoq = np.load(f"{C1_FAC_DIR}/f1_np_qoq.npy", mmap_mode="r")

    cl_qoq = np.load(f"{W2B_MMAP}/factors/f1_cl_qoq.npy", mmap_mode="r")
    rev_acc = np.load(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy", mmap_mode="r")
    rev_qy = np.load(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy", mmap_mode="r")
    eps_qy = np.load(f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy", mmap_mode="r")
    gp3y = np.load(f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy", mmap_mode="r")
    sciss = np.load(f"{C1_FAC_DIR}/f3_rev_vs_ps_scissor_a03.npy", mmap_mode="r")
    pbroe = np.load(f"{C1_FAC_DIR}/f3_cheap_pb_roe_resid.npy", mmap_mode="r")
    fcf = np.load(f"{W2B_MMAP}/factors/f1_fcf_to_rev_ttm.npy", mmap_mode="r")
    pre_pos = np.load(f"{C1_FAC_DIR}/f4_pre_pos_60d.npy", mmap_mode="r")
    rz_amt20 = np.load(f"{W2B_MMAP}/factors/f4_rzye_to_amt20.npy", mmap_mode="r")
    ac_hp = np.load(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy", mmap_mode="r")
    ac_qoq = np.load(f"{C1_FAC_DIR}/f6_anti_crowd_cnt_qoq.npy", mmap_mode="r")
    sw2_lag = np.load(f"{W2B_MMAP}/factors/f6_sw2_combo_x_lag20.npy", mmap_mode="r")

    sw3_sc = np.load(f"{CACHE_DIR}/sw3_ignit_score.npy", mmap_mode="r")
    sw2_sc = np.load(f"{CACHE_DIR}/sw2_sector_score.npy", mmap_mode="r")
    in3_r20 = np.load(f"{CACHE_DIR}/in_sw3_ret20_rank.npy", mmap_mode="r")
    in3_r5 = np.load(f"{CACHE_DIR}/in_sw3_ret5_rank.npy", mmap_mode="r")
    in3_fmv = np.load(f"{CACHE_DIR}/in_sw3_fmv_rank.npy", mmap_mode="r")
    us_cid = np.load(f"{CACHE_DIR}/us_chain_id.npy", mmap_mode="r")
    us20 = np.load(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy", mmap_mode="r")
    us60 = np.load(f"{C1_FAC_DIR}/f5_us_lag_scissor_60d.npy", mmap_mode="r")
    aiopt = np.load(f"{C1_FAC_DIR}/f5_ai_optic_ex20_x_ai.npy", mmap_mode="r")

    w2a_ivol = np.load(f"{W2A_MMAP}/factors/f8_neg_ivol_60d.npy", mmap_mode="r")
    w2a_noc120 = np.load(f"{W2A_MMAP}/factors/f2_no_climax_ratio_120d.npy", mmap_mode="r")
    w2a_noc20 = np.load(f"{W2A_MMAP}/factors/f2_no_climax_ratio_20d.npy", mmap_mode="r")
    w2a_rvc20 = np.load(f"{W2A_MMAP}/factors/f2_ret_vol_corr_20d.npy", mmap_mode="r")
    w2a_w2dry = np.load(f"{W2A_MMAP}/factors/f10_wave2_ma30_dry_combo.npy", mmap_mode="r")
    w2a_chip250 = np.load(f"{W2A_MMAP}/factors/f7_chip_conc_250d.npy", mmap_mode="r")
    w2a_diff40 = np.load(f"{W2A_MMAP}/factors/f9_l2_diffusion_lag_40d.npy", mmap_mode="r")

    def _row_2a(mat2a, t_idx: int) -> np.ndarray:
        out = np.full(N, np.nan, dtype=np.float32)
        out[map_2a_to_2b] = mat2a[t_idx]
        return out

    mode_mm = "r+" if os.path.exists(f"{SCORE_DIR}/IB1_PolicySurge_mat.npy") else "w+"
    if s_min is None:
        if mode_mm == "w+":
            score_mmaps = {
                sid: np.lib.format.open_memmap(f"{SCORE_DIR}/{sid}_mat.npy", mode="w+", dtype=np.float32, shape=(T_e, N))
                for sid in STRAT_IDS
            }
        else:
            score_mmaps = {
                sid: np.load(f"{SCORE_DIR}/{sid}_mat.npy", mmap_mode="r+")
                for sid in STRAT_IDS
            }
    else:
        score_mmaps = None

    top_chunk = {sid: [] for sid in STRAT_IDS}
    for t in range(t_start, t_end):
        is_20_t = is_kcb | (is_cyb if t >= i20_idx else False)
        zt_thr_t = np.where(is_bj, 0.295, np.where(is_20_t, 0.195, 0.095))
        is_zt_t = np.nan_to_num(r1d[t], nan=-1.0) >= zt_thr_t
        c_t, m20_t, m60_t = ac[t], ma20[t], ma60[t]

        v = {
            "tradable_T": trad[t],
            "is_st": is_st[t],
            "is_bj": is_bj,
            "is_20cm": is_20_t,
            "days_listed": ldays[t],
            "float_mv_yi": fmv[t],
            "amt20_yi": amt20[t] / np.float32(1e8),
            "amt20_60_ratio": amt20_60[t],
            "amt_spike_t0": amt_spk[t],
            "zt_cnt_5d": zt_5d[t],
            "is_zt_t0": is_zt_t,
            "ret_1d": r1d[t],
            "ret_5d": r5d[t],
            "ret_20d": r20d[t],
            "ret_20d_pre": r20_pre[t],
            "c_ma20": np.where((m20_t > 0) & np.isfinite(c_t), c_t / m20_t - 1.0, np.nan).astype(np.float32),
            "c_ma60": np.where((m60_t > 0) & np.isfinite(c_t), c_t / m60_t - 1.0, np.nan).astype(np.float32),
            "hold_pct_float": hp[t],
            "f2_reg_tox_120d": reg_tox[t],
            "f2_not_unlock_20d": unlock20[t],
            "f2_not_reduce_60d": reduce60[t],
            "f2_not_contract_60d": not_ctr[t] if use_cninfo_gates else np.zeros(N, dtype=np.float32),
            "f1_ir_prosperity_score_60d": ir_prosp[t],
            "f3_lhb_inst_net_60d_yi": lhb60[t],
            "not_resign_45d": resign45[t],
            "f2_trap_gm_collapse_h09": gm_trap[t],
            "f2_gm_q_chg_qoq": gm_qoq[t],
            "f2_ocf_ttm_to_np_ttm": ocf_np[t],
            "f1_np_qoq": np_qoq[t],
            "f1_cl_qoq": cl_qoq[t],
            "f1_rev_yoy_chg_ytd": rev_acc[t],
            "f1_rev_q_yoy": rev_qy[t],
            "f1_deduct_eps_yoy": eps_qy[t],
            "f3_gp_yield_pct_3y": gp3y[t],
            "f3_rev_vs_ps_scissor_a03": sciss[t],
            "f3_cheap_pb_roe_resid": pbroe[t],
            "f1_fcf_to_rev_ttm": fcf[t],
            "f4_pre_pos_60d": pre_pos[t],
            "f4_rzye_to_amt20": rz_amt20[t],
            "f6_anti_crowd_hp": ac_hp[t],
            "f6_anti_crowd_cnt_qoq": ac_qoq[t],
            "f6_sw2_combo_x_lag20": sw2_lag[t],
            "sw3_ignit_score": sw3_sc[t],
            "sw2_sector_score": sw2_sc[t],
            "in_sw3_ret20_rank": in3_r20[t],
            "in_sw3_ret5_rank": in3_r5[t],
            "in_sw3_fmv_rank": in3_fmv[t],
            "us_chain_id": us_cid[t],
            "f5_us_lag_scissor_20d": us20[t],
            "f5_us_lag_scissor_60d": us60[t],
            "f5_ai_optic_ex20_x_ai": aiopt[t],
            "f8_neg_ivol_60d": _row_2a(w2a_ivol, t),
            "f2_no_climax_ratio_120d": _row_2a(w2a_noc120, t),
            "f2_no_climax_ratio_20d": _row_2a(w2a_noc20, t),
            "f2_ret_vol_corr_20d": _row_2a(w2a_rvc20, t),
            "f10_wave2_ma30_dry_combo": _row_2a(w2a_w2dry, t),
            "f7_chip_conc_250d": _row_2a(w2a_chip250, t),
            "f9_l2_diffusion_lag_40d": _row_2a(w2a_diff40, t),
        }
        cands, fulls = score_day_all_strategies(v, top_k=30, use_cninfo_gates=use_cninfo_gates)
        for sid in STRAT_IDS:
            if score_mmaps is not None:
                score_mmaps[sid][t] = fulls[sid]
            top_chunk[sid].append(cands[sid])

    if score_mmaps is not None:
        for sid in STRAT_IDS:
            score_mmaps[sid].flush()
            del score_mmaps[sid]

    for sid in STRAT_IDS:
        cols_list = [c for c, _ in top_chunk[sid]]
        sc_list = [s for _, s in top_chunk[sid]]
        ptr = np.zeros(len(cols_list) + 1, dtype=np.int32)
        for idx_t, c in enumerate(cols_list):
            ptr[idx_t + 1] = ptr[idx_t] + len(c)
        cols_flat = np.concatenate(cols_list).astype(np.int32) if ptr[-1] > 0 else np.empty(0, dtype=np.int32)
        sc_flat = np.concatenate(sc_list).astype(np.float32) if ptr[-1] > 0 else np.empty(0, dtype=np.float32)
        np.savez(f"{SCORE_DIR}/{sid}_{out_tag}.npz", cols=cols_flat, scores=sc_flat, ptr=ptr, t_start=t_start, t_end=t_end)

    check_mem(f"score {out_tag} [{t_start}..{t_end})")


def ensure_all_daily_scores(meta: dict) -> tuple[dict, dict[str, str]]:
    """Build or load daily scorecards cleanly using 4 isolated chunked subprocesses (RSS < 1.6 GB each)."""
    T_e, N = meta["T_e"], meta["N"]
    ready = os.path.exists(SCORE_FLAG) and all(
        os.path.exists(f"{SCORE_DIR}/{sid}_mat.npy") and os.path.exists(f"{SCORE_DIR}/{sid}_top30.npz")
        for sid in STRAT_IDS
    )
    if not ready:
        # Pre-create clean _mat.npy files once before chunks populate disjoint rows
        for sid in STRAT_IDS:
            mm = np.lib.format.open_memmap(f"{SCORE_DIR}/{sid}_mat.npy", mode="w+", dtype=np.float32, shape=(T_e, N))
            del mm
        for old_r in ("Regime_Router_mat.npy", "Regime_Router_top30.npz"):
            rp = f"{SCORE_DIR}/{old_r}"
            if os.path.exists(rp):
                os.remove(rp)

        for ck in range(4):
            cmd = [sys.executable, os.path.abspath(__file__), "--score-chunk", str(ck)]
            subprocess.run(cmd, check=True)

        # Merge 4 chunks into single compact _top30.npz
        for sid in STRAT_IDS:
            all_cols, all_sc = [], []
            for ck in range(4):
                npz = np.load(f"{SCORE_DIR}/{sid}_chunk_{ck}.npz")
                c_f, s_f, ptr = npz["cols"], npz["scores"], npz["ptr"]
                for k in range(len(ptr) - 1):
                    all_cols.append(c_f[ptr[k] : ptr[k + 1]])
                    all_sc.append(s_f[ptr[k] : ptr[k + 1]])
            ptr_all = np.zeros(T_e + 1, dtype=np.int32)
            for idx_t, c in enumerate(all_cols):
                ptr_all[idx_t + 1] = ptr_all[idx_t] + len(c)
            np.savez(
                f"{SCORE_DIR}/{sid}_top30.npz",
                cols=np.concatenate(all_cols).astype(np.int32),
                scores=np.concatenate(all_sc).astype(np.float32),
                ptr=ptr_all,
            )
        open(SCORE_FLAG, "w").write("v2_nocninfo_clean")

    top_by_sid = {}
    for sid in STRAT_IDS:
        npz = np.load(f"{SCORE_DIR}/{sid}_top30.npz")
        cols_flat, sc_flat, ptr = npz["cols"], npz["scores"], npz["ptr"]
        top_by_sid[sid] = [(cols_flat[ptr[t] : ptr[t + 1]], sc_flat[ptr[t] : ptr[t + 1]]) for t in range(T_e)]
    return top_by_sid, {sid: f"{SCORE_DIR}/{sid}_mat.npy" for sid in STRAT_IDS}


def build_regimes(meta: dict) -> dict[str, np.ndarray]:
    reg = meta["reg_df"]
    dates = meta["dates_ev"]
    bj = np.load(f"{CACHE_DIR}/bj30_regime.npz")
    bj_amt = bj["bj30_amt_yi"]
    bj_r5 = bj["bj30_ew_ret_5d"]

    drv = reg["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = reg["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()
    beta_on = (reg["is_beta_on"].fillna(0).to_numpy() == 1)
    mkt_rat = reg["mkt_amt_ratio20"].fillna(1.0).to_numpy()

    return {
        "IB1_PolicySurge": np.isin(pace, ["SURGE_WEEK1", "WAVE2_REIGNITE"]) | (beta_on & (mkt_rat >= 1.25)),
        "IB2_MainTrend": beta_on.copy(),
        "IB3_SubBetaRotation": beta_on.copy(),
        "IB4_USMappingScissor": beta_on.copy(),
        "IB5_SlowBullQuality": beta_on & np.isin(pace, ["SLOW_TREND_BULL", "WAVE2_REIGNITE", "DEFENSIVE_FLAT"]),
        "IB6_30cmPolicyRocket": (
            (dates >= "2021-11-15")
            & beta_on
            & (~np.isin(pace, ["MANIA_BULL", "SLOW_TREND_BULL"]))
            & (
                (np.isin(drv, ["POLICY_LIQUIDITY", "DUAL_ENGINE"]) & np.isin(pace, ["SURGE_WEEK1", "WAVE2_REIGNITE"]))
                | ((bj_amt >= 80.0) & (np.nan_to_num(bj_r5, nan=-1.0) >= 0.03))
            )
        ),
        "Regime_Router": beta_on.copy(),
    }


def build_router_candidates(top_by_sid: dict, mat_paths: dict[str, str], meta: dict) -> tuple[list, str]:
    reg = meta["reg_df"]
    T_e, N = meta["T_e"], meta["N"]
    drv = reg["driver_regime"].fillna("NON_BETA").to_numpy()
    pace = reg["pace_regime"].fillna("DEFENSIVE_FLAT").to_numpy()
    beta_on = (reg["is_beta_on"].fillna(0).to_numpy() == 1)

    r_mat_p = f"{SCORE_DIR}/Regime_Router_mat.npy"
    r_top_p = f"{SCORE_DIR}/Regime_Router_top30.npz"
    if os.path.exists(r_mat_p) and os.path.exists(r_top_p):
        npz = np.load(r_top_p)
        cols_flat, sc_flat, ptr = npz["cols"], npz["scores"], npz["ptr"]
        r_cands = [(cols_flat[ptr[t] : ptr[t + 1]], sc_flat[ptr[t] : ptr[t + 1]]) for t in range(T_e)]
        return r_cands, r_mat_p

    r_mm = np.lib.format.open_memmap(r_mat_p, mode="w+", dtype=np.float32, shape=(T_e, N))
    r_cands = []
    m1 = np.load(mat_paths["IB1_PolicySurge"], mmap_mode="r")
    m2 = np.load(mat_paths["IB2_MainTrend"], mmap_mode="r")
    m3 = np.load(mat_paths["IB3_SubBetaRotation"], mmap_mode="r")
    m4 = np.load(mat_paths["IB4_USMappingScissor"], mmap_mode="r")
    m5 = np.load(mat_paths["IB5_SlowBullQuality"], mmap_mode="r")

    for t in range(T_e):
        if not beta_on[t]:
            r_mm[t] = -1e4
            r_cands.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)))
            continue
        if pace[t] in ("SURGE_WEEK1", "WAVE2_REIGNITE"):
            s1, s3 = m1[t], m3[t]
            sc = np.where(s1 > 0, s1, np.where(s3 > 0, s3 - 5.0, -1e4))
        elif drv[t] == "INDUSTRY_CYCLE" or pace[t] == "MANIA_BULL":
            s3, s2, s4 = m3[t], m2[t], m4[t]
            ok = (s3 > 0) | (s2 > 0)
            sc = np.where(ok, 0.55 * np.maximum(s3, 0.0) + 0.30 * np.maximum(s2, 0.0) + 0.15 * np.maximum(s4, 0.0), -1e4)
        elif drv[t] == "DUAL_ENGINE":
            s2, s3 = m2[t], m3[t]
            ok = (s2 > 0) | (s3 > 0)
            sc = np.where(ok, 0.50 * np.maximum(s2, 0.0) + 0.50 * np.maximum(s3, 0.0), -1e4)
        else:
            s5, s3 = m5[t], m3[t]
            ok = (s5 > 0) | (s3 > 0)
            sc = np.where(ok, 0.45 * np.maximum(s5, 0.0) + 0.55 * np.maximum(s3, 0.0), -1e4)

        sc = sc.astype(np.float32)
        r_mm[t] = sc
        idx = np.flatnonzero(sc > 0)
        if len(idx) > 0:
            vals = sc[idx]
            ord_i = np.argsort(-vals, kind="mergesort")[:30]
            r_cands.append((idx[ord_i].astype(np.int32), vals[ord_i].astype(np.float32)))
        else:
            r_cands.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)))

    r_mm.flush()
    del r_mm, m1, m2, m3, m4, m5
    gc.collect()
    ptr = np.zeros(T_e + 1, dtype=np.int32)
    for idx_t, (c, _) in enumerate(r_cands):
        ptr[idx_t + 1] = ptr[idx_t] + len(c)
    np.savez(
        r_top_p,
        cols=np.concatenate([c for c, _ in r_cands]).astype(np.int32),
        scores=np.concatenate([s for _, s in r_cands]).astype(np.float32),
        ptr=ptr,
    )
    return r_cands, r_mat_p


def run_oos_cninfo_ablation(meta: dict, mkt: MarketArrays, act_reg: dict, top_base: dict) -> list[dict]:
    """Run clean apples-to-apples 2025-2026 Equal-Density CNINFO Notice Red-Team A/B Ablation."""
    dates = meta["dates_ev"]
    T_e = meta["T_e"]
    i25 = int(np.searchsorted(dates, "2025-01-02"))
    # Run in isolated subprocess so RSS never climbs
    subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--oos-cninfo-ab", str(i25), str(T_e)],
        check=True,
    )
    ab_rows = []
    for sid, em, glo, ghi in [
        ("IB1_PolicySurge", "Fixed_10d", -0.03, 0.05),
        ("IB2_MainTrend", "MA20_2d", -0.03, 0.06),
        ("IB3_SubBetaRotation", "ATR_3x", -0.03, 0.06),
        ("IB3_SubBetaRotation", "Hyst_Swap_15", -0.03, 0.06),
    ]:
        npz = np.load(f"{SCORE_DIR}/{sid}_oos_cninfo_ab.npz")
        c_f, s_f, ptr = npz["cols"], npz["scores"], npz["ptr"]
        cands_ab = list(top_base[sid])
        for k in range(len(ptr) - 1):
            cands_ab[i25 + k] = (c_f[ptr[k] : ptr[k + 1]], s_f[ptr[k] : ptr[k + 1]])

        smat_use = np.load(f"{SCORE_DIR}/{sid}_mat.npy", mmap_mode="r") if em.startswith("Hyst_Swap_") else None
        sim_off = simulate_portfolio(mkt, top_base[sid], smat_use, act_reg[sid], n_slots=1, exit_mode=em, gap_lo=glo, gap_hi=ghi, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
        sim_on = simulate_portfolio(mkt, cands_ab, smat_use, act_reg[sid], n_slots=1, exit_mode=em, gap_lo=glo, gap_hi=ghi, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
        m_off = compute_era_metrics(sim_off, mkt, "2025-01-02", "2026-11-26", n_slots=1)
        m_on = compute_era_metrics(sim_on, mkt, "2025-01-02", "2026-11-26", n_slots=1)
        ab_rows.append({"strategy": sid, "exit_mode": em, "cninfo_gate": "OFF_uniform", **m_off})
        ab_rows.append({"strategy": sid, "exit_mode": em, "cninfo_gate": "ON_2025_2026_equal_density", **m_on})
        del smat_use
    pd.DataFrame(ab_rows).to_csv(f"{OUT_DIR}/oos_2025_2026_cninfo_ablation.csv", index=False, encoding="utf-8-sig")
    return ab_rows


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--score-chunk":
        _score_chunk(int(sys.argv[2]), n_chunks=4, use_cninfo_gates=False)
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "--oos-cninfo-ab":
        _score_chunk(0, n_chunks=1, use_cninfo_gates=True, s_min=int(sys.argv[2]), s_max=int(sys.argv[3]))
        return

    t0 = time.time()
    meta = get_grid_meta()
    top_by_sid, mat_paths = ensure_all_daily_scores(meta)
    r_cands, r_mat_path = build_router_candidates(top_by_sid, mat_paths, meta)
    top_all = dict(top_by_sid)
    top_all["Regime_Router"] = r_cands
    mat_path_all = dict(mat_paths)
    mat_path_all["Regime_Router"] = r_mat_path

    act_reg = build_regimes(meta)
    mkt = MarketArrays(meta)

    eras = [
        ("5Y_21_26", "2021-01-04", "2026-11-26"),
        ("IS_21_24", "2021-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", "2026-11-26"),
        ("YTD_2026", "2026-01-05", "2026-11-26"),
        ("Guard_15_20", "2015-01-05", "2020-12-31"),
    ]

    EXIT_GRID = [
        "Fixed_10d", "Fixed_20d", "Fixed_40d", "Fixed_60d",
        "MA10_1d", "MA20_1d", "MA20_2d", "MA30_1d",
        "Trail_10pct", "Trail_12pct", "Trail_15pct", "ATR_3x",
        "Climax_MA20",
        "Hyst_Swap_15", "Hyst_Swap_20",
        "Regime_Defense",
    ]
    GAP_BOUNDS = {
        "IB1_PolicySurge": (-0.03, 0.05),
        "IB2_MainTrend": (-0.03, 0.06),
        "IB3_SubBetaRotation": (-0.03, 0.06),
        "IB4_USMappingScissor": (-0.03, 0.06),
        "IB5_SlowBullQuality": (-0.03, 0.05),
        "IB6_30cmPolicyRocket": (-0.03, 0.08),
        "Regime_Router": (-0.03, 0.06),
    }

    rows = []
    trade_frames = []

    # Base realistic asymmetric A-share fees (30bps RT incl 5bps stamp duty: 12.5bps buy / 17.5bps sell)
    # 50bps RT stress: 22.5bps buy / 27.5bps sell; IB6 30cm extreme slippage stress: 60bps 1-way (60/65bps = 125bps RT)
    for sid in STRAT_IDS + ["Regime_Router"]:
        glo, ghi = GAP_BOUNDS[sid]
        act_t = act_reg[sid]
        cands = top_all[sid]
        smat_arr = None
        best_calmar_5y, best_exit_name = -1e9, "MA20_2d"

        for em in EXIT_GRID:
            if em.startswith("Hyst_Swap_") and smat_arr is None:
                smat_arr = np.load(mat_path_all[sid], mmap_mode="r")
            smat_use = smat_arr if em.startswith("Hyst_Swap_") else None
            sim = simulate_portfolio(mkt, cands, smat_use, act_t, n_slots=1, exit_mode=em, gap_lo=glo, gap_hi=ghi, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
            m5 = compute_era_metrics(sim, mkt, "2021-01-04", "2026-11-26", n_slots=1)
            if m5 and m5.get("cagr_pct", -99) > 0 and (m5.get("calmar") or 0) > best_calmar_5y:
                best_calmar_5y = m5.get("calmar") or 0
                best_exit_name = em
            for elab, es, ee in eras:
                me = compute_era_metrics(sim, mkt, es, ee, n_slots=1)
                if me:
                    rows.append({"strategy": sid, "slots": 1, "exit_mode": em, "cost_rt_bps": 30, "era": elab, **me})

        ctrl_exits = list(dict.fromkeys([best_exit_name, "MA20_2d", "ATR_3x", "Trail_15pct", "Hyst_Swap_15", "Regime_Defense", "Fixed_20d"]))
        for em in ctrl_exits:
            if em.startswith("Hyst_Swap_") and smat_arr is None:
                smat_arr = np.load(mat_path_all[sid], mmap_mode="r")
            smat_use = smat_arr if em.startswith("Hyst_Swap_") else None
            sim3 = simulate_portfolio(mkt, cands, smat_use, act_t, n_slots=3, exit_mode=em, gap_lo=glo, gap_hi=ghi, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
            for elab, es, ee in eras:
                me = compute_era_metrics(sim3, mkt, es, ee, n_slots=3)
                if me:
                    rows.append({"strategy": sid, "slots": 3, "exit_mode": em, "cost_rt_bps": 30, "era": elab, **me})
            if em in (best_exit_name, "MA20_2d", "Hyst_Swap_15") and not sim3["trades"].empty:
                tdf = sim3["trades"].copy()
                tdf["portfolio_strategy"] = f"{sid}__3slot_{em}"
                trade_frames.append(tdf)

        for em_st in list(dict.fromkeys([best_exit_name, "Regime_Defense", "Hyst_Swap_15"])):
            smat_use = smat_arr if em_st.startswith("Hyst_Swap_") else None
            sim1_30 = simulate_portfolio(mkt, cands, smat_use, act_t, n_slots=1, exit_mode=em_st, gap_lo=glo, gap_hi=ghi, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
            if not sim1_30["trades"].empty:
                tdf = sim1_30["trades"].copy()
                tdf["portfolio_strategy"] = f"{sid}__1slot_{em_st}"
                trade_frames.append(tdf)
            # 50bps RT stress (22.5 buy / 27.5 sell)
            sim1_50 = simulate_portfolio(mkt, cands, smat_use, act_t, n_slots=1, exit_mode=em_st, gap_lo=glo, gap_hi=ghi, buy_cost=0.00225, sell_cost=0.00275, min_score_entry=10.0)
            for elab, es, ee in eras:
                me = compute_era_metrics(sim1_50, mkt, es, ee, n_slots=1)
                if me:
                    rows.append({"strategy": sid, "slots": 1, "exit_mode": em_st, "cost_rt_bps": 50, "era": elab, **me})
            # 30cm BSE extra 60bps one-way slippage stress (60/65bps = 125bps RT)
            if sid == "IB6_30cmPolicyRocket":
                sim1_bj = simulate_portfolio(mkt, cands, smat_use, act_t, n_slots=1, exit_mode=em_st, gap_lo=glo, gap_hi=ghi, buy_cost=0.0060, sell_cost=0.0065, min_score_entry=10.0)
                for elab, es, ee in eras:
                    me = compute_era_metrics(sim1_bj, mkt, es, ee, n_slots=1)
                    if me:
                        rows.append({"strategy": sid, "slots": 1, "exit_mode": em_st, "cost_rt_bps": 125, "era": elab, **me})

        del smat_arr
        gc.collect()
        print(f"[step2] Completed {sid}: best_1slot_exit={best_exit_name} (5Y Calmar={best_calmar_5y:.2f}) | RSS={rss_mb():.1f} MB", flush=True)

    # Combined 85% Regime_Router (Hyst_Swap_15) + 15% IB6_30cmPolicyRocket (MA10_1d @ 60bps/side BJ)
    glo_r, ghi_r = GAP_BOUNDS["Regime_Router"]
    rm_arr = np.load(mat_path_all["Regime_Router"], mmap_mode="r")
    sim_r1 = simulate_portfolio(mkt, top_all["Regime_Router"], rm_arr, act_reg["Regime_Router"], n_slots=1, exit_mode="Hyst_Swap_15", gap_lo=glo_r, gap_hi=ghi_r, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
    sim_r3 = simulate_portfolio(mkt, top_all["Regime_Router"], rm_arr, act_reg["Regime_Router"], n_slots=3, exit_mode="Hyst_Swap_15", gap_lo=glo_r, gap_hi=ghi_r, buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0)
    del rm_arr
    sim_bj = simulate_portfolio(mkt, top_all["IB6_30cmPolicyRocket"], None, act_reg["IB6_30cmPolicyRocket"], n_slots=1, exit_mode="MA10_1d", gap_lo=-0.03, gap_hi=0.08, buy_cost=0.0060, sell_cost=0.0065, min_score_entry=10.0)
    for label, s_main, n_sl in [("Router85_Plus_IB6_15_1slot", sim_r1, 1), ("Router85_Plus_IB6_15_3slot", sim_r3, 3)]:
        nm_d = np.empty(mkt.T_e, dtype=np.float64)
        nb_d = np.empty(mkt.T_e, dtype=np.float64)
        nm_d[0], nb_d[0] = 0.0, 0.0
        nm_d[1:] = s_main["nav"][1:] / s_main["nav"][:-1] - 1.0
        nb_d[1:] = sim_bj["nav"][1:] / sim_bj["nav"][:-1] - 1.0
        bj_on = (sim_bj["active_days"] > 0)
        comb_d = np.where(bj_on, 0.85 * nm_d + 0.15 * nb_d, nm_d)
        sim_c = {"nav": np.cumprod(1.0 + comb_d), "active_days": np.maximum(s_main["active_days"], sim_bj["active_days"]), "trades": s_main["trades"]}
        for elab, es, ee in eras:
            me = compute_era_metrics(sim_c, mkt, es, ee, n_slots=n_sl)
            if me:
                rows.append({"strategy": label, "slots": n_sl, "exit_mode": "HystSwap15+BJ60bps", "cost_rt_bps": 30, "era": elab, **me})

    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(f"{OUT_DIR}/inst_beta_backtest_summary.csv", index=False, encoding="utf-8-sig")
    if trade_frames:
        pd.concat(trade_frames, ignore_index=True).to_parquet(f"{CACHE_DIR}/best_port_trades.parquet", index=False)

    # Run equal-density 2025-2026 CNINFO Notice A/B Ablation
    ab_rows = run_oos_cninfo_ablation(meta, mkt, act_reg, top_by_sid)
    print(f"[step2] 2025-2026 Equal-Density CNINFO Ablation rows: {len(ab_rows)}", flush=True)

    check_mem("step2 complete")
    print(f"[step2 ALL DONE] Backtest rows={len(df_sum)}, elapsed={time.time()-t0:.1f}s | RSS={rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()

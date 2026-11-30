#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_score_and_trunc_v3.py
1) Scores full (2891 x 5828) matrix for all 4 pure independent V3 strategies (`S1..S4`)
   in 4 low-RSS subprocess chunks (<1.5 GB each).
2) Verifies strict `2024-12-31` physical truncation parity (`max_abs_diff == 0.000000`, `top10_mismatches == 0`).
Zero yfinance / Zero akshare. Peak RSS < 2.0 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, argparse, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))
if V3_DIR not in sys.path:
    sys.path.insert(0, V3_DIR)

from _common_v3 import (
    W2A_MMAP, W2B_MMAP, W3_CACHE, C1_FAC_DIR, W3_ALT_DIR, V2_ALT_DIR, P4_CACHE,
    V3_CACHE, V3_SCORE_DIR, P2_AUTOPSY_CACHE, get_grid_meta, check_mem, rss_mb,
)
from scorecards_v3 import STRAT_IDS_V3, score_day_pure_strategies_v3

SCORE_FLAG_V3 = f"{V3_SCORE_DIR}/scores_v3_full_ready.flag"


def _open_feature_handles_v3(meta: dict, cutoff_t: int | None = None, pit_u_path: str | None = None) -> dict:
    i0 = meta["i0_2b"]
    T_e = meta["T_e"] if cutoff_t is None else (cutoff_t + 1)
    T_2b_end = i0 + T_e

    def _r(p):
        arr = np.load(p, mmap_mode="r")
        return arr[:T_e]

    u_p = pit_u_path if pit_u_path is not None else f"{P4_CACHE}/pit_unprofitable_star.npy"
    p2_dir = f"{P2_AUTOPSY_CACHE}/trunc2024" if cutoff_t is not None else f"{P2_AUTOPSY_CACHE}/full"
    sw2_ign_p = f"{V3_CACHE}/trunc2024_sw2_ignit_v3.npy" if cutoff_t is not None else f"{V3_CACHE}/sw2_ignit_v3.npy"
    sw3_ign_p = f"{V3_CACHE}/trunc2024_sw3_ignit_v3.npy" if cutoff_t is not None else f"{V3_CACHE}/sw3_ignit_v3.npy"
    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)

    return {
        "unk2": int(vocab["unk2"]),
        "unk3": int(vocab["unk3"]),
        "non_bj_idx": np.load(f"{p2_dir}/non_bj_idx.npy"),
        "trad": np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:T_2b_end],
        "is_st": np.load(f"{W2B_MMAP}/raw/is_st.npy", mmap_mode="r")[i0:T_2b_end],
        "bt": np.load(f"{W2B_MMAP}/raw/board_type.npy"),
        "ldays": np.load(f"{W2B_MMAP}/raw/days_listed.npy", mmap_mode="r")[i0:T_2b_end],
        "fmv": np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:T_2b_end],
        "amt20": np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:T_2b_end],
        "amt5": _r(f"{V3_CACHE}/amt5_yi.npy"),
        "amt20_60": _r(f"{W3_CACHE}/amt20_60_ratio.npy"),
        "amt_spk": _r(f"{W3_CACHE}/amt_spike_t0.npy"),
        "zt_5d": _r(f"{W3_CACHE}/zt_cnt_5d.npy"),
        "r1d": np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[i0:T_2b_end],
        "r5d": np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:T_2b_end],
        "r20d": np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:T_2b_end],
        "r20_pre": _r(f"{W3_CACHE}/ret_20d_pre.npy"),
        "r250d": _r(f"{V3_CACHE}/ret_250d.npy"),
        "ac": np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:T_2b_end],
        "ma20": _r(f"{W3_CACHE}/ma_20.npy"),
        "ma60": _r(f"{W3_CACHE}/ma_60.npy"),
        "ma120": _r(f"{V3_CACHE}/ma_120.npy"),
        "sw_l2": np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:T_2b_end],
        "sw_l3": np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[i0:T_2b_end],
        "sw2_cls": np.load(f"{V3_CACHE}/sw2_class.npy"),
        "sw2_idx": _r(f"{V3_CACHE}/sw2_idx.npy"),
        "sw2_ma20": _r(f"{V3_CACHE}/sw2_ma20.npy"),
        "sw2_ma60": _r(f"{V3_CACHE}/sw2_ma60.npy"),
        "sw2_r20": _r(f"{V3_CACHE}/sw2_r20.npy"),
        "sw2_ex20": _r(f"{V3_CACHE}/sw2_ex20_300.npy"),
        "sw2_ign_v3": _r(sw2_ign_p),
        "sw3_idx": _r(f"{V3_CACHE}/sw3_idx.npy"),
        "sw3_ma20": _r(f"{V3_CACHE}/sw3_ma20.npy"),
        "sw3_ex20": _r(f"{V3_CACHE}/sw3_ex20_300.npy"),
        "sw3_ign_v3": _r(sw3_ign_p),
        "pit_u_star": _r(u_p),
        "fund_hp": _r(f"{W2B_MMAP}/factors/f3_fund_hold_pct_flt.npy"),
        "p2_hp_semi": _r(f"{p2_dir}/hp_semi.npy"),
        "p2_fc_semi": _r(f"{p2_dir}/fc_semi.npy"),
        "p2_hp_hoh": _r(f"{p2_dir}/hp_semi_hoh.npy"),
        "p2_fc_hoh": _r(f"{p2_dir}/fc_semi_hoh_lchg.npy"),
        "p2_hi250": _r(f"{p2_dir}/hi250.npy"),
        "p2_c_px": _r(f"{p2_dir}/c_px.npy"),
        "p2_trn20_120": _r(f"{p2_dir}/turn20_120.npy"),
        "p2_ret180": _r(f"{p2_dir}/ret_180d.npy"),
        "p2_rev_acc": _r(f"{p2_dir}/f1_rev_accel_qoq.npy"),
        "p2_gm_qoq": _r(f"{p2_dir}/f1_gm_chg_qoq.npy"),
        "p2_cl_yoy": _r(f"{p2_dir}/f1_cl_yoy.npy"),
        "p2_dnp_acc": _r(f"{p2_dir}/f1_deduct_np_accel_qoq.npy"),
        "reg_tox": _r(f"{W3_ALT_DIR}/real_reg_tox_120d.npy"),
        "unlock20": _r(f"{W3_ALT_DIR}/f2_not_unlock_20d.npy"),
        "reduce60": _r(f"{W3_ALT_DIR}/f2_not_reduce_60d.npy"),
        "pledge60": _r(f"{W3_ALT_DIR}/f2_not_pledge_60d.npy"),
        "resign45": _r(f"{W3_ALT_DIR}/not_resign_45d.npy"),
        "ir_prosp": _r(f"{W3_ALT_DIR}/f1_ir_prosperity_score_60d.npy"),
        "lhb60": _r(f"{W3_ALT_DIR}/f3_lhb_inst_net_60d_yi.npy"),
        "gm_trap": _r(f"{C1_FAC_DIR}/f2_trap_gm_collapse_h09.npy"),
        "gm_qoq": _r(f"{C1_FAC_DIR}/f2_gm_q_chg_qoq.npy"),
        "ocf_np": _r(f"{C1_FAC_DIR}/f2_ocf_ttm_to_np_ttm.npy"),
        "np_qoq": _r(f"{C1_FAC_DIR}/f1_np_qoq.npy"),
        "cl_qoq": _r(f"{W2B_MMAP}/factors/f1_cl_qoq.npy"),
        "dbl_inf": _r(f"{W2B_MMAP}/factors/f1_dbl_inflect_score.npy"),
        "gm_chg": _r(f"{W2B_MMAP}/factors/f1_gm_chg_qoq.npy"),
        "rev_acc": _r(f"{C1_FAC_DIR}/f1_rev_yoy_chg_ytd.npy"),
        "rev_qy": _r(f"{C1_FAC_DIR}/f1_rev_q_yoy.npy"),
        "eps_qy": _r(f"{C1_FAC_DIR}/f1_deduct_eps_yoy.npy"),
        "gp3y": _r(f"{C1_FAC_DIR}/f3_gp_yield_pct_3y.npy"),
        "sciss": _r(f"{C1_FAC_DIR}/f3_rev_vs_ps_scissor_a03.npy"),
        "pre_pos": _r(f"{C1_FAC_DIR}/f4_pre_pos_60d.npy"),
        "rz_amt20": _r(f"{W2B_MMAP}/factors/f4_rzye_to_amt20.npy"),
        "ac_hp": _r(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy"),
        "underown": _r(f"{W2B_MMAP}/factors/f3_fund_underowned_growth.npy"),
        "new_inst": _r(f"{W2B_MMAP}/factors/f3_fund_new_inst_entry.npy"),
        "low_jump": _r(f"{W2B_MMAP}/factors/f3_fund_lowbase_jump_5_30.npy"),
        "sw2_lag": _r(f"{W2B_MMAP}/factors/f6_sw2_combo_x_lag20.npy"),
        "sw3_sc": _r(f"{W3_CACHE}/sw3_ignit_score.npy"),
        "sw2_sc": _r(f"{W3_CACHE}/sw2_sector_score.npy"),
        "in3_r20": _r(f"{W3_CACHE}/in_sw3_ret20_rank.npy"),
        "in3_r5": _r(f"{W3_CACHE}/in_sw3_ret5_rank.npy"),
        "in3_fmv": _r(f"{W3_CACHE}/in_sw3_fmv_rank.npy"),
        "us20": _r(f"{C1_FAC_DIR}/f5_us_lag_scissor_20d.npy"),
        "aiopt": _r(f"{C1_FAC_DIR}/f5_ai_optic_ex20_x_ai.npy"),
        "cuau": _r(f"{C1_FAC_DIR}/f5_cu_au_20d_x_res.npy"),
        "w2a_noc20": _r(f"{W2A_MMAP}/factors/f2_no_climax_ratio_20d.npy"),
        "w2a_diff40": _r(f"{W2A_MMAP}/factors/f9_l2_diffusion_lag_40d.npy"),
        "w2c_np_strk": _r(f"{V2_ALT_DIR}/f1_np_accel_streak.npy"),
        "w2c_xq60": _r(f"{V2_ALT_DIR}/f4_xq_cnt_60d.npy"),
        "w2c_xqcov": _r(f"{V2_ALT_DIR}/f4_xq_cov_flag.npy"),
    }


def _build_day_vec_v3(h: dict, meta: dict, is_kcb: np.ndarray, is_cyb: np.ndarray, i20_idx: int, t: int) -> dict:
    N = meta["N"]
    map_2a = meta["map_2a_to_2b"]
    is_bj = (h["bt"] == 2)
    is_20_t = is_kcb | (is_cyb if t >= i20_idx else False)
    zt_thr = np.where(is_bj, 0.295, np.where(is_20_t, 0.195, 0.095))
    r1_t = h["r1d"][t]
    is_zt_t = np.nan_to_num(r1_t, copy=True, nan=-1.0) >= zt_thr
    c_t, m20_t, m60_t, m120_t = h["ac"][t], h["ma20"][t], h["ma60"][t], h["ma120"][t]

    g2 = np.clip(h["sw_l2"][t].astype(np.int32), 0, len(h["sw2_cls"]) - 1)
    sw2_cls_t = h["sw2_cls"][g2]
    s2_idx = h["sw2_idx"][t][g2]
    s2_m20 = h["sw2_ma20"][t][g2]
    s2_m60 = h["sw2_ma60"][t][g2]
    sw2_ab20_t = (g2 != h["unk2"]) & np.isfinite(s2_idx) & np.isfinite(s2_m20) & (s2_idx > s2_m20)
    sw2_ab60_t = (g2 != h["unk2"]) & np.isfinite(s2_idx) & np.isfinite(s2_m60) & (s2_idx > s2_m60)
    sw2_ex20_t = np.where(g2 != h["unk2"], h["sw2_ex20"][t][g2], np.float32(-1.0))
    sw2_r20_t = np.where(g2 != h["unk2"], h["sw2_r20"][t][g2], np.float32(-1.0))
    sw2_ign_v3_t = np.where(g2 != h["unk2"], h["sw2_ign_v3"][t][g2], np.float32(0.35))

    g3 = np.clip(h["sw_l3"][t].astype(np.int32), 0, h["sw3_idx"].shape[1] - 1)
    s3_idx = h["sw3_idx"][t][g3]
    s3_m20 = h["sw3_ma20"][t][g3]
    sw3_ab20_t = (g3 != h["unk3"]) & np.isfinite(s3_idx) & np.isfinite(s3_m20) & (s3_idx > s3_m20)
    sw3_ex20_t = np.where(g3 != h["unk3"], h["sw3_ex20"][t][g3], np.float32(-1.0))
    sw3_ign_v3_t = np.where(g3 != h["unk3"], h["sw3_ign_v3"][t][g3], np.float32(0.35))

    non_bj_idx = h["non_bj_idx"]

    def _r2a(mat2a):
        out = np.full(N, np.nan, dtype=np.float32)
        out[map_2a] = mat2a[t]
        return out

    def _p2(mat_p2):
        out = np.full(N, np.nan, dtype=np.float32)
        out[non_bj_idx] = mat_p2[t]
        return out

    return {
        "tradable_T": h["trad"][t],
        "is_st": h["is_st"][t],
        "is_bj": is_bj,
        "is_20cm": is_20_t,
        "is_zt_t0": is_zt_t,
        "is_u_pit": (h["pit_u_star"][t] == 1),
        "days_listed": h["ldays"][t],
        "float_mv_yi": h["fmv"][t],
        "amt20_yi": h["amt20"][t] / np.float32(1e8),
        "amt5_yi": h["amt5"][t],
        "amt20_60_ratio": h["amt20_60"][t],
        "amt_spike_t0": h["amt_spk"][t],
        "zt_cnt_5d": h["zt_5d"][t],
        "ret_1d": r1_t,
        "ret_5d": h["r5d"][t],
        "ret_20d": h["r20d"][t],
        "ret_20d_pre": h["r20_pre"][t],
        "ret_180d": _p2(h["p2_ret180"]),
        "ret_250d": h["r250d"][t],
        "c_px_raw": _p2(h["p2_c_px"]),
        "hi250": _p2(h["p2_hi250"]),
        "turn20_120": _p2(h["p2_trn20_120"]),
        "c_ma20": np.where((m20_t > 0) & np.isfinite(c_t), c_t / m20_t - 1.0, np.nan).astype(np.float32),
        "c_ma60": np.where((m60_t > 0) & np.isfinite(c_t), c_t / m60_t - 1.0, np.nan).astype(np.float32),
        "c_ma120": np.where((m120_t > 0) & np.isfinite(c_t), c_t / m120_t - 1.0, np.nan).astype(np.float32),
        "sw2_cls": sw2_cls_t,
        "sw2_ab20": sw2_ab20_t,
        "sw2_ab60": sw2_ab60_t,
        "sw2_ex20_300": sw2_ex20_t,
        "sw2_r20": sw2_r20_t,
        "sw2_ignit_v3": sw2_ign_v3_t,
        "sw3_ab20": sw3_ab20_t,
        "sw3_ex20_300": sw3_ex20_t,
        "sw3_ignit_v3": sw3_ign_v3_t,
        "fund_hp": h["fund_hp"][t],
        "hp_semi": _p2(h["p2_hp_semi"]),
        "fc_semi": _p2(h["p2_fc_semi"]),
        "hp_semi_hoh": _p2(h["p2_hp_hoh"]),
        "fc_semi_hoh_lchg": _p2(h["p2_fc_hoh"]),
        "p2_rev_acc": _p2(h["p2_rev_acc"]),
        "p2_gm_qoq": _p2(h["p2_gm_qoq"]),
        "p2_cl_yoy": _p2(h["p2_cl_yoy"]),
        "p2_dnp_acc": _p2(h["p2_dnp_acc"]),
        "f2_reg_tox_120d": h["reg_tox"][t],
        "f2_not_unlock_20d": h["unlock20"][t],
        "f2_not_reduce_60d": h["reduce60"][t],
        "f2_not_pledge_60d": h["pledge60"][t],
        "not_resign_45d": h["resign45"][t],
        "f1_ir_prosperity_score_60d": h["ir_prosp"][t],
        "f3_lhb_inst_net_60d_yi": h["lhb60"][t],
        "f2_trap_gm_collapse_h09": h["gm_trap"][t],
        "f2_gm_q_chg_qoq": h["gm_qoq"][t],
        "f2_ocf_ttm_to_np_ttm": h["ocf_np"][t],
        "f1_np_qoq": h["np_qoq"][t],
        "f1_cl_qoq": h["cl_qoq"][t],
        "f1_dbl_inflect_score": h["dbl_inf"][t],
        "f1_gm_chg_qoq": h["gm_chg"][t],
        "f1_rev_yoy_chg_ytd": h["rev_acc"][t],
        "f1_rev_q_yoy": h["rev_qy"][t],
        "f1_deduct_eps_yoy": h["eps_qy"][t],
        "f3_gp_yield_pct_3y": h["gp3y"][t],
        "f3_rev_vs_ps_scissor_a03": h["sciss"][t],
        "f4_pre_pos_60d": h["pre_pos"][t],
        "f4_rzye_to_amt20": h["rz_amt20"][t],
        "f6_anti_crowd_hp": h["ac_hp"][t],
        "f3_fund_underowned_growth": h["underown"][t],
        "f3_fund_new_inst_entry": h["new_inst"][t],
        "f3_fund_lowbase_jump_5_30": h["low_jump"][t],
        "f6_sw2_combo_x_lag20": h["sw2_lag"][t],
        "sw3_ignit_score": h["sw3_sc"][t],
        "sw2_sector_score": h["sw2_sc"][t],
        "in_sw3_ret20_rank": h["in3_r20"][t],
        "in_sw3_ret5_rank": h["in3_r5"][t],
        "in_sw3_fmv_rank": h["in3_fmv"][t],
        "f5_us_lag_scissor_20d": h["us20"][t],
        "f5_ai_optic_ex20_x_ai": h["aiopt"][t],
        "f5_cu_au_20d_x_res": h["cuau"][t],
        "f2_no_climax_ratio_20d": _r2a(h["w2a_noc20"]),
        "f9_l2_diffusion_lag_40d": _r2a(h["w2a_diff40"]),
        "f1_np_accel_streak": h["w2c_np_strk"][t],
        "f4_xq_cnt_60d": h["w2c_xq60"][t],
        "f4_xq_cov_flag": h["w2c_xqcov"][t],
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

    h = _open_feature_handles_v3(meta)
    top_chunk = {sid: [] for sid in STRAT_IDS_V3}

    for t in range(t_start, t_end):
        v = _build_day_vec_v3(h, meta, is_kcb, is_cyb, i20_idx, t)
        cands, _ = score_day_pure_strategies_v3(v, top_k=30, use_cninfo_gates=False)
        for sid in STRAT_IDS_V3:
            top_chunk[sid].append(cands[sid])

    for sid in STRAT_IDS_V3:
        cols_l = [c for c, _ in top_chunk[sid]]
        sc_l = [s for _, s in top_chunk[sid]]
        ptr = np.zeros(len(cols_l) + 1, dtype=np.int32)
        for idx_t, c in enumerate(cols_l):
            ptr[idx_t + 1] = ptr[idx_t] + len(c)
        cols_f = np.concatenate(cols_l).astype(np.int32) if ptr[-1] > 0 else np.empty(0, dtype=np.int32)
        sc_f = np.concatenate(sc_l).astype(np.float32) if ptr[-1] > 0 else np.empty(0, dtype=np.float32)
        np.savez(f"{V3_SCORE_DIR}/{sid}_chunk_{chunk_idx}.npz", cols=cols_f, scores=sc_f, ptr=ptr, t_start=t_start, t_end=t_end)

    check_mem(f"score_v3 chunk_{chunk_idx} [{t_start}..{t_end})")
    print(f"[SCORE-V3 CHUNK {chunk_idx}] [{t_start}..{t_end}) done in {time.time()-t0:.1f}s", flush=True)


def run_trunc_check() -> None:
    meta = get_grid_meta()
    dates = meta["dates_ev"]
    t_cut = int(np.searchsorted(dates, "2024-12-31"))
    assert str(dates[t_cut]) == "2024-12-31"
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))

    h_full = _open_feature_handles_v3(meta)
    h_tr = _open_feature_handles_v3(meta, cutoff_t=t_cut, pit_u_path=f"{P4_CACHE}/pit_unprofitable_star_20241231.npy")

    sample_ts = sorted(set(
        list(range(max(0, t_cut - 19), t_cut + 1))
        + [int(np.searchsorted(dates, d)) for d in (
            "2015-06-15", "2018-10-19", "2019-01-04", "2020-07-06",
            "2021-07-15", "2022-04-27", "2023-05-12", "2024-02-06", "2024-09-24"
        )]
    ))

    diffs = {sid: 0.0 for sid in STRAT_IDS_V3}
    top10_mm = 0
    top30_saved = {}
    for sid in STRAT_IDS_V3:
        z = np.load(f"{V3_SCORE_DIR}/{sid}_top30.npz")
        cols, scs, ptr = z["cols"], z["scores"], z["ptr"]
        top30_saved[sid] = [(cols[ptr[t]:ptr[t + 1]], scs[ptr[t]:ptr[t + 1]]) for t in range(len(dates))]

    for t in sample_ts:
        vf = _build_day_vec_v3(h_full, meta, is_kcb, is_cyb, i20_idx, t)
        vt = _build_day_vec_v3(h_tr, meta, is_kcb, is_cyb, i20_idx, t)
        _, full_f = score_day_pure_strategies_v3(vf, top_k=30, use_cninfo_gates=False)
        cands_t, full_t = score_day_pure_strategies_v3(vt, top_k=30, use_cninfo_gates=False)
        for sid in STRAT_IDS_V3:
            diffs[sid] = max(diffs[sid], float(np.max(np.abs(full_f[sid] - full_t[sid]))))
            sv_c, sv_s = top30_saved[sid][t]
            tr_c, tr_s = cands_t[sid]
            if not (np.array_equal(sv_c[:10], tr_c[:10]) and np.allclose(sv_s[:10], tr_s[:10], atol=0.0)):
                top10_mm += 1

    max_all = max(diffs.values())
    assert max_all == 0.0 and top10_mm == 0, f"Trunc check fail: diffs={diffs}, mm={top10_mm}"
    s1_proof = json.load(open(f"{V3_CACHE}/trunc_20241231_step1_proof.json", encoding="utf-8"))
    proof = {
        "cutoff_date": "2024-12-31",
        "checked_days": len(sample_ts),
        "step1_max_abs_diff": s1_proof["max_abs_diff_all"],
        "scorecards_max_abs_diff": max_all,
        "per_strategy_diff": diffs,
        "top10_order_mismatches": top10_mm,
        "status": "PASS",
    }
    with open(f"{V3_CACHE}/trunc_20241231_v3_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    check_mem("trunc_20241231_v3")
    print(f"[TRUNC 2024-12-31 V3 PASS] checked={len(sample_ts)} days | max_diff={max_all:.6f} | top10_mm={top10_mm}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-chunk", type=int, default=None)
    ap.add_argument("--trunc-check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.score_chunk is not None:
        run_score_chunk(args.score_chunk, 4)
        return
    if args.trunc_check:
        run_trunc_check()
        return

    meta = get_grid_meta()
    T_e = meta["T_e"]
    ready = (not args.force) and os.path.exists(SCORE_FLAG_V3) and all(
        os.path.exists(f"{V3_SCORE_DIR}/{sid}_top30.npz") for sid in STRAT_IDS_V3
    )
    if not ready:
        for ck in range(4):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--score-chunk", str(ck)], check=True)
        for sid in STRAT_IDS_V3:
            all_c, all_s = [], []
            for ck in range(4):
                p = f"{V3_SCORE_DIR}/{sid}_chunk_{ck}.npz"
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
                f"{V3_SCORE_DIR}/{sid}_top30.npz",
                cols=np.concatenate(all_c).astype(np.int32) if ptr_full[-1] > 0 else np.empty(0, np.int32),
                scores=np.concatenate(all_s).astype(np.float32) if ptr_full[-1] > 0 else np.empty(0, np.float32),
                ptr=ptr_full,
            )
        with open(SCORE_FLAG_V3, "w") as f:
            f.write("ready")
    run_trunc_check()


if __name__ == "__main__":
    main()

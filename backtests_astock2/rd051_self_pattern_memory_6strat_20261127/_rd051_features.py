#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD051 Feature Engine: Strict PIT Self-Event Gene (Family A), Self-KNN (Family B), and Chunked Processing."""

import gc
import math
from typing import Optional

import numpy as np
import pandas as pd

import _rd051_loader as ld


def _eb_shrink(n: int, raw_mean: float, prior: float, m: float) -> float:
    if not np.isfinite(prior):
        prior = 0.0
    if n <= 0 or not np.isfinite(raw_mean):
        return float(prior)
    return float((n * raw_mean + m * prior) / (n + m))


def _greedy_knn(
    cand_indices: np.ndarray,
    knn_mat: np.ndarray,
    q_vec: np.ndarray,
    k_max: int,
    min_gap: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    if len(cand_indices) == 0 or not np.all(np.isfinite(q_vec)):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    sub = knn_mat[cand_indices]
    valid = np.all(np.isfinite(sub), axis=1)
    if not valid.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    c_use = cand_indices[valid]
    diff = sub[valid] - q_vec[None, :]
    d2 = np.sum(diff * diff, axis=1, dtype=np.float64)
    order = np.argsort(d2, kind="mergesort")
    picked, dists = [], []
    for pos in order:
        idx_h = int(c_use[pos])
        if all(abs(idx_h - p) >= min_gap for p in picked):
            picked.append(idx_h)
            dists.append(math.sqrt(float(d2[pos])))
            if len(picked) >= k_max:
                break
    return np.asarray(picked, dtype=np.int64), np.asarray(dists, dtype=np.float64)


def _summarize_knn_outcomes(picked: np.ndarray, dists: np.ndarray, s: dict) -> dict:
    if len(picked) == 0:
        return {
            "n": 0, "avg_dist": np.nan, "min_dist": np.nan,
            "t0_intraday": np.nan, "t0_red_wr": np.nan,
            "t1_buy_ret": np.nan, "t1_wr": np.nan, "t1_w_ret": np.nan, "damian_rate": np.nan,
        }
    ao = s["ao"][picked]
    ac0 = s["ac"][picked]
    ac1 = s["ac"][picked + 1]
    t0_ret = ac0 / ao - 1.0
    t0_red = (ac0 > ao).astype(np.float64)
    t1_ret = ac1 / ao - 1.0
    t1_win = (t1_ret > 0.0).astype(np.float64)
    damian = ((t1_ret < -0.05) | (t0_ret < -0.06)).astype(np.float64)
    w = 1.0 / (1.0 + dists * dists)
    w_sum = float(np.sum(w))
    t1_w = float(np.sum(w * t1_ret) / w_sum) if w_sum > 0 else float(np.mean(t1_ret))
    return {
        "n": int(len(picked)),
        "avg_dist": float(np.mean(dists)),
        "min_dist": float(dists[0]),
        "t0_intraday": float(np.mean(t0_ret)),
        "t0_red_wr": float(np.mean(t0_red)),
        "t1_buy_ret": float(np.mean(t1_ret)),
        "t1_wr": float(np.mean(t1_win)),
        "t1_w_ret": t1_w,
        "damian_rate": float(np.mean(damian)),
    }


def _compute_zt_gene(zt_indices: np.ndarray, s: dict, idx_T: int, max_gap: int, win_bars: Optional[int] = None) -> dict:
    hi_cut = idx_T - max_gap
    lo_cut = (idx_T - win_bars) if win_bars is not None else 0
    sel = zt_indices[(zt_indices <= hi_cut) & (zt_indices >= lo_cut)]
    n = int(len(sel))
    if n == 0:
        return {
            "n": 0, "open_prem": np.nan, "next1d_ret": np.nan, "next1d_wr": np.nan,
            "intraday_ret": np.nan, "lianban_rate": np.nan, "damian_rate": np.nan,
            "last3_ret": np.nan, "yizi_share": np.nan,
        }
    nxt = sel + 1
    c_h = s["ac"][sel]
    o_n = s["ao"][nxt]
    c_n = s["ac"][nxt]
    op_prem = o_n / c_h - 1.0
    n1_ret = c_n / c_h - 1.0
    intr = c_n / o_n - 1.0
    lb = s["is_zt"][nxt].astype(np.float64)
    damian = ((n1_ret < -0.05) | (intr < -0.06)).astype(np.float64)
    return {
        "n": n,
        "open_prem": float(np.mean(op_prem)),
        "next1d_ret": float(np.mean(n1_ret)),
        "next1d_wr": float(np.mean(n1_ret > 0.0)),
        "intraday_ret": float(np.mean(intr)),
        "lianban_rate": float(np.mean(lb)),
        "damian_rate": float(np.mean(damian)),
        "last3_ret": float(np.mean(n1_ret[-3:])),
        "yizi_share": float(np.mean(s["is_yizi_zt"][sel])),
    }


def _same_scene_indices(strat: str, s: dict) -> np.ndarray:
    m = len(s["dts_int"])
    if m < 25:
        return np.empty(0, dtype=np.int64)
    is_zt = s["is_zt"]
    valid_t = (~s["is_ipo20"]) & (~s["is_split"]) & (~s["is_yizi_zt"])
    valid_t[0:2] = False
    valid_t[-1] = False

    prev_zt = np.roll(is_zt, 1); prev_zt[0] = False
    prev_stk = np.roll(s["streak"], 1); prev_stk[0] = 0
    prev2_stk = np.roll(s["streak"], 2); prev2_stk[:2] = 0
    prev_dt = np.roll(s["is_dt"], 1); prev_dt[0] = False
    prev_ret = np.roll(s["ret_1d"], 1); prev_ret[0] = np.nan
    prev_20 = np.roll(s["is_20"], 1); prev_20[0] = False

    if strat == "1to2":
        mask = valid_t & (prev_stk == 1)
    elif strat in ("2to3", "3to4"):
        mask = valid_t & (prev_stk >= 2)
    elif strat == "pry":
        mask = valid_t & (prev_dt | (prev_ret <= -0.07))
    elif strat == "20cm":
        mask = valid_t & ((prev_20 & prev_zt) | (prev_ret >= 0.10)) & (s["open_pct"] < 0.0)
    elif strat == "high":
        mask = valid_t & (prev2_stk >= 2) & (~prev_zt)
    else:
        raise ValueError(f"Unknown strategy: {strat}")
    return np.flatnonzero(mask)


def _knn2_indices(strat: str, s: dict) -> np.ndarray:
    m = len(s["dts_int"])
    if m < 25:
        return np.empty(0, dtype=np.int64)
    is_zt = s["is_zt"]
    valid_t = (~s["is_ipo20"]) & (~s["is_split"]) & (~s["is_yizi_zt"])
    valid_t[0:20] = False
    valid_t[-1] = False

    prev_zt = np.roll(is_zt, 1); prev_zt[0] = False
    prev2_stk = np.roll(s["streak"], 2); prev2_stk[:2] = 0
    prev_dt = np.roll(s["is_dt"], 1); prev_dt[0] = False
    prev_ret = np.roll(s["ret_1d"], 1); prev_ret[0] = np.nan
    prev_20 = np.roll(s["is_20"], 1); prev_20[0] = False

    if strat in ("1to2", "2to3", "3to4"):
        mask = valid_t & prev_zt
    elif strat == "pry":
        mask = valid_t & (prev_dt | (prev_ret <= -0.07))
    elif strat == "20cm":
        mask = valid_t & ((prev_20 & prev_zt) | (prev_ret >= 0.10))
    elif strat == "high":
        mask = valid_t & (prev2_stk >= 1) & (~prev_zt)
    else:
        mask = np.zeros(m, dtype=bool)
    return np.flatnonzero(mask)


def _scene_stats(s: dict, idxs: np.ndarray) -> dict:
    n = int(len(idxs))
    if n == 0:
        return {
            "n": 0, "t0_intr": np.nan, "t0_red": np.nan, "t0_zt": np.nan,
            "t1_ret": np.nan, "t1_wr": np.nan, "damian": np.nan, "last3_ret": np.nan,
        }
    ao = s["ao"][idxs]
    ac0 = s["ac"][idxs]
    ac1 = s["ac"][idxs + 1]
    t0r = ac0 / ao - 1.0
    t1r = ac1 / ao - 1.0
    dam = ((t1r < -0.05) | (t0r < -0.06)).astype(np.float64)
    return {
        "n": n,
        "t0_intr": float(np.mean(t0r)),
        "t0_red": float(np.mean(ac0 > ao)),
        "t0_zt": float(np.mean(s["is_zt"][idxs])),
        "t1_ret": float(np.mean(t1r)),
        "t1_wr": float(np.mean(t1r > 0.0)),
        "damian": float(np.mean(dam)),
        "last3_ret": float(np.mean(t1r[-3:])),
    }


def build_all_features_chunked(mp: pd.DataFrame, end_cutoff: Optional[str] = None, n_chunks: int = 4) -> tuple[pd.DataFrame, dict, dict]:
    """Process 2015+ price bars in `n_chunks` stock shards so Peak RSS stays strictly < 1.0 GB."""
    mp_work = mp.copy()
    mp_work["orig_idx"] = np.arange(len(mp_work), dtype=np.int64)
    mp_work["bd_int"] = mp_work["bd"].str.replace("-", "", regex=False).astype(np.int32)
    mp_work["net_ret_030"] = np.where(
        mp_work["strategy"] == "20cm",
        mp_work["net_ret"].astype(float),
        (1.0 + mp_work["net_ret"].astype(float)) / 0.9980 * 0.9970 - 1.0,
    )

    uniq_c6 = sorted(mp_work["c6"].unique().tolist())
    ipo_min_map = ld.load_ipo_min_dates(uniq_c6, end_cutoff=end_cutoff)
    st_set = ld.load_st_set()

    ad_all, dl_all = set(), set()
    total_loaded = 0
    total_splits = 0
    raw_rows = []
    chunk_size = max(1, (len(uniq_c6) + n_chunks - 1) // n_chunks)

    for ci in range(n_chunks):
        c_sub = uniq_c6[ci * chunk_size : (ci + 1) * chunk_size]
        if not c_sub:
            continue
        sdata, ch_audit = ld.load_chunk_daily_bars(c_sub, ipo_min_map, st_set, end_cutoff=end_cutoff)
        ad_all.update(ch_audit["ad"])
        dl_all.update(ch_audit["dl"])
        total_loaded += len(sdata)
        total_splits += ch_audit["splits"]

        # Precompute per-stock candidate arrays once per chunk
        zt_c, sc_c, sc3_c, k1_c, k2_c = {}, {}, {}, {}, {}
        for c6, s in sdata.items():
            m = len(s["dts_int"])
            zt_c[c6] = np.flatnonzero(s["is_zt"] & (~s["is_ipo20"]) & (~s["is_split"]) & (np.arange(m) < m - 1))
            k1 = (~s["is_ipo20"]) & (~s["is_split"])
            k1[:20] = False; k1[-1] = False
            k1_c[c6] = np.flatnonzero(k1)
            prev_stk = np.roll(s["streak"], 1); prev_stk[0] = 0
            s3 = (~s["is_ipo20"]) & (~s["is_split"]) & (~s["is_yizi_zt"]) & (prev_stk >= 3)
            s3[:3] = False; s3[-1] = False
            sc3_c[c6] = np.flatnonzero(s3)
            for st in ("1to2", "2to3", "3to4", "pry", "20cm", "high"):
                sc_c[(c6, st)] = _same_scene_indices(st, s)
                k2_c[(c6, st)] = _knn2_indices(st, s)

        mp_sub = mp_work[mp_work["c6"].isin(set(c_sub))]
        for r in mp_sub[["orig_idx", "c6", "bd_int", "strategy", "open_pct"]].itertuples(index=False):
            s = sdata.get(r.c6)
            if s is None:
                continue
            dts_i = s["dts_int"]
            idx_T = int(np.searchsorted(dts_i, r.bd_int))
            if idx_T >= len(dts_i) or int(dts_i[idx_T]) != int(r.bd_int):
                continue

            t0_intr = float(s["intraday_ret"][idx_T])
            t0_c_gt_o = float(s["ac"][idx_T] > s["ao"][idx_T])
            t0_is_zt = float(s["is_zt"][idx_T])
            t0_h_vs_o = float(s["high_vs_open"][idx_T])
            t0_cl_ret = float(s["ret_1d"][idx_T])
            t1_buy_r = float(s["ac"][idx_T + 1] / s["ao"][idx_T] - 1.0) if idx_T + 1 < len(dts_i) else np.nan
            op_diff = abs(float(r.open_pct) - float(s["open_pct"][idx_T])) if np.isfinite(s["open_pct"][idx_T]) else np.nan

            st = r.strategy
            z_arr = zt_c[r.c6]
            zg2_all = _compute_zt_gene(z_arr, s, idx_T, max_gap=2, win_bars=None)
            zg2_3y = _compute_zt_gene(z_arr, s, idx_T, max_gap=2, win_bars=750)
            zg10_all = _compute_zt_gene(z_arr, s, idx_T, max_gap=10, win_bars=None)

            sc_arr = sc_c[(r.c6, st)]
            ss2 = _scene_stats(s, sc_arr[sc_arr <= idx_T - 2])
            ss10 = _scene_stats(s, sc_arr[sc_arr <= idx_T - 10])
            sc3_arr = sc3_c[r.c6] if st == "3to4" else sc_arr
            ss3b = _scene_stats(s, sc3_arr[sc3_arr <= idx_T - 2])

            q_vec = s["knn_mat"][idx_T]
            k1_cand = k1_c[r.c6]
            k1_cand = k1_cand[k1_cand <= idx_T - 10]
            p1_5, d1_5 = _greedy_knn(k1_cand, s["knn_mat"], q_vec, k_max=5, min_gap=10)
            p1_10, d1_10 = _greedy_knn(k1_cand, s["knn_mat"], q_vec, k_max=10, min_gap=10)
            ks1_5 = _summarize_knn_outcomes(p1_5, d1_5, s)
            ks1_10 = _summarize_knn_outcomes(p1_10, d1_10, s)

            k2_cand = k2_c[(r.c6, st)]
            k2_cand = k2_cand[k2_cand <= idx_T - 10]
            p2_5, d2_5 = _greedy_knn(k2_cand, s["knn_mat"], q_vec, k_max=5, min_gap=10)
            ks2_5 = _summarize_knn_outcomes(p2_5, d2_5, s)

            raw_rows.append({
                "orig_idx": int(r.orig_idx),
                "matched_bar": 1,
                "prior_trading_days": int(idx_T),
                "open_pct_abs_diff": op_diff,
                "t0_intraday_ret": t0_intr,
                "t0_close_gt_open": t0_c_gt_o,
                "t0_is_zt": t0_is_zt,
                "t0_high_vs_open": t0_h_vs_o,
                "t0_close_ret": t0_cl_ret,
                "t1_open_buy_ret": t1_buy_r,
                "hist_zt_n": zg2_all["n"],
                "hist_zt_open_prem": zg2_all["open_prem"],
                "hist_zt_next1d_ret": zg2_all["next1d_ret"],
                "hist_zt_next1d_wr": zg2_all["next1d_wr"],
                "hist_zt_intraday_ret": zg2_all["intraday_ret"],
                "hist_zt_lianban_rate": zg2_all["lianban_rate"],
                "hist_zt_damian_rate": zg2_all["damian_rate"],
                "hist_zt_last3_ret": zg2_all["last3_ret"],
                "hist_zt_yizi_share": zg2_all["yizi_share"],
                "hist_zt_3y_n": zg2_3y["n"],
                "hist_zt_3y_next1d_ret": zg2_3y["next1d_ret"],
                "hist_zt_3y_next1d_wr": zg2_3y["next1d_wr"],
                "hist_zt_3y_lianban_rate": zg2_3y["lianban_rate"],
                "hist_zt_3y_damian_rate": zg2_3y["damian_rate"],
                "hist_zt_g10_n": zg10_all["n"],
                "hist_zt_g10_next1d_ret": zg10_all["next1d_ret"],
                "hist_zt_g10_lianban_rate": zg10_all["lianban_rate"],
                "hist_zt_g10_damian_rate": zg10_all["damian_rate"],
                "same_scene_n": ss2["n"],
                "same_scene_is_new_face": int(ss2["n"] == 0),
                "same_scene_t0_intr": ss2["t0_intr"],
                "same_scene_t0_red_wr": ss2["t0_red"],
                "same_scene_zt_rate": ss2["t0_zt"],
                "same_scene_t1_ret": ss2["t1_ret"],
                "same_scene_t1_wr": ss2["t1_wr"],
                "same_scene_damian_rate": ss2["damian"],
                "same_scene_last3_ret": ss2["last3_ret"],
                "same_scene_g10_n": ss10["n"],
                "same_scene_g10_t1_ret": ss10["t1_ret"],
                "same_scene_g10_damian_rate": ss10["damian"],
                "same_scene_3b_n": ss3b["n"],
                "same_scene_3b_t1_ret": ss3b["t1_ret"],
                "knn1_k5_n": ks1_5["n"],
                "knn1_k5_avg_dist": ks1_5["avg_dist"],
                "knn1_k5_min_dist": ks1_5["min_dist"],
                "knn1_k5_t0_intr": ks1_5["t0_intraday"],
                "knn1_k5_t0_red_wr": ks1_5["t0_red_wr"],
                "knn1_k5_t1_ret": ks1_5["t1_buy_ret"],
                "knn1_k5_t1_w_ret": ks1_5["t1_w_ret"],
                "knn1_k5_t1_wr": ks1_5["t1_wr"],
                "knn1_k5_damian_rate": ks1_5["damian_rate"],
                "knn1_k10_n": ks1_10["n"],
                "knn1_k10_avg_dist": ks1_10["avg_dist"],
                "knn1_k10_t0_intr": ks1_10["t0_intraday"],
                "knn1_k10_t1_ret": ks1_10["t1_buy_ret"],
                "knn1_k10_t1_wr": ks1_10["t1_wr"],
                "knn1_k10_damian_rate": ks1_10["damian_rate"],
                "knn2_n_avail": int(len(k2_cand)),
                "knn2_k5_n": ks2_5["n"],
                "knn2_k5_avg_dist": ks2_5["avg_dist"],
                "knn2_k5_t0_intr": ks2_5["t0_intraday"],
                "knn2_k5_t0_red_wr": ks2_5["t0_red_wr"],
                "knn2_k5_t1_ret": ks2_5["t1_buy_ret"],
                "knn2_k5_t1_w_ret": ks2_5["t1_w_ret"],
                "knn2_k5_t1_wr": ks2_5["t1_wr"],
                "knn2_k5_damian_rate": ks2_5["damian_rate"],
            })

        del sdata, zt_c, sc_c, sc3_c, k1_c, k2_c
        gc.collect()

    feat_raw = pd.DataFrame(raw_rows).sort_values("orig_idx").reset_index(drop=True)
    mp_work = mp_work.sort_values("orig_idx").reset_index(drop=True)
    assert len(feat_raw) == len(mp_work) and (feat_raw["orig_idx"] == mp_work["orig_idx"]).all()

    base_cols = [
        "strategy", "buy_date", "entry_date", "exit_date", "sig_date", "code", "name",
        "c6", "bd", "ed", "sd", "base_score", "v20_score", "orig_score",
        "is_pass_official", "orig_pass", "sim_ok", "net_ret", "net_ret_030", "ret",
        "buy_price", "exit_price", "open_pct", "plate", "pool_layer", "year", "is_oos_split",
        "oh_list_age", "oh_zt_cnt_1y", "oh_zt_cnt_3y", "oh_zt_cnt_5y",
        "oh_waves_3y_g15", "oh_trap_waves_3y", "oh_cool_days_since_last_zt",
    ]
    df_out = pd.concat([mp_work[base_cols], feat_raw.drop(columns=["orig_idx"])], axis=1)

    # Strictly causal priors (exit_date < buy_date) and historical pool self backtest
    settled = df_out[(df_out["sim_ok"] == 1) & df_out["net_ret_030"].notna()].sort_values(["ed", "bd", "c6"]).reset_index(drop=True)
    causal_priors: dict[tuple[str, str], dict] = {}
    for st in ("1to2", "2to3", "3to4", "high", "pry", "20cm"):
        ss = settled[settled["strategy"] == st]
        eds = ss["ed"].to_numpy()
        r1 = ss["t1_open_buy_ret"].fillna(0.0).to_numpy(np.float64)
        w1 = (r1 > 0.0).astype(np.float64)
        r0 = ss["t0_intraday_ret"].fillna(0.0).to_numpy(np.float64)
        cs_r1 = np.concatenate(([0.0], np.cumsum(r1)))
        cs_w1 = np.concatenate(([0.0], np.cumsum(w1)))
        cs_r0 = np.concatenate(([0.0], np.cumsum(r0)))
        for bd in df_out.loc[df_out["strategy"] == st, "bd"].unique():
            k = int(np.searchsorted(eds, bd, side="left"))
            causal_priors[(st, bd)] = {
                "p_ret": float(cs_r1[k] / (k + 10.0)),
                "p_wr": float((cs_w1[k] + 5.0) / (k + 10.0)),
                "p_t0": float(cs_r0[k] / (k + 10.0)),
            }

    pool_by_code: dict[str, list[tuple[str, str, float]]] = {}
    for r in settled[["c6", "ed", "strategy", "net_ret_030"]].itertuples(index=False):
        pool_by_code.setdefault(r.c6, []).append((r.ed, r.strategy, float(r.net_ret_030)))

    n_rows = len(df_out)
    eb_m3 = np.empty(n_rows, dtype=np.float64)
    eb_m5 = np.empty(n_rows, dtype=np.float64)
    eb_wr3 = np.empty(n_rows, dtype=np.float64)
    eb_t03 = np.empty(n_rows, dtype=np.float64)
    eb_g10_m3 = np.empty(n_rows, dtype=np.float64)
    eb_k1_m5 = np.empty(n_rows, dtype=np.float64)
    eb_k2_m3 = np.empty(n_rows, dtype=np.float64)
    eb_k2_wr3 = np.empty(n_rows, dtype=np.float64)
    eb_zt_r = np.empty(n_rows, dtype=np.float64)
    eb_zt_lb = np.empty(n_rows, dtype=np.float64)
    eb_zt_dm = np.empty(n_rows, dtype=np.float64)
    hp_self_n = np.zeros(n_rows, dtype=np.int32)
    hp_self_r = np.full(n_rows, np.nan, dtype=np.float64)
    hp_self_w = np.full(n_rows, np.nan, dtype=np.float64)
    hp_any_n = np.zeros(n_rows, dtype=np.int32)
    hp_any_r = np.full(n_rows, np.nan, dtype=np.float64)

    for i, r in enumerate(df_out[[
        "strategy", "bd", "c6", "same_scene_n", "same_scene_t1_ret", "same_scene_t1_wr", "same_scene_t0_intr",
        "same_scene_g10_n", "same_scene_g10_t1_ret", "knn1_k5_n", "knn1_k5_t1_ret", "knn2_k5_n", "knn2_k5_t1_ret", "knn2_k5_t1_wr",
        "hist_zt_n", "hist_zt_next1d_ret", "hist_zt_lianban_rate", "hist_zt_damian_rate",
    ]].itertuples(index=False)):
        pri = causal_priors[(r.strategy, r.bd)]
        eb_m3[i] = _eb_shrink(int(r.same_scene_n), float(r.same_scene_t1_ret), pri["p_ret"], 3.0)
        eb_m5[i] = _eb_shrink(int(r.same_scene_n), float(r.same_scene_t1_ret), pri["p_ret"], 5.0)
        eb_wr3[i] = _eb_shrink(int(r.same_scene_n), float(r.same_scene_t1_wr), pri["p_wr"], 3.0)
        eb_t03[i] = _eb_shrink(int(r.same_scene_n), float(r.same_scene_t0_intr), pri["p_t0"], 3.0)
        eb_g10_m3[i] = _eb_shrink(int(r.same_scene_g10_n), float(r.same_scene_g10_t1_ret), pri["p_ret"], 3.0)
        eb_k1_m5[i] = _eb_shrink(int(r.knn1_k5_n), float(r.knn1_k5_t1_ret), pri["p_ret"], 5.0)
        eb_k2_m3[i] = _eb_shrink(int(r.knn2_k5_n), float(r.knn2_k5_t1_ret), pri["p_ret"], 3.0)
        eb_k2_wr3[i] = _eb_shrink(int(r.knn2_k5_n), float(r.knn2_k5_t1_wr), pri["p_wr"], 3.0)
        eb_zt_r[i] = _eb_shrink(int(r.hist_zt_n), float(r.hist_zt_next1d_ret), 0.0, 5.0)
        eb_zt_lb[i] = _eb_shrink(int(r.hist_zt_n), float(r.hist_zt_lianban_rate), 0.25, 5.0)
        eb_zt_dm[i] = _eb_shrink(int(r.hist_zt_n), float(r.hist_zt_damian_rate), 0.25, 5.0)

        recs = pool_by_code.get(r.c6, [])
        sr = [rv for edv, stv, rv in recs if edv < r.bd and stv == r.strategy]
        ar = [rv for edv, stv, rv in recs if edv < r.bd]
        if sr:
            hp_self_n[i] = len(sr)
            hp_self_r[i] = float(np.mean(sr))
            hp_self_w[i] = float(np.mean([x > 0 for x in sr]))
        if ar:
            hp_any_n[i] = len(ar)
            hp_any_r[i] = float(np.mean(ar))

    df_out["same_scene_ret_eb_m3"] = eb_m3
    df_out["same_scene_ret_eb_m5"] = eb_m5
    df_out["same_scene_wr_eb_m3"] = eb_wr3
    df_out["same_scene_t0_eb_m3"] = eb_t03
    df_out["same_scene_g10_ret_eb_m3"] = eb_g10_m3
    df_out["knn1_k5_ret_eb_m5"] = eb_k1_m5
    df_out["knn2_k5_ret_eb_m3"] = eb_k2_m3
    df_out["knn2_k5_wr_eb_m3"] = eb_k2_wr3
    df_out["zt_next1d_ret_eb_m5"] = eb_zt_r
    df_out["zt_lianban_eb_m5"] = eb_zt_lb
    df_out["zt_damian_eb_m5"] = eb_zt_dm
    df_out["hist_pool_self_n"] = hp_self_n
    df_out["hist_pool_self_ret"] = hp_self_r
    df_out["hist_pool_self_wr"] = hp_self_w
    df_out["hist_pool_any_n"] = hp_any_n
    df_out["hist_pool_any_ret"] = hp_any_r

    load_audit = {
        "n_unique_codes_req": len(uniq_c6),
        "n_loaded_stocks": total_loaded,
        "n_in_a_daily": len(ad_all),
        "n_in_a_delisted": len(dl_all),
        "n_missing_stocks": len(set(uniq_c6) - (ad_all | dl_all)),
        "n_delisted_split_gaps_fixed": total_splits,
    }
    cov_audit = {
        "n_pool_rows": int(len(df_out)),
        "n_pass_official": int((df_out["is_pass_official"] == 1).sum()),
        "n_sim_ok": int((df_out["sim_ok"] == 1).sum()),
        "matched_buy_date_bars": int(df_out["matched_bar"].sum()),
        "matched_buy_date_pct": round(float(df_out["matched_bar"].mean() * 100.0), 4),
        "open_pct_max_abs_diff": round(float(df_out["open_pct_abs_diff"].max()), 6),
        "open_pct_gt_1e2_cnt": int((df_out["open_pct_abs_diff"] > 1e-2).sum()),
        "prior_days_min": int(df_out["prior_trading_days"].min()),
        "prior_days_p01": float(df_out["prior_trading_days"].quantile(0.01)),
        "prior_days_p05": float(df_out["prior_trading_days"].quantile(0.05)),
        "prior_days_median": float(df_out["prior_trading_days"].median()),
        "pct_ge_60_prior_days": round(float((df_out["prior_trading_days"] >= 60).mean() * 100.0), 2),
        "pct_ge_250_prior_days": round(float((df_out["prior_trading_days"] >= 250).mean() * 100.0), 2),
        "new_face_rate_zt_pct": round(float((df_out["hist_zt_n"] == 0).mean() * 100.0), 2),
        "new_face_rate_same_scene_pct": round(float((df_out["same_scene_n"] == 0).mean() * 100.0), 2),
        "new_face_rate_knn1_pct": round(float((df_out["knn1_k5_n"] == 0).mean() * 100.0), 2),
        "new_face_rate_knn2_pct": round(float((df_out["knn2_k5_n"] == 0).mean() * 100.0), 2),
        "new_face_same_scene_by_strat": {
            st: {
                "n_all": int(len(g)),
                "n_new_face": int((g["same_scene_n"] == 0).sum()),
                "pct_new_face": round(float((g["same_scene_n"] == 0).mean() * 100.0), 2),
                "pass_n": int((g["is_pass_official"] == 1).sum()),
                "pass_new_face_pct": round(float((g.loc[g["is_pass_official"] == 1, "same_scene_n"] == 0).mean() * 100.0), 2),
            }
            for st, g in df_out.groupby("strategy")
        },
    }
    return df_out, load_audit, cov_audit

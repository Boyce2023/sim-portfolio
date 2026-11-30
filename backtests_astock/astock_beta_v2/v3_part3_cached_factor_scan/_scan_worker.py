#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_scan_worker.py
Isolated per-strategy worker (S1 -> S2 -> S3) executing:
  - Baseline parity verification
  - Stage A (2021-2024 ONLY): vectorized scan over all 327 clean cached factors
  - Stage B (2021-2024 ONLY): exact single-slot 2-tier (w=6,10) & short-horizon simulation
  - Stage C (2025-2026 ONE-SHOT blind test + 2022-2026 5Y) ONLY on locked Stage B finalists
Strictly Peak RSS < 1.8 GB, mmap streaming with immediate release.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _audit_and_catalog import (  # noqa: E402
    build_alignment_map,
    build_clean_catalog,
    load_aligned_rows,
    rss_mb,
)
from _strat_adapters import StrategyAdapter  # noqa: E402

TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
FIVE_Y_START = "2022-01-01"


def compute_day_pct_tails(
    mat: np.ndarray,
    rank_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal day-t cross-sectional rank on eligible pool -> high (>=0.80) and low (<=0.20) tail bool masks.
    Zero future rows/columns accessed.
    """
    R, N = mat.shape
    hi = np.zeros((R, N), dtype=bool)
    lo = np.zeros((R, N), dtype=bool)
    for r in range(R):
        m = rank_pool[r] & np.isfinite(mat[r])
        k = int(m.sum())
        if k < 20:
            continue
        vals = mat[r, m].astype(np.float64)
        if np.all(vals == vals[0]):
            continue
        rk = (rankdata(vals, method="average") - 0.5) / float(k)
        idx_m = np.flatnonzero(m)
        hi[r, idx_m[rk >= 0.80]] = True
        lo[r, idx_m[rk <= 0.20]] = True
    return hi, lo


def summarize_trades(df: pd.DataFrame) -> dict:
    """Compute Buwen North-Star metrics over a trade slice."""
    if df.empty:
        return {
            "n_trades": 0, "td60_cnt": 0, "td60_pct": 0.0,
            "td60_2x_cnt": 0, "td60_2x_pct": 0.0,
            "mfe40_20_pct": 0.0, "med_mfe60_pct": 0.0, "mean_mfe60_pct": 0.0,
            "flop20_lt5_cnt": 0, "flop20_lt5_pct": 0.0,
            "fake_dragon_cnt": 0, "fake_dragon_pct": 0.0,
            "avg_hold_days": 0.0,
        }
    m20 = df["mfe_h_20"].to_numpy(dtype=np.float64)
    m40 = df["mfe_h_40"].to_numpy(dtype=np.float64)
    m60 = df["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = df["vol_x_60"].to_numpy(dtype=np.float64)
    hd = df["hold_days"].to_numpy(dtype=np.float64)

    td60 = np.isfinite(m60) & (m60 >= 40.0)
    td2x = td60 & np.isfinite(vx60) & (vx60 >= 2.0)
    m40_20 = np.isfinite(m40) & (m40 >= 20.0)
    flop20 = np.isfinite(m20) & (m20 < 5.0)
    fake = (np.isfinite(m60) & (m60 < 20.0)) | flop20
    fin60 = m60[np.isfinite(m60)]

    return {
        "n_trades": int(len(df)),
        "td60_cnt": int(td60.sum()),
        "td60_pct": round(float(td60.mean() * 100.0), 2),
        "td60_2x_cnt": int(td2x.sum()),
        "td60_2x_pct": round(float(td2x.mean() * 100.0), 2),
        "mfe40_20_pct": round(float(m40_20.mean() * 100.0), 2),
        "med_mfe60_pct": round(float(np.median(fin60)), 2) if len(fin60) else 0.0,
        "mean_mfe60_pct": round(float(np.mean(fin60)), 2) if len(fin60) else 0.0,
        "flop20_lt5_cnt": int(flop20.sum()),
        "flop20_lt5_pct": round(float(flop20.mean() * 100.0), 2),
        "fake_dragon_cnt": int(fake.sum()),
        "fake_dragon_pct": round(float(fake.mean() * 100.0), 2),
        "avg_hold_days": round(float(np.mean(hd)), 1),
    }


def summarize_short_switched(df_short: pd.DataFrame, std_base_keys: set[tuple[str, str]], short_base_sw_fake_keys: set[tuple[str, str]] | None = None) -> dict:
    """Compute metrics on newly switched trades under shortened holding period."""
    base_st = summarize_trades(df_short)
    if df_short.empty:
        return {
            **base_st,
            "n_switched": 0, "switched_fake_cnt": 0, "switched_fake_pct": 0.0,
            "switched_td2x_cnt": 0, "switched_td2x_pct": 0.0,
            "blocked_base_sw_fake_cnt": len(short_base_sw_fake_keys) if short_base_sw_fake_keys else 0,
        }
    keys = [(str(r.signal_date), str(r.ticker)) for r in df_short.itertuples(index=False)]
    sw_mask = np.array([k not in std_base_keys for k in keys], dtype=bool)
    sw_df = df_short[sw_mask]
    n_sw = int(len(sw_df))
    if n_sw == 0:
        return {
            **base_st,
            "n_switched": 0, "switched_fake_cnt": 0, "switched_fake_pct": 0.0,
            "switched_td2x_cnt": 0, "switched_td2x_pct": 0.0,
            "blocked_base_sw_fake_cnt": len(short_base_sw_fake_keys) if short_base_sw_fake_keys else 0,
        }
    m20 = sw_df["mfe_h_20"].to_numpy(dtype=np.float64)
    m60 = sw_df["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = sw_df["vol_x_60"].to_numpy(dtype=np.float64)
    fake_sw = (np.isfinite(m60) & (m60 < 20.0)) | (np.isfinite(m20) & (m20 < 5.0))
    td2x_sw = np.isfinite(m60) & (m60 >= 40.0) & np.isfinite(vx60) & (vx60 >= 2.0)

    sw_keys_set = {keys[i] for i in np.flatnonzero(sw_mask)}
    blocked_cnt = len(short_base_sw_fake_keys - sw_keys_set) if short_base_sw_fake_keys is not None else 0

    return {
        **base_st,
        "n_switched": n_sw,
        "switched_fake_cnt": int(fake_sw.sum()),
        "switched_fake_pct": round(float(fake_sw.mean() * 100.0), 2),
        "switched_td2x_cnt": int(td2x_sw.sum()),
        "switched_td2x_pct": round(float(td2x_sw.mean() * 100.0), 2),
        "blocked_base_sw_fake_cnt": int(blocked_cnt),
    }


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum(a & b))
    if inter == 0:
        return 0.0
    union = int(np.sum(a | b))
    return float(inter) / float(max(union, 1))


def _greedy_top25(records: list[dict], score_key: str, mask_store: dict[tuple[str, str], np.ndarray], max_k: int = 25) -> list[dict]:
    """Collapse by (family_id, tail_dir), then greedily deduplicate by tail-mask Jaccard < 0.70."""
    by_fam: dict[tuple[str, str], dict] = {}
    for rec in records:
        fk = (rec["family_id"], rec["tail_dir"])
        if fk not in by_fam or rec[score_key] > by_fam[fk][score_key]:
            by_fam[fk] = rec

    ordered = sorted(by_fam.values(), key=lambda x: x[score_key], reverse=True)
    selected: list[dict] = []
    sel_masks: list[np.ndarray] = []
    for rec in ordered:
        mk = mask_store[(rec["factor_id"], rec["tail_dir"])]
        if any(_jaccard(mk, pm) >= 0.70 for pm in sel_masks):
            continue
        selected.append(rec)
        sel_masks.append(mk)
        if len(selected) >= max_k:
            break
    return selected


def run_strategy_scan(strategy: str, out_json: Path) -> dict:
    t0 = time.time()
    catalog, cat_audit = build_clean_catalog()
    ad = StrategyAdapter(strategy, cutoff_date="2026-11-27")
    align_map = build_alignment_map(ad.dates, ad.tickers)

    # Strictly determine 2024-12-31 boundary index; Stage A & Stage B NEVER access indices > is_end_idx!
    is_end_idx = int(np.searchsorted(ad.dates, TUNE_END, side="right")) - 1
    assert str(ad.dates[is_end_idx]) == TUNE_END, f"Expected {TUNE_END}, got {ad.dates[is_end_idx]}"
    active_ts_is = ad.active_ts_all[ad.active_ts_all < is_end_idx]
    ts_to_act_is = {int(ts): r for r, ts in enumerate(active_ts_is)}

    # =========================================================================
    # BASELINE PARITY CHECK (2021-2024 ONLY before Stage A/B; 2025-2026 touched ONLY in Stage C!)
    # =========================================================================
    tr_base_is, _ = ad.simulate(None, {}, is_end_idx, ad.base_max_hold, mfe_end_idx=is_end_idx, collect_nav=False)
    tr_short_is, _ = ad.simulate(None, {}, is_end_idx, ad.short_max_hold, mfe_end_idx=is_end_idx, collect_nav=False)
    st_base_is = summarize_trades(tr_base_is)
    std_base_keys_is = {(str(r.signal_date), str(r.ticker)) for r in tr_base_is.itertuples(index=False)}

    # Identify baseline short-horizon switched fake dragons
    sh_keys_is = [(str(r.signal_date), str(r.ticker)) for r in tr_short_is.itertuples(index=False)]
    sh_fake_flag = ((tr_short_is["mfe_h_60"] < 20.0) | (tr_short_is["mfe_h_20"] < 5.0)).to_numpy() if not tr_short_is.empty else np.array([], dtype=bool)
    short_base_sw_fake_is = {sh_keys_is[i] for i in range(len(sh_keys_is)) if (sh_keys_is[i] not in std_base_keys_is) and bool(sh_fake_flag[i])}
    st_short_is = summarize_short_switched(tr_short_is, std_base_keys_is, short_base_sw_fake_is)

    # =========================================================================
    # STAGE A (2021-2024 ONLY): Stream 327 factors over boundary pool
    # =========================================================================
    t_a0 = time.time()
    bnd = ad.build_boundary_pool(is_end_idx)
    bnd_r = np.array([ts_to_act_is[int(ts)] for ts in bnd["ts"]], dtype=np.int32)
    bnd_c = bnd["j"]

    rank_pool_is = ad.mfe.build_rank_pool(active_ts_is, ad.tickers)
    rank_pool_is[bnd_r, bnd_c] = True

    bnd_td2x = (bnd["mfe60"] >= 40.0) & (bnd["vx60"] >= 2.0)
    bnd_td60 = bnd["mfe60"] >= 40.0
    bnd_m40_20 = bnd["mfe40"] >= 20.0
    bnd_flop20 = bnd["mfe20"] < 5.0
    bnd_fake = (bnd["mfe60"] < 20.0) | bnd_flop20

    # Separate true actionable zones:
    # - Bonus zone: [thr - 10, thr + 6] (threshold promotion + near-thr re-ranking)
    # - Penalty zone: [thr, thr + 12] (passing stocks that -6/-10 can disqualify or demote)
    m_bzone = bnd["score"] <= (ad.thr + 6)
    m_pzone = (bnd["score"] >= ad.thr) & (bnd["score"] <= (ad.thr + 12))
    if int(m_pzone.sum()) < 25:
        m_pzone = bnd["score"] >= ad.thr
    min_tail_b = 12 if strategy == "S1" else 35
    min_tail_p = 8 if strategy == "S1" else 20

    bonus_cands_a: list[dict] = []
    penalty_cands_a: list[dict] = []
    bnd_mask_store: dict[tuple[str, str], np.ndarray] = {}

    for item in catalog:
        fid = item["factor_id"]
        src_k = item["source_cache"]
        mat = load_aligned_rows(item["file_path"], align_map[src_k], active_ts_is)
        hi_m, lo_m = compute_day_pct_tails(mat, rank_pool_is)
        del mat

        for t_dir, tail_2d in (("HIGH", hi_m), ("LOW", lo_m)):
            t_vec = tail_2d[bnd_r, bnd_c]

            # 1) Bonus evaluation strictly in actionable bonus zone
            tb = t_vec & m_bzone
            rb = (~t_vec) & m_bzone
            nb_t, nb_r = int(tb.sum()), int(rb.sum())
            if nb_t >= min_tail_b and nb_r >= min_tail_b:
                td2x_t, td2x_r = float(bnd_td2x[tb].mean() * 100.0), float(bnd_td2x[rb].mean() * 100.0)
                td60_t, td60_r = float(bnd_td60[tb].mean() * 100.0), float(bnd_td60[rb].mean() * 100.0)
                m40_t, m40_r = float(bnd_m40_20[tb].mean() * 100.0), float(bnd_m40_20[rb].mean() * 100.0)
                flp_t, flp_r = float(bnd_flop20[tb].mean() * 100.0), float(bnd_flop20[rb].mean() * 100.0)
                fak_t, fak_r = float(bnd_fake[tb].mean() * 100.0), float(bnd_fake[rb].mean() * 100.0)
                med_t, med_r = float(np.median(bnd["mfe60"][tb])), float(np.median(bnd["mfe60"][rb]))

                l_td2x, l_td60, l_m40 = td2x_t - td2x_r, td60_t - td60_r, m40_t - m40_r
                l_flp, l_fak, l_med = flp_t - flp_r, fak_t - fak_r, med_t - med_r
                if l_td2x > 0.0 or (l_td60 > 0.0 and l_m40 > 0.0):
                    b_sc = l_td2x + 0.5 * l_td60 + 0.3 * l_m40 + 0.15 * l_med - 0.3 * max(0.0, l_flp)
                    if b_sc > 0.0:
                        bonus_cands_a.append({
                            "factor_id": fid, "source_cache": src_k, "family_id": item["family_id"],
                            "cn_desc": item["cn_desc"], "file_path": item["file_path"],
                            "tail_dir": t_dir, "n_bnd_tail": nb_t,
                            "bnd_td60_2x_pct": round(td2x_t, 2), "lift_td60_2x_pp": round(l_td2x, 2),
                            "bnd_td60_pct": round(td60_t, 2), "lift_td60_pp": round(l_td60, 2),
                            "bnd_m40_20_pct": round(m40_t, 2), "lift_m40_20_pp": round(l_m40, 2),
                            "bnd_med60_pct": round(med_t, 2), "lift_med60_pp": round(l_med, 2),
                            "bnd_flop20_pct": round(flp_t, 2), "lift_flop20_pp": round(l_flp, 2),
                            "bnd_fake_pct": round(fak_t, 2), "lift_fake_pp": round(l_fak, 2),
                            "stage_a_bonus_score": round(b_sc, 3),
                        })
                        if (fid, t_dir) not in bnd_mask_store:
                            bnd_mask_store[(fid, t_dir)] = t_vec.copy()

            # 2) Penalty evaluation strictly in actionable penalty zone (score >= thr)
            tp = t_vec & m_pzone
            rp = (~t_vec) & m_pzone
            np_t, np_r = int(tp.sum()), int(rp.sum())
            if np_t >= min_tail_p and np_r >= min_tail_p:
                td2x_t, td2x_r = float(bnd_td2x[tp].mean() * 100.0), float(bnd_td2x[rp].mean() * 100.0)
                td60_t, td60_r = float(bnd_td60[tp].mean() * 100.0), float(bnd_td60[rp].mean() * 100.0)
                m40_t, m40_r = float(bnd_m40_20[tp].mean() * 100.0), float(bnd_m40_20[rp].mean() * 100.0)
                flp_t, flp_r = float(bnd_flop20[tp].mean() * 100.0), float(bnd_flop20[rp].mean() * 100.0)
                fak_t, fak_r = float(bnd_fake[tp].mean() * 100.0), float(bnd_fake[rp].mean() * 100.0)
                med_t, med_r = float(np.median(bnd["mfe60"][tp])), float(np.median(bnd["mfe60"][rp]))

                l_td2x, l_td60, l_m40 = td2x_t - td2x_r, td60_t - td60_r, m40_t - m40_r
                l_flp, l_fak, l_med = flp_t - flp_r, fak_t - fak_r, med_t - med_r
                if l_fak > 0.0 or l_flp > 0.0:
                    p_sc = l_fak + 0.6 * l_flp - 0.4 * max(0.0, l_td2x)
                    if p_sc > 0.0:
                        penalty_cands_a.append({
                            "factor_id": fid, "source_cache": src_k, "family_id": item["family_id"],
                            "cn_desc": item["cn_desc"], "file_path": item["file_path"],
                            "tail_dir": t_dir, "n_bnd_tail": np_t,
                            "bnd_td60_2x_pct": round(td2x_t, 2), "lift_td60_2x_pp": round(l_td2x, 2),
                            "bnd_td60_pct": round(td60_t, 2), "lift_td60_pp": round(l_td60, 2),
                            "bnd_m40_20_pct": round(m40_t, 2), "lift_m40_20_pp": round(l_m40, 2),
                            "bnd_med60_pct": round(med_t, 2), "lift_med60_pp": round(l_med, 2),
                            "bnd_flop20_pct": round(flp_t, 2), "lift_flop20_pp": round(l_flp, 2),
                            "bnd_fake_pct": round(fak_t, 2), "lift_fake_pp": round(l_fak, 2),
                            "stage_a_penalty_score": round(p_sc, 3),
                        })
                        if (fid, t_dir) not in bnd_mask_store:
                            bnd_mask_store[(fid, t_dir)] = t_vec.copy()

        del hi_m, lo_m

    top25_bonus = _greedy_top25(bonus_cands_a, "stage_a_bonus_score", bnd_mask_store, max_k=25)
    top25_penalty = _greedy_top25(penalty_cands_a, "stage_a_penalty_score", bnd_mask_store, max_k=25)
    bnd_mask_store.clear()
    gc.collect()
    t_a_sec = round(time.time() - t_a0, 1)

    # =========================================================================
    # STAGE B (2021-2024 ONLY): 2-tier exact simulations + short-horizon test
    # =========================================================================
    t_b0 = time.time()
    ts_slices_is, flat_ts_is, flat_j_is = ad.build_cand_index_map(is_end_idx)
    flat_r_is = np.array([ts_to_act_is[int(ts)] for ts in flat_ts_is], dtype=np.int32)

    stage_b_items = [("BONUS", r) for r in top25_bonus] + [("PENALTY", r) for r in top25_penalty]
    unique_fids = sorted({r["factor_id"]: r for _, r in stage_b_items}.values(), key=lambda x: x["factor_id"])

    # Extract 1D tail masks ONLY on flat candidate arrays (< 3 MB total!)
    cand_masks_is: dict[tuple[str, str], np.ndarray] = {}
    for item in unique_fids:
        fid = item["factor_id"]
        src_k = item["source_cache"]
        mat = load_aligned_rows(item["file_path"], align_map[src_k], active_ts_is)
        hi_m, lo_m = compute_day_pct_tails(mat, rank_pool_is)
        del mat
        cand_masks_is[(fid, "HIGH")] = hi_m[flat_r_is, flat_j_is]
        cand_masks_is[(fid, "LOW")] = lo_m[flat_r_is, flat_j_is]
        del hi_m, lo_m
    gc.collect()

    min_n_bonus = 7 if strategy == "S1" else (18 if strategy == "S2" else 15)
    min_n_pen = 6 if strategy == "S1" else (16 if strategy == "S2" else 14)
    min_n_short = 6 if strategy == "S1" else (18 if strategy == "S2" else 15)

    stage_b_rows: list[dict] = []
    short_rows_is: list[dict] = []

    for role, rec in stage_b_items:
        fid = rec["factor_id"]
        t_dir = rec["tail_dir"]
        mask_1d = cand_masks_is[(fid, t_dir)]
        sign = 1 if role == "BONUS" else -1

        res_tiers = {}
        res_short = {}
        for w in (6, 10):
            delta = (mask_1d.astype(np.int16) * (sign * w))
            tr_std, _ = ad.simulate(delta, ts_slices_is, is_end_idx, ad.base_max_hold, mfe_end_idx=is_end_idx, collect_nav=False)
            tr_sh, _ = ad.simulate(delta, ts_slices_is, is_end_idx, ad.short_max_hold, mfe_end_idx=is_end_idx, collect_nav=False)
            st_std = summarize_trades(tr_std)
            st_sh = summarize_short_switched(tr_sh, std_base_keys_is, short_base_sw_fake_is)
            k_std = {(str(r.signal_date), str(r.ticker)) for r in tr_std.itertuples(index=False)}
            st_std["n_diff_vs_base"] = len(k_std ^ std_base_keys_is)
            k_sh = {(str(r.signal_date), str(r.ticker)) for r in tr_sh.itertuples(index=False)}
            st_sh["n_diff_vs_short_base"] = len(k_sh ^ set(sh_keys_is))
            res_tiers[w] = st_std
            res_short[w] = st_sh

        w6, w10 = res_tiers[6], res_tiers[10]
        s6, s10 = res_short[6], res_short[10]

        # Check 2-tier consistency & lock criteria strictly on 2021-2024
        if role == "BONUS":
            two_tier_ok = (
                (w6["n_trades"] >= min_n_bonus and w10["n_trades"] >= min_n_bonus)
                and (w6["n_diff_vs_base"] > 0 and w10["n_diff_vs_base"] > 0)
                and (w6["td60_2x_pct"] >= st_base_is["td60_2x_pct"] - 0.5)
                and (w10["td60_2x_pct"] >= st_base_is["td60_2x_pct"] - 0.5)
                and (w6["td60_pct"] >= st_base_is["td60_pct"] - 0.5)
                and (w10["td60_pct"] >= st_base_is["td60_pct"] - 0.5)
                and (w6["flop20_lt5_pct"] <= st_base_is["flop20_lt5_pct"] + 4.0)
                and (w10["flop20_lt5_pct"] <= st_base_is["flop20_lt5_pct"] + 4.0)
                and (
                    0.5 * (w6["td60_2x_pct"] + w10["td60_2x_pct"]) > st_base_is["td60_2x_pct"] + 0.5
                    or 0.5 * (w6["td60_pct"] + w10["td60_pct"]) > st_base_is["td60_pct"] + 0.5
                    or (
                        0.5 * (w6["n_trades"] + w10["n_trades"]) > st_base_is["n_trades"]
                        and 0.5 * (w6["td60_2x_pct"] + w10["td60_2x_pct"]) >= st_base_is["td60_2x_pct"]
                    )
                )
            )
            score_b = (
                0.5 * ((w6["td60_2x_pct"] - st_base_is["td60_2x_pct"]) + (w10["td60_2x_pct"] - st_base_is["td60_2x_pct"]))
                + 0.4 * 0.5 * ((w6["td60_pct"] - st_base_is["td60_pct"]) + (w10["td60_pct"] - st_base_is["td60_pct"]))
                + 0.2 * 0.5 * ((w6["mfe40_20_pct"] - st_base_is["mfe40_20_pct"]) + (w10["mfe40_20_pct"] - st_base_is["mfe40_20_pct"]))
                + (1.5 if (0.5 * (w6["n_trades"] + w10["n_trades"]) > st_base_is["n_trades"]) else 0.0)
                - 0.25 * max(0.0, 0.5 * (w6["flop20_lt5_pct"] + w10["flop20_lt5_pct"]) - st_base_is["flop20_lt5_pct"])
            )
            # Pick best robust weight (prefer w=6 on tie; avoid w with diff==0)
            sc6 = (w6["td60_2x_pct"] - st_base_is["td60_2x_pct"]) + 0.5 * (w6["td60_pct"] - st_base_is["td60_pct"]) + (0.5 if w6["n_trades"] > st_base_is["n_trades"] else 0.0)
            sc10 = (w10["td60_2x_pct"] - st_base_is["td60_2x_pct"]) + 0.5 * (w10["td60_pct"] - st_base_is["td60_pct"]) + (0.5 if w10["n_trades"] > st_base_is["n_trades"] else 0.0)
            best_w = 10 if ((w6["n_diff_vs_base"] == 0 and w10["n_diff_vs_base"] > 0) or (sc10 > sc6 + 0.1 and w10["n_trades"] >= min_n_bonus)) else 6
        else:
            two_tier_ok = (
                (w6["n_trades"] >= min_n_pen and w10["n_trades"] >= min_n_pen)
                and (w6["n_diff_vs_base"] > 0 and w10["n_diff_vs_base"] > 0)
                and (w6["fake_dragon_pct"] <= st_base_is["fake_dragon_pct"])
                and (w10["fake_dragon_pct"] <= st_base_is["fake_dragon_pct"])
                and (w6["flop20_lt5_pct"] <= st_base_is["flop20_lt5_pct"] + 0.5)
                and (w10["flop20_lt5_pct"] <= st_base_is["flop20_lt5_pct"] + 0.5)
                and (w6["td60_2x_pct"] >= st_base_is["td60_2x_pct"] - 1.5)
                and (w10["td60_2x_pct"] >= st_base_is["td60_2x_pct"] - 1.5)
                and (0.5 * (w6["td60_2x_pct"] + w10["td60_2x_pct"]) >= st_base_is["td60_2x_pct"])
                and (
                    0.5 * (w6["fake_dragon_pct"] + w10["fake_dragon_pct"]) < st_base_is["fake_dragon_pct"] - 0.8
                    or 0.5 * (w6["flop20_lt5_pct"] + w10["flop20_lt5_pct"]) < st_base_is["flop20_lt5_pct"] - 0.8
                    or 0.5 * (w6["td60_2x_pct"] + w10["td60_2x_pct"]) > st_base_is["td60_2x_pct"] + 2.0
                )
            )
            score_b = (
                0.5 * ((st_base_is["fake_dragon_pct"] - w6["fake_dragon_pct"]) + (st_base_is["fake_dragon_pct"] - w10["fake_dragon_pct"]))
                + 0.5 * 0.5 * ((st_base_is["flop20_lt5_pct"] - w6["flop20_lt5_pct"]) + (st_base_is["flop20_lt5_pct"] - w10["flop20_lt5_pct"]))
                + 0.6 * 0.5 * ((w6["td60_2x_pct"] - st_base_is["td60_2x_pct"]) + (w10["td60_2x_pct"] - st_base_is["td60_2x_pct"]))
            )
            sc6 = (st_base_is["fake_dragon_pct"] - w6["fake_dragon_pct"]) + 0.6 * (st_base_is["flop20_lt5_pct"] - w6["flop20_lt5_pct"]) + 0.5 * (w6["td60_2x_pct"] - st_base_is["td60_2x_pct"])
            sc10 = (st_base_is["fake_dragon_pct"] - w10["fake_dragon_pct"]) + 0.6 * (st_base_is["flop20_lt5_pct"] - w10["flop20_lt5_pct"]) + 0.5 * (w10["td60_2x_pct"] - st_base_is["td60_2x_pct"])
            best_w = 10 if ((w6["n_diff_vs_base"] == 0 and w10["n_diff_vs_base"] > 0) or (sc10 > sc6 + 0.1 and w10["n_trades"] >= min_n_pen)) else 6

        # Short-horizon anti-fake-dragon criterion (evaluated on ALL 50 candidates!)
        short_ok = (
            (s6["n_trades"] >= min_n_short and s10["n_trades"] >= min_n_short)
            and (s6["n_diff_vs_short_base"] > 0 and s10["n_diff_vs_short_base"] > 0)
            and (s6["fake_dragon_pct"] <= st_short_is["fake_dragon_pct"] + 1.0)
            and (s10["fake_dragon_pct"] <= st_short_is["fake_dragon_pct"] + 1.0)
            and (0.5 * (s6["fake_dragon_pct"] + s10["fake_dragon_pct"]) <= st_short_is["fake_dragon_pct"])
            and (s6["td60_2x_pct"] >= st_short_is["td60_2x_pct"] - 1.0)
            and (s10["td60_2x_pct"] >= st_short_is["td60_2x_pct"] - 1.0)
            and (
                0.5 * (s6["fake_dragon_pct"] + s10["fake_dragon_pct"]) < st_short_is["fake_dragon_pct"] - 1.5
                or (
                    0.5 * (s6["switched_fake_pct"] + s10["switched_fake_pct"]) < st_short_is["switched_fake_pct"] - 5.0
                    and 0.5 * (s6["td60_2x_pct"] + s10["td60_2x_pct"]) >= st_short_is["td60_2x_pct"]
                )
                or (
                    0.5 * (s6["td60_2x_pct"] + s10["td60_2x_pct"]) > st_short_is["td60_2x_pct"] + 1.5
                    and 0.5 * (s6["fake_dragon_pct"] + s10["fake_dragon_pct"]) <= st_short_is["fake_dragon_pct"]
                )
            )
        )
        short_sc = (
            0.5 * ((st_short_is["fake_dragon_pct"] - s6["fake_dragon_pct"]) + (st_short_is["fake_dragon_pct"] - s10["fake_dragon_pct"]))
            + 0.5 * 0.5 * ((st_short_is["switched_fake_pct"] - s6["switched_fake_pct"]) + (st_short_is["switched_fake_pct"] - s10["switched_fake_pct"]))
            + 0.6 * 0.5 * ((s6["td60_2x_pct"] - st_short_is["td60_2x_pct"]) + (s10["td60_2x_pct"] - st_short_is["td60_2x_pct"]))
        )
        sh6 = (st_short_is["fake_dragon_pct"] - s6["fake_dragon_pct"]) + 0.4 * (st_short_is["switched_fake_pct"] - s6["switched_fake_pct"]) + 0.6 * (s6["td60_2x_pct"] - st_short_is["td60_2x_pct"])
        sh10 = (st_short_is["fake_dragon_pct"] - s10["fake_dragon_pct"]) + 0.4 * (st_short_is["switched_fake_pct"] - s10["switched_fake_pct"]) + 0.6 * (s10["td60_2x_pct"] - st_short_is["td60_2x_pct"])
        best_sh_w = 10 if ((s6["n_diff_vs_short_base"] == 0 and s10["n_diff_vs_short_base"] > 0) or (sh10 > sh6 + 0.1 and s10["n_trades"] >= min_n_short)) else 6

        chosen_std = res_tiers[best_w]
        chosen_sh = res_short[best_sh_w]
        win_both = bool(
            (chosen_std["n_trades"] > st_base_is["n_trades"])
            and (chosen_std["td60_2x_pct"] >= st_base_is["td60_2x_pct"])
            and (chosen_std["td60_pct"] >= st_base_is["td60_pct"])
        )

        row_b = {
            "strategy": strategy,
            "role": role,
            "factor_id": fid,
            "source_cache": rec["source_cache"],
            "family_id": rec["family_id"],
            "cn_desc": rec["cn_desc"],
            "file_path": rec["file_path"],
            "tail_dir": t_dir,
            "locked_weight": int(sign * best_w),
            "stage_b_pass_is": bool(two_tier_ok),
            "stage_b_score": round(score_b, 3),
            "is_win_win_count_rate": win_both,
            "w6_is_n": w6["n_trades"], "w6_is_td60_2x": w6["td60_2x_pct"], "w6_is_fake": w6["fake_dragon_pct"], "w6_is_flop20": w6["flop20_lt5_pct"],
            "w10_is_n": w10["n_trades"], "w10_is_td60_2x": w10["td60_2x_pct"], "w10_is_fake": w10["fake_dragon_pct"], "w10_is_flop20": w10["flop20_lt5_pct"],
            **{f"is_21_24_{k}": v for k, v in chosen_std.items()},
            "short_pass_is": bool(short_ok),
            "short_locked_weight": int(sign * best_sh_w),
            "short_score_is": round(short_sc, 3),
            **{f"short_is_{k}": v for k, v in chosen_sh.items()},
        }
        stage_b_rows.append(row_b)
        short_rows_is.append(row_b)

    # Lock Top 5 Bonus + Top 5 Penalty + Top 3 Short-Horizon strictly from 2021-2024 passers!
    passed_bonus = sorted([r for r in stage_b_rows if r["role"] == "BONUS" and r["stage_b_pass_is"]], key=lambda x: x["stage_b_score"], reverse=True)
    passed_penalty = sorted([r for r in stage_b_rows if r["role"] == "PENALTY" and r["stage_b_pass_is"]], key=lambda x: x["stage_b_score"], reverse=True)
    passed_short = sorted([r for r in short_rows_is if r["short_pass_is"]], key=lambda x: x["short_score_is"], reverse=True)

    # Deduplicate Top 3 short-horizon by (factor_id, tail_dir)
    locked_bonus = passed_bonus[:5]
    locked_penalty = passed_penalty[:5]
    locked_short: list[dict] = []
    seen_sh = set()
    for r in passed_short:
        k_sh = (r["factor_id"], r["tail_dir"])
        if k_sh not in seen_sh:
            locked_short.append(r)
            seen_sh.add(k_sh)
        if len(locked_short) >= 3:
            break

    # Top 1 Orthogonal Combo (strictly selected on 2021-2024!)
    combo_spec = None
    if locked_bonus and locked_penalty:
        best_pair = None
        for b_r in locked_bonus:
            mb = cand_masks_is[(b_r["factor_id"], b_r["tail_dir"])]
            for p_r in locked_penalty:
                mp = cand_masks_is[(p_r["factor_id"], p_r["tail_dir"])]
                jac = _jaccard(mb, mp)
                pair_sc = b_r["stage_b_score"] + p_r["stage_b_score"] - (50.0 if jac >= 0.35 else 0.0)
                if best_pair is None or pair_sc > best_pair[0]:
                    best_pair = (pair_sc, jac, b_r, p_r)
        if best_pair is not None:
            _, jac, b_r, p_r = best_pair
            delta_c = (
                cand_masks_is[(b_r["factor_id"], b_r["tail_dir"])].astype(np.int16) * int(b_r["locked_weight"])
                + cand_masks_is[(p_r["factor_id"], p_r["tail_dir"])].astype(np.int16) * int(p_r["locked_weight"])
            )
            tr_c_is, _ = ad.simulate(delta_c, ts_slices_is, is_end_idx, ad.base_max_hold, mfe_end_idx=is_end_idx, collect_nav=False)
            tr_c_sh, _ = ad.simulate(delta_c, ts_slices_is, is_end_idx, ad.short_max_hold, mfe_end_idx=is_end_idx, collect_nav=False)
            st_c_is = summarize_trades(tr_c_is)
            st_c_sh = summarize_short_switched(tr_c_sh, std_base_keys_is, short_base_sw_fake_is)
            combo_spec = {
                "bonus_item": b_r,
                "penalty_item": p_r,
                "jaccard_is": round(jac, 4),
                "is_21_24": st_c_is,
                "short_is": st_c_sh,
            }

    cand_masks_is.clear()
    del rank_pool_is
    gc.collect()
    t_b_sec = round(time.time() - t_b0, 1)

    # =========================================================================
    # STAGE C (ONE-SHOT 2025-2026 BLIND TEST + 2022-2026 5Y) ONLY ON LOCKED FINALISTS!
    # =========================================================================
    t_c0 = time.time()
    full_end_idx = ad.T - 1
    active_ts_all = ad.active_ts_all
    ts_to_act_all = {int(ts): r for r, ts in enumerate(active_ts_all)}
    ts_slices_all, flat_ts_all, flat_j_all = ad.build_cand_index_map(full_end_idx)
    flat_r_all = np.array([ts_to_act_all[int(ts)] for ts in flat_ts_all], dtype=np.int32)
    rank_pool_all = ad.mfe.build_rank_pool(active_ts_all, ad.tickers)
    rank_pool_all[flat_r_all, flat_j_all] = True

    # Baseline full 2021-2026
    tr_base_all, _ = ad.simulate(None, ts_slices_all, full_end_idx, ad.base_max_hold, collect_nav=False)
    tr_short_all, _ = ad.simulate(None, ts_slices_all, full_end_idx, ad.short_max_hold, collect_nav=False)

    def _split_windows(df: pd.DataFrame) -> dict[str, dict]:
        if df.empty:
            return {"is_21_24": summarize_trades(df), "oos_25_26": summarize_trades(df), "five_y_22_26": summarize_trades(df)}
        return {
            "is_21_24": summarize_trades(df[df["signal_date"] <= TUNE_END]),
            "oos_25_26": summarize_trades(df[df["signal_date"] >= BLIND_START]),
            "five_y_22_26": summarize_trades(df[df["signal_date"] >= FIVE_Y_START]),
        }

    def _split_short(df_sh: pd.DataFrame, std_keys_all: set[tuple[str, str]], base_sh_df: pd.DataFrame) -> dict[str, dict]:
        out_w = {}
        for wk, cond in [
            ("is_21_24", lambda d: d["signal_date"] <= TUNE_END),
            ("oos_25_26", lambda d: d["signal_date"] >= BLIND_START),
            ("five_y_22_26", lambda d: d["signal_date"] >= FIVE_Y_START),
        ]:
            sub_sh = df_sh[cond(df_sh)] if not df_sh.empty else df_sh
            sub_b = base_sh_df[cond(base_sh_df)] if not base_sh_df.empty else base_sh_df
            b_keys = [(str(r.signal_date), str(r.ticker)) for r in sub_b.itertuples(index=False)]
            b_fake = ((sub_b["mfe_h_60"] < 20.0) | (sub_b["mfe_h_20"] < 5.0)).to_numpy() if not sub_b.empty else np.array([], dtype=bool)
            sw_fake_base = {b_keys[i] for i in range(len(b_keys)) if (b_keys[i] not in std_keys_all) and bool(b_fake[i])}
            out_w[wk] = summarize_short_switched(sub_sh, std_keys_all, sw_fake_base)
        return out_w

    std_base_keys_all = {(str(r.signal_date), str(r.ticker)) for r in tr_base_all.itertuples(index=False)}
    base_full_stats = _split_windows(tr_base_all)
    short_base_full_stats = _split_short(tr_short_all, std_base_keys_all, tr_short_all)

    # Collect unique locked factor files to stream ONCE for Stage C
    locked_items = locked_bonus + locked_penalty + locked_short
    uniq_locked = {r["factor_id"]: r for r in locked_items}
    cand_masks_all: dict[tuple[str, str], np.ndarray] = {}
    for fid, item in uniq_locked.items():
        mat = load_aligned_rows(item["file_path"], align_map[item["source_cache"]], active_ts_all)
        hi_m, lo_m = compute_day_pct_tails(mat, rank_pool_all)
        del mat
        cand_masks_all[(fid, "HIGH")] = hi_m[flat_r_all, flat_j_all]
        cand_masks_all[(fid, "LOW")] = lo_m[flat_r_all, flat_j_all]
        del hi_m, lo_m
    del rank_pool_all
    gc.collect()

    def _eval_oos_survival(role: str, oos_s: dict, base_oos: dict, oos_trades: pd.DataFrame, base_oos_trades: pd.DataFrame) -> tuple[bool, str]:
        k_v = {(str(r.signal_date), str(r.ticker)) for r in oos_trades.itertuples(index=False)} if not oos_trades.empty else set()
        k_b = {(str(r.signal_date), str(r.ticker)) for r in base_oos_trades.itertuples(index=False)} if not base_oos_trades.empty else set()
        changed = (k_v != k_b)
        if not changed:
            return False, "ZERO_OOS_DIFF"
        if role in ("BONUS", "COMBO"):
            if oos_s["n_trades"] < max(2, base_oos["n_trades"] - 1):
                return False, "OOS_TOO_FEW"
            if base_oos["td60_2x_pct"] == 0.0:
                ok = (oos_s["td60_2x_pct"] > 0.0) or (oos_s["td60_pct"] > 0.0) or (
                    oos_s["mfe40_20_pct"] >= base_oos["mfe40_20_pct"] and oos_s["med_mfe60_pct"] > base_oos["med_mfe60_pct"] + 2.0 and oos_s["fake_dragon_pct"] <= base_oos["fake_dragon_pct"]
                )
            else:
                ok = (oos_s["td60_2x_pct"] >= base_oos["td60_2x_pct"]) and (oos_s["fake_dragon_pct"] <= base_oos["fake_dragon_pct"] + 2.0) and (
                    oos_s["td60_2x_pct"] > base_oos["td60_2x_pct"] or oos_s["n_trades"] > base_oos["n_trades"] or oos_s["fake_dragon_pct"] < base_oos["fake_dragon_pct"]
                )
            return ok, ("SURVIVED_OOS" if ok else "OOS_DEGRADED")
        else:  # PENALTY
            if oos_s["n_trades"] < max(2, base_oos["n_trades"] - 3):
                return False, "OOS_TOO_FEW"
            ok = (
                (oos_s["td60_2x_pct"] >= base_oos["td60_2x_pct"] - 1.0)
                and (oos_s["fake_dragon_pct"] <= base_oos["fake_dragon_pct"])
                and (oos_s["flop20_lt5_pct"] <= base_oos["flop20_lt5_pct"] + 2.0)
                and (
                    oos_s["fake_dragon_pct"] < base_oos["fake_dragon_pct"]
                    or oos_s["flop20_lt5_pct"] < base_oos["flop20_lt5_pct"]
                    or (oos_s["td60_2x_pct"] > base_oos["td60_2x_pct"] + 1.0 and oos_s["med_mfe60_pct"] >= base_oos["med_mfe60_pct"])
                )
            )
            return ok, ("SURVIVED_OOS" if ok else "OOS_DEGRADED")

    base_oos_df = tr_base_all[tr_base_all["signal_date"] >= BLIND_START]
    base_sh_oos_df = tr_short_all[tr_short_all["signal_date"] >= BLIND_START]

    # Run Stage C for locked Bonus & Penalty
    stage_c_map: dict[tuple[str, str, str], dict] = {}
    for row in locked_bonus + locked_penalty:
        fid, t_dir, role = row["factor_id"], row["tail_dir"], row["role"]
        w_signed = int(row["locked_weight"])
        delta_all = cand_masks_all[(fid, t_dir)].astype(np.int16) * w_signed
        tr_all, _ = ad.simulate(delta_all, ts_slices_all, full_end_idx, ad.base_max_hold, collect_nav=False)
        wins = _split_windows(tr_all)
        tr_oos_df = tr_all[tr_all["signal_date"] >= BLIND_START]
        surv_ok, surv_tag = _eval_oos_survival(role, wins["oos_25_26"], base_full_stats["oos_25_26"], tr_oos_df, base_oos_df)
        win_both_5y = (
            (wins["five_y_22_26"]["n_trades"] > base_full_stats["five_y_22_26"]["n_trades"])
            and (wins["five_y_22_26"]["td60_2x_pct"] >= base_full_stats["five_y_22_26"]["td60_2x_pct"])
        )
        row["stage_c_entered"] = True
        row["oos_survived"] = bool(surv_ok)
        row["oos_status"] = surv_tag
        row["five_y_win_win_count_rate"] = bool(win_both_5y)
        for wk in ("oos_25_26", "five_y_22_26"):
            for mk, mv in wins[wk].items():
                row[f"{wk}_{mk}"] = mv
        stage_c_map[(role, fid, t_dir)] = row

    # Run Stage C for locked Short-Horizon Top 3
    short_final_rows: list[dict] = []
    for row in locked_short:
        fid, t_dir, role = row["factor_id"], row["tail_dir"], row["role"]
        w_signed = int(row["short_locked_weight"])
        delta_all = cand_masks_all[(fid, t_dir)].astype(np.int16) * w_signed
        tr_sh_all, _ = ad.simulate(delta_all, ts_slices_all, full_end_idx, ad.short_max_hold, collect_nav=False)
        sh_wins = _split_short(tr_sh_all, std_base_keys_all, tr_short_all)
        tr_sh_oos = tr_sh_all[tr_sh_all["signal_date"] >= BLIND_START]
        k_v = {(str(r.signal_date), str(r.ticker)) for r in tr_sh_oos.itertuples(index=False)} if not tr_sh_oos.empty else set()
        k_b = {(str(r.signal_date), str(r.ticker)) for r in base_sh_oos_df.itertuples(index=False)} if not base_sh_oos_df.empty else set()
        b_oos = short_base_full_stats["oos_25_26"]
        v_oos = sh_wins["oos_25_26"]
        if k_v == k_b:
            sh_surv, sh_tag = False, "ZERO_OOS_DIFF"
        elif b_oos["td60_2x_pct"] == 0.0 and b_oos["fake_dragon_pct"] == 0.0:
            sh_surv = (v_oos["n_trades"] >= max(2, b_oos["n_trades"] - 2)) and (v_oos["td60_2x_pct"] > 0.0)
            sh_tag = "SURVIVED_OOS" if sh_surv else "OOS_DEGRADED"
        else:
            sh_surv = (
                v_oos["n_trades"] >= max(2, b_oos["n_trades"] - 3)
                and v_oos["td60_2x_pct"] >= b_oos["td60_2x_pct"]
                and v_oos["fake_dragon_pct"] <= b_oos["fake_dragon_pct"] + 1.0
                and v_oos["med_mfe60_pct"] >= b_oos["med_mfe60_pct"] - 5.0
                and (
                    v_oos["fake_dragon_pct"] < b_oos["fake_dragon_pct"]
                    or v_oos["switched_fake_pct"] < b_oos["switched_fake_pct"]
                    or v_oos["td60_2x_pct"] > b_oos["td60_2x_pct"]
                )
            )
            sh_tag = "SURVIVED_OOS" if sh_surv else "OOS_DEGRADED"
        sh_rec = {
            "strategy": strategy,
            "horizon_days": ad.short_max_hold,
            "role": role,
            "factor_id": fid,
            "source_cache": row["source_cache"],
            "cn_desc": row["cn_desc"],
            "tail_dir": t_dir,
            "short_locked_weight": w_signed,
            "short_pass_is": True,
            "short_oos_survived": bool(sh_surv),
            "short_oos_status": sh_tag,
            **{f"is_21_24_{k}": v for k, v in sh_wins["is_21_24"].items()},
            **{f"oos_25_26_{k}": v for k, v in v_oos.items()},
            **{f"five_y_22_26_{k}": v for k, v in sh_wins["five_y_22_26"].items()},
        }
        short_final_rows.append(sh_rec)

    # Run Stage C for Top 1 Orthogonal Combo
    combo_out = None
    if combo_spec is not None:
        b_r, p_r = combo_spec["bonus_item"], combo_spec["penalty_item"]
        delta_c_all = (
            cand_masks_all[(b_r["factor_id"], b_r["tail_dir"])].astype(np.int16) * int(b_r["locked_weight"])
            + cand_masks_all[(p_r["factor_id"], p_r["tail_dir"])].astype(np.int16) * int(p_r["locked_weight"])
        )
        tr_c_all, _ = ad.simulate(delta_c_all, ts_slices_all, full_end_idx, ad.base_max_hold, collect_nav=False)
        tr_c_sh_all, _ = ad.simulate(delta_c_all, ts_slices_all, full_end_idx, ad.short_max_hold, collect_nav=False)
        c_wins = _split_windows(tr_c_all)
        c_sh_wins = _split_short(tr_c_sh_all, std_base_keys_all, tr_short_all)
        c_oos_df = tr_c_all[tr_c_all["signal_date"] >= BLIND_START]
        c_surv, c_tag = _eval_oos_survival("COMBO", c_wins["oos_25_26"], base_full_stats["oos_25_26"], c_oos_df, base_oos_df)
        combo_out = {
            "strategy": strategy,
            "role": "COMBO",
            "factor_id": f"{b_r['factor_id']}({b_r['tail_dir']},{b_r['locked_weight']:+d}) + {p_r['factor_id']}({p_r['tail_dir']},{p_r['locked_weight']:+d})",
            "bonus_factor": b_r["factor_id"],
            "bonus_tail": b_r["tail_dir"],
            "bonus_weight": int(b_r["locked_weight"]),
            "bonus_desc": b_r["cn_desc"],
            "penalty_factor": p_r["factor_id"],
            "penalty_tail": p_r["tail_dir"],
            "penalty_weight": int(p_r["locked_weight"]),
            "penalty_desc": p_r["cn_desc"],
            "jaccard_is": combo_spec["jaccard_is"],
            "oos_survived": bool(c_surv),
            "oos_status": c_tag,
            "is_21_24": c_wins["is_21_24"],
            "oos_25_26": c_wins["oos_25_26"],
            "five_y_22_26": c_wins["five_y_22_26"],
            "short_windows": c_sh_wins,
        }

    cand_masks_all.clear()
    gc.collect()
    t_c_sec = round(time.time() - t_c0, 1)

    n_is_locked = len(locked_bonus) + len(locked_penalty)
    n_oos_surv = sum(1 for r in locked_bonus + locked_penalty if r.get("oos_survived", False))
    n_oos_zero = sum(1 for r in locked_bonus + locked_penalty if r.get("oos_status") == "ZERO_OOS_DIFF")
    attrition_pct = round((1.0 - n_oos_surv / max(n_is_locked, 1)) * 100.0, 1) if n_is_locked else None

    peak_rss = rss_mb()
    assert peak_rss < 1800.0, f"{strategy} RSS limit breached: {peak_rss} MB"

    result = {
        "strategy": strategy,
        "base_max_hold": ad.base_max_hold,
        "short_max_hold": ad.short_max_hold,
        "n_clean_factors_scanned": len(catalog),
        "n_active_days_is": int(len(active_ts_is)),
        "n_boundary_obs_is": int(len(bnd["ts"])),
        "stage_a_bonus_top25_cnt": len(top25_bonus),
        "stage_a_penalty_top25_cnt": len(top25_penalty),
        "stage_b_locked_bonus_cnt": len(locked_bonus),
        "stage_b_locked_penalty_cnt": len(locked_penalty),
        "stage_b_locked_short_cnt": len(locked_short),
        "stage_c_survived_cnt": int(n_oos_surv),
        "stage_c_zero_oos_diff_cnt": int(n_oos_zero),
        "oos_attrition_pct": attrition_pct,
        "baseline_std": base_full_stats,
        "baseline_short": short_base_full_stats,
        "stage_b_all_50": stage_b_rows,
        "locked_bonus": locked_bonus,
        "locked_penalty": locked_penalty,
        "locked_short": short_final_rows,
        "locked_combo": combo_out,
        "timings_sec": {"stage_a": t_a_sec, "stage_b": t_b_sec, "stage_c": t_c_sec, "total": round(time.time() - t0, 1)},
        "peak_rss_mb": peak_rss,
    }
    ad.close()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{strategy}] done in {result['timings_sec']['total']}s RSS={peak_rss}MB | "
        f"IS locked={n_is_locked} (B={len(locked_bonus)},P={len(locked_penalty)},Sh={len(locked_short)}) -> "
        f"OOS survived={n_oos_surv}/{n_is_locked} (zero_diff={n_oos_zero})",
        flush=True,
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, choices=["S1", "S2", "S3"])
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    run_strategy_scan(args.strategy, Path(args.out_json))

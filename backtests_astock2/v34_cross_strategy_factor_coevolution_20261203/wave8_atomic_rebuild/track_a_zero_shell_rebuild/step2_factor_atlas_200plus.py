#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_factor_atlas_200plus.py — 200+ Pure PIT Atomic Factor Sweep & Pruning (IS + VAL_EX924 ONLY, Zero VAULT).

Evaluates every pure atomic feature across all 5 physical dimensions in chunks (RSS <= 1350 MB):
  - IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30 ex 924) Spearman IC + Q5-Q1 spread (bps)
  - Bull vs Bear consistency inside IS (flags bull-killing factors!)
  - Multi-horizon sensitivity (5d / 10d / 15d / 20d) & domain slicing (ALL_CLEAN / IGN_ZT / TREND_MAIN / EXO_CAT)
  - Orthogonal pruning (|r| <= 0.85) -> outputs `factor_atlas_200plus.csv` & `_cache/w8_golden_atoms.json`.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from w8_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO, W8_DIR,
    assert_no_fwd, load_parquet_sharded, rss_mb,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

META_EXCLUDE = frozenset({
    "date", "code6", "ticker", "sig_ti", "j", "sw2_id", "sw2", "name",
    "best_sub_id", "best_sub_k", "kpl_best_plate", "buyable_t1o",
    "mkt_amt_yi", "trig_ch1", "trig_ch2", "trig_ch3", "us_cid",
    "tox_90d", "tox_90d_t1_0925", "reg_risk_10d",
})


def _assign_dim(col: str) -> str:
    c = col.lower()
    if c.startswith(("pol_", "us_", "zt_rsn_")) or "us_ret" in c or "us_dec" in c or "ix_pol" in c or "ix_us" in c:
        return "D1_ExogenousCatalyst"
    if c.startswith(("t2_", "kpl_", "ih_", "ir_qa", "ind_rep", "stk_rep", "stk_first", "biz_")) or "cold" in c:
        return "D2_ThemeReflexivity_ColdStart"
    if c.startswith(("lhb_lasa", "comm_", "mkt_", "ew_", "csi300_", "l_vs_m", "sw2_r1_siphon")) or "brk" in c or "ext_" in c or "yizi_ahead" in c or "climax" in c or "q3" in c or "q4" in c or "q1_q34" in c:
        return "D5_ToxicDemine_Eco"
    if c.startswith(("stk_lhb", "stk_rz", "stk_amt", "stk_fmv", "stk_rfmv", "real_turn", "turn_", "lock_", "fund_", "top50_", "margin_", "lhb_listed", "rz_", "listed_days")):
        return "D4_RelInstChip_Flow"
    return "D3_StockIgnition_Lead"


def _fast_q_spread(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 80:
        return 0.0, 0.0
    xv, yv = x[ok], y[ok]
    if np.std(xv) < 1e-12:
        return 0.0, 0.0
    ic = float(spearmanr(xv, yv).statistic)
    if not np.isfinite(ic):
        ic = 0.0
    # Quintile or binary spread
    u = np.unique(xv)
    if len(u) <= 4:
        lo_m = xv <= u[0]
        hi_m = xv >= u[-1]
    else:
        q20, q80 = np.quantile(xv, 0.20), np.quantile(xv, 0.80)
        lo_m = xv <= q20
        hi_m = xv >= q80
        if lo_m.sum() < 15 or hi_m.sum() < 15:
            med = np.median(xv)
            lo_m, hi_m = xv <= med, xv > med
    sp = float((np.mean(yv[hi_m]) - np.mean(yv[lo_m])) * 1e4) if (lo_m.any() and hi_m.any()) else 0.0
    return round(ic, 4), round(sp, 1)


def _derive_extra_pure_atoms(df_base: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute clean relative & intra-sector physical cross atoms (zero old shell, zero yuan)."""
    def g(c: str, d: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df_base[c], errors="coerce").fillna(d).to_numpy(np.float32)
    extra = {
        "ret_1d_ex_sw2": (g("ret") - g("sw2_r1")).astype(np.float32),
        "ret_5d_ex_sw2": (g("ret_5d") - g("sw2_r5")).astype(np.float32),
        "ret_20d_ex_sw2": (g("ret_20d") - g("sw2_r20")).astype(np.float32),
        "ret_1d_ex_ew": (g("ret") - g("ew_r1")).astype(np.float32),
        "ret_5d_ex_ew": (g("ret_5d") - g("ew_r5")).astype(np.float32),
        "ret_20d_ex_ew": (g("ret_20d") - g("ew_r20")).astype(np.float32),
        "zt_ratio_5v20": (g("zt_cnt_5d") / np.maximum(g("zt_cnt_20d"), 1.0)).astype(np.float32),
        "zt_ratio_20v60": (g("zt_cnt_20d") / np.maximum(g("zt_cnt_60d"), 1.0)).astype(np.float32),
        "dist_ma5_vs_ma20": (g("dist_ma5") - g("dist_ma20")).astype(np.float32),
        "dist_ma20_vs_ma60": (g("dist_ma20") - g("dist_ma60")).astype(np.float32),
        "pos_60_vs_120": (g("pos_60d_box") - g("pos_120d_box")).astype(np.float32),
        "amt_to_rfmv_bps": (g("stk_amt_mkt_bps") / np.maximum(g("stk_rfmv_mkt_ratio"), 0.01)).astype(np.float32),
        "early_seal_norm": (1.0 - np.clip(g("seal_sec", 14400.0) / 14400.0, 0.0, 1.0)).astype(np.float32),
        "inst_x_fund": (np.clip(g("stk_lhb_inst_to_mkt_bps"), -2.0, 5.0) + np.log1p(np.maximum(g("fund_cnt"), 0.0)) * 0.2).astype(np.float32),
        "pullback_depth_20": (g("dd_from_20d_high") * np.where(g("ret_20d") > 0.15, 1.0, 0.0)).astype(np.float32),
        "kpl_dom_x_early": (np.log1p(np.maximum(g("kpl_best_dormant"), 0.0)) * g("kpl_best_early_ratio")).astype(np.float32),
        "sub_fb_lead_bin": (g("intra_sub_fb_time_rk", 99.0) <= 2.0).astype(np.float32),
        "kpl_fb_lead_bin": (g("intra_kpl_fb_time_rk", 99.0) <= 2.0).astype(np.float32),
        "sw2_r20_ex_c3": (g("sw2_r20") - g("csi300_r20")).astype(np.float32),
        "sw2_r5_ex_c3": (g("sw2_r5") - g("csi300_r5")).astype(np.float32),
        "t2_bsub_t4_x_nobrk": (g("t2_bsub_t4") * (1.0 - g("t2_any_brk"))).astype(np.float32),
        "t2_dual_t4_x_nobrk": (g("t2_dual_t4") * (1.0 - g("t2_any_brk"))).astype(np.float32),
        "pol_x_lowpos60": (g("pol_aligned_score") * (1.0 - g("prev_pos_60d_box", 0.5))).astype(np.float32),
        "us_ex20_x_pos_trend": (g("us_chain_ex20") * (g("dist_ma20") >= 0.0).astype(np.float32)).astype(np.float32),
        "lasa_minus_inst": (g("lhb_lasa_buy_pct") / 100.0 - g("stk_lhb_inst_to_amt")).astype(np.float32),
    }
    return extra


def main() -> None:
    t0 = time.time()
    fwd = pd.read_parquet(CACHE_DIR / "w8_fwd_iv.parquet")
    # Load compact structural mask columns from 1a & 1b
    k1a = load_parquet_sharded(CACHE_DIR / "w8_feat_1a_iv.parquet", columns=[
        "date", "code6", "buyable_t1o", "is_zt", "is_20cm", "ew_gt_ma20", "ret", "ret_5d", "ret_20d",
        "dist_ma5", "dist_ma20", "dist_ma60", "pos_60d_box", "pos_120d_box", "prev_pos_60d_box",
        "dd_from_20d_high", "zt_cnt_5d", "zt_cnt_20d", "zt_cnt_60d", "sw2_r1", "sw2_r5", "sw2_r20",
        "ew_r1", "ew_r5", "ew_r20", "csi300_r5", "csi300_r20", "stk_amt_mkt_bps", "stk_rfmv_mkt_ratio",
        "stk_lhb_inst_to_mkt_bps", "stk_lhb_inst_to_amt", "fund_cnt", "lhb_lasa_buy_pct",
    ])
    k1b = load_parquet_sharded(CACHE_DIR / "w8_feat_1b_iv.parquet", columns=[
        "tox_90d_t1_0925", "pol_aligned_score", "us_scissor_20d", "us_chain_ex20", "seal_sec",
        "kpl_best_dormant", "kpl_best_early_ratio", "intra_sub_fb_time_rk", "intra_kpl_fb_time_rk",
        "t2_bsub_t4", "t2_dual_t4", "t2_any_brk",
    ])
    assert len(k1a) == len(k1b) == len(fwd)

    ds = k1a["date"].astype(str).to_numpy()
    clean_ok = (k1a["buyable_t1o"].to_numpy() == 1) & (k1b["tox_90d_t1_0925"].to_numpy() == 0)
    m_is = clean_ok & (ds >= IS_LO) & (ds <= IS_HI)
    m_val = clean_ok & (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    bull_is = m_is & (k1a["ew_gt_ma20"].to_numpy() == 1)
    bear_is = m_is & (k1a["ew_gt_ma20"].to_numpy() == 0)

    # Sub-regime masks (to identify domain-specialized atoms too!)
    m_ign = (k1a["is_zt"].to_numpy() == 1) | (k1a["ret"].to_numpy() >= 0.045)
    m_trd = (k1a["ret_20d"].to_numpy() >= 0.20) & (k1a["dist_ma20"].to_numpy() >= -0.015)
    m_exo = (k1b["pol_aligned_score"].to_numpy() > 0.5) | (k1b["us_scissor_20d"].to_numpy() >= 0.04)

    extra_atoms = _derive_extra_pure_atoms(pd.concat([k1a, k1b], axis=1))
    y_map = {h: fwd[f"fwd_{h}d"].to_numpy(np.float64) for h in (5, 10, 15, 20)}

    # Collect all feature column lists per shard group
    p1a_cols = [c for c in pq.ParquetFile(sorted(CACHE_DIR.glob("w8_feat_1a_iv*.parquet"))[0]).schema.names if c not in META_EXCLUDE]
    p1b_cols = [c for c in pq.ParquetFile(sorted(CACHE_DIR.glob("w8_feat_1b_iv*.parquet"))[0]).schema.names if c not in META_EXCLUDE]
    del k1a, k1b, fwd
    gc.collect()

    records: list[dict[str, Any]] = []

    def _eval_vec(name: str, arr: np.ndarray) -> None:
        v = np.asarray(arr, dtype=np.float64)
        # Choose best horizon in IS ONLY (strict zero VAULT/VAL horizon picking -> verify in VAL!)
        best_h, best_abs, best_ic_is, best_sp_is = 10, -1.0, 0.0, 0.0
        for h in (5, 10, 15, 20):
            ic_i, sp_i = _fast_q_spread(v[m_is], y_map[h][m_is])
            if abs(ic_i) > best_abs:
                best_abs, best_h, best_ic_is, best_sp_is = abs(ic_i), h, ic_i, sp_i
        ic_v, sp_v = _fast_q_spread(v[m_val], y_map[best_h][m_val])
        ic_bu, _ = _fast_q_spread(v[bull_is], y_map[best_h][bull_is])
        ic_be, _ = _fast_q_spread(v[bear_is], y_map[best_h][bear_is])
        # Check specialized regimes
        ic_ign_is, _ = _fast_q_spread(v[m_is & m_ign], y_map[5][m_is & m_ign])
        ic_ign_vl, _ = _fast_q_spread(v[m_val & m_ign], y_map[5][m_val & m_ign])
        ic_trd_is, _ = _fast_q_spread(v[m_is & m_trd], y_map[10][m_is & m_trd])
        ic_trd_vl, _ = _fast_q_spread(v[m_val & m_trd], y_map[10][m_val & m_trd])
        ic_exo_is, _ = _fast_q_spread(v[m_is & m_exo], y_map[15][m_is & m_exo])
        ic_exo_vl, _ = _fast_q_spread(v[m_val & m_exo], y_map[15][m_val & m_exo])

        same_sign = (best_ic_is * ic_v > 0) and abs(best_ic_is) >= 0.015 and abs(ic_v) >= 0.012
        reg_cons = any(
            (a * b > 0 and abs(a) >= 0.025 and abs(b) >= 0.020)
            for a, b in ((ic_ign_is, ic_ign_vl), (ic_trd_is, ic_trd_vl), (ic_exo_is, ic_exo_vl))
        )
        bull_kill = (best_ic_is > 0.02 and ic_bu < -0.02) or (best_ic_is < -0.02 and ic_bu > 0.02)
        if bull_kill:
            verdict = "PRUNE_BULLKILL"
        elif best_ic_is * ic_v < -0.0002 and abs(best_ic_is) >= 0.02:
            verdict = "PRUNE_FLIPPED_VAL"
        elif same_sign or reg_cons:
            dom_dir = best_ic_is if same_sign else (ic_ign_is if abs(ic_ign_is) >= max(abs(ic_trd_is), abs(ic_exo_is)) else (ic_trd_is if abs(ic_trd_is) >= abs(ic_exo_is) else ic_exo_is))
            verdict = "KEEP_BOOST" if dom_dir > 0 else "KEEP_DEMINE"
        else:
            verdict = "NEUTRAL_OR_WEAK"

        records.append({
            "factor": name, "dimension": _assign_dim(name), "best_hold": f"{best_h}d",
            "ic_is": best_ic_is, "ic_val": ic_v, "sp_is_bps": best_sp_is, "sp_val_bps": sp_v,
            "ic_bull_is": ic_bu, "ic_bear_is": ic_be,
            "ic_ign_is": ic_ign_is, "ic_ign_val": ic_ign_vl,
            "ic_trd_is": ic_trd_is, "ic_trd_val": ic_trd_vl,
            "ic_exo_is": ic_exo_is, "ic_exo_val": ic_exo_vl,
            "abs_ic_mean": round(0.5 * (abs(best_ic_is) + abs(ic_v)), 4),
            "verdict": verdict,
        })

    # Stream in chunks of 25 columns to keep RSS < 1000 MB
    for base_nm, cols_list in [("w8_feat_1a_iv.parquet", p1a_cols), ("w8_feat_1b_iv.parquet", p1b_cols)]:
        for i0 in range(0, len(cols_list), 25):
            chunk_c = cols_list[i0 : i0 + 25]
            cdf = load_parquet_sharded(CACHE_DIR / base_nm, columns=chunk_c)
            for c in chunk_c:
                _eval_vec(c, pd.to_numeric(cdf[c], errors="coerce").to_numpy(np.float64))
            del cdf
            gc.collect()

    for nm, arr in extra_atoms.items():
        _eval_vec(nm, arr)

    atlas = pd.DataFrame(records).drop_duplicates("factor").sort_values(["verdict", "abs_ic_mean"], ascending=[True, False]).reset_index(drop=True)
    assert len(atlas) >= 200, f"G2 violation: only {len(atlas)} factors (<200)!"
    atlas.to_csv(W8_DIR / "factor_atlas_200plus.csv", index=False)

    # Orthogonal pruning among KEEP_* atoms on IS subsample (every 5th clean row -> ~100k rows)
    kept = atlas[atlas["verdict"].isin(["KEEP_BOOST", "KEEP_DEMINE"])].sort_values("abs_ic_mean", ascending=False).copy()
    sub_idx = np.flatnonzero(m_is)[::5]
    kept_names = kept["factor"].tolist()
    mat_cols = {}
    for base_nm, cols_list in [("w8_feat_1a_iv.parquet", p1a_cols), ("w8_feat_1b_iv.parquet", p1b_cols)]:
        need = [c for c in kept_names if c in cols_list]
        for i0 in range(0, len(need), 25):
            cdf = load_parquet_sharded(CACHE_DIR / base_nm, columns=need[i0 : i0 + 25])
            for c in need[i0 : i0 + 25]:
                v = pd.to_numeric(cdf[c], errors="coerce").to_numpy(np.float32)[sub_idx]
                mat_cols[c] = np.nan_to_num(v, nan=0.0)
            del cdf
            gc.collect()
    for c in kept_names:
        if c in extra_atoms:
            mat_cols[c] = np.nan_to_num(extra_atoms[c][sub_idx], nan=0.0)

    ortho_list: list[str] = []
    for c in kept_names:
        v = mat_cols.get(c)
        if v is None or np.std(v) < 1e-9:
            continue
        collinear = False
        for oc in ortho_list:
            ov = mat_cols[oc]
            r = float(np.corrcoef(v, ov)[0, 1])
            if np.isfinite(r) and abs(r) > 0.85:
                collinear = True
                break
        if not collinear:
            ortho_list.append(c)

    golden_df = kept[kept["factor"].isin(ortho_list)].copy()
    golden_out = {
        "n_total_scanned": int(len(atlas)),
        "n_kept": int(len(kept)),
        "n_golden_ortho": int(len(ortho_list)),
        "verdict_counts": atlas["verdict"].value_counts().to_dict(),
        "dim_counts": atlas["dimension"].value_counts().to_dict(),
        "golden_atoms": golden_df.to_dict("records"),
    }
    (CACHE_DIR / "w8_golden_atoms.json").write_text(json.dumps(golden_out, indent=2, ensure_ascii=False))
    print(f"[Step 2 Factor Atlas] scanned={len(atlas)} | verdicts={golden_out['verdict_counts']} | golden_ortho={len(ortho_list)} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


if __name__ == "__main__":
    main()

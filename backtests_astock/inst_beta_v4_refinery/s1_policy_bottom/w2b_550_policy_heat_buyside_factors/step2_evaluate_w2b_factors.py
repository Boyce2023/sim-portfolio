#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_evaluate_w2b_factors.py
Vectorized three-era (`Guard 16-20`, `IS 21-24`, `OOS 25-26`) blind single-factor evaluator
for all 580 W2B factors across:
  - Track A (`TA_D0` / `TA_W5`): S1_EOD_ge60 (24 episodes, 120 dates)
  - Track B (`TB_D0` / `TB_W5`): PolicyLLM_V3_DeepOversold_SuperVol (16 episodes, 80 dates)
  - Track G (`TG_D0` / `TG_W5`): Golden High-Purity Policy Bottoms (`GT7`+`GT10`+`Cluster`+`F7_20`, 22 eps, 110 dates)
  - Golden Triggers Day0 (`GT9_D0`, `GT10_D0`, `Cluster_D0`)
Strict anti-leakage guarantees:
  - `era_scope == "2021_plus_only"` MUST have zero finite values before 2021-01-01 (NEVER zero-filled!),
    keeps `Guard` as `NaN`, and scores fairly on `IS + OOS` without penalizing missing `Guard`.
  - Pure `regime` granularity hypotheses are ALSO evaluated on market timing (median-split High-vs-Low
    CSI300 & EW 5d/10d/20d Win Rate & Return spread + timing Spearman correlation).
  - Performs progressive Domain 7 mine-removal gate ablation across Golden Triggers showing exact
    marginal `Top3`/`Top5` Win Rate lift toward `75%` and `80%+`.
Outputs:
  - `w2b_manifest.json`
  - `w2b_550_factors_leaderboard.csv`
  - `w2b_regime_timing_audit.csv`
  - `w2b_research_105_audit.json`
  - `w2b_domain7_ablation_audit.json`
  - `_top60_prelim.json` & `_top60_names.json`
Peak RSS < 2.0 GB.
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
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2b_common import RESEARCH_DIR, TMP_SLICE_DIR, W2B_DIR, check_mem, rss_mb

HORIZONS = (5, 10, 15, 20, 30)


def _exact_tied_topk_return(vals: np.ndarray, y: np.ndarray, k: int) -> tuple[float, int]:
    n = len(vals)
    if n < k:
        return np.nan, n
    ord_i = np.argsort(-vals, kind="mergesort")
    sv = vals[ord_i]
    sy = y[ord_i]
    kth_val = sv[k - 1]
    above = sv > kth_val
    tied = sv == kth_val
    n_above = int(above.sum())
    n_tied = int(tied.sum())
    if n_tied <= 1:
        return float(np.mean(sy[:k])), 1
    rem = k - n_above
    sum_above = float(np.sum(sy[above])) if n_above > 0 else 0.0
    mean_tied = float(np.mean(sy[tied]))
    return (sum_above + rem * mean_tied) / float(k), n_tied


def _eval_single_factor_all_days(
    mat: np.ndarray,
    eval_pool: np.ndarray,
    fwd_net: dict[int, np.ndarray],
    csi_fwd: dict[int, np.ndarray],
    era_scope: str,
    u_dates: np.ndarray,
) -> tuple[dict, float, float, float]:
    M, N = mat.shape
    covs_all, covs_active = [], []
    ties5 = []

    if era_scope == "2021_plus_only":
        pre21 = u_dates < "2021-01-01"
        assert not np.isfinite(mat[pre21]).any(), "CRITICAL LEAK: 2021_plus_only factor has non-NaN in 2016-2020!"

    out = {
        H: {
            "ic": np.full(M, np.nan, dtype=np.float32),
            "r3": np.full(M, np.nan, dtype=np.float32),
            "r5": np.full(M, np.nan, dtype=np.float32),
            "r10": np.full(M, np.nan, dtype=np.float32),
            "ex5": np.full(M, np.nan, dtype=np.float32),
        }
        for H in HORIZONS
    }

    for t in range(M):
        pm = eval_pool[t]
        n_pool = int(pm.sum())
        if n_pool < 20:
            continue
        xt = mat[t]
        fin_x = pm & np.isfinite(xt)
        n_fx = int(fin_x.sum())
        c_rat = n_fx / float(n_pool)
        if era_scope != "2021_plus_only" or u_dates[t] >= "2021-01-01":
            covs_all.append(c_rat)
        if n_fx < 20:
            continue
        covs_active.append(c_rat)

        x_sub = xt[fin_x]
        if float(np.std(x_sub)) <= 1e-9:
            continue

        for H in HORIZONS:
            yt = fwd_net[H][t]
            valid = fin_x & np.isfinite(yt)
            if int(valid.sum()) < 20:
                continue
            xv = xt[valid].astype(np.float64)
            yv = yt[valid].astype(np.float64)
            if float(np.std(xv)) <= 1e-9 or float(np.std(yv)) <= 1e-9:
                continue

            rx = rankdata(xv, method="average")
            ry = rankdata(yv, method="average")
            rx -= rx.mean()
            ry -= ry.mean()
            denom = np.linalg.norm(rx) * np.linalg.norm(ry)
            if denom > 1e-12:
                out[H]["ic"][t] = np.float32(np.dot(rx, ry) / denom)

            r3, _ = _exact_tied_topk_return(xv, yv, 3)
            r5, tie5 = _exact_tied_topk_return(xv, yv, 5)
            r10, _ = _exact_tied_topk_return(xv, yv, 10)
            out[H]["r3"][t] = np.float32(r3)
            out[H]["r5"][t] = np.float32(r5)
            out[H]["r10"][t] = np.float32(r10)
            c3 = float(csi_fwd[H][t])
            if np.isfinite(c3):
                out[H]["ex5"][t] = np.float32(r5 - c3)
            if H == 20:
                ties5.append(tie5)

    cov_scope = float(np.mean(covs_all)) if covs_all else 0.0
    cov_act = float(np.mean(covs_active)) if covs_active else 0.0
    med_tie5 = float(np.median(ties5)) if ties5 else 9999.0
    return out, cov_scope, cov_act, med_tie5


def _agg_stats(arr: np.ndarray, mask: np.ndarray) -> tuple[int, float, float, float]:
    v = arr[mask]
    v = v[np.isfinite(v)].astype(np.float64)
    n = len(v)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    mu = float(np.mean(v)) * 100.0
    wr = float(np.mean(v > 0.0)) * 100.0
    wins = v[v > 0.0]
    losses = v[v <= 0.0]
    if len(wins) == 0:
        payoff = 0.0
    elif len(losses) == 0:
        payoff = 9.99
    else:
        payoff = min(9.99, float(np.mean(wins)) / max(abs(float(np.mean(losses))), 1e-6))
    return n, mu, wr, payoff


def _agg_ic(arr: np.ndarray, mask: np.ndarray) -> tuple[int, float, float]:
    v = arr[mask]
    v = v[np.isfinite(v)].astype(np.float64)
    n = len(v)
    if n < 3:
        return n, np.nan, np.nan
    mu = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else np.nan
    icir = (mu / sd) if (np.isfinite(sd) and sd > 1e-9) else np.nan
    return n, mu, icir


def _eval_regime_timing(
    mat: np.ndarray,
    eval_pool: np.ndarray,
    csi_fwd: dict[int, np.ndarray],
    ew_fwd: dict[int, np.ndarray],
    tracks: dict[str, np.ndarray],
) -> dict:
    """Evaluate 1D market-regime signals via High-vs-Low split & event-day timing Spearman correlation."""
    M = mat.shape[0]
    sig = np.full(M, np.nan, dtype=np.float64)
    for t in range(M):
        pm = eval_pool[t] & np.isfinite(mat[t])
        if pm.any():
            sig[t] = float(np.nanmedian(mat[t, pm]))

    res = {}
    for tr_n in ("TA_W5", "TG_W5"):
        m = tracks[tr_n] & np.isfinite(sig)
        if m.sum() < 15:
            continue
        sv = sig[m]
        for H in (10, 20):
            ew = ew_fwd[H][m].astype(np.float64)
            cs = csi_fwd[H][m].astype(np.float64)
            ok = np.isfinite(ew) & np.isfinite(cs)
            if ok.sum() < 12 or np.std(sv[ok]) <= 1e-9:
                continue
            rs = rankdata(sv[ok]) - (ok.sum() + 1.0) / 2.0
            re_y = rankdata(ew[ok]) - (ok.sum() + 1.0) / 2.0
            ic_t = float(np.dot(rs, re_y) / max(np.linalg.norm(rs) * np.linalg.norm(re_y), 1e-12))

            uniq = np.unique(sv[ok])
            if len(uniq) == 2:
                hi = sv[ok] == uniq[1]
            else:
                med = float(np.median(sv[ok]))
                hi = sv[ok] > med
                if hi.sum() < 4:
                    hi = sv[ok] >= med
            lo = ~hi
            if hi.sum() >= 3 and lo.sum() >= 3:
                hi_ew = float(np.mean(ew[ok][hi])) * 100.0
                lo_ew = float(np.mean(ew[ok][lo])) * 100.0
                hi_wr = float(np.mean(ew[ok][hi] > 0.0)) * 100.0
                lo_wr = float(np.mean(ew[ok][lo] > 0.0)) * 100.0
                hi_cs = float(np.mean(cs[ok][hi])) * 100.0
                lo_cs = float(np.mean(cs[ok][lo])) * 100.0
                res[f"{tr_n}_{H}d_n"] = int(ok.sum())
                res[f"{tr_n}_{H}d_timing_ic"] = round(ic_t, 4)
                res[f"{tr_n}_{H}d_hi_ew_pct"] = round(hi_ew, 2)
                res[f"{tr_n}_{H}d_lo_ew_pct"] = round(lo_ew, 2)
                res[f"{tr_n}_{H}d_hi_minus_lo_ew"] = round(hi_ew - lo_ew, 2)
                res[f"{tr_n}_{H}d_hi_wr"] = round(hi_wr, 1)
                res[f"{tr_n}_{H}d_lo_wr"] = round(lo_wr, 1)
                res[f"{tr_n}_{H}d_hi_minus_lo_c300"] = round(hi_cs - lo_cs, 2)
    return res


def _run_domain7_ablation(base, u_dates: np.ndarray, tracks: dict[str, np.ndarray]) -> dict:
    """
    Evaluate marginal Win Rate, Mean Return, and Payoff Ratio across progressive Domain 7
    mine-removal stages on `TA_D0`, `TA_W5`, `TB_D0`, `TB_W5`, `TG_D0`, `TG_W5`, `GT9_D0`,
    `GT10_D0`, `Cluster_D0`, plus optional T+1 pre-open sweet-gap (`t1_gap < 0.035`) check.
    """
    eval_pool = base["eval_pool"]
    t1_gap = base["t1_gap"]
    stages = [
        ("S0_Unfiltered_PrevLeader", "d7_prog_s0_unfiltered_ldr"),
        ("S1_Excl_Unprofitable_U", "d7_prog_s1_no_u"),
        ("S2_Excl_WeakRev_Deduct", "d7_prog_s2_no_u_rev_ded"),
        ("S3_Excl_OneWord_Monster", "d7_prog_s3_plus_no_monster"),
        ("S4_Excl_Goodwill_Lev_ST", "d7_prog_s4_plus_no_gw_lev"),
        ("S5_Excl_T0_Blowoff_3x", "d7_prog_s5_plus_no_blowoff3x"),
        ("S6_Excl_Overgap_ExMicro", "d7_prog_s6_plus_gap_oversold"),
        ("S7_Strict_PosRevDed_Amt1x", "d7_prog_s7_all_gates_strict_10y"),
        ("S7e_Strict_20cm_Elastic", "d7_prog_s7e_strict_20cm"),
        ("S7f_Strict_SweetVol", "d7_prog_s7f_strict_sweetvol"),
        ("S7g_Strict_Rev10_Ded5", "d7_prog_s7g_strict_rev10_ded5"),
        ("S8_2021p_Excl_RegTox_Unlock", "d7_prog_s8_plus_21p_reg_unlock"),
    ]
    trig_keys = ["TA_D0", "TA_W5", "TB_D0", "TB_W5", "TG_D0", "TG_W5", "GT9_D0", "GT10_D0", "Cluster_D0"]

    out_rows = []
    for st_lbl, fn in stages:
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        if not fp.exists():
            continue
        mat = np.load(fp)
        for tr in trig_keys:
            m_tr = tracks[tr]
            idxs = np.flatnonzero(m_tr)
            if len(idxs) == 0:
                continue
            for H in (5, 10, 20):
                yH = base[f"fwd_net_{H}"]
                for gap_lbl, use_t1_cap in [("T_Close_PIT", False), ("T1_Open_Lt35_Check", True)]:
                    r3_l, r5_l = [], []
                    for t in idxs:
                        pm = eval_pool[t] & np.isfinite(mat[t]) & np.isfinite(yH[t])
                        if use_t1_cap:
                            pm = pm & np.isfinite(t1_gap[t]) & (t1_gap[t] < 0.035)
                        if int(pm.sum()) < 10:
                            continue
                        xv = mat[t, pm].astype(np.float64)
                        yv = yH[t, pm].astype(np.float64)
                        v3, _ = _exact_tied_topk_return(xv, yv, 3)
                        v5, _ = _exact_tied_topk_return(xv, yv, 5)
                        if np.isfinite(v3):
                            r3_l.append(v3)
                        if np.isfinite(v5):
                            r5_l.append(v5)
                    if len(r5_l) >= 3:
                        a3 = np.array(r3_l, dtype=np.float64)
                        a5 = np.array(r5_l, dtype=np.float64)
                        w5, l5 = a5[a5 > 0], a5[a5 <= 0]
                        pay5 = 9.99 if len(l5) == 0 else min(9.99, float(np.mean(w5)) / max(abs(float(np.mean(l5))), 1e-6)) if len(w5) > 0 else 0.0
                        out_rows.append({
                            "stage": st_lbl,
                            "factor": fn,
                            "trigger": tr,
                            "horizon": H,
                            "exec_mode": gap_lbl,
                            "n_days": len(a5),
                            "t3_wr_pct": round(float(np.mean(a3 > 0)) * 100.0, 1),
                            "t3_ret_pct": round(float(np.mean(a3)) * 100.0, 2),
                            "t5_wr_pct": round(float(np.mean(a5 > 0)) * 100.0, 1),
                            "t5_ret_pct": round(float(np.mean(a5)) * 100.0, 2),
                            "t5_payoff": round(pay5, 2),
                        })
    df_ab = pd.DataFrame(out_rows)
    df_ab.to_csv(W2B_DIR / "w2b_domain7_ablation_rows.csv", index=False, encoding="utf-8-sig")
    summary_80 = df_ab[(df_ab["t5_wr_pct"] >= 80.0) | (df_ab["t3_wr_pct"] >= 80.0)].sort_values(["t5_wr_pct", "t5_ret_pct"], ascending=False)
    return {
        "n_ablation_cells": len(df_ab),
        "cells_hit_80_plus": len(summary_80),
        "top_80_plus_cells": summary_80.head(30).to_dict(orient="records"),
        "tg_w5_20d_progression": df_ab[(df_ab["trigger"] == "TG_W5") & (df_ab["horizon"] == 20) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
        "ta_w5_20d_progression": df_ab[(df_ab["trigger"] == "TA_W5") & (df_ab["horizon"] == 20) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
        "gt10_d0_10d_progression": df_ab[(df_ab["trigger"] == "GT10_D0") & (df_ab["horizon"] == 10) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
    }


def main() -> None:
    t0 = time.time()
    p1 = json.load(open(W2B_DIR / "_part1_manifest.json", encoding="utf-8"))
    p2 = json.load(open(W2B_DIR / "_part2_manifest.json", encoding="utf-8"))
    p3 = json.load(open(W2B_DIR / "_part3_manifest.json", encoding="utf-8"))
    manifest = p1 + p2 + p3
    with open(W2B_DIR / "w2b_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    base = np.load(W2B_DIR / "w2b_eval_base.npz")
    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    fwd_net = {H: base[f"fwd_net_{H}"] for H in HORIZONS}
    csi_fwd = {H: base[f"csi300_fwd_{H}"] for H in HORIZONS}
    ew_fwd = {H: base[f"ew_fwd_{H}"] for H in HORIZONS}

    tracks = {
        "TA_W5": base["mask_ta_win5"],
        "TB_W5": base["mask_tb_win5"],
        "TG_W5": base["mask_tg_win5"],
        "TA_D0": base["mask_ta_day0"],
        "TB_D0": base["mask_tb_day0"],
        "TG_D0": base["mask_tg_day0"],
        "GT9_D0": base["mask_gt9_d0"],
        "GT10_D0": base["mask_gt10_d0"],
        "Cluster_D0": base["mask_cluster_d0"],
    }
    eras = {
        "All": np.ones(len(u_dates), dtype=bool),
        "Guard": u_dates <= "2020-12-31",
        "IS": (u_dates >= "2021-01-01") & (u_dates <= "2024-12-31"),
        "OOS": u_dates >= "2025-01-01",
    }

    print(f"[W2B Step2] Evaluating {len(manifest)} factors across Dual+Golden tracks...", flush=True)
    rows = []
    regime_rows = []
    hyp_rows = []

    for idx, item in enumerate(manifest):
        fn = item["factor"]
        es = item.get("era_scope", "10y_full")
        gr = item.get("granularity", "continuous")
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        if not fp.exists():
            continue
        mat = np.load(fp)

        if gr == "regime":
            reg_m = _eval_regime_timing(mat, eval_pool, csi_fwd, ew_fwd, tracks)
            regime_rows.append({"factor": fn, "domain": item["domain"], "hyp_id": item.get("hyp_id", ""), "era_scope": es, **reg_m})

        day_res, cov_scope, cov_act, med_tie5 = _eval_single_factor_all_days(mat, eval_pool, fwd_net, csi_fwd, es, u_dates)
        row = {
            "factor": fn,
            "domain": item["domain"],
            "hyp_id": item.get("hyp_id", ""),
            "granularity": gr,
            "era_scope": es,
            "cov_pct": round(cov_scope * 100.0, 2),
            "active_cov_pct": round(cov_act * 100.0, 2),
            "med_top5_tie": round(med_tie5, 1),
        }

        best_wr, best_wr_cell, best_wr_n, best_wr_ret = 0.0, "", 0, np.nan
        for tr_name, tr_m in tracks.items():
            for H in HORIZONS:
                dH = day_res[H]
                for era_name, era_m in eras.items():
                    if era_name == "Guard" and es == "2021_plus_only":
                        continue
                    m_te = tr_m & era_m
                    record_grid = (
                        (era_name == "All" and tr_name in ("TA_W5", "TB_W5", "TG_W5", "TA_D0", "TB_D0", "TG_D0"))
                        or (tr_name in ("TA_W5", "TB_W5", "TG_W5") and H in (5, 10, 15, 20, 30))
                        or (tr_name in ("TA_D0", "TB_D0", "TG_D0", "GT9_D0", "GT10_D0", "Cluster_D0") and H in (10, 20))
                    )
                    if not record_grid:
                        continue
                    n_ic, mu_ic, icir = _agg_ic(dH["ic"], m_te)
                    n5, mu5, wr5, pay5 = _agg_stats(dH["r5"], m_te)
                    _, mu_ex5, _, _ = _agg_stats(dH["ex5"], m_te)
                    row[f"{tr_name}_{H}d_{era_name}_n"] = n5
                    row[f"{tr_name}_{H}d_{era_name}_IC"] = round(mu_ic, 4) if np.isfinite(mu_ic) else np.nan
                    if era_name == "All":
                        row[f"{tr_name}_{H}d_{era_name}_ICIR"] = round(icir, 3) if np.isfinite(icir) else np.nan
                    row[f"{tr_name}_{H}d_{era_name}_T5Ret"] = round(mu5, 2) if np.isfinite(mu5) else np.nan
                    row[f"{tr_name}_{H}d_{era_name}_T5WR"] = round(wr5, 1) if np.isfinite(wr5) else np.nan
                    row[f"{tr_name}_{H}d_{era_name}_T5Ex300"] = round(mu_ex5, 2) if np.isfinite(mu_ex5) else np.nan
                    if era_name == "All":
                        row[f"{tr_name}_{H}d_{era_name}_T5Pay"] = round(pay5, 2) if np.isfinite(pay5) else np.nan
                        n3, mu3, wr3, pay3 = _agg_stats(dH["r3"], m_te)
                        n10, mu10, wr10, _ = _agg_stats(dH["r10"], m_te)
                        row[f"{tr_name}_{H}d_{era_name}_T3Ret"] = round(mu3, 2) if np.isfinite(mu3) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T3WR"] = round(wr3, 1) if np.isfinite(wr3) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T3Pay"] = round(pay3, 2) if np.isfinite(pay3) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T10Ret"] = round(mu10, 2) if np.isfinite(mu10) else np.nan
                        row[f"{tr_name}_{H}d_{era_name}_T10WR"] = round(wr10, 1) if np.isfinite(wr10) else np.nan

                        min_req = 7 if tr_name in ("GT9_D0", "GT10_D0", "Cluster_D0") else (10 if tr_name.endswith("D0") else 25)
                        for tk_lbl, n_tk, wr_tk, mu_tk in [("T3", n3, wr3, mu3), ("T5", n5, wr5, mu5), ("T10", n10, wr10, mu10)]:
                            if n_tk >= min_req and np.isfinite(wr_tk) and wr_tk > best_wr:
                                best_wr = wr_tk
                                best_wr_cell = f"{tr_name}_{H}d_{tk_lbl}"
                                best_wr_n = n_tk
                                best_wr_ret = mu_tk

        def _g(k: str, default: float = 0.0) -> float:
            v = row.get(k, default)
            return float(v) if (v is not None and np.isfinite(v)) else default

        ic_ta_i = 0.5 * (_g("TA_W5_10d_IS_IC") + _g("TA_W5_20d_IS_IC"))
        ic_ta_o = 0.5 * (_g("TA_W5_10d_OOS_IC") + _g("TA_W5_20d_OOS_IC"))
        ic_tg_i = 0.5 * (_g("TG_W5_10d_IS_IC") + _g("TG_W5_20d_IS_IC"))
        ic_tg_o = 0.5 * (_g("TG_W5_10d_OOS_IC") + _g("TG_W5_20d_OOS_IC"))

        if es == "2021_plus_only":
            min_era_ic_a = min(ic_ta_i, ic_ta_o)
            min_era_ic_g = min(ic_tg_i, ic_tg_o)
            era_checks = (ic_ta_i, ic_ta_o, ic_tg_i, ic_tg_o)
            era_pos_cnt = sum(x > 0.0 for x in era_checks)
            era_bonus = 0.75 * era_pos_cnt
            era_total_cells = 4
            min_n_req = 25
        else:
            ic_ta_g = 0.5 * (_g("TA_W5_10d_Guard_IC") + _g("TA_W5_20d_Guard_IC"))
            ic_tg_g = 0.5 * (_g("TG_W5_10d_Guard_IC") + _g("TG_W5_20d_Guard_IC"))
            min_era_ic_a = min(ic_ta_g, ic_ta_i, ic_ta_o)
            min_era_ic_g = min(ic_tg_g, ic_tg_i, ic_tg_o)
            era_checks = (ic_ta_g, ic_ta_i, ic_ta_o, ic_tg_g, ic_tg_i, ic_tg_o)
            era_pos_cnt = sum(x > 0.0 for x in era_checks)
            era_bonus = 0.50 * era_pos_cnt
            era_total_cells = 6
            min_n_req = 40

        mean_ic_atg = (
            0.40 * 0.5 * (_g("TA_W5_10d_All_IC") + _g("TA_W5_20d_All_IC"))
            + 0.35 * 0.5 * (_g("TG_W5_10d_All_IC") + _g("TG_W5_20d_All_IC"))
            + 0.25 * 0.5 * (_g("TB_W5_10d_All_IC") + _g("TB_W5_20d_All_IC"))
        )
        ex_a = 0.5 * (_g("TA_W5_10d_All_T5Ex300") + _g("TA_W5_20d_All_T5Ex300"))
        ex_g = 0.5 * (_g("TG_W5_10d_All_T5Ex300") + _g("TG_W5_20d_All_T5Ex300"))
        ex_b = 0.5 * (_g("TB_W5_10d_All_T5Ex300") + _g("TB_W5_20d_All_T5Ex300"))
        wr_a = 0.5 * (_g("TA_W5_10d_All_T5WR") + _g("TA_W5_20d_All_T5WR"))
        wr_g = 0.5 * (_g("TG_W5_10d_All_T5WR") + _g("TG_W5_20d_All_T5WR"))
        wr_d0_g = 0.5 * (_g("TG_D0_10d_All_T5WR") + _g("TG_D0_20d_All_T5WR"))
        ex_d0_g = 0.5 * (_g("TG_D0_10d_All_T5Ex300") + _g("TG_D0_20d_All_T5Ex300"))

        hygiene_ok = (gr != "regime") and (cov_act * 100.0 >= 15.0) and (med_tie5 <= 25.0) and (_g("TA_W5_20d_All_n") >= min_n_req)
        steel_score = (
            120.0 * mean_ic_atg
            + 60.0 * (min_era_ic_a + min_era_ic_g)
            + 0.7 * (ex_a + ex_g + 0.5 * ex_b)
            + 0.4 * ex_d0_g
            + 0.15 * ((wr_a - 55.0) + (wr_g - 55.0))
            + 0.10 * (wr_d0_g - 60.0)
            + era_bonus
        )
        if not hygiene_ok:
            steel_score -= 50.0

        row["era_pos_ic_cnt"] = era_pos_cnt
        row["era_total_cells"] = era_total_cells
        row["best_wr_pct"] = round(best_wr, 1)
        row["best_wr_cell"] = best_wr_cell
        row["best_wr_n"] = best_wr_n
        row["best_wr_mean_ret_pct"] = round(best_wr_ret, 2) if np.isfinite(best_wr_ret) else np.nan
        row["hit_75_plus"] = bool(best_wr >= 75.0)
        row["hit_80_plus"] = bool(best_wr >= 80.0)
        row["hygiene_ok"] = bool(hygiene_ok)
        row["steel_score"] = round(steel_score, 4)
        rows.append(row)

        if item.get("hyp_id"):
            hyp_rows.append(row)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(manifest):
            print(f"  Evaluated {idx+1}/{len(manifest)} factors in {time.time()-t0:.1f}s", flush=True)

    df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
    df_lb["rank"] = np.arange(1, len(df_lb) + 1)
    df_lb.to_csv(W2B_DIR / "w2b_550_factors_leaderboard.csv", index=False, encoding="utf-8-sig")

    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv(W2B_DIR / "w2b_regime_timing_audit.csv", index=False, encoding="utf-8-sig")

    # Select Top 60 Steel Factors (hygiene_ok first)
    df_hyg = df_lb[df_lb["hygiene_ok"]].copy()
    top60 = df_hyg.head(60)["factor"].tolist()
    if len(top60) < 60:
        extra = [f for f in df_lb["factor"].tolist() if f not in set(top60)]
        top60.extend(extra[: 60 - len(top60)])

    # Orthogonal clustering on Top 60
    ev_rows = np.flatnonzero(base["mask_ta_win5"] | base["mask_tg_win5"])
    rk_vecs = {}
    for fn in top60:
        mat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        vec = []
        for t in ev_rows[::2]:
            pm = eval_pool[t]
            xt = mat[t]
            ok = pm & np.isfinite(xt)
            v_full = np.full(mat.shape[1], np.nan, dtype=np.float32)
            if ok.sum() >= 30:
                rk = (rankdata(xt[ok], method="average") / float(ok.sum())) - 0.5
                v_full[ok] = rk
            vec.append(v_full)
        rk_vecs[fn] = np.concatenate(vec) if vec else np.array([], dtype=np.float32)

    corr_mat = np.eye(len(top60), dtype=np.float32)
    for i in range(len(top60)):
        vi = rk_vecs[top60[i]]
        for j in range(i + 1, len(top60)):
            vj = rk_vecs[top60[j]]
            ok = np.isfinite(vi) & np.isfinite(vj)
            if ok.sum() >= 100:
                a, b = vi[ok], vj[ok]
                sa, sb = a.std(), b.std()
                if sa > 1e-6 and sb > 1e-6:
                    c = float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))
                    corr_mat[i, j] = corr_mat[j, i] = c

    clusters = []
    assigned = {}
    for i, fn in enumerate(top60):
        placed = False
        for cid, members in enumerate(clusters):
            rep_idx = top60.index(members[0])
            if abs(corr_mat[i, rep_idx]) >= 0.70:
                members.append(fn)
                assigned[fn] = cid + 1
                placed = True
                break
        if not placed:
            clusters.append([fn])
            assigned[fn] = len(clusters)

    # Audits: Research 105 & Domain 7 progressive mine removal
    hyp_orig = json.load(open(RESEARCH_DIR / "s1_policy_factor_hypotheses.json", encoding="utf-8"))
    orig_count = len(hyp_orig["factors"]) if isinstance(hyp_orig.get("factors"), list) else 105
    reg_map = df_reg.set_index("factor").to_dict(orient="index") if len(df_reg) else {}
    hyp_items = []
    for hr in hyp_rows:
        item_out = {
            "hyp_id": hr["hyp_id"],
            "factor": hr["factor"],
            "granularity": hr["granularity"],
            "era_scope": hr["era_scope"],
            "steel_score": hr["steel_score"],
            "ta_w5_20d_ic": hr.get("TA_W5_20d_All_IC"),
            "tg_w5_20d_ic": hr.get("TG_W5_20d_All_IC"),
            "best_wr_pct": hr["best_wr_pct"],
            "best_wr_cell": hr["best_wr_cell"],
        }
        if hr["factor"] in reg_map:
            item_out["regime_timing"] = reg_map[hr["factor"]]
        hyp_items.append(item_out)

    with open(W2B_DIR / "w2b_research_105_audit.json", "w", encoding="utf-8") as f:
        json.dump({"spec_count": orig_count, "encoded_tested_count": len(hyp_items), "hypotheses": hyp_items}, f, ensure_ascii=False, indent=2)

    d7_audit = _run_domain7_ablation(base, u_dates, tracks)
    with open(W2B_DIR / "w2b_domain7_ablation_audit.json", "w", encoding="utf-8") as f:
        json.dump(d7_audit, f, ensure_ascii=False, indent=2)

    dom_counts = df_lb[df_lb["factor"].isin(top60)]["domain"].value_counts().to_dict()
    prelim = {
        "total_factors_evaluated": len(df_lb),
        "domain_counts_all": df_lb["domain"].value_counts().to_dict(),
        "hygiene_pass_count": int(df_lb["hygiene_ok"].sum()),
        "hit_75_plus_count": int(df_lb["hit_75_plus"].sum()),
        "hit_80_plus_count": int(df_lb["hit_80_plus"].sum()),
        "top60_domain_mix": dom_counts,
        "top60_factors": top60,
        "top60_cluster_map": assigned,
        "num_orthogonal_clusters_top60": len(clusters),
        "clusters": [{"cluster_id": idx + 1, "representative": m[0], "size": len(m), "members": m} for idx, m in enumerate(clusters)],
    }
    with open(W2B_DIR / "_top60_prelim.json", "w", encoding="utf-8") as f:
        json.dump(prelim, f, ensure_ascii=False, indent=2)
    with open(W2B_DIR / "_top60_names.json", "w", encoding="utf-8") as f:
        json.dump(top60, f, ensure_ascii=False, indent=2)

    check_mem("step2_evaluate_w2b")
    print(
        f"[W2B Step2 DONE] {len(df_lb)} factors | hygiene={prelim['hygiene_pass_count']} | "
        f"WR>=75%={prelim['hit_75_plus_count']} | WR>=80%={prelim['hit_80_plus_count']} | "
        f"Top60 clusters={len(clusters)} | D7>=80%={d7_audit['cells_hit_80_plus']} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_evaluate_w2c_factors.py
Vectorized 2021-2026 (`IS 2021-2024`, `OOS 2025-2026`) blind single-factor evaluator for all >=200 W2C factors
across:
  - Track A (`TA_D0` / `TA_W5`): RD029 S1_EOD_ge60 (2021-2026)
  - Track B (`TB_D0` / `TB_W5`): PolicyLLM_V3_DeepOversold_SuperVol (2021-2026)
  - Track G (`TG_D0` / `TG_W5`): Golden High-Purity Policy Bottoms (`GT7`+`GT10`+`F6_01`+`F7_20`, 2021-2026)
  - Golden Triggers (`F6_16_D0`, `F6_16_W5`, `V3Pol_D0`, `V3Pol_W5`, `GT9_D0`, `GT10_D0`, `Cluster_D0`)
Strictly ZERO 2016-2020 zero-filling!
Also executes Domain 5 progressive ablation audit across `F6_16` / `V3Pol_Combo` / `TA` / `TG`.
Outputs:
  - `w2c_manifest.json`
  - `w2c_200_factors_leaderboard.csv`
  - `w2c_domain5_ablation_audit.json`
  - `_top40_prelim.json` & `_top40_names.json`
Peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2c_common import TMP_SLICE_DIR, W2C_DIR, check_mem, rss_mb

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
    M, _ = mat.shape
    assert (u_dates >= "2021-01-01").all(), "W2C evaluation must stay strictly inside 2021-2026!"
    if era_scope == "2024_plus_eps":
        pre24 = u_dates < "2024-02-01"
        assert not np.isfinite(mat[pre24]).any(), "2024_plus_eps factor has non-NaN before 2024-02-01!"

    covs_all, covs_active, ties5 = [], [], []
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
        if era_scope != "2024_plus_eps" or u_dates[t] >= "2024-02-01":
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


def _run_domain5_ablation(base, tracks: dict[str, np.ndarray]) -> dict:
    """
    Evaluate progressive Domain 5 broker/EPS/concept/anti-retail-mine gates across Golden Triggers
    (`F6_16_D0`, `F6_16_W5`, `V3Pol_D0`, `V3Pol_W5`, `TA_D0`, `TA_W5`, `TG_D0`, `TG_W5`, `GT9_D0`).
    """
    eval_pool = base["eval_pool"]
    t1_gap = base["t1_gap"]
    stages = [
        ("S1_Wrongkill_Excl_U", "d5_pol_wrongkill_base_no_u"),
        ("S2_Plus_BrokerDense60", "d5_pol_wrongkill_x_br_dense60"),
        ("S3_Plus_EPS_Intact_NoMiss", "d5_pol_wrongkill_x_br_eps_intact"),
        ("S4_Plus_20cm_SweetVol_Gap35", "d5_pol_wrongkill_x_br_intact_20cm"),
        ("S4b_Plus_AnyIntactBr_20cm", "d5_pol_wrongkill_x_br_any_20cm"),
        ("S5a_Plus_BrLead_AntiRetail", "d5_pol_wrongkill_x_br_lead_ice"),
        ("S5b_Plus_CleanKPL_Concept", "d5_pol_wrongkill_x_kpl_clean"),
        ("S5b2_Plus_LowKPL_CoreProd30", "d5_pol_low_kpl_core_prod30"),
        ("S5c_Plus_SW2_IndReport_Surge", "d5_pol_wrongkill_x_ind_rep"),
        ("S5d_Plus_SweetSpot_2to10_AntiCrowd", "d5_pol_wrongkill_x_anti_crowd"),
        ("S5e_Excl_SW2_P95_IndPoison", "d5_pol_anti_ind_poison"),
    ]
    trig_keys = ["F6_16_D0", "F6_16_W5", "V3Pol_D0", "V3Pol_W5", "TA_D0", "TA_W5", "TG_D0", "TG_W5", "GT9_D0"]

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
    df_ab.to_csv(W2C_DIR / "w2c_domain5_ablation_rows.csv", index=False, encoding="utf-8-sig")
    summary_85 = df_ab[(df_ab["t5_wr_pct"] >= 85.0) | (df_ab["t3_wr_pct"] >= 85.0)].sort_values(["t5_wr_pct", "t5_ret_pct"], ascending=False)
    summary_80 = df_ab[(df_ab["t5_wr_pct"] >= 80.0) | (df_ab["t3_wr_pct"] >= 80.0)].sort_values(["t5_wr_pct", "t5_ret_pct"], ascending=False)
    return {
        "n_ablation_cells": len(df_ab),
        "cells_hit_80_plus": len(summary_80),
        "cells_hit_85_plus": len(summary_85),
        "top_85_plus_cells": summary_85.head(30).to_dict(orient="records"),
        "f6_16_w5_20d_progression": df_ab[(df_ab["trigger"] == "F6_16_W5") & (df_ab["horizon"] == 20) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
        "v3pol_w5_20d_progression": df_ab[(df_ab["trigger"] == "V3Pol_W5") & (df_ab["horizon"] == 20) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
        "tg_w5_20d_progression": df_ab[(df_ab["trigger"] == "TG_W5") & (df_ab["horizon"] == 20) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
        "ta_w5_20d_progression": df_ab[(df_ab["trigger"] == "TA_W5") & (df_ab["horizon"] == 20) & (df_ab["exec_mode"] == "T_Close_PIT")].to_dict(orient="records"),
    }


def main() -> None:
    t0 = time.time()
    p1 = (
        json.load(open(W2C_DIR / "_part1_d1_manifest.json", encoding="utf-8"))
        + json.load(open(W2C_DIR / "_part1_d2a_manifest.json", encoding="utf-8"))
        + json.load(open(W2C_DIR / "_part1_d2b_manifest.json", encoding="utf-8"))
        + json.load(open(W2C_DIR / "_part1_d3_manifest.json", encoding="utf-8"))
    )
    p2 = (
        json.load(open(W2C_DIR / "_part2_d4_manifest.json", encoding="utf-8"))
        + json.load(open(W2C_DIR / "_part2_d5_manifest.json", encoding="utf-8"))
    )
    manifest = p1 + p2
    with open(W2C_DIR / "w2c_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    base = np.load(W2C_DIR / "w2c_eval_base.npz")
    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    fwd_net = {H: base[f"fwd_net_{H}"] for H in HORIZONS}
    csi_fwd = {H: base[f"csi300_fwd_{H}"] for H in HORIZONS}

    tracks = {
        "TA_W5": base["mask_ta_win5"],
        "TB_W5": base["mask_tb_win5"],
        "TG_W5": base["mask_tg_win5"],
        "F6_16_W5": base["mask_f6_16_w5"],
        "V3Pol_W5": base["mask_v3pol_w5"],
        "TA_D0": base["mask_ta_day0"],
        "TB_D0": base["mask_tb_day0"],
        "TG_D0": base["mask_tg_day0"],
        "F6_16_D0": base["mask_f6_16_d0"],
        "V3Pol_D0": base["mask_v3pol_d0"],
        "GT9_D0": base["mask_gt9_d0"],
        "GT10_D0": base["mask_gt10_d0"],
        "Cluster_D0": base["mask_cluster_d0"],
    }
    eras = {
        "All": np.ones(len(u_dates), dtype=bool),
        "IS": (u_dates >= "2021-01-01") & (u_dates <= "2024-12-31"),
        "OOS": u_dates >= "2025-01-01",
    }

    print(f"[W2C Step2] Evaluating {len(manifest)} factors strictly in 2021-2026 (IS 21-24 vs OOS 25-26)...", flush=True)
    rows = []
    for idx, item in enumerate(manifest):
        fn = item["factor"]
        es = item.get("era_scope", "2021_plus_only")
        gr = item.get("granularity", "continuous")
        fp = TMP_SLICE_DIR / f"{fn}.npy"
        if not fp.exists():
            continue
        mat = np.load(fp)
        day_res, cov_scope, cov_act, med_tie5 = _eval_single_factor_all_days(mat, eval_pool, fwd_net, csi_fwd, es, u_dates)
        row = {
            "factor": fn,
            "domain": item["domain"],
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
                    m_te = tr_m & era_m
                    record_grid = (
                        (tr_name in ("TA_W5", "TB_W5", "TG_W5", "F6_16_W5", "V3Pol_W5") and H in (5, 10, 15, 20, 30))
                        or (tr_name in ("TA_D0", "TB_D0", "TG_D0", "F6_16_D0", "V3Pol_D0", "GT9_D0", "GT10_D0", "Cluster_D0") and H in (10, 20))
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

                        min_req = 15 if tr_name.endswith("D0") else 25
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
        era_checks = (ic_ta_i, ic_ta_o, ic_tg_i, ic_tg_o)
        era_pos_cnt = sum(x > 0.0 for x in era_checks)

        mean_ic_atg = (
            0.40 * 0.5 * (_g("TA_W5_10d_All_IC") + _g("TA_W5_20d_All_IC"))
            + 0.35 * 0.5 * (_g("TG_W5_10d_All_IC") + _g("TG_W5_20d_All_IC"))
            + 0.25 * 0.5 * (_g("TB_W5_10d_All_IC") + _g("TB_W5_20d_All_IC"))
        )
        ex_a = 0.5 * (_g("TA_W5_10d_All_T5Ex300") + _g("TA_W5_20d_All_T5Ex300"))
        ex_g = 0.5 * (_g("TG_W5_10d_All_T5Ex300") + _g("TG_W5_20d_All_T5Ex300"))
        ex_b = 0.5 * (_g("TB_W5_10d_All_T5Ex300") + _g("TB_W5_20d_All_T5Ex300"))
        ex_f6 = 0.5 * (_g("F6_16_W5_10d_All_T5Ex300") + _g("F6_16_W5_20d_All_T5Ex300"))
        ex_v3 = 0.5 * (_g("V3Pol_W5_10d_All_T5Ex300") + _g("V3Pol_W5_20d_All_T5Ex300"))
        wr_a = 0.5 * (_g("TA_W5_10d_All_T5WR") + _g("TA_W5_20d_All_T5WR"))
        wr_g = 0.5 * (_g("TG_W5_10d_All_T5WR") + _g("TG_W5_20d_All_T5WR"))
        wr_f6 = 0.5 * (_g("F6_16_W5_10d_All_T5WR") + _g("F6_16_W5_20d_All_T5WR"))
        wr_v3 = 0.5 * (_g("V3Pol_W5_10d_All_T5WR") + _g("V3Pol_W5_20d_All_T5WR"))

        min_n_req = 12 if es == "2024_plus_eps" else 25
        min_cov_req = 10.0 if es == "2024_plus_eps" else 15.0
        hygiene_ok = ((cov_act * 100.0) >= min_cov_req) and (med_tie5 <= 25.0) and (_g("TA_W5_20d_All_n") >= min_n_req)

        steel_score = (
            120.0 * mean_ic_atg
            + 60.0 * (min(ic_ta_i, ic_ta_o) + min(ic_tg_i, ic_tg_o))
            + 0.70 * (ex_a + ex_g + 0.5 * ex_b)
            + 0.35 * (ex_f6 + ex_v3)
            + 0.15 * ((wr_a - 55.0) + (wr_g - 55.0))
            + 0.12 * ((wr_f6 - 60.0) + (wr_v3 - 60.0))
            + 0.75 * era_pos_cnt
        )
        if not hygiene_ok:
            steel_score -= 50.0

        row["era_pos_ic_cnt"] = era_pos_cnt
        row["era_total_cells"] = 4
        row["best_wr_pct"] = round(best_wr, 1)
        row["best_wr_cell"] = best_wr_cell
        row["best_wr_n"] = best_wr_n
        row["best_wr_mean_ret_pct"] = round(best_wr_ret, 2) if np.isfinite(best_wr_ret) else np.nan
        row["hit_75_plus"] = bool(best_wr >= 75.0)
        row["hit_80_plus"] = bool(best_wr >= 80.0)
        row["hit_85_plus"] = bool(best_wr >= 85.0)
        row["hygiene_ok"] = bool(hygiene_ok)
        row["steel_score"] = round(steel_score, 4)
        rows.append(row)

    df_lb = pd.DataFrame(rows).sort_values("steel_score", ascending=False).reset_index(drop=True)
    df_lb["rank"] = np.arange(1, len(df_lb) + 1)
    df_lb.to_csv(W2C_DIR / "w2c_200_factors_leaderboard.csv", index=False, encoding="utf-8-sig")

    # Select Top 40 Steel Factors (hygiene_ok, near-clone |corr| >= 0.96 suppression, broad cross-domain representation)
    df_hyg = df_lb[df_lb["hygiene_ok"]].copy()
    cand_list = df_hyg["factor"].tolist()
    if len(cand_list) < 40:
        cand_list.extend([f for f in df_lb["factor"].tolist() if f not in set(cand_list)])

    ev_rows = np.flatnonzero(base["mask_ta_win5"] | base["mask_tg_win5"])
    rk_vecs = {}
    for fn in cand_list:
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

    def _pair_corr(f1: str, f2: str) -> float:
        vi, vj = rk_vecs[f1], rk_vecs[f2]
        ok = np.isfinite(vi) & np.isfinite(vj)
        if ok.sum() < 100:
            return 0.0
        a, b = vi[ok], vj[ok]
        sa, sb = a.std(), b.std()
        if sa <= 1e-6 or sb <= 1e-6:
            return 0.0
        return float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))

    top40 = []
    picked = set()
    # Pass 1: seed up to 4 non-clone top factors per domain for balanced 5-domain Wave 3 fusion
    for dom in sorted(df_lb["domain"].unique()):
        sub_c = df_hyg[df_hyg["domain"] == dom]["factor"].tolist()
        taken_dom = 0
        for fn in sub_c:
            if fn in picked:
                continue
            if any(abs(_pair_corr(fn, sel)) >= 0.96 for sel in top40):
                continue
            top40.append(fn)
            picked.add(fn)
            taken_dom += 1
            if taken_dom >= 4 or len(top40) >= 40:
                break
        if len(top40) >= 40:
            break

    # Pass 2: fill up to 40 strictly by global steel_score (skipping |corr| >= 0.96 clones)
    for fn in cand_list:
        if len(top40) >= 40:
            break
        if fn in picked:
            continue
        if any(abs(_pair_corr(fn, sel)) >= 0.96 for sel in top40):
            continue
        top40.append(fn)
        picked.add(fn)

    if len(top40) < 40:
        for fn in cand_list:
            if len(top40) >= 40:
                break
            if fn not in picked:
                top40.append(fn)
                picked.add(fn)

    corr_mat = np.eye(len(top40), dtype=np.float32)
    for i in range(len(top40)):
        for j in range(i + 1, len(top40)):
            corr_mat[i, j] = corr_mat[j, i] = _pair_corr(top40[i], top40[j])

    clusters = []
    assigned = {}
    for i, fn in enumerate(top40):
        placed = False
        for cid, members in enumerate(clusters):
            rep_idx = top40.index(members[0])
            if abs(corr_mat[i, rep_idx]) >= 0.70:
                members.append(fn)
                assigned[fn] = cid + 1
                placed = True
                break
        if not placed:
            clusters.append([fn])
            assigned[fn] = len(clusters)

    d5_audit = _run_domain5_ablation(base, tracks)
    with open(W2C_DIR / "w2c_domain5_ablation_audit.json", "w", encoding="utf-8") as f:
        json.dump(d5_audit, f, ensure_ascii=False, indent=2)

    dom_counts = df_lb[df_lb["factor"].isin(top40)]["domain"].value_counts().to_dict()
    prelim = {
        "total_factors_evaluated": len(df_lb),
        "domain_counts_all": df_lb["domain"].value_counts().to_dict(),
        "hygiene_pass_count": int(df_lb["hygiene_ok"].sum()),
        "hit_75_plus_count": int(df_lb["hit_75_plus"].sum()),
        "hit_80_plus_count": int(df_lb["hit_80_plus"].sum()),
        "hit_85_plus_count": int(df_lb["hit_85_plus"].sum()),
        "top40_domain_mix": dom_counts,
        "top40_factors": top40,
        "top40_cluster_map": assigned,
        "num_orthogonal_clusters_top40": len(clusters),
        "clusters": [{"cluster_id": idx + 1, "representative": m[0], "size": len(m), "members": m} for idx, m in enumerate(clusters)],
    }
    with open(W2C_DIR / "_top40_prelim.json", "w", encoding="utf-8") as f:
        json.dump(prelim, f, ensure_ascii=False, indent=2)
    with open(W2C_DIR / "_top40_names.json", "w", encoding="utf-8") as f:
        json.dump(top40, f, ensure_ascii=False, indent=2)

    check_mem("step2_evaluate_w2c")
    print(
        f"[W2C Step2 DONE] {len(df_lb)} factors | hygiene={prelim['hygiene_pass_count']} | "
        f"WR>=75%={prelim['hit_75_plus_count']} | WR>=80%={prelim['hit_80_plus_count']} | WR>=85%={prelim['hit_85_plus_count']} | "
        f"Top40 clusters={len(clusters)} | D5>=85%={d5_audit['cells_hit_85_plus']} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()

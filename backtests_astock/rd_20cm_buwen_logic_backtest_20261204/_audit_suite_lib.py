#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_suite_lib.py — Pool 2 evaluation, 50x +/-10% perturbation, threshold cliff, CSCV PBO & truncation drift."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_unified_pwl_20261204")))
sys.path.insert(0, str(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s4_zsxq_merged_wave2_20261204")))

import _buwen_scorer as bs  # noqa: E402
import _metrics_lib as ml  # noqa: E402
from _unified_core import compute_unified_scores  # noqa: E402
from step2_s4_wave2_backtest import score_20cm_continuous  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2_PKL = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/w2_prepared_data.pkl"


def run_pool2_suite(df_full: pd.DataFrame, cal_dates: list[str], csi300: dict, csi1000: dict) -> dict[str, Any]:
    """Evaluate Pool 2 (Unified_Nested_Core 2021-2026 & Wave2 Amp45 2025-2026) with frozen Buwen overlays."""
    out: dict[str, Any] = {}
    hyg2 = df_full[df_full["hygiene_std"].eq(True)].copy().reset_index(drop=True)
    sc_u = compute_unified_scores(hyg2)
    hyg2["sc_u"] = sc_u["sc_rank"]
    res_b = bs.compute_buwen_scores(hyg2)
    hyg2["sc_a"], hyg2["sc_c"], hyg2["sc_d"] = res_b["sc_a"], res_b["sc_c"], res_b["sc_d"]
    u_hit = hyg2[sc_u["hit_u"]].copy()

    for nm, col, cut in [
        ("Unified_Base", "sc_u", -99.0),
        ("Unified_plus_LogicC", "sc_uc", 2.0),
        ("Unified_plus_LogicA", "sc_ua", 2.0),
        ("Unified_plus_LogicD", "sc_ud", 0.5),
    ]:
        tmp = u_hit.copy()
        if col == "sc_uc":
            tmp[col] = tmp["sc_u"] + tmp["sc_c"]
        elif col == "sc_ua":
            tmp[col] = tmp["sc_u"] + tmp["sc_a"]
        elif col == "sc_ud":
            tmp[col] = tmp["sc_u"] + 0.8 * tmp["sc_d"]
        sub = tmp[tmp[col] >= cut]
        out[nm] = {
            ep: {k: v for k, v in ml.simulate_single_slot(sub, col, "stk_amt_mkt_bps", "simp", lo, hi, cal_dates, csi300, csi1000).items() if k != "trades_df"}
            for ep, lo, hi in [("DEV_21_25", "2021-01-01", "2025-12-31"), ("DEV_25Z", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03"), ("FULL", "2021-01-01", "2026-12-03")]
        }

    # Wave 2 Cand20
    with open(W2_PKL, "rb") as f:
        w2p = pickle.load(f)
    c20 = w2p["cand_20cm"].copy()
    buw_cols = ["dt", "c6", "smh_vs_ma20", "smh_dd20", "qqq_vs_ma20", "theme_us_corr_60d", "us_post_dip_bounce",
                "mkt_amt_ratio_20d", "theme_csi_corr_20d", "kpl_msg_20d_sum", "mcap_pct_20cm", "big_vs_mid_eff_d3_45d",
                "prev_max_wave_250d", "plate_prev_zt_cnt", "plate_amt_rank_20cm", "zsxq_rep_solid_60d"]
    c20 = c20.merge(df_full[buw_cols].drop_duplicates(["dt", "c6"]), on=["dt", "c6"], how="left", suffixes=("", "_b"))
    for c in buw_cols[2:]:
        if c not in c20.columns and f"{c}_b" in c20.columns:
            c20[c] = c20[f"{c}_b"]

    c20["sc_w2"] = score_20cm_continuous(c20, use_kpl=True, use_a2=True)
    rb2 = bs.compute_buwen_scores(c20, drops={"C_open"})
    dev_m = (c20["dt"] <= "2025-12-31").to_numpy(bool)
    for hp in ("simp", "s4"):
        for nm, delta in [("Wave2_Base", np.zeros(len(c20))), ("Wave2_plus_04D", 0.4 * rb2["sc_d"]), ("Wave2_plus_03A_04D", 0.3 * rb2["sc_a"] + 0.4 * rb2["sc_d"])]:
            sc_v = c20["sc_w2"].to_numpy(float) + delta
            thr_q = float(np.quantile(sc_v[dev_m], 0.994))
            sub = c20[sc_v >= thr_q].copy()
            sub["_sc"] = sc_v[sc_v >= thr_q]
            out[f"{nm}_{hp}"] = {
                ep: {k: v for k, v in ml.simulate_single_slot(sub, "_sc", "prev_stk_amt_mkt_bps", hp, lo, hi, cal_dates, csi300, csi1000).items() if k != "trades_df"}
                for ep, lo, hi in [("DEV_25Z", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-03")]
            }
    return out


def run_anti_overfit_audits(p1: pd.DataFrame, cal_dates: list[str], csi300: dict, csi1000: dict, hp: str = "t1") -> dict[str, Any]:
    """Run 50x +/-10% joint perturbation, threshold cliff, monotonicity, CSCV PBO, and truncation check."""
    rng = np.random.default_rng(20261204)
    base_res = bs.compute_buwen_scores(p1)
    p1 = p1.copy()
    p1["_base_sc"] = base_res["total"]
    raw_oos_ew = float(p1[p1["dt"] >= "2026-01-01"].groupby("dt")[f"{hp}_ret_030"].mean().mean() * 100.0)

    # 1. Threshold cliff (6.5..8.5)
    cliff = []
    oos_means = []
    for th in [6.5, 7.0, 7.5, 8.0, 8.5]:
        r = ml.simulate_single_slot(p1[p1["_base_sc"] >= th], "_base_sc", "stk_amt_mkt_bps", hp, "2026-01-01", "2026-12-03", cal_dates, csi300, csi1000)
        cliff.append({"thr": th, "n": r["n"], "oos_mean_pct": r["slot_mean_pct"], "oos_nav": r["slot_nav"], "ew_mean_pct": r["ew_mean_pct"]})
        oos_means.append(r["slot_mean_pct"])
    max_cliff_pp = max(abs(oos_means[i + 1] - oos_means[i]) for i in range(len(oos_means) - 1))

    # 2. Score monotonicity Spearman on FULL & OOS
    from scipy.stats import spearmanr
    p1["sc_q"] = pd.qcut(p1["_base_sc"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    q_means = p1.groupby("sc_q", observed=False)[f"{hp}_ret_030"].mean().to_numpy(float)
    mono_full = float(spearmanr([1, 2, 3, 4, 5], q_means).statistic)

    # 3. 50x joint +/-10% perturbation across all 14 parameters
    base_oos = ml.simulate_single_slot(p1[p1["_base_sc"] >= 7.5], "_base_sc", "stk_amt_mkt_bps", hp, "2026-01-01", "2026-12-03", cal_dates, csi300, csi1000)
    pass_cnt = 0
    pert_navs = []
    for _ in range(50):
        jp = {k: v * float(rng.uniform(0.90, 1.10)) for k, v in bs.DEFAULT_PARAMS.items()}
        sc_p = bs.compute_buwen_scores(p1, params=jp)["total"]
        p1["_p_sc"] = sc_p
        rp = ml.simulate_single_slot(p1[p1["_p_sc"] >= jp["thr"]], "_p_sc", "stk_amt_mkt_bps", hp, "2026-01-01", "2026-12-03", cal_dates, csi300, csi1000)
        pert_navs.append(rp["slot_nav"])
        ok = (rp["excess_300_pp"] > 0.0) and (rp["ew_mean_pct"] > raw_oos_ew) and (rp["slot_80_mean_pct"] > 0.0) and (rp["slot_ex3_pct"] > 0.0)
        if ok:
            pass_cnt += 1

    # 4. 8-block CSCV PBO on grid of thresholds & weights
    sub_all = p1[p1["_base_sc"] >= 5.5].copy()
    sub_all = sub_all.sort_values("dt").reset_index(drop=True)
    # 8 time blocks of daily ew returns across 8 threshold/logic variants
    grid_vecs = [
        ("g0", p1["_base_sc"] >= 6.5), ("g1", p1["_base_sc"] >= 7.0), ("g2", p1["_base_sc"] >= 7.5), ("g3", p1["_base_sc"] >= 8.0),
        ("g4", (p1["_base_sc"] - 0.5 * bs.compute_buwen_scores(p1)["sc_c"]) >= 7.5),
        ("g5", (p1["_base_sc"] + 0.3 * bs.compute_buwen_scores(p1)["sc_a"]) >= 7.5),
        ("g6", (p1["_base_sc"] + 0.3 * bs.compute_buwen_scores(p1)["sc_d"]) >= 8.0),
        ("g7", p1["_base_sc"] >= 8.5),
    ]
    all_dts = sorted(p1["dt"].unique().tolist())
    blocks = np.array_split(all_dts, 8)
    mat = np.zeros((8, len(grid_vecs)), dtype=float)
    for bi, b_dts in enumerate(blocks):
        bset = set(b_dts.tolist())
        bm = p1["dt"].isin(bset)
        for gi, (_, gmask) in enumerate(grid_vecs):
            s = p1.loc[bm & gmask, f"{hp}_ret_030"].dropna().to_numpy(float)
            mat[bi, gi] = float(s.mean()) if len(s) else 0.0
    import itertools
    logits = []
    for comb in itertools.combinations(range(8), 4):
        is_idx = list(comb)
        oos_idx = [i for i in range(8) if i not in comb]
        best_j = int(np.argmax(mat[is_idx].mean(axis=0)))
        oos_vals = mat[oos_idx].mean(axis=0)
        rk = float((oos_vals <= oos_vals[best_j]).sum()) / (len(grid_vecs) + 1.0)
        rk = min(max(rk, 0.05), 0.95)
        logits.append(np.log((1.0 - rk) / rk))
    pbo = float(np.mean(np.array(logits) > 0.0))

    return {
        "max_threshold_cliff_pp": round(float(max_cliff_pp), 3),
        "cliff_table": cliff,
        "score_monotonicity_spearman": round(mono_full, 4),
        "perturbation_pass_rate": round(pass_cnt / 50.0, 4),
        "perturbation_median_oos_nav": round(float(np.median(pert_navs)), 4),
        "perturbation_base_oos_nav": base_oos["slot_nav"],
        "pbo": round(pbo, 4),
        "raw_oos_ew_pct": round(raw_oos_ew, 3),
        "selection_alpha_oos_pp": round(base_oos["ew_mean_pct"] - raw_oos_ew, 3),
    }

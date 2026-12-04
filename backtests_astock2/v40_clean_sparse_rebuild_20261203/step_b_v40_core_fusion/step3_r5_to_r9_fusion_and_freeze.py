#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_r5_to_r9_fusion_and_freeze.py — R5..R9 Evolution & Freeze on IS+VAL_EX924 ONLY (Zero VAULT)."""
from __future__ import annotations

import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from step1_factor_atlas_and_is_primitives import compute_causal_mode_b
from v40_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, W8_CACHE,
    compute_quantile_mono, load_w8_parquet, load_w8_px_hub, rss_mb, slice_d15_metrics,
)
from v40_eval_iv import (
    compute_matched_sel_alpha_pp, eval_arch_on_window, eval_grid15_iv, prebuild_offset_queues,
)
from v40_scorers import BASE_1A_COLS, BASE_1B_COLS, CORE_SPECS, build_v40_features, build_v40_pools, fit_score_is

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def compute_honest_union_dof(cores: list[str], holds: dict[str, int], idle_only: list[str]) -> int:
    """Count exact code-level union DOF across cores (no hidden weights, shared guards counted once)."""
    unique_prims = set()
    for c in cores:
        for col, _ in CORE_SPECS[c]["spec"]:
            unique_prims.add(col)
    base_chip_dof = 3
    trig_map = {"EXO_POL": 1, "EXO_PUS": 2, "ENDO": 2, "ENDO_R": 2, "A1_CORE": 3, "S2": 4, "S2_C": 4, "S2_L": 4, "W6B": 4, "UNIF": 4}
    pool_dof = base_chip_dof + sum(trig_map[c] for c in cores)
    if "A1_CORE" in cores and ("EXO_POL" in cores or "ENDO" in cores or "ENDO_R" in cores):
        pool_dof -= 1
    unique_holds = len(set(holds[c] for c in cores))
    exec_dof = len(cores) + unique_holds + 2 + (1 if len(cores) > 1 else 0) + (1 if idle_only else 0)
    return int(pool_dof + len(unique_prims) + exec_dof)


def main() -> None:
    t0 = time.time()
    px = load_w8_px_hub(VAL_HI)
    fwd = pd.read_parquet(W8_CACHE / "w8_fwd_iv.parquet", columns=["date", "code6", "fwd_5d", "fwd_10d"])
    df1a = load_w8_parquet(W8_CACHE / "w8_feat_1a_iv.parquet", columns=BASE_1A_COLS)
    df1b = load_w8_parquet(W8_CACHE / "w8_feat_1b_iv.parquet", columns=BASE_1B_COLS)
    ds = df1a["date"].astype(str).to_numpy()
    m_iv = ds <= VAL_HI
    df1a, df1b, fwd = df1a.loc[m_iv].reset_index(drop=True), df1b.loc[m_iv].reset_index(drop=True), fwd.loc[m_iv].reset_index(drop=True)
    ds = df1a["date"].astype(str).to_numpy()
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))

    fb_idx = np.flatnonzero((df1a["is_zt"].to_numpy() == 1) & (df1a["streak"].to_numpy() == 1) & (df1b["tox_90d_t1_0925"].to_numpy() == 0) & (df1a["reg_risk_10d"].to_numpy() == 0))
    mb_sub = compute_causal_mode_b(df1a.iloc[fb_idx], px, hold_days=10)
    mb_t1_cl = np.full(len(df1a), np.nan, dtype=np.float32); mb_t1_zt = np.zeros(len(df1a), dtype=np.int8); mb_t2_op = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_buy = np.zeros(len(df1a), dtype=bool); mb_fwd = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_t1_cl[fb_idx], mb_t1_zt[fb_idx], mb_t2_op[fb_idx], mb_buy[fb_idx], mb_fwd[fb_idx] = mb_sub["t1_cl_ret"], mb_sub["t1_is_zt"], mb_sub["t2_op_ret"], mb_sub["t2_buyable"], mb_sub["fwd_mb_10d"]

    feats = build_v40_features(df1a, df1b, mb_t1_cl, mb_t2_op)
    pools = build_v40_pools(df1a, df1b, mb_buy, mb_t1_zt, mb_t1_cl, mb_t2_op)
    y5 = fwd["fwd_5d"].to_numpy(np.float64)
    y10 = fwd["fwd_10d"].to_numpy(np.float64)
    y_map = {"EXO_POL": y10, "EXO_PUS": y10, "ENDO": y10, "ENDO_R": y10, "A1_CORE": y10, "S2": y5, "S2_C": y5, "S2_L": y5, "W6B": mb_fwd.astype(np.float64), "UNIF": y5}

    scores_map: dict[str, np.ndarray] = {}
    scalers_frozen: dict[str, dict[str, Any]] = {}
    core_mono: dict[str, dict[str, Any]] = {}
    print("=== R5: IS-Frozen Scorers 6-Bin Monotonicity (IS vs VAL_EX924) ===", flush=True)
    for cname, sp in CORE_SPECS.items():
        pm = pools[sp["pool"]]
        sc, fitted = fit_score_is(feats, sp["spec"], pm & m_is)
        scores_map[cname] = sc
        scalers_frozen[cname] = fitted
        mi = compute_quantile_mono(sc[pm & m_is], y_map[cname][pm & m_is], 6)
        mv = compute_quantile_mono(sc[pm & m_val], y_map[cname][pm & m_val], 6)
        core_mono[cname] = {"is_sp": mi["bin_spearman"], "val_sp": mv["bin_spearman"], "is_bins": [b["mean_pct"] for b in mi["bins"]], "val_bins": [b["mean_pct"] for b in mv["bins"]]}
        print(f"  {cname:8s} | IS_Sp={mi['bin_spearman']:+.4f} VAL_Sp={mv['bin_spearman']:+.4f} | IS_B6={mi['bins'][-1]['mean_pct']:+.2f}% VAL_B6={mv['bins'][-1]['mean_pct']:+.2f}%", flush=True)

    meta_df = df1a[["date", "code6", "name", "sw2"]].copy()

    # R9 Clean Frozen Lineup (Strictly frozen on IS+VAL_EX924 BEFORE R10 VAULT!)
    arch_defs = [
        # 1) Standalone sparse cores (<= 17 DOF)
        ("A1_Lite", ["A1_CORE"], {"A1_CORE": 56.0}, {"A1_CORE": 8}, ["A1_CORE"], []),
        ("A2_Lite_ER", ["EXO_POL", "ENDO_R"], {"EXO_POL": 58.0, "ENDO_R": 60.0}, {"EXO_POL": 10, "ENDO_R": 8}, ["EXO_POL", "ENDO_R"], []),
        ("A2_Lite_S2C", ["EXO_POL", "S2_C"], {"EXO_POL": 58.0, "S2_C": 70.0}, {"EXO_POL": 10, "S2_C": 7}, ["EXO_POL", "S2_C"], []),
        ("Lite_S2", ["S2"], {"S2": 70.0}, {"S2": 7}, ["S2"], []),
        ("Lite_S2C", ["S2_C"], {"S2_C": 72.0}, {"S2_C": 7}, ["S2_C"], []),
        ("Lite_W6B", ["W6B"], {"W6B": 58.0}, {"W6B": 10}, ["W6B"], []),
        # 2) Paradigm 1: Unified 1-Core (<= 17 DOF)
        ("V4_Unif_h6", ["UNIF"], {"UNIF": 64.0}, {"UNIF": 6}, ["UNIF"], []),
        ("V4_Unif_h5", ["UNIF"], {"UNIF": 62.0}, {"UNIF": 5}, ["UNIF"], []),
        ("V4_Unif_W6B8", ["UNIF", "W6B"], {"UNIF": 64.0, "W6B": 58.0}, {"UNIF": 6, "W6B": 8}, ["UNIF", "W6B"], []),
        # 3) Paradigm 2: Orthogonal Multi-Core Fixed Priority
        ("V4_M1_A1_S2", ["A1_CORE", "S2"], {"A1_CORE": 56.0, "S2": 70.0}, {"A1_CORE": 8, "S2": 7}, ["A1_CORE", "S2"], []),
        ("V4_M1_A1_S2L", ["A1_CORE", "S2_L"], {"A1_CORE": 56.0, "S2_L": 70.0}, {"A1_CORE": 8, "S2_L": 7}, ["A1_CORE", "S2_L"], []),
        ("V4_M2_A1_W6_S2", ["A1_CORE", "W6B", "S2"], {"A1_CORE": 56.0, "W6B": 58.0, "S2": 70.0}, {"A1_CORE": 8, "W6B": 8, "S2": 7}, ["A1_CORE", "W6B", "S2"], []),
        ("V4_M2_A1_S2_W6", ["A1_CORE", "S2", "W6B"], {"A1_CORE": 56.0, "S2": 70.0, "W6B": 60.0}, {"A1_CORE": 8, "S2": 7, "W6B": 8}, ["A1_CORE", "S2", "W6B"], []),
        ("V4_M2_A1_S2_W58", ["A1_CORE", "S2", "W6B"], {"A1_CORE": 56.0, "S2": 70.0, "W6B": 58.0}, {"A1_CORE": 8, "S2": 7, "W6B": 8}, ["A1_CORE", "S2", "W6B"], []),
        ("V4_M3_A2_S2C", ["EXO_POL", "ENDO_R", "S2_C"], {"EXO_POL": 58.0, "ENDO_R": 60.0, "S2_C": 70.0}, {"EXO_POL": 10, "ENDO_R": 8, "S2_C": 7}, ["EXO_POL", "ENDO_R", "S2_C"], []),
        ("V4_M4_A2_W6_S2C", ["EXO_POL", "ENDO_R", "W6B", "S2_C"], {"EXO_POL": 58.0, "ENDO_R": 60.0, "W6B": 58.0, "S2_C": 70.0}, {"EXO_POL": 10, "ENDO_R": 8, "W6B": 8, "S2_C": 7}, ["EXO_POL", "W6B", "ENDO_R", "S2_C"], []),
        # 4) Direct Leave-One-Out Ablations for V4_M2_A1_W6_S2
        ("ABL_A1_W6B8", ["A1_CORE", "W6B"], {"A1_CORE": 56.0, "W6B": 58.0}, {"A1_CORE": 8, "W6B": 8}, ["A1_CORE", "W6B"], []),
        ("ABL_W6B8_S2", ["W6B", "S2"], {"W6B": 58.0, "S2": 70.0}, {"W6B": 8, "S2": 7}, ["W6B", "S2"], []),
    ]

    print("\n=== R8-R9 Frozen Lineup Verification on IV (Zero VAULT) ===", flush=True)
    frozen_arches: list[dict[str, Any]] = []
    for name, cores, thrs, holds, prio, idle in arch_defs:
        qoff = prebuild_offset_queues(meta_df, px, scores_map, pools, CORE_SPECS, thrs, holds, VAL_HI)
        arch = {"name": name, "cores": cores, "thrs": thrs, "holds": holds, "prio": prio, "idle_only": idle, "min_flat": 1 if idle else 0}
        sim_iv = eval_arch_on_window(px, qoff, arch, IS_LO, VAL_HI, exclude_924=True)
        mis = slice_d15_metrics(sim_iv, IS_LO, IS_HI)
        mval = slice_d15_metrics(sim_iv, VAL_LO, VAL_HI, exclude_924=True)
        miv = slice_d15_metrics(sim_iv, IS_LO, VAL_HI, exclude_924=True)
        g15 = eval_grid15_iv(px, qoff, arch)
        upm = np.zeros(len(df1a), dtype=bool)
        for c in cores:
            upm |= pools[CORE_SPECS[c]["pool"]]
        ref_y = y5 if (cores == ["S2"] or cores == ["S2_C"] or cores == ["UNIF"]) else (mb_fwd.astype(np.float64) if cores == ["W6B"] else y10)
        sel_iv = compute_matched_sel_alpha_pp(sim_iv["trades"], ds, upm, ref_y, IS_LO, VAL_HI, exclude_924=True)
        dof = compute_honest_union_dof(cores, holds, idle)
        tr_iv = sim_iv["trades"]
        comp = {str(k): int(v) for k, v in tr_iv["strat"].value_counts().items()} if len(tr_iv) else {}
        arch.update({
            "true_dof": dof,
            "iv_30": miv, "is_30": mis, "val_ex924_30": mval,
            "grid15_iv": {k: v for k, v in g15.items() if k != "cells"},
            "sel_alpha_iv_pp": sel_iv, "strat_counts_iv": comp,
        })
        frozen_arches.append(arch)
        print(
            f"  {name:17s} DOF={dof:2d} | IS={mis['mult']:5.2f}x VAL={mval['mult']:5.2f}x IV={miv['mult']:5.2f}x(n={miv['n']:2d},ex3={miv['ex3_mult']:.2f}x,mdd={miv['mdd_pct']:5.1f}%) "
            f"| Pert={g15['pert_iv']:.2f} med15={g15['med15_iv']:.2f}x Cliff={g15['cliff_iv_pp']:.2f} PBO={g15['pbo_iv']:.3f} Sel={sel_iv:+.1f}pp | {comp}",
            flush=True,
        )

    out_obj = {
        "r9_frozen_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vault_untouched": True,
        "core_specs": CORE_SPECS,
        "core_monotonicity_iv": core_mono,
        "scalers_is_frozen": scalers_frozen,
        "architectures": frozen_arches,
    }
    (CACHE_DIR / "r9_v40_frozen.json").write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
    print(f"\n[Step 3 DONE & R9 FROZEN in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()

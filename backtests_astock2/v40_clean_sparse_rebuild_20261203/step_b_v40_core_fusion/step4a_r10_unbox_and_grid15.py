#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4a_r10_unbox_and_grid15.py — R10 Single-Shot Blind VAULT Unboxing & Full V2.0 Metrics."""
from __future__ import annotations

import gc
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from step1_factor_atlas_and_is_primitives import compute_causal_mode_b
from v40_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO,
    VAL_HI, VAL_LO, VLT_HI, VLT_LO, W8_CACHE,
    compute_quantile_mono, load_w8_parquet, load_w8_px_hub, rss_mb,
)
from v40_eval_r10 import eval_full_arch
from v40_scorers import BASE_1A_COLS, BASE_1B_COLS, build_v40_features, build_v40_pools, fit_score_is

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_v40_frozen.json").read_text())
    core_specs = r9["core_specs"]
    scalers_is = r9["scalers_is_frozen"]
    arches = r9["architectures"]

    px = load_w8_px_hub(VLT_HI)
    c3 = px["c300_c"]
    dh = px["dates"]
    mv_idx = np.flatnonzero((dh >= VLT_LO) & (dh <= VLT_HI))
    c3_vlt = float(c3[mv_idx[-1]] / c3[max(0, int(mv_idx[0]) - 1)])

    df1a = load_w8_parquet(W8_CACHE / "w8_feat_1a_full.parquet", columns=BASE_1A_COLS)
    df1b = load_w8_parquet(W8_CACHE / "w8_feat_1b_full.parquet", columns=BASE_1B_COLS)
    fwd = load_w8_parquet(W8_CACHE / "w8_fwd_full.parquet", columns=["date", "code6", "fwd_5d", "fwd_10d"])
    assert len(df1a) == len(df1b) == len(fwd)

    ds = df1a["date"].astype(str).to_numpy()
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_oos = (ds >= VAL_LO) & (ds <= VLT_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_vlt = (ds >= VLT_LO) & (ds <= VLT_HI)
    m_q426 = (ds >= "2026-07-01") & (ds <= VLT_HI)

    fb_idx = np.flatnonzero((df1a["is_zt"].to_numpy() == 1) & (df1a["streak"].to_numpy() == 1) & (df1b["tox_90d_t1_0925"].to_numpy() == 0) & (df1a["reg_risk_10d"].to_numpy() == 0))
    mb_sub = compute_causal_mode_b(df1a.iloc[fb_idx], px, hold_days=10)
    mb_t1_cl = np.full(len(df1a), np.nan, dtype=np.float32); mb_t1_zt = np.zeros(len(df1a), dtype=np.int8); mb_t2_op = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_buy = np.zeros(len(df1a), dtype=bool); mb_fwd = np.full(len(df1a), np.nan, dtype=np.float32)
    mb_t1_cl[fb_idx], mb_t1_zt[fb_idx], mb_t2_op[fb_idx], mb_buy[fb_idx], mb_fwd[fb_idx] = mb_sub["t1_cl_ret"], mb_sub["t1_is_zt"], mb_sub["t2_op_ret"], mb_sub["t2_buyable"], mb_sub["fwd_mb_10d"]

    feats = build_v40_features(df1a, df1b, mb_t1_cl, mb_t2_op)
    pools = build_v40_pools(df1a, df1b, mb_buy, mb_t1_zt, mb_t1_cl, mb_t2_op)
    meta_df = df1a[["date", "code6", "name", "sw2"]].copy()
    y5 = fwd["fwd_5d"].to_numpy(np.float64)
    y10 = fwd["fwd_10d"].to_numpy(np.float64)
    del df1a, df1b, fwd, mb_sub, mb_t1_cl, mb_t1_zt, mb_t2_op, mb_buy
    gc.collect()

    scores_map: dict[str, np.ndarray] = {}
    core_mono_full: dict[str, dict[str, Any]] = {}
    y_map = {"EXO_POL": y10, "EXO_PUS": y10, "ENDO": y10, "ENDO_R": y10, "A1_CORE": y10, "S2": y5, "S2_C": y5, "S2_L": y5, "W6B": mb_fwd.astype(np.float64), "UNIF": y5}
    print("=== R10 Blind Unboxing: Full 5-Epoch 6-Bin Monotonicity ===", flush=True)
    for cname, sp in core_specs.items():
        sc, _ = fit_score_is(feats, sp["spec"], np.zeros(len(ds), dtype=bool), fitted=scalers_is[cname])
        scores_map[cname] = sc
        pm = pools[sp["pool"]]
        yv = y_map[cname]
        row_m = {}
        for ep, em in [("IS", m_is), ("VAL_EX924", m_val), ("OOS_EX924", m_oos), ("VAULT", m_vlt), ("Q4_2026", m_q426)]:
            qm = compute_quantile_mono(sc[pm & em], yv[pm & em], 6)
            row_m[ep] = {"n": qm["n"], "sp": qm["bin_spearman"], "b6": qm["bins"][-1]["mean_pct"] if qm["bins"] else None}
        core_mono_full[cname] = row_m
        print(f"  {cname:8s} | IS={row_m['IS']['sp']} VAL={row_m['VAL_EX924']['sp']} OOS={row_m['OOS_EX924']['sp']} VLT={row_m['VAULT']['sp']} Q4_26={row_m['Q4_2026']['sp']} (VLT_B6={row_m['VAULT']['b6']}%)", flush=True)
    del feats, mb_fwd
    gc.collect()

    sig9 = pd.read_parquet("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_clean_sparse_rebuild_20261203/step_a_lite_s2_and_w6b/lite_s2_signals.parquet")
    sig9["code6"] = sig9["code6"].astype(str).str.zfill(6)
    sig9_meta = sig9[["date", "code6", "name", "sw2"]].copy()
    sc9 = sig9["score"].to_numpy(float)
    tie9 = sig9["tie_score"].to_numpy(float)
    p_idx9 = (sig9["pass_flag"].to_numpy() == 1) & sig9["buyable_v3"].to_numpy(bool)
    raw_ew9_df = sig9[["date", "raw_ew_ret_10d"]].drop_duplicates("date")
    del sig9
    gc.collect()

    print(f"\n=== R10 Full Unboxing & V2.0 Gates ({len(arches)} frozen architectures) | RSS={rss_mb()} MB ===", flush=True)
    results: list[dict[str, Any]] = []
    trades_dir = CACHE_DIR / "trades_by_arch"
    trades_dir.mkdir(exist_ok=True)
    for arch in arches:
        y_use = y5 if arch["cores"] in (["S2"], ["S2_C"], ["S2_L"], ["UNIF"]) else y10
        rec, tr_df = eval_full_arch(
            arch, px, meta_df, scores_map, pools, core_specs,
            sig9_meta, sc9, tie9, p_idx9, ds, y_use, c3_vlt, raw_ew9_df,
        )
        results.append(rec)
        tr_df.to_csv(trades_dir / f"trades_{arch['name']}.csv", index=False)
        f30, v30, g15, a12 = rec["full_30"], rec["vault_30"], rec["grid15_full"], rec["anchors_12_summary"]
        print(
            f"  {arch['name']:23s} D={rec['true_dof']:2d} N/D={rec['n_over_dof']:.2f} | "
            f"FULL={f30['mult']:6.2f}x ex3={f30['ex3_mult']:5.2f}x ex5={f30['ex5_mult']:4.2f}x MDD={f30['mdd_pct']:5.1f}% Cal={f30['calmar']:4.2f} | "
            f"VLT={v30['mult']:4.2f}x (120b={rec['vault_120']['mult']:.2f}x) A12=[{a12['min']:.2f}..{a12['max']:.2f},med={a12['med']:.2f}] | "
            f"PBO={g15['pbo']:.3f} Pert50={g15['pert_strict_50b']:.2f} PertCSI={g15['pert_gt_csi']:.2f} Cliff={g15['max_threshold_cliff_pp']:.2f} SelOOS={rec['sel_alpha_pp']['OOS_EX924']:+.1f}",
            flush=True,
        )

    out_obj = {
        "csi300_vault_mult": round(c3_vlt, 4),
        "core_monotonicity_full": core_mono_full,
        "results": results,
    }
    (CACHE_DIR / "r10_full_unbox.json").write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
    print(f"\n[Step 4a DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()

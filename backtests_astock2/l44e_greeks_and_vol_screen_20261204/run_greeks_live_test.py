#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_greeks_live_test.py — Within-branch Greek check (IS+VAL) + Soft-Priority live showdown."""
from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
L44D = THIS.parent / "l44d_constructive_iterations_20261204"
L44C = THIS.parent / "l44c_vol_anomaly_tiered_exit_20261204"
L44A = THIS.parent / "l44_mainline_0925_fusion_20261204"
L43 = THIS.parent / "l43_resonance_climax_and_clock_switches_20261204"
L41 = THIS.parent / "l41_spiral_resonance_sorting_exits_20261203"
W10 = THIS.parent / "v40_a1_plus_nested_rotation_20261203"
for p in (THIS, L44D, L44C, L44A, L43, L41, W10):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from l43_common import (
    B1_SPEC, IS_LO, VLT_HI, build_l43_ctx, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, score_l41_scheme,
)
from l44_common import build_l44_ctx, compute_best_comp_rk, extract_row_0925_feats
from l44_schemes import apply_l44_scheme
from l41_sim_engine import build_l41_queue
from l44c_vol_features import build_vol_anomaly_mats
from l44d_sim import run_exact_sim
from run_greeks_probe import compute_row_greeks

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    # 1. Within-branch check on already-computed IS+VAL cand90 parquet
    g = pd.read_parquet(THIS / "greeks_isval_cand90.parquet")
    g95 = g[g["score"] >= 95.0]
    print("=== WITHIN-BRANCH GREEKS (IS+VAL, score>=95, Q4-Q1 10d spread) ===")
    for br in ["POL", "SG", "PB", "ROT", "US"]:
        sub = g95[g95["branch"] == br]
        if len(sub) < 40:
            continue
        parts = []
        for c in ["vol20", "beta_20d", "vega_exp", "alpha_20d", "gamma_conv"]:
            q = pd.qcut(sub[c].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
            m = sub.groupby(q, observed=False)["r10"].mean()
            parts.append(f"{c}={float(m['Q4']-m['Q1']):+5.2f}%")
        print(f"  {br:4s} (n={len(sub):4d}) | " + " | ".join(parts))

    # 2. Full-period causal Greeks on score>=95 rows for soft-priority showdown
    px = load_px_hub(VLT_HI)
    vm = build_vol_anomaly_mats(px)
    df = load_l41_pool("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    ctx43 = build_l43_ctx(px, VLT_HI)
    ctx44 = build_l44_ctx(px, ctx43, VLT_HI)
    rf = extract_row_0925_feats(df, ctx44)
    def_rk = compute_best_comp_rk(ctx44, rf)
    fspecs = json.loads((L44A / "_cache/l44_frozen_specs.json").read_text())["specs"]
    sc_c2, tr_c2, tk_c2 = apply_l44_scheme(feat, rf, ctx43, ctx44, sc0, br0, rc0, tr0, fspecs["C2"], def_rk)

    elig = sc0 >= 95.0
    gf = compute_row_greeks(px, df, elig)
    N_df = len(df)
    r_vol = np.full(N_df, 0.03, dtype=np.float32)
    r_beta = np.full(N_df, 1.0, dtype=np.float32)
    r_vega = np.full(N_df, 1.0, dtype=np.float32)
    r_amp = np.full(N_df, 0.04, dtype=np.float32)
    idx = gf["row_i"].to_numpy()
    r_vol[idx] = gf["vol20"].to_numpy()
    r_beta[idx] = gf["beta_20d"].to_numpy()
    r_vega[idx] = gf["vega_exp"].to_numpy()
    r_amp[idx] = gf["amp20"].to_numpy()

    def _run(tag: str, sc_in: np.ndarray, tr_in: np.ndarray, tk: int) -> None:
        qd = build_l41_queue(df, px, sc_in, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr_in, end_cutoff=VLT_HI, top_k=tk)
        r = run_exact_sim(px, vm, qd, IS_LO, VLT_HI, "E0")
        print(f"  {tag:28s} | FULL={r['full']:6.2f}x | IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | MDD={r['mdd']:6.2f}% Cal={r['cal']:4.2f} | n={r['n']:2d} wr={r['wr']:4.1f}% vlt_wr={r['vlt_wr']:4.1f}%")

    print("\n=== SOFT-PRIORITY GREEKS SHOWDOWN (NEVER DROP TO EMPTY CASH) ===")
    for nm, sc_b, tr_b, tk_b in [("E0", sc0, tr0, 8), ("C2", sc_c2, tr_c2, tk_c2)]:
        _run(f"{nm}_BASE", sc_b, tr_b, tk_b)
        # G1: Soft priority Beta >= 0.8 (deprioritize low-beta sleepy stocks when high-beta exists)
        _run(f"{nm}_SoftBeta>=0.8", sc_b, np.where(r_beta >= 0.8, tr_b + 1, tr_b).astype(np.int8), tk_b)
        # G2: Soft priority Vega expansion >= 1.05 (vol expanding > 20d avg)
        _run(f"{nm}_SoftVega>=1.05", sc_b, np.where(r_vega >= 1.05, tr_b + 1, tr_b).astype(np.int8), tk_b)
        # G3: Soft priority Vol20 >= 2.2% (non-dead volatility)
        _run(f"{nm}_SoftVol20>=2.2%", sc_b, np.where(r_vol >= 0.022, tr_b + 1, tr_b).astype(np.int8), tk_b)
        # G4: Gentle score nudge (+0..3 pts inside >=95 for Beta + Vega, never overrides huge score gap)
        nudge = np.clip((r_beta - 0.8) * 1.2, -1.5, 2.0) + np.clip((r_vega - 1.0) * 2.0, -1.0, 2.0)
        sc_g4 = np.where(sc_b >= 95.0, np.maximum(sc_b + nudge, 95.01), -1e9)
        _run(f"{nm}_GentleBetaVega(+-3)", sc_g4, tr_b, tk_b)
        # G5: Only ROT branch avoids dead low-vol/low-beta (soft deprioritize ROT with amp<3% or beta<0.7)
        dead_rot = (br0 == "ROT") & ((r_amp < 0.030) | (r_beta < 0.70))
        _run(f"{nm}_ROT_AvoidDead", sc_b, np.where(~dead_rot, tr_b + 1, tr_b).astype(np.int8), tk_b)
        # G6: Hard veto ONLY dead ROT (amp < 2.6% and beta < 0.65 -> pure utility/bank dead water)
        hard_dead_rot = (br0 == "ROT") & (r_amp < 0.026) & (r_beta < 0.65)
        _run(f"{nm}_HardVeto_DeadROT", np.where(hard_dead_rot, -1e9, sc_b), tr_b, tk_b)

if __name__ == "__main__":
    main()

"""S2 (轮动) 10-Round Smooth Continuous Evolution with Dual-Neighborhood Plateau Gate.

Strictly separates R1-R9 (IS + VAL checkpoints, zero VAULT access) from R10 (single VAULT unboxing).
All adjustments use smooth piecewise-linear gradients (`0.1`-pt granularity), zero hard cuts,
and resolve native `qc=91` bucket cliffs via tie/factor fine-graining.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import wave2b_engine as eng
import wave2b_coev_harness as harn

FAM = "S2"
THR0 = 91.0
H_DAYS = 10
OUT_DIR = eng.WAVE2B_DIR / "track_s2"


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    """Define smooth continuous pwl candidate specs across R1..R9 stages (IS+VAL only).

    Key finding from Buwen bucket-decomposition rule:
      - Native S2 relies on `tie_orig` inside integer `sc_orig` buckets (91, 92, 93...).
      - Overwriting `tie_orig` with +-4 pt swings degrades Rank-1 selection, whereas preserving a
        continuous `tie_orig` anchor (`cs_ramp`) + smooth `pwl` slopes in [-0.35, +0.65] cleanly
        improves IS (1.362x -> 1.553x, min15=1.42x) AND doubles VALex min15 (0.787x -> 1.482x)!
    """
    r1 = []

    # R2-R4: Cross-Strategy Zero-Fin (Layer A <= 15:00)
    r2_cross = [
        {"col": "tie_orig", "kind": "cs_ramp", "lo_y": -0.10, "hi_y": 0.18, "w": 1.0},
        {"col": "d11_pm_hold", "kind": "pwl", "kx": [0.0, 1.0, 4.0, 10.0], "ky": [-0.12, 0.14, 0.42, 0.62], "fill": 0.0, "w": 1.0},
        {"col": "d3_lhasa_max_10d", "kind": "pwl", "kx": [0.0, 0.12, 0.28], "ky": [0.0, -0.08, -0.20], "fill": 0.0, "w": 1.0},
    ]
    r3_cross_refined = [
        {"col": "tie_orig", "kind": "cs_ramp", "lo_y": -0.12, "hi_y": 0.15, "w": 1.0},
        {"col": "d11_pm_hold", "kind": "pwl", "kx": [0.0, 1.0, 4.0, 10.0], "ky": [-0.12, 0.15, 0.45, 0.65], "fill": 0.0, "w": 1.0},
        {"col": "d3_lhasa_max_10d", "kind": "pwl", "kx": [0.0, 0.12, 0.28], "ky": [0.0, -0.08, -0.20], "fill": 0.0, "w": 1.0},
    ]
    r4_cross_lock = r3_cross_refined

    # R5-R7: Add astock Thermometer Layer A (<= 15:00)
    # Note: keep Layer A gentle so rotational winners aren't wiped out
    r5_thm_a = r4_cross_lock + [
        {"col": "thm_m1_early_no_siphon", "kind": "pwl", "kx": [0.0, 1.0], "ky": [0.0, 0.15], "fill": 0.0, "w": 1.0},
    ]
    r6_thm_a_opt = [
        {"col": "tie_orig", "kind": "cs_ramp", "lo_y": -0.10, "hi_y": 0.18, "w": 1.0},
        {"col": "d11_pm_hold", "kind": "pwl", "kx": [0.0, 1.0, 4.0, 10.0], "ky": [-0.12, 0.15, 0.45, 0.65], "fill": 0.0, "w": 1.0},
        {"col": "d3_lhasa_max_10d", "kind": "pwl", "kx": [0.0, 0.12, 0.28], "ky": [0.0, -0.08, -0.20], "fill": 0.0, "w": 1.0},
        {"col": "thm_m1_early_no_siphon", "kind": "pwl", "kx": [0.0, 1.0], "ky": [0.0, 0.12], "fill": 0.0, "w": 1.0},
        {"col": "thm_m1x_20cm_1d", "kind": "pwl", "kx": [0.0, 1.5, 3.0], "ky": [0.03, -0.05, -0.14], "fill": 0.0, "w": 1.0},
    ]
    r7_thm_a_lock = r6_thm_a_opt

    # R8-R9: Add Layer B (> 15:00 & <= T+1 09:25):
    #   - t1o_m2_dead_any_sw2 (+0.40): T-close SW2 news-vs-price dead-narrative rotational bounce
    #   - t1o_lhb_t0_lhasa (-0.28 max): T 17:30 LHB Lhasa crowd exit filter
    r8_thm_full = [
        {"col": "tie_orig", "kind": "cs_ramp", "lo_y": -0.10, "hi_y": 0.18, "w": 1.0},
        {"col": "d11_pm_hold", "kind": "pwl", "kx": [0.0, 1.0, 4.0, 10.0], "ky": [-0.15, 0.12, 0.40, 0.60], "fill": 0.0, "w": 1.0},
        {"col": "t1o_m2_dead_any_sw2", "kind": "pwl", "kx": [0.0, 1.0], "ky": [-0.05, 0.40], "fill": 0.0, "w": 1.0},
        {"col": "t1o_lhb_t0_lhasa", "kind": "pwl", "kx": [0.08, 0.20, 0.35], "ky": [0.0, -0.12, -0.28], "fill": 0.0, "w": 1.0},
    ]
    r9_thm_full_locked = r8_thm_full

    return {
        "R1_Native": {"terms": r1, "layer": "Base"},
        "R2_Cross_Init": {"terms": r2_cross, "layer": "Cross_LE1500"},
        "R3_Cross_VAL_Chk": {"terms": r3_cross_refined, "layer": "Cross_LE1500"},
        "R4_Cross_Lock": {"terms": r4_cross_lock, "layer": "Cross_LE1500"},
        "R5_Thm_A_Init": {"terms": r5_thm_a, "layer": "Thm_LE1500"},
        "R6_Thm_A_VAL_Chk": {"terms": r6_thm_a_opt, "layer": "Thm_LE1500"},
        "R7_Thm_A_Lock": {"terms": r7_thm_a_lock, "layer": "Thm_LE1500"},
        "R8_Thm_B_Init": {"terms": r8_thm_full, "layer": "Thm_FullPIT"},
        "R9_Thm_B_Lock": {"terms": r9_thm_full_locked, "layer": "Thm_FullPIT"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="r1_r9", choices=["r1_r9", "r10"])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hub, _, ref_tags = eng.load_ro_hub_and_ref()
    df_iv = pd.read_parquet(eng.CACHE_DIR / "pool_s2_isval.parquet")
    tags = eng.extend_tags_from_dfs(ref_tags, hub, {FAM: df_iv})
    specs = build_stage_candidates()

    if args.phase == "r1_r9":
        diag_rows = []
        print(f"=== {FAM} ({eng.STRAT_NAMES_CN[FAM]}) ROUNDS 1-9 (IS+VAL ONLY, VAULT LOCKED) ===")
        for rname, sp in specs.items():
            pt = harn.eval_isval_single_point(df_iv, FAM, hub, tags, sp["terms"], THR0, w_mult=1.0)
            g15 = harn.eval_15_neighborhood_isval(df_iv, FAM, hub, tags, sp["terms"], THR0)
            rec = {
                "round": rname, "layer": sp["layer"],
                "is_mult": pt["IS"]["mult"], "is_ex3": pt["IS"]["ex3_mult"], "is_n": pt["IS"]["n"], "is_wr": pt["IS"]["wr_pct"], "is_mdd": pt["IS"]["mdd_pct"],
                "is_21_22_23": [pt["IS_yearly"][y]["mult"] for y in ("2021", "2022", "2023")],
                "val_ex_mult": pt["VAL_EX924"]["mult"], "val_ex_n": pt["VAL_EX924"]["n"], "val_ex_mdd": pt["VAL_EX924"]["mdd_pct"],
                "val_raw_mult": pt["VAL_RAW"]["mult"],
                "is_min15": g15["is_min15"], "is_med15": g15["is_med15"],
                "val_ex_min15": g15["val_ex_min15"], "val_ex_med15": g15["val_ex_med15"],
                "comb_min15": g15["comb_min15"], "comb_med15": g15["comb_med15"],
            }
            diag_rows.append(rec)
            print(
                f"  {rname:<18s} | IS={rec['is_mult']:.3f}x({rec['is_n']}t, min15={rec['is_min15']:.2f}x) {rec['is_21_22_23']} | "
                f"VALex={rec['val_ex_mult']:.3f}x({rec['val_ex_n']}t, min15={rec['val_ex_min15']:.2f}x, med15={rec['val_ex_med15']:.2f}x)"
            )
            if rname in ("R4_Cross_Lock", "R7_Thm_A_Lock", "R9_Thm_B_Lock"):
                # Print 15-cell matrix & cliff diagnostics if min15 < 1.35 or val_ex_min15 < 2.5
                if rec["val_ex_min15"] < 2.5 or rec["is_min15"] < 1.25:
                    blame = harn.decompose_cliff_blame(df_iv, FAM, hub, tags, sp["terms"], THR0)
                    print(f"    [Cliff Debug {rname}] top blame:", blame[:3])

        with open(OUT_DIR / "r1_r9_isval_summary.json", "w") as f:
            json.dump(diag_rows, f, indent=2, ensure_ascii=False)
        return

    # Phase R10: Single VAULT Unboxing
    df_va = pd.read_parquet(eng.CACHE_DIR / "pool_s2_vault.parquet")
    df_all = pd.concat([df_iv, df_va], ignore_index=True)
    df_tr = pd.read_parquet(eng.CACHE_DIR / "trunc_s2_20241231.parquet")
    tags = eng.extend_tags_from_dfs(tags, hub, {FAM: df_va})

    stages_r10 = {
        "Stage0_Native": specs["R1_Native"]["terms"],
        "Stage1_Cross_Only": specs["R4_Cross_Lock"]["terms"],
        "Stage2A_Cross_Thermo_LE1500": specs["R7_Thm_A_Lock"]["terms"],
        "Stage2B_Cross_Thermo_FullPIT": specs["R9_Thm_B_Lock"]["terms"],
    }
    r10_out = {}
    print(f"=== {FAM} ({eng.STRAT_NAMES_CN[FAM]}) ROUND 10: SINGLE VAULT UNBOXING (CONTINUOUS CURVE) ===")
    for sname, terms in stages_r10.items():
        ev = harn.full_round10_eval_stage(df_all, df_tr, FAM, hub, tags, terms, THR0, H_DAYS)
        tr_df = ev.pop("trades_df")
        if sname == "Stage2B_Cross_Thermo_FullPIT":
            tr_df.to_csv(OUT_DIR / "trades_best.csv", index=False)
        r10_out[sname] = ev
        gs = ev["grid15_summary"]
        print(
            f"  {sname:<28s} | FULL={ev['FULL_1202']['mult']:.3f}x({ev['FULL_1202']['n']}t) | ex3={ev['FULL_1202']['ex3_mult']:.3f}x | "
            f"IS={ev['IS']['mult']:.3f}x | VALex={ev['VAL_EX924']['mult']:.3f}x | VAULT={ev['VAULT']['mult']:.3f}x({ev['VAULT']['n']}t) | "
            f"50bp={ev['FULL_50bps']['mult']:.3f}x 120bp={ev['FULL_120bps']['mult']:.3f}x | min15_FULL={gs['full_min15']:.2f}x (VAULTmin15={gs['vault_min15']:.2f}x) | "
            f"mono={ev['monotonicity_6bin']['spearman_bin']} trunc={ev['trunc_diff']:.1e}"
        )

    with open(OUT_DIR / "r10_vault_results.json", "w") as f:
        json.dump(r10_out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

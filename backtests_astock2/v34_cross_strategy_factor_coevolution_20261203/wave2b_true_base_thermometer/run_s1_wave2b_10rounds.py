"""S1 (政策) 10-Round Smooth Continuous Evolution with Dual-Neighborhood Plateau Gate.

Strictly separates R1-R9 (IS + VAL checkpoints, zero VAULT access) from R10 (single VAULT unboxing).
Note on sparsity: S1 only takes 5 IS + 4 VAL trades natively, so gentle smooth continuous weights
must strictly prove 15-cell plateau stability without overfitting tiny sample counts, else honest No Go!
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

import wave2b_engine as eng
import wave2b_coev_harness as harn

FAM = "S1"
THR0 = 125.0
H_DAYS = 40
OUT_DIR = eng.WAVE2B_DIR / "track_s1"


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    r1 = []

    # R2-R4: Gentle smooth Cross-Strategy Zero-Fin (Layer A <= 15:00)
    # Note: keep weights gentle in [-0.6, +0.6] so top-1 VAL stocks (2pt spread) aren't accidentally overturned on n=4 dates
    r2_cross = [
        {"col": "d5_inst3_t1", "kind": "pwl", "kx": [0.0, 0.5, 1.2], "ky": [-0.5, 0.1, 0.5], "fill": 0.5, "w": 1.0},
        {"col": "d9_mkt_ew_r10", "kind": "pwl", "kx": [-0.06, 0.0, 0.05], "ky": [0.4, 0.0, -0.4], "fill": 0.0, "w": 1.0},
    ]

    r3_cross_refined = [
        {"col": "d5_inst3_t1", "kind": "pwl", "kx": [0.0, 0.5, 1.2], "ky": [-0.5, 0.1, 0.5], "fill": 0.5, "w": 1.0},
        {"col": "d9_mkt_ew_r10", "kind": "pwl", "kx": [-0.06, 0.0, 0.05], "ky": [0.4, 0.0, -0.4], "fill": 0.0, "w": 1.0},
        {"col": "d4_sw2_r3", "kind": "pwl", "kx": [-0.04, 0.02, 0.08], "ky": [0.3, 0.0, -0.4], "fill": 0.02, "w": 1.0},
    ]

    r4_cross_lock = r3_cross_refined

    # R5-R7: Add astock Thermometer Layer A (<= 15:00)
    r5_thm_a = r4_cross_lock + [
        {"col": "thm_m1x_20cm_1d", "kind": "pwl", "kx": [0.0, 1.0, 3.0], "ky": [0.2, -0.3, -0.6], "fill": 0.0, "w": 1.0},
        {"col": "thm_m2_spring_sw2", "kind": "bin_pos", "fill": 0.0, "w": 0.4},
    ]

    r6_thm_a_opt = r5_thm_a + [
        {"col": "thm_m1_early_no_siphon", "kind": "bin_pos", "fill": 0.0, "w": 0.3},
    ]
    r7_thm_a_lock = r6_thm_a_opt

    # R8-R9: Add Layer B (> 15:00 & <= T+1 09:25)
    r8_thm_b = r7_thm_a_lock + [
        {"col": "t1o_fn_stale_rehash", "kind": "bin_neg", "fill": 0.0, "w": 0.4},
        {"col": "t1o_us_drop_lt3", "kind": "bin_pos", "fill": 0.0, "w": 0.4},
    ]
    r9_thm_b_lock = r8_thm_b

    return {
        "R1_Native": {"terms": r1, "layer": "Base"},
        "R2_Cross_Init": {"terms": r2_cross, "layer": "Cross_LE1500"},
        "R3_Cross_VAL_Chk": {"terms": r3_cross_refined, "layer": "Cross_LE1500"},
        "R4_Cross_Lock": {"terms": r4_cross_lock, "layer": "Cross_LE1500"},
        "R5_Thm_A_Init": {"terms": r5_thm_a, "layer": "Thm_LE1500"},
        "R6_Thm_A_VAL_Chk": {"terms": r6_thm_a_opt, "layer": "Thm_LE1500"},
        "R7_Thm_A_Lock": {"terms": r7_thm_a_lock, "layer": "Thm_LE1500"},
        "R8_Thm_B_Init": {"terms": r8_thm_b, "layer": "Thm_FullPIT"},
        "R9_Thm_B_Lock": {"terms": r9_thm_b_lock, "layer": "Thm_FullPIT"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="r1_r9", choices=["r1_r9", "r10"])
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hub, _, ref_tags = eng.load_ro_hub_and_ref()
    df_iv = pd.read_parquet(eng.CACHE_DIR / "pool_s1_isval.parquet")
    df_iv = eng.recompute_s1_buyable_post_1127(df_iv, hub)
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
                if rec["val_ex_min15"] < 1.1 or rec["is_min15"] < 2.2:
                    blame = harn.decompose_cliff_blame(df_iv, FAM, hub, tags, sp["terms"], THR0)
                    print(f"    [Cliff Debug {rname}] top blame:", blame[:3])

        with open(OUT_DIR / "r1_r9_isval_summary.json", "w") as f:
            json.dump(diag_rows, f, indent=2, ensure_ascii=False)
        return

    df_va = pd.read_parquet(eng.CACHE_DIR / "pool_s1_vault.parquet")
    df_all = eng.recompute_s1_buyable_post_1127(pd.concat([df_iv, df_va], ignore_index=True), hub)
    df_tr = pd.read_parquet(eng.CACHE_DIR / "trunc_s1_20241231.parquet")
    tags = eng.extend_tags_from_dfs(tags, hub, {FAM: df_all})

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

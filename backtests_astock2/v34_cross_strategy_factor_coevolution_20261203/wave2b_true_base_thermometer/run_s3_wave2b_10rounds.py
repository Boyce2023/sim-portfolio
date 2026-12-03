"""S3 (主升浪) 10-Round Smooth Continuous Evolution with Dual-Neighborhood Plateau Gate.

Strictly separates R1-R9 (IS + VAL checkpoints, zero VAULT access) from R10 (single VAULT unboxing).
Tests BOTH native S3 Base (`score`, thr=118) AND Regime-Split/PWL Cross-Strategy + Thermometer adjustments.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

import wave2b_engine as eng
import wave2b_coev_harness as harn

FAM = "S3"
THR0 = 118.0
H_DAYS = 10
OUT_DIR = eng.WAVE2B_DIR / "track_s3"


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    r1 = []

    # R2-R4: Cross-Strategy Zero-Fin (Layer A <= 15:00)
    # Key S3 IS mechanisms:
    #   - Avoid sell-side research crowding (`d5_br_z60_t1`, IC=-0.240) & flash crowding (`d5_flash_sh5_t1`, IC=-0.212)
    #   - Real free mcap avoid ultra-micro (`d1_real_free_mcap`, IC=+0.158) + turnover cap (`d1_real_turn`, IC=-0.099)
    #   - Penalize STAR 688 trap (`d2_is_star_688`, IC=-0.206) smoothly
    #   - Regime split (`loPos` * `d2_hr10_t`, +0.286 in loPos!)
    r2_cross = [
        {"col": "d5_br_z60_t1", "kind": "pwl", "kx": [-0.5, 0.3, 1.2, 2.5], "ky": [0.9, 0.15, -0.9, -1.8], "fill": 0.0, "w": 1.0},
        {"col": "d5_flash_sh5_t1", "kind": "pwl", "kx": [0.02, 0.05, 0.11], "ky": [0.7, 0.0, -1.2], "fill": 0.04, "w": 0.9},
        {"col": "d1_real_free_mcap", "kind": "pwl", "kx": [10.0, 22.0, 55.0, 120.0], "ky": [-0.9, 0.0, 0.75, 1.1], "fill": 25.0, "w": 1.0},
        {"col": "d1_real_turn", "kind": "pwl", "kx": [5.0, 12.0, 24.0, 38.0], "ky": [0.6, 0.0, -0.8, -1.5], "fill": 12.0, "w": 0.9},
        {"col": "d2_is_star_688", "kind": "bin_neg", "fill": 0.0, "w": 0.9},
    ]

    r3_cross_refined = r2_cross + [
        {"kind": "inter_mul", "col": "inter_lopos_hr10", "a": {"col": "d1_pos180", "kind": "pwl", "kx": [0.45, 0.68], "ky": [1.0, 0.0], "fill": 0.75}, "b": {"col": "d2_hr10_t", "kind": "pwl", "kx": [0.05, 0.30, 0.60], "ky": [-0.5, 0.2, 1.0], "fill": 0.25}, "w": 1.1},
        {"col": "d9_hb4_repack_10d", "kind": "pwl", "kx": [0.0, 0.15, 0.35], "ky": [-0.3, 0.15, 0.65], "fill": 0.15, "w": 0.8},
    ]

    r4_cross_lock = [
        {"col": "d5_br_z60_t1", "kind": "pwl", "kx": [-0.5, 0.3, 1.2, 2.5], "ky": [0.95, 0.2, -0.85, -1.7], "fill": 0.0, "w": 1.0},
        {"col": "d5_flash_sh5_t1", "kind": "pwl", "kx": [0.02, 0.05, 0.11], "ky": [0.75, 0.05, -1.1], "fill": 0.04, "w": 0.9},
        {"col": "d1_real_free_mcap", "kind": "pwl", "kx": [10.0, 22.0, 55.0, 120.0], "ky": [-0.85, 0.05, 0.8, 1.15], "fill": 25.0, "w": 1.0},
        {"col": "d1_real_turn", "kind": "pwl", "kx": [5.0, 12.0, 24.0, 38.0], "ky": [0.65, 0.05, -0.75, -1.4], "fill": 12.0, "w": 0.9},
        {"col": "d2_is_star_688", "kind": "bin_neg", "fill": 0.0, "w": 0.85},
        {"kind": "inter_mul", "col": "inter_lopos_hr10", "a": {"col": "d1_pos180", "kind": "pwl", "kx": [0.45, 0.68], "ky": [1.0, 0.0], "fill": 0.75}, "b": {"col": "d2_hr10_t", "kind": "pwl", "kx": [0.05, 0.30, 0.60], "ky": [-0.5, 0.2, 1.0], "fill": 0.25}, "w": 1.1},
    ]

    # R5-R7: Add astock Thermometer Layer A (<= 15:00)
    # Key S3 thermometer mechanisms:
    #   - Dead/hype-without-price narrative HURTS main wave (`thm_m2_sw2_flash_rk5`, `thm_m2_sw2_news_minus_px`, `thm_m2_dead_narrative_sw2`, IC=-0.14..-0.21)
    #   - Genuine active theme relay HELPS (`thm_cs_same_theme_promo2`, IC=+0.102, +415bp)
    #   - Regime split `thm_m1_max_board_1d` (`+0.103` in hiPos vs `-0.289` in loPos!)
    r5_thm_a = r4_cross_lock + [
        {"col": "thm_m2_sw2_flash_rk5", "kind": "pwl", "kx": [0.20, 0.50, 0.85], "ky": [0.75, 0.0, -1.25], "fill": 0.5, "w": 1.0},
        {"col": "thm_m2_sw2_news_minus_px", "kind": "pwl", "kx": [-0.20, 0.08, 0.38], "ky": [0.75, 0.0, -1.15], "fill": 0.0, "w": 1.0},
        {"col": "thm_cs_same_theme_promo2", "kind": "bin_pos", "fill": 0.0, "w": 0.85},
        {"kind": "inter_mul", "col": "inter_hipos_maxbd", "a": {"col": "d1_pos180", "kind": "pwl", "kx": [0.50, 0.72], "ky": [0.0, 1.0], "fill": 0.75}, "b": {"col": "thm_m1_max_board_1d", "kind": "pwl", "kx": [1.0, 3.0, 6.0], "ky": [-0.2, 0.35, 0.85], "fill": 2.0}, "w": 0.8},
        {"kind": "inter_mul", "col": "inter_lopos_lb3_neg", "a": {"col": "d1_pos180", "kind": "pwl", "kx": [0.45, 0.68], "ky": [1.0, 0.0], "fill": 0.75}, "b": {"col": "thm_m1x_lb3_1d", "kind": "pwl", "kx": [0.0, 1.0, 2.0], "ky": [0.2, -0.7, -1.2], "fill": 0.0}, "w": 0.9},
    ]

    r6_thm_a_opt = r4_cross_lock + [
        {"col": "thm_m2_sw2_flash_rk5", "kind": "pwl", "kx": [0.20, 0.50, 0.85], "ky": [0.85, 0.05, -1.2], "fill": 0.5, "w": 1.0},
        {"col": "thm_m2_sw2_news_minus_px", "kind": "pwl", "kx": [-0.20, 0.08, 0.38], "ky": [0.85, 0.05, -1.1], "fill": 0.0, "w": 1.0},
        {"col": "thm_cs_same_theme_promo2", "kind": "bin_pos", "fill": 0.0, "w": 0.9},
        {"kind": "inter_mul", "col": "inter_hipos_novel", "a": {"col": "d1_pos180", "kind": "pwl", "kx": [0.50, 0.72], "ky": [0.0, 1.0], "fill": 0.75}, "b": {"col": "thm_fn_stk_24h_novel", "kind": "pwl", "kx": [0.0, 1.0, 3.0], "ky": [-0.15, 0.35, 0.8], "fill": 0.0}, "w": 0.75},
        {"kind": "inter_mul", "col": "inter_lopos_maxbd_neg", "a": {"col": "d1_pos180", "kind": "pwl", "kx": [0.45, 0.68], "ky": [1.0, 0.0], "fill": 0.75}, "b": {"col": "thm_m1_max_board_1d", "kind": "pwl", "kx": [1.0, 3.0, 6.0], "ky": [0.25, -0.5, -1.1], "fill": 2.0}, "w": 0.9},
    ]

    r7_thm_a_lock = r5_thm_a  # R5 proved superior 15-cell plateau (IS min15=2.42, VALex=1.542 min15=1.09)

    # R8-R9: Add Layer B (> 15:00 & <= T+1 09:25):
    #   - t1o_m2_sw2_flash_rk5 (-0.207 in IS): improves IS min15 (2.42->2.71) & VALex (1.542->1.613, min15=1.09)
    #   - Note: aggressive t1o_m4_mkt_yizi degraded VALex (1.54->0.84) so eliminated; soft t1o_lhb_t0_lhasa tested
    r8_thm_b = r7_thm_a_lock + [
        {"col": "t1o_m2_sw2_flash_rk5", "kind": "pwl", "kx": [0.20, 0.50, 0.85], "ky": [0.6, 0.0, -1.0], "fill": 0.5, "w": 0.8},
    ]
    r9_thm_b_lock = r7_thm_a_lock + [
        {"col": "t1o_m2_sw2_flash_rk5", "kind": "pwl", "kx": [0.20, 0.50, 0.85], "ky": [0.6, 0.0, -1.0], "fill": 0.5, "w": 0.8},
        {"col": "t1o_lhb_t0_lhasa", "kind": "pwl", "kx": [0.08, 0.20, 0.35], "ky": [0.0, -0.5, -1.0], "fill": 0.0, "w": 1.0},
    ]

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
    df_iv = pd.read_parquet(eng.CACHE_DIR / "pool_s3_isval.parquet")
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
                if rec["val_ex_min15"] < 0.85 or rec["is_min15"] < 1.1:
                    blame = harn.decompose_cliff_blame(df_iv, FAM, hub, tags, sp["terms"], THR0)
                    print(f"    [Cliff Debug {rname}] top blame:", blame[:3])

        with open(OUT_DIR / "r1_r9_isval_summary.json", "w") as f:
            json.dump(diag_rows, f, indent=2, ensure_ascii=False)
        return

    df_va = pd.read_parquet(eng.CACHE_DIR / "pool_s3_vault.parquet")
    df_all = pd.concat([df_iv, df_va], ignore_index=True)
    df_tr = pd.read_parquet(eng.CACHE_DIR / "trunc_s3_20241231.parquet")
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
        if sname == "Stage2A_Cross_Thermo_LE1500":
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

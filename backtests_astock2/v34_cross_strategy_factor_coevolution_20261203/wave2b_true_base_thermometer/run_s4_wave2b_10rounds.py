"""S4 (美股映射) 10-Round Smooth Continuous Evolution with Dual-Neighborhood Plateau Gate.

Strictly separates R1-R9 (IS + VAL checkpoints, zero VAULT access) from R10 (single VAULT unboxing).
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

import wave2b_engine as eng
import wave2b_coev_harness as harn

FAM = "S4"
THR0 = 118.0
H_DAYS = 20
OUT_DIR = eng.WAVE2B_DIR / "track_s4"


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    r1 = []

    # R2-R4: Cross-Strategy Zero-Fin (Layer A <= 15:00)
    # Tightly calibrated to filter low-headroom/overextended losers WITHOUT lifting <118 noise!
    r2_cross = [
        {"col": "d2_hr30_t", "kind": "pwl", "kx": [1.45, 1.72, 1.88], "ky": [-1.3, -0.4, 0.4], "fill": 1.7, "w": 1.0},
        {"col": "d4_sw2_r20", "kind": "pwl", "kx": [-0.05, 0.06, 0.18], "ky": [0.3, 0.0, -1.1], "fill": 0.05, "w": 1.0},
        {"col": "d1_pos180", "kind": "pwl", "kx": [0.30, 0.62, 0.85], "ky": [0.2, 0.0, -0.8], "fill": 0.50, "w": 1.0},
    ]
    r3_cross_refined = r2_cross + [
        {"kind": "inter_mul", "col": "inter_20cm_xq", "a": {"col": "d2_is_20cm", "kind": "bin_pos", "fill": 0.0}, "b": {"col": "d8_xq_cs_5d", "kind": "pwl", "kx": [0.20, 0.55, 0.85], "ky": [-0.6, 0.1, 0.5], "fill": 0.5}, "w": 1.0},
    ]
    r4_cross_lock = r3_cross_refined

    # R5-R7: Add astock Thermometer Layer A (<= 15:00):
    #   - thm_cs_same_theme_promo2 (+1065bp): active relay positive
    #   - thm_m2_sw2_news_minus_px (-747bp): hype-without-price dead narrative negative
    r5_thm_a = [
        {"col": "d2_hr30_t", "kind": "pwl", "kx": [1.45, 1.72, 1.88], "ky": [-1.3, -0.4, 0.4], "fill": 1.7, "w": 1.0},
        {"col": "d4_sw2_r20", "kind": "pwl", "kx": [-0.05, 0.06, 0.18], "ky": [0.3, 0.0, -1.1], "fill": 0.05, "w": 1.0},
        {"col": "d1_pos180", "kind": "pwl", "kx": [0.30, 0.62, 0.85], "ky": [0.2, 0.0, -0.8], "fill": 0.50, "w": 1.0},
        {"col": "thm_cs_same_theme_promo2", "kind": "pwl", "kx": [0.0, 1.0], "ky": [-0.2, 1.1], "fill": 0.0, "w": 1.0},
        {"col": "thm_m2_sw2_news_minus_px", "kind": "pwl", "kx": [-0.10, 0.12, 0.35], "ky": [0.2, 0.0, -1.0], "fill": 0.0, "w": 1.0},
    ]
    r6_thm_a_opt = r5_thm_a
    r7_thm_a_lock = r5_thm_a

    # R8-R9: Add Layer B (> 15:00 & <= T+1 09:25):
    #   - t1o_m4_mkt_yizi (-1175bp): extreme one-word market choke (e.g. yizi=23 on 英维克)
    #   - t1o_us_drop_x_low_open (+186bp on >=118): US drop mispricing rebound (e.g. 荣科科技)
    #   - t1o_us_1d_ret (+1305bp): overnight US confirmation
    r8_thm_b = [
        {"col": "d2_hr30_t", "kind": "pwl", "kx": [1.45, 1.72, 1.88], "ky": [-1.3, -0.4, 0.4], "fill": 1.7, "w": 1.0},
        {"col": "d4_sw2_r20", "kind": "pwl", "kx": [-0.05, 0.06, 0.18], "ky": [0.3, 0.0, -1.1], "fill": 0.05, "w": 1.0},
        {"col": "thm_cs_same_theme_promo2", "kind": "pwl", "kx": [0.0, 1.0], "ky": [-0.2, 1.1], "fill": 0.0, "w": 1.0},
        {"col": "thm_m2_sw2_news_minus_px", "kind": "pwl", "kx": [-0.10, 0.12, 0.35], "ky": [0.2, 0.0, -1.0], "fill": 0.0, "w": 1.0},
        {"col": "t1o_m4_mkt_yizi", "kind": "pwl", "kx": [8.0, 16.0, 24.0], "ky": [0.15, -0.5, -1.6], "fill": 8.0, "w": 1.0},
        {"col": "t1o_us_drop_x_low_open", "kind": "bin_pos", "fill": 0.0, "w": 1.2},
        {"col": "t1o_us_1d_ret", "kind": "pwl", "kx": [-0.025, 0.0, 0.03], "ky": [-0.5, 0.1, 0.5], "fill": 0.0, "w": 1.0},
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
    df_iv = pd.read_parquet(eng.CACHE_DIR / "pool_s4_isval.parquet")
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
                if rec["val_ex_min15"] < 1.5 or rec["is_min15"] < 1.5:
                    blame = harn.decompose_cliff_blame(df_iv, FAM, hub, tags, sp["terms"], THR0)
                    print(f"    [Cliff Debug {rname}] top blame:", blame[:3])

        with open(OUT_DIR / "r1_r9_isval_summary.json", "w") as f:
            json.dump(diag_rows, f, indent=2, ensure_ascii=False)
        return

    df_va = pd.read_parquet(eng.CACHE_DIR / "pool_s4_vault.parquet")
    df_all = pd.concat([df_iv, df_va], ignore_index=True)
    df_tr = pd.read_parquet(eng.CACHE_DIR / "trunc_s4_20241231.parquet")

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

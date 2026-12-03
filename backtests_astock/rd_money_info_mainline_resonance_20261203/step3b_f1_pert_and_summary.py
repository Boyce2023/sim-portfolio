#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_f1_pert_and_summary.py
=============================
1. Run F1 (20cm ZT + Inst >= 0.8yi) threshold perturbation (DualT4 >= 35/40/45/50/55,
   with none / best_sub_brk==0 / any_brk==0) across 5Y IS, 5Y OOS, and 2026 Official CSV.
2. Verify all astock2-aligned objective fields in daily_mainline_reflexivity_pit.parquet.
3. Assemble final summary.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import step3_final_mutual_and_fusion as s3  # noqa: E402


def main() -> None:
    ml = s3.MainlineFeatureLookup("2026-12-02")
    cal_sh300, c3_map = s3.load_csi300_map()

    # Verify parquet schema & astock2 shared objective fields
    pq_path = OUT_DIR / "daily_mainline_reflexivity_pit.parquet"
    df_pq = pd.read_parquet(pq_path)
    req_astock2_cols = [
        "trade_date", "other_top1_r1", "other_top1_zt_amt_share",
        "other_top1_yizi_amt_share", "ext_zt_amt_share", "ext_yizi_amt_share", "ext_yizi_cnt",
        "theme_r1", "theme_rel_5d", "theme_rel_10d", "ex_5d_prior", "ex_10d_prior",
    ]
    missing_cols = [c for c in req_astock2_cols if c not in df_pq.columns]
    assert not missing_cols, f"Missing astock2 columns: {missing_cols}"

    # Verify zero truncation drift on newly added astock2 fields too
    p_full_is = df_pq[df_pq["trade_date"] <= "2024-12-31"].sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)
    p_tr = pd.read_parquet(CACHE_DIR / "panel_pit_trunc2024.parquet").sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)
    for c in req_astock2_cols:
        if c == "trade_date":
            assert (p_full_is[c].to_numpy() == p_tr[c].to_numpy()).all()
        else:
            a = p_full_is[c].to_numpy(np.float64)
            b = p_tr[c].to_numpy(np.float64)
            diff = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9)))
            assert float(np.max(diff)) == 0.0, f"Drift on {c}: {np.max(diff)}"

    # Print sample Dec 2 values for astock2 fields
    d02_sub = df_pq[(df_pq["trade_date"] == "2026-12-02") & (df_pq["theme_layer"] == "SUB_THEME")].sort_values("score_track4_reflex", ascending=False).head(3)
    print("[PARQUET SCHEMA CHECK PASS] All astock2 fields verified, zero drift across", len(df_pq), "rows.")
    print("2026-12-02 Top 3 SUB_THEME astock2 fields:")
    print(d02_sub[["theme_name", "score_track4_reflex", "theme_r1", "theme_rel_5d", "theme_rel_10d", "other_top1_r1", "ext_yizi_amt_share", "ext_yizi_cnt"]].to_string(index=False))

    # F1 Threshold & Spiral-Break Perturbation Grid
    f1_5y, f1_meta = s3.build_5y_f1_20cm_zt_inst08(ml)
    cal_full = f1_meta["cal"]
    f1_csv = pd.read_csv(s3.F1_CSV, dtype={"code": str})
    f1_csv["c6"] = f1_csv["code"].str.zfill(6)
    f1_csv["buy_date"] = f1_csv["entry_date"].astype(str).str[:10]
    f1_csv["exit_date"] = f1_csv["exit_date"].fillna("2026-12-02").astype(str).str[:10]
    f1_csv["net_ret_030"] = f1_csv["net030"].fillna(f1_csv["mtm1202"]).astype(float) / 100.0
    f1_csv_ml = ml.attach(f1_csv, code_col="c6", sig_col="signal_date", buy_col="buy_date")

    base_is = s3.eval_f1_daily_1slot(f1_5y, cal_full, c3_map, "inst_net_yi", "2021-03-01", "2024-12-31")["mult"]
    base_oos = s3.eval_f1_daily_1slot(f1_5y, cal_full, c3_map, "inst_net_yi", "2025-01-01", "2026-12-02")["mult"]
    base_26_s1 = s3.eval_1slot_with_csi(f1_csv_ml, "lhb_inst_net_yi", c3_map, cal_sh300, "2026-01-01", "2026-12-02")["mult"]

    pert_rows = []
    for brk_mode in ["none", "best_sub_brk0", "any_brk0"]:
        for thr in [35.0, 40.0, 45.0, 50.0, 55.0]:
            if brk_mode == "none":
                m5 = f1_5y["dual_t4"] >= thr
                m26 = f1_csv_ml["dual_t4"] >= thr
            elif brk_mode == "best_sub_brk0":
                m5 = (f1_5y["dual_t4"] >= thr) & (f1_5y["best_sub_brk"] == 0)
                m26 = (f1_csv_ml["dual_t4"] >= thr) & (f1_csv_ml["best_sub_brk"] == 0)
            else:
                m5 = (f1_5y["dual_t4"] >= thr) & (f1_5y["any_brk"] == 0)
                m26 = (f1_csv_ml["dual_t4"] >= thr) & (f1_csv_ml["any_brk"] == 0)

            r_is = s3.eval_f1_daily_1slot(f1_5y[m5], cal_full, c3_map, "inst_net_yi", "2021-03-01", "2024-12-31")
            r_oos = s3.eval_f1_daily_1slot(f1_5y[m5], cal_full, c3_map, "inst_net_yi", "2025-01-01", "2026-12-02")
            r_26 = s3.eval_1slot_with_csi(f1_csv_ml[m26], "lhb_inst_net_yi", c3_map, cal_sh300, "2026-01-01", "2026-12-02")
            r_1012 = s3.eval_1slot_with_csi(f1_csv_ml[m26 & (f1_csv_ml["signal_date"] >= "2026-10-01")], "lhb_inst_net_yi", c3_map, cal_sh300, "2026-10-01", "2026-12-02")
            pert_rows.append({
                "brk_mode": brk_mode, "thr": thr,
                "is_mult": r_is["mult"], "is_xs": r_is["excess_csi300_pp"],
                "oos_mult": r_oos["mult"], "oos_mdd": r_oos["mdd"], "oos_xs": r_oos["excess_csi300_pp"],
                "y26_n": int(m26.sum()), "y26_s1": r_26["mult"], "y26_mdd": r_26["mdd"], "y26_xs": r_26["excess_csi300_pp"],
                "y26_1012_s1": r_1012["mult"], "y26_1012_n": r_1012["n"],
                "beat_5y_is": r_is["mult"] > base_is, "beat_5y_oos": r_oos["mult"] > base_oos, "beat_26_s1": r_26["mult"] > base_26_s1,
            })

    pdf = pd.DataFrame(pert_rows)
    print("\n=== [F1 DIRECTION 2 PERTURBATION GRID] ===")
    print(pdf.to_string(index=False))
    for bm in ["none", "best_sub_brk0", "any_brk0"]:
        g = pdf[pdf["brk_mode"] == bm]
        print(f"  Summary [{bm:13s}]: 5Y_IS={g['beat_5y_is'].sum()}/5, 5Y_OOS={g['beat_5y_oos'].sum()}/5, Y26_S1={g['beat_26_s1'].sum()}/5")

    # Assemble clean final summary.json combining Step 1 meta, Step 2, Step 3, and F1 perturbation
    s2_res = json.loads((CACHE_DIR / "step2_results.json").read_text())
    s3_res = json.loads((CACHE_DIR / "step3_results.json").read_text())
    meta_full = json.loads((CACHE_DIR / "meta_full.json").read_text())
    meta_tr = json.loads((CACHE_DIR / "meta_trunc2024.json").read_text())

    verdicts_7 = {
        "20cm": {
            "verdict": "REJECT_MUTATE_V231 / PASS_COLLISION_RADAR_DIAGNOSTIC",
            "reason": "Multi-stock 53d raw tie-break (bcn08_+5) lifts IS 1.468x->1.554x and OOS 2.573x->2.675x, flipping 4 days cleanly; however standalone 1-slot IS drops (93.2x->85.2x, pert IS 0/7) and merged U5_Full IS/5Y dips (718,743x->657,097x, p=0.493). Keep as radar/PM diagnostic only.",
        },
        "fangong": {
            "verdict": "REJECT",
            "reason": "k=0.05*(dual_t4-50) lifts Tape17 IS 4.601x->4.629x & OOS 1.235x->1.283x (n=3 OOS waves), but k perturbation IS survival is only 2/8 (25% < 70%) and merged U5_Full OOS is unchanged (23,557x==23,557x).",
        },
        "3to4": {"verdict": "REJECT", "reason": "0/7 mainline gates beat both IS (36.52x) and OOS (22.23x)."},
        "1to2": {"verdict": "REJECT", "reason": "0/7 mainline gates beat both IS (8.04x) and OOS (39.29x); multi-stock dual_t4 tilt hurts IS (1.87x->1.38x)."},
        "2to3": {"verdict": "REJECT", "reason": "0/7 mainline gates cleanly beat both IS and OOS (Drop_AllQ3Noise changes 1 IS trade only, 0 OOS trades); multi-stock dual_t4 tilt hurts IS (3.66x->3.28x)."},
        "high": {"verdict": "REJECT", "reason": "0/7 mainline gates beat both IS (2.26x) and OOS (4.86x)."},
        "4to5": {"verdict": "REJECT", "reason": "0/7 mainline gates beat both IS (1.69x) and OOS (10.76x)."},
        "F1_20cm_ZT_Inst08_Mutual": {
            "verdict": "PASS",
            "reason": "Bidirectional mutual feeding strongly passes both 5Y IS+OOS and 2026 official CSV + threshold perturbation (15/15 5Y_OOS, 14/15 Y26_S1). best_sub_brk==0/any_brk==0 + DualT4>=40..50 lifts 5Y IS 0.60x->0.87x..0.94x (+28..+34pp vs CSI300) and OOS 0.37x->0.58x..1.32x, and 2026 S1 1.477x (MDD 51.3%) -> 2.217x..4.287x (MDD 29.0%..44.4%).",
        },
    }

    final_summary = {
        "meta": {
            "study_dir": str(OUT_DIR),
            "parquet_path": str(pq_path),
            "parquet_rows": int(len(df_pq)),
            "parquet_columns": list(df_pq.columns),
            "astock2_shared_fields_verified": req_astock2_cols,
            "meta_full": meta_full,
            "meta_trunc2024": meta_tr,
            "d12_zero_yfinance": True,
            "pit_zero_lookahead_truncation_drift": 0.0,
        },
        "ablation": s2_res["ablation"],
        "scorecard_perturbation_12": s2_res["perturbation_12"],
        "diary_nov24_dec02": s2_res["diary_nov24_dec02"],
        "dec02_three_stocks": s2_res["dec02_three_stocks"],
        "seven_strategies": s3_res["seven_strategies"],
        "verdicts": verdicts_7,
        "f1_mutual": s3_res["f1_mutual"],
        "f1_perturbation_grid": pert_rows,
        "merged_verification": s3_res["merged_verification"],
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()

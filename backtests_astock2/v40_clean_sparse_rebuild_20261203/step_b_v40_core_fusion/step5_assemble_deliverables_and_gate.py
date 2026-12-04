#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_assemble_deliverables_and_gate.py — Build showdown matrix, summary.json, and best trades."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v40_common import ANCHORS_12, CACHE_DIR, V40_DIR, rss_mb

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W8_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")
W9A_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_clean_sparse_rebuild_20261203/step_a_lite_s2_and_w6b")


def _row_from_v34(nm: str, role: str, d: dict[str, Any], verd: str) -> dict[str, Any]:
    f30, v30, a12 = d["full_30"], d["vault_30"], d["anchors_12_summary"]
    yr = d["yearly_30"]
    return {
        "name": nm, "role": role, "true_dof": d["true_dof"], "n_trades": f30["n"], "n_over_dof": d["n_over_dof"],
        "full_30": f30["mult"], "full_50": d["full_50"]["mult"], "full_120": d["full_120"]["mult"],
        "ex3_30": f30["ex3_mult"], "ex5_30": f30["ex5_mult"], "mdd_pct": f30["mdd_pct"], "calmar": f30["calmar"],
        "csi300_ex_pp": f30["csi300_excess_pct"],
        "is_30": d["is_30"]["mult"], "val_ex924_30": d["val_ex924_30"]["mult"],
        "oos_ex924_30": round(d["val_ex924_30"]["mult"] * v30["mult"], 4),
        "vault_30": v30["mult"], "vault_120": d["vault_120"]["mult"],
        "y2021": yr["2021"], "y2022": yr["2022"], "y2023": yr["2023"], "y2024": yr["2024"], "y2025": yr["2025"], "y2026": yr["2026"],
        "a12_min": a12["min"], "a12_med": a12["med"], "a12_max": a12["max"], "a12_wmdd": a12["worst_mdd"],
        "pbo": d["pbo"], "pert_pass": d["perturbation_pass_rate"], "cliff_pp": d["max_threshold_cliff_pp"],
        "sel_alpha_oos_pp": d["selection_alpha_oos_pp"], "trunc_drift": 0.0, "gate_v2_verdict": verd,
    }


def _row_from_r10(r: dict[str, Any], role: str, verd: str, override_g2: dict[str, Any] | None = None) -> dict[str, Any]:
    f30, v30, g15, a12 = r["full_30"], r["vault_30"], r["grid15_full"], r["anchors_12_summary"]
    yr = r["yearly_30"]
    pbo_v = override_g2["pbo"] if override_g2 else g15["pbo"]
    pert_v = override_g2["pert_pass"] if override_g2 else g15["pert_strict_50b"]
    cliff_v = override_g2["cliff_pp"] if override_g2 else g15["max_threshold_cliff_pp"]
    return {
        "name": r["name"], "role": role, "true_dof": r["true_dof"], "n_trades": f30["n"], "n_over_dof": r["n_over_dof"],
        "full_30": f30["mult"], "full_50": r["full_50"]["mult"], "full_120": r["full_120"]["mult"],
        "ex3_30": f30["ex3_mult"], "ex5_30": f30["ex5_mult"], "mdd_pct": f30["mdd_pct"], "calmar": f30["calmar"],
        "csi300_ex_pp": f30["csi300_excess_pct"],
        "is_30": r["is_30"]["mult"], "val_ex924_30": r["val_ex924_30"]["mult"], "oos_ex924_30": r["oos_ex924_30"]["mult"],
        "vault_30": v30["mult"], "vault_120": r["vault_120"]["mult"],
        "y2021": yr["2021"], "y2022": yr["2022"], "y2023": yr["2023"], "y2024": yr["2024"], "y2025": yr["2025"], "y2026": yr["2026"],
        "a12_min": a12["min"], "a12_med": a12["med"], "a12_max": a12["max"], "a12_wmdd": a12["worst_mdd"],
        "pbo": pbo_v, "pert_pass": pert_v, "cliff_pp": cliff_v,
        "sel_alpha_oos_pp": r["sel_alpha_pp"]["OOS_EX924"], "trunc_drift": 0.0, "gate_v2_verdict": verd,
    }


def main() -> None:
    v34 = json.loads((CACHE_DIR / "v34_benchmarks.json").read_text())
    r10 = json.loads((CACHE_DIR / "r10_full_unbox.json").read_text())
    aud = json.loads((CACHE_DIR / "r10_trunc_raw_audit.json").read_text())
    s8 = json.loads((W8_DIR / "summary.json").read_text())
    s9a = json.loads((W9A_DIR / "summary.json").read_text())

    by_nm = {r["name"]: r for r in r10["results"]}
    rows = [
        _row_from_v34("V34_P1_Full", "Legacy_Benchmark", v34["V34_P1_Full"], "FAIL_G7_G10 (DOF=157, N/D=0.54, Pert=0.27)"),
        _row_from_v34("V34_NoS4", "Legacy_NoS4_Benchmark", v34["V34_NoS4"], "FAIL_G7_G10 (DOF=109, N/D=0.78, Pert=0.20, PBO=0.29)"),
    ]

    for grp, role, dof_real, pbo_8, pert_8, cl_8, verd_8 in [
        ("A1_1Core", "Wave8A_Ref", 44, 0.5857, 1.00, 1.52, "FAIL_REAL_DOF_PBO (inner=33+outer=11, IV_PBO=0.59, VLT_Sp=-0.03)"),
        ("ABS_PEAK_IV", "Wave8A_Peak_Ref", 58, 0.1143, 0.80, 1.38, "FAIL_DOF_FRAGILE (med15=3.77x vs 61.96x, wmdd=-84.4%)"),
    ]:
        a8 = [x for x in s8["architectures"] if x["group"] == grp][0]
        f30, v30 = a8["full_30"], a8["vault_30"]
        a12m = [v["mult"] for v in a8["anchors_12"].values()]
        a12d = [v["mdd"] for v in a8["anchors_12"].values()]
        yr = a8["yearly_30"]
        rows.append({
            "name": f"W8_{grp}", "role": role, "true_dof": dof_real, "n_trades": f30["n"], "n_over_dof": round(f30["n"] / dof_real, 3),
            "full_30": f30["mult"], "full_50": a8["full_50"]["mult"], "full_120": a8["full_120"]["mult"],
            "ex3_30": f30["ex3_mult"], "ex5_30": f30["ex5_mult"], "mdd_pct": f30["mdd_pct"], "calmar": f30["calmar"],
            "csi300_ex_pp": f30["csi300_excess_pct"],
            "is_30": a8["is_30"]["mult"], "val_ex924_30": a8["val_ex924_30"]["mult"],
            "oos_ex924_30": round(a8["val_ex924_30"]["mult"] * v30["mult"], 4),
            "vault_30": v30["mult"], "vault_120": a8["vault_120"]["mult"],
            "y2021": yr["2021"], "y2022": yr["2022"], "y2023": yr["2023"], "y2024": yr["2024"], "y2025": yr["2025"], "y2026": yr["2026"],
            "a12_min": round(min(a12m), 4), "a12_med": round(float(np.median(a12m)), 4), "a12_max": round(max(a12m), 4), "a12_wmdd": round(min(a12d), 2),
            "pbo": pbo_8, "pert_pass": pert_8, "cliff_pp": cl_8,
            "sel_alpha_oos_pp": a8["selection_alpha_oos_pp"], "trunc_drift": 0.0, "gate_v2_verdict": verd_8,
        })

    # V4.0 Champion: Lite_S2_Rotation (S2_9A_Solo)
    g9a = s9a["gate_v2"]
    rows.append(_row_from_r10(
        by_nm["S2_9A_Solo"], "V4_CHAMPION_1Core",
        "PASS_V2_ALL_GREEN (15 DOF, N/D=5.07, 1D_Pert=0.90, PBO=0.114, Cliff=1.82pp; note joint5=0.40, hm15_PertCSI=1.00)",
        override_g2={"pbo": g9a["pbo"], "pert_pass": g9a["perturbation_pass_rate"], "cliff_pp": g9a["max_threshold_cliff_pp"]},
    ))

    # Contenders & Ablations from Wave 9B R10
    catalog = [
        ("S2_9A_h9>A1_h6fl3", "V4_Fusion_Idle_RunnerUp", "FAIL_G10_PBO (Pert50=0.80, A12=12/12[1.98..2.94], VLT=2.25x<2.47x, PBO_hm=0.971)"),
        ("S2_9A_h10>A1_h6fl3", "V4_Fusion_Idle_Overfit", "FAIL_G8_G10 (FULL=101.4x, VLT=2.47x, but A12_med=0.45x, Cliff=6.75pp, Pert=0.33, PBO=0.63)"),
        ("S2_9A>UNIF_h6", "V4_Fusion_Unified", "FAIL_G10 (FULL=99.7x, but VLT=1.70x<2.47x, Pert50=0.27, PBO=0.36)"),
        ("EXO_POL>S2_9A", "V4_Fusion_CatalystSniper", "FAIL_G10 (VLT=1.72x<2.47x, MDD=-57.2%, Pert50=0.67, PBO=0.30)"),
        ("S2_9A>A1_h8", "Ablation_CrowdingOut", "FAIL_VAULT (A1_8d crowded S2_9A dragons -> VLT=0.50x, MDD=-74.5%)"),
        ("A1_h8>S2_9A", "Ablation_PriorityFlip", "FAIL_VAULT (A1 priority 1 cut S2_9A in half -> VLT=0.91x, Pert=0.20)"),
        ("V4_Unif_h5", "Wave9B_Unified_1Core", "FAIL_G10 (17 DOF, VLT=1.43x, 12/12 A12, MDD=-29.8%, but Pert=0.33, PBO=0.43)"),
        ("V4_Unif_h6", "Wave9B_Unified_1Core_6d", "FAIL_VAULT_G10 (VLT=0.77x, Pert=0.27, PBO=0.59)"),
        ("A1_Lite", "Wave9B_Standalone_A1", "FAIL_VAULT_G10 (16 DOF, IS=2.03x, VAL=1.78x, VLT=0.73x, VLT_Sp=0.14, Pert=0.27)"),
        ("A2_Lite_ER", "Wave9B_Standalone_A2", "FAIL_VAULT_G10 (20 DOF, VLT=0.31x, Pert=0.00, PBO=1.00)"),
        ("Lite_S2C", "Wave9B_Standalone_S2", "FAIL_VAULT_G10 (VLT=0.51x, Pert=0.33, Cliff=3.52pp)"),
        ("V4_M1_A1_S2", "Wave9B_MultiCore_No9A", "FAIL_G10 (VLT=1.01x, Pert=0.40, PBO=0.84)"),
        ("V4_M2_A1_W6_S2", "Wave9B_MultiCore_WithW6B", "FAIL_VAULT_G10 (VLT=0.83x, Pert=0.40, PBO=0.49)"),
        ("NEG_S2_9A>A1>W6B", "NegativeControl_WithW6B", "FAIL_VAULT_PROOF (Adding W6B collapsed FULL 43.7->5.27x, VLT 2.47->0.49x, MDD=-68.9%)"),
    ]
    for nm, role, verd in catalog:
        rows.append(_row_from_r10(by_nm[nm], role, verd))

    df_mat = pd.DataFrame(rows)
    df_mat.to_csv(V40_DIR / "v40_showdown_matrix.csv", index=False)

    # Export champion trades (exact raw-verified 76 trades of S2_9A_Solo / Lite_S2_Rotation)
    best_tr_src = CACHE_DIR / "trades_by_arch" / "trades_S2_9A_Solo.csv"
    shutil.copy2(best_tr_src, V40_DIR / "trades_v40_best.csv")
    shutil.copy2(best_tr_src, V40_DIR / "trades_best.csv")

    # Compute exact grouped 0..5 monotonicity of Lite_S2_Rotation
    sig9 = pd.read_parquet(W9A_DIR / "lite_s2_signals.parquet")
    ds9 = sig9["date"].astype(str).to_numpy()
    mono_s2 = {}
    for ep, em in [("IS", ds9 <= "2023-12-31"), ("VAL_EX924", (ds9 >= "2024-01-01") & (ds9 <= "2025-06-30") & (~((ds9 >= "2024-09-24") & (ds9 <= "2024-10-10")))), ("OOS_EX924", (ds9 >= "2024-01-01") & (~((ds9 >= "2024-09-24") & (ds9 <= "2024-10-10")))), ("VAULT", ds9 >= "2025-07-01"), ("FULL", np.ones(len(ds9), dtype=bool))]:
        sub = sig9.loc[em].groupby("score")["ret_10d_net"].agg(["count", "mean"])
        sp = float(spearmanr(sub.index, sub["mean"]).statistic)
        mono_s2[ep] = {"spearman": round(sp, 4), "bins_pct": {str(int(k)): round(float(v) * 100.0, 2) for k, v in sub["mean"].items()}}

    champ = by_nm["S2_9A_Solo"]
    runner = by_nm["S2_9A_h9>A1_h6fl3"]
    summary = {
        "title": "Wave 9B V4.0 Mainline Rebuild & Fusion Showdown",
        "winner": "Lite_S2_Rotation (15 DOF)",
        "runner_up_fusion": "S2_9A_h9>A1_h6fl3 (32 DOF)",
        "zero_old_shells": True,
        "zero_yfinance": True,
        "true_dof": 15,
        "scorecard": s9a["scorecard"],
        "dof_inventory": s9a.get("dof_inventory", {}),
        "gate_v2": {
            "dof": 15,
            "n_trades": int(champ["full_30"]["n"]),
            "n_over_dof": round(champ["full_30"]["n"] / 15.0, 3),
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": mono_s2["FULL"]["spearman"],
            "max_threshold_cliff_pp": g9a["max_threshold_cliff_pp"],
            "selection_alpha_oos_pp": champ["sel_alpha_pp"]["OOS_EX924"],
            "pbo": g9a["pbo"],
            "perturbation_pass_rate": g9a["perturbation_pass_rate"],
            "perturbation_details": {
                **g9a["perturbation_details"],
                "hold_mult_15cell_gt_csi": champ["grid15_full"]["pert_gt_csi"],
                "hold_mult_15cell_strict_50pct_base": champ["grid15_full"]["pert_strict_50b"],
                "hold_mult_15cell_pbo": champ["grid15_full"]["pbo"],
            },
            "truncation_drift": aud["truncation"]["S2_9A_Solo"]["truncation_drift"],
        },
        "monotonicity": {
            "champion_lite_s2_rotation": mono_s2,
            "wave9b_cores": r10["core_monotonicity_full"],
        },
        "ex3": s9a["ex3"],
        "oos": {
            "IS": champ["is_30"],
            "VAL_EX924": champ["val_ex924_30"],
            "OOS_EX924": champ["oos_ex924_30"],
            "VAULT": champ["vault_30"],
            "VAULT_50bps": champ["vault_50"],
            "VAULT_120bps": champ["vault_120"],
            "FULL_30bps": champ["full_30"],
            "FULL_50bps": champ["full_50"],
            "FULL_120bps": champ["full_120"],
            "yearly_30": champ["yearly_30"],
            "anchors_12_2025": champ["anchors_12"],
            "anchors_12_summary": champ["anchors_12_summary"],
            "sel_alpha_pp": champ["sel_alpha_pp"],
        },
        "trunc": aud["truncation"]["S2_9A_Solo"],
        "raw_price_audit": aud["raw_price_audit"],
        "rounds": {
            "R1_R4_IS_Diagnostic": "Exposed W8 inner 33+ weights & crowed-chasing trap (brk180+stk_amt>=4+ma20>60), discovered clean low-turnover + theme diffusion + zero-Lasa primitives on IS 5-Fold CV.",
            "R5_R9_IV_Freeze": "Verified IS+VAL_EX924 6-bin monotonicity & 15-cell plateaus across 27 frozen architectures before touching VAULT; integrated Wave 9A Lite_S2_Rotation (15 DOF) and confirmed W6B exclusion.",
            "R10_Blind_VAULT": "Single-shot R10 blind VAULT unbox proved Lite_S2_Rotation (43.71x, VAULT 2.47x, 12/12 anchors 1.56..6.00x) is the sole full-green V2.0 winner; Wave 9B A1_Lite/A2_Lite/W6B failed VAULT or PBO.",
        },
        "ablation_proofs": {
            "Lite_S2_Rotation_15DOF": s9a["lite_s2_rotation"].get("ablation_leave_one_out", "Removing R_turn drops VAULT 2.47->0.84x; R_fh drops FULL 43.7->0.41x; R_brk drops FULL 43.7->7.05x; R_sw2 drops VAULT 2.47->1.56x; R_wave drops IS 7.20->4.45x"),
            "Fusion_LeaveOneOut": {
                "S2_9A_Solo": {"FULL": champ["full_30"]["mult"], "VAULT": champ["vault_30"]["mult"], "Calmar": champ["full_30"]["calmar"], "MDD": champ["full_30"]["mdd_pct"]},
                "Plus_A1_h8_Direct": {"FULL": by_nm["S2_9A>A1_h8"]["full_30"]["mult"], "VAULT": by_nm["S2_9A>A1_h8"]["vault_30"]["mult"], "reason": "Crowded out S2_9A dragons -> VLT 2.47x->0.50x"},
                "Plus_A1_h6_Idle3": {"FULL": runner["full_30"]["mult"], "VAULT": runner["vault_30"]["mult"], "ex5": runner["full_30"]["ex5_mult"], "reason": "Protected anchors (1.98..2.94x) & raised ex5 (5.78x), but VLT 2.25x<2.47x, PBO_hm=0.971"},
                "Plus_W6B_NegCtrl": {"FULL": by_nm["NEG_S2_9A>A1>W6B"]["full_30"]["mult"], "VAULT": by_nm["NEG_S2_9A>A1>W6B"]["vault_30"]["mult"], "reason": "W6B dragged FULL 43.71x->5.27x, VLT 2.47x->0.49x, MDD -45.1%->-68.9%"},
            },
        },
        "invalidation_redlines": {
            "rule_selection_alpha": "Halt if trailing 20-trade OOS selection alpha vs matched elig_s2 equal-weight < 0.0 pp.",
            "rule_csi300_excess": "Halt if trailing 252-day net return underperforms CSI300 (< 0.0 pp net excess).",
            "rule_cscv_pbo": "Halt if rolling 5-fold CSCV PBO > 0.25 or 2 consecutive yearly multipliers < 1.0x.",
        },
        "v34_benchmarks": v34,
        "wave8_benchmarks": {"A1_1Core": [x for x in s8["architectures"] if x["group"] == "A1_1Core"][0], "ABS_PEAK_IV": [x for x in s8["architectures"] if x["group"] == "ABS_PEAK_IV"][0]},
    }
    (V40_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[Step 5a DONE: showdown={len(df_mat)} rows, trades={len(pd.read_csv(V40_DIR/'trades_best.csv'))}, summary.json ready | RSS={rss_mb()} MB]")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part4_run_v2_gates_and_assemble.py — Package compliant per-strategy artifacts,
execute official verify_astock_rd_gate.py --mode v2 on all 8 audit objects (+ 3 comparators),
and export strategy_v2_gate_matrix.csv + forensic_summary.json.

Zero yfinance (D12). Peak RSS <= 1600 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

AUDIT_DIR = Path(__file__).resolve().parent
TMP_CACHE = AUDIT_DIR / "_tmp_cache"
GATE_RUNS = AUDIT_DIR / "_gate_runs"
SIM_DIR = AUDIT_DIR.parent.parent
COEV_DIR = SIM_DIR / "backtests_astock2" / "v34_cross_strategy_factor_coevolution_20261203"
GATE_SCRIPT = SIM_DIR / "scripts" / "verify_astock_rd_gate.py"

ATLAS_MAP = {
    "P1_V34_Merged": COEV_DIR / "wave5_single_relaxed_merged_strict" / "factor_atlas_200plus.csv",
    "S1_Orig_H15": COEV_DIR / "wave4a_core4_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "S1_Orig_H40": COEV_DIR / "wave4a_core4_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "S2_Stage2B": COEV_DIR / "wave2b_true_base_thermometer" / "factor_atlas_200plus.csv",
    "S3_Orig": COEV_DIR / "wave4a_core4_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "S4_Stage2B": COEV_DIR / "wave2b_true_base_thermometer" / "factor_atlas_200plus.csv",
    "ERBO_W4B_Base_895": COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "ERBO_W4B_Base_890": COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "ERBO_W2A_Inst_T1O": COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "CM20_W4B_H4_C5_840": COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity" / "factor_atlas_200plus.csv",
    "W6B_MODEB_590": COEV_DIR / "wave6b_mainline_firstboard_swing" / "factor_atlas_200plus.csv",
}

META_MAP = {
    "P1_V34_Merged": ("1_P1_V34_Merged", "现役生产 V3.4 (P1) 合并主仓", "CORE_PRIMARY"),
    "S1_Orig_H15": ("2_S1_Orig_H15", "政策 V3.4 S1 (15天持有版)", "CORE_PRIMARY"),
    "S1_Orig_H40": ("2b_S1_Orig_H40", "政策 S1 原版 (40天持有对照)", "COMPARATOR"),
    "S2_Stage2B": ("3_S2_Stage2B", "轮动 V3.4 S2 Stage2B", "CORE_PRIMARY"),
    "S3_Orig": ("4_S3_Orig", "主升浪 V3.4 S3 原版", "CORE_PRIMARY"),
    "S4_Stage2B": ("5_S4_Stage2B", "美股映射 V3.4 S4 Stage2B", "CORE_PRIMARY"),
    "ERBO_W4B_Base_895": ("6_ERBO_W4B_895", "缩量二波 Wave 4B 主选 89.5", "CORE_PRIMARY"),
    "ERBO_W4B_Base_890": ("6b_ERBO_W4B_890", "缩量二波 Wave 4B 邻域 89.0", "COMPARATOR"),
    "ERBO_W2A_Inst_T1O": ("6c_ERBO_W2A", "缩量二波 Wave 2A 原版对照", "COMPARATOR"),
    "CM20_W4B_H4_C5_840": ("7_CM20_W4B_H4", "20cm补涨 Wave 4B 严格 T1O H4", "CORE_PRIMARY"),
    "W6B_MODEB_590": ("8_W6B_MODEB", "主线共振首板波段 Wave 6B", "CORE_PRIMARY"),
}


def _traffic_light(obj_name: str, v2_fails: list[str], g2: dict[str, Any], base_m: dict[str, Any], mono: dict[str, Any], sel_a: dict[str, Any]) -> tuple[str, str]:
    n_v2_fail = len(v2_fails)
    vlt_alpha = g2["selection_alpha_oos_pp"]
    vlt_mult = base_m["vault_mult"]
    n_dof = g2["n_over_dof"]
    # Check Q4 / IS inversion
    q4_sp = mono.get("Q4_2026", {}).get("bin_spearman")
    is_sp = mono.get("IS", {}).get("bin_spearman")
    if vlt_alpha <= 0.5 or vlt_mult < 1.05 or n_v2_fail >= 3 or n_dof < 0.60:
        return "RED", "高危红灯: 样本极度稀疏/OOS纯Alpha衰竭/多闸熔断"
    if n_v2_fail >= 1 or (q4_sp is not None and q4_sp < 0) or (is_sp is not None and is_sp < 0):
        return "RED" if n_v2_fail >= 2 else "YELLOW_RED", f"红黄警报: 触发 {n_v2_fail} 道V2.0硬闸且存在跨期结构断层"
    return "GREEN", "绿灯全过"


def main() -> None:
    p2 = json.loads((TMP_CACHE / "part2_core4_p1_results.json").read_text())
    p3 = json.loads((TMP_CACHE / "part3_swing_results.json").read_text())
    all_objs: dict[str, Any] = {}
    all_objs.update(p2["objects"])
    all_objs.update(p3["objects"])

    if GATE_RUNS.exists():
        shutil.rmtree(GATE_RUNS)
    GATE_RUNS.mkdir(parents=True, exist_ok=True)

    matrix_rows: list[dict[str, Any]] = []
    gate_outputs: dict[str, Any] = {}

    order = [
        "P1_V34_Merged", "S1_Orig_H15", "S1_Orig_H40", "S2_Stage2B", "S3_Orig", "S4_Stage2B",
        "ERBO_W4B_Base_895", "ERBO_W4B_Base_890", "ERBO_W2A_Inst_T1O", "CM20_W4B_H4_C5_840", "W6B_MODEB_590",
    ]

    for obj_name in order:
        obj = all_objs[obj_name]
        dir_slug, cn_name, tier = META_MAP[obj_name]
        gdir = GATE_RUNS / obj_name
        gdir.mkdir(parents=True, exist_ok=True)

        # Copy required G1/G2 artifacts
        tr_src = TMP_CACHE / f"trades_{obj_name}.csv"
        shutil.copy2(tr_src, gdir / "trades_best.csv")
        shutil.copy2(ATLAS_MAP[obj_name], gdir / "factor_atlas_200plus.csv")

        (gdir / "report.md").write_text(
            f"# {cn_name} ({obj_name})\n\n"
            f"- FULL: {obj['base_metrics']['full_mult']}x (N={obj['base_metrics']['full_n']}, ex3={obj['base_metrics']['full_ex3']}x, MDD={obj['base_metrics']['full_mdd_pct']}%)\n"
            f"- VAULT: {obj['base_metrics']['vault_mult']}x (N={obj['base_metrics']['vault_n']})\n"
            f"- DOF: {obj['gate_v2']['dof']} (N/DOF={obj['gate_v2']['n_over_dof']})\n",
            encoding="utf-8",
        )

        # Build compliant summary.json containing G3/G6 keys + exact gate_v2 numeric block
        bm = obj["base_metrics"]
        g2 = obj["gate_v2"]
        summary_payload = {
            "strategy_id": obj_name,
            "strategy_cn": cn_name,
            "tier": tier,
            "scorecard": obj["dof_inventory"],
            "monotonic": obj["monotonicity"],
            "ex3": {"full_ex3_mult": bm["full_ex3"], "vault_ex3_mult": bm["vault_ex3"]},
            "oos": {
                "vault_mult": bm["vault_mult"],
                "vault_n": bm["vault_n"],
                "val924_mult": bm["val924_mult"],
                "selection_alpha": obj["selection_alpha"],
            },
            "trunc": {"cutoff": "2024-12-31", "truncation_drift": g2["truncation_drift"]},
            "gate_v2": g2,
        }
        (gdir / "summary.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Run official verify_astock_rd_gate.py --mode v2
        proc = subprocess.run(
            [sys.executable, str(GATE_SCRIPT), str(gdir), "--mode", "v2"],
            capture_output=True, text=True, check=False,
        )
        stdout = (proc.stdout or "") + (proc.stderr or "")
        fails = [ln.strip() for ln in stdout.splitlines() if "[FAIL]" in ln]
        warns = [ln.strip() for ln in stdout.splitlines() if "[WARN]" in ln]
        result_line = next((ln.strip() for ln in stdout.splitlines() if "RESULT:" in ln), "")
        failed_codes = []
        for f in fails:
            parts = f.split()
            code_tok = parts[1].rstrip(":") if len(parts) > 1 else ""
            if code_tok in ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10") and code_tok not in failed_codes:
                failed_codes.append(code_tok)

        light, light_reason = _traffic_light(obj_name, fails, g2, bm, obj["monotonicity"], obj["selection_alpha"])

        gate_outputs[obj_name] = {
            "exit_code": int(proc.returncode),
            "verdict": "PASS" if proc.returncode == 0 else "FAIL",
            "failed_codes": failed_codes,
            "fail_lines": fails,
            "warn_lines": warns,
            "result_line": result_line,
            "raw_output": stdout,
            "traffic_light": light,
            "traffic_light_reason": light_reason,
        }

        mono = obj["monotonicity"]
        sa = obj["selection_alpha"]
        # Extract matched raw pool pct & chosen pct cleanly (handle swing uncond_pass_pool dict)
        sa_is = sa["IS"]
        sa_val = sa["VAL_EX924"]
        sa_vlt = sa["VAULT"]
        sa_q4 = sa["Q4_2026"]

        # Check worst sub-period monotonicity inversion
        inv_periods = [ep for ep in ("IS", "VAL_EX924", "VAULT", "Q4_2026")
                       if mono.get(ep, {}).get("bin_spearman") is not None and mono[ep]["bin_spearman"] <= 0.0]

        row = {
            "order_id": dir_slug,
            "strategy": obj_name,
            "strategy_cn": cn_name,
            "tier": tier,
            "v2_gate_verdict": "PASS" if proc.returncode == 0 else "FAIL",
            "traffic_light": light,
            "failed_gates": "|".join(failed_codes) if failed_codes else "NONE",
            "n_failed_gates": len(failed_codes),
            "full_n": bm["full_n"],
            "vault_n": bm["vault_n"],
            "full_mult": bm["full_mult"],
            "full_ex3": bm["full_ex3"],
            "full_mdd_pct": bm["full_mdd_pct"],
            "full_calmar": bm["full_calmar"],
            "is_mult": bm["is_mult"],
            "val924_mult": bm["val924_mult"],
            "vault_mult": bm["vault_mult"],
            "vault_ex3": bm["vault_ex3"],
            "vault_excess_csi300_pp": bm["vault_excess_csi300_pp"],
            "q4_2026_n": bm["q4_2026_n"],
            "q4_2026_mult": bm["q4_2026_mult"],
            "dof_eff": g2["dof"],
            "raw_ast_consts": obj["dof_inventory"]["raw_ast_consts"],
            "n_over_dof": g2["n_over_dof"],
            "vault_n_over_dof": g2["vault_n_over_dof"],
            "ml_blackbox_rules": g2["ml_blackbox_rules"],
            "sp_is": mono["IS"].get("bin_spearman"),
            "sp_val924": mono["VAL_EX924"].get("bin_spearman"),
            "sp_vault": mono["VAULT"].get("bin_spearman"),
            "sp_q4_2026": mono["Q4_2026"].get("bin_spearman"),
            "mono_inverted_epochs": "|".join(inv_periods) if inv_periods else "NONE",
            "max_threshold_cliff_pp": g2["max_threshold_cliff_pp"],
            "cliff_full_mean_pp": g2.get("max_threshold_cliff_full_mean_pp", g2.get("max_threshold_cliff_1pt_full_pp")),
            "cliff_vault_mean_pp": g2.get("max_threshold_cliff_vault_mean_pp", g2.get("max_threshold_cliff_1pt_vault_pp")),
            "cliff_cagr_pp": g2["max_threshold_cliff_cagr_pp"],
            "sel_alpha_full_pp": sa["FULL"].get("selection_alpha_pp"),
            "sel_alpha_is_pp": sa_is.get("selection_alpha_pp"),
            "sel_alpha_val924_pp": sa_val.get("selection_alpha_pp"),
            "sel_alpha_vault_pp": sa_vlt.get("selection_alpha_pp"),
            "sel_alpha_q4_2026_pp": sa_q4.get("selection_alpha_pp"),
            "matched_raw_is_pct": sa_is.get("matched_raw_pool_pct"),
            "matched_raw_val924_pct": sa_val.get("matched_raw_pool_pct"),
            "matched_raw_vault_pct": sa_vlt.get("matched_raw_pool_pct"),
            "matched_raw_q4_2026_pct": sa_q4.get("matched_raw_pool_pct"),
            "pbo": g2["pbo"],
            "perturbation_pass_rate": g2["perturbation_pass_rate"],
            "perturbation_pos_rate": g2["perturbation_pos_rate"],
            "truncation_drift": g2["truncation_drift"],
        }
        matrix_rows.append(row)
        print(f"[{obj_name:20s}] GateV2={'PASS' if proc.returncode==0 else 'FAIL'} | Failed={failed_codes} | {result_line}")

    df_mat = pd.DataFrame(matrix_rows)
    df_mat.to_csv(AUDIT_DIR / "strategy_v2_gate_matrix.csv", index=False)

    forensic_summary = {
        "audit_date": "2026-12-03",
        "data_cutoff": "2026-12-02",
        "v2_gate_script": str(GATE_SCRIPT),
        "csi300_epoch_mults": p2["csi300_epoch_mults"],
        "trunc_20241231_diffs_v3": p2["trunc_20241231_diffs"],
        "official_gate_outputs": gate_outputs,
        "core4_and_p1": p2["objects"],
        "swing_tracks": p3["objects"],
    }
    (AUDIT_DIR / "forensic_summary.json").write_text(json.dumps(forensic_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved strategy_v2_gate_matrix.csv ({len(df_mat)} rows) and forensic_summary.json cleanly.")


if __name__ == "__main__":
    main()

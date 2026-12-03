#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_r1_to_r9_common.py — Shared 3-stage lockbox R1-R9 co-evolution runner for Wave 2A."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

W2_DIR = Path(__file__).resolve().parent
COEV_DIR = W2_DIR.parent
if str(COEV_DIR) not in sys.path:
    sys.path.insert(0, str(COEV_DIR))

from _coev_engine import (  # noqa: E402
    compute_metrics, compute_monotonicity, greedy_ortho_prune,
    precompute_exit_outcomes, run_is_structure_slicing, run_single_slot_sim,
)

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"


def ev(df: pd.DataFrame, out_map: dict[str, pd.DataFrame], cal_df: pd.DataFrame, bm: str, ek: str,
       col: str, thr: float, gate: np.ndarray, lo: str, hi: str, cd: int, ex924: bool = False) -> dict[str, Any]:
    sim = run_single_slot_sim(df, out_map[f"{bm}_{ek}"], cal_df, col, thr, "tie_thermo", gate, lo, hi, rt_bps=30, cd_stop=cd, exclude_924=ex924)
    return compute_metrics(sim, lo, hi)


def run_w2_r1_to_r9(
    out_dir: Path,
    prefix: str,
    exits: dict[str, dict[str, Any]],
    base_ek: str,
    sc_fn: Callable[[pd.DataFrame, float, float], pd.DataFrame],
    k_default: float,
    gate_fn: Callable[[pd.DataFrame, float, float], np.ndarray],
    base_amt: float,
    base_fmv: float,
    base_thr: float,
    thr_grid: list[float],
    cd_grid: list[int],
    primary_mode: str,
) -> dict[str, Any]:
    raw_df = pd.read_parquet(out_dir / "_cache" / f"{prefix}_is_val.parquet")
    cal_df = pd.read_parquet(out_dir / "_cache" / "market_cal.parquet")
    atlas = pd.read_csv(out_dir / "factor_atlas_200plus.csv")
    sc_df = sc_fn(raw_df, k_default, k_default)
    df = pd.concat([raw_df, sc_df], axis=1)
    is_df = df[df["sig_date"] <= IS_HI].copy()
    gate = gate_fn(df, base_amt, base_fmv)
    cd0 = cd_grid[-1] if prefix == "w2_erbo" else cd_grid[0]

    out_map: dict[str, pd.DataFrame] = {}
    for ek, cfg in exits.items():
        out_map[f"EOD_{ek}"] = precompute_exit_outcomes(df, "EOD", cfg)
        out_map[f"OPEN_{ek}"] = precompute_exit_outcomes(df, "OPEN", cfg)

    ledger: list[dict[str, Any]] = []
    # R1: IS Baseline + Structure Slicing + Collinearity Prune
    kept, prune_df = greedy_ortho_prune(atlas, is_df, max_corr=0.65, max_keep=60)
    prune_df.to_csv(out_dir / "collinearity_pruned.csv", index=False)
    slice_df = run_is_structure_slicing(is_df, kept[:12], "is_5d_eod_ret")
    slice_df.to_csv(out_dir / "structure_slicing_is.csv", index=False)
    r1 = {k: ev(df, out_map, cal_df, bm, base_ek, col, base_thr, gate, IS_LO, IS_HI, cd0)
          for k, bm, col in [("w1a_eod", "EOD", "sc_w1a_eod"), ("w1a_t1o", "OPEN", "sc_w1a_t1o"), ("w1a_inst_eod", "EOD", "sc_w1a_inst_eod"), ("w1a_inst_t1o", "OPEN", "sc_w1a_inst_t1o")]}
    ledger.append({"round": 1, "stage": "IS_W1A_Baseline_Ortho_Slice", "metrics": r1})
    (out_dir / "round_1_diagnosis.md").write_text(f"# Round 1 IS Baseline & Collinearity\n- Kept {len(kept)} orthogonal factors (<=0.65).\n- W1A IS: {json.dumps(r1)}\n", encoding="utf-8")

    # R2: Pillar 1 (M1/M1X + M3) in IS
    r2 = {"v1_eod": ev(df, out_map, cal_df, "EOD", base_ek, "sc_v1_r2_eod", base_thr, gate, IS_LO, IS_HI, cd0),
          "v1_t1o": ev(df, out_map, cal_df, "OPEN", base_ek, "sc_v1_r2_t1o", base_thr, gate, IS_LO, IS_HI, cd0)}
    ledger.append({"round": 2, "stage": "IS_Pillar1_M1_M3", "metrics": r2})
    (out_dir / "round_2_diagnosis.md").write_text(f"# Round 2 IS Pillar 1 (M1/M1X + M3)\n- Metrics: {json.dumps(r2)}\n", encoding="utf-8")

    # R3: Pillar 2 (M2 + FlashDedup + M4/US) + VAL Checkpoint #1
    r3 = {
        "is_v2_eod": ev(df, out_map, cal_df, "EOD", base_ek, "sc_v2_r3_eod", base_thr, gate, IS_LO, IS_HI, cd0),
        "is_v2_t1o": ev(df, out_map, cal_df, "OPEN", base_ek, "sc_v2_r3_t1o", base_thr, gate, IS_LO, IS_HI, cd0),
        "val_ex924_w1a_eod": ev(df, out_map, cal_df, "EOD", base_ek, "sc_w1a_eod", base_thr, gate, VAL_LO, VAL_HI, cd0, True),
        "val_ex924_w1a_t1o": ev(df, out_map, cal_df, "OPEN", base_ek, "sc_w1a_t1o", base_thr, gate, VAL_LO, VAL_HI, cd0, True),
        "val_ex924_v2_eod": ev(df, out_map, cal_df, "EOD", base_ek, "sc_v2_r3_eod", base_thr, gate, VAL_LO, VAL_HI, cd0, True),
        "val_ex924_v2_t1o": ev(df, out_map, cal_df, "OPEN", base_ek, "sc_v2_r3_t1o", base_thr, gate, VAL_LO, VAL_HI, cd0, True),
    }
    ledger.append({"round": 3, "stage": "IS_Pillar2_VAL_Checkpoint1", "metrics": r3})
    (out_dir / "round_3_diagnosis.md").write_text(f"# Round 3 VAL Checkpoint #1\n- {json.dumps(r3)}\n", encoding="utf-8")

    # R4: Buy-Point Opening Structure Interactions in IS
    r4 = {"is_v3_t1o": ev(df, out_map, cal_df, "OPEN", base_ek, "sc_v3_r4_t1o", base_thr, gate, IS_LO, IS_HI, cd0)}
    ledger.append({"round": 4, "stage": "IS_OpeningGap_Interactions", "metrics": r4})
    (out_dir / "round_4_diagnosis.md").write_text(f"# Round 4 Buy-Point Interactions\n- {json.dumps(r4)}\n", encoding="utf-8")

    # R5: Matched Pos / Neg / Inter Ablation in IS
    abl_rows = []
    for lbl, bm, col, rcol in [
        ("W1A_EOD", "EOD", "sc_w1a_eod", "is_5d_eod_ret"), ("PosOnly_EOD", "EOD", "sc_eod_pos_only", "is_5d_eod_ret"),
        ("NegOnly_EOD", "EOD", "sc_eod_neg_only", "is_5d_eod_ret"), ("Full_EOD", "EOD", "sc_final_eod", "is_5d_eod_ret"),
        ("W1A_T1O", "OPEN", "sc_w1a_t1o", "is_5d_t1o_ret"), ("PosOnly_T1O", "OPEN", "sc_t1o_pos_only", "is_5d_t1o_ret"),
        ("NegOnly_T1O", "OPEN", "sc_t1o_neg_only", "is_5d_t1o_ret"), ("Full_T1O", "OPEN", "sc_final_t1o", "is_5d_t1o_ret"),
    ]:
        m = ev(df, out_map, cal_df, bm, base_ek, col, base_thr, gate, IS_LO, IS_HI, cd0)
        mn = compute_monotonicity(is_df, col, rcol)
        abl_rows.append({"variant": lbl, "is_mult": m["mult"], "is_mdd": m["mdd_pct"], "is_calmar": m["calmar"], "is_wr": m["wr_pct"], "is_n": m["n"], "mono_rho": mn["spearman"], "bin90_ret": mn["bins"][">=90"]["mean_ret_pct"]})
    pd.DataFrame(abl_rows).to_csv(out_dir / "ablation_pos_neg_inter.csv", index=False)
    ledger.append({"round": 5, "stage": "IS_Pos_Neg_Inter_Ablation", "metrics": abl_rows})
    (out_dir / "round_5_diagnosis.md").write_text(f"# Round 5 IS Ablation\n- Saved ablation_pos_neg_inter.csv ({len(abl_rows)} variants).\n", encoding="utf-8")

    # R6: IS Exit Tree Surgery + VAL Checkpoint #2
    ex_is_eod = {ek: ev(df, out_map, cal_df, "EOD", ek, "sc_final_eod", base_thr, gate, IS_LO, IS_HI, cd0) for ek in exits}
    ex_is_t1o = {ek: ev(df, out_map, cal_df, "OPEN", ek, "sc_final_t1o", base_thr, gate, IS_LO, IS_HI, cd0) for ek in exits}
    best_ek_eod = max(exits.keys(), key=lambda ek: (ex_is_eod[ek]["calmar"], ex_is_eod[ek]["mult"]) if ex_is_eod[ek]["n"] >= 30 else (-9.0, 0.0))
    best_ek_t1o = max(exits.keys(), key=lambda ek: (ex_is_t1o[ek]["calmar"], ex_is_t1o[ek]["mult"]) if ex_is_t1o[ek]["n"] >= 30 else (-9.0, 0.0))
    r6 = {"is_eod_exits": ex_is_eod, "is_t1o_exits": ex_is_t1o, "chosen_ek_eod": best_ek_eod, "chosen_ek_t1o": best_ek_t1o,
          "val_ex924_eod": ev(df, out_map, cal_df, "EOD", best_ek_eod, "sc_final_eod", base_thr, gate, VAL_LO, VAL_HI, cd0, True),
          "val_ex924_t1o": ev(df, out_map, cal_df, "OPEN", best_ek_t1o, "sc_final_t1o", base_thr, gate, VAL_LO, VAL_HI, cd0, True)}
    ledger.append({"round": 6, "stage": "IS_Exit_Surgery_VAL_Checkpoint2", "metrics": r6})
    (out_dir / "round_6_diagnosis.md").write_text(f"# Round 6 Exit Surgery & VAL Checkpoint #2\n- chosen_ek_eod={best_ek_eod}, chosen_ek_t1o={best_ek_t1o}\n", encoding="utf-8")

    # R7: Whitelisted InstHold Ablation in IS
    r7 = {
        "is_pure_eod": ev(df, out_map, cal_df, "EOD", best_ek_eod, "sc_final_eod", base_thr, gate, IS_LO, IS_HI, cd0),
        "is_inst_eod": ev(df, out_map, cal_df, "EOD", best_ek_eod, "sc_inst_eod", base_thr, gate, IS_LO, IS_HI, cd0),
        "is_pure_t1o": ev(df, out_map, cal_df, "OPEN", best_ek_t1o, "sc_final_t1o", base_thr, gate, IS_LO, IS_HI, cd0),
        "is_inst_t1o": ev(df, out_map, cal_df, "OPEN", best_ek_t1o, "sc_inst_t1o", base_thr, gate, IS_LO, IS_HI, cd0),
    }
    ledger.append({"round": 7, "stage": "IS_InstHold_Ablation", "metrics": r7})
    (out_dir / "round_7_diagnosis.md").write_text(f"# Round 7 InstHold IS Ablation\n- {json.dumps(r7)}\n", encoding="utf-8")

    # R8: Threshold Scan & Cooldown in IS (plateau choice)
    def _pick_thr(bm: str, ek: str, col: str, cd: int) -> float:
        cand_scores = {}
        for t in thr_grid:
            m = ev(df, out_map, cal_df, bm, ek, col, t, gate, IS_LO, IS_HI, cd)
            cand_scores[t] = (m["calmar"] + 0.05 * m["mult"], m["n"])
        return max([t for t in thr_grid if cand_scores[t][1] >= 40] or thr_grid, key=lambda t: cand_scores[t][0])

    best_cd = max(cd_grid, key=lambda c: ev(df, out_map, cal_df, "OPEN" if primary_mode == "OPEN" else "EOD",
                                           best_ek_t1o if primary_mode == "OPEN" else best_ek_eod,
                                           "sc_final_t1o" if primary_mode == "OPEN" else "sc_final_eod", base_thr, gate, IS_LO, IS_HI, c)["calmar"])
    thr_eod = _pick_thr("EOD", best_ek_eod, "sc_final_eod", best_cd)
    thr_t1o = _pick_thr("OPEN", best_ek_t1o, "sc_final_t1o", best_cd)
    thr_ieod = _pick_thr("EOD", best_ek_eod, "sc_inst_eod", best_cd)
    thr_it1o = _pick_thr("OPEN", best_ek_t1o, "sc_inst_t1o", best_cd)
    r8 = {"cd_opt": best_cd, "thr_eod": thr_eod, "thr_t1o": thr_t1o, "thr_inst_eod": thr_ieod, "thr_inst_t1o": thr_it1o}
    ledger.append({"round": 8, "stage": "IS_Threshold_Cooldown_Plateau", "metrics": r8})
    (out_dir / "round_8_diagnosis.md").write_text(f"# Round 8 IS Threshold & Cooldown\n- {json.dumps(r8)}\n", encoding="utf-8")

    # R9: VAL Checkpoint #3 + +-20% Perturbations + Freeze
    specs = [
        ("eod", "EOD", best_ek_eod, "sc_final_eod", thr_eod, "is_5d_eod_ret"),
        ("t1o", "OPEN", best_ek_t1o, "sc_final_t1o", thr_t1o, "is_5d_t1o_ret"),
        ("inst_eod", "EOD", best_ek_eod, "sc_inst_eod", thr_ieod, "is_5d_eod_ret"),
        ("inst_t1o", "OPEN", best_ek_t1o, "sc_inst_t1o", thr_it1o, "is_5d_t1o_ret"),
    ]
    val3, is_mono = {}, {}
    for nm, bm, ek, col, thr, rcol in specs:
        val3[nm] = {"val_all": ev(df, out_map, cal_df, bm, ek, col, thr, gate, VAL_LO, VAL_HI, best_cd, False),
                    "val_ex924": ev(df, out_map, cal_df, bm, ek, col, thr, gate, VAL_LO, VAL_HI, best_cd, True)}
        is_mono[nm] = compute_monotonicity(is_df, col, rcol)

    p_col = "sc_final_t1o" if primary_mode == "OPEN" else "sc_final_eod"
    p_ek = best_ek_t1o if primary_mode == "OPEN" else best_ek_eod
    p_thr = thr_t1o if primary_mode == "OPEN" else thr_eod
    perturbs = []
    for plbl, d_amt, d_fmv, d_thr, d_k in [
        ("BASE", base_amt, base_fmv, p_thr, k_default),
        ("AMT_-20%", base_amt * 0.8, base_fmv, p_thr, k_default),
        ("AMT_+20%", base_amt * 1.2, base_fmv, p_thr, k_default),
        ("FMV_-20%", base_amt, base_fmv * 0.8 if base_fmv < 1e8 else base_fmv, p_thr, k_default),
        ("THR_-1", base_amt, base_fmv, p_thr - 1.0, k_default),
        ("THR_+1", base_amt, base_fmv, p_thr + 1.0, k_default),
        ("THM_WT_-20%", base_amt, base_fmv, p_thr, k_default * 0.8),
        ("THM_WT_+20%", base_amt, base_fmv, p_thr, k_default * 1.2),
    ]:
        g_p = gate_fn(df, d_amt, d_fmv)
        if d_k != k_default:
            sc_p = sc_fn(raw_df, d_k, d_k)
            df_p = df.copy()
            df_p[p_col] = sc_p[p_col].to_numpy(float)
        else:
            df_p = df
        perturbs.append({
            "label": plbl,
            "is": ev(df_p, out_map, cal_df, primary_mode, p_ek, p_col, d_thr, g_p, IS_LO, IS_HI, best_cd, False),
            "val_ex924": ev(df_p, out_map, cal_df, primary_mode, p_ek, p_col, d_thr, g_p, VAL_LO, VAL_HI, best_cd, True),
        })
    ledger.append({"round": 9, "stage": "VAL_Checkpoint3_Freeze", "metrics": {"val3": val3, "perturbs": perturbs}})
    (out_dir / "round_9_diagnosis.md").write_text(f"# Round 9 Final Freeze\n- Primary={primary_mode}, val3={json.dumps(val3)}\n", encoding="utf-8")

    frozen = {
        "score_only_no_hard_cut": True,
        "primary_mode": primary_mode,
        "k_default": k_default,
        "base_amt": base_amt,
        "base_fmv": base_fmv,
        "eod": {"score_col": "sc_final_eod", "min_score": float(thr_eod), "tie_col": "tie_thermo", "exit_key": best_ek_eod, "exit_cfg": exits[best_ek_eod], "amt_min": base_amt, "fmv_max": base_fmv, "cd_stop": int(best_cd)},
        "t1o": {"score_col": "sc_final_t1o", "min_score": float(thr_t1o), "tie_col": "tie_thermo", "exit_key": best_ek_t1o, "exit_cfg": exits[best_ek_t1o], "amt_min": base_amt, "fmv_max": base_fmv, "cd_stop": int(best_cd)},
        "inst_eod": {"score_col": "sc_inst_eod", "min_score": float(thr_ieod), "tie_col": "tie_thermo", "exit_key": best_ek_eod, "exit_cfg": exits[best_ek_eod], "amt_min": base_amt, "fmv_max": base_fmv, "cd_stop": int(best_cd)},
        "inst_t1o": {"score_col": "sc_inst_t1o", "min_score": float(thr_it1o), "tie_col": "tie_thermo", "exit_key": best_ek_t1o, "exit_cfg": exits[best_ek_t1o], "amt_min": base_amt, "fmv_max": base_fmv, "cd_stop": int(best_cd)},
        "is_monotonicity": is_mono,
        "val3": val3,
        "perturbs_is_val_ex924": perturbs,
    }
    (out_dir / "round_9_frozen_params.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "rounds_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[R1-R9 {out_dir.name}] FROZEN! VAL3={json.dumps({k: v['val_ex924']['mult'] for k, v in val3.items()})}", flush=True)
    return frozen

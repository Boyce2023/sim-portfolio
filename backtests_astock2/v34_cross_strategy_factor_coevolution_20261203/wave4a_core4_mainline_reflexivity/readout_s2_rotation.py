#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""readout_s2_rotation.py — Physically Isolated Readout Head for S2 (Rotation, stacked on Wave 2B S2).

STRICT VAULT SEAL: R1-R9 runs ONLY on IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30).
Tests Table 2 dual-layer scissors (SUB - SW2), anti-siphon (other_top1_r1, ext_yizi),
anti-collapse (trans_q1_q34, spiral_break), institutional beacons (bcn08), Table 1 turnover/LHB,
across Asymmetric-Only (<=0 penalties, guarding thr=91.0 cliff) and Symmetric Layer A / Layer B heads.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4_DIR = Path(__file__).resolve().parent
COEV_DIR = W4_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W4_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402

FAM = "S2"
BASE_COL = "sc_base"
THR0 = 91.0


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    """Stage candidates R1..R9 for S2 stacked on Wave 2B S2."""
    # Layer A (<= 15:00): strictly <= 15:00 Table 2 columns + Table 1 turnover/margin
    r1_la_scissors = [
        {"col": "t2_scis_t4", "kind": "ramp_pos", "lo": 0.0, "hi": 35.0, "w": 0.55, "fill": 0.0},
    ]
    r2_la_antisiphon = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.03, "hi": 0.095, "w": 1.3, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0005, "hi": 0.0020, "w": 1.1, "fill": 0.0003},
    ]
    r3_la_combined = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.03, "hi": 0.095, "w": 1.2, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0005, "hi": 0.0020, "w": 1.0, "fill": 0.0003},
        {"col": "t2_la_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.2, "fill": 0.0},
        {"col": "t2_scis_t4", "kind": "pwl", "kx": [-25.0, 0.0, 15.0, 35.0], "ky": [-0.6, 0.0, 0.5, 1.0], "w": 0.5, "fill": 0.0},
    ]
    # Pure asymmetric <= 0 penalties on Layer A (zero positive score boost on <91 cliff)
    r4_la_asym_pure = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.035, "hi": 0.095, "w": 1.4, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0006, "hi": 0.0020, "w": 1.2, "fill": 0.0003},
        {"col": "t2_la_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.3, "fill": 0.0},
    ]
    # Layer B (<= T 21:30 / T+1 09:25 Full PIT): full trans_q1_q34 + bcn08 + scissors + anti-siphon
    r5_lb_antisiphon = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.03, "hi": 0.095, "w": 1.2, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0005, "hi": 0.0020, "w": 1.0, "fill": 0.0003},
        {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.3, "fill": 0.0},
    ]
    r6_lb_asym_plus_bcn = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.03, "hi": 0.095, "w": 1.2, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0005, "hi": 0.0020, "w": 1.0, "fill": 0.0003},
        {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.2, "fill": 0.0},
        {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.45, "fill": 0.0},
    ]
    r7_lb_scissors_full = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.03, "hi": 0.095, "w": 1.1, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0005, "hi": 0.0020, "w": 0.9, "fill": 0.0003},
        {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.1, "fill": 0.0},
        {"col": "t2_scis_t4", "kind": "pwl", "kx": [-25.0, 0.0, 15.0, 35.0], "ky": [-0.5, 0.0, 0.5, 1.0], "w": 0.5, "fill": 0.0},
        {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.4, "fill": 0.0},
    ]
    # Mild-weight plateau candidate (guarding thr=89..93 neighborhood!)
    r8_la_mild_asym = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.035, "hi": 0.095, "w": 0.9, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0006, "hi": 0.0020, "w": 0.8, "fill": 0.0003},
        {"col": "t2_la_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.9, "fill": 0.0},
    ]
    r9_lb_mild_asym = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.035, "hi": 0.095, "w": 0.9, "fill": 0.03},
        {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0006, "hi": 0.0020, "w": 0.8, "fill": 0.0003},
        {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.9, "fill": 0.0},
    ]
    return {
        "R0_Wave2B_Base": {"terms": [], "thr": 91.0, "pit": "BASE_2B"},
        "R1_LA_Scissors": {"terms": r1_la_scissors, "thr": 91.0, "pit": "A_LE1500"},
        "R2_LA_AntiSiphon": {"terms": r2_la_antisiphon, "thr": 91.0, "pit": "A_LE1500"},
        "R3_LA_Combined": {"terms": r3_la_combined, "thr": 91.0, "pit": "A_LE1500"},
        "R4_LA_AsymPure": {"terms": r4_la_asym_pure, "thr": 91.0, "pit": "A_LE1500"},
        "R5_LB_AntiSiphon": {"terms": r5_lb_antisiphon, "thr": 91.0, "pit": "B_T1730_T1O"},
        "R6_LB_AsymPlusBcn": {"terms": r6_lb_asym_plus_bcn, "thr": 91.0, "pit": "B_T1730_T1O"},
        "R7_LB_ScissorsFull": {"terms": r7_lb_scissors_full, "thr": 91.0, "pit": "B_T1730_T1O"},
        "R8_LA_MildAsym": {"terms": r8_la_mild_asym, "thr": 91.0, "pit": "A_LE1500"},
        "R9_LB_MildAsym": {"terms": r9_lb_mild_asym, "thr": 91.0, "pit": "B_T1730_T1O"},
    }


def apply_readout(df: pd.DataFrame, spec: dict[str, Any] | None = None, w_mult: float = 1.0) -> np.ndarray:
    spec = spec or get_locked_spec()
    s2_terms = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    base = harn.score_from_terms(df, "sc_orig", s2_terms, 1.0)
    tmp = df.copy()
    tmp[BASE_COL] = base
    return harn.score_from_terms(tmp, BASE_COL, spec.get("terms", []), w_mult=w_mult)


def eval_15_strict(df_iv: pd.DataFrame, hub: dict[str, Any], siphon: dict[str, Any], tags: dict[tuple[int, int], bool], spec: dict[str, Any]) -> dict[str, Any]:
    terms = spec.get("terms", [])
    thr0 = float(spec.get("thr", THR0))
    w_grid = (0.8, 1.0, 1.2) if terms else (1.0,)
    need = [c for c in ["date", "ticker", "sc_orig", "tie_orig", "j", "buyable_next", "gap_pct", "name", "sw2"] if c in df_iv.columns]
    grid = []
    for wm in w_grid:
        tmp = df_iv[need].copy()
        tmp["sc_eval"] = apply_readout(df_iv, spec, w_mult=wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = float(thr0 + off)
            q = {"S2": w2be.build_fam_queue(tmp, "S2", hub, "sc_eval", th, end_cutoff="2025-06-30")}
            sim = run_strict_sim(hub, siphon, q, tags, None, ("S2",), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S2": th}, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
            mi = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
            mv = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)
            grid.append({"wm": wm, "thr": th, "is": mi["mult"], "is_ex3": mi["ex3_mult"], "is_n": mi["n"], "is_mdd": mi["mdd_pct"], "val": mv["mult"], "val_ex3": mv["ex3_mult"], "val_n": mv["n"], "val_mdd": mv["mdd_pct"], "comb": round(mi["mult"] * mv["mult"], 4)})
    c0 = [g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and abs(g["thr"] - thr0) < 1e-6][0]
    return {
        "center": c0,
        "is_min15": round(min(g["is"] for g in grid), 4),
        "is_med15": round(float(np.median([g["is"] for g in grid])), 4),
        "val_min15": round(min(g["val"] for g in grid), 4),
        "val_med15": round(float(np.median([g["val"] for g in grid])), 4),
        "comb_min15": round(min(g["comb"] for g in grid), 4),
        "comb_med15": round(float(np.median([g["comb"] for g in grid])), 4),
        "grid": grid,
    }


def get_locked_spec(layer: str = "B") -> dict[str, Any]:
    """S2 Wave 2B already saturates money/info alpha at thr=91.0; Table 2 terms either
    leave IS/VAL unchanged or trip the thr=92.0 VAL cliff (min15: 1.359 -> 0.756).
    Honestly retain S2 Wave 2B untouched (NO_GO_RETAIN_S2_2B).
    """
    cands = build_stage_candidates()
    sp = dict(cands["R0_Wave2B_Base"])
    sp["name"] = "R0_Wave2B_Base_RETAINED"
    sp["decision"] = "NO_GO_RETAIN_S2_2B"
    return sp


def main() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    df_s2 = pd.read_parquet(cache_dir / "w4a_iv_s2.parquet")
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    tags = eng.load_mapped_tags(hub, {"S2": df_s2})

    cands = build_stage_candidates()
    out = {}
    print("=== S2 ROTATION READOUT (R0..R9, STACKED ON WAVE 2B S2, STRICT IS+VAL) ===")
    for cname, sp in cands.items():
        ev = eval_15_strict(df_s2, hub, siphon, tags, sp)
        sc = apply_readout(df_s2, sp, w_mult=1.0)
        mono = harn.compute_6bin_monotonicity(df_s2, "S2", sc, hub, 10)
        c0 = ev["center"]
        out[cname] = {**{k: v for k, v in ev.items() if k != "grid"}, "mono_sp": mono["spearman_bin"], "b6_b1_bp": mono["top_minus_bot_bp"], "pit": sp["pit"]}
        print(f"  {cname:20s} [{sp['pit']:11s}] | IS={c0['is']:.3f}x({c0['is_n']}t,mdd={c0['is_mdd']:.1f}%) VAL={c0['val']:.3f}x({c0['val_n']}t,mdd={c0['val_mdd']:.1f}%) | min15=({ev['is_min15']:.3f},{ev['val_min15']:.3f}) | sp={mono['spearman_bin']:.2f}")

    with open(cache_dir / "r1_r9_s2_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[S2 Done] Peak RSS={eng.rss_mb()} MB in {time.time()-t0:.1f}s")
    assert eng.rss_mb() < 1800.0


if __name__ == "__main__":
    main()

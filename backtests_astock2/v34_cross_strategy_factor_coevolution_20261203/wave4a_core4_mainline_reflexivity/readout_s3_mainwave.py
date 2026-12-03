#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""readout_s3_mainwave.py — Physically Isolated Readout Head for S3 (Main Wave).

STRICT VAULT SEAL: R1-R9 runs ONLY on IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30).
Tests BOTH bases in parallel tracks:
  Track Orig: stacked on S3 Orig (`score`, thr=118.0)
  Track 2A  : stacked on S3 Wave 2A (`score + R7_Thm_A_Lock`, thr=118.0)
Crucially tests EVERY candidate BOTH standalone AND merged with S2 (and M3_clean S1+S2+S3+S4)
to verify whether new S3 cures the 'S3 2A chokes S2' regression in IS+VAL!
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
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402

FAM = "S3"
THR0 = 118.0


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    # Layer A (<= 15:00): strictly <=15:00 Table 2 + Table 1 margin
    on_orig_la_core = [
        {"col": "t2_la_q1q2_nobrk", "kind": "bin_pos", "w": 2.2, "fill": 0.0},
        {"col": "t2_la_any_q3_pure", "kind": "bin_neg", "w": 2.5, "fill": 0.0},
        {"col": "t1_rzye_yi", "kind": "ramp_pos", "lo": 3.0, "hi": 20.0, "w": 1.6, "fill": 5.0},
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.02, "hi": 0.14, "w": 1.6, "fill": 0.0},
    ]
    on_orig_lb_full = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 2.2, "fill": 0.0},
        {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 1.5, "fill": 0.0},
        {"col": "t2_la_any_q3_pure", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
        {"col": "t1_rzye_yi", "kind": "ramp_pos", "lo": 3.0, "hi": 20.0, "w": 1.4, "fill": 5.0},
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.02, "hi": 0.14, "w": 1.4, "fill": 0.0},
    ]
    on_orig_lb_no_t1 = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 2.4, "fill": 0.0},
        {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 1.6, "fill": 0.0},
        {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.02, "hi": 0.14, "w": 1.5, "fill": 0.0},
    ]
    # Strict quality filter on Orig (never boost junk, penalize Q3/Q4/SpiralBreak/high-ex10/high-IR)
    on_orig_lb_asym_gate = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 1.8, "fill": 0.0},
        {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 1.2, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
        {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
        {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.5, "hi": 2.5, "w": 1.2, "fill": 0.0},
        {"col": "t1_rzye_yi", "kind": "ramp_pos", "lo": 4.0, "hi": 22.0, "w": 1.4, "fill": 5.0},
    ]
    # Stacked on Wave 2A: purge weak/crowded/siphoned S3 2A trades so S2 isn't choked
    on_2a_la_anti_choke = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.04, "hi": 0.10, "w": 2.0, "fill": 0.03},
        {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.4, "hi": 2.2, "w": 1.6, "fill": 0.0},
        {"col": "t2_la_any_q3_pure", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
    ]
    on_2a_lb_resonance = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 2.0, "fill": 0.0},
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.04, "hi": 0.10, "w": 1.8, "fill": 0.03},
        {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.4, "hi": 2.2, "w": 1.5, "fill": 0.0},
        {"col": "t2_bsub_lhb_net", "kind": "ramp_pos", "lo": 0.0, "hi": 1.0, "w": 1.2, "fill": 0.0},
        {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
    ]
    on_2a_lb_strict_filter = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 1.2, "fill": 0.0},
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.03, "hi": 0.09, "w": 2.6, "fill": 0.03},
        {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.3, "hi": 2.0, "w": 2.0, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.6, "fill": 0.0},
        {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.6, "fill": 0.0},
    ]
    on_2a_lb_antichoke_pure = [
        {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.04, "hi": 0.10, "w": 2.0, "fill": 0.03},
        {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.4, "hi": 2.2, "w": 1.6, "fill": 0.0},
        {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
    ]
    return {
        "Orig_R0_Base": {"base": "orig", "terms": [], "thr": 118.0, "pit": "ORIG"},
        "Orig_R1_LA_Core": {"base": "orig", "terms": on_orig_la_core, "thr": 118.0, "pit": "A_LE1500"},
        "Orig_R2_LB_Full": {"base": "orig", "terms": on_orig_lb_full, "thr": 118.0, "pit": "B_T1730_T1O"},
        "Orig_R3_LB_NoT1": {"base": "orig", "terms": on_orig_lb_no_t1, "thr": 118.0, "pit": "B_T1730_T1O"},
        "Orig_R4_LB_AsymGate": {"base": "orig", "terms": on_orig_lb_asym_gate, "thr": 118.0, "pit": "B_T1730_T1O"},
        "W2A_R0_Base": {"base": "2a", "terms": [], "thr": 118.0, "pit": "BASE_2A"},
        "W2A_R5_LA_AntiChoke": {"base": "2a", "terms": on_2a_la_anti_choke, "thr": 118.0, "pit": "A_LE1500"},
        "W2A_R6_LB_Resonance": {"base": "2a", "terms": on_2a_lb_resonance, "thr": 118.0, "pit": "B_T1730_T1O"},
        "W2A_R7_LB_StrictFilter": {"base": "2a", "terms": on_2a_lb_strict_filter, "thr": 118.0, "pit": "B_T1730_T1O"},
        "W2A_R8_LB_AntiChokePure": {"base": "2a", "terms": on_2a_lb_antichoke_pure, "thr": 118.0, "pit": "B_T1730_T1O"},
    }


def apply_readout(df: pd.DataFrame, spec: dict[str, Any] | None = None, w_mult: float = 1.0) -> np.ndarray:
    spec = spec or get_locked_spec()
    if spec.get("base", "orig") == "2a":
        s3_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
        base = harn.score_from_terms(df, "score", s3_t, 1.0)
    else:
        base = pd.to_numeric(df["score"], errors="coerce").to_numpy(np.float64)
    tmp = df.copy()
    tmp["_s3_base"] = base
    return harn.score_from_terms(tmp, "_s3_base", spec.get("terms", []), w_mult=w_mult)


def eval_15_strict(df_iv: pd.DataFrame, hub: dict[str, Any], siphon: dict[str, Any], tags: dict[tuple[int, int], bool], spec: dict[str, Any]) -> dict[str, Any]:
    terms = spec.get("terms", [])
    thr0 = float(spec.get("thr", THR0))
    w_grid = (0.8, 1.0, 1.2) if terms else (1.0,)
    need = [c for c in ["date", "ticker", "score", "j", "buyable_next", "gap_pct", "name", "sw2"] if c in df_iv.columns]
    grid = []
    for wm in w_grid:
        tmp = df_iv[need].copy()
        tmp["sc_eval"] = apply_readout(df_iv, spec, w_mult=wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = float(thr0 + off)
            q = {"S3": w2be.build_fam_queue(tmp, "S3", hub, "sc_eval", th, end_cutoff="2025-06-30")}
            sim = run_strict_sim(hub, siphon, q, tags, None, ("S3",), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S3": th}, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
            mi = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
            mv = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)
            grid.append({"wm": wm, "thr": th, "is": mi["mult"], "is_n": mi["n"], "is_mdd": mi["mdd_pct"], "val": mv["mult"], "val_n": mv["n"], "val_mdd": mv["mdd_pct"], "comb": round(mi["mult"] * mv["mult"], 4)})
    c0 = [g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and abs(g["thr"] - thr0) < 1e-6][0]
    return {
        "center": c0,
        "is_min15": round(min(g["is"] for g in grid), 4),
        "val_min15": round(min(g["val"] for g in grid), 4),
        "comb_min15": round(min(g["comb"] for g in grid), 4),
    }


def get_locked_spec(layer: str = "B") -> dict[str, Any]:
    cands = build_stage_candidates()
    lu = layer.upper()
    if lu == "A":
        sp = dict(cands["W2A_R5_LA_AntiChoke"]); sp["name"] = "W2A_R5_LA_AntiChoke"; return sp
    if lu == "ORIG":
        sp = dict(cands["Orig_R4_LB_AsymGate"]); sp["name"] = "Orig_R4_LB_AsymGate"; return sp
    sp = dict(cands["W2A_R8_LB_AntiChokePure"]); sp["name"] = "W2A_R8_LB_AntiChokePure"; return sp


def main() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    dfs = {f: pd.read_parquet(cache_dir / f"w4a_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)
    q_s1 = w2be.build_fam_queue(dfs["S1"], "S1", hub, "sc_C_sector_leader", 125.0, end_cutoff="2025-06-30")
    q_s2 = w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", 91.0, end_cutoff="2025-06-30")
    q_s4 = w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", 118.0, end_cutoff="2025-06-30")

    cands = build_stage_candidates()
    out = {}
    print("=== S3 MAIN WAVE READOUT (ORIG vs WAVE 2A, STANDALONE + MERGED COLLISION CHECK) ===")
    for cname, sp in cands.items():
        ev = eval_15_strict(dfs["S3"], hub, siphon, tags, sp)
        sc = apply_readout(dfs["S3"], sp, w_mult=1.0)
        mono = harn.compute_6bin_monotonicity(dfs["S3"], "S3", sc, hub, 10)
        c0 = ev["center"]

        tmp3 = dfs["S3"].copy()
        tmp3["sc_eval"] = sc
        q_s3 = w2be.build_fam_queue(tmp3, "S3", hub, "sc_eval", float(sp["thr"]), end_cutoff="2025-06-30")
        sim_23 = run_strict_sim(hub, siphon, {"S2": q_s2, "S3": q_s3}, tags, None, ("S2", "S3"), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S2": 91.0, "S3": float(sp["thr"])}, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
        m23_is = w3e.slice_7metrics(sim_23, "2021-01-04", "2023-12-31")
        m23_vx = w3e.slice_7metrics(sim_23, "2024-01-01", "2025-06-30", exclude_924=True)

        sim_m3 = run_strict_sim(hub, siphon, {"S1": q_s1, "S2": q_s2, "S3": q_s3, "S4": q_s4}, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S1": 125.0, "S2": 91.0, "S3": float(sp["thr"]), "S4": 118.0}, {"mode": "FIXED"}, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        m3_is = w3e.slice_7metrics(sim_m3, "2021-01-04", "2023-12-31")
        m3_vx = w3e.slice_7metrics(sim_m3, "2024-01-01", "2025-06-30", exclude_924=True)
        m3_iv = w3e.slice_7metrics(sim_m3, "2021-01-04", "2025-06-30", exclude_924=False)
        tr = sim_m3["trades"]
        s2_c, s3_c = int((tr["strat"] == "S2").sum()), int((tr["strat"] == "S3").sum())

        out[cname] = {
            **{k: v for k, v in ev.items() if k != "grid"},
            "mono_sp": mono["spearman_bin"],
            "s23_is": m23_is["mult"], "s23_vx": m23_vx["mult"],
            "m3_is": m3_is["mult"], "m3_vx": m3_vx["mult"], "m3_iv_all": m3_iv["mult"],
            "m3_s2_n": s2_c, "m3_s3_n": s3_c, "pit": sp["pit"],
        }
        print(f"  {cname:22s} [{sp['pit']:11s}] | SA: IS={c0['is']:.3f}x VAL={c0['val']:.3f}x min15=({ev['is_min15']:.2f},{ev['val_min15']:.2f}) sp={mono['spearman_bin']:.2f} | S2+3: IS={m23_is['mult']:.2f} VAL={m23_vx['mult']:.2f} | M3: IS={m3_is['mult']:.2f} VAL={m3_vx['mult']:.2f} IV={m3_iv['mult']:.2f} (S2={s2_c},S3={s3_c})")

    with open(cache_dir / "r1_r9_s3_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[S3 Done] Peak RSS={eng.rss_mb()} MB in {time.time()-t0:.1f}s")
    assert eng.rss_mb() < 1800.0


if __name__ == "__main__":
    main()

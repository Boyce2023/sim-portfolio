#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""readout_s4_usmap.py — Physically Isolated Readout Head for S4 (US Mapping).

STRICT VAULT SEAL: R1-R9 runs ONLY on IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30).
Tests Table 2 stacked on BOTH S4 Orig and S4 Wave 2B (`t2_bsub_ex10_prior`, `t2_sw2_us_ret1`,
`t2_bsub_us_dec`, `t2_q1q2_nobrk`, `t2_bsub_trans_q2_q1`, `t2_bsub_t4`, `t2_any_brk`).
Strictly obeys Buwen's directive: if Table 2 adds no genuine cliff-free marginal edge over S4 2B,
honestly report NO_GO and retain S4 2B untouched!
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
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402

FAM = "S4"
THR0 = 118.0


def build_stage_candidates() -> dict[str, dict[str, Any]]:
    la_on_orig = [
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.01, "hi": 0.08, "w": 2.0, "fill": 0.0},
        {"col": "t2_sw2_us_ret1", "kind": "ramp_pos", "lo": -0.01, "hi": 0.03, "w": 1.2, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
    ]
    lb_on_orig = la_on_orig + [
        {"col": "t2_bsub_trans_q2_q1", "kind": "bin_pos", "w": 1.0, "fill": 0.0},
        {"col": "t2_bsub_t4", "kind": "ramp_pos", "lo": 30.0, "hi": 70.0, "w": 0.8, "fill": 50.0},
    ]
    la_on_2b = [
        {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.01, "hi": 0.08, "w": 1.5, "fill": 0.0},
        {"col": "t2_sw2_us_ret1", "kind": "ramp_pos", "lo": -0.01, "hi": 0.03, "w": 1.0, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 1.5, "fill": 0.0},
    ]
    lb_on_2b = la_on_2b + [
        {"col": "t2_bsub_trans_q2_q1", "kind": "bin_pos", "w": 0.8, "fill": 0.0},
        {"col": "t2_bsub_t4", "kind": "ramp_pos", "lo": 35.0, "hi": 75.0, "w": 0.6, "fill": 50.0},
    ]
    lb_q1q2_gate_2b = [
        {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 1.5, "fill": 0.0},
        {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
    ]
    return {
        "Orig_R0_Base": {"base": "orig", "terms": [], "thr": 118.0, "pit": "ORIG"},
        "Orig_R1_LA": {"base": "orig", "terms": la_on_orig, "thr": 118.0, "pit": "A_LE1500"},
        "Orig_R2_LB": {"base": "orig", "terms": lb_on_orig, "thr": 118.0, "pit": "B_T1730_T1O"},
        "W2B_R0_Base": {"base": "2b", "terms": [], "thr": 118.0, "pit": "BASE_2B"},
        "W2B_R3_LA": {"base": "2b", "terms": la_on_2b, "thr": 118.0, "pit": "A_LE1500"},
        "W2B_R4_LB": {"base": "2b", "terms": lb_on_2b, "thr": 118.0, "pit": "B_T1730_T1O"},
        "W2B_R5_Q1Q2Gate": {"base": "2b", "terms": lb_q1q2_gate_2b, "thr": 118.0, "pit": "B_T1730_T1O"},
    }


def apply_readout(df: pd.DataFrame, spec: dict[str, Any] | None = None, w_mult: float = 1.0) -> np.ndarray:
    spec = spec or get_locked_spec()
    if spec.get("base", "2b") == "2b":
        s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
        base = harn.score_from_terms(df, "orig_sc", s4_t, 1.0)
    else:
        base = pd.to_numeric(df["orig_sc"], errors="coerce").to_numpy(np.float64)
    tmp = df.copy()
    tmp["_s4_base"] = base
    return harn.score_from_terms(tmp, "_s4_base", spec.get("terms", []), w_mult=w_mult)


def eval_15_strict(df_iv: pd.DataFrame, hub: dict[str, Any], siphon: dict[str, Any], tags: dict[tuple[int, int], bool], spec: dict[str, Any]) -> dict[str, Any]:
    terms = spec.get("terms", [])
    thr0 = float(spec.get("thr", THR0))
    w_grid = (0.8, 1.0, 1.2) if terms else (1.0,)
    need = [c for c in ["date", "ticker", "orig_sc", "orig_pass_gate", "j", "buyable_next", "gap_pct", "name", "sw2"] if c in df_iv.columns]
    grid = []
    for wm in w_grid:
        tmp = df_iv[need].copy()
        tmp["sc_eval"] = apply_readout(df_iv, spec, w_mult=wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = float(thr0 + off)
            q = {"S4": w2be.build_fam_queue(tmp, "S4", hub, "sc_eval", th, end_cutoff="2025-06-30")}
            sim = run_strict_sim(hub, siphon, q, tags, None, ("S4",), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S4": th}, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
            mi = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
            mv = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)
            grid.append({"wm": wm, "thr": th, "is": mi["mult"], "is_n": mi["n"], "val": mv["mult"], "val_n": mv["n"], "comb": round(mi["mult"] * mv["mult"], 4)})
    c0 = [g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and abs(g["thr"] - thr0) < 1e-6][0]
    return {
        "center": c0,
        "is_min15": round(min(g["is"] for g in grid), 4),
        "val_min15": round(min(g["val"] for g in grid), 4),
        "comb_min15": round(min(g["comb"] for g in grid), 4),
    }


def get_locked_spec() -> dict[str, Any]:
    """By default locks S4 Wave 2B base if Table 2 adds negligible/sparse gain; updated after main() check."""
    cands = build_stage_candidates()
    sp = dict(cands["W2B_R0_Base"])
    sp["name"] = "W2B_R0_Base_RETAINED"
    sp["decision"] = "NO_GO_RETAIN_S4_2B"
    return sp


def main() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    dfs = {f: pd.read_parquet(cache_dir / f"w4a_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    q_s1 = w2be.build_fam_queue(dfs["S1"], "S1", hub, "sc_C_sector_leader", 125.0, end_cutoff="2025-06-30")
    q_s2 = w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", 91.0, end_cutoff="2025-06-30")
    q_s3 = w2be.build_fam_queue(dfs["S3"], "S3", hub, "score", 118.0, end_cutoff="2025-06-30")

    cands = build_stage_candidates()
    out = {}
    print("=== S4 US MAPPING READOUT (ORIG vs WAVE 2B, STRICT SPARSE-SAMPLE AUDIT) ===")
    for cname, sp in cands.items():
        ev = eval_15_strict(dfs["S4"], hub, siphon, tags, sp)
        sc = apply_readout(dfs["S4"], sp, w_mult=1.0)
        mono = harn.compute_6bin_monotonicity(dfs["S4"], "S4", sc, hub, 20)
        c0 = ev["center"]

        tmp4 = dfs["S4"].copy()
        tmp4["sc_eval"] = sc
        q_s4 = w2be.build_fam_queue(tmp4, "S4", hub, "sc_eval", float(sp["thr"]), end_cutoff="2025-06-30")
        sim_m3 = run_strict_sim(hub, siphon, {"S1": q_s1, "S2": q_s2, "S3": q_s3, "S4": q_s4}, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2025-06-30", 30.0, "fusion", {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": float(sp["thr"])}, {"mode": "FIXED"}, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
        m3_is = w3e.slice_7metrics(sim_m3, "2021-01-04", "2023-12-31")
        m3_vx = w3e.slice_7metrics(sim_m3, "2024-01-01", "2025-06-30", exclude_924=True)
        m3_iv = w3e.slice_7metrics(sim_m3, "2021-01-04", "2025-06-30", exclude_924=False)
        s4_c = int((sim_m3["trades"]["strat"] == "S4").sum())

        out[cname] = {**{k: v for k, v in ev.items() if k != "grid"}, "mono_sp": mono["spearman_bin"], "m3_is": m3_is["mult"], "m3_vx": m3_vx["mult"], "m3_iv_all": m3_iv["mult"], "m3_s4_n": s4_c, "pit": sp["pit"]}
        print(f"  {cname:18s} [{sp['pit']:11s}] | SA: IS={c0['is']:.3f}x({c0['is_n']}t) VAL={c0['val']:.3f}x({c0['val_n']}t) min15=({ev['is_min15']:.2f},{ev['val_min15']:.2f}) sp={mono['spearman_bin']:.2f} | M3: IS={m3_is['mult']:.2f} VAL={m3_vx['mult']:.2f} IV={m3_iv['mult']:.2f} (S4={s4_c}t)")

    with open(cache_dir / "r1_r9_s4_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[S4 Done] Peak RSS={eng.rss_mb()} MB in {time.time()-t0:.1f}s")
    assert eng.rss_mb() < 1800.0


if __name__ == "__main__":
    main()

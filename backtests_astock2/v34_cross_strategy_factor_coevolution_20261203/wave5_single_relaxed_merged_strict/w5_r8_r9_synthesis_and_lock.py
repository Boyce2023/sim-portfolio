#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_r8_r9_synthesis_and_lock.py — R8..R9 Strict IS+VAL Synthesis, 15-Cell all4 Audit & Candidate Lock.

ZERO VAULT PEEK (<= 2025-06-30 strictly). Zero yfinance. Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import gzip
import json
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
if str(W5_DIR) not in sys.path:
    sys.path.insert(0, str(W5_DIR))

import w5_sim_engine as sim_e  # noqa: E402
import w5_r5_to_r8_merge_and_exits as r58  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402

CACHE_DIR = W5_DIR / "_cache"
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def get_wave5_term_specs() -> dict[str, dict[str, Any]]:
    """All locked atomic/combined readout specs calibrated strictly on IS+VAL."""
    return {
        "S1_DM_Sp2Reg": {
            "fam": "S1", "base": "orig", "mode": "demine",
            "terms": [
                {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_reg5d", "kind": "ramp_neg", "lo": 1.0, "hi": 4.0, "w": 1.5, "fill": 0.0},
                {"col": "t2_sw2_sp2", "kind": "ramp_inv_neg", "lo": -0.40, "hi": -0.10, "w": 1.2, "fill": 0.0},
            ],
        },
        "S2_Lhasa20": {"fam": "S2", "base": "lhasa20", "mode": "none", "terms": []},
        "S2_L20_DM_Soft": {
            "fam": "S2", "base": "lhasa20", "mode": "demine",
            "terms": [
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.055, "hi": 0.105, "w": 0.45, "fill": 0.03},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.45, "fill": 0.0},
                {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0012, "hi": 0.0030, "w": 0.35, "fill": 0.0003},
            ],
        },
        "S2_ZM_Micro": {
            "fam": "S2", "base": "2b", "mode": "zeromean", "cap": 0.45,
            "terms": [
                {"col": "t2_scis_t4", "kind": "pwl", "kx": [-25.0, 0.0, 20.0], "ky": [-0.25, 0.0, 0.25], "fill": 0.0, "w": 1.0},
                {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.25, "fill": 0.0},
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.055, "hi": 0.105, "w": 0.30, "fill": 0.03},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.30, "fill": 0.0},
            ],
        },
        "S3_DM_PureSafe4": {
            "fam": "S3", "base": "orig", "mode": "demine",
            "terms": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
        },
        "S3_DM_ZeroCliff": {
            "fam": "S3", "base": "orig", "mode": "demine",
            "terms": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 1.5, "hi": 3.0, "w": 2.2, "fill": 0.0},
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.062, "hi": 0.105, "w": 1.8, "fill": 0.03},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
        },
        "S3_DM_ZeroCliff_Brk": {
            "fam": "S3", "base": "orig", "mode": "demine",
            "terms": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_brk", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 1.5, "hi": 3.0, "w": 2.2, "fill": 0.0},
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.062, "hi": 0.105, "w": 1.8, "fill": 0.03},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
        },
        "S3_DM_SmoothLo": {
            "fam": "S3", "base": "orig", "mode": "demine",
            "terms": [
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 1.8, "hi": 3.2, "w": 2.0, "fill": 0.0},
                {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.068, "hi": 0.11, "w": 1.8, "fill": 0.03},
                {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.0, "fill": 10.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.8, "fill": 0.05},
            ],
        },
        "S3_ZM_Gentle": {
            "fam": "S3", "base": "orig", "mode": "zeromean", "cap": 1.6,
            "terms": [
                {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 0.8, "fill": 0.0},
                {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.8, "fill": 0.0},
                {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
                {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.6, "fill": 0.0},
                {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 1.5, "hi": 3.0, "w": 1.8, "fill": 0.0},
                {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.0, "w": 1.5, "fill": 0.05},
            ],
        },
        "S4_DM_Poison": {
            "fam": "S4", "base": "2b", "mode": "demine",
            "terms": [
                {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
                {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
                {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.03, "hi": 0.10, "w": 2.0, "fill": 0.0},
                {"col": "t2_sw2_us_ret1", "kind": "ramp_inv_neg", "lo": -0.025, "hi": -0.005, "w": 1.5, "fill": 0.0},
                {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 28.0, "w": 1.8, "fill": 0.0},
            ],
        },
    }


def score_from_w5_spec(df: pd.DataFrame, spec_key: str | None, specs: dict[str, dict[str, Any]], fam: str, w_mult: float = 1.0, mu_override: float | None = None) -> tuple[np.ndarray, float]:
    base_map = {
        "S1": {"orig": "sc_orig"},
        "S2": {"2b": "sc_2b", "lhasa20": "sc_w3b_lhasa20"},
        "S3": {"orig": "sc_orig", "2a": "sc_2a", "w3b": "sc_w3b_sec"},
        "S4": {"2b": "sc_2b"},
    }
    if spec_key is None or spec_key not in specs:
        bcol = base_map[fam][list(base_map[fam].keys())[0]]
        return sim_e.gcol(df, bcol, np.nan), 0.0
    sp = specs[spec_key]
    bcol = base_map[fam][sp["base"]]
    if sp["mode"] == "none" or not sp["terms"]:
        return sim_e.gcol(df, bcol, np.nan), 0.0
    if sp["mode"] == "demine":
        return sim_e.apply_pure_demine(df, bcol, sp["terms"], w_mult=w_mult), 0.0
    thr_ref = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}[fam]
    mu = float(mu_override) if mu_override is not None else sim_e.compute_frozen_is_mean(df, bcol, thr_ref, sp["terms"], fam)
    return sim_e.apply_zero_mean_centered(df, bcol, sp["terms"], mu_is=mu, w_mult=w_mult, cap=float(sp.get("cap", 1.5))), mu


def eval_isval_15cell_all4(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    dfs: dict[str, pd.DataFrame],
    specs: dict[str, dict[str, Any]],
    mu_map: dict[str, float],
    spec_keys: dict[str, str | None],
    holds: dict[str, int],
    exit_cfg: dict[str, Any],
    slim_ctx: dict[str, Any] | None = None,
    base_thrs: dict[str, float] | None = None,
    swing_sigs: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    active_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    idle_fill_fams: tuple[str, ...] = (),
    swing_min_flat_days: int = 0,
    s4_bull_hold: int | None = None,
) -> dict[str, Any]:
    th0 = base_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
    hcfg: dict[str, Any] = {"mode": "FIXED", "holds": holds}
    if s4_bull_hold is not None:
        hcfg["s4_bull_hold"] = s4_bull_hold
    has_w = any((spec_keys.get(f) is not None and specs[spec_keys[f]]["mode"] != "none") for f in ("S1", "S2", "S3", "S4"))
    wms = (0.8, 1.0, 1.2) if has_w else (1.0,)
    grid = []
    for wm in wms:
        tmp_dfs = {}
        for f in ("S1", "S2", "S3", "S4"):
            tdf = dfs[f][["date", "ticker", "name", "sw2", "buyable_next", "gap_pct"] + [c for c in ("pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate") if c in dfs[f].columns]].copy()
            sk = spec_keys.get(f)
            sc_v, _ = score_from_w5_spec(dfs[f], sk, specs, f, w_mult=wm, mu_override=(mu_map.get(sk) if sk else None))
            tdf["sc_eval"] = sc_v
            tmp_dfs[f] = tdf
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = {k: v + off for k, v in th0.items()}
            qq = {f: sim_e.build_fam_queue_w5(tmp_dfs[f], f, hub, "sc_eval", th[f], end_cutoff=VAL_HI) for f in ("S1", "S2", "S3", "S4")}
            r = sim_e.run_w5_sim(
                hub, siphon, qq, tags, swing_sigs, active_fams,
                IS_LO, VAL_HI, 30.0, "fusion", th, hcfg, exit_cfg, slim_ctx,
                idle_fill_fams=idle_fill_fams, swing_min_flat_days=swing_min_flat_days,
            )
            mi = w3e.slice_7metrics(r, IS_LO, IS_HI)
            mv = w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True)
            mc = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
            grid.append({
                "wm": wm, "off": off, "is": mi["mult"], "val": mv["mult"], "comb": mc["mult"],
                "mdd_iv": mc["mdd_pct"], "n_iv": mc["n"],
                "res": r if (abs(wm - 1.0) < 1e-6 and off == 0.0) else None,
            })
    c0 = [g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and g["off"] == 0.0][0]
    r0 = c0["res"]
    return {
        "is": c0["is"], "val": c0["val"], "comb": c0["comb"],
        "mdd_iv": c0["mdd_iv"], "n_iv": c0["n_iv"],
        "counts": r0["trades"]["strat"].value_counts().to_dict() if not r0["trades"].empty else {},
        "is_min15": round(min(g["is"] for g in grid), 4),
        "val_min15": round(min(g["val"] for g in grid), 4),
        "comb_min15": round(min(g["comb"] for g in grid), 4),
        "comb_med15": round(float(np.median([g["comb"] for g in grid])), 4),
        "worst_mdd15": round(min(g["mdd_iv"] for g in grid), 2),
        "res0": r0,
    }


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w5_slim_t2_iv.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w5_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    df_eb = pd.read_parquet(CACHE_DIR / "w5_iv_erbo.parquet")
    df_cm = pd.read_parquet(CACHE_DIR / "w5_iv_cm20.parquet")
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = sim_e.gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    is_20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(np.float64)
    lhasa10 = r19.pwl(sim_e.gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_w3b_lhasa20"] = dfs["S2"]["sc_2b"] + np.where(is_20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_2a_t, 1.0)
    _, dfs["S3"]["sc_w3b_sec"] = r19.score_s3_w3b(dfs["S3"], s3_2a_t, 1.0)
    dfs["S4"]["sc_orig_raw"] = sim_e.gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    specs = get_wave5_term_specs()
    mu_map: dict[str, float] = {}
    for sk, sp in specs.items():
        _, mu_v = score_from_w5_spec(dfs[sp["fam"]], sk, specs, sp["fam"], w_mult=1.0)
        mu_map[sk] = round(mu_v, 6)
    print("[IS-Frozen Zero-Mean Offsets]", {k: v for k, v in mu_map.items() if abs(v) > 1e-6})

    # 1. Fixed Q1|Q2 Swing Drought Gates on ERBO & CM20
    print("\n=== R6B: FIXED Q1|Q2 DROUGHT GATES FOR ERBO & CM20 (IS+VAL) ===")
    g_eb_base = df_eb["_gate"].to_numpy(bool)
    g_cm_base = df_cm["_gate"].to_numpy(bool)
    eb_q12 = (sim_e.gcol(df_eb, "mr_any_q1") > 0.5) | (sim_e.gcol(df_eb, "mr_any_q2") > 0.5)
    eb_nobrk = sim_e.gcol(df_eb, "mr_any_brk") < 0.5
    eb_ma20 = sim_e.gcol(df_eb, "sfc_dist_ma20", -1.0) > 0.0
    cm_q12 = (sim_e.gcol(df_cm, "mr_any_q1") > 0.5) | (sim_e.gcol(df_cm, "mr_any_q2") > 0.5)
    cm_nobrk = sim_e.gcol(df_cm, "mr_any_brk") < 0.5
    cm_bcn = sim_e.gcol(df_cm, "mr_max_b08_2d") >= 1.0

    g_eb_q12nb = g_eb_base & eb_q12 & eb_nobrk
    g_eb_elite = g_eb_q12nb & eb_ma20
    g_cm_q12nb = g_cm_base & cm_q12 & cm_nobrk
    g_cm_bcn_q12 = g_cm_q12nb & cm_bcn

    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}
    base_sk = {"S1": None, "S2": None, "S3": None, "S4": None}
    for nm, fam_s, col_s, thr_s, g_s, h_s, f_s in [
        ("EB895_Q12NB_H4_F5", "ERBO", "sc_w4b_erbo_base", 89.5, g_eb_q12nb, 4, 5),
        ("EB910_Q12NB_H4_F5", "ERBO", "sc_w4b_erbo_base", 91.0, g_eb_q12nb, 4, 5),
        ("EB910_Q12MA20_H3_F5", "ERBO", "sc_w4b_erbo_base", 91.0, g_eb_elite, 3, 5),
        ("EB915_Q12NB_H3_F8", "ERBO", "sc_w4b_erbo_base", 91.5, g_eb_q12nb, 3, 8),
        ("EB915_MA20_H3_F8", "ERBO", "sc_w4b_erbo_base", 91.5, g_eb_base & eb_ma20 & eb_nobrk, 3, 8),
        ("CM855_Q12NB_H2_F5", "CM20", "sc_w4b_cm20_h4_c5", 85.5, g_cm_q12nb, 2, 5),
        ("CM875_Q12NB_H2_F8", "CM20", "sc_w4b_cm20_h4_c5", 87.5, g_cm_q12nb, 2, 8),
        ("CM845_BcnQ12_H2_F5", "CM20", "sc_w4b_cm20_h4_c5", 84.5, g_cm_bcn_q12, 2, 5),
    ]:
        df_sw = df_eb if fam_s == "ERBO" else df_cm
        sq = {fam_s: eng.build_causal_swing_queue(df_sw, hub, fam_s, col_s, thr_s - 2.0, "tie_thermo", g_s, "OPEN", VAL_HI)}
        th_sw = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
        th_sw[fam_s] = thr_s
        ev = eval_isval_15cell_all4(hub, siphon, tags, dfs, specs, mu_map, base_sk, {**holds0, fam_s: h_s}, {"mode": "FIXED"}, base_thrs=th_sw, swing_sigs=sq, active_fams=("S1", "S2", "S3", "S4", fam_s), idle_fill_fams=(fam_s,), swing_min_flat_days=f_s)
        print(f"  {nm:24s} | IS={ev['is']:5.2f} VAL={ev['val']:5.2f} Comb={ev['comb']:6.2f} | all4(ISm={ev['is_min15']:.2f} Vm={ev['val_min15']:.2f} Cm={ev['comb_min15']:5.2f} Cmd={ev['comb_med15']:5.2f}) | {fam_s}={ev['counts'].get(fam_s,0)}")

    # 2. Dissect W5_HARV_BRK vs W5_DEAD_Q34_BRK & check R8-R9 Combined Candidates (15-cell!)
    print("\n=== R7B/R8: EXIT DECOMPOSITION & SYNTHESIS CANDIDATES (15-CELL ALL4 IN IS+VAL) ===")
    p1 = eval_isval_15cell_all4(hub, siphon, tags, dfs, specs, mu_map, base_sk, holds0, {"mode": "FIXED"})
    p1_tr = p1["res0"]["trades"]

    # Add sub-modes to test HARV_BRK alone vs DEAD alone cleanly via W3B+T2
    # Wait: test existing W3B C1/C2 + our T2_HARV_BRK + S4_Bull15
    candidates = [
        ("P1_Base", base_sk, 15, None, {"mode": "FIXED"}, None),
        ("C1_S3PureSafe4", {"S1": None, "S2": None, "S3": "S3_DM_PureSafe4", "S4": None}, 15, None, {"mode": "FIXED"}, None),
        ("C2_S3PureSafe4_S4DM", {"S1": None, "S2": None, "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C3_S3ZC_S4DM", {"S1": None, "S2": None, "S3": "S3_DM_ZeroCliff", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C4_S3Smooth_S4DM", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C5_S3ZCBrk_S4DM", {"S1": None, "S2": None, "S3": "S3_DM_ZeroCliff_Brk", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C6_S3Smooth_S2L20_S4DM", {"S1": None, "S2": "S2_Lhasa20", "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C7_All4_Smooth_L20DM", {"S1": "S1_DM_Sp2Reg", "S2": "S2_L20_DM_Soft", "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C8_S3ZMGentle_S4DM", {"S1": None, "S2": None, "S3": "S3_ZM_Gentle", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C9_S2ZMMicro_S3Sm_S4DM", {"S1": None, "S2": "S2_ZM_Micro", "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, None),
        ("C10_C4_S1H16", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 16, None, {"mode": "FIXED"}, None),
        ("C11_C4_S4Bull15", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, 15, {"mode": "FIXED"}, None),
        ("C12_P1_HarvSip36", base_sk, 15, None, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, None),
        ("C13_C4_HarvSip36", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, None),
        ("C14_C3_HarvSip36", {"S1": None, "S2": None, "S3": "S3_DM_ZeroCliff", "S4": "S4_DM_Poison"}, 15, None, {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, None),
        ("C15_C4_T2HarvBrk", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "W5_T2_HARV_BRK"}, None),
        ("C16_C4_Fat25Clx", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "SELF_ONLY", "tail_on": False, "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, None),
        ("C17_C4_EB915_MA20_H3_F8", {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}, 15, None, {"mode": "FIXED"}, ("ERBO", "sc_w4b_erbo_base", 91.5, g_eb_base & eb_ma20 & eb_nobrk, 3, 8)),
    ]

    summary_r9 = {"mu_map": mu_map, "candidates": {}}
    for nm, sk, h1, s4b, ec, sw_cfg in candidates:
        h_u = {**holds0, "S1": h1}
        if sw_cfg is None:
            sq_u, af_u, idl_u, fl_u = None, ("S1", "S2", "S3", "S4"), (), 0
            th_u = None
        else:
            f_sw, c_sw, t_sw, g_sw, h_sw, fl_u = sw_cfg
            sq_u = {f_sw: eng.build_causal_swing_queue(df_eb if f_sw == "ERBO" else df_cm, hub, f_sw, c_sw, t_sw - 2.0, "tie_thermo", g_sw, "OPEN", VAL_HI)}
            af_u, idl_u = ("S1", "S2", "S3", "S4", f_sw), (f_sw,)
            h_u[f_sw] = h_sw
            th_u = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
            th_u[f_sw] = t_sw

        ev = eval_isval_15cell_all4(hub, siphon, tags, dfs, specs, mu_map, sk, h_u, ec, slim_ctx=slim_ctx, base_thrs=th_u, swing_sigs=sq_u, active_fams=af_u, idle_fill_fams=idl_u, swing_min_flat_days=fl_u, s4_bull_hold=s4b)
        row = {k: v for k, v in ev.items() if k != "res0"}
        summary_r9["candidates"][nm] = row
        print(f"  {nm:24s} | IS={ev['is']:5.2f} VAL={ev['val']:5.2f} Comb={ev['comb']:6.2f} | 15c(ISm={ev['is_min15']:.2f} Vm={ev['val_min15']:.2f} Cm={ev['comb_min15']:5.2f} Cmd={ev['comb_med15']:5.2f}) | mdd={ev['mdd_iv']}% wr_mdd={ev['worst_mdd15']}%")

    (CACHE_DIR / "r8_r9_locked_candidates.json").write_text(json.dumps(summary_r9, indent=2), encoding="utf-8")
    print(f"\n[R8..R9 Locked Done] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0


if __name__ == "__main__":
    main()

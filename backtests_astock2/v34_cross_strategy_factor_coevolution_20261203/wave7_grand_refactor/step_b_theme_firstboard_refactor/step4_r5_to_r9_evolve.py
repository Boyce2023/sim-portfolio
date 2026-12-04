#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r5_to_r9_evolve.py — Formal R5-R9 Evolution, Exit Tree, 15-Cell Grid, LOO & Parameter Freeze (IS + VAL_EX924 ONLY, VAULT SEALED)."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _w7b_common import CACHE_DIR, FULL_START, IS_HI, IS_LO, VAL_HI, VAL_LO, W7B_DIR, gcol, load_parquet_smart, rss_mb
from _w7b_metrics import compute_6bin_monotonicity, compute_metrics_slice
from _w7b_scorecard import compute_w7b_pillars
from _w7b_sim import precompute_swing_outcomes, run_single_slot_w7b
from _w7b_merge_helper import build_p1_v3_queues, build_w7b_swing_queue, load_p1_base, run_w7b_merged_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_V3_TH = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
META_COLS = [
    "sig_ti", "sig_date", "t1_date", "t2_date", "t1_op_ret", "t2_op_ret", "code6", "ticker", "name",
    "mkt", "is_20cm", "best_sub_id", "kpl_best_plate", "pol_super_amp", "pol_macro_amp", "amt_yi",
    "t1_buyable_open", "t1_eod_ok", "t2_buyable_open", "ix_rel_lag_10d",
]


def _eval_track1(df_iv: pd.DataFrame, fwd_iv: pd.DataFrame, cal_df: pd.DataFrame, sc_col: str, tie_col: str,
                 out: pd.DataFrame, thr: float, gate: np.ndarray | None = None) -> dict[str, Any]:
    g = np.ones(len(df_iv), dtype=bool) if gate is None else gate
    r_cont = run_single_slot_w7b(df_iv, fwd_iv, out, cal_df, sc_col, thr, tie_col, g, IS_LO, VAL_HI, 30.0)
    r_val_rst = run_single_slot_w7b(df_iv, fwd_iv, out, cal_df, sc_col, thr, tie_col, g, VAL_LO, VAL_HI, 30.0, exclude_924=True)
    r_50 = run_single_slot_w7b(df_iv, fwd_iv, out, cal_df, sc_col, thr, tie_col, g, IS_LO, VAL_HI, 50.0)
    r_120 = run_single_slot_w7b(df_iv, fwd_iv, out, cal_df, sc_col, thr, tie_col, g, IS_LO, VAL_HI, 120.0)
    mi = compute_metrics_slice(r_cont, IS_LO, IS_HI)
    mv = compute_metrics_slice(r_cont, VAL_LO, VAL_HI, exclude_924=True)
    mvr = compute_metrics_slice(r_val_rst, VAL_LO, VAL_HI, exclude_924=True)
    return {
        "is": mi, "val_ex924": mv, "val_ex924_reset": mvr,
        "is_val_prod": round(mi["mult"] * mv["mult"], 4),
        "is_val_rst_prod": round(mi["mult"] * mvr["mult"], 4),
        "is_val_ex3_prod": round(mi["ex3_mult"] * mv["ex3_mult"], 4),
        "m50_ex924": compute_metrics_slice(r_50, IS_LO, VAL_HI, exclude_924=True)["mult"],
        "m120_ex924": compute_metrics_slice(r_120, IS_LO, VAL_HI, exclude_924=True)["mult"],
    }


def main() -> None:
    pool_iv = load_parquet_smart(CACHE_DIR / "pool_isval.parquet")
    fwd_iv = load_parquet_smart(CACHE_DIR / "fwd_isval.parquet")
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    m_is = pool_iv["sig_date"].astype(str).to_numpy() <= IS_HI
    m_val = (pool_iv["sig_date"].astype(str).to_numpy() >= VAL_LO) & (pool_iv["sig_date"].astype(str).to_numpy() <= VAL_HI)
    gate_all = np.ones(len(pool_iv), dtype=bool)
    gate_10 = pool_iv["is_20cm"].to_numpy(int) == 0
    gate_20 = pool_iv["is_20cm"].to_numpy(int) == 1

    # R5: Mode A vs Mode B x Policy Super-Amplifier Ablation (NoPol vs PolScore vs PolScore+PolHold)
    print("=== [R5] MODE A vs MODE B x POLICY SUPER-AMPLIFIER ABLATION ===", flush=True)
    sc_b_on = compute_w7b_pillars(pool_iv, "MODE_B", use_policy=True, weights={"w_lhb": 0.0})
    sc_b_np = compute_w7b_pillars(pool_iv, "MODE_B", use_policy=False, weights={"w_lhb": 0.0})
    sc_b_lhb = compute_w7b_pillars(pool_iv, "MODE_B", use_policy=True, weights={"w_lhb": 0.6})
    sc_a_on = compute_w7b_pillars(pool_iv, "MODE_A", use_policy=True, weights={"w_lhb": 0.0})
    sc_a_np = compute_w7b_pillars(pool_iv, "MODE_A", use_policy=False, weights={"w_lhb": 0.0})
    sc_a_lhb = compute_w7b_pillars(pool_iv, "MODE_A", use_policy=True, weights={"w_lhb": 0.6})

    pool_iv["scB_on"], pool_iv["tieB"] = sc_b_on["sc_w7b"], sc_b_on["tie_w7b"]
    pool_iv["scB_np"] = sc_b_np["sc_w7b"]
    pool_iv["scB_lhb"], pool_iv["tieB_lhb"] = sc_b_lhb["sc_w7b"], sc_b_lhb["tie_w7b"]
    pool_iv["scA_on"], pool_iv["tieA"] = sc_a_on["sc_w7b"], sc_a_on["tie_w7b"]
    pool_iv["scA_np"] = sc_a_np["sc_w7b"]
    pool_iv["scA_lhb"], pool_iv["tieA_lhb"] = sc_a_lhb["sc_w7b"], sc_a_lhb["tie_w7b"]

    r5_rows = []
    for lbl, bm, scol, tcol, ecfg, thr in [
        ("A_NoPol_FIX1", "MODE_A", "scA_np", "tieA", {"mode": "FIXED", "h": 1, "ext_zt": True}, 62.0),
        ("A_PolSc_FIX1", "MODE_A", "scA_on", "tieA", {"mode": "FIXED", "h": 1, "ext_zt": True}, 67.7),
        ("A_NoPol_FIX4", "MODE_A", "scA_np", "tieA", {"mode": "FIXED", "h": 4, "ext_zt": True}, 62.0),
        ("A_PolFull_PAH3_7", "MODE_A", "scA_on", "tieA", {"mode": "POL_AMP_HOLD", "h": 3, "h_amp": 7, "pol_thr": 1.1, "pol_col": "pol_macro_amp", "ext_zt": True}, 67.7),
        ("B_NoPol_FIX5", "MODE_B", "scB_np", "tieB", {"mode": "FIXED", "h": 5, "ext_zt": True}, 62.0),
        ("B_PolSc_FIX5", "MODE_B", "scB_on", "tieB", {"mode": "FIXED", "h": 5, "ext_zt": True}, 67.7),
        ("B_PolFull_PAH5_10", "MODE_B", "scB_on", "tieB", {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}, 67.7),
        ("B_Lhb0.6_PAH5_10", "MODE_B", "scB_lhb", "tieB_lhb", {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}, 67.7),
    ]:
        out = precompute_swing_outcomes(pool_iv, fwd_iv, bm, ecfg)
        ev = _eval_track1(pool_iv, fwd_iv, cal_df, scol, tcol, out, thr)
        r5_rows.append({"name": lbl, "thr": thr, **ev})
        print(f"  {lbl:20s} | IS={ev['is']['mult']:5.2f}x(n={ev['is']['n']:2d},wr={ev['is']['wr_pct']:4.1f}) VAL={ev['val_ex924']['mult']:5.2f}x(n={ev['val_ex924']['n']:2d},wr={ev['val_ex924']['wr_pct']:4.1f}) | IS*VAL={ev['is_val_prod']:5.2f}x", flush=True)

    # R6: Complete Exit Tree Audit on Locked MODE_B Entries (thr=67.7)
    print("\n=== [R6] COMPLETE EXIT TREE ON LOCKED MODE_B (thr=67.7) + VAL_EX924 CP2 ===", flush=True)
    r6_rows = []
    for ename, ecfg in [
        ("FIX_4", {"mode": "FIXED", "h": 4, "ext_zt": True}),
        ("FIX_5", {"mode": "FIXED", "h": 5, "ext_zt": True}),
        ("FIX_7", {"mode": "FIXED", "h": 7, "ext_zt": True}),
        ("FIX_10", {"mode": "FIXED", "h": 10, "ext_zt": True}),
        ("MA5_BRK", {"mode": "MA_BREAK", "h": 10, "h_min": 3, "ma_len": 5, "ma_tol": 0.99, "ext_zt": True}),
        ("STAG_TRAIL", {"mode": "STAG_OR_TRAIL", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}),
        ("T2_HARV", {"mode": "T2_HARV", "h": 5, "h_amp": 10, "h_min": 3, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}),
        ("PAH_5_10_0.90", {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}),
        ("PAH_6_10_0.90", {"mode": "POL_AMP_HOLD", "h": 6, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}),
        ("PAH_5_11_0.90", {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 11, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}),
    ]:
        out = precompute_swing_outcomes(pool_iv, fwd_iv, "MODE_B", ecfg)
        ev = _eval_track1(pool_iv, fwd_iv, cal_df, "scB_on", "tieB", out, 67.7)
        r6_rows.append({"exit": ename, **ev})
        print(f"  {ename:14s} | IS={ev['is']['mult']:5.2f}x (ex3={ev['is']['ex3_mult']:4.2f}) VAL={ev['val_ex924']['mult']:5.2f}x (ex3={ev['val_ex924']['ex3_mult']:4.2f}) | IS*VAL={ev['is_val_prod']:5.2f}x (ex3={ev['is_val_ex3_prod']:4.2f})", flush=True)

    # R7 Track 1: 6-Phase IS Start-Date + Threshold Plateau + 10cm/20cm + 15-cell Perturbation
    print("\n=== [R7-R8] TRACK 1 STANDALONE (scB_on, PAH_5_10_0.90) PLATEAU, START-DATES & 15-CELL GRID ===", flush=True)
    out_b_pah = precompute_swing_outcomes(pool_iv, fwd_iv, "MODE_B", {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True})
    t1_plateau = []
    for thr in (65.7, 66.7, 67.7, 68.7, 69.7):
        ev = _eval_track1(pool_iv, fwd_iv, cal_df, "scB_on", "tieB", out_b_pah, thr)
        ev10 = _eval_track1(pool_iv, fwd_iv, cal_df, "scB_on", "tieB", out_b_pah, thr, gate_10)
        ev20 = _eval_track1(pool_iv, fwd_iv, cal_df, "scB_on", "tieB", out_b_pah, thr, gate_20)
        t1_plateau.append({"thr": thr, **ev, "p10": ev10["is_val_prod"], "p20": ev20["is_val_prod"]})
        print(f"  thr={thr:4.1f} | IS={ev['is']['mult']:4.2f} VAL={ev['val_ex924']['mult']:4.2f} Prod={ev['is_val_prod']:5.2f}x | 10cm={ev10['is_val_prod']:5.2f}x 20cm={ev20['is_val_prod']:4.2f}x | 120bp={ev['m120_ex924']:4.2f}x", flush=True)

    start_dates_is = ["2021-01-04", "2021-03-01", "2021-06-01", "2021-09-01", "2022-01-04", "2022-04-01"]
    t1_starts = {}
    for sd in start_dates_is:
        rs = run_single_slot_w7b(pool_iv, fwd_iv, out_b_pah, cal_df, "scB_on", 67.7, "tieB", gate_all, sd, VAL_HI, 30.0, exclude_924=True)
        t1_starts[sd] = compute_metrics_slice(rs, sd, VAL_HI, exclude_924=True)["mult"]
    print("  6-Phase Start -> VAL_HI (ex924):", t1_starts, flush=True)

    t1_grid15 = []
    for wp in (0.8, 1.0, 1.2):
        scp = compute_w7b_pillars(pool_iv, "MODE_B", True, {"w_pol": wp, "w_lhb": 0.0})
        pool_iv["scB_tmp"] = scp["sc_w7b"]
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            ev = _eval_track1(pool_iv, fwd_iv, cal_df, "scB_tmp", "tieB", out_b_pah, 67.7 + off)
            t1_grid15.append({"w_pol": wp, "off": off, "is_val_prod": ev["is_val_prod"], "is": ev["is"]["mult"], "val": ev["val_ex924"]["mult"]})
    print(f"  Track1 15-cell IS*VAL: med={np.median([g['is_val_prod'] for g in t1_grid15]):.2f}x min={min(g['is_val_prod'] for g in t1_grid15):.2f}x max={max(g['is_val_prod'] for g in t1_grid15):.2f}x", flush=True)

    # R9 Track 1: LOO Pillar Ablation & 6-bin Monotonicity (IS & VAL_EX924)
    print("\n=== [R9] TRACK 1 LOO PILLAR ABLATION & MONOTONICITY ===", flush=True)
    loo_rows = []
    ok_b = out_b_pah["ok"].to_numpy(bool)
    g_b = out_b_pah["g_ret"].to_numpy(float)
    base_eq_q = float((pool_iv.loc[m_is & ok_b, "scB_on"] >= 67.7).mean())
    for k in ("FULL", "w_thm", "w_cold", "w_pos", "w_ent", "w_pol", "w_mkt"):
        w_kw = {} if k == "FULL" else {k: 0.0}
        scl = compute_w7b_pillars(pool_iv, "MODE_B", use_policy=(k != "w_pol"), weights=w_kw)
        pool_iv["sc_loo"] = scl["sc_w7b"]
        thr_eq = 67.7 if k == "FULL" else round(float(np.nanpercentile(pool_iv.loc[m_is & ok_b, "sc_loo"], (1.0 - base_eq_q) * 100.0)), 1)
        ev = _eval_track1(pool_iv, fwd_iv, cal_df, "sc_loo", "tieB", out_b_pah, thr_eq)
        loo_rows.append({"drop": k, "eq_thr": thr_eq, "is": ev["is"]["mult"], "val": ev["val_ex924"]["mult"], "prod": ev["is_val_prod"]})
        print(f"  LOO drop={k:7s} thr={thr_eq:4.1f} | IS={ev['is']['mult']:4.2f} VAL={ev['val_ex924']['mult']:4.2f} Prod={ev['is_val_prod']:5.2f}x", flush=True)

    mono_is = compute_6bin_monotonicity(pool_iv.loc[m_is & ok_b, "scB_on"].to_numpy(), g_b[m_is & ok_b])
    mono_val = compute_6bin_monotonicity(pool_iv.loc[m_val & ok_b, "scB_on"].to_numpy(), g_b[m_val & ok_b])

    # Prepare slim Track 2 data & release pool_iv/fwd_iv before loading P1!
    w_df = pool_iv[META_COLS].copy()
    for wl_tag, wl in [("L00", 0.0), ("L06", 0.6)]:
        for wp_tag, wp in [("08", 0.8), ("10", 1.0), ("12", 1.2)]:
            sca = compute_w7b_pillars(pool_iv, "MODE_A", True, {"w_lhb": wl, "w_pol": wp})
            w_df[f"scA_{wl_tag}_{wp_tag}"] = sca["sc_w7b"].to_numpy()
            w_df[f"tieA_{wl_tag}_{wp_tag}"] = sca["tie_w7b"].to_numpy()
    req_tks = sorted(set(w_df.loc[(w_df["scA_L00_12"] >= 66.0) | (w_df["scA_L06_12"] >= 66.0), "ticker"].astype(str)))
    out_a1 = precompute_swing_outcomes(pool_iv, fwd_iv, "MODE_A", {"mode": "FIXED", "h": 1, "ext_zt": True})
    del pool_iv, fwd_iv; gc.collect()
    print(f"\n[Memory] Released full pool; req_tks={len(req_tks)} RSS={rss_mb():.1f} MB", flush=True)

    # Track 2 R7-R9: Compare IDLE_FILL / DYN_COMP_S23 / JOINT_S3_W7B / WEAK_S2_SWAP & L00 vs L06 on IS+VAL!
    p1 = load_p1_base("2026-12-02", req_w7b_tickers=req_tks, include_vault=False)
    v3_0 = build_p1_v3_queues(p1, BASE_V3_TH)
    r_p1 = run_w7b_merged_sim(p1, v3_0, None, ("S1", "S2", "S3", "S4"), FULL_START, VAL_HI, 30.0, BASE_V3_TH, 15)
    m_p1 = compute_metrics_slice(r_p1, FULL_START, VAL_HI)
    p1_h1_anc = {}
    for ad in ("2025-05-01", "2025-06-01", "2025-06-15"):
        ra = run_w7b_merged_sim(p1, v3_0, None, ("S1", "S2", "S3", "S4"), ad, VAL_HI, 30.0, BASE_V3_TH, 15)
        p1_h1_anc[ad] = compute_metrics_slice(ra, ad, VAL_HI)

    print("\n=== [R7-R8] TRACK 2 MERGE ARCH COMPARISON & 15-CELL PERTURBATION (IS+VAL) ===", flush=True)
    m_cands = [
        ("L06_IDLE_fl6_68.5", "L06", "IDLE_FILL", {}, 6, 68.5),
        ("L00_IDLE_fl6_68.0", "L00", "IDLE_FILL", {}, 6, 68.0),
        ("L06_JNT_fl5_68.0", "L06", "JOINT_S3_W7B", {"s2_cap": 92.8, "w7b_s2_ov": 68.0, "w7b_s3_ov": 69.0, "s3_scale": 0.8, "w7b_bias": 0.0}, 5, 68.0),
        ("L00_JNT_fl5_68.5", "L00", "JOINT_S3_W7B", {"s2_cap": 92.8, "w7b_s2_ov": 68.5, "w7b_s3_ov": 69.5, "s3_scale": 0.8, "w7b_bias": 0.0}, 5, 68.5),
        ("L06_DYN_fl5_68.5", "L06", "DYN_COMP_S23", {"s2_cap": 92.8, "w7b_s2_ov": 68.5, "s3_cap": 120.5, "w7b_s3_ov": 69.5}, 5, 68.5),
    ]
    ecfg_m = {"mode": "FIXED", "h": 1, "ext_zt": True}
    t2_res = []
    for lbl, wl_tag, am, ap, fl, wt in m_cands:
        qw10 = build_w7b_swing_queue(w_df, out_a1, p1["hub"], f"scA_{wl_tag}_10", f"tieA_{wl_tag}_10", wt - 3.0, "MODE_A")
        th0 = {**BASE_V3_TH, "W7B": wt}
        r30 = run_w7b_merged_sim(p1, v3_0, qw10, ("S1", "S2", "S3", "S4", "W7B"), FULL_START, VAL_HI, 30.0, th0, 15, ecfg_m, am, ap, fl)
        r120 = run_w7b_merged_sim(p1, v3_0, qw10, ("S1", "S2", "S3", "S4", "W7B"), FULL_START, VAL_HI, 120.0, th0, 15, ecfg_m, am, ap, fl)
        m30, m120 = compute_metrics_slice(r30), compute_metrics_slice(r120)
        anc_h1 = {}
        for ad in ("2025-05-01", "2025-06-01", "2025-06-15"):
            ra = run_w7b_merged_sim(p1, v3_0, qw10, ("S1", "S2", "S3", "S4", "W7B"), ad, VAL_HI, 30.0, th0, 15, ecfg_m, am, ap, fl)
            anc_h1[ad] = compute_metrics_slice(ra, ad, VAL_HI)
        grid15 = []
        for wp_tag in ("08", "10", "12"):
            qwg = build_w7b_swing_queue(w_df, out_a1, p1["hub"], f"scA_{wl_tag}_{wp_tag}", f"tieA_{wl_tag}_{wp_tag}", wt - 3.0, "MODE_A")
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {**{k: v + off for k, v in BASE_V3_TH.items()}, "W7B": wt + off}
                qg = build_p1_v3_queues(p1, th_g)
                ap_g = {k: (v + off if k in ("w7b_s2_ov", "w7b_s3_ov") else v) for k, v in ap.items()}
                rm = run_w7b_merged_sim(p1, qg, qwg, ("S1", "S2", "S3", "S4", "W7B"), FULL_START, VAL_HI, 30.0, th_g, 15, ecfg_m, am, ap_g, fl)
                mm = compute_metrics_slice(rm, FULL_START, VAL_HI)
                grid15.append({"wp": wp_tag, "off": off, "mult": mm["mult"], "mdd": mm["mdd_pct"]})
        med15 = float(np.median([g["mult"] for g in grid15]))
        min15 = min(g["mult"] for g in grid15)
        wmdd = min(g["mdd"] for g in grid15)
        beat_h1 = sum(1 for ad in anc_h1 if anc_h1[ad]["mult"] >= p1_h1_anc[ad]["mult"] - 1e-4)
        print(f"  {lbl:18s} | full={m30['mult']:6.2f}x ex3={m30['ex3_mult']:5.2f}x 120bp={m120['mult']:5.2f}x mdd={m30['mdd_pct']}% | H1_anc={beat_h1}/3 | 15med={med15:5.1f}x 15min={min15:4.1f}x wmdd={wmdd}%", flush=True)
        t2_res.append({
            "name": lbl, "wl_tag": wl_tag, "w_lhb": 0.6 if wl_tag == "L06" else 0.0,
            "arb_mode": am, "arb_params": ap, "fl": fl, "wt": wt, "ecfg": ecfg_m,
            "is_val_full": m30, "is_val_120bps": m120["mult"], "anc_h1": anc_h1,
            "grid15_med": round(med15, 2), "grid15_min": round(min15, 2), "grid15_wmdd": round(wmdd, 2),
            "grid15": grid15,
        })

    # Freeze R9 exact parameters!
    locked = {
        "track1_standalone": {
            "name": "W7B_V12_MODEB_PAH5_10",
            "buy_mode": "MODE_B",
            "weights": {"w_lhb": 0.0, "w_core": 0.0, "w_pol": 1.0},
            "min_score": 67.7,
            "exit_cfg": {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True},
        },
        "track2_merged_primary": {
            "name": "P1_Plus_W7B_L06_IDLE_H1_fl6",
            "buy_mode": "MODE_A",
            "weights": {"w_lhb": 0.6, "w_core": 0.0, "w_pol": 1.0},
            "min_score": 68.5,
            "arb_mode": "IDLE_FILL",
            "arb_params": {},
            "swing_min_flat_days": 6,
            "exit_cfg": {"mode": "FIXED", "h": 1, "ext_zt": True},
        },
        "track2_merged_joint_s3": {
            "name": "P1_Plus_W7B_L06_JOINT_S3_fl5",
            "buy_mode": "MODE_A",
            "weights": {"w_lhb": 0.6, "w_core": 0.0, "w_pol": 1.0},
            "min_score": 68.0,
            "arb_mode": "JOINT_S3_W7B",
            "arb_params": {"s2_cap": 92.8, "w7b_s2_ov": 68.0, "w7b_s3_ov": 69.0, "s3_scale": 0.8, "w7b_bias": 0.0},
            "swing_min_flat_days": 5,
            "exit_cfg": {"mode": "FIXED", "h": 1, "ext_zt": True},
        },
        "r5_ablation": r5_rows,
        "r6_exit_tree": r6_rows,
        "r7_track1_plateau": t1_plateau,
        "r7_track1_starts": t1_starts,
        "r8_track1_grid15": t1_grid15,
        "r9_loo_ablation": loo_rows,
        "r9_mono_is": mono_is,
        "r9_mono_val_ex924": mono_val,
        "r9_track2_comparison": t2_res,
        "p1_is_val_ref": {"full": m_p1, "anc_h1": p1_h1_anc},
        "peak_rss_mb": rss_mb(),
    }
    (W7B_DIR / "r9_locked_params.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[R9 LOCKED] Saved r9_locked_params.json | Peak RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

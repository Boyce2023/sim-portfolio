"""Wave 4B Step 2b: Refine & lock zero-centered 0.1-pt PWL formulas & 15-cell plateaus inside IS+VAL_EX924 ONLY.
Zero VAULT access. Checks ERBO (BASE & OpenH7) and CM20 (PureEOD, InstEOD, T1O_H3, T1O_H4, T1O_W2A) + locked-entry paired exit test.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V34_DIR = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W2_DIR = V34_DIR / "wave2_astock_thermometer"
W3_CACHE = V34_DIR / "wave3_six_strategy_grand_showdown/_cache"
OUT_DIR = V34_DIR / "wave4b_erbo_20cm_mainline_reflexivity"

for p in (str(OUT_DIR), str(V34_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _coev_engine as ce  # noqa: E402
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo, E2_EXITS  # noqa: E402
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402
from run_20cm_r1_to_r9 import gate_20cm, E3_EXITS  # noqa: E402
import wave4b_features as w4f  # noqa: E402
from step1_systematic_decomposition import (  # noqa: E402
    IS_LO, IS_HI, VAL_LO, VAL_HI,
    SFC_COMPACT_COLS, compute_causal_open_h_outcomes, pwl, gcol
)
from step2_r1_to_r9_synthesis import eval_is_val, grid15_is_val


def run_erbo_refine(cal):
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    erbo = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    erbo = erbo.loc[:, ~erbo.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(erbo, 0.80, 0.80)
    for c in sc_eb.columns:
        erbo[c] = sc_eb[c].values
    feats_eb = ctx.attach_to_pool(erbo, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    erbo = pd.concat([erbo, feats_eb], axis=1)
    del feats_eb, ctx, sc_eb; gc.collect()

    gate = np.asarray(gate_erbo(erbo, 0.50, 1e9), dtype=bool)
    base_sc = erbo["sc_inst_t1o"].to_numpy(np.float64)
    out_base = ce.precompute_exit_outcomes(erbo, "OPEN", E2_EXITS["BASE"])
    out_oh7 = compute_causal_open_h_outcomes(erbo, 7, "OPEN")

    b0 = eval_is_val(erbo, out_base, cal, base_sc, 88.0, gate, 3)
    bo = eval_is_val(erbo, out_oh7, cal, base_sc, 88.0, gate, 3)
    print(f"[ERBO BASELINES] BASE={b0['comb']:.4f} ({b0['is_mult']:.4f}x/{b0['val_mult']:.4f}x) | OH7={bo['comb']:.4f} ({bo['is_mult']:.4f}x/{bo['val_mult']:.4f}x)")

    # Atomic pieces for ERBO
    q1_decay = np.where(gcol(erbo, "mr_bsub_tr_q1_to_q34") > 0.5, -4.0, 0.0)
    q1_stk = pwl(gcol(erbo, "mr_bsub_q1_streak"), [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 1.5, 1.5, 0.0, -1.5])
    q2_q1 = np.where(gcol(erbo, "mr_any_q2q1") > 0.5, 2.5, 0.0)
    bsub_t2 = pwl(gcol(erbo, "mr_bsub_score_track2_money", 35.0), [20.0, 40.0, 60.0, 80.0], [-1.5, 0.0, 1.2, 2.0])
    el20 = pwl(gcol(erbo, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-0.5, 0.3, 1.4, 2.5])
    bcn05 = pwl(gcol(erbo, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [0.0, 1.5, 2.5, 3.2])
    lhb_cnt = pwl(gcol(erbo, "mr_dual_F_lhb_inst_cnt_2d"), [0.0, 1.0, 3.0, 6.0], [-0.5, 0.3, 1.2, 2.2])
    stk_inst = pwl(gcol(erbo, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.5, 0.0, 1.2, 2.4])
    ma20_pos = pwl(gcol(erbo, "sfc_dist_ma20", 0.0), [-0.08, -0.02, 0.04, 0.14, 0.30], [-2.5, -0.8, 0.3, 1.4, 2.2])
    brk_anti = pwl(gcol(erbo, "mr_dual_F_broker_z60"), [0.0, 1.0, 2.5], [0.3, -0.6, -2.0])
    q1_10d = pwl(gcol(erbo, "mr_bsub_q1_days_10d"), [0.0, 2.0, 5.0, 8.0], [-1.0, 0.3, 1.5, 2.0])

    cands_base = {
        "EB_V1_Q1Decay_MA20_Inst_Q1Stk": 0.90 * q1_decay + 0.65 * ma20_pos + 0.55 * stk_inst + 0.45 * q1_stk,
        "EB_V2_V1_Plus_El20_T2": 0.90 * q1_decay + 0.60 * ma20_pos + 0.50 * stk_inst + 0.45 * q1_stk + 0.40 * el20 + 0.35 * bsub_t2,
        "EB_V3_PureMR_Q1Decay_Stk_T2_El20": 1.00 * q1_decay + 0.55 * q1_stk + 0.50 * bsub_t2 + 0.45 * el20,
        "EB_V4_Q1Decay_Inst_Q1Days10_MA20": 0.90 * q1_decay + 0.55 * ma20_pos + 0.50 * stk_inst + 0.40 * q1_10d + 0.35 * el20,
        "EB_V5_Q1Decay_MildMA20_Inst": 1.00 * q1_decay + 0.40 * ma20_pos + 0.45 * stk_inst + 0.35 * q1_stk + 0.35 * bsub_t2,
    }
    print("\n--- ERBO BASE Refinements ---")
    for nm, delta in cands_base.items():
        for thr in (88.0, 89.0, 89.5):
            r = eval_is_val(erbo, out_base, cal, base_sc + delta, thr, gate, 3)
            g = grid15_is_val(erbo, out_base, cal, base_sc, delta, thr, gate, 3, b0["comb"], b0["is_mult"], b0["val_mult"])
            print(f"  {nm:34s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    cands_oh7 = {
        "OH7_V1_Ignite_Bcn05_InstCnt": 0.80 * q2_q1 + 0.70 * bcn05 + 0.65 * lhb_cnt,
        "OH7_V2_V1_Plus_El20_Q1Stk_Brk": 0.75 * q2_q1 + 0.60 * bcn05 + 0.55 * lhb_cnt + 0.45 * el20 + 0.45 * q1_stk + 0.40 * brk_anti,
        "OH7_V3_V2_Plus_T2": 0.70 * q2_q1 + 0.55 * bcn05 + 0.50 * lhb_cnt + 0.40 * el20 + 0.40 * q1_stk + 0.45 * bsub_t2,
    }
    print("\n--- ERBO OpenH7 Refinements ---")
    for nm, delta in cands_oh7.items():
        for thr in (88.0, 89.0):
            r = eval_is_val(erbo, out_oh7, cal, base_sc + delta, thr, gate, 3)
            g = grid15_is_val(erbo, out_oh7, cal, base_sc, delta, thr, gate, 3, bo["comb"], bo["is_mult"], bo["val_mult"])
            print(f"  {nm:34s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    del erbo, out_base, out_oh7; gc.collect()


def eval_paired_cm20_causal_exit(df, sc_arr, thr, gate_mask, cal):
    """Test causal close-triggered exits vs fixed H=4 on LOCKED entries in IS+VAL."""
    df_tmp = df[["sig_date", "code"]].copy()
    df_tmp["_sc"] = np.clip(sc_arr, 0.0, 100.0)
    df_tmp["_tie"] = df["tie_thermo"]
    out_h4 = compute_causal_open_h_outcomes(df, 4, "OPEN")
    s_is = ce.run_single_slot_sim(df_tmp, out_h4, cal, "_sc", float(thr), "_tie", gate_mask, IS_LO, IS_HI, 30, 0, 1, False)
    s_vl = ce.run_single_slot_sim(df_tmp, out_h4, cal, "_sc", float(thr), "_tie", gate_mask, VAL_LO, VAL_HI, 30, 0, 1, True)
    tr_all = pd.concat([s_is["trades"], s_vl["trades"]], ignore_index=True)
    # Build idx map by (sig_date, code)
    key_map = {(str(sd), str(cd)): i for i, (sd, cd) in enumerate(zip(df["sig_date"].astype(str), df["code"].astype(str)))}
    t1_in = df["t1_p_in"].to_numpy(float)
    ao_m = np.column_stack([df[f"f_ao_{h}"].to_numpy(float) for h in range(8)])
    ac_m = np.column_stack([df[f"f_ac_{h}"].to_numpy(float) for h in range(8)])
    so_m = np.column_stack([df[f"f_sello_{h}"].to_numpy(np.int8) for h in range(8)])
    ht_m = np.column_stack([df[f"f_ht_{h}"].to_numpy(np.int8) for h in range(8)])
    # Also map daily mr_any_brk by sig_date & code?Wait: row idx only has T0 mr_any_brk; we can check price-based causal triggers (TP at close h=2/3 >=+12%/+15% -> sell open h+1, or stop at close h=2/3 <=-6%/-8%)
    for rule_nm, fn in [
        ("TP12_from_h2_close", lambda r_close, h: (h >= 2) and (r_close >= 0.12)),
        ("TP15_from_h2_close", lambda r_close, h: (h >= 2) and (r_close >= 0.15)),
        ("SL07_from_h2_close", lambda r_close, h: (h >= 2) and (r_close <= -0.07)),
        ("TP12_or_SL07_h2", lambda r_close, h: (h >= 2) and ((r_close >= 0.12) or (r_close <= -0.07))),
    ]:
        eq_base = 1.0
        eq_dyn = 1.0
        trig = 0
        for _, tr in tr_all.iterrows():
            r_base = float(tr["ret_pct"]) / 100.0
            eq_base *= (1.0 + r_base)
            idx = key_map.get((str(tr["sig_date"]), str(tr["code"])), -1)
            if idx < 0:
                eq_dyn *= (1.0 + r_base)
                continue
            pin = t1_in[idx]
            sell_h = 5  # H=4 => bh=1 + 4 = 5
            for h in range(1, 5):
                if np.isfinite(ac_m[idx, h]) and ac_m[idx, h] > 0:
                    rc = ac_m[idx, h] / pin - 1.0
                    if fn(rc, h):
                        sell_h = h + 1
                        break
            if sell_h < 5:
                # LDT deferral up to h=7
                sh = sell_h
                while sh < 7 and (ht_m[idx, sh] == 0 or so_m[idx, sh] == 0):
                    sh += 1
                if sh < 7 and so_m[idx, sh] == 1 and np.isfinite(ao_m[idx, sh]) and ao_m[idx, sh] > 0:
                    r_dyn = (ao_m[idx, sh] / pin) * (1.0 - 0.0030) - 1.0
                    trig += 1
                else:
                    r_dyn = r_base
            else:
                r_dyn = r_base
            eq_dyn *= (1.0 + r_dyn)
        print(f"  [PairedExit IS+VAL {rule_nm}] n={len(tr_all)} trig={trig} | Base_H4={eq_base:.4f}x vs Dyn={eq_dyn:.4f}x (Ratio={eq_dyn/max(eq_base,1e-9):.4f}x)")


def run_cm20_refine(cal):
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    cm20 = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    cm20 = cm20.loc[:, ~cm20.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(cm20, 0.85, 0.85)
    for c in sc_cm.columns:
        cm20[c] = sc_cm[c].values
    feats_cm = ctx.attach_to_pool(cm20, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    cm20 = pd.concat([cm20, feats_cm], axis=1)
    del feats_cm, ctx, sc_cm; gc.collect()

    gate = np.asarray(gate_20cm(cm20, 0.35, 150.0), dtype=bool)
    sc_peod = cm20["sc_final_eod"].to_numpy(np.float64)
    sc_ieod = cm20["sc_inst_eod"].to_numpy(np.float64)
    sc_t1o = cm20["sc_inst_t1o"].to_numpy(np.float64)

    out_eod = ce.precompute_exit_outcomes(cm20, "EOD", E3_EXITS["TP25_T15_60"])
    out_h3 = compute_causal_open_h_outcomes(cm20, 3, "OPEN")
    out_h4 = compute_causal_open_h_outcomes(cm20, 4, "OPEN")

    b_pe = eval_is_val(cm20, out_eod, cal, sc_peod, 82.0, gate, 0)
    b_ie = eval_is_val(cm20, out_eod, cal, sc_ieod, 81.0, gate, 0)
    b_h3 = eval_is_val(cm20, out_h3, cal, sc_t1o, 84.0, gate, 0)
    b_h4 = eval_is_val(cm20, out_h4, cal, sc_t1o, 84.0, gate, 0)
    print(f"\n[CM20 BASELINES] PureEOD={b_pe['comb']:.4f} | InstEOD={b_ie['comb']:.4f} | H3={b_h3['comb']:.4f} | H4={b_h4['comb']:.4f}")

    # Atomic pieces
    el20 = pwl(gcol(cm20, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-1.5, 0.3, 1.8, 3.0])
    bcn05 = pwl(gcol(cm20, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [-0.3, 1.5, 2.6, 3.4])
    bcn08 = pwl(gcol(cm20, "mr_max_b08_2d"), [0.0, 1.0, 2.0], [-0.2, 2.0, 3.4])
    brk_rec = np.where(gcol(cm20, "mr_any_brk_rec") > 0.5, 2.5, -0.2)
    flash_anti = pwl(gcol(cm20, "mr_sw2_F_flash_1d_z60"), [0.0, 1.0, 2.5], [0.4, -0.7, -2.2])
    us_dec = np.where(gcol(cm20, "mr_sw2_F_us_decouple_signal") > 0.5, 2.0, -0.2)
    bc_dn = pwl(gcol(cm20, "mr_dual_F_big_core_dn"), [0.0, 1.5, 4.0], [0.5, -1.0, -2.8])
    bc_up5 = pwl(gcol(cm20, "mr_dual_F_big_core_up5"), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.0, 1.4, 2.5])
    top1 = pwl(gcol(cm20, "mr_dual_other_top1_r1", 0.03), [0.01, 0.03, 0.06, 0.10], [-1.5, 0.0, 1.2, 2.4])
    scis_r5 = pwl(gcol(cm20, "mr_scis_rel5"), [-0.04, 0.0, 0.03, 0.08], [-1.2, 0.0, 1.2, 2.2])
    rel_sp = pwl(gcol(cm20, "mr_dual_F_rel_spread_ratio_2d"), [-0.25, 0.0, 0.25, 0.55], [-1.6, 0.0, 1.2, 2.2])
    zt20 = pwl(gcol(cm20, "sfc_zt_cnt_20d"), [0.0, 1.0, 3.0, 6.0], [-1.2, 0.3, 1.5, 2.5])
    lasa = pwl(gcol(cm20, "sfc_lhb_lasa_buy_pct"), [0.0, 10.0, 25.0], [0.5, -0.9, -2.8])
    stk_inst = pwl(gcol(cm20, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.4, 2.8])
    dd20 = pwl(gcol(cm20, "sfc_dd_from_20d_high", -0.05), [-0.25, -0.10, -0.02, 0.0], [1.8, 0.8, -0.6, -1.8])
    fmv_pwl = pwl(gcol(cm20, "d1_fmv_yi", 50.0), [15.0, 35.0, 65.0, 110.0], [1.2, 0.5, -0.8, -2.4])
    brk_contra = np.where(gcol(cm20, "mr_bsub_F_spiral_break_alert") > 0.5, 2.2, 0.0)

    # Zero-centered T1O_H4 candidates (subtract constant offset so mean ~ 0 and center thr=84.5 or 85.0 passes 15/15!)
    d_h4_mr_t1 = (
        0.50 * el20 + 0.45 * bcn05 + 0.35 * bcn08 + 0.45 * brk_rec + 0.40 * us_dec
        + 0.45 * bc_dn + 0.40 * top1 + 0.50 * zt20 + 0.45 * lasa + 0.45 * stk_inst + 0.40 * dd20
    )
    d_h4_mr_t1 = np.round(d_h4_mr_t1 - float(np.median(d_h4_mr_t1[gate])), 1)

    d_h4_mr_only = (
        0.55 * el20 + 0.50 * bcn05 + 0.40 * bcn08 + 0.50 * brk_rec + 0.45 * us_dec
        + 0.45 * bc_dn + 0.45 * top1 + 0.40 * scis_r5 + 0.40 * rel_sp + 0.35 * flash_anti
    )
    d_h4_mr_only = np.round(d_h4_mr_only - float(np.median(d_h4_mr_only[gate])), 1)

    d_h4_plus_fmv = np.round(d_h4_mr_t1 + 0.55 * fmv_pwl, 1)
    d_h4_plus_fmv = np.round(d_h4_plus_fmv - float(np.median(d_h4_plus_fmv[gate])), 1)

    d_h3_t1_mr = 0.65 * zt20 + 0.60 * lasa + 0.60 * stk_inst + 0.55 * bc_dn + 0.45 * us_dec + 0.40 * bcn05 + 0.40 * flash_anti
    d_h3_t1_mr = np.round(d_h3_t1_mr - float(np.median(d_h3_t1_mr[gate])), 1)

    print("\n--- CM20 T1O_H4 Zero-Centered Refinements ---")
    for nm, delta in [("H4_MR_Plus_T1_Z", d_h4_mr_t1), ("H4_MR_Only_Z", d_h4_mr_only), ("H4_MR_T1_FMV_Z", d_h4_plus_fmv)]:
        for thr in (84.0, 85.0):
            r = eval_is_val(cm20, out_h4, cal, sc_t1o + delta, thr, gate, 0)
            g = grid15_is_val(cm20, out_h4, cal, sc_t1o, delta, thr, gate, 0, b_h4["comb"], b_h4["is_mult"], b_h4["val_mult"])
            print(f"  {nm:20s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    print("\n--- CM20 T1O_H3 Zero-Centered Refinements ---")
    for nm, delta in [("H3_T1_MR_Z", d_h3_t1_mr), ("H4_MR_Plus_T1_Z", d_h4_mr_t1)]:
        for thr in (84.0, 85.0):
            r = eval_is_val(cm20, out_h3, cal, sc_t1o + delta, thr, gate, 0)
            g = grid15_is_val(cm20, out_h3, cal, sc_t1o, delta, thr, gate, 0, b_h3["comb"], b_h3["is_mult"], b_h3["val_mult"])
            print(f"  {nm:20s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    # EOD-aligned formula (BrkRec + FlashAnti + Bcn05 + BrkContra + US_Dec + ZT20 + Inst + Lasa)
    d_eod_raw = 0.70 * brk_rec + 0.65 * flash_anti + 0.60 * bcn05 + 0.45 * us_dec + 0.45 * brk_contra + 0.40 * bc_up5 + 0.40 * zt20 + 0.40 * stk_inst
    d_eod_z = np.round(d_eod_raw - float(np.median(d_eod_raw[gate])), 1)
    d_eod_pure_mr = 0.75 * brk_rec + 0.70 * flash_anti + 0.65 * bcn05 + 0.50 * us_dec + 0.45 * brk_contra + 0.40 * bc_up5
    d_eod_pure_mr_z = np.round(d_eod_pure_mr - float(np.median(d_eod_pure_mr[gate])), 1)

    print("\n--- CM20 PureEOD & InstEOD Refinements ---")
    for nm, delta in [("EOD_MR_T1_Z", d_eod_z), ("EOD_PureMR_Z", d_eod_pure_mr_z)]:
        for thr in (82.0, 83.0):
            r = eval_is_val(cm20, out_eod, cal, sc_peod + delta, thr, gate, 0)
            g = grid15_is_val(cm20, out_eod, cal, sc_peod, delta, thr, gate, 0, b_pe["comb"], b_pe["is_mult"], b_pe["val_mult"])
            print(f"  {nm:16s} [PureEOD thr={thr:4.1f}] IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")
        for thr in (81.0, 82.0):
            r = eval_is_val(cm20, out_eod, cal, sc_ieod + delta, thr, gate, 0)
            g = grid15_is_val(cm20, out_eod, cal, sc_ieod, delta, thr, gate, 0, b_ie["comb"], b_ie["is_mult"], b_ie["val_mult"])
            print(f"  {nm:16s} [InstEOD thr={thr:4.1f}] IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    print("\n--- Locked-Entry Paired Exit Attribution on H4_MR_Plus_T1_Z ---")
    eval_paired_cm20_causal_exit(cm20, sc_t1o + d_h4_mr_t1, 84.0, gate, cal)

    del cm20, out_eod, out_h3, out_h4; gc.collect()


def main():
    t0 = time.time()
    cal = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    run_erbo_refine(cal)
    run_cm20_refine(cal)
    print(f"\nDone in {time.time() - t0:.2f}s | Peak RSS = {w4f.rss_mb()} MB")


if __name__ == "__main__":
    main()

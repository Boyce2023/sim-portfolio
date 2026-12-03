"""Wave 4B Step 2: R1-R9 IS+VAL Multi-Engine Continuous PWL Synthesis & 15-Cell Smoothness Check.
Strictly ZERO VAULT access! Only IS (2021-01-04..2023-12-31) and VAL_EX924 (2024-01-01..2025-06-30 excl 924).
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


def eval_is_val(df, outcomes, cal, score_arr, thr, gate_mask, cd_stop, rt_bps=30.0):
    df["_sc_tmp"] = np.clip(score_arr, 0.0, 100.0)
    s_is = ce.run_single_slot_sim(df, outcomes, cal, "_sc_tmp", float(thr), "tie_thermo", gate_mask, IS_LO, IS_HI, rt_bps, cd_stop, 1, False)
    s_vl = ce.run_single_slot_sim(df, outcomes, cal, "_sc_tmp", float(thr), "tie_thermo", gate_mask, VAL_LO, VAL_HI, rt_bps, cd_stop, 1, True)
    mi = ce.compute_metrics(s_is)
    mv = ce.compute_metrics(s_vl)
    comb = float(mi["mult"]) * float(mv["mult"])
    return {
        "is_mult": round(mi["mult"], 4), "is_n": int(mi["n"]), "is_wr": round(mi["wr_pct"], 1), "is_mdd": round(mi["mdd_pct"], 1),
        "val_mult": round(mv["mult"], 4), "val_n": int(mv["n"]), "val_wr": round(mv["wr_pct"], 1), "val_mdd": round(mv["mdd_pct"], 1),
        "comb": round(comb, 4),
    }


def grid15_is_val(df, outcomes, cal, base_arr, delta_arr, center_thr, gate_mask, cd_stop, base_comb, base_is, base_val, rt_bps=30.0):
    thrs = [center_thr - 2.0, center_thr - 1.0, center_thr, center_thr + 1.0, center_thr + 2.0]
    w_mults = [0.80, 1.00, 1.20]
    combs = []
    min_comb = 1e9
    beats_comb = 0
    beats_both = 0
    for wm in w_mults:
        sc = base_arr + wm * delta_arr
        for t in thrs:
            r = eval_is_val(df, outcomes, cal, sc, t, gate_mask, cd_stop, rt_bps=rt_bps)
            combs.append(r["comb"])
            if r["comb"] < min_comb:
                min_comb = r["comb"]
            if r["comb"] > base_comb:
                beats_comb += 1
            if r["is_mult"] >= base_is and r["val_mult"] >= base_val and r["comb"] > base_comb:
                beats_both += 1
    return {
        "grid_min": round(min_comb, 4),
        "grid_med": round(float(np.median(combs)), 4),
        "grid_max": round(float(np.max(combs)), 4),
        "beats_comb": int(beats_comb),
        "beats_both": int(beats_both),
    }


def erbo_engines(df):
    return {
        "e_q1_q34_pen": np.where(gcol(df, "mr_bsub_tr_q1_to_q34") > 0.5, -4.0, 0.0),
        "e_q1_streak": pwl(gcol(df, "mr_bsub_q1_streak"), [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 1.8, 1.8, 0.0, -1.5]),
        "e_q2_to_q1": np.where(gcol(df, "mr_any_q2q1") > 0.5, 2.5, 0.0),
        "e_bsub_t2": pwl(gcol(df, "mr_bsub_score_track2_money", 35.0), [20.0, 40.0, 60.0, 80.0], [-2.0, 0.0, 1.4, 2.5]),
        "e_el20": pwl(gcol(df, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.4, 1.5, 2.6]),
        "e_bcn05": pwl(gcol(df, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [0.0, 1.6, 2.6, 3.2]),
        "e_lhb_cnt": pwl(gcol(df, "mr_dual_F_lhb_inst_cnt_2d"), [0.0, 1.0, 3.0, 6.0], [-0.8, 0.4, 1.5, 2.5]),
        "e_stk_inst": pwl(gcol(df, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.5, 3.0]),
        "e_ma20_pos": pwl(gcol(df, "sfc_dist_ma20"), [-0.08, 0.0, 0.12, 0.30], [-2.0, 0.0, 1.4, 2.4]),
        "e_broker_anti": pwl(gcol(df, "mr_dual_F_broker_z60"), [0.0, 1.0, 2.5], [0.4, -0.8, -2.2]),
        "e_rk_amt_sh": pwl(gcol(df, "mr_dual_rk_amt_sh_2d_chg", 0.5), [0.25, 0.50, 0.75, 0.92], [-1.5, 0.0, 1.0, 2.0]),
        "e_q1_days10": pwl(gcol(df, "mr_bsub_q1_days_10d"), [0.0, 2.0, 5.0, 8.0], [-1.2, 0.4, 1.6, 2.2]),
    }


def cm20_engines(df):
    fmv = gcol(df, "d1_fmv_yi", 50.0)
    return {
        "c_el20": pwl(gcol(df, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-1.5, 0.5, 2.0, 3.5]),
        "c_bcn05": pwl(gcol(df, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [0.0, 1.8, 3.0, 3.8]),
        "c_bcn08": pwl(gcol(df, "mr_max_b08_2d"), [0.0, 1.0, 2.0], [0.0, 2.2, 3.8]),
        "c_brk_rec": np.where(gcol(df, "mr_any_brk_rec") > 0.5, 2.5, 0.0),
        "c_flash_anti": pwl(gcol(df, "mr_sw2_F_flash_1d_z60"), [0.0, 1.0, 2.5], [0.5, -0.8, -2.5]),
        "c_us_decouple": np.where(gcol(df, "mr_sw2_F_us_decouple_signal") > 0.5, 2.0, 0.0),
        "c_big_core_dn": pwl(gcol(df, "mr_dual_F_big_core_dn"), [0.0, 1.5, 4.0], [0.5, -1.0, -3.0]),
        "c_big_core_up5": pwl(gcol(df, "mr_dual_F_big_core_up5"), [0.0, 1.0, 3.0, 6.0], [-1.2, 0.0, 1.5, 2.8]),
        "c_consec_zt": pwl(gcol(df, "mr_dual_F_consec_zt_2d"), [0.0, 2.0, 5.0], [-0.8, 0.4, 2.0]),
        "c_rel_spread": pwl(gcol(df, "mr_dual_F_rel_spread_ratio_2d"), [-0.25, 0.0, 0.25, 0.55], [-2.0, 0.0, 1.3, 2.5]),
        "c_other_top1": pwl(gcol(df, "mr_dual_other_top1_r1", 0.03), [0.01, 0.03, 0.06, 0.10], [-1.8, 0.0, 1.4, 2.6]),
        "c_scis_rel5": pwl(gcol(df, "mr_scis_rel5"), [-0.04, 0.0, 0.03, 0.08], [-1.2, 0.0, 1.3, 2.4]),
        "c_zt_cnt20": pwl(gcol(df, "sfc_zt_cnt_20d"), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 1.8, 2.8]),
        "c_lasa_anti": pwl(gcol(df, "sfc_lhb_lasa_buy_pct"), [0.0, 10.0, 25.0], [0.5, -1.0, -3.2]),
        "c_stk_inst": pwl(gcol(df, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.6, 3.2]),
        "c_dd20_room": pwl(gcol(df, "sfc_dd_from_20d_high", -0.05), [-0.25, -0.10, -0.02, 0.0], [2.2, 1.0, -0.6, -2.0]),
        "c_ma20_low": pwl(gcol(df, "sfc_dist_ma20", 0.04), [-0.05, 0.04, 0.12, 0.24], [2.2, 1.0, -0.8, -2.8]),
        "c_fmv_pwl": pwl(fmv, [15.0, 35.0, 65.0, 110.0], [1.6, 0.8, -0.8, -2.8]),
        "c_q1_q2": np.where((gcol(df, "mr_any_q1") > 0.5) | (gcol(df, "mr_any_q2") > 0.5), 1.6, -1.0),
        "c_diff_new": pwl(gcol(df, "mr_dual_F_diffusion_new_5d"), [0.0, 1.5, 4.0, 8.0], [-1.2, 0.4, 1.6, 2.8]),
        "c_ext_yizi_anti": pwl(gcol(df, "mr_dual_ext_yizi_amt_share"), [0.0, 0.02, 0.06], [0.4, -0.4, -2.5]),
    }


def main():
    t0 = time.time()
    cal = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")

    # ================= PART A: ERBO R1..R9 =================
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    erbo = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    erbo = erbo.loc[:, ~erbo.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(erbo, 0.80, 0.80)
    for c in sc_eb.columns:
        erbo[c] = sc_eb[c].values
    feats_eb = ctx.attach_to_pool(erbo, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    erbo = pd.concat([erbo, feats_eb], axis=1)
    del feats_eb, ctx, sc_eb; gc.collect()

    erbo_gate = np.asarray(gate_erbo(erbo, 0.50, 1e9), dtype=bool)
    erbo_base_sc = erbo["sc_inst_t1o"].to_numpy(np.float64)
    eng_e = erbo_engines(erbo)

    out_e_base = ce.precompute_exit_outcomes(erbo, "OPEN", E2_EXITS["BASE"])
    out_e_oh7 = compute_causal_open_h_outcomes(erbo, 7, "OPEN")
    out_e_oh5 = compute_causal_open_h_outcomes(erbo, 5, "OPEN")
    out_e_oh4 = compute_causal_open_h_outcomes(erbo, 4, "OPEN")

    b_e_base = eval_is_val(erbo, out_e_base, cal, erbo_base_sc, 88.0, erbo_gate, 3)
    b_e_oh7 = eval_is_val(erbo, out_e_oh7, cal, erbo_base_sc, 88.0, erbo_gate, 3)
    b_e_oh5 = eval_is_val(erbo, out_e_oh5, cal, erbo_base_sc, 88.0, erbo_gate, 3)
    b_e_oh4 = eval_is_val(erbo, out_e_oh4, cal, erbo_base_sc, 88.0, erbo_gate, 3)
    print(f"\n[ERBO BASELINES] BASE={b_e_base} | OH7={b_e_oh7} | OH5={b_e_oh5} | OH4={b_e_oh4}")

    erbo_recipes = {
        "E_R1_Q1Decay_Q1Stk_T2": 0.90 * eng_e["e_q1_q34_pen"] + 0.60 * eng_e["e_q1_streak"] + 0.50 * eng_e["e_bsub_t2"],
        "E_R2_R1_Plus_El20_Inst": 0.90 * eng_e["e_q1_q34_pen"] + 0.60 * eng_e["e_q1_streak"] + 0.50 * eng_e["e_bsub_t2"] + 0.45 * eng_e["e_el20"] + 0.45 * eng_e["e_stk_inst"],
        "E_R3_TrendMA20_Q1Decay_Inst": 0.85 * eng_e["e_q1_q34_pen"] + 0.55 * eng_e["e_ma20_pos"] + 0.50 * eng_e["e_stk_inst"] + 0.40 * eng_e["e_q1_streak"],
        "E_R4_Ignite_Bcn05_InstCnt_T2": 0.70 * eng_e["e_q2_to_q1"] + 0.60 * eng_e["e_bcn05"] + 0.55 * eng_e["e_lhb_cnt"] + 0.50 * eng_e["e_bsub_t2"] + 0.70 * eng_e["e_q1_q34_pen"],
        "E_R5_AllReflex_NoTrend": 0.85 * eng_e["e_q1_q34_pen"] + 0.55 * eng_e["e_q2_to_q1"] + 0.50 * eng_e["e_q1_streak"] + 0.45 * eng_e["e_bcn05"] + 0.45 * eng_e["e_el20"] + 0.40 * eng_e["e_bsub_t2"] + 0.40 * eng_e["e_broker_anti"],
        "E_R6_AllReflex_Plus_T1": 0.80 * eng_e["e_q1_q34_pen"] + 0.50 * eng_e["e_q2_to_q1"] + 0.45 * eng_e["e_q1_streak"] + 0.45 * eng_e["e_bcn05"] + 0.40 * eng_e["e_el20"] + 0.45 * eng_e["e_bsub_t2"] + 0.45 * eng_e["e_stk_inst"] + 0.45 * eng_e["e_ma20_pos"] + 0.35 * eng_e["e_broker_anti"],
        "E_R7_Q1Decay_RkAmt_Q1Days10": 0.90 * eng_e["e_q1_q34_pen"] + 0.55 * eng_e["e_rk_amt_sh"] + 0.45 * eng_e["e_q1_days10"] + 0.45 * eng_e["e_el20"] + 0.40 * eng_e["e_stk_inst"],
    }
    print("\n--- ERBO Multi-Engine Synthesis ---")
    for nm, delta in erbo_recipes.items():
        for thr in (88.0, 89.0):
            r_b = eval_is_val(erbo, out_e_base, cal, erbo_base_sc + delta, thr, erbo_gate, 3)
            g_b = grid15_is_val(erbo, out_e_base, cal, erbo_base_sc, delta, thr, erbo_gate, 3, b_e_base["comb"], b_e_base["is_mult"], b_e_base["val_mult"])
            print(f"  {nm:30s} [BASE thr={thr:.0f}] IS={r_b['is_mult']:.4f}({r_b['is_n']}) VAL={r_b['val_mult']:.4f}({r_b['val_n']}) Comb={r_b['comb']:.4f} | G15 min={g_b['grid_min']:.4f} med={g_b['grid_med']:.4f} beat={g_b['beats_comb']}/15 both={g_b['beats_both']}/15")
        r_o = eval_is_val(erbo, out_e_oh7, cal, erbo_base_sc + delta, 88.0, erbo_gate, 3)
        g_o = grid15_is_val(erbo, out_e_oh7, cal, erbo_base_sc, delta, 88.0, erbo_gate, 3, b_e_oh7["comb"], b_e_oh7["is_mult"], b_e_oh7["val_mult"])
        print(f"  {nm:30s} [OH7  thr=88] IS={r_o['is_mult']:.4f}({r_o['is_n']}) VAL={r_o['val_mult']:.4f}({r_o['val_n']}) Comb={r_o['comb']:.4f} | G15 min={g_o['grid_min']:.4f} med={g_o['grid_med']:.4f} beat={g_o['beats_comb']}/15 both={g_o['beats_both']}/15")

    del erbo, out_e_base, out_e_oh7, out_e_oh5, out_e_oh4, eng_e, erbo_base_sc, erbo_gate
    gc.collect()

    # ================= PART B: CM20 R1..R9 =================
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    cm20 = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    cm20 = cm20.loc[:, ~cm20.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(cm20, 0.85, 0.85)
    for c in sc_cm.columns:
        cm20[c] = sc_cm[c].values
    feats_cm = ctx.attach_to_pool(cm20, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    cm20 = pd.concat([cm20, feats_cm], axis=1)
    del feats_cm, ctx, sc_cm; gc.collect()

    cm20_gate = np.asarray(gate_20cm(cm20, 0.35, 150.0), dtype=bool)
    sc_eod = cm20["sc_final_eod"].to_numpy(np.float64)
    sc_t1o = cm20["sc_inst_t1o"].to_numpy(np.float64)
    eng_c = cm20_engines(cm20)

    out_c_eod = ce.precompute_exit_outcomes(cm20, "EOD", E3_EXITS["TP25_T15_60"])
    out_c_t1o_w2a = ce.precompute_exit_outcomes(cm20, "OPEN", E3_EXITS["TP30_STALL3"])
    out_c_h3 = compute_causal_open_h_outcomes(cm20, 3, "OPEN")
    out_c_h4 = compute_causal_open_h_outcomes(cm20, 4, "OPEN")

    b_c_eod = eval_is_val(cm20, out_c_eod, cal, sc_eod, 82.0, cm20_gate, 0)
    b_c_t1o_w2a = eval_is_val(cm20, out_c_t1o_w2a, cal, sc_t1o, 84.0, cm20_gate, 0)
    b_c_h3 = eval_is_val(cm20, out_c_h3, cal, sc_t1o, 84.0, cm20_gate, 0)
    b_c_h4 = eval_is_val(cm20, out_c_h4, cal, sc_t1o, 84.0, cm20_gate, 0)
    print(f"\n[CM20 BASELINES] PureEOD={b_c_eod} | T1O_W2A={b_c_t1o_w2a} | T1O_H3={b_c_h3} | T1O_H4={b_c_h4}")

    cm20_recipes = {
        "C_R1_El20_Bcn05_BrkRec_FlashAnti": 0.65 * eng_c["c_el20"] + 0.55 * eng_c["c_bcn05"] + 0.65 * eng_c["c_brk_rec"] + 0.55 * eng_c["c_flash_anti"] + 0.45 * eng_c["c_us_decouple"],
        "C_R2_T1O_Core_T1_ZtCnt_Inst_Lasa": 0.65 * eng_c["c_zt_cnt20"] + 0.60 * eng_c["c_lasa_anti"] + 0.60 * eng_c["c_stk_inst"] + 0.55 * eng_c["c_big_core_dn"] + 0.45 * eng_c["c_us_decouple"],
        "C_R3_H4_El20_Top1_Consec_DD20": 0.65 * eng_c["c_el20"] + 0.55 * eng_c["c_other_top1"] + 0.50 * eng_c["c_consec_zt"] + 0.55 * eng_c["c_dd20_room"] + 0.45 * eng_c["c_scis_rel5"] + 0.45 * eng_c["c_rel_spread"],
        "C_R4_Balanced_MR_Plus_T1": (
            0.50 * eng_c["c_el20"] + 0.45 * eng_c["c_bcn05"] + 0.40 * eng_c["c_bcn08"] + 0.45 * eng_c["c_brk_rec"]
            + 0.40 * eng_c["c_us_decouple"] + 0.40 * eng_c["c_big_core_dn"] + 0.40 * eng_c["c_other_top1"]
            + 0.50 * eng_c["c_zt_cnt20"] + 0.45 * eng_c["c_lasa_anti"] + 0.45 * eng_c["c_stk_inst"] + 0.40 * eng_c["c_dd20_room"]
        ),
        "C_R5_Balanced_Plus_FMVPWL": (
            0.45 * eng_c["c_el20"] + 0.40 * eng_c["c_bcn05"] + 0.35 * eng_c["c_bcn08"] + 0.40 * eng_c["c_brk_rec"]
            + 0.35 * eng_c["c_us_decouple"] + 0.35 * eng_c["c_big_core_dn"] + 0.35 * eng_c["c_other_top1"]
            + 0.45 * eng_c["c_zt_cnt20"] + 0.40 * eng_c["c_lasa_anti"] + 0.40 * eng_c["c_stk_inst"] + 0.35 * eng_c["c_dd20_room"]
            + 0.60 * eng_c["c_fmv_pwl"]
        ),
        "C_R6_Q1Q2_Bcn08_DiffNew_T1": (
            0.60 * eng_c["c_q1_q2"] + 0.55 * eng_c["c_bcn08"] + 0.45 * eng_c["c_bcn05"] + 0.45 * eng_c["c_el20"]
            + 0.40 * eng_c["c_diff_new"] + 0.50 * eng_c["c_zt_cnt20"] + 0.45 * eng_c["c_stk_inst"] + 0.45 * eng_c["c_lasa_anti"]
        ),
        "C_R7_T1O_Pure_MR_Only": (
            0.55 * eng_c["c_el20"] + 0.50 * eng_c["c_bcn05"] + 0.40 * eng_c["c_bcn08"] + 0.50 * eng_c["c_brk_rec"]
            + 0.45 * eng_c["c_us_decouple"] + 0.45 * eng_c["c_big_core_dn"] + 0.45 * eng_c["c_other_top1"]
            + 0.40 * eng_c["c_scis_rel5"] + 0.40 * eng_c["c_rel_spread"] + 0.40 * eng_c["c_flash_anti"]
        ),
    }
    print("\n--- CM20 Multi-Engine Synthesis ---")
    for nm, delta in cm20_recipes.items():
        reod = eval_is_val(cm20, out_c_eod, cal, sc_eod + delta, 82.0, cm20_gate, 0)
        geod = grid15_is_val(cm20, out_c_eod, cal, sc_eod, delta, 82.0, cm20_gate, 0, b_c_eod["comb"], b_c_eod["is_mult"], b_c_eod["val_mult"])
        rw2 = eval_is_val(cm20, out_c_t1o_w2a, cal, sc_t1o + delta, 84.0, cm20_gate, 0)
        gw2 = grid15_is_val(cm20, out_c_t1o_w2a, cal, sc_t1o, delta, 84.0, cm20_gate, 0, b_c_t1o_w2a["comb"], b_c_t1o_w2a["is_mult"], b_c_t1o_w2a["val_mult"])
        rh3 = eval_is_val(cm20, out_c_h3, cal, sc_t1o + delta, 84.0, cm20_gate, 0)
        gh3 = grid15_is_val(cm20, out_c_h3, cal, sc_t1o, delta, 84.0, cm20_gate, 0, b_c_h3["comb"], b_c_h3["is_mult"], b_c_h3["val_mult"])
        rh4 = eval_is_val(cm20, out_c_h4, cal, sc_t1o + delta, 84.0, cm20_gate, 0)
        gh4 = grid15_is_val(cm20, out_c_h4, cal, sc_t1o, delta, 84.0, cm20_gate, 0, b_c_h4["comb"], b_c_h4["is_mult"], b_c_h4["val_mult"])
        print(f"  {nm}:")
        print(f"    [PureEOD thr=82] IS={reod['is_mult']:.4f}({reod['is_n']}) VAL={reod['val_mult']:.4f}({reod['val_n']}) Comb={reod['comb']:.4f} | G15 min={geod['grid_min']:.4f} med={geod['grid_med']:.4f} beat={geod['beats_comb']}/15 both={geod['beats_both']}/15")
        print(f"    [T1O_W2A thr=84] IS={rw2['is_mult']:.4f}({rw2['is_n']}) VAL={rw2['val_mult']:.4f}({rw2['val_n']}) Comb={rw2['comb']:.4f} | G15 min={gw2['grid_min']:.4f} med={gw2['grid_med']:.4f} beat={gw2['beats_comb']}/15 both={gw2['beats_both']}/15")
        print(f"    [T1O_H3  thr=84] IS={rh3['is_mult']:.4f}({rh3['is_n']}) VAL={rh3['val_mult']:.4f}({rh3['val_n']}) Comb={rh3['comb']:.4f} | G15 min={gh3['grid_min']:.4f} med={gh3['grid_med']:.4f} beat={gh3['beats_comb']}/15 both={gh3['beats_both']}/15")
        print(f"    [T1O_H4  thr=84] IS={rh4['is_mult']:.4f}({rh4['is_n']}) VAL={rh4['val_mult']:.4f}({rh4['val_n']}) Comb={rh4['comb']:.4f} | G15 min={gh4['grid_min']:.4f} med={gh4['grid_med']:.4f} beat={gh4['beats_comb']}/15 both={gh4['beats_both']}/15")

    print(f"\nDone in {time.time() - t0:.2f}s | Peak RSS = {w4f.rss_mb()} MB")


if __name__ == "__main__":
    main()

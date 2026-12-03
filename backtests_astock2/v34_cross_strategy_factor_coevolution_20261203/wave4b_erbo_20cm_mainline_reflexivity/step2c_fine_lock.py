"""Quick Step 2c: Pin exact R9 candidates inside IS+VAL_EX924 + fix paired causal exit check (ZERO VAULT)."""
from __future__ import annotations

import gc
import os
import sys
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


def main():
    cal = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")

    # 1) ERBO fine check
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    erbo = pd.concat([pd.read_parquet(W3_CACHE / f"pool_erbo_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    erbo = erbo.loc[:, ~erbo.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(erbo, 0.80, 0.80)
    for c in sc_eb.columns:
        erbo[c] = sc_eb[c].values
    feats_eb = ctx.attach_to_pool(erbo, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    erbo = pd.concat([erbo, feats_eb], axis=1)
    del feats_eb, ctx, sc_eb; gc.collect()

    gate_e = np.asarray(gate_erbo(erbo, 0.50, 1e9), dtype=bool)
    sc_e = erbo["sc_inst_t1o"].to_numpy(np.float64)
    out_eb = ce.precompute_exit_outcomes(erbo, "OPEN", E2_EXITS["BASE"])
    out_eo = compute_causal_open_h_outcomes(erbo, 7, "OPEN")
    b0 = eval_is_val(erbo, out_eb, cal, sc_e, 88.0, gate_e, 3)
    bo = eval_is_val(erbo, out_eo, cal, sc_e, 88.0, gate_e, 3)

    q1_decay = np.where(gcol(erbo, "mr_bsub_tr_q1_to_q34") > 0.5, -4.0, 0.0)
    q1_stk = pwl(gcol(erbo, "mr_bsub_q1_streak"), [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 1.8, 1.8, 0.0, -1.5])
    ma20 = pwl(gcol(erbo, "sfc_dist_ma20", 0.0), [-0.08, 0.0, 0.12, 0.30], [-2.0, 0.0, 1.4, 2.4])
    inst = pwl(gcol(erbo, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.5, 3.0])
    bsub_t2 = pwl(gcol(erbo, "mr_bsub_score_track2_money", 35.0), [20.0, 40.0, 60.0, 80.0], [-1.5, 0.0, 1.2, 2.0])
    el20 = pwl(gcol(erbo, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-0.5, 0.3, 1.4, 2.2])
    q2_q1 = np.where(gcol(erbo, "mr_any_q2q1") > 0.5, 3.5, 0.0)
    bcn05 = pwl(gcol(erbo, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 3.5, 4.5])
    lhb_cnt = pwl(gcol(erbo, "mr_dual_F_lhb_inst_cnt_2d"), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 2.0, 3.5])

    # Check fine variants
    er3 = 0.85 * q1_decay + 0.55 * ma20 + 0.50 * inst + 0.40 * q1_stk
    er3_t2 = 0.85 * q1_decay + 0.55 * ma20 + 0.50 * inst + 0.40 * q1_stk + 0.30 * bsub_t2
    er3_pure_mr = 0.90 * q1_decay + 0.50 * q1_stk + 0.45 * bsub_t2 + 0.35 * el20
    print("=== ERBO BASE fine ===")
    for nm, d in [("ER3", er3), ("ER3_T2", er3_t2), ("ER3_PureMR", er3_pure_mr)]:
        for thr in (88.5, 89.0, 89.5, 90.0):
            r = eval_is_val(erbo, out_eb, cal, sc_e + d, thr, gate_e, 3)
            g = grid15_is_val(erbo, out_eb, cal, sc_e, d, thr, gate_e, 3, b0["comb"], b0["is_mult"], b0["val_mult"])
            print(f"  {nm:12s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    oh_clean = 0.50 * q2_q1 + 0.40 * bcn05 + 0.40 * lhb_cnt
    oh_clean2 = 0.45 * q2_q1 + 0.35 * bcn05 + 0.35 * lhb_cnt + 0.25 * q1_stk
    print("=== ERBO OH7 fine ===")
    for nm, d in [("OH_Clean", oh_clean), ("OH_Clean2", oh_clean2), ("ER3", er3)]:
        for thr in (88.0, 88.5, 89.0):
            r = eval_is_val(erbo, out_eo, cal, sc_e + d, thr, gate_e, 3)
            g = grid15_is_val(erbo, out_eo, cal, sc_e, d, thr, gate_e, 3, bo["comb"], bo["is_mult"], bo["val_mult"])
            print(f"  {nm:12s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    del erbo, out_eb, out_eo; gc.collect()

    # 2) CM20 fine check + paired causal exit
    ctx = w4f.Wave4BFeatureContext(cutoff="2026-12-02", max_date_load=VAL_HI)
    cm20 = pd.concat([pd.read_parquet(W3_CACHE / f"pool_20cm_{s}.parquet") for s in ("is", "val")], ignore_index=True)
    cm20 = cm20.loc[:, ~cm20.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(cm20, 0.85, 0.85)
    for c in sc_cm.columns:
        cm20[c] = sc_cm[c].values
    feats_cm = ctx.attach_to_pool(cm20, include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    cm20 = pd.concat([cm20, feats_cm], axis=1)
    del feats_cm, ctx, sc_cm; gc.collect()

    gate_c = np.asarray(gate_20cm(cm20, 0.35, 150.0), dtype=bool)
    sc_pe = cm20["sc_final_eod"].to_numpy(np.float64)
    sc_t1 = cm20["sc_inst_t1o"].to_numpy(np.float64)
    out_eod = ce.precompute_exit_outcomes(cm20, "EOD", E3_EXITS["TP25_T15_60"])
    out_h4 = compute_causal_open_h_outcomes(cm20, 4, "OPEN")
    b_pe = eval_is_val(cm20, out_eod, cal, sc_pe, 82.0, gate_c, 0)
    b_h4 = eval_is_val(cm20, out_h4, cal, sc_t1, 84.0, gate_c, 0)

    el20 = pwl(gcol(cm20, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-1.5, 0.5, 2.0, 3.5])
    bcn05 = pwl(gcol(cm20, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [0.0, 1.8, 3.0, 3.8])
    bcn08 = pwl(gcol(cm20, "mr_max_b08_2d"), [0.0, 1.0, 2.0], [0.0, 2.2, 3.8])
    brk_rec = np.where(gcol(cm20, "mr_any_brk_rec") > 0.5, 2.5, 0.0)
    flash_anti = pwl(gcol(cm20, "mr_sw2_F_flash_1d_z60"), [0.0, 1.0, 2.5], [0.5, -0.8, -2.5])
    us_dec = np.where(gcol(cm20, "mr_sw2_F_us_decouple_signal") > 0.5, 2.0, 0.0)
    bc_dn = pwl(gcol(cm20, "mr_dual_F_big_core_dn"), [0.0, 1.5, 4.0], [0.5, -1.0, -3.0])
    top1 = pwl(gcol(cm20, "mr_dual_other_top1_r1", 0.03), [0.01, 0.03, 0.06, 0.10], [-1.8, 0.0, 1.4, 2.6])
    scis_r5 = pwl(gcol(cm20, "mr_scis_rel5"), [-0.04, 0.0, 0.03, 0.08], [-1.2, 0.0, 1.3, 2.4])
    rel_sp = pwl(gcol(cm20, "mr_dual_F_rel_spread_ratio_2d"), [-0.25, 0.0, 0.25, 0.55], [-2.0, 0.0, 1.3, 2.5])
    zt20 = pwl(gcol(cm20, "sfc_zt_cnt_20d"), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 1.8, 2.8])
    lasa = pwl(gcol(cm20, "sfc_lhb_lasa_buy_pct"), [0.0, 10.0, 25.0], [0.5, -1.0, -3.2])
    stk_inst = pwl(gcol(cm20, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.6, 3.2])
    dd20 = pwl(gcol(cm20, "sfc_dd_from_20d_high", -0.05), [-0.25, -0.10, -0.02, 0.0], [2.2, 1.0, -0.6, -2.0])
    fmv_pwl = pwl(gcol(cm20, "d1_fmv_yi", 50.0), [15.0, 35.0, 65.0, 110.0], [1.6, 0.8, -0.8, -2.8])

    c_r4 = np.round(
        0.50 * el20 + 0.45 * bcn05 + 0.40 * bcn08 + 0.45 * brk_rec + 0.40 * us_dec
        + 0.40 * bc_dn + 0.40 * top1 + 0.50 * zt20 + 0.45 * lasa + 0.45 * stk_inst + 0.40 * dd20, 1
    )
    c_r5 = np.round(
        0.45 * el20 + 0.40 * bcn05 + 0.35 * bcn08 + 0.40 * brk_rec + 0.35 * us_dec
        + 0.35 * bc_dn + 0.35 * top1 + 0.45 * zt20 + 0.40 * lasa + 0.40 * stk_inst + 0.35 * dd20 + 0.60 * fmv_pwl, 1
    )
    c_r7 = np.round(
        0.55 * el20 + 0.50 * bcn05 + 0.40 * bcn08 + 0.50 * brk_rec + 0.45 * us_dec
        + 0.45 * bc_dn + 0.45 * top1 + 0.40 * scis_r5 + 0.40 * rel_sp + 0.40 * flash_anti, 1
    )

    print("\n=== CM20 T1O_H4 center thr 84.5 / 85.0 / 85.5 ===")
    for nm, d in [("C_R4", c_r4), ("C_R5_FMV", c_r5), ("C_R7_PureMR", c_r7)]:
        for thr in (84.0, 84.5, 85.0, 85.5):
            r = eval_is_val(cm20, out_h4, cal, sc_t1 + d, thr, gate_c, 0)
            g = grid15_is_val(cm20, out_h4, cal, sc_t1, d, thr, gate_c, 0, b_h4["comb"], b_h4["is_mult"], b_h4["val_mult"])
            print(f"  {nm:12s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    eod_trio = np.round(0.45 * brk_rec + 0.45 * flash_anti + 0.45 * bcn05, 1)
    print("\n=== CM20 PureEOD gentle trio ===")
    for thr in (82.0, 83.0):
        r = eval_is_val(cm20, out_eod, cal, sc_pe + eod_trio, thr, gate_c, 0)
        g = grid15_is_val(cm20, out_eod, cal, sc_pe, eod_trio, thr, gate_c, 0, b_pe["comb"], b_pe["is_mult"], b_pe["val_mult"])
        print(f"  EOD_Trio     thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    # Fixed locked-entry paired exit attribution on C_R4 thr=85.0
    print("\n=== Locked-Entry Paired Causal Exit on C_R4 thr=85.0 (IS+VAL) ===")
    cm20["_sc_tmp"] = np.clip(sc_t1 + c_r4, 0.0, 100.0)
    s_is = ce.run_single_slot_sim(cm20, out_h4, cal, "_sc_tmp", 85.0, "tie_thermo", gate_c, IS_LO, IS_HI, 30, 0, 1, False)
    s_vl = ce.run_single_slot_sim(cm20, out_h4, cal, "_sc_tmp", 85.0, "tie_thermo", gate_c, VAL_LO, VAL_HI, 30, 0, 1, True)
    tr_all = pd.concat([s_is["trades"], s_vl["trades"]], ignore_index=True)
    key_map = {(str(sd), str(cd)): i for i, (sd, cd) in enumerate(zip(cm20["sig_date"].astype(str), cm20["code"].astype(str)))}
    t1_in = cm20["t1_p_in"].to_numpy(float)
    ao_m = np.column_stack([cm20[f"f_ao_{h}"].to_numpy(float) for h in range(8)])
    ac_m = np.column_stack([cm20[f"f_ac_{h}"].to_numpy(float) for h in range(8)])
    so_m = np.column_stack([cm20[f"f_sello_{h}"].to_numpy(np.int8) for h in range(8)])
    ht_m = np.column_stack([cm20[f"f_ht_{h}"].to_numpy(np.int8) for h in range(8)])
    for rule_nm, fn in [
        ("TP12_from_h2_close", lambda rc, h: (h >= 2) and (rc >= 0.12)),
        ("TP15_from_h2_close", lambda rc, h: (h >= 2) and (rc >= 0.15)),
        ("SL07_from_h2_close", lambda rc, h: (h >= 2) and (rc <= -0.07)),
        ("TP12_or_SL07_h2", lambda rc, h: (h >= 2) and ((rc >= 0.12) or (rc <= -0.07))),
    ]:
        eq_b = eq_d = 1.0
        trig = 0
        for _, tr in tr_all.iterrows():
            rb = float(tr["ret_pct"]) / 100.0
            eq_b *= (1.0 + rb)
            idx = key_map.get((str(tr["sig_date"]), str(tr["code"])), -1)
            if idx < 0:
                eq_d *= (1.0 + rb); continue
            pin = t1_in[idx]
            sell_h = 5
            for h in range(1, 5):
                if np.isfinite(ac_m[idx, h]) and ac_m[idx, h] > 0 and fn(ac_m[idx, h] / pin - 1.0, h):
                    sell_h = h + 1
                    break
            if sell_h < 5:
                sh = sell_h
                while sh < 7 and (ht_m[idx, sh] == 0 or so_m[idx, sh] == 0):
                    sh += 1
                if sh < 7 and so_m[idx, sh] == 1 and np.isfinite(ao_m[idx, sh]) and ao_m[idx, sh] > 0:
                    rd = (ao_m[idx, sh] / pin) * (1.0 - 0.0030) - 1.0
                    trig += 1
                else:
                    rd = rb
            else:
                rd = rb
            eq_d *= (1.0 + rd)
        print(f"  [{rule_nm:20s}] n={len(tr_all)} trig={trig} | Base_H4={eq_b:.4f}x vs Dyn={eq_d:.4f}x (Ratio={eq_d/max(eq_b,1e-9):.4f}x)")


if __name__ == "__main__":
    main()

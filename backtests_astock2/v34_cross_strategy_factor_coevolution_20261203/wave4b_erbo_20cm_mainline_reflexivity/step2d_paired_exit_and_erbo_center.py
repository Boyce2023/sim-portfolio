"""Quick Step 2d: Paired exit attribution fix on CM20 C_R4/C_R5 + Asymmetric Veto check on ERBO BASE."""
from __future__ import annotations

import gc, os, sys
from pathlib import Path
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V34_DIR = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W2_DIR = V34_DIR / "wave2_astock_thermometer"
W3_CACHE = V34_DIR / "wave3_six_strategy_grand_showdown/_cache"
OUT_DIR = V34_DIR / "wave4b_erbo_20cm_mainline_reflexivity"
for p in (str(OUT_DIR), str(V34_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _coev_engine as ce
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
from run_erbo_r1_to_r9 import gate_erbo, E2_EXITS
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
from run_20cm_r1_to_r9 import gate_20cm
import wave4b_features as w4f
from step1_systematic_decomposition import IS_LO, IS_HI, VAL_LO, VAL_HI, SFC_COMPACT_COLS, compute_causal_open_h_outcomes, pwl, gcol
from step2_r1_to_r9_synthesis import eval_is_val, grid15_is_val


def main():
    cal = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")

    # 1) ERBO asymmetric veto vs ER3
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
    b0 = eval_is_val(erbo, out_eb, cal, sc_e, 88.0, gate_e, 3)

    q1_decay = np.where(gcol(erbo, "mr_bsub_tr_q1_to_q34") > 0.5, -4.0, 0.0)
    q1_stk = pwl(gcol(erbo, "mr_bsub_q1_streak"), [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 1.8, 1.8, 0.0, -1.5])
    ma20 = pwl(gcol(erbo, "sfc_dist_ma20", 0.0), [-0.08, 0.0, 0.12, 0.30], [-2.0, 0.0, 1.4, 2.4])
    inst = pwl(gcol(erbo, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.5, 3.0])

    # Capped upside / asymmetric veto
    er3 = np.round(0.85 * q1_decay + 0.55 * ma20 + 0.50 * inst + 0.40 * q1_stk, 1)
    er3_cap = np.round(np.clip(er3, -5.0, 1.8), 1)
    er3_asym = np.round(0.85 * q1_decay + 0.50 * pwl(gcol(erbo, "sfc_dist_ma20", 0.0), [-0.08, 0.0, 0.12], [-2.5, 0.0, 0.8])
                        + 0.45 * pwl(gcol(erbo, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.5, 0.0, 0.9, 1.6])
                        + 0.35 * pwl(gcol(erbo, "mr_bsub_q1_streak"), [0.0, 1.0, 3.0, 6.0, 9.0], [0.0, 1.0, 1.0, 0.0, -1.5]), 1)

    for nm, d in [("ER3", er3), ("ER3_Cap18", er3_cap), ("ER3_Asym", er3_asym)]:
        for thr in (88.0, 88.5, 89.0, 89.5):
            r = eval_is_val(erbo, out_eb, cal, sc_e + d, thr, gate_e, 3)
            g = grid15_is_val(erbo, out_eb, cal, sc_e, d, thr, gate_e, 3, b0["comb"], b0["is_mult"], b0["val_mult"])
            print(f"  {nm:10s} thr={thr:4.1f} | IS={r['is_mult']:.4f}({r['is_n']}) VAL={r['val_mult']:.4f}({r['val_n']}) Comb={r['comb']:.4f} | G15 min={g['grid_min']:.4f} med={g['grid_med']:.4f} beat={g['beats_comb']}/15 both={g['beats_both']}/15")

    del erbo, out_eb; gc.collect()

    # 2) CM20 Locked-Entry Paired Exit test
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
    sc_t1 = cm20["sc_inst_t1o"].to_numpy(np.float64)
    out_h4 = compute_causal_open_h_outcomes(cm20, 4, "OPEN")

    el20 = pwl(gcol(cm20, "mr_max_el20_2d"), [0.0, 1.0, 3.0, 6.0], [-1.5, 0.5, 2.0, 3.5])
    bcn05 = pwl(gcol(cm20, "mr_max_b05_2d"), [0.0, 1.0, 2.0, 3.0], [0.0, 1.8, 3.0, 3.8])
    bcn08 = pwl(gcol(cm20, "mr_max_b08_2d"), [0.0, 1.0, 2.0], [0.0, 2.2, 3.8])
    brk_rec = np.where(gcol(cm20, "mr_any_brk_rec") > 0.5, 2.5, 0.0)
    us_dec = np.where(gcol(cm20, "mr_sw2_F_us_decouple_signal") > 0.5, 2.0, 0.0)
    bc_dn = pwl(gcol(cm20, "mr_dual_F_big_core_dn"), [0.0, 1.5, 4.0], [0.5, -1.0, -3.0])
    top1 = pwl(gcol(cm20, "mr_dual_other_top1_r1", 0.03), [0.01, 0.03, 0.06, 0.10], [-1.8, 0.0, 1.4, 2.6])
    zt20 = pwl(gcol(cm20, "sfc_zt_cnt_20d"), [0.0, 1.0, 3.0, 6.0], [-1.0, 0.5, 1.8, 2.8])
    lasa = pwl(gcol(cm20, "sfc_lhb_lasa_buy_pct"), [0.0, 10.0, 25.0], [0.5, -1.0, -3.2])
    stk_inst = pwl(gcol(cm20, "sfc_lhb_inst_net_yi"), [-0.3, 0.0, 0.3, 0.8], [-1.2, 0.0, 1.6, 3.2])
    dd20 = pwl(gcol(cm20, "sfc_dd_from_20d_high", -0.05), [-0.25, -0.10, -0.02, 0.0], [2.2, 1.0, -0.6, -2.0])
    c_r4 = np.round(0.50 * el20 + 0.45 * bcn05 + 0.40 * bcn08 + 0.45 * brk_rec + 0.40 * us_dec + 0.40 * bc_dn + 0.40 * top1 + 0.50 * zt20 + 0.45 * lasa + 0.45 * stk_inst + 0.40 * dd20, 1)

    cm20["_sc_tmp"] = np.clip(sc_t1 + c_r4, 0.0, 100.0)
    s_is = ce.run_single_slot_sim(cm20, out_h4, cal, "_sc_tmp", 84.0, "tie_thermo", gate_c, IS_LO, IS_HI, 30, 0, 1, False)
    s_vl = ce.run_single_slot_sim(cm20, out_h4, cal, "_sc_tmp", 84.0, "tie_thermo", gate_c, VAL_LO, VAL_HI, 30, 0, 1, True)
    tr_all = pd.concat([s_is["trades"], s_vl["trades"]], ignore_index=True)
    key_map = {(str(sd), str(cd)): i for i, (sd, cd) in enumerate(zip(cm20["sig_date"].astype(str), cm20["code"].astype(str)))}
    t1_in = cm20["t1_p_in"].to_numpy(float)
    ao_m = np.column_stack([cm20[f"f_ao_{h}"].to_numpy(float) for h in range(8)])
    ac_m = np.column_stack([cm20[f"f_ac_{h}"].to_numpy(float) for h in range(8)])
    so_m = np.column_stack([cm20[f"f_sello_{h}"].to_numpy(np.int8) for h in range(8)])
    ht_m = np.column_stack([cm20[f"f_ht_{h}"].to_numpy(np.int8) for h in range(8)])

    print("\n=== Locked-Entry Paired Causal Exit on C_R4 thr=84.0 (IS+VAL) ===")
    for rule_nm, fn in [
        ("TP12_from_h2_close", lambda rc, h: (h >= 2) and (rc >= 0.12)),
        ("TP15_from_h2_close", lambda rc, h: (h >= 2) and (rc >= 0.15)),
        ("TP20_from_h2_close", lambda rc, h: (h >= 2) and (rc >= 0.20)),
        ("SL07_from_h2_close", lambda rc, h: (h >= 2) and (rc <= -0.07)),
        ("TP15_or_SL07_h2", lambda rc, h: (h >= 2) and ((rc >= 0.15) or (rc <= -0.07))),
    ]:
        eq_b = eq_d = 1.0
        trig = 0
        for _, tr in tr_all.iterrows():
            rb = float(tr["net_ret"])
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

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_10cm.py — Active S4.5/S5.0 LOO atomic factor ablation for 1to2, 2to3, 3to4, 4to5."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parents[2]
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
S7B = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
S42L = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
S41 = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
W1C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
for _p in (CUR, W2A, S7B, S42L, S41, W1C, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _step2_helper as sh  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare  # noqa: E402


def _ev_row(strat: str, factor: str, role: str, ev: dict, cal_arr: np.ndarray, c300_arr: np.ndarray, b_pk: pd.DataFrame | None) -> dict:
    return sh.eval_factor_variant(strat, factor, role, ev["_picked"], ev["_dr80"], cal_arr, c300_arr, b_pk, "dt", "c6", "net_ret_080", "exit_dt")


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    cal_arr = np.array([str(d)[:10] for d in s42["cal"]], dtype="<U10")
    c300_arr = np.asarray(s42["c300"], dtype=float)
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
    rows = []

    # 1. s_1to2 (36 factors)
    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
    ev12 = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    rows.append(_ev_row("s_1to2", "00_BASE", "BASE", ev12, cal_arr, c300_arr, None))
    for col in d12["atom_cols"]:
        vh, vt = hf[col].to_numpy(float), tf[col].to_numpy(float)
        sc_h, sc_t = sc_h0 - vh, sc_t0 - vt
        sp_h = sp_h0 - (vh if col.startswith("f_sp_") else (0.5 * vh if col == "f_yizi_gran" else 0.0))
        sp_t = sp_t0 - (vt if col.startswith("f_sp_") else (0.5 * vt if col == "f_yizi_gran" else 0.0))
        nt3_h = sc_h if col == "f_v18_t3" else (sc_h - hf["f_v18_t3"].to_numpy(float))
        nt3_t = sc_t if col == "f_v18_t3" else (sc_t - tf["f_v18_t3"].to_numpy(float))
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h, sp_h, nt3_h, sc_t, sp_t, nt3_t)
        rows.append(_ev_row("s_1to2", f"DROP_{col}", "ATOM", ev, cal_arr, c300_arr, ev12["_picked"]))

    # 2. s_2to3 (19 factors)
    d23 = pickle.load(open(W2A / "_cache/w2a_2to3_data.pkl", "rb"))
    h2, t2 = d23["df_h"], d23["df_tf"]
    s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
    ev23 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0, 15)
    rows.append(_ev_row("s_2to3", "00_BASE", "BASE", ev23, cal_arr, c300_arr, None))
    for col in d23["atom_cols"]:
        ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 - h2[col].to_numpy(float), s2t0 - t2[col].to_numpy(float), 15)
        rows.append(_ev_row("s_2to3", f"DROP_{col}", "ATOM", ev, cal_arr, c300_arr, ev23["_picked"]))

    # 3. s_3to4 (active S4.5/S5.0: base_sc - f_T17_to_out - f_U01_pos20 + pos20_le50(+5))
    d34 = pickle.load(open(W2A / "_cache/w2a_3to4_data.pkl", "rb"))
    df34 = d34["df_all"]
    pos20_bon = np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)
    sc34_0 = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"]).to_numpy(float) + pos20_bon
    ev34 = s1.eval_3to4_variant(d34, s42, sc34_0, 90.0, True)
    rows.append(_ev_row("s_3to4", "00_BASE", "BASE", ev34, cal_arr, c300_arr, None))
    for col in d34["atom_cols"]:
        if col in ("f_T17_to_out", "f_U01_pos20"):
            continue
        ev = s1.eval_3to4_variant(d34, s42, sc34_0 - df34[col].to_numpy(float), 90.0, True)
        rows.append(_ev_row("s_3to4", f"DROP_{col}", "ATOM", ev, cal_arr, c300_arr, ev34["_picked"]))
    ev34_p = s1.eval_3to4_variant(d34, s42, sc34_0 - pos20_bon, 90.0, True)
    rows.append(_ev_row("s_3to4", "DROP_f_U01_pos20_le50", "ATOM", ev34_p, cal_arr, c300_arr, ev34["_picked"]))

    # 4. s_4to5 (active S4.5/S5.0: base_sc - lh3 - obc_turn - 0.5*quant_sell)
    d45 = pickle.load(open(W2A / "_cache/w2a_4to5_data.pkl", "rb"))
    df45 = d45["df_all"]
    sc45_0 = (df45["base_sc"] - df45["f45_lhb_lh3"] - df45["f45_left_obc_turn"] - 0.5 * df45["f45_lhb_quant_sell"]).to_numpy(float)
    ev45 = s1.eval_4to5_variant(d45, s42, sc45_0, 114.0)
    rows.append(_ev_row("s_4to5", "00_BASE", "BASE", ev45, cal_arr, c300_arr, None))
    for col in d45["atom_cols"]:
        if col in ("f45_lhb_lh3", "f45_left_obc_turn"):
            continue
        w_sub = 0.5 * df45[col].to_numpy(float) if col == "f45_lhb_quant_sell" else df45[col].to_numpy(float)
        ev = s1.eval_4to5_variant(d45, s42, sc45_0 - w_sub, 114.0)
        rows.append(_ev_row("s_4to5", f"DROP_{col}", "ATOM", ev, cal_arr, c300_arr, ev45["_picked"]))

    pd.DataFrame(rows).to_csv(CUR / "_part_10cm.csv", index=False)
    print(f"[Step2a 10cm DONE in {time.time()-t0:.1f}s] rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()

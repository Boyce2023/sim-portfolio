#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_shigh.py — Active S4.5/S5.0 LOO atomic factor ablation for s_high (22 factors + sweet)."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parents[2]
W2C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
W1C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
S42L = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
S41 = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
for _p in (CUR, W2C, HD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _step2_helper as sh  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
from step1_shigh_ablation import FACTORS_22, compute_factor_breakdown  # noqa: E402


def main() -> None:
    t0 = time.time()
    hv = pickle.load(open(W2C / "_cache/shigh_119_sim.pkl", "rb")).copy()
    hv["sig_date"] = hv["sig_date" if "sig_date" in hv.columns else "d1"].astype(str).str[:10]
    hv["buy_date"] = hv["buy_date"].astype(str).str[:10]
    hv["code6"] = hv["code6" if "code6" in hv.columns else "code"].astype(str).str.zfill(6)
    hv_ok = hv[hv["sim_ok"].astype(bool)].copy().reset_index(drop=True)
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    cal_arr = np.array(cal_5y, dtype="<U10")
    hs_map, _, _ = w2c.hdc.load_hs300_nav()

    veto0 = ((hv_ok["op2"] > 0.045) | (hv_ok["op2"] < -0.065) | hv_ok["s_reg"].fillna(False).astype(bool) | hv_ok["tox"].fillna(False).astype(bool)
             | (hv_ok["ex_reg5"].fillna(0) >= 2) | (hv_ok["lh1"].fillna(0) >= 3) | hv_ok["us_drop_veto"].fillna(False).astype(bool)
             | hv_ok["early_launch_veto"].fillna(False).astype(bool) | (hv_ok["d1_to"].fillna(0.0) > 35.0)
             | hv_ok["zdjk_active"].fillna(False).astype(bool) | (hv_ok["reg_letter_10d"].fillna(0) > 0)
             | (hv_ok["space_10d100_t1"].fillna(100.0) <= 0.0) | (hv_ok["space_30d200_t1"].fillna(200.0) <= 18.0)).to_numpy(bool)
    sc0 = hv_ok["base_v51"].to_numpy(float)
    in_pion = hv_ok["in_pion_sweet"].fillna(False).to_numpy(bool)
    sh_bd = pd.DataFrame([compute_factor_breakdown(r) for _, r in hv_ok.iterrows()], index=hv_ok.index)

    def _run_sh(sc_vec: np.ndarray, sweet: float = 6.0):
        sc_f = np.where((sc_vec >= 88.0) & in_pion, sc_vec + sweet, sc_vec)
        sel = hv_ok[(~veto0) & (sc_vec >= 88.0)].copy()
        sel["score"] = sc_f[(~veto0) & (sc_vec >= 88.0)]
        sel["sid"] = "s_high"
        _, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=True)
        return r80

    rb = _run_sh(sc0, 6.0)
    rows = [sh.eval_factor_variant("s_high", "00_BASE", "BASE", rb["tdf"], rb["dr"], cal_arr, rb["c300"], None, "buy_date", "code6", "net_ret", "exit_date")]
    for fc in FACTORS_22:
        r = _run_sh(sc0 - sh_bd[fc].to_numpy(float), 6.0)
        rows.append(sh.eval_factor_variant("s_high", f"DROP_{fc}", "ATOM", r["tdf"], r["dr"], cal_arr, r["c300"], rb["tdf"], "buy_date", "code6", "net_ret", "exit_date"))
    r_sw = _run_sh(sc0, 0.0)
    rows.append(sh.eval_factor_variant("s_high", "DROP_sweet_bonus", "ATOM", r_sw["tdf"], r_sw["dr"], cal_arr, r_sw["c300"], rb["tdf"], "buy_date", "code6", "net_ret", "exit_date"))

    pd.DataFrame(rows).to_csv(CUR / "_part_shigh.csv", index=False)
    print(f"[Step2b s_high DONE in {time.time()-t0:.1f}s] rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()

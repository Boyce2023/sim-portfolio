#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_all8_factor_audit_3m.py — Audit all active S6.2 scoring factors in recent 2-3M."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules

OUT = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RAW = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache"
S62 = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217"

from _factor_audit_lib import audit_strategy_factors

# S6.2 dropped dead 3to4 factors (exclude from active audit!)
DROPPED_3TO4 = {"f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3"}


def main() -> None:
    t0 = time.time()
    strat_rows, fac_rows = [], []

    # 1. s_1to2
    d12 = pickle.load(open(RAW / "raw_1to2.pkl", "rb"))
    fc12 = [c for c in d12.columns if c.startswith("f_")]
    sr, fr = audit_strategy_factors("s_1to2", d12, "dt", "net_ret_080", "s45_score", "thr_vec", fc12)
    strat_rows.append(sr); fac_rows.extend(fr)

    # 2. s_2to3 (apply open_pct <= 0.025 active S6.2 hard gate & also check full pool!)
    d23 = pickle.load(open(RAW / "raw_2to3.pkl", "rb"))
    fc23 = [c for c in d23.columns if c.startswith("f_")]
    d23_gate = d23[d23["open_pct"].between(-0.065, 0.025)].copy()
    sr, fr = audit_strategy_factors("s_2to3", d23_gate, "dt", "net_ret_080", "s45_score", 90.0, fc23)
    strat_rows.append(sr); fac_rows.extend(fr)

    # 3. s_3to4 (buyable pool, active S6.2 factors only)
    d34 = pickle.load(open(S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_3to4_full_pool.pkl", "rb"))
    d34 = d34[d34["can_buy"].fillna(False).to_numpy(bool)].copy()
    fc34 = [c for c in d34.columns if c.startswith("f_") and c not in DROPPED_3TO4 and c != "f_U01_pos20"]
    sr, fr = audit_strategy_factors("s_3to4", d34, "dt", "net_ret_080", "sc_s45", 90.0, fc34)
    strat_rows.append(sr); fac_rows.extend(fr)

    # 4. s_4to5 (buyable pool)
    d45 = pickle.load(open(S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_4to5_full_pool.pkl", "rb"))
    d45 = d45[d45["can_buy"].fillna(False).to_numpy(bool)].copy()
    fc45 = [c for c in d45.columns if c.startswith("f45_") and c != "f45_lhb_quant_sell"]
    sr, fr = audit_strategy_factors("s_4to5", d45, "dt", "net_ret_080", "sc_s45", 114.0, fc45)
    strat_rows.append(sr); fac_rows.extend(fr)

    # 5. s_high
    dhi = pickle.load(open(S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_shigh_full_pool.pkl", "rb"))
    dhi = dhi[dhi["sim_ok"].fillna(False).to_numpy(bool)].copy()
    fchi = [c for c in dhi.columns if c.startswith("f_")]
    sr, fr = audit_strategy_factors("s_high", dhi, "buy_date", "net_ret_080", "score_v231", 88.0, fchi)
    strat_rows.append(sr); fac_rows.extend(fr)

    # 6-8. 20cm L1, L2, L4 (active gates)
    l1 = pd.read_parquet(S62 / "w8_factor_prune_20cm/_cache/l1_5y_pool.parquet")
    l1 = l1[l1["gates_active"].fillna(False).to_numpy(bool)].copy()
    fc_l1 = ["a_op", "a_sr", "a_zt60", "a_yz20", "b_demine", "b_d10st", "b_d10op", "b_pcnt", "b_pr1", "b_op", "b_amt", "k_mon_pts", "d_p1", "d_p2_siph"]
    sr, fr = audit_strategy_factors("s_20cm_l1_lowopen", l1, "buy_date", "net_ret", "score", 70.0, fc_l1)
    strat_rows.append(sr); fac_rows.extend(fr)

    l2 = pd.read_parquet(S62 / "w8_factor_prune_20cm/_cache/l2_5y_pool.parquet")
    l2 = l2[l2["gates_active"].fillna(False).to_numpy(bool)].copy()
    fc_l2 = ["sc_b_kpl_mon", "sc_b_kpl_spb", "sc_b_air", "sc_c_micro", "sc_c_op", "sc_d_old", "sc_d_core", "sc_d_inst", "sc_d_zsxq", "d_p1", "d_p2", "d_p3a", "d_quad1", "d_nolead"]
    sr, fr = audit_strategy_factors("s_20cm_l2_inst", l2, "buy_date", "net_ret", "score", 70.0, fc_l2)
    strat_rows.append(sr); fac_rows.extend(fr)

    l4 = pd.read_parquet(S62 / "w8_factor_prune_20cm/_cache/l4_5y_pool.parquet")
    l4 = l4[l4["gates_active"].fillna(False).to_numpy(bool)].copy()
    fc_l4 = ["f_op", "f_rfm", "f_dist3", "f_zt60", "f_sr_s45", "f_inst", "f_m10", "f_yz20_s45", "f_mon", "p1_d", "b1_250", "b1_pen", "b2_trad", "delta_e02_s5"]
    sr, fr = audit_strategy_factors("s_20cm_l4_v11", l4, "buy_date", "net_ret", "score", 70.0, fc_l4)
    strat_rows.append(sr); fac_rows.extend(fr)

    pd.DataFrame(strat_rows).to_csv(OUT / "strategy_score_health_3m.csv", index=False)
    fdf = pd.DataFrame(fac_rows)
    fdf.to_csv(OUT / "all8_factors_audit_3m.csv", index=False)
    print(f"Done step2 in {time.time()-t0:.1f}s | strats={len(strat_rows)} | total_factors={len(fdf)}")
    print("Verdict counts:", fdf["verdict"].value_counts().to_dict())


if __name__ == "__main__":
    main()

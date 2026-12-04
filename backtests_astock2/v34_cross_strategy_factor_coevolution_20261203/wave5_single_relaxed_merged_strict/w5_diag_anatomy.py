#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_diag_anatomy.py — Strict IS+VAL Trade Anatomy & Atomic Term Merged Impact Audit."""
from __future__ import annotations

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
import w5_r1_to_r4_explore as r14  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402

CACHE_DIR = W5_DIR / "_cache"
VAL_HI = "2025-06-30"


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w5_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = sim_e.gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_2a_t, 1.0)
    _, dfs["S3"]["sc_w3b_sec"] = r19.score_s3_w3b(dfs["S3"], s3_2a_t, 1.0)
    dfs["S4"]["sc_orig_raw"] = sim_e.gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    base_sc = {"S1": "sc_orig", "S2": "sc_2b", "S3": "sc_orig", "S4": "sc_2b"}
    base_tie: dict[str, str | None] = {"S1": None, "S2": None, "S3": None, "S4": None}
    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}

    p1 = r14.eval_merged_isval_all4(hub, siphon, tags, dfs, base_sc, base_tie, holds0)
    tr = p1["res0"]["trades"]

    # 1. Inspect P1 trades joined with Table 2 + Table 1 context
    diag_cols = [
        "date", "ticker", "t2_q1q2_nobrk", "t2_bsub_q3", "t2_any_q3_pure", "t2_any_brk",
        "t2_bsub_trans_q1_q34", "t2_bsub_ir_z60", "t2_sw2_other_top1_r1", "t2_bsub_ex10_prior",
        "t2_scis_t4", "t2_bsub_bcn08", "t2_bsub_reg5d", "t2_sw2_sp2",
        "t1_dist_ma20", "t1_dist_ma60", "t1_turn_pct", "t1_lhb_lasa_buy_pct", "t1_lhb_inst_net_yi",
    ]
    print("=== P1 S3 TRADES IN IS+VAL WITH T2/T1 CONTEXT ===")
    s3_tr = tr[tr["strat"] == "S3"].merge(dfs["S3"][[c for c in diag_cols if c in dfs["S3"].columns]], left_on=["signal_date", "ticker"], right_on=["date", "ticker"], how="left")
    for r in s3_tr.sort_values("ret").itertuples(index=False):
        print(f"  {r.entry_date} {r.code}({str(r.name)[:4]}) ret={r.ret_pct:+6.2f}% sc={r.score:5.1f} | q12nb={int(r.t2_q1q2_nobrk)} q3={int(r.t2_bsub_q3)} brk={int(r.t2_any_brk)} q1_34={int(r.t2_bsub_trans_q1_q34)} irz={r.t2_bsub_ir_z60:+.2f} top1={r.t2_sw2_other_top1_r1*100:.1f}% ex10={r.t2_bsub_ex10_prior*100:+.1f}% lasa={r.t1_lhb_lasa_buy_pct:.1f}% ma20={r.t1_dist_ma20*100:+.1f}%")

    print("\n=== P1 WORST 10 vs BEST 8 S2 TRADES IN IS+VAL ===")
    s2_tr = tr[tr["strat"] == "S2"].merge(dfs["S2"][[c for c in diag_cols if c in dfs["S2"].columns]], left_on=["signal_date", "ticker"], right_on=["date", "ticker"], how="left")
    for lbl, sub_df in [("WORST 10 S2", s2_tr.sort_values("ret").head(10)), ("BEST 8 S2", s2_tr.sort_values("ret", ascending=False).head(8))]:
        print(f"  --- {lbl} ---")
        for r in sub_df.itertuples(index=False):
            print(f"  {r.entry_date} {r.code}({str(r.name)[:4]}) ret={r.ret_pct:+6.2f}% sc={r.score:5.2f} | q12nb={int(r.t2_q1q2_nobrk)} brk={int(r.t2_any_brk)} q1_34={int(r.t2_bsub_trans_q1_q34)} top1={r.t2_sw2_other_top1_r1*100:.1f}% scis={r.t2_scis_t4:+.1f} bcn={int(r.t2_bsub_bcn08)} ma20={r.t1_dist_ma20*100:+.1f}% ma60={r.t1_dist_ma60*100:+.1f}% turn={r.t1_turn_pct:.1f}% lasa={r.t1_lhb_lasa_buy_pct:.1f}%")

    print("\n=== P1 S1 & S4 TRADES IN IS+VAL ===")
    for fam in ("S1", "S4"):
        ftr = tr[tr["strat"] == fam].merge(dfs[fam][[c for c in diag_cols if c in dfs[fam].columns]], left_on=["signal_date", "ticker"], right_on=["date", "ticker"], how="left")
        print(f"  --- {fam} ---")
        for r in ftr.sort_values("ret").itertuples(index=False):
            print(f"  {r.entry_date} {r.code}({str(r.name)[:4]}) ret={r.ret_pct:+6.2f}% sc={r.score:5.2f} | q12nb={int(r.t2_q1q2_nobrk)} q3p={int(r.t2_any_q3_pure)} brk={int(r.t2_any_brk)} reg={r.t2_bsub_reg5d:.1f} sp2={r.t2_sw2_sp2:+.2f} ex10={r.t2_bsub_ex10_prior*100:+.1f}% ma60={r.t1_dist_ma60*100:+.1f}%")

    # 2. Atomic Single-Term Merged Impact Screening (IS+VAL + all4!)
    print("\n=== ATOMIC SINGLE-TERM MERGED SCREENING ON S3_ORIG (BASE P1: IS=4.783 VAL=5.392 Comb=25.79 CombMin=12.22 CombMed=14.46) ===")
    s3_atomic = [
        ("S3_DM_q3_bsub", [{"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0}]),
        ("S3_DM_q3_pure", [{"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.2, "fill": 0.0}]),
        ("S3_DM_any_brk", [{"col": "t2_any_brk", "kind": "bin_neg", "w": 2.2, "fill": 0.0}]),
        ("S3_DM_bsub_brk", [{"col": "t2_bsub_brk", "kind": "bin_neg", "w": 2.2, "fill": 0.0}]),
        ("S3_DM_q1_q34", [{"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 2.0, "fill": 0.0}]),
        ("S3_DM_ir_z60", [{"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.6, "hi": 2.4, "w": 1.8, "fill": 0.0}]),
        ("S3_DM_t1_info", [{"col": "t2_bsub_t1", "kind": "ramp_neg", "lo": 45.0, "hi": 80.0, "w": 2.0, "fill": 20.0}]),
        ("S3_DM_other_top1", [{"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.045, "hi": 0.10, "w": 1.8, "fill": 0.03}]),
        ("S3_DM_ex10", [{"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.03, "hi": 0.14, "w": 1.8, "fill": 0.0}]),
        ("S3_DM_yizi", [{"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 44.0, "w": 2.2, "fill": 10.0}]),
        ("S3_DM_dist_ma20", [{"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.04, "hi": 0.02, "w": 2.0, "fill": 0.05}]),
        ("S3_DM_lasa_neg", [{"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 30.0, "w": 1.6, "fill": 0.0}]),
        ("S3_DM_NoLasa_4T", [
            {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.6, "fill": 0.0},
            {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.6, "hi": 2.4, "w": 1.4, "fill": 0.0},
        ]),
        ("S3_DM_NoLasa_5T", [
            {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.6, "fill": 0.0},
            {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.6, "hi": 2.4, "w": 1.4, "fill": 0.0},
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.045, "hi": 0.10, "w": 1.4, "fill": 0.03},
        ]),
    ]
    for nm, tms in s3_atomic:
        dfs["S3"]["w5sc_at"] = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", tms, 1.0)
        ev = r14.eval_merged_isval_all4(hub, siphon, tags, dfs, {**base_sc, "S3": "w5sc_at"}, base_tie, holds0)
        print(f"  {nm:20s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f})")

    print("\n=== ATOMIC SINGLE-TERM MERGED SCREENING ON S2_2B ===")
    s2_atomic = [
        ("S2_DM_dist_ma60", [{"col": "t1_dist_ma60", "kind": "ramp_neg", "lo": 0.25, "hi": 0.65, "w": 0.5, "fill": 0.0}]),
        ("S2_DM_turn20m", [{"col": "t1_turn_20d_mean", "kind": "ramp_neg", "lo": 10.0, "hi": 24.0, "w": 0.5, "fill": 5.0}]),
        ("S2_DM_real_turn", [{"col": "d1_real_turn", "kind": "ramp_neg", "lo": 22.0, "hi": 45.0, "w": 0.5, "fill": 10.0}]),
        ("S2_DM_other_top1", [{"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.05, "hi": 0.10, "w": 0.5, "fill": 0.03}]),
        ("S2_DM_any_brk", [{"col": "t2_any_brk", "kind": "bin_neg", "w": 0.5, "fill": 0.0}]),
        ("S2_DM_q1_q34", [{"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.6, "fill": 0.0}]),
        ("S2_DM_ext_yizi", [{"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.001, "hi": 0.003, "w": 0.5, "fill": 0.0003}]),
        ("S2_DM_dist_ma20_neg", [{"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.05, "hi": 0.0, "w": 0.6, "fill": 0.02}]),
        ("S2_ZM_hr30", [{"col": "d2_hr30_t", "kind": "ramp_pos", "lo": 1.35, "hi": 1.85, "w": 0.5, "fill": 1.6}]),
        ("S2_ZM_inst_net", [{"col": "t1_lhb_inst_net_yi", "kind": "ramp_pos", "lo": -0.1, "hi": 0.6, "w": 0.5, "fill": 0.0}]),
        ("S2_ZM_bcn08", [{"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.5, "fill": 0.0}]),
        ("S2_ZM_scis_t4", [{"col": "t2_scis_t4", "kind": "pwl", "kx": [-25.0, 0.0, 20.0], "ky": [-0.3, 0.0, 0.4], "fill": 0.0, "w": 1.0}]),
    ]
    for nm, tms in s2_atomic:
        if "_DM_" in nm:
            dfs["S2"]["w5sc_at"] = sim_e.apply_pure_demine(dfs["S2"], "sc_2b", tms, 1.0)
        else:
            mu = sim_e.compute_frozen_is_mean(dfs["S2"], "sc_2b", 91.0, tms, "S2")
            dfs["S2"]["w5sc_at"] = sim_e.apply_zero_mean_centered(dfs["S2"], "sc_2b", tms, mu, 1.0, cap=0.8)
        ev = r14.eval_merged_isval_all4(hub, siphon, tags, dfs, {**base_sc, "S2": "w5sc_at"}, base_tie, holds0)
        print(f"  {nm:20s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f})")

    print(f"\n[Anatomy Done] elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

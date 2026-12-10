#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Layer-2 L5.1 hard entry-qualification cliffs + near-miss edge samples + Soft Slope vs Hard Cliff."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_boundary_continuity_20261210"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
from audit_layer1_decision_boundaries import compute_true_avm_pair, slice_stats, run_referee  # noqa: E402


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    end_date = "2026-12-02"
    px = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, end_date, m2_daily=m2, m3_mat=m3)
    l50 = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")
    avm_c, avm_p = compute_true_avm_pair(df, px)
    br = l50["br"]
    sc_l50 = l50["sc"].copy()
    v1d_m = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((sc_l50 >= 95.0) & v1d_m, -1e9, sc_l50)

    d = df["date"].astype(str).to_numpy()
    ex924 = ~((d >= "2024-09-24") & (d <= "2024-10-08"))
    w_dv = (d >= "2021-01-01") & (d <= "2025-12-31") & ex924
    w_26 = (d >= "2026-01-01") & (d <= "2026-12-02")
    buy_ok = (
        (df["buyable_t1o"].fillna(0).to_numpy() == 1)
        & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0)
        & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
        & (df["t1_open_gap_pct"].fillna(99).to_numpy() >= -2.0)
        & (df["t1_open_gap_pct"].fillna(99).to_numpy() <= 4.5)
    )
    r10 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    r15 = df["fwd_l41exit_15d_net30"].to_numpy(np.float64) * 100.0
    r20 = df["fwd_l41exit_20d_net30"].to_numpy(np.float64) * 100.0
    mae10 = df["fwd_mae_10d"].to_numpy(np.float64) * 100.0

    # Extract raw columns needed for exact branch formulas
    ret = df["ret1"].to_numpy(np.float64)
    r20v = df["ret20"].to_numpy(np.float64)
    r60v = df["ret60"].to_numpy(np.float64)
    dma20 = df["dist_ma20"].to_numpy(np.float64)
    dma60 = df["dist_ma60"].to_numpy(np.float64)
    pos60 = df["pos60"].to_numpy(np.float64)
    dd20 = df["dd20"].to_numpy(np.float64)
    hr30 = df["hr30"].to_numpy(np.float64)
    b180 = df["brk_180d"].to_numpy(np.float64)
    is_zt = df["is_zt"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].to_numpy(np.float64)
    rturn = df["real_turn"].to_numpy(np.float64)
    ma_bull = df["ma_bull"].to_numpy(np.float64)
    ma20_60 = df["ma20_gt_ma60"].to_numpy(np.float64)
    sw2_r20 = df["sw2_r20"].to_numpy(np.float64)
    sw2_dd120 = df["sw2_dd120"].to_numpy(np.float64)
    rk1 = df["intra_sw2_rk_r1"].to_numpy(np.float64)
    rk20 = df["intra_sw2_rk_r20"].to_numpy(np.float64)
    inst1 = df["lhb_inst_1d"].to_numpy(np.float64)
    inst10 = df["lhb_inst_10d"].to_numpy(np.float64)
    fc = df["fund_cnt"].to_numpy(np.float64)
    ew_r5 = df["ew_r5"].to_numpy(np.float64)
    ew_dd20 = df["ew_dd20"].to_numpy(np.float64)
    c3_dd120 = df["c3_dd120"].to_numpy(np.float64)
    mkt_dd = np.minimum(ew_dd20, c3_dd120 * 0.6)
    mkt_zt20 = df["mkt_zt20_cnt"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].to_numpy(np.float64)
    climax = df["climax_mine"].to_numpy(np.float64)
    pol_dom = df["pol_dom_5d"].to_numpy(np.float64)
    mshk = df["pol_macro_shock"].to_numpy(np.float64)
    pol_crk = df["pol_crack_5d"].to_numpy(np.float64)
    pol_res10 = df["pol_rescue_10d"].to_numpy(np.float64)
    pol_liq5 = df["pol_liq_5d"].to_numpy(np.float64)
    ucid = df["us_cid"].to_numpy(np.float64)
    usc20 = df["us_scissor_20d"].to_numpy(np.float64)
    usc60 = df["us_scissor_60d"].to_numpy(np.float64)
    uex20 = df["us_chain_ex20"].to_numpy(np.float64)
    ur1 = df["us_r1"].to_numpy(np.float64)
    t4 = df["t2_dual_t4"].to_numpy(np.float64)
    sp2 = df["t2_bsub_sp2"].to_numpy(np.float64)
    ext_zt = df["t2_bsub_ext_zt_sh"].to_numpy(np.float64)
    brk = df["t2_any_brk"].to_numpy(np.float64)
    m_safe = (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0)
    safe_l48 = m_safe & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = _pwl(lasa, [0, 7, 14, 24, 40], [0, 0, -5, -15, -26]) + _pwl(lasa5, [0, 12, 22, 35], [0, 0, -3, -8]) + climax * -9.0 + brk * -3.5 + _pwl(pol_crk, [0, 1, 3], [0, -3, -7])
    inst_b = _pwl(inst1, [0, 0.02, 0.06, 0.12], [0, 4, 9, 14]) + _pwl(inst10, [0, 0.05, 0.15, 0.30], [0, 3, 6, 9])

    f_pol = _pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10, 22, 34, 42]) + _pwl(pol_liq5, [0, 1, 2], [0, 10, 16]) + _pwl(pol_res10, [0, 1, 3], [0, 8, 15]) + _pwl(pol_dom, [0, 1, 3], [0, 3, 6]) + _pwl(-c3_dd120, [0.03, 0.08, 0.16], [5, 16, 24]) + _pwl(-sw2_dd120, [0.04, 0.12, 0.25], [2, 8, 14]) + _pwl(pos60, [0.05, 0.30, 0.58], [16, 9, 0]) + _pwl(fc, [8, 30, 90], [5, 11, 17]) + is20 * 10.0 + _pwl(rturn, [3, 10, 18], [4, 0, -6]) + inst_b * 0.5 + demine - 22.0
    f_us = _pwl(usc60, [0.05, 0.18, 0.35], [4, 18, 30]) + _pwl(usc20, [0.05, 0.14, 0.25], [4, 14, 22]) + _pwl(uex20, [0.05, 0.11, 0.20], [6, 15, 22]) + _pwl(sp2, [0.05, 0.25, 0.50], [0, 8, 14]) + _pwl(-c3_dd120, [0, 0.08, 0.16], [0, 10, 18]) + _pwl(pos60, [0.10, 0.40, 0.70], [14, 7, 0]) + _pwl(rturn, [3, 10, 22], [6, 0, -8]) + is20 * 10 + inst_b * 0.5 + demine - 10.0
    f_sg = _pwl(b180, [0.88, 0.95, 1.0], [4, 14, 22]) + _pwl(sw2_r20, [0.02, 0.08, 0.18], [6, 15, 22]) + _pwl(r20v, [0.18, 0.35, 0.60, 0.85], [10, 16, 12, 2]) + _pwl(dma60, [0.10, 0.28, 0.45, 0.65], [12, 12, 4, -8]) + _pwl(rturn, [4, 10, 17, 25], [10, 10, 0, -10]) + _pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 15]) + _pwl(t4, [20, 40, 60, 80], [-8, 2, 10, 16]) + _pwl(mkt_zt20, [4, 12, 24], [0, 4, 8]) + is20 * 15 + inst_b * 0.6 + demine
    f_pb = _pwl(abps, [4.2, 9, 18, 30], [8, 16, 14, 6]) + _pwl(avm20, [0.45, 0.72, 1.0, 1.15], [18, 14, 6, 0]) + _pwl(sw2_r20, [0.025, 0.10, 0.22], [6, 15, 20]) + _pwl(rturn, [3, 10, 18, 24], [8, 4, -4, -10]) + _pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14, 16, 8, 0]) + _pwl(-dd20, [0.05, 0.14, 0.24], [8, 15, 18]) + _pwl(ext_zt, [0, 0.04, 0.10], [0, 8, 14]) + _pwl(t4, [15, 40, 60, 80], [-10, 2, 10, 16]) + is20 * 16 + inst_b * 0.5 + demine - 12.0


    # Base eligibility masks (excluding each single tested cliff one-by-one!)
    pol_no_rk1 = safe_l48 & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0)) & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret >= 0.035) & (is_zt == 0) & (fc >= 8.0) & (rturn <= 18.0)
    pol_no_ret = safe_l48 & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0)) & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (is_zt == 0) & (fc >= 8.0) & (rturn <= 18.0) & (rk1 >= 0.88 - 1e-6)
    pol_no_pos = safe_l48 & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0)) & (mkt_dd <= -0.025) & (ret >= 0.035) & (is_zt == 0) & (fc >= 8.0) & (rturn <= 18.0) & (rk1 >= 0.88 - 1e-6)

    sg_base = safe_l48 & (abps >= 4.5) & (ma_bull == 1) & (b180 >= 0.88) & (r20v >= 0.18) & (r60v >= 0.25) & (sw2_r20 >= 0.02) & (ret >= 0.04) & (ret <= 0.165) & (is_zt == 0) & (avm20 >= 1.10) & (dma60 <= 0.65) & (fc >= 4.0)
    sg_no_rt = sg_base & (rk20 >= 0.90) & (rk1 >= 0.84) & (r20v <= 0.85) & (avm20 <= 2.80)
    sg_no_avm = sg_base & (rk20 >= 0.90) & (rk1 >= 0.84) & (r20v <= 0.85) & (rturn <= 25.0)
    sg_no_r20 = sg_base & (rk20 >= 0.90) & (rk1 >= 0.84) & (avm20 <= 2.80) & (rturn <= 25.0)
    sg_no_rk20 = sg_base & (rk1 >= 0.84) & (r20v <= 0.85) & (avm20 <= 2.80) & (rturn <= 25.0)
    sg_no_rk1 = sg_base & (rk20 >= 0.90) & (r20v <= 0.85) & (avm20 <= 2.80) & (rturn <= 25.0)

    pb_base = safe_l48 & (abps >= 4.2) & (ma20_60 == 1) & (rk20 >= 0.88) & (hr30 >= 1.50) & (r60v >= 0.45) & (r20v >= 0.08) & (sw2_r20 >= 0.025) & (ret <= 0.045) & (ret >= -0.05) & (is_zt == 0) & (dma20 <= 0.20) & (avm20 >= 0.45) & (rturn <= 24.0) & (fc >= 5.0)
    pb_no_avm = pb_base & (dma20 >= -0.015)
    pb_no_dma = pb_base & (avm20 <= 1.15)

    us_base = safe_l48 & (abps >= 4.5) & (ucid >= 0) & ((usc20 >= 0.06) | (usc60 >= 0.12)) & (uex20 >= 0.05) & (ret >= 0.03) & (is_zt == 0) & (avm20 >= 1.15) & (rturn <= 22.0) & ((ew_r5 >= -0.002) | (ur1 >= 0.04))
    us_no_r20 = us_base & (rk1 >= 0.85)
    us_no_rk1 = us_base & (r20v <= 0.10)

    # Edge-sample tests: compare IN-BOUND vs NEAR-MISS (all) vs NEAR-MISS HIGH-SCORE (>=100)
    tests = [
        ("E01_POL_rk1", pol_no_rk1, rk1 >= 0.88 - 1e-6, (rk1 >= 0.80) & (rk1 < 0.88 - 1e-6), f_pol, r15),
        ("E02_POL_ret", pol_no_ret, ret >= 0.035, (ret >= 0.020) & (ret < 0.035), f_pol, r15),
        ("E03_POL_pos60", pol_no_pos, pos60 <= 0.58, (pos60 > 0.58) & (pos60 <= 0.72), f_pol, r15),
        ("E04_SG_rturn", sg_no_rt, rturn <= 25.0, (rturn > 25.0) & (rturn <= 35.0), f_sg, r10),
        ("E05_SG_avm20", sg_no_avm, avm20 <= 2.80, (avm20 > 2.80) & (avm20 <= 4.00), f_sg, r10),
        ("E06_SG_r20", sg_no_r20, r20v <= 0.85, (r20v > 0.85) & (r20v <= 1.25), f_sg, r10),
        ("E07_SG_rk20", sg_no_rk20, rk20 >= 0.90, (rk20 >= 0.82) & (rk20 < 0.90), f_sg, r10),
        ("E08_SG_rk1", sg_no_rk1, rk1 >= 0.84, (rk1 >= 0.75) & (rk1 < 0.84), f_sg, r10),
        ("E09_PB_avm20", pb_no_avm, avm20 <= 1.15, (avm20 > 1.15) & (avm20 <= 1.50), f_pb, r10),
        ("E10_PB_dma20", pb_no_dma, dma20 >= -0.015, (dma20 >= -0.05) & (dma20 < -0.015), f_pb, r10),
        ("E11_US_r20", us_no_r20, r20v <= 0.10, (r20v > 0.10) & (r20v <= 0.20), f_us, r20),
        ("E12_US_rk1", us_no_rk1, rk1 >= 0.85, (rk1 >= 0.75) & (rk1 < 0.85), f_us, r20),
    ]

    edge_rows = []
    for nm, elig_wo, m_in, m_edge, f_sc, r_arr in tests:
        for grp, gm in [
            ("IN_BOUND(>=95)", elig_wo & m_in & (f_sc >= 95.0) & buy_ok),
            ("EDGE_ALL(>=95)", elig_wo & m_edge & (f_sc >= 95.0) & buy_ok),
            ("EDGE_HI(>=100)", elig_wo & m_edge & (f_sc >= 100.0) & buy_ok),
        ]:
            sd = slice_stats(r_arr, mae10, gm & w_dv)
            s26 = slice_stats(r_arr, mae10, gm & w_26)
            edge_rows.append({
                "Cliff": nm, "Group": grp,
                "DEV_n": sd["n"], "DEV_mean": sd["mean"], "DEV_med": sd["med"], "DEV_WR": sd["wr"],
                "DEV_PL": sd["pl"], "DEV_MAE": sd["mae"], "O26_n": s26["n"], "O26_mean": s26["mean"], "O26_WR": s26["wr"],
            })

    edf = pd.DataFrame(edge_rows)
    edf.to_csv(OUT_DIR / "layer2_entry_edge_samples.csv", index=False)
    print("=== PART A: LAYER-2 ENTRY-CLIFF EDGE SAMPLES (ONLY-ONE-CLIFF-MISSED) ===")
    print(edf.to_string(index=False))

    # === PART B: Referee Showdown on Promising Soft Entry Slopes (only injecting into L5.1 when base < 95!) ===
    ref_rows = []
    r_base, p5_ref = run_referee(df, px, l50, "L5.1_HARD_BASE", sc_l51, p5_ref=None)
    ref_rows.append(r_base)

    # Test soft-slope entry rescue for key cliffs (penalizing breach proportionally so ONLY high-score >100 edge crosses 95!)
    soft_specs = [
        ("S_E01_POL_rk1_soft", pol_no_rk1 & (rk1 >= 0.80) & (rk1 < 0.88 - 1e-6), f_pol - (0.88 - rk1) * 100.0, 15, 3),
        ("S_E02_POL_ret_soft", pol_no_ret & (ret >= 0.020) & (ret < 0.035), f_pol - (0.035 - ret) * 500.0, 15, 3),
        ("S_E03_POL_pos_soft", pol_no_pos & (pos60 > 0.58) & (pos60 <= 0.70), f_pol - (pos60 - 0.58) * 80.0, 15, 3),
        ("S_E04_SG_rt_soft", sg_no_rt & (rturn > 25.0) & (rturn <= 33.0), f_sg - (rturn - 25.0) * 1.2, 10, 1),
        ("S_E07_SG_rk20_soft", sg_no_rk20 & (rk20 >= 0.84) & (rk20 < 0.90), f_sg - (0.90 - rk20) * 120.0, 10, 1),
        ("S_E09_PB_avm_soft", pb_no_avm & (avm20 > 1.15) & (avm20 <= 1.40), f_pb - (avm20 - 1.15) * 35.0, 10, 1),
        ("S_E10_PB_dma_soft", pb_no_dma & (dma20 >= -0.04) & (dma20 < -0.015), f_pb - (-0.015 - dma20) * 300.0, 10, 1),
        ("S_E11_US_r20_soft", us_no_r20 & (r20v > 0.10) & (r20v <= 0.18), f_us - (r20v - 0.10) * 100.0, 20, 1),
    ]
    for nm, m_edge, sc_edge, hd_v, tr_v in soft_specs:
        sc_m = sc_l51.copy()
        hd_m = l50["hd"].copy()
        tr_m = l50["tr"].copy()
        # Only rescue where not already passed and not blocked by L5.1 VOL1D
        v1d_e = (hd_v != 15) & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
        m_add = m_edge & (sc_l51 < 95.0) & (sc_edge >= 95.0) & (~v1d_e)
        sc_m[m_add] = sc_edge[m_add]
        hd_m[m_add] = hd_v
        tr_m[m_add] = tr_v
        tmp_base = {**l50, "hd": hd_m, "tr": tr_m}
        row, _ = run_referee(df, px, tmp_base, nm, sc_m, p5_ref=p5_ref)
        ref_rows.append(row)

    rdf = pd.DataFrame(ref_rows)
    rdf.to_csv(OUT_DIR / "layer2_referee_showdown.csv", index=False)
    print("\n=== PART B: LAYER-2 SOFT ENTRY SLOPE REFEREE SHOWDOWN ===")
    print(rdf.to_string(index=False))
    print(f"\nLayer-2 done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

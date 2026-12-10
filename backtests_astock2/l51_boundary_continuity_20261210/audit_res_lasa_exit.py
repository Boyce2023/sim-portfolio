#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit B08 res_gate (92.0 vs soft ramp 89..92), B11 LASA>16 true edges, and verify 2026 B01 gap diff."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_boundary_continuity_20261210"
for _p in (str(L50_DIR), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref, stage4_l50_modules as s4a  # noqa: E402
from extras_helpers import compute_true_avm_pair, reconstruct_l51_components, run_referee, slice_stats  # noqa: E402

def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = ref._get_px("2026-12-09")
    m2, m3 = s4a.build_m2_seesaw_pit(px, "2026-12-09"), s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, "2026-12-02", m2_daily=m2, m3_mat=m3)
    l50 = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")
    c = reconstruct_l51_components(df, bun, m3, px)
    br, sc_l50 = l50["br"], l50["sc"].copy()
    v1d_m = (br != "POL") & np.isfinite(c["avm_p"]) & (c["avm_p"] < 1.5) & (c["avm_c"] >= 1.8)
    sc_l51 = np.where((sc_l50 >= 95.0) & v1d_m, -1e9, sc_l50)

    d = df["date"].astype(str).to_numpy()
    ex924 = ~((d >= "2024-09-24") & (d <= "2024-10-08"))
    w_dv, w_26 = (d >= "2021-01-01") & (d <= "2025-12-31") & ex924, (d >= "2026-01-01") & (d <= "2026-12-02")
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_gap = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0) & (gap >= -2.0) & (gap <= 4.5)

    # 1) Check 2026 dates where gap in (3.5, 4.5] and sc_l51 >= 95 (why did EW_26 move 2.30 -> 2.29?)
    m26g = w_26 & (sc_l51 >= 95.0) & (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (gap > 3.5) & (gap <= 4.5)
    print("=== 2026 sc_l51>=95 with gap in (3.5, 4.5] ===")
    for r in df.loc[m26g, ["date", "code6", "name", "t1_open_gap_pct", "fwd_l41exit_10d_net30", "fwd_l41exit_15d_net30"]].itertuples(index=False):
        print(f"  {r.date} {r.code6} {r.name} gap={r.t1_open_gap_pct:.2f}% r10={r.fwd_l41exit_10d_net30*100:.2f}% r15={r.fwd_l41exit_15d_net30*100:.2f}%")

    # 2) B11 LASA > 16% check (stocks blocked ONLY by lasa>16 while not meeting big-inst exemption)
    lasa = c["lasa"]
    m_lasa_blk = c["m_safe"] & (~c["safe_l48"]) & (lasa > 16.0) & (lasa <= 30.0) & buy_gap
    r10 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    r15 = df["fwd_l41exit_15d_net30"].to_numpy(np.float64) * 100.0
    mae10 = df["fwd_mae_10d"].to_numpy(np.float64) * 100.0
    # Check POL/SG/PB/US rows that would pass >= 95 if lasa<=30 were allowed (still paying demine -5..-19!)
    ret1, r20, r60, rk1, rk20 = df["ret1"].to_numpy(np.float64), df["ret20"].to_numpy(np.float64), df["ret60"].to_numpy(np.float64), df["intra_sw2_rk_r1"].to_numpy(np.float64), df["intra_sw2_rk_r20"].to_numpy(np.float64)
    pol_lasa = m_lasa_blk & (c["abps"] >= 2.0) & ((df["pol_macro_shock"].to_numpy(np.float64) >= 0.25) | (c["pol_liq5"] >= 1.0) | (c["pol_res10"] >= 1.0)) & (np.minimum(c["ew_dd20"], df["c3_dd120"].to_numpy(np.float64)*0.6) <= -0.025) & (df["pos60"].to_numpy(np.float64) <= 0.58) & (ret1 >= 0.035) & (df["is_zt"].to_numpy(np.float64) == 0) & (c["fc"] >= 8.0) & (df["real_turn"].to_numpy(np.float64) <= 18.0) & (rk1 >= 0.88 - 1e-6)
    sc_pol_l = np.where(pol_lasa, s4a._pwl(df["pol_macro_shock"].to_numpy(np.float64), [0.2,0.5,1.0,1.8], [10,22,34,42]) + s4a._pwl(c["pol_liq5"], [0,1,2], [0,10,16]) + s4a._pwl(c["pol_res10"], [0,1,3], [0,8,15]) + s4a._pwl(df["pol_dom_5d"].to_numpy(np.float64), [0,1,3], [0,3,6]) + s4a._pwl(-df["c3_dd120"].to_numpy(np.float64), [0.03,0.08,0.16], [5,16,24]) + s4a._pwl(-df["sw2_dd120"].to_numpy(np.float64), [0.04,0.12,0.25], [2,8,14]) + s4a._pwl(df["pos60"].to_numpy(np.float64), [0.05,0.30,0.58], [16,9,0]) + s4a._pwl(c["fc"], [8,30,90], [5,11,17]) + df["is_20cm"].to_numpy(np.float64)*10 + s4a._pwl(df["real_turn"].to_numpy(np.float64), [3,10,18], [4,0,-6]) + c["inst_b"]*0.5 + c["demine"] - 22.0, -1e9)
    sd_l, s26_l = slice_stats(r15, mae10, (sc_pol_l >= 95.0) & w_dv), slice_stats(r15, mae10, (sc_pol_l >= 95.0) & w_26)
    print(f"B11_LASA_16_30 (POL>=95 after demine): DEV n={sd_l['n']} mean={sd_l['mean']} WR={sd_l['wr']} | O26 n={s26_l['n']} mean={s26_l['mean']} WR={s26_l['wr']}")
    sd_la, s26_la = slice_stats(r15, mae10, pol_lasa & (sc_pol_l >= 85.0) & w_dv), slice_stats(r15, mae10, pol_lasa & (sc_pol_l >= 85.0) & w_26)
    print(f"B11_LASA_16_30 (POL>=85 after demine): DEV n={sd_la['n']} mean={sd_la['mean']} WR={sd_la['wr']} | O26 n={s26_la['n']} mean={s26_la['mean']} WR={s26_la['wr']}")

    # 3) B08 RES_GATE (92.0 hard vs 90/91/93/94 & soft ramp 89..92) via df["sc_l48"] pre-resonance approximation:
    # Check exact rows in [89, 92) that have rcnt >= 2 (would jump to >=95 if res_gate lowered to 89..91!)
    dim2 = ((c["t4"] >= 58.0) | (c["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = (c["b180"] >= 0.92).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((df["lhb_inst_1d"].to_numpy(np.float64) >= 0.02) | (df["lhb_inst_10d"].to_numpy(np.float64) >= 0.05) | (df["fund_yoy_log"].to_numpy(np.float64) >= 0.30))).astype(np.int16)
    rc_approx = dim2 + dim3 + dim4
    sc_u = bun["sc_l48_recon_unclamped"]
    m_rg = buy_gap & (sc_u >= 89.0) & (sc_u < 92.0) & (rc_approx >= 2)
    ret_br = np.where(br == "POL", r15, np.where(br == "US", df["fwd_l41exit_20d_net30"].to_numpy(np.float64)*100.0, r10))
    for lbl, lo, hi in [("89..90_rc>=2", 89, 90), ("90..91_rc>=2", 90, 91), ("91..92_rc>=2", 91, 92), ("92..95_in", 92, 95)]:
        ms = buy_gap & (sc_u >= lo) & (sc_u < hi) & (rc_approx >= 2)
        sd, s26 = slice_stats(ret_br, mae10, ms & w_dv), slice_stats(ret_br, mae10, ms & w_26)
        print(f"  B08_RES_GATE {lbl:14s}: DEV n={sd['n']:3d} mean={sd['mean']} med={sd['med']} WR={sd['wr']} PL={sd['pl']} | O26 n={s26['n']:2d} mean={s26['mean']} WR={s26['wr']}")
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

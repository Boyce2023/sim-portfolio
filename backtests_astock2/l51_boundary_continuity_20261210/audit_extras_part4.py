#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Extras Part 4: Fix B07 PB HN & B06 Microcap referee, plus B08 res_gate ramp, B09 M1, B10 PF7b, B11 LASA true edges."""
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

import l50_referee as ref, l50_referee_ext as rext, stage4_l50_modules as s4a  # noqa: E402
from extras_helpers import apply_npol_ge2, reconstruct_l51_components, run_referee, slice_stats  # noqa: E402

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
    r10, r15 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64)*100, df["fwd_l41exit_15d_net30"].to_numpy(np.float64)*100
    mae10 = df["fwd_mae_10d"].to_numpy(np.float64) * 100.0
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_gap = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0) & (gap >= -2.0) & (gap <= 4.5)

    # 1) B07 PB HN true referee (WITHOUT br=="PB" bug — check where PB pre-HN>=95 & hn>=10 had sc_l51<95!)
    pb_elig_m = c["sc_pb_raw"] > -1e8
    dim2 = ((c["t4"] >= 58.0) | (c["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((c["b180"] >= 0.92) | (c["sc_pb_raw"] >= 86.0)).astype(np.int16)
    dim4 = ((c["lasa"] <= 12.0) & ((df["lhb_inst_1d"].to_numpy(np.float64) >= 0.02) | (df["lhb_inst_10d"].to_numpy(np.float64) >= 0.05) | (df["fund_yoy_log"].to_numpy(np.float64) >= 0.30))).astype(np.int16)
    rc_pb = dim2 + dim3 + dim4
    sc_pb_n = c["sc_pb_raw"] + np.where((c["sc_pb_raw"] >= 92.0) & (rc_pb >= 3), 6.0, np.where((c["sc_pb_raw"] >= 92.0) & (rc_pb == 2), 3.0, 0.0))
    adj_f = np.where(c["b2_bad"] == 1, np.minimum(10*(c["fine_sub"]-0.5)*2, 0.0), 10*(c["fine_sub"]-0.5)*2)
    sc_pb_n = np.where(sc_pb_n >= 95.0, sc_pb_n + adj_f, sc_pb_n)
    sil = c["z_win"] & ((c["z_gap"] > 14.0) | (c["z_c30"] < 3.0))
    b30_o2 = (c["b_gap"] <= 30.0) | (c["b_orgs"] >= 2.0)
    pm_bon = np.where(c["pm_nh"] >= 2.0, 4.0, np.where(c["pm_nh"] >= 1.0, 2.5, 0.0))
    pb_dl = np.where(sil, -5.0, 0.0) + np.where(c["lhb_cnt60"] >= 1, 3.0, 0.0) + np.where(b30_o2, 3.0, 0.0) + np.where(c["b_cnt"] == 0, -3.0, 0.0) + pm_bon
    sc_pb_prehn = np.where(sc_pb_n >= 95.0, sc_pb_n + pb_dl, sc_pb_n)
    sc_pb_prehn = np.where(c["z_win"] & (sc_pb_prehn >= 95.0) & (c["z_c30"] > 25.0), sc_pb_prehn + 2.0, sc_pb_prehn)
    sc_pb_prehn = np.where((sc_pb_prehn >= 95.0) & np.isfinite(c["avm_p"]) & (c["avm_p"] < 1.5) & (c["avm_c"] >= 1.8), -1e9, sc_pb_prehn)
    m_hn_vetoed = pb_elig_m & (sc_pb_prehn >= 95.0) & np.isfinite(c["hn_v"]) & (c["hn_v"] >= 10.0) & (sc_l51 < 95.0)
    print(f"B07 m_hn_vetoed total={int(m_hn_vetoed.sum())} (buy_gap={int((m_hn_vetoed & buy_gap).sum())}), br_vals={pd.Series(br[m_hn_vetoed]).value_counts().to_dict()}")

    # 2) B06 why was B06_TRUE_OFF identical? Check exact counts & Top-1 impact of strict_kick!
    sc_u = bun["sc_l48_recon_unclamped"]
    sk_all = (bun["br_recon"] == "POL") & (sc_u >= 95.0) & (c["abps"] < 3.5) & (((c["b_cnt"] == 0.0) & (c["fc_full"] < 30.0)) | (c["z_win"] & ((c["z_gap"] > 14.0) | (c["z_c30"] < 3.0))))
    print(f"B06 sk_all total={int(sk_all.sum())} (DEV={int((sk_all & buy_gap & w_dv).sum())}, O26={int((sk_all & buy_gap & w_26).sum())})")

    # 3) B11 LASA distribution check + B09 M1 / B10 PF7b edge sample check
    print(f"LASA quantiles (>0): {np.nanpercentile(c['lasa'][c['lasa']>0], [50, 75, 90, 95, 99]).round(2).tolist()} count>16={int((c['lasa']>16).sum())}")
    # Check B09 M1 & B10 PF7b blocked POL rows directly from sc_pol_strict pre-gate
    sig_ti, jj = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    s2_idx = m3["stock_sw2"][sig_ti, jj]
    sw2_t4_row = np.where((s2_idx >= 0) & (s2_idx < m3["K2"]), m3["sw2_t4"][sig_ti, np.maximum(s2_idx, 0)], 50.0)
    sw2_t4_max = (m3["sw2_t4"].max(axis=1) >= 60.0)[sig_ti]
    pf_ok = (c["ew_dd20"] <= -0.12) | (df["mkt_up_ratio"].to_numpy(np.float64) >= 0.75) | (c["pol_liq5"] >= 2.0) | (c["pol_res10"] >= 4.0)
    # Use raw POL formula from stage4_l50_modules
    pol_elig = c["safe_l48"] & (c["abps"] >= 2.0) & ((df["pol_macro_shock"].to_numpy(np.float64) >= 0.25) | (c["pol_liq5"] >= 1.0) | (c["pol_res10"] >= 1.0)) & (np.minimum(c["ew_dd20"], df["c3_dd120"].to_numpy(np.float64)*0.6) <= -0.025) & (df["pos60"].to_numpy(np.float64) <= 0.58) & (df["ret1"].to_numpy(np.float64) >= 0.035) & (df["is_zt"].to_numpy(np.float64) == 0) & (c["fc"] >= 8.0) & (df["real_turn"].to_numpy(np.float64) <= 18.0) & (df["intra_sw2_rk_r1"].to_numpy(np.float64) >= 0.88 - 1e-6)
    sc_pol = np.where(pol_elig, s4a._pwl(df["pol_macro_shock"].to_numpy(np.float64), [0.2,0.5,1.0,1.8], [10,22,34,42]) + s4a._pwl(c["pol_liq5"], [0,1,2], [0,10,16]) + s4a._pwl(c["pol_res10"], [0,1,3], [0,8,15]) + s4a._pwl(df["pol_dom_5d"].to_numpy(np.float64), [0,1,3], [0,3,6]) + s4a._pwl(-df["c3_dd120"].to_numpy(np.float64), [0.03,0.08,0.16], [5,16,24]) + s4a._pwl(-df["sw2_dd120"].to_numpy(np.float64), [0.04,0.12,0.25], [2,8,14]) + s4a._pwl(df["pos60"].to_numpy(np.float64), [0.05,0.30,0.58], [16,9,0]) + s4a._pwl(c["fc"], [8,30,90], [5,11,17]) + df["is_20cm"].to_numpy(np.float64)*10 + s4a._pwl(df["real_turn"].to_numpy(np.float64), [3,10,18], [4,0,-6]) + c["inst_b"]*0.5 + c["demine"] - 22.0, -1e9)
    m_m1_blk = pol_elig & (sc_pol >= 95.0) & sw2_t4_max & (sw2_t4_row < 35.0) & (c["sw_r20"] < 0.50) & (rc_pb < 2)
    m_pf_blk = pol_elig & (sc_pol >= 95.0) & (c["pm1_cnt"] == 0.0) & (~pf_ok)
    for tag, msk in [("B09_M1_BLOCKED", m_m1_blk & buy_gap), ("B10_PF7B_BLOCKED", m_pf_blk & buy_gap), ("POL_KEPT_REF", (br == "POL") & (sc_l51 >= 95.0) & buy_gap)]:
        sd, s26 = slice_stats(r15, mae10, msk & w_dv), slice_stats(r15, mae10, msk & w_26)
        print(f"  {tag:18s}: DEV n={sd['n']:4d} mean={sd['mean']} med={sd['med']} WR={sd['wr']} PL={sd['pl']} MAE={sd['mae']} | O26 n={s26['n']:3d} mean={s26['mean']} WR={s26['wr']}")

    # Referee runs: B07 true HN + B06 true microcap on exact L5.1 + B09/B10 off
    rows = []
    r0, p5_ref = run_referee(df, px, l50, "L5.1_BASE", sc_l51)
    rows.append(r0)
    hd_pb = np.where(m_hn_vetoed, 10, l50["hd"]).astype(np.int16)
    tr_pb = np.where(m_hn_vetoed, 1, l50["tr"]).astype(np.int32)
    l50_pb = {**l50, "hd": hd_pb, "tr": tr_pb}
    for tag, arr in [
        ("B07_TRUE_OFF", np.where(m_hn_vetoed, sc_pb_prehn, sc_l51)),
        ("B07_TRUE_HARD15", np.where(m_hn_vetoed & (c["hn_v"] < 15.0), sc_pb_prehn, sc_l51)),
        ("B07_TRUE_SOFT_k1", np.where(m_hn_vetoed, sc_pb_prehn - np.clip((c["hn_v"] - 5.0)*1.0, 0, 25), sc_l51)),
        ("B07_TRUE_SOFT_k2", np.where(m_hn_vetoed, sc_pb_prehn - np.clip((c["hn_v"] - 5.0)*2.0, 0, 30), sc_l51)),
    ]:
        rows.append(run_referee(df, px, l50_pb, tag, arr, p5_ref)[0])
    # B06 true restore using raw l5_core_clean WITHOUT strict_kick (rebuild POL from bun without strict_kick)
    sk_days_off = np.where(sk_all, sc_u, sc_l51)
    rows.append(run_referee(df, px, l50, "B06_RESTORE_ALL", apply_npol_ge2(df, sk_days_off, br), p5_ref)[0])
    rows.append(run_referee(df, px, l50, "B09_M1_OFF", np.where(m_m1_blk & (sc_l51 < 95), sc_pol, sc_l51), p5_ref)[0])
    rows.append(run_referee(df, px, l50, "B10_PF7B_OFF", np.where(m_pf_blk & (sc_l51 < 95), sc_pol, sc_l51), p5_ref)[0])
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "extras_part4_referee.csv", index=False)
    print("\n=== PART 4 REFEREE ===\n" + rdf.to_string(index=False))
    print(f"Part 4 done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

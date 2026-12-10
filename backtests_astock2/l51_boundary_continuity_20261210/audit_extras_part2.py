#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Extras Part 2: B07 PB HN true pre-veto, B08 res_gate/sv30/bt60/zsxq ramps, B09 M1, B10 PF7b, B11 LASA."""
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
from extras_helpers import apply_npol_ge2, eval_bins, reconstruct_l51_components, run_referee, slice_stats  # noqa: E402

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
    r10, r15, r20 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64)*100, df["fwd_l41exit_15d_net30"].to_numpy(np.float64)*100, df["fwd_l41exit_20d_net30"].to_numpy(np.float64)*100
    ret_br = np.where(br == "POL", r15, np.where(br == "US", r20, r10))
    mae10 = df["fwd_mae_10d"].to_numpy(np.float64) * 100.0
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_gap = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0) & (gap >= -2.0) & (gap <= 4.5)

    # 1) True PB pre-HN score (recover exact PB rows vetoed by hn_clean >= 10%)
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

    dec = []
    hn_bins = [("<=-5%", -999, -5), ("-5..0%", -5, 0), ("0..+5%", 0, 5), ("+5..+10%", 5, 10), ("+10..+15%", 10, 15), ("+15..+25%", 15, 25), (">=+25%", 25, 999)]
    dec += eval_bins("B07_PB_HN_TRUE", c["hn_v"], hn_bins, buy_gap & pb_elig_m & (sc_pb_prehn >= 95.0), r10, mae10, w_dv, w_26)
    dec += eval_bins("B08_US_SVORG30", bun["sv_org_30d"].astype(np.float64), [("0", 0, 1), ("1..9", 1, 10), ("10..19", 10, 20), ("20..50", 20, 51), (">=51", 51, 99999)], buy_gap & (br == "US") & (sc_l51 >= 88.0), r20, mae10, w_dv, w_26)
    dec += eval_bins("B08_POL_BT60", bun["bt_inst_rfm_pct_60d"].astype(np.float64), [("0", 0, 1e-6), ("0..0.2%", 1e-6, 0.2), ("0.2..0.5%", 0.2, 0.5), ("0.5..1.5%", 0.5, 1.5), (">=1.5%", 1.5, 999)], buy_gap & (br == "POL") & (sc_l51 >= 95.0), r15, mae10, w_dv, w_26)
    dec += eval_bins("B11_LASA_EDGE", c["lasa"], [("0..12", 0, 12), ("12..16", 12, 16.01), ("16..24", 16.01, 24), (">=24", 24, 999)], buy_gap & (df["sc_l48"].to_numpy(np.float64) >= 85.0), ret_br, mae10, w_dv, w_26)
    pd.DataFrame(dec).to_csv(OUT_DIR / "extras_part2_decay.csv", index=False)
    print("=== PART 2 DECAY ===\n" + pd.DataFrame(dec).to_string(index=False))

    rows = []
    r0, p5_ref = run_referee(df, px, l50, "L5.1_BASE", sc_l51)
    rows.append(r0)
    # B07 PB HN hard grid & soft slope
    m_pb_rec = pb_elig_m & (br == "PB") & (sc_pb_prehn >= 95.0) & np.isfinite(c["hn_v"]) & (c["hn_v"] >= 10.0)
    for tag, val_arr in [
        ("B07_HN_OFF", np.where(m_pb_rec, sc_pb_prehn, sc_l51)),
        ("B07_HN_HARD_5", np.where((br == "PB") & np.isfinite(c["hn_v"]) & (c["hn_v"] >= 5.0), -1e9, sc_l51)),
        ("B07_HN_HARD_15", np.where(m_pb_rec & (c["hn_v"] < 15.0), sc_pb_prehn, sc_l51)),
        ("B07_HN_HARD_20", np.where(m_pb_rec & (c["hn_v"] < 20.0), sc_pb_prehn, sc_l51)),
        ("B07_HN_SOFT_k1", np.where(m_pb_rec, sc_pb_prehn - np.clip((c["hn_v"] - 5.0) * 1.0, 0.0, 25.0), sc_l51)),
        ("B07_HN_SOFT_k2", np.where(m_pb_rec, sc_pb_prehn - np.clip((c["hn_v"] - 5.0) * 2.0, 0.0, 30.0), sc_l51)),
    ]:
        rows.append(run_referee(df, px, l50, tag, val_arr, p5_ref)[0])
    # B08 continuous ramps for BT60, SV30, ZSXQ
    bt = bun["bt_inst_rfm_pct_60d"].astype(np.float64)
    old_bt = np.where((br == "POL") & (sc_l51 >= 95.0) & (bt > 0.5), 3.0, 0.0)
    new_bt = np.where((br == "POL") & (sc_l51 >= 95.0), 3.0 * np.clip((bt - 0.2) / 0.8, 0.0, 1.0), 0.0)
    rows.append(run_referee(df, px, l50, "B08_BT60_RAMP", np.where(sc_l51 >= 95.0, sc_l51 - old_bt + new_bt, sc_l51), p5_ref)[0])
    svo, svc = bun["sv_org_30d"].astype(np.float64), bun["sv_cnt_30d"].astype(np.float64)
    old_sv = np.where((br == "US") & ((svo >= 20.0) | (svc >= 2.0)), 4.0, 0.0)
    new_sv = np.where(br == "US", 4.0 * np.maximum(np.clip(svo / 25.0, 0.0, 1.0), np.clip(svc / 2.0, 0.0, 1.0)), 0.0)
    rows.append(run_referee(df, px, l50, "B08_SV30_RAMP", np.where(sc_l51 >= 88.0, sc_l51 - old_sv + new_sv, sc_l51), p5_ref)[0])
    old_z = np.where(c["z_win"] & (sc_l51 >= 95.0) & (c["z_c30"] > 25.0), 2.0, 0.0)
    new_z = np.where(c["z_win"] & (sc_l51 >= 95.0), 2.0 * np.clip((c["z_c30"] - 10.0) / 30.0, 0.0, 1.0), 0.0)
    rows.append(run_referee(df, px, l50, "B08_Z25_RAMP", np.where(sc_l51 >= 95.0, sc_l51 - old_z + new_z, sc_l51), p5_ref)[0])
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "extras_part2_referee.csv", index=False)
    print("\n=== PART 2 REFEREE ===\n" + rdf.to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

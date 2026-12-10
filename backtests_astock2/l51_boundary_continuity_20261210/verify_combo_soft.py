#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify combined soft-slope candidates (B01 +3.0..4.5% soft slope + B07 PB HN soft slope k=2) vs L5.1."""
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
from extras_helpers import reconstruct_l51_components, run_referee  # noqa: E402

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
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)

    # Reconstruct PB pre-HN exactly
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

    l50_pb = {**l50, "hd": np.where(m_hn_vetoed, 10, l50["hd"]).astype(np.int16), "tr": np.where(m_hn_vetoed, 1, l50["tr"]).astype(np.int32)}
    sc_b07 = np.where(m_hn_vetoed & (c["hn_v"] < 15.0), sc_pb_prehn - np.clip((c["hn_v"] - 5.0)*2.0, 0.0, 30.0), sc_l51)
    sc_b01 = np.where(sc_l51 >= 95.0, sc_l51 - np.where(gap > 3.0, (gap - 3.0)*8.0, 0.0), sc_l51)
    sc_combo = np.where(sc_b07 >= 95.0, sc_b07 - np.where(gap > 3.0, (gap - 3.0)*8.0, 0.0), sc_b07)

    # Also check exact PB stocks rescued by B07_SOFT_k2 (hn in [10, 15))
    m_resc = m_hn_vetoed & (c["hn_v"] < 15.0) & (sc_b07 >= 95.0)
    print(f"=== B07_SOFT_k2 rescued PB rows: n={int(m_resc.sum())} ===")
    for r in df.loc[m_resc, ["date", "code6", "name", "hn_clean", "t1_open_gap_pct", "fwd_l41exit_10d_net30"]].itertuples(index=False):
        print(f"  {r.date} {r.code6} {r.name} hn=+{r.hn_clean:.1f}% gap={r.t1_open_gap_pct:.2f}% r10={r.fwd_l41exit_10d_net30*100:+.2f}%")

    rows = []
    r0, p5_ref = run_referee(df, px, l50, "L5.1_BASE", sc_l51)
    rows.append(r0)
    rows.append(run_referee(df, px, l50, "ONLY_B01_SFT_3.0_k8_c4.5", sc_b01, p5_ref)[0])
    rows.append(run_referee(df, px, l50_pb, "ONLY_B07_HN_SFT_k2_c15", sc_b07, p5_ref)[0])
    rows.append(run_referee(df, px, l50_pb, "COMBO_B01_B07_SOFT", sc_combo, p5_ref)[0])
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "combo_soft_referee.csv", index=False)
    print("\n=== COMBO REFEREE ===\n" + rdf.to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

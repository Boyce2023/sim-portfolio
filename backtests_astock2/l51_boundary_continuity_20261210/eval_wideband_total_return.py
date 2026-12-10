#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Test exact total-return impact of EACH of the 5 live wide-band rules (individually & combined) on L5.1."""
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
from extras_helpers import apply_npol_ge2, reconstruct_l51_components, run_referee  # noqa: E402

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
    buy_ok = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
    in_gap = np.isfinite(gap) & (gap >= -2.0) & (gap <= 4.5)

    # 1) WIDE_SCORE [93.0, 95.0) CLEANLY filtered (full L4.8/L5.1 attention + strict kick + v1d + POL n>=2)
    sil = c["z_win"] & ((c["z_gap"] > 14.0) | (c["z_c30"] < 3.0))
    b30_o2 = (c["b_gap"] <= 30.0) | (c["b_orgs"] >= 2.0)
    pm_bon = np.where(c["pm_nh"] >= 2.0, 4.0, np.where(c["pm_nh"] >= 1.0, 2.5, 0.0))
    cr_pen = np.clip((c["fc_full"] - 350.0) / 200.0, 0.0, 1.0) * (br != "PB") * (c["pm_nh"] == 0.0)
    l48_dl = np.where(sil, -5.0, 0.0) + np.where(br == "POL", np.where(c["b_cnt"] == 0, -3.0, 0.0), 0.0) + np.where(br == "SG", np.where(b30_o2, 3.0, 0.0), 0.0) + np.where(br == "PB", np.where(c["lhb_cnt60"] >= 1, 3.0, 0.0) + np.where(b30_o2, 3.0, 0.0) + np.where(c["b_cnt"] == 0, -3.0, 0.0), 0.0) + np.where(br == "US", np.where(b30_o2, 3.0, 0.0) + np.where(c["b_cnt"] == 0, -3.0, 0.0), 0.0) - 3.5 * cr_pen + np.where(br != "POL", pm_bon, 0.0)
    sc_u = bun["sc_l48_recon_unclamped"]
    sk = (br == "POL") & (c["abps"] < 3.5) & (((c["b_cnt"] == 0.0) & (c["fc_full"] < 30.0)) | sil)
    # Rows starting in [91, 95) -> apply L4.8/L5.1; rows already in [93, 95) post-L5.1 -> keep sc_l51 directly
    m_pre_sub = (sc_u >= 91.0) & (sc_u < 95.0) & (sc_l51 < 95.0)
    sc_sub = np.where(m_pre_sub, sc_u + l48_dl, np.where((sc_l51 >= 93.0) & (sc_l51 < 95.0), sc_l51, -1e9))
    sc_sub = np.where(sk | v1d_m | ((br == "PB") & np.isfinite(c["hn_v"]) & (c["hn_v"] >= 10.0)), -1e9, sc_sub)
    # POL n>=2 check including narrow+wide
    m_pol_any = (br == "POL") & ((sc_l51 >= 95.0) | (sc_sub >= 93.0))
    dc_pol = pd.Series(m_pol_any).groupby(df["date"]).transform("sum").to_numpy()
    m_w_score = (sc_sub >= 93.0) & (sc_l51 < 95.0) & ((br != "POL") | (dc_pol >= 2))

    # 2) WIDE_PB_HN [+10%, +15%) high-score
    pb_elig = c["sc_pb_raw"] > -1e8
    dim2 = ((c["t4"] >= 58.0) | (c["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((c["b180"] >= 0.92) | (c["sc_pb_raw"] >= 86.0)).astype(np.int16)
    dim4 = ((c["lasa"] <= 12.0) & ((df["lhb_inst_1d"].to_numpy(np.float64) >= 0.02) | (df["lhb_inst_10d"].to_numpy(np.float64) >= 0.05) | (df["fund_yoy_log"].to_numpy(np.float64) >= 0.30))).astype(np.int16)
    rc_pb = dim2 + dim3 + dim4
    sc_pb_n = c["sc_pb_raw"] + np.where((c["sc_pb_raw"] >= 92.0) & (rc_pb >= 3), 6.0, np.where((c["sc_pb_raw"] >= 92.0) & (rc_pb == 2), 3.0, 0.0))
    adj_f = np.where(c["b2_bad"] == 1, np.minimum(10*(c["fine_sub"]-0.5)*2, 0.0), 10*(c["fine_sub"]-0.5)*2)
    sc_pb_n = np.where(sc_pb_n >= 95.0, sc_pb_n + adj_f, sc_pb_n)
    pb_dl = np.where(sil, -5.0, 0.0) + np.where(c["lhb_cnt60"] >= 1, 3.0, 0.0) + np.where(b30_o2, 3.0, 0.0) + np.where(c["b_cnt"] == 0, -3.0, 0.0) + pm_bon
    sc_pb_pre = np.where(sc_pb_n >= 95.0, sc_pb_n + pb_dl, sc_pb_n)
    sc_pb_pre = np.where(c["z_win"] & (sc_pb_pre >= 95.0) & (c["z_c30"] > 25.0), sc_pb_pre + 2.0, sc_pb_pre)
    sc_pb_pre = np.where((sc_pb_pre >= 95.0) & np.isfinite(c["avm_p"]) & (c["avm_p"] < 1.5) & (c["avm_c"] >= 1.8), -1e9, sc_pb_pre)
    sc_pb_eff = sc_pb_pre - np.clip((c["hn_v"] - 5.0) * 2.0, 0.0, 30.0)
    m_w_pbhn = pb_elig & (sc_l51 < 95.0) & np.isfinite(c["hn_v"]) & (c["hn_v"] >= 10.0) & (c["hn_v"] < 15.0) & (sc_pb_pre >= 105.0) & (sc_pb_eff >= 95.0)

    # 3) WIDE_VOL1D_PREV (prev in [1.35, 1.50)) & WIDE_VOL1D_AVM (avm in [1.80, 1.95))
    m_w_vprev = (sc_l50 >= 95.0) & v1d_m & (c["avm_p"] >= 1.35)
    m_w_vavm = (sc_l50 >= 95.0) & v1d_m & (c["avm_c"] < 1.95) & (c["avm_p"] < 1.35)
    # 4) WIDE_US_SV (15..19 orgs, sc+4 >= 95)
    svo, svc = bun["sv_org_30d"].astype(np.float64), bun["sv_cnt_30d"].astype(np.float64)
    m_w_ussv = (br == "US") & (sc_l51 < 95.0) & (sc_sub >= 91.0) & (svo >= 15) & (svo < 20) & (svc < 2)

    # Helper: Backup-only placement (narrow ALWAYS takes priority; wide only fills days with ZERO buyable narrow!)
    narrow_day_has = pd.Series(buy_ok & in_gap & (sc_l51 >= 95.0)).groupby(df["date"]).transform("any").to_numpy()
    l50_pb = {**l50, "hd": np.where(m_w_pbhn, 10, l50["hd"]).astype(np.int16), "tr": np.where(m_w_pbhn, 1, l50["tr"]).astype(np.int32)}

    rows = []
    r0, p5_ref = run_referee(df, px, l50, "L5.1_NARROW_BASE", sc_l51)
    rows.append(r0)
    # Test each item in BACKUP-ONLY mode (never overrides a narrow buy day!) and FULL mode
    for tag, arr, base_o, shi in [
        ("1_SCORE_93_95_BACKUP", np.where((~narrow_day_has) & m_w_score, 95.01 + (sc_sub - 93.0), sc_l51), l50, 4.5),
        ("2_PB_HN_10_15_BACKUP", np.where((~narrow_day_has) & m_w_pbhn, sc_pb_eff, sc_l51), l50_pb, 4.5),
        ("2b_PB_HN_10_15_FULL", np.where(m_w_pbhn, sc_pb_eff, sc_l51), l50_pb, 4.5),
        ("3a_V1D_PREV135_BACKUP", np.where((~narrow_day_has) & m_w_vprev, sc_l50, sc_l51), l50, 4.5),
        ("3b_V1D_AVM195_BACKUP", np.where((~narrow_day_has) & m_w_vavm, sc_l50, sc_l51), l50, 4.5),
        ("4_US_SV_15_19_BACKUP", np.where((~narrow_day_has) & m_w_ussv, sc_sub + 4.0, sc_l51), l50, 4.5),
        ("5_POL_GAP_45_55_BACKUP", np.where((br == "POL") & (sc_l51 >= 105.0) & (gap > 4.5) & (gap <= 5.5) & (~narrow_day_has), sc_l51, np.where(gap > 4.5, -1e9, sc_l51)), l50, 5.5),
    ]:
        rows.append(run_referee(df, px, base_o, tag, arr, p5_ref, -2.0, shi)[0])
    # All-5 Combined Backup-Only (narrow always first!)
    sc_all5 = sc_l51.copy()
    sc_all5 = np.where((~narrow_day_has) & m_w_pbhn, sc_pb_eff, sc_all5)
    sc_all5 = np.where((~narrow_day_has) & (sc_all5 < 95.0) & m_w_vprev, sc_l50, sc_all5)
    sc_all5 = np.where((~narrow_day_has) & (sc_all5 < 95.0) & m_w_vavm, sc_l50, sc_all5)
    sc_all5 = np.where((~narrow_day_has) & (sc_all5 < 95.0) & m_w_ussv, sc_sub + 4.0, sc_all5)
    sc_all5 = np.where((~narrow_day_has) & (sc_all5 < 95.0) & m_w_score, 95.01 + (sc_sub - 93.0), sc_all5)
    sc_all5_g = np.where((br == "POL") & (sc_l51 >= 105.0) & (gap > 4.5) & (gap <= 5.5) & (~narrow_day_has), sc_l51, np.where(gap > 4.5, -1e9, sc_all5))
    rows.append(run_referee(df, px, l50_pb, "ALL5_WIDE_BACKUP", sc_all5_g, p5_ref, -2.0, 5.5)[0])
    # Positive-only subset (PB_HN + V1D_PREV + US_SV, zero score/avm/gap drag)
    sc_pos = sc_l51.copy()
    sc_pos = np.where(m_w_pbhn, sc_pb_eff, sc_pos)
    sc_pos = np.where((sc_pos < 95.0) & m_w_vprev, sc_l50, sc_pos)
    sc_pos = np.where((sc_pos < 95.0) & m_w_ussv, sc_sub + 4.0, sc_pos)
    rows.append(run_referee(df, px, l50_pb, "ONLY_PROVEN_WINNERS", sc_pos, p5_ref, -2.0, 4.5)[0])

    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "wideband_total_return_eval.csv", index=False)
    print(rdf.to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

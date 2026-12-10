#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Micro-margin ('70->69' style single-factor near-miss) audit across ALL L5.1 boundaries with full L5.1 filters."""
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
from extras_helpers import reconstruct_l51_components, slice_stats  # noqa: E402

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
    buy_ok = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
    in_gap = np.isfinite(gap) & (gap >= -2.0) & (gap <= 4.5)

    # Re-apply L4.8/L5.1 attention cleanly to 93.0..95.0 rows (fixing the <95 unfiltered bug!)
    sil = c["z_win"] & ((c["z_gap"] > 14.0) | (c["z_c30"] < 3.0))
    b30_o2 = (c["b_gap"] <= 30.0) | (c["b_orgs"] >= 2.0)
    pm_bon = np.where(c["pm_nh"] >= 2.0, 4.0, np.where(c["pm_nh"] >= 1.0, 2.5, 0.0))
    cr_pen = np.clip((c["fc_full"] - 350.0) / 200.0, 0.0, 1.0) * (br != "PB") * (c["pm_nh"] == 0.0)
    l48_dl = np.where(sil, -5.0, 0.0) + np.where(br == "POL", np.where(c["b_cnt"] == 0, -3.0, 0.0), 0.0) + np.where(br == "SG", np.where(b30_o2, 3.0, 0.0), 0.0) + np.where(br == "PB", np.where(c["lhb_cnt60"] >= 1, 3.0, 0.0) + np.where(b30_o2, 3.0, 0.0) + np.where(c["b_cnt"] == 0, -3.0, 0.0), 0.0) + np.where(br == "US", np.where(b30_o2, 3.0, 0.0) + np.where(c["b_cnt"] == 0, -3.0, 0.0), 0.0) - 3.5 * cr_pen + np.where(br != "POL", pm_bon, 0.0)
    sc_u = bun["sc_l48_recon_unclamped"]
    # For rows in [92, 95), sc_u didn't get l48_dl yet; apply exact l48_dl + strict_kick + v1d_m!
    sk = (br == "POL") & (c["abps"] < 3.5) & (((c["b_cnt"] == 0.0) & (c["fc_full"] < 30.0)) | sil)
    sc_clean_sub95 = np.where((sc_u >= 92.0) & (sc_u < 95.0), sc_u + l48_dl, -1e9)
    sc_clean_sub95 = np.where(sk | v1d_m | ((br == "PB") & np.isfinite(c["hn_v"]) & (c["hn_v"] >= 10.0)), -1e9, sc_clean_sub95)
    # POL days that already have >=1 POL pass (or >=2 with sub95)
    pol_day_n = pd.Series((br == "POL") & (sc_l51 >= 95.0)).groupby(df["date"]).transform("sum").to_numpy()
    sc_clean_sub95 = np.where((br == "POL") & (pol_day_n < 1), -1e9, sc_clean_sub95)

    rows = []
    def _add(name: str, m: np.ndarray, r_arr: np.ndarray = ret_br) -> None:
        sd, s26 = slice_stats(r_arr, mae10, m & w_dv), slice_stats(r_arr, mae10, m & w_26)
        rows.append({"Factor": name, "DEV_n": sd["n"], "DEV_mean": sd["mean"], "DEV_med": sd["med"], "DEV_WR": sd["wr"], "DEV_PL": sd["pl"], "DEV_MAE": sd["mae"], "O26_n": s26["n"], "O26_mean": s26["mean"], "O26_WR": s26["wr"]})

    # 1) Score 94..95 & 93..94 CLEANLY filtered!
    _add("SCORE_94_95_ALL_CLEAN", buy_ok & in_gap & (sc_clean_sub95 >= 94.0) & (sc_clean_sub95 < 95.0))
    _add("SCORE_94_95_POL_CLEAN", buy_ok & in_gap & (br == "POL") & (sc_clean_sub95 >= 94.0) & (sc_clean_sub95 < 95.0))
    _add("SCORE_94_95_NONPOL_CLEAN", buy_ok & in_gap & (br != "POL") & (sc_clean_sub95 >= 94.0) & (sc_clean_sub95 < 95.0))
    _add("SCORE_93_94_POL_CLEAN", buy_ok & in_gap & (br == "POL") & (sc_clean_sub95 >= 93.0) & (sc_clean_sub95 < 94.0))
    _add("SCORE_93_94_NONPOL_CLEAN", buy_ok & in_gap & (br != "POL") & (sc_clean_sub95 >= 93.0) & (sc_clean_sub95 < 94.0))
    # 2) Micro-margin Open Gap: -2.5..-2.0%, -3.0..-2.5%, +4.5..+5.0%, +5.0..+5.5%
    _add("GAP_-2.5_-2.0_ALL", buy_ok & (sc_l51 >= 95.0) & (gap >= -2.5) & (gap < -2.0))
    _add("GAP_-2.5_-2.0_POL", buy_ok & (sc_l51 >= 95.0) & (br == "POL") & (gap >= -2.5) & (gap < -2.0))
    _add("GAP_-2.5_-2.0_NONPOL", buy_ok & (sc_l51 >= 95.0) & (br != "POL") & (gap >= -2.5) & (gap < -2.0))
    _add("GAP_-3.0_-2.5_ALL", buy_ok & (sc_l51 >= 95.0) & (gap >= -3.0) & (gap < -2.5))
    _add("GAP_+4.5_+5.0_ALL", buy_ok & (sc_l51 >= 95.0) & (gap > 4.5) & (gap <= 5.0))
    _add("GAP_+4.5_+5.0_POL", buy_ok & (sc_l51 >= 95.0) & (br == "POL") & (gap > 4.5) & (gap <= 5.0))
    _add("GAP_+5.0_+5.5_POL", buy_ok & (sc_l51 >= 95.0) & (br == "POL") & (gap > 5.0) & (gap <= 5.5))
    # 3) Micro-margin VOL1D: avm 1.80..1.95 vs >=1.95; prev_avm 1.35..1.50 vs <1.35
    _add("V1D_AVM_1.80_1.95", buy_ok & in_gap & (sc_l50 >= 95.0) & (br != "POL") & (c["avm_p"] < 1.5) & (c["avm_c"] >= 1.8) & (c["avm_c"] < 1.95))
    _add("V1D_AVM_>=1.95", buy_ok & in_gap & (sc_l50 >= 95.0) & (br != "POL") & (c["avm_p"] < 1.5) & (c["avm_c"] >= 1.95))
    _add("V1D_PREV_1.35_1.50", buy_ok & in_gap & (sc_l50 >= 95.0) & (br != "POL") & (c["avm_p"] >= 1.35) & (c["avm_p"] < 1.5) & (c["avm_c"] >= 1.8))
    _add("V1D_PREV_<1.35", buy_ok & in_gap & (sc_l50 >= 95.0) & (br != "POL") & (c["avm_p"] < 1.35) & (c["avm_c"] >= 1.8))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "micro_wideband_audit.csv", index=False)
    print(out_df.to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Extras Part 1: B01 Gap (+3% soft slope + Top-1 decay + diff days), B04 VOL1D width, B06 Microcap true audit."""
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
from extras_helpers import apply_npol_ge2, compute_true_avm_pair, eval_bins, run_referee, slice_stats  # noqa: E402

def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = ref._get_px("2026-12-09")
    m2, m3 = s4a.build_m2_seesaw_pit(px, "2026-12-09"), s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, "2026-12-02", m2_daily=m2, m3_mat=m3)
    l50 = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")
    avm_c, avm_p = compute_true_avm_pair(df, px)
    br, sc_l50 = l50["br"], l50["sc"].copy()
    v1d_m = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((sc_l50 >= 95.0) & v1d_m, -1e9, sc_l50)

    d = df["date"].astype(str).to_numpy()
    ex924 = ~((d >= "2024-09-24") & (d <= "2024-10-08"))
    w_dv, w_26 = (d >= "2021-01-01") & (d <= "2025-12-31") & ex924, (d >= "2026-01-01") & (d <= "2026-12-02")
    r10, r15, r20 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64)*100, df["fwd_l41exit_15d_net30"].to_numpy(np.float64)*100, df["fwd_l41exit_20d_net30"].to_numpy(np.float64)*100
    ret_br = np.where(br == "POL", r15, np.where(br == "US", r20, r10))
    mae10 = df["fwd_mae_10d"].to_numpy(np.float64) * 100.0
    buy_ok = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)

    # 1) Top-1 daily winner gap decay (rank #1 pre-gap among buy_ok & sc_l51>=95)
    m_pass = buy_ok & (sc_l51 >= 95.0)
    tmp = pd.DataFrame({"d": d, "sc": np.where(m_pass, sc_l51, -1e9), "tie": l50["tie"]})
    top1_idx = tmp[m_pass].sort_values(["d", "sc", "tie"], ascending=[True, False, False]).groupby("d", sort=False).head(1).index.to_numpy()
    is_top1 = np.zeros(len(df), dtype=bool); is_top1[top1_idx] = True
    gbins = [("<-2%", -99, -2.0), ("-2..-1%", -2.0, -1.0), ("-1..+1.5%", -1.0, 1.5), ("+1.5..+3%", 1.5, 3.0), ("+3..+4.5%", 3.0, 4.5), ("+4.5..+7%", 4.5, 7.0)]
    dec = eval_bins("B01_TOP1_GAP", gap, gbins, is_top1, ret_br, mae10, w_dv, w_26)
    # VOL1D blocked edge high-score check
    for lbl, m_sub in [("V1D_ALL", (sc_l50 >= 95.0) & v1d_m & buy_ok & (gap >= -2) & (gap <= 4.5)),
                       ("V1D_HI>=105", (sc_l50 >= 105.0) & v1d_m & buy_ok & (gap >= -2) & (gap <= 4.5)),
                       ("V1D_HI>=110", (sc_l50 >= 110.0) & v1d_m & buy_ok & (gap >= -2) & (gap <= 4.5))]:
        sd, s26 = slice_stats(ret_br, mae10, m_sub & w_dv), slice_stats(ret_br, mae10, m_sub & w_26)
        dec.append({"Boundary": "B04_V1D_HI", "Bin": lbl, "DEV_n": sd["n"], "DEV_mean": sd["mean"], "DEV_med": sd["med"], "DEV_WR": sd["wr"], "DEV_PL": sd["pl"], "DEV_P10": sd["p10"], "DEV_MAE": sd["mae"], "O26_n": s26["n"], "O26_mean": s26["mean"], "O26_WR": s26["wr"]})
    # B06 Microcap true pre-kick decay
    sc_u = bun["sc_l48_recon_unclamped"]
    z_win = d >= "2025-05-15"
    sk = (br == "POL") & (sc_u >= 95.0) & (df["abps"].to_numpy(np.float64) < 3.5) & (((df["brok_cnt_90d"].to_numpy(np.float64) == 0.0) & (df["fund_full_cnt"].to_numpy(np.float64) < 30.0)) | (z_win & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3.0))))
    for lbl, m_sub in [("MICRO_KICKED", sk & buy_ok & (gap >= -2) & (gap <= 4.5)), ("MICRO_KEPT", (br == "POL") & (sc_u >= 95.0) & (~sk) & buy_ok & (gap >= -2) & (gap <= 4.5))]:
        sd, s26 = slice_stats(ret_br, mae10, m_sub & w_dv), slice_stats(ret_br, mae10, m_sub & w_26)
        dec.append({"Boundary": "B06_MICRO_TRUE", "Bin": lbl, "DEV_n": sd["n"], "DEV_mean": sd["mean"], "DEV_med": sd["med"], "DEV_WR": sd["wr"], "DEV_PL": sd["pl"], "DEV_P10": sd["p10"], "DEV_MAE": sd["mae"], "O26_n": s26["n"], "O26_mean": s26["mean"], "O26_WR": s26["wr"]})
    pd.DataFrame(dec).to_csv(OUT_DIR / "extras_part1_decay.csv", index=False)
    print("=== PART 1 DECAY ===\n" + pd.DataFrame(dec).to_string(index=False))

    rows = []
    r0, p5_ref = run_referee(df, px, l50, "L5.1_BASE", sc_l51)
    rows.append(r0)
    # B01 fine hard grid & soft slopes starting at +3.0% / +2.5%
    for shi in (2.5, 3.0, 3.5, 4.0, 5.0):
        rows.append(run_referee(df, px, l50, f"B01_HARD_{shi:.1f}", sc_l51, p5_ref, -2.0, shi)[0])
    for st, k, cap in [(3.0, 5.0, 5.5), (3.0, 8.0, 5.5), (3.0, 12.0, 5.5), (3.0, 8.0, 4.5), (2.5, 6.0, 4.5), (3.0, 6.0, 6.5)]:
        sc_g = np.where(sc_l51 >= 95.0, sc_l51 - np.where(gap > st, (gap - st) * k, 0.0), sc_l51)
        rows.append(run_referee(df, px, l50, f"B01_SFT_{st:.1f}_k{k:.0f}_c{cap:.1f}", sc_g, p5_ref, -2.0, cap)[0])
    # B04 VOL1D 2D width sweep
    for amin in (1.5, 1.6, 1.7, 1.9, 2.0, 2.2):
        vm = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= amin)
        rows.append(run_referee(df, px, l50, f"B04_AVM_{amin:.1f}", np.where((sc_l50 >= 95.0) & vm, -1e9, sc_l50), p5_ref)[0])
    for pmax in (1.2, 1.3, 1.4, 1.6, 1.7, 1.8):
        vm = (br != "POL") & np.isfinite(avm_p) & (avm_p < pmax) & (avm_c >= 1.8)
        rows.append(run_referee(df, px, l50, f"B04_PREV_{pmax:.1f}", np.where((sc_l50 >= 95.0) & vm, -1e9, sc_l50), p5_ref)[0])
    # B06 Microcap true restore (re-evaluating POL n>=2 properly!)
    sc_base_pre_lw = np.where(sk, sc_u, sc_l50)
    for tag, pen in [("B06_TRUE_OFF", 0.0), ("B06_TRUE_p8", 8.0), ("B06_TRUE_p14", 14.0)]:
        sc_k = np.where(sk, sc_u - pen, sc_l51)
        sc_k = apply_npol_ge2(df, np.where((br == "POL") & (sc_u >= 95.0) & (~sk) & (sc_l51 < 0), sc_u, sc_k), br)
        rows.append(run_referee(df, px, l50, tag, sc_k, p5_ref)[0])
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "extras_part1_referee.csv", index=False)
    print("\n=== PART 1 REFEREE ===\n" + rdf.to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

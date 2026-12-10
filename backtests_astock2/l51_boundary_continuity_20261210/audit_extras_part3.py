#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Extras Part 3: B08 res_gate=92 soft ramp, B09 M1 gate, B10 PF7b gate, & B01 +3.5% vs +4.5% diff-day autopsy."""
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
from extras_helpers import apply_npol_ge2, compute_true_avm_pair, run_referee, slice_stats  # noqa: E402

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
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = (df["buyable_t1o"].fillna(0).to_numpy() == 1) & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0) & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)

    # 1) Exact diff days between B01 +4.5% and +3.5% / +3.0% (which Top-1 days change!)
    def _day_top1(shi: float) -> dict[str, tuple[str, str, str, float, float, float]]:
        m = buy_ok & (sc_l51 >= 95.0) & np.isfinite(gap) & (gap >= -2.0) & (gap <= shi)
        sub = df.loc[m, ["date", "code6", "name"]].copy()
        sub["br"], sub["sc"], sub["tie"], sub["gap"], sub["ret"] = br[m], sc_l51[m], l50["tie"][m], gap[m], ret_br[m]
        top = sub.sort_values(["date", "sc", "tie"], ascending=[True, False, False]).groupby("date", sort=False).head(1)
        return {r.date: (r.code6, str(r.name), str(r.br), round(r.sc, 2), round(r.gap, 2), round(r.ret, 2)) for r in top.itertuples(index=False)}

    t45, t35, t30 = _day_top1(4.5), _day_top1(3.5), _day_top1(3.0)
    diffs = []
    for dt in sorted(set(t45) | set(t35) | set(t30)):
        if t45.get(dt) != t35.get(dt) or t45.get(dt) != t30.get(dt):
            diffs.append({"date": dt, "top1_4.5": t45.get(dt), "top1_3.5": t35.get(dt), "top1_3.0": t30.get(dt)})
    pd.DataFrame(diffs).to_csv(OUT_DIR / "b01_gap_diff_days.csv", index=False)
    print(f"=== B01 DIFF DAYS (+4.5% vs +3.5% vs +3.0%): n={len(diffs)} ===")
    print(pd.DataFrame(diffs).to_string(index=False))

    # 2) B09 M1_GATE & B10 PF7b_GATE blocked POL rows (edge decay + soft penalty vs hard veto)
    sig_ti, jj = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    s2_idx = m3["stock_sw2"][sig_ti, jj]
    sw2_t4_row = np.where((s2_idx >= 0) & (s2_idx < m3["K2"]), m3["sw2_t4"][sig_ti, np.maximum(s2_idx, 0)], 50.0)
    sw2_t4_max = (m3["sw2_t4"].max(axis=1) >= 60.0)[sig_ti]
    pf_ok = (df["ew_dd20"].to_numpy(np.float64) <= -0.12) | (df["mkt_up_ratio"].to_numpy(np.float64) >= 0.75) | (df["pol_liq_5d"].to_numpy(np.float64) >= 2.0) | (df["pol_rescue_10d"].to_numpy(np.float64) >= 4.0)
    sc_pol_r = bun["sc_pol_wide_unclamped"]  # check raw POL pre-M1/PF7b using df["sc_pol"] if present
    has_raw = "sc_pol" in df.columns
    print(f"has_sc_pol={has_raw}, cols_sample={[c for c in df.columns if 'sc_' in c or 'res' in c or 'm1' in c][:15]}")
    # Reconstruct exact M1/PF7b blocked rows directly via POL pre-gate
    sc_l48_u = bun["sc_l48_recon_unclamped"]
    # Also test B08_RES_GATE (92.0 vs 89..92 soft ramp) by rebuilding sc_b -> sc_n in audit if needed
    print(f"Part 3 done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

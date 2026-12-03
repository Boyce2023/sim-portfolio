#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_diag_consistency_and_collisions.py
1. Inspect exact trade-by-trade flips of 20cm CloseGap_6_10 & ExtYzVeto in IS & OOS.
2. Check 1to2 collision-only days inside exact V20 passing pool.
3. Audit IS vs OOS IC sign stability across all 127 Table 1+2 features for all 8 strategies
   (to verify zero hidden missed PASS signal).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
RD036_P2 = SIM / "backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"

for _p in (OUT_DIR, ISE_DIR, RD036_P2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_rd036 as cm  # noqa: E402
from is_sim_utils import close_gap_flip_rank, eval_trades, sim_1slot_generic  # noqa: E402
from oos_eval_lib import attach_u5_full_returns, load_csi300_map  # noqa: E402


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))

    # 1. Inspect 20cm CloseGap_6_10 flipped collision days (IS & OOS)
    e20 = pools["20cm"][pools["20cm"]["elig_v231"]].copy()
    e20["sc_base"] = e20["sc_v23"]
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    e20["u5_ret"], e20["u5_ex"] = attach_u5_full_returns(e20, "20cm", ra, r_20_tr)
    e20["rk_cg"] = close_gap_flip_rank(e20, "sc_base", "dual_t4", 6.0, 10.0, True)

    vc = e20["buy_date"].value_counts()
    mdts = sorted(vc[vc >= 2].index)
    sub = e20[e20["buy_date"].isin(mdts)].copy()
    b_top = sub.sort_values(["buy_date", "sc_base", "c6"], ascending=[True, False, True]).groupby("buy_date").head(1).set_index("buy_date")
    n_top = sub.sort_values(["buy_date", "rk_cg", "c6"], ascending=[True, False, True]).groupby("buy_date").head(1).set_index("buy_date")
    print("=== [1] 20cm CloseGap_6_10 Flipped Collision Days (All 5Y) ===")
    for d in mdts:
        rb, rn = b_top.loc[d], n_top.loc[d]
        if str(rb["c6"]) != str(rn["c6"]):
            split = "OOS" if d >= "2025-01-01" else "IS"
            print(f"  [{split}] {d} | Base: {rb['c6']} {rb['name']} (sc={rb['sc_base']:.0f}, t4={rb['dual_t4']:.1f}, brk={int(rb['bs_brk'])}, ret={rb['u5_ret']*100:+.2f}%) -> New: {rn['c6']} {rn['name']} (sc={rn['sc_base']:.0f}, t4={rn['dual_t4']:.1f}, brk={int(rn['bs_brk'])}, ret={rn['u5_ret']*100:+.2f}%)")

    # 2. Check 1to2 collision-only days on exact V20 passing pool
    d12 = pools["1to2"].copy()
    d12["net_ret"] = d12["net_ret_030"].astype(float)
    p12, _ = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float), wf_only=False)
    vc12 = p12["buy_date"].value_counts()
    md12 = sorted(vc12[vc12 >= 2].index)
    print(f"\n=== [2] 1to2 V20 Passing Pool Multi-Stock Days: {len(md12)} days ===")
    if md12:
        s12 = p12[p12["buy_date"].isin(md12)].copy()
        for nm, rk_expr in [
            ("Base_sv", s12["_sv"]),
            ("Plus_DualT4_m02", s12["_sv"] - 0.2 * (s12["dual_t4"] - 50.0)),
            ("Plus_Sw2SpPen", s12["_sv"] - 10.0 * (s12["sw2_sp"] > 0).astype(float)),
            ("Plus_Top50PM", s12["_sv"] + 10.0 * (s12["t1_top50_pm_cnt"].fillna(0) >= 1).astype(float)),
            ("Plus_RzShare", s12["_sv"] + 10.0 * (s12["t1_rz_amt_share"].fillna(0) >= 0.08).astype(float)),
        ]:
            s12["_rk"] = rk_expr
            top = s12.sort_values(["buy_date", "_rk", "c6"], ascending=[True, False, True]).groupby("buy_date").head(1)
            t_is = top[top["buy_date"] <= "2024-12-31"]
            t_oos = top[top["buy_date"] >= "2025-01-01"]
            print(f"  {nm:18s} | IS({len(t_is):2d}): {eval_trades(t_is)['mult']:.3f}x | OOS({len(t_oos):2d}): {eval_trades(t_oos)['mult']:.3f}x")

    # 3. Cross-period IC consistency check across ALL 127 features on Elig pools (IS vs OOS)
    feat_cols = [c for c in e20.columns if c.startswith(("dual_", "sw2_", "bs_", "any_", "all_", "max_", "mkt_", "t1_", "cx_")) and e20[c].dtype.kind in "biuf"]
    print("\n=== [3] Cross-Period (IS & OOS Same-Sign |IC|>=0.12 in BOTH) Audit ===")
    check_sets = [
        ("20cm_Elig", e20, "u5_ret"),
        ("1to2_Pass", p12, "net_ret_030"),
        ("2to3_Elig", pools["2to3"][pools["2to3"]["elig_v231"]], "net_ret_030"),
        ("3to4_Elig", pools["3to4"][pools["3to4"]["elig_v231"]], "net_ret_030"),
        ("high_Elig", pools["high"][pools["high"]["elig_v231"]], "net_ret_030"),
        ("fangong_Union22", pools["fangong"][pools["fangong"]["in_union22"]], "ret_h5"),
    ]
    for sname, sdf, rcol in check_sets:
        si = sdf[sdf["buy_date"] <= "2024-12-31"]
        so = sdf[sdf["buy_date"] >= "2025-01-01"]
        hits = []
        for c in feat_cols:
            if c not in sdf.columns:
                continue
            xi, ri = pd.to_numeric(si[c], errors="coerce").to_numpy(float), pd.to_numeric(si[rcol], errors="coerce").to_numpy(float)
            xo, ro = pd.to_numeric(so[c], errors="coerce").to_numpy(float), pd.to_numeric(so[rcol], errors="coerce").to_numpy(float)
            oki, oko = np.isfinite(xi) & np.isfinite(ri), np.isfinite(xo) & np.isfinite(ro)
            if oki.sum() < 12 or oko.sum() < 10 or np.std(xi[oki]) < 1e-12 or np.std(xo[oko]) < 1e-12:
                continue
            rho_i = float(spearmanr(xi[oki], ri[oki])[0])
            rho_o = float(spearmanr(xo[oko], ro[oko])[0])
            if np.isfinite(rho_i) and np.isfinite(rho_o) and rho_i * rho_o > 0 and min(abs(rho_i), abs(rho_o)) >= 0.12:
                hits.append((c, round(rho_i, 3), round(rho_o, 3), round(min(abs(rho_i), abs(rho_o)), 3)))
        hits.sort(key=lambda x: x[3], reverse=True)
        print(f"  {sname:16s} (IS n={len(si):3d}, OOS n={len(so):3d}): same-sign hits (|IC|>=0.12 both) = {hits[:8]}")


if __name__ == "__main__":
    main()

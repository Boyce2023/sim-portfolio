#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
stage0_parity_and_audit.py
Stage 0: Exact V23.2 (U5_Full_20TrOnly) Baseline Parity Verification & Cache Inspection.
Read-only on all upstream caches and engines. Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (DEEP_DIR, V231_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import step3_v231_merged_verification as s3_deep  # noqa: E402

FUSION_WINS = s3_deep.FUSION_WINS

# Exact V23.2 (U5_Full_20TrOnly) configs from step3_v231_merged_verification.py
V232_STRAT_CFGS = {
    "3to4": (
        {
            "strip_imm": {"risk_thr": 1},
            "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True},
            "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080},
            "override_base_guard": True,
        },
        True,
    ),
    "20cm": (
        {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}},
        True,
    ),
    "2to3": (
        {
            "unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}},
            "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02},
        },
        True,
    ),
    "4to5": ({}, True),
}


def build_v232_pools(c_assets: dict[str, Any], fees: tuple[str, ...] = ("030", "050", "080")) -> dict[str, Any]:
    elig_lk = s3_deep.build_elig_lookup(c_assets)
    return s3_deep.build_upgraded_v231_pools(c_assets, elig_lk, V232_STRAT_CFGS, fees=fees, dyn_reselect=set())


def main() -> None:
    t0 = time.time()
    print("[Stage 0] Loading research_assets_full.pkl ...", flush=True)
    c_full = pickle.load(open(DEEP_DIR / "_cache/research_assets_full.pkl", "rb"))
    deep_sum = json.load(open(DEEP_DIR / "summary.json", "r", encoding="utf-8"))

    cal_5y = c_full["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    c300, c1k = c_full["c300_ret"], c_full["c1k_ret"]
    px_full = c_full["px"]

    vp_v232 = build_v232_pools(c_full, fees=("030", "050", "080"))
    with open(CACHE_DIR / "vp_v232_full.pkl", "wb") as f:
        pickle.dump(vp_v232, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 1. Exact parity check at 30bps
    sr_030 = sim.run_ten_strategy_single_slot(
        cal_5y, px_full, vp_v232, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030"
    )
    sr_080sw = sim.run_ten_strategy_single_slot(
        cal_5y, px_full, vp_v232, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="080", preempt_extra_bps=30.0
    )

    ref_u5 = deep_sum["merged_v231_comparison"]["U5_Full_20TrOnly"]["windows"]
    print("\n=== PARITY CHECK vs summary.json (U5_Full_20TrOnly @ 30bps) ===", flush=True)
    for wn, lo, hi, ex9 in FUSION_WINS:
        m = met.eval_window_metrics(
            sr_030["dr"], cal_arr, c300, c1k, sr_030["trades_df"], lo, hi, ex924=ex9,
            hold_mask=sr_030["hold_mask"], trade_segs=sr_030["trade_segs"],
        )
        r = ref_u5[wn]
        nav_diff = abs(m["nav"] - r["nav"])
        ex3_diff = abs(m["ex3_mult"] - r["ex3_mult"])
        n_diff = abs(m["n"] - r["n"])
        print(f"  {wn:14s}: n={m['n']} (ref={r['n']}) | nav={m['nav']:.4f} (ref={r['nav']:.4f}, diff={nav_diff:.6f}) | ex3={m['ex3_mult']:.4f} (diff={ex3_diff:.6f})")
        assert n_diff == 0 and nav_diff / max(1.0, r["nav"]) < 1e-8 and ex3_diff / max(1.0, r["ex3_mult"]) < 1e-8

    # Check 80bps+swap30 parity
    ref_80sw = [x for x in deep_sum["slippage_stress"] if x["model"] == "U5_Full_20TrOnly" and x["fee"] == "080bps(+swap30)"][0]
    m80_5y = met.eval_window_metrics(
        sr_080sw["dr"], cal_arr, c300, c1k, sr_080sw["trades_df"], "2021-11-16", "2026-11-16",
        hold_mask=sr_080sw["hold_mask"], trade_segs=sr_080sw["trade_segs"],
    )
    m80_oos = met.eval_window_metrics(
        sr_080sw["dr"], cal_arr, c300, c1k, sr_080sw["trades_df"], "2025-01-01", "2026-11-16",
        hold_mask=sr_080sw["hold_mask"], trade_segs=sr_080sw["trade_segs"],
    )
    print(f"\n  [080bps+swap30] 5Y nav={m80_5y['nav']:.4f} (ref={ref_80sw['full_nav']:.4f}), OOS nav={m80_oos['nav']:.4f} (ref={ref_80sw['oos_nav']:.4f})")
    assert abs(m80_5y["nav"] - ref_80sw["full_nav"]) / ref_80sw["full_nav"] < 1e-8
    assert abs(m80_oos["nav"] - ref_80sw["oos_nav"]) / ref_80sw["oos_nav"] < 1e-8

    # 2. Build trunc2024 V23.2 pools and check parity <= 2024-12-16
    c_tr = pickle.load(open(DEEP_DIR / "_cache/research_assets_trunc2024.pkl", "rb"))
    vp_v232_tr = build_v232_pools(c_tr, fees=("030", "080"))
    with open(CACHE_DIR / "vp_v232_trunc2024.pkl", "wb") as f:
        pickle.dump(vp_v232_tr, f, protocol=pickle.HIGHEST_PROTOCOL)

    sr_tr = sim.run_ten_strategy_single_slot(
        c_tr["cal_5y"], c_tr["px"], vp_v232_tr, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030"
    )
    safe_dt = "2024-12-16"
    safe_idx = c_tr["cal_5y"].index(safe_dt)
    dr_diff = float(np.max(np.abs(sr_030["dr"][:safe_idx + 1] - sr_tr["dr"][:safe_idx + 1])))
    assert dr_diff == 0.0, f"Baseline trunc diff: {dr_diff}"
    print(f"\n  [TRUNC PARITY <= {safe_dt}] max_dr_diff={dr_diff:.1f} [PASS]")

    # 3. Inspect why pool6 vs elig_pools differ for pry and others
    p6 = vp_v232["pools_by_fee"]["030"]["pool6"]
    ut = vp_v232["pools_by_fee"]["030"]["ut_df"]
    print("\n=== INSPECT pry p6 vs elig_pools ===")
    p6_pry = p6[p6["strategy"] == "pry"]
    ep_pry = c_full["elig_pools"]["pry"]
    print("p6_pry dates/codes:")
    print(p6_pry[["buy_date", "code6", "name", "tier", "score", "net_ret"]].to_string(index=False))
    print("ep_pry unique buy_dates:", sorted(ep_pry["buy_date"].astype(str).str[:10].unique()))

    # 4. Check taken trades by strategy & tier in V23.2 baseline
    tdf = sr_030["trades_df"]
    print("\n=== V23.2 TAKEN TRADES BY STRATEGY & TIER (FULL_5Y, 30bps) ===")
    print(tdf.groupby(["strategy", "tier"]).agg(
        n=("net_ret", "count"),
        wr=("net_ret", lambda s: round((s > 0).mean() * 100.0, 1)),
        mean_pct=("net_ret", lambda s: round(s.mean() * 100.0, 2)),
        med_pct=("net_ret", lambda s: round(s.median() * 100.0, 2)),
        avg_hold=("hold_days", lambda s: round(s.mean(), 2)),
        comp_mult=("net_ret", lambda s: round(float(np.prod(1.0 + s)), 2)),
    ).to_string())

    print(f"\n[Stage 0 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()

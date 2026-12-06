#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_dev_ablation_v2.py — STRICTLY 2025 DEV (<= 2025-12-31) single-item & LOO ablation (zero 2026 OOS touch)."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
BASE_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_unified_3in1_amp_20261204")
for _p in (str(OUT_DIR), str(BASE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc_base  # noqa: E402
import _u31_scorers_v2 as sc2  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402
import _v2_pit_lib as v2p  # noqa: E402


def main() -> None:
    with open(v2p.CACHE_DIR / "v2_cache_trunc2025.pkl", "rb") as f:
        d_dev = pickle.load(f)
    adjc, _, _, all_dts = sl.load_adjc_and_dates()
    dev_dts = [x for x in all_dts if pdl.DEV_LO <= x <= pdl.DEV_HI]
    ns_dev = sc_base.compute_dev_norm_stats(d_dev)

    specs = [
        ("Base_4in1", set(), None),
        ("+A1_mr(L2+L3)", {"A1_mr"}, None),
        ("+A1_L2_only", {"A1_L2_only"}, None),
        ("+A2_dist", {"A2_dist"}, None),
        ("+A2_nd(L2+L3)", {"A2_nd"}, None),
        ("+A2_nd_L2", {"A2_nd_L2"}, None),
        ("+A2_dist+nd", {"A2_dist", "A2_nd"}, None),
        ("+A2_dist+nd_L2", {"A2_dist", "A2_nd_L2"}, None),
        ("+A3_light", {"A3_light"}, None),
        ("+A4_fake", {"A4_fake"}, None),
        # Combinations on DEV
        ("+A2_dist+A4_fake", {"A2_dist", "A4_fake"}, None),
        ("+A1_L2+A2_dist+A4", {"A1_L2_only", "A2_dist", "A4_fake"}, None),
        ("+A1_mr+A2_dist+A4", {"A1_mr", "A2_dist", "A4_fake"}, None),
        ("+A1_mr+A2_both+A4", {"A1_mr", "A2_dist", "A2_nd_L2", "A4_fake"}, None),
        ("+A1_L2+A2_both+A4", {"A1_L2_only", "A2_dist", "A2_nd_L2", "A4_fake"}, None),
        ("+All5_L2nd", {"A1_mr", "A2_dist", "A2_nd_L2", "A3_light", "A4_fake"}, None),
        ("+All5_L2L3nd", {"A1_mr", "A2_dist", "A2_nd", "A3_light", "A4_fake"}, None),
        ("+A2_dist+A3+A4", {"A2_dist", "A3_light", "A4_fake"}, None),
    ]

    rows = []
    for lbl, act, cfg in specs:
        uni = sc2.build_v2_candidates(d_dev, ns_dev, cfg=cfg, active_v2=act, exit_mode="v11_4b_hybrid", l3_select_mode="batch_1125_1400")
        r30 = sl.simulate_unified_slots(uni, dev_dts, adjc, d_dev["csi300"], d_dev["csi1000"], n_slots=2, fee_bps=30.0, mode="fifo")
        r80 = sl.simulate_unified_slots(uni, dev_dts, adjc, d_dev["csi300"], d_dev["csi1000"], n_slots=2, fee_bps=80.0, mode="fifo")
        ew30 = sl.calc_daily_ew_stats(uni, fee_bps=30.0)
        rows.append({
            "variant": lbl,
            "DEV_n": r30["n"], "DEV_wr": r30["wr_pct"], "DEV_mean": r30["mean_pct"], "DEV_ex3": r30["ex3_pct"],
            "DEV_nav": r30["nav"], "DEV_nav80": r80["nav"], "DEV_mdd": r30["mdd_pct"], "DEV_cal": r30["calmar"],
            "DEV_ew30": ew30["mean_pct"], "DEV_legs": str(r30["leg_counts"]),
        })

    df_dev = pd.DataFrame(rows)
    print("=== 2025 DEV ABLATION (BLIND TO 2026) ===")
    print(df_dev.to_string(index=False))
    df_dev.to_csv(v2p.CACHE_DIR / "dev_ablation_probe.csv", index=False)


if __name__ == "__main__":
    main()

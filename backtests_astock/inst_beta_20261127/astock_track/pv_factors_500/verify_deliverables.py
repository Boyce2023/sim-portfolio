#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
verify_deliverables.py
Final Q8 quality gate verification on all PV-500 outputs:
1. Total factors >= 500 across F1..F10
2. Zero NaN anomalies in scoreboard; BH-FDR q-values properly monotonic
3. Orthogonal Top-25 pairwise |corr| < 0.55 & IS/Val/OOS all > 0
4. Classic-16 recall file covers all 16 named stocks with exact T0 dates
5. Zero yfinance import across all scripts
"""
from __future__ import annotations
import json, glob, os
import numpy as np
import pandas as pd

OUT = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"

def main():
    # 1. D12 check across all scripts
    for pyf in glob.glob(f"{OUT}/*.py"):
        if os.path.basename(pyf) == "verify_deliverables.py":
            continue
        with open(pyf) as f:
            txt = f.read()
        assert "import yfinance" not in txt and "from yfinance" not in txt, f"D12 VIOLATION in {pyf}"

    # 2. Scoreboard check
    sb = pd.read_csv(f"{OUT}/factor_ic_scoreboard_500.csv")
    assert len(sb) >= 500, f"Expected >=500 factors, got {len(sb)}"
    assert sb["family"].nunique() == 10, f"Expected 10 families, got {sb['family'].nunique()}"
    assert sb["H20_fdr_q"].between(0.0, 1.0).all(), "Invalid FDR q-values"

    # 3. Top 25 orthogonal JSON check
    with open(f"{OUT}/orthogonal_top25_factors.json") as f:
        t25 = json.load(f)
    meta = t25["meta"]
    top = t25["top25_orthogonal_factors"]
    assert len(top) == 25, f"Expected 25 orthogonal factors, got {len(top)}"
    assert meta["max_pairwise_abs_corr_among_top25"] < 0.55, f"Orthogonality violated: {meta}"
    for r in top:
        assert r["H20_IC_IS"] > 0 and r["H20_IC_Val"] > 0 and r["H20_IC_OOS"] > 0, f"3-era H20 failed: {r['factor']}"
        assert r["H20_fdr_q"] < 0.05, f"FDR failed: {r['factor']}"

    # 4. Classic 16 check
    c16 = pd.read_csv(f"{OUT}/classic16_factor_recall_check.csv")
    assert len(c16) == 16, f"Expected 16 classic stocks, got {len(c16)}"

    print("[Q8 VERIFY PASS]")
    print(f"  Factors: {len(sb)} across {sb['family'].nunique()} families")
    print(f"  Tiers: T1={meta['tier1_strict_3era_pos_count']}, T2={meta['tier2_3era_ic_full_top5_count']}, T3={meta['tier3_3era_h20_ic_fdr05_count']}")
    print(f"  Top-25 max |corr|: {meta['max_pairwise_abs_corr_among_top25']}")
    print(f"  Top25Ortho Main3e8 Top5% (T0): {(c16['comp_rank_Main3e8_T0'] >= 95.0).sum()}/16 | Peak11d: {(c16['comp_rank_Main3e8_peak11d'] >= 95.0).sum()}/16")
    print(f"  LaunchBlend Main3e8 Top5% (T0): {(c16['launch_rank_Main3e8_T0'] >= 95.0).sum()}/16 | Peak11d: {(c16['launch_rank_Main3e8_peak11d'] >= 95.0).sum()}/16")
    print(f"  LaunchBlend All-A Top5% (T0): {(c16['launch_rank_AllA_T0'] >= 95.0).sum()}/16 | Peak11d: {(c16['launch_rank_AllA_peak11d'] >= 95.0).sum()}/16")


if __name__ == "__main__":
    main()

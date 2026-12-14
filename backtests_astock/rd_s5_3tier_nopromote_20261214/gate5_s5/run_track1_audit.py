#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track1_audit.py — Red-team trade-diff decomposition, redundancy & score-mutation checks."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import pandas as pd
import _g5_helper as gh  # noqa: E402


def main() -> None:
    env = gh.load_track1_env()
    sp = env["specs_map"]

    def _cl(cid: str, trk: str | None = None) -> dict:
        d = dict(sp[cid])
        if trk is not None:
            d["track"] = trk
        return d

    cases = [
        ("INDIV_ANC_ALL", [_cl("G1_ANC_2to3_auth_nf_p10")], "ALL_TIME"),
        ("INDIV_ANC_13T", [_cl("G1_ANC_2to3_auth_nf_p10")], "AMT_13T"),
        ("INDIV_E01_13T", [_cl("G1_E01_2to3_kpl_foc_p10")], "AMT_13T"),
        ("INDIV_REF3_13T", [_cl("G1_REF3_2to3_kpl_c20_p10")], "AMT_13T"),
        ("INDIV_E02_P051015", [_cl("G1_E02_L4_mainop_r8")], "T3_PROG_05_10_15"),
        ("INDIV_E10_13T", [_cl("G1_E10_L4_quant_p3")], "AMT_13T"),
        ("INDIV_E03r5_17T", [_cl("G1_E03_L4_sw_match_r5")], "AMT_17T"),
        ("INDIV_S1c_ALL", [_cl("G2_1to2_S1c_exit0935")], "ALL_TIME"),
        ("INDIV_reopen0_ALL", [_cl("G2_2to3_reopen0_p10")], "ALL_TIME"),
        ("BND4_13T", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E02_L4_mainop_r8", "G2_1to2_S1c_exit0935")], "AMT_13T"),
        ("BND4_P051015", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E02_L4_mainop_r8", "G2_1to2_S1c_exit0935")], "T3_PROG_05_10_15"),
        ("BND1_13T", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_E02_L4_mainop_r8", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")], "AMT_13T"),
        ("BND1_P051015", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_E02_L4_mainop_r8", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")], "T3_PROG_05_10_15"),
        ("BND1_TIERED_HYBRID", [_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM"),
        ("BND2_13T", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_REF3_2to3_kpl_c20_p10", "G1_E02_L4_mainop_r8", "G1_E10_L4_quant_p3", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")], "AMT_13T"),
        ("BND2_P051010", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_REF3_2to3_kpl_c20_p10", "G1_E02_L4_mainop_r8", "G1_E10_L4_quant_p3", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")], "T3_PROG_05_10_10"),
        ("BND2_TIERED_HYBRID", [_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"), _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"), _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM"),
        ("BND3_E03_17T", [_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_REF3_2to3_kpl_c20_p10", "G1_E02_L4_mainop_r8", "G1_E03_L4_sw_match_r5", "G1_E10_L4_quant_p3", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")], "AMT_17T"),
    ]

    all_diffs = []
    for tag, specs, trk in cases:
        res, diffs = gh.run_and_diff_nopromote(env, tag, specs, trk)
        all_diffs.extend(diffs)
        w = res["w8"]
        print(f"[{tag:18s}] P1a={w['P1a_21_24Q3']['nav_80x']:8.2f} Y3={w['Y3_24_26']['nav_80x']/1e6:6.2f}M P2={w['P2_2025']['nav_80x']:6.2f} P3={w['P3_2026_OOS']['nav_80x']:6.2f} P4={w['P4_26H2']['nav_80x']:5.2f} M3={w['M3_Live2Y']['nav_80x']:9.2f} diffs={len(diffs)}")
    df_d = pd.DataFrame(all_diffs)
    df_d.to_csv(CUR / "track1_trade_diffs.csv", index=False)
    print(f"[DONE] Saved track1_trade_diffs.csv ({len(df_d)} rows)")


if __name__ == "__main__":
    main()

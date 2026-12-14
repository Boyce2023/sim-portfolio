#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track1_plateau_and_d15.py — Track 1 plateau verification (1.2/1.3/1.4, 1.6/1.7/1.8, 1.9/2.0/2.1) & D15 audit."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _g5_helper as gh  # noqa: E402
import _s5_metrics as s5m  # noqa: E402
import _s5_portfolio as s5p  # noqa: E402
from _s5_single import _summarize_single_df, eval_single_candidate  # noqa: E402


def make_custom_t3_fn(t1: float, t2: float, t3: float):
    orig = s5m.apply_3tier_switch

    def _fn(delta, keep_mask, dts_buy, amt_t1_T, track: str):
        if track in ("T3_PROG_05_10_15", "T3_PROG_05_10_10", "T3_PROG_00_10_15"):
            d = np.asarray(delta, dtype=float)
            km = None if keep_mask is None else np.asarray(keep_mask, dtype=bool)
            b1 = np.isfinite(amt_t1_T) & (amt_t1_T >= t1) & (amt_t1_T < t2)
            b2 = np.isfinite(amt_t1_T) & (amt_t1_T >= t2) & (amt_t1_T < t3)
            b3 = np.isfinite(amt_t1_T) & (amt_t1_T >= t3)
            w1 = 0.0 if track == "T3_PROG_00_10_15" else 0.5
            w3 = 1.0 if track == "T3_PROG_05_10_10" else 1.5
            wt = np.where(b3, w3, np.where(b2, 1.0, np.where(b1, w1, 0.0)))
            act_km = (b2 | b3) if track == "T3_PROG_00_10_15" else (b1 | b2 | b3)
            return d * wt, (None if km is None else np.where(act_km, km, True))
        return orig(delta, keep_mask, dts_buy, amt_t1_T, track)

    return _fn


def flatten_gate5_row(tag: str, group: str, t1: float, t2: float, t3: float, res: dict[str, Any]) -> dict[str, Any]:
    w = res["w8"]
    row: dict[str, Any] = {
        "tag": tag, "group": group, "mode": res["mode"], "track": res["track"],
        "t1_T": t1, "t2_T": t2, "t3_T": t3,
        "casc_M2": res["casc_n"]["M2"], "casc_M3": res["casc_n"]["M3"],
        "f_251219": res["forensic_251219"],
    }
    for wk, spk in [
        ("P1a", "P1a_21_24Q3"), ("P1b", "P1b_24Q4_924"), ("Y3", "Y3_24_26"),
        ("P2", "P2_2025"), ("P3", "P3_2026_OOS"), ("P4", "P4_26H2"),
        ("M2", "M2_Hist9S"), ("M3", "M3_Live2Y"),
    ]:
        wm = w[spk]
        mg = res["marg"][wk]
        row[f"{wk}_n"] = wm["n"]
        row[f"{wk}_wr"] = wm["wr%"]
        row[f"{wk}_dew"] = wm["dew_avg%"]
        row[f"{wk}_ex1dew"] = wm["exTop1_dew%"]
        row[f"{wk}_med"] = wm["median%"]
        row[f"{wk}_mdd80"] = wm["mdd_80%"]
        row[f"{wk}_mdd120"] = wm["mdd_120%"]
        row[f"{wk}_80x"] = wm["nav_80x"]
        row[f"{wk}_120x"] = wm["nav_120x"]
        row[f"{wk}_c300x"] = wm["c300_x"]
        row[f"{wk}_ex300_80x"] = wm["geo_ex300_80x"]
        row[f"{wk}_ex300_120x"] = wm["geo_ex300_120x"]
        row[f"{wk}_stC80x"] = res["stCasc_80x"][spk]
        row[f"{wk}_st1marg80x"] = res["stTop1_marg_80x"][wk]
        row[f"{wk}_st1all80x"] = wm["stripTop1_80x"]
        row[f"{wk}_dn"] = mg["drop_n"]
        row[f"{wk}_dlr"] = mg["drop_loss_ratio"]
        row[f"{wk}_dmean"] = mg["drop_mean%"]
    return row

def main() -> None:
    t0 = time.time()
    env = gh.load_track1_env()
    st, hub, sp = env["st"], env["hub"], env["specs_map"]
    tox_lu, ov_maps, sfc_map = env["tox_lu"], env["ov_maps"], env["sfc_map"]

    def _cl(cid: str, trk: str | None = None) -> dict[str, Any]:
        d = dict(sp[cid])
        if trk is not None:
            d["track"] = trk
        return d

    bundles = {
        "00_BASE": ([], "ALL_TIME", "BASE"),
        "BND4_Lean3_Ortho": ([_cl("G1_ANC_2to3_auth_nf_p10"), _cl("G1_E02_L4_mainop_r8"), _cl("G2_1to2_S1c_exit0935")], "T3_PROG_05_10_15", "NO_PROMOTE"),
        "BND4_HYB_S1cALL": ([_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM", "NO_PROMOTE"),
        "BND4_PLUS_REF3_HYB": ([_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM", "NO_PROMOTE"),
        "BND4_PLUS_E10_P051015": ([_cl("G2_1to2_S1c_exit0935", "T3_PROG_05_10_15"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM", "NO_PROMOTE"),
        "BND1_TIERED_HYBRID": ([_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM", "NO_PROMOTE"),
        "BND2_TIERED_HYBRID": ([_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"), _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"), _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM", "NO_PROMOTE"),
        "BND3_E03_17T": ([_cl(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_REF3_2to3_kpl_c20_p10", "G1_E02_L4_mainop_r8", "G1_E03_L4_sw_match_r5", "G1_E10_L4_quant_p3", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")], "AMT_17T", "NO_PROMOTE"),
        "BND3_E03_HYB": ([_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"), _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"), _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"), _cl("G1_E03_L4_sw_match_r5", "AMT_17T")], "TIERED_CUSTOM", "NO_PROMOTE"),
    }

    rows: list[dict[str, Any]] = []
    # 1. Core bundles at default 1.3/1.7/2.0T
    for tag, (specs, trk, grp) in bundles.items():
        res = s5p.eval_portfolio_variant(st, hub, tag, specs, trk, "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
        rows.append(flatten_gate5_row(tag, grp, 1.3, 1.7, 2.0, res))

    # 2. Single-cutoff 9-point plateau (1.2/1.3/1.4, 1.6/1.7/1.8, 1.9/2.0/2.1T) on BND4_Lean3_Ortho
    bnd4_uniform = [_cl("G1_ANC_2to3_auth_nf_p10"), _cl("G1_E02_L4_mainop_r8"), _cl("G2_1to2_S1c_exit0935")]
    for trk in ("ALL_TIME", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_16T", "AMT_17T", "AMT_18T", "AMT_19T", "AMT_20T", "AMT_21T"):
        t_val = 0.0 if trk == "ALL_TIME" else float(trk[4:-1]) / 10.0
        res = s5p.eval_portfolio_variant(st, hub, f"BND4_{trk}", bnd4_uniform, trk, "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
        rows.append(flatten_gate5_row(f"BND4_{trk}", "PLATEAU_SINGLE", t_val, t_val, t_val, res))

    # 3. 3-tier shifted plateau grid on BND4_Lean3_Ortho, BND4_PLUS_REF3_HYB, BND1_TIERED_HYBRID, BND2_TIERED_HYBRID
    shifts = [(1.2, 1.7, 2.0), (1.4, 1.7, 2.0), (1.3, 1.6, 2.0), (1.3, 1.8, 2.0), (1.3, 1.7, 1.9), (1.3, 1.7, 2.1)]
    for t1, t2, t3 in shifts:
        s5p.apply_3tier_switch = make_custom_t3_fn(t1, t2, t3)
        for bnm in ("BND4_Lean3_Ortho", "BND4_PLUS_REF3_HYB", "BND1_TIERED_HYBRID", "BND2_TIERED_HYBRID"):
            specs, trk, _ = bundles[bnm]
            tag = f"{bnm}__{t1:.1f}_{t2:.1f}_{t3:.1f}"
            res = s5p.eval_portfolio_variant(st, hub, tag, specs, trk, "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
            rows.append(flatten_gate5_row(tag, "PLATEAU_3TIER", t1, t2, t3, res))
    s5p.apply_3tier_switch = s5m.apply_3tier_switch

    df_out = pd.DataFrame(rows)
    df_out.to_csv(CUR / "s5_gate5_summary.csv", index=False)
    print(f"[TRACK1 PLATEAU DONE in {time.time()-t0:.1f}s] rows={len(df_out)}")
    cols = ["tag", "P1a_80x", "Y3_80x", "Y3_stC80x", "P2_80x", "P3_80x", "P4_80x", "M3_80x", "M3_120x", "M3_stC80x", "M3_st1marg80x", "M3_wr", "M3_ex1dew", "M3_med", "M3_mdd80", "M3_dlr", "casc_M3"]
    print(df_out[cols].to_string(index=False))


if __name__ == "__main__":
    main()

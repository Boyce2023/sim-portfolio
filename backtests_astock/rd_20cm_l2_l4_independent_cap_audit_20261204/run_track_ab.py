#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track_ab.py — Track A (L2_Inst) & Track B (L4_V11_DeepOpen) 100% independent cap/ZT audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _audit_lib as al  # noqa: E402


def _fmt_row(name: str, ev: dict[str, Any]) -> dict[str, Any]:
    d25, o26 = ev["dev_2025"], ev["oos_2026"]
    return {
        "variant": name,
        "DEV_n": d25["n"], "DEV_wr": d25["wr_pct"], "DEV_30b": d25["avg_30bps_pct"], "DEV_80b": d25["avg_80bps_pct"],
        "DEV_ex3": d25["ex3_pct"], "DEV_ew30": d25["daily_ew"]["mean_pct"], "DEV_nav": d25["nav"],
        "DEV_mdd": d25["mdd_pct"], "DEV_cal": d25["calmar"], "DEV_c300": d25["csi300_excess_pp"],
        "OOS_n": o26["n"], "OOS_wr": o26["wr_pct"], "OOS_30b": o26["avg_30bps_pct"], "OOS_80b": o26["avg_80bps_pct"],
        "OOS_ex3": o26["ex3_pct"], "OOS_ew30": o26["daily_ew"]["mean_pct"], "OOS_nav": o26["nav"],
        "OOS_mdd": o26["mdd_pct"], "OOS_cal": o26["calmar"], "OOS_c300": o26["csi300_excess_pp"],
    }


def _pert50(d: dict[str, Any], ns: dict[str, tuple[float, float]], adjc: dict[tuple[str, str], float], all_dts: list[str],
            leg: str, rule: str, base_dev_cal: float, base_oos_cal: float, base_dev_ew: float, base_oos_ew: float) -> dict[str, Any]:
    rng = np.random.default_rng(20261204)
    dev_beat_cal, oos_beat_cal, both_beat_cal, oos_beat_ew = 0, 0, 0, 0
    dev_navs, oos_navs, dev_cals, oos_cals = [], [], [], []
    for _ in range(50):
        lo_p = float(rng.uniform(54.0, 66.0))
        hi_p = float(rng.uniform(90.0, 110.0))
        cand = al.build_leg_candidates(d, ns, leg, rule, lo_p, hi_p)
        ev = al.eval_standalone_d15(cand, d, adjc, all_dts, n_slots=1)
        dc, oc = ev["dev_2025"]["calmar"], ev["oos_2026"]["calmar"]
        de, oe = ev["dev_2025"]["daily_ew"]["mean_pct"], ev["oos_2026"]["daily_ew"]["mean_pct"]
        dev_navs.append(ev["dev_2025"]["nav"]); oos_navs.append(ev["oos_2026"]["nav"])
        dev_cals.append(dc); oos_cals.append(oc)
        if dc > base_dev_cal:
            dev_beat_cal += 1
        if oc > base_oos_cal:
            oos_beat_cal += 1
        if dc > base_dev_cal and oc > base_oos_cal:
            both_beat_cal += 1
        if oe > base_oos_ew:
            oos_beat_ew += 1
    return {
        "n_runs": 50, "dev_beat_cal_cnt": dev_beat_cal, "oos_beat_cal_cnt": oos_beat_cal,
        "both_beat_cal_cnt": both_beat_cal, "oos_beat_ew_cnt": oos_beat_ew,
        "dev_nav_med": round(float(np.median(dev_navs)), 4), "oos_nav_med": round(float(np.median(oos_navs)), 4),
        "dev_cal_med": round(float(np.median(dev_cals)), 2), "oos_cal_med": round(float(np.median(oos_cals)), 2),
    }


def main() -> None:
    d, ns, adjc, all_dts, pit_info = al.load_and_verify_pit_data()
    # Verify exact match of unified base vs rd_20cm_unified_3in1_amp
    u_chk = al.build_filtered_unified_cands(d, ns, "base", "base")
    u_ref = al.sc.build_unified_candidates(d, ns, None, al.FINAL_4_ACT, "v11_4b_hybrid", "batch_1125_1400", True)
    assert len(u_chk) == len(u_ref) and np.allclose(u_chk["score"].to_numpy(), u_ref["score"].to_numpy()), "Unified mismatch!"

    specs_a = [("L2_Base", "base"), ("L2_A1_No60_100_MultiZT2", "no_band_zt2"), ("L2_A2_McapGE100", "ge_hi"), ("L2_A3_No60_100_All", "no_band_all")]
    specs_b = [("L4_Base", "base"), ("L4_B1_No60_100_MultiZT2", "no_band_zt2"), ("L4_B2_No60_100_MultiZT3", "no_band_zt3"), ("L4_B3_No60_100_All", "no_band_all")]

    res_a, res_b, cand_a, cand_b = {}, {}, {}, {}
    rows_a, rows_b = [], []
    for nm, rl in specs_a:
        c = al.build_leg_candidates(d, ns, "L2_Inst", rl)
        cand_a[nm] = c; res_a[nm] = al.eval_standalone_d15(c, d, adjc, all_dts, n_slots=1)
        rows_a.append(_fmt_row(nm, res_a[nm]))
    for nm, rl in specs_b:
        c = al.build_leg_candidates(d, ns, "L4_V11_DeepOpen", rl)
        cand_b[nm] = c; res_b[nm] = al.eval_standalone_d15(c, d, adjc, all_dts, n_slots=1)
        rows_b.append(_fmt_row(nm, res_b[nm]))

    print("\n=== TRACK A: L2_Inst STANDALONE (1-Slot + Daily-EW) ===")
    print(pd.DataFrame(rows_a).to_string(index=False))
    print("\n=== TRACK B: L4_V11_DeepOpen STANDALONE (1-Slot + Daily-EW) ===")
    print(pd.DataFrame(rows_b).to_string(index=False))

    for nm, rl in specs_a[1:]:
        p = _pert50(d, ns, adjc, all_dts, "L2_Inst", rl, res_a["L2_Base"]["dev_2025"]["calmar"], res_a["L2_Base"]["oos_2026"]["calmar"],
                    res_a["L2_Base"]["dev_2025"]["daily_ew"]["mean_pct"], res_a["L2_Base"]["oos_2026"]["daily_ew"]["mean_pct"])
        print(f"  [Pert50 TrackA {nm}] {p}")
    for nm, rl in specs_b[1:]:
        p = _pert50(d, ns, adjc, all_dts, "L4_V11_DeepOpen", rl, res_b["L4_Base"]["dev_2025"]["calmar"], res_b["L4_Base"]["oos_2026"]["calmar"],
                    res_b["L4_Base"]["dev_2025"]["daily_ew"]["mean_pct"], res_b["L4_Base"]["oos_2026"]["daily_ew"]["mean_pct"])
        print(f"  [Pert50 TrackB {nm}] {p}")

    for nm in [x[0] for x in specs_a[1:]]:
        d_dev = al.compute_refill_diff(res_a["L2_Base"]["dev_2025"]["_picked"], res_a[nm]["dev_2025"]["_picked"], cand_a["L2_Base"])
        d_oos = al.compute_refill_diff(res_a["L2_Base"]["oos_2026"]["_picked"], res_a[nm]["oos_2026"]["_picked"], cand_a["L2_Base"])
        print(f"\n[Refill TrackA {nm}] DEV drop={d_dev['dropped_n']}(avg={d_dev['dropped_mean_pct']}%) -> refill={d_dev['refilled_n']}(avg={d_dev['refilled_mean_pct']}%) | "
              f"OOS drop={d_oos['dropped_n']}(avg={d_oos['dropped_mean_pct']}%) -> refill={d_oos['refilled_n']}(avg={d_oos['refilled_mean_pct']}%)")
    for nm in [x[0] for x in specs_b[1:]]:
        d_dev = al.compute_refill_diff(res_b["L4_Base"]["dev_2025"]["_picked"], res_b[nm]["dev_2025"]["_picked"], cand_b["L4_Base"])
        d_oos = al.compute_refill_diff(res_b["L4_Base"]["oos_2026"]["_picked"], res_b[nm]["oos_2026"]["_picked"], cand_b["L4_Base"])
        print(f"\n[Refill TrackB {nm}] DEV drop={d_dev['dropped_n']}(avg={d_dev['dropped_mean_pct']}%) -> refill={d_dev['refilled_n']}(avg={d_dev['refilled_mean_pct']}%) | "
              f"OOS drop={d_oos['dropped_n']}(avg={d_oos['dropped_mean_pct']}%) -> refill={d_oos['refilled_n']}(avg={d_oos['refilled_mean_pct']}%)")


if __name__ == "__main__":
    main()

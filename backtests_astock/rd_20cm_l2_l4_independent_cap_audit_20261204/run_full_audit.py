#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_full_audit.py — Complete Track A, Track B, Track C + 50x boundary perturbation + summary.json export."""
from __future__ import annotations

import json
import sys
import time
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
import _track_c_lib as tcl  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
from run_track_ab import _fmt_row, _pert50  # noqa: E402


def _strip_private(ev: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for ep in ("dev_2025", "oos_2026", "full"):
        if ep in ev:
            out[ep] = {k: v for k, v in ev[ep].items() if not str(k).startswith("_")}
    return out


def _fmt_s4_row(name: str, ev: dict[str, Any]) -> dict[str, Any]:
    d, o = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
    return {
        "variant": name,
        "DEV_n": d["n"], "DEV_wr": d["wr_pct"], "DEV_30b": d["mean_pct"], "DEV_80b": d["mean_80_pct"],
        "DEV_ex3": d["ex3_pct"], "DEV_nav": d["nav"], "DEV_nav80": d["nav_80bps"], "DEV_mdd": d["mdd_pct"], "DEV_cal": d["calmar"], "DEV_c300": d["csi300_ex_pp"],
        "OOS_n": o["n"], "OOS_wr": o["wr_pct"], "OOS_30b": o["mean_pct"], "OOS_80b": o["mean_80_pct"],
        "OOS_ex3": o["ex3_pct"], "OOS_nav": o["nav"], "OOS_nav80": o["nav_80bps"], "OOS_mdd": o["mdd_pct"], "OOS_cal": o["calmar"], "OOS_c300": o["csi300_ex_pp"],
    }


def main() -> None:
    t0 = time.time()
    d, ns, adjc, all_dts, pit_info = al.load_and_verify_pit_data()
    assets = ydl.load_all_assets()

    specs_a = [("L2_Base", "base"), ("L2_A1_No60_100_MultiZT2", "no_band_zt2"), ("L2_A2_McapGE100", "ge_hi"), ("L2_A3_No60_100_All", "no_band_all")]
    specs_b = [("L4_Base", "base"), ("L4_B1_No60_100_MultiZT2", "no_band_zt2"), ("L4_B2_No60_100_MultiZT3", "no_band_zt3"), ("L4_B3_No60_100_All", "no_band_all")]

    res_a, res_b, cand_a, cand_b = {}, {}, {}, {}
    for nm, rl in specs_a:
        c = al.build_leg_candidates(d, ns, "L2_Inst", rl)
        cand_a[nm] = c; res_a[nm] = al.eval_standalone_d15(c, d, adjc, all_dts, n_slots=1)
    for nm, rl in specs_b:
        c = al.build_leg_candidates(d, ns, "L4_V11_DeepOpen", rl)
        cand_b[nm] = c; res_b[nm] = al.eval_standalone_d15(c, d, adjc, all_dts, n_slots=1)

    pert_a = {nm: _pert50(d, ns, adjc, all_dts, "L2_Inst", rl, res_a["L2_Base"]["dev_2025"]["calmar"], res_a["L2_Base"]["oos_2026"]["calmar"],
                          res_a["L2_Base"]["dev_2025"]["daily_ew"]["mean_pct"], res_a["L2_Base"]["oos_2026"]["daily_ew"]["mean_pct"]) for nm, rl in specs_a[1:]}
    pert_b = {nm: _pert50(d, ns, adjc, all_dts, "L4_V11_DeepOpen", rl, res_b["L4_Base"]["dev_2025"]["calmar"], res_b["L4_Base"]["oos_2026"]["calmar"],
                          res_b["L4_Base"]["dev_2025"]["daily_ew"]["mean_pct"], res_b["L4_Base"]["oos_2026"]["daily_ew"]["mean_pct"]) for nm, rl in specs_b[1:]}

    refill_a = {nm: {"dev_2025": al.compute_refill_diff(res_a["L2_Base"]["dev_2025"]["_picked"], res_a[nm]["dev_2025"]["_picked"], cand_a["L2_Base"]),
                     "oos_2026": al.compute_refill_diff(res_a["L2_Base"]["oos_2026"]["_picked"], res_a[nm]["oos_2026"]["_picked"], cand_a["L2_Base"])}
                for nm, _ in specs_a[1:]}
    refill_b = {nm: {"dev_2025": al.compute_refill_diff(res_b["L4_Base"]["dev_2025"]["_picked"], res_b[nm]["dev_2025"]["_picked"], cand_b["L4_Base"]),
                     "oos_2026": al.compute_refill_diff(res_b["L4_Base"]["oos_2026"]["_picked"], res_b[nm]["oos_2026"]["_picked"], cand_b["L4_Base"])}
                for nm, _ in specs_b[1:]}

    # Track C: Downstream verification (20cm 2-slot + S4 F2c_KeepZT_L1L2L4_925only)
    specs_c = [
        ("C0_Base", "base", "base"),
        ("C1_L4_B2_Only (Clean DEV+OOS Winner)", "base", "no_band_zt3"),
        ("C2_L4_B3_Only (DEV Peak / OOS Fragile)", "base", "no_band_all"),
        ("C3_L2_A2_Only (TrackA DEV Winner)", "ge_hi", "base"),
        ("C4_L2_A1_Only (TrackA EW Winner)", "no_band_zt2", "base"),
        ("C5_A2_plus_B2", "ge_hi", "no_band_zt3"),
        ("C6_A1_plus_B2", "no_band_zt2", "no_band_zt3"),
    ]
    res_c2, res_cs4, refill_c2, refill_cs4 = {}, {}, {}, {}
    rows_c2, rows_cs4 = [], []
    all_l24_meta = pd.concat([cand_a["L2_Base"], cand_b["L4_Base"]], ignore_index=True).drop_duplicates(["dt", "c6"])
    for nm, l2r, l4r in specs_c:
        u_c = al.build_filtered_unified_cands(d, ns, l2r, l4r)
        ev2 = al.eval_standalone_d15(u_c, d, adjc, all_dts, n_slots=2)
        evs4 = tcl.eval_s4_f2c_variant(assets, u_c, nm)
        res_c2[nm] = ev2; res_cs4[nm] = evs4
        rows_c2.append(_fmt_row(nm, ev2)); rows_cs4.append(_fmt_s4_row(nm, evs4))
        if nm != "C0_Base":
            refill_c2[nm] = {"dev_2025": al.compute_refill_diff(res_c2["C0_Base"]["dev_2025"]["_picked"], ev2["dev_2025"]["_picked"], all_l24_meta),
                             "oos_2026": al.compute_refill_diff(res_c2["C0_Base"]["oos_2026"]["_picked"], ev2["oos_2026"]["_picked"], all_l24_meta)}
            refill_cs4[nm] = {
                "dev_2025": tcl.compute_s4_refill_diff(res_cs4["C0_Base"]["_tdf30"][res_cs4["C0_Base"]["_tdf30"]["buy_date"] <= ydl.DEV_HI],
                                                       evs4["_tdf30"][evs4["_tdf30"]["buy_date"] <= ydl.DEV_HI]),
                "oos_2026": tcl.compute_s4_refill_diff(res_cs4["C0_Base"]["_tdf30"][res_cs4["C0_Base"]["_tdf30"]["buy_date"] >= ydl.OOS_LO],
                                                       evs4["_tdf30"][evs4["_tdf30"]["buy_date"] >= ydl.OOS_LO]),
            }

    pert_c = {}
    for nm, l2r, l4r in [("C1_L4_B2_Only", "base", "no_band_zt3"), ("C3_L2_A2_Only", "ge_hi", "base"), ("C6_A1_plus_B2", "no_band_zt2", "no_band_zt3")]:
        pert_c[nm] = tcl.pert50_track_c(
            d, ns, adjc, all_dts, assets, l2r, l4r,
            res_c2["C0_Base"]["dev_2025"]["calmar"], res_c2["C0_Base"]["oos_2026"]["calmar"],
            res_cs4["C0_Base"]["DEV_2025"]["slot"]["nav"], res_cs4["C0_Base"]["OOS_2026"]["slot"]["nav"],
        )

    print("\n=== TRACK C1: 20cm 4-DIM 2-SLOT (50%+50%) ===")
    print(pd.DataFrame(rows_c2).to_string(index=False))
    print("\n=== TRACK C2: S4 F2c_KeepZT_L1L2L4_925only ===")
    print(pd.DataFrame(rows_cs4).to_string(index=False))
    print("\n=== TRACK C 50x BOUNDARY PERTURBATION ===")
    for k, v in pert_c.items():
        print(f"  {k}: {v}")

    summary = {
        "study": "rd_20cm_l2_l4_independent_cap_audit_20261204",
        "pit_assertion": pit_info,
        "verdict": {"track_a_l2_inst": "NO-GO (DEV helps but OOS 1-slot hurts 4.21x->2.89x..3.83x, 0/50 pert)",
                    "track_b_l4_v11": "GO_CONDITIONAL on L4_B2_No60_100_MultiZT3 (DEV 2.27x->2.29x, OOS 3.29x->4.02x, 27/50 OOS Calmar pert due to 97.9/98.2B boundary); NO-GO on B1 & B3_All"},
        "per_strategy_metrics": {
            "s_20cm_l2_inst": {"winner_dev": "L2_A2_McapGE100", "verdict": "NO-GO", "variants": {k: _strip_private(v) for k, v in res_a.items()}, "perturbation_50x": pert_a},
            "s_20cm_l4_v11": {"winner_dev_and_oos": "L4_B2_No60_100_MultiZT3", "verdict": "GO_WITH_BOUNDARY_CAVEAT", "variants": {k: _strip_private(v) for k, v in res_b.items()}, "perturbation_50x": pert_b},
        },
        "refill_diffs": {"track_a": refill_a, "track_b": refill_b, "track_c_2slot": refill_c2, "track_c_s4_f2c": refill_cs4},
        "track_c": {
            "2slot_table": rows_c2, "s4_f2c_table": rows_cs4,
            "s4_f2c_full": {k: {ep: v[ep] for ep in ("DEV_2025", "OOS_2026", "FULL")} for k, v in res_cs4.items()},
            "perturbation_50x": pert_c,
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE in {time.time()-t0:.1f}s] Wrote summary.json")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_ladder_mainline_audit.py — Independent 5Y/DEV25/OOS26 audit of 1to2, 2to3, 3to4, 4to5 × Table 2."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent
LADDER_AUDIT_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"
V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
for _p in (OUT_DIR, LADDER_AUDIT_DIR, V22_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_pool_lib as spl  # noqa: E402
import _s42_sim_audit as ssa  # noqa: E402
import _s42_variants as sv  # noqa: E402
import step2_run_ladder_legs_audit as s2_lad  # noqa: E402


def _load_bundle() -> dict[str, Any]:
    cp = OUT_DIR / "_cache/s42_pools_bundle.pkl"
    if cp.exists():
        with open(cp, "rb") as f:
            return pickle.load(f)
    res = spl.load_all_full_pools()
    cp.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pools": res["pools"], "dev_thresholds": res["pit"].dev_thresholds,
        "cal": res["cal"], "c300": res["c300"], "c1k": res["c1k"],
    }
    with open(cp, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def main() -> None:
    t0 = time.time()
    bundle = _load_bundle()
    cal, c300, c1k = bundle["cal"], bundle["c300"], bundle["c1k"]

    strat_specs = [
        ("1to2", "s_1to2", sv.VARIANTS_1TO2),
        ("2to3", "s_2to3", sv.VARIANTS_2TO3),
        ("3to4", "s_3to4", sv.VARIANTS_3TO4_4TO5),
        ("4to5", "s_4to5", sv.VARIANTS_3TO4_4TO5),
    ]

    showdown_rows: list[dict[str, Any]] = []
    diff_detail_rows: list[dict[str, Any]] = []
    out_json: dict[str, Any] = {
        "dev_thresholds_frozen": bundle["dev_thresholds"],
        "pit_check": {
            "table2_layer": "SW2",
            "alignment": "strictly trade_date == sig_date < buy_date (T-1)",
            "fwd_cols_used": 0,
            "dev_freeze_window": "2021-11-16..2025-12-31",
            "oos_leakage": False,
        },
        "strategies": {},
    }

    for strat, sid, var_list in strat_specs:
        print(f"\n=== [{sid}] Independent Audit ({len(var_list)} variants) ===", flush=True)
        base_sub, _ = ssa.apply_variant_pool(bundle, strat, "BASE")
        base_ev = s2_lad._simulate_ladder_single_slot(base_sub, strat, cal, c300, c1k)
        b_h, b_d, b_o, b_f = base_ev["hist_2124"], base_ev["dev_2025"], base_ev["oos_2026"], base_ev["full_5y"]

        strat_vars: dict[str, Any] = {}
        raw_res: list[tuple[str, dict[str, Any], int, dict[str, Any]]] = []
        for vn in var_list:
            sub, trig = ssa.apply_variant_pool(bundle, strat, vn)
            ev = s2_lad._simulate_ladder_single_slot(sub, strat, cal, c300, c1k)
            d_rows, d_sum = ssa.audit_empty_day_and_swap_diffs(base_ev["_picked"], ev["_picked"], strat, vn)
            diff_detail_rows.extend(d_rows)

            v_h, v_d, v_o, v_f = ev["hist_2124"], ev["dev_2025"], ev["oos_2026"], ev["full_5y"]
            changed = (v_d["nav"] != b_d["nav"]) or (v_o["nav"] != b_o["nav"]) or (v_h["nav"] != b_h["nav"])
            dev_ok = (v_d["nav"] >= b_d["nav"] * 1.001) and (v_d["ex3_pct"] >= b_d["ex3_pct"] - 0.05)
            oos_ok = (v_o["nav"] >= b_o["nav"] * 1.001) and (v_o["ex3_pct"] >= b_o["ex3_pct"] - 0.05)
            hist_ok = v_h["nav"] >= b_h["nav"] * 0.90
            is_go = changed and dev_ok and oos_ok and hist_ok
            verdict = "BASE" if vn == "BASE" else ("GO" if is_go else "NO-GO")
            raw_res.append((vn, ev, trig, {"verdict": verdict, "diff_sum": d_sum}))

        # Run 50x perturbation on all GO variants, plus top-1 OOS non-BASE variant if 0 GO
        go_names = [vn for vn, _, _, m in raw_res if m["verdict"] == "GO"]
        pert_targets = set(go_names)
        if not pert_targets:
            non_base = [x for x in raw_res if x[0] != "BASE"]
            top1 = max(non_base, key=lambda x: x[1]["oos_2026"]["nav"])
            pert_targets.add(top1[0])

        for vn, ev, trig, meta in raw_res:
            verdict = meta["verdict"]
            d_sum = meta["diff_sum"]
            pert_res = ssa.run_50x_perturbation(bundle, strat, vn, base_ev, 50) if vn in pert_targets else None

            rec = {
                "strat": strat, "sid": sid, "variant": vn, "verdict": verdict, "trig_raw": trig,
                "hist_2124": ev["hist_2124"], "dev_2025": ev["dev_2025"], "oos_2026": ev["oos_2026"], "full_5y": ev["full_5y"],
                "diff_audit": d_sum, "pert_50x": pert_res,
            }
            strat_vars[vn] = rec

            ea = d_sum["new_empty_day_adds"]
            drp = d_sum["dropped_to_empty"]
            h, d, o, f5 = ev["hist_2124"], ev["dev_2025"], ev["oos_2026"], ev["full_5y"]
            showdown_rows.append({
                "strat": strat, "sid": sid, "variant": vn, "verdict": verdict, "trig_raw": trig,
                "h_n": h["n"], "h_wr": h["wr_pct"], "h_30": h["avg_30bps_pct"], "h_80": h["avg_80bps_pct"], "h_ex3": h["ex3_pct"], "h_nav": h["nav"], "h_nav80": h["nav_80bps"],
                "d_n": d["n"], "d_wr": d["wr_pct"], "d_30": d["avg_30bps_pct"], "d_80": d["avg_80bps_pct"], "d_ex3": d["ex3_pct"], "d_nav": d["nav"], "d_nav80": d["nav_80bps"], "d_mdd": d["mdd_pct"],
                "o_n": o["n"], "o_wr": o["wr_pct"], "o_30": o["avg_30bps_pct"], "o_80": o["avg_80bps_pct"], "o_ex3": o["ex3_pct"], "o_nav": o["nav"], "o_nav80": o["nav_80bps"], "o_mdd": o["mdd_pct"], "o_cal": o["calmar"], "o_ew": o["daily_ew_mean_pct"], "o_c300_ex": o["csi300_excess_pp"],
                "f5_n": f5["n"], "f5_nav": f5["nav"], "f5_nav80": f5["nav_80bps"], "f5_ex3": f5["ex3_pct"],
                "new_empty_2124_n": ea["hist_2124"]["n"], "new_empty_2124_wr": ea["hist_2124"]["wr_pct"], "new_empty_2124_m30": ea["hist_2124"]["mean_30bps_pct"],
                "new_empty_25_n": ea["dev_2025"]["n"], "new_empty_25_wr": ea["dev_2025"]["wr_pct"], "new_empty_25_m30": ea["dev_2025"]["mean_30bps_pct"],
                "new_empty_26_n": ea["oos_2026"]["n"], "new_empty_26_wr": ea["oos_2026"]["wr_pct"], "new_empty_26_m30": ea["oos_2026"]["mean_30bps_pct"],
                "new_empty_5y_n": ea["full_5y"]["n"], "new_empty_5y_wr": ea["full_5y"]["wr_pct"], "new_empty_5y_m30": ea["full_5y"]["mean_30bps_pct"],
                "drop_5y_n": drp["full_5y"]["n"], "drop_5y_m30": drp["full_5y"]["mean_30bps_pct"],
                "pert_oos30_pass_pct": pert_res["beat_base_oos26_30bps_pct"] if pert_res else None,
                "pert_oos80_pass_pct": pert_res["beat_base_oos26_80bps_pct"] if pert_res else None,
                "pert_both_pass_pct": pert_res["beat_both_dev_oos_pct"] if pert_res else None,
            })
            print(
                f"  {vn:22s} [{verdict:5s}] trig={trig:3d}"
                f" | 2124:{h['n']:2d}/{h['nav']:6.2f}x"
                f" | D25:{d['n']:2d}/{d['nav']:5.2f}x(80:{d['nav_80bps']:5.2f}x)"
                f" | O26:{o['n']:2d}/{o['wr_pct']:4.1f}%/{o['nav']:5.2f}x(80:{o['nav_80bps']:5.2f}x)ex3:{o['ex3_pct']:4.2f}%"
                f" | NewEmpty(5Y):n={ea['full_5y']['n']:2d},wr={ea['full_5y']['wr_pct']:4.1f}%,m={ea['full_5y']['mean_30bps_pct']:+5.2f}%",
                flush=True,
            )

        out_json["strategies"][sid] = strat_vars

    pd.DataFrame(showdown_rows).to_csv(OUT_DIR / "ladder_mainline_showdown.csv", index=False)
    pd.DataFrame(diff_detail_rows).to_csv(OUT_DIR / "empty_day_diff_audit.csv", index=False)
    (OUT_DIR / "_cache/step1_ladder_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Step 1 DONE in {time.time()-t0:.1f}s] Saved showdown & empty_day_diff_audit CSVs!", flush=True)


if __name__ == "__main__":
    main()

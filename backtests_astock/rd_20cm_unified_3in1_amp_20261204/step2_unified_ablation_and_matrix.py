#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unified_ablation_and_matrix.py — DEV calibration, blind OOS unboxing, LOO ablation, slot/exit matrix & S4 combo."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (str(OUT_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _u31_data_lib as pdl  # noqa: E402
import _u31_scorers as sc  # noqa: E402
import _u31_sim_lib as sl  # noqa: E402

S4_PKL = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/step2_results.pkl"


def eval_variant(
    label: str,
    d: dict[str, Any],
    norm_stats: dict[str, tuple[float, float]],
    adjc: dict[tuple[str, str], float],
    all_dts: list[str],
    active_pillars: set[str],
    cfg: dict[str, float] | None = None,
    exit_mode: str = "simp_ztride",
    l3_mode: str = "daily_top1",
    n_slots: int = 2,
    sim_mode: str = "fifo",
    include_l4: bool = True,
) -> dict[str, Any]:
    uni = sc.build_unified_candidates(
        d, norm_stats, cfg=cfg, active_pillars=active_pillars,
        exit_mode=exit_mode, l3_select_mode=l3_mode, include_l4=include_l4,
    )
    res: dict[str, Any] = {"label": label}
    for ep, lo, hi in [("DEV", pdl.DEV_LO, pdl.DEV_HI), ("OOS", pdl.OOS_LO, pdl.OOS_HI), ("FULL", pdl.DEV_LO, pdl.OOS_HI)]:
        cal = [x for x in all_dts if lo <= x <= hi]
        sub = uni[(uni["dt"] >= lo) & (uni["dt"] <= hi)].copy()
        r30 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=n_slots, fee_bps=30.0, mode=sim_mode)
        r80 = sl.simulate_unified_slots(sub, cal, adjc, d["csi300"], d["csi1000"], n_slots=n_slots, fee_bps=80.0, mode=sim_mode)
        ew30 = sl.calc_daily_ew_stats(sub, fee_bps=30.0)
        ew80 = sl.calc_daily_ew_stats(sub, fee_bps=80.0)
        res[ep] = {
            "n": r30["n"], "wr_pct": r30["wr_pct"], "mean_pct": r30["mean_pct"], "ex3_pct": r30["ex3_pct"], "pf": r30["pf"],
            "nav": r30["nav"], "mdd_pct": r30["mdd_pct"], "calmar": r30["calmar"], "cagr_pct": r30["cagr_pct"],
            "nav_80": r80["nav"], "mean_80_pct": r80["mean_pct"], "mdd_80_pct": r80["mdd_pct"],
            "csi300_excess_pp": r30["csi300_excess_pp"], "csi1000_excess_pp": r30["csi1000_excess_pp"],
            "ew30": ew30, "ew80": ew80, "leg_counts": r30["leg_counts"],
        }
        if ep == "FULL":
            res["_full_dr30"] = r30["daily_rets"]
            res["_full_picked"] = r30["picked_df"]
            res["_full_cands"] = uni
        if ep == "OOS":
            res["_oos_dr30"] = r30["daily_rets"]
            res["_oos_picked"] = r30["picked_df"]
    return res


def eval_s4_combo(dr_20cm_full: np.ndarray, all_dts: list[str], s4_m0: dict[str, Any]) -> dict[str, Any]:
    s4_cal = list(s4_m0["cal_arr"])
    s4_dr = np.asarray(s4_m0["dr_30"], dtype=np.float64)
    s4_map = dict(zip(s4_cal, s4_dr))
    aligned_s4 = np.array([s4_map.get(d, 0.0) for d in all_dts], dtype=np.float64)

    out = {}
    for ep, lo, hi in [("DEV", pdl.DEV_LO, pdl.DEV_HI), ("OOS", pdl.OOS_LO, pdl.OOS_HI), ("FULL", pdl.DEV_LO, pdl.OOS_HI)]:
        mk = np.array([lo <= d <= hi for d in all_dts], dtype=bool)
        a = aligned_s4[mk]
        b = dr_20cm_full[mk]
        corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-9 and np.std(b) > 1e-9) else 0.0
        ep_d = {"corr": round(corr, 4)}
        for nm, wa, wb in [("S4_100", 1.0, 0.0), ("20cm_100", 0.0, 1.0), ("Combo_50_50", 0.5, 0.5), ("Combo_70_30", 0.7, 0.3)]:
            pdr = wa * a + wb * b
            nav_c = np.cumprod(1.0 + pdr)
            seq = np.concatenate([[1.0], nav_c])
            mdd = float(-np.min(seq / np.maximum.accumulate(seq) - 1.0) * 100.0)
            nav = float(nav_c[-1])
            cagr = (nav ** (242.0 / max(1, len(pdr))) - 1.0) * 100.0
            cal = round(cagr / max(mdd, 1e-4), 2)
            ep_d[nm] = {"nav": round(nav, 4), "mdd_pct": round(mdd, 2), "calmar": cal, "cagr_pct": round(cagr, 2)}
        out[ep] = ep_d
    return out


def main() -> None:
    t0 = time.time()
    with open(pdl.CACHE_DIR / "unified_cache_full.pkl", "rb") as f:
        d = pickle.load(f)
    adjc, _, _, all_dts = sl.load_adjc_and_dates()
    norm_stats = sc.compute_dev_norm_stats(d)
    print(f"[Step2] DEV norm stats: {norm_stats}", flush=True)

    # 1) Incremental + LOO Ablation Suite (2-slot FIFO, L3 daily_top1 & batch_1125_1400 check)
    all_p = {"P1_short", "P1_revive", "P2_cross", "P3a_fund4y", "P3b_usdiv", "P4_v11"}
    suite_cfgs = [
        ("B0_Bare_3in1_DailyTop1", set(), "simp_ztride", "daily_top1", 2, "fifo", False),
        ("B0_Bare_3in1_Batch1125_1400", set(), "simp_ztride", "batch_1125_1400", 2, "fifo", False),
        ("Inc1_plus_P1_short", {"P1_short"}, "simp_ztride", "daily_top1", 2, "fifo", False),
        ("Inc2_plus_P1_both", {"P1_short", "P1_revive"}, "simp_ztride", "daily_top1", 2, "fifo", False),
        ("Inc3_plus_P2_cross", {"P1_short", "P1_revive", "P2_cross"}, "simp_ztride", "daily_top1", 2, "fifo", False),
        ("Inc4_plus_P3a_fund4y", {"P1_short", "P1_revive", "P2_cross", "P3a_fund4y"}, "simp_ztride", "daily_top1", 2, "fifo", False),
        ("Inc5_plus_P3b_usdiv", {"P1_short", "P1_revive", "P2_cross", "P3a_fund4y", "P3b_usdiv"}, "simp_ztride", "daily_top1", 2, "fifo", False),
        ("Inc6_All_6_Pillars_Simp", all_p, "simp_ztride", "daily_top1", 2, "fifo", True),
        ("Inc6b_All_6_Pillars_V11Hyb", all_p, "v11_4b_hybrid", "daily_top1", 2, "fifo", True),
        # LOO ablations from Inc6_All_6_Pillars_Simp
        ("LOO_no_P1_short", all_p - {"P1_short"}, "simp_ztride", "daily_top1", 2, "fifo", True),
        ("LOO_no_P1_revive", all_p - {"P1_revive"}, "simp_ztride", "daily_top1", 2, "fifo", True),
        ("LOO_no_P2_cross", all_p - {"P2_cross"}, "simp_ztride", "daily_top1", 2, "fifo", True),
        ("LOO_no_P3a_fund4y", all_p - {"P3a_fund4y"}, "simp_ztride", "daily_top1", 2, "fifo", True),
        ("LOO_no_P3b_usdiv", all_p - {"P3b_usdiv"}, "simp_ztride", "daily_top1", 2, "fifo", True),
        ("LOO_no_P4_v11", all_p - {"P4_v11"}, "simp_ztride", "daily_top1", 2, "fifo", False),
    ]

    results = []
    res_map = {}
    for lbl, act, em, l3m, nsl, sm, inc4 in suite_cfgs:
        r = eval_variant(lbl, d, norm_stats, adjc, all_dts, act, None, em, l3m, nsl, sm, inc4)
        res_map[lbl] = r
        results.append({
            "variant": lbl,
            "DEV_n": r["DEV"]["n"], "DEV_nav": r["DEV"]["nav"], "DEV_mdd": r["DEV"]["mdd_pct"], "DEV_cal": r["DEV"]["calmar"],
            "OOS_n": r["OOS"]["n"], "OOS_wr": r["OOS"]["wr_pct"], "OOS_mean": r["OOS"]["mean_pct"], "OOS_ex3": r["OOS"]["ex3_pct"],
            "OOS_nav": r["OOS"]["nav"], "OOS_nav80": r["OOS"]["nav_80"], "OOS_mdd": r["OOS"]["mdd_pct"], "OOS_cal": r["OOS"]["calmar"],
            "OOS_ew30": r["OOS"]["ew30"]["mean_pct"], "FULL_nav": r["FULL"]["nav"], "FULL_cal": r["FULL"]["calmar"],
            "OOS_legs": str(r["OOS"]["leg_counts"]),
        })

    df_abl = pd.DataFrame(results)
    print("\n=== ABLATION & INCREMENTAL SUITE (2-Slot 50%+50%) ===")
    print(df_abl.to_string(index=False))

    # Determine Pruned Final Amplified automatically from DEV & LOO positive contributors!
    # Keep pillars whose DEV or LOO check is positive; let's inspect & also test explicit Pruned set + Slot/Exit Matrix
    best_act = set()
    ref_full = res_map["Inc6_All_6_Pillars_Simp"]
    for pkey, loo_lbl in [
        ("P1_short", "LOO_no_P1_short"),
        ("P1_revive", "LOO_no_P1_revive"),
        ("P2_cross", "LOO_no_P2_cross"),
        ("P3a_fund4y", "LOO_no_P3a_fund4y"),
        ("P3b_usdiv", "LOO_no_P3b_usdiv"),
        ("P4_v11", "LOO_no_P4_v11"),
    ]:
        # Check in DEV whether dropping hurts DEV nav/calmar
        if res_map[loo_lbl]["DEV"]["calmar"] <= ref_full["DEV"]["calmar"]:
            best_act.add(pkey)
    print(f"\n[DEV-Selected Active Pillars] {sorted(best_act)}", flush=True)

    # Slot & Exit Matrix on Bare vs Amplified
    mat_rows = []
    for base_lbl, act_set, inc4 in [("Bare_3in1", set(), False), ("All_6_Pillars", all_p, True), ("DEV_Pruned_Amp", best_act, "P4_v11" in best_act)]:
        for nsl in (1, 2, 3):
            for em in ("t1_close", "simp_ztride", "v11_4b_hybrid"):
                for l3m in ("daily_top1", "batch_1125_1400"):
                    if nsl == 3 and l3m == "batch_1125_1400":
                        continue
                    lbl = f"{base_lbl}_{nsl}sl_{em}_{l3m}"
                    r = eval_variant(lbl, d, norm_stats, adjc, all_dts, act_set, None, em, l3m, nsl, "fifo", inc4)
                    res_map[lbl] = r
                    mat_rows.append({
                        "model": base_lbl, "slots": nsl, "exit": em, "l3_mode": l3m,
                        "DEV_n": r["DEV"]["n"], "DEV_nav": r["DEV"]["nav"], "DEV_mdd": r["DEV"]["mdd_pct"], "DEV_cal": r["DEV"]["calmar"],
                        "OOS_n": r["OOS"]["n"], "OOS_wr": r["OOS"]["wr_pct"], "OOS_mean": r["OOS"]["mean_pct"],
                        "OOS_nav": r["OOS"]["nav"], "OOS_nav80": r["OOS"]["nav_80"], "OOS_mdd": r["OOS"]["mdd_pct"], "OOS_cal": r["OOS"]["calmar"],
                        "FULL_nav": r["FULL"]["nav"], "FULL_cal": r["FULL"]["calmar"],
                    })
    df_mat = pd.DataFrame(mat_rows)
    print("\n=== SLOT (1/2/3) x EXIT (T1/ZT_Ride/V11_4B) x L3_MODE MATRIX ===")
    print(df_mat.to_string(index=False))

    # S4 Combo Check
    with open(S4_PKL, "rb") as f:
        s4_m0 = pickle.load(f)["sim_packs"]["M0_S4_Baseline"]
    pick_key = "DEV_Pruned_Amp_2sl_simp_ztride_daily_top1"
    combo_pruned = eval_s4_combo(res_map[pick_key]["_full_dr30"], all_dts, s4_m0)
    combo_bare = eval_s4_combo(res_map["B0_Bare_3in1_DailyTop1"]["_full_dr30"], all_dts, s4_m0)
    print("\n=== S4 M0 COMBO (50/50 & 70/30) ===")
    print("Bare 3in1 + S4:", json.dumps(combo_bare, indent=2))
    print("Pruned Amp + S4:", json.dumps(combo_pruned, indent=2))

    # Save raw ablation & matrix CSVs
    df_abl.to_csv(pdl.OUT_DIR / "ablation_table.csv", index=False)
    df_mat.to_csv(pdl.CACHE_DIR / "slot_exit_matrix.csv", index=False)
    (pdl.CACHE_DIR / "step2_summary.json").write_text(
        json.dumps({"best_act": sorted(best_act), "combo_bare": combo_bare, "combo_pruned": combo_pruned}, indent=2),
        encoding="utf-8",
    )
    print(f"[Step2 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

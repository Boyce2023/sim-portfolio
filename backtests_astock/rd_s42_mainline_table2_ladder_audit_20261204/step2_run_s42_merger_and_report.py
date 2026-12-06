#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_s42_merger_and_report.py — S4.2 single-slot merger showdown, 50x perts, summary.json & report.md."""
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
SIM = OUT_DIR.parent.parent
S41_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
LADDER_AUDIT_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"
V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
for _p in (OUT_DIR, S41_DIR, YF_DIR, LADDER_AUDIT_DIR, V22_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_merger_lib as sml  # noqa: E402
import _s42_sim_audit as ssa  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import step2_run_ladder_legs_audit as s2_lad  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402

EXTRA_PERT_TARGETS = {
    "1to2": ["R1_RevBonus_15", "R2_Top20Pen_8", "R2_MidPen_15", "R3_RevTilt_Strong"],
    "2to3": ["U1_MidPen_6", "U2_Siphon_q80_Pen6", "U3_UShapeTilt_Mild", "U4_Combo_PureSub_q80_6"],
    "3to4": ["F1_DropWeak50", "F2_WeakPen_10", "F3_MktWeakPen_5"],
    "4to5": ["F1_DropWeak50", "F2_WeakPen_10", "F3_MktWeakPen_5"],
}

S42_SCENARIOS = [
    ("S4.2_BASE", {}),
    ("S4.2+1to2_R1_RevBonus_15", {"1to2": "R1_RevBonus_15"}),
    ("S4.2+1to2_R1_RevBonus_25", {"1to2": "R1_RevBonus_25"}),
    ("S4.2+1to2_R2_Top20Pen_15", {"1to2": "R2_Top20Pen_15"}),
    ("S4.2+1to2_R2_MidPen_15", {"1to2": "R2_MidPen_15"}),
    ("S4.2+1to2_R3_RevTilt_Strong", {"1to2": "R3_RevTilt_Strong"}),
    ("S4.2+2to3_U1_MidPen_6", {"2to3": "U1_MidPen_6"}),
    ("S4.2+2to3_U2_Siphon_q80_Pen6", {"2to3": "U2_Siphon_q80_Pen6"}),
    ("S4.2+2to3_U3_UShapeTilt_Mild", {"2to3": "U3_UShapeTilt_Mild"}),
    ("S4.2+2to3_U4_Combo_q80_6", {"2to3": "U4_Combo_PureSub_q80_6"}),
    ("S4.2+3to4_F1_DropWeak50", {"3to4": "F1_DropWeak50"}),
    ("S4.2+4to5_F1_DropWeak50", {"4to5": "F1_DropWeak50"}),
    ("S4.2+Best2to3_3to4_4to5", {"2to3": "U4_Combo_PureSub_q80_6", "3to4": "F1_DropWeak50", "4to5": "F1_DropWeak50"}),
]


def _s42_trade_diff(base_tdf: pd.DataFrame, var_tdf: pd.DataFrame, lo: str, hi: str) -> str:
    b = base_tdf[(base_tdf["buy_date"] >= lo) & (base_tdf["buy_date"] <= hi)] if not base_tdf.empty else base_tdf
    v = var_tdf[(var_tdf["buy_date"] >= lo) & (var_tdf["buy_date"] <= hi)] if not var_tdf.empty else var_tdf
    bk = set(zip(b["buy_date"], b["code6"])) if not b.empty else set()
    vk = set(zip(v["buy_date"], v["code6"])) if not v.empty else set()
    return f"-{len(bk - vk)}/+{len(vk - bk)}"


def main() -> None:
    t0 = time.time()
    bundle = pickle.load(open(OUT_DIR / "_cache/s42_pools_bundle.pkl", "rb"))
    b_s41 = pickle.load(open(S41_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    j1 = json.loads((OUT_DIR / "_cache/step1_ladder_results.json").read_text(encoding="utf-8"))
    cal, c300, c1k = bundle["cal"], bundle["c300"], bundle["c1k"]

    # 1. Fill 50x perturbation for all key candidates
    print("[Step 2.1] Running 50x paired perturbations on key candidates...", flush=True)
    for strat, vlist in EXTRA_PERT_TARGETS.items():
        sid = f"s_{strat}"
        base_sub, _ = ssa.apply_variant_pool(bundle, strat, "BASE")
        base_ev = s2_lad._simulate_ladder_single_slot(base_sub, strat, cal, c300, c1k)
        for vn in vlist:
            rec = j1["strategies"][sid][vn]
            if rec.get("pert_50x") is None:
                rec["pert_50x"] = ssa.run_50x_perturbation(bundle, strat, vn, base_ev, 50)
            pr = rec["pert_50x"]
            print(f"  {sid:6s} {vn:22s} | 2124:{pr['beat_base_2124_pct']:5.1f}% D25:{pr['beat_base_dev25_pct']:5.1f}% O26_30:{pr['beat_base_oos26_30bps_pct']:5.1f}% O26_80:{pr['beat_base_oos26_80bps_pct']:5.1f}% Both:{pr['beat_both_dev_oos_pct']:5.1f}%", flush=True)

    # Update showdown CSV with filled perturbation rates
    sd_df = pd.read_csv(OUT_DIR / "ladder_mainline_showdown.csv")
    for i, r in sd_df.iterrows():
        pr = j1["strategies"][r["sid"]][r["variant"]].get("pert_50x")
        if pr:
            sd_df.at[i, "pert_oos30_pass_pct"] = pr["beat_base_oos26_30bps_pct"]
            sd_df.at[i, "pert_oos80_pass_pct"] = pr["beat_base_oos26_80bps_pct"]
            sd_df.at[i, "pert_both_pass_pct"] = pr["beat_both_dev_oos_pct"]
    sd_df.to_csv(OUT_DIR / "ladder_mainline_showdown.csv", index=False)

    # 2. S4.2 Single-Slot Merger Showdown
    print("\n[Step 2.2] Running S4.2 (4to5 > 1to2) 9-strategy single-slot merger showdown...", flush=True)
    assets = ydl.load_all_assets()
    bps_lu = assets["bps_lu"]
    rk = s2b.make_custom_rank_key(sml.S42_PRIO, "s4_default", None)

    s42_res: dict[str, Any] = {}
    base_tdf2526 = base_tdf2124 = None
    best_trades_df = None

    for nm, ov in S42_SCENARIOS:
        d30, d80 = sml.build_s42_override_df(bundle, b_s41, bps_lu, ov)
        s30, s80 = s2b.run_9strat_slot_sim(assets, d30, d80, rk)
        ev = yml.eval_sim_dual_epochs(nm, s30, s80)
        h21 = sml.sim_2124_legacy_s42(bundle, d30, d80)
        d25, o26 = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
        tdf_2526 = s30["tdf"]
        tdf_2124 = h21["tdf"]
        if nm == "S4.2_BASE":
            base_tdf2526 = tdf_2526
            base_tdf2124 = tdf_2124
            best_trades_df = pd.concat([
                tdf_2124.assign(epoch="hist_2124"),
                tdf_2526[tdf_2526["buy_date"] <= "2025-12-31"].assign(epoch="dev_2025"),
                tdf_2526[tdf_2526["buy_date"] >= "2026-01-01"].assign(epoch="oos_2026"),
            ], ignore_index=True)

        diff21 = _s42_trade_diff(base_tdf2124, tdf_2124, "2021-11-16", "2024-12-31")
        diff25 = _s42_trade_diff(base_tdf2526, tdf_2526, "2025-02-13", "2025-12-31")
        diff26 = _s42_trade_diff(base_tdf2526, tdf_2526, "2026-01-01", "2026-12-03")
        emp21 = len(tdf_2124) - len(base_tdf2124)
        emp25 = d25["n"] - s42_res["S4.2_BASE"]["dev_2025"]["n"] if "S4.2_BASE" in s42_res else 0
        emp26 = o26["n"] - s42_res["S4.2_BASE"]["oos_2026"]["n"] if "S4.2_BASE" in s42_res else 0

        s42_res[nm] = {
            "overrides": ov,
            "hist_2124": {k: v for k, v in h21.items() if k != "tdf"},
            "dev_2025": d25,
            "oos_2026": o26,
            "diff_2124": diff21, "diff_2025": diff25, "diff_2026": diff26,
            "net_trade_delta": {"2124": emp21, "2025": emp25, "2026": emp26},
        }
        print(
            f"  {nm:30s} | 2124:{h21['n']:3d}/{h21['nav']:7.2f}x(80:{h21['nav_80bps']:6.2f}x) [{diff21}]"
            f" | D25:{d25['n']:2d}/{d25['nav']:6.2f}x(80:{d25['nav_80bps']:5.2f}x)mdd:{d25['mdd_pct']:5.2f}% [{diff25}]"
            f" | O26:{o26['n']:2d}/{o26['nav']:6.2f}x(80:{o26['nav_80bps']:6.2f}x)ex3:{o26['ex3_pct']:4.2f}%mdd:{o26['mdd_pct']:5.2f}% [{diff26}]",
            flush=True,
        )

    best_trades_df.to_csv(OUT_DIR / "trades_best.csv", index=False)

    # Save step2 cache for report & gate summary builder
    with open(OUT_DIR / "_cache/step2_merged_results.json", "w", encoding="utf-8") as f:
        json.dump({"j1": j1, "s42_res": s42_res}, f, indent=2, ensure_ascii=False)
    print(f"\n[Step 2 DONE in {time.time()-t0:.1f}s] Saved step2_merged_results.json & trades_best.csv", flush=True)


if __name__ == "__main__":
    main()

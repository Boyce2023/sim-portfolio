#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_export_deliverables.py — Export summary.json & trades_best.csv from frozen Step 4 cache."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
REDLIGHT_SUM = OUT_DIR.parent / "rd_v25_redlight_rebuild_20261203" / "summary.json"


def _pack_ep(ep: dict) -> dict:
    return {k: ep.get(k) for k in (
        "n", "n_trades", "wr_pct", "mean_pct", "med_pct", "plr",
        "ex3_mean_pct", "nav", "csi_nav", "excess_pp", "mdd_pct",
        "sharpe", "calmar", "sel_alpha_simp_pp", "sel_alpha_o2_pp", "sel_alpha_ew_pp",
    ) if k in ep}


def main() -> None:
    s4 = json.loads((CACHE_DIR / "step4_vault_results.json").read_text(encoding="utf-8"))
    hyp = json.loads((CACHE_DIR / "hypothesis_registry.json").read_text(encoding="utf-8"))
    slots = pickle.load(open(CACHE_DIR / "best_slot_trades.pkl", "rb"))
    rl = json.loads(REDLIGHT_SUM.read_text(encoding="utf-8"))["target1_20cm"]

    best_df = slots["ArchA_Rule4_Simple2"].copy()
    keep_cols = [
        "dt", "c6", "name", "open_ret", "prev_amt_yi", "prev_seal_ratio",
        "prev_zt_cnt_60d", "prev_mkt20_zt", "mkt20_yz0925",
        "simp_exit_date", "simp_exit_hhmm", "simp_exit_reason",
        "simp_ret_030", "simp_ret_080", "o2t1c_ret_030",
    ]
    out_df = best_df[keep_cols].rename(columns={"dt": "buy_date", "c6": "code6"})
    out_df.to_csv(OUT_DIR / "trades_best.csv", index=False, encoding="utf-8")

    m_a1 = s4["models"]["ArchA_Rule4_Simple2"]
    s30, e30, s80 = m_a1["r30"]["slot"], m_a1["r30"]["daily_ew"], m_a1["r80"]["slot"]
    rob_a1 = s4["robustness"]["ArchA_Rule4"]
    q4_df = best_df[best_df["dt"] >= "2026-10-01"]
    q4_list = [
        {"buy_date": r["dt"], "code6": r["c6"], "name": r["name"], "exit_date": r["simp_exit_date"], "ret_030_pct": round(float(r["simp_ret_030"]) * 100, 2)}
        for r in q4_df.to_dict("records")
    ]

    verdicts = {
        "Archetype_A_1to2_WeakDiv": "GO (ArchA_Rule4_Simple2: 8 DOF, 0 ML, N/D=15.0, VAULT +3.67%, ex3 +2.18%, 80bps +3.15%, sel +3.36pp, pert=1.00, cliff=1.16pp, PBO=0.20, drift=0.0)",
        "Archetype_A_Scorecard": "NO-GO (ArchA_SC4_Simple2: 累计悬崖 2.65pp > 2.50pp, VAULT +1.80% / ex3 +0.88% 显著弱于 Rule4)",
        "Archetype_A_IntradayV232": "NO-GO (ArchA_Rule4_V232: 多6个自由度且VAULT +2.93% < Simple2 +3.67%)",
        "Archetype_B_1to2_HighOpen": "NO-GO (ArchB_SC4_Simple2: VAULT +0.29%, ex3 -0.97%, 80bps -0.22%, nav=0.76x, csi300超额 -26.86pp, sel -0.03pp)",
        "Archetype_C_2to3_HighOpen": "NO-GO (ArchC_Bare_P3_P8 VAULT ex3 -3.68% / nav=0.94x; ArchC_Amt3_Sw2 VAULT -2.71% / ex3 -5.07% / nav=0.51x)",
        "Merged_Sleeves_A_B": "NO-GO (Sleeve_A1_B1 / Sleeve_A3_B1 均被 ArchB 拖累, VAULT ex3 跌至 +0.70%~+0.76%, 回撤放大至 46.5%~49.6%)",
    }

    summary = {
        "study": "rd_20cm_divergence_2to3_rebuild_20261204",
        "champion": "ArchA_Rule4_Simple2",
        "verdicts": verdicts,
        "gate_v3": {
            "hypothesis": hyp["archetype_a"] + " " + hyp["overall_hypothesis"],
            "invalidation_rule": hyp["invalidation_rule"],
            "ablation_verified": True,
            "n_trades": m_a1["n_slot"],
            "tuned_dof": m_a1["tuned_dof"],
            "hygiene_gates": 6,
            "n_over_dof": m_a1["n_over_dof_slot"],
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": rob_a1["max_param_neighbor_jump_pp"],
            "selection_alpha_oos_pp": s30["VAULT_25_26"]["sel_alpha_simp_pp"],
            "truncation_drift": m_a1["truncation_drift"],
            "perturbation_pass_rate": rob_a1["perturbation_pass_rate"],
            "pbo": rob_a1["pbo_is"]["pbo"],
        },
        "d15_metrics": {
            "daily_ew": {ep: _pack_ep(e30[ep]) for ep in ("IS_21_24", "VAULT_25_26", "Y2025", "Y2026", "Q4_2026", "FULL")},
            "slot": {ep: _pack_ep(s30[ep]) for ep in ("IS_21_24", "VAULT_25_26", "Y2025", "Y2026", "Q4_2026", "FULL")},
            "oos": {**_pack_ep(s30["VAULT_25_26"]), "oos_ew_pct": e30["VAULT_25_26"]["mean_pct"], "oos_80bps_pct": s80["VAULT_25_26"]["mean_pct"]},
            "ex3": {"is_pct": s30["IS_21_24"]["ex3_mean_pct"], "oos_pct": s30["VAULT_25_26"]["ex3_mean_pct"], "oos_ew_pct": e30["VAULT_25_26"]["ex3_mean_pct"], "oos_80bps_pct": s80["VAULT_25_26"]["ex3_mean_pct"], "full_pct": s30["FULL"]["ex3_mean_pct"]},
            "csi300_excess": {"is_pp": s30["IS_21_24"]["excess_pp"], "oos_pp": s30["VAULT_25_26"]["excess_pp"], "oos_ew_pp": e30["VAULT_25_26"]["excess_pp"], "full_pp": s30["FULL"]["excess_pp"]},
            "stress_80bps": {ep: _pack_ep(s80[ep]) for ep in ("IS_21_24", "VAULT_25_26", "Y2025", "Y2026", "Q4_2026", "FULL")},
        },
        "all_models": {nm: {"tuned_dof": v["tuned_dof"], "n_pool": v["n_pool"], "n_slot": v["n_slot"], "n_over_dof_slot": v["n_over_dof_slot"], "truncation_drift": v["truncation_drift"], "IS_21_24": _pack_ep(v["r30"]["slot"]["IS_21_24"]), "VAULT_25_26": _pack_ep(v["r30"]["slot"]["VAULT_25_26"]), "VAULT_EW": _pack_ep(v["r30"]["daily_ew"]["VAULT_25_26"]), "VAULT_80bps": _pack_ep(v["r80"]["slot"]["VAULT_25_26"]), "Y2025": _pack_ep(v["r30"]["slot"]["Y2025"]), "Y2026": _pack_ep(v["r30"]["slot"]["Y2026"]), "Q4_2026": _pack_ep(v["r30"]["slot"]["Q4_2026"]), "FULL": _pack_ep(v["r30"]["slot"]["FULL"])} for nm, v in s4["models"].items()},
        "loo_ablation": s4["loo"],
        "robustness": s4["robustness"],
        "recent_q4_2026_trades": q4_list,
        "head_to_head_vs_legacy": {
            "20cm_V25_Orig_59DOF": {"dof": 59, "ml_rules": 28, "n_slot": 163, "n_over_dof": 2.76, "oos_to_1203": rl["20cm_V25_Orig_59DOF"]["epochs_030"]["OOS_25_26_TO_1203"], "q4_recent": rl["20cm_V25_Orig_59DOF"]["epochs_030"]["E4_Q4_RECENT"]},
            "Lite_Pure5F_Simple2_10DOF": {"dof": 10, "ml_rules": 0, "n_slot": 150, "n_over_dof": 15.0, "oos_to_1203": rl["Lite_Pure5F_Simple2"]["epochs_030"]["OOS_25_26_TO_1203"], "oos_80bps_to_1203": rl["Lite_Pure5F_Simple2"]["epochs_080"]["OOS_25_26_TO_1203"], "q4_recent": rl["Lite_Pure5F_Simple2"]["epochs_030"]["E4_Q4_RECENT"]},
            "ArchA_Rule4_Simple2_8DOF": {"dof": 8, "ml_rules": 0, "n_slot": 120, "n_over_dof": 15.0, "oos_to_1203": _pack_ep(s30["VAULT_25_26"]), "oos_80bps_to_1203": _pack_ep(s80["VAULT_25_26"]), "q4_2026": _pack_ep(s30["Q4_2026"])},
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported trades_best.csv ({len(out_df)} rows) & summary.json")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step9b_10cm_dual_fusion_audit.py — Full 10cm 4-Ladder Dual-Table (KPL + ZSXQ PIT) Fusion Audit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from _s7b_common import OUT_DIR  # noqa: E402
import _s9b_dual_lib as s9  # noqa: E402
import _s9b_stage1_variants as st1  # noqa: E402
import _s9b_stage2_verify as st2  # noqa: E402


def _build_csv_rows(s1_res: list[dict[str, Any]], s2_res: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    m0_map = {r["strategy"]: r["metrics"] for r in s1_res if r["variant"] == "M0_KPL_Base"}
    for r in s1_res:
        st, vn, m = r["strategy"], r["variant"], r["metrics"]
        m0 = m0_map[st]
        dual_pos = (
            vn not in ("M0_KPL_Base", "M0_Check_W100", "M1_ZSXQ_Replace")
            and (m["y2025_2y"]["nav_80"] > m0["y2025_2y"]["nav_80"] + 1e-6)
            and (m["y2026"]["nav_80"] > m0["y2026"]["nav_80"] + 1e-6)
        )
        for ep in ("full_5y", "pre_cutoff", "last_2y", "y2025_2y", "y2026"):
            me = m[ep]
            rows.append({
                "section": "Stage1_Fusion", "strategy": st, "variant": vn, "epoch": ep,
                "n": me["n"], "wr_pct": me["wr_pct"], "avg_30bps": me["avg_30"], "avg_80bps": me["avg_80"],
                "nav_30bps": me["nav_30"], "nav_80bps": me["nav_80"], "mdd_pct": me["mdd_pct"],
                "dual_pos_80bps": dual_pos, "note": "",
            })
    for nm, sr in s2_res.items():
        for lbl, pr in [("pert_fixed_w", sr["pert_50_fixed_w"]), ("pert_jitter_w", sr["pert_50_jitter_w"])]:
            rows.append({
                "section": "Stage2_Pert50", "strategy": "2to3", "variant": f"{nm}_{lbl}", "epoch": "2y",
                "n": 50, "wr_pct": pr["paired_vs_same_thr"]["both_pct"],
                "avg_30bps": pr["paired_vs_same_thr"]["dev25_pct"], "avg_80bps": pr["paired_vs_same_thr"]["oos26_pct"],
                "nav_30bps": pr["med_25_80"], "nav_80bps": pr["med_26_80"], "mdd_pct": pr["med_2y_80"],
                "dual_pos_80bps": pr["paired_vs_same_thr"]["both_pct"] >= 70.0,
                "note": f"vs_m090_both={pr['vs_fixed_m0_90']['both_pct']}%",
            })
        for ep, cl in sr["cliff"]["cliffs"].items():
            rows.append({
                "section": "Stage2_Cliff", "strategy": "2to3", "variant": nm, "epoch": ep,
                "n": 6, "wr_pct": 0.0, "avg_30bps": cl["m0_max_cliff_80bps_pp"], "avg_80bps": cl["cand_max_cliff_80bps_pp"],
                "nav_30bps": 0.0, "nav_80bps": 0.0, "mdd_pct": 0.0,
                "dual_pos_80bps": bool(cl["cand_max_cliff_80bps_pp"] <= 2.5 and sr["cliff"]["beats_entire_band_80bps"][ep]),
                "note": f"beats_all_thr={sr['cliff']['beats_entire_band_80bps'][ep]}",
            })
        for snm, sc in sr["outliers"]["scenarios"].items():
            for ep in ("y2025", "y2026", "last_2y"):
                rows.append({
                    "section": "Stage2_Outlier", "strategy": "2to3", "variant": f"{nm}_{snm}", "epoch": ep,
                    "n": sc[ep]["cand"]["n"], "wr_pct": sc[ep]["cand"]["wr_pct"],
                    "avg_30bps": sc[ep]["cand"]["avg_30bps_pct"], "avg_80bps": sc[ep]["cand"]["avg_80bps_pct"],
                    "nav_30bps": sc[ep]["cand"]["nav_30bps"], "nav_80bps": sc[ep]["cand"]["nav_80bps"], "mdd_pct": 0.0,
                    "dual_pos_80bps": sc["beats_both_25_26"], "note": f"m0_nav80={sc[ep]['m0']['nav_80bps']}",
                })
        for sim_nm, sim_r in sr["s42_impact"]["s42_sims"].items():
            rows.append({
                "section": "Stage2_S42_Slot", "strategy": "2to3", "variant": f"{nm}_{sim_nm}", "epoch": "2y",
                "n": sim_r["new"]["all_n"], "wr_pct": 0.0,
                "avg_30bps": sim_r["delta_dev25_nav80_mult"], "avg_80bps": sim_r["delta_oos26_nav80_mult"],
                "nav_30bps": sim_r["old"]["all_nav80"], "nav_80bps": sim_r["new"]["all_nav80"], "mdd_pct": sim_r["delta_2y_nav80_mult"],
                "dual_pos_80bps": bool(sim_r["delta_dev25_nav80_mult"] > 1.0 and sim_r["delta_oos26_nav80_mult"] > 1.0),
                "note": f"add={len(sim_r['s42_added'])} drop={len(sim_r['s42_dropped'])}",
            })
    return rows


def _summarize_stage2(s2_res: dict[str, Any]) -> dict[str, Any]:
    summary = {}
    for nm, sr in s2_res.items():
        pf = sr["pert_50_fixed_w"]
        pj = sr["pert_50_jitter_w"]
        cl = sr["cliff"]
        out = sr["outliers"]
        s42 = sr["s42_impact"]
        occ_add = s42["occupancy_audit"]["added"]
        occ_drp = s42["occupancy_audit"]["dropped"]
        max_c_25 = cl["cliffs"]["y2025_2y"]["cand_max_cliff_80bps_pp"]
        max_c_26 = cl["cliffs"]["y2026"]["cand_max_cliff_80bps_pp"]
        max_c_2y = cl["cliffs"]["last_2y"]["cand_max_cliff_80bps_pp"]
        max_c_5y = cl["cliffs"]["full_5y"]["cand_max_cliff_80bps_pp"]
        pass_pert = pf["paired_vs_same_thr"]["both_pct"] >= 70.0 and pj["paired_vs_same_thr"]["both_pct"] >= 70.0
        pass_cliff = max(max_c_2y, max_c_5y) <= 2.5 and cl["beats_entire_band_80bps"]["last_2y"]
        pass_ex2 = out["scenarios"]["sym_epoch_local_ex_top2_postslot"]["beats_both_25_26"] and out["scenarios"]["drop_cand_top2_preslot_vs_full_m0"]["beats_both_25_26"]
        s42_def = s42["s42_sims"]["s42_default_2y"]
        s42_prm = s42["s42_sims"]["prompt_strat_first_2y"]
        pass_s42 = (s42_def["delta_dev25_nav80_mult"] > 1.0 and s42_def["delta_oos26_nav80_mult"] > 1.0)
        summary[nm] = {
            "pert_fixed_both_pct": pf["paired_vs_same_thr"]["both_pct"],
            "pert_fixed_25_26": (pf["paired_vs_same_thr"]["dev25_pct"], pf["paired_vs_same_thr"]["oos26_pct"]),
            "pert_jitter_both_pct": pj["paired_vs_same_thr"]["both_pct"],
            "pert_jitter_25_26": (pj["paired_vs_same_thr"]["dev25_pct"], pj["paired_vs_same_thr"]["oos26_pct"]),
            "max_cliff_5y_2y_25_26_pp": (max_c_5y, max_c_2y, max_c_25, max_c_26),
            "beats_entire_thr_band_80bps": cl["beats_entire_band_80bps"],
            "ex_top2_sym_local_both": out["scenarios"]["sym_epoch_local_ex_top2_postslot"]["beats_both_25_26"],
            "ex_top2_sym_global2y_both": out["scenarios"]["sym_global2y_ex_top2_postslot"]["beats_both_25_26"],
            "ex_top2_drop_cand_vs_m0_both": out["scenarios"]["drop_cand_top2_preslot_vs_full_m0"]["beats_both_25_26"],
            "occ_added_free_live_hi": [(x["dt"], x["c6"], x["name"], x["free_vs_live_hi"], x["live_hi_hits"]) for x in occ_add],
            "occ_dropped_free_live_hi": [(x["dt"], x["c6"], x["name"], x["free_vs_live_hi"], x["live_hi_hits"]) for x in occ_drp],
            "s42_default_2y_mult": (s42_def["delta_2y_nav80_mult"], s42_def["delta_dev25_nav80_mult"], s42_def["delta_oos26_nav80_mult"]),
            "s42_prompt_2y_mult": (s42_prm["delta_2y_nav80_mult"], s42_prm["delta_dev25_nav80_mult"], s42_prm["delta_oos26_nav80_mult"]),
            "gates": {"pert_ge_70": pass_pert, "cliff_le_2_5": pass_cliff, "ex_top2": pass_ex2, "s42_dual": pass_s42},
            "verdict": "GO" if (pass_pert and pass_cliff and pass_ex2 and pass_s42) else "NO-GO",
        }
    return summary


def main() -> None:
    t0 = time.time()
    bundle = s9.build_or_load_dual_cache(force=False)
    s1_res = st1.run_all_stage1(bundle)
    m0_map = {r["strategy"]: r["metrics"] for r in s1_res if r["variant"] == "M0_KPL_Base"}

    dual_pos_list = []
    for r in s1_res:
        st, vn, m = r["strategy"], r["variant"], r["metrics"]
        m0 = m0_map[st]
        assert m["pre_cutoff"] == m0["pre_cutoff"], f"Pre-cutoff drift in {st} {vn}"
        if vn not in ("M0_KPL_Base", "M0_Check_W100", "M1_ZSXQ_Replace"):
            if (m["y2025_2y"]["nav_80"] > m0["y2025_2y"]["nav_80"] + 1e-6) and (m["y2026"]["nav_80"] > m0["y2026"]["nav_80"] + 1e-6):
                dual_pos_list.append((st, vn))
    print(f"[S9B] Stage 1 Dual-Positive candidates: {dual_pos_list}", flush=True)

    cands_23 = []
    for st, vn in dual_pos_list:
        assert st == "2to3", f"Unexpected dual-pos strategy {st} {vn} — add Stage 2 audit!"
        wk = 0.50 if "50_50" in vn else (0.70 if "70_30" in vn else 0.50)
        cands_23.append((vn, wk))

    s2_res = st2.run_stage2_for_2to3(cands_23) if cands_23 else {}
    s2_sum = _summarize_stage2(s2_res)

    verdicts = {}
    for st in ("1to2", "2to3", "3to4", "4to5"):
        st_dps = [vn for s, vn in dual_pos_list if s == st]
        if not st_dps:
            verdicts[st] = "NO-GO (0 variants beat M0 in both 2025 & 2026 at 80bps)"
        else:
            go_v = [vn for vn in st_dps if s2_sum.get(vn, {}).get("verdict") == "GO"]
            verdicts[st] = f"GO ({go_v})" if go_v else f"NO-GO (Stage1 dual-pos {st_dps} failed Stage2 rigorous audit)"

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "stage1_dual_pos": dual_pos_list,
        "verdicts": verdicts,
        "stage1_results": s1_res,
        "stage2_summary": s2_sum,
        "stage2_details": s2_res,
    }
    (OUT_DIR / "step9b_10cm_dual_fusion_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(_build_csv_rows(s1_res, s2_res)).to_csv(OUT_DIR / "step9b_10cm_dual_fusion_audit.csv", index=False)
    print(f"\n[S9B DONE in {out['elapsed_sec']}s] Verdicts:")
    for st, vd in verdicts.items():
        print(f"  {st}: {vd}")
    print("\nStage 2 Summary:")
    print(json.dumps(s2_sum, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

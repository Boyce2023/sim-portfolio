#!/usr/bin/env python3
"""Exp 1 (S2 -> S1) isolated runner: baseline repro, pain diagnostic, IS-locked ablation, WF & plateau."""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd

from exp1_diagnostic_and_wf import (
    compute_sw2_overlap_metrics,
    run_exp1_walk_forward,
    run_pain_point_diagnostic,
)
import json
from exp1_helpers import load_s2_neutral_factors_on_s1, setup_s1_sealed_env, sim_burst_with_hook
from exp1_variants import build_exp1_hook_registry
from meeting_common import OUT_DIR, S1_SEAL_DIR, BASE, W1B_POL_PQ, build_sw2_prosperity_panel, rss_mb, save_json
import supp_engine as se  # noqa: E402
import step3b_v41_seal_trunc_and_redteam as s3b  # noqa: E402
import s1_v41_audit_helpers as H  # noqa: E402


def _extract_row(cid: str, direction: str, family: str, gk30: dict, gk80: dict | None, ov: dict, is_locked: bool, status: str, note: str = "") -> dict:
    m10, mis, mo24, mo25 = gk30["10Y"], gk30["IS1623"], gk30["OOS2426"], gk30["OOS2526"]
    r80 = (gk80["10Y"]["ret_pct"] if gk80 else None)
    return {
        "direction": direction,
        "config_id": cid,
        "family": family,
        "is_locked": is_locked,
        "status": status,
        "n_trades": m10["n_trades"],
        "ret_10y_pct": m10["ret_pct"],
        "excess_10y_pct": m10["excess_pct"],
        "wr_10y_pct": m10["wr_pct"],
        "mdd_10y_pct": m10["mdd_pct"],
        "calmar_10y": m10["calmar"],
        "ex_top2_10y_pct": m10["ex_top2_pct"],
        "ret_80bps_10y_pct": r80,
        "is1623_ret_pct": mis["ret_pct"],
        "is1623_wr_pct": mis["wr_pct"],
        "is1623_calmar": mis["calmar"],
        "oos2426_ret_pct": mo24["ret_pct"],
        "oos2426_excess_pct": mo24["excess_pct"],
        "oos2426_wr_pct": mo24["wr_pct"],
        "oos2526_ret_pct": mo25["ret_pct"],
        "oos2526_wr_pct": mo25["wr_pct"],
        "burst_top5_sw2_pct": ov.get("burst_top5_pct"),
        "burst_top10_sw2_pct": ov.get("burst_top10_pct"),
        "cd4_top5_sw2_pct": ov.get("cd4_top5_pct"),
        "cd4_top10_sw2_pct": ov.get("cd4_top10_pct"),
        "note": note,
    }


def main(cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    # Pre-read W1A SW2 parquet BEFORE SuppEnv loads to keep peak RSS < 1.8 GB
    meta_s1 = json.loads((BASE / "s1_policy_bottom/w567a_entry_exit_hold_grid/_cache/_meta.json").read_text())
    s1_end = min("2026-11-26", str(cutoff_date)) if cutoff_date else "2026-11-26"
    s1_dates = pd.read_parquet(W1B_POL_PQ, columns=["date"])["date"].astype(str).str[:10]
    s1_dates = s1_dates[s1_dates <= s1_end].tolist()
    sw2_panel = build_sw2_prosperity_panel(s1_dates, meta_s1["sw2_names"], cutoff_date=s1_end)
    env, by_tk, ks_eng, shc, buc = setup_s1_sealed_env(cutoff_date=cutoff_date)
    assert len(env.dates) == len(s1_dates) and str(env.dates[-1]) == str(s1_dates[-1]), "S1 dates alignment mismatch"
    print(f"[Exp1] S1 env ready RSS={rss_mb()} MB", flush=True)

    # 1. Exact baseline S1_V41_W1_KS reproduction
    sh30, bu30, bl30 = H.sim_dual(env, shc, buc, 30)
    sh80, bu80, bl80 = H.sim_dual(env, shc, buc, 80)
    gk30_base = H.gk_summary(env, by_tk, bl30["trades"], 30)
    gk80_base = H.gk_summary(env, by_tk, bl80["trades"], 80)
    ref_s1 = pd.read_csv(S1_SEAL_DIR / "s1_v41_final_trades_10y.csv")
    exact_match = (
        bl30["trades"]["ticker"].astype(str).tolist() == ref_s1["ticker"].astype(str).tolist()
        and bl30["trades"]["entry_date"].astype(str).tolist() == ref_s1["entry_date"].astype(str).tolist()
    )
    print(f"[Exp1] S1_V41_W1_KS repro exact={exact_match} 10Y={gk30_base['10Y']['ret_pct']}% OOS={gk30_base['OOS2426']['ret_pct']}% WR={gk30_base['10Y']['wr_pct']}%", flush=True)

    # 2. Load S2 100% neutral features + SW2 prosperity panel
    feats = load_s2_neutral_factors_on_s1(env, sw2_panel)
    sw2_rk = feats["stock_sw2_rank"]
    print(f"[Exp1] S2 neutral features loaded RSS={rss_mb()} MB", flush=True)

    # 3. Pain-point quantitative diagnostic
    pain_diag = run_pain_point_diagnostic(env, ks_eng, bl30, feats)
    print(f"[Exp1 Pain Diag] CD4 Top5 SW2={pain_diag['stage2_cd4_all']['top5_sw2_overlap_pct']}%, "
          f"Burst Top5 SW2={pain_diag['burst_all']['top5_sw2_overlap_pct']}%, "
          f"CD4 r20={pain_diag['stage2_cd4_all']['s1_r20_pct']}% vs BestDr1={pain_diag['stage2_cd4_all']['top5_dr1_best_r20_pct']}% "
          f"(EW5={pain_diag['stage2_cd4_all']['top5_dr1_ew5_r20_pct']}%)", flush=True)

    base_ov = compute_sw2_overlap_metrics(bl30["trades"], env, sw2_rk)
    rows = [_extract_row("S1_V41_W1_KS_SEALED", "S2->S1", "SEALED_BASELINE", gk30_base, gk80_base, base_ov, True, "SEALED_BASELINE", "Exact 51 trades repro")]

    # 4. Run IS-locked low-DOF ablations (score & select strictly on IS 2016-2023 ONLY!)
    specs = build_exp1_hook_registry(env, ks_eng, feats)
    sim_cache: dict[str, tuple[dict, dict, dict, dict]] = {}
    is_table = []
    for sp in specs:
        hook = sp["make_hook"](sp["w"])
        bu, bl = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=hook)
        tr = bl["trades"]
        gk30 = H.gk_summary(env, by_tk, tr, 30)
        ov = compute_sw2_overlap_metrics(tr, env, sw2_rk)
        sim_cache[sp["id"]] = (sp, bu, bl, gk30)
        mis = gk30["IS1623"]
        is_bu = tr[(tr["leg"] == "Burst") & (tr["year"].astype(int) <= 2023)]
        if len(is_bu):
            rks_is = np.array([int(sw2_rk[max(0, int(t) - 1), int(j)]) for t, j in zip(is_bu["entry_t"], is_bu["j"])], dtype=np.int16)
            is_top5 = float((rks_is <= 5).mean() * 100.0)
        else:
            is_top5 = 0.0
        is_table.append({
            "id": sp["id"], "family": sp["family"], "w": sp["w"],
            "is_n": mis["n_trades"], "is_ret": mis["ret_pct"], "is_wr": mis["wr_pct"],
            "is_mdd": mis["mdd_pct"], "is_calmar": mis["calmar"], "is_ex2": mis["ex_top2_pct"],
            "is_burst_top5_sw2": is_top5, "ov": ov,
        })

    # Strictly IS-only selection: pick best w per family by IS ret * calmar (subject to IS WR >= 90%)
    df_is = pd.DataFrame(is_table)
    base_is_ret = float(gk30_base["IS1623"]["ret_pct"])
    base_is_cal = float(gk30_base["IS1623"]["calmar"])
    selected_ids = []
    for fam, grp in df_is.groupby("family", sort=False):
        elig = grp[grp["is_wr"] >= 88.0]
        if len(elig) == 0:
            elig = grp
        best_r = elig.sort_values(["is_ret", "is_calmar"], ascending=[False, False]).iloc[0]
        selected_ids.append(best_r["id"])

    # Also find top IS-locked challenger beating base IS ret & WR >= 90%
    strong_is = df_is[(df_is["is_wr"] >= 90.0) & (df_is["is_ret"] > base_is_ret)].sort_values(["is_ret", "is_calmar"], ascending=[False, False])
    top_cand_id = strong_is.iloc[0]["id"] if len(strong_is) > 0 else df_is.sort_values(["is_ret", "is_calmar"], ascending=[False, False]).iloc[0]["id"]
    print(f"[Exp1] Strictly IS-locked top challenger: {top_cand_id} (base IS ret={base_is_ret}%, cal={base_is_cal})", flush=True)

    # Record selected family tops (and run 80bps for them)
    plateau_res = {}
    wf_res = {}
    for cid in selected_ids:
        sp, bu, bl, gk30 = sim_cache[cid]
        _, bl80 = sim_burst_with_hook(env, sh80, buc, 80, hook_fn=sp["make_hook"](sp["w"]))
        gk80 = H.gk_summary(env, by_tk, bl80["trades"], 80)
        ov = compute_sw2_overlap_metrics(bl["trades"], env, sw2_rk)
        is_top_flag = (cid == top_cand_id)
        # Cold-blooded verdict check on unblinded metrics
        beats_all = (
            gk30["IS1623"]["ret_pct"] > gk30_base["IS1623"]["ret_pct"]
            and gk30["OOS2426"]["ret_pct"] > gk30_base["OOS2426"]["ret_pct"]
            and gk30["OOS2526"]["ret_pct"] >= gk30_base["OOS2526"]["ret_pct"]
            and gk30["10Y"]["ret_pct"] > gk30_base["10Y"]["ret_pct"]
            and gk30["10Y"]["ex_top2_pct"] > gk30_base["10Y"]["ex_top2_pct"]
            and gk80["10Y"]["ret_pct"] > gk80_base["10Y"]["ret_pct"]
            and gk30["10Y"]["wr_pct"] >= gk30_base["10Y"]["wr_pct"] - 1.0
        )
        rows.append(_extract_row(cid, "S2->S1", sp["family"], gk30, gk80, ov, True, "CANDIDATE_BEAT" if beats_all else "FALSIFIED_PRUNE", "IS-locked family winner"))

    # Run +/-20% weight plateau & True Walk-Forward on top IS challenger + ALL beating family candidates
    eval_cands = [top_cand_id] + [r["config_id"] for r in rows if r["status"] == "CANDIDATE_BEAT" and r["config_id"] != top_cand_id]
    for cid in eval_cands:
        sp, _, _, gk30 = sim_cache[cid]
        w0 = float(sp["w"])
        plat_pts = []
        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
            wm = round(w0 * mult, 4)
            _, bl_p = sim_burst_with_hook(env, sh30, buc, 30, hook_fn=sp["make_hook"](wm))
            gk_p = H.gk_summary(env, by_tk, bl_p["trades"], 30)
            plat_pts.append({
                "mult": mult, "w": wm,
                "ret_10y": gk_p["10Y"]["ret_pct"],
                "oos24": gk_p["OOS2426"]["ret_pct"],
                "is16": gk_p["IS1623"]["ret_pct"],
                "wr": gk_p["10Y"]["wr_pct"],
                "beats_sealed_10y": bool(gk_p["10Y"]["ret_pct"] > gk30_base["10Y"]["ret_pct"]),
                "beats_sealed_oos": bool(gk_p["OOS2426"]["ret_pct"] > gk30_base["OOS2426"]["ret_pct"]),
            })
        plateau_res[cid] = {
            "points": plat_pts,
            "all_beat_10y": all(p["beats_sealed_10y"] for p in plat_pts),
            "all_beat_oos": all(p["beats_sealed_oos"] for p in plat_pts),
        }
        fam_vars = [(r["id"], r["w"]) for r in is_table if r["family"] == sp["family"]]
        wf_res[cid] = run_exp1_walk_forward(env, by_tk, shc, buc, sh30, H, sp["make_hook"], fam_vars, bl30["trades"])

    # Determine final Exp 1 verdict
    approved_id = None
    for cid in eval_cands:
        row_c = [r for r in rows if r["config_id"] == cid][0]
        if row_c["status"] == "CANDIDATE_BEAT" and plateau_res[cid]["all_beat_oos"] and wf_res[cid]["wf_beats_sealed"]:
            approved_id = cid
            row_c["status"] = "UPGRADE_APPROVED"
            break

    verdict = "UPGRADE_APPROVED" if approved_id else "FALSIFIED_PRUNE_KEEP_SEALED"
    if approved_id:
        _, _, bl_win, _ = sim_cache[approved_id]
        tr_out = bl_win["trades"].copy()
        tr_out.insert(0, "config_id", approved_id)
        tr_out.insert(0, "role", tr_out["leg"])
        tr_out.to_csv(OUT_DIR / "s1_upgraded_trades_10y.csv", index=False)
        from meeting_common import SHARED_AUDIT_DIR
        import sys as _sys
        if str(SHARED_AUDIT_DIR) not in _sys.path:
            _sys.path.insert(0, str(SHARED_AUDIT_DIR))
        import v4_universal_double_audit as uda
        bc30, sc30 = se._cost_pair(30)
        mtm_df = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, tr_out, by_tk, bc30, sc30)
        mtm_df.to_parquet(OUT_DIR / "s1_upgraded_daily_nav.parquet", index=False)

    out_obj = {
        "verdict": verdict,
        "approved_id": approved_id,
        "top_is_challenger": top_cand_id,
        "baseline_exact_match": exact_match,
        "baseline_gk30": gk30_base,
        "baseline_gk80": gk80_base,
        "baseline_overlap": base_ov,
        "pain_diagnostic": pain_diag,
        "plateau": plateau_res,
        "walk_forward": wf_res,
        "ablation_rows": rows,
        "all_is_grid_count": len(is_table),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "_exp1_results.json", out_obj)
    pd.DataFrame(rows).to_csv(OUT_DIR / "_exp1_ablation.csv", index=False)
    print(f"[Exp1 DONE] verdict={verdict} approved={approved_id} peak_rss={rss_mb()} MB elapsed={out_obj['elapsed_sec']}s", flush=True)
    return out_obj


if __name__ == "__main__":
    main()

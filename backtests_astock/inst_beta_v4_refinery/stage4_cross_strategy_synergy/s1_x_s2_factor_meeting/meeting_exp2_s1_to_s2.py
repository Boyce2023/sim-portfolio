#!/usr/bin/env python3
"""Exp 2 (S1 -> S2) isolated runner: baseline repro, IS-locked ablation (max_t=2023-12-31), WF & plateau."""
from __future__ import annotations

import copy
import gc
import time

import numpy as np
import pandas as pd

from exp2_helpers import load_s1_features_on_s2, setup_s2_sealed_env
from exp2_variants import build_exp2_variant_specs, s1_in_s2_score_hook
from exp2_wf_and_plateau import (
    compute_non_tmt_pct,
    extract_s2_year_metrics,
    run_exp2_eval_pair,
    run_exp2_plateau_and_wf,
)
from meeting_common import OUT_DIR, S2_SEAL_DIR, rss_mb, save_json
from s2_frontier_engine import cost_pair, summarize_is_only
from s2_v4_seal_engine import build_dual_rail_blend, simulate_s2_v4


def _extract_s2_row(cid: str, target: str, family: str, st30: dict, st80: dict | None, tr_df: pd.DataFrame, env, is_locked: bool, status: str, note: str = "") -> dict:
    f10, is16, o24, o25 = st30["Full_10Y"], st30["IS_16_23"], st30["OOS_24_26"], st30["OOS_25_26"]
    y_pos, y_tot = extract_s2_year_metrics(st30)
    non_tmt = compute_non_tmt_pct(tr_df, env)
    r80 = st80["Full_10Y"]["ret"] if st80 else None
    return {
        "direction": "S1->S2",
        "target": target,
        "config_id": cid,
        "family": family,
        "is_locked": is_locked,
        "status": status,
        "n_trades": f10["n"],
        "ret_10y_pct": f10["ret"],
        "excess_10y_pct": f10["excess"],
        "wr_10y_pct": f10["wr"],
        "mdd_10y_pct": f10["mdd"],
        "ex_top2_10y_pct": f10["ex2"],
        "ret_80bps_10y_pct": r80,
        "is1623_ret_pct": is16["ret"],
        "is1623_wr_pct": is16["wr"],
        "oos2426_ret_pct": o24["ret"],
        "oos2426_excess_pct": o24["excess"],
        "oos2426_wr_pct": o24["wr"],
        "oos2526_ret_pct": o25["ret"],
        "oos2526_excess_pct": o25["excess"],
        "csi300_beat_yrs": f"{y_pos}/{y_tot}",
        "non_tmt_pct": non_tmt,
        "note": note,
    }


def main(cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    env, ks_full, sealed = setup_s2_sealed_env(cutoff_date=cutoff_date)
    print(f"[Exp2] S2 env ready RSS={rss_mb()} MB", flush=True)

    bc30, sc30 = cost_pair(30)
    bc80, sc80 = cost_pair(80)
    w_sh = float(sealed["w_shield"])
    sh0, bu0 = sealed["shield_cfg"], sealed["burst_cfg"]

    # 1. Exact baseline S2_V4_FINAL_SEALED reproduction
    st30_base, st80_base, bl30_base = run_exp2_eval_pair(env, sh0, bu0, w_sh, "S2_V4_FINAL_SEALED", ks_full, bc30, sc30, bc80, sc80)
    ref_s2 = pd.read_csv(S2_SEAL_DIR / "s2_v4_final_trades_10y.csv")
    exact_match = (
        bl30_base["trades"]["ticker"].astype(str).tolist() == ref_s2["ticker"].astype(str).tolist()
        and bl30_base["trades"]["entry_date"].astype(str).tolist() == ref_s2["entry_date"].astype(str).tolist()
        and float(np.max(np.abs(bl30_base["trades"]["ret"].to_numpy() - ref_s2["ret"].to_numpy()))) == 0.0
    )
    print(f"[Exp2] S2_V4_FINAL_SEALED repro exact={exact_match} Full10Y={st30_base['Full_10Y']['ret']}% OOS={st30_base['OOS_24_26']['ret']}%", flush=True)

    # 2. Load 100%-neutral S1 features onto S2
    s1_feats = load_s1_features_on_s2(env, cutoff_date=cutoff_date)
    print(f"[Exp2] S1 features on S2 loaded RSS={rss_mb()} MB", flush=True)

    # 3. Strictly IS-locked sweep (physically capped at max_t = 2023-12-31!)
    dates_s = np.array([str(d)[:10] for d in env.dates])
    t_is_end = int(np.flatnonzero(dates_s <= "2023-12-31")[-1])
    sh_base_is = simulate_s2_v4(env, sh0, bc30, sc30, ks_cache=ks_full, max_t=t_is_end)

    specs = build_exp2_variant_specs(sealed)
    spec_map = {s["id"]: s for s in specs}
    is_records = []
    with s1_in_s2_score_hook(s1_feats):
        for idx_sp, sp in enumerate(specs):
            sh_c, bu_c = sp["make_cfgs"](sp["w"])
            sh_sim = sh_base_is if "_s1_spec" not in sh_c and not sh_c.get("enable_m2b") and not sh_c.get("enable_mtmt") else simulate_s2_v4(env, sh_c, bc30, sc30, ks_cache=ks_full, max_t=t_is_end)
            bu_sim = simulate_s2_v4(env, bu_c, bc30, sc30, ks_cache=ks_full, max_t=t_is_end)
            sh_c.pop("_shadow_cfg", None)
            bu_c.pop("_shadow_cfg", None)
            bl_is = build_dual_rail_blend(sh_sim, bu_sim, w_sh, sp["id"])
            st_is = summarize_is_only(env, bl_is, bc30, sc30)
            mis = st_is["IS_16_23"]
            is_yrs = st_is.get("years", {})
            is_pos = sum(1 for v in is_yrs.values() if (v.get("excess") or 0.0) > 0.0)
            non_tmt_is = compute_non_tmt_pct(bl_is["trades"], env)
            is_records.append({
                "id": sp["id"], "target": sp["target"], "family": sp["family"], "w": sp["w"],
                "is_ret": mis["ret"], "is_excess": mis["excess"], "is_wr": mis["wr"],
                "is_mdd": mis["mdd"], "is_ex2": mis["ex2"], "is_yr_pos": is_pos,
                "is_yr_tot": len(is_yrs), "non_tmt_is": non_tmt_is,
            })
            if idx_sp % 15 == 14:
                gc.collect()
    del sh_base_is
    gc.collect()

    df_is = pd.DataFrame(is_records)
    base_is_ret = float(st30_base["IS_16_23"]["ret"])
    base_y_pos, base_y_tot = extract_s2_year_metrics(st30_base)
    rows = [_extract_s2_row("S2_V4_FINAL_SEALED", "SEALED_BASE", "SEALED_BASELINE", st30_base, st80_base, bl30_base["trades"], env, True, "SEALED_BASELINE", "Exact 291 trades repro")]

    # Select strictly best w per family on IS 2016-2023 ONLY (must keep >=7/8 IS yrs beat, non_tmt >=70%, WR>=57%)
    fam_winners = []
    for fam, grp in df_is.groupby("family", sort=False):
        elig = grp[(grp["is_yr_pos"] >= 7) & (grp["non_tmt_is"] >= 70.0) & (grp["is_wr"] >= 57.0)]
        if len(elig) == 0:
            elig = grp
        best_r = elig.sort_values(["is_ret", "is_ex2"], ascending=[False, False]).iloc[0]
        fam_winners.append(str(best_r["id"]))

    # Unblind ONLY IS-locked family winners onto full 2016-2026 (30bps & 80bps)
    plateau_res, wf_res, beat_ids = {}, {}, []
    with s1_in_s2_score_hook(s1_feats):
        for cid in fam_winners:
            sp = spec_map[cid]
            sh_c, bu_c = sp["make_cfgs"](sp["w"])
            st30, st80, bl30 = run_exp2_eval_pair(env, sh_c, bu_c, w_sh, cid, ks_full, bc30, sc30, bc80, sc80)
            sh_c.pop("_shadow_cfg", None)
            bu_c.pop("_shadow_cfg", None)
            y_pos, y_tot = extract_s2_year_metrics(st30)
            non_tmt = compute_non_tmt_pct(bl30["trades"], env)
            beats_all = (
                st30["IS_16_23"]["ret"] > st30_base["IS_16_23"]["ret"]
                and st30["OOS_24_26"]["excess"] > st30_base["OOS_24_26"]["excess"]
                and st30["OOS_25_26"]["excess"] >= st30_base["OOS_25_26"]["excess"]
                and st30["Full_10Y"]["ret"] > st30_base["Full_10Y"]["ret"]
                and st30["Full_10Y"]["ex2"] > st30_base["Full_10Y"]["ex2"]
                and st80["Full_10Y"]["ret"] > st80_base["Full_10Y"]["ret"]
                and y_pos == base_y_tot
                and non_tmt >= 75.0
                and st30["Full_10Y"]["mdd"] >= st30_base["Full_10Y"]["mdd"] - 2.0
            )
            status = "CANDIDATE_BEAT" if beats_all else "FALSIFIED_PRUNE"
            if beats_all:
                beat_ids.append(cid)
            rows.append(_extract_s2_row(cid, sp["target"], sp["family"], st30, st80, bl30["trades"], env, True, status, "IS-locked family winner"))
            del st30, st80, bl30
        gc.collect()

        # Pick top challenger per Target (and overall top IS challenger beating baseline IS) for Plateau & WF
        pool_top = df_is[(df_is["is_yr_pos"] >= 7) & (df_is["non_tmt_is"] >= 70.0)]
        if len(pool_top) == 0:
            pool_top = df_is
        top_is_overall = pool_top.sort_values(["is_ret", "is_ex2"], ascending=[False, False]).iloc[0]["id"]
        eval_cands = list(dict.fromkeys([str(top_is_overall)] + beat_ids))
        # Release unused S1 mmaps & unblinded non-winning trade copies before Plateau/WF to stay < 1.8 GB RSS
        keep_feats = {spec_map[c]["feat"] for c in eval_cands if spec_map[c]["feat"] in s1_feats}
        if any("CORE" in spec_map[c]["feat"] for c in eval_cands):
            keep_feats.add("S1_CORE_MIX")
        for fk in ("S1_RES_10Y", "S1_RES_BURST", "S1_D307_SCIS", "S1_CORE_MIX"):
            if fk not in keep_feats:
                s1_feats.pop(fk, None)
        gc.collect()
        for cid in eval_cands:
            sp = spec_map[cid]
            fam_specs = [s for s in specs if s["family"] == sp["family"]]
            pl, wf = run_exp2_plateau_and_wf(env, ks_full, sealed, fam_specs, sp, st30_base, bl30_base, bc30, sc30)
            plateau_res[cid] = pl
            wf_res[cid] = wf

    approved_id = None
    for cid in beat_ids:
        if plateau_res[cid]["all_beat_oos"] and wf_res[cid]["wf_beats_sealed"]:
            approved_id = cid
            for r in rows:
                if r["config_id"] == cid:
                    r["status"] = "UPGRADE_APPROVED"
            break

    verdict = "UPGRADE_APPROVED" if approved_id else "FALSIFIED_PRUNE_KEEP_SEALED"
    if approved_id:
        with s1_in_s2_score_hook(s1_feats):
            sp_w = spec_map[approved_id]
            sh_w, bu_w = sp_w["make_cfgs"](sp_w["w"])
            _, _, bl_win = run_exp2_eval_pair(env, sh_w, bu_w, w_sh, approved_id, ks_full, bc30, sc30)
        bl_win["trades"].to_csv(OUT_DIR / "s2_upgraded_trades_10y.csv", index=False)
        import v4_universal_double_audit as uda
        d_arr = np.array([str(d)[:10] for d in env.dates])
        d2i_map = {str(d): i for i, d in enumerate(d_arr)}
        need_tks = set(bl_win["trades"]["ticker"].astype(str))
        by_tk_s2 = {
            str(env.tickers[j]): {
                "d": d_arr,
                "d_to_i": d2i_map,
                "adj_open": env.ao[:, j],
                "adj_close": env.ac_ff[:, j],
            }
            for j in range(env.N) if str(env.tickers[j]) in need_tks
        }
        mtm_s2 = uda.build_daily_mtm_series(env.dates, env.csi300_open, env.csi300_close, bl_win["trades"], by_tk_s2, bc30, sc30)
        mtm_s2.to_parquet(OUT_DIR / "s2_upgraded_daily_nav.parquet", index=False)

    out_obj = {
        "verdict": verdict,
        "approved_id": approved_id,
        "top_is_challenger": str(top_is_overall),
        "baseline_exact_match": exact_match,
        "baseline_st30": st30_base,
        "baseline_st80": st80_base,
        "baseline_non_tmt_pct": compute_non_tmt_pct(bl30_base["trades"], env),
        "plateau": plateau_res,
        "walk_forward": wf_res,
        "ablation_rows": rows,
        "all_is_grid_count": len(is_records),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "_exp2_results.json", out_obj)
    pd.DataFrame(rows).to_csv(OUT_DIR / "_exp2_ablation.csv", index=False)
    print(f"[Exp2 DONE] verdict={verdict} approved={approved_id} peak_rss={rss_mb()} MB elapsed={out_obj['elapsed_sec']}s", flush=True)
    return out_obj


if __name__ == "__main__":
    main()

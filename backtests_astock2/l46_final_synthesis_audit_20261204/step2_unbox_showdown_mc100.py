#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unbox_showdown_mc100.py — Blind VAULT unbox, D15 matrix & paired CRN MC100 across 12 frozen schemes."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FINAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FINAL_DIR))

from l46_final_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, FINAL_CACHE, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    branch_breakdown, build_final_context, build_l45_queue, build_paired_inputs_l45,
    eval_paired_diff_l43, rss_mb, score_l41_scheme, slice_d15_metrics, verify_raw_trades,
)
from l46_final_schemes import (  # noqa: E402
    apply_final_scheme, perturb_final_spec, run_final_sim, sample_mc_world,
)


def build_vlt_diff(full_trades: dict[str, pd.DataFrame], base_eid: str = "BASE_L45") -> pd.DataFrame:
    tr0 = full_trades[base_eid]
    m0 = {str(r.entry_date): r for r in tr0[tr0["entry_date"].astype(str) >= VLT_LO].itertuples(index=False)}
    rows = []
    for eid, trx in full_trades.items():
        if eid == base_eid:
            continue
        mx = {str(r.entry_date): r for r in trx[trx["entry_date"].astype(str) >= VLT_LO].itertuples(index=False)}
        for ed in sorted(set(m0) | set(mx)):
            r0, rx = m0.get(ed), mx.get(ed)
            if r0 and rx:
                c0, cx = str(r0.code).zfill(6), str(rx.code).zfill(6)
                if c0 == cx and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6 and str(r0.exit_date) == str(rx.exit_date):
                    continue
                dtp = "SAME_ENTRY_DIFF_EXIT" if c0 == cx else "SAME_DAY_SWAP"
                rows.append({
                    "eid": eid, "diff_type": dtp, "entry_date": ed,
                    "base_code": c0, "base_name": str(r0.name), "base_strat": str(r0.strat), "base_ret_pct": float(r0.ret_pct),
                    "new_code": cx, "new_name": str(rx.name), "new_strat": str(rx.strat), "new_ret_pct": float(rx.ret_pct),
                    "ret_diff_pp": round(float(rx.ret_pct) - float(r0.ret_pct), 2),
                })
            elif r0:
                rows.append({
                    "eid": eid, "diff_type": "BASE_ONLY_SKIPPED", "entry_date": ed,
                    "base_code": str(r0.code).zfill(6), "base_name": str(r0.name), "base_strat": str(r0.strat), "base_ret_pct": float(r0.ret_pct),
                    "new_code": "", "new_name": "", "new_strat": "", "new_ret_pct": np.nan,
                    "ret_diff_pp": round(-float(r0.ret_pct), 2),
                })
            else:
                rows.append({
                    "eid": eid, "diff_type": "NEW_SLOT_DOMINO", "entry_date": ed,
                    "base_code": "", "base_name": "", "base_strat": "", "base_ret_pct": np.nan,
                    "new_code": str(rx.code).zfill(6), "new_name": str(rx.name), "new_strat": str(rx.strat), "new_ret_pct": float(rx.ret_pct),
                    "ret_diff_pp": round(float(rx.ret_pct), 2),
                })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    frozen = json.loads((FINAL_CACHE / "final_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    ctx = build_final_context(VLT_HI, "full")
    b, rmaps = ctx["b"], ctx["rmaps"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_final_scheme(ctx, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)

    results, full_trades, rows_m, pd_rows = {}, {}, [], []
    print(f"=== [L4.6 Final Synthesis Step 2: Blind VAULT Unbox ({len(specs)} Frozen Schemes)] ===")
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_final_scheme(ctx, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        r30 = run_final_sim(ctx, qd, sp, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)
        r30_in = run_final_sim(ctx, qd, sp, IS_LO, VLT_HI, 30.0, 95.0, False, -2.0, 4.5)
        r80 = run_final_sim(ctx, qd, sp, IS_LO, VLT_HI, 80.0, 95.0, True, -2.0, 4.5)
        r120 = run_final_sim(ctx, qd, sp, IS_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5)
        assert r30["n_code6_ties"] == 0, f"{eid} code6 tie"
        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        assert raw_aud["same_day_swaps"] == 0 and raw_aud["vol_violations"] == 0, f"{eid} raw_aud={raw_aud}"

        mf, mi_in = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        mi, mv, mvl = slice_d15_metrics(r30, IS_LO, IS_HI, False), slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m_3y = slice_d15_metrics(run_final_sim(ctx, qd, sp, "2024-01-01", VLT_HI, 30.0, 95.0, True, -2.0, 4.5), "2024-01-01", VLT_HI, True)
        m_1y = slice_d15_metrics(run_final_sim(ctx, qd, sp, "2025-12-03", VLT_HI, 30.0, 95.0, True, -2.0, 4.5), "2025-12-03", VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)
        anc_m = [slice_d15_metrics(run_final_sim(ctx, qd, sp, sd, VLT_HI, 30.0, 95.0, True, -2.0, 4.5), sd, VLT_HI, True)["mult"] for sd in ANCHORS_12]

        pi_b = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
        pdt_b = eval_paired_diff_l43(
            px, ma5, ctx43, pi_b["ds_1"], pi_b["ent_1o"], pi_b["jj_1o"], pi_b["hd_1o"],
            pi_b["ent_1n"], pi_b["jj_1n"], pi_b["hd_1n"], max_sc, max_sc, sp_base["exit"], sp["exit"], include_vault=True,
        )
        for sl in ("is", "val_ex924", "iv", "vault"):
            pd_rows.append({"eid": eid, "slice": sl, **pdt_b[sl]})

        tr = r30["trades"]
        full_trades[eid] = tr
        tr.to_csv(FINAL_CACHE / f"trades_{eid}.csv", index=False)
        results[eid] = {
            "label": sp["label"], "n_modules": len(sp.get("modules", [])), "modules": sp.get("modules", []),
            "slot_30_full": mf, "full_incl924_mult": mi_in["mult"],
            "slot_30_is": mi, "slot_30_val": mv, "slot_30_vlt": mvl,
            "recent_3y": m_3y, "recent_1y": m_1y,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "anc12_min": round(float(np.min(anc_m)), 4),
            "anc12_max": round(float(np.max(anc_m)), 4),
            "paired_vs_base": pdt_b, "branches_vlt": branch_breakdown(tr, VLT_LO, VLT_HI),
            "raw_audit": raw_aud,
        }
        rows_m.append({
            "eid": eid, "label": sp["label"], "n_modules": len(sp.get("modules", [])),
            "full_30_mult": mf["mult"], "full_incl924_mult": mi_in["mult"],
            "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_n": mf["n"],
            "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"], "vlt_ex5": mvl["ex5_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_pnl_ratio": mvl["pnl_ratio"],
            "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "rec3y_mult": m_3y["mult"], "rec1y_mult": m_1y["mult"], "rec1y_excess_pct": m_1y["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4), "anc12_min": round(float(np.min(anc_m)), 4),
            "t1_is_pp": pdt_b["is"]["d_mean_pp"], "t1_val_pp": pdt_b["val_ex924"]["d_mean_pp"],
            "t1_vlt_pp": pdt_b["vault"]["d_mean_pp"], "t1_vlt_chg": pdt_b["vault"]["n_chg"], "t1_vlt_wr": pdt_b["vault"]["chg_wr_pct"],
        })
        pv = pdt_b["vault"]
        print(
            f"  {eid:22s} | FULL={mf['mult']:6.2f}x(in924={mi_in['mult']:6.2f}x,ex3={mf['ex3_mult']:6.2f}x,120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+6.1f}%)"
        )

    assert abs(results["BASE_L45"]["slot_30_full"]["mult"] - 235.1993) < 0.05
    assert abs(results["BASE_L45"]["full_incl924_mult"] - 340.69) < 0.1

    print("\n=== [MC100: 100x Paired CRN (10% Signal-Day Drop + Joint +-10% Threshold/Weight/Exit Perturbation)] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in specs}
    all_dates = np.unique(b["feat"]["ds"])
    t_mc0 = time.time()
    for it in range(100):
        world = sample_mc_world(rng, all_dates)
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
        thm = float(B1_SPEC["thr"]) + world["dt"]
        kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        for eid, sp in specs.items():
            sp_m, ex_m = perturb_final_spec(sp, world)
            scm, tier_m, tk_m, brm_m, hdm_m = apply_final_scheme(ctx, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
            rm = run_final_sim(ctx, qm, sp_m, IS_LO, VLT_HI, 30.0, thm, True, -2.0, 4.5 * world["g_sc"])
            mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[eid]["full"].append(mf_m["mult"])
            mc_store[eid]["vlt"].append(mv_m["mult"])
            mc_store[eid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 20 == 0:
            print(f"  MC100 progress: {it+1}/100 ({time.time()-t_mc0:.1f}s)")

    base_af = np.array(mc_store["BASE_L45"]["full"])
    base_av = np.array(mc_store["BASE_L45"]["vlt"])
    mc_summary: dict[str, Any] = {}
    for row in rows_m:
        eid = row["eid"]
        nom_f = row["full_30_mult"]
        af = np.array(mc_store[eid]["full"])
        av = np.array(mc_store[eid]["vlt"])
        am = np.array(mc_store[eid]["mdd"])
        f_med, v_med = float(np.median(af)), float(np.median(av))
        beat_f = round(float((af > base_af).mean() * 100.0), 1)
        beat_v = round(float((av > base_av).mean() * 100.0), 1)
        mc_summary[eid] = {
            "mc100_full_med": round(f_med, 2),
            "mc100_ret_pct": round(f_med / max(nom_f, 1e-6) * 100.0, 1),
            "mc100_vlt_med": round(v_med, 2),
            "mc100_worst_mdd": round(float(np.min(am)), 2),
            "mc100_beat_l45_pct": beat_f,
            "mc100_vlt_beat_l45_pct": beat_v,
            "mc100_vlt_beat_c300_pct": round(float((av > c3_vlt_mult).mean() * 100.0), 1),
        }
        row.update(mc_summary[eid])
        print(
            f"  MC100 {eid:22s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x ({mc_summary[eid]['mc100_ret_pct']:4.1f}%)"
            f" | VLT_med={v_med:4.2f}x | worst_mdd={mc_summary[eid]['mc100_worst_mdd']:6.2f}% | beat_L45={beat_f:5.1f}% (VLT {beat_v:5.1f}%)"
        )

    pd.DataFrame(rows_m).to_csv(FINAL_DIR / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(FINAL_DIR / "paired_diff.csv", index=False)
    build_vlt_diff(full_trades, "BASE_L45").to_csv(FINAL_DIR / "vault_trades_diff.csv", index=False)
    (FINAL_CACHE / "mc100_raw.json").write_text(json.dumps(mc_store))
    (FINAL_CACHE / "unbox_results.json").write_text(json.dumps({
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_100": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2 UNBOX + MC100 DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

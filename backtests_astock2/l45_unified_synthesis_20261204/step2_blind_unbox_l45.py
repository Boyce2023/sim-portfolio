#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_blind_unbox_l45.py — Single Blind VAULT Unboxing, Dual Paired-Diff & MC50 for L4.5."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L45 = Path(__file__).resolve().parent
sys.path.insert(0, str(L45))

from l45_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, EX_C6, IS_HI, IS_LO, L45_CACHE, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, build_l45_bundle, rss_mb, slice_d15_metrics,
)
from l45_schemes import apply_l45_scheme  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l45_audit_utils import build_vault_trades_diff_l45, perturb_l45_spec  # noqa: E402
from l43_common import score_l41_scheme  # noqa: E402
from l43_sim_engine import eval_paired_diff_l43, eval_single_signal_l43, run_l43_sim  # noqa: E402
from w10_audit_helpers import branch_breakdown, verify_raw_trades  # noqa: E402

RECENT_3Y_LO, RECENT_1Y_LO = "2024-01-01", "2025-12-03"


def eval_daily_top1_causal(
    b: dict[str, Any], qd: dict[int, list[dict[str, Any]]], e0_exit: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Daily-EW Top-1 using causal simulator exits (zero fwd_* files touched)."""
    dates, c3 = b["px"]["dates"], b["px"]["c300_c"]
    ents, jjs, hds, dss = [], [], [], []
    for et in sorted(qd):
        for c in qd[et]:
            if -2.0 <= float(c["gap_pct"]) <= 4.5 and float(c["score"]) >= 95.0:
                ents.append(int(et)); jjs.append(int(c["m"])); hds.append(int(c["hold_days"]))
                dss.append(str(dates[int(c["sig_t"])]))
                break
    ents_a, jjs_a, hds_a = np.array(ents, np.int32), np.array(jjs, np.int32), np.array(hds, np.int16)
    ds_a = np.array(dss)
    rets, holds, _ = eval_single_signal_l43(b["px"], b["ma5"], b["ctx43"], b["max_sc"], ents_a, jjs_a, hds_a, e0_exit)
    ex_ts = np.minimum(ents_a + holds, len(c3) - 1)
    c3_r = c3[ex_ts] / np.maximum(c3[np.maximum(ents_a - 1, 0)], 1e-6) - 1.0
    ok = np.isfinite(rets)

    def _sl(msk: np.ndarray) -> dict[str, float]:
        m = ok & msk
        if not m.any():
            return {"n": 0, "mean_pct": 0.0, "ex1_pct": 0.0, "wr_pct": 0.0, "c300_exc_pct": 0.0}
        r = rets[m]
        ex1 = float(np.mean(np.sort(r)[:-1])) if len(r) > 1 else float(np.mean(r))
        return {
            "n": int(m.sum()), "mean_pct": round(float(np.mean(r) * 100.0), 3),
            "ex1_pct": round(ex1 * 100.0, 3), "wr_pct": round(float(np.mean(r > 0) * 100.0), 2),
            "c300_exc_pct": round(float(np.mean(r - c3_r[m]) * 100.0), 3),
        }

    m_is = (ds_a >= IS_LO) & (ds_a <= IS_HI)
    m_val = (ds_a >= VAL_LO) & (ds_a <= VAL_HI) & (~((ds_a >= "2024-09-24") & (ds_a <= "2024-10-10")))
    m_vlt = (ds_a >= VLT_LO) & (ds_a <= VLT_HI)
    return {"is": _sl(m_is), "val": _sl(m_val), "iv": _sl(m_is | m_val), "vault": _sl(m_vlt), "full": _sl(m_is | m_val | m_vlt)}


def eval_one_scheme(
    eid: str, sp: dict[str, Any], b: dict[str, Any], rmaps: dict[str, Any],
    ref_map: dict[str, tuple[np.ndarray, dict[int, list[dict[str, Any]]]]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], pd.DataFrame, np.ndarray, dict[int, list[dict[str, Any]]]]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sc, tier, tk = apply_l45_scheme(b, sp)
    qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI)
    r30 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
    r30_in = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], False, -2.0, 4.5)
    r80 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 80.0, 95.0, sp["exit"], True, -2.0, 4.5)
    r120 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 120.0, 95.0, sp["exit"], True, -2.0, 4.5)
    assert r30["n_code6_ties"] == 0, f"{eid} code6 tie violation"

    m_full, m_incl = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
    m_is, m_val, m_vlt = slice_d15_metrics(r30, IS_LO, IS_HI, False), slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
    m_3y = slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, RECENT_3Y_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), RECENT_3Y_LO, VLT_HI, True)
    m_1y = slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, RECENT_1Y_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), RECENT_1Y_LO, VLT_HI, True)
    m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
    m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

    yr_mults = {
        str(yr): slice_d15_metrics(
            run_l43_sim(px, qd, ma5, ctx43, max_sc, f"{yr}-01-01", "2026-12-02" if yr == 2026 else f"{yr}-12-31", 30.0, 95.0, sp["exit"], True, -2.0, 4.5),
            f"{yr}-01-01", "2026-12-02" if yr == 2026 else f"{yr}-12-31", yr == 2024,
        )["mult"] for yr in range(2021, 2027)
    }
    anc_res = [slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, sd, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), sd, VLT_HI, True) for sd in ANCHORS_12]
    anc_m, anc_mdd = [x["mult"] for x in anc_res], [x["mdd_pct"] for x in anc_res]

    t1_ew = eval_daily_top1_causal(b, qd, sp["exit"])
    pd_rows: list[dict[str, Any]] = []
    pd_by_ref: dict[str, Any] = {}
    for ref_eid, (sc_ref, qd_ref) in ref_map.items():
        pi = build_paired_inputs_l45(b, sc_ref, qd_ref, sc, qd, 95.0, -2.0, 4.5)
        pda = eval_paired_diff_l43(px, ma5, ctx43, pi["ds_a"], pi["ent_ao"], pi["jj_ao"], pi["hd_ao"], pi["ent_an"], pi["jj_an"], pi["hd_an"], max_sc, max_sc, sp["exit"], sp["exit"], include_vault=True)
        pdt = eval_paired_diff_l43(px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"], pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, sp["exit"], sp["exit"], include_vault=True)
        pd_by_ref[ref_eid] = {"pd_top1": pdt, "pd_all": pda}
        for scope, obj in [("DAILY_TOP1", pdt), ("ALL_SIGNALS", pda)]:
            for sl in ("is", "val_ex924", "iv", "vault"):
                pd_rows.append({"ref_eid": ref_eid, "eid": eid, "scope": scope, "slice": sl, **obj[sl]})

    raw_aud = verify_raw_trades(r30["trades"], 30.0)
    assert raw_aud["same_day_swaps"] == 0 and raw_aud["vol_violations"] == 0
    tr = r30["trades"]
    avg_h = round(float(tr["hold_days"].mean()), 2) if not tr.empty else 0.0
    vlt_tr = tr[tr["entry_date"] >= VLT_LO] if not tr.empty else pd.DataFrame()
    avg_hv = round(float(vlt_tr["hold_days"].mean()), 2) if not vlt_tr.empty else 0.0

    res_obj = {
        "label": sp["label"], "n_code6_ties": r30["n_code6_ties"],
        "slot_30_full": m_full, "full_incl924_mult": m_incl["mult"],
        "slot_30_is": m_is, "slot_30_val": m_val, "slot_30_vlt": m_vlt,
        "recent_3y": m_3y, "recent_1y": m_1y,
        "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
        "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
        "avg_hold_full": avg_h, "avg_hold_vlt": avg_hv, "yearly_mult": yr_mults,
        "anchors_12": {"mults": anc_m, "min": round(min(anc_m), 4), "med": round(float(np.median(anc_m)), 4), "max": round(max(anc_m), 4), "worst_mdd": round(min(anc_mdd), 2)},
        "top1_ew": t1_ew, "paired_by_ref": pd_by_ref,
        "branches_full": branch_breakdown(tr, IS_LO, VLT_HI), "branches_vlt": branch_breakdown(tr, VLT_LO, VLT_HI), "raw_audit": raw_aud,
    }
    row_m = {
        "eid": eid, "label": sp["label"],
        "full_30_mult": m_full["mult"], "full_incl924_mult": m_incl["mult"],
        "full_ex3": m_full["ex3_mult"], "full_ex5": m_full["ex5_mult"],
        "full_mdd_pct": m_full["mdd_pct"], "full_calmar": m_full["calmar"], "full_n": m_full["n"], "avg_hold_full": avg_h,
        "full_c300_excess_pct": m_full["csi300_excess_pct"],
        "is_30_mult": m_is["mult"], "val_30_mult": m_val["mult"],
        "vlt_30_mult": m_vlt["mult"], "vlt_ex3": m_vlt["ex3_mult"], "vlt_ex5": m_vlt["ex5_mult"],
        "vlt_mdd_pct": m_vlt["mdd_pct"], "vlt_calmar": m_vlt["calmar"], "vlt_n": m_vlt["n"], "avg_hold_vlt": avg_hv,
        "vlt_wr_pct": m_vlt["wr_pct"], "vlt_pnl_ratio": m_vlt["pnl_ratio"], "vlt_mean_pct": m_vlt["mean_pct"], "vlt_c300_excess_pct": m_vlt["csi300_excess_pct"],
        "rec3y_mult": m_3y["mult"], "rec3y_excess_pct": m_3y["csi300_excess_pct"],
        "rec1y_mult": m_1y["mult"], "rec1y_excess_pct": m_1y["csi300_excess_pct"],
        "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"], "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
        "anc12_min": res_obj["anchors_12"]["min"], "anc12_med": res_obj["anchors_12"]["med"], "anc12_max": res_obj["anchors_12"]["max"],
        "t1_iv_pct": t1_ew["iv"]["mean_pct"], "t1_iv_exc": t1_ew["iv"]["c300_exc_pct"],
        "t1_vlt_pct": t1_ew["vault"]["mean_pct"], "t1_vlt_exc": t1_ew["vault"]["c300_exc_pct"],
        "ties_code6": r30["n_code6_ties"], "same_day_swaps": raw_aud["same_day_swaps"],
    }
    pv0, pvc = pd_by_ref["E0"]["pd_top1"]["vault"], pd_by_ref["C2"]["pd_top1"]["vault"]
    print(
        f"  {eid:15s} | FULL={m_full['mult']:6.2f}x(in924={m_incl['mult']:6.2f}x,ex3={m_full['ex3_mult']:5.2f}x,mdd={m_full['mdd_pct']:5.1f}%,cal={m_full['calmar']:4.2f})"
        f" | VLT={m_vlt['mult']:4.2f}x(ex3={m_vlt['ex3_mult']:4.2f}x,mdd={m_vlt['mdd_pct']:5.1f}%,n={m_vlt['n']:2d})"
        f" | T1_VLT={t1_ew['vault']['mean_pct']:+5.2f}%(vsE0={pv0['d_mean_pp']:+5.2f}pp,vsC2={pvc['d_mean_pp']:+5.2f}pp) | 12a={res_obj['anchors_12']['med']:4.2f}x"
    )
    return res_obj, row_m, pd_rows, tr, sc, qd


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L45_CACHE / "l45_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    b = build_l45_bundle(VLT_HI, "full")
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": b["px"]["dates"], "daily_ret": np.zeros(b["px"]["T"]), "held_frac": np.zeros(b["px"]["T"]), "trades": pd.DataFrame(), "c300": b["px"]["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    # First evaluate E0 and C2 to populate ref_map
    ref_map: dict[str, tuple[np.ndarray, dict[int, list[dict[str, Any]]]]] = {}
    for rk in ("E0", "C2"):
        sc_r, tr_r, tk_r = apply_l45_scheme(b, specs[rk])
        qd_r = build_l45_queue(b, sc_r, tr_r, tk_r, specs[rk], rmaps, VLT_HI)
        ref_map[rk] = (sc_r, qd_r)

    results, full_trades, rows_matrix, pd_rows = {}, {}, [], []
    print("=== [1. L4.5 Single Blind VAULT Unboxing (10 Frozen Schemes)] ===")
    for eid, sp in specs.items():
        r_obj, r_mat, pd_l, tr_df, _, _ = eval_one_scheme(eid, sp, b, rmaps, ref_map)
        results[eid], full_trades[eid] = r_obj, tr_df
        rows_matrix.append(r_mat); pd_rows.extend(pd_l)
        tr_df.to_csv(L45_CACHE / f"trades_{eid}.csv", index=False)

    assert abs(results["E0"]["slot_30_full"]["mult"] - 115.49) < 0.05
    assert abs(results["A1c"]["slot_30_full"]["mult"] - 141.63) < 0.05
    assert abs(results["C2"]["slot_30_full"]["mult"] - 171.15) < 0.05

    print("\n=== [2. MC50 (50x Random 10% Signal Day Drop + Joint +-10% Parameter Perturbation)] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in specs}
    all_dates = np.unique(b["feat"]["ds"])
    for _ in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt, g_sc = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.9, 1.1))
        scm_b, hdm, brm, rcm, trm = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        keep_d = set(rng.choice(all_dates, size=int(len(all_dates) * 0.90), replace=False).tolist())
        drop_mask = np.array([d in keep_d for d in b["feat"]["ds"]], dtype=bool)
        scm_d = np.where(drop_mask, scm_b, -1e9)
        for eid, sp in specs.items():
            sp_m, ex_m = perturb_l45_spec(sp, rng)
            scm, tier_m, top_k_m = apply_l45_scheme(b, sp_m, scm_d, brm, rcm, trm)
            qm = build_l45_queue(b, scm, tier_m, top_k_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm, br_arr=brm, rc_arr=rcm)
            rm = run_l43_sim(b["px"], qm, b["ma5"], b["ctx43"], b["max_sc"], IS_LO, VLT_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * g_sc)
            mf, mv = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[eid]["full"].append(mf["mult"]); mc_store[eid]["vlt"].append(mv["mult"]); mc_store[eid]["mdd"].append(mf["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for eid in specs:
        nom_f = results[eid]["slot_30_full"]["mult"]
        arr_f, arr_v, arr_m = np.array(mc_store[eid]["full"]), np.array(mc_store[eid]["vlt"]), np.array(mc_store[eid]["mdd"])
        f_med, v_med = float(np.median(arr_f)), float(np.median(arr_v))
        ret_pct, gt1, beat_c3 = round(f_med / max(nom_f, 1e-6) * 100.0, 1), round(float((arr_v > 1.0).mean() * 100.0), 1), round(float((arr_v > c3_vlt_mult).mean() * 100.0), 1)
        mc_summary[eid] = {"nom_full": nom_f, "full_med": round(f_med, 2), "retention_pct": ret_pct, "full_p25": round(float(np.quantile(arr_f, 0.25)), 2), "vlt_med": round(v_med, 2), "vlt_gt1_pct": gt1, "vlt_beat_c300_pct": beat_c3, "worst_mdd_pct": round(float(np.min(arr_m)), 2)}
        print(f"  MC {eid:15s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x (ret={ret_pct:5.1f}%) | VLT_med={v_med:4.2f}x (>1x:{gt1:5.1f}%, >C300:{beat_c3:5.1f}%) | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    vlt_diff_df = build_vault_trades_diff_l45(specs, full_trades)
    vlt_diff_df.to_csv(L45 / "vault_trades_diff.csv", index=False)
    pd.DataFrame(rows_matrix).to_csv(L45 / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L45 / "paired_diff.csv", index=False)

    out_all = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_50": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L45_CACHE / "l45_unbox_results.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False))
    print(f"\n[L4.5 BLIND UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

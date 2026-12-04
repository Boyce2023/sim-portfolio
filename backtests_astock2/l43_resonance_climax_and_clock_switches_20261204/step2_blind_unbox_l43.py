#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_blind_unbox_l43.py — Single Blind VAULT Unboxing, 50x Neutral MC & Full Forensic Audit for L4.3."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L43 = Path(__file__).resolve().parent
sys.path.insert(0, str(L43))

from l43_audit_utils import build_vault_trades_diff, perturb_l43_spec, verify_l43_trunc_parity  # noqa: E402
from l43_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO,
    L43_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, adjust_entry_scores,
    build_l43_ctx, compute_daily_max_nonclx_sc, compute_row_sw2_flags,
    load_gap_pct_only, load_l41_pool, load_px_hub, prepare_l41_extras,
    prepare_w10_features, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from l43_sim_engine import (  # noqa: E402
    build_l41_queue, eval_paired_diff_l43, prepare_ma5, run_l43_sim,
)
from step1_freeze_l43_iv import build_paired_inputs  # noqa: E402
from w10_audit_helpers import branch_breakdown, verify_raw_trades  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L43_CACHE / "l43_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]

    px = load_px_hub(VLT_HI)
    df = load_l41_pool("full")
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(df.columns))
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns))
    gap = load_gap_pct_only("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc_base, hd_base, br_base, rcnt_base, tier_base = score_l41_scheme(feat, extras, B1_SPEC)
    ma5_arr = prepare_ma5(px)
    ctx = build_l43_ctx(px, VLT_HI)
    flags = compute_row_sw2_flags(df, ctx)
    max_sc_base = compute_daily_max_nonclx_sc(df, sc_base, flags["is_climax"], ctx["T"], B1_SPEC["thr"])

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    cfg_e0 = specs["E0"]["exit"]
    results: dict[str, Any] = {}
    full_trades: dict[str, pd.DataFrame] = {}
    max_sc_map: dict[str, np.ndarray] = {}
    rows_matrix: list[dict[str, Any]] = []
    pd_rows: list[dict[str, Any]] = []

    print("=== [1. Single Blind VAULT Unboxing: L4.3] ===")
    for eid, sp in specs.items():
        sc_cur = adjust_entry_scores(sc_base, flags, sp["entry"])
        max_sc_cur = max_sc_base if sp["entry"]["entry_mode"] == "none" else compute_daily_max_nonclx_sc(df, sc_cur, flags["is_climax"], ctx["T"], B1_SPEC["thr"])
        max_sc_map[eid] = max_sc_cur
        qd = build_l41_queue(df, px, sc_cur, B1_SPEC["thr"], hd_base, br_base, feat["tie_ortho"], rcnt_base, tier_arr=tier_base, end_cutoff=VLT_HI)

        r30 = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, IS_LO, VLT_HI, 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        r30_in924 = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, IS_LO, VLT_HI, 30.0, B1_SPEC["thr"], sp["exit"], False, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        r80 = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, IS_LO, VLT_HI, 80.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        r120 = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, IS_LO, VLT_HI, 120.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        assert r30["n_code6_ties"] == 0, f"{eid} code6 tie violation"
        full_trades[eid] = r30["trades"]

        m_full = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        m_incl = slice_d15_metrics(r30_in924, IS_LO, VLT_HI, False)
        m_is_s = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        m_val_s = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        m_vlt_s = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        yr_mults = {}
        for yr in range(2021, 2027):
            ylo, yhi = (f"{yr}-01-01", "2026-12-02") if yr == 2026 else (f"{yr}-01-01", f"{yr}-12-31")
            r_yr = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, ylo, yhi, 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
            yr_mults[str(yr)] = slice_d15_metrics(r_yr, ylo, yhi, yr == 2024)["mult"]

        anc_m, anc_mdd = [], []
        for sd in ANCHORS_12:
            ra = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, sd, VLT_HI, 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
            ma_s = slice_d15_metrics(ra, sd, VLT_HI, True)
            anc_m.append(ma_s["mult"]); anc_mdd.append(ma_s["mdd_pct"])

        pi = build_paired_inputs(df, feat["ds"], feat["tie_ortho"], gap, sc_base, hd_base, tier_base, sc_cur, B1_SPEC["thr"], B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        pda = eval_paired_diff_l43(px, ma5_arr, ctx, pi["ds_a"], pi["ent_ao"], pi["jj_ao"], pi["hd_ao"], pi["ent_an"], pi["jj_an"], pi["hd_an"], max_sc_base, max_sc_cur, cfg_e0, sp["exit"], include_vault=True)
        pdt = eval_paired_diff_l43(px, ma5_arr, ctx, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"], pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc_base, max_sc_cur, cfg_e0, sp["exit"], include_vault=True)

        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        assert raw_aud["same_day_swaps"] == 0, f"{eid} same_day_swaps violation"
        assert raw_aud["vol_violations"] == 0, f"{eid} vol_violations"
        avg_h = round(float(r30["trades"]["hold_days"].mean()), 2) if not r30["trades"].empty else 0.0
        vlt_tr = r30["trades"][r30["trades"]["entry_date"] >= VLT_LO] if not r30["trades"].empty else pd.DataFrame()
        avg_hv = round(float(vlt_tr["hold_days"].mean()), 2) if not vlt_tr.empty else 0.0

        results[eid] = {
            "label": sp["label"], "n_code6_ties": r30["n_code6_ties"],
            "slot_30_full": m_full, "full_incl924_mult": m_incl["mult"],
            "slot_30_is": m_is_s, "slot_30_val": m_val_s, "slot_30_vlt": m_vlt_s,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "avg_hold_full": avg_h, "avg_hold_vlt": avg_hv, "yearly_mult": yr_mults,
            "anchors_12": {"mults": anc_m, "min": round(min(anc_m), 4), "med": round(float(np.median(anc_m)), 4), "max": round(max(anc_m), 4), "worst_mdd": round(min(anc_mdd), 2)},
            "pd_all": pda, "pd_top1": pdt,
            "exit_reasons_vlt": vlt_tr["exit_reason"].value_counts().to_dict() if not vlt_tr.empty else {},
            "branches_vlt": branch_breakdown(r30["trades"], VLT_LO, VLT_HI),
            "raw_audit": raw_aud,
        }
        rows_matrix.append({
            "eid": eid, "label": sp["label"],
            "full_30_mult": m_full["mult"], "full_incl924_mult": m_incl["mult"],
            "full_ex3": m_full["ex3_mult"], "full_ex5": m_full["ex5_mult"],
            "full_mdd_pct": m_full["mdd_pct"], "full_calmar": m_full["calmar"], "full_n": m_full["n"], "avg_hold_full": avg_h,
            "is_30_mult": m_is_s["mult"], "val_30_mult": m_val_s["mult"],
            "vlt_30_mult": m_vlt_s["mult"], "vlt_ex3": m_vlt_s["ex3_mult"],
            "vlt_mdd_pct": m_vlt_s["mdd_pct"], "vlt_n": m_vlt_s["n"], "avg_hold_vlt": avg_hv,
            "vlt_wr_pct": m_vlt_s["wr_pct"], "vlt_mean_pct": m_vlt_s["mean_pct"], "vlt_c300_excess_pct": m_vlt_s["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_min": results[eid]["anchors_12"]["min"], "anc12_med": results[eid]["anchors_12"]["med"], "anc12_max": results[eid]["anchors_12"]["max"],
            "ties_code6": r30["n_code6_ties"], "same_day_swaps": raw_aud["same_day_swaps"],
        })
        for scope, pd_obj in [("DAILY_TOP1", pdt), ("ALL_SIGNALS", pda)]:
            for sl_nm in ("is", "val_ex924", "iv", "vault"):
                pd_rows.append({"eid": eid, "scope": scope, "slice": sl_nm, **pd_obj[sl_nm]})
        print(f"  {eid:3s} | FULL={m_full['mult']:6.2f}x(in924={m_incl['mult']:6.2f}x,ex3={m_full['ex3_mult']:5.2f}x,mdd={m_full['mdd_pct']:5.1f}%,cal={m_full['calmar']:4.2f},n={m_full['n']:2d}) | VLT={m_vlt_s['mult']:4.2f}x(ex3={m_vlt_s['ex3_mult']:4.2f}x,mdd={m_vlt_s['mdd_pct']:5.1f}%,n={m_vlt_s['n']:2d}) | T1_VLT={pdt['vault']['d_mean_pp']:+5.2f}pp(chg={pdt['vault']['n_chg']}) | 12a={results[eid]['anchors_12']['med']:4.2f}x")

    print("\n=== [2. 50x Neutral Joint +-10% Monte Carlo across All L4.3 Schemes] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in specs}
    for _ in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt = float(rng.uniform(-2.0, 2.0))
        g_sc = float(rng.uniform(0.9, 1.1))
        scm_b, hdm, brm, rcm, trm = score_l41_scheme(feat, extras, B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        for eid, sp in specs.items():
            ent_m, ex_m = perturb_l43_spec(sp, rng)
            fl_m = compute_row_sw2_flags(df, ctx, ent_m)
            scm = adjust_entry_scores(scm_b, fl_m, ent_m)
            max_m = compute_daily_max_nonclx_sc(df, scm, fl_m["is_climax"], ctx["T"], thm)
            qm = build_l41_queue(df, px, scm, thm, hdm, brm, feat["tie_ortho"], rcm, tier_arr=trm, end_cutoff=VLT_HI)
            rm = run_l43_sim(px, qm, ma5_arr, ctx, max_m, IS_LO, VLT_HI, 30.0, thm, ex_m, True, B1_SPEC["min_gap"], float(B1_SPEC["max_gap"]) * g_sc)
            mf, mv = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[eid]["full"].append(mf["mult"]); mc_store[eid]["vlt"].append(mv["mult"]); mc_store[eid]["mdd"].append(mf["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for eid in specs:
        nom_f = results[eid]["slot_30_full"]["mult"]
        arr_f, arr_v, arr_m = np.array(mc_store[eid]["full"]), np.array(mc_store[eid]["vlt"]), np.array(mc_store[eid]["mdd"])
        f_med, v_med = float(np.median(arr_f)), float(np.median(arr_v))
        ret_pct = round(f_med / max(nom_f, 1e-6) * 100.0, 1)
        gt1 = round(float((arr_v > 1.0).mean() * 100.0), 1)
        beat_c3 = round(float((arr_v > c3_vlt_mult).mean() * 100.0), 1)
        mc_summary[eid] = {"nom_full": nom_f, "full_med": round(f_med, 2), "retention_pct": ret_pct, "full_p25": round(float(np.quantile(arr_f, 0.25)), 2), "vlt_med": round(v_med, 2), "vlt_gt1_pct": gt1, "vlt_beat_c300_pct": beat_c3, "worst_mdd_pct": round(float(np.min(arr_m)), 2)}
        print(f"  MC {eid:3s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x (ret={ret_pct:5.1f}%) | VLT_med={v_med:4.2f}x (>1x:{gt1:5.1f}%, >C300:{beat_c3:5.1f}%) | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    vlt_diff_df = build_vault_trades_diff(px, ma5_arr, ctx, max_sc_map, specs, full_trades)
    vlt_diff_df.to_csv(L43 / "vault_trades_diff.csv", index=False)
    for eid, tdf in full_trades.items():
        tdf.to_csv(L43_CACHE / f"trades_{eid}.csv", index=False)

    del df, feat, extras, ma5_arr, ctx, px
    gc.collect()
    trunc_parity = verify_l43_trunc_parity(specs, full_trades)
    print(f"\n=== [3. 2024/12/31 Physical Truncation Parity] ===\n  all_exact={all(v['exact_match'] for v in trunc_parity.values())} | max_diff={max(v['max_ret_diff'] for v in trunc_parity.values())}")

    pd.DataFrame(rows_matrix).to_csv(L43 / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L43 / "paired_diff.csv", index=False)
    out_all = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "d1_status": frozen["d1_status"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"], "csi300_vlt_mult": c3_vlt_mult,
        "results": results, "mc_50": mc_summary, "trunc_parity": trunc_parity,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L43_CACHE / "l43_unbox_results.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False))
    print(f"\n[L4.3 BLIND UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_blind_unbox_l4.py — Single Blind VAULT Unboxing & Complete Forensic Audit for L4 (C0..C6)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

W10 = Path(__file__).resolve().parent
sys.path.insert(0, str(W10))

from w10_audit_helpers import branch_breakdown, eval_daily_ew_slice, verify_raw_trades, verify_trunc_parity
from w10_common import (
    ANCHORS_12, CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS,
    IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    compute_quantile_mono, load_parquet_sharded, load_px_hub, rss_mb, slice_d15_metrics,
)
from w10_common_scorers import prepare_w10_features, score_l4_scheme
from w10_sim_engine import build_w10_queue, eval_exit_paired_diff, run_w10_sim


def main() -> None:
    t0 = time.time()
    frozen = json.loads((CACHE_DIR / "l4_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]
    # Add isolated ThickTrail-only ablation (ROT=10d) for clean additive attribution
    specs_eval = dict(specs)
    specs_eval["C6_ThickOnly"] = {**specs["C6"], "label": "L4_Res+Thick20_Only (ROT10d)", "rot_hold": 10}

    px = load_px_hub(VLT_HI)
    df = load_parquet_sharded(CACHE_DIR / "w10_feat_full.parquet")
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(df.columns)), "Leakage: fwd_* in feat!"
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns)), "Leakage: old shell in feat!"
    fwd = pd.read_parquet(CACHE_DIR / "w10_fwd_full.parquet")
    mkt_df = pd.read_parquet(CACHE_DIR / "w10_mkt_ew_full.parquet")
    feat = prepare_w10_features(df, px)

    ds = feat["ds"]
    gap = fwd["gap_pct"].to_numpy(float)
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

    # CSI300 matching 10d return map for DEW excess check
    c3 = px["c300_c"]
    c3_map: dict[str, float] = {}
    for t_i, d_s in enumerate(px["dates"][:-11]):
        c3_map[str(d_s)] = float(c3[min(t_i + 11, len(c3) - 1)] / max(c3[t_i + 1], 1e-9) - 1.0)

    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    m_vlt = (ds >= VLT_LO) & (ds <= VLT_HI)
    c3_vlt_mult = round(float(slice_d15_metrics({"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": c3}, VLT_LO, VLT_HI, False)["csi300_mult"]), 4)

    results: dict[str, Any] = {}
    full_trades: dict[str, pd.DataFrame] = {}
    queues_by_cid: dict[str, dict[int, list[dict[str, Any]]]] = {}
    rows_matrix: list[dict[str, Any]] = []

    print("=== [1. Single Blind VAULT Unboxing: C0..C6] ===")
    for cid, sp in specs_eval.items():
        sc, hd, br, rcnt = score_l4_scheme(feat, "C6" if cid == "C6_ThickOnly" else cid, sp)
        qd = build_w10_queue(
            df, px, sc, sp["thr"] - 3.0, hd, br,
            tie_arr=None if sp["use_code6_tie"] else feat["tie_ortho"],
            res_cnt_arr=rcnt, end_cutoff=VLT_HI, use_code6_tie=sp["use_code6_tie"],
        )
        queues_by_cid[cid] = qd
        r30 = run_w10_sim(px, qd, IS_LO, VLT_HI, 30.0, sp["thr"], sp["exit_cfg"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        r80 = run_w10_sim(px, qd, IS_LO, VLT_HI, 80.0, sp["thr"], sp["exit_cfg"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        r120 = run_w10_sim(px, qd, IS_LO, VLT_HI, 120.0, sp["thr"], sp["exit_cfg"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        if not sp["use_code6_tie"]:
            assert r30["n_code6_ties"] == 0, f"{cid} code6 tie violation: {r30['n_code6_ties']}"
        full_trades[cid] = r30["trades"]

        m_full = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        m_is_s = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        m_val_s = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        m_vlt_s = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        yr_mults = {}
        for yr in range(2021, 2027):
            ylo, yhi = (f"{yr}-01-01", "2026-12-02") if yr == 2026 else (f"{yr}-01-01", f"{yr}-12-31")
            r_yr = run_w10_sim(px, qd, ylo, yhi, 30.0, sp["thr"], sp["exit_cfg"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
            yr_mults[str(yr)] = slice_d15_metrics(r_yr, ylo, yhi, yr == 2024)["mult"]

        anc_m, anc_mdd = [], []
        for sd in ANCHORS_12:
            ra = run_w10_sim(px, qd, sd, VLT_HI, 30.0, sp["thr"], sp["exit_cfg"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
            ma_s = slice_d15_metrics(ra, sd, VLT_HI, True)
            anc_m.append(ma_s["mult"]); anc_mdd.append(ma_s["mdd_pct"])

        dew_is = eval_daily_ew_slice(sc, gap, ds, br, hd, fwd_cols, mkt_maps, c3_map, sp["thr"], sp, m_is)
        dew_val = eval_daily_ew_slice(sc, gap, ds, br, hd, fwd_cols, mkt_maps, c3_map, sp["thr"], sp, m_val)
        dew_vlt = eval_daily_ew_slice(sc, gap, ds, br, hd, fwd_cols, mkt_maps, c3_map, sp["thr"], sp, m_vlt)

        # 5-bin monotonicity across full eligible rows (or >= thr-20 for active universe)
        el_m = sc > -1e8
        mono_vlt = compute_quantile_mono(sc[el_m & m_vlt], fwd_cols[10][el_m & m_vlt], 5)
        mono_iv = compute_quantile_mono(sc[el_m & (m_is | m_val)], fwd_cols[10][el_m & (m_is | m_val)], 5)

        results[cid] = {
            "label": sp["label"], "n_code6_ties": r30["n_code6_ties"],
            "slot_30_full": m_full, "slot_30_is": m_is_s, "slot_30_val": m_val_s, "slot_30_vlt": m_vlt_s,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "yearly_mult": yr_mults,
            "anchors_12": {"mults": anc_m, "min": round(min(anc_m), 4), "med": round(float(np.median(anc_m)), 4), "max": round(max(anc_m), 4), "worst_mdd": round(min(anc_mdd), 2)},
            "dew_is": dew_is, "dew_val": dew_val, "dew_vlt": dew_vlt,
            "mono_iv": mono_iv, "mono_vlt": mono_vlt,
            "branches_full": branch_breakdown(r30["trades"], IS_LO, VLT_HI),
            "branches_vlt": branch_breakdown(r30["trades"], VLT_LO, VLT_HI),
            "raw_audit": verify_raw_trades(r30["trades"], 30.0) if cid in ("C0", "C2", "C5", "C6") else {},
        }
        rows_matrix.append({
            "cid": cid, "label": sp["label"],
            "dew_is_pct": dew_is["mean_pct"], "dew_val_pct": dew_val["mean_pct"], "dew_vlt_pct": dew_vlt["mean_pct"],
            "dew_vlt_ex1_pct": dew_vlt["ex1_pct"], "dew_vlt_alpha_pct": dew_vlt["alpha_mkt_pct"],
            "full_30_mult": m_full["mult"], "full_ex3": m_full["ex3_mult"], "full_ex5": m_full["ex5_mult"],
            "full_mdd_pct": m_full["mdd_pct"], "full_calmar": m_full["calmar"], "full_n": m_full["n"],
            "vlt_30_mult": m_vlt_s["mult"], "vlt_ex3": m_vlt_s["ex3_mult"], "vlt_mdd_pct": m_vlt_s["mdd_pct"], "vlt_n": m_vlt_s["n"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"], "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_med": results[cid]["anchors_12"]["med"], "anc12_min": results[cid]["anchors_12"]["min"],
            "ties_code6": r30["n_code6_ties"],
        })
        print(f"  {cid:12s} | DEW_VLT={dew_vlt['mean_pct']:+5.2f}%(a={dew_vlt['alpha_mkt_pct']:+5.2f}%) | FULL={m_full['mult']:6.2f}x(ex3={m_full['ex3_mult']:5.2f}x,mdd={m_full['mdd_pct']:5.1f}%,cal={m_full['calmar']:4.2f},n={m_full['n']:2d}) | VLT={m_vlt_s['mult']:4.2f}x(n={m_vlt_s['n']:2d}) | 80b={m80_f['mult']:5.2f}x({m80_v['mult']:4.2f}x) | 12a={results[cid]['anchors_12']['med']:4.2f}x(min={results[cid]['anchors_12']['min']:4.2f}x)")

    # 2. Paired-Difference Exit Mirror across IS, VAL_EX924, VAULT on identical C5 signal set
    print("\n=== [2. Paired-Difference Exit Mirror across IS / VAL_EX924 / VAULT] ===")
    sp5 = specs["C5"]
    sc5, hd5, br5, _ = score_l4_scheme(feat, "C5", sp5)
    sig_m = (sc5 >= sp5["thr"]) & (gap >= sp5["min_gap"]) & (gap <= sp5["max_gap"])
    ent_ti = df["sig_ti"].to_numpy(np.int32)[sig_m] + 1
    jj_s = df["j"].to_numpy(np.int32)[sig_m]
    ds_s, h_old, br_s = ds[sig_m], hd5[sig_m], br5[sig_m]
    exit_mirror: dict[str, Any] = {}
    for enm, h_new, cfg_new in [
        ("ThickTrail_pk20_dd9", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}),
        ("ROT8d + ThickTrail_pk20_dd9 (C6)", np.where(br_s == "ROT", 8, h_old), {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}),
        ("Thick20_dd9 + EarlyCut(-6.5%,2d)", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09, "early_cut_days": 2, "early_cut_ret": -0.065}),
        ("Thick20_dd9 + Climax(3.2x,0.28)", h_old, {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09, "climax_vol_mult": 3.2, "climax_clv": 0.28}),
    ]:
        rpd = eval_exit_paired_diff(px, ds_s, ent_ti, jj_s, h_old, sp5["exit_cfg"], h_new, cfg_new)
        exit_mirror[enm] = rpd
        print(f"  {enm:34s} | IS:{rpd['is']['d_mean_pp']:+.3f}pp(chg={rpd['is']['n_chg']},wr={rpd['is']['chg_wr_pct']}%) | VAL:{rpd['val_ex924']['d_mean_pp']:+.3f}pp(chg={rpd['val_ex924']['n_chg']},wr={rpd['val_ex924']['chg_wr_pct']}%) | VLT:{rpd['vault']['d_mean_pp']:+.3f}pp(chg={rpd['vault']['n_chg']},wr={rpd['vault']['chg_wr_pct']}%,q05:{rpd['vault']['q05_old_pct']}->{rpd['vault']['q05_new_pct']})")

    # 3. 50x Neutral Joint +-10% Monte Carlo Perturbation across C0, C1, C2, C4, C5, C6
    print("\n=== [3. 50x Neutral Joint +-10% Monte Carlo (Full & VAULT)] ===")
    rng = np.random.default_rng(20261203)
    mc_cids = ("C0", "C1", "C2", "C4", "C5", "C6")
    mc_store: dict[str, dict[str, list[float]]] = {c: {"full": [], "vlt": [], "mdd": []} for c in mc_cids}
    for _ in range(50):
        mc = {
            "f_pol": float(rng.uniform(0.9, 1.1)), "f_us": float(rng.uniform(0.9, 1.1)),
            "f_pb": float(rng.uniform(0.9, 1.1)), "f_ign": float(rng.uniform(0.9, 1.1)),
            "f_rot": float(rng.uniform(0.9, 1.1)), "f_res": float(rng.uniform(0.9, 1.1)),
        }
        dt = float(rng.uniform(-2.0, 2.0))
        g_sc = float(rng.uniform(0.9, 1.1))
        pk_sc = float(rng.uniform(0.9, 1.1))
        dd_sc = float(rng.uniform(0.9, 1.1))
        for cid in mc_cids:
            sp = specs[cid]
            sc_m, hd_m, br_m, rc_m = score_l4_scheme(feat, cid, sp, mc)
            th_m = float(sp["thr"]) + dt
            ec_m = dict(sp["exit_cfg"])
            if "harv_pk" in ec_m:
                ec_m["harv_pk"] = float(ec_m["harv_pk"]) * pk_sc
                ec_m["harv_dd"] = float(ec_m["harv_dd"]) * dd_sc
            qm = build_w10_queue(
                df, px, sc_m, th_m, hd_m, br_m,
                tie_arr=None if sp["use_code6_tie"] else feat["tie_ortho"],
                res_cnt_arr=rc_m, end_cutoff=VLT_HI, use_code6_tie=sp["use_code6_tie"],
            )
            rm = run_w10_sim(px, qm, IS_LO, VLT_HI, 30.0, th_m, ec_m, True, sp["min_gap"], float(sp["max_gap"]) * g_sc, sp["branch_gaps"])
            mf = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[cid]["full"].append(mf["mult"]); mc_store[cid]["vlt"].append(mv["mult"]); mc_store[cid]["mdd"].append(mf["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for cid in mc_cids:
        nom_f = results[cid]["slot_30_full"]["mult"]
        arr_f, arr_v, arr_m = np.array(mc_store[cid]["full"]), np.array(mc_store[cid]["vlt"]), np.array(mc_store[cid]["mdd"])
        f_med, v_med = float(np.median(arr_f)), float(np.median(arr_v))
        ret_pct = round(f_med / max(nom_f, 1e-6) * 100.0, 1)
        gt1 = round(float((arr_v > 1.0).mean() * 100.0), 1)
        beat_c3 = round(float((arr_v > c3_vlt_mult).mean() * 100.0), 1)
        mc_summary[cid] = {
            "nom_full": nom_f, "full_med": round(f_med, 2), "retention_pct": ret_pct,
            "full_p25": round(float(np.quantile(arr_f, 0.25)), 2),
            "vlt_med": round(v_med, 2), "vlt_gt1_pct": gt1, "vlt_beat_c300_pct": beat_c3,
            "worst_mdd_pct": round(float(np.min(arr_m)), 2),
        }
        print(f"  MC {cid:4s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x (ret={ret_pct:5.1f}%) | VLT_med={v_med:4.2f}x (>1x:{gt1:5.1f}%, >C300:{beat_c3:5.1f}%) | worst_mdd={mc_summary[cid]['worst_mdd_pct']:5.1f}%")

    # 4. Free full pool & verify 2024/12/31 physical truncation parity
    del df, fwd, feat, mkt_df, queues_by_cid
    gc.collect()
    px_tr = load_px_hub("2024-12-31")
    df_tr = load_parquet_sharded(CACHE_DIR / "w10_feat_trunc.parquet")
    feat_tr = prepare_w10_features(df_tr, px_tr)
    trunc_parity = verify_trunc_parity(None, feat_tr, df_tr, px_tr, full_trades, specs)
    print(f"\n=== [4. 2024/12/31 Physical Truncation Parity] ===\n  {trunc_parity}")

    # Save CSVs & JSON
    pd.DataFrame(rows_matrix).to_csv(W10 / "showdown_matrix.csv", index=False)
    full_trades["C6"].to_csv(W10 / "trades_best.csv", index=False)

    f12 = json.loads((CACHE_DIR / "fund_12month_distribution.json").read_text())
    fa_rows = []
    for k, arr_m in f12.items():
        for row in arr_m:
            fa_rows.append({"factor": k, **row})
    pd.DataFrame(fa_rows).to_csv(W10 / "factor_atlas_check.csv", index=False)

    out_all = {
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "exit_mirror": exit_mirror,
        "mc_50": mc_summary, "trunc_parity": trunc_parity,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (CACHE_DIR / "l4_unbox_results.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False))
    print(f"[UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
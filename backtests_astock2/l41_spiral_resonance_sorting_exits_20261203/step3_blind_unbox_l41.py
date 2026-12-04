#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_blind_unbox_l41.py — Single Blind VAULT Unboxing & Full Forensic Audit for L4.1 (B0..B5)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import (  # noqa: E402
    ANCHORS_12, CUTOFF_924_HI, CUTOFF_924_LO, FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS,
    IS_HI, IS_LO, L41_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    compute_quantile_mono, load_l41_fwd, load_l41_mkt_ew, load_l41_pool,
    load_px_hub, rss_mb, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, eval_paired_diff_subset, run_l41_sim  # noqa: E402
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from step2_freeze_l41_iv import EX_C6, prepare_l41_extras, score_l41_scheme  # noqa: E402
from w10_audit_helpers import branch_breakdown, eval_daily_ew_slice, verify_raw_trades  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def verify_l41_trunc_parity(
    feat_tr: dict[str, Any], ext_tr: dict[str, np.ndarray], df_tr: pd.DataFrame,
    px_tr: dict[str, Any], full_trades: dict[str, pd.DataFrame], specs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bid, sp in specs.items():
        sc, hd, br, rc, tr = score_l41_scheme(feat_tr, ext_tr, sp)
        qd = build_l41_queue(df_tr, px_tr, sc, sp["thr"], hd, br, feat_tr["tie_ortho"], rc, tier_arr=tr, end_cutoff="2024-12-31")
        rt = run_l41_sim(px_tr, qd, IS_LO, "2024-12-31", 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades[bid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_t) == len(tr_f)
        max_d = 0.0
        same_tk = False; same_dt = False
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        out[bid] = {"n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)), "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6), "max_ret_diff": round(max_d, 8)}
    return out


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L41_CACHE / "l41_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]

    px = load_px_hub(VLT_HI)
    df = load_l41_pool("full")
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(df.columns))
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns))
    fwd = load_l41_fwd("full")
    mkt_df = load_l41_mkt_ew("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)

    ds = feat["ds"]
    gap = fwd["gap_pct"].to_numpy(float)
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}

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
    rows_matrix: list[dict[str, Any]] = []

    print("=== [1. Single Blind VAULT Unboxing: B0..B5] ===")
    for bid, sp in specs.items():
        sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, sp)
        qd = build_l41_queue(df, px, sc, sp["thr"] - 3.0, hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VLT_HI)
        r30 = run_l41_sim(px, qd, IS_LO, VLT_HI, 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        r30_in924 = run_l41_sim(px, qd, IS_LO, VLT_HI, 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], False, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        r80 = run_l41_sim(px, qd, IS_LO, VLT_HI, 80.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        r120 = run_l41_sim(px, qd, IS_LO, VLT_HI, 120.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        assert r30["n_code6_ties"] == 0, f"{bid} code6 tie violation: {r30['n_code6_ties']}"
        full_trades[bid] = r30["trades"]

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
            r_yr = run_l41_sim(px, qd, ylo, yhi, 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
            yr_mults[str(yr)] = slice_d15_metrics(r_yr, ylo, yhi, yr == 2024)["mult"]

        anc_m, anc_mdd = [], []
        for sd in ANCHORS_12:
            ra = run_l41_sim(px, qd, sd, VLT_HI, 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
            ma_s = slice_d15_metrics(ra, sd, VLT_HI, True)
            anc_m.append(ma_s["mult"]); anc_mdd.append(ma_s["mdd_pct"])

        dew_is = eval_daily_ew_slice(sc, gap, ds, br, hd, fwd_cols, mkt_maps, c3_map, sp["thr"], sp, m_is)
        dew_val = eval_daily_ew_slice(sc, gap, ds, br, hd, fwd_cols, mkt_maps, c3_map, sp["thr"], sp, m_val)
        dew_vlt = eval_daily_ew_slice(sc, gap, ds, br, hd, fwd_cols, mkt_maps, c3_map, sp["thr"], sp, m_vlt)

        t1_is = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, sp["thr"], sp["min_gap"], sp["max_gap"], m_is, tier_arr=tier)
        t1_val = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, sp["thr"], sp["min_gap"], sp["max_gap"], m_val, tier_arr=tier)
        t1_vlt = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, sp["thr"], sp["min_gap"], sp["max_gap"], m_vlt, tier_arr=tier)

        el_m = sc > -1e8
        mono_iv = compute_quantile_mono(sc[el_m & (m_is | m_val)], fwd_cols[10][el_m & (m_is | m_val)], 5)
        mono_vlt = compute_quantile_mono(sc[el_m & m_vlt], fwd_cols[10][el_m & m_vlt], 5)
        buy_m = (sc >= sp["thr"]) & (gap >= sp["min_gap"]) & (gap <= sp["max_gap"])
        mono_buy_iv = compute_quantile_mono(sc[buy_m & (m_is | m_val)], fwd_cols[10][buy_m & (m_is | m_val)], 5)
        mono_buy_vlt = compute_quantile_mono(sc[buy_m & m_vlt], fwd_cols[10][buy_m & m_vlt], 5)

        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        results[bid] = {
            "label": sp["label"], "n_code6_ties": r30["n_code6_ties"],
            "slot_30_full": m_full, "full_incl924_mult": m_incl["mult"],
            "slot_30_is": m_is_s, "slot_30_val": m_val_s, "slot_30_vlt": m_vlt_s,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "yearly_mult": yr_mults,
            "anchors_12": {"mults": anc_m, "min": round(min(anc_m), 4), "med": round(float(np.median(anc_m)), 4), "max": round(max(anc_m), 4), "worst_mdd": round(min(anc_mdd), 2)},
            "dew_is": dew_is, "dew_val": dew_val, "dew_vlt": dew_vlt,
            "top1_is": t1_is, "top1_val": t1_val, "top1_vlt": t1_vlt,
            "mono_iv": mono_iv, "mono_vlt": mono_vlt,
            "mono_buy_iv": mono_buy_iv, "mono_buy_vlt": mono_buy_vlt,
            "branches_full": branch_breakdown(r30["trades"], IS_LO, VLT_HI),
            "branches_vlt": branch_breakdown(r30["trades"], VLT_LO, VLT_HI),
            "raw_audit": raw_aud,
        }
        rows_matrix.append({
            "bid": bid, "label": sp["label"],
            "top1_is_pct": t1_is["mean"], "top1_val_pct": t1_val["mean"], "top1_vlt_pct": t1_vlt["mean"],
            "top1_vlt_alpha": t1_vlt["alpha"],
            "dew_vlt_pct": dew_vlt["mean_pct"], "dew_vlt_alpha_pct": dew_vlt["alpha_mkt_pct"],
            "full_30_mult": m_full["mult"], "full_incl924_mult": m_incl["mult"],
            "full_ex3": m_full["ex3_mult"], "full_ex5": m_full["ex5_mult"],
            "full_mdd_pct": m_full["mdd_pct"], "full_calmar": m_full["calmar"], "full_n": m_full["n"],
            "is_30_mult": m_is_s["mult"], "val_30_mult": m_val_s["mult"],
            "vlt_30_mult": m_vlt_s["mult"], "vlt_ex3": m_vlt_s["ex3_mult"],
            "vlt_mdd_pct": m_vlt_s["mdd_pct"], "vlt_n": m_vlt_s["n"],
            "vlt_wr_pct": m_vlt_s["wr_pct"], "vlt_mean_pct": m_vlt_s["mean_pct"],
            "vlt_c300_excess_pct": m_vlt_s["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_min": results[bid]["anchors_12"]["min"],
            "anc12_med": results[bid]["anchors_12"]["med"],
            "anc12_max": results[bid]["anchors_12"]["max"],
            "ties_code6": r30["n_code6_ties"],
        })
        print(f"  {bid} | Top1_VLT={t1_vlt['mean']:+5.2f}%(a={t1_vlt['alpha']:+5.2f}%) | FULL={m_full['mult']:6.2f}x(in924={m_incl['mult']:6.2f}x,ex3={m_full['ex3_mult']:5.2f}x,mdd={m_full['mdd_pct']:5.1f}%,cal={m_full['calmar']:4.2f},n={m_full['n']:2d}) | VLT={m_vlt_s['mult']:4.2f}x(ex3={m_vlt_s['ex3_mult']:4.2f}x,mdd={m_vlt_s['mdd_pct']:5.1f}%,n={m_vlt_s['n']:2d}) | 80b={m80_f['mult']:5.2f}x({m80_v['mult']:4.2f}x) | 12a={results[bid]['anchors_12']['med']:4.2f}x")

    # 2. Module 2 Sorter Blind Comparison Table on B2 (IS+VAL vs VAULT)
    print("\n=== [2. Module 2 All 4 Sorters Comparison on B2 (IS+VAL vs Blind VAULT)] ===")
    sp_b2 = specs["B2"]
    sc2, hd2, br2, rc2, _ = score_l41_scheme(feat, extras, sp_b2)
    sp2_a, bcn_a, ext_a = extras["sp2"], extras["bcn08"], extras["ext_zt"]
    lasa_a = df["lhb_lasa_buy_pct"].fillna(0.0).to_numpy(float)
    inst1_a = df["stk_lhb_inst_to_amt"].fillna(0.0).to_numpy(float)
    b180_a = feat["b180"]
    from l41_common import pwl
    spiral_str = pwl(sp2_a, [0.10, 0.25, 0.45], [0.0, 1.5, 3.0]) + pwl(bcn_a, [0.0, 1.0, 2.0], [0.0, 1.5, 3.0]) + pwl(ext_a, [0.02, 0.04, 0.07], [0.0, 1.0, 2.0])
    clean_adj = pwl(lasa_a, [0.0, 8.0, 18.0], [1.5, 0.0, -3.0]) + pwl(inst1_a, [0.0, 0.02, 0.08], [0.0, 1.5, 3.0]) + pwl(b180_a, [0.88, 0.96, 1.0], [0.0, 1.5, 3.0])
    sorter_comp = {}
    for snm, r_sc, tr_a, t_a in [
        ("Sort_Base", sc2, np.zeros(len(df), np.int32), feat["tie_ortho"]),
        ("Sort_SpiralFirst_0.5x", np.where(sc2 >= 95.0, sc2 + 0.5 * spiral_str, sc2), np.zeros(len(df), np.int32), feat["tie_ortho"] + 1e-4 * sp2_a),
        ("Sort_ResTier_ge3", sc2, (rc2 >= 3).astype(np.int32), feat["tie_ortho"]),
        ("Sort_ResTier_ge4", sc2, (rc2 >= 4).astype(np.int32), feat["tie_ortho"]),
        ("Sort_InstClean_0.5x", np.where(sc2 >= 95.0, sc2 + 0.5 * clean_adj, sc2), np.zeros(len(df), np.int32), feat["tie_ortho"] + 1e-4 * inst1_a),
    ]:
        t1i = eval_daily_top1_ew(r_sc, t_a, gap, ds, br2, hd2, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_is, tier_arr=tr_a)
        t1v = eval_daily_top1_ew(r_sc, t_a, gap, ds, br2, hd2, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_val, tier_arr=tr_a)
        t1lt = eval_daily_top1_ew(r_sc, t_a, gap, ds, br2, hd2, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, m_vlt, tier_arr=tr_a)
        qs = build_l41_queue(df, px, r_sc, 95.0, hd2, br2, t_a, rc2, tier_arr=tr_a, end_cutoff=VLT_HI)
        rs = run_l41_sim(px, qs, IS_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        mf, mlt = slice_d15_metrics(rs, IS_LO, VLT_HI, True), slice_d15_metrics(rs, VLT_LO, VLT_HI, True)
        sorter_comp[snm] = {
            "top1_is": t1i["mean"], "top1_val": t1v["mean"], "top1_vlt": t1lt["mean"],
            "top1_vlt_alpha": t1lt["alpha"], "full_mult": mf["mult"], "vlt_mult": mlt["mult"], "mdd_pct": mf["mdd_pct"],
        }
        print(f"  {snm:22s}: Top1=(IS:{t1i['mean']:+.2f}/VAL:{t1v['mean']:+.2f}/VLT:{t1lt['mean']:+.2f}%,a={t1lt['alpha']:+.2f}%) | FULL={mf['mult']:6.2f}x VLT={mlt['mult']:4.2f}x MDD={mf['mdd_pct']:5.1f}%")

    # 3. Module 4 Per-Branch Paired-Diff Table (IS / VAL_EX924 / IV / VAULT) on B3 signal set
    print("\n=== [3. Module 4 Per-Branch Paired-Diff Audit (IS / VAL_EX924 / VAULT)] ===")
    sp3 = specs["B3"]
    sc3, hd3, br3, rc3, tr3 = score_l41_scheme(feat, extras, sp3)
    sig_m = (sc3 >= sp3["thr"]) & (gap >= sp3["min_gap"]) & (gap <= sp3["max_gap"])
    pd_rows: list[dict[str, Any]] = []
    branch_tests = [
        ("SG", 10, [("hold_8d", 8, EX_C6, False), ("hold_12d", 12, EX_C6, False), ("pk15_dd7", 10, {**EX_C6, "harv_pk": 0.15, "harv_dd": 0.07}, False), ("pk25_dd11", 10, {**EX_C6, "harv_pk": 0.25, "harv_dd": 0.11}, False)]),
        ("POL", 15, [("hold_12d", 12, EX_C6, False), ("hold_18d", 18, EX_C6, False), ("pk25_dd11 (ACCEPTED)", 15, {**EX_C6, "harv_pk": 0.25, "harv_dd": 0.11}, True), ("zt_ext_0", 15, {**EX_C6, "zt_ext_max": 0}, False)]),
        ("ROT", 8, [("hold_6d", 6, EX_C6, False), ("hold_10d", 10, EX_C6, False), ("dead_5d_lt2%", 8, {**EX_C6, "dead_age": 5, "dead_max_ret": -0.02}, False)]),
        ("PB", 10, [("hold_8d", 8, EX_C6, False), ("hold_12d", 12, EX_C6, False), ("fat15_keep75", 10, {**EX_C6, "fat_arm": 0.15, "fat_keep": 0.75}, False)]),
        ("US", 20, [("hold_15d", 15, EX_C6, False), ("hold_25d", 25, EX_C6, False), ("pk25_dd11", 20, {**EX_C6, "harv_pk": 0.25, "harv_dd": 0.11}, False)]),
    ]
    for b_nm, hd0, tests in branch_tests:
        mb = sig_m & (br3 == b_nm)
        ent_ti = df["sig_ti"].to_numpy(np.int32)[mb] + 1
        jj_s = df["j"].to_numpy(np.int32)[mb]
        ds_s = ds[mb]
        h_old = np.full(int(mb.sum()), hd0, dtype=np.int16)
        for lnm, hv, cfg_n, acc in tests:
            rpd = eval_paired_diff_subset(px, ds_s, ent_ti, jj_s, h_old, EX_C6, np.full(int(mb.sum()), hv, dtype=np.int16), cfg_n)
            ri, rv, riv, rlt = rpd["is"], rpd["val_ex924"], rpd["iv"], rpd["vault"]
            pd_rows.append({
                "branch": b_nm, "variant": lnm, "accepted": acc,
                "iv_n_sig": riv["n"], "iv_n_chg": riv["n_chg"], "iv_better": riv["better"], "iv_worse": riv["worse"],
                "iv_chg_wr_pct": riv["chg_wr_pct"], "is_d_mean_pp": ri["d_mean_pp"],
                "val_d_mean_pp": rv["d_mean_pp"], "iv_d_mean_pp": riv["d_mean_pp"], "iv_d_ex1_pp": riv["d_ex1_pp"],
                "vlt_n_sig": rlt["n"], "vlt_n_chg": rlt["n_chg"], "vlt_better": rlt["better"], "vlt_worse": rlt["worse"],
                "vlt_chg_wr_pct": rlt["chg_wr_pct"], "vlt_d_mean_pp": rlt["d_mean_pp"],
                "vlt_q05_old": rlt["q05_old_pct"], "vlt_q05_new": rlt["q05_new_pct"],
            })
            print(f"  {b_nm:3s} {lnm:20s} [{'ACC' if acc else 'REJ'}]: IS={ri['d_mean_pp']:+.3f}pp VAL={rv['d_mean_pp']:+.3f}pp IV_wr={riv['chg_wr_pct']:5.1f}%(chg={riv['n_chg']}) | VLT={rlt['d_mean_pp']:+.3f}pp(chg={rlt['n_chg']},W{rlt['better']}/L{rlt['worse']},wr={rlt['chg_wr_pct']}%)")

    # 4. 50x Neutral Joint +-10% Monte Carlo across ALL B0..B5
    print("\n=== [4. 50x Neutral Joint +-10% Monte Carlo across B0..B5] ===")
    rng = np.random.default_rng(20261203)
    mc_store: dict[str, dict[str, list[float]]] = {b: {"full": [], "vlt": [], "mdd": []} for b in specs}
    for _ in range(50):
        mc = {
            "f_pol": float(rng.uniform(0.9, 1.1)), "f_us": float(rng.uniform(0.9, 1.1)),
            "f_pb": float(rng.uniform(0.9, 1.1)), "f_ign": float(rng.uniform(0.9, 1.1)),
            "f_rot": float(rng.uniform(0.9, 1.1)), "f_res": float(rng.uniform(0.9, 1.1)),
            "f_rot_sp": float(rng.uniform(0.9, 1.1)),
        }
        dt = float(rng.uniform(-2.0, 2.0))
        g_sc = float(rng.uniform(0.9, 1.1))
        pk_sc = float(rng.uniform(0.9, 1.1))
        dd_sc = float(rng.uniform(0.9, 1.1))
        for bid, sp in specs.items():
            scm, hdm, brm, rcm, trm = score_l41_scheme(feat, extras, sp, mc)
            thm = float(sp["thr"]) + dt
            ecm = {**sp["exit_cfg"], "harv_pk": float(sp["exit_cfg"]["harv_pk"]) * pk_sc, "harv_dd": float(sp["exit_cfg"]["harv_dd"]) * dd_sc}
            bxm = {kb: {**vb, "harv_pk": float(vb["harv_pk"]) * pk_sc, "harv_dd": float(vb["harv_dd"]) * dd_sc} for kb, vb in sp["branch_exits"].items()}
            qm = build_l41_queue(df, px, scm, thm, hdm, brm, feat["tie_ortho"], rcm, tier_arr=trm, end_cutoff=VLT_HI)
            rm = run_l41_sim(px, qm, IS_LO, VLT_HI, 30.0, thm, ecm, bxm, True, sp["min_gap"], float(sp["max_gap"]) * g_sc, sp["branch_gaps"])
            mf = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[bid]["full"].append(mf["mult"]); mc_store[bid]["vlt"].append(mv["mult"]); mc_store[bid]["mdd"].append(mf["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for bid in specs:
        nom_f = results[bid]["slot_30_full"]["mult"]
        arr_f, arr_v, arr_m = np.array(mc_store[bid]["full"]), np.array(mc_store[bid]["vlt"]), np.array(mc_store[bid]["mdd"])
        f_med, v_med = float(np.median(arr_f)), float(np.median(arr_v))
        ret_pct = round(f_med / max(nom_f, 1e-6) * 100.0, 1)
        gt1 = round(float((arr_v > 1.0).mean() * 100.0), 1)
        beat_c3 = round(float((arr_v > c3_vlt_mult).mean() * 100.0), 1)
        mc_summary[bid] = {
            "nom_full": nom_f, "full_med": round(f_med, 2), "retention_pct": ret_pct,
            "full_p25": round(float(np.quantile(arr_f, 0.25)), 2),
            "vlt_med": round(v_med, 2), "vlt_gt1_pct": gt1, "vlt_beat_c300_pct": beat_c3,
            "worst_mdd_pct": round(float(np.min(arr_m)), 2),
        }
        print(f"  MC {bid}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x (ret={ret_pct:5.1f}%) | VLT_med={v_med:4.2f}x (>1x:{gt1:5.1f}%, >C300:{beat_c3:5.1f}%) | worst_mdd={mc_summary[bid]['worst_mdd_pct']:5.1f}%")

    # Threshold cliff check on B5 in IS+VAL_EX924
    sp5 = specs["B5"]
    sc5, hd5, br5, rc5, tr5 = score_l41_scheme(feat, extras, sp5)
    iv_mults = {}
    for dt in (-1.0, 0.0, 1.0):
        q5 = build_l41_queue(df, px, sc5, sp5["thr"] + dt, hd5, br5, feat["tie_ortho"], rc5, tier_arr=tr5, end_cutoff=VAL_HI)
        r5 = run_l41_sim(px, q5, IS_LO, VAL_HI, 30.0, sp5["thr"] + dt, sp5["exit_cfg"], sp5["branch_exits"], True, sp5["min_gap"], sp5["max_gap"], sp5["branch_gaps"])
        iv_mults[dt] = slice_d15_metrics(r5, IS_LO, VAL_HI, True)["mean_pct"]
    max_cliff_pp = round(max(abs(iv_mults[1.0] - iv_mults[0.0]), abs(iv_mults[-1.0] - iv_mults[0.0])), 2)

    # 5. Free full pool & verify 2024/12/31 physical truncation parity
    del df, fwd, feat, extras, mkt_df
    gc.collect()
    px_tr = load_px_hub("2024-12-31")
    df_tr = load_l41_pool("trunc")
    feat_tr = prepare_w10_features(df_tr, px_tr)
    ext_tr = prepare_l41_extras(df_tr)
    trunc_parity = verify_l41_trunc_parity(feat_tr, ext_tr, df_tr, px_tr, full_trades, specs)
    print(f"\n=== [5. 2024/12/31 Physical Truncation Parity] ===\n  {trunc_parity}")

    # Save CSVs & JSON
    pd.DataFrame(rows_matrix).to_csv(L41 / "showdown_matrix.csv", index=False)
    full_trades["B5"].to_csv(L41 / "trades_best.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L41 / "branch_exit_paired_diff.csv", index=False)

    out_all = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult,
        "max_threshold_cliff_pp": max_cliff_pp,
        "results": results,
        "sorter_comparison": sorter_comp,
        "mc_50": mc_summary,
        "trunc_parity": trunc_parity,
        "runtime_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
    }
    (L41_CACHE / "l41_unbox_results.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False))
    print(f"\n[UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

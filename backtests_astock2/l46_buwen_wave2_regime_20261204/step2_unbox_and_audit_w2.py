#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unbox_and_audit_w2.py — Single blind VAULT unbox, factor_audit.csv, showdown_matrix.csv & MC50."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W2 = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W2))

from l46_w2_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, E0_EXIT, IS_HI, IS_LO,
    L46_W2_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, branch_breakdown,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    eval_paired_diff_l43, eval_single_signal_l43, rss_mb, run_l43_sim,
    score_l41_scheme, slice_d15_metrics, verify_raw_trades,
)
from l46_w2_features import build_wave2_features  # noqa: E402
from l46_w2_schemes import apply_w2_scheme, perturb_w2_spec  # noqa: E402


def build_factor_audit_w2(
    b: dict[str, Any], w2: dict[str, Any], sc_base: np.ndarray, unbox_pd: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Audit W2A/W2B/W2C signals across IS/VAL/VAULT."""
    px, df, ti = b["px"], b["df"], w2["ti"]
    T = int(px["T"])
    th50, th80 = w2["th50"], w2["th80"]
    c300_dd120, c300_r20 = w2["c300_dd120"], w2["c300_r20"]

    cl_r50 = (th50["med_r20"] > 0.01) & (th50["pct_ma20"] > 0.50) & (th50["top3_t4"] >= 45.0)
    cl_r80 = (th80["med_r20"] > 0.01) & (th80["pct_ma20"] > 0.50) & (th80["top3_t4"] >= 45.0)
    sc_rec50 = np.where(w2["sg_rec_elig"] & cl_r50[ti] & w2["c3_lag"][ti], w2["sc_sg_rec_raw"] + 7.0, -1e9)
    sc_rot50 = np.where((~w2["reg_dual"][ti]) & (th50["med_r20"] > 0.02)[ti] & (th50["pct_ma20"] > 0.55)[ti] & (th50["top3_t4"] >= 50.0)[ti], w2["sc_rot_noreg"], -1e9)

    m_pool = (sc_base >= 95.0) | (sc_rec50 >= 95.0) | (sc_rot50 >= 95.0)
    ti_e = ti[m_pool]
    jj_e = df["j"].to_numpy(np.int32)[m_pool]
    ent_e = np.minimum(ti_e + 1, T - 1)
    p_in, p_pv = px["ao"][ent_e, jj_e], px["pac"][ent_e, jj_e]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_e = np.where((p_in > 0) & (p_pv > 0), (p_in / p_pv - 1.0) * 100.0, 99.0)
    buy_e = (ti_e + 1 < T - 1) & px["buyable_open"][ent_e, jj_e] & (p_in > 0) & (gap_e >= -2.0) & (gap_e <= 4.5)

    hd_e = np.where((sc_base < 95.0) & (sc_rec50 >= 95.0), np.int16(10), np.where((sc_base < 95.0) & (sc_rot50 >= 95.0), np.int16(8), b["hd0"]))[m_pool][buy_e]
    rets, _, _ = eval_single_signal_l43(px, b["ma5"], b["ctx43"], b["max_sc"], ent_e[buy_e], jj_e[buy_e], hd_e, E0_EXIT)
    ds = df["date"].astype(str).to_numpy()[m_pool][buy_e]
    br = b["br0"][m_pool][buy_e]
    in_base = (sc_base >= 95.0)[m_pool][buy_e]

    s_df = pd.DataFrame({"date": ds, "ret": rets * 100.0})
    s_df["wd"] = s_df["ret"] - s_df.groupby("date")["ret"].transform("mean")
    s_df["has2"] = s_df.groupby("date")["ret"].transform("count") >= 2
    ret_a, wd_a, has2 = s_df["ret"].to_numpy(), s_df["wd"].to_numpy(), s_df["has2"].to_numpy()

    def _sl(arr: np.ndarray) -> np.ndarray:
        return arr[m_pool][buy_e]

    ti_s = ti_e[buy_e]
    is_nonpol = br != "POL"
    pwa, pmr, ddp, rk20 = _sl(w2["prior_wave_amp"]), _sl(w2["prior_max_r20"]), _sl(w2["dd_pk60"]), _sl(w2["rk20"])
    fc, rt20, avm20, r20 = _sl(w2["fc"]), _sl(w2["rt20"]), _sl(w2["avm20"]), _sl(w2["r20"])

    items = [
        ("W2A_SGRecov_CL50", (_sl(sc_rec50) >= 95.0) & (~in_base), np.ones(len(ds), bool), "W2A_SGRecov_Safe"),
        ("W2A_SGRecov_CL80", (w2["sg_rec_elig"][m_pool][buy_e] & cl_r80[ti_s] & w2["c3_lag"][ti_s] & ((w2["sc_sg_rec_raw"][m_pool][buy_e] + 7.0) >= 95.0)) & (~in_base), np.ones(len(ds), bool), "W2A_SGRecov_Th80"),
        ("W2A_ROT_Unlock", (_sl(sc_rot50) >= 95.0) & (~in_base), np.ones(len(ds), bool), "W2A_ROT_Unlock"),
        ("W2B_FakeBear_ROT", (c300_dd120[ti_s] > -0.10) & (th50["med_r20"][ti_s] < -0.03) & (th50["pct_ma20"][ti_s] < 0.35) & (br == "ROT"), in_base, "W2B_BearVeto_ROT"),
        ("W2B_BearWeak_NonPOL", (th50["med_r20"][ti_s] < -0.01) & (th50["pct_ma20"][ti_s] < 0.42) & is_nonpol, in_base, "W2B_FakeBear_Soft6"),
        ("W2B_DivBear_NonPOL", ((c300_r20[ti_s] - th50["med_r20"][ti_s]) >= 0.03) & (th50["pct_ma20"][ti_s] < 0.38) & is_nonpol, in_base, "W2B_DivBear_Soft5"),
        ("W2C_Wave2Lag_NonPOL", is_nonpol & (pwa >= 0.35) & (ddp <= -0.05) & (rk20 < 0.85), in_base, "W2C_LagOnly_Pen5"),
        ("W2C_Wave1Light_NonPOL", is_nonpol & (pmr < 0.25) & (fc >= 15.0) & (rt20 <= 8.0) & (avm20 >= 1.25) & (r20 >= 0.02) & (r20 <= 0.30), in_base, "W2C_Lag5_W1_15"),
    ]
    periods = {
        "IS": (ds >= IS_LO) & (ds <= IS_HI),
        "VAL": (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))),
        "VAULT": (ds >= VLT_LO) & (ds <= VLT_HI),
    }

    rows = []
    for fname, cond, univ, ref_eid in items:
        row: dict[str, Any] = {"factor": fname, "linked_scheme": ref_eid}
        pd_ref = unbox_pd[ref_eid]
        for pl, pm in periods.items():
            m1, m0 = pm & univ & cond, pm & univ & (~cond)
            r1 = float(ret_a[m1].mean()) if m1.any() else np.nan
            r0 = float(ret_a[m0].mean()) if m0.any() else np.nan
            w1m = float(wd_a[m1 & has2].mean()) if (m1 & has2).any() else np.nan
            w0m = float(wd_a[m0 & has2].mean()) if (m0 & has2).any() else np.nan
            pd_s = pd_ref["val_ex924" if pl == "VAL" else pl.lower()]
            row[f"{pl}_n_hit"] = int(m1.sum())
            row[f"{pl}_hit_pct"] = round(r1, 2) if np.isfinite(r1) else np.nan
            row[f"{pl}_non_pct"] = round(r0, 2) if np.isfinite(r0) else np.nan
            row[f"{pl}_raw_diff_pp"] = round(r1 - r0, 2) if (np.isfinite(r1) and np.isfinite(r0)) else np.nan
            row[f"{pl}_wd_diff_pp"] = round(w1m - w0m, 2) if (np.isfinite(w1m) and np.isfinite(w0m)) else np.nan
            row[f"{pl}_t1_n_chg"] = int(pd_s["n_chg"])
            row[f"{pl}_t1_wr_pct"] = float(pd_s["chg_wr_pct"])
            row[f"{pl}_t1_diff_pp"] = float(pd_s["d_mean_pp"])
        rows.append(row)
    return pd.DataFrame(rows)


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
                    "new_code": "", "new_name": "", "new_strat": "", "new_ret_pct": np.nan, "ret_diff_pp": round(-float(r0.ret_pct), 2),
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
    frozen = json.loads((L46_W2_CACHE / "w2_frozen_specs.json").read_text())
    specs: dict[str, Any] = frozen["specs"]
    b = build_l45_bundle(VLT_HI, "full")
    w2 = build_wave2_features(b, VLT_HI, include_w1=True)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_w2_scheme(b, w2, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)

    results, full_trades, rows_m, pd_rows, unbox_pd = {}, {}, [], [], {}
    print("=== [L4.6 Wave 2: Single Blind VAULT Unboxing (16 Frozen Specs)] ===")
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_w2_scheme(b, w2, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        r30 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
        r30_in = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], False, -2.0, 4.5)
        r80 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 80.0, 95.0, sp["exit"], True, -2.0, 4.5)
        r120 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 120.0, 95.0, sp["exit"], True, -2.0, 4.5)
        assert r30["n_code6_ties"] == 0, f"{eid} code6 tie"
        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        assert raw_aud["same_day_swaps"] == 0 and raw_aud["vol_violations"] == 0

        mf, mi_in = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        mi, mv, mvl = slice_d15_metrics(r30, IS_LO, IS_HI, False), slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m_3y = slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, "2024-01-01", VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), "2024-01-01", VLT_HI, True)
        m_1y = slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, "2025-12-03", VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), "2025-12-03", VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)
        anc_m = [slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, sd, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), sd, VLT_HI, True)["mult"] for sd in ANCHORS_12]

        pi = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
        pdt = eval_paired_diff_l43(px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"], pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, sp_base["exit"], sp["exit"], include_vault=True)
        unbox_pd[eid] = pdt
        for sl in ("is", "val_ex924", "iv", "vault"):
            pd_rows.append({"eid": eid, "slice": sl, **pdt[sl]})

        tr = r30["trades"]
        results[eid] = {
            "label": sp["label"], "slot_30_full": mf, "full_incl924_mult": mi_in["mult"],
            "slot_30_is": mi, "slot_30_val": mv, "slot_30_vlt": mvl,
            "recent_3y": m_3y, "recent_1y": m_1y,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "paired_vs_base": pdt, "branches_vlt": branch_breakdown(tr, VLT_LO, VLT_HI),
        }
        full_trades[eid] = tr
        tr.to_csv(L46_W2_CACHE / f"trades_{eid}.csv", index=False)
        rows_m.append({
            "eid": eid, "label": sp["label"],
            "full_30_mult": mf["mult"], "full_incl924_mult": mi_in["mult"],
            "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_n": mf["n"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"], "vlt_ex5": mvl["ex5_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_pnl_ratio": mvl["pnl_ratio"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "t1_is_pp": pdt["is"]["d_mean_pp"], "t1_val_pp": pdt["val_ex924"]["d_mean_pp"],
            "t1_vlt_pp": pdt["vault"]["d_mean_pp"], "t1_vlt_ex1_pp": pdt["vault"]["d_ex1_pp"],
            "t1_vlt_chg": pdt["vault"]["n_chg"], "t1_vlt_wr": pdt["vault"]["chg_wr_pct"],
        })
        pv = pdt["vault"]
        print(
            f"  {eid:18s} | FULL={mf['mult']:6.2f}x(in924={mi_in['mult']:6.2f}x,ex3={mf['ex3_mult']:5.2f}x,120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+6.1f}%) | T1_VLT={pv['d_mean_pp']:+5.2f}pp({pv['n_chg']:2d},{pv['chg_wr_pct']:3.0f}%)"
        )

    assert abs(results["BASE_L45"]["slot_30_full"]["mult"] - 235.1993) < 0.05

    # MC50
    print("\n=== [MC50 (50x Random 10% Signal Day Drop + Joint +-10% Parameter Perturbation)] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in specs}
    all_dates = np.unique(b["feat"]["ds"])
    for _ in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt, g_sc = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.9, 1.1))
        scm_b, hdm, brm, rcm, trm = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        keep_d = set(rng.choice(all_dates, size=int(len(all_dates) * 0.90), replace=False).tolist())
        scm_d = np.where(np.array([d in keep_d for d in b["feat"]["ds"]], dtype=bool), scm_b, -1e9)
        for eid, sp in specs.items():
            sp_m, ex_m = perturb_w2_spec(sp, rng)
            scm, tier_m, tk_m, brm_w, hdm_w = apply_w2_scheme(b, w2, sp_m, scm_d, brm, rcm, trm)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_w, br_arr=brm_w, rc_arr=rcm)
            rm = run_l43_sim(px, qm, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * g_sc)
            mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[eid]["full"].append(mf_m["mult"]); mc_store[eid]["vlt"].append(mv_m["mult"]); mc_store[eid]["mdd"].append(mf_m["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for row in rows_m:
        eid = row["eid"]
        nom_f = row["full_30_mult"]
        af, av, am = np.array(mc_store[eid]["full"]), np.array(mc_store[eid]["vlt"]), np.array(mc_store[eid]["mdd"])
        f_med, v_med = float(np.median(af)), float(np.median(av))
        mc_summary[eid] = {
            "full_med": round(f_med, 2), "retention_pct": round(f_med / max(nom_f, 1e-6) * 100.0, 1),
            "vlt_med": round(v_med, 2), "vlt_beat_c300_pct": round(float((av > c3_vlt_mult).mean() * 100.0), 1),
            "worst_mdd_pct": round(float(np.min(am)), 2),
        }
        row["mc50_full_med"] = mc_summary[eid]["full_med"]
        row["mc50_vlt_med"] = mc_summary[eid]["vlt_med"]
        row["mc50_ret_pct"] = mc_summary[eid]["retention_pct"]
        row["mc50_worst_mdd"] = mc_summary[eid]["worst_mdd_pct"]
        print(f"  MC {eid:18s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x ({mc_summary[eid]['retention_pct']:4.1f}%) | VLT_med={v_med:4.2f}x | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    fa_df = build_factor_audit_w2(b, w2, sc_base, unbox_pd)
    fa_df.to_csv(L46_W2 / "factor_audit.csv", index=False)
    pd.DataFrame(rows_m).to_csv(L46_W2 / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L46_W2 / "paired_diff.csv", index=False)
    vlt_diff_df = build_vlt_diff(full_trades, "BASE_L45")
    vlt_diff_df.to_csv(L46_W2 / "vault_trades_diff.csv", index=False)
    print("\n=== [VAULT Trades Diff vs BASE_L45] ===")
    if not vlt_diff_df.empty:
        print(vlt_diff_df.to_string(index=False))

    out_unbox = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_50": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L46_W2_CACHE / "w2_unbox_results.json").write_text(json.dumps(out_unbox, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2 UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

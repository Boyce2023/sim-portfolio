#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unbox_and_audit_w4b.py — Single blind VAULT unbox, showdown_matrix, factor_audit, MC50 & case logs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W4B = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W4B))

from l46_w4b_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, E0_EXIT, IS_HI, IS_LO,
    L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, branch_breakdown,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    build_wave1_features, build_wave2_features, build_wave3_features,
    eval_paired_diff_l43, eval_single_signal_l43, rss_mb, run_l43_sim,
    score_l41_scheme, slice_d15_metrics, verify_raw_trades,
)
from l46_w4b_features import build_wave4b_features  # noqa: E402
from l46_w4b_schemes import apply_w4b_scheme, perturb_w4b_spec  # noqa: E402


def build_vlt_diff(full_trades: dict[str, pd.DataFrame], base_eid: str = "BASE_L45") -> pd.DataFrame:
    tr0 = full_trades[base_eid]
    v0 = tr0[tr0["entry_date"].astype(str) >= VLT_LO].copy()
    m0 = {str(r.entry_date): r for r in v0.itertuples(index=False)}
    rows = []
    for eid, trx in full_trades.items():
        if eid == base_eid:
            continue
        vx = trx[trx["entry_date"].astype(str) >= VLT_LO].copy()
        mx = {str(r.entry_date): r for r in vx.itertuples(index=False)}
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


def build_factor_and_bin_audits(
    b: dict[str, Any], w4b: dict[str, Any], sc_w12: np.ndarray, br_w12: np.ndarray, hd_w12: np.ndarray,
    unbox_pd_w12: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit 4B-1 and 4B-2 factors + empirical crowding & relay curves across IS / VAL / VAULT."""
    px, df, ctx43 = b["px"], b["df"], b["ctx43"]
    T = int(px["T"])
    m_elig = sc_w12 >= 95.0
    ti_e = df["sig_ti"].to_numpy(np.int32)[m_elig]
    jj_e = df["j"].to_numpy(np.int32)[m_elig]
    ent_e = np.minimum(ti_e + 1, T - 1)
    p_in, p_pv = px["ao"][ent_e, jj_e], px["pac"][ent_e, jj_e]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_e = np.where((p_in > 0) & (p_pv > 0), (p_in / p_pv - 1.0) * 100.0, 99.0)
    buy_e = (ti_e + 1 < T - 1) & px["buyable_open"][ent_e, jj_e] & (p_in > 0) & (gap_e >= -2.0) & (gap_e <= 4.5)

    rets, _, _ = eval_single_signal_l43(px, b["ma5"], ctx43, b["max_sc"], ent_e[buy_e], jj_e[buy_e], hd_w12[m_elig][buy_e], E0_EXIT)
    ds = df["date"].astype(str).to_numpy()[m_elig][buy_e]
    br = br_w12[m_elig][buy_e]
    s_df = pd.DataFrame({"date": ds, "ret": rets * 100.0})
    s_df["wd"] = s_df["ret"] - s_df.groupby("date")["ret"].transform("mean")
    s_df["has2"] = s_df.groupby("date")["ret"].transform("count") >= 2
    ret_a, wd_a, has2 = s_df["ret"].to_numpy(), s_df["wd"].to_numpy(), s_df["has2"].to_numpy()

    def _sl(arr: np.ndarray) -> np.ndarray:
        return arr[m_elig][buy_e]

    ffc, fhp = _sl(w4b["full_fc"]), _sl(w4b["full_hp"])
    pm1c, pm1n = _sl(w4b["pm1_cnt"]), _sl(w4b["pm1_nh"])
    pm_nhr, act_s = _sl(w4b["pm_nhr"]), _sl(w4b["act_sizable"])
    r20, r5, avm20 = _sl(w4b["r20"]), _sl(w4b["r5"]), _sl(w4b["avm20"])
    ldr20, b180, rt20, not_w2c = _sl(w4b["ldr_r20"]), _sl(w4b["b180"]), _sl(w4b["rt20"]), _sl(w4b["not_w2c"])

    ovh_basic = (br == "SG") & (r20 >= 0.30) & (r5 >= 0.08)
    ovh_comb = (~np.isin(br, ["PB", "POL"])) & (((r20 >= 0.30) & (r5 >= 0.08) & (avm20 >= 1.4)) | ((r20 >= 0.32) & (ffc > 280)))
    rel_ok = (br != "POL") & (ldr20 >= 0.28) & (r20 >= 0.03) & (r20 <= 0.25) & not_w2c & (b180 >= 0.85) & (avm20 >= 1.15) & (rt20 >= 2.0)

    items = [
        ("4B1_SweetSpot_15to220_NonPB", (ffc >= 15.0) & (ffc <= 220.0) & (br != "PB"), "W4B1_InvU_W12"),
        ("4B1_Crowd>350_ZeroPM_NonPB", (ffc > 350.0) & (pm1n == 0) & (br != "PB"), "W4B1_Crowd350_W12"),
        ("4B1_Crowd>300_ZeroPM_NonPB", (ffc > 300.0) & (pm1n == 0) & (br != "PB"), "W4B1_Crowd300_W12"),
        ("4B1_PM_NH_Ratio>=0.30_All", pm_nhr >= 0.30, "W4B1_ActPM_W12"),
        ("4B1_ActPM_Sizable_SG_US", (act_s >= 0.30) & np.isin(br, ["SG", "US"]), "W4B1_ActPM_W12"),
        ("4B1_ActPM_Uncrowded_NonROT", (pm1c >= 1) & (ffc <= 250.0) & (br != "ROT"), "W4B1_ActPM_W12"),
        ("4B2_SG_OvhBasic(r20>=30,r5>=8)", ovh_basic, "W4B2_SGOvh_W12"),
        ("4B2_OvhComb_NonPB(ClxOrCrowd)", ovh_comb, "W4B2_OvhComb_W12"),
        ("4B2_HealthyRelay_NonPOL", rel_ok, "W4B2_Relay_W12"),
        ("4B2_HealthyRelay_SG_PB_US", rel_ok & (br != "ROT"), "W4B2_Relay_W12"),
    ]

    periods = {
        "IS": (ds >= IS_LO) & (ds <= IS_HI),
        "VAL": (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))),
        "VAULT": (ds >= VLT_LO) & (ds <= VLT_HI),
    }

    rows = []
    for fname, cond, ref_eid in items:
        row: dict[str, Any] = {"factor": fname, "linked_scheme": ref_eid}
        pd_ref = unbox_pd_w12[ref_eid]
        for pl, pm in periods.items():
            m1, m0 = pm & cond, pm & (~cond)
            r1 = float(ret_a[m1].mean()) if m1.any() else np.nan
            r0 = float(ret_a[m0].mean()) if m0.any() else np.nan
            w1_m = float(wd_a[m1 & has2].mean()) if (m1 & has2).any() else np.nan
            w0_m = float(wd_a[m0 & has2].mean()) if (m0 & has2).any() else np.nan
            p_key = "val_ex924" if pl == "VAL" else pl.lower()
            pd_s = pd_ref[p_key]
            row[f"{pl}_n_hit"] = int(m1.sum())
            row[f"{pl}_hit_pct"] = round(r1, 2) if np.isfinite(r1) else np.nan
            row[f"{pl}_non_pct"] = round(r0, 2) if np.isfinite(r0) else np.nan
            row[f"{pl}_raw_diff_pp"] = round(r1 - r0, 2) if (np.isfinite(r1) and np.isfinite(r0)) else np.nan
            row[f"{pl}_wd_diff_pp"] = round(w1_m - w0_m, 2) if (np.isfinite(w1_m) and np.isfinite(w0_m)) else np.nan
            row[f"{pl}_t1_n_chg"] = int(pd_s["n_chg"])
            row[f"{pl}_t1_wr_pct"] = float(pd_s["chg_wr_pct"])
            row[f"{pl}_t1_diff_pp"] = float(pd_s["d_mean_pp"])
        rows.append(row)

    # Inverted-U crowding bin table across IS, VAL, VAULT
    bin_defs = [("0-10", -1, 10), ("11-50", 10, 50), ("51-150", 50, 150), ("151-300", 150, 300), (">300", 300, 99999)]
    b_rows = []
    for blbl, lo, hi in bin_defs:
        mb = (ffc > lo) & (ffc <= hi)
        rec_b: dict[str, Any] = {"bin": blbl}
        for pl, pm in periods.items():
            mm = pm & mb
            rec_b[f"{pl}_n"] = int(mm.sum())
            rec_b[f"{pl}_e0_pct"] = round(float(ret_a[mm].mean()), 2) if mm.any() else np.nan
            rec_b[f"{pl}_wd_pp"] = round(float(wd_a[mm & has2].mean()), 2) if (mm & has2).any() else np.nan
        b_rows.append(rec_b)

    return pd.DataFrame(rows), pd.DataFrame(b_rows)


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L46_CACHE / "w4b_frozen_specs.json").read_text())
    specs: dict[str, Any] = frozen["specs"]
    b = build_l45_bundle(VLT_HI, "full")
    w1 = build_wave1_features(b, VLT_HI)
    w2 = build_wave2_features(b, VLT_HI, include_w1=False)
    w2["w1"] = w1
    w3 = build_wave3_features(b, VLT_HI)
    w4b = build_wave4b_features(b, w2, w3, VLT_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_w4b_scheme(b, w2, w4b, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)

    sp_w12 = specs["W12_Base"]
    sc_w12, tr_w12, tk_w12, br_w12, hd_w12 = apply_w4b_scheme(b, w2, w4b, sp_w12)
    qd_w12 = build_l45_queue(b, sc_w12, tr_w12, tk_w12, sp_w12, rmaps, VLT_HI, hd_arr=hd_w12, br_arr=br_w12)

    results, full_trades, rows_m, pd_rows, unbox_pd_w12 = {}, {}, [], [], {}
    print("=== [L4.6 Wave 4B: Single Blind VAULT Unboxing (19 Frozen Specs)] ===")
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_w4b_scheme(b, w2, w4b, sp)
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

        pi_b = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
        pdt_b = eval_paired_diff_l43(px, ma5, ctx43, pi_b["ds_1"], pi_b["ent_1o"], pi_b["jj_1o"], pi_b["hd_1o"], pi_b["ent_1n"], pi_b["jj_1n"], pi_b["hd_1n"], max_sc, max_sc, sp_base["exit"], sp["exit"], include_vault=True)
        pi_w12 = build_paired_inputs_l45(b, sc_w12, qd_w12, sc, qd, 95.0, -2.0, 4.5)
        pdt_w12 = eval_paired_diff_l43(px, ma5, ctx43, pi_w12["ds_1"], pi_w12["ent_1o"], pi_w12["jj_1o"], pi_w12["hd_1o"], pi_w12["ent_1n"], pi_w12["jj_1n"], pi_w12["hd_1n"], max_sc, max_sc, sp_w12["exit"], sp["exit"], include_vault=True)
        unbox_pd_w12[eid] = pdt_w12
        for sl in ("is", "val_ex924", "iv", "vault"):
            pd_rows.append({"ref": "BASE_L45", "eid": eid, "slice": sl, **pdt_b[sl]})
            pd_rows.append({"ref": "W12_Base", "eid": eid, "slice": sl, **pdt_w12[sl]})

        tr = r30["trades"]
        full_trades[eid] = tr
        tr.to_csv(L46_CACHE / f"trades_{eid}.csv", index=False)
        results[eid] = {
            "label": sp["label"], "slot_30_full": mf, "full_incl924_mult": mi_in["mult"],
            "slot_30_is": mi, "slot_30_val": mv, "slot_30_vlt": mvl,
            "recent_3y": m_3y, "recent_1y": m_1y,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "paired_vs_base": pdt_b, "paired_vs_w12": pdt_w12, "branches_vlt": branch_breakdown(tr, VLT_LO, VLT_HI),
        }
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
            "rec1y_mult": m_1y["mult"], "rec1y_excess_pct": m_1y["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "t1_is_pp": pdt_b["is"]["d_mean_pp"], "t1_val_pp": pdt_b["val_ex924"]["d_mean_pp"],
            "t1_vlt_pp": pdt_b["vault"]["d_mean_pp"], "t1_vlt_chg": pdt_b["vault"]["n_chg"], "t1_vlt_wr": pdt_b["vault"]["chg_wr_pct"],
            "t1_w12_vlt_pp": pdt_w12["vault"]["d_mean_pp"], "t1_w12_vlt_chg": pdt_w12["vault"]["n_chg"], "t1_w12_vlt_wr": pdt_w12["vault"]["chg_wr_pct"],
        })
        pv = pdt_w12["vault"]
        print(
            f"  {eid:21s} | FULL={mf['mult']:6.2f}x(in924={mi_in['mult']:6.2f}x,ex3={mf['ex3_mult']:5.2f}x,120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+6.1f}%) | vsW12_VLT={pv['d_mean_pp']:+5.2f}pp({pv['n_chg']:2d},{pv['chg_wr_pct']:3.0f}%)"
        )

    assert abs(results["BASE_L45"]["slot_30_full"]["mult"] - 235.1993) < 0.05

    # Inspect 2025-08-25 & 2026-01-05/06 key queues for case verification
    case_logs = []
    df_full = b["df"]
    ds_f = df_full["date"].astype(str).to_numpy()
    for target_dt in ("2025-08-22", "2025-08-25", "2026-01-05", "2026-01-06"):
        ti_m = np.flatnonzero(px["dates"] == target_dt)
        if len(ti_m) == 0:
            continue
        ent_t = int(ti_m[0])
        sig_t = ent_t - 1
        sig_ds = str(px["dates"][sig_t])
        m_day = (ds_f == sig_ds) & (sc_w12 >= 95.0)
        for i in np.flatnonzero(m_day):
            case_logs.append({
                "entry_date": target_dt, "sig_date": sig_ds,
                "code": str(df_full["code6"].iloc[i]).zfill(6), "name": str(df_full["name"].iloc[i]),
                "br": str(br_w12[i]), "tier": int(tr_w12[i]), "sc_w12": round(float(sc_w12[i]), 2),
                "full_fc": int(w4b["full_fc"][i]), "full_hp": round(float(w4b["full_hp"][i]), 2),
                "pm1_cnt": int(w4b["pm1_cnt"][i]), "pm1_nh": int(w4b["pm1_nh"][i]),
                "act_sizable": round(float(w4b["act_sizable"][i]), 3),
                "r20": round(float(w4b["r20"][i] * 100), 1), "r5": round(float(w4b["r5"][i] * 100), 1),
                "avm20": round(float(w4b["avm20"][i]), 2), "ldr_r20": round(float(w4b["ldr_r20"][i] * 100), 1),
                "fmv_yi": round(float(w4b["fmv"][i]), 1),
            })
    pd.DataFrame(case_logs).to_csv(L46_CACHE / "vault_key_cases_queue.csv", index=False)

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
            sp_m, ex_m = perturb_w4b_spec(sp, rng)
            scm, tier_m, tk_m, brm_m, hdm_m = apply_w4b_scheme(b, w2, w4b, sp_m, scm_d, brm, rcm, trm)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm)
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
        print(f"  MC {eid:21s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x ({mc_summary[eid]['retention_pct']:4.1f}%) | VLT_med={v_med:4.2f}x | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    fa_df, bin_df = build_factor_and_bin_audits(b, w4b, sc_w12, br_w12, hd_w12, unbox_pd_w12)
    fa_df.to_csv(L46_W4B / "factor_audit.csv", index=False)
    bin_df.to_csv(L46_CACHE / "crowding_bins_3periods.csv", index=False)
    pd.DataFrame(rows_m).to_csv(L46_W4B / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L46_W4B / "paired_diff.csv", index=False)
    build_vlt_diff(full_trades, "BASE_L45").to_csv(L46_W4B / "vault_trades_diff.csv", index=False)

    out_unbox = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_50": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L46_CACHE / "w4b_unbox_results.json").write_text(json.dumps(out_unbox, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2 UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unbox_and_audit_w4a.py — Single blind VAULT unbox, factor_audit.csv, showdown_matrix.csv, MC50 & case checks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W4A = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W4A))

from l46_w4a_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, E0_EXIT, IS_HI, IS_LO,
    L46_W4A_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, branch_breakdown,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    eval_paired_diff_l43, eval_single_signal_l43, rss_mb, score_l41_scheme,
    slice_d15_metrics, verify_raw_trades,
)
from l46_w4a_features import build_wave4a_features  # noqa: E402
from l46_w4a_schemes import apply_w4a_scheme, perturb_w4a_spec, run_w4a_sim  # noqa: E402


def build_factor_audit_w4a(
    b: dict[str, Any], w4a: dict[str, Any], sc_base: np.ndarray, unbox_pd: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Audit Wave 4A factors across IS / VAL / VAULT."""
    px, df, w2 = b["px"], b["df"], w4a["w2"]
    T, ti = int(px["T"]), w4a["ti"]
    jj = df["j"].to_numpy(np.int32)
    ent_e = np.minimum(ti + 1, T - 1)
    p_in, p_pv = px["ao"][ent_e, jj], px["pac"][ent_e, jj]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_e = np.where((p_in > 0) & (p_pv > 0), (p_in / p_pv - 1.0) * 100.0, 99.0)
    buy_e = (ti + 1 < T - 1) & px["buyable_open"][ent_e, jj] & (p_in > 0) & (gap_e >= -2.0) & (gap_e <= 4.5)
    reg_d = w2["reg_dual"][ti]
    cl_cond = (~reg_d) & (w4a["r_th_rk20"] >= 0.85) & (w4a["r_th_r20"] >= 0.05) & (w4a["t2_sw2_t4"] >= 55.0) & w4a["inst_act"]
    sc_cl = np.where(cl_cond & (w2["sc_rot_noreg"] >= 95.0), w2["sc_rot_noreg"], -1e9)
    m_pool = ((sc_base >= 95.0) | (sc_cl >= 95.0)) & buy_e

    hd_e = np.where((sc_base < 95.0) & (sc_cl >= 95.0), np.int16(10), b["hd0"])[m_pool]
    rets, _, _ = eval_single_signal_l43(px, b["ma5"], b["ctx43"], b["max_sc"], ent_e[m_pool], jj[m_pool], hd_e, E0_EXIT)
    ds = df["date"].astype(str).to_numpy()[m_pool]
    br = b["br0"][m_pool]
    in_base = (sc_base >= 95.0)[m_pool]

    s_df = pd.DataFrame({"date": ds, "ret": rets * 100.0})
    s_df["wd"] = s_df["ret"] - s_df.groupby("date")["ret"].transform("mean")
    s_df["has2"] = s_df.groupby("date")["ret"].transform("count") >= 2
    ret_a, wd_a, has2 = s_df["ret"].to_numpy(), s_df["wd"].to_numpy(), s_df["has2"].to_numpy()

    def _sl(arr: np.ndarray) -> np.ndarray:
        return arr[m_pool]

    is_np = br != "POL"
    reg_s = _sl(reg_d)
    th50 = w2["th50"]
    ti_s = ti[m_pool]
    fake_bear = (w2["c300_dd120"][ti_s] > -0.14) & (th50["med_r20"][ti_s] < -0.01) & (th50["pct_ma20"][ti_s] < 0.42)
    items = [
        ("4A1_FineSubSW3_TopHalf_NP", is_np & (_sl(w4a["fine_sub_sw3"]) >= 0.50), in_base, "W4A1_FineSubSW3"),
        ("4A1_FineBuwen_TopHalf_NP", is_np & (_sl(w4a["fine_sub_buw"]) >= 0.50), in_base, "W4A1_FineBuwen"),
        ("4A1_SWDev_Bull", _sl(w4a["is_sw_dev"]) & reg_s, in_base, "W4A1_Spread_SWD_Pwr"),
        ("4A1_SWDev_Bear", _sl(w4a["is_sw_dev"]) & (~reg_s), in_base, "W4A1_Spread_SWD_Pwr"),
        ("4A1_ITServ_Bull", _sl(w4a["is_it_srv"]) & reg_s, in_base, "W4A1_Spread_SWD_Pwr"),
        ("4A1_BigPower_Avoid", _sl(w4a["is_big_pwr"]), in_base, "W4A1_Spread_SWD_Pwr"),
        ("4A1_CounterLeader_Buw15", (_sl(sc_cl) >= 95.0) & (~in_base), np.ones(len(ds), bool), "W4A1_CounterLeader"),
        ("4A2_ConsYouzi_fc20_zt", _sl(w4a["is_cons_nr"]) & ((_sl(w2["fc"]) < 20.0) | _sl(w4a["is_zt"])), in_base, "W4A2_ConsYZ_Pen10"),
        ("4A2_ConsAll_Narrow", _sl(w4a["is_cons_nr"]), in_base, "W4A2_ConsYZ_Pen10"),
        ("4A2_FakeBear_Prem_HiVol", fake_bear & is_np & _sl(w4a["is_hi_vol"]), in_base, "W4A2_FakeBear_Prem"),
        ("4A2_CovZero_Sm100_NP", _sl(w4a["cov_zero_sm100"]) & is_np, in_base, "W4A2_CovFilter_NP6"),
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


def inspect_vault_cases(b: dict[str, Any], w4a: dict[str, Any], specs: dict[str, Any], rmaps: dict[str, Any]) -> dict[str, Any]:
    """Post-unbox diagnostic inspection of specific VAULT dates (2025-08-22, 2025-09-05, 2026-07, 2026-09, 2026-10)."""
    px = b["px"]
    dates = px["dates"]
    out: dict[str, Any] = {}
    for eid in ("BASE_L45", "W1C3_Plus_W2AC", "W4A_Core", "W4A_Core_Wide12", "W4A_Core_Plus_CL", "W4A_Def_ConsWeak_BOC"):
        sp = specs[eid]
        sc, tier, tk, br, hd = apply_w4a_scheme(b, w4a, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        cases = {}
        for sig_d in ("2025-08-21", "2025-08-22", "2025-09-04", "2025-09-05", "2026-07-08", "2026-07-15", "2026-09-03", "2026-09-18"):
            t_s = int(np.searchsorted(dates, sig_d, side="left"))
            t_ent = t_s + 1
            if t_ent in qd:
                top5 = [
                    {"name": c["name"], "code": str(px["codes"][int(c["m"])]), "sw2": c["sw2"], "br": c["branch"], "tier": int(c["tier"]), "score": round(float(c["score"]), 2), "gap": round(float(c["gap_pct"]), 2)}
                    for c in qd[t_ent][:5] if c["score"] >= 95.0
                ]
                if top5:
                    cases[sig_d] = top5
        out[eid] = cases
    return out


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L46_W4A_CACHE / "w4a_frozen_specs.json").read_text())
    specs: dict[str, Any] = frozen["specs"]
    b = build_l45_bundle(VLT_HI, "full")
    w4a = build_wave4a_features(b, VLT_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_w4a_scheme(b, w4a, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)

    results, full_trades, rows_m, pd_rows, unbox_pd = {}, {}, [], [], {}
    print(f"=== [L4.6 Wave 4A: Single Blind VAULT Unboxing ({len(specs)} Frozen Specs)] ===")
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_w4a_scheme(b, w4a, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        r30 = run_w4a_sim(b, w4a, qd, sp, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)
        r30_in = run_w4a_sim(b, w4a, qd, sp, IS_LO, VLT_HI, 30.0, 95.0, False, -2.0, 4.5)
        r80 = run_w4a_sim(b, w4a, qd, sp, IS_LO, VLT_HI, 80.0, 95.0, True, -2.0, 4.5)
        r120 = run_w4a_sim(b, w4a, qd, sp, IS_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5)
        assert r30["n_code6_ties"] == 0, f"{eid} code6 tie"
        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        assert raw_aud["same_day_swaps"] == 0 and raw_aud["vol_violations"] == 0, f"{eid} raw_aud={raw_aud}"

        mf, mi_in = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        mi, mv, mvl = slice_d15_metrics(r30, IS_LO, IS_HI, False), slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m_3y = slice_d15_metrics(run_w4a_sim(b, w4a, qd, sp, "2024-01-01", VLT_HI, 30.0, 95.0, True, -2.0, 4.5), "2024-01-01", VLT_HI, True)
        m_1y = slice_d15_metrics(run_w4a_sim(b, w4a, qd, sp, "2025-12-03", VLT_HI, 30.0, 95.0, True, -2.0, 4.5), "2025-12-03", VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)
        anc_m = [slice_d15_metrics(run_w4a_sim(b, w4a, qd, sp, sd, VLT_HI, 30.0, 95.0, True, -2.0, 4.5), sd, VLT_HI, True)["mult"] for sd in ANCHORS_12]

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
        tr.to_csv(L46_W4A_CACHE / f"trades_{eid}.csv", index=False)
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
            f"  {eid:22s} | FULL={mf['mult']:6.2f}x(in924={mi_in['mult']:6.2f}x,ex3={mf['ex3_mult']:5.2f}x,120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+6.1f}%) | T1_VLT={pv['d_mean_pp']:+5.2f}pp({pv['n_chg']:2d},{pv['chg_wr_pct']:3.0f}%)"
        )

    assert abs(results["BASE_L45"]["slot_30_full"]["mult"] - 235.1993) < 0.05

    # MC50 (reusable via --reuse-mc if showdown_matrix.csv already populated)
    mc_summary: dict[str, Any] = {}
    sm_path = L46_W4A / "showdown_matrix.csv"
    if "--reuse-mc" in sys.argv and sm_path.exists():
        prev_sm = pd.read_csv(sm_path).set_index("eid")
        for row in rows_m:
            eid = row["eid"]
            r_p = prev_sm.loc[eid]
            mc_summary[eid] = {
                "full_med": float(r_p["mc50_full_med"]), "retention_pct": float(r_p["mc50_ret_pct"]),
                "vlt_med": float(r_p["mc50_vlt_med"]), "worst_mdd_pct": float(r_p["mc50_worst_mdd"]),
            }
            row["mc50_full_med"] = mc_summary[eid]["full_med"]
            row["mc50_vlt_med"] = mc_summary[eid]["vlt_med"]
            row["mc50_ret_pct"] = mc_summary[eid]["retention_pct"]
            row["mc50_worst_mdd"] = mc_summary[eid]["worst_mdd_pct"]
        print("\n=== [MC50 Reused from existing showdown_matrix.csv] ===")
    else:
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
                sp_m, ex_m = perturb_w4a_spec(sp, rng)
                scm, tier_m, tk_m, brm_w, hdm_w = apply_w4a_scheme(b, w4a, sp_m, scm_d, brm, rcm, trm)
                qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_w, br_arr=brm_w, rc_arr=rcm)
                rm = run_w4a_sim(b, w4a, qm, sp_m, IS_LO, VLT_HI, 30.0, thm, True, -2.0, 4.5 * g_sc)
                mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
                mc_store[eid]["full"].append(mf_m["mult"]); mc_store[eid]["vlt"].append(mv_m["mult"]); mc_store[eid]["mdd"].append(mf_m["mdd_pct"])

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
            print(f"  MC {eid:22s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x ({mc_summary[eid]['retention_pct']:4.1f}%) | VLT_med={v_med:4.2f}x | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    fa_df = build_factor_audit_w4a(b, w4a, sc_base, unbox_pd)
    fa_df.to_csv(L46_W4A / "factor_audit.csv", index=False)
    pd.DataFrame(rows_m).to_csv(L46_W4A / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L46_W4A / "paired_diff.csv", index=False)
    vlt_diff_df = build_vlt_diff(full_trades, "BASE_L45")
    vlt_diff_df.to_csv(L46_W4A / "vault_trades_diff.csv", index=False)
    cases = inspect_vault_cases(b, w4a, specs, rmaps)
    (L46_W4A_CACHE / "w4a_case_studies.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))

    out_unbox = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_50": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L46_W4A_CACHE / "w4a_unbox_results.json").write_text(json.dumps(out_unbox, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2 UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

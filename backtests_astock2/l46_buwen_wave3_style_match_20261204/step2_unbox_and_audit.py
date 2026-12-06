#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unbox_and_audit.py — Single blind VAULT unbox, showdown_matrix.csv, MC50 & 2026 monthly autopsy."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W3 = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W3))

from l46_w3_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, E0_EXIT, IS_HI, IS_LO,
    L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, branch_breakdown,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    build_wave1_features, eval_paired_diff_l43, rss_mb, run_l43_sim,
    score_l41_scheme, slice_d15_metrics, verify_raw_trades,
)
from l46_w3_features import build_wave3_features  # noqa: E402
from l46_w3_schemes import apply_w3_scheme, perturb_w3_spec  # noqa: E402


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


def _style_tag(inst: float, yz: float, dead: float, wash: float) -> str:
    if dead >= 0.5 and inst >= 0.45:
        return "低换手大票"
    if inst >= 0.55 and yz < 0.40:
        return "纯机构票"
    if yz >= 0.45 and inst < 0.45:
        return "游资弹性票"
    if inst >= 0.45 and (yz >= 0.40 or wash >= 0.50):
        return "机构活跃/超跌"
    return "混合偏小票"


def build_monthly_2026_autopsy(
    b: dict[str, Any], w3: dict[str, Any], sim_map: dict[str, dict[str, Any]],
    sm_primary_eid: str, sm_alt_eid: str,
) -> pd.DataFrame:
    px, df = b["px"], b["df"]
    dr = w3["daily_regime"]
    dts = np.array([str(d) for d in dr["dates"]])
    c300 = px["c300_c"].astype(float)

    # Lookup map for (sig_t, code) -> style metrics
    st_map: dict[tuple[int, str], tuple[float, float, float, float, float, float]] = {}
    ti_all = df["sig_ti"].to_numpy(np.int32)
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    for i in np.flatnonzero(b["sc0"] >= 85.0):
        st_map[(int(ti_all[i]), str(c6_all[i]))] = (
            float(w3["inst"][i]), float(w3["youzi"][i]), float(w3["wash"][i]),
            float(w3["dead_turn"][i]), float(w3["fmv"][i]), float(w3["rt20"][i]),
        )

    def _fmt_trades(tr_df: pd.DataFrame, ym: str) -> str:
        if tr_df.empty:
            return "空仓"
        # Show trades entered in ym OR held across ym
        m = (tr_df["entry_date"].str[:7] == ym) | ((tr_df["entry_date"].str[:7] < ym) & (tr_df["exit_date"].str[:7] >= ym))
        sub = tr_df[m]
        if sub.empty:
            return "空仓"
        parts = []
        for r in sub.itertuples(index=False):
            st = st_map.get((int(r.sig_t), str(r.code).zfill(6)))
            if st:
                tag = _style_tag(st[0], st[1], st[3], st[2])
                extra = f"{tag},inst={st[0]:.2f},yz={st[1]:.2f},rt={st[5]:.1f}"
            else:
                extra = str(r.strat)
            mark = "" if str(r.entry_date)[:7] == ym else "(跨月持仓)"
            parts.append(f"{r.entry_date[5:]} {r.code}{r.name}[{r.strat}|{extra}]->{r.ret_pct:+.2f}%{mark}")
        return " ; ".join(parts)

    months = sorted({d[:7] for d in dts if d >= "2026-01-01"})
    rows = []
    for ym in months:
        idx = np.flatnonzero(np.char.startswith(dts, ym))
        if len(idx) == 0:
            continue
        i_prev = max(0, int(idx[0]) - 1)
        c3_ret = (c300[idx[-1]] / c300[i_prev] - 1.0) * 100.0 if c300[i_prev] > 0 else 0.0

        w1m = float(np.mean(dr["w_s1"][idx]))
        w2m = float(np.mean(dr["w_s2"][idx]))
        w3m = float(np.mean(dr["w_s3"][idx]))
        d1r = float(np.mean(dr["d1_r20"][idx]))
        d1m = float(np.mean(dr["d1_ma20"][idx]))
        d2p = float(np.mean(dr["d2_prem5"][idx]))
        d2z = float(np.mean(dr["d2_zt5"][idx]))
        d3s = float(np.mean(dr["d3_soxx"][idx]))
        if w2m >= max(w1m, w3m) and w2m >= 0.35:
            dom = "State2_真熊退潮"
        elif w1m >= max(w2m, w3m) and w1m >= 0.35:
            dom = "State1_机构进攻"
        elif w3m >= 0.25:
            dom = "State3_游资活跃"
        else:
            dom = "震荡过渡"

        def _mret(eid: str) -> float:
            r = sim_map[eid]
            # sim dates start IS_LO == px["dates"][0]
            dr_vec = r["daily_ret"][idx]
            return float((np.prod(1.0 + dr_vec) - 1.0) * 100.0)

        rb = _mret("BASE_L45")
        rw1 = _mret("W1_C3")
        rsm1 = _mret(sm_primary_eid)
        rsm2 = _mret(sm_alt_eid)
        diff1 = round(rsm1 - rb, 2)
        diff2 = round(rsm2 - rb, 2)

        if diff1 >= 1.0:
            verdict = "明显修好"
        elif diff1 <= -1.0:
            verdict = "变差"
        elif rsm1 < 0 and rsm1 < c3_ret:
            verdict = "仍未处理好(亏损跑输)"
        elif rsm1 < 0:
            verdict = "偏弱未改观"
        else:
            verdict = "稳定正向"

        rows.append({
            "month": ym, "n_days": int(len(idx)), "csi300_ret_pct": round(c3_ret, 2),
            "dominant_regime": dom,
            "avg_w_s1": round(w1m, 2), "avg_w_s2": round(w2m, 2), "avg_w_s3": round(w3m, 2),
            "d1_r20_pct": round(d1r * 100, 1), "d1_ma20_pct": round(d1m * 100, 1),
            "d2_zt5": round(d2z, 1), "d2_prem5_pct": round(d2p * 100, 2), "d3_soxx_pct": round(d3s * 100, 1),
            "base_ret_pct": round(rb, 2), "w1_c3_ret_pct": round(rw1, 2),
            f"{sm_primary_eid}_ret_pct": round(rsm1, 2), f"{sm_alt_eid}_ret_pct": round(rsm2, 2),
            "diff_primary_vs_base_pp": diff1, "diff_alt_vs_base_pp": diff2,
            "base_excess_c300_pp": round(rb - c3_ret, 2), "primary_excess_c300_pp": round(rsm1 - c3_ret, 2),
            "verdict": verdict,
            "base_trades": _fmt_trades(sim_map["BASE_L45"]["trades"], ym),
            f"{sm_primary_eid}_trades": _fmt_trades(sim_map[sm_primary_eid]["trades"], ym),
            f"{sm_alt_eid}_trades": _fmt_trades(sim_map[sm_alt_eid]["trades"], ym),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L46_CACHE / "w3_frozen_specs.json").read_text())
    specs: dict[str, Any] = frozen["specs"]
    b = build_l45_bundle(VLT_HI, "full")
    w1 = build_wave1_features(b, VLT_HI)
    w3 = build_wave3_features(b, VLT_HI)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base = apply_w3_scheme(b, w1, w3, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI)

    results, full_trades, sim_map, rows_m, pd_rows = {}, {}, {}, [], []
    print("=== [L4.6 Wave 3: Single Blind VAULT Unboxing (14 Frozen Specs)] ===")
    for eid, sp in specs.items():
        sc, tier, tk = apply_w3_scheme(b, w1, w3, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI)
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
        for sl in ("is", "val_ex924", "iv", "vault"):
            pd_rows.append({"eid": eid, "slice": sl, **pdt[sl]})

        tr = r30["trades"]
        sim_map[eid] = r30
        full_trades[eid] = tr
        tr.to_csv(L46_CACHE / f"trades_{eid}.csv", index=False)
        results[eid] = {
            "label": sp["label"], "slot_30_full": mf, "full_incl924_mult": mi_in["mult"],
            "slot_30_is": mi, "slot_30_val": mv, "slot_30_vlt": mvl,
            "recent_3y": m_3y, "recent_1y": m_1y,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "paired_vs_base": pdt, "branches_vlt": branch_breakdown(tr, VLT_LO, VLT_HI),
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
            "t1_is_pp": pdt["is"]["d_mean_pp"], "t1_val_pp": pdt["val_ex924"]["d_mean_pp"],
            "t1_vlt_pp": pdt["vault"]["d_mean_pp"], "t1_vlt_ex1_pp": pdt["vault"]["d_ex1_pp"],
            "t1_vlt_chg": pdt["vault"]["n_chg"], "t1_vlt_wr": pdt["vault"]["chg_wr_pct"],
        })
        pv = pdt["vault"]
        print(
            f"  {eid:17s} | FULL={mf['mult']:6.2f}x(in924={mi_in['mult']:6.2f}x,ex3={mf['ex3_mult']:5.2f}x,120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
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
            sp_m, ex_m = perturb_w3_spec(sp, rng)
            scm, tier_m, tk_m = apply_w3_scheme(b, w1, w3, sp_m, scm_d, brm, rcm, trm)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm, br_arr=brm, rc_arr=rcm)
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
        print(f"  MC {eid:17s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x ({mc_summary[eid]['retention_pct']:4.1f}%) | VLT_med={v_med:4.2f}x | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    # Save showdown_matrix, paired_diff, vault_trades_diff, monthly_2026_autopsy
    pd.DataFrame(rows_m).to_csv(L46_W3 / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L46_W3 / "paired_diff.csv", index=False)
    build_vlt_diff(full_trades, "BASE_L45").to_csv(L46_W3 / "vault_trades_diff.csv", index=False)

    # Monthly 2026 autopsy comparing BASE_L45 vs IS+VAL primary winner SM_Knife_C3 & zero-cash SM_Core_C3
    m26_df = build_monthly_2026_autopsy(b, w3, sim_map, "SM_Knife_C3", "SM_Core_C3")
    m26_df.to_csv(L46_W3 / "monthly_2026_autopsy.csv", index=False)
    print("\n=== [2026 Monthly Autopsy Preview (BASE_L45 vs SM_Knife_C3 & SM_Core_C3)] ===")
    for r in m26_df.itertuples(index=False):
        print(f"  {r.month} ({r.dominant_regime:14s}) | C300={r.csi300_ret_pct:+5.1f}% | BASE={r.base_ret_pct:+6.2f}% | Knife={r.SM_Knife_C3_ret_pct:+6.2f}% ({r.diff_primary_vs_base_pp:+5.2f}pp) | Core={r.SM_Core_C3_ret_pct:+6.2f}% | {r.verdict}")

    out_unbox = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_50": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L46_CACHE / "w3_unbox_results.json").write_text(json.dumps(out_unbox, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2 UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

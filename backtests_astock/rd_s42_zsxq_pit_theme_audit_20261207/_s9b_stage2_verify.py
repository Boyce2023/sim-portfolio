#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s9b_stage2_verify.py — Mandatory 4-check rigorous audit on 2to3 Dual-Positive candidates."""
from __future__ import annotations

import json
from typing import Any
import numpy as np
import pandas as pd

from _s7b_common import CUTOFF, EPOCHS, KPL_OLD, load_kpl_days, sim_single_slot_s42
from _three_way_theme_lib import EV_PQ
import _s8a_fast_eval as s8
import _s9b_dual_lib as s9
import step8a_2to3_final_audit as s8a


def eval_2to3_weighted_custom(
    ctx: dict[str, Any], old_h: dict, old_t: dict, new_h: dict, new_t: dict,
    w_kpl: float, thr: float, drop_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate 2to3 F1 weighted variant (w_kpl*sc_kpl + (1-w_kpl)*sc_zsxq, kpl_psz < 15)."""
    pref, hist_lu = ctx["pref"], ctx["hist_lu"]
    pre_h = (pref["buy_date"] < CUTOFF).to_numpy(bool)
    sko_h = ctx["hist_base_o"] + ctx["hist_ml_d"]
    szn_h = sko_h - old_h["ppts"] + new_h["ppts"]
    sc_h = sko_h if w_kpl >= 1.0 - 1e-9 else np.where(pre_h, sko_h, w_kpl * sko_h + (1.0 - w_kpl) * szn_h)
    psz_h = old_h["psz"]
    pass_h = ctx["hist_bmask"] & (psz_h < 15) & (sc_h >= thr)
    if drop_keys:
        pass_h &= np.array([(bd, c6) not in drop_keys for bd, c6 in zip(pref["buy_date"], pref["code"])], dtype=bool)
    s8._ensure_hist_sims(ctx, pass_h, sc_h)
    h_rows = []
    sim_c = ctx["hist_sim_cache"]
    for idx in np.flatnonzero(pass_h):
        r = pref.iloc[idx]
        k = (str(r["buy_date"]), str(r["code"]).zfill(6))
        if k in hist_lu:
            hr = hist_lu[k]
            h_rows.append({
                "dt": k[0], "exit_dt": hr.exit_dt, "buy_hhmm": int(hr.buy_hhmm), "exit_hhmm": int(hr.exit_hhmm),
                "c6": k[1], "name": hr.name, "plate": old_h["plate"][idx], "score": float(sc_h[idx]),
                "_sc_use": float(sc_h[idx]), "thr_eff": float(thr), "net_ret_030": float(hr.net_ret_030),
                "net_ret_080": float(hr.net_ret_080), "mtm_pairs_030": hr.mtm_pairs_030,
                "sort_key_extra": (-float(r["open_pct"]), -float(psz_h[idx])), "open_pct": float(r["open_pct"]),
                "exit_at_open": bool(hr.exit_at_open), "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
        else:
            sm = sim_c[k]
            h_rows.append({
                "dt": k[0], "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                "c6": k[1], "name": str(r["name"]), "plate": old_h["plate"][idx], "score": float(sc_h[idx]),
                "_sc_use": float(sc_h[idx]), "thr_eff": float(thr), "net_ret_030": sm["net_ret_030"],
                "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
                "sort_key_extra": (-float(r["open_pct"]), -float(psz_h[idx])), "open_pct": float(r["open_pct"]),
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
    tf_cands, tf30, tf80, tf_c = ctx["tf_cands"], ctx["tf30_23"], ctx["tf80_23"], ctx["tf_sim_cache"]
    sko_t = np.array([x["raw_sc"] for x in tf_cands], float)
    szn_t = sko_t - old_t["ppts"] + new_t["ppts"]
    sc_t = sko_t if w_kpl >= 1.0 - 1e-9 else (w_kpl * sko_t + (1.0 - w_kpl) * szn_t)
    rpass_t = np.array([x["raw_passed"] for x in tf_cands], bool)
    pass_idx = [i for i, x in enumerate(tf_cands) if rpass_t[i] and sc_t[i] >= thr and (not drop_keys or (x["dt"], x["c6"]) not in drop_keys)]
    s8._ensure_tf_sims(ctx, pass_idx, list(sc_t))
    t_rows = []
    for i in pass_idx:
        r = tf_cands[i]
        k = (r["dt"], r["c6"])
        if k in tf30:
            t3 = tf30[k]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30, r80 = float(t3["net_ret"]), tf80.get(k, (1.0 + float(t3["net_ret"])) / 0.997 * 0.992 - 1.0)
            ed, bh, eh = str(t3["exit_date"])[:10], int(t3["buy_hhmm"]), int(t3["exit_hhmm"])
        else:
            sm = tf_c[k]
            p30, r30, r80, ed, bh, eh = sm["mtm_pairs_030"], sm["net_ret_030"], sm["net_ret_080"], sm["exit_dt"], sm["buy_hhmm"], sm["exit_hhmm"]
        t_rows.append({
            "dt": r["dt"], "exit_dt": ed, "buy_hhmm": bh, "exit_hhmm": eh, "c6": r["c6"], "name": r["name"],
            "plate": r["raw_plate"], "score": float(sc_t[i]), "_sc_use": float(sc_t[i]), "thr_eff": float(thr),
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
            "sort_key_extra": (-r["op"], -float(r["raw_psz"])), "open_pct": r["op"],
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    pool = pd.DataFrame(h_rows + t_rows)
    s42 = ctx["s42"]
    return {"pool": pool, "ev": sim_single_slot_s42(pool, "2to3", s42["cal"], s42["c300"], s42["c1k"])}


def _flt(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    return df[(df["dt"] >= lo) & (df["dt"] <= hi)] if not df.empty else df


def _drop_keys_df(df: pd.DataFrame, ks: set[tuple[str, str]]) -> pd.DataFrame:
    if df.empty or not ks:
        return df
    return df[[((str(r.dt), str(r.c6).zfill(6)) not in ks) for r in df.itertuples(index=False)]]


def verify_outliers_2to3(
    ctx: dict, old_h: dict, old_t: dict, new_h: dict, new_t: dict,
    res_o: dict, res_v: dict, w_kpl: float,
) -> dict[str, Any]:
    po, pv = res_o["ev"]["_picked"], res_v["ev"]["_picked"]
    po_2y = po[po["dt"] >= CUTOFF].sort_values("net_ret_080", ascending=False)
    pv_2y = pv[pv["dt"] >= CUTOFF].sort_values("net_ret_080", ascending=False)
    o_g2 = {(str(r.dt), str(r.c6).zfill(6)) for r in po_2y.iloc[:2].itertuples(index=False)}
    v_g2 = {(str(r.dt), str(r.c6).zfill(6)) for r in pv_2y.iloc[:2].itertuples(index=False)}
    po_pre2 = eval_2to3_weighted_custom(ctx, old_h, old_t, new_h, new_t, 1.0, 90.0, drop_keys=o_g2)["ev"]["_picked"]
    pv_pre2 = eval_2to3_weighted_custom(ctx, old_h, old_t, new_h, new_t, w_kpl, 90.0, drop_keys=v_g2)["ev"]["_picked"]

    scopes = [("y2025", "2025-02-14", "2025-12-31"), ("y2026", "2026-01-01", "2026-12-03"), ("last_2y", "2025-02-14", "2026-12-03")]
    scenarios = [
        ("baseline_full", lambda d, l, h: _flt(d, l, h), lambda d, l, h: _flt(d, l, h)),
        ("drop_cand_top2_postslot_vs_full_m0", lambda d, l, h: _flt(d, l, h), lambda d, l, h: _drop_keys_df(_flt(d, l, h), v_g2)),
        ("drop_cand_top2_preslot_vs_full_m0", lambda d, l, h: _flt(d, l, h), lambda d, l, h: _flt(pv_pre2, l, h)),
        ("sym_epoch_local_ex_top2_postslot", lambda d, l, h: s8a._drop_top_k(_flt(d, l, h), 2), lambda d, l, h: s8a._drop_top_k(_flt(d, l, h), 2)),
        ("sym_global2y_ex_top2_postslot", lambda d, l, h: _drop_keys_df(_flt(d, l, h), o_g2), lambda d, l, h: _drop_keys_df(_flt(d, l, h), v_g2)),
        ("sym_global2y_ex_top2_preslot_resim", lambda d, l, h: _flt(po_pre2, l, h), lambda d, l, h: _flt(pv_pre2, l, h)),
    ]
    out: dict[str, Any] = {"m0_top2_2y": sorted(o_g2), "cand_top2_2y": sorted(v_g2), "scenarios": {}}
    for nm, fo, fv in scenarios:
        rec = {}
        for snm, lo, hi in scopes:
            so = s8a._vec_stats_80_30(fo(po, lo, hi))
            sv = s8a._vec_stats_80_30(fv(pv, lo, hi))
            rec[snm] = {"m0": so, "cand": sv, "beats_80bps": bool(sv["nav_80bps"] > so["nav_80bps"])}
        rec["beats_both_25_26"] = bool(rec["y2025"]["beats_80bps"] and rec["y2026"]["beats_80bps"])
        out["scenarios"][nm] = rec
    return out


def verify_cliff_2to3(ctx: dict, old_h: dict, old_t: dict, new_h: dict, new_t: dict, w_kpl: float) -> dict[str, Any]:
    thrs = [86, 88, 90, 92, 94, 96]
    rows, by_t = [], {}
    for t in thrs:
        ro = eval_2to3_weighted_custom(ctx, old_h, old_t, new_h, new_t, 1.0, float(t))["ev"]
        rv = eval_2to3_weighted_custom(ctx, old_h, old_t, new_h, new_t, w_kpl, float(t))["ev"]
        by_t[t] = {"m0": {ep: ro[ep] for ep, _, _ in EPOCHS}, "cand": {ep: rv[ep] for ep, _, _ in EPOCHS}}
        for ep in ("full_5y", "last_2y", "y2025_2y", "y2026"):
            rows.append({
                "thr": t, "epoch": ep,
                "m0_n": ro[ep]["n"], "m0_avg80": ro[ep]["avg_80bps_pct"], "m0_nav80": ro[ep]["nav_80bps"],
                "cand_n": rv[ep]["n"], "cand_avg80": rv[ep]["avg_80bps_pct"], "cand_nav80": rv[ep]["nav_80bps"],
                "beats_80bps": bool(rv[ep]["nav_80bps"] > ro[ep]["nav_80bps"]),
            })
    cliffs, beats_all = {}, {}
    for ep in ("full_5y", "last_2y", "y2025_2y", "y2026"):
        o80 = [by_t[t]["m0"][ep]["avg_80bps_pct"] for t in thrs]
        v80 = [by_t[t]["cand"][ep]["avg_80bps_pct"] for t in thrs]
        cliffs[ep] = {
            "m0_max_cliff_80bps_pp": round(max(abs(o80[i + 1] - o80[i]) for i in range(len(thrs) - 1)), 3),
            "cand_max_cliff_80bps_pp": round(max(abs(v80[i + 1] - v80[i]) for i in range(len(thrs) - 1)), 3),
        }
        beats_all[ep] = all(by_t[t]["cand"][ep]["nav_80bps"] > by_t[t]["m0"][ep]["nav_80bps"] for t in thrs)
    return {"grid": rows, "cliffs": cliffs, "beats_entire_band_80bps": beats_all}


def verify_perturbation_50_2to3(
    ctx: dict, snap: dict, post_cache: dict, old_h: dict, old_t: dict,
    w_kpl: float, jitter_weight: bool = False, n_iter: int = 50,
) -> dict[str, Any]:
    m0_by_thr = {t: eval_2to3_weighted_custom(ctx, old_h, old_t, old_h, old_t, 1.0, float(t))["ev"] for t in (88, 89, 90, 91, 92)}
    rng = np.random.default_rng(20261207 if not jitter_weight else 20261208)
    runs = []
    for run_i in range(n_iter):
        w1_min = round(float(rng.uniform(0.35, 0.55)), 4)
        tot_min = int(rng.choice([2, 3, 4]))
        b_days = int(rng.integers(10, 31))
        thr = int(rng.choice([88, 89, 90, 91, 92]))
        wk_use = round(float(np.clip(rng.uniform(w_kpl - 0.15, w_kpl + 0.15), 0.25, 0.85)), 3) if jitter_weight else w_kpl
        kpl_p = s8.gen_upgraded_kpl_days(post_cache, w1_min=w1_min, tot_cnt_min=tot_min, burst_days=b_days, include_pre=False)
        tr_p = s8.resume_tracker_post(snap, kpl_p, "2026-12-03")
        nh, nt = s8._compute_plate_terms_hist(ctx["pref"], tr_p), s8._compute_plate_terms_tf(ctx["tf_cands"], tr_p)
        ev_p = eval_2to3_weighted_custom(ctx, old_h, old_t, nh, nt, wk_use, float(thr))["ev"]
        eo_pair, eo_90 = m0_by_thr[thr], m0_by_thr[90]
        runs.append({
            "run": run_i + 1, "w1_min": w1_min, "tot_cnt_min": tot_min, "burst_days": b_days, "thr": thr, "w_kpl": wk_use,
            "c25_80": ev_p["y2025_2y"]["nav_80bps"], "c26_80": ev_p["y2026"]["nav_80bps"], "c2y_80": ev_p["last_2y"]["nav_80bps"],
            "beat_pair_25": bool(ev_p["y2025_2y"]["nav_80bps"] > eo_pair["y2025_2y"]["nav_80bps"]),
            "beat_pair_26": bool(ev_p["y2026"]["nav_80bps"] > eo_pair["y2026"]["nav_80bps"]),
            "beat_pair_both": bool((ev_p["y2025_2y"]["nav_80bps"] > eo_pair["y2025_2y"]["nav_80bps"]) and (ev_p["y2026"]["nav_80bps"] > eo_pair["y2026"]["nav_80bps"])),
            "beat_m090_25": bool(ev_p["y2025_2y"]["nav_80bps"] > eo_90["y2025_2y"]["nav_80bps"]),
            "beat_m090_26": bool(ev_p["y2026"]["nav_80bps"] > eo_90["y2026"]["nav_80bps"]),
            "beat_m090_both": bool((ev_p["y2025_2y"]["nav_80bps"] > eo_90["y2025_2y"]["nav_80bps"]) and (ev_p["y2026"]["nav_80bps"] > eo_90["y2026"]["nav_80bps"])),
        })

    def _rt(col: str) -> float:
        return round(sum(1 for r in runs if r[col]) / len(runs) * 100.0, 1)

    return {
        "n_runs": len(runs), "jitter_weight": jitter_weight,
        "paired_vs_same_thr": {"dev25_pct": _rt("beat_pair_25"), "oos26_pct": _rt("beat_pair_26"), "both_pct": _rt("beat_pair_both")},
        "vs_fixed_m0_90": {"dev25_pct": _rt("beat_m090_25"), "oos26_pct": _rt("beat_m090_26"), "both_pct": _rt("beat_m090_both")},
        "med_25_80": round(float(np.median([r["c25_80"] for r in runs])), 4),
        "med_26_80": round(float(np.median([r["c26_80"] for r in runs])), 4),
        "med_2y_80": round(float(np.median([r["c2y_80"] for r in runs])), 4),
    }


def run_stage2_for_2to3(candidates: list[tuple[str, float]]) -> dict[str, Any]:
    ctx = s8.build_2to3_context()
    kpl_lines = [ln for ln in open(KPL_OLD, encoding="utf-8") if ln.strip() and str(json.loads(ln).get("date", ""))[:10] <= "2026-12-03"]
    kpl_old_all = load_kpl_days(KPL_OLD, "2026-12-03")
    zsxq = s8.build_zsxq_lookup_df(pd.read_parquet(EV_PQ))
    post_cache = s8.prepare_post_kpl_cache(kpl_lines, zsxq, (10, 30))
    kpl_new_all = {**post_cache["pre_days"], **s8.gen_upgraded_kpl_days(post_cache, 0.45, 3, 20, include_pre=False)}
    snap = s8.prepare_tracker_pre_snap(kpl_old_all, ctx["df_d18"], set(kpl_old_all.keys()) | set(kpl_new_all.keys()))
    tr_old = s8.resume_tracker_post(snap, kpl_old_all, "2026-12-03")
    tr_new = s8.resume_tracker_post(snap, kpl_new_all, "2026-12-03")
    old_h, old_t = s8._compute_plate_terms_hist(ctx["pref"], tr_old), s8._compute_plate_terms_tf(ctx["tf_cands"], tr_old)
    new_h, new_t = s8._compute_plate_terms_hist(ctx["pref"], tr_new), s8._compute_plate_terms_tf(ctx["tf_cands"], tr_new)
    s8.finalize_ctx_bases(ctx, old_h)
    res_m0 = eval_2to3_weighted_custom(ctx, old_h, old_t, new_h, new_t, 1.0, 90.0)

    out = {}
    for nm, wk in candidates:
        print(f"[Stage 2] Auditing {nm} (w_kpl={wk})...", flush=True)
        res_v = eval_2to3_weighted_custom(ctx, old_h, old_t, new_h, new_t, wk, 90.0)
        c1 = verify_outliers_2to3(ctx, old_h, old_t, new_h, new_t, res_m0, res_v, wk)
        c2 = verify_cliff_2to3(ctx, old_h, old_t, new_h, new_t, wk)
        c3_fixed = verify_perturbation_50_2to3(ctx, snap, post_cache, old_h, old_t, wk, jitter_weight=False, n_iter=50)
        c3_jitt = verify_perturbation_50_2to3(ctx, snap, post_cache, old_h, old_t, wk, jitter_weight=True, n_iter=50)
        c4_s42 = s8a.run_check6_s42_impact(res_m0, res_v)
        out[nm] = {"w_kpl": wk, "outliers": c1, "cliff": c2, "pert_50_fixed_w": c3_fixed, "pert_50_jitter_w": c3_jitt, "s42_impact": c4_s42}
    return out

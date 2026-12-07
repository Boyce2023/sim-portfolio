#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step8a_2to3_final_audit.py — Ruthless Final GO/NO-GO Stress Audit (6 Checks) for 10cm 2to3 Taxonomy Replacement."""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

DIR = Path(__file__).resolve().parent
S41_DIR = DIR.parent / "rd_s41_11strat_collision_matrix_20261204"
S42_LAD_DIR = DIR.parent / "rd_s42_mainline_table2_ladder_audit_20261204"
YF_DIR = DIR.parent / "rd_s4_20cm_yield0925_fusion_20261204"
for _p in (DIR, S41_DIR, S42_LAD_DIR, YF_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _s7b_common import CUTOFF, EPOCHS, KPL_NEW, KPL_OLD, OUT_DIR, SIM, load_daily_ashare, load_kpl_days  # noqa: E402
from _three_way_theme_lib import EV_PQ  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _s42_merger_lib as sml  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3b_part2_sim as s3b  # noqa: E402

TOP2_NEW_KEYS = {("2025-12-15", "600865"), ("2026-11-04", "002578")}


def _vec_stats_80_30(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr_pct": 0.0, "avg_30bps_pct": 0.0, "avg_80bps_pct": 0.0, "nav_30bps": 1.0, "nav_80bps": 1.0}
    r30 = df["net_ret_030"].to_numpy(float)
    r80 = df["net_ret_080"].to_numpy(float)
    return {
        "n": int(len(r80)),
        "wr_pct": round(float(np.mean(r80 > 0) * 100.0), 2),
        "avg_30bps_pct": round(float(np.mean(r30) * 100.0), 3),
        "avg_80bps_pct": round(float(np.mean(r80) * 100.0), 3),
        "nav_30bps": round(float(np.prod(1.0 + r30)), 4),
        "nav_80bps": round(float(np.prod(1.0 + r80)), 4),
    }


def _drop_top_k(df: pd.DataFrame, k: int) -> pd.DataFrame:
    if df.empty or k <= 0:
        return df
    s = df.sort_values("net_ret_080", ascending=False, kind="mergesort")
    return s.iloc[k:].sort_values("dt", kind="mergesort")


def run_check1_outliers(ctx: dict[str, Any], old_h: dict, old_t: dict, new_h: dict, new_t: dict, res_o: dict, res_n: dict) -> dict[str, Any]:
    """Check 1: Ex-Top2 / Ex-Top3 Outlier Test (drop New top-2 vs full Old, AND symmetric ex-top2/top3)."""
    po = res_o["ev"]["_picked"]
    pn = res_n["ev"]["_picked"]
    all_terms = set(s8.ALL_TERMS) | {"psz"}
    # Pre-slot pool re-sim dropping New Top-2 (600865, 002578)
    pn_preslot_ex2 = s8.eval_2to3_single(ctx, old_h, old_t, new_h, new_t, all_terms, 90.0, drop_keys=TOP2_NEW_KEYS)["ev"]["_picked"]

    # Global 2Y top2 / top3 keys on Old and New (for symmetric global-2Y ex-top2/3 across epochs + pre-slot re-sim)
    po_2y = po[po["dt"] >= CUTOFF].sort_values("net_ret_080", ascending=False)
    pn_2y = pn[pn["dt"] >= CUTOFF].sort_values("net_ret_080", ascending=False)
    old_g2_keys = {(str(r.dt), str(r.c6).zfill(6)) for r in po_2y.iloc[:2].itertuples(index=False)}
    old_g3_keys = {(str(r.dt), str(r.c6).zfill(6)) for r in po_2y.iloc[:3].itertuples(index=False)}
    new_g2_keys = {(str(r.dt), str(r.c6).zfill(6)) for r in pn_2y.iloc[:2].itertuples(index=False)}
    new_g3_keys = {(str(r.dt), str(r.c6).zfill(6)) for r in pn_2y.iloc[:3].itertuples(index=False)}
    assert new_g2_keys == TOP2_NEW_KEYS, f"Unexpected New top2: {new_g2_keys}"

    po_pre_g2 = s8.eval_2to3_single(ctx, old_h, old_t, None, None, set(), 90.0, drop_keys=old_g2_keys)["ev"]["_picked"]
    po_pre_g3 = s8.eval_2to3_single(ctx, old_h, old_t, None, None, set(), 90.0, drop_keys=old_g3_keys)["ev"]["_picked"]
    pn_pre_g3 = s8.eval_2to3_single(ctx, old_h, old_t, new_h, new_t, all_terms, 90.0, drop_keys=new_g3_keys)["ev"]["_picked"]

    def _flt(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
        return df[(df["dt"] >= lo) & (df["dt"] <= hi)] if not df.empty else df

    def _drop_keys_df(df: pd.DataFrame, ks: set[tuple[str, str]]) -> pd.DataFrame:
        if df.empty:
            return df
        m = [((str(r.dt), str(r.c6).zfill(6)) not in ks) for r in df.itertuples(index=False)]
        return df[m]

    scopes = [("y2025", "2025-02-14", "2025-12-31"), ("y2026", "2026-01-01", "2026-12-03"), ("last_2y", "2025-02-14", "2026-12-03")]
    out: dict[str, Any] = {"old_top3_2y": sorted(old_g3_keys), "new_top3_2y": sorted(new_g3_keys), "scenarios": {}}
    scenarios = [
        ("baseline_full", lambda d, s, l, h: _flt(d, l, h), lambda d, s, l, h: _flt(d, l, h)),
        ("drop_new_top2_postslot_vs_full_old", lambda d, s, l, h: _flt(d, l, h), lambda d, s, l, h: _drop_keys_df(_flt(d, l, h), TOP2_NEW_KEYS)),
        ("drop_new_top2_preslot_resim_vs_full_old", lambda d, s, l, h: _flt(d, l, h), lambda d, s, l, h: _flt(pn_preslot_ex2, l, h)),
        ("sym_epoch_local_ex_top2_postslot", lambda d, s, l, h: _drop_top_k(_flt(d, l, h), 2), lambda d, s, l, h: _drop_top_k(_flt(d, l, h), 2)),
        ("sym_epoch_local_ex_top3_postslot", lambda d, s, l, h: _drop_top_k(_flt(d, l, h), 3), lambda d, s, l, h: _drop_top_k(_flt(d, l, h), 3)),
        ("sym_global2y_ex_top2_postslot", lambda d, s, l, h: _drop_keys_df(_flt(d, l, h), old_g2_keys), lambda d, s, l, h: _drop_keys_df(_flt(d, l, h), new_g2_keys)),
        ("sym_global2y_ex_top2_preslot_resim", lambda d, s, l, h: _flt(po_pre_g2, l, h), lambda d, s, l, h: _flt(pn_preslot_ex2, l, h)),
        ("sym_global2y_ex_top3_postslot", lambda d, s, l, h: _drop_keys_df(_flt(d, l, h), old_g3_keys), lambda d, s, l, h: _drop_keys_df(_flt(d, l, h), new_g3_keys)),
        ("sym_global2y_ex_top3_preslot_resim", lambda d, s, l, h: _flt(po_pre_g3, l, h), lambda d, s, l, h: _flt(pn_pre_g3, l, h)),
    ]
    for nm, fn_o, fn_n in scenarios:
        rec = {}
        for sc_nm, lo, hi in scopes:
            so = _vec_stats_80_30(fn_o(po, sc_nm, lo, hi))
            sn = _vec_stats_80_30(fn_n(pn, sc_nm, lo, hi))
            rec[sc_nm] = {"old": so, "new": sn, "new_beats_old_80bps": bool(sn["nav_80bps"] > so["nav_80bps"])}
        rec["beats_both_2025_and_2026_80bps"] = bool(rec["y2025"]["new_beats_old_80bps"] and rec["y2026"]["new_beats_old_80bps"])
        out["scenarios"][nm] = rec
    return out


def run_check2_threshold_cliff(ctx: dict[str, Any], old_h: dict, old_t: dict, new_h: dict, new_t: dict) -> dict[str, Any]:
    """Check 2: Threshold Cliff Test across 86, 88, 90 (live), 92, 94, 96 on Old vs New."""
    thrs = [86, 88, 90, 92, 94, 96]
    all_terms = set(s8.ALL_TERMS) | {"psz"}
    rows = []
    by_thr: dict[int, dict[str, Any]] = {}
    for t in thrs:
        ro = s8.eval_2to3_single(ctx, old_h, old_t, None, None, set(), float(t))["ev"]
        rn = s8.eval_2to3_single(ctx, old_h, old_t, new_h, new_t, all_terms, float(t))["ev"]
        by_thr[t] = {"old": {ep: ro[ep] for ep, _, _ in EPOCHS}, "new": {ep: rn[ep] for ep, _, _ in EPOCHS}}
        for ep in ("full_5y", "last_2y", "y2025_2y", "y2026"):
            rows.append({
                "thr": t, "epoch": ep,
                "old_n": ro[ep]["n"], "old_wr": ro[ep]["wr_pct"], "old_avg80": ro[ep]["avg_80bps_pct"], "old_nav80": ro[ep]["nav_80bps"], "old_nav30": ro[ep]["nav_30bps"],
                "new_n": rn[ep]["n"], "new_wr": rn[ep]["wr_pct"], "new_avg80": rn[ep]["avg_80bps_pct"], "new_nav80": rn[ep]["nav_80bps"], "new_nav30": rn[ep]["nav_30bps"],
                "new_beats_old_80bps": bool(rn[ep]["nav_80bps"] > ro[ep]["nav_80bps"]),
            })

    cliffs = {}
    beats_all = {}
    for ep in ("full_5y", "last_2y", "y2025_2y", "y2026"):
        o80 = [by_thr[t]["old"][ep]["avg_80bps_pct"] for t in thrs]
        n80 = [by_thr[t]["new"][ep]["avg_80bps_pct"] for t in thrs]
        o30 = [by_thr[t]["old"][ep]["avg_30bps_pct"] for t in thrs]
        n30 = [by_thr[t]["new"][ep]["avg_30bps_pct"] for t in thrs]
        cliffs[ep] = {
            "old_max_cliff_80bps_pp": round(max(abs(o80[i + 1] - o80[i]) for i in range(len(thrs) - 1)), 3),
            "new_max_cliff_80bps_pp": round(max(abs(n80[i + 1] - n80[i]) for i in range(len(thrs) - 1)), 3),
            "old_max_cliff_30bps_pp": round(max(abs(o30[i + 1] - o30[i]) for i in range(len(thrs) - 1)), 3),
            "new_max_cliff_30bps_pp": round(max(abs(n30[i + 1] - n30[i]) for i in range(len(thrs) - 1)), 3),
        }
        beats_all[ep] = all(by_thr[t]["new"][ep]["nav_80bps"] > by_thr[t]["old"][ep]["nav_80bps"] for t in thrs)
    return {"grid": rows, "cliffs": cliffs, "new_beats_old_entire_band_80bps": beats_all}


def run_check3_perturbation(ctx: dict[str, Any], snap: dict[str, Any], post_cache: dict[str, Any], old_h: dict, old_t: dict, n_iter: int = 50) -> dict[str, Any]:
    """Check 3: 50-run perturbation over w1_min, tot_cnt_min, burst_days, and 2to3 score threshold."""
    old_by_thr = {t: s8.eval_2to3_single(ctx, old_h, old_t, None, None, set(), float(t))["ev"] for t in (88, 89, 90, 91, 92)}
    rng = np.random.default_rng(20261207)
    all_terms = set(s8.ALL_TERMS) | {"psz"}
    runs = []
    for run_i in range(n_iter):
        w1_min = round(float(rng.uniform(0.35, 0.55)), 4)
        tot_min = int(rng.choice([2, 3, 4]))
        b_days = int(rng.integers(10, 31))
        thr = int(rng.choice([88, 89, 90, 91, 92]))

        kpl_p = s8.gen_upgraded_kpl_days(post_cache, w1_min=w1_min, tot_cnt_min=tot_min, burst_days=b_days, include_pre=False)
        tr_p = s8.resume_tracker_post(snap, kpl_p, "2026-12-03")
        nh = s8._compute_plate_terms_hist(ctx["pref"], tr_p)
        nt = s8._compute_plate_terms_tf(ctx["tf_cands"], tr_p)
        ev_p = s8.eval_2to3_single(ctx, old_h, old_t, nh, nt, all_terms, float(thr))["ev"]
        eo_pair, eo_90 = old_by_thr[thr], old_by_thr[90]

        runs.append({
            "run": run_i + 1, "w1_min": w1_min, "tot_cnt_min": tot_min, "burst_days": b_days, "thr": thr,
            "new_25_80": ev_p["y2025_2y"]["nav_80bps"], "new_26_80": ev_p["y2026"]["nav_80bps"],
            "new_2y_80": ev_p["last_2y"]["nav_80bps"], "new_5y_80": ev_p["full_5y"]["nav_80bps"],
            "old_pair_25_80": eo_pair["y2025_2y"]["nav_80bps"], "old_pair_26_80": eo_pair["y2026"]["nav_80bps"],
            "beat_pair_dev25": bool(ev_p["y2025_2y"]["nav_80bps"] > eo_pair["y2025_2y"]["nav_80bps"]),
            "beat_pair_oos26": bool(ev_p["y2026"]["nav_80bps"] > eo_pair["y2026"]["nav_80bps"]),
            "beat_pair_both": bool((ev_p["y2025_2y"]["nav_80bps"] > eo_pair["y2025_2y"]["nav_80bps"]) and (ev_p["y2026"]["nav_80bps"] > eo_pair["y2026"]["nav_80bps"])),
            "beat_pair_2y": bool(ev_p["last_2y"]["nav_80bps"] > eo_pair["last_2y"]["nav_80bps"]),
            "beat_pair_5y": bool(ev_p["full_5y"]["nav_80bps"] > eo_pair["full_5y"]["nav_80bps"]),
            "beat_old90_dev25": bool(ev_p["y2025_2y"]["nav_80bps"] > eo_90["y2025_2y"]["nav_80bps"]),
            "beat_old90_oos26": bool(ev_p["y2026"]["nav_80bps"] > eo_90["y2026"]["nav_80bps"]),
            "beat_old90_both": bool((ev_p["y2025_2y"]["nav_80bps"] > eo_90["y2025_2y"]["nav_80bps"]) and (ev_p["y2026"]["nav_80bps"] > eo_90["y2026"]["nav_80bps"])),
        })

    def _rate(col: str) -> float:
        return round(sum(1 for r in runs if r[col]) / len(runs) * 100.0, 1)

    return {
        "n_runs": len(runs),
        "paired_vs_old_at_same_thr": {
            "dev25_pass_pct": _rate("beat_pair_dev25"), "oos26_pass_pct": _rate("beat_pair_oos26"),
            "both_pass_pct": _rate("beat_pair_both"), "last2y_pass_pct": _rate("beat_pair_2y"), "full5y_pass_pct": _rate("beat_pair_5y"),
        },
        "vs_fixed_old_90": {
            "dev25_pass_pct": _rate("beat_old90_dev25"), "oos26_pass_pct": _rate("beat_old90_oos26"),
            "both_pass_pct": _rate("beat_old90_both"),
        },
        "dist": {
            "dev25_med_80": round(float(np.median([r["new_25_80"] for r in runs])), 4),
            "dev25_p10_80": round(float(np.percentile([r["new_25_80"] for r in runs], 10)), 4),
            "oos26_med_80": round(float(np.median([r["new_26_80"] for r in runs])), 4),
            "oos26_p10_80": round(float(np.percentile([r["new_26_80"] for r in runs], 10)), 4),
            "last2y_med_80": round(float(np.median([r["new_2y_80"] for r in runs])), 4),
        },
        "runs": runs,
    }


def _pack_bd(tr: dict[str, Any], sd: str, d1: str, c6: str, nh: bool, cs3: str, orig_psz: int, rc: dict | None = None) -> dict[str, Any]:
    pl = str(tr["rec_stk_plate"].get((sd, c6), "其他"))
    psz = int(orig_psz) if (rc is None and pl == "其他") else int(tr["rec_plate_sz"].get((sd, c6), 0))
    rk_nv = int(tr["rec_plate_rk_noev"].get((sd, c6), 99))
    b01 = int(tr["rec_hhi"].get(sd, rc.get("b01_hhi_low_q25", 0) if rc else 0))
    t1_sh = float(tr["rec_top1_sh"].get(sd, rc.get("raw_top1_share", 0.0) if rc else 0.0))
    p_elo = float(tr["rec_p_elo"].get((sd, c6), (0, 100.0))[1])
    s_elo = float(tr["rec_s_elo"].get((sd, c6), 100.0))
    p3b = int(tr["rec_plate_3b_sd"].get((sd, c6), 0))
    is_ma = bool(tr["rec_stk_ma"].get((sd, c6), False))
    u1 = bool(s8.e23.HARD_TECH_23_RE.search(pl) and (cs3 in s8.e23.CSRC_PURE_OUTSIDER) and not (nh or is_ma))
    u2 = bool(tr["rec_own"].get((sd, c6), False))
    u3 = bool(tr["rec_dying"].get((d1, c6), False))
    p1_1 = 6 if b01 == 1 else (-10 if t1_sh >= 0.30 else 0)
    hot = ((rk_nv <= 2) and (psz >= 7)) or (psz >= 12)
    warm = (3 <= rk_nv <= 7) or (2 <= psz <= 6)
    p2_1 = -10 if hot else (5 if warm else 0)
    p2_2 = 8 if ((p_elo < 95.0) or (s_elo <= 95.0)) else 0
    p2_4 = -8 if p3b >= 1 else 0
    u1p, u2p, u3p = (4 if u1 else 0), (4 if u2 else 0), (-8 if u3 else 0)
    return {
        "plate": pl, "psz": psz, "rk_noev": rk_nv, "p_elo": round(p_elo, 2), "s_elo": round(s_elo, 2),
        "p3b": p3b, "b01": b01, "t1_sh": round(t1_sh, 4),
        "p1_1": p1_1, "p2_1": p2_1, "p2_2": p2_2, "p2_4": p2_4, "u1": u1p, "u2": u2p, "u3": u3p,
        "p_pts": p1_1 + p2_1 + p2_2 + p2_4 + u1p + u2p + u3p,
    }


def run_check4_ablation_and_forensic(
    ctx: dict[str, Any], old_h: dict, old_t: dict, new_h: dict, new_t: dict,
    tr_old: dict, tr_new: dict, res_o: dict, res_n: dict,
) -> dict[str, Any]:
    """Check 4: Single-factor & Leave-One-Out ablations + forensic breakdown of all added/dropped trades."""
    all_terms = set(s8.ALL_TERMS) | {"psz"}
    ablation_specs = [
        ("OLD_BASE", set()),
        ("ONLY_psz_veto", {"psz"}),
        ("ONLY_P2_1_crowd_warm", {"p2_1"}),
        ("ONLY_P2_2_elo_ice", {"p2_2"}),
        ("ONLY_P2_4_plate_3b", {"p2_4"}),
        ("ONLY_P1_1_hhi_top1sh", {"p1_1"}),
        ("ONLY_U1U2U3_text_pulse", {"u1", "u2", "u3"}),
        ("NEW_MINUS_psz_veto", all_terms - {"psz"}),
        ("NEW_MINUS_P2_1", all_terms - {"p2_1"}),
        ("NEW_MINUS_P2_2", all_terms - {"p2_2"}),
        ("NEW_MINUS_P2_4", all_terms - {"p2_4"}),
        ("NEW_MINUS_P1_1", all_terms - {"p1_1"}),
        ("NEW_MINUS_U1U2U3", all_terms - {"u1", "u2", "u3"}),
        ("NEW_FULL", all_terms),
    ]
    po_keys = {(str(r.dt), str(r.c6).zfill(6)) for r in res_o["pool"].itertuples(index=False)}
    ab_rows = []
    for nm, tset in ablation_specs:
        r = s8.eval_2to3_single(ctx, old_h, old_t, new_h, new_t, tset, 90.0)
        ev = r["ev"]
        pk = {(str(x.dt), str(x.c6).zfill(6)) for x in r["pool"].itertuples(index=False)} if not r["pool"].empty else set()
        ab_rows.append({
            "variant": nm,
            "pool_add_vs_old": len(pk - po_keys), "pool_drop_vs_old": len(po_keys - pk),
            "5y_n": ev["full_5y"]["n"], "5y_wr": ev["full_5y"]["wr_pct"], "5y_nav80": ev["full_5y"]["nav_80bps"], "5y_nav30": ev["full_5y"]["nav_30bps"],
            "2y_n": ev["last_2y"]["n"], "2y_wr": ev["last_2y"]["wr_pct"], "2y_nav80": ev["last_2y"]["nav_80bps"],
            "y25_n": ev["y2025_2y"]["n"], "y25_nav80": ev["y2025_2y"]["nav_80bps"],
            "y26_n": ev["y2026"]["n"], "y26_nav80": ev["y2026"]["nav_80bps"],
        })

    # Forensic breakdown for all POOL ADDED + SLOT ADDED + POOL/SLOT DROPPED
    pmap = {(str(r.buy_date), str(r.code).zfill(6)): r for r in ctx["pref"].itertuples(index=False)}
    tfmap = {(x["dt"], x["c6"]): x for x in ctx["tf_cands"]}
    po_m = {(str(r.dt), str(r.c6).zfill(6)): r for r in res_o["pool"].itertuples(index=False)}
    pn_m = {(str(r.dt), str(r.c6).zfill(6)): r for r in res_n["pool"].itertuples(index=False)}
    so_m = {(str(r.dt), str(r.c6).zfill(6)): r for r in res_o["ev"]["_picked"].itertuples(index=False)}
    sn_m = {(str(r.dt), str(r.c6).zfill(6)): r for r in res_n["ev"]["_picked"].itertuples(index=False)}

    pool_added_k = sorted(set(pn_m) - set(po_m))
    slot_added_k = sorted(set(sn_m) - set(so_m))
    all_watch_k = sorted(set(pool_added_k) | set(slot_added_k) | (set(po_m) - set(pn_m)) | (set(so_m) - set(sn_m)))

    forensic = []
    for k in all_watch_k:
        dt, c6 = k
        if k in pmap:
            r = pmap[k]
            sd, d1 = str(r.sig_date)[:10], str(r.d1_date)[:10]
            nh, cs3, orig_psz = bool(r.notice_hard), str(r.csrc_sec or "UNK")[:3], int(r.plate_sz)
            bo = _pack_bd(tr_old, sd, d1, c6, nh, cs3, orig_psz, None)
            bn = _pack_bd(tr_new, sd, d1, c6, nh, cs3, orig_psz, None)
            idx_p = ctx["pref"].index[(ctx["pref"]["buy_date"] == dt) & (ctx["pref"]["code"] == c6)][0]
            old_sc = float(ctx["hist_base_o"][idx_p] + ctx["hist_ml_d"][idx_p])
            new_sc = float(old_sc - bo["p_pts"] + bn["p_pts"])
        else:
            x = tfmap[k]
            rc = x["rc"]
            sd, d1 = str(rc["sig_date"])[:10], str(rc["d1_date"])[:10]
            nh, cs3 = bool(rc.get("notice_hard", False)), str(rc.get("csrc_ind", "") or "UNK")[:3]
            bo = _pack_bd(tr_old, sd, d1, c6, nh, cs3, 0, rc)
            bn = _pack_bd(tr_new, sd, d1, c6, nh, cs3, 0, rc)
            old_sc = float(x["raw_sc"])
            new_sc = float(old_sc - bo["p_pts"] + bn["p_pts"])

        ref_r = pn_m.get(k) or po_m.get(k) or sn_m.get(k) or so_m.get(k)
        status = (
            "POOL+SLOT_ADD" if (k in pool_added_k and k in slot_added_k) else
            ("POOL_ADD_ONLY" if k in pool_added_k else
             ("SLOT_ADD_ONLY" if k in slot_added_k else
              ("POOL+SLOT_DROP" if (k in po_m and k not in pn_m and k in so_m and k not in sn_m) else
               ("POOL_DROP_ONLY" if (k in po_m and k not in pn_m) else "SLOT_DROP_ONLY"))))
        )
        forensic.append({
            "status": status, "dt": dt, "c6": c6, "name": str(ref_r.name),
            "ret_30_pct": round(float(ref_r.net_ret_030) * 100.0, 2),
            "ret_80_pct": round(float(ref_r.net_ret_080) * 100.0, 2),
            "old_sc": round(old_sc, 2), "new_sc": round(new_sc, 2),
            "delta_ppts": int(bn["p_pts"] - bo["p_pts"]),
            "old_bd": bo, "new_bd": bn,
            "p2_2_flipped_0_to_8": bool(bo["p2_2"] == 0 and bn["p2_2"] == 8),
            "p1_1_flipped_0_to_6": bool(bo["p1_1"] == 0 and bn["p1_1"] == 6),
            "decrowd_psz_or_p21_or_p24": bool((bo["psz"] >= 15 and bn["psz"] < 15) or (bn["p2_1"] > bo["p2_1"]) or (bn["p2_4"] > bo["p2_4"])),
        })

    pool_added_rows = [r for r in forensic if r["status"].startswith("POOL") and "ADD" in r["status"]]
    slot_added_rows = [r for r in forensic if "SLOT" in r["status"] and "ADD" in r["status"]]
    top8_added = sorted(slot_added_rows, key=lambda x: -x["ret_80_pct"])[:8]
    return {
        "ablations": ab_rows,
        "elo_coldstart_2025_added_cnt": sum(1 for r in pool_added_rows if r["dt"] < "2026-01-01" and r["p2_2_flipped_0_to_8"]),
        "elo_p22_all_added_cnt": sum(1 for r in pool_added_rows if r["p2_2_flipped_0_to_8"]),
        "p11_hhi_all_added_cnt": sum(1 for r in pool_added_rows if r["p1_1_flipped_0_to_6"]),
        "decrowd_all_added_cnt": sum(1 for r in pool_added_rows if r["decrowd_psz_or_p21_or_p24"]),
        "top8_slot_added": top8_added,
        "forensic_all": forensic,
    }


def run_check5_truncation(ctx: dict[str, Any], new_h: dict, new_t: dict, old_h: dict, old_t: dict) -> dict[str, Any]:
    """Check 5: Physical Truncation Test across 5 dates in 2025-2026 (assert max_abs_drift <= 1e-6)."""
    ev_full = pd.read_parquet(EV_PQ)
    ev_full["_act_dt"] = ev_full["activation_date"].astype(str).str[:10]
    kpl_lines_full = [ln for ln in open(KPL_OLD, encoding="utf-8") if ln.strip()]
    kpl_line_dts = [str(json.loads(ln).get("date", ""))[:10] for ln in kpl_lines_full]
    df_d_full = ctx["df_d18"]
    pref = ctx["pref"]
    full_sc_h = ctx["hist_base_o"] - old_h["ppts"] + new_h["ppts"] + ctx["hist_ml_d"]
    full_sc_t = np.array([ctx["tf_cands"][i]["raw_sc"] - float(old_t["ppts"][i]) + float(new_t["ppts"][i]) for i in range(len(ctx["tf_cands"]))])

    trunc_dts = ["2025-05-28", "2025-12-12", "2026-01-21", "2026-08-05", "2026-11-24"]
    results = []
    max_drift_all = 0.0
    for dt_cut in trunc_dts:
        ev_tr = ev_full[ev_full["_act_dt"] <= dt_cut].drop(columns=["_act_dt"])
        lines_tr = [ln for ln, d in zip(kpl_lines_full, kpl_line_dts) if d and d <= dt_cut]
        df_d_tr = df_d_full[df_d_full["dt_str"] <= dt_cut].copy()
        zsxq_tr = s8.build_zsxq_lookup_df(ev_tr)
        pc_tr = s8.prepare_post_kpl_cache(lines_tr, zsxq_tr, (20, 20))
        kpl_tr_all = {**pc_tr["pre_days"], **s8.gen_upgraded_kpl_days(pc_tr, 0.45, 3, 20, include_pre=False)}
        snap_tr = s8.prepare_tracker_pre_snap(kpl_tr_all, df_d_tr, set(kpl_tr_all.keys()))
        tr_new_tr = s8.resume_tracker_post(snap_tr, kpl_tr_all, dt_cut)

        # Hist check for all rows with sig_date <= dt_cut
        h_idx = np.flatnonzero((pref["sig_date"] <= dt_cut).to_numpy(bool))
        pref_sub = pref.iloc[h_idx]
        tr_h = s8._compute_plate_terms_hist(pref_sub, tr_new_tr)
        tr_sc_h = ctx["hist_base_o"][h_idx] - old_h["ppts"][h_idx] + tr_h["ppts"] + ctx["hist_ml_d"][h_idx]
        drift_h = float(np.max(np.abs(tr_sc_h - full_sc_h[h_idx]))) if len(h_idx) else 0.0
        pl_mm_h = int(np.sum(tr_h["plate"] != new_h["plate"][h_idx]))
        psz_mm_h = int(np.sum(tr_h["psz"] != new_h["psz"][h_idx]))

        # TF check if any TF rows have sig_date <= dt_cut
        tf_idx = [i for i, x in enumerate(ctx["tf_cands"]) if x["sig_date"] <= dt_cut]
        drift_t, pl_mm_t, psz_mm_t = 0.0, 0, 0
        if tf_idx:
            tf_sub = [ctx["tf_cands"][i] for i in tf_idx]
            tr_t = s8._compute_plate_terms_tf(tf_sub, tr_new_tr)
            tr_sc_t = np.array([tf_sub[j]["raw_sc"] - float(old_t["ppts"][tf_idx[j]]) + float(tr_t["ppts"][j]) for j in range(len(tf_idx))])
            drift_t = float(np.max(np.abs(tr_sc_t - full_sc_t[tf_idx])))
            pl_mm_t = int(np.sum(tr_t["plate"] != new_t["plate"][tf_idx]))
            psz_mm_t = int(np.sum(tr_t["psz"] != new_t["psz"][tf_idx]))

        d_max = max(drift_h, drift_t)
        max_drift_all = max(max_drift_all, d_max)
        assert d_max <= 1e-6 and pl_mm_h == 0 and psz_mm_h == 0 and pl_mm_t == 0 and psz_mm_t == 0, f"Truncation drift at {dt_cut}!"
        results.append({
            "trunc_dt": dt_cut, "n_hist_checked": int(len(h_idx)), "n_tf_checked": int(len(tf_idx)),
            "max_abs_drift": d_max, "plate_mismatch": pl_mm_h + pl_mm_t, "psz_mismatch": psz_mm_h + psz_mm_t,
        })
    return {"max_abs_drift_overall": max_drift_all, "passed_le_1e_6": bool(max_drift_all <= 1e-6), "dates": results}


def _build_s42_2to3_recs(pool_df: pd.DataFrame, ref_lu: dict, bps_lu: dict) -> list[dict[str, Any]]:
    recs = []
    for r in pool_df.to_dict("records"):
        bd, c6, sc = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
        k = ("s_2to3", bd, c6, False)
        if k in ref_lu:
            recs.append({**ref_lu[k], "score": sc, "tier": sml._assign_tier("2to3", sc)})
        else:
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            use_p = p80 if bps_lu.get("_mode") == "080" else p30
            use_r = r80 if bps_lu.get("_mode") == "080" else r30
            recs.append({
                "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                "strategy": "2to3", "sid": "s_2to3", "tier": sml._assign_tier("2to3", sc),
                "score": sc, "is_untrig": False, "tie_amt_bps": bps_lu.get((bd, c6), 0.0),
                "open_pct": float(r.get("open_pct", 0.0)), "net_ret": use_r, "mtm_pairs_json": json.dumps(use_p),
            })
    return recs


def _check_higher_prio_occ(dt: str, leg_dfs: dict[str, pd.DataFrame], cal_idx: dict[str, int]) -> list[str]:
    hits = []
    for leg_nm, df in leg_dfs.items():
        if df.empty:
            continue
        for r in df.itertuples(index=False):
            bd = str(r.buy_date)[:10]
            ed = str(r.exit_date)[:10]
            eh = int(getattr(r, "exit_hhmm", 1500))
            if bd == dt:
                hits.append(f"{leg_nm}(same_day:{r.code6})")
            elif bd < dt < ed or (dt == ed and eh > 925):
                hits.append(f"{leg_nm}(held:{bd}..{ed})")
    return hits


def run_check6_s42_impact(res_o: dict, res_n: dict) -> dict[str, Any]:
    """Check 6: Higher-priority S4.2 occupancy audit + full S4.2 single-slot portfolio impact."""
    b41 = pickle.load(open(S41_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d30_base, d80_base = b41["df30_9"].copy(), b41["df80_9"].copy()
    d5_live = b41["df_5b"][b41["df_5b"]["actionable_sz_avoid_sw"]].copy()
    d5_step6 = b41["df_5b"][(b41["df_5b"]["mkt"] == "SZ") & (b41["df_5b"]["yizi_cnt_5b"].fillna(0) < 3)].copy()
    d20_live = b41["df_d20"][b41["df_d20"]["l6b_switch_on"]].copy()
    d20_raw = b41["df_d20"].copy()

    hi_live = {
        "独立五板": d5_live, "独立20cm": d20_live,
        "救市": d30_base[d30_base["strategy"] == "jiushi"],
        "高标": d30_base[d30_base["strategy"] == "high"],
        "四进五": d30_base[d30_base["strategy"] == "4to5"],
        "三进四": d30_base[d30_base["strategy"] == "3to4"],
    }
    hi_step6 = {**hi_live, "独立五板": d5_step6, "独立20cm": d20_raw}

    so_m = {(str(r.dt), str(r.c6).zfill(6)): r for r in res_o["ev"]["_picked"].itertuples(index=False)}
    sn_m = {(str(r.dt), str(r.c6).zfill(6)): r for r in res_n["ev"]["_picked"].itertuples(index=False)}
    slot_added = sorted(set(sn_m) - set(so_m))
    slot_dropped = sorted(set(so_m) - set(sn_m))

    occ_audit = {"added": [], "dropped": []}
    for tag, keys, src_m in [("added", slot_added, sn_m), ("dropped", slot_dropped, so_m)]:
        for k in keys:
            r = src_m[k]
            dt = str(r.dt)[:10]
            h_live = _check_higher_prio_occ(dt, hi_live, {})
            h_s6 = _check_higher_prio_occ(dt, hi_step6, {})
            occ_audit[tag].append({
                "dt": dt, "c6": k[1], "name": str(r.name),
                "ret_80_pct": round(float(r.net_ret_080) * 100.0, 2),
                "free_vs_live_hi": len(h_live) == 0, "live_hi_hits": h_live,
                "free_vs_step6_hi": len(h_s6) == 0, "step6_hi_hits": h_s6,
            })

    assets = ydl.load_all_assets()
    bps_lu = assets["bps_lu"]
    ref30_lu = {(str(r["sid"]), str(r["buy_date"])[:10], str(r["code6"]).zfill(6), bool(r["is_untrig"])): r for r in d30_base.to_dict("records")}
    ref80_lu = {(str(r["sid"]), str(r["buy_date"])[:10], str(r["code6"]).zfill(6), bool(r["is_untrig"])): r for r in d80_base.to_dict("records")}
    keep30 = d30_base[d30_base["sid"] != "s_2to3"].copy()
    keep80 = d80_base[d80_base["sid"] != "s_2to3"].copy()

    t0_30 = s3b._prep_t0_records(d5_live, "s_5ban", "sig_streak", "2025-02-14", "2026-12-03") + s3b._prep_t0_records(d20_live, "s_duli_20cm", "rank_score", "2025-02-14", "2026-12-03")
    t0_80 = (
        s3b._prep_t0_records(d5_live.assign(net_ret=d5_live["net_ret_080"], mtm_pairs_json=d5_live["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2025-02-14", "2026-12-03")
        + s3b._prep_t0_records(d20_live.assign(net_ret=d20_live["net_ret_080"], mtm_pairs_json=d20_live["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", "2025-02-14", "2026-12-03")
    )

    def _run_s42(pool23: pd.DataFrame, prio: dict[str, float], phase_mode: str, lo: str, hi: str) -> tuple[dict, pd.DataFrame]:
        r30 = _build_s42_2to3_recs(pool23, ref30_lu, {**bps_lu, "_mode": "030"})
        r80 = _build_s42_2to3_recs(pool23, ref80_lu, {**bps_lu, "_mode": "080"})
        d30 = pd.concat([keep30, pd.DataFrame(r30), pd.DataFrame(t0_30)], ignore_index=True)
        d80 = pd.concat([keep80, pd.DataFrame(r80), pd.DataFrame(t0_80)], ignore_index=True)
        rk = s2b.make_custom_rank_key(prio, phase_mode, None)
        s30, s80 = s2b.run_9strat_slot_sim(assets, d30, d80, rk, lo_dt=lo, hi_dt=hi)
        ev = yml.eval_sim_dual_epochs("s42", s30, s80)
        dr80 = s80["dr"]
        t80 = s80["tdf"]
        nav80_all = round(float(np.prod(1.0 + dr80)), 4)
        nav30_all = round(float(np.prod(1.0 + s30["dr"])), 4)
        return {
            "all_n": int(len(t80)), "all_nav30": nav30_all, "all_nav80": nav80_all,
            "dev25_n": ev["DEV_2025"]["slot"]["n"], "dev25_nav80": ev["DEV_2025"]["slot"]["nav_80bps"], "dev25_nav30": ev["DEV_2025"]["slot"]["nav"],
            "oos26_n": ev["OOS_2026"]["slot"]["n"], "oos26_nav80": ev["OOS_2026"]["slot"]["nav_80bps"], "oos26_nav30": ev["OOS_2026"]["slot"]["nav"],
            "oos26_mdd30": ev["OOS_2026"]["slot"]["mdd_pct"], "oos26_ex3": ev["OOS_2026"]["slot"]["ex3_pct"],
        }, s80["tdf"]

    prio_prompt = {
        "s_5ban": 0.1, "s_duli_20cm": 0.2, "s_fangong": 0.5, "s_high": 2.0,
        "s_4to5": 3.5, "s_3to4": 3.8, "s_2to3": 4.0, "s_1to2": 5.0,
        "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
    }
    prio_s42_live = {
        "s_5ban": 0.1, "s_duli_20cm": 0.2, "s_3to4": 1.0, "s_high": 2.0,
        "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0, "s_fangong": 12.0,
        "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
    }

    sim_summary = {}
    for s_nm, pr, pm, lo, hi in [
        ("prompt_strat_first_2y", prio_prompt, "strat_first", "2025-02-14", "2026-12-03"),
        ("s42_default_2y", prio_s42_live, "s4_default", "2025-02-14", "2026-12-03"),
        ("prompt_strat_first_tier0_win", prio_prompt, "strat_first", "2026-07-01", "2026-12-03"),
    ]:
        mo, to = _run_s42(res_o["pool"], pr, pm, lo, hi)
        mn, tn = _run_s42(res_n["pool"], pr, pm, lo, hi)
        ko = {(str(r.buy_date), str(r.code6), str(r.sid)): r for r in to.itertuples(index=False)}
        kn = {(str(r.buy_date), str(r.code6), str(r.sid)): r for r in tn.itertuples(index=False)}
        dropped_t = [{"dt": k[0], "c6": k[1], "sid": k[2], "name": str(ko[k].name), "ret80_pct": round(float(ko[k].net_ret) * 100.0, 2)} for k in sorted(set(ko) - set(kn))]
        added_t = [{"dt": k[0], "c6": k[1], "sid": k[2], "name": str(kn[k].name), "ret80_pct": round(float(kn[k].net_ret) * 100.0, 2)} for k in sorted(set(kn) - set(ko))]
        sim_summary[s_nm] = {
            "old": mo, "new": mn,
            "delta_2y_nav80_mult": round(mn["all_nav80"] / max(1e-9, mo["all_nav80"]), 4),
            "delta_dev25_nav80_mult": round(mn["dev25_nav80"] / max(1e-9, mo["dev25_nav80"]), 4),
            "delta_oos26_nav80_mult": round(mn["oos26_nav80"] / max(1e-9, mo["oos26_nav80"]), 4),
            "s42_dropped": dropped_t, "s42_added": added_t,
        }
    return {"occupancy_audit": occ_audit, "s42_sims": sim_summary}


def _build_csv_rows(out: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for nm, sc in out["check1_outliers"]["scenarios"].items():
        for ep in ("y2025", "y2026", "last_2y"):
            rows.append({
                "check": "C1_outliers", "item": f"{nm}_{ep}",
                "old_n": sc[ep]["old"]["n"], "old_nav80": sc[ep]["old"]["nav_80bps"], "old_avg80": sc[ep]["old"]["avg_80bps_pct"],
                "new_n": sc[ep]["new"]["n"], "new_nav80": sc[ep]["new"]["nav_80bps"], "new_avg80": sc[ep]["new"]["avg_80bps_pct"],
                "pass_flag": sc[ep]["new_beats_old_80bps"], "note": f"both_25_26={sc['beats_both_2025_and_2026_80bps']}",
            })
    for r in out["check2_threshold_cliff"]["grid"]:
        rows.append({
            "check": "C2_thr_cliff", "item": f"thr{r['thr']}_{r['epoch']}",
            "old_n": r["old_n"], "old_nav80": r["old_nav80"], "old_avg80": r["old_avg80"],
            "new_n": r["new_n"], "new_nav80": r["new_nav80"], "new_avg80": r["new_avg80"],
            "pass_flag": r["new_beats_old_80bps"], "note": f"old_wr={r['old_wr']}_new_wr={r['new_wr']}",
        })
    c3 = out["check3_perturbation"]
    rows.append({
        "check": "C3_pert_50x", "item": "paired_vs_same_thr",
        "old_n": 50, "old_nav80": 0.0, "old_avg80": 0.0,
        "new_n": 50, "new_nav80": c3["dist"]["last2y_med_80"], "new_avg80": 0.0,
        "pass_flag": c3["paired_vs_old_at_same_thr"]["both_pass_pct"] >= 70.0,
        "note": f"dev25={c3['paired_vs_old_at_same_thr']['dev25_pass_pct']}% oos26={c3['paired_vs_old_at_same_thr']['oos26_pass_pct']}% both={c3['paired_vs_old_at_same_thr']['both_pass_pct']}% vs_old90_both={c3['vs_fixed_old_90']['both_pass_pct']}%",
    })
    for r in out["check4_ablation_forensic"]["ablations"]:
        rows.append({
            "check": "C4_ablation", "item": r["variant"],
            "old_n": r["pool_drop_vs_old"], "old_nav80": r["5y_nav80"], "old_avg80": r["y25_nav80"],
            "new_n": r["pool_add_vs_old"], "new_nav80": r["2y_nav80"], "new_avg80": r["y26_nav80"],
            "pass_flag": r["2y_nav80"] > out["check4_ablation_forensic"]["ablations"][0]["2y_nav80"],
            "note": f"5y={r['5y_nav80']:.2f}x 2y={r['2y_nav80']:.2f}x 25={r['y25_nav80']:.2f}x 26={r['y26_nav80']:.2f}x",
        })
    for r in out["check5_truncation"]["dates"]:
        rows.append({
            "check": "C5_truncation", "item": r["trunc_dt"],
            "old_n": r["n_hist_checked"], "old_nav80": 0.0, "old_avg80": 0.0,
            "new_n": r["n_tf_checked"], "new_nav80": r["max_abs_drift"], "new_avg80": 0.0,
            "pass_flag": r["max_abs_drift"] <= 1e-6,
            "note": f"pl_mm={r['plate_mismatch']} psz_mm={r['psz_mismatch']}",
        })
    for nm, sr in out["check6_s42_impact"]["s42_sims"].items():
        rows.append({
            "check": "C6_s42_sim", "item": nm,
            "old_n": sr["old"]["all_n"], "old_nav80": sr["old"]["all_nav80"], "old_avg80": sr["old"]["oos26_nav80"],
            "new_n": sr["new"]["all_n"], "new_nav80": sr["new"]["all_nav80"], "new_avg80": sr["new"]["oos26_nav80"],
            "pass_flag": sr["new"]["all_nav80"] > sr["old"]["all_nav80"],
            "note": f"mult_2y={sr['delta_2y_nav80_mult']} dev25={sr['old']['dev25_nav80']}->{sr['new']['dev25_nav80']} oos26={sr['old']['oos26_nav80']}->{sr['new']['oos26_nav80']}",
        })
    return rows


def main() -> None:
    t0 = time.time()
    print("[S8A] Building 2to3 shared context & precomputed caches...", flush=True)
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
    res_o = s8.eval_2to3_single(ctx, old_h, old_t, None, None, set(), 90.0)
    res_n = s8.eval_2to3_single(ctx, old_h, old_t, new_h, new_t, set(s8.ALL_TERMS) | {"psz"}, 90.0)

    print("[S8A] Running Check 1..6...", flush=True)
    c1 = run_check1_outliers(ctx, old_h, old_t, new_h, new_t, res_o, res_n)
    c2 = run_check2_threshold_cliff(ctx, old_h, old_t, new_h, new_t)
    c3 = run_check3_perturbation(ctx, snap, post_cache, old_h, old_t, n_iter=50)
    c4 = run_check4_ablation_and_forensic(ctx, old_h, old_t, new_h, new_t, tr_old, tr_new, res_o, res_n)
    c5 = run_check5_truncation(ctx, new_h, new_t, old_h, old_t)
    c6 = run_check6_s42_impact(res_o, res_n)

    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "check1_outliers": c1, "check2_threshold_cliff": c2, "check3_perturbation": c3,
        "check4_ablation_forensic": c4, "check5_truncation": c5, "check6_s42_impact": c6,
    }
    (OUT_DIR / "step8a_2to3_final_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(_build_csv_rows(out)).to_csv(OUT_DIR / "step8a_2to3_final_audit.csv", index=False)
    print(f"[S8A DONE in {out['elapsed_sec']}s] Saved step8a_2to3_final_audit.json & .csv", flush=True)


if __name__ == "__main__":
    main()

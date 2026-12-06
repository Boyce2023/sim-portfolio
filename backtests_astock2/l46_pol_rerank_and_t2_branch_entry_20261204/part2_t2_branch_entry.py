#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part2_t2_branch_entry.py — Part 2: Large-sample (~470) branch x d1_oc T+2 audit & single-slot sim + MC50."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from pol_t2_common import (
    E0_EXIT, FROZEN_FINAL_SPECS, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    apply_final_scheme, build_l45_queue, eval_single_signal_l43, perturb_final_spec,
    run_pol_t2_sim, slice_d15_metrics,
)

OUT_DIR = Path(__file__).resolve().parent


def build_t2_sim_specs() -> dict[str, dict[str, Any]]:
    return {
        "T1_BASE": {"label": "L4.6 T+1 open (baseline)", "mode": "base"},
        "T2_ALL_Uncond": {"label": "Wait 1d all branches, buy T+2 open unconditionally", "mode": "all_uncond"},
        "T2_ALL_BuyDips": {"label": "Wait 1d all branches, buy T+2 iff d1_oc < 0%", "mode": "all_dips"},
        "T2_ALL_BigDrop": {"label": "Wait 1d all branches, buy T+2 iff d1_oc <= -4%", "mode": "all_bigdrop", "drop_th": -0.04},
        "T2_ALL_Strong": {"label": "Wait 1d all branches, buy T+2 iff d1_oc >= 0%", "mode": "all_strong"},
        "T2_SGUSPB_WaitDips": {"label": "SG/US/PB wait 1d buy dips (d1_oc < 0%); POL/ROT T+1", "mode": "sguspb_dips"},
        "T2_SGUSPB_Uncond": {"label": "SG/US/PB wait 1d buy T+2 uncond; POL/ROT T+1", "mode": "sguspb_uncond"},
        "T2_BranchAdaptive_DipVsStr": {"label": "SG/US/PB wait dips (d1_oc < 0%) vs POL/ROT wait strong (d1_oc >= 0%)", "mode": "adapt_dip_str"},
        "T2_ROT_Strong": {"label": "ROT wait 1d buy strong (d1_oc >= 0%); POL/SG/US/PB T+1", "mode": "rot_strong"},
        "T2_ROT_Uncond": {"label": "ROT wait 1d buy T+2 uncond; POL/SG/US/PB T+1", "mode": "rot_uncond"},
        "T2_SG_WaitDips": {"label": "SG only wait 1d buy dips (d1_oc < 0%); others T+1", "mode": "sg_dips"},
    }


def make_t2_rule_fn(
    spec: dict[str, Any], dip_th: float = 0.0, str_th: float = 0.0, drop_th: float | None = None,
) -> Callable[[str, dict[str, Any], float], Any] | None:
    mode = str(spec["mode"])
    if mode == "base":
        return None
    d_th = float(spec.get("drop_th", -0.04)) if drop_th is None else float(drop_th)

    def _fn(stage: str, c: dict[str, Any], d1_oc: float) -> Any:
        br = str(c["branch"])
        if stage == "on_t1":
            if mode in ("all_uncond", "all_dips", "all_bigdrop", "all_strong", "adapt_dip_str"):
                return "wait_t2"
            if mode in ("sguspb_dips", "sguspb_uncond"):
                return "wait_t2" if br in ("SG", "US", "PB") else "buy_t1"
            if mode in ("rot_strong", "rot_uncond"):
                return "wait_t2" if br == "ROT" else "buy_t1"
            if mode == "sg_dips":
                return "wait_t2" if br == "SG" else "buy_t1"
            return "buy_t1"
        else:
            if mode in ("all_uncond", "sguspb_uncond", "rot_uncond"):
                return True
            if mode in ("all_dips", "sguspb_dips", "sg_dips"):
                return d1_oc < dip_th
            if mode == "all_bigdrop":
                return d1_oc <= d_th
            if mode in ("all_strong", "rot_strong"):
                return d1_oc >= str_th
            if mode == "adapt_dip_str":
                return (d1_oc < dip_th) if br in ("SG", "US", "PB") else (d1_oc >= str_th)
            return False

    return _fn


def eval_top1_branch_buckets(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all ~470 daily Top-1 L4.6 signals by branch x d1_oc bucket (T+1 vs T+2)."""
    b = ctx["b"]
    px = b["px"]
    dates = px["dates"]
    T = int(px["T"])

    rows = []
    for et in sorted(qd.keys()):
        ed = str(dates[et])
        if "2024-09-24" <= ed <= "2024-10-10":
            continue
        for c in qd[et]:
            if float(c["score"]) >= 95.0 and -2.0 <= float(c["gap_pct"]) <= 4.5:
                sd = str(dates[int(c["sig_t"])])
                if "2024-09-24" <= sd <= "2024-10-10":
                    continue
                m = int(c["m"])
                et2 = et + 1
                d1_oc = float(px["ac_ff"][et, m] / px["ao"][et, m] - 1.0) if (px["ht"][et, m] and px["ao"][et, m] > 0) else np.nan
                buy2 = (et2 < T - 1) and bool(px["ht"][et2, m]) and bool(px["buyable_open"][et2, m]) and np.isfinite(px["ao"][et2, m]) and (px["ao"][et2, m] > 0)
                gap2 = (float(px["ao"][et2, m]) / float(px["pac"][et2, m]) - 1.0) * 100.0 if (buy2 and px["pac"][et2, m] > 0) else np.nan
                rows.append({
                    "sd": sd, "ed": ed, "et": et, "et2": min(et2, T - 1), "m": m,
                    "hd": int(c["hold_days"]), "hd_sc": max(1, int(c["hold_days"]) - 1),
                    "br": str(c["branch"]), "code": str(c["code"]), "name": str(c["name"]),
                    "d1_oc": d1_oc, "buy2": buy2, "gap2": gap2,
                })
                break

    dft = pd.DataFrame(rows)
    r1, h1, _ = eval_single_signal_l43(
        px, b["ma5"], b["ctx43"], b["max_sc"],
        dft["et"].to_numpy(np.int32), dft["m"].to_numpy(np.int32), dft["hd"].to_numpy(np.int16), E0_EXIT, 30.0,
    )
    r2, h2, _ = eval_single_signal_l43(
        px, b["ma5"], b["ctx43"], b["max_sc"],
        dft["et2"].to_numpy(np.int32), dft["m"].to_numpy(np.int32), dft["hd"].to_numpy(np.int16), E0_EXIT, 30.0,
    )
    r2_sc, h2_sc, _ = eval_single_signal_l43(
        px, b["ma5"], b["ctx43"], b["max_sc"],
        dft["et2"].to_numpy(np.int32), dft["m"].to_numpy(np.int32), dft["hd_sc"].to_numpy(np.int16), E0_EXIT, 30.0,
    )

    dft["r1"] = r1
    dft["h1"] = h1
    dft["r2"] = np.where(dft["buy2"], r2, np.nan)
    dft["h2"] = np.where(dft["buy2"], h2, np.nan)
    dft["r2_sc"] = np.where(dft["buy2"], r2_sc, np.nan)
    dft["d1_bucket"] = np.where(
        dft["d1_oc"] >= 0.0, "d1_green(>=0%)",
        np.where(dft["d1_oc"] > -0.04, "d1_mild_red(-4%~0%)", "d1_big_drop(<=-4%)"),
    )

    def _agg_slice(sub: pd.DataFrame, br_lbl: str, bk_lbl: str) -> dict[str, Any]:
        n = int(len(sub))
        if n == 0:
            return {"section": "SIGNAL_BUCKET", "id": f"{br_lbl}__{bk_lbl}", "branch": br_lbl, "d1_bucket": bk_lbl, "n_signals": 0}
        b2 = sub["buy2"].to_numpy(bool)
        nb2 = int(b2.sum())
        r1_v = sub["r1"].to_numpy(np.float64)
        r1_b2 = r1_v[b2]
        r2_b2 = sub.loc[b2, "r2"].to_numpy(np.float64)
        r2_sc_b2 = sub.loc[b2, "r2_sc"].to_numpy(np.float64)
        ok_b2 = np.isfinite(r1_b2) & np.isfinite(r2_b2)
        t1_all = float(np.nanmean(r1_v) * 100.0)
        t1_b2_m = float(np.mean(r1_b2[ok_b2]) * 100.0) if ok_b2.any() else np.nan
        t2_b2_m = float(np.mean(r2_b2[ok_b2]) * 100.0) if ok_b2.any() else np.nan
        t2_sc_m = float(np.mean(r2_sc_b2[ok_b2]) * 100.0) if ok_b2.any() else np.nan
        return {
            "section": "SIGNAL_BUCKET",
            "id": f"{br_lbl}__{bk_lbl}",
            "branch": br_lbl,
            "d1_bucket": bk_lbl,
            "n_signals": n,
            "n_t2_buyable": nb2,
            "t2_unbuyable_n": n - nb2,
            "t1_all_mean_pct": round(t1_all, 2),
            "t1_all_wr_pct": round(float(np.nanmean(r1_v > 0) * 100.0), 1),
            "t1_on_t2buy_mean_pct": round(t1_b2_m, 2),
            "t2_mean_pct": round(t2_b2_m, 2),
            "t2_wr_pct": round(float(np.mean(r2_b2[ok_b2] > 0) * 100.0), 1) if ok_b2.any() else np.nan,
            "t2_minus_t1_pp": round(t2_b2_m - t1_b2_m, 2) if ok_b2.any() else np.nan,
            "t2_same_clock_mean_pct": round(t2_sc_m, 2),
            "t2_same_clock_minus_t1_pp": round(t2_sc_m - t1_b2_m, 2) if ok_b2.any() else np.nan,
            "t1_avg_hold": round(float(np.mean(sub["h1"])), 1),
            "t2_avg_hold": round(float(np.nanmean(sub.loc[b2, "h2"])), 1) if ok_b2.any() else np.nan,
            "d1_oc_mean_pct": round(float(np.nanmean(sub["d1_oc"]) * 100.0), 2),
            "t2_gap_mean_pct": round(float(np.nanmean(sub["gap2"])), 2) if nb2 else np.nan,
        }

    bucket_rows: list[dict[str, Any]] = []
    buckets_ord = ["d1_green(>=0%)", "d1_mild_red(-4%~0%)", "d1_big_drop(<=-4%)"]
    for br_v in ("POL", "SG", "US", "PB", "ROT"):
        sub_br = dft[dft["br"] == br_v]
        for bk_v in buckets_ord:
            bucket_rows.append(_agg_slice(sub_br[sub_br["d1_bucket"] == bk_v], br_v, bk_v))
        bucket_rows.append(_agg_slice(sub_br, br_v, "ALL"))
    for bk_v in buckets_ord:
        bucket_rows.append(_agg_slice(dft[dft["d1_bucket"] == bk_v], "ALL", bk_v))
    bucket_rows.append(_agg_slice(dft, "ALL", "ALL"))

    # Find notable big-drop examples (e.g., 杰普特)
    bd_examples = dft[dft["d1_bucket"] == "d1_big_drop(<=-4%)"].sort_values("d1_oc").head(8)
    ex_list = [
        {
            "signal_date": r.sd, "entry_date": r.ed, "branch": r.br, "code": r.code, "name": r.name,
            "d1_oc_pct": round(r.d1_oc * 100.0, 2),
            "t1_ret_pct": round(r.r1 * 100.0, 2), "t2_ret_pct": round(r.r2 * 100.0, 2) if np.isfinite(r.r2) else None,
        }
        for r in bd_examples.itertuples(index=False)
    ]
    return bucket_rows, {"total_top1_days": int(len(dft)), "big_drop_examples": ex_list}


def run_part2_suite(ctx: dict[str, Any], worlds: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.time()
    b, rmaps = ctx["b"], ctx["rmaps"]
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]

    sc_b, tr_b, tk_b, br_b, hd_b = apply_final_scheme(ctx, sp_champ)
    qd_b = build_l45_queue(b, sc_b, tr_b, tk_b, sp_champ, rmaps, VLT_HI, hd_arr=hd_b, br_arr=br_b)

    bucket_rows, bucket_meta = eval_top1_branch_buckets(ctx, qd_b)
    print(f"\n=== [Part 2A: {bucket_meta['total_top1_days']} Daily Top-1 Signals (Branch x d1_oc Bucket)] ===")
    for r in bucket_rows:
        if r["d1_bucket"] == "ALL" or r["branch"] == "ALL":
            print(f"  {r['branch']:4s} | {r['d1_bucket']:20s} | n={r['n_signals']:3d} (b2={r['n_t2_buyable']:3d}) | T+1={r['t1_on_t2buy_mean_pct']:+5.2f}% vs T+2={r['t2_mean_pct']:+5.2f}% (diff={r['t2_minus_t1_pp']:+5.2f}pp, wr {r['t1_all_wr_pct']:.1f}%->{r['t2_wr_pct']:.1f}%)")

    sim_specs = build_t2_sim_specs()
    sim_rows: list[dict[str, Any]] = []
    print(f"\n=== [Part 2B: {len(sim_specs)} Single-Slot T+2 Delayed-Entry Rules] ===")
    for rid, rspec in sim_specs.items():
        rfn = make_t2_rule_fn(rspec)
        r30 = run_pol_t2_sim(ctx, qd_b, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, None, rfn)
        r120 = run_pol_t2_sim(ctx, qd_b, IS_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5, None, rfn)
        mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
        sim_rows.append({
            "section": "SIM_RULE", "id": rid, "label": rspec["label"],
            "full_30_mult": mf["mult"], "full_120_mult": m120_f["mult"],
            "full_ex3": mf["ex3_mult"], "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"],
            "full_n": mf["n"], "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_util_pct": mf["util_pct"], "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"],
            "vlt_n": mvl["n"], "vlt_wr_pct": mvl["wr_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
        })
        print(
            f"  {rid:28s} | FULL={mf['mult']:6.2f}x(120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+5.1f}%) | n={mf['n']:2d} util={mf['util_pct']:4.1f}%"
        )

    # Paired CRN MC50 across all Part 2 single-slot rules
    n_mc = len(worlds)
    print(f"\n=== [Part 2 MC{n_mc}: Paired CRN across T+2 Rules] ===")
    mc_store: dict[str, dict[str, list[float]]] = {rid: {"full": [], "vlt": [], "mdd": []} for rid in sim_specs}
    t_mc = time.time()
    for it, w_item in enumerate(worlds):
        world, scm_bd, brm_b, rcm_b, trm_b, hdm_b, thm, t2_jit = (
            w_item["world"], w_item["scm_bd"], w_item["brm_b"], w_item["rcm_b"],
            w_item["trm_b"], w_item["hdm_b"], w_item["thm"], w_item["t2_jit"],
        )
        sp_m, _ = perturb_final_spec(sp_champ, world)
        scm, tier_m, tk_m, brm_m, hdm_m = apply_final_scheme(ctx, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
        qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
        for rid, rspec in sim_specs.items():
            rfn_m = make_t2_rule_fn(rspec, t2_jit["dip_th"], t2_jit["str_th"], t2_jit["drop_th"])
            rm = run_pol_t2_sim(ctx, qm, IS_LO, VLT_HI, 30.0, thm, True, -2.0, 4.5 * world["g_sc"], None, rfn_m)
            mf_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv_m = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[rid]["full"].append(mf_m["mult"])
            mc_store[rid]["vlt"].append(mv_m["mult"])
            mc_store[rid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  Part 2 MC{n_mc} progress: {it+1}/{n_mc} ({time.time()-t_mc:.1f}s)")

    b_af, b_av = np.array(mc_store["T1_BASE"]["full"]), np.array(mc_store["T1_BASE"]["vlt"])
    for row in sim_rows:
        rid = row["id"]
        af, av, am = np.array(mc_store[rid]["full"]), np.array(mc_store[rid]["vlt"]), np.array(mc_store[rid]["mdd"])
        row["mc50_full_med"] = round(float(np.median(af)), 2)
        row["mc50_vlt_med"] = round(float(np.median(av)), 2)
        row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
        row["mc50_beat_l46_pct"] = round(float((af > b_af).mean() * 100.0), 1)
        row["mc50_vlt_beat_l46_pct"] = round(float((av > b_av).mean() * 100.0), 1)

    combined = pd.concat([pd.DataFrame(bucket_rows), pd.DataFrame(sim_rows)], ignore_index=True, sort=False)
    combined.to_csv(OUT_DIR / "t2_branch_entry.csv", index=False)
    return {"signal_buckets": bucket_rows, "bucket_meta": bucket_meta, "sim_rules": sim_rows, "elapsed_sec": round(time.time() - t0, 1)}

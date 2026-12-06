#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_rot_experiments.py — Final rigorous 5Y backtest, MC50, unlocked winners & 2024-12-31 trunc parity."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = THIS_DIR.parent / "l46_final_synthesis_audit_20261204"
CACHE_DIR = THIS_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
for _p in (str(THIS_DIR), str(FINAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_final_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_final_context, build_l45_queue, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from l46_final_schemes import apply_final_scheme, perturb_final_spec, sample_mc_world  # noqa: E402
from rot_audit_helpers import (  # noqa: E402
    audit_ast_compliance_local, extract_unlocked_winners, rot_vs_nonrot_stats,
    verify_trades_raw_strict, verify_truncation_parity_all,
)
from rot_sim_engine import (  # noqa: E402
    BASE_T10_SPEC, apply_rot_variant, get_rot_variants, run_rot_variant_sim,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _qd_override_rot_hold(qd_base: dict[int, list[dict[str, Any]]], rot_hold: int) -> dict[int, list[dict[str, Any]]]:
    """Return a copy of queue where only ROT candidates have hold_days overridden."""
    out: dict[int, list[dict[str, Any]]] = {}
    for et, lst in qd_base.items():
        out[et] = [
            ({**c, "hold_days": rot_hold} if c["branch"] == "ROT" else c)
            for c in lst
        ]
    return out


def _verify_r4_source_drop_parity(ctx: dict[str, Any], r4_trades: pd.DataFrame) -> bool:
    """Confirm dropping ROT at source (sc_rot=-1e9) matches post-score ROT drop."""
    b, rmaps = ctx["b"], ctx["rmaps"]
    sc_s, hd_s, br_s, rc_s, tr_s = score_l41_scheme(b["feat"], b["extras"], {**B1_SPEC, "rot_off": -1e9})
    sc_f, tr_f, tk_f, br_f, hd_f = apply_final_scheme(ctx, BASE_T10_SPEC, sc_s, br_s, rc_s, tr_s, hd_s)
    sc_f = np.where(br_f == "ROT", np.float64(-1e9), sc_f)
    qd_s = build_l45_queue(b, sc_f, tr_f, tk_f, BASE_T10_SPEC, rmaps, VLT_HI, hd_arr=hd_f, br_arr=br_f)
    rs = run_rot_variant_sim(b["px"], qd_s, {"mode": "drop_all"}, np.zeros(b["px"]["T"], dtype=bool), BASE_T10_SPEC["exit"], IS_LO, VLT_HI, 30.0, 95.0, 95.0, True, -2.0, 4.5)
    tr_src = rs["trades"]
    return bool(
        len(tr_src) == len(r4_trades)
        and (tr_src["code"].astype(str).to_numpy() == r4_trades["code"].astype(str).to_numpy()).all()
        and (tr_src["entry_date"].astype(str).to_numpy() == r4_trades["entry_date"].astype(str).to_numpy()).all()
        and float(np.max(np.abs(tr_src["ret"].to_numpy(float) - r4_trades["ret"].to_numpy(float)))) < 1e-12
    )


def main() -> None:
    t0 = time.time()
    variants = get_rot_variants()
    ctx = build_final_context(VLT_HI, "full")
    b, rmaps = ctx["b"], ctx["rmaps"]
    px = b["px"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    base_applied = apply_final_scheme(ctx, BASE_T10_SPEC)
    qd_cache: dict[str, dict[int, list[dict[str, Any]]]] = {}
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    full_trades: dict[str, pd.DataFrame] = {}

    print(f"=== [L4.6 T10_Lean4_Spread ROT Shorten & Yield Backtest ({len(variants)} Variants)] ===")
    for vid, vspec in variants.items():
        ap = apply_rot_variant(ctx, BASE_T10_SPEC, vspec, base_applied=base_applied)
        mode = str(vspec["mode"])
        if mode in ("base", "stag_cut", "yield_next", "yield_same"):
            if "BASE" not in qd_cache:
                qd_cache["BASE"] = build_l45_queue(
                    b, ap["sc"], ap["tier"], ap["top_k"], BASE_T10_SPEC, rmaps, VLT_HI,
                    hd_arr=ap["hd"], br_arr=ap["br"],
                )
            qd = qd_cache["BASE"]
        elif mode == "hold":
            qd = _qd_override_rot_hold(qd_cache["BASE"], int(vspec["rot_hold"]))
        else:
            qd = build_l45_queue(
                b, ap["sc"], ap["tier"], ap["top_k"], BASE_T10_SPEC, rmaps, VLT_HI,
                hd_arr=ap["hd"], br_arr=ap["br"],
            )

        ex_cfg = BASE_T10_SPEC["exit"]
        yt = ap["yield_thr"]
        r30 = run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, IS_LO, VLT_HI, 30.0, 95.0, yt, True, -2.0, 4.5)
        r30_in = run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, IS_LO, VLT_HI, 30.0, 95.0, yt, False, -2.0, 4.5)
        r80 = run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, IS_LO, VLT_HI, 80.0, 95.0, yt, True, -2.0, 4.5)
        r120 = run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, IS_LO, VLT_HI, 120.0, 95.0, yt, True, -2.0, 4.5)
        assert r30["n_code6_ties"] == 0, f"{vid} code6 ties"

        raw_aud = verify_trades_raw_strict(r30["trades"], 30.0, allow_same_day_swap=(mode == "yield_same"))
        mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        mi_in = slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m3y = slice_d15_metrics(run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, "2024-01-01", VLT_HI, 30.0, 95.0, yt, True, -2.0, 4.5), "2024-01-01", VLT_HI, True)
        m1y = slice_d15_metrics(run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, "2025-12-03", VLT_HI, 30.0, 95.0, yt, True, -2.0, 4.5), "2025-12-03", VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)
        anc_m = [slice_d15_metrics(run_rot_variant_sim(px, qd, vspec, ap["np_flag"], ex_cfg, sd, VLT_HI, 30.0, 95.0, yt, True, -2.0, 4.5), sd, VLT_HI, True)["mult"] for sd in ANCHORS_12]

        br_full = rot_vs_nonrot_stats(r30["trades"], IS_LO, VLT_HI, True)
        br_vlt = rot_vs_nonrot_stats(r30["trades"], VLT_LO, VLT_HI, True)
        ex_rsn = r30["trades"]["exit_reason"].value_counts().to_dict() if not r30["trades"].empty else {}

        full_trades[vid] = r30["trades"]
        r30["trades"].to_csv(CACHE_DIR / f"trades_{vid}.csv", index=False)

        row = {
            "eid": vid, "label": vspec["label"], "mode": mode,
            "full_30_mult": mf["mult"], "full_incl924_mult": mi_in["mult"],
            "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "full_n": mf["n"], "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_util_pct": mf["util_pct"],
            "rot_n": br_full["rot_n"], "rot_wr_pct": br_full["rot_wr_pct"],
            "rot_mean_pct": br_full["rot_mean_pct"], "rot_avg_hold": br_full["rot_hold"],
            "nonrot_n": br_full["nonrot_n"], "nonrot_wr_pct": br_full["nonrot_wr_pct"],
            "nonrot_mean_pct": br_full["nonrot_mean_pct"], "nonrot_avg_hold": br_full["nonrot_hold"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"],
            "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "vlt_n": mvl["n"], "vlt_wr_pct": mvl["wr_pct"], "vlt_pnl_ratio": mvl["pnl_ratio"],
            "vlt_rot_n": br_vlt["rot_n"], "vlt_nonrot_n": br_vlt["nonrot_n"],
            "rec3y_mult": m3y["mult"], "rec1y_mult": m1y["mult"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4), "anc12_min": round(float(np.min(anc_m)), 4),
            "same_day_swaps": raw_aud["same_day_swaps"],
        }
        rows.append(row)
        details[vid] = {
            "spec": vspec, "full": mf, "is": mi, "val": mv, "vlt": mvl,
            "full_120": m120_f, "vlt_120": m120_v, "br_full": br_full, "br_vlt": br_vlt,
            "exit_reasons": ex_rsn, "raw_audit": raw_aud,
        }
        print(
            f"  {vid:26s} | FULL={mf['mult']:6.2f}x(120b={m120_f['mult']:6.2f}x,ex3={mf['ex3_mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+6.1f}%)"
            f" | N={mf['n']:2d}({br_full['rot_n']}R+{br_full['nonrot_n']}NR) WR={mf['wr_pct']:5.1f}% PR={mf['pnl_ratio']:4.2f}"
        )

    assert abs(details["E0_BASE"]["full"]["mult"] - 531.3366) < 0.05
    assert abs(details["E0_BASE"]["vlt"]["mult"] - 4.4755) < 0.01
    r4_src_ok = bool(_verify_r4_source_drop_parity(ctx, full_trades["R4_ROT_Drop"]))
    r5_eq_r4 = bool(
        len(full_trades["R4_ROT_Drop"]) == len(full_trades["R5_ROT_NoBull"])
        and (full_trades["R4_ROT_Drop"]["code"].astype(str).to_numpy() == full_trades["R5_ROT_NoBull"]["code"].astype(str).to_numpy()).all()
        and (full_trades["R4_ROT_Drop"]["entry_date"].astype(str).to_numpy() == full_trades["R5_ROT_NoBull"]["entry_date"].astype(str).to_numpy()).all()
    )
    print(f"\n[Parity Checks] R4 source-drop==post-drop: {r4_src_ok} | R5_ROT_NoBull==R4_ROT_Drop: {r5_eq_r4}")

    # MC50 paired CRN perturbation (10% date drop + +-10% T10 & variant params)
    print("\n=== [MC50 Paired Perturbation (+-10% Params & Thresholds + 10% Day Drop)] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {v: {"full": [], "vlt": [], "mdd": []} for v in variants}
    all_dates = np.unique(b["feat"]["ds"])
    t_mc = time.time()
    for it in range(50):
        world = sample_mc_world(rng, all_dates)
        m_stag = float(rng.uniform(0.9, 1.1))
        m_yret = float(rng.uniform(0.9, 1.1))
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
        thm = float(B1_SPEC["thr"]) + world["dt"]
        kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        sp_m, ex_m = perturb_final_spec(BASE_T10_SPEC, world)
        base_ap_m = apply_final_scheme(ctx, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
        qd_mc_base = build_l45_queue(
            b, base_ap_m[0], base_ap_m[1], base_ap_m[2], sp_m, rmaps, VLT_HI,
            thr=thm, hd_arr=base_ap_m[4], br_arr=base_ap_m[3], rc_arr=rcm_b,
        )
        max_g_m = 4.5 * world["g_sc"]

        for vid, vspec in variants.items():
            v_m = dict(vspec)
            if v_m["mode"] == "stag_cut":
                v_m["stag_ret"] = float(vspec["stag_ret"]) * m_stag
            elif v_m["mode"] in ("yield_next", "yield_same"):
                v_m["yield_max_ret"] = float(vspec["yield_max_ret"]) * m_yret
            ap_m = apply_rot_variant(ctx, sp_m, v_m, base_applied=base_ap_m, thr_base=thm, dt=world["dt"])
            mode = str(v_m["mode"])
            if mode in ("base", "stag_cut", "yield_next", "yield_same"):
                qd_m = qd_mc_base
            elif mode == "hold":
                qd_m = _qd_override_rot_hold(qd_mc_base, int(v_m["rot_hold"]))
            else:
                qd_m = build_l45_queue(
                    b, ap_m["sc"], ap_m["tier"], ap_m["top_k"], sp_m, rmaps, VLT_HI,
                    thr=thm, hd_arr=ap_m["hd"], br_arr=ap_m["br"], rc_arr=rcm_b,
                )
            rm = run_rot_variant_sim(
                px, qd_m, v_m, ap_m["np_flag"], ex_m, IS_LO, VLT_HI, 30.0, thm, ap_m["yield_thr"], True, -2.0, max_g_m,
            )
            mf_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv_m = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[vid]["full"].append(mf_m["mult"])
            mc_store[vid]["vlt"].append(mv_m["mult"])
            mc_store[vid]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  MC50 progress: {it+1}/50 ({time.time()-t_mc:.1f}s)")

    base_af = np.array(mc_store["E0_BASE"]["full"])
    base_av = np.array(mc_store["E0_BASE"]["vlt"])
    mc_summary: dict[str, Any] = {}
    for row in rows:
        vid = row["eid"]
        af = np.array(mc_store[vid]["full"])
        av = np.array(mc_store[vid]["vlt"])
        am = np.array(mc_store[vid]["mdd"])
        f_med, v_med = float(np.median(af)), float(np.median(av))
        beat_f = round(float((af > base_af).mean() * 100.0), 1)
        beat_v = round(float((av > base_av).mean() * 100.0), 1)
        mc_s = {
            "mc50_full_med": round(f_med, 2),
            "mc50_ret_pct": round(f_med / max(row["full_30_mult"], 1e-6) * 100.0, 1),
            "mc50_vlt_med": round(v_med, 2),
            "mc50_worst_mdd": round(float(np.min(am)), 2),
            "mc50_beat_l46_pct": beat_f,
            "mc50_vlt_beat_l46_pct": beat_v,
            "mc50_vlt_beat_c300_pct": round(float((av > c3_vlt_mult).mean() * 100.0), 1),
        }
        mc_summary[vid] = mc_s
        row.update(mc_s)
        print(
            f"  MC50 {vid:26s}: med={f_med:6.2f}x ({mc_s['mc50_ret_pct']:4.1f}%) | VLT_med={v_med:4.2f}x"
            f" | worst_mdd={mc_s['mc50_worst_mdd']:6.2f}% | Beat_L4.6={beat_f:5.1f}% (VLT {beat_v:5.1f}%)"
        )

    unlocked_df = extract_unlocked_winners(full_trades, "E0_BASE")
    unlocked_df.to_csv(THIS_DIR / "unlocked_winners.csv", index=False)

    # Free full context before loading 2024-12-31 truncated context
    del ctx, b, rmaps, base_applied, qd_cache
    gc.collect()

    print("\n=== [2024-12-31 Physical Truncation Parity Check] ===")
    trunc_parity = verify_truncation_parity_all(variants, full_trades)
    all_exact = all(v["exact_match"] for v in trunc_parity.values())
    max_diff = max(v["max_ret_diff"] for v in trunc_parity.values())
    print(f"  all_exact={all_exact} | max_ret_diff={max_diff}")
    for vid, tv in trunc_parity.items():
        print(f"    {vid:26s}: n_tr={tv['n_trunc']:2d} n_full={tv['n_full']:2d} match={tv['exact_match']} diff={tv['max_ret_diff']}")
    assert all_exact and max_diff == 0.0, f"Truncation parity failed: {trunc_parity}"

    ast_aud = audit_ast_compliance_local()
    df_out = pd.DataFrame(rows)
    df_out.to_csv(THIS_DIR / "rot_variants.csv", index=False)

    summary = {
        "baseline": "T10_Lean4_Spread",
        "csi300_vlt_mult": c3_vlt_mult,
        "r4_source_drop_parity": r4_src_ok,
        "r5_nobull_identical_to_r4_drop": r5_eq_r4,
        "variants": details,
        "mc50": mc_summary,
        "truncation_parity_all_exact": all_exact,
        "truncation_parity_max_ret_diff": float(max_diff),
        "truncation_parity_by_variant": trunc_parity,
        "ast_audit": ast_aud,
        "unlocked_winners_summary": (
            unlocked_df.groupby(["variant", "period", "status"]).size().to_dict()
            if not unlocked_df.empty else {}
        ),
        "runtime_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
    }
    # Convert tuple keys in unlocked_winners_summary to strings for JSON
    summary["unlocked_winners_summary"] = {
        "|".join(k): int(v) for k, v in summary["unlocked_winners_summary"].items()
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[DONE] Saved rot_variants.csv, unlocked_winners.csv, summary.json in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

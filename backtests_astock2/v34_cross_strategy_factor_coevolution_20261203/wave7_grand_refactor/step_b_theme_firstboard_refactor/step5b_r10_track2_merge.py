#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5b_r10_track2_merge.py — Single Blind R10 VAULT Unboxing & 5-Gate Synergy Evaluation vs V3.4 (P1=158.43x)."""
from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from _w7b_common import ANCHORS, CACHE_DIR, FULL_START, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W7B_DIR, rss_mb
from _w7b_metrics import compute_metrics_slice
from _w7b_merge_helper import W5_CACHE, build_p1_v3_queues, build_w7b_swing_queue, load_p1_base, run_w7b_merged_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_V3_TH = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}


def _eval_merged_cand(
    name: str, p1: dict[str, Any], w_df: pd.DataFrame | None, out_a1: pd.DataFrame | None,
    wl_tag: str | None, arb_mode: str, arb_params: dict[str, Any], fl: int, wt: float, ecfg: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    v3_0 = build_p1_v3_queues(p1, BASE_V3_TH)
    th0 = BASE_V3_TH if wl_tag is None else {**BASE_V3_TH, "W7B": wt}
    fams = ("S1", "S2", "S3", "S4") if wl_tag is None else ("S1", "S2", "S3", "S4", "W7B")
    qw0 = None if wl_tag is None else build_w7b_swing_queue(w_df, out_a1, p1["hub"], f"scA_{wl_tag}_10", f"tieA_{wl_tag}_10", wt - 3.0, "MODE_A")

    r30 = run_w7b_merged_sim(p1, v3_0, qw0, fams, FULL_START, VLT_HI, 30.0, th0, 15, ecfg, arb_mode, arb_params, fl)
    r50 = run_w7b_merged_sim(p1, v3_0, qw0, fams, FULL_START, VLT_HI, 50.0, th0, 15, ecfg, arb_mode, arb_params, fl)
    r120 = run_w7b_merged_sim(p1, v3_0, qw0, fams, FULL_START, VLT_HI, 120.0, th0, 15, ecfg, arb_mode, arb_params, fl)

    tr = r30["trades"].copy()
    same_day_swaps = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
    assert same_day_swaps == 0, f"Same-day swap violation in {name}: {same_day_swaps}"

    m30 = compute_metrics_slice(r30, FULL_START, VLT_HI)
    m50 = compute_metrics_slice(r50, FULL_START, VLT_HI)
    m120 = compute_metrics_slice(r120, FULL_START, VLT_HI)
    m_is = compute_metrics_slice(r30, FULL_START, IS_HI)
    m_val = compute_metrics_slice(r30, VAL_LO, VAL_HI, exclude_924=True)
    m_vlt = compute_metrics_slice(r30, VLT_LO, VLT_HI)
    yearly = {str(y): compute_metrics_slice(r30, f"{y}-01-01", f"{y}-12-31") for y in range(2021, 2027)}

    anchors = {}
    for ad in ANCHORS:
        ra = run_w7b_merged_sim(p1, v3_0, qw0, fams, ad, VLT_HI, 30.0, th0, 15, ecfg, arb_mode, arb_params, fl)
        ma = compute_metrics_slice(ra, ad, VLT_HI)
        if ad == "2025-07-01":
            ra120 = run_w7b_merged_sim(p1, v3_0, qw0, fams, ad, VLT_HI, 120.0, th0, 15, ecfg, arb_mode, arb_params, fl)
            ma["bps120_mult"] = compute_metrics_slice(ra120, ad, VLT_HI)["mult"]
        anchors[ad] = ma

    wps = ("10",) if wl_tag is None else ("08", "10", "12")
    grid = []
    for wp in wps:
        qwg = None if wl_tag is None else build_w7b_swing_queue(w_df, out_a1, p1["hub"], f"scA_{wl_tag}_{wp}", f"tieA_{wl_tag}_{wp}", wt - 3.0, "MODE_A")
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th_g = {k: v + off for k, v in th0.items()}
            qg = build_p1_v3_queues(p1, th_g)
            ap_g = {k: (v + off if k in ("w7b_s2_ov", "w7b_s3_ov") else v) for k, v in arb_params.items()}
            rg = run_w7b_merged_sim(p1, qg, qwg, fams, FULL_START, VLT_HI, 30.0, th_g, 15, ecfg, arb_mode, ap_g, fl)
            rg_v = run_w7b_merged_sim(p1, qg, qwg, fams, VLT_LO, VLT_HI, 30.0, th_g, 15, ecfg, arb_mode, ap_g, fl)
            mg = compute_metrics_slice(rg, FULL_START, VLT_HI)
            grid.append({
                "w_pol": wp, "off": off, "full": mg["mult"], "ex3": mg["ex3_mult"], "mdd": mg["mdd_pct"],
                "is": compute_metrics_slice(rg, FULL_START, IS_HI)["mult"],
                "val_ex924": compute_metrics_slice(rg, VAL_LO, VAL_HI, exclude_924=True)["mult"],
                "vault_cont": compute_metrics_slice(rg, VLT_LO, VLT_HI)["mult"],
                "vlt_rst": compute_metrics_slice(rg_v, VLT_LO, VLT_HI)["mult"],
            })

    summary = {
        "name": name, "arb_mode": arb_mode, "fl": fl, "wt": wt,
        "mult_1202": m30["mult"], "full_ex3": m30["ex3_mult"], "full_mdd": m30["mdd_pct"],
        "full_calmar": m30["calmar"], "full_sharpe": m30["sharpe"], "full_wr": m30["wr_pct"],
        "full_plr": m30["plr"], "full_n": m30["n"], "util_pct": m30["util_pct"],
        "csi300_ex_pp": m30["csi300_ex_pp"],
        "mult_50bps": m50["mult"], "mult_120bps": m120["mult"],
        "is_mult": m_is["mult"], "val_ex924": m_val["mult"],
        "vault_cont": m_vlt["mult"], "vault_cont_ex3": m_vlt["ex3_mult"],
        "same_day_swaps": same_day_swaps,
        "strat_counts": {str(k): int(v) for k, v in tr["strat"].value_counts().to_dict().items()},
        "w7b_stats": {
            "n": int((tr["strat"] == "W7B").sum()),
            "wr_pct": round(float((tr.loc[tr["strat"] == "W7B", "ret"] > 0).mean() * 100.0), 2) if (tr["strat"] == "W7B").any() else 0.0,
            "mean_pct": round(float(tr.loc[tr["strat"] == "W7B", "ret_pct"].mean()), 2) if (tr["strat"] == "W7B").any() else 0.0,
        },
        "yearly": yearly, "anchors": anchors,
        "all4_n": len(grid),
        "all4_med": round(float(np.median([g["full"] for g in grid])), 4),
        "all4_min": round(min(g["full"] for g in grid), 4),
        "all4_max": round(max(g["full"] for g in grid), 4),
        "all4_worst_mdd": round(min(g["mdd"] for g in grid), 2),
        "all4_vlt_rst_min": round(min(g["vlt_rst"] for g in grid), 4),
        "grid": grid,
    }
    return summary, tr


def main() -> None:
    locked = json.loads((W7B_DIR / "r9_locked_params.json").read_text(encoding="utf-8"))
    w_df = pd.read_parquet(CACHE_DIR / "w7b_t2_slim.parquet")
    out_a1 = pd.read_parquet(CACHE_DIR / "w7b_t2_out.parquet")
    req_tks = sorted(set(w_df["ticker"].astype(str)))

    p1 = load_p1_base("2026-12-02", req_w7b_tickers=req_tks, include_vault=True)
    p1_sum, tr_p1 = _eval_merged_cand("P1_V34_Base", p1, None, None, None, "IDLE_FILL", {}, 0, 999.0, {"mode": "FIXED", "h": 1})
    assert abs(p1_sum["mult_1202"] - 158.4283) < 1e-2, f"P1 drift: {p1_sum['mult_1202']}"
    assert abs(p1_sum["anchors"]["2025-07-01"]["mult"] - 13.1591) < 1e-2, f"P1 VLT07 drift: {p1_sum['anchors']['2025-07-01']}"
    tr_p1.to_csv(W7B_DIR / "trades_p1_base.csv", index=False)

    cands_cfg = [
        ("P1_Plus_W7B_L06_IDLE_H1_fl6", "L06", "IDLE_FILL", {}, 6, 68.5, {"mode": "FIXED", "h": 1, "ext_zt": True}),
        ("P1_Plus_W7B_L06_JOINT_S3_fl5", "L06", "JOINT_S3_W7B", dict(locked["track2_merged_joint_s3"]["arb_params"]), 5, 68.0, {"mode": "FIXED", "h": 1, "ext_zt": True}),
        ("P1_Plus_W7B_L06_DYN_S23_fl5", "L06", "DYN_COMP_S23", {"s2_cap": 92.8, "w7b_s2_ov": 68.5, "s3_cap": 120.5, "w7b_s3_ov": 69.5}, 5, 68.5, {"mode": "FIXED", "h": 1, "ext_zt": True}),
        ("P1_Plus_W7B_L00_IDLE_H1_fl6", "L00", "IDLE_FILL", {}, 6, 68.0, {"mode": "FIXED", "h": 1, "ext_zt": True}),
    ]

    results = [p1_sum]
    trades_map = {"P1_V34_Base": tr_p1}
    for nm, wl_tag, am, ap, fl, wt, ecfg in cands_cfg:
        sm, tr = _eval_merged_cand(nm, p1, w_df, out_a1, wl_tag, am, ap, fl, wt, ecfg)
        results.append(sm)
        trades_map[nm] = tr

    # Grade all 5 gates vs P1_V34_Base
    grid_rows = []
    print("\n=== TRACK 2 BLIND R10 VAULT VERDICT VS V3.4 (P1=158.43x, ex3=21.06x, 120bps=74.04x, VLT07=13.16x) ===", flush=True)
    for sm in results:
        g1 = (sm["mult_1202"] > p1_sum["mult_1202"] + 1e-4) and (sm["full_ex3"] > p1_sum["full_ex3"] + 1e-4) and (sm["mult_120bps"] > p1_sum["mult_120bps"] + 1e-4)
        a_beat = sum(1 for ad in ANCHORS if sm["anchors"][ad]["mult"] > p1_sum["anchors"][ad]["mult"] + 1e-4)
        a_mdd = sum(1 for ad in ANCHORS if sm["anchors"][ad]["mdd_pct"] >= p1_sum["anchors"][ad]["mdd_pct"] - 0.01)
        g2 = (a_beat >= 5) and (a_mdd == 6)
        g3 = (sm["all4_med"] >= p1_sum["all4_med"] - 1e-4) and (sm["all4_min"] >= 40.0)
        g4 = (sm["same_day_swaps"] == 0)
        passed = bool(g1 and g2 and g3 and g4)
        sm["gates"] = {
            "G1_full": g1, "G2_anc": g2, "G2_beat_cnt": a_beat, "G2_mdd_ok_cnt": a_mdd,
            "G3_all4": g3, "G4_noswap": g4, "PASS_1234": passed,
        }
        v07 = sm["anchors"]["2025-07-01"]
        print(f"  {sm['name']:29s} | 1202={sm['mult_1202']:6.2f}x ex3={sm['full_ex3']:5.2f}x 120bp={sm['mult_120bps']:6.2f}x mdd={sm['full_mdd']}% | VLT={sm['vault_cont']:4.2f}x VLT07={v07['mult']:5.2f}x | anc={a_beat}/6(mdd{a_mdd}/6) | all4(med={sm['all4_med']:6.2f},min={sm['all4_min']:5.2f}) | G1={g1} G2={g2} G3={g3} -> {'PASS' if passed else 'NO_GO'}", flush=True)
        grid_rows.append({
            "name": sm["name"], "mult_1202": sm["mult_1202"], "full_ex3": sm["full_ex3"], "mult_120bps": sm["mult_120bps"],
            "full_mdd": sm["full_mdd"], "is_mult": sm["is_mult"], "val_ex924": sm["val_ex924"], "vault_cont": sm["vault_cont"],
            "anc_0501": sm["anchors"]["2025-05-01"]["mult"], "anc_0601": sm["anchors"]["2025-06-01"]["mult"],
            "anc_0615": sm["anchors"]["2025-06-15"]["mult"], "anc_0701": sm["anchors"]["2025-07-01"]["mult"],
            "anc_0715": sm["anchors"]["2025-07-15"]["mult"], "anc_0801": sm["anchors"]["2025-08-01"]["mult"],
            "anc_beat_cnt": a_beat, "anc_mdd_ok_cnt": a_mdd,
            "all4_med": sm["all4_med"], "all4_min": sm["all4_min"], "all4_worst_mdd": sm["all4_worst_mdd"],
            "G1": g1, "G2": g2, "G3": g3, "G4": g4, "VERDICT": "PASS" if passed else "NO_GO",
        })

    pd.DataFrame(grid_rows).to_csv(W7B_DIR / "merged_candidates_grid.csv", index=False)

    # Pick best merged candidate (PASS preferred, else highest mult_1202 among W7B candidates)
    w7b_cands = [sm for sm in results if sm["name"] != "P1_V34_Base"]
    pass_cands = [sm for sm in w7b_cands if sm["gates"]["PASS_1234"]]
    best_merged = max(pass_cands or w7b_cands, key=lambda x: (x["gates"]["PASS_1234"], x["all4_min"] >= 40.0, x["mult_1202"]))
    trades_map[best_merged["name"]].to_csv(W7B_DIR / "trades_merged_best.csv", index=False)
    trades_map[best_merged["name"]].to_csv(W7B_DIR / "trades_best.csv", index=False)

    # Overlap check: Track 1 standalone vs P1_V34_Base & CM20
    tr_t1 = pd.read_csv(W7B_DIR / "trades_standalone_best.csv")
    p1_keys = set(zip(tr_p1["entry_date"].astype(str), tr_p1["code"].astype(str).str.zfill(6)))
    t1_keys = set(zip(tr_t1["entry_date"].astype(str), tr_t1["code"].astype(str).str.zfill(6)))
    ov_p1 = len(p1_keys & t1_keys)
    # Date-window overlap (entry_date..exit_date string range overlap with P1)
    p1_dates: set[str] = set()
    h_dates = p1["hub"]["dates"]
    for _, rw in tr_p1.iterrows():
        for d_idx in range(int(rw["ent_t"]), int(rw["ex_t"]) + 1):
            p1_dates.add(str(h_dates[d_idx]))
    t1_held_overlap = sum(
        1 for _, rw in tr_t1.iterrows()
        if any(str(d) in p1_dates for d in h_dates[(h_dates >= str(rw["entry_date"])) & (h_dates <= str(rw["exit_date"]))])
    )

    ov_cm20 = {}
    cm_pq = W5_CACHE / "w5_full_cm20.parquet"
    if cm_pq.exists():
        df_cm = pd.read_parquet(cm_pq)
        cm_keys = set(zip(df_cm["date"].astype(str), df_cm["ticker"].astype(str).str[:6]))
        ov_cm20 = {"cm20_signals": int(len(df_cm)), "exact_sig_code_overlap": int(len(cm_keys & set(zip(tr_t1["sig_date"].astype(str), tr_t1["code"].astype(str).str.zfill(6)))))}

    out_j = {
        "best_merged_name": best_merged["name"],
        "p1_ref": p1_sum,
        "candidates": results,
        "overlap_t1_vs_p1": {
            "t1_trades": int(len(tr_t1)), "p1_trades": int(len(tr_p1)),
            "exact_entry_code_overlap": ov_p1,
            "t1_trades_overlapping_p1_hold_window": int(t1_held_overlap),
        },
        "overlap_t1_vs_cm20": ov_cm20,
        "rss_mb": rss_mb(),
    }
    (W7B_DIR / "r10_track2_results.json").write_text(json.dumps(out_j, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TRACK 2 R10 DONE] BestMerged={best_merged['name']} ({best_merged['mult_1202']:.2f}x, PASS={best_merged['gates']['PASS_1234']}) | T1/P1 overlap={ov_p1}/{len(tr_t1)} exact, {t1_held_overlap}/{len(tr_t1)} window | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

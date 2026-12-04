#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3a_r10_unbox.py — R10 Single Blind-Box Vault Unboxing Across All Frozen Architectures.

Loads strictly after R9 lock (_cache/r9_frozen_architectures.json).
Evaluates full 2021..2026-12-02, ex3, 120bps, 6 anchors, 12 monthly 2025 anchors,
and 15-cell simultaneous `all` perturbation against P1_V34_Base (158.4283x).
"""
from __future__ import annotations

import gc
import gzip
import json
import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from w7c_common import (
    ANCHORS_12, ANCHORS_6, CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W7C_DIR,
    annotate_policy_flags, build_policy_amp_context, compute_csi300_excess, gcol, pwl, rss_mb,
)
from w7c_engine import build_ent_queue_from_df, extend_hub_for_tickers_lean, run_w7c_sim
import w3b_engine as eng
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import wave2b_engine as w2be
import wave2b_coev_harness as harn
import run_s2_wave2b_10rounds as rs2
import run_s4_wave2b_10rounds as rs4
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def load_full_lean():
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w7c_full_slim_t2.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w7c_full_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)

    w6b_cols = ["sig_date", "t1_date", "t2_date", "code6", "ticker", "name", "t1_eod_ok", "t1_buyable_open", "t2_buyable_open", "sc_w6b_B", "pit_sub_mask", "pit_sw2"]
    w6b = pd.read_parquet(CACHE_DIR / "w7c_full_w6b.parquet", columns=w6b_cols)
    w6b = w6b[w6b["sc_w6b_B"] >= 60.0].reset_index(drop=True)

    cm_cols = ["sig_date", "code6", "ticker", "t1_buyable_open", "t1o_gap_pct", "pit_name", "sc_inst_t1o", "sc_w4b_cm20_h4_c5", "tie_thermo", "_gate", "mr_any_q1", "mr_any_q2", "mr_any_brk", "mr_max_b08_2d", "pit_sub_mask", "pit_sw2"]
    cm20 = pd.read_parquet(CACHE_DIR / "w7c_full_cm20.parquet", columns=cm_cols)
    cm20 = cm20[cm20["sc_inst_t1o"] >= 82.0].reset_index(drop=True)

    eb_cols = ["sig_date", "code6", "ticker", "t1_buyable_open", "t1o_gap_pct", "pit_name", "sc_w4b_erbo_base", "sc_inst_t1o", "tie_thermo", "_gate", "mr_any_q1", "mr_any_q2", "mr_any_brk", "sfc_dist_ma20", "pit_sub_mask", "pit_sw2"]
    erbo = pd.read_parquet(CACHE_DIR / "w7c_full_erbo.parquet", columns=eb_cols)
    erbo = erbo[erbo["sc_w4b_erbo_base"] >= 84.0].reset_index(drop=True)

    hub = extend_hub_for_tickers_lean(hub, sorted(set(w6b["ticker"].astype(str))))
    tags = eng.load_mapped_tags(hub, dfs)
    d2i = hub["d2i"]
    pol_ctx = build_policy_amp_context(dfs["S1"], hub["dates"], d2i, thr_pol=120.0, win_days=10)
    for f in ("S1", "S2", "S3", "S4"):
        dfs[f] = annotate_policy_flags(dfs[f], pol_ctx, d2i, "date", "pit_sw2")
    w6b = annotate_policy_flags(w6b, pol_ctx, d2i, "sig_date", "pit_sw2")
    cm20 = annotate_policy_flags(cm20, pol_ctx, d2i, "sig_date", "pit_sw2")
    erbo = annotate_policy_flags(erbo, pol_ctx, d2i, "sig_date", "pit_sw2")

    s2_t, s4_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"], rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)
    is20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(float)
    lhasa10 = pwl(gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_l20"] = dfs["S2"]["sc_2b"] + np.where(is20_s2 > 0.5, lhasa10, 0.3 * lhasa10)
    gc.collect()
    return hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, s2_t, s4_t


def build_p1_queue(dfs, hub, s2_t, s4_t, wm: float = 1.0, end_cutoff: str = VLT_HI) -> dict:
    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    dfs["S1"]["sc_eval"] = dfs["S1"]["sc_orig"]
    dfs["S2"]["sc_eval"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, wm)
    dfs["S3"]["sc_eval"] = dfs["S3"]["sc_orig"]
    dfs["S4"]["sc_eval"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, wm)
    tags = eng.load_mapped_tags(hub, dfs)
    q0 = {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, "sc_eval", th0[f] - 3.0, end_cutoff=end_cutoff) for f in ("S1", "S2", "S3", "S4")}
    q_w7 = {}
    for f, lst_map in q0.items():
        q_w7[f] = {}
        for ts, lst in lst_map.items():
            et = ts + 1
            if et >= hub["T"] - 1: continue
            out_l = []
            for c in lst:
                m = c["m"]
                if f == "S2" and not (hub["ht"][et, m] and hub["buyable_v3"][et, m] and np.isfinite(hub["ao"][et, m]) and hub["ao"][et, m] > 0):
                    continue
                if not c["buyable_next"]: continue
                if f in ("S1", "S2", "S3") and tags.get((ts, m), False): continue
                out_l.append({"m": m, "sig_t": ts, "ent_t": et, "score": float(c["score"]), "u_score": float(c["score"]), "tie": 0.0, "rank": c["rank"], "p_in": float(hub["ao"][et, m]), "gap_pct": float(c["gap_pct"]), "buy_mode": "OPEN", "name": c["name"], "sw2": c["sw2"], "hold_override": None, "pol_amp": 0.0})
                if len(out_l) >= 3: break
            if out_l: q_w7[f][et] = out_l
    return q_w7


def build_cand_queue(dfs, w6b, cm20, erbo, hub, tags, specs, qk: list, wm: float, end_cutoff: str = VLT_HI) -> dict:
    pol_w, atom_s2, s1_dm, fb_pol_only = qk
    s1_sc = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", specs["S1_DM_Sp2Reg"]["terms"], wm) if s1_dm else gcol(dfs["S1"], "sc_orig")
    s2_sc = sim_e.apply_pure_demine(dfs["S2"], "sc_l20", specs["S2_L20_DM_Soft"]["terms"], wm)
    if atom_s2:
        s2_sc = s2_sc + wm * (pwl(gcol(dfs["S2"], "d2_hr30_t", 1.3), [0.85, 1.30, 1.75], [-0.25, 0.0, 0.25]) - pwl(gcol(dfs["S2"], "thm_m1x_lb3_1d", 0.0), [1.5, 3.5], [0.0, 0.35]))
    s2_sc = s2_sc + wm * (pol_w * 1.5 * gcol(dfs["S2"], "pol_sw2_amp"))
    s3_sc = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", specs["S3_DM_PureSafe4"]["terms"], wm) + wm * (pol_w * 3.0 * gcol(dfs["S3"], "pol_sw2_amp"))
    s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", specs["S4_DM_Poison"]["terms"], wm)
    w6b_sc = gcol(w6b, "sc_w6b_B") + wm * (pol_w * 5.0 * gcol(w6b, "pol_any_amp"))
    cm_sc = gcol(cm20, "sc_w4b_cm20_h4_c5") + wm * (pol_w * 1.5 * gcol(cm20, "pol_any_amp"))
    eb_sc = gcol(erbo, "sc_w4b_erbo_base") + wm * (pol_w * 1.5 * gcol(erbo, "pol_any_amp"))

    dfs["S1"]["_u"] = 90.0 + (s1_sc - 125.0) * 1.2
    dfs["S4"]["_u"] = 84.0 + (s4_sc - 118.0) * 1.0
    dfs["S3"]["_u"] = 76.0 + (s3_sc - 118.0) * 1.5
    dfs["S2"]["_u"] = 68.0 + (s2_sc - 91.0) * 1.8
    w6b["_u"] = 66.0 + (w6b_sc - 75.0) * 1.1
    dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
    w6b["_sc"], cm20["_sc"], erbo["_sc"] = w6b_sc, cm_sc, eb_sc

    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    fb_m = (w6b_b_ok & (gcol(w6b, "pol_any_amp") > 0.5)) if fb_pol_only else w6b_b_ok
    cm_g = cm20["_gate"].to_numpy(bool) & ((gcol(cm20,"mr_any_q1")>0.5)|(gcol(cm20,"mr_any_q2")>0.5)) & (gcol(cm20,"mr_any_brk")<0.5) & (gcol(cm20,"mr_max_b08_2d")>=1.0)
    eb_g = erbo["_gate"].to_numpy(bool) & ((gcol(erbo,"mr_any_q1")>0.5)|(gcol(erbo,"mr_any_q2")>0.5)) & (gcol(erbo,"mr_any_brk")<0.5) & (gcol(erbo,"sfc_dist_ma20",-1)>0)
    return {
        "S1": build_ent_queue_from_df(dfs["S1"], hub, "S1", "_sc", 120.0, "date", 1, "pol_sc", u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=end_cutoff),
        "S4": build_ent_queue_from_df(dfs["S4"], hub, "S4", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", is_s4=True, tags=tags, end_cutoff=end_cutoff),
        "S3": build_ent_queue_from_df(dfs["S3"], hub, "S3", "_sc", 115.0, "date", 1, u_score_col="_u", pol_col="pol_any_amp", tags=tags, end_cutoff=end_cutoff),
        "S2": build_ent_queue_from_df(dfs["S2"], hub, "S2", "_sc", 88.0, "date", 1, "tie_orig", u_score_col="_u", pol_col="pol_any_amp", is_v3_s2=True, tags=tags, end_cutoff=end_cutoff),
        "W6B": build_ent_queue_from_df(w6b, hub, "W6B", "_sc", 68.0, "sig_date", 2, extra_filter=fb_m, u_score_col="_u", pol_col="pol_any_amp", end_cutoff=end_cutoff),
        "CM20": build_ent_queue_from_df(cm20, hub, "CM20", "_sc", 83.0, "sig_date", 1, "tie_thermo", extra_filter=cm_g, end_cutoff=end_cutoff),
        "ERBO": build_ent_queue_from_df(erbo, hub, "ERBO", "_sc", 87.0, "sig_date", 1, "tie_thermo", extra_filter=eb_g, end_cutoff=end_cutoff),
    }


def eval_arch_r10(d: dict, hub, siphon, slim_ctx, dfs, w6b, cm20, erbo, tags, specs, s2_t, s4_t, q_cache: dict) -> dict[str, Any]:
    is_p1 = (d["mode"] == "P1")
    fams, holds, thrs = tuple(d["fams"]), d["holds"], d["thrs"]
    arb, prio, idl, fl = d["arb"], tuple(d["prio"]), tuple(d["idl"]), int(d["fl"])
    ecfg, pe, zte = d["ecfg"], int(d["pe"]), tuple(d["zte"])

    def _q(wm: float):
        k = ("P1", wm) if is_p1 else (tuple(d["qk"]), wm)
        if k not in q_cache:
            q_cache[k] = build_p1_queue(dfs, hub, s2_t, s4_t, wm) if is_p1 else build_cand_queue(dfs, w6b, cm20, erbo, hub, tags, specs, d["qk"], wm)
        return q_cache[k]

    q0 = _q(1.0)
    r30 = run_w7c_sim(hub, siphon, q0, fams, IS_LO, VLT_HI, 30.0, thrs, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)
    r50 = run_w7c_sim(hub, siphon, q0, fams, IS_LO, VLT_HI, 50.0, thrs, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)
    r120 = run_w7c_sim(hub, siphon, q0, fams, IS_LO, VLT_HI, 120.0, thrs, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)

    mf = w3e.slice_7metrics(r30, IS_LO, VLT_HI)
    m50 = w3e.slice_7metrics(r50, IS_LO, VLT_HI)
    m120 = w3e.slice_7metrics(r120, IS_LO, VLT_HI)
    mis = w3e.slice_7metrics(r30, IS_LO, IS_HI)
    mval = w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
    mvlt = w3e.slice_7metrics(r30, VLT_LO, VLT_HI)
    mvlt120 = w3e.slice_7metrics(r120, VLT_LO, VLT_HI)

    a6, a12 = {}, {}
    for a in ANCHORS_6:
        ra = run_w7c_sim(hub, siphon, q0, fams, a, VLT_HI, 30.0, thrs, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)
        ma = w3e.slice_7metrics(ra, a, VLT_HI)
        a6[a] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}
    r07_120 = run_w7c_sim(hub, siphon, q0, fams, "2025-07-01", VLT_HI, 120.0, thrs, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)
    a6_0701_120 = w3e.slice_7metrics(r07_120, "2025-07-01", VLT_HI)["mult"]

    for a in ANCHORS_12:
        ra = run_w7c_sim(hub, siphon, q0, fams, a, VLT_HI, 30.0, thrs, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)
        ma = w3e.slice_7metrics(ra, a, VLT_HI)
        a12[a] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}

    grid = []
    for wm in (0.8, 1.0, 1.2):
        qw = _q(wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = {k: v + off for k, v in thrs.items()}
            rg = run_w7c_sim(hub, siphon, qw, fams, IS_LO, VLT_HI, 30.0, th, holds, arb, prio, idl, fl, ecfg, slim_ctx, pe, zte)
            mg = w3e.slice_7metrics(rg, IS_LO, VLT_HI)
            grid.append({"wm": wm, "off": off, "mult": mg["mult"], "mdd": mg["mdd_pct"], "ex3": mg["ex3_mult"]})

    counts = r30["trades"]["strat"].value_counts().to_dict() if not r30["trades"].empty else {}
    ex5 = float(mf["mult"])
    if not r30["trades"].empty:
        for rt in np.sort(r30["trades"]["ret"].to_numpy(np.float64))[-min(5, len(r30["trades"])):]:
            if rt > 0: ex5 /= max(0.05, 1.0 + float(rt))
    out = {
        "name": d["name"], "arch": d["arch"],
        "full_30": mf["mult"], "full_50": m50["mult"], "full_120": m120["mult"],
        "ex3": mf["ex3_mult"], "ex5": round(ex5, 4), "mdd": mf["mdd_pct"], "calmar": mf["calmar"],
        "win_rate": mf["wr_pct"], "pnl_ratio": mf["plr"], "util_pct": mf["util_pct"], "n": mf["n"],
        "csi300_excess_pct": mf["excess_csi300_pp"],
        "is_30": mis["mult"], "val_ex924_30": mval["mult"],
        "vault_30": mvlt["mult"], "vault_ex3": mvlt["ex3_mult"], "vault_mdd": mvlt["mdd_pct"],
        "vault_120": mvlt120["mult"], "vlt_csi300_excess_pct": mvlt["excess_csi300_pp"],
        "a6": a6, "a6_0701_120": a6_0701_120, "a12": a12,
        "med15_all": round(float(np.median([g["mult"] for g in grid])), 4),
        "min15_all": round(min(g["mult"] for g in grid), 4),
        "max15_all": round(max(g["mult"] for g in grid), 4),
        "wmdd15_all": round(min(g["mdd"] for g in grid), 2),
        "grid15": grid, "counts": counts,
    }
    return out, r30["trades"]


def main() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_frozen_architectures.json").read_text(encoding="utf-8"))
    hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, s2_t, s4_t = load_full_lean()
    specs = r89.get_wave5_term_specs()
    q_cache: dict = {}

    results, trade_map = [], {}
    for d in r9["roster"]:
        res, tr = eval_arch_r10(d, hub, siphon, slim_ctx, dfs, w6b, cm20, erbo, tags, specs, s2_t, s4_t, q_cache)
        results.append(res)
        trade_map[d["name"]] = tr

    p1 = next(x for x in results if x["name"] == "P1_V34_Base")
    assert abs(p1["full_30"] - 158.4283) < 1e-3 and p1["n"] == 85, f"P1 parity fail: {p1}"

    print("\n=== WAVE 7C R10 BLIND VAULT SHOWDOWN (vs P1 = 158.43x) ===")
    rows_csv = []
    for r in results:
        w6 = sum(1 for a in ANCHORS_6 if r["a6"][a]["mult"] > p1["a6"][a]["mult"] + 1e-4)
        l6 = sum(1 for a in ANCHORS_6 if r["a6"][a]["mult"] < p1["a6"][a]["mult"] - 1e-4)
        t6 = 6 - w6 - l6
        w12 = sum(1 for a in ANCHORS_12 if r["a12"][a]["mult"] > p1["a12"][a]["mult"] + 1e-4)
        l12 = sum(1 for a in ANCHORS_12 if r["a12"][a]["mult"] < p1["a12"][a]["mult"] - 1e-4)
        t12 = 12 - w12 - l12
        g1 = (r["full_30"] > p1["full_30"] + 1e-4) and (r["ex3"] > p1["ex3"] + 1e-4) and (r["full_120"] > p1["full_120"] + 1e-4) and (r["mdd"] >= -45.9)
        g2 = (l6 == 0) and (w6 >= 4)
        g3 = (r["med15_all"] >= 85.0) and (r["min15_all"] >= 45.0)
        vlt_status = "PASS_G123" if (g1 and g2 and g3) else ("BASELINE" if r["name"] == "P1_V34_Base" else "FAIL")
        r.update({"w6": w6, "t6": t6, "l6": l6, "w12": w12, "t12": t12, "l12": l12, "g1": g1, "g2": g2, "g3": g3, "status_123": vlt_status})
        print(f"  {r['name']:30s} | Full={r['full_30']:6.2f}x ex3={r['ex3']:5.2f}x 120b={r['full_120']:5.2f}x | VLT07={r['a6']['2025-07-01']['mult']:5.2f}x | med15={r['med15_all']:6.2f}x min15={r['min15_all']:5.2f}x | A6={w6}W/{t6}T/{l6}L A12={w12}W/{t12}T/{l12}L | MDD={r['mdd']:6.2f}% | {vlt_status}")
        rows_csv.append({k: v for k, v in r.items() if k not in ("a6", "a12", "grid15", "counts")})

    pd.DataFrame(rows_csv).to_csv(W7C_DIR / "architecture_showdown.csv", index=False)
    passes = [r for r in results if r["status_123"] == "PASS_G123"]
    non_base = [r for r in results if r["name"] != "P1_V34_Base"]
    best = max(passes, key=lambda x: (x["full_30"], x["min15_all"])) if passes else max(non_base, key=lambda x: (x["g1"] and x["g2"], x["med15_all"], x["full_30"]))

    trade_map["P1_V34_Base"].to_csv(CACHE_DIR / "_tmp_trades_p1.csv", index=False)
    trade_map[best["name"]].to_csv(CACHE_DIR / "_tmp_trades_best.csv", index=False)
    with open(CACHE_DIR / "_tmp_r10_unbox.json", "w", encoding="utf-8") as f:
        json.dump({"p1_baseline": p1, "best_candidate": best, "pass_count_g123": len(passes), "all_candidates": results}, f, indent=2, ensure_ascii=False)
    print(f"[R10 Unbox Done] PASS_G123={len(passes)} | best={best['name']} ({best['full_30']:.2f}x) | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()

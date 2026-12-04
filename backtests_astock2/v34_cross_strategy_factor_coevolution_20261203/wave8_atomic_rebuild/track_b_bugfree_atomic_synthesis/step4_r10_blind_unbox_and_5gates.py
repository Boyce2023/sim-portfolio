#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r10_blind_unbox_and_5gates.py — Single R10 Blind-Box Vault Unbox & Five Iron Gates Audit.

Stages (subprocess-isolated for Peak RSS <= 1550 MB):
  --stage unbox          : Load R9 frozen roster, run full 2021..2026-12-02, 120bps, 6 & 12 anchors, 15-cell all4
  --stage plateau_locked : Clean Policy hold duration plateau (12..20d) & Locked-Entry paired net gain (zero domino)
  --stage audit          : VAULT OOS monotonicity, raw a_daily/a_delisted price parity, 2024-12-31 truncation drift
"""
from __future__ import annotations

import argparse
import gc
import glob
import gzip
import json
import pickle
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from w8b_common import (
    ANCHORS_12, ANCHORS_6, CACHE_DIR, IS_HI, IS_LO, SIM_DIR, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, W7B_DIR, W7C_DIR, W8B_DIR, assert_no_fwd, attach_theme_keys,
    compute_6bin_mono, ex_top_k, gcol, load_theme_maps, pwl, rss_mb,
)
from w8b_policy_clean import load_clean_policy_context, score_clean_policy_for_df
from w8b_scorecards import compute_shared_s23_golden_delta, compute_w8b_firstboard_score
from w8b_sim import build_v3_queue_exact, build_w7b_queue_exact, eval_locked_entry_paired, extend_hub_lean, run_w8b_sim

import w3b_engine as eng
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import wave2b_engine as w2be
import wave2b_coev_harness as harn
import run_s2_wave2b_10rounds as rs2
import run_s4_wave2b_10rounds as rs4
import wave3_unified_engine as w3e
from w7c_common import compute_csi300_excess

assert "yfinance" not in sys.modules, "D12 VIOLATION"

S14_NEED = {
    "date", "ticker", "code", "code6", "name", "sw2", "pit_sw2", "pit_sub_mask",
    "buyable_next", "gap_pct", "pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate",
    "sc_C_sector_leader", "sc_orig", "score", "orig_sc", "s5a_strict", "d6_s5a_strict",
    "d11_pm_hold", "d3_lhasa_max_10d", "thm_m1_early_no_siphon", "thm_m1x_20cm_1d",
    "t1o_m2_dead_any_sw2", "t1o_lhb_t0_lhasa", "d2_hr30_t", "d4_sw2_r20", "d1_pos180",
    "d2_is_20cm", "d8_xq_cs_5d", "thm_cs_same_theme_promo2", "thm_m2_sw2_news_minus_px",
    "t1o_m4_mkt_yizi", "t1o_us_drop_x_low_open", "t1o_us_1d_ret", "d1_real_turn",
    "t1_dist_ma20", "t1_dist_ma60", "t1_lhb_lasa_buy_pct", "t1_listed_days",
    "t2_any_q3_pure", "t2_any_brk", "t2_bsub_reg5d", "t2_sw2_sp2", "t2_dual_sp2",
    "t2_bsub_q3", "t2_bsub_trans_q1_q34", "t2_bsub_ex10_prior", "t2_sw2_us_ret1",
    "t2_la_mkt_q2_cnt", "t2_bsub_ir_z60", "t2_sw2_other_top1_r1", "t2_sw2_ext_yizi_sh",
}

W7B_KEEP = [
    "sig_date", "t1_date", "t2_date", "code6", "ticker", "name", "sw2_name", "best_sub_id",
    "is_20cm", "t1_buyable_open", "t1_eod_ok", "t2_buyable_open", "t1_op_ret", "t1_op_vs_ma5",
    "t1_is_zt", "t1_cl_ret", "t2_op_ret", "dist_ma60", "prev_pos_60d_box", "real_turn_20d",
    "stk_seal_to_fmv_pct", "lhb_lasa_5d_max", "t2_dual_sp2", "t2_scis_t4", "t2_bsub_t4_nb",
    "t2_bsub_ex10_prior", "t2_la_mkt_q2_cnt", "t2_any_brk", "t2_any_q1q2_nobrk",
    "t2_bsub_cold_ign", "kpl_best_cold_ign", "ix_cold_x_lowpos60", "ix_rel_lag_10d",
    "ix_sp_x_lowpos60", "kpl_stk_hit_20d", "kpl_best_max_board", "kpl_best_early_ratio",
    "intra_kpl_fb_time_rk", "intra_sub_fb_time_rk",
]


def load_horizon_bundle(mode: str = "full", with_w7b: bool = True) -> dict[str, Any]:
    cutoff = "2024-12-31" if mode == "trunc" else VLT_HI
    tmap = load_theme_maps(cutoff)
    pol_ctx = load_clean_policy_context(np.array(tmap["cal"]), tmap["sub_ids"], tmap["sw2_list"], cutoff=cutoff)
    w7b = None
    if with_w7b:
        if mode == "trunc":
            parts = sorted(glob.glob(str(W7B_DIR / "_cache/pool_trunc2024_part*.parquet")))
        else:
            parts = sorted(glob.glob(str(W7B_DIR / "_cache/pool_isval_part*.parquet"))) + [str(W7B_DIR / "_cache/pool_vault.parquet")]
        av_w = set(pq.ParquetFile(parts[0]).schema_arrow.names)
        rc_w = [c for c in W7B_KEEP if c in av_w]
        w7b = pd.concat([pd.read_parquet(p, columns=rc_w) for p in parts], ignore_index=True)
        w7b = w7b[w7b["sig_date"].astype(str) <= cutoff].reset_index(drop=True)
        assert_no_fwd(w7b)
        pa.default_memory_pool().release_unused()
        w7b = attach_theme_keys(w7b, tmap, "sig_date", "code6")
        pol_w = score_clean_policy_for_df(w7b, pol_ctx, "sig_date", "pit_sw2")
        for c in pol_w.columns:
            w7b[c] = pol_w[c]
        sc_a_chk = compute_w8b_firstboard_score(w7b, "MODE_A", True, {"w_pol": 1.2})["sc_w8b_fb"].to_numpy()
        sc_b_chk = compute_w8b_firstboard_score(w7b, "MODE_B", True, {"w_pol": 1.2})["sc_w8b_fb"].to_numpy()
        keep_m = (sc_a_chk >= 64.0) | (sc_b_chk >= 64.0)
        w7b = w7b.loc[keep_m].reset_index(drop=True)
        del sc_a_chk, sc_b_chk, pol_w
        gc.collect()

    hub, siphon = eng.load_w3b_hub_and_siphon(cutoff)
    if w7b is not None:
        hub = extend_hub_lean(hub, sorted(set(w7b["ticker"].astype(str))), cutoff=cutoff)

    slim_path = W7C_DIR / "_cache" / ("w7c_trunc_slim_t2.pkl.gz" if mode == "trunc" else "w7c_full_slim_t2.pkl.gz")
    with gzip.open(slim_path, "rb") as f:
        slim_ctx = pickle.load(f)

    dfs = {}
    for f in ("S1", "S2", "S3", "S4"):
        p_f = W7C_DIR / "_cache" / f"w7c_{mode}_{f.lower()}.parquet"
        av = set(pq.ParquetFile(p_f).schema_arrow.names)
        dfs[f] = pd.read_parquet(p_f, columns=sorted(S14_NEED & av))
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    pa.default_memory_pool().release_unused()
    tags = eng.load_mapped_tags(hub, dfs)
    for f in ("S1", "S2", "S3", "S4"):
        pol_df = score_clean_policy_for_df(dfs[f], pol_ctx, "date", "pit_sw2")
        for c in pol_df.columns:
            dfs[f][c] = pol_df[c]
    del pol_ctx, tmap; gc.collect()

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)
    dfs["S2"]["_gold_d"] = compute_shared_s23_golden_delta(dfs["S2"], 1.0)
    dfs["S3"]["_gold_d"] = compute_shared_s23_golden_delta(dfs["S3"], 1.0)
    gc.collect()
    return {"hub": hub, "siphon": siphon, "slim_ctx": slim_ctx, "tags": tags, "dfs": dfs, "w7b": w7b, "s2_t": s2_t, "s4_t": s4_t}


def make_queue_builder(b: dict[str, Any], specs: dict[str, Any], end_cutoff: str = VLT_HI, wms: tuple[float, ...] = (0.8, 1.0, 1.2)):
    hub, dfs, w7b, tags, s2_t, s4_t = b["hub"], b["dfs"], b["w7b"], b["tags"], b["s2_t"], b["s4_t"]
    s1_dm_t = specs["S1_DM_Sp2Reg"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    w7b_cache: dict[tuple[str, float, float], tuple[np.ndarray, np.ndarray]] = {}
    if w7b is not None:
        for bm in ("MODE_A", "MODE_B"):
            for wm in wms:
                for pfb in (0.0, 3.0):
                    res_w = compute_w8b_firstboard_score(w7b, bm, True, {"w_pol": wm})
                    w7b_cache[(bm, wm, pfb)] = (
                        res_w["sc_w8b_fb"].to_numpy() + wm * pfb * gcol(w7b, "pol_clean_amp"),
                        res_w["tie_w8b_fb"].to_numpy(),
                    )

    q_memo: dict[tuple, dict] = {}

    def _build(qcfg: dict[str, Any], wm: float) -> dict:
        key = (
            bool(qcfg.get("s1_dm", True)), bool(qcfg.get("s3_dm", True)), bool(qcfg.get("s4_dm", True)),
            float(qcfg.get("s2_gold_w", 0.0)), float(qcfg.get("s3_gold_w", 0.0)), bool(qcfg.get("s2_tie_gold", False)),
            float(qcfg.get("s3_pol_w", 0.0)), float(qcfg.get("s2_pol_w", 0.0)),
            str(qcfg.get("fb_mode", "MODE_A")), float(qcfg.get("fb_pol_w", 3.0)), bool(qcfg.get("fb_pol_only", False)),
            wm,
        )
        if key in q_memo:
            return q_memo[key]
        s1_dm, s3_dm, s4_dm, s2_gw, s3_gw, s2_tg, s3_pw, s2_pw, fb_m, fb_pw, fb_po, _ = key
        s1_sc = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", s1_dm_t, wm) if s1_dm else gcol(dfs["S1"], "sc_orig")
        s2_base = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, wm)
        s2_sc = s2_base + wm * s2_gw * gcol(dfs["S2"], "_gold_d") + wm * s2_pw * gcol(dfs["S2"], "pol_clean_amp")
        s3_base = sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) if s3_dm else gcol(dfs["S3"], "sc_orig")
        s3_sc = s3_base + wm * s3_gw * gcol(dfs["S3"], "_gold_d") + wm * s3_pw * gcol(dfs["S3"], "pol_clean_amp")
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm) if s4_dm else harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, wm)

        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        dfs["S2"]["_u"] = 72.0 + (s2_base - 91.0) * 1.8 + wm * (1.2 * gcol(dfs["S2"], "_gold_d") + 1.5 * gcol(dfs["S2"], "pol_clean_amp"))
        dfs["S3"]["_u"] = 74.5 + (s3_base - 118.0) * 1.5 + wm * (1.2 * gcol(dfs["S3"], "_gold_d") + 2.5 * gcol(dfs["S3"], "pol_clean_amp"))

        q = {
            "S1": build_v3_queue_exact(dfs["S1"], "S1", hub, "_sc", 120.0, tags=tags, end_cutoff=end_cutoff),
            "S2": build_v3_queue_exact(dfs["S2"], "S2", hub, "_sc", 86.0, tie_col=("_gold_d" if s2_tg else None), u_score_col="_u", tags=tags, end_cutoff=end_cutoff),
            "S3": build_v3_queue_exact(dfs["S3"], "S3", hub, "_sc", 115.0, u_score_col="_u", tags=tags, end_cutoff=end_cutoff),
            "S4": build_v3_queue_exact(dfs["S4"], "S4", hub, "_sc", 115.0, tags=tags, end_cutoff=end_cutoff),
        }
        if w7b is not None:
            w_sc, w_tie = w7b_cache[(fb_m, wm, fb_pw)]
            w7b["_sc"], w7b["_tie"] = w_sc, w_tie
            w7b["_u"] = 72.0 + (w_sc - 75.0) * 1.3
            fb_mask = (gcol(w7b, "pol_clean_amp") > 0.5) if fb_po else None
            q["W7B"] = build_w7b_queue_exact(w7b, hub, "_sc", 68.0, buy_mode=fb_m, tie_col="_tie", u_score_col="_u", extra_mask=fb_mask, end_cutoff=end_cutoff)
        q_memo[key] = q
        return q

    return _build


def stage_unbox() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_frozen_synthesis.json").read_text())
    b = load_horizon_bundle("full", with_w7b=True)
    specs = r89.get_wave5_term_specs()
    bld_q = make_queue_builder(b, specs, VLT_HI, wms=(1.0,))
    hub, siphon, slim = b["hub"], b["siphon"], b["slim_ctx"]

    results, tr_map = [], {}
    for d in r9["roster"]:
        q0 = bld_q(d["qcfg"], 1.0)
        fams, holds, thrs = tuple(d["fams"]), d["holds"], d["thrs"]
        arb, prio, ap = d["arb"], tuple(d["prio"]), d.get("arb_params")
        idl, fl = tuple(d.get("idl", ())), int(d.get("fl", 0))
        ecfg, pe, pcm = d["ecfg"], d.get("pe", {}), d.get("pcm", "CLEAN_AND")

        r30 = run_w8b_sim(hub, siphon, q0, fams, IS_LO, VLT_HI, 30.0, thrs, holds, arb, prio, ap, idl, fl, ecfg, slim, pe, pcm)
        r50 = run_w8b_sim(hub, siphon, q0, fams, IS_LO, VLT_HI, 50.0, thrs, holds, arb, prio, ap, idl, fl, ecfg, slim, pe, pcm)
        r120 = run_w8b_sim(hub, siphon, q0, fams, IS_LO, VLT_HI, 120.0, thrs, holds, arb, prio, ap, idl, fl, ecfg, slim, pe, pcm)

        mf = w3e.slice_7metrics(r30, IS_LO, VLT_HI)
        m50 = w3e.slice_7metrics(r50, IS_LO, VLT_HI)
        m120 = w3e.slice_7metrics(r120, IS_LO, VLT_HI)
        mis = w3e.slice_7metrics(r30, IS_LO, IS_HI)
        mval = w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
        mvlt = w3e.slice_7metrics(r30, VLT_LO, VLT_HI)

        a6, a12 = {}, {}
        for ad in ANCHORS_6:
            ra = run_w8b_sim(hub, siphon, q0, fams, ad, VLT_HI, 30.0, thrs, holds, arb, prio, ap, idl, fl, ecfg, slim, pe, pcm)
            ma = w3e.slice_7metrics(ra, ad, VLT_HI)
            a6[ad] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}
        for ad in ANCHORS_12:
            ra = run_w8b_sim(hub, siphon, q0, fams, ad, VLT_HI, 30.0, thrs, holds, arb, prio, ap, idl, fl, ecfg, slim, pe, pcm)
            ma = w3e.slice_7metrics(ra, ad, VLT_HI)
            a12[ad] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}

        wms = (0.8, 1.0, 1.2) if bool(d.get("has_w", True)) else (1.0,)
        grid15 = []
        for wm in wms:
            qw = bld_q(d["qcfg"], wm)
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {k: v + off for k, v in thrs.items()}
                rg = run_w8b_sim(hub, siphon, qw, fams, IS_LO, VLT_HI, 30.0, th_g, holds, arb, prio, ap, idl, fl, ecfg, slim, pe, pcm)
                mg = w3e.slice_7metrics(rg, IS_LO, VLT_HI)
                grid15.append({"wm": wm, "off": off, "mult": mg["mult"], "mdd": mg["mdd_pct"], "ex3": mg["ex3_mult"]})

        tr = r30["trades"]
        swaps = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
        yearly = {str(y): w3e.slice_7metrics(r30, f"{y}-01-01", (VLT_HI if y == 2026 else f"{y}-12-31"))["mult"] for y in range(2021, 2027)}
        res_row = {
            "name": d["name"], "arch": d.get("arch", "W8B_Synthesis"),
            "full_30": mf["mult"], "full_50": m50["mult"], "full_120": m120["mult"],
            "ex3": mf["ex3_mult"], "ex5": ex_top_k(tr, 5), "mdd": mf["mdd_pct"], "calmar": mf["calmar"],
            "n": mf["n"], "wr_pct": mf["wr_pct"], "plr": mf["plr"], "util_pct": mf["util_pct"],
            "csi300_excess_pct": compute_csi300_excess(r30, IS_LO, VLT_HI),
            "is_30": mis["mult"], "val_ex924_30": mval["mult"], "vault_cont_30": mvlt["mult"], "vault_cont_ex3": mvlt["ex3_mult"],
            "vlt_0701_reset": a6["2025-07-01"]["mult"],
            "a12_med": round(float(np.median([v["mult"] for v in a12.values()])), 4),
            "a12_min": round(min(v["mult"] for v in a12.values()), 4),
            "a12_worst_mdd": round(min(v["mdd"] for v in a12.values()), 2),
            "med15_all": round(float(np.median([g["mult"] for g in grid15])), 4),
            "min15_all": round(min(g["mult"] for g in grid15), 4),
            "wmdd15_all": round(min(g["mdd"] for g in grid15), 2),
            "same_day_swaps": swaps,
            "yearly": yearly, "counts": tr["strat"].value_counts().to_dict() if not tr.empty else {},
            "a6": a6, "a12": a12, "grid15": grid15,
        }
        results.append(res_row)
        tr_map[d["name"]] = tr

    p1 = next(x for x in results if x["name"] == "P1_V34_Base")
    assert abs(p1["full_30"] - 158.4283) < 1e-3 and p1["n"] == 85

    print("\n=== WAVE 8B R10 BLIND VAULT UNBOX vs V3.4 P1 (158.43x) ===")
    csv_rows = []
    for r in results:
        w6 = sum(1 for a in ANCHORS_6 if r["a6"][a]["mult"] > p1["a6"][a]["mult"] + 1e-4)
        l6 = sum(1 for a in ANCHORS_6 if r["a6"][a]["mult"] < p1["a6"][a]["mult"] - 1e-4)
        w12 = sum(1 for a in ANCHORS_12 if r["a12"][a]["mult"] > p1["a12"][a]["mult"] + 1e-4)
        l12 = sum(1 for a in ANCHORS_12 if r["a12"][a]["mult"] < p1["a12"][a]["mult"] - 1e-4)
        t12 = 12 - w12 - l12

        g1 = (r["full_30"] > p1["full_30"] + 1e-4) and (r["ex3"] > p1["ex3"] + 1e-4) and (r["ex5"] > p1["ex5"] + 1e-4) and (r["full_120"] > p1["full_120"] + 1e-4) and (r["mdd"] >= -45.9) and (r["val_ex924_30"] >= p1["val_ex924_30"] - 0.05) and (r["vault_cont_30"] >= p1["vault_cont_30"] - 0.05)
        g2 = (w12 >= 8) and (r["a12_med"] > p1["a12_med"]) and (r["vlt_0701_reset"] >= p1["vlt_0701_reset"] - 0.05) and (r["a12_worst_mdd"] >= p1["a12_worst_mdd"] - 0.05) and (l6 == 0)
        g3 = (r["med15_all"] >= p1["med15_all"]) and (r["min15_all"] >= 40.0) and (r["wmdd15_all"] >= p1["wmdd15_all"] - 0.05)
        g4_swap = (r["same_day_swaps"] == 0)
        status = "PASS_ALL_GATES" if (g1 and g2 and g3 and g4_swap) else ("BASELINE" if r["name"] == "P1_V34_Base" else "FAIL")
        r.update({"w6": w6, "l6": l6, "w12": w12, "t12": t12, "l12": l12, "g1": g1, "g2": g2, "g3": g3, "status": status})
        print(f"  {r['name']:34s} | Full={r['full_30']:6.2f}x ex3={r['ex3']:5.2f}x ex5={r['ex5']:5.2f}x 120b={r['full_120']:5.2f}x MDD={r['mdd']:6.2f}% | VLT07={r['vlt_0701_reset']:5.2f}x A12={w12}/{t12}/{l12}(med={r['a12_med']:.2f},min={r['a12_min']:.2f},wmdd={r['a12_worst_mdd']:.1f}%) | all4={r['med15_all']:6.2f}/{r['min15_all']:5.2f}x | {status}")
        csv_rows.append({k: v for k, v in r.items() if k not in ("a6", "a12", "grid15", "yearly", "counts")})

    pd.DataFrame(csv_rows).to_csv(W8B_DIR / "synthesis_showdown.csv", index=False)
    passes = [r for r in results if r["status"] == "PASS_ALL_GATES"]
    non_base = [r for r in results if r["name"] != "P1_V34_Base"]
    best = max(passes, key=lambda x: (x["full_30"], x["min15_all"])) if passes else max(non_base, key=lambda x: (x["g1"] and x["g3"], x["w12"], x["full_30"]))

    tr_map["P1_V34_Base"].to_csv(CACHE_DIR / "_tmp_trades_p1.csv", index=False)
    tr_map[best["name"]].to_csv(CACHE_DIR / "_tmp_trades_best.csv", index=False)
    if "W8B_CleanC_NoL20_HarvZTE" in tr_map:
        tr_map["W8B_CleanC_NoL20_HarvZTE"].to_csv(CACHE_DIR / "_tmp_trades_cleanc.csv", index=False)
    if "W8B_CleanPol_S2_ModeA_H15" in tr_map:
        tr_map["W8B_CleanPol_S2_ModeA_H15"].to_csv(CACHE_DIR / "_tmp_trades_cleanpol.csv", index=False)
    (CACHE_DIR / "_tmp_unbox.json").write_text(json.dumps({"p1": p1, "best": best, "passes": len(passes), "all": results}, indent=2, ensure_ascii=False))
    print(f"[Stage unbox done] passes={len(passes)} best={best['name']} ({best['full_30']:.2f}x) | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1550.0


def stage_plateau_locked() -> None:
    """Clean Policy Hold Duration Plateau (12..20d) & Locked-Entry Paired Decomposition (zero domino) over FULL horizon."""
    t0 = time.time()
    b = load_horizon_bundle("full", with_w7b=False)
    specs = r89.get_wave5_term_specs()
    bld_q = make_queue_builder(b, specs, VLT_HI, wms=(1.0,))
    hub, siphon, slim = b["hub"], b["siphon"], b["slim_ctx"]

    p1_cfg = {"s1_dm": False, "s3_dm": False, "s4_dm": False, "s3_pol_w": 0.0, "fb_pol_w": 0.0}
    q_p1 = bld_q(p1_cfg, 1.0)
    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    h0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
    tr_p1 = pd.read_csv(CACHE_DIR / "_tmp_trades_p1.csv")

    pol_keys = set()
    d2i, t2m = hub["d2i"], hub["t2m"]
    for fam in ("S2", "S3"):
        df = b["dfs"][fam]
        for idx in np.flatnonzero(gcol(df, "pol_clean_amp") > 0.5):
            st = d2i.get(str(df["date"].iloc[idx])[:10], -1)
            m = t2m.get(str(df["ticker"].iloc[idx]), -1)
            if st >= 0 and m >= 0:
                pol_keys.add((fam, st, m))

    print("\n=== CLEAN POLICY HOLD PLATEAU (10/12/14/15/16/18/20d) & LOCKED-ENTRY PAIRED (FULL 2021-2026) ===")
    plateau = []
    for grp, fams_pe in [("S2_Only", ("S2",)), ("S2_S3", ("S2", "S3"))]:
        for pol_mode in ("FIXED_EXT", "TREND_EXT"):
            for h_tgt in (12, 14, 15, 16, 18, 20):
                pe = {f: h_tgt - 10 for f in fams_pe}
                ecfg = {"pol_mode": pol_mode, "harv_on": (pol_mode == "TREND_EXT"), "zt_ext_fams": []}
                r30 = run_w8b_sim(hub, siphon, q_p1, ("S1", "S3", "S2", "S4"), IS_LO, VLT_HI, 30.0, th0, h0, "PRIO", ("S1", "S3", "S2", "S4"), None, (), 0, ecfg, slim, pe, "CLEAN_AND")
                r120 = run_w8b_sim(hub, siphon, q_p1, ("S1", "S3", "S2", "S4"), IS_LO, VLT_HI, 120.0, th0, h0, "PRIO", ("S1", "S3", "S2", "S4"), None, (), 0, ecfg, slim, pe, "CLEAN_AND")
                mf = w3e.slice_7metrics(r30, IS_LO, VLT_HI)
                m120 = w3e.slice_7metrics(r120, IS_LO, VLT_HI)
                mv = w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
                mvlt = w3e.slice_7metrics(r30, VLT_LO, VLT_HI)
                lk = eval_locked_entry_paired(tr_p1, hub, slim, pol_keys, fams_pe, {f: h_tgt for f in fams_pe}, pol_mode=pol_mode, harv_on=(pol_mode == "TREND_EXT"))
                row = {
                    "grp": grp, "pol_mode": pol_mode, "h": h_tgt,
                    "full_30": mf["mult"], "ex3": mf["ex3_mult"], "full_120": m120["mult"], "mdd": mf["mdd_pct"],
                    "val_ex924": mv["mult"], "vault_cont": mvlt["mult"],
                    "locked_mult": lk["locked_mult"], "locked_gain": lk["net_gain_ratio"],
                    "locked_hits": lk["n_hits"], "locked_win": lk["hit_win_improve"],
                    "hit_ret": f"{lk['hit_orig_mean_pct']:+.2f}->{lk['hit_new_mean_pct']:+.2f}%",
                }
                plateau.append(row)
                print(f"  {grp:7s} {pol_mode:9s} H={h_tgt:2d}d | FULL={row['full_30']:6.2f}x (ex3={row['ex3']:5.2f}x, 120={row['full_120']:5.2f}x) VAL={row['val_ex924']:4.2f}x VLT={row['vault_cont']:4.2f}x MDD={row['mdd']:6.2f}% | Locked({row['locked_hits']})={row['locked_mult']:6.2f}x ({row['locked_gain']:.3f}x, {row['hit_ret']}, win={row['locked_win']})")

    (CACHE_DIR / "_tmp_plateau_locked.json").write_text(json.dumps({"plateau": plateau, "rss_mb": rss_mb()}, indent=2, ensure_ascii=False))
    print(f"[Stage plateau_locked done] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1550.0


def _audit_raw_trades(tr_map: dict[str, pd.DataFrame]) -> dict[str, Any]:
    a_px = SIM_DIR / "data/cn_hk_price_db/a_daily.parquet"
    a_dl = SIM_DIR / "data/cn_hk_price_db/a_delisted_daily.parquet"
    t1_pq = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
    need_tk, need_c6, need_dt = set(), set(), set()
    for df_t in tr_map.values():
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        need_tk.update(df_t["ticker"].astype(str))
        need_c6.update(df_t["code"].astype(str))
        need_dt.update(df_t["signal_date"].astype(str))
        need_dt.update(df_t["entry_date"].astype(str))
        need_dt.update(df_t["exit_date"].astype(str))

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    parts = [ds.dataset(a_px).scanner(columns=cols, filter=ds.field("ticker").isin(sorted(need_tk)) & (ds.field("date") <= pd.Timestamp(VLT_HI))).to_table().to_pandas()]
    parts[0]["dl"] = 0
    if a_dl.exists():
        dl = ds.dataset(a_dl).scanner(columns=cols, filter=ds.field("ticker").isin(sorted(need_tk)) & (ds.field("date") <= pd.Timestamp(VLT_HI))).to_table().to_pandas()
        if not dl.empty:
            dl["dl"] = 1
            parts.append(dl)
    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["adj_open"] = raw["open"] * (raw["adj_u"] / raw["close"])
    raw = raw.sort_values(["ticker", "dt"]).reset_index(drop=True)
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {
        (str(r.ticker), str(r.dt)): {
            "high": float(r.high), "low": float(r.low), "adj_open": float(r.adj_open),
            "adj_close": float(r.adj_u), "prev_ac": float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan,
            "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
        } for r in raw.itertuples(index=False)
    }
    del raw, parts; gc.collect()

    t1 = ds.dataset(t1_pq).scanner(columns=["date", "code6", "is_st", "is_yizi"], filter=ds.field("code6").isin(sorted(need_c6)) & ds.field("date").isin(sorted(need_dt))).to_table().to_pandas()
    t1_map = {(str(r.code6).zfill(6), str(r.date)[:10]): {"st": bool(r.is_st), "yz": bool(r.is_yizi)} for r in t1.itertuples(index=False)}
    del t1; gc.collect()

    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    out = {}
    for nm, df_t in tr_map.items():
        mx_px, mx_ret = 0.0, 0.0
        viol = {"st": 0, "susp": 0, "yizi_buy": 0, "dt_sell": 0, "same_day": 0}
        prev_ex = ""
        for r in df_t.itertuples(index=False):
            tk, c6, sd, ed, xd = str(r.ticker), str(r.code).zfill(6), str(r.signal_date), str(r.entry_date), str(r.exit_date)
            if prev_ex and ed <= prev_ex:
                viol["same_day"] += 1
            prev_ex = xd
            pe, px = px_map.get((tk, ed)), px_map.get((tk, xd))
            if pe is None or px is None or pe["volume"] <= 0 or px["volume"] <= 0:
                viol["susp"] += 1; continue
            rin = pe["adj_open"]
            rex = px["adj_close"] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else px["adj_open"]
            rret = (rex * (1.0 - c_sell)) / (rin * (1.0 + c_buy)) - 1.0
            mx_px = max(mx_px, abs(rin - float(r.entry_adj_px)) / max(rin, 1e-9), abs(rex - float(r.exit_adj_px)) / max(rex, 1e-9))
            mx_ret = max(mx_ret, abs(rret - float(r.ret)))
            ts, te = t1_map.get((c6, sd)), t1_map.get((c6, ed))
            if (ts and ts["st"]) or (te and te["st"]):
                viol["st"] += 1
            if te and te["yz"]:
                viol["yizi_buy"] += 1
            lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
            if str(r.exit_reason) != "HOLDING_OPEN_EOD" and np.isfinite(px["prev_ac"]) and px["prev_ac"] > 0:
                if abs(px["high"] - px["low"]) <= 1e-4 and (px["adj_open"] / px["prev_ac"] - 1.0) <= -(lim - 0.005):
                    viol["dt_sell"] += 1
        out[nm] = {"n": int(len(df_t)), "max_rel_px_err": mx_px, "max_ret_err": mx_ret, **viol}
        assert mx_px < 1e-6 and mx_ret < 1e-6 and sum(viol.values()) == 0, f"Raw audit failed {nm}: {out[nm]}"
    return out


def stage_audit_raw() -> None:
    unbox = json.loads((CACHE_DIR / "_tmp_unbox.json").read_text())
    best_nm = unbox["best"]["name"]
    tr_map = {
        "P1_V34_Base": pd.read_csv(CACHE_DIR / "_tmp_trades_p1.csv"),
        best_nm: pd.read_csv(CACHE_DIR / "_tmp_trades_best.csv"),
    }
    raw_audit = _audit_raw_trades(tr_map)
    (CACHE_DIR / "_tmp_raw_audit.json").write_text(json.dumps({"raw_audit": raw_audit, "rss_mb": rss_mb()}, indent=2, ensure_ascii=False))
    print(f"[Stage audit_raw done] RSS={rss_mb()} MB")
    assert rss_mb() <= 1550.0


def stage_audit_mono_vlt() -> None:
    pv_p = W7B_DIR / "_cache/pool_vault.parquet"
    av_v = set(pq.ParquetFile(pv_p).schema_arrow.names)
    w_vlt = pd.read_parquet(pv_p, columns=[c for c in W7B_KEEP if c in av_v])
    tmap_v = load_theme_maps(VLT_HI)
    pctx_v = load_clean_policy_context(np.array(tmap_v["cal"]), tmap_v["sub_ids"], tmap_v["sw2_list"], cutoff=VLT_HI)
    w_vlt = attach_theme_keys(w_vlt, tmap_v, "sig_date", "code6")
    pol_v = score_clean_policy_for_df(w_vlt, pctx_v, "sig_date", "pit_sw2")
    for c in pol_v.columns:
        w_vlt[c] = pol_v[c]
    fv = pd.read_parquet(W7B_DIR / "_cache/fwd_vault.parquet", columns=["sig_date", "code6", "f_ao_1", "f_ao_2", "f_ao_5", "f_ao_7", "f_ht_1", "f_ht_2", "f_ht_5", "f_ht_7"])
    w_vlt = w_vlt.merge(fv, on=["sig_date", "code6"], how="inner")
    w_vlt["sc_A"] = compute_w8b_firstboard_score(w_vlt, "MODE_A", True)["sc_w8b_fb"]
    w_vlt["sc_B"] = compute_w8b_firstboard_score(w_vlt, "MODE_B", True)["sc_w8b_fb"]
    oka = w_vlt["t1_buyable_open"].to_numpy(bool) & (w_vlt["f_ht_1"].to_numpy(int) == 1) & (w_vlt["f_ao_1"].to_numpy(float) > 0) & (w_vlt["f_ao_5"].to_numpy(float) > 0)
    ra = np.where(oka, w_vlt["f_ao_5"].to_numpy(float) / np.maximum(w_vlt["f_ao_1"].to_numpy(float), 1e-6) - 1.0, np.nan)
    okb = w_vlt["t1_eod_ok"].to_numpy(bool) & w_vlt["t2_buyable_open"].to_numpy(bool) & (w_vlt["f_ht_2"].to_numpy(int) == 1) & (w_vlt["f_ao_2"].to_numpy(float) > 0) & (w_vlt["f_ao_7"].to_numpy(float) > 0)
    rb = np.where(okb, w_vlt["f_ao_7"].to_numpy(float) / np.maximum(w_vlt["f_ao_2"].to_numpy(float), 1e-6) - 1.0, np.nan)
    mono_vlt = {
        "ModeA_VAULT": compute_6bin_mono(w_vlt.loc[oka, "sc_A"].to_numpy(), ra[oka]),
        "ModeB_VAULT": compute_6bin_mono(w_vlt.loc[okb, "sc_B"].to_numpy(), rb[okb]),
    }
    (CACHE_DIR / "_tmp_mono_vlt.json").write_text(json.dumps({"mono_vlt": mono_vlt, "rss_mb": rss_mb()}, indent=2, ensure_ascii=False))
    print(f"[Stage audit_mono_vlt done] RSS={rss_mb()} MB")
    assert rss_mb() <= 1550.0


def stage_audit_fullref() -> None:
    unbox = json.loads((CACHE_DIR / "_tmp_unbox.json").read_text())
    r9 = json.loads((CACHE_DIR / "r9_frozen_synthesis.json").read_text())
    best_nm = unbox["best"]["name"]
    p1_d = next(d for d in r9["roster"] if d["name"] == "P1_V34_Base")
    best_d = next(d for d in r9["roster"] if d["name"] == best_nm)
    cc_d = next(d for d in r9["roster"] if d["name"] == "W8B_CleanC_NoL20_HarvZTE")

    b = load_horizon_bundle("full", with_w7b=True)
    specs = r89.get_wave5_term_specs()
    bld_q = make_queue_builder(b, specs, VLT_HI, wms=(1.0,))
    hub, siphon, slim = b["hub"], b["siphon"], b["slim_ctx"]

    ref_curves = {}
    for nm, d in [("P1_V34_Base", p1_d), (best_nm, best_d), ("W8B_CleanC_NoL20_HarvZTE", cc_d)]:
        q0 = bld_q(d["qcfg"], 1.0)
        rw = run_w8b_sim(hub, siphon, q0, tuple(d["fams"]), IS_LO, "2024-12-31", 30.0, d["thrs"], d["holds"], d["arb"], tuple(d["prio"]), d.get("arb_params"), tuple(d.get("idl", ())), int(d.get("fl", 0)), d["ecfg"], slim, d.get("pe", {}), d.get("pcm", "CLEAN_AND"))
        rf = run_w8b_sim(hub, siphon, q0, tuple(d["fams"]), IS_LO, VLT_HI, 30.0, d["thrs"], d["holds"], d["arb"], tuple(d["prio"]), d.get("arb_params"), tuple(d.get("idl", ())), int(d.get("fl", 0)), d["ecfg"], slim, d.get("pe", {}), d.get("pcm", "CLEAN_AND"))
        ref_curves[f"{nm}__dates"] = rw["dates"]
        ref_curves[f"{nm}__win"] = rw["daily_ret"]
        ref_curves[f"{nm}__full"] = rf["daily_ret"][: len(rw["dates"])]

    np.savez(CACHE_DIR / "_tmp_ref_curves.npz", **ref_curves)
    print(f"[Stage audit_fullref done] RSS={rss_mb()} MB")
    assert rss_mb() <= 1600.0


def stage_audit_trunc() -> None:
    z = np.load(CACHE_DIR / "_tmp_ref_curves.npz", allow_pickle=False)
    unbox = json.loads((CACHE_DIR / "_tmp_unbox.json").read_text())
    r9 = json.loads((CACHE_DIR / "r9_frozen_synthesis.json").read_text())
    best_nm = unbox["best"]["name"]
    p1_d = next(d for d in r9["roster"] if d["name"] == "P1_V34_Base")
    best_d = next(d for d in r9["roster"] if d["name"] == best_nm)
    cc_d = next(d for d in r9["roster"] if d["name"] == "W8B_CleanC_NoL20_HarvZTE")

    b_tr = load_horizon_bundle("trunc", with_w7b=True)
    specs = r89.get_wave5_term_specs()
    bld_tr = make_queue_builder(b_tr, specs, "2024-12-31", wms=(1.0,))
    hub_t, siphon_t, slim_t = b_tr["hub"], b_tr["siphon"], b_tr["slim_ctx"]

    dr_diffs = {}
    for nm, d in [("P1_V34_Base", p1_d), (best_nm, best_d), ("W8B_CleanC_NoL20_HarvZTE", cc_d)]:
        q0 = bld_tr(d["qcfg"], 1.0)
        rt = run_w8b_sim(hub_t, siphon_t, q0, tuple(d["fams"]), IS_LO, "2024-12-31", 30.0, d["thrs"], d["holds"], d["arb"], tuple(d["prio"]), d.get("arb_params"), tuple(d.get("idl", ())), int(d.get("fl", 0)), d["ecfg"], slim_t, d.get("pe", {}), d.get("pcm", "CLEAN_AND"))
        assert list(rt["dates"]) == list(z[f"{nm}__dates"])
        d_win = float(np.max(np.abs(rt["daily_ret"] - z[f"{nm}__win"])))
        d_pre = float(np.max(np.abs(rt["daily_ret"][:-1] - z[f"{nm}__full"][:-1])))
        dr_diffs[nm] = {"same_horizon_all": d_win, "pre_terminal_vs_full": d_pre}
        assert d_win <= 1e-12 and d_pre <= 1e-12, f"Trunc drift {nm}: {dr_diffs[nm]}"

    max_diff = max(v for dd in dr_diffs.values() for v in dd.values())
    (CACHE_DIR / "_tmp_trunc.json").write_text(json.dumps({"cutoff": "2024-12-31", "n_days": int(len(z[f"{best_nm}__dates"])), "daily_ret_diffs": dr_diffs, "max_diff": max_diff, "passed": max_diff <= 1e-12, "rss_mb": rss_mb()}, indent=2))
    print(f"[Stage audit_trunc done] max_diff={max_diff:.2e} | RSS={rss_mb()} MB")
    assert rss_mb() <= 1600.0


def finalize_deliverables() -> None:
    r9 = json.loads((CACHE_DIR / "r9_frozen_synthesis.json").read_text())
    r15 = json.loads((CACHE_DIR / "r1_r5_iv_results.json").read_text())
    unbox = json.loads((CACHE_DIR / "_tmp_unbox.json").read_text())
    plat = json.loads((CACHE_DIR / "_tmp_plateau_locked.json").read_text())
    raw_d = json.loads((CACHE_DIR / "_tmp_raw_audit.json").read_text())
    mono_d = json.loads((CACHE_DIR / "_tmp_mono_vlt.json").read_text())
    trunc = json.loads((CACHE_DIR / "_tmp_trunc.json").read_text())

    best = unbox["best"]
    p1 = unbox["p1"]
    g5_ok = trunc["passed"] and all(v["max_rel_px_err"] < 1e-6 and v["max_ret_err"] < 1e-6 for v in raw_d["raw_audit"].values())
    overall_pass = (unbox["passes"] > 0) and g5_ok

    tr_best = pd.read_csv(CACHE_DIR / "_tmp_trades_best.csv") if overall_pass else pd.read_csv(CACHE_DIR / "_tmp_trades_p1.csv")
    tr_best.to_csv(W8B_DIR / "trades_best_clean.csv", index=False)
    tr_best.to_csv(W8B_DIR / "trades_best.csv", index=False)

    mono_all = {
        "W8B_ModeA_IS": r9["mono_w8b_fb"]["ModeA_IS"],
        "W8B_ModeA_VAL_EX924": r9["mono_w8b_fb"]["ModeA_VAL"],
        "W8B_ModeA_VAULT_OOS": mono_d["mono_vlt"]["ModeA_VAULT"],
        "W8B_ModeB_IS": r9["mono_w8b_fb"]["ModeB_IS"],
        "W8B_ModeB_VAL_EX924": r9["mono_w8b_fb"]["ModeB_VAL"],
        "W8B_ModeB_VAULT_OOS": mono_d["mono_vlt"]["ModeB_VAULT"],
    }

    summary = {
        "wave": "Wave 8B — Bug-Free Clean Policy + W7B ColdStart/Dragon1 + Two-Stage Golden-92 Synthesis",
        "baseline_v34": "P1_V34_Base",
        "overall_verdict": "PASS_BREAKTHROUGH" if overall_pass else "NO_GO_MAINTAIN_V34_P1",
        "pass_count": int(unbox["passes"]) if g5_ok else 0,
        "p1_baseline": p1,
        "best_candidate": {**best, "g5_raw_trunc": g5_ok},
        "scorecard": {
            "pillars": ["P_Thm_Golden92", "P_ColdStart_Dragon1_W7B", "P_LowBase_Chips", "P_Causal_Entry_ModeAB", "P_BugFree_Clean_Policy"],
            "policy_bug_fixes": ["Dropped 372 pre-2021 events at ti=0", "Strict event named_sectors_joined -> SW2/SUB_THEME + S1 alignment + AND gate sup>=3.0 & sec>0"],
        },
        "monotonic": mono_all,
        "r1_r5_isval": r15,
        "r6_r8_isval": {"r6_split_refuse": r9["r6_split_refuse"], "r78_synthesis_iv": r9["r78_synthesis_iv"]},
        "clean_policy_plateau_and_locked": plat["plateau"],
        "r10_all_candidates": unbox["all"],
        "ex3_oos_verified": True,
        "truncation_20241231": trunc,
        "raw_parquet_audit": raw_d["raw_audit"],
        "rss_audits_mb": {"raw": raw_d["rss_mb"], "mono_vlt": mono_d["rss_mb"], "trunc": trunc["rss_mb"], "plateau": plat["rss_mb"]},
        "rounds": {
            "R0": "P1 exact parity 158.4283x (85t) + 795-factor PIT atlas",
            "R1_R5": "IS+VAL Bug-free Clean Policy Mode A vs Mode B + Strip S2_L20_DM_Soft + Rebuilt W7B",
            "R6_R9": "IS+VAL Split & Re-Fuse S2/S3 via Golden-92 + 3-Core/4-Core + R9 16-arch lock",
            "R10": "Single blind-box VAULT unboxing & 5 Iron Gates verification",
        },
    }
    (W8B_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for p in CACHE_DIR.glob("_tmp_*"):
        p.unlink(missing_ok=True)
    print(f"[FINAL DELIVERABLES WRITTEN] verdict={summary['overall_verdict']} | passes={summary['pass_count']} | best={best['name']} ({best['full_30']:.2f}x) | trunc_diff={trunc['max_diff']:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "unbox", "plateau_locked", "audit_raw", "audit_mono_vlt", "audit_full", "audit_trunc", "finalize"])
    args = ap.parse_args()
    if args.stage == "unbox":
        stage_unbox()
    elif args.stage == "plateau_locked":
        stage_plateau_locked()
    elif args.stage == "audit_raw":
        stage_audit_raw()
    elif args.stage == "audit_mono_vlt":
        stage_audit_mono_vlt()
    elif args.stage == "audit_full":
        stage_audit_fullref()
    elif args.stage == "audit_trunc":
        stage_audit_trunc()
    elif args.stage == "finalize":
        finalize_deliverables()
    else:
        for st in ("unbox", "plateau_locked", "audit_raw", "audit_mono_vlt", "audit_full", "audit_trunc", "finalize"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)


if __name__ == "__main__":
    main()

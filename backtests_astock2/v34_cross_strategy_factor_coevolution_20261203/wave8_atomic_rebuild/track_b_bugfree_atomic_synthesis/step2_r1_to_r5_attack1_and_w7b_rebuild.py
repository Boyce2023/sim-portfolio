#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_r1_to_r5_attack1_and_w7b_rebuild.py — R1-R5 Strict IS+VAL ONLY (<=2025-06-30, ZERO VAULT).

Attack 1: Clean Policy Amplifier (Bug 1 & Bug 2 fixed) — Mode A hold plateau vs Mode B entry+trend-healthy hold,
          Locked-Entry paired net contribution (zero domino) & 15-cell all4 perturbation in IS+VAL.
Attack 2: Strip S2_L20_DM_Soft from Arch E1 + Rebuild W7B Cold-Start/Dragon-1 First-Board with Golden-92 + Clean Policy.
"""
from __future__ import annotations

import gc
import glob
import gzip
import json
import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from w8b_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_924_HI, VAL_924_LO, VAL_HI, VAL_LO,
    W7B_DIR, W7C_DIR, W8B_DIR, assert_no_fwd, attach_theme_keys, compute_6bin_mono,
    gcol, load_theme_maps, pwl, rss_mb,
)
from w8b_policy_clean import load_clean_policy_context, score_clean_policy_for_df
from w8b_scorecards import compute_w8b_firstboard_score
from w8b_sim import build_v3_queue_exact, build_w7b_queue_exact, eval_locked_entry_paired, extend_hub_lean, run_w8b_sim

import w3b_engine as eng
import w5_sim_engine as sim_e
import w5_r8_r9_synthesis_and_lock as r89
import wave2b_engine as w2be
import wave2b_coev_harness as harn
import run_s2_wave2b_10rounds as rs2
import run_s4_wave2b_10rounds as rs4
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def load_iv_bundle() -> dict[str, Any]:
    """Load strictly <= 2025-06-30 (IS + VAL) data bundle with zero VAULT peek."""
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(W7C_DIR / "_cache/w7c_iv_slim_t2.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    s14_need = {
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
    dfs = {}
    for f in ("S1", "S2", "S3", "S4"):
        p_f = W7C_DIR / f"_cache/w7c_iv_{f.lower()}.parquet"
        av = set(pq.ParquetFile(p_f).schema_arrow.names)
        dfs[f] = pd.read_parquet(p_f, columns=sorted(s14_need & av))
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)

    # Load W7B IS+VAL pool (<= 2025-06-30) with only needed columns
    w7b_keep = [
        "sig_date", "t1_date", "t2_date", "code6", "ticker", "name", "sw2_name", "best_sub_id",
        "is_20cm", "t1_buyable_open", "t1_eod_ok", "t2_buyable_open", "t1_op_ret", "t1_op_vs_ma5",
        "t1_is_zt", "t1_cl_ret", "t2_op_ret", "dist_ma60", "prev_pos_60d_box", "real_turn_20d",
        "stk_seal_to_fmv_pct", "lhb_lasa_5d_max", "t2_dual_sp2", "t2_scis_t4", "t2_bsub_t4_nb",
        "t2_bsub_ex10_prior", "t2_la_mkt_q2_cnt", "t2_any_brk", "t2_any_q1q2_nobrk",
        "t2_bsub_cold_ign", "kpl_best_cold_ign", "ix_cold_x_lowpos60", "ix_rel_lag_10d",
        "ix_sp_x_lowpos60", "kpl_stk_hit_20d", "kpl_best_max_board", "kpl_best_early_ratio",
        "intra_kpl_fb_time_rk", "intra_sub_fb_time_rk",
    ]
    parts = sorted(glob.glob(str(W7B_DIR / "_cache/pool_isval_part*.parquet")))
    avail = set(pq.ParquetFile(parts[0]).schema_arrow.names)
    rc = [c for c in w7b_keep if c in avail]
    w7b = pd.concat([pd.read_parquet(p, columns=rc) for p in parts], ignore_index=True)
    w7b = w7b[w7b["sig_date"].astype(str) <= VAL_HI].reset_index(drop=True)
    assert_no_fwd(w7b)
    pa.default_memory_pool().release_unused()

    tmap = load_theme_maps(VAL_HI)
    w7b = attach_theme_keys(w7b, tmap, "sig_date", "code6")
    hub = extend_hub_lean(hub, sorted(set(w7b["ticker"].astype(str))), cutoff=VAL_HI)
    tags = eng.load_mapped_tags(hub, dfs)

    pol_ctx = load_clean_policy_context(np.array(tmap["cal"]), tmap["sub_ids"], tmap["sw2_list"], cutoff=VAL_HI)
    for f in ("S1", "S2", "S3", "S4"):
        pol_df = score_clean_policy_for_df(dfs[f], pol_ctx, "date", "pit_sw2")
        for c in pol_df.columns:
            dfs[f][c] = pol_df[c]
    pol_w = score_clean_policy_for_df(w7b, pol_ctx, "sig_date", "pit_sw2")
    for c in pol_w.columns:
        w7b[c] = pol_w[c]

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    gc.collect()
    return {
        "hub": hub, "siphon": siphon, "slim_ctx": slim_ctx, "tags": tags,
        "dfs": dfs, "w7b": w7b, "s2_t": s2_t, "s4_t": s4_t, "pol_ctx": pol_ctx,
    }


def eval_iv_15grid(
    b: dict[str, Any],
    q_builder,
    fams: tuple[str, ...],
    holds: dict[str, int],
    thrs: dict[str, float],
    arb_mode: str = "PRIO",
    prio: tuple[str, ...] = ("S1", "S3", "S2", "S4", "W7B"),
    arb_params: dict[str, Any] | None = None,
    idl: tuple[str, ...] = (),
    fl: int = 0,
    ecfg: dict[str, Any] | None = None,
    pol_ext_cfg: dict[str, int] | None = None,
    pol_cond_mode: str = "CLEAN_AND",
    has_w: bool = True,
) -> dict[str, Any]:
    hub, siphon, slim_ctx = b["hub"], b["siphon"], b["slim_ctx"]
    wms = (0.8, 1.0, 1.2) if has_w else (1.0,)
    grid = []
    res0 = None
    for wm in wms:
        qw = q_builder(wm)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = {k: v + off for k, v in thrs.items()}
            r = run_w8b_sim(
                hub, siphon, qw, fams, IS_LO, VAL_HI, 30.0, th, holds,
                arb_mode, prio, arb_params, idl, fl, ecfg, slim_ctx, pol_ext_cfg, pol_cond_mode,
            )
            mi = w3e.slice_7metrics(r, IS_LO, IS_HI)
            mv = w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True)
            miv = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
            mf_iv = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=False)
            grid.append({
                "wm": wm, "off": off, "is": mi["mult"], "val": mv["mult"],
                "iv_ex924": miv["mult"], "iv_full": mf_iv["mult"], "mdd": mf_iv["mdd_pct"], "n": mf_iv["n"],
            })
            if abs(wm - 1.0) < 1e-6 and off == 0.0:
                res0 = r
    c0 = next(g for g in grid if abs(g["wm"] - 1.0) < 1e-6 and g["off"] == 0.0)
    r120 = run_w8b_sim(
        hub, siphon, q_builder(1.0), fams, IS_LO, VAL_HI, 120.0, thrs, holds,
        arb_mode, prio, arb_params, idl, fl, ecfg, slim_ctx, pol_ext_cfg, pol_cond_mode,
    )
    m120 = w3e.slice_7metrics(r120, IS_LO, VAL_HI, exclude_924=False)
    return {
        **c0,
        "iv_120": m120["mult"],
        "med15_iv": round(float(np.median([g["iv_full"] for g in grid])), 4),
        "min15_iv": round(min(g["iv_full"] for g in grid), 4),
        "med15_ex924": round(float(np.median([g["iv_ex924"] for g in grid])), 4),
        "min15_ex924": round(min(g["iv_ex924"] for g in grid), 4),
        "wmdd15": round(min(g["mdd"] for g in grid), 2),
        "counts": res0["trades"]["strat"].value_counts().to_dict() if (res0 and not res0["trades"].empty) else {},
        "res0": res0,
    }


def main() -> None:
    t0 = time.time()
    b = load_iv_bundle()
    hub, dfs, w7b, tags, s2_t, s4_t = b["hub"], b["dfs"], b["w7b"], b["tags"], b["s2_t"], b["s4_t"]
    specs = r89.get_wave5_term_specs()
    print(f"[Step 2 IV Bundle Loaded] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")

    th_p1 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    h_p1 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}

    def _bld_p1(wm: float = 1.0) -> dict:
        dfs["S1"]["_sc_p1"] = dfs["S1"]["sc_orig"]
        dfs["S2"]["_sc_p1"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, wm)
        dfs["S3"]["_sc_p1"] = dfs["S3"]["sc_orig"]
        dfs["S4"]["_sc_p1"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, wm)
        return {
            "S1": build_v3_queue_exact(dfs["S1"], "S1", hub, "_sc_p1", 120.0, tags=tags, end_cutoff=VAL_HI),
            "S2": build_v3_queue_exact(dfs["S2"], "S2", hub, "_sc_p1", 86.0, tags=tags, end_cutoff=VAL_HI),
            "S3": build_v3_queue_exact(dfs["S3"], "S3", hub, "_sc_p1", 115.0, tags=tags, end_cutoff=VAL_HI),
            "S4": build_v3_queue_exact(dfs["S4"], "S4", hub, "_sc_p1", 115.0, tags=tags, end_cutoff=VAL_HI),
        }

    # R1: Baseline P1 parity in IS+VAL + Attack 1 Clean Policy Mode A vs Mode B
    r_p1 = eval_iv_15grid(b, _bld_p1, ("S1", "S2", "S3", "S4"), h_p1, th_p1, has_w=False)
    tr_p1_iv = r_p1["res0"]["trades"]
    print(f"\n=== [R1] BASELINE P1 IN IS+VAL ===\n  P1_Base | IS={r_p1['is']:.2f}x VALex924={r_p1['val']:.2f}x IV={r_p1['iv_full']:.2f}x (ex924={r_p1['iv_ex924']:.2f}x) 120b={r_p1['iv_120']:.2f}x | med15={r_p1['med15_iv']:.2f} min15={r_p1['min15_iv']:.2f} | MDD={r_p1['mdd']:.2f}%")

    # Build clean policy key set for Locked-Entry Paired audit
    pol_keys_and = set()
    d2i, t2m = hub["d2i"], hub["t2m"]
    for fam in ("S2", "S3"):
        df = dfs[fam]
        for idx in np.flatnonzero(gcol(df, "pol_clean_amp") > 0.5):
            st = d2i.get(str(df["date"].iloc[idx])[:10], -1)
            m = t2m.get(str(df["ticker"].iloc[idx]), -1)
            if st >= 0 and m >= 0:
                pol_keys_and.add((fam, st, m))

    print("\n=== [R1-R2 ATTACK 1] BUG-FREE POLICY AMPLIFIER: MODE A (Hold Plateau) vs MODE B (Entry + Trend-Healthy Ext) ===")
    atk1_rows = []
    for lbl, pol_mode, harv_on, p_ext, cond_m, entry_w, tr_min in [
        ("ModeA_S2_H12", "FIXED_EXT", False, {"S2": 2}, "CLEAN_AND", 0.0, 0.0),
        ("ModeA_S2_H15", "FIXED_EXT", False, {"S2": 5}, "CLEAN_AND", 0.0, 0.0),
        ("ModeA_S2_H18", "FIXED_EXT", False, {"S2": 8}, "CLEAN_AND", 0.0, 0.0),
        ("ModeA_S2_H20", "FIXED_EXT", False, {"S2": 10}, "CLEAN_AND", 0.0, 0.0),
        ("ModeA_S2S3_H15", "FIXED_EXT", False, {"S2": 5, "S3": 5}, "CLEAN_AND", 0.0, 0.0),
        ("ModeA_S3Only_H15", "FIXED_EXT", False, {"S3": 5}, "CLEAN_AND", 0.0, 0.0),
        ("ModeA_S2_Tier2_H15", "FIXED_EXT", False, {"S2": 5}, "CLEAN_TIER2", 0.0, 0.0),
        ("ModeB_S2_Trend_H15_cr0", "TREND_EXT", True, {"S2": 5}, "CLEAN_AND", 0.0, 0.00),
        ("ModeB_S2S3_Trend_H15_cr0", "TREND_EXT", True, {"S2": 5, "S3": 5}, "CLEAN_AND", 0.0, 0.00),
        ("ModeB_S2S3_Trend_H16_cr02", "TREND_EXT", True, {"S2": 6, "S3": 6}, "CLEAN_AND", 0.0, 0.02),
        ("ModeB_S2S3_Boost_Trend15", "TREND_EXT", True, {"S2": 5, "S3": 5}, "CLEAN_AND", 1.5, 0.00),
        ("ModeB_S3_Boost15_Trend15", "TREND_EXT", True, {"S3": 5}, "CLEAN_AND", 1.5, 0.00),
        ("ModeB_S2S3_Boost_S1Sec15", "TREND_EXT", True, {"S2": 5, "S3": 5}, "CLEAN_S1_SEC", 1.5, 0.00),
    ]:
        def _bld_pol(wm: float, _ew=entry_w) -> dict:
            dfs["S1"]["_sc_e"] = dfs["S1"]["sc_orig"]
            dfs["S2"]["_sc_e"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, wm) + wm * _ew * gcol(dfs["S2"], "pol_clean_amp")
            dfs["S3"]["_sc_e"] = dfs["S3"]["sc_orig"] + wm * _ew * gcol(dfs["S3"], "pol_clean_amp")
            dfs["S4"]["_sc_e"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, wm)
            return {
                "S1": build_v3_queue_exact(dfs["S1"], "S1", hub, "_sc_e", 120.0, tags=tags, end_cutoff=VAL_HI),
                "S2": build_v3_queue_exact(dfs["S2"], "S2", hub, "_sc_e", 86.0, tags=tags, end_cutoff=VAL_HI),
                "S3": build_v3_queue_exact(dfs["S3"], "S3", hub, "_sc_e", 115.0, tags=tags, end_cutoff=VAL_HI),
                "S4": build_v3_queue_exact(dfs["S4"], "S4", hub, "_sc_e", 115.0, tags=tags, end_cutoff=VAL_HI),
            }
        ecfg = {"pol_mode": pol_mode, "harv_on": harv_on, "trend_min_cr": tr_min}
        res = eval_iv_15grid(b, _bld_pol, ("S1", "S2", "S3", "S4"), h_p1, th_p1, ecfg=ecfg, pol_ext_cfg=p_ext, pol_cond_mode=cond_m, has_w=(entry_w > 0))
        # Locked-Entry Paired (zero domino)
        h_ext_map = {k: h_p1[k] + v for k, v in p_ext.items()}
        lk = eval_locked_entry_paired(tr_p1_iv, hub, b["slim_ctx"], pol_keys_and, tuple(p_ext.keys()), h_ext_map, pol_mode=pol_mode, harv_on=harv_on, trend_min_cr=tr_min, end_limit_date=VAL_HI)
        row = {
            "name": lbl, "is": res["is"], "val": res["val"], "iv_full": res["iv_full"], "iv_120": res["iv_120"],
            "med15": res["med15_iv"], "min15": res["min15_iv"], "mdd": res["mdd"], "wmdd15": res["wmdd15"],
            "locked_gain": lk["net_gain_ratio"], "locked_hits": lk["n_hits"], "locked_win": lk["hit_win_improve"],
            "hit_ret": f"{lk['hit_orig_mean_pct']:+.2f}->{lk['hit_new_mean_pct']:+.2f}%",
        }
        atk1_rows.append(row)
        print(f"  {lbl:26s} | IS={row['is']:5.2f} VAL={row['val']:5.2f} IV={row['iv_full']:6.2f} 120={row['iv_120']:5.2f} | med15={row['med15']:6.2f} min15={row['min15']:5.2f} wmdd={row['wmdd15']:6.2f}% | Locked({row['locked_hits']})={row['locked_gain']:.3f}x ({row['hit_ret']}, win={row['locked_win']})")

    # R3-R5: Attack 2 — Remove S2_L20_DM_Soft + Rebuilt W7B (Golden-92 + ColdStart/Dragon1 + Clean Policy)
    print("\n=== [R3] REBUILT W7B FIRST-BOARD STANDALONE MONOTONICITY (IS & VAL_EX924) ===")
    sc_b = compute_w8b_firstboard_score(w7b, "MODE_B", True)
    sc_a = compute_w8b_firstboard_score(w7b, "MODE_A", True)
    w7b["sc_w8b_B"], w7b["tie_w8b_B"] = sc_b["sc_w8b_fb"], sc_b["tie_w8b_fb"]
    w7b["sc_w8b_A"], w7b["tie_w8b_A"] = sc_a["sc_w8b_fb"], sc_a["tie_w8b_fb"]

    # Check 6-bin monotonicity on Mode A (4d open-to-open) and Mode B (5d open-to-open)
    fwd_parts = sorted(glob.glob(str(W7B_DIR / "_cache/fwd_isval_part*.parquet")))
    fwd_w7b = pd.concat([pd.read_parquet(p, columns=["f_ao_1", "f_ao_2", "f_ao_5", "f_ao_7", "f_ht_1", "f_ht_2", "f_ht_5", "f_ht_7"]) for p in fwd_parts], ignore_index=True)
    ok_a = w7b["t1_buyable_open"].to_numpy(bool) & (fwd_w7b["f_ht_1"].to_numpy(int) == 1) & (fwd_w7b["f_ao_1"].to_numpy(float) > 0) & (fwd_w7b["f_ao_5"].to_numpy(float) > 0)
    ret_a = np.where(ok_a, fwd_w7b["f_ao_5"].to_numpy(float) / np.maximum(fwd_w7b["f_ao_1"].to_numpy(float), 1e-6) - 1.0, np.nan)
    ok_b = w7b["t1_eod_ok"].to_numpy(bool) & w7b["t2_buyable_open"].to_numpy(bool) & (fwd_w7b["f_ht_2"].to_numpy(int) == 1) & (fwd_w7b["f_ao_2"].to_numpy(float) > 0) & (fwd_w7b["f_ao_7"].to_numpy(float) > 0)
    ret_b = np.where(ok_b, fwd_w7b["f_ao_7"].to_numpy(float) / np.maximum(fwd_w7b["f_ao_2"].to_numpy(float), 1e-6) - 1.0, np.nan)

    ds_w = w7b["sig_date"].astype(str).to_numpy()
    m_is_w = ds_w <= IS_HI
    m_val_w = (ds_w >= VAL_LO) & (ds_w <= VAL_HI) & (~((ds_w >= VAL_924_LO) & (ds_w <= VAL_924_HI)))
    mono_w8b = {
        "ModeA_IS": compute_6bin_mono(w7b.loc[m_is_w & ok_a, "sc_w8b_A"].to_numpy(), ret_a[m_is_w & ok_a]),
        "ModeA_VAL": compute_6bin_mono(w7b.loc[m_val_w & ok_a, "sc_w8b_A"].to_numpy(), ret_a[m_val_w & ok_a]),
        "ModeB_IS": compute_6bin_mono(w7b.loc[m_is_w & ok_b, "sc_w8b_B"].to_numpy(), ret_b[m_is_w & ok_b]),
        "ModeB_VAL": compute_6bin_mono(w7b.loc[m_val_w & ok_b, "sc_w8b_B"].to_numpy(), ret_b[m_val_w & ok_b]),
    }
    for k, v in mono_w8b.items():
        print(f"  {k:10s} | bin_sp={v['spearman']:+.4f} row_sp={v['row_spearman']:+.4f} | >=80 mean={v['bins']['80-90']['mean_pct']}% / >=90 mean={v['bins']['>=90']['mean_pct']}%")
    del fwd_w7b; gc.collect()

    print("\n=== [R4-R5 ATTACK 2] CLEAN P1 (NO S2_L20_DM_Soft) + REBUILT W7B + CLEAN POLICY (IS+VAL) ===")
    s1_dm_t = specs["S1_DM_Sp2Reg"]["terms"]
    s3_ps4_t = specs["S3_DM_PureSafe4"]["terms"]
    s4_dm_t = specs["S4_DM_Poison"]["terms"]

    def _bld_clean_e1(wm: float, fb_mode: str = "MODE_B", fb_pol_only: bool = False, use_dm: bool = True, pol_boost_s3: float = 1.5, pol_boost_fb: float = 3.0) -> dict:
        s1_sc = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", s1_dm_t, wm) if use_dm else gcol(dfs["S1"], "sc_orig")
        # CRITICAL ATTACK 2 FIX: NO S2_L20_DM_Soft! Clean S2_2b (exact V3.4 P1)!
        s2_sc = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, wm)
        s3_sc = (sim_e.apply_pure_demine(dfs["S3"], "sc_orig", s3_ps4_t, wm) if use_dm else gcol(dfs["S3"], "sc_orig")) + wm * pol_boost_s3 * gcol(dfs["S3"], "pol_clean_amp")
        s4_sc = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", s4_dm_t, wm) if use_dm else harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, wm)

        w_sc = compute_w8b_firstboard_score(w7b, fb_mode, True, {"w_pol": wm})["sc_w8b_fb"].to_numpy() + wm * pol_boost_fb * gcol(w7b, "pol_clean_amp")
        dfs["S1"]["_sc"], dfs["S2"]["_sc"], dfs["S3"]["_sc"], dfs["S4"]["_sc"] = s1_sc, s2_sc, s3_sc, s4_sc
        w7b["_sc"] = w_sc
        dfs["S3"]["_u"] = 76.0 + (s3_sc - 118.0) * 1.5
        dfs["S2"]["_u"] = 72.0 + (s2_sc - 91.0) * 1.8
        w7b["_u"] = 72.0 + (w_sc - 75.0) * 1.3

        fb_mask = (gcol(w7b, "pol_clean_amp") > 0.5) if fb_pol_only else None
        tie_fb = "tie_w8b_B" if fb_mode == "MODE_B" else "tie_w8b_A"
        return {
            "S1": build_v3_queue_exact(dfs["S1"], "S1", hub, "_sc", 120.0, tags=tags, end_cutoff=VAL_HI),
            "S2": build_v3_queue_exact(dfs["S2"], "S2", hub, "_sc", 86.0, tags=tags, end_cutoff=VAL_HI),
            "S3": build_v3_queue_exact(dfs["S3"], "S3", hub, "_sc", 115.0, u_score_col="_u", tags=tags, end_cutoff=VAL_HI),
            "S4": build_v3_queue_exact(dfs["S4"], "S4", hub, "_sc", 115.0, tags=tags, end_cutoff=VAL_HI),
            "W7B": build_w7b_queue_exact(w7b, hub, "_sc", 68.0, buy_mode=fb_mode, tie_col=tie_fb, u_score_col="_u", extra_mask=fb_mask, end_cutoff=VAL_HI),
        }

    atk2_rows = []
    for lbl, fams, holds, thrs, arb, prio, idl, fl, ecfg, pe, fb_m, fb_po, u_dm in [
        ("C_NoL20_HarvZTE", ("S1", "S3", "S2", "S4"), h_p1, th_p1, "PRIO", ("S1", "S3", "S2", "S4"), (), 0, {"pol_mode": "NONE", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4")}, {}, "MODE_B", False, True),
        ("C_NoL20_PureP1_Harv", ("S1", "S3", "S2", "S4"), h_p1, th_p1, "PRIO", ("S1", "S3", "S2", "S4"), (), 0, {"pol_mode": "NONE", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4")}, {}, "MODE_B", False, False),
        ("E1_Clean_ModeB_76_H4Fl5", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 4}, {**th_p1, "W7B": 76.0}, "PRIO", ("S1", "S3", "S2", "S4", "W7B"), ("W7B",), 5, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S3": 5, "W7B": 4}, "MODE_B", False, False),
        ("E1_Clean_ModeB_PolOnly_73_H5Fl4", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 5}, {**th_p1, "W7B": 73.0}, "PRIO", ("S1", "S3", "S2", "S4", "W7B"), ("W7B",), 4, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S3": 5, "W7B": 4}, "MODE_B", True, False),
        ("E1_Clean_ModeA_75_H3Fl5", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 3}, {**th_p1, "W7B": 75.0}, "PRIO", ("S1", "S3", "S2", "S4", "W7B"), ("W7B",), 5, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S3": 5, "W7B": 4}, "MODE_A", False, False),
        ("E1_Clean_ModeA_77_H3Fl4_DM", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 3}, {**th_p1, "W7B": 77.0}, "PRIO", ("S1", "S3", "S2", "S4", "W7B"), ("W7B",), 4, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S3": 5, "W7B": 4}, "MODE_A", False, True),
        ("E1_Clean_ModeA_PolOnly_72_H4", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 4}, {**th_p1, "W7B": 72.0}, "PRIO", ("S1", "S3", "S2", "S4", "W7B"), ("W7B",), 3, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S3": 5, "W7B": 4}, "MODE_A", True, False),
        ("E1_Clean_ModeA_H1ZT_75_Fl5", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 1}, {**th_p1, "W7B": 75.0}, "PRIO", ("S1", "S3", "S2", "S4", "W7B"), ("W7B",), 5, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S3": 5, "W7B": 3}, "MODE_A", False, False),
        ("E_DynW7B_ModeA_76_S2S3Pol", ("S1", "S3", "S2", "S4", "W7B"), {**h_p1, "W7B": 3}, {**th_p1, "W7B": 76.0}, "DYN_W7B", ("S1", "S3", "S2", "S4", "W7B"), (), 0, {"pol_mode": "TREND_EXT", "harv_on": True, "zt_ext_fams": ("S1", "S2", "S3", "S4", "W7B")}, {"S2": 5, "S3": 5, "W7B": 4}, "MODE_A", False, True),
    ]:
        res = eval_iv_15grid(
            b, lambda wm, _fm=fb_m, _po=fb_po, _dm=u_dm: _bld_clean_e1(wm, _fm, _po, _dm),
            fams, holds, thrs, arb, prio, {"s3_cap": 120.5, "s2_cap": 93.0, "w7b_ov_u": 76.0},
            idl, fl, ecfg, pe, "CLEAN_AND", True,
        )
        row = {
            "name": lbl, "is": res["is"], "val": res["val"], "iv_full": res["iv_full"], "iv_120": res["iv_120"],
            "med15": res["med15_iv"], "min15": res["min15_iv"], "mdd": res["mdd"], "wmdd15": res["wmdd15"],
            "counts": res["counts"],
        }
        atk2_rows.append(row)
        print(f"  {lbl:32s} | IS={row['is']:5.2f} VAL={row['val']:5.2f} IV={row['iv_full']:6.2f} 120={row['iv_120']:5.2f} | med15={row['med15']:6.2f} min15={row['min15']:5.2f} wmdd={row['wmdd15']:6.2f}% | {row['counts']}")

    out = {"r0_p1_iv": {k: v for k, v in r_p1.items() if k != "res0"}, "attack1": atk1_rows, "mono_w8b_fb": mono_w8b, "attack2": atk2_rows, "rss_mb": rss_mb()}
    (CACHE_DIR / "r1_r5_iv_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 2 R1-R5 Complete] RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1550.0


if __name__ == "__main__":
    main()

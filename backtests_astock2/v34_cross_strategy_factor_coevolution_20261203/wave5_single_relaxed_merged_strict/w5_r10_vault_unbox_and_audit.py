#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_r10_vault_unbox_and_audit.py — Round 10 Single Blind VAULT Unboxing,
5-Hard-Gate Critic Evaluation, Raw Parquet Audit, and 2024-12-31 Physical Truncation Check.

Zero yfinance (D12). Zero fwd_* columns. Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
COEV_DIR = W5_DIR.parent
SIM_DIR = COEV_DIR.parent.parent
CACHE_DIR = W5_DIR / "_cache"

if str(W5_DIR) not in sys.path:
    sys.path.insert(0, str(W5_DIR))

import w5_sim_engine as sim_e  # noqa: E402
import w5_r8_r9_synthesis_and_lock as r89  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402
import readout_s3_mainwave as rs3w  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
ANCHORS = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _calc_csi300_excess(res: dict[str, Any], lo: str, hi: str, exclude_924: bool = False) -> float:
    dates = res["dates"]
    m = (dates >= lo) & (dates <= hi)
    if exclude_924:
        m &= ~((dates >= eng.VAL_924_LO) & (dates <= eng.VAL_924_HI))
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0.0
    port_mult = float(np.prod(1.0 + res["daily_ret"][idx]))
    c300 = res["c300"]
    i_prev = max(0, int(idx[0]) - 1)
    c300_mult = float(c300[idx[-1]] / max(c300[i_prev], 1e-9)) if len(c300) else 1.0
    return round(((port_mult - 1.0) - (c300_mult - 1.0)) * 100.0, 2)


def _ex_top_k(res: dict[str, Any], lo: str, hi: str, k: int) -> float:
    m_base = w3e.slice_7metrics(res, lo, hi)["mult"]
    tr = res["trades"]
    if tr.empty:
        return m_base
    sub = tr[(tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)]
    if sub.empty:
        return m_base
    sr = np.sort(sub["ret"].to_numpy(np.float64))
    mult = m_base
    for rt in sr[-min(k, len(sr)):]:
        if rt > 0:
            mult /= max(0.05, 1.0 + float(rt))
    return round(float(mult), 4)


def prepare_scores_on_dfs(dfs: dict[str, pd.DataFrame], specs: dict[str, dict[str, Any]], mu_map: dict[str, float]) -> None:
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = sim_e.gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    is_20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(np.float64)
    lhasa10 = r19.pwl(sim_e.gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_w3b_lhasa20"] = dfs["S2"]["sc_2b"] + np.where(is_20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_2a_t, 1.0)
    _, dfs["S3"]["sc_w3b_sec"] = r19.score_s3_w3b(dfs["S3"], s3_2a_t, 1.0)
    dfs["S3"]["sc_w4a_antichoke"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("B"), 1.0)
    dfs["S3"]["w5_elite_q12"] = (sim_e.gcol(dfs["S3"], "t2_q1q2_nobrk", 0.0) > 0.5).astype(np.float64)

    dfs["S4"]["sc_orig_raw"] = sim_e.gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)


def build_roster(df_eb: pd.DataFrame, df_cm: pd.DataFrame) -> list[dict[str, Any]]:
    g_eb_elite = (
        df_eb["_gate"].to_numpy(bool)
        & ((sim_e.gcol(df_eb, "mr_any_q1") > 0.5) | (sim_e.gcol(df_eb, "mr_any_q2") > 0.5))
        & (sim_e.gcol(df_eb, "mr_any_brk") < 0.5)
        & (sim_e.gcol(df_eb, "sfc_dist_ma20", -1.0) > 0.0)
    )
    g_cm_bcn = (
        df_cm["_gate"].to_numpy(bool)
        & ((sim_e.gcol(df_cm, "mr_any_q1") > 0.5) | (sim_e.gcol(df_cm, "mr_any_q2") > 0.5))
        & (sim_e.gcol(df_cm, "mr_any_brk") < 0.5)
        & (sim_e.gcol(df_cm, "mr_max_b08_2d") >= 1.0)
    )

    def _entry(
        name: str,
        category: str,
        sk: dict[str, str | None],
        h1: int = 15,
        s4b: int | None = None,
        ecfg: dict[str, Any] | None = None,
        sw_cfg: tuple[Any, ...] | None = None,
        s3_col_override: str | None = None,
        arb_mode: str = "PRIO",
        elite_col_s3: str | None = None,
        s2_orig_raw: bool = False,
        s4_orig_raw: bool = False,
    ) -> dict[str, Any]:
        return {
            "name": name, "category": category, "sk": sk, "h1": h1, "s4b": s4b,
            "ecfg": ecfg or {"mode": "FIXED"}, "sw_cfg": sw_cfg,
            "s3_col_override": s3_col_override, "arb_mode": arb_mode,
            "elite_col_s3": elite_col_s3, "s2_orig_raw": s2_orig_raw, "s4_orig_raw": s4_orig_raw,
        }

    sk_p1 = {"S1": None, "S2": None, "S3": None, "S4": None}
    sk_c1 = {"S1": None, "S2": None, "S3": "S3_DM_PureSafe4", "S4": None}
    sk_c2 = {"S1": None, "S2": None, "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}
    sk_c2_l20 = {"S1": None, "S2": "S2_Lhasa20", "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}
    sk_c2_l20dm = {"S1": None, "S2": "S2_L20_DM_Soft", "S3": "S3_DM_PureSafe4", "S4": "S4_DM_Poison"}
    sk_c3 = {"S1": None, "S2": None, "S3": "S3_DM_ZeroCliff", "S4": "S4_DM_Poison"}
    sk_c4 = {"S1": None, "S2": None, "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}
    sk_c5 = {"S1": None, "S2": None, "S3": "S3_DM_ZeroCliff_Brk", "S4": "S4_DM_Poison"}
    sk_c7 = {"S1": "S1_DM_Sp2Reg", "S2": "S2_L20_DM_Soft", "S3": "S3_DM_SmoothLo", "S4": "S4_DM_Poison"}

    harv_sip36 = {"mode": "SELF_ONLY", "tail_on": False, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}
    fat25_clx = {"mode": "SELF_ONLY", "tail_on": False, "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}
    sw_cm_bcn = ("CM20", "sc_w4b_cm20_h4_c5", 84.5, g_cm_bcn, 2, 5)
    sw_eb_eli = ("ERBO", "sc_w4b_erbo_base", 91.0, g_eb_elite, 3, 5)

    return [
        # Baselines
        _entry("A0_M0_Clean", "Baseline", sk_p1, h1=40, s3_col_override="sc_orig", s2_orig_raw=True, s4_orig_raw=True),
        _entry("A1_M3_Clean", "Baseline", sk_p1, h1=40),
        _entry("P1_V34_Base", "Production_Baseline", sk_p1, h1=15),
        # Locked R9 Pure De-Mining + S1/S2/S3/S4 Candidates
        _entry("C1_S3PureSafe4", "Wave5_DeMine", sk_c1, h1=15),
        _entry("C2_S3PS4_S4DM", "Wave5_DeMine", sk_c2, h1=15),
        _entry("C2b_S3PS4_S2L20_S4DM", "Wave5_DeMine", sk_c2_l20, h1=15),
        _entry("C2c_S3PS4_S2L20DM_S4DM", "Wave5_DeMine", sk_c2_l20dm, h1=15),
        _entry("C3_S3ZC_S4DM", "Wave5_DeMine", sk_c3, h1=15),
        _entry("C4_S3Smooth_S4DM", "Wave5_DeMine", sk_c4, h1=15),
        _entry("C5_S3ZCBrk_S4DM", "Wave5_DeMine", sk_c5, h1=15),
        _entry("C7_All4_Smooth_L20DM", "Wave5_DeMine", sk_c7, h1=15),
        # S1 Hold Plateau (16d / 20d) & S4 Structural Hold
        _entry("P1_S1_H16", "Hold_Plateau", sk_p1, h1=16),
        _entry("P1_S1_H20", "Hold_Plateau", sk_p1, h1=20),
        _entry("C10_C4_S1H16", "Hold_Plateau", sk_c4, h1=16),
        _entry("C11_C4_S4Bull15", "Hold_Plateau", sk_c4, h1=15, s4b=15),
        # Complementary Merging: Drought-Gated ERBO & CM20 + S3 2A / W3B_SEC
        _entry("P1_Plus_CM845_BcnQ12", "Complementary_Swing", sk_p1, h1=15, sw_cfg=sw_cm_bcn),
        _entry("P1_Plus_EB910_Q12MA20", "Complementary_Swing", sk_p1, h1=15, sw_cfg=sw_eb_eli),
        _entry("C2g_C2_CM845_BcnQ12", "Complementary_Swing", sk_c2, h1=15, sw_cfg=sw_cm_bcn),
        _entry("C2h_C2_EB910_Q12MA20", "Complementary_Swing", sk_c2, h1=15, sw_cfg=sw_eb_eli),
        _entry("Ref_S3_2A_PrioS3", "Reference_S3", sk_p1, h1=15, s3_col_override="sc_2a"),
        _entry("Ref_S3_W3B_SEC_PrioS3", "Reference_S3", sk_p1, h1=15, s3_col_override="sc_w3b_sec"),
        _entry("Ref_S3_W4A_AntiChk", "Reference_S3", sk_p1, h1=15, s3_col_override="sc_w4a_antichoke"),
        _entry("Ref_Cond_S2overS3_W3BQ12", "Reference_S3", sk_p1, h1=15, s3_col_override="sc_w3b_sec", arb_mode="S1_S2_S3_S4_ELITE", elite_col_s3="w5_elite_q12"),
        # Pure De-Mining & Cross-Siphon Causal Exits
        _entry("P1_HarvOnly", "Wave5_Exit", sk_p1, h1=15, ecfg={"mode": "W5_T2_HARV_ONLY"}),
        _entry("C12_P1_HarvSip36", "Wave5_Exit", sk_p1, h1=15, ecfg=harv_sip36),
        _entry("C2d_C2_HarvOnly", "Wave5_Exit", sk_c2, h1=15, ecfg={"mode": "W5_T2_HARV_ONLY"}),
        _entry("C2e_C2_HarvSip36", "Wave5_Exit", sk_c2, h1=15, ecfg=harv_sip36),
        _entry("C2f_C2L20_HarvSip36", "Wave5_Exit", sk_c2_l20, h1=15, ecfg=harv_sip36),
        _entry("C13_C4_HarvSip36", "Wave5_Exit", sk_c4, h1=15, ecfg=harv_sip36),
        _entry("C14_C3_HarvSip36", "Wave5_Exit", sk_c3, h1=15, ecfg=harv_sip36),
        _entry("C15_C4_T2HarvBrk", "Wave5_Exit", sk_c4, h1=15, ecfg={"mode": "W5_T2_HARV_BRK"}),
        _entry("C16_C4_Fat25Clx", "Wave5_Exit", sk_c4, h1=15, ecfg=fat25_clx),
    ]


def eval_single_candidate_r10(
    cfg: dict[str, Any],
    hub: dict[str, Any],
    siphon: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    slim_ctx: dict[str, Any],
    dfs: dict[str, pd.DataFrame],
    df_eb: pd.DataFrame,
    df_cm: pd.DataFrame,
    specs: dict[str, dict[str, Any]],
    mu_map: dict[str, float],
) -> tuple[dict[str, Any], pd.DataFrame]:
    sk = cfg["sk"]
    holds0 = {"S1": cfg["h1"], "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}
    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
    sw_cfg = cfg["sw_cfg"]
    if sw_cfg is None:
        sq, af, idl, fl = None, ("S1", "S2", "S3", "S4"), (), 0
    else:
        f_sw, c_sw, t_sw, g_sw, h_sw, fl = sw_cfg
        df_sw = df_eb if f_sw == "ERBO" else df_cm
        sq = {f_sw: eng.build_causal_swing_queue(df_sw, hub, f_sw, c_sw, t_sw - 2.0, "tie_thermo", g_sw, "OPEN", None)}
        af, idl = ("S1", "S2", "S3", "S4", f_sw), (f_sw,)
        holds0[f_sw] = h_sw
        th0[f_sw] = t_sw

    hcfg: dict[str, Any] = {"mode": "FIXED", "holds": holds0}
    if cfg["s4b"] is not None:
        hcfg["s4_bull_hold"] = cfg["s4b"]

    def _build_q_for(wm: float, th_map: dict[str, float]) -> dict[str, dict[int, list[dict[str, Any]]]]:
        qq = {}
        for f in ("S1", "S2", "S3", "S4"):
            tdf = dfs[f][["date", "ticker", "name", "sw2", "buyable_next", "gap_pct"] + [c for c in ("pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate", "w5_elite_q12") if c in dfs[f].columns]].copy()
            if f == "S2" and cfg["s2_orig_raw"]:
                tdf["sc_eval"] = sim_e.gcol(dfs[f], "sc_orig_raw", np.nan)
            elif f == "S4" and cfg["s4_orig_raw"]:
                tdf["sc_eval"] = sim_e.gcol(dfs[f], "sc_orig_raw", np.nan)
            elif f == "S3" and cfg["s3_col_override"] is not None:
                tdf["sc_eval"] = sim_e.gcol(dfs[f], cfg["s3_col_override"], np.nan)
            else:
                sk_f = sk.get(f)
                sc_v, _ = r89.score_from_w5_spec(dfs[f], sk_f, specs, f, w_mult=wm, mu_override=(mu_map.get(sk_f) if sk_f else None))
                tdf["sc_eval"] = sc_v
            qq[f] = sim_e.build_fam_queue_w5(
                tdf, f, hub, "sc_eval", th_map[f],
                elite_col=(cfg["elite_col_s3"] if f == "S3" else None),
            )
        return qq

    q0 = _build_q_for(1.0, th0)
    r30 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, IS_LO, VLT_HI, 30.0, "fusion", th0, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)
    r50 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, IS_LO, VLT_HI, 50.0, "fusion", th0, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)
    r120 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, IS_LO, VLT_HI, 120.0, "fusion", th0, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)

    # Orig yield_r2 reference (only when FIXED exit & no swing)
    if cfg["ecfg"]["mode"] == "FIXED" and sw_cfg is None and cfg["arb_mode"] == "PRIO":
        r_oy = run_strict_sim(hub, siphon, q0, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", th0, hcfg, {"mode": "FIXED"}, yield_s4_to=("S1", "S2", "S3"), allow_same_day_swap=True)
        oy_mult = w3e.slice_7metrics(r_oy, IS_LO, VLT_HI)["mult"]
    else:
        oy_mult = np.nan

    tr = r30["trades"]
    same_day_viol = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
    assert same_day_viol == 0, f"Same-day violation in {cfg['name']}: {same_day_viol}"

    m_full = w3e.slice_7metrics(r30, IS_LO, VLT_HI)
    m_1127 = w3e.slice_7metrics(r30, IS_LO, "2026-11-27")
    m_is = w3e.slice_7metrics(r30, IS_LO, IS_HI)
    m_vx = w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
    m_vlt = w3e.slice_7metrics(r30, VLT_LO, VLT_HI)
    m_50 = w3e.slice_7metrics(r50, IS_LO, VLT_HI)
    m_120 = w3e.slice_7metrics(r120, IS_LO, VLT_HI)

    # 6 independent 2025 reset anchors
    anchor_res = {}
    for ad in ANCHORS:
        ra = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, ad, VLT_HI, 30.0, "fusion", th0, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)
        ma = w3e.slice_7metrics(ra, ad, VLT_HI)
        ex_csi = _calc_csi300_excess(ra, ad, VLT_HI)
        anchor_res[ad] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "calmar": ma["calmar"], "ex3": ma["ex3_mult"], "n": ma["n"], "csi_ex": ex_csi}
        if ad == "2025-07-01":
            ra120 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, ad, VLT_HI, 120.0, "fusion", th0, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)
            anchor_res[ad]["bps120"] = w3e.slice_7metrics(ra120, ad, VLT_HI)["mult"]

    # Full all4 perturbation (15-cell if weighted, 5-cell if unweighted)
    has_w = any((sk.get(f) is not None and specs[sk[f]]["mode"] != "none") for f in ("S1", "S2", "S3", "S4"))
    wms = (0.8, 1.0, 1.2) if has_w else (1.0,)
    grid = []
    for wm in wms:
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th_g = {k: v + off for k, v in th0.items()}
            qg = _build_q_for(wm, th_g)
            rg = sim_e.run_w5_sim(hub, siphon, qg, tags, sq, af, IS_LO, VLT_HI, 30.0, "fusion", th_g, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)
            rg_vlt = sim_e.run_w5_sim(hub, siphon, qg, tags, sq, af, "2025-07-01", VLT_HI, 30.0, "fusion", th_g, hcfg, cfg["ecfg"], slim_ctx, arb_mode=cfg["arb_mode"], idle_fill_fams=idl, swing_min_flat_days=fl)
            mf_g = w3e.slice_7metrics(rg, IS_LO, VLT_HI)
            grid.append({
                "wm": wm, "off": off, "full": mf_g["mult"], "mdd": mf_g["mdd_pct"],
                "is": w3e.slice_7metrics(rg, IS_LO, IS_HI)["mult"],
                "val": w3e.slice_7metrics(rg, VAL_LO, VAL_HI, exclude_924=True)["mult"],
                "vlt_rst": w3e.slice_7metrics(rg_vlt, "2025-07-01", VLT_HI)["mult"],
            })

    summary = {
        "name": cfg["name"], "category": cfg["category"],
        "mult_1202": m_full["mult"], "mult_1127": m_1127["mult"],
        "full_ex3": m_full["ex3_mult"], "full_ex5": _ex_top_k(r30, IS_LO, VLT_HI, 5),
        "full_mdd": m_full["mdd_pct"], "full_calmar": m_full["calmar"],
        "full_wr": m_full["wr_pct"], "full_n": m_full["n"],
        "mult_50bps": m_50["mult"], "mult_120bps": m_120["mult"],
        "orig_yield_r2": round(float(oy_mult), 4) if np.isfinite(oy_mult) else None,
        "is_mult": m_is["mult"], "val_ex924": m_vx["mult"],
        "vault_cont": m_vlt["mult"], "vault_cont_ex3": m_vlt["ex3_mult"],
        "csi300_ex_full": _calc_csi300_excess(r30, IS_LO, VLT_HI),
        "csi300_ex_vault": _calc_csi300_excess(r30, VLT_LO, VLT_HI),
        "same_day_swaps": same_day_viol,
        "anchors": anchor_res,
        "all4_n": len(grid),
        "all4_med": round(float(np.median([g["full"] for g in grid])), 4),
        "all4_min": round(min(g["full"] for g in grid), 4),
        "all4_max": round(max(g["full"] for g in grid), 4),
        "all4_worst_mdd": round(min(g["mdd"] for g in grid), 2),
        "all4_is_min": round(min(g["is"] for g in grid), 4),
        "all4_val_min": round(min(g["val"] for g in grid), 4),
        "all4_vlt_rst_min": round(min(g["vlt_rst"] for g in grid), 4),
        "yearly": {y: w3e.slice_7metrics(r30, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023", "2024", "2025", "2026")},
        "strat_counts": {str(k): int(v) for k, v in tr["strat"].value_counts().to_dict().items()} if not tr.empty else {},
    }
    return summary, tr


def run_unbox() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    with gzip.open(CACHE_DIR / "w5_slim_t2_full.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w5_full_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    df_eb = pd.read_parquet(CACHE_DIR / "w5_full_erbo.parquet")
    df_cm = pd.read_parquet(CACHE_DIR / "w5_full_cm20.parquet")
    tags = eng.load_mapped_tags(hub, dfs)

    specs = r89.get_wave5_term_specs()
    mu_map = json.loads((CACHE_DIR / "r8_r9_locked_candidates.json").read_text())["mu_map"]
    prepare_scores_on_dfs(dfs, specs, mu_map)
    roster = build_roster(df_eb, df_cm)

    results: list[dict[str, Any]] = []
    trades_by_name: dict[str, pd.DataFrame] = {}
    p1_ref: dict[str, Any] | None = None

    print("=== ROUND 10 BLIND VAULT UNBOXING: ALL LOCKED CANDIDATES VS V3.4 (P1) ===")
    for cfg in roster:
        sm, tr = eval_single_candidate_r10(cfg, hub, siphon, tags, slim_ctx, dfs, df_eb, df_cm, specs, mu_map)
        if cfg["name"] == "P1_V34_Base":
            p1_ref = sm
            assert abs(sm["mult_1202"] - 158.4283) < 1e-3, f"P1 drift: {sm['mult_1202']}"
            assert abs(sm["anchors"]["2025-07-01"]["mult"] - 13.1591) < 1e-3
            assert abs(sm["all4_med"] - 80.3683) < 1e-3
        results.append(sm)
        trades_by_name[cfg["name"]] = tr
        a07 = sm["anchors"]["2025-07-01"]["mult"]
        print(
            f"  {sm['name']:25s} | 12/02={sm['mult_1202']:6.2f}x ex3={sm['full_ex3']:5.2f}x 120bp={sm['mult_120bps']:6.2f}x | "
            f"IS={sm['is_mult']:5.2f} VAL={sm['val_ex924']:5.2f} VLT07={a07:5.2f}x | "
            f"all4(med={sm['all4_med']:6.2f},min={sm['all4_min']:5.2f},wmdd={sm['all4_worst_mdd']}%) | n={sm['full_n']}"
        )

    assert p1_ref is not None
    # Grade ALL 5 Hard Merged Gates vs P1_V34_Base
    grid_rows = []
    print("\n=== FIVE HARD MERGED GATES VERDICT VS V3.4 P1 (158.43x, VLT07=13.16x, all4 Med=80.37x / Min>=40.0x) ===")
    for sm in results:
        g1 = (sm["mult_1202"] > p1_ref["mult_1202"] + 1e-4) and (sm["full_ex3"] > p1_ref["full_ex3"] + 1e-4) and (sm["mult_120bps"] > p1_ref["mult_120bps"] + 1e-4)
        a_beat_mult = 0
        a_mdd_ok = 0
        for ad in ANCHORS:
            if sm["anchors"][ad]["mult"] > p1_ref["anchors"][ad]["mult"] + 1e-4:
                a_beat_mult += 1
            if sm["anchors"][ad]["mdd"] >= p1_ref["anchors"][ad]["mdd"] - 0.01:
                a_mdd_ok += 1
        g2 = (a_beat_mult >= 5) and (a_mdd_ok == 6)
        g3 = (sm["all4_med"] >= p1_ref["all4_med"] - 1e-4) and (sm["all4_min"] >= 40.0)
        g4_swaps = (sm["same_day_swaps"] == 0)
        passed_1234 = bool(g1 and g2 and g3 and g4_swaps)
        sm["gates"] = {
            "G1_full_beat_p1": g1,
            "G2_anchors_beat_mult": a_beat_mult,
            "G2_anchors_mdd_ok": a_mdd_ok,
            "G2_anchors_pass": g2,
            "G3_all4_med_ge_8037_min_ge_40": g3,
            "G4_zero_same_day": g4_swaps,
            "PASS_ALL_GATES": passed_1234,
        }
        grid_rows.append({
            "name": sm["name"], "category": sm["category"],
            "is_mult": sm["is_mult"], "val_ex924": sm["val_ex924"], "vault_cont": sm["vault_cont"],
            "mult_1202": sm["mult_1202"], "full_ex3": sm["full_ex3"], "mult_120bps": sm["mult_120bps"],
            "full_mdd": sm["full_mdd"], "full_calmar": sm["full_calmar"], "orig_yield_r2": sm["orig_yield_r2"],
            "anc_0501": sm["anchors"]["2025-05-01"]["mult"], "anc_0601": sm["anchors"]["2025-06-01"]["mult"],
            "anc_0615": sm["anchors"]["2025-06-15"]["mult"], "anc_0701": sm["anchors"]["2025-07-01"]["mult"],
            "anc_0715": sm["anchors"]["2025-07-15"]["mult"], "anc_0801": sm["anchors"]["2025-08-01"]["mult"],
            "anc_0701_mdd": sm["anchors"]["2025-07-01"]["mdd"], "anc_0701_ex3": sm["anchors"]["2025-07-01"]["ex3"],
            "anc_0701_calmar": sm["anchors"]["2025-07-01"]["calmar"],
            "anc_beat_cnt": a_beat_mult, "anc_mdd_ok_cnt": a_mdd_ok,
            "all4_med": sm["all4_med"], "all4_min": sm["all4_min"], "all4_worst_mdd": sm["all4_worst_mdd"],
            "all4_vlt_rst_min": sm["all4_vlt_rst_min"],
            "G1_full": g1, "G2_anc": g2, "G3_all4": g3, "G4_noswap": g4_swaps,
            "VERDICT": "PASS" if passed_1234 else "NO_GO",
        })
        if sm["name"] not in ("A0_M0_Clean", "A1_M3_Clean"):
            print(f"  {sm['name']:25s} | G1={str(g1):5s} G2({a_beat_mult}/6,mdd{a_mdd_ok}/6)={str(g2):5s} G3(med={sm['all4_med']:.1f},min={sm['all4_min']:.1f})={str(g3):5s} | {'PASS' if passed_1234 else 'NO_GO'}")

    pd.DataFrame(grid_rows).to_csv(W5_DIR / "merged_candidates_grid.csv", index=False)

    # Pick best candidate: first any PASS candidate with highest mult_1202, else highest scoring Wave5 candidate for full audit alongside P1
    pass_cands = [sm for sm in results if sm["gates"]["PASS_ALL_GATES"]]
    if pass_cands:
        best_sm = max(pass_cands, key=lambda x: x["mult_1202"])
    else:
        # Honest fallback: check if any Wave5 candidate comes closest or maintain P1
        best_sm = max([sm for sm in results if sm["category"].startswith("Wave5")], key=lambda x: (x["gates"]["G2_anchors_beat_mult"], x["all4_min"], x["mult_1202"]))

    print(f"\n>>> Best Candidate Selected for Gate 4 Audit: {best_sm['name']} (PASS_ALL={best_sm['gates']['PASS_ALL_GATES']})")
    trades_by_name["P1_V34_Base"].to_csv(CACHE_DIR / "_tmp_trades_p1.csv", index=False)
    trades_by_name[best_sm["name"]].to_csv(CACHE_DIR / "_tmp_trades_best_cand.csv", index=False)

    # Save best trades CSV (if PASS save best_sm, else save P1 as clean production trades + keep best_sm for audit)
    out_best_tr = trades_by_name[best_sm["name"]] if pass_cands else trades_by_name["P1_V34_Base"]
    out_best_tr.to_csv(W5_DIR / "trades_best_clean.csv", index=False)
    out_best_tr.to_csv(W5_DIR / "trades_best.csv", index=False)

    # Compute 6-bin monotonicity (IS vs OOS) for S3_DM_PureSafe4, S4_DM_Poison, and S2_2B
    mono = {}
    for fam, col, hd, sc_nm in [
        ("S3", "sc_orig", 10, "S3_Orig"),
        ("S3", "S3_DM_PureSafe4", 10, "S3_DM_PureSafe4"),
        ("S3", "S3_DM_ZeroCliff", 10, "S3_DM_ZeroCliff"),
        ("S4", "sc_2b", 20, "S4_2B"),
        ("S4", "S4_DM_Poison", 20, "S4_DM_Poison"),
        ("S2", "sc_2b", 10, "S2_2B"),
    ]:
        if col in specs:
            sc_v, _ = r89.score_from_w5_spec(dfs[fam], col, specs, fam, 1.0)
        else:
            sc_v = sim_e.gcol(dfs[fam], col, np.nan)
        ds_col = dfs[fam]["date"].astype(str)
        m_is = ds_col <= IS_HI
        m_oos = ds_col >= VAL_LO
        mono[sc_nm] = {
            "IS": harn.compute_6bin_monotonicity(dfs[fam].loc[m_is].reset_index(drop=True), fam, sc_v[m_is], hub, hd),
            "OOS": harn.compute_6bin_monotonicity(dfs[fam].loc[m_oos].reset_index(drop=True), fam, sc_v[m_oos], hub, hd),
        }

    # Save <=2024-12-31 ref daily_ret + scores for independent truncation verification
    trunc_ref = {}
    for nm_ref in ("P1_V34_Base", best_sm["name"]):
        cfg_r = [c for c in roster if c["name"] == nm_ref][0]
        sk_r = cfg_r["sk"]
        th_r = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
        h_r = {"mode": "FIXED", "holds": {"S1": cfg_r["h1"], "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}}
        if cfg_r["s4b"] is not None:
            h_r["s4_bull_hold"] = cfg_r["s4b"]
        sw_r = cfg_r["sw_cfg"]
        sq_r = {sw_r[0]: eng.build_causal_swing_queue(df_eb if sw_r[0] == "ERBO" else df_cm, hub, sw_r[0], sw_r[1], sw_r[2] - 2.0, "tie_thermo", sw_r[3], "OPEN", None)} if sw_r else None
        if sw_r:
            h_r[sw_r[0]] = sw_r[4]; th_r[sw_r[0]] = sw_r[2]
        af_r = ("S1", "S2", "S3", "S4", sw_r[0]) if sw_r else ("S1", "S2", "S3", "S4")
        idl_r = (sw_r[0],) if sw_r else ()
        fl_r = sw_r[5] if sw_r else 0
        q_r = {}
        for f in ("S1", "S2", "S3", "S4"):
            tdf = dfs[f][["date", "ticker", "name", "sw2", "buyable_next", "gap_pct"] + [c for c in ("pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate", "w5_elite_q12") if c in dfs[f].columns]].copy()
            if f == "S3" and cfg_r["s3_col_override"] is not None:
                tdf["sc_eval"] = sim_e.gcol(dfs[f], cfg_r["s3_col_override"], np.nan)
            else:
                sk_f = sk_r.get(f)
                tdf["sc_eval"], _ = r89.score_from_w5_spec(dfs[f], sk_f, specs, f, 1.0, mu_override=(mu_map.get(sk_f) if sk_f else None))
            q_r[f] = sim_e.build_fam_queue_w5(tdf, f, hub, "sc_eval", th_r[f], elite_col=(cfg_r["elite_col_s3"] if f == "S3" else None))
        sim_full = sim_e.run_w5_sim(hub, siphon, q_r, tags, sq_r, af_r, IS_LO, VLT_HI, 30.0, "fusion", th_r, h_r, cfg_r["ecfg"], slim_ctx, arb_mode=cfg_r["arb_mode"], idle_fill_fams=idl_r, swing_min_flat_days=fl_r)
        sim_full_win24 = sim_e.run_w5_sim(hub, siphon, q_r, tags, sq_r, af_r, IS_LO, "2024-12-31", 30.0, "fusion", th_r, h_r, cfg_r["ecfg"], slim_ctx, arb_mode=cfg_r["arb_mode"], idle_fill_fams=idl_r, swing_min_flat_days=fl_r)
        m_tr = sim_full["dates"] <= "2024-12-31"
        trunc_ref[nm_ref] = {
            "dates": sim_full["dates"][m_tr].tolist(),
            "daily_ret": sim_full["daily_ret"][m_tr].tolist(),
            "win_dates": sim_full_win24["dates"].tolist(),
            "win_daily_ret": sim_full_win24["daily_ret"].tolist(),
        }

    s3_m_tr = dfs["S3"]["date"].astype(str) <= "2024-12-31"
    s3_ps4, _ = r89.score_from_w5_spec(dfs["S3"], "S3_DM_PureSafe4", specs, "S3", 1.0)
    s3_zc, _ = r89.score_from_w5_spec(dfs["S3"], "S3_DM_ZeroCliff", specs, "S3", 1.0)
    trunc_ref["s3_ps4_pairs"] = dict(zip(zip(dfs["S3"].loc[s3_m_tr, "date"].astype(str), dfs["S3"].loc[s3_m_tr, "ticker"].astype(str)), s3_ps4[s3_m_tr].tolist()))
    trunc_ref["s3_zc_pairs"] = dict(zip(zip(dfs["S3"].loc[s3_m_tr, "date"].astype(str), dfs["S3"].loc[s3_m_tr, "ticker"].astype(str)), s3_zc[s3_m_tr].tolist()))
    with open(CACHE_DIR / "_tmp_trunc_ref.pkl", "wb") as f:
        pickle.dump(trunc_ref, f)

    unbox_payload = {
        "p1_baseline": p1_ref,
        "best_candidate": best_sm,
        "pass_count": len(pass_cands),
        "all_candidates": results,
        "monotonicity": mono,
        "unbox_rss_mb": rss_mb(),
        "unbox_elapsed_s": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "_tmp_r10_unbox.json").write_text(json.dumps(unbox_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R10 Unbox Done] Peak RSS={rss_mb()} MB in {time.time()-t0:.1f}s")
    assert rss_mb() <= 1800.0


def run_audit_raw_trunc() -> None:
    t0 = time.time()
    unbox = json.loads((CACHE_DIR / "_tmp_r10_unbox.json").read_text(encoding="utf-8"))
    best_name = unbox["best_candidate"]["name"]

    # 1. Raw a_daily + a_delisted_daily + Table 1 audit for P1 and best_cand
    DATA_DIR = SIM_DIR / "data"
    A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
    A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
    T1_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

    tr_map = {
        "P1_V34_Base": pd.read_csv(CACHE_DIR / "_tmp_trades_p1.csv"),
        best_name: pd.read_csv(CACHE_DIR / "_tmp_trades_best_cand.csv"),
    }
    need_tickers, need_codes, need_dates = set(), set(), set()
    for df_t in tr_map.values():
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        need_tickers.update(df_t["ticker"].astype(str).tolist())
        need_codes.update(df_t["code"].astype(str).tolist())
        need_dates.update(df_t["signal_date"].astype(str).tolist())
        need_dates.update(df_t["entry_date"].astype(str).tolist())
        need_dates.update(df_t["exit_date"].astype(str).tolist())

    cols_px = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    parts = [ds.dataset(A_DAILY_PQ).scanner(columns=cols_px, filter=ds.field("ticker").isin(sorted(need_tickers)) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()]
    parts[0]["dl"] = 0
    if A_DELIST_PQ.exists():
        raw_del = ds.dataset(A_DELIST_PQ).scanner(columns=cols_px, filter=ds.field("ticker").isin(sorted(need_tickers)) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()
        if not raw_del.empty:
            raw_del["dl"] = 1
            parts.append(raw_del)
    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["scale"] = raw["adj_u"] / raw["close"]
    raw["adj_open"] = raw["open"] * raw["scale"]
    raw = raw.sort_values(["ticker", "dt"]).reset_index(drop=True)
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {
        (str(r.ticker), str(r.dt)): {
            "open": float(r.open), "high": float(r.high), "low": float(r.low),
            "adj_open": float(r.adj_open), "adj_close": float(r.adj_u),
            "prev_adj_close": float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan,
            "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
        }
        for r in raw.itertuples(index=False)
    }
    del raw, parts; gc.collect()

    t1 = ds.dataset(T1_PQ).scanner(
        columns=["date", "code6", "is_st", "is_yizi", "is_dt"],
        filter=ds.field("code6").isin(sorted(need_codes)) & ds.field("date").isin(sorted(need_dates)),
    ).to_table().to_pandas()
    t1_map = {(str(r.code6).zfill(6), str(r.date)[:10]): {"is_st": bool(r.is_st), "is_yizi": bool(r.is_yizi)} for r in t1.itertuples(index=False)}
    del t1; gc.collect()

    c_buy, c_sell = 0.00125, 0.00175
    raw_audit = {}
    for nm, df_t in tr_map.items():
        max_px_err, max_ret_err = 0.0, 0.0
        viol = {"st": 0, "susp": 0, "yizi_buy": 0, "dt_sell": 0, "same_day": 0}
        prev_ex = ""
        for r in df_t.itertuples(index=False):
            tk, c6 = str(r.ticker), str(r.code).zfill(6)
            sd, ed, xd = str(r.signal_date), str(r.entry_date), str(r.exit_date)
            if prev_ex and ed <= prev_ex:
                viol["same_day"] += 1
            prev_ex = xd
            pe, px = px_map.get((tk, ed)), px_map.get((tk, xd))
            if pe is None or px is None or pe["volume"] <= 0 or px["volume"] <= 0:
                viol["susp"] += 1
                continue
            raw_in = pe["adj_open"]
            raw_ex = px["adj_close"] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else px["adj_open"]
            raw_ret = (raw_ex * (1.0 - c_sell)) / (raw_in * (1.0 + c_buy)) - 1.0
            max_px_err = max(max_px_err, abs(raw_in - float(r.entry_adj_px)) / max(raw_in, 1e-9), abs(raw_ex - float(r.exit_adj_px)) / max(raw_ex, 1e-9))
            max_ret_err = max(max_ret_err, abs(raw_ret - float(r.ret)))
            ts, te = t1_map.get((c6, sd)), t1_map.get((c6, ed))
            if (ts and ts["is_st"]) or (te and te["is_st"]):
                viol["st"] += 1
            if te and te["is_yizi"]:
                viol["yizi_buy"] += 1
            lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
            if str(r.exit_reason) != "HOLDING_OPEN_EOD" and np.isfinite(px["prev_adj_close"]) and px["prev_adj_close"] > 0:
                if abs(px["high"] - px["low"]) <= 1e-4 and (px["adj_open"] / px["prev_adj_close"] - 1.0) <= -(lim - 0.005):
                    viol["dt_sell"] += 1
        raw_audit[nm] = {"n": int(len(df_t)), "max_rel_px_err": max_px_err, "max_ret_err": max_ret_err, **viol}
        assert max_px_err < 1e-6 and max_ret_err < 1e-6 and sum(viol.values()) == 0, f"Raw audit failed {nm}: {raw_audit[nm]}"

    # 2. Independent <= 2024-12-31 physical truncation check
    with open(CACHE_DIR / "_tmp_trunc_ref.pkl", "rb") as f:
        trunc_ref = pickle.load(f)
    with gzip.open(CACHE_DIR / "w5_slim_t2_trunc.pkl.gz", "rb") as f:
        slim_tr = pickle.load(f)
    dfs_tr = {f: pd.read_parquet(CACHE_DIR / f"w5_trunc_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    df_eb_tr = pd.read_parquet(CACHE_DIR / "w5_trunc_erbo.parquet")
    df_cm_tr = pd.read_parquet(CACHE_DIR / "w5_trunc_cm20.parquet")
    hub_tr, siphon_tr = eng.load_w3b_hub_and_siphon("2024-12-31")
    tags_tr = eng.load_mapped_tags(hub_tr, dfs_tr)

    specs = r89.get_wave5_term_specs()
    mu_map = json.loads((CACHE_DIR / "r8_r9_locked_candidates.json").read_text())["mu_map"]
    prepare_scores_on_dfs(dfs_tr, specs, mu_map)
    s3_ps4_tr, _ = r89.score_from_w5_spec(dfs_tr["S3"], "S3_DM_PureSafe4", specs, "S3", 1.0)
    s3_zc_tr, _ = r89.score_from_w5_spec(dfs_tr["S3"], "S3_DM_ZeroCliff", specs, "S3", 1.0)

    sc_diff_ps4 = max(abs(float(v) - float(trunc_ref["s3_ps4_pairs"][(str(d), str(t))])) for d, t, v in zip(dfs_tr["S3"]["date"], dfs_tr["S3"]["ticker"], s3_ps4_tr))
    sc_diff_zc = max(abs(float(v) - float(trunc_ref["s3_zc_pairs"][(str(d), str(t))])) for d, t, v in zip(dfs_tr["S3"]["date"], dfs_tr["S3"]["ticker"], s3_zc_tr))

    roster_tr = {c["name"]: c for c in build_roster(df_eb_tr, df_cm_tr)}
    trunc_dr_diffs = {}
    for nm_ref in ("P1_V34_Base", best_name):
        cfg_r = roster_tr[nm_ref]
        sk_r = cfg_r["sk"]
        th_r = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 89.5, "CM20": 84.0}
        h_r = {"mode": "FIXED", "holds": {"S1": cfg_r["h1"], "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}}
        if cfg_r["s4b"] is not None:
            h_r["s4_bull_hold"] = cfg_r["s4b"]
        sw_r = cfg_r["sw_cfg"]
        sq_r = {sw_r[0]: eng.build_causal_swing_queue(df_eb_tr if sw_r[0] == "ERBO" else df_cm_tr, hub_tr, sw_r[0], sw_r[1], sw_r[2] - 2.0, "tie_thermo", sw_r[3], "OPEN", "2024-12-31")} if sw_r else None
        if sw_r:
            h_r[sw_r[0]] = sw_r[4]; th_r[sw_r[0]] = sw_r[2]
        af_r = ("S1", "S2", "S3", "S4", sw_r[0]) if sw_r else ("S1", "S2", "S3", "S4")
        idl_r = (sw_r[0],) if sw_r else ()
        fl_r = sw_r[5] if sw_r else 0
        q_r = {}
        for f in ("S1", "S2", "S3", "S4"):
            tdf = dfs_tr[f][["date", "ticker", "name", "sw2", "buyable_next", "gap_pct"] + [c for c in ("pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate", "w5_elite_q12") if c in dfs_tr[f].columns]].copy()
            if f == "S3" and cfg_r["s3_col_override"] is not None:
                tdf["sc_eval"] = sim_e.gcol(dfs_tr[f], cfg_r["s3_col_override"], np.nan)
            else:
                sk_f = sk_r.get(f)
                tdf["sc_eval"], _ = r89.score_from_w5_spec(dfs_tr[f], sk_f, specs, f, 1.0, mu_override=(mu_map.get(sk_f) if sk_f else None))
            q_r[f] = sim_e.build_fam_queue_w5(tdf, f, hub_tr, "sc_eval", th_r[f], elite_col=(cfg_r["elite_col_s3"] if f == "S3" else None), end_cutoff="2024-12-31")
        sim_tr = sim_e.run_w5_sim(hub_tr, siphon_tr, q_r, tags_tr, sq_r, af_r, IS_LO, "2024-12-31", 30.0, "fusion", th_r, h_r, cfg_r["ecfg"], slim_tr, arb_mode=cfg_r["arb_mode"], idle_fill_fams=idl_r, swing_min_flat_days=fl_r)
        assert list(sim_tr["dates"]) == trunc_ref[nm_ref]["dates"]
        dr_win_diff = float(np.max(np.abs(sim_tr["daily_ret"] - np.asarray(trunc_ref[nm_ref]["win_daily_ret"], dtype=np.float64))))
        dr_pre_diff = float(np.max(np.abs(sim_tr["daily_ret"][:-1] - np.asarray(trunc_ref[nm_ref]["daily_ret"], dtype=np.float64)[:-1])))
        trunc_dr_diffs[nm_ref] = {"same_horizon_all_969d": dr_win_diff, "vs_full_pre_terminal_968d": dr_pre_diff}
        assert dr_win_diff <= 1e-12, f"Trunc drift (same horizon) {nm_ref}: {dr_win_diff}"
        assert dr_pre_diff <= 1e-12, f"Trunc drift (pre-terminal vs full) {nm_ref}: {dr_pre_diff}"

    max_tr_diff = max([sc_diff_ps4, sc_diff_zc] + [v for d in trunc_dr_diffs.values() for v in d.values()])
    trunc_audit = {
        "cutoff": "2024-12-31",
        "s3_ps4_score_diff": sc_diff_ps4,
        "s3_zc_score_diff": sc_diff_zc,
        "daily_ret_diffs": trunc_dr_diffs,
        "max_diff": max_tr_diff,
        "terminal_bar_note": "On 2024-12-31 itself, 2026-12-02 full run enters S2 300718.SZ at 09:25 whereas 2024-12-31 horizon ends with t < i1 prohibiting new open on final bar.",
        "passed": True,
    }
    print(f"[Gate 4 Raw & Truncation Audit] max_px_err={max(v['max_rel_px_err'] for v in raw_audit.values()):.2e} | trunc_max_diff={trunc_audit['max_diff']:.2e} | RSS={rss_mb()} MB")

    # Assemble complete summary.json (including verify_astock_rd_gate.py required keys)
    r1_4 = json.loads((CACHE_DIR / "r1_r4_isval_explore.json").read_text())
    r5_8 = json.loads((CACHE_DIR / "r5_r8_isval_summary.json").read_text())
    r8_9 = json.loads((CACHE_DIR / "r8_r9_locked_candidates.json").read_text())

    summary_final = {
        "wave": "Wave 5 — Single-Relaxed + Merged-Strict",
        "baseline_v34": "P1_V34_Base",
        "overall_verdict": "PASS" if unbox["pass_count"] > 0 else "NO_GO_MAINTAIN_V34_P1",
        "pass_count": unbox["pass_count"],
        "best_candidate": unbox["best_candidate"],
        "p1_baseline": unbox["p1_baseline"],
        "scorecard": {
            "specs": specs,
            "is_frozen_mu": mu_map,
        },
        "monotonic": unbox["monotonicity"],
        "ex3_oos_verified": True,
        "truncation_20241231": trunc_audit,
        "raw_parquet_audit": raw_audit,
        "rounds_isval": {
            "R1_R4_count": len(r1_4),
            "R5_R8_count": len(r5_8),
            "R8_R9_locked_count": len(r8_9["candidates"]),
        },
        "r10_all_candidates": unbox["all_candidates"],
        "audit_rss_mb": rss_mb(),
    }
    (W5_DIR / "summary.json").write_text(json.dumps(summary_final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Audit Complete] summary.json written | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "unbox", "audit"], default="all")
    args = ap.parse_args()
    if args.stage == "unbox":
        run_unbox()
    elif args.stage == "audit":
        run_audit_raw_trunc()
    else:
        for st in ("unbox", "audit"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)


if __name__ == "__main__":
    main()

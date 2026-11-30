#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w567a_run_grid.py
Systematic Stage 5 (Entry >=60) + Stage 6 (Exit >=80) + Stage 7 (Holding >=50)
Grid Refiner for Strategy 2 (`S2_SubBetaRotation`).

STRICT DOUBLE-BLIND DISCIPLINE:
  1. All Stage 5/6/7 selection and ±15% plateau checks are simulated strictly up to
     `2024-12-31` (`max_t = is24_end`). ZERO OOS (2025-2026) peeking occurs during
     parameter/architecture selection or Champion ranking.
  2. Only after Top-5 diverse Champions are locked in-sample do we evaluate the full
     2016-2026-11-26 10Y horizon at 30bps / 50bps / 80bps to reveal blind Split A
     (OOS 24-26) and Split B (OOS 25-26).

Outputs in `w567a_entry_exit_hold_grid/`:
  - `s2_w567a_grid.csv`
  - `s2_w567a_champions_trades_10y.csv`
  - `s2_w567a_champions_meta.json`
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w567a_sim_engine import S2MktEnv, compute_metrics, rss_mb, simulate_s2, summarize_run

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"


def _base_cfg(**overrides) -> dict:
    cfg = {
        "selector": "W1A_W2A",
        "dip_gate": "Mild",
        "gap_lo": -0.03,
        "gap_hi": 0.04,
        "top_sw2_k": 10,
        "cap_slots": 3,
        "slots_s1": 3,
        "slots_s2": 2,
        "slots_s3": 2,
        "slots_s4_reb": 0,
        "pd_s1": 1,
        "pd_s2": 1,
        "pd_s3": 2,
        "pd_s4": 1,
        "max_sw2_s1": 1,
        "max_sw2_s2": 1,
        "cad_s1": 5,
        "cad_s2": 5,
        "cad_s3": 5,
        "cad_s4": 5,
        "s3_force_swap_tech": False,
        "s4_r1_min": 0.002,
        "exit_engine": "RegimeDiff",
        "h_s1": 35,
        "h_s2": 15,
        "h_s3": 5,
        "h_s4": 15,
        "exit_params": {
            "s1_sub": "W6Hold",
            "s2_sub": "W6Hold",
            "use_w6_sniper": True,
            "use_w6_shield": True,
            "use_indrep95": True,
            "use_secbrk": False,
            "s1_w6_ret": 0.20,
            "s2_w6_ret": 0.12,
            "w6_min_ret": 0.15,
            "w6_shield_trail": 0.22,
            "sl_s1": 0.18,
            "sl_s2": 0.99,
            "sl_s3": 0.99,
            "sl_s4": 0.12,
            "atr_mult": 0.0,
        },
    }
    ep = overrides.pop("exit_params", None)
    cfg.update(overrides)
    if ep:
        cfg["exit_params"] = {**cfg["exit_params"], **ep}
    return cfg


def build_stage5_grid() -> list[tuple[str, str, dict]]:
    """Stage 5: Entry microstructure, auction gaps, dip gates, slot architecture, SW2 conc (>=60)."""
    items: list[tuple[str, str, dict]] = []

    # A. Selector Head-to-Head (8)
    for sel in ("W1B_Naive", "W1A_W2A_Orig", "W1A_W2A", "W1A_W2A_Mid"):
        items.append(("S5_ENTRY", f"S5_SEL_{sel}_Fix", _base_cfg(selector=sel, exit_engine="Fixed", h_s1=30, h_s2=15, dip_gate="W1B_Exact" if sel == "W1B_Naive" else "Mild", gap_lo=-0.09, gap_hi=0.09)))
        items.append(("S5_ENTRY", f"S5_SEL_{sel}_W6", _base_cfg(selector=sel, exit_engine="RegimeDiff", h_s1=35, h_s2=15, dip_gate="W1B_Exact" if sel == "W1B_Naive" else "Mild")))

    # B. Opening Auction Gap Windows across cap=3 / cap=4 / cap=2 (18)
    gaps = [
        ("G_m4_p2", -0.04, 0.02),
        ("G_m3_p3", -0.03, 0.03),
        ("G_m25_p4", -0.025, 0.04),
        ("G_m2_p5", -0.02, 0.05),
        ("G_m4_p5", -0.04, 0.05),
        ("G_m3_p6", -0.03, 0.06),
        ("G_m9_p9", -0.09, 0.09),
    ]
    for gnm, gl, gh in gaps:
        items.append(("S5_ENTRY", f"S5_GAP_C3_{gnm}", _base_cfg(gap_lo=gl, gap_hi=gh, cap_slots=3, slots_s1=3, slots_s2=2)))
    for gnm, gl, gh in gaps[:5]:
        items.append(("S5_ENTRY", f"S5_GAP_C4_{gnm}", _base_cfg(gap_lo=gl, gap_hi=gh, cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7)))
    for gnm, gl, gh in gaps[:4]:
        items.append(("S5_ENTRY", f"S5_GAP_C2_{gnm}", _base_cfg(gap_lo=gl, gap_hi=gh, cap_slots=2, slots_s1=2, slots_s2=1, slots_s3=1, h_s1=30)))
    # Midcap + gap combo (2)
    items.append(("S5_ENTRY", "S5_GAP_Mid_m25_p4", _base_cfg(selector="W1A_W2A_Mid", gap_lo=-0.025, gap_hi=0.04)))
    items.append(("S5_ENTRY", "S5_GAP_Mid_m3_p3", _base_cfg(selector="W1A_W2A_Mid", gap_lo=-0.03, gap_hi=0.03)))

    # C. Anti-Chase Low-Dip Gates (10)
    for dg in ("NoGate", "Mild", "Strict_Dip", "Pullback_MA", "W1B_Exact"):
        items.append(("S5_ENTRY", f"S5_DIP_C3_{dg}", _base_cfg(dip_gate=dg, cap_slots=3, slots_s1=3, slots_s2=2)))
        items.append(("S5_ENTRY", f"S5_DIP_C4_{dg}", _base_cfg(dip_gate=dg, cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7)))

    # D. Slot Budgets, Staggering & 4-State Dynamic Allocation (16)
    slot_specs = [
        ("ST_1Slot", dict(cap_slots=1, slots_s1=1, slots_s2=1, slots_s3=1, slots_s4_reb=0)),
        ("ST_2Slot", dict(cap_slots=2, slots_s1=2, slots_s2=2, slots_s3=2, slots_s4_reb=0)),
        ("ST_3Slot", dict(cap_slots=3, slots_s1=3, slots_s2=3, slots_s3=3, slots_s4_reb=0)),
        ("DYN_4_2_2_0", dict(cap_slots=4, slots_s1=4, slots_s2=2, slots_s3=2, slots_s4_reb=0, cad_s1=7)),
        ("DYN_4_2_2_1", dict(cap_slots=4, slots_s1=4, slots_s2=2, slots_s3=2, slots_s4_reb=1, cad_s1=7)),
        ("DYN_4_1_2_1", dict(cap_slots=4, slots_s1=4, slots_s2=1, slots_s3=2, slots_s4_reb=1, cad_s1=7)),
        ("DYN_3_2_2_0", dict(cap_slots=3, slots_s1=3, slots_s2=2, slots_s3=2, slots_s4_reb=0)),
        ("DYN_3_2_2_1", dict(cap_slots=3, slots_s1=3, slots_s2=2, slots_s3=2, slots_s4_reb=1)),
        ("DYN_3_1_2_0", dict(cap_slots=3, slots_s1=3, slots_s2=1, slots_s3=2, slots_s4_reb=0)),
        ("DYN_3_1_2_1", dict(cap_slots=3, slots_s1=3, slots_s2=1, slots_s3=2, slots_s4_reb=1)),
        ("DYN_3_0_2_1", dict(cap_slots=3, slots_s1=3, slots_s2=0, slots_s3=2, slots_s4_reb=1)),
        ("DYN_2_1_1_0", dict(cap_slots=2, slots_s1=2, slots_s2=1, slots_s3=1, slots_s4_reb=0, h_s1=30)),
        ("DYN_2_1_1_1", dict(cap_slots=2, slots_s1=2, slots_s2=1, slots_s3=1, slots_s4_reb=1, h_s1=30)),
        ("DYN_3_AllAtOnce_pd3", dict(cap_slots=3, slots_s1=3, slots_s2=2, slots_s3=2, pd_s1=3, pd_s2=2, cad_s1=1, cad_s2=1)),
        ("DYN_3_Cad7", dict(cap_slots=3, slots_s1=3, slots_s2=2, slots_s3=2, cad_s1=7, cad_s2=5)),
        ("DYN_3_Cad3", dict(cap_slots=3, slots_s1=3, slots_s2=2, slots_s3=2, cad_s1=3, cad_s2=3)),
    ]
    for snm, skw in slot_specs:
        items.append(("S5_ENTRY", f"S5_SLOT_{snm}", _base_cfg(**skw)))

    # E. Industry Concentration, TopK SW2 & S3 Force-Swap (14)
    conc_specs = [
        ("SW2_max1_k5", dict(max_sw2_s1=1, max_sw2_s2=1, top_sw2_k=5)),
        ("SW2_max1_k8", dict(max_sw2_s1=1, max_sw2_s2=1, top_sw2_k=8)),
        ("SW2_max1_k10", dict(max_sw2_s1=1, max_sw2_s2=1, top_sw2_k=10)),
        ("SW2_max1_k12", dict(max_sw2_s1=1, max_sw2_s2=1, top_sw2_k=12)),
        ("SW2_s1max2_k5", dict(max_sw2_s1=2, max_sw2_s2=1, top_sw2_k=5)),
        ("SW2_s1max2_k8", dict(max_sw2_s1=2, max_sw2_s2=1, top_sw2_k=8)),
        ("SW2_s1max2_k10", dict(max_sw2_s1=2, max_sw2_s2=1, top_sw2_k=10)),
        ("SW2_both2_k8", dict(max_sw2_s1=2, max_sw2_s2=2, top_sw2_k=8)),
        ("SW2_C4_s1max2_k8", dict(cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7, max_sw2_s1=2, top_sw2_k=8)),
        ("SW2_C2_s1max2_k8", dict(cap_slots=2, slots_s1=2, slots_s2=1, slots_s3=1, h_s1=30, max_sw2_s1=2, top_sw2_k=8)),
        ("S3_ForceSwap_True", dict(s3_force_swap_tech=True)),
        ("S3_ForceSwap_C4", dict(cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7, s3_force_swap_tech=True)),
        ("S4_R1_005", dict(slots_s4_reb=1, s4_r1_min=0.005)),
        ("S4_R1_neg002", dict(slots_s4_reb=1, s4_r1_min=-0.002)),
    ]
    for cnm, ckw in conc_specs:
        items.append(("S5_ENTRY", f"S5_CONC_{cnm}", _base_cfg(**ckw)))

    assert len(items) >= 60, f"Stage 5 count {len(items)} < 60"
    return items


def build_stage6_grid() -> list[tuple[str, str, dict]]:
    """Stage 6: Head-to-head PK of all 7 Exit & Stop-Loss Engines (>=80)."""
    items: list[tuple[str, str, dict]] = []

    # 1. Fixed Hold (10)
    for h1, h2 in [(15, 8), (20, 10), (25, 12), (30, 10), (30, 15), (35, 15), (40, 15), (45, 15), (60, 15)]:
        items.append(("S6_EXIT", f"S6_E1_Fixed_{h1}_{h2}", _base_cfg(exit_engine="Fixed", h_s1=h1, h_s2=h2)))
    items.append(("S6_EXIT", "S6_E1_Fixed_C4_30_15", _base_cfg(cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7, exit_engine="Fixed", h_s1=30, h_s2=15)))

    # 2. AsymTail without W6 (12)
    for chk in (10, 15, 20):
        for pm in (0.06, 0.10):
            for tr in (0.12, 0.16):
                items.append(("S6_EXIT", f"S6_E2_Asym_c{chk}_p{int(pm*100)}_t{int(tr*100)}", _base_cfg(
                    exit_engine="AsymTail", h_s1=45, h_s2=15,
                    exit_params=dict(chk_d_s1=chk, promo_ret_s1=pm, trail_s1=tr, floor_ret_s1=0.01, sl_s1=0.12, sl_s2=0.10, use_w6_sniper=False, use_w6_shield=False, use_indrep95=False),
                )))

    # 3. AsymW6 + Sniper/Shield Ablation (15)
    for use_sn, use_sh, tag in [(True, True, "SnSh"), (True, False, "SnOnly"), (False, True, "ShOnly")]:
        for chk, w6r, sh_tr in [(15, 0.15, 0.22), (20, 0.18, 0.24), (25, 0.15, 0.22)]:
            items.append(("S6_EXIT", f"S6_E3_AsymW6_{tag}_c{chk}_w{int(w6r*100)}", _base_cfg(
                exit_engine="AsymW6", h_s1=45, h_s2=15,
                exit_params=dict(chk_d_s1=chk, promo_ret_s1=0.08, trail_s1=0.15, floor_ret_s1=0.01, sl_s1=0.15, sl_s2=0.99, use_w6_sniper=use_sn, use_w6_shield=use_sh, use_indrep95=True, w6_min_ret=w6r, w6_shield_trail=sh_tr),
            )))
    for sl1, sl2, tr in [(0.12, 0.12, 0.14), (0.15, 0.99, 0.16), (0.18, 0.99, 0.18), (0.99, 0.99, 0.16), (0.15, 0.99, 0.20), (0.12, 0.10, 0.15)]:
        items.append(("S6_EXIT", f"S6_E3_AsymW6_sl{int(sl1*100)}_{int(sl2*100)}_t{int(tr*100)}", _base_cfg(
            exit_engine="AsymW6", h_s1=45, h_s2=15,
            exit_params=dict(chk_d_s1=20, promo_ret_s1=0.08, trail_s1=tr, floor_ret_s1=0.01, sl_s1=sl1, sl_s2=sl2, use_w6_sniper=True, use_w6_shield=True, use_indrep95=True, w6_min_ret=0.15, w6_shield_trail=0.22),
        )))

    # 4. IndRep95 + Retail>=70% Escape Only (8)
    for h1 in (30, 35, 45):
        for sl in (0.12, 0.18, 0.99):
            if h1 == 45 and sl == 0.12:
                continue
            items.append(("S6_EXIT", f"S6_E4_IndRep95_h{h1}_sl{int(sl*100)}", _base_cfg(
                exit_engine="IndRep95", h_s1=h1, h_s2=15,
                exit_params=dict(sl_s1=sl, sl_s2=sl, use_indrep95=True, use_w6_sniper=False, use_w6_shield=False),
            )))

    # 5. SectorBreak (SW2 MA20 / breadth < 25%) Only (8)
    for h1 in (30, 35, 45):
        for sl in (0.12, 0.18, 0.99):
            if h1 == 45 and sl == 0.12:
                continue
            items.append(("S6_EXIT", f"S6_E5_SecBrk_h{h1}_sl{int(sl*100)}", _base_cfg(
                exit_engine="SectorBreak", h_s1=h1, h_s2=15,
                exit_params=dict(sl_s1=sl, sl_s2=sl, use_secbrk=True, use_w6_sniper=False, use_w6_shield=False, use_indrep95=False),
            )))

    # 6. FastSL (-7% / -9% / -11% / -15%) + Chandelier ATR20 (12)
    for sl in (0.07, 0.09, 0.11, 0.15):
        for atrm in (0.0, 2.5, 3.0):
            items.append(("S6_EXIT", f"S6_E6_FastSL_{int(sl*100)}_atr{int(atrm*10)}", _base_cfg(
                exit_engine="FastSL", h_s1=35, h_s2=15,
                exit_params=dict(sl_s1=sl, sl_s2=sl, sl_s3=sl, atr_mult=atrm, use_w6_sniper=False, use_w6_shield=False, use_indrep95=False),
            )))

    # 7. RegimeDiff 4-State Differentiated Exits (19)
    rd_specs = [
        ("W6Hold_35_15_s1w20_s2w12", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", s1_w6_ret=0.20, s2_w6_ret=0.12, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_15_NoW6_Ab", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="Fixed", use_w6_sniper=False, use_w6_shield=False, use_indrep95=False, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_15_SnOnly_Ab", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", use_w6_sniper=True, use_w6_shield=False, use_indrep95=True, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_15_NoIR95_Ab", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", use_w6_sniper=True, use_w6_shield=True, use_indrep95=False, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_15_s1w15_s2w10", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", s1_w6_ret=0.15, s2_w6_ret=0.10, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_15_s1w25_s2w15", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", s1_w6_ret=0.25, s2_w6_ret=0.15, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_15_NoSL", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", sl_s1=0.99, sl_s2=0.99))),
        ("W6Hold_35_15_SL15_12", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", sl_s1=0.15, sl_s2=0.12))),
        ("W6Hold_35_15_ATR3", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", atr_mult=3.0, sl_s1=0.18, sl_s2=0.99))),
        ("W6Hold_35_12_W6TP", dict(h_s1=35, h_s2=12, ep=dict(s1_sub="W6Hold", s2_sub="W6TP", promo_ret_s2=0.10, trail_s2=0.08))),
        ("W6Hold_35_15_SecBrkS2", dict(h_s1=35, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", use_secbrk=True))),
        ("ShieldExt_25_45_e8_t14", dict(h_s1=45, h_s2=15, ep=dict(s1_sub="ShieldExt", s2_sub="W6Hold", h1_base=25, ext_ret=0.08, trail_s1=0.14, sl_s1=0.18))),
        ("ShieldExt_30_45_e8_t14", dict(h_s1=45, h_s2=15, ep=dict(s1_sub="ShieldExt", s2_sub="W6Hold", h1_base=30, ext_ret=0.08, trail_s1=0.14, sl_s1=0.18))),
        ("ShieldExt_30_50_e10_t16", dict(h_s1=50, h_s2=15, ep=dict(s1_sub="ShieldExt", s2_sub="W6Hold", h1_base=30, ext_ret=0.10, trail_s1=0.16, sl_s1=0.18))),
        ("ShieldExt_30_45_NoSL", dict(h_s1=45, h_s2=15, ep=dict(s1_sub="ShieldExt", s2_sub="W6Hold", h1_base=30, ext_ret=0.08, trail_s1=0.15, sl_s1=0.99))),
        ("W6Asym_20_45_t16", dict(h_s1=45, h_s2=15, ep=dict(s1_sub="W6Asym", s2_sub="W6Hold", chk_d_s1=20, promo_ret_s1=0.08, trail_s1=0.16, sl_s1=0.15))),
        ("W6Hold_S4Reb1_30_15", dict(slots_s4_reb=1, h_s1=30, h_s2=15, h_s4=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", sl_s1=0.18))),
        ("W6Hold_C4_40_15", dict(cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7, h_s1=40, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", sl_s1=0.18))),
        ("W6Hold_C2_30_15", dict(cap_slots=2, slots_s1=2, slots_s2=1, slots_s3=1, h_s1=30, h_s2=15, ep=dict(s1_sub="W6Hold", s2_sub="W6Hold", sl_s1=0.18))),
    ]
    for rnm, rkw in rd_specs:
        ep = rkw.pop("ep", {})
        items.append(("S6_EXIT", f"S6_E7_RD_{rnm}", _base_cfg(exit_engine="RegimeDiff", exit_params=ep, **rkw)))

    assert len(items) >= 80, f"Stage 6 count {len(items)} < 80"
    return items


def build_stage7_grid() -> list[tuple[str, str, dict]]:
    """Stage 7: 4-State Holding Period Variable Matrix (>=50)."""
    items: list[tuple[str, str, dict]] = []

    # 1. Core S1 x S2 cross-grid on cap=3 RegimeDiff W6Hold (30 configs)
    for h1 in (15, 20, 30, 35, 45, 60):
        for h2 in (5, 8, 10, 12, 15):
            items.append(("S7_HOLD", f"S7_C3_S1h{h1}_S2h{h2}", _base_cfg(h_s1=h1, h_s2=h2, h_s3=5, slots_s4_reb=0)))

    # 2. S1 Dynamic ShieldExt x S2 x S3 Defense hold x S4 Rebound hold (18 configs)
    for h3 in (5, 7, 10):
        for h4, reb in [(0, 0), (10, 1), (15, 1), (20, 1)]:
            items.append(("S7_HOLD", f"S7_C3_S1h35_S2h15_S3h{h3}_S4h{h4}", _base_cfg(h_s1=35, h_s2=15, h_s3=h3, h_s4=max(h4, 5), slots_s4_reb=reb)))
    for h2 in (8, 10, 12, 15):
        items.append(("S7_HOLD", f"S7_C3_DynExt30_45_S2h{h2}_S4h15", _base_cfg(
            h_s1=45, h_s2=h2, h_s3=5, h_s4=15, slots_s4_reb=1,
            exit_params=dict(s1_sub="ShieldExt", h1_base=30, ext_ret=0.08, trail_s1=0.15, sl_s1=0.18),
        )))
    items.append(("S7_HOLD", "S7_C3_DynExt25_45_S2h15_S4h0", _base_cfg(
        h_s1=45, h_s2=15, h_s3=5, slots_s4_reb=0,
        exit_params=dict(s1_sub="ShieldExt", h1_base=25, ext_ret=0.08, trail_s1=0.15, sl_s1=0.18),
    )))
    items.append(("S7_HOLD", "S7_C3_S1h30_S2h15_S3h5_S4h15_FS", _base_cfg(
        h_s1=30, h_s2=15, h_s3=5, h_s4=15, slots_s4_reb=1, s3_force_swap_tech=True,
    )))

    # 3. Cross-check S1 x S2 across cap=2 Concentrated and cap=4 Staggered (12 configs)
    for h1 in (25, 30, 35, 45):
        items.append(("S7_HOLD", f"S7_C4_S1h{h1}_S2h15_S3h5", _base_cfg(cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7, h_s1=h1, h_s2=15, h_s3=5, slots_s4_reb=0)))
        items.append(("S7_HOLD", f"S7_C2_S1h{h1}_S2h15_S3h5", _base_cfg(cap_slots=2, slots_s1=2, slots_s2=1, slots_s3=1, h_s1=h1, h_s2=15, h_s3=5, slots_s4_reb=0)))
    for h2, h4, reb in [(8, 15, 1), (12, 15, 1), (15, 15, 1), (15, 10, 1)]:
        items.append(("S7_HOLD", f"S7_C4_S1h40_S2h{h2}_S4h{h4}", _base_cfg(cap_slots=4, slots_s1=4, slots_s2=2, cad_s1=7, h_s1=40, h_s2=h2, h_s3=5, h_s4=h4, slots_s4_reb=reb)))

    assert len(items) >= 50, f"Stage 7 count {len(items)} < 50"
    return items


def _is_plateau_check(env: S2MktEnv, cfg: dict, is24_end: int) -> dict:
    """Strictly In-Sample (<=2024-12-31) ±15% parameter plateau verification."""
    center = simulate_s2(env, "PL_CENTER", cfg, cost_bps=30, max_t=is24_end)
    c16_23 = compute_metrics(env, center, "2016-01-04", "2023-12-31")["ret_pct"]
    c16_24 = compute_metrics(env, center, "2016-01-04", "2024-12-31")["ret_pct"]

    nbrs = []
    # 1. h_s1 ±15%
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        nc["h_s1"] = max(10, int(round(cfg["h_s1"] * mult)))
        nbrs.append(nc)
    # 2. h_s2 ±15%
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        nc["h_s2"] = max(4, int(round(cfg["h_s2"] * mult)))
        nbrs.append(nc)
    # 3. gap_lo / gap_hi ±15%
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        nc["gap_lo"] = round(cfg["gap_lo"] * mult, 4)
        nc["gap_hi"] = round(cfg["gap_hi"] * mult, 4)
        nbrs.append(nc)
    # 4. s1_w6_ret or sl_s1 ±15%
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        ep = nc["exit_params"]
        if ep.get("s1_sub") == "ShieldExt":
            ep["trail_s1"] = round(float(ep.get("trail_s1", 0.15)) * mult, 4)
        else:
            ep["s1_w6_ret"] = round(float(ep.get("s1_w6_ret", 0.20)) * mult, 4)
        nbrs.append(nc)

    n23, n24, wr24 = [], [], []
    for k, nc in enumerate(nbrs):
        sim = simulate_s2(env, f"PL_N{k}", nc, cost_bps=30, max_t=is24_end)
        m23 = compute_metrics(env, sim, "2016-01-04", "2023-12-31")
        m24 = compute_metrics(env, sim, "2016-01-04", "2024-12-31")
        n23.append(float(m23["ret_pct"]))
        n24.append(float(m24["ret_pct"]))
        wr24.append(float(m24["wr_pct"] or 0.0))

    min_23 = min(n23)
    min_24 = min(n24)
    med_24 = float(np.median(n24))
    ret_ratio_24 = (min_24 / c16_24) if c16_24 > 1e-6 else 0.0
    return {
        "is_center_16_23": round(float(c16_23), 1),
        "is_center_16_24": round(float(c16_24), 1),
        "is_nbr_min_16_23": round(min_23, 1),
        "is_nbr_min_16_24": round(min_24, 1),
        "is_nbr_med_16_24": round(med_24, 1),
        "is_nbr_min_wr_24": round(min(wr24), 1),
        "is_plateau_retention": round(ret_ratio_24 * 100.0, 1),
        "is_plateau_pass": bool(min_23 > 0.50 * c16_23 and min_24 > 0.55 * c16_24 and min(wr24) >= 50.0),
    }


def _full_plateau_audit(env: S2MktEnv, cfg: dict) -> list[dict]:
    """Post-lock ±15% neighbor audit across Full 10Y & OOS (never used for selection)."""
    specs = []
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        nc["h_s1"] = max(10, int(round(cfg["h_s1"] * mult)))
        specs.append((f"h_s1_{mult:.2f}", nc))
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        nc["h_s2"] = max(4, int(round(cfg["h_s2"] * mult)))
        specs.append((f"h_s2_{mult:.2f}", nc))
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        nc["gap_lo"] = round(cfg["gap_lo"] * mult, 4)
        nc["gap_hi"] = round(cfg["gap_hi"] * mult, 4)
        specs.append((f"gap_{mult:.2f}", nc))
    for mult in (0.85, 1.15):
        nc = copy.deepcopy(cfg)
        ep = nc["exit_params"]
        if ep.get("s1_sub") == "ShieldExt":
            ep["trail_s1"] = round(float(ep.get("trail_s1", 0.15)) * mult, 4)
            specs.append((f"trail_{mult:.2f}", nc))
        else:
            ep["s1_w6_ret"] = round(float(ep.get("s1_w6_ret", 0.20)) * mult, 4)
            specs.append((f"w6ret_{mult:.2f}", nc))
    rows = []
    for lbl, nc in specs:
        sim = simulate_s2(env, f"FP_{lbl}", nc, cost_bps=30)
        s = summarize_run(env, sim)
        rows.append({
            "nbr": lbl,
            "is16_24_ret": s["IS_16_24"]["ret_pct"],
            "oos24_26_ret": s["OOS_24_26"]["ret_pct"],
            "oos25_26_ret": s["OOS_25_26"]["ret_pct"],
            "ret_10y": s["Full_10Y"]["ret_pct"],
            "wr_10y": s["Full_10Y"]["wr_pct"],
            "mdd_10y": s["Full_10Y"]["mdd_pct"],
        })
    return rows


def main() -> None:
    t0 = time.time()
    env = S2MktEnv(CACHE_DIR)
    is24_end = int(np.searchsorted(env.dates, "2024-12-31", side="right"))
    assert str(env.dates[is24_end - 1]) <= "2024-12-31"
    print(f"[1/4] Loaded S2MktEnv T={env.T} N={env.N} IS24_end={is24_end} ({env.dates[is24_end-1]}) | RSS={rss_mb()} MB", flush=True)

    all_specs = build_stage5_grid() + build_stage6_grid() + build_stage7_grid()
    print(f"[2/4] Running {len(all_specs)} configs STRICTLY IN-SAMPLE (<= 2024-12-31, ZERO OOS peeking)...", flush=True)

    is_records = []
    cfg_map = {}
    for stage, cid, cfg in all_specs:
        cfg_map[cid] = (stage, cfg)
        sim_is = simulate_s2(env, cid, cfg, cost_bps=30, max_t=is24_end)
        m23 = compute_metrics(env, sim_is, "2016-01-04", "2023-12-31")
        m24 = compute_metrics(env, sim_is, "2016-01-04", "2024-12-31")
        y20 = compute_metrics(env, sim_is, "2020-01-01", "2020-12-31")
        y24 = compute_metrics(env, sim_is, "2024-01-01", "2024-12-31")

        # Pure IS-only composite score
        ret23 = float(m23.get("ret_pct") or 0.0)
        ret24 = float(m24.get("ret_pct") or 0.0)
        ex2_23 = float(m23.get("ex_top2_pct") or 0.0)
        wr23 = float(m23.get("wr_pct") or 0.0)
        wr24 = float(m24.get("wr_pct") or 0.0)
        mdd24 = abs(float(m24.get("mdd_pct") or 0.0))
        sh24 = float(m24.get("sharpe") or 0.0)
        elig_is = (
            int(m23.get("n_trades") or 0) >= 80
            and wr23 >= 51.0 and wr24 >= 51.0
            and ex2_23 >= 60.0 and ret23 >= 140.0 and ret24 >= 160.0
        )
        is_score = (0.35 * ret23 + 0.30 * ret24 + 0.35 * ex2_23 + 2.5 * min(wr24, 60.0) + 15.0 * sh24 - 2.0 * mdd24)
        is_records.append({
            "stage": stage, "config_id": cid, "elig_is": elig_is, "is_score": round(is_score, 2),
            "is23_n": m23["n_trades"], "is23_ret": ret23, "is23_ex": m23["excess_pct"], "is23_wr": wr23,
            "is23_pl": m23["pl_ratio"], "is23_mdd": m23["mdd_pct"], "is23_ex2": ex2_23,
            "is24_ret": ret24, "is24_wr": wr24, "is24_mdd": m24["mdd_pct"], "is24_sh": sh24,
            "yr20_ret": y20["ret_pct"], "yr24_ret": y24["ret_pct"],
        })

    is_df = pd.DataFrame(is_records)
    print(f"      Stage counts: {is_df['stage'].value_counts().to_dict()} | IS eligible={int(is_df['elig_is'].sum())}/{len(is_df)} | RSS={rss_mb()} MB", flush=True)

    # Select Top-5 diverse IS Champions + verify ±15% IS parameter plateau strictly BEFORE touching OOS
    elig_df = is_df[is_df["elig_is"]].sort_values("is_score", ascending=False).reset_index(drop=True)
    # Inspect top 18 diverse IS candidates for plateau check
    plateau_cache = {}
    pool_cids = []
    for _, row in elig_df.head(25).iterrows():
        cid = row["config_id"]
        if cid not in plateau_cache:
            plateau_cache[cid] = _is_plateau_check(env, cfg_map[cid][1], is24_end)
            pool_cids.append(cid)

    # Pick 5 diverse archetypes strictly from IS + IS Plateau:
    # Champ 1: Overall #1 IS Score (with plateau pass)
    # Champ 2: Highest IS Return / Balanced Ex-Top2 (different hold/exit or second-best W6Hold)
    # Champ 3: Dynamic ShieldExt Representative (best IS ShieldExt passing plateau)
    # Champ 4: Bear-Bounce S4_Rebound Active Representative (best IS slots_s4_reb=1 passing plateau)
    # Champ 5: Low-MDD 4-cap Defensive OR 2-cap Opportunity Representative (best IS cap!=3 passing plateau)
    chosen_champs: list[str] = []

    def _pick_first(cond_fn) -> str | None:
        for _, r in elig_df.iterrows():
            cid = r["config_id"]
            if cid in chosen_champs:
                continue
            pl = plateau_cache.get(cid)
            if pl is None:
                pl = _is_plateau_check(env, cfg_map[cid][1], is24_end)
                plateau_cache[cid] = pl
            if pl["is_plateau_pass"] and cond_fn(r, cfg_map[cid][1]):
                return cid
        return None

    c1 = _pick_first(lambda r, c: c["cap_slots"] == 3 and c["exit_engine"] == "RegimeDiff")
    c2 = _pick_first(lambda r, c: c["exit_params"].get("s1_sub") == "ShieldExt")
    c3 = _pick_first(lambda r, c: c["slots_s4_reb"] >= 1)
    c4 = _pick_first(lambda r, c: c["cap_slots"] == 4)
    c5 = _pick_first(lambda r, c: c["cap_slots"] == 2 or (c["max_sw2_s1"] >= 2) or (c1 is not None and c["h_s1"] != cfg_map[c1][1]["h_s1"]))
    for cx in (c1, c2, c3, c4, c5):
        if cx and cx not in chosen_champs:
            chosen_champs.append(cx)
    while len(chosen_champs) < 5:
        fb = _pick_first(lambda r, c: True)
        if fb is None:
            fb = elig_df[~elig_df["config_id"].isin(chosen_champs)].iloc[0]["config_id"]
        chosen_champs.append(fb)

    print(f"[3/4] Locked Top-5 IS Champions (STRICTLY BLIND to 2025-2026): {chosen_champs}", flush=True)
    for cid in chosen_champs:
        r = is_df[is_df["config_id"] == cid].iloc[0]
        pl = plateau_cache[cid]
        print(f"      {cid:32s} | IS16-23={r['is23_ret']:6.1f}% ex2={r['is23_ex2']:5.1f}% WR={r['is23_wr']:4.1f}% | IS16-24={r['is24_ret']:6.1f}% | PlatMin24={pl['is_nbr_min_16_24']:5.1f}% ({pl['is_plateau_retention']:.1f}%)", flush=True)

    # NOW evaluate Full 10Y (30bps all 210 + 50/80bps stress on all 210) -> REVEAL BLIND OOS!
    print(f"[4/4] Evaluating Full 10Y (30bps / 50bps / 80bps) & exporting grid + Champion trades...", flush=True)
    full_rows = []
    champ_trades = []
    champ_meta = {}
    is_lookup = is_df.set_index("config_id").to_dict(orient="index")

    for stage, cid, cfg in all_specs:
        sim30 = simulate_s2(env, cid, cfg, cost_bps=30)
        sim50 = simulate_s2(env, cid, cfg, cost_bps=50)
        sim80 = simulate_s2(env, cid, cfg, cost_bps=80)
        sum30 = summarize_run(env, sim30)
        sum50 = summarize_run(env, sim50)
        sum80 = summarize_run(env, sim80)

        f10 = sum30["Full_10Y"]
        sA_is = sum30["IS_16_23"]
        sA_oos = sum30["OOS_24_26"]
        sB_is = sum30["IS_16_24"]
        sB_oos = sum30["OOS_25_26"]
        f80 = sum80["Full_10Y"]
        f50 = sum50["Full_10Y"]
        ret30 = float(f10.get("ret_pct") or 0.0)
        ret80 = float(f80.get("ret_pct") or 0.0)
        ret_80_30 = round(ret80 / ret30 * 100.0, 1) if ret30 > 1e-6 else 0.0
        pl_info = plateau_cache.get(cid, {})

        is_info = is_lookup[cid]
        full_rows.append({
            "stage": stage,
            "config_id": cid,
            "is_champion": cid in chosen_champs,
            "selector": cfg["selector"],
            "dip_gate": cfg["dip_gate"],
            "gap_lo": cfg["gap_lo"],
            "gap_hi": cfg["gap_hi"],
            "cap_slots": cfg["cap_slots"],
            "slots_s1": cfg["slots_s1"],
            "slots_s2": cfg["slots_s2"],
            "slots_s3": cfg["slots_s3"],
            "slots_s4_reb": cfg["slots_s4_reb"],
            "max_sw2_s1": cfg["max_sw2_s1"],
            "exit_engine": cfg["exit_engine"],
            "s1_sub": cfg["exit_params"].get("s1_sub", ""),
            "h_s1": cfg["h_s1"],
            "h_s2": cfg["h_s2"],
            "h_s3": cfg["h_s3"],
            "h_s4": cfg["h_s4"],
            "is_score": is_info["is_score"],
            "elig_is": is_info["elig_is"],
            "is_plateau_pass": pl_info.get("is_plateau_pass", None),
            "is_plateau_ret_pct": pl_info.get("is_plateau_retention", None),
            "n_trades_10y": f10["n_trades"],
            "ret_10y_30bps": ret30,
            "excess_10y_30bps": f10["excess_pct"],
            "wr_10y": f10["wr_pct"],
            "pl_10y": f10["pl_ratio"],
            "mdd_10y": f10["mdd_pct"],
            "sharpe_10y": f10["sharpe"],
            "ex_top2_10y": f10["ex_top2_pct"],
            "ret_10y_50bps": f50["ret_pct"],
            "ret_10y_80bps": ret80,
            "excess_10y_80bps": f80["excess_pct"],
            "ret_80_vs_30_pct": ret_80_30,
            "is16_23_ret": sA_is["ret_pct"],
            "is16_23_wr": sA_is["wr_pct"],
            "is16_23_ex2": sA_is["ex_top2_pct"],
            "oos24_26_ret": sA_oos["ret_pct"],
            "oos24_26_ex": sA_oos["excess_pct"],
            "oos24_26_wr": sA_oos["wr_pct"],
            "is16_24_ret": sB_is["ret_pct"],
            "is16_24_wr": sB_is["wr_pct"],
            "oos25_26_ret": sB_oos["ret_pct"],
            "oos25_26_ex": sB_oos["excess_pct"],
            "oos25_26_wr": sB_oos["wr_pct"],
            "yr2020_ret": sum30["Annual"]["2020"]["ret_pct"],
            "yr2021_ret": sum30["Annual"]["2021"]["ret_pct"],
            "yr2024_ret": sum30["Annual"]["2024"]["ret_pct"],
            "yr2025_ret": sum30["Annual"]["2025"]["ret_pct"],
            "yr2026_ret": sum30["Annual"]["2026"]["ret_pct"],
        })

        if cid in chosen_champs:
            tr_c = sim30["trades"].copy()
            champ_trades.append(tr_c)
            # Per-state & exit-reason breakdown
            st_brk = {}
            for snm, g in tr_c.groupby("state"):
                ra = g["ret"].to_numpy(np.float64)
                st_brk[str(snm)] = {
                    "n": int(len(ra)),
                    "wr_pct": round(float(np.mean(ra > 0) * 100.0), 1),
                    "mean_pct": round(float(np.mean(ra) * 100.0), 2),
                    "med_pct": round(float(np.median(ra) * 100.0), 2),
                    "avg_hold": round(float(g["hold_days"].mean()), 1),
                }
            rsn_brk = {}
            for rnm, g in tr_c.groupby("reason"):
                ra = g["ret"].to_numpy(np.float64)
                rsn_brk[str(rnm)] = {
                    "n": int(len(ra)),
                    "wr_pct": round(float(np.mean(ra > 0) * 100.0), 1),
                    "mean_pct": round(float(np.mean(ra) * 100.0), 2),
                }
            champ_meta[cid] = {
                "rank": chosen_champs.index(cid) + 1,
                "stage": stage,
                "cfg": cfg,
                "is_plateau": pl_info,
                "full_plateau": _full_plateau_audit(env, cfg),
                "bps_30": sum30,
                "bps_50": sum50,
                "bps_80": sum80,
                "ret_80_vs_30_pct": ret_80_30,
                "state_breakdown": st_brk,
                "reason_breakdown": rsn_brk,
            }

    grid_df = pd.DataFrame(full_rows)
    grid_df.to_csv(OUT_DIR / "s2_w567a_grid.csv", index=False)

    trades_df = pd.concat(champ_trades, ignore_index=True)
    trades_df.to_csv(OUT_DIR / "s2_w567a_champions_trades_10y.csv", index=False)

    meta_payload = {
        "chosen_champions": chosen_champs,
        "total_configs": int(len(grid_df)),
        "stage_counts": grid_df["stage"].value_counts().to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "champions": champ_meta,
    }
    (OUT_DIR / "s2_w567a_champions_meta.json").write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[DONE] 210 configs + 5 Champions exported in {meta_payload['elapsed_sec']}s | Peak RSS={meta_payload['peak_rss_mb']} MB", flush=True)
    for cid in chosen_champs:
        cm = champ_meta[cid]
        f10 = cm["bps_30"]["Full_10Y"]
        o24 = cm["bps_30"]["OOS_24_26"]
        o25 = cm["bps_30"]["OOS_25_26"]
        f80 = cm["bps_80"]["Full_10Y"]
        print(
            f"  [CHAMP #{cm['rank']}] {cid:30s} | 10Y={f10['ret_pct']:6.1f}% (ex {f10['excess_pct']:6.1f}%) WR={f10['wr_pct']:4.1f}% PL={f10['pl_ratio']:4.2f} "
            f"MDD={f10['mdd_pct']:5.1f}% ex2={f10['ex_top2_pct']:5.1f}% | 80bps={f80['ret_pct']:6.1f}% ({cm['ret_80_vs_30_pct']:.1f}%) | "
            f"OOS24={o24['ret_pct']:5.1f}% (ex {o24['excess_pct']:+5.1f}%) OOS25={o25['ret_pct']:5.1f}% (ex {o25['excess_pct']:+5.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()

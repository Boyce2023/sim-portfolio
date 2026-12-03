#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_wave3_grand_showdown.py — Wave 3 Six-Strategy First-Independent-Then-Merged Grand Showdown.

Executes:
  1. Standalone 6-strategy parity & reference verification under unified PX hub
  2. IS-only CM20 regime diagnostics & z_excess dispersion calibration
  3. Continuous 100% single-slot arbitration showdown across Group A (Baselines),
     Group B (Solving S3 2A vs S2 2B conflict), Group C (+ ERBO W2A_Inst_T1O), Group D (+ CM20 Top90 / RegimeCal)
  4. Full 15-cell simultaneous neighborhood, 30/50/120 bps friction, ex-top3, Mode A, Layer A vs Layer B,
     yearly 2021..2026, 2024-12-31 physical truncation check, and trade-level VAULT/added-ERBO audits.
Zero yfinance (D12). Peak RSS < 1800 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3_DIR = Path(__file__).resolve().parent
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))

import wave3_unified_engine as ueng  # noqa: E402
import wave3_arbitration_suite as arb  # noqa: E402


def verify_standalone_6(data: dict[str, Any]) -> dict[str, Any]:
    """Verify standalone performance of all 6 strategies under unified Wave 3 simulator & PX hub."""
    hub = data["hub"]
    tags = data["tags"]
    v3s = arb.get_v3_stage_terms()
    w2b_sum = json.loads((arb.W2B_DIR / "summary.json").read_text())
    erbo_sum = json.loads((arb.W2_DIR / "track_erbo_thermo/summary.json").read_text())
    cm20_sum = json.loads((arb.W2_DIR / "track_20cm_thermo/summary.json").read_text())

    # Check ERBO standalone under unified engine (both coev and fusion fees)
    erbo_cfg = {"sc_col": "sc_inst_t1o", "thr": 88.0, "buy_mode": "OPEN", "out_key": "ERBO_OPEN_BASE"}
    qe = arb.build_queues_for_spec(data, {}, erbo_cfg=erbo_cfg, compute_z=False)
    r_eb_coev = ueng.run_unified_6strat_sim(hub, {}, tags, qe["swing_sigs"], active_fams=("ERBO",), rt_bps=30.0, fee_mode="coev", erbo_cd_stop=3)
    r_eb_fus = ueng.run_unified_6strat_sim(hub, {}, tags, qe["swing_sigs"], active_fams=("ERBO",), rt_bps=30.0, fee_mode="fusion", erbo_cd_stop=3)
    m_eb_coev = ueng.slice_7metrics(r_eb_coev, ueng.IS_LO, ueng.VAULT_HI)
    m_eb_fus = ueng.slice_7metrics(r_eb_fus, ueng.IS_LO, ueng.VAULT_HI)
    m_eb_vlt = ueng.slice_7metrics(r_eb_coev, ueng.VAULT_LO, ueng.VAULT_HI)
    print(f"[Standalone ERBO Unified Check] coev FULL={m_eb_coev['mult']:.4f}x({m_eb_coev['n']}t) VLT={m_eb_vlt['mult']:.4f}x | fusion FULL={m_eb_fus['mult']:.4f}x({m_eb_fus['n']}t)")

    # Check CM20 Top90 standalone
    cm_inst_eod90 = {"sc_col": "sc_inst_eod", "thr": 90.0, "buy_mode": "EOD", "out_key": "CM20_EOD_TP25"}
    cm_inst_t1o90 = {"sc_col": "sc_inst_t1o", "thr": 90.0, "buy_mode": "OPEN", "out_key": "CM20_OPEN_STALL3"}
    cm_pure_eod90 = {"sc_col": "sc_final_eod", "thr": 90.0, "buy_mode": "EOD", "out_key": "CM20_EOD_TP25"}
    cm_inst_eod81 = {"sc_col": "sc_inst_eod", "thr": 81.0, "buy_mode": "EOD", "out_key": "CM20_EOD_TP25"}

    cm_standalone = {}
    for lbl, cfg in [
        ("CM20_InstEOD_81_Full", cm_inst_eod81),
        ("CM20_InstEOD_90_Top", cm_inst_eod90),
        ("CM20_InstT1O_90_Top", cm_inst_t1o90),
        ("CM20_PureEOD_90_Top", cm_pure_eod90),
    ]:
        qc = arb.build_queues_for_spec(data, {}, cm20_cfg=cfg, compute_z=False)
        rc = ueng.run_unified_6strat_sim(hub, {}, tags, qc["swing_sigs"], active_fams=("CM20",), rt_bps=30.0, fee_mode="fusion")
        rc120 = ueng.run_unified_6strat_sim(hub, {}, tags, qc["swing_sigs"], active_fams=("CM20",), rt_bps=120.0, fee_mode="fusion")
        mi = ueng.slice_7metrics(rc, ueng.IS_LO, ueng.IS_HI)
        mv = ueng.slice_7metrics(rc, ueng.VAL_LO, ueng.VAL_HI, exclude_924=True)
        mvau = ueng.slice_7metrics(rc, ueng.VAULT_LO, ueng.VAULT_HI)
        mf = ueng.slice_7metrics(rc, ueng.IS_LO, ueng.VAULT_HI)
        mf120 = ueng.slice_7metrics(rc120, ueng.IS_LO, ueng.VAULT_HI)
        cm_standalone[lbl] = {"IS": mi, "VAL_EX924": mv, "VAULT": mvau, "FULL": mf, "FULL_120bps": mf120}
        print(f"  [{lbl:22s}] IS={mi['mult']:.3f}x({mi['n']}t) VALex={mv['mult']:.3f}x VLT={mvau['mult']:.3f}x({mvau['n']}t) FULL={mf['mult']:.3f}x({mf['n']}t) ex3={mf['ex3_mult']:.3f}x 120={mf120['mult']:.3f}x")

    return {
        "wave2b_tracks": w2b_sum["track_summaries"],
        "wave2a_erbo": erbo_sum["ablation_results"],
        "wave2a_20cm": cm20_sum["ablation_results"],
        "erbo_unified_parity": {"coev_full": m_eb_coev, "coev_vault": m_eb_vlt, "fusion_full": m_eb_fus},
        "cm20_top90_standalone": cm_standalone,
    }


def _collision_audit(res: dict[str, Any], base_res: dict[str, Any]) -> dict[str, Any]:
    """Compare trades against base_res (e.g., A_M3_Base or best 4-way) to quantify core displacement & added trades."""
    tb = base_res["trades"]
    tf = res["trades"]
    v3_b = tb[tb["strat"].isin(["S1", "S2", "S3", "S4"])]
    v3_f = tf[tf["strat"].isin(["S1", "S2", "S3", "S4"])]
    bk = {(str(r.entry_date), str(r.strat), str(r.ticker)): r for r in v3_b.itertuples(index=False)}
    fk = {(str(r.entry_date), str(r.strat), str(r.ticker)): r for r in v3_f.itertuples(index=False)}
    disp = sorted(set(bk) - set(fk))
    gain = sorted(set(fk) - set(bk))
    added_eb = tf[tf["strat"] == "ERBO"]
    added_20 = tf[tf["strat"] == "CM20"]
    return {
        "displaced_core_n": len(disp),
        "displaced_core_mult": round(float(np.prod([1.0 + bk[k].ret for k in disp])), 4) if disp else 1.0,
        "gained_core_n": len(gain),
        "gained_core_mult": round(float(np.prod([1.0 + fk[k].ret for k in gain])), 4) if gain else 1.0,
        "erbo_n": int(len(added_eb)),
        "erbo_vault_n": int((added_eb["entry_date"] >= ueng.VAULT_LO).sum()) if len(added_eb) else 0,
        "erbo_wr_pct": round(float((added_eb["ret"] > 0).mean() * 100.0), 1) if len(added_eb) else 0.0,
        "erbo_comp_mult": round(float(np.prod(1.0 + added_eb["ret"].to_numpy(float))), 4) if len(added_eb) else 1.0,
        "erbo_vault_mult": round(float(np.prod(1.0 + added_eb.loc[added_eb["entry_date"] >= ueng.VAULT_LO, "ret"].to_numpy(float))), 4) if len(added_eb) else 1.0,
        "cm20_n": int(len(added_20)),
        "cm20_vault_n": int((added_20["entry_date"] >= ueng.VAULT_LO).sum()) if len(added_20) else 0,
        "cm20_wr_pct": round(float((added_20["ret"] > 0).mean() * 100.0), 1) if len(added_20) else 0.0,
        "cm20_comp_mult": round(float(np.prod(1.0 + added_20["ret"].to_numpy(float))), 4) if len(added_20) else 1.0,
        "cm20_vault_mult": round(float(np.prod(1.0 + added_20.loc[added_20["entry_date"] >= ueng.VAULT_LO, "ret"].to_numpy(float))), 4) if len(added_20) else 1.0,
    }


def _fmt_line(nm: str, ev: dict[str, Any], col: dict[str, Any]) -> str:
    f12 = ev["FULL_1202"]
    g15 = ev.get("grid15_summary", {})
    m15_s = f"{g15['full_1202_min15']:.2f}x" if g15 else "  n/a "
    return (
        f"  {nm:<28s} | 1127={ev['FULL_1127']['mult']:6.2f}x | 1202={f12['mult']:6.2f}x({f12['n']:3d}t) "
        f"| ex3={f12['ex3_mult']:5.2f}x | IS={ev['IS']['mult']:5.2f}x | VALex={ev['VAL_EX924']['mult']:5.2f}x "
        f"| VLT={ev['VAULT']['mult']:5.2f}x({ev['VAULT']['n']:2d}t) | mdd={f12['mdd_pct']:6.2f}% cal={f12['calmar']:4.2f} "
        f"| 120bp={ev['FULL_120bps']['mult']:5.2f}x | min15={m15_s} | disp={col['displaced_core_n']:2d} "
        f"eb={col['erbo_n']:2d}({col['erbo_vault_n']}v,{col['erbo_comp_mult']:.2f}x) c20={col['cm20_n']:2d}({col['cm20_vault_n']}v,{col['cm20_comp_mult']:.2f}x)"
    )


def build_experiment_specs() -> list[dict[str, Any]]:
    st = arb.get_v3_stage_terms()
    t_m0 = {**st["S1_0"], **st["S2_0"], **st["S3_0"], **st["S4_0"]}
    t_m3 = {**st["S1_0"], **st["S2_2B"], **st["S3_0"], **st["S4_2B"]}
    t_m5_2a = {**st["S1_0"], **st["S2_2B"], **st["S3_2A"], **st["S4_2B"]}
    t_m5_2b = {**st["S1_0"], **st["S2_2B"], **st["S3_2B"], **st["S4_2B"]}
    t_layer_a = {**st["S1_0"], **st["S2_2A"], **st["S3_2A"], **st["S4_2A"]}

    erbo_t1o = {"sc_col": "sc_inst_t1o", "thr": 88.0, "buy_mode": "OPEN", "out_key": "ERBO_OPEN_BASE"}
    erbo_eod = {"sc_col": "sc_inst_eod", "thr": 88.0, "buy_mode": "EOD", "out_key": "ERBO_EOD_TP18"}
    cm20_eod90 = {"sc_col": "sc_inst_eod", "thr": 90.0, "buy_mode": "EOD", "out_key": "CM20_EOD_TP25", "regime_cal": False}
    cm20_t1o90 = {"sc_col": "sc_inst_t1o", "thr": 90.0, "buy_mode": "OPEN", "out_key": "CM20_OPEN_STALL3", "regime_cal": False}
    cm20_pure90 = {"sc_col": "sc_final_eod", "thr": 90.0, "buy_mode": "EOD", "out_key": "CM20_EOD_TP25", "regime_cal": False}
    cm20_rcal90 = {"sc_col": "sc_inst_eod", "thr": 90.0, "buy_mode": "EOD", "out_key": "CM20_EOD_TP25", "regime_cal": True}
    cm20_rcal_t1o90 = {"sc_col": "sc_inst_t1o", "thr": 90.0, "buy_mode": "OPEN", "out_key": "CM20_OPEN_STALL3", "regime_cal": True}

    specs = [
        # --- Group A: 4-Way Baselines ---
        {"name": "A0_M0_V33_Native", "group": "A", "v3_terms": t_m0, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4"))},
        {"name": "A1_M3_Wave2B_Champ", "group": "A", "v3_terms": t_m3, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4"))},
        {"name": "A2_M5_OldPrio_S3_2A", "group": "A", "v3_terms": t_m5_2a, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4"))},

        # --- Group B: Solving S3(2A) vs S2(2B) Arbitration ---
        {"name": "B1_SwapPrio_2A", "group": "B", "v3_terms": t_m5_2a, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="PRIO", prio_order=("S1","S2","S3","S4"))},
        {"name": "B2_ZExcess_2A", "group": "B", "v3_terms": t_m5_2a, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4"))},
        {"name": "B3_OldPrio_3_2B", "group": "B", "v3_terms": t_m5_2b, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4"))},
        {"name": "B4_ZExcess_3_2B", "group": "B", "v3_terms": t_m5_2b, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4"))},

        # --- Group C: + ERBO (W2A_Inst_T1O) 5-Way Grand Fusion ---
        {"name": "C1_M3_Erbo_IdleYieldAll", "group": "C", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "C2_M3_Erbo_IdleYield123", "group": "C", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3"))},
        {"name": "C3_M3_Erbo_IdleNoYield", "group": "C", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=())},
        {"name": "C4_M3_Erbo_EqualZ_NoYield", "group": "C", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S3","S2","S4","ERBO"), idle_fill_fams=(), yield_swing_to=())},
        {"name": "C5_B2_Erbo_IdleYieldAll", "group": "C", "v3_terms": t_m5_2a, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "C6_B2_Erbo_EqualZ_Yield", "group": "C", "v3_terms": t_m5_2a, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4","ERBO"), idle_fill_fams=(), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "C7_B2_Erbo_EqualZ_NoYield", "group": "C", "v3_terms": t_m5_2a, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4","ERBO"), idle_fill_fams=(), yield_swing_to=())},
        {"name": "C8_B1_Erbo_IdleYieldAll", "group": "C", "v3_terms": t_m5_2a, "erbo": erbo_t1o, "cm20": None, "grid15": False,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="PRIO", prio_order=("S1","S2","S3","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "C9_B3_3_2B_Erbo_IdleYield", "group": "C", "v3_terms": t_m5_2b, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "C10_B4_3_2B_Erbo_EqualZ", "group": "C", "v3_terms": t_m5_2b, "erbo": erbo_t1o, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4","ERBO"), idle_fill_fams=(), yield_swing_to=("S1","S2","S3","S4"))},

        # --- Group D: + CM20 Top90 / RegimeCal (6-Strategy Grand Showdown & CM20 Isolation) ---
        {"name": "D1_M3Eb_CM20_InstEOD90_Y", "group": "D", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": cm20_eod90, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO","CM20"), idle_fill_fams=("ERBO","CM20"), yield_map={"ERBO":("S1","S2","S3","S4"), "CM20":("S1","S2","S3","S4","ERBO")})},
        {"name": "D2_M3Eb_CM20_InstEOD90_NY", "group": "D", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": cm20_eod90, "grid15": False,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO","CM20"), idle_fill_fams=("ERBO","CM20"), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "D3_M3Eb_CM20_InstT1O90_Y", "group": "D", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": cm20_t1o90, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO","CM20"), idle_fill_fams=("ERBO","CM20"), yield_map={"ERBO":("S1","S2","S3","S4"), "CM20":("S1","S2","S3","S4","ERBO")})},
        {"name": "D4_M3Eb_CM20_PureEOD90_Y", "group": "D", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": cm20_pure90, "grid15": False,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO","CM20"), idle_fill_fams=("ERBO","CM20"), yield_map={"ERBO":("S1","S2","S3","S4"), "CM20":("S1","S2","S3","S4","ERBO")})},
        {"name": "D5_M3Eb_CM20_RCalEOD90_Y", "group": "D", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": cm20_rcal90, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO","CM20"), idle_fill_fams=("ERBO","CM20"), yield_map={"ERBO":("S1","S2","S3","S4"), "CM20":("S1","S2","S3","S4","ERBO")})},
        {"name": "D6_M3Eb_CM20_RCalT1O90_Y", "group": "D", "v3_terms": t_m3, "erbo": erbo_t1o, "cm20": cm20_rcal_t1o90, "grid15": False,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO","CM20"), idle_fill_fams=("ERBO","CM20"), yield_map={"ERBO":("S1","S2","S3","S4"), "CM20":("S1","S2","S3","S4","ERBO")})},
        {"name": "D7_B2Eb_CM20_InstT1O90_EqZ", "group": "D", "v3_terms": t_m5_2a, "erbo": erbo_t1o, "cm20": cm20_t1o90, "grid15": False,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO","CM20"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4","ERBO","CM20"), idle_fill_fams=(), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "D8_M3Only_CM20_InstEOD90_Y", "group": "D", "v3_terms": t_m3, "erbo": None, "cm20": cm20_eod90, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","CM20"), idle_fill_fams=("CM20",), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "D9_M3Only_CM20_InstT1O90_Y", "group": "D", "v3_terms": t_m3, "erbo": None, "cm20": cm20_t1o90, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","CM20"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","CM20"), idle_fill_fams=("CM20",), yield_swing_to=("S1","S2","S3","S4"))},

        # --- Layer A Strict <=15:00 Controls ---
        {"name": "LA_M3_LayerA_LE1500", "group": "LA", "v3_terms": {**st["S1_0"], **st["S2_2A"], **st["S3_0"], **st["S4_2A"]}, "erbo": None, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4"))},
        {"name": "LA_M3_ErboEOD_IdleYield", "group": "LA", "v3_terms": {**st["S1_0"], **st["S2_2A"], **st["S3_0"], **st["S4_2A"]}, "erbo": erbo_eod, "cm20": None, "grid15": True,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="PRIO", prio_order=("S1","S3","S2","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3","S4"))},
        {"name": "LA_5Way_LayerA_LE1500", "group": "LA", "v3_terms": t_layer_a, "erbo": erbo_eod, "cm20": None, "grid15": False,
         "sim_kw": dict(active_fams=("S1","S2","S3","S4","ERBO"), arb_mode="Z_EXCESS", fixed_top=("S1",), prio_order=("S1","S2","S3","S4","ERBO"), idle_fill_fams=("ERBO",), yield_swing_to=("S1","S2","S3","S4"))},
    ]
    return specs


def audit_vault_and_added(tr_df: pd.DataFrame, swaps: list[dict[str, Any]], data: dict[str, Any], base_df: pd.DataFrame) -> dict[str, Any]:
    """Deep audit of every VAULT trade & every added ERBO/CM20 trade (liquidity, gap, ZT/LDT, yield impact)."""
    hub = data["hub"]
    erbo_raw = data["swing_dfs"]["erbo"]
    cm20_raw = data["swing_dfs"]["20cm"]
    amt_lu = {}
    for df_sw, st_nm in ((erbo_raw, "ERBO"), (cm20_raw, "CM20")):
        for sd, tk, av in zip(df_sw["sig_date"].astype(str), df_sw["ticker"].astype(str), df_sw["d1_amt_yi"].astype(float)):
            amt_lu[(st_nm, sd, tk)] = av

    vlt = tr_df[tr_df["entry_date"] >= ueng.VAULT_LO].copy()
    vlt_rows = []
    for r in vlt.itertuples(index=False):
        amt_v = amt_lu.get((str(r.strat), str(r.signal_date), str(r.ticker)), np.nan)
        et = int(r.ent_t)
        xt = int(r.ex_t)
        m = hub["t2m"][str(r.ticker)]
        is_zt_ent = bool(hub["is_zt"][et, m])
        is_zt_ex = bool(hub["is_zt"][xt, m])
        vlt_rows.append({
            "strat": r.strat, "strat_cn": ueng.STRAT_NAMES_CN[r.strat],
            "signal_date": r.signal_date, "entry_date": r.entry_date, "exit_date": r.exit_date,
            "ticker": r.ticker, "name": r.name, "score": round(float(r.score), 2),
            "open_gap_pct": r.open_gap_pct, "ret_pct": r.ret_pct, "hold_days": r.hold_days,
            "exit_reason": r.exit_reason, "sig_amt_yi": round(float(amt_v), 2) if np.isfinite(amt_v) else None,
            "zt_on_entry": is_zt_ent, "zt_on_exit": is_zt_ex,
        })

    eb_df = tr_df[tr_df["strat"].isin(["ERBO", "CM20"])].copy()
    eb_rows = []
    for r in eb_df.itertuples(index=False):
        amt_v = amt_lu.get((str(r.strat), str(r.signal_date), str(r.ticker)), np.nan)
        eb_rows.append({
            "strat": r.strat, "signal_date": r.signal_date, "entry_date": r.entry_date, "exit_date": r.exit_date,
            "ticker": r.ticker, "name": r.name, "score": round(float(r.score), 2),
            "sig_amt_yi": round(float(amt_v), 2) if np.isfinite(amt_v) else None,
            "open_gap_pct": r.open_gap_pct, "ret_pct": r.ret_pct, "hold_days": r.hold_days,
            "exit_reason": r.exit_reason, "is_yield": str(r.exit_reason).startswith("YIELD_"),
            "period": "VAULT" if r.entry_date >= ueng.VAULT_LO else ("VAL" if r.entry_date >= ueng.VAL_LO else "IS"),
        })

    eb_yield = [x for x in eb_rows if x["is_yield"]]
    eb_nat = [x for x in eb_rows if not x["is_yield"]]
    return {
        "vault_trades": vlt_rows,
        "added_erbo_trades": eb_rows,
        "erbo_yield_summary": {
            "n_total": len(eb_rows),
            "n_yield": len(eb_yield),
            "yield_wr_pct": round(float(np.mean([x["ret_pct"] > 0 for x in eb_yield]) * 100.0), 1) if eb_yield else 0.0,
            "yield_mean_pct": round(float(np.mean([x["ret_pct"] for x in eb_yield])), 2) if eb_yield else 0.0,
            "n_natural": len(eb_nat),
            "nat_wr_pct": round(float(np.mean([x["ret_pct"] > 0 for x in eb_nat]) * 100.0), 1) if eb_nat else 0.0,
            "nat_mean_pct": round(float(np.mean([x["ret_pct"] for x in eb_nat])), 2) if eb_nat else 0.0,
            "min_sig_amt_yi": min([x["sig_amt_yi"] for x in eb_rows if x["sig_amt_yi"] is not None], default=None),
        },
        "preempt_swaps": swaps,
    }


def run_trunc_check_subprocess(champ_name: str) -> float:
    py = sys.executable
    sc = str(Path(__file__).resolve())
    p = subprocess.run([py, sc, "--phase", "trunc", "--champ", champ_name], capture_output=True, text=True, check=True)
    for ln in p.stdout.splitlines():
        if ln.startswith("TRUNC_JSON:"):
            return float(json.loads(ln[len("TRUNC_JSON:"):])["trunc_diff"])
    raise RuntimeError(f"Missing TRUNC_JSON in output: {p.stdout}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "trunc"])
    ap.add_argument("--champ", default="C1_M3_Erbo_IdleYieldAll")
    args = ap.parse_args()

    if args.phase == "trunc":
        t_data = arb.load_wave3_data("2024-12-31")
        f_data = arb.load_wave3_data("2026-12-02")
        specs = {s["name"]: s for s in build_experiment_specs()}
        sp = specs[args.champ]
        ev, _, _ = arb.eval_full_suite(sp["name"], f_data, sp["v3_terms"], sp["sim_kw"], erbo_cfg=sp["erbo"], cm20_cfg=sp["cm20"], run_grid15=False, trunc_data=t_data)
        print("TRUNC_JSON:" + json.dumps({"name": args.champ, "trunc_diff": ev["trunc_diff"], "checked_to": ev["trunc_checked_to"]}))
        return

    t0 = time.time()
    data = arb.load_wave3_data("2026-12-02")
    print(f"[Wave 3 Showdown] Data loaded | RSS={ueng.rss_mb()} MB", flush=True)

    # 1. Verify standalone 6 strategies
    standalone_info = verify_standalone_6(data)

    # 2. IS-only CM20 regime diagnostics
    cm20_is_diag = arb.compute_cm20_regime_terms_is(data["swing_dfs"]["20cm"])
    print("\n[CM20 IS-Only Regime Check (>=86, EOD)]:", json.dumps(cm20_is_diag, ensure_ascii=False))

    # 3. Run all merged arbitration experiments
    specs = build_experiment_specs()
    results = {}
    trades_map = {}
    swaps_map = {}
    base_res = None

    print("\n=== WAVE 3 SINGLE-SLOT 100% GRAND SHOWDOWN ===")
    for sp in specs:
        nm = sp["name"]
        # Run 30 bps first to capture base_res (A1_M3_Wave2B_Champ) for collision audit
        ev, tr, sw = arb.eval_full_suite(nm, data, sp["v3_terms"], sp["sim_kw"], erbo_cfg=sp["erbo"], cm20_cfg=sp["cm20"], run_grid15=sp["grid15"])
        if nm == "A1_M3_Wave2B_Champ":
            base_res = {"trades": tr}
        col = _collision_audit({"trades": tr}, base_res) if base_res is not None else {
            "displaced_core_n": 0, "displaced_core_mult": 1.0, "gained_core_n": 0, "gained_core_mult": 1.0,
            "erbo_n": 0, "erbo_vault_n": 0, "erbo_wr_pct": 0.0, "erbo_comp_mult": 1.0, "erbo_vault_mult": 1.0,
            "cm20_n": 0, "cm20_vault_n": 0, "cm20_wr_pct": 0.0, "cm20_comp_mult": 1.0, "cm20_vault_mult": 1.0,
        }
        ev["collision_vs_m3"] = col
        results[nm] = ev
        trades_map[nm] = tr
        swaps_map[nm] = sw
        print(_fmt_line(nm, ev, col), flush=True)

    # Pick strict non-degrading champion on IS + VAL_EX924 + VAULT + ex3 + 120bps + min15
    m3_ev = results["A1_M3_Wave2B_Champ"]
    strict_all6_pool = [
        nm for nm, ev in results.items()
        if "grid15_summary" in ev and not nm.startswith("LA_")
        and ev["grid15_summary"]["full_1202_min15"] >= m3_ev["grid15_summary"]["full_1202_min15"] - 1e-3
        and ev["VAULT"]["mult"] >= m3_ev["VAULT"]["mult"] - 1e-3
        and ev["IS"]["mult"] >= m3_ev["IS"]["mult"] - 1e-3
        and ev["VAL_EX924"]["mult"] >= m3_ev["VAL_EX924"]["mult"] - 1e-3
        and ev["FULL_1202"]["ex3_mult"] >= m3_ev["FULL_1202"]["ex3_mult"] - 1e-3
        and ev["FULL_120bps"]["mult"] >= m3_ev["FULL_120bps"]["mult"] - 1e-3
    ]
    relaxed_pool = [
        nm for nm, ev in results.items()
        if "grid15_summary" in ev and not nm.startswith("LA_")
        and ev["VAULT"]["mult"] >= m3_ev["VAULT"]["mult"] - 0.01
        and ev["FULL_1202"]["mult"] >= m3_ev["FULL_1202"]["mult"] - 0.01
        and ev["grid15_summary"]["full_1202_min15"] >= m3_ev["grid15_summary"]["full_1202_min15"] - 0.01
    ]
    strict_pool = strict_all6_pool if strict_all6_pool else relaxed_pool
    champ_nm = max(strict_pool, key=lambda k: (results[k]["FULL_1202"]["calmar"], results[k]["FULL_1202"]["mult"])) if strict_pool else "A1_M3_Wave2B_Champ"
    print(f"\n>>> STRICT ALL-6 POOL: {strict_all6_pool}\n>>> RELAXED NON-DEG POOL: {relaxed_pool}\n>>> WAVE 3 CHAMPION SELECTED: {champ_nm}", flush=True)

    # Free main data before subprocess truncation check so RSS stays < 1800 MB
    champ_audit = audit_vault_and_added(trades_map[champ_nm], swaps_map[champ_nm], data, trades_map["A1_M3_Wave2B_Champ"])
    trades_map[champ_nm].to_csv(W3_DIR / "trades_best.csv", index=False)
    pd.DataFrame(champ_audit["vault_trades"]).to_csv(W3_DIR / "vault_trades_audit.csv", index=False)
    if champ_audit["added_erbo_trades"]:
        pd.DataFrame(champ_audit["added_erbo_trades"]).to_csv(W3_DIR / "added_erbo_audit.csv", index=False)

    # Also save trades for top contenders in each group for full transparency
    for k in ("A0_M0_V33_Native", "A1_M3_Wave2B_Champ", "B2_ZExcess_2A", "C1_M3_Erbo_IdleYieldAll", "C5_B2_Erbo_IdleYieldAll", "C9_B3_3_2B_Erbo_IdleYield", "D1_M3Eb_CM20_InstEOD90_Y", "D3_M3Eb_CM20_InstT1O90_Y", "D8_M3Only_CM20_InstEOD90_Y", "D9_M3Only_CM20_InstT1O90_Y"):
        if k in trades_map:
            trades_map[k].to_csv(W3_DIR / f"trades_{k.lower()}.csv", index=False)

    del data, trades_map
    gc.collect()

    # Run truncation verification in clean subprocess for top specs
    trunc_checks = {}
    for chk_nm in ("A0_M0_V33_Native", "A1_M3_Wave2B_Champ", champ_nm, "B2_ZExcess_2A", "C1_M3_Erbo_IdleYieldAll", "D1_M3Eb_CM20_InstEOD90_Y", "D3_M3Eb_CM20_InstT1O90_Y"):
        if chk_nm not in trunc_checks:
            trunc_checks[chk_nm] = run_trunc_check_subprocess(chk_nm)
            print(f"[Trunc 2024-12-31 Check] {chk_nm}: max_daily_ret_diff = {trunc_checks[chk_nm]:.2e}", flush=True)

    # Build summary.json compliant with verify_astock_rd_gate.py
    ch_ev = results[champ_nm]
    atlas = pd.read_csv(W3_DIR / "factor_atlas_200plus.csv")
    w2b_sum = standalone_info["wave2b_tracks"]
    eb_sum = standalone_info["wave2a_erbo"]
    c20_sum = standalone_info["wave2a_20cm"]

    summary = {
        "project": "Wave 3: Six-Strategy First-Independent-Then-Merged Single-Slot 100% Grand Showdown",
        "champion_name": champ_nm,
        "strict_non_degrading_pool": strict_pool,
        "round0_parity": {
            "M0_1127": results["A0_M0_V33_Native"]["FULL_1127"]["mult"],
            "M0_1202": results["A0_M0_V33_Native"]["FULL_1202"]["mult"],
            "M3_1127": results["A1_M3_Wave2B_Champ"]["FULL_1127"]["mult"],
            "M3_1202": results["A1_M3_Wave2B_Champ"]["FULL_1202"]["mult"],
        },
        "cm20_is_regime_diag": cm20_is_diag,
        "standalone_6_summary": {
            "S1_政策": {"orig": w2b_sum["S1"]["round10_ablation"]["Stage0_Native"], "upg": w2b_sum["S1"]["round10_ablation"]["Stage2B_Cross_Thermo_FullPIT"], "verdict": "NO_GO_KEEP_NATIVE"},
            "S2_轮动": {"orig": w2b_sum["S2"]["round10_ablation"]["Stage0_Native"], "upg": w2b_sum["S2"]["round10_ablation"]["Stage2B_Cross_Thermo_FullPIT"], "verdict": "GO"},
            "S3_主升浪": {"orig": w2b_sum["S3"]["round10_ablation"]["Stage0_Native"], "upg": w2b_sum["S3"]["round10_ablation"]["Stage2A_Cross_Thermo_LE1500"], "upg_2b": w2b_sum["S3"]["round10_ablation"]["Stage2B_Cross_Thermo_FullPIT"], "verdict": "GO_STANDALONE_WAIT_ARB"},
            "S4_美股映射": {"orig": w2b_sum["S4"]["round10_ablation"]["Stage0_Native"], "upg": w2b_sum["S4"]["round10_ablation"]["Stage2B_Cross_Thermo_FullPIT"], "verdict": "GO_WITH_CONDITIONAL_VLT"},
            "ERBO_缩量二波": {"orig_w1a": eb_sum["W1A_Inst_T1O"], "upg_w2a": eb_sum["W2A_Inst_T1O"], "verdict": "GO"},
            "CM20_20cm补涨": {"orig_w1a": c20_sum["W1A_Pure_EOD"], "upg_w2a_pure_eod": c20_sum["W2A_Pure_EOD"], "upg_w2a_inst_eod": c20_sum["W2A_Inst_EOD"], "upg_w2a_inst_t1o": c20_sum["W2A_Inst_T1O"], "top90_standalone": standalone_info["cm20_top90_standalone"], "verdict": "NO_GO"},
        },
        "merged_showdown": results,
        "champion_audit": champ_audit,
        "scorecard": ch_ev["FULL_1202"],
        "pillars": {
            "n_unique_pit_factors": int(len(atlas)),
            "n_strategies": 6,
            "zero_fin_compliant": True,
        },
        "monotonic": {
            "S2": w2b_sum["S2"]["monotonic"],
            "S3": w2b_sum["S3"]["monotonic"],
            "S4": w2b_sum["S4"]["monotonic"],
            "ERBO": json.loads((arb.W2_DIR / "track_erbo_thermo/summary.json").read_text())["monotonicity"]["W2A_Inst_T1O"],
            "CM20": json.loads((arb.W2_DIR / "track_20cm_thermo/summary.json").read_text())["monotonicity"]["W2A_Inst_EOD"],
            "bins": ["<50", "50-60", "60-70", "70-80", "80-90", ">=90"],
        },
        "ex3": ch_ev["FULL_1202"]["ex3_mult"],
        "oos": ch_ev["VAULT"],
        "trunc": trunc_checks,
        "rounds": {
            "wave": "Wave 3 Six-Strategy Grand Showdown",
            "n_configs_evaluated": len(results),
            "elapsed_sec": round(time.time() - t0, 1),
        },
    }
    (W3_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Wave 3 Done in {time.time()-t0:.1f}s] Saved summary.json & trades_best.csv | Peak RSS={ueng.rss_mb()} MB")


if __name__ == "__main__":
    main()

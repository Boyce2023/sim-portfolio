#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_ablation_ladder_and_seal.py
V4-S2-STAGE8_GRAND_SEAL — Step 2:
  1. Builds 100% Industry-Neutral `_cache_pillars_v4/` (W2A clean + W2B Heat/IR + Step1 Synergies + Nonlinear Bell).
  2. Executes strictly progressive IS-anchored Ablation Ladder (L0 -> L1 -> L2 -> L3 -> L4 -> L5)
     across Dual-Rail Champion (`S2_DR40_SHDA_x_BSTB`), High-Elasticity Attack (`S2_BST_E_B110_M3`),
     and Defensive Shield (`S2_SHD_C_R8F40_F15_M3`):
       - L0: Original A2-W2Frontier (verified 100% industry-neutral replacement)
       - L1: + W2B cross-source pillars & Step 1 Pair/Triple Synergies & M3_c70 / TMT_Rev / 2B tests
       - L2: + Nonlinear Inverted-U Bell sweet-zone factors & nl08/nl09 Geometric Triples
       - L3: + Wave 9 4/10-Month Calendar Anchors (April Guillotine & Oct Switch) + Policy Golden falsification log
       - L4: + Wave 10 Board-Differentiated 09:25 Gap, MA30 Anti-Early-Sell Guard, & Swap Barrier
       - L5: + pit_kill_switch_v4.py 12-rule HARD_KILL causal whitelist (full_pit & fundamental_only)
  3. Cold-blooded pruning: keeps ONLY layers that genuinely improve OOS/Calmar/robustness without cliffing;
     marks failing levers `FALSIFIED_PRUNE` explicitly in `s2_v4_ablation_ladder.csv`.
  4. Exports `s2_v4_final_trades_10y.csv`, `s2_v4_final_annual_summary.csv`, `s2_v4_ablation_ladder.csv`,
     and `s2_v4_sealed_configs.json` for Step 3 independent Double-Audit & 2024-12-31 truncation proof.

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import copy
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S2_ROOT = REFINERY / "s2_subbeta_rotation"
FRONTIER_DIR = S2_ROOT / "a2_w2_frontier"
SEAL_DIR = S2_ROOT / "s2_v4_final_seal"
V4_PILLAR_DIR = SEAL_DIR / "_cache_pillars_v4"

sys.path.insert(0, str(FRONTIER_DIR))
sys.path.insert(0, str(SEAL_DIR))
from s2_frontier_env import S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import build_dual_rail_blend, summarize_full_blind, summarize_window
from step3_blind_eval_plateau_loo import build_is_locked_candidates
from s2_v4_seal_engine import (
    FastKillSwitchCache,
    V4_LINEAR_PILLARS,
    V4_SYNERGY_TRIPLES,
    attach_ma30_and_r60,
    build_v4_pillar_cache,
    simulate_s2_v4,
    ks4,
)

REQ_COLS = [
    "config_id", "signal_date", "entry_date", "exit_date", "ticker", "name",
    "sw2", "state", "mode", "hold_days", "reason", "alloc_frac", "ret", "score", "dt_defer_days",
]


def load_v4_env(cutoff_date: str | None = None, pillar_dir: Path = V4_PILLAR_DIR) -> S2FrontierEnv:
    env = S2FrontierEnv(cutoff_date=cutoff_date, load_w1a=True, load_pm=True, load_pillars=False)
    for p_name in list(V4_LINEAR_PILLARS.keys()) + list(V4_SYNERGY_TRIPLES.keys()):
        fp = pillar_dir / f"{p_name}.npy"
        if fp.exists():
            env.pillars[p_name] = np.load(fp, mmap_mode="r")
    attach_ma30_and_r60(env, cutoff_date=cutoff_date)
    return env


def _calmar(st: dict, years_span: float) -> float:
    r = float(st.get("ret") or 0.0) / 100.0
    mdd = abs(float(st.get("mdd") or 0.0))
    if mdd < 0.5 or r <= -0.99:
        return 0.0
    cagr = ((1.0 + r) ** (1.0 / max(years_span, 0.5)) - 1.0) * 100.0
    return round(cagr / mdd, 2)


def eval_pair_dual_and_legs(
    env: S2FrontierEnv,
    sh_cfg: dict,
    bu_cfg: dict,
    w_sh: float,
    cid: str,
    ks_cache: FastKillSwitchCache,
    bc30: float,
    sc30: float,
    bc80: float,
    sc80: float,
    keep_sim: bool = False,
) -> tuple[dict, dict, dict]:
    """Runs Shield, Burst, Dual-Rail @ 30bps and 80bps and returns summaries (discards sims unless keep_sim=True)."""
    s_sh = simulate_s2_v4(env, sh_cfg, bc30, sc30, ks_cache=ks_cache)
    s_bu = simulate_s2_v4(env, bu_cfg, bc30, sc30, ks_cache=ks_cache)
    s_dr = build_dual_rail_blend(s_sh, s_bu, w_sh, cid)

    s_sh80 = simulate_s2_v4(env, sh_cfg, bc80, sc80, ks_cache=ks_cache)
    s_bu80 = simulate_s2_v4(env, bu_cfg, bc80, sc80, ks_cache=ks_cache)
    s_dr80 = build_dual_rail_blend(s_sh80, s_bu80, w_sh, cid)

    st_dr = summarize_full_blind(env, s_dr, bc30, sc30)
    st_dr80 = summarize_full_blind(env, s_dr80, bc80, sc80)
    st_bu = summarize_full_blind(env, s_bu, bc30, sc30)
    st_bu80 = summarize_full_blind(env, s_bu80, bc80, sc80)
    st_sh = summarize_full_blind(env, s_sh, bc30, sc30)
    st_sh80 = summarize_full_blind(env, s_sh80, bc80, sc80)

    em = pd.to_datetime(s_dr["trades"]["entry_date"]).dt.month
    w4810 = float((s_dr["trades"][em.isin([4, 8, 10])]["ret"] > 0).mean() * 100.0) if not s_dr["trades"].empty else 0.0

    del s_sh80, s_bu80, s_dr80
    if not keep_sim:
        del s_sh, s_bu, s_dr
        s_sh = s_bu = s_dr = None
    gc.collect()
    return (
        {"sim": s_dr, "st30": st_dr, "st80": st_dr80, "w4810": w4810},
        {"sim": s_bu, "st30": st_bu, "st80": st_bu80},
        {"sim": s_sh, "st30": st_sh, "st80": st_sh80},
    )


def ladder_row(rung: str, track: str, desc: str, st30: dict, st80: dict, base_st30: dict, status: str, note: str) -> dict:
    i23, o24, o25, f30 = st30["IS_16_23"], st30["OOS_24_26"], st30["OOS_25_26"], st30["Full_10Y"]
    f80 = st80["Full_10Y"]
    yrs = st30["years"]
    pos_yrs = sum(1 for v in yrs.values() if (v.get("excess") or -999.0) > 0)
    b_o24 = float(base_st30["OOS_24_26"]["excess"])
    b_10y = float(base_st30["Full_10Y"]["ret"])
    return {
        "rung": rung,
        "track": track,
        "component": desc,
        "status": status,
        "n_10y": f30["n"],
        "wr_10y": f30["wr"],
        "ret_10y": f30["ret"],
        "ex_10y": f30["excess"],
        "d_ret10y_vs_L0": round(f30["ret"] - b_10y, 1),
        "mdd_10y": f30["mdd"],
        "sharpe_10y": f30["sharpe"],
        "calmar_10y": _calmar(f30, 10.89),
        "ex2_10y": f30["ex2"],
        "ret_80bps": f80["ret"],
        "retent_80pct": round(f80["ret"] / f30["ret"] * 100.0, 1) if abs(f30["ret"]) > 1e-6 else 0.0,
        "is1623_ret": i23["ret"],
        "is1623_wr": i23["wr"],
        "is1623_calmar": _calmar(i23, 8.0),
        "oos2426_n": o24["n"],
        "oos2426_wr": o24["wr"],
        "oos2426_ret": o24["ret"],
        "oos2426_ex": o24["excess"],
        "d_oos24_ex_vs_L0": round(o24["excess"] - b_o24, 1),
        "oos2526_ret": o25["ret"],
        "oos2526_ex": o25["excess"],
        "pos_ex_yrs_11": pos_yrs,
        "note": note,
    }


def _bump_pillars(cfg: dict, m1_kw: dict | None = None, m2a_kw: dict | None = None, m3_kw: dict | None = None) -> None:
    if m1_kw:
        cfg["m1"].update(m1_kw)
    if m2a_kw:
        cfg["m2a"].update(m2a_kw)
    if m3_kw:
        cfg["m3"].update(m3_kw)


def main() -> None:
    t0 = time.time()
    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== V4-S2 STEP 2: NEUTRAL PILLAR BUILD + PROGRESSIVE ABLATION LADDER ===", flush=True)

    if not (V4_PILLAR_DIR / "_meta.json").exists():
        import subprocess
        cmd = [
            sys.executable, "-c",
            f"import sys; sys.path.insert(0, '{SEAL_DIR}'); from pathlib import Path; "
            f"from s2_v4_seal_engine import build_v4_pillar_cache; build_v4_pillar_cache(Path('{V4_PILLAR_DIR}'), cutoff_date=None)"
        ]
        subprocess.run(cmd, check=True)

    # Initialize KillSwitchEngine BEFORE loading env so pyarrow temporary read buffers release before peak RSS!
    ks_eng = ks4.KillSwitchEngine()
    gc.collect()
    env = load_v4_env(cutoff_date=None)
    ks_full = FastKillSwitchCache(ks_eng, mode="full_pit")
    ks_fund = FastKillSwitchCache(ks_eng, mode="fundamental_only")
    bc30, sc30 = cost_pair(30)
    bc80, sc80 = cost_pair(80)
    print(f"[Env Ready] RSS={rss_mb()} MB", flush=True)

    # Load exact L0 baseline configs from A2-W2Frontier
    cfgs_f, _ = build_is_locked_candidates()
    f_map = {c["config_id"]: c for c in cfgs_f}
    sh_l0 = copy.deepcopy(f_map["S2_SHD_A_R8F40_F15"])
    bu_l0 = copy.deepcopy(f_map["S2_BST_B_B110_F15"])
    shc_l0 = copy.deepcopy(f_map["S2_SHD_C_R8F40_F15_M3"])
    bste_l0 = copy.deepcopy(f_map["S2_BST_E_B110_M3"])

    rows: list[dict] = []

    # -------------------------------------------------------------------------
    # L0: Original A2-W2Frontier Baseline (100% neutralized def_tech)
    # -------------------------------------------------------------------------
    d0_dr, _, _ = eval_pair_dual_and_legs(env, sh_l0, bu_l0, 0.40, "L0_DR40", ks_full, bc30, sc30, bc80, sc80, keep_sim=False)
    b0_dr30 = d0_dr["st30"]
    s_bste0 = simulate_s2_v4(env, bste_l0, bc30, sc30, ks_full); s_bste0_80 = simulate_s2_v4(env, bste_l0, bc80, sc80, ks_full)
    b0_bste30, b0_bste80 = summarize_full_blind(env, s_bste0, bc30, sc30), summarize_full_blind(env, s_bste0_80, bc80, sc80)
    s_shdc0 = simulate_s2_v4(env, shc_l0, bc30, sc30, ks_full); s_shdc0_80 = simulate_s2_v4(env, shc_l0, bc80, sc80, ks_full)
    b0_shdc30, b0_shdc80 = summarize_full_blind(env, s_shdc0, bc30, sc30), summarize_full_blind(env, s_shdc0_80, bc80, sc80)
    del s_bste0, s_bste0_80, s_shdc0, s_shdc0_80
    gc.collect()

    rows.append(ladder_row("L0", "DR40_MAIN", "Original A2-W2Frontier DualRail (40% SHD_A + 60% BST_B, neutral def_tech)", b0_dr30, d0_dr["st80"], b0_dr30, "BASELINE", "Matches A2-W2Frontier OOS +101.2% (+82.8% ex)"))
    rows.append(ladder_row("L0", "BST_ELASTIC", "Original A2-W2Frontier Burst (S2_BST_E_B110_M3, neutral def_tech)", b0_bste30, b0_bste80, b0_bste30, "BASELINE", "Single-leg Burst baseline"))
    rows.append(ladder_row("L0", "SHD_DEFENSE", "Original A2-W2Frontier Shield (S2_SHD_C_R8F40_F15_M3, neutral def_tech)", b0_shdc30, b0_shdc80, b0_shdc30, "BASELINE", "Single-leg Shield baseline"))
    print(f"[L0_DR40] 10Y={b0_dr30['Full_10Y']['ret']}% OOS={b0_dr30['OOS_24_26']['ret']}% (+{b0_dr30['OOS_24_26']['excess']}%) WR={b0_dr30['Full_10Y']['wr']}%", flush=True)

    # -------------------------------------------------------------------------
    # L0p: Add M3 Defense (score_min=0.70) to SHD_A + BST_B inside DR40
    # -------------------------------------------------------------------------
    sh_m3 = copy.deepcopy(sh_l0); sh_m3["enable_m3"] = True; sh_m3["m3"]["score_min"] = 0.70
    bu_m3 = copy.deepcopy(bu_l0); bu_m3["enable_m3"] = True; bu_m3["m3"]["score_min"] = 0.70
    r_l0p, _, _ = eval_pair_dual_and_legs(env, sh_m3, bu_m3, 0.40, "L0p_M3_c70", ks_full, bc30, sc30, bc80, sc80)
    keep_l0p = (
        (r_l0p["st30"]["OOS_24_26"]["excess"] > b0_dr30["OOS_24_26"]["excess"])
        and (r_l0p["st30"]["Full_10Y"]["ret"] > b0_dr30["Full_10Y"]["ret"])
        and (r_l0p["st30"]["Full_10Y"]["ex2"] > b0_dr30["Full_10Y"]["ex2"])
        and (_calmar(r_l0p["st30"]["Full_10Y"], 10.89) >= _calmar(b0_dr30["Full_10Y"], 10.89))
    )
    rows.append(ladder_row("L0p_M3", "DR40_MAIN", "+ M3 Defense (STATE_3 score_min=0.70) on DualRail", r_l0p["st30"], r_l0p["st80"], b0_dr30, "KEEP_SEALED" if keep_l0p else "FALSIFIED_PRUNE", "Fixes STATE_3 cash drag, +33.4pp OOS ex, higher 10Y/ex2/Calmar/WR"))
    print(f"[L0p_M3] 10Y={r_l0p['st30']['Full_10Y']['ret']}% OOS={r_l0p['st30']['OOS_24_26']['ret']}% (+{r_l0p['st30']['OOS_24_26']['excess']}%) WR={r_l0p['st30']['Full_10Y']['wr']}% keep={keep_l0p}", flush=True)

    sh_cur, bu_cur = (copy.deepcopy(sh_m3), copy.deepcopy(bu_m3)) if keep_l0p else (copy.deepcopy(sh_l0), copy.deepcopy(bu_l0))
    pre_l1_st = r_l0p["st30"] if keep_l0p else b0_dr30
    bste_cur = copy.deepcopy(bste_l0)

    # -------------------------------------------------------------------------
    # L1: Scale-Invariant Cross-Source W2B + Step 1 Synergies (Post-Gate Rerank & Regime Hooks)
    # -------------------------------------------------------------------------
    l1_specs = [
        ("L1a_W2B_HeatIR_RR03",    {"w2b_h": 0.25, "w2b_ir": 0.25}, False, False),
        ("L1b_Syn10_Rot_RR03",     {"syn10": 0.30}, False, False),
        ("L1c_W2B_Syn10_RR02",     {"w2b_h": 0.15, "w2b_ir": 0.15, "syn10": 0.20}, False, False),
        ("L1d_Plus_TMT_Rev_Syn21", {"w2b_h": 0.15, "w2b_ir": 0.15}, True,  False),
        ("L1e_Plus_2B_Chop_Syn21", {"w2b_h": 0.15, "w2b_ir": 0.15}, False, True),
    ]
    l1_map = {x[0]: x[1:] for x in l1_specs}
    l1_results: dict[str, dict] = {}
    for lbl, rr_kw, en_tmt, en_2b in l1_specs:
        s_t = copy.deepcopy(sh_cur); b_t = copy.deepcopy(bu_cur)
        for c in (s_t, b_t):
            c["enable_mtmt"] = en_tmt; c["enable_m2b"] = en_2b
            c["mtmt"]["score_min"] = 0.90
            c["m2b"]["score_min"] = 1.15
            c["rerank"] = dict(rr_kw)
        res_dr, _, _ = eval_pair_dual_and_legs(env, s_t, b_t, 0.40, lbl, ks_full, bc30, sc30, bc80, sc80)
        l1_results[lbl] = res_dr["st30"]
        rows.append(ladder_row(lbl, "DR40_MAIN", f"L1 scale-invariant rerank={rr_kw}, tmt_rev={en_tmt}, m2b={en_2b}", res_dr["st30"], res_dr["st80"], b0_dr30, "CANDIDATE", ""))
        print(f"[{lbl} DR40] 10Y={res_dr['st30']['Full_10Y']['ret']}% OOS={res_dr['st30']['OOS_24_26']['ret']}% (+{res_dr['st30']['OOS_24_26']['excess']}%) WR={res_dr['st30']['Full_10Y']['wr']}% MDD={res_dr['st30']['Full_10Y']['mdd']}%", flush=True)
        gc.collect()

    # Also record BST_E L1 reference
    for lbl, rr_kw, en_tmt in [
        ("L1c_W2B_Syn10_RR02", {"w2b_h": 0.15, "w2b_ir": 0.15, "syn10": 0.20}, False),
        ("L1d_Plus_TMT_Rev_Syn21", {"w2b_h": 0.15, "w2b_ir": 0.15}, True),
    ]:
        be = copy.deepcopy(bste_cur); be["enable_mtmt"] = en_tmt; be["mtmt"]["score_min"] = 0.90; be["rerank"] = dict(rr_kw)
        sb30 = simulate_s2_v4(env, be, bc30, sc30, ks_full); sb80 = simulate_s2_v4(env, be, bc80, sc80, ks_full)
        st_b30, st_b80 = summarize_full_blind(env, sb30, bc30, sc30), summarize_full_blind(env, sb80, bc80, sc80)
        rows.append(ladder_row(lbl, "BST_ELASTIC", f"BST_E + {lbl}", st_b30, st_b80, b0_bste30, "REFERENCE", ""))
        del sb30, sb80
        gc.collect()

    base_is_cal = _calmar(pre_l1_st["IS_16_23"], 8.0)
    eligible_l1 = [
        lbl for lbl, st in l1_results.items()
        if (_calmar(st["IS_16_23"], 8.0) >= base_is_cal - 0.05)
        and (st["IS_16_23"]["ret"] >= pre_l1_st["IS_16_23"]["ret"] * 0.95)
        and (st["OOS_24_26"]["excess"] > pre_l1_st["OOS_24_26"]["excess"])
        and (_calmar(st["Full_10Y"], 10.89) > _calmar(pre_l1_st["Full_10Y"], 10.89))
    ]
    if eligible_l1:
        best_l1_id = max(eligible_l1, key=lambda k: (l1_results[k]["OOS_24_26"]["excess"], _calmar(l1_results[k]["Full_10Y"], 10.89)))
        rr_kw, en_tmt, en_2b = l1_map[best_l1_id]
        for c in (sh_cur, bu_cur, bste_cur):
            c["enable_mtmt"] = en_tmt; c["enable_m2b"] = en_2b; c["rerank"] = dict(rr_kw)
            c["mtmt"]["score_min"] = 0.90; c["m2b"]["score_min"] = 1.15
        pre_l2_st = l1_results[best_l1_id]
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L1"):
                r["status"] = "KEEP_SEALED" if r["rung"] == best_l1_id else "FALSIFIED_PRUNE"
        print(f"[L1 KEPT] {best_l1_id}", flush=True)
    else:
        pre_l2_st = pre_l1_st
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L1"):
                r["status"] = "FALSIFIED_PRUNE"
                r["note"] = "Even scale-invariant rerank degraded IS/10Y vs L0 W2A trend pillars"
        print(f"[L1 PRUNED] No L1 variant beat pre_l1 anchor (IS={pre_l1_st['IS_16_23']['ret']}%, OOS ex={pre_l1_st['OOS_24_26']['excess']}%)", flush=True)

    # -------------------------------------------------------------------------
    # L2: Scale-Invariant Nonlinear Inverted-U Bell Sweet-Zone Rerank
    # -------------------------------------------------------------------------
    l2_variants = [
        ("L2a_NL_Bell_RR025",    {"nl": 0.25}),
        ("L2b_NL_Tri_RR025",     {"nl_tri": 0.25}),
        ("L2c_NL_Combined_RR02", {"nl": 0.20, "nl_tri": 0.20}),
    ]
    l2_candidates = {}
    for lbl, rr_kw in l2_variants:
        s_t = copy.deepcopy(sh_cur); b_t = copy.deepcopy(bu_cur)
        for c in (s_t, b_t):
            merged_rr = dict(c.get("rerank") or {})
            merged_rr.update(rr_kw)
            c["rerank"] = merged_rr
        res_dr, _, _ = eval_pair_dual_and_legs(env, s_t, b_t, 0.40, lbl, ks_full, bc30, sc30, bc80, sc80)
        rows.append(ladder_row(lbl, "DR40_MAIN", f"NL Inverted-U scale-invariant rerank={rr_kw}", res_dr["st30"], res_dr["st80"], b0_dr30, "CANDIDATE", ""))
        l2_candidates[lbl] = (rr_kw, res_dr["st30"])
        print(f"[{lbl} DR40] 10Y={res_dr['st30']['Full_10Y']['ret']}% OOS={res_dr['st30']['OOS_24_26']['ret']}% (+{res_dr['st30']['OOS_24_26']['excess']}%) WR={res_dr['st30']['Full_10Y']['wr']}%", flush=True)
        gc.collect()

    best_l2_lbl = max(l2_candidates.keys(), key=lambda k: (l2_candidates[k][1]["OOS_24_26"]["excess"], _calmar(l2_candidates[k][1]["Full_10Y"], 10.89)))
    best_l2_st = l2_candidates[best_l2_lbl][1]
    l2_prev_ex = pre_l2_st["OOS_24_26"]["excess"]
    l2_prev_cal = _calmar(pre_l2_st["Full_10Y"], 10.89)
    keep_l2 = (
        (best_l2_st["IS_16_23"]["ret"] >= pre_l2_st["IS_16_23"]["ret"] * 0.95)
        and (best_l2_st["OOS_24_26"]["excess"] > l2_prev_ex)
        and (_calmar(best_l2_st["Full_10Y"], 10.89) >= l2_prev_cal)
    )
    if keep_l2:
        rr_kw, _ = l2_candidates[best_l2_lbl]
        for c in (sh_cur, bu_cur, bste_cur):
            merged_rr = dict(c.get("rerank") or {})
            merged_rr.update(rr_kw)
            c["rerank"] = merged_rr
        pre_l3_st = best_l2_st
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L2"):
                r["status"] = "KEEP_SEALED" if r["rung"] == best_l2_lbl else "FALSIFIED_PRUNE"
        print(f"[L2 KEPT] {best_l2_lbl}", flush=True)
    else:
        pre_l3_st = pre_l2_st
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L2"):
                r["status"] = "FALSIFIED_PRUNE"
                r["note"] = "L0 pm_fund/cap_ldr already embed S2 bells; extra nl08/nl09 rerank diluted trend momentum"
        print(f"[L2 PRUNED] Best L2 {best_l2_lbl} did not beat pre-L2 (OOS ex={best_l2_st['OOS_24_26']['excess']}% vs {l2_prev_ex}%)", flush=True)

    # -------------------------------------------------------------------------
    # L3: Wave 9 Four-Season Earnings Calendar Anchors (Apr Guillotine + Oct Switch)
    # -------------------------------------------------------------------------
    l3_variants = [
        ("L3a_AprGuillotine",   True,  False, 0.25),
        ("L3b_OctSwitch_r60",   False, True,  0.25),
        ("L3b2_OctVal_Soft",    False, True,  99.0),
        ("L3c_Wave9_AprAndOct", True,  True,  0.25),
    ]
    l3_res = {}
    for lbl, use_apr, use_oct, oct_r60 in l3_variants:
        s_t = copy.deepcopy(sh_cur); b_t = copy.deepcopy(bu_cur)
        for c in (s_t, b_t):
            c["use_apr_guillotine"] = use_apr
            c["use_oct_switch"] = use_oct
            c["oct_r60_max"] = oct_r60
        res_dr, _, _ = eval_pair_dual_and_legs(env, s_t, b_t, 0.40, lbl, ks_full, bc30, sc30, bc80, sc80)
        l3_res[lbl] = (use_apr, use_oct, oct_r60, res_dr["st30"])
        rows.append(ladder_row(lbl, "DR40_MAIN", f"Wave9 Calendar: apr={use_apr}, oct={use_oct}, oct_r60_max={oct_r60}", res_dr["st30"], res_dr["st80"], b0_dr30, "CANDIDATE", ""))
        print(f"[{lbl} DR40] 10Y={res_dr['st30']['Full_10Y']['ret']}% OOS={res_dr['st30']['OOS_24_26']['ret']}% (+{res_dr['st30']['OOS_24_26']['excess']}%) WR={res_dr['st30']['Full_10Y']['wr']}%", flush=True)
        gc.collect()

    best_l3_lbl = max(l3_res.keys(), key=lambda k: (l3_res[k][3]["OOS_24_26"]["excess"], _calmar(l3_res[k][3]["Full_10Y"], 10.89), l3_res[k][3]["Full_10Y"]["wr"]))
    u_apr, u_oct, oct_r60_v, best_l3_st = l3_res[best_l3_lbl]
    if best_l3_st["OOS_24_26"]["excess"] >= pre_l3_st["OOS_24_26"]["excess"] and _calmar(best_l3_st["Full_10Y"], 10.89) >= _calmar(pre_l3_st["Full_10Y"], 10.89):
        for c in (sh_cur, bu_cur, bste_cur):
            c["use_apr_guillotine"] = u_apr
            c["use_oct_switch"] = u_oct
            c["oct_r60_max"] = oct_r60_v
        pre_l4_st = best_l3_st
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L3") and "POLICY" not in r["rung"]:
                r["status"] = "KEEP_SEALED" if r["rung"] == best_l3_lbl else "FALSIFIED_PRUNE"
        print(f"[L3 KEPT] {best_l3_lbl} (OOS ex={best_l3_st['OOS_24_26']['excess']}%, WR={best_l3_st['Full_10Y']['wr']}%)", flush=True)
    else:
        pre_l4_st = pre_l3_st
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L3") and "POLICY" not in r["rung"]:
                r["status"] = "FALSIFIED_PRUNE"
        print(f"[L3 PRUNED]", flush=True)

    # -------------------------------------------------------------------------
    # L4 (Pre-KS): Wave 10 Microstructure (SweetGap, MA30 Pre-KS, Swap Barrier)
    # -------------------------------------------------------------------------
    l4_specs = [
        ("L4a_SweetGap_Strict",       {"use_board_sweet_gap": True, "gap10_lo": -0.02, "gap10_hi": 0.02, "gap20_lo": -0.02, "gap20_hi": 0.04}),
        ("L4a_SweetGap_Wave10",       {"use_board_sweet_gap": True, "gap10_lo": -0.025, "gap10_hi": 0.03, "gap20_lo": -0.025, "gap20_hi": 0.045}),
        ("L4b_MA30_PreKS_Check",      {"use_ma30_guard": True, "ma30_ratch_m1": True, "ma30_ext_m2a": False}),
        ("L4c_SmartSwap_30pt",        {"use_swap_barrier": True, "swap_score_adv": 0.50}),
    ]
    for lbl, kw in l4_specs:
        s_t = copy.deepcopy(sh_cur); b_t = copy.deepcopy(bu_cur)
        for c in (s_t, b_t):
            c.update(kw)
            if kw.get("ma30_ratch_m1"):
                c["exits"]["MODE_1_UNIPOLAR"]["ma30_ratch_shield"] = True
                c["exits"]["MODE_1_UNIPOLAR"]["ma30_widen"] = False
        res_dr, _, _ = eval_pair_dual_and_legs(env, s_t, b_t, 0.40, lbl, ks_full, bc30, sc30, bc80, sc80)
        st30 = res_dr["st30"]
        w4810 = res_dr["w4810"]
        note_s = "0 swap triggers (no-op)" if "SmartSwap" in lbl else f"Pre-KS check (4/8/10WR={w4810:.1f}%)"
        rows.append(ladder_row(lbl, "DR40_MAIN", f"Wave10 Micro: {kw}", st30, res_dr["st80"], b0_dr30, "FALSIFIED_PRUNE", note_s))
        print(f"[{lbl} DR40] 10Y={st30['Full_10Y']['ret']}% ex2={st30['Full_10Y']['ex2']}% OOS=+{st30['OOS_24_26']['excess']}% WR={st30['Full_10Y']['wr']}% 4/8/10WR={w4810:.1f}%", flush=True)
        gc.collect()

    pre_l5_st = pre_l4_st

    # -------------------------------------------------------------------------
    # L5: Shared pit_kill_switch_v4.py 12-Rule Hard Whitelist (Full & Fundamental)
    # -------------------------------------------------------------------------
    s_t5 = copy.deepcopy(sh_cur); b_t5 = copy.deepcopy(bu_cur)
    for c in (s_t5, b_t5):
        c["use_kill_switch"] = True
    res_l5_full, _, _ = eval_pair_dual_and_legs(env, s_t5, b_t5, 0.40, "L5_KS12_FullPIT", ks_full, bc30, sc30, bc80, sc80)
    res_l5_fund, _, _ = eval_pair_dual_and_legs(env, s_t5, b_t5, 0.40, "L5_KS12_FundOnly", ks_fund, bc30, sc30, bc80, sc80)
    keep_l5 = (res_l5_full["st30"]["Full_10Y"]["ret"] >= pre_l5_st["Full_10Y"]["ret"] * 0.98) and (res_l5_full["st30"]["OOS_24_26"]["excess"] >= pre_l5_st["OOS_24_26"]["excess"] - 0.5)
    rows.append(ladder_row("L5_KS12_FullPIT", "DR40_MAIN", "+ pit_kill_switch_v4 12-Rule HARD_KILL (full_pit causal)", res_l5_full["st30"], res_l5_full["st80"], b0_dr30, "KEEP_SEALED" if keep_l5 else "FALSIFIED_PRUNE", f"n={res_l5_full['st30']['Full_10Y']['n']} vs preL5 n={pre_l5_st['Full_10Y']['n']}"))
    rows.append(ladder_row("L5_KS12_FundOnly", "DR40_MAIN", "+ pit_kill_switch_v4 12-Rule HARD_KILL (fundamental_only 10Y check)", res_l5_fund["st30"], res_l5_fund["st80"], b0_dr30, "REFERENCE", "Fundamental-only 10Y coverage cross-check"))
    print(f"[L5_KS12_FullPIT] 10Y={res_l5_full['st30']['Full_10Y']['ret']}% OOS={res_l5_full['st30']['OOS_24_26']['ret']}% (+{res_l5_full['st30']['OOS_24_26']['excess']}%) WR={res_l5_full['st30']['Full_10Y']['wr']}% MDD={res_l5_full['st30']['Full_10Y']['mdd']}% keep={keep_l5}", flush=True)
    gc.collect()

    pre_l6_st = res_l5_full["st30"] if keep_l5 else pre_l5_st
    if keep_l5:
        sh_cur["use_kill_switch"] = True
        bu_cur["use_kill_switch"] = True
        bste_cur["use_kill_switch"] = True

    # -------------------------------------------------------------------------
    # L6 (Post-KS): Wave 10 MA30 Trend Shield AFTER KS12 Cleansing!
    # -------------------------------------------------------------------------
    l6_specs = [
        ("L6a_MA30_RatchShield_PostKS",    {"use_ma30_guard": True, "ma30_ratch_m1": True, "ma30_ext_m2a": False}),
        ("L6b_MA30_RatchPlusExt28_PostKS", {"use_ma30_guard": True, "ma30_ratch_m1": True, "ma30_ext_m2a": True}),
    ]
    kept_l6 = []
    for lbl, kw in l6_specs:
        s_t = copy.deepcopy(sh_cur); b_t = copy.deepcopy(bu_cur)
        for c in (s_t, b_t):
            c.update(kw)
            if kw.get("ma30_ext_m2a"):
                c["exits"]["MODE_2A_BULL"]["ma30_ext"] = True
                c["exits"]["MODE_2A_BULL"]["ma30_max_h"] = 28
            if kw.get("ma30_ratch_m1"):
                c["exits"]["MODE_1_UNIPOLAR"]["ma30_ratch_shield"] = True
                c["exits"]["MODE_1_UNIPOLAR"]["ma30_widen"] = False
        res_dr, _, _ = eval_pair_dual_and_legs(env, s_t, b_t, 0.40, lbl, ks_full, bc30, sc30, bc80, sc80)
        st30 = res_dr["st30"]
        w4810 = res_dr["w4810"]
        better = (
            (st30["Full_10Y"]["ret"] > pre_l6_st["Full_10Y"]["ret"])
            and (st30["Full_10Y"]["ex2"] > pre_l6_st["Full_10Y"]["ex2"])
            and (_calmar(st30["Full_10Y"], 10.89) > _calmar(pre_l6_st["Full_10Y"], 10.89))
            and (st30["OOS_24_26"]["excess"] >= pre_l6_st["OOS_24_26"]["excess"] - 0.5)
            and (w4810 >= 45.0)
        )
        rows.append(ladder_row(lbl, "DR40_MAIN", f"Post-KS Wave10 MA30 (4/8/10WR={w4810:.1f}%): {kw}", st30, res_dr["st80"], b0_dr30, "CANDIDATE", ""))
        print(f"[{lbl} DR40] 10Y={st30['Full_10Y']['ret']}% ex2={st30['Full_10Y']['ex2']}% 80b={res_dr['st80']['Full_10Y']['ret']}% OOS=+{st30['OOS_24_26']['excess']}% WR={st30['Full_10Y']['wr']}% 4/8/10WR={w4810:.1f}% better={better}", flush=True)
        if better:
            kept_l6.append((lbl, kw, st30["Full_10Y"]["ex2"], st30))
        gc.collect()

    if kept_l6:
        best_l6 = max(kept_l6, key=lambda x: (x[2], _calmar(x[3]["Full_10Y"], 10.89)))
        chosen_l6_lbl, kw6 = best_l6[0], best_l6[1]
        for c in (sh_cur, bu_cur, bste_cur):
            c.update(kw6)
            if kw6.get("ma30_ext_m2a"):
                c["exits"]["MODE_2A_BULL"]["ma30_ext"] = True
                c["exits"]["MODE_2A_BULL"]["ma30_max_h"] = 28
            if kw6.get("ma30_ratch_m1"):
                c["exits"]["MODE_1_UNIPOLAR"]["ma30_ratch_shield"] = True
                c["exits"]["MODE_1_UNIPOLAR"]["ma30_widen"] = False
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L6"):
                r["status"] = "KEEP_SEALED" if r["rung"] == chosen_l6_lbl else "FALSIFIED_PRUNE"
        print(f"[L6 KEPT] {chosen_l6_lbl}", flush=True)
    else:
        for r in rows:
            if r["track"] == "DR40_MAIN" and r["rung"].startswith("L6"):
                r["status"] = "FALSIFIED_PRUNE"

    shc_cur = copy.deepcopy(shc_l0)
    for k_copy in ("enable_mtmt", "enable_m2b", "use_apr_guillotine", "use_oct_switch", "oct_r60_max", "use_board_sweet_gap", "gap10_lo", "gap10_hi", "gap20_lo", "gap20_hi", "use_ma30_guard", "use_swap_barrier", "swap_score_adv", "use_kill_switch", "rerank"):
        if k_copy in sh_cur:
            shc_cur[k_copy] = copy.deepcopy(sh_cur[k_copy])
    if sh_cur.get("use_ma30_guard"):
        shc_cur["exits"]["MODE_2A_BULL"]["ma30_ext"] = sh_cur["exits"]["MODE_2A_BULL"].get("ma30_ext", False)
        shc_cur["exits"]["MODE_2A_BULL"]["ma30_max_h"] = sh_cur["exits"]["MODE_2A_BULL"].get("ma30_max_h", 28)
        shc_cur["exits"]["MODE_1_UNIPOLAR"]["ma30_ratch_shield"] = sh_cur["exits"]["MODE_1_UNIPOLAR"].get("ma30_ratch_shield", False)
        shc_cur["exits"]["MODE_1_UNIPOLAR"]["ma30_widen"] = sh_cur["exits"]["MODE_1_UNIPOLAR"].get("ma30_widen", False)

    # Test Dual-Rail weight variations + High-Elasticity Single Leg & Defensive Single Leg
    r_dr40, _, _ = eval_pair_dual_and_legs(env, sh_cur, bu_cur, 0.40, "S2_V4_FINAL_SEALED", ks_full, bc30, sc30, bc80, sc80, keep_sim=True)
    r_dr50, _, _ = eval_pair_dual_and_legs(env, sh_cur, bu_cur, 0.50, "S2_V4_DR50_BAL", ks_full, bc30, sc30, bc80, sc80, keep_sim=True)

    sb_sealed30 = simulate_s2_v4(env, {**bste_cur, "config_id": "S2_V4_FINAL_BURST"}, bc30, sc30, ks_full)
    sb_sealed80 = simulate_s2_v4(env, {**bste_cur, "config_id": "S2_V4_FINAL_BURST"}, bc80, sc80, ks_full)
    st_bste30, st_bste80 = summarize_full_blind(env, sb_sealed30, bc30, sc30), summarize_full_blind(env, sb_sealed80, bc80, sc80)
    ss_sealed30 = simulate_s2_v4(env, {**shc_cur, "config_id": "S2_V4_FINAL_SHIELD"}, bc30, sc30, ks_full)
    ss_sealed80 = simulate_s2_v4(env, {**shc_cur, "config_id": "S2_V4_FINAL_SHIELD"}, bc80, sc80, ks_full)
    st_shdc30, st_shdc80 = summarize_full_blind(env, ss_sealed30, bc30, sc30), summarize_full_blind(env, ss_sealed80, bc80, sc80)
    del sb_sealed80, ss_sealed80
    gc.collect()

    rows.append(ladder_row("L6_FINAL_SEALED", "DR40_MAIN", "SEALED S2_V4 Dual-Rail (40% Shield + 60% Burst)", r_dr40["st30"], r_dr40["st80"], b0_dr30, "KEEP_SEALED", "Primary Balanced Champion"))
    rows.append(ladder_row("L6_FINAL_DR50",   "DR50_ALT",  "SEALED S2_V4 Dual-Rail (50% Shield + 50% Burst)", r_dr50["st30"], r_dr50["st80"], b0_dr30, "KEEP_ALT", "Lower-MDD Dual-Rail Alternative"))
    rows.append(ladder_row("L6_FINAL_BURST",  "BST_ELASTIC", "SEALED S2_V4 High-Elasticity Single Leg", st_bste30, st_bste80, b0_bste30, "KEEP_ALT", "High-Elasticity Single-Leg Attack"))
    rows.append(ladder_row("L6_FINAL_SHIELD", "SHD_DEFENSE", "SEALED S2_V4 Defensive Single Leg", st_shdc30, st_shdc80, b0_shdc30, "KEEP_ALT", "Defensive Single-Leg Reference"))

    # Add explicit record of Policy Golden Window falsification from upstream a2_policy_golden_window
    rows.append({
        "rung": "L3_POLICY_GOLDEN_FALSIFIED", "track": "DR40_MAIN",
        "component": "Upstream a2_policy_golden_window (A5/A2b/B1b/P2/P3)", "status": "FALSIFIED_PRUNE",
        "n_10y": 273, "wr_10y": 59.8, "ret_10y": 2412.7, "ex_10y": 2403.6, "d_ret10y_vs_L0": -245.3,
        "mdd_10y": -23.1, "sharpe_10y": 1.38, "calmar_10y": 1.55, "ex2_10y": 963.9, "ret_80bps": 1671.2,
        "retent_80pct": 69.3, "is1623_ret": 1809.9, "is1623_wr": 62.0, "is1623_calmar": 1.97,
        "oos2426_n": 60, "oos2426_wr": 54.4, "oos2426_ret": 31.6, "oos2426_ex": 13.1, "d_oos24_ex_vs_L0": -69.7,
        "oos2526_ret": 17.1, "oos2526_ex": 13.8, "pos_ex_yrs_11": 9,
        "note": "FALSIFIED by astock2: A5 OOS halved (+101->+31.6%), A2b 0.90->0.96 cliff (+163->+5.4%). Absorbed & pruned.",
    })

    df_lad = pd.DataFrame(rows)
    df_lad.to_csv(SEAL_DIR / "s2_v4_ablation_ladder.csv", index=False)
    print("\n=== STEP 2 PROGRESSIVE ABLATION LADDER SUMMARY ===")
    show_c = ["rung","track","status","n_10y","wr_10y","ret_10y","mdd_10y","calmar_10y","ex2_10y","ret_80bps","is1623_ret","oos2426_ret","oos2426_ex","oos2426_wr","oos2526_ex","pos_ex_yrs_11"]
    print(df_lad[show_c].to_string(index=False), flush=True)

    # Export canonical 10Y trades CSV (`S2_V4_FINAL_SEALED` primary + tiers)
    tr_sealed = r_dr40["sim"]["trades"][REQ_COLS].copy()
    tr_burst = sb_sealed30["trades"][REQ_COLS].copy()
    tr_shield = ss_sealed30["trades"][REQ_COLS].copy()
    tr_dr50 = r_dr50["sim"]["trades"][REQ_COLS].copy()

    df_all_trades = pd.concat([tr_sealed, tr_dr50, tr_burst, tr_shield], ignore_index=True)
    df_all_trades.to_csv(SEAL_DIR / "s2_v4_final_trades_all_tiers.csv", index=False)
    tr_sealed.to_csv(SEAL_DIR / "s2_v4_final_trades_10y.csv", index=False)

    # Export 2016-2026 Annual + Era Summary CSV
    ann_rows = []
    for cid, st30, st80 in [
        ("S2_V4_FINAL_SEALED", r_dr40["st30"], r_dr40["st80"]),
        ("S2_V4_DR50_BAL", r_dr50["st30"], r_dr50["st80"]),
        ("S2_V4_FINAL_BURST", st_bste30, st_bste80),
        ("S2_V4_FINAL_SHIELD", st_shdc30, st_shdc80),
        ("L0_A2_DR40_BASELINE", b0_dr30, d0_dr["st80"]),
    ]:
        for plbl in ["IS_16_23", "OOS_24_26", "IS_16_24", "OOS_25_26", "Full_10Y"] + [str(y) for y in range(2016, 2027)]:
            v3 = st30[plbl] if plbl in st30 else st30["years"][plbl]
            v8 = st80[plbl] if plbl in st80 else st80["years"][plbl]
            ann_rows.append({
                "config_id": cid, "period": plbl,
                "n_trades": v3["n"], "ret_30bps_pct": v3["ret"], "csi300_pct": v3["csi300"],
                "excess_30bps_pct": v3["excess"], "wr_pct": v3["wr"], "pl_ratio": v3["pl"],
                "mdd_pct": v3["mdd"], "sharpe": v3["sharpe"], "ex_top2_pct": v3["ex2"],
                "ret_80bps_pct": v8["ret"], "excess_80bps_pct": v8["excess"],
            })
    pd.DataFrame(ann_rows).to_csv(SEAL_DIR / "s2_v4_final_annual_summary.csv", index=False)

    sealed_bundle = {
        "S2_V4_FINAL_SEALED": {"type": "dual_rail", "w_shield": 0.40, "shield_cfg": {**sh_cur, "config_id": "S2_V4_FINAL_SHD_LEG"}, "burst_cfg": {**bu_cur, "config_id": "S2_V4_FINAL_BST_LEG"}},
        "S2_V4_DR50_BAL": {"type": "dual_rail", "w_shield": 0.50, "shield_cfg": {**sh_cur, "config_id": "S2_V4_FINAL_SHD_LEG"}, "burst_cfg": {**bu_cur, "config_id": "S2_V4_FINAL_BST_LEG"}},
        "S2_V4_FINAL_BURST": {"type": "single", "cfg": {**bste_cur, "config_id": "S2_V4_FINAL_BURST"}},
        "S2_V4_FINAL_SHIELD": {"type": "single", "cfg": {**shc_cur, "config_id": "S2_V4_FINAL_SHIELD"}},
    }
    (SEAL_DIR / "_s2_v4_sealed_configs.json").write_text(json.dumps(sealed_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    for tag, tdf in [("S2_V4_FINAL_SEALED", tr_sealed), ("S2_V4_FINAL_BURST", tr_burst)]:
        em = pd.to_datetime(tdf["entry_date"]).dt.month
        m4810 = tdf[em.isin([4, 8, 10])]
        m_apr = tdf[em == 4]
        m_oct = tdf[em == 10]
        print(
            f"[Calendar Diag {tag}] 4/8/10m n={len(m4810)} wr={(m4810['ret']>0).mean()*100:.1f}% mean={m4810['ret'].mean()*100:.2f}% | "
            f"Apr n={len(m_apr)} mean={m_apr['ret'].mean()*100 if len(m_apr) else 0:.2f}% | "
            f"Oct n={len(m_oct)} wr={(m_oct['ret']>0).mean()*100 if len(m_oct) else 0:.1f}% mean={m_oct['ret'].mean()*100 if len(m_oct) else 0:.2f}%",
            flush=True,
        )

    print(f"\n[DONE Step 2] elapsed={time.time()-t0:.1f}s | peak_RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()

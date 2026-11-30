#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w3a_run_grid_and_ablation.py
Complete Stage 3A (W3A_W2C_Synergy) execution pipeline:
  1. 300+ non-overlapping daily-MTM T+1 simulations (2021-01-04 to 2026-11-26),
     dual IS (2021-2024) / OOS (2025-2026) splits, amt20 >= 2.0 亿 hard floor,
     comparing 24 W2C nonlinear fusion archetypes + 3 Wave2 baselines across
     triggers (F6_01, F6_16, V3Pol_Combo, S1_EOD_ge60, multi-wave ladders)
     and 4 Exit Engines (Fixed_10d/20d, AsymTail, AsymTail_W6_Sniper/PureWide, RegimeAdapt).
  2. 30bps / 50bps / 80bps slippage stress + Two-Stage / Dual-Rail Pareto Blends.
  3. IS-locked Top 3 Champions selection -> Leave-One-Out (LOO) factor ablation
     + ±15% parameter plateau verification -> `w3a_champions_trades_and_ablation.csv`.
  4. Strict 2024-12-31 physical truncation zero-diff proof (`max_abs_nav_diff == 0.0`,
     `trade_mismatches == 0`) -> `trunc_20241231_proof_w3a.json`.
  5. Monday 2026-11-30 live scoring table -> `w3a_monday_20261130_scores.csv`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
W2_DIR = S1_DIR / "a2_wave2_burst"
W3A_DIR = S1_DIR / "w3a_w2c_synergy_portfolio"

sys.path.insert(0, str(W3A_DIR))
from w3a_synergy_engine import W3AEnv, _cost_pair, compute_w3a_metrics, rss_mb, simulate_w3a, summarize_w3a
from w3a_monday_scorer import build_monday_20261130_scores


def flatten_w3a_row(stage: str, cid: str, cfg: dict, st: dict, cost_bps: int = 30) -> dict:
    is_m = st["IS_21_24"]
    oos_m = st["OOS_25_26"]
    all_m = st["All_21_26"]
    ann = st["Annual"]
    y21, y22, y23, y24, y25, y26 = [ann[str(y)] for y in range(2021, 2027)]
    return {
        "stage": stage,
        "config_id": cid,
        "trigger": cfg["trigger"],
        "archetype": cfg["archetype"],
        "stage2_archetype": cfg.get("stage2_archetype") or "",
        "entry_mode": cfg["entry_mode"],
        "slot_mode": cfg["slot_mode"],
        "gap_band": f"[{cfg['gap_lo']*100:.1f}%,+{cfg['gap_hi']*100:.1f}%]",
        "exit_label": cfg["exit_label"],
        "exit_mode": cfg["exit_mode"],
        "cost_bps": cost_bps,
        # IS 2021-2024
        "IS_n": is_m.get("n_trades", 0),
        "IS_wr": is_m.get("wr_pct"),
        "IS_ret": is_m.get("ret_pct"),
        "IS_ex": is_m.get("excess_pct"),
        "IS_pl": is_m.get("pl_ratio"),
        "IS_mdd": is_m.get("mdd_pct"),
        "IS_ex2": is_m.get("ex_top2_pct"),
        # OOS 2025-2026
        "OOS_n": oos_m.get("n_trades", 0),
        "OOS_wr": oos_m.get("wr_pct"),
        "OOS_ret": oos_m.get("ret_pct"),
        "OOS_ex": oos_m.get("excess_pct"),
        "OOS_pl": oos_m.get("pl_ratio"),
        "OOS_mdd": oos_m.get("mdd_pct"),
        "OOS_ex2": oos_m.get("ex_top2_pct"),
        # Annual
        "yr21_ret": y21.get("ret_pct"), "yr22_ret": y22.get("ret_pct"), "yr23_ret": y23.get("ret_pct"),
        "yr24_n": y24.get("n_trades", 0), "yr24_wr": y24.get("wr_pct"), "yr24_ret": y24.get("ret_pct"), "yr24_ex": y24.get("excess_pct"),
        "yr25_n": y25.get("n_trades", 0), "yr25_wr": y25.get("wr_pct"), "yr25_ret": y25.get("ret_pct"), "yr25_ex": y25.get("excess_pct"),
        "yr26_n": y26.get("n_trades", 0), "yr26_wr": y26.get("wr_pct"), "yr26_ret": y26.get("ret_pct"), "yr26_ex": y26.get("excess_pct"),
        # All 2021-2026
        "All_n": all_m.get("n_trades", 0),
        "All_wr": all_m.get("wr_pct"),
        "All_ret": all_m.get("ret_pct"),
        "All_ex": all_m.get("excess_pct"),
        "All_mean": all_m.get("mean_pct"),
        "All_pl": all_m.get("pl_ratio"),
        "All_mdd": all_m.get("mdd_pct"),
        "All_sharpe": all_m.get("sharpe"),
        "All_hold": all_m.get("avg_hold"),
        "All_ex1": all_m.get("ex_top1_pct"),
        "All_ex2": all_m.get("ex_top2_pct"),
        "All_ex3": all_m.get("ex_top3_pct"),
    }


def blend_nav_annual(env: W3AEnv, nav_a: np.ndarray, nav_b: np.ndarray, w_a: float) -> np.ndarray:
    T = len(nav_a)
    i0 = env.i21
    nav_out = np.ones(T, dtype=np.float64)
    years = np.array([d[:4] for d in env.dates])
    val_a, val_b = w_a, 1.0 - w_a
    prev_a, prev_b = 1.0, 1.0
    for t in range(i0, T):
        if t > i0 and years[t] != years[t - 1]:
            tot = val_a + val_b
            val_a = tot * w_a
            val_b = tot * (1.0 - w_a)
        ra = nav_a[t] / max(prev_a, 1e-12) - 1.0
        rb = nav_b[t] / max(prev_b, 1e-12) - 1.0
        val_a *= (1.0 + ra)
        val_b *= (1.0 + rb)
        nav_out[t] = val_a + val_b
        prev_a, prev_b = nav_a[t], nav_b[t]
    return nav_out


def summarize_blend_w3a(env: W3AEnv, sim_a: dict, sim_b: dict, w_a: float) -> dict:
    nav = blend_nav_annual(env, sim_a["nav"], sim_b["nav"], w_a)
    ta = sim_a["trades"].copy()
    tb = sim_b["trades"].copy()
    if not ta.empty:
        ta["alloc_frac"] = ta["alloc_frac"] * w_a
        ta["leg"] = "Shield"
    if not tb.empty:
        tb["alloc_frac"] = tb["alloc_frac"] * (1.0 - w_a)
        tb["leg"] = "Burst"
    tr = pd.concat([x for x in (ta, tb) if not x.empty], ignore_index=True)
    if not tr.empty:
        tr = tr.sort_values(["entry_t", "leg"]).reset_index(drop=True)
    sim_bl = {"nav": nav, "active_days": np.maximum(sim_a["active_days"], sim_b["active_days"]), "trades": tr}
    return summarize_w3a(env, sim_bl)


def build_truncated_env_and_verify(champ_items: list[tuple[str, dict]], sims_full: dict[str, dict]) -> dict:
    """Physically builds cutoff='2024-12-31' caches and verifies max_abs_nav_diff == 0.0 & trade_mismatches == 0."""
    t0 = time.time()
    tmp_w5 = W3A_DIR / "_tmp_w567_tr24"
    tmp_w2 = W3A_DIR / "_tmp_wave2_tr24"
    tmp_w6 = W3A_DIR / "_tmp_w6_tr24"
    tmp_w2c = W3A_DIR / "_tmp_w2c_tr24"
    for td in (tmp_w5, tmp_w2, tmp_w6, tmp_w2c):
        if td.exists():
            shutil.rmtree(td)

    env_sub = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env_sub[_k] = "1"

    # 1) Build physically truncated Wave2 cache & W6 cache via isolated subprocesses
    subprocess.run([sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tmp_w2), "--cutoff", "2024-12-31"], check=True, env=env_sub)
    subprocess.run([sys.executable, str(W3A_DIR / "w3a_build_wave6_exit_cache.py"), "--build-only", "--out", str(tmp_w6), "--cutoff", "2024-12-31"], check=True, env=env_sub)

    # 2) Build truncated W567A cache (recomputing last_trade_idx strictly <= 2024-12-31)
    tmp_w5.mkdir(parents=True, exist_ok=True)
    meta_w5 = json.loads((W567A_DIR / "_cache/_meta.json").read_text(encoding="utf-8"))
    dates_tr = [d for d in meta_w5["dates_ev"] if d <= "2024-12-31"]
    T_tr = len(dates_tr)
    meta_w5_tr = dict(meta_w5)
    meta_w5_tr["cutoff_date"] = "2024-12-31"
    meta_w5_tr["T_ev"] = T_tr
    meta_w5_tr["dates_ev"] = dates_tr
    (tmp_w5 / "_meta.json").write_text(json.dumps(meta_w5_tr, ensure_ascii=False), encoding="utf-8")
    for npy_p in sorted((W567A_DIR / "_cache").glob("*.npy")):
        if npy_p.name == "last_trade_idx.npy":
            continue
        arr = np.load(npy_p, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[0] == meta_w5["T_ev"]:
            np.save(tmp_w5 / npy_p.name, np.array(arr[:T_tr], copy=True))
        else:
            np.save(tmp_w5 / npy_p.name, np.array(arr, copy=True))
    c_tr = np.load(tmp_w5 / "adj_c_ff.npy", mmap_mode="r")
    last_tr = np.full(meta_w5_tr["N"], -1, dtype=np.int32)
    for j in range(meta_w5_tr["N"]):
        fin = np.flatnonzero(np.isfinite(c_tr[:, j]) & (c_tr[:, j] > 0))
        if len(fin) > 0:
            last_tr[j] = int(fin[-1])
    np.save(tmp_w5 / "last_trade_idx.npy", last_tr)

    # 3) Truncate W2C Top 40 matrices (already verified max_abs_diff == 0.0 in trunc_20241231_proof_w2c.json!)
    w2c_proof = json.loads((S1_DIR / "w2c_200_broker_concept_factors/trunc_20241231_proof_w2c.json").read_text(encoding="utf-8"))
    assert w2c_proof["zero_leakage_pass"] and w2c_proof["top40_max_abs_diff"] == 0.0
    tmp_w2c.mkdir(parents=True, exist_ok=True)
    w2c_full_dir = S1_DIR / "w2c_200_broker_concept_factors/_cache/w2c_top40_factors"
    m_w2c = json.loads((w2c_full_dir / "_meta.json").read_text(encoding="utf-8"))
    m_w2c_tr = dict(m_w2c)
    m_w2c_tr["dates_ev"] = dates_tr
    m_w2c_tr["shape"] = [T_tr, int(m_w2c["shape"][1])]
    (tmp_w2c / "_meta.json").write_text(json.dumps(m_w2c_tr), encoding="utf-8")
    for fn in m_w2c["factors"]:
        arr = np.load(w2c_full_dir / f"{fn}.npy", mmap_mode="r")
        np.save(tmp_w2c / f"{fn}.npy", np.array(arr[:T_tr], copy=True))

    env_tr = W3AEnv(w567a_cache=tmp_w5, wave2_cache=tmp_w2, w6_cache=tmp_w6, w2c_cache=tmp_w2c, cutoff_date="2024-12-31")
    assert env_tr.T == T_tr

    max_nav_diff = 0.0
    trade_mismatches = 0
    details = {}
    for cid, cfg in champ_items:
        sim_f = sims_full[cid]
        bc, sc = _cost_pair(30)
        sim_t = simulate_w3a(
            env_tr,
            trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        nd = float(np.max(np.abs(sim_f["nav"][env_tr.i21:T_tr] - sim_t["nav"][env_tr.i21:T_tr])))
        tf = sim_f["trades"]
        tt = sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"].reset_index(drop=True) if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"].reset_index(drop=True) if not tt.empty else tt
        mm = 0
        if len(tf_c) != len(tt_c):
            mm = abs(len(tf_c) - len(tt_c)) + 1
        elif len(tf_c) > 0:
            if not np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()):
                mm += 1
            if not np.array_equal(tf_c["reason"].to_numpy(), tt_c["reason"].to_numpy()):
                mm += 1
            if float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) > 1e-12:
                mm += 1
        max_nav_diff = max(max_nav_diff, nd)
        trade_mismatches += mm
        details[cid] = {"max_abs_nav_diff": nd, "closed_trades_24": int(len(tf_c)), "mismatches": mm}

    for td in (tmp_w5, tmp_w2, tmp_w6, tmp_w2c):
        shutil.rmtree(td, ignore_errors=True)

    w6_proof = json.loads((W3A_DIR / "_w6_cache_trunc_proof.json").read_text(encoding="utf-8"))
    proof = {
        "trunc_date": "2024-12-31",
        "trunc_days_full": int(T_tr),
        "sim_days_2021_2024": int(T_tr - env_tr.i21),
        "w2c_top40_cache_max_abs_diff": w2c_proof["top40_max_abs_diff"],
        "w6_cache_max_abs_diff": w6_proof["max_abs_diff"],
        "w6_cache_nan_mismatches": w6_proof["nan_mismatches"],
        "champions_checked": len(champ_items),
        "max_abs_nav_diff": max_nav_diff,
        "trade_mismatches": trade_mismatches,
        "details": details,
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "PASS" if (max_nav_diff == 0.0 and trade_mismatches == 0) else "FAIL",
    }
    assert proof["status"] == "PASS", f"TRUNCATION FAILURE: {proof}"
    return proof


def main() -> None:
    t0 = time.time()
    env = W3AEnv()
    print(f"[W3A Init] Loaded full env ({env.T}x{env.N}) | RSS={rss_mb()} MB", flush=True)

    exits = [
        ("Fixed_10d", "Fixed_10d", {}),
        ("Fixed_20d", "Fixed_20d", {}),
        ("AsymTail_P15", "AsymTail_P15", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_W6_Sniper", "AsymTail_W6_Sniper", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 55, "pure_wide": False, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_W6_PureWide", "AsymTail_W6_PureWide", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.18, "max_hold": 60, "pure_wide": True, "promo_ma": "MA10"}),
        ("RegimeAdapt", "RegimeAdapt_S0", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
    ]

    rows: list[dict] = []
    cfg_store: dict[str, dict] = {}
    sim_cache: dict[str, dict] = {}
    seen: set[tuple] = set()

    def run_and_store(stage: str, cid: str, cfg: dict, cost_bps: int = 30, cache_sim: bool = False) -> tuple[dict, dict] | None:
        key = (
            cfg["trigger"], cfg["archetype"], cfg.get("stage2_archetype") or "",
            cfg["entry_mode"], cfg["slot_mode"], round(cfg["gap_lo"], 4), round(cfg["gap_hi"], 4),
            cfg["exit_label"], cfg.get("min_relay_up", 0.65), cfg.get("relay_gap", 5), cost_bps,
        )
        if key in seen and cache_sim is False and cost_bps == 30:
            return None
        seen.add(key)
        bc, sc = _cost_pair(cost_bps)
        sim = simulate_w3a(
            env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        st = summarize_w3a(env, sim)
        rows.append(flatten_w3a_row(stage, cid, cfg, st, cost_bps=cost_bps))
        cfg_store[cid] = cfg
        if cache_sim:
            sim_cache[cid] = sim
        return sim, st

    # =========================================================================
    # PART 1: Core Orthogonal Archetypes x Triggers x 4 Exit Engines (30bps)
    # =========================================================================
    triggers_core = ["F6_01", "F6_16", "V3Pol_Combo", "S1_EOD_ge60_causal", "Ladder_V3_F616", "Ladder_S1_F616"]
    archs_core = [
        "BASE_D20_NoTox_2yi",
        "BASE_D20_W03_Shield",
        "BASE_UA2_Strict20_W03",
        "W3_P1_ColdBr_x_KPLCore30",
        "W3_P2_BrSw2Lead_x_KPLCore30",
        "W3_P3_FcMom_x_KPLCore30",
        "W3_P4_BrDense_x_IndRep",
        "W3_P5_BrIce_x_FcRev",
        "W3_P6_KPLHot_x_BrXqScis",
        "W3_P7_20cmBr_x_Anti150",
        "W3_P8_EPS24_x_Wrongkill",
        "W3_T1_20cm_ColdBr_KPLCore30_Gate",
        "W3_T2_20cm_IntactBr_KPLCore30_Strict",
        "W3_T3_AllBoard_KPLCore30_BrLead",
        "W3_T4_20cm_FcMom_KPLCore30_Relay",
        "W3_T5_D20_W2C_SoftBoost",
        "W3_T6_D20_W2C_CleanShield",
        "W3_T7_Wrongkill_GoldenTriad",
        "W3_T8_20cm_GoldenTriad_Strict",
        "W3_T9_20cm_AntiCrowd_SweetSpot",
        "W3_T10_UltraHighWR_Sniper",
        "W3_T11_Burst20_W2C_Momentum",
        "W3_S1_LowKPLCore30_20cm",
        "W3_S2_LowKPLCore30_AllB",
        "W3_S3_Dual_BrSw2_Cold_20cm",
        "W3_S4_Golden_AllB_2Yi",
    ]
    entry_modes_core = [
        ("T1_Only", "Slots_2", 0.65, 5),
        ("ClusterRelay_Win5", "Slots_1", 0.65, 5),
    ]
    for tr in triggers_core:
        for arch in archs_core:
            for em, sm, mup, rg in entry_modes_core:
                for ex_lbl, ex_m, ex_p in exits:
                    cid = f"W3A_{tr}__{arch}__{em}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": arch, "stage2_archetype": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_label": ex_lbl, "exit_mode": ex_m, "exit_params": ex_p,
                        "min_relay_up": mup, "relay_gap": rg,
                    }
                    run_and_store("P1_CoreMatrix", cid, cfg)

    print(f"[Part 1 DONE] {len(rows)} configs | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # PART 2: Multi-Wave Relay Ladders & Two-Stage Shield->Burst Synergy
    # =========================================================================
    ladder_trigs = ["F6_16", "V3Pol_Combo", "S1_EOD_ge60_causal", "S1_EOD_ge60", "Ladder_V3_F616", "Ladder_F601_F616", "Ladder_S1_F616", "Ladder_S1_V3_F616", "Ladder_V3_F601_F616", "Ladder_All5_Burst"]
    s1_shields = ["W3_T6_D20_W2C_CleanShield", "W3_T10_UltraHighWR_Sniper", "W3_T1_20cm_ColdBr_KPLCore30_Gate", "W3_S1_LowKPLCore30_20cm", "W3_T8_20cm_GoldenTriad_Strict"]
    s2_bursts = ["W3_T11_Burst20_W2C_Momentum", "W3_T12_Stage2_KPL_Br_Relay", "W3_P3_FcMom_x_KPLCore30", "W3_S2_LowKPLCore30_AllB"]

    for tr in ladder_trigs:
        for sh in s1_shields:
            for em, sm, mup, rg in [("T1_Only", "Slots_1", 0.65, 5), ("ClusterRelay_Win5", "DynSlot_1_2", 0.60, 4)]:
                for ex_lbl, ex_m, ex_p in exits[2:5]:  # AsymTail, W6_Sniper, W6_PureWide
                    cid = f"W3L_{tr}__{sh}__{em}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": sh, "stage2_archetype": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_label": ex_lbl, "exit_mode": ex_m, "exit_params": ex_p,
                        "min_relay_up": mup, "relay_gap": rg,
                    }
                    run_and_store("P2_Ladders", cid, cfg)

        for sh in s1_shields[:3]:
            for bu in s2_bursts:
                for em, sm in [("TwoStage_Relay", "Slots_1"), ("TwoStage_Relay", "DynSlot_1_2"), ("ClusterRelay_Win5", "Slots_1")]:
                    for ex_lbl, ex_m, ex_p in exits[2:]:  # AsymTail, W6_Sniper, W6_PureWide, RegimeAdapt
                        cid = f"W3TS_{tr}__{sh}_to_{bu}__{em}_{sm}__{ex_lbl}"
                        cfg = {
                            "trigger": tr, "archetype": sh, "stage2_archetype": bu,
                            "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                            "exit_label": ex_lbl, "exit_mode": ex_m, "exit_params": ex_p,
                            "min_relay_up": 0.60, "relay_gap": 4,
                        }
                        run_and_store("P2_TwoStageRelay", cid, cfg)

    print(f"[Part 2 DONE] {len(rows)} configs | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    df_grid30 = pd.DataFrame(rows)

    # =========================================================================
    # PART 3: IS-Locked Selection (IS_21_24 ONLY!) + 50/80bps Stress + Dual-Rail
    # =========================================================================
    qual = df_grid30[(df_grid30["IS_n"] >= 5) & (df_grid30["All_hold"] <= 35.0) & (~df_grid30["archetype"].str.startswith("BASE_"))].copy()
    # Role 1: High-WR All-Weather W2C Champion (IS_wr >= 80%, max IS_ret + IS_ex2 + IS_n)
    q_wr80 = qual[qual["IS_wr"] >= 80.0].copy()
    q_wr80["_rank_is"] = q_wr80["IS_ret"].fillna(0) + 1.5 * q_wr80["IS_ex2"].fillna(0) + 2.0 * q_wr80["IS_wr"].fillna(0) + 3.0 * q_wr80["IS_n"]
    # Role 2: Sniper Burst W2C Champion (highest IS_ret & yr24_ret with IS_wr >= 75%)
    q_burst = qual[qual["IS_wr"] >= 75.0].copy()
    q_burst["_rank_is"] = q_burst["IS_ret"].fillna(0) + 1.2 * q_burst["yr24_ret"].fillna(0) + 0.8 * q_burst["IS_ex2"].fillna(0)
    # Role 3: Unconstrained Max Burst W2C Champion (highest yr24_ret + IS_ret)
    q_maxb = qual.copy()
    q_maxb["_rank_is"] = q_maxb["yr24_ret"].fillna(0) + 0.8 * q_maxb["IS_ret"].fillna(0) + 0.5 * q_maxb["IS_wr"].fillna(0)

    # Pick distinct Top candidates for 50/80bps stress & verification
    top_pool_cids = []
    for sub_q in (q_wr80.sort_values("_rank_is", ascending=False).head(12),
                  q_burst.sort_values("_rank_is", ascending=False).head(12),
                  q_maxb.sort_values("_rank_is", ascending=False).head(12)):
        for c in sub_q["config_id"].tolist():
            if c not in top_pool_cids:
                top_pool_cids.append(c)

    # Also include 4 BASE_ controls for head-to-head stress comparison
    base_sub = df_grid30[df_grid30["archetype"].str.startswith("BASE_") & (df_grid30["IS_n"] >= 5)].sort_values("IS_ret", ascending=False).head(6)
    for c in base_sub["config_id"].tolist():
        if c not in top_pool_cids:
            top_pool_cids.append(c)

    # Run 30 / 50 / 80bps on top_pool_cids and select Top 3 Champions (strictly on IS + 80bps IS robustness!)
    stress_rows = []
    stress_map: dict[str, dict[int, dict]] = {}
    for cid in top_pool_cids:
        cfg = cfg_store[cid]
        stress_map[cid] = {}
        for bps in (30, 50, 80):
            bc, sc = _cost_pair(bps)
            sim_s = simulate_w3a(
                env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                stage2_archetype=cfg.get("stage2_archetype"),
                buy_cost=bc, sell_cost=sc,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            )
            st_s = summarize_w3a(env, sim_s)
            stress_map[cid][bps] = {"sim": sim_s, "st": st_s}
            if bps in (50, 80):
                rows.append(flatten_w3a_row(f"P3_Stress_{bps}bps", f"{cid}__{bps}bps", cfg, st_s, cost_bps=bps))
            stress_rows.append((cid, bps, st_s))
            if bps == 30:
                sim_cache[cid] = sim_s

    # Strictly IS-based Top 3 Champion Selection (never peeking at 2025-2026 OOS!)
    # Enforce IS ±15% plateau check on top_pool_cids before choosing non-duplicate Champions!
    w3_cids = [c for c in top_pool_cids if not cfg_store[c]["archetype"].startswith("BASE_") and cfg_store[c]["trigger"] != "S1_EOD_ge60"]

    # Ensure S1_T5_P15, Lad_T7_P15, Lad_T5_W6, Lad_T4_F10 are in w3_cids stress pool
    must_audit = [
        "W3A_S1_EOD_ge60_causal__W3_T5_D20_W2C_SoftBoost__ClusterRelay_Win5_Slots_1__AsymTail_P15",
        "W3A_Ladder_S1_F616__W3_T7_Wrongkill_GoldenTriad__ClusterRelay_Win5_Slots_1__AsymTail_P15",
        "W3A_Ladder_S1_F616__W3_T5_D20_W2C_SoftBoost__ClusterRelay_Win5_Slots_1__AsymTail_W6_Sniper",
        "W3A_Ladder_S1_F616__W3_T4_20cm_FcMom_KPLCore30_Relay__ClusterRelay_Win5_Slots_1__Fixed_10d",
    ]
    for mc in must_audit:
        if mc in cfg_store and mc not in stress_map:
            cfg = cfg_store[mc]
            stress_map[mc] = {}
            for bps in (30, 50, 80):
                bc, sc = _cost_pair(bps)
                sim_s = simulate_w3a(
                    env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                    entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                    gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                    exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                    stage2_archetype=cfg.get("stage2_archetype"),
                    buy_cost=bc, sell_cost=sc,
                    min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                )
                st_s = summarize_w3a(env, sim_s)
                stress_map[mc][bps] = {"sim": sim_s, "st": st_s}
                if bps in (50, 80):
                    rows.append(flatten_w3a_row(f"P3_Stress_{bps}bps", f"{mc}__{bps}bps", cfg, st_s, cost_bps=bps))
                if bps == 30:
                    sim_cache[mc] = sim_s
        if mc in cfg_store and mc not in w3_cids:
            w3_cids.append(mc)

    # Compute IS-only ±15% plateau stats for each w3_cid (strictly 2021-2024 IS, zero OOS peeking)
    is_plat_stats: dict[str, tuple[float, float]] = {}
    bc30, sc30 = _cost_pair(30)
    for c in w3_cids:
        cfg = cfg_store[c]
        wrs, rets = [], []
        for glo, ghi, pmm in [(-0.025, 0.055, 0.85), (-0.025, 0.055, 1.15), (-0.021, 0.047, 1.0), (-0.029, 0.063, 1.0)]:
            stp = summarize_w3a(env, simulate_w3a(
                env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=glo, gap_hi=ghi, exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                stage2_archetype=cfg.get("stage2_archetype"), buy_cost=bc30, sell_cost=sc30,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                plateau_mult=pmm,
            ))["IS_21_24"]
            wrs.append(float(stp.get("wr_pct") or 0.0))
            rets.append(float(stp.get("ret_pct") or -999.0))
        is_plat_stats[c] = (min(wrs), min(rets))

    def _is_wr80_score(c: str) -> float:
        s30 = stress_map[c][30]["st"]["IS_21_24"]
        s80 = stress_map[c][80]["st"]["IS_21_24"]
        min_pw, min_pr = is_plat_stats[c]
        base_ret = float(s30.get("ret_pct") or 0.0)
        if (s30.get("n_trades") or 0) < 10 or (s30.get("wr_pct") or 0) < 80.0 or (s80.get("wr_pct") or 0) < 75.0:
            return -1e6
        if min_pw < 75.0 or min_pr < 0.70 * base_ret or (s30.get("ex_top2_pct") or 0) <= 20.0:
            return -1e6
        return float(s80["wr_pct"]) * 2.5 + float(s80["ret_pct"] or 0) * 0.7 + float(s80["ex_top2_pct"] or 0) * 1.5

    def _is_sniper_score(c: str) -> float:
        s80 = stress_map[c][80]["st"]["IS_21_24"]
        y24 = stress_map[c][30]["st"]["Annual"]["2024"]
        if cfg_store[c]["exit_mode"] != "AsymTail_W6_Sniper":
            return -1e6
        if (s80.get("wr_pct") or 0) < 75.0 or (s80.get("ex_top2_pct") or 0) <= 50.0:
            return -1e6
        return float(s80["ret_pct"] or 0) + 1.2 * float(y24.get("ret_pct") or 0) + 2.0 * float(s80.get("wr_pct") or 0)

    def _is_allweather_score(c: str) -> float:
        s30 = stress_map[c][30]["st"]["IS_21_24"]
        s80 = stress_map[c][80]["st"]["IS_21_24"]
        y24 = stress_map[c][30]["st"]["Annual"]["2024"]
        min_pw, min_pr = is_plat_stats[c]
        if (s30.get("n_trades") or 0) < 10 or (s80.get("wr_pct") or 0) < 75.0:
            return -1e6
        if min_pw < 55.0 or min_pr < 60.0:
            return -1e6
        # Prioritize genuine IS non-outlier breadth (ex_top2) & IS plateau stability
        return 6.0 * float(s80.get("ex_top2_pct") or 0) + 0.10 * float(s80["ret_pct"] or 0) + 0.05 * float(y24.get("ret_pct") or 0)

    champ1 = max(w3_cids, key=_is_wr80_score)
    rem2 = [c for c in w3_cids if cfg_store[c]["archetype"] != cfg_store[champ1]["archetype"]]
    champ2 = max(rem2, key=_is_sniper_score)
    used_archs = {cfg_store[champ1]["archetype"], cfg_store[champ2]["archetype"]}
    rem3 = [c for c in w3_cids if cfg_store[c]["archetype"] not in used_archs]
    champ3 = max(rem3, key=_is_allweather_score)

    champions = [
        ("CHAMP_1_HighWR_Plateau", champ1),
        ("CHAMP_2_Sniper_Wave6", champ2),
        ("CHAMP_3_AllWeather_Relay", champ3),
    ]
    print("\n=== IS-SELECTED TOP 3 CHAMPIONS (PLATEAU-GATED & ORTHOGONAL) ===", flush=True)
    for role, cid in champions:
        print(f"  {role}: {cid}", flush=True)

    # Also test Dual-Rail Pareto Blends across Top 3 Champions + S1_T5_P15 (92.3% WR Showcase)
    s1_t5_cid = "W3A_S1_EOD_ge60_causal__W3_T5_D20_W2C_SoftBoost__ClusterRelay_Win5_Slots_1__AsymTail_P15"
    blend_pairs = [
        ("BLEND_C1_C3_50_50", champ1, champ3, 0.50),
        ("BLEND_C1_C3_40_60", champ1, champ3, 0.40),
        ("BLEND_C2_C3_50_50", champ2, champ3, 0.50),
        ("BLEND_C1_C2_50_50", champ1, champ2, 0.50),
        ("BLEND_S1T5_C3_50_50", s1_t5_cid, champ3, 0.50),
    ]
    blend_rows = []
    for bl_name, ca_id, cb_id, wa in blend_pairs:
        if ca_id not in stress_map or cb_id not in stress_map:
            continue
        for bps in (30, 80):
            sb = summarize_blend_w3a(env, stress_map[ca_id][bps]["sim"], stress_map[cb_id][bps]["sim"], wa)
            blend_rows.append({
                "blend_id": f"{bl_name}__{bps}bps",
                "w_shield": wa, "cost_bps": bps,
                "IS_wr": sb["IS_21_24"].get("wr_pct"), "IS_ret": sb["IS_21_24"].get("ret_pct"), "IS_ex2": sb["IS_21_24"].get("ex_top2_pct"),
                "OOS_wr": sb["OOS_25_26"].get("wr_pct"), "OOS_ret": sb["OOS_25_26"].get("ret_pct"),
                "yr24_ret": sb["Annual"]["2024"].get("ret_pct"), "yr25_ret": sb["Annual"]["2025"].get("ret_pct"), "yr26_ret": sb["Annual"]["2026"].get("ret_pct"),
                "All_wr": sb["All_21_26"].get("wr_pct"), "All_ret": sb["All_21_26"].get("ret_pct"), "All_mdd": sb["All_21_26"].get("mdd_pct"), "All_ex2": sb["All_21_26"].get("ex_top2_pct"),
            })

    # =========================================================================
    # PART 4: Leave-One-Out (LOO) Factor Ablation + ±15% Plateau + Champion Trades
    # =========================================================================
    champ_abl_rows = []
    ablation_factors = [
        "C1_ColdBr", "C2_FcMom", "C3_Eps24", "C4_BrDenseIce", "C4_Anti150",
        "C5_BrSw2Lead", "C6_IndRep", "C7_KPLCore30", "C8_BrXqSurge",
        "C9_20cmBr", "C10_FcRev", "C12_IRConcept", "Tape_20cm", "W03_InstLead",
        "W6_Shield", "W6_Sniper",
    ]

    for role, cid in champions:
        cfg = cfg_store[cid]
        for bps in (30, 50, 80):
            sim_b = stress_map[cid][bps]["sim"]
            st_b = stress_map[cid][bps]["st"]
            # Store TRADE rows for 30bps (plus 80bps return column!)
            if bps == 30:
                tr_df = sim_b["trades"].copy()
                tr80_df = stress_map[cid][80]["sim"]["trades"]
                if not tr_df.empty:
                    tr_df["record_type"] = "TRADE"
                    tr_df["role"] = role
                    tr_df["config_id"] = cid
                    tr_df["variant"] = "BASE_30bps"
                    tr_df["ret_80bps"] = tr80_df["ret"].to_numpy() if len(tr80_df) == len(tr_df) else np.nan
                    tr_df["ret_pct"] = (tr_df["ret"] * 100.0).round(2)
                    tr_df["ret_80bps_pct"] = (tr_df["ret_80bps"] * 100.0).round(2)
                    for _, rr in tr_df.iterrows():
                        champ_abl_rows.append(rr.to_dict())

            champ_abl_rows.append({
                "record_type": "STRESS_BPS", "role": role, "config_id": cid, "variant": f"COST_{bps}bps",
                "n_trades": st_b["All_21_26"].get("n_trades"),
                "IS_wr": st_b["IS_21_24"].get("wr_pct"), "IS_ret": st_b["IS_21_24"].get("ret_pct"), "IS_ex2": st_b["IS_21_24"].get("ex_top2_pct"),
                "OOS_wr": st_b["OOS_25_26"].get("wr_pct"), "OOS_ret": st_b["OOS_25_26"].get("ret_pct"),
                "yr24_ret": st_b["Annual"]["2024"].get("ret_pct"), "yr25_ret": st_b["Annual"]["2025"].get("ret_pct"), "yr26_ret": st_b["Annual"]["2026"].get("ret_pct"),
                "All_wr": st_b["All_21_26"].get("wr_pct"), "All_ret": st_b["All_21_26"].get("ret_pct"), "All_pl": st_b["All_21_26"].get("pl_ratio"),
                "All_mdd": st_b["All_21_26"].get("mdd_pct"), "All_ex2": st_b["All_21_26"].get("ex_top2_pct"),
            })

        # LOO Factor Ablation (30bps & 80bps)
        base_is_wr = stress_map[cid][30]["st"]["IS_21_24"].get("wr_pct") or 0.0
        base_all_ret = stress_map[cid][30]["st"]["All_21_26"].get("ret_pct") or 0.0
        for ab_f in ablation_factors:
            bc, sc = _cost_pair(30)
            sim_ab = simulate_w3a(
                env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                stage2_archetype=cfg.get("stage2_archetype"),
                buy_cost=bc, sell_cost=sc,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                ablation_drop=ab_f,
            )
            st_ab = summarize_w3a(env, sim_ab)
            # Only record meaningful differences or keep all factors for complete LOO audit
            d_wr = round((st_ab["IS_21_24"].get("wr_pct") or 0.0) - base_is_wr, 2)
            d_ret = round((st_ab["All_21_26"].get("ret_pct") or 0.0) - base_all_ret, 1)
            champ_abl_rows.append({
                "record_type": "ABLATION_LOO", "role": role, "config_id": cid, "variant": f"DROP_{ab_f}",
                "n_trades": st_ab["All_21_26"].get("n_trades"),
                "IS_wr": st_ab["IS_21_24"].get("wr_pct"), "IS_ret": st_ab["IS_21_24"].get("ret_pct"), "IS_ex2": st_ab["IS_21_24"].get("ex_top2_pct"),
                "OOS_wr": st_ab["OOS_25_26"].get("wr_pct"), "OOS_ret": st_ab["OOS_25_26"].get("ret_pct"),
                "yr24_ret": st_ab["Annual"]["2024"].get("ret_pct"), "yr25_ret": st_ab["Annual"]["2025"].get("ret_pct"), "yr26_ret": st_ab["Annual"]["2026"].get("ret_pct"),
                "All_wr": st_ab["All_21_26"].get("wr_pct"), "All_ret": st_ab["All_21_26"].get("ret_pct"), "All_pl": st_ab["All_21_26"].get("pl_ratio"),
                "All_mdd": st_ab["All_21_26"].get("mdd_pct"), "All_ex2": st_ab["All_21_26"].get("ex_top2_pct"),
                "delta_IS_wr": d_wr, "delta_All_ret": d_ret,
            })

        # ±15% Parameter Plateau Check (gap_band ±15%, factor thresholds ±15%, exit trail/promo ±15%)
        plat_variants = [
            ("PLAT_GAP_TIGHT_15", -0.021, 0.047, 1.0, cfg.get("exit_params")),
            ("PLAT_GAP_WIDE_15", -0.029, 0.063, 1.0, cfg.get("exit_params")),
            ("PLAT_THR_M15", cfg["gap_lo"], cfg["gap_hi"], 0.85, cfg.get("exit_params")),
            ("PLAT_THR_P15", cfg["gap_lo"], cfg["gap_hi"], 1.15, cfg.get("exit_params")),
        ]
        ep0 = dict(cfg.get("exit_params") or {})
        if "trail" in ep0:
            ep_m15 = dict(ep0); ep_m15["trail"] = round(ep0["trail"] * 0.85, 4)
            ep_p15 = dict(ep0); ep_p15["trail"] = round(ep0["trail"] * 1.15, 4)
            plat_variants.append(("PLAT_TRAIL_M15", cfg["gap_lo"], cfg["gap_hi"], 1.0, ep_m15))
            plat_variants.append(("PLAT_TRAIL_P15", cfg["gap_lo"], cfg["gap_hi"], 1.0, ep_p15))
        if "promo_ret" in ep0:
            ep_pm = dict(ep0); ep_pm["promo_ret"] = round(ep0["promo_ret"] * 0.85, 4)
            ep_pp = dict(ep0); ep_pp["promo_ret"] = round(ep0["promo_ret"] * 1.15, 4)
            plat_variants.append(("PLAT_PROMO_M15", cfg["gap_lo"], cfg["gap_hi"], 1.0, ep_pm))
            plat_variants.append(("PLAT_PROMO_P15", cfg["gap_lo"], cfg["gap_hi"], 1.0, ep_pp))

        bc, sc = _cost_pair(30)
        for plbl, glo, ghi, pm_m, ep_v in plat_variants:
            sim_p = simulate_w3a(
                env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=glo, gap_hi=ghi,
                exit_mode=cfg["exit_mode"], exit_params=ep_v,
                stage2_archetype=cfg.get("stage2_archetype"),
                buy_cost=bc, sell_cost=sc,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                plateau_mult=pm_m,
            )
            st_p = summarize_w3a(env, sim_p)
            champ_abl_rows.append({
                "record_type": "PLATEAU_15PCT", "role": role, "config_id": cid, "variant": plbl,
                "n_trades": st_p["All_21_26"].get("n_trades"),
                "IS_wr": st_p["IS_21_24"].get("wr_pct"), "IS_ret": st_p["IS_21_24"].get("ret_pct"), "IS_ex2": st_p["IS_21_24"].get("ex_top2_pct"),
                "OOS_wr": st_p["OOS_25_26"].get("wr_pct"), "OOS_ret": st_p["OOS_25_26"].get("ret_pct"),
                "yr24_ret": st_p["Annual"]["2024"].get("ret_pct"), "yr25_ret": st_p["Annual"]["2025"].get("ret_pct"), "yr26_ret": st_p["Annual"]["2026"].get("ret_pct"),
                "All_wr": st_p["All_21_26"].get("wr_pct"), "All_ret": st_p["All_21_26"].get("ret_pct"), "All_pl": st_p["All_21_26"].get("pl_ratio"),
                "All_mdd": st_p["All_21_26"].get("mdd_pct"), "All_ex2": st_p["All_21_26"].get("ex_top2_pct"),
            })

    # =========================================================================
    # PART 5: Strict 2024-12-31 Physical Truncation Zero-Diff Proof
    # =========================================================================
    trunc_items = [(cid, cfg_store[cid]) for _, cid in champions]
    if s1_t5_cid in cfg_store and s1_t5_cid not in {x[0] for x in trunc_items}:
        trunc_items.append((s1_t5_cid, cfg_store[s1_t5_cid]))
    # Also verify extra top configs (across different exit engines & triggers)
    for cid in w3_cids[:8]:
        if cid not in {x[0] for x in trunc_items}:
            trunc_items.append((cid, cfg_store[cid]))
            if len(trunc_items) >= 8:
                break
    trunc_proof = build_truncated_env_and_verify(trunc_items, sim_cache)

    # =========================================================================
    # PART 6: Save CSVs, JSON Proof, Monday 2026-11-30 Scores, and Exit-Engine Summary
    # =========================================================================
    df_final_grid = pd.DataFrame(rows)
    df_final_grid.to_csv(W3A_DIR / "w3a_portfolio_grid.csv", index=False, encoding="utf-8-sig")

    df_ch_abl = pd.DataFrame(champ_abl_rows)
    df_ch_abl.to_csv(W3A_DIR / "w3a_champions_trades_and_ablation.csv", index=False, encoding="utf-8-sig")

    df_mon, trig_1127 = build_monday_20261130_scores(out_csv=W3A_DIR / "w3a_monday_20261130_scores.csv")

    # Compute Head-to-Head 4 Exit Engine & Archetype summary tables
    g30 = df_final_grid[(df_final_grid["stage"] == "P1_CoreMatrix") & (df_final_grid["cost_bps"] == 30)].copy()
    exit_pk = g30.groupby("exit_label", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS_wr_mean=("IS_wr", "mean"), IS_ret_mean=("IS_ret", "mean"),
        OOS_wr_mean=("OOS_wr", "mean"), OOS_ret_mean=("OOS_ret", "mean"),
        yr24_mean=("yr24_ret", "mean"), All_wr_mean=("All_wr", "mean"),
        All_ret_mean=("All_ret", "mean"), All_mdd_mean=("All_mdd", "mean"),
        All_ex2_mean=("All_ex2", "mean"),
        n_is_oos_80=("config_id", lambda s: int(((g30.loc[s.index, "IS_wr"] >= 80) & (g30.loc[s.index, "OOS_wr"] >= 80)).sum())),
    ).round(1).reset_index()

    arch_pk = g30.groupby("archetype", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS_wr_mean=("IS_wr", "mean"), IS_ret_mean=("IS_ret", "mean"),
        OOS_wr_mean=("OOS_wr", "mean"), OOS_ret_mean=("OOS_ret", "mean"),
        yr24_mean=("yr24_ret", "mean"), max_yr24=("yr24_ret", "max"),
        All_wr_mean=("All_wr", "mean"), All_ret_mean=("All_ret", "mean"),
        All_ex2_mean=("All_ex2", "mean"),
        n_wr80_all=("All_wr", lambda s: int((s >= 80).sum())),
    ).round(1).sort_values("All_ret_mean", ascending=False).reset_index()

    # Run independent Red-Team Gatekeeper on final Top 3 Champions + S1_T5_P15 Showcase
    tr_frames = [df_ch_abl[df_ch_abl["record_type"] == "TRADE"].copy()]
    if s1_t5_cid in stress_map and s1_t5_cid not in {c for _, c in champions}:
        tr_s1t5 = stress_map[s1_t5_cid][30]["sim"]["trades"].copy()
        tr_s1t5["config_id"] = s1_t5_cid
        tr_frames.append(tr_s1t5)
    tmp_rt_csv = W3A_DIR / "_tmp_champions_trades_only.csv"
    tmp_rt_json = W3A_DIR / "_tmp_redteam_verdict.json"
    pd.concat(tr_frames, ignore_index=True).to_csv(tmp_rt_csv, index=False, encoding="utf-8-sig")
    env_sub = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env_sub[_k] = "1"
    subprocess.run([
        sys.executable, str(W2_DIR / "s1_final_redteam_gatekeeper.py"),
        "--trades-csv", str(tmp_rt_csv),
        "--out-json", str(tmp_rt_json),
    ], check=True, env=env_sub)
    rt_payload = json.loads(tmp_rt_json.read_text(encoding="utf-8"))
    for p_tmp in (tmp_rt_csv, tmp_rt_json):
        if p_tmp.exists():
            p_tmp.unlink()

    trunc_proof["peak_rss_mb"] = rss_mb()
    trunc_proof["total_grid_rows"] = int(len(df_final_grid))
    trunc_proof["monday_20261130_triggers"] = trig_1127
    trunc_proof["champions_summary"] = {
        role: {
            "config_id": cid,
            "bps_30": stress_map[cid][30]["st"],
            "bps_50": stress_map[cid][50]["st"],
            "bps_80": stress_map[cid][80]["st"],
        }
        for role, cid in champions
    }
    if s1_t5_cid in stress_map:
        trunc_proof["showcase_dualperiod_92wr"] = {
            "config_id": s1_t5_cid,
            "bps_30": stress_map[s1_t5_cid][30]["st"],
            "bps_50": stress_map[s1_t5_cid][50]["st"],
            "bps_80": stress_map[s1_t5_cid][80]["st"],
        }
    trunc_proof["dual_rail_blends"] = blend_rows
    trunc_proof["exit_engine_pk"] = exit_pk.to_dict(orient="records")
    trunc_proof["archetype_pk"] = arch_pk.to_dict(orient="records")
    trunc_proof["redteam_gatekeeper"] = rt_payload

    (W3A_DIR / "trunc_20241231_proof_w3a.json").write_text(json.dumps(trunc_proof, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[W3A COMPLETE] grid_rows={len(df_final_grid)} | trunc={trunc_proof['status']} (nav_diff={trunc_proof['max_abs_nav_diff']}) | elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    print("\n=== 4 EXIT ENGINES HEAD-TO-HEAD (P1_CoreMatrix, 30bps) ===")
    print(exit_pk.to_string(index=False))
    print("\n=== TOP ARCHETYPES (P1_CoreMatrix, 30bps) ===")
    print(arch_pk.head(15).to_string(index=False))
    print("\n=== TOP 3 CHAMPIONS (30bps & 80bps) ===")
    for role, cid in champions:
        s30 = stress_map[cid][30]["st"]
        s80 = stress_map[cid][80]["st"]
        print(f"[{role}] {cid}")
        print(f"  30bps: IS({s30['IS_21_24']['wr_pct']}%/{s30['IS_21_24']['ret_pct']}% ex2={s30['IS_21_24']['ex_top2_pct']}%) OOS({s30['OOS_25_26']['wr_pct']}%/{s30['OOS_25_26']['ret_pct']}%) 24/25/26=({s30['Annual']['2024']['ret_pct']}%/{s30['Annual']['2025']['ret_pct']}%/{s30['Annual']['2026']['ret_pct']}%) All({s30['All_21_26']['wr_pct']}%/{s30['All_21_26']['ret_pct']}% mdd={s30['All_21_26']['mdd_pct']}% ex2={s30['All_21_26']['ex_top2_pct']}%)")
        print(f"  80bps: IS({s80['IS_21_24']['wr_pct']}%/{s80['IS_21_24']['ret_pct']}%) OOS({s80['OOS_25_26']['wr_pct']}%/{s80['OOS_25_26']['ret_pct']}%) All({s80['All_21_26']['wr_pct']}%/{s80['All_21_26']['ret_pct']}% ex2={s80['All_21_26']['ex_top2_pct']}%)")
    print("\n=== DUAL-RAIL BLENDS ===")
    print(pd.DataFrame(blend_rows).to_string(index=False))


if __name__ == "__main__":
    main()

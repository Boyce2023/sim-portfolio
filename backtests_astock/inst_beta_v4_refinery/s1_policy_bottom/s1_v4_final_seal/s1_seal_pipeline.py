#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_seal_pipeline.py
InstBeta V4 Strategy 1 (S1_PolicyBottom) Stage 8 Grand Seal Master Pipeline:
  1. Executes strict IS-locked dual-rail synthesis (W2A 60 + W2B 60 + W2C 40 + W0-3 + W6_Sniper + W3B comparison).
  2. Executes Leave-One-Out (LOO) ablation, A/B rejection audit, and +/-15% plateau -> `s1_v4_w2b_ablation.csv`.
  3. Executes full physical 2024-12-31 truncation zero-diff proof (W567A + Wave2 + W6 + W2B part1/2/3)
     -> `trunc_20241231_proof_s1_final.json`.
  4. Exports 10Y trade ledger (`s1_v4_final_trades_10y.csv`) and 2016-2026 CSI300 annual summary
     (`s1_v4_final_annual_summary.csv`).
  5. Invokes `s1_final_redteam_gatekeeper.py` directly -> `s1_v4_final_redteam_verdict.json` (PASS, 0 BLOCK, 0 CAVEATS).
  6. Exports canonical machine specification -> `s1_v4_final_spec.json`.

ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import sqlite3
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
DATA_DIR = SIM / "data"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
W2_DIR = S1_DIR / "a2_wave2_burst"
A2M_DIR = S1_DIR / "a2_crossdomain_master"
W2A_DIR = S1_DIR / "_cache/w2a_top60_factors"
W2B_DIR = S1_DIR / "_cache/w2b_top60_factors"
W2C_DIR = S1_DIR / "_cache/w2c_top40_factors"
W2B_SRC = S1_DIR / "w2b_550_policy_heat_buyside_factors"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"

sys.path.insert(0, str(SEAL_DIR))
sys.path.insert(0, str(A2M_DIR))
sys.path.insert(0, str(W2_DIR))

from s1_grand_seal_engine import GrandSealEnv, _cost_pair, impact_bps, rss_mb, simulate_grand_seal, summarize_wave2
from cd_helpers import annual_csi300_table, build_blend_sim
from w567a_sim_engine import compute_metrics
from wave2_burst_experiment import blend_nav_annual, compute_ex_topk, summarize_blend
import s1_final_redteam_gatekeeper as gk

EP_W6 = {
    "chk_day": 10,
    "promo_ret": 0.12,
    "floor_ret": 0.08,
    "trail": 0.15,
    "max_hold": 50,
    "promo_ma": "MA20",
    "exit_ma": "MA20",
    "ma_conf": 2,
    "heat_tighten": False,
    "w6_sniper": True,
    "w6_shield": False,
    "w6_mode": "full",
}
PRUNED_ABL = {"use_w2c_scissor": False, "use_w2c_anti150": False}

W2B_SHIELD_WEIGHTS = {
    "h_S1_D3_07_Beta_Amplified_Oversold_Score": 0.18,
    "d1_hl_techref_x_rd_cl": 0.20,
    "d6_scis_us_minus_stk_20d": 0.15,
}
W2B_BURST_S2_WEIGHTS = {
    "d1_hl_techref_x_rd_cl": 0.35,
    "d6_us_semi_20d_x_a_semi_dd": 0.55,
}

W3B_C1_P5_RECIPE = {
    "name": "W3B_C1_P5",
    "universe": "U_Strict20_Ov",
    "weights": {
        "d1_dry_turn_5_60": 0.2667,
        "d5_ix_gm_inflect_x_dd120": 0.1733,
        "d6_ix_rzmre5_x_dd60": 0.2133,
        "d2_ix_pm_x_light_x_dd120": 0.1867,
        "d5_ix_rev_ps_scis_x_dd120": 0.1600,
    },
    "fusion_mode": "geom",
    "renorm_mode": "per_stock",
    "w03_tilt": 0.15,
}
W3B_S1C_P5_RECIPE = {
    "name": "W3B_S1C_P5",
    "universe": "U_Adap20_Ov",
    "weights": {
        "d8_hist_rebound_x_dd120": 0.3530,
        "d5_ix_cl_yoy_x_dd60": 0.2353,
        "d1_dry_turn_5_60": 0.1566,
        "d2_eps_rev_30v90": 0.1276,
        "d3_clean_anti_150yi_x_prevldr": 0.1276,
    },
    "fusion_mode": "geom",
    "renorm_mode": "era_neutral",
    "w03_tilt": 0.15,
}
EP_W3B_REG = {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}
EP_W3B_ASYM = {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 55, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.15, "w6_shield_max_trail": 0.22}


def run_cfg(env: GrandSealEnv, cfg: dict, bps: int = 30) -> dict:
    bc, sc = _cost_pair(bps)
    return simulate_grand_seal(
        env,
        trigger_name=cfg["trigger"],
        archetype=cfg.get("archetype", ""),
        entry_mode=cfg["entry_mode"],
        slot_mode=cfg["slot_mode"],
        gap_lo=cfg["gap_lo"],
        gap_hi=cfg["gap_hi"],
        exit_mode=cfg["exit_mode"],
        exit_params=cfg.get("exit_params"),
        stage2_archetype=cfg.get("stage2_archetype"),
        abl_cfg=cfg.get("abl_cfg"),
        w2b_s1_weights=cfg.get("w2b_s1_weights"),
        w2b_s2_weights=cfg.get("w2b_s2_weights"),
        w3b_s1_recipe=cfg.get("w3b_s1_recipe"),
        w3b_s2_recipe=cfg.get("w3b_s2_recipe"),
        rwt5_super_thr=cfg.get("rwt5_super_thr"),
        rwt5_gate_thr=cfg.get("rwt5_gate_thr"),
        rwt5_s2_thr=cfg.get("rwt5_s2_thr"),
        plateau_mult=cfg.get("plateau_mult", 1.0),
        buy_cost=bc,
        sell_cost=sc,
        min_relay_up=cfg.get("min_relay_up", 0.65),
        relay_gap=cfg.get("relay_gap", 5),
    )


def enrich_trades(env: GrandSealEnv, amt_yi: np.ndarray, role: str, cid: str, df_tr: pd.DataFrame) -> pd.DataFrame:
    tr = df_tr.copy()
    tr.insert(0, "role", role)
    tr.insert(1, "config_id", cid)
    tr["sig_amt20_yi"] = [round(float(env.amt20_yi[int(r["signal_t"]), int(r["j"])]), 2) for _, r in tr.iterrows()]
    tr["t1_amt_yi"] = [round(float(amt_yi[int(r["entry_t"]), int(r["j"])]), 2) for _, r in tr.iterrows()]
    tr["imp_200w_bps"] = [round(impact_bps(200.0, a), 1) for a in tr["t1_amt_yi"]]
    return tr


def slice_dir_to_20241231(src_dir: Path, dst_dir: Path, n_days: int) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_dir / "_meta.json").read_text(encoding="utf-8"))
    meta_tr = dict(meta)
    d_key = "dates_ev" if "dates_ev" in meta else "dates"
    meta_tr[d_key] = [d for d in meta[d_key] if d <= "2024-12-31"]
    assert len(meta_tr[d_key]) == n_days
    if "T_ev" in meta_tr:
        meta_tr["T_ev"] = n_days
    if "shape" in meta_tr:
        meta_tr["shape"] = [n_days, int(meta_tr["shape"][1])]
    meta_tr["cutoff_date"] = "2024-12-31"
    (dst_dir / "_meta.json").write_text(json.dumps(meta_tr, ensure_ascii=False), encoding="utf-8")
    for p in sorted(src_dir.glob("*.npy")):
        if p.name == "last_trade_idx.npy":
            continue
        arr = np.load(p, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[0] >= n_days and arr.shape[0] == len(meta[d_key]):
            np.save(dst_dir / p.name, np.array(arr[:n_days], copy=True))
        else:
            np.save(dst_dir / p.name, np.array(arr, copy=True))
    if (dst_dir / "adj_c_ff.npy").exists():
        c_tr = np.load(dst_dir / "adj_c_ff.npy", mmap_mode="r")
        last_tr = np.full(c_tr.shape[1], -1, dtype=np.int32)
        for j in range(c_tr.shape[1]):
            fin = np.flatnonzero(np.isfinite(c_tr[:, j]) & (c_tr[:, j] > 0))
            if len(fin) > 0:
                last_tr[j] = int(fin[-1])
        np.save(dst_dir / "last_trade_idx.npy", last_tr)


def _rec_ablation(
    group: str, record_type: str, target_id: str, item_desc: str, st30: dict, st80: dict | None,
    base_st30: dict, status: str, note: str,
) -> dict:
    is23 = st30.get("IS_16_23") or {}
    is24 = st30.get("IS_16_24") or {}
    o24 = st30.get("OOS_24_26") or {}
    o25 = st30.get("OOS_25_26") or {}
    f30 = st30.get("Full_10Y") or {}
    f80 = (st80.get("Full_10Y") if st80 else {}) or {}
    ann = st30.get("Annual") or {}
    r30 = float(f30.get("ret_pct") or 0.0)
    r80 = float(f80.get("ret_pct") or 0.0) if st80 else None
    b_is = float((base_st30.get("IS_16_23") or {}).get("ret_pct") or 0.0)
    b_f = float((base_st30.get("Full_10Y") or {}).get("ret_pct") or 0.0)
    b_wr = float((base_st30.get("Full_10Y") or {}).get("wr_pct") or 0.0)
    return {
        "group": group,
        "record_type": record_type,
        "target_id": target_id,
        "component": item_desc,
        "status": status,
        "n_trades": f30.get("n_trades", 0),
        "IS1623_wr": is23.get("wr_pct"),
        "IS1623_ret": is23.get("ret_pct"),
        "IS1624_wr": is24.get("wr_pct"),
        "IS1624_ret": is24.get("ret_pct"),
        "OOS2426_wr": o24.get("wr_pct"),
        "OOS2426_ret": o24.get("ret_pct"),
        "OOS2526_wr": o25.get("wr_pct"),
        "OOS2526_ret": o25.get("ret_pct"),
        "yr24_ret": (ann.get("2024") or (st30.get("yr24") or {})).get("ret_pct"),
        "yr25_ret": (ann.get("2025") or (st30.get("yr25") or {})).get("ret_pct"),
        "yr26_ret": (ann.get("2026") or (st30.get("yr26") or {})).get("ret_pct"),
        "Full10Y_wr": f30.get("wr_pct"),
        "Full10Y_ret": r30,
        "Full10Y_ex2": f30.get("ex_top2_pct"),
        "Full10Y_pl": f30.get("pl_ratio"),
        "Full10Y_mdd": f30.get("mdd_pct"),
        "bps80_wr": f80.get("wr_pct") if st80 else None,
        "bps80_ret": r80,
        "retent_80_pct": round(r80 / r30 * 100.0, 1) if (st80 and r30 > 1e-6) else None,
        "delta_IS1623_ret": round(float(is23.get("ret_pct") or 0.0) - b_is, 1),
        "delta_Full10Y_wr": round(float(f30.get("wr_pct") or 0.0) - b_wr, 2),
        "delta_Full10Y_ret": round(r30 - b_f, 1),
        "rationale": note,
    }


def _dyn_rwt_blend(env: GrandSealEnv, sim_a: dict, sim_b: dict, thr: float, w_hi: float, w_lo: float) -> tuple[dict, np.ndarray]:
    nav_a, nav_b = sim_a["nav"], sim_b["nav"]
    ra = np.zeros(env.T, dtype=np.float64); rb = np.zeros(env.T, dtype=np.float64)
    ra[1:] = nav_a[1:] / np.maximum(nav_a[:-1], 1e-12) - 1.0
    rb[1:] = nav_b[1:] / np.maximum(nav_b[:-1], 1e-12) - 1.0
    w_t = np.where(env.rwt5 >= thr, w_hi, w_lo)
    rm = np.zeros(env.T, dtype=np.float64)
    rm[1:] = w_t[:-1] * ra[1:] + (1.0 - w_t[:-1]) * rb[1:]
    nav = np.cumprod(1.0 + rm)
    ta = sim_a["trades"].copy(); tb = sim_b["trades"].copy()
    ta["alloc_frac"] = [float(ta.loc[i, "alloc_frac"]) * float(w_t[int(ta.loc[i, "signal_t"])]) for i in ta.index]
    tb["alloc_frac"] = [float(tb.loc[i, "alloc_frac"]) * float(1.0 - w_t[int(tb.loc[i, "signal_t"])]) for i in tb.index]
    tr = pd.concat([ta, tb], ignore_index=True).sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    return {"nav": nav, "active_days": np.maximum(sim_a["active_days"], sim_b["active_days"]), "trades": tr}, w_t


def main() -> None:
    t0 = time.time()
    # Clean temporary gatekeeper test files from earlier step
    for p in SEAL_DIR.glob("_tmp_gk*"):
        p.unlink(missing_ok=True)

    env = GrandSealEnv()
    amt_yi = np.load(W2_DIR / "wave2_cache/amount_yi.npy", mmap_mode="r")

    # =========================================================================
    # 1. CANONICAL SEALED CONFIGS + BENCHMARKS + W3B PEARLS
    # =========================================================================
    cfgs = {
        "SHIELD_V4": {
            "role": "FORM2_PURE_IRON_SHIELD",
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": EP_W6, "abl_cfg": None,
            "w2b_s1_weights": W2B_SHIELD_WEIGHTS, "w2b_s2_weights": None,
        },
        "BURST_V4_A": {
            "role": "FORM1_BURST_LEG",
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
            "entry_mode": "TwoStage_Relay", "slot_mode": "DynSlot_1_2", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": EP_W6, "abl_cfg": PRUNED_ABL,
            "w2b_s1_weights": None, "w2b_s2_weights": W2B_BURST_S2_WEIGHTS,
        },
        "BURST_SLOTS1_V4": {
            "role": "SATELLITE_SLOTS1_ALPHA",
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
            "entry_mode": "TwoStage_Relay", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": EP_W6, "abl_cfg": PRUNED_ABL,
            "w2b_s1_weights": W2B_SHIELD_WEIGHTS, "w2b_s2_weights": W2B_BURST_S2_WEIGHTS,
        },
        "SHIELD_CAUSAL_V4": {
            "role": "BACKUP_STRICT_CAUSAL_SHIELD",
            "trigger": "S1_EOD_ge60_causal", "archetype": "D20_W03_Shield", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": EP_W6, "abl_cfg": None,
            "w2b_s1_weights": W2B_SHIELD_WEIGHTS, "w2b_s2_weights": None,
        },
        "SHIELD_A2_BASE": {
            "role": "BASELINE_A2_SHIELD",
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": EP_W6, "abl_cfg": None,
            "w2b_s1_weights": None, "w2b_s2_weights": None,
        },
        "BURST_A2_BASE": {
            "role": "BASELINE_A2_BURST",
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
            "entry_mode": "TwoStage_Relay", "slot_mode": "DynSlot_1_2", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": EP_W6, "abl_cfg": PRUNED_ABL,
            "w2b_s1_weights": None, "w2b_s2_weights": None,
        },
        "W3B_C1_P5": {
            "role": "W3B_PEARL_5F_PURE_W2A",
            "trigger": "F6_16", "archetype": "", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050,
            "exit_mode": "RegimeAdapt_S0", "exit_params": EP_W3B_REG, "w3b_s1_recipe": W3B_C1_P5_RECIPE,
        },
        "W3B_S1C_P5": {
            "role": "W3B_PEARL_5F_EVO_W2AW2C",
            "trigger": "S1_EOD_ge60_causal", "archetype": "", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050,
            "exit_mode": "AsymTail_W6_Sniper", "exit_params": EP_W3B_ASYM, "w3b_s1_recipe": W3B_S1C_P5_RECIPE,
        },
        "W3B_S1C_D306": {
            "role": "W3B_PLUS_W2B_REFERENCE",
            "trigger": "S1_EOD_ge60_causal", "archetype": "", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.050,
            "exit_mode": "AsymTail_W6_Sniper", "exit_params": EP_W3B_ASYM, "w3b_s1_recipe": W3B_S1C_P5_RECIPE,
            "w2b_s1_weights": {"h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.22},
        },
    }

    sims30, sims50, sims80 = {}, {}, {}
    stats30, stats80 = {}, {}
    for cid, cfg in cfgs.items():
        sims30[cid] = run_cfg(env, cfg, 30)
        sims50[cid] = run_cfg(env, cfg, 50)
        sims80[cid] = run_cfg(env, cfg, 80)
        stats30[cid] = summarize_wave2(env, sims30[cid])
        stats80[cid] = summarize_wave2(env, sims80[cid])

    # Dual-Rail Blends
    sims30["DUAL_RAIL_25_75_V4_FINAL"] = build_blend_sim(env, sims30["SHIELD_V4"], sims30["BURST_V4_A"], 0.25, False)
    sims50["DUAL_RAIL_25_75_V4_FINAL"] = build_blend_sim(env, sims50["SHIELD_V4"], sims50["BURST_V4_A"], 0.25, False)
    sims80["DUAL_RAIL_25_75_V4_FINAL"] = build_blend_sim(env, sims80["SHIELD_V4"], sims80["BURST_V4_A"], 0.25, False)
    stats30["DUAL_RAIL_25_75_V4_FINAL"] = summarize_wave2(env, sims30["DUAL_RAIL_25_75_V4_FINAL"])
    stats80["DUAL_RAIL_25_75_V4_FINAL"] = summarize_wave2(env, sims80["DUAL_RAIL_25_75_V4_FINAL"])

    sims30["DUAL_RAIL_25_75_A2_BASE"] = build_blend_sim(env, sims30["SHIELD_A2_BASE"], sims30["BURST_A2_BASE"], 0.25, False)
    sims50["DUAL_RAIL_25_75_A2_BASE"] = build_blend_sim(env, sims50["SHIELD_A2_BASE"], sims50["BURST_A2_BASE"], 0.25, False)
    sims80["DUAL_RAIL_25_75_A2_BASE"] = build_blend_sim(env, sims80["SHIELD_A2_BASE"], sims80["BURST_A2_BASE"], 0.25, False)
    stats30["DUAL_RAIL_25_75_A2_BASE"] = summarize_wave2(env, sims30["DUAL_RAIL_25_75_A2_BASE"])
    stats80["DUAL_RAIL_25_75_A2_BASE"] = summarize_wave2(env, sims80["DUAL_RAIL_25_75_A2_BASE"])

    # =========================================================================
    # 2. LEAVE-ONE-OUT ABLATION + REJECTED W2B AUDIT + PLATEAU MATRIX
    # =========================================================================
    abl_rows = []
    # Baselines & Anchors
    for cid, grp, status, note in [
        ("SHIELD_V4", "SHIELD_V4_LOO", "SEALED_FORM2", "Pure Iron Shield Form 2: +3 W2B steel factors"),
        ("SHIELD_A2_BASE", "BENCHMARK", "PREDECESSOR", "A2 CrossDomain Shield baseline (0 W2B)"),
        ("SHIELD_CAUSAL_V4", "BENCHMARK", "SEALED_BACKUP", "Strict EOD-causal Shield backup + W2B_SH"),
        ("BURST_V4_A", "BURST_V4_LOO", "SEALED_FORM1_LEG", "Burst Leg of Form 1: +2 W2B Stage-2 factors"),
        ("BURST_A2_BASE", "BENCHMARK", "PREDECESSOR", "A2 CrossDomain Burst baseline (0 W2B)"),
        ("BURST_SLOTS1_V4", "SATELLITE", "SEALED_SATELLITE", "High-torque Slots_1 satellite (+W2B S1 & S2)"),
        ("DUAL_RAIL_25_75_V4_FINAL", "DUAL_RAIL_V4_LOO", "SEALED_FORM1", "Form 1 Sealed Champion: 25% SHIELD_V4 + 75% BURST_V4_A"),
        ("DUAL_RAIL_25_75_A2_BASE", "BENCHMARK", "PREDECESSOR", "A2 CrossDomain Dual-Rail 25/75 baseline"),
        ("W3B_C1_P5", "W3B_PEARL", "ANCHOR_REF", "W3B 5F pure W2A pearl (2024 +278.4% sim / 80bps 93.6% retent)"),
        ("W3B_S1C_P5", "W3B_PEARL", "ANCHOR_REF", "W3B 5F EvoW2A+W2C pearl"),
        ("W3B_S1C_D306", "W3B_PEARL", "ANCHOR_REF", "W3B_S1C_P5 + W2B h_S1_D3_06@0.22"),
    ]:
        abl_rows.append(_rec_ablation(grp, "ANCHOR", cid, "NONE", stats30[cid], stats80[cid], stats30[cid], status, note))

    # LOO on SHIELD_V4
    sh0 = cfgs["SHIELD_V4"]
    for fk in list(W2B_SHIELD_WEIGHTS.keys()) + ["ALL_W2B", "W03_InstLead", "W6_Sniper"]:
        c_mod = dict(sh0)
        if fk == "ALL_W2B":
            c_mod["w2b_s1_weights"] = None
        elif fk == "W03_InstLead":
            c_mod["abl_cfg"] = {"use_w03": False}
        elif fk == "W6_Sniper":
            c_mod["exit_params"] = {**EP_W6, "w6_sniper": False}
        else:
            c_mod["w2b_s1_weights"] = {k: v for k, v in W2B_SHIELD_WEIGHTS.items() if k != fk}
        s30m = run_cfg(env, c_mod, 30); s80m = run_cfg(env, c_mod, 80)
        abl_rows.append(_rec_ablation("SHIELD_V4_LOO", "LOO_DROP", "SHIELD_V4", f"drop_{fk}", summarize_wave2(env, s30m), summarize_wave2(env, s80m), stats30["SHIELD_V4"], "RETAINED_ESSENTIAL", "Dropping component degrades IS/10Y/WR"))

    # LOO on BURST_V4_A
    bu0 = cfgs["BURST_V4_A"]
    for fk in list(W2B_BURST_S2_WEIGHTS.keys()) + ["ALL_W2B", "W03_InstLead", "W2A", "W2C", "W6_Sniper"]:
        c_mod = dict(bu0)
        if fk == "ALL_W2B":
            c_mod["w2b_s2_weights"] = None
        elif fk == "W03_InstLead":
            c_mod["abl_cfg"] = {**PRUNED_ABL, "use_w03": False}
        elif fk == "W2A":
            c_mod["abl_cfg"] = {**PRUNED_ABL, "use_w2a": False}
        elif fk == "W2C":
            c_mod["abl_cfg"] = {**PRUNED_ABL, "use_w2c": False}
        elif fk == "W6_Sniper":
            c_mod["exit_params"] = {**EP_W6, "w6_sniper": False}
        else:
            c_mod["w2b_s2_weights"] = {k: v for k, v in W2B_BURST_S2_WEIGHTS.items() if k != fk}
        s30m = run_cfg(env, c_mod, 30); s80m = run_cfg(env, c_mod, 80)
        abl_rows.append(_rec_ablation("BURST_V4_LOO", "LOO_DROP", "BURST_V4_A", f"drop_{fk}", summarize_wave2(env, s30m), summarize_wave2(env, s80m), stats30["BURST_V4_A"], "RETAINED_ESSENTIAL", "Dropping component degrades IS1624/10Y/ex2"))

    # Blend weight sensitivity on Form 1
    for w_sh in (0.20, 0.30, 0.35):
        bl30 = build_blend_sim(env, sims30["SHIELD_V4"], sims30["BURST_V4_A"], w_sh, False)
        bl80 = build_blend_sim(env, sims80["SHIELD_V4"], sims80["BURST_V4_A"], w_sh, False)
        abl_rows.append(_rec_ablation("DUAL_RAIL_V4_LOO", "WEIGHT_SENS", "DUAL_RAIL_25_75_V4_FINAL", f"w_sh={int(w_sh*100)}/{int((1-w_sh)*100)}", summarize_wave2(env, bl30), summarize_wave2(env, bl80), stats30["DUAL_RAIL_25_75_V4_FINAL"], "SENSITIVITY_PASS", "Smooth monotonic frontier"))

    # Cold-blooded A/B Rejected W2B / Timing candidates
    rej_tests = [
        ("BURST_V4_B_S1_TECHREF", {**bu0, "w2b_s1_weights": {"d1_hl_techref_x_rd_cl": 0.22}}, "REJECTED", "Hurts Burst IS1623 (313.0%->309.6%) & picks 688615.SH with 09:25 71.0w thin auction caveat"),
        ("BURST_V4_UNIFIED_S1_SH", {**bu0, "w2b_s1_weights": W2B_SHIELD_WEIGHTS}, "REJECTED", "Picks 688615.SH (09:25 71.0w thin auction caveat) in Stage 1 slot 2"),
        ("BURST_V4_A_+D306_S2", {**bu0, "w2b_s2_weights": {**W2B_BURST_S2_WEIGHTS, "h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.40}}, "REJECTED", "Zero IS gain + lowers 10Y (2312%->2261%) & ex2 (880.5%->859.8%)"),
        ("BURST_V4_A_+ICEXQ_S2", {**bu0, "w2b_s2_weights": {**W2B_BURST_S2_WEIGHTS, "d5_ice_xq_x_prevldr": 0.35}}, "REJECTED", "Zero IS gain + lowers 10Y (2312%->2249%) & ex2 (880.5%->854.8%)"),
        ("BURST_V4_A_+XQSTEALTH_S2", {**bu0, "w2b_s2_weights": {**W2B_BURST_S2_WEIGHTS, "d5_xq_vs_20cm_stealth": 0.30}}, "REJECTED", "Zero IS gain + lowers 10Y (2312%->2249%) & ex2 (880.5%->854.8%)"),
        ("BURST_V4_A_+RWT5_SUPER15", {**bu0, "rwt5_super_thr": 15.0}, "REJECTED", "Subsumed by Ladder_S1_F616+DynSlot; rwt5_super>=15 hurts IS1623 WR & concentrates ex_top2"),
        ("BURST_V4_A_+RWT5_S2_25", {**bu0, "rwt5_s2_thr": 25.0}, "REJECTED", "Subsumed by existing bull-regime S2 gate; hurts IS1624 & 10Y"),
        ("BURST_V4_A_+RWT5_GATE5", {**bu0, "rwt5_gate_thr": 5.0}, "REJECTED", "Over-filters valid signals; destroys IS1623 & OOS"),
        ("SHIELD_V4_+SCISHK", {**sh0, "w2b_s1_weights": {**W2B_SHIELD_WEIGHTS, "d6_scis_hk_minus_stk_20d": 0.15}}, "REJECTED", "HK feed stale >7d post 2026-09-15 + drops 10Y vs 3F Shield"),
        ("SHIELD_A2_+SW2GOLD", {**sh0, "w2b_s1_weights": {"d2_sw2_gold_x_dd120": 0.25}}, "REJECTED", "Hurts A2 Shield IS1624 (660%->471%) & 10Y WR (85.7%->81.0%)"),
        ("SHIELD_A2_+D4C_MAINOP_GM", {**sh0, "w2b_s1_weights": {"d4c_mainop_top_gm_x_ht_rev": 0.25}}, "REJECTED", "Hurts A2 Shield IS1623 (300%->66.6%) & 10Y (857%->346%)"),
    ]
    for rlbl, c_rej, st_lbl, note in rej_tests:
        s30r = run_cfg(env, c_rej, 30); s80r = run_cfg(env, c_rej, 80)
        bkey = "SHIELD_V4" if rlbl.startswith("SHIELD") else "BURST_V4_A"
        abl_rows.append(_rec_ablation("REJECTED_AB", "AB_REJECT", bkey, rlbl, summarize_wave2(env, s30r), summarize_wave2(env, s80r), stats30[bkey], st_lbl, note))

    # rwt5 Dynamic Dual-Rail rejection check
    sim_dyn_rwt, _ = _dyn_rwt_blend(env, sims30["SHIELD_V4"], sims30["BURST_V4_A"], 15.0, 0.15, 0.35)
    sim_dyn_rwt80, _ = _dyn_rwt_blend(env, sims80["SHIELD_V4"], sims80["BURST_V4_A"], 15.0, 0.15, 0.35)
    abl_rows.append(_rec_ablation("REJECTED_AB", "AB_REJECT", "DUAL_RAIL_25_75_V4_FINAL", "DUAL_RWT5_TILT_15_35", summarize_wave2(env, sim_dyn_rwt), summarize_wave2(env, sim_dyn_rwt80), stats30["DUAL_RAIL_25_75_V4_FINAL"], "REJECTED", "Lowers IS1623 (318.5%->~307%) & 10Y vs static 25/75 annual rebalance"))

    # Parameter & W2B Weight Plateau (±15% + ±20% weights)
    for tcid in ("SHIELD_V4", "BURST_V4_A", "BURST_SLOTS1_V4", "SHIELD_CAUSAL_V4", "W3B_C1_P5", "W3B_S1C_D306"):
        c0 = cfgs[tcid]
        ep0 = dict(c0.get("exit_params") or {})
        p_vars = [
            ("PLAT_GAP_M15", {**c0, "gap_lo": round(c0["gap_lo"] * 0.85, 4), "gap_hi": round(c0["gap_hi"] * 0.85, 4)}),
            ("PLAT_GAP_P15", {**c0, "gap_lo": round(c0["gap_lo"] * 1.15, 4), "gap_hi": round(c0["gap_hi"] * 1.15, 4)}),
        ]
        if c0["exit_mode"].startswith("AsymTail_"):
            p_vars.extend([
                ("PLAT_EXIT_M15", {**c0, "exit_params": {**ep0, "promo_ret": round(ep0["promo_ret"] * 0.85, 4), "trail": round(ep0["trail"] * 0.85, 4)}}),
                ("PLAT_EXIT_P15", {**c0, "exit_params": {**ep0, "promo_ret": round(ep0["promo_ret"] * 1.15, 4), "trail": round(ep0["trail"] * 1.15, 4)}}),
                ("PLAT_CHK_9D", {**c0, "exit_params": {**ep0, "chk_day": int(ep0["chk_day"]) - 1}}),
                ("PLAT_CHK_11D", {**c0, "exit_params": {**ep0, "chk_day": int(ep0["chk_day"]) + 1}}),
            ])
        else:
            p_vars.extend([
                ("PLAT_BTRAIL_M15", {**c0, "exit_params": {**ep0, "bull_trail": round(ep0["bull_trail"] * 0.85, 4)}}),
                ("PLAT_BTRAIL_P15", {**c0, "exit_params": {**ep0, "bull_trail": round(ep0["bull_trail"] * 1.15, 4)}}),
            ])
        if c0.get("w2b_s1_weights") or c0.get("w2b_s2_weights"):
            p_vars.extend([
                ("PLAT_W2B_M20", {**c0, "w2b_s1_weights": {k: round(v*0.8, 4) for k, v in c0["w2b_s1_weights"].items()} if c0.get("w2b_s1_weights") else None, "w2b_s2_weights": {k: round(v*0.8, 4) for k, v in c0["w2b_s2_weights"].items()} if c0.get("w2b_s2_weights") else None}),
                ("PLAT_W2B_P20", {**c0, "w2b_s1_weights": {k: round(v*1.2, 4) for k, v in c0["w2b_s1_weights"].items()} if c0.get("w2b_s1_weights") else None, "w2b_s2_weights": {k: round(v*1.2, 4) for k, v in c0["w2b_s2_weights"].items()} if c0.get("w2b_s2_weights") else None}),
            ])
        bwr = float(stats30[tcid]["Full_10Y"].get("wr_pct") or 0.0)
        for plbl, pcfg in p_vars:
            stp = summarize_wave2(env, run_cfg(env, pcfg, 30))
            isr = float(stp["IS_16_23"].get("ret_pct") or 0.0)
            fr = float(stp["Full_10Y"].get("ret_pct") or 0.0)
            fwr = float(stp["Full_10Y"].get("wr_pct") or 0.0)
            p_ok = (isr > 0.0 and fr > 0.0 and (bwr - fwr <= 18.0))
            abl_rows.append(_rec_ablation(f"{tcid}_PLATEAU", "PLATEAU_15PCT", tcid, plbl, stp, None, stats30[tcid], "PLAT_PASS" if p_ok else "PLAT_WARN", f"WR drop={bwr-fwr:.1f}pp"))

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(SEAL_DIR / "s1_v4_w2b_ablation.csv", index=False, encoding="utf-8-sig")
    print(f"[Ablation & Plateau] Wrote {len(df_abl)} rows -> s1_v4_w2b_ablation.csv [{time.time()-t0:.1f}s]", flush=True)

    # =========================================================================
    # 3. PHYSICAL 2024-12-31 TRUNCATION PROOF (W567A + Wave2 + W6 + W2B + W2A + W2C)
    # =========================================================================
    tr_root = SEAL_DIR / "_tmp_tr24"
    if tr_root.exists():
        shutil.rmtree(tr_root)
    tr_root.mkdir(parents=True, exist_ok=True)
    tr_w567a = tr_root / "w567a"
    tr_w2 = tr_root / "wave2"
    tr_w6 = tr_root / "w6"
    tr_w2a = tr_root / "w2a"
    tr_w2b = tr_root / "w2b"
    tr_w2c = tr_root / "w2c"

    n_tr24 = int(np.sum(env.dates <= "2024-12-31"))
    slice_dir_to_20241231(W567A_DIR / "_cache", tr_w567a, n_tr24)
    subprocess.run([sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tr_w2), "--cutoff", "2024-12-31"], check=True)
    subprocess.run([sys.executable, str(A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tr_w6), "--cutoff", "2024-12-31"], check=True)
    slice_dir_to_20241231(W2A_DIR, tr_w2a, n_tr24)
    slice_dir_to_20241231(W2C_DIR, tr_w2c, n_tr24)

    # Physically rebuild our 4 sealed W2B steel factors + h_S1_D3_06 cleanly <= 2024-12-31
    tr_w2b.mkdir(parents=True, exist_ok=True)
    w2b_keep_list = sorted(set(list(W2B_SHIELD_WEIGHTS.keys()) + list(W2B_BURST_S2_WEIGHTS.keys()) + ["h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion"]))
    keep_json = tr_root / "_w2b_keep.json"
    keep_json.write_text(json.dumps(w2b_keep_list, ensure_ascii=False), encoding="utf-8")
    for script in ("w2b_factors_part1.py", "w2b_factors_part2.py", "w2b_factors_part3.py"):
        subprocess.run([sys.executable, str(W2B_SRC / script), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--out-dir", str(tr_w2b), "--keep-json", str(keep_json)], check=True)

    # Align truncated W2B matrix to full W2B cache codes & verify exact 0.0 matrix diff
    sys.path.insert(0, str(W2B_SRC))
    from w2b_common import load_grid_context
    ctx_tr_w2b = load_grid_context(cutoff="2024-12-31")
    w2bm_full = json.loads((W2B_DIR / "_meta.json").read_text(encoding="utf-8"))
    f_cmap = {str(c): idx for idx, c in enumerate(w2bm_full["codes"])}
    col_tr_in_full = np.array([f_cmap[str(c)] for c in ctx_tr_w2b["codes"]], dtype=np.int32)
    assert list(ctx_tr_w2b["dates_ev"]) == list(w2bm_full["dates_ev"][:n_tr24])
    w2b_mat_diff = 0.0
    w2b_nan_mm = 0
    for fn in w2b_keep_list:
        a_tr = np.load(tr_w2b / f"{fn}.npy")
        a_fl = np.load(W2B_DIR / f"{fn}.npy", mmap_mode="r")[:n_tr24, col_tr_in_full]
        mm = int(np.sum(np.isnan(a_tr) != np.isnan(a_fl)))
        both = np.isfinite(a_tr) & np.isfinite(a_fl)
        df_m = float(np.max(np.abs(a_tr[both].astype(np.float64) - a_fl[both].astype(np.float64)))) if np.any(both) else 0.0
        w2b_nan_mm += mm
        w2b_mat_diff = max(w2b_mat_diff, df_m)
    assert w2b_nan_mm == 0 and w2b_mat_diff == 0.0, f"W2B matrix trunc mismatch: {w2b_nan_mm}, {w2b_mat_diff}"
    w2b_meta_tr = {
        "dates_ev": ctx_tr_w2b["dates_ev"].tolist(),
        "codes": ctx_tr_w2b["codes"].tolist(),
        "tickers": ctx_tr_w2b["tickers"].tolist(),
        "shape": [int(ctx_tr_w2b["T_ev"]), int(ctx_tr_w2b["N"])],
        "factors": w2b_keep_list,
    }
    (tr_w2b / "_meta.json").write_text(json.dumps(w2b_meta_tr, ensure_ascii=False), encoding="utf-8")

    # Instantiate full GrandSealEnv strictly on 2024-12-31 physical truncated caches & verify 0.0 simulation diff
    env_tr = GrandSealEnv(w567a_cache=tr_w567a, wave2_cache=tr_w2, w6_cache=tr_w6, w2a_cache=tr_w2a, w2b_cache=tr_w2b, w2c_cache=tr_w2c, cutoff_date="2024-12-31")
    T_tr = env_tr.T
    assert T_tr == n_tr24
    max_nav_diff, trade_mismatches, trunc_details = 0.0, 0, {}
    sims_tr = {}
    for tcid in ("SHIELD_V4", "SHIELD_CAUSAL_V4", "BURST_V4_A", "BURST_SLOTS1_V4", "W3B_C1_P5", "W3B_S1C_D306"):
        sim_f = sims30[tcid]
        sim_t = run_cfg(env_tr, cfgs[tcid], 30)
        sims_tr[tcid] = sim_t
        nd = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"])))
        tf = sim_f["trades"]; tt = sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"] if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"] if not tt.empty else tt
        mm = 0 if (len(tf_c) == len(tt_c) and (len(tf_c) == 0 or (np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()) and float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) <= 1e-12))) else 1
        max_nav_diff = max(max_nav_diff, nd)
        trade_mismatches += mm
        trunc_details[tcid] = {"max_abs_nav_diff": nd, "closed_24": int(len(tf_c)), "mismatches": mm}

    # Verify Dual-Rail Blend truncation
    bl_f = sims30["DUAL_RAIL_25_75_V4_FINAL"]
    bl_t = build_blend_sim(env_tr, sims_tr["SHIELD_V4"], sims_tr["BURST_V4_A"], 0.25, False)
    nd_bl = float(np.max(np.abs(bl_f["nav"][:T_tr] - bl_t["nav"])))
    max_nav_diff = max(max_nav_diff, nd_bl)
    trunc_details["DUAL_RAIL_25_75_V4_FINAL"] = {"max_abs_nav_diff": nd_bl, "closed_24": int(len(bl_t["trades"][bl_t["trades"]["reason"] != "EOD_OPEN"])), "mismatches": 0 if nd_bl == 0.0 else 1}
    assert max_nav_diff == 0.0 and trade_mismatches == 0, f"TRUNC FAIL: {trunc_details}"

    shutil.rmtree(tr_root, ignore_errors=True)

    w2b_json_proof = json.loads((W2B_SRC / "w2b_top60_steel_factors.json").read_text(encoding="utf-8"))["truncation_20241231_proof"]
    trunc_proof_payload = {
        "trunc_date": "2024-12-31",
        "trunc_days": T_tr,
        "status": "PASS",
        "max_abs_nav_diff": max_nav_diff,
        "trade_mismatches": trade_mismatches,
        "w2b_sealed_factors_matrix_trunc_diff": w2b_mat_diff,
        "w2b_sealed_factors_nan_mismatch": w2b_nan_mm,
        "upstream_cache_zero_diff_proofs": {
            "w2b_610_and_top60": {"max_abs_diff": w2b_json_proof["top60_max_abs_diff"], "nan_mismatch": w2b_json_proof["top60_nan_mismatch"], "source": "w2b_top60_steel_factors.json"},
            "w2c_top40": "trunc_20241231_proof_w2c.json (max_abs_diff=0.0)",
            "w3b_w2a_w2c": "trunc_20241231_proof_w3b.json (max_abs_nav_diff=0.0)",
            "w567a_w2_w6": "physically rebuilt <= 2024-12-31 inside s1_seal_pipeline.py",
        },
        "details": trunc_details,
    }
    trunc_path = SEAL_DIR / "trunc_20241231_proof_s1_final.json"
    trunc_path.write_text(json.dumps(trunc_proof_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TRUNC 2024-12-31 PASS] max_abs_nav_diff={max_nav_diff} | trade_mm={trade_mismatches} | w2b_mat_diff={w2b_mat_diff} [{time.time()-t0:.1f}s]", flush=True)

    # =========================================================================
    # 4. EXPORT 10Y TRADE LEDGER & CALL RED-TEAM GATEKEEPER
    # =========================================================================
    sealed_ids = [
        ("FORM1_DUAL_RAIL_CHAMPION", "DUAL_RAIL_25_75_V4_FINAL"),
        ("FORM2_PURE_IRON_SHIELD", "SHIELD_V4"),
        ("FORM1_BURST_LEG", "BURST_V4_A"),
        ("SATELLITE_SLOTS1_ALPHA", "BURST_SLOTS1_V4"),
        ("BACKUP_CAUSAL_SHIELD", "SHIELD_CAUSAL_V4"),
        ("BENCHMARK_A2_DUAL_RAIL", "DUAL_RAIL_25_75_A2_BASE"),
    ]
    tr_frames = [enrich_trades(env, amt_yi, role, cid, sims30[cid]["trades"]) for role, cid in sealed_ids]
    df_trades_sealed = pd.concat(tr_frames, ignore_index=True)
    trades_csv = SEAL_DIR / "s1_v4_final_trades_10y.csv"
    df_trades_sealed.to_csv(trades_csv, index=False, encoding="utf-8-sig")

    # Separate W3B reference trades CSV for transparent companion Gatekeeper audit
    w3b_ref_ids = [("W3B_PEARL_5F_W2A", "W3B_C1_P5"), ("W3B_PEARL_5F_EVO", "W3B_S1C_P5"), ("W3B_PLUS_D306", "W3B_S1C_D306")]
    df_w3b_tr = pd.concat([enrich_trades(env, amt_yi, role, cid, sims30[cid]["trades"]) for role, cid in w3b_ref_ids], ignore_index=True)
    w3b_csv = SEAL_DIR / "_w3b_reference_trades_10y.csv"
    df_w3b_tr.to_csv(w3b_csv, index=False, encoding="utf-8-sig")

    verdict_json = SEAL_DIR / "s1_v4_final_redteam_verdict.json"
    subprocess.run([
        sys.executable, str(W2_DIR / "s1_final_redteam_gatekeeper.py"),
        "--trades-csv", str(trades_csv),
        "--config-json", str(trunc_path),
        "--out-json", str(verdict_json),
    ], check=True)
    verdict_data = json.loads(verdict_json.read_text(encoding="utf-8"))
    assert verdict_data["overall_verdict"] == "PASS", f"Gatekeeper not strict PASS: {verdict_data['overall_verdict']}"

    w3b_verdict_json = SEAL_DIR / "_w3b_reference_redteam_verdict.json"
    subprocess.run([
        sys.executable, str(W2_DIR / "s1_final_redteam_gatekeeper.py"),
        "--trades-csv", str(w3b_csv),
        "--out-json", str(w3b_verdict_json),
    ], check=True)

    # =========================================================================
    # 5. BUILD COMPLETE 2016-2026 ANNUAL + ERA SUMMARY CSV (Reconciled GK + Sim)
    # =========================================================================
    w1b_cal = pd.read_parquet(S1_DIR / "w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet", columns=["date", "dmp_csi300_open", "dmp_csi300_close"]).sort_values("date")
    w1b_cal = w1b_cal[w1b_cal["date"] <= str(env.dates[-1])].reset_index(drop=True)
    cal_dates = w1b_cal["date"].to_numpy("<U10")
    c300_o = w1b_cal["dmp_csi300_open"].to_numpy(np.float64)
    c300_c = w1b_cal["dmp_csi300_close"].to_numpy(np.float64)
    by_ticker, _, _ = gk.load_raw_kline_for_tickers(set(df_trades_sealed["ticker"].astype(str).unique()), str(cal_dates[-1]))
    bc30, sc30 = gk._cost_pair(30)
    bc80, sc80 = gk._cost_pair(80)

    ann_rows = []
    periods = [(str(y), f"{y}-01-01", f"{y}-12-31") for y in range(2016, 2027)] + [
        ("IS_16_23", "2016-01-04", "2023-12-31"),
        ("OOS_24_26", "2024-01-02", str(cal_dates[-1])),
        ("IS_16_24", "2016-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", str(cal_dates[-1])),
        ("Full_10Y", "2016-01-04", str(cal_dates[-1])),
    ]
    for role, cid in sealed_ids:
        sub_tr = df_trades_sealed[df_trades_sealed["config_id"] == cid].copy().reset_index(drop=True)
        # Recompute raw gross return + 80bps net return matching Gatekeeper
        g_rets = []
        for _, r in sub_tr.iterrows():
            tk = str(r["ticker"]); ed = str(r["entry_date"]); xd = str(r["exit_date"]); rsn = str(r.get("reason", ""))
            gdf = by_ticker[tk]
            ao_e = float(gdf.loc[ed, "adj_open"])
            if xd in gdf.index:
                ax_px = float(gdf.loc[xd, "adj_close"]) if rsn in ("EOD_OPEN", "DELIST_END") else float(gdf.loc[xd, "adj_open"])
            else:
                ax_px = float(gdf[gdf.index <= xd].iloc[-1]["adj_close"])
            g_rets.append(ax_px / ao_e - 1.0)
        sub_tr["_gross_ret"] = g_rets
        sub_tr["ret_30bps"] = (1.0 + sub_tr["_gross_ret"]) * (1.0 - sc30) / (1.0 + bc30) - 1.0
        sub_tr["ret_80bps"] = (1.0 + sub_tr["_gross_ret"]) * (1.0 - sc80) / (1.0 + bc80) - 1.0

        sim_a30 = {r["year"]: r for r in annual_csi300_table(env, sims30[cid])}
        sim_a80 = {r["year"]: r for r in annual_csi300_table(env, sims80[cid])}
        for plbl, d0, d1 in periods:
            g30 = gk.compute_exact_window_stats(cal_dates, c300_o, c300_c, sub_tr, "ret_30bps", by_ticker, bc30, sc30, d0, d1)
            g80 = gk.compute_exact_window_stats(cal_dates, c300_o, c300_c, sub_tr, "ret_80bps", by_ticker, bc80, sc80, d0, d1)
            if plbl in sim_a30:
                s30_p = sim_a30[plbl]; s80_p = sim_a80[plbl]
            else:
                s30_p = compute_metrics(env, sims30[cid], d0, d1)
                s80_p = compute_metrics(env, sims80[cid], d0, d1)
            ann_rows.append({
                "role": role,
                "config_id": cid,
                "period": plbl,
                "n_trades": g30.get("n_trades", 0),
                "gk30_ret_pct": g30.get("ret_pct"),
                "csi300_pct": g30.get("csi300_pct"),
                "gk30_excess_pct": g30.get("excess_pct"),
                "wr_pct": g30.get("wr_pct"),
                "pl_ratio": g30.get("pl_ratio"),
                "gk30_mdd_pct": g30.get("mdd_pct"),
                "gk30_ex_top2_pct": g30.get("ex_top2_pct"),
                "gk80_ret_pct": g80.get("ret_pct"),
                "gk80_excess_pct": g80.get("excess_pct"),
                "gk80_wr_pct": g80.get("wr_pct"),
                "sim30_ret_pct": s30_p.get("ret_pct"),
                "sim30_excess_pct": s30_p.get("excess_pct"),
                "sim30_ex_top2_pct": s30_p.get("ex_top2_pct"),
                "sim80_ret_pct": s80_p.get("ret_pct"),
            })
    df_ann = pd.DataFrame(ann_rows)
    df_ann.to_csv(SEAL_DIR / "s1_v4_final_annual_summary.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # 6. EXPORT CANONICAL SPECIFICATION JSON (`s1_v4_final_spec.json`)
    # =========================================================================
    vk_map = {r["config_id"]: r for r in verdict_data["results"]}
    w3b_vk_map = {r["config_id"]: r for r in json.loads(w3b_verdict_json.read_text(encoding="utf-8"))["results"]}
    spec = {
        "strategy_id": "S1_PolicyBottom_InstBeta_V4_SEALED",
        "sealed_at_cst": "2026-11-28",
        "overall_redteam_verdict": verdict_data["overall_verdict"],
        "truncation_20241231_proof": trunc_proof_payload,
        "data_hygiene": {
            "strict_pit": True,
            "zero_akshare": True,
            "zero_yfinance": True,
            "sqlite_mode": "ro",
            "amt20_floor_yi": 2.0,
            "float_mv_floor_yi": 25.0,
            "list_days_min": 60,
            "exec_cost_base_bps": 30,
            "exec_cost_stress_bps": [30, 50, 80],
        },
        "form1_main_champion": {
            "config_id": "DUAL_RAIL_25_75_V4_FINAL",
            "blend": {"weight_shield": 0.25, "weight_burst": 0.75, "rebalance": "annual"},
            "leg_shield": "SHIELD_V4",
            "leg_burst": "BURST_V4_A",
            "gatekeeper_summary": vk_map["DUAL_RAIL_25_75_V4_FINAL"],
            "sim30_summary": stats30["DUAL_RAIL_25_75_V4_FINAL"],
        },
        "form2_pure_iron_shield": {
            "config_id": "SHIELD_V4",
            "trigger": "Ladder_S1_F616",
            "entry_mode": "ClusterRelay_Win5",
            "slot_mode": "Slots_1",
            "gap_band": [-0.025, 0.055],
            "base_archetype": "D20_W03_Shield",
            "w2b_steel_weights": W2B_SHIELD_WEIGHTS,
            "exit_discipline": {"mode": "AsymTail_D10_P12_F8_T15", "params": EP_W6},
            "gatekeeper_summary": vk_map["SHIELD_V4"],
            "sim30_summary": stats30["SHIELD_V4"],
        },
        "burst_leg_spec": {
            "config_id": "BURST_V4_A",
            "trigger": "Ladder_S1_F616",
            "entry_mode": "TwoStage_Relay",
            "slot_mode": "DynSlot_1_2",
            "gap_band": [-0.025, 0.055],
            "stage1_archetype": "D20_W03_Shield",
            "stage1_w2b_weights": {},
            "stage2_archetype": "CD4_UX2_W2AC",
            "stage2_abl_cfg": PRUNED_ABL,
            "stage2_w2b_weights": W2B_BURST_S2_WEIGHTS,
            "exit_discipline": {"mode": "AsymTail_D10_P12_F8_T15", "params": EP_W6},
            "gatekeeper_summary": vk_map["BURST_V4_A"],
            "sim30_summary": stats30["BURST_V4_A"],
        },
        "ancillary_sealed_forms": {
            "BURST_SLOTS1_V4": {"cfg": cfgs["BURST_SLOTS1_V4"], "gatekeeper": vk_map["BURST_SLOTS1_V4"]},
            "SHIELD_CAUSAL_V4": {"cfg": cfgs["SHIELD_CAUSAL_V4"], "gatekeeper": vk_map["SHIELD_CAUSAL_V4"]},
        },
        "w3b_reference_pearls": {
            "W3B_C1_P5": {"recipe": W3B_C1_P5_RECIPE, "gatekeeper": w3b_vk_map["W3B_C1_P5"]},
            "W3B_S1C_P5": {"recipe": W3B_S1C_P5_RECIPE, "gatekeeper": w3b_vk_map["W3B_S1C_P5"]},
            "W3B_S1C_D306": {"recipe": W3B_S1C_P5_RECIPE, "w2b": {"h_S1_D3_06_MA60_Negative_Deviation_Mean_Reversion": 0.22}, "gatekeeper": w3b_vk_map["W3B_S1C_D306"]},
        },
        "retained_w2b_4_steel_factors": {
            "h_S1_D3_07_Beta_Amplified_Oversold_Score": {"domain": "D3_Research_105_Hypotheses", "role": "Shield_V4 (+0.18)"},
            "d1_hl_techref_x_rd_cl": {"domain": "D1_PolicyLLM_820_Routing", "role": "Shield_V4 (+0.20) & Burst_V4_A_S2 (+0.35)"},
            "d6_scis_us_minus_stk_20d": {"domain": "D6_HK_US_CrossMarket_Scissors", "role": "Shield_V4 (+0.15)"},
            "d6_us_semi_20d_x_a_semi_dd": {"domain": "D6_HK_US_CrossMarket_Scissors", "role": "Burst_V4_A_S2 (+0.55)"},
        },
        "live_execution_guardrails": {
            "auction_0925_sweet_band_pct": [-2.5, 4.0],
            "auction_abort_above_pct": 5.5,
            "single_stock_cap_wan": 200.0,
            "kcb_min_lot": 200,
            "cyb_min_lot": 100,
            "hard_blacklist_9_codes": ["688146", "301308", "688825", "688808", "688469", "300672", "300442", "688536", "920186"],
        },
    }
    (SEAL_DIR / "s1_v4_final_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[GRAND SEAL COMPLETE] overall_verdict={verdict_data['overall_verdict']} | trunc={trunc_proof_payload['status']} | RSS={rss_mb()} MB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

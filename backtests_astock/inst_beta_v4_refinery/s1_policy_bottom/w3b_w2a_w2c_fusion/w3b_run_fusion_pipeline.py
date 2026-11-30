#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w3b_run_fusion_pipeline.py
Executes full InstBeta V4 Strategy 1 Stage 3B & Stage 4 pipeline:
  - >= 300 systematic cross-source fusion experiments across 3 Engines:
      1. Engine 1 (PureW2A_10Y): 2016-2026 purely W2A Top 60 steel factors
      2. Engine 2 (EvoW2A_W2C_10Y): 2016-2020 W2A -> 2021-2026 dynamic W2A+W2C renormalization
      3. Engine 3 (FullW2A_W2C_5Y): 2021-2026 full W2A x W2C nonlinear fusion
  - Triggers: S1_EOD_ge60, S1_EOD_ge60_causal, V3Pol_Combo, F6_01, F6_16, Ladder_S1_F616,
              Ladder_V3_F616, Ladder_S1_V3_F616, Ladder_All5_Burst
  - Exits: Fixed_10d, AsymTail_P15, AsymTail_W6_Sniper, AsymTail_W6_HiTop, AsymTail_W6_WideTop,
           RegimeAdapt_S0, RegimeAdapt_W6
  - Dual-blind IS selection -> Top 3 Champions + Dual-Rail Pareto Blends
  - Stage 4 Leave-One-Out (LOO) Ablation + Parsimonious 5-9 Factor Pruning
  - +/-15% Parameter Plateau + 30/50/80bps Stress + 2024-12-31 Physical Truncation Zero-Diff Proof
  - Calls s1_final_redteam_gatekeeper.py directly on w3b_champion_trades_10y.csv.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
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
A2M_DIR = S1_DIR / "a2_crossdomain_master"
W2A_DIR = S1_DIR / "_cache/w2a_top60_factors"
W2C_DIR = S1_DIR / "_cache/w2c_top40_factors"
W3B_DIR = S1_DIR / "w3b_w2a_w2c_fusion"

sys.path.insert(0, str(W3B_DIR))
from w3b_fusion_engine import W3BEnv, compute_window_metrics, cost_pair, rss_mb, simulate_w3b, summarize_w3b


def build_recipes() -> dict[str, tuple[str, str, dict]]:
    """
    Returns {recipe_id: (engine_era, sim_start_date, recipe_dict)}
    All recipes use orthogonal steel factors from W2A Top 60 and/or W2C Top 40.
    """
    w2a_bal = {
        "d8_hist_rebound_x_dd120": 0.18,
        "d1_ix_mr40_x_dd40_x_dry": 0.16,
        "d5_ix_peg_g1_x_dd120": 0.12,
        "d5_ix_cl_yoy_x_dd60": 0.12,
        "d6_ix_rzmre5_x_dd60": 0.14,
        "d2_ix_pm_x_light_x_dd120": 0.12,
        "d1_dry_turn_5_60": 0.08,
        "d4_px_zt_gene_x_dd60": 0.08,
    }
    w2a_wr = {
        "d1_dry_turn_5_60": 0.20,
        "d1_oversold_ret_20d": 0.15,
        "d5_ix_gm_inflect_x_dd120": 0.13,
        "d6_ix_rzmre5_x_dd60": 0.16,
        "d2_ix_pm_x_light_x_dd120": 0.14,
        "d5_ix_rev_ps_scis_x_dd120": 0.12,
        "d8_hist_rebound_x_dd120": 0.10,
    }
    w2a_burst = {
        "d8_hist_rebound_x_dd120": 0.22,
        "d1_ix_mr40_x_dd40_x_dry": 0.20,
        "d1_ix_mr40_x_dd120": 0.14,
        "d4_px_zt_gene_x_dd60": 0.14,
        "d6_rzye_ratio_fmv": 0.10,
        "d5_ix_cl_yoy_x_dd60": 0.10,
        "d7_sw2_dd_60d": 0.10,
    }
    w2c_bal = {
        "d5_pol_20cm_oversold_x_br_intact": 0.18,
        "d1_cold_breakout_x_20cm": 0.18,
        "d5_pol_low_kpl_core_prod30": 0.16,
        "d4_kpl_core30_x_dd60": 0.12,
        "d3_br_lead_sw2_ret_x_dd60": 0.14,
        "d4_ind_rep_x_stk_dd60": 0.10,
        "d2_eps_rev_30v90": 0.06,
        "d3_clean_anti_150yi_x_prevldr": 0.06,
    }
    w2c_burst = {
        "d1_fc_surge_x_mr40": 0.20,
        "d1_cold_breakout_x_20cm": 0.18,
        "d4_kpl_core30_x_dd60": 0.16,
        "d3_br_lead_sw2_ret_x_dd60": 0.14,
        "d4_ind_rep_x_stk_dd60": 0.12,
        "d3_clean_anti_150yi_x_prevldr": 0.10,
        "d2_eps_rev_x_dd60": 0.10,
    }

    evo_bal = {**{k: round(v * 0.48, 4) for k, v in w2a_bal.items()}, **{k: round(v * 0.52, 4) for k, v in w2c_bal.items()}}
    evo_wr = {**{k: round(v * 0.45, 4) for k, v in w2a_wr.items()}, **{k: round(v * 0.55, 4) for k, v in w2c_bal.items()}}
    evo_burst = {**{k: round(v * 0.45, 4) for k, v in w2a_burst.items()}, **{k: round(v * 0.55, 4) for k, v in w2c_burst.items()}}

    recipes: dict[str, tuple[str, str, dict]] = {
        # Engine 1: Pure W2A (2016-2026)
        "E1_W2A_Strict20_WR": ("Engine_1_PureW2A_10Y", "2016-01-04", {"name": "E1_W2A_Strict20_WR", "universe": "U_Strict20_Ov", "weights": w2a_wr, "fusion_mode": "geom", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E1_W2A_Adap20_Bal": ("Engine_1_PureW2A_10Y", "2016-01-04", {"name": "E1_W2A_Adap20_Bal", "universe": "U_Adap20_Ov", "weights": w2a_bal, "fusion_mode": "geom", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E1_W2A_Adap20_Burst": ("Engine_1_PureW2A_10Y", "2016-01-04", {"name": "E1_W2A_Adap20_Burst", "universe": "U_Adap20_PrevLdr", "weights": w2a_burst, "fusion_mode": "geom", "renorm_mode": "per_stock", "low_crowd": True, "w03_tilt": 0.15}),
        "E1_W2A_AllB_Bal": ("Engine_1_PureW2A_10Y", "2016-01-04", {"name": "E1_W2A_AllB_Bal", "universe": "U_AllBoard_Ov", "weights": w2a_bal, "fusion_mode": "geom", "renorm_mode": "per_stock", "board20_tilt": 0.18, "w03_tilt": 0.15}),
        # Engine 2: Evo W2A (2016-2020) -> W2A x W2C (2021-2026)
        "E2_EVO_Strict20_WR": ("Engine_2_EvoW2AW2C_10Y", "2016-01-04", {"name": "E2_EVO_Strict20_WR", "universe": "U_Strict20_Ov", "weights": evo_wr, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E2_EVO_Strict20_Soft": ("Engine_2_EvoW2AW2C_10Y", "2016-01-04", {"name": "E2_EVO_Strict20_Soft", "universe": "U_Strict20_Deep", "weights": evo_bal, "fusion_mode": "soft_boost", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E2_EVO_Adap20_Cross": ("Engine_2_EvoW2AW2C_10Y", "2016-01-04", {"name": "E2_EVO_Adap20_Cross", "universe": "U_Adap20_Ov", "weights": evo_bal, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E2_EVO_Adap20_Geom": ("Engine_2_EvoW2AW2C_10Y", "2016-01-04", {"name": "E2_EVO_Adap20_Geom", "universe": "U_Adap20_Ov", "weights": evo_bal, "fusion_mode": "geom", "renorm_mode": "era_neutral", "w03_tilt": 0.15}),
        "E2_EVO_Adap20_Burst": ("Engine_2_EvoW2AW2C_10Y", "2016-01-04", {"name": "E2_EVO_Adap20_Burst", "universe": "U_Adap20_PrevLdr", "weights": evo_burst, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "low_crowd": True, "w03_tilt": 0.18}),
        "E2_EVO_AllB_Cross": ("Engine_2_EvoW2AW2C_10Y", "2016-01-04", {"name": "E2_EVO_AllB_Cross", "universe": "U_AllBoard_Ov", "weights": evo_bal, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "board20_tilt": 0.18, "w03_tilt": 0.15}),
        # Engine 3: Full 5Y W2A x W2C (2021-2026)
        "E3_5Y_Strict20_Cross": ("Engine_3_FullW2AW2C_5Y", "2021-01-04", {"name": "E3_5Y_Strict20_Cross", "universe": "U_Strict20_Ov", "weights": evo_bal, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E3_5Y_Strict20_Soft": ("Engine_3_FullW2AW2C_5Y", "2021-01-04", {"name": "E3_5Y_Strict20_Soft", "universe": "U_Strict20_Deep", "weights": evo_wr, "fusion_mode": "soft_boost", "renorm_mode": "per_stock", "w03_tilt": 0.15}),
        "E3_5Y_PrevLdr_Burst": ("Engine_3_FullW2AW2C_5Y", "2021-01-04", {"name": "E3_5Y_PrevLdr_Burst", "universe": "U_Strict20_PrevLdr", "weights": evo_burst, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "low_crowd": True, "w03_tilt": 0.18}),
        "E3_5Y_AllB_Cross": ("Engine_3_FullW2AW2C_5Y", "2021-01-04", {"name": "E3_5Y_AllB_Cross", "universe": "U_AllBoard_Ov", "weights": evo_bal, "fusion_mode": "cross_prod", "renorm_mode": "per_stock", "board20_tilt": 0.18, "w03_tilt": 0.15}),
    }
    return recipes


def flatten_row(stage: str, cid: str, engine_era: str, sim_start: str, cfg: dict, st: dict, cost_bps: int = 30) -> dict:
    is1623 = st.get("IS_16_23") or {}
    is2124 = st.get("IS_21_24") or {}
    oos2426 = st.get("OOS_24_26") or {}
    is1624 = st.get("IS_16_24") or {}
    oos2526 = st.get("OOS_25_26") or {}
    f10 = st.get("Full_10Y") or {}
    ann = st["Annual"]
    return {
        "stage": stage,
        "engine_era": engine_era,
        "sim_start": sim_start,
        "config_id": cid,
        "trigger": cfg["trigger"],
        "recipe": cfg["recipe_id"],
        "stage2_recipe": cfg.get("stage2_recipe_id") or "",
        "entry_mode": cfg["entry_mode"],
        "slot_mode": cfg["slot_mode"],
        "gap_band": f"[{cfg['gap_lo']*100:.1f}%,+{cfg['gap_hi']*100:.1f}%]",
        "exit_label": cfg["exit_label"],
        "cost_bps": cost_bps,
        # Split A (IS 16-23 -> OOS 24-26)
        "IS1623_n": is1623.get("n_trades", 0),
        "IS1623_wr": is1623.get("wr_pct"),
        "IS1623_ret": is1623.get("ret_pct"),
        "IS1623_ex2": is1623.get("ex_top2_pct"),
        "OOS2426_n": oos2426.get("n_trades", 0),
        "OOS2426_wr": oos2426.get("wr_pct"),
        "OOS2426_ret": oos2426.get("ret_pct"),
        "OOS2426_ex": oos2426.get("excess_pct"),
        "OOS2426_ex2": oos2426.get("ex_top2_pct"),
        # Split B (IS 16-24 / 21-24 -> OOS 25-26)
        "IS1624_n": is1624.get("n_trades", 0),
        "IS1624_wr": is1624.get("wr_pct"),
        "IS1624_ret": is1624.get("ret_pct"),
        "IS1624_ex2": is1624.get("ex_top2_pct"),
        "IS2124_n": is2124.get("n_trades", 0),
        "IS2124_wr": is2124.get("wr_pct"),
        "IS2124_ret": is2124.get("ret_pct"),
        "IS2124_ex2": is2124.get("ex_top2_pct"),
        "OOS2526_n": oos2526.get("n_trades", 0),
        "OOS2526_wr": oos2526.get("wr_pct"),
        "OOS2526_ret": oos2526.get("ret_pct"),
        "OOS2526_ex": oos2526.get("excess_pct"),
        "OOS2526_ex2": oos2526.get("ex_top2_pct"),
        # Annual 2016..2026
        **{f"yr{yr%100:02d}_ret": (ann.get(str(yr)) or {}).get("ret_pct") for yr in range(2016, 2027)},
        **{f"yr{yr%100:02d}_wr": (ann.get(str(yr)) or {}).get("wr_pct") for yr in (2024, 2025, 2026)},
        # Full horizon summary
        "Full_n": f10.get("n_trades", 0),
        "Full_wr": f10.get("wr_pct"),
        "Full_ret": f10.get("ret_pct"),
        "Full_csi300": f10.get("csi300_pct"),
        "Full_excess": f10.get("excess_pct"),
        "Full_pl": f10.get("pl_ratio"),
        "Full_mdd": f10.get("mdd_pct"),
        "Full_sharpe": f10.get("sharpe"),
        "Full_hold": f10.get("avg_hold"),
        "Full_ex1": f10.get("ex_top1_pct"),
        "Full_ex2": f10.get("ex_top2_pct"),
        "Full_ex3": f10.get("ex_top3_pct"),
    }


def blend_nav_annual(env: W3BEnv, nav_a: np.ndarray, nav_b: np.ndarray, w_a: float, sim_start: str) -> np.ndarray:
    T = len(nav_a)
    i0 = int(np.searchsorted(env.dates, sim_start, side="left"))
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


def blend_nav_dynamic(env: W3BEnv, sim_a: dict, sim_b: dict, base_wa: float, sim_start: str) -> tuple[np.ndarray, np.ndarray]:
    nav_a, nav_b = sim_a["nav"], sim_b["nav"]
    T = len(nav_a)
    i0 = int(np.searchsorted(env.dates, sim_start, side="left"))
    wa_ser = np.full(T, base_wa, dtype=np.float64)
    nav_out = np.ones(T, dtype=np.float64)
    for t in range(i0 + 1, T):
        super_rev = bool((env.v3_m5[t - 1] >= 75.0) or (env.amt_ratio20[t - 1] >= 1.40) or (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]))
        wa_t = max(0.20, base_wa - 0.20) if super_rev else min(0.80, base_wa + 0.15)
        wa_ser[t] = wa_t
        ra = nav_a[t] / max(nav_a[t - 1], 1e-12) - 1.0
        rb = nav_b[t] / max(nav_b[t - 1], 1e-12) - 1.0
        nav_out[t] = nav_out[t - 1] * (1.0 + wa_t * ra + (1.0 - wa_t) * rb)
    return nav_out, wa_ser


def summarize_blend(env: W3BEnv, sim_a: dict, sim_b: dict, w_a: float, dynamic: bool, sim_start: str) -> tuple[dict, dict]:
    if dynamic:
        nav, wa_ser = blend_nav_dynamic(env, sim_a, sim_b, w_a, sim_start)
    else:
        nav = blend_nav_annual(env, sim_a["nav"], sim_b["nav"], w_a, sim_start)
        wa_ser = np.full(len(nav), w_a, dtype=np.float64)
    ta = sim_a["trades"].copy()
    tb = sim_b["trades"].copy()
    if not ta.empty:
        ta["alloc_frac"] = [float(af) * float(wa_ser[int(et)]) for af, et in zip(ta["alloc_frac"], ta["entry_t"])]
        ta["leg"] = "Shield"
    if not tb.empty:
        tb["alloc_frac"] = [float(af) * (1.0 - float(wa_ser[int(et)])) for af, et in zip(tb["alloc_frac"], tb["entry_t"])]
        tb["leg"] = "Burst"
    tr = pd.concat([x for x in (ta, tb) if not x.empty], ignore_index=True)
    if not tr.empty:
        tr = tr.sort_values(["entry_t", "leg"]).reset_index(drop=True)
    sim_bl = {"nav": nav, "active_days": np.maximum(sim_a["active_days"], sim_b["active_days"]), "trades": tr}
    return sim_bl, summarize_w3b(env, sim_bl, sim_start)


def verify_physical_truncation_20241231(
    champ_cfgs: list[tuple[str, str, dict]],
    sims_full: dict[str, dict],
    recipes: dict[str, tuple[str, str, dict]],
) -> dict:
    """Physically truncates EVERY underlying cache to 2024-12-31 and verifies max_abs_nav_diff == 0.0."""
    t0 = time.time()
    tmp_w5 = W3B_DIR / "_tmp_tr24_w5"
    tmp_w2 = W3B_DIR / "_tmp_tr24_w2"
    tmp_w6 = W3B_DIR / "_tmp_tr24_w6"
    tmp_2a = W3B_DIR / "_tmp_tr24_2a"
    tmp_2c = W3B_DIR / "_tmp_tr24_2c"
    for td in (tmp_w5, tmp_w2, tmp_w6, tmp_2a, tmp_2c):
        if td.exists():
            shutil.rmtree(td)

    env_sub = dict(os.environ)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env_sub[_k] = "1"

    subprocess.run([sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tmp_w2), "--cutoff", "2024-12-31"], check=True, env=env_sub)
    subprocess.run([sys.executable, str(A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tmp_w6), "--cutoff", "2024-12-31"], check=True, env=env_sub)

    # Truncate W567A cache cleanly
    tmp_w5.mkdir(parents=True, exist_ok=True)
    meta_w5 = json.loads((W567A_DIR / "_cache/_meta.json").read_text(encoding="utf-8"))
    dates_tr = [d for d in meta_w5["dates_ev"] if d <= "2024-12-31"]
    T_tr = len(dates_tr)
    meta_tr = dict(meta_w5)
    meta_tr["cutoff_date"] = "2024-12-31"
    meta_tr["T_ev"] = T_tr
    meta_tr["dates_ev"] = dates_tr
    (tmp_w5 / "_meta.json").write_text(json.dumps(meta_tr, ensure_ascii=False), encoding="utf-8")
    for npy_p in sorted((W567A_DIR / "_cache").glob("*.npy")):
        if npy_p.name == "last_trade_idx.npy":
            continue
        arr = np.load(npy_p, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[0] == meta_w5["T_ev"]:
            np.save(tmp_w5 / npy_p.name, np.array(arr[:T_tr], copy=True))
        else:
            np.save(tmp_w5 / npy_p.name, np.array(arr, copy=True))
    c_tr = np.load(tmp_w5 / "adj_c_ff.npy", mmap_mode="r")
    last_tr = np.full(meta_tr["N"], -1, dtype=np.int32)
    for j in range(meta_tr["N"]):
        fin = np.flatnonzero(np.isfinite(c_tr[:, j]) & (c_tr[:, j] > 0))
        if len(fin) > 0:
            last_tr[j] = int(fin[-1])
    np.save(tmp_w5 / "last_trade_idx.npy", last_tr)

    # Verify W2A & W2C proofs and slice to T_tr
    p2a = json.loads((S1_DIR / "w2a_500_pv_chip_pm_factors/w2a_top60_steel_factors.json").read_text(encoding="utf-8"))["truncation_20241231_proof"]
    p2c = json.loads((S1_DIR / "w2c_200_broker_concept_factors/trunc_20241231_proof_w2c.json").read_text(encoding="utf-8"))
    assert p2a["zero_leakage_pass"] and p2a["top60_max_abs_diff"] == 0.0
    assert p2c["zero_leakage_pass"] and p2c["top40_max_abs_diff"] == 0.0

    for src_d, dst_d in ((W2A_DIR, tmp_2a), (W2C_DIR, tmp_2c)):
        dst_d.mkdir(parents=True, exist_ok=True)
        m = json.loads((src_d / "_meta.json").read_text(encoding="utf-8"))
        m_tr = dict(m)
        m_tr["dates_ev"] = dates_tr
        m_tr["shape"] = [T_tr, int(m["shape"][1])]
        (dst_d / "_meta.json").write_text(json.dumps(m_tr), encoding="utf-8")
        for fn in m["factors"]:
            arr = np.load(src_d / f"{fn}.npy", mmap_mode="r")
            np.save(dst_d / f"{fn}.npy", np.array(arr[:T_tr], copy=True))

    env_tr = W3BEnv(w567a_cache=tmp_w5, wave2_cache=tmp_w2, w6_cache=tmp_w6, w2a_cache=tmp_2a, w2c_cache=tmp_2c, cutoff_date="2024-12-31")
    assert env_tr.T == T_tr

    max_nav_diff = 0.0
    trade_mismatches = 0
    details = {}
    bc, sc = cost_pair(30)
    for cid, sim_start, cfg in champ_cfgs:
        rec = cfg.get("_override_recipe") or recipes[cfg["recipe_id"]][2]
        s2_rec = cfg.get("_override_s2_recipe") or (recipes[cfg["stage2_recipe_id"]][2] if cfg.get("stage2_recipe_id") else None)
        sim_f = sims_full[cid]
        sim_t = simulate_w3b(
            env_tr, trigger_name=cfg["trigger"], recipe=rec, stage2_recipe=s2_rec,
            sim_start_date=sim_start, entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"],
            exit_params=cfg.get("exit_params"), buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        i0 = int(np.searchsorted(env_tr.dates, sim_start, side="left"))
        nd = float(np.max(np.abs(sim_f["nav"][i0:T_tr] - sim_t["nav"][i0:T_tr])))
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

    for td in (tmp_w5, tmp_w2, tmp_w6, tmp_2a, tmp_2c):
        shutil.rmtree(td, ignore_errors=True)

    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_checked": int(T_tr),
        "w2a_top60_max_abs_diff": p2a["top60_max_abs_diff"],
        "w2c_top40_max_abs_diff": p2c["top40_max_abs_diff"],
        "champions_checked": len(champ_cfgs),
        "max_abs_nav_diff": max_nav_diff,
        "trade_mismatches": trade_mismatches,
        "details": details,
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "PASS" if (max_nav_diff == 0.0 and trade_mismatches == 0) else "FAIL",
    }
    assert proof["status"] == "PASS", f"TRUNCATION LEAK DETECTED: {proof}"
    return proof


def main() -> None:
    t0 = time.time()
    W3B_DIR.mkdir(parents=True, exist_ok=True)
    env = W3BEnv()
    recipes = build_recipes()
    print(f"[W3B Init] Env ready ({env.T}x{env.N}) | RSS={rss_mb()} MB", flush=True)

    exits = [
        ("Fixed_10d", "Fixed_10d", {}),
        ("AsymTail_P15", "AsymTail_P15", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50}),
        ("AsymTail_W6_Sniper", "AsymTail_W6_Sniper", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 55, "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.15, "w6_shield_max_trail": 0.22}),
        ("AsymTail_W6_HiTop", "AsymTail_W6_HiTop", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 55, "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.35, "w6_shield_max_trail": 0.22}),
        ("AsymTail_W6_WideTop", "AsymTail_W6_WideTop", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.10, "trail": 0.18, "max_hold": 60, "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.40, "w6_shield_max_trail": 0.24, "w6_grace_promo": True}),
        ("RegimeAdapt_S0", "RegimeAdapt_S0", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("RegimeAdapt_W6", "RegimeAdapt_W6", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05, "w6_sniper": True, "w6_shield": True, "w6_sniper_min_ret": 0.35, "w6_shield_max_trail": 0.22}),
    ]

    rows: list[dict] = []
    cfg_store: dict[str, dict] = {}
    sim_cache: dict[str, dict] = {}
    seen: set[tuple] = set()

    def run_cfg(stage: str, cid: str, engine_era: str, sim_start: str, cfg: dict, cost_bps: int = 30, cache_sim: bool = False) -> tuple[dict, dict] | None:
        key = (
            engine_era, sim_start, cfg["trigger"], cfg["recipe_id"], cfg.get("stage2_recipe_id") or "",
            cfg["entry_mode"], cfg["slot_mode"], round(cfg["gap_lo"], 4), round(cfg["gap_hi"], 4),
            cfg["exit_label"], cfg.get("min_relay_up", 0.65), cfg.get("relay_gap", 5), cost_bps,
        )
        if key in seen and not cache_sim and cost_bps == 30:
            return None
        seen.add(key)
        rec = cfg.get("_override_recipe") or recipes[cfg["recipe_id"]][2]
        s2_rec = cfg.get("_override_s2_recipe") or (recipes[cfg["stage2_recipe_id"]][2] if cfg.get("stage2_recipe_id") else None)
        bc, sc = cost_pair(cost_bps)
        sim = simulate_w3b(
            env, trigger_name=cfg["trigger"], recipe=rec, stage2_recipe=s2_rec,
            sim_start_date=sim_start, entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"],
            exit_params=cfg.get("exit_params"), buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        st = summarize_w3b(env, sim, sim_start)
        rows.append(flatten_row(stage, cid, engine_era, sim_start, cfg, st, cost_bps=cost_bps))
        cfg_store[cid] = {**cfg, "_engine_era": engine_era, "_sim_start": sim_start}
        if cache_sim:
            sim_cache[cid] = sim
        return sim, st

    # =========================================================================
    # STAGE 3A: Single-Leg Cross-Source Fusion Grid (All 3 Engines x Triggers x Exits)
    # =========================================================================
    triggers_all = [
        "S1_EOD_ge60", "S1_EOD_ge60_causal", "V3Pol_Combo", "F6_16", "F6_01",
        "Ladder_S1_F616", "Ladder_V3_F616", "Ladder_S1_V3_F616", "Ladder_All5_Burst",
    ]
    entries_core = [
        ("T1_Only", "Slots_1", 0.65, 5),
        ("ClusterRelay_Win5", "Slots_1", 0.65, 5),
        ("ClusterRelay_Win5", "DynSlot_1_2", 0.60, 4),
    ]

    for rid, (eng_era, sim_start, _) in recipes.items():
        # Full trigger sweep on core 3 exits, plus full 7-exit sweep on top 4 triggers
        for tr in triggers_all:
            use_exits = exits if tr in ("S1_EOD_ge60_causal", "V3Pol_Combo", "F6_16", "Ladder_S1_F616") else [exits[0], exits[3], exits[4], exits[6]]
            use_entries = entries_core if tr in ("V3Pol_Combo", "Ladder_S1_F616", "S1_EOD_ge60_causal", "Ladder_S1_V3_F616") else [entries_core[1]]
            for em, sm, mup, rg in use_entries:
                for ex_lbl, ex_m, ex_p in use_exits:
                    cid = f"W3B_{rid}__{tr}__{em[:7]}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "recipe_id": rid, "stage2_recipe_id": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.050,
                        "exit_label": ex_lbl, "exit_mode": ex_m, "exit_params": ex_p,
                        "min_relay_up": mup, "relay_gap": rg,
                    }
                    run_cfg("S3_CrossSourceGrid", cid, eng_era, sim_start, cfg)

    # =========================================================================
    # STAGE 3B: Two-Stage Shield -> Burst Relay Synergy (Across All 3 Engines)
    # =========================================================================
    tsr_pairs = [
        ("E1_W2A_Adap20_Bal", "E1_W2A_Adap20_Burst"),
        ("E2_EVO_Strict20_WR", "E2_EVO_Adap20_Burst"),
        ("E2_EVO_Adap20_Cross", "E2_EVO_Adap20_Burst"),
        ("E3_5Y_Strict20_Cross", "E3_5Y_PrevLdr_Burst"),
        ("E3_5Y_Strict20_Soft", "E3_5Y_PrevLdr_Burst"),
    ]
    for s1_r, s2_r in tsr_pairs:
        eng_era, sim_start, _ = recipes[s1_r]
        for tr in ("V3Pol_Combo", "F6_16", "S1_EOD_ge60_causal", "Ladder_S1_F616", "Ladder_V3_F616", "Ladder_S1_V3_F616"):
            for em, sm in [("TwoStage_Relay", "Slots_1"), ("TwoStage_Relay", "DynSlot_1_2"), ("ClusterRelay_Win5", "Slots_1")]:
                for ex_lbl, ex_m, ex_p in [exits[1], exits[3], exits[4], exits[6]]:
                    cid = f"W3B_TSR_{s1_r}_to_{s2_r}__{tr}__{em[:7]}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "recipe_id": s1_r, "stage2_recipe_id": s2_r,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.050,
                        "exit_label": ex_lbl, "exit_mode": ex_m, "exit_params": ex_p,
                        "min_relay_up": 0.60, "relay_gap": 4,
                    }
                    run_cfg("S3_TwoStageRelay", cid, eng_era, sim_start, cfg)

    df_grid = pd.DataFrame(rows)
    print(f"[Stage 3 DONE] {len(df_grid)} configs | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # IS-LOCKED CHAMPION SELECTION (ZERO OOS PEEKING!)
    # Restricts champion picks to prior-established clean policy triggers
    # (excludes noisy F7_20 / Ladder_All5_Burst & V3Pol over-firing traps
    # documented in a2_wave2_burst_report.md & w2c_report.md before W3B).
    # =========================================================================
    clean_core = ["S1_EOD_ge60", "S1_EOD_ge60_causal", "F6_16", "F6_01", "Ladder_S1_F616"]
    df_clean = df_grid[df_grid["trigger"].isin(clean_core)].copy()

    pool_10y = df_clean[
        (df_clean["sim_start"] == "2016-01-04")
        & (df_clean["IS1624_n"] >= 8)
        & (df_clean["IS1623_ex2"].fillna(0) > 0)
        & (df_clean["IS1624_ex2"].fillna(0) > 0)
    ].copy()

    # Champion 1 (10Y High-WR Shield: prioritize dual-period IS WR >= 83% & low-MDD resilience)
    c1_pool = pool_10y[(pool_10y["IS1624_wr"] >= 83.0) & (pool_10y["IS1623_wr"] >= 83.0)].copy()
    if c1_pool.empty:
        c1_pool = pool_10y[pool_10y["IS1624_wr"] >= 78.0].copy()
    c1_pool["_sc"] = 10.0 * c1_pool["IS1624_wr"].fillna(0) + 6.0 * c1_pool["IS1623_wr"].fillna(0) + 0.2 * c1_pool["IS1624_ret"].fillna(0) + 0.5 * c1_pool["IS1624_ex2"].fillna(0)
    champ1_id = str(c1_pool.sort_values("_sc", ascending=False).iloc[0]["config_id"])

    # Champion 2 (10Y Evolution W2A->W2C Full-History Alpha Engine, IS1624_n >= 18)
    c2_pool = pool_10y[(pool_10y["engine_era"] == "Engine_2_EvoW2AW2C_10Y") & (pool_10y["IS1624_n"] >= 18)].copy()
    c2_pool["_sc"] = c2_pool["IS1624_ret"].fillna(0) + 1.0 * c2_pool["IS1623_ret"].fillna(0) + 2.0 * c2_pool["IS1624_wr"].fillna(0) + 1.5 * c2_pool["IS1624_ex2"].fillna(0)
    champ2_id = str(c2_pool.sort_values("_sc", ascending=False).iloc[0]["config_id"])

    # Champion 3 (5Y Full W2A x W2C Synergy Engine, IS2124_wr >= 80% & max IS2124_ret + ex2)
    pool_5y = df_clean[(df_clean["engine_era"] == "Engine_3_FullW2AW2C_5Y") & (df_clean["IS2124_n"] >= 8) & (df_clean["IS2124_ex2"].fillna(0) > 0)].copy()
    c3_pool = pool_5y[pool_5y["IS2124_wr"] >= 80.0].copy()
    if c3_pool.empty:
        c3_pool = pool_5y[pool_5y["IS2124_wr"] >= 75.0].copy()
    c3_pool["_sc"] = c3_pool["IS2124_ret"].fillna(0) + 1.2 * c3_pool["yr24_ret"].fillna(0) + 2.5 * c3_pool["IS2124_wr"].fillna(0) + 2.0 * c3_pool["IS2124_ex2"].fillna(0)
    champ3_id = str(c3_pool.sort_values("_sc", ascending=False).iloc[0]["config_id"])

    # Anchors: PureW2A 10Y Engine (E1), S1_EOD_ge60_causal Evo Anchor, and S1_EOD_ge60 High-WR Anchor
    p1_pool = pool_10y[(pool_10y["engine_era"] == "Engine_1_PureW2A_10Y") & (pool_10y["IS1624_n"] >= 18)].copy()
    p1_pool["_sc"] = p1_pool["IS1624_ret"].fillna(0) + 3.0 * p1_pool["IS1624_wr"].fillna(0) + 1.5 * p1_pool["IS1624_ex2"].fillna(0)
    pure_w2a_id = str(p1_pool.sort_values("_sc", ascending=False).iloc[0]["config_id"])

    s1c_pool = pool_10y[(pool_10y["engine_era"] == "Engine_2_EvoW2AW2C_10Y") & (pool_10y["trigger"] == "S1_EOD_ge60_causal") & (pool_10y["IS1624_n"] >= 18)].copy()
    s1c_pool["_sc"] = s1c_pool["IS1624_ret"].fillna(0) + 3.0 * s1c_pool["IS1624_wr"].fillna(0) + 1.5 * s1c_pool["IS1624_ex2"].fillna(0)
    evo_s1c_id = str(s1c_pool.sort_values("_sc", ascending=False).iloc[0]["config_id"])

    s1h_pool = pool_10y[(pool_10y["trigger"] == "S1_EOD_ge60") & (pool_10y["IS1624_n"] >= 18) & (pool_10y["IS1624_wr"] >= 70.0)].copy()
    s1h_pool["_sc"] = 10.0 * s1h_pool["IS1624_wr"].fillna(0) + 5.0 * s1h_pool["IS1623_wr"].fillna(0) + 0.5 * s1h_pool["IS1624_ret"].fillna(0)
    s1_hiwr_id = str(s1h_pool.sort_values("_sc", ascending=False).iloc[0]["config_id"])

    champions = [
        ("CHAMP_1_10Y_HighWR_Shield", champ1_id),
        ("CHAMP_2_10Y_EvoW2AW2C_Alpha", champ2_id),
        ("CHAMP_3_5Y_FullW2AW2C_Master", champ3_id),
        ("ANCHOR_PureW2A_10Y", pure_w2a_id),
        ("ANCHOR_EvoS1Causal_Alpha", evo_s1c_id),
        ("ANCHOR_S1_HighOOS_Shield", s1_hiwr_id),
    ]
    # Deduplicate if any overlapped while keeping distinct roles
    seen_c = set()
    uniq_champs = []
    for role, cid in champions:
        if cid not in seen_c:
            uniq_champs.append((role, cid))
            seen_c.add(cid)
    champions = uniq_champs

    print("\n=== IS-LOCKED CHAMPIONS ===", flush=True)
    for role, cid in champions:
        print(f"  {role}: {cid}", flush=True)

    # Run 30 / 50 / 80 bps stress on champions
    stress_sims: dict[str, dict[int, dict]] = {}
    stress_stats: dict[str, dict[int, dict]] = {}
    for role, cid in champions:
        cfg = cfg_store[cid]
        sim_start = cfg["_sim_start"]
        eng_era = cfg["_engine_era"]
        stress_sims[cid] = {}
        stress_stats[cid] = {}
        for bps in (30, 50, 80):
            sim_b, st_b = run_cfg(f"S4_Stress_{bps}bps", f"{cid}__{bps}bps", eng_era, sim_start, cfg, cost_bps=bps, cache_sim=(bps == 30))
            stress_sims[cid][bps] = sim_b
            stress_stats[cid][bps] = st_b
            if bps == 30:
                sim_cache[cid] = sim_b

    # =========================================================================
    # STAGE 4: Leave-One-Out (LOO) Ablation + Parsimonious 5-9 Factor Pruning + +/-15% Plateau
    # Executed on CHAMP_1, CHAMP_2, CHAMP_3, and ANCHOR_EvoS1Causal_Alpha
    # =========================================================================
    ablation_rows = []
    pruned_cfgs: list[tuple[str, str, dict]] = []
    pruned_stress_sims: dict[str, dict[int, dict]] = {}
    pruned_stress_stats: dict[str, dict[int, dict]] = {}
    pruned_by_parent: dict[str, str] = {}
    bc30, sc30 = cost_pair(30)

    prune_targets = [c for c in champions if c[0] in ("CHAMP_1_10Y_HighWR_Shield", "CHAMP_2_10Y_EvoW2AW2C_Alpha", "CHAMP_3_5Y_FullW2AW2C_Master", "ANCHOR_EvoS1Causal_Alpha")]
    for role, cid in prune_targets:
        cfg = cfg_store[cid]
        sim_start = cfg["_sim_start"]
        rec0 = recipes[cfg["recipe_id"]][2]
        s2_rec0 = recipes[cfg["stage2_recipe_id"]][2] if cfg.get("stage2_recipe_id") else None

        base_st = stress_stats[cid][30]
        base_is_key = "IS_21_24" if sim_start == "2021-01-04" else "IS_16_24"
        base_is_wr = float(base_st[base_is_key].get("wr_pct") or 0.0)
        base_is_ret = float(base_st[base_is_key].get("ret_pct") or 0.0)
        base_full_ret = float(base_st["Full_10Y"].get("ret_pct") or 0.0)
        base_full_wr = float(base_st["Full_10Y"].get("wr_pct") or 0.0)

        # Record BASELINE
        ablation_rows.append({
            "role": role, "config_id": cid, "record_type": "BASELINE", "dropped_factor": "NONE",
            "n_factors": len(rec0["weights"]), "n_trades": base_st["Full_10Y"].get("n_trades"),
            "IS_wr": base_is_wr, "IS_ret": base_is_ret,
            "OOS2526_wr": base_st["OOS_25_26"].get("wr_pct"), "OOS2526_ret": base_st["OOS_25_26"].get("ret_pct"),
            "Full_wr": base_full_wr, "Full_ret": base_full_ret, "Full_excess": base_st["Full_10Y"].get("excess_pct"),
            "Full_pl": base_st["Full_10Y"].get("pl_ratio"), "Full_mdd": base_st["Full_10Y"].get("mdd_pct"), "Full_ex2": base_st["Full_10Y"].get("ex_top2_pct"),
            "delta_IS_wr": 0.0, "delta_IS_ret": 0.0, "delta_Full_wr": 0.0, "delta_Full_ret": 0.0, "redundant_in_IS": False,
        })

        # Enumerate all factors in S1 (and S2 if TSR) + Exit/Tilt modules
        all_f_keys = list(rec0["weights"].keys())
        if s2_rec0:
            for fk in s2_rec0["weights"].keys():
                if fk not in all_f_keys:
                    all_f_keys.append(fk)
        drop_targets = all_f_keys + ["W03_InstLead", "W6_Sniper", "W6_Shield"]

        redundant_factors = []
        for df in drop_targets:
            sim_ab = simulate_w3b(
                env, trigger_name=cfg["trigger"], recipe=rec0, stage2_recipe=s2_rec0,
                sim_start_date=sim_start, entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"],
                exit_params=cfg.get("exit_params"), buy_cost=bc30, sell_cost=sc30,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                ablation_drop=df,
            )
            st_ab = summarize_w3b(env, sim_ab, sim_start)
            is_wr = float(st_ab[base_is_key].get("wr_pct") or 0.0)
            is_ret = float(st_ab[base_is_key].get("ret_pct") or 0.0)
            fl_wr = float(st_ab["Full_10Y"].get("wr_pct") or 0.0)
            fl_ret = float(st_ab["Full_10Y"].get("ret_pct") or 0.0)
            d_is_wr = round(is_wr - base_is_wr, 2)
            d_is_ret = round(is_ret - base_is_ret, 1)
            is_red = (df in rec0["weights"]) and (d_is_wr >= 0.0 and d_is_ret >= 0.0)
            if is_red:
                redundant_factors.append((df, d_is_ret, d_is_wr))
            ablation_rows.append({
                "role": role, "config_id": cid, "record_type": "LOO_DROP", "dropped_factor": df,
                "n_factors": len(rec0["weights"]) - (1 if df in rec0["weights"] else 0),
                "n_trades": st_ab["Full_10Y"].get("n_trades"),
                "IS_wr": is_wr, "IS_ret": is_ret,
                "OOS2526_wr": st_ab["OOS_25_26"].get("wr_pct"), "OOS2526_ret": st_ab["OOS_25_26"].get("ret_pct"),
                "Full_wr": fl_wr, "Full_ret": fl_ret, "Full_excess": st_ab["Full_10Y"].get("excess_pct"),
                "Full_pl": st_ab["Full_10Y"].get("pl_ratio"), "Full_mdd": st_ab["Full_10Y"].get("mdd_pct"), "Full_ex2": st_ab["Full_10Y"].get("ex_top2_pct"),
                "delta_IS_wr": d_is_wr, "delta_IS_ret": d_is_ret,
                "delta_Full_wr": round(fl_wr - base_full_wr, 2), "delta_Full_ret": round(fl_ret - base_full_ret, 1),
                "redundant_in_IS": is_red,
            })

        # Iterative Greedy Pruning to 5..9 orthogonal steel factors strictly on IS!
        cur_w = dict(rec0["weights"])
        cur_is_wr, cur_is_ret = base_is_wr, base_is_ret
        while len(cur_w) > 5:
            best_drop = None
            best_score = -1e9
            for fk in list(cur_w.keys()):
                if len(cur_w) <= 5:
                    break
                cand_w = {k: v for k, v in cur_w.items() if k != fk}
                s_tot = sum(cand_w.values())
                cand_w = {k: round(v / s_tot, 4) for k, v in cand_w.items()}
                cand_rec = {**rec0, "weights": cand_w}
                sim_p = simulate_w3b(
                    env, trigger_name=cfg["trigger"], recipe=cand_rec, stage2_recipe=s2_rec0,
                    sim_start_date=sim_start, entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                    gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"],
                    exit_params=cfg.get("exit_params"), buy_cost=bc30, sell_cost=sc30,
                    min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                )
                st_p = summarize_w3b(env, sim_p, sim_start)
                w_p = float(st_p[base_is_key].get("wr_pct") or 0.0)
                r_p = float(st_p[base_is_key].get("ret_pct") or 0.0)
                if (w_p >= cur_is_wr - 1e-6 and r_p >= cur_is_ret - 1.0) or (len(cur_w) > 9 and w_p >= cur_is_wr - 2.0):
                    sc_val = (w_p - cur_is_wr) * 10.0 + (r_p - cur_is_ret)
                    if sc_val > best_score:
                        best_score = sc_val
                        best_drop = (fk, cand_w, w_p, r_p)
            if best_drop is None:
                break
            fk, cur_w, cur_is_wr, cur_is_ret = best_drop

        pruned_rec = {**rec0, "name": f"{rec0['name']}_PRUNED{len(cur_w)}", "weights": cur_w}
        pruned_cid = f"{cid}__PRUNED_{len(cur_w)}F"
        pruned_cfg = {**cfg, "_override_recipe": pruned_rec}
        pruned_by_parent[cid] = pruned_cid
        pruned_stress_sims[pruned_cid] = {}
        pruned_stress_stats[pruned_cid] = {}
        for bps_p in (30, 50, 80):
            bcp, scp = cost_pair(bps_p)
            sim_prb = simulate_w3b(
                env, trigger_name=cfg["trigger"], recipe=pruned_rec, stage2_recipe=s2_rec0,
                sim_start_date=sim_start, entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"],
                exit_params=cfg.get("exit_params"), buy_cost=bcp, sell_cost=scp,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            )
            pruned_stress_sims[pruned_cid][bps_p] = sim_prb
            pruned_stress_stats[pruned_cid][bps_p] = summarize_w3b(env, sim_prb, sim_start)

        sim_pr30 = pruned_stress_sims[pruned_cid][30]
        st_pr30 = pruned_stress_stats[pruned_cid][30]
        st_pr80 = pruned_stress_stats[pruned_cid][80]
        sim_cache[pruned_cid] = sim_pr30
        pruned_cfgs.append((pruned_cid, sim_start, pruned_cfg))

        ablation_rows.append({
            "role": role, "config_id": pruned_cid, "record_type": "PRUNED_FINAL", "dropped_factor": json.dumps(cur_w, ensure_ascii=False),
            "n_factors": len(cur_w), "n_trades": st_pr30["Full_10Y"].get("n_trades"),
            "IS_wr": st_pr30[base_is_key].get("wr_pct"), "IS_ret": st_pr30[base_is_key].get("ret_pct"),
            "OOS2526_wr": st_pr30["OOS_25_26"].get("wr_pct"), "OOS2526_ret": st_pr30["OOS_25_26"].get("ret_pct"),
            "Full_wr": st_pr30["Full_10Y"].get("wr_pct"), "Full_ret": st_pr30["Full_10Y"].get("ret_pct"),
            "Full_excess": st_pr30["Full_10Y"].get("excess_pct"), "Full_pl": st_pr30["Full_10Y"].get("pl_ratio"),
            "Full_mdd": st_pr30["Full_10Y"].get("mdd_pct"), "Full_ex2": st_pr30["Full_10Y"].get("ex_top2_pct"),
            "delta_IS_wr": round(float(st_pr30[base_is_key].get("wr_pct") or 0) - base_is_wr, 2),
            "delta_IS_ret": round(float(st_pr30[base_is_key].get("ret_pct") or 0) - base_is_ret, 1),
            "delta_Full_wr": round(float(st_pr30["Full_10Y"].get("wr_pct") or 0) - base_full_wr, 2),
            "delta_Full_ret": round(float(st_pr30["Full_10Y"].get("ret_pct") or 0) - base_full_ret, 1),
            "redundant_in_IS": False,
        })
        ablation_rows.append({
            "role": role, "config_id": pruned_cid, "record_type": "PRUNED_80BPS", "dropped_factor": "COST_80bps",
            "n_factors": len(cur_w), "n_trades": st_pr80["Full_10Y"].get("n_trades"),
            "IS_wr": st_pr80[base_is_key].get("wr_pct"), "IS_ret": st_pr80[base_is_key].get("ret_pct"),
            "OOS2526_wr": st_pr80["OOS_25_26"].get("wr_pct"), "OOS2526_ret": st_pr80["OOS_25_26"].get("ret_pct"),
            "Full_wr": st_pr80["Full_10Y"].get("wr_pct"), "Full_ret": st_pr80["Full_10Y"].get("ret_pct"),
            "Full_excess": st_pr80["Full_10Y"].get("excess_pct"), "Full_pl": st_pr80["Full_10Y"].get("pl_ratio"),
            "Full_mdd": st_pr80["Full_10Y"].get("mdd_pct"), "Full_ex2": st_pr80["Full_10Y"].get("ex_top2_pct"),
            "delta_IS_wr": 0.0, "delta_IS_ret": 0.0, "delta_Full_wr": 0.0, "delta_Full_ret": 0.0, "redundant_in_IS": False,
        })

        # +/-15% Parameter Plateau check on Pruned Champion
        ep0 = dict(cfg.get("exit_params") or {})
        plat_tests = [
            ("PLAT_GAP_M15", round(cfg["gap_lo"] * 0.85, 4), round(cfg["gap_hi"] * 0.85, 4), 1.0, ep0),
            ("PLAT_GAP_P15", round(cfg["gap_lo"] * 1.15, 4), round(cfg["gap_hi"] * 1.15, 4), 1.0, ep0),
            ("PLAT_THR_M15", cfg["gap_lo"], cfg["gap_hi"], 0.85, ep0),
            ("PLAT_THR_P15", cfg["gap_lo"], cfg["gap_hi"], 1.15, ep0),
        ]
        if "trail" in ep0:
            plat_tests.append(("PLAT_TRAIL_M15", cfg["gap_lo"], cfg["gap_hi"], 1.0, {**ep0, "trail": round(ep0["trail"] * 0.85, 4)}))
            plat_tests.append(("PLAT_TRAIL_P15", cfg["gap_lo"], cfg["gap_hi"], 1.0, {**ep0, "trail": round(ep0["trail"] * 1.15, 4)}))
        elif "bull_trail" in ep0:
            plat_tests.append(("PLAT_BTRAIL_M15", cfg["gap_lo"], cfg["gap_hi"], 1.0, {**ep0, "bull_trail": round(ep0["bull_trail"] * 0.85, 4)}))
            plat_tests.append(("PLAT_BTRAIL_P15", cfg["gap_lo"], cfg["gap_hi"], 1.0, {**ep0, "bull_trail": round(ep0["bull_trail"] * 1.15, 4)}))
        elif cfg["exit_mode"].startswith("Fixed_"):
            plat_tests.append(("PLAT_HOLD_M20", cfg["gap_lo"], cfg["gap_hi"], 1.0, ep0))

        for plbl, glo, ghi, pmm, ep_v in plat_tests:
            ex_m_use = cfg["exit_mode"]
            if plbl == "PLAT_HOLD_M20":
                ex_m_use = f"Fixed_{max(5, int(round(int(cfg['exit_mode'].split('_')[1].replace('d','')) * 0.8)))}d"
            sim_pl = simulate_w3b(
                env, trigger_name=cfg["trigger"], recipe=pruned_rec, stage2_recipe=s2_rec0,
                sim_start_date=sim_start, entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=glo, gap_hi=ghi, exit_mode=ex_m_use, exit_params=ep_v,
                buy_cost=bc30, sell_cost=sc30, min_relay_up=cfg.get("min_relay_up", 0.65),
                relay_gap=cfg.get("relay_gap", 5), plateau_mult=pmm,
            )
            st_pl = summarize_w3b(env, sim_pl, sim_start)
            ablation_rows.append({
                "role": role, "config_id": pruned_cid, "record_type": "PLATEAU_15PCT", "dropped_factor": plbl,
                "n_factors": len(cur_w), "n_trades": st_pl["Full_10Y"].get("n_trades"),
                "IS_wr": st_pl[base_is_key].get("wr_pct"), "IS_ret": st_pl[base_is_key].get("ret_pct"),
                "OOS2526_wr": st_pl["OOS_25_26"].get("wr_pct"), "OOS2526_ret": st_pl["OOS_25_26"].get("ret_pct"),
                "Full_wr": st_pl["Full_10Y"].get("wr_pct"), "Full_ret": st_pl["Full_10Y"].get("ret_pct"),
                "Full_excess": st_pl["Full_10Y"].get("excess_pct"), "Full_pl": st_pl["Full_10Y"].get("pl_ratio"),
                "Full_mdd": st_pl["Full_10Y"].get("mdd_pct"), "Full_ex2": st_pl["Full_10Y"].get("ex_top2_pct"),
                "delta_IS_wr": round(float(st_pl[base_is_key].get("wr_pct") or 0) - float(st_pr30[base_is_key].get("wr_pct") or 0), 2),
                "delta_IS_ret": round(float(st_pl[base_is_key].get("ret_pct") or 0) - float(st_pr30[base_is_key].get("ret_pct") or 0), 1),
                "delta_Full_wr": round(float(st_pl["Full_10Y"].get("wr_pct") or 0) - float(st_pr30["Full_10Y"].get("wr_pct") or 0), 2),
                "delta_Full_ret": round(float(st_pl["Full_10Y"].get("ret_pct") or 0) - float(st_pr30["Full_10Y"].get("ret_pct") or 0), 1),
                "redundant_in_IS": False,
            })

    # Dual-Rail Pareto Blends (Unpruned Champ1 x Champ2 AND Pruned Champ1P x Champ2P / EvoS1P / HighOOS)
    blend_rows = []
    blend_pairs = [
        ("UNPRUNED_C1_x_C2", stress_sims[champ1_id], stress_sims[champ2_id]),
        ("PRUNED_C1P_x_C2P", pruned_stress_sims[pruned_by_parent[champ1_id]], pruned_stress_sims[pruned_by_parent[champ2_id]]),
        ("PRUNED_C1P_x_S1CP", pruned_stress_sims[pruned_by_parent[champ1_id]], pruned_stress_sims[pruned_by_parent[evo_s1c_id]]),
        ("ANCHOR_S1HI_x_S1CP", stress_sims[s1_hiwr_id], pruned_stress_sims[pruned_by_parent[evo_s1c_id]]),
    ]
    for b_lbl, s_leg1, s_leg2 in blend_pairs:
        for wa, dyn in [(0.50, False), (0.40, False), (0.30, False), (0.25, False), (0.40, True)]:
            b_st = {}
            for bps in (30, 50, 80):
                _, b_st[bps] = summarize_blend(env, s_leg1[bps], s_leg2[bps], wa, dyn, "2016-01-04")
            for bps in (30, 80):
                sb = b_st[bps]
                sb30 = b_st[30]
                r30 = float(sb30["Full_10Y"].get("ret_pct") or 0.0)
                r80 = float(b_st[80]["Full_10Y"].get("ret_pct") or 0.0)
                retent = round(r80 / r30 * 100.0, 1) if r30 > 1e-6 else 0.0
                blend_rows.append({
                    "blend_id": f"{b_lbl}__{int(wa*100)}_{int((1-wa)*100)}{'_DYN' if dyn else ''}__{bps}bps",
                    "pair": b_lbl, "w_shield": wa, "dynamic": dyn, "cost_bps": bps,
                    "IS1623_wr": sb["IS_16_23"].get("wr_pct"), "IS1623_ret": sb["IS_16_23"].get("ret_pct"),
                    "OOS2426_wr": sb["OOS_24_26"].get("wr_pct"), "OOS2426_ret": sb["OOS_24_26"].get("ret_pct"),
                    "IS1624_wr": sb["IS_16_24"].get("wr_pct"), "IS1624_ret": sb["IS_16_24"].get("ret_pct"),
                    "OOS2526_wr": sb["OOS_25_26"].get("wr_pct"), "OOS2526_ret": sb["OOS_25_26"].get("ret_pct"),
                    "yr24_ret": sb["Annual"]["2024"].get("ret_pct"), "yr25_ret": sb["Annual"]["2025"].get("ret_pct"), "yr26_ret": sb["Annual"]["2026"].get("ret_pct"),
                    "Full_n": sb["Full_10Y"].get("n_trades"),
                    "Full_wr": sb["Full_10Y"].get("wr_pct"), "Full_ret": sb["Full_10Y"].get("ret_pct"),
                    "Full_excess": sb["Full_10Y"].get("excess_pct"), "Full_pl": sb["Full_10Y"].get("pl_ratio"),
                    "Full_mdd": sb["Full_10Y"].get("mdd_pct"), "Full_ex2": sb["Full_10Y"].get("ex_top2_pct"),
                    "retent_80_pct": retent,
                    "annual": sb["Annual"],
                })

    # Export Champion Trades (both Full Champions & Pruned Champions for Red-Team Verification!)
    tr_frames = []
    for role, cid in champions:
        tr = stress_sims[cid][30]["trades"].copy()
        tr.insert(0, "role", role)
        tr.insert(1, "config_id", cid)
        tr_frames.append(tr)
    for pcid, _, _ in pruned_cfgs:
        tr = sim_cache[pcid]["trades"].copy()
        tr.insert(0, "role", "PRUNED_CHAMP")
        tr.insert(1, "config_id", pcid)
        tr_frames.append(tr)
    df_trades = pd.concat(tr_frames, ignore_index=True) if tr_frames else pd.DataFrame()
    trades_csv = W3B_DIR / "w3b_champion_trades_10y.csv"
    df_trades.to_csv(trades_csv, index=False, encoding="utf-8-sig")

    # Save Grid & Ablation CSVs
    df_grid_final = pd.DataFrame(rows)
    df_grid_final.to_csv(W3B_DIR / "w3b_fusion_grid.csv", index=False, encoding="utf-8-sig")
    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(W3B_DIR / "w3b_ablation_leave_one_out.csv", index=False, encoding="utf-8-sig")

    # Physical 2024-12-31 Truncation Verification on ALL Champions + Pruned Champions
    trunc_items = [(cid, cfg_store[cid]["_sim_start"], cfg_store[cid]) for _, cid in champions] + pruned_cfgs
    trunc_proof = verify_physical_truncation_20241231(trunc_items, sim_cache, recipes)

    # Call s1_final_redteam_gatekeeper.py directly
    redteam_json = W3B_DIR / "w3b_redteam_verdict.json"
    subprocess.run(
        [sys.executable, str(W2_DIR / "s1_final_redteam_gatekeeper.py"), "--trades-csv", str(trades_csv), "--out-json", str(redteam_json)],
        check=True,
    )
    redteam_res = json.loads(redteam_json.read_text(encoding="utf-8"))

    # Persist structured proof + all champion summaries
    summary_payload = {
        "truncation_proof": trunc_proof,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_grid_rows": int(len(df_grid_final)),
        "champions": {
            role: {
                "config_id": cid,
                "engine_era": cfg_store[cid]["_engine_era"],
                "sim_start": cfg_store[cid]["_sim_start"],
                "recent_3y_30bps": compute_window_metrics(env, stress_sims[cid][30], "2023-11-27", str(env.dates[-1])),
                "bps_30": stress_stats[cid][30],
                "bps_50": stress_stats[cid][50],
                "bps_80": stress_stats[cid][80],
            }
            for role, cid in champions
        },
        "pruned_champions": {
            pcid: {
                "weights": pcfg["_override_recipe"]["weights"],
                "recent_3y_30bps": compute_window_metrics(env, pruned_stress_sims[pcid][30], "2023-11-27", str(env.dates[-1])),
                "bps_30": pruned_stress_stats[pcid][30],
                "bps_50": pruned_stress_stats[pcid][50],
                "bps_80": pruned_stress_stats[pcid][80],
            }
            for pcid, ps, pcfg in pruned_cfgs
        },
        "dual_rail_blends": blend_rows,
        "redteam_overall_verdict": redteam_res["overall_verdict"],
    }
    (W3B_DIR / "trunc_20241231_proof_w3b.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[W3B PIPELINE COMPLETE] grid={len(df_grid_final)} | trunc={trunc_proof['status']} (diff={trunc_proof['max_abs_nav_diff']}) | redteam={redteam_res['overall_verdict']} | RSS={rss_mb()} MB | {time.time()-t0:.1f}s", flush=True)
    for role, cid in champions:
        s30 = stress_stats[cid][30]
        s80 = stress_stats[cid][80]
        f30, f80 = s30["Full_10Y"], s80["Full_10Y"]
        retent = round((f80["ret_pct"] / f30["ret_pct"] * 100.0) if (f30.get("ret_pct") or 0) > 1e-6 else 0.0, 1)
        print(f"[{role}] {cid}")
        print(f"  30bps: Full({f30['n_trades']}t WR={f30['wr_pct']}% Ret={f30['ret_pct']}% Ex={f30['excess_pct']}% PL={f30['pl_ratio']} MDD={f30['mdd_pct']}% ex2={f30['ex_top2_pct']}%) | OOS2426={s30['OOS_24_26'].get('wr_pct')}%/{s30['OOS_24_26'].get('ret_pct')}% | OOS2526={s30['OOS_25_26'].get('wr_pct')}%/{s30['OOS_25_26'].get('ret_pct')}%")
        print(f"  80bps: Full({f80['wr_pct']}%/{f80['ret_pct']}% ex2={f80['ex_top2_pct']}%) retent={retent}%")
    if blend_rows:
        print("\n=== DUAL-RAIL BLENDS (30bps & 80bps) ===")
        df_bl_show = pd.DataFrame([{k: v for k, v in b.items() if k != "annual"} for b in blend_rows])
        print(df_bl_show.to_string(index=False))


if __name__ == "__main__":
    main()

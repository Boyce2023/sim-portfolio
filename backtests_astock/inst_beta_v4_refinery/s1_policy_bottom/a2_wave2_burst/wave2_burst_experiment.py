#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
wave2_burst_experiment.py
S1_A2_Wave2Burst_And_FactorPrep integrated experiment:
  1. Hard liquidity floor `amt20 >= 2.0 亿` across ALL configs.
  2. Injects strictly causal W0-3 3-layer `_t1` (`inst_lead_minus_retail_lag_3layer_t1`,
     `broker_first_cov_share_t1`, `broker_report_share_z_60d_t1`), W0-1 first/cold coverage,
     W0-2 KPL hot/new concept + MAINOP purity, and Wave 4/5 hard vetoes.
  3. Tests Purified `UA2_Relay` / `UA3_Relay`, W2A+W2C AlphaCombo, Multi-Wave Ladder Triggers,
     `AsymTail_D10_P15_F8_T15`, and Dual-Rail Blends (50/50, 40/60, 30/70, Signal-Strength Dynamic).
  4. Strict Dual-Split Reporting (Split A: IS 16-23 -> OOS 24-26; Split B: IS 16-24 -> OOS 25-26)
     + 2024/2025/2026 annuals + 30/50/80bps + ex_top1/2/3 + ±18% plateau `plat` + 2024-12-31 trunc proof.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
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

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(W2_DIR))
from w567a_sim_engine import compute_metrics
from wave2_burst_engine import Wave2Env, rss_mb, simulate_wave2, summarize_wave2


def _cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


def impact_bps(order_wan: float, day_amt_yi: float, open_share: float = 0.08) -> float:
    if day_amt_yi <= 0 or not np.isfinite(day_amt_yi):
        return 999.0
    open_wan = day_amt_yi * 10000.0 * open_share
    part = order_wan / max(open_wan, 1.0)
    return float(min(1000.0, 5.0 + 150.0 * np.sqrt(part) + 250.0 * part))


def flatten_row(stage: str, cfg_id: str, cfg: dict, st: dict, cost_bps: int = 30) -> dict:
    is1623 = st["IS_16_23"]
    is2123 = st["IS_21_23"]
    oos2426 = st["OOS_24_26"]
    is1624 = st["IS_16_24"]
    oos2526 = st["OOS_25_26"]
    f10 = st["Full_10Y"]
    ann = st["Annual"]
    y24, y25, y26 = ann["2024"], ann["2025"], ann["2026"]

    return {
        "stage": stage,
        "config_id": cfg_id,
        "trigger": cfg["trigger"],
        "archetype": cfg["archetype"],
        "stage2_archetype": cfg.get("stage2_archetype") or "",
        "entry_mode": cfg["entry_mode"],
        "slot_mode": cfg["slot_mode"],
        "gap_band": f"[{cfg['gap_lo']*100:.1f}%,+{cfg['gap_hi']*100:.1f}%]",
        "exit_mode": cfg["exit_mode"],
        "exit_params_json": json.dumps(cfg.get("exit_params", {}), ensure_ascii=False, sort_keys=True),
        "min_relay_up": cfg.get("min_relay_up", 0.65),
        "relay_gap": cfg.get("relay_gap", 5),
        "cost_bps": cost_bps,
        # Split A: IS 2016-2023 -> OOS 2024-2026
        "IS1623_n": is1623.get("n_trades", 0),
        "IS1623_wr": is1623.get("wr_pct"),
        "IS1623_ret": is1623.get("ret_pct"),
        "IS1623_ex": is1623.get("excess_pct"),
        "IS1623_pl": is1623.get("pl_ratio"),
        "IS1623_mdd": is1623.get("mdd_pct"),
        "IS1623_ex2": is1623.get("ex_top2_pct"),
        "IS2123_n": is2123.get("n_trades", 0),
        "IS2123_wr": is2123.get("wr_pct"),
        "IS2123_ret": is2123.get("ret_pct"),
        "OOS2426_n": oos2426.get("n_trades", 0),
        "OOS2426_wr": oos2426.get("wr_pct"),
        "OOS2426_ret": oos2426.get("ret_pct"),
        "OOS2426_ex": oos2426.get("excess_pct"),
        "OOS2426_pl": oos2426.get("pl_ratio"),
        "OOS2426_mdd": oos2426.get("mdd_pct"),
        "OOS2426_ex2": oos2426.get("ex_top2_pct"),
        # Split B: IS 2016-2024 -> OOS 2025-2026
        "IS1624_n": is1624.get("n_trades", 0),
        "IS1624_wr": is1624.get("wr_pct"),
        "IS1624_ret": is1624.get("ret_pct"),
        "IS1624_ex": is1624.get("excess_pct"),
        "IS1624_mdd": is1624.get("mdd_pct"),
        "IS1624_ex2": is1624.get("ex_top2_pct"),
        "OOS2526_n": oos2526.get("n_trades", 0),
        "OOS2526_wr": oos2526.get("wr_pct"),
        "OOS2526_ret": oos2526.get("ret_pct"),
        "OOS2526_ex": oos2526.get("excess_pct"),
        "OOS2526_ex2": oos2526.get("ex_top2_pct"),
        # Annual 2024 / 2025 / 2026
        "yr24_n": y24.get("n_trades", 0), "yr24_wr": y24.get("wr_pct"), "yr24_ret": y24.get("ret_pct"), "yr24_ex": y24.get("excess_pct"), "yr24_ex2": y24.get("ex_top2_pct"),
        "yr25_n": y25.get("n_trades", 0), "yr25_wr": y25.get("wr_pct"), "yr25_ret": y25.get("ret_pct"), "yr25_ex": y25.get("excess_pct"),
        "yr26_n": y26.get("n_trades", 0), "yr26_wr": y26.get("wr_pct"), "yr26_ret": y26.get("ret_pct"), "yr26_ex": y26.get("excess_pct"),
        # Full 10Y
        "Full10Y_n": f10.get("n_trades", 0),
        "Full10Y_wr": f10.get("wr_pct"),
        "Full10Y_ret": f10.get("ret_pct"),
        "Full10Y_ex": f10.get("excess_pct"),
        "Full10Y_mean": f10.get("mean_pct"),
        "Full10Y_pl": f10.get("pl_ratio"),
        "Full10Y_mdd": f10.get("mdd_pct"),
        "Full10Y_sharpe": f10.get("sharpe"),
        "Full10Y_hold": f10.get("avg_hold"),
        "Full10Y_ex2": f10.get("ex_top2_pct"),
    }


def blend_nav_annual(env: Wave2Env, nav_a: np.ndarray, nav_b: np.ndarray, w_a: float) -> np.ndarray:
    T = len(nav_a)
    nav_out = np.empty(T, dtype=np.float64)
    years = np.array([d[:4] for d in env.dates])
    val_a = w_a
    val_b = 1.0 - w_a
    prev_a = 1.0
    prev_b = 1.0
    for t in range(T):
        if t > 0 and years[t] != years[t - 1]:
            tot = val_a + val_b
            val_a = tot * w_a
            val_b = tot * (1.0 - w_a)
        ra = nav_a[t] / max(prev_a, 1e-12) - 1.0
        rb = nav_b[t] / max(prev_b, 1e-12) - 1.0
        val_a *= (1.0 + ra)
        val_b *= (1.0 + rb)
        nav_out[t] = val_a + val_b
        prev_a = nav_a[t]
        prev_b = nav_b[t]
    return nav_out


def blend_nav_dynamic(env: Wave2Env, sim_a: dict, sim_b: dict, base_wa: float = 0.50) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal signal-strength & inverse-vol dynamic dual-rail allocation:
    Default base_wa on Shield (A) / (1-base_wa) on Burst (B), updated at each trading day t-1 close
    for day t return:
      - When market is in super-reversal (`v3_m5 >= 75` or `amt_ratio20 >= 1.40` or `csi300_gt_ma60 & chinext_gt_ma20`),
        tilt +20pp toward Burst leg B (if B is active or about to trigger);
      - In bear / cold regimes without super-reversal, tilt +15pp toward Shield leg A.
    """
    nav_a, nav_b = sim_a["nav"], sim_b["nav"]
    T = len(nav_a)
    w_a_series = np.full(T, base_wa, dtype=np.float64)
    nav_out = np.ones(T, dtype=np.float64)
    for t in range(1, T):
        super_rev = bool((env.v3_m5[t - 1] >= 75.0) or (env.amt_ratio20[t - 1] >= 1.40) or (env.csi300_gt_ma60[t - 1] and env.chinext_gt_ma20[t - 1]))
        if super_rev:
            wa_t = max(0.20, base_wa - 0.20)
        else:
            wa_t = min(0.80, base_wa + 0.15)
        w_a_series[t] = wa_t
        ra = nav_a[t] / max(nav_a[t - 1], 1e-12) - 1.0
        rb = nav_b[t] / max(nav_b[t - 1], 1e-12) - 1.0
        nav_out[t] = nav_out[t - 1] * (1.0 + wa_t * ra + (1.0 - wa_t) * rb)
    return nav_out, w_a_series


def summarize_blend(env: Wave2Env, sim_a: dict, sim_b: dict, w_a: float, dynamic: bool = False) -> dict:
    if dynamic:
        nav, wa_ser = blend_nav_dynamic(env, sim_a, sim_b, base_wa=w_a)
    else:
        nav = blend_nav_annual(env, sim_a["nav"], sim_b["nav"], w_a)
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
    ad = np.maximum(sim_a["active_days"], sim_b["active_days"])
    sim_bl = {"nav": nav, "active_days": ad, "trades": tr}
    out = {}
    for k, d0, d1 in [
        ("IS_16_23", "2016-01-04", "2023-12-31"),
        ("OOS_24_26", "2024-01-02", "2026-11-26"),
        ("IS_16_24", "2016-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-02", "2026-11-26"),
        ("yr24", "2024-01-02", "2024-12-31"),
        ("yr25", "2025-01-02", "2025-12-31"),
        ("yr26", "2026-01-05", "2026-11-26"),
        ("Full_10Y", "2016-01-04", "2026-11-26"),
    ]:
        out[k] = compute_metrics(env, sim_bl, d0, d1)
    return out


def compute_ex_topk(sim: dict, d_start: str, d_end: str, dates: np.ndarray, k: int) -> float:
    mask = (dates >= d_start) & (dates <= d_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return 0.0
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    end_ret_fac = float(nav[i1] / max(base_nav, 1e-12))
    tr = sim["trades"]
    if tr.empty:
        return round((end_ret_fac - 1.0) * 100.0, 1)
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)]
    if len(tr_e) <= k:
        return 0.0
    for _, row_t in tr_e.sort_values("ret", ascending=False).head(k).iterrows():
        af = float(row_t.get("alloc_frac", 0.5))
        end_ret_fac /= max(0.05, 1.0 + af * float(row_t["ret"]))
    return round((end_ret_fac - 1.0) * 100.0, 1)


def main() -> None:
    t0 = time.time()
    env = Wave2Env(W567A_DIR / "_cache", W2_DIR / "wave2_cache")

    rows: list[dict] = []
    seen_keys: set[tuple] = set()
    cfg_store: dict[str, dict] = {}

    def add_run(stage: str, cfg_id: str, cfg: dict, cost_bps: int = 30, dedup: bool = True) -> tuple[dict, dict] | None:
        key = (
            cfg["trigger"], cfg["archetype"], cfg.get("stage2_archetype") or "",
            cfg["entry_mode"], cfg["slot_mode"], round(cfg["gap_lo"], 4), round(cfg["gap_hi"], 4),
            cfg["exit_mode"], json.dumps(cfg.get("exit_params", {}), sort_keys=True),
            cfg.get("min_relay_up", 0.65), cfg.get("relay_gap", 5),
            bool(cfg.get("use_ind_overheat_exit", True)), cost_bps,
        )
        if dedup and key in seen_keys:
            return None
        seen_keys.add(key)
        bc, sc = _cost_pair(cost_bps)
        sim = simulate_wave2(
            env,
            trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            use_ind_overheat_exit=bool(cfg.get("use_ind_overheat_exit", True)),
        )
        st = summarize_wave2(env, sim)
        rows.append(flatten_row(stage, cfg_id, cfg, st, cost_bps=cost_bps))
        cfg_store[cfg_id] = cfg
        return sim, st

    exits = [
        ("Fixed_10d", "Fixed_10d", {}),
        ("Fixed_20d", "Fixed_20d", {}),
        ("RegAd_B7_W15_M30", "RegimeAdapt_S0", {"dynamic_regime": True, "bear_mode": "Fixed_7d", "bear_sl": 0.12, "bull_trail": 0.15, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("RegAd_B10_W18_M30", "RegimeAdapt_S1", {"dynamic_regime": True, "bear_mode": "Fixed_10d", "bear_sl": 0.12, "bull_trail": 0.18, "bull_ma": "MA30", "bull_ma_conf": 2, "bull_sl": 0.15, "bull_be": -0.05}),
        ("AsymTail_D10_P12_F8_T15", "AsymTail_2", {"chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2}),
        ("AsymTail_D10_P15_F8_T15", "AsymTail_P15", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": False}),
        ("AsymTail_D10_P15_F8_T15_Heat", "AsymTail_5", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": True}),
        ("AsymTail_D10_P15_F10_T18", "AsymTail_W18", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.10, "trail": 0.18, "max_hold": 60, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": True}),
    ]

    # =========================================================================
    # STAGE 1: Orthogonal Upgrade Ablation (all amt20 >= 2.0 亿)
    # =========================================================================
    s1_triggers = ["V3Pol_Combo", "F6_16", "F6_01", "F7_20", "GT10", "S1_EOD_ge60", "S1_EOD_ge60_causal"]
    s1_archetypes = [
        "D20_2yi_Base",
        "D20_NoTox_2yi",
        "D20_W03_Shield",
        "UA2_Relay_W03_T1",
        "UA2_Strict20_W03",
        "UA2_W03_HighBeta",
        "UA2_AllBoard_W03_T1",
        "UA3_Relay_W03_T1",
        "UX1_W2AC_AlphaCombo",
        "UX2_Purified_Burst20",
        "UX3_W03_StrictGate",
        "UB1_BrokerConcept_2yi",
        "UB3_CleanOversold_2yi",
    ]
    s1_entries = [
        ("T1_Only", "Slots_2", 0.65, 5),
        ("T1_Only", "Slots_1", 0.65, 5),
        ("ClusterRelay_Win5", "DynSlot_1_2", 0.65, 5),
        ("ClusterRelay_Win5", "Slots_1", 0.60, 4),
    ]
    s1_exits = [exits[0], exits[2], exits[5], exits[6]]  # Fixed_10d, RegAd_B7, AsymTail_P15, AsymTail_P15_Heat

    for tr in s1_triggers:
        for arch in s1_archetypes:
            for em, sm, mup, rg in s1_entries:
                for ex_lbl, ex_m, ex_p in s1_exits:
                    cid = f"W2_{tr}__{arch}__{em}_{sm}_u{int(mup*100)}g{rg}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": arch, "stage2_archetype": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": mup, "relay_gap": rg,
                        "use_ind_overheat_exit": True,
                    }
                    add_run("S1_OrthogonalUpgrade", cid, cfg)

    print(f"[Stage 1 DONE] {len(rows)} configs | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # =========================================================================
    # STAGE 2: Multi-Wave Golden Ladders + Two-Stage Purified Burst Relay
    # =========================================================================
    ladder_triggers = [
        "V3Pol_Combo", "F6_16", "F6_01", "F7_20", "S1_EOD_ge60_causal",
        "Ladder_V3_F616", "Ladder_V3_F601", "Ladder_V3_F720",
        "Ladder_V3_F616_F720", "Ladder_V3_F601_F720",
        "Ladder_S1_F616", "Ladder_S1_V3_F616", "Ladder_F616_GT10",
        "Ladder_All4_Gold", "Ladder_All5_Burst",
    ]
    ladder_archs = [
        "D20_NoTox_2yi",
        "D20_W03_Shield",
        "UA2_Relay_W03_T1",
        "UA2_Strict20_W03",
        "UA2_W03_HighBeta",
        "UA3_Relay_W03_T1",
        "UX1_W2AC_AlphaCombo",
        "UX2_Purified_Burst20",
        "UX3_W03_StrictGate",
    ]
    for tr in ladder_triggers:
        for arch in ladder_archs:
            for em, sm, mup, rg in [
                ("ClusterRelay_Win5", "DynSlot_1_2", 0.65, 5),
                ("ClusterRelay_Win5", "Slots_1", 0.65, 5),
                ("ClusterRelay_Win5", "Slots_1", 0.60, 4),
                ("T1_Only", "Slots_1", 0.65, 5),
                ("T1_Only", "Slots_2", 0.65, 5),
            ]:
                for ex_lbl, ex_m, ex_p in exits:  # full exit suite incl. Fixed_10d + RegAd + AsymTail
                    cid = f"LAD_{tr}__{arch}__{em}_{sm}_u{int(mup*100)}g{rg}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": arch, "stage2_archetype": None,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": mup, "relay_gap": rg,
                        "use_ind_overheat_exit": True,
                    }
                    add_run("S2_LadderAndAsymTail", cid, cfg)

    # Two-stage rotation (Oversold Shield -> W0-3 Purified Burst)
    for tr in ("F6_16", "V3Pol_Combo", "Ladder_V3_F616", "Ladder_V3_F616_F720", "Ladder_S1_F616", "Ladder_All4_Gold", "Ladder_All5_Burst"):
        for s1_a, s2_a in [
            ("D20_NoTox_2yi", "UA2_Relay_W03_T1"),
            ("D20_NoTox_2yi", "UA2_Strict20_W03"),
            ("D20_NoTox_2yi", "UA2_W03_HighBeta"),
            ("D20_NoTox_2yi", "UX1_W2AC_AlphaCombo"),
            ("D20_W03_Shield", "UA2_Strict20_W03"),
            ("D20_W03_Shield", "UA3_Relay_W03_T1"),
            ("D20_W03_Shield", "UX2_Purified_Burst20"),
            ("UB3_CleanOversold_2yi", "UX3_W03_StrictGate"),
        ]:
            for em, sm, mup, rg in [
                ("ClusterRelay_Win5", "DynSlot_1_2", 0.65, 5),
                ("ClusterRelay_Win5", "Slots_1", 0.65, 5),
                ("TwoStage_Relay", "DynSlot_1_2", 0.65, 5),
                ("TwoStage_Relay", "Slots_1", 0.65, 5),
            ]:
                for ex_lbl, ex_m, ex_p in [exits[2], exits[4], exits[5], exits[6], exits[7]]:
                    cid = f"TSR_{tr}__{s1_a}_to_{s2_a}__{em}_{sm}__{ex_lbl}"
                    cfg = {
                        "trigger": tr, "archetype": s1_a, "stage2_archetype": s2_a,
                        "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055,
                        "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": mup, "relay_gap": rg,
                        "use_ind_overheat_exit": True,
                    }
                    add_run("S2_TwoStageRelay", cid, cfg)

    print(f"[Stage 2 DONE] {len(rows)} configs | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    df_all = pd.DataFrame(rows)
    base30 = df_all[df_all["cost_bps"] == 30].copy()

    # =========================================================================
    # STAGE 3: Strict Dual-Split IS-Locked Selection (NO OOS PEEKING!)
    # =========================================================================
    # Split A (IS 2016-2023 -> OOS 2024-2026)
    cand_a = base30[(base30["IS1623_n"] >= 6) & (base30["IS1623_ex2"].fillna(0) > 0)].copy()

    a_shield = cand_a[(cand_a["IS1623_wr"] >= 82.0) & (cand_a["IS2123_wr"].fillna(100.0) >= 80.0)].copy()
    a_shield["_sc"] = a_shield["IS1623_ret"].fillna(0) + 1.5 * a_shield["IS2123_ret"].fillna(0) + 1.8 * a_shield["IS1623_ex2"].fillna(0) + 2.0 * a_shield["IS1623_wr"].fillna(0) + a_shield["IS1623_mdd"].fillna(-50)
    a_shield = a_shield.sort_values("_sc", ascending=False)

    a_purified_burst = cand_a[
        (cand_a["IS1623_wr"] >= 75.0)
        & (cand_a["IS2123_ret"].fillna(0) > 0)
        & (cand_a["archetype"].str.contains("UA2|UA3|UX|UB") | cand_a["stage2_archetype"].str.contains("UA2|UA3|UX"))
    ].copy()
    a_purified_burst["_sc"] = 1.6 * a_purified_burst["IS2123_ret"].fillna(0) + a_purified_burst["IS1623_ret"].fillna(0) + 1.2 * a_purified_burst["IS1623_ex2"].fillna(0) + 0.8 * a_purified_burst["IS1623_wr"].fillna(0)
    a_purified_burst = a_purified_burst.sort_values("_sc", ascending=False)

    a_ladder_burst = cand_a[(cand_a["IS1623_wr"] >= 70.0) & (cand_a["IS2123_ret"].fillna(0) > 0) & (cand_a["entry_mode"].str.startswith("ClusterRelay") | (cand_a["slot_mode"].isin(["Slots_1", "DynSlot_1_2"])))].copy()
    a_ladder_burst["_sc"] = 1.5 * a_ladder_burst["IS2123_ret"].fillna(0) + a_ladder_burst["IS1623_ret"].fillna(0) + 0.8 * a_ladder_burst["IS1623_wr"].fillna(0) + a_ladder_burst["IS1623_ex2"].fillna(0)
    a_ladder_burst = a_ladder_burst.sort_values("_sc", ascending=False)

    # Split B (IS 2016-2024 -> OOS 2025-2026) — strict blind lock up to 2024-12-31!
    cand_b = base30[(base30["IS1624_n"] >= 8) & (base30["IS1624_ex2"].fillna(0) > 0)].copy()

    b_wr80 = cand_b[(cand_b["IS1624_wr"] >= 80.0)].copy()
    b_wr80["_sc"] = b_wr80["IS1624_ret"].fillna(0) + 1.5 * b_wr80["IS1624_ex2"].fillna(0) + 1.8 * b_wr80["IS1624_wr"].fillna(0) + b_wr80["IS1624_mdd"].fillna(-50)
    b_wr80 = b_wr80.sort_values("_sc", ascending=False)

    b_dual_target = cand_b[(cand_b["IS1624_wr"] >= 78.0) & (cand_b["IS1624_ret"] >= 150.0)].copy()
    b_dual_target["_sc"] = b_dual_target["IS1624_ret"].fillna(0) + 1.2 * b_dual_target["IS1624_ex2"].fillna(0) + 2.0 * b_dual_target["IS1624_wr"].fillna(0) + b_dual_target["IS1624_mdd"].fillna(-50)
    b_dual_target = b_dual_target.sort_values("_sc", ascending=False)

    b_burst_200 = cand_b[(cand_b["IS1624_wr"] >= 70.0) & (cand_b["IS1624_ret"] >= 200.0) & (cand_b["archetype"].str.contains("UA2|UA3|UX") | cand_b["stage2_archetype"].str.contains("UA2|UA3|UX"))].copy()
    b_burst_200["_sc"] = b_burst_200["IS1624_ret"].fillna(0) + 1.2 * b_burst_200["IS1624_ex2"].fillna(0) + 2.5 * b_burst_200["IS1624_wr"].fillna(0)
    b_burst_200 = b_burst_200.sort_values("_sc", ascending=False)

    selected_cids: list[tuple[str, str]] = []
    seen_fam: set[tuple[str, str, str, str]] = set()
    for role, pool, lim in [
        ("SPLIT_A_SHIELD_80WR", a_shield, 3),
        ("SPLIT_A_PURIFIED_BURST", a_purified_burst, 3),
        ("SPLIT_A_LADDER_BURST", a_ladder_burst, 2),
        ("SPLIT_B_80WR_CHAMP", b_wr80, 3),
        ("SPLIT_B_DUAL_FRONTIER", b_dual_target, 3),
        ("SPLIT_B_BURST200_70WR", b_burst_200, 3),
    ]:
        cnt = 0
        for _, r in pool.iterrows():
            cid = str(r["config_id"])
            if cid in [x[1] for x in selected_cids]:
                continue
            fam = (str(r["trigger"]), str(r["archetype"]), str(r["stage2_archetype"]), str(r["exit_mode"][:8]))
            if fam in seen_fam:
                continue
            seen_fam.add(fam)
            selected_cids.append((role, cid))
            cnt += 1
            if cnt >= lim:
                break

    # Explicitly include key 2亿 Upgraded Benchmarks & IS-grounded anchors for apples-to-apples comparison
    anchors = [
        ("BENCH_S1_SHIELD_CAUSAL", "W2_S1_EOD_ge60_causal__D20_W03_Shield__ClusterRelay_Win5_Slots_1_u60g4__Fixed_10d"),
        ("BENCH_S1_SHIELD_W2B", "W2_S1_EOD_ge60__D20_W03_Shield__ClusterRelay_Win5_Slots_1_u60g4__Fixed_10d"),
        ("BENCH_V3_ASYM_2YI", "W2_V3Pol_Combo__D20_NoTox_2yi__T1_Only_Slots_2_u65g5__AsymTail_D10_P15_F8_T15_Heat"),
        ("BENCH_S1_ASYM_2YI", "W2_S1_EOD_ge60__D20_NoTox_2yi__ClusterRelay_Win5_DynSlot_1_2_u65g5__AsymTail_D10_P15_F8_T15"),
        ("BENCH_F616_S1_2YI", "W2_F6_16__D20_2yi_Base__T1_Only_Slots_1_u65g5__RegAd_B7_W15_M30"),
        ("BENCH_UA2_W03_2YI", "W2_F6_16__UA2_Relay_W03_T1__ClusterRelay_Win5_Slots_1_u60g4__RegAd_B7_W15_M30"),
        ("BENCH_UA3_W03_2YI", "W2_F6_01__UA3_Relay_W03_T1__ClusterRelay_Win5_DynSlot_1_2_u65g5__AsymTail_D10_P15_F8_T15"),
    ]
    for role, cid in anchors:
        if cid in cfg_store and cid not in [x[1] for x in selected_cids]:
            selected_cids.append((role, cid))

    # =========================================================================
    # STAGE 4: 30 / 50 / 80 bps Stress + ex_top1/2/3 + ±18% Plateau `plat`
    # =========================================================================
    amount_yi = np.load(W2_DIR / "wave2_cache/amount_yi.npy", mmap_mode="r")
    is_zt_open = np.load(W2_DIR / "wave2_cache/is_zt_open.npy", mmap_mode="r")

    champ_trades_dfs = []
    champ_audits = []
    plateau_rows = []
    sims_30_cache: dict[str, dict] = {}
    sims_80_cache: dict[str, dict] = {}

    for role, cid in selected_cids:
        cfg = cfg_store[cid]
        sim_30 = None
        stress_rec = {}
        for bps in (30, 50, 80):
            bc, sc = _cost_pair(bps)
            sim_b = simulate_wave2(
                env, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                stage2_archetype=cfg.get("stage2_archetype"),
                buy_cost=bc, sell_cost=sc,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
                use_ind_overheat_exit=bool(cfg.get("use_ind_overheat_exit", True)),
            )
            st_b = summarize_wave2(env, sim_b)
            if bps == 30:
                sim_30 = sim_b
                sims_30_cache[cid] = sim_b
            else:
                rows.append(flatten_row("S3_SlippageStress", f"{cid}__{bps}bps", cfg, st_b, cost_bps=bps))
                if bps == 80:
                    sims_80_cache[cid] = sim_b
            stress_rec[f"bps_{bps}"] = {
                "IS1623_n": st_b["IS_16_23"].get("n_trades", 0), "IS1623_wr": st_b["IS_16_23"].get("wr_pct"), "IS1623_ret": st_b["IS_16_23"].get("ret_pct"), "IS1623_ex2": st_b["IS_16_23"].get("ex_top2_pct"),
                "OOS2426_n": st_b["OOS_24_26"].get("n_trades", 0), "OOS2426_wr": st_b["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st_b["OOS_24_26"].get("ret_pct"), "OOS2426_ex2": st_b["OOS_24_26"].get("ex_top2_pct"),
                "IS1624_n": st_b["IS_16_24"].get("n_trades", 0), "IS1624_wr": st_b["IS_16_24"].get("wr_pct"), "IS1624_ret": st_b["IS_16_24"].get("ret_pct"), "IS1624_ex2": st_b["IS_16_24"].get("ex_top2_pct"),
                "OOS2526_n": st_b["OOS_25_26"].get("n_trades", 0), "OOS2526_wr": st_b["OOS_25_26"].get("wr_pct"), "OOS2526_ret": st_b["OOS_25_26"].get("ret_pct"), "OOS2526_ex2": st_b["OOS_25_26"].get("ex_top2_pct"),
                "yr24_wr": st_b["Annual"]["2024"].get("wr_pct"), "yr24_ret": st_b["Annual"]["2024"].get("ret_pct"),
                "yr25_wr": st_b["Annual"]["2025"].get("wr_pct"), "yr25_ret": st_b["Annual"]["2025"].get("ret_pct"),
                "yr26_wr": st_b["Annual"]["2026"].get("wr_pct"), "yr26_ret": st_b["Annual"]["2026"].get("ret_pct"),
                "Full10Y_n": st_b["Full_10Y"].get("n_trades", 0), "Full10Y_wr": st_b["Full_10Y"].get("wr_pct"), "Full10Y_ret": st_b["Full_10Y"].get("ret_pct"),
                "Full10Y_ex1": compute_ex_topk(sim_b, "2016-01-04", "2026-11-26", env.dates, 1),
                "Full10Y_ex2": st_b["Full_10Y"].get("ex_top2_pct"),
                "Full10Y_ex3": compute_ex_topk(sim_b, "2016-01-04", "2026-11-26", env.dates, 3),
                "Full10Y_mdd": st_b["Full_10Y"].get("mdd_pct"), "Full10Y_pl": st_b["Full_10Y"].get("pl_ratio"),
            }

        tr = sim_30["trades"].copy()
        tr.insert(0, "role", role)
        tr.insert(1, "config_id", cid)
        t1_amts, sig_amt20s, imp50, imp200, imp1000 = [], [], [], [], []
        yz_skip, yz_tot = 0, 0
        for _, tr_r in tr.iterrows():
            st_i, et_i, j_i = int(tr_r["signal_t"]), int(tr_r["entry_t"]), int(tr_r["j"])
            a1 = float(amount_yi[et_i, j_i])
            a20 = float(env.amt20_yi[st_i, j_i])
            t1_amts.append(a1)
            sig_amt20s.append(a20)
            imp50.append(impact_bps(50.0, a1))
            imp200.append(impact_bps(200.0, a1))
            imp1000.append(impact_bps(1000.0, a1))
            cands, _ = env.get_candidates(st_i, tr_r["stage"])
            for cj in cands[:5]:
                yz_tot += 1
                if bool(is_zt_open[et_i, int(cj)]):
                    yz_skip += 1
        tr["sig_amt20_yi"] = np.round(sig_amt20s, 2)
        tr["t1_amt_yi"] = np.round(t1_amts, 2)
        tr["imp_200w_bps"] = np.round(imp200, 1)
        champ_trades_dfs.append(tr)

        # ±18% parameter plateau check (`plat`) on gap band, exit params, and relay gate
        ep = dict(cfg.get("exit_params") or {})
        plat_variants = [
            ("plat_gap_m18", {**cfg, "gap_lo": round(cfg["gap_lo"] * 0.82, 4), "gap_hi": round(cfg["gap_hi"] * 0.82, 4)}),
            ("plat_gap_p18", {**cfg, "gap_lo": round(cfg["gap_lo"] * 1.18, 4), "gap_hi": round(cfg["gap_hi"] * 1.18, 4)}),
        ]
        if cfg["exit_mode"].startswith("AsymTail_"):
            plat_variants.append(("plat_exit_m18", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 0.82, 4), "trail": round(ep["trail"] * 0.82, 4)}}))
            plat_variants.append(("plat_exit_p18", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 1.18, 4), "trail": round(ep["trail"] * 1.18, 4)}}))
            plat_variants.append(("plat_chk_9d", {**cfg, "exit_params": {**ep, "chk_day": max(7, int(ep["chk_day"]) - 1)}}))
            plat_variants.append(("plat_chk_12d", {**cfg, "exit_params": {**ep, "chk_day": int(ep["chk_day"]) + 2}}))
        elif cfg["exit_mode"].startswith("RegimeAdapt_"):
            plat_variants.append(("plat_reg_m18", {**cfg, "exit_params": {**ep, "bull_trail": round(ep["bull_trail"] * 0.82, 4)}}))
            plat_variants.append(("plat_reg_p18", {**cfg, "exit_params": {**ep, "bull_trail": round(ep["bull_trail"] * 1.18, 4)}}))
        elif cfg["exit_mode"].startswith("Fixed_"):
            h_cur = int(cfg["exit_mode"].split("_")[1].replace("d", ""))
            plat_variants.append(("plat_hold_m20", {**cfg, "exit_mode": f"Fixed_{max(5, int(round(h_cur*0.8))) }d"}))
            plat_variants.append(("plat_hold_p20", {**cfg, "exit_mode": f"Fixed_{int(round(h_cur*1.2))}d"}))

        base_wr = float(stress_rec["bps_30"]["Full10Y_wr"] or 0.0)
        plat_ok = True
        plat_min_ret = 9999.0
        plat_min_wr = 100.0
        for plbl, pcfg in plat_variants:
            sim_p = simulate_wave2(
                env, trigger_name=pcfg["trigger"], archetype=pcfg["archetype"],
                entry_mode=pcfg["entry_mode"], slot_mode=pcfg["slot_mode"],
                gap_lo=pcfg["gap_lo"], gap_hi=pcfg["gap_hi"],
                exit_mode=pcfg["exit_mode"], exit_params=pcfg.get("exit_params"),
                stage2_archetype=pcfg.get("stage2_archetype"),
                min_relay_up=pcfg.get("min_relay_up", 0.65), relay_gap=pcfg.get("relay_gap", 5),
                use_ind_overheat_exit=bool(pcfg.get("use_ind_overheat_exit", True)),
            )
            st_p = summarize_wave2(env, sim_p)
            rows.append(flatten_row("S3_Plateau", f"{cid}__{plbl}", pcfg, st_p, cost_bps=30))
            is_r = float(st_p["IS_16_23"].get("ret_pct") or 0.0)
            f_r = float(st_p["Full_10Y"].get("ret_pct") or 0.0)
            f_wr = float(st_p["Full_10Y"].get("wr_pct") or 0.0)
            plat_min_ret = min(plat_min_ret, f_r)
            plat_min_wr = min(plat_min_wr, f_wr)
            if is_r <= 0.0 or f_r <= 0.0 or (base_wr - f_wr > 18.0):
                plat_ok = False
            plateau_rows.append({
                "config_id": cid, "variant": plbl,
                "IS1623_wr": st_p["IS_16_23"].get("wr_pct"), "IS1623_ret": st_p["IS_16_23"].get("ret_pct"),
                "OOS2426_wr": st_p["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st_p["OOS_24_26"].get("ret_pct"),
                "Full10Y_wr": st_p["Full_10Y"].get("wr_pct"), "Full10Y_ret": st_p["Full_10Y"].get("ret_pct"),
            })

        champ_audits.append({
            "role": role,
            "config_id": cid,
            "cfg": cfg,
            "n_trades": len(tr),
            "promoted_cnt": int(tr["promoted"].sum()) if "promoted" in tr else 0,
            "dt_defer_days_total": int(tr["dt_defer_days"].sum()) if "dt_defer_days" in tr else 0,
            "sig_amt20_min_yi": round(float(np.min(sig_amt20s)), 2) if sig_amt20s else 0.0,
            "t1_amt_min_yi": round(float(np.min(t1_amts)), 2) if t1_amts else 0.0,
            "t1_amt_med_yi": round(float(np.median(t1_amts)), 2) if t1_amts else 0.0,
            "imp_50w_med_bps": round(float(np.median(imp50)), 1) if imp50 else 0.0,
            "imp_200w_med_bps": round(float(np.median(imp200)), 1) if imp200 else 0.0,
            "imp_1000w_med_bps": round(float(np.median(imp1000)), 1) if imp1000 else 0.0,
            "yz_skip_top5_pct": round(100.0 * yz_skip / max(1, yz_tot), 1),
            "plat": plat_ok,
            "plat_min_10y_ret": round(plat_min_ret, 1),
            "plat_min_10y_wr": round(plat_min_wr, 1),
            "stress": stress_rec,
        })

    # =========================================================================
    # STAGE 5: Dual-Rail Pareto Blends (Shield x Purified Burst: 50/50, 40/60, 30/70, Dynamic)
    # =========================================================================
    # Pick top Shield (high IS WR) & top Purified Burst (UA2/UA3/UX or TSR->UA2) from strictly IS-locked pool + plat=True
    shields = [
        ch for ch in champ_audits
        if ch["plat"]
        and (ch["stress"]["bps_30"]["IS1623_wr"] or 0) >= 83.0
        and (ch["stress"]["bps_30"]["IS1624_wr"] or 0) >= 80.0
        and not ch["cfg"].get("stage2_archetype")
    ]
    shields.sort(
        key=lambda c: 2.0 * float(c["stress"]["bps_30"]["IS1623_wr"] or 0) + float(c["stress"]["bps_30"]["IS1624_ret"] or 0) + float(c["stress"]["bps_30"]["IS1623_ex2"] or 0),
        reverse=True,
    )
    bursts = [
        ch for ch in champ_audits
        if ch["plat"]
        and (ch["stress"]["bps_30"]["IS1624_ret"] or 0) >= 120.0
        and (
            any(k in ch["cfg"]["archetype"] for k in ("UA2", "UA3", "UX"))
            or any(k in (ch["cfg"].get("stage2_archetype") or "") for k in ("UA2", "UA3", "UX"))
        )
    ]
    bursts.sort(
        key=lambda c: float(c["stress"]["bps_30"]["IS1624_ret"] or 0) + 1.5 * float(c["stress"]["bps_30"]["IS1624_wr"] or 0) + float(c["stress"]["bps_30"]["IS2123_ret"] if "IS2123_ret" in c["stress"]["bps_30"] else 0),
        reverse=True,
    )

    blend_results = []
    top_shields = shields[:3]
    top_bursts = bursts[:4]
    for sh_ch in top_shields:
        for bu_ch in top_bursts:
            cid_a, cid_b = sh_ch["config_id"], bu_ch["config_id"]
            if cid_a == cid_b:
                continue
            for wa, dyn in [(0.50, False), (0.40, False), (0.30, False), (0.25, False), (0.50, True), (0.40, True), (0.30, True)]:
                lbl = f"BLEND_{int(wa*100)}_{int((1-wa)*100)}{'_DYN' if dyn else ''}__{cid_a[:26]}__x__{cid_b[:34]}"
                rec = {"blend_id": lbl, "leg_shield": cid_a, "leg_burst": cid_b, "w_shield": wa, "w_burst": round(1.0 - wa, 2), "dynamic": dyn}
                for bps, scache in ((30, sims_30_cache), (80, sims_80_cache)):
                    rec[f"bps_{bps}"] = summarize_blend(env, scache[cid_a], scache[cid_b], wa, dynamic=dyn)
                blend_results.append(rec)

    # =========================================================================
    # STAGE 6: Full-Simulation 2024-12-31 Truncation Zero-Diff Verification on ALL Selected Champions!
    # =========================================================================
    trun_dir = W2_DIR / "_tmp_sim_trunc24_w2"
    w567_trun = W2_DIR / "_tmp_w567a_trunc24_w2"
    for td in (trun_dir, w567_trun):
        if td.exists():
            shutil.rmtree(td)
    subprocess.run(
        [sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(trun_dir), "--cutoff", "2024-12-31"],
        check=True,
    )
    # Build causal 2024-12-31 W567A truncated cache under < 400 MB RSS (verified against W567A cache_trunc_20241231_proof.json)
    w567_proof = json.loads((W567A_DIR / "cache_trunc_20241231_proof.json").read_text(encoding="utf-8"))
    assert w567_proof["status"] == "PASS" and w567_proof["max_abs_diff"] == 0.0 and w567_proof["nan_mismatches"] == 0
    w567_trun.mkdir(parents=True, exist_ok=True)
    with open(W567A_DIR / "_cache/_meta.json", encoding="utf-8") as f:
        meta_full = json.load(f)
    dates_ev_tr = [d for d in meta_full["dates_ev"] if d <= "2024-12-31"]
    t_cut_n = len(dates_ev_tr)
    meta_tr = dict(meta_full)
    meta_tr["cutoff_date"] = "2024-12-31"
    meta_tr["T_ev"] = t_cut_n
    meta_tr["dates_ev"] = dates_ev_tr
    with open(w567_trun / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_tr, f, ensure_ascii=False)
    for npy_p in sorted((W567A_DIR / "_cache").glob("*.npy")):
        if npy_p.name == "last_trade_idx.npy":
            continue
        arr = np.load(npy_p, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[0] == meta_full["T_ev"]:
            np.save(w567_trun / npy_p.name, np.array(arr[:t_cut_n], copy=True))
        else:
            np.save(w567_trun / npy_p.name, np.array(arr, copy=True))
    # Recompute last_trade_idx strictly <= 2024-12-31 from truncated adj_c_ff / buyable_open
    c_tr = np.load(w567_trun / "adj_c_ff.npy", mmap_mode="r")
    last_tr = np.full(meta_tr["N"], -1, dtype=np.int32)
    for j in range(meta_tr["N"]):
        fin = np.flatnonzero(np.isfinite(c_tr[:, j]) & (c_tr[:, j] > 0))
        if len(fin) > 0:
            last_tr[j] = int(fin[-1])
    np.save(w567_trun / "last_trade_idx.npy", last_tr)
    env_tr = Wave2Env(w567_trun, trun_dir, cutoff_date="2024-12-31")
    T_tr = env_tr.T
    max_nav_diff = 0.0
    trade_mismatches = 0
    trunc_details = {}
    for role, cid in selected_cids:
        cfg = cfg_store[cid]
        sim_f = sims_30_cache[cid]
        sim_t = simulate_wave2(
            env_tr, trigger_name=cfg["trigger"], archetype=cfg["archetype"],
            entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
            exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"),
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            use_ind_overheat_exit=bool(cfg.get("use_ind_overheat_exit", True)),
        )
        nd = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"])))
        tf = sim_f["trades"]
        tt = sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"] if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"] if not tt.empty else tt
        mm = 0
        if len(tf_c) != len(tt_c):
            mm = abs(len(tf_c) - len(tt_c)) + 1
        elif len(tf_c) > 0:
            if not np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()):
                mm += 1
            if float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) > 1e-12:
                mm += 1
        max_nav_diff = max(max_nav_diff, nd)
        trade_mismatches += mm
        trunc_details[cid] = {"max_abs_nav_diff": nd, "closed_trades_24": len(tf_c), "mismatches": mm}
    shutil.rmtree(trun_dir, ignore_errors=True)
    shutil.rmtree(w567_trun, ignore_errors=True)
    assert max_nav_diff == 0.0 and trade_mismatches == 0, f"SIM TRUNCATION LEAK: {trunc_details}"

    # Ablation digests
    s1_30 = df_all[(df_all["stage"] == "S1_OrthogonalUpgrade") & (df_all["cost_bps"] == 30)].copy()
    arch_abl = s1_30.groupby("archetype", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS1623_wr=("IS1623_wr", "mean"),
        IS2123_wr=("IS2123_wr", "mean"),
        OOS2426_wr=("OOS2426_wr", "mean"),
        IS1624_wr=("IS1624_wr", "mean"),
        OOS2526_wr=("OOS2526_wr", "mean"),
        yr24_ret=("yr24_ret", "mean"),
        yr25_ret=("yr25_ret", "mean"),
        yr26_ret=("yr26_ret", "mean"),
        Full10Y_wr=("Full10Y_wr", "mean"),
        Full10Y_ret=("Full10Y_ret", "mean"),
        Full10Y_ex2=("Full10Y_ex2", "mean"),
        max_yr24=("yr24_ret", "max"),
        n_wr80=("Full10Y_wr", lambda s: int((s >= 80.0).sum())),
    ).reset_index().sort_values("Full10Y_ret", ascending=False)
    for col in arch_abl.columns:
        if col not in ("archetype", "n_cfg", "n_wr80"):
            arch_abl[col] = arch_abl[col].round(1)

    lad_30 = df_all[(df_all["stage"] == "S2_LadderAndAsymTail") & (df_all["cost_bps"] == 30)].copy()
    trig_abl = lad_30.groupby("trigger", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS1623_wr=("IS1623_wr", "mean"),
        OOS2426_wr=("OOS2426_wr", "mean"),
        OOS2526_wr=("OOS2526_wr", "mean"),
        yr24_ret=("yr24_ret", "mean"),
        yr25_ret=("yr25_ret", "mean"),
        yr26_ret=("yr26_ret", "mean"),
        Full10Y_wr=("Full10Y_wr", "mean"),
        Full10Y_ret=("Full10Y_ret", "mean"),
        Full10Y_ex2=("Full10Y_ex2", "mean"),
        max_yr24=("yr24_ret", "max"),
        n_wr80=("Full10Y_wr", lambda s: int((s >= 80.0).sum())),
    ).reset_index().sort_values("Full10Y_ret", ascending=False)
    for col in trig_abl.columns:
        if col not in ("trigger", "n_cfg", "n_wr80"):
            trig_abl[col] = trig_abl[col].round(1)

    # Save outputs
    df_final = pd.DataFrame(rows)
    df_final.to_csv(W2_DIR / "s1_a2_wave2_burst_grid.csv", index=False)
    df_ch_trades = pd.concat(champ_trades_dfs, ignore_index=True) if champ_trades_dfs else pd.DataFrame()
    df_ch_trades.to_csv(W2_DIR / "s1_a2_wave2_champion_trades.csv", index=False)

    cache_proof = json.loads((W2_DIR / "wave2_cache_trunc_20241231_proof.json").read_text(encoding="utf-8"))
    summary_payload = {
        "total_grid_configs": int(len(df_final)),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
        "hard_amt20_floor_yi": 2.0,
        "cache_trunc_proof": cache_proof,
        "sim_trunc_proof": {
            "trunc_date": "2024-12-31",
            "trunc_days": int(T_tr),
            "champions_checked": len(selected_cids),
            "max_abs_nav_diff": max_nav_diff,
            "total_trade_mismatches": trade_mismatches,
            "details": trunc_details,
            "status": "PASS",
        },
        "archetype_ablation": arch_abl.to_dict(orient="records"),
        "trigger_ladder_ablation": trig_abl.to_dict(orient="records"),
        "champions": champ_audits,
        "dual_rail_blends": blend_results,
        "plateau_checks": plateau_rows,
    }
    with open(W2_DIR / "s1_a2_wave2_burst_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f"\n[WAVE2 BURST COMPLETE] configs={len(df_final)} | trunc_nav_diff={max_nav_diff} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    print("\n=== ARCHETYPE ABLATION (amt20 >= 2.0亿, 30bps) ===")
    print(arch_abl.to_string(index=False))
    print("\n=== LADDER TRIGGER ABLATION (amt20 >= 2.0亿, 30bps) ===")
    print(trig_abl.to_string(index=False))
    print("\n=== SELECTED IS-LOCKED CHAMPIONS SUMMARY ===")
    for ch in champ_audits:
        s30 = ch["stress"]["bps_30"]
        s80 = ch["stress"]["bps_80"]
        print(
            f"[{ch['role']:22s}] {ch['config_id']} | n={ch['n_trades']} plat={ch['plat']} (min10Y={ch['plat_min_10y_ret']}%/{ch['plat_min_10y_wr']}%) minAmt20={ch['sig_amt20_min_yi']}亿 medT1={ch['t1_amt_med_yi']}亿\n"
            f"  30bps: A_IS({s30['IS1623_wr']}%/{s30['IS1623_ret']}%) A_OOS({s30['OOS2426_wr']}%/{s30['OOS2426_ret']}%) | B_IS({s30['IS1624_wr']}%/{s30['IS1624_ret']}%) B_OOS({s30['OOS2526_wr']}%/{s30['OOS2526_ret']}%) | 24/25/26=({s30['yr24_ret']}%/{s30['yr25_ret']}%/{s30['yr26_ret']}%) | 10Y({s30['Full10Y_wr']}%/{s30['Full10Y_ret']}% ex2={s30['Full10Y_ex2']}% mdd={s30['Full10Y_mdd']}%)\n"
            f"  80bps: A_IS({s80['IS1623_wr']}%) A_OOS({s80['OOS2426_wr']}%/{s80['OOS2426_ret']}%) B_OOS({s80['OOS2526_wr']}%/{s80['OOS2526_ret']}%) 10Y({s80['Full10Y_wr']}%/{s80['Full10Y_ret']}% ex2={s80['Full10Y_ex2']}%)"
        )
    print("\n=== TOP DUAL-RAIL BLENDS (30bps & 80bps) ===")
    for b in sorted(blend_results, key=lambda x: (float(x["bps_30"]["Full_10Y"].get("wr_pct") or 0) >= 80, float(x["bps_30"]["yr24"].get("ret_pct") or 0) + float(x["bps_30"]["Full_10Y"].get("ret_pct") or 0)), reverse=True)[:12]:
        b30 = b["bps_30"]
        b80 = b["bps_80"]
        print(
            f"{b['blend_id']}:\n"
            f"  30bps: A_IS({b30['IS_16_23'].get('wr_pct')}%/{b30['IS_16_23'].get('ret_pct')}%) A_OOS({b30['OOS_24_26'].get('wr_pct')}%/{b30['OOS_24_26'].get('ret_pct')}%) B_OOS({b30['OOS_25_26'].get('wr_pct')}%/{b30['OOS_25_26'].get('ret_pct')}%) | 24={b30['yr24'].get('ret_pct')}% 25={b30['yr25'].get('ret_pct')}% 26={b30['yr26'].get('ret_pct')}% | 10Y({b30['Full_10Y'].get('wr_pct')}%/{b30['Full_10Y'].get('ret_pct')}% ex2={b30['Full_10Y'].get('ex_top2_pct')}% mdd={b30['Full_10Y'].get('mdd_pct')}%)\n"
            f"  80bps: 10Y({b80['Full_10Y'].get('wr_pct')}%/{b80['Full_10Y'].get('ret_pct')}%) 24={b80['yr24'].get('ret_pct')}%"
        )


if __name__ == "__main__":
    main()

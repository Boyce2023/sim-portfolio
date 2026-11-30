#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""cd_helpers.py: Shared helpers for Cross-Domain Fusion, Stress, Plateau, Annual CSI300 & Blend Trades."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
W2_DIR = S1_DIR / "a2_wave2_burst"
A2M_DIR = S1_DIR / "a2_crossdomain_master"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(W2_DIR))
sys.path.insert(0, str(A2M_DIR))

from w567a_sim_engine import compute_metrics
from wave2_burst_engine import summarize_wave2
from wave2_burst_experiment import _cost_pair, blend_nav_annual, blend_nav_dynamic, compute_ex_topk, flatten_row, impact_bps, summarize_blend
from crossdomain_engine import CrossDomainEnv, rss_mb, simulate_crossdomain

EXITS_BASE = [
    ("Fixed_10d", "Fixed_10d", {}),
    ("AsymP12", "AsymTail_D10_P12_F8_T15", {"chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": False}),
    ("AsymP15", "AsymTail_D10_P15_F8_T15", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": False}),
    ("AsymW18", "AsymTail_D10_P15_F10_T18", {"chk_day": 10, "promo_ret": 0.15, "floor_ret": 0.10, "trail": 0.18, "max_hold": 60, "promo_ma": "MA10", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": True}),
]

W6_VARIANTS = [
    ("Base", {}),
    ("W6_Sniper", {"w6_sniper": True, "w6_shield": False, "w6_mode": "full"}),
    ("W6_Shield", {"w6_sniper": False, "w6_shield": True, "w6_mode": "full"}),
    ("W6_Both", {"w6_sniper": True, "w6_shield": True, "w6_mode": "full"}),
    ("W6_Strict", {"w6_sniper": True, "w6_shield": True, "w6_mode": "strict"}),
    ("W6_Grace", {"w6_sniper": True, "w6_shield": True, "w6_grace_promo": True, "w6_mode": "full"}),
]


def annual_csi300_table(env: CrossDomainEnv, sim: dict) -> list[dict]:
    """Computes complete 2016-2026 annual breakdown vs CSI300 benchmark."""
    rows = []
    for yr in [str(y) for y in range(2016, 2027)]:
        d0 = f"{yr}-01-01"
        d1 = f"{yr}-12-31"
        m = compute_metrics(env, sim, d0, d1)
        m["year"] = yr
        m["ex_top1_pct"] = compute_ex_topk(sim, d0, d1, env.dates, 1)
        rows.append(m)
    return rows


def build_blend_sim(env: CrossDomainEnv, sim_a: dict, sim_b: dict, w_a: float, dynamic: bool) -> dict:
    """Constructs a daily-NAV + trade ledger dict for a Dual-Rail Shield x Burst blend."""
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
    return {"nav": nav, "active_days": ad, "trades": tr}


def run_stress_and_plateau(env: CrossDomainEnv, role: str, cid: str, cfg: dict, amount_yi: np.ndarray, is_zt_open: np.ndarray) -> dict:
    """Runs 30/50/80bps stress, ex_top1/2/3, liquidity impact, and ±18% plateau check."""
    stress_rec = {}
    sim_30, sim_80 = None, None
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        sim_b = simulate_crossdomain(
            env, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"), abl_cfg=cfg.get("abl_cfg"),
            buy_cost=bc, sell_cost=sc, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            use_ind_overheat_exit=bool(cfg.get("use_ind_overheat_exit", True)),
        )
        st_b = summarize_wave2(env, sim_b)
        if bps == 30:
            sim_30 = sim_b
        elif bps == 80:
            sim_80 = sim_b
        stress_rec[f"bps_{bps}"] = {
            "IS1623": st_b["IS_16_23"], "OOS2426": st_b["OOS_24_26"],
            "IS1624": st_b["IS_16_24"], "OOS2526": st_b["OOS_25_26"],
            "Full10Y": st_b["Full_10Y"],
            "ex_top1_pct": compute_ex_topk(sim_b, "2016-01-04", "2026-11-26", env.dates, 1),
            "ex_top2_pct": st_b["Full_10Y"].get("ex_top2_pct"),
            "ex_top3_pct": compute_ex_topk(sim_b, "2016-01-04", "2026-11-26", env.dates, 3),
        }

    ep = dict(cfg.get("exit_params") or {})
    p_vars = [
        ("gap_m18", {**cfg, "gap_lo": round(cfg["gap_lo"] * 0.82, 4), "gap_hi": round(cfg["gap_hi"] * 0.82, 4)}),
        ("gap_p18", {**cfg, "gap_lo": round(cfg["gap_lo"] * 1.18, 4), "gap_hi": round(cfg["gap_hi"] * 1.18, 4)}),
    ]
    if cfg["exit_mode"].startswith("AsymTail_"):
        p_vars.append(("exit_m18", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 0.82, 4), "trail": round(ep["trail"] * 0.82, 4)}}))
        p_vars.append(("exit_p18", {**cfg, "exit_params": {**ep, "promo_ret": round(ep["promo_ret"] * 1.18, 4), "trail": round(ep["trail"] * 1.18, 4)}}))
        p_vars.append(("chk_9d", {**cfg, "exit_params": {**ep, "chk_day": max(7, int(ep["chk_day"]) - 1)}}))
        p_vars.append(("chk_12d", {**cfg, "exit_params": {**ep, "chk_day": int(ep["chk_day"]) + 2}}))
    else:
        h_cur = int(cfg["exit_mode"].split("_")[1].replace("d", ""))
        p_vars.append(("hold_m20", {**cfg, "exit_mode": f"Fixed_{max(5, int(round(h_cur*0.8)))}d"}))
        p_vars.append(("hold_p20", {**cfg, "exit_mode": f"Fixed_{int(round(h_cur*1.2))}d"}))

    base_wr = float(stress_rec["bps_30"]["Full10Y"].get("wr_pct") or 0.0)
    plat_ok, p_min_r, p_min_wr, p_rows = True, 9999.0, 100.0, []
    for plbl, pcfg in p_vars:
        sp = simulate_crossdomain(
            env, pcfg["trigger"], pcfg["archetype"], entry_mode=pcfg["entry_mode"], slot_mode=pcfg["slot_mode"],
            gap_lo=pcfg["gap_lo"], gap_hi=pcfg["gap_hi"], exit_mode=pcfg["exit_mode"], exit_params=pcfg.get("exit_params"),
            stage2_archetype=pcfg.get("stage2_archetype"), abl_cfg=pcfg.get("abl_cfg"),
            min_relay_up=pcfg.get("min_relay_up", 0.65), relay_gap=pcfg.get("relay_gap", 5),
            use_ind_overheat_exit=bool(pcfg.get("use_ind_overheat_exit", True)),
        )
        stp = summarize_wave2(env, sp)
        fr = float(stp["Full_10Y"].get("ret_pct") or 0.0)
        fwr = float(stp["Full_10Y"].get("wr_pct") or 0.0)
        isr = float(stp["IS_16_23"].get("ret_pct") or 0.0)
        p_min_r = min(p_min_r, fr); p_min_wr = min(p_min_wr, fwr)
        if isr <= 0.0 or fr <= 0.0 or (base_wr - fwr > 18.0):
            plat_ok = False
        p_rows.append({"variant": plbl, "IS1623_ret": isr, "IS1623_wr": stp["IS_16_23"].get("wr_pct"), "OOS2426_ret": stp["OOS_24_26"].get("ret_pct"), "Full10Y_wr": fwr, "Full10Y_ret": fr})

    tr = sim_30["trades"].copy()
    tr.insert(0, "role", role); tr.insert(1, "config_id", cid)
    sig_a = [float(env.amt20_yi[int(r["signal_t"]), int(r["j"])]) for _, r in tr.iterrows()]
    t1_a = [float(amount_yi[int(r["entry_t"]), int(r["j"])]) for _, r in tr.iterrows()]
    tr["sig_amt20_yi"] = np.round(sig_a, 2)
    tr["t1_amt_yi"] = np.round(t1_a, 2)
    tr["imp_200w_bps"] = [round(impact_bps(200.0, a), 1) for a in t1_a]
    return {"role": role, "config_id": cid, "cfg": cfg, "sim_30": sim_30, "sim_80": sim_80, "trades": tr, "stress": stress_rec, "plat": plat_ok, "plat_min_ret": round(p_min_r, 1), "plat_min_wr": round(p_min_wr, 1), "plateau_rows": p_rows}

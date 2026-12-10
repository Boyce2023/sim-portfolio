#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_jw_common.py — Shared paths, rank keys & Wave 5B Forward-Mirror helpers for Wave B2."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

JW_DIR = Path(__file__).resolve().parent
CACHE_DIR = JW_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR = JW_DIR.parent
T1_DIR = AUDIT_DIR / "track1_10cm_ladder"
T2_DIR = AUDIT_DIR / "track2_high_fg_tier0"
T3_DIR = AUDIT_DIR / "track3_20cm_3legs"
SIM = AUDIT_DIR.parent.parent
MAR = SIM / "backtests_astock/rd_s44_marathon_20261209"
W5B_DIR = MAR / "wave5b_forward_mirror_audit"
W4A_DIR = MAR / "wave4a_s44_final_showdown"
W2C_DIR = MAR / "wave2c_high_special_ablation_merge"
W2A_DIR = MAR / "wave2a_10cm_ladder_ablation"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"

for _p in (
    T1_DIR, T2_DIR, T3_DIR, W5B_DIR, W4A_DIR, W2C_DIR, W2A_DIR, W1C_DIR, HD_DIR,
    MAR / "wave3a_live_parity_and_20cm_drill",
    SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RANGLU_SIDS = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
T1_S_TIERS = {"3to4_S(>=102)", "high_S(>=96)"}
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
OFFENSIVE_10 = {
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
    "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm",
}


def pwl(x: Any, xp: list[float], fp: list[float]) -> Any:
    return np.interp(np.asarray(x, dtype=float), xp, fp)


import numpy as np  # noqa: E402


def make_joint_rank_key(
    prio_map: dict[str, float],
    sub_prio: dict[str, float] | None = None,
    arch_mode: str = "arch_a",  # arch_a (all narrow > all wide) | arch_b (strat narrow > strat wide > next strat)
) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Build strict causal rank key supporting Arch A (global narrow>wide) and Arch B (per-strat wide)."""
    def _key(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(prio_map[sid])
        grp = 0.0 if p_val < 10.0 else p_val
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        if sid in RANGLU_SIDS:
            sp = float(sub_prio[sid]) if sub_prio else 0.0
            base_mid = p_val if p_val < 10.0 else sp
            phase = 0
        elif sid in ("s_4to5", "s_fangong"):
            base_mid = p_val
            phase = 0
        else:
            base_mid = p_val
            phase = 0 if (bh == 925 or tier in T1_S_TIERS) else 1

        if arch_mode == "arch_b":
            return (grp, phase, base_mid, is_w, -sc, bh, tie_last)
        return (is_w, grp, phase, base_mid, -sc, bh, tie_last)

    return _key

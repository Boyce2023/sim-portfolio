#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_mine_decay.py — Mine active 188 factors (10cm 143 + 20cm 45) for P1 weak/neg -> 2025+2026 strong divergence."""
from __future__ import annotations

from typing import Any

import pandas as pd

from _miner_common import SIM, is_fin_forbidden


def mine_decay_188() -> list[dict[str, Any]]:
    clues: list[dict[str, Any]] = []
    p10 = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/decay_10cm_factors.csv"
    df10 = pd.read_csv(p10)
    for _, r in df10.iterrows():
        item = str(r["item"])
        if is_fin_forbidden(item) or is_fin_forbidden(str(r.get("factor", ""))):
            continue
        p1, p2, p26 = r["A_P1_Old_sp"], r["A_P2_2025_sp"], r["A_P3_26YTD_sp"]
        b1, b2, b26 = r["B_P1_Old_dnav"], r["B_P2_2025_dnav"], r["B_P3_26YTD_dnav"]
        cond_a = pd.notna(p1) and pd.notna(p2) and pd.notna(p26) and (
            (p1 <= 0.5 and p2 >= 1.2 and p26 >= 1.2) or (p1 >= -0.5 and p2 <= -1.2 and p26 <= -1.2)
        )
        cond_b = pd.notna(b1) and pd.notna(b2) and pd.notna(b26) and (
            (b1 <= 2.0 and b2 >= 5.0 and b26 >= 5.0) or (b1 >= -2.0 and b2 <= -5.0 and b26 <= -5.0)
        )
        if cond_a or cond_b:
            clues.append({
                "source": "DECAY_10CM", "fid": str(r["strategy"]), "factor": item, "strategy": str(r["strategy"]),
                "variant": str(r["kind"]), "verdict": str(r["tier"]),
                "a_p1": None if pd.isna(p1) else round(float(p1), 2),
                "a_p2": None if pd.isna(p2) else round(float(p2), 2),
                "a_p26": None if pd.isna(p26) else round(float(p26), 2),
                "a_p4": None if pd.isna(r["A_P4_Recent_sp"]) else round(float(r["A_P4_Recent_sp"]), 2),
                "b_p1": None if pd.isna(b1) else round(float(b1), 2),
                "b_p2": None if pd.isna(b2) else round(float(b2), 2),
                "b_p26": None if pd.isna(b26) else round(float(b26), 2),
                "dead_reason": str(r.get("reason", "")),
                "score": (abs(float(p2)) + abs(float(p26))) if pd.notna(p2) and pd.notna(p26) else 0.0,
            })

    p20 = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/synth/decay_20cm_factors.csv"
    df20 = pd.read_csv(p20)
    for _, r in df20.iterrows():
        fac = str(r["factor"])
        if is_fin_forbidden(fac):
            continue
        p1, p2, p26 = r["P1_Old_A_sp"], r["P2_2025_A_sp"], r["Y2026_OOS_A_sp"]
        b1, b2, b26 = r["P1_Old_B_navC"], r["P2_2025_B_navC"], r["Y2026_OOS_B_navC"]
        cond_a = pd.notna(p1) and pd.notna(p2) and pd.notna(p26) and (
            (p1 <= 0.5 and p2 >= 1.0 and p26 >= 1.0) or (p1 >= -0.5 and p2 <= -1.0 and p26 <= -1.0)
        )
        cond_b = pd.notna(b1) and pd.notna(b2) and pd.notna(b26) and (
            (b1 <= 2.0 and b2 >= 3.0 and b26 >= 3.0) or (b1 >= -2.0 and b2 <= -5.0 and b26 <= -5.0)
        )
        if cond_a or cond_b:
            clues.append({
                "source": "DECAY_20CM", "fid": str(r["leg"]), "factor": fac, "strategy": str(r["leg"]),
                "variant": str(r["kind"]), "verdict": str(r["verdict"]),
                "a_p1": None if pd.isna(p1) else round(float(p1), 2),
                "a_p2": None if pd.isna(p2) else round(float(p2), 2),
                "a_p26": None if pd.isna(p26) else round(float(p26), 2),
                "a_p4": None if pd.isna(r["P4_Recent_A_sp"]) else round(float(r["P4_Recent_A_sp"]), 2),
                "b_p1": None if pd.isna(b1) else round(float(b1), 2),
                "b_p2": None if pd.isna(b2) else round(float(b2), 2),
                "b_p26": None if pd.isna(b26) else round(float(b26), 2),
                "dead_reason": "Active 20cm decay audit",
                "score": (abs(float(p2)) + abs(float(p26))) if pd.notna(p2) and pd.notna(p26) else 0.0,
            })
    return clues

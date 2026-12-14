#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_ranked_deliverables.py — Assemble era_mined_candidates.json & era_mined_ranked.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _build_deliverables_lib import classify_dim, classify_regime, robust_score
from _miner_common import OUT_DIR


def _from_g23_dict(rows: list[dict[str, Any]], src_label: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        s = r.get("g23_5seg")
        if not s:
            continue
        p1a, p1b = s["P1a_21_24Q3"]["d_nav_pct"], s["P1b_24Q4"]["d_nav_pct"]
        p25, p26, p26h2 = s["P2_2025"]["d_nav_pct"], s["P3_2026OOS"]["d_nav_pct"], s["P4_26H2"]["d_nav_pct"]
        st25, st26 = s["P2_2025"]["st1_d_nav_pct"], s["P3_2026OOS"]["st1_d_nav_pct"]
        alt, age = s["AMT_LT_13T"]["d_nav_pct"], s["AMT_GE_13T"]["d_nav_pct"]
        chg25 = s["P2_2025"]["drop_n"] + s["P2_2025"]["add_n"]
        chg26 = s["P3_2026OOS"]["drop_n"] + s["P3_2026OOS"]["add_n"]
        if st25 <= 0.0 or st26 <= 0.0 or (chg25 + chg26) < 4:
            continue
        reg = classify_regime(p1a, p1b, p25, p26, alt, age)
        act = "INJECT_WITH_13T_SWITCH" if "PURE_TURNOVER" in reg or "HYBRID" in reg else "INJECT_STRUCTURAL_25P"
        out.append({
            "source_track": src_label, "fid": r["fid"], "mechanism_dim": classify_dim(r["factor"], r["fid"]),
            "target_strategy": r["strategy"], "factor": r["factor"], "variant": r["variant"],
            "eval_metric": "G23_dNAV%", "p1a_21_24q3": p1a, "p1b_24q4": p1b, "p2_2025": p25, "p3_2026oos": p26,
            "p4_26h2": p26h2, "st1_2025": st25, "st1_2026": st26, "amt_lt_13t": alt, "amt_ge_13t": age,
            "chg_25_26": f"{chg25}/{chg26}", "regime_mechanism": reg,
            "dual_year_robust_score": robust_score(p25, p26, p26h2, st25, st26, p1a, "G23_dNAV%"),
            "dead_reason_audit": r.get("dead_reason", ""), "injector_action": act,
        })
    return out


def _from_seg5_list(rows: list[dict[str, Any]], src_label: str, metric: str, key: str = "seg5") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        s = r.get(key)
        if not s:
            continue
        sp = lambda k: s.get(k, {}).get("sp")
        p1a, p1b, p25, p26, p26h2 = sp("P1a_21_24Q3"), sp("P1b_24Q4"), sp("P2_2025"), sp("P3_2026OOS"), sp("P4_26H2")
        alt, age, ylt, yge = sp("AMT_LT_13T"), sp("AMT_GE_13T"), sp("Y25_LT_13T"), sp("Y25_GE_13T")
        if p25 is None or p26 is None:
            continue
        if not ((p25 >= 1.0 and p26 >= 1.0 and (p1a is None or p1a <= 0.6)) or (p25 <= -1.0 and p26 <= -1.0 and (p1a is None or p1a >= -0.6))):
            continue
        reg = classify_regime(p1a, p1b, p25, p26, alt, age, ylt, yge)
        act = "KEEP_ACTIVE_PILLAR" if src_label == "ACTIVE_DECAY_188" else ("INJECT_WITH_13T_SWITCH" if "PURE_TURNOVER" in reg or "HYBRID" in reg else "INJECT_STRUCTURAL_25P")
        out.append({
            "source_track": src_label, "fid": r.get("fid", ""), "mechanism_dim": classify_dim(r["factor"], r.get("fid", "")),
            "target_strategy": r["strategy"], "factor": r["factor"], "variant": r.get("variant") or r.get("rule", ""),
            "eval_metric": metric, "p1a_21_24q3": p1a, "p1b_24q4": p1b, "p2_2025": p25, "p3_2026oos": p26,
            "p4_26h2": p26h2, "st1_2025": None, "st1_2026": None, "amt_lt_13t": alt, "amt_ge_13t": age,
            "chg_25_26": f"y25_amt:{ylt}/{yge}", "regime_mechanism": reg,
            "dual_year_robust_score": robust_score(p25, p26, p26h2, None, None, p1a, metric),
            "dead_reason_audit": r.get("dead_reason", ""), "injector_action": act,
        })
    return out

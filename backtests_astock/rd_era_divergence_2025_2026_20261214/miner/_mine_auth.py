#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_mine_auth.py — Mine 69 authenticity columns (Gate 1 & Gate 2+3) for P1 weak/neg -> 2025+2026 strong divergence."""
from __future__ import annotations

from typing import Any

import pandas as pd

from _miner_common import SIM, is_fin_forbidden


def mine_authenticity_69() -> list[dict[str, Any]]:
    gdir = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
    clues: list[dict[str, Any]] = []

    # 1. Gate 1 Fullmarket
    g1 = pd.read_csv(gdir / "gate1_fullmarket.csv")
    for (grp, factor, bucket), g in g1.groupby(["grp", "factor", "bucket"]):
        if str(bucket) == "00_BASE" or str(factor) == "BASE" or is_fin_forbidden(str(factor)):
            continue
        ep = {r["epoch"]: r for _, r in g.iterrows()}
        if "21-24" not in ep or "25" not in ep or "26_OOS" not in ep:
            continue
        s21, s25, s26 = ep["21-24"]["dew_spread_pp"], ep["25"]["dew_spread_pp"], ep["26_OOS"]["dew_spread_pp"]
        n25, n26 = int(ep["25"]["n_raw"]), int(ep["26_OOS"]["n_raw"])
        if pd.isna(s21) or pd.isna(s25) or pd.isna(s26) or n25 < 15 or n26 < 15:
            continue
        if (s21 <= 0.3 and s25 >= 1.0 and s26 >= 1.0) or (s21 >= -0.3 and s25 <= -1.0 and s26 <= -1.0):
            clues.append({
                "source": "AUTH_G1", "fid": "F075", "factor": str(factor), "strategy": str(grp),
                "variant": str(bucket), "verdict": "GATE1_ERA_DIV",
                "sp21_24": round(float(s21), 2), "sp25": round(float(s25), 2), "sp26": round(float(s26), 2),
                "n25": n25, "n26": n26, "dead_reason": "Gate1 unbiased pool era divergence",
                "score": abs(float(s25)) + abs(float(s26)),
            })

    # 2. Gate 2+3 10cm, 20cm, shigh (group by strategy + factor + direction family)
    def _scan_g23(df: pd.DataFrame, col_s: str, c21: str, c25: str, c26: str, src_tag: str) -> None:
        for strat, sg in df.groupby(col_s):
            b = sg[sg["variant"].isin(["00_BASE", "BASE"])]
            if b.empty:
                continue
            b21, b25, b26 = float(b[c21].iloc[0]), float(b[c25].iloc[0]), float(b[c26].iloc[0])
            best_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            for _, r in sg[~sg["variant"].isin(["00_BASE", "BASE"])].iterrows():
                fac, var = str(r["factor"]), str(r["variant"])
                if is_fin_forbidden(fac):
                    continue
                v21, v25, v26 = float(r[c21]), float(r[c25]), float(r[c26])
                if str(strat) == "L1" and var.startswith("POS") and not (v25 > 4.24 and v26 > 2.88):
                    continue
                if v25 > b25 * 1.005 and v26 > b26 * 1.005 and v21 <= b21 * 1.02:
                    d25, d26 = int(r.get("drop_25_n", 0) or 0) + int(r.get("add_25_n", 0) or 0), int(r.get("drop_26_n", 0) or 0) + int(r.get("add_26_n", 0) or 0)
                    if d25 < 1 or d26 < 1:
                        continue
                    fam = var.split("_")[0] if not var.startswith("ALT_") else "_".join(var.split("_")[:2])
                    sc = (v25 / max(b25, 1e-6)) * (v26 / max(b26, 1e-6))
                    k = (fac, fam)
                    if k not in best_by_key or sc > best_by_key[k]["score"]:
                        best_by_key[k] = {
                            "source": src_tag, "fid": "F075", "factor": fac, "strategy": str(strat),
                            "variant": var, "verdict": "AUTH_G23_ERA_DIV",
                            "b21": round(b21, 2), "v21": round(v21, 2), "b25": round(b25, 2), "v25": round(v25, 2),
                            "b26": round(b26, 2), "v26": round(v26, 2),
                            "drop_n": int(r.get("drop_n", 0) or 0), "add_n": int(r.get("add_n", 0) or 0),
                            "dead_reason": "Killed/weak in 21-24 vs strong in 25+26", "score": sc,
                        }
            clues.extend(best_by_key.values())

    _scan_g23(pd.read_csv(gdir / "gate23_10cm.csv"), "strategy", "21_24_nav80", "25_nav80", "26_nav80", "AUTH_G23_10CM")
    _scan_g23(pd.read_csv(gdir / "gate23_20cm.csv"), "leg", "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "AUTH_G23_20CM")
    _scan_g23(pd.read_csv(gdir / "gate23_shigh.csv"), "strategy", "21_24_nav80", "25_nav80", "26_nav80", "AUTH_G23_SHIGH")
    return clues

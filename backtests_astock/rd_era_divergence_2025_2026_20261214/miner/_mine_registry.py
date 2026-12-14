#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_mine_registry.py — Mine F001..F076 historical registry & backtest CSVs for 2025+2026 dual-year winners dragged by 21-24."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import pandas as pd

from _miner_common import SIM, is_fin_forbidden


def load_registry_map() -> dict[str, dict[str, Any]]:
    reg_path = SIM / "factor_lab/FACTOR_REGISTRY.jsonl"
    out: dict[str, dict[str, Any]] = {}
    with open(reg_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["fid"]] = r
    return out


def mine_f004_f039(reg: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    clues: list[dict[str, Any]] = []
    for fdir in sorted(glob.glob(str(SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/*/F0*"))):
        fid = Path(fdir).name
        meta = reg.get(fid, {})
        fname = meta.get("name", fid)
        if is_fin_forbidden(fname) or is_fin_forbidden(meta.get("summary", "")):
            continue
        # 1) Gate 2+3 10cm
        p10 = Path(fdir) / "gate23_10cm.csv"
        if p10.exists():
            df = pd.read_csv(p10)
            for strat, g in df.groupby("strategy"):
                b = g[g["variant"].isin(["00_BASE", "BASE"])]
                if b.empty:
                    continue
                c26 = "26_nav80" if "26_nav80" in b.columns else "26a_nav80"
                b21, b25, b26 = float(b["21_24_nav80"].iloc[0]), float(b["25_nav80"].iloc[0]), float(b[c26].iloc[0])
                best = None
                for _, r in g[~g["variant"].isin(["00_BASE", "BASE"])].iterrows():
                    v21, v25, v26 = float(r["21_24_nav80"]), float(r["25_nav80"]), float(r[c26])
                    if v25 > b25 * 1.005 and v26 > b26 * 1.005:
                        sc = (v25 / max(b25, 1e-6)) * (v26 / max(b26, 1e-6))
                        if best is None or sc > best["score"]:
                            best = {
                                "source": "REGISTRY_G23_10CM", "fid": fid, "factor": fname, "strategy": strat,
                                "variant": str(r["variant"]), "verdict": meta.get("verdict", ""),
                                "b21": round(b21, 2), "v21": round(v21, 2), "b25": round(b25, 2), "v25": round(v25, 2),
                                "b26": round(b26, 2), "v26": round(v26, 2),
                                "drop_n": int(r.get("drop_n", 0) or 0), "add_n": int(r.get("add_n", 0) or 0),
                                "dead_reason": meta.get("summary", ""), "score": sc,
                            }
                if best and best["v21"] <= best["b21"] * 1.02:
                    clues.append(best)
        # 2) Gate 2+3 20cm (filter L1 Trap T9 unless REV/ALT or beats THR_67 4.24x/2.88x)
        p20 = Path(fdir) / "gate23_20cm.csv"
        if p20.exists():
            df = pd.read_csv(p20)
            cs = "scope" if "scope" in df.columns else "leg"
            cv = "scheme" if "scheme" in df.columns else "variant"
            for strat, g in df.groupby(cs):
                b = g[g[cv].isin(["00_BASE", "BASE"])]
                if b.empty:
                    continue
                b21, b25, b26 = float(b["Y21_24_nav80x"].iloc[0]), float(b["Y2025_nav80x"].iloc[0]), float(b["OOS_2026_nav80x"].iloc[0])
                best = None
                for _, r in g[~g[cv].isin(["00_BASE", "BASE"])].iterrows():
                    sch = str(r[cv])
                    v21, v25, v26 = float(r["Y21_24_nav80x"]), float(r["Y2025_nav80x"]), float(r["OOS_2026_nav80x"])
                    if "L1" in str(strat) and sch.startswith("POS") and not (v25 > 4.24 and v26 > 2.88):
                        continue
                    if v25 > b25 * 1.005 and v26 > b26 * 1.005:
                        sc = (v25 / max(b25, 1e-6)) * (v26 / max(b26, 1e-6))
                        if best is None or sc > best["score"]:
                            best = {
                                "source": "REGISTRY_G23_20CM", "fid": fid, "factor": fname, "strategy": str(strat),
                                "variant": sch, "verdict": meta.get("verdict", ""),
                                "b21": round(b21, 2), "v21": round(v21, 2), "b25": round(b25, 2), "v25": round(v25, 2),
                                "b26": round(b26, 2), "v26": round(v26, 2),
                                "drop_n": None, "add_n": None,
                                "dead_reason": meta.get("summary", ""), "score": sc,
                            }
                if best and best["v21"] <= best["b21"] * 1.02:
                    clues.append(best)
    return clues

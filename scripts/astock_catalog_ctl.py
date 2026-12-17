#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""astock_catalog_ctl.py — Single-source CLI & consistency checker for ALL astock short-term strategies."""
from __future__ import annotations

import json, sys
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
CAT_PATH = ROOT / "sim-portfolio/data/astock_strategy_catalog.json"
REG_PATH = ROOT / "sim-portfolio/data/s4_strategy_registry.json"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_status() -> int:
    cat = load_json(CAT_PATH)
    by_layer: dict[str, list[dict]] = {}
    for s in cat["strategies"]:
        by_layer.setdefault(s["layer"], []).append(s)
    print(f"=== ASTOCK STRATEGY CATALOG ({cat['version']} | {cat['updated_at']}) ===")
    for lk, ldesc in cat["layers"].items():
        items = sorted(by_layer.get(lk, []), key=lambda x: (x["prio"], x["id"]))
        if not items:
            continue
        print(f"\n[{lk}] {ldesc} ({len(items)}条)")
        for s in items:
            g = "V3_OK" if s["v3_gate"] else "待过V3"
            print(f"  p={s['prio']:4.1f} | {s['id']:20s} | {s['name']:18s} | {s['stage']:18s} | {g:6s} | 让路:{s['yield_policy']} | 适用:{s['effective_period']}")
    return 0


def cmd_check() -> int:
    cat = load_json(CAT_PATH)
    reg = load_json(REG_PATH)
    errs = []
    seen = set()
    reg_main = {s["id"] for s in reg["strategies"] if s.get("account") == "main"}
    cat_main = {s["id"] for s in cat["strategies"] if s["layer"] in ("L1_MAIN_CORE", "L2_MAIN_YIELD") and s["stage"] == "LIVE_PROD"}
    if reg_main != cat_main:
        errs.append(f"MAIN_MISMATCH: registry={sorted(reg_main)} vs catalog={sorted(cat_main)}")
    for s in cat["strategies"]:
        sid = s["id"]
        if sid in seen:
            errs.append(f"DUP_ID: {sid}")
        seen.add(sid)
        if s["stage"] == "LIVE_PROD":
            if not s["v3_gate"]:
                errs.append(f"LIVE_WITHOUT_V3_GATE: {sid}")
            sp = ROOT / s["script"]
            if not sp.exists():
                errs.append(f"MISSING_SCRIPT: {sid} -> {s['script']}")
            esd = str(s.get("effective_start_date") or "")
            if len(esd) != 10 or esd[4] != "-" or esd[7] != "-":
                errs.append(f"MISSING_EFFECTIVE_START_DATE: {sid} -> {esd!r}")
    if errs:
        print("CATALOG CHECK FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    print(f"CATALOG CHECK PASS: {len(cat['strategies'])} strategies, {len(cat_main)} LIVE main matched s4_strategy_registry.json 100%.")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    sys.exit(cmd_check() if cmd == "check" else cmd_status())

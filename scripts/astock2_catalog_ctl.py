#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""astock2_catalog_ctl.py — Single-source CLI & consistency checker for ALL astock2 long-term strategies."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
CAT_PATH = ROOT / "sim-portfolio/data/astock2_strategy_catalog.json"
STATE_PATH = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/v3_live_state.json"
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
REQ_FACTOR_KEYS = ("name", "branch", "weight_or_range", "source_table", "max_null_pct", "valid_range", "fail_code")
REQ_GATE_KEYS = ("gate_id", "expr", "fail_code")


def load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _load_frozen_l54_spec() -> dict[str, Any]:
    if str(V3_DIR) not in sys.path:
        sys.path.insert(0, str(V3_DIR))
    import l46_rules  # noqa: E402
    assert "yfinance" not in sys.modules, "D12 VIOLATION"
    return dict(l46_rules.FROZEN_L54_SPEC)


def cmd_status() -> int:
    cat = load_json(CAT_PATH)
    by_layer: dict[str, list[dict[str, Any]]] = {}
    for s in cat["strategies"]:
        by_layer.setdefault(s["layer"], []).append(s)
    print(f"=== ASTOCK2 STRATEGY CATALOG ({cat['version']} | {cat['updated_at']}) ===")
    for lk, ldesc in cat["layers"].items():
        items = sorted(by_layer.get(lk, []), key=lambda x: (float(x.get("prio", 99)), str(x["id"])))
        if not items:
            continue
        print(f"\n[{lk}] {ldesc} ({len(items)}条)")
        for s in items:
            nf = len(s.get("required_factors") or [])
            ng = len(s.get("required_gates") or [])
            fg = f"F={nf}/G={ng}" if s["stage"] == "LIVE_PROD" else "-"
            print(f"  p={float(s.get('prio', 99)):4.1f} | {s['id']:26s} | {s['stage']:20s} | {fg:9s} | {s.get('effective_period', '')} | {s['name']}")
    return 0


def cmd_factors(target_id: str | None = None) -> int:
    cat = load_json(CAT_PATH)
    lives = [s for s in cat["strategies"] if s["stage"] == "LIVE_PROD" and (not target_id or s["id"] == target_id)]
    if not lives:
        print(f"NO LIVE_PROD MATCH FOR: {target_id}")
        return 1
    for s in lives:
        rf = s.get("required_factors") or []
        rg = s.get("required_gates") or []
        print(f"\n=== [{s['id']}] {s['name']} | branch={s.get('branch_code')} | factors={len(rf)} | gates={len(rg)} ===")
        for f in rf:
            print(f"  [F] {f['name']:26s} | br={f['branch']:6s} | w={f['weight_or_range']:34s} | null<={f['max_null_pct']} | {f['fail_code']} | src={f['source_table']}")
        for g in rg:
            print(f"  [G] {g['gate_id']:22s} | {g['fail_code']:28s} | {g['expr']}")
    return 0


def cmd_check() -> int:
    cat = load_json(CAT_PATH)
    state = load_json(STATE_PATH)
    spec = _load_frozen_l54_spec()
    errs: list[str] = []
    seen: set[str] = set()
    live_ids: list[str] = []
    retired_ids: set[str] = set()

    if cat.get("version") != "L5.4" or cat.get("spec_symbol") != "FROZEN_L54_SPEC":
        errs.append(f"CATALOG_VERSION_MISMATCH: {cat.get('version')} / {cat.get('spec_symbol')}")
    if state.get("strategy_version") != "L5.4" or state.get("strategy_spec") != "L54_POL_HYB_POLPURE_15D" or state.get("architecture") != "SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D":
        errs.append(f"LIVE_STATE_ARCH_MISMATCH: {state.get('strategy_version')} / {state.get('strategy_spec')} / {state.get('architecture')}")
    if "slot1_is_filler" not in state or "causal_yield_pending" not in state:
        errs.append("LIVE_STATE_MISSING_L54_FIELDS")
    if (state.get("slot1") or {}).get("capital_pct") != 100 or (state.get("slot2") or {}).get("enabled", True):
        errs.append("LIVE_STATE_SLOT_NOT_SINGLE_100")
    if spec.get("strategy_version") != state.get("strategy_version") or spec.get("model_id") != "L54_POL_HYB_POLPURE_15D":
        errs.append(f"SPEC_STATE_MISMATCH: spec={spec.get('strategy_version')}/{spec.get('model_id')}")
    if not (spec.get("disable_rot") is True and spec.get("l53_enabled") is True and spec.get("l53_nonpol_miss2_veto_enabled") is True and spec.get("l53_pol_t4_penalty_enabled") is True):
        errs.append("SPEC_L53_FLAGS_INVALID")
    if not (spec.get("l54_filler_enabled") is True and spec.get("l54_causal_yield_enabled") is True and spec.get("enable_dm_lasa5") is False):
        errs.append("SPEC_L54_FLAGS_INVALID")
    if not (spec.get("nonpol_vol1d_veto_enabled") is True and spec.get("pb_dma20_band_enabled") is True and spec.get("zsxq_crowd_enabled") is False):
        errs.append("SPEC_L51_L52_FLAGS_INVALID")

    for s in cat.get("strategies", []):
        sid = str(s["id"])
        if sid in seen:
            errs.append(f"DUP_ID: {sid}")
        seen.add(sid)
        sp = ROOT / str(s["script"])
        if not sp.exists():
            errs.append(f"MISSING_SCRIPT: {sid} -> {s['script']}")
        if s.get("layer") == "RETIRED" or s.get("stage") == "RETIRED":
            retired_ids.add(sid)
            if s.get("stage") != "RETIRED" or s.get("layer") != "RETIRED":
                errs.append(f"RETIRED_LAYER_STAGE_MISMATCH: {sid}")
        if s.get("stage") == "LIVE_PROD":
            live_ids.append(sid)
            if s.get("layer") != "L1_MAIN_CORE":
                errs.append(f"LIVE_NOT_IN_L1: {sid}")
            rf = s.get("required_factors") or []
            rg = s.get("required_gates") or []
            if not rf or not rg:
                errs.append(f"EMPTY_MANIFEST: {sid} factors={len(rf)} gates={len(rg)}")
            for f in rf:
                if any(k not in f for k in REQ_FACTOR_KEYS):
                    errs.append(f"BAD_FACTOR_SCHEMA: {sid}.{f.get('name')}")
            for g in rg:
                if any(k not in g for k in REQ_GATE_KEYS):
                    errs.append(f"BAD_GATE_SCHEMA: {sid}.{g.get('gate_id')}")

    expected_live = {"l53_pol", "l53_us", "l53_sg", "l53_pb", "l53_track_guard", "l54_polpure_filler"}
    if set(live_ids) != expected_live:
        errs.append(f"LIVE_BRANCH_SET_MISMATCH: got={sorted(live_ids)} expected={sorted(expected_live)}")
    if "l51_wideband_backup" not in retired_ids:
        errs.append("L51_WIDEBAND_NOT_RETIRED")
    for s in cat.get("strategies", []):
        if s.get("id") in ("l53_pol", "l53_us", "l53_sg", "l53_pb"):
            if any(f.get("name") == "lhb_lasa_5d_max" for f in (s.get("required_factors") or [])):
                errs.append(f"RETIRED_FACTOR_IN_LIVE: {s['id']}.lhb_lasa_5d_max")
    if not spec.get("disable_rot", False):
        errs.append("RETIRED_ACTIVE_IN_SPEC: rot_v1 (disable_rot=False)")
    if spec.get("zsxq_crowd_enabled", False):
        errs.append("RETIRED_ACTIVE_IN_SPEC: zsxq_crowd140_cap (zsxq_crowd_enabled=True)")

    if errs:
        print("ASTOCK2 CATALOG CHECK FAILED:")
        for e in errs:
            print("  -", e)
        return 1
    tot_f = sum(len(s.get("required_factors") or []) for s in cat["strategies"] if s["stage"] == "LIVE_PROD")
    tot_g = sum(len(s.get("required_gates") or []) for s in cat["strategies"] if s["stage"] == "LIVE_PROD")
    print(f"ASTOCK2 CATALOG CHECK PASS: {len(cat['strategies'])} strategies | {len(live_ids)} LIVE_PROD ({tot_f} factors, {tot_g} gates) | {len(retired_ids)} RETIRED locked | v3_live_state=L5.4 & FROZEN_L54_SPEC=L54_POL_HYB_POLPURE_15D 100% matched.")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "check":
        sys.exit(cmd_check())
    if cmd == "factors":
        sys.exit(cmd_factors(sys.argv[2] if len(sys.argv) > 2 else None))
    sys.exit(cmd_status())

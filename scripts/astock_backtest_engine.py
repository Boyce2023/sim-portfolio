#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""astock_backtest_engine.py — Single catalog-driven, fail-closed S6.2+ backtest guard & loader."""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Any
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
CAT_PATH = SIM / "data/astock_strategy_catalog.json"
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from load_s62_backtest_ssot import SSOT_TRADES_CSV, load_s62_ssot  # noqa: E402


def load_catalog_rules() -> dict[str, Any]:
    """Read live version, active main strategies, priority map, names, and effective_start_date from catalog."""
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    live_main = [s for s in cat["strategies"] if s["layer"] in ("L1_MAIN_CORE", "L2_MAIN_YIELD") and s["stage"] == "LIVE_PROD"]
    return {
        "version": str(cat["version"]),
        "live_main_ids": {s["id"] for s in live_main},
        "prio_map": {s["id"]: float(s["prio"]) for s in live_main},
        "name_map": {s["id"]: str(s["name"]) for s in cat["strategies"]},
        "start_map": {s["id"]: str(s["effective_start_date"]) for s in cat["strategies"]},
    }


def _norm_sid(row: dict[str, Any]) -> str:
    sid = str(row.get("sid") or row.get("exact_sid") or "")
    st = str(row.get("strategy") or row.get("cn_strategy") or "")
    if sid == "tier2_fill" or not sid:
        if st in ("Duli4b", "独立四板"):
            return "s_duli_4b"
        if st in ("Abn_1s", "S4_Pure", "C3_A14") or st.startswith("控异动"):
            return "s_abn12"
        if st in ("s_a2_tech_top2_yield", "astock2科技Top2让位"):
            return "s_a2_tech_top2_yield"
    return sid


def validate_pool_and_ledger(
    pool_df: pd.DataFrame,
    t2_df: pd.DataFrame | None,
    ledger_df: pd.DataFrame | None,
    win_start: str,
    win_end: str,
    allow_ablation_drop: set[str] | None = None,
    ssot_version: str | None = None,
) -> dict[str, Any]:
    """Hard fail-closed parity gate: strategy completeness, effective window, zero opaque labels, zero overlaps."""
    rules = load_catalog_rules()
    errs: list[str] = []
    if ssot_version is not None and str(ssot_version) != rules["version"]:
        errs.append(f"VERSION_DRIFT: ssot={ssot_version} != catalog={rules['version']}")

    # 1. Check effective_start_date across candidate pools
    comb_parts = [d for d in (pool_df, t2_df) if d is not None and not d.empty]
    seen_sids: set[str] = set()
    for part in comb_parts:
        for r in part.to_dict("records"):
            bd = str(r.get("buy_date", ""))[:10]
            if not (win_start <= bd <= win_end):
                continue
            sid = _norm_sid(r)
            seen_sids.add(sid)
            esd = rules["start_map"].get(sid)
            if esd and bd < esd:
                errs.append(f"OUT_OF_WINDOW_POOL: {sid} buy_date={bd} < effective_start_date={esd} ({r.get('code6')})")

    # 2. Check active strategy completeness for strategies active in this window
    allowed = allow_ablation_drop or set()
    for sid in sorted(rules["live_main_ids"]):
        esd = rules["start_map"].get(sid, "2021-11-16")
        if esd <= win_end and sid not in seen_sids and sid not in allowed:
            # Allow sparse permanent strategies (e.g. s_fangong) to have 0 triggers in short windows; hard-require Tier-0/Tier-2/core in >=180d windows
            if (pd.Timestamp(win_end) - pd.Timestamp(max(win_start, esd))).days >= 45 and sid in ("s_5ban", "s_duli_kayidong", "s_duli_4b", "s_abn12", "s_3to4", "s_1to2", "s_20cm_l4_v11", "s_20cm_l2_inst"):
                errs.append(f"MISSING_LIVE_STRATEGY: {sid} (effective>={esd}) absent in {win_start}..{win_end}")

    # 3. Ledger checks: zero opaque tier2_fill, zero untrig, zero out-of-window, zero date overlap
    if ledger_df is not None and not ledger_df.empty:
        lg = ledger_df.copy()
        lg["buy_date"] = lg["buy_date"].astype(str).str[:10]
        lg["exit_date"] = lg["exit_date"].astype(str).str[:10]
        lg = lg[(lg["buy_date"] >= win_start) & (lg["buy_date"] <= win_end)].sort_values(["buy_date", "buy_hhmm"] if "buy_hhmm" in lg.columns else ["buy_date"]).reset_index(drop=True)
        if "is_untrig" in lg.columns and int(lg["is_untrig"].astype(bool).sum()) > 0:
            errs.append(f"UNTRIG_LEAK: {int(lg['is_untrig'].astype(bool).sum())} rows")
        for idx, r in enumerate(lg.to_dict("records")):
            cn = str(r.get("cn_strategy") or r.get("strategy") or r.get("sid") or "")
            if cn == "tier2_fill" or not cn:
                errs.append(f"OPAQUE_LABEL: {r.get('buy_date')} {r.get('code6')} label={cn!r}")
            sid = _norm_sid(r)
            esd = rules["start_map"].get(sid)
            if esd and str(r["buy_date"])[:10] < esd:
                errs.append(f"OUT_OF_WINDOW_LEDGER: {sid} buy_date={r['buy_date']} < {esd}")
            if idx > 0 and str(r["buy_date"])[:10] < str(lg.loc[idx - 1, "exit_date"])[:10]:
                errs.append(f"DATE_OVERLAP: {r['buy_date']} < prev_exit={lg.loc[idx - 1, 'exit_date']}")

    if errs:
        raise AssertionError("ASTOCK_BACKTEST_GUARD_FAIL:\n  - " + "\n  - ".join(errs[:15]))
    return {"ok": True, "version": rules["version"], "seen_sids": sorted(seen_sids), "n_ledger": 0 if ledger_df is None else len(ledger_df)}


def audit_factor_drop_symmetry(full_cand_df: pd.DataFrame, score_col: str, delta_col: str, thr: float, gate_col: str | None = None) -> dict[str, Any]:
    """Force two-sided check when dropping any factor (catches below-thr promotions missed on passed-only pools)."""
    d = full_cand_df.copy()
    if gate_col and gate_col in d.columns:
        d = d[d[gate_col].astype(bool)].copy()
    sc0 = pd.to_numeric(d[score_col], errors="coerce")
    sc1 = sc0 - pd.to_numeric(d[delta_col], errors="coerce").fillna(0.0)
    prom = d[(sc0 < thr) & (sc1 >= thr)]
    drop = d[(sc0 >= thr) & (sc1 < thr)]
    return {"n_checked": len(d), "n_promoted": len(prom), "n_dropped": len(drop), "promoted_df": prom, "dropped_df": drop}

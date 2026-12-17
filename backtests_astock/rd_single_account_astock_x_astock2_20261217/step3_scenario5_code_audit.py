#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_scenario5_code_audit.py — Read-only verification of Scenario 5 (T+0 can_use=0 / manual_astock2_park) across QMT & scripts."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SCRIPTS_DIR = SIM / "scripts"
QMT_SRC = SIM / "qmt/v25_modular/src"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def run_audit() -> dict[str, Any]:
    import v231_auto_signal_json_emitter as em
    import s45_morning_watchlist_helper as wl
    import s45_eod_closeout as eod

    findings: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Case A: Same-day T+0 manual buy of astock2 stock (snap_dt == trade_date, volume=4000, can_use=0)
        snap_t0 = {
            "date": "2026-12-17",
            "updated_at": "2026-12-17 10:40:00",
            "broker_online": True,
            "account": {"available": 1000.0, "balance": 200000.0},
            "positions": [{"code": "600988.SH", "name": "赤峰黄金", "volume": 4000, "can_use": 0}],
        }
        empty_plan = tmp / "missing_tomorrow_sell_plan.json"
        sell_t0, meta_t0 = em.build_sell_params("2026-12-17", sell_plan_path=empty_plan, snapshot=snap_t0)
        findings.append({
            "case": "A_T0_same_day_manual_buy_can_use_0",
            "sell_code": sell_t0.get("SELL_CODE"),
            "missing_codes": meta_t0.get("sell_guard_missing_codes"),
            "note": meta_t0.get("sell_plan_note"),
            "pass_no_false_alarm": (sell_t0.get("SELL_CODE") == "" and meta_t0.get("sell_guard_missing_codes") == []),
        })

        # Case B: EOD 15:01 check after T+0 manual buy of astock2 (next_td = 2026-12-18, snap_dt = 2026-12-17, can_use=0)
        snap_p = tmp / "live_account_snapshot.json"
        snap_p.write_text(json.dumps(snap_t0, ensure_ascii=False), encoding="utf-8")
        guard_eod = wl.check_live_sell_plan_guard("2026-12-18", bridge_dir=tmp)
        findings.append({
            "case": "B_EOD_1501_next_day_guard_without_plan",
            "guard_status": guard_eod.get("status"),
            "held_codes": guard_eod.get("held_codes"),
            "missing_codes": guard_eod.get("missing_codes"),
            "note": guard_eod.get("note"),
            "gap_detected": "EOD sees T+0 stock for T+1 and flags RED, but does NOT auto-create manual_astock2_park plan",
        })

        # Case C: T+1 morning with unplanned astock2 stock (volume=4000, can_use=4000, no tomorrow_sell_plan)
        snap_t1_unplanned = {
            "date": "2026-12-18",
            "updated_at": "2026-12-18 09:20:00",
            "broker_online": True,
            "account": {"available": 1000.0, "balance": 200000.0},
            "positions": [{"code": "600988.SH", "name": "赤峰黄金", "volume": 4000, "can_use": 4000}],
        }
        sell_t1_u, meta_t1_u = em.build_sell_params("2026-12-18", sell_plan_path=empty_plan, snapshot=snap_t1_unplanned)
        findings.append({
            "case": "C_T1_unplanned_astock2_no_tomorrow_sell_plan",
            "sell_code": sell_t1_u.get("SELL_CODE"),
            "missing_codes": meta_t1_u.get("sell_guard_missing_codes"),
            "has_sell_guard_missing_red": ("600988" in (meta_t1_u.get("sell_guard_missing_codes") or [])),
            "gap_detected": "If Buwen bought astock2 intraday and forgot tomorrow_sell_plan.json, emitter flags RED instead of auto-parking as manual_astock2_park",
        })

        # Case D: T+1 morning WITH manual_park tomorrow_sell_plan (yield_on_any_buy=True) & NO S6.1 buy
        plan_park = tmp / "tomorrow_sell_plan.json"
        plan_park.write_text(json.dumps({
            "plan_date": "2026-12-18",
            "SELL_CODE": "600988.SH",
            "SELL_STRATEGY": "s_5ban",
            "SELL_PRE_CLOSE": 39.00,
            "yield_on_any_buy": True,
            "manual_park": True,
            "buy_date": "2026-12-17",
        }, ensure_ascii=False), encoding="utf-8")
        sell_t1_p, meta_t1_p = em.build_sell_params("2026-12-18", sell_plan_path=plan_park, snapshot=snap_t1_unplanned)
        buy_none = em.default_buy_params()
        pick_none = {"strategy": ""}
        b1, s1, pm1, sm1 = em.apply_0925_conditional_yield(
            buy_none, sell_t1_p, pick_none, meta_t1_p, trade_date="2026-12-18",
            snapshot=snap_t1_unplanned, sell_plan_path=plan_park,
        )
        findings.append({
            "case": "D_T1_manual_park_with_no_buy",
            "yield_action": sm1.get("yield_action"),
            "sell_0925_cut_below": s1.get("SELL_0925_CUT_BELOW"),
            "sell_1455_mode": s1.get("SELL_1455_MODE"),
            "sell_guard_start_hhmm": s1.get("SELL_GUARD_START_HHMM"),
            "pass_protected_all_day": (s1.get("SELL_0925_CUT_BELOW") == 0.0 and s1.get("SELL_1455_MODE") == "NONE" and s1.get("SELL_GUARD_START_HHMM") == 0),
        })

        # Case E: T+1 morning WITH manual_park & non-whitelist or weak S6.1 buy (currently STILL yields unconditionally!)
        sell_t1_p2, meta_t1_p2 = em.build_sell_params("2026-12-18", sell_plan_path=plan_park, snapshot=snap_t1_unplanned)
        buy_abn = {**em.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_abn12", "BUY_CODE": "000001.SZ"}
        pick_abn = {"strategy": "s_abn12"}
        b2, s2, pm2, sm2 = em.apply_0925_conditional_yield(
            buy_abn, sell_t1_p2, pick_abn, meta_t1_p2, trade_date="2026-12-18",
            snapshot=snap_t1_unplanned, sell_plan_path=plan_park,
        )
        findings.append({
            "case": "E_T1_manual_park_vs_s_abn12_current_behavior",
            "yield_action": sm2.get("yield_action"),
            "sell_0925_cut_below": s2.get("SELL_0925_CUT_BELOW"),
            "gap_detected": "Currently yield_on_any_buy=True yields to ALL strategies incl. s_abn12/20cm/all BREAKOUT and ignores astock2 strong state!",
        })

        # Case F: Static inspection of QMT 04_sell_guard.py can_use==0 protection & s45_eod_closeout.py
        sg_text = (QMT_SRC / "04_sell_guard.py").read_text(encoding="utf-8", errors="ignore")
        eod_text = (SCRIPTS_DIR / "s45_eod_closeout.py").read_text(encoding="utf-8", errors="ignore")
        d4b_text = (SCRIPTS_DIR / "duli_4b_tail_scanner.py").read_text(encoding="utf-8", errors="ignore")
        findings.append({
            "case": "F_static_QMT_EOD_D4B_boundary_audit",
            "qmt_has_can_use_0_stop_sell": ("eff_shares <= 0" in sg_text and "可卖股数为0(T+1冻结或无持仓), 停止卖出" in sg_text),
            "eod_has_manual_park_role_tag": ("manual_park_or_unplanned" in eod_text),
            "eod_auto_emits_manual_astock2_park_plan": ("manual_astock2_park" in eod_text),
            "d4b_blocks_when_holding_manual_park": ("n_pos == 0" in d4b_text and "allow_swap_manual_park" not in d4b_text),
        })

    out = {"scenario_5_audit": findings}
    (OUT_DIR / "scenario5_code_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    run_audit()

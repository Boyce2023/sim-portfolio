#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""S4.5 EOD closeout marker writer (replaces retired quant_4bucket_engine reconcile for eod_done)."""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SIM_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import s45_morning_watchlist_helper as wl_helper  # noqa: E402

EOD_DONE_DIR = SIM_DIR / "data" / "eod_done"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"


def _next_weekday(dt: datetime.date) -> str:
    nxt = dt + datetime.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += datetime.timedelta(days=1)
    return nxt.isoformat()


def run_eod_closeout(trade_date: str | None = None, dry_run: bool = False) -> dict:
    now = datetime.datetime.now().astimezone()
    td_obj = datetime.date.fromisoformat(trade_date) if trade_date else now.date()
    if td_obj.weekday() >= 5 and not dry_run:
        return {"status": "SKIP_WEEKEND", "trade_date": td_obj.isoformat()}
    next_td = _next_weekday(td_obj)
    guard = wl_helper.check_live_sell_plan_guard(next_td, bridge_dir=BRIDGE_DIR)

    pf_path = SIM_DIR / "portfolio_state.json"
    sim_pos_cnt = 0
    if pf_path.exists():
        try:
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            sim_pos_cnt = len(((pf.get("accounts") or {}).get("a_share") or {}).get("positions") or {})
        except Exception:
            sim_pos_cnt = -1

    summary = {
        "trade_date": td_obj.isoformat(),
        "next_trade_date": next_td,
        "engine": "S4.5_eod_closeout",
        "written_at": now.isoformat(timespec="seconds"),
        "live_held_codes": guard.get("held_codes") or [],
        "sell_plan_guard_status": guard.get("status"),
        "sell_plan_guard_note": guard.get("note"),
        "sim_a_share_positions": sim_pos_cnt,
    }
    if not dry_run:
        EOD_DONE_DIR.mkdir(parents=True, exist_ok=True)
        ymd = td_obj.strftime("%Y%m%d")
        (EOD_DONE_DIR / f"{ymd}_close.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (EOD_DONE_DIR / ymd).write_text(f"{now.isoformat(timespec='seconds')} s45_ok\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="S4.5 EOD closeout marker writer")
    ap.add_argument("--date", default="", help="Override YYYY-MM-DD")
    ap.add_argument("--dry-run", action="store_true", help="Check only, do not write eod_done")
    args = ap.parse_args()
    res = run_eod_closeout(trade_date=args.date or None, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""S4.5 EOD closeout marker writer (replaces retired quant_4bucket_engine reconcile for eod_done)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import threading
import uuid
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SIM_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day  # noqa: E402
import s45_morning_watchlist_helper as wl_helper  # noqa: E402

EOD_DONE_DIR = SIM_DIR / "data" / "eod_done"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"
REAL_SSOT_PATH = SIM_DIR / "data" / "real_account_18890995_ssot.json"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _norm_c6(code: object) -> str:
    raw = str(code or "").strip().upper().split(".")[0]
    return raw.zfill(6) if raw.isdigit() else ""


def _compute_real_ssot_parity(live_held_codes: list[str], ssot_path: Path = REAL_SSOT_PATH) -> str:
    if not ssot_path.exists():
        return "SSOT_MISSING"
    try:
        ssot = json.loads(ssot_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN s45_eod_closeout] 读取 {ssot_path} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return "SSOT_MISSING"
    if not isinstance(ssot, dict):
        return "SSOT_MISSING"
    ssot_codes: set[str] = set()
    pos_all = ssot.get("positions_all")
    if isinstance(pos_all, list) and pos_all:
        for p in pos_all:
            if isinstance(p, dict) and int(p.get("volume", 1) or 0) > 0:
                c6 = _norm_c6(p.get("code"))
                if c6:
                    ssot_codes.add(c6)
    elif isinstance(ssot.get("position"), dict):
        p0 = ssot["position"]
        if int(p0.get("volume", 1) or 0) > 0:
            c6 = _norm_c6(p0.get("code"))
            if c6:
                ssot_codes.add(c6)
    live_codes = {c for c in (_norm_c6(x) for x in live_held_codes) if c}
    return "MATCH" if ssot_codes == live_codes else "MISMATCH"


def run_eod_closeout(trade_date: str | None = None, dry_run: bool = False) -> dict:
    now = datetime.datetime.now().astimezone()
    td_obj = datetime.date.fromisoformat(trade_date) if trade_date else now.date()
    if (not is_cn_trading_day(td_obj)) and (not dry_run):
        status = "SKIP_WEEKEND" if td_obj.weekday() >= 5 else "SKIP_HOLIDAY"
        return {"status": status, "trade_date": td_obj.isoformat()}
    next_td = next_cn_trading_day(td_obj)
    guard = wl_helper.check_live_sell_plan_guard(next_td, bridge_dir=BRIDGE_DIR)

    pf_path = SIM_DIR / "portfolio_state.json"
    sim_pos_cnt = 0
    if pf_path.exists():
        try:
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            sim_pos_cnt = len(((pf.get("accounts") or {}).get("a_share") or {}).get("positions") or {})
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 读取 {pf_path} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
            sim_pos_cnt = -1

    live_held_codes = guard.get("held_codes") or []
    summary = {
        "trade_date": td_obj.isoformat(),
        "next_trade_date": next_td,
        "engine": "S4.5_eod_closeout",
        "written_at": now.isoformat(timespec="seconds"),
        "live_held_codes": live_held_codes,
        "real_ssot_parity": _compute_real_ssot_parity(live_held_codes),
        "sell_plan_guard_status": guard.get("status"),
        "sell_plan_guard_note": guard.get("note"),
        "sim_a_share_positions": sim_pos_cnt,
    }
    if not dry_run:
        EOD_DONE_DIR.mkdir(parents=True, exist_ok=True)
        ymd = td_obj.strftime("%Y%m%d")
        _atomic_write_text(
            EOD_DONE_DIR / f"{ymd}_close.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        _atomic_write_text(EOD_DONE_DIR / ymd, f"{now.isoformat(timespec='seconds')} s45_ok\n")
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

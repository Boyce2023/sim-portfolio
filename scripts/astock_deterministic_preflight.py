#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-token deterministic premarket/EOD health & data preflight CLI for astock.

Checks: (1) 5 premarket caches date alignment, (2) QMT heartbeat & live account snapshot,
(3) tomorrow_sell_plan.json schema + sell_plan_guard, (4) latest eod_done receipt,
and publishes objective A-share market facts to isolated_cache_hub(domain="ashare", ttl=24h).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent.parent
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"
EOD_DONE_DIR = DATA_DIR / "eod_done"

for _p in (str(ROOT), str(SIM_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day, prev_cn_trading_day  # noqa: E402
from infra import isolated_cache_hub as cache_hub  # noqa: E402
import s45_morning_watchlist_helper as wl_helper  # noqa: E402
from infra import session_bus_ack as bus_ack  # noqa: E402

PREMARKET_CACHES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("1to2_premarket_cache.json", ("d1_date", "sig_date")),
    ("2to3_premarket_cache.json", ("sig_date", "data_as_of_date")),
    ("3to4_premarket_cache.json", ("d3_date", "data_as_of_date", "sig_date")),
    ("4to5_premarket_cache.json", ("sig_date", "data_as_of_date")),
    ("high_dragon_premarket_cache.json", ("as_of_d1", "sig_date")),
)
SELL_PLAN_REQ_KEYS: tuple[str, ...] = (
    "schema", "plan_date", "generated_at", "account_id", "positions", "SELL_CODE", "SELL_STRATEGY",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _resolve_dates(as_of: str | None, mode: str) -> tuple[str, str]:
    now = datetime.datetime.now().astimezone()
    d = datetime.date.fromisoformat(as_of) if as_of else now.date()
    if is_cn_trading_day(d):
        if mode == "eod" or (mode == "auto" and now.hour >= 15):
            sig_d = d.isoformat()
        else:
            sig_d = prev_cn_trading_day(d)
    else:
        sig_d = prev_cn_trading_day(d)
    return sig_d, next_cn_trading_day(datetime.date.fromisoformat(sig_d))


def _check_premarket_caches(sig_date: str) -> dict[str, Any]:
    dates: dict[str, str] = {}
    stale: list[str] = []
    for fname, keys in PREMARKET_CACHES:
        obj = _read_json(DATA_DIR / fname)
        found = ""
        if obj is not None:
            for k in keys:
                val = str(obj.get(k) or "").strip()[:10]
                if val:
                    found = val
                    break
        dates[fname.replace("_premarket_cache.json", "")] = found or "MISSING"
        if found != sig_date:
            stale.append(f"{fname}={found or 'MISSING'}")
    return {"ok": not stale, "expected_sig": sig_date, "dates": dates, "stale": stale}


def _check_qmt_snapshot() -> dict[str, Any]:
    snap = _read_json(BRIDGE_DIR / "live_account_snapshot.json")
    log_p = BRIDGE_DIR / "s4_live.log"
    log_ts = (
        datetime.datetime.fromtimestamp(log_p.stat().st_mtime).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        if log_p.exists() else ""
    )
    if snap is None:
        return {"ok": False, "broker_online": False, "account_id": "", "updated_at": "", "held_codes": [], "log_mtime": log_ts}
    raw_acct = snap.get("account")
    acct: dict[str, Any] = raw_acct if isinstance(raw_acct, dict) else {}
    bal = float(acct.get("balance") or 0.0)
    avail = float(acct.get("available") or 0.0)
    held: list[str] = []
    odd_lots = 0
    for p in (snap.get("positions") or []):
        if not isinstance(p, dict):
            continue
        vol = int(p.get("volume") or 0)
        if vol >= 100:
            held.append(str(p.get("code") or "").split(".")[0].zfill(6))
        elif vol > 0:
            odd_lots += 1
    acct_id = str(snap.get("account_id") or "").strip()
    online = bool(snap.get("broker_online"))
    return {
        "ok": online and acct_id == "18890995",
        "broker_online": online,
        "account_id": acct_id,
        "updated_at": str(snap.get("updated_at") or ""),
        "cash_pct": round(avail / bal * 100.0, 2) if bal > 0 else 0.0,
        "held_codes": held,
        "odd_lots": odd_lots,
        "log_mtime": log_ts,
    }


def _check_sell_plan(buy_date: str) -> dict[str, Any]:
    plan = _read_json(BRIDGE_DIR / "tomorrow_sell_plan.json")
    missing_keys = [k for k in SELL_PLAN_REQ_KEYS if (plan is None or k not in plan)]
    guard = wl_helper.check_live_sell_plan_guard(buy_date, bridge_dir=BRIDGE_DIR)
    guard_status = str(guard.get("status") or "RED")
    return {
        "ok": (not missing_keys) and guard_status in ("GREEN", "OK"),
        "plan_date": str(plan.get("plan_date") or "") if plan else "",
        "missing_keys": missing_keys,
        "guard_status": guard_status,
        "missing_codes": list(guard.get("missing_codes") or []),
    }


def _check_eod_done(sig_date: str) -> dict[str, Any]:
    ymd = sig_date.replace("-", "")
    flag_ok = (EOD_DONE_DIR / ymd).exists()
    close_obj = _read_json(EOD_DONE_DIR / f"{ymd}_close.json")
    return {
        "ok": flag_ok and close_obj is not None,
        "sig_date": sig_date,
        "flag_exists": flag_ok,
        "guard_status": str(close_obj.get("sell_plan_guard_status") or "") if close_obj else "",
        "ssot_parity": str(close_obj.get("real_ssot_parity") or "") if close_obj else "",
    }


def _collect_objective_market_facts(sig_date: str, buy_date: str) -> dict[str, Any]:
    """Read objective A-share market breadth/turnover facts only (zero valuation keys, zero AI opinions)."""
    s44 = _read_json(DATA_DIR / "s44_morning_latest.json") or {}
    raw_macro = s44.get("macro_switches")
    macro: dict[str, Any] = raw_macro if isinstance(raw_macro, dict) else {}
    raw_core30 = s44.get("s_core30_ma5_sub_account")
    core30: dict[str, Any] = raw_core30 if isinstance(raw_core30, dict) else {}
    t1_cache = _read_json(DATA_DIR / "shadow_4piece_t1_cache.json") or {}
    raw_mkt = t1_cache.get("mkt")
    mkt: dict[str, Any] = raw_mkt if isinstance(raw_mkt, dict) else {}
    raw_health = s44.get("health")
    health: dict[str, Any] = raw_health if isinstance(raw_health, dict) else {}
    return {
        "sig_date": sig_date,
        "buy_date": buy_date,
        "mkt_amt_t": round(float(macro.get("mkt_amt_t") or 0.0), 4),
        "mkt_amt_ratio_20d": round(float(macro.get("mkt_amt_ratio_20d") or 0.0), 4),
        "t1_adv_pct": round(float(core30.get("t1_adv_pct") or 0.0), 2),
        "zt_total": int(round(float(mkt.get("L1_zt_cnt_t1") or 0.0))),
        "zt_10cm": int(round(float(mkt.get("mkt10_zt_est_t1") or 0.0))),
        "zt_20cm": int(round(float(mkt.get("mkt20_zt_cnt_t1") or 0.0))),
        "dt_total": int(round(float(mkt.get("L1_dt_cnt_t1") or 0.0))),
        "max_board": int(round(float(mkt.get("L1_max_board_t1") or 0.0))),
        "s44_red_cnt": int(health.get("red_cnt") or 0),
        "captured_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def run_preflight(mode: str = "auto", as_of: str | None = None, post_bus: bool = False) -> dict[str, Any]:
    sig_date, buy_date = _resolve_dates(as_of, mode)
    caches = _check_premarket_caches(sig_date)
    qmt = _check_qmt_snapshot()
    sell_plan = _check_sell_plan(buy_date)
    eod = _check_eod_done(sig_date)
    facts = _collect_objective_market_facts(sig_date, buy_date)
    facts["caches_ok"] = bool(caches["ok"])
    facts["broker_online"] = bool(qmt["broker_online"])
    facts["sell_guard"] = str(sell_plan["guard_status"])
    facts["eod_done_ok"] = bool(eod["ok"])
    facts["held_cnt"] = len(qmt["held_codes"])

    cache_path = cache_hub.put_json(
        domain="ashare", role="astock", namespace="preflight_market_summary",
        key=sig_date, payload=facts, ttl_sec=86400,
    )
    readback = cache_hub.get_json(
        domain="ashare", role="astock", namespace="preflight_market_summary", key=sig_date,
    )
    cache_ok = isinstance(readback, dict) and readback.get("sig_date") == sig_date

    ok = bool(caches["ok"] and qmt["ok"] and sell_plan["ok"] and eod["ok"] and cache_ok)
    bus_id = ""
    if post_bus:
        summary = (
            f"mode={mode} sig={sig_date} buy={buy_date} ok={ok} caches={caches['ok']} "
            f"qmt={qmt['broker_online']} guard={sell_plan['guard_status']} eod={eod['ok']} "
            f"amt={facts['mkt_amt_t']}T zt={facts['zt_total']} held={facts['held_cnt']}"
        )
        entry = bus_ack.post_message("astock", "main", f"astock_{mode}_preflight", summary)
        bus_id = str(entry.get("id") or "")

    return {
        "ok": ok,
        "mode": mode,
        "sig_date": sig_date,
        "buy_date": buy_date,
        "caches": {"ok": caches["ok"], "stale": caches["stale"], "dates": caches["dates"]},
        "qmt": {"ok": qmt["ok"], "online": qmt["broker_online"], "held": qmt["held_codes"], "updated_at": qmt["updated_at"]},
        "sell_plan": {"ok": sell_plan["ok"], "plan_date": sell_plan["plan_date"], "guard": sell_plan["guard_status"], "missing_keys": sell_plan["missing_keys"]},
        "eod_done": {"ok": eod["ok"], "guard": eod["guard_status"], "parity": eod["ssot_parity"]},
        "ashare_cache": {"ok": cache_ok, "file": cache_path.name, "amt_t": facts["mkt_amt_t"], "zt": facts["zt_total"], "adv_pct": facts["t1_adv_pct"]},
        "bus_id": bus_id,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token deterministic premarket/EOD preflight CLI for astock")
    ap.add_argument("--mode", choices=("auto", "premarket", "eod"), default="auto")
    ap.add_argument("--date", default=None, help="Override base date YYYY-MM-DD")
    ap.add_argument("--post-bus", action="store_true", help="Post zero-token receipt to session_bus_ack (no main LLM wake)")
    args = ap.parse_args()
    res = run_preflight(mode=args.mode, as_of=args.date, post_bus=args.post_bus)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

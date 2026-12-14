#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""cn_trading_calendar.py — Authoritative 2026-2027+ CN & US trading calendar helper (zero yfinance)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

TZ_CST = ZoneInfo("Asia/Shanghai")
TZ_ET = ZoneInfo("America/New_York")
SIM_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SIM_DIR.parent
MARKET_CAL_JSON = SIM_DIR / "market_calendar.json"
OPS_REGISTRY_JSON = ROOT_DIR / "infra" / "ops_registry.json"

_BUILTIN_CN_CLOSED: frozenset[str] = frozenset({
    # 2026 official SSE/SZSE weekday closures
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-02-23", "2026-04-06", "2026-05-01",
    "2026-05-04", "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01",
    "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    # 2027 official State Council (国办发明电〔2026〕10号) weekday closures
    "2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-02-11", "2027-02-12", "2027-04-05", "2027-05-03", "2027-05-04",
    "2027-05-05", "2027-06-09", "2027-09-15", "2027-10-01", "2027-10-04",
    "2027-10-05", "2027-10-06", "2027-10-07",
})

_BUILTIN_US_CLOSED: frozenset[str] = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})


def _to_date(d: str | dt.date | dt.datetime) -> dt.date:
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return dt.date.fromisoformat(str(d).strip()[:10])


@lru_cache(maxsize=2)
def get_closed_dates(market: str = "cn") -> frozenset[str]:
    mkt = market.lower().strip()
    out = set(_BUILTIN_CN_CLOSED if mkt == "cn" else _BUILTIN_US_CLOSED)
    if MARKET_CAL_JSON.exists():
        try:
            mc = json.loads(MARKET_CAL_JSON.read_text(encoding="utf-8"))
            td = mc.get("trading_days_by_market") or {}
            out.update(str(x)[:10] for x in td.get(f"{mkt}_closed_dates", []) if x)
            for yr in ("holidays_2026", "holidays_2027", "holidays_2028"):
                for item in (mc.get(yr) or {}).get(mkt, []):
                    if isinstance(item, dict) and item.get("date"):
                        out.add(str(item["date"])[:10])
        except Exception:
            pass
    if OPS_REGISTRY_JSON.exists():
        try:
            op = json.loads(OPS_REGISTRY_JSON.read_text(encoding="utf-8"))
            out.update(str(x)[:10] for x in op.get(f"{mkt}_holidays", []) if x)
        except Exception:
            pass
    return frozenset(out)


def is_cn_trading_day(d: str | dt.date | dt.datetime) -> bool:
    day = _to_date(d)
    return day.weekday() < 5 and day.isoformat() not in get_closed_dates("cn")


def is_us_trading_day(d: str | dt.date | dt.datetime) -> bool:
    day = _to_date(d)
    return day.weekday() < 5 and day.isoformat() not in get_closed_dates("us")


def next_cn_trading_day(d: str | dt.date | dt.datetime) -> str:
    cur = _to_date(d) + dt.timedelta(days=1)
    while not is_cn_trading_day(cur):
        cur += dt.timedelta(days=1)
    return cur.isoformat()


def prev_cn_trading_day(d: str | dt.date | dt.datetime) -> str:
    cur = _to_date(d) - dt.timedelta(days=1)
    while not is_cn_trading_day(cur):
        cur -= dt.timedelta(days=1)
    return cur.isoformat()


def latest_cn_trading_day_on_or_before(d: str | dt.date | dt.datetime) -> str:
    cur = _to_date(d)
    while not is_cn_trading_day(cur):
        cur -= dt.timedelta(days=1)
    return cur.isoformat()


def expected_latest_cn_trade_date(now_cst: dt.datetime | None = None, cutoff_hhmm: int = 1545) -> str:
    now = now_cst.astimezone(TZ_CST) if now_cst is not None else dt.datetime.now(TZ_CST)
    today = now.date()
    hhmm = now.hour * 100 + now.minute
    if is_cn_trading_day(today) and hhmm >= cutoff_hhmm:
        return today.isoformat()
    return prev_cn_trading_day(today)


def expected_latest_us_trade_date(now_et: dt.datetime | None = None, cutoff_hhmm: int = 1700) -> str:
    now = now_et.astimezone(TZ_ET) if now_et is not None else dt.datetime.now(TZ_ET)
    cur = now.date()
    hhmm = now.hour * 100 + now.minute
    if is_us_trading_day(cur) and hhmm >= cutoff_hhmm:
        return cur.isoformat()
    cur -= dt.timedelta(days=1)
    while not is_us_trading_day(cur):
        cur -= dt.timedelta(days=1)
    return cur.isoformat()


def cn_trading_days_between(start: str | dt.date, end: str | dt.date) -> list[str]:
    cur, last = _to_date(start), _to_date(end)
    res: list[str] = []
    while cur <= last:
        if is_cn_trading_day(cur):
            res.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Authoritative 2026-2027 CN/US trading calendar CLI")
    ap.add_argument("--is-cn-trading-day", nargs="?", const="TODAY", help="Exit 0 if trading day, 1 if closed")
    ap.add_argument("--next-cn", type=str, help="Print next CN trading day strictly after DATE")
    ap.add_argument("--expected-cn", action="store_true", help="Print expected latest closed CN trade date")
    args = ap.parse_args()
    if args.is_cn_trading_day is not None:
        target = dt.datetime.now(TZ_CST).date() if args.is_cn_trading_day == "TODAY" else args.is_cn_trading_day
        ok = is_cn_trading_day(target)
        print("1" if ok else "0")
        return 0 if ok else 1
    if args.next_cn:
        print(next_cn_trading_day(args.next_cn))
        return 0
    if args.expected_cn:
        print(expected_latest_cn_trade_date())
        return 0
    print(json.dumps({
        "today_cst": dt.datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M"),
        "is_cn_trading_day": is_cn_trading_day(dt.datetime.now(TZ_CST).date()),
        "expected_latest_cn": expected_latest_cn_trade_date(),
        "expected_latest_us": expected_latest_us_trade_date(),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

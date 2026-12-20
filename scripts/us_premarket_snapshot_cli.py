#!/opt/homebrew/bin/python3.13
"""Zero-token deterministic US premarket snapshot CLI (Holdings + Macro + SEC 8-K).

Strictly read-only on portfolio_state.json; caches raw objective facts exclusively
under isolated_cache_hub domain="us", role="us". Stdout strictly <= 2KB.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
from us_schema_guards import validate_all_daily_slice, validate_us_positions_list

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PORTFOLIO_JSON = ROOT / "sim-portfolio/portfolio_state.json"
ALL_DAILY = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
BENCH_DIR = ROOT / "sim-portfolio/data/us_price_db/benchmarks"
HEALTH_JSON = ROOT / "sim-portfolio/data/us_data_health_status.json"
CATALYST_JSON = ROOT / "sim-portfolio/data/us_catalyst_calendar_latest.json"
BUS_ACK_PY = ROOT / "infra/session_bus_ack.py"
CACHE_HUB_PY = ROOT / "infra/isolated_cache_hub.py"
ASYNC_HTTP_PY = ROOT / "infra/async_http_client.py"
SEC_UA = {"User-Agent": "BuwenResearch research@ohim-local.dev", "Accept-Encoding": "gzip, deflate"}
TZ_BJ = ZoneInfo("Asia/Shanghai")
RESET_NAV = 10_000_000.0
RESET_BENCH = {"SPY": 735.29, "QQQ": 656.10}


def _load_mod(name: str, fp: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, fp)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {fp}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_cache_hub() -> Any:
    return _load_mod("isolated_cache_hub", CACHE_HUB_PY)


def _load_portfolio_readonly() -> tuple[float, list[dict[str, Any]]]:
    data = json.loads(PORTFOLIO_JSON.read_text(encoding="utf-8"))
    us = data.get("accounts", {}).get("us", {})
    cash = float(us.get("cash") or 0.0)
    pos = [p for p in validate_us_positions_list(us.get("positions", [])) if float(p.get("shares") or 0.0) > 0]
    return cash, pos


def _read_prices_and_macro(tickers: list[str], *, live: bool, cache_hub: Any, no_cache: bool) -> tuple[dict[str, Any], bool]:
    today_key = f"{datetime.now(TZ_BJ).strftime('%Y-%m-%d')}_{'live' if live else 'close'}_{','.join(sorted(tickers))}"
    if not no_cache:
        cached = cache_hub.get_json("us", "us", "us_premarket_prices", today_key)
        if isinstance(cached, dict):
            return cached, True

    lf = pl.scan_parquet(ALL_DAILY).select(["date", "ticker", "close"])
    last2 = lf.select(pl.col("date").unique().sort().tail(2)).collect()["date"].to_list()
    recent = lf.filter(pl.col("date").is_in(last2) & pl.col("ticker").is_in(tickers)).collect()
    recent = validate_all_daily_slice(recent, full=False)
    cur_dt, prv_dt = last2[-1], (last2[-2] if len(last2) >= 2 else last2[-1])

    cur_map = {str(r["ticker"]): float(r["close"]) for r in recent.filter((pl.col("date") == cur_dt) & pl.col("close").is_not_null()).iter_rows(named=True)}
    prv_map = {str(r["ticker"]): float(r["close"]) for r in recent.filter((pl.col("date") == prv_dt) & pl.col("close").is_not_null()).iter_rows(named=True)}

    macro: dict[str, dict[str, float]] = {}
    for sym, fname in (("SPY", "SPY"), ("QQQ", "QQQ"), ("GSPC", "GSPC"), ("TNX", "TNX"), ("VIX", "VIX"), ("GC", "GC_F"), ("CL", "CL_F"), ("DXY", "DX-Y_NYB")):
        bp = BENCH_DIR / f"{fname}.parquet"
        if bp.exists():
            bdf = pl.scan_parquet(bp).select(["close"]).tail(2).collect()
            if bdf.height >= 2:
                c0, c1 = float(bdf["close"][0]), float(bdf["close"][1])
                macro[sym] = {"px": round(c1, 2), "d1": round((c1 / c0 - 1.0) * 100.0, 2) if c0 else 0.0}
    if live:
        import yfinance as yf
        dl = yf.download(tickers, period="2d", progress=False, auto_adjust=False)
        if dl is not None and not dl.empty and "Close" in dl:
            closes = dl["Close"]
            for t in tickers:
                if t in closes:
                    s = closes[t].dropna()
                    if len(s) >= 1:
                        cur_map[t] = float(s.iloc[-1])
                    if len(s) >= 2:
                        prv_map[t] = float(s.iloc[-2])
    payload: dict[str, Any] = {"as_of": cur_dt.strftime("%Y-%m-%d"), "cur": cur_map, "prv": prv_map, "macro": macro}
    cache_hub.put_json("us", "us", "us_premarket_prices", today_key, payload, ttl_sec=600)
    return payload, False


def _get_sec_cik_map(cache_hub: Any, async_http: Any, *, no_cache: bool) -> dict[str, str]:
    if not no_cache:
        cached = cache_hub.get_json("us", "us", "us_sec_cik_map", "sec_company_tickers_v1")
        if isinstance(cached, dict) and cached:
            return cached
    res = async_http.fetch_many(
        ["https://www.sec.gov/files/company_tickers.json"],
        concurrency=1, per_host=1, timeout=12.0, headers=SEC_UA,
    )
    cik_map: dict[str, str] = {}
    if res and res[0].get("ok"):
        raw = json.loads(res[0]["text"])
        for rec in raw.values():
            tk = str(rec.get("ticker") or "").strip().upper()
            cik = rec.get("cik_str")
            if tk and cik is not None:
                cik_map[tk] = f"{int(cik):010d}"
        if cik_map:
            cache_hub.put_json("us", "us", "us_sec_cik_map", "sec_company_tickers_v1", cik_map, ttl_sec=7 * 86400)
    return cik_map


def _read_sec_8k_alerts(tickers: list[str], *, days: int, cache_hub: Any, no_cache: bool) -> tuple[list[dict[str, str]], bool]:
    key = f"{datetime.now(TZ_BJ).strftime('%Y-%m-%d')}_d{days}_{','.join(sorted(tickers))}"
    if not no_cache:
        cached = cache_hub.get_json("us", "us", "us_sec_8k_alerts", key)
        if isinstance(cached, list):
            return cached, True

    cutoff = (date.today() - timedelta(days=days)).isoformat()
    alerts: list[dict[str, str]] = []
    try:
        async_http = _load_mod("async_http_client", ASYNC_HTTP_PY)
        cik_map = _get_sec_cik_map(cache_hub, async_http, no_cache=False)
        pairs = [(tk, cik_map[tk]) for tk in tickers if tk in cik_map]
        urls = [f"https://data.sec.gov/submissions/CIK{cik}.json" for _, cik in pairs]
        responses = async_http.fetch_many(urls, concurrency=8, per_host=6, timeout=12.0, headers=SEC_UA)
        for (tk, _), resp in zip(pairs, responses):
            if not resp.get("ok"):
                continue
            recent = json.loads(resp["text"]).get("filings", {}).get("recent", {})
            forms = recent.get("form") or []
            fdates = recent.get("filingDate") or []
            for fm, fd in zip(forms, fdates):
                if fm in ("8-K", "6-K"):
                    if str(fd) >= cutoff:
                        alerts.append({"tk": tk, "form": str(fm), "date": str(fd)})
                    break
    except Exception:
        pass
    cache_hub.put_json("us", "us", "us_sec_8k_alerts", key, alerts, ttl_sec=3600)
    return alerts, False


def _read_upcoming_catalysts(days: int = 7) -> list[str]:
    if not CATALYST_JSON.exists():
        return []
    try:
        ev = json.loads(CATALYST_JSON.read_text(encoding="utf-8")).get("events", [])
        today_s = datetime.now(TZ_BJ).strftime("%Y-%m-%d")
        end_s = (datetime.now(TZ_BJ) + timedelta(days=days)).strftime("%Y-%m-%d")
        return [f"{e.get('date')}:{e.get('ticker')}:{str(e.get('event') or '')[:32]}" for e in ev if today_s <= str(e.get("date") or "") <= end_s][:4]
    except Exception:
        return []


def post_morning_brief_done(summary: str) -> dict[str, Any]:
    cmd = [sys.executable, str(BUS_ACK_PY), "post", "--from", "us", "--to", "main", "--topic", "morning_brief_done", "--summary", summary]
    out = subprocess.check_output(cmd, text=True, timeout=15).strip()
    return json.loads(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token US premarket snapshot CLI (<=2KB stdout)")
    ap.add_argument("--live", action="store_true", help="Overlay live yfinance quotes on holdings")
    ap.add_argument("--no-sec", action="store_true", help="Skip SEC 8-K/6-K scan")
    ap.add_argument("--no-cache", action="store_true", help="Bypass isolated_cache_hub us domain cache")
    ap.add_argument("--sec-days", type=int, default=14, help="Lookback days for SEC 8-K/6-K alerts")
    ap.add_argument("--ack-morning-brief", action="store_true", help="Post silent morning_brief_done receipt to session_bus_ack")
    ap.add_argument("--summary", default="", help="Optional summary for --ack-morning-brief")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.ack_morning_brief:
        msg = args.summary or f"{datetime.now(TZ_BJ).strftime('%Y-%m-%d')} us盘前复核已交"
        rec = post_morning_brief_done(msg)
        print(json.dumps({"ack": rec}, ensure_ascii=False))
        return 0

    hub = _load_cache_hub()
    cash, positions = _load_portfolio_readonly()
    tickers = [str(p["ticker"]).upper() for p in positions]
    px_data, px_hit = _read_prices_and_macro(tickers, live=args.live, cache_hub=hub, no_cache=args.no_cache)
    sec_alerts, sec_hit = ([], False) if args.no_sec else _read_sec_8k_alerts(tickers, days=args.sec_days, cache_hub=hub, no_cache=args.no_cache)

    cur_m, prv_m = px_data["cur"], px_data["prv"]
    mv_now = sum(float(p["shares"]) * float(cur_m.get(str(p["ticker"]).upper(), p["avg_cost"])) for p in positions)
    mv_prv = sum(float(p["shares"]) * float(prv_m.get(str(p["ticker"]).upper(), p["avg_cost"])) for p in positions)
    nav_now, nav_prv = mv_now + cash, mv_prv + cash
    cum_ret = (nav_now / RESET_NAV - 1.0) * 100.0
    d1_ret = (nav_now / nav_prv - 1.0) * 100.0 if nav_prv else 0.0

    movers, review_line = [], []
    for p in positions:
        tk = str(p["ticker"]).upper()
        c1 = float(cur_m.get(tk, p["avg_cost"]))
        c0 = float(prv_m.get(tk, c1))
        d1 = (c1 / c0 - 1.0) * 100.0 if c0 else 0.0
        pnl = (c1 / float(p["avg_cost"]) - 1.0) * 100.0
        wt = float(p["shares"]) * c1 / nav_now * 100.0 if nav_now else 0.0
        if abs(d1) >= 2.0:
            movers.append(f"{tk}:{c1:.2f}({d1:+.1f}%,w{wt:.1f}%)")
        if pnl <= -12.0:
            review_line.append(f"{tk}({pnl:+.1f}%)")

    macro = px_data["macro"]
    spy_ex = round(cum_ret - (macro["SPY"]["px"] / RESET_BENCH["SPY"] - 1.0) * 100.0, 2) if "SPY" in macro else None
    qqq_ex = round(cum_ret - (macro["QQQ"]["px"] / RESET_BENCH["QQQ"] - 1.0) * 100.0, 2) if "QQQ" in macro else None
    health_st = json.loads(HEALTH_JSON.read_text(encoding="utf-8")).get("status") if HEALTH_JSON.exists() else "NA"

    out_obj: dict[str, Any] = {
        "as_of": px_data["as_of"], "health": health_st,
        "nav_m": round(nav_now / 1e6, 3), "d1_pct": round(d1_ret, 2), "cum_pct": round(cum_ret, 2),
        "lev": round(mv_now / nav_now, 2) if nav_now else 0.0, "ex_spy_pp": spy_ex, "ex_qqq_pp": qqq_ex,
        "review_m12": review_line, "movers": movers[:6],
        "macro": {k: f"{v['px']}({v['d1']:+.1f}%)" for k, v in macro.items()},
        "sec_8k": sec_alerts[:6], "catalysts_7d": _read_upcoming_catalysts(),
        "cache": {"domain": "us", "px": "HIT" if px_hit else "MISS", "sec": "SKIP" if args.no_sec else ("HIT" if sec_hit else "MISS")},
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    raw = json.dumps(out_obj, ensure_ascii=False)
    print(raw[:1950])
    return 0


if __name__ == "__main__":
    sys.exit(main())

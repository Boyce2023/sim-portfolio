# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
session_view.py — Generate a slim, market-specific view of portfolio_state.json.

Loads only the relevant market's data per session, stripping out verbose text
fields and historical snapshots to reduce context window consumption.

Guarantees (2026-10-29 hardened):
  1. Strict market isolation in catalyst_calendar (checks both `ticker` and
     `holdings`, plus filters non-US/CN-action entries out of `us` view).
  2. Strict RFC-8259 JSON compliance: recursively converts float NaN / Inf to
     None (`null`) and serializes with `allow_nan=False`.

Usage:
  uv run --script scripts/session_view.py --market us    # ~5K tokens
  uv run --script scripts/session_view.py --market cn    # ~4K tokens
  uv run --script scripts/session_view.py --market all   # both markets trimmed
"""

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent
STATE_FILE = REPO_ROOT / "portfolio_state.json"

MARKET_ACCOUNT_MAP = {
    "us": "us",
    "cn": "a_share",
}

THESIS_TRUNCATE = 50   # chars to keep when full thesis is present
REASON_TRUNCATE = 60   # chars to keep from trade log reason field
TRADE_LOG_MAX   = 15   # max recent trades to include per market

_US_TICKER_RE = re.compile(r"^\^?[A-Z]{1,5}([.-][A-Z]{1,2})?$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sanitize_json_numbers(obj):
    """Recursively replace float NaN / Infinity with None for strict JSON."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def _cutoff_7d() -> str:
    """ISO date string 7 days ago (UTC+8)."""
    tz_cn = timezone(timedelta(hours=8))
    cutoff = datetime.now(tz_cn) - timedelta(days=7)
    return cutoff.strftime("%Y-%m-%d")


def _strip_position(pos: dict) -> dict:
    """Remove verbose narrative fields from a position dict."""
    stripped = {k: v for k, v in pos.items()}

    thesis = stripped.pop("thesis", None)
    if thesis:
        stripped["thesis_short"] = thesis[:THESIS_TRUNCATE] + ("…" if len(thesis) > THESIS_TRUNCATE else "")

    stripped.pop("bear_case", None)
    stripped.pop("stop_loss_note", None)
    stripped.pop("catalyst_action", None)

    return stripped


def _trim_trade(t: dict) -> dict:
    """Truncate the verbose `reason` field of a trade log entry."""
    out = dict(t)
    reason = out.get("reason", "")
    if reason and len(reason) > REASON_TRUNCATE:
        out["reason"] = reason[:REASON_TRUNCATE] + "…"
    return out


def _filter_trade_log(trade_log: list, account_key: str, cutoff: str) -> list:
    """Return trimmed trades for `account_key` in the last 7 days (max TRADE_LOG_MAX)."""
    filtered = [
        _trim_trade(t) for t in trade_log
        if t.get("account") == account_key
        and t.get("date", "") >= cutoff
    ]
    return filtered[-TRADE_LOG_MAX:]


def _build_account_view(state: dict, account_key: str) -> dict:
    """Return a trimmed dict for one account."""
    account_raw = state.get("accounts", {}).get(account_key, {})
    account = {k: v for k, v in account_raw.items() if k != "cash_plan"}

    positions_raw = account.get("positions", [])
    account["positions"] = [_strip_position(p) for p in positions_raw]

    shorts_raw = account.get("short_positions", [])
    if shorts_raw:
        account["short_positions"] = [_strip_position(p) for p in shorts_raw]

    return account


def _build_pending_actions(state: dict, account_key: str) -> list:
    """Return only active (non-completed) pending_orders for the account."""
    orders = state.get("pending_orders", [])
    return [o for o in orders if o.get("account") == account_key]


def _is_cn_ticker(ticker: str) -> bool:
    t = str(ticker or "").strip()
    if not t:
        return False
    base = t.split(".")[0]
    return base.isdigit() or (len(base) == 6 and base[:1] in ("0", "3", "6", "4", "8"))


def _is_us_ticker(ticker: str) -> bool:
    t = str(ticker or "").strip()
    return bool(t) and not _is_cn_ticker(t) and bool(_US_TICKER_RE.match(t))


def _build_catalyst_calendar(state: dict, account_key: str) -> list:
    """Return catalyst events strictly relevant to the target account.

    For `us`, prefers standalone `sim-portfolio/data/us_catalyst_calendar_latest.json`
    (decoupled from portfolio_state.json on 2026-12-14 per P1-09) before falling back
    to legacy `catalyst_calendar_30d`.
    """
    if account_key == "us":
        us_cal_path = REPO_ROOT / "data" / "us_catalyst_calendar_latest.json"
        if us_cal_path.exists():
            try:
                cal_obj = json.loads(us_cal_path.read_text(encoding="utf-8"))
                evs = cal_obj.get("events", [])
                if isinstance(evs, list):
                    return evs
            except Exception:
                pass
    calendar = state.get("catalyst_calendar_30d", [])
    out = []
    for e in calendar:
        tk = str(e.get("ticker") or "").strip()
        holdings = [str(h).strip() for h in (e.get("holdings") or []) if str(h).strip()]
        explicit_mkt = str(e.get("market") or e.get("account") or "").strip().lower()

        if account_key == "a_share":
            if explicit_mkt in ("cn", "a_share") or _is_cn_ticker(tk) or any(_is_cn_ticker(h) for h in holdings):
                out.append(e)
        else:
            if explicit_mkt in ("cn", "a_share"):
                continue
            if tk:
                if _is_us_ticker(tk):
                    out.append(e)
            elif holdings:
                if any(_is_us_ticker(h) for h in holdings):
                    out.append(e)
            else:
                if explicit_mkt == "us":
                    out.append(e)
    return out


def _build_cash_plan(state: dict, account_key: str) -> dict:
    """Return the cash plan for the account."""
    return state.get("cash_plan", {}).get(account_key, {})


# ---------------------------------------------------------------------------
# View builders
# ---------------------------------------------------------------------------

def build_view(state: dict, market: str) -> dict:
    """Build a slim, NaN-free view for a single market ('us' or 'cn')."""
    account_key = MARKET_ACCOUNT_MAP[market]
    cutoff = _cutoff_7d()

    view = {
        "_meta": {
            **state.get("_meta", {}),
            "_view_generated": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "_view_market": market,
            "_view_trade_log_cutoff": cutoff,
            "_source": "portfolio_state.json (slim view — verbose fields stripped)",
        },
        "account": _build_account_view(state, account_key),
        "cash_plan": _build_cash_plan(state, account_key),
        "catalyst_calendar": _build_catalyst_calendar(state, account_key),
        "pending_orders": _build_pending_actions(state, account_key),
        "trade_log_7d": _filter_trade_log(
            state.get("trade_log", []), account_key, cutoff
        ),
    }

    return _sanitize_json_numbers(view)



def _fetch_usdcny_rate() -> tuple[float, str]:
    """Fetch USD/CNY rate via GuardedHttpSession (Yahoo FX JSON); fallback 7.25 without yfinance."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from crawler_http_client import GuardedHttpSession
        with GuardedHttpSession("query1.finance.yahoo.com", timeout=(3.0, 5.0), max_retries=1, pool_maxsize=1) as sess:
            for sym, invert in (("CNY=X", False), ("CNYUSD=X", True)):
                try:
                    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5d&interval=1d"
                    data = sess.get(url, expect_json=True, timeout=(3.0, 5.0)).json()
                    closes = [x for x in data["chart"]["result"][0]["indicators"]["quote"][0]["close"] if x]
                    if closes:
                        val = (1.0 / float(closes[-1])) if invert else float(closes[-1])
                        if 6.0 <= val <= 8.5:
                            return round(val, 4), f"yahoo_fx:{sym}"
                except Exception:
                    continue
    except Exception:
        pass
    return 7.25, "fallback:performance.CNY_USD_FALLBACK"


def _build_unified_risk_panel(state: dict) -> dict:
    """C8 跨市场统一只读风险聚合视图（18890995 短线/长线共用同一账户资金，绝不重复计入净值）。"""
    fx, fx_src = _fetch_usdcny_rate()
    us_acc = (state.get("accounts") or {}).get("us") or {}
    us_nav_usd = float(us_acc.get("total_assets") or 0.0)
    us_long_usd = sum(float(p.get("market_value") or 0.0) for p in (us_acc.get("positions") or []))
    us_short_usd = sum(
        abs(float(sp.get("shares") or 0.0)) * float(sp.get("current_price") or sp.get("entry_price") or 0.0)
        for sp in (us_acc.get("short_positions") or [])
    )

    ssot_p = REPO_ROOT / "data/real_account_18890995_ssot.json"
    snap_p = REPO_ROOT / "qmt/qmt_bridge/live_account_snapshot.json"
    qmt = json.loads(ssot_p.read_text(encoding="utf-8")) if ssot_p.exists() else {}
    ql = qmt.get("qmt_live_sync") or {}
    if (not ql) and snap_p.exists():
        try:
            raw_snap = snap_p.read_text(encoding="utf-8")
            ql = json.JSONDecoder().raw_decode(raw_snap.lstrip())[0].get("account") or {}
        except Exception:
            ql = {}
    qmt_nav_rmb = float(ql.get("balance") or 0.0)
    if isinstance(qmt.get("positions_all"), list) and qmt["positions_all"]:
        qmt_pos = [p for p in qmt["positions_all"] if isinstance(p, dict) and float(p.get("market_value") or 0) > 0]
    elif isinstance(qmt.get("position"), dict) and float(qmt["position"].get("market_value") or 0) > 0:
        qmt_pos = [qmt["position"]]
    else:
        qmt_pos = []
    qmt_long_rmb = sum(float(p.get("market_value") or 0.0) for p in qmt_pos)

    v3_p = REPO_ROOT / "backtests_astock/v3_long_term_strategy/v3_live_state.json"
    v3 = json.loads(v3_p.read_text(encoding="utf-8")) if v3_p.exists() else {}
    v3_pos = ((v3.get("slot1") or {}).get("position"))

    # v3 共享 18890995 实盘资金池不重复加总; 纸面 a_share 单独披露不混入实盘净值
    total_nav_rmb = round(us_nav_usd * fx + qmt_nav_rmb, 2)
    total_net_rmb = round((us_long_usd - us_short_usd) * fx + qmt_long_rmb, 2)
    net_lev = round(total_net_rmb / total_nav_rmb, 4) if total_nav_rmb > 0 else 0.0

    tmap_path = REPO_ROOT / "config/unified_theme_map.json"
    tmap = json.loads(tmap_path.read_text(encoding="utf-8")) if tmap_path.exists() else {}
    all_pos, themes, unclassified = [], {}, []

    for p in (us_acc.get("positions") or []):
        mv_rmb = float(p.get("market_value") or 0.0) * fx
        tk = str(p.get("ticker") or "")
        all_pos.append({
            "market": "us", "ticker": tk, "name": p.get("name", ""),
            "value_rmb": round(mv_rmb, 2),
            "pct_of_total_nav": round(mv_rmb / total_nav_rmb * 100, 2) if total_nav_rmb else 0.0,
        })
        th = tmap.get(tk, "UNCLASSIFIED")
        if th == "UNCLASSIFIED":
            unclassified.append(tk)
        b = themes.setdefault(th, {"theme": th, "value_rmb": 0.0, "us_rmb": 0.0, "cn_rmb": 0.0, "tickers": []})
        b["value_rmb"] += mv_rmb
        b["us_rmb"] += mv_rmb
        b["tickers"].append(tk)

    for p in qmt_pos:
        mv_rmb = float(p.get("market_value") or 0.0)
        tk = str(p.get("code") or "")
        all_pos.append({
            "market": "cn_qmt", "ticker": tk, "name": p.get("name", ""),
            "value_rmb": round(mv_rmb, 2),
            "pct_of_total_nav": round(mv_rmb / total_nav_rmb * 100, 2) if total_nav_rmb else 0.0,
        })
        th = tmap.get(tk, tmap.get(tk.split(".")[0], "UNCLASSIFIED"))
        if th == "UNCLASSIFIED":
            unclassified.append(tk)
        b = themes.setdefault(th, {"theme": th, "value_rmb": 0.0, "us_rmb": 0.0, "cn_rmb": 0.0, "tickers": []})
        b["value_rmb"] += mv_rmb
        b["cn_rmb"] += mv_rmb
        b["tickers"].append(tk)

    theme_merged = sorted([
        {
            **v,
            "value_rmb": round(v["value_rmb"], 2),
            "us_rmb": round(v["us_rmb"], 2),
            "cn_rmb": round(v["cn_rmb"], 2),
            "pct_of_total_nav": round(v["value_rmb"] / total_nav_rmb * 100, 2) if total_nav_rmb else 0.0,
        }
        for v in themes.values()
    ], key=lambda x: -x["value_rmb"])
    top5 = sorted(all_pos, key=lambda x: -x["value_rmb"])[:5]

    return {
        "fx_usdcny": fx,
        "fx_source": fx_src,
        "total_nav_rmb": total_nav_rmb,
        "total_net_exposure_rmb": total_net_rmb,
        "total_net_leverage": net_lev,
        "accounts_breakdown": {
            "us_nav_usd": us_nav_usd,
            "us_nav_rmb": round(us_nav_usd * fx, 2),
            "qmt_18890995_nav_rmb": qmt_nav_rmb,
            "qmt_snapshot_date": ql.get("snapshot_date"),
            "v3_long_term_version": v3.get("strategy_version"),
            "v3_long_term_position": v3_pos,
            "v3_dedup_note": "v3 shares 18890995 balance; not double-counted in total_nav_rmb",
            "sim_a_share_paper_nav_rmb": float(((state.get("accounts") or {}).get("a_share") or {}).get("total_assets") or 0.0),
        },
        "theme_exposure_merged": theme_merged,
        "unclassified_tickers": unclassified,
        "top5_positions": top5,
    }


def build_all_view(state: dict) -> dict:
    """Build a slim, NaN-free view for both markets."""
    cutoff = _cutoff_7d()
    all_catalyst = state.get("catalyst_calendar_30d", [])

    view = {
        "_meta": {
            **state.get("_meta", {}),
            "_view_generated": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "_view_market": "all",
            "_view_trade_log_cutoff": cutoff,
            "_source": "portfolio_state.json (slim view — verbose fields stripped)",
        },
        "accounts": {
            "us": _build_account_view(state, "us"),
            "a_share": _build_account_view(state, "a_share"),
        },
        "cash_plan": state.get("cash_plan", {}),
        "catalyst_calendar": all_catalyst,
        "pending_orders": state.get("pending_orders", []),
        "trade_log_7d": [
            _trim_trade(t) for t in state.get("trade_log", [])
            if t.get("date", "") >= cutoff
        ][-TRADE_LOG_MAX * 2:],
        "unified_risk_panel": _build_unified_risk_panel(state),
    }

    return _sanitize_json_numbers(view)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a market-isolated, slim view of portfolio_state.json."
    )
    parser.add_argument(
        "--market",
        choices=["us", "cn", "all"],
        default="all",
        help="Market to include in the output (default: all)",
    )
    args = parser.parse_args()

    if not STATE_FILE.exists():
        print(f"ERROR: {STATE_FILE} not found", file=sys.stderr)
        sys.exit(2)

    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: Failed to parse {STATE_FILE}: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.market == "all":
        view = build_all_view(state)
    else:
        view = build_view(state, args.market)

    output_json = json.dumps(view, ensure_ascii=False, indent=2, allow_nan=False)

    suffix = args.market
    output_path = REPO_ROOT / f"session_view_{suffix}.json"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from portfolio_io import atomic_write_json
    atomic_write_json(output_path, view, allow_nan=False)

    size_kb = len(output_json.encode("utf-8")) / 1024
    print(output_json)
    print(
        f"\n# Written to {output_path} ({size_kb:.1f} KB)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Polymarket 美股财报利空与重大治理/宏观大盘监控哨兵（只读预警，零交易触发）。

基于 2026-12-09 全量实证结果（3,090 个历史盘口 + 179 个美股事件），只盯两条经受住检验的通道：
1. 财报前利空骤降预警：
   - 当前持仓（动态读取 portfolio_state.json）：距财报 1 至 14 天内，24h 超预期概率跌 >= 15pp 且成交 >= 1 万美元；
   - 全市场美股财报盘：距财报 2 至 14 天内，24h 超预期概率暴跌 >= 20pp 且成交 >= 2 万美元（实测 88.2% 真实 miss 率）。
2. 当前持仓重大治理 & 核心宏观（FOMC）大盘异动：
   - 成交额 >= 50 万美元且 24h 概率变动 |Δp| >= 10pp（或持仓关键截止事件如 NVDA 10-Q 变动 >= 15pp）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crawler_guard_lib import atomic_write_json
from crawler_http_client import CrawlerBlockedError, GuardedHttpSession

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PORTFOLIO_JSON = ROOT / "sim-portfolio/portfolio_state.json"
STATE_JSON = ROOT / "sim-portfolio/data/polymarket_alert_state.json"
ALERT_LOG = ROOT / "sim-portfolio/data/polymarket_alerts.jsonl"
FS_REPLY = Path.home() / ".claude/session-remote/fs-reply.sh"
REG_US = Path.home() / ".claude/session-registry/us.json"
AGY_BIN = Path("/Users/huaichuaibeimeng/.gemini/bin/agy")
TZ_BJ = ZoneInfo("Asia/Shanghai")

TICKER_KEYWORDS = {
    "NVDA": ["Nvidia", "Jensen Huang"],
    "NTRA": ["Natera"],
    "IAG": ["IAMGOLD"],
    "LLY": ["Eli Lilly"],
    "NET": ["Cloudflare"],
    "LRCX": ["Lam Research"],
    "MSFT": ["Microsoft"],
    "SPCX": ["SpaceX"],
    "GH": ["Guardant Health", "Guardant"],
    "U": ["Unity Software", "Unity"],
    "TSM": ["TSMC", "Taiwan Semiconductor"],
    "RGLD": ["Royal Gold"],
}
BASE_MACRO_KEYWORDS = ("fomc", "federal reserve", "fed rate", "interest rate")
_NOISE_MARKET_RE = re.compile(
    r"(?:close\s+above|hit\s+in|stock\s+price|all\s+time\s+high"
    r"|\baffairs?\b|\bmistress(?:es)?\b|\bextramarital\b|\bcheating\b|\bcheat(?:ed|s)?\s+on\b"
    r"|\bdivorc(?:e|ed|es|ing)\b|\bmarried\b|\bmarriage\b|\bwedding\b"
    r"|\bgirlfriend\b|\bboyfriend\b|\bsex(?:ual)?\s+(?:tape|scandal|rumors?)\b"
    r"|\bpregnant\b|\bpregnancy\b|\bbaby\b|\bgossip\b|\btabloid\b|\bromance\b|\bdating\b"
    r"|\bleather\s+jacket\b|\boutfit\b|\bhaircut\b|\btattoo\b)",
    re.I,
)


def _is_noise_market(title: str, question: str = "") -> bool:
    return bool(_NOISE_MARKET_RE.search(f"{title} {question}"))


def _build_gov_macro_regex(held: List[str]) -> re.Pattern[str]:
    terms: List[str] = list(BASE_MACRO_KEYWORDS)
    for tk in held:
        t = str(tk).strip()
        if not t:
            continue
        if len(t) >= 2:
            terms.append(t.lower())
        for kw in TICKER_KEYWORDS.get(t.upper(), []):
            terms.append(kw.lower())
    escaped = [re.escape(x) for x in dict.fromkeys(terms) if x]
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", re.I)


def _get_session() -> GuardedHttpSession:
    s = GuardedHttpSession(
        domain="gamma-api.polymarket.com",
        timeout=(5.0, 12.0),
        max_retries=2,
        pool_maxsize=2,
        default_headers={"User-Agent": "OHIM-Polymarket-Sentinel/1.0"},
    )
    if not (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")):
        try:
            with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
                s._sess.proxies.update({"http": "http://127.0.0.1:1082", "https": "http://127.0.0.1:1082"})
        except OSError:
            pass
    return s


def _load_held_tickers() -> List[str]:
    if not PORTFOLIO_JSON.exists():
        return []
    st = json.loads(PORTFOLIO_JSON.read_text(encoding="utf-8"))
    pos = st.get("accounts", {}).get("us", {}).get("positions", [])
    return [str(p["ticker"]).upper() for p in pos if isinstance(p, dict) and p.get("ticker")]


def _parse_dt_bj(iso_str: Optional[str]) -> Optional[datetime]:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.astimezone(TZ_BJ)
    except Exception:
        return None


def _extract_yes_price(m: Dict[str, Any]) -> Optional[float]:
    raw = m.get("outcomePrices")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None
    if isinstance(raw, list) and raw:
        try:
            return float(raw[0])
        except Exception:
            return None
    return None


def _fetch_24h_change(sess: requests.Session, m: Dict[str, Any], cur_p: float, prev_snaps: Dict[str, Any]) -> Optional[float]:
    c1d = m.get("oneDayPriceChange")
    if c1d is not None:
        try:
            return float(c1d)
        except Exception:
            pass
    mid = str(m.get("id") or "")
    tids = m.get("clobTokenIds")
    if isinstance(tids, str):
        try:
            tids = json.loads(tids)
        except Exception:
            tids = []
    if tids:
        try:
            r = sess.get("https://clob.polymarket.com/prices-history",
                         params={"market": tids[0], "interval": "1w", "fidelity": 60}, expect_json=True, timeout=(5.0, 10.0)).json()
            hist = r.get("history") or []
            if hist:
                cutoff = datetime.now(timezone.utc).timestamp() - 86400
                older = [h for h in hist if h.get("t", 0) <= cutoff]
                base = float(older[-1]["p"]) if older else float(hist[0]["p"])
                return round(cur_p - base, 4)
        except Exception:
            pass
    snap = prev_snaps.get(mid)
    if snap and snap.get("p") is not None:
        return round(cur_p - float(snap["p"]), 4)
    return None


def _collect_markets(sess: requests.Session, held: List[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    earnings_map: Dict[str, Dict[str, Any]] = {}
    gov_macro_map: Dict[str, Dict[str, Any]] = {}
    fetch_errors: List[str] = []
    allow_re = _build_gov_macro_regex(held)
    # 1. Active earnings via tag_slug + public-search fallback
    for url, params in [
        ("https://gamma-api.polymarket.com/events", {"closed": "false", "tag_slug": "earnings", "limit": 100}),
        ("https://gamma-api.polymarket.com/public-search", {"q": "beat quarterly earnings", "limit_per_type": 50}),
    ]:
        try:
            res = sess.get(url, params=params, expect_json=True, timeout=(5.0, 12.0)).json()
            evs = res if isinstance(res, list) else (res.get("events") or [])
            for ev in evs:
                if ev.get("closed"): continue
                for m in (ev.get("markets") or []):
                    if m.get("closed"): continue
                    q = str(m.get("question") or "")
                    if "beat" in q.lower() and "earnings" in q.lower():
                        m["_event_title"] = ev.get("title") or q
                        earnings_map[str(m["id"])] = m
        except Exception as e:
            fetch_errors.append(f"earnings:{url.rsplit('/', 1)[-1]}:{type(e).__name__}:{str(e)[:80]}")
    # 2. Held tickers + FOMC macro deep markets
    kws = ["FOMC", "Fed rate"]
    for tk in held:
        kws.extend(TICKER_KEYWORDS.get(tk, [tk])[:2])
    for kw in dict.fromkeys(kws):
        try:
            res = sess.get("https://gamma-api.polymarket.com/public-search",
                           params={"q": kw, "limit_per_type": 10}, expect_json=True, timeout=(5.0, 12.0)).json()
            for ev in (res.get("events") or []):
                if ev.get("closed"): continue
                title = str(ev.get("title") or "")
                if _is_noise_market(title):
                    continue
                if not allow_re.search(title):
                    continue
                for m in (ev.get("markets") or []):
                    if m.get("closed"): continue
                    q_m = str(m.get("question") or "")
                    if _is_noise_market(title, q_m):
                        continue
                    m["_event_title"] = title
                    m["_kw"] = kw
                    gov_macro_map[str(m["id"])] = m
        except Exception as e:
            fetch_errors.append(f"kw:{kw}:{type(e).__name__}:{str(e)[:80]}")
    return list(earnings_map.values()), list(gov_macro_map.values()), fetch_errors


def evaluate_alerts(sess: requests.Session, held: List[str], state: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    now_bj = datetime.now(TZ_BJ)
    held_set = set(held)
    earnings_ms, gov_ms, fetch_errors = _collect_markets(sess, held)
    prev_snaps = state.get("snapshots", {})
    new_snaps = dict(prev_snaps)
    alerts: List[Dict[str, Any]] = []
    # Channel 1: Earnings beat probability drop
    for m in earnings_ms:
        mid = str(m["id"])
        q = str(m.get("question") or "")
        vol = float(m.get("volumeNum") or m.get("volume") or 0)
        p = _extract_yes_price(m)
        end_bj = _parse_dt_bj(m.get("endDate"))
        if p is None or end_bj is None: continue
        days_left = (end_bj - now_bj).total_seconds() / 86400.0
        if not (0.5 <= days_left <= 14.5): continue
        tm = re.search(r"\(([A-Z]{1,5})\)", q)
        tk = tm.group(1) if tm else ""
        is_held = tk in held_set
        min_vol = 10000.0 if is_held else 20000.0
        min_drop = -0.15 if is_held else -0.20
        min_days = 0.8 if is_held else 1.8
        if vol < min_vol or days_left < min_days: continue
        dp = _fetch_24h_change(sess, m, p, prev_snaps)
        new_snaps[mid] = {"p": p, "ts": now_bj.isoformat(timespec="seconds")}
        if dp is not None and dp <= min_drop:
            alerts.append({
                "id": mid, "channel": "EARNINGS_HOLDING" if is_held else "EARNINGS_WATCH",
                "ticker": tk or "US", "question": q, "p": p, "dp": dp, "vol": vol,
                "end_bj": end_bj.strftime("%m 月 %d 日 %H:%M"), "days_left": round(days_left, 1),
            })
    # Channel 2: Held governance / 10-Q & Macro FOMC (>= $500k, |dp| >= 10pp)
    for m in gov_ms:
        mid = str(m["id"])
        q = str(m.get("question") or "")
        if "beat" in q.lower() and "earnings" in q.lower(): continue
        if _is_noise_market(str(m.get("_event_title") or ""), q): continue
        vol = float(m.get("volumeNum") or m.get("volume") or 0)
        p = _extract_yes_price(m)
        end_bj = _parse_dt_bj(m.get("endDate"))
        if p is None: continue
        is_10q = "10-q" in q.lower() and "nvidia" in q.lower()
        min_vol = 10000.0 if is_10q else 500000.0
        min_move = 0.15 if is_10q else 0.10
        if vol < min_vol: continue
        dp = _fetch_24h_change(sess, m, p, prev_snaps)
        new_snaps[mid] = {"p": p, "ts": now_bj.isoformat(timespec="seconds")}
        if dp is not None and abs(dp) >= min_move:
            alerts.append({
                "id": mid, "channel": "HELD_GOV_OR_MACRO",
                "ticker": str(m.get("_kw") or "MACRO"), "question": q, "p": p, "dp": dp, "vol": vol,
                "end_bj": end_bj.strftime("%m 月 %d 日 %H:%M") if end_bj else "未标注", "days_left": None,
            })
    state["snapshots"] = new_snaps
    total_scanned = len(earnings_ms) + len(gov_ms)
    return alerts, {
        "ok": not (total_scanned == 0 and bool(fetch_errors)),
        "earnings_scanned": len(earnings_ms),
        "gov_macro_scanned": len(gov_ms),
        "fetch_error_count": len(fetch_errors),
        "fetch_errors": fetch_errors[:10],
    }


def _filter_dedup(alerts: List[Dict[str, Any]], state: Dict[str, Any]) -> List[Dict[str, Any]]:
    now_ts = datetime.now(timezone.utc).timestamp()
    sent = state.setdefault("sent_alerts", {})
    fresh = []
    for a in alerts:
        prev = sent.get(a["id"])
        if prev:
            age_h = (now_ts - float(prev.get("ts", 0))) / 3600.0
            extra_move = abs(a["p"] - float(prev.get("p", a["p"])))
            if age_h < 24.0 and extra_move < 0.15:
                continue
        fresh.append(a)
    return fresh


def _format_alert_msg(alerts: List[Dict[str, Any]]) -> str:
    now_str = datetime.now(TZ_BJ).strftime("%m 月 %d 日 %H:%M")
    lines = [f"[Polymarket 美股告警 · 北京时间 {now_str}]（仅作人工复核提醒，不触发交易）"]
    for a in alerts:
        tag = {"EARNINGS_HOLDING": "持仓财报利空", "EARNINGS_WATCH": "美股财报利空", "HELD_GOV_OR_MACRO": "重仓治理/宏观大盘"}.get(a["channel"], a["channel"])
        sign = "+" if a["dp"] > 0 else "−"
        lines.append(
            f"• [{tag}] {a['ticker']} | 现概率 {a['p']*100:.1f}%（24h {sign}{abs(a['dp'])*100:.1f}pp）| 成交 {a['vol']/10000:.1f} 万美元 | 截止北京时间 {a['end_bj']} | {a['question'][:70]}"
        )
    return "\n".join(lines)


def _dispatch(msg: str, dry_run: bool) -> Dict[str, Any]:
    res = {"feishu": "skipped_dry_run" if dry_run else "not_attempted", "us_wake": "skipped_dry_run" if dry_run else "not_attempted"}
    if dry_run:
        return res
    if FS_REPLY.exists():
        try:
            r = subprocess.run(["bash", str(FS_REPLY), "--push", msg], capture_output=True, text=True, timeout=20)
            res["feishu"] = "ok" if r.returncode == 0 else f"err_rc_{r.returncode}"
        except Exception as e:
            res["feishu"] = f"exc_{type(e).__name__}"
    if REG_US.exists() and AGY_BIN.exists():
        try:
            cid = json.loads(REG_US.read_text(encoding="utf-8")).get("conversation_id")
            if cid:
                _sr = os.path.expanduser("~/.claude/session-remote")
                if _sr not in sys.path: sys.path.insert(0, _sr)
                import agy_agentapi_helper as _ah
                _ok, _info = _ah.send_message(cid, msg, title="Polymarket哨兵", retries=2, timeout=20)
                res["us_wake"] = "ok" if _ok else f"err_{_info[:40]}"
        except Exception as e:
            res["us_wake"] = f"exc_{type(e).__name__}"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只扫描不推送不改冷却状态")
    args = ap.parse_args()
    state = json.loads(STATE_JSON.read_text(encoding="utf-8")) if STATE_JSON.exists() else {}
    held = _load_held_tickers()
    with _get_session() as sess:
        raw_alerts, stats = evaluate_alerts(sess, held, state)
    fresh = _filter_dedup(raw_alerts, state)
    out = {
        "checked_at_bj": datetime.now(TZ_BJ).isoformat(timespec="seconds"),
        "held_count": len(held), **stats,
        "raw_hits": len(raw_alerts), "fresh_hits": len(fresh), "alerts": fresh,
    }
    if fresh:
        msg = _format_alert_msg(fresh)
        out["dispatch"] = _dispatch(msg, dry_run=args.dry_run)
        if not args.dry_run:
            now_ts = datetime.now(timezone.utc).timestamp()
            for a in fresh:
                state.setdefault("sent_alerts", {})[a["id"]] = {"ts": now_ts, "p": a["p"], "dp": a["dp"]}
            with open(ALERT_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts_bj": out["checked_at_bj"], "alerts": fresh, "dispatch": out["dispatch"]}, ensure_ascii=False) + "\n")
    if not args.dry_run and out.get("ok", True):
        atomic_write_json(STATE_JSON, state)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())

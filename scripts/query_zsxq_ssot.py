#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unified read-only CLI query tool for ZSXQ single-SSOT parquet.

Always reads sim-portfolio/data/zsxq_unified_ssot_pit.parquet and reports the exact
freshness cutoff from sim-portfolio/data/zsxq_ssot_status.json. Never writes data files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
SSOT_PQ = DATA / "zsxq_unified_ssot_pit.parquet"
STATUS_JSON = DATA / "zsxq_ssot_status.json"
TZ_CST = timezone(timedelta(hours=8))

READ_COLS = [
    "topic_hash", "date", "parsed_time", "clean_session_bucket", "eod_trade_date",
    "author", "category", "sentiment", "has_image", "has_file_report", "file_names",
    "is_text_report", "is_empty_or_ad", "is_recap", "is_minutes", "is_broker_report",
    "is_price_hike", "is_order_cat", "is_policy_macro", "is_stock_risk",
    "clean_tickers", "pit_listed_tickers", "is_cluster_head", "cluster_size",
    "source_layer", "report_md_path", "full_clean_text",
]


def _load_status() -> dict:
    if not STATUS_JSON.exists():
        return {"error": "status_json_missing", "as_of_date": "", "latest_parsed_time": ""}
    return json.loads(STATUS_JSON.read_text(encoding="utf-8"))


def _extract_snippet(text: str, terms: list[str], max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    if terms:
        for t in terms:
            pos = clean.lower().find(t.lower())
            if pos >= 0:
                start = max(0, pos - max_chars // 3)
                end = min(len(clean), start + max_chars)
                pfx = "..." if start > 0 else ""
                sfx = "..." if end < len(clean) else ""
                return f"{pfx}{clean[start:end]}{sfx}"
    return clean[:max_chars] + "..."


def query_records(args: argparse.Namespace) -> dict:
    st = _load_status()
    if not SSOT_PQ.exists():
        return {"ok": False, "error": "ssot_parquet_missing", "status": st}

    filters = []
    since = args.since
    if args.days and not since:
        ref = st.get("as_of_date") or datetime.now(TZ_CST).strftime("%Y-%m-%d")
        since = (datetime.strptime(ref[:10], "%Y-%m-%d") - timedelta(days=args.days)).strftime("%Y-%m-%d")
    if since:
        filters.append(("date", ">=", since))
    if args.until:
        filters.append(("date", "<=", args.until))
    if not args.include_all:
        if not args.include_ads:
            filters.append(("is_empty_or_ad", "==", False))
        if not args.include_recap:
            filters.append(("is_recap", "==", False))
    if args.dedup_heads:
        filters.append(("is_cluster_head", "==", True))
    if args.category:
        filters.append(("category", "==", args.category))
    if args.author:
        filters.append(("author", "==", args.author))

    tbl = pq.read_table(SSOT_PQ, columns=READ_COLS, filters=filters or None)
    df = tbl.to_pandas()
    if df.empty:
        return {
            "ok": True, "as_of_date": st.get("as_of_date", ""),
            "latest_parsed_time": st.get("latest_parsed_time", ""),
            "total_matched": 0, "returned": 0, "rows": [],
        }

    if args.reports_only:
        df = df[df["is_minutes"] | df["is_broker_report"] | df["is_text_report"] | df["has_file_report"]]

    code_val = ""
    if args.ticker:
        code_val = re.sub(r"\D", "", args.ticker).zfill(6)
        tcol = "pit_listed_tickers" if args.pit_only else "clean_tickers"
        m_tk = df[tcol].astype(str).str.contains(rf"(?:^|,){code_val}(?:,|$)", regex=True, na=False)
        if not args.pit_only:
            m_tk = m_tk | df["full_clean_text"].astype(str).str.contains(code_val, regex=False, na=False)
        df = df[m_tk]

    terms: list[str] = []
    if args.keyword:
        terms.append(args.keyword.strip())
    if args.keywords:
        terms.extend([x.strip() for x in args.keywords.split(",") if x.strip()])
    if terms:
        txt_s = df["full_clean_text"].astype(str)
        if args.regex:
            pat = "|".join(terms)
            df = df[txt_s.str.contains(pat, regex=True, case=False, na=False)]
        elif args.all_keywords:
            mask = None
            for kw in terms:
                m = txt_s.str.contains(re.escape(kw), regex=True, case=False, na=False)
                mask = m if mask is None else (mask & m)
            df = df[mask]
        else:
            pat = "|".join(re.escape(kw) for kw in terms)
            df = df[txt_s.str.contains(pat, regex=True, case=False, na=False)]

    total_matched = int(len(df))
    df = df.sort_values(["parsed_time", "topic_hash"], ascending=[False, False]).head(args.limit)
    snip_terms = ([code_val] if code_val else []) + terms
    rows = []
    for r in df.to_dict(orient="records"):
        txt = str(r.get("full_clean_text") or "")
        rows.append({
            "topic_hash": r["topic_hash"], "date": r["date"], "parsed_time": r["parsed_time"],
            "session_bucket": r["clean_session_bucket"], "eod_trade_date": r["eod_trade_date"],
            "author": r["author"], "category": r["category"], "sentiment": r["sentiment"],
            "clean_tickers": r["clean_tickers"], "pit_listed_tickers": r["pit_listed_tickers"],
            "is_minutes": bool(r["is_minutes"]), "is_broker_report": bool(r["is_broker_report"]),
            "is_cluster_head": bool(r["is_cluster_head"]), "cluster_size": int(r["cluster_size"]),
            "source_layer": r["source_layer"], "report_md_path": r["report_md_path"],
            "text_len": len(txt),
            "text": txt if args.full_text else _extract_snippet(txt, snip_terms, args.snippet_chars),
        })
    return {
        "ok": True, "as_of_date": st.get("as_of_date", ""),
        "latest_parsed_time": st.get("latest_parsed_time", ""),
        "total_matched": total_matched, "returned": len(rows), "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only query CLI for ZSXQ single-SSOT parquet.")
    ap.add_argument("--status", action="store_true", help="Show SSOT freshness status and row counts")
    ap.add_argument("--ticker", "--code", dest="ticker", default="", help="6-digit A-share code")
    ap.add_argument("--pit-only", action="store_true", help="Restrict ticker match strictly to pit_listed_tickers")
    ap.add_argument("--keyword", "-k", default="", help="Single keyword or regex (with --regex)")
    ap.add_argument("--keywords", default="", help="Comma-separated keywords (OR by default, AND with --all-keywords)")
    ap.add_argument("--all-keywords", action="store_true", help="Require all comma-separated keywords to match")
    ap.add_argument("--regex", action="store_true", help="Treat keyword(s) as regular expression")
    ap.add_argument("--author", default="", help="Exact author filter")
    ap.add_argument("--category", default="", help="Exact category filter")
    ap.add_argument("--since", default="", help="Start date YYYY-MM-DD (inclusive)")
    ap.add_argument("--until", default="", help="End date YYYY-MM-DD (inclusive)")
    ap.add_argument("--days", type=int, default=0, help="Lookback N calendar days from SSOT as_of_date")
    ap.add_argument("--reports-only", action="store_true", help="Only minutes, broker reports, text reports, or file attachments")
    ap.add_argument("--dedup-heads", action="store_true", help="Only 24h SimHash cluster heads")
    ap.add_argument("--include-recap", action="store_true", help="Include daily market recap posts")
    ap.add_argument("--include-ads", action="store_true", help="Include empty/ad posts")
    ap.add_argument("--include-all", action="store_true", help="Include both recaps and ads")
    ap.add_argument("--limit", type=int, default=15, help="Max rows to return (default 15)")
    ap.add_argument("--snippet-chars", type=int, default=360, help="Snippet char length (default 360)")
    ap.add_argument("--full-text", action="store_true", help="Return untruncated full_clean_text")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args()

    if args.status:
        print(json.dumps(_load_status(), ensure_ascii=False, indent=2))
        return 0

    res = query_records(args)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if not res.get("ok"):
        print(f"[ERR] {res.get('error')}", file=sys.stderr)
        return 1
    print(f"[ZSXQ SSOT as_of={res['as_of_date']} latest={res['latest_parsed_time']}] matched={res['total_matched']} shown={res['returned']}")
    for i, r in enumerate(res["rows"], 1):
        tags = []
        if r["is_minutes"]:
            tags.append("纪要")
        if r["is_broker_report"]:
            tags.append("研报")
        if r["report_md_path"]:
            tags.append("MD")
        tag_s = f"[{'/'.join(tags)}]" if tags else ""
        tks = f" tickers={r['clean_tickers'][:36]}" if r["clean_tickers"] else ""
        print(f"\n{i}. {r['parsed_time']} | {r['author']} | {r['category']} {tag_s}({r['source_layer']}){tks}")
        print(f"   {r['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

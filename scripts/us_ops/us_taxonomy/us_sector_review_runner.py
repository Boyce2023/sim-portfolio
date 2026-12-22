#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""US & Global Track Review Runner: prep-next / sync-done / park / audit-l3 with Dual Guard."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MASTER_DIR = ROOT / "sim-portfolio/data/us_mainline_master"
MASTER_JSON = MASTER_DIR / "us_l3_core_pools_latest.json"
WIKI_REG = MASTER_DIR / "us_feishu_books_registry.json"
OVERRIDES_JSON = MASTER_DIR / "buwen_us_overrides.json"
PARKING_JSON = MASTER_DIR / "us_l3_review_parking_lot.json"


def _load_feishu_api():
    ns: dict = {}
    exec((ROOT / "股票研究 Equity Research/_tools/html2feishu.py").read_text(encoding="utf-8"), ns)
    return ns["api"]


def fetch_blue_and_underlined(api, doc_id: str) -> dict:
    """Extract Buwen's blue text annotations and blue-underlined core tickers (Dual Guard read)."""
    blue_notes, underlined_tks, pt = [], set(), None
    while True:
        u = f"https://open.feishu.cn/open-apis/docx/v1/documents/{doc_id}/blocks?page_size=500"
        if pt:
            u += f"&page_token={pt}"
        r = api(u, method="GET")
        d = r.get("data") or {}
        for b in d.get("items") or []:
            ek = next((k for k in ("text", "heading1", "heading2", "heading3", "bullet") if k in b), None)
            if not ek:
                continue
            for e in b[ek].get("elements") or []:
                tr = e.get("text_run") or {}
                txt = tr.get("content") or ""
                st = tr.get("text_element_style") or {}
                is_blue = st.get("text_color") in (4, 5)
                is_ul = bool(st.get("underline"))
                if is_blue and txt.strip():
                    blue_notes.append({"block_id": b["block_id"], "text": txt.strip(), "underlined": is_ul})
                if is_ul and txt.strip():
                    for m in re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z]{1,2})?\b", txt):
                        if m not in ("US", "AI", "PE", "PS", "EV", "ROIC", "FCF", "SBC", "PEG", "OPM", "MRD", "SMR", "GPU", "HBM", "EUV", "EDA", "LNG", "EPC", "IPP", "ETF", "SPY", "QQQ", "V4"):
                            underlined_tks.add(m)
        if not d.get("has_more"):
            break
        pt = d.get("page_token")
    return {"blue_notes_count": len(blue_notes), "blue_notes": blue_notes, "underlined_tickers": sorted(underlined_tks)}


def cmd_prep_next(pool_id: str) -> None:
    master = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    park = json.loads(PARKING_JSON.read_text(encoding="utf-8")) if PARKING_JSON.exists() else {}
    p = master["pools"].get(pool_id)
    if not p:
        print(f"Pool not found: {pool_id}")
        sys.exit(1)
    print(f"=== PREP NEXT: {p['book_id']} / {p['l1_name']} / {p['pool_name']} ({pool_id}, {p['pool_type']}) ===")
    print(f"Count={p['count']} | Held={p['held_tickers']} | 1B-5B Promoted={p['promoted_1b_5b']} | Global={p['global_nodes']}")
    for tk in p["tickers"]:
        s = master["stocks"][tk]
        print(f"  {tk:9s} [{s['tier_tag']:16s}] {s.get('mcap_b')}B | {s.get('what_it_does_cn','')[:42]} | SSOT={s.get('research_ssot_tier')}/{s.get('research_ssot_verdict')}")
    dec = [x for x in (park.get("low_loo_decoupled_watch") or []) if x.get("pool_id") == pool_id]
    if dec:
        print("  Low-LOO decoupled watch:", dec)


def cmd_sync_done(book_id: str) -> None:
    reg = json.loads(WIKI_REG.read_text(encoding="utf-8"))
    bk = reg["books"].get(book_id)
    if not bk:
        print(f"Book not in registry: {book_id}")
        sys.exit(1)
    api = _load_feishu_api()
    res = fetch_blue_and_underlined(api, bk["obj_token"])
    ov = json.loads(OVERRIDES_JSON.read_text(encoding="utf-8")) if OVERRIDES_JSON.exists() else {"blue_underlined_by_book": {}}
    ov.setdefault("blue_underlined_by_book", {})[book_id] = res["underlined_tickers"]
    ov.setdefault("blue_notes_count_by_book", {})[book_id] = res["blue_notes_count"]
    OVERRIDES_JSON.write_text(json.dumps(ov, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"book_id": book_id, "blue_notes_count": res["blue_notes_count"], "underlined_tickers": res["underlined_tickers"]}, ensure_ascii=False))


def cmd_park(ticker: str, target_pool: str, note: str) -> None:
    park = json.loads(PARKING_JSON.read_text(encoding="utf-8")) if PARKING_JSON.exists() else {}
    park.setdefault("manual_parked", []).append({"ticker": ticker.upper(), "target_pool": target_pool, "note": note})
    PARKING_JSON.write_text(json.dumps(park, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Parked {ticker.upper()} -> {target_pool}")


def cmd_audit_l3() -> None:
    audit = json.loads((MASTER_DIR / "us_core_pool_parity_audit.json").read_text(encoding="utf-8"))
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prep-next"); p1.add_argument("pool_id")
    p2 = sub.add_parser("sync-done"); p2.add_argument("book_id")
    p3 = sub.add_parser("park"); p3.add_argument("ticker"); p3.add_argument("target_pool"); p3.add_argument("--note", default="")
    sub.add_parser("audit-l3")
    a = ap.parse_args()
    if a.cmd == "prep-next": cmd_prep_next(a.pool_id)
    elif a.cmd == "sync-done": cmd_sync_done(a.book_id)
    elif a.cmd == "park": cmd_park(a.ticker, a.target_pool, a.note)
    elif a.cmd == "audit-l3": cmd_audit_l3()


if __name__ == "__main__":
    main()

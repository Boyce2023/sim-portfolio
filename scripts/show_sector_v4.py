#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Instant lookup & optional Tonghuashun push for the 175-subsector v4 local library."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
LIB = REPO / "research/themes/sector_v4_library_20261223"


def main():
    ap = argparse.ArgumentParser(description="Instant viewer for A-share v4 local library")
    ap.add_argument("--query", required=True, help="Subsector index (e.g. 38), slug, or keyword")
    ap.add_argument("--push-ths", action="store_true", help="Push verified pure A-share codes to Tonghuashun")
    args = ap.parse_args()

    idx = json.loads((LIB / "INDEX.json").read_text(encoding="utf-8"))
    q = args.query.strip()
    qu = q.upper()
    # Exact key match first: code_id (e.g. 04A, 001, 1), slug, or exact seg name
    exact = [
        it for it in idx["items"]
        if qu in {str(it.get("code_id", "")).upper(), str(it["idx"]).upper(), f"{it['idx']:02d}", f"{it['idx']:03d}"}
        or it["slug"].upper().startswith(qu + "_")
        or q == it["slug"]
        or q == it["seg"]
    ]
    hits = exact if exact else [it for it in idx["items"] if q in it["slug"] or q in it["seg"] or q in it["l1"]]
    if not hits:
        print(f"NO_MATCH: {q}"); return 1
    if len(hits) > 1:
        print(f"MULTIPLE_MATCHES ({len(hits)}):")
        for h in hits[:20]:
            cid = h.get("code_id") or f"{h['idx']:03d}"
            print(f"  {cid} | {h['l1']} | {h['seg']} | ths={h['ths_count']} | hk={h['hk_count']}")
        return 0
    it = hits[0]
    d = LIB / it["slug"]
    codes = (d / "ths_codes.txt").read_text(encoding="utf-8").strip()
    cid = it.get("code_id") or f"{it['idx']:03d}"
    print(f"=== [{cid}] {it['l1']} / {it['seg']} ===")
    print(f"HTML: {d / 'v4.html'}")
    print(f"THS ({it['ths_count']}): {codes}")
    print("--- BRIEF ---")
    print((d / "brief.md").read_text(encoding="utf-8"))
    rp = LIB / "BUWEN_76_RULINGS_20261223.json"
    if rp.exists():
        rdata = json.loads(rp.read_text(encoding="utf-8"))
        hits_76 = [
            x for x in rdata.get("resolved_66", [])
            if it["seg"] in (x.get("target_segs") or [])
        ]
        if hits_76:
            print("--- 争议与跨池票复核提醒（76只台账自动匹配）---")
            for h in hits_76:
                print(f"  [{h['ruling_mode']}] {h['code']} {h['name']} ({h['mcap']}亿) -> {' / '.join(h['target_segs'])} | {h['ruling_note']}")
    if args.push_ths:
        p = subprocess.run([
            "/opt/homebrew/bin/python3.13", str(REPO / "sim-portfolio/scripts/ths_recent_browse.py"),
            "--codes", codes
        ], capture_output=True, text=True)
        print("--- THS PUSH ---")
        print(p.stdout.strip() or p.stderr.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

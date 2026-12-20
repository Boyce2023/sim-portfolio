#!/opt/homebrew/bin/python3.13
"""Domain-isolated local US research & transcript hybrid search CLI (`domain="us"`).

Wraps `infra/local_hybrid_search.py` (`IsolatedLocalSearch("us", "pick_us_transcripts")`)
with M5 multi-core chunking/tokenization via `infra/parallel_compute_policy.py`.
P0 Quality Lock: search results are LOCATE-ONLY pointers; callers MUST read full
source documents before evaluating any candidate or quoting guidance.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import bm25s
import chonkie

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.local_hybrid_search import IsolatedLocalSearch, tokenize_bilingual  # noqa: E402
from infra.parallel_compute_policy import get_parallel_policy, map_parallel_cpu  # noqa: E402

INDEX_DOMAIN = "us"
INDEX_NAME = "pick_us_transcripts"
US_SCAN_ROOTS = [
    ROOT / "sim-portfolio/research-notes/us-database",
    ROOT / "research/equity",
    ROOT / "research/themes/us_buyside_scoring_30y_20261207",
]
_EXCLUDE_TOKENS = ("astock", "a股", "cn_", "china_a", "qmt", "tgb", "kaipanla", "kpl", "/_archive/", "/_cache/")
_DATE_RE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")
META_PATH = Path("/Users/huaichuaibeimeng/buwen-data/cache/search_idx/us/pick_us_transcripts/corpus_meta.json")


def _extract_pit_date(path_str: str) -> str:
    m = _DATE_RE.search(path_str)
    if not m:
        return ""
    y, mo, d = m.group(1), m.group(2), m.group(3)
    if "01" <= mo <= "12" and "01" <= d <= "31":
        return f"{y}-{mo}-{d}"
    return ""


def _collect_us_docs() -> tuple[list[dict[str, Any]], int]:
    docs: list[dict[str, Any]] = []
    total_chars = 0
    for base in US_SCAN_ROOTS:
        if not base.exists():
            continue
        for dp, _, fns in os.walk(base):
            dp_lo = dp.lower()
            if any(tok in dp_lo for tok in _EXCLUDE_TOKENS):
                continue
            for fn in sorted(fns):
                if not fn.lower().endswith((".md", ".txt")):
                    continue
                fp = Path(dp) / fn
                fp_lo = str(fp).lower()
                if any(tok in fp_lo for tok in _EXCLUDE_TOKENS):
                    continue
                sz = fp.stat().st_size
                if sz < 200 or sz > 600_000:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
                if len(txt) < 100:
                    continue
                rel = str(fp.relative_to(ROOT))
                total_chars += len(txt)
                docs.append({
                    "doc_id": rel, "source": rel, "pit_date": _extract_pit_date(rel),
                    "title": fp.stem, "text": txt, "meta": {"doc_chars": len(txt)},
                })
    return docs, total_chars


def _chunk_and_tokenize_batch(docs_batch: list[dict[str, Any]]) -> tuple[list[tuple[str, str, str, str, str, str]], list[list[str]]]:
    chunker = chonkie.RecursiveChunker(chunk_size=512)
    rows: list[tuple[str, str, str, str, str, str]] = []
    toks: list[list[str]] = []
    for d in docs_batch:
        text = str(d.get("text", "") or "").strip()
        if not text:
            continue
        for idx, ch in enumerate(chunker.chunk(text)):
            ctext = ch.text.strip()
            if not ctext:
                continue
            rows.append((
                f"{d.get('doc_id', 'doc')}#{idx}",
                str(d.get("source", "")),
                str(d.get("pit_date", "")),
                str(d.get("title", "")),
                ctext,
                json.dumps(d.get("meta", {}), ensure_ascii=False),
            ))
            toks.append(tokenize_bilingual(f"{d.get('title', '')} {ctext}"))
    return rows, toks


def rebuild_index(serial: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    docs, total_chars = _collect_us_docs()
    engine = IsolatedLocalSearch(INDEX_DOMAIN, INDEX_NAME, chunk_size=512)
    pol = get_parallel_policy("cpu_sweep")
    workers = 1 if serial else min(pol["process_workers"], max(1, len(docs) // 16))
    rows: list[tuple[str, str, str, str, str, str]] = []
    corpus_tokens: list[list[str]] = []
    if workers <= 1:
        rows, corpus_tokens = _chunk_and_tokenize_batch(docs)
    else:
        step = max(1, (len(docs) + workers - 1) // workers)
        batches = [docs[i : i + step] for i in range(0, len(docs), step)]
        for r_part, t_part in map_parallel_cpu(_chunk_and_tokenize_batch, batches, max_workers=workers):
            rows.extend(r_part)
            corpus_tokens.extend(t_part)
    with sqlite3.connect(engine.db_path) as con:
        con.execute("DELETE FROM chunks")
        con.execute("DELETE FROM sqlite_sequence WHERE name='chunks'")
        con.executemany(
            "INSERT INTO chunks(doc_id,source,pit_date,title,text,meta_json) VALUES (?,?,?,?,?,?)",
            rows,
        )
    if corpus_tokens:
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        retriever.save(str(engine.bm25_dir))
    meta = {
        "domain": INDEX_DOMAIN, "index_name": INDEX_NAME, "workers": workers,
        "memory_tier": pol["memory_tier"], "docs": len(docs), "chunks": len(rows),
        "corpus_chars": total_chars, "corpus_mb": round(total_chars / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def search_transcripts(query: str, top_k: int = 5, as_of_pit: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    engine = IsolatedLocalSearch(INDEX_DOMAIN, INDEX_NAME, chunk_size=512)
    hits = engine.search(query, top_k=top_k, as_of_pit=as_of_pit)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    returned_chars = sum(len(str(h.get("text", ""))) for h in hits)
    matched_doc_chars = sum({str(h["source"]): int((h.get("meta") or {}).get("doc_chars", 0)) for h in hits}.values())
    corpus_chars = int(json.loads(META_PATH.read_text(encoding="utf-8")).get("corpus_chars", 0)) if META_PATH.exists() else 0
    saved_vs_docs = round((1.0 - returned_chars / max(1, matched_doc_chars)) * 100.0, 1) if matched_doc_chars else 0.0
    saved_vs_corpus = round((1.0 - returned_chars / max(1, corpus_chars)) * 100.0, 2) if corpus_chars else 0.0
    full_hits = [
        {
            "doc_id": h["doc_id"], "source_path": str(ROOT / h["source"]),
            "pit_date": h["pit_date"], "score": h["score"],
            "full_chunk_text": str(h["text"]),
        }
        for h in hits
    ]
    return {
        "domain": INDEX_DOMAIN, "index": INDEX_NAME, "query": query,
        "policy": "LOCATE_ONLY_MUST_READ_FULL_SOURCE_BEFORE_CANDIDATE_JUDGMENT",
        "elapsed_ms": elapsed_ms, "hits_count": len(full_hits),
        "returned_chars": returned_chars, "matched_docs_chars": matched_doc_chars,
        "saved_vs_matched_docs_pct": saved_vs_docs, "saved_vs_corpus_pct": saved_vs_corpus,
        "hits": full_hits,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Domain-isolated US transcript/notes local hybrid search CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("--serial", action="store_true")
    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("--top", type=int, default=5)
    ps.add_argument("--as-of", default=None)
    args = ap.parse_args()
    if args.cmd == "build":
        print(json.dumps(rebuild_index(serial=args.serial), ensure_ascii=False))
    else:
        print(json.dumps(search_transcripts(args.query, top_k=args.top, as_of_pit=args.as_of), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

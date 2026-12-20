#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""A-share PIT notices & flash-news local hybrid search wrapper.

Wraps `infra/local_hybrid_search.IsolatedLocalSearch("ashare", "astock_pit_news")`
with read-only SQLite access and post-retrieval PIT / sec_code double-checks.
"""
from __future__ import annotations

import argparse, json, os, re, sqlite3, sys, time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
assert "yfinance" not in sys.modules, "D12 violation: yfinance is forbidden for A-shares"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.local_hybrid_search import IsolatedLocalSearch  # noqa: E402

INDEX_DOMAIN, DEFAULT_INDEX_NAME = "ashare", "astock_pit_news"
NOTICES_DB = ROOT / "sim-portfolio/data/cninfo_notices_5y_pit.db"
FLASH_DB = ROOT / "sim-portfolio/data/flash_news_5y_pit.db"
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CODE_RE = re.compile(r"^\d{1,6}$")


def _try_parse_date(value: object) -> str:
    txt = str(value or "").strip()[:10]
    if not _DATE_RE.fullmatch(txt):
        return ""
    try:
        datetime.strptime(txt, "%Y-%m-%d")
        return txt
    except ValueError:
        return ""


def _validate_date(value: str | None, field: str = "date") -> str:
    txt = str(value or "").strip()
    parsed = _try_parse_date(txt)
    if not parsed or parsed != txt:
        raise ValueError(f"{field} must be YYYY-MM-DD, got {value!r}")
    return parsed


def _norm_sec_code(sec_code: str | None) -> str:
    raw = str(sec_code or "").strip()
    if not raw:
        return ""
    if not _CODE_RE.fullmatch(raw):
        raise ValueError(f"sec_code must be 1-6 digits, got {sec_code!r}")
    return raw.zfill(6)


def _query_ro(db_path: Path, sql: str, params: tuple[str, str], limit: int) -> list[tuple[Any, ...]]:
    if limit <= 0:
        return []
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite DB not found: {db_path}")
    with sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True) as con:
        rows = con.execute(sql, params).fetchall()
    return rows if len(rows) <= limit else [rows[int(i * len(rows) / limit)] for i in range(limit)]


def _load_notice_docs(start_date: str, end_date: str, max_notices: int) -> list[dict[str, Any]]:
    sql = ("SELECT ann_id, sec_code, sec_name, title, ann_type, pub_datetime_cst, trade_date_avail "
           "FROM notices WHERE trade_date_avail IS NOT NULL AND trade_date_avail != '' "
           "AND trade_date_avail >= ? AND trade_date_avail <= ? ORDER BY trade_date_avail ASC, ann_id ASC")
    docs: list[dict[str, Any]] = []
    for ann_id, sec_code, sec_name, title, ann_type, pub_dt, trade_avail in _query_ro(NOTICES_DB, sql, (start_date, end_date), max_notices):
        pit_date, title_s = _try_parse_date(trade_avail), str(title or "").strip()
        if not pit_date or not title_s:
            continue
        code_raw = str(sec_code or "").strip()
        code6 = code_raw.zfill(6) if _CODE_RE.fullmatch(code_raw) else code_raw
        name_s, type_s = str(sec_name or "").strip(), str(ann_type or "").strip()
        docs.append({
            "doc_id": f"notice_{ann_id}", "source": "cninfo_notices", "pit_date": pit_date,
            "title": f"[{code6} {name_s}] {title_s}".strip(), "text": f"{code6} {name_s} {type_s} {title_s}".strip(),
            "meta": {"sec_code": code6, "sec_name": name_s, "ann_type": type_s, "pub_datetime_cst": str(pub_dt or "").strip(), "db_source": "cninfo_notices"},
        })
    return docs


def _load_flash_docs(start_date: str, end_date: str, max_flash: int) -> list[dict[str, Any]]:
    next_day = (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    sql = "SELECT news_id, source, pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst >= ? AND pub_datetime_cst < ? ORDER BY pub_datetime_cst ASC, news_id ASC"
    docs: list[dict[str, Any]] = []
    for news_id, src, pub_dt, title, content in _query_ro(FLASH_DB, sql, (start_date, next_day), max_flash):
        pit_date, title_s, body_s = _try_parse_date(pub_dt), str(title or "").strip(), str(content or "").strip()
        full_text = f"{title_s} {body_s}".strip()
        if not pit_date or pit_date < start_date or pit_date > end_date or not full_text:
            continue
        src_s = str(src or "flash").strip()
        docs.append({
            "doc_id": f"flash_{news_id}", "source": src_s, "pit_date": pit_date,
            "title": title_s or body_s[:60], "text": full_text[:1200],
            "meta": {"sec_code": "", "sec_name": "", "ann_type": src_s, "pub_datetime_cst": str(pub_dt or "").strip(), "db_source": "flash_news"},
        })
    return docs


def build_pit_index(
    start_date: str, end_date: str, max_notices: int = 3000, max_flash: int = 3000,
    index_name: str = DEFAULT_INDEX_NAME,
) -> dict[str, Any]:
    """Build PIT-clean local hybrid index from cninfo notices and flash news."""
    s_dt, e_dt = _validate_date(start_date, "start_date"), _validate_date(end_date, "end_date")
    if s_dt > e_dt:
        raise ValueError(f"start_date {s_dt} > end_date {e_dt}")
    t0 = time.perf_counter()
    notices, flash = _load_notice_docs(s_dt, e_dt, max_notices), _load_flash_docs(s_dt, e_dt, max_flash)
    stats = IsolatedLocalSearch(INDEX_DOMAIN, index_name).rebuild(notices + flash)
    return {
        "domain": INDEX_DOMAIN, "index_name": index_name, "start_date": s_dt, "end_date": e_dt,
        "notices_docs": len(notices), "flash_docs": len(flash),
        "docs": stats["docs"], "chunks": stats["chunks"], "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def search_pit(
    query: str, as_of_pit: str, top_k: int = 8, sec_code: str | None = None,
    index_name: str = DEFAULT_INDEX_NAME,
) -> list[dict[str, Any]]:
    """Search PIT index with mandatory as_of_pit validation and post-filter guard."""
    pit_cut = _validate_date(as_of_pit, "as_of_pit")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    norm_code, q_str = _norm_sec_code(sec_code), str(query or "").strip()
    if not q_str:
        return []
    engine = IsolatedLocalSearch(INDEX_DOMAIN, index_name)
    fetch_k = max(top_k * 20, 200) if norm_code else max(top_k * 5, 40)
    out: list[dict[str, Any]] = []
    for k_try in (fetch_k, fetch_k * 4):
        raw = engine.search(q_str, top_k=k_try, as_of_pit=pit_cut)
        out.clear()
        for item in raw:
            pit_dt = _try_parse_date(item.get("pit_date"))
            if not pit_dt or pit_dt > pit_cut:
                continue
            meta_raw = item.get("meta")
            meta: dict[str, Any] = meta_raw if isinstance(meta_raw, dict) else {}
            if norm_code and str(meta.get("sec_code", "")).strip().zfill(6) != norm_code:
                continue
            item["guard"] = "LOCATE_ONLY_READ_FULL_RECORD_FROM_RO_DB"
            out.append(item)
            if len(out) >= top_k:
                return out
        if len(raw) < k_try:
            break
    return out


def fetch_full_record(doc_id: str) -> dict[str, Any] | None:
    """Fetch complete untruncated original record by doc_id from read-only SQLite (anti-snippet-only guard)."""
    base_id = str(doc_id or "").split("#", 1)[0]
    if base_id.startswith("notice_"):
        ann_id = base_id.split("_", 1)[1]
        with sqlite3.connect(f"file:{NOTICES_DB.resolve()}?mode=ro", uri=True) as con:
            row = con.execute(
                "SELECT ann_id, sec_code, sec_name, title, ann_type, pub_datetime_cst, trade_date_avail "
                "FROM notices WHERE ann_id = ?",
                (ann_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "db_source": "cninfo_notices_5y_pit", "ann_id": row[0], "sec_code": row[1],
            "sec_name": row[2], "title": row[3], "ann_type": row[4],
            "pub_datetime_cst": row[5], "pit_date": row[6],
        }
    if base_id.startswith("flash_"):
        news_id = base_id.split("_", 1)[1]
        with sqlite3.connect(f"file:{FLASH_DB.resolve()}?mode=ro", uri=True) as con:
            row = con.execute(
                "SELECT news_id, source, pub_datetime_cst, title, content FROM flash_news WHERE news_id = ?",
                (news_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "db_source": "flash_news_5y_pit", "news_id": row[0], "source": row[1],
            "pub_datetime_cst": row[2], "title": row[3], "full_content": row[4],
        }
    return None


def run_benchmark(index_name: str = DEFAULT_INDEX_NAME) -> dict[str, Any]:
    """Run real-data index build, zero-future-leak check, and recall latency benchmark."""
    build_info = build_pit_index("2024-09-18", "2024-10-15", 3000, 3000, index_name)
    guard_ok = False
    try:
        search_pit("回购", as_of_pit="", top_k=5, index_name=index_name)
    except ValueError:
        guard_ok = True

    def _run(q: str, pit: str) -> tuple[list[dict[str, Any]], float, int]:
        ts = time.perf_counter()
        res = search_pit(q, as_of_pit=pit, top_k=8, index_name=index_name)
        return res, (time.perf_counter() - ts) * 1000.0, sum(1 for r in res if not r["pit_date"] or r["pit_date"] > pit)

    q_yh = "永辉超市 名创优品 股权转让"
    res_pre, ms_pre, leaks_pre = _run(q_yh, "2024-09-22")
    res_post, ms_post, leaks_post = _run(q_yh, "2024-09-25")
    yh_hits = [r for r in res_post if any(k in r["title"] + r["text"] for k in ("永辉", "名创优品")) and "2024-09-23" <= r["pit_date"] <= "2024-09-25"]
    latencies: list[float] = [ms_pre, ms_post]
    topics: list[dict[str, Any]] = []
    for tq in ("立案调查 减持 风险提示", "回购 重组 控制权变更"):
        tres, dt_ms, tleaks = _run(tq, "2024-10-15")
        latencies.append(dt_ms)
        topics.append({"q": tq, "hits": len(tres), "max_pit": max((r["pit_date"] for r in tres), default=""), "leaks": tleaks, "ms": round(dt_ms, 2)})
    return {
        "ok": guard_ok and leaks_pre == 0 and leaks_post == 0 and all(c["leaks"] == 0 for c in topics),
        "build": build_info, "guard_rejected_empty_pit": guard_ok,
        "zero_leak": {"as_of": "2024-09-22", "hits": len(res_pre), "leaks": leaks_pre, "max_pit": max((r["pit_date"] for r in res_pre), default=""), "top": [f"{r['pit_date']}:{r['title'][:20]}" for r in res_pre[:2]]},
        "post_release": {"as_of": "2024-09-25", "hits": len(res_post), "event_hits_0923_25": len(yh_hits), "leaks": leaks_post, "top": [f"{r['pit_date']}:{r['title'][:22]}" for r in yh_hits[:3]]},
        "topics": topics, "avg_query_ms": round(sum(latencies) / len(latencies), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="PIT A-share notices & flash news search")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--start-date", default="2024-09-18")
    ap.add_argument("--end-date", default="2024-10-15")
    ap.add_argument("--max-notices", type=int, default=3000)
    ap.add_argument("--max-flash", type=int, default=3000)
    ap.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    ap.add_argument("--query", default="")
    ap.add_argument("--as-of-pit", default="")
    ap.add_argument("--sec-code", default="")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()
    out: dict[str, Any] = {}
    if args.benchmark:
        out = run_benchmark(index_name=args.index_name)
    else:
        if args.rebuild:
            out["build"] = build_pit_index(args.start_date, args.end_date, args.max_notices, args.max_flash, args.index_name)
        if args.query:
            t0 = time.perf_counter()
            hits = search_pit(args.query, args.as_of_pit, args.top_k, args.sec_code or None, args.index_name)
            out["query_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            out["hits"] = [{"pit": h["pit_date"], "src": h["source"], "sc": h["score"], "title": h["title"][:40]} for h in hits]
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

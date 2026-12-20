#!/opt/homebrew/bin/python3.13
"""US-domain research engineering CLI integrating Wave 3 open-source infra tools.

Strictly domain="us" only (never touches ashare domain or portfolio_state.json).
Subcommands:
  fetch-web <url_or_html>      Clean Markdown + publish date (Scrapling/Defuddle/Trafilatura)
  read-excel <xlsx_path>       Formualizer Rust recalc + ExStruct light compact digest (zero GUI)
  ocr <image_or_pdf_path>      Local Apple Silicon MLX PaddleOCR-VL / MinerU PDF parser
  index-reports                Build us/us_stock_html_reports chunk+BM25s index (clean Markdown)
  search-reports <query>       Query us/us_stock_html_reports (or us/buyside_1520_library)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
INFRA_DIR = ROOT / "infra"
REPORT_ROOTS = [ROOT / "research/equity", ROOT / "股票研究 Equity Research"]
SKIP_PARTS = frozenset({"_cache", "_archive", "_tools", "node_modules", "__pycache__"})
ASHARE_DIR_PAT = re.compile(r"(A股|a股|沪深|中证|港A|(?:^|[/_.-])(?:60\d{4}|688\d{3}|00\d{4}|30\d{4})(?:[/_.-]|$))")
DATE_PAT = re.compile(r"(202\d)[._-]?(\d{2})[._-]?(\d{2})")


def _load_infra(name: str) -> Any:
    if str(INFRA_DIR) not in sys.path:
        sys.path.insert(0, str(INFRA_DIR))
    import importlib
    return importlib.import_module(name)


def _infer_pit_date(path: Path) -> str:
    m = DATE_PAT.search(str(path))
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return ""


def _iter_us_report_htmls() -> list[Path]:
    out: list[Path] = []
    for base in REPORT_ROOTS:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.html")):
            rel = p.relative_to(base)
            if (set(rel.parts) & SKIP_PARTS) or any(part.startswith(".") for part in rel.parts) or p.name.startswith("_"):
                continue
            if ASHARE_DIR_PAT.search(str(rel)):
                continue
            out.append(p)
    return out


def cmd_fetch_web(target: str, prefer: str, no_cache: bool, full: bool = False) -> dict[str, Any]:
    wcf = _load_infra("web_clean_fetch")
    hub = _load_infra("isolated_cache_hub")
    ckey = f"{prefer}:{target}"
    res: dict[str, Any] | None = None
    hit_flag = False
    if not no_cache:
        cached = hub.get_json("us", "us", "us_web_clean", ckey)
        if isinstance(cached, dict):
            res, hit_flag = cached, True
    if res is None:
        t0 = time.perf_counter()
        p = Path(target)
        if p.is_file():
            res = wcf.extract_clean_markdown(p.read_text(encoding="utf-8", errors="ignore"), url=str(p), prefer=prefer)
        else:
            res = wcf.fetch_clean_markdown(target, prefer=prefer)
        res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        hub.put_json("us", "us", "us_web_clean", ckey, res, ttl_sec=86400)
    md_path = hub.put_text("us", "us", "us_web_clean_md", ckey, str(res.get("markdown", "")), ttl_sec=86400)
    out = {k: v for k, v in res.items() if k != "markdown"}
    out["cache"] = "HIT" if hit_flag else "MISS"
    out["full_text_path"] = str(md_path)
    if full:
        out["markdown"] = str(res.get("markdown", ""))
    else:
        out["_QUALITY_GATE"] = "LOCATE_ONLY: 严禁仅凭摘要下结论，做研究与证伪判断必须 read_file 读取 full_text_path 完整原文"
    return out


def cmd_read_excel(xlsx_path: str, max_rows: int = 10, sheet: str | None = None, full: bool = False) -> dict[str, Any]:
    ett = _load_infra("excel_token_tools")
    p = Path(xlsx_path).resolve()
    rc = ett.recalc_workbook_fast(p)
    use_compact = not full
    ex = ett.extract_xlsx_compact(
        p, mode="light",
        sheets=[sheet] if sheet else None,
        max_rows=None if full else max_rows,
        compact_summary=use_compact,
    )
    raw_c = int(ex.get("raw_json_chars") or ex["json_chars"])
    comp_c = int(ex["json_chars"])
    out: dict[str, Any] = {
        "file": p.name, "abs_path": str(p), "file_bytes": ex["file_bytes"], "sheets": rc["sheet_count"],
        "sheet_names": rc["sheets"], "recalc_s": rc["elapsed_s"], "extract_s": ex["elapsed_s"],
        "raw_json_chars": raw_c, "output_chars": comp_c,
        "saved_pct": round((1.0 - comp_c / max(1, raw_c)) * 100.0, 1),
        "full_mode": full, "data": ex["data"],
    }
    if use_compact:
        out["_QUALITY_GATE"] = "LOCATE_ONLY: compact_summary仅用于定位Sheet与表头；做财务判断/持仓证伪必须加 --full --sheet <名> 或直接读完整原表"
    return out


def cmd_ocr(media_path: str, max_pages: int, no_cache: bool, full: bool = False) -> dict[str, Any]:
    lmo = _load_infra("local_media_ocr")
    hub = _load_infra("isolated_cache_hub")
    p = Path(media_path).resolve()
    ckey = f"{p}:{p.stat().st_mtime_ns}:p{max_pages}"
    out_rec: dict[str, Any] | None = None
    hit_flag = False
    if not no_cache:
        cached = hub.get_json("us", "us", "us_media_ocr", ckey)
        if isinstance(cached, dict):
            out_rec, hit_flag = cached, True
    if out_rec is None:
        if p.suffix.lower() == ".pdf":
            raw = lmo.ocr_pdf_pages_mlx(p, max_pages=max_pages)
            txt = "\n\n".join(f"[p{pg['page']}] {pg['text']}" for pg in raw.get("pages", []))
            out_rec = {"file": p.name, "kind": "pdf", "pages_ocr": len(raw.get("pages", [])), "total_pages": raw.get("total_pages"), "elapsed_s": raw["elapsed_s"], "chars": len(txt), "text": txt}
        else:
            raw = lmo.ocr_image_mlx(p)
            txt = str(raw.get("text", ""))
            out_rec = {"file": p.name, "kind": "image", "elapsed_s": raw["elapsed_s"], "chars": len(txt), "text": txt}
        hub.put_json("us", "us", "us_media_ocr", ckey, out_rec, ttl_sec=7 * 86400)
    full_txt = str(out_rec.get("text", ""))
    txt_path = hub.put_text("us", "us", "us_media_ocr_txt", ckey, full_txt, ttl_sec=7 * 86400)
    res = {k: v for k, v in out_rec.items() if k != "text"}
    res["cache"] = "HIT" if hit_flag else "MISS"
    res["full_text_path"] = str(txt_path)
    if full:
        res["text"] = full_txt
    else:
        res["_QUALITY_GATE"] = "LOCATE_ONLY: 严禁仅凭预览下结论，核验数字与原文必须 read_file 读取 full_text_path 或加 --full"
    return res


def _extract_one_html_worker(fp_str: str) -> dict[str, Any] | None:
    fp = Path(fp_str)
    wcf = _load_infra("web_clean_fetch")
    html = fp.read_text(encoding="utf-8", errors="ignore")
    res = wcf.extract_clean_markdown(html, url=fp_str, prefer="trafilatura")
    md = str(res.get("markdown") or "").strip()
    if len(md) < 80:
        return None
    rel = str(fp.relative_to(ROOT))
    return {
        "raw_chars": int(res.get("raw_chars") or len(html)),
        "clean_chars": len(md),
        "doc": {
            "doc_id": rel, "source": rel, "pit_date": _infer_pit_date(fp),
            "title": str(res.get("title") or fp.stem), "text": md,
            "meta": {"ticker_dir": fp.parent.name, "file": fp.name},
        },
    }


def cmd_index_reports(index_name: str = "us_stock_html_reports") -> dict[str, Any]:
    pcp = _load_infra("parallel_compute_policy")
    lhs = _load_infra("local_hybrid_search")
    t0 = time.perf_counter()
    files = _iter_us_report_htmls()
    pol = pcp.get_parallel_policy("cpu_sweep")
    extracted = pcp.map_parallel_cpu(_extract_one_html_worker, [str(fp) for fp in files])
    docs: list[dict[str, Any]] = []
    raw_total, clean_total = 0, 0
    for item in extracted:
        if not item:
            continue
        raw_total += int(item["raw_chars"])
        clean_total += int(item["clean_chars"])
        docs.append(item["doc"])
    engine = lhs.IsolatedLocalSearch("us", index_name, chunk_size=512)
    stats = engine.rebuild(docs)
    return {
        "domain": "us", "index": index_name, "workers": pol["process_workers"], "memory_tier": pol["memory_tier"],
        "files_scanned": len(files), "docs_indexed": stats["docs"], "chunks": stats["chunks"],
        "raw_chars": raw_total, "clean_chars": clean_total,
        "denoise_saved_pct": round((1.0 - clean_total / max(1, raw_total)) * 100.0, 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def cmd_search_reports(query: str, index_name: str, top_k: int, as_of: str | None) -> dict[str, Any]:
    lhs = _load_infra("local_hybrid_search")
    t0 = time.perf_counter()
    engine = lhs.IsolatedLocalSearch("us", index_name, chunk_size=512)
    hits = engine.search(query, top_k=top_k, as_of_pit=as_of)
    ret_chars = sum(len(str(h.get("text", ""))) for h in hits)
    return {
        "domain": "us", "index": index_name, "query": query, "elapsed_s": round(time.perf_counter() - t0, 4),
        "hits": len(hits), "returned_chars": ret_chars,
        "_QUALITY_GATE": "LOCATE_ONLY: 切片仅用于定位目标研报，做个股/持仓证伪与财务判断必须 read_file 读取 abs_path 完整原文与完整Excel表",
        "results": [
            {"doc_id": h["doc_id"], "abs_path": str(ROOT / h["source"]), "pit_date": h["pit_date"], "score": h["score"], "chunk_text": h["text"]}
            for h in hits
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="US domain Wave-3/4 research engineering CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_w = sub.add_parser("fetch-web")
    p_w.add_argument("target")
    p_w.add_argument("--prefer", default="trafilatura", choices=["defuddle", "trafilatura"])
    p_w.add_argument("--no-cache", action="store_true")
    p_w.add_argument("--full", action="store_true")
    p_x = sub.add_parser("read-excel")
    p_x.add_argument("path")
    p_x.add_argument("--sheet", default=None)
    p_x.add_argument("--full", action="store_true")
    p_o = sub.add_parser("ocr")
    p_o.add_argument("path")
    p_o.add_argument("--max-pages", type=int, default=2)
    p_o.add_argument("--no-cache", action="store_true")
    p_o.add_argument("--full", action="store_true")
    p_i = sub.add_parser("index-reports")
    p_i.add_argument("--index", default="us_stock_html_reports")
    p_s = sub.add_parser("search-reports")
    p_s.add_argument("query")
    p_s.add_argument("--index", default="us_stock_html_reports")
    p_s.add_argument("--top-k", type=int, default=5)
    p_s.add_argument("--as-of", default=None)
    args = ap.parse_args()
    if args.cmd == "fetch-web":
        out = cmd_fetch_web(args.target, args.prefer, args.no_cache, full=args.full)
    elif args.cmd == "read-excel":
        out = cmd_read_excel(args.path, sheet=args.sheet, full=args.full)
    elif args.cmd == "ocr":
        out = cmd_ocr(args.path, args.max_pages, args.no_cache, full=args.full)
    elif args.cmd == "index-reports":
        out = cmd_index_reports(args.index)
    else:
        out = cmd_search_reports(args.query, args.index, args.top_k, args.as_of)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/opt/homebrew/bin/python3.13
"""Mode 1 deterministic US web denoising & 6-K/research PDF table extraction CLI.

Integrates `infra/web_clean_fetch.py` + `infra/local_media_ocr.py` with
`infra/isolated_cache_hub.py` strictly under `domain="us"` (zero A-share access).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.isolated_cache_hub import get_json, put_json, put_text  # noqa: E402
from infra.local_media_ocr import MLX_PYTHON, ocr_image_mlx, parse_pdf_mineru  # noqa: E402
from infra.web_clean_fetch import fetch_clean_markdown  # noqa: E402

DOMAIN = "us"
ALLOWED_ROLES = frozenset({"pick", "us", "research"})
_ASHARE_BLOCK = ("astock", "a股", "china_a", "cn_", "kaipanla", "kpl", "tgb", "qmt")
_FORBIDDEN_SITES = ("xiaohongshu.com", "xhslink.com", "xhscdn.com", "小红书")


def _ensure_local_proxy() -> None:
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.4):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    except OSError:
        pass


def _guard_us_path(target: str) -> None:
    lo = target.lower()
    if any(k in lo for k in _FORBIDDEN_SITES):
        raise PermissionError(f"P0 permanent ban: forbidden site blocked: {target}")
    if any(k in lo for k in _ASHARE_BLOCK):
        raise PermissionError(f"Cross-domain A-share target blocked in US ingest CLI: {target}")


def ingest_web(url: str, role: str = "pick", refresh: bool = False, timeout: int = 20) -> dict[str, Any]:
    if role not in ALLOWED_ROLES:
        raise PermissionError(f"Role {role!r} forbidden for domain='us'")
    _guard_us_path(url)
    t0 = time.perf_counter()
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    cached = None if refresh else get_json(DOMAIN, role, "us_mode1_web", key)
    if isinstance(cached, dict):
        return {**cached, "cache_hit": True, "elapsed_s": round(time.perf_counter() - t0, 4)}
    _ensure_local_proxy()
    res = fetch_clean_markdown(url, timeout=timeout)
    md_text = str(res.get("markdown", ""))
    full_fp = put_text(DOMAIN, role, "us_mode1_web_full", key, md_text, ttl_sec=86400)
    payload = {
        "domain": DOMAIN, "url": url, "status": res.get("status"),
        "engine": res.get("engine"), "title": res.get("title"),
        "published_date": res.get("published_date"),
        "raw_chars": res.get("raw_chars", 0), "clean_chars": res.get("clean_chars", 0),
        "saved_pct": res.get("saved_pct", 0.0), "full_text_path": str(full_fp),
        "markdown": md_text,
    }
    put_json(DOMAIN, role, "us_mode1_web", key, payload, ttl_sec=86400)
    return {**payload, "cache_hit": False, "elapsed_s": round(time.perf_counter() - t0, 3)}


def _render_pdf_pages_to_png(pdf_path: Path, max_pages: int = 2, dpi: int = 160) -> list[Path]:
    """Render first N pages via MLX venv PyMuPDF for direct `ocr_image_mlx` fallback."""
    out_dir = Path(tempfile.mkdtemp(prefix="pick_pdf_ocr_"))
    code = (
        "import json, sys, fitz, os\n"
        "pdf, out_d, n_max, dpi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])\n"
        "doc = fitz.open(pdf); paths = []\n"
        "for i in range(min(len(doc), n_max)):\n"
        "    p = os.path.join(out_d, f'p{i+1}.png')\n"
        "    doc[i].get_pixmap(dpi=dpi).save(p); paths.append(p)\n"
        "print(json.dumps(paths))\n"
    )
    r = subprocess.run([str(MLX_PYTHON), "-c", code, str(pdf_path), str(out_dir), str(max_pages), str(dpi)], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"PDF render failed: {(r.stderr or r.stdout)[-300:]}")
    return [Path(p) for p in json.loads(r.stdout.strip().splitlines()[-1])]


def ingest_pdf(pdf_path: str | Path, pages: str = "1-2", role: str = "pick", refresh: bool = False) -> dict[str, Any]:
    if role not in ALLOWED_ROLES:
        raise PermissionError(f"Role {role!r} forbidden for domain='us'")
    p = Path(pdf_path).resolve()
    _guard_us_path(str(p))
    if not p.is_file():
        raise FileNotFoundError(f"PDF not found: {p}")
    t0 = time.perf_counter()
    key = hashlib.sha256(f"{p}:{int(p.stat().st_mtime)}:{pages}".encode("utf-8")).hexdigest()[:16]
    cached = None if refresh else get_json(DOMAIN, role, "us_mode1_pdf", key)
    if isinstance(cached, dict):
        return {**cached, "cache_hit": True, "elapsed_s": round(time.perf_counter() - t0, 4)}
    raw_bytes = p.stat().st_size
    total_pages: int | None = None
    parsed_pages: int | None = None
    try:
        res = parse_pdf_mineru(p, pages=pages)
        engine = str(res.get("engine", "mineru"))
        if "stdout" in res:
            text = str(res.get("stdout", ""))
        else:
            pgs = res.get("pages", [])
            parsed_pages = len(pgs)
            total_pages = int(res["total_pages"]) if res.get("total_pages") else None
            text = "\n\n".join(str(pg.get("text", "")) for pg in pgs)
    except Exception as exc:
        max_p = max(1, min(10, int(pages.split("-")[-1]) if "-" in pages else 1))
        pngs = _render_pdf_pages_to_png(p, max_pages=max_p)
        try:
            parts = [ocr_image_mlx(img, prompt="Table Recognition:")["text"] for img in pngs]
            text = "\n\n".join(parts)
            parsed_pages = len(parts)
            engine = f"mlx_image_ocr_fallback({type(exc).__name__})"
        finally:
            for img in pngs:
                if img.exists():
                    img.unlink()
            if pngs and pngs[0].parent.exists():
                pngs[0].parent.rmdir()
    full_fp = put_text(DOMAIN, role, "us_mode1_pdf_full", key, text, ttl_sec=7 * 86400)
    incomplete = bool(total_pages is not None and parsed_pages is not None and parsed_pages < total_pages)
    payload = {
        "domain": DOMAIN, "path": str(p), "pages": pages, "engine": engine,
        "parsed_pages": parsed_pages, "total_pages": total_pages,
        "incomplete_pages_warning": incomplete, "full_text_path": str(full_fp),
        "file_bytes": raw_bytes, "extracted_chars": len(text), "text": text,
    }
    put_json(DOMAIN, role, "us_mode1_pdf", key, payload, ttl_sec=7 * 86400)
    return {**payload, "cache_hit": False, "elapsed_s": round(time.perf_counter() - t0, 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Mode 1 US web denoising & PDF table OCR CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pw = sub.add_parser("web")
    pw.add_argument("url")
    pw.add_argument("--role", default="pick", choices=sorted(ALLOWED_ROLES))
    pw.add_argument("--refresh", action="store_true")
    pw.add_argument("--full", action="store_true", help="Print full cleaned markdown (never truncate)")
    pp = sub.add_parser("pdf")
    pp.add_argument("path")
    pp.add_argument("--pages", default="1-5")
    pp.add_argument("--role", default="pick", choices=sorted(ALLOWED_ROLES))
    pp.add_argument("--refresh", action="store_true")
    pp.add_argument("--full", action="store_true", help="Print full extracted text (never truncate)")
    args = ap.parse_args()
    if args.cmd == "web":
        r = ingest_web(args.url, role=args.role, refresh=args.refresh)
        if args.full:
            print(str(r.get("markdown", "")))
            return 0
        out = {k: v for k, v in r.items() if k != "markdown"}
        out["policy"] = "PREVIEW_ONLY_MUST_READ_full_text_path_BEFORE_JUDGING"
        out["preview"] = str(r.get("markdown", ""))[:300]
    else:
        r = ingest_pdf(args.path, pages=args.pages, role=args.role, refresh=args.refresh)
        if args.full:
            print(str(r.get("text", "")))
            return 0
        out = {k: v for k, v in r.items() if k != "text"}
        out["policy"] = "PREVIEW_ONLY_MUST_READ_full_text_path_BEFORE_JUDGING"
        out["preview"] = str(r.get("text", ""))[:300]
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

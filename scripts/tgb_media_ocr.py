#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Taoguba media downloader + Apple Vision M5 OCR (guarded serial polite download, zero failure poisoning)."""
from __future__ import annotations

import hashlib, json, random, subprocess, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM_DIR = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocr_mlx_adapter import try_mlx_ocr  # noqa: E402
MEDIA_DIR = SIM_DIR / "data/cold_data/tgb_media"
MANIFEST = MEDIA_DIR / "image_manifest.jsonl"
IMG_ROOT = MEDIA_DIR / "images"
OCR_ROOT = MEDIA_DIR / "ocr_raw"
OCR_BIN = SIM_DIR / "backtests_astock/v3_long_term_strategy/zsxq_media_tools/ocr_vision"
HEADERS = {"Referer": "https://www.tgb.cn/"}


def _url_hash(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def load_ocr_cache() -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    OCR_ROOT.mkdir(parents=True, exist_ok=True)
    for fp in sorted(OCR_ROOT.glob("*.jsonl")):
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
                # Only treat OK or permanent TINY_FILE/404 as permanently cached (transient errors remain retryable)
                st = str(o.get("status") or "")
                if o.get("url") and (st == "OK" or "TINY_FILE" in st or "404" in st):
                    cache[o["url"]] = o
            except Exception:
                continue
    return cache


def _download_one(sess: Any, it: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    ym = str(it.get("pub_dt") or "unknown")[:7]
    out_dir = IMG_ROOT / ym
    out_dir.mkdir(parents=True, exist_ok=True)
    url = it["url"]
    ext = ".png" if ".png" in url.lower() else (".webp" if ".webp" in url.lower() else ".jpg")
    tag = f"{it['pid']}_{it['src_type']}_{it.get('rid') or '0'}_{it['img_idx']}_{_url_hash(url)}{ext}"
    fpath = out_dir / tag
    if fpath.exists() and fpath.stat().st_size > 2048:
        return {**it, "local_path": str(fpath), "dl_err": None}, False
    try:
        resp = sess.get(url, timeout=(6.0, 15.0), min_delay=0.7)
        if resp.status_code == 404:
            return {**it, "local_path": None, "dl_err": "HTTP_404"}, False
        resp.raise_for_status()
        data = resp.content
        if len(data) < 2500:
            return {**it, "local_path": None, "dl_err": "TINY_FILE"}, False
        tmp = fpath.with_suffix(fpath.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(fpath)
        return {**it, "local_path": str(fpath), "dl_err": None}, False
    except Exception as exc:
        from crawler_http_client import CrawlerBlockedError
        blocked = isinstance(exc, CrawlerBlockedError)
        return {**it, "local_path": None, "dl_err": str(exc)[:100]}, blocked


def run_tgb_media_ocr(items: list[dict[str, Any]]) -> dict[str, str]:
    """Download + Apple Vision OCR any uncached Taoguba image URLs; returns {url: ocr_text}."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_ocr_cache()
    seen_manifest = set()
    if MANIFEST.exists():
        for ln in MANIFEST.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                seen_manifest.add(json.loads(ln).get("url"))
            except Exception:
                continue
    todo: list[dict[str, Any]] = []
    new_manifest: list[dict[str, Any]] = []
    seen_todo: set[str] = set()
    for it in items:
        u = str(it.get("url") or "").strip()
        if not u:
            continue
        if u not in seen_manifest:
            seen_manifest.add(u)
            new_manifest.append(it)
        if u not in cache and u not in seen_todo:
            seen_todo.add(u)
            todo.append(it)
    if new_manifest:
        with MANIFEST.open("a", encoding="utf-8") as mf:
            for row in new_manifest:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
    if todo:
        from crawler_guard_lib import guard_check
        from crawler_http_client import GuardedHttpSession
        ok_img, _, img_budget = guard_check("image.tgb.cn", planned_reqs=len(todo))
        dl_res = []
        if ok_img:
            with GuardedHttpSession(domain="image.tgb.cn", timeout=(6.0, 15.0), default_headers=HEADERS) as sess:
                for idx_i, it_i in enumerate(todo[:img_budget]):
                    r_i, blocked = _download_one(sess, it_i)
                    if blocked:
                        break
                    dl_res.append(r_i)
                    if idx_i + 1 < min(len(todo), img_budget):
                        time.sleep(random.uniform(0.7, 1.5))
        proc = subprocess.Popen([str(OCR_BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) if (dl_res and OCR_BIN.exists()) else None
        try:
            for it in dl_res:
                rec = {k: it.get(k) for k in ("pid", "src_type", "rid", "kol", "uid", "pub_dt", "img_idx", "url", "local_path")}
                if it.get("local_path") and proc is not None:
                    try:
                        mlx_txt, mlx_tag = try_mlx_ocr(it["local_path"])
                        if mlx_txt:
                            rec["ocr_chars"], rec["ocr_text"], rec["ocr_engine"], rec["status"] = len(mlx_txt), mlx_txt, mlx_tag, "OK"
                        else:
                            if proc.stdin is None or proc.stdout is None:
                                raise RuntimeError("ocr_vision stdio unavailable")
                            proc.stdin.write(it["local_path"] + "\n"); proc.stdin.flush()
                            out = proc.stdout.readline()
                            js = json.loads(out) if out else {}
                            rec["ocr_chars"], rec["ocr_text"], rec["status"] = int(js.get("chars") or 0), js.get("text") or "", "OK"
                            rec["ocr_engine"] = "apple_vision" if mlx_tag == "vision_default" else f"apple_vision_fallback:{mlx_tag}"
                    except Exception as exc:
                        rec["ocr_chars"], rec["ocr_text"], rec["ocr_engine"], rec["status"] = 0, "", "error", f"OCR_ERR:{exc}"
                else:
                    rec["ocr_chars"], rec["ocr_text"], rec["status"] = 0, "", f"DL_ERR:{it.get('dl_err') or 'NO_OCR_BIN'}"
                # Only persist OK or permanent TINY_FILE/HTTP_404 to avoid poisoning retryable transient errors
                if rec["status"] == "OK" or "TINY_FILE" in rec["status"] or "HTTP_404" in rec["status"]:
                    ym = str(rec.get("pub_dt") or "unknown")[:7]
                    with (OCR_ROOT / f"{ym}.jsonl").open("a", encoding="utf-8") as of:
                        of.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if rec.get("url"):
                        cache[str(rec["url"])] = rec
        finally:
            if proc is not None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
    return {u: str(v.get("ocr_text") or "") for u, v in cache.items()}

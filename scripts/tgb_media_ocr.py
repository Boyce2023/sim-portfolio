#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Taoguba media downloader + Apple Vision M5 OCR (aligned to ZSXQ media architecture)."""
from __future__ import annotations

import hashlib, json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = SIM_DIR / "data/cold_data/tgb_media"
MANIFEST = MEDIA_DIR / "image_manifest.jsonl"
IMG_ROOT = MEDIA_DIR / "images"
OCR_ROOT = MEDIA_DIR / "ocr_raw"
OCR_BIN = SIM_DIR / "backtests_astock/v3_long_term_strategy/zsxq_media_tools/ocr_vision"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36", "Referer": "https://www.tgb.cn/"}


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
                if o.get("url"):
                    cache[o["url"]] = o
            except Exception:
                pass
    return cache


def _download_one(it: dict[str, Any]) -> dict[str, Any]:
    ym = str(it.get("pub_dt") or "unknown")[:7]
    out_dir = IMG_ROOT / ym
    out_dir.mkdir(parents=True, exist_ok=True)
    url = it["url"]
    ext = ".png" if ".png" in url.lower() else (".webp" if ".webp" in url.lower() else ".jpg")
    tag = f"{it['pid']}_{it['src_type']}_{it.get('rid') or '0'}_{it['img_idx']}_{_url_hash(url)}{ext}"
    fpath = out_dir / tag
    if not (fpath.exists() and fpath.stat().st_size > 2048):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            if len(data) < 2500:
                return {**it, "local_path": None, "dl_err": "TINY_FILE"}
            fpath.write_bytes(data)
        except Exception as exc:
            return {**it, "local_path": None, "dl_err": str(exc)[:100]}
    return {**it, "local_path": str(fpath), "dl_err": None}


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
                pass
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
        with ThreadPoolExecutor(max_workers=8) as ex:
            dl_res = list(ex.map(_download_one, todo))
        proc = subprocess.Popen([str(OCR_BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) if OCR_BIN.exists() else None
        try:
            for it in dl_res:
                rec = {k: it.get(k) for k in ("pid", "src_type", "rid", "kol", "uid", "pub_dt", "img_idx", "url", "local_path")}
                if it.get("local_path") and proc is not None:
                    try:
                        proc.stdin.write(it["local_path"] + "\n"); proc.stdin.flush()
                        out = proc.stdout.readline()
                        js = json.loads(out) if out else {}
                        rec["ocr_chars"], rec["ocr_text"], rec["status"] = int(js.get("chars") or 0), js.get("text") or "", "OK"
                    except Exception as exc:
                        rec["ocr_chars"], rec["ocr_text"], rec["status"] = 0, "", f"OCR_ERR:{exc}"
                else:
                    rec["ocr_chars"], rec["ocr_text"], rec["status"] = 0, "", f"DL_ERR:{it.get('dl_err') or 'NO_OCR_BIN'}"
                ym = str(rec.get("pub_dt") or "unknown")[:7]
                with (OCR_ROOT / f"{ym}.jsonl").open("a", encoding="utf-8") as of:
                    of.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache[rec["url"]] = rec
        finally:
            if proc is not None:
                try:
                    proc.stdin.close(); proc.wait(timeout=5)
                except Exception:
                    proc.kill()
    return {u: str(v.get("ocr_text") or "") for u, v in cache.items()}

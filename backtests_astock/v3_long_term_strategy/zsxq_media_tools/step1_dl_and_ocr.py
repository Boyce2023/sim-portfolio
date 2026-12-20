#!/opt/homebrew/bin/python3.13
"""Polite guarded ZSXQ Qiniu CDN downloader (<=2 workers + jitter + circuit breaker) + Apple Vision M5 OCR."""
from __future__ import annotations

import json, os, queue, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))
from crawler_guard_lib import guard_check
from crawler_http_client import CrawlerBlockedError, GuardedHttpSession
from ocr_mlx_adapter import try_mlx_ocr

MEDIA_DIR = ROOT / "sim-portfolio/data/cold_data/zsxq_media"
MANIFEST = MEDIA_DIR / "image_manifest.jsonl"
IMG_ROOT = MEDIA_DIR / "images"
OCR_ROOT = MEDIA_DIR / "ocr_raw"
OCR_BIN = Path(__file__).resolve().parent / "ocr_vision"
DL_WORKERS = 2  # Capped per images.zsxq.com policy (was 12 zero-delay blast)
OCR_WORKERS = int(os.environ.get("OCR_WORKERS", "4"))


def load_done_keys() -> set[str]:
    done: set[str] = set()
    OCR_ROOT.mkdir(parents=True, exist_ok=True)
    for fp in OCR_ROOT.glob("*.jsonl"):
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
                st = str(o.get("status") or "")
                # Only treat OK or permanent TINY_FILE/HTTP_404 as done; transient errors stay retryable
                if st == "OK" or "TINY_FILE" in st or "HTTP_404" in st:
                    done.add(f"{o.get('topic_hash')}_{o.get('img_idx')}")
            except Exception:
                continue
    return done


def run_pass(limit_yms: set[str] | None = None) -> dict:
    done = load_done_keys()
    tasks: list[dict] = []
    if not MANIFEST.exists():
        return {"queued": 0, "ok": 0, "err": 0}
    for ln in MANIFEST.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        o = json.loads(ln)
        ym = str(o.get("date") or "")[:7]
        if limit_yms and ym not in limit_yms:
            continue
        for idx, im in enumerate(o.get("images") or []):
            key = f"{o.get('topic_hash')}_{idx}"
            if key in done:
                continue
            w, h = int(im.get("w") or 0), int(im.get("h") or 0)
            if w and h and w < 220 and h < 220:
                continue
            tasks.append({
                "topic_hash": o["topic_hash"], "topic_id": o.get("topic_id"),
                "date": o.get("date"), "parsed_time": o.get("parsed_time"),
                "author": o.get("author"), "text_head": o.get("text_head"),
                "img_idx": idx, "image_id": im.get("image_id"),
                "url": im.get("url") or "", "w": w, "h": h,
            })
    tasks.sort(key=lambda x: str(x.get("parsed_time") or ""), reverse=True)
    ok_g, g_reason, budget = guard_check("images.zsxq.com", planned_reqs=len(tasks))
    if not ok_g:
        print(f"[STEP1_GUARD_SKIP] {g_reason}", flush=True)
        return {"queued": len(tasks), "ok": 0, "err": 0, "guard_skip": g_reason}
    tasks = tasks[:budget]
    print(f"[STEP1] queued={len(tasks)} already_done={len(done)} budget={budget}", flush=True)
    if not tasks:
        return {"queued": 0, "ok": 0, "err": 0}

    q_ocr: queue.Queue = queue.Queue(maxsize=256)
    write_lock = threading.Lock()
    stop_evt = threading.Event()
    stats = {"ok": 0, "err": 0, "chars": 0, "t0": time.monotonic()}
    tls = threading.local()

    def _get_sess() -> GuardedHttpSession:
        s = getattr(tls, "sess", None)
        if s is None:
            s = GuardedHttpSession(domain="images.zsxq.com", timeout=(6.0, 15.0), default_headers={"Referer": "https://wx.zsxq.com/"})
            tls.sess = s
        return s

    def download_one(item: dict) -> dict | None:
        if stop_evt.is_set():
            return None
        ym = (item["date"] or "unknown")[:7]
        out_dir = IMG_ROOT / ym
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".png" if "png" in item["url"].lower() else ".jpg"
        fpath = out_dir / f"{item['topic_hash']}_{item['img_idx']}{ext}"
        if not (fpath.exists() and fpath.stat().st_size > 1024):
            try:
                resp = _get_sess().get(item["url"], timeout=(6.0, 15.0), min_delay=0.45)
                if resp.status_code == 404:
                    return {**item, "local_path": None, "dl_err": "HTTP_404", "perm": True}
                resp.raise_for_status()
                data = resp.content
                if len(data) < 2048:
                    return {**item, "local_path": None, "dl_err": "TINY_FILE", "perm": True}
                tmp = fpath.with_suffix(fpath.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(fpath)
                time.sleep(random.uniform(0.35, 0.75))
            except CrawlerBlockedError:
                stop_evt.set()
                return None
            except Exception as e:
                return {**item, "local_path": None, "dl_err": str(e)[:120], "perm": False}
        return {**item, "local_path": str(fpath), "dl_err": None, "perm": True}

    def ocr_worker():
        proc = subprocess.Popen([str(OCR_BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            while True:
                it = q_ocr.get()
                if it is None:
                    break
                rec = {k: it[k] for k in ("topic_hash", "topic_id", "date", "parsed_time", "author", "text_head", "img_idx", "image_id", "w", "h", "local_path")}
                if it.get("local_path"):
                    try:
                        mlx_txt, mlx_tag = try_mlx_ocr(it["local_path"])
                        if mlx_txt:
                            rec["ocr_chars"], rec["ocr_text"], rec["ocr_engine"], rec["status"] = len(mlx_txt), mlx_txt, mlx_tag, "OK"
                        else:
                            if proc.stdin is None or proc.stdout is None:
                                raise RuntimeError("ocr_vision stdio unavailable")
                            proc.stdin.write(it["local_path"] + "\n"); proc.stdin.flush()
                            out = proc.stdout.readline()
                            res = json.loads(out) if out else {}
                            rec["ocr_chars"], rec["ocr_text"], rec["status"] = int(res.get("chars") or 0), res.get("text") or "", "OK"
                            rec["ocr_engine"] = "apple_vision" if mlx_tag == "vision_default" else f"apple_vision_fallback:{mlx_tag}"
                    except Exception as e:
                        rec["status"], rec["ocr_chars"], rec["ocr_text"], rec["ocr_engine"] = f"OCR_ERR:{e}", 0, "", "error"
                else:
                    rec["status"], rec["ocr_chars"], rec["ocr_text"] = f"DL_ERR:{it.get('dl_err')}", 0, ""
                if rec["status"] == "OK" or it.get("perm"):
                    ym = (rec["date"] or "unknown")[:7]
                    with write_lock:
                        with (OCR_ROOT / f"{ym}.jsonl").open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                with write_lock:
                    stats["ok" if rec["status"] == "OK" else "err"] += 1
                    stats["chars"] += rec["ocr_chars"]
        finally:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    threads = [threading.Thread(target=ocr_worker, daemon=True) for _ in range(OCR_WORKERS)]
    for t in threads:
        t.start()
    with ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        for res in ex.map(download_one, tasks):
            if res is not None:
                q_ocr.put(res)
    for _ in threads:
        q_ocr.put(None)
    for t in threads:
        t.join()
    print(f"[STEP1_DONE] ok={stats['ok']} err={stats['err']} total_chars={stats['chars']} stopped={stop_evt.is_set()}", flush=True)
    return stats


if __name__ == "__main__":
    yms = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    run_pass(yms)

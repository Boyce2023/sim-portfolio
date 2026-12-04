#!/usr/bin/env python3
"""Concurrent ZSXQ Qiniu CDN downloader + Apple Vision M5 multi-process OCR (resumable)."""
import json, os, queue, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MEDIA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cold_data/zsxq_media")
MANIFEST = MEDIA_DIR / "image_manifest.jsonl"
IMG_ROOT = MEDIA_DIR / "images"
OCR_ROOT = MEDIA_DIR / "ocr_raw"
OCR_BIN = Path(__file__).resolve().parent / "ocr_vision"
DL_WORKERS, OCR_WORKERS = 12, int(os.environ.get("OCR_WORKERS", "4"))


def load_done_keys() -> set[str]:
    done: set[str] = set()
    OCR_ROOT.mkdir(parents=True, exist_ok=True)
    for fp in OCR_ROOT.glob("*.jsonl"):
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
                done.add(f"{o.get('topic_hash')}_{o.get('img_idx')}")
            except Exception:
                pass
    return done


def download_one(item: dict) -> dict:
    ym = (item["date"] or "unknown")[:7]
    out_dir = IMG_ROOT / ym
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".png" if "png" in item["url"].lower() else ".jpg"
    fpath = out_dir / f"{item['topic_hash']}_{item['img_idx']}{ext}"
    if not (fpath.exists() and fpath.stat().st_size > 1024):
        try:
            req = urllib.request.Request(item["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = r.read()
            if len(data) < 2048:
                return {**item, "local_path": None, "dl_err": "TINY_FILE"}
            fpath.write_bytes(data)
        except Exception as e:
            return {**item, "local_path": None, "dl_err": str(e)[:120]}
    return {**item, "local_path": str(fpath), "dl_err": None}


def run_pass(limit_yms: set[str] | None = None) -> dict:
    done = load_done_keys()
    tasks: list[dict] = []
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
    print(f"[STEP1] queued={len(tasks)} already_done={len(done)}", flush=True)
    if not tasks:
        return {"queued": 0, "ok": 0, "err": 0}

    q_ocr: queue.Queue = queue.Queue(maxsize=256)
    write_lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "chars": 0, "t0": time.monotonic()}

    def ocr_worker():
        proc = subprocess.Popen(
            [str(OCR_BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        while True:
            it = q_ocr.get()
            if it is None:
                break
            rec = {k: it[k] for k in ("topic_hash", "topic_id", "date", "parsed_time", "author", "text_head", "img_idx", "image_id", "w", "h", "local_path")}
            if it.get("local_path"):
                try:
                    proc.stdin.write(it["local_path"] + "\n")
                    proc.stdin.flush()
                    out = proc.stdout.readline()
                    res = json.loads(out) if out else {}
                    rec["ocr_chars"] = int(res.get("chars") or 0)
                    rec["ocr_text"] = res.get("text") or ""
                    rec["status"] = "OK"
                except Exception as e:
                    rec["status"] = f"OCR_ERR:{e}"
                    rec["ocr_chars"], rec["ocr_text"] = 0, ""
            else:
                rec["status"] = f"DL_ERR:{it.get('dl_err')}"
                rec["ocr_chars"], rec["ocr_text"] = 0, ""
            ym = (rec["date"] or "unknown")[:7]
            with write_lock:
                with (OCR_ROOT / f"{ym}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["status"] == "OK":
                    stats["ok"] += 1
                    stats["chars"] += rec["ocr_chars"]
                else:
                    stats["err"] += 1
                tot = stats["ok"] + stats["err"]
                if tot % 200 == 0:
                    el = max(1.0, time.monotonic() - stats["t0"])
                    print(f"[STEP1] done={tot}/{len(tasks)} ok={stats['ok']} err={stats['err']} rate={tot/el:.1f}img/s cur={rec['date']}", flush=True)
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    threads = [threading.Thread(target=ocr_worker, daemon=True) for _ in range(OCR_WORKERS)]
    for t in threads:
        t.start()
    with ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        for res in ex.map(download_one, tasks):
            q_ocr.put(res)
    for _ in threads:
        q_ocr.put(None)
    for t in threads:
        t.join()
    print(f"[STEP1_DONE] ok={stats['ok']} err={stats['err']} total_chars={stats['chars']}", flush=True)
    return stats


if __name__ == "__main__":
    yms = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    run_pass(yms)

#!/usr/bin/env python3
"""Concurrent AI OCR cleanup + original-post merge -> clean Markdown & standalone reports (Hydrogen Medium)."""
import json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MEDIA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cold_data/zsxq_media")
OCR_ROOT = MEDIA_DIR / "ocr_raw"
CLEAN_DIR = MEDIA_DIR / "cleaned_md"
REPORTS_DIR = MEDIA_DIR / "reports_md"
STATE_DONE = MEDIA_DIR / "cleaned_done_hashes.txt"
DAILY_MD = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache/zsxq_daily_md")
HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
AI_WORKERS, MIN_OCR_CHARS, BATCH_POSTS = 3, 45, 5

PROMPT_TMPL = """你是A股买方研究资料整理助手。下面给出若干条知识星球帖子的【原帖文字】与【图片原始OCR】（可能断行凌乱、表格错位或有错别字）。
硬要求：
1. 严禁编造任何原文或OCR里没有的数字、公司名、观点或结论；模糊字保留原样或标[模糊]。
2. 修复断行、恢复表格为标准Markdown表格、按逻辑分段，让后续检索与投研一眼可读。
3. 每条严格按下面格式输出（不要加任何寒暄或总结）：
===ITEM {topic_hash}===
- 类型：（从 研报纪要 / 行业产业链 / 个股调研 / 政策宏观 / 盘面复盘 / 图表数据 选1个）
- 标题：（12至28字精准中文标题）
- 标签：（逗号分隔的关键板块或个股，无则写无）
- 整理正文：
（清晰整理后的完整要点、数据或Markdown表格）
===END {topic_hash}===

待整理素材：
"""


def load_daily_posts(date_str: str, cache: dict) -> dict[str, str]:
    if date_str in cache:
        return cache[date_str]
    p = DAILY_MD / f"{date_str}.md"
    mp: dict[str, str] = {}
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for blk in re.split(r"\n(?=### )", txt):
            m = re.search(r"`([0-9a-f]{12,20})`", blk)
            if m:
                mp[m.group(1)] = blk.strip()[:2000]
    cache[date_str] = mp
    return mp


def clean_batch(batch: list[dict], lock: threading.Lock) -> int:
    chunks = []
    for it in batch:
        chunks.append(
            f"[topic_hash={it['topic_hash']} | 时间={it['parsed_time']} | 作者={it['author']}]\n"
            f"【原帖】\n{it['orig_text'][:900]}\n"
            f"【图片OCR】\n{it['ocr_text'][:3200]}\n"
        )
    prompt = PROMPT_TMPL + "\n---\n".join(chunks)
    try:
        res = subprocess.run(
            [HEADLESS, "--effort", "medium", prompt],
            capture_output=True, text=True, timeout=180, cwd="/tmp",
        )
        out = res.stdout or ""
    except Exception as e:
        print(f"[STEP2_ERR] batch={batch[0]['topic_hash']} err={e}", flush=True)
        return 0
    saved = 0
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    by_hash = {x["topic_hash"]: x for x in batch}
    for m in re.finditer(r"===ITEM\s+([0-9a-f]+)===\s*(.*?)\s*===END\s+\1===", out, re.S):
        th, body = m.group(1), m.group(2).strip()
        meta = by_hash.get(th)
        if not meta or not body:
            continue
        ym = (meta["date"] or "unknown")[:7]
        entry = f"\n## {meta['parsed_time']} | {meta['author']} | `{th}`\n\n{body}\n"
        with lock:
            with (CLEAN_DIR / f"{ym}.md").open("a", encoding="utf-8") as f:
                f.write(entry)
            if len(body) >= 380 or ("研报纪要" in body[:80] or "个股调研" in body[:80] or "行业产业链" in body[:80]):
                rdir = REPORTS_DIR / ym
                rdir.mkdir(parents=True, exist_ok=True)
                tm = re.search(r"标题[：:]\s*(.+)", body)
                slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", (tm.group(1) if tm else "report").strip())[:24]
                (rdir / f"{meta['date']}_{slug}_{th[:8]}.md").write_text(f"# {meta['date']} {slug}\n{entry}", encoding="utf-8")
            with STATE_DONE.open("a", encoding="utf-8") as df:
                df.write(th + "\n")
        saved += 1
    return saved


def main() -> None:
    done = set(STATE_DONE.read_text().splitlines()) if STATE_DONE.exists() else set()
    post_cache: dict = {}
    grouped: dict[str, dict] = {}
    target_yms = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    for fp in sorted(OCR_ROOT.glob("*.jsonl"), reverse=True):
        if target_yms and fp.stem not in target_yms:
            continue
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            o = json.loads(ln)
            th = str(o.get("topic_hash") or "")
            if not th or th in done or o.get("status") != "OK":
                continue
            g = grouped.setdefault(th, {
                "topic_hash": th, "date": o.get("date") or "", "parsed_time": o.get("parsed_time") or "",
                "author": o.get("author") or "", "text_head": o.get("text_head") or "", "ocr_parts": [],
            })
            if o.get("ocr_text"):
                g["ocr_parts"].append(o["ocr_text"])

    ready = []
    for th, g in grouped.items():
        ocr_all = "\n\n".join(g["ocr_parts"]).strip()
        if len(ocr_all) < MIN_OCR_CHARS:
            continue
        orig = load_daily_posts(g["date"], post_cache).get(th) or g["text_head"]
        ready.append({**g, "ocr_text": ocr_all, "orig_text": orig})
    ready.sort(key=lambda x: x["parsed_time"], reverse=True)
    batches = [ready[i:i + BATCH_POSTS] for i in range(0, len(ready), BATCH_POSTS)]
    print(f"[STEP2] ready_posts={len(ready)} batches={len(batches)} already_done={len(done)}", flush=True)
    lock = threading.Lock()
    total_saved = 0
    with ThreadPoolExecutor(max_workers=AI_WORKERS) as ex:
        for i, n in enumerate(ex.map(lambda b: clean_batch(b, lock), batches), 1):
            total_saved += n
            if i % 10 == 0 or i == len(batches):
                print(f"[STEP2] batch={i}/{len(batches)} saved_posts={total_saved}", flush=True)


if __name__ == "__main__":
    main()

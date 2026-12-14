#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deduplicated daily Markdown exporter for ZSXQ plain-text posts (zero network, zero attachment download)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

THIS_DIR = Path(__file__).resolve().parent
CACHE_DIR = THIS_DIR / "_live_cache"
DAILY_POSTS_DIR = CACHE_DIR / "zsxq_daily_posts"
DAILY_MD_DIR = CACHE_DIR / "zsxq_daily_md"
ARCHIVE_POSTS_PATH = CACHE_DIR / "zsxq_posts_archive.jsonl"

_RE_DAY = re.compile(r"(20\d{2}-\d{2}-\d{2})")


def _norm_rec(raw: dict) -> dict | None:
    text = str(raw.get("text") or "").strip()
    t_stamp = str(raw.get("parsed_time") or raw.get("create_time") or raw.get("date_str") or "").strip()
    m = _RE_DAY.search(t_stamp)
    if not m:
        return None
    day = m.group(1)
    # Normalize HH:MM if ISO string
    t_clean = t_stamp.replace("T", " ")[:16]
    author = str(raw.get("author") or "").strip() or "未知"
    file_names = raw.get("file_names") or []
    if isinstance(file_names, str):
        file_names = [file_names] if file_names else []
    th = str(raw.get("topic_hash") or "").strip()
    if not th:
        th = hashlib.sha256(f"{t_clean}|{text[:160]}".encode("utf-8")).hexdigest()[:16]
    return {
        "topic_hash": th,
        "day": day,
        "parsed_time": t_clean,
        "author": author,
        "text": text,
        "file_names": [str(x) for x in file_names if x],
    }


def _load_existing_day_jsonl(day: str) -> dict[str, dict]:
    by_hash: dict[str, dict] = {}
    p = DAILY_POSTS_DIR / f"{day}.jsonl"
    if not p.exists():
        return by_hash
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            rec = _norm_rec(json.loads(ln))
            if rec and rec["day"] == day:
                by_hash[rec["topic_hash"]] = rec
        except Exception:
            continue
    return by_hash


def _render_day_md(day: str, records: list[dict]) -> str:
    # Sort newest first inside the day
    ordered = sorted(records, key=lambda r: (r["parsed_time"], r["topic_hash"]), reverse=True)
    lines = [
        f"# 知识星球每日纯文本归档（{day}）",
        "",
        f"> 去重帖子总数：{len(ordered)} 条（仅纯文字与附件文件名元数据，零附件下载）",
        "",
    ]
    for idx, rec in enumerate(ordered, 1):
        lines.append(f"## {idx}. {rec['parsed_time']} | {rec['author']}")
        lines.append("")
        if rec["text"]:
            lines.append(rec["text"])
        else:
            lines.append("（无文字正文）")
        if rec["file_names"]:
            lines.append("")
            lines.append(f"附件名称元数据：{', '.join(rec['file_names'])}")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def upsert_posts_to_daily_md(raw_posts: list[dict], run_ts: str = "") -> dict[str, int]:
    """Merge posts into per-day JSONL and regenerated deduplicated YYYY-MM-DD.md files."""
    DAILY_POSTS_DIR.mkdir(parents=True, exist_ok=True)
    DAILY_MD_DIR.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = {}
    for raw in raw_posts:
        rec = _norm_rec(raw)
        if not rec:
            continue
        grouped.setdefault(rec["day"], []).append(rec)

    summary: dict[str, int] = {}
    for day, incoming in sorted(grouped.items()):
        merged = _load_existing_day_jsonl(day)
        added = 0
        for rec in incoming:
            if rec["topic_hash"] not in merged:
                merged[rec["topic_hash"]] = rec
                added += 1
            else:
                # Keep longer text or richer file_names if updated
                old = merged[rec["topic_hash"]]
                if len(rec["text"]) > len(old["text"]):
                    old["text"] = rec["text"]
                if rec["file_names"] and not old["file_names"]:
                    old["file_names"] = rec["file_names"]

        # Rewrite per-day clean JSONL for that exact day (sorted newest first)
        ordered = sorted(merged.values(), key=lambda r: (r["parsed_time"], r["topic_hash"]), reverse=True)
        day_jsonl = DAILY_POSTS_DIR / f"{day}.jsonl"
        with day_jsonl.open("w", encoding="utf-8") as fj:
            for r in ordered:
                out_r = dict(r)
                if run_ts:
                    out_r["saved_at"] = run_ts
                fj.write(json.dumps(out_r, ensure_ascii=False) + "\n")

        day_md = DAILY_MD_DIR / f"{day}.md"
        day_md.write_text(_render_day_md(day, ordered), encoding="utf-8")
        summary[day] = len(ordered)
    return summary


def rebuild_all_local_md() -> dict[str, int]:
    """Zero-network conversion of all existing local JSONL archives into per-day Markdown files."""
    raws: list[dict] = []
    if DAILY_POSTS_DIR.exists():
        for fp in sorted(DAILY_POSTS_DIR.glob("*.jsonl")):
            for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    raws.append(json.loads(ln))
                except Exception:
                    continue
    if ARCHIVE_POSTS_PATH.exists():
        for ln in ARCHIVE_POSTS_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                raws.append(json.loads(ln))
            except Exception:
                continue
    return upsert_posts_to_daily_md(raws)


if __name__ == "__main__":
    res = rebuild_all_local_md()
    print(json.dumps(res, ensure_ascii=False, indent=2))

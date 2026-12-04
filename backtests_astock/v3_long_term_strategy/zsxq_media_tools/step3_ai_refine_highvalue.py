#!/usr/bin/env python3
"""Targeted 3-worker Hydrogen-Medium AI refinement ONLY for high-value messy-OCR tables & long charts."""
import json, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq

MEDIA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cold_data/zsxq_media")
IN_PQ = MEDIA_DIR / "zsxq_pit_backtest.parquet"
AI_DIR = MEDIA_DIR / "ai_refined"
REP_DIR = MEDIA_DIR / "reports_md"
HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
AI_WORKERS, BATCH_SIZE = 16, 10

PROMPT = """你是A股量化回测数据清洗专家。下面给出若干条知识星球高价值带图帖子的【原帖标题】与【原始OCR】（常有表格错行、多列打散或断句乱码）。
硬要求：
1. 严格忠于原始OCR和原帖文字，严禁编造任何数字、公司或结论；辨认不清的字标[模糊]。
2. 把错位表格恢复为干净Markdown表格或条目，提炼准确板块/股票与多空方向，便于后续量化回测与检索。
3. 仅输出一个合法 JSON 数组，不要加任何 markdown 围栏或解释文字。每个元素包含：
   {"topic_hash":"原hash","category":"研报纪要|避雷风险|涨价缺货|订单催化|政策宏观|盘面复盘|个股调研","sentiment":"bullish|bearish|risk_alert|neutral","title":"10至24字标题","themes":["标签1"],"clean_text":"整理后的清晰正文或Markdown表格"}

素材如下：
"""


def load_done() -> set[str]:
    done: set[str] = set()
    AI_DIR.mkdir(parents=True, exist_ok=True)
    for fp in AI_DIR.glob("*.jsonl"):
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip(): continue
            try:
                done.add(str(json.loads(ln)["topic_hash"]))
            except Exception:
                pass
    return done


def run_batch(batch: list[dict], lock: threading.Lock) -> int:
    blocks = []
    for r in batch:
        blocks.append(
            f"[topic_hash={r['topic_hash']} | time={r['parsed_time']} | tickers={r['tickers']}]\n"
            f"原帖: {r['orig_text'][:400]}\nOCR:\n{r['ocr_text'][:2600]}"
        )
    try:
        p = subprocess.run([HEADLESS, "--effort", "medium", PROMPT + "\n---\n".join(blocks)],
                           capture_output=True, text=True, timeout=180, cwd="/tmp")
        out = (p.stdout or "").strip()
        m = re.search(r"\[.*\]", out, re.S)
        raw_j = re.sub(r"\\(?![\"\\/bfnrtu])", r"\\\\", m.group(0)) if m else ""
        items = json.loads(raw_j, strict=False) if raw_j else []
    except Exception as e:
        print(f"[AI_ERR] first={batch[0]['topic_hash']} err={str(e)[:120]}", flush=True)
        return 0
    by_h = {r["topic_hash"]: r for r in batch}
    saved = 0
    for it in items:
        if not isinstance(it, dict): continue
        th = str(it.get("topic_hash") or "")
        meta = by_h.get(th)
        if not meta or not it.get("clean_text"): continue
        ym = meta["date"][:7]
        rec = {
            "topic_hash": th, "date": meta["date"], "parsed_time": meta["parsed_time"],
            "next_open_trade_date": meta["next_open_trade_date"], "tickers": meta["tickers"],
            "category": it.get("category") or meta["category"], "sentiment": it.get("sentiment") or meta["sentiment"],
            "title": it.get("title") or "", "themes": it.get("themes") or [], "clean_text": it["clean_text"],
        }
        with lock:
            with (AI_DIR / f"{ym}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(rec["clean_text"]) >= 350 or rec["category"] in ("研报纪要", "避雷风险", "涨价缺货"):
                rdir = REP_DIR / ym
                rdir.mkdir(parents=True, exist_ok=True)
                slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", rec["title"] or "img_report")[:24]
                (rdir / f"{meta['date']}_IMG_{slug}_{th[:8]}.md").write_text(
                    f"# {rec['title']}\n\n> 时间: {meta['parsed_time']} | PIT交易日: {meta['next_open_trade_date']} | 类型: {rec['category']} | 方向: {rec['sentiment']} | 标的: {meta['tickers'] or '无'}\n\n{rec['clean_text']}\n",
                    encoding="utf-8",
                )
        saved += 1
    return saved


def is_messy_ocr(txt: str) -> bool:
    if len(txt) < 60: return False
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    n = len(lines)
    if n < 8: return False
    avg_len = sum(len(l) for l in lines) / n
    short6 = sum(1 for l in lines if len(l) <= 6) / n
    one_ch = sum(1 for l in lines if len(l) <= 2) / n
    num_only = sum(1 for l in lines if re.fullmatch(r"[\d\.\-\+%亿万元倍,，/]+", l)) / n
    return (num_only >= 0.20 and n >= 12) or (short6 >= 0.60 and avg_len <= 8.5 and n >= 15) or (one_ch >= 0.30 and n >= 12)


def main() -> None:
    done = load_done()
    ocr_dir = MEDIA_DIR / "ocr_raw"
    grouped: dict[str, dict] = {}
    for fp in sorted(ocr_dir.glob("*.jsonl"), reverse=True):
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip(): continue
            o = json.loads(ln)
            th = str(o.get("topic_hash") or "")
            if not th or th in done or o.get("status") != "OK": continue
            g = grouped.setdefault(th, {
                "topic_hash": th, "date": str(o.get("date") or ""),
                "parsed_time": str(o.get("parsed_time") or ""),
                "next_open_trade_date": str(o.get("date") or ""),
                "tickers": "", "category": "一般快讯", "sentiment": "neutral",
                "orig_text": str(o.get("text_head") or ""), "parts": [],
            })
            if o.get("ocr_text"): g["parts"].append(o["ocr_text"])
    rows = []
    for g in grouped.values():
        txt = "\n\n".join(g.pop("parts")).strip()
        if is_messy_ocr(txt):
            g["ocr_text"] = txt
            rows.append(g)
    rows.sort(key=lambda x: x["parsed_time"], reverse=True)
    max_n = int(sys.argv[1]) if len(sys.argv) > 1 else len(rows)
    rows = rows[:max_n]
    batches = [rows[i:i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]
    print(f"[STEP3_AI] target={len(rows)} batches={len(batches)} already_done={len(done)}", flush=True)
    lock, tot, t0 = threading.Lock(), 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=AI_WORKERS) as ex:
        for i, n in enumerate(ex.map(lambda b: run_batch(b, lock), batches), 1):
            tot += n
            if i % 5 == 0 or i == len(batches):
                print(f"[STEP3_AI] batch={i}/{len(batches)} saved={tot} elapsed={(time.monotonic()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_rd076_full_2y.py — Full 2Y daily AI track analyst backtest (all 472 trading days)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import concurrent.futures
import gc
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
RD074_DIR = THIS_DIR.parent / "rd074_dual_table_allnews_20261215"
RD075_DIR = THIS_DIR.parent / "rd075_consecutive_top2_2y_20261215"
for _p in (THIS_DIR, RD074_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_rd074_packet import RD074DataStore, get_rss_mb, load_l3_pools  # noqa: E402
from run_rd074_validation import (  # noqa: E402
    FORBIDDEN_PACKET_TOKENS, RE_CODE6, RE_DATE_LEAK, RE_WEEKDAY_LEAK, call_ai_l3,
)
from rd076_report import evaluate_and_save  # noqa: E402

PKT_JSON = THIS_DIR / "_cache_rd076_packets.json"
CACHE_JSONL = THIS_DIR / "rd076_validation_cache.jsonl"
_LOCK = threading.Lock()


def _scrub_leaks(txt: str) -> str:
    txt = re.sub(r"_?2[456](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d*", "近期", txt)
    txt = RE_DATE_LEAK.sub("近期", txt)
    txt = RE_WEEKDAY_LEAK.sub("近日", txt)
    txt = RE_CODE6.sub("某代码", txt)
    return txt


def build_or_load_packets(dates: list[str]) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    for src in (RD074_DIR / "_cache_rd074_packets.json", RD075_DIR / "_cache_rd075_packets.json", PKT_JSON):
        if src.exists():
            try:
                raw = json.loads(src.read_text(encoding="utf-8"))
                for dt in dates:
                    if dt in raw:
                        cached[dt] = raw[dt]
            except Exception:
                pass
    need = [dt for dt in dates if dt not in cached]
    if need:
        print(f"[RD076 Packets] Building {len(need)} new PIT packets (RSS={get_rss_mb():.1f}MB)...", flush=True)
        store = RD074DataStore(target_dates=need, load_text_sources=True)
        for i, dt in enumerate(need, 1):
            pkt = store.build_packet(dt, section_id=f"#F{i:03d}", anonymize=True)
            txt = _scrub_leaks(pkt["packet_text"])
            pkt["packet_text"] = txt
            pkt["byte_len"] = len(txt.encode("utf-8"))
            cached[dt] = pkt
            if i % 60 == 0 or i == len(need):
                print(f"[RD076 Packets] {i}/{len(need)} built (RSS={get_rss_mb():.1f}MB)", flush=True)
        del store
        gc.collect()
    for dt in dates:
        txt = cached[dt]["packet_text"]
        for tok in FORBIDDEN_PACKET_TOKENS:
            assert tok not in txt, f"Forbidden token {tok} on {dt}"
        assert not RE_DATE_LEAK.findall(txt), f"Date leak on {dt}"
        assert not RE_WEEKDAY_LEAK.findall(txt), f"Weekday leak on {dt}"
        assert not RE_CODE6.findall(txt), f"Code6 leak on {dt}"
    if need or not PKT_JSON.exists():
        tmp = PKT_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({dt: cached[dt] for dt in dates}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, PKT_JSON)
    print(f"[RD076 Packets] Ready & audited: {len(dates)} packets (RSS={get_rss_mb():.1f}MB)", flush=True)
    return {dt: cached[dt] for dt in dates}


def load_all_ai_cache(dates: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    dset = set(dates)
    for src in (RD074_DIR / "rd074_validation_cache.jsonl", RD075_DIR / "rd075_validation_cache.jsonl", CACHE_JSONL):
        if not src.exists():
            continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("trade_date") in dset and rec.get("parsed"):
                    out[rec["trade_date"]] = rec
            except Exception:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    _, l3_map, _ = load_l3_pools()
    valid_ids = set(l3_map.keys())
    name_to_id = {v: k for k, p in l3_map.items() for v in (p["l3"], p["label"])}

    store0 = RD074DataStore(target_dates=[], load_text_sources=False)
    dates = [d for d in store0.cal if "2025-01-01" <= d <= "2026-12-14"]
    del store0
    gc.collect()

    cache = load_all_ai_cache(dates)
    if not args.eval_only:
        packets = build_or_load_packets(dates)
        pending = [dt for dt in dates if dt not in cache]
        print(f"[RD076 AI] Target={len(dates)}, Cached={len(cache)}, Pending={len(pending)}, Workers={min(args.workers, 3)}", flush=True)

        def _work(dt: str) -> dict[str, Any] | None:
            pkt = packets[dt]
            parsed, raw, el = call_ai_l3(pkt["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
            if parsed is None or len(parsed.get("bullish_tracks", [])) < 2:
                print(f"[FAIL] {dt} {el}s err={str(raw)[:100]}", flush=True)
                return None
            rec = {
                "trade_date": dt, "section_id": pkt["section_id"], "byte_len": pkt["byte_len"],
                "elapsed_sec": el, "parsed": parsed, "raw_output": raw,
            }
            with _LOCK:
                with open(CACHE_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
            return rec

        for p_idx in range(3):
            todo = [dt for dt in dates if dt not in cache]
            if not todo:
                break
            if p_idx > 0:
                print(f"[RD076 Retry {p_idx}] Retrying {len(todo)} dates...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, 3)) as ex:
                futs = {ex.submit(_work, dt): dt for dt in todo}
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    if res is not None:
                        cache[res["trade_date"]] = res
                        if len(cache) % 10 == 0 or len(cache) == len(dates):
                            el_m = (time.time() - t0) / 60.0
                            print(f"[PROGRESS] {len(cache)}/{len(dates)} done ({el_m:.1f}m elapsed)", flush=True)

    store = RD074DataStore(target_dates=[], load_text_sources=False)
    summary = evaluate_and_save(store, dates, cache, THIS_DIR)
    print(f"[RD076 DONE] {summary['completed_dates']}/{len(dates)} dates, full15={summary['full_15d_dates']} in {(time.time()-t0)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD088 Part 2B: Full 452-Day Strictly-PIT 12-Worker Replay of Packet V3 + De-Climax Prompt V3."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse, concurrent.futures, json, subprocess, sys, threading, time
from pathlib import Path
from typing import Any
import pandas as pd

assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD074 = ROOT / "sim-portfolio/backtests_astock2/rd074_dual_table_allnews_20261215"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"
THIS = Path(__file__).resolve().parent
for _p in (THIS, RD086, RD074, PROD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd088_p2_packet_v3 import PROMPT_V3, build_v3_packets
from run_rd074_validation import CLAUDE_HEADLESS, parse_l3_response
from rd086_p1_loader import POOLS_LIVE, SSOT_PQ
from rd086_p3_final_e2e_eval import load_id_map

PKT_V3_JSON = THIS / "_cache_rd088_packets_v3.json"
CACHE_V3_JSONL = THIS / "rd088_v3_ai_cache.jsonl"
_LOCK = threading.Lock()


def call_ai_v3(packet_text: str, valid_ids: set[str], name_to_id: dict[str, str], timeout_sec: int = 180):
    full_prompt = f"{PROMPT_V3}\n\n以下是今日客观市场事实数据包：\n\n{packet_text}"
    t0 = time.time()
    last_err = ""
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [CLAUDE_HEADLESS, "--effort", "high", "--timeout", str(timeout_sec), "-p", full_prompt],
                capture_output=True, text=True, timeout=timeout_sec + 25,
            )
            el = round(time.time() - t0, 2)
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = parse_l3_response(proc.stdout, valid_ids=valid_ids, name_to_id=name_to_id)
                if parsed is not None:
                    return parsed, proc.stdout.strip(), el
                last_err = f"parse_err: {proc.stdout.strip()[:180]}"
            else:
                last_err = f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[:180]}"
        except Exception as e:
            last_err = f"exc: {e}"
        time.sleep(2.5 * (attempt + 1))
    return None, last_err, round(time.time() - t0, 2)


def load_cache(dates: list[str]) -> dict[str, dict[str, Any]]:
    out, dset = {}, set(dates)
    if CACHE_V3_JSONL.exists():
        for ln in CACHE_V3_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                r = json.loads(ln)
                if r.get("trade_date") in dset and r.get("parsed"): out[r["trade_date"]] = r
            except Exception: pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    pkts = json.loads(PKT_V3_JSON.read_text(encoding="utf-8")) if PKT_V3_JSON.exists() else build_v3_packets()
    dates = sorted(pkts.keys())
    l3_map = load_id_map(POOLS_LIVE)
    valid_ids = set(l3_map.keys())
    name_to_id = {v["l3"]: k for k, v in l3_map.items()}

    cache = load_cache(dates)
    todo = [d for d in dates if d not in cache]
    w_n = min(args.workers, 12)  # exact claude-headless semaphore cap (zero rc=75 timeouts)
    print(f"[RD088-V3 AI] Target={len(dates)}, Cached={len(cache)}, Pending={len(todo)}, Workers={w_n}", flush=True)

    def _work(dt: str):
        parsed, raw, el = call_ai_v3(pkts[dt]["packet_text"], valid_ids=valid_ids, name_to_id=name_to_id)
        if parsed is None:
            print(f"[FAIL] {dt} {el}s {str(raw)[:120]}", flush=True)
            return None
        rec = {"trade_date": dt, "buy_date": pkts[dt].get("buy_date", ""), "elapsed_sec": el, "parsed": parsed, "raw_output": raw}
        with _LOCK:
            with open(CACHE_V3_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
        return rec

    for _pass in range(2):
        todo = [d for d in dates if d not in cache]
        if not todo: break
        with concurrent.futures.ThreadPoolExecutor(max_workers=w_n) as ex:
            futs = {ex.submit(_work, d): d for d in todo}
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                if r is not None:
                    cache[r["trade_date"]] = r
                    if len(cache) % 20 == 0 or len(cache) == len(dates):
                        el_m = (time.time() - t0) / 60.0
                        print(f"[RD088-V3 PROGRESS] {len(cache)}/{len(dates)} ({el_m:.1f}m)", flush=True)
    print(f"[RD088-V3 COMPLETE] {len(cache)}/{len(dates)} in {(time.time()-t0)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()

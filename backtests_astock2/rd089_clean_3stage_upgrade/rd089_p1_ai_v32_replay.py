#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 2A: Full 452-Day 12-Worker Replay of Clean V3.2 (Full Objective Facts + ZERO Hardcoded Prompt Limits)."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures, json, subprocess, sys, threading, time
from pathlib import Path

assert "yfinance" not in sys.modules
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD074 = ROOT / "sim-portfolio/backtests_astock2/rd074_dual_table_allnews_20261215"
OUT = Path(__file__).resolve().parent
for _p in (OUT, RD086, RD074):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd089_p1_packet_v32 import PROMPT_V32, build_v32_packets
from run_rd074_validation import CLAUDE_HEADLESS, parse_l3_response
from rd086_p1_loader import POOLS_LIVE
from rd086_p3_final_e2e_eval import load_id_map

CACHE_PKT = OUT / "_cache_rd089_packets_v32.json"
OUT_JSONL = OUT / "rd089_v32_ai_cache.jsonl"
LOCK = threading.Lock()


def call_one(dt: str, pkt_txt: str, valid_ids: set[str], name_to_id: dict[str, str]) -> dict | None:
    full_prompt = f"{PROMPT_V32}\n\n以下是今日客观市场事实数据包：\n\n{pkt_txt}"
    t0 = time.time()
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [CLAUDE_HEADLESS, "--effort", "high", "--timeout", "180", "-p", full_prompt],
                capture_output=True, text=True, timeout=205,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = parse_l3_response(proc.stdout, valid_ids=valid_ids, name_to_id=name_to_id)
                if parsed is not None:
                    return {"trade_date": dt, "parsed": parsed, "elapsed_sec": round(time.time() - t0, 2)}
        except Exception:
            pass
        time.sleep(2.5 * (attempt + 1))
    return None


def main() -> None:
    workers = int(os.environ.get("RD089_WORKERS", "12"))
    l3_map = load_id_map(POOLS_LIVE)
    valid_ids = set(l3_map.keys())
    name_to_id = {v["l3"]: k for k, v in l3_map.items()}
    pkts = json.loads(CACHE_PKT.read_text(encoding="utf-8")) if CACHE_PKT.exists() else build_v32_packets()
    done = set()
    if OUT_JSONL.exists():
        for ln in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    r = json.loads(ln)
                    if r.get("trade_date") and r.get("parsed"):
                        done.add(r["trade_date"])
                except Exception:
                    pass
    todo = sorted(d for d in pkts if d not in done)
    print(f"[RD089 V3.2] total={len(pkts)} done={len(done)} todo={len(todo)} workers={workers}", flush=True)
    if not todo:
        return
    t0, ok, fail = time.time(), 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(call_one, dt, pkts[dt]["packet_text"], valid_ids, name_to_id): dt for dt in todo}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            if rec:
                with LOCK:
                    with OUT_JSONL.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ok += 1
            else:
                fail += 1
            n_fin = ok + fail
            if n_fin % 20 == 0 or n_fin == len(todo):
                el = (time.time() - t0) / 60.0
                print(f"[RD089 V3.2] {len(done)+ok}/{len(pkts)} ok={ok} fail={fail} elapsed={el:.1f}m rate={n_fin/max(el,1e-6):.1f}/min", flush=True)


if __name__ == "__main__":
    main()

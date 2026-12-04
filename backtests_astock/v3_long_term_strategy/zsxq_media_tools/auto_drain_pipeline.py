#!/usr/bin/env python3
"""Full-speed continuous drain: 5-worker OCR + 16-worker AI messy-image cleaner + final PIT Parquet."""
import os, subprocess, threading, time
from pathlib import Path

PY = "/opt/homebrew/bin/python3.13"
TOOLS = Path(__file__).resolve().parent
STEP1 = str(TOOLS / "step1_dl_and_ocr.py")
STEP2 = str(TOOLS / "step2_pit_backtest_builder.py")
STEP3 = str(TOOLS / "step3_ai_refine_highvalue.py")


def is_running(pattern: str) -> bool:
    p = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    my = {str(os.getpid()), str(os.getppid())}
    pids = [x.strip() for x in p.stdout.splitlines() if x.strip() and x.strip() not in my]
    return bool(pids)


def main() -> None:
    ocr_done = threading.Event()

    def ocr_feeder():
        env5 = {**os.environ, "OCR_WORKERS": "5"}
        while True:
            backfill_alive = is_running("zsxq_slow_backfill_md.py")
            print(f"[DRAIN_OCR] Full-speed sweep (OCR_WORKERS=5 backfill_alive={backfill_alive})", flush=True)
            p = subprocess.Popen([PY, "-u", STEP1], env=env5, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            queued_zero = False
            for ln in p.stdout:
                s = ln.rstrip()
                if "[STEP1]" in s or "[STEP1_DONE]" in s:
                    print(s, flush=True)
                if "queued=0 " in s:
                    queued_zero = True
            p.wait()
            if (not backfill_alive) and queued_zero:
                break
            time.sleep(15)
        ocr_done.set()
        print("[DRAIN_OCR] ALL_OCR_COMPLETE", flush=True)

    def ai_feeder():
        zero_streak = 0
        while True:
            done_now = ocr_done.is_set()
            p = subprocess.Popen([PY, "-u", STEP3], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            target_zero = False
            for ln in p.stdout:
                s = ln.rstrip()
                if "[STEP3_AI]" in s or "[AI_ERR]" in s:
                    print(s, flush=True)
                if "target=0 " in s:
                    target_zero = True
                if "saved=0 " in s:
                    zero_streak += 1
                elif "saved=" in s:
                    zero_streak = 0
            p.wait()
            if done_now and (target_zero or zero_streak >= 2):
                break
            time.sleep(20 if not done_now else 5)
        print("[DRAIN_AI] ALL_AI_WASH_COMPLETE", flush=True)

    t1 = threading.Thread(target=ocr_feeder, daemon=True)
    t2 = threading.Thread(target=ai_feeder, daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print("[DRAIN_BUILD] Rebuilding final PIT backtest parquet + reports_md...", flush=True)
    subprocess.run([PY, "-u", STEP2], check=True)
    print("[DRAIN_ALL_DONE] 100% COMPLETE", flush=True)


if __name__ == "__main__":
    main()

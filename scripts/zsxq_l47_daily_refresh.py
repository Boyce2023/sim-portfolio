#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Daily automated ZSXQ incremental fetch & L4.7 PIT feature refresh (runs weekday 20:05 before 20:30 L4.7 EOD)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PY = "/opt/homebrew/bin/python3.13"
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
STOCK_PQ = ROOT / "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet"
EVENTS_PQ = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
TZ_CST = timezone(timedelta(hours=8))

PIPELINE_STEPS = [
    ("pit_backtest", V3_DIR / "zsxq_media_tools/step2_pit_backtest_builder.py"),
    ("clean_audit", ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/step1_clean_and_audit.py"),
    ("stock_features", ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/step2_build_pit_feature_stores.py"),
    ("structured_events", ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/step1_extract_events.py"),
]


def _fetch_today_posts(lookback_hours: int = 30) -> dict:
    sys.path.insert(0, str(V3_DIR))
    import v3_zsxq_shadow as zs  # type: ignore

    now_cst = datetime.now(TZ_CST)
    cutoff_dt = now_cst - timedelta(hours=lookback_hours)
    res = zs._fetch_since_cutoff_via_cdp(cutoff_dt, now_cst)
    if not res.get("ok"):
        return {"ok": False, "status": res.get("status", "ERR"), "reason": res.get("reason", ""), "saved_new": 0}
    today_cst = now_cst.strftime("%Y-%m-%d")
    run_ts = now_cst.strftime("%Y-%m-%d %H:%M:%S CST")
    local_file, saved_new = zs._save_daily_posts_local(res["topics"], today_cst, cutoff_dt.strftime("%Y-%m-%d %H:%M"), run_ts)
    return {"ok": True, "status": "OK", "topics": len(res["topics"]), "saved_new": int(saved_new), "local_file": local_file}


def _parquet_max_date(fp: Path, col: str) -> str:
    if not fp.exists():
        return "MISSING"
    t = pq.read_table(fp, columns=[col])
    vals = [str(v)[:10] for v in t[col].to_pylist() if v is not None]
    return max(vals) if vals else "EMPTY"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true", help="Skip live CDP fetch and only rebuild parquets")
    ap.add_argument("--check-only", action="store_true", help="Read-only max-date check")
    ap.add_argument("--lookback-hours", type=int, default=30)
    args = ap.parse_args()

    t0 = time.time()
    if args.check_only:
        out = {
            "ok": True,
            "mode": "check_only",
            "stock_pq_max": _parquet_max_date(STOCK_PQ, "trade_date"),
            "events_pq_max": _parquet_max_date(EVENTS_PQ, "date"),
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0

    fetch_res = {"ok": True, "status": "SKIP_FETCH"} if args.skip_fetch else _fetch_today_posts(args.lookback_hours)
    step_logs = []
    for name, script in PIPELINE_STEPS:
        ts = time.time()
        p = subprocess.run([PY, str(script)], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        step_logs.append({"step": name, "rc": p.returncode, "sec": round(time.time() - ts, 1)})
        if p.returncode != 0:
            err_tail = (p.stderr or p.stdout or "")[-400:]
            print(json.dumps({"ok": False, "failed_step": name, "fetch": fetch_res, "steps": step_logs, "err": err_tail}, ensure_ascii=False))
            return 1

    out = {
        "ok": True,
        "fetch": fetch_res,
        "steps": step_logs,
        "stock_pq_max": _parquet_max_date(STOCK_PQ, "trade_date"),
        "events_pq_max": _parquet_max_date(EVENTS_PQ, "date"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

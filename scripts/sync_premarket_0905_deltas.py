#!/opt/homebrew/bin/python3.13
"""Weekday 09:05 premarket 3-source incremental delta sync (for RD088/RD089 09:10 morning run).

Refreshes in parallel before 09:10 CST:
  1) flash_news_delta.parquet (Sina 7x24 up to 09:05)
  2) cninfo_notices_5y_pit.db + notices.db (Eastmoney recent announcements)
  3) em_reports_delta.parquet (Eastmoney stock & industry morning reports)
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS = SIM / "scripts"
V3_DIR = SIM / "backtests_astock/v3_long_term_strategy"
LIVE_CACHE = V3_DIR / "_live_cache"
LOCK_FILE = SIM / "data/.locks/sync_premarket_0905_deltas.lock"
STATE_FILE = SIM / "data/sync_premarket_0905_deltas_last.json"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(V3_DIR))


def _sync_flash(today: str) -> dict:
    t0 = time.time()
    import pandas as pd
    import v3_data_feed as v3df

    df, status = v3df.fetch_flash_news_incremental(today)
    pq = LIVE_CACHE / "flash_news_delta.parquet"
    mx = ""
    rows = 0
    if pq.exists():
        d = pd.read_parquet(pq, columns=["pub_datetime_cst"])
        rows = len(d)
        mx = str(d["pub_datetime_cst"].max()) if rows else ""
    return {"ok": status.startswith("OK"), "status": status, "rows": rows, "max_ts": mx, "sec": round(time.time() - t0, 2)}


def _sync_em_reports(today: str) -> dict:
    t0 = time.time()
    import pandas as pd
    import v3_data_feed as v3df

    st: dict = {}
    v3df.fetch_em_reports_incremental(today, st)
    info = st.get("em_reports", {})
    pq = LIVE_CACHE / "em_reports_delta.parquet"
    mx_dt, rows = "", 0
    if pq.exists():
        d = pd.read_parquet(pq, columns=["publish_date", "publish_datetime"])
        rows = len(d)
        mx_dt = str(d["publish_datetime"].max()) if rows else ""
    ok = str(info.get("status", "")).startswith("OK")
    return {"ok": ok, "status": info.get("status", "UNKNOWN"), "rows": rows, "max_ts": mx_dt, "sec": round(time.time() - t0, 2)}


def _sync_cninfo() -> dict:
    t0 = time.time()
    cmd = [sys.executable, str(SCRIPTS / "backfill_cninfo_5y_pit.py"), "--recent", "--also-sync-notices-db"]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180, check=False)
    db = SIM / "data/cninfo_notices_5y_pit.db"
    mx_ts, rows = "", 0
    if db.exists():
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            mx_ts, rows = conn.execute("SELECT MAX(pub_datetime_cst), COUNT(*) FROM notices").fetchone()
        finally:
            conn.close()
    tail = (res.stdout.strip().splitlines()[-1] if res.stdout.strip() else (res.stderr.strip().splitlines()[-1] if res.stderr.strip() else ""))
    return {"ok": res.returncode == 0, "rc": res.returncode, "rows": int(rows or 0), "max_ts": str(mx_ts or ""), "tail": tail[:160], "sec": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description="09:05 premarket 3-source delta sync")
    ap.add_argument("--force", action="store_true", help="Run even on CN non-trading days")
    args = ap.parse_args()
    today = datetime.date.today().strftime("%Y-%m-%d")
    import cn_trading_calendar as cal

    if not args.force and not cal.is_cn_trading_day(today):
        print(f"[SKIP] {today} is not a CN trading day")
        return 0

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        t_all = time.time()
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_fl = ex.submit(_sync_flash, today)
            f_em = ex.submit(_sync_em_reports, today)
            f_cn = ex.submit(_sync_cninfo)
            out = {
                "run_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "today": today,
                "flash_news_delta": f_fl.result(),
                "em_reports_delta": f_em.result(),
                "cninfo_notices_5y_pit": f_cn.result(),
            }
        out["elapsed_sec"] = round(time.time() - t_all, 2)
        out["all_ok"] = all(out[k]["ok"] for k in ("flash_news_delta", "em_reports_delta", "cninfo_notices_5y_pit"))
        tmp = STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, STATE_FILE)
        print(json.dumps(out, ensure_ascii=False))
        if out["all_ok"]:
            subprocess.run([sys.executable, str(ROOT / "infra/heartbeat.py"), "astock3_premarket_0905_deltas"], cwd=str(ROOT), check=False)
        return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

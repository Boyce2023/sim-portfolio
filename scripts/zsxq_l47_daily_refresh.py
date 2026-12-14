#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Daily automated ZSXQ incremental fetch & L4.7 PIT feature refresh (runs weekday 20:05 before 20:30 L4.7 EOD)."""
from __future__ import annotations

import argparse
import fcntl
import json
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PY = "/opt/homebrew/bin/python3.13"
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
MEDIA_DIR = ROOT / "sim-portfolio/data/cold_data/zsxq_media"
STOCK_PQ = ROOT / "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet"
EVENTS_PQ = ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
OVERLAY_PQ = ROOT / "sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet"
BT_THEME_MASTER_PQ = ROOT / "sim-portfolio/data/local_stock_theme_master_zsxq_bt.parquet"
OVERLAY_BUILDER = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207/build_zsxq_pit_theme_overlay.py"
THEME_MAP_BUILDER = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207/build_zsxq_pit_theme_map.py"
THEME_EVENTS_SRC = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207/zsxq_pit_theme_events.parquet"
THEME_EVENTS_DATA = ROOT / "sim-portfolio/data/zsxq_pit_theme_events.parquet"
INTRADAY_JSON = ROOT / "sim-portfolio/data/zsxq_intraday_latest.json"
UNIFIED_SSOT_SCRIPT = ROOT / "sim-portfolio/scripts/sync_zsxq_unified_ssot.py"
UNIFIED_SSOT_PQ = ROOT / "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
UNIFIED_SSOT_STATUS = ROOT / "sim-portfolio/data/zsxq_ssot_status.json"
LOCK_FILE = Path("/tmp/zsxq_l47_refresh.lock")
TZ_CST = timezone(timedelta(hours=8))

PIPELINE_STEPS = [
    ("pit_backtest", V3_DIR / "zsxq_media_tools/step2_pit_backtest_builder.py"),
    ("clean_audit", ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/step1_clean_and_audit.py"),
    ("stock_features", ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/step2_build_pit_feature_stores.py"),
    ("structured_events", ROOT / "sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/step1_extract_events.py"),
]


def _load_existing_hashes(day_str: str) -> set[str]:
    fp = V3_DIR / "_live_cache/zsxq_daily_posts" / f"{day_str}.jsonl"
    out: set[str] = set()
    if fp.exists():
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    out.add(str(json.loads(ln).get("topic_hash") or ""))
                except Exception:
                    pass
    return out


def _write_intraday_snapshot(now_cst: datetime) -> dict:
    today = now_cst.strftime("%Y-%m-%d")
    ym = now_cst.strftime("%Y-%m")
    posts_fp = V3_DIR / "_live_cache/zsxq_daily_posts" / f"{today}.jsonl"
    ocr_fp = MEDIA_DIR / "ocr_raw" / f"{ym}.jsonl"
    ocr_map: dict[str, list[str]] = {}
    if ocr_fp.exists():
        for ln in ocr_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
                if o.get("date") == today and o.get("ocr_text"):
                    ocr_map.setdefault(str(o.get("topic_hash") or ""), []).append(str(o["ocr_text"]))
            except Exception:
                pass
    rows = []
    if posts_fp.exists():
        for ln in posts_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                th = str(r.get("topic_hash") or "")
                ocr_txt = "\n".join(ocr_map.get(th, []))
                rows.append({
                    "topic_hash": th,
                    "parsed_time": r.get("parsed_time", ""),
                    "author": r.get("author", ""),
                    "text": str(r.get("text") or "")[:1200],
                    "ocr_text": ocr_txt[:1500],
                    "file_names": r.get("file_names") or [],
                    "has_image": bool(r.get("images")),
                })
            except Exception:
                pass
    rows.sort(key=lambda x: (x["parsed_time"], x["topic_hash"]), reverse=True)
    snap = {
        "updated_at_cst": now_cst.strftime("%Y-%m-%d %H:%M:%S CST"),
        "date": today,
        "count": len(rows),
        "latest_post_time": rows[0]["parsed_time"] if rows else "",
        "ocr_matched_posts": sum(1 for r in rows if r["ocr_text"]),
        "posts": rows[:150],
    }
    tmp = INTRADAY_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(INTRADAY_JSON)
    return {"today_count": len(rows), "latest_post_time": snap["latest_post_time"], "ocr_posts": snap["ocr_matched_posts"]}


def _fetch_today_posts(lookback_hours: int = 30, stop_on_seen: bool = False) -> dict:
    sys.path.insert(0, str(V3_DIR))
    sys.path.insert(0, str(Path(__file__).parent))
    import zsxq_md_exporter as ze  # type: ignore
    import zsxq_slow_backfill_md as zb  # type: ignore
    from headless_profile_lib import profile_ready, zsxq_fetch_headless  # type: ignore
    from crawler_guard_lib import SoftFuseTracker, guard_check, record_requests, record_success, trip_circuit  # type: ignore

    now_cst = datetime.now(TZ_CST)
    cutoff_str = (now_cst - timedelta(hours=lookback_hours)).strftime("%Y-%m-%d %H:%M")
    existing_today = _load_existing_hashes(now_cst.strftime("%Y-%m-%d")) if stop_on_seen else set()
    max_steps = 25 if stop_on_seen else 120

    # Primary backend: dedicated headless Playwright profile (zero Chrome Allow popup)
    if profile_ready():
        all_rows, reached, c1059, hstat = zsxq_fetch_headless(
            zb.GROUP_URL, cutoff_str, existing_today, stop_on_seen, zb._parse_topic, max_steps=max_steps,
        )
        # Never bypass tripped circuit breaker / rate-limit / auth-expired by falling back to Chrome CDP!
        if hstat != "OK_HEADLESS":
            days = ze.upsert_posts_to_daily_md(all_rows) if all_rows else {}
            return {"ok": False, "status": f"GUARD_STOP:{hstat}", "pulled": len(all_rows), "c1059": c1059, "days": days}
        days = ze.upsert_posts_to_daily_md(all_rows) if all_rows else {}
        img_mf = MEDIA_DIR / "image_manifest.jsonl"
        seen_imgs: set[str] = set()
        if img_mf.exists():
            for ln in img_mf.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip():
                    try:
                        seen_imgs.add(json.loads(ln).get("topic_hash", ""))
                    except Exception:
                        continue
        img_new = 0
        with img_mf.open("a", encoding="utf-8") as f:
            for rec in all_rows:
                if rec.get("images") and rec["topic_hash"] not in seen_imgs:
                    seen_imgs.add(rec["topic_hash"])
                    f.write(json.dumps({
                        "topic_hash": rec["topic_hash"], "topic_id": rec.get("topic_id"),
                        "date": rec["parsed_time"][:10], "parsed_time": rec["parsed_time"],
                        "author": rec["author"], "text_head": rec["text"][:160], "images": rec["images"],
                    }, ensure_ascii=False) + "\n")
                    img_new += 1
        ocr_rc = 0
        if img_new > 0:
            ym = now_cst.strftime("%Y-%m")
            ocr_rc = subprocess.run([PY, str(V3_DIR / "zsxq_media_tools/step1_dl_and_ocr.py"), ym], cwd=str(ROOT), capture_output=True, timeout=600).returncode
        return {"ok": True, "status": "OK_HEADLESS", "pulled": len(all_rows), "reached_cutoff": reached, "img_new": img_new, "ocr_rc": ocr_rc, "days": days}

    # Fallback ONLY when headless profile does not exist: still strictly guarded by crawler_guard_lib
    ok_g, g_rsn, g_budget = guard_check("wx.zsxq.com", planned_reqs=max_steps)
    if not ok_g:
        return {"ok": False, "status": f"GUARD_SKIP:{g_rsn}", "saved_new": 0}
    try:
        h = json.loads(urllib.request.urlopen("http://127.0.0.1:3456/health", timeout=3).read().decode())
        if not h.get("connected"):
            return {"ok": False, "status": "SKIP_CDP_OFFLINE", "reason": "chrome_cdp_not_connected", "saved_new": 0}
    except Exception as e:
        return {"ok": False, "status": "SKIP_CDP_OFFLINE", "reason": type(e).__name__, "saved_new": 0}

    tid = zb._open_light_tab()
    if not tid:
        return {"ok": False, "status": "CDP_OPEN_FAIL", "reason": "missing_target_id", "saved_new": 0}
    all_rows, seen_th, no_new, reached, steps_done, clean_ok = [], set(), 0, False, 0, False
    fuse = SoftFuseTracker(max_consecutive=2, max_total=5)
    try:
        time.sleep(1.5)
        for _ in range(min(max_steps, g_budget)):
            steps_done += 1
            got, batch_new, batch_times = 0, 0, []
            for item in zb._drain_queue(tid):
                if not isinstance(item, dict):
                    continue
                st_code = int(item.get("status") or 0)
                if st_code in (401, 403, 429):
                    ec = "AUTH_EXPIRED" if st_code == 401 else "RATE_LIMIT_BLOCK"
                    trip_circuit("wx.zsxq.com", ec, f"cdp_http_{st_code}")
                    return {"ok": False, "status": f"{ec}:HTTP_{st_code}", "pulled": len(all_rows)}
                if st_code != 200:
                    continue
                raw_b = item.get("body")
                try:
                    payload = json.loads(raw_b) if isinstance(raw_b, str) else (raw_b or {})
                except Exception:
                    continue
                if not isinstance(payload, dict):
                    continue
                if not payload.get("succeeded"):
                    if payload.get("code") == 1059:
                        if fuse.hit("cdp_1059"):
                            break
                        time.sleep(random.uniform(2.5, 4.2))
                    continue
                fuse.ok()
                for tp in (payload.get("resp_data") or {}).get("topics") or []:
                    rec = zb._parse_topic(tp)
                    if not rec or rec["topic_hash"] in seen_th:
                        continue
                    seen_th.add(rec["topic_hash"])
                    all_rows.append(rec)
                    got += 1
                    if not tp.get("sticky"):
                        batch_times.append(rec["parsed_time"])
                        if rec["topic_hash"] not in existing_today:
                            batch_new += 1
            if fuse.tripped:
                trip_circuit("wx.zsxq.com", "RATE_LIMIT_BLOCK", f"cdp_1059_c={fuse.consecutive}_t={fuse.total}", manual_unlock=False, cooldown_hours=2)
                break
            if len(batch_times) >= 5 and max(batch_times) < cutoff_str:
                reached = True
                break
            if stop_on_seen and len(batch_times) >= 5 and batch_new == 0:
                reached = True
                break
            no_new = 0 if got > 0 else (no_new + 1)
            if no_new >= 6:
                break
            zb._human_scroll_step(tid, nudge_bottom=(no_new >= 3), fast_mode=False, turbo_mode=False)
            time.sleep(random.uniform(0.85, 1.45))
        clean_ok = not fuse.tripped
    finally:
        zb._close_tab(tid)
        if steps_done > 0:
            record_requests("wx.zsxq.com", steps_done)
        if clean_ok:
            record_success("wx.zsxq.com")

    days = ze.upsert_posts_to_daily_md(all_rows) if all_rows else {}
    img_mf = MEDIA_DIR / "image_manifest.jsonl"
    seen_imgs: set[str] = set()
    if img_mf.exists():
        for ln in img_mf.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    seen_imgs.add(json.loads(ln).get("topic_hash", ""))
                except Exception:
                    pass
    img_new = 0
    with img_mf.open("a", encoding="utf-8") as f:
        for rec in all_rows:
            if rec.get("images") and rec["topic_hash"] not in seen_imgs:
                seen_imgs.add(rec["topic_hash"])
                f.write(json.dumps({
                    "topic_hash": rec["topic_hash"], "topic_id": rec.get("topic_id"),
                    "date": rec["parsed_time"][:10], "parsed_time": rec["parsed_time"],
                    "author": rec["author"], "text_head": rec["text"][:160], "images": rec["images"],
                }, ensure_ascii=False) + "\n")
                img_new += 1
    ocr_rc = 0
    if img_new > 0:
        ym = now_cst.strftime("%Y-%m")
        ocr_rc = subprocess.run([PY, str(V3_DIR / "zsxq_media_tools/step1_dl_and_ocr.py"), ym], cwd=str(ROOT), capture_output=True, timeout=600).returncode
    return {"ok": True, "status": "OK", "pulled": len(all_rows), "reached_cutoff": reached, "img_new": img_new, "ocr_rc": ocr_rc, "days": days}


def _parquet_max_date(fp: Path, col: str) -> str:
    if not fp.exists():
        return "MISSING"
    t = pq.read_table(fp, columns=[col])
    vals = [str(v)[:10] for v in t[col].to_pylist() if v is not None]
    return max(vals) if vals else "EMPTY"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true", help="Skip live CDP fetch and only rebuild parquets")
    ap.add_argument("--intraday-fast", action="store_true", help="Fast intraday incremental pull + OCR + latest JSON snapshot")
    ap.add_argument("--check-only", action="store_true", help="Read-only max-date check")
    ap.add_argument("--lookback-hours", type=int, default=30)
    args = ap.parse_args()

    t0 = time.time()
    if args.check_only:
        ov_rows = pq.ParquetFile(OVERLAY_PQ).metadata.num_rows if OVERLAY_PQ.exists() else 0
        out = {
            "ok": True,
            "mode": "check_only",
            "stock_pq_max": _parquet_max_date(STOCK_PQ, "trade_date"),
            "events_pq_max": _parquet_max_date(EVENTS_PQ, "date"),
            "overlay_pq_max": _parquet_max_date(OVERLAY_PQ, "as_of_date"),
            "overlay_rows": ov_rows,
            "unified_ssot_max": _parquet_max_date(UNIFIED_SSOT_PQ, "date"),
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0

    lock_fp = open(LOCK_FILE, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fp.close()
        print(json.dumps({"ok": True, "status": "SKIP_LOCKED_ALREADY_RUNNING"}, ensure_ascii=False))
        return 0

    try:
        now_cst = datetime.now(TZ_CST)
        if args.intraday_fast:
            fetch_res = {"ok": True, "status": "SKIP_FETCH"} if args.skip_fetch else _fetch_today_posts(
                min(args.lookback_hours, 12), stop_on_seen=True
            )
            snap_info = _write_intraday_snapshot(now_cst)
            ssot_rc = subprocess.run([PY, str(UNIFIED_SSOT_SCRIPT), "--incremental", "--inc-days", "3"], cwd=str(ROOT), capture_output=True, timeout=180).returncode
            print(json.dumps({
                "ok": True,
                "mode": "intraday_fast",
                "fetch": fetch_res,
                "snapshot": snap_info,
                "unified_ssot_rc": ssot_rc,
                "elapsed_sec": round(time.time() - t0, 1),
            }, ensure_ascii=False))
            return 0

        fetch_res = {"ok": True, "status": "SKIP_FETCH"} if args.skip_fetch else _fetch_today_posts(args.lookback_hours, stop_on_seen=False)
        _write_intraday_snapshot(now_cst)
        today_cst = now_cst.strftime("%Y-%m-%d")
        # Before 15:00 CST (morning refresh scores T-1 EOD), cap overlay as_of to last closed trade date <= T-1 to keep strict PIT
        import pandas as _pd
        _dcal = sorted(_pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date"])["trade_date"].astype(str).str[:10].unique().tolist())
        ov_asof = today_cst if now_cst.hour >= 15 else max((d for d in _dcal if d < today_cst), default=today_cst)
        cmds = [(name, [PY, str(script), "--verify-trunc", ""] if name == "stock_features" else [PY, str(script)]) for name, script in PIPELINE_STEPS]
        cmds.append(("theme_map_events", [PY, str(THEME_MAP_BUILDER)]))
        cmds.append(("theme_overlay", [PY, str(OVERLAY_BUILDER), "--as-of", ov_asof, "--out-overlay", str(OVERLAY_PQ), "--out-master-shadow", str(BT_THEME_MASTER_PQ)]))
        cmds.append(("unified_ssot", [PY, str(UNIFIED_SSOT_SCRIPT), "--incremental", "--inc-days", "7"]))
        step_logs = []
        for name, cmd in cmds:
            ts = time.time()
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            step_logs.append({"step": name, "rc": p.returncode, "sec": round(time.time() - ts, 1)})
            if p.returncode != 0:
                err_tail = (p.stderr or p.stdout or "")[-400:]
                print(json.dumps({"ok": False, "failed_step": name, "fetch": fetch_res, "steps": step_logs, "err": err_tail}, ensure_ascii=False))
                return 1
            if name == "theme_map_events" and THEME_EVENTS_SRC.exists():
                import shutil
                tmp_ev = THEME_EVENTS_DATA.with_suffix(".parquet.tmp")
                shutil.copy2(THEME_EVENTS_SRC, tmp_ev)
                tmp_ev.replace(THEME_EVENTS_DATA)

        ov_rows = pq.ParquetFile(OVERLAY_PQ).metadata.num_rows if OVERLAY_PQ.exists() else 0
        out = {
            "ok": True,
            "fetch": fetch_res,
            "steps": step_logs,
            "stock_pq_max": _parquet_max_date(STOCK_PQ, "trade_date"),
            "events_pq_max": _parquet_max_date(EVENTS_PQ, "date"),
            "overlay_pq_max": _parquet_max_date(OVERLAY_PQ, "as_of_date"),
            "overlay_rows": ov_rows,
            "bt_theme_master": str(BT_THEME_MASTER_PQ),
            "bt_theme_master_max": _parquet_max_date(BT_THEME_MASTER_PQ, "zsxq_as_of_date"),
            "unified_ssot_max": _parquet_max_date(UNIFIED_SSOT_PQ, "date"),
            "unified_ssot_status": str(UNIFIED_SSOT_STATUS),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0
    finally:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())

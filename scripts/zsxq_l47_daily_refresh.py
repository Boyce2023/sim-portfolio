#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Daily automated ZSXQ incremental fetch & L4.7 PIT feature refresh (runs weekday 20:05 before 20:30 L4.7 EOD)."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from cn_trading_calendar import (  # noqa: E402
    is_cn_trading_day,
    latest_cn_trading_day_on_or_before,
    prev_cn_trading_day,
)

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
ALERT_SCRIPT = Path.home() / ".claude/session-remote/fs-alert.sh"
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


def _fetch_today_posts(lookback_hours: int = 30, stop_on_seen: bool = False, reserve_daily: int = 0) -> dict:
    sys.path.insert(0, str(V3_DIR))
    sys.path.insert(0, str(Path(__file__).parent))
    import zsxq_md_exporter as ze  # type: ignore
    import zsxq_slow_backfill_md as zb  # type: ignore
    from headless_profile_lib import profile_ready, zsxq_fetch_headless  # type: ignore

    now_cst = datetime.now(TZ_CST)
    cutoff_str = (now_cst - timedelta(hours=lookback_hours)).strftime("%Y-%m-%d %H:%M")
    existing_today = _load_existing_hashes(now_cst.strftime("%Y-%m-%d")) if stop_on_seen else set()
    max_steps = 60 if stop_on_seen else 120

    if not profile_ready():
        return {"ok": False, "status": "HEADLESS_PROFILE_MISSING", "pulled": 0}

    all_rows, reached, c1059, hstat = zsxq_fetch_headless(
        zb.GROUP_URL, cutoff_str, existing_today, stop_on_seen, zb._parse_topic,
        max_steps=max_steps, reserve_daily=reserve_daily,
    )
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


def _fetch_failure_rc(status: str) -> int:
    s = str(status or "").upper()
    if any(k in s for k in ("CIRCUIT_OPEN", "CIRCUIT_HALF_OPEN", "DAILY_BUDGET_EXCEEDED", "GUARD_RESERVE_YIELD", "HEADLESS_PROFILE_MISSING", "HUMAN_ONLY")):
        return 4
    if any(k in s for k in ("AUTH_EXPIRED", "SKIP_NEED_LOGIN", "RATE_LIMIT", "CAPTCHA")):
        return 3
    return 4


def _maybe_alert_fetch_failure(fetch_res: dict, mode: str) -> None:
    st = str(fetch_res.get("status") or "")
    su = st.upper()
    matched = next((k for k in ("AUTH_EXPIRED", "RATE_LIMIT", "CIRCUIT_OPEN", "EMPTY_SPA_NO_XHR", "CAPTCHA", "HEADLESS_PROFILE_MISSING", "SKIP_NEED_LOGIN") if k in su), None)
    if not matched or not ALERT_SCRIPT.exists():
        return
    dedup_key = f"zsxq_{matched.lower()}_{datetime.now(TZ_CST).strftime('%Y%m%d')}"
    msg = f"ZSXQ抓取异常({mode}): {st}"
    try:
        subprocess.run(["/bin/bash", str(ALERT_SCRIPT), msg, dedup_key], capture_output=True, text=True, timeout=20)
    except Exception:
        pass


def _load_dcal() -> list[str]:
    p = ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet"
    if not p.exists():
        return []
    return sorted(pd.read_parquet(p, columns=["trade_date"])["trade_date"].astype(str).str[:10].unique().tolist())


def _resolve_ov_asof(now_cst: datetime, dcal: list[str] | None = None) -> str:
    today_cst = now_cst.strftime("%Y-%m-%d")
    if now_cst.hour >= 15:
        return latest_cn_trading_day_on_or_before(today_cst)
    cal_cap = prev_cn_trading_day(today_cst)
    if dcal:
        cands = [d for d in dcal if d <= cal_cap]
        if cands:
            return max(cands)
    return cal_cap


def _upsert_theme_overlay_history(new_pq: Path, target_pq: Path, keep_days: int = 15, max_asof: str | None = None) -> dict:
    tmp_out = target_pq.with_suffix(f".tmp.{os.getpid()}.parquet")
    try:
        new_df = pd.read_parquet(new_pq) if new_pq.exists() else pd.DataFrame()
        if not new_df.empty:
            new_df["as_of_date"] = new_df["as_of_date"].astype(str).str[:10]
            new_df["code6"] = new_df["code6"].astype(str).str.zfill(6)
            new_dates = set(new_df["as_of_date"].unique().tolist())
        else:
            new_dates = set()

        if target_pq.exists():
            old_df = pd.read_parquet(target_pq)
            if not old_df.empty:
                old_df["as_of_date"] = old_df["as_of_date"].astype(str).str[:10]
                old_df["code6"] = old_df["code6"].astype(str).str.zfill(6)
                if new_dates:
                    old_df = old_df[~old_df["as_of_date"].isin(new_dates)]
        else:
            old_df = pd.DataFrame()

        frames = [f for f in (old_df, new_df) if f is not None and not f.empty]
        if not frames:
            merged = new_df
        elif len(frames) == 1:
            merged = frames[0].copy()
        else:
            cols = list(frames[0].columns)
            trimmed = [f[[c for c in cols if c in f.columns and not f[c].isna().all()]] for f in frames]
            merged = pd.concat(trimmed, ignore_index=True)
            for c in cols:
                if c not in merged.columns:
                    merged[c] = None
            merged = merged[cols]

        if not merged.empty:
            merged = merged.drop_duplicates(subset=["as_of_date", "code6"], keep="last")
            cap_asof = max_asof or (max(new_dates) if new_dates else str(merged["as_of_date"].max())[:10])
            valid_dates = sorted({
                d for d in merged["as_of_date"].astype(str).str[:10].unique().tolist()
                if is_cn_trading_day(d) and (not cap_asof or d <= cap_asof)
            })
            keep_dates = valid_dates[-max(1, int(keep_days)):]
            merged = merged[merged["as_of_date"].isin(set(keep_dates))]
            merged = merged.sort_values(["as_of_date", "code6"], kind="mergesort").reset_index(drop=True)
        else:
            keep_dates = []

        target_pq.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(tmp_out, index=False, compression="zstd")
        os.replace(tmp_out, target_pq)
        return {"rows": int(len(merged)), "unique_as_of_dates": keep_dates}
    finally:
        for p in (new_pq, tmp_out):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def _run_overlay_for_date(as_of_d: str, max_asof: str, write_master_shadow: bool = False) -> tuple[dict, dict]:
    tmp_ov = OVERLAY_PQ.with_suffix(f".new.{os.getpid()}.parquet")
    cmd = [
        PY, str(OVERLAY_BUILDER), "--as-of", as_of_d, "--out-overlay", str(tmp_ov),
        "--out-master-shadow", str(BT_THEME_MASTER_PQ) if write_master_shadow else "",
    ]
    ts = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    step_info = {"rc": p.returncode, "sec": round(time.time() - ts, 1)}
    if p.returncode != 0:
        if tmp_ov.exists():
            try:
                tmp_ov.unlink()
            except OSError:
                pass
        step_info["err"] = (p.stderr or p.stdout or "")[-400:]
        return step_info, {}
    up_info = _upsert_theme_overlay_history(tmp_ov, OVERLAY_PQ, keep_days=15, max_asof=max_asof)
    return step_info, up_info


def _parquet_max_date(fp: Path, col: str) -> str:
    if not fp.exists():
        return "MISSING"
    t = pq.read_table(fp, columns=[col])
    vals = [str(v)[:10] for v in t[col].to_pylist() if v is not None]
    return max(vals) if vals else "EMPTY"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true", help="Skip live headless fetch and only rebuild parquets")
    ap.add_argument("--intraday-fast", action="store_true", help="Fast intraday incremental pull + OCR + latest JSON snapshot")
    ap.add_argument("--backfill-overlay-prev", action="store_true", help="Backfill prev_cn_trading_day(ov_asof) into theme overlay history without live fetch")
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
        if args.backfill_overlay_prev:
            dcal = _load_dcal()
            ov_asof = _resolve_ov_asof(now_cst, dcal)
            prev_asof = prev_cn_trading_day(ov_asof)
            step_info, up_info = _run_overlay_for_date(prev_asof, max_asof=ov_asof, write_master_shadow=False)
            if step_info["rc"] != 0:
                print(json.dumps({"ok": False, "mode": "backfill_overlay_prev", "ov_asof": ov_asof, "prev_asof": prev_asof, "step": step_info}, ensure_ascii=False))
                return 1
            print(json.dumps({
                "ok": True,
                "mode": "backfill_overlay_prev",
                "ov_asof": ov_asof,
                "prev_asof": prev_asof,
                "overlay_rows": up_info["rows"],
                "unique_as_of_dates": up_info["unique_as_of_dates"],
                "elapsed_sec": round(time.time() - t0, 1),
            }, ensure_ascii=False))
            return 0

        if args.intraday_fast:
            fetch_res = {"ok": True, "status": "SKIP_FETCH"} if args.skip_fetch else _fetch_today_posts(
                min(args.lookback_hours, 12), stop_on_seen=True, reserve_daily=0,
            )
            fetch_ok = bool(args.skip_fetch or fetch_res.get("ok"))
            snap_info = _write_intraday_snapshot(now_cst)
            ssot_rc = subprocess.run([PY, str(UNIFIED_SSOT_SCRIPT), "--incremental", "--inc-days", "3"], cwd=str(ROOT), capture_output=True, timeout=180).returncode
            if not fetch_ok:
                _maybe_alert_fetch_failure(fetch_res, "intraday_fast")
            overall_ok = fetch_ok and (ssot_rc == 0)
            print(json.dumps({
                "ok": overall_ok,
                "mode": "intraday_fast",
                "fetch": fetch_res,
                "snapshot": snap_info,
                "unified_ssot_rc": ssot_rc,
                "elapsed_sec": round(time.time() - t0, 1),
            }, ensure_ascii=False))
            if not fetch_ok:
                return _fetch_failure_rc(str(fetch_res.get("status") or ""))
            return 0 if ssot_rc == 0 else 1

        fetch_res = {"ok": True, "status": "SKIP_FETCH"} if args.skip_fetch else _fetch_today_posts(args.lookback_hours, stop_on_seen=False)
        fetch_ok = bool(args.skip_fetch or fetch_res.get("ok"))
        if not fetch_ok:
            _maybe_alert_fetch_failure(fetch_res, "full")
        _write_intraday_snapshot(now_cst)
        # Before 15:00 CST (morning refresh scores T-1 EOD), cap overlay as_of to last closed trade date <= T-1 to keep strict PIT
        dcal = _load_dcal()
        ov_asof = _resolve_ov_asof(now_cst, dcal)
        tmp_ov = OVERLAY_PQ.with_suffix(f".new.{os.getpid()}.parquet")
        cmds = [(name, [PY, str(script), "--verify-trunc", ""] if name == "stock_features" else [PY, str(script)]) for name, script in PIPELINE_STEPS]
        cmds.append(("theme_map_events", [PY, str(THEME_MAP_BUILDER)]))
        cmds.append(("theme_overlay", [PY, str(OVERLAY_BUILDER), "--as-of", ov_asof, "--out-overlay", str(tmp_ov), "--out-master-shadow", str(BT_THEME_MASTER_PQ)]))
        cmds.append(("unified_ssot", [PY, str(UNIFIED_SSOT_SCRIPT), "--incremental", "--inc-days", "7"]))
        step_logs = []
        up_info: dict = {}
        for name, cmd in cmds:
            ts = time.time()
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            step_logs.append({"step": name, "rc": p.returncode, "sec": round(time.time() - ts, 1)})
            if p.returncode != 0:
                if tmp_ov.exists():
                    try:
                        tmp_ov.unlink()
                    except OSError:
                        pass
                err_tail = (p.stderr or p.stdout or "")[-400:]
                print(json.dumps({"ok": False, "failed_step": name, "fetch": fetch_res, "steps": step_logs, "err": err_tail}, ensure_ascii=False))
                return 1
            if name == "theme_map_events" and THEME_EVENTS_SRC.exists():
                import shutil
                tmp_ev = THEME_EVENTS_DATA.with_suffix(".parquet.tmp")
                shutil.copy2(THEME_EVENTS_SRC, tmp_ev)
                tmp_ev.replace(THEME_EVENTS_DATA)
            if name == "theme_overlay":
                up_info = _upsert_theme_overlay_history(tmp_ov, OVERLAY_PQ, keep_days=15, max_asof=ov_asof)
                if len(up_info.get("unique_as_of_dates") or []) <= 1:
                    prev_asof = prev_cn_trading_day(ov_asof)
                    bf_step, bf_up = _run_overlay_for_date(prev_asof, max_asof=ov_asof, write_master_shadow=False)
                    step_logs.append({"step": f"theme_overlay_prev({prev_asof})", "rc": bf_step["rc"], "sec": bf_step["sec"]})
                    if bf_step["rc"] == 0:
                        up_info = bf_up

        ov_rows = pq.ParquetFile(OVERLAY_PQ).metadata.num_rows if OVERLAY_PQ.exists() else 0
        out = {
            "ok": fetch_ok,
            "ov_asof": ov_asof,
            "fetch": fetch_res,
            "steps": step_logs,
            "stock_pq_max": _parquet_max_date(STOCK_PQ, "trade_date"),
            "events_pq_max": _parquet_max_date(EVENTS_PQ, "date"),
            "overlay_pq_max": _parquet_max_date(OVERLAY_PQ, "as_of_date"),
            "overlay_unique_dates": up_info.get("unique_as_of_dates", []),
            "overlay_rows": ov_rows,
            "bt_theme_master": str(BT_THEME_MASTER_PQ),
            "bt_theme_master_max": _parquet_max_date(BT_THEME_MASTER_PQ, "zsxq_as_of_date"),
            "unified_ssot_max": _parquet_max_date(UNIFIED_SSOT_PQ, "date"),
            "unified_ssot_status": str(UNIFIED_SSOT_STATUS),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(json.dumps(out, ensure_ascii=False))
        if not fetch_ok:
            return _fetch_failure_rc(str(fetch_res.get("status") or ""))
        return 0
    finally:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())

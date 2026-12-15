#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Production cross-process crawler guard: 3-state circuit breaker, budgets, atomic IO, profile lock, soft-fuse, pagination guard."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator

from crawler_policies import (
    CHROME_UA,
    DOMAIN_POLICIES,
    classify_response_block,
    classify_tgb_block,
    extract_domain,
    get_policy,
    is_cn_direct_domain,
    parse_retry_after,
)

SIM_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STATE_FP = SIM_DATA_DIR / "crawler_guard_state.json"
LOCK_DIR = SIM_DATA_DIR / ".locks"
STATE_LOCK_FP = LOCK_DIR / "crawler_guard_state.lock"
HALF_OPEN_LEASE_SEC = 300
HALF_OPEN_PROBE_BUDGET = 5

# Backward-compatible alias for legacy callers
DOMAIN_BUDGETS = DOMAIN_POLICIES


def _now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _parse_iso_dt(val: str) -> dt.datetime | None:
    if not val:
        return None
    try:
        parsed = dt.datetime.fromisoformat(val)
        if parsed.tzinfo is None:
            # Treat legacy naive local timestamps as local system timezone
            parsed = parsed.astimezone()
        return parsed.astimezone(dt.timezone.utc)
    except Exception:
        return None


def atomic_write_text(path: Path, text: str) -> None:
    """Crash-safe atomic write with fsync + os.replace (PID-unique temp file in same dir)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, data: Any, indent: int | None = 2) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent))


def atomic_write_parquet(df: Any, path: Path, **kwargs: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.parquet"
    try:
        df.to_parquet(tmp, index=False, **kwargs)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@contextlib.contextmanager
def _state_lock() -> Iterator[None]:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    # Open in a+ mode: never truncates or replaces inode
    with open(STATE_LOCK_FP, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _load_locked() -> dict[str, Any]:
    """Fail-CLOSED if state JSON is corrupted: back up corrupt file instead of wiping active OPEN breakers."""
    if not STATE_FP.exists():
        return {"domains": {}}
    raw = STATE_FP.read_text(encoding="utf-8", errors="strict")
    if not raw.strip():
        return {"_corrupt": "empty_state_file", "domains": {}}
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not isinstance(obj.get("domains"), dict):
            raise ValueError("invalid_schema")
        return obj
    except Exception as exc:
        bak = STATE_FP.parent / f"crawler_guard_state.corrupt.{int(time.time())}.json"
        try:
            bak.write_text(raw, encoding="utf-8")
        except OSError:
            pass
        return {"_corrupt": f"{type(exc).__name__}:{exc}", "corrupt_backup": str(bak), "domains": {}}


def _save_locked(data: dict[str, Any]) -> None:
    if data.get("_corrupt"):
        return
    atomic_write_json(STATE_FP, data, indent=2)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def guard_check(domain: str, planned_reqs: int = 1) -> tuple[bool, str, int]:
    """Check human-only ban and 3-state circuit breaker (CLOSED/OPEN/HALF_OPEN); daily quota disabled when daily<=0."""
    dom = extract_domain(domain)
    cfg = get_policy(dom)
    if cfg.get("human_only"):
        return False, f"HUMAN_ONLY_FORBIDDEN({dom}):{cfg.get('reason', '')}", 0
    now_utc = _now_utc()
    today = dt.date.today().isoformat()
    my_pid = os.getpid()
    daily_lim = int(cfg.get("daily") or 0)
    per_run = int(cfg.get("per_run") or 80)
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            return False, f"CIRCUIT_OPEN_CORRUPT_STATE:{st['_corrupt']}", 0
        d = st.setdefault("domains", {}).setdefault(dom, {})
        state = d.get("state", "CLOSED")
        if state == "OPEN":
            if d.get("manual_unlock_required"):
                return False, f"CIRCUIT_OPEN_MANUAL({d.get('error_class', 'BLOCK')}):{d.get('reason', '')}", 0
            until_dt = _parse_iso_dt(str(d.get("blocked_until") or ""))
            if until_dt and now_utc < until_dt:
                return False, f"CIRCUIT_OPEN_UNTIL({d.get('blocked_until')}):{d.get('reason', '')}", 0
            # Transition OPEN -> HALF_OPEN with single-probe lease (prevents thundering herd)
            d["state"] = "HALF_OPEN"
            d["half_open_pid"] = my_pid
            d["half_open_since"] = now_utc.isoformat(timespec="seconds")
            _save_locked(st)
            if daily_lim > 0:
                used = int(d.get("daily_count", 0)) if d.get("daily_date") == today else 0
                rem = max(0, daily_lim - used)
                if rem <= 0:
                    return False, f"DAILY_BUDGET_EXCEEDED({used}/{daily_lim})", 0
                return True, "HALF_OPEN_PROBE", min(rem, per_run, HALF_OPEN_PROBE_BUDGET)
            return True, "HALF_OPEN_PROBE", min(per_run, HALF_OPEN_PROBE_BUDGET)
        if state == "HALF_OPEN":
            owner_pid = int(d.get("half_open_pid") or 0)
            since_dt = _parse_iso_dt(str(d.get("half_open_since") or ""))
            lease_valid = bool(since_dt and (now_utc - since_dt).total_seconds() < HALF_OPEN_LEASE_SEC and _pid_alive(owner_pid))
            if lease_valid and owner_pid != my_pid:
                return False, f"CIRCUIT_HALF_OPEN_PROBE_BUSY(pid={owner_pid})", 0
            # Re-issue lease to current caller (stale/dead prober recovered safely)
            d["half_open_pid"] = my_pid
            d["half_open_since"] = now_utc.isoformat(timespec="seconds")
            _save_locked(st)
            if daily_lim > 0:
                used = int(d.get("daily_count", 0)) if d.get("daily_date") == today else 0
                rem = max(0, daily_lim - used)
                if rem <= 0:
                    return False, f"DAILY_BUDGET_EXCEEDED({used}/{daily_lim})", 0
                return True, "HALF_OPEN_PROBE", min(rem, per_run, HALF_OPEN_PROBE_BUDGET)
            return True, "HALF_OPEN_PROBE", min(per_run, HALF_OPEN_PROBE_BUDGET)
        if daily_lim > 0:
            used = int(d.get("daily_count", 0)) if d.get("daily_date") == today else 0
            rem = max(0, daily_lim - used)
            if rem <= 0:
                return False, f"DAILY_BUDGET_EXCEEDED({used}/{daily_lim})", 0
            return True, "OK", min(rem, per_run)
        return True, "OK", per_run


def wait_domain_pacing(domain: str, min_delay: float | None = None) -> float:
    """Enforce cross-process minimum spacing via lock-free sleep (reserve slot under lock, sleep outside lock)."""
    dom = extract_domain(domain)
    cfg = get_policy(dom)
    floor = float(cfg.get("min_delay", 0.5)) if min_delay is None else float(min_delay)
    if floor <= 0:
        return 0.0
    wait_s = 0.0
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            return 0.0
        d = st.setdefault("domains", {}).setdefault(dom, {})
        now_ts = time.time()
        last_ts = float(d.get("last_req_epoch", 0.0) or 0.0)
        if last_ts > now_ts + 60.0:
            # Guard against NTP/system clock backward jump deadlock
            last_ts = now_ts
        mult = max(1.0, min(4.0, float(d.get("adaptive_delay_mult", 1.0) or 1.0)))
        need = floor * mult
        target_ts = max(now_ts, last_ts + need)
        wait_s = min(max(0.0, target_ts - now_ts), 15.0)
        d["last_req_epoch"] = now_ts + wait_s
        _save_locked(st)
    if wait_s > 0:
        time.sleep(wait_s)
    return wait_s


def record_requests(domain: str, count: int) -> int:
    if count <= 0:
        return 0
    dom = extract_domain(domain)
    today = dt.date.today().isoformat()
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            return 0
        d = st.setdefault("domains", {}).setdefault(dom, {})
        if d.get("daily_date") != today:
            d["daily_date"], d["daily_count"] = today, 0
        d["daily_count"] = int(d.get("daily_count", 0)) + int(count)
        d["last_req_at"] = _now_utc().isoformat(timespec="seconds")
        d["last_req_epoch"] = time.time()
        _save_locked(st)
        return int(d["daily_count"])


def record_success(domain: str, latency_sec: float | None = None) -> None:
    """Close HALF_OPEN circuit on clean probe success; gently relax adaptive delay (never below 1.0, immune to fast-error trap)."""
    dom = extract_domain(domain)
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            return
        d = st.setdefault("domains", {}).setdefault(dom, {})
        if d.get("state") == "HALF_OPEN":
            d["state"] = "CLOSED"
            d.pop("half_open_pid", None)
            d.pop("half_open_since", None)
            d["recovered_at"] = _now_utc().isoformat(timespec="seconds")
        d["consecutive_failures"] = 0
        mult = float(d.get("adaptive_delay_mult", 1.0) or 1.0)
        if latency_sec is not None and latency_sec > 3.0:
            mult = min(4.0, mult * 1.25)
        elif mult > 1.0:
            mult = max(1.0, mult * 0.9)
        d["adaptive_delay_mult"] = round(mult, 3)
        _save_locked(st)


def trip_circuit(
    domain: str,
    error_class: str,
    reason: str,
    manual_unlock: bool | None = None,
    cooldown_hours: float | None = None,
    retry_after_sec: float | None = None,
) -> None:
    dom = extract_domain(domain)
    now_utc = _now_utc()
    cfg = get_policy(dom)
    base_hrs = float(cfg.get("cooldown_hours", 6)) if cooldown_hours is None else float(cooldown_hours)
    if manual_unlock is None:
        need_manual = error_class in ("INTERACTIVE_CAPTCHA", "AUTH_EXPIRED") or (
            error_class == "RATE_LIMIT_BLOCK" and bool(cfg.get("manual_on_block"))
        )
    else:
        need_manual = bool(manual_unlock)
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            return
        d = st.setdefault("domains", {}).setdefault(dom, {})
        was_half_open = d.get("state") == "HALF_OPEN"
        fails = int(d.get("consecutive_failures", 0)) + 1
        hrs = min(24.0, base_hrs * (2.0 if was_half_open else 1.0))
        wait_sec = max(hrs * 3600.0, float(retry_after_sec or 0.0))
        d.update({
            "state": "OPEN",
            "error_class": error_class,
            "reason": str(reason)[:180],
            "tripped_at": now_utc.isoformat(timespec="seconds"),
            "blocked_until": (now_utc + dt.timedelta(seconds=wait_sec)).isoformat(timespec="seconds"),
            "manual_unlock_required": need_manual,
            "consecutive_failures": fails,
            "adaptive_delay_mult": min(4.0, max(1.5, float(d.get("adaptive_delay_mult", 1.0) or 1.0) * 1.5)),
        })
        d.pop("half_open_pid", None)
        d.pop("half_open_since", None)
        _save_locked(st)


def reset_circuit(domain: str) -> None:
    dom = extract_domain(domain)
    with _state_lock():
        st = _load_locked()
        if st.get("_corrupt"):
            st = {"domains": {}}
        d = st.setdefault("domains", {}).setdefault(dom, {})
        d.update({
            "state": "CLOSED",
            "manual_unlock_required": False,
            "blocked_until": "",
            "consecutive_failures": 0,
            "adaptive_delay_mult": 1.0,
            "reset_at": _now_utc().isoformat(timespec="seconds"),
        })
        d.pop("half_open_pid", None)
        d.pop("half_open_since", None)
        _save_locked(st)


def _live_chromium_using_profile(profile_dir: Path) -> bool:
    try:
        res = subprocess.run(["pgrep", "-f", str(profile_dir)], capture_output=True, text=True, timeout=3)
        my_pid = str(os.getpid())
        pids = [x.strip() for x in res.stdout.splitlines() if x.strip() and x.strip() != my_pid]
        return len(pids) > 0
    except Exception:
        return False


@contextlib.contextmanager
def browser_profile_lock(profile_dir: Path | str, clean_stale_singleton: bool = True) -> Iterator[Path]:
    """Exclusive cross-process flock for Chromium persistent user_data_dir + safe stale SingletonLock cleanup."""
    pdir = Path(profile_dir).expanduser().resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    lock_fp = LOCK_DIR / f"browser_profile_{pdir.name}.lock"
    with open(lock_fp, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if clean_stale_singleton:
                if _live_chromium_using_profile(pdir):
                    raise RuntimeError(f"PROFILE_IN_USE_BY_LIVE_CHROMIUM:{pdir}")
                for nm in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
                    sf = pdir / nm
                    if sf.exists() or sf.is_symlink():
                        try:
                            sf.unlink()
                        except OSError:
                            pass
            yield pdir
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


class SoftFuseTracker:
    """Buwen 2026-12-03 dual-fuse for soft rate limits (e.g., ZSXQ 1059 / Eastmoney 567): 2 consecutive OR 5 total -> trip."""

    def __init__(self, max_consecutive: int = 2, max_total: int = 5) -> None:
        self.max_consecutive = max_consecutive
        self.max_total = max_total
        self.consecutive = 0
        self.total = 0
        self.last_detail = ""

    def hit(self, detail: str = "") -> bool:
        self.consecutive += 1
        self.total += 1
        self.last_detail = detail
        return self.tripped

    def ok(self) -> None:
        self.consecutive = 0

    @property
    def tripped(self) -> bool:
        return self.consecutive >= self.max_consecutive or self.total >= self.max_total


class PaginationGuard:
    """Detect Crawlee/MediaCrawler pagination drift and HTTP 200 infinite loop traps."""

    def __init__(self, max_pages: int = 200, max_zero_new_pages: int = 2) -> None:
        self.max_pages = max_pages
        self.max_zero_new_pages = max_zero_new_pages
        self.seen: set[str] = set()
        self.pages = 0
        self.zero_new_streak = 0

    def record_page(self, item_ids: list[str]) -> tuple[bool, str, int]:
        self.pages += 1
        if self.pages > self.max_pages:
            return False, f"MAX_PAGES_REACHED({self.pages}>{self.max_pages})", 0
        if not item_ids:
            return False, "EMPTY_PAGE", 0
        new_cnt = 0
        for iid in item_ids:
            k = str(iid)
            if k not in self.seen:
                self.seen.add(k)
                new_cnt += 1
        if new_cnt == 0:
            self.zero_new_streak += 1
            if self.zero_new_streak >= self.max_zero_new_pages:
                return False, f"PAGINATION_LOOP_TRAP(overlap_streak={self.zero_new_streak})", 0
        else:
            self.zero_new_streak = 0
        return True, "OK", new_cnt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", default="")
    ap.add_argument("--domains", action="store_true")
    args = ap.parse_args()
    if args.reset:
        reset_circuit(args.reset)
        print(f"RESET OK: {args.reset}")
    if args.domains:
        print(json.dumps(DOMAIN_POLICIES, ensure_ascii=False, indent=2))
    else:
        with _state_lock():
            print(json.dumps(_load_locked(), ensure_ascii=False, indent=2))

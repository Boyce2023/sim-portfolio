#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""14-case edge-case test suite for crawler_guard_lib & crawler_http_client (100% isolated tmpdir, zero network hits)."""
from __future__ import annotations

import datetime as dt
import json
import multiprocessing
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crawler_guard_lib as cg
import crawler_http_client as chc
import crawler_policies as cp


def _mp_worker(state_s: str, lock_s: str, dom: str, n: int) -> None:
    cg.STATE_FP = Path(state_s)
    cg.LOCK_DIR = Path(lock_s)
    cg.STATE_LOCK_FP = cg.LOCK_DIR / "crawler_guard_state.lock"
    for _ in range(n):
        cg.record_requests(dom, 1)


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        cg.STATE_FP = tdir / "state.json"
        cg.LOCK_DIR = tdir / ".locks"
        cg.STATE_LOCK_FP = cg.LOCK_DIR / "crawler_guard_state.lock"

        # 1. Human-only permanent ban (Third Bridge)
        ok, rsn, bud = cg.guard_check("forum.thirdbridge.com")
        assert not ok and rsn.startswith("HUMAN_ONLY_FORBIDDEN") and bud == 0, (ok, rsn, bud)

        # 2. Fail-CLOSED on corrupted JSON + automatic backup
        cg.STATE_FP.write_text("{broken json...", encoding="utf-8")
        ok, rsn, _ = cg.guard_check("wx.zsxq.com")
        assert not ok and "CIRCUIT_OPEN_CORRUPT_STATE" in rsn, (ok, rsn)
        assert list(tdir.glob("crawler_guard_state.corrupt.*.json")), "missing corrupt backup"
        cg.STATE_FP.unlink()

        # 3. 4-class Taoguba error taxonomy (never conflate hard block with clickable CAPTCHA)
        assert cp.classify_tgb_block("https://www.tgb.cn/userAccessBlockError")[0] == "RATE_LIMIT_BLOCK"
        assert cp.classify_tgb_block("https://www.tgb.cn/generalUserCertPage")[0] == "INTERACTIVE_CAPTCHA"
        assert cp.classify_tgb_block("https://www.tgb.cn/user/login")[0] == "AUTH_EXPIRED"
        assert cp.classify_tgb_block("https://www.tgb.cn/a/abc", "<div id='first'>ok</div>", True) == ("", "")

        # 4. 3-state circuit breaker: CLOSED -> OPEN -> HALF_OPEN -> CLOSED (and probe failure doubles cooldown)
        cg.trip_circuit("wx.zsxq.com", "RATE_LIMIT_BLOCK", "test", manual_unlock=False, cooldown_hours=0.0001)
        st = json.loads(cg.STATE_FP.read_text())
        assert st["domains"]["wx.zsxq.com"]["state"] == "OPEN"
        # Backdate blocked_until so cooldown expired
        st["domains"]["wx.zsxq.com"]["blocked_until"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=5)).isoformat(timespec="seconds")
        cg.STATE_FP.write_text(json.dumps(st))
        ok, rsn, bud = cg.guard_check("wx.zsxq.com")
        assert ok and rsn == "HALF_OPEN_PROBE" and bud <= cg.HALF_OPEN_PROBE_BUDGET, (ok, rsn, bud)

        # 5. HALF_OPEN thundering herd block for different live PID + stale dead PID recovery
        st = json.loads(cg.STATE_FP.read_text())
        st["domains"]["wx.zsxq.com"]["half_open_pid"] = os.getppid()  # another live process
        cg.STATE_FP.write_text(json.dumps(st))
        ok2, rsn2, _ = cg.guard_check("wx.zsxq.com")
        assert not ok2 and "CIRCUIT_HALF_OPEN_PROBE_BUSY" in rsn2, (ok2, rsn2)
        st["domains"]["wx.zsxq.com"]["half_open_pid"] = 99999999  # dead PID
        cg.STATE_FP.write_text(json.dumps(st))
        ok3, rsn3, _ = cg.guard_check("wx.zsxq.com")
        assert ok3 and rsn3 == "HALF_OPEN_PROBE", (ok3, rsn3)
        cg.record_success("wx.zsxq.com")
        assert json.loads(cg.STATE_FP.read_text())["domains"]["wx.zsxq.com"]["state"] == "CLOSED"

        # 6. Manual unlock stays OPEN even after blocked_until passes
        cg.trip_circuit("www.tgb.cn", "RATE_LIMIT_BLOCK", "manual_test", manual_unlock=True, cooldown_hours=0)
        ok, rsn, _ = cg.guard_check("www.tgb.cn")
        assert not ok and "CIRCUIT_OPEN_MANUAL" in rsn, (ok, rsn)
        cg.reset_circuit("www.tgb.cn")
        assert cg.guard_check("www.tgb.cn")[0] is True

        # 7. Daily budget disabled across all domains (Buwen 2026-12-15) & telemetry counter rollover
        assert all(int(v.get("daily", 0)) == 0 for v in cp.DOMAIN_POLICIES.values() if not v.get("human_only"))
        assert int(cp.DEFAULT_POLICY.get("daily", 0)) == 0
        cg.record_requests("www.tgb.cn", 10000)
        ok, rsn, bud = cg.guard_check("www.tgb.cn")
        assert ok and rsn == "OK" and bud == int(cp.DOMAIN_POLICIES["www.tgb.cn"]["per_run"]), (ok, rsn, bud)
        st = json.loads(cg.STATE_FP.read_text())
        st["domains"]["www.tgb.cn"]["daily_date"] = "2020-01-01"
        cg.STATE_FP.write_text(json.dumps(st))
        cg.record_requests("www.tgb.cn", 1)
        assert json.loads(cg.STATE_FP.read_text())["domains"]["www.tgb.cn"]["daily_count"] == 1

        # 8. Retry-After parser edge cases
        assert cp.parse_retry_after("45") == 45.0
        assert cp.parse_retry_after("999999", max_sec=180.0) == 180.0
        assert cp.parse_retry_after("-5") == 0.0
        assert cp.parse_retry_after("1m0s") is None
        fut_http = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=30)).strftime("%a, %d %b %Y %H:%M:%S GMT")
        ra_dt = cp.parse_retry_after(fut_http)
        assert ra_dt is not None and 20.0 <= ra_dt <= 35.0, ra_dt

        # 9. SoftFuseTracker (Buwen Dec 3 dual fuse: 2 consecutive OR 5 total)
        sf = cg.SoftFuseTracker(2, 5)
        assert not sf.hit("a"); sf.ok(); assert not sf.hit("b"); sf.ok()
        assert not sf.hit("c"); sf.ok(); assert not sf.hit("d"); sf.ok()
        assert sf.hit("e")  # 5th total trips!
        sf2 = cg.SoftFuseTracker(2, 5)
        assert not sf2.hit("x"); assert sf2.hit("y")  # 2 consecutive trips!

        # 10. PaginationGuard loop-trap detection
        pg = cg.PaginationGuard(max_pages=10, max_zero_new_pages=2)
        assert pg.record_page(["1", "2"])[0] is True
        assert pg.record_page(["1", "2"])[0] is True  # streak=1
        ok_p, rsn_p, _ = pg.record_page(["1", "2"])   # streak=2 -> trap!
        assert not ok_p and "PAGINATION_LOOP_TRAP" in rsn_p, (ok_p, rsn_p)

        # 11. Multi-process atomic flock counter stress (4 processes x 15 increments = exact 60)
        cg.reset_circuit("xueqiu.com")
        procs = [multiprocessing.Process(target=_mp_worker, args=(str(cg.STATE_FP), str(cg.LOCK_DIR), "xueqiu.com", 15)) for _ in range(4)]
        for pr in procs: pr.start()
        for pr in procs: pr.join()
        assert json.loads(cg.STATE_FP.read_text())["domains"]["xueqiu.com"]["daily_count"] == 60

        # 12. Clock-skew resilience on wait_domain_pacing (future timestamp never deadlocks)
        st = json.loads(cg.STATE_FP.read_text())
        st["domains"]["qt.gtimg.cn"] = {"last_req_epoch": time.time() + 9999.0}
        cg.STATE_FP.write_text(json.dumps(st))
        t0 = time.monotonic()
        cg.wait_domain_pacing("qt.gtimg.cn", min_delay=0.05)
        assert (time.monotonic() - t0) < 1.0, "clock skew caused deadlock!"

        # 13. browser_profile_lock cleans stale SingletonLock safely
        pdir = tdir / "fake_profile"
        pdir.mkdir()
        (pdir / "SingletonLock").write_text("stale", encoding="utf-8")
        with cg.browser_profile_lock(pdir) as locked:
            assert not (locked / "SingletonLock").exists()

        # 14. GuardedHttpSession: HTTP 200 HTML soft-block + HTTP 429 zero-retry circuit trip + ISO-8859-1 UTF-8 fix
        def _mk_resp(status: int, content: bytes, ctype: str = "text/html", headers: dict | None = None):
            r = requests.Response()
            r.status_code = status
            r._content = content
            r.headers["Content-Type"] = ctype
            r.url = "https://datacenter-web.eastmoney.com/api/test"
            if headers: r.headers.update(headers)
            return r

        with patch.object(requests.Session, "request", return_value=_mk_resp(200, b"<html>blocked</html>")):
            with chc.GuardedHttpSession("datacenter-web.eastmoney.com") as s:
                try:
                    s.get("https://datacenter-web.eastmoney.com/api/test", expect_json=True, min_delay=0)
                    raise AssertionError("expected soft-block error")
                except chc.CrawlerBlockedError as e:
                    assert e.error_class == "RATE_LIMIT_BLOCK"
        cg.reset_circuit("datacenter-web.eastmoney.com")
        calls = {"n": 0}
        def _fake_429(*a, **kw):
            calls["n"] += 1
            return _mk_resp(429, b"too many", headers={"Retry-After": "60"})
        with patch.object(requests.Session, "request", side_effect=_fake_429):
            with chc.GuardedHttpSession("datacenter-web.eastmoney.com", max_retries=3) as s:
                try:
                    s.get("https://datacenter-web.eastmoney.com/api/test", min_delay=0)
                    raise AssertionError("expected 429 block")
                except chc.CrawlerBlockedError:
                    pass
        assert calls["n"] == 1, f"429 MUST NOT retry, got {calls['n']} calls"
        cg.reset_circuit("datacenter-web.eastmoney.com")
        with patch.object(requests.Session, "request", return_value=_mk_resp(200, "测试中文".encode("utf-8"), ctype="text/html")):
            with chc.GuardedHttpSession("datacenter-web.eastmoney.com") as s:
                resp = s.get("https://datacenter-web.eastmoney.com/api/test", min_delay=0)
                assert resp.text == "测试中文", resp.text

    print("ALL_14_EDGE_CASE_TESTS_PASSED=OK")


if __name__ == "__main__":
    run_all_tests()

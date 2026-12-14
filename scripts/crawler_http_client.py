#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Production guarded HTTP client: CircuitBreaker-outside-Retry, tuple timeout, CN direct, encoding fix, soft-block check."""
from __future__ import annotations

import http.client
import random
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from crawler_guard_lib import (
    SoftFuseTracker,
    guard_check,
    record_requests,
    record_success,
    trip_circuit,
    wait_domain_pacing,
)
from crawler_policies import (
    CHROME_UA,
    SEC_EDGAR_UA,
    classify_response_block,
    extract_domain,
    get_policy,
    is_cn_direct_domain,
    parse_retry_after,
)

TRANSIENT_HTTP_CODES = frozenset({500, 502, 503, 504})
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class CrawlerBlockedError(RuntimeError):
    """Raised when circuit breaker is open, domain is human-only, or upstream returned a block/captcha/auth error."""

    def __init__(self, error_class: str, detail: str, status_code: int = 0) -> None:
        super().__init__(f"{error_class}:{detail}")
        self.error_class = error_class
        self.detail = detail
        self.status_code = status_code


class GuardedHttpSession:
    """Context-managed requests.Session with zero socket leaks, CN proxy bypass, tuple timeouts, and guard integration."""

    def __init__(
        self,
        domain: str = "",
        timeout: tuple[float, float] = (6.0, 18.0),
        max_retries: int = 2,
        pool_maxsize: int = 4,
        default_headers: dict[str, str] | None = None,
        force_encoding: str | None = None,
    ) -> None:
        self.domain = extract_domain(domain)
        self.timeout = timeout
        self.max_retries = max(0, min(int(max_retries), 3))
        self.force_encoding = force_encoding
        self.soft_fuse = SoftFuseTracker(max_consecutive=2, max_total=5)
        self._sess = requests.Session()
        if self.domain and is_cn_direct_domain(self.domain):
            self._sess.trust_env = False
            self._sess.proxies = {"http": None, "https": None}
        # Disable urllib3 implicit retries so CircuitBreaker ALWAYS sits outside Retry
        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize, max_retries=0)
        self._sess.mount("https://", adapter)
        self._sess.mount("http://", adapter)
        ua = SEC_EDGAR_UA if self.domain.endswith("sec.gov") else CHROME_UA
        self._sess.headers.update({"User-Agent": ua, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
        if default_headers:
            self._sess.headers.update(default_headers)

    def __enter__(self) -> "GuardedHttpSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._sess.close()
        except Exception:
            pass

    def _fix_encoding(self, resp: requests.Response) -> None:
        if self.force_encoding:
            resp.encoding = self.force_encoding
            return
        # Fix RFC 7231 ISO-8859-1 fallback trap on UTF-8 Chinese web pages
        enc = (resp.encoding or "").lower()
        if not enc or enc in ("iso-8859-1", "latin-1", "latin1"):
            resp.encoding = "utf-8"

    def request(
        self,
        method: str,
        url: str,
        *,
        expect_json: bool = False,
        idempotent: bool | None = None,
        timeout: tuple[float, float] | float | None = None,
        min_delay: float | None = None,
        **kwargs: Any,
    ) -> requests.Response:
        dom = extract_domain(url) or self.domain
        allowed, reason, _ = guard_check(dom, planned_reqs=1)
        if not allowed:
            raise CrawlerBlockedError("CIRCUIT_OR_BUDGET", reason)

        meth = method.upper()
        can_retry = (meth in IDEMPOTENT_METHODS) if idempotent is None else bool(idempotent)
        retries = self.max_retries if can_retry else 0
        eff_timeout = self.timeout if timeout is None else (
            (min(6.0, float(timeout)), float(timeout)) if isinstance(timeout, (int, float)) else timeout
        )
        if is_cn_direct_domain(dom):
            kwargs.setdefault("proxies", {"http": None, "https": None})
        hdrs = dict(kwargs.get("headers") or {})
        low_h = {k.lower() for k in hdrs}
        if dom.endswith("sec.gov") and "user-agent" not in low_h:
            hdrs["User-Agent"] = SEC_EDGAR_UA
        if dom == "hq.sinajs.cn" and "referer" not in low_h:
            hdrs["Referer"] = "https://finance.sina.com.cn/"
        elif "eastmoney.com" in dom and "referer" not in low_h and "referer" not in {k.lower() for k in self._sess.headers}:
            hdrs["Referer"] = "https://data.eastmoney.com/"
        if hdrs:
            kwargs["headers"] = hdrs
        kwargs.pop("verify", None)  # Never allow verify=False TLS bypass

        reqs_sent = 0
        last_exc: Exception | None = None
        try:
            for attempt in range(retries + 1):
                wait_domain_pacing(dom, min_delay=min_delay)
                t0 = time.monotonic()
                reqs_sent += 1
                try:
                    resp = self._sess.request(meth, url, timeout=eff_timeout, **kwargs)
                    latency = time.monotonic() - t0
                except (
                    requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    http.client.IncompleteRead,
                    http.client.RemoteDisconnected,
                ) as exc:
                    last_exc = exc
                    if attempt >= retries:
                        raise
                    backoff = (1.0 * (2 ** attempt)) + random.uniform(0.2, 0.9)
                    time.sleep(min(backoff, 20.0))
                    continue

                ctype = (resp.headers.get("Content-Type") or "").lower()
                is_binary = ctype.startswith(("image/", "audio/", "video/", "application/pdf", "application/octet-stream"))
                if not is_binary and not kwargs.get("stream"):
                    self._fix_encoding(resp)
                    head = resp.text[:3000]
                else:
                    head = ""
                err_cls, detail = classify_response_block(dom, resp.status_code, resp.url, head, expect_json=expect_json)
                if err_cls == "SOFT_RATE_LIMIT":
                    ra = parse_retry_after(resp.headers.get("Retry-After"))
                    code = resp.status_code
                    resp.close()
                    is_em_waf = (code == 567) or ("HTTP_567" in detail)
                    tripped = self.soft_fuse.hit(detail)
                    fuse_trip = tripped if is_em_waf else (self.soft_fuse.total >= self.soft_fuse.max_total)
                    if attempt < retries and not fuse_trip:
                        if is_em_waf:
                            wait_s = ra if ra is not None else random.uniform(2.5, 4.5)
                        else:
                            exp_backoff = 1.5 * (2 ** attempt)
                            base_wait = max(ra, exp_backoff) if ra is not None else exp_backoff
                            wait_s = min(base_wait + random.uniform(0.3, 1.2), 30.0)
                        time.sleep(wait_s)
                        continue
                    if fuse_trip or (not is_em_waf and (retries > 0 or self.soft_fuse.tripped)):
                        trip_circuit(
                            dom,
                            "RATE_LIMIT_BLOCK",
                            f"soft_fuse({self.soft_fuse.total}):{detail}",
                            manual_unlock=False,
                            retry_after_sec=ra,
                        )
                        raise CrawlerBlockedError("RATE_LIMIT_BLOCK", detail, code)
                    raise CrawlerBlockedError("SOFT_RATE_LIMIT", detail, code)
                if err_cls:
                    ra = parse_retry_after(resp.headers.get("Retry-After"))
                    resp.close()
                    trip_circuit(dom, err_cls, detail, retry_after_sec=ra)
                    raise CrawlerBlockedError(err_cls, detail, resp.status_code)

                if resp.status_code in TRANSIENT_HTTP_CODES:
                    ra = parse_retry_after(resp.headers.get("Retry-After"))
                    code = resp.status_code
                    resp.close()
                    if attempt < retries:
                        backoff = ra if ra is not None else ((1.0 * (2 ** attempt)) + random.uniform(0.3, 1.0))
                        time.sleep(min(backoff, 30.0))
                        continue
                    raise requests.exceptions.HTTPError(f"HTTP_{code}:{url}")

                self.soft_fuse.ok()
                record_success(dom, latency_sec=latency)
                return resp
            if last_exc:
                raise last_exc
            raise RuntimeError(f"Unreachable HTTP state: {url}")
        finally:
            if reqs_sent > 0:
                record_requests(dom, reqs_sent)

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        return self.request("POST", url, **kwargs)


def guarded_get_json(url: str, *, params: dict | None = None, headers: dict | None = None, timeout: tuple[float, float] = (6.0, 18.0)) -> Any:
    with GuardedHttpSession(domain=extract_domain(url), timeout=timeout, default_headers=headers) as sess:
        resp = sess.get(url, params=params, expect_json=True)
        resp.raise_for_status()
        return resp.json()

"""Proxy-free threaded HTTP pool with polite rate limiting, backoff, and RSS monitoring."""
from __future__ import annotations
import os
import random
import resource
import sys
import threading
import time
import requests
from requests.adapters import HTTPAdapter

for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)

_TLS = threading.local()
_DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Referer": "https://data.eastmoney.com/",
    "Accept": "application/json, text/plain, */*",
    "Connection": "keep-alive",
}


class RateLimiter:
    """Thread-safe minimum-interval rate limiter."""
    def __init__(self, min_interval_sec: float = 0.0) -> None:
        self.min_interval = min_interval_sec
        self._lock = threading.Lock()
        self._next_ts = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                delay = self._next_ts - now
                self._next_ts += self.min_interval
            else:
                delay = 0.0
                self._next_ts = now + self.min_interval
        if delay > 0:
            time.sleep(delay)


def get_session() -> requests.Session:
    """Return a thread-local requests.Session with trust_env=False and connection pooling."""
    sess = getattr(_TLS, "sess", None)
    if sess is None:
        sess = requests.Session()
        sess.trust_env = False
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update(_DEFAULT_HEADERS)
        _TLS.sess = sess
    return sess


def fetch_json(
    url: str,
    params: dict | None = None,
    timeout: float = 20.0,
    max_retries: int = 5,
    limiter: RateLimiter | None = None,
) -> dict:
    """Fetch JSON with polite pacing and exponential backoff; stop immediately on WAF 567/403."""
    last_err = None
    for attempt in range(max_retries):
        if limiter is not None:
            limiter.wait()
        try:
            resp = get_session().get(url, params=params, timeout=timeout)
            if resp.status_code in (403, 567):
                raise PermissionError(f"Blocked by remote policy HTTP {resp.status_code} on {url}")
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.json()
        except PermissionError:
            raise
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                sleep_s = min(12.0, (0.6 * (2 ** attempt)) + random.uniform(0.05, 0.35))
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed after {max_retries} retries: {url} params={params} err={last_err}")


def get_rss_mb() -> float:
    """Return peak process RSS in MiB (macOS ru_maxrss is bytes, Linux is KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0

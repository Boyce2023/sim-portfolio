#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Empirical per-domain crawler policies, block classifiers, and Retry-After parser."""
from __future__ import annotations

import datetime as dt
import email.utils
from typing import Any
from urllib.parse import urlparse

CHROME_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
)
SEC_EDGAR_UA = "BuwenResearch/1.0 (contact@buwenresearch.local)"

CN_DIRECT_SUFFIXES = (
    "eastmoney.com", "dfcfw.com", "tgb.cn", "taoguba.com.cn", "zsxq.com",
    "xueqiu.com", "cninfo.com.cn", "10jqka.com.cn", "gtimg.cn", "sina.com.cn",
    "sina.cn", "sinajs.cn", "kaipanla.com", "longhuvip.com", "feishu.cn",
    "wallstcn.com", "wallstreetcn.com", "gelonghui.com", "cls.cn",
    "sse.com.cn", "szse.cn", "cnindex.com.cn", "cctv.com",
)

# Empirically verified per-domain crawler rules (conservative budgets + polite pacing)
DOMAIN_POLICIES: dict[str, dict[str, Any]] = {
    "www.tgb.cn": {"daily": 100, "per_run": 38, "cooldown_hours": 24, "min_delay": 2.4, "max_workers": 1, "manual_on_block": True},
    "image.tgb.cn": {"daily": 120, "per_run": 40, "cooldown_hours": 6, "min_delay": 0.7, "max_workers": 1},
    "wx.zsxq.com": {"daily": 250, "per_run": 120, "cooldown_hours": 2, "min_delay": 0.75, "max_workers": 1},
    "api.zsxq.com": {"daily": 250, "per_run": 120, "cooldown_hours": 2, "min_delay": 0.75, "max_workers": 1},
    "images.zsxq.com": {"daily": 400, "per_run": 150, "cooldown_hours": 2, "min_delay": 0.45, "max_workers": 2},
    "xueqiu.com": {"daily": 120, "per_run": 50, "cooldown_hours": 4, "min_delay": 1.5, "max_workers": 1},
    "stock.xueqiu.com": {"daily": 120, "per_run": 50, "cooldown_hours": 4, "min_delay": 1.5, "max_workers": 1},
    "guba.eastmoney.com": {"daily": 300, "per_run": 100, "cooldown_hours": 3, "min_delay": 0.8, "max_workers": 1},
    "datacenter-web.eastmoney.com": {"daily": 2000, "per_run": 400, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 3},
    "push2delay.eastmoney.com": {"daily": 2500, "per_run": 500, "cooldown_hours": 1, "min_delay": 0.12, "max_workers": 3},
    "np-anotice-stock.eastmoney.com": {"daily": 2000, "per_run": 400, "cooldown_hours": 1, "min_delay": 0.30, "max_workers": 2},
    "reportapi.eastmoney.com": {"daily": 1200, "per_run": 300, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 2},
    "emappdata.eastmoney.com": {"daily": 300, "per_run": 60, "cooldown_hours": 2, "min_delay": 0.50, "max_workers": 1},
    "www.cninfo.com.cn": {"daily": 1500, "per_run": 300, "cooldown_hours": 2, "min_delay": 0.50, "max_workers": 2},
    "data.10jqka.com.cn": {"daily": 300, "per_run": 80, "cooldown_hours": 3, "min_delay": 1.0, "max_workers": 1},
    "web.ifzq.gtimg.cn": {"daily": 3000, "per_run": 600, "cooldown_hours": 1, "min_delay": 0.20, "max_workers": 3},
    "qt.gtimg.cn": {"daily": 6000, "per_run": 1200, "cooldown_hours": 1, "min_delay": 0.08, "max_workers": 4},
    "hq.sinajs.cn": {"daily": 4000, "per_run": 800, "cooldown_hours": 1, "min_delay": 0.15, "max_workers": 3},
    "quotes.sina.cn": {"daily": 3000, "per_run": 600, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 3},
    "zhibo.sina.com.cn": {"daily": 2000, "per_run": 400, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 2},
    "data.sec.gov": {"daily": 5000, "per_run": 800, "cooldown_hours": 1, "min_delay": 0.22, "max_workers": 3},
    "www.sec.gov": {"daily": 3000, "per_run": 500, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 3},
    "query1.finance.yahoo.com": {"daily": 1500, "per_run": 300, "cooldown_hours": 2, "min_delay": 0.40, "max_workers": 3},
    "query2.finance.yahoo.com": {"daily": 1500, "per_run": 300, "cooldown_hours": 2, "min_delay": 0.40, "max_workers": 3},
    "api.nasdaq.com": {"daily": 500, "per_run": 120, "cooldown_hours": 2, "min_delay": 0.60, "max_workers": 2},
    "gamma-api.polymarket.com": {"daily": 2000, "per_run": 80, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 2},
    "clob.polymarket.com": {"daily": 2000, "per_run": 80, "cooldown_hours": 1, "min_delay": 0.25, "max_workers": 2},
    "marquee.gs.com": {"daily": 40, "per_run": 15, "cooldown_hours": 12, "min_delay": 3.0, "max_workers": 1, "manual_on_block": True},
    "x.com": {"daily": 15, "per_run": 8, "cooldown_hours": 12, "min_delay": 4.0, "max_workers": 1, "manual_on_block": True},
    # Permanently human-only portals (Buwen 2026-11-18 hard rule)
    "forum.thirdbridge.com": {"human_only": True, "reason": "Buwen 2026-11-18 permanent ban: AWS WAF + FullStory + weekly cap"},
    "www.thirdbridge.com": {"human_only": True, "reason": "Buwen 2026-11-18 permanent ban: human download only"},
}

DEFAULT_POLICY: dict[str, Any] = {"daily": 200, "per_run": 80, "cooldown_hours": 4, "min_delay": 0.5, "max_workers": 2}


def extract_domain(url_or_domain: str) -> str:
    s = str(url_or_domain or "").strip().lower()
    if not s:
        return ""
    if "://" in s:
        return (urlparse(s).hostname or "").lower()
    return s.split("/")[0].split(":")[0]


def is_cn_direct_domain(url_or_domain: str) -> bool:
    h = extract_domain(url_or_domain)
    return bool(h) and any(h == suf or h.endswith("." + suf) for suf in CN_DIRECT_SUFFIXES)


def get_policy(url_or_domain: str) -> dict[str, Any]:
    h = extract_domain(url_or_domain)
    if h in DOMAIN_POLICIES:
        return dict(DOMAIN_POLICIES[h])
    for k, v in DOMAIN_POLICIES.items():
        if h.endswith("." + k):
            return dict(v)
    return dict(DEFAULT_POLICY)


def parse_retry_after(header_value: str | None, max_sec: float = 180.0) -> float | None:
    """Parse RFC 7231 Retry-After (integer seconds or UTC HTTP-date); ignore malformed values safely."""
    if header_value is None:
        return None
    raw = str(header_value).strip()
    if not raw:
        return None
    try:
        secs = float(int(raw)) if raw.isdigit() else float(raw)
        if secs < 0:
            return 0.0
        return min(secs, max_sec)
    except ValueError:
        pass
    try:
        parsed = email.utils.parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        delta = (parsed - dt.datetime.now(dt.timezone.utc)).total_seconds()
        return max(0.0, min(delta, max_sec))
    except Exception:
        return None


def classify_tgb_block(url: str = "", html: str = "", has_content: bool = False) -> tuple[str, str]:
    """Classify Taoguba block strictly into 4 classes; never conflate hard rate-limit with clickable CAPTCHA."""
    u, h = str(url or ""), str(html or "")
    if "userAccessBlockError" in u or "userAccessBlockError" in h or "访问过于频繁" in h:
        return "RATE_LIMIT_BLOCK", u or "userAccessBlockError"
    if "generalUserCertPage" in u or (not has_content and "AliyunCaptcha" in h):
        return "INTERACTIVE_CAPTCHA", u or "AliyunCaptcha"
    if "/login" in u or "user/login" in u:
        return "AUTH_EXPIRED", u or "login_redirect"
    return "", ""


CAPTCHA_HTML_SIGNATURES = (
    "aliyuncaptcha", "geetest", "cf-challenge", "challenge-platform",
    "hcaptcha", "recaptcha", "g-recaptcha", "turnstile", "captcha-delivery",
)
WAF_HARD_BLOCK_SIGNATURES = (
    "attention required! | cloudflare", "cloudflare ray id",
    "sorry, you have been blocked", "you are being rate limited",
    "error 1015", "error 1020", "awswaf", "aws-waf",
    "px-captcha", "perimeterx", "datadome",
    "request unsuccessful. incapsula", "_incapsula_resource",
    "sucuri website firewall", "useraccessblockerror",
)
CN_HARD_BLOCK_SIGNATURES = (
    "访问过于频繁", "请求过于频繁", "您的访问异常", "触发风控", "安全验证",
)


def classify_response_block(domain: str, status_code: int, url: str = "", body_head: str = "", expect_json: bool = False) -> tuple[str, str]:
    """Generic response block/soft-block classifier (status + HTTP 200 HTML/WAF soft-block detection)."""
    dom = extract_domain(domain or url)
    u, head = str(url or ""), str(body_head or "")[:3000]
    head_low = head.lower()
    if status_code == 401:
        return "AUTH_EXPIRED", f"HTTP_401:{dom}"
    if "tgb.cn" in dom:
        c, d = classify_tgb_block(u, head, has_content=False)
        if c:
            return c, d
    if "zsxq.com" in dom and ("/login" in u or "扫码登录" in head):
        return "AUTH_EXPIRED", f"zsxq_login:{u}"
    if any(k in head_low for k in CAPTCHA_HTML_SIGNATURES):
        return "INTERACTIVE_CAPTCHA", f"captcha_html:{dom}"
    if any(k in head for k in CN_HARD_BLOCK_SIGNATURES):
        return "RATE_LIMIT_BLOCK", f"soft_block_cn:{dom}"
    if any(k in head_low for k in WAF_HARD_BLOCK_SIGNATURES):
        return "RATE_LIMIT_BLOCK", f"waf_hard_block:{dom}"
    if status_code == 567 and "eastmoney" in dom:
        return "SOFT_RATE_LIMIT", f"HTTP_567_EM_WAF:{dom}"
    if status_code in (429, 403):
        cfg = get_policy(dom)
        if is_cn_direct_domain(dom) or cfg.get("manual_on_block") or cfg.get("human_only"):
            return "RATE_LIMIT_BLOCK", f"HTTP_{status_code}:{dom}"
        return "SOFT_RATE_LIMIT", f"HTTP_{status_code}:{dom}"
    if expect_json and status_code == 200:
        stripped = head.lstrip()
        if stripped.startswith(("<!doctype", "<html", "<HTML", "<?xml")):
            return "RATE_LIMIT_BLOCK", f"http200_html_for_json:{dom}"
    return "", ""

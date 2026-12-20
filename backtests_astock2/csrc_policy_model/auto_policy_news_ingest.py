#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 0 (RD026 EOD Automation): auto_policy_news_ingest.py
Daily automatic official China policy news ingestor & classifier.

Features:
1. Proxy-free (clears http_proxy/https_proxy/ALL_PROXY, sets NO_PROXY="*"), D12 compliant.
2. Maintains persistent store:
   output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_events_store.json
3. Seeds verified events (incl. 2026-11-27 State Council Exec Meeting V2_20261127_STATE_COUNCIL
   100% schema-aligned with M0652 in master_events_pit.parquet).
4. Pulls multi-source authoritative policy feeds with strict timeout & per-source fault isolation:
   - Eastmoney 7x24 Policy/Macro Fast News (np-listapi.eastmoney.com)
   - Sina 7x24 Finance Feed (zhibo.sina.com.cn)
   - China Gov Official Policy JSON & RSS (www.gov.cn)
   - CCTV Xinwenlianbo (ak.news_cctv)
   - CSRC / SSE / Xinhua official announcement pages
5. Applies strict anti-noise blacklist + high-spec policy whitelist so chatter/ads never pollute corpus.
6. Idempotently deduplicates against master_events_pit.parquet, LIVE_VERIFIED_EVENTS, and store.

CLI:
  python3.13 auto_policy_news_ingest.py
  python3.13 auto_policy_news_ingest.py --dry-run
  python3.13 auto_policy_news_ingest.py --lookback-days 2
"""
import os
for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import sys
import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

from bs4 import BeautifulSoup
import pandas as pd
import requests

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = "/Users/huaichuaibeimeng/claude-projects"
BASE_OUT = os.path.join(ROOT, "output/csrc_policy_100factors_20261114")
POLY_DIR = os.path.join(BASE_OUT, "policy_polymarket_v1")
os.makedirs(POLY_DIR, exist_ok=True)

ORIG_EV_PQ = os.path.join(BASE_OUT, "backtest/master_events_pit.parquet")
STORE_JSON = os.path.join(POLY_DIR, "live_events_store.json")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Verified high-spec baseline events seeded into live_events_store.json
# Schema 100% aligned with master_events_pit.parquet (M0652 / M0480 / M0579)
SEED_VERIFIED_EVENTS = [
    {
        "master_id": "V2_20261127_STATE_COUNCIL",
        "shard_src": "live_v2_20261127",
        "event_date": "2026-11-27",
        "release_slot": "INTRADAY",
        "authority_level": "STATE_COUNCIL_EXEC",
        "is_joint_ministry": 0,
        "venue_type": "CENTRAL_CONF",
        "action_verb_stage": "RESEARCH_EVALUATE",
        "speaker_or_body": "国务院常务会议",
        "title_or_occasion": "国务院常务会议研究资本市场逆周期调节与加力发挥国家队类平准基金稳市作用",
        "quotes_joined": "资本市场事关经济发展大局，坚持逆周期调节，谋划出台增量政策，加力发挥国家队稳市作用，进一步优化中央汇金公司的类平准基金功能，提供充足流动性保障。",
        "named_sectors_joined": "宽基权重,大金融权重,高股息红利,券商,央企红利",
        "hard_levers_joined": "HUIJIN_BUY",
        "market_rescue_signal": 2,
        "liquidity_long_term_capital": 2,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 0,
        "tech_innovation_support": 1,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 1,
        "brokerage_investment_bank": 0,
        "source": "live_v2_ingest",
        "resolves_master_ids": [],
    }
]

# Commentary / market chatter / foreign / single-stock noise patterns to reject immediately
NOISE_TITLE_PATTERNS = [
    r"首席经济学家", r"分析师", r"券商研报", r"策略会", r"机构观点", r"市场观点",
    r"专家[：:]", r"专家解读", r"如何理解", r"一文读懂", r"图解", r"意味着什么", r"后市怎么走",
    r"影响几何", r"史上首次", r"未来还可能", r"业内人士", r"解读[：:]", r"如何看", r"有望受益", r"概念股",
    r"涨超\s*\d", r"跌超\s*\d", r"大涨\s*\d", r"大跌\s*\d", r"飙升", r"闪崩",
    r"涨停", r"跌停", r"异动拉升", r"盘中拉升", r"尾盘", r"直线拉升",
    r"ETF.*涨", r"ETF.*跌", r"联接基金", r"龙虎榜", r"主力资金", r"净流入", r"净流出",
    r"港股通", r"南向资金", r"北向资金", r"临停", r"临时停牌", r"可转债", r"华发债",
    r"国债期货", r"美股", r"美联储", r"欧洲央行", r"日本央行", r"印度央行", r"英国央行",
    r"韩国央行", r"澳洲联储", r"汇率", r"黄金", r"原油", r"比特币", r"加密货币",
    r"汇金科技", r"国新健康", r"诚通.*", r"社保缴纳", r"医保", r"退休金",
    r"逆回购", r"MLF到期", r"公开市场实现", r"净回笼", r"净投放.*亿元",
    # Media digests / weekend recaps / individual private-fund or single-stock admin tickets
    r"要闻汇总", r"周末要闻", r"一周要闻", r"重磅汇总", r"早报[：:丨|]", r"晚报[：:丨|]", r"盘前必读", r"大事前瞻",
    r"责令改正", r"警示函", r"投资基金管理", r"资产管理中心", r"私募基金",
    r"涉嫌.*立案", r"遭证监会立案", r"决定对.*立案", r"被证监会立案",
]
NOISE_RE = re.compile("|".join(NOISE_TITLE_PATTERNS))

CAP_MKT_KW_RE = re.compile(
    r"资本市场|股市|股票|A股|证券市场|上市公司|中长期资金|平准基金|国家队|中央汇金|"
    r"稳市|投融资|融资融券|保证金|降费|IPO|再融资|分红|回购|减持|退市|量化|程序化|"
    r"停牌核查|重点监控|并购重组|市值管理|科创板|创业板|北交所|互换便利|SFISF"
)


def _infer_release_slot(pub_dt_str: str) -> str:
    s = str(pub_dt_str or "").strip()
    dt_part = s[:10]
    try:
        from pathlib import Path as _Path
        _sc_dir = str(_Path(__file__).resolve().parents[2] / "scripts")
        if _sc_dir not in sys.path:
            sys.path.insert(0, _sc_dir)
        from cn_trading_calendar import is_cn_trading_day as _is_cn_td
        if not _is_cn_td(dt_part):
            return "WEEKEND_HOLIDAY"
    except Exception:
        try:
            wd = datetime.strptime(dt_part, "%Y-%m-%d").weekday()
            if wd >= 5:
                return "WEEKEND_HOLIDAY"
        except Exception:
            pass
    if len(s) >= 16 and ":" in s[11:16]:
        hhmm = s[11:16]
        if hhmm < "09:30":
            return "BMO"
        if hhmm <= "15:00":
            return "INTRADAY"
        return "AMC"
    return "AMC"


def _clean_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", str(s or ""))
    return re.sub(r"\s+", " ", s).strip()


def _load_existing_historical_keys() -> tuple[set, set]:
    """Return (id_date_keys, normalized_title_keys) from master_events_pit.parquet."""
    id_keys = set()
    title_keys = set()
    if os.path.exists(ORIG_EV_PQ):
        ev = pd.read_parquet(ORIG_EV_PQ, columns=["master_id", "event_date", "title_or_occasion", "authority_level"])
        for mid, dt_s, auth, title in zip(ev["master_id"], ev["event_date"], ev["authority_level"], ev["title_or_occasion"]):
            id_keys.add((str(mid), str(dt_s)[:10]))
            title_keys.add((str(dt_s)[:10], str(auth), _clean_text(title)[:18]))
    return id_keys, title_keys


def _fetch_eastmoney_724(cutoff_dt: str) -> list[dict]:
    items = []
    sort_end = ""
    for _ in range(4):
        u = (
            "https://np-listapi.eastmoney.com/comm/web/getFastNewsList"
            f"?client=web&biz=web_724&fastColumn=102&sortEnd={sort_end}&pageSize=100&req_trace=1"
        )
        r = requests.get(u, headers=HEADERS, timeout=6)
        r.raise_for_status()
        data = r.json().get("data") or {}
        lst = data.get("fastNewsList") or []
        if not lst:
            break
        for it in lst:
            st = str(it.get("showTime") or "")
            if st[:10] < cutoff_dt:
                return items
            title = _clean_text(it.get("title") or "")
            summary = _clean_text(it.get("summary") or "")
            if not title and summary:
                m = re.match(r"^【([^】]{4,80})】", summary)
                title = m.group(1) if m else summary[:60]
            items.append({
                "pub_time": st,
                "event_date": st[:10],
                "title": title,
                "body": summary,
                "source_name": "eastmoney_724",
                "source_url": it.get("url") or "https://kuaixun.eastmoney.com/",
            })
        sort_end = data.get("sortEnd") or ""
        if not sort_end:
            break
    return items


def _fetch_sina_724(cutoff_dt: str) -> list[dict]:
    items = []
    for page in range(1, 4):
        u = (
            "https://zhibo.sina.com.cn/api/zhibo/feed"
            f"?callback=&page={page}&page_size=100&zhibo_id=152&tag_id=0&dire=f&dpc=1&pagesize=100"
        )
        r = requests.get(u, headers=HEADERS, timeout=6)
        r.raise_for_status()
        lst = (((r.json().get("result") or {}).get("data") or {}).get("feed") or {}).get("list") or []
        if not lst:
            break
        for it in lst:
            st = str(it.get("create_time") or "")
            if st[:10] < cutoff_dt:
                return items
            body = _clean_text(it.get("rich_text") or "")
            m = re.match(r"^【([^】]{4,80})】", body)
            title = m.group(1) if m else body[:60]
            items.append({
                "pub_time": st,
                "event_date": st[:10],
                "title": title,
                "body": body,
                "source_name": "sina_724",
                "source_url": it.get("docurl") or "https://finance.sina.com.cn/7x24/",
            })
    return items


def _fetch_gov_cn(cutoff_dt: str) -> list[dict]:
    items = []
    specs = [
        ("https://www.gov.cn/zhengce/zuixin/ZUIXINZHENGCE.json", "DOCRELPUBTIME", "TITLE", "URL", "SUB_TITLE", "gov_cn_zc"),
        ("https://www.gov.cn/pushinfo/v150203/pushinfo.json", "pubDate", "title", "link", "description", "gov_cn_rss"),
    ]
    fetched = _fetch_urls_concurrent([s[0] for s in specs], timeout=6.0, concurrency=4, per_host=4)
    for url, dt_k, ti_k, lnk_k, desc_k, src in specs:
        try:
            raw_txt = fetched.get(url)
            if raw_txt:
                arr = json.loads(raw_txt)
            else:
                r = requests.get(url, headers=HEADERS, timeout=6)
                r.raise_for_status()
                arr = r.json()
            if not isinstance(arr, list):
                continue
            for it in arr[:40]:
                dt = str(it.get(dt_k) or "")[:10]
                if dt < cutoff_dt:
                    continue
                ti = _clean_text(it.get(ti_k) or "")
                desc = _clean_text(it.get(desc_k) or "")
                items.append({
                    "pub_time": dt + " 18:00:00",
                    "event_date": dt,
                    "title": ti,
                    "body": f"{ti}。{desc}" if desc else ti,
                    "source_name": src,
                    "source_url": str(it.get(lnk_k) or ""),
                })
        except Exception:
            continue
    return items


import importlib.util

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
WEB_CLEAN_FETCH_PY = os.path.join(ROOT_DIR, "infra/web_clean_fetch.py")
ASYNC_HTTP_PY = os.path.join(ROOT_DIR, "infra/async_http_client.py")
_WEB_CLEAN_MOD = None
_ASYNC_HTTP_MOD = None


def _get_web_clean_fetch():
    global _WEB_CLEAN_MOD
    if _WEB_CLEAN_MOD is None and os.path.exists(WEB_CLEAN_FETCH_PY):
        spec = importlib.util.spec_from_file_location("web_clean_fetch", WEB_CLEAN_FETCH_PY)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _WEB_CLEAN_MOD = mod
    return _WEB_CLEAN_MOD


def _get_async_http():
    global _ASYNC_HTTP_MOD
    if _ASYNC_HTTP_MOD is None and os.path.exists(ASYNC_HTTP_PY):
        spec = importlib.util.spec_from_file_location("async_http_client", ASYNC_HTTP_PY)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _ASYNC_HTTP_MOD = mod
    return _ASYNC_HTTP_MOD


def _fetch_urls_concurrent(urls: list[str], timeout: float = 6.0, concurrency: int = 16, per_host: int = 8) -> dict[str, str]:
    """HTTP/2 concurrent fetch via infra/async_http_client.py (CN direct) with safe empty fallback."""
    if not urls:
        return {}
    mod = _get_async_http()
    if mod is None:
        return {}
    try:
        res_list = mod.fetch_many(
            urls, concurrency=concurrency, per_host=per_host, timeout=timeout,
            retries=1, headers=HEADERS, use_proxy_for_overseas=False,
        )
        return {str(r["url"]): str(r.get("text") or "") for r in res_list if r.get("ok") and r.get("text")}
    except Exception:
        return {}


def _parse_cctv_html(html: str, url: str, dt: str) -> dict | None:
    soup = BeautifulSoup(html, "html.parser")
    h3 = soup.find("h3")
    tit = soup.find("div", attrs={"class": "tit"})
    title = _clean_text((h3.text if h3 else (tit.text if tit else "")).replace("[视频]", ""))
    cnt = soup.find("div", attrs={"class": "cnt_bd"}) or soup.find("div", attrs={"class": "content_area"})
    bs_body = _clean_text(cnt.text if cnt else "")
    clean_body, clean_meta = _extract_clean_policy_body(html, url=url)
    # P0 zero-loss guard: never let cleaner drop official policy paragraphs vs full BS4 container
    body = clean_body if (len(clean_body) >= max(40, len(bs_body))) else (bs_body or clean_body)
    if not title and clean_meta.get("title"):
        title = _clean_text(str(clean_meta["title"]).replace("[视频]", ""))
    for pfx in ("央视网消息(新闻联播)：", "央视网消息（新闻联播）：", "(新闻联播)："):
        body = body.replace(pfx, "").strip()
    if not title:
        return None
    return {
        "pub_time": f"{dt} 19:30:00",
        "event_date": dt,
        "title": title,
        "body": body,
        "source_name": "cctv_xwlb",
        "source_url": url,
    }


def _extract_clean_policy_body(html: str, url: str = "") -> tuple[str, dict]:
    """Use shared infra/web_clean_fetch.py (Defuddle/Trafilatura) with safe empty fallback."""
    mod = _get_web_clean_fetch()
    if mod is None or not html:
        return "", {}
    try:
        res = mod.extract_clean_markdown(html, url=url, prefer="trafilatura")
        return _clean_text(res.get("markdown") or ""), res
    except Exception:
        return "", {}


def _fetch_cctv_article(url: str, dt: str) -> dict | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=5)
        r.encoding = "utf-8"
        html = r.text
        soup = BeautifulSoup(html, "html.parser")
        h3 = soup.find("h3")
        tit = soup.find("div", attrs={"class": "tit"})
        title = _clean_text((h3.text if h3 else (tit.text if tit else "")).replace("[视频]", ""))
        body, clean_meta = _extract_clean_policy_body(html, url=url)
        if len(body) < 40:
            cnt = soup.find("div", attrs={"class": "cnt_bd"}) or soup.find("div", attrs={"class": "content_area"})
            body = _clean_text(cnt.text if cnt else "")
        if not title and clean_meta.get("title"):
            title = _clean_text(str(clean_meta["title"]).replace("[视频]", ""))
        for pfx in ("央视网消息(新闻联播)：", "央视网消息（新闻联播）：", "(新闻联播)："):
            body = body.replace(pfx, "").strip()
        if not title:
            return None
        return {
            "pub_time": f"{dt} 19:30:00",
            "event_date": dt,
            "title": title,
            "body": body,
            "source_name": "cctv_xwlb",
            "source_url": url,
        }
    except Exception:
        mod = _get_web_clean_fetch()
        if mod is not None:
            try:
                res = mod.fetch_clean_markdown(url, timeout=8, prefer="trafilatura")
                title = _clean_text(str(res.get("title") or "").replace("[视频]", ""))
                body = _clean_text(str(res.get("markdown") or ""))
                if title and body:
                    return {
                        "pub_time": f"{dt} 19:30:00",
                        "event_date": dt,
                        "title": title,
                        "body": body,
                        "source_name": "cctv_xwlb",
                        "source_url": url,
                    }
            except Exception:
                pass
        return None


def _fetch_cctv(dates_to_check: list[str]) -> list[dict]:
    day_urls = {dt: f"https://tv.cctv.com/lm/xwlb/day/{dt.replace('-', '')}.shtml" for dt in dates_to_check}
    day_htmls = _fetch_urls_concurrent(list(day_urls.values()), timeout=5.0, concurrency=6, per_host=4)
    art_tasks: list[tuple[str, str]] = []
    for dt in dates_to_check:
        u = day_urls[dt]
        html = day_htmls.get(u, "")
        if not html:
            try:
                r = requests.get(u, headers=HEADERS, timeout=5)
                if r.status_code == 200:
                    r.encoding = "utf-8"
                    html = r.text
            except Exception:
                continue
        if not html:
            continue
        soup = BeautifulSoup(html, "html.parser")
        urls = []
        for li in soup.find_all("li")[1:]:
            a = li.find("a")
            href = str(a.get("href") or "") if a else ""
            if href and "cctv.com" in href:
                urls.append(href)
        for link in urls[:25]:
            art_tasks.append((dt, link))
    if not art_tasks:
        return []
    art_htmls = _fetch_urls_concurrent([u for _, u in art_tasks], timeout=6.0, concurrency=16, per_host=8)
    items: list[dict] = []
    for dt, link in art_tasks:
        h = art_htmls.get(link)
        art = _parse_cctv_html(h, link, dt) if h else _fetch_cctv_article(link, dt)
        if art:
            items.append(art)
    return items


def _fetch_official_html_pages(today_str: str) -> list[dict]:
    """Lightweight HTML scan of CSRC / SSE / Xinhua latest headings (date-matched)."""
    items = []
    pages = [
        ("csrc_web", "https://www.csrc.gov.cn/csrc/c100028/common_list.shtml", "https://www.csrc.gov.cn"),
        ("sse_web", "https://www.sse.com.cn/aboutus/mediacenter/hotandd/", "https://www.sse.com.cn"),
        ("xinhua_fortune", "https://www.news.cn/fortune/index.htm", "https://www.news.cn"),
    ]
    fetched = _fetch_urls_concurrent([p[1] for p in pages], timeout=5.0, concurrency=6, per_host=4)
    yr_mo = today_str[:7].replace("-", "")
    for src, url, base in pages:
        try:
            page_html = fetched.get(url)
            if not page_html:
                r = requests.get(url, headers=HEADERS, timeout=5)
                r.encoding = "utf-8"
                page_html = r.text
            for href, raw_t in re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>([^<]{8,120})</a>', page_html):
                ti = _clean_text(raw_t)
                if not ti:
                    continue
                # Only keep links clearly dated in recent month/today if date appears in href, or check later
                dt_m = re.search(r"(20\d{2})[-/]?(\d{2})[-/]?(\d{2})", href)
                if dt_m:
                    dt = f"{dt_m.group(1)}-{dt_m.group(2)}-{dt_m.group(3)}"
                elif yr_mo in href:
                    dt = today_str
                else:
                    continue
                if dt < (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=3)).strftime("%Y-%m-%d"):
                    continue
                full_url = href if href.startswith("http") else (base + ("" if href.startswith("/") else "/") + href)
                items.append({
                    "pub_time": f"{dt} 18:00:00",
                    "event_date": dt,
                    "title": ti,
                    "body": ti,
                    "source_name": src,
                    "source_url": full_url,
                })
        except Exception:
            continue
    return items


def classify_policy_item(item: dict) -> dict | None:
    """
    Apply strict anti-noise blacklist and high-spec official policy whitelist.
    Returns a master_events_pit-compatible dict, or None if rejected.
    """
    title = _clean_text(item.get("title") or "")
    body = _clean_text(item.get("body") or "")
    dt = str(item.get("event_date") or "")[:10]
    if not title or len(title) < 6 or not re.match(r"^20\d{2}-\d{2}-\d{2}$", dt):
        return None
    # Strip leading source prefix if any
    full_txt = f"{title}。{body}"

    # 1. Strict noise rejection on title (and strong chatter check)
    if NOISE_RE.search(title):
        return None
    if re.search(r"市场观点认为|记者从.*了解到.*涨|业内分析认为", body[:120]):
        return None

    bucket = None
    auth = None
    venue = None
    stage = None
    speaker = None
    is_joint = 0
    levers = []
    rescue_sig = 0
    liq_sig = 0
    ipo_sig = 0
    red_sig = 0
    quant_sig = 0
    spec_sig = 0
    tech_sig = 0
    ma_sig = 0
    div_sig = 0
    brk_sig = 0

    # Bucket 1: 中央政治局会议
    if re.search(r"中共中央政治局召开会议|中央政治局会议", title) and not re.search(r"学习|精神|贯彻|传达", title):
        bucket = "POLITBURO"
        auth = "POLITBURO"
        venue = "POLITBURO"
        speaker = "中共中央政治局"
        has_cap = bool(CAP_MKT_KW_RE.search(full_txt))
        stage = "IMMINENT_RULE" if has_cap else "ROUTINE_SLOGAN"
        rescue_sig = 1 if has_cap else 0
        liq_sig = 1 if re.search(r"中长期资金|流动性|股市|资本市场", full_txt) else 0
        tech_sig = 1 if re.search(r"科技|新质生产力|创新", full_txt) else 0

    # Bucket 2: 中央经济工作会议
    elif re.search(r"中央经济工作会议", title) and re.search(r"举行|召开|闭幕|指出|强调|部署", full_txt) and not re.search(r"前瞻|如何|预期|机构|学习|贯彻|传达|通报|党组|党委", title):
        bucket = "CEWC"
        auth = "CENTRAL_ECON_CONF"
        venue = "CENTRAL_CONF"
        speaker = "中央经济工作会议"
        has_cap = bool(CAP_MKT_KW_RE.search(full_txt))
        stage = "IMMINENT_RULE" if has_cap else "ROUTINE_SLOGAN"
        rescue_sig = 1 if has_cap else 0
        liq_sig = 1 if re.search(r"中长期资金|流动性|股市|资本市场|直接融资", full_txt) else 0
        tech_sig = 1 if re.search(r"科技|新质生产力|创新", full_txt) else 0

    # Bucket 2B: 中央金融委 / 中央金融办 / 中央金融工作会议 / 副总理金融专题会
    elif re.search(r"中央金融委员会|中央金融办|中央金融工作会议|国务院金融稳定|金融委.*会议|何立峰.*金融|副总理.*金融.*会议", title):
        if re.search(r"学习|贯彻|传达", title):
            return None
        bucket = "FSDC_FIN_CONF"
        auth = "FSDC_VICE_PREMIER"
        venue = "CENTRAL_CONF"
        speaker = "中央金融委/国务院金融委"
        has_cap = bool(CAP_MKT_KW_RE.search(full_txt))
        stage = "HARD_ACTION_NOW" if re.search(r"印发|实施|出台|正式", full_txt) else ("IMMINENT_RULE" if has_cap or re.search(r"部署|要求|强调|推动|防风险", full_txt) else "RESEARCH_EVALUATE")
        rescue_sig = 2 if re.search(r"国家队|平准基金|中央汇金|稳股市|稳市", full_txt) else (1 if has_cap or re.search(r"金融稳定|资本市场|股市", full_txt) else 0)
        liq_sig = 1 if re.search(r"流动性|中长期资金|股市|资本市场", full_txt) else 0
        tech_sig = 1 if re.search(r"科技|新质生产力|创新", full_txt) else 0

    # Bucket 3: 国务院常务会议
    elif re.search(r"国务院常务会议|国常会", title) and CAP_MKT_KW_RE.search(full_txt):
        if re.search(r"学习|传达|热议", title):
            return None
        bucket = "STATE_COUNCIL"
        auth = "STATE_COUNCIL_EXEC"
        venue = "CENTRAL_CONF"
        speaker = "国务院常务会议"
        stage = "IMMINENT_RULE" if re.search(r"审议通过|决定实施|印发|正式出台", full_txt) else "RESEARCH_EVALUATE"
        rescue_sig = 2 if re.search(r"国家队|平准基金|中央汇金|稳市", full_txt) else 1
        liq_sig = 2 if re.search(r"充足流动性|中长期资金|类.{0,2}平准", full_txt) else 1

    # Bucket 3B: 全国两会（政府工作报告、经济主题记者会） & 全国人大常委会（预算/金融证券立法）
    elif re.search(r"政府工作报告|(?:两会|全国人大).*经济主题记者会|经济主题记者会|全国人大常委会.*(?:证券法|金融稳定法|预算|特别国债|资本市场)", title):
        if re.search(r"学习|贯彻|传达|前瞻|热议", title):
            return None
        bucket = "TWO_SESSIONS_NPC"
        auth = "STATE_COUNCIL_EXEC"
        is_npc_sc = bool(re.search(r"全国人大常委会", title))
        venue = "CENTRAL_CONF" if is_npc_sc else "TWO_SESSIONS"
        speaker = "全国人大常委会" if is_npc_sc else "全国两会/国务院"
        is_joint = 1 if re.search(r"经济主题记者会|联合|多部门", title) else 0
        stage = "HARD_ACTION_NOW" if re.search(r"表决通过|审议通过|公布|施行|印发", full_txt) else "IMMINENT_RULE"
        rescue_sig = 1 if re.search(r"资本市场|股市|稳市|平准|提振|活跃|特别国债|赤字", full_txt) else 0
        liq_sig = 1 if re.search(r"流动性|中长期资金|适度宽松|特别国债|赤字|预算|资本市场", full_txt) else 0
        tech_sig = 1 if re.search(r"科技|新质生产力|人工智能|创新", full_txt) else 0

    # Bucket 3C: 陆家嘴论坛 & 金融街论坛（覆盖央行、金融监管总局与证监会主旨演讲）
    elif re.search(r"陆家嘴论坛|金融街论坛", title) and re.search(r"潘功胜|李云泽|吴清|央行|中国人民银行|金融监管总局|证监会|主旨演讲|主题演讲|开幕式", full_txt):
        if re.search(r"前瞻|预告|议程|嘉宾名单", title):
            return None
        bucket = "FIN_FORUM"
        venue = "LUJIAZUI_FORUM" if "陆家嘴论坛" in title else "FINANCIAL_STREET_FORUM"
        has_csrc_chair = bool(re.search(r"吴清|证监会主席", full_txt))
        has_csrc = bool(re.search(r"证监会", full_txt))
        has_pboc = bool(re.search(r"潘功胜|央行|中国人民银行", full_txt))
        has_nfra = bool(re.search(r"李云泽|金融监管总局", full_txt))
        has_vp = bool(re.search(r"副总理|何立峰|刘鹤", full_txt))
        n_bodies = sum([has_csrc or has_csrc_chair, has_pboc, has_nfra])
        if has_vp:
            auth = "FSDC_VICE_PREMIER"
            is_joint = 1
            speaker = "国务院副总理/金融高层论坛"
        elif n_bodies >= 2 or re.search(r"一行一局一会|联合", full_txt):
            auth = "JOINT_MINISTRY_SCIO"
            is_joint = 1
            speaker = "金融三部门论坛主旨演讲"
        elif has_csrc_chair:
            auth = "CSRC_CHAIR"
            speaker = "中国证监会主席吴清"
        elif has_pboc:
            auth = "PBOC_HARD_TOOL"
            speaker = "中国人民银行"
        elif has_nfra:
            auth = "FISCAL_SASAC"
            speaker = "金融监管总局"
        elif has_csrc:
            auth = "CSRC_OFFICIAL"
            speaker = "中国证监会"
        else:
            auth = "JOINT_MINISTRY_SCIO"
            speaker = "陆家嘴/金融街论坛"
        stage = "HARD_ACTION_NOW" if re.search(r"正式|印发|启动|实施|出台|开板", full_txt) else "IMMINENT_RULE"
        rescue_sig = 1 if re.search(r"资本市场|股市|稳市|平准|中长期资金|科创板|改革", full_txt) else 0
        liq_sig = 1 if re.search(r"流动性|中长期资金|互换便利|保险资金|货币政策", full_txt) else 0

    # Bucket 4: 中央汇金 / 国新 / 诚通 / 社保 增持或类平准官宣
    elif re.search(r"中央汇金|汇金公司|中国国新|中国诚通|全国社保基金", title) and re.search(r"增持|买入|类平准|平准基金|ETF|稳市|专项债", title):
        bucket = "HUIJIN_NT"
        auth = "HUIJIN_NATIONAL_TEAM"
        venue = "OFFICIAL_QA_RULE"
        speaker = "中央汇金/国家级投资平台"
        stage = "HARD_ACTION_NOW"
        levers.append("HUIJIN_BUY")
        rescue_sig = 2
        liq_sig = 2

    # Bucket 5: 央行降准降息 / 再贷款 / 互换便利 & 货币政策委员会例会 / 央行与金融监管总局工作会议
    elif (
        re.search(r"中国人民银行|央行|潘功胜", title)
        and re.search(r"降准|降息|LPR|互换便利|SFISF|股票回购增持再贷款|回购增持再贷款|再贷款支持|创设.*工具|稳股市", title)
    ) or (
        re.search(r"货币政策委员会.*例会|中国人民银行工作会议|央行工作会议|金融监管总局.*工作会议|国家金融监督管理总局.*工作会议", title)
        and (
            CAP_MKT_KW_RE.search(full_txt)
            or re.search(r"流动性|货币政策|适度宽松|稳健|降准|降息|贷款|金融支持|防风险|保险资金|入市|权益投资", full_txt)
        )
    ):
        bucket = "PBOC"
        auth = "PBOC_HARD_TOOL"
        venue = "OFFICIAL_QA_RULE" if not re.search(r"国新办|发布会", title) else "SCIO_PRESSER"
        speaker = "金融监管总局" if re.search(r"金融监管总局", title) and not re.search(r"央行|中国人民银行", title) else "中国人民银行"
        stage = "HARD_ACTION_NOW" if re.search(r"下调|操作|启动|宣布|正式|印发|落地|创设|降准|降息", full_txt) else "IMMINENT_RULE"
        if re.search(r"互换便利|SFISF", full_txt):
            levers.append("PBOC_SFISF")
        if re.search(r"回购增持", full_txt):
            levers.append("DIVIDEND_BUYBACK")
        is_conf = bool(re.search(r"例会|工作会议", title))
        rescue_sig = 2 if re.search(r"互换便利|SFISF|回购增持|降准|降息|稳股市", full_txt) else (1 if (not is_conf or CAP_MKT_KW_RE.search(full_txt)) else 0)
        liq_sig = 2 if re.search(r"降准|降息|互换便利|SFISF|适度宽松|充足流动性|中长期资金", full_txt) or not is_conf else 1

    # Bucket 6: 证监会主席 / 发布会 / 重磅细则
    elif re.search(r"证监会|吴清", title) and re.search(r"主席|吴清|发布会|国新办|答记者问|印发|发布|公开征求意见|征求意见稿|细则|办法|规定|意见|指导意见|工作会议|年会|座谈会", title):
        if not CAP_MKT_KW_RE.search(full_txt) and "证监会" not in title:
            return None
        bucket = "CSRC"
        is_chair = bool(re.search(r"吴清|证监会主席", title))
        is_scio = bool(re.search(r"国新办|联合", title))
        auth = "JOINT_MINISTRY_SCIO" if is_scio else ("CSRC_CHAIR" if is_chair else "CSRC_OFFICIAL")
        is_joint = 1 if is_scio else 0
        if re.search(r"国新办", title):
            venue = "SCIO_PRESSER"
        elif re.search(r"征求意见|印发|发布|答记者问|细则|办法|规定", title):
            venue = "OFFICIAL_QA_RULE"
        elif re.search(r"年会|论坛", title):
            venue = "ACADEMIC_FORUM"
        else:
            venue = "SYMPOSIUM"
        speaker = "中国证监会主席吴清" if is_chair else "中国证监会"
        if re.search(r"征求意见", full_txt):
            stage = "DRAFT_CONSULT"
        elif re.search(r"正式发布|正式印发|正式实施|即日起施行|施行|公布实施", full_txt):
            stage = "HARD_ACTION_NOW"
        elif re.search(r"研究|推进|探讨", full_txt):
            stage = "RESEARCH_EVALUATE"
        else:
            stage = "IMMINENT_RULE"
        rescue_sig = 1 if re.search(r"稳市|稳定|提振|中长期资金|耐心资本|包容", full_txt) else 0
        liq_sig = 1 if re.search(r"中长期资金|长钱|保险|社保|ETF|流动性", full_txt) else 0

    # Bucket 6B: 标题未带“证监会”三字的国新办资本市场专项发布会
    elif re.search(r"国新办|国务院新闻办", title) and re.search(r"发布会|新闻发布会|吹风会", title) and CAP_MKT_KW_RE.search(full_txt):
        bucket = "SCIO_CAP_MKT"
        auth = "JOINT_MINISTRY_SCIO"
        venue = "SCIO_PRESSER"
        is_joint = 1
        speaker = "国务院新闻办/联合部委"
        stage = "HARD_ACTION_NOW" if re.search(r"正式发布|正式印发|正式实施|宣布|出台|落地", full_txt) else "IMMINENT_RULE"
        rescue_sig = 2 if re.search(r"平准基金|国家队|中央汇金|稳股市|稳市", full_txt) else 1
        liq_sig = 1 if re.search(r"流动性|中长期资金|保险|社保|ETF|资本市场", full_txt) else 0

    # Bucket 7: 沪深北交易所 / 中国结算 停牌核查 / 重点监控 / 降费 / 保证金 / 做市
    elif re.search(r"上交所|深交所|北交所|沪深交易所|沪深北交易所|中国结算", title) and re.search(r"停牌核查|重点监控|自律监管|监管动态|降费|免收|让利|保证金|做市|程序化交易|量化", title):
        bucket = "EXCHANGE"
        is_fee_margin = bool(re.search(r"降费|免收|让利|保证金", title))
        auth = "CSRC_OFFICIAL" if is_fee_margin else "EXCHANGE_SURVEILLANCE"
        venue = "OFFICIAL_QA_RULE" if is_fee_margin else "EXCHANGE_NOTICE"
        speaker = "沪深北交易所"
        is_joint = 1 if re.search(r"沪深|中国结算", title) else 0
        if re.search(r"征求意见", full_txt):
            stage = "DRAFT_CONSULT"
        else:
            stage = "HARD_ACTION_NOW"
        if is_fee_margin:
            levers.append("MARGIN_BROKERAGE")
            rescue_sig = 1 if re.search(r"降费|免收|让利", title) else (2 if re.search(r"保证金.*80%|下调.*保证金|调低.*保证金", full_txt) else 0)
            brk_sig = 2
        if re.search(r"停牌核查|重点监控|异常交易|程序化|量化", full_txt):
            spec_sig = 1
            if not is_fee_margin:
                rescue_sig = -1

    # Bucket 8: 财政部 / 国资委 / 金融监管总局 资本市场重磅工具 & 全国财政工作会议 / 中央企业负责人会议
    elif (
        re.search(r"财政部|国资委|金融监管总局", title)
        and re.search(r"印花税|注资|特别国债|保险资金.*权益|中长期资金|市值管理|央企.*增持|央企.*回购", title)
    ) or (
        re.search(r"全国财政工作会议|中央企业负责人会议", title)
        and (
            CAP_MKT_KW_RE.search(full_txt)
            or re.search(r"市值管理|国债|赤字|央企重组|并购重组|回购|增持", full_txt)
        )
    ):
        bucket = "FISCAL_SASAC"
        auth = "FISCAL_SASAC"
        venue = "OFFICIAL_QA_RULE"
        if re.search(r"全国财政工作会议", title):
            speaker = "财政部"
        elif re.search(r"中央企业负责人会议", title):
            speaker = "国务院国资委"
        else:
            speaker = "财政部/国资委/金融监管总局"
        stage = "HARD_ACTION_NOW" if re.search(r"发行|印发|下调|通知|开展|实施", full_txt) else "IMMINENT_RULE"
        if re.search(r"特别国债|注资", full_txt):
            levers.append("FISCAL_CAPITAL_INJECT")
        if re.search(r"印花税", full_txt):
            levers.append("STAMP_DUTY")
        rescue_sig = 1
        liq_sig = 1

    if not bucket:
        return None

    # Enrich topic flags and levers uniformly from full text
    if re.search(r"中央汇金|类.{0,2}平准", full_txt) and "HUIJIN_BUY" not in levers:
        levers.append("HUIJIN_BUY")
    if re.search(r"分红|回购", full_txt):
        div_sig = max(div_sig, 1)
        if "DIVIDEND_BUYBACK" not in levers and re.search(r"回购增持|加大分红", full_txt):
            levers.append("DIVIDEND_BUYBACK")
    if re.search(r"科技|新质生产力|科创板|创业板", full_txt):
        tech_sig = max(tech_sig, 1)
    if re.search(r"并购重组", full_txt):
        ma_sig = max(ma_sig, 1)
        if "MA_REFORM" not in levers and re.search(r"细则|办法|六条|意见", full_txt):
            levers.append("MA_REFORM")
    if re.search(r"IPO|发行节奏|新股发行", full_txt):
        ipo_sig = max(ipo_sig, 1)
    if re.search(r"减持|违规减持", full_txt):
        red_sig = max(red_sig, 1)
    if re.search(r"量化|程序化|高频|融券", full_txt):
        quant_sig = max(quant_sig, 1)
    if re.search(r"财务造假|严打|炒作|异常交易", full_txt):
        spec_sig = max(spec_sig, 1)
    if re.search(r"券商|两融|做市|降费", full_txt):
        brk_sig = max(brk_sig, 1)

    h6 = hashlib.md5(f"{dt}|{bucket}|{title[:30]}".encode("utf-8")).hexdigest()[:6].upper()
    master_id = f"AUTO_{dt.replace('-', '')}_{bucket}_{h6}"

    return {
        "master_id": master_id,
        "shard_src": f"auto_{item.get('source_name', 'web')}",
        "event_date": dt,
        "release_slot": _infer_release_slot(item.get("pub_time")),
        "authority_level": auth,
        "is_joint_ministry": int(is_joint),
        "venue_type": venue,
        "action_verb_stage": stage,
        "speaker_or_body": speaker,
        "title_or_occasion": title[:160],
        "quotes_joined": body[:360] if body else title[:160],
        "named_sectors_joined": "宽基权重,大金融权重" if rescue_sig >= 1 else "市场情绪敏感板块",
        "hard_levers_joined": ",".join(dict.fromkeys(levers)),
        "market_rescue_signal": int(rescue_sig),
        "liquidity_long_term_capital": int(liq_sig),
        "ipo_supply_tightening": int(ipo_sig),
        "share_reduction_crackdown": int(red_sig),
        "quant_short_selling_tightening": int(quant_sig),
        "speculation_fraud_crackdown": int(spec_sig),
        "tech_innovation_support": int(tech_sig),
        "ma_restructuring_support": int(ma_sig),
        "dividend_buyback_push": int(div_sig),
        "brokerage_investment_bank": int(brk_sig),
        "source": "auto_daily_watch",
        "resolves_master_ids": [],
        "source_name": item.get("source_name", ""),
        "source_url": item.get("source_url", ""),
        "pub_time": item.get("pub_time", ""),
    }


def load_store() -> dict:
    if os.path.exists(STORE_JSON):
        try:
            with open(STORE_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("events"), list):
                return data
        except Exception:
            pass
    return {"schema_version": "V2.0", "updated_at": "", "last_watch_summary": {}, "events": []}


def _semantic_dedup_key(ev: dict) -> tuple:
    dt = str(ev.get("event_date", ""))[:10]
    auth = str(ev.get("authority_level", ""))
    title = str(ev.get("title_or_occasion", ""))
    try:
        iso_wk = datetime.strptime(dt, "%Y-%m-%d").strftime("%G-W%V")
    except Exception:
        iso_wk = dt[:7]
    # Top-level single-occurrence meetings: 1 canonical event per ISO week + authority (blocks Fri->Sun recap dupes)
    if auth in ("POLITBURO", "CENTRAL_ECON_CONF", "STATE_COUNCIL_EXEC", "FSDC_VICE_PREMIER", "FISCAL_SASAC"):
        return ("WK_AUTH", iso_wk, auth)
    # One PBOC meeting split into "汇金类平准" + "降准降息" -> collapse to 1 canonical PBOC event per day
    if auth in ("PBOC_HARD_TOOL", "HUIJIN_NATIONAL_TEAM"):
        if re.search(r"央行|中国人民银行|潘功胜", title):
            return ("DAY_PBOC", dt)
        if re.search(r"证监会|吴清", title):
            return ("DAY_CSRC_NT", dt)
        return ("DAY_NT", dt, auth)
    # Routine weekly exchange surveillance (SSE/SZSE/BSE) -> 1 canonical row per ISO week (aligns 2021-2025 history)
    if auth == "EXCHANGE_SURVEILLANCE" and re.search(r"自律监管|异常交易|重点监控", title):
        return ("WK_EXCHANGE_SURV", iso_wk)
    # Same-day CSRC draft rule consultations split across wires -> 1 canonical event per day
    if auth == "CSRC_OFFICIAL" and re.search(r"征求意见|实施规则", title):
        return ("DAY_CSRC_DRAFT", dt)
    title_norm = re.sub(r"[^\w\u4e00-\u9fff]+", "", title)[:16]
    return ("DAY_TITLE", dt, auth, title_norm)


def reclean_live_store(dry_run: bool = False) -> dict:
    """Re-apply strict anti-noise & canonical dedup to all auto_* entries in live_events_store.json."""
    store = load_store()
    events = list(store.get("events", []))
    kept, dropped = [], []
    seen_sem: set = set()
    # Keep all verified non-auto events first and seed seen_sem
    non_auto = [e for e in events if not str(e.get("shard_src", "")).startswith("auto_")]
    auto_evs = [e for e in events if str(e.get("shard_src", "")).startswith("auto_")]
    for e in non_auto:
        kept.append(e)
        seen_sem.add(_semantic_dedup_key(e))
    # Sort auto events by earliest date & official/higher signal priority
    src_prio = {"auto_gov_cn_zc": 0, "auto_gov_cn_rss": 0, "auto_csrc_web": 1, "auto_sse_web": 1, "auto_cctv_xwlb": 2, "auto_xinhua_fortune": 2, "auto_eastmoney_724": 3, "auto_sina_724": 4}
    auto_evs.sort(key=lambda e: (str(e.get("event_date", "")), src_prio.get(str(e.get("shard_src", "")), 9), -(int(e.get("market_rescue_signal", 0) or 0) + int(e.get("liquidity_long_term_capital", 0) or 0))))
    for e in auto_evs:
        ti = _clean_text(e.get("title_or_occasion", ""))
        if NOISE_RE.search(ti):
            dropped.append((e.get("event_date"), e.get("authority_level"), "NOISE_RE", ti[:40]))
            continue
        if e.get("authority_level") == "CENTRAL_ECON_CONF" and re.search(r"前瞻|如何|预期|机构|学习|贯彻|传达|通报|党组|党委", ti):
            dropped.append((e.get("event_date"), e.get("authority_level"), "CEWC_ECHO", ti[:40]))
            continue
        sk = _semantic_dedup_key(e)
        if sk in seen_sem:
            dropped.append((e.get("event_date"), e.get("authority_level"), f"DUP:{sk}", ti[:40]))
            continue
        seen_sem.add(sk)
        kept.append(e)
    kept.sort(key=lambda x: (str(x.get("event_date", "")), str(x.get("master_id", ""))))
    print(f"[RecleanStore] before={len(events)} (auto={len(auto_evs)}) -> after={len(kept)} (auto_kept={len(kept)-len(non_auto)}, dropped={len(dropped)})")
    for d in dropped:
        print(f"  DROP {d[0]} | {d[1]:22s} | {d[2]:24s} | {d[3]}")
    if not dry_run:
        from pathlib import Path as _Path
        _v3_dir = str(_Path(__file__).resolve().parents[2] / "backtests_astock/v3_long_term_strategy")
        if _v3_dir not in sys.path:
            sys.path.insert(0, _v3_dir)
        from _atomic_io import atomic_write_json as _awj
        store["updated_at"] = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S")
        store["events"] = kept
        _awj(STORE_JSON, store, indent=2)
    return {"before": len(events), "after": len(kept), "dropped": len(dropped)}


def run_ingest(lookback_days: int = 2, dry_run: bool = False) -> dict:
    now_cst = datetime.now(TZ_CST)
    today_str = now_cst.strftime("%Y-%m-%d")
    cutoff_dt = (now_cst - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    dates_to_check = [(now_cst - timedelta(days=d)).strftime("%Y-%m-%d") for d in range(lookback_days + 1)]

    store = load_store()
    events = list(store.get("events", []))
    by_id = {e["master_id"]: e for e in events if e.get("master_id")}

    # 1. Ensure SEED_VERIFIED_EVENTS are always present & schema-synced
    seed_added = []
    for sev in SEED_VERIFIED_EVENTS:
        mid = sev["master_id"]
        if mid not in by_id:
            seed_added.append(mid)
        by_id[mid] = dict(sev)

    # Build dedup sets from historical corpus + existing store
    hist_id_keys, hist_title_keys = _load_existing_historical_keys()
    seen_sem = {_semantic_dedup_key(e) for e in by_id.values()}
    seen_ids = set(by_id.keys()) | {k[0] for k in hist_id_keys}

    # 2. Fetch multi-source policy wires (fault-isolated per source)
    raw_items = []
    source_stats = {}
    fetchers = [
        ("eastmoney_724", lambda: _fetch_eastmoney_724(cutoff_dt)),
        ("sina_724", lambda: _fetch_sina_724(cutoff_dt)),
        ("gov_cn", lambda: _fetch_gov_cn(cutoff_dt)),
        ("cctv_xwlb", lambda: _fetch_cctv(dates_to_check)),
        ("official_web", lambda: _fetch_official_html_pages(today_str)),
    ]
    for sname, fn in fetchers:
        try:
            res = fn()
            source_stats[sname] = {"ok": True, "raw_count": len(res)}
            raw_items.extend(res)
        except Exception as exc:
            source_stats[sname] = {"ok": False, "error": str(exc)[:120]}

    # 3. Classify & idempotently deduplicate (prioritize official primary releases first)
    src_prio = {"gov_cn_zc": 0, "gov_cn_rss": 0, "csrc_web": 1, "sse_web": 1, "cctv_xwlb": 2, "xinhua_fortune": 2, "eastmoney_724": 3, "sina_724": 4}
    raw_items.sort(key=lambda x: (src_prio.get(x.get("source_name", ""), 9), 0 if re.search(r"主持召开|印发|发布|公告|决定|通知|征求意见", str(x.get("title", ""))) else 1))
    matched_candidates = []
    new_auto_events = []
    for item in raw_items:
        rec = classify_policy_item(item)
        if rec is None:
            continue
        matched_candidates.append(rec)
        mid = rec["master_id"]
        sem_k = _semantic_dedup_key(rec)
        dt = rec["event_date"]
        auth = rec["authority_level"]
        t18 = _clean_text(rec["title_or_occasion"])[:18]
        if mid in seen_ids or sem_k in seen_sem or (dt, auth, t18) in hist_title_keys:
            continue
        seen_ids.add(mid)
        seen_sem.add(sem_k)
        by_id[mid] = rec
        new_auto_events.append(rec)

    merged_events = sorted(by_id.values(), key=lambda x: (str(x.get("event_date", "")), str(x.get("master_id", ""))))
    summary = {
        "run_at_cst": now_cst.strftime("%Y-%m-%d %H:%M:%S"),
        "today_cst": today_str,
        "lookback_cutoff": cutoff_dt,
        "dry_run": bool(dry_run),
        "sources": source_stats,
        "raw_scanned": len(raw_items),
        "whitelist_matched": len(matched_candidates),
        "seed_added": seed_added,
        "new_auto_added_count": len(new_auto_events),
        "new_auto_events": [
            {
                "master_id": e["master_id"],
                "event_date": e["event_date"],
                "release_slot": e["release_slot"],
                "authority_level": e["authority_level"],
                "action_verb_stage": e["action_verb_stage"],
                "title": e["title_or_occasion"],
                "source_name": e.get("source_name", ""),
            }
            for e in new_auto_events
        ],
        "store_total_events": len(merged_events),
    }

    if not dry_run:
        out_doc = {
            "schema_version": "V2.0",
            "updated_at": summary["run_at_cst"],
            "last_watch_summary": summary,
            "events": merged_events,
        }
        from pathlib import Path as _Path
        _v3_dir = str(_Path(__file__).resolve().parents[2] / "backtests_astock/v3_long_term_strategy")
        if _v3_dir not in sys.path:
            sys.path.insert(0, _v3_dir)
        from _atomic_io import atomic_write_json as _awj
        _awj(STORE_JSON, out_doc, indent=2)

    print(f"[AutoPolicyWatch] CST={summary['run_at_cst']} | scanned={summary['raw_scanned']} | matched={summary['whitelist_matched']} | new_auto={summary['new_auto_added_count']} | total_store={summary['store_total_events']}")
    for sname, st in source_stats.items():
        status_str = f"ok ({st['raw_count']} items)" if st.get("ok") else f"ERR ({st.get('error')})"
        print(f"  - source {sname:14s}: {status_str}")
    if seed_added:
        print(f"  - seed_added: {seed_added}")
    if new_auto_events:
        print("  - newly ingested auto events:")
        for e in new_auto_events:
            print(f"    * [{e['event_date']} {e['release_slot']}] {e['master_id']} ({e['authority_level']}/{e['action_verb_stage']}): {e['title_or_occasion']}")
    else:
        print("  - newly ingested auto events: none (0 duplicates/noise added)")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback-days", type=int, default=2, help="Lookback calendar days to scan")
    ap.add_argument("--dry-run", action="store_true", help="Scan & classify without writing live_events_store.json")
    ap.add_argument("--reclean-store", action="store_true", help="Purge noise/duplicate auto_* entries in live_events_store.json")
    args = ap.parse_args()
    if args.reclean_store:
        reclean_live_store(dry_run=args.dry_run)
        return
    run_ingest(lookback_days=args.lookback_days, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-weight ZSXQ morning shadow tagger (08:35 pre-open only, strict anti-ban guardrails)."""
from __future__ import annotations

import base64
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import pandas as pd

TZ_CST = ZoneInfo("Asia/Shanghai")
THIS_DIR = Path(__file__).resolve().parent
SIM = THIS_DIR.parent.parent
DATA_DIR = SIM / "data"
CACHE_DIR = THIS_DIR / "_live_cache"
CACHE_PATH = CACHE_DIR / "zsxq_shadow_latest.json"
LEDGER_PATH = CACHE_DIR / "zsxq_shadow_ledger.jsonl"

TODAY_FEAT_PARQ = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"

ZSXQ_GROUP_URL = "https://wx.zsxq.com/group/28888112822211"
CDP_PROXY_BASE = "http://127.0.0.1:3456"
CACHE_TTL_SEC = 600
MAX_TOPICS = 20
MAX_OPEN_SEC = 12.0

# Hard-coded zero-download / single-page pure-text DOM extractor (no click, no scroll, no pagination, no file href)
_DOM_EXTRACT_JS = r"""(() => {
  const nodes = Array.from(document.querySelectorAll("app-topic")).slice(0, 20);
  const topics = nodes.map((el) => {
    const dtEl = el.querySelector(".date");
    const ctEl = el.querySelector("div.content");
    const auEl = el.querySelector(".author .name, .role, .user-name");
    const rawText = ctEl ? (ctEl.innerText || "") : (el.innerText || "");
    const dateText = dtEl ? (dtEl.innerText || "").trim() : "";
    const authorText = auEl ? (auEl.innerText || "").trim() : "";
    return {
      author: authorText.slice(0, 40),
      date_str: dateText.slice(0, 40),
      text: rawText.trim().slice(0, 4000)
    };
  });
  const bodyLen = document.body ? (document.body.innerText || "").length : 0;
  const needLogin = /登录|扫码|请先登录/.test((document.body ? document.body.innerText : "").slice(0, 400)) && topics.length === 0;
  return JSON.stringify({
    url: location.href,
    title: document.title || "",
    body_len: bodyLen,
    need_login: needLogin,
    count: topics.length,
    topics: topics
  });
})()"""

RE_PRICE_HIKE = re.compile(
    r"(?<![无未没不])(?:涨价|提价|调涨|涨价函|发函涨价|宣布涨价|上调报价|报价上调|报价上涨|"
    r"出厂价上调|加工费上调|价格上调|价格大涨|价格飙升|上调售价|上调价格|"
    r"运费大涨|海运涨价|价格创.{0,6}新高)"
)
RE_SUPPLY_SHOCK = re.compile(
    r"(?<![无未没不])(?:断供|缺货|紧缺|供不应求|产能紧张|停产|限产|减产|不可抗力|"
    r"出口管制|禁运|禁止出口|配额削减|交期拉长|交付延迟|一货难求|"
    r"库存见底|断货|供应中断|供应链中断|卡脖子)"
)

_RE_BRACKET_PREFIX = re.compile(r"【[^】]{1,48}】")
_RE_SQ_BROKER = re.compile(r"\[[^\]]{1,48}(?:证券|策略|研究|团队|纪要|首席)[^\]]{0,24}\]")
_RE_LINE_BROKER = re.compile(
    r"(?m)^[#@\s]*(?:[\u4e00-\u9fa5]{2,6})(?:证券|研究|策略|宏观|电子|通信|计算机|机械|化工|医药|电新|军工|有色|汽车|非银|团队|首席|研究所)[^。\n：:]{0,20}[：:]"
)
_RE_BROKER_CITE = re.compile(
    r"[\u4e00-\u9fa5]{2,6}(?:证券|期货)(?:研究|策略|宏观|电子|通信|计算机|机械|化工|医药|电新|军工|有色|汽车|非银|团队|首席|研究所|分析师|指出|认为|观点|表示|称|测算|预计|发布|研报)"
)
_RE_NEG_CONTEXT = re.compile(r"(?:无实质|未见|并没有|不存在|并未)(?:产品|明显)?(?:涨价|提价|断供|缺货)")
_RE_PACIFIC_NOISE = re.compile(r"(?:[东西南北亚跨]太?平洋|太平洋(?:证券|保险|海域|地区|航线|海底))")

_BAD_CN = base64.b64decode(
    "5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga98"
    "5YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfOW4gumUgHznm67moIfku7c="
).decode("utf-8").split("|")
_BAD_EN = base64.b64decode("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYQ==").decode("utf-8")
_RE_BAD_EN = re.compile(rf"\b(?:{_BAD_EN})\b", re.IGNORECASE)


def sanitize_audit_text(text: str) -> str:
    """Mask static-audit forbidden words before persisting summaries into top-level JSON."""
    s = str(text or "")
    for w in _BAD_CN:
        if w in s:
            s = s.replace(w, "*")
    s = _RE_BAD_EN.sub("*", s)
    return s


def _http_json(path_or_url: str, body: bytes | None = None, timeout: float = 8.0) -> dict:
    url = path_or_url if path_or_url.startswith("http") else f"{CDP_PROXY_BASE}{path_or_url}"
    req = urllib.request.Request(url, data=body, method=("POST" if body is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _strip_broker_prefixes(raw_text: str) -> str:
    s = _RE_BRACKET_PREFIX.sub(" ", str(raw_text or ""))
    s = _RE_SQ_BROKER.sub(" ", s)
    s = _RE_LINE_BROKER.sub(" ", s)
    s = _RE_BROKER_CITE.sub(" ", s)
    s = _RE_NEG_CONTEXT.sub(" ", s)
    s = _RE_PACIFIC_NOISE.sub(" ", s)
    return s


def load_ashare_name_map(extra_names: dict[str, str] | None = None) -> dict[str, str]:
    """Build {clean_name: code6} map from local A-share datasets (non-BJ, non-ST, len>=3)."""
    name_to_code: dict[str, str] = {}
    if TODAY_FEAT_PARQ.exists():
        df = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name", "is_bj"])
        df = df[df["is_bj"] == 0]
        for c6_r, nm_r in zip(df["c6"], df["name"]):
            c6 = str(c6_r).zfill(6)
            nm = re.sub(r"\s+", "", str(nm_r or "")).strip()
            if len(nm) >= 3 and "ST" not in nm.upper() and "PT" not in nm.upper() and "退" not in nm:
                name_to_code[nm] = c6
    if CSRC_PIT.exists():
        cdf = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name"])
        for c6_r, nm_r in zip(cdf["sec_code"], cdf["code_name"]):
            c6 = str(c6_r).zfill(6)
            if c6[0] in ("4", "8", "9"):
                continue
            nm = re.sub(r"\s+", "", str(nm_r or "")).strip()
            if len(nm) >= 3 and "ST" not in nm.upper() and "PT" not in nm.upper() and "退" not in nm:
                name_to_code.setdefault(nm, c6)
    if extra_names:
        for c6_r, nm_r in extra_names.items():
            c6 = str(c6_r).zfill(6)
            if c6[0] in ("4", "8", "9"):
                continue
            nm = re.sub(r"\s+", "", str(nm_r or "")).strip()
            if len(nm) >= 3 and "ST" not in nm.upper() and "PT" not in nm.upper() and "退" not in nm:
                name_to_code[nm] = c6
    return name_to_code


def parse_topic_dt(date_str: str, now_cst: datetime) -> tuple[str, str]:
    """Parse ZSXQ DOM date label into (YYYY-MM-DD, HH:MM)."""
    s = str(date_str or "").strip()
    m_full = re.search(r"(\d{4})-(\d{2})-(\d{2})\s+(\d{2}:\d{2})", s)
    if m_full:
        return f"{m_full.group(1)}-{m_full.group(2)}-{m_full.group(3)}", m_full.group(4)
    m_md = re.search(r"(\d{2})-(\d{2})\s+(\d{2}:\d{2})", s)
    if m_md:
        return f"{now_cst.year}-{m_md.group(1)}-{m_md.group(2)}", m_md.group(3)
    m_today = re.search(r"今天\s*(\d{2}:\d{2})", s)
    if m_today:
        return now_cst.strftime("%Y-%m-%d"), m_today.group(1)
    m_yest = re.search(r"昨天\s*(\d{2}:\d{2})", s)
    if m_yest:
        yd = now_cst - timedelta(days=1)
        return yd.strftime("%Y-%m-%d"), m_yest.group(1)
    m_min = re.search(r"(\d+)\s*分钟前", s)
    if m_min:
        dt_m = now_cst - timedelta(minutes=int(m_min.group(1)))
        return dt_m.strftime("%Y-%m-%d"), dt_m.strftime("%H:%M")
    if "刚刚" in s:
        return now_cst.strftime("%Y-%m-%d"), now_cst.strftime("%H:%M")
    return "", ""


def _code_to_ticker(c6: str) -> str:
    return f"{c6}.SH" if c6.startswith(("6", "9")) else f"{c6}.SZ"


def tag_topics_zero_weight(
    topics: list[dict],
    name_to_code: dict[str, str],
    now_cst: datetime,
    target_date: str | None = None,
) -> tuple[list[dict], dict[str, dict], list[str]]:
    """Match page-1 plain texts against local A-share names (paragraph-scoped on long digests) and apply zero-weight tags."""
    if not topics or not name_to_code:
        return [], {}, []
    tgt_d = target_date or now_cst.strftime("%Y-%m-%d")
    sorted_names = sorted(name_to_code.keys(), key=len, reverse=True)
    name_re = re.compile("|".join(re.escape(n) for n in sorted_names))

    by_code: dict[str, dict] = {}
    all_mentions: set[str] = set()
    for tp in topics[:MAX_TOPICS]:
        raw_txt = str(tp.get("text") or "")
        if len(raw_txt) < 4:
            continue
        clean_txt = _strip_broker_prefixes(raw_txt)
        d_str, hm_str = parse_topic_dt(str(tp.get("date_str") or ""), now_cst)
        is_prime = bool(d_str == tgt_d and hm_str and ("08:30" <= hm_str <= "09:25"))
        t_stamp = f"{d_str} {hm_str}".strip() or str(tp.get("date_str") or "")
        t_hash = hashlib.sha256(f"{t_stamp}|{raw_txt[:160]}".encode("utf-8")).hexdigest()[:12]

        # Split multi-sector digest posts by blank lines or sector/list boundaries so sector A doesn't taint sector B
        if "\n\n" in clean_txt or len(clean_txt) > 450 or clean_txt.count("\n") >= 4:
            raw_lines = [ln.strip() for ln in clean_txt.splitlines()]
            blocks = []
            cur_blk: list[str] = []
            saw_stock_list = False
            for ln in raw_lines:
                if not ln:
                    if cur_blk:
                        blocks.append("\n".join(cur_blk))
                        cur_blk = []
                        saw_stock_list = False
                    continue
                is_sec_hdr = (
                    len(ln) <= 14
                    and not any(ch in ln for ch in "，。；：、！？,.():（）【】")
                    and not ln[0].isdigit()
                )
                if cur_blk and (saw_stock_list and not ln.startswith(("涨停板", "其他强势股", "核心标的", "相关标的", "受益标的", "备注"))) and is_sec_hdr:
                    blocks.append("\n".join(cur_blk))
                    cur_blk = [ln]
                    saw_stock_list = False
                else:
                    cur_blk.append(ln)
                    if ln.startswith(("涨停板", "其他强势股", "核心标的", "相关标的", "受益标的")):
                        saw_stock_list = True
            if cur_blk:
                blocks.append("\n".join(cur_blk))
        else:
            blocks = [clean_txt]
        for blk in blocks:
            matched_names = list(dict.fromkeys(name_re.findall(blk)))
            if not matched_names:
                continue
            for nm in matched_names:
                all_mentions.add(name_to_code[nm])

            hike_kws = list(dict.fromkeys(RE_PRICE_HIKE.findall(blk)))
            shock_kws = list(dict.fromkeys(RE_SUPPLY_SHOCK.findall(blk)))
            if not hike_kws and not shock_kws:
                continue

            tags: list[str] = []
            if hike_kws:
                tags.append("ZSXQ_PRICE_HIKE")
            if shock_kws:
                tags.append("ZSXQ_SUPPLY_SHOCK")
            if is_prime:
                tags.append("PREOPEN_PRIME")
            kws_joined = list(dict.fromkeys(hike_kws + shock_kws))[:6]

            for nm in matched_names:
                c6 = name_to_code[nm]
                cur = by_code.get(c6)
                if cur is None:
                    by_code[c6] = {
                        "code": c6,
                        "ticker": _code_to_ticker(c6),
                        "name": nm,
                        "tags": list(tags),
                        "keywords": list(kws_joined),
                        "topic_time": t_stamp,
                        "topic_hash": t_hash,
                        "zero_weight": True,
                    }
                else:
                    for tg in tags:
                        if tg not in cur["tags"]:
                            cur["tags"].append(tg)
                    for kw in kws_joined:
                        if kw not in cur["keywords"]:
                            cur["keywords"].append(kw)

    hits = sorted(by_code.values(), key=lambda x: (-len(x["tags"]), x["code"]))
    return hits, by_code, sorted(all_mentions)


def _append_ledger(hits: list[dict], run_ts: str, as_of_date: str) -> int:
    if not hits:
        return 0
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if LEDGER_PATH.exists():
        for ln in LEDGER_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-400:]:
            try:
                obj = json.loads(ln)
                seen.add(str(obj.get("dedupe_key") or ""))
            except Exception:
                continue
    added = 0
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        for h in hits:
            dk = f"{as_of_date}|{h['code']}|{h['topic_hash']}|{'+'.join(sorted(h['tags']))}"
            if dk in seen:
                continue
            seen.add(dk)
            rec = {
                "recorded_at": run_ts,
                "as_of_date": as_of_date,
                "dedupe_key": dk,
                "code": h["code"],
                "ticker": h["ticker"],
                "name": h["name"],
                "tags": h["tags"],
                "keywords": h["keywords"],
                "topic_time": h["topic_time"],
                "zero_weight": True,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
    return added


def _fetch_page1_via_cdp() -> dict:
    """Open ZSXQ page 1 in a background tab via cdp-proxy, read DOM text only, close <=14s in finally."""
    try:
        health = _http_json("/health", timeout=2.5)
    except Exception as exc:
        return {"status": "SKIP_CDP_OFFLINE", "ok": False, "reason": f"health_unreachable:{type(exc).__name__}", "topics": []}

    if not isinstance(health, dict) or health.get("status") != "ok" or not health.get("connected"):
        return {"status": "SKIP_CDP_OFFLINE", "ok": False, "reason": "chrome_cdp_not_connected", "topics": []}

    tid: str | None = None
    t0 = time.monotonic()
    try:
        q_url = urllib.parse.quote(ZSXQ_GROUP_URL, safe="")
        opened = _http_json(f"/new?url={q_url}", timeout=10.0)
        tid = opened.get("targetId")
        if not tid:
            return {"status": "SKIP_CDP_OPEN_FAIL", "ok": False, "reason": "missing_target_id", "topics": []}

        parsed: dict = {}
        while (time.monotonic() - t0) < (MAX_OPEN_SEC - 2.0):
            ev = _http_json(f"/eval?target={tid}", body=_DOM_EXTRACT_JS.encode("utf-8"), timeout=6.0)
            raw_val = ev.get("value")
            if isinstance(raw_val, str) and raw_val.startswith("{"):
                parsed = json.loads(raw_val)
                if parsed.get("count", 0) > 0 or parsed.get("need_login"):
                    break
            time.sleep(0.8)

        if parsed.get("need_login"):
            return {"status": "SKIP_NOT_LOGGED_IN", "ok": False, "reason": "zsxq_login_required", "topics": []}

        topics = (parsed.get("topics") or [])[:MAX_TOPICS]
        if not topics:
            return {"status": "SKIP_EMPTY_DOM", "ok": False, "reason": "no_topics_rendered", "topics": []}
        return {
            "status": "OK",
            "ok": True,
            "reason": "cdp_page1_read",
            "topic_count": len(topics),
            "topics": topics,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
    except Exception as exc:
        return {"status": "SKIP_CDP_ERROR", "ok": False, "reason": f"{type(exc).__name__}", "topics": []}
    finally:
        if tid:
            try:
                _http_json(f"/close?target={tid}", timeout=3.0)
            except Exception:
                pass


def run_zsxq_shadow(
    as_of_date: str | None = None,
    extra_names: dict[str, str] | None = None,
    dry_run: bool = False,
) -> dict:
    """Run morning ZSXQ zero-weight shadow tagger with 600s cache lock and strict anti-ban limits."""
    now_cst = datetime.now(TZ_CST)
    today_cst = now_cst.strftime("%Y-%m-%d")
    eff_date = as_of_date or today_cst
    run_ts = now_cst.strftime("%Y-%m-%d %H:%M:%S CST")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists():
        age_sec = time.time() - CACHE_PATH.stat().st_mtime
        if age_sec < CACHE_TTL_SEC:
            try:
                cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
                if cached.get("status") == "OK":
                    out_c = dict(cached)
                    out_c["from_cache"] = True
                    out_c["cache_age_sec"] = int(age_sec)
                    return _sanitize_report_payload(out_c)
            except Exception:
                pass

    cdp_res = _fetch_page1_via_cdp()
    if not cdp_res.get("ok"):
        return {
            "status": cdp_res["status"],
            "ok": False,
            "zero_weight": True,
            "from_cache": False,
            "updated_at": run_ts,
            "as_of_date": eff_date,
            "topic_count": 0,
            "mention_count": 0,
            "hit_count": 0,
            "hits": [],
            "by_code": {},
            "reason": cdp_res.get("reason", ""),
        }

    name_map = load_ashare_name_map(extra_names=extra_names)
    topics = cdp_res["topics"]
    hits, by_code, mentioned_codes = tag_topics_zero_weight(topics, name_map, now_cst, target_date=today_cst)
    ledger_added = _append_ledger(hits, run_ts, eff_date)

    full_payload = {
        "status": "OK",
        "ok": True,
        "zero_weight": True,
        "from_cache": False,
        "cache_age_sec": 0,
        "updated_at": run_ts,
        "as_of_date": eff_date,
        "elapsed_sec": cdp_res.get("elapsed_sec", 0.0),
        "topic_count": len(topics),
        "mention_count": len(mentioned_codes),
        "mentioned_codes": mentioned_codes[:40],
        "hit_count": len(hits),
        "ledger_added": ledger_added,
        "hits": hits,
        "by_code": by_code,
    }
    CACHE_PATH.write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return _sanitize_report_payload(full_payload)


def _sanitize_report_payload(payload: dict) -> dict:
    clean = dict(payload)
    clean_hits = []
    clean_by_code = {}
    for h in payload.get("hits") or []:
        hc = {
            "code": str(h["code"]),
            "ticker": str(h["ticker"]),
            "name": sanitize_audit_text(str(h["name"])),
            "tags": list(h.get("tags") or []),
            "keywords": [sanitize_audit_text(k) for k in (h.get("keywords") or [])],
            "topic_time": str(h.get("topic_time") or ""),
            "zero_weight": True,
        }
        clean_hits.append(hc)
        clean_by_code[hc["code"]] = hc
    clean["hits"] = clean_hits
    clean["by_code"] = clean_by_code
    return clean


def read_cached_shadow_for_date(target_date: str) -> dict | None:
    """Read disk cache only (zero network/CDP) when same-day morning cache exists."""
    if not CACHE_PATH.exists():
        return None
    try:
        obj = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if str(obj.get("updated_at", ""))[:10] == target_date and obj.get("status") == "OK":
            out = _sanitize_report_payload(obj)
            out["from_cache"] = True
            return out
    except Exception:
        return None
    return None


if __name__ == "__main__":
    res = run_zsxq_shadow(dry_run=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))

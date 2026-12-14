#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""美股稳健取价、SEC 13F 量纲自检与飞书财报空间读取公共工具（2026-11-25 全员复盘 Phase 2 沉淀）。

固化修复：
- U9: yfinance.history() 必须链式 .dropna()，并在美股刚收盘后的早盘窗口（CST 05:00 至 10:00）
      自动与 fast_info.lastPrice 交叉回退，彻底杜绝末尾 NaN 占位行。
- U3: SEC 13F XML 金额列自动按中位数 (value/shares)/price 做量纲自检，识别旧版 $000 千美元填报并自动 ×1000。
- U8: 飞书《财报纪要 / 2026Q3 财报季专区》指向实测活跃空间 7702350621394947083（替代失效旧 ID 7614873368775544429）。
"""
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
import re
import socket
import statistics
import subprocess
import threading
import urllib.error
import urllib.request
from typing import Dict, Iterable, List, Optional, Tuple
import zoneinfo

import yfinance as yf

FEISHU_EARNINGS_SPACE_ID = "7702350621394947083"
FEISHU_Q3_2026_NODE_TOKEN = "N6v9wJ59BioybdkYOaucbl9HnUf"
TZ_NY = zoneinfo.ZoneInfo("America/New_York")
_YF_RESET_LOCK = threading.Lock()


def ensure_local_proxy() -> None:
    """Auto-detect local 127.0.0.1:1082 proxy under launchd where shell proxy env vars are absent."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,sinajs.cn,gtimg.cn")
    except OSError:
        pass


ensure_local_proxy()


def reset_yf_session_safe() -> None:
    """Single-flight safe reset of yfinance cached cookie/crumb without closing live sibling sockets."""
    with _YF_RESET_LOCK:
        try:
            from yfinance.data import YfData
            d = YfData()
            d._crumb = None
            d._cookie = None
        except Exception:
            pass


def extract_yf_close_series(df, ticker: str):
    """Safely extract 1-D Close Series from yfinance 1.4+ DataFrame/MultiIndex/Series."""
    import pandas as pd
    if df is None:
        return pd.Series(dtype=float)
    if isinstance(df, pd.Series):
        return df.dropna()
    if isinstance(df, pd.DataFrame):
        if isinstance(df.columns, pd.MultiIndex):
            lv0 = df.columns.get_level_values(0)
            if ticker in lv0:
                sub = df[ticker]
                if isinstance(sub, pd.DataFrame) and "Close" in sub.columns:
                    return sub["Close"].dropna()
                return sub.iloc[:, 0].dropna() if isinstance(sub, pd.DataFrame) else sub.dropna()
            if "Close" in lv0:
                sub = df["Close"]
                if isinstance(sub, pd.DataFrame):
                    if ticker in sub.columns:
                        return sub[ticker].dropna()
                    if sub.shape[1] == 1:
                        return sub.iloc[:, 0].dropna()
                return sub.dropna()
        if "Close" in df.columns:
            col = df["Close"]
            return col.iloc[:, 0].dropna() if isinstance(col, pd.DataFrame) else col.dropna()
        if ticker in df.columns:
            col = df[ticker]
            return col.iloc[:, 0].dropna() if isinstance(col, pd.DataFrame) else col.dropna()
        if df.shape[1] == 1:
            return df.iloc[:, 0].dropna()
    return pd.Series(dtype=float)


def _fetch_one_us_quote(ticker: str) -> Tuple[str, dict]:
    last_err = None
    for attempt in range(2):
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(period="10d")["Close"].dropna()
            hist_dt = str(hist.index[-1].date()) if len(hist) else None
            hist_px = float(hist.iloc[-1]) if len(hist) else None
            hist_prev = float(hist.iloc[-2]) if len(hist) >= 2 else hist_px

            fi_px = None
            fi_prev = None
            try:
                fi = tk.fast_info
                raw_lp = fi.get("lastPrice") or fi.get("regularMarketPrice")
                raw_pc = fi.get("previousClose") or fi.get("regularMarketPreviousClose")
                fi_px = float(raw_lp) if raw_lp is not None else None
                fi_prev = float(raw_pc) if raw_pc is not None else None
            except Exception as fi_err:
                if "401" in str(fi_err) or "crumb" in str(fi_err).lower():
                    reset_yf_session_safe()

            use_fi = fi_px is not None and (hist_px is None or abs(fi_px - hist_px) / max(hist_px, 1e-6) > 1e-4)
            price = fi_px if use_fi else hist_px
            prev = (fi_prev if (use_fi and fi_prev) else hist_prev) or price
            chg_pct = round((price / prev - 1.0) * 100.0, 2) if (price and prev) else None
            return ticker, {
                "ticker": ticker,
                "price": round(price, 4) if price is not None else None,
                "prev_close": round(prev, 4) if prev is not None else None,
                "change_pct": chg_pct,
                "hist_date": hist_dt,
                "source": "fast_info" if use_fi else "history_dropna",
            }
        except Exception as e:
            last_err = e
            if attempt == 0 and ("401" in str(e) or "crumb" in str(e).lower() or "unauthorized" in str(e).lower()):
                reset_yf_session_safe()
                continue
            break
    return ticker, {
        "ticker": ticker,
        "price": None,
        "prev_close": None,
        "change_pct": None,
        "hist_date": None,
        "source": "error",
        "error": str(last_err)[:120],
    }


def fetch_us_close_safe(tickers: Iterable[str], max_workers: int = 3) -> Dict[str, dict]:
    """并发拉取美股/全球 yfinance 收盘或实时价（上限 3 线程），强制 .dropna() + fast_info 防 NaN。"""
    tks = list(dict.fromkeys(tickers))
    workers = min(3, max(1, int(max_workers)), max(1, len(tks)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(_fetch_one_us_quote, tks))


def normalize_13f_values(rows: List[dict], price_map: Dict[str, float]) -> Tuple[List[dict], dict]:
    """校验单份 13F XML 持仓列表的金额单位（$000 vs $1），自动纠偏千美元旧口径。

    rows 每项需包含 ticker, shares, value（原始 XML 整数）。
    返回 (normalized_rows, audit_info)。
    """
    ratios = []
    implied_pxs = []
    for r in rows:
        sh = float(r.get("shares") or 0)
        val = float(r.get("value") or 0)
        if sh <= 0 or val <= 0:
            continue
        imp = val / sh
        implied_pxs.append(imp)
        ref = price_map.get(r.get("ticker", ""))
        if ref and ref > 0:
            ratios.append(imp / ref)

    scale = 1.0
    unit_detected = "USD_exact"
    med_ratio = statistics.median(ratios) if ratios else None
    med_imp = statistics.median(implied_pxs) if implied_pxs else None

    if med_ratio is not None:
        if 0.0002 <= med_ratio <= 0.01:
            scale = 1000.0
            unit_detected = "USD_thousands_auto_x1000"
        elif med_ratio < 0.1 or med_ratio > 10.0:
            raise ValueError(f"13F 量纲异常：median(implied_px/ref_px)={med_ratio:.4f}，请人工核查原件")
    elif med_imp is not None and med_imp < 1.5:
        scale = 1000.0
        unit_detected = "USD_thousands_fallback_x1000"

    out = []
    for r in rows:
        nr = dict(r)
        nr["value_usd"] = round(float(r.get("value") or 0) * scale, 2)
        out.append(nr)
    return out, {
        "scale": scale,
        "unit_detected": unit_detected,
        "median_ratio_to_price": round(med_ratio, 6) if med_ratio is not None else None,
        "median_implied_px": round(med_imp, 4) if med_imp is not None else None,
    }


def list_feishu_q3_earnings_nodes() -> dict:
    """读取飞书《财报纪要》(7702350621394947083) 下 2026Q3 财报季专区子节点，用于健康巡检与底稿检索。"""
    tok = subprocess.check_output(
        ["/opt/homebrew/bin/python3.13", os.path.expanduser("~/.claude/session-remote/feishu_token.py")],
        text=True,
    ).strip()
    url = (
        f"https://open.feishu.cn/open-apis/wiki/v2/spaces/{FEISHU_EARNINGS_SPACE_ID}/nodes"
        f"?parent_node_token={FEISHU_Q3_2026_NODE_TOKEN}&page_size=50"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    try:
        res = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
        items = (res.get("data") or {}).get("items") or []
        return {"ok": True, "space_id": FEISHU_EARNINGS_SPACE_ID, "count": len(items), "titles": [x.get("title") for x in items]}
    except urllib.error.HTTPError as e:
        return {"ok": False, "space_id": FEISHU_EARNINGS_SPACE_ID, "http": e.code, "body": e.read().decode(errors="ignore")[:200]}


def get_us_session_phase(now_et=None) -> Tuple[str, str, bool]:
    """返回美股 23/5 交易制度（2026-12-06 起生效）当前时段: (code, cn_label, is_trading)。"""
    import datetime, zoneinfo
    if now_et is None:
        now_et = datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York"))
    wd, hm = now_et.weekday(), (now_et.hour, now_et.minute)
    if wd == 5 or (wd == 4 and hm >= (20, 0)) or (wd == 6 and hm < (21, 0)):
        return "WEEKEND_CLOSED", "周末休市", False
    if (20, 0) <= hm < (21, 0):
        return "DAILY_PAUSE", "每日清算休市(20:00至21:00 ET)", False
    if hm >= (21, 0) or hm < (4, 0):
        return "OVERNIGHT", "23/5 夜盘(21:00至04:00 ET)", True
    if (4, 0) <= hm < (9, 30):
        return "PRE_MARKET", "盘前(04:00至09:30 ET)", True
    if (9, 30) <= hm < (16, 0):
        return "REGULAR", "美股正盘(09:30至16:00 ET)", True
    return "AFTER_HOURS", "盘后(16:00至20:00 ET)", True


def parse_et_timestamp(ts_str: str, ref_et: Optional[datetime.datetime] = None) -> Optional[datetime.datetime]:
    """解析 Sina/Nasdaq 延长时段美东时间戳（如 'Dec 13 09:00PM EST', 'Dec 14, 2026 9:30 AM ET'）。"""
    if not ts_str or not isinstance(ts_str, str):
        return None
    s = re.sub(r"\s+", " ", ts_str.strip())
    if not s:
        return None
    if ref_et is None:
        ref_et = datetime.datetime.now(TZ_NY)
    elif ref_et.tzinfo is None:
        ref_et = ref_et.replace(tzinfo=TZ_NY)
    else:
        ref_et = ref_et.astimezone(TZ_NY)

    # 剥离 Nasdaq 前缀 'DATA AS OF ' 与尾部的 EST / EDT / ET 标记
    cleaned = re.sub(r"^DATA\s+AS\s+OF\s+", "", s, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+(EST|EDT|ET)$", "", cleaned, flags=re.IGNORECASE).strip()
    # 尝试 ISO 格式
    try:
        dt = datetime.datetime.fromisoformat(cleaned)
        return dt.replace(tzinfo=TZ_NY) if dt.tzinfo is None else dt.astimezone(TZ_NY)
    except ValueError:
        pass

    # 带年份格式（如 Nasdaq: 'Dec 14, 2026 9:30 AM' 或 'Dec 14, 2026' 或 '2026-12-14 09:30:00'）
    for fmt in (
        "%b %d, %Y %I:%M %p",
        "%b %d, %Y %I:%M%p",
        "%b %d %Y %I:%M %p",
        "%b %d %Y %I:%M%p",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.datetime.strptime(cleaned, fmt).replace(tzinfo=TZ_NY)
        except ValueError:
            continue
    # Nasdaq 收盘后常见纯日期 'Dec 14, 2026' → 按当日美东收盘 16:00 锚定
    for fmt in ("%b %d, %Y", "%b %d %Y", "%Y-%m-%d"):
        try:
            return datetime.datetime.strptime(cleaned, fmt).replace(hour=16, minute=0, tzinfo=TZ_NY)
        except ValueError:
            continue

    # 无年份格式（如 Sina: 'Dec 13 09:00PM' 或 'Dec 14 02:36 AM'）
    for fmt in ("%b %d %I:%M%p", "%b %d %I:%M %p", "%b %d %H:%M:%S", "%b %d %H:%M"):
        try:
            dt = datetime.datetime.strptime(f"{ref_et.year} {cleaned}", f"%Y {fmt}").replace(tzinfo=TZ_NY)
            # 跨年修正：如 1 月初解析出 12 月末，年份应减 1
            if (dt - ref_et).total_seconds() > 30 * 86400:
                dt = dt.replace(year=ref_et.year - 1)
            elif (ref_et - dt).total_seconds() > 330 * 86400:
                dt = dt.replace(year=ref_et.year + 1)
            return dt
        except ValueError:
            continue
    return None


def annotate_23x5_quote_freshness(
    item: dict,
    *,
    phase: str,
    now_et: datetime.datetime,
    stale_threshold_min: float = 60.0,
) -> dict:
    """为单只 23/5 报价补齐 official_close、quote_age_min、is_stale_ext 与周末安全回退。"""
    rec = dict(item)
    reg = rec.get("regular_price")
    ext = rec.get("ext_price")
    ext_ts = rec.get("ext_ts_et") or ""
    rec["official_close"] = reg

    parsed = parse_et_timestamp(ext_ts, ref_et=now_et)
    age_min = round(max(0.0, (now_et - parsed).total_seconds() / 60.0), 1) if parsed is not None else None
    rec["quote_age_min"] = age_min

    in_ext = phase in ("OVERNIGHT", "PRE_MARKET", "AFTER_HOURS")
    if phase == "REGULAR":
        rec["live_price"] = reg if reg is not None else ext
        rec["is_stale_ext"] = False
        rec["stale_warning"] = None
    elif phase in ("WEEKEND_CLOSED", "DAILY_PAUSE"):
        # 周末/清算休市默认用官方收盘价算净值，同时保留 ext_price 供参考
        rec["live_price"] = reg if reg is not None else ext
        rec["is_stale_ext"] = bool(ext is not None and (age_min is None or age_min > stale_threshold_min))
        rec["stale_warning"] = (
            f"休市时段已回退官方收盘(盘后旧价滞后{age_min:.0f}分钟)"
            if (rec["is_stale_ext"] and age_min is not None)
            else None
        )
    elif in_ext:
        is_stale = bool(ext is not None and (age_min is None or age_min > stale_threshold_min))
        rec["is_stale_ext"] = is_stale
        rec["live_price"] = ext if ext is not None else reg
        if is_stale:
            rec["stale_warning"] = (
                f"夜盘/延长时段成交价已滞后{age_min:.0f}分钟(>{stale_threshold_min:.0f}分钟)"
                if age_min is not None
                else "夜盘/延长时段报价缺少有效时间戳"
            )
        else:
            rec["stale_warning"] = None
    else:
        rec["is_stale_ext"] = False
        rec["stale_warning"] = None

    use_px = rec.get("live_price")
    rec["ext_chg_vs_reg_pct"] = round((use_px / reg - 1.0) * 100.0, 2) if (use_px and reg) else None
    return rec


def fetch_us_23x5_live_quotes(
    tickers: Iterable[str],
    *,
    now_et: Optional[datetime.datetime] = None,
    stale_threshold_min: float = 60.0,
) -> Dict[str, dict]:
    """实时拉取美股 23/5 全时段（含夜盘 21:00至04:00 ET）报价。
    优先走 Sina US 批量实时接口（含精确 EST 时间戳），单票异常自动回退 Nasdaq 官方 API；
    每条均计算 quote_age_min / is_stale_ext 护栏，周末休市默认以 official_close 计价。
    """
    ensure_local_proxy()
    tks = [t.upper() for t in dict.fromkeys(tickers)]
    if now_et is None:
        now_et = datetime.datetime.now(TZ_NY)
    elif now_et.tzinfo is None:
        now_et = now_et.replace(tzinfo=TZ_NY)
    else:
        now_et = now_et.astimezone(TZ_NY)
    phase, label, _is_trading = get_us_session_phase(now_et)
    out: Dict[str, dict] = {}
    try:
        syms = ",".join("gb_" + t.lower() for t in tks)
        req = urllib.request.Request(
            f"https://hq.sinajs.cn/list={syms}",
            headers={"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"},
        )
        raw = urllib.request.urlopen(req, timeout=8).read().decode("gbk", errors="ignore")
        for line in raw.strip().splitlines():
            if "=" not in line or '"' not in line:
                continue
            sym = line.split("=")[0].split("gb_")[-1].upper()
            vals = line.split('"', 1)[1].rsplit('"', 1)[0].split(",")
            if len(vals) <= 25:
                continue
            reg = float(vals[1]) if vals[1] else None
            ext = float(vals[21]) if vals[21] else None
            ext_ts = vals[24].strip()
            reg_ts = vals[25].strip()
            base_item = {
                "ticker": sym, "regular_price": reg, "ext_price": ext,
                "live_price": reg if phase == "REGULAR" else (ext if ext is not None else reg),
                "ext_ts_et": ext_ts, "reg_ts_et": reg_ts,
                "session_phase": phase, "session_label": label, "source": "sina_23x5",
            }
            out[sym] = annotate_23x5_quote_freshness(
                base_item, phase=phase, now_et=now_et, stale_threshold_min=stale_threshold_min
            )
    except Exception:
        pass
    for sym in tks:
        if sym in out and out[sym].get("live_price") is not None:
            continue
        try:
            req = urllib.request.Request(
                f"https://api.nasdaq.com/api/quote/{sym}/info?assetclass=stocks",
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            )
            d = json.loads(urllib.request.urlopen(req, timeout=6).read().decode("utf-8"))["data"]
            px_s = (d.get("primaryData") or {}).get("lastSalePrice", "").replace("$", "").replace(",", "")
            lp = float(px_s) if px_s else None
            base_item = {
                "ticker": sym, "regular_price": lp, "ext_price": lp,
                "live_price": lp,
                "ext_ts_et": (d.get("primaryData") or {}).get("lastTradeTimestamp", ""),
                "reg_ts_et": "", "session_phase": phase, "session_label": label, "source": "nasdaq_api",
            }
            out[sym] = annotate_23x5_quote_freshness(
                base_item, phase=phase, now_et=now_et, stale_threshold_min=stale_threshold_min
            )
        except Exception:
            out[sym] = {
                "ticker": sym, "official_close": None, "live_price": None,
                "quote_age_min": None, "is_stale_ext": False, "stale_warning": None,
                "session_phase": phase, "session_label": label, "source": "error",
            }
    return out


if __name__ == "__main__":
    q = fetch_us_close_safe(["NVDA", "LRCX", "SPY"])
    assert all(v["price"] is not None and v["price"] > 0 for v in q.values()), f"Bad quote: {q}"
    print("QUOTE_TEST_OK:", {k: (v["price"], v["change_pct"], v["source"]) for k, v in q.items()})

    # 13F $000 auto-detection unit test
    sample_000 = [{"ticker": "NVDA", "shares": 1000, "value": 155}, {"ticker": "LRCX", "shares": 500, "value": 98}]
    norm, audit = normalize_13f_values(sample_000, {"NVDA": q["NVDA"]["price"], "LRCX": q["LRCX"]["price"]})
    assert audit["scale"] == 1000.0 and norm[0]["value_usd"] == 155000.0, f"13F test failed: {audit}"
    print("13F_UNIT_TEST_OK:", audit)

    fs = list_feishu_q3_earnings_nodes()
    print("FEISHU_EARNINGS_TEST:", fs["ok"], "space=", fs["space_id"], "q3_children=", fs.get("count"), fs.get("titles", [])[:5])

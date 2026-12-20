#!/opt/homebrew/bin/python3.13
"""A股盘中1秒异动与竞价核查只读工具 V25.0 (astock_intraday_check.py · 含V23.2三策略分时卖点)

功能（纯标准库，零第三方依赖，纯只读不写盘，耗时约 0.4~0.9 秒）：
  1. 实时拉取腾讯行情（现价、今开涨幅、现涨幅、最高最低、买一卖一封单量、涨跌停硬字段 f[47]/f[48]、换手率、流通市值）
  2. 按沪深交易所精确对标指数硬算「今日」与「明日预演」的 10日100% / 30日200% 严重异动红线、98%线、93%异动提前线：
       - 沪市主板 (60xxxx)   -> 上证A股指数 (sh000002)
       - 科创板   (688/689)  -> 科创50指数   (sh000688)
       - 深市主板 (00xxxx)   -> 深证A股指数 (sz399107)
       - 创业板   (300/301)  -> 创业板综指   (sz399102)
  3. 拉取东财公告接口核查近 10 个交易日内已披露的「股票交易异常波动公告」次数，预警「10日4次同向严重异动」风险
  4. 可选 --strategy 参数输出对应现役 V25.0 七大策略的盘中买点撤单窗与出场盯盘铁律（含 3to4/20cm错杀/2to3 实时 VWAP/5m 告警）：
       - s_3to4 (三进四 V23.2): 09:30至10:30 突破条件单；>=10:00二次炸板破VWAP卖；13:45护利收紧+6.5%/+8.0%；risk7>=1剥离首真阳免死
       - s_1to2 (一进二 V20): 封二板次日暗牌区 ([-6.5%, +2.5%] 且 雪球<4帖 且 封成比<25%或缺失) 豁免 10:30 破分时均价线弱斩
       - s_2to3 (二进三 V23.2): D3未封>=10:30连破4根5m均价先撤；全体>=13:30连破3根5m均价且<=-2%早撤；封板>+9.2% 09:25止盈或13:45+6.5%护利
       - s_pry  (超跌撬板 V2.1 [RETIRED 2026-12-03 已永久退役]): 禁止新开仓，仅保留历史卖出规则只读参考
       - s_20cm (20cm错杀 V23.2): 保留限价止盈与14:55清仓；>=13:15峰值>=+8.0%回撤>=3.5pp且破VWAP触发红色锁盈告警
       - s_4to5 (四进五 V22.0 RD048+E4_DtDefer): 跌停封死顺延 DtDefer + 13:45护利 + 首次真阳免死1次

用法：
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 600838 000678
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 002205 --strategy s_3to4
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 002748 --strategy s_2to3 --json
"""
import os
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import concurrent.futures
import datetime
import json
from pathlib import Path
import re
import ssl
import sys
import time
import urllib.request

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
try:
    import certifi as _certifi
    SSL_CTX = ssl.create_default_context(cafile=_certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()

_NO_PROXY_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPSHandler(context=SSL_CTX),
)

SYSTEM_VERSION = "V25.0"

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from crawler_policies import CHROME_UA as _CHROME_UA
except Exception:
    _CHROME_UA = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
HEADERS = {"User-Agent": _CHROME_UA}
CACHE_1TO2_PATH = Path(__file__).resolve().parent.parent / "data" / "1to2_premarket_cache.json"



_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from astock_mac.common import bare_code, market_prefix  # noqa: E402
from astock_mac.intraday_rules import (  # noqa: E402
    HINT_HANDLERS,
    STRATEGY_ALIAS_MAP,
    STRATEGY_INTRADAY_RULES,
    _get_d4b_tail_traffic_light_safe,
    _lookup_1to2_cache_xq,
    _resolve_vwap,
    _scrub_bare_prices_pct_only,
    _strip_bare_prices_from_result_json,
    build_strategy_intraday_hint,
    compute_5m_intraday_metrics,
    fmt_pct,
    register_hint,
)


def benchmark_index(code: str) -> tuple[str, str]:
    if code.startswith(("688", "689")):
        return "sh000688", "科创50(000688)"
    if code.startswith("6"):
        return "sh000002", "上证A指(000002)"
    if code.startswith(("300", "301")):
        return "sz399102", "创业板综(399102)"
    return "sz399107", "深证A指(399107)"


def _parse_qq_vwap(f: list[str], prev_c: float, now_p: float, code: str) -> float:
    vwap = 0.0
    try:
        parts = str(f[35] or "").split("/") if len(f) > 35 else []
        if len(parts) >= 3:
            vol_lots = float(parts[1] or 0.0)
            amt_yuan = float(parts[2] or 0.0)
            if vol_lots > 0.0 and amt_yuan > 0.0:
                vwap = amt_yuan / (vol_lots * 100.0)
        if vwap <= 0.0 and len(f) > 37:
            vol_lots = float(f[36] or 0.0)
            amt_wan = float(f[37] or 0.0)
            if vol_lots > 0.0 and amt_wan > 0.0:
                vwap = (amt_wan * 10000.0) / (vol_lots * 100.0)
    except Exception:
        vwap = 0.0
    if vwap <= 0.0 or now_p <= 0.0 or (not (0.65 * now_p <= vwap <= 1.35 * now_p)):
        return 0.0
    if prev_c > 0.0:
        lim = 0.30 if str(code).startswith(("43", "83", "87", "92")) else (0.20 if str(code).startswith(("30", "68")) else 0.10)
        if not (prev_c * (1.0 - lim) * 0.99 <= vwap <= prev_c * (1.0 + lim) * 1.01):
            return 0.0
    return round(vwap, 4)


def _parse_sina_5m_kline_text(txt: str) -> list[dict]:
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return []
    rows = json.loads(txt[i : j + 1])
    return [
        {
            "day": r["day"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r.get("volume") or 0.0),
            "amount": float(r.get("amount") or 0.0),
        }
        for r in rows
    ]


def fetch_sina_5m_kline(symbol: str, datalen: int = 50) -> list[dict]:
    url = (
        f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/"
        f"CN_MarketDataService.getKLineData?symbol={symbol}&scale=5&ma=no&datalen={datalen}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    txt = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("utf-8", "ignore")
    return _parse_sina_5m_kline_text(txt)


def _parse_tencent_quotes_text(raw: str) -> dict[str, dict]:
    out = {}
    for ln in raw.strip().splitlines():
        if "=" not in ln or "~" not in ln:
            continue
        lhs, rhs = ln.split("=", 1)
        sym = lhs.split("_")[-1].strip()
        f = rhs.strip('";').split("~")
        if len(f) < 49:
            continue
        prev_c = float(f[4] or 0)
        now_p = float(f[3] or 0) or prev_c
        open_p = float(f[5] or 0)
        open_pct = ((open_p / prev_c - 1.0) * 100.0) if (open_p > 0 and prev_c > 0) else 0.0
        out[sym] = {
            "symbol": sym,
            "code": f[2],
            "name": f[1],
            "now": now_p,
            "prev_close": prev_c,
            "open": open_p,
            "open_pct": round(open_pct, 2),
            "pct": float(f[32] or 0),
            "high": float(f[33] or 0),
            "low": float(f[34] or 0),
            "bid1": float(f[9] or 0),
            "bid1_vol": int(float(f[10] or 0)),
            "ask1": float(f[19] or 0),
            "ask1_vol": int(float(f[20] or 0)),
            "volume": float(f[6] or 0),
            "turn_pct": float(f[38] or 0),
            "float_mcap_yi": float(f[44] or 0),
            "total_mcap_yi": float(f[45] or 0),
            "zt_price": float(f[47] or 0),
            "dt_price": float(f[48] or 0),
            "vwap": _parse_qq_vwap(f, prev_c, now_p, f[2]),
            "raw_time": f[30],
        }
    return out


def fetch_tencent_quotes(symbols: list[str]) -> dict[str, dict]:
    url = "http://qt.gtimg.cn/q=" + ",".join(symbols)
    req = urllib.request.Request(url, headers=HEADERS)
    raw = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("gbk", "ignore")
    return _parse_tencent_quotes_text(raw)


def _parse_sina_kline_text(txt: str) -> list[dict]:
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return []
    rows = json.loads(txt[i : j + 1])
    return [
        {
            "day": r["day"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
        }
        for r in rows
    ]


def fetch_sina_kline(symbol: str, datalen: int = 36) -> list[dict]:
    url = (
        f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/"
        f"CN_MarketDataService.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    txt = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("utf-8", "ignore")
    return _parse_sina_kline_text(txt)


def _parse_abnormal_notices_text(txt: str) -> list[dict]:
    data = json.loads(txt)
    items = data.get("data", {}).get("list", []) or []
    hits = []
    for it in items:
        title = it.get("title", "")
        ndate = (it.get("notice_date") or "")[:10]
        if "股票交易异常波动公告" in title or ("异常波动公告" in title and "严重" not in title):
            hits.append({"notice_date": ndate, "title": title})
    return hits


def fetch_abnormal_notices(code: str) -> list[dict]:
    url = (
        f"https://np-anotice-stock.eastmoney.com/api/security/ann?"
        f"sr=-1&page_size=20&page_index=1&ann_type=A&stock_list={code}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    txt = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("utf-8", "ignore")
    return _parse_abnormal_notices_text(txt)


def _fetch_all_async_http2(
    all_syms: list[str], stk_syms: list[str], codes: list[str], need_5m: bool
) -> tuple[dict[str, dict], dict[str, list[dict]], dict[str, list[dict]], dict[str, list[dict]], dict[str, str | None]] | None:
    """Single-pool HTTP/2 batch fetch via infra.async_http_client (returns None to fallback if unavailable)."""
    try:
        root_dir = str(Path(__file__).resolve().parent.parent.parent)
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
        from infra.async_http_client import fetch_many
    except Exception:
        return None
    specs: list[tuple[str, str, str]] = [("quote", "all", "http://qt.gtimg.cn/q=" + ",".join(all_syms))]
    for sym in all_syms:
        specs.append(("kline", sym, f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/CN_MarketDataService.getKLineData?symbol={sym}&scale=240&ma=no&datalen=36"))
    if need_5m:
        for sym in stk_syms:
            specs.append(("k5m", sym, f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/CN_MarketDataService.getKLineData?symbol={sym}&scale=5&ma=no&datalen=50"))
    for c in codes:
        specs.append(("notice", c, f"https://np-anotice-stock.eastmoney.com/api/security/ann?sr=-1&page_size=20&page_index=1&ann_type=A&stock_list={c}"))
    res_list = fetch_many(
        [u for _, _, u in specs],
        concurrency=16, per_host=8, timeout=3.5, retries=1, headers=HEADERS, use_proxy_for_overseas=False,
    )
    quotes: dict[str, dict] = {}
    klines: dict[str, list[dict]] = {}
    klines_5m: dict[str, list[dict]] = {}
    notices: dict[str, list[dict]] = {}
    notice_errs: dict[str, str | None] = {}
    for (kind, key, _), resp in zip(specs, res_list):
        ok = bool(resp.get("ok"))
        txt = str(resp.get("text") or "")
        err = str(resp.get("error") or f"HTTP {resp.get('status')}")
        if kind == "quote":
            if ok:
                quotes = _parse_tencent_quotes_text(txt)
            else:
                print(f"[ERROR astock_intraday_check] fetch_tencent_quotes failed: {err}", file=sys.stderr)
        elif kind == "kline":
            try:
                klines[key] = _parse_sina_kline_text(txt) if ok else []
            except Exception as exc:
                print(f"[WARN astock_intraday_check] fetch_sina_kline({key}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                klines[key] = []
        elif kind == "k5m":
            try:
                klines_5m[key] = _parse_sina_5m_kline_text(txt) if ok else []
            except Exception as exc:
                print(f"[ERROR astock_intraday_check] fetch_sina_5m_kline({key}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                klines_5m[key] = []
        elif kind == "notice":
            if ok:
                try:
                    notices[key] = _parse_abnormal_notices_text(txt)
                    notice_errs[key] = None
                except Exception as exc:
                    notices[key] = []
                    notice_errs[key] = str(exc)
            else:
                notices[key] = []
                notice_errs[key] = err
    return quotes, klines, klines_5m, notices, notice_errs


def calc_window_threshold(
    past_closes: list[tuple[str, float]],
    idx_map: dict[str, float],
    idx_ref: float,
    max_days: int,
    target_dev: float,
    ref_prev_close: float,
    reset_floor_day: str | None = None,
) -> dict:
    """计算连续 1..max_days 个交易日内（含目标日当天）触发 target_dev (1.00 或 2.00) 的最紧价格。
    past_closes 为目标日之前的历史收盘序列（按日期升序，past_closes[-1] 为目标日前一交易日收盘）。
    若窗口长度 k 天（含目标日），则基准日为 past_closes[-k]；若历史已触发严重异动则不跨越 reset_floor_day 之前！
    """
    best: dict | None = None
    limit_k = min(max_days, len(past_closes))
    for k in range(1, limit_k + 1):
        b_day, b_close = past_closes[-k]
        if reset_floor_day and b_day < reset_floor_day:
            break
        b_idx = idx_map.get(b_day)
        if not b_idx or b_close <= 0:
            continue
        idx_chg = idx_ref / b_idx - 1.0
        p_hard = b_close * (1.0 + target_dev + idx_chg)
        if best is None or p_hard < float(best["p_hard"]):
            p_98 = b_close * (1.0 + (target_dev - 0.02) + idx_chg)
            p_95 = b_close * (1.0 + (target_dev - 0.05) + idx_chg)
            p_93 = b_close * (1.0 + (target_dev - 0.07) + idx_chg)
            best = {
                "window_days": k,
                "base_day": b_day,
                "base_close": round(b_close, 2),
                "idx_chg_pct": round(idx_chg * 100.0, 2),
                "p_93": round(p_93, 2),
                "p_95": round(p_95, 2),
                "p_98": round(p_98, 2),
                "p_hard": round(p_hard, 2),
                "hard_vs_prev_pct": round((p_hard / ref_prev_close - 1.0) * 100.0, 2) if ref_prev_close > 0 else 0.0,
            }
    return best or {}


def analyze_one(
    code: str,
    quotes: dict,
    klines: dict,
    notices: list[dict],
    notice_err: str | None,
    strategy: str = "",
    xq_cnt: int | None = None,
    d2_seal_ratio: float | None = None,
    sealed_board: bool | None = None,
    bars_5m: list[dict] | None = None,
    risk7_cnt: int | None = None,
    hold_day: int | None = None,
    reopen_cnt: int | None = None,
    vwap_streak: int | None = None,
    now_hm: int | None = None,
    buy_date: str | None = None,
) -> dict:
    sym = market_prefix(code) + code
    idx_sym, idx_label = benchmark_index(code)
    q = quotes.get(sym, {})
    k_stk = klines.get(sym, [])
    k_idx = klines.get(idx_sym, [])
    q_idx = quotes.get(idx_sym, {})

    if not q or not k_stk or not k_idx:
        return {"code": code, "error": "行情或日线数据缺失"}

    live_day = q["raw_time"][:8]
    live_day_fmt = f"{live_day[:4]}-{live_day[4:6]}-{live_day[6:8]}" if len(live_day) >= 8 else ""

    if k_stk and k_stk[-1]["day"] == live_day_fmt:
        past_stk = [(r["day"], r["close"]) for r in k_stk[:-1]]
    else:
        past_stk = [(r["day"], r["close"]) for r in k_stk]

    idx_map = {r["day"]: r["close"] for r in k_idx}
    idx_now = q_idx.get("now") or (k_idx[-1]["close"] if k_idx else 1.0)

    prev_c = q["prev_close"]
    now_p = q["now"]

    rst10_day = rst30_day = None
    try:
        if past_stk and code[:2] in ("60", "00", "30", "68"):
            import s44_rules_engine as _s44_eng
            _cal_sfc = _s44_eng.get_sfc_calendar()
            _sig_chk = past_stk[-1][0]
            if _cal_sfc and _sig_chk > _cal_sfc[-1]:
                _sig_chk = _cal_sfc[-1]
            _abn = _s44_eng.compute_abn_spaces_with_reset(code, _sig_chk)
            rst10_day = _abn.get("last_reset_10d")
            rst30_day = _abn.get("last_reset_30d")
    except Exception as exc:
        print(f"[WARN astock_intraday_check] compute_abn_spaces_with_reset({code}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    today_10d = calc_window_threshold(past_stk, idx_map, idx_now, 10, 1.00, prev_c, reset_floor_day=rst10_day)
    today_30d = calc_window_threshold(past_stk, idx_map, idx_now, 30, 2.00, prev_c, reset_floor_day=rst30_day)

    past_for_tmr = past_stk + [(live_day_fmt or "TODAY", now_p)]
    idx_map_tmr = dict(idx_map)
    idx_map_tmr[live_day_fmt or "TODAY"] = idx_now
    tmr_10d = calc_window_threshold(past_for_tmr, idx_map_tmr, idx_now, 10, 1.00, now_p, reset_floor_day=rst10_day)

    is_20cm = code.startswith(("300", "301", "688", "689"))
    lim_mult = 1.20 if is_20cm else 1.10
    safe_close_today = round(tmr_10d["p_hard"] / lim_mult - 0.01, 2) if tmr_10d else None

    recent_10_days_cutoff = past_stk[-10][0] if len(past_stk) >= 10 else (past_stk[0][0] if past_stk else "")
    recent_notices = [n for n in notices if n["notice_date"] >= recent_10_days_cutoff]

    res = {
        "code": code,
        "name": q["name"],
        "benchmark": idx_label,
        "quote": q,
        "today_10d_100": today_10d,
        "today_30d_200": today_30d,
        "tomorrow_10d_100_if_close_now": tmr_10d,
        "today_close_below_for_tmr_zt_safe": safe_close_today,
        "recent_10d_abnormal_notices": recent_notices,
        "recent_10d_notice_count": len(recent_notices),
        "notice_error": notice_err,
    }
    if strategy:
        _strat_norm_ic = strategy.strip().lower()
        if _strat_norm_ic in ("duli_kayidong", "s_duli_kayidong", "kayidong", "独立卡异动"):
            _p95_cands = [x["p_95"] for x in (today_10d, today_30d) if isinstance(x, dict) and x.get("p_95")]
            _p95_arg = min(_p95_cands) if _p95_cands else None
        else:
            _p95_arg = today_10d.get("p_95") if today_10d else None
        res["strategy_advice"] = build_strategy_intraday_hint(
            strategy,
            q,
            xq_cnt=xq_cnt,
            d2_seal_ratio=d2_seal_ratio,
            sealed_board=sealed_board,
            risk7_cnt=risk7_cnt,
            hold_day=hold_day,
            reopen_cnt=reopen_cnt,
            vwap_streak=vwap_streak,
            now_hm=now_hm,
            bars_5m=bars_5m,
            p95_line=_p95_arg,
            buy_date=buy_date,
            p93_line=(today_10d.get("p_93") if today_10d else None),
        )
    return res


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="A股盘中1秒异动与竞价只读核查 (V25.0)")
    ap.add_argument("tickers", nargs="+", help="股票代码，如 600838 000678")
    ap.add_argument("--json", action="store_true", help="输出JSON")
    ap.add_argument("--broadcast-pct-only", action="store_true", help="纯百分比播报模式(隐藏所有裸价，仅输出涨跌幅%%/换手%%/异动空间%%/策略建议与尾盘四板红绿灯)")
    ap.add_argument("--strategy", type=str, default="", help="附加策略盘中盯盘与撤单提醒: s_high/s_3to4/s_1to2/s_2to3/s_20cm/s_20cm_l4_v11/s_20cm_l2_inst/s_20cm_l1_lowopen/s_abn12/s_4to5/s_fangong/duli_20cm/duli_5b/duli_kayidong/duli_4b/manual_astock2_park/all (s_pry已[RETIRED])")
    ap.add_argument("--xq-cnt", type=int, default=None, help="可选：s_1to2 D1~D3 09:25前雪球帖数，用于判定暗牌豁免")
    ap.add_argument("--d2-seal-ratio", type=float, default=None, help="可选：s_1to2 D2封成比 (如0.18)，用于判定暗牌豁免")
    ap.add_argument("--sealed-board", type=str, default="", choices=["", "yes", "no"], help="可选：s_2to3/duli_kayidong 买入日是否封死涨停 (yes/no)")
    ap.add_argument("--risk7-cnt", type=int, default=None, help="可选：s_3to4 V23.2 7项风险因子命中数")
    ap.add_argument("--hold-day", type=int, default=None, help="可选：持仓天数 (买入次日=1，用于 s_2to3 / duli_20cm / duli_5b / duli_kayidong / s_fangong)")
    ap.add_argument("--reopen-cnt", type=int, default=None, help="可选：覆盖5m二次炸板次数")
    ap.add_argument("--vwap-streak", type=int, default=None, help="可选：覆盖5m连续破VWAP根数")
    ap.add_argument("--now-hm", type=int, default=None, help="可选：覆盖当前HHMM时间(如1320)")
    ap.add_argument("--buy-date", type=str, default="", help="可选：买入日期YYYY-MM-DD（用于 S5.0 s_1to2 S1c 09:35弱退核验）")
    args = ap.parse_args()

    sealed_flag = True if args.sealed_board == "yes" else (False if args.sealed_board == "no" else None)

    codes = [bare_code(t) for t in args.tickers]
    stk_syms = [market_prefix(c) + c for c in codes]
    idx_syms = sorted({benchmark_index(c)[0] for c in codes})
    all_syms = stk_syms + idx_syms

    klines = {}
    klines_5m = {}
    notices = {}
    notice_errs = {}
    need_5m = bool(args.strategy.strip())

    async_res = _fetch_all_async_http2(all_syms, stk_syms, codes, need_5m)
    if async_res is not None:
        quotes, klines, klines_5m, notices, notice_errs = async_res
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(all_syms) + len(codes) * 2 + 2)) as ex:
            fut_quotes = ex.submit(fetch_tencent_quotes, all_syms)
            fut_klines = {sym: ex.submit(fetch_sina_kline, sym, 36) for sym in all_syms}
            fut_5m = {sym: ex.submit(fetch_sina_5m_kline, sym, 50) for sym in stk_syms} if need_5m else {}
            fut_notices = {c: ex.submit(fetch_abnormal_notices, c) for c in codes}

            try:
                quotes = fut_quotes.result(timeout=4.0)
            except Exception as exc:
                print(f"[ERROR astock_intraday_check] fetch_tencent_quotes failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                quotes = {}
            for sym, fut in fut_klines.items():
                try:
                    klines[sym] = fut.result()
                except Exception as exc:
                    print(f"[WARN astock_intraday_check] fetch_sina_kline({sym}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                    klines[sym] = []
            for sym, fut in fut_5m.items():
                try:
                    klines_5m[sym] = fut.result()
                except Exception as exc:
                    print(f"[ERROR astock_intraday_check] fetch_sina_5m_kline({sym}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                    klines_5m[sym] = []
            for c, fut in fut_notices.items():
                try:
                    notices[c] = fut.result()
                    notice_errs[c] = None
                except Exception as e:
                    notices[c] = []
                    notice_errs[c] = str(e)

    results = [
        analyze_one(
            c, quotes, klines, notices[c], notice_errs[c],
            strategy=args.strategy, xq_cnt=args.xq_cnt,
            d2_seal_ratio=args.d2_seal_ratio, sealed_board=sealed_flag,
            bars_5m=klines_5m.get(market_prefix(c) + c, []),
            risk7_cnt=args.risk7_cnt,
            hold_day=args.hold_day,
            reopen_cnt=args.reopen_cnt,
            vwap_streak=args.vwap_streak,
            now_hm=args.now_hm,
            buy_date=args.buy_date or None,
        )
        for c in codes
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.json:
        out_res = [_strip_bare_prices_from_result_json(r) for r in results] if args.broadcast_pct_only else results
        out_j = {"system_version": SYSTEM_VERSION, "elapsed_ms": round(elapsed_ms, 1), "results": out_res}
        if args.broadcast_pct_only:
            out_j["d4b_tail_traffic_light"] = _get_d4b_tail_traffic_light_safe()
        print(json.dumps(out_j, ensure_ascii=False, indent=2))
        return

    if args.broadcast_pct_only:
        d4b_tl = _get_d4b_tail_traffic_light_safe()
        for r in results:
            if "error" in r:
                print(f"[{r['code']}] 错误：{r['error']}")
                continue
            q = r["quote"]
            t10 = r["today_10d_100"]
            t30 = r["today_30d_200"]
            tm10 = r["tomorrow_10d_100_if_close_now"]
            prev_c_b = float(q.get("prev_close") or 0.0)
            hi_pct_b = ((float(q.get("high") or 0.0) / prev_c_b - 1.0) * 100.0) if prev_c_b > 0.0 else 0.0
            lo_pct_b = ((float(q.get("low") or 0.0) / prev_c_b - 1.0) * 100.0) if prev_c_b > 0.0 else 0.0
            print(
                f"【{r['code']} {r['name']}】现涨 {fmt_pct(q['pct'])} | 今开 {fmt_pct(q['open_pct'])} | "
                f"最高 {fmt_pct(hi_pct_b)} 最低 {fmt_pct(lo_pct_b)} | "
                f"换手 {q['turn_pct']:.2f}% 流值 {q['float_mcap_yi']:.1f}亿"
            )
            if t10:
                today_hit = "【今日涨停即触线】" if q["zt_price"] >= t10["p_hard"] else "【今日涨停安全】"
                print(
                    f"  · 今日10日100%异动（对标{r['benchmark']}，基准 {t10['base_day']}）："
                    f"100%硬线距昨收空间 {fmt_pct(t10['hard_vs_prev_pct'])} {today_hit}"
                )
            if t30:
                t30_hit = "【今日涨停触30日线】" if q["zt_price"] >= t30["p_hard"] else "【今日涨停未触30日线】"
                print(
                    f"  · 今日30日200%异动（基准 {t30['base_day']}）："
                    f"200%硬线距昨收空间 {fmt_pct(t30['hard_vs_prev_pct'])} {t30_hit}"
                )
            if tm10:
                sc_b = r.get("today_close_below_for_tmr_zt_safe")
                sc_pct_s = f"{fmt_pct((float(sc_b) / prev_c_b - 1.0) * 100.0)}" if (sc_b and prev_c_b > 0.0) else "未知%"
                print(
                    f"  · 明日10日100%预演（基准 {tm10['base_day']}）："
                    f"明日硬线距现价空间 {fmt_pct(tm10['hard_vs_prev_pct'])}（今日收盘涨幅不超 {sc_pct_s} 则明日涨停安全）"
                )
            if r["notice_error"]:
                print(f"  · 近10日同向普通异动公告：公告接口超时（{r['notice_error']}）")
            else:
                titles = "；".join(f"{n['notice_date']}" for n in r["recent_10d_abnormal_notices"]) or "无"
                print(f"  · 近10日普通异动公告次数：{r['recent_10d_notice_count']}次（日期：{titles}）")
            for adv in r.get("strategy_advice", []):
                print(f"  · 策略盯盘提醒：{_scrub_bare_prices_pct_only(adv)}")
        print(f"[尾盘四板红绿灯] {d4b_tl.get('light', 'GREEN_EMPTY')} | {d4b_tl.get('label', '')} | {d4b_tl.get('detail', '')}")
        print(f"[耗时 {elapsed_ms:.0f} 毫秒 · 纯百分比只读 | {SYSTEM_VERSION}]")
        return

    for r in results:
        if "error" in r:
            print(f"[{r['code']}] 错误：{r['error']}")
            continue
        q = r["quote"]
        t10 = r["today_10d_100"]
        t30 = r["today_30d_200"]
        tm10 = r["tomorrow_10d_100_if_close_now"]
        print(
            f"【{r['code']} {r['name']}】现价 {q['now']:.2f}元（{fmt_pct(q['pct'])}）| "
            f"今开 {q['open']:.2f}元（{fmt_pct(q['open_pct'])}）| 昨收 {q['prev_close']:.2f}元 | "
            f"涨停 {q['zt_price']:.2f}元 跌停 {q['dt_price']:.2f}元 | "
            f"买一 {q['bid1']:.2f}({q['bid1_vol']}手) 卖一 {q['ask1']:.2f}({q['ask1_vol']}手) | "
            f"换手 {q['turn_pct']:.2f}% 流值 {q['float_mcap_yi']:.1f}亿"
        )
        if t10:
            today_hit = "【今日涨停即触线】" if q["zt_price"] >= t10["p_hard"] else "【今日涨停安全】"
            print(
                f"  · 今日10日100%异动（对标{r['benchmark']}，基准 {t10['base_day']} 收 {t10['base_close']:.2f}元）："
                f"93%提前线 {t10['p_93']:.2f}元 | 98%线 {t10['p_98']:.2f}元 | "
                f"100%硬线 {t10['p_hard']:.2f}元（较昨收{fmt_pct(t10['hard_vs_prev_pct'])}）{today_hit}"
            )
        if t30:
            t30_hit = "【今日涨停触30日线】" if q["zt_price"] >= t30["p_hard"] else "【今日涨停未触30日线】"
            print(
                f"  · 今日30日200%异动（基准 {t30['base_day']} 收 {t30['base_close']:.2f}元）："
                f"200%硬线 {t30['p_hard']:.2f}元（较昨收{fmt_pct(t30['hard_vs_prev_pct'])}）{t30_hit}"
            )
        if tm10:
            print(
                f"  · 明日10日100%预演（基准 {tm10['base_day']} 收 {tm10['base_close']:.2f}元）："
                f"93%提前线 {tm10['p_93']:.2f}元 | 98%线 {tm10['p_98']:.2f}元 | "
                f"100%硬线 {tm10['p_hard']:.2f}元（今日收盘不超 {r['today_close_below_for_tmr_zt_safe']:.2f}元 则明日涨停也不触100%硬线）"
            )
        if r["notice_error"]:
            print(f"  · 近10日同向普通异动公告：公告接口超时（{r['notice_error']}）")
        else:
            titles = "；".join(f"{n['notice_date']}" for n in r["recent_10d_abnormal_notices"]) or "无"
            print(
                f"  · 近10日普通异动公告次数：{r['recent_10d_notice_count']}次（日期：{titles}；满4次触发同向严重异动）"
            )
        for adv in r.get("strategy_advice", []):
            if "🚨" in adv or "V23.2 20cm错杀 午后高点回撤破均价锁盈" in adv:
                print(f"\033[1;31m  · 策略盯盘提醒：{adv}\033[0m")
            else:
                print(f"  · 策略盯盘提醒：{adv}")
    print(f"[耗时 {elapsed_ms:.0f} 毫秒 · 纯只读 | {SYSTEM_VERSION}]")


if __name__ == "__main__":
    main()

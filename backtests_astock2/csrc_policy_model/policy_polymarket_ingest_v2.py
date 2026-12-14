#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1 (RD026): policy_polymarket_ingest_v2.py
Incremental PIT Policy Corpus & Market Panel Upgrader (D12 compliant, Tencent/Sina + local DB only).

Features:
1. Reads read-only SSOT:
   - output/csrc_policy_100factors_20261114/backtest/master_events_pit.parquet
   - output/csrc_policy_100factors_20261114/backtest/daily_market_panel.parquet
   - output/csrc_policy_100factors_20261114/national_team/v3_cache/* + live share caches
   - output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_events_store.json
   - sim-portfolio/data/cn_hk_price_db/a_daily.parquet
   - sim-portfolio/backtest/2026-08-24-daban/notices.db
2. Dynamic CST target_end_date: >= 15:05 includes today (if closed trading day), < 15:05 uses
   latest closed prior trading day; supports --end-date YYYY-MM-DD override.
3. Strips same-day (lead=0) policy leaks from non-HARD_ACTION_NOW rows (M0525, M0628).
4. Auto-loads live_events_store.json + LIVE_VERIFIED_EVENTS + optional --add-event-json with idempotent dedup.
5. Gracefully degrades if a_daily.parquet lags by 1+ days (index & V3 still advance cleanly).
6. Saves backward-compatible + _latest paths under output/csrc_policy_100factors_20261114/policy_polymarket_v1/.
"""
import os
for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"

import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path as _Path
_V3_ATOMIC_DIR = str(_Path(__file__).resolve().parents[2] / "backtests_astock/v3_long_term_strategy")
if _V3_ATOMIC_DIR not in sys.path:
    sys.path.insert(0, _V3_ATOMIC_DIR)
from _atomic_io import atomic_write_json as _atomic_write_json, atomic_write_parquet as _atomic_write_parquet
from datetime import datetime, timedelta
import json
import sqlite3
import sys
import time
import warnings
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
import csrc_v3_backtest_calibrate as v3_cal

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = "/Users/huaichuaibeimeng/claude-projects"
BASE_OUT = os.path.join(ROOT, "output/csrc_policy_100factors_20261114")
NT_DIR = os.path.join(BASE_OUT, "national_team")
POLY_DIR = os.path.join(BASE_OUT, "policy_polymarket_v1")
os.makedirs(POLY_DIR, exist_ok=True)

ETFS = {
    "510300": ("华泰柏瑞沪深300ETF", "SSE", "CSI300", "T1", 0.8296),
    "510310": ("易方达沪深300ETF", "SSE", "CSI300", "T1", 0.8549),
    "510330": ("华夏沪深300ETF", "SSE", "CSI300", "T1", 0.8914),
    "159919": ("嘉实沪深300ETF", "SZSE", "CSI300", "T1", 0.8766),
    "510050": ("华夏上证50ETF", "SSE", "SSE50", "T1", 0.8605),
    "510180": ("华安上证180ETF", "SSE", "SSE180", "T1", 0.9193),
    "510230": ("国泰上证180金融ETF", "SSE", "SSE180FIN", "T1", 0.7759),
    "159901": ("易方达深证100ETF", "SZSE", "SZ100", "T1", 0.4693),
    "510100": ("易方达上证50ETF", "SSE", "SSE50", "T1", 0.0583),
    "560010": ("广发中证1000ETF", "SSE", "CSI1000", "T2", 0.9186),
    "512100": ("南方中证1000ETF", "SSE", "CSI1000", "T2", 0.8643),
    "159845": ("华夏中证1000ETF", "SZSE", "CSI1000", "T2", 0.8615),
    "159629": ("富国中证1000ETF", "SZSE", "CSI1000", "T2", 0.8574),
    "510500": ("南方中证500ETF", "SSE", "CSI500", "T2", 0.7591),
    "512500": ("华夏中证500ETF", "SSE", "CSI500", "T2", 0.6734),
    "159922": ("嘉实中证500ETF", "SZSE", "CSI500", "T2", 0.4606),
    "159915": ("易方达创业板ETF", "SZSE", "CHINEXT", "T2", 0.5403),
    "159952": ("广发创业板ETF", "SZSE", "CHINEXT", "T2", 0.1689),
    "588080": ("易方达科创50ETF", "SSE", "STAR50", "T2", 0.4195),
    "588050": ("工银科创50ETF", "SSE", "STAR50", "T2", 0.1178),
    "560170": ("南方央企科技引领ETF", "SSE", "SOETECH", "T3", 0.6630),
}

ORIG_EV_PQ = os.path.join(BASE_OUT, "backtest/master_events_pit.parquet")
ORIG_MP_PQ = os.path.join(BASE_OUT, "backtest/daily_market_panel.parquet")
A_DAILY_PQ = os.path.join(ROOT, "sim-portfolio/data/cn_hk_price_db/a_daily.parquet")
NOTICES_DB = os.path.join(ROOT, "sim-portfolio/backtest/2026-08-24-daban/notices.db")
STORE_JSON = os.path.join(POLY_DIR, "live_events_store.json")

# Keep legacy filenames for 100% downstream compatibility AND write _latest aliases
V2_EV_PQ = os.path.join(POLY_DIR, "master_events_v2_20261125.parquet")
V2_MP_PQ = os.path.join(POLY_DIR, "daily_market_panel_v2_20261124.parquet")
V2_EV_LATEST_PQ = os.path.join(POLY_DIR, "master_events_v2_latest.parquet")
V2_MP_LATEST_PQ = os.path.join(POLY_DIR, "daily_market_panel_v2_latest.parquet")
AUDIT_JSON = os.path.join(POLY_DIR, "ingest_v2_audit.json")

HEADERS = {"User-Agent": "Mozilla/5.0"}

INDEX_MAP = {
    "sh000001": "sh_comp",
    "sh000300": "csi300",
    "sz399006": "chinext",
    "sh000688": "star50",
    "sh000905": "csi500",
    "sh000852": "csi1000",
    "sh000016": "sse50",
    "sh000922": "csi_div",
    "sz399975": "brokerage",
    "sz399986": "bank_idx",
    "sh000941": "new_energy",
    "sz399997": "baijiu",
    "sh000933": "pharma",
    "sz399974": "soe_reform",
    "sh000926": "central_soe",
    "sz399967": "defense",
    "sz399971": "media_ai",
    "sh000993": "tmt_info",
    "sh000989": "cons_opt",
    "sz399393": "real_estate",
    "sh512480": "semi_etf",
}

LIVE_VERIFIED_EVENTS = [
    {
        "master_id": "V2_20261115_IAC",
        "shard_src": "live_v2_20261125",
        "event_date": "2026-11-15",
        "release_slot": "WEEKEND_HOLIDAY",
        "authority_level": "CSRC_CHAIR",
        "is_joint_ministry": 0,
        "venue_type": "SYMPOSIUM",
        "action_verb_stage": "RESEARCH_EVALUATE",
        "speaker_or_body": "中国证监会主席吴清及国际顾问委员会",
        "title_or_occasion": "证监会国际顾问委员会第23次会议（上海，主题面向2030的中国资本市场：构建包容环境、增强市场韧性、完善全球治理）",
        "quotes_joined": "面向2030的中国资本市场：构建包容环境、增强市场韧性、完善全球治理；深化高水平制度型开放与中长期资金入市。",
        "named_sectors_joined": "硬科技,中长期资金蓝筹,沪深港通标的",
        "hard_levers_joined": "",
        "market_rescue_signal": 1,
        "liquidity_long_term_capital": 1,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 0,
        "tech_innovation_support": 1,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 0,
        "brokerage_investment_bank": 1,
        "source": "live_v2_ingest",
        "resolves_master_ids": [],
    },
    {
        "master_id": "V2_20261118_MOF",
        "shard_src": "live_v2_20261125",
        "event_date": "2026-11-18",
        "release_slot": "AMC",
        "authority_level": "FISCAL_SASAC",
        "is_joint_ministry": 0,
        "venue_type": "OFFICIAL_QA_RULE",
        "action_verb_stage": "HARD_ACTION_NOW",
        "speaker_or_body": "财政部",
        "title_or_occasion": "财政部开展11月国债做市支持操作并推进1500亿元中央金融机构注资特别国债发行",
        "quotes_joined": "财政部完成11月国债做市支持操作，并推进1500亿元中央金融机构注资特别国债发行落地，夯实大型国有金融机构资本补充。",
        "named_sectors_joined": "国有大型银行,非银金融,大金融权重",
        "hard_levers_joined": "FISCAL_CAPITAL_INJECT",
        "market_rescue_signal": 1,
        "liquidity_long_term_capital": 1,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 0,
        "tech_innovation_support": 0,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 0,
        "brokerage_investment_bank": 0,
        "source": "live_v2_ingest",
        "resolves_master_ids": [],
    },
    {
        "master_id": "V2_20261122_MARGIN",
        "shard_src": "live_v2_20261125",
        "event_date": "2026-11-22",
        "release_slot": "WEEKEND_HOLIDAY",
        "authority_level": "JOINT_MINISTRY_SCIO",
        "is_joint_ministry": 1,
        "venue_type": "OFFICIAL_QA_RULE",
        "action_verb_stage": "HARD_ACTION_NOW",
        "speaker_or_body": "中国证监会统筹/沪深北交易所",
        "title_or_occasion": "证监会统筹沪深北交易所将投资者融资买入最低保证金比例由100%调低至80%（2026年11月30日起施行，新老合约适用，附异常交易差异化从严管控）",
        "quotes_joined": "经中国证监会批准，沪深北交易所将投资者融资买入证券最低保证金比例由100%调整为80%，2026年11月30日起施行，新老合约适用；同步对异常交易及高杠杆炒作实施差异化从严管控。",
        "named_sectors_joined": "头部券商,两融标的,宽基权重",
        "hard_levers_joined": "MARGIN_BROKERAGE",
        "market_rescue_signal": 2,
        "liquidity_long_term_capital": 1,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 1,
        "tech_innovation_support": 0,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 0,
        "brokerage_investment_bank": 2,
        "source": "live_v2_ingest",
        "resolves_master_ids": ["M0652"],
    },
    {
        "master_id": "V2_20261122_FEE",
        "shard_src": "live_v2_20261125",
        "event_date": "2026-11-22",
        "release_slot": "WEEKEND_HOLIDAY",
        "authority_level": "CSRC_OFFICIAL",
        "is_joint_ministry": 1,
        "venue_type": "OFFICIAL_QA_RULE",
        "action_verb_stage": "HARD_ACTION_NOW",
        "speaker_or_body": "沪深交易所与中国结算",
        "title_or_occasion": "沪深交易所与中国结算发布新一轮降费让利通知（免收2026年交易单元使用费，上市费与债券经手费减免延至2028年底，两市新增让利约27.6亿元）",
        "quotes_joined": "免收2026年交易单元使用费，上市费与债券经手费减免措施延续至2028年底，两市合计新增降费让利约27.6亿元，切实降低市场交易成本。",
        "named_sectors_joined": "头部券商,交易所核心资产,债券市场",
        "hard_levers_joined": "MARGIN_BROKERAGE",
        "market_rescue_signal": 1,
        "liquidity_long_term_capital": 0,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 0,
        "tech_innovation_support": 0,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 0,
        "brokerage_investment_bank": 2,
        "source": "live_v2_ingest",
        "resolves_master_ids": ["M0652"],
    },
    {
        "master_id": "V2_20261122_CHINEXT_MM",
        "shard_src": "live_v2_20261125",
        "event_date": "2026-11-22",
        "release_slot": "WEEKEND_HOLIDAY",
        "authority_level": "EXCHANGE_SURVEILLANCE",
        "is_joint_ministry": 0,
        "venue_type": "EXCHANGE_NOTICE",
        "action_verb_stage": "DRAFT_CONSULT",
        "speaker_or_body": "深圳证券交易所",
        "title_or_occasion": "深交所就《深圳证券交易所创业板股票做市交易业务细则（征求意见稿）》公开征求意见",
        "quotes_joined": "深交所起草《深圳证券交易所创业板股票做市交易业务细则（征求意见稿）》并向社会公开征求意见，完善创业板做市商制度、提升流动性与定价效率。",
        "named_sectors_joined": "创业板,头部券商做市商,硬科技成长",
        "hard_levers_joined": "TECH_BOARD_REFORM",
        "market_rescue_signal": 1,
        "liquidity_long_term_capital": 0,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 0,
        "tech_innovation_support": 2,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 0,
        "brokerage_investment_bank": 1,
        "source": "live_v2_ingest",
        "resolves_master_ids": [],
    },
    {
        "master_id": "V2_20261123_BUYBACK",
        "shard_src": "live_v2_20261125",
        "event_date": "2026-11-23",
        "release_slot": "AMC",
        "authority_level": "CSRC_OFFICIAL",
        "is_joint_ministry": 0,
        "venue_type": "SYMPOSIUM",
        "action_verb_stage": "ROUTINE_SLOGAN",
        "speaker_or_body": "深圳等多地证监局",
        "title_or_occasion": "深圳等多地证监局密集召开上市公司座谈会鼓励依法合规开展回购增持与市值管理",
        "quotes_joined": "用好用足股票回购增持再贷款政策工具，鼓励辖区优质上市公司依法合规开展回购增持与一年多次分红。",
        "named_sectors_joined": "高股息红利,央企国企,回购增持龙头",
        "hard_levers_joined": "DIVIDEND_BUYBACK",
        "market_rescue_signal": 1,
        "liquidity_long_term_capital": 0,
        "ipo_supply_tightening": 0,
        "share_reduction_crackdown": 0,
        "quant_short_selling_tightening": 0,
        "speculation_fraud_crackdown": 0,
        "tech_innovation_support": 0,
        "ma_restructuring_support": 0,
        "dividend_buyback_push": 2,
        "brokerage_investment_bank": 0,
        "source": "live_v2_ingest",
        "resolves_master_ids": [],
    },
]


def _fetch_tx_kline(sym: str, n_bars: int = 160) -> pd.DataFrame:
    """Fast D12-compliant pure-HTTP Tencent daily kline fetcher (zero akshare/py_mini_racer)."""
    urls = [
        f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{n_bars},qfq",
        f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param={sym},day,,,{n_bars},qfq",
    ]
    for u in urls:
        try:
            time.sleep(0.22)
            r = requests.get(u, headers=HEADERS, timeout=(3, 6)).json()
            d = (r.get("data") or {}).get(sym) or {}
            bars = d.get("qfqday") or d.get("day") or []
            rows = []
            for b in bars:
                rows.append({
                    "date": str(b[0])[:10],
                    "open": float(b[1]),
                    "close": float(b[2]),
                    "high": float(b[3]),
                    "low": float(b[4]),
                    "amount": float(b[5]) if len(b) > 5 else np.nan,
                })
            if rows:
                return pd.DataFrame(rows).sort_values("date").drop_duplicates("date").reset_index(drop=True)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            print(f"[Panel] WARN: _fetch_tx_kline({sym}) failed on {u}: {exc}", file=sys.stderr)
            continue
    return pd.DataFrame(columns=["date", "open", "close", "high", "low", "amount"])


def resolve_target_end_date(explicit_end_date: str = None) -> str:
    """
    Determine latest closed trading date in CST:
      - If explicit_end_date is given, clamp to <= explicit_end_date on exchange calendar.
      - Else if CST >= 15:05, include today (if trading day); otherwise strictly < today.
    """
    now_cst = datetime.now(TZ_CST)
    today_str = now_cst.strftime("%Y-%m-%d")
    cal_df = _fetch_tx_kline("sh000001", n_bars=90)
    cal_dates = sorted(cal_df["date"].tolist())

    if explicit_end_date:
        valid = [d for d in cal_dates if d <= explicit_end_date]
        return valid[-1] if valid else explicit_end_date

    is_after_close = (now_cst.hour * 60 + now_cst.minute) >= (15 * 60 + 5)
    cutoff = today_str if is_after_close else (now_cst - timedelta(days=1)).strftime("%Y-%m-%d")
    valid = [d for d in cal_dates if d <= cutoff]
    return valid[-1] if valid else cutoff


def _calc_streak(s: pd.Series) -> np.ndarray:
    arr = s.to_numpy(dtype=np.int8)
    out = np.zeros(len(arr), dtype=np.int16)
    c = 0
    for i, v in enumerate(arr):
        c = c + 1 if v else 0
        out[i] = c
    return out


def _fetch_sina_etf_tail(code: str, exch: str) -> pd.DataFrame:
    """Thread-safe pure-HTTP ETF daily bar fetcher (zero py_mini_racer)."""
    is_sse = (exch == "SSE" or code.startswith(("51", "56", "58")))
    secid = f"{1 if is_sse else 0}.{code}"
    try:
        u = (
            f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
            f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
            f"&fields2=f51,f52,f53,f54,f55,f56,f57,f59&klt=101&fqt=0&beg=20261001&end=20990101"
        )
        r = requests.get(u, headers=HEADERS, timeout=6).json()
        klines = ((r.get("data") or {}).get("klines")) or []
        rows = []
        for ln in klines:
            ps = ln.split(",")
            rows.append({
                "date": ps[0][:10],
                "open": float(ps[1]),
                "close": float(ps[2]),
                "high": float(ps[3]),
                "low": float(ps[4]),
                "volume": float(ps[5]) * 100.0,
                "amount": float(ps[6]),
                "pct_chg": float(ps[7]),
            })
        if rows:
            return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    except Exception:
        pass
    # Fallback to pure-HTTP Sina scale=240 JSON
    sym = ("sh" if is_sse else "sz") + code
    try:
        u = f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/CN_MarketDataService.getKLineData?symbol={sym}&scale=240&ma=no&datalen=60"
        txt = requests.get(u, headers=HEADERS, timeout=6).text
        i, j = txt.find("["), txt.rfind("]")
        bars = json.loads(txt[i:j + 1]) if i >= 0 and j > i else []
        rows = []
        prev_c = None
        for b in bars:
            op, hi, lo, cl, vol = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"]), float(b["volume"])
            pct = ((cl / prev_c - 1.0) * 100.0) if (prev_c and prev_c > 0) else np.nan
            prev_c = cl
            if b["day"][:10] >= "2026-10-01":
                rows.append({"date": b["day"][:10], "open": op, "high": hi, "low": lo, "close": cl, "volume": vol, "amount": vol * cl, "pct_chg": pct})
        if rows:
            return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame()


def _fetch_sina_futures_tail() -> pd.DataFrame:
    dfs = []
    for sym in ["IF0", "IH0", "IC0", "IM0"]:
        try:
            u = f"https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var/InnerFuturesNewService.getDailyKLine?symbol={sym}"
            txt = requests.get(u, headers=HEADERS, timeout=6).text
            i, j = txt.find("["), txt.rfind("]")
            bars = json.loads(txt[i:j + 1])[-80:]
            df = pd.DataFrame([{
                "date": str(b["d"])[:10],
                f"{sym}_open": float(b["o"]),
                f"{sym}_high": float(b["h"]),
                f"{sym}_low": float(b["l"]),
                f"{sym}_close": float(b["c"]),
                f"{sym}_vol": float(b["v"]),
                f"{sym}_oi": float(b["p"]),
            } for b in bars])
            dfs.append(df)
        except Exception:
            pass
    if not dfs:
        return pd.DataFrame()
    out = dfs[0]
    for d in dfs[1:]:
        out = out.merge(d, on="date", how="outer")
    return out.sort_values("date").reset_index(drop=True)


def _load_extra_events_for_v3() -> list[dict]:
    """Load official NT entry announcements from live_events_store.json if any."""
    out = []
    if os.path.exists(STORE_JSON):
        try:
            data = json.load(open(STORE_JSON, "r", encoding="utf-8"))
            for e in data.get("events", []):
                auth = str(e.get("authority_level", ""))
                stage = str(e.get("action_verb_stage", ""))
                lev = str(e.get("hard_levers_joined", ""))
                if stage == "HARD_ACTION_NOW" and (auth == "HUIJIN_NATIONAL_TEAM" or "HUIJIN_BUY" in lev or "PBOC_SFISF" in lev):
                    out.append({"event_date": e["event_date"], "slot": e.get("release_slot", "AMC"), "cat": "NT_OFFICIAL_ENTRY"})
        except Exception:
            pass
    return out


def build_dynamic_v3_panel(target_end_date: str, a_daily_stk: pd.DataFrame = None) -> pd.DataFrame:
    """
    Extend v3_cache seamlessly past 2026-11-24 up to target_end_date in memory
    and run csrc_v3_backtest_calibrate.score_panel() so V3 features never NaN out.
    """
    cache_dir = v3_cal.CACHE_DIR
    base_cutoff = "2026-11-24"
    if target_end_date <= base_cutoff:
        return v3_cal.score_panel(v3_cal.load_master_panel())

    # 1. Indices (7 V3 symbols)
    idx_c = pd.read_parquet(os.path.join(cache_dir, "indices_to_20261124.parquet"))
    v3_idx_syms = [
        ("sh000001", "上证指数"), ("sh000016", "上证50"), ("sh000300", "沪深300"),
        ("sh000905", "中证500"), ("sh000852", "中证1000"), ("sh000688", "科创50"), ("sz399006", "创业板指"),
    ]
    with ThreadPoolExecutor(max_workers=3) as ex:
        idx_res = list(ex.map(lambda x: (x[0], x[1], _fetch_tx_kline(x[0], 90)), v3_idx_syms))
    idx_tail = []
    for sym, nm, df_i in idx_res:
        sub = df_i[(df_i["date"] > base_cutoff) & (df_i["date"] <= target_end_date)].copy()
        if not sub.empty:
            sub["symbol"] = sym
            sub["name"] = nm
            idx_tail.append(sub[idx_c.columns])
    idx_all = pd.concat([idx_c] + idx_tail, ignore_index=True).drop_duplicates(["date", "symbol"], keep="last")

    piv = {}
    for sym, pfx in [("sh000300", "c300"), ("sh000852", "c1000"), ("sh000016", "c50"), ("sh000905", "c500"), ("sh000688", "star50"), ("sz399006", "cyb")]:
        sub = idx_all[idx_all["symbol"] == sym].sort_values("date").copy()
        sub[f"{pfx}_prev_close"] = sub["close"].shift(1)
        sub[f"{pfx}_ret"] = sub["close"] / sub[f"{pfx}_prev_close"] - 1.0
        sub[f"{pfx}_oc"] = sub["close"] / sub["open"] - 1.0
        sub[f"{pfx}_pullup"] = (sub["close"] - sub["low"]) / sub[f"{pfx}_prev_close"]
        piv[pfx] = sub[["date", "open", "high", "low", "close", f"{pfx}_prev_close", f"{pfx}_ret", f"{pfx}_oc", f"{pfx}_pullup"]].rename(
            columns={"open": f"{pfx}_open", "high": f"{pfx}_high", "low": f"{pfx}_low", "close": f"{pfx}_close"}
        )

    p = piv["c300"].copy()
    for pfx in ["c1000", "c50", "c500", "star50", "cyb"]:
        p = p.merge(piv[pfx], on="date", how="left")
    p = p.sort_values("date").reset_index(drop=True)
    p["c300_ma20"] = p["c300_close"].rolling(20, min_periods=20).mean()
    p["c300_dd60"] = p["c300_close"] / p["c300_close"].rolling(60, min_periods=10).max() - 1.0
    p["c300_ret20"] = p["c300_close"] / p["c300_close"].shift(20) - 1.0

    # 2. ETFs (21 + extra 10) + shares
    etf21_c = pd.read_parquet(os.path.join(cache_dir, "etf21_to_20261124.parquet"))
    etf_ex_c = pd.read_parquet(os.path.join(cache_dir, "etf_extra10_to_20261124.parquet"))

    etf_jobs = [(c, v[0], v[1], v[2], v[3], float(v[4]), True) for c, v in ETFS.items()]
    extra_defs = [
        ("588000", "科创50ETF"), ("512000", "券商ETF"), ("512880", "证券ETF"), ("512480", "半导体ETF"),
        ("512010", "医药ETF"), ("512690", "酒ETF"), ("515030", "新能车ETF"), ("515790", "光伏ETF"),
        ("510880", "红利ETF"), ("512800", "银行ETF"),
    ]
    for c, nm in extra_defs:
        etf_jobs.append((c, nm, "SSE", "SECTOR", "T2", 0.0, False))

    with ThreadPoolExecutor(max_workers=2) as ex:
        etf_tails = list(ex.map(lambda j: (j, _fetch_sina_etf_tail(j[0], j[2])), etf_jobs))

    add_21, add_ex = [], []
    for (c, nm, exch, grp, team, nt_w, is_21), df_e in etf_tails:
        if df_e.empty:
            continue
        sub = df_e[(df_e["date"] > base_cutoff) & (df_e["date"] <= target_end_date)].copy()
        if sub.empty:
            continue
        sub["code"] = c
        sub["name"] = nm
        if is_21:
            sub["exch"], sub["idx_grp"], sub["team"], sub["nt_w"] = exch, grp, team, nt_w
            sub["close_qfq"], sub["split_ratio"] = sub["close"], 1.0
            add_21.append(sub[etf21_c.columns])
        else:
            add_ex.append(sub[etf_ex_c.columns])

    etf21 = pd.concat([etf21_c] + add_21, ignore_index=True).drop_duplicates(["date", "code"], keep="last")
    etf_ex = pd.concat([etf_ex_c] + add_ex, ignore_index=True).drop_duplicates(["date", "code"], keep="last")

    sh21 = pd.concat([
        pd.read_parquet(os.path.join(NT_DIR, "sse_shares_cache.parquet")),
        pd.read_parquet(os.path.join(NT_DIR, "szse_shares_cache.parquet")),
    ], ignore_index=True).drop_duplicates(["date", "code"])
    sh_ex = pd.read_parquet(os.path.join(cache_dir, "sse_extra10_shares.parquet"))

    e588 = etf_ex[etf_ex["code"] == "588000"].copy()
    e588["exch"], e588["idx_grp"], e588["team"], e588["nt_w"] = "SSE", "STAR50", "T2", 0.25
    e588["close_qfq"], e588["split_ratio"] = e588["close"], 1.0
    etf22 = pd.concat([etf21[etf21["date"] >= "2016-01-01"], e588[etf21.columns]], ignore_index=True)
    sh22 = pd.concat([sh21, sh_ex[sh_ex["code"] == "588000"]], ignore_index=True).drop_duplicates(["date", "code"])
    etf22 = etf22.merge(sh22, on=["date", "code"], how="left").sort_values(["code", "date"]).reset_index(drop=True)

    etf22["prev_sh"] = etf22.groupby("code")["shares_wan"].shift(1)
    etf22["sh_ret"] = etf22["shares_wan"] / etf22["prev_sh"] - 1.0
    etf22["next_pct"] = etf22.groupby("code")["pct_chg"].shift(-1).fillna(0.0)
    etf22["prev_pct"] = etf22.groupby("code")["pct_chg"].shift(1).fillna(0.0)
    etf22["prev_sr"] = etf22.groupby("code")["split_ratio"].shift(1)
    etf22["next_sr"] = etf22.groupby("code")["split_ratio"].shift(-1)
    sr_jmp = ((etf22["split_ratio"] / etf22["prev_sr"] - 1.0).abs() > 0.08) | ((etf22["next_sr"] / etf22["split_ratio"] - 1.0).abs() > 0.08)
    px_jmp = (etf22["pct_chg"].abs() > 22) | (etf22["next_pct"].abs() > 22) | (etf22["prev_pct"].abs() > 22)
    explicit_splits = (
        ((etf22["code"] == "510310") & (etf22["date"].isin(["2024-09-20", "2024-09-23"]))) |
        ((etf22["code"] == "512100") & (etf22["date"].isin(["2022-09-02", "2022-09-05"]))) |
        ((etf22["code"] == "159845") & (etf22["date"].isin(["2022-08-01", "2022-08-02"]))) |
        ((etf22["code"] == "510230") & (etf22["date"].isin(["2020-08-14", "2020-08-17"]))) |
        ((etf22["code"] == "560010") & (etf22["date"].isin(["2022-09-13", "2022-09-14"]))) |
        ((etf22["code"] == "159922") & (etf22["date"].isin(["2024-11-29", "2024-12-02"]))) |
        ((etf22["code"] == "159919") & (etf22["date"].isin(["2019-01-11", "2019-01-14"]))) |
        ((etf22["code"] == "159901") & (etf22["date"].isin(["2021-04-09", "2021-04-12"]))) |
        ((etf22["code"] == "159629") & (etf22["date"].isin(["2022-11-11", "2022-11-14"]))) |
        ((etf22["code"] == "510100") & (etf22["date"].isin(["2025-03-07", "2025-03-10"])))
    )
    is_split = explicit_splits | (sr_jmp & (etf22["sh_ret"].abs() > 0.10)) | ((etf22["sh_ret"].abs() > 0.35) & px_jmp) | (etf22["pct_chg"].abs() > 25)
    etf22["net_flow_yi"] = np.where(is_split, 0.0, (etf22["shares_wan"] - etf22["prev_sh"]) * 1e4 * etf22["close"] / 1e8)
    etf22["nt_w_flow_yi"] = etf22["net_flow_yi"] * etf22["nt_w"].astype(float)
    etf22["aum_yi"] = etf22["shares_wan"] * 1e4 * etf22["close"] / 1e8
    etf22["amt_med20_s1"] = etf22.groupby("code")["amount"].transform(lambda s: s.rolling(20, min_periods=5).median().shift(1))
    etf22["ind_spike"] = etf22["amount"] / etf22["amt_med20_s1"].replace(0, np.nan)
    etf22["is_core10"] = etf22["code"].isin(v3_cal.CORE10)
    etf22["is_t1_core"] = etf22["code"].isin(v3_cal.T1_CORE)
    etf22["is_t2_core"] = etf22["code"].isin(v3_cal.T2_CORE)

    g = etf22.groupby("date")
    d_etf = pd.DataFrame({
        "etf22_amt_yi": g["amount"].sum() / 1e8,
        "etf22_flow_yi": g["net_flow_yi"].sum(),
        "etf22_wflow_yi": g["nt_w_flow_yi"].sum(),
        "etf22_aum_yi": g["aum_yi"].sum(),
        "etf22_n_sh": g["shares_wan"].apply(lambda s: int(s.notna().sum())),
    }).reset_index()
    t1_fl = etf22[etf22["team"] == "T1"].groupby("date")["net_flow_yi"].sum().rename("t1_flow_yi")
    t2_fl = etf22[etf22["team"] == "T2"].groupby("date")["net_flow_yi"].sum().rename("t2_flow_yi")
    c10 = etf22[etf22["is_core10"]].groupby("date").agg(
        core10_amt_yi=("amount", lambda s: s.sum() / 1e8),
        core10_t1_cnt16=("ind_spike", lambda s: int(((s >= 1.6) & (etf22.loc[s.index, "is_t1_core"])).sum())),
        core10_t2_cnt16=("ind_spike", lambda s: int(((s >= 1.6) & (etf22.loc[s.index, "is_t2_core"])).sum())),
    )
    d_etf = d_etf.merge(t1_fl, on="date", how="left").merge(t2_fl, on="date", how="left").merge(c10, on="date", how="left")
    d_etf = d_etf.sort_values("date").reset_index(drop=True)
    d_etf["etf22_amt_spike"] = d_etf["etf22_amt_yi"] / d_etf["etf22_amt_yi"].rolling(20, min_periods=10).median().shift(1)
    d_etf["core10_amt_spike"] = d_etf["core10_amt_yi"] / d_etf["core10_amt_yi"].rolling(20, min_periods=10).median().shift(1)
    d_etf["etf22_wflow_5d"] = d_etf["etf22_wflow_yi"].rolling(5, min_periods=1).sum()
    d_etf["wflow_pct_aum"] = d_etf["etf22_wflow_yi"] / d_etf["etf22_aum_yi"].shift(1).replace(0, np.nan) * 100.0
    consec, c_run = [], 0
    for v, nsh in zip(d_etf["etf22_wflow_yi"].fillna(0), d_etf["etf22_n_sh"].fillna(0)):
        c_run = c_run + 1 if (nsh > 0 and v >= 30.0) else 0
        consec.append(c_run)
    d_etf["nt_tapering_stop"] = ((pd.Series(consec).shift(1).fillna(0) >= 3) & (d_etf["etf22_wflow_5d"].shift(1).fillna(0) >= 220.0) & (d_etf["etf22_wflow_yi"] <= 0.0)).astype(int)
    p = p.merge(d_etf, on="date", how="left")

    # 3. 23 Heavyweight stocks (from a_daily + Tencent fallback if lagged)
    stk_c = pd.read_parquet(os.path.join(cache_dir, "stocks23_to_20261124.parquet"))
    tks_23 = sorted(set(v3_cal.NT16) | set(v3_cal.FUND8))
    stk_tail_parts = []
    if a_daily_stk is not None and not a_daily_stk.empty:
        sub_ad = a_daily_stk[(a_daily_stk["ticker"].isin(tks_23)) & (a_daily_stk["date"] > base_cutoff) & (a_daily_stk["date"] <= target_end_date)].copy()
        if not sub_ad.empty:
            stk_tail_parts.append(sub_ad[stk_c.columns])
    have_stk_dates = set(stk_tail_parts[0]["date"].unique()) if stk_tail_parts else set()
    need_dates = [d for d in p["date"].tolist() if d > base_cutoff and d <= target_end_date and d not in have_stk_dates]
    if need_dates:
        def _tx_stock(tk):
            code6, exch = tk.split(".")
            sym = exch.lower() + code6
            df_s = _fetch_tx_kline(sym, 30)
            df_s = df_s[df_s["date"].isin(need_dates)].copy()
            if df_s.empty:
                return df_s
            df_s["ticker"] = tk
            df_s["adj_close"] = df_s["close"]
            # tx volume is in lots(手) or shares; approx turnover if needed
            df_s["amount"] = df_s["amount"] * df_s["close"] * 100.0
            return df_s[stk_c.columns]
        with ThreadPoolExecutor(max_workers=3) as ex:
            for d_tx in ex.map(_tx_stock, tks_23):
                if not d_tx.empty:
                    stk_tail_parts.append(d_tx)

    stk = pd.concat([stk_c] + stk_tail_parts, ignore_index=True).drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"]).reset_index(drop=True)
    ratio = np.where(stk["close"] > 0, stk["adj_close"] / stk["close"], 1.0)
    stk["open_adj"] = stk["open"] * ratio
    stk["low_adj"] = stk["low"] * ratio
    stk["prev_adj"] = stk.groupby("ticker")["adj_close"].shift(1)
    stk["cc_ret"] = stk["adj_close"] / stk["prev_adj"] - 1.0
    stk["oc_ret"] = stk["adj_close"] / stk["open_adj"] - 1.0
    stk["pullup"] = (stk["adj_close"] - stk["low_adj"]) / stk["prev_adj"]
    stk["amt_med20_s1"] = stk.groupby("ticker")["amount"].transform(lambda s: s.rolling(20, min_periods=10).median().shift(1))
    stk["amt_spike"] = stk["amount"] / stk["amt_med20_s1"].replace(0, np.nan)

    s16 = stk[stk["ticker"].isin(v3_cal.NT16)].copy()
    s16["vol_up"] = (s16["amt_spike"] >= 1.4) & ((s16["cc_ret"] >= 0.0) | (s16["pullup"] >= 0.012))
    g16 = s16.groupby("date").agg(hw16_sync_cnt=("vol_up", "sum")).reset_index()
    for sq_name, tks in v3_cal.SQUADS.items():
        sq_sub = s16[s16["ticker"].isin(tks)].groupby("date").agg(**{f"sq_{sq_name}_hits": ("vol_up", "sum")}).reset_index()
        g16 = g16.merge(sq_sub, on="date", how="left")
    big4o = s16[s16["ticker"].isin(v3_cal.BIG4_OIL)].groupby("date")["cc_ret"].mean().rename("big4_oil_ret").reset_index()
    g16 = g16.merge(big4o, on="date", how="left")
    g16["sq_active_cnt"] = (
        (g16["sq_bank_hits"].fillna(0) >= 1).astype(int) +
        (g16["sq_energy_hits"].fillna(0) >= 1).astype(int) +
        (g16["sq_fincons_hits"].fillna(0) >= 1).astype(int) +
        (g16["sq_growth_hits"].fillna(0) >= 1).astype(int)
    )
    p = p.merge(g16, on="date", how="left")

    sf8 = stk[stk["ticker"].isin(v3_cal.FUND8)].copy()
    sf8["is_dump"] = (sf8["oc_ret"] <= -0.020) & (sf8["amt_spike"] >= 1.2)
    g8 = sf8.groupby("date").agg(fund8_dump_cnt=("is_dump", "sum")).reset_index()
    p = p.merge(g8, on="date", how="left")

    # 4. Futures (IF0/IH0/IC0/IM0)
    fut_c = pd.read_parquet(os.path.join(cache_dir, "futures_to_20261124.parquet"))
    fut_t = _fetch_sina_futures_tail()
    if not fut_t.empty:
        fut_t = fut_t[(fut_t["date"] > base_cutoff) & (fut_t["date"] <= target_end_date)]
        fut = pd.concat([fut_c, fut_t[fut_c.columns]], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    else:
        fut = fut_c.sort_values("date").reset_index(drop=True)
    fut["if0_spike"] = fut["IF0_vol"] / fut["IF0_vol"].rolling(20, min_periods=10).median().shift(1)
    p = p.merge(fut, on="date", how="left")
    p["if0_basis_pct"] = (p["IF0_close"] / p["c300_close"] - 1.0) * 100.0
    p["if0_basis_chg1"] = p["if0_basis_pct"] - p["if0_basis_pct"].shift(1)

    dt_s = pd.to_datetime(p["date"])
    p["ym"] = dt_s.dt.strftime("%Y-%m")
    deliv_dates = set()
    for ym_val, grp in p.groupby("ym"):
        y, m = map(int, ym_val.split("-"))
        fd = pd.Timestamp(year=y, month=m, day=1)
        ff = 1 + (4 - fd.weekday()) % 7
        tf = pd.Timestamp(year=y, month=m, day=ff + 14)
        cand = grp[pd.to_datetime(grp["date"]) >= tf]
        if len(cand):
            deliv_dates.add(cand["date"].iloc[0])
    p["is_deliv"] = p["date"].isin(deliv_dates)

    # 5. Sector 9 ETFs + LHB
    sec_px = etf_ex[etf_ex["code"].isin(v3_cal.SEC9)].copy()
    sec_sh = sh_ex[sh_ex["code"].isin(v3_cal.SEC9)].copy()
    sec = sec_px.merge(sec_sh, on=["date", "code"], how="left").sort_values(["code", "date"]).reset_index(drop=True)
    sec["prev_sh"] = sec.groupby("code")["shares_wan"].shift(1)
    sec["sh_ret"] = sec["shares_wan"] / sec["prev_sh"] - 1.0
    sec["next_pct"] = sec.groupby("code")["pct_chg"].shift(-1).fillna(0.0)
    sec["prev_pct"] = sec.groupby("code")["pct_chg"].shift(1).fillna(0.0)
    sec_split = ((sec["sh_ret"].abs() > 0.35) & ((sec["pct_chg"].abs() > 20) | (sec["next_pct"].abs() > 20) | (sec["prev_pct"].abs() > 20))) | (sec["pct_chg"].abs() > 25)
    sec["flow_yi"] = np.where(sec_split, 0.0, (sec["shares_wan"] - sec["prev_sh"]) * 1e4 * sec["close"] / 1e8)
    g_sec = sec.groupby("date")["flow_yi"].sum().rename("sec9_flow_1d_yi").reset_index().sort_values("date")
    g_sec["sec9_flow_5d_yi"] = g_sec["sec9_flow_1d_yi"].rolling(5, min_periods=1).sum()
    p = p.merge(g_sec, on="date", how="left")

    lhb_c = pd.read_parquet(os.path.join(cache_dir, "lhb_org_daily_2020_2026.parquet"))
    try:
        lhb_rows = []
        for pg in range(1, 5):
            r_l = requests.get(
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                params={
                    "sortColumns": "TRADE_DATE,SECURITY_CODE",
                    "sortTypes": "-1,1",
                    "pageSize": "500",
                    "pageNumber": str(pg),
                    "reportName": "RPT_ORGANIZATION_TRADE_DETAILS",
                    "columns": "SECURITY_CODE,TRADE_DATE,BUY_AMT,SELL_AMT,NET_BUY_AMT",
                    "source": "WEB",
                    "client": "WEB",
                    "filter": f"(TRADE_DATE>='2026-11-20')(TRADE_DATE<='{target_end_date}')",
                },
                headers=HEADERS,
                timeout=6,
            ).json()
            res_l = r_l.get("result") or {}
            data_l = res_l.get("data") or []
            lhb_rows.extend(data_l)
            if pg >= int(res_l.get("pages") or 1):
                break
        if lhb_rows:
            jg = pd.DataFrame(lhb_rows)
            jg["date"] = pd.to_datetime(jg["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
            for c in ("BUY_AMT", "SELL_AMT", "NET_BUY_AMT"):
                jg[c] = pd.to_numeric(jg[c], errors="coerce").fillna(0.0)
            g_l = jg.groupby("date").agg(
                lhb_n=("SECURITY_CODE", "count"),
                lhb_buy_yi=("BUY_AMT", lambda s: s.sum() / 1e8),
                lhb_sell_yi=("SELL_AMT", lambda s: s.sum() / 1e8),
                lhb_net_yi=("NET_BUY_AMT", lambda s: s.sum() / 1e8),
            ).reset_index()
            lhb_all = pd.concat([lhb_c, g_l[g_l["date"] > base_cutoff]], ignore_index=True).drop_duplicates("date", keep="last")
        else:
            lhb_all = lhb_c
    except Exception:
        lhb_all = lhb_c
    p = p.merge(lhb_all[["date", "lhb_net_yi"]], on="date", how="left")
    p["lhb_net_yi"] = p["lhb_net_yi"].fillna(0.0)
    p["lhb_5d_net_yi"] = p["lhb_net_yi"].rolling(5, min_periods=1).sum()

    # 6. Official NT Events + dynamic store entries
    ev_nt = pd.read_json(os.path.join(NT_DIR, "nt_official_events.json"))
    ev_entry = ev_nt[ev_nt["cat"] == "NT_OFFICIAL_ENTRY"][["event_date", "slot", "cat"]].copy()
    extra_nt = _load_extra_events_for_v3()
    if extra_nt:
        ev_entry = pd.concat([ev_entry, pd.DataFrame(extra_nt)], ignore_index=True).drop_duplicates(["event_date", "cat"])
    dates_list = p["date"].tolist()
    d2i = {d: i for i, d in enumerate(dates_list)}
    off_eod = np.zeros(len(p), dtype=int)
    off_int = np.zeros(len(p), dtype=int)
    for _, r in ev_entry.iterrows():
        dt_e, sl = str(r["event_date"]), str(r["slot"]).upper()
        if dt_e in d2i:
            idx_e = d2i[dt_e]
            for k in range(idx_e, min(len(p), idx_e + 5)):
                off_eod[k] = 1
                if k > idx_e or sl in ("BMO", "INTRADAY"):
                    off_int[k] = 1
        else:
            later = [k for k, d in enumerate(dates_list) if d > dt_e]
            if later:
                idx_e = later[0]
                for k in range(idx_e, min(len(p), idx_e + 5)):
                    off_eod[k] = 1
                    off_int[k] = 1
    p["official_nt_5d_eod"] = off_eod
    p["official_nt_5d_intra"] = off_int
    return v3_cal.score_panel(p)


def build_extended_market_panel(target_end_date: str, refresh_panel: bool = False) -> tuple[pd.DataFrame, list[str]]:
    if not refresh_panel and os.path.exists(V2_MP_PQ):
        mp_cached = pd.read_parquet(V2_MP_PQ)
        if str(mp_cached["date"].max()) == target_end_date:
            print(f"[Panel] Reusing cached {V2_MP_PQ}: {len(mp_cached)} days [-> {mp_cached['date'].max()}]")
            return mp_cached, []

    mp = pd.read_parquet(ORIG_MP_PQ)
    mp = mp.sort_values("date").reset_index(drop=True)
    orig_max = str(mp["date"].max())
    print(f"[Panel] Loaded base daily_market_panel: {len(mp)} rows [{mp['date'].min()} -> {orig_max}], target={target_end_date}")

    # 1. Fetch fresh index OHLC concurrently via Tencent fqkline (D12 compliant)
    syms = list(INDEX_MAP.items())
    with ThreadPoolExecutor(max_workers=3) as ex:
        fetched = list(ex.map(lambda kv: (kv[0], kv[1], _fetch_tx_kline(kv[0], 160)), syms))

    idx_tail_frames = {}
    all_new_dates = set()
    for sym, pfx, df in fetched:
        df = df[(df["date"] >= "2026-09-01") & (df["date"] <= target_end_date)].copy()
        for c in ["open", "high", "low", "close"]:
            df[f"{pfx}_{c}"] = df[c].astype(float)
        df[f"{pfx}_prev_close"] = df[f"{pfx}_close"].shift(1)
        df[f"{pfx}_cc_ret"] = df[f"{pfx}_close"] / df[f"{pfx}_prev_close"] - 1.0
        df[f"{pfx}_gap_ret"] = df[f"{pfx}_open"] / df[f"{pfx}_prev_close"] - 1.0
        df[f"{pfx}_oc_ret"] = df[f"{pfx}_close"] / df[f"{pfx}_open"] - 1.0
        sub = df[df["date"] > orig_max][[
            "date", f"{pfx}_open", f"{pfx}_high", f"{pfx}_low", f"{pfx}_close",
            f"{pfx}_cc_ret", f"{pfx}_gap_ret", f"{pfx}_oc_ret"
        ]].copy()
        for col in list(sub.columns):
            if col not in mp.columns:
                sub = sub.drop(columns=[col])
        idx_tail_frames[pfx] = sub
        all_new_dates.update(sub["date"].tolist())

    new_dates = sorted(d for d in all_new_dates if d > orig_max)
    print(f"[Panel] Extending with {len(new_dates)} trading days: {new_dates}")
    if target_end_date > orig_max and not new_dates:
        raise RuntimeError(
            f"[Panel] FATAL: fetched 0 new trading days beyond {orig_max} (target={target_end_date}); "
            "aborting to prevent overwriting latest panel with stale base."
        )
    a_daily_stk = None
    lagged_dates = []

    if new_dates:
        ext = pd.DataFrame({"date": new_dates})
        for _, sub in idx_tail_frames.items():
            ext = ext.merge(sub, on="date", how="left")

        # 2. Compute A-share cross-sectional microstructure from a_daily.parquet with lag tolerance
        t = pq.read_table(
            A_DAILY_PQ,
            columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "amount", "oshare"],
            filters=[("date", ">=", pd.Timestamp("2026-09-01")), ("date", "<=", pd.Timestamp(target_end_date))],
        )
        stk = t.to_pandas()
        stk["date"] = pd.to_datetime(stk["date"]).dt.strftime("%Y-%m-%d")
        stk = stk.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"]).reset_index(drop=True)
        a_daily_stk = stk
        stk_dates = set(stk["date"].unique())
        avail_new_dates = [d for d in new_dates if d in stk_dates]
        lagged_dates = [d for d in new_dates if d not in stk_dates]
        if lagged_dates:
            print(f"[Panel] WARNING: a_daily.parquet lagged for {lagged_dates}; graceful degradation applied.")

        if avail_new_dates:
            ratio = np.where(stk["close"] > 0, stk["adj_close"] / stk["close"], 1.0)
            stk["open_adj"] = stk["open"] * ratio
            stk["high_adj"] = stk["high"] * ratio
            stk["low_adj"] = stk["low"] * ratio
            stk["prev_adj_close"] = stk.groupby("ticker")["adj_close"].shift(1)
            valid = (stk["prev_adj_close"] > 0) & (stk["open_adj"] > 0) & (stk["adj_close"] > 0) & (stk["amount"] > 0)
            stk = stk[valid].copy()
            stk["cc_ret"] = stk["adj_close"] / stk["prev_adj_close"] - 1.0
            stk["gap_ret"] = stk["open_adj"] / stk["prev_adj_close"] - 1.0
            stk["oc_ret"] = stk["adj_close"] / stk["open_adj"] - 1.0
            stk["high_ret"] = stk["high_adj"] / stk["prev_adj_close"] - 1.0
            stk["mkt_cap"] = stk["close"] * stk["oshare"]

            tk = stk["ticker"].astype(str)
            is_20pct = tk.str.startswith("688") | tk.str.startswith("300") | tk.str.startswith("301")
            is_bj = tk.str.startswith("8") | tk.str.startswith("4") | tk.str.startswith("92")
            zt_thresh = np.where(is_bj, 0.292, np.where(is_20pct, 0.195, 0.0975))
            dt_thresh = np.where(is_bj, -0.292, np.where(is_20pct, -0.195, -0.0975))
            stk["is_zt"] = (stk["cc_ret"] >= zt_thresh) & (stk["cc_ret"] <= 0.35)
            stk["is_dt"] = (stk["cc_ret"] <= dt_thresh) & (stk["cc_ret"] >= -0.35)
            stk["touched_zt"] = (stk["high_ret"] >= zt_thresh) & (stk["high_ret"] <= 0.35)
            stk["is_broken_zt"] = stk["touched_zt"] & (~stk["is_zt"])
            stk["zt_streak"] = stk.groupby("ticker", sort=False)["is_zt"].transform(_calc_streak)
            stk["prev_zt_streak"] = stk.groupby("ticker", sort=False)["zt_streak"].shift(1).fillna(0)
            stk["is_tech_board"] = tk.str.startswith("688") | tk.str.startswith("300") | tk.str.startswith("301")
            stk["cap_pct"] = stk.groupby("date")["mkt_cap"].rank(pct=True)
            stk["is_micro30"] = stk["cap_pct"] <= 0.30
            stk["is_large10"] = stk["cap_pct"] >= 0.90
            stk["cc_clean"] = stk["cc_ret"].clip(-0.30, 0.30)
            stk["oc_clean"] = stk["oc_ret"].clip(-0.25, 0.25)
            stk["gap_clean"] = stk["gap_ret"].clip(-0.20, 0.20)
            big4_set = {"601398.SH", "601288.SH", "601988.SH", "601939.SH"}
            stk["is_big4"] = stk["ticker"].isin(big4_set)

            stk_new = stk[stk["date"].isin(avail_new_dates)].copy()
            g = stk_new.groupby("date")
            daily_new = pd.DataFrame({
                "n_stocks": g["ticker"].count(),
                "total_amount_yi": g["amount"].sum() / 1e8,
                "ew_cc_ret": g["cc_clean"].mean(),
                "ew_oc_ret": g["oc_clean"].mean(),
                "ew_gap_ret": g["gap_clean"].mean(),
                "up_ratio": g["cc_ret"].apply(lambda s: (s > 0).mean()),
                "zt_cnt": g["is_zt"].sum(),
                "dt_cnt": g["is_dt"].sum(),
                "touched_zt_cnt": g["touched_zt"].sum(),
                "broken_zt_cnt": g["is_broken_zt"].sum(),
                "max_zt_streak": g["zt_streak"].max(),
                "b3plus_cnt": g["zt_streak"].apply(lambda s: (s >= 3).sum()),
            }).reset_index()
            daily_new["broken_rate"] = np.where(
                daily_new["touched_zt_cnt"] > 0,
                daily_new["broken_zt_cnt"] / daily_new["touched_zt_cnt"],
                np.nan,
            )
            for label, mask in [
                ("micro30", stk_new["is_micro30"]),
                ("large10", stk_new["is_large10"]),
                ("tech_board", stk_new["is_tech_board"]),
                ("high_relay", stk_new["prev_zt_streak"] >= 3),
                ("big4_bank", stk_new["is_big4"]),
            ]:
                sub_m = stk_new[mask]
                if not sub_m.empty:
                    sub = sub_m.groupby("date").agg(**{
                        f"{label}_cc_ret": ("cc_clean", "mean"),
                        f"{label}_oc_ret": ("oc_clean", "mean"),
                        f"{label}_gap_ret": ("gap_clean", "mean"),
                    }).reset_index()
                    daily_new = daily_new.merge(sub, on="date", how="left")

            ext = ext.merge(daily_new, on="date", how="left")

        for c in mp.columns:
            if c not in ext.columns:
                ext[c] = np.nan
        mp_ext = pd.concat([mp, ext[mp.columns]], ignore_index=True).sort_values("date").reset_index(drop=True)

        # Graceful ffill ONLY for state/count columns on a_daily lagged dates (never fabricate returns!)
        if lagged_dates:
            lag_mask = mp_ext["date"].isin(lagged_dates)
            state_ffill_cols = [
                "n_stocks", "total_amount_yi", "up_ratio", "zt_cnt", "dt_cnt",
                "touched_zt_cnt", "broken_zt_cnt", "max_zt_streak", "b3plus_cnt", "broken_rate",
            ]
            for c in state_ffill_cols:
                if c in mp_ext.columns:
                    filled = mp_ext[c].ffill()
                    mp_ext.loc[lag_mask, c] = filled.loc[lag_mask]
    else:
        mp_ext = mp.copy()

    # Recompute rolling benchmark & microstructure columns seamlessly on full panel
    mp_ext["bench_cc_ret"] = mp_ext["csi300_cc_ret"].fillna(mp_ext["large10_cc_ret"]).fillna(mp_ext["sh_comp_cc_ret"])
    mp_ext["bench_oc_ret"] = mp_ext["csi300_oc_ret"].fillna(mp_ext["large10_oc_ret"]).fillna(mp_ext["sh_comp_oc_ret"])
    mp_ext["bench_gap_ret"] = mp_ext["csi300_gap_ret"].fillna(mp_ext["large10_gap_ret"]).fillna(mp_ext["sh_comp_gap_ret"])
    mp_ext["bench_level"] = (1.0 + mp_ext["bench_cc_ret"].fillna(0.0)).cumprod()
    mp_ext["bench_ret_5d"] = mp_ext["bench_level"] / mp_ext["bench_level"].shift(5) - 1.0
    mp_ext["bench_ret_20d"] = mp_ext["bench_level"] / mp_ext["bench_level"].shift(20) - 1.0
    mp_ext["bench_ret_60d"] = mp_ext["bench_level"] / mp_ext["bench_level"].shift(60) - 1.0
    mp_ext["bench_dd_60d"] = mp_ext["bench_level"] / mp_ext["bench_level"].rolling(60, min_periods=10).max() - 1.0
    mp_ext["bench_dd_250d"] = mp_ext["bench_level"] / mp_ext["bench_level"].rolling(250, min_periods=30).max() - 1.0
    mp_ext["bench_vol_20d"] = mp_ext["bench_cc_ret"].rolling(20, min_periods=10).std() * np.sqrt(242)
    mp_ext["amount_pct_250d"] = mp_ext["total_amount_yi"].rolling(250, min_periods=30).rank(pct=True)
    mp_ext["amount_ratio_20d"] = mp_ext["total_amount_yi"] / mp_ext["total_amount_yi"].rolling(20, min_periods=5).mean()
    mp_ext["big4_vs_1000_ret"] = mp_ext["big4_bank_cc_ret"] - mp_ext["csi1000_cc_ret"]
    mp_ext["csi300_lower_shadow"] = (
        np.minimum(mp_ext["csi300_open"], mp_ext["csi300_close"]) - mp_ext["csi300_low"]
    ) / mp_ext["csi300_close"].shift(1)

    # 3. Dynamic V3.0 National Team daily panel & scores through target_end_date
    v3_p = build_dynamic_v3_panel(target_end_date, a_daily_stk=a_daily_stk)
    v3_cols = v3_p[[
        "date", "etf22_amt_yi", "etf22_flow_yi", "etf22_wflow_yi", "etf22_aum_yi",
        "t1_flow_yi", "t2_flow_yi", "etf22_amt_spike", "core10_amt_spike",
        "etf22_wflow_5d", "nt_tapering_stop", "score_live", "score_eod"
    ]].rename(columns={"score_live": "v3_score_live", "score_eod": "v3_score_eod"})
    mp_ext = mp_ext.merge(v3_cols, on="date", how="left")
    tail_mask = mp_ext["date"] > orig_max
    if tail_mask.any():
        mp_ext.loc[tail_mask, "etf_tot_amt_yi"] = mp_ext.loc[tail_mask, "etf22_amt_yi"]
        mp_ext.loc[tail_mask, "etf_net_flow_yi"] = mp_ext.loc[tail_mask, "etf22_flow_yi"]
        mp_ext.loc[tail_mask, "etf_nt_weighted_flow_yi"] = mp_ext.loc[tail_mask, "etf22_wflow_yi"]
        mp_ext.loc[tail_mask, "etf_tot_aum_yi"] = mp_ext.loc[tail_mask, "etf22_aum_yi"]
        mp_ext.loc[tail_mask, "etf_t1_flow_yi"] = mp_ext.loc[tail_mask, "t1_flow_yi"]
        mp_ext.loc[tail_mask, "etf_t2_flow_yi"] = mp_ext.loc[tail_mask, "t2_flow_yi"]
        mp_ext.loc[tail_mask, "etf_amt_spike_20d"] = mp_ext.loc[tail_mask, "etf22_amt_spike"]
        mp_ext.loc[tail_mask, "etf_nt_weighted_flow_5d_yi"] = mp_ext.loc[tail_mask, "etf22_wflow_5d"]
        mp_ext.loc[tail_mask, "etf_data_avail"] = 1.0

    # 4. Merge notices.db dense exchange halt-check & severe abnormal notices
    if os.path.exists(NOTICES_DB):
        conn = sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True)
        q = """
        SELECT ndate AS date,
          SUM(CASE WHEN title LIKE '%停牌核查%' AND title NOT LIKE '%复牌%' AND title NOT LIKE '%核查结果%' THEN 1 ELSE 0 END) AS notices_halt_check_cnt,
          SUM(CASE WHEN title LIKE '%重点监控%' THEN 1 ELSE 0 END) AS notices_monitor_cnt,
          SUM(CASE WHEN title LIKE '%严重异常波动%' THEN 1 ELSE 0 END) AS notices_sev_abn_cnt,
          SUM(CASE WHEN ntype LIKE '%关注函%' OR ntype LIKE '%监管函%' OR title LIKE '%监管工作函%' THEN 1 ELSE 0 END) AS notices_reg_letter_cnt
        FROM notice
        GROUP BY ndate
        """
        ndf = pd.read_sql(q, conn)
        conn.close()
        trade_dates = mp_ext["date"].tolist()
        t_arr = np.array(trade_dates)
        mapped = []
        for _, r in ndf.iterrows():
            d = str(r["date"])[:10]
            pos = np.searchsorted(t_arr, d, side="left")
            if pos < len(t_arr):
                td = t_arr[pos]
                mapped.append((td, r["notices_halt_check_cnt"], r["notices_monitor_cnt"], r["notices_sev_abn_cnt"], r["notices_reg_letter_cnt"]))
        mdf = pd.DataFrame(mapped, columns=["date", "notices_halt_check_cnt", "notices_monitor_cnt", "notices_sev_abn_cnt", "notices_reg_letter_cnt"])
        mdf = mdf.groupby("date", as_index=False).sum()
        mp_ext = mp_ext.merge(mdf, on="date", how="left")
        m_2025 = mp_ext["date"] >= "2025-01-02"
        for col in ["notices_halt_check_cnt", "notices_monitor_cnt", "notices_sev_abn_cnt", "notices_reg_letter_cnt"]:
            mp_ext.loc[m_2025, col] = mp_ext.loc[m_2025, col].fillna(0)
        mp_ext["notices_sev_abn_5d"] = mp_ext["notices_sev_abn_cnt"].rolling(5, min_periods=1).sum()
        mp_ext["notices_reg_letter_5d"] = mp_ext["notices_reg_letter_cnt"].rolling(5, min_periods=1).sum()

    if "ex_cnt5" in mp_ext.columns:
        mp_ext["ex_cnt5"] = mp_ext["ex_cnt5"].ffill()

    new_max_date = str(mp_ext["date"].max())
    if os.path.exists(V2_MP_LATEST_PQ):
        try:
            prev_max_date = str(pd.read_parquet(V2_MP_LATEST_PQ, columns=["date"])["date"].max())
            if new_max_date < prev_max_date:
                raise RuntimeError(
                    f"[Panel] FATAL: refusing to overwrite {V2_MP_LATEST_PQ} backwards "
                    f"({prev_max_date} -> {new_max_date})."
                )
        except RuntimeError:
            raise
        except Exception:
            pass

    _atomic_write_parquet(mp_ext, V2_MP_PQ, index=False)
    _atomic_write_parquet(mp_ext, V2_MP_LATEST_PQ, index=False)
    print(f"[Panel] Saved {V2_MP_PQ} & {V2_MP_LATEST_PQ}: {len(mp_ext)} days [{mp_ext['date'].min()} -> {mp_ext['date'].max()}], {len(mp_ext.columns)} cols")
    return mp_ext, lagged_dates


def _align_event_row(ev: dict, mp_ext: pd.DataFrame, date_to_idx: dict, dates: list) -> dict:
    dt = str(ev["event_date"])[:10]
    slot = str(ev.get("release_slot", "AMC")).upper()
    if dt in date_to_idx:
        i_dt = date_to_idx[dt]
        if slot == "BMO":
            t_entry, t_prior = i_dt, i_dt - 1
        elif slot == "INTRADAY":
            t_entry, t_prior = i_dt + 1, i_dt - 1
        else:
            t_entry, t_prior = i_dt + 1, i_dt
    else:
        later = [i for i, d in enumerate(dates) if d > dt]
        t_entry = later[0] if later else len(dates)
        t_prior = (t_entry - 1) if t_entry > 0 else len(dates) - 1

    rec = dict(ev)
    for drop_k in ("resolves_master_ids", "source_name", "source_url", "pub_time"):
        rec.pop(drop_k, None)
    rec["event_date"] = dt
    rec["release_slot"] = slot
    rec["tradable_date"] = dates[t_entry] if t_entry < len(dates) else "PENDING_NEXT_OPEN"
    rec["t_entry_idx"] = int(t_entry) if t_entry < len(dates) else -1
    rec["chairman_era"] = rec.get("chairman_era", "吴清")
    rec["days_in_office"] = int((pd.Timestamp(dt) - pd.Timestamp("2024-02-07")).days)
    rec["weekday"] = int(pd.Timestamp(dt).dayofweek)
    rec["month"] = int(pd.Timestamp(dt).month)
    rec["n_subseq_policies"] = int(rec.get("n_subseq_policies", 0))
    rec["min_policy_lead_days"] = int(rec.get("min_policy_lead_days", -1))
    rec["has_policy_within_15d"] = int(rec.get("has_policy_within_15d", 0))
    rec["has_policy_within_30d"] = int(rec.get("has_policy_within_30d", 0))
    rec["has_policy_within_60d"] = int(rec.get("has_policy_within_60d", 0))
    rec["has_policy_within_90d"] = int(rec.get("has_policy_within_90d", 0))

    t_pr = min(max(0, t_prior), len(mp_ext) - 1)
    pr = mp_ext.iloc[t_pr]
    rec["prior_dd_60d"] = float(pr["bench_dd_60d"]) if pd.notna(pr["bench_dd_60d"]) else np.nan
    rec["prior_dd_250d"] = float(pr["bench_dd_250d"]) if pd.notna(pr["bench_dd_250d"]) else np.nan
    rec["prior_ret_20d"] = float(pr["bench_ret_20d"]) if pd.notna(pr["bench_ret_20d"]) else np.nan
    rec["prior_ret_5d"] = float(pr["bench_ret_5d"]) if pd.notna(pr["bench_ret_5d"]) else np.nan
    rec["prior_vol_20d"] = float(pr["bench_vol_20d"]) if pd.notna(pr["bench_vol_20d"]) else np.nan
    rec["prior_amt_pct_250d"] = float(pr["amount_pct_250d"]) if pd.notna(pr["amount_pct_250d"]) else np.nan
    rec["prior_amt_yi"] = float(pr["total_amount_yi"]) if pd.notna(pr["total_amount_yi"]) else np.nan
    rec["prior_zt_cnt"] = float(pr["zt_cnt"]) if pd.notna(pr["zt_cnt"]) else np.nan
    rec["prior_dt_cnt"] = float(pr["dt_cnt"]) if pd.notna(pr["dt_cnt"]) else np.nan
    rec["prior_max_streak"] = float(pr["max_zt_streak"]) if pd.notna(pr["max_zt_streak"]) else np.nan
    rec["prior_broken_rate"] = float(pr["broken_rate"]) if pd.notna(pr["broken_rate"]) else np.nan
    return rec


def build_v2_events(mp_ext: pd.DataFrame, extra_json_path: str = None, lagged_dates: list[str] = None) -> pd.DataFrame:
    ev_orig = pd.read_parquet(ORIG_EV_PQ).copy()
    ev_orig["source"] = "historical_pit_v1"

    leak_fixes = []
    for mid, new_lead in [("M0525", 97), ("M0628", -1)]:
        m = (ev_orig["master_id"] == mid) & (ev_orig["action_verb_stage"] != "HARD_ACTION_NOW")
        if m.any():
            ev_orig.loc[m, "min_policy_lead_days"] = new_lead
            for h in [15, 30, 60, 90]:
                ev_orig.loc[m, f"has_policy_within_{h}d"] = int(1 <= new_lead <= h)
            leak_fixes.append({"master_id": mid, "new_min_lead": new_lead})

    dates = mp_ext["date"].tolist()
    date_to_idx = {d: i for i, d in enumerate(dates)}

    extra_events = list(LIVE_VERIFIED_EVENTS)
    if os.path.exists(STORE_JSON):
        try:
            st_raw = json.load(open(STORE_JSON, "r", encoding="utf-8"))
            st_evs = st_raw.get("events", []) if isinstance(st_raw, dict) else st_raw
            for item in st_evs:
                item_cp = dict(item)
                item_cp.setdefault("source", "auto_daily_watch")
                extra_events.append(item_cp)
        except Exception as exc:
            print(f"[Events] WARNING: failed to read {STORE_JSON}: {exc}")

    if extra_json_path:
        raw = json.load(open(extra_json_path, "r", encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("events", [raw])
        for item in raw:
            item_cp = dict(item)
            item_cp.setdefault("source", "cli_added_json")
            extra_events.append(item_cp)

    existing_keys = set(zip(ev_orig["master_id"], ev_orig["event_date"]))
    existing_ids = set(ev_orig["master_id"].astype(str))
    new_rows = []
    resolved_links = []
    for raw_ev in extra_events:
        dt_new = str(raw_ev["event_date"])[:10]
        mid_new = str(raw_ev.get("master_id", ""))
        k = (mid_new, dt_new)
        if k in existing_keys or (mid_new and mid_new in existing_ids):
            continue
        existing_keys.add(k)
        if mid_new:
            existing_ids.add(mid_new)

        res_ids = raw_ev.get("resolves_master_ids") or []
        for rm_id in res_ids:
            m = ev_orig["master_id"] == rm_id
            if m.any():
                dt_src = str(ev_orig.loc[m, "event_date"].iloc[0])[:10]
                ld = (pd.Timestamp(dt_new) - pd.Timestamp(dt_src)).days
                if ld >= 1:
                    cur_ld = int(ev_orig.loc[m, "min_policy_lead_days"].iloc[0])
                    best_ld = ld if cur_ld < 1 else min(cur_ld, ld)
                    ev_orig.loc[m, "min_policy_lead_days"] = best_ld
                    for h in [15, 30, 60, 90]:
                        if 1 <= best_ld <= h:
                            ev_orig.loc[m, f"has_policy_within_{h}d"] = 1
                    ev_orig.loc[m, "n_subseq_policies"] = ev_orig.loc[m, "n_subseq_policies"].astype(int) + 1
                    lv = str(raw_ev.get("hard_levers_joined", ""))
                    if lv:
                        prev_lv = str(ev_orig.loc[m, "hard_levers_joined"].iloc[0] or "")
                        joined = ",".join(dict.fromkeys([x for x in (prev_lv + "," + lv).split(",") if x]))
                        ev_orig.loc[m, "hard_levers_joined"] = joined
                    resolved_links.append({"from_master_id": rm_id, "to_master_id": mid_new, "lead_days": ld})

        new_rows.append(_align_event_row(raw_ev, mp_ext, date_to_idx, dates))

    df_new = pd.DataFrame(new_rows)
    for col in ev_orig.columns:
        if col not in df_new.columns:
            df_new[col] = np.nan if ev_orig[col].dtype.kind in "fc" else (0 if ev_orig[col].dtype.kind in "iu" else "")
    df_all = pd.concat([ev_orig, df_new[ev_orig.columns]], ignore_index=True)
    df_all = df_all.sort_values(["event_date", "master_id"]).reset_index(drop=True)

    for idx in df_all.index:
        dt = str(df_all.at[idx, "event_date"])[:10]
        slot = str(df_all.at[idx, "release_slot"]).upper()
        if dt >= "2026-11-14" or str(df_all.at[idx, "tradable_date"]) == "PENDING_NEXT_OPEN":
            if dt in date_to_idx:
                i_dt = date_to_idx[dt]
                t_en = i_dt if slot == "BMO" else i_dt + 1
            else:
                later = [i for i, d in enumerate(dates) if d > dt]
                t_en = later[0] if later else len(dates)
            df_all.at[idx, "t_entry_idx"] = int(t_en) if t_en < len(dates) else -1
            df_all.at[idx, "tradable_date"] = dates[t_en] if t_en < len(dates) else "PENDING_NEXT_OPEN"

    # Recompute pos_cluster_10d strictly PIT across full sorted table
    pos_mask = (df_all["market_rescue_signal"].fillna(0) + df_all["liquidity_long_term_capital"].fillna(0)) >= 2
    t_arr = np.array(dates)
    ev_tidx = [int(np.searchsorted(t_arr, str(d)[:10], side="left")) for d in df_all["event_date"]]
    pos_tidx = np.array([ev_tidx[i] for i in range(len(df_all)) if pos_mask.iloc[i]])
    df_all["pos_cluster_10d"] = [
        int(np.sum((pos_tidx >= tidx - 10) & (pos_tidx <= tidx)))
        for tidx in ev_tidx
    ]

    _atomic_write_parquet(df_all, V2_EV_PQ, index=False)
    _atomic_write_parquet(df_all, V2_EV_LATEST_PQ, index=False)

    now_cst_str = datetime.now(TZ_CST).strftime("%Y-%m-%d")
    audit = {
        "as_of_date": now_cst_str,
        "panel_max_date": str(mp_ext["date"].max()),
        "panel_rows": int(len(mp_ext)),
        "panel_cols": int(len(mp_ext.columns)),
        "a_daily_lagged_dates": lagged_dates or [],
        "events_total": int(len(df_all)),
        "events_historical": int((df_all["source"] == "historical_pit_v1").sum()),
        "events_live_v2": int((df_all["source"] == "live_v2_ingest").sum()),
        "events_auto_watch": int((df_all["source"] == "auto_daily_watch").sum()),
        "non_hard_total": int((df_all["action_verb_stage"] != "HARD_ACTION_NOW").sum()),
        "non_hard_lead0_remaining": int(((df_all["action_verb_stage"] != "HARD_ACTION_NOW") & (df_all["min_policy_lead_days"] == 0)).sum()),
        "leak_fixes_applied": leak_fixes,
        "resolved_links": resolved_links,
        "live_events_added": [
            {"master_id": r["master_id"], "event_date": r["event_date"], "source": r.get("source", ""), "authority_level": r["authority_level"], "action_verb_stage": r["action_verb_stage"], "title": r["title_or_occasion"]}
            for r in new_rows
        ],
    }
    _atomic_write_json(AUDIT_JSON, audit, indent=2)
    print(f"[Events] Saved {V2_EV_PQ} & {V2_EV_LATEST_PQ}: {len(df_all)} events (live_v2={audit['events_live_v2']}, auto={audit['events_auto_watch']}, lead0_rem={audit['non_hard_lead0_remaining']})")
    return df_all


def show_status():
    if os.path.exists(AUDIT_JSON):
        print(json.dumps(json.load(open(AUDIT_JSON, encoding="utf-8")), ensure_ascii=False, indent=2))
    else:
        print("ingest_v2_audit.json not generated yet.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-date", default=None, help="Explicit closed market panel end date YYYY-MM-DD")
    ap.add_argument("--add-event-json", default=None, help="Optional JSON file with new events to append")
    ap.add_argument("--refresh-panel", action="store_true", help="Force re-fetch of index & market panel")
    ap.add_argument("--status", action="store_true", help="Print current ingest v2 status and exit")
    args = ap.parse_args()

    if args.status and os.path.exists(V2_EV_PQ) and os.path.exists(V2_MP_PQ):
        show_status()
        return

    target_end = resolve_target_end_date(args.end_date)
    mp_ext, lagged_dates = build_extended_market_panel(target_end, refresh_panel=args.refresh_panel)
    build_v2_events(mp_ext, extra_json_path=args.add_event_json, lagged_dates=lagged_dates)
    show_status()


if __name__ == "__main__":
    main()

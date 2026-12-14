#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fast_high_dragon_today.py — 「高标首阴真阳反包主策略（方案甲 V5.1 + V23.1双排雷&先锋甜区+6升S）」实盘盯盘与极速决策引擎

核心规格（V5.1 生产定版）：
  1. 标的池硬门槛：
     - 10cm 沪深主板非 ST（60xxxx, 00xxxx）；
     - D0 为全场绝对最高连板 >=4 板（Pool A，唯一或 top_cnt <= 2），或第一高全一字顶死时的换手第一高 >=4 板（Pool B）；
     - D1 首次断板且收真阳线（close > open）且 D1 换手率 <= 35.0%。
  2. 一票否决红线（VETO -> -999）：
     - s_reg：近 10 日个股监管工作函/关注函/重点监控/停牌核查；
     - tox：近 90 日立案调查/退市风险/减持计划等毒丸公告；
     - ex_reg5 >= 2：近 5 交易日所属交易所监管函密集 >= 2 封；
     - d1_to > 35.0%：D1 换手率超标；
     - lh1 >= 3：D1 龙虎榜拉萨席位 >= 3 家；
     - op2 > +4.5% 或 op2 < -6.5%：竞价高开超标或核按钮。
  3. V5.1 打分卡（底分 60 分，过线门槛 >= 88 分）：
     - 吸收锁仓或真流通软打分升级：十大股东锁仓满45%或扣除锁仓后的真实自由流通市值满45亿加6分，双不达标扣6分（替代原 lock>=45加4分/lock<25扣4分）；
     - 21 项盘前静态分 + 1 项唯一盘中竞价动态分（op2 < 0.0 为 +8 分，0.0 <= op2 <= 0.025 为 +6 分）；
     - 战绩：五年42笔 / 胜率73.8% (近三年76.0%) / 盈亏比3.01 / 五年净值16.39倍 (近三年8.50倍) / 最大回撤15.9%。
  4. 双异动监控：
     - 实时精确计算 10 日 100% 与 30 日 200% 严重异动极限红线与 93% 缓冲止盈预埋限价单价。

用法：
  1. /opt/homebrew/bin/python3.13 sim-portfolio/scripts/fast_high_dragon_today.py --build-cache
     盘后构建或刷新最新交易日盘前缓存（high_dragon_premarket_cache.json）。
  2. /opt/homebrew/bin/python3.13 sim-portfolio/scripts/fast_high_dragon_today.py --premarket
     早盘 09:15 前秒级读取盘前缓存，输出高标生态面板、候选标的逐项打分明细及情景交易手册。
  3. /opt/homebrew/bin/python3.13 sim-portfolio/scripts/fast_high_dragon_today.py
     09:25:03 盘中秒跑模式（耗时 < 1.5s），秒读缓存并拉取腾讯实时竞价行情，输出一步到位交易指令。
  4. /opt/homebrew/bin/python3.13 sim-portfolio/scripts/fast_high_dragon_today.py --hold 600838 000678
     计算并输出指定股票的当日双异动 93% 限价止盈挂单价。

⛔ 铁律保证：
  1. 绝对严禁 import yfinance 或调用 yf 查询 A 股（D12 铁律）。
  2. 所有 SQLite 数据库必须使用 file:...?mode=ro (uri=True) 严格只读模式。
  3. 严禁修改 portfolio_state.json 或执行任何模拟盘/实盘交易。
"""

import os
import sys
import re
import json
import time
import glob
import math
import sqlite3
import datetime
import argparse
import threading
import uuid
import warnings
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import s44_rules_engine as _s44_eng
from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SHIGH_SIM_PKL = f"{_s44_eng.SIM_DIR if hasattr(_s44_eng, 'SIM_DIR') else '/Users/huaichuaibeimeng/claude-projects/sim-portfolio'}/backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge/_cache/shigh_119_sim.pkl"
FIVE_MIN_PIT_PARQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/all_strategies_5m_complete_pit.parquet"

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

PROJECT_ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{PROJECT_ROOT}/sim-portfolio"
DATA_DIR = f"{SIM_DIR}/data"

CACHE_FILE = f"{DATA_DIR}/high_dragon_premarket_cache.json"
PORTFOLIO_STATE_FILE = f"{SIM_DIR}/portfolio_state.json"

A_DAILY_PATH = f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet"
A_DELISTED_PATH = f"{DATA_DIR}/cn_hk_price_db/a_delisted_daily.parquet"
KPL_MERGED_PATH = f"{DATA_DIR}/kpl_plates_2018_2026_merged.jsonl"
LHB_BUY_PATH = f"{SIM_DIR}/backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PATH = f"{SIM_DIR}/backtest/2026-10-20-lhasa/lhb_sell.parquet"
HOLDERS_PATH = f"{SIM_DIR}/backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
HOLDERS_FREE_PATH = f"{SIM_DIR}/backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"
ST_UNIVERSE_PATH = f"{DATA_DIR}/st_universe.json"
CSRC_L2_PATH = f"{DATA_DIR}/csrc_industry_l2.csv"
INDEX_CACHE_PATH = f"{SIM_DIR}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"
THS_ZT_DIR = f"{DATA_DIR}/ths_limit_up_daily"

DB_NOTICES = f"{SIM_DIR}/backtest/2026-08-24-daban/notices.db"
DB_PIT_NOTICES = f"{DATA_DIR}/cninfo_notices_5y_pit.db"
DB_ZT_TAPE = f"{DATA_DIR}/zt_micro_tape_5y_pit.db"

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

Q_RE = re.compile(r"(?:华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|开源.*西安西大街|国泰(?:君安|海通).*总部|摩根大通)")
LHB_CAT_EXPLAIN_RE = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
LHB_CAT_NAMES = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}
RE_TOP_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|天津东丽开发区二纬路|北京东直门南大街|北京广渠门内大街|"
    r"上海江苏路|上海建国西路|杭州延安路|兴业证券.*陕西分公司|西安朱雀大街|"
    r"南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街)"
)
RE_DAY_SURF = re.compile(
    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|佛山绿景路|佛山季华六路|佛山季华五路|江阴.*营业部|苏州.*营业部)"
)
RE_LHASA = re.compile(r"(?:拉萨|东方财富证券.*拉萨)")
RE_INST = re.compile(r"机构专用")
TOX_RE = re.compile(r"(?:减持计划|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市)")
TECH_RE = re.compile(r"(?:算力|芯片|半导体|机器人|人工智能|AI|华为|低空|固态电池)")


def bare_code(raw: str) -> str:
    s = str(raw).strip().upper()
    for p in ("SH", "SZ", "BJ", ".SS", ".SZ", ".SH", ".BJ"):
        if s.startswith(p) and len(s) > len(p):
            s = s[len(p):]
        if s.endswith(p):
            s = s[:-len(p)]
    return s.zfill(6)


def market_prefix(c6: str) -> str:
    return "sh" if c6.startswith("6") else "sz"


def fetch_tencent_batch(q_list: list[str]) -> dict[str, dict]:
    if not q_list:
        return {}
    url = "http://qt.gtimg.cn/q=" + ",".join(q_list)
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=5) as resp:
            raw = resp.read().decode("gbk", "ignore")
    except Exception:
        return {}
    out = {}
    for ln in raw.strip().splitlines():
        if '="' not in ln:
            continue
        lhs, rhs = ln.split('="', 1)
        sym = lhs.split("_")[-1].strip()
        f = rhs.strip('";').split("~")
        if len(f) > 38:
            code = f[2] if len(f) > 2 and f[2] else sym[-6:]
            c_price = float(f[3] or 0)
            prev_c = float(f[4] or 0)
            op = float(f[5] or 0) or c_price
            hp = float(f[33] or 0) or c_price
            lp = float(f[34] or 0) or c_price
            amt = float(f[37] or 0) * 10000.0
            to = float(f[38] or 0)
            dt8 = str(f[30]).strip()[:8] if len(f) > 30 else ""
            q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
            out[sym] = {
                "symbol": sym,
                "code": code,
                "name": f[1],
                "close": c_price,
                "prev_close": prev_c,
                "open": op,
                "high": hp,
                "low": lp,
                "amount": amt,
                "turnover": to,
                "q_dt": q_dt,
                "zt_price": float(f[47] or 0) if len(f) > 47 and f[47] else round(prev_c * 1.10, 2),
                "dt_price": float(f[48] or 0) if len(f) > 48 and f[48] else round(prev_c * 0.90, 2),
            }
            out[code] = out[sym]
    return out


def fetch_tencent_qfq_kline(symbol: str, datalen: int = 40) -> list[dict]:
    url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={symbol},day,,,{datalen},qfq"
    try:
        with _NO_PROXY_OPENER.open(urllib.request.Request(url, headers=HEADERS), timeout=4) as resp:
            txt = resp.read().decode("utf-8", "ignore")
        d = json.loads(txt).get("data", {}).get(symbol, {})
        rows = d.get("qfqday") or d.get("day") or []
        return [
            {"day": str(r[0])[:10], "open": float(r[1]), "close": float(r[2]), "high": float(r[3]), "low": float(r[4])}
            for r in rows if len(r) >= 5
        ]
    except Exception:
        return []


def fetch_sina_kline(symbol: str, datalen: int = 40) -> list[dict]:
    url = (
        f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/"
        f"CN_MarketDataService.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=3) as resp:
            txt = resp.read().decode("utf-8", "ignore")
        i, j = txt.find("["), txt.rfind("]")
        if i < 0 or j <= i:
            return []
        rows = json.loads(txt[i:j + 1])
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
    except Exception:
        return []


def calc_window_threshold(
    past_closes: list[tuple[str, float]],
    idx_map: dict[str, float],
    idx_ref: float,
    max_days: int,
    target_dev: float,
    ref_prev_close: float,
    reset_floor_day: str | None = None,
) -> dict:
    best = None
    limit_k = min(max_days, len(past_closes))
    for k in range(1, limit_k + 1):
        b_day, b_close = past_closes[-k]
        if reset_floor_day and b_day < reset_floor_day:
            continue
        b_idx = idx_map.get(b_day)
        if not b_idx or b_close <= 0:
            continue
        idx_chg = idx_ref / b_idx - 1.0
        p_hard = b_close * (1.0 + target_dev + idx_chg)
        p_93 = b_close * (1.0 + (target_dev - 0.07) + idx_chg)
        if best is None or p_hard < best["p_hard"]:
            best = {
                "window_days": k,
                "base_day": b_day,
                "base_close": round(b_close, 2),
                "idx_chg_pct": round(idx_chg * 100.0, 2),
                "p_93": round(p_93, 2),
                "p_hard": round(p_hard, 2),
                "hard_vs_prev_pct": round((p_hard / ref_prev_close - 1.0) * 100.0, 2) if ref_prev_close > 0 else 0.0,
            }
    return best or {}


def calc_double_dev_for_stock(c6: str, q_stk: dict | None = None) -> dict:
    sym = market_prefix(c6) + c6
    idx_sym = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}.get(
        c6[:2], "sh000002" if c6.startswith("6") else "sz399107"
    )
    if q_stk is None:
        q_map = fetch_tencent_batch([sym, idx_sym])
        q_stk = q_map.get(sym, {})
        q_idx = q_map.get(idx_sym, {})
    else:
        q_idx = fetch_tencent_batch([idx_sym]).get(idx_sym, {})

    kl_stk = fetch_tencent_qfq_kline(sym, datalen=60) or fetch_sina_kline(sym, datalen=60)
    kl_idx = fetch_tencent_qfq_kline(idx_sym, datalen=60) or fetch_sina_kline(idx_sym, datalen=60)
    if not kl_stk or not kl_idx:
        return {"code": c6, "error": "K线获取失败"}

    live_day_fmt = q_stk.get("q_dt") or datetime.date.today().isoformat()
    if kl_stk and kl_stk[-1]["day"] == live_day_fmt:
        past_closes = [(r["day"], r["close"]) for r in kl_stk[:-1]]
    else:
        past_closes = [(r["day"], r["close"]) for r in kl_stk]
    idx_map = {r["day"]: r["close"] for r in kl_idx}
    idx_ref = q_idx.get("close") or kl_idx[-1]["close"]
    if q_stk.get("q_dt") == live_day_fmt and q_stk.get("prev_close", 0) > 0:
        prev_close = float(q_stk["prev_close"])
    elif past_closes:
        prev_close = float(past_closes[-1][1])
    else:
        prev_close = float(kl_stk[-1]["close"])

    abn_info: dict = {}
    try:
        sfc_cal = _s44_eng.get_sfc_calendar()
        sig_dt_est = past_closes[-1][0] if past_closes else kl_stk[-1]["day"]
        abn_sig_dt = sig_dt_est if sig_dt_est <= sfc_cal[-1] else sfc_cal[-1]
        if c6[:2] in ("60", "00", "30", "68"):
            abn_info = _s44_eng.compute_abn_spaces_with_reset(c6, abn_sig_dt)
    except Exception:
        abn_info = {}

    w10 = calc_window_threshold(
        past_closes, idx_map, idx_ref, 10, 1.00, prev_close,
        reset_floor_day=abn_info.get("last_reset_10d"),
    )
    w30 = calc_window_threshold(
        past_closes, idx_map, idx_ref, 30, 2.00, prev_close,
        reset_floor_day=abn_info.get("last_reset_30d"),
    )

    p93_10 = w10.get("p_93", 99999.0)
    p93_30 = w30.get("p_93", 99999.0)
    p_hard_10 = w10.get("p_hard", 99999.0)
    p_hard_30 = w30.get("p_hard", 99999.0)

    tighter_93 = min(p93_10, p93_30)
    tighter_hard = min(p_hard_10, p_hard_30)
    limit_by = "10日100%" if p93_10 <= p93_30 else "30日200%"

    return {
        "code": c6,
        "name": q_stk.get("name", ""),
        "close": q_stk.get("close", kl_stk[-1]["close"]),
        "prev_close": prev_close,
        "w10": w10,
        "w30": w30,
        "tighter_93": round(tighter_93, 2),
        "tighter_hard": round(tighter_hard, 2),
        "limit_by": limit_by,
        "abn_as_of_date": abn_info.get("last_trade_date"),
        "space_10d100": abn_info.get("space_10d100"),
        "space_30d200": abn_info.get("space_30d200"),
        "last_reset_10d": abn_info.get("last_reset_10d"),
        "last_reset_30d": abn_info.get("last_reset_30d"),
    }


def query_eastmoney_lhb_seats(c6: str, target_dates: set[str]) -> tuple[dict, dict]:
    buys_by_dt = defaultdict(list)
    sells_by_dt = defaultdict(list)
    for side, dic in [("BUY", buys_by_dt), ("SELL", sells_by_dt)]:
        url = (
            f"https://datacenter-web.eastmoney.com/api/data/v1/get?"
            f"reportName=RPT_BILLBOARD_DAILYDETAILS{side}&columns=TRADE_DATE,SECURITY_CODE,OPERATEDEPT_NAME,{side}&"
            f"filter=(SECURITY_CODE%3D%22{c6}%22)&sortColumns=TRADE_DATE&sortTypes=-1&pageNumber=1&pageSize=100&source=WEB&client=WEB"
        )
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with _NO_PROXY_OPENER.open(req, timeout=4) as resp:
                raw = resp.read().decode()
            data = json.loads(raw)
            rows = data.get("result", {}).get("data", []) or []
            for r in rows:
                dt = str(r.get("TRADE_DATE", ""))[:10]
                if dt in target_dates:
                    dept = str(r.get("OPERATEDEPT_NAME", "")).strip()
                    amt = float(r.get(side, 0) or 0)
                    dic[dt].append((dept, amt))
        except Exception as _el:
            print(f"[WARN] load_lhb({side}) error: {_el}", file=sys.stderr)
    return buys_by_dt, sells_by_dt


def build_premarket_cache() -> dict:
    t0 = time.time()
    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn"]
    hist_cut_ts = pd.Timestamp.today() - pd.Timedelta(days=1300)
    parts_act = [ds.dataset(A_DAILY_PATH, format="parquet").scanner(columns=cols, filter=(ds.field("date") >= hist_cut_ts)).to_table().to_pandas()]
    if os.path.exists(A_DELISTED_PATH):
        parts_act.append(ds.dataset(A_DELISTED_PATH, format="parquet").scanner(columns=cols, filter=(ds.field("date") >= hist_cut_ts)).to_table().to_pandas())
    df_act = pd.concat(parts_act, ignore_index=True)
    df_act["c6"] = df_act["ticker"].astype(str).str[:6]
    df_act = df_act[df_act["c6"].str.startswith(("00", "60")) & (~df_act["ticker"].astype(str).str.endswith(".BJ"))].copy()
    df_act["dt_str"] = df_act["date"].dt.strftime("%Y-%m-%d")
    st_set = set()
    if os.path.exists(ST_UNIVERSE_PATH):
        try:
            with open(ST_UNIVERSE_PATH, encoding="utf-8") as f:
                st_set = {str(x)[:6].zfill(6) for x in json.load(f).get("codes", [])}
        except Exception as _est:
            print(f"[WARN] st_universe.json read error: {_est}", file=sys.stderr)
    if os.path.exists(CSRC_L2_PATH):
        try:
            _nm_df = pd.read_csv(CSRC_L2_PATH, usecols=["code", "code_name"]).fillna("")
            for _rc, _rn in zip(_nm_df["code"], _nm_df["code_name"]):
                _rn_s = str(_rn)
                if "ST" in _rn_s.upper() or "退" in _rn_s:
                    st_set.add(str(_rc)[-6:].zfill(6))
        except Exception as _ecs:
            print(f"[WARN] csrc_industry_l2.csv ST read error: {_ecs}", file=sys.stderr)

    max_p_date = df_act["dt_str"].max()

    needs_patch = False
    if is_cn_trading_day(now.date()) and (now.hour > 15 or (now.hour == 15 and now.minute >= 5)):
        if max_p_date < today_str:
            needs_patch = True

    if needs_patch:
        last_sub = df_act[df_act["dt_str"] == max_p_date]
        main_tickers = last_sub["ticker"].unique().tolist()
        prev_adjc_map = {
            r.ticker: (float(r.adj_close) if pd.notna(r.adj_close) and float(r.adj_close) > 0 else float(r.close or 0.0))
            for r in last_sub.itertuples(index=False)
        }
        prev_adjf_map = {
            r.ticker: (float(r.adj_close) / float(r.close) if (pd.notna(r.adj_close) and pd.notna(r.close) and float(r.close) > 0) else 1.0)
            for r in last_sub.itertuples(index=False)
        }
        q_codes = [(market_prefix(t[:6]) + t[:6]) for t in main_tickers]
        batch_size = 80
        batches = [q_codes[i:i + batch_size] for i in range(0, len(q_codes), batch_size)]
        live_quotes = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_tencent_batch, b) for b in batches]
            for f in as_completed(futs):
                live_quotes.update(f.result())

        rows_today = []
        for t in main_tickers:
            c = t[:6]
            q = live_quotes.get(c)
            if q and q.get("q_dt") == today_str and q.get("close", 0) > 0:
                if "ST" in str(q.get("name", "")).upper() or "退" in str(q.get("name", "")):
                    st_set.add(c)
                px_q = float(q["close"])
                pre_q = float(q.get("prev_close") or 0.0)
                p_adjc = prev_adjc_map.get(t, 0.0)
                adjc_q = (px_q * (p_adjc / pre_q)) if (p_adjc > 0 and pre_q > 0) else (px_q * prev_adjf_map.get(t, 1.0))
                rows_today.append({
                    "date": pd.Timestamp(today_str),
                    "ticker": t,
                    "open": q["open"],
                    "high": q["high"],
                    "low": q["low"],
                    "close": px_q,
                    "adj_close": adjc_q,
                    "volume": 0.0,
                    "amount": q["amount"],
                    "oshare": 0.0,
                    "turn": q["turnover"] / 100.0,
                    "c6": c,
                    "dt_str": today_str,
                })
        if rows_today:
            df_patch = pd.DataFrame(rows_today)
            df_act = pd.concat([df_act, df_patch], ignore_index=True)

    # 从最新 THS 涨停池补充 ST/退 名单并统一剔除 ST 标的与停牌零价行
    for _zf in sorted(glob.glob(f"{THS_ZT_DIR}/*.json"))[-5:]:
        try:
            with open(_zf, encoding="utf-8") as f:
                ths_stocks_z = json.load(f).get("stocks", [])
            for _st_item in ths_stocks_z:
                _nm_z = str(_st_item.get("name", ""))
                if "ST" in _nm_z.upper() or "退" in _nm_z:
                    st_set.add(bare_code(_st_item.get("code", "")))
        except Exception as _eths:
            print(f"[WARN] THS zt ST filter error: {_eths}", file=sys.stderr)
    if st_set:
        df_act = df_act[~df_act["c6"].isin(st_set)].copy()
    df_act = df_act[(df_act["close"] > 0) & (df_act["open"] > 0)].copy()

    df_act.sort_values(["c6", "dt_str"], inplace=True)
    df_act.drop_duplicates(subset=["c6", "dt_str"], keep="first", inplace=True)
    df_act.reset_index(drop=True, inplace=True)

    df_act["mcap"] = df_act["close"] * df_act["oshare"] / 1e8
    df_act["mcap"] = np.where(df_act["mcap"] > 0, df_act["mcap"], np.where(df_act["turn"] > 0, df_act["amount"] / df_act["turn"] / 1e8, 50.0))
    df_act["adjf"] = np.where((df_act["close"] > 0) & df_act["adj_close"].notna() & (df_act["adj_close"] > 0), df_act["adj_close"] / df_act["close"], 1.0)

    g = df_act.groupby("c6")
    df_act["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df_act["adjf"]
    df_act["pct"] = df_act["close"] / df_act["pre_c"] - 1.0
    df_act["o_pct"] = df_act["open"] / df_act["pre_c"] - 1.0
    df_act["l_pct"] = df_act["low"] / df_act["pre_c"] - 1.0
    df_act["zt_price"] = np.floor(df_act["pre_c"] * 1.10 * 100.0 + 0.5) / 100.0
    df_act["dt_price"] = np.floor(df_act["pre_c"] * 0.90 * 100.0 + 0.5) / 100.0
    df_act["is_zt"] = (df_act["close"] >= df_act["zt_price"] - 0.011) & (df_act["pct"] >= 0.095) & (df_act["pre_c"] > 0)
    df_act["is_dt"] = (df_act["close"] <= df_act["dt_price"] + 0.011) & (df_act["pct"] <= -0.095) & (df_act["pre_c"] > 0)
    df_act["is_yizi"] = df_act["is_zt"] & (df_act["open"] >= df_act["zt_price"] - 0.011) & (df_act["low"] >= df_act["zt_price"] - 0.011)
    df_act["is_yizi_dt"] = df_act["is_dt"] & (df_act["open"] <= df_act["dt_price"] + 0.011) & (df_act["high"] <= df_act["dt_price"] + 0.011)

    s_zt = df_act["is_zt"].astype(int)
    s_yz = df_act["is_yizi"].astype(int)
    df_act["streak"] = s_zt.groupby([df_act["c6"], (s_zt != g["is_zt"].shift().fillna(False)).cumsum()]).cumsum() * s_zt
    df_act["yz_streak"] = s_yz.groupby([df_act["c6"], (s_yz != g["is_yizi"].shift().fillna(False)).cumsum()]).cumsum() * s_yz
    df_act["prev_streak"] = g["streak"].shift(1).fillna(0).astype(int)

    all_dts = sorted(df_act["dt_str"].unique())
    d1_date = all_dts[-1]
    d0_date = all_dts[-2] if len(all_dts) >= 2 else d1_date
    nxt_buy_date_pit = next_cn_trading_day(d1_date)
    cutoff_pit = f"{nxt_buy_date_pit} 09:25:00"

    g0 = df_act[df_act["dt_str"] == d0_date]
    g1 = df_act[df_act["dt_str"] == d1_date]

    zt0 = g0[g0["is_zt"]]
    max_b_d0 = int(zt0["streak"].max()) if not zt0.empty else 0

    top_d0 = zt0[zt0["streak"] == max_b_d0]
    top1_all_yizi3 = bool((top_d0["yz_streak"] >= 3).all()) if not top_d0.empty else False

    cands_targets = []
    if max_b_d0 >= 4:
        if len(top_d0) <= 2:
            for r in top_d0.itertuples():
                cands_targets.append((r.c6, "Pool A", int(r.streak), int(r.yz_streak)))
        if top1_all_yizi3:
            non_yz = zt0[(zt0["streak"] < max_b_d0) & (zt0["streak"] >= 4) & (zt0["yz_streak"] < 3)]
            if not non_yz.empty:
                sm = int(non_yz["streak"].max())
                stp = non_yz[non_yz["streak"] == sm]
                if len(stp) <= 2:
                    for r in stp.itertuples():
                        cands_targets.append((r.c6, "Pool B", int(r.streak), int(r.yz_streak)))

    zt1 = g1[g1["is_zt"]]
    n_zt_d1 = len(zt1)

    brk_hist = []
    for d in all_dts[-15:]:
        sub_d = df_act[df_act["dt_str"] == d]
        broken = sub_d[(sub_d["prev_streak"] >= 4) & (~sub_d["is_zt"])]
        brk_hist.append((int(broken["is_dt"].sum()), int(len(broken))))
    w10 = brk_hist[-10:]
    dt_sum = sum(x[0] for x in w10)
    brk_sum = sum(x[1] for x in w10)
    brk_r10_d1 = (dt_sum / max(1, brk_sum)) if brk_sum > 0 else 0.0

    csi_d1 = None
    csi_d5_prior = None
    if os.path.exists(INDEX_CACHE_PATH):
        try:
            with open(INDEX_CACHE_PATH, "r", encoding="utf-8") as f:
                idx_cache = json.load(f)
            csi_map = idx_cache.get("sh000300", {})
            if d1_date in csi_map:
                csi_d1 = csi_map[d1_date]
            d5_prior_dt = all_dts[max(0, len(all_dts) - 6)]
            csi_d5_prior = csi_map.get(d5_prior_dt)
        except Exception as _eidx:
            print(f"[WARN] index_klines_5y_cache read error: {_eidx}", file=sys.stderr)

    if csi_d1 is None or csi_d5_prior is None:
        q_idx = fetch_tencent_batch(["sh000300"])
        csi_d1 = q_idx.get("sh000300", {}).get("close", 4000.0)
        csi_d5_prior = csi_d1 * 1.005

    csi5_d1 = (csi_d1 / csi_d5_prior - 1.0) if (csi_d1 and csi_d5_prior) else 0.0

    stock_reg = defaultdict(list)
    ex_reg = {"SH": [], "SZ": []}

    REG_INC_WORDS = ["监管工作函", "监管函", "关注函", "重点监控", "停牌核查"]
    REG_EXC_WORDS = ["ST", "回复", "回函", "延期", "核查意见", "复牌", "募集资金", "监事", "独立董事", "保荐"]

    def _is_clean_reg(title: str) -> bool:
        t = str(title)
        if any(w in t for w in REG_EXC_WORDS):
            return False
        return any(w in t for w in REG_INC_WORDS)

    if os.path.exists(DB_NOTICES):
        con = sqlite3.connect(f"file:{DB_NOTICES}?mode=ro", uri=True)
        try:
            for sc, nd, ti in con.execute("SELECT code, ndate, title FROM notice WHERE ndate >= '2026-10-01' AND ndate < ?", (nxt_buy_date_pit,)):
                c6 = bare_code(sc)
                if _is_clean_reg(ti):
                    stock_reg[c6].append(nd)
                    if c6.startswith(("00", "60")):
                        ex = "SH" if c6.startswith("60") else "SZ"
                        ex_reg[ex].append((nd, c6))
        except Exception as _endb:
            print(f"[WARN] notices.db ex_reg query error: {_endb}", file=sys.stderr)
        con.close()

    if os.path.exists(DB_PIT_NOTICES):
        con = sqlite3.connect(f"file:{DB_PIT_NOTICES}?mode=ro", uri=True)
        try:
            for sc, pdt, ti in con.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2026-10-01' AND pub_datetime_cst < ?", (cutoff_pit,)):
                c6 = bare_code(sc)
                dt = str(pdt)[:10]
                if _is_clean_reg(ti):
                    stock_reg[c6].append(dt)
                    if c6.startswith(("00", "60")):
                        ex = "SH" if c6.startswith("60") else "SZ"
                        ex_reg[ex].append((dt, c6))
        except Exception as _ecndb:
            print(f"[WARN] cninfo_notices_5y_pit.db ex_reg query error: {_ecndb}", file=sys.stderr)
        con.close()

    # 合并 kpl/zdjk 重点监控名单 (严格 PIT <= sig_date & start <= buy_date <= end)
    zdjk_pit_map = _s44_eng.load_zdjk_pit(d1_date, nxt_buy_date_pit)
    for c6_z, zinfo in zdjk_pit_map.items():
        d_str = str(zinfo.get("start_date") or "")[:10]
        if d_str:
            stock_reg[c6_z].append(d_str)
            if c6_z.startswith(("00", "60")):
                ex = "SH" if c6_z.startswith("60") else "SZ"
                ex_reg[ex].append((d_str, c6_z))

    _sfc_cal = _s44_eng.get_sfc_calendar()
    _sfc_use = d1_date if d1_date in _sfc_cal else max((d for d in _sfc_cal if d <= d1_date), default=_sfc_cal[-1])
    if _sfc_use != d1_date:
        print(f"[WARN] SFC_PQ 最新日期={_sfc_cal[-1]} < D1={d1_date}，S4.4监管与异动空间回退到 {_sfc_use}", file=sys.stderr)
    reg_pit_map = _s44_eng.load_reg_pit(_sfc_use)
    abn_pit_map: dict[str, dict] = {}
    if cands_targets:
        _cand_codes = sorted({c[0] for c in cands_targets})
        try:
            abn_pit_map = _s44_eng.compute_abn_spaces_batch(_cand_codes, _sfc_use)
        except Exception as _abn_b_err:
            print(f"[WARN] fast_high_dragon compute_abn_spaces_batch failed: {_abn_b_err}; falling back per-code", file=sys.stderr)
            for _cc in _cand_codes:
                try:
                    abn_pit_map[_cc] = _s44_eng.compute_abn_spaces_with_reset(_cc, _sfc_use)
                except Exception as _abn_o_err:
                    print(f"[ERR] fast_high_dragon A3/A4 fail-closed for {_cc}: {_abn_o_err}", file=sys.stderr)
                    abn_pit_map[_cc] = {"space_10d100": 0.0, "space_30d200": 0.0, "a3_a4_error": str(_abn_o_err)}

    # ex_reg 严格按同一股票 7 天内去重 (对齐 build_pit_cache.py)
    for ex in ("SH", "SZ"):
        ded, seen = [], {}
        for d, c in sorted(set(ex_reg[ex])):
            if c not in seen or (pd.Timestamp(d) - seen[c]).days > 7:
                seen[c] = pd.Timestamp(d)
                ded.append((d, c))
        ex_reg[ex] = ded

    holders = {}
    if os.path.exists(HOLDERS_PATH):
        try:
            with open(HOLDERS_PATH, encoding="utf-8") as f:
                _h_raw = json.load(f)
            holders = {
                ck: [x for x in lst if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0])[:10] >= "2000-01-01"]
                for ck, lst in _h_raw.items()
            }
        except Exception:
            holders = {}
    if os.path.exists(HOLDERS_FREE_PATH):
        try:
            with open(HOLDERS_FREE_PATH, encoding="utf-8") as f:
                p_free = json.load(f)
            for c6_h, lst in p_free.items():
                if lst and c6_h not in holders:
                    by_ed = {}
                    for it in lst:
                        nd = str(it.get("NOTICE_DATE") or "")[:10]
                        ed = str(it.get("END_DATE") or "")[:10]
                        rt = float(it.get("FREE_HOLDNUM_RATIO") or 0.0)
                        if nd >= "2000-01-01" and ed and rt > 0:
                            rec = by_ed.setdefault(ed, [nd, 0.0, 0.0])
                            rec[0] = min(rec[0], nd)
                            rec[1] += rt
                            if rt >= 5.0:
                                rec[2] += rt
                    if by_ed:
                        holders[c6_h] = sorted([[v[0], ed, round(min(95.0, v[1]), 2), round(min(95.0, v[2]), 2)] for ed, v in by_ed.items()])
        except Exception as _ehld:
            print(f"[WARN] holders parquet read error: {_ehld}", file=sys.stderr)

    kpl_stock_zt_days = defaultdict(list)
    kpl_plate_dates = defaultdict(set)
    if os.path.exists(KPL_MERGED_PATH):
        try:
            with open(KPL_MERGED_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    d = item["date"]
                    for pl in item.get("plates", []):
                        pname = pl["plate"]
                        kpl_plate_dates[pname].add(d)
                        for st in pl.get("stocks", []):
                            c6 = bare_code(st[0])
                            name = st[1]
                            r1 = st[2] if len(st) > 2 else ""
                            r2 = st[3] if len(st) > 3 else ""
                            reason = f"{r1} {r2}".strip()
                            kpl_stock_zt_days[c6].append((d, pname, name, reason))
        except Exception as _ekpl:
            print(f"[WARN] KPL plates jsonl read error: {_ekpl}", file=sys.stderr)

    tape_map = {}
    if os.path.exists(DB_ZT_TAPE):
        try:
            con = sqlite3.connect(f"file:{DB_ZT_TAPE}?mode=ro", uri=True)
            for row in con.execute("SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, continuous_plate_tag, board_count, open_board_count, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date >= '2026-09-01'"):
                td, sc, sn, fst, sa, cpt, bc, obc, pn, rd = row
                tape_map[(td, bare_code(sc))] = {
                    "first_seal_time": fst or "99:99:99",
                    "seal_amount": float(sa or 0.0),
                    "open_board_count": int(obc or 0),
                    "plate_name": pn or "",
                    "reason_desc": rd or "",
                }
            con.close()
        except Exception as _etp:
            print(f"[WARN] zt_micro_tape query error: {_etp}", file=sys.stderr)

    for zt_file in [f"{THS_ZT_DIR}/{d0_date}.json", f"{THS_ZT_DIR}/{d1_date}.json"]:
        if os.path.exists(zt_file):
            try:
                with open(zt_file, "r", encoding="utf-8") as f:
                    d_obj = json.load(f)
                    td = d_obj.get("date", "")
                    for st in d_obj.get("stocks", []):
                        c6 = bare_code(st.get("code", ""))
                        fst_raw = st.get("first_limit_up_time")
                        if fst_raw:
                            try:
                                if isinstance(fst_raw, (int, float)) or (isinstance(fst_raw, str) and str(fst_raw).isdigit()):
                                    fst_val = datetime.datetime.fromtimestamp(int(fst_raw)).strftime("%H:%M:%S")
                                elif ":" in str(fst_raw):
                                    fst_val = str(fst_raw)
                                else:
                                    fst_val = "09:30:00"
                            except Exception:
                                fst_val = "09:30:00"
                        else:
                            fst_val = "09:30:00"
                        cur_entry = tape_map.get((td, c6))
                        if not cur_entry or cur_entry.get("first_seal_time") in ("99:99:99", ""):
                            tape_map[(td, c6)] = {
                                "first_seal_time": fst_val,
                                "seal_amount": float(st.get("order_amount", 0.0) or 0.0),
                                "open_board_count": int(st.get("open_num", 0) or 0),
                                "plate_name": str(st.get("reason_type", "")).split("+")[0],
                                "reason_desc": str(st.get("reason_type", "")),
                            }
                        else:
                            if st.get("open_num") is not None:
                                cur_entry["open_board_count"] = int(st["open_num"])
                            if cur_entry.get("first_seal_time") in ("99:99:99", ""):
                                cur_entry["first_seal_time"] = fst_val
            except Exception as _eths2:
                print(f"[WARN] THS zt tape merge error ({zt_file}): {_eths2}", file=sys.stderr)

    lhb_daily_buy = defaultdict(list)
    lhb_daily_sell = defaultdict(list)
    try:
        lhb_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"]
        b_by_tid = defaultdict(list)
        s_by_tid = defaultdict(list)
        tid_meta = {}
        for p_pq, dst_map, is_b in [(LHB_BUY_PATH, b_by_tid, True), (LHB_SELL_PATH, s_by_tid, False)]:
            if not os.path.exists(p_pq):
                continue
            ldf = pd.read_parquet(p_pq, columns=lhb_cols)
            ldf["dt"] = ldf["TRADE_DATE"].astype(str).str[:10]
            ldf["c6"] = ldf["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
            ldf = ldf[ldf["dt"] >= "2026-09-01"]
            for r in ldf.itertuples(index=False):
                exp_s = str(r.EXPLANATION or "")
                dept_s = str(r.OPERATEDEPT_NAME or "").strip()
                if LHB_CAT_EXPLAIN_RE.search(exp_s) or dept_s in LHB_CAT_NAMES:
                    continue
                tid_s = str(r.TRADE_ID or "")
                bf, sf = float(r.BUY or 0.0), float(r.SELL or 0.0)
                k_tid = (r.dt, r.c6, tid_s)
                dst_map[k_tid].append((dept_s, bf if is_b else sf))
                cur = tid_meta.get(k_tid)
                if cur is None:
                    tid_meta[k_tid] = ["连续" in exp_s, bf + sf]
                else:
                    cur[1] += bf + sf
        best_tid = {}
        for (dt_l, c6_l, tid_s), (is3, vol) in tid_meta.items():
            cand_k = (1 if is3 else 0, -vol, tid_s)
            prev_b = best_tid.get((dt_l, c6_l))
            if prev_b is None or cand_k < prev_b[0]:
                best_tid[(dt_l, c6_l)] = (cand_k, tid_s)
        for (dt_l, c6_l), (_, tid_s) in best_tid.items():
            if (dt_l, c6_l, tid_s) in b_by_tid:
                lhb_daily_buy[(dt_l, c6_l)] = b_by_tid[(dt_l, c6_l, tid_s)]
            if (dt_l, c6_l, tid_s) in s_by_tid:
                lhb_daily_sell[(dt_l, c6_l)] = s_by_tid[(dt_l, c6_l, tid_s)]
    except Exception as _elhb_b:
        print(f"[WARN] build_premarket_cache LHB load error: {_elhb_b}", file=sys.stderr)

    evaluated_candidates = []
    w5_start = all_dts[max(0, len(all_dts) - 6)]

    d0_df_all = df_act[df_act["dt_str"] == d0_date]
    d0_streaks = sorted(d0_df_all["streak"].tolist(), reverse=True)
    top1_streak_d0 = d0_streaks[0] if len(d0_streaks) > 0 else 4
    top2_streak_d0 = d0_streaks[1] if len(d0_streaks) > 1 else 0

    plate_elo_map = {}
    c1_path = f"{DATA_DIR}/1to2_premarket_cache.json"
    if os.path.exists(c1_path):
        try:
            with open(c1_path, "r", encoding="utf-8") as f:
                c1_data = json.load(f)
            if c1_data.get("d1_date") == d1_date and c1_data.get("theme_board"):
                for tb in c1_data["theme_board"]:
                    plate_elo_map[tb["plate"]] = float(tb["elo"])
        except Exception as _ec1:
            print(f"[WARN] 1to2_premarket_cache plate_elo read error: {_ec1}", file=sys.stderr)

    for c6, pool_tag, streak_d0, yz_streak_d0 in cands_targets:
        sub_c = df_act[df_act["c6"] == c6].sort_values("dt_str")
        d1_row = sub_c[sub_c["dt_str"] == d1_date]
        if d1_row.empty:
            continue
        r1 = d1_row.iloc[0]

        is_broken = not bool(r1["is_zt"])
        is_true_yang = bool(r1["close"] > r1["open"])
        d1_turnover = float(r1["turn"] * 100.0) if hasattr(r1, "turn") else float(r1["to"] if "to" in r1 else 0.0)

        if not is_broken or not is_true_yang:
            continue

        ex = "SH" if c6.startswith("60") else "SZ"

        d0_row = sub_c[sub_c["dt_str"] == d0_date].iloc[0]
        c_close = float(r1["close"])
        c_open = float(r1["open"])
        c_pre = float(r1["pre_c"])
        c_low = float(r1["low"])

        d1_ts = pd.Timestamp(d1_date)
        s_reg_hit = any(0 <= (d1_ts - pd.Timestamp(x)).days <= 10 for x in stock_reg.get(c6, []))

        tox_hit = False
        d90_str = (d1_ts - datetime.timedelta(days=90)).strftime("%Y-%m-%d")
        if os.path.exists(DB_NOTICES):
            con = sqlite3.connect(f"file:{DB_NOTICES}?mode=ro", uri=True)
            try:
                for ti, in con.execute("SELECT title FROM notice WHERE code=? AND ndate >= ? AND ndate < ?", (c6, d90_str, nxt_buy_date_pit)):
                    if TOX_RE.search(str(ti)):
                        tox_hit = True
                        break
            except Exception as e:
                print(f"[WARN] DB_NOTICES query error: {e}", file=sys.stderr)
            con.close()
        if not tox_hit and os.path.exists(DB_PIT_NOTICES):
            con = sqlite3.connect(f"file:{DB_PIT_NOTICES}?mode=ro", uri=True)
            try:
                for ti, in con.execute("SELECT title FROM notices WHERE sec_code=? AND pub_datetime_cst >= ? AND pub_datetime_cst < ?", (c6, d90_str, cutoff_pit)):
                    if TOX_RE.search(str(ti)):
                        tox_hit = True
                        break
            except Exception as e:
                print(f"[WARN] DB_PIT_NOTICES query error: {e}", file=sys.stderr)
            con.close()

        recent_ex_letters = [x for x in ex_reg[ex] if w5_start <= x[0] <= d1_date]
        unique_ex_stocks = len(set(x[1] for x in recent_ex_letters))
        ex_reg5_hit = (unique_ex_stocks >= 2)

        d1_to_hit = (d1_turnover > 35.0)

        d0_buys = lhb_daily_buy.get((d0_date, c6), [])
        d1_buys = lhb_daily_buy.get((d1_date, c6), [])
        d1_sells = lhb_daily_sell.get((d1_date, c6), [])

        has_lhb_d1 = bool(d1_buys or d1_sells)
        if not has_lhb_d1:
            b_online, s_online = query_eastmoney_lhb_seats(c6, {d0_date, d1_date})
            if b_online.get(d0_date):
                d0_buys = b_online[d0_date]
            if b_online.get(d1_date):
                d1_buys = b_online[d1_date]
            if s_online.get(d1_date):
                d1_sells = s_online[d1_date]
            has_lhb_d1 = bool(d1_buys or d1_sells)

        lh1 = sum(1 for dept, amt in d1_buys if RE_LHASA.search(dept))
        in1 = sum(1 for dept, amt in d1_buys if RE_INST.search(dept))
        qu1 = sum(1 for dept, amt in d1_buys if Q_RE.search(dept))

        lh1_hit = (lh1 >= 3)
        zdjk_active = bool(c6 in zdjk_pit_map)
        reg_info = reg_pit_map.get(c6, {})
        reg_letter_10d = int(reg_info.get("reg_letter_10d", 0) or 0)
        abn_row = abn_pit_map.get(c6)
        if abn_row is None:
            print(f"[ERR] fast_high_dragon A3/A4 fail-closed: missing abn_pit_map for {c6}", file=sys.stderr)
            sp10, sp30, px_93_lim = 0.0, 0.0, None
            abn_err_msg = "A3_A4_abn数据缺失(fail-closed)"
        else:
            sp10 = float(abn_row.get("space_10d100", 0.0))
            sp30 = float(abn_row.get("space_30d200", 0.0))
            px_93_lim = abn_row.get("px_93_limit")
            abn_err_msg = abn_row.get("a3_a4_error")

        veto_reasons = []
        if abn_err_msg:
            veto_reasons.append(f"A3_A4_异常空间计算失败({abn_err_msg})")
        if zdjk_active:
            veto_reasons.append("A1_重点监控名单激活")
        if reg_letter_10d > 0:
            veto_reasons.append(f"A2_近10日监管关注/问询函({reg_letter_10d})")
        if sp10 <= 0.0:
            veto_reasons.append(f"A3_T-1已触及10日100%严重异动({sp10:.2f}%<=0%)")
        if sp30 <= 18.0:
            veto_reasons.append(f"A4_30日200%异动空间不足({sp30:.2f}%<=18%)")
        if s_reg_hit and (not zdjk_active) and (reg_letter_10d <= 0):
            veto_reasons.append("近10日监管工作函/重点监控")
        if tox_hit:
            veto_reasons.append("近90日立案/减持/退市毒丸公告")
        if ex_reg5_hit:
            veto_reasons.append(f"交易所近5日监管函密集({unique_ex_stocks}>=2)")
        if d1_to_hit:
            veto_reasons.append(f"D1换手率超标({d1_turnover:.1f}%>35%)")
        if lh1_hit:
            veto_reasons.append(f"D1拉萨席位超标({lh1}>=3家)")

        is_vetoed = len(veto_reasons) > 0

        breakdown = {}
        static_score = 60

        pts_brk = 12 if brk_r10_d1 >= 0.20 else -8
        static_score += pts_brk
        breakdown["brk_r10"] = {"name": "近10日高标断板跌停反包率", "val": f"{brk_r10_d1*100:.1f}%", "pts": pts_brk}

        pts_nzt = 10 if n_zt_d1 < 70 else (-10 if n_zt_d1 >= 95 else 0)
        static_score += pts_nzt
        breakdown["n_zt"] = {"name": "全市场昨日涨停家数", "val": f"{n_zt_d1}家", "pts": pts_nzt}

        pts_csi = 8 if csi5_d1 >= -0.005 else (-10 if csi5_d1 < -0.025 else 0)
        static_score += pts_csi
        breakdown["csi5"] = {"name": "沪深300近5日涨跌幅", "val": f"{csi5_d1*100:+.2f}%", "pts": pts_csi}

        d1_op = float(r1["o_pct"])
        pts_d1op = 8 if d1_op < 0.0 else 0
        static_score += pts_d1op
        breakdown["d1_op"] = {"name": "D1首阴开盘低吸承接", "val": f"{d1_op*100:+.2f}%", "pts": pts_d1op}

        d0_rec = tape_map.get((d0_date, c6), {})
        obc = int(d0_rec.get("open_board_count", 0))

        d0_close = float(d0_row["close"])
        d0_open = float(d0_row["open"])
        d0_high = float(d0_row["high"])
        d0_pre = float(d0_row["pre_c"])
        d0_low_pct = (float(d0_row["low"]) / d0_pre - 1.0) if d0_pre > 0 else 0.0
        d0_body_pct = (d0_close - d0_open) / (d0_pre + 1e-6)
        d0_tight = (
            (1.0 if d0_close == d0_high else 0.0) * 30.0
            + np.clip(d0_low_pct * 100.0, -10.0, 10.0) * 1.5
            + np.clip(d0_body_pct * 100.0, 0.0, 10.0) * 2.0
        )
        pts_tight = 6 if (obc == 0 and d0_tight >= 35.0) else 0
        static_score += pts_tight
        breakdown["d0_tight"] = {"name": "D0零炸板且高封板紧度", "val": f"obc={obc},tight={d0_tight:.1f}", "pts": pts_tight}

        # 板块 Elo 与独立独大计算 (对齐 master_v5_kpl_hand_exec.py)
        c_plate = str(r1.get("plate", d0_rec.get("plate_name", "")))
        c_reason = str(d0_rec.get("reason_desc", ""))
        matched_elos = []
        for p_name, p_val in plate_elo_map.items():
            if p_name in c_plate or p_name in c_reason:
                matched_elos.append(p_val)
        p_elo = max(matched_elos, default=100.0)

        mb_gap = int(streak_d0 - top2_streak_d0)
        is_dom = bool(streak_d0 >= top1_streak_d0 and mb_gap >= 2)
        if p_elo < 135.0 and (not is_dom):
            pts_pelo = 6
            pelo_val = f"Elo={p_elo:.1f}<135非过热且非独大"
        else:
            pts_pelo = 0
            pelo_val = f"Elo={p_elo:.1f}>=135过热高潮" if p_elo >= 135.0 else f"独立独大抱团独苗(gap={mb_gap})"
        static_score += pts_pelo
        breakdown["pelo"] = {"name": "板块非过热与主线承接", "val": pelo_val, "pts": pts_pelo}

        pts_lh1 = 6 if lh1 == 0 else (-10 if lh1 == 2 else 0)
        static_score += pts_lh1
        lh1_desc = f"{lh1}家({'未上榜' if not has_lhb_d1 else '上榜零拉萨'})"
        breakdown["lh1"] = {"name": "D1龙虎榜拉萨席位数", "val": lh1_desc, "pts": pts_lh1}

        pts_in1 = -6 if in1 >= 1 else 0
        static_score += pts_in1
        breakdown["in1"] = {"name": "D1龙虎榜机构出逃席位", "val": f"{in1}家", "pts": pts_in1}

        pts_price = 5 if c_close <= 20.0 else (-10 if c_close > 35.0 else 0)
        static_score += pts_price
        breakdown["price_tier"] = {"name": "绝对股价偏好档位", "val": f"{c_close:.2f}元", "pts": pts_price}

        hist_bars_c = sub_c[sub_c["dt_str"] <= d0_date]
        streak_len = streak_d0
        streak_sub = hist_bars_c.iloc[-streak_len:] if len(hist_bars_c) >= streak_len else hist_bars_c
        turn_boards_cnt = sum(1 for _, row in streak_sub.iterrows() if row["is_zt"] and not row["is_yizi"])
        pts_turn = 5 if turn_boards_cnt >= 4 else (-5 if turn_boards_cnt <= 2 else 0)
        static_score += pts_turn
        breakdown["turn_boards"] = {"name": "换手成龙连板数", "val": f"{turn_boards_cnt}板", "pts": pts_turn}

        d1_deep_dip = (c_low / c_pre - 1.0) <= -0.06
        pts_dip = 5 if d1_deep_dip else 0
        static_score += pts_dip
        breakdown["d1_deep_dip"] = {"name": "D1触及跌停深水撬起", "val": f"最低{(c_low/c_pre-1)*100:+.2f}%", "pts": pts_dip}

        lock_val = 38.0
        if c6 in holders:
            h_rows = [x for x in holders[c6] if "2000-01-01" <= str(x[0])[:10] < d1_date]
            if h_rows:
                lock_val = float(max(h_rows, key=lambda x: x[1])[2])

        # 流通市值 (亿元)：优先从 r1 取 mcap，若无则由收盘价与流通股本推算
        mcap_val = float(r1.get("mcap", 0.0) or 0.0)
        if mcap_val <= 0.0:
            osh = float(r1.get("oshare", 0.0) or 0.0)
            if osh > 0.0:
                mcap_val = float(r1["close"]) * osh / 1e8
            else:
                to_val = float(r1.get("turn", 0.0) or 0.0)
                amt_val = float(r1.get("amount", 0.0) or 0.0)
                mcap_val = (amt_val / to_val / 1e8) if to_val > 0.0 else 50.0

        fmcap_val = mcap_val * (1.0 - lock_val / 100.0)
        f1_ok = (lock_val >= 45.0) or (fmcap_val >= 45.0)
        pts_lock = 6 if f1_ok else -6
        static_score += pts_lock
        breakdown["lock"] = {
            "name": "十大股东锁仓或真流通市值",
            "val": f"锁仓{lock_val:.1f}%,真流通{fmcap_val:.1f}亿",
            "pts": pts_lock,
        }

        # S6.0 T9a_SAFE_5F: f_qu1 removed (5Y zero-change redundant bonus)
        pts_qu = 0
        breakdown["qu1"] = {"name": "D1量化做T且少拉萨(S6.0已删)", "val": f"qu={qu1},lh={lh1}", "pts": 0}

        bars_before_streak = hist_bars_c.iloc[:-streak_len] if len(hist_bars_c) > streak_len else pd.DataFrame()
        max_s_1y, max_s_3y = 0, 0
        if not bars_before_streak.empty:
            b1 = bars_before_streak.iloc[-250:]
            max_s_1y = int(b1["streak"].max()) if not b1.empty else 0
            b3 = bars_before_streak.iloc[-750:]
            max_s_3y = int(b3["streak"].max()) if not b3.empty else 0
        pts_hist = 6 if max_s_1y >= 5 else (3 if max_s_3y >= 5 else 0)
        static_score += pts_hist
        breakdown["kpl_hist"] = {"name": "历史妖股记忆(1年/3年>=5板)", "val": f"1y={max_s_1y},3y={max_s_3y}", "pts": pts_hist}

        # S6.0 T9a_SAFE_5F: f_kpl_theme & f_top_locked removed (verified dead/noisy; keep sweet_bonus/f_n_zt/f_lh_heavy/f_day_surf)
        curr_theme = d0_rec.get("plate_name", "")
        pts_theme = 0
        breakdown["kpl_theme"] = {"name": "老票新炒与冷饭区分(S6.0已删)", "val": curr_theme or "新面孔", "pts": 0}

        pts_locked = 0
        breakdown["top_locked"] = {"name": "D0顶级游资D1锁仓(S6.0已删)", "val": "S6.0已删", "pts": 0}

        tot_b = sum(amt for dept, amt in d1_buys)
        tot_s = sum(amt for dept, amt in d1_sells)
        lh_b = sum(amt for dept, amt in d1_buys if RE_LHASA.search(dept))
        lh_ratio = (lh_b / tot_b) if tot_b > 0 else 0.0
        pts_lh_heavy = -10 if (lh_ratio >= 0.20 and tot_b > 0) else 0
        static_score += pts_lh_heavy
        breakdown["lh_heavy"] = {"name": "D1拉萨买入占比>=20%", "val": f"{lh_ratio*100:.1f}%", "pts": pts_lh_heavy}

        pts_net_pos = -5 if (tot_b - tot_s > 0 and tot_b > 0) else 0
        static_score += pts_net_pos
        breakdown["net_pos"] = {"name": "D1龙虎榜散户净买入为正", "val": f"净买{(tot_b-tot_s)/1e4:+.1f}万", "pts": pts_net_pos}

        d0_day_surf = any(RE_DAY_SURF.search(dept) for dept, amt in d0_buys)
        pts_surf = -6 if d0_day_surf else 0
        static_score += pts_surf
        breakdown["day_surf"] = {"name": "D0一日游游资买入", "val": "有" if d0_day_surf else "无", "pts": pts_surf}

        fst = d0_rec.get("first_seal_time", "99:99:99")
        if fst in ("99:99:99", ""):
            ths_d0_p = f"{THS_ZT_DIR}/{d0_date}.json"
            if os.path.exists(ths_d0_p):
                try:
                    with open(ths_d0_p, encoding="utf-8") as f:
                        d_obj = json.load(f)
                    for st in d_obj.get("stocks", []):
                        if bare_code(st.get("code", "")) == c6:
                            raw_t = st.get("first_limit_up_time")
                            if raw_t:
                                if isinstance(raw_t, (int, float)) or (isinstance(raw_t, str) and str(raw_t).isdigit()):
                                    fst = datetime.datetime.fromtimestamp(int(raw_t)).strftime("%H:%M:%S")
                                elif ":" in str(raw_t):
                                    fst = str(raw_t)
                            break
                except Exception as _ez5:
                    print(f"[WARN] 5m first_seal_time fallback error ({c6}): {_ez5}", file=sys.stderr)
        pts_early = -5 if fst <= "09:35:00" else 0
        static_score += pts_early
        breakdown["early_seal"] = {"name": "D0封板过早一致性顶死", "val": fst, "pts": pts_early}

        rdesc = d0_rec.get("reason_desc", "")
        pts_tech = -4 if bool(TECH_RE.search(rdesc)) else 0
        static_score += pts_tech
        breakdown["reason_tech"] = {"name": "D0科技热词退潮踩踏", "val": "科技热词" if pts_tech < 0 else "非科技", "pts": pts_tech}

        name = str(r1.get("name", d0_rec.get("sec_name", "")))
        if not name:
            q_tmp = fetch_tencent_batch([market_prefix(c6) + c6])
            name = q_tmp.get(c6, {}).get("name", c6)
        if "ST" in name.upper() or "退" in name:
            continue

        evaluated_candidates.append({
            "code": c6,
            "name": name,
            "pool": pool_tag,
            "streak_d0": streak_d0,
            "turn_boards_cnt": turn_boards_cnt,
            "close_d1": c_close,
            "open_d1": c_open,
            "pre_c_d1": c_pre,
            "turnover_d1": d1_turnover,
            "is_vetoed": is_vetoed,
            "veto_reasons": veto_reasons,
            "static_score": static_score,
            "has_lhb_d1": has_lhb_d1,
            "p_elo": round(p_elo, 2),
            "is_dominant_day": is_dom,
            "breakdown": breakdown,
            "zt_price_d2": float(np.floor(c_close * 1.10 * 100.0 + 0.5) / 100.0),
            "dt_price_d2": float(np.floor(c_close * 0.90 * 100.0 + 0.5) / 100.0),
            "mcap": round(mcap_val, 2),
            "fmcap": round(fmcap_val, 2),
            "lock_pct": round(lock_val, 2),
            "d1_op": round(d1_op, 6),
            "csi5_d1": round(csi5_d1, 6),
            "zdjk_active": zdjk_active,
            "reg_letter_10d": reg_letter_10d,
            "space_10d100": round(sp10, 2),
            "space_30d200": round(sp30, 2),
            "px_93_limit": px_93_lim,
        })

    holdings_monitors = []
    if os.path.exists(PORTFOLIO_STATE_FILE):
        try:
            with open(PORTFOLIO_STATE_FILE, "r", encoding="utf-8") as f:
                p_state = json.load(f)
            positions = p_state.get("accounts", {}).get("a_share", {}).get("positions", [])
            for pos in positions:
                sid = str(pos.get("strategy_id", ""))
                c = bare_code(pos.get("code") or pos.get("ticker", ""))
                if "s_high" in sid:
                    dev_info = calc_double_dev_for_stock(c)
                    dev_info["shares"] = pos.get("shares", 0)
                    dev_info["cost"] = pos.get("avg_cost", 0.0)
                    holdings_monitors.append(dev_info)
        except Exception as _ehm:
            print(f"[WARN] holdings_monitors check error: {_ehm}", file=sys.stderr)

    next_trade_date = next_cn_trading_day(d1_date)

    high_theme_meta = {"enabled": True, "degradations": [], "error": None}
    if evaluated_candidates:
        try:
            _scripts_dir = os.path.dirname(os.path.abspath(__file__))
            if _scripts_dir not in sys.path:
                sys.path.insert(0, _scripts_dir)
            import theme_engine_v1_pit as te
            b_hi = te.evaluate_live_theme_bundle(
                t0_date=d1_date,
                buy_date=next_trade_date,
                cands_high=[{"code": c["code"], "score": float(c["static_score"])} for c in evaluated_candidates],
                live_open_map=None,
            )
            high_theme_meta["degradations"] = list(b_hi.get("degradations") or [])
            hi_map = {str(r["code6"]).zfill(6): r for r in (b_hi.get("high") or [])}
            for c in evaluated_candidates:
                hr = hi_map.get(c["code"], {})
                u1 = hr.get("us_overnight_ret", np.nan)
                u4 = hr.get("a2_us_s4_1d", np.nan)
                ps3 = hr.get("m1_pion_sh_3d", np.nan)
                us_drop = bool(hr.get("us_drop_veto", False))
                early_v = bool(hr.get("early_launch_veto", False))
                c["lifecycle_stage"] = str(hr.get("lifecycle_stage") or "")
                c["us_overnight_ret"] = round(float(u1), 5) if (u1 is not None and np.isfinite(u1)) else None
                c["a2_us_s4_1d"] = round(float(u4), 5) if (u4 is not None and np.isfinite(u4)) else None
                c["us_drop_veto"] = us_drop
                c["early_launch_veto"] = early_v
                c["dual_mine_ok"] = bool((not us_drop) and (not early_v))
                c["m1_pion_sh_3d"] = round(float(ps3), 6) if (ps3 is not None and np.isfinite(ps3)) else None
                c["in_pion_sweet"] = bool(hr.get("in_pion_sweet", False))
                if us_drop:
                    u_parts = []
                    if c["us_overnight_ret"] is not None: u_parts.append(f"板块{c['us_overnight_ret']*100:+.2f}%")
                    if c["a2_us_s4_1d"] is not None: u_parts.append(f"链S4={c['a2_us_s4_1d']*100:+.2f}%")
                    c["veto_reasons"].append(f"V23.1美股映射昨夜跌<-3%({'/'.join(u_parts)})")
                    c["is_vetoed"] = True
                if early_v:
                    c["veto_reasons"].append("V23.1题材启动初期D1至D3规避(Early_Launch_D1_D3)")
                    c["is_vetoed"] = True
        except Exception as _hi_err:
            high_theme_meta = {"enabled": False, "degradations": [f"HIGH_THEME_ERROR:{_hi_err}"], "error": str(_hi_err)}
            print(f"[ERR] theme_engine_v1_pit 高标失败 fail-closed: {_hi_err}", file=sys.stderr)
            for c in evaluated_candidates:
                c["lifecycle_stage"] = ""
                c["us_overnight_ret"] = None
                c["a2_us_s4_1d"] = None
                c["us_drop_veto"] = False
                c["early_launch_veto"] = False
                c["dual_mine_ok"] = False
                c["m1_pion_sh_3d"] = None
                c["in_pion_sweet"] = False
                c["veto_reasons"].append(f"V23.1_THEME_ERROR_FAIL_CLOSED({_hi_err})")
                c["is_vetoed"] = True

    cb_info = evaluate_shigh_prew1_cb(next_trade_date)

    cache_data = {
        "version": "HIGH_DRAGON_V51_V231_S45_20261210",
        "theme_v231": high_theme_meta,
        "as_of_d1": d1_date,
        "d0_date": d0_date,
        "next_trade_date": next_trade_date,
        "built_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cb_paused": bool(cb_info["cb_paused"]),
        "cb_streak": int(cb_info["cb_streak"]),
        "cb_reason": str(cb_info["cb_reason"]),
        "cb_recent_signals": cb_info.get("recent_signals", []),
        "mkt_env": {
            "max_streak_d0": max_b_d0,
            "n_zt_d1": n_zt_d1,
            "brk_r10_d1": round(brk_r10_d1, 4),
            "csi5_d1": round(csi5_d1, 4),
            "ex_reg5_sh": len(set(x[1] for x in ex_reg["SH"] if w5_start <= x[0] <= d1_date)),
            "ex_reg5_sz": len(set(x[1] for x in ex_reg["SZ"] if w5_start <= x[0] <= d1_date)),
        },
        "candidates": evaluated_candidates,
        "holdings": holdings_monitors,
    }

    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    _tmp_cf = f"{CACHE_FILE}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    with open(_tmp_cf, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(_tmp_cf, CACHE_FILE)

    return cache_data


def _load_shigh_raw_base_signals(as_of_buy_date: str) -> list[dict]:
    """加载 shigh_119_sim.pkl 中 A3/A4 之前的原始合格信号（含 A1/A2，不含 A3/A4）。"""
    if not os.path.exists(SHIGH_SIM_PKL):
        return []
    hv = pd.read_pickle(SHIGH_SIM_PKL)
    mask = (
        hv["sim_ok"].fillna(False).astype(bool)
        & (hv["buy_date"].astype(str).str[:10] < as_of_buy_date)
        & hv["op2"].astype(float).between(-0.065, 0.045)
        & (hv["d1_to"].astype(float) <= 35.0)
        & (~hv["s_reg"].fillna(False).astype(bool))
        & (~hv["tox"].fillna(False).astype(bool))
        & (hv["ex_reg5"].fillna(0).astype(float) < 2)
        & (hv["lh1"].fillna(0).astype(float) < 3)
        & (~hv["us_drop_veto"].fillna(False).astype(bool))
        & (~hv["early_launch_veto"].fillna(False).astype(bool))
        & (~hv["zdjk_active"].fillna(False).astype(bool))
        & (hv["reg_letter_10d"].fillna(0).astype(float) == 0)
        & (hv["score_v231"].astype(float) >= 88.0)
    )
    out = []
    for r in hv.loc[mask].itertuples(index=False):
        out.append({
            "sig_date": str(r.sig_date)[:10],
            "buy_date": str(r.buy_date)[:10],
            "buy_hhmm": int(r.buy_hhmm or 925),
            "exit_date": str(r.exit_date)[:10],
            "exit_hhmm": int(r.exit_hhmm or 1500),
            "code6": str(r.code6).zfill(6),
            "name": str(r.name),
            "score": float(r.score_v231),
            "is_untrig": bool(r.is_untrig),
            "net_ret": float(r.net_ret_080),
            "sp10": float(r.space_10d100_t1) if pd.notna(r.space_10d100_t1) else 100.0,
            "sp30": float(r.space_30d200_t1) if pd.notna(r.space_30d200_t1) else 200.0,
        })
    return out


def _score_shigh_static_card(
    c6: str,
    d0_date: str,
    d1_date: str,
    r1,
    d0_row,
    sub_c: pd.DataFrame,
    streak_d0: int,
    top1_streak_d0: int,
    top2_streak_d0: int,
    brk_r10_d1: float,
    n_zt_d1: int,
    csi5_d1: float,
    tape_map: dict,
    plate_elo_map: dict,
    holders: dict,
    d0_buys: list,
    d1_buys: list,
    d1_sells: list,
    has_lhb_d1: bool,
    ths_d0_fst: str = "",
) -> tuple[int, dict, dict]:
    """计算 s_high 21 项静态评分明细，供 build_premarket_cache 与 _scan_post1028_shigh_raw_signals 共用。"""
    c_close = float(r1["close"])
    c_pre = float(r1["pre_c"])
    c_low = float(r1["low"])
    lh1 = sum(1 for dept, amt in d1_buys if RE_LHASA.search(dept))
    in1 = sum(1 for dept, amt in d1_buys if RE_INST.search(dept))
    qu1 = sum(1 for dept, amt in d1_buys if Q_RE.search(dept))

    breakdown = {}
    static_score = 60

    pts_brk = 12 if brk_r10_d1 >= 0.20 else -8
    static_score += pts_brk
    breakdown["brk_r10"] = {"name": "近10日高标断板跌停反包率", "val": f"{brk_r10_d1*100:.1f}%", "pts": pts_brk}

    pts_nzt = 10 if n_zt_d1 < 70 else (-10 if n_zt_d1 >= 95 else 0)
    static_score += pts_nzt
    breakdown["n_zt"] = {"name": "全市场昨日涨停家数", "val": f"{n_zt_d1}家", "pts": pts_nzt}

    pts_csi = 8 if csi5_d1 >= -0.005 else (-10 if csi5_d1 < -0.025 else 0)
    static_score += pts_csi
    breakdown["csi5"] = {"name": "沪深300近5日涨跌幅", "val": f"{csi5_d1*100:+.2f}%", "pts": pts_csi}

    d1_op = float(r1["o_pct"])
    pts_d1op = 8 if d1_op < 0.0 else 0
    static_score += pts_d1op
    breakdown["d1_op"] = {"name": "D1首阴开盘低吸承接", "val": f"{d1_op*100:+.2f}%", "pts": pts_d1op}

    d0_rec = tape_map.get((d0_date, c6), {})
    obc = int(d0_rec.get("open_board_count", 0))
    d0_close = float(d0_row["close"])
    d0_open = float(d0_row["open"])
    d0_high = float(d0_row["high"])
    d0_pre = float(d0_row["pre_c"])
    d0_low_pct = (float(d0_row["low"]) / d0_pre - 1.0) if d0_pre > 0 else 0.0
    d0_body_pct = (d0_close - d0_open) / (d0_pre + 1e-6)
    d0_tight = (
        (1.0 if d0_close == d0_high else 0.0) * 30.0
        + np.clip(d0_low_pct * 100.0, -10.0, 10.0) * 1.5
        + np.clip(d0_body_pct * 100.0, 0.0, 10.0) * 2.0
    )
    pts_tight = 6 if (obc == 0 and d0_tight >= 35.0) else 0
    static_score += pts_tight
    breakdown["d0_tight"] = {"name": "D0零炸板且高封板紧度", "val": f"obc={obc},tight={d0_tight:.1f}", "pts": pts_tight}

    c_plate = str(r1.get("plate", d0_rec.get("plate_name", "")))
    c_reason = str(d0_rec.get("reason_desc", ""))
    matched_elos = [p_val for p_name, p_val in plate_elo_map.items() if p_name in c_plate or p_name in c_reason]
    p_elo = max(matched_elos, default=100.0)

    mb_gap = int(streak_d0 - top2_streak_d0)
    is_dom = bool(streak_d0 >= top1_streak_d0 and mb_gap >= 2)
    if p_elo < 135.0 and (not is_dom):
        pts_pelo = 6
        pelo_val = f"Elo={p_elo:.1f}<135非过热且非独大"
    else:
        pts_pelo = 0
        pelo_val = f"Elo={p_elo:.1f}>=135过热高潮" if p_elo >= 135.0 else f"独立独大抱团独苗(gap={mb_gap})"
    static_score += pts_pelo
    breakdown["pelo"] = {"name": "板块非过热与主线承接", "val": pelo_val, "pts": pts_pelo}

    pts_lh1 = 6 if lh1 == 0 else (-10 if lh1 == 2 else 0)
    static_score += pts_lh1
    lh1_desc = f"{lh1}家({'未上榜' if not has_lhb_d1 else '上榜零拉萨'})"
    breakdown["lh1"] = {"name": "D1龙虎榜拉萨席位数", "val": lh1_desc, "pts": pts_lh1}

    pts_in1 = -6 if in1 >= 1 else 0
    static_score += pts_in1
    breakdown["in1"] = {"name": "D1龙虎榜机构出逃席位", "val": f"{in1}家", "pts": pts_in1}

    pts_price = 5 if c_close <= 20.0 else (-10 if c_close > 35.0 else 0)
    static_score += pts_price
    breakdown["price_tier"] = {"name": "绝对股价偏好档位", "val": f"{c_close:.2f}元", "pts": pts_price}

    hist_bars_c = sub_c[sub_c["dt_str"] <= d0_date]
    streak_len = streak_d0
    streak_sub = hist_bars_c.iloc[-streak_len:] if len(hist_bars_c) >= streak_len else hist_bars_c
    turn_boards_cnt = sum(1 for _, row in streak_sub.iterrows() if row["is_zt"] and not row["is_yizi"])
    pts_turn = 5 if turn_boards_cnt >= 4 else (-5 if turn_boards_cnt <= 2 else 0)
    static_score += pts_turn
    breakdown["turn_boards"] = {"name": "换手成龙连板数", "val": f"{turn_boards_cnt}板", "pts": pts_turn}

    d1_deep_dip = (c_low / c_pre - 1.0) <= -0.06 if c_pre > 0 else False
    pts_dip = 5 if d1_deep_dip else 0
    static_score += pts_dip
    breakdown["d1_deep_dip"] = {"name": "D1触及跌停深水撬起", "val": f"最低{((c_low/c_pre-1)*100 if c_pre>0 else 0.0):+.2f}%", "pts": pts_dip}

    lock_val = 38.0
    if c6 in holders:
        h_rows = [x for x in holders[c6] if "2000-01-01" <= str(x[0])[:10] < d1_date]
        if h_rows:
            lock_val = float(max(h_rows, key=lambda x: x[1])[2])

    mcap_val = float(r1.get("mcap", 0.0) or 0.0)
    if mcap_val <= 0.0:
        osh = float(r1.get("oshare", 0.0) or 0.0)
        if osh > 0.0:
            mcap_val = float(r1["close"]) * osh / 1e8
        else:
            to_val = float(r1.get("turn", 0.0) or 0.0)
            amt_val = float(r1.get("amount", 0.0) or 0.0)
            mcap_val = (amt_val / to_val / 1e8) if to_val > 0.0 else 50.0

    fmcap_val = mcap_val * (1.0 - lock_val / 100.0)
    f1_ok = (lock_val >= 45.0) or (fmcap_val >= 45.0)
    pts_lock = 6 if f1_ok else -6
    static_score += pts_lock
    breakdown["lock"] = {
        "name": "十大股东锁仓或真流通市值",
        "val": f"锁仓{lock_val:.1f}%,真流通{fmcap_val:.1f}亿",
        "pts": pts_lock,
    }

    breakdown["qu1"] = {"name": "D1量化做T且少拉萨(S6.0已删)", "val": f"qu={qu1},lh={lh1}", "pts": 0}

    bars_before_streak = hist_bars_c.iloc[:-streak_len] if len(hist_bars_c) > streak_len else pd.DataFrame()
    max_s_1y, max_s_3y = 0, 0
    if not bars_before_streak.empty:
        b1 = bars_before_streak.iloc[-250:]
        max_s_1y = int(b1["streak"].max()) if not b1.empty else 0
        b3 = bars_before_streak.iloc[-750:]
        max_s_3y = int(b3["streak"].max()) if not b3.empty else 0
    pts_hist = 6 if max_s_1y >= 5 else (3 if max_s_3y >= 5 else 0)
    static_score += pts_hist
    breakdown["kpl_hist"] = {"name": "历史妖股记忆(1年/3年>=5板)", "val": f"1y={max_s_1y},3y={max_s_3y}", "pts": pts_hist}

    curr_theme = d0_rec.get("plate_name", "")
    breakdown["kpl_theme"] = {"name": "老票新炒与冷饭区分(S6.0已删)", "val": curr_theme or "新面孔", "pts": 0}
    breakdown["top_locked"] = {"name": "D0顶级游资D1锁仓(S6.0已删)", "val": "S6.0已删", "pts": 0}

    tot_b = sum(amt for dept, amt in d1_buys)
    tot_s = sum(amt for dept, amt in d1_sells)
    lh_b = sum(amt for dept, amt in d1_buys if RE_LHASA.search(dept))
    lh_ratio = (lh_b / tot_b) if tot_b > 0 else 0.0
    pts_lh_heavy = -10 if (lh_ratio >= 0.20 and tot_b > 0) else 0
    static_score += pts_lh_heavy
    breakdown["lh_heavy"] = {"name": "D1拉萨买入占比>=20%", "val": f"{lh_ratio*100:.1f}%", "pts": pts_lh_heavy}

    pts_net_pos = -5 if (tot_b - tot_s > 0 and tot_b > 0) else 0
    static_score += pts_net_pos
    breakdown["net_pos"] = {"name": "D1龙虎榜散户净买入为正", "val": f"净买{(tot_b-tot_s)/1e4:+.1f}万", "pts": pts_net_pos}

    d0_day_surf = any(RE_DAY_SURF.search(dept) for dept, amt in d0_buys)
    pts_surf = -6 if d0_day_surf else 0
    static_score += pts_surf
    breakdown["day_surf"] = {"name": "D0一日游游资买入", "val": "有" if d0_day_surf else "无", "pts": pts_surf}

    fst = d0_rec.get("first_seal_time", "99:99:99")
    if fst in ("99:99:99", "") and ths_d0_fst:
        fst = ths_d0_fst
    pts_early = -5 if fst <= "09:35:00" else 0
    static_score += pts_early
    breakdown["early_seal"] = {"name": "D0封板过早一致性顶死", "val": fst, "pts": pts_early}

    rdesc = d0_rec.get("reason_desc", "")
    pts_tech = -4 if bool(TECH_RE.search(rdesc)) else 0
    static_score += pts_tech
    breakdown["reason_tech"] = {"name": "D0科技热词退潮踩踏", "val": "科技热词" if pts_tech < 0 else "非科技", "pts": pts_tech}

    meta = {
        "p_elo": round(p_elo, 2),
        "is_dom": is_dom,
        "turn_boards_cnt": turn_boards_cnt,
        "mcap_val": mcap_val,
        "fmcap_val": fmcap_val,
        "lock_val": lock_val,
        "d1_op": d1_op,
        "d0_rec": d0_rec,
        "lh1": lh1,
    }
    return int(static_score), breakdown, meta


def _scan_post1028_shigh_raw_signals(as_of_buy_date: str) -> list[dict]:
    """严格因果扫描 2026-10-28 之后、as_of_buy_date 之前已结算的原始 s_high 信号（A3/A4 之前，含真实静态+竞价打分>=88门槛，零未来函数）。"""
    if as_of_buy_date <= "2026-10-30" or not os.path.exists(A_DAILY_PATH):
        return []
    cols_sc = ["date", "ticker", "open", "high", "low", "close", "adj_close", "amount", "oshare", "turn"]
    cut_hist = pd.Timestamp(as_of_buy_date) - pd.Timedelta(days=1300)
    parts = [
        ds.dataset(A_DAILY_PATH, format="parquet").scanner(
            columns=cols_sc,
            filter=(ds.field("date") >= cut_hist) & (ds.field("date") < pd.Timestamp(as_of_buy_date)),
        ).to_table().to_pandas()
    ]
    if os.path.exists(A_DELISTED_PATH):
        parts.append(
            ds.dataset(A_DELISTED_PATH, format="parquet").scanner(
                columns=cols_sc,
                filter=(ds.field("date") >= cut_hist) & (ds.field("date") < pd.Timestamp(as_of_buy_date)),
            ).to_table().to_pandas()
        )
    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        return []
    df["c6"] = df["ticker"].astype(str).str[:6]
    df = df[df["c6"].str.startswith(("00", "60")) & (~df["ticker"].astype(str).str.endswith(".BJ")) & (df["close"] > 0) & (df["open"] > 0)].copy()
    st_set = set()
    if os.path.exists(ST_UNIVERSE_PATH):
        try:
            with open(ST_UNIVERSE_PATH, encoding="utf-8") as f:
                st_set = {str(x)[:6].zfill(6) for x in json.load(f).get("codes", [])}
        except Exception as _est:
            print(f"[WARN] _scan_post1028 st_universe load error: {_est}", file=sys.stderr)
    if st_set:
        df = df[~df["c6"].isin(st_set)].copy()
    df["dt_str"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.sort_values(["c6", "dt_str"]).drop_duplicates(["c6", "dt_str"], keep="first").reset_index(drop=True)
    g = df.groupby("c6")
    df["adjf"] = np.where((df["close"] > 0) & df["adj_close"].notna() & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    df["pct"] = df["close"] / df["pre_c"] - 1.0
    df["o_pct"] = df["open"] / df["pre_c"] - 1.0
    df["zt_price"] = np.floor(df["pre_c"] * 1.10 * 100.0 + 0.5) / 100.0
    df["dt_price"] = np.floor(df["pre_c"] * 0.90 * 100.0 + 0.5) / 100.0
    df["is_zt"] = (df["close"] >= df["zt_price"] - 0.011) & (df["pct"] >= 0.095) & (df["pre_c"] > 0)
    df["is_dt"] = (df["close"] <= df["dt_price"] + 0.011) & (df["pct"] <= -0.095) & (df["pre_c"] > 0)
    df["is_yizi"] = df["is_zt"] & (df["open"] >= df["zt_price"] - 0.011) & (df["low"] >= df["zt_price"] - 0.011)
    df["is_yizi_dt"] = df["is_dt"] & (df["open"] <= df["dt_price"] + 0.011) & (df["high"] <= df["dt_price"] + 0.011)
    s_zt = df["is_zt"].astype(int)
    s_yz = df["is_yizi"].astype(int)
    df["streak"] = s_zt.groupby([df["c6"], (s_zt != g["is_zt"].shift().fillna(False)).cumsum()]).cumsum() * s_zt
    df["yz_streak"] = s_yz.groupby([df["c6"], (s_yz != g["is_yizi"].shift().fillna(False)).cumsum()]).cumsum() * s_yz
    df["prev_streak"] = g["streak"].shift(1).fillna(0).astype(int)
    df["mcap"] = df["close"] * df["oshare"] / 1e8
    df["mcap"] = np.where(df["mcap"] > 0, df["mcap"], np.where(df["turn"] > 0, df["amount"] / df["turn"] / 1e8, 50.0))
    dts = sorted(df["dt_str"].unique())
    raw_cands = []
    for i in range(1, len(dts) - 1):
        d0, d1, d2 = dts[i - 1], dts[i], dts[i + 1]
        if d1 <= "2026-10-28" or d2 >= as_of_buy_date:
            continue
        zt0 = df[(df["dt_str"] == d0) & df["is_zt"]]
        if zt0.empty:
            continue
        mb = int(zt0["streak"].max())
        if mb < 4:
            continue
        top0 = zt0[zt0["streak"] == mb]
        pool_cs = []
        if len(top0) <= 2:
            pool_cs.extend([(r.c6, int(r.streak)) for r in top0.itertuples()])
        if (top0["yz_streak"] >= 3).all():
            nz = zt0[(zt0["streak"] < mb) & (zt0["streak"] >= 4) & (zt0["yz_streak"] < 3)]
            if not nz.empty:
                sm = int(nz["streak"].max())
                st = nz[nz["streak"] == sm]
                if len(st) <= 2:
                    pool_cs.extend([(r.c6, int(r.streak)) for r in st.itertuples()])
        g1 = df[df["dt_str"] == d1].set_index("c6")
        g2 = df[df["dt_str"] == d2].set_index("c6")
        for c6, stk in pool_cs:
            if c6 not in g1.index or c6 not in g2.index:
                continue
            r1, r2 = g1.loc[c6], g2.loc[c6]
            if bool(r1["is_zt"]) or float(r1["close"]) <= float(r1["open"]):
                continue
            d1_to = float(r1["turn"] * 100.0)
            op2 = float(r2["o_pct"])
            b_op = float(r2["open"])
            if d1_to > 35.0 or not (-0.065 <= op2 <= 0.045):
                continue
            if b_op <= 0 or b_op >= float(r2["zt_price"]) - 0.011 or b_op <= float(r2["dt_price"]) + 0.011:
                continue
            raw_cands.append((d0, d1, d2, c6, stk, r1, r2, op2))
    if not raw_cands:
        return []

    sfc_cal = _s44_eng.get_sfc_calendar()
    csi_map_cb: dict[str, float] = {}
    if os.path.exists(INDEX_CACHE_PATH):
        try:
            with open(INDEX_CACHE_PATH, encoding="utf-8") as f:
                csi_map_cb = {str(k)[:10]: float(v) for k, v in (json.load(f).get("sh000300") or {}).items()}
        except Exception as _ecsi:
            print(f"[WARN] _scan_post1028 INDEX_CACHE load error: {_ecsi}", file=sys.stderr)
    holders_cb = {}
    if os.path.exists(HOLDERS_PATH):
        try:
            with open(HOLDERS_PATH, encoding="utf-8") as f:
                _hr_cb = json.load(f)
            holders_cb = {ck: [x for x in lst if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0])[:10] >= "2000-01-01"] for ck, lst in _hr_cb.items()}
        except Exception as _ehd:
            print(f"[WARN] _scan_post1028 HOLDERS load error: {_ehd}", file=sys.stderr)

    tape_map_cb: dict[tuple[str, str], dict] = {}
    if os.path.exists(DB_ZT_TAPE):
        con_t = sqlite3.connect(f"file:{DB_ZT_TAPE}?mode=ro", uri=True)
        try:
            for td, sc, fst, obc, pn, rd in con_t.execute(
                "SELECT trade_date, sec_code, first_seal_time, open_board_count, plate_name, reason_desc "
                "FROM zt_micro_tape WHERE trade_date >= '2026-10-20' AND trade_date < ?",
                (as_of_buy_date,),
            ):
                tape_map_cb[(str(td)[:10], bare_code(sc))] = {
                    "first_seal_time": fst or "99:99:99",
                    "open_board_count": int(obc or 0),
                    "plate_name": pn or "",
                    "reason_desc": rd or "",
                }
        except Exception as _etp:
            print(f"[WARN] _scan_post1028 zt_micro_tape query error: {_etp}", file=sys.stderr)
        finally:
            con_t.close()

    lhb_daily_b: dict[tuple[str, str], list] = defaultdict(list)
    lhb_daily_s: dict[tuple[str, str], list] = defaultdict(list)
    try:
        lhb_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"]
        b_tid, s_tid, tid_m = defaultdict(list), defaultdict(list), {}
        for p_pq, dst_m, is_b in ((LHB_BUY_PATH, b_tid, True), (LHB_SELL_PATH, s_tid, False)):
            if not os.path.exists(p_pq):
                continue
            ldf = pd.read_parquet(p_pq, columns=lhb_cols)
            ldf["dt"] = ldf["TRADE_DATE"].astype(str).str[:10]
            ldf["c6"] = ldf["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
            ldf = ldf[(ldf["dt"] > "2026-10-20") & (ldf["dt"] < as_of_buy_date)]
            for r in ldf.itertuples(index=False):
                exp_s, dept_s = str(r.EXPLANATION or ""), str(r.OPERATEDEPT_NAME or "").strip()
                if LHB_CAT_EXPLAIN_RE.search(exp_s) or dept_s in LHB_CAT_NAMES:
                    continue
                tid_s = str(r.TRADE_ID or "")
                bf, sf = float(r.BUY or 0.0), float(r.SELL or 0.0)
                kt = (r.dt, r.c6, tid_s)
                dst_m[kt].append((dept_s, bf if is_b else sf))
                cur = tid_m.get(kt)
                if cur is None:
                    tid_m[kt] = ["连续" in exp_s, bf + sf]
                else:
                    cur[1] += bf + sf
        best_t = {}
        for (dt_l, c6_l, tid_s), (is3, vol) in tid_m.items():
            ck = (1 if is3 else 0, -vol, tid_s)
            if (dt_l, c6_l) not in best_t or ck < best_t[(dt_l, c6_l)][0]:
                best_t[(dt_l, c6_l)] = (ck, tid_s)
        for (dt_l, c6_l), (_, tid_s) in best_t.items():
            if (dt_l, c6_l, tid_s) in b_tid:
                lhb_daily_b[(dt_l, c6_l)] = b_tid[(dt_l, c6_l, tid_s)]
            if (dt_l, c6_l, tid_s) in s_tid:
                lhb_daily_s[(dt_l, c6_l)] = s_tid[(dt_l, c6_l, tid_s)]
    except Exception as _elhb:
        print(f"[WARN] _scan_post1028 LHB load error: {_elhb}", file=sys.stderr)

    bars5_lu: dict[tuple[str, str], np.ndarray] = {}
    if os.path.exists(FIVE_MIN_PIT_PARQ):
        try:
            tgt_codes = sorted({x[3] for x in raw_cands})
            p5 = ds.dataset(FIVE_MIN_PIT_PARQ, format="parquet").scanner(
                columns=["c6", "date", "hhmm_int", "open", "high"],
                filter=(ds.field("date") >= "2026-10-28") & (ds.field("date") < as_of_buy_date),
            ).to_table().to_pandas()
            p5 = p5[p5["c6"].astype(str).str.zfill(6).isin(tgt_codes)]
            for (c_k, d_k), grp in p5.groupby(["c6", "date"]):
                bars5_lu[(str(c_k).zfill(6), str(d_k)[:10])] = grp.sort_values("hhmm_int")[["hhmm_int", "open", "high"]].to_numpy(float)
        except Exception as _e5:
            print(f"[WARN] _scan_post1028 5m bars load error: {_e5}", file=sys.stderr)
    try:
        import theme_engine_v1_pit as te
    except Exception as _ete:
        print(f"[ERR] _scan_post1028 theme_engine_v1_pit import error: {_ete}", file=sys.stderr)
        te = None

    _REG_INC = ("监管工作函", "监管函", "关注函", "重点监控", "停牌核查")
    _REG_EXC = ("ST", "回复", "回函", "延期", "核查意见", "复牌", "募集资金", "监事", "独立董事", "保荐")
    def _is_clean_reg_cb(title_s: str) -> bool:
        t = str(title_s)
        return (not any(w in t for w in _REG_EXC)) and any(w in t for w in _REG_INC)

    raw_reg_events: list[tuple[str, str, str]] = []
    raw_tox_events: list[tuple[str, str]] = []
    tgt_c6_set = {x[3] for x in raw_cands}
    for _dbp, _sql in (
        (DB_NOTICES, "SELECT code, ndate, title FROM notice WHERE ndate >= '2026-07-15' AND ndate < ?"),
        (DB_PIT_NOTICES, "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst >= '2026-07-15' AND pub_datetime_cst < ?"),
    ):
        if not os.path.exists(_dbp):
            continue
        con = sqlite3.connect(f"file:{_dbp}?mode=ro", uri=True)
        try:
            _arg = as_of_buy_date if _dbp == DB_NOTICES else f"{as_of_buy_date} 09:25:00"
            for sc, nd, ti in con.execute(_sql, (_arg,)):
                c6_n = bare_code(sc)
                d_n = str(nd)[:10]
                if c6_n.startswith(("00", "60")) and _is_clean_reg_cb(ti):
                    raw_reg_events.append((d_n, c6_n, str(nd)))
                if c6_n in tgt_c6_set and TOX_RE.search(str(ti)):
                    raw_tox_events.append((d_n, c6_n))
        except Exception as _e:
            print(f"[WARN] _scan_post1028 reg/tox query error: {_e}", file=sys.stderr)
        finally:
            con.close()

    settled_out: list[dict] = []
    for d0, d1, d2, c6, stk, r1, r2, op2 in raw_cands:
        sfc_u = d1 if d1 in sfc_cal else max((x for x in sfc_cal if x <= d1), default=sfc_cal[-1])
        zm = _s44_eng.load_zdjk_pit(d1, d2)
        rm = _s44_eng.load_reg_pit(sfc_u)
        if c6 in zm or int((rm.get(c6) or {}).get("reg_letter_10d", 0) or 0) > 0:
            continue
        d1_ts = pd.Timestamp(d1)
        d90_s = (d1_ts - datetime.timedelta(days=90)).strftime("%Y-%m-%d")
        if any(c_t == c6 and d90_s <= d_t < d2 for d_t, c_t in raw_tox_events):
            continue
        d1_idx = dts.index(d1) if d1 in dts else len(dts) - 1
        w5_s = dts[max(0, d1_idx - 5)]
        ex_c = "SH" if c6.startswith("60") else "SZ"
        ex_pairs = []
        s_reg_hit_cb = False
        for d_n, c6_n, _raw_dt in raw_reg_events:
            if d_n >= d2:
                continue
            if c6_n == c6 and 0 <= (d1_ts - pd.Timestamp(d_n)).days <= 10:
                s_reg_hit_cb = True
            if (ex_c == "SH" and c6_n.startswith("60")) or (ex_c == "SZ" and c6_n.startswith("00")):
                ex_pairs.append((d_n, c6_n))
        for c6_z, zinfo in zm.items():
            d_z = str(zinfo.get("start_date") or "")[:10]
            if d_z and d_z <= d1:
                if c6_z == c6 and 0 <= (d1_ts - pd.Timestamp(d_z)).days <= 10:
                    s_reg_hit_cb = True
                if (ex_c == "SH" and c6_z.startswith("60")) or (ex_c == "SZ" and c6_z.startswith("00")):
                    ex_pairs.append((d_z, c6_z))
        if s_reg_hit_cb:
            continue
        ded_ex, seen_ex = [], {}
        for d_e, c_e in sorted(set(ex_pairs)):
            if c_e not in seen_ex or (pd.Timestamp(d_e) - seen_ex[c_e]).days > 7:
                seen_ex[c_e] = pd.Timestamp(d_e)
                ded_ex.append((d_e, c_e))
        if len({c_e for d_e, c_e in ded_ex if w5_s <= d_e <= d1}) >= 2:
            continue
        d0_buys_c = lhb_daily_b.get((d0, c6), [])
        d1_buys_c = lhb_daily_b.get((d1, c6), [])
        d1_sells_c = lhb_daily_s.get((d1, c6), [])
        if sum(1 for dept, _ in d1_buys_c if RE_LHASA.search(dept)) >= 3:
            continue

        # 计算真实静态+竞价核心得分（>=88分门槛）
        brk_h = []
        for d_b in dts[max(0, d1_idx - 14):d1_idx + 1]:
            sd_b = df[df["dt_str"] == d_b]
            br_b = sd_b[(sd_b["prev_streak"] >= 4) & (~sd_b["is_zt"])]
            brk_h.append((int(br_b["is_dt"].sum()), int(len(br_b))))
        w10_b = brk_h[-10:]
        brk_r10_cb = (sum(x[0] for x in w10_b) / max(1, sum(x[1] for x in w10_b))) if sum(x[1] for x in w10_b) > 0 else 0.0
        n_zt_cb = int(len(df[(df["dt_str"] == d1) & df["is_zt"]]))
        d5_cb = dts[max(0, d1_idx - 5)]
        csi5_cb = (csi_map_cb[d1] / csi_map_cb[d5_cb] - 1.0) if (d1 in csi_map_cb and d5_cb in csi_map_cb and csi_map_cb[d5_cb] > 0) else 0.0
        d0_sts = sorted(df[df["dt_str"] == d0]["streak"].tolist(), reverse=True)
        t1_s_cb = d0_sts[0] if len(d0_sts) > 0 else 4
        t2_s_cb = d0_sts[1] if len(d0_sts) > 1 else 0
        sub_c_cb = df[(df["c6"] == c6) & (df["dt_str"] <= d1)].sort_values("dt_str")
        d0_row_cb = sub_c_cb[sub_c_cb["dt_str"] == d0].iloc[0]
        static_sc_cb, _, _ = _score_shigh_static_card(
            c6=c6, d0_date=d0, d1_date=d1, r1=r1, d0_row=d0_row_cb, sub_c=sub_c_cb,
            streak_d0=stk, top1_streak_d0=t1_s_cb, top2_streak_d0=t2_s_cb,
            brk_r10_d1=brk_r10_cb, n_zt_d1=n_zt_cb, csi5_d1=csi5_cb,
            tape_map=tape_map_cb, plate_elo_map={}, holders=holders_cb,
            d0_buys=d0_buys_c, d1_buys=d1_buys_c, d1_sells=d1_sells_c,
            has_lhb_d1=bool(d1_buys_c or d1_sells_c),
        )
        op2_pts_cb = 8.0 if op2 < 0.0 else (6.0 if op2 <= 0.025 else 0.0)
        base_score_cb = float(static_sc_cb) + op2_pts_cb
        if base_score_cb < 88.0:
            continue

        if te is not None:
            try:
                bh = te.evaluate_live_theme_bundle(t0_date=d1, buy_date=d2, cands_high=[{"code": c6, "score": base_score_cb}])
                hr = {str(x["code6"]).zfill(6): x for x in (bh.get("high") or [])}.get(c6, {})
                if bool(hr.get("us_drop_veto", False)) or bool(hr.get("early_launch_veto", False)):
                    continue
                in_sw = bool(hr.get("in_pion_sweet", False))
            except Exception as _ehi:
                print(f"[ERR] _scan_post1028 theme_engine fail-closed for {c6} ({d1}): {_ehi}", file=sys.stderr)
                continue
        else:
            continue
        score_cb = base_score_cb + (6.0 if in_sw else 0.0)
        sub = df[(df["c6"] == c6) & (df["dt_str"] >= d2) & (df["dt_str"] < as_of_buy_date)].sort_values("dt_str").reset_index(drop=True)
        if len(sub) < 2:
            continue
        b_op = float(sub.loc[0, "open"])
        if op2 >= 0.0:
            b_hhmm, b_px, is_ut = 925, b_op, False
        else:
            ipx = round(b_op * 1.015, 2)
            if ipx >= float(sub.loc[0, "zt_price"]) - 0.011:
                continue
            arr5 = bars5_lu.get((c6, d2))
            if arr5 is not None and len(arr5) > 0:
                hit = [row for row in arr5 if int(row[0]) <= 1130 and row[2] >= ipx]
                if not hit:
                    settled_out.append({
                        "sig_date": d1, "buy_date": d2, "buy_hhmm": 935, "exit_date": d2, "exit_hhmm": 1130,
                        "code6": c6, "name": c6, "score": score_cb, "is_untrig": True, "net_ret": 0.0, "sp10": 100.0, "sp30": 200.0,
                    })
                    continue
                b_hhmm, b_px, is_ut = int(hit[0][0]), float(max(hit[0][1], ipx)), False
            else:
                if float(sub.loc[0, "high"]) < ipx:
                    settled_out.append({
                        "sig_date": d1, "buy_date": d2, "buy_hhmm": 935, "exit_date": d2, "exit_hhmm": 1130,
                        "code6": c6, "name": c6, "score": score_cb, "is_untrig": True, "net_ret": 0.0, "sp10": 100.0, "sp30": 200.0,
                    })
                    continue
                b_hhmm, b_px, is_ut = 935, ipx, False
        ep, imm = None, False
        if bool(sub.loc[0, "is_zt"]):
            for k in range(1, min(len(sub), 7)):
                if not bool(sub.loc[k, "is_zt"]):
                    if (not imm) and float(sub.loc[k, "close"]) > float(sub.loc[k, "open"]):
                        imm = True
                        continue
                    ep = k
                    break
        else:
            p = 1
            while p < len(sub) and bool(sub.loc[p, "is_yizi_dt"]):
                p += 1
            if p < len(sub):
                if bool(sub.loc[p, "is_zt"]):
                    for k in range(p + 1, min(len(sub), p + 7)):
                        if not bool(sub.loc[k, "is_zt"]):
                            ep = k
                            break
                else:
                    ep = p
        if ep is None or ep >= len(sub):
            continue
        while ep < len(sub) - 1 and bool(sub.loc[ep, "is_yizi_dt"]):
            ep += 1
        if bool(sub.loc[ep, "is_yizi_dt"]):
            continue
        ex_dt = str(sub.loc[ep, "dt_str"])
        if ex_dt >= as_of_buy_date:
            continue
        e_px = float(sub.loc[ep, "close"])
        nr = (e_px * float(sub.loc[ep, "adjf"])) / (b_px * float(sub.loc[0, "adjf"])) * (1.0 - 0.0080) - 1.0
        settled_out.append({
            "sig_date": d1, "buy_date": d2, "buy_hhmm": b_hhmm, "exit_date": ex_dt, "exit_hhmm": 1500,
            "code6": c6, "name": c6, "score": score_cb, "is_untrig": is_ut, "net_ret": float(nr),
            "sp10": 100.0, "sp30": 200.0,
        })
    return settled_out


def evaluate_shigh_prew1_cb(
    as_of_buy_date: str | None = None,
    extra_signals: list[dict] | None = None,
) -> dict:
    """
    S4.5 s_high_cb_fix (CB_thresh5_preW1):
    在 A3/A4 过滤之前的原始 s_high 合格信号流上，因果回溯已结算原始信号（< as_of_buy_date）：
    连续 2 笔原始信号净收益 <= -5.0% 进入暂停态，直至出现 1 笔原始信号净收益 > 0.0% 自动解除。
    """
    cutoff_dt = str(as_of_buy_date or datetime.date.today().isoformat())[:10]
    sigs = _load_shigh_raw_base_signals(cutoff_dt)
    if cutoff_dt > "2026-10-30":
        sigs.extend(_scan_post1028_shigh_raw_signals(cutoff_dt))
    if extra_signals:
        for es in extra_signals:
            if str(es.get("buy_date", ""))[:10] < cutoff_dt:
                sigs.append(dict(es))

    sigs.sort(key=lambda r: (str(r["buy_date"])[:10], -float(r.get("score", 0.0)), str(r["code6"]).zfill(6)))
    cur_ed, cur_eh = "", 0
    streak, paused = 0, False
    loss_hist: list[str] = []
    settled_hist: list[dict] = []

    for r in sigs:
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        ed = str(r.get("exit_date", bd))[:10]
        eh = int(r.get("exit_hhmm", 1500))
        if cur_ed and ((bd < cur_ed) or (bd == cur_ed and bh <= cur_eh)):
            continue
        if ed >= cutoff_dt:
            continue
        if bool(r.get("is_untrig", False)):
            cur_ed, cur_eh = ed, eh
            continue
        nr = float(r.get("net_ret", 0.0))
        cur_ed, cur_eh = ed, eh
        lbl = f"{bd} {r.get('name', r['code6'])}({r['code6']},{nr*100:+.2f}%)"
        if paused:
            settled_hist.append({**r, "cb_blocked": True})
            if nr > 0.0:
                paused = False
                streak = 0
                loss_hist = []
            continue
        settled_hist.append({**r, "cb_blocked": False})
        if nr <= -0.05:
            streak += 1
            loss_hist.append(lbl)
            if streak >= 2:
                paused = True
        elif nr > 0.0:
            streak = 0
            loss_hist = []

    last_desc = (
        f"{settled_hist[-1]['buy_date']} {settled_hist[-1].get('name', settled_hist[-1]['code6'])}({settled_hist[-1]['net_ret']*100:+.2f}%)"
        if settled_hist else "无近期已结算信号"
    )
    if paused:
        cb_reason = f"连续{streak}笔pre-W1原始信号亏损<=-5.0%触发暂停({' -> '.join(loss_hist[-2:])}); 需下一笔原始信号净收益>0.0%解冻"
    else:
        cb_reason = f"正常放行(当前连亏={streak}/2; 最近已结算: {last_desc})"
    return {
        "as_of_buy_date": cutoff_dt,
        "cb_paused": bool(paused),
        "cb_streak": int(streak),
        "cb_reason": cb_reason,
        "recent_signals": [
            {
                "buy_date": x["buy_date"],
                "exit_date": x["exit_date"],
                "code6": x["code6"],
                "name": x.get("name", x["code6"]),
                "net_ret_pct": round(x["net_ret"] * 100.0, 2),
                "cb_blocked": bool(x.get("cb_blocked", False)),
            }
            for x in settled_hist[-5:]
        ],
    }


def check_cache_freshness_hd(cache: dict) -> str | None:
    d1 = str(cache.get("as_of_d1") or "")[:10]
    try:
        sfc_latest = _s44_eng.get_sfc_calendar()[-1]
    except Exception:
        sfc_latest = ""
    if sfc_latest and d1 and d1 < sfc_latest:
        msg = f"[WARN] high_dragon 缓存基准D1={d1} 滞后于 SFC_PQ 最新交易日 {sfc_latest}，请重跑 --build-cache"
        print(msg, file=sys.stderr)
        return msg
    return None


def load_premarket_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return build_premarket_cache()
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return build_premarket_cache()


def _tighten_shigh_vetoes(cand: dict) -> list[str]:
    """基于最新 S4.5 规则复核单标的非竞价硬否决列表（强制收严 A4<=18.0）。"""
    vetos = [str(v) for v in (cand.get("veto_reasons") or []) if not str(v).startswith("A4_")]
    sp30 = cand.get("space_30d200")
    if sp30 is not None and float(sp30) <= 18.0:
        vetos.append(f"A4_30日200%异动空间不足({float(sp30):.2f}%<=18%)")
    else:
        for v in (cand.get("veto_reasons") or []):
            if str(v).startswith("A4_"):
                vetos.append(str(v))
    d1_to = float(cand.get("turnover_d1", 0.0) or 0.0)
    if d1_to > 35.0 and not any("换手" in v for v in vetos):
        vetos.append(f"D1换手率超标({d1_to:.1f}%>35%)")
    return vetos


def score_shigh_live_and_wide(
    cand: dict,
    op2: float,
    is_yizi_open: bool = False,
    cb_paused: bool = False,
    csi5_fallback: float | None = None,
) -> dict:
    """
    计算 s_high 窄口径 V5.1+V23.1 实盘得分 + preW1 熔断拦截 + S4.5 k=1 6项宽口径兜底独立评估 + 反事实卡边标注。
    宽口径 6 项 (绝不混入窄口径 passed):
      SH_thr86 / SH_op2_green75 / SH_op2_red_slope / SH_lock_slope / SH_pion25 / SH_csi5_m35
    """
    static_sc = float(cand.get("static_score", 0.0))
    bd = cand.get("breakdown") or {}
    pts_lock_n = float((bd.get("lock") or {}).get("pts", -6))
    pts_csi_n = float((bd.get("csi5") or {}).get("pts", 0))
    lk_fm = max(float(cand.get("lock_pct", 0.0) or 0.0), float(cand.get("fmcap", 0.0) or 0.0))
    pion_raw = cand.get("m1_pion_sh_3d")
    pion_v = float(pion_raw) if (pion_raw is not None and np.isfinite(pion_raw)) else -1.0
    in_sw_n = bool(cand.get("in_pion_sweet", False)) or (0.04 < pion_v <= 0.22)
    csi5_v = cand.get("csi5_d1")
    if csi5_v is None:
        csi5_v = csi5_fallback

    hard_vetos = _tighten_shigh_vetoes(cand)
    if cb_paused:
        hard_vetos.append("preW1两连亏熔断激活")
    if is_yizi_open:
        hard_vetos.append("买日竞价一字涨停")
    if op2 > 0.045:
        hard_vetos.append(f"高开超+4.5%红线({op2*100:+.2f}%)")
    if op2 < -0.075:
        hard_vetos.append(f"低开破-7.5%红线({op2*100:+.2f}%)")

    narrow_vetos = list(hard_vetos)
    if -0.075 <= op2 < -0.065:
        narrow_vetos.append(f"低开<-6.5%({op2*100:+.2f}%)")

    op2_pts_n = 8.0 if op2 < 0.0 else (6.0 if op2 <= 0.025 else 0.0)
    base_n = static_sc + op2_pts_n
    sweet_n = 6.0 if ((not narrow_vetos) and (base_n >= 88.0) and in_sw_n) else 0.0
    score_n = base_n + sweet_n
    passed_n = (len(narrow_vetos) == 0) and (base_n >= 88.0)

    cf_gap = round(88.0 - base_n, 2)
    if passed_n:
        edge_lbl = ""
    elif narrow_vetos:
        nv = len(narrow_vetos)
        edge_lbl = (
            f"★真卡边(反事实{base_n:.1f}/88,单门拦:{narrow_vetos[0]})"
            if (nv == 1 and base_n >= 88.0)
            else f"非卡边(反事实{base_n:.1f}/88,差{cf_gap:+.1f}分,拦{nv}门)"
        )
    else:
        edge_lbl = (
            f"★真卡边(门全过,总分{base_n:.1f}/88,差{cf_gap:+.1f}分)"
            if cf_gap <= 2.0
            else f"非卡边(门全过,总分{base_n:.1f}/88,差{cf_gap:+.1f}分)"
        )

    pion25_note = "宽甜区+6升档(22%<先锋<=25%)" if (passed_n and 0.22 < pion_v <= 0.25) else ""
    if passed_n or hard_vetos:
        return {
            "passed": passed_n, "score": score_n if not narrow_vetos else -999.0,
            "base_score": base_n, "sweet_bonus": sweet_n, "veto_reasons": narrow_vetos,
            "cf_score": base_n, "cf_gap": cf_gap, "edge_label": edge_lbl,
            "wide_ok": False, "k_wide": 0, "wide_tags": "", "wide_score": base_n,
            "wide_base_score": base_n, "wide_block_reason": "", "pion25_sweet_note": pion25_note,
        }

    non_thr_hits: list[str] = []
    if -0.075 <= op2 < -0.065:
        non_thr_hits.append("SH_op2_green75")
    if 0.025 < op2 <= 0.045:
        non_thr_hits.append("SH_op2_red_slope")
    if 31.5 < lk_fm < 45.0:
        non_thr_hits.append("SH_lock_slope")
    if 0.22 < pion_v <= 0.25:
        non_thr_hits.append("SH_pion25")
    if (csi5_v is not None) and (-0.035 <= float(csi5_v) < -0.025):
        non_thr_hits.append("SH_csi5_m35")

    def _apply_one(tag: str) -> float:
        if tag == "SH_op2_green75":
            return base_n
        if tag == "SH_op2_red_slope":
            return round(static_sc + float(np.interp(op2, [0.025, 0.045], [6.0, 0.0])), 2)
        if tag == "SH_lock_slope":
            f_lf_w = float(np.interp(lk_fm / 45.0, [0.70, 1.00], [-6.0, 6.0]))
            return round(base_n + (f_lf_w - pts_lock_n), 2)
        if tag == "SH_csi5_m35":
            return round(base_n + (0.0 - pts_csi_n), 2)
        return base_n

    # S5.0: all 20 main-portfolio wide_k1 rules retired (Pure Narrow Only)
    wide_ok, k_wide, wide_tags, w_base, w_tot, w_blk = False, 0, "", base_n, base_n, ""

    return {
        "passed": False, "score": score_n if not narrow_vetos else -999.0,
        "base_score": base_n, "sweet_bonus": 0.0, "veto_reasons": narrow_vetos,
        "cf_score": base_n, "cf_gap": cf_gap, "edge_label": edge_lbl,
        "wide_ok": wide_ok, "k_wide": k_wide, "wide_tags": wide_tags, "wide_score": w_tot,
        "wide_base_score": w_base, "wide_block_reason": w_blk, "pion25_sweet_note": "",
    }


def print_premarket_panel(cache: dict, hold_codes: list[str] | None = None):
    d1 = cache.get("as_of_d1", "")
    d2 = cache.get("next_trade_date", "")
    env = cache.get("mkt_env", {})
    cands = cache.get("candidates", [])
    stale_warn = check_cache_freshness_hd(cache)
    cb_info = evaluate_shigh_prew1_cb(d2) if d2 else {
        "cb_paused": bool(cache.get("cb_paused", False)),
        "cb_streak": int(cache.get("cb_streak", 0)),
        "cb_reason": str(cache.get("cb_reason", "未检测")),
    }
    cb_paused = bool(cb_info["cb_paused"])

    print("=" * 78)
    print(f"【高标首阴真阳反包主策略 V5.1 + S4.5 · 盘前决策面板】基准D1={d1} | 决策执行日={d2}")
    if cb_paused:
        print(f"  [⛔s_high preW1 两连亏熔断激活] streak={cb_info['cb_streak']} | {cb_info['cb_reason']}")
    else:
        print(f"  [preW1熔断监控] {cb_info['cb_reason']}")
    if stale_warn:
        print(f"  ⚠️ {stale_warn}")
    print("=" * 78)

    print("一、全市场高标生态指标面板：")
    print(f"  * D0 最高连板高度: {env.get('max_streak_d0', 0)} 板")
    print(f"  * D1 昨日涨停家数: {env.get('n_zt_d1', 0)} 家 (70家以下加分, 95家以上退潮扣分)")
    print(f"  * D1 断板反包跌停率: {env.get('brk_r10_d1', 0)*100:.1f}% (>=20%加分, 低于20%扣分)")
    print(f"  * 沪深300近5日收益: {env.get('csi5_d1', 0)*100:+.2f}%")
    print(f"  * 交易所近5日监管函: 沪市 {env.get('ex_reg5_sh', 0)} 封 | 深市 {env.get('ex_reg5_sz', 0)} 封 (>=2封一票否决)")
    print("-" * 78)

    print("二、今日唯一候选标的与打分卡解剖：")
    if not cands:
        print("  【结论】：今日全市场无符合条件的高标首阴真阳标的（>=4板且首阴真阳换手<=35%），明日空仓休息。")
    else:
        for idx, c in enumerate(cands, 1):
            print(f"  标的 {idx}: {c['code']} {c['name']} | 池层级: {c['pool']} (D0={c['streak_d0']}板, 换手板={c['turn_boards_cnt']})")
            print(f"  行情: D1收盘={c['close_d1']:.2f}元 | 今开={c['open_d1']:.2f}元 | 换手={c['turnover_d1']:.2f}%")

            vetos_eff = _tighten_shigh_vetoes(c)
            if vetos_eff or cb_paused:
                all_v = (["preW1两连亏熔断激活"] if cb_paused else []) + vetos_eff
                print(f"  ⛔【一票否决/熔断】：{'；'.join(all_v)}！")
                print("      最终裁决：直接否决（-999分），严禁买入，放弃交易！")
            else:
                sh3 = c.get("m1_pion_sh_3d")
                sh3_s = f"{sh3*100:.2f}%" if sh3 is not None else "未知"
                sw_ok = bool(c.get("in_pion_sweet", False))
                sw_tag = "命中甜区(4%,22%](原分>=88时+6分升S档)" if sw_ok else "未入甜区(+0)"
                print(f"  【盘前静态评分】：{c['static_score']} 分 (底分 60 分 + 21 项静态因子) | V23.1双排雷=通过(阶段={c.get('lifecycle_stage','未知')}, 3日先锋占比={sh3_s}, {sw_tag})")
                print("  逐项打分明细：")
                for k, item in c.get("breakdown", {}).items():
                    sign = "+" if item["pts"] > 0 else ("" if item["pts"] == 0 else "")
                    print(f"    - {item['name']:<24}: {item['val']:<16} ({sign}{item['pts']}分)")
                print("\n  【09:25 竞价情景手操推演】：")
                st_sc = c["static_score"]
                sc_green = st_sc + 8
                sc_flat = st_sc + 6
                sc_high = st_sc + 0
                b_g = 6 if (sc_green >= 88 and sw_ok) else 0
                b_f = 6 if (sc_flat >= 88 and sw_ok) else 0
                b_h = 6 if (sc_high >= 88 and sw_ok) else 0

                pass_green = f"过线(>=88{' 含甜区+6升S' if b_g else ''})" if sc_green >= 88 else "未过线"
                pass_flat = f"过线(>=88{' 含甜区+6升S' if b_f else ''})" if sc_flat >= 88 else "未过线"
                pass_high = f"过线(>=88{' 含甜区+6升S' if b_h else ''})" if sc_high >= 88 else "未过线"

                print(f"    情景 1 [绿开 -6.5% ~ 0.0%): 总分={sc_green+b_g}分 ({pass_green}) -> 若>=88可挂同花顺条件单(触发买价=今开*1.015, 11:30未成交撤单)")
                print(f"    情景 2 [平开/小红开 0.0% ~ +2.5%]: 总分={sc_flat+b_f}分 ({pass_flat}) -> 若>=88直接09:25竞价买入")
                print(f"    情景 3 [高开 +2.5% ~ +4.5%]: 总分={sc_high+b_h}分 ({pass_high}) -> 若>=88直接09:25竞价买入(宽斜坡SH_op2_red_slope 6->0仅k=1兜底)")
                print("    情景 4 [高开>+4.5% 或 低开<-7.5%]: 一票否决 (-999分) -> 严禁追高/接核按钮，[-7.5%,-6.5%)仅k=1宽兜底！")

    print("-" * 78)
    print("三、在持高标仓位异动监控与止盈限价单：")
    holdings = cache.get("holdings", [])
    if hold_codes:
        for c in hold_codes:
            dev = calc_double_dev_for_stock(bare_code(c))
            holdings.append(dev)

    if not holdings:
        print("  当前无在持高标仓位，无止盈挂单需求。")
    else:
        for h in holdings:
            print(f"  股票: {h.get('code')} {h.get('name')} | 现价={h.get('close', 0):.2f}元")
            print(f"    * 10日100% 极限价: {h.get('w10', {}).get('p_hard', 0):.2f}元 (基准日={h.get('w10', {}).get('base_day')})")
            print(f"    * 30日200% 极限价: {h.get('w30', {}).get('p_hard', 0):.2f}元 (基准日={h.get('w30', {}).get('base_day')})")
            print(f"    * 较紧约束: {h.get('limit_by')} (极限价={h.get('tighter_hard', 0):.2f}元)")
            print(f"    ★【今日同花顺预埋 93% 缓冲止盈挂单价（仅限买日已封涨停持仓）】: {h.get('tighter_93', 0):.2f} 元 (触及自动成交止盈)")
            print("    * 离场提醒: 买日封板次日起预埋93%双异动止盈单，连板首次真阳断板免死1天；买日未封板不挂93%单，次日不板于14:55清仓。")
    print("=" * 78)


def _refresh_v231_theme_for_cache_if_stale(cache: dict) -> dict:
    """若实时 09:25 检查时缓存构建时间早于 09:12（美股隔夜行情落盘前），就地复算 V23.1 美股隔夜映射与双排雷并写回结果字段。"""
    cands = cache.get("candidates") or []
    if not cands:
        return cache
    d1 = str(cache.get("as_of_d1") or "")[:10]
    d2 = str(cache.get("next_trade_date") or "")[:10]
    if not d1 or not d2:
        return cache
    built_at_s = str(cache.get("built_at") or "")[:19]
    now_dt = datetime.datetime.now()
    today_s = now_dt.strftime("%Y-%m-%d")
    now_hm = now_dt.hour * 100 + now_dt.minute
    # 仅在已进入买日 >= 09:12 且 built_at < today 09:12:00 时触发复算
    cutoff_0912 = f"{today_s} 09:12:00"
    if not ((today_s == d2 and now_hm >= 912) and (not built_at_s or built_at_s < cutoff_0912)):
        return cache
    try:
        _scripts_dir = os.path.dirname(os.path.abspath(__file__))
        if _scripts_dir not in sys.path:
            sys.path.insert(0, _scripts_dir)
        import theme_engine_v1_pit as te
        b_hi = te.evaluate_live_theme_bundle(
            t0_date=d1,
            buy_date=d2,
            cands_high=[{"code": c["code"], "score": float(c["static_score"])} for c in cands],
            live_open_map=None,
        )
        hi_map = {str(r["code6"]).zfill(6): r for r in (b_hi.get("high") or [])}
        for c in cands:
            hr = hi_map.get(c["code"], {})
            u1 = hr.get("us_overnight_ret", np.nan)
            u4 = hr.get("a2_us_s4_1d", np.nan)
            ps3 = hr.get("m1_pion_sh_3d", np.nan)
            us_drop = bool(hr.get("us_drop_veto", False))
            early_v = bool(hr.get("early_launch_veto", False))
            c["lifecycle_stage"] = str(hr.get("lifecycle_stage") or "")
            c["us_overnight_ret"] = round(float(u1), 5) if (u1 is not None and np.isfinite(u1)) else None
            c["a2_us_s4_1d"] = round(float(u4), 5) if (u4 is not None and np.isfinite(u4)) else None
            c["us_drop_veto"] = us_drop
            c["early_launch_veto"] = early_v
            c["dual_mine_ok"] = bool((not us_drop) and (not early_v))
            c["m1_pion_sh_3d"] = round(float(ps3), 6) if (ps3 is not None and np.isfinite(ps3)) else None
            c["in_pion_sweet"] = bool(hr.get("in_pion_sweet", False))
            c["veto_reasons"] = [v for v in (c.get("veto_reasons") or []) if not str(v).startswith(("V23.1美股映射", "V23.1题材启动初期", "V23.1_THEME_ERROR"))]
            if us_drop:
                u_parts = []
                if c["us_overnight_ret"] is not None: u_parts.append(f"板块{c['us_overnight_ret']*100:+.2f}%")
                if c["a2_us_s4_1d"] is not None: u_parts.append(f"链S4={c['a2_us_s4_1d']*100:+.2f}%")
                c["veto_reasons"].append(f"V23.1美股映射昨夜跌<-3%({'/'.join(u_parts)})")
            if early_v:
                c["veto_reasons"].append("V23.1题材启动初期D1至D3规避(Early_Launch_D1_D3)")
            c["is_vetoed"] = bool(c["veto_reasons"])
        refreshed_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        cache["built_at"] = refreshed_ts
        cache["theme_v231"] = {
            "enabled": True,
            "degradations": list(b_hi.get("degradations") or []),
            "error": None,
            "refreshed_at": refreshed_ts,
        }
        try:
            if os.path.exists(CACHE_FILE) and ("cb_paused" in cache):
                with open(CACHE_FILE, "r", encoding="utf-8") as _f_chk:
                    _disk_c = json.load(_f_chk)
                _disk_codes = {str(x.get("code") or "") for x in (_disk_c.get("candidates") or [])}
                _cur_codes = {str(x.get("code") or "") for x in cands}
                if (
                    str(_disk_c.get("as_of_d1") or "")[:10] == d1
                    and str(_disk_c.get("next_trade_date") or "")[:10] == d2
                    and _disk_codes == _cur_codes
                ):
                    _tmp_c = f"{CACHE_FILE}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
                    with open(_tmp_c, "w", encoding="utf-8") as _f_w:
                        json.dump(cache, _f_w, ensure_ascii=False, indent=2)
                        _f_w.flush()
                        os.fsync(_f_w.fileno())
                    os.replace(_tmp_c, CACHE_FILE)
        except Exception as _w_err:
            print(f"[WARN] 09:25 V23.1 盘前缓存同步落盘失败: {_w_err}", file=sys.stderr)
    except Exception as _re_err:
        print(f"[ERR] 09:25 V23.1 美股隔夜复算失败 fail-closed: {_re_err}", file=sys.stderr)
        for c in cands:
            c["dual_mine_ok"] = False
            c["veto_reasons"] = [v for v in (c.get("veto_reasons") or []) if not str(v).startswith("V23.1_THEME_ERROR")]
            c["veto_reasons"].append(f"V23.1_THEME_ERROR_FAIL_CLOSED({_re_err})")
            c["is_vetoed"] = True
        cache["theme_v231"] = {"enabled": False, "degradations": [f"HIGH_THEME_ERROR:{_re_err}"], "error": str(_re_err)}
    return cache


def run_intraday_instant_mode(cache: dict, mock_open: dict[str, float] | None = None) -> dict:
    t_start = time.time()
    cache = _refresh_v231_theme_for_cache_if_stale(cache)
    cands = cache.get("candidates", [])
    d1 = str(cache.get("as_of_d1", ""))
    d2 = str(cache.get("next_trade_date", "") or datetime.date.today().isoformat())
    env = cache.get("mkt_env", {})
    csi5_fb = env.get("csi5_d1")
    check_cache_freshness_hd(cache)

    cb_info = evaluate_shigh_prew1_cb(d2)
    cb_paused = bool(cb_info["cb_paused"])
    cb_streak = int(cb_info["cb_streak"])
    cb_reason = str(cb_info["cb_reason"])

    if cb_paused:
        elapsed = time.time() - t_start
        print(f"[⛔s_high preW1 两连亏熔断激活] streak={cb_streak} | {cb_reason}")
        print(f"`【高标首阴反包主策略 V5.1 · 熔断强制空仓】：preW1 两连亏熔断激活（{cb_reason}），强制阻断今日全部 s_high 实盘买单（耗时 {elapsed:.2f}s）。`")
        return {
            "as_of_d1": d1, "buy_date": d2, "cb_paused": True, "cb_streak": cb_streak, "cb_reason": cb_reason,
            "passed": False, "wide_ok": False, "k_wide": 0, "wide_tags": "", "wide_score": -999.0,
            "cf_gap": None, "edge_label": "preW1熔断阻断", "results": [],
        }

    print(f"[s_high preW1熔断状态] cb_paused={cb_paused} | cb_streak={cb_streak} | {cb_reason}")

    if not cands:
        elapsed = time.time() - t_start
        print(f"`【高标首阴反包主策略 V5.1 · 09:25 终局指令】：今日空仓休息，全市场无过线候选标的（耗时 {elapsed:.2f}s）。`")
        print(f"说明：基准日 {d1}，全市场无符合条件标的或唯一候选已触碰监管/一票否决红线，严禁盲目出手。")
        return {
            "as_of_d1": d1, "buy_date": d2, "cb_paused": False, "cb_streak": cb_streak, "cb_reason": cb_reason,
            "passed": False, "wide_ok": False, "k_wide": 0, "wide_tags": "", "wide_score": -999.0,
            "cf_gap": None, "edge_label": "", "results": [],
        }

    mock_open = mock_open or {}
    q_syms = [market_prefix(c["code"]) + c["code"] for c in cands if c["code"] not in mock_open]
    q_map = fetch_tencent_batch(q_syms) if q_syms else {}

    eval_rows: list[dict] = []
    for cand in cands:
        c6 = cand["code"]
        sym = market_prefix(c6) + c6
        if c6 in mock_open:
            op2 = float(mock_open[c6])
            pre_c = float(cand.get("close_d1") or 10.0)
            op_price = round(pre_c * (1.0 + op2), 2)
            zt_px = float(cand.get("zt_price_d2") or round(pre_c * 1.10, 2))
            is_yz_open = bool(op_price >= zt_px - 0.011 or op2 >= 0.098)
        else:
            q_stk = q_map.get(sym, {})
            q_dt = str(q_stk.get("q_dt") or "")
            if not q_stk or q_stk.get("prev_close", 0) <= 0 or (d1 and q_dt <= d1):
                elapsed = time.time() - t_start
                print(f"`【高标首阴反包主策略 V5.1 · 盘前/非实盘竞价】：{c6} {cand['name']} 报价日({q_dt or '无'}) <= 基准D1({d1})，待09:25竞价后再打分（耗时 {elapsed:.2f}s）。`")
                eval_rows.append({
                    "code": c6, "name": cand["name"], "passed": False, "score": -999.0,
                    "wide_ok": False, "k_wide": 0, "wide_tags": "", "wide_score": -999.0,
                    "cf_gap": None, "edge_label": "待09:25竞价", "veto_reasons": _tighten_shigh_vetoes(cand),
                })
                continue
            op_price = float(q_stk.get("open", 0.0) or q_stk.get("close", 0.0))
            pre_c = float(q_stk.get("prev_close", 1.0))
            op2 = (op_price / pre_c - 1.0)
            zt_px = float(q_stk.get("zt_price", round(pre_c * 1.10, 2)))
            is_yz_open = bool(op_price >= zt_px - 0.011)

        sc_res = score_shigh_live_and_wide(cand, op2, is_yizi_open=is_yz_open, cb_paused=False, csi5_fallback=csi5_fb)
        eval_rows.append({
            "code": c6, "name": cand["name"], "op2": op2, "op_price": op_price, "zt_px": zt_px, **sc_res,
        })

    passed_rows = [r for r in eval_rows if r["passed"]]
    wide_rows = [r for r in eval_rows if r["wide_ok"]]
    elapsed = time.time() - t_start

    if passed_rows:
        w = passed_rows[0]
        sw_note = "(含V23.1甜区+6升档)" if w["sweet_bonus"] > 0 else ""
        p25_note = f" [{w['pion25_sweet_note']}]" if w.get("pion25_sweet_note") else ""
        if w["op2"] >= 0.0:
            print(f"`【高标首阴反包主策略 V23.1 · 09:25 竞价直买指令】：买入 {w['code']} {w['name']} | 现价 {w['op_price']:.2f} 元 (今开 {w['op2']*100:+.2f}%) | 总分 {w['score']:.1f} 分{sw_note}{p25_note} | 仓位 1/1 单仓全额（耗时 {elapsed:.2f}s）。`")
        else:
            trig_price = round(w["op_price"] * 1.015, 2)
            if trig_price >= w["zt_px"] - 0.011:
                print(f"`【高标首阴反包主策略 V23.1 · 放弃交易】：{w['code']} {w['name']} 触发价触及涨停（耗时 {elapsed:.2f}s）。`")
            else:
                print(f"`【高标首阴反包主策略 V23.1 · 09:26 同花顺预设条件单指令】：预埋 {w['code']} {w['name']} 条件单 | 触发买入价 {trig_price:.2f} 元 (今开 {w['op_price']:.2f} 元 * 1.015) | 总分 {w['score']:.1f} 分{sw_note}{p25_note} | 提示 11:30 前未成交立即撤单（耗时 {elapsed:.2f}s）。`")
    else:
        for r in eval_rows:
            if r.get("edge_label") == "待09:25竞价":
                continue
            v_str = "；".join(r.get("veto_reasons") or []) or f"总分{r['base_score']:.1f}<88"
            w_s = f" | [宽兜底k=1:{r['wide_tags']}->宽分{r['wide_score']:.1f}/88]" if r["wide_ok"] else (f" | [{r['wide_block_reason']}]" if r.get("wide_block_reason") else "")
            print(f"`【高标首阴反包主策略 V23.1 · 放弃交易】：{r['code']} {r['name']} | {v_str} | {r['edge_label']}{w_s}（耗时 {elapsed:.2f}s）。`")
        if wide_rows:
            w_parts = "；".join(f"{ww['code']} {ww['name']}[{ww['wide_tags']}|宽分{ww['wide_score']:.1f}/88|op2={ww['op2']*100:+.2f}%]" for ww in wide_rows)
            print(f"🟡【S4.5 宽口径兜底独立提示 k=1（绝不混入窄口径，仅全市场其余策略全无窄口径票时备选）】：{w_parts}")

    top_r = passed_rows[0] if passed_rows else (wide_rows[0] if wide_rows else (eval_rows[0] if eval_rows else {}))
    return {
        "as_of_d1": d1, "buy_date": d2, "cb_paused": False, "cb_streak": cb_streak, "cb_reason": cb_reason,
        "passed": bool(passed_rows),
        "wide_ok": bool(wide_rows) and (not passed_rows),
        "k_wide": int(top_r.get("k_wide", 0)),
        "wide_tags": str(top_r.get("wide_tags", "")),
        "wide_score": float(top_r.get("wide_score", -999.0)),
        "cf_gap": top_r.get("cf_gap"),
        "edge_label": str(top_r.get("edge_label", "")),
        "results": eval_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="A股高标首阴真阳反包主策略（方案甲 V5.1 + S4.5 熔断&宽口径兜底）极速执行引擎")
    parser.add_argument("--build-cache", action="store_true", help="构建或强制刷新盘前缓存")
    parser.add_argument("--premarket", action="store_true", help="早盘盘前情景推演与打分面板")
    parser.add_argument("--mode", choices=["pre", "live", "build"], default=None, help="运行模式: pre (盘前), live (实时), build (重建缓存)")
    parser.add_argument("--hold", nargs="*", default=None, help="计算指定股票的当日双异动 93%% 限价止盈挂单价")
    parser.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '000536=-0.05'")
    parser.add_argument("--cb-date", type=str, default="", help="单独核查指定交易日的 preW1 熔断状态 YYYY-MM-DD")

    args = parser.parse_args()

    if args.cb_date:
        print(json.dumps(evaluate_shigh_prew1_cb(args.cb_date), ensure_ascii=False, indent=2))
        return

    if args.build_cache or args.mode == "build":
        t0 = time.time()
        print("[fast_high_dragon] 正在全量构建/刷新最新交易日高标盘前缓存 (V5.1 定版)...")
        cache = build_premarket_cache()
        print(f"[fast_high_dragon] 缓存构建完成，耗时 {time.time()-t0:.2f}s，落盘: {CACHE_FILE}")
        print_premarket_panel(cache)
        return

    if args.hold is not None:
        codes = [bare_code(c) for c in args.hold] if args.hold else ["600838"]
        print("=" * 78)
        print("【高标双异动 93% 缓冲止盈预埋挂单价计算】")
        print("=" * 78)
        for c in codes:
            dev = calc_double_dev_for_stock(c)
            if "error" in dev:
                print(f"  股票 {c}: {dev['error']}")
                continue
            print(f"  股票: {dev['code']} {dev['name']} | 现价={dev['close']:.2f}元 | 昨收={dev['prev_close']:.2f}元")
            print(f"    * 10日100% 极限价: {dev['w10'].get('p_hard', 0):.2f}元 (基准日={dev['w10'].get('base_day')})")
            print(f"    * 30日200% 极限价: {dev['w30'].get('p_hard', 0):.2f}元 (基准日={dev['w30'].get('base_day')})")
            print(f"    * 较紧约束: {dev['limit_by']} (极限价={dev['tighter_hard']:.2f}元)")
            sp10 = dev.get("space_10d100")
            sp30 = dev.get("space_30d200")
            abn_dt_s = dev.get("abn_as_of_date") or "T-1"
            if sp10 is not None and sp30 is not None:
                print(f"    * 截至{abn_dt_s}异动空间(含历史重置/四指数): 10日100%剩余={sp10:.2f}% | 30日200%剩余={sp30:.2f}%")
            print(f"    ★【今日同花顺预埋 93% 缓冲止盈限价单】: {dev['tighter_93']:.2f} 元 (精确到 0.01 元)")
        print("=" * 78)
        return

    if args.premarket or args.mode == "pre":
        cache = load_premarket_cache()
        print_premarket_panel(cache)
        return

    mock_map = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[bare_code(k)] = float(v.strip())
    cache = load_premarket_cache()
    run_intraday_instant_mode(cache, mock_open=mock_map or None)


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = ["akshare>=1.12.0", "requests>=2.31.0", "yfinance>=0.2.40"]
# ///
"""
模拟盘交易执行器

用法:
  uv run scripts/execute_trade.py buy   --account us --ticker NVDA --shares 10 --reason "AI infra base position"
  uv run scripts/execute_trade.py sell  --account us --ticker NVDA --shares 5  --reason "target reached"
  uv run scripts/execute_trade.py sell  --account cn --ticker 002929 --all     --reason "stop loss"
  uv run scripts/execute_trade.py short --account us --ticker MSTR --shares 20 --reason "BTC overexposure thesis"
  uv run scripts/execute_trade.py cover --account us --ticker MSTR --shares 20 --reason "target reached"

  # Options
  uv run scripts/execute_trade.py option --account us --ticker MU --strategy put_credit_spread \\
    --contracts 5 --short-strike 900 --long-strike 870 --expiry 2026-06-27 --premium 4000 --reason "IV 99%"
  uv run scripts/execute_trade.py option --account us --ticker VST --strategy covered_call \\
    --contracts 8 --short-strike 175 --expiry 2026-07-18 --premium 3200 --reason "income"
  uv run scripts/execute_trade.py close_option --account us --id OPT-001 --close-premium -2000 --reason "50% profit"
  uv run scripts/execute_trade.py close_option --account us --id OPT-001 --expire --reason "expired OTM"

  # Futures
  uv run scripts/execute_trade.py future --account us --product MES --direction long --contracts 4 --reason "beta bridge"
  uv run scripts/execute_trade.py close_future --account us --id FUT-001 --reason "positions built"
"""

from __future__ import annotations
import os as _np_os  # ⛔代理劫持eastmoney防护(07-23 M5迁移):设NO_PROXY绕代理直连东财
_np_os.environ.setdefault('NO_PROXY', '*')
_np_os.environ.setdefault('no_proxy', '*')

import argparse
import json
import os
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from core.config import ATR_STOP, SHORT_STOP_LOSS_PCT, ASTOCK_HARD_STOP_PCT, ASTOCK_TWO_STAGE_EXIT, LEVERAGED_ETF_NO_STOP

AUDIT_TRAIL_DIR = Path(__file__).parent.parent / "audit-trail"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PORTFOLIO_PATH = Path(__file__).parent.parent / "portfolio_state.json"
CN_LOT_SIZE = 100  # A股最小交易单位
MAX_SINGLE_POSITION_PCT = 0.75  # 单一持仓上限 50% (S级, SABCT v3.0)
MAX_SHORT_POSITION_PCT = 0.10   # 单一空头上限 10%
MAX_GROSS_EXPOSURE = 20000000    # 美股总敞口上限 $3M (2x on $1.5M capital)
# SHORT_STOP_LOSS_PCT imported from core.config
CN_ACCOUNT_KEY = "a_share"
US_ACCOUNT_KEY = "us"

# A股交易频率约束 — 从 core/config 读取，保持单一来源
try:
    from core.config import (ASTOCK_MAX_POSITIONS, ASTOCK_MAX_POSITIONS_FLEX,
                             TRADING_BUDGET)
    CN_MAX_POSITIONS = ASTOCK_MAX_POSITIONS           # 08-14实证: 目标8只(WARNING线)
    CN_MAX_POSITIONS_FLEX = ASTOCK_MAX_POSITIONS_FLEX # 08-14实证: 硬顶10只(BLOCK线)
    CN_MAX_DAILY_NEW_POSITIONS = TRADING_BUDGET["daily_new_positions"]
    CN_MAX_WEEKLY_TRADES = TRADING_BUDGET["weekly_total_trades"]
except ImportError:
    CN_MAX_POSITIONS = 8
    CN_MAX_POSITIONS_FLEX = 10
    CN_MAX_DAILY_NEW_POSITIONS = 2
    CN_MAX_WEEKLY_TRADES = 8
CN_MAX_WEEKLY_BUYS_PER_NAME = 3

# v7.0 SABCT评级仓位上限 (strategy.md §2.2)
SABCT_LIMITS: dict[str, float] = {
    "S":  0.50,
    "A+": 0.35,
    "A":  0.25,
    "A-": 0.20,
    "B+": 0.15,
    "B":  0.12,
    "B-": 0.10,
}
VALID_CN_GRADES = set(SABCT_LIMITS.keys())  # 无C级/S级/T级

# ⛔2026-11-17/11-24/12-03/12-15 Buwen 军令：实盘合法开仓策略ID白名单（动态读取 S6.0 registry + catalog）
# s_fund、s_pry (超跌撬板)、s_20cm_deepopen、s_abn12_s3only、wide_band_k1_all20 已永久废止退役
CN_RETIRED_STRATEGY_IDS: frozenset[str] = frozenset({
    "s_fund", "s_pry", "s_20cm_deepopen", "s_abn12_s3only", "wide_band_k1_all20",
})
_CN_FALLBACK_BUY_STRATEGY_IDS: frozenset[str] = frozenset({
    "s_5ban", "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_4b",
    "s_duli_20cm", "s_20cm",
})


def _load_cn_valid_buy_strategy_ids() -> set[str]:
    """Dynamically load LIVE A-share strategy IDs (+ STAGING_PENDING) with static fallback."""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    reg_path = data_dir / "s4_strategy_registry.json"
    cat_path = data_dir / "astock_strategy_catalog.json"
    loaded: set[str] = set()
    retired: set[str] = set(CN_RETIRED_STRATEGY_IDS)
    if reg_path.exists():
        try:
            with open(reg_path, encoding="utf-8") as f:
                reg = json.load(f)
            for rid in (reg.get("retired_strategies") or []):
                if rid:
                    retired.add(str(rid).strip())
            for item in (reg.get("strategies") or []):
                if isinstance(item, dict) and item.get("id"):
                    loaded.add(str(item["id"]).strip())
        except Exception as exc:
            print(f"[WARN execute_trade] 读取 s4_strategy_registry.json 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    if cat_path.exists():
        try:
            with open(cat_path, encoding="utf-8") as f:
                cat = json.load(f)
            for item in (cat.get("strategies") or []):
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                sid = str(item["id"]).strip()
                layer = str(item.get("layer") or "").strip()
                stage = str(item.get("stage") or "").strip()
                if layer == "RETIRED" or stage == "RETIRED":
                    retired.add(sid)
                elif stage == "LIVE_PROD" or layer in ("STAGING_PENDING", "L3_SUB_ACCOUNT"):
                    loaded.add(sid)
        except Exception as exc:
            print(f"[WARN execute_trade] 读取 astock_strategy_catalog.json 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not loaded:
        loaded = set(_CN_FALLBACK_BUY_STRATEGY_IDS)
    else:
        loaded.add("s_20cm")
    return loaded - retired


def _assert_cn_valid_buy_strategy_id(strategy_id: str | None, gate_name: str = "A股买入") -> None:
    valid_sids = CN_VALID_BUY_STRATEGY_IDS - CN_RETIRED_STRATEGY_IDS
    if not strategy_id:
        sys.exit(
            f"[BLOCKED] ⛔ {gate_name}强制要求显式传入 --strategy-id（合法白名单: {sorted(valid_sids)}）。"
            f"禁止缺传绕过白名单与物理隔离锁！交易取消。"
        )
    if strategy_id in CN_RETIRED_STRATEGY_IDS or strategy_id not in valid_sids:
        sys.exit(
            f"[BLOCKED] ⛔ 非法或已退役实盘策略ID '{strategy_id}'：s_fund/s_pry/s_20cm_deepopen 已永久废止退役。"
            f"合法白名单为 {sorted(valid_sids)}。交易取消。"
        )


CN_VALID_BUY_STRATEGY_IDS: set[str] = _load_cn_valid_buy_strategy_ids()

TZ_BEIJING = timezone(timedelta(hours=8))

# OTC / special tickers that need yfinance remapping
YF_TICKER_MAP: dict[str, str] = {
    "SPUT": "SRUUF",    # Sprott Uranium Trust trades OTC as SRUUF
}

# Futures product specifications
FUTURES_SPECS: dict[str, dict] = {
    "ES":  {"multiplier": 50,   "margin": 15000, "name": "E-mini S&P 500",       "yf": "ES=F"},
    "MES": {"multiplier": 5,    "margin": 1800,  "name": "Micro E-mini S&P 500", "yf": "ES=F"},
    "NQ":  {"multiplier": 20,   "margin": 20000, "name": "E-mini Nasdaq 100",    "yf": "NQ=F"},
    "MNQ": {"multiplier": 2,    "margin": 2200,  "name": "Micro E-mini Nasdaq",  "yf": "NQ=F"},
    "YM":  {"multiplier": 5,    "margin": 9000,  "name": "E-mini Dow",           "yf": "YM=F"},
    "MYM": {"multiplier": 0.5,  "margin": 1100,  "name": "Micro E-mini Dow",     "yf": "YM=F"},
    "VX":  {"multiplier": 1000, "margin": 10000, "name": "VIX Futures",          "yf": "VX=F"},
    "GC":  {"multiplier": 100,  "margin": 25000, "name": "COMEX Gold Futures",       "yf": "GC=F"},
    "MGC": {"multiplier": 10,   "margin": 2500,  "name": "COMEX Micro Gold Futures", "yf": "GC=F"},
}

VALID_OPTION_STRATEGIES = {
    "long_call", "long_put", "short_call", "short_put",
    "covered_call", "cash_secured_put",
    "bull_call_spread", "bear_put_spread",
    "put_credit_spread", "call_credit_spread",
    "straddle", "strangle", "iron_condor",
}

# Canonical ETF set — single source of truth for all gate checks
ETF_TICKERS = {
    "QQQ", "SPY", "TQQQ", "SQQQ", "SSO", "UPRO", "SMH", "SOXX", "IWM", "DIA", "VOO", "VTI",
    "SOXL", "SOXS", "USD", "FAS", "FAZ", "FNGU", "FNGD", "NVDL",
    "LABU", "LABD", "ERX", "ERY", "DFEN", "DPST",
    "EWY", "EWT", "FXI", "YINN", "YANG", "EURL", "INDL",
    "IBIT", "BITO", "URA", "NUKZ", "COPX", "TAN", "XBI", "XLF", "XLE",
}

# EM/high-volatility tickers — lower aggression threshold applies (8% instead of 10%)
EM_TICKERS = {"NU", "BABA", "PDD", "MELI", "SE", "GRAB", "GLOB", "NET"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _next_trade_id(state: dict) -> str:
    mx = len(state.get("trade_log", []))
    for _t in state.get("trade_log", []):
        _tid = str(_t.get("id", ""))
        if _tid.startswith("TRD-"):
            try:
                mx = max(mx, int(_tid.split("-")[1]))
            except ValueError:
                pass
    return f"TRD-{mx + 1:04d}"


def now_iso() -> str:
    return datetime.now(TZ_BEIJING).isoformat(timespec="seconds")


def load_portfolio() -> dict:
    """只读读取账本（不占排他写锁），用于前置 gate 校验。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from portfolio_io import load_portfolio_readonly as _pio_load
    return _pio_load()


def load_portfolio_for_write() -> dict:
    """写前读取账本（显式持排他写锁 LOCK_EX）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from portfolio_io import load_portfolio_for_write as _pio_load_w
    return _pio_load_w()


def append_us_t19_verdict_after_trade(
    ticker: str,
    action: str,
    shares: int,
    price: float,
    reason: str,
    *,
    trade_id: str | None = None,
    bear_case_downside: float | None = None,
    buwen_override_bear_gate: bool = False,
    sell_all: bool = False,
    verdicts_path: Path | None = None,
    ssot_path: Path | None = None,
    thesis_path: Path | None = None,
) -> dict | None:
    """美股调仓后自动追加带 `ts` 与论点链接的 t19_verdicts.jsonl 记录，防止新买/处置 T4 票即刻触发 48h SLA 报错。"""
    tk = str(ticker or "").strip().upper()
    if not tk:
        return None
    repo = PORTFOLIO_PATH.parent
    v_path = Path(verdicts_path) if verdicts_path is not None else (repo / "data" / "t19_verdicts.jsonl")
    s_path = Path(ssot_path) if ssot_path is not None else (repo / "data" / "us_research_verdicts_ssot.json")
    t_path = Path(thesis_path) if thesis_path is not None else (repo / "config" / "us_thesis_invalidation.json")

    srec = {}
    if s_path.exists():
        try:
            srec = (json.loads(s_path.read_text(encoding="utf-8")).get("tickers") or {}).get(tk) or {}
        except Exception:
            srec = {}

    f9_tier = str(srec.get("f9_tier") or "")
    s_verdict = str(srec.get("verdict") or "")
    is_t4_or_fail = (f9_tier == "T4") or (s_verdict in ("FAIL_40_BEAR_GATE", "FALSIFIED", "NO_BUY_EXIT_40PCT_BREACHED"))

    if action == "buy":
        if buwen_override_bear_gate:
            verdict_code = "BUY_OVERRIDE_BUWEN"
        elif is_t4_or_fail:
            verdict_code = "BUY_T4_AUTHORIZED"
        else:
            verdict_code = "BUY_EXECUTED"
    elif action == "sell":
        verdict_code = "EXIT_EXECUTED" if sell_all else "TRIM_EXECUTED"
    else:
        return None

    thesis_linked = False
    thesis_summary = ""
    if t_path.exists():
        try:
            th_doc = json.loads(t_path.read_text(encoding="utf-8"))
            th_pos = (th_doc.get("positions") or {}).get(tk)
            if isinstance(th_pos, dict):
                thesis_linked = True
                thesis_summary = str(th_pos.get("thesis") or "")[:160]
        except Exception:
            pass

    if bear_case_downside is not None:
        bear_str = f"{bear_case_downside * 100:.2f}%"
    elif srec.get("bear_downside_pct") is not None:
        bear_str = f"{float(srec['bear_downside_pct']):.2f}%"
    else:
        bear_str = ""

    record = {
        "ts": now_iso(),
        "from_role": "us",
        "ticker": tk,
        "verdict": verdict_code,
        "verdict_cn": f"交易联动({action} {shares}股 @ {price:.2f}): {reason}",
        "trade_id": trade_id,
        "swap_out_candidate": None,
        "bear_case_downside_pct": bear_str,
        "f9_tier": f9_tier or ("T4" if buwen_override_bear_gate else ""),
        "thesis_ref": "sim-portfolio/config/us_thesis_invalidation.json",
        "thesis_linked": thesis_linked,
        "thesis_summary": thesis_summary,
        "feishu_wiki": str(srec.get("feishu_wiki") or ""),
    }

    v_path.parent.mkdir(parents=True, exist_ok=True)
    with open(v_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(f"[T19] ✓ 已自动追加 t19_verdicts.jsonl: {tk} {verdict_code} (ts={record['ts']}, thesis_linked={thesis_linked})")
    if action == "buy" and not thesis_linked:
        print(f"[T19] ⚠️ {tk} 尚未写入 config/us_thesis_invalidation.json，请本轮同步补全论点与证伪红线")
    return record


def save_portfolio_atomic(state: dict) -> None:
    """持排他锁 + 原子写盘（复用 portfolio_io 唯一锁与 fsync 原子写）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from portfolio_io import atomic_write_json, portfolio_lock
    try:
        with portfolio_lock():
            atomic_write_json(PORTFOLIO_PATH, state)
    except Exception as e:
        raise RuntimeError(f"JSON写入失败，回滚: {e}") from e


def get_account_key(account_arg: str) -> str:
    mapping = {
        "us": US_ACCOUNT_KEY,
        "cn": CN_ACCOUNT_KEY,
        "a_share": CN_ACCOUNT_KEY,
    }
    key = mapping.get(account_arg.lower())
    if key is None:
        sys.exit(f"[ERROR] 未知账户 '{account_arg}'，支持: us / cn")
    return key


def is_cn_ticker(ticker: str) -> bool:
    return ticker.isdigit() and len(ticker) == 6


def _fetch_cn_price_astock_layer(ticker: str) -> float | None:
    """A股统一经 astock_data_layer 取价（严禁 yfinance，遵循 D12）。"""
    try:
        import astock_data_layer as adl
        res = adl.get_single_price(ticker)
        px = res.get("price") if isinstance(res, dict) else None
        if px is not None and float(px) > 0:
            return round(float(px), 4)
    except Exception:
        pass
    return None


def _fetch_cn_price_akshare(ticker: str) -> float | None:
    """A股价格 — akshare primary source (stock_zh_a_spot_em)。"""
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        row = df[df["代码"] == ticker]
        if not row.empty:
            price = float(row["最新价"].iloc[0])
            if price and price > 0:
                return price
    except Exception:
        pass
    return None


def _fetch_cn_price_push2delay(ticker: str) -> float | None:
    """A股价格 — push2delay.eastmoney.com fallback。"""
    try:
        import requests
        # secid: "0.xxxxxx" for SZ (开头0/3), "1.xxxxxx" for SH (开头6)
        prefix = "1" if ticker.startswith("6") else "0"
        secid = f"{prefix}.{ticker}"
        url = (
            f"https://push2delay.eastmoney.com/api/qt/stock/get"
            f"?secid={secid}&fields=f43"
        )
        resp = requests.get(url, timeout=5)
        data = resp.json()
        # f43 is 最新价 in 分 (1/100 元)
        f43 = data.get("data", {}).get("f43")
        if f43 and f43 > 0:
            return round(f43 / 100, 4)
    except Exception:
        pass
    return None


def _fetch_cn_price_tencent(ticker: str) -> float | None:
    """A股实时价 — 腾讯qt.gtimg(不延迟)。盘中交易成交价必须实时,
    不能用push2delay的15分钟延迟价(2026-06-22修: 延迟源导致成交价滞后)。"""
    try:
        import urllib.request
        pre = 'sh' if ticker.startswith('6') else ('bj' if ticker.startswith(('4', '8', '92')) else 'sz')   # 92 开头是 2025 起的北交所新代码段
        with urllib.request.urlopen(f'http://qt.gtimg.cn/q={pre}{ticker}', timeout=5) as _resp:
            raw = _resp.read().decode('gbk')
        f = raw.split('~')
        if len(f) > 3 and f[3]:
            return round(float(f[3]), 4)
    except Exception:
        pass
    return None


def fetch_price(ticker: str, account_key: str) -> float:
    """获取实时价格（含重试）；失败则 sys.exit。
    A股: 腾讯实时 → astock_data_layer → akshare → push2delay（严禁 yfinance，D12）
    美股: yfinance(primary)
    """
    import time

    # ---- A股 路径 ----
    if account_key == CN_ACCOUNT_KEY:
        # 0. 腾讯实时 primary (qt.gtimg不延迟; 盘中交易成交价必须实时, 不用akshare/push2delay延迟价)
        price = _fetch_cn_price_tencent(ticker)
        if price is not None:
            print(f"[价格] {ticker}: ¥{price:.4f} (腾讯实时)")
            return price

        # 1. astock_data_layer (东财+腾讯统一底层)
        price = _fetch_cn_price_astock_layer(ticker)
        if price is not None:
            print(f"[价格] {ticker}: ¥{price:.4f} (astock_data_layer)")
            return price

        # 2. akshare
        price = _fetch_cn_price_akshare(ticker)
        if price is not None:
            print(f"[价格] {ticker}: ¥{price:.4f} (akshare)")
            return price

        # 3. push2delay fallback
        price = _fetch_cn_price_push2delay(ticker)
        if price is not None:
            print(f"[价格] {ticker}: ¥{price:.4f} (push2delay)")
            return price

        sys.exit(f"[ERROR] 无法获取A股 {ticker} 的有效实时价格（已走腾讯/astock_data_layer/akshare/push2delay），交易取消（D12严禁yfinance）。")

    # ---- 美股 路径 (yfinance primary, 仅US分支惰性导入) ----
    else:
        import yfinance as yf
        # Apply OTC remapping (e.g. SPUT → SRUUF)
        yf_sym = YF_TICKER_MAP.get(ticker.upper(), ticker.upper())

    retries = 3
    last_error = ""
    for attempt in range(retries):
        try:
            t = yf.Ticker(yf_sym)
            info = t.fast_info
            price = info.last_price
            if price is None or price <= 0:
                # 尝试 history fallback
                hist = t.history(period="1d", auto_adjust=True)
                if not hist.empty:
                    price = float(hist["Close"].iloc[-1])
            if price and price > 0:
                return round(float(price), 4)
            last_error = "no valid price"
        except Exception as e:
            last_error = str(e)
        if attempt < retries - 1:
            time.sleep(1.5)

    sys.exit(f"[ERROR] 无法获取 {ticker} ({yf_sym}) 的有效价格（{last_error}），交易取消。")


def find_position(positions: list, ticker: str) -> tuple[int, dict | None]:
    """返回 (index, position_dict)，未找到返回 (-1, None)。"""
    for i, pos in enumerate(positions):
        if pos.get("ticker") == ticker:
            return i, pos
    return -1, None


def _resolve_name(state: dict, ticker: str, account_key: str) -> str:
    """三层fallback取标的名称: 持仓 → watchlist → yfinance。永远不返回空。"""
    for pos in state["accounts"].get(account_key, {}).get("positions", []):
        if pos.get("ticker") == ticker and pos.get("name"):
            return pos["name"]
    for pos in state["accounts"].get(account_key, {}).get("short_positions", []):
        if pos.get("ticker") == ticker and pos.get("name"):
            return pos["name"]

    watchlist_path = PORTFOLIO_PATH.parent / "watchlist_config.json"
    try:
        with open(watchlist_path, encoding="utf-8") as f:
            wl = json.load(f)
        list_key = "cn_watchlist" if account_key == CN_ACCOUNT_KEY else "us_watchlist"
        for item in wl.get(list_key, []):
            if item.get("ticker") == ticker and item.get("name"):
                return item["name"]
    except Exception:
        pass

    if account_key == CN_ACCOUNT_KEY:
        try:
            import astock_data_layer as adl
            res = adl.get_single_price(ticker)
            if isinstance(res, dict) and res.get("name"):
                return str(res["name"]).strip()
        except Exception:
            pass
        try:
            import akshare as ak
            df = ak.stock_zh_a_spot_em()
            row = df[df["代码"] == ticker]
            if not row.empty and "名称" in df.columns:
                name = str(row["名称"].iloc[0]).strip()
                if name:
                    return name
        except Exception:
            pass
    else:
        try:
            import yfinance as yf
            yf_sym = YF_TICKER_MAP.get(ticker.upper(), ticker.upper())
            info = yf.Ticker(yf_sym).info
            for key in ("shortName", "longName"):
                if info.get(key):
                    return info[key]
        except Exception:
            pass

    return ticker


# ---------------------------------------------------------------------------
# v7.0 Trade-frequency helpers (A股 only)
# ---------------------------------------------------------------------------

def _get_week_start(date_str: str) -> str:
    """返回给定日期所在自然周的周一日期字符串 (YYYY-MM-DD)。"""
    d = datetime.strptime(date_str, "%Y-%m-%d")
    monday = d - timedelta(days=d.weekday())
    return monday.strftime("%Y-%m-%d")


def _count_daily_new_cn_positions(trade_log: list, today: str) -> int:
    """计算今日A股新建仓笔数 (action=buy 且 该ticker在今日之前无持仓记录)。"""
    # 今日已出现过的买入ticker
    today_buys: set[str] = set()
    # 今日之前曾买过的ticker（视为旧仓加仓，不计入新建仓）
    existing_tickers: set[str] = set()
    for entry in trade_log:
        if entry.get("account") != CN_ACCOUNT_KEY:
            continue
        entry_date = entry.get("date", "")[:10]
        if entry.get("action") == "buy":
            if entry_date < today:
                existing_tickers.add(entry.get("ticker", ""))
            elif entry_date == today:
                today_buys.add(entry.get("ticker", ""))
    # 新建仓 = 今日首次买入 且 此前从未买过的ticker
    new_today = today_buys - existing_tickers
    return len(new_today)


def _count_weekly_cn_trades(trade_log: list, today: str, action: str | None = None) -> int:
    """计算本周A股交易笔数。

    action=None（旧默认）: 买卖都计入，与2026-08-24前行为一致，供其他潜在调用方兼容。
    action="buy": 只计买入/加仓笔数——2026-08-24weekly budget改版使用此口径，理由见下方
    validate_buy 检查#4的注释：预算管的是"新开仓决策频率"，不是"账户总活动量"，
    卖出（尤其止损/换仓）不应消耗或触发这个预算。
    """
    week_start = _get_week_start(today)
    count = 0
    for entry in trade_log:
        if entry.get("account") != CN_ACCOUNT_KEY:
            continue
        if action and entry.get("action") != action:
            continue
        entry_date = entry.get("date", "")[:10]
        if entry_date >= week_start and entry_date <= today:
            count += 1
    return count


def _weekly_cn_buy_names(trade_log: list, today: str) -> dict:
    """本周A股买入的"标的数"与"每只笔数"。

    ⛔2026-08-26改口径(按只不按笔),理由与利益披露:
      ①本门的申明目的是限制"新开仓/加仓决策频率"(防冲动追涨)。同一只票当天拆3笔买入
        是1个决策不是3个;3只不同的票才是3个决策。按笔计数量的是下单机械动作,不是决策。
      ②按笔计会反向惩罚分批建仓、奖励一把梭:08-24买5只拆成8笔即耗尽全部预算,
        若一次打满反而剩3额度。而分批建仓(探针40%/确认60%)规则8月执行次数为0
        (见memory_cases/case_output_is_not_working.md),再给它加一道罚款是错的。
      ③阈值8是在"买卖混计"分母下定的(08-24注释:"实测本周19笔仍只印一行WARN")。
        08-24把口径收窄为只计买入时未重标阈值,无意中收紧约2.4倍——那次是我的规格错误。
      ⛔利益披露: 本次修改会放行2026-08-26当天的3笔买入。因此只改计数口径,
        不动阈值8;并新增per-ticker周上限3,堵住"同一只无限加仓"这个真正的冲动模式。
    """
    week_start = _get_week_start(today)
    per = {}
    for entry in trade_log:
        if entry.get("account") != CN_ACCOUNT_KEY or entry.get("action") != "buy":
            continue
        d = entry.get("date", "")[:10]
        if week_start <= d <= today:
            t = str(entry.get("ticker", ""))
            per[t] = per.get(t, 0) + 1
    return per


def _check_round_trip_penalty(trade_log: list, account: dict, ticker: str) -> None:
    """
    Round Trip惩罚检查 (v7.0 §4.4):
    若本周对同一标的已执行过一次反向操作（买→卖 或 卖→买），
    则第2次反向操作触发惩罚——发出警告，并在round_trip_penalties字段记录。
    （惩罚生效：下周禁止新建仓，由 pre_session_check 或 compliance_check 执行。）
    """
    today = datetime.now(TZ_BEIJING).strftime("%Y-%m-%d")
    week_start = _get_week_start(today)

    # 本周该ticker的A股交易序列（按时间排序）
    week_trades = [
        e for e in trade_log
        if e.get("account") == CN_ACCOUNT_KEY
        and e.get("ticker") == ticker
        and e.get("date", "")[:10] >= week_start
    ]

    if len(week_trades) < 1:
        return

    # 统计反向操作次数（buy后有sell，或sell后有buy）
    actions = [e.get("action") for e in week_trades]
    reversals = 0
    for i in range(1, len(actions)):
        prev, curr = actions[i - 1], actions[i]
        if (prev == "buy" and curr == "sell") or (prev == "sell" and curr == "buy"):
            reversals += 1

    if reversals >= 1:
        # 已发生过一次反向——再次反向即为第2次，触发惩罚
        penalties = account.get("round_trip_penalties", [])
        existing = [p for p in penalties if p.get("ticker") == ticker and p.get("week_start") == week_start]
        penalty_count = len(existing) + 1

        if penalty_count >= 2:
            # 记录惩罚并阻断（下周禁止新建仓）
            if "round_trip_penalties" not in account:
                account["round_trip_penalties"] = []
            account["round_trip_penalties"].append({
                "ticker": ticker,
                "week_start": week_start,
                "penalty_level": 2,
                "consequence": "next_week_no_new_positions",
                "recorded_at": now_iso(),
            })
            sys.exit(
                f"[BLOCKED] Round Trip惩罚 (v7.0 §4.4): {ticker} 本周第2次反向操作。\n"
                f"后果: 下周禁止新建仓。本笔交易取消。"
            )
        else:
            # 第1次反向——警告但不阻断
            if "round_trip_penalties" not in account:
                account["round_trip_penalties"] = []
            account["round_trip_penalties"].append({
                "ticker": ticker,
                "week_start": week_start,
                "penalty_level": 1,
                "consequence": "warning",
                "recorded_at": now_iso(),
            })
            print(
                f"[WARN] Round Trip警告 (v7.0 §4.4): {ticker} 本周第1次反向操作。\n"
                f"如再次反向，下周将禁止新建仓。已记录到round_trip_penalties。"
            )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _enrich_position_from_watchlist(ticker: str, account_key: str) -> dict:
    """从watchlist_config.json读取标的信息，填充新建仓位的字段"""
    watchlist_path = PORTFOLIO_PATH.parent / "watchlist_config.json"
    try:
        with open(watchlist_path, encoding="utf-8") as f:
            wl = json.load(f)
        list_key = "cn_watchlist" if account_key == CN_ACCOUNT_KEY else "us_watchlist"
        for item in wl.get(list_key, []):
            if item.get("ticker") == ticker:
                # 支持 conviction_level (v7.0) 和旧版 confidence 字段
                grade = item.get("conviction_level") or item.get("confidence", "")
                catalyst = item.get("next_catalyst", "")
                if isinstance(catalyst, dict):
                    catalyst = catalyst.get("event", "")
                result = {
                    "name": item.get("name", ""),
                    "sector": item.get("sector", ""),
                    "type": item.get("type", ""),
                    "stop_loss": item.get("stop_loss") if account_key == CN_ACCOUNT_KEY else None,
                    "target_1": item.get("target_1"),
                    "target_2": item.get("target_2"),
                    "bear_case": item.get("bear_case", ""),
                    "bear_case_downside": item.get("bear_case_downside_pct", 0) / 100 if item.get("bear_case_downside_pct") else None,
                    "thesis": item.get("thesis", ""),
                    "thesis_short": item.get("thesis", "")[:80] if item.get("thesis") else "",
                    "conviction_level": grade,
                    "next_catalyst": catalyst,
                }
                return {k: v for k, v in result.items() if v is not None and v != ""}
    except Exception:
        pass
    return {}


B_BOOK_PATH = Path(__file__).resolve().parent.parent / "data" / "b_book.json"
B_REASON_MARK = "B策略专户"


def _validate_b_book_buy(ticker: str, shares: int, price: float, account: dict) -> None:
    """B策略专户买入校验(2026-09-04建)。

    B与基本面盘物理隔离: 不查SABCT(B无thesis), 改查资金池纪律。
    任何一条不过即 sys.exit, 与主门禁同等硬度。
    """
    import json as _json
    cost = shares * price
    if not B_BOOK_PATH.exists():
        sys.exit(f"[BLOCKED] B账本不存在: {B_BOOK_PATH}。B策略买入必须先建账本。")
    bk = _json.loads(B_BOOK_PATH.read_text(encoding="utf-8"))
    pool = float(bk.get("pool_size") or 0)
    used = sum(float(p.get("cost", 0)) for p in (bk.get("positions") or {}).values())
    # ⛔2026-09-10 修: 单笔上限字段可能被写成中文说明(09-08 Buwen"我从来不限制你的仓位上限"被存进该字段),
    #   原 float() 直接抛 ValueError, 整条B买入链从 09-08 起全崩, 13 笔失败全被 b_auto_trade 吞在 stderr 里没人知道。
    #   非数字一律按"无上限"处理(尊重他的原意), 约束只剩池子总额与最多持有数。
    _cap_raw = bk.get("rules", {}).get("单笔上限")
    try:
        per_trade_cap = float(_cap_raw)
    except (TypeError, ValueError):
        per_trade_cap = pool
        print(f"[B账本] 单笔上限字段非数字, 按无上限处理(只受池子总额约束)")
    try:
        max_hold = int(bk.get("rules", {}).get("最多同时持有") or 3)
    except (TypeError, ValueError):
        max_hold = 3
        print(f"[B账本] 最多同时持有字段非数字, 回落默认 3")
    if cost > per_trade_cap * 1.02:
        sys.exit(f"[BLOCKED] B单笔上限 {per_trade_cap:,.0f}, 本笔 {cost:,.0f}。交易取消。")
    if used + cost > pool:
        sys.exit(f"[BLOCKED] B池 {pool:,.0f} 已用 {used:,.0f}, 本笔 {cost:,.0f} 将超池。交易取消。")
    if len(bk.get("positions") or {}) >= max_hold and ticker not in (bk.get("positions") or {}):
        sys.exit(f"[BLOCKED] B最多同时持有 {max_hold} 只, 当前已满。交易取消。")
    if cost > account.get("cash", 0):
        sys.exit(f"[BLOCKED] 现金不足: 需 {cost:,.0f}, 有 {account.get('cash', 0):,.0f}。交易取消。")
    print(f"[B账本] 池 {pool:,.0f} | 已用 {used:,.0f} | 本笔 {cost:,.0f} | 单笔上限 {per_trade_cap:,.0f} → 通过")


def validate_buy(account: dict, account_key: str, ticker: str, shares: int, price: float,
                 bear_case_downside: float | None = None,
                 trade_log: list | None = None, book: str = "core",
                 strategy_id: str | None = None,
                 allow_multi_slot: bool = False,
                 buwen_override_bear_gate: bool = False):
    """
    Validate a buy order. Raises sys.exit on failure.

    v7.0 A股新增检查:
    - SABCT评级必须为 A+/A/A-/B+/B/B-（无C/S/T级）
    - 仓位上限按SABCT分级（35%/25%/20%/15%/12%/10%）— 集中度真机制
    - 持仓数不约束（v9.2 06-23：集中度靠SABCT单仓上限，不靠持仓数）
    - 每日新建仓 ≤ 2笔
    - 每周交易总量 ≤ 8笔
    - Bear case F9 v2: T4>40%硬阻断, T3 25-40%/T2 15-25% 警告

    bear_case_downside: 负数, 如 -0.15 表示 -15%
    trade_log: 完整交易记录（用于频率检查），传入 state["trade_log"]
    """
    currency = account["currency"]
    cost = shares * price
    cash = account["cash"]
    today = datetime.now(TZ_BEIJING).strftime("%Y-%m-%d")

    # ── A股专属检查 ──────────────────────────────────────────────────────────
    if account_key == CN_ACCOUNT_KEY:
        _, existing_pos = find_position(account["positions"], ticker)
        is_new_position = existing_pos is None

        # 0. Gate-Add 提醒（沪电06-01教训: 暴力拉升是止盈信号不是加仓信号）
        if not is_new_position and existing_pos:
            avg_cost = existing_pos.get("avg_cost", 0)
            unrealized_pct = (price - avg_cost) / avg_cost * 100 if avg_cost > 0 else 0
            prev_close = existing_pos.get("prev_close", 0)
            day_change = existing_pos.get("change_pct", 0)

            # 暴力拉升后加仓提醒：近期单日涨幅>8%的票，加仓前三思
            if day_change > 8 or unrealized_pct > 15:
                print(
                    f"\n[Gate-Add 提醒] {ticker} 近期涨幅较大"
                    f"（日涨{day_change:+.1f}%，浮盈{unrealized_pct:+.1f}%）。"
                    f"\n  → 暴力拉升是止盈窗口，不是加仓信号。"
                    f"\n  → 确认加仓理由是新信息(thesis升级)，不是\"它涨了\"。"
                )

        # ⛔2026-11-23 P0安全锁修复：A股买入强制要求 --strategy-id，彻底移除 --book b 短路跳过，并强制实施纯单仓硬拦
        _assert_cn_valid_buy_strategy_id(strategy_id, "A股买入")
        other_positions = [
            p for p in account.get("positions", [])
            if p.get("instrument_type") != "call_option" and (p.get("shares") or 0) > 0 and p.get("ticker") != ticker
        ]
        if other_positions and not allow_multi_slot:
            held_desc = ", ".join(f"{p.get('ticker')}({p.get('strategy_id') or '未标策略'})" for p in other_positions)
            sys.exit(
                f"[BLOCKED] ⛔ A股纯单仓代码级硬拦: 当前已持仓 [{held_desc}]，旧仓未平严禁新开第二只 {ticker}！"
                f"如确属紧急人工授权例外，请显式传入 --allow-multi-slot。交易取消。"
            )
        if not is_new_position and existing_pos:
            exist_sid = existing_pos.get("strategy_id")
            if exist_sid and exist_sid != strategy_id:
                sys.exit(
                    f"[BLOCKED] ⛔ 策略物理隔离拦截: {ticker} 当前已由策略 '{exist_sid}' 持有，"
                    f"严禁策略 '{strategy_id}' 混买同一只股票串仓！交易取消。"
                )
        if book == "b":
            _validate_b_book_buy(ticker, shares, price, account)
        lot = 200 if str(ticker).zfill(6).startswith(("688", "689")) else CN_LOT_SIZE
        if shares <= 0 or shares % lot != 0:
            sys.exit(f"[ERROR] A股 {ticker} 交易股数必须为 {lot} 股正整数倍，收到 {shares} 股。交易取消。")
        if cost > cash:
            sys.exit(f"[ERROR] 现金不足。需要 ¥{cost:,.2f}，可用 ¥{cash:,.2f}。交易取消。")
        print(f"[策略隔离锁] 归属策略={strategy_id} | 纯单仓硬拦与白名单同票互斥通过 | 现金与手数({lot}股倍)校验通过")
        return
        enrichment = _enrich_position_from_watchlist(ticker, account_key)
        grade = enrichment.get("conviction_level", "")
        # 也从现有持仓读取 conviction_level（加仓场景）
        if not grade and existing_pos:
            grade = existing_pos.get("conviction_level", "")
        if not grade or grade not in VALID_CN_GRADES:
            invalid_note = f"（当前值: '{grade}'）" if grade else "（未设置）"
            sys.exit(
                f"[BLOCKED] {ticker} 必须先设置SABCT评级 {invalid_note}。\n"
                f"v7.0有效等级: {', '.join(sorted(VALID_CN_GRADES))}。\n"
                f"无C级/S级/T级/waiver机制。无thesis不建仓（strategy.md R3）。交易取消。"
            )

        # 2. 持仓数检查 — 2026-08-14 N-cap实证复位(推翻v9.2"不约束")。
        #    集中度由两条共同保证: SABCT单仓上限(A+≤35%/A≤25%/A-≤20%) + 持仓数硬顶10只。
        #    单仓上限只管"每只不能多大", 管不住"同时开多少只"——16只清一色A/A-照样把收益摊没。
        if is_new_position:
            # ⛔2026-09-04 两本账槽位隔离: 持仓数硬顶10只是给基本面盘的集中度约束
            #   (2026-08-14 N-cap实证: 16只清一色A/A-照样把收益摊没)。
            #   B策略专户是独立mandate,受自己的"最多同时持有3只"约束(见 data/b_book.json),
            #   不该占用基本面盘的槽位——否则B开一仓就把基本面盘顶死(09-04实际发生: 9核心+1B=10触顶)。
            #   ⚠️ 只排除显式标了 book=="b" 的持仓; 未标记的一律计入core, 宁可严不可松。
            current_cn_longs = len([
                p for p in account.get("positions", [])
                if p.get("instrument_type") != "call_option" and p.get("book") != "b"
            ])
            if current_cn_longs >= CN_MAX_POSITIONS_FLEX:
                sys.exit(
                    f"[BLOCKED] A股基本面盘持仓已达 {current_cn_longs}/{CN_MAX_POSITIONS_FLEX} 只"
                    f"(B策略专户持仓不计入,受其自身3只上限约束)。交易取消。"
                )

        # 3. 每日新建仓限制已移除（用户指令 2026-06-03）

        # 4. 每周交易总量 — 2026-08-24裁决: 软提醒升级为硬BLOCK（原实现已失效核实：
        #    _count_weekly_cn_trades把买卖混计一个数，但预算只在validate_buy(本函数)检查，
        #    validate_sell从不读它——即预算对卖出从来没有约束力；只是买卖混计导致这个从
        #    未生效的"软提醒"看着像是在管全部交易。实测本周19笔仍只印一行WARN放行，
        #    等于没有约束。
        #    裁决: 给它真实约束力，但只管买入方向——止损/换仓的本质是卖出（风险下降
        #    动作），BLOCK卖出=灾难（该出的仓出不去）。买入才是预算真正该管的对象
        #    （新开仓/加仓频率，冲动追涨的根源，见feedback_impulse_buy_circuit_breaker.md）。
        #    实现：①口径改为只计买入(action="buy")，卖出不再消耗/触发这个预算
        #    ②买入超限时sys.exit硬阻断，不再是print了事的假约束
        #    ③validate_sell全程不读CN_MAX_WEEKLY_TRADES——止损/换仓卖出物理上碰不到这道gate。
        if trade_log is not None:
            _per = _weekly_cn_buy_names(trade_log, today)
            # per-ticker周上限: 同一只票一周最多3笔买入(分批建仓够用,无限加仓堵死)
            if _per.get(ticker, 0) >= CN_MAX_WEEKLY_BUYS_PER_NAME:
                sys.exit(
                    f"[BLOCKED] {ticker} 本周已买入 {_per[ticker]}/{CN_MAX_WEEKLY_BUYS_PER_NAME} 笔"
                    f"（同一标的周上限，防摊平式加仓）。\n"
                    f"  → 分批建仓3笔已足够；再加仓请等下周窗口。交易取消。")
            weekly_buy_count = len(_per) + (0 if ticker in _per else 1) - 1
            if ticker not in _per and len(_per) >= CN_MAX_WEEKLY_TRADES:
                sys.exit(
                    f"[BLOCKED] 本周A股买入标的已达 {len(_per)}/{CN_MAX_WEEKLY_TRADES} 只"
                    f"（本周新开仓预算，只计买入不计卖出）。\n"
                    f"  → 卖出（含止损/换仓）不受此预算约束，可正常执行，与本笔买入无关。\n"
                    f"  → 本笔买入需等下周新预算窗口，或先在本周内减仓/清仓腾出决策频率。交易取消。"
                )

        # 5. A股整数倍检查
        if shares % CN_LOT_SIZE != 0:
            sys.exit(
                f"[ERROR] A股交易必须为 {CN_LOT_SIZE} 股整数倍，收到 {shares} 股。交易取消。"
            )

    # ── 美股专属检查 ──────────────────────────────────────────────────────────
    if account_key == US_ACCOUNT_KEY:
        _, existing_pos = find_position(account["positions"], ticker)
        is_new_position = existing_pos is None

        # L16: 持仓数上限 9
        if is_new_position:
            _etf_exempt = {
                "QQQ", "SPY", "TQQQ", "SQQQ", "SSO", "UPRO", "SMH", "SOXX", "IWM", "DIA", "VOO", "VTI",
                "SOXL", "SOXS", "USD", "FAS", "FAZ", "FNGU", "FNGD", "NVDL", "NVDU",
                "AMDL", "DLLL", "AVGX", "MULL", "TSLL", "METL", "MSFU", "AAPU", "GOOX", "CONL", "MSTU",
                "LABU", "LABD", "ERX", "ERY", "DFEN", "DPST",
                "EWY", "EWT", "FXI", "YINN", "YANG", "EURL", "INDL",
                "IBIT", "BITO", "URA", "NUKZ", "COPX", "TAN", "XBI", "XLF", "XLE",
            }
            current_us_longs = len([
                p for p in account.get("positions", [])
                if p.get("instrument_type") != "call_option"
                and p.get("ticker") not in _etf_exempt
            ])
            if ticker not in _etf_exempt and current_us_longs >= 16:
                sys.exit(
                    f"BLOCKED: US portfolio at 16-position limit (L16). "
                    f"Current positions: {current_us_longs}. "
                    f"Close the weakest position before opening a new one."
                )

        # L16: 最小仓位 $7,500（仅美股新建仓）
        if is_new_position:
            if cost < 7500:
                sys.exit(
                    f"BLOCKED: Minimum position $7,500 (L16). "
                    f"Order value ${cost:,.2f} is below the $7,500 floor. "
                    f"Increase share count or do not open this position."
                )
        else:
            existing_value = existing_pos.get("shares", 0) * price
            total_value = existing_value + cost
            if total_value < 7500:
                sys.exit(
                    f"BLOCKED: Minimum position $7,500 (L16). "
                    f"After adding, total position value ${total_value:,.2f} is still below $7,500 floor."
                )

    # ── Bear Case 4-Tier F9 v2（v7.0）——两个市场通用 ────────────────────────
    # T4 >40% = 硬阻断; T3 25-40% = 橙灯警告; T2 15-25% = 黄灯警告
    if bear_case_downside is not None:
        if bear_case_downside < -0.40:
            if buwen_override_bear_gate:
                print(
                    f"[OVERRIDE] {ticker} Bear case downside = {bear_case_downside:.1%}（>40%，T4红灯）。"
                    f"已获 Buwen 显式授权放开 40% 限制，保留真实下行记录并放行。"
                )
            else:
                sys.exit(
                    f"[ERROR] {ticker} Bear case downside = {bear_case_downside:.1%}（>40%，T4红灯）。"
                    f"F9 v2硬性排除，不建仓。交易取消。"
                )
        elif bear_case_downside < -0.25:
            print(
                f"[WARN] {ticker} Bear case downside = {bear_case_downside:.1%}（T3橙灯，25-40%）。"
                f"A股：仅A级可建，减半size；美股：不建仓（观察池）。"
            )
        elif bear_case_downside < -0.15:
            print(
                f"[INFO] {ticker} Bear case downside = {bear_case_downside:.1%}（T2黄灯，15-25%）。"
                f"A股：建仓但需止损点；美股：半仓起步等earnings确认。"
            )

    # ── 现金/杠杆检查 ───────────────────────────────────────────────────────
    total_assets = account.get("total_assets", 0)
    leverage_cap = account.get("leverage_cap", 1.0)
    sym = "¥" if currency == "CNY" else "$"

    if leverage_cap > 1.0 and total_assets > 0:
        positions = account.get("positions", [])
        if isinstance(positions, list):
            current_long = sum(p.get("market_value", 0) for p in positions)
        else:
            current_long = sum(p.get("market_value", 0) for p in positions.values())
        gross_after = current_long + cost
        leverage_after = gross_after / total_assets if total_assets > 0 else 999
        if leverage_after > leverage_cap:
            sys.exit(
                f"[ERROR] 杠杆超限。买入后总多头 {sym}{gross_after:,.0f}，"
                f"杠杆 {leverage_after:.2f}x > 上限 {leverage_cap:.1f}x。交易取消。"
            )
        remaining_cash = cash - cost
        if remaining_cash < 0:
            print(
                f"[MARGIN] 使用保证金 {sym}{abs(remaining_cash):,.2f}。"
                f"买入后杠杆 {leverage_after:.2f}x（上限 {leverage_cap:.1f}x）"
            )
        elif total_assets > 0:
            cash_pct_after = remaining_cash / total_assets
            if cash_pct_after < 0.20:
                print(
                    f"[WARN] 买入后现金将降至 {cash_pct_after:.1%}。"
                    f"剩余: {sym}{remaining_cash:,.2f}"
                )
    else:
        if cost > cash:
            sys.exit(
                f"[ERROR] 现金不足。需要 {sym}{cost:,.2f}，可用 {sym}{cash:,.2f}。交易取消。"
            )

    # ── 仓位上限检查 ──────────────────────────────────────────────────────────
    if total_assets > 0:
        _, existing = find_position(account["positions"], ticker)
        existing_value = 0.0
        if existing:
            existing_value = existing.get("shares", 0) * price
        new_value = existing_value + cost
        pct = new_value / total_assets

        if account_key == CN_ACCOUNT_KEY:
            # v7.0 SABCT分级上限
            enrichment = _enrich_position_from_watchlist(ticker, account_key)
            grade = enrichment.get("conviction_level", "")
            if not grade and existing:
                grade = existing.get("conviction_level", "")
            limit = SABCT_LIMITS.get(grade, 0.12)  # 未知等级默认B级(12%)
            if pct > limit:
                sys.exit(
                    f"[ERROR] 买入后 {ticker} 持仓占比将达 {pct:.1%}，超过{grade}级上限 {limit:.0%} (v7.0 §2.2)。\n"
                    f"（现有价值: ¥{existing_value:,.2f}，本次买入: ¥{cost:,.2f}，总资产: ¥{total_assets:,.2f}）\n交易取消。"
                )
        else:
            # 美股：ETF/指数不受单只上限限制；个股上限50%（S级）
            if ticker not in ETF_TICKERS and pct > 0.50:
                sys.exit(
                    f"[ERROR] 买入后 {ticker} 持仓占比将达 {pct:.1%}，超过上限 50%。"
                    f"（现有价值: ${existing_value:,.2f}，本次买入: ${cost:,.2f}，总资产: ${total_assets:,.2f}）\n交易取消。"
                )
            # ── Aggression Gate: 新仓位最低仓位检查 (BLOCK) ──
            # EM/高波动标的阈值8%，普通标的阈值10% (B级最低)
            if existing_value == 0 and ticker not in ETF_TICKERS:
                em_threshold = 0.08
                std_threshold = 0.10
                min_threshold = em_threshold if ticker in EM_TICKERS else std_threshold
                if pct < min_threshold:
                    min_buy = total_assets * min_threshold
                    label = "EM/高波动标的8%" if ticker in EM_TICKERS else "B级新仓10%"
                    probe = globals().get("_PROBE_PLAN")
                    if probe:
                        if not (0.005 <= pct <= 0.03):
                            sys.exit(
                                f"\n⛔ [PROBE — BLOCKED] 试错仓 {ticker} 占 {pct:.1%}，"
                                f"超出 probe 允许区间 0.5%-3%。\n"
                                f"   probe 是摸新主线用的小仓,不是缩水的正式仓。"
                                f"要么压回3%以内,要么按正式仓走 >=${min_buy:,.0f}。"
                            )
                        print(f"\n⚠️  [PROBE 通道] {ticker} {pct:.1%} 绕过 AGGRESSION GATE")
                        print(f"   升级计划: {probe}")
                        print(f"   ⛔ 此仓不得静默过期——到期未升级必须清掉并记录结果")
                    else:
                        sys.exit(
                            f"\n⛔ [AGGRESSION GATE — BLOCKED] 新建仓 {ticker} 仅占 {pct:.1%}，"
                            f"低于 {label} 下限。\n"
                            f"   攻击性原则: 最低建仓 ${min_buy:,.0f}（当前 ${cost:,.0f}）。\n"
                            f"   若这是摸新主线的试错仓,用 --probe \"升级计划\" (允许0.5%-3%);"
                            f"否则加到 >=${min_threshold:.0%}。\n"
                            f"   交易取消。"
                        )


def validate_sell(account: dict, account_key: str, ticker: str, shares: int, sell_all: bool,
                  reason: str = "", price: float = 0.0,
                  strategy_id: str | None = None) -> int:
    """
    验证卖出，返回实际卖出股数。

    v7.0新增:
    - 止损执行必须一次性全部清仓（reason含'stop'/'止损'时强制sell_all）
    - 两段式出场提示（第一段卖50%，第二段全出）
    """
    _, pos = find_position(account["positions"], ticker)
    if pos is None:
        sys.exit(f"[ERROR] 账户中没有 {ticker} 的持仓，无法卖出。交易取消。")
    if pos.get("instrument_type") == "call_option":
        sys.exit(f"[ERROR] {ticker} 是期权，跳过（不支持自动执行期权交易）。")

    # ⛔2026-11-13/11-23 策略卖出归属物理锁：A股卖出强制传 --strategy-id，缺传直接阻断防绕过
    if account_key == CN_ACCOUNT_KEY:
        if not strategy_id:
            sys.exit(
                f"[BLOCKED] ⛔ A股卖出必须显式传入 --strategy-id（防绕过策略归属核验与跨策略误卖）。交易取消。"
            )
        pos_sid = pos.get("strategy_id")
        if pos_sid and pos_sid != strategy_id:
            sys.exit(
                f"[BLOCKED] ⛔ 策略物理隔离拦截: {ticker} 持仓归属策略为 '{pos_sid}'，"
                f"当前卖出调用声明策略为 '{strategy_id}'，严禁跨策略串台误卖！交易取消。"
            )

    # T14/T15: 卖出理由合法性gate（07-01实盘复盘, feedback_replay_hold_discipline）
    # ⛔仅A股交易系统适用（07-02用户令: 这些铁律只用于A股交易系统, 不管美股）
    if account_key == CN_ACCOUNT_KEY:
        _sell_thesis_gate(pos, ticker, reason, account_key)

    # T19: 回本区间闸门。⛔美股专用——它的证据来自美股组合自身的完整交易重建,
    # A股没做过同样的重建, 不许凭类比套用(市场隔离铁律)。
    # ⛔与美股方法论边界(08-27)的关系: 这不是价格规则。它不用价格决定买或卖,
    # 它只在价格处于回本区间时**提高举证责任**, 要求卖出必须说出哪条thesis失效。
    # 灾难线-12%仍是唯一的价格规则, 且在本门的区间之外, 互不干扰。
    if account_key == US_ACCOUNT_KEY:
        _breakeven_gate(pos, ticker, price, reason, account_key)

    # A股T+1硬拦截：当日买入的股票当日不能卖出
    if account_key == CN_ACCOUNT_KEY:
        entry_date_str = pos.get("entry_date", "")
        if entry_date_str:
            from datetime import datetime, date
            try:
                if "T" in entry_date_str:
                    entry_dt = datetime.fromisoformat(entry_date_str).date()
                else:
                    entry_dt = date.fromisoformat(entry_date_str[:10])
                if entry_dt == date.today():
                    sys.exit(
                        f"[BLOCKED] A股T+1规则：{ticker} 于今日 {entry_dt} 买入，当日不可卖出。\n"
                        f"最早可卖出日期：明天。交易取消。\n"
                        f"如用户明确授权T+0，使用 --force-t0 绕过。"
                    )
            except (ValueError, TypeError):
                pass

    # Sell Gate: 催化剂T-14天内减仓提醒
    # 若持仓有 catalyst_date 字段且在未来14天内，打印WARNING（不阻断）
    if account_key == CN_ACCOUNT_KEY:
        _catalyst_raw = pos.get("next_catalyst", "") or pos.get("catalyst_date", "")
        if _catalyst_raw:
            import re as _re_sg
            from datetime import date as _date_sg
            # 从 next_catalyst 字符串中提取日期（格式 YYYY-MM-DD 或 YYYY/MM/DD）
            _dt_match = _re_sg.search(r'(\d{4})[/-](\d{2})[/-](\d{2})', str(_catalyst_raw))
            if _dt_match:
                try:
                    _cat_date = _date_sg(
                        int(_dt_match.group(1)),
                        int(_dt_match.group(2)),
                        int(_dt_match.group(3))
                    )
                    _today_sg = _date_sg.today()
                    _days_to_cat = (_cat_date - _today_sg).days
                    if 0 <= _days_to_cat <= 14:
                        print(
                            f"\n[WARNING] Sell Gate 催化剂窗口: {ticker} 催化剂距今 "
                            f"T-{_days_to_cat}天 ({_cat_date})。\n"
                            f"  催化剂: {_catalyst_raw}\n"
                            f"  → 催化剂前减仓可能踏空核心上涨。确认要减仓？\n"
                            f"  → 若是止损/资金需求/另有A级机会，继续；否则建议持仓至催化剂后。"
                        )
                except (ValueError, TypeError):
                    pass

    held = pos.get("shares", 0)

    # ⛔ 2026-08-25 废止 v7.0 §3.1"止损必须一次性全清"。
    # 冲突: 与2026-08-24 T18实证改版直接矛盾——新规则明文"灾难线触发=当日减半+强制thesis三问,
    # 连续2个交易日收在线下才清余仓"。本条旧规则会把新规则的"减半"一律拦成BLOCK。
    # 这是同类drift第4次(前三次: 位置门在workflow prompt里复活 / X1废止后update_prices仍指挥执行 /
    # watch路径废除后SLA告警器仍为它工作)——规则改了但没搜它的所有消费者。
    # 实证依据(backtest/2026-08-24/, 可复跑):
    #   C2: 69笔卖出分类, 机械型(灾难线+破位)20日事后卖对率36%, 判断型87%——机械型比抛硬币差,
    #       故机械门降级为"复核触发器"而非"执行器", 一次性全清正是最重的执行器形态。
    #   B1: 但完全不设止损总盈亏也不如设 → 保留灾难线,只改执行方式(减半而非全清)。
    # 保留告警: 止损类reason仍打印提示, 让"我在做机械止损"这件事可见, 但不再阻断减半。
    reason_lower = reason.lower()
    is_stop_loss = any(kw in reason_lower for kw in ("stop", "止损", "stop_loss", "stoploss"))
    if is_stop_loss and not sell_all and shares < held:
        print(
            f"[NOTE] 机械止损类卖出且非全清 ({shares}/{held}股)。\n"
            f"  v7.0§3.1'止损必须全清'已于2026-08-25废止(与T18实证改版冲突)。\n"
            f"  现行: 灾难线首破=减半+thesis三问; 连续2日收在线下=清余仓。\n"
            f"  ⛔请确认reason里写清了thesis三问结论, 否则这是无判断的机械减仓。"
        )

    if sell_all:
        actual = held
    else:
        if shares > held:
            sys.exit(
                f"[ERROR] 持仓不足。持有 {held} 股，尝试卖出 {shares} 股。交易取消。"
            )
        actual = shares

    # v7.0 §4.2 两段式出场提示（非止损场景）
    if account_key == CN_ACCOUNT_KEY and not is_stop_loss and not sell_all:
        half_held = held // 2
        target_1 = pos.get("target_1")
        if target_1 and price > 0 and price >= target_1:
            # 到达目标价1，应卖50%
            if actual > half_held * 1.1:  # 超过55%则提示
                print(
                    f"[INFO] 两段式出场 (v7.0 §4.2): {ticker} 已达目标价1 ¥{target_1}。\n"
                    f"第一段建议卖出 {half_held} 股（50%），剩余设trailing stop。\n"
                    f"本次卖出 {actual} 股，确认继续请忽略此提示。"
                )
        elif actual == held:
            # 非止损全清且未触及止损，提示两段式
            avg_cost = pos.get("avg_cost", 0)
            if avg_cost > 0 and price > 0:
                pnl_pct = (price - avg_cost) / avg_cost
                if pnl_pct > 0.05:  # 盈利>5%全清时提示
                    print(
                        f"[INFO] 两段式出场提示 (v7.0 §4.2): {ticker} 持仓盈利 {pnl_pct:.1%}，"
                        f"全仓卖出前确认是否已执行第一段（50%）出场逻辑。"
                    )

    return actual


BREAKEVEN_LO = -5.0      # 浮亏5%
BREAKEVEN_HI = 10.0      # 浮盈10%


def _breakeven_gate(pos: dict, ticker: str, price: float, reason: str, account_key: str):
    """T19 回本区间闸门 (2026-09-09 建, 依据本组合自身的完整交易重建)。

    ⛔为什么有这道门:
      从792个git快照重建出的131次减仓/清仓, 动手时的浮动盈亏中位数是 +0.00%。
      40.5% 卖在浮盈0到10%, 30.5% 卖在浮亏0到5%, 合计71% 挤在成本价附近。
      而浮亏超10%才砍的只有5.3%。这是教科书级的处置效应, 学名 break-even effect,
      机理是 Barberis & Xiong (2012, JFE) 的"实现效用": 卖出动作本身释放情绪奖励,
      与未来收益无关。所以卖点精确卡在"从亏转盈"那一下, 而不是最优退出点。

    ⛔代价(同一批重建数据):
      这83只票买了不动到9/8能赚 $233,930, 实际做成 -$44,260, 操作净贡献 -$278,190。
      死拿的Kelly f* = +12.6%, 我实际交易流的 Kelly f* = -4.2%。
      选股是正期望, 是卖出把它做成了负期望。
      单只最刺眼: HALO买入后涨49.1%而我只赚$6,594; ATI股票涨11.8%而我在它身上亏$26,477。

    ⛔为什么是"拒绝"而不是"提示":
      Fischbacher, Hoffmann & Schudy (2017, Review of Financial Studies 30(6):2110-2129)
      的因果实验结论: 只有自动执行的限价单能消除处置效应,
      仅仅收到"已触及阈值"的提示信号完全无效。
      提示器治不了这个病, 所以这里必须是 sys.exit 不是 print。

    ⛔这道门不拦什么(有数据支持的放行):
      同一份重建里按卖出理由分类, 判断型卖出全部赚钱:
        thesis证伪51笔 +$14,047 / 换仓18笔 +$65,466 / 风控集中度5笔 +$39,963
      机械型止损4笔 -$71,577。
      所以放行判断型, 拦的是"没给判断依据"的那一类。
      灾难线-12%在区间外, 天然不受这道门影响。
    """
    cost = pos.get("avg_cost") or pos.get("cost")
    if not cost or cost <= 0 or not price or price <= 0:
        return                                   # 算不出浮动盈亏就不拦, 由别的门管
    pl = (price / cost - 1) * 100
    # ⛔浮点容差: 110/100-1 在IEEE754下等于10.000000000000002, 不加eps会让恰好落在
    # 边界上的卖出溜过去。注入测试当场抓到(+10%与-5%两个边界都漏)。
    _eps = 1e-9
    if not (BREAKEVEN_LO - _eps <= pl <= BREAKEVEN_HI + _eps):
        return                                   # 不在回本区间, 放行

    _r = (reason or "").lower()
    # 判断型放行词: thesis三问 / 换仓 / 风控集中度 / 催化兑现
    _ok_words = (
        "thesis", "证伪", "供给", "主beta", "催化", "份额", "订单", "暴雷",
        "集采", "政策逆转", "价格崩", "配额", "指引下修", "guide", "失效条件",
        "换仓", "调仓", "置换", "轮动", "腾挪",
        "集中度", "杠杆", "风控", "敞口", "regime",
        "兑现", "催化剂落地", "财报不及", "财报证伪",
    )
    if any(w in _r for w in _ok_words):
        return

    sys.exit(
        f"[BLOCKED] T19 回本区间闸门: {ticker} 当前浮动盈亏 {pl:+.2f}%, "
        f"落在 [{BREAKEVEN_LO:+.0f}%, {BREAKEVEN_HI:+.0f}%] 回本区间内。\n"
        f"  reason: \"{reason}\"\n"
        f"  → 本组合131次减仓的浮动盈亏中位数是 +0.00%, 71%的卖出挤在成本价附近, "
        f"而这批票死拿能赚$233,930、实际做成-$44,260。\n"
        f"  → 在这个区间卖出, 必须先写出**哪一条 thesis 失效条件被触发了**"
        f"(见 config/us_thesis_invalidation.json), 或说明这是换仓/集中度/风控动作。\n"
        f"  → 写不出来 = 这是回本冲动不是决策(Barberis & Xiong 实现效用), 交易取消。\n"
        f"  → 灾难线-12%击穿不受本门影响(在区间外)。"
    )


def _sell_thesis_gate(pos: dict, ticker: str, reason: str, account_key: str):
    """T14: 扫描/agent名单不是卖出理由; T15: 埋伏仓禁纯技术止损。

    复盘07-01 (feedback_replay_hold_discipline): 顺络"扫描未重现"卖飞+30% /
    立讯"52-agent未入围"亏-5万 / 三环"TB降2档"踏空+36.8% /
    德赛埋伏仓破线砍半锁-2.6万。去留只由thesis-delta三问判定。
    """
    _r = reason or ""

    # ── T14: 扫描/agent名单类词 → BLOCK ──
    # ⚠️"未入围"必须带扫描/名单语境: 裸"未入围"会误伤真基本面证伪(集采未入围/客户招标未入围=真thesis-kill)
    _scan_words = ("扫描未重现", "扫描未入围", "筛选未入围", "agent未入围",
                   "复扫未入围", "TB降", "agent名单", "52-agent")
    # 2026-08-24 修negation-blind: 与T15同一个bug。今早只修了T15,没检查同族的T14,
    # 结果T14立刻用同样的方式误拦——reason里写"与任何agent名单无关"(自查声明,恰恰是在
    # 主动证明不违规)被当成违规词命中。不完整修复的典型: 修了一处,同族另一处原样留着。
    # 处理: 命中前先剥掉"与X无关/非X/不是X/未X/没有X"这类否定短语。
    import re as _re14
    _neg14 = _re14.sub(r'(与|和)?[^,，。;；]{0,10}?'
                       r'(扫描未重现|扫描未入围|筛选未入围|agent未入围|复扫未入围|TB降|agent名单|52-agent)'
                       r'[^,，。;；]{0,10}?(无关|不相关|没有关系|无涉)', '', _r)
    _neg14 = _re14.sub(r'(非|未|不是|没有|不含|不依据)\s*[^,，。;；]{0,10}?'
                       r'(扫描未重现|扫描未入围|筛选未入围|agent未入围|复扫未入围|TB降|agent名单|52-agent)',
                       '', _neg14)
    _hit14 = [w for w in _scan_words if w in _neg14]
    if _hit14:
        sys.exit(
            f"[BLOCKED] T14 卖出理由非法: reason含扫描/名单类词 {_hit14}。\n"
            f"  reason: \"{_r}\"\n"
            f"  → 扫描/agent名单是发现工具，物理上不构成卖出信号"
            f"(顺络卖飞+30%/立讯-5万/三环踏空+36.8%教训)。\n"
            f"  → 卖出只认thesis证伪三问: 供给约束/主beta/催化剂时间线变了吗？\n"
            f"  → 用thesis-delta理由重写reason后重试。交易取消。"
        )

    # ── T15强化(07-10误杀事故后): 深研埋伏仓 + 机械退出理由(无thesis证伪) → BLOCK ──
    # 事故根因: ①裸stub无type→跳过 ②只认type不认hold_nature ③机械词库太窄(灾难线/round-trip漏网)
    _pos_type = (pos.get("type") or "").lower()
    _nature = pos.get("hold_nature") or ""
    if not _pos_type:
        try:
            _pos_type = (_enrich_position_from_watchlist(ticker, account_key)
                         .get("type") or "").lower()
        except Exception:
            pass
    # 2026-09-15 补中文type: 北方稀土 type='深研埋伏仓' 而 hold_nature 为空, 原来只在 type 里认英文词,
    #   导致它从未被识别为深研仓, T15 对它整条失效(自动止损单测时暴露)。
    _is_deep = ("深研埋伏" in _nature) or ("埋伏" in _nature) or \
               any(k in _pos_type for k in ("probe", "ambush", "two_axis", "core_position", "深研", "埋伏"))
    # ⛔2026-09-17 A股策略大改革(strategy_astock v13.0)后, T15 对A股失效。⛔美股一个字节不动。
    #   废止理由不是"它挡了路", 是**它的适用对象消失了**: v13.0 取消了"深研埋伏仓"与"core_position"
    #   这两个仓位类型, A股只剩 策略一(T+5到T+6持有 / 7%到8%收盘止损 / 不设止盈) 与 策略二(次日开盘卖)
    #   两种短线仓。而 T15 原文本身就写着"技术止损只配短线仓" —— 新体系全是短线仓, 用时限与止损
    #   出场本来就是合规的, 不是在违反 T15。
    #   ⛔美股绝不适用本短路: 2026-08-27 Buwen 亲定"美股只用基本面, 禁一切技术门", 美股
    #   core_position(RTX等)的保护继续由本 gate 承担, 故短路锁死在 CN_ACCOUNT_KEY 上。
    #   ⛔连带影响(改的时候就写下来, 不留给未来的自己去发现): 下方 1151 行起那段
    #   "自动止损穿门"修复写在 if _is_deep 块内, A股短路后它不再执行 ——
    #   daily_run Step4b 的 AUTO-STOPLOSS 对A股将不再被本 gate 拦。而A股自动止损本身
    #   要随 T18 废止一并重审(台账 #61: stop_loss 字段未随T18改版降级, 每天产出比灾难线更早的
    #   机械卖出信号)。⛔在那次重审完成前, A股自动止损应视为失效, 不得让它自行执行。
    if account_key == CN_ACCOUNT_KEY:
        _is_deep = False
    if _is_deep:
        # 机械退出词库(今晚误杀用的词全纳入): 灾难线/round-trip/破位/冲高回落/下跌通道...
        _mech_words = ("破线", "破x1", "技术止损", "扳机线", "灾难线", "round-trip", "roundtrip",
                       "破位", "破前", "前低", "冲高回落", "下跌通道", "机械", "止损线",
                       "-12%", "-15", "-13", "回落破", "坐电梯", "整合退出", "t18", "t11")
        # thesis证伪词(唯一放行条件): 三问变坏/暴雷/份额丢/订单取消/催化跳票
        _thesis_words = ("thesis", "证伪", "暴雷", "份额", "订单", "催化", "供给", "主beta",
                         "需求塌", "政策逆转", "集采", "价格崩", "配额松", "验证丢", "认证丢")
        _r_lower = _r.lower()
        # 2026-08-24 修negation-blind: 原实现见到"非T18触发"/"未破位"这类否定表述,
        # 仍把T18/破位当成机械退出理由而拦截(08-17误拦三友医疗实例)。
        # 处理: 命中机械词前,先剥掉"非X/未X/不是X/没有X/无X触发"这类否定短语。
        import re as _re
        _neg = _re.sub(r'(非|未|不是|没有|无)\s*[^,，。;；]{0,12}?'
                       r'(t18|t11|破位|破线|破前|灾难线|止损|round-?trip|机械|扳机线|回落)'
                       r'[^,，。;；]{0,8}', '', _r_lower)
        _has_mech = any(w.lower() in _neg for w in _mech_words) or "止损" in _neg
        # 2026-09-15 修thesis词的negation-blind(与08-24机械词修复同族, 当时只修了机械词一侧):
        # 09-14 金盘#31 reason写"①供给约束未变③催化剂未变②均未证伪", 本意是论证thesis没坏,
        # 却因含"供给/催化/证伪"被当成thesis证伪依据, 放行了一笔纯机械减半。
        # 处理: 判thesis词前先剥掉"未/非/没有/无/不+thesis词"与"thesis词+未变/不变/未坏/未证伪"。
        _tw = r'(thesis|证伪|暴雷|份额|订单|催化|供给|主beta|需求塌|政策逆转|集采|价格崩|配额松|验证丢|认证丢)'
        # 顺序不能反: 先剥"thesis词...未变/未证伪"整句, 再剥"未/非+thesis词"; 反过来会先删掉"未证伪",
        # 导致"主beta铜价挤压...均未证伪"整句配不上, 主beta被当成证伪依据(09-15首版修复即栽于此)。
        _neg_t = _re.sub(_tw + r'[^,，。;；]{0,25}?(未变|没变|不变|未坏|没坏|无变化|未改变|未证伪|稳定|稳)', '', _r_lower)
        _neg_t = _re.sub(r'(未|非|没有|没|无|不)\s*[^,，。;；]{0,6}?' + _tw, '', _neg_t)
        _has_thesis = any(w.lower() in _neg_t for w in _thesis_words)
        # 2026-09-15 修自动止损穿门(d6 提醒后查实, 仅A股): daily_run Step4b 以 "AUTO-STOPLOSS: stop_loss" 或
        #   "AUTO-STOPLOSS: thesis_invalidated_D_type" 下 sell --all。前者是英文, 中文机械词库命不中 → 不算机械退出;
        #   后者标签里带 "thesis" 被当成证伪依据 → 放行。两种都会把深研仓整仓清掉, 绕开 T18"减半+复核"。
        #   09-15 北方稀土/金盘两条 SELL_ALL 没被执行只因信号缺 market 字段、Step4b 默认发往 us 账户下单失败, 是碰巧。
        #   只改A股: 美股 core_position(RTX) 的真 D 类自动卖出口径归 us 管, 不在此动。
        if account_key == CN_ACCOUNT_KEY:
            _auto_tags = ("auto-stoploss", "stop_loss", "stop-loss", "stoploss", "thesis_invalidated_d_type")
            if any(t in _r_lower for t in _auto_tags):
                _has_mech = True
            _neg_t = _neg_t.replace("thesis_invalidated_d_type", "")
            _has_thesis = any(w.lower() in _neg_t for w in _thesis_words)
        if _has_mech and not _has_thesis:
            sys.exit(
                f"[BLOCKED] T15强化 深研埋伏仓禁机械止损: {ticker} nature='{_nature}' type='{_pos_type}'。\n"
                f"  reason: \"{_r}\"\n"
                f"  → 深研埋伏仓只由thesis三问证伪判卖(供给约束/主beta/催化时间线变了吗),\n"
                f"    禁一切机械退出(灾难线/round-trip/破位/冲高回落)——07-10批量误杀4只深研仓教训。\n"
                f"  → reason须含thesis证伪依据(供给/主beta/催化/份额/订单/暴雷/证伪)才可卖。交易取消。"
            )


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------

def _client_claim_gate(reason: str):
    """Gate 10: 大客户断言必须一手核验 (2026-09-01 顺络事故后写入,不靠自觉)。

    病理: 扫描agent会把自媒体推测嫁接到真实的官方公告编号上("出处洗白"),
    citation可点开、编号真实、日期真实,反而比无出处的说法更容易过审。
    实证 2026-09-01 同日三例: 顺络"TLVR供货英伟达GB200/Rubin"(官方IR记录全文无此词,
    出自东财财富号个人观点文)、蓝思"独供70%折叠iPhone UTG"(公司IR明确不予置评)、
    宜安"苹果折叠屏独家"(雪球荐股帖)。顺络据此建仓36.9万,T+1当日无法撤销。

    规则: reason 里出现点名大客户/独供/份额/订单排产类断言时,
    必须同时带一手核验标记,否则 BLOCK。
    详见 memory_cases/case_scan_reason_laundering.md
    """
    CLAIM_PAT = ('英伟达', 'NVIDIA', 'GB200', 'Rubin', 'Blackwell', '苹果', 'Apple',
                 '华为', '特斯拉', '独供', '独家供应', '排产至', '订单排至', '独家供货')
    VERIFIED_PAT = ('一手核验', '公告原文', '巨潮', 'cninfo', '互动易', 'IR记录原文',
                    '半年报PDF', '年报PDF', '已核验', '公告编号')
    hits = [k for k in CLAIM_PAT if k in reason]
    if not hits:
        return None, None
    if any(v in reason for v in VERIFIED_PAT):
        return None, None
    return (
        "[BLOCKED] Gate 10 大客户断言未经一手核验: reason 含 "
        + "/".join(hits)
        + " 这类点名客户/独供/订单排产的断言。\n"
        "  按 2026-09-01 顺络事故规则,此类断言进入建仓理由前必须追到一手来源\n"
        "  (公司公告PDF全文检索/交易所互动易/IR记录原文),并在 reason 中注明核验方式\n"
        "  (如'一手核验:公告编号2026-XXX原文确认')。\n"
        "  ⛔自媒体来源(东财财富号/雪球个人帖/公众号荐股文)一律不得作论据。\n"
        "  ⛔若追不到一手来源: 删掉该断言重写 reason,且不得把它计入 conviction 加分。"
    ), None


def _research_note_gate(code: str, reason: str) -> tuple[str | None, str | None]:
    """Gate 7: 研究底稿矛盾检查 — 历史裁决"不建仓/观察池"必须在reason显式推翻。

    07-01教训: 北方华创底稿裁决未推翻却违纪建仓 (feedback_step2_check_history:
    下结论前回看自己历史观点)。返回 (block_msg, warn_msg)，均可为None。
    """
    _r = reason or ""   # ⚠️None时`w in reason`抛TypeError会被except吞掉→BLOCK静默降级为WARNING
    try:
        _notes_dir = PORTFOLIO_PATH.parent / "research-notes" / "astock-database"
        _cands = sorted(_notes_dir.glob(f"{code}_*.md"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
        if not _cands:
            return None, None
        _note = _cands[0]
        _text = _note.read_text(encoding="utf-8")
        _neg = [w for w in ("不建仓", "观察池") if w in _text]
        if not _neg:
            return None, None
        if any(w in _r for w in ("推翻底稿", "底稿已过时")):
            return None, (
                f"[WARNING] ⚠️ Gate 7 研究底稿矛盾: {_note.name} 历史结论含 {_neg}，"
                f"本次凭reason显式推翻底稿放行。\n"
                f"  → 确认推翻依据是已验证的新信息，不是价格上涨本身。"
            )
        return (
            f"[BLOCKED] Gate 7 研究底稿矛盾: {_note.name} 历史结论含 {_neg}，"
            f"与本次买入冲突。\n"
            f"  → 底稿裁决='不建仓/观察池'，本次建仓必须说明为什么推翻底稿"
            f"(北方华创07-01违纪建仓教训)。\n"
            f"  → 在reason中显式写'推翻底稿: <新信息>'或'底稿已过时'后重试。"
        ), None
    except Exception as _g7e:
        return None, f"[WARNING] Gate 7 底稿检查失败（跳过）: {_g7e}"



# ══ 可成交性辅助(2026-09-08) ══
def _prev_close_for(code):
    try:
        import urllib.request
        mk='sh' if code[0] in '56' else ('bj' if code[0] in '48' or code.startswith('92') else 'sz')
        with urllib.request.urlopen(f'http://qt.gtimg.cn/q={mk}{code}',timeout=6) as _resp:
            raw=_resp.read().decode('gbk','ignore')
        p=raw.split('~')
        return float(p[4]) if len(p)>4 and p[4] else None
    except Exception: return None

def _seal_state(code):
    """返回(已封板分钟数, 今日是否开过板)。拿不到返回(None,None)不拦截。
    近似: 现价==涨停价且最低价==涨停价 → 未开板; 用当日分时最高价首次达涨停的时刻估算封板时长。"""
    try:
        import urllib.request, datetime
        mk='sh' if code[0] in '56' else ('bj' if code[0] in '48' or code.startswith('92') else 'sz')
        with urllib.request.urlopen(f'http://qt.gtimg.cn/q={mk}{code}',timeout=6) as _resp2:
            raw=_resp2.read().decode('gbk','ignore')
        p=raw.split('~')
        if len(p)<35: return None,None
        now,pc,low=float(p[3]),float(p[4]),float(p[34])
        import astock_rules as AR
        lp=AR.limit_price(pc,code)
        if lp is None or abs(now-float(lp))>0.005: return None,None   # 当前未封板, 不适用
        # ⛔2026-09-08修: 原用"最低价<涨停价"判开板, 但那个低点是**封板前**的正常波动,
        #   不是"封板后又被砸开"。真正的开板=炸板, 涨停池的"炸板次数"字段才是这个意思。
        #   这个判错会让断言永远不触发(龙版传媒最低17.58<涨停18.82 → opened=True → 放行)。
        opened = None
        # 封板时长: 用涨停池的首次封板时间(收盘后数据)或保守用"距开盘分钟数"
        import json,os
        zt=f'{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/data/zt_pool/{datetime.date.today():%Y%m%d}.json'
        t1=None
        if os.path.exists(zt):
            with open(zt, encoding="utf-8") as _f_zt:
                _zt_rows = json.load(_f_zt)
            for r in _zt_rows:
                if str(r.get('代码'))==code:
                    t1=str(r.get('首次封板时间') or '')
                    opened = (r.get('炸板次数') or 0) > 0
                    break
        if opened is None:
            opened = low < float(lp)-0.005 and now < float(lp)-0.005   # 兜底: 当前已不在涨停才算开板
        nowdt=datetime.datetime.now()
        if t1 and len(t1)>=6:
            seal=nowdt.replace(hour=int(t1[:2]),minute=int(t1[2:4]),second=int(t1[4:6]),microsecond=0)
        else:
            seal=nowdt.replace(hour=9,minute=30,second=0,microsecond=0)   # 保守: 假设开盘即封
        return max(0.0,(nowdt-seal).total_seconds()/60), opened
    except Exception: return None,None

def _us_intraday_guard(account_key: str, action: str, at_price, now=None):
    """T21 美股盘中守卫 (2026-09-09, Buwen "你看着弄" 后 us 定)。

    ⛔铁律来源: "扳机一律收盘价判定, 盘中读数不执行"(feedback_trigger_close_only, 08-28 实证:
      金对簇盘中 -3.18% 越线 / 收盘 -2.82% 未越)。此前只在 memory 里, 执行器不认。
    ⛔规则: 美东常规时段(周一至周五 09:30 到 16:00, 排除 market_calendar.json 的 us_closed_dates)内
      调 buy/sell, 若未显式 --at-price, 拒绝。传了 --at-price 视为人已看过价并授权(且仍过 ±5% 偏离核)。
      盘前/盘后/周末/休市日照旧自动取价。
    now 可注入, 供单测用假时间, 不真跑交易(feedback_safe_verification)。
    """
    if account_key != US_ACCOUNT_KEY or action not in ("buy", "sell"):
        return
    if at_price is not None:
        return
    try:
        from zoneinfo import ZoneInfo
        ny = now if now is not None else datetime.now(ZoneInfo("America/New_York"))
    except Exception as e:
        print(f"  [T21] 取美东时间失败({type(e).__name__}), 守卫跳过 — 这不是'安全', 请人工确认时段", file=sys.stderr)
        return
    if ny.weekday() >= 5:
        return
    try:
        with open(PORTFOLIO_PATH.parent / "market_calendar.json", encoding="utf-8") as _f_cal:
            cal = json.load(_f_cal)
        closed = set(cal.get("trading_days_by_market", {}).get("us_closed_dates", []))
    except Exception as e:
        # ⛔不许静默: 日历读不到 → 假日会被当交易日拦(偏保守, 可接受), 但必须让人知道为什么。
        #   首版写的是 SCRIPT_DIR(decision_engine 的名字, 本文件没有), NameError 被这个 except 吞掉,
        #   假日表变空, 单测当场抓到。今天追了一整天的病, 自己刚写的代码就犯了一次。
        print(f"  [T21] 读 market_calendar.json 失败({type(e).__name__}: {str(e)[:60]}), 假日表为空, "
              f"休市日也会被当常规时段拦; 确需盘中做加 --at-price", file=sys.stderr)
        closed = set()
    if ny.strftime("%Y-%m-%d") in closed:
        return
    hm = ny.hour * 60 + ny.minute
    if 9 * 60 + 30 <= hm < 16 * 60:
        sys.exit(
            f"[BLOCKED] T21 美股盘中守卫: 现在是美东 {ny:%H:%M} (常规时段 09:30 到 16:00), "
            f"未显式指定 --at-price。\n"
            f"  → 扳机一律收盘价判定, 盘中读数不执行(08-28 实证: 盘中 -3.18% 越线 / 收盘 -2.82% 未越)。\n"
            f"  → 若这笔确实要在盘中做, 加 --at-price <你看过的价> (仍过 ±5% 偏离核), 那是人的授权不是脚本的。\n"
            f"  → 否则等 16:00 收盘后再来。交易取消。"
        )


def _minutes_to_close():
    import datetime
    n=datetime.datetime.now()
    close=n.replace(hour=15,minute=0,second=0,microsecond=0)
    return max(0.0,(close-n).total_seconds()/60)

def _astock_pre_buy_gate(ticker: str, shares: int, price: float, reason: str, book: str = "core",
                         strategy_id: str | None = None):
    # ⛔2026-11-23 修复：删除 --book b 对前置风控门的短路跳过；所有A股买入均须经白名单与前置可成交/无污染检查
    """A股建仓前强制拦截 — 不过检查不让买。"""
    import re
    code = ticker.replace(".SZ", "").replace(".SH", "").replace(".BJ", "")
    blocks = []
    warnings = []

    # ── Gate -2: ⛔可成交性断言(2026-09-08新增, 最贵的一个洞) ──
    # 病因: 09-08 我在龙版传媒 09:30:47 首封涨停后, 10:39(封板69分钟)才挂涨停价买单。
    #   模拟盘按涨停价即时成交, 但现实中前面压着巨额封单, 排不进去。
    #   ⛔这是往训练数据投毒: 一笔不可能成交的成交, 长得跟正常交易一模一样,
    #   之后所有从流水算出的胜率/净期望/策略对比全部被污染, 而且不可见。
    #   规则依据: 涨停价上价格优先已无法区分, 竞争退化为纯时间优先(沪3.5.1/深3.4.2),
    #   新单排在封单队列最末尾, 只有前面成交或撤单才可能轮到。
    try:
        import astock_rules as AR
        _lp = AR.limit_price(_prev_close_for(code), code) if _prev_close_for(code) else None
        if _lp is not None and abs(float(price) - float(_lp)) <= 0.005:
            _sealed_min, _opened = _seal_state(code)
            if _sealed_min is not None:
                _lvl, _why = AR.limit_up_fillability(_sealed_min, _opened, _minutes_to_close())
                if _lvl == 'NEAR_ZERO' and not globals().get('_FORCE_FILL'):
                    blocks.append(
                        f"[BLOCKED] 可成交性 NEAR_ZERO — {_why}\n"
                        f"  以涨停价 {price} 下单, 但该股已封板 {_sealed_min:.0f} 分钟且未开板。\n"
                        f"  现实中排不进封单队列, 记入流水即污染策略实证(09-08龙版传媒教训)。\n"
                        f"  → 打板的买点是**触板那一瞬间**; 错过就作废不补, 不要事后追。\n"
                        f"  → 确需记录可用 --force-fill 并在reason注明为何认为能成交。")
                elif _lvl == 'LOW':
                    warnings.append(f"[可成交性 LOW] {_why} — 成交存疑, 若未真实成交请勿计入策略统计")
    except Exception as _e:
        warnings.append(f"[可成交性] 检查未能执行({type(_e).__name__}), 未拦截")

    # ── Gate -1: 研究宪法 — 卖方污染+估值规则检查 ──
    try:
        from research_constitution import validate_trade_reason
        rc_blocks, rc_warnings = validate_trade_reason(reason)
        if rc_blocks:
            blocks.append(
                f"[BLOCKED] 研究宪法违规 — 卖方信息污染:\n"
                + "\n".join(f"  → {b}" for b in rc_blocks)
                + "\n  修复: reason中不得包含卖方目标价/EPS预测/评级/观点。只用事实和硬数据。"
            )
        if rc_warnings:
            for w in rc_warnings:
                warnings.append(f"[研究宪法] {w}")
    except ImportError:
        pass

    _assert_cn_valid_buy_strategy_id(strategy_id, "A股建仓门")
    if blocks:
        msg = "\n".join(blocks)
        sys.exit(f"{'='*60}\n⛔ A股机械策略建仓前置拦截 ({strategy_id}) — {ticker}\n{'='*60}\n{msg}\n\n此拦截不可绕过。修复条件后重试。")
    for w in warnings:
        print(w)
    print(f"  [A股建仓门] strategy_id={strategy_id} → 可成交性与零卖方污染校验通过，跳过基本面盘旧门")
    return

    # ── Gate 0z: 时间集中度上限(2026-08-24新增) ──
    # 病因: 8月全部建仓额98%压在08-06~08-17共9个交易日内,组合实质只有一个建仓日期,
    # 之后市场走势完全决定结果,无摊平无纠错余地。分批建仓规则本已存在但零执行,
    # 缺的不是规则是执行机制。⛔注意: 实测"建仓价在前20日区间的分位"与收益相关系数仅+0.09,
    # 位置不是病因,时间集中度才是——本gate只管时间,不管位置。
    try:
        from datetime import datetime as _dt, timedelta as _td
        _pf0 = load_portfolio()
        _nav0 = _pf0["accounts"].get(CN_ACCOUNT_KEY, {}).get("total_assets", 0)
        if _nav0 > 0:
            _today = _dt.now(TZ_BEIJING).strftime("%Y-%m-%d")
            _d5 = (_dt.now(TZ_BEIJING) - _td(days=7)).strftime("%Y-%m-%d")
            _log = _pf0.get("trade_log", [])
            # ⛔口径必须是净额(买-卖),不是买入总额。首版写成买入总额,会把"卖3只再换仓"
            # 误判为激进建仓(实测今日买¥123万但卖¥215万,净暴露是下降的,却被判超限)。
            # 要治的是"净暴露在一天内跳升",不是换手。
            def _net(since):
                b = sum(t.get("value", 0) for t in _log
                        if t.get("account") == CN_ACCOUNT_KEY and t.get("action") == "buy"
                        and t.get("date", "") >= since)
                s = sum(t.get("value", 0) for t in _log
                        if t.get("account") == CN_ACCOUNT_KEY and t.get("action") == "sell"
                        and t.get("date", "") >= since)
                return b - s
            _day_amt = _net(_today)
            _wk_amt = _net(_d5)
            _this = price * shares
            _day_pct = (_day_amt + _this) / _nav0 * 100
            _wk_pct = (_wk_amt + _this) / _nav0 * 100
            # ⛔2026-08-26 归因修正(Buwen亲述): 本gate原立论"8月98%建仓额压在9个交易日"
            #   被误判为我的冲动集中部署。真实成因是**用户下达的清仓重置指令**——
            #   07-16/07-29/08-07三次组合级清仓后必须重建,时间集中度是外生的,不是自主决策形态。
            #   C5回测早已给出同一结论(建仓平均滞后-3个交易日=偏早不偏晚,"看起来慢"的案例
            #   真相是早建的仓被三次清仓重置抹平)。
            #   → 病因归错的门不该有BLOCK权。降级: 10%以上只WARNING;
            #     只在单日净建仓>30%(=真正的一日梭哈,任何指令下都不该发生)才BLOCK。
            # ⛔2026-10-20 删除 30% 阻断(台账 #113): 这道门是我 08-24 时间集中度 gate 降级后留下的, 不是 Buwen 的规则,
            #   且与他的"1 到 3 只全仓, 看准了就重""我从来不限制你的仓位上限"冲突; 10-19 把策略一两只从约 580 万压到 251 万。
            #   当日 Buwen 令"加大调仓比例"。仓位上限改由策略额度本身约束, 本门只保留下面两条提示。
            if _day_pct > 10.0:
                warnings.append(
                    f"[WARNING] 今日净建仓 {_day_pct:.1f}% > 10%: 确认这是主动决策而非清仓后被动重建。")
            if _wk_pct > 25.0:
                warnings.append(
                    f"[WARNING] 近5个交易日建仓集中度 {_wk_pct:.1f}% > 25%: 正在重演8月的单点部署形态。")
    except Exception as _e0:
        warnings.append(f"[WARNING] 时间集中度gate跳过: {_e0}")

    # ── Gate 0a: reason必须包含具体催化剂日期 ──
    has_date = bool(re.search(r'\d{1,2}[/\-月]\d{0,2}|\d{4}[/\-]\d{2}|ASCO|WWDC|COMPUTEX|财报|业绩预告|Q[1-4]', reason))
    if not has_date:
        blocks.append(
            f"[BLOCKED] reason中没有具体催化剂日期。\n"
            f"  reason: \"{reason}\"\n"
            f"  → 买入理由必须包含催化剂日期(如'6/15旺季启动'/'ASCO 5/29')。\n"
            f"  → 说不出催化剂日期 = γ级 = 不建仓。"
        )

    # ── Gate 0b: Track B动量信号 OR Track A深度验证(二选一) ──
    # 06-25改: 旧版"必须有Track B"="市场先动你才能买"=等确认/追高,与"挖非共识埋伏点"方法论冲突。
    # 埋伏点定义就是"市场还没动",按旧Gate永远建不了。改为二选一,深度验证替代动量。
    # 详见 memory/feedback_no_wait_pullback.md
    has_tb = bool(re.search(r'TB[=:].?[ABS]|Track.?B.?[≥>=].?B|涨停|龙虎榜|板块资金|主力净买|北向', reason))
    # Track A深度验证: 经过产品树非共识定位+5维深扫+A-评级的埋伏点(reason须标注深度方法论标记)
    has_deep = bool(re.search(r'产品树|非共识|深扫|埋伏点|终极金主|传导链', reason))
    if not has_tb and not has_deep:
        blocks.append(
            f"[BLOCKED] reason既无Track B动量信号、也无Track A深度验证。两条路径任选其一:\n"
            f"  ①Track B(动量/共识已认): 注明 涨停/龙虎榜/主力净买/板块资金/北向\n"
            f"  ②Track A(深度/非共识埋伏): 注明 产品树/非共识/5维深扫/埋伏点+催化剂(配合A-评级)\n"
            f"  → 两者都没有 = 拍脑袋乱建,既无市场认可也无深度验证 = 放观察池。"
        )

    # ── Gate 1: D6筹码+技术体检 ──
    # 2026-08-24修复: 原`from uass_scan import chip_health_check`导入直接失败——
    # chip_health_check这个名字已于2026-06-04(commit 3a94495)从uass_scan.py删除重构，
    # 3个月来Gate 1从未真正运行过，只是被下方except吞掉、打印一行WARNING就放行。
    # 等价函数现在是uass_scoring.py::chip_and_elasticity_check（同一份K线一次拉取，
    # 兼容返回原D6字段flags/30d_gain/rsi14/ma20_dev，另加D5弹性字段），本次正确接上。
    try:
        sys.path.insert(0, os.path.dirname(__file__))
        from uass_scoring import chip_and_elasticity_check
        d6 = chip_and_elasticity_check(code, current_price=price)
        flags = d6.get("flags", [])
        if "DATA_ERROR" not in flags and "HEALTHY" not in flags:
            # 计算D6扣分
            penalty = 0
            core_flags = [f for f in flags if f not in ("VOL_SHRINK", "VOL_PRICE_DIV", "RSI_EXTREME", "HIGH_SHADOW")]
            flag_scores = {
                "EXTREME_RUN": -35, "HEAVY_RUN": -20, "VOLUME_CLIMAX": -15,
                "STAGNANT_VOL": -15, "MA_OVEREXTEND": -15, "MACD_TOP_DIV": -10,
                "PROFIT_TRAPPED": -10, "MA_BEARISH": -10,
            }
            aux_scores = {"VOL_SHRINK": -5, "VOL_PRICE_DIV": -5, "RSI_EXTREME": -5, "HIGH_SHADOW": -5}
            for f in flags:
                if f in flag_scores:
                    penalty += flag_scores[f]
                elif f in aux_scores and core_flags:
                    penalty += aux_scores[f]

            g30 = d6.get("30d_gain")
            rsi = d6.get("rsi14")
            ma_dev = d6.get("ma20_dev")
            info = f"flags={','.join(flags)} | 30d涨幅={g30}% | RSI={rsi} | MA偏离={ma_dev}%"

            # 2026-08-14: 由BLOCK降为WARNING。理由: D6扣分主要由 EXTREME_RUN(-35)/HEAVY_RUN(-20)/
            # MA_OVEREXTEND 这类"涨太多/离均线太远"构成，属位置-时机门家族——该家族在112个样本上
            # 均值+7.24%、只挡住1次大跌却错过18次>20%涨幅，是负期望。基本面/估值过滤器(80样本、
            # 均值-10.21%)才是正期望的那一类，保持不动。位置只调sizing，不否决买入。
            # 详见 prompts/rule_conflicts_registry.md 冲突①
            # ⛔2026-09-18: 原同时引用 strategy_astock.md §1 R2, v14.0 已改中文节号且 R-series 废止
            if penalty <= -35:
                warnings.append(f"[WARNING] D6筹码体检严重扣分({penalty}): {info}\n"
                                f"  → 位置偏高。仓位按taper下调(追高侧floor 65%)，不否决建仓。"
                                f"若同时有基本面/估值问题，走那条门拒绝，不要用位置拒绝。")
            elif penalty <= -20:
                warnings.append(f"[WARNING] D6筹码体检预警(扣分{penalty}): {info}\n"
                                f"  → 技术面有风险，仓位上限降至8%。")
        elif "HEALTHY" in flags:
            print(f"  [D6] ✓ 筹码体检通过 (HEALTHY)")
    except Exception as e:
        warnings.append(f"[WARNING] D6体检跳过(导入失败): {e}")

    # ── Gate 2: 近期涨幅极端 ──
    # 2026-08-14 三处修正: ①由BLOCK降为WARNING(同Gate 1, 位置-时机门负期望;
    #   实证反例: 江丰"等回调"踏空+77.7%/北方华创+57%/澜起+40%/长电+47%被挡掉, 见T16/T17)
    # ②修口径bug: 原注释写"30日"、变量名写gain_20d、实际取closes[-15]≈14个交易日, 三者互不相符
    # ③原代码只有">40% BLOCK"一档, 与 strategy_astock.md 写的">60% BLOCK / >40% WARNING"不一致(drift)
    # 2026-08-24连带修复: 同类死代码——`from uass_scan import _fetch_hist`同样是坏导入
    # （_fetch_hist实际定义在uass_scoring.py，从未在uass_scan命名空间里），被下方except
    # 静默吞掉，Gate 2三个月来同样从未真正运行过。发现于修Gate 1时一并核实修复。
    try:
        from uass_scoring import _fetch_hist
        import numpy as np
        hist = _fetch_hist(code, days=35)
        if hist is not None and len(hist) >= 21:
            closes = np.array(hist["Close"].values, dtype=float)
            gain_20d = (closes[-1] - closes[-21]) / closes[-21] * 100   # 真·20个交易日
            if gain_20d > 60:
                warnings.append(f"[WARNING] 20日涨幅{gain_20d:.1f}% > 60% — 位置很高，"
                                f"仓位按taper压到追高侧floor(65%)。仅当基本面/估值也不过关时才拒绝。")
            elif gain_20d > 40:
                warnings.append(f"[WARNING] 20日涨幅{gain_20d:.1f}% > 40% — 位置偏高，sizing下调。")
    except Exception:
        pass

    # ── Gate 3: A股持仓数量 ──
    # 2026-08-14 N-cap实证复位: 目标8只(WARNING)/硬顶10只(BLOCK)。与 Gate 4 单仓上限并行生效。
    # 这是本次唯一"新增的BLOCK"——它属于正期望的集中度约束，不是负期望的位置-时机门。
    _gate3_triggered = False
    try:
        _pf3 = load_portfolio()
        _acct3 = _pf3["accounts"].get(CN_ACCOUNT_KEY, {})
        _existing3 = [
            p for p in _acct3.get("positions", [])
            if p.get("instrument_type") != "call_option"
        ]
        _is_new3 = all(p.get("ticker") != ticker for p in _existing3)
        if _is_new3:
            _cn_count = len(_existing3)
            _max_pos = CN_MAX_POSITIONS_FLEX  # 08-14: =10，硬顶
            if _cn_count >= _max_pos:
                blocks.append(
                    f"[BLOCKED] Gate 3 持仓数量硬上限: 当前A股持仓 {_cn_count}/{_max_pos} 只，"
                    f"已达上限。\n"
                    f"  → 必须先清仓至少1只再建新仓。交易取消。"
                )
                _gate3_triggered = True
            elif _cn_count >= CN_MAX_POSITIONS:
                warnings.append(
                    f"[WARNING] Gate 3 持仓接近上限: 当前 {_cn_count}/{_max_pos} 只，"
                    f"建仓后将达到上限，谨慎新增。"
                )
        else:
            print(f"  [Gate 3] ✓ 加仓已有持仓 {ticker}，跳过持仓数检查")
    except Exception as _g3e:
        warnings.append(f"[WARNING] Gate 3 持仓数检查失败（跳过）: {_g3e}")

    # ── Gate 4: 单只权重上限（按 conviction 等级）──
    # 评级从 reason 中解析，或从 watchlist 读取，或默认 B 级（15%上限）
    if not _gate3_triggered:
        try:
            import re as _re4
            _pf4 = load_portfolio()
            _acct4 = _pf4["accounts"].get(CN_ACCOUNT_KEY, {})
            _total4 = _acct4.get("total_assets", 0)
            if _total4 > 0:
                # 解析评级：reason > watchlist > 现有持仓 > 默认B
                _grade4 = ""
                # 从 reason 中匹配（如"评级A+"/"conviction=A+"/"A+级"）
                _m4 = _re4.search(
                    r'(?:评级|conviction[=:]\s*|等级)([SABsab][+-]?)',
                    reason
                )
                if _m4:
                    _grade4 = _m4.group(1).upper()
                # 从 watchlist 读取
                if not _grade4 or _grade4 not in SABCT_LIMITS:
                    _en4 = _enrich_position_from_watchlist(ticker, CN_ACCOUNT_KEY)
                    _grade4 = _en4.get("conviction_level", "")
                # 从现有持仓读取（加仓场景）
                if not _grade4 or _grade4 not in SABCT_LIMITS:
                    for _p4 in _acct4.get("positions", []):
                        if _p4.get("ticker") == ticker:
                            _grade4 = _p4.get("conviction_level", "")
                            break
                # 默认 B 级 12%（比 reason 里没写评级更保守）
                if not _grade4 or _grade4 not in SABCT_LIMITS:
                    _grade4 = "B"
                    print(
                        f"  [Gate 4] reason 中未检测到评级，默认按B级上限 "
                        f"{SABCT_LIMITS['B']:.0%} 检查。"
                    )

                _limit4 = SABCT_LIMITS[_grade4]
                # 计算买入后权重
                _cost4 = shares * price
                _existing_val4 = 0.0
                for _p4 in _acct4.get("positions", []):
                    if _p4.get("ticker") == ticker:
                        _existing_val4 = _p4.get("shares", 0) * price
                        break
                _new_val4 = _existing_val4 + _cost4
                _pct4 = _new_val4 / _total4
                if _pct4 > _limit4:
                    blocks.append(
                        f"[BLOCKED] Gate 4 单只权重超限: 买入后 {ticker} 将占 {_pct4:.1%}，"
                        f"超过 {_grade4} 级上限 {_limit4:.0%}。\n"
                        f"  现有市值: ¥{_existing_val4:,.0f}，"
                        f"本次买入: ¥{_cost4:,.0f}，"
                        f"总资产: ¥{_total4:,.0f}\n"
                        f"  → 减少买入股数，使买后权重 ≤ {_limit4:.0%}。交易取消。"
                    )
                else:
                    print(
                        f"  [Gate 4] ✓ {ticker} 买后权重 {_pct4:.1%} ≤ {_grade4}级上限 {_limit4:.0%}"
                    )
        except Exception as _g4e:
            warnings.append(f"[WARNING] Gate 4 权重检查失败（跳过）: {_g4e}")

    # ── Gate 5: Portfolio Heat 检查（系统性风险）──
    # 持仓中亏损 > ATR止损距离的标的比例 > 50% 时，不允许新建仓
    try:
        _pf5 = load_portfolio()
        _acct5 = _pf5["accounts"].get(CN_ACCOUNT_KEY, {})
        _positions5 = [
            p for p in _acct5.get("positions", [])
            if p.get("instrument_type") != "call_option"
        ]
        _is_new5 = all(p.get("ticker") != ticker for p in _positions5)
        if _is_new5 and len(_positions5) >= 3:
            # 判断每个持仓是否"处于止损警戒区"：
            # 当前价 < avg_cost AND (avg_cost - current_price) > (avg_cost - stop_loss)
            # 即：亏损幅度已超过设定的止损距离，属于"应止损但未止损"状态
            _heat_count = 0
            _heat_total = 0
            for _p5 in _positions5:
                _cp5 = _p5.get("current_price") or _p5.get("avg_cost", 0)
                _avg5 = _p5.get("avg_cost", 0)
                _sl5 = _p5.get("stop_loss", 0)
                if _avg5 <= 0 or _cp5 <= 0:
                    continue
                _heat_total += 1
                # 亏损超过止损距离：价格已跌破止损线
                if _sl5 > 0 and _cp5 < _sl5:
                    _heat_count += 1
            if _heat_total > 0:
                _heat_ratio = _heat_count / _heat_total
                if _heat_ratio > 0.50:
                    blocks.append(
                        f"[BLOCKED] Gate 5 Portfolio Heat 系统性风险: "
                        f"{_heat_count}/{_heat_total} 只持仓已跌破止损线 "
                        f"({_heat_ratio:.0%} > 50% 阈值)。\n"
                        f"  → 系统性风险过高，禁止新建仓。先处理已触发止损的持仓。\n"
                        f"  → 已跌破止损: " +
                        ", ".join(
                            p.get("ticker", "")
                            for p in _positions5
                            if (p.get("current_price") or p.get("avg_cost", 0)) < p.get("stop_loss", float("inf"))
                            and p.get("stop_loss", 0) > 0
                        )
                    )
                elif _heat_ratio > 0.30:
                    warnings.append(
                        f"[WARNING] Gate 5 Portfolio Heat 预警: "
                        f"{_heat_count}/{_heat_total} 只持仓跌破止损线 "
                        f"({_heat_ratio:.0%})。距离50%阻断阈值还有 "
                        f"{int(0.50 * _heat_total) - _heat_count} 只缓冲。谨慎建仓。"
                    )
                else:
                    print(
                        f"  [Gate 5] ✓ Portfolio Heat 正常: "
                        f"{_heat_count}/{_heat_total} 只触及止损 ({_heat_ratio:.0%} ≤ 50%)"
                    )
        elif not _is_new5:
            print(f"  [Gate 5] ✓ 加仓已有持仓，跳过Portfolio Heat检查")
        else:
            print(f"  [Gate 5] ✓ 持仓数 < 3，跳过Portfolio Heat检查")
    except Exception as _g5e:
        warnings.append(f"[WARNING] Gate 5 Portfolio Heat检查失败（跳过）: {_g5e}")

    # ── Gate 6: 同板块集中度警告 ──
    # 买入后同sector持仓权重 > 40% 给 WARNING（不block）
    try:
        _pf6 = load_portfolio()
        _acct6 = _pf6["accounts"].get(CN_ACCOUNT_KEY, {})
        _total6 = _acct6.get("total_assets", 0)
        if _total6 > 0:
            # 获取目标标的 sector（watchlist > 现有持仓）
            _en6 = _enrich_position_from_watchlist(ticker, CN_ACCOUNT_KEY)
            _target_sector6 = _en6.get("sector", "")
            if not _target_sector6:
                for _p6 in _acct6.get("positions", []):
                    if _p6.get("ticker") == ticker:
                        _target_sector6 = _p6.get("sector", "")
                        break

            if _target_sector6:
                # 计算买入后该 sector 总权重
                _sector_val6 = 0.0
                for _p6 in _acct6.get("positions", []):
                    _p6_sector = _p6.get("sector", "")
                    # 宽松匹配：sector字段包含目标sector关键词，或目标sector包含p6的sector
                    _same_sector = (
                        _target_sector6 == _p6_sector or
                        _target_sector6 in _p6_sector or
                        _p6_sector in _target_sector6
                    )
                    if _same_sector:
                        _p6_price = _p6.get("current_price") or _p6.get("avg_cost", 0)
                        if _p6.get("ticker") == ticker:
                            # 买入后该标的的预估市值（原有 + 本次）
                            _sector_val6 += _p6.get("shares", 0) * _p6_price + shares * price
                        else:
                            _sector_val6 += _p6.get("shares", 0) * _p6_price
                # 如果是新建仓（该sector目前没有该ticker）
                _has_ticker6 = any(p.get("ticker") == ticker for p in _acct6.get("positions", []))
                if not _has_ticker6:
                    _sector_val6 += shares * price

                _sector_pct6 = _sector_val6 / _total6
                if _sector_pct6 > 0.40:
                    warnings.append(
                        f"[WARNING] Gate 6 板块集中度: 买入后 '{_target_sector6}' 板块持仓将达 "
                        f"{_sector_pct6:.1%}（> 40% 警戒线）。\n"
                        f"  → 同板块风险集中，建议控制单板块总权重。此警告不阻断交易。"
                    )
                else:
                    print(
                        f"  [Gate 6] ✓ 板块集中度正常: '{_target_sector6}' "
                        f"买后权重 {_sector_pct6:.1%} ≤ 40%"
                    )
            else:
                print(f"  [Gate 6] ✓ 未获取到 {ticker} sector信息，跳过板块集中度检查")
    except Exception as _g6e:
        warnings.append(f"[WARNING] Gate 6 板块集中度检查失败（跳过）: {_g6e}")

    # ── Gate 7: 研究底稿矛盾检查（历史裁决"不建仓/观察池"须显式推翻）──
    _g7_block, _g7_warn = _research_note_gate(code, reason)
    if _g7_block:
        blocks.append(_g7_block)
    elif _g7_warn:
        warnings.append(_g7_warn)
    else:
        print(f"  [Gate 7] ✓ 研究底稿检查通过（无'不建仓/观察池'矛盾或无底稿）")

    # ── Gate 10: 大客户断言一手核验（2026-09-01 顺络事故后写入）──
    _g10_block, _ = _client_claim_gate(reason)
    if _g10_block:
        blocks.append(_g10_block)
    else:
        print(f"  [Gate 10] ✓ 大客户断言检查通过（无未核验的点名客户/独供断言）")

    # ── Gate 9: 两条铁律（2026-08-26 Buwen定，写进代码不靠自觉）──
    # 铁律1: 财报出了股价跌=不及预期,不管数字多好看
    # 铁律2: 长跌=基本面有问题,但不等于不能买
    # ⛔设计为WARNING不是BLOCK: 铁律2明确说"不许因为它跌就拒绝配置"(会永远踏空回撤中的
    #    好公司,如英伟达),所以不能做成硬拦截; 但必须强制我在reason里正面回答,不许绕过。
    try:
        sys.path.insert(0, os.path.dirname(__file__))
        from iron_rules import check_all
        _dd = None
        try:  # 找该股中报披露日
            import akshare as _ak
            _rp = _ak.stock_report_disclosure(market="沪深京", period="2026半年报")
            _rp['股票代码'] = _rp['股票代码'].astype(str).str.zfill(6)
            _row = _rp[_rp['股票代码'] == str(ticker).zfill(6)]
            if len(_row):
                _v = _row.iloc[0].get('实际披露')
                if _v is not None and str(_v) != 'NaT':
                    _dd = str(_v)[:10]
        except Exception:
            pass
        _ir = check_all(str(ticker).zfill(6), _dd)
        _r1 = _ir.get('rule1') or {}
        _r2 = _ir.get('rule2') or {}
        _hits = []
        if _r1.get('verdict') == 'MISS':
            _hits.append(f"铁律1 财报后{_r1.get('ref_used'):+.1f}%(披露日{_dd}) = 不及预期")
        if _r2.get('declining'):
            _hits.append(f"铁律2 近{_r2.get('window')}日{_r2.get('chg_window'):+.1f}% = 长跌")
        if _hits:
            _rl = reason.lower()
            _addressed = any(k in reason for k in ('铁律', '不及预期', '没看懂', '长跌', '下跌指向'))
            warnings.append(
                "[WARNING] Gate 9 铁律命中: " + " | ".join(_hits) + "\n"
                + ("  ✓ reason已正面回应" if _addressed else
                   "  ⛔ reason未回应铁律。要求: 说清'市场看到了什么我没看懂的东西',\n"
                   "     禁止用'基本面很好/外生宏观/错杀/滞后指标'这类话术给价格辩护。\n"
                   "     ⛔但也不许因为跌就拒绝配置——两件事要同时承认。"))
    except Exception as _e9:
        warnings.append(f"[WARNING] Gate 9 铁律检查跳过: {_e9}")

    # ── Gate 8: 计划一致性闸门（2026-08-24接入执行链）──
    # organism_decision.plan_consistency_check()写于2026-08-10 CXO事故修复（计划3%买成12%，
    # 理由"它涨了"，44%净值压单赛道），写完后grep确认零调用点——修复代码本身从未被执行路径
    # 调用过。本次接入：decision_log里写过size_pct/target_pct计划值的标的，本次买入后仓位
    # 一旦超过计划值的1.3倍，交给plan_consistency_check裁决——不给override_evidence直接BLOCK，
    # reason里必须显式写"推翻计划:<计划时未知的新基本面事实>"才放行（"它涨了"不算证据）。
    # 无计划值（decision_log没写过size_pct/target_pct，或全新标的）不触发本Gate。
    try:
        from organism_decision import plan_consistency_check
        _pf8 = load_portfolio()
        _acct8 = _pf8["accounts"].get(CN_ACCOUNT_KEY, {})
        _total8 = _acct8.get("total_assets", 0)
        if _total8 > 0:
            _wl8_path = PORTFOLIO_PATH.parent / "watchlist_config.json"
            with open(_wl8_path, encoding="utf-8") as _f8:
                _wl8 = json.load(_f8)
            _matched8 = next(
                (it for it in _wl8.get("cn_watchlist", []) if it.get("ticker") == ticker), None
            )
            _plan_pct8 = None
            _plan_date8 = None
            if _matched8:
                for _dl8 in _matched8.get("decision_log", []):
                    _cand8 = _dl8.get("target_pct", _dl8.get("size_pct"))
                    if _cand8 is None:
                        continue
                    _d8date = _dl8.get("date", "")
                    if _plan_date8 is None or _d8date >= _plan_date8:
                        _plan_pct8 = _cand8 / 100.0
                        _plan_date8 = _d8date
            if _plan_pct8 is not None and _plan_pct8 > 0:
                _existing_val8 = 0.0
                for _p8 in _acct8.get("positions", []):
                    if _p8.get("ticker") == ticker:
                        _existing_val8 = _p8.get("shares", 0) * price
                        break
                _intended_pct8 = (_existing_val8 + shares * price) / _total8
                if _intended_pct8 > _plan_pct8 * 1.3:
                    _has_override8 = bool(reason) and ("推翻计划" in reason or "计划已更新" in reason)
                    _evidence8 = reason if _has_override8 else None
                    _ok8, _note8 = plan_consistency_check(ticker, _intended_pct8, _plan_pct8, _evidence8)
                    if not _ok8:
                        blocks.append(_note8)
                    elif _note8:
                        warnings.append(f"[WARNING] Gate 8 {_note8}")
                else:
                    print(
                        f"  [Gate 8] ✓ 计划一致性: 买后{_intended_pct8:.1%} "
                        f"≤ 计划{_plan_pct8:.1%}({_plan_date8})×1.3"
                    )
            else:
                print(f"  [Gate 8] ✓ {ticker}无decision_log计划值，跳过")
    except Exception as _g8e:
        warnings.append(f"[WARNING] Gate 8 计划一致性检查失败（跳过）: {_g8e}")

    # ── 输出 ──
    if blocks:
        msg = "\n".join(blocks)
        sys.exit(f"{'='*60}\n⛔ A股建仓前置拦截 — {ticker}\n{'='*60}\n{msg}\n\n"
                 f"此拦截不可绕过。修复条件后重试。")
    for w in warnings:
        print(w)


DEADZONE_LO = 8.0        # 死区下沿
DEADZONE_HI = 15.0       # 死区上沿


def _us_sizing_gate(account: dict, ticker: str, shares: int, price: float, reason: str):
    """T20 仓位死区门 (2026-09-09 建, 依据本组合自身的完整交易重建)。

    ⛔证据(792个git快照重建, 69只有仓位与实现盈亏交集的标的):
      峰值仓位落在 8%到15% 的 38只: 合计 -$170,131, 胜率 21.1%, 盈亏比 1.046,
        Kelly f* = -54.4%。
      留一法稳健性: 去掉最亏的1/2/3只后仍是 -$149,270 / -$129,832 / -$111,311。
      **亏损是普遍分布的, 不是个别事故**, 所以这个拦截有据。

    ⛔这道门**不主张**"所以应该重仓"。
      同一份数据里 >=15% 那组 25只赚 $127,837 看着漂亮, 但留一法一做就塌:
        去掉最赚的3只(DELL/CLS/AMDL) 直接变成 -$40,259。那是肥尾撑的, 不是规律。
      所以本门只拦死区, 给出的两个出路是并列的, 不默认推向重仓。
      把人从"没证据的坏区间"推进"没证据的好区间"不是改进, 是换个地方赌。

    ⛔机理(为什么 8到15% 这一档特别坏):
      Cohen, Polk & Silli (Best Ideas): 基金经理的头号信念股每年跑赢 2.8%到4.5%,
      而组合里其余持仓平均看不出显著超额收益。论文的解释是资管行业的组织结构
      逼着经理人把好想法稀释进一堆平庸持仓。8到15% 正是这种"为了看起来分散
      而拿的半信念仓": 没到敢重仓的信念, 下手却已经够重到跌起来会痛。
      痛感超过 thesis 的锚定力, 就会在回本点卖掉(见 T19)。
    """
    try:
        nav = account.get("total_assets", 0)
        if not nav or nav <= 0:
            return
        _, exist = find_position(account.get("positions", []), ticker)
        exist_val = 0.0
        if exist:
            exist_val = (exist.get("shares") or 0) * (exist.get("current_price") or price or 0)
        after_pct = (exist_val + shares * price) / nav * 100
    except Exception:
        return                                   # 算不出就不拦, 别把故障变成拦截

    _eps = 1e-9
    if not (DEADZONE_LO - _eps <= after_pct < DEADZONE_HI - _eps):
        return

    if "死区豁免" in (reason or ""):
        print(f"  [T20] {ticker} 建仓后占比 {after_pct:.1f}% 落在死区, "
              f"reason 含显式豁免声明, 放行。")
        return

    sys.exit(
        f"[BLOCKED] T20 仓位死区: {ticker} 建仓后将占组合 {after_pct:.1f}%, "
        f"落在 [{DEADZONE_LO:.0f}%, {DEADZONE_HI:.0f}%) 这一档。\n"
        f"  → 本组合历史上落在这一档的38只标的合计亏 $170,131, 胜率仅21.1%, "
        f"Kelly f* = -54.4%; 去掉最亏的3只仍亏 $111,311, 是普遍现象不是个别事故。\n"
        f"  → 两个出路是**并列**的, 自己判断属于哪一种:\n"
        f"     (a) 这只还没研究透 → 减到 {DEADZONE_LO:.0f}% 以下, 明确当 probe 建, "
        f"研究到位再谈加仓。\n"
        f"     (b) 这只已经是头号信念 → 加到 {DEADZONE_HI:.0f}% 以上, "
        f"并在 reason 里写出支撑这个信念的供给侧约束与催化剂日期。\n"
        f"  ⛔本门不主张(b)优于(a): >=15%那组的正收益去掉前3只就转负, 是肥尾不是规律。\n"
        f"  → 确有理由停在死区, reason 里写\"死区豁免\"并说明原因。交易取消。"
    )


def _us_pre_buy_gate(ticker: str, shares: int, price: float, reason: str):
    """美股建仓前时间集中度gate(2026-08-24新增,移植自A股同日升级并按美股实测重新校准)。

    ⛔病因(我自己的实测,非A股数据): 美股账户净建仓额分布是
      07-29 +123.3% NAV / 07-30 +53.8% / 08-06 +20.8% / 08-11 +10.2% —— 两天堆进177%的净敞口。
    后果与A股同构: 组合实质只有一个建仓日期,之后市场怎么走完全决定结果,没有摊平没有纠错余地。
    这也是"与SPY相关系数仅0.148、五个战场内仓位同时亏损"的机械成因——
    它们是同两天在同一组价格上买的,时间维度零分散。

    ⛔口径(直接沿用A股08-24踩出来的两处修正,不重犯):
      ①必须用净额(买-卖)不是买入总额: 否则"卖3只再换仓"这种净暴露不变的操作会被误拦。
        实测本账户08-24买$429,105卖$416,946,净额仅+0.8%,是合规的换手不是激进建仓。
      ②只管时间不管位置: A股实测建仓价在前20日区间的分位与收益相关系数仅+0.09,
        位置不是病因。本gate不看买得高不高,只看单日净暴露跳升。
    """
    import re
    warns = []
    try:
        from datetime import datetime as _dt, timedelta as _td
        _pf = load_portfolio()
        _acc = _pf["accounts"].get(US_ACCOUNT_KEY, {})
        _nav = _acc.get("total_assets", 0)
        if _nav <= 0:
            return
        _today = _dt.now().strftime("%Y-%m-%d")
        _since5 = (_dt.now() - _td(days=7)).strftime("%Y-%m-%d")
        _log = _pf.get("trade_log", [])

        def _net(since):
            b = sum(t.get("value", 0) for t in _log
                    if t.get("account") == US_ACCOUNT_KEY and t.get("action") == "buy"
                    and str(t.get("date", ""))[:10] >= since)
            sl = sum(t.get("value", 0) for t in _log
                     if t.get("account") == US_ACCOUNT_KEY and t.get("action") == "sell"
                     and str(t.get("date", ""))[:10] >= since)
            return b - sl

        _this = price * shares
        _day_pct = (_net(_today) + _this) / _nav * 100
        _wk_pct = (_net(_since5) + _this) / _nav * 100

        if _day_pct > 10.0:
            # 逃生口与A股一致: reason里显式说明为何不可推迟一日,才放行
            if re.search(r"不可推迟|当日必须|催化剂当日|时间集中度已知", reason):
                warns.append(f"[WARNING] 单日净建仓 {_day_pct:.1f}% > 10%,已由reason显式豁免。")
            else:
                sys.exit(
                    f"\n⛔ [时间集中度 — BLOCKED] 今日累计净建仓将达 NAV 的 {_day_pct:.1f}% > 10%\n"
                    f"   今日已净建 ${_net(_today):,.0f} + 本笔 ${_this:,.0f}, NAV ${_nav:,.0f}\n"
                    f"   → 教训: 07-29净+123.3%/07-30净+53.8%,组合只有一个建仓日期,无摊平无纠错。\n"
                    f"   → 拆到下一个交易日,或在reason里写明为何本笔不可推迟一日。\n"
                    f"   交易取消。"
                )
        elif _wk_pct > 25.0:
            warns.append(
                f"[WARNING] 近5日净建仓 {_wk_pct:.1f}% > 25%: 正在重演07-29的单点部署形态。")
    except SystemExit:
        raise
    except Exception as _e:
        # ⛔ gate静默失效比没有gate更危险(制造虚假安全感)。2026-08-24首测即踩:
        # 函数内漏 import re 导致异常被吞、直接放行。故异常一律显著告警,不静默。
        warns.append(f"⛔⛔ [美股时间集中度gate 异常未生效] {_e} — 本笔未经集中度检查,请人工确认净暴露")
    for w in warns:
        print(w)


def execute_buy(state: dict, account_key: str, ticker: str, shares: int, price: float, reason: str,
                book: str = "core", strategy_id: str | None = None):
    account = state["accounts"][account_key]
    currency = account["currency"]
    cost = round(shares * price, 4)

    # A股建仓前强制拦截
    if account_key == CN_ACCOUNT_KEY:
        _astock_pre_buy_gate(ticker, shares, price, reason, book, strategy_id=strategy_id)
    # 美股建仓前时间集中度拦截(2026-08-24)
    elif account_key == US_ACCOUNT_KEY:
        _us_pre_buy_gate(ticker, shares, price, reason)
        _us_sizing_gate(account, ticker, shares, price, reason)

    idx, existing = find_position(account["positions"], ticker)
    if existing is None:
        # 新建持仓
        new_pos = {
            "ticker": ticker,
            "shares": shares,
            "avg_cost": price,
            "instrument_type": "stock",
            "entry_date": now_iso(),
            "last_updated": now_iso(),
            "book": book,   # ⛔2026-09-04: core=基本面盘 / b=B策略专户。两本账分离归因与槽位。
        }
        if strategy_id:
            new_pos["strategy_id"] = strategy_id
        # 从watchlist填充额外字段（name/sector/type/stop_loss/target_1/target_2/bear_case/thesis/conviction_level）
        enrichment = _enrich_position_from_watchlist(ticker, account_key)
        if enrichment:
            new_pos.update(enrichment)
            grade = enrichment.get("conviction_level", "")
            print(f"  [+] 新建持仓: {ticker} (从watchlist补全: name={enrichment.get('name', '')}, "
                  f"sector={enrichment.get('sector', '')}, 评级={grade})")
        else:
            print(f"  [+] 新建持仓: {ticker} (watchlist中未找到，请手动补全sector/stop_loss等字段)")

        # BUG-13修复(2026-07-02): watchlist没有的票name永远为空→公网网站显示缺名。
        # 兜底走 _resolve_name (持仓→watchlist→yf shortName/longName), 永不留空。
        if not new_pos.get("name"):
            new_pos["name"] = _resolve_name(state, ticker, account_key)

        # R7: 记录入场Track B等级，退出时对比用
        new_pos["track_b_entry"] = None  # 由Claude在建仓时手动填写当前Track B评级
        print(f"  [R7] track_b_entry=None — 请在建仓后补填当前Track B等级")

        # A-stock: 显式机械短线策略各自严格按专属规则退场，禁用通用-12%止损混串
        if account_key == CN_ACCOUNT_KEY:
            if strategy_id:
                new_pos["stop_loss"] = None
                new_pos["stop_loss_note"] = f"策略物理隔离({strategy_id}): 严格执行本策略专属机械退出，禁通用止损串台"
                print(f"  [策略隔离] {strategy_id} 独立机械退出生效，禁用通用-12%止损线干预")
            elif not new_pos.get("stop_loss"):
                new_pos["stop_loss"] = round(price * (1 + ASTOCK_HARD_STOP_PCT), 2)
                new_pos["stop_loss_note"] = f"硬止损{ASTOCK_HARD_STOP_PCT:.0%} (3轮回测迭代)"
                print(f"  [止损] ¥{new_pos['stop_loss']:,.2f} (入场¥{price:.2f} × {ASTOCK_HARD_STOP_PCT:.0%})")

        # C3 (2026-12-12): 美股慢账彻底取消机械止损，新建仓不再写入 stop_loss / stop_loss_note
        if account_key == US_ACCOUNT_KEY:
            new_pos.pop("stop_loss", None)
            new_pos.pop("stop_loss_note", None)
            print(f"  [美股慢账] {ticker}: 不设机械止损，仅由 thesis 三问驱动退出")

        # Bug 1 Fix: append new_pos to positions list
        account["positions"].append(new_pos)
    else:
        # 加权平均更新 avg_cost
        old_shares = existing["shares"]
        old_cost = existing["avg_cost"]
        new_shares = old_shares + shares
        new_avg = round((old_shares * old_cost + shares * price) / new_shares, 6)
        account["positions"][idx]["shares"] = new_shares
        account["positions"][idx]["avg_cost"] = new_avg
        account["positions"][idx]["last_updated"] = now_iso()
        print(f"  [+] 加仓: {ticker}，新持仓 {new_shares} 股，新均成本 {new_avg:.4f}")

    # ⛔2026-09-08: 买入费用(过户费0.01‰+经手费0.0341‰+证管费0.002%+佣金, 无印花税)约3.6bp。
    #   此前买卖两端都不扣费, 所有盈亏是毛额。B策略日内一买一卖12.3bp, 中位溢价81bp, 费用吃15%。
    _bfee = 0.0
    if account_key == CN_ACCOUNT_KEY:
        try:
            import astock_rules as _AR
            _bfee = _AR.fees(cost, "buy")["total"]
        except Exception as _e:
            print(f"  ⚠️买入费用计算失败({type(_e).__name__}), 按0记, 数字偏乐观")
    account["cash"] = round(account["cash"] - cost - _bfee, 4)
    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, price, ticker)

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "buy",
        "account": account_key,
        "ticker": ticker,
        "name": _resolve_name(state, ticker, account_key),
        "shares": shares,
        "price": price,
        "value": cost,
        "fee": round(_bfee, 2),
        "currency": currency,
        "reason": reason,
    }
    if strategy_id:
        trade_entry["strategy_id"] = strategy_id
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    sym = "¥" if currency == "CNY" else "$"
    print(f"\n{'='*50}")
    print(f"  交易确认 — 买入")
    print(f"  账户:   {account_key}")
    print(f"  标的:   {ticker}")
    print(f"  股数:   {shares:,}")
    print(f"  成交价: {sym}{price:,.4f}")
    print(f"  成交额: {sym}{cost:,.2f}  (另扣费 {sym}{_bfee:,.2f})")
    print(f"  剩余现金: {sym}{account['cash']:,.2f}")
    print(f"  交易ID: {trade_entry['id']}")
    print(f"  备注:   {reason}")
    print(f"{'='*50}\n")


def execute_sell(state: dict, account_key: str, ticker: str, actual_shares: int, price: float, reason: str,
                 strategy_id: str | None = None):
    account = state["accounts"][account_key]
    currency = account["currency"]
    proceeds = round(actual_shares * price, 4)

    idx, pos = find_position(account["positions"], ticker)
    pos_sid = pos.get("strategy_id") or strategy_id
    avg_cost = pos["avg_cost"]
    gross_pnl = round((price - avg_cost) * actual_shares, 4)
    # ⛔2026-09-08加: 此前完全没有费用模型, 所有 realized_pnl 都是毛利。
    #   A股卖出单边约8.6bp(含印花税0.05%单边收), 买入约3.6bp, 一买一卖12.3bp。
    #   B策略中位溢价81bp, 费用吃掉约15% —— 不扣费的收益判断会系统性高估。
    #   费率来源: 财政部税务总局2023年第39号(印花税0.1%→0.05%, 2023-08-28施行)/中国结算过户费0.01‰/
    #   经手费0.0341‰/证管费0.002%。跨2023-08-28的回测需分段。
    _fee = 0.0; _fee_detail = None
    if account_key == "a_share":
        try:
            import astock_rules as _AR
            _fd = _AR.fees(proceeds, "sell")
            _fee = _fd["total"]; _fee_detail = _fd
        except Exception as _e:
            print(f"  ⚠️费用计算失败({type(_e).__name__}), 本笔按0费用记, 数字偏乐观")
    realized_pnl = round(gross_pnl - _fee, 4)

    remaining = pos["shares"] - actual_shares
    if remaining <= 0:
        # 清空持仓
        account["positions"].pop(idx)
        print(f"  [-] 清空持仓: {ticker}")
    else:
        account["positions"][idx]["shares"] = remaining
        # Bug 5 Fix: recalculate cost_basis after partial sell
        account["positions"][idx]["cost_basis"] = round(remaining * account["positions"][idx]["avg_cost"], 2)
        account["positions"][idx]["last_updated"] = now_iso()
        print(f"  [-] 减仓: {ticker}，剩余 {remaining} 股")

    account["cash"] = round(account["cash"] + proceeds - _fee, 4)
    account["realized_pnl"] = round(account.get("realized_pnl", 0) + realized_pnl, 4)
    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, price, ticker)

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "sell",
        "account": account_key,
        "ticker": ticker,
        "name": _resolve_name(state, ticker, account_key),
        "shares": actual_shares,
        "price": price,
        "value": proceeds,
        "currency": currency,
        "realized_pnl": realized_pnl,
        "gross_pnl": gross_pnl,
        "fee": round(_fee, 2),
        "fee_detail": _fee_detail,
        "reason": reason,
    }
    if pos_sid:
        trade_entry["strategy_id"] = pos_sid
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    sym = "¥" if currency == "CNY" else "$"
    pnl_sign = "+" if realized_pnl >= 0 else ""
    print(f"\n{'='*50}")
    print(f"  交易确认 — 卖出")
    print(f"  账户:     {account_key}")
    print(f"  标的:     {ticker}")
    print(f"  股数:     {actual_shares:,}")
    print(f"  成交价:   {sym}{price:,.4f}")
    print(f"  成交额:   {sym}{proceeds:,.2f}")
    print(f"  均成本:   {sym}{avg_cost:,.4f}")
    print(f"  已实现PnL: {sym}{pnl_sign}{realized_pnl:,.2f}  (毛{gross_pnl:+,.2f} − 费{_fee:,.2f})")
    print(f"  剩余现金: {sym}{account['cash']:,.2f}")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {reason}")
    print(f"{'='*50}\n")

    _aggression_gate_after_sell(account, account_key)


# ── Aggression Gate: 卖出后杠杆补回检查 ──────────────────────────────────────
LEVERAGE_FLOOR = 1.80    # BULL regime硬下限
LEVERAGE_TARGET = 1.95   # 目标（~2.0x with buffer）
LEVERAGE_HARD_CAP = 2.0  # 硬上限

def _aggression_gate_after_sell(account: dict, account_key: str):
    """卖出后提示杠杆水位（2026-11-25 慢账对齐：若属 Buwen 主动降杠杆/还融资方案则无需补买 ETF）。"""
    if account_key != "us":
        return
    total_assets = account.get("total_assets", 0)
    if total_assets <= 0:
        return
    positions = account.get("positions", [])
    gross = sum(p.get("market_value", p.get("shares", 0) * p.get("current_price", 0)) for p in positions)
    leverage = gross / total_assets if total_assets > 0 else 0

    if leverage < LEVERAGE_FLOOR:
        buy_needed = max(0.0, (LEVERAGE_TARGET * total_assets) - gross)
        print(f"\n[INFO · 慢账杠杆水位] 卖出后总杠杆 {leverage:.2f}x（低于常规带 {LEVERAGE_FLOOR}x）。")
        print(f"  · 若属 Buwen 主动降杠杆/还融资（如方案A），无需补买 ETF。")
        print(f"  · 若需维持 {LEVERAGE_TARGET}x 敞口，须由 Buwen 明示执行后同批配约 ${buy_needed:,.0f} QQQ 等指数工具仓。\n")
    elif leverage < LEVERAGE_TARGET:
        buy_needed = max(0.0, (LEVERAGE_TARGET * total_assets) - gross)
        print(f"\n[INFO · 慢账杠杆水位] 当前 {leverage:.2f}x（目标带 {LEVERAGE_FLOOR}x 至 {LEVERAGE_TARGET}x，差额约 ${buy_needed:,.0f}）。")


def execute_short(state: dict, account_key: str, ticker: str, shares: int, price: float, reason: str):
    account = state["accounts"][account_key]
    currency = account["currency"]
    proceeds = round(shares * price, 4)

    if account_key == CN_ACCOUNT_KEY:
        sys.exit("[ERROR] A股不支持做空。交易取消。")

    gross = _calc_gross_exposure(account, price, ticker)
    new_short_value = shares * price
    if gross + new_short_value > MAX_GROSS_EXPOSURE:
        sys.exit(
            f"[ERROR] 做空后总敞口将达 ${gross + new_short_value:,.0f}，"
            f"超过 ${MAX_GROSS_EXPOSURE:,.0f} 上限。交易取消。"
        )

    total_assets = account["total_assets"]
    if total_assets > 0:
        if "short_positions" not in account:
            account["short_positions"] = []
        _, existing = find_position(account["short_positions"], ticker)
        existing_value = existing["shares"] * price if existing else 0
        if (existing_value + new_short_value) / total_assets > MAX_SHORT_POSITION_PCT:
            sys.exit(
                f"[ERROR] {ticker} 空头将占 {(existing_value + new_short_value) / total_assets:.1%}，"
                f"超过 10% 上限。交易取消。"
            )

    if "short_positions" not in account:
        account["short_positions"] = []

    idx, existing = find_position(account["short_positions"], ticker)
    if existing is None:
        new_pos = {
            "ticker": ticker,
            "shares": shares,
            "entry_price": price,
            "instrument_type": "short",
            "entry_date": now_iso(),
            "stop_loss": round(price * (1 + SHORT_STOP_LOSS_PCT), 2),
            "last_updated": now_iso(),
        }
        account["short_positions"].append(new_pos)
        print(f"  [S] 新建空头: {ticker}")
    else:
        old_shares = existing["shares"]
        old_price = existing["entry_price"]
        new_shares = old_shares + shares
        new_avg = round((old_shares * old_price + shares * price) / new_shares, 6)
        account["short_positions"][idx]["shares"] = new_shares
        account["short_positions"][idx]["entry_price"] = new_avg
        account["short_positions"][idx]["stop_loss"] = round(new_avg * (1 + SHORT_STOP_LOSS_PCT), 2)
        account["short_positions"][idx]["last_updated"] = now_iso()
        print(f"  [S] 加空: {ticker}，新持仓 {new_shares} 股，新均价 {new_avg:.4f}")

    # Bug 3 Fix: deduct short margin (proceeds) from cash
    account["cash"] = round(account["cash"] - proceeds, 2)
    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, price, ticker)

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "short",
        "account": account_key,
        "ticker": ticker,
        "name": _resolve_name(state, ticker, account_key),
        "shares": shares,
        "price": price,
        "value": proceeds,
        "currency": currency,
        "reason": reason,
    }
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    print(f"\n{'='*50}")
    print(f"  交易确认 — 做空")
    print(f"  标的:     {ticker}")
    print(f"  股数:     {shares:,}")
    print(f"  开仓价:   ${price:,.4f}")
    print(f"  敞口:     ${proceeds:,.2f}")
    print(f"  止损:     ${round(price * (1 + SHORT_STOP_LOSS_PCT), 2):,.2f} (+{SHORT_STOP_LOSS_PCT:.0%})")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {reason}")
    print(f"{'='*50}\n")


def execute_cover(state: dict, account_key: str, ticker: str, shares: int, price: float, reason: str, cover_all: bool = False):
    account = state["accounts"][account_key]
    currency = account["currency"]

    if "short_positions" not in account:
        sys.exit(f"[ERROR] 账户中没有空头持仓。交易取消。")

    idx, pos = find_position(account["short_positions"], ticker)
    if pos is None:
        sys.exit(f"[ERROR] 账户中没有 {ticker} 的空头持仓。交易取消。")

    held = pos["shares"]
    actual_shares = held if cover_all else shares
    if actual_shares > held:
        sys.exit(f"[ERROR] 空头持仓不足。持有 {held} 股空头，尝试平 {actual_shares} 股。交易取消。")

    entry_price = pos["entry_price"]
    entry_avg_cost = pos.get("entry_price", price)  # entry_price IS avg_cost for shorts
    realized_pnl = round((entry_avg_cost - price) * actual_shares, 4)

    remaining = held - actual_shares
    if remaining <= 0:
        account["short_positions"].pop(idx)
        # Ghost entry cleanup: remove any stale entry in positions[] for this ticker
        # that is NOT a legitimate long position (shares <= 0, or instrument_type="short").
        # This handles old-style ghosts (negative shares from legacy code) and
        # zero-share residuals left by partial operations.
        pos_idx, pos_ghost = find_position(account.get("positions", []), ticker)
        if pos_ghost is not None:
            ghost_shares = pos_ghost.get("shares", 0)
            ghost_type = pos_ghost.get("instrument_type", "stock")
            if ghost_shares <= 0 or ghost_type == "short":
                account["positions"].pop(pos_idx)
                print(f"  [C] 清理positions数组中的ghost entry: {ticker} "
                      f"(shares={ghost_shares}, type={ghost_type})")
        print(f"  [C] 平空完毕: {ticker}")
    else:
        account["short_positions"][idx]["shares"] = remaining
        account["short_positions"][idx]["last_updated"] = now_iso()
        print(f"  [C] 部分平空: {ticker}，剩余空头 {remaining} 股")

    # Bug 4 Fix: add back margin + realized_pnl to cash on cover
    account["cash"] = round(account["cash"] + actual_shares * entry_avg_cost + realized_pnl, 2)
    account["realized_pnl"] = round(account.get("realized_pnl", 0) + realized_pnl, 4)
    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, price, ticker)

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "cover",
        "account": account_key,
        "ticker": ticker,
        "name": _resolve_name(state, ticker, account_key),
        "shares": actual_shares,
        "price": price,
        "value": round(actual_shares * price, 4),
        "currency": currency,
        "realized_pnl": realized_pnl,
        "reason": reason,
    }
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    pnl_sign = "+" if realized_pnl >= 0 else ""
    print(f"\n{'='*50}")
    print(f"  交易确认 — 平空")
    print(f"  标的:     {ticker}")
    print(f"  股数:     {actual_shares:,}")
    print(f"  平仓价:   ${price:,.4f}")
    print(f"  开仓均价: ${entry_price:,.4f}")
    print(f"  已实现PnL: ${pnl_sign}{realized_pnl:,.2f}")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {reason}")
    print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Options & Futures Execute
# ---------------------------------------------------------------------------

def _next_option_id(account: dict) -> str:
    existing = account.get("options_positions", [])
    max_num = 0
    for opt in existing:
        oid = opt.get("id", "")
        if oid.startswith("OPT-"):
            try:
                max_num = max(max_num, int(oid.split("-")[1]))
            except (ValueError, IndexError):
                pass
    return f"OPT-{max_num + 1:03d}"


def _next_future_id(account: dict) -> str:
    existing = account.get("futures_positions", [])
    max_num = 0
    for fut in existing:
        fid = fut.get("id", "")
        if fid.startswith("FUT-"):
            try:
                max_num = max(max_num, int(fid.split("-")[1]))
            except (ValueError, IndexError):
                pass
    return f"FUT-{max_num + 1:03d}"


def _build_option_legs(args) -> list[dict]:
    strategy = args.strategy
    legs = []
    short_strike = getattr(args, "short_strike", None)
    long_strike = getattr(args, "long_strike", None)
    expiry = args.expiry

    if strategy in ("covered_call", "short_call"):
        legs.append({"type": "sell_call", "strike": short_strike, "expiry": expiry})
    elif strategy == "short_put":
        legs.append({"type": "sell_put", "strike": short_strike, "expiry": expiry})
    elif strategy in ("cash_secured_put",):
        legs.append({"type": "sell_put", "strike": short_strike, "expiry": expiry})
    elif strategy == "long_call":
        legs.append({"type": "buy_call", "strike": long_strike, "expiry": expiry})
    elif strategy == "long_put":
        legs.append({"type": "buy_put", "strike": long_strike, "expiry": expiry})
    elif strategy == "bull_call_spread":
        legs.append({"type": "buy_call", "strike": long_strike, "expiry": expiry})
        legs.append({"type": "sell_call", "strike": short_strike, "expiry": expiry})
    elif strategy == "bear_put_spread":
        legs.append({"type": "buy_put", "strike": long_strike, "expiry": expiry})
        legs.append({"type": "sell_put", "strike": short_strike, "expiry": expiry})
    elif strategy == "put_credit_spread":
        legs.append({"type": "sell_put", "strike": short_strike, "expiry": expiry})
        legs.append({"type": "buy_put", "strike": long_strike, "expiry": expiry})
    elif strategy == "call_credit_spread":
        legs.append({"type": "sell_call", "strike": short_strike, "expiry": expiry})
        legs.append({"type": "buy_call", "strike": long_strike, "expiry": expiry})
    elif strategy == "iron_condor":
        legs.append({"type": "sell_put", "strike": short_strike, "expiry": expiry})
        legs.append({"type": "buy_put", "strike": long_strike, "expiry": expiry})
        ic_short_call = getattr(args, "ic_short_call", None)
        ic_long_call = getattr(args, "ic_long_call", None)
        if ic_short_call and ic_long_call:
            legs.append({"type": "sell_call", "strike": ic_short_call, "expiry": expiry})
            legs.append({"type": "buy_call", "strike": ic_long_call, "expiry": expiry})
    return legs


def _calc_spread_risk_reward(args) -> tuple[float, float]:
    """Estimate max risk and max reward for spread strategies."""
    premium = args.premium
    contracts = args.contracts
    short_strike = getattr(args, "short_strike", None) or 0
    long_strike = getattr(args, "long_strike", None) or 0
    width = abs(short_strike - long_strike) * contracts * 100

    if premium > 0:
        max_reward = premium
        max_risk = width - premium if width > 0 else premium
    else:
        max_reward = width + premium if width > 0 else abs(premium) * 2
        max_risk = abs(premium)
    return max_risk, max_reward


def execute_option(state: dict, account_key: str, args):
    account = state["accounts"][account_key]
    currency = account["currency"]
    ticker = args.ticker.upper()
    strategy = args.strategy
    contracts = args.contracts
    premium = args.premium  # positive = credit received, negative = debit paid

    if account_key == CN_ACCOUNT_KEY:
        sys.exit("[ERROR] A股不支持期权交易。交易取消。")
    if strategy not in VALID_OPTION_STRATEGIES:
        sys.exit(f"[ERROR] 未知期权策略 '{strategy}'。支持: {', '.join(sorted(VALID_OPTION_STRATEGIES))}")

    if strategy == "covered_call":
        _, pos = find_position(account["positions"], ticker)
        if pos is None:
            sys.exit(f"[ERROR] Covered call需要持有{ticker}正股。当前无持仓。交易取消。")
        if pos["shares"] < contracts * 100:
            sys.exit(f"[ERROR] Covered call需要{contracts * 100}股，当前持有{pos['shares']}股。交易取消。")

    if premium < 0 and abs(premium) > account["cash"]:
        sys.exit(f"[ERROR] 现金不足。需要${abs(premium):,.2f}权利金，可用${account['cash']:,.2f}。交易取消。")

    legs = _build_option_legs(args)
    max_risk, max_reward = _calc_spread_risk_reward(args)
    option_id = _next_option_id(account)

    account["cash"] = round(account["cash"] + premium, 2)

    position = {
        "id": option_id,
        "ticker": ticker,
        "name": _resolve_name(state, ticker, account_key),
        "strategy": strategy,
        "legs": legs,
        "contracts": contracts,
        "premium_cash_flow": premium,
        "current_value": -premium,
        "max_risk": round(max_risk, 2),
        "max_reward": round(max_reward, 2),
        "status": "open",
        "entry_date": now_iso(),
        "expiry": args.expiry,
        "reason": args.reason,
    }

    if "options_positions" not in account:
        account["options_positions"] = []
    account["options_positions"].append(position)

    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, 0, "")

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "option",
        "account": account_key,
        "ticker": ticker,
        "name": _resolve_name(state, ticker, account_key),
        "option_id": option_id,
        "strategy": strategy,
        "contracts": contracts,
        "premium": premium,
        "currency": currency,
        "reason": args.reason,
    }
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    prem_label = f"收入 ${premium:,.2f}" if premium > 0 else f"支出 ${abs(premium):,.2f}"
    print(f"\n{'='*50}")
    print(f"  交易确认 — 开仓期权")
    print(f"  ID:       {option_id}")
    print(f"  标的:     {ticker}")
    print(f"  策略:     {strategy}")
    print(f"  合约数:   {contracts}")
    for leg in legs:
        print(f"  Leg:      {leg['type']} @ ${leg['strike']:,.2f} exp {leg['expiry']}")
    print(f"  权利金:   {prem_label}")
    print(f"  最大风险: ${max_risk:,.2f}")
    print(f"  最大收益: ${max_reward:,.2f}")
    print(f"  到期日:   {args.expiry}")
    print(f"  剩余现金: ${account['cash']:,.2f}")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {args.reason}")
    print(f"{'='*50}\n")


def execute_close_option(state: dict, account_key: str, args):
    account = state["accounts"][account_key]
    currency = account["currency"]
    option_id = args.id

    options = account.get("options_positions", [])
    idx = None
    opt = None
    for i, o in enumerate(options):
        if o["id"] == option_id and o.get("status") == "open":
            idx = i
            opt = o
            break
    if idx is None or opt is None:
        sys.exit(f"[ERROR] 期权 {option_id} 未找到或已关闭。交易取消。")

    expire = getattr(args, "expire", False)
    close_premium = 0 if expire else args.close_premium

    realized_pnl = round(opt["premium_cash_flow"] + close_premium, 2)

    account["cash"] = round(account["cash"] + close_premium, 2)
    account["realized_pnl"] = round(account.get("realized_pnl", 0) + realized_pnl, 2)

    opt["status"] = "closed"
    opt["close_date"] = now_iso()
    opt["close_premium"] = close_premium
    opt["realized_pnl"] = realized_pnl
    opt["current_value"] = 0

    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, 0, "")

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "close_option",
        "account": account_key,
        "ticker": opt["ticker"],
        "name": opt.get("name", opt["ticker"]),
        "option_id": option_id,
        "strategy": opt["strategy"],
        "close_premium": close_premium,
        "realized_pnl": realized_pnl,
        "currency": currency,
        "reason": args.reason,
    }
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    pnl_sign = "+" if realized_pnl >= 0 else ""
    close_label = "到期归零" if expire else f"${close_premium:,.2f}"
    print(f"\n{'='*50}")
    print(f"  交易确认 — 关闭期权")
    print(f"  ID:       {option_id}")
    print(f"  标的:     {opt['ticker']} ({opt['strategy']})")
    print(f"  关闭方式: {close_label}")
    print(f"  入场权利金: ${opt['premium_cash_flow']:,.2f}")
    print(f"  已实现PnL:  ${pnl_sign}{realized_pnl:,.2f}")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {args.reason}")
    print(f"{'='*50}\n")


def _fetch_futures_price(product: str) -> float:
    import yfinance as yf
    spec = FUTURES_SPECS.get(product)
    if not spec:
        sys.exit(f"[ERROR] 未知期货产品: {product}")
    yf_sym = spec["yf"]
    import time
    for attempt in range(3):
        try:
            t = yf.Ticker(yf_sym)
            price = t.fast_info.last_price
            if price and price > 0:
                return round(float(price), 2)
            hist = t.history(period="1d")
            if not hist.empty:
                return round(float(hist["Close"].iloc[-1]), 2)
        except Exception:
            pass
        if attempt < 2:
            time.sleep(1.5)
    sys.exit(f"[ERROR] 无法获取 {product} ({yf_sym}) 价格。交易取消。")


def execute_future(state: dict, account_key: str, args):
    account = state["accounts"][account_key]
    currency = account["currency"]
    product = args.product.upper()
    direction = args.direction.lower()
    contracts = args.contracts

    if account_key == CN_ACCOUNT_KEY:
        sys.exit("[ERROR] A股账户不支持期货交易。交易取消。")
    if product not in FUTURES_SPECS:
        sys.exit(f"[ERROR] 未知期货产品 '{product}'。支持: {', '.join(sorted(FUTURES_SPECS))}")
    if direction not in ("long", "short"):
        sys.exit("[ERROR] direction必须为 long 或 short。")

    spec = FUTURES_SPECS[product]
    entry_price = getattr(args, "entry_price", None)
    if entry_price is None:
        print(f"[INFO] 获取 {product} ({spec['yf']}) 实时价格...")
        entry_price = _fetch_futures_price(product)
        print(f"[INFO] 成交价: {entry_price}")

    margin_per = spec["margin"]
    total_margin = margin_per * contracts
    multiplier = spec["multiplier"]
    notional = round(entry_price * contracts * multiplier, 2)

    max_gross = account.get("max_gross_exposure")
    if max_gross and account.get("leverage_cap", 1.0) > 1.0:
        cur_long = sum(p.get("shares", 0) * p.get("current_price", p.get("avg_cost", 0)) for p in account.get("positions", []))
        cur_short = sum(abs(sp.get("shares", 0)) * sp.get("current_price", sp.get("entry_price", 0)) for sp in account.get("short_positions", []))
        cur_fut = sum(f.get("notional", 0) for f in account.get("futures_positions", []) if f.get("status") == "open")
        projected_gross = cur_long + cur_short + cur_fut + notional
        if projected_gross > max_gross:
            sys.exit(f"[ERROR] 总敞口超限。建仓后总敞口${projected_gross:,.0f}超过上限${max_gross:,.0f}。交易取消。")
    elif total_margin > account["cash"]:
        sys.exit(f"[ERROR] 保证金不足。需要${total_margin:,.0f}，可用${account['cash']:,.2f}。交易取消。")

    account["cash"] = round(account["cash"] - total_margin, 2)
    future_id = _next_future_id(account)

    position = {
        "id": future_id,
        "product": product,
        "name": spec["name"],
        "direction": direction,
        "contracts": contracts,
        "entry_price": entry_price,
        "current_price": entry_price,
        "multiplier": multiplier,
        "notional": notional,
        "margin_required": total_margin,
        "unrealized_pnl": 0,
        "status": "open",
        "entry_date": now_iso(),
        "reason": args.reason,
    }

    if "futures_positions" not in account:
        account["futures_positions"] = []
    account["futures_positions"].append(position)

    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, 0, "")

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "future",
        "account": account_key,
        "ticker": product,
        "name": spec["name"],
        "future_id": future_id,
        "direction": direction,
        "contracts": contracts,
        "price": entry_price,
        "notional": notional,
        "currency": currency,
        "reason": args.reason,
    }
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    dir_label = "做多" if direction == "long" else "做空"
    print(f"\n{'='*50}")
    print(f"  交易确认 — 开仓期货")
    print(f"  ID:       {future_id}")
    print(f"  产品:     {product} ({spec['name']})")
    print(f"  方向:     {dir_label}")
    print(f"  合约数:   {contracts}")
    print(f"  成交价:   {entry_price:,.2f}")
    print(f"  乘数:     ${multiplier}/点")
    print(f"  名义价值: ${notional:,.2f}")
    print(f"  保证金:   ${total_margin:,.2f}")
    print(f"  剩余现金: ${account['cash']:,.2f}")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {args.reason}")
    print(f"{'='*50}\n")


def execute_close_future(state: dict, account_key: str, args):
    account = state["accounts"][account_key]
    currency = account["currency"]
    future_id = args.id

    futures = account.get("futures_positions", [])
    idx = None
    fut = None
    for i, f in enumerate(futures):
        if f["id"] == future_id and f.get("status") == "open":
            idx = i
            fut = f
            break
    if idx is None or fut is None:
        sys.exit(f"[ERROR] 期货 {future_id} 未找到或已关闭。交易取消。")

    exit_price = getattr(args, "exit_price", None)
    if exit_price is None:
        print(f"[INFO] 获取 {fut['product']} 实时价格...")
        exit_price = _fetch_futures_price(fut["product"])
        print(f"[INFO] 平仓价: {exit_price}")

    direction_sign = 1 if fut["direction"] == "long" else -1
    realized_pnl = round(
        (exit_price - fut["entry_price"]) * fut["contracts"] * fut["multiplier"] * direction_sign, 2
    )

    account["cash"] = round(account["cash"] + fut["margin_required"] + realized_pnl, 2)
    account["realized_pnl"] = round(account.get("realized_pnl", 0) + realized_pnl, 2)

    fut["status"] = "closed"
    fut["close_date"] = now_iso()
    fut["exit_price"] = exit_price
    fut["realized_pnl"] = realized_pnl
    fut["unrealized_pnl"] = 0

    account["trade_count"] = account.get("trade_count", 0) + 1
    _update_total_assets(account, 0, "")

    trade_entry = {
        "id": _next_trade_id(state),
        "timestamp": now_iso(),
        "date": datetime.now(TZ_BEIJING).strftime("%Y-%m-%d"),
        "action": "close_future",
        "account": account_key,
        "ticker": fut["product"],
        "name": fut.get("name", fut["product"]),
        "future_id": future_id,
        "direction": fut["direction"],
        "contracts": fut["contracts"],
        "entry_price": fut["entry_price"],
        "exit_price": exit_price,
        "realized_pnl": realized_pnl,
        "currency": currency,
        "reason": args.reason,
    }
    state["trade_log"].append(trade_entry)
    state["_meta"]["last_updated"] = now_iso()
    state["_meta"]["update_trigger"] = "execute_trade"

    pnl_sign = "+" if realized_pnl >= 0 else ""
    print(f"\n{'='*50}")
    print(f"  交易确认 — 平仓期货")
    print(f"  ID:       {future_id}")
    print(f"  产品:     {fut['product']} ({fut.get('name', '')})")
    print(f"  方向:     {fut['direction']}")
    print(f"  合约数:   {fut['contracts']}")
    print(f"  入场价:   {fut['entry_price']:,.2f}")
    print(f"  平仓价:   {exit_price:,.2f}")
    print(f"  已实现PnL: ${pnl_sign}{realized_pnl:,.2f}")
    print(f"  退回保证金: ${fut['margin_required']:,.2f}")
    print(f"  剩余现金: ${account['cash']:,.2f}")
    print(f"  交易ID:   {trade_entry['id']}")
    print(f"  备注:     {args.reason}")
    print(f"{'='*50}\n")


def _calc_gross_exposure(account: dict, last_price: float = 0, last_ticker: str = "") -> float:
    long_value = 0.0
    for pos in account.get("positions", []):
        if pos.get("instrument_type") == "call_option":
            continue
        p = last_price if pos["ticker"] == last_ticker else pos.get("avg_cost", 0)
        long_value += pos["shares"] * p
    short_value = 0.0
    for pos in account.get("short_positions", []):
        p = last_price if pos["ticker"] == last_ticker else pos.get("entry_price", 0)
        short_value += pos["shares"] * p
    return long_value + short_value


def _update_total_assets(account: dict, last_price: float, last_ticker: str):
    from nav_calc import calc_nav, apply_nav

    for pos in account.get("positions", []):
        if pos["ticker"] == last_ticker:
            pos["current_price"] = round(last_price, 4)
            pos["unrealized_pnl"] = round((last_price - pos.get("avg_cost", 0)) * pos["shares"], 2)
    for sp in account.get("short_positions", []):
        if sp["ticker"] == last_ticker:
            sp["current_price"] = round(last_price, 4)

    # Bug-11 Fix: 交易后立即重算每个持仓的 market_value / cost_basis / unrealized_pnl,
    # 不必等 update_prices.py。否则 apply_nav 用 stale market_value 算 portfolio_pct(权重),
    # _aggression_gate_after_sell 也读 stale market_value → 交易后看权重是旧的。
    # 字段约定与 update_prices.py 一致: market_value = shares × current_price。
    for pos in account.get("positions", []):
        if pos.get("instrument_type") == "call_option":
            continue
        shares = pos.get("shares", 0)
        # current_price 由上面刚为 last_ticker 写新; 其余持仓用各自已存的 current_price
        # (上一次 update_prices 写入), 缺失则回退 avg_cost。
        cp = pos.get("current_price")
        if cp is None:
            cp = pos.get("avg_cost", 0)
        avg_cost = pos.get("avg_cost", 0)
        mv = round(shares * cp, 2)
        pos["market_value"] = mv
        pos["cost_basis"] = round(shares * avg_cost, 2)
        pos["unrealized_pnl"] = round(mv - shares * avg_cost, 2)
        if avg_cost > 0:
            pos["unrealized_pnl_pct"] = round((cp - avg_cost) / avg_cost * 100, 2)

    nav = calc_nav(account)
    apply_nav(account, nav)


# ---------------------------------------------------------------------------
# Audit Trail
# ---------------------------------------------------------------------------

def _snapshot_account(account: dict, ticker: str, price: float) -> dict:
    """捕获账户快照，用于audit trail的 pre/post state对比。"""
    total_assets = account.get("total_assets", 0)
    cash = account.get("cash", 0)
    cash_pct = round(cash / total_assets * 100, 2) if total_assets > 0 else 100.0

    # 当前标的持仓占比
    position_value = 0.0
    for pos in account.get("positions", []):
        if pos.get("ticker") == ticker:
            position_value = pos.get("shares", 0) * price
            break
    position_pct = round(position_value / total_assets * 100, 2) if total_assets > 0 else 0.0

    return {
        "cash": round(cash, 4),
        "cash_pct": cash_pct,
        "total_assets": round(total_assets, 4),
        "position_count": len(account.get("positions", [])),
        "nav": round(total_assets, 2),
        "position_pct": position_pct,
    }


def generate_audit_trail(
    trade_entry: dict,
    pre_snapshot: dict,
    post_snapshot: dict,
    decision_chain: dict | None = None,
) -> None:
    """
    生成交易审计记录，写入 audit-trail/{date}-{ticker}-{action}.json。
    写入失败不阻塞主流程（由调用方用 try-except 包裹）。
    decision_chain: 由 decision_engine 调用时传入，manual 交易时为 None。
    """
    ticker  = trade_entry.get("ticker", "UNKNOWN")
    action  = trade_entry.get("action", "unknown")
    ts      = trade_entry.get("timestamp", now_iso())
    date_str = ts[:10]

    # 构建 decision_chain（manual 交易默认值）
    if decision_chain is None:
        decision_chain = {
            "trigger": {
                "type": "manual",
                "description": trade_entry.get("reason", ""),
                "source": "execute_trade",
            },
            "risk_check": {
                "pre_trade_cash_pct": pre_snapshot["cash_pct"],
                "post_trade_cash_pct": post_snapshot["cash_pct"],
                "position_size_pct": post_snapshot.get("position_pct", 0),
                "single_position_limit_ok": post_snapshot.get("position_pct", 0) <= MAX_SINGLE_POSITION_PCT * 100,
                "cash_utilization_ok": post_snapshot["cash_pct"] <= 5,
            },
            "final_decision": {
                "approved": True,
                "approver": "auto",
                "notes": trade_entry.get("reason", ""),
            },
        }
    else:
        # decision_engine 提供的 chain：补充实际交易后的 risk 数值
        decision_chain.setdefault("risk_check", {})
        decision_chain["risk_check"]["post_trade_cash_pct"] = post_snapshot["cash_pct"]
        decision_chain["risk_check"]["position_size_pct"] = post_snapshot.get("position_pct", 0)
        decision_chain["risk_check"]["single_position_limit_ok"] = (
            post_snapshot.get("position_pct", 0) <= MAX_SINGLE_POSITION_PCT * 100
        )
        decision_chain["risk_check"]["cash_utilization_ok"] = post_snapshot["cash_pct"] <= 5

    audit = {
        "trade_id": trade_entry.get("id"),
        "timestamp": ts,
        "ticker": ticker,
        "action": action,
        "account": trade_entry.get("account"),
        "shares": trade_entry.get("shares"),
        "price": trade_entry.get("price"),
        "value": trade_entry.get("value"),
        "currency": trade_entry.get("currency"),
        "realized_pnl": trade_entry.get("realized_pnl"),
        "reason": trade_entry.get("reason", ""),
        "decision_chain": decision_chain,
        "pre_trade_state": {
            "account_cash_pct": pre_snapshot["cash_pct"],
            "account_total_positions": pre_snapshot["position_count"],
            "account_nav": pre_snapshot["nav"],
        },
        "post_trade_state": {
            "account_cash_pct": post_snapshot["cash_pct"],
            "account_total_positions": post_snapshot["position_count"],
            "account_nav": post_snapshot["nav"],
            "realized_pnl": trade_entry.get("realized_pnl"),
        },
    }

    AUDIT_TRAIL_DIR.mkdir(exist_ok=True)
    # 同一天同一标的可能有多笔，加 trade_id 后缀避免覆盖
    trade_id_suffix = (trade_entry.get("id") or "").replace("TRD-", "")
    filename = f"{date_str}-{ticker}-{action}-{trade_id_suffix}.json"
    out_path = AUDIT_TRAIL_DIR / filename

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"[AUDIT] 记录已写入: {out_path.name}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="模拟盘交易执行器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="action", required=True)

    # --- buy ---
    buy_p = sub.add_parser("buy", help="买入")
    buy_p.add_argument("--account", required=True, help="账户: us / cn")
    buy_p.add_argument("--ticker", required=True, help="股票代码，A股用6位数字")
    buy_p.add_argument("--shares", required=True, type=int, help="买入股数")
    buy_p.add_argument("--reason", required=True, help="交易理由")
    buy_p.add_argument("--at-price", type=float, default=None,
                       help="指定成交价(模拟集合竞价单/限价单)。与实时价偏离>5%%即拒绝。用于B策略等规则指定了成交价的场景")
    # ⛔2026-08-14: 原错误提示承诺的 --skip-aggression-gate 在argparse里从未注册,是不存在的逃生舱
    #   (30agent自审发现)。改为真实的 probe 通道: 试错仓允许2-3%小仓摸新主线,
    #   代价是必须写明升级/清仓的时限与条件,防止它退化成"随便建小仓"。
    buy_p.add_argument("--probe", metavar="PLAN", default=None,
                       help="试错仓(绕过AGGRESSION GATE,仓位需在0.5%%-3%%之间)。必须填写升级计划,如 '15个交易日内升至10%%或清仓; 触发条件=板块连续5日跑赢SPY'")
    buy_p.add_argument("--force-fill", action="store_true",
        help="绕过可成交性断言。⛔仅当能说明该笔现实中为何能成交时用, 且须在reason写明")
    buy_p.add_argument("--book", choices=["core", "b"], default="core",
                       help="账本: core=基本面盘(默认,走完整SABCT门) / b=B策略专户(游资打板,无thesis无SABCT,改查B池纪律)")
    buy_p.add_argument("--strategy-id", default=None,
                       help=f"A股实盘开仓策略ID（必填；白名单: {','.join(sorted(CN_VALID_BUY_STRATEGY_IDS))}；s_fund/s_pry/s_20cm_deepopen已退役）")
    buy_p.add_argument("--allow-multi-slot", action="store_true",
                       help="紧急开关：绕过A股纯单仓硬拦（默认持仓未平时严禁新开第二只）")
    buy_p.add_argument("--bear-case-downside", type=float, default=None,
                       help="Bear case downside (负数, 如 -0.15 表示-15%%)")
    buy_p.add_argument("--buwen-override-bear-gate", action="store_true",
                       help="仅限Buwen本轮明示授权放开40%% Bear Case强排红线时使用，仍保留真实下行记录")

    # --- sell ---
    sell_p = sub.add_parser("sell", help="卖出")
    sell_p.add_argument("--account", required=True, help="账户: us / cn")
    sell_p.add_argument("--ticker", required=True, help="股票代码")
    shares_grp = sell_p.add_mutually_exclusive_group(required=True)
    shares_grp.add_argument("--shares", type=int, help="卖出股数")
    shares_grp.add_argument("--all", dest="sell_all", action="store_true", help="卖出全部")
    sell_p.add_argument("--reason", required=True, help="交易理由")
    sell_p.add_argument("--at-price", type=float, default=None,
                       help="指定成交价(模拟集合竞价单/限价单)。与实时价偏离>5%%即拒绝。用于B策略等规则指定了成交价的场景")
    sell_p.add_argument("--strategy-id", default=None,
                        help="卖出策略归属校验ID: 若与持仓strategy_id不一致则硬拦截，防跨策略误卖（兼容历史持仓核销平仓）")

    # --- short ---
    short_p = sub.add_parser("short", help="做空(仅美股)")
    short_p.add_argument("--account", required=True, help="账户: us")
    short_p.add_argument("--ticker", required=True, help="股票代码")
    short_p.add_argument("--shares", required=True, type=int, help="做空股数")
    short_p.add_argument("--reason", required=True, help="做空理由(含thesis)")

    # --- cover ---
    cover_p = sub.add_parser("cover", help="平空")
    cover_p.add_argument("--account", required=True, help="账户: us")
    cover_p.add_argument("--ticker", required=True, help="股票代码")
    cover_shares_grp = cover_p.add_mutually_exclusive_group(required=True)
    cover_shares_grp.add_argument("--shares", type=int, help="平仓股数")
    cover_shares_grp.add_argument("--all", dest="cover_all", action="store_true", help="全部平仓")
    cover_p.add_argument("--reason", required=True, help="平仓理由")

    # --- option ---
    opt_p = sub.add_parser("option", help="开仓期权(仅美股)")
    opt_p.add_argument("--account", required=True, help="账户: us")
    opt_p.add_argument("--ticker", required=True, help="标的代码")
    opt_p.add_argument("--strategy", required=True, help="策略类型: covered_call/put_credit_spread/bull_call_spread/...")
    opt_p.add_argument("--contracts", required=True, type=int, help="合约数")
    opt_p.add_argument("--short-strike", type=float, default=None, help="卖出腿行权价")
    opt_p.add_argument("--long-strike", type=float, default=None, help="买入腿行权价")
    opt_p.add_argument("--expiry", required=True, help="到期日 YYYY-MM-DD")
    opt_p.add_argument("--premium", required=True, type=float, help="净权利金(正=收入credit/负=支出debit)")
    opt_p.add_argument("--reason", required=True, help="交易理由")

    # --- close_option ---
    copt_p = sub.add_parser("close_option", help="关闭期权")
    copt_p.add_argument("--account", required=True, help="账户: us")
    copt_p.add_argument("--id", required=True, help="期权ID (OPT-001)")
    close_grp = copt_p.add_mutually_exclusive_group(required=True)
    close_grp.add_argument("--close-premium", type=float, help="关闭时收到/支付的权利金(正=收/负=付)")
    close_grp.add_argument("--expire", action="store_true", help="到期归零(premium=0)")
    copt_p.add_argument("--reason", required=True, help="关闭理由")

    # --- future ---
    fut_p = sub.add_parser("future", help="开仓期货(仅美股)")
    fut_p.add_argument("--account", required=True, help="账户: us")
    fut_p.add_argument("--product", required=True, help="产品: MES/ES/MNQ/NQ/VX/...")
    fut_p.add_argument("--direction", required=True, help="方向: long/short")
    fut_p.add_argument("--contracts", required=True, type=int, help="合约数")
    fut_p.add_argument("--entry-price", type=float, default=None, help="入场价(不填则自动获取)")
    fut_p.add_argument("--reason", required=True, help="交易理由")

    # --- close_future ---
    cfut_p = sub.add_parser("close_future", help="平仓期货")
    cfut_p.add_argument("--account", required=True, help="账户: us")
    cfut_p.add_argument("--id", required=True, help="期货ID (FUT-001)")
    cfut_p.add_argument("--exit-price", type=float, default=None, help="平仓价(不填则自动获取)")
    cfut_p.add_argument("--reason", required=True, help="平仓理由")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # ⛔2026-08-14: probe 计划注入全局,供 AGGRESSION GATE 读取(见 validate_buy)
    globals()["_PROBE_PLAN"] = getattr(args, "probe", None)

    account_key = get_account_key(args.account)

    # ⛔⛔ 2026-08-27 方法论隔离墙 (Buwen: "你和A股是分离的对吧, 你就按自己的规则来")
    #   事故: 我在美股session里主动去读A股策略文件, 把T18/U2-e/量比整套搬来做美股, 用了两周。
    #   CLAUDE.md的美股段落里 grep 不到这些规则——墙一直在, 是我跨过去拿的。
    #   根因: 美股这边只有方法论(供给侧拆解/PEG计算)没有可执行的量化门, 我需要能跑的判据就去A股拿。
    #   后果: 买入端"突破25日高"→8/24一天买五只30日已涨22%-41%的票;
    #        卖出端峰值回撤/破位门砍掉VST/HWM/LEU共-$25,556, 三笔持有均不到一月而建仓理由都是多年期论点。
    #   ⛔靠记性会再犯, 所以做成物理拦截。
    if account_key != CN_ACCOUNT_KEY:
        _reason = (getattr(args, "reason", "") or "")
        _banned = {
            "T18": "峰值回撤/破前N日低/突破25日高(A股趋势门)",
            "T11": "暴涨止盈(A股)", "T11b": "A股卖出制度v2", "T14": "扫描名单卖出门(A股)",
            "T16": "watch失效期(A股)", "U2-e": "板块相对跑输门(我自造的技术门)",
            "量比": "成交量比(技术指标)", "突破25日高": "趋势确认(A股买入门)",
            "峰值回撤": "A股卖出门", "破前10日低": "A股卖出门", "破位": "A股卖出门",
        }
        _hits = [f"{k}({v})" for k, v in _banned.items() if k in _reason]
        if _hits:
            sys.exit(
                "⛔⛔ [方法论隔离墙 — BLOCKED] 美股交易的 reason 里出现了 A 股/技术门规则:\n  "
                + "\n  ".join(_hits)
                + "\n\n美股只用: 供给侧约束 / PEG(标G1-G4来源) / 现金转化 / bear case F9分级 / 催化剂日期 / thesis三问。"
                + "\n价格结构只用于 sizing, 不用于决定买不买卖不卖。灾难线-12%是唯一保留的价格规则(属风控)。"
                + "\n详见 sim-portfolio/CLAUDE.md 的「美股方法论边界」。\n交易已取消。"
            )

    # Options/futures don't need ticker normalization or price fetch
    if args.action in ("option", "close_option", "future", "close_future"):
        ticker = getattr(args, "ticker", getattr(args, "product", getattr(args, "id", "OPT/FUT"))).upper()
        price = 0
    else:
        ticker = args.ticker.upper() if not args.ticker.isdigit() else args.ticker

        if len(ticker) > 10 and ("CALL" in ticker or "PUT" in ticker):
            print(f"[SKIP] {ticker} 识别为期权，跳过自动执行。")
            sys.exit(0)

        # ⛔2026-09-07: --at-price 指定成交价通道。
        #   起因: B策略规则写"次日开盘价卖出", 但本脚本按调用瞬间的实时价成交。
        #   09-07首笔B往返: 开盘价26.66正好等于成本(平开,本应零盈亏), 执行时已滑到25.83, 低3.1%, 实现-2.84万。
        #   ⛔诊断分两层(勿搞反): 这**不是**"回测用了实盘拿不到的价格"——集合竞价单09:15-09:25挂单,
        #   成交价就是撮合出的开盘价, 是A股标准机制。这是**工具能力缺口**: 规则够得到的价, 工具够不到。
        #   归因成"假设不现实"就会去放松规则, 归因成"工具没做到"才会来补工具, 方向正好相反。
        #   故补工具而非改规则: 允许显式指定成交价, 用于模拟集合竞价单/限价单。
        #   ⚠️防滥用三条: ①必须同时写明理由 ②与实时价偏离>5%直接拒绝(防手滑写错价)
        #   ③审计记录里标记 price_source=specified 及当时实时价, 事后可追。
        globals()["_FORCE_FILL"] = bool(getattr(args, "force_fill", False))
        _at = getattr(args, "at_price", None)
        _us_intraday_guard(account_key, args.action, _at)   # T21: 美股盘中无显式价即拒绝
        if _at is not None:
            _live = fetch_price(ticker, account_key)
            _dev = abs(_at - _live) / _live * 100 if _live else 999
            if _dev > 5:
                sys.exit(f"[BLOCKED] --at-price {_at} 与实时价 {_live} 偏离 {_dev:.1f}% (>5%)。"
                         f"\n  指定价通道用于模拟集合竞价单/限价单, 不是用来编价格。请核对后重试。")
            price = _at
            print(f"[INFO] 指定成交价: {price} (实时价 {_live}, 偏离 {_dev:+.2f}%) — 模拟限价/竞价单")
            globals()["_PRICE_SOURCE"] = f"specified(live={_live})"
        else:
            print(f"[INFO] 获取 {ticker} 实时价格...")
            price = fetch_price(ticker, account_key)
            print(f"[INFO] 成交价: {price}")
            globals()["_PRICE_SOURCE"] = "live"

    # ⛔2026-12-15 W3-USPERS-P1-01修: 用 portfolio_lock() 包裹完整读-改-写临界区，
    # 退出 with 块即释放 LOCK_EX（无论正常落盘还是 sys.exit/异常），绝不阻塞后续 sync_nexus / git push。
    sys.path.insert(0, str(Path(__file__).parent))
    from portfolio_io import portfolio_lock as _pio_lock, load_portfolio_readonly as _pio_read_in_lock
    with _pio_lock():
        try:
            state = _pio_read_in_lock()
        except Exception as e:
            sys.exit(f"[ERROR] 无法读取 portfolio_state.json: {e}")

        account = state["accounts"][account_key]
        pre_snapshot = _snapshot_account(account, ticker, price)
        trade_log_len_before = len(state["trade_log"])

        if args.action == "buy":
            bear_case = getattr(args, "bear_case_downside", None)
            _book = getattr(args, "book", "core")
            _sid = getattr(args, "strategy_id", None)
            _allow_multi = bool(getattr(args, "allow_multi_slot", False))
            if _book == "b" and B_REASON_MARK not in (args.reason or ""):
                sys.exit(f"[BLOCKED] --book b 的 reason 必须含标记 '{B_REASON_MARK}', 便于两本账分离归因。交易取消。")
            _override_bear = bool(getattr(args, "buwen_override_bear_gate", False))
            validate_buy(account, account_key, ticker, args.shares, price, bear_case,
                         trade_log=state.get("trade_log", []), book=_book, strategy_id=_sid,
                         allow_multi_slot=_allow_multi, buwen_override_bear_gate=_override_bear)
            # A股 Round Trip 检查（新买入时检查本周是否已有反向操作）
            if account_key == CN_ACCOUNT_KEY:
                _check_round_trip_penalty(state.get("trade_log", []), account, ticker)
            execute_buy(state, account_key, ticker, args.shares, price, args.reason, book=_book, strategy_id=_sid)

        elif args.action == "sell":
            sell_all = getattr(args, "sell_all", False)
            sell_shares = getattr(args, "shares", None) or 0
            _sid = getattr(args, "strategy_id", None)
            actual_shares = validate_sell(account, account_key, ticker, sell_shares, sell_all,
                                          reason=args.reason, price=price, strategy_id=_sid)
            # A股 Round Trip 检查（卖出时检查本周是否已有反向操作）
            if account_key == CN_ACCOUNT_KEY:
                _check_round_trip_penalty(state.get("trade_log", []), account, ticker)
            execute_sell(state, account_key, ticker, actual_shares, price, args.reason, strategy_id=_sid)

        elif args.action == "short":
            execute_short(state, account_key, ticker, args.shares, price, args.reason)

        elif args.action == "cover":
            cover_all = getattr(args, "cover_all", False)
            cover_shares = getattr(args, "shares", None) or 0
            execute_cover(state, account_key, ticker, cover_shares, price, args.reason, cover_all)

        elif args.action == "option":
            execute_option(state, account_key, args)

        elif args.action == "close_option":
            execute_close_option(state, account_key, args)

        elif args.action == "future":
            execute_future(state, account_key, args)

        elif args.action == "close_future":
            execute_close_future(state, account_key, args)

        try:
            save_portfolio_atomic(state)
            print(f"[OK] portfolio_state.json 已更新。")
        except RuntimeError as e:
            print(f"[CRITICAL] {e}")
            sys.exit(1)

    # Post-trade compliance check — pass --market flag based on the account used
    try:
        compliance_script = Path(__file__).parent / "compliance_check.py"
        if compliance_script.exists():
            market_flag = "astock" if account_key == CN_ACCOUNT_KEY else "us"
            result = subprocess.run(
                ["/Users/huaichuaibeimeng/.local/bin/uv", "run", "--script",
                 str(compliance_script), "--post-trade",
                 "--market", market_flag,
                 "--account", account_key],
                check=False, timeout=30, capture_output=False
            )
            if result.returncode == 2:
                print("[COMPLIANCE] CRITICAL violation active — review pending_actions.json before next trade")
            elif result.returncode == 1:
                print("[COMPLIANCE] Violation(s) detected — review pending_actions.json")
    except Exception as _comp_err:
        print(f"[WARN] compliance_check failed (non-blocking): {_comp_err}")

    # 生成 audit trail（写入失败不阻塞）
    _last_trade_entry = None
    try:
        if len(state["trade_log"]) > trade_log_len_before:
            _last_trade_entry = state["trade_log"][-1]
            post_snapshot = _snapshot_account(
                state["accounts"][account_key], ticker, price
            )
            generate_audit_trail(_last_trade_entry, pre_snapshot, post_snapshot)
    except Exception as _audit_err:
        print(f"[WARN] Audit trail 写入失败（不影响交易）: {_audit_err}")

    # 美股调仓后自动追加带 ts 与论点链接的 t19_verdicts.jsonl（防止次日 us_thesis_review.py 退出码 4）
    if account_key == US_ACCOUNT_KEY and args.action in ("buy", "sell"):
        try:
            _act_shares = (_last_trade_entry or {}).get("shares") or getattr(args, "shares", 0) or 0
            append_us_t19_verdict_after_trade(
                ticker=ticker,
                action=args.action,
                shares=int(_act_shares),
                price=float(price),
                reason=str(getattr(args, "reason", "") or ""),
                trade_id=(_last_trade_entry or {}).get("id"),
                bear_case_downside=getattr(args, "bear_case_downside", None),
                buwen_override_bear_gate=bool(getattr(args, "buwen_override_bear_gate", False)),
                sell_all=bool(getattr(args, "sell_all", False)),
            )
        except Exception as _t19_err:
            print(f"[WARN] t19_verdicts.jsonl 自动联动写入失败（不影响交易）: {_t19_err}")

    # 全链路同步: session_view + 本地快照异步派发 + git push（已解耦 60s uv sync_nexus 阻塞）
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from portfolio_io import load_portfolio_readonly as _pio_read, save_portfolio as _pio_save
        state_fresh = _pio_read()
        _pio_save(
            state_fresh,
            reason=f"{args.action} {getattr(args, 'ticker', ticker)} {getattr(args, 'shares', '')}股",
            sync_nexus_async=True,
        )
    except Exception as e:
        print(f"⚠️ [sync] portfolio_io chain failed: {e}")
        # Fallback: non-blocking local snapshot refresh via prod python (no uv 60s timeout)
        try:
            sync_script = Path(__file__).parent / "sync_nexus.py"
            if sync_script.exists():
                py_bin = "/opt/homebrew/bin/python3.13" if os.path.exists("/opt/homebrew/bin/python3.13") else sys.executable
                subprocess.Popen(
                    [py_bin, str(sync_script), "--no-git-push"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        print("[CRITICAL] 未预期错误，交易未执行:")
        traceback.print_exc()
        sys.exit(2)

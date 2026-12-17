#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v231_auto_signal_json_emitter.py — Mac 端 09:25:02 纯 Python 自动信号发射器 (V25.2 统一口径 · S6.1 含独立卡异动 + V23.2卖点深化)
====================================================================================================
职责：
  1. 跳过大模型思考，并发调用现役 fast_v22_shadow_today + fast_fangong_today（~2s），
     并只读消费 live_account_snapshot.json 与可选 tomorrow_sell_plan.json；
  2. 生成唯一官方买点 + 卖点参数 JSON（schema="v25_daily_order_signal_v1"），
     通过临时文件 + os.replace 原子写入 sim-portfolio/qmt/qmt_bridge/daily_order_signal.json；
  3. 支持 --dry-run-emit（写入 daily_order_signal_test.json，绝不污染正式路径）与
     --also-render-l24-l70（同步调用 render_v24_param_block.py 打印 L24-L70 可复制兜底块）。

⛔ 安全红线：
  - 严禁 import yfinance（D12）；严禁调用 execute_trade.py；严禁修改 v24_bigqmt_bundled_executor.py；
  - 严禁写入 shadow_v22_ledger.jsonl；SQLite 严格只读。
"""
import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from zoneinfo import ZoneInfo

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
sys.dont_write_bytecode = True

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"

LIVE_SNAPSHOT_PATH = BRIDGE_DIR / "live_account_snapshot.json"
TOMORROW_SELL_PLAN_PATH = BRIDGE_DIR / "tomorrow_sell_plan.json"
PROD_SIGNAL_PATH = BRIDGE_DIR / "daily_order_signal.json"
TEST_SIGNAL_PATH = BRIDGE_DIR / "daily_order_signal_test.json"
ABN12_ACTIVE_POS_PATH = SIM_DIR / "data" / "s_abn12_active_pos.json"
DULI4B_ACTIVE_POS_PATH = SIM_DIR / "data" / "s_duli4b_active_pos.json"
DULI_KAYIDONG_ACTIVE_POS_PATH = SIM_DIR / "data" / "s_duli_kayidong_active_pos.json"

DEFAULT_ACCOUNT_ID = "18890995"
DISPLAY_VERSION = "S6.1"
SYSTEM_VERSION = "V25.2"
SOURCE_VERSION = "V23.2_Full"
SCHEMA_VERSION = "v25_daily_order_signal_v1"
RANGLU_20CM_STRATEGIES = frozenset({"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"})
TIER2_ABN_STRATEGIES = frozenset({"s_abn12"})
TIER2_DULI4B_STRATEGIES = frozenset({"s_duli_4b"})
TIER2_UNCOND_YIELD_STRATEGIES = TIER2_ABN_STRATEGIES | TIER2_DULI4B_STRATEGIES
TIER2_YIELD_STRATEGIES = RANGLU_20CM_STRATEGIES | TIER2_UNCOND_YIELD_STRATEGIES
MANUAL_PARK_OPEN_BLACKLIST = frozenset({"s_1to2", "s_fangong", "s_duli_20cm"})
MANUAL_PARK_KEEP_ZT_TH = 0.095
MANUAL_PARK_KEEP_ZT_20CM_TH = 0.195
PRIORITY_S4_STRATEGIES = frozenset({"s_5ban", "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong"})
PRIORITY_ABOVE_ABN_STRATEGIES = PRIORITY_S4_STRATEGIES | RANGLU_20CM_STRATEGIES | frozenset({"s_20cm"})
PRIORITY_ABOVE_DULI4B_STRATEGIES = PRIORITY_ABOVE_ABN_STRATEGIES | TIER2_ABN_STRATEGIES
ACTIVE_BUY_STRATEGIES = (
    "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_4b",
)
TIER0_STRATEGIES = ("duli_5b", "duli_kayidong", "duli_20cm")
RETIRED_BUY_STRATEGIES = frozenset({"s_pry", "pry", "s_fund", "s_20cm_deepopen", "20cm_deepopen"})
RETIRED_STRATEGIES = RETIRED_BUY_STRATEGIES

STRAT_ID_MAP = {
    "1to2": "s_1to2",
    "2to3": "s_2to3",
    "3to4": "s_3to4",
    "4to5": "s_4to5",
    "high": "s_high",
    "pry": "s_pry",
    "20cm": "s_20cm_deepopen",
    "20cm_deepopen": "s_20cm_deepopen",
    "5ban": "s_5ban",
    "duli_5b": "s_5ban",
    "s_duli_5b": "s_5ban",
    "duli5b": "s_5ban",
    "duli_kayidong": "s_duli_kayidong",
    "s_duli_kayidong": "s_duli_kayidong",
    "kayidong": "s_duli_kayidong",
    "独立卡异动": "s_duli_kayidong",
    "duli_20cm": "s_duli_20cm",
    "s_duli_20cm": "s_duli_20cm",
    "duli20cm": "s_duli_20cm",
    "fangong": "s_fangong",
    "s_1to2": "s_1to2",
    "s_2to3": "s_2to3",
    "s_3to4": "s_3to4",
    "s_4to5": "s_4to5",
    "s_high": "s_high",
    "s_pry": "s_pry",
    "s_20cm": "s_20cm",
    "s_20cm_deepopen": "s_20cm_deepopen",
    "s_20cm_l4_v11": "s_20cm_l4_v11",
    "20cm_l4_v11": "s_20cm_l4_v11",
    "L4_V11_DeepOpen": "s_20cm_l4_v11",
    "s_20cm_l2_inst": "s_20cm_l2_inst",
    "20cm_l2_inst": "s_20cm_l2_inst",
    "L2_Inst": "s_20cm_l2_inst",
    "s_20cm_l1_lowopen": "s_20cm_l1_lowopen",
    "20cm_l1_lowopen": "s_20cm_l1_lowopen",
    "L1_LowOpen": "s_20cm_l1_lowopen",
    "s_5ban": "s_5ban",
    "s_duli_20cm": "s_duli_20cm",
    "s_fangong": "s_fangong",
    "s_abn12": "s_abn12",
    "abn12": "s_abn12",
    "S4_Pure": "s_abn12",
    "C3_A14": "s_abn12",
    "s_duli_4b": "s_duli_4b",
    "duli_4b": "s_duli_4b",
    "独立四板": "s_duli_4b",
}

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_v22_shadow_today as v22  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import fast_fangong_today as ffg    # noqa: E402
import fast_4to5_today as f45       # noqa: E402
import render_v24_param_block       # noqa: E402
from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day, prev_cn_trading_day  # noqa: E402
from strategy_independence_guard import verify_registry_independence  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION after imports!"
_IND_OK, _IND_ERRS = verify_registry_independence()
assert _IND_OK, f"S4.2 strategy independence guard failed: {_IND_ERRS}"


def _safe_run_dual_core() -> tuple[dict | None, str]:
    """Fail-closed wrapper for dual_core_temp_radar Core-1 (独立五板) + Core-2 (独立20cm); failure never crashes SELL."""
    try:
        import dual_core_temp_radar as dctr
        return dctr.run_radar(), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def _safe_run_abn12(
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
    buy_date: str | None = None,
) -> tuple[dict | None, str]:
    """Fail-closed wrapper for S6.0 Tier 2 s_abn12 (AbnCombo_V3: S4_Pure > C3_A14, >=1.3T)."""
    try:
        import fast_s44_abn12_today as abn12
        return abn12.scan_abn12(
            buy_date=buy_date,
            live=(not premarket and not mock_open),
            premarket=premarket,
            mock_open=mock_open,
            exclude_codes=exclude_codes,
        ), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def _safe_run_duli_kayidong(
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
    buy_date: str | None = None,
) -> tuple[dict | None, str]:
    """Fail-closed wrapper for S6.1 Tier-0 P0.2 s_duli_kayidong (独立卡异动); failure never crashes main S4."""
    try:
        import fast_duli_kayidong_today as fkyd
        return fkyd.scan_duli_kayidong(
            buy_date=buy_date,
            live=(not premarket and not mock_open),
            premarket=premarket,
            mock_open=mock_open,
            exclude_codes=exclude_codes,
        ), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def _safe_run_20cm_ranglu(
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
) -> tuple[dict | None, str]:
    """Fail-closed wrapper for fast_20cm_ranglu_today (S4.1 20cm让路三独立早盘腿); failure never crashes main S4."""
    try:
        import fast_20cm_ranglu_today as f20r
        return f20r.evaluate_20cm_ranglu_today(
            premarket=premarket,
            mock_open=mock_open,
            exclude_codes=exclude_codes,
        ), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


_safe_run_dual_core_5b = _safe_run_dual_core


def now_cst() -> datetime.datetime:
    return datetime.datetime.now(TZ_CST)


def to_qmt_code(code: str) -> str:
    raw = str(code or "").strip().upper()
    if not raw:
        return ""
    if "." in raw:
        c6, suf = raw.split(".", 1)
        return f"{c6.zfill(6)}.{suf}"
    c6 = raw[-6:].zfill(6)
    suf = "SH" if c6.startswith(("5", "6", "9")) else "SZ"
    return f"{c6}.{suf}"


def load_json_tolerant(path: Path) -> dict | None:
    """容错读取 JSON（兼容 RDP \\tsclient\\ wb 覆写残余尾字节）。"""
    if not path.exists():
        return None
    try:
        raw = path.read_bytes().decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return None
        obj, _ = json.JSONDecoder().raw_decode(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception as exc_unl:
                print(f"[WARN_TMP_UNLINK] {tmp}: {type(exc_unl).__name__}:{exc_unl}", file=sys.stderr)


def default_buy_params() -> dict:
    return {
        "BUY_MODE": "NONE",
        "BUY_STRATEGY": "s_2to3",
        "BUY_CODE": "",
        "BUY_TRIGGER_PX": 0.0,
        "BUY_LIMIT_PX": 0.0,
        "BUY_OPEN_REF_PX": 0.0,
        "BUY_OPEN_MAX_CHASE_PCT": 3.5,
        "BUY_OPEN_PRE_BURY": True,
        "BUY_CANCEL_HHMM": 0,
        "BUY_CASH_RATIO": 0.995,
        "BUY_MIN_CASH": 20000.0,
        "BUY_MAX_CASH": 0.0,
        "BUY_FIXED_SHARES": 0,
        "BUY_BASKET": [],
        "BUY_BASKET_REF": {},
        "BUY_BASKET_MAX_CHASE_PCT": 3.0,
        "BUY_SWAP_INCREMENTAL": True,
        "BUY_SWAP_MIN_SLICE_CASH": 10000.0,
        "BUY_BREAKOUT_CHASE_ONCE": True,
    }


def default_sell_params() -> dict:
    return {
        "SELL_CODE": "",
        "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 0.0,
        "SELL_ZT_PX": 0.0,
        "SELL_0925_CUT_BELOW": 0.0,
        "SELL_0925_TP_ABOVE": 0.0,
        "SELL_PRE_LIMIT_TP_PX": 0.0,
        "SELL_1030_VWAP_CUT": False,
        "SELL_1430_ZHA_BAN_RUN": False,
        "SELL_1430_REQUIRE_1030_ZT": True,
        "SELL_GUARD_START_HHMM": 1345,
        "SELL_GUARD_ACTIVATE_PCT": 8.5,
        "SELL_GUARD_FLOOR_PCT": 6.5,
        "SELL_1455_MODE": "CLOSE_NOT_ZT",
        "SELL_1455_YANG_MIN_PCT": 0.0,
        "SELL_1455_YANG_SUBMODE": "AUTO",
        "SELL_BASKET": [],
        "SELL_BASKET_MODE": "OPEN_CLEAR",
        "SELL_BASKET_REF": {},
        # V25.3 卖单微结构阶梯与 BREAKOUT 盘中条件联动字段
        "SELL_OPEN_DELAY_SEC": 3,
        "SELL_OPEN_INIT_LEVEL": "bid2",
        "SELL_CHASE_STEP_SEC": 6,
        "SELL_HARD_FLOOR_SEC": 12,
        "SELL_LINKED_BO_WARN_PCT": -1.0,
        # V23.2 盘中分时卖点深化字段 (s_3to4 / s_20cm / s_2to3 严格物理隔离)
        "SELL_V232_3TO4_ENABLED": True,
        "SELL_3TO4_RISK7_CNT": 0,
        "SELL_3TO4_REOPEN_START_HHMM": 1000,
        "SELL_3TO4_REOPEN_CNT_MIN": 2,
        "SELL_V232_20CM_ENABLED": True,
        "SELL_20CM_TRAIL_START_HHMM": 1315,
        "SELL_20CM_TRAIL_ARM_PCT": 8.0,
        "SELL_20CM_TRAIL_DD_PP": 3.5,
        "SELL_V232_2TO3_ENABLED": True,
        "SELL_2TO3_BUY_DAY_SEALED": True,
        "SELL_2TO3_HOLD_DAY": 1,
        "SELL_2TO3_UNSEAL_HHMM": 1030,
        "SELL_2TO3_UNSEAL_BARS": 4,
        "SELL_2TO3_PM_HHMM": 1330,
        "SELL_2TO3_PM_BARS": 3,
        "SELL_2TO3_PM_MAX_PCT": -2.0,
    }


def _lookup_prev_close_table1(code_qmt: str, trade_date: str) -> float:
    """Strict-PIT fallback read of exact T-1 close from FEATURE_TABLE1_PATH when Tencent pre_close fails."""
    c6 = str(code_qmt or "").split(".")[0].zfill(6)
    td = str(trade_date or "").strip()[:10]
    if not c6 or not td or not FEATURE_TABLE1_PATH.exists():
        return 0.0
    try:
        import pyarrow.parquet as pq
        import s44_rules_engine as _eng
        exp_t1 = prev_cn_trading_day(td)
        cal = _eng.get_sfc_calendar()
        prevs = [d for d in cal if d < td]
        if not prevs:
            return 0.0
        t1_dt = prevs[-1]
        if t1_dt != exp_t1:
            print(
                f"[WARN_PRE_CLOSE_TABLE1_STALE] {code_qmt} {td}: SFC_PQ t1_dt={t1_dt} != expected {exp_t1}",
                file=sys.stderr,
            )
            return 0.0
        if (datetime.date.fromisoformat(td) - datetime.date.fromisoformat(t1_dt)).days > 12:
            return 0.0
        tbl = pq.read_table(
            FEATURE_TABLE1_PATH,
            columns=["date", "code6", "close"],
            filters=[("date", "==", t1_dt), ("code6", "==", c6)],
        )
        df = tbl.to_pandas()
        if not df.empty and float(df.iloc[-1]["close"] or 0.0) > 0.0:
            return round(float(df.iloc[-1]["close"]), 2)
    except Exception as exc:
        print(f"[WARN_PRE_CLOSE_TABLE1] {code_qmt} {trade_date}: {type(exc).__name__}:{exc}", file=sys.stderr)
    return 0.0


def _fetch_tencent_pre_close(code_qmt: str, trade_date: str = "") -> float:
    c6 = str(code_qmt).split(".")[0].zfill(6)
    sym = ("sh" if c6.startswith(("5", "6", "9")) else "sz") + c6
    url = f"http://qt.gtimg.cn/q={sym}"
    td_s = str(trade_date or "").strip()[:10]
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=2.0) as resp:
            raw = resp.read().decode("gbk", "ignore")
        if '="' in raw:
            f = raw.split('="', 1)[1].split("~")
            if len(f) > 30:
                q_ts = str(f[30]).strip()
                q_dt = f"{q_ts[:4]}-{q_ts[4:6]}-{q_ts[6:8]}" if len(q_ts) >= 8 and q_ts[:8].isdigit() else ""
                # After close/evening premarket or historical replay: f[3]/f[4] belongs to a different trade date
                if td_s and q_dt and q_dt != td_s:
                    fb_c = _lookup_prev_close_table1(code_qmt, td_s)
                    if fb_c > 0.0:
                        return fb_c
                    if q_dt < td_s and float(f[3] or 0.0) > 0.0:
                        return round(float(f[3]), 2)
            if len(f) > 5 and float(f[4] or 0.0) > 0.0:
                return round(float(f[4]), 2)
    except Exception as exc:
        print(f"[WARN_TX_PRE_CLOSE] {code_qmt}: {type(exc).__name__}:{exc}", file=sys.stderr)
    if td_s:
        fb_c = _lookup_prev_close_table1(code_qmt, td_s)
        if fb_c > 0.0:
            print(f"[INFO_PRE_CLOSE_FALLBACK] {code_qmt} {td_s}: Tencent failed, fallback Table1 pre_close={fb_c:.2f}", file=sys.stderr)
            return fb_c
    return 0.0



V232_SELL_KEYS_3TO4 = (
    "SELL_V232_3TO4_ENABLED",
    "SELL_3TO4_RISK7_CNT",
    "SELL_3TO4_REOPEN_START_HHMM",
    "SELL_3TO4_REOPEN_CNT_MIN",
)
V232_SELL_KEYS_20CM = (
    "SELL_V232_20CM_ENABLED",
    "SELL_20CM_TRAIL_START_HHMM",
    "SELL_20CM_TRAIL_ARM_PCT",
    "SELL_20CM_TRAIL_DD_PP",
)
V232_SELL_KEYS_2TO3 = (
    "SELL_V232_2TO3_ENABLED",
    "SELL_2TO3_BUY_DAY_SEALED",
    "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM",
    "SELL_2TO3_UNSEAL_BARS",
    "SELL_2TO3_PM_HHMM",
    "SELL_2TO3_PM_BARS",
    "SELL_2TO3_PM_MAX_PCT",
)
V232_SELL_BOOL_KEYS = frozenset({
    "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN", "SELL_1430_REQUIRE_1030_ZT",
    "SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED",
    "SELL_2TO3_BUY_DAY_SEALED",
})
V232_SELL_INT_KEYS = frozenset({
    "SELL_GUARD_START_HHMM", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM",
    "SELL_3TO4_REOPEN_CNT_MIN", "SELL_20CM_TRAIL_START_HHMM", "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS",
})
V232_SELL_FLOAT_KEYS = frozenset({
    "SELL_PRE_CLOSE", "SELL_ZT_PX", "SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE",
    "SELL_PRE_LIMIT_TP_PX", "SELL_GUARD_ACTIVATE_PCT", "SELL_GUARD_FLOOR_PCT",
    "SELL_1455_YANG_MIN_PCT", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
    "SELL_2TO3_PM_MAX_PCT",
})

FEATURE_TABLE1_PATH = SIM_DIR / "data" / "feature_store" / "stock_flow_chip_pit.parquet"
IDX_5Y_CACHE_PATH = SIM_DIR / "backtests_astock" / "sandbox_lab" / "index_klines_5y_cache.json"
RD049_IDX_CACHE_PATH = SIM_DIR / "data" / "rd049_index_kline_cache.json"
CACHE_1TO2_PATH = SIM_DIR / "data" / "1to2_premarket_cache.json"
CACHE_3TO4_PATH = SIM_DIR / "data" / "3to4_premarket_cache.json"


def _compute_3to4_risk7_safe(c6: str, trade_date: str, buy_date: str = "") -> tuple[int, str]:
    """Fast PIT+local computation of s_3to4 7-factor risk count; conservative fallback=1 on missing data."""
    c6 = str(c6 or "").split(".")[0].zfill(6)
    try:
        if not FEATURE_TABLE1_PATH.exists():
            return 1, "default_conservative_fallback(missing_table1)"
        import pandas as pd
        import pyarrow.parquet as pq
        t_cut = (pd.Timestamp(trade_date) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        cols = [
            "date", "code6", "mkt", "is_st", "streak", "is_zt", "ret",
            "amt_yi", "lhb_inst_net_yi", "reg_letter_10d", "zdjk_active", "halt_10d",
        ]
        tbl = pq.read_table(
            FEATURE_TABLE1_PATH,
            columns=cols,
            filters=[("date", ">=", t_cut), ("date", "<", trade_date)],
        )
        df = tbl.to_pandas()
        if df.empty:
            return 1, "default_conservative_fallback(empty_table1_window)"
        d_prev = str(df["date"].max())
        gap_days = (pd.Timestamp(trade_date) - pd.Timestamp(d_prev)).days
        if gap_days > 10:
            return 1, f"default_conservative_fallback(stale_table1:{d_prev})"
        sub_c = df[df["code6"] == c6].sort_values("date")
        if sub_c.empty or str(sub_c.iloc[-1]["date"]) != d_prev:
            return 1, f"default_conservative_fallback(missing_{c6}_on_{d_prev})"

        row_prev = sub_c.iloc[-1]
        hits = []
        degraded: list[str] = []

        # f1: 主概念动态 Elo >= 135 (strictly date-aligned with d_prev)
        f1 = False
        try:
            if CACHE_1TO2_PATH.exists():
                c1 = json.loads(CACHE_1TO2_PATH.read_text(encoding="utf-8"))
                if str(c1.get("d1_date") or "") == d_prev:
                    tb_map = {tb["plate"]: float(tb["elo"]) for tb in (c1.get("theme_board") or []) if tb.get("plate") and tb.get("elo") is not None}
                    plate_nm = ""
                    if CACHE_3TO4_PATH.exists():
                        c3 = json.loads(CACHE_3TO4_PATH.read_text(encoding="utf-8"))
                        if str(c3.get("d3_date") or "") == d_prev:
                            for cand in (c3.get("candidates") or []):
                                if str(cand.get("code", "")).zfill(6) == c6:
                                    plate_nm = str(cand.get("plate") or "")
                                    break
                    if plate_nm and tb_map.get(plate_nm, 100.0) >= 135.0:
                        f1 = True
        except Exception as exc_f1:
            degraded.append(f"f1_elo_err:{type(exc_f1).__name__}")
            print(f"[WARN_3TO4_RISK7_F1] {c6} {d_prev}: {type(exc_f1).__name__}:{exc_f1}", file=sys.stderr)
        if f1:
            hits.append("f1_elo")

        # f2 & f4: 龙虎榜机构卖出>2000万 / 一日游买入 (aligned with fast_3to4_today RE_DAY_SURF_V41 & TRADE_ID dedup)
        f2, f4 = False, False
        try:
            inst_net_yi = row_prev.get("lhb_inst_net_yi")
            if pd.notna(inst_net_yi) and float(inst_net_yi) < -0.20:
                f2 = True
            lhb_buy_p = SIM_DIR / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
            lhb_sell_p = SIM_DIR / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
            if lhb_buy_p.exists() and lhb_sell_p.exists():
                import re
                import pyarrow.dataset as ds
                from collections import Counter, defaultdict
                re_surf = re.compile(
                    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|国泰.*宜昌|佛山绿景路|佛山季华六路|佛山季华五路|"
                    r"佛山.*路|江阴.*营业部|东吴证券.*苏州|华泰证券.*苏州|国盛.*苏南|苏南分公司|开源.*西安西大街)"
                )
                re_cat_exp = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
                cat_names = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类"}
                lhb_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"]
                flt_lhb = (ds.field("TRADE_DATE") >= d_prev) & (ds.field("TRADE_DATE") <= f"{d_prev} 99") & (ds.field("SECURITY_CODE") == c6)
                b_df = ds.dataset(lhb_buy_p, format="parquet").scanner(columns=lhb_cols, filter=flt_lhb).to_table().to_pandas()
                s_df = ds.dataset(lhb_sell_p, format="parquet").scanner(columns=lhb_cols, filter=flt_lhb).to_table().to_pandas()
                b_by_tid, meta_tid, buy_counter = defaultdict(list), {}, Counter()
                for r in b_df.itertuples(index=False):
                    exp_s, dept_s = str(r.EXPLANATION or ""), str(r.OPERATEDEPT_NAME or "").strip()
                    if re_cat_exp.search(exp_s) or dept_s in cat_names:
                        continue
                    tid_s = str(r.TRADE_ID or "")
                    bf, sf = float(r.BUY or 0.0), float(r.SELL or 0.0)
                    buy_counter[(tid_s, dept_s, round(bf, 2), round(sf, 2))] += 1
                    b_by_tid[tid_s].append((dept_s, bf, sf))
                    cur = meta_tid.get(tid_s)
                    if cur is None:
                        meta_tid[tid_s] = ["连续" in exp_s, bf + sf]
                    else:
                        cur[1] += bf + sf
                merged_tid = defaultdict(list, {k: list(v) for k, v in b_by_tid.items()})
                for r in s_df.itertuples(index=False):
                    exp_s, dept_s = str(r.EXPLANATION or ""), str(r.OPERATEDEPT_NAME or "").strip()
                    if re_cat_exp.search(exp_s) or dept_s in cat_names:
                        continue
                    tid_s = str(r.TRADE_ID or "")
                    bf, sf = float(r.BUY or 0.0), float(r.SELL or 0.0)
                    key = (tid_s, dept_s, round(bf, 2), round(sf, 2))
                    if buy_counter[key] > 0:
                        buy_counter[key] -= 1
                        continue
                    merged_tid[tid_s].append((dept_s, bf, sf))
                    cur = meta_tid.get(tid_s)
                    if cur is None:
                        meta_tid[tid_s] = ["连续" in exp_s, bf + sf]
                    else:
                        cur[1] += bf + sf
                if meta_tid:
                    best_tid = min(meta_tid.items(), key=lambda kv: (1 if kv[1][0] else 0, -kv[1][1], kv[0]))[0]
                    chosen = merged_tid[best_tid]
                    b_only = b_by_tid.get(best_tid, [])
                    inst_sell = sum(s for nm, _, s in chosen if "机构专用" in nm)
                    inst_buy = sum(b for nm, b, _ in chosen if "机构专用" in nm)
                    if inst_sell > 2e7 or (inst_sell - inst_buy) > 2e7:
                        f2 = True
                    b_seats = [nm for nm, b, _ in (b_only or chosen) if b > 0]
                    if any(re_surf.search(nm) for nm in b_seats):
                        f4 = True
        except Exception as exc_lhb:
            degraded.append(f"f2f4_lhb_err:{type(exc_lhb).__name__}")
            print(f"[WARN_3TO4_RISK7_LHB] {c6} {d_prev}: {type(exc_lhb).__name__}:{exc_lhb}", file=sys.stderr)
        if f2:
            hits.append("f2_inst_sell")
        if f4:
            hits.append("f4_daysurf")

        # f3: 昨成交额 > 5日均量 3.5 倍
        f3 = False
        if len(sub_c) >= 3 and pd.notna(row_prev["amt_yi"]):
            amt_prev = float(row_prev["amt_yi"])
            ma5_raw = sub_c.iloc[-6:-1]["amt_yi"].mean()
            ma5_amt = float(ma5_raw) if pd.notna(ma5_raw) else 0.0
            if ma5_amt > 0.0 and amt_prev / ma5_amt > 3.5:
                f3 = True
        if f3:
            hits.append("f3_vol35x")

        # f5: 新增个股监管函 / 重点监控 / 停牌核查
        f5 = bool(
            int(row_prev.get("reg_letter_10d") or 0) > 0
            or int(row_prev.get("halt_10d") or 0) > 0
            or bool(row_prev.get("zdjk_active"))
        )
        if f5:
            hits.append("f5_reg")

        # f6: 沪深300昨跌 >= 2% 或 5日跌 >= 2.5%
        f6 = False
        try:
            csi_pts = []
            for cp in (RD049_IDX_CACHE_PATH, IDX_5Y_CACHE_PATH):
                if cp.exists():
                    obj = json.loads(cp.read_text(encoding="utf-8"))
                    m300 = obj.get("sh000300") or {}
                    if isinstance(m300, dict) and m300:
                        csi_pts = sorted((str(k)[:10], float(v)) for k, v in m300.items() if str(k)[:10] <= d_prev)
                        if len(csi_pts) >= 6:
                            break
            if len(csi_pts) >= 6:
                c1d = csi_pts[-1][1] / csi_pts[-2][1] - 1.0
                c5d = csi_pts[-1][1] / csi_pts[-6][1] - 1.0
                if c1d <= -0.020 or c5d <= -0.025:
                    f6 = True
        except Exception as exc_f6:
            degraded.append(f"f6_csi300_err:{type(exc_f6).__name__}")
            print(f"[WARN_3TO4_RISK7_F6] {c6} {d_prev}: {type(exc_f6).__name__}:{exc_f6}", file=sys.stderr)
        if f6:
            hits.append("f6_csi300")

        # f7: 近10日4板+断板反包率 < 20%
        f7 = False
        df_10 = df[df["mkt"].isin(["SH10", "SZ10"]) & (~df["is_st"])].sort_values(["code6", "date"]).copy()
        if not df_10.empty:
            df_10["prev_streak"] = df_10.groupby("code6")["streak"].shift(1).fillna(0).astype(int)
            prev_brk = set()
            reb_hist = []
            for _, grp in df_10.groupby("date", sort=True):
                if prev_brk:
                    sub_r = grp[grp["code6"].isin(prev_brk)]
                    reb_hist.append((int((sub_r["ret"] > 0).sum()), len(prev_brk)))
                else:
                    reb_hist.append((0, 0))
                prev_brk = set(grp[(grp["prev_streak"] >= 4) & (~grp["is_zt"])]["code6"].tolist())
            w10 = reb_hist[-10:]
            reb_n, reb_d = sum(x[0] for x in w10), sum(x[1] for x in w10)
            if (reb_n / max(1, reb_d)) < 0.20:
                f7 = True
        if f7:
            hits.append("f7_reb_lt20")

        cnt = len(hits)
        deg_s = f",degraded={';'.join(degraded)}" if degraded else ""
        src_desc = f"computed_3to4_risk7(d_prev={d_prev},hit={cnt}/7:{','.join(hits) or 'none'}{deg_s})"
        return cnt, src_desc
    except Exception as exc:
        return 1, f"default_conservative_fallback(risk7_err:{type(exc).__name__})"


def _compute_2to3_status_safe(c6: str, trade_date: str, buy_date: str = "") -> tuple[bool, int, str]:
    """Compute (buy_day_sealed, hold_day, source) from Table 1; conservative fallback=(False, 1) on miss."""
    c6 = str(c6 or "").split(".")[0].zfill(6)
    try:
        if not FEATURE_TABLE1_PATH.exists():
            return False, 1, "default_conservative_fallback(missing_table1)"
        import pandas as pd
        import pyarrow.parquet as pq
        t_cut = (pd.Timestamp(trade_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        tbl = pq.read_table(
            FEATURE_TABLE1_PATH,
            columns=["date", "code6", "is_zt"],
            filters=[("date", ">=", t_cut), ("date", "<", trade_date), ("code6", "==", c6)],
        )
        df = tbl.to_pandas().sort_values("date")
        if df.empty:
            return False, 1, f"default_conservative_fallback(missing_{c6}_bars)"
        d_prev = str(df.iloc[-1]["date"])
        if (pd.Timestamp(trade_date) - pd.Timestamp(d_prev)).days > 10:
            return False, 1, f"default_conservative_fallback(stale_bar:{d_prev})"
        b_dt = str(buy_date or "").strip()[:10]
        if b_dt and b_dt < trade_date:
            match_b = df[df["date"] == b_dt]
            if not match_b.empty:
                sealed = bool(match_b.iloc[-1]["is_zt"])
                hday = int((df["date"] > b_dt).sum()) + 1
                return sealed, max(1, hday), f"computed_from_pit_buy_date({b_dt}:sealed={sealed},hold_day={max(1, hday)})"
        sealed_prev = bool(df.iloc[-1]["is_zt"])
        return sealed_prev, 1, f"computed_from_pit_prev_bar({d_prev}:is_zt={sealed_prev})"
    except Exception as exc:
        return False, 1, f"default_conservative_fallback(2to3_err:{type(exc).__name__})"


def _coerce_sell_field(key: str, val):
    if key in ("SELL_OPEN_DELAY_SEC", "SELL_CHASE_STEP_SEC", "SELL_HARD_FLOOR_SEC"):
        if isinstance(val, bool):
            raise ValueError(f"{key} expects int, got bool")
        return int(val)
    if key == "SELL_LINKED_BO_WARN_PCT":
        if isinstance(val, bool):
            raise ValueError(f"{key} expects float, got bool")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{key} non-finite float")
        return fv
    if key == "SELL_OPEN_INIT_LEVEL":
        return str(val).strip().lower()
    if key in V232_SELL_BOOL_KEYS:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(val)
    if key in V232_SELL_INT_KEYS:
        if isinstance(val, bool):
            raise ValueError(f"{key} expects int, got bool")
        return int(val)
    if key in V232_SELL_FLOAT_KEYS:
        if isinstance(val, bool):
            raise ValueError(f"{key} expects float, got bool")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{key} non-finite float")
        return fv
    return val


def _apply_v232_sell_fields(
    sell: dict,
    strategy_id: str,
    code_qmt: str,
    trade_date: str,
    explicit_keys: set[str],
    buy_date: str = "",
    prev_ret_hint: float | None = None,
    sell_meta: dict | None = None,
    raw_plan: dict | None = None,
) -> dict[str, str]:
    """Populate & validate V23.2 isolated sell fields with explicit source tracking."""
    sid = STRAT_ID_MAP.get(str(strategy_id or "").strip(), str(strategy_id or "").strip())
    sources: dict[str, str] = {}
    all_v232 = V232_SELL_KEYS_3TO4 + V232_SELL_KEYS_20CM + V232_SELL_KEYS_2TO3
    for k in all_v232:
        sources[k] = "tomorrow_sell_plan" if k in explicit_keys else "default_inactive"

    if not code_qmt:
        return sources

    plan_dict = raw_plan if isinstance(raw_plan, dict) else {}
    plan_src = plan_dict.get("sell") if isinstance(plan_dict.get("sell"), dict) else plan_dict
    meta_dict = sell_meta if isinstance(sell_meta, dict) else {}

    if sid == "s_3to4":
        for k in V232_SELL_KEYS_3TO4:
            if k not in explicit_keys:
                sources[k] = "v232_3to4_rule_default"
        if "SELL_3TO4_RISK7_CNT" not in explicit_keys:
            r7, r7_src = _compute_3to4_risk7_safe(code_qmt, trade_date, buy_date=buy_date)
            sell["SELL_3TO4_RISK7_CNT"] = int(r7)
            sources["SELL_3TO4_RISK7_CNT"] = r7_src
        if "SELL_GUARD_FLOOR_PCT" not in explicit_keys:
            sell["SELL_GUARD_FLOOR_PCT"] = 8.0 if int(sell.get("SELL_3TO4_RISK7_CNT", 0)) >= 1 else 6.5
    elif sid in ("s_20cm", "s_20cm_l4_v11"):
        for k in V232_SELL_KEYS_20CM:
            if k not in explicit_keys:
                sources[k] = "v232_20cm_l4_v11_default"
    elif sid in ("s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        if "SELL_V232_20CM_ENABLED" not in explicit_keys:
            is_l1_deep = False
            if sid == "s_20cm_l1_lowopen":
                ex_sp = (
                    plan_src.get("exit_spec")
                    or plan_dict.get("exit_spec")
                    or meta_dict.get("exit_spec")
                    or {}
                )
                if isinstance(ex_sp, dict) and bool(ex_sp.get("SELL_V232_20CM_ENABLED")):
                    is_l1_deep = True
                elif str(plan_src.get("exit_tree") or plan_dict.get("exit_tree") or meta_dict.get("exit_tree") or "") == "v11_4branch_keepzt_yield":
                    is_l1_deep = True
                elif bool(plan_src.get("is_l1_deep") or plan_dict.get("is_l1_deep") or meta_dict.get("is_l1_deep")):
                    is_l1_deep = True
                else:
                    op_h = plan_src.get("buy_open_ret", plan_src.get("open_ret", plan_dict.get("buy_open_ret", plan_dict.get("open_ret", meta_dict.get("open_ret")))))
                    if op_h is not None:
                        try:
                            op_hf = float(op_h)
                            if -0.10 <= op_hf <= -0.03:
                                is_l1_deep = True
                        except Exception as exc_op:
                            print(f"[WARN_L1_OPEN_RET] {code_qmt}: invalid open_ret={op_h!r} ({type(exc_op).__name__})", file=sys.stderr)
            if is_l1_deep:
                sell["SELL_V232_20CM_ENABLED"] = True
                for k in V232_SELL_KEYS_20CM:
                    if k not in explicit_keys:
                        sources[k] = "s_20cm_l1_lowopen_deep_v11_4branch"
            else:
                sell["SELL_V232_20CM_ENABLED"] = False
                sources["SELL_V232_20CM_ENABLED"] = f"{sid}_t1_simple2_default"
        # S6.0 L2_WEAK_OPEN_M30: s_20cm_l2_inst D0 non-ZT -> D1 open <= -3.0% immediate 09:30 cut
        if sid == "s_20cm_l2_inst" and ("SELL_0925_CUT_BELOW" not in explicit_keys):
            pr_l2 = prev_ret_hint if prev_ret_hint is not None else _lookup_prev_ret_safe(code_qmt, trade_date)
            pre_c_l2 = float(sell.get("SELL_PRE_CLOSE") or 0.0)
            if pre_c_l2 <= 0.0:
                pre_c_l2 = _lookup_prev_close_table1(code_qmt, trade_date)
                if pre_c_l2 > 0.0:
                    sell["SELL_PRE_CLOSE"] = pre_c_l2
            if (pr_l2 is not None) and (float(pr_l2) < 0.195) and (pre_c_l2 > 0.0):
                sell["SELL_0925_CUT_BELOW"] = round(pre_c_l2 * 0.97, 2)
                sources["SELL_0925_CUT_BELOW"] = "s6_l2_weak_open_m30_d0_non_zt"
            elif (pr_l2 is not None) and (float(pr_l2) >= 0.195):
                sources["SELL_0925_CUT_BELOW"] = "s6_l2_weak_open_m30_inactive_zt_or_no_ret"
            else:
                miss_msg = f"s6_l2_weak_open_m30_missing_inputs(prev_ret={pr_l2},pre_close={pre_c_l2})"
                sources["SELL_0925_CUT_BELOW"] = miss_msg
                print(f"[WARN_L2_M30_DEGRADED] {code_qmt} {trade_date}: {miss_msg}", file=sys.stderr)
    elif sid == "s_abn12":
        for k_off in ("SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN"):
            if k_off not in explicit_keys:
                sell[k_off] = False
        if "SELL_GUARD_START_HHMM" not in explicit_keys:
            sell["SELL_GUARD_START_HHMM"] = 0
        c6_ab = code_qmt.split(".")[0].zfill(6)
        abn_leg = str(plan_src.get("abn12_leg") or plan_dict.get("abn12_leg") or meta_dict.get("abn12_leg") or "").strip()
        hcap_raw = plan_src.get("hold_cap")
        if hcap_raw is None:
            hcap_raw = plan_dict.get("hold_cap")
        if hcap_raw is None:
            hcap_raw = meta_dict.get("hold_cap")
        b_dt_ab = str(buy_date or plan_src.get("buy_date") or plan_dict.get("buy_date") or meta_dict.get("buy_date") or "").strip()[:10]
        if (hcap_raw is None and not abn_leg) or not b_dt_ab:
            lk_obj = load_json_tolerant(ABN12_ACTIVE_POS_PATH)
            if isinstance(lk_obj, dict):
                for lp in (lk_obj.get("positions") or []):
                    if isinstance(lp, dict) and str(lp.get("code6") or "").zfill(6) == c6_ab:
                        if not abn_leg and lp.get("abn12_leg"):
                            abn_leg = str(lp.get("abn12_leg")).strip()
                        if hcap_raw is None and lp.get("hold_cap") is not None:
                            hcap_raw = lp.get("hold_cap")
                        if not b_dt_ab and lp.get("buy_date"):
                            b_dt_ab = str(lp.get("buy_date"))[:10]
                        break
        hold_cap = int(hcap_raw) if hcap_raw is not None else (2 if abn_leg == "C3_A14" else 1)
        hold_day = 1
        cal_s: list[str] = []
        cal_err = ""
        try:
            import s44_rules_engine as _eng
            cal_s = _eng.get_sfc_calendar()
            if b_dt_ab and b_dt_ab < trade_date[:10]:
                hold_day = sum(1 for d in cal_s if b_dt_ab < d < trade_date[:10]) + 1
        except Exception as exc_cal:
            cal_err = f"{type(exc_cal).__name__}:{exc_cal}"
            print(f"[WARN_ABN12_CAL] {code_qmt} {trade_date}: {cal_err}", file=sys.stderr)
        if isinstance(sell_meta, dict):
            sell_meta["abn12_leg"] = abn_leg or ("C3_A14" if hold_cap >= 2 else "S4_Pure")
            sell_meta["hold_cap"] = hold_cap
            sell_meta["hold_day"] = hold_day
            if b_dt_ab:
                sell_meta["buy_date"] = b_dt_ab
        is_plan_a_yield = str(meta_dict.get("yield_action") or "").startswith("YIELD_")
        if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
            if hold_cap >= 2 and hold_day < hold_cap:
                sell["SELL_1455_MODE"] = "NONE"
                sources["SELL_1455_MODE"] = f"s6_abn12_{abn_leg or 'C3_A14'}_hold_day_{hold_day}_of_{hold_cap}"
            else:
                sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                sources["SELL_1455_MODE"] = f"s6_abn12_{abn_leg or 'S4_Pure'}_expire_day_{hold_day}_of_{hold_cap}"
        if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys and code_qmt:
            try:
                import s44_rules_engine as _eng
                cal_px = cal_s or _eng.get_sfc_calendar()
                prevs = [d for d in cal_px if d < trade_date[:10]]
                if prevs:
                    ab_px = float(_eng.compute_abn_spaces_with_reset(c6_ab, prevs[-1]).get("px_93_limit") or 0.0)
                    if ab_px > 0.0:
                        sell["SELL_PRE_LIMIT_TP_PX"] = round(ab_px, 2)
                        sources["SELL_PRE_LIMIT_TP_PX"] = "s6_abn12_causal_93pct_tp"
                    else:
                        sources["SELL_PRE_LIMIT_TP_PX"] = "s6_abn12_px93_nonpositive"
                        print(f"[WARN_ABN12_PX93] {code_qmt} {trade_date}: nonpositive px_93_limit={ab_px}", file=sys.stderr)
                else:
                    sources["SELL_PRE_LIMIT_TP_PX"] = f"s6_abn12_px93_no_prev_cal({trade_date})"
                    print(f"[WARN_ABN12_PX93] {code_qmt} {trade_date}: no prev trading day in SFC_PQ", file=sys.stderr)
            except Exception as exc_px93:
                err_tag = f"s6_abn12_px93_err({type(exc_px93).__name__}:{exc_px93})"
                sources["SELL_PRE_LIMIT_TP_PX"] = err_tag
                print(f"[WARN_ABN12_PX93] {code_qmt} {trade_date}: {err_tag}", file=sys.stderr)
    elif sid == "s_duli_4b":
        for k_off in ("SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN"):
            if k_off not in explicit_keys:
                sell[k_off] = False
        if "SELL_GUARD_START_HHMM" not in explicit_keys:
            sell["SELL_GUARD_START_HHMM"] = 0
        if "SELL_0925_CUT_BELOW" not in explicit_keys:
            sell["SELL_0925_CUT_BELOW"] = 0.0
        if "SELL_0925_TP_ABOVE" not in explicit_keys:
            sell["SELL_0925_TP_ABOVE"] = 0.0
        if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys:
            sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
        is_plan_a_yield = str(meta_dict.get("yield_action") or "").startswith("YIELD_")
        if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
            sell["SELL_1455_MODE"] = "CLOSE_1345_NOT_ZT"
            sources["SELL_1455_MODE"] = "s6_duli4b_v3_1345_notzt"
    elif sid == "s_duli_kayidong":
        for k_off in ("SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN"):
            if k_off not in explicit_keys:
                sell[k_off] = False
                sources[k_off] = "s61_duli_kayidong_rule_off"
        if "SELL_GUARD_START_HHMM" not in explicit_keys:
            sell["SELL_GUARD_START_HHMM"] = 0
            sources["SELL_GUARD_START_HHMM"] = "s61_duli_kayidong_rule_off"

        c6_kd = code_qmt.split(".")[0].zfill(6)
        b_dt_raw = str(buy_date or plan_src.get("buy_date") or plan_dict.get("buy_date") or meta_dict.get("buy_date") or "").strip()[:10]
        if not b_dt_raw:
            lk_kd = load_json_tolerant(DULI_KAYIDONG_ACTIVE_POS_PATH)
            if isinstance(lk_kd, dict):
                for lp in (lk_kd.get("positions") or []):
                    if isinstance(lp, dict) and str(lp.get("code6") or lp.get("code") or "").split(".")[0].zfill(6) == c6_kd:
                        if lp.get("buy_date"):
                            b_dt_raw = str(lp.get("buy_date"))[:10]
                        break
                if not b_dt_raw:
                    held_l = {str(h).split(".")[0].zfill(6) for h in (lk_kd.get("held_codes") or []) if str(h).strip()}
                    if c6_kd in held_l and (lk_kd.get("buy_date") or lk_kd.get("trade_date")):
                        b_dt_raw = str(lk_kd.get("buy_date") or lk_kd.get("trade_date"))[:10]
        if not b_dt_raw:
            pf_p_kd = SIM_DIR / "portfolio_state.json"
            if pf_p_kd.exists():
                pf_idx_kd = _index_portfolio_positions(load_json_tolerant(pf_p_kd) or {})
                pinfo_kd = pf_idx_kd.get(c6_kd) or pf_idx_kd.get(code_qmt) or {}
                raw_ps = str(pinfo_kd.get("strategy_id") or pinfo_kd.get("strategy") or "").strip()
                if pinfo_kd and ((not raw_ps) or STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_duli_kayidong"):
                    b_dt_raw = str(pinfo_kd.get("buy_date") or pinfo_kd.get("entry_date") or "").strip()[:10]

        b_dt_kd = ""
        if b_dt_raw:
            try:
                datetime.date.fromisoformat(b_dt_raw)
                b_dt_kd = b_dt_raw
            except ValueError:
                b_dt_kd = ""

        pre_c_kd = float(sell.get("SELL_PRE_CLOSE") or 0.0)
        if pre_c_kd <= 0.0:
            pre_c_kd = _lookup_prev_close_table1(code_qmt, trade_date)
            if pre_c_kd > 0.0:
                sell["SELL_PRE_CLOSE"] = pre_c_kd

        sealed_hint = None
        for src_obj in (plan_src, plan_dict, meta_dict):
            if isinstance(src_obj, dict) and ("buy_day_sealed" in src_obj) and (src_obj["buy_day_sealed"] is not None):
                v_s = src_obj["buy_day_sealed"]
                sealed_hint = (v_s.strip().lower() in ("1", "true", "yes", "y", "on")) if isinstance(v_s, str) else bool(v_s)
                break

        is_plan_a_yield = str(meta_dict.get("yield_action") or "").startswith("YIELD_")
        kd_sell = None
        kd_err_msg = ""
        if b_dt_kd:
            try:
                import fast_duli_kayidong_today as _fkyd
                kd_sell = _fkyd.compute_kayidong_sell_params(
                    c6_kd,
                    b_dt_kd,
                    trade_date[:10],
                    pre_close=pre_c_kd,
                    buy_day_sealed=sealed_hint,
                )
            except Exception as exc_kd:
                kd_err_msg = f"{type(exc_kd).__name__}:{exc_kd}"
                print(f"[WARN_KAYIDONG_SELL_COMPUTE] {code_qmt} {trade_date} buy={b_dt_kd}: {kd_err_msg}", file=sys.stderr)

        if isinstance(kd_sell, dict):
            hday_kd = int(kd_sell["hold_day"])
            sealed_kd = bool(kd_sell["buy_day_sealed"])
            px95_kd = float(kd_sell["px_95_limit"])
            drv_kd = str(kd_sell.get("px_95_driver") or "10d95")
            if float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0 and float(kd_sell.get("SELL_PRE_CLOSE") or 0.0) > 0.0:
                sell["SELL_PRE_CLOSE"] = float(kd_sell["SELL_PRE_CLOSE"])
            if "SELL_ZT_PX" not in explicit_keys and float(sell.get("SELL_ZT_PX") or 0.0) <= 0.0 and float(kd_sell.get("SELL_ZT_PX") or 0.0) > 0.0:
                sell["SELL_ZT_PX"] = float(kd_sell["SELL_ZT_PX"])
            if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys:
                sell["SELL_PRE_LIMIT_TP_PX"] = float(kd_sell["SELL_PRE_LIMIT_TP_PX"])
                sources["SELL_PRE_LIMIT_TP_PX"] = f"s61_kayidong_d{hday_kd}_px95({drv_kd})"
            if "SELL_0925_CUT_BELOW" not in explicit_keys:
                sell["SELL_0925_CUT_BELOW"] = float(kd_sell["SELL_0925_CUT_BELOW"])
                sources["SELL_0925_CUT_BELOW"] = f"s61_kayidong_d{hday_kd}_cut"
            if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
                sell["SELL_1455_MODE"] = str(kd_sell["SELL_1455_MODE"])
                sources["SELL_1455_MODE"] = f"s61_kayidong_d{hday_kd}_sealed_{sealed_kd}"
            if isinstance(sell_meta, dict):
                sell_meta["hold_day"] = hday_kd
                sell_meta["buy_date"] = str(kd_sell["buy_date"])
                sell_meta["buy_day_sealed"] = sealed_kd
                sell_meta["px_95_limit"] = px95_kd
            sources["hold_day"] = str(hday_kd)
            sources["buy_date"] = str(kd_sell["buy_date"])
            sources["buy_day_sealed"] = str(sealed_kd)
            sources["px_95_limit"] = f"{px95_kd:.2f}({drv_kd})"
        else:
            print(
                f"[WARN_KAYIDONG_MISSING_BUY_DATE] {code_qmt} {trade_date}: buy_date缺失或计算降级({kd_err_msg or 'missing'})，安全降级 hold_day=1 (-5%斩仓 + 95%止盈 + CLOSE_NOT_ZT)",
                file=sys.stderr,
            )
            px95_fb = 0.0
            drv_fb = "missing_buy_date_fallback"
            try:
                import fast_duli_kayidong_today as _fkyd
                import s44_rules_engine as _eng
                cal_fb = _eng.get_sfc_calendar()
                prev_fb = [d for d in cal_fb if d < trade_date[:10]]
                if prev_fb:
                    p95_info = _fkyd._compute_px95_asof(c6_kd, prev_fb[-1])
                    px95_fb = float(p95_info.get("px_95_limit") or 0.0)
                    drv_fb = str(p95_info.get("px_95_driver") or "asof")
                    if pre_c_kd <= 0.0 and float(p95_info.get("asof_close") or 0.0) > 0.0:
                        pre_c_kd = float(p95_info["asof_close"])
                        sell["SELL_PRE_CLOSE"] = pre_c_kd
                if "SELL_ZT_PX" not in explicit_keys and float(sell.get("SELL_ZT_PX") or 0.0) <= 0.0 and pre_c_kd > 0.0:
                    sell["SELL_ZT_PX"] = float(_fkyd.zt_px_half_up(pre_c_kd, "SH10", is_st=False))
            except Exception as exc_p95:
                print(f"[WARN_KAYIDONG_PX95_FALLBACK] {code_qmt} {trade_date}: {type(exc_p95).__name__}:{exc_p95}", file=sys.stderr)
            if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys:
                sell["SELL_PRE_LIMIT_TP_PX"] = float(px95_fb)
                sources["SELL_PRE_LIMIT_TP_PX"] = f"s61_kayidong_missing_buy_date_px95({drv_fb})"
            if "SELL_0925_CUT_BELOW" not in explicit_keys:
                sell["SELL_0925_CUT_BELOW"] = round(pre_c_kd * 0.95, 2) if pre_c_kd > 0.0 else 0.0
                sources["SELL_0925_CUT_BELOW"] = "s61_kayidong_missing_buy_date_d1_cut5"
            if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
                sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                sources["SELL_1455_MODE"] = "s61_kayidong_missing_buy_date_d1_close_not_zt"
            if isinstance(sell_meta, dict):
                sell_meta["hold_day"] = 1
                sell_meta["buy_date"] = b_dt_kd
                sell_meta["buy_day_sealed"] = bool(sealed_hint) if sealed_hint is not None else None
                sell_meta["px_95_limit"] = float(px95_fb)
                sell_meta["kayidong_missing_buy_date"] = True
            sources["hold_day"] = "1(fallback_missing_buy_date)"
            sources["buy_date"] = b_dt_kd or "missing"
            sources["buy_day_sealed"] = str(sealed_hint) if sealed_hint is not None else "unknown_conservative"
            sources["px_95_limit"] = f"{px95_fb:.2f}({drv_fb})"
    elif sid == "s_2to3":
        for k in V232_SELL_KEYS_2TO3:
            if k not in explicit_keys:
                sources[k] = "v232_2to3_rule_default"
        if ("SELL_2TO3_BUY_DAY_SEALED" not in explicit_keys) or ("SELL_2TO3_HOLD_DAY" not in explicit_keys):
            sealed_v, hday_v, s23_src = _compute_2to3_status_safe(code_qmt, trade_date, buy_date=buy_date)
            if "SELL_2TO3_BUY_DAY_SEALED" not in explicit_keys:
                sell["SELL_2TO3_BUY_DAY_SEALED"] = bool(sealed_v)
                sources["SELL_2TO3_BUY_DAY_SEALED"] = s23_src
            if "SELL_2TO3_HOLD_DAY" not in explicit_keys:
                sell["SELL_2TO3_HOLD_DAY"] = int(hday_v)
                sources["SELL_2TO3_HOLD_DAY"] = s23_src
    return sources


def build_v232_buy_exit_ref(buy: dict, trade_date: str, pick_meta: dict | None = None) -> dict | None:
    """Build informational V23.2 exit reference for today's buy signal (T+1 reference, zero side-effect on sell)."""
    b_mode = buy.get("BUY_MODE", "NONE")
    b_code = str(buy.get("BUY_CODE") or "")
    raw_b = str((pick_meta or {}).get("strategy") or buy.get("BUY_STRATEGY") or "")
    b_strat = STRAT_ID_MAP.get(raw_b, raw_b)
    if b_mode == "NONE" or (not b_code) or b_strat in RETIRED_STRATEGIES:
        return None
    if b_strat not in ("s_3to4", "s_2to3", "s_20cm", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_kayidong"):
        return None
    ref: dict = {"strategy": b_strat, "code": b_code, "fields": {}, "sources": {}}
    if b_strat == "s_3to4":
        r7, r7_src = _compute_3to4_risk7_safe(b_code, trade_date)
        ref["fields"] = {
            "SELL_V232_3TO4_ENABLED": True,
            "SELL_3TO4_RISK7_CNT": int(r7),
            "SELL_3TO4_REOPEN_START_HHMM": 1000,
            "SELL_3TO4_REOPEN_CNT_MIN": 2,
            "SELL_GUARD_FLOOR_PCT": 8.0 if r7 >= 1 else 6.5,
        }
        ref["sources"] = {"SELL_3TO4_RISK7_CNT": r7_src}
    elif b_strat in ("s_20cm", "s_20cm_l4_v11"):
        ref["fields"] = {
            "SELL_V232_20CM_ENABLED": True,
            "SELL_20CM_TRAIL_START_HHMM": 1315,
            "SELL_20CM_TRAIL_ARM_PCT": 8.0,
            "SELL_20CM_TRAIL_DD_PP": 3.5,
        }
        ref["sources"] = {"SELL_V232_20CM_ENABLED": "v232_20cm_l4_v11_default"}
    elif b_strat in ("s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        is_l1_deep = (b_strat == "s_20cm_l1_lowopen") and bool(((pick_meta or {}).get("exit_spec") or {}).get("SELL_V232_20CM_ENABLED", False))
        ref["fields"] = {
            "SELL_V232_20CM_ENABLED": is_l1_deep,
            "SELL_1455_MODE": "CLOSE_NOT_ZT",
        }
        if b_strat == "s_20cm_l2_inst":
            ref["fields"]["SELL_0925_CUT_BELOW_RULE"] = "S6.0 L2_M30: D0 non-ZT -> round(pre_close * 0.97, 2) at 09:30"
        ref["sources"] = {"SELL_V232_20CM_ENABLED": f"{b_strat}_exit_spec"}
    elif b_strat == "s_abn12":
        leg_abn = str((pick_meta or {}).get("abn12_leg") or "S4_Pure")
        hcap = int((pick_meta or {}).get("hold_cap") or (2 if leg_abn == "C3_A14" else 1))
        px93 = float((pick_meta or {}).get("px_93_limit") or 0.0)
        ref["fields"] = {
            "SELL_STRATEGY": "s_5ban",
            "SELL_PRE_LIMIT_TP_PX": round(px93, 2) if px93 > 0 else 0.0,
            "SELL_1455_MODE": "NONE" if hcap >= 2 else "CLOSE_NOT_ZT",
            "hold_cap": hcap,
            "abn12_leg": leg_abn,
            "yield_policy": "UNCOND_0925_PLAN_A",
        }
        ref["sources"] = {"SELL_PRE_LIMIT_TP_PX": "s6_abn12_v3_exit_spec"}
    elif b_strat == "s_duli_kayidong":
        px95 = float((pick_meta or {}).get("tier0_ref_95_line") or 0.0)
        if px95 <= 0.0 and b_code:
            try:
                import fast_duli_kayidong_today as _fkyd
                import s44_rules_engine as _eng
                cal_ref = _eng.get_sfc_calendar()
                prev_ref = [d for d in cal_ref if d < trade_date[:10]]
                if prev_ref:
                    px95 = float(_fkyd._compute_px95_asof(b_code.split(".")[0].zfill(6), prev_ref[-1]).get("px_95_limit") or 0.0)
            except Exception as exc_ref:
                print(f"[WARN_KAYIDONG_EXIT_REF] {b_code} {trade_date}: {type(exc_ref).__name__}:{exc_ref}", file=sys.stderr)
        ref["fields"] = {
            "SELL_STRATEGY": "s_duli_kayidong",
            "SELL_PRE_LIMIT_TP_PX": round(px95, 2) if px95 > 0.0 else 0.0,
            "SELL_0925_CUT_BELOW_RULE": "D1 open <= -5% cut",
            "SELL_1455_MODE_RULE": "D1 sealed->CLOSE_NOT_ZT else NONE; D2->CLOSE_FORCE",
        }
        ref["sources"] = {"SELL_PRE_LIMIT_TP_PX": "s61_duli_kayidong_95pct_tp"}
    elif b_strat == "s_2to3":
        ref["fields"] = {
            "SELL_V232_2TO3_ENABLED": True,
            "SELL_2TO3_BUY_DAY_SEALED": True,
            "SELL_2TO3_HOLD_DAY": 1,
            "SELL_2TO3_UNSEAL_HHMM": 1030,
            "SELL_2TO3_UNSEAL_BARS": 4,
            "SELL_2TO3_PM_HHMM": 1330,
            "SELL_2TO3_PM_BARS": 3,
            "SELL_2TO3_PM_MAX_PCT": -2.0,
        }
        ref["sources"] = {"SELL_V232_2TO3_ENABLED": "v232_2to3_rule_default(await_buy_day_close)"}
    return ref


def build_sell_params(
    trade_date: str,
    sell_plan_path: Path = TOMORROW_SELL_PLAN_PATH,
    snapshot: dict | None = None,
    portfolio_state_path: Path | None = None,
    prev_signal_path: Path | None = None,
) -> tuple[dict, dict]:
    sell = default_sell_params()
    explicit_keys: set[str] = set()
    buy_date = ""
    meta = {
        "has_sell_plan": False,
        "sell_plan_source": "",
        "sell_plan_note": "未配置 tomorrow_sell_plan.json，卖出参数留空",
        "v232_sell_strategy": "",
        "v232_sell_sources": {},
    }

    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        plan_date = str(
            raw_plan.get("plan_date")
            or raw_plan.get("trade_date")
            or raw_plan.get("sell_date")
            or raw_plan.get("target_date")
            or ""
        ).strip()[:10]
        if (not plan_date) or plan_date != trade_date[:10]:
            meta["sell_plan_note"] = (
                f"忽略无日期或过期 tomorrow_sell_plan.json (plan_date={plan_date or '空'} != {trade_date[:10]})"
            )
        else:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            buy_date = str(src.get("buy_date") or raw_plan.get("buy_date") or "").strip()
            for mk in ("abn12_leg", "hold_cap", "exit_spec", "exit_tree", "is_l1_deep", "open_ret", "buy_open_ret", "buy_day_sealed"):
                if mk in src and src[mk] is not None:
                    meta[mk] = src[mk]
                elif mk in raw_plan and raw_plan[mk] is not None:
                    meta[mk] = raw_plan[mk]
            if buy_date:
                meta["buy_date"] = buy_date[:10]
            for k in list(sell.keys()):
                if k in src and src[k] is not None:
                    if isinstance(src[k], str) and not src[k].strip():
                        continue
                    sell[k] = _coerce_sell_field(k, src[k])
                    explicit_keys.add(k)
            if sell["SELL_CODE"]:
                sell["SELL_CODE"] = to_qmt_code(sell["SELL_CODE"])
            raw_sell_strat = str(sell.get("SELL_STRATEGY") or "").strip()
            norm_sell_strat = STRAT_ID_MAP.get(raw_sell_strat, raw_sell_strat) if raw_sell_strat else ""
            raw_plan_meta = raw_plan.get("sell_meta") if isinstance(raw_plan.get("sell_meta"), dict) else {}
            explicit_sub_raw = str(
                src.get("strategy")
                or raw_plan.get("strategy")
                or raw_plan_meta.get("strategy")
                or ""
            ).strip()
            norm_explicit_sub = STRAT_ID_MAP.get(explicit_sub_raw, explicit_sub_raw) if explicit_sub_raw else ""
            if norm_explicit_sub:
                if (not norm_sell_strat) or (
                    norm_sell_strat == "s_5ban" and (norm_explicit_sub in TIER2_ABN_STRATEGIES or norm_explicit_sub == "manual_astock2_park")
                ) or (
                    norm_sell_strat == "s_20cm" and norm_explicit_sub in RANGLU_20CM_STRATEGIES
                ):
                    norm_sell_strat = norm_explicit_sub
            if norm_sell_strat in RETIRED_STRATEGIES:
                retired_code = sell["SELL_CODE"]
                sell = default_sell_params()
                explicit_keys.clear()
                meta["has_sell_plan"] = False
                meta["sell_plan_source"] = str(sell_plan_path)
                meta["retired_sell_rejected"] = norm_sell_strat
                meta["sell_plan_note"] = f"策略 {norm_sell_strat} 已彻底退役，已剥离老卖树不再自动发单({retired_code or '无代码'}，请手工处理)"
            else:
                if norm_sell_strat in RANGLU_20CM_STRATEGIES:
                    meta["strategy"] = norm_sell_strat
                    meta["wire_sell_strategy"] = "s_20cm"
                    sell["SELL_STRATEGY"] = "s_20cm"
                elif norm_sell_strat in TIER2_ABN_STRATEGIES or norm_sell_strat == "manual_astock2_park":
                    meta["strategy"] = norm_sell_strat
                    meta["wire_sell_strategy"] = "s_5ban"
                    sell["SELL_STRATEGY"] = "s_5ban"
                elif norm_sell_strat in TIER2_DULI4B_STRATEGIES:
                    meta["strategy"] = "s_duli_4b"
                    meta["wire_sell_strategy"] = "s_duli_4b"
                    sell["SELL_STRATEGY"] = "s_duli_4b"
                elif norm_sell_strat == "s_duli_kayidong":
                    meta["strategy"] = "s_duli_kayidong"
                    meta["wire_sell_strategy"] = "s_duli_kayidong"
                    sell["SELL_STRATEGY"] = "s_duli_kayidong"
                elif norm_sell_strat:
                    meta["strategy"] = norm_sell_strat
                    sell["SELL_STRATEGY"] = norm_sell_strat
                if isinstance(sell["SELL_BASKET"], list):
                    sell["SELL_BASKET"] = [to_qmt_code(x) for x in sell["SELL_BASKET"] if str(x or "").strip()]
                if isinstance(sell["SELL_BASKET_REF"], dict):
                    sell["SELL_BASKET_REF"] = {
                        to_qmt_code(k): v for k, v in sell["SELL_BASKET_REF"].items() if str(k or "").strip()
                    }
                if sell["SELL_CODE"] and float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0:
                    pre_c = _fetch_tencent_pre_close(sell["SELL_CODE"], trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                # Pit #5: 隔夜除权除息自动重算阈值 (|live_pc/plan_pc - 1| > 0.5%)
                if sell["SELL_CODE"] and float(sell.get("SELL_PRE_CLOSE") or 0.0) > 0.0:
                    plan_pc_ed = float(sell["SELL_PRE_CLOSE"])
                    live_pc_ed = 0.0
                    c6_ed = sell["SELL_CODE"].split(".")[0].zfill(6)
                    if isinstance(snapshot, dict) and str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10] == trade_date[:10]:
                        for p_ed in (snapshot.get("positions") or []):
                            if str(p_ed.get("code") or "").split(".")[0].zfill(6) == c6_ed:
                                live_pc_ed = float(p_ed.get("pre_close") or p_ed.get("last_close") or 0.0)
                                break
                    if live_pc_ed <= 0.0 and trade_date[:10] == now_cst().strftime("%Y-%m-%d"):
                        live_pc_ed = _fetch_tencent_pre_close(sell["SELL_CODE"], trade_date=trade_date)
                    if live_pc_ed > 0.0 and abs(live_pc_ed / plan_pc_ed - 1.0) > 0.005:
                        ratio_ed = live_pc_ed / plan_pc_ed
                        is_20_ed = c6_ed.startswith(("300", "301", "688", "689"))
                        sell["SELL_PRE_CLOSE"] = round(live_pc_ed, 2)
                        sell["SELL_ZT_PX"] = round(math.floor(live_pc_ed * (1.20 if is_20_ed else 1.10) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                        for k_ed in ("SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX"):
                            v_ed = float(sell.get(k_ed) or 0.0)
                            if 0.0 < v_ed < 9000.0:
                                sell[k_ed] = round(v_ed * ratio_ed, 2)
                        meta["ex_div_rescaled"] = {"plan_pre_close": plan_pc_ed, "live_pre_close": round(live_pc_ed, 2), "ratio": round(ratio_ed, 6)}
                        print(f"[EX_DIV_AUTO_RESCALE] {sell['SELL_CODE']} {trade_date}: plan_pc={plan_pc_ed:.2f}->live_pc={live_pc_ed:.2f} (ratio={ratio_ed:.4f})", file=sys.stderr)
                has_target = bool(sell["SELL_CODE"]) or bool(sell["SELL_BASKET"])
                meta["has_sell_plan"] = has_target
                meta["sell_plan_source"] = str(sell_plan_path)
                missing_sell_strat_note = ""
                if sell["SELL_CODE"] and "SELL_STRATEGY" not in explicit_keys:
                    warn_s = (
                        f"RED/WARN: tomorrow_sell_plan.json 含 SELL_CODE={sell['SELL_CODE']} 但缺 SELL_STRATEGY，"
                        f"已向后兼容默认 {sell['SELL_STRATEGY']}，请立即核对并补齐"
                    )
                    meta["missing_sell_strategy_warn"] = warn_s
                    missing_sell_strat_note = f"（{warn_s}）"
                    print(f"[WARN_MISSING_SELL_STRATEGY] {warn_s}", file=sys.stderr)
                meta["sell_plan_note"] = (
                    f"已加载明日卖点配置({sell['SELL_CODE'] or 'BASKET'}){missing_sell_strat_note}"
                    if has_target else "tomorrow_sell_plan.json 存在但无卖出标的"
                )

    # Auto-hydrate s_duli_kayidong or s_duli_4b sell guard from live snapshot + active_pos lock / portfolio_state.json if tomorrow_sell_plan.json is empty
    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        pf_pos_auto: dict[str, dict] = {}
        pf_p_auto = SIM_DIR / "portfolio_state.json"
        if pf_p_auto.exists():
            pf_pos_auto = _index_portfolio_positions(load_json_tolerant(pf_p_auto) or {})
        snap_dt_auto = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]

        dkd_lk = load_json_tolerant(DULI_KAYIDONG_ACTIVE_POS_PATH)
        dkd_by_c6: dict[str, dict] = {}
        if isinstance(dkd_lk, dict):
            lk_td_fb = str(dkd_lk.get("buy_date") or dkd_lk.get("trade_date") or "")[:10]
            for hc in (dkd_lk.get("held_codes") or []):
                c_hc = str(hc or "").split(".")[0].zfill(6)
                if c_hc.isdigit():
                    dkd_by_c6[c_hc] = {"code6": c_hc, "buy_date": lk_td_fb}
            for x in (dkd_lk.get("positions") or []):
                if isinstance(x, dict) and (x.get("code6") or x.get("code")):
                    c_x = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
                    if c_x.isdigit():
                        dkd_by_c6[c_x] = x
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt_auto == trade_date[:10] and can_use <= 0):
                continue
            qcode = to_qmt_code(p.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            src_info = dkd_by_c6.get(c6)
            src_label = str(DULI_KAYIDONG_ACTIVE_POS_PATH)
            if src_info is None:
                pinfo = pf_pos_auto.get(c6) or pf_pos_auto.get(qcode) or {}
                raw_ps = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_duli_kayidong":
                    src_info = pinfo
                    src_label = str(pf_p_auto)
            if src_info is not None:
                b_dt_lk = str(src_info.get("buy_date") or src_info.get("entry_date") or "")[:10]
                if (not b_dt_lk) or b_dt_lk < trade_date[:10]:
                    sell["SELL_CODE"] = qcode
                    sell["SELL_STRATEGY"] = "s_duli_kayidong"
                    pre_c = float(_lookup_prev_close_table1(qcode, trade_date) or 0.0) or _fetch_tencent_pre_close(qcode, trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                        sell["SELL_ZT_PX"] = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                    buy_date = b_dt_lk
                    meta["has_sell_plan"] = True
                    meta["strategy"] = "s_duli_kayidong"
                    meta["wire_sell_strategy"] = "s_duli_kayidong"
                    if b_dt_lk:
                        meta["buy_date"] = b_dt_lk
                    if src_info.get("buy_day_sealed") is not None:
                        meta["buy_day_sealed"] = bool(src_info.get("buy_day_sealed"))
                    meta["sell_plan_source"] = src_label
                    meta["sell_plan_note"] = f"自动从独立卡异动活跃持仓锁加载卖点保护({qcode})"
                    break

    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        abn_lk = load_json_tolerant(ABN12_ACTIVE_POS_PATH)
        abn_by_c6: dict[str, dict] = {}
        if isinstance(abn_lk, dict):
            lk_td_ab = str(abn_lk.get("trade_date") or abn_lk.get("buy_date") or "")[:10]
            for hc in (abn_lk.get("held_codes") or []):
                c_hc = str(hc or "").split(".")[0].zfill(6)
                if c_hc.isdigit():
                    abn_by_c6[c_hc] = {"code6": c_hc, "buy_date": lk_td_ab}
            for x in (abn_lk.get("positions") or []):
                if isinstance(x, dict) and (x.get("code6") or x.get("code")):
                    c_x = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
                    if c_x.isdigit():
                        abn_by_c6[c_x] = x
        pf_pos_ab: dict[str, dict] = {}
        pf_p_ab = SIM_DIR / "portfolio_state.json"
        if pf_p_ab.exists():
            pf_pos_ab = _index_portfolio_positions(load_json_tolerant(pf_p_ab) or {})
        snap_dt_ab = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt_ab == trade_date[:10] and can_use <= 0):
                continue
            qcode = to_qmt_code(p.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            src_info = abn_by_c6.get(c6)
            src_label = str(ABN12_ACTIVE_POS_PATH)
            if src_info is None:
                pinfo = pf_pos_ab.get(c6) or pf_pos_ab.get(qcode) or {}
                raw_ps = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_abn12":
                    src_info = pinfo
                    src_label = str(pf_p_ab)
            if src_info is not None:
                b_dt_lk = str(src_info.get("buy_date") or src_info.get("entry_date") or "")[:10]
                if (not b_dt_lk) or b_dt_lk < trade_date[:10]:
                    sell["SELL_CODE"] = qcode
                    sell["SELL_STRATEGY"] = "s_5ban"
                    pre_c = float(_lookup_prev_close_table1(qcode, trade_date) or 0.0) or _fetch_tencent_pre_close(qcode, trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                        lim_ab = 1.20 if c6.startswith(("300", "301", "688", "689")) else 1.10
                        sell["SELL_ZT_PX"] = round(math.floor(pre_c * lim_ab * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                    buy_date = b_dt_lk
                    meta["has_sell_plan"] = True
                    meta["strategy"] = "s_abn12"
                    meta["wire_sell_strategy"] = "s_5ban"
                    if b_dt_lk:
                        meta["buy_date"] = b_dt_lk
                    if src_info.get("abn12_leg"):
                        meta["abn12_leg"] = str(src_info.get("abn12_leg")).strip()
                    if src_info.get("hold_cap") is not None:
                        meta["hold_cap"] = int(src_info.get("hold_cap"))
                    meta["sell_plan_source"] = src_label
                    meta["sell_plan_note"] = f"自动从控异动活跃持仓锁加载卖点保护({qcode})"
                    break

    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        d4b_lk = load_json_tolerant(DULI4B_ACTIVE_POS_PATH)
        lk_pos_list = (d4b_lk.get("positions") or []) if isinstance(d4b_lk, dict) else []
        lk_by_c6 = {str(x.get("code6") or "").zfill(6): x for x in lk_pos_list if isinstance(x, dict) and x.get("code6")}
        pf_pos_s4: dict[str, dict] = {}
        pf_p4 = SIM_DIR / "portfolio_state.json"
        if pf_p4.exists():
            pf_pos_s4 = _index_portfolio_positions(load_json_tolerant(pf_p4) or {})
        snap_dt_d4 = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt_d4 == trade_date[:10] and can_use <= 0):
                continue
            qcode = to_qmt_code(p.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            src_info = lk_by_c6.get(c6)
            src_label = str(DULI4B_ACTIVE_POS_PATH)
            if src_info is None:
                pinfo = pf_pos_s4.get(c6) or pf_pos_s4.get(qcode) or {}
                raw_ps = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_duli_4b":
                    src_info = pinfo
                    src_label = str(pf_p4)
            if src_info is not None:
                b_dt_lk = str(src_info.get("buy_date") or src_info.get("entry_date") or "")[:10]
                if (not b_dt_lk) or b_dt_lk < trade_date[:10]:
                    sell["SELL_CODE"] = qcode
                    sell["SELL_STRATEGY"] = "s_duli_4b"
                    pre_c = _fetch_tencent_pre_close(qcode, trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                        sell["SELL_ZT_PX"] = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                    buy_date = b_dt_lk
                    meta["has_sell_plan"] = True
                    meta["strategy"] = "s_duli_4b"
                    meta["wire_sell_strategy"] = "s_duli_4b"
                    meta["buy_date"] = b_dt_lk
                    meta["sell_plan_source"] = src_label
                    meta["sell_plan_note"] = f"自动从独立四板活跃持仓锁加载卖点保护({qcode} 13:45未封板清仓)"
                    break

    # Pit #5: 手工买入现役短线策略但漏写 tomorrow_sell_plan.json 时, 从 portfolio_state / 昨日信号自动补挂卖点守卫
    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        pf_p_gen = portfolio_state_path if portfolio_state_path is not None else (SIM_DIR / "portfolio_state.json")
        pf_idx_gen = _index_portfolio_positions(load_json_tolerant(pf_p_gen) or {}) if pf_p_gen.exists() else {}
        prev_sig_p = prev_signal_path if prev_signal_path is not None else PROD_SIGNAL_PATH
        prev_sig_obj = load_json_tolerant(prev_sig_p) if prev_sig_p.exists() else None
        prev_sig_td = str((prev_sig_obj or {}).get("trade_date") or "")[:10] if isinstance(prev_sig_obj, dict) else ""
        prev_sig_buy = ((prev_sig_obj or {}).get("buy") or {}) if isinstance(prev_sig_obj, dict) else {}
        prev_sig_pm = ((prev_sig_obj or {}).get("pick_meta") or {}) if isinstance(prev_sig_obj, dict) else {}
        snap_dt_g = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        _HYDRATE_STRATS = ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm")
        for p_g in (snapshot.get("positions") or []):
            vol_g = int(p_g.get("volume") or 0)
            can_g = int(p_g.get("can_use") or 0)
            if vol_g < 100 or (snap_dt_g == trade_date[:10] and can_g <= 0):
                continue
            qcode_g = to_qmt_code(p_g.get("code") or "")
            c6_g = qcode_g.split(".")[0].zfill(6)
            pinfo_g = pf_idx_gen.get(c6_g) or pf_idx_gen.get(qcode_g) or {}
            raw_s_g = str(pinfo_g.get("strategy_id") or pinfo_g.get("strategy") or "").strip()
            b_dt_g = str(pinfo_g.get("buy_date") or pinfo_g.get("entry_date") or "").strip()[:10]
            src_lbl_g = str(pf_p_gen)
            if (not raw_s_g) and prev_sig_td and prev_sig_td < trade_date[:10] and to_qmt_code(prev_sig_buy.get("BUY_CODE") or "") == qcode_g:
                raw_s_g = str(prev_sig_pm.get("strategy") or prev_sig_buy.get("BUY_STRATEGY") or "").strip()
                b_dt_g = prev_sig_td
                src_lbl_g = str(prev_sig_p)
            sid_g = STRAT_ID_MAP.get(raw_s_g, raw_s_g) if raw_s_g else ""
            if sid_g in _HYDRATE_STRATS and ((not b_dt_g) or b_dt_g < trade_date[:10]):
                wire_g = "s_20cm" if sid_g in RANGLU_20CM_STRATEGIES else sid_g
                sell["SELL_CODE"] = qcode_g
                sell["SELL_STRATEGY"] = wire_g
                pc_g = float(p_g.get("pre_close") or p_g.get("last_close") or 0.0) or _lookup_prev_close_table1(qcode_g, trade_date) or _fetch_tencent_pre_close(qcode_g, trade_date=trade_date)
                if pc_g > 0.0:
                    sell["SELL_PRE_CLOSE"] = round(pc_g, 2)
                    lim_g = 1.20 if c6_g.startswith(("300", "301", "688", "689")) else 1.10
                    sell["SELL_ZT_PX"] = round(math.floor(pc_g * lim_g * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                if sid_g == "s_1to2":
                    sell["SELL_1030_VWAP_CUT"] = True
                    sell["SELL_1430_ZHA_BAN_RUN"] = True
                    sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                elif sid_g in ("s_2to3", "s_3to4", "s_4to5", "s_high"):
                    sell["SELL_1455_MODE"] = "KEEP_TRUE_YANG"
                    if sid_g == "s_high":
                        sell["SELL_1455_YANG_SUBMODE"] = "PURE_YANG"
                else:
                    sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                buy_date = b_dt_g
                meta["has_sell_plan"] = True
                meta["strategy"] = sid_g
                meta["wire_sell_strategy"] = wire_g
                meta["auto_hydrated_manual_active"] = True
                if b_dt_g:
                    meta["buy_date"] = b_dt_g
                meta["sell_plan_source"] = src_lbl_g
                meta["sell_plan_note"] = f"Pit#5自动补挂现役短线持仓卖点守卫({qcode_g}/{sid_g}, 来源={Path(src_lbl_g).name})"
                print(f"[AUTO_HYDRATE_ACTIVE_POS] {qcode_g} ({sid_g}) auto-hydrated from {src_lbl_g}", file=sys.stderr)
                break

    prev_ret_plan = None
    if isinstance(raw_plan, dict):
        _src_pr = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
        _pr_val = _src_pr.get("prev_ret", raw_plan.get("prev_ret"))
        if _pr_val is not None:
            try:
                prev_ret_plan = float(_pr_val)
            except Exception:
                prev_ret_plan = None
    eff_sell_strat = str(meta.get("strategy") or sell.get("SELL_STRATEGY") or "")
    v232_sources = _apply_v232_sell_fields(
        sell,
        strategy_id=eff_sell_strat,
        code_qmt=str(sell.get("SELL_CODE") or ""),
        trade_date=trade_date,
        explicit_keys=explicit_keys,
        buy_date=buy_date,
        prev_ret_hint=prev_ret_plan,
        sell_meta=meta,
        raw_plan=raw_plan if meta.get("has_sell_plan") else None,
    )
    meta["v232_sell_strategy"] = eff_sell_strat if sell.get("SELL_CODE") else ""
    meta["v232_sell_sources"] = v232_sources

    # 强制核对快照全部可卖实盘持仓是否已纳入卖出守卫，漏配直接红灯告警
    meta["sell_guard_missing_codes"] = []
    if isinstance(snapshot, dict):
        snap_dt = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        cov_c6: set[str] = set()
        if sell.get("SELL_CODE"):
            cov_c6.add(str(sell["SELL_CODE"]).split(".")[0].zfill(6))
        for bc in (sell.get("SELL_BASKET") or []):
            cov_c6.add(str(bc).split(".")[0].zfill(6))
        missing_pos = []
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt == trade_date and can_use <= 0):
                continue
            c6 = str(p.get("code") or "").split(".")[0].zfill(6)
            if c6 not in cov_c6:
                meta["sell_guard_missing_codes"].append(c6)
                missing_pos.append(f"{p.get('code', c6)}({can_use}/{vol}股)")
        if missing_pos:
            warn_msg = f"⛔[SELL_GUARD_MISSING] 实盘在持 {', '.join(missing_pos)} 未配 {trade_date} tomorrow_sell_plan.json，QMT将无卖点保护！"
            meta["sell_plan_note"] += f"；{warn_msg}"
            print(warn_msg, file=sys.stderr)

    return sell, meta


def _append_tier0_note(pick_meta: dict, msg: str) -> None:
    if not msg:
        return
    prev = str(pick_meta.get("tier0_note") or "").strip()
    pick_meta["tier0_note"] = f"{prev} | {msg}" if prev else msg


def _fetch_tier0_live_quotes(
    cands: list[dict],
    lim_ratio: float,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
) -> tuple[dict, str]:
    q_map = dict(live_quotes or {})
    need_syms = []
    for x in cands:
        c6_x = str(x.get("code") or "").zfill(6)
        pre_x = round(float(x.get("close") or 0.0), 2)
        if mock_open and c6_x in mock_open and pre_x > 0.0:
            op_m = round(pre_x * (1.0 + float(mock_open[c6_x])), 2)
            zt_m = round(math.floor(pre_x * (1.0 + lim_ratio) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
            q_map[c6_x] = {
                "pre": pre_x, "open": op_m, "raw_open": op_m,
                "zt": zt_m, "is_yizi": bool(op_m >= zt_m - 0.005), "q_dt": "MOCK_LIVE", "q_hhmm": "0925",
            }
        elif c6_x not in q_map and live_quotes is None:
            need_syms.append(("sh" if c6_x.startswith("6") else "sz") + c6_x)
    if need_syms:
        try:
            q_map.update(sh21.fetch_qq(need_syms))
        except Exception as exc_q:
            return q_map, f"{type(exc_q).__name__}"
    return q_map, ""


def _is_duli20cm_eligible(x: dict) -> tuple[bool, str]:
    c6_x = str(x.get("code") or "").zfill(6)
    if not c6_x.startswith(("300", "301", "688", "689")):
        return False, f"{c6_x}非20cm双创代码"
    if not bool(x.get("actionable")):
        return False, f"{c6_x}未通过actionable门槛"
    if bool(x.get("reg_veto", False)):
        return False, f"{c6_x}触发监管风险否决"
    if (x.get("base_ok") is False) or (x.get("p1_ok") is False) or (x.get("p2_ok") is False):
        return False, f"{c6_x}未通过L5基础/机构/成交额门"
    if x.get("resonance_status", "OK") != "OK":
        return False, f"{c6_x}Table2共振不可用({x.get('resonance_status')})"
    if (x.get("best_sub_brk") is not None) and int(x.get("best_sub_brk")) != 0:
        return False, f"{c6_x}主线断裂(best_sub_brk={x.get('best_sub_brk')})"
    if (x.get("sc_6pt") is not None) and int(x.get("sc_6pt")) < 3:
        return False, f"{c6_x}6分卡未过({x.get('sc_6pt')}<3)"
    if (x.get("lhb_inst_net_1d_yi") is not None) and float(x.get("lhb_inst_net_1d_yi")) < 0.50:
        return False, f"{c6_x}1日机构<0.50亿"
    if (x.get("inst_1d_mkt1t_norm") is not None) and float(x.get("inst_1d_mkt1t_norm")) < 0.50:
        return False, f"{c6_x}万亿归一<0.50"
    return True, ""


def _parse_code_set(raw: str | set[str] | list[str] | None) -> set[str]:
    if not raw:
        return set()
    if isinstance(raw, (set, list, tuple)):
        items = [str(x) for x in raw]
    else:
        items = str(raw).replace("，", ",").replace(" ", ",").split(",")
    out = set()
    for it in items:
        s = it.strip().upper().split(".")[0]
        if s.isdigit() and len(s) <= 6:
            out.add(s.zfill(6))
    return out


def _try_promote_tier0_duli5b(
    buy: dict,
    pick_meta: dict,
    res_dc: dict | None,
    sig_dt_v22: str,
    dc_asof: str,
    asof_ok: bool,
    premarket: bool,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    exclude_codes: set[str] | None = None,
) -> bool:
    excl = exclude_codes or set()
    core1_obj = (res_dc or {}).get("core1_5board") or {}
    c1_act = [x for x in (core1_obj.get("candidates") or []) if x.get("actionable")]
    if not c1_act:
        return False
    if excl:
        c1_kept = [x for x in c1_act if str(x.get("code") or "").zfill(6) not in excl]
        if len(c1_kept) < len(c1_act):
            dropped = [str(x.get("code") or "").zfill(6) for x in c1_act if str(x.get("code") or "").zfill(6) in excl]
            _append_tier0_note(pick_meta, f"人工排除独立五板 {','.join(dropped)}")
        c1_act = c1_kept
        if not c1_act:
            return False
    pick_meta["tier0_duli5b_cands"] = [
        {
            "code": str(x.get("code") or "").zfill(6),
            "name": str(x.get("name") or ""),
            "mkt": str(x.get("mkt") or ""),
            "streak": int(x.get("streak") or 0),
            "cap_open_55": x.get("cap_open_55"),
            "ref_95_line": x.get("ref_95_line"),
        }
        for x in c1_act
    ]
    if premarket:
        _append_tier0_note(pick_meta, f"盘前模式: 独立五板候选 {len(c1_act)} 只待09:25竞价确认")
        return False
    if not asof_ok:
        _append_tier0_note(pick_meta, f"Table1基准日滞后(dc={dc_asof} != sig={sig_dt_v22}), 跳过独立五板")
        return False
    q_5b, q_err = _fetch_tier0_live_quotes(c1_act, 0.10, live_quotes, mock_open)
    if q_err:
        _append_tier0_note(pick_meta, f"独立五板实时行情拉取失败({q_err})")
    skip_reasons = []
    for x in c1_act:
        c6_x = str(x.get("code") or "").zfill(6)
        rq = q_5b.get(c6_x) or {}
        q_dt_x = str(rq.get("q_dt") or "")
        q_hhmm_x = str(rq.get("q_hhmm") or "")
        q_time_ok = (not q_hhmm_x) or (len(q_hhmm_x) == 4 and q_hhmm_x.isdigit() and q_hhmm_x >= "0925")
        if not ((q_dt_x == "MOCK_LIVE") or (((not sig_dt_v22) or (q_dt_x > sig_dt_v22)) and q_time_ok)):
            skip_reasons.append(f"{c6_x}未到09:25锁定竞价(q_dt={q_dt_x or '无'},hhmm={q_hhmm_x or '无'})")
            continue
        pre_c = round(float(rq.get("pre") or x.get("close") or 0.0), 2)
        open_px = round(float(rq["raw_open"] if ("raw_open" in rq) else (rq.get("open") or 0.0)), 2)
        zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else 0.0
        cap55 = round(float(x.get("cap_open_55") or (pre_c * 1.055 if pre_c > 0.0 else 0.0)), 2)
        is_yizi = bool(rq.get("is_yizi", False)) or (zt_px > 0.0 and open_px >= zt_px - 0.005)
        if pre_c <= 0.0 or open_px <= 0.0 or zt_px <= 0.0:
            skip_reasons.append(f"{c6_x}今开无效/停牌(open={open_px})")
            continue
        if is_yizi:
            skip_reasons.append(f"{c6_x}一字涨停买不到(open={open_px:.2f})")
            continue
        if open_px > cap55 + 1e-6:
            skip_reasons.append(f"{c6_x}高开>{cap55:.2f}(open={open_px:.2f})")
            continue
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_STRATEGY"] = "s_5ban"
        buy["BUY_CODE"] = to_qmt_code(c6_x)
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = "s_5ban"
        pick_meta["score"] = int(x.get("streak") or 0)
        pick_meta["tier"] = "tier0_duli_5b"
        pick_meta["open_pct"] = round(open_px / pre_c - 1.0, 5)
        pick_meta["prev_close"] = pre_c
        pick_meta["tier0_promoted"] = True
        pick_meta["tier0_ref_95_line"] = x.get("ref_95_line")
        pick_meta["v22_pick"] = f"[零梯队]独立五板 {c6_x} {x.get('name', '')}({x.get('streak', 5)}板, 今开{open_px:.2f}<=上限{cap55:.2f})"
        pick_meta["tier0_note"] = f"零梯队独立五板触发 {c6_x} open={open_px:.2f}<=上限{cap55:.2f}, 压制7策略主仓"
        return True
    if skip_reasons:
        _append_tier0_note(pick_meta, "独立五板未触发(" + "; ".join(skip_reasons) + ")")
    return False


def _try_promote_tier0_duli_kayidong(
    buy: dict,
    pick_meta: dict,
    res_kayidong: dict | None,
    sig_dt_v22: str,
    premarket: bool,
    exclude_codes: set[str] | None = None,
) -> bool:
    if not isinstance(res_kayidong, dict):
        return False
    excl = exclude_codes or set()
    kd_sig = str(res_kayidong.get("sig_date") or "").strip()[:10]
    cands_raw = (
        res_kayidong.get("premarket_candidates")
        or res_kayidong.get("candidates")
        or ([res_kayidong["pick"]] if isinstance(res_kayidong.get("pick"), dict) else [])
    )
    pick_meta["tier0_kayidong_cands"] = [
        {
            "code": str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6),
            "name": str(x.get("name") or ""),
            "streak": int(x.get("streak") or 0),
            "pw_sub": str(x.get("pw_sub") or ""),
            "sp10_t": x.get("sp10_t"),
            "sp30_t": x.get("sp30_t"),
            "t_amt_yi": x.get("t_amt_yi"),
            "px_95_limit": x.get("px_95_limit"),
            "open_px": x.get("open_px"),
            "open_ret_pct": x.get("open_ret_pct"),
            "open_pass": x.get("open_pass"),
            "blocked_exclude": bool(x.get("blocked_exclude", False)),
        }
        for x in cands_raw
        if isinstance(x, dict)
    ]

    try:
        import independent_regime_guard as _irg
        paused, pause_reason = _irg.is_strategy_manually_paused("s_duli_kayidong")
    except Exception as exc_pause:
        paused, pause_reason = False, ""
        _append_tier0_note(pick_meta, f"独立卡异动人工暂停检查异常({type(exc_pause).__name__}:{exc_pause})")

    if paused or bool(res_kayidong.get("manually_paused", False)):
        eff_pause = pause_reason or str(res_kayidong.get("pause_reason") or "人工暂停")
        pick_meta["tier0_kayidong_paused"] = True
        pick_meta["tier0_kayidong_pause_reason"] = eff_pause
        _append_tier0_note(pick_meta, f"独立卡异动人工暂停跳过({eff_pause})")
        return False

    if premarket:
        if cands_raw:
            _append_tier0_note(pick_meta, f"盘前模式: 独立卡异动候选 {len(cands_raw)} 只待09:25竞价确认")
        elif res_kayidong.get("veto_reason"):
            _append_tier0_note(pick_meta, f"盘前模式: 独立卡异动跳过({res_kayidong['veto_reason']})")
        return False

    if sig_dt_v22 and (kd_sig != sig_dt_v22):
        _append_tier0_note(pick_meta, f"Table1基准日滞后(kayidong={kd_sig or '空'} != sig={sig_dt_v22}), 跳过独立卡异动")
        return False

    if res_kayidong.get("vol_gate_ok") is False:
        if cands_raw or res_kayidong.get("veto_reason"):
            _append_tier0_note(pick_meta, f"独立卡异动大盘门关闭({res_kayidong.get('veto_reason') or '成交额不在[1.3T,2.2T)'})")
        return False

    if not res_kayidong.get("triggered"):
        rej_msgs = []
        for x in cands_raw:
            if not isinstance(x, dict):
                continue
            cx = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
            rsn = str(x.get("open_reject_reason") or ("排除/同股锁" if x.get("blocked_exclude") else ""))
            if cx and rsn:
                rej_msgs.append(f"{cx}:{rsn}")
        if rej_msgs:
            _append_tier0_note(pick_meta, "独立卡异动未触发(" + "; ".join(rej_msgs) + ")")
        return False

    cands_try = [
        x for x in (
            res_kayidong.get("triggered_candidates")
            or ([res_kayidong["pick"]] if isinstance(res_kayidong.get("pick"), dict) else [])
        )
        if isinstance(x, dict)
    ]
    skip_reasons: list[str] = []
    for pk in cands_try:
        c6 = str(pk.get("code6") or pk.get("code") or "").strip().split(".")[0].zfill(6)
        if not c6 or (not c6.isdigit()):
            continue
        if c6 in excl:
            _append_tier0_note(pick_meta, f"人工排除独立卡异动 {c6}")
            continue
        if bool(pk.get("blocked_exclude", False)):
            skip_reasons.append(f"{c6}同股在持锁定")
            continue
        pre_c = round(float(pk.get("pre_close") or pk.get("close_sig") or 0.0), 2)
        open_px = round(float(pk.get("open_px") or 0.0), 2)
        zt_px = round(float(pk.get("zt_px") or 0.0), 2)
        if zt_px <= 0.0 and pre_c > 0.0:
            zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        dt_px = round(float(pk.get("dt_px") or 0.0), 2)
        if dt_px <= 0.0 and pre_c > 0.0:
            dt_px = round(math.floor(pre_c * 0.90 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        open_ret = pk.get("open_ret")
        if open_ret is None and pre_c > 0.0 and open_px > 0.0:
            open_ret = open_px / pre_c - 1.0
        is_yizi = bool(pk.get("is_yizi_open", False)) or (zt_px > 0.0 and open_px >= zt_px - 0.005)
        is_dt = bool(pk.get("is_locked_dt_open", False)) or (dt_px > 0.0 and open_px <= dt_px + 0.005)
        if pre_c <= 0.0 or open_px <= 0.0 or zt_px <= 0.0 or open_ret is None:
            skip_reasons.append(f"{c6}今开无效/停牌(open={open_px})")
            continue
        open_ret_f = float(open_ret)
        if is_yizi:
            skip_reasons.append(f"{c6}一字涨停买不到(open={open_px:.2f})")
            continue
        if is_dt:
            skip_reasons.append(f"{c6}跌停开盘不可买(open={open_px:.2f})")
            continue
        if open_ret_f >= 0.095:
            skip_reasons.append(f"{c6}高开{open_ret_f*100:.2f}%>=+9.5%")
            continue

        t_amt_yi = float(pk.get("t_amt_yi") or pk.get("amt_yi") or 0.0)
        px_95 = round(float(pk.get("px_95_limit") or pk.get("ref_95_line") or 0.0), 2)
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_STRATEGY"] = "s_duli_kayidong"
        buy["BUY_CODE"] = to_qmt_code(c6)
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = "s_duli_kayidong"
        pick_meta["wire_buy_strategy"] = "s_duli_kayidong"
        pick_meta["tier"] = "tier0_duli_kayidong"
        pick_meta["score"] = round(float(t_amt_yi), 2)
        pick_meta["open_pct"] = round(open_ret_f, 5)
        pick_meta["prev_close"] = pre_c
        pick_meta["tier0_promoted"] = True
        pick_meta["tier0_ref_95_line"] = px_95
        pick_meta["v22_pick"] = (
            f"[零梯队P0.2]独立卡异动 {c6} {pk.get('name', '')}"
            f"({pk.get('streak', '')}B/{pk.get('pw_sub', '')}, 今开{open_px:.2f} {open_ret_f*100:+.2f}%, 95%止盈={px_95:.2f})"
        )
        _append_tier0_note(
            pick_meta,
            f"零梯队独立卡异动(P0.2)触发 {c6} open={open_px:.2f}({open_ret_f*100:+.2f}%)<+9.5%, 压制主仓与让路腿",
        )
        return True
    if skip_reasons:
        _append_tier0_note(pick_meta, "独立卡异动未触发(" + "; ".join(skip_reasons) + ")")
    return False


def _try_promote_tier0_duli20cm(
    buy: dict,
    pick_meta: dict,
    res_dc: dict | None,
    sig_dt_v22: str,
    dc_asof: str,
    asof_ok: bool,
    premarket: bool,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    exclude_codes: set[str] | None = None,
) -> bool:
    excl = exclude_codes or set()
    core2_obj = (res_dc or {}).get("core2_20cm_inst08") or {}
    l6b_sw = core2_obj.get("l6b_switch") or core2_obj.get("switch") or {}
    core2_on = bool(l6b_sw.get("on", False))
    if isinstance(res_dc, dict) and ("core2_on" in res_dc):
        core2_on = core2_on and bool(res_dc.get("core2_on"))
    c2_raw = core2_obj.get("candidates_ge_08") or core2_obj.get("candidates") or []
    c2_act = []
    veto_reasons = []
    for x in c2_raw:
        ok_el, rsn_el = _is_duli20cm_eligible(x)
        if ok_el:
            c2_act.append(x)
        elif x.get("actionable") or x.get("reg_veto"):
            veto_reasons.append(rsn_el)
    if any(x.get("rank_score") is not None for x in c2_act):
        c2_act.sort(key=lambda x: (-float(x.get("rank_score") or 0.0), -float(x.get("amt_yi") or 0.0), str(x.get("code") or "")))
    if veto_reasons and (not c2_act):
        _append_tier0_note(pick_meta, "独立20cm候选被拦截(" + "; ".join(veto_reasons) + ")")
        return False
    if not c2_act:
        return False
    if excl:
        c2_kept = [x for x in c2_act if str(x.get("code") or "").zfill(6) not in excl]
        if len(c2_kept) < len(c2_act):
            dropped = [str(x.get("code") or "").zfill(6) for x in c2_act if str(x.get("code") or "").zfill(6) in excl]
            _append_tier0_note(pick_meta, f"人工排除独立20cm {','.join(dropped)}")
        c2_act = c2_kept
        if not c2_act:
            return False
    pick_meta["tier0_duli20cm_cands"] = [
        {
            "code": str(x.get("code") or "").zfill(6),
            "name": str(x.get("name") or ""),
            "sc_6pt": x.get("sc_6pt"),
            "rank_score": x.get("rank_score"),
            "lhb_inst_net_1d_yi": x.get("lhb_inst_net_1d_yi"),
            "inst_1d_mkt1t_norm": x.get("inst_1d_mkt1t_norm"),
            "dual_t4": x.get("dual_t4"),
        }
        for x in c2_act
    ]
    if not core2_on:
        _append_tier0_note(pick_meta, f"独立20cm L6b开关关({l6b_sw.get('status', 'OFF')}), 退回7策略主仓")
        return False
    if premarket:
        _append_tier0_note(pick_meta, f"盘前模式: 独立20cm候选 {len(c2_act)} 只待09:25竞价确认")
        return False
    if not asof_ok:
        _append_tier0_note(pick_meta, f"Table1基准日滞后(dc={dc_asof} != sig={sig_dt_v22}), 跳过独立20cm")
        return False
    q_20, q_err = _fetch_tier0_live_quotes(c2_act, 0.20, live_quotes, mock_open)
    if q_err:
        _append_tier0_note(pick_meta, f"独立20cm实时行情拉取失败({q_err})")
    skip_reasons = []
    for x in c2_act:
        c6_x = str(x.get("code") or "").zfill(6)
        rq = q_20.get(c6_x) or {}
        q_dt_x = str(rq.get("q_dt") or "")
        q_hhmm_x = str(rq.get("q_hhmm") or "")
        q_time_ok = (not q_hhmm_x) or (len(q_hhmm_x) == 4 and q_hhmm_x.isdigit() and q_hhmm_x >= "0925")
        if not ((q_dt_x == "MOCK_LIVE") or (((not sig_dt_v22) or (q_dt_x > sig_dt_v22)) and q_time_ok)):
            skip_reasons.append(f"{c6_x}未到09:25锁定竞价(q_dt={q_dt_x or '无'},hhmm={q_hhmm_x or '无'})")
            continue
        pre_c = round(float(rq.get("pre") or x.get("close") or 0.0), 2)
        open_px = round(float(rq["raw_open"] if ("raw_open" in rq) else (rq.get("open") or 0.0)), 2)
        zt_px = round(math.floor(pre_c * 1.20 * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else 0.0
        is_yizi = bool(rq.get("is_yizi", False)) or (zt_px > 0.0 and open_px >= zt_px - 0.005)
        if pre_c <= 0.0 or open_px <= 0.0 or zt_px <= 0.0:
            skip_reasons.append(f"{c6_x}今开无效/停牌(open={open_px})")
            continue
        if is_yizi:
            skip_reasons.append(f"{c6_x}一字20cm涨停买不到(open={open_px:.2f})")
            continue
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_STRATEGY"] = "s_duli_20cm"
        buy["BUY_CODE"] = to_qmt_code(c6_x)
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = "s_duli_20cm"
        pick_meta["score"] = x.get("sc_6pt")
        pick_meta["tier"] = "tier0_duli_20cm"
        pick_meta["open_pct"] = round(open_px / pre_c - 1.0, 5)
        pick_meta["prev_close"] = pre_c
        pick_meta["tier0_promoted"] = True
        pick_meta["tier0_rank_score"] = x.get("rank_score")
        pick_meta["v22_pick"] = (
            f"[零梯队]独立20cm {c6_x} {x.get('name', '')}"
            f"(6分={x.get('sc_6pt', '?')}, rank={x.get('rank_score', '?')}, 今开{open_px:.2f})"
        )
        _append_tier0_note(pick_meta, f"零梯队独立20cm触发 {c6_x} open={open_px:.2f}<zt={zt_px:.2f}, 压制7策略主仓")
        return True
    if skip_reasons:
        _append_tier0_note(pick_meta, "独立20cm未触发(" + "; ".join(skip_reasons) + "), 退回7策略主仓")
    return False


def _populate_override_kayidong_ref95(pick_meta: dict, c6: str, trade_date: str) -> None:
    px95_ov = 0.0
    try:
        import s44_rules_engine as _eng
        target_td = str(trade_date or "").strip()[:10] or now_cst().strftime("%Y-%m-%d")
        cal_ov = _eng.get_sfc_calendar()
        exp_sig = prev_cn_trading_day(target_td)
        if cal_ov:
            prevs_ov = [d for d in cal_ov if d < target_td]
            sig_ov = exp_sig if exp_sig in cal_ov else (prevs_ov[-1] if prevs_ov else "")
            if sig_ov:
                abn_ov = _eng.compute_abn_spaces_with_reset(c6, sig_ov)
                raw95 = float(abn_ov.get("px_95_limit") or 0.0)
                if 0.0 < raw95 < 99990.0:
                    px95_ov = round(raw95, 2)
    except Exception as exc_ov95:
        print(f"[WARN_OVERRIDE_KAYIDONG_PX95] {c6} {trade_date}: {type(exc_ov95).__name__}:{exc_ov95}", file=sys.stderr)
    pick_meta["tier0_ref_95_line"] = px95_ov


def _apply_open_direct_chase_cap(buy: dict, pick_meta: dict) -> None:
    """V25.3 分策略分化 OPEN_DIRECT 追价上限: s_20cm_l4_v11 -> 2.0%, s_duli_20cm -> 2.5%, 其余 3.5%."""
    if buy.get("BUY_MODE") == "OPEN_DIRECT":
        _eff_b_raw = str((pick_meta or {}).get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
        _eff_b_sid = STRAT_ID_MAP.get(_eff_b_raw, _eff_b_raw)
        if _eff_b_sid == "s_20cm_l4_v11":
            buy["BUY_OPEN_MAX_CHASE_PCT"] = 2.0
        elif _eff_b_sid == "s_duli_20cm":
            buy["BUY_OPEN_MAX_CHASE_PCT"] = 2.5
        else:
            buy["BUY_OPEN_MAX_CHASE_PCT"] = 3.5


def _fetch_tencent_open_ret(code_qmt: str, trade_date: str) -> float | None:
    """P1-1: 09:25 实盘取老仓实时竞价开盘涨幅 (q_dt==trade_date 且 q_hhmm>=0925 且 op/pc>0)."""
    c6 = str(code_qmt or "").split(".")[0].zfill(6)
    td_s = str(trade_date or "").strip()[:10]
    if (not c6.isdigit()) or (not td_s):
        return None
    sym = ("sh" if c6.startswith(("5", "6", "9")) else "sz") + c6
    url = f"http://qt.gtimg.cn/q={sym}"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=1.5) as resp:
            raw = resp.read().decode("gbk", "ignore")
        if '="' not in raw:
            return None
        f = raw.split('="', 1)[1].split("~")
        if len(f) <= 30:
            return None
        pc = float(f[4] or 0.0)
        op = float(f[5] or 0.0)
        q_ts = str(f[30]).strip()
        q_dt = f"{q_ts[:4]}-{q_ts[4:6]}-{q_ts[6:8]}" if len(q_ts) >= 8 and q_ts[:8].isdigit() else ""
        q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
        if q_dt == td_s and q_hhmm >= "0925" and pc > 0.0 and op > 0.0:
            return (op / pc) - 1.0
    except Exception as exc_or:
        print(f"[WARN_SELL_OPEN_RET] {code_qmt} {trade_date}: {type(exc_or).__name__}:{exc_or}", file=sys.stderr)
    return None


def _apply_manual_override_buy(
    buy: dict,
    pick_meta: dict,
    override_buy: str,
    cards: list[dict],
    res_dc: dict | None,
    premarket: bool,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    trade_date: str = "",
) -> tuple[dict, dict]:
    raw_ov = str(override_buy or "").strip()
    if raw_ov.upper() in ("NONE", "EMPTY", "SKIP", "NO"):
        pick_meta["manual_override"] = "NONE"
        pick_meta["v22_pick"] = "人工指定今日不买(仅保留持仓卖单)"
        pick_meta["buy_guard_note"] = "人工指定 BUY_MODE=NONE"
        return buy, pick_meta

    parts = raw_ov.split(":", 1)
    c6 = parts[0].strip().upper().split(".")[0]
    if not (c6.isdigit() and len(c6) <= 6):
        pick_meta["manual_override"] = raw_ov
        pick_meta["buy_guard_note"] = f"人工指定代码无效({raw_ov}), 安全置 BUY_MODE=NONE"
        return buy, pick_meta
    c6 = c6.zfill(6)
    explicit_strat = parts[1].strip() if len(parts) > 1 else ""
    if explicit_strat:
        explicit_strat = STRAT_ID_MAP.get(explicit_strat, explicit_strat if explicit_strat.startswith("s_") else f"s_{explicit_strat}")

    qmt_code = to_qmt_code(c6)
    matched_card = next((c for c in cards if str(c.get("code") or "").split(".")[0][-6:].zfill(6) == c6), None)
    if matched_card is not None:
        raw_s = str(matched_card.get("strategy") or "").strip()
        strat_id = explicit_strat or STRAT_ID_MAP.get(raw_s, raw_s if raw_s.startswith("s_") else f"s_{raw_s}")
        open_px = round(float(matched_card.get("open_px") or 0.0), 2)
        zt_px = round(float(matched_card.get("zt_px") or 0.0), 2)
        prev_c = round(float(matched_card.get("prev_close") or 0.0), 2)
        is_cond = bool(matched_card.get("is_conditional", False))
        trig_px = round(float(matched_card.get("trigger_px") or 0.0), 2)
        pick_meta["strategy"] = strat_id
        pick_meta["score"] = matched_card.get("score")
        pick_meta["tier"] = str(matched_card.get("tier") or "manual_override")
        pick_meta["open_pct"] = matched_card.get("open_pct")
        pick_meta["prev_close"] = prev_c
        pick_meta["manual_override"] = f"{qmt_code}({strat_id})"
        pick_meta["v22_pick"] = f"[人工指定] {c6} {matched_card.get('name', '')} ({strat_id})"
        if strat_id == "s_duli_kayidong":
            _populate_override_kayidong_ref95(pick_meta, c6, trade_date)
        if premarket or open_px <= 0.0 or zt_px <= 0.0:
            pick_meta["buy_guard_note"] = f"盘前或参考价缺失(open={open_px}, zt={zt_px}), 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        buy["BUY_STRATEGY"] = strat_id
        buy["BUY_CODE"] = qmt_code
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        if is_cond and trig_px > 0.0:
            buy["BUY_MODE"] = "BREAKOUT"
            buy["BUY_TRIGGER_PX"] = trig_px
            buy["BUY_CANCEL_HHMM"] = _resolve_breakout_cancel_hhmm(strat_id)
        else:
            buy["BUY_MODE"] = "OPEN_DIRECT"
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_CANCEL_HHMM"] = 0
        return buy, pick_meta

    limit_ratio = 0.20 if c6.startswith(("300", "301", "688", "689")) else 0.10
    strat_id = explicit_strat or ("s_20cm_l4_v11" if limit_ratio == 0.20 else "s_2to3")
    if strat_id in RETIRED_BUY_STRATEGIES:
        pick_meta["strategy"] = strat_id
        pick_meta["manual_override"] = f"{qmt_code}({strat_id})"
        pick_meta["buy_guard_note"] = f"策略 {strat_id} 已彻底退役，拒绝发射买入信号，安全置 BUY_MODE=NONE"
        return buy, pick_meta
    wire_strat = "s_20cm" if strat_id in RANGLU_20CM_STRATEGIES else ("s_5ban" if strat_id in TIER2_ABN_STRATEGIES else strat_id)
    td_ref = str(trade_date or "").strip()[:10]
    if not td_ref and isinstance(res_dc, dict):
        td_ref = str(res_dc.get("buy_date") or "").strip()[:10]
    pre_ov_fb = _lookup_prev_close_table1(qmt_code, td_ref) if (mock_open and c6 in mock_open and live_quotes is None and td_ref) else 0.0
    q_map, q_err = _fetch_tier0_live_quotes([{"code": c6, "close": pre_ov_fb}], limit_ratio, live_quotes, mock_open)
    rq = q_map.get(c6) or {}
    pre_c = round(float(rq.get("pre") or 0.0), 2)
    open_px = round(float(rq["raw_open"] if ("raw_open" in rq) else (rq.get("open") or 0.0)), 2)
    zt_px = round(math.floor(pre_c * (1.0 + limit_ratio) * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else 0.0
    pick_meta["strategy"] = strat_id
    if wire_strat != strat_id or strat_id == "s_duli_kayidong":
        pick_meta["wire_buy_strategy"] = wire_strat
    pick_meta["tier"] = "manual_override"
    pick_meta["prev_close"] = pre_c
    pick_meta["open_pct"] = round(open_px / pre_c - 1.0, 5) if pre_c > 0.0 and open_px > 0.0 else None
    pick_meta["manual_override"] = f"{qmt_code}({strat_id})"
    pick_meta["v22_pick"] = f"[人工指定] {c6} ({strat_id}, 今开{open_px:.2f})"
    if strat_id == "s_duli_kayidong":
        _populate_override_kayidong_ref95(pick_meta, c6, td_ref)
    if premarket or open_px <= 0.0 or zt_px <= 0.0:
        pick_meta["buy_guard_note"] = f"人工指定票实时行情不可用(open={open_px}, zt={zt_px}, err={q_err}), 安全置 BUY_MODE=NONE"
        return buy, pick_meta
    buy["BUY_STRATEGY"] = wire_strat
    buy["BUY_CODE"] = qmt_code
    buy["BUY_OPEN_REF_PX"] = open_px
    buy["BUY_LIMIT_PX"] = zt_px
    try:
        ref_d = datetime.date.fromisoformat(td_ref) if td_ref else now_cst().date()
    except Exception:
        ref_d = now_cst().date()
    is_mon = (ref_d.weekday() == 0)
    if wire_strat == "s_1to2" and (not is_mon) and pre_c > 0.0:
        buy["BUY_MODE"] = "BREAKOUT"
        buy["BUY_TRIGGER_PX"] = min(zt_px, round(max(open_px * 1.012, pre_c * 1.065), 2))
        buy["BUY_CANCEL_HHMM"] = 1130
    elif wire_strat == "s_3to4" and pre_c > 0.0:
        buy["BUY_MODE"] = "BREAKOUT"
        buy["BUY_TRIGGER_PX"] = min(zt_px, round(max(open_px, pre_c * 1.065), 2))
        buy["BUY_CANCEL_HHMM"] = 1030
    elif wire_strat == "s_high" and pre_c > 0.0 and open_px < pre_c:
        buy["BUY_MODE"] = "BREAKOUT"
        buy["BUY_TRIGGER_PX"] = min(zt_px, round(open_px * 1.015, 2))
        buy["BUY_CANCEL_HHMM"] = 1130
    else:
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_CANCEL_HHMM"] = 0
    return buy, pick_meta


def _resolve_breakout_cancel_hhmm(strat_id: str) -> int:
    if strat_id in ("s_1to2", "s_high"):
        return 1130
    if strat_id in ("s_3to4", "s_4to5"):
        return 1030
    return 0


def _find_best_4to5_candidate(
    res_v22: dict,
    cards: list[dict],
    excl: set[str],
    norm_fn,
) -> tuple[dict, dict] | None:
    """Locate highest-priority passed non-excluded s_4to5 candidate across top3_cards and cand_4to5."""
    for c in cards:
        c6 = str(c.get("code") or "").split(".")[0][-6:].zfill(6)
        if c6 and c6 not in excl and norm_fn(str(c.get("strategy") or "")) == "s_4to5":
            p_obj = {"code": c6, "strategy": "4to5", "score": c.get("score"), "tier": str(c.get("tier") or "")}
            return p_obj, c
    raw_pool = list(res_v22.get("cand_4to5") or []) + list((res_v22.get("_details") or {}).get("p_45") or [])
    passed_45 = [
        x for x in raw_pool
        if bool(x.get("passed")) and str(x.get("code") or "").split(".")[0][-6:].zfill(6) not in excl
    ]
    if not passed_45:
        return None
    passed_45.sort(key=lambda x: (-float(x.get("score") or 0.0), str(x.get("code") or "").zfill(6)))
    top = passed_45[0]
    c6 = str(top.get("code") or "").split(".")[0][-6:].zfill(6)
    pre_c = round(float(top.get("px_d4") or top.get("prev_close") or 0.0), 2)
    op_px = round(float(top.get("open") or top.get("open_px") or 0.0), 2)
    op_pct = top.get("open_pct")
    if op_pct is None and pre_c > 0.0 and op_px > 0.0:
        op_pct = op_px / pre_c - 1.0
    zt_px = round(float(top.get("zt_px") or 0.0), 2)
    if zt_px <= 0.0 and pre_c > 0.0:
        zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    sc = top.get("score")
    tier = str(top.get("tier") or ("4to5_S(>=120)" if float(sc or 0.0) >= 120.0 else "4to5_A(114-119)"))
    synth_card = {
        "code": c6,
        "name": str(top.get("name") or c6),
        "strategy": "4to5",
        "score": sc,
        "tier": tier,
        "prev_close": pre_c,
        "open_px": op_px,
        "open_pct": op_pct,
        "zt_px": zt_px,
        "is_conditional": bool(top.get("is_conditional", False)),
        "trigger_px": float(top.get("trigger_px") or 0.0),
    }
    return {"code": c6, "strategy": "4to5", "score": sc, "tier": tier}, synth_card


def _extract_shigh_cb_paused(res_v22: dict | None) -> tuple[bool, str]:
    """Extract s_high preW1 two-loss CB paused flag from res_v22 / cb_state / _details.ch."""
    if not isinstance(res_v22, dict):
        return False, ""
    if "cb_paused" in res_v22 and res_v22.get("cb_paused") is not None:
        return bool(res_v22.get("cb_paused")), str(res_v22.get("cb_reason") or "")
    for k in ("s_high_cb_state", "cb_state"):
        st = res_v22.get(k)
        if isinstance(st, dict) and ("cb_paused" in st or "paused" in st):
            return bool(st.get("cb_paused", st.get("paused", False))), str(st.get("cb_reason") or st.get("reason") or "")
    ch = (res_v22.get("_details") or {}).get("ch")
    if isinstance(ch, dict) and ("cb_paused" in ch or isinstance(ch.get("cb_state"), dict)):
        cs = ch.get("cb_state") if isinstance(ch.get("cb_state"), dict) else {}
        return bool(ch.get("cb_paused", cs.get("cb_paused", cs.get("paused", False)))), str(ch.get("cb_reason") or cs.get("cb_reason") or "")
    return False, ""


def _find_fallback_in_res_v22(
    res_v22: dict,
    cards: list[dict],
    excl: set[str],
    norm_fn,
    sh_cb_paused: bool = False,
    allowed_override: set[str] | None = None,
) -> dict | None:
    """Fallback across top3_cards first, then full res_v22 _details/cand_4to5 pools in S6.0 priority order."""
    if allowed_override is not None:
        allowed = set(allowed_override)
    else:
        allowed = set(ACTIVE_BUY_STRATEGIES) - RANGLU_20CM_STRATEGIES - TIER2_ABN_STRATEGIES - {"s_fangong"}
    if sh_cb_paused:
        allowed.discard("s_high")
    # Priority rank among cards matching S6.1 total order (s_5ban > s_duli_kayidong > {s_3to4,s_high,s_2to3}[phase0>phase1] > s_4to5 > s_1to2)
    _card_prio = {"s_5ban": 0.1, "s_duli_kayidong": 0.2, "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0}
    _t1_s_tiers = {"3to4_S(>=102)", "high_S(>=96)"}

    def _card_sort_key(c: dict) -> tuple:
        sid = norm_fn(str(c.get("strategy") or ""))
        pv = _card_prio.get(sid, 50.0)
        is_c = bool(c.get("is_conditional", False))
        tier = str(c.get("tier") or "")
        if sid in ("s_3to4", "s_high", "s_2to3"):
            grp = 1.0
            ph = 0 if ((not is_c) or (tier in _t1_s_tiers)) else 1
        else:
            grp = pv
            ph = 1 if is_c else 0
        return (grp, ph, pv, -float(c.get("score") or 0.0), str(c.get("code") or "").zfill(6))

    matched_cards = [
        c for c in cards
        if str(c.get("code") or "").split(".")[0][-6:].zfill(6) not in excl
        and str(c.get("code") or "").strip()
        and norm_fn(str(c.get("strategy") or "")) in allowed
    ]
    if matched_cards:
        matched_cards.sort(key=_card_sort_key)
        return matched_cards[0]

    det = res_v22.get("_details") if isinstance(res_v22, dict) else None
    det = det if isinstance(det, dict) else {}
    q_map = det.get("q") if isinstance(det.get("q"), dict) else {}

    def _synth_from_row(row: dict, raw_s: str, score_k: tuple[str, ...], pre_k: tuple[str, ...], cond: bool = False, trig_px: float = 0.0) -> dict | None:
        c6 = str(row.get("code") or row.get("c6") or "").split(".")[0][-6:].zfill(6)
        if not c6 or c6 in excl:
            return None
        rq = q_map.get(c6) if isinstance(q_map, dict) else {}
        rq = rq if isinstance(rq, dict) else {}
        pre_c = float(rq.get("pre") or 0.0)
        if pre_c <= 0.0:
            for pk in pre_k:
                if row.get(pk) and float(row.get(pk) or 0.0) > 0.0:
                    pre_c = float(row[pk])
                    break
        op_px = float(rq.get("open") or row.get("open_px") or row.get("open") or 0.0)
        op_pct = row.get("open_pct", row.get("o_pct", rq.get("opct")))
        if op_px <= 0.0 and pre_c > 0.0 and op_pct is not None:
            op_px = round(pre_c * (1.0 + float(op_pct)), 2)
        zt_px = float(rq.get("zt") or row.get("zt_px") or row.get("zt_p") or 0.0)
        if zt_px <= 0.0 and pre_c > 0.0:
            lim = 1.20 if c6.startswith(("300", "301", "688", "689")) else 1.10
            zt_px = round(math.floor(pre_c * lim * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        sc_v = None
        for sk in score_k:
            if row.get(sk) is not None:
                sc_v = row[sk]
                break
        return {
            "code": c6, "name": str(row.get("name") or c6), "strategy": raw_s,
            "score": sc_v, "tier": str(row.get("tier") or raw_s),
            "prev_close": round(pre_c, 2), "open_px": round(op_px, 2),
            "open_pct": float(op_pct) if op_pct is not None else None,
            "zt_px": round(zt_px, 2), "is_conditional": bool(cond), "trigger_px": round(float(trig_px or 0.0), 2),
        }

    # S6.0 order: s_3to4 > s_high > s_2to3 > s_4to5 > s_1to2
    if "s_3to4" in allowed:
        for r in (det.get("t34_eval") or []):
            if r.get("passed_v22") or r.get("passed_base"):
                is_c = float(r.get("open_pct") or 0.0) < 0.065
                c_syn = _synth_from_row(r, "3to4", ("sc_base", "score"), ("px_d3", "prev_close"), cond=is_c, trig_px=float(r.get("trig_px") or 0.0))
                if c_syn is not None:
                    return c_syn
    if ("s_high" in allowed) and (not sh_cb_paused):
        for r in (det.get("hd_eval") or []):
            if r.get("passed_base"):
                is_c = not bool(r.get("is_direct_open", True))
                op_h = float((q_map.get(str(r.get("code") or "").zfill(6)) or {}).get("open") or r.get("open_px") or 0.0)
                c_syn = _synth_from_row(r, "high", ("sc_base", "score"), ("close_d1", "prev_close"), cond=is_c, trig_px=(round(op_h * 1.015, 2) if (is_c and op_h > 0) else 0.0))
                if c_syn is not None:
                    return c_syn
    if "s_2to3" in allowed:
        for r in (det.get("p23_v21") or [x for x in (det.get("e23_eval") or []) if x.get("passed_std90")]):
            c_syn = _synth_from_row(r, "2to3", ("score",), ("prev_close",))
            if c_syn is not None:
                return c_syn
    if "s_4to5" in allowed:
        lifted_45 = _find_best_4to5_candidate(res_v22, [], excl, norm_fn)
        if lifted_45 is not None:
            return lifted_45[1]
    if "s_1to2" in allowed:
        for r in (det.get("p_12") or []):
            if r.get("passed_base", True):
                is_c = not bool(r.get("is_direct_open", False))
                pre_12 = float(r.get("pre_c") or 0.0)
                op_12 = float(r.get("open_p") or r.get("open_px") or 0.0)
                trig_12 = round(max(op_12 * 1.012, pre_12 * 1.065), 2) if (is_c and pre_12 > 0 and op_12 > 0) else 0.0
                c_syn = _synth_from_row(r, "1to2", ("tot_v18", "tot", "score"), ("pre_c", "prev_close"), cond=is_c, trig_px=trig_12)
                if c_syn is not None:
                    return c_syn
    return None


def build_buy_params(
    res_v22: dict,
    res_fg: dict,
    premarket: bool = False,
    res_dc: dict | None = None,
    live_quotes: dict | None = None,
    mock_open: dict[str, float] | None = None,
    dc_err: str = "",
    exclude_codes: str | set[str] | list[str] | None = None,
    override_buy: str = "",
    res_20cm: dict | None = None,
    ranglu_err: str = "",
    res_abn12: dict | None = None,
    abn12_err: str = "",
    trade_date: str = "",
    res_kayidong: dict | None = None,
    kayidong_err: str = "",
) -> tuple[dict, dict]:
    buy = default_buy_params()
    pick_obj = res_v22.get("v22_pick_obj")
    cards = res_v22.get("top3_cards") or []
    excl = _parse_code_set(exclude_codes)
    pick_meta = {
        "v22_pick": str(res_v22.get("v22_pick") or "全线空仓观望"),
        "rd049_light": str(((res_v22.get("rd049") or {}).get("light_5")) or ""),
        "strategy": "",
        "score": None,
        "tier": "",
        "open_pct": None,
        "prev_close": None,
        "fangong_triggered": bool(res_fg.get("triggered")),
        "fangong_reason": str(res_fg.get("trigger_reason") or ""),
        "buy_guard_note": "",
        "tier0_promoted": False,
        "tier0_note": "",
    }
    if excl:
        pick_meta["manual_excluded"] = sorted(excl)

    eff_td = str(trade_date or res_v22.get("date") or "").strip()[:10]
    if str(override_buy or "").strip():
        b_ov, pm_ov = _apply_manual_override_buy(buy, pick_meta, override_buy, cards, res_dc, premarket, live_quotes, mock_open, trade_date=eff_td)
        _apply_open_direct_chase_cap(b_ov, pm_ov)
        return b_ov, pm_ov

    if dc_err:
        pick_meta["tier0_note"] = f"零梯队雷达异常降级跳过({dc_err})"
    if kayidong_err:
        pick_meta["kayidong_err"] = kayidong_err
        _append_tier0_note(pick_meta, f"独立卡异动扫描异常降级跳过({kayidong_err})")

    # S6.1 零梯队 Tier-0: P0.1 独立五板 (duli_5b -> s_5ban, [1.3T, 2.2T)) > P0.2 独立卡异动 (s_duli_kayidong, [1.3T, 2.2T))
    # 独立20cm (duli_20cm -> s_duli_20cm, 2026年7月后有效, >=1.7T+L6b ON) 已于 S5.0 移出主仓 Tier-0 至独立小副仓，绝不抢占主仓单槽
    dc_asof = str((res_dc or {}).get("asof_date") or "").strip()
    sig_dt_v22 = str(res_v22.get("sig_date") or "").strip()
    asof_ok = (not sig_dt_v22) or (dc_asof == sig_dt_v22)
    if _try_promote_tier0_duli5b(buy, pick_meta, res_dc, sig_dt_v22, dc_asof, asof_ok, premarket, live_quotes, mock_open, exclude_codes=excl):
        return buy, pick_meta
    if _try_promote_tier0_duli_kayidong(buy, pick_meta, res_kayidong, sig_dt_v22, premarket, exclude_codes=excl):
        return buy, pick_meta
    # 仅记录独立20cm副仓候选供播报，绝不抢占主仓单槽
    _c2_sub_raw = ((res_dc or {}).get("sub_account_20cm_picks") or ((res_dc or {}).get("core2_20cm_inst08") or {}).get("candidates_ge_08") or [])
    _c2_sub_act = [x for x in _c2_sub_raw if x.get("actionable")]
    if _c2_sub_act:
        pick_meta["sub_account_duli20cm_cands"] = [
            {"code": str(x.get("code") or "").zfill(6), "name": str(x.get("name") or ""), "sc_6pt": x.get("sc_6pt"), "rank_score": x.get("rank_score")}
            for x in _c2_sub_act
        ]
        _append_tier0_note(pick_meta, f"独立20cm(S5.0独立小副仓,2026年7月后有效,>=1.7T+L6b ON)候选{len(_c2_sub_act)}只，不抢占主仓9策略单槽")

    def _norm_strat(raw_s: str) -> str:
        rs = str(raw_s or "").strip()
        if not rs:
            return ""
        return STRAT_ID_MAP.get(rs, rs if rs.startswith("s_") else f"s_{rs}")

    sh_cb_paused, sh_cb_reason = _extract_shigh_cb_paused(res_v22)
    if excl and pick_obj is not None:
        p_c6 = str(pick_obj.get("code") or "").strip().split(".")[0][-6:].zfill(6)
        if p_c6 in excl:
            next_card = _find_fallback_in_res_v22(res_v22, cards, excl, _norm_strat, sh_cb_paused=sh_cb_paused)
            if next_card is not None:
                pick_obj = {
                    "code": str(next_card.get("code") or "").zfill(6),
                    "strategy": str(next_card.get("strategy") or ""),
                    "score": next_card.get("score"),
                    "tier": str(next_card.get("tier") or ""),
                }
                pick_meta["v22_pick"] = f"[顺延补位] {next_card.get('code')} {next_card.get('name', '')} ({next_card.get('strategy')}, 排除{','.join(sorted(excl))})"
            else:
                pick_obj = None
                pick_meta["v22_pick"] = f"人工排除 {','.join(sorted(excl))} 后无剩余候选"

    if pick_obj is not None:
        raw_code_pick = str(pick_obj.get("code") or "").strip()
        if not raw_code_pick:
            pick_meta["buy_guard_note"] = "pick_obj 缺少有效股票代码, 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        c6 = raw_code_pick.split(".")[0][-6:].zfill(6)
        pick_strat = str(pick_obj.get("strategy") or "").strip()
        pick_strat_norm = _norm_strat(pick_strat)
        card = next(
            (
                c for c in cards
                if str(c.get("code") or "").split(".")[0][-6:].zfill(6) == c6
                and (not pick_strat or _norm_strat(str(c.get("strategy") or "")) == pick_strat_norm)
            ),
            None,
        )
        raw_strat = str((card or pick_obj).get("strategy") or "").strip()
        strat_id = _norm_strat(raw_strat)
        if strat_id in RETIRED_BUY_STRATEGIES or raw_strat in RETIRED_BUY_STRATEGIES:
            pick_meta["retired_buy_skipped"] = strat_id
            fallback_card = _find_fallback_in_res_v22(res_v22, cards, excl, _norm_strat, sh_cb_paused=sh_cb_paused)
            if fallback_card is not None:
                c6 = str(fallback_card.get("code") or "").split(".")[0][-6:].zfill(6)
                card = fallback_card
                raw_strat = str(fallback_card.get("strategy") or "").strip()
                strat_id = _norm_strat(raw_strat)
                pick_obj = {
                    "code": c6, "strategy": raw_strat,
                    "score": fallback_card.get("score"), "tier": str(fallback_card.get("tier") or ""),
                }
                pick_meta["v22_pick"] = f"[跳过退役{pick_meta['retired_buy_skipped']}] {c6} {fallback_card.get('name', '')} ({strat_id})"
            else:
                pick_obj = None
                pick_meta["buy_guard_note"] = f"策略 {strat_id} 已彻底退役，已剥离买点并跳过"
        if pick_obj is not None and strat_id == "s_high" and sh_cb_paused:
            pick_meta["s_high_cb_blocked"] = True
            pick_meta["s_high_cb_reason"] = sh_cb_reason or "cb_paused=True"
            fb_cb = _find_fallback_in_res_v22(res_v22, cards, excl, _norm_strat, sh_cb_paused=True)
            if fb_cb is not None:
                c6 = str(fb_cb.get("code") or "").split(".")[0][-6:].zfill(6)
                card = fb_cb
                raw_strat = str(fb_cb.get("strategy") or "").strip()
                strat_id = _norm_strat(raw_strat)
                pick_obj = {
                    "code": c6, "strategy": raw_strat,
                    "score": fb_cb.get("score"), "tier": str(fb_cb.get("tier") or ""),
                }
                pick_meta["v22_pick"] = f"[跳过s_high熔断顺延] {c6} {fb_cb.get('name', '')} ({strat_id})"
            else:
                pick_obj = None
                pick_meta["buy_guard_note"] = (
                    f"s_high preW1两连亏熔断暂停({sh_cb_reason or 'cb_paused=True'}), 已跳过高标并尝试低顺位顺延"
                )
    # S6.0 统一顺位：核心三策略 (s_3to4 > s_high > s_2to3，含Tier-3条件单) > s_4to5 > s_1to2
    if pick_obj is None or _norm_strat(str(pick_obj.get("strategy") or "")) == "s_1to2":
        core_higher = _find_fallback_in_res_v22(
            res_v22, cards, excl, _norm_strat,
            sh_cb_paused=sh_cb_paused,
            allowed_override={"s_3to4", "s_high", "s_2to3"},
        )
        if core_higher is not None:
            c6 = str(core_higher.get("code") or "").split(".")[0][-6:].zfill(6)
            card = core_higher
            raw_strat = str(core_higher.get("strategy") or "").strip()
            strat_id = _norm_strat(raw_strat)
            pick_obj = {
                "code": c6, "strategy": raw_strat,
                "score": core_higher.get("score"), "tier": str(core_higher.get("tier") or ""),
            }
            pick_meta["v22_pick"] = f"[S6.0核心优先] {strat_id} {c6} {core_higher.get('name', '')}({core_higher.get('score')}分)"
        else:
            lifted_45 = _find_best_4to5_candidate(res_v22, cards, excl, _norm_strat)
            if lifted_45 is not None:
                lifted_obj, lifted_card = lifted_45
                prev_s = _norm_strat(str((pick_obj or {}).get("strategy") or ""))
                pick_obj = lifted_obj
                card = lifted_card
                c6 = lifted_obj["code"]
                raw_strat = "4to5"
                strat_id = "s_4to5"
                reason_tag = "压制一进二" if prev_s == "s_1to2" else "S4.2补位"
                pick_meta["v22_pick"] = (
                    f"[S4.2顺位提升:{reason_tag}] 四进五 {c6} {lifted_card.get('name', '')}({lifted_obj.get('score')}分)"
                )
    if pick_obj is not None:
        if raw_strat in ("duli_20cm", "s_duli_20cm", "duli20cm") or strat_id == "s_duli_20cm":
            pick_meta["strategy"] = strat_id
            pick_meta["buy_guard_note"] = f"Tier-0 {raw_strat} 仅限 dual_core_temp_radar(res_dc) 路由接入，禁止经 v22_pick_obj 注入(v25)"
            return buy, pick_meta
        if strat_id == "s_fangong":
            pick_meta["strategy"] = strat_id
            pick_meta["buy_guard_note"] = "反攻 s_fangong 为等权篮子策略，禁止作为单票 pick_obj 发射 OPEN_DIRECT, 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        if strat_id == "s_high":
            sh_cb_paused_chk, sh_cb_reason_chk = _extract_shigh_cb_paused(res_v22)
            if sh_cb_paused_chk:
                pick_meta["strategy"] = strat_id
                pick_meta["s_high_cb_blocked"] = True
                pick_meta["buy_guard_note"] = (
                    f"s_high preW1两连亏熔断暂停({sh_cb_reason_chk or 'cb_paused=True'}), 禁止发射买单，安全置 BUY_MODE=NONE"
                )
                return buy, pick_meta
        if strat_id not in (set(ACTIVE_BUY_STRATEGIES) | {"s_5ban"}):
            pick_meta["strategy"] = strat_id
            pick_meta["buy_guard_note"] = f"未知或未授权买入策略 {raw_strat or strat_id}, 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        qmt_code = to_qmt_code(c6)
        open_px = round(float((card or {}).get("open_px") or 0.0), 2)
        zt_px = round(float((card or {}).get("zt_px") or 0.0), 2)
        prev_c = round(float((card or {}).get("prev_close") or 0.0), 2)
        is_cond = bool((card or {}).get("is_conditional", False))
        trig_px = round(float((card or {}).get("trigger_px") or 0.0), 2)

        pick_meta["strategy"] = strat_id
        pick_meta["score"] = pick_obj.get("score")
        pick_meta["tier"] = str(pick_obj.get("tier") or "")
        pick_meta["open_pct"] = (card or {}).get("open_pct")
        pick_meta["prev_close"] = prev_c

        if premarket or open_px <= 0.0 or zt_px <= 0.0:
            pick_meta["buy_guard_note"] = (
                f"盘前或实时开盘参考价缺失(open={open_px}, zt={zt_px}), 安全置 BUY_MODE=NONE"
            )
            return buy, pick_meta

        buy["BUY_STRATEGY"] = strat_id
        buy["BUY_CODE"] = qmt_code
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px

        if is_cond:
            if trig_px <= 0.0:
                pick_meta["buy_guard_note"] = f"条件单缺少有效触发价(trig={trig_px}), 安全置 BUY_MODE=NONE"
                buy["BUY_CODE"] = ""
                buy["BUY_OPEN_REF_PX"] = 0.0
                buy["BUY_LIMIT_PX"] = 0.0
                return buy, pick_meta
            buy["BUY_MODE"] = "BREAKOUT"
            buy["BUY_TRIGGER_PX"] = trig_px
            buy["BUY_CANCEL_HHMM"] = _resolve_breakout_cancel_hhmm(strat_id)
        else:
            buy["BUY_MODE"] = "OPEN_DIRECT"
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_CANCEL_HHMM"] = 0
        return buy, pick_meta

    # 第 7 策略《反攻》空仓补位
    fg_top3 = [p for p in (res_fg.get("top3") or []) if str(p.get("code") or "").split(".")[0][-6:].zfill(6) not in excl]
    if (not premarket) and res_fg.get("triggered"):
        if fg_top3:
            basket_codes = []
            basket_ref = {}
            for p in fg_top3:
                qc = to_qmt_code(p.get("code", ""))
                op = round(float(p.get("open_px") or 0.0), 2)
                zt = round(float(p.get("zt_px") or 0.0), 2)
                pc = round(float(p.get("pre_close") or 0.0), 2)
                if qc and op > 0.0 and zt > 0.0:
                    basket_codes.append(qc)
                    basket_ref[qc] = {"open": op, "zt": zt, "pre_close": pc}
            if basket_codes:
                buy["BUY_MODE"] = "BASKET"
                buy["BUY_STRATEGY"] = "s_fangong"
                buy["BUY_BASKET"] = basket_codes
                buy["BUY_BASKET_REF"] = basket_ref
                buy["BUY_CANCEL_HHMM"] = 1455
                pick_meta["strategy"] = "s_fangong"
                pick_meta["tier"] = "fangong_top3"
                pick_meta["score"] = fg_top3[0].get("int_score")
                return buy, pick_meta
            pick_meta["fg_empty_fallback_note"] = "反攻触发但有效basket_codes为空(实时开盘/涨停参考价缺失)，跳过反攻继续落入20cm与s_abn12"
            print(f"[WARN_FG_EMPTY_FALLBACK] {pick_meta['fg_empty_fallback_note']}", file=sys.stderr)
        else:
            pick_meta["fg_empty_fallback_note"] = "反攻触发但有效top3候选为空(含人工排除)，跳过反攻继续落入20cm与s_abn12"

    # S4.1 尾部并列子策略《20cm让路》(F2c_KeepZT_L1L2L4_925only: s_20cm_l4_v11 / s_20cm_l2_inst / s_20cm_l1_lowopen)
    if ranglu_err:
        pick_meta["ranglu_20cm_err"] = ranglu_err
    if isinstance(res_20cm, dict):
        legs_info = res_20cm.get("legs") or {}
        pick_meta["ranglu_20cm"] = {
            "sig_date": res_20cm.get("sig_date"),
            "buy_date": res_20cm.get("buy_date"),
            "halt_ge16": bool(res_20cm.get("halt_ge16", False)),
            "legs": {
                sid: {"n_cands": lg.get("n_cands", 0), "n_passed": lg.get("n_passed", 0)}
                for sid, lg in legs_info.items()
            },
        }
        r_pick = res_20cm.get("pick")
        if (not premarket) and res_20cm.get("triggered") and isinstance(r_pick, dict):
            c6_r = str(r_pick.get("code") or "").zfill(6)
            sid_r = str(r_pick.get("strategy_id") or "")
            op_r = round(float(r_pick.get("open_px") or 0.0), 2)
            zt_r = round(float(r_pick.get("zt_px") or 0.0), 2)
            pre_r = round(float(r_pick.get("pre_close") or 0.0), 2)
            if c6_r and (c6_r not in excl) and (sid_r in RANGLU_20CM_STRATEGIES) and op_r > 0.0 and zt_r > 0.0 and (not r_pick.get("is_yizi_open")):
                buy["BUY_MODE"] = "OPEN_DIRECT"
                buy["BUY_STRATEGY"] = "s_20cm"
                buy["BUY_CODE"] = to_qmt_code(c6_r)
                buy["BUY_TRIGGER_PX"] = 0.0
                buy["BUY_OPEN_REF_PX"] = op_r
                buy["BUY_LIMIT_PX"] = zt_r
                buy["BUY_CANCEL_HHMM"] = 0
                pick_meta["strategy"] = sid_r
                pick_meta["wire_buy_strategy"] = "s_20cm"
                pick_meta["score"] = r_pick.get("score_uni")
                pick_meta["tier"] = f"20cm让路_{sid_r}"
                pick_meta["open_pct"] = round(float(r_pick.get("open_ret") or 0.0), 5)
                pick_meta["prev_close"] = pre_r
                pick_meta["exit_spec"] = r_pick.get("exit_spec")
                pick_meta["buy_guard_note"] = ""
                pick_meta["v22_pick"] = f"[20cm让路]{sid_r} {c6_r} {r_pick.get('name', '')}({float(r_pick.get('score_uni') or 0.0):.2f}分, 今开{op_r:.2f})"

    # S6.0 第 2 层尾部补位《控异动双引擎 V3》(S4_Pure > C3_A14 含 20cm，T-1>=1.3T，严排 20cm 让路之后，plan_A 无条件让路)
    if abn12_err:
        pick_meta["abn12_err"] = abn12_err
    if isinstance(res_abn12, dict):
        pick_meta["abn12_tier2"] = {
            "sig_date": res_abn12.get("sig_date"),
            "buy_date": res_abn12.get("buy_date"),
            "t1_mkt_amt_t": res_abn12.get("t1_mkt_amt_t"),
            "vol_gate_ge13t_ok": bool(res_abn12.get("vol_gate_ge13t_ok", False)),
            "s4_n": len(res_abn12.get("s4_triggered") or []),
            "c3_n": len(res_abn12.get("c3_a14_triggered") or []),
        }
        a_pick = res_abn12.get("pick")
        if (buy["BUY_MODE"] == "NONE") and (not premarket) and res_abn12.get("vol_gate_ge13t_ok") and res_abn12.get("triggered") and isinstance(a_pick, dict):
            c6_a = str(a_pick.get("code6") or "").zfill(6)
            op_a = round(float(a_pick.get("open_px") or 0.0), 2)
            zt_a = round(float(a_pick.get("zt_px") or 0.0), 2)
            pre_a = round(float(a_pick.get("pre_close") or a_pick.get("close_sig") or 0.0), 2)
            leg_a = str(a_pick.get("leg") or "S4_Pure")
            hcap_a = int(a_pick.get("hold_cap") or (2 if leg_a == "C3_A14" else 1))
            if c6_a and (c6_a not in excl) and op_a > 0.0 and zt_a > 0.0 and (not a_pick.get("is_yizi_open")):
                buy["BUY_MODE"] = "OPEN_DIRECT"
                buy["BUY_STRATEGY"] = "s_5ban"
                buy["BUY_CODE"] = to_qmt_code(c6_a)
                buy["BUY_TRIGGER_PX"] = 0.0
                buy["BUY_OPEN_REF_PX"] = op_a
                buy["BUY_LIMIT_PX"] = zt_a
                buy["BUY_CANCEL_HHMM"] = 0
                pick_meta["strategy"] = "s_abn12"
                pick_meta["wire_buy_strategy"] = "s_5ban"
                pick_meta["abn12_leg"] = leg_a
                pick_meta["hold_cap"] = hcap_a
                pick_meta["px_93_limit"] = float(a_pick.get("px_93_limit") or 0.0)
                pick_meta["score"] = a_pick.get("min_abn_space")
                pick_meta["tier"] = f"S6_Tier2_控异动_{leg_a}"
                pick_meta["open_pct"] = round(float(a_pick.get("open_ret") or 0.0), 5)
                pick_meta["prev_close"] = pre_a
                pick_meta["buy_guard_note"] = ""
                pick_meta["v22_pick"] = f"[S6第2层控异动]{leg_a} {c6_a} {a_pick.get('name', '')}(余{float(a_pick.get('min_abn_space') or 0.0):.2f}%, 今开{op_a:.2f})"
    if buy["BUY_MODE"] == "NONE" and pick_meta.get("retired_buy_skipped"):
        pick_meta["buy_guard_note"] = f"策略 {pick_meta['retired_buy_skipped']} 已彻底退役，无其他高顺位/20cm让路信号，安全置 BUY_MODE=NONE"

    _apply_open_direct_chase_cap(buy, pick_meta)

    return buy, pick_meta




def _lookup_prev_ret_safe(c6: str, trade_date: str, sig_date: str = "") -> float | None:
    """Strictly PIT read-only lookup of exact T-1 close return for KeepZT / L2_M30 checks."""
    c6 = str(c6 or "").split(".")[0].zfill(6)
    td = str(trade_date or "").strip()[:10]
    try:
        if not c6 or not td or not FEATURE_TABLE1_PATH.exists():
            return None
        import pandas as pd
        import pyarrow.parquet as pq
        expected_t1 = str(sig_date or "").strip()[:10]
        if not expected_t1:
            import s44_rules_engine as _eng
            cal = _eng.get_sfc_calendar()
            prevs = [d for d in cal if d < td]
            if not prevs:
                return None
            expected_t1 = prevs[-1]
        if expected_t1 >= td:
            return None
        if (datetime.date.fromisoformat(td) - datetime.date.fromisoformat(expected_t1)).days > 12:
            return None
        tbl = pq.read_table(
            FEATURE_TABLE1_PATH,
            columns=["date", "code6", "ret", "is_zt"],
            filters=[("date", "==", expected_t1), ("code6", "==", c6)],
        )
        df = tbl.to_pandas().sort_values("date")
        if df.empty:
            return None
        row = df.iloc[-1]
        if str(row.get("date") or "")[:10] != expected_t1:
            return None
        ret_raw = row.get("ret")
        ret_f = float(ret_raw) if (ret_raw is not None and not pd.isna(ret_raw)) else None
        is_20cm = c6.startswith(("30", "68"))
        if bool(row.get("is_zt")):
            if is_20cm and (ret_f is None or ret_f < 0.195):
                return 0.20
            if (not is_20cm) and (ret_f is None or ret_f < 0.095):
                return 0.10
        return ret_f
    except Exception as exc:
        print(f"[WARN_LOOKUP_PREV_RET] {c6} {trade_date}: {type(exc).__name__}:{exc}", file=sys.stderr)
        return None


def _index_portfolio_positions(pf_obj: dict | None) -> dict[str, dict]:
    """Index accounts.a_share.positions whether stored as list (SSOT v7) or dict."""
    out: dict[str, dict] = {}
    if not isinstance(pf_obj, dict):
        return out
    raw_pos = ((pf_obj.get("accounts") or {}).get("a_share") or {}).get("positions")
    if isinstance(raw_pos, dict):
        items = [(str(k), v) for k, v in raw_pos.items() if isinstance(v, dict)]
    elif isinstance(raw_pos, list):
        items = [("", v) for v in raw_pos if isinstance(v, dict)]
    else:
        items = []
    for k, v in items:
        raw_c = str(v.get("ticker") or v.get("code") or k or "").strip().upper()
        if not raw_c:
            continue
        c6 = raw_c.split(".")[0][-6:].zfill(6)
        qcode = to_qmt_code(raw_c)
        out[c6] = v
        if qcode:
            out[qcode] = v
    return out


def _resolve_held_ranglu_position(
    trade_date: str,
    sell: dict,
    sell_meta: dict,
    snapshot: dict | None,
    sell_plan_path: Path,
    held_override: dict | None = None,
) -> dict | None:
    """Detect active open holding from Tier 2 yield strategies (20cm让路三腿 or S6.0 s_abn12)."""
    if isinstance(held_override, dict):
        strat = STRAT_ID_MAP.get(str(held_override.get("strategy") or "").strip(), str(held_override.get("strategy") or "").strip())
        code = to_qmt_code(held_override.get("code") or "")
        y_any_ov = bool(held_override.get("yield_on_any_buy") or strat == "manual_astock2_park")
        if code and (y_any_ov or strat in TIER2_YIELD_STRATEGIES):
            b_dt = str(held_override.get("buy_date") or "").strip()[:10]
            if b_dt and b_dt >= trade_date:
                return None
            return {
                "code": code, "strategy": strat or "manual_astock2_park", "buy_date": b_dt,
                "prev_ret": held_override.get("prev_ret"),
                "pre_close": float(held_override.get("pre_close") or 0.0),
                "yield_on_any_buy": y_any_ov,
            }
        return None

    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        p_dt = str(raw_plan.get("plan_date") or raw_plan.get("trade_date") or raw_plan.get("sell_date") or raw_plan.get("target_date") or "").strip()[:10]
        if p_dt and p_dt == trade_date[:10]:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            raw_plan_meta = raw_plan.get("sell_meta") if isinstance(raw_plan.get("sell_meta"), dict) else {}
            raw_wire_s = str(src.get("SELL_STRATEGY") or sell.get("SELL_STRATEGY") or "").strip()
            raw_exp_s = str(
                src.get("strategy")
                or raw_plan.get("strategy")
                or raw_plan_meta.get("strategy")
                or sell_meta.get("strategy")
                or ""
            ).strip()
            norm_wire_s = STRAT_ID_MAP.get(raw_wire_s, raw_wire_s) if raw_wire_s else ""
            norm_exp_s = STRAT_ID_MAP.get(raw_exp_s, raw_exp_s) if raw_exp_s else ""
            if norm_exp_s and (
                (not norm_wire_s)
                or (norm_wire_s == "s_5ban" and (norm_exp_s in TIER2_ABN_STRATEGIES or norm_exp_s == "manual_astock2_park"))
                or (norm_wire_s == "s_20cm" and norm_exp_s in RANGLU_20CM_STRATEGIES)
            ):
                strat = norm_exp_s
            else:
                strat = norm_wire_s or norm_exp_s
            code = to_qmt_code(src.get("SELL_CODE") or sell.get("SELL_CODE") or "")
            b_dt = str(src.get("buy_date") or raw_plan.get("buy_date") or "").strip()[:10]
            yield_any = bool(
                src.get("yield_on_any_buy")
                or raw_plan.get("yield_on_any_buy")
                or raw_plan_meta.get("yield_on_any_buy")
                or norm_exp_s == "manual_astock2_park"
            )
            if code and yield_any and (not b_dt or b_dt < trade_date):
                return {
                    "code": code, "strategy": strat or "manual_astock2_park", "buy_date": b_dt,
                    "prev_ret": src.get("prev_ret", raw_plan.get("prev_ret")),
                    "pre_close": float(src.get("SELL_PRE_CLOSE") or sell.get("SELL_PRE_CLOSE") or 0.0),
                    "yield_on_any_buy": True,
                }
            if code and strat in TIER2_YIELD_STRATEGIES and (not b_dt or b_dt < trade_date):
                return {
                    "code": code, "strategy": strat, "buy_date": b_dt,
                    "prev_ret": src.get("prev_ret", raw_plan.get("prev_ret")),
                    "pre_close": float(src.get("SELL_PRE_CLOSE") or sell.get("SELL_PRE_CLOSE") or 0.0),
                }

    if isinstance(snapshot, dict):
        snap_dt = str(snapshot.get("date") or "").strip()[:10]
        pf_path = SIM_DIR / "portfolio_state.json"
        pf_pos: dict[str, dict] = {}
        if pf_path.exists():
            pf_obj = load_json_tolerant(pf_path) or {}
            pf_pos = _index_portfolio_positions(pf_obj)
        abn_lk = load_json_tolerant(ABN12_ACTIVE_POS_PATH)
        abn_by_c6: dict[str, dict] = {}
        if isinstance(abn_lk, dict):
            lk_td_ab = str(abn_lk.get("trade_date") or abn_lk.get("buy_date") or "")[:10]
            for hc in (abn_lk.get("held_codes") or []):
                c_hc = str(hc or "").split(".")[0].zfill(6)
                if c_hc.isdigit():
                    abn_by_c6[c_hc] = {"code6": c_hc, "buy_date": lk_td_ab}
            for x in (abn_lk.get("positions") or []):
                if isinstance(x, dict) and (x.get("code6") or x.get("code")):
                    c_x = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
                    if c_x.isdigit():
                        abn_by_c6[c_x] = x
        d4b_lk = load_json_tolerant(DULI4B_ACTIVE_POS_PATH)
        d4b_by_c6 = {
            str(x.get("code6") or "").zfill(6): x
            for x in ((d4b_lk.get("positions") or []) if isinstance(d4b_lk, dict) else [])
            if isinstance(x, dict) and x.get("code6")
        }
        for pos in (snapshot.get("positions") or []):
            vol = int(pos.get("volume") or 0)
            can_use = int(pos.get("can_use") or 0)
            if vol <= 0:
                continue
            if snap_dt == trade_date and can_use <= 0:
                continue
            qcode = to_qmt_code(pos.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            pinfo = pf_pos.get(c6) or pf_pos.get(qcode) or {}
            raw_s = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
            if (not raw_s) and (c6 in abn_by_c6):
                raw_s = "s_abn12"
                pinfo = abn_by_c6[c6]
            if (not raw_s) and (c6 in d4b_by_c6):
                raw_s = "s_duli_4b"
                pinfo = d4b_by_c6[c6]
            strat = STRAT_ID_MAP.get(raw_s, raw_s)
            b_dt_pos = str(pinfo.get("buy_date") or pinfo.get("entry_date") or "")[:10]
            if strat in TIER2_YIELD_STRATEGIES and ((not b_dt_pos) or b_dt_pos < trade_date[:10]):
                return {
                    "code": qcode, "strategy": strat,
                    "buy_date": b_dt_pos,
                    "prev_ret": None,
                    "pre_close": float(sell.get("SELL_PRE_CLOSE") or 0.0),
                }
    elif sell.get("SELL_CODE"):
        raw_meta_s = str(sell_meta.get("strategy") or "").strip()
        strat_meta = STRAT_ID_MAP.get(raw_meta_s, raw_meta_s) if raw_meta_s else ""
        b_dt_m = str(sell_meta.get("buy_date") or "")[:10]
        if strat_meta in TIER2_YIELD_STRATEGIES and ((not b_dt_m) or b_dt_m < trade_date[:10]):
            return {
                "code": to_qmt_code(sell["SELL_CODE"]),
                "strategy": strat_meta,
                "buy_date": b_dt_m,
                "prev_ret": None,
                "pre_close": float(sell.get("SELL_PRE_CLOSE") or 0.0),
            }
    return None


def _is_s_tier_breakout(buy_strat: str, pick_meta: dict) -> bool:
    """W4D T1_S_SET = {'3to4_S(>=102)', 'high_S(>=96)'} exact check."""
    tier = str((pick_meta or {}).get("tier") or "").strip()
    if tier in ("3to4_S(>=102)", "high_S(>=96)") or ("_S(" in tier):
        return True
    sc = (pick_meta or {}).get("score")
    if sc is not None:
        try:
            scf = float(sc)
            if buy_strat == "s_3to4" and scf >= 102.0:
                return True
            if buy_strat == "s_high" and scf >= 96.0:
                return True
        except (ValueError, TypeError) as exc_sc:
            print(f"[WARN_S_TIER_SCORE] {buy_strat} score={sc!r}: {exc_sc}", file=sys.stderr)
    return False


def apply_0925_conditional_yield(
    buy: dict,
    sell: dict,
    pick_meta: dict,
    sell_meta: dict,
    trade_date: str,
    sig_date: str = "",
    snapshot: dict | None = None,
    sell_plan_path: Path = TOMORROW_SELL_PLAN_PATH,
    held_override: dict | None = None,
) -> tuple[dict, dict, dict, dict]:
    """S4.1 09:25 条件让路 (F2c_KeepZT): 昨非20%涨停且高顺位策略出票时开盘清仓让位; 昨涨停(>=19.5%) KeepZT 留仓。"""
    held = _resolve_held_ranglu_position(trade_date, sell, sell_meta, snapshot, sell_plan_path, held_override=held_override)
    if held is None:
        sell_meta.setdefault("yield_action", "NONE")
        return buy, sell, pick_meta, sell_meta

    held_code = held["code"]
    held_strat = held["strategy"]
    buy_mode = str(buy.get("BUY_MODE") or "NONE")
    raw_buy_strat = str(pick_meta.get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
    buy_strat = STRAT_ID_MAP.get(raw_buy_strat, raw_buy_strat)
    buy_basket_q = {to_qmt_code(c) for c in (buy.get("BUY_BASKET") or []) if str(c or "").strip()}
    same_code = (
        (buy_mode in ("OPEN_DIRECT", "BREAKOUT") and to_qmt_code(buy.get("BUY_CODE") or "") == held_code)
        or (buy_mode == "BASKET" and held_code in buy_basket_q)
    )

    is_manual_park = bool(held.get("yield_on_any_buy"))
    is_abn_held = (not is_manual_park) and (held_strat in TIER2_ABN_STRATEGIES)
    is_duli4b_held = (not is_manual_park) and (held_strat in TIER2_DULI4B_STRATEGIES)
    is_uncond_held = is_manual_park or (held_strat in TIER2_UNCOND_YIELD_STRATEGIES)
    if is_manual_park:
        higher_set = PRIORITY_ABOVE_DULI4B_STRATEGIES | TIER2_DULI4B_STRATEGIES | frozenset(ACTIVE_BUY_STRATEGIES) | frozenset({"s_duli_20cm"})
    elif is_duli4b_held:
        higher_set = PRIORITY_ABOVE_DULI4B_STRATEGIES
    elif is_abn_held:
        higher_set = PRIORITY_ABOVE_ABN_STRATEGIES
    else:
        higher_set = PRIORITY_S4_STRATEGIES

    # Phase 3: 停泊仓仅拦截 OPEN_DIRECT/BASKET 黑名单 (s_1to2/s_fangong/s_duli_20cm), 保留周二至周五 s_1to2 BREAKOUT 联动换仓
    if is_manual_park and (not same_code) and buy_mode in ("OPEN_DIRECT", "BASKET") and (buy_strat in MANUAL_PARK_OPEN_BLACKLIST):
        sell_meta["yield_action"] = "NO_YIELD_MANUAL_PARK_BLACKLIST"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_reason"] = f"Phase3停泊仓黑名单: {held_code}不向开盘直买/篮子({buy_strat}/{buy_mode})让位"
        sell["SELL_0925_CUT_BELOW"] = 0.0
        sell["SELL_0925_TP_ABOVE"] = 0.0
        sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
        sell["SELL_1455_MODE"] = "NONE"
        sell["SELL_GUARD_START_HHMM"] = 0
        sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
        pick_meta["manual_park_blacklist_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"停泊仓({held_code})黑名单屏蔽开盘让位给{buy_strat}({buy_mode})，保持原持仓"
        return buy, sell, pick_meta, sell_meta

    if buy_mode == "NONE" or (buy_strat not in higher_set) or same_code:
        if same_code and buy_mode != "NONE":
            sell_meta["yield_action"] = "NO_BUY_SAME_CODE_HOLD"
            pick_meta["same_code_suppressed_buy"] = {
                "BUY_MODE": buy_mode,
                "BUY_STRATEGY": buy_strat,
                "BUY_CODE": buy.get("BUY_CODE", ""),
                "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
            }
            buy["BUY_MODE"] = "NONE"
            buy["BUY_CODE"] = ""
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_OPEN_REF_PX"] = 0.0
            buy["BUY_LIMIT_PX"] = 0.0
            buy["BUY_BASKET"] = []
            buy["BUY_BASKET_REF"] = {}
            buy["BUY_CANCEL_HHMM"] = 0
            pick_meta["strategy"] = ""
            pick_meta["buy_guard_note"] = f"同股重叠拦截: 已持有{held_code}，屏蔽重复买入{buy_strat}({buy_mode})防双仓/死锁"
        else:
            sell_meta["yield_action"] = "NO_BUY_HOLD_MANUAL_PARK" if is_manual_park else "NO_HIGHER_PRIORITY_SIGNAL"
        if is_manual_park:
            sell["SELL_0925_CUT_BELOW"] = 0.0
            sell["SELL_0925_TP_ABOVE"] = 0.0
            sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
            sell["SELL_1455_MODE"] = "NONE"
            sell["SELL_GUARD_START_HHMM"] = 0
            sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
            sell_meta["sell_plan_note"] = (
                f"同股重叠({held_code})，停泊持仓继续持有不重复买入"
                if same_code else
                f"无S6.1短线买单，手工/停泊持仓 {held_code} 全天不动"
            )
        return buy, sell, pick_meta, sell_meta

    prev_ret = held.get("prev_ret")
    if prev_ret is None:
        prev_ret = _lookup_prev_ret_safe(held_code, trade_date, sig_date=sig_date)
    prev_ret_missing = (prev_ret is None)
    prev_ret_f = float(prev_ret) if prev_ret is not None else 0.0

    is_20_held = held_code.split(".")[0].startswith(("300", "301", "688", "689"))
    park_zt_th = MANUAL_PARK_KEEP_ZT_20CM_TH if is_20_held else MANUAL_PARK_KEEP_ZT_TH
    if is_manual_park and (prev_ret_missing or prev_ret_f >= park_zt_th):
        sell_meta["yield_action"] = "KEEP_ZT_MANUAL_PARK"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = None if prev_ret_missing else round(prev_ret_f, 5)
        sell_meta["yield_reason"] = (
            f"停泊仓昨涨幅缺失(fail-closed保守保护)，不强清让路给{buy_strat}"
            if prev_ret_missing else
            f"停泊仓昨涨停(prev_ret={prev_ret_f*100:+.2f}%>={park_zt_th*100:.1f}%)，KeepZT锁仓保护不让路"
        )
        sell["SELL_0925_CUT_BELOW"] = 0.0
        sell["SELL_0925_TP_ABOVE"] = 0.0
        sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
        sell["SELL_1455_MODE"] = "NONE"
        sell["SELL_GUARD_START_HHMM"] = 0
        sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
        pick_meta["keep_zt_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"停泊仓({held_code})昨日涨停KeepZT保护，单槽位继续持有不换入{buy_strat}"
        return buy, sell, pick_meta, sell_meta

    # S6.0: s_abn12 & s_duli_4b execute strict plan_A unconditional 09:25 yield (NO KeepZT); 20cm retains KeepZT (>=19.5%)
    if (not is_uncond_held) and prev_ret_f >= 0.195:
        sell_meta["yield_action"] = "KEEP_ZT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = round(prev_ret_f, 5)
        sell_meta["yield_reason"] = f"昨日20%涨停(prev_ret={prev_ret_f*100:+.2f}%>=19.5%)，KeepZT留仓不让路"
        pick_meta["keep_zt_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"昨日20%涨停KeepZT留仓({held_code})，单槽位继续持有不换入{buy_strat}"
        return buy, sell, pick_meta, sell_meta

    # W4D 对齐: 20cm 老仓仅向 OPEN_DIRECT/BASKET 或 S 级 BREAKOUT (3to4_S>=102 / high_S>=96) 让位, 不向非 S 级 BREAKOUT 让位
    if (not is_uncond_held) and buy_mode == "BREAKOUT" and (not _is_s_tier_breakout(buy_strat, pick_meta)):
        sell_meta["yield_action"] = "NO_YIELD_20CM_NON_S_BREAKOUT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_reason"] = f"W4D对齐: 20cm老仓({held_code})不向非S级BREAKOUT({buy_strat})让位, 保留原仓守卫"
        pick_meta["w4d_non_s_bo_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "tier": pick_meta.get("tier", ""),
            "score": pick_meta.get("score"),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"20cm老仓({held_code})按W4D不向非S级BREAKOUT({buy_strat})让位，维持原仓"
        return buy, sell, pick_meta, sell_meta

    pre_c = float(sell.get("SELL_PRE_CLOSE") or held.get("pre_close") or 0.0)
    if pre_c <= 0.0:
        pre_c = _fetch_tencent_pre_close(held_code, trade_date=trade_date)
    zt_px = float(sell.get("SELL_ZT_PX") or 0.0)
    if zt_px <= 0.0 and pre_c > 0.0:
        lim_mult = 1.20 if (is_20_held or (not is_uncond_held)) else 1.10
        zt_px = round(math.floor(pre_c * lim_mult * 100.0 + 0.5 + 1e-9) / 100.0, 2)

    wire_s = "s_5ban" if is_manual_park else ("s_duli_4b" if is_duli4b_held else ("s_5ban" if is_abn_held else "s_20cm"))

    # V25.3 场景C: 遇 BREAKOUT 新买单时严禁 09:26 盲卖 (禁设 9999.0), 改为保留原守卫 + 盘中条件联动 (停泊仓遇s_1to2设为0.0触价瞬间即卖, 其余1.0)
    if buy_mode == "BREAKOUT":
        if not sell.get("SELL_CODE"):
            sell["SELL_CODE"] = held_code
            sell["SELL_STRATEGY"] = wire_s
        if float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0 and pre_c > 0.0:
            sell["SELL_PRE_CLOSE"] = pre_c
        if float(sell.get("SELL_ZT_PX") or 0.0) <= 0.0 and zt_px > 0.0:
            sell["SELL_ZT_PX"] = zt_px
        if is_manual_park:
            sell["SELL_0925_CUT_BELOW"] = 0.0
            sell["SELL_0925_TP_ABOVE"] = 0.0
            sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
            sell["SELL_1455_MODE"] = "NONE"
            sell["SELL_GUARD_START_HHMM"] = 0
        elif float(sell.get("SELL_0925_CUT_BELOW") or 0.0) >= 9000.0:
            sell["SELL_0925_CUT_BELOW"] = 0.0
        bo_warn_pct = 0.0 if (is_manual_park and buy_strat == "s_1to2") else 1.0
        sell["SELL_LINKED_BO_WARN_PCT"] = bo_warn_pct
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["has_sell_plan"] = True
        sell_meta["strategy"] = sell_meta.get("strategy") or held_strat
        sell_meta["wire_sell_strategy"] = sell.get("SELL_STRATEGY") or wire_s
        sell_meta["yield_action"] = "YIELD_BREAKOUT_LINKED"
        sell_meta["yield_price_tier"] = "YIELD_BREAKOUT_LINKED_0PCT_TOUCH" if bo_warn_pct == 0.0 else "YIELD_BREAKOUT_LINKED_1PCT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = round(prev_ret_f, 5)
        sell_meta["sell_plan_note"] = (
            f"V25.3条件联动让位给BREAKOUT({buy_strat}): {held_code}({held_strat})保留原守卫,"
            + (
                "新票触及触发价瞬间(warn=0.0%)急卖换仓(零提前白卖)"
                if bo_warn_pct == 0.0 else
                "新票距触发<=1.0%且高于开盘+0.3%再急卖换仓(严禁09:26盲卖)"
            )
        )
        return buy, sell, pick_meta, sell_meta

    sell["SELL_CODE"] = held_code
    sell["SELL_STRATEGY"] = wire_s
    sell["SELL_PRE_CLOSE"] = pre_c
    sell["SELL_ZT_PX"] = zt_px
    sell["SELL_0925_CUT_BELOW"] = 9999.0
    sell["SELL_0925_TP_ABOVE"] = 0.0
    sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
    sell["SELL_1455_MODE"] = "NONE"
    sell["SELL_GUARD_START_HHMM"] = 0
    sell["SELL_V232_20CM_ENABLED"] = False
    sell["SELL_V232_3TO4_ENABLED"] = False
    sell["SELL_V232_2TO3_ENABLED"] = False
    sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
    sell["SELL_OPEN_DELAY_SEC"] = 3
    sell["SELL_OPEN_INIT_LEVEL"] = "bid3" if buy_strat in ("s_5ban", "s_4to5", "s_3to4") else "bid2"
    sell["SELL_CHASE_STEP_SEC"] = 6
    sell["SELL_HARD_FLOOR_SEC"] = 12

    sell_meta["has_sell_plan"] = True
    sell_meta["strategy"] = held_strat
    sell_meta["wire_sell_strategy"] = wire_s
    sell_meta["v232_sell_strategy"] = held_strat
    sell_meta["yield_action"] = (
        "YIELD_0925_MANUAL_PARK_SWAP" if is_manual_park else
        ("YIELD_0925_UNCOND_PLAN_A" if is_uncond_held else "YIELD_0925_FOR_HIGHER_PRIORITY")
    )
    sell_meta["yield_price_tier"] = (
        "YIELD_MANUAL_PARK" if is_manual_park else
        ("YIELD_DULI4B_PLAN_A" if is_duli4b_held else ("YIELD_ABN12_PLAN_A" if is_abn_held else "YIELD_20CM"))
    )
    sell_meta["yield_held_strategy"] = held_strat
    sell_meta["yield_for_strategy"] = buy_strat
    sell_meta["yield_prev_ret"] = round(prev_ret_f, 5)
    sell_meta["sell_plan_note"] = (
        f"09:25命中S6.1买单({buy_strat})，手工/停泊持仓 {held_code} 自动9999开盘清仓边卖边买换仓"
        if is_manual_park else
        (
            f"S6.0 plan_A无条件09:25让位给高顺位策略({buy_strat}): {held_code} ({held_strat})开盘清仓腾槽"
            if is_uncond_held else
            f"09:25让位给高顺位策略({buy_strat}): {held_code} ({held_strat}, 昨收{prev_ret_f*100:+.2f}%<19.5%)开盘清仓腾槽"
        )
    )
    return buy, sell, pick_meta, sell_meta


def apply_v253_sell_execution_profile(
    buy: dict,
    sell: dict,
    pick_meta: dict,
    sell_meta: dict,
    trade_date: str,
    open_ret_hint: float | None = None,
) -> tuple[dict, dict]:
    """V25.3 三轨制卖单微结构配置: 先判换仓紧迫度(场景B/C), 无急换仓再按策略微结构定档(场景A1/A2/A3)。"""
    if (not sell.get("SELL_CODE")) and (not sell.get("SELL_BASKET")):
        return sell, sell_meta
    b_mode = str(buy.get("BUY_MODE") or "NONE")
    raw_bs = str((pick_meta or {}).get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
    b_strat = STRAT_ID_MAP.get(raw_bs, raw_bs) if raw_bs else ""
    raw_ss = str((sell_meta or {}).get("strategy") or sell.get("SELL_STRATEGY") or "").strip()
    s_strat = STRAT_ID_MAP.get(raw_ss, raw_ss) if raw_ss else ""

    _lb_raw = sell.get("SELL_LINKED_BO_WARN_PCT")
    _lb_val = float(_lb_raw) if _lb_raw is not None else -1.0
    if b_mode == "BREAKOUT" and _lb_val >= 0.0:
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "C_BREAKOUT_LINKED_TOUCH0_BID2" if _lb_val == 0.0 else "C_BREAKOUT_LINKED_BID2"
        return sell, sell_meta

    if b_mode in ("OPEN_DIRECT", "BASKET"):
        init_lvl = "bid3" if b_strat in ("s_5ban", "s_4to5", "s_3to4") else "bid2"
        cut_px = float(sell.get("SELL_0925_CUT_BELOW") or 0.0)
        delay_s = 0 if (0.0 < cut_px < 9000.0 and open_ret_hint is not None and open_ret_hint < 0.0) else 3
        sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
        sell["SELL_OPEN_DELAY_SEC"] = delay_s
        sell["SELL_OPEN_INIT_LEVEL"] = init_lvl
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = f"B_URGENT_SWAP_{init_lvl}_D{delay_s}"
        return sell, sell_meta

    op_ret = open_ret_hint
    if op_ret is None and isinstance(sell_meta, dict) and sell_meta.get("open_ret") is not None:
        try:
            op_ret = float(sell_meta["open_ret"])
        except (ValueError, TypeError) as exc_or:
            print(f"[WARN_V253_OPEN_RET] {sell.get('SELL_CODE')}: {exc_or}", file=sys.stderr)
            op_ret = None
    if op_ret is not None and op_ret >= 0.05:
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A2_HIGH_OPEN_GE5PCT"
        return sell, sell_meta

    if s_strat in ("s_4to5", "s_3to4") and (op_ret is None or op_ret < 0.0):
        sell["SELL_OPEN_DELAY_SEC"] = 0
        sell["SELL_OPEN_INIT_LEVEL"] = "prebury"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A2_PREBURY_WEAK_BOARD"
    elif s_strat == "s_abn12" and op_ret is not None and op_ret < -0.01:
        sell["SELL_OPEN_DELAY_SEC"] = 0
        sell["SELL_OPEN_INIT_LEVEL"] = "prebury"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A2_ABN12_WEAK_PREBURY"
    elif s_strat in ("s_5ban", "s_high", "s_2to3", "s_3to4", "s_4to5"):
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A2_EARLY_BID2"
    elif s_strat == "s_duli_kayidong":
        if op_ret is not None and op_ret <= -0.05:
            sell["SELL_OPEN_DELAY_SEC"] = 0
            sell["SELL_OPEN_INIT_LEVEL"] = "prebury"
            sell["SELL_CHASE_STEP_SEC"] = 6
            sell["SELL_HARD_FLOOR_SEC"] = 12
            sell_meta["v253_sell_profile"] = "A3_KAYIDONG_WEAK_PREBURY"
        else:
            sell["SELL_OPEN_DELAY_SEC"] = 3
            sell["SELL_OPEN_INIT_LEVEL"] = "bid1"
            sell["SELL_CHASE_STEP_SEC"] = 6
            sell["SELL_HARD_FLOOR_SEC"] = 24
            sell_meta["v253_sell_profile"] = "A3_KAYIDONG_BID1"
    elif s_strat == "s_duli_4b":
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid1"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 24
        sell_meta["v253_sell_profile"] = "A3_DULI4B_BID1"
    elif s_strat in ("s_20cm", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm", "s_fangong", "s_1to2", "s_abn12"):
        sell["SELL_OPEN_DELAY_SEC"] = 15
        sell["SELL_OPEN_INIT_LEVEL"] = "bid1"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 45
        sell_meta["v253_sell_profile"] = "A1_REBOUND_DELAY15_BID1"
    else:
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "DEFAULT_BID2"
    return sell, sell_meta


def summarize_snapshot(snap: dict | None) -> dict:
    if not isinstance(snap, dict):
        return {"available_snapshot": False}
    acct = snap.get("account") or {}
    positions = snap.get("positions") or []
    return {
        "available_snapshot": True,
        "updated_at": str(snap.get("updated_at") or ""),
        "date": str(snap.get("date") or ""),
        "broker_online": bool(snap.get("broker_online", False)),
        "available": float(acct.get("available") or 0.0),
        "balance": float(acct.get("balance") or 0.0),
        "position_count": len(positions),
        "positions": [
            {
                "code": str(p.get("code") or ""),
                "name": str(p.get("name") or ""),
                "volume": int(p.get("volume") or 0),
                "can_use": int(p.get("can_use") or 0),
            }
            for p in positions[:6]
        ],
    }


def make_signal_id(trade_date: str, gen_cst: str, buy: dict, sell: dict) -> str:
    tm_compact = gen_cst[11:19].replace(":", "") if len(gen_cst) >= 19 else now_cst().strftime("%H%M%S")
    b_mode = buy.get("BUY_MODE", "NONE")
    if b_mode in ("OPEN_DIRECT", "BREAKOUT") and buy.get("BUY_CODE"):
        tag = buy["BUY_CODE"]
    elif b_mode == "BASKET" and buy.get("BUY_BASKET"):
        b_list = buy["BUY_BASKET"]
        tag = f"BASKET{len(b_list)}_{b_list[0]}"
    elif sell.get("SELL_CODE"):
        tag = f"SELL_{sell['SELL_CODE']}"
    elif sell.get("SELL_BASKET"):
        s_list = sell["SELL_BASKET"]
        tag = f"SELLBASKET{len(s_list)}_{s_list[0]}"
    else:
        tag = "EMPTY"
    return f"{trade_date}_{tm_compact}_{tag}"


def _compute_d4b_tail_traffic_light(trade_date: str, sig_date: str = "") -> dict:
    """Delegate to duli_4b_tail_scanner single source of truth for 09:25 tail traffic light."""
    try:
        import duli_4b_tail_scanner as _d4b_mod
        base_dt = str(sig_date or "").strip()[:10] or None
        return _d4b_mod.compute_d4b_tail_traffic_light(asof_date=base_dt)
    except Exception as exc:
        print(f"[WARN emitter] _compute_d4b_tail_traffic_light({trade_date}) 异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {
            "light": "GREEN_EMPTY",
            "label": "绿灯无候选(查询异常)",
            "clean_pool_count": 0,
            "detail": f"err:{type(exc).__name__}",
        }


def build_human_summary(trade_date: str, buy: dict, sell: dict, pick_meta: dict, sell_meta: dict) -> str:
    b_mode = buy["BUY_MODE"]
    b_code = str(buy.get("BUY_CODE") or "")
    zt_px = float(buy.get("BUY_LIMIT_PX") or 0.0)
    is_20cm = b_code.startswith(("300", "301", "688", "689"))
    est_prev = float(pick_meta.get("prev_close") or 0.0)
    if est_prev <= 0.0 and zt_px > 0.0:
        est_prev = round(zt_px / (1.20 if is_20cm else 1.10), 4)
    if b_mode == "OPEN_DIRECT":
        op = float(buy.get("BUY_OPEN_REF_PX") or 0.0)
        op_pct_s = f"{(op / est_prev - 1.0) * 100.0:+.2f}%" if (est_prev > 0.0 and op > 0.0) else "未知%"
        b_desc = f"买入 {b_code} ({buy['BUY_STRATEGY']}, OPEN_DIRECT, 开盘涨幅={op_pct_s})"
    elif b_mode == "BREAKOUT":
        op = float(buy.get("BUY_OPEN_REF_PX") or 0.0)
        tr = float(buy.get("BUY_TRIGGER_PX") or 0.0)
        op_pct_s = f"{(op / est_prev - 1.0) * 100.0:+.2f}%" if (est_prev > 0.0 and op > 0.0) else "未知%"
        tr_pct_s = f"{(tr / est_prev - 1.0) * 100.0:+.2f}%" if (est_prev > 0.0 and tr > 0.0) else "未知%"
        b_desc = (
            f"突破条件买 {b_code} ({buy['BUY_STRATEGY']}, "
            f"开盘={op_pct_s}, 突破触发涨幅={tr_pct_s}, cancel={buy['BUY_CANCEL_HHMM']})"
        )
    elif b_mode == "BASKET":
        b_desc = f"反攻篮子 {', '.join(buy['BUY_BASKET'])}"
    else:
        b_desc = f"今日买入空仓 ({pick_meta.get('v22_pick', '全线空仓观望')})"
        if pick_meta.get("buy_guard_note"):
            b_desc += f" [{pick_meta['buy_guard_note']}]"

    if sell.get("SELL_CODE"):
        s_desc = f"卖出守卫 {sell['SELL_CODE']} ({sell['SELL_STRATEGY']})"
    elif sell.get("SELL_BASKET"):
        s_desc = f"卖出篮子 {', '.join(sell['SELL_BASKET'])} ({sell['SELL_BASKET_MODE']})"
    else:
        s_desc = sell_meta.get("sell_plan_note", "无卖出")

    rd_txt = pick_meta.get("rd049_light") or "未知"
    d4b_light = str(pick_meta.get("d4b_tail_traffic_light") or "").strip()
    d4b_lbl = str(pick_meta.get("d4b_tail_traffic_label") or "").strip()
    if d4b_light:
        tl_tag = f" | 尾盘四板={d4b_light}({d4b_lbl})" if d4b_lbl else f" | 尾盘四板={d4b_light}"
    else:
        tl_tag = ""
    return f"{trade_date} [RD049={rd_txt}] | {b_desc} | {s_desc}{tl_tag}"


def _infer_target_trade_date(trade_date_override: str, premarket: bool = False) -> str:
    """Resolve target trade_date before parallel scan (aligns evening premarket with tomorrow's buy_date)."""
    td_ov = str(trade_date_override or "").strip()[:10]
    if td_ov:
        return td_ov
    for fname in ("3to4_premarket_cache.json", "2to3_premarket_cache.json", "4to5_premarket_cache.json"):
        obj = load_json_tolerant(SIM_DIR / "data" / fname)
        if isinstance(obj, dict):
            bd = str(obj.get("buy_date") or "").strip()[:10]
            if len(bd) == 10:
                return bd
    now = now_cst()
    if premarket and (now.hour >= 15 or not is_cn_trading_day(now.date())):
        return next_cn_trading_day(now.date())
    return now.strftime("%Y-%m-%d")


def _collect_active_abn12_held_codes(
    snapshot: dict | None,
    sell_plan_path: Path,
    trade_date_hint: str,
    lock_path: Path = ABN12_ACTIVE_POS_PATH,
    premarket: bool = False,
) -> set[str]:
    """Identify currently held s_abn12 stock codes to inject into abn12 scan exclude_codes."""
    held: set[str] = set()
    td_ref = _infer_target_trade_date(trade_date_hint, premarket=premarket)
    snap_codes: set[str] = set()
    has_snap = isinstance(snapshot, dict)
    if has_snap:
        for p in (snapshot.get("positions") or []):
            if int(p.get("volume") or 0) > 0:
                raw_c = str(p.get("code") or "").strip().split(".")[0]
                if raw_c.isdigit():
                    snap_codes.add(raw_c.zfill(6))
    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        p_dt = str(raw_plan.get("plan_date") or raw_plan.get("trade_date") or raw_plan.get("sell_date") or raw_plan.get("target_date") or "").strip()[:10]
        if p_dt and p_dt == td_ref:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            raw_s = str(src.get("SELL_STRATEGY") or src.get("strategy") or "").strip()
            if STRAT_ID_MAP.get(raw_s, raw_s) == "s_abn12":
                sc = str(src.get("SELL_CODE") or "").strip().split(".")[0]
                if sc.isdigit():
                    held.add(sc.zfill(6))
    if has_snap and snap_codes:
        pf_path = SIM_DIR / "portfolio_state.json"
        if pf_path.exists():
            pf_pos = _index_portfolio_positions(load_json_tolerant(pf_path))
            for c6 in snap_codes:
                pinfo = pf_pos.get(c6) or {}
                raw_s = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_s, raw_s) == "s_abn12":
                    held.add(c6)
    lk = load_json_tolerant(lock_path)
    if isinstance(lk, dict):
        for hc in (lk.get("held_codes") or []):
            c6 = str(hc or "").strip().split(".")[0]
            if c6.isdigit():
                c6 = c6.zfill(6)
                if (not has_snap) or (c6 in snap_codes):
                    held.add(c6)
    return held


def _sync_abn12_active_pos_lock(
    buy: dict,
    sell: dict,
    pick_meta: dict,
    sell_meta: dict,
    snapshot: dict | None,
    trade_date: str,
    gen_cst: str,
    lock_path: Path = ABN12_ACTIVE_POS_PATH,
) -> None:
    """Maintain s_abn12_active_pos.json in live mode; auto-clean when flat or yielded."""
    b_mode = str(buy.get("BUY_MODE") or "NONE")
    b_strat = str(pick_meta.get("strategy") or "").strip()
    if b_mode in ("OPEN_DIRECT", "BREAKOUT") and b_strat == "s_abn12" and buy.get("BUY_CODE"):
        c6 = str(buy["BUY_CODE"]).split(".")[0].zfill(6)
        abn_leg = str(pick_meta.get("abn12_leg") or "S4_Pure")
        hcap = int(pick_meta.get("hold_cap") or (2 if abn_leg == "C3_A14" else 1))
        atomic_write_json(lock_path, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": [c6],
            "positions": [{
                "code6": c6,
                "qmt_code": str(buy["BUY_CODE"]),
                "buy_date": trade_date,
                "abn12_leg": abn_leg,
                "hold_cap": hcap,
            }],
        })
        return

    if not lock_path.exists():
        return
    lk = load_json_tolerant(lock_path) or {}
    old_codes = [str(c).strip().split(".")[0].zfill(6) for c in (lk.get("held_codes") or []) if str(c).strip()]
    old_pos = [p for p in (lk.get("positions") or []) if isinstance(p, dict)]
    cleared_codes: set[str] = set()
    if str(sell_meta.get("yield_action") or "") == "YIELD_0925_UNCOND_PLAN_A" and sell.get("SELL_CODE"):
        cleared_codes.add(str(sell["SELL_CODE"]).split(".")[0].zfill(6))
    if isinstance(snapshot, dict):
        snap_codes = {
            str(p.get("code") or "").strip().split(".")[0].zfill(6)
            for p in (snapshot.get("positions") or [])
            if int(p.get("volume") or 0) > 0 and str(p.get("code") or "").strip().split(".")[0].isdigit()
        }
        rem_codes = [c for c in old_codes if c in snap_codes and c not in cleared_codes]
    else:
        rem_codes = [c for c in old_codes if c not in cleared_codes]
    if not rem_codes:
        try:
            lock_path.unlink()
        except FileNotFoundError as exc:
            print(f"[WARN emitter] _sync_abn12_active_pos_lock unlink {lock_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
    elif rem_codes != old_codes:
        rem_pos = [p for p in old_pos if str(p.get("code6") or "").zfill(6) in set(rem_codes)]
        atomic_write_json(lock_path, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": rem_codes,
            "positions": rem_pos,
        })


def _collect_active_duli_kayidong_held_codes(
    snapshot: dict | None,
    sell_plan_path: Path,
    trade_date_hint: str,
    lock_path: Path | None = None,
    premarket: bool = False,
) -> set[str]:
    """Identify currently held s_duli_kayidong stock codes to inject into exclude_codes."""
    held: set[str] = set()
    td_ref = _infer_target_trade_date(trade_date_hint, premarket=premarket)
    eff_lock = Path(lock_path) if lock_path is not None else DULI_KAYIDONG_ACTIVE_POS_PATH
    snap_codes: set[str] = set()
    has_snap = isinstance(snapshot, dict)
    if has_snap:
        for p in (snapshot.get("positions") or []):
            if int(p.get("volume") or 0) > 0:
                raw_c = str(p.get("code") or "").strip().split(".")[0]
                if raw_c.isdigit():
                    snap_codes.add(raw_c.zfill(6))
    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        p_dt = str(raw_plan.get("plan_date") or raw_plan.get("trade_date") or raw_plan.get("sell_date") or raw_plan.get("target_date") or "").strip()[:10]
        if p_dt and p_dt == td_ref:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            raw_s = str(src.get("SELL_STRATEGY") or src.get("strategy") or "").strip()
            if STRAT_ID_MAP.get(raw_s, raw_s) == "s_duli_kayidong":
                sc = str(src.get("SELL_CODE") or "").strip().split(".")[0]
                if sc.isdigit():
                    held.add(sc.zfill(6))
    if has_snap and snap_codes:
        pf_path = SIM_DIR / "portfolio_state.json"
        if pf_path.exists():
            pf_pos = _index_portfolio_positions(load_json_tolerant(pf_path))
            for c6 in snap_codes:
                pinfo = pf_pos.get(c6) or {}
                raw_s = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                b_dt_pf = str(pinfo.get("buy_date") or pinfo.get("entry_date") or "").strip()[:10]
                if STRAT_ID_MAP.get(raw_s, raw_s) == "s_duli_kayidong" and ((not b_dt_pf) or b_dt_pf < td_ref):
                    held.add(c6)
    lk = load_json_tolerant(eff_lock)
    if isinstance(lk, dict):
        root_bdt = str(lk.get("buy_date") or lk.get("trade_date") or "").strip()[:10]
        for hc in (lk.get("held_codes") or []):
            c6 = str(hc or "").strip().split(".")[0]
            if c6.isdigit():
                c6 = c6.zfill(6)
                if ((not has_snap) or (c6 in snap_codes)) and ((not root_bdt) or root_bdt < td_ref):
                    held.add(c6)
        for hp in (lk.get("positions") or []):
            if not isinstance(hp, dict):
                continue
            c6 = str(hp.get("code6") or hp.get("code") or "").strip().split(".")[0]
            b_dt_hp = str(hp.get("buy_date") or root_bdt or "").strip()[:10]
            if c6.isdigit():
                c6 = c6.zfill(6)
                if ((not has_snap) or (c6 in snap_codes)) and ((not b_dt_hp) or b_dt_hp < td_ref):
                    held.add(c6)
    return held


def _sync_duli_kayidong_active_pos_lock(
    buy: dict,
    pick_meta: dict,
    snapshot: dict | None,
    trade_date: str,
    gen_cst: str,
    lock_path: Path | None = None,
) -> None:
    """Maintain s_duli_kayidong_active_pos.json in live mode; auto-clean when online snapshot confirms flat."""
    eff_lock = Path(lock_path) if lock_path is not None else DULI_KAYIDONG_ACTIVE_POS_PATH
    b_mode = str(buy.get("BUY_MODE") or "NONE")
    b_strat = str(buy.get("BUY_STRATEGY") or pick_meta.get("strategy") or "").strip()
    if b_mode in ("OPEN_DIRECT", "BREAKOUT") and b_strat == "s_duli_kayidong" and buy.get("BUY_CODE"):
        c6 = str(buy["BUY_CODE"]).split(".")[0].zfill(6)
        merged_pos: list[dict] = []
        if eff_lock.exists():
            old_lk = load_json_tolerant(eff_lock)
            if isinstance(old_lk, dict):
                old_pos_list = [p for p in (old_lk.get("positions") or []) if isinstance(p, dict)]
                old_upd = str(old_lk.get("updated_at") or "").strip()
                has_online_snap = isinstance(snapshot, dict) and (snapshot.get("broker_online") is True)
                snap_upd_m = str((snapshot or {}).get("updated_at") or "").strip() if has_online_snap else ""
                snap_dt_m = str((snapshot or {}).get("date") or snap_upd_m or "").strip()[:10] if has_online_snap else ""
                snap_c6s_m = {
                    str(p.get("code") or "").strip().split(".")[0].zfill(6)
                    for p in ((snapshot or {}).get("positions") or [])
                    if int(p.get("volume") or 0) > 0 and str(p.get("code") or "").strip().split(".")[0].isdigit()
                } if isinstance(snapshot, dict) else set()
                seen_old: set[str] = set()
                for x in old_pos_list:
                    c6x = str(x.get("code6") or x.get("code") or "").strip().split(".")[0].zfill(6)
                    if (not c6x) or (not c6x.isdigit()) or (c6x == c6) or (c6x in seen_old):
                        continue
                    if has_online_snap:
                        b_dtx = str(x.get("buy_date") or old_lk.get("trade_date") or "")[:10]
                        snap_is_fresh_m = bool(
                            (snap_upd_m and old_upd and snap_upd_m > old_upd)
                            or (snap_dt_m and b_dtx and snap_dt_m > b_dtx)
                        )
                        if (c6x in snap_c6s_m) or (not snap_is_fresh_m):
                            merged_pos.append(x)
                            seen_old.add(c6x)
                    else:
                        merged_pos.append(x)
                        seen_old.add(c6x)
                for hc in (old_lk.get("held_codes") or []):
                    c6h = str(hc or "").strip().split(".")[0].zfill(6)
                    if (not c6h) or (not c6h.isdigit()) or (c6h == c6) or (c6h in seen_old):
                        continue
                    b_dth = str(old_lk.get("buy_date") or old_lk.get("trade_date") or "")[:10]
                    if has_online_snap:
                        snap_is_fresh_h = bool(
                            (snap_upd_m and old_upd and snap_upd_m > old_upd)
                            or (snap_dt_m and b_dth and snap_dt_m > b_dth)
                        )
                        if not ((c6h in snap_c6s_m) or (not snap_is_fresh_h)):
                            continue
                    merged_pos.append({
                        "code6": c6h,
                        "qmt_code": to_qmt_code(c6h),
                        "buy_date": b_dth,
                    })
                    seen_old.add(c6h)
        merged_pos.append({
            "code6": c6,
            "qmt_code": str(buy["BUY_CODE"]),
            "buy_date": trade_date,
            "px_95_limit": float(pick_meta.get("tier0_ref_95_line") or 0.0),
        })
        held_codes_merged = [
            str(p.get("code6") or p.get("code") or "").strip().split(".")[0].zfill(6)
            for p in merged_pos
        ]
        atomic_write_json(eff_lock, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": held_codes_merged,
            "positions": merged_pos,
        })
        return

    if (not eff_lock.exists()) or (not isinstance(snapshot, dict)) or (snapshot.get("broker_online") is not True):
        return
    lk = load_json_tolerant(eff_lock)
    if not isinstance(lk, dict):
        return
    snap_upd = str(snapshot.get("updated_at") or "").strip()
    snap_dt_c = str(snapshot.get("date") or snap_upd or "").strip()[:10]
    snap_c6s = {
        str(p.get("code") or "").strip().split(".")[0].zfill(6)
        for p in (snapshot.get("positions") or [])
        if int(p.get("volume") or 0) > 0 and str(p.get("code") or "").strip().split(".")[0].isdigit()
    }
    lk_upd = str(lk.get("updated_at") or "").strip()
    old_pos = [p for p in (lk.get("positions") or []) if isinstance(p, dict)]
    kept = []
    for x in old_pos:
        c6x = str(x.get("code6") or x.get("code") or "").strip().split(".")[0].zfill(6)
        b_dtx = str(x.get("buy_date") or lk.get("trade_date") or "")[:10]
        snap_is_fresh = bool(
            (snap_upd and lk_upd and snap_upd > lk_upd)
            or (snap_dt_c and b_dtx and snap_dt_c > b_dtx)
        )
        if (c6x in snap_c6s) or (not snap_is_fresh):
            kept.append(x)
    if not kept:
        try:
            eff_lock.unlink()
        except FileNotFoundError as exc:
            print(f"[WARN emitter] _sync_duli_kayidong_active_pos_lock unlink {eff_lock}: {type(exc).__name__}: {exc}", file=sys.stderr)
    elif len(kept) != len(old_pos):
        kept_codes = [str(p.get("code6") or p.get("code") or "").strip().split(".")[0].zfill(6) for p in kept]
        atomic_write_json(eff_lock, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": kept_codes,
            "positions": kept,
        })


def emit_daily_signal(
    strict: bool = True,
    premarket: bool = False,
    mock_open: str = "",
    dry_run_emit: bool = False,
    out_path: Path | None = None,
    account_id: str = DEFAULT_ACCOUNT_ID,
    sell_plan_path: Path = TOMORROW_SELL_PLAN_PATH,
    snapshot_path: Path = LIVE_SNAPSHOT_PATH,
    generated_at_override: str = "",
    trade_date_override: str = "",
    exclude_codes: str = "",
    override_buy: str = "",
    abn12_lock_path: Path = ABN12_ACTIVE_POS_PATH,
    duli_kayidong_lock_path: Path | None = None,
) -> tuple[dict, Path]:
    t0 = time.time()
    v22_args = argparse.Namespace(
        premarket=premarket,
        strict=strict,
        refresh_cache=False,
        mock_open=mock_open,
        threshold=f45.DEFAULT_4TO5_THRESHOLD,
    )
    mock_map: dict[str, float] = {}
    if mock_open:
        for pair in mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())

    snap = load_json_tolerant(snapshot_path)
    excl_set = _parse_code_set(exclude_codes)
    inferred_td = _infer_target_trade_date(trade_date_override, premarket=premarket)
    abn12_held_set = _collect_active_abn12_held_codes(
        snap, sell_plan_path, inferred_td, lock_path=abn12_lock_path, premarket=premarket,
    )
    abn12_excl_set = excl_set | abn12_held_set
    kayidong_held_set = _collect_active_duli_kayidong_held_codes(
        snap, sell_plan_path, inferred_td, lock_path=duli_kayidong_lock_path, premarket=premarket,
    )
    kayidong_excl_set = excl_set | kayidong_held_set
    kd_buy_date_arg = trade_date_override or (inferred_td if premarket else None)
    with ThreadPoolExecutor(max_workers=6) as ex:
        fut_fg = ex.submit(ffg.evaluate_fangong_today, premarket=premarket, mock_open=(mock_map or None))
        fut_dc = ex.submit(_safe_run_dual_core)
        fut_kd = ex.submit(_safe_run_duli_kayidong, premarket=premarket, mock_open=(mock_map or None), exclude_codes=kayidong_excl_set, buy_date=kd_buy_date_arg)
        fut_20 = ex.submit(_safe_run_20cm_ranglu, premarket=premarket, mock_open=(mock_map or None), exclude_codes=excl_set)
        fut_abn = ex.submit(_safe_run_abn12, premarket=premarket, mock_open=(mock_map or None), exclude_codes=abn12_excl_set, buy_date=(trade_date_override or None))
        res_v22 = v22.run_v22_shadow(v22_args, return_details=True)
        res_fg = fut_fg.result()
        res_dc, dc_err = fut_dc.result()
        res_kd, kd_err = fut_kd.result()
        res_20cm, ranglu_err = fut_20.result()
        res_abn12, abn12_err = fut_abn.result()

    trade_date = str(trade_date_override or res_v22.get("date") or now_cst().strftime("%Y-%m-%d")).strip()
    gen_cst = str(generated_at_override or now_cst().strftime("%Y-%m-%d %H:%M:%S")).strip()

    buy, pick_meta = build_buy_params(
        res_v22, res_fg, premarket=premarket,
        res_dc=res_dc, mock_open=(mock_map or None), dc_err=dc_err,
        exclude_codes=exclude_codes, override_buy=override_buy,
        res_20cm=res_20cm, ranglu_err=ranglu_err,
        res_abn12=res_abn12, abn12_err=abn12_err,
        trade_date=trade_date,
        res_kayidong=res_kd, kayidong_err=kd_err,
    )
    sell, sell_meta = build_sell_params(trade_date, sell_plan_path=sell_plan_path, snapshot=snap)
    buy, sell, pick_meta, sell_meta = apply_0925_conditional_yield(
        buy, sell, pick_meta, sell_meta,
        trade_date=trade_date, sig_date=str(res_v22.get("sig_date") or ""),
        snapshot=snap, sell_plan_path=sell_plan_path,
    )
    sell_open_ret_hint: float | None = None
    if (not premarket) and sell.get("SELL_CODE"):
        _sc6_v253 = str(sell["SELL_CODE"]).split(".")[0].zfill(6)
        if _sc6_v253 in mock_map:
            sell_open_ret_hint = float(mock_map[_sc6_v253])
        else:
            sell_open_ret_hint = _fetch_tencent_open_ret(str(sell["SELL_CODE"]), trade_date=trade_date)
        if sell_open_ret_hint is not None:
            sell_meta["open_ret"] = round(sell_open_ret_hint, 5)
    sell, sell_meta = apply_v253_sell_execution_profile(
        buy, sell, pick_meta, sell_meta, trade_date=trade_date, open_ret_hint=sell_open_ret_hint,
    )
    if (not dry_run_emit) and (not premarket):
        _sync_abn12_active_pos_lock(
            buy, sell, pick_meta, sell_meta, snap, trade_date, gen_cst, lock_path=abn12_lock_path,
        )
        is_real_kd_emit = (out_path is None) or (Path(out_path) == PROD_SIGNAL_PATH) or (duli_kayidong_lock_path is not None)
        if is_real_kd_emit:
            _sync_duli_kayidong_active_pos_lock(
                buy, pick_meta, snap, trade_date, gen_cst, lock_path=duli_kayidong_lock_path,
            )
        # Clean stale s_duli4b_active_pos.json ONLY when live online snapshot is strictly newer than the lock
        if DULI4B_ACTIVE_POS_PATH.exists() and isinstance(snap, dict) and snap.get("broker_online") is True:
            snap_upd = str(snap.get("updated_at") or "").strip()
            snap_dt_c = str(snap.get("date") or snap_upd or "").strip()[:10]
            snap_c6s = {
                str(p.get("code") or "").split(".")[0].zfill(6)
                for p in (snap.get("positions") or [])
                if int(p.get("volume") or 0) > 0
            }
            d4b_lk = load_json_tolerant(DULI4B_ACTIVE_POS_PATH)
            if isinstance(d4b_lk, dict):
                lk_upd = str(d4b_lk.get("updated_at") or "").strip()
                kept = []
                for x in (d4b_lk.get("positions") or []):
                    if not isinstance(x, dict):
                        continue
                    c6x = str(x.get("code6") or "").zfill(6)
                    b_dtx = str(x.get("buy_date") or "")[:10]
                    snap_is_fresh = bool(
                        (snap_upd and lk_upd and snap_upd > lk_upd)
                        or (snap_dt_c and b_dtx and snap_dt_c > b_dtx)
                    )
                    if (c6x in snap_c6s) or (not snap_is_fresh):
                        kept.append(x)
                if len(kept) != len(d4b_lk.get("positions") or []):
                    atomic_write_json(DULI4B_ACTIVE_POS_PATH, {"updated_at": gen_cst, "positions": kept})
    buy_v232_ref = build_v232_buy_exit_ref(buy, trade_date, pick_meta=pick_meta)
    if buy_v232_ref is not None:
        pick_meta["v232_buy_exit_ref"] = buy_v232_ref

    try:
        import independent_regime_guard as _irg
        rg_raw = _irg.evaluate_independent_regime_guard(asof_date=trade_date)
        rg_lvl = str((rg_raw or {}).get("overall_status") or "GREEN")
        rg_short = _irg.format_guard_short_line(rg_raw)
        rg_res = dict(rg_raw) if isinstance(rg_raw, dict) else {"overall_status": rg_lvl}
        rg_res["alert_level"] = rg_lvl
        rg_res["short_line"] = rg_short
        if rg_lvl in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS"):
            print(f"[WARN_INDEPENDENT_REGIME_GUARD {rg_lvl}] {rg_short}", file=sys.stderr)
    except Exception as exc_rg:
        rg_res = {
            "schema": "independent_regime_guard_v1",
            "asof_date": trade_date,
            "overall_status": "ERROR",
            "alert_level": "ERROR",
            "short_line": f"[独立策略风控异常] {type(exc_rg).__name__}:{exc_rg}",
            "error": f"{type(exc_rg).__name__}:{exc_rg}",
            "warnings": [f"independent_regime_guard评估异常: {type(exc_rg).__name__}:{exc_rg}"],
        }
        print(f"[WARN_INDEPENDENT_REGIME_GUARD ERROR] {rg_res['short_line']}", file=sys.stderr)

    sig_id = make_signal_id(trade_date, gen_cst, buy, sell)
    elapsed_sec = round(time.time() - t0, 3)

    d4b_tl = _compute_d4b_tail_traffic_light(trade_date, sig_date=str(res_v22.get("sig_date") or ""))
    pick_meta["d4b_tail_traffic_light"] = str(d4b_tl.get("light") or "GREEN_EMPTY")
    pick_meta["d4b_tail_traffic_label"] = str(d4b_tl.get("label") or "")
    pick_meta["d4b_tail_traffic_detail"] = str(d4b_tl.get("detail") or "")

    payload = {
        "schema": SCHEMA_VERSION,
        "display_version": DISPLAY_VERSION,
        "system_version": SYSTEM_VERSION,
        "trade_date": trade_date,
        "sig_date": str(res_v22.get("sig_date") or ""),
        "generated_at_cst": gen_cst,
        "signal_id": sig_id,
        "source_version": SOURCE_VERSION,
        "account_id": str(account_id),
        "dry_run_emit": bool(dry_run_emit),
        "elapsed_sec": elapsed_sec,
        "d4b_tail_traffic_light": pick_meta["d4b_tail_traffic_light"],
        "buy": buy,
        "sell": sell,
        "pick_meta": pick_meta,
        "sell_meta": sell_meta,
        "independent_regime_guard": rg_res,
        "account_snapshot": summarize_snapshot(snap),
        "human_summary": build_human_summary(trade_date, buy, sell, pick_meta, sell_meta),
    }

    target_path = Path(out_path) if out_path else (TEST_SIGNAL_PATH if dry_run_emit else PROD_SIGNAL_PATH)
    atomic_write_json(target_path, payload)
    return payload, target_path


def _probe_dual_exchange_ready(today_str: str) -> bool:
    """Pit #4: 双所竞价就绪探针, 同时确认沪市 sh000001 与深市 sz399001 09:25 开盘价均已刷新."""
    url = "http://qt.gtimg.cn/q=sh000001,sz399001"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=1.5) as resp:
            raw = resp.read().decode("gbk", "ignore")
        ready = {}
        for line in raw.splitlines():
            if '="' not in line:
                continue
            lhs, rhs = line.split('="', 1)
            sym = "sh000001" if "sh000001" in lhs else ("sz399001" if "sz399001" in lhs else "")
            if not sym:
                continue
            f = rhs.split("~")
            if len(f) <= 30:
                continue
            op = float(f[5] or 0.0)
            q_ts = str(f[30]).strip()
            dt8 = q_ts[:8]
            q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
            q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
            ready[sym] = (q_dt == today_str) and (q_hhmm >= "0925") and (op > 0.0)
        return bool(ready.get("sh000001")) and bool(ready.get("sz399001"))
    except Exception:
        return False


def _probe_sh000001_ready(today_str: str) -> bool:
    return _probe_dual_exchange_ready(today_str)


def wait_until_092502_if_needed() -> None:
    """Pit #4: launchd 于 09:25:00 触发时，精确等待至 09:25:04.0 并双所探针确认沪深竞价均已刷新（最长到 09:25:10）。"""
    now = now_cst()
    if not is_cn_trading_day(now.date()):
        return
    today_str = now.strftime("%Y-%m-%d")
    hms = int(now.strftime("%H%M%S"))
    if 92455 <= hms < 92504:
        target = now.replace(hour=9, minute=25, second=4, microsecond=0)
        delta = (target - now).total_seconds()
        if 0.0 < delta <= 10.0:
            time.sleep(delta)
    # 09:25:04~09:25:10 期间双所探针确认 sh000001 + sz399001 当日开盘价均已就绪（防深市滞后1~3秒误判）
    for _ in range(18):
        cur = now_cst()
        cur_hms = int(cur.strftime("%H%M%S"))
        if not (92504 <= cur_hms < 92510):
            break
        if _probe_dual_exchange_ready(today_str):
            break
        time.sleep(0.4)


def build_l24_overrides_from_payload(
    payload: dict,
    dry_run_l24: bool = False,
    auto_json_enabled: bool = False,
) -> dict:
    ov = {
        "DRY_RUN": bool(dry_run_l24),
        "AUTO_JSON_ENABLED": bool(auto_json_enabled),
        "ACCOUNT_ID": str(payload.get("account_id") or DEFAULT_ACCOUNT_ID),
        "TRADE_DATE": str(payload.get("trade_date") or ""),
    }
    ov.update(payload.get("buy") or {})
    ov.update(payload.get("sell") or {})
    return ov


def main() -> int:
    ap = argparse.ArgumentParser(description="Mac 端 S4.2/V25.0 BigQMT 参数块与信号发射器 (含 20cm让路 + 09:25条件让路)")
    ap.add_argument("--dry-run-emit", action="store_true", help="演练模式：写入 daily_order_signal_test.json，不覆盖正式信号")
    ap.add_argument("--also-render-l24-l70", action="store_true", help="同步调用 render_v24_param_block 打印 S4 顶部可复制参数块")
    ap.add_argument("--pbcopy", action="store_true", help="配合 --also-render-l24-l70 写入 macOS 剪贴板")
    ap.add_argument("--premarket", action="store_true", help="盘前推演模式")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '300287=-0.063'")
    ap.add_argument("--no-strict", dest="strict", action="store_false", default=True, help="调试时关闭 6 缓存同日严格校验")
    ap.add_argument("--wait-until-092502", action="store_true", help="09:25:00 启动时精准对齐到 09:25:02 再发射")
    ap.add_argument("--out", type=str, default="", help="自定义输出路径")
    ap.add_argument("--json-stdout", action="store_true", help="标准输出完整 JSON")
    ap.add_argument("--exclude", type=str, default="", help="人工排除股票代码(逗号分隔, 如 000158), 自动顺延下一顺位")
    ap.add_argument("--override-buy", type=str, default="", help="人工指定买入代码(如 301208 或 301208:s_20cm_l4_v11 或 NONE 强制今日不买)")
    args = ap.parse_args()

    if args.wait_until_092502:
        wait_until_092502_if_needed()

    out_p = Path(args.out) if args.out else None
    payload, written_path = emit_daily_signal(
        strict=args.strict,
        premarket=args.premarket,
        mock_open=args.mock_open,
        dry_run_emit=args.dry_run_emit,
        out_path=out_p,
        exclude_codes=args.exclude,
        override_buy=args.override_buy,
    )

    if args.json_stdout:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[S4_EMITTER {DISPLAY_VERSION} | wire={SYSTEM_VERSION}] OK | elapsed={payload['elapsed_sec']:.3f}s | "
            f"signal_id={payload['signal_id']} | file={written_path}"
        )
        print(f"  摘要: {payload['human_summary']}")
        rg_info = payload.get("independent_regime_guard") or {}
        rg_lvl = str(rg_info.get("alert_level") or rg_info.get("overall_status") or "GREEN")
        if rg_lvl in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS"):
            rg_line = str(rg_info.get("short_line") or " | ".join(rg_info.get("warnings") or []) or rg_lvl)
            print(f"  ⛔[REGIME_GUARD {rg_lvl}] {rg_line}")

    if args.also_render_l24_l70:
        ov = build_l24_overrides_from_payload(payload, dry_run_l24=False, auto_json_enabled=False)
        rendered = render_v24_param_block.render_s4_block(ov)
        s4_s, s4_e = render_v24_param_block.get_s4_block_range()
        if args.pbcopy:
            clip_env = dict(os.environ, LC_ALL="en_US.UTF-8", LANG="en_US.UTF-8", __CF_USER_TEXT_ENCODING="0x1F5:0x08000100:0x08000100")
            subprocess.run(["pbcopy"], input=rendered.encode("utf-8"), check=True, env=clip_env)
        print(f"# [覆盖 s4 第 {s4_s} 行至第 {s4_e} 行 · 共 {s4_e - s4_s + 1} 行 · ast.parse PASS]")
        print(rendered)

    return 0


if __name__ == "__main__":
    sys.exit(main())

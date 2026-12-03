#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v231_auto_signal_json_emitter.py — Mac 端 09:25:02 纯 Python 自动信号发射器 (V23.2 -> V25 BigQMT)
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

DEFAULT_ACCOUNT_ID = "18890995"
SOURCE_VERSION = "V23.2_Full"
SCHEMA_VERSION = "v25_daily_order_signal_v1"

STRAT_ID_MAP = {
    "1to2": "s_1to2",
    "2to3": "s_2to3",
    "3to4": "s_3to4",
    "4to5": "s_4to5",
    "high": "s_high",
    "pry": "s_pry",
    "20cm": "s_20cm",
    "fangong": "s_fangong",
    "s_1to2": "s_1to2",
    "s_2to3": "s_2to3",
    "s_3to4": "s_3to4",
    "s_4to5": "s_4to5",
    "s_high": "s_high",
    "s_pry": "s_pry",
    "s_20cm": "s_20cm",
    "s_20cm_deepopen": "s_20cm_deepopen",
    "s_5ban": "s_5ban",
    "s_fangong": "s_fangong",
}

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_v22_shadow_today as v22  # noqa: E402
import fast_fangong_today as ffg    # noqa: E402
import fast_4to5_today as f45       # noqa: E402
import render_v24_param_block       # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION after imports!"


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
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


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


def _fetch_tencent_pre_close(code_qmt: str) -> float:
    c6 = str(code_qmt).split(".")[0].zfill(6)
    sym = ("sh" if c6.startswith(("5", "6", "9")) else "sz") + c6
    url = f"http://qt.gtimg.cn/q={sym}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        raw = opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=2.0).read().decode("gbk", "ignore")
        if '="' in raw:
            f = raw.split('="', 1)[1].split("~")
            if len(f) > 5 and float(f[4] or 0.0) > 0.0:
                return round(float(f[4]), 2)
    except Exception:
        pass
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

        # f1: 主概念动态 Elo >= 135 (from local caches if aligned)
        f1 = False
        try:
            if CACHE_1TO2_PATH.exists():
                c1 = json.loads(CACHE_1TO2_PATH.read_text(encoding="utf-8"))
                tb_map = {tb["plate"]: float(tb["elo"]) for tb in (c1.get("theme_board") or []) if tb.get("plate") and tb.get("elo") is not None}
                plate_nm = ""
                if CACHE_3TO4_PATH.exists():
                    c3 = json.loads(CACHE_3TO4_PATH.read_text(encoding="utf-8"))
                    for cand in (c3.get("candidates") or []):
                        if str(cand.get("code", "")).zfill(6) == c6:
                            plate_nm = str(cand.get("plate") or "")
                            break
                if plate_nm and tb_map.get(plate_nm, 100.0) >= 135.0:
                    f1 = True
        except Exception:
            pass
        if f1:
            hits.append("f1_elo")

        # f2 & f4: 龙虎榜机构卖出>2000万 / 一日游买入
        f2, f4 = False, False
        try:
            inst_net_yi = row_prev.get("lhb_inst_net_yi")
            if pd.notna(inst_net_yi) and float(inst_net_yi) < -0.20:
                f2 = True
            lhb_buy_p = SIM_DIR / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
            lhb_sell_p = SIM_DIR / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
            if lhb_buy_p.exists() and lhb_sell_p.exists():
                import re
                re_surf = re.compile(r"拉萨|东方财富证券.*(?:昌都|山南|拉萨)|华鑫证券.*上海分公司|中国国际金融.*上海分公司|中金.*上海分公司|高盛|瑞银|摩根大通")
                b_df = pd.read_parquet(lhb_buy_p, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL"])
                s_df = pd.read_parquet(lhb_sell_p, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL"])
                b_sub = b_df[(b_df["TRADE_DATE"].astype(str).str[:10] == d_prev) & (b_df["SECURITY_CODE"].astype(str).str[:6].str.zfill(6) == c6)]
                s_sub = s_df[(s_df["TRADE_DATE"].astype(str).str[:10] == d_prev) & (s_df["SECURITY_CODE"].astype(str).str[:6].str.zfill(6) == c6)]
                all_lhb = pd.concat([b_sub, s_sub], ignore_index=True).drop_duplicates(subset=["OPERATEDEPT_NAME", "BUY", "SELL"])
                if not all_lhb.empty:
                    inst_rows = all_lhb[all_lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)]
                    inst_sell = float(pd.to_numeric(inst_rows["SELL"], errors="coerce").fillna(0.0).sum())
                    inst_buy = float(pd.to_numeric(inst_rows["BUY"], errors="coerce").fillna(0.0).sum())
                    if inst_sell > 2e7 or (inst_sell - inst_buy) > 2e7:
                        f2 = True
                    b_seats = all_lhb[pd.to_numeric(all_lhb["BUY"], errors="coerce").fillna(0.0) > 0]["OPERATEDEPT_NAME"].astype(str)
                    if any(re_surf.search(nm) for nm in b_seats):
                        f4 = True
        except Exception:
            pass
        if f2:
            hits.append("f2_inst_sell")
        if f4:
            hits.append("f4_daysurf")

        # f3: 昨成交额 > 5日均量 3.5 倍
        f3 = False
        if len(sub_c) >= 3:
            amt_prev = float(row_prev["amt_yi"] or 0.0)
            ma5_amt = float(sub_c.iloc[-6:-1]["amt_yi"].mean() or 0.0)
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
        except Exception:
            pass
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
        src_desc = f"computed_3to4_risk7(d_prev={d_prev},hit={cnt}/7:{",".join(hits) or "none"})"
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
    if key in V232_SELL_BOOL_KEYS:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(val)
    if key in V232_SELL_INT_KEYS:
        return int(val)
    if key in V232_SELL_FLOAT_KEYS:
        return float(val)
    return val


def _apply_v232_sell_fields(
    sell: dict,
    strategy_id: str,
    code_qmt: str,
    trade_date: str,
    explicit_keys: set[str],
    buy_date: str = "",
) -> dict[str, str]:
    """Populate & validate V23.2 isolated sell fields with explicit source tracking."""
    sid = STRAT_ID_MAP.get(str(strategy_id or "").strip(), str(strategy_id or "").strip())
    sources: dict[str, str] = {}
    all_v232 = V232_SELL_KEYS_3TO4 + V232_SELL_KEYS_20CM + V232_SELL_KEYS_2TO3
    for k in all_v232:
        sources[k] = "tomorrow_sell_plan" if k in explicit_keys else "default_inactive"

    if not code_qmt:
        return sources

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
    elif sid in ("s_20cm", "s_20cm_deepopen"):
        for k in V232_SELL_KEYS_20CM:
            if k not in explicit_keys:
                sources[k] = "v232_20cm_rule_default"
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


def build_v232_buy_exit_ref(buy: dict, trade_date: str) -> dict | None:
    """Build informational V23.2 exit reference for today's buy signal (T+1 reference, zero side-effect on sell)."""
    b_mode = buy.get("BUY_MODE", "NONE")
    b_code = str(buy.get("BUY_CODE") or "")
    b_strat = STRAT_ID_MAP.get(str(buy.get("BUY_STRATEGY") or ""), str(buy.get("BUY_STRATEGY") or ""))
    if b_mode == "NONE" or (not b_code) or b_strat not in ("s_3to4", "s_2to3", "s_20cm", "s_20cm_deepopen"):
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
    elif b_strat in ("s_20cm", "s_20cm_deepopen"):
        ref["fields"] = {
            "SELL_V232_20CM_ENABLED": True,
            "SELL_20CM_TRAIL_START_HHMM": 1315,
            "SELL_20CM_TRAIL_ARM_PCT": 8.0,
            "SELL_20CM_TRAIL_DD_PP": 3.5,
        }
        ref["sources"] = {"SELL_V232_20CM_ENABLED": "v232_20cm_rule_default"}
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
            raw_plan.get("trade_date")
            or raw_plan.get("sell_date")
            or raw_plan.get("target_date")
            or ""
        ).strip()
        if plan_date and plan_date != trade_date:
            meta["sell_plan_note"] = f"忽略过期 tomorrow_sell_plan.json (plan_date={plan_date} != {trade_date})"
        else:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            buy_date = str(src.get("buy_date") or raw_plan.get("buy_date") or "").strip()
            for k in list(sell.keys()):
                if k in src and src[k] is not None:
                    sell[k] = _coerce_sell_field(k, src[k])
                    explicit_keys.add(k)
            if sell["SELL_CODE"]:
                sell["SELL_CODE"] = to_qmt_code(sell["SELL_CODE"])
            if sell.get("SELL_STRATEGY"):
                sell["SELL_STRATEGY"] = STRAT_ID_MAP.get(str(sell["SELL_STRATEGY"]).strip(), str(sell["SELL_STRATEGY"]).strip())
            if isinstance(sell["SELL_BASKET"], list):
                sell["SELL_BASKET"] = [to_qmt_code(x) for x in sell["SELL_BASKET"] if str(x or "").strip()]
            if isinstance(sell["SELL_BASKET_REF"], dict):
                sell["SELL_BASKET_REF"] = {
                    to_qmt_code(k): v for k, v in sell["SELL_BASKET_REF"].items() if str(k or "").strip()
                }
            if sell["SELL_CODE"] and float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0:
                pre_c = _fetch_tencent_pre_close(sell["SELL_CODE"])
                if pre_c > 0.0:
                    sell["SELL_PRE_CLOSE"] = pre_c
            has_target = bool(sell["SELL_CODE"]) or bool(sell["SELL_BASKET"])
            meta["has_sell_plan"] = has_target
            meta["sell_plan_source"] = str(sell_plan_path)
            meta["sell_plan_note"] = (
                f"已加载明日卖点配置({sell['SELL_CODE'] or 'BASKET'})"
                if has_target else "tomorrow_sell_plan.json 存在但无卖出标的"
            )

    v232_sources = _apply_v232_sell_fields(
        sell,
        strategy_id=str(sell.get("SELL_STRATEGY") or ""),
        code_qmt=str(sell.get("SELL_CODE") or ""),
        trade_date=trade_date,
        explicit_keys=explicit_keys,
        buy_date=buy_date,
    )
    meta["v232_sell_strategy"] = str(sell.get("SELL_STRATEGY") or "") if sell.get("SELL_CODE") else ""
    meta["v232_sell_sources"] = v232_sources

    # 仅做只读持仓告警提示，不擅自虚构未定义的卖出阈值
    if isinstance(snapshot, dict) and not meta["has_sell_plan"]:
        pos_list = snapshot.get("positions") or []
        sellable = [
            f"{p.get('code', '')}({int(p.get('can_use') or 0)}/{int(p.get('volume') or 0)}股)"
            for p in pos_list
            if int(p.get("volume") or 0) > 0
        ]
        if sellable:
            meta["sell_plan_note"] += f"；快照在持 {', '.join(sellable)}（未自动设卖单）"

    return sell, meta


def build_buy_params(res_v22: dict, res_fg: dict, premarket: bool = False) -> tuple[dict, dict]:
    buy = default_buy_params()
    pick_obj = res_v22.get("v22_pick_obj")
    cards = res_v22.get("top3_cards") or []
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
    }

    if pick_obj is not None:
        c6 = str(pick_obj.get("code") or "").zfill(6)
        card = next((c for c in cards if str(c.get("code") or "").zfill(6) == c6), None)
        if card is None and cards:
            card = cards[0]
        raw_strat = str((card or pick_obj).get("strategy") or "")
        strat_id = STRAT_ID_MAP.get(raw_strat, f"s_{raw_strat}")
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
            if strat_id in ("s_1to2", "s_high"):
                buy["BUY_CANCEL_HHMM"] = 1130
            elif strat_id == "s_3to4":
                buy["BUY_CANCEL_HHMM"] = 1030
            else:
                buy["BUY_CANCEL_HHMM"] = 0
        else:
            buy["BUY_MODE"] = "OPEN_DIRECT"
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_CANCEL_HHMM"] = 0
        return buy, pick_meta

    # 第 8 策略《反攻》空仓补位
    fg_top3 = res_fg.get("top3") or []
    if (not premarket) and res_fg.get("triggered") and fg_top3:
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


def build_human_summary(trade_date: str, buy: dict, sell: dict, pick_meta: dict, sell_meta: dict) -> str:
    b_mode = buy["BUY_MODE"]
    if b_mode == "OPEN_DIRECT":
        b_desc = (
            f"买入 {buy['BUY_CODE']} ({buy['BUY_STRATEGY']}, OPEN_DIRECT, "
            f"open={buy['BUY_OPEN_REF_PX']:.2f}, zt={buy['BUY_LIMIT_PX']:.2f})"
        )
    elif b_mode == "BREAKOUT":
        b_desc = (
            f"突破条件买 {buy['BUY_CODE']} ({buy['BUY_STRATEGY']}, "
            f"trig={buy['BUY_TRIGGER_PX']:.2f}, zt={buy['BUY_LIMIT_PX']:.2f}, cancel={buy['BUY_CANCEL_HHMM']})"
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
    return f"{trade_date} [RD049={rd_txt}] | {b_desc} | {s_desc}"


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

    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_fg = ex.submit(ffg.evaluate_fangong_today, premarket=premarket, mock_open=(mock_map or None))
        res_v22 = v22.run_v22_shadow(v22_args, return_details=True)
        res_fg = fut_fg.result()

    snap = load_json_tolerant(snapshot_path)
    trade_date = str(trade_date_override or res_v22.get("date") or now_cst().strftime("%Y-%m-%d")).strip()
    gen_cst = str(generated_at_override or now_cst().strftime("%Y-%m-%d %H:%M:%S")).strip()

    buy, pick_meta = build_buy_params(res_v22, res_fg, premarket=premarket)
    sell, sell_meta = build_sell_params(trade_date, sell_plan_path=sell_plan_path, snapshot=snap)
    buy_v232_ref = build_v232_buy_exit_ref(buy, trade_date)
    if buy_v232_ref is not None:
        pick_meta["v232_buy_exit_ref"] = buy_v232_ref
    sig_id = make_signal_id(trade_date, gen_cst, buy, sell)
    elapsed_sec = round(time.time() - t0, 3)

    payload = {
        "schema": SCHEMA_VERSION,
        "trade_date": trade_date,
        "sig_date": str(res_v22.get("sig_date") or ""),
        "generated_at_cst": gen_cst,
        "signal_id": sig_id,
        "source_version": SOURCE_VERSION,
        "account_id": str(account_id),
        "dry_run_emit": bool(dry_run_emit),
        "elapsed_sec": elapsed_sec,
        "buy": buy,
        "sell": sell,
        "pick_meta": pick_meta,
        "sell_meta": sell_meta,
        "account_snapshot": summarize_snapshot(snap),
        "human_summary": build_human_summary(trade_date, buy, sell, pick_meta, sell_meta),
    }

    target_path = Path(out_path) if out_path else (TEST_SIGNAL_PATH if dry_run_emit else PROD_SIGNAL_PATH)
    atomic_write_json(target_path, payload)
    return payload, target_path


def _probe_sh000001_ready(today_str: str) -> bool:
    url = "http://qt.gtimg.cn/q=sh000001"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        raw = opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=1.5).read().decode("gbk", "ignore")
        if '="' not in raw:
            return False
        f = raw.split('="', 1)[1].split("~")
        if len(f) <= 30:
            return False
        op = float(f[5] or 0.0)
        dt8 = str(f[30]).strip()[:8]
        q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
        return (q_dt == today_str) and (op > 0.0)
    except Exception:
        return False


def wait_until_092502_if_needed() -> None:
    """launchd 于 09:25:00 触发时，精确等待至 09:25:02.2 并探针确认腾讯集合竞价已刷新（最长到 09:25:08）。"""
    now = now_cst()
    if now.weekday() >= 5:
        return
    today_str = now.strftime("%Y-%m-%d")
    hms = int(now.strftime("%H%M%S"))
    if 92455 <= hms < 92502:
        target = now.replace(hour=9, minute=25, second=2, microsecond=200000)
        delta = (target - now).total_seconds()
        if 0.0 < delta <= 8.0:
            time.sleep(delta)
    # 若恰好在 09:25:02~09:25:07 之间启动，确认腾讯 sh000001 当日开盘价已就绪（防竞价延迟1~2秒误判空仓）
    for _ in range(15):
        cur = now_cst()
        cur_hms = int(cur.strftime("%H%M%S"))
        if not (92502 <= cur_hms < 92508):
            break
        if _probe_sh000001_ready(today_str):
            break
        time.sleep(0.4)


def build_l24_overrides_from_payload(payload: dict, dry_run_l24: bool = True) -> dict:
    ov = {
        "DRY_RUN": bool(dry_run_l24),
        "ACCOUNT_ID": str(payload.get("account_id") or DEFAULT_ACCOUNT_ID),
        "TRADE_DATE": str(payload.get("trade_date") or ""),
    }
    ov.update(payload.get("buy") or {})
    ov.update(payload.get("sell") or {})
    return ov


def main() -> int:
    ap = argparse.ArgumentParser(description="Mac 端 V23.2 -> V25 BigQMT 自动 JSON 信号发射器")
    ap.add_argument("--dry-run-emit", action="store_true", help="演练模式：写入 daily_order_signal_test.json，不覆盖正式信号")
    ap.add_argument("--also-render-l24-l70", action="store_true", help="同步调用 render_v24_param_block 打印 L24-L70 标准可复制参数块")
    ap.add_argument("--pbcopy", action="store_true", help="配合 --also-render-l24-l70 写入 macOS 剪贴板")
    ap.add_argument("--premarket", action="store_true", help="盘前推演模式")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '300287=-0.063'")
    ap.add_argument("--no-strict", dest="strict", action="store_false", default=True, help="调试时关闭 7 缓存同日严格校验")
    ap.add_argument("--wait-until-092502", action="store_true", help="09:25:00 启动时精准对齐到 09:25:02 再发射")
    ap.add_argument("--out", type=str, default="", help="自定义输出路径")
    ap.add_argument("--json-stdout", action="store_true", help="标准输出完整 JSON")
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
    )

    if args.json_stdout:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[V25_EMITTER] OK | elapsed={payload['elapsed_sec']:.3f}s | "
            f"signal_id={payload['signal_id']} | file={written_path}"
        )
        print(f"  摘要: {payload['human_summary']}")

    if args.also_render_l24_l70:
        ov = build_l24_overrides_from_payload(payload, dry_run_l24=True)
        rendered = render_v24_param_block.render_block(ov)
        if args.pbcopy:
            subprocess.run(["pbcopy"], input=rendered.encode("utf-8"), check=True)
        print(f"# [覆盖 v24 第 {render_v24_param_block.START_LINE} 行至第 {render_v24_param_block.END_LINE} 行 · 共 {render_v24_param_block.END_LINE - render_v24_param_block.START_LINE + 1} 行 · ast.parse PASS]")
        print(rendered)

    return 0


if __name__ == "__main__":
    sys.exit(main())

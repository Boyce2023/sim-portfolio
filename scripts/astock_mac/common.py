# -*- coding: utf-8 -*-
"""astock_mac.common — Mac 端唯一公共底层工具（代码规范、原子写、腾讯行情、持仓锁、停泊仓与昨涨停）。"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import sys
import threading
import urllib.request
import uuid
from zoneinfo import ZoneInfo

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
DATA_DIR = SIM_DIR / "data"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"

LIVE_SNAPSHOT_PATH = BRIDGE_DIR / "live_account_snapshot.json"
TOMORROW_SELL_PLAN_PATH = BRIDGE_DIR / "tomorrow_sell_plan.json"
PROD_SIGNAL_PATH = BRIDGE_DIR / "daily_order_signal.json"
TEST_SIGNAL_PATH = BRIDGE_DIR / "daily_order_signal_test.json"
PORTFOLIO_STATE_PATH = SIM_DIR / "portfolio_state.json"
ABN12_ACTIVE_POS_PATH = DATA_DIR / "s_abn12_active_pos.json"
DULI4B_ACTIVE_POS_PATH = DATA_DIR / "s_duli4b_active_pos.json"
DULI_KAYIDONG_ACTIVE_POS_PATH = DATA_DIR / "s_duli_kayidong_active_pos.json"
FEATURE_TABLE1_PATH = DATA_DIR / "feature_store" / "stock_flow_chip_pit.parquet"

DEFAULT_ACCOUNT_ID = "18890995"
MANUAL_PARK_OPEN_BLACKLIST = frozenset({"s_1to2", "s_fangong", "s_duli_20cm"})
MANUAL_PARK_KEEP_ZT_TH = 0.095
MANUAL_PARK_KEEP_ZT_20CM_TH = 0.195


def now_cst() -> datetime.datetime:
    return datetime.datetime.now(TZ_CST)


def norm_code6(code: object) -> str:
    raw = str(code or "").strip().upper()
    for p in ("SH", "SZ", "BJ", ".SS", ".SZ", ".SH", ".BJ"):
        if raw.startswith(p) and len(raw) > len(p):
            raw = raw[len(p):]
        if raw.endswith(p):
            raw = raw[: -len(p)]
    raw = raw.split(".")[0]
    return raw.zfill(6) if raw.isdigit() else ""


def bare_code(raw: str) -> str:
    s = str(raw or "").strip().upper()
    for p in ("SH", "SZ", "BJ", ".SS", ".SZ", ".SH", ".BJ"):
        if s.startswith(p) and len(s) > len(p):
            s = s[len(p):]
        if s.endswith(p):
            s = s[: -len(p)]
    return s.zfill(6)


def to_qmt_code(code: str) -> str:
    s = str(code or "").strip().upper()
    if not s:
        return ""
    if "." in s:
        return s
    c6 = s[-6:].zfill(6)
    if c6.startswith(("4", "8", "92")):
        return f"{c6}.BJ"
    if c6.startswith(("6", "5", "9")):
        return f"{c6}.SH"
    return f"{c6}.SZ"


def market_prefix(code: str) -> str:
    c = bare_code(code)
    if c.startswith(("4", "8", "92")):
        return "bj"
    if c.startswith(("6", "5", "9")):
        return "sh"
    return "sz"


def is_20cm_code(code: str) -> bool:
    c6 = norm_code6(code)
    return c6.startswith(("300", "301", "688", "689"))


def is_30cm_code(code: str) -> bool:
    c6 = norm_code6(code)
    return c6.startswith(("43", "83", "87", "92"))


def parse_code_set(raw: object) -> set[str]:
    out: set[str] = set()
    if not raw:
        return out
    tokens = list(raw) if isinstance(raw, (set, list, tuple)) else str(raw).replace("，", ",").replace("；", ",").replace(";", ",").replace(" ", ",").split(",")
    for item in tokens:
        for tok in str(item or "").replace("，", ",").replace("；", ",").replace(";", ",").replace(" ", ",").split(","):
            tok = tok.strip().upper()
            if not tok:
                continue
            c6 = tok.split(".")[0][-6:].zfill(6)
            if c6.isdigit():
                out.add(c6)
    return out


def load_json_tolerant(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return None
        obj, _ = json.JSONDecoder().raw_decode(raw)
        return obj if isinstance(obj, dict) else None
    except Exception as exc:
        print(f"[WARN astock_mac.common] load_json_tolerant({path}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc_u:
                print(f"[WARN astock_mac.common] unlink tmp {tmp} failed: {exc_u}", file=sys.stderr)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def fetch_tencent_quotes_raw(codes: list[str], timeout: float = 4.0) -> dict[str, dict]:
    """Unified Tencent qt.gtimg.cn batch quote fetcher (zero proxy, zero yfinance)."""
    clean_c6s = [norm_code6(c) for c in codes if norm_code6(c)]
    if not clean_c6s:
        return {}
    syms = [market_prefix(c) + c for c in clean_c6s]
    url = "https://qt.gtimg.cn/q=" + ",".join(syms)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout) as resp:
        raw = resp.read().decode("gbk", errors="ignore")
    out: dict[str, dict] = {}
    for ln in raw.strip().splitlines():
        if '="' not in ln:
            continue
        body = ln.split('="', 1)[1].rstrip('";')
        f = body.split("~")
        if len(f) < 39:
            continue
        c6 = f[2].zfill(6)
        q_ts = str(f[30]).strip() if len(f) > 30 else ""
        dt8 = q_ts[:8]
        q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
        q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
        out[c6] = {
            "name": f[1].strip(),
            "price": float(f[3] or 0.0),
            "prev_close": float(f[4] or 0.0),
            "open": float(f[5] or 0.0),
            "bid1": float(f[9] or 0.0),
            "bid1_vol": int(float(f[10] or 0)) if len(f) > 10 else 0,
            "ask1": float(f[19] or 0.0) if len(f) > 19 else 0.0,
            "ask1_vol": int(float(f[20] or 0)) if len(f) > 20 else 0,
            "high": float(f[33] or 0.0),
            "low": float(f[34] or 0.0),
            "turnover": float(f[37] or 0.0) / 1e4,
            "turnover_rate": float(f[38] or 0.0),
            "raw_time": q_ts,
            "q_dt": q_dt,
            "q_hhmm": q_hhmm,
        }
    return out


def fetch_tencent_pre_close(code: str, trade_date: str = "", timeout: float = 3.0) -> float:
    c6 = norm_code6(code)
    if not c6:
        return 0.0
    td_s = str(trade_date or "").strip()[:10]
    try:
        qmap = fetch_tencent_quotes_raw([c6], timeout=timeout)
        qk = qmap.get(c6)
        if isinstance(qk, dict):
            px = float(qk.get("prev_close") or 0.0)
            q_dt = str(qk.get("q_dt") or "")
            if td_s and q_dt and q_dt != td_s:
                fb_pit = lookup_prev_close_pit(c6, td_s)
                if fb_pit > 0.0:
                    return fb_pit
                if q_dt < td_s:
                    cl = float(qk.get("price") or 0.0)
                    if cl > 0.0:
                        return round(cl, 2)
            elif px > 0.0:
                return round(px, 2)
    except Exception as exc:
        print(f"[WARN astock_mac.common] fetch_tencent_pre_close({c6}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    if td_s:
        fb_c = lookup_prev_close_pit(c6, td_s)
        if fb_c > 0.0:
            print(f"[INFO_PRE_CLOSE_FALLBACK] {code} {td_s}: Tencent unavailable/stale, fallback Table1 pre_close={fb_c:.2f}", file=sys.stderr)
            return fb_c
    return 0.0


def fetch_tencent_open_ret(code: str, trade_date: str = "", timeout: float = 2.0) -> float | None:
    c6 = norm_code6(code)
    td_s = str(trade_date or "").strip()[:10]
    if not c6 or not td_s:
        return None
    try:
        qmap = fetch_tencent_quotes_raw([c6], timeout=timeout)
        qk = qmap.get(c6)
        if not isinstance(qk, dict):
            return None
        pc = float(qk.get("prev_close") or 0.0)
        op = float(qk.get("open") or 0.0)
        q_dt = str(qk.get("q_dt") or "")
        q_hhmm = str(qk.get("q_hhmm") or "")
        if not (q_dt == td_s and len(q_hhmm) == 4 and q_hhmm.isdigit() and q_hhmm >= "0925"):
            return None
        if pc > 0.0 and op > 0.0:
            return (op / pc) - 1.0
    except Exception as exc:
        print(f"[WARN astock_mac.common] fetch_tencent_open_ret({c6}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return None


def index_portfolio_positions(pf_obj: dict | None) -> dict[str, dict]:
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
        c6 = norm_code6(raw_c)
        qcode = to_qmt_code(raw_c)
        if c6:
            out[c6] = v
        if qcode:
            out[qcode] = v
    return out


def collect_active_short_term_codes(
    td_iso: str,
    bridge_dir: Path | None = None,
    data_dir: Path | None = None,
    pf_path: Path | None = None,
) -> set[str]:
    """Single source of truth for active short-term strategy codes (prevents s45 auto-park hijack)."""
    bridge_dir = Path(bridge_dir) if bridge_dir is not None else BRIDGE_DIR
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    pf_path = Path(pf_path) if pf_path is not None else PORTFOLIO_STATE_PATH
    active: set[str] = set()
    for fname in ("s_duli4b_active_pos.json", "s_abn12_active_pos.json", "s_duli_kayidong_active_pos.json"):
        obj = load_json_tolerant(data_dir / fname)
        if not isinstance(obj, dict):
            continue
        for hc in (obj.get("held_codes") or []):
            c6 = norm_code6(hc)
            if c6:
                active.add(c6)
        for pos in (obj.get("positions") or []):
            if isinstance(pos, dict):
                c6 = norm_code6(pos.get("code6") or pos.get("code") or pos.get("qmt_code"))
                if c6:
                    active.add(c6)
    pf = load_json_tolerant(pf_path)
    if isinstance(pf, dict):
        a_pos = ((pf.get("accounts") or {}).get("a_share") or {}).get("positions")
        items = list(a_pos.items()) if isinstance(a_pos, dict) else ([("", x) for x in a_pos] if isinstance(a_pos, list) else [])
        for k, v in items:
            if not isinstance(v, dict) or int(v.get("shares", v.get("volume", 1)) or 0) <= 0:
                continue
            if str(v.get("strategy_id") or v.get("strategy") or "").strip() == "manual_astock2_park":
                continue
            c6 = norm_code6(v.get("ticker") or v.get("code") or k)
            if c6:
                active.add(c6)
    sig = load_json_tolerant(bridge_dir / "daily_order_signal.json")
    if isinstance(sig, dict) and str(sig.get("trade_date") or "").strip()[:10] == td_iso[:10]:
        raw_b = sig.get("buy")
        b = raw_b if isinstance(raw_b, dict) else {}
        if str(b.get("BUY_MODE") or "NONE") != "NONE":
            cb = norm_code6(b.get("BUY_CODE"))
            if cb:
                active.add(cb)
            for bc in (b.get("BUY_BASKET") or []):
                cbc = norm_code6(bc)
                if cbc:
                    active.add(cbc)
    return active


def is_manual_park_plan(plan_obj: dict | None, src: dict | None = None, plan_meta: dict | None = None) -> bool:
    """Single source of truth for recognizing manual_astock2_park across emitter, tail scanner, and s45."""
    p = plan_obj if isinstance(plan_obj, dict) else {}
    raw_sell = p.get("sell")
    s = src if isinstance(src, dict) else (raw_sell if isinstance(raw_sell, dict) else p)
    raw_meta = p.get("sell_meta")
    m = plan_meta if isinstance(plan_meta, dict) else (raw_meta if isinstance(raw_meta, dict) else {})
    strat_s = str(s.get("strategy") or p.get("strategy") or m.get("strategy") or "").strip()
    if strat_s == "s_a2_tech_top2_yield":
        return False
    if bool(s.get("yield_on_any_buy") or p.get("yield_on_any_buy") or m.get("yield_on_any_buy")):
        return True
    return strat_s == "manual_astock2_park"


def prev_zt_threshold(code: str) -> float:
    return MANUAL_PARK_KEEP_ZT_20CM_TH if is_20cm_code(code) else MANUAL_PARK_KEEP_ZT_TH


def is_prev_zt(code: str, prev_ret: float | None) -> bool:
    if prev_ret is None:
        return True  # fail-closed when previous return unavailable
    return float(prev_ret) >= prev_zt_threshold(code)


def _resolve_table1_path(table1_path: Path | None) -> Path:
    if table1_path is not None:
        return Path(table1_path)
    mod = sys.modules.get("v231_auto_signal_json_emitter")
    if mod is None:
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and str(getattr(main_mod, "__file__", "")).endswith("v231_auto_signal_json_emitter.py"):
            mod = main_mod
    return Path(getattr(mod, "FEATURE_TABLE1_PATH", FEATURE_TABLE1_PATH)) if mod is not None else FEATURE_TABLE1_PATH


def lookup_prev_close_pit(code: str, trade_date: str, table1_path: Path | None = None) -> float:
    """PIT lookup of exact T-1 close from Table1 parquet (SFC calendar + 12d staleness guard)."""
    c6 = norm_code6(code)
    t1_p = _resolve_table1_path(table1_path)
    if (not c6) or (not t1_p.exists()):
        return 0.0
    try:
        import pyarrow.parquet as pq
        td = str(trade_date or "").strip()[:10]
        expected_t1 = ""
        try:
            import s44_rules_engine as _eng
            cal = _eng.get_sfc_calendar()
            prevs = [d for d in cal if d < td]
            if prevs:
                expected_t1 = str(prevs[-1])[:10]
        except Exception as exc_cal:
            print(f"[WARN_PRE_CLOSE_SFC_CAL] {c6} {td}: {type(exc_cal).__name__}:{exc_cal}", file=sys.stderr)
        if not expected_t1:
            from cn_trading_calendar import prev_cn_trading_day
            expected_t1 = prev_cn_trading_day(td)
        if not expected_t1 or expected_t1 >= td:
            return 0.0
        if (datetime.date.fromisoformat(td) - datetime.date.fromisoformat(expected_t1)).days > 12:
            print(f"[WARN_PRE_CLOSE_TABLE1_STALE] {code} {td}: T-1={expected_t1} gap>12d", file=sys.stderr)
            return 0.0
        tbl = pq.read_table(
            t1_p,
            columns=["date", "code6", "close"],
            filters=[("date", "==", expected_t1), ("code6", "==", c6)],
        )
        df = tbl.to_pandas().sort_values("date")
        if df.empty:
            print(f"[WARN_PRE_CLOSE_TABLE1_STALE] {code} {td}: SFC_PQ missing expected T-1={expected_t1}", file=sys.stderr)
            return 0.0
        cl = float(df.iloc[-1].get("close") or 0.0)
        return round(cl, 2) if cl > 0.0 else 0.0
    except Exception as exc:
        print(f"[WARN_PRE_CLOSE_TABLE1] {c6} {trade_date}: {type(exc).__name__}:{exc}", file=sys.stderr)
        return 0.0


def lookup_prev_ret_pit(
    code: str,
    trade_date: str,
    table1_path: Path | None = None,
    sig_date: str = "",
) -> float | None:
    """PIT lookup of exact T-1 return from Table1 parquet (handles 10cm & 20cm is_zt fallback)."""
    c6 = norm_code6(code)
    t1_p = _resolve_table1_path(table1_path)
    if (not c6) or (not t1_p.exists()):
        return None
    try:
        import pandas as pd
        import pyarrow.parquet as pq
        td = str(trade_date or "").strip()[:10]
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
            t1_p,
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
        is_20 = c6.startswith(("30", "68"))
        if bool(row.get("is_zt")):
            if is_20 and (ret_f is None or ret_f < 0.195):
                return 0.20
            if (not is_20) and (ret_f is None or ret_f < 0.095):
                return 0.10
        return ret_f
    except Exception as exc:
        print(f"[WARN_LOOKUP_PREV_RET] {c6} {trade_date}: {type(exc).__name__}:{exc}", file=sys.stderr)
        return None

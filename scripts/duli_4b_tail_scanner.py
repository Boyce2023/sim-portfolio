#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
duli_4b_tail_scanner.py — 独立四板 V1.1（纯4连板主动断板避函 · 14:55尾盘独立暂态扫描器）

「独立」指独立于 S4.2 主仓单独运行的阶段性暂态策略（同独立五板、独立20cm口径），
适用起点：2026-10-15（10月中旬监管发函压高度、光洋股份起）。

核心四条件（零未来函数、零 yfinance、14:55 盘口即算即用）：
  1. 纯4板断板收绿：10cm主板非ST，前日严格==4连板且无重点监控/10日停牌，14:55跌幅在 (-9.5%, 0%)
  2. 拒高开派发：今日开盘涨幅 < +5.0%
  3. 拒冲5板失败：今日盘中最高涨幅 < +9.5%（剔除鲁阳节能类冲5板炸板失败）
  4. 真实换手充分洗盘：成交额 / 真实自由流通市值 >= 40.0%（多只命中按真实换手率降序取第1只）
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sqlite3
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import s44_rules_engine as eng  # noqa: E402
from cn_trading_calendar import is_cn_trading_day, prev_cn_trading_day  # noqa: E402
from astock_mac.common import (  # noqa: E402
    atomic_write_json as _common_atomic_write_json,
    fetch_tencent_quotes_raw as _common_fetch_tencent_quotes,
    is_manual_park_plan as _common_is_manual_park_plan,
    prev_zt_threshold as _common_prev_zt_threshold,
    to_qmt_code as _common_to_qmt_code,
)

FEATURE_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SNAPSHOT_JSON = SIM / "qmt/qmt_bridge/live_account_snapshot.json"
TOMORROW_SELL_PLAN_JSON = SIM / "qmt/qmt_bridge/tomorrow_sell_plan.json"
PORTFOLIO_JSON = SIM / "portfolio_state.json"
PROD_SIGNAL_PATH = SIM / "qmt/qmt_bridge/daily_order_signal.json"
TEST_SIGNAL_PATH = SIM / "qmt/qmt_bridge/daily_order_signal_test.json"
DULI4B_ACTIVE_POS_PATH = SIM / "data/s_duli4b_active_pos.json"
DULI4B_CB_STATE_PATH = SIM / "data/s_duli4b_cb_state.json"
PIT_TOP10_JSON = SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json"
TOX_NOTICES_PQ = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"

OPEN_MAX_PCT = 5.0
HIGH_MAX_PCT = 9.5
RET_MIN_PCT = -9.5
RET_MAX_PCT = 0.0
REAL_TURN_MIN_PCT = 40.0
SWEET_AMT_MIN_T = 1.3
SWEET_AMT_MAX_T = 1.85
RATIO_20D_MAX = 1.15
DEFAULT_ACCOUNT_ID = "18890995"

DULI4B_TOX_RE = re.compile(
    r"(?:立案告知书|立案调查|收到立案|减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|减持计划|退市风险|违法违规)"
)
DULI4B_TOX_EXC_RE = re.compile(r"(?:回复|回函|核查意见|延期的|不涉及|风险评估报告|事前认可函)")

_PIT_TOP10_CACHE: dict[str, Any] | None = None


def _get_pit_top10_lock_pct(code6: str, as_of_date: str) -> float | None:
    global _PIT_TOP10_CACHE
    if _PIT_TOP10_CACHE is None:
        if PIT_TOP10_JSON.exists():
            try:
                _PIT_TOP10_CACHE = json.loads(PIT_TOP10_JSON.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[WARN duli_4b] 读取 {PIT_TOP10_JSON} 失败: {exc}", file=sys.stderr)
                _PIT_TOP10_CACHE = {}
        else:
            _PIT_TOP10_CACHE = {}
    recs = _PIT_TOP10_CACHE.get(str(code6).zfill(6)) or []
    valid = [
        x for x in recs
        if isinstance(x, (list, tuple)) and len(x) >= 3 and x[2] is not None
        and (not as_of_date or str(x[0])[:10] <= as_of_date)
    ]
    if not valid:
        return None
    best = max(valid, key=lambda x: (str(x[1])[:10], str(x[0])[:10]))
    return round(float(max(0.0, min(95.0, float(best[2])))), 2)


def _query_duli4b_tox_90d(codes: list[str], sig_date: str) -> dict[str, list[str]]:
    """Query strict poison-pill notices (立案告知书/立案调查/减持计划/退市风险) strictly <= sig_date."""
    out: dict[str, list[str]] = {}
    clean = sorted({str(c).zfill(6) for c in codes if c})
    if not clean:
        return out
    lo90 = f"{(datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
    hi = f"{sig_date} 23:59:59"
    rows: list[tuple[str, str, str]] = []
    if eng.CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{eng.CNINFO_DB}?mode=ro", uri=True)
        try:
            ph = ",".join("?" * len(clean))
            q_rows = con.execute(
                f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                clean + [lo90, hi],
            ).fetchall()
            rows.extend((str(sc).zfill(6), str(pdt or ""), str(ttl or "")) for sc, pdt, ttl in q_rows)
        except Exception as exc:
            raise RuntimeError(f"CNINFO_DB毒丸查询失败:{type(exc).__name__}:{exc}") from exc
        finally:
            con.close()
    if TOX_NOTICES_PQ.exists():
        try:
            t_df = pq.read_table(
                TOX_NOTICES_PQ,
                columns=["sec_code", "pub_datetime_cst", "title"],
                filters=[("sec_code", "in", clean)],
            ).to_pandas()
            for r in t_df.itertuples(index=False):
                pdt = str(r.pub_datetime_cst or "")
                if lo90 <= pdt <= hi:
                    rows.append((str(r.sec_code).zfill(6), pdt, str(r.title or "")))
        except Exception as exc:
            raise RuntimeError(f"TOX_NOTICES_PQ毒丸查询失败:{type(exc).__name__}:{exc}") from exc
    seen: set[tuple[str, str, str]] = set()
    for c6, pdt, ttl in rows:
        if DULI4B_TOX_RE.search(ttl) and (not DULI4B_TOX_EXC_RE.search(ttl)):
            k = (c6, pdt[:10], ttl[:50])
            if k not in seen:
                seen.add(k)
                out.setdefault(c6, []).append(f"{pdt[:10]}:{ttl[:28]}")
    return out


def load_prev_4b_pool(asof_date: str | None = None) -> tuple[str, pd.DataFrame]:
    """Read latest PIT parquet and return 10cm non-ST strictly ==4-board stocks as of last close."""
    cols = [
        "date", "code6", "name", "is_st", "close", "amt_yi", "turn_pct",
        "float_mv_yi", "real_free_mcap_yi", "is_zt", "streak", "zdjk_active", "halt_10d", "reg_letter_10d",
    ]
    df = pq.read_table(FEATURE_PARQ, columns=cols, filters=[("date", ">=", "2026-10-15")]).to_pandas()
    df["date"] = df["date"].astype(str)
    last_dt = asof_date or str(df["date"].max())
    sub = df[df["date"] == last_dt].copy()
    is_10 = ~sub["code6"].astype(str).str.startswith(("300", "301", "688", "689", "8", "4", "92"))
    pool = sub[
        is_10
        & (~sub["is_st"].eq(True))
        & (~sub["name"].astype(str).str.contains("ST", na=False))
        & (sub["is_zt"].eq(True))
        & (sub["streak"] == 4)
        & (sub["zdjk_active"] == 0)
        & (sub["halt_10d"] == 0)
    ].sort_values("amt_yi", ascending=False).reset_index(drop=True)
    return last_dt, pool


def check_account_empty(today_str: str | None = None, require_today_snapshot: bool = False) -> tuple[bool, int, float]:
    """Fail-closed empty-account check across live snapshot (online/date/pos/active orders), portfolio_state a_share, and morning daily_order_signal."""
    td = (today_str or datetime.date.today().isoformat())[:10]
    if not SNAPSHOT_JSON.exists():
        print(f"[WARN duli_4b] 缺失账户快照 {SNAPSHOT_JSON} (fail-closed)", file=sys.stderr)
        return False, -1, 0.0
    try:
        raw = SNAPSHOT_JSON.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            raise ValueError("empty snapshot json")
        snap, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(snap, dict):
            raise ValueError("snapshot json is not dict")
        if snap.get("broker_online") is not True:
            print(f"[WARN duli_4b] broker_online={snap.get('broker_online')!r} 非True (fail-closed)", file=sys.stderr)
            return False, -1, 0.0
        snap_acct = str(snap.get("account_id") or "").strip()
        if snap_acct and snap_acct != DEFAULT_ACCOUNT_ID:
            print(f"[WARN duli_4b] snapshot account_id={snap_acct} != {DEFAULT_ACCOUNT_ID} (fail-closed)", file=sys.stderr)
            return False, -1, 0.0
        snap_upd = str(snap.get("updated_at") or "").strip()
        snap_dt = str(snap.get("date") or snap_upd or "").strip()[:10]
        snap_hhmm = snap_upd[11:16] if len(snap_upd) >= 16 else ""
        if require_today_snapshot:
            if snap_dt != td:
                print(f"[WARN duli_4b] 账户快照过期 date={snap_dt!r} != 今日{td} (fail-closed)", file=sys.stderr)
                return False, -1, 0.0
            if (not snap_hhmm) or snap_hhmm < "14:50":
                print(f"[WARN duli_4b] 账户快照非尾盘刷新 updated_at={snap_upd!r} (<14:50, fail-closed)", file=sys.stderr)
                return False, -1, 0.0
        pos = [
            p for p in (snap.get("positions") or [])
            if isinstance(p, dict) and (int(p.get("volume", 0) or 0) > 0 or int(p.get("can_use", 0) or 0) > 0)
        ]
        active_ords = [
            o for o in (snap.get("orders") or [])
            if isinstance(o, dict) and int(o.get("status", -1) if o.get("status") is not None else -1) in (48, 49, 50, 51, 52, 55, 255)
        ]
        if active_ords:
            print(f"[WARN duli_4b] 快照含 {len(active_ords)} 笔在途委托 (fail-closed)", file=sys.stderr)
            return False, max(1, len(pos)), 0.0
        if require_today_snapshot:
            def _is_buy_rec(rec: dict) -> bool:
                op = rec.get("op_type", rec.get("offset_flag", rec.get("side")))
                rmk = str(rec.get("remark") or rec.get("tag") or "")
                return (op in (23, 48, "BUY", "buy")) or ("V23_SEMI_AUTO_B" in rmk)
            bought_ords = [
                o for o in (snap.get("orders") or [])
                if isinstance(o, dict) and _is_buy_rec(o) and (
                    int(o.get("traded_vol", o.get("traded_volume", 0)) or 0) > 0
                    or int(o.get("status", -1) if o.get("status") is not None else -1) in (48, 49, 50, 51, 52, 53, 55, 56, 255)
                )
            ]
            bought_deals = [
                d for d in (snap.get("deals") or [])
                if isinstance(d, dict) and _is_buy_rec(d) and int(d.get("volume", d.get("traded_vol", 1)) or 0) > 0
            ]
            if bought_ords or bought_deals:
                print(f"[WARN duli_4b] 当日已有早盘买入成交/在途单(ords={len(bought_ords)}, deals={len(bought_deals)}, fail-closed)", file=sys.stderr)
                return False, max(1, len(pos)), 0.0
        acct = snap.get("account") if isinstance(snap.get("account"), dict) else {}
        avail_raw = acct.get("available")
        if avail_raw is None:
            avail_raw = snap.get("available_cash", snap.get("available", 0.0))
        avail = float(avail_raw or 0.0)
        n_pos = len(pos)
        if PORTFOLIO_JSON.exists():
            try:
                pf_raw = json.loads(PORTFOLIO_JSON.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(pf_raw, dict):
                    a_pos = ((pf_raw.get("accounts") or {}).get("a_share") or {}).get("positions")
                    if a_pos is None:
                        a_pos = pf_raw.get("positions")
                else:
                    a_pos = []
                if isinstance(a_pos, dict):
                    pf_open = [v for v in a_pos.values() if isinstance(v, dict) and int(v.get("shares", v.get("volume", 1)) or 0) > 0]
                elif isinstance(a_pos, list):
                    pf_open = [v for v in a_pos if isinstance(v, dict) and int(v.get("shares", v.get("volume", 1)) or 0) > 0]
                else:
                    pf_open = []
                n_pos = max(n_pos, len(pf_open))
            except Exception as pf_exc:
                print(f"[WARN duli_4b] portfolio_state.json 解析失败(fail-closed): {type(pf_exc).__name__}", file=sys.stderr)
                return False, -1, 0.0
        if require_today_snapshot and PROD_SIGNAL_PATH.exists():
            try:
                sig_raw = json.loads(PROD_SIGNAL_PATH.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(sig_raw, dict) and str(sig_raw.get("trade_date") or "")[:10] == td:
                    b_cfg = sig_raw.get("buy") if isinstance(sig_raw.get("buy"), dict) else {}
                    b_mode = str(b_cfg.get("BUY_MODE") or "NONE")
                    if b_mode not in ("NONE", "TAIL_DIRECT"):
                        b_strat = str(b_cfg.get("BUY_STRATEGY") or "")
                        b_can = int(b_cfg.get("BUY_CANCEL_HHMM") or 0)
                        if b_can <= 0:
                            b_can = 1455 if (b_mode == "BASKET" or b_strat == "s_fangong") else (1130 if b_strat in ("s_1to2", "s_high") else 1030)
                        can_hhmm_str = f"{b_can // 100:02d}:{b_can % 100:02d}"
                        if snap_hhmm < can_hhmm_str:
                            print(f"[WARN duli_4b] 早盘买单窗尚未结束 BUY_MODE={b_mode} cancel={can_hhmm_str} > snap={snap_hhmm} (fail-closed)", file=sys.stderr)
                            return False, max(1, n_pos), avail
            except Exception as sig_exc:
                print(f"[WARN duli_4b] daily_order_signal.json 读取异常(fail-closed): {type(sig_exc).__name__}", file=sys.stderr)
                return False, -1, 0.0
        return n_pos == 0, n_pos, avail
    except Exception as exc:
        print(f"[WARN duli_4b] 账户快照解析失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        return False, -1, 0.0


def _fetch_tencent_quotes(codes: list[str]) -> dict[str, dict[str, float]]:
    """Direct Tencent qt.gtimg.cn batch quote via astock_mac.common single source of truth."""
    return _common_fetch_tencent_quotes(codes, timeout=8.0)


def _lookup_prev_ret_sfc(code6: str, trade_date: str) -> float | None:
    """Lookup latest trading day's close-to-close return strictly < trade_date from FEATURE_PARQ."""
    c6 = str(code6 or "").strip().split(".")[0].zfill(6)
    if (not c6.isdigit()) or (not FEATURE_PARQ.exists()):
        return None
    try:
        df = pq.read_table(
            FEATURE_PARQ,
            columns=["date", "code6", "close"],
            filters=[("code6", "=", c6), ("date", "<", trade_date[:10])],
        ).to_pandas()
        if df.empty or len(df) < 2:
            return None
        df["date"] = df["date"].astype(str)
        df = df.sort_values("date").tail(2)
        c_prev = float(df.iloc[0]["close"] or 0.0)
        c_last = float(df.iloc[1]["close"] or 0.0)
        if c_prev > 0.0 and c_last > 0.0:
            return (c_last / c_prev) - 1.0
    except Exception as exc:
        print(f"[WARN duli_4b] _lookup_prev_ret_sfc({c6}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return None


def compute_d4b_tail_traffic_light(asof_date: str | None = None) -> dict[str, Any]:
    """Compute pure-pct s_duli_4b tail traffic light: YELLOW_WAIT when macro in [1.30T,1.85T]&ratio<=1.15, CB ok & clean 4B pool>0; else GREEN_EMPTY."""
    try:
        last_dt, pool = load_prev_4b_pool(asof_date)
        am = eng.compute_mkt_amt_t1(last_dt)
        mkt_t = float(am.get("mkt_amt_t") or 0.0)
        ratio_20d = float(am.get("mkt_amt_ratio_20d") or 1.0)
        sweet_ok = bool(SWEET_AMT_MIN_T <= mkt_t <= SWEET_AMT_MAX_T)
        macro_ok = bool(am.get("duli4b_gate_ok", sweet_ok and ratio_20d <= RATIO_20D_MAX))
        cb_paused = False
        cb_reason = ""
        if DULI4B_CB_STATE_PATH.exists():
            cb_obj = json.loads(DULI4B_CB_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(cb_obj, dict):
                consec = int(cb_obj.get("consec_losses") or 0)
                last_ret = float(cb_obj.get("last_ret_pct") or 0.0)
                if cb_obj.get("paused") or consec >= 2 or last_ret <= -10.0:
                    cb_paused = True
                    cb_reason = f"CB停机(consec={consec},last={last_ret:+.2f}%)"
        clean_codes: list[str] = []
        if not pool.empty:
            codes = pool["code6"].astype(str).tolist()
            try:
                cal_4b = eng.get_sfc_calendar()
                bd_4b = cal_4b[cal_4b.index(last_dt) + 1] if (last_dt in cal_4b and cal_4b.index(last_dt) + 1 < len(cal_4b)) else datetime.date.today().isoformat()
                zdjk_map = eng.load_zdjk_pit(last_dt, bd_4b)
                reg_map = eng.load_reg_pit(last_dt)
                abn_map = eng.compute_abn_spaces_batch(codes, last_dt)
                tox_map = _query_duli4b_tox_90d(codes, last_dt)
                filter_ok = True
            except Exception as exc_g:
                print(f"[WARN duli_4b] traffic_light 候选过滤异常: {type(exc_g).__name__}: {exc_g}", file=sys.stderr)
                zdjk_map, reg_map, abn_map, tox_map = {}, {}, {}, {}
                filter_ok = False
            for r in pool.itertuples(index=False):
                c6 = str(r.code6).zfill(6)
                if not filter_ok:
                    continue
                if c6 in zdjk_map:
                    continue
                if int(r.reg_letter_10d or 0) > 0 or int((reg_map.get(c6) or {}).get("reg_letter_10d", 0)) > 0:
                    continue
                if tox_map.get(c6):
                    continue
                if c6 not in abn_map:
                    continue
                abn_c = abn_map.get(c6) or {}
                sp10 = abn_c.get("space_10d100")
                sp30 = abn_c.get("space_30d200")
                if abn_c.get("veto_a3") or (sp10 is not None and float(sp10) <= 0.0):
                    continue
                if abn_c.get("veto_a4") or (sp30 is not None and float(sp30) <= eng.A4_SPACE30_VETO_LE_PCT):
                    continue
                clean_codes.append(c6)
        if macro_ok and (not cb_paused) and len(clean_codes) > 0:
            return {
                "light": "YELLOW_WAIT",
                "label": f"黄灯等待({len(clean_codes)}只洁净4板候选)",
                "base_date": last_dt,
                "mkt_amt_t1_t": round(mkt_t, 3),
                "mkt_amt_ratio_20d": round(ratio_20d, 3),
                "clean_pool_count": len(clean_codes),
                "clean_codes": clean_codes,
                "detail": f"T-1额={mkt_t:.2f}T 20d量比={ratio_20d:.2f} 洁净4板={len(clean_codes)}只({','.join(clean_codes[:4])})",
            }
        reason = cb_reason if cb_paused else ("宏观门禁OFF" if not macro_ok else "无洁净4板候选")
        return {
            "light": "GREEN_EMPTY",
            "label": f"绿灯无候选({reason})",
            "base_date": last_dt,
            "mkt_amt_t1_t": round(mkt_t, 3),
            "mkt_amt_ratio_20d": round(ratio_20d, 3),
            "clean_pool_count": len(clean_codes),
            "clean_codes": clean_codes,
            "detail": f"T-1额={mkt_t:.2f}T 20d量比={ratio_20d:.2f} 洁净4板={len(clean_codes)}只 ({reason})",
        }
    except Exception as exc:
        print(f"[WARN duli_4b] compute_d4b_tail_traffic_light 异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {
            "light": "GREEN_EMPTY",
            "label": "绿灯无候选(数据异常兜底)",
            "base_date": asof_date or "",
            "clean_pool_count": 0,
            "clean_codes": [],
            "detail": f"err:{type(exc).__name__}",
        }


def compute_d4b_morning_candidates(
    asof_date: str | None = None,
    today_str: str | None = None,
    sell_plan_path: Path = TOMORROW_SELL_PLAN_JSON,
    snapshot_path: Path = SNAPSHOT_JSON,
) -> dict[str, Any]:
    """Compute 09:25 self-contained QMT V25.5 TAIL_D4B_CANDS [(qcode, prev_close, real_free_mcap_yi)] & park-swap flag (fail-closed)."""
    td = (today_str or datetime.date.today().isoformat())[:10]
    empty_ret: dict[str, Any] = {
        "tail_d4b_cands": [],
        "tail_d4b_real_turn_min": REAL_TURN_MIN_PCT,
        "tail_d4b_park_swap": False,
        "macro_gate_ok": False,
        "cb_paused": False,
        "park_swap_reason": "NO_CANDS",
        "base_date": asof_date or "",
    }
    try:
        last_dt, pool = load_prev_4b_pool(asof_date)
        empty_ret["base_date"] = last_dt
        am = eng.compute_mkt_amt_t1(last_dt)
        mkt_t = float(am.get("mkt_amt_t") or 0.0)
        ratio_20d = float(am.get("mkt_amt_ratio_20d") or 1.0)
        sweet_ok = bool(SWEET_AMT_MIN_T <= mkt_t <= SWEET_AMT_MAX_T)
        macro_ok = bool(am.get("duli4b_gate_ok", sweet_ok and ratio_20d <= RATIO_20D_MAX))
        empty_ret["macro_gate_ok"] = macro_ok
        cb_paused = False
        if DULI4B_CB_STATE_PATH.exists():
            cb_obj = json.loads(DULI4B_CB_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(cb_obj, dict):
                consec = int(cb_obj.get("consec_losses") or 0)
                last_ret = float(cb_obj.get("last_ret_pct") or 0.0)
                if cb_obj.get("paused") or consec >= 2 or last_ret <= -10.0:
                    cb_paused = True
        empty_ret["cb_paused"] = cb_paused
        if (not macro_ok) or cb_paused or pool.empty:
            empty_ret["park_swap_reason"] = "CB_PAUSED" if cb_paused else ("MACRO_OFF" if not macro_ok else "EMPTY_POOL")
            return empty_ret

        codes = pool["code6"].astype(str).tolist()
        cal_4b = eng.get_sfc_calendar()
        bd_4b = cal_4b[cal_4b.index(last_dt) + 1] if (last_dt in cal_4b and cal_4b.index(last_dt) + 1 < len(cal_4b)) else td
        zdjk_map = eng.load_zdjk_pit(last_dt, bd_4b)
        reg_map = eng.load_reg_pit(last_dt)
        abn_map = eng.compute_abn_spaces_batch(codes, last_dt)
        tox_map = _query_duli4b_tox_90d(codes, last_dt)
        cands: list[list[Any]] = []
        for r in pool.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            if c6 in zdjk_map:
                continue
            if int(r.reg_letter_10d or 0) > 0 or int((reg_map.get(c6) or {}).get("reg_letter_10d", 0)) > 0:
                continue
            if tox_map.get(c6) or (c6 not in abn_map):
                continue
            abn_c = abn_map.get(c6) or {}
            sp10 = abn_c.get("space_10d100")
            sp30 = abn_c.get("space_30d200")
            if abn_c.get("veto_a3") or (sp10 is not None and float(sp10) <= 0.0):
                continue
            if abn_c.get("veto_a4") or (sp30 is not None and float(sp30) <= eng.A4_SPACE30_VETO_LE_PCT):
                continue
            pre_c = round(float(r.close or 0.0), 2)
            fmv = float(r.float_mv_yi or 0.0)
            lock10_pit = _get_pit_top10_lock_pct(c6, last_dt)
            rff_parq = float(r.real_free_mcap_yi or 0.0) if pd.notna(r.real_free_mcap_yi) else 0.0
            if rff_parq > 0.0:
                rff = round(rff_parq, 2)
            elif fmv > 0.0 and lock10_pit is not None:
                rff = round(fmv * (1.0 - lock10_pit / 100.0), 2)
            else:
                rff = 0.0
            if pre_c <= 0.0 or rff <= 0.0:
                continue
            cands.append([_common_to_qmt_code(c6), pre_c, rff])

        empty_ret["tail_d4b_cands"] = cands
        if not cands:
            empty_ret["park_swap_reason"] = "NO_CLEAN_CANDS"
            return empty_ret
        park_ok, _park_info, park_rsn = check_manual_park_swap_candidate(
            today_str=td,
            require_today_snapshot=False,
            snapshot_path=snapshot_path,
            sell_plan_path=sell_plan_path,
        )
        empty_ret["tail_d4b_park_swap"] = bool(park_ok)
        empty_ret["park_swap_reason"] = park_rsn
        return empty_ret
    except Exception as exc:
        print(f"[WARN duli_4b] compute_d4b_morning_candidates 异常(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        empty_ret["park_swap_reason"] = f"EXC:{type(exc).__name__}"
        return empty_ret


def check_manual_park_swap_candidate(
    today_str: str | None = None,
    require_today_snapshot: bool = False,
    snapshot_path: Path = SNAPSHOT_JSON,
    sell_plan_path: Path = TOMORROW_SELL_PLAN_JSON,
    snap_override: dict[str, Any] | None = None,
    plan_override: dict[str, Any] | None = None,
    quotes_override: dict[str, dict[str, Any]] | None = None,
    prev_ret_override: float | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Fail-closed gate for Phase 3 14:54 manual_astock2_park -> s_duli_4b swap (blocks T+0, PrevZT, halted/DT, non-park)."""
    td = (today_str or datetime.date.today().isoformat())[:10]
    try:
        if isinstance(plan_override, dict):
            plan_obj = plan_override
        else:
            if not sell_plan_path.exists():
                return False, None, "NO_SELL_PLAN"
            plan_obj = json.loads(sell_plan_path.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(plan_obj, dict):
            return False, None, "BAD_SELL_PLAN"
        pl_dt = str(plan_obj.get("plan_date") or plan_obj.get("trade_date") or plan_obj.get("sell_date") or plan_obj.get("target_date") or "").strip()[:10]
        if pl_dt != td:
            return False, None, f"PLAN_DATE_MISMATCH:{pl_dt}!={td}"
        src = plan_obj.get("sell") if isinstance(plan_obj.get("sell"), dict) else plan_obj
        plan_meta = plan_obj.get("sell_meta") if isinstance(plan_obj.get("sell_meta"), dict) else {}
        strat_s = str(src.get("strategy") or plan_obj.get("strategy") or plan_meta.get("strategy") or "").strip()
        if not _common_is_manual_park_plan(plan_obj, src, plan_meta):
            return False, None, f"NOT_MANUAL_PARK:{strat_s}"
        raw_sc = str(src.get("SELL_CODE") or plan_obj.get("SELL_CODE") or "").strip().upper()
        c6 = raw_sc.split(".")[0].zfill(6) if raw_sc and raw_sc.split(".")[0].isdigit() else ""
        if not c6:
            return False, None, "EMPTY_PARK_CODE"
        qcode = _common_to_qmt_code(raw_sc)
        buy_dt = str(src.get("buy_date") or plan_obj.get("buy_date") or "").strip()[:10]
        if buy_dt and buy_dt >= td:
            return False, None, f"T0_BUY_DATE_TODAY:{buy_dt}"

        if isinstance(snap_override, dict):
            snap = snap_override
        else:
            if not snapshot_path.exists():
                return False, None, "NO_SNAPSHOT"
            raw_sn = snapshot_path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
            snap, _ = json.JSONDecoder().raw_decode(raw_sn)
        if (not isinstance(snap, dict)) or (snap.get("broker_online") is not True):
            return False, None, "BROKER_OFFLINE"
        snap_acct = str(snap.get("account_id") or "").strip()
        if snap_acct and snap_acct != DEFAULT_ACCOUNT_ID:
            return False, None, f"ACCOUNT_MISMATCH:{snap_acct}"
        snap_upd = str(snap.get("updated_at") or "").strip()
        snap_dt = str(snap.get("date") or snap_upd or "").strip()[:10]
        snap_hhmm = snap_upd[11:16] if len(snap_upd) >= 16 else ""
        if require_today_snapshot:
            if snap_dt != td:
                return False, None, f"STALE_SNAPSHOT:{snap_dt}"
            if snap_hhmm < "14:50":
                return False, None, f"PRE_TAIL_SNAPSHOT:{snap_hhmm}"

        active_ords = [
            o for o in (snap.get("orders") or [])
            if isinstance(o, dict) and int(o.get("status", -1) if o.get("status") is not None else -1) in (48, 49, 50, 51, 52, 55, 255)
        ]
        if active_ords:
            return False, None, f"HAS_ACTIVE_ORDS:{len(active_ords)}"
        if require_today_snapshot:
            def _is_buy_r(rec: dict) -> bool:
                op = rec.get("op_type", rec.get("offset_flag", rec.get("side")))
                rmk = str(rec.get("remark") or rec.get("tag") or "")
                return (op in (23, 48, "BUY", "buy")) or ("V23_SEMI_AUTO_B" in rmk)
            b_ords = [
                o for o in (snap.get("orders") or [])
                if isinstance(o, dict) and _is_buy_r(o) and (
                    int(o.get("traded_vol", o.get("traded_volume", 0)) or 0) > 0
                    or int(o.get("status", -1) if o.get("status") is not None else -1) in (48, 49, 50, 51, 52, 53, 55, 56, 255)
                )
            ]
            b_deals = [
                d for d in (snap.get("deals") or [])
                if isinstance(d, dict) and _is_buy_r(d) and int(d.get("volume", d.get("traded_vol", 1)) or 0) > 0
            ]
            if b_ords or b_deals:
                return False, None, "HAS_MORNING_BUY"

        lot_pos = [
            p for p in (snap.get("positions") or [])
            if isinstance(p, dict) and int(p.get("volume", 0) or 0) >= 100
        ]
        matched = None
        for p in lot_pos:
            pc6 = str(p.get("code") or "").strip().split(".")[0].zfill(6)
            if pc6 == c6:
                matched = p
            else:
                return False, None, f"OTHER_POS_HELD:{pc6}"
        if matched is None:
            return False, None, f"PARK_POS_NOT_HELD:{c6}"
        can_use = int(matched.get("can_use", 0) or 0)
        if can_use <= 0:
            return False, None, f"T0_CAN_USE_ZERO:{c6}"

        is_20 = c6.startswith(("300", "301", "688", "689"))
        zt_th = _common_prev_zt_threshold(c6)
        if prev_ret_override is not None:
            pr_val = float(prev_ret_override)
        elif src.get("prev_ret") is not None or plan_obj.get("prev_ret") is not None:
            pr_val = float(src.get("prev_ret") if src.get("prev_ret") is not None else plan_obj.get("prev_ret"))
        else:
            pr_lu = _lookup_prev_ret_sfc(c6, td)
            if pr_lu is None:
                return False, None, f"PREV_RET_MISSING_FAIL_CLOSED:{c6}"
            pr_val = float(pr_lu)
        if pr_val >= zt_th:
            return False, None, f"PREV_ZT_PROTECTED:{c6}:{pr_val*100:+.2f}%"

        q_map = quotes_override if isinstance(quotes_override, dict) else _fetch_tencent_quotes([c6])
        qk = q_map.get(c6) if isinstance(q_map, dict) else None
        if not isinstance(qk, dict):
            return False, None, f"PARK_NO_QUOTE:{c6}"
        p_now = float(qk.get("price") or 0.0)
        p_open = float(qk.get("open") or 0.0)
        p_pre = float(qk.get("prev_close") or src.get("SELL_PRE_CLOSE") or 0.0)
        if p_now <= 0.0 or p_open <= 0.0 or p_pre <= 0.0:
            return False, None, f"PARK_SUSPENDED:{c6}"
        import math
        lim_r = 0.20 if is_20 else 0.10
        dt_px = round(math.floor(p_pre * (1.0 - lim_r) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        zt_px = round(math.floor(p_pre * (1.0 + lim_r) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        bid1_v = int(qk.get("bid1_vol", 1) or 0)
        if p_now <= dt_px + 0.005 and bid1_v <= 0:
            return False, None, f"PARK_SEALED_DT:{c6}"
        if p_now <= dt_px + 0.005 and ("bid1_vol" not in qk):
            return False, None, f"PARK_AT_DT:{c6}"

        return True, {
            "code6": c6,
            "qcode": qcode,
            "volume": int(matched.get("volume") or 0),
            "can_use": can_use,
            "pre_close": round(p_pre, 2),
            "zt_px": zt_px,
            "now_px": round(p_now, 2),
            "prev_ret": round(pr_val, 5),
            "buy_date": buy_dt,
            "strategy": strat_s or "manual_astock2_park",
        }, "ELIGIBLE_MANUAL_PARK_SWAP"
    except Exception as exc:
        print(f"[WARN duli_4b] check_manual_park_swap_candidate 异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False, None, f"EXC:{type(exc).__name__}"


def scan_live(asof_date: str | None = None, allow_swap_manual_park: bool = True) -> dict[str, Any]:
    """Fetch live quotes for yesterday's strictly 4-board pool and apply S6.0 V1.1 14:55 rules."""
    last_dt, pool = load_prev_4b_pool(asof_date)
    empty_ok, n_pos, avail = check_account_empty()
    park_swap_ok, park_swap_info, park_swap_reason = (False, None, "ACCOUNT_EMPTY_NO_SWAP_NEEDED")
    if (not empty_ok) and allow_swap_manual_park:
        park_swap_ok, park_swap_info, park_swap_reason = check_manual_park_swap_candidate(require_today_snapshot=False)
    elif not allow_swap_manual_park:
        park_swap_reason = "SWAP_MANUAL_PARK_DISABLED"
    codes = pool["code6"].astype(str).tolist()
    quotes: dict[str, dict[str, Any]] = {}
    if codes:
        try:
            quotes = _fetch_tencent_quotes(codes)
        except Exception as exc:
            print(f"[WARN duli_4b] _fetch_tencent_quotes 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
            quotes = {}

    zdjk_map: dict[str, dict[str, Any]] = {}
    reg_map: dict[str, dict[str, int]] = {}
    abn_map: dict[str, dict[str, Any]] = {}
    tox_map: dict[str, list[str]] = {}
    gate_errors: list[str] = []
    if codes:
        try:
            cal_4b = eng.get_sfc_calendar()
            if last_dt in cal_4b and cal_4b.index(last_dt) + 1 < len(cal_4b):
                bd_4b = cal_4b[cal_4b.index(last_dt) + 1]
            else:
                bd_4b = datetime.date.today().isoformat()
            zdjk_map = eng.load_zdjk_pit(last_dt, bd_4b)
        except Exception as exc:
            gate_errors.append(f"A1_zdjk校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] load_zdjk_pit({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            reg_map = eng.load_reg_pit(last_dt)
        except Exception as exc:
            gate_errors.append(f"A2_reg校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] load_reg_pit({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            abn_map = eng.compute_abn_spaces_batch(codes, last_dt)
        except Exception as exc:
            gate_errors.append(f"A3_A4异动校验异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] compute_abn_spaces_batch({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            tox_map = _query_duli4b_tox_90d(codes, last_dt)
        except Exception as exc:
            gate_errors.append(f"毒丸公告查询异常(fail-closed):{type(exc).__name__}")
            print(f"[ERROR duli_4b] _query_duli4b_tox_90d({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)

    items: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for r in pool.itertuples():
        c6 = str(r.code6).zfill(6)
        q = quotes.get(c6) or {}
        px = float(q.get("price") or 0.0)
        op = float(q.get("open") or 0.0)
        hi = float(q.get("high") or px or 0.0)
        pre = float(q.get("prev_close") or r.close or 0.0)
        amt_raw = float(q.get("turnover") or q.get("amount") or 0.0)
        amt_yi = amt_raw / 1e8 if amt_raw > 1e5 else amt_raw
        o_pct = (op / pre - 1.0) * 100.0 if (pre > 0 and op > 0) else 0.0
        h_pct = (hi / pre - 1.0) * 100.0 if (pre > 0 and hi > 0) else 0.0
        now_pct = (px / pre - 1.0) * 100.0 if (pre > 0 and px > 0) else 0.0

        fmv = float(r.float_mv_yi or 0.0)
        lock10_pit = _get_pit_top10_lock_pct(c6, last_dt)
        rff_parq = float(r.real_free_mcap_yi or 0.0) if pd.notna(r.real_free_mcap_yi) else 0.0
        if rff_parq > 0.0:
            rff = rff_parq
            lock10 = lock10_pit if lock10_pit is not None else (round(max(0.0, (1.0 - rff / fmv) * 100.0), 2) if fmv > 0 else 0.0)
        elif fmv > 0.0 and lock10_pit is not None:
            lock10 = lock10_pit
            rff = round(fmv * (1.0 - lock10 / 100.0), 2)
        else:
            lock10 = 0.0
            rff = 0.0
        rturn = (amt_yi / rff * 100.0) if rff > 0 else 0.0
        nturn = float(q.get("turnover_rate") or 0.0) or ((amt_yi / fmv * 100.0) if fmv > 0 else 0.0)

        reg_c = reg_map.get(c6) or {}
        reg_let = max(int(getattr(r, "reg_letter_10d", 0) or 0), int(reg_c.get("reg_letter_10d", 0) or 0))
        abn_c = abn_map.get(c6) or {}
        sp10 = abn_c.get("space_10d100")
        sp30 = abn_c.get("space_30d200")
        tox_hits = tox_map.get(c6) or []

        q_dt = str(q.get("q_dt") or "")
        q_hhmm = str(q.get("q_hhmm") or "")
        reasons: list[str] = []
        if gate_errors:
            reasons.extend(gate_errors)
        if c6 in zdjk_map:
            z = zdjk_map[c6]
            reasons.append(f"A1_zdjk({z['start_date']}..{z['end_date']})")
        if reg_let > 0:
            reasons.append(f"A2_reg_letter_10d={reg_let}")
        if (not gate_errors) and (c6 not in abn_map):
            reasons.append(f"A3_A4异动数据缺失({c6},fail-closed)")
        if abn_c.get("veto_a3") or (sp10 is not None and float(sp10) <= 0.0):
            reasons.append(f"A3_space10={float(sp10 or 0.0):.2f}%<=0")
        if abn_c.get("veto_a4") or (sp30 is not None and float(sp30) <= eng.A4_SPACE30_VETO_LE_PCT):
            reasons.append(f"A4_space30={float(sp30 or 0.0):.2f}%<=18")
        if tox_hits:
            reasons.append(f"毒丸({tox_hits[-1]})")

        if px <= 0 or op <= 0:
            reasons.append("无有效实时报价或今开<=0")
        elif not (q_dt > last_dt and len(q_hhmm) == 4 and q_hhmm.isdigit() and q_hhmm >= "0930"):
            reasons.append(f"行情未刷新(q_dt={q_dt or '?'} {q_hhmm or '?'}<=基准{last_dt}/0930)")
        else:
            if not (RET_MIN_PCT < now_pct < RET_MAX_PCT):
                reasons.append(f"现涨跌幅{now_pct:+.2f}%不在(-9.5%,0%)")
            if o_pct >= OPEN_MAX_PCT:
                reasons.append(f"高开{o_pct:+.2f}%>=+5%")
            if h_pct >= HIGH_MAX_PCT:
                reasons.append(f"冲5板失败(最高{h_pct:+.2f}%>=+9.5%)")
            if rturn < REAL_TURN_MIN_PCT:
                reasons.append(f"真实换手{rturn:.1f}%<40%")

        rec = {
            "code": c6, "name": str(r.name), "prev_streak": int(r.streak),
            "exch": "SH" if c6.startswith("60") else "SZ",
            "q_dt": q_dt, "q_hhmm": q_hhmm,
            "prev_close": round(pre, 2),
            "reg_letter_10d": reg_let,
            "space_10d100": sp10, "space_30d200": sp30,
            "tox_hits": tox_hits,
            "open_pct": round(o_pct, 2), "high_pct": round(h_pct, 2),
            "now_px": round(px, 2), "now_pct": round(now_pct, 2),
            "amt_yi": round(amt_yi, 2), "real_turn_pct": round(rturn, 1),
            "nom_turn_pct": round(nturn, 1), "lock_top10_pct": round(lock10, 2), "real_free_yi": round(rff, 1),
            "pass": len(reasons) == 0, "reasons": reasons,
        }
        items.append(rec)
        if rec["pass"]:
            hits.append(rec)

    hits.sort(key=lambda x: x["real_turn_pct"], reverse=True)
    mkt_t, ratio_20d, sweet_zone_ok, overheat_ge20t, macro_gate_ok = None, None, False, False, False
    try:
        am = eng.compute_mkt_amt_t1(last_dt)
        mkt_t = float(am.get("mkt_amt_t") or 0.0)
        ratio_20d = float(am.get("mkt_amt_ratio_20d") or 1.0)
        sweet_zone_ok = bool(SWEET_AMT_MIN_T <= mkt_t <= SWEET_AMT_MAX_T)
        overheat_ge20t = bool(am.get("duli4b_overheat_ge20t", mkt_t >= 2.0))
        macro_gate_ok = bool(am.get("duli4b_gate_ok", sweet_zone_ok and ratio_20d <= RATIO_20D_MAX))
    except Exception as exc:
        print(f"[WARN duli_4b] compute_mkt_amt_t1({last_dt}) 失败(fail-closed): {type(exc).__name__}: {exc}", file=sys.stderr)
    cb_paused, cb_reason = False, ""
    if DULI4B_CB_STATE_PATH.exists():
        try:
            cb_obj = json.loads(DULI4B_CB_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(cb_obj, dict):
                consec = int(cb_obj.get("consec_losses") or 0)
                last_ret = float(cb_obj.get("last_ret_pct") or 0.0)
                if cb_obj.get("paused") or consec >= 2 or last_ret <= -10.0:
                    cb_paused = True
                    cb_reason = f"CB停机(consec={consec},last={last_ret:+.2f}%)"
        except Exception as cb_exc:
            cb_paused, cb_reason = True, f"CB文件损坏(fail-closed:{type(cb_exc).__name__})"
    switch_state = "ON" if (macro_gate_ok and not cb_paused) else (f"OFF_CB:{cb_reason}" if cb_paused else "OFF_MACRO_GATE")
    return {
        "strategy": "s_duli_4b", "version": "S6.0(V25.1)",
        "effective_period": "2026年10月起有效（主仓第2层末尾p=15.0，[1.30T,1.85T]且20日量比<=1.15，14:55空仓自动买+次日09:25让路/13:45未封卖）",
        "base_date": last_dt, "mkt_amt_t1_t": mkt_t, "mkt_amt_ratio_20d": ratio_20d,
        "sweet_zone": "[1.30T, 1.85T] & ratio20<=1.15", "sweet_zone_ok": sweet_zone_ok,
        "macro_gate_ok": macro_gate_ok, "overheat_ge20t": overheat_ge20t,
        "cb_paused": cb_paused, "cb_reason": cb_reason,
        "account_empty": empty_ok, "live_positions": n_pos, "available_cash": round(avail, 2),
        "allow_swap_manual_park": bool(allow_swap_manual_park),
        "manual_park_swap_ok": bool(park_swap_ok),
        "manual_park_swap": park_swap_info,
        "manual_park_swap_reason": park_swap_reason,
        "switch_state": switch_state, "pool_count": len(items), "hit_count": len(hits),
        "top_pick": hits[0] if (hits and switch_state == "ON") else None, "raw_hits": hits, "items": items,
    }


def _has_nonempty_sell(sell_obj: Any) -> bool:
    if not isinstance(sell_obj, dict):
        return False
    return bool(str(sell_obj.get("SELL_CODE") or "").strip()) or bool(
        [x for x in (sell_obj.get("SELL_BASKET") or []) if str(x or "").strip()]
    )


def _extract_morning_sell_archive(out_path: Path, trade_date: str) -> dict[str, Any] | None:
    if not out_path.exists():
        return None
    try:
        raw = out_path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return None
        prev, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(prev, dict):
            return None
        if str(prev.get("trade_date") or "").strip()[:10] != trade_date[:10]:
            return None
        prev_sell = prev.get("sell")
        if _has_nonempty_sell(prev_sell):
            return {
                "signal_id": str(prev.get("signal_id") or "").strip(),
                "sell": prev_sell,
                "sell_meta": prev.get("sell_meta") if isinstance(prev.get("sell_meta"), dict) else {},
            }
        prev_arch = prev.get("archived_morning_sell")
        if isinstance(prev_arch, dict) and _has_nonempty_sell(prev_arch.get("sell")):
            return prev_arch
    except Exception as exc:
        print(f"[WARN duli_4b] 读取已有信号 {out_path} 归档早盘卖单失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return None


def build_tail_signal_payload(
    res: dict[str, Any],
    trade_date: str | None = None,
    gen_cst: str | None = None,
    archived_morning_sell: dict[str, Any] | None = None,
    allow_swap_manual_park: bool = True,
) -> dict[str, Any] | None:
    """Build v25_daily_order_signal_v1 TAIL_DIRECT payload for QMT V25.1/V25.3 hot-reload (fail-closed)."""
    is_empty = bool(res.get("account_empty"))
    park_info = res.get("manual_park_swap") if (allow_swap_manual_park and res.get("manual_park_swap_ok") and isinstance(res.get("manual_park_swap"), dict)) else None
    is_park_swap = (not is_empty) and (park_info is not None)
    if res.get("switch_state") != "ON" or ((not is_empty) and (not is_park_swap)) or (not res.get("top_pick")):
        return None
    pick = res["top_pick"]
    c6 = str(pick["code"]).zfill(6)
    if is_park_swap and str(park_info.get("code6") or "").zfill(6) == c6:
        return None
    exch = "SH" if c6.startswith("6") else "SZ"
    qcode = f"{c6}.{exch}"
    now_px = float(pick.get("now_px") or 0.0)
    if now_px <= 0.0:
        return None
    pre_c = round(float(pick.get("prev_close") or 0.0), 2)
    if pre_c <= 0.0:
        pre_c = round(now_px / (1.0 + float(pick.get("now_pct") or 0.0) / 100.0), 2)
    import math
    zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else round(now_px * 1.10, 2)
    td = (trade_date or str(pick.get("q_dt") or "") or datetime.date.today().isoformat())[:10]
    sig_dt = str(res.get("base_date") or "").strip()[:10]
    if not sig_dt:
        _prev = prev_cn_trading_day(datetime.date.fromisoformat(td))
        sig_dt = _prev.isoformat() if hasattr(_prev, "isoformat") else str(_prev)[:10]
    gcst = gen_cst or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sig_id = f"{td.replace('-', '')}_1455_duli4b_{'swap_' if is_park_swap else ''}{c6}"
    sell_block: dict[str, Any] = {}
    if is_park_swap:
        sell_block = {
            "SELL_CODE": str(park_info["qcode"]),
            "SELL_STRATEGY": "s_5ban",
            "SELL_PRE_CLOSE": round(float(park_info.get("pre_close") or 0.0), 2),
            "SELL_ZT_PX": round(float(park_info.get("zt_px") or 0.0), 2),
            "SELL_0925_CUT_BELOW": 0.0,
            "SELL_0925_TP_ABOVE": 0.0,
            "SELL_PRE_LIMIT_TP_PX": 0.0,
            "SELL_1455_MODE": "FORCE_1454_SWAP",
            "SELL_GUARD_START_HHMM": 0,
            "SELL_OPEN_DELAY_SEC": 0,
            "SELL_OPEN_INIT_LEVEL": "bid2",
            "SELL_CHASE_STEP_SEC": 6,
            "SELL_HARD_FLOOR_SEC": 12,
            "SELL_LINKED_BO_WARN_PCT": -1.0,
        }
    payload: dict[str, Any] = {
        "schema": "v25_daily_order_signal_v1",
        "source_version": "V23.2_Full",
        "system_version": "V25.0",
        "display_version": "S6.0",
        "account_id": DEFAULT_ACCOUNT_ID,
        "trade_date": td,
        "sig_date": sig_dt,
        "generated_at_cst": gcst,
        "signal_id": sig_id,
        "buy": {
            "BUY_MODE": "TAIL_DIRECT",
            "BUY_STRATEGY": "s_duli_4b",
            "BUY_CODE": qcode,
            "BUY_OPEN_REF_PX": round(now_px, 2),
            "BUY_LIMIT_PX": zt_px,
            "BUY_TRIGGER_PX": 0.0,
            "BUY_OPEN_MAX_CHASE_PCT": 1.5,
            "BUY_OPEN_PRE_BURY": False,
            "BUY_SWAP_INCREMENTAL": bool(is_park_swap),
            "BUY_BREAKOUT_CHASE_ONCE": False,
            "BUY_CANCEL_HHMM": 1500,
            "BUY_CASH_RATIO": 0.995,
            "BUY_MIN_CASH": 5000.0,
            "BUY_MAX_CASH": 0.0,
            "BUY_FIXED_SHARES": 0,
            "BUY_BASKET": [],
            "BUY_BASKET_REF": {},
            "BUY_BASKET_MAX_CHASE_PCT": 1.5,
        },
        "sell": sell_block,
        "meta": {
            "strategy": "s_duli_4b",
            "name": pick.get("name", ""),
            "real_turn_pct": pick.get("real_turn_pct"),
            "now_pct": pick.get("now_pct"),
            "mkt_amt_t1_t": res.get("mkt_amt_t1_t"),
            "mkt_amt_ratio_20d": res.get("mkt_amt_ratio_20d"),
            "swap_mode": "FORCE_1454_SWAP_MANUAL_PARK" if is_park_swap else "EMPTY_ACCOUNT_DIRECT",
            "swap_out_code": str(park_info["qcode"]) if is_park_swap else "",
            "exit_tree": "T+1 09:25 plan_A无条件让路 / 13:45未封涨停自动清仓(CLOSE_1345_NOT_ZT)",
        },
    }
    if isinstance(archived_morning_sell, dict) and _has_nonempty_sell(archived_morning_sell.get("sell")):
        payload["archived_morning_sell"] = archived_morning_sell
    return payload


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    _common_atomic_write_json(path, obj)


def emit_tail_signal(
    res: dict[str, Any],
    out_path: Path,
    dry_run: bool = True,
    force_time: bool = False,
    allow_swap_manual_park: bool = True,
) -> tuple[bool, str]:
    """Validate strict freshness/empty-or-park-swap/time gates & emit TAIL_DIRECT JSON atomically."""
    now_dt = datetime.datetime.now()
    today_str = now_dt.strftime("%Y-%m-%d")
    hhmmss = int(now_dt.strftime("%H%M%S"))
    if (not force_time) and (hhmmss < 145400 or hhmmss > 145930):
        return False, f"非14:54-14:59:30尾盘发单窗(当前{hhmmss:06d}), 拒绝写入"
    pick = res.get("top_pick")
    can_park_sw = bool(allow_swap_manual_park and res.get("manual_park_swap_ok") and isinstance(res.get("manual_park_swap"), dict))
    if res.get("switch_state") != "ON" or ((not res.get("account_empty")) and (not can_park_sw)) or (not pick):
        return False, f"未满足发单条件(switch={res.get('switch_state')}, empty={res.get('account_empty')}, park_swap={can_park_sw}, hit={res.get('hit_count')})"
    res_emit = dict(res)
    if not force_time:
        if not is_cn_trading_day(today_str):
            return False, f"非A股交易日({today_str}), 拒绝写入"
        emp_live, _, _ = check_account_empty(today_str=today_str, require_today_snapshot=True)
        if not emp_live:
            if not allow_swap_manual_park:
                return False, f"发单前严格空仓/当日快照/早盘单复核未通过(today={today_str}), 拒绝写入"
            sw_ok_l, sw_info_l, sw_rsn_l = check_manual_park_swap_candidate(today_str=today_str, require_today_snapshot=True)
            if not sw_ok_l:
                return False, f"发单前空仓及停泊仓14:54换仓复核均未通过({sw_rsn_l}), 拒绝写入"
            res_emit["account_empty"] = False
            res_emit["manual_park_swap_ok"] = True
            res_emit["manual_park_swap"] = sw_info_l
        if str(pick.get("q_dt") or "")[:10] != today_str:
            return False, f"行情日期不匹配(q_dt={pick.get('q_dt')} != {today_str}), 拒绝写入"
        if str(pick.get("q_hhmm") or "") < "1450":
            return False, f"行情非尾盘刷新(q_hhmm={pick.get('q_hhmm')}<1450), 拒绝写入"
        b_dt = str(res.get("base_date") or "")[:10]
        expected_prev_td = prev_cn_trading_day(today_str)
        if (not b_dt) or b_dt >= today_str or b_dt != expected_prev_td:
            return False, f"基准日异常或SFC_PQ过期(base_date={b_dt} != prev_cn_trading_day={expected_prev_td}), 拒绝写入"
        cal_chk = [d for d in eng.get_sfc_calendar() if d < today_str]
        if cal_chk and b_dt != cal_chk[-1]:
            return False, f"基准日非最新SFC交易日(base_date={b_dt} != {cal_chk[-1]}), 拒绝写入"
        day_gap = (datetime.date.fromisoformat(today_str) - datetime.date.fromisoformat(b_dt)).days
        if day_gap > 12:
            return False, f"基准日过于陈旧(base_date={b_dt}, gap={day_gap}天), 拒绝写入"
    payload = build_tail_signal_payload(
        res_emit,
        trade_date=today_str if (not force_time) else None,
        gen_cst=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        allow_swap_manual_park=allow_swap_manual_park,
    )
    if payload is None:
        return False, "build_tail_signal_payload 返回 None"
    archived_sell = _extract_morning_sell_archive(out_path, payload["trade_date"])
    if archived_sell:
        payload["archived_morning_sell"] = archived_sell
    _atomic_write_json(out_path, payload)
    if not dry_run:
        c6 = str(pick["code"]).zfill(6)
        _atomic_write_json(DULI4B_ACTIVE_POS_PATH, {
            "updated_at": payload["generated_at_cst"],
            "positions": [{
                "code6": c6,
                "code": payload["buy"]["BUY_CODE"],
                "name": pick.get("name", ""),
                "strategy": "s_duli_4b",
                "buy_date": payload["trade_date"],
                "signal_id": payload["signal_id"],
            }],
        })
    return True, f"已原子写入 {out_path} (signal_id={payload['signal_id']} {payload['buy']['BUY_CODE']} ref={payload['buy']['BUY_OPEN_REF_PX']})"


def main() -> None:
    ap = argparse.ArgumentParser(description="独立四板 S6.0 14:55尾盘扫描与自动发单器")
    ap.add_argument("--live", action="store_true", help="拉取实时盘口核验")
    ap.add_argument("--asof", default=None, help="指定前日基准日 YYYY-MM-DD")
    ap.add_argument("--json", action="store_true", help="输出JSON")
    ap.add_argument("--emit-json", action="store_true", help="命中且空仓时原子写入生产 daily_order_signal.json")
    ap.add_argument("--dry-run-emit", action="store_true", help="命中且空仓时写入测试 daily_order_signal_test.json")
    ap.add_argument("--out", default=None, help="自定义输出JSON路径")
    ap.add_argument("--force-time", action="store_true", help="测试跳过14:54-14:59发单窗检查")
    ap.add_argument(
        "--allow-swap-manual-park",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="允许14:54对T+1可卖且非昨涨停的manual_astock2_park停泊仓发射FORCE_1454_SWAP联动换仓(默认True)",
    )
    args = ap.parse_args()

    res = scan_live(args.asof, allow_swap_manual_park=args.allow_swap_manual_park)
    if args.emit_json or args.dry_run_emit:
        out_p = Path(args.out) if args.out else (PROD_SIGNAL_PATH if args.emit_json else TEST_SIGNAL_PATH)
        ok_em, msg_em = emit_tail_signal(
            res,
            out_p,
            dry_run=(not args.emit_json),
            force_time=args.force_time,
            allow_swap_manual_park=args.allow_swap_manual_park,
        )
        res["emit_ok"] = ok_em
        res["emit_msg"] = msg_em
        if not args.json:
            print(f"[EMIT_TAIL] ok={ok_em} | {msg_em}")
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    if res.get("mkt_amt_t1_t") is not None:
        mt = res["mkt_amt_t1_t"]
        r20 = res.get("mkt_amt_ratio_20d")
        r20_s = f" 20d量比={r20:.2f}" if r20 is not None else ""
        if res.get("overheat_ge20t"):
            ov_s = f" | [>=2.0T过热休眠: T-1={mt:.2f}T{r20_s}]"
        elif res.get("macro_gate_ok"):
            ov_s = f" | T-1成交={mt:.2f}T{r20_s}(开关ON)"
        else:
            ov_s = f" | T-1成交={mt:.2f}T{r20_s}(非[1.30T,1.85T]&<=1.15开关OFF)"
    else:
        ov_s = ""
    print(f"=== 独立四板 {res.get('version','S6.0(V25.1)')} [{res.get('effective_period','')}] (基准={res['base_date']}{ov_s} | 开关={res['switch_state']} | 账户空仓={res['account_empty']} 持仓={res['live_positions']}) ===")
    if not res["items"]:
        print("昨日无严格 4 连板主板非ST候选。")
        return
    for x in res["items"]:
        st = "PASS" if x["pass"] else "SKIP(" + ", ".join(x["reasons"]) + ")"
        print(f"  {x['code']}({x['exch']}) {x['name']:<5s} 4B | 开={x['open_pct']:+5.2f}% 高={x['high_pct']:+5.2f}% 现={x['now_px']:.2f}({x['now_pct']:+5.2f}%) | 额={x['amt_yi']:5.2f}亿 前10锁={x['lock_top10_pct']:.1f}% 真流={x['real_free_yi']:.1f}亿 真换={x['real_turn_pct']:5.1f}% | {st}")
    if res["top_pick"] and res["account_empty"]:
        p = res["top_pick"]
        print(f"--> [14:55 命中主选] {p['code']} {p['name']} (真换={p['real_turn_pct']:.1f}%, 现={p['now_px']:.2f} / {p['now_pct']:+.2f}%)")
    elif res.get("raw_hits") and res["switch_state"] != "ON":
        print(f"--> [开关休眠跳过] switch={res['switch_state']}，有 {len(res['raw_hits'])} 只技术命中但宏观/CB开关关闭。")
    elif res["top_pick"]:
        print(f"--> [命中但跳过] 账户已有 {res['live_positions']} 只在持策略仓位，不抢槽。")
    else:
        print("--> [无命中] 当前无同时满足四条件的纯4板标的（须等到 14:55 最终确认）。")


if __name__ == "__main__":
    main()

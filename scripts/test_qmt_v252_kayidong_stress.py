#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""test_qmt_v252_kayidong_stress.py -- Exhaustive QMT V25.2 s_duli_kayidong + CLOSE_FORCE stress suite."""
from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS = SIM / "scripts"
DIST_QMT = SIM / "qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _load_qmt_env(tmp_dir: Path, dry_run: bool = False, manual_overrides: dict | None = None):
    """Load fresh compiled V25.2 QMT executor with mocked BigQMT broker hooks."""
    src = DIST_QMT.read_text(encoding="gb18030")
    ns: dict = {"__name__": "qmt_test_v252", "__file__": str(DIST_QMT)}
    env = {
        "hhmmss": 92505,
        "today": "2026-12-15",
        "online": True,
        "avail": 200000.0,
        "positions": [],
        "orders": [],
        "deals": [],
        "ticks": {},
        "sent": [],
        "cancels": [],
        "logs": [],
        "pos_fail": False,
        "ord_fail": False,
        "auto_thaw_on_tp_cancel": True,
        "next_oid": 1,
    }

    class MockCtx:
        def set_account(self, a):
            self.acct = a

        def run_time(self, *a, **kw):
            pass

        def get_full_tick(self, codes):
            return {c: env["ticks"][c] for c in codes if c in env["ticks"]}

        def subscribe_quote(self, *a, **kw):
            pass

    def get_trade_detail_data(acct, kind, table):
        if table == "ACCOUNT":
            if not env["online"]:
                return []
            return [_Obj(m_strAccountID=acct, m_dAvailable=env["avail"], m_dFrozenCash=0.0, m_dBalance=env["avail"])]
        if table == "POSITION":
            if env["pos_fail"]:
                return None
            return [_Obj(m_strInstrumentID=p["code"], m_nVolume=p["vol"], m_nCanUseVolume=p["can"]) for p in env["positions"]]
        if table == "ORDER":
            if env["ord_fail"]:
                return None
            return [
                _Obj(
                    m_strInstrumentID=o["code"],
                    m_nOrderStatus=o["status"],
                    m_strRemark=o.get("tag", ""),
                    m_strOrderSysID=o.get("oid", "1"),
                    m_nOrderID=o.get("nid", 1),
                    m_nVolumeTotalOriginal=o.get("vol", 100),
                    m_nVolumeTraded=o.get("traded", 0),
                    m_dLimitPrice=o.get("px", 10.0),
                    m_nOffsetFlag=o.get("side", 48),
                )
                for o in env["orders"]
            ]
        if table == "DEAL":
            return env["deals"]
        return []

    def passorder(op, ot, acct, code, pr_type, px, vol, *rest):
        tag = str(rest[2] if len(rest) >= 3 else (rest[0] if rest else ""))
        oid = f"O{env['next_oid']}"
        env["next_oid"] += 1
        rec = {"op": op, "code": code, "px": px, "vol": vol, "tag": tag, "hhmmss": env["hhmmss"], "oid": oid}
        env["sent"].append(rec)
        if not dry_run:
            c6 = code.split(".")[0]
            env["orders"].append({
                "code": c6, "status": 50, "tag": tag, "oid": oid, "nid": env["next_oid"],
                "vol": vol, "traded": 0, "px": px, "side": 48 if op == 23 else 49,
            })
            if op == 24:
                for p in env["positions"]:
                    if p["code"] == c6:
                        p["can"] = max(0, p["can"] - vol)
        return True

    def cancel(oid, acct, kind, ctx):
        env["cancels"].append(oid)
        for o in env["orders"]:
            if o.get("oid") == oid and o.get("status") in (48, 49, 50, 55):
                if env["auto_thaw_on_tp_cancel"]:
                    o["status"] = 54
                    if o.get("side") == 49:
                        rem = max(0, o.get("vol", 0) - o.get("traded", 0))
                        for p in env["positions"]:
                            if p["code"] == o["code"]:
                                p["can"] = min(p["vol"], p["can"] + rem)
                else:
                    o["status"] = 51
        return True

    ns["get_trade_detail_data"] = get_trade_detail_data
    ns["passorder"] = passorder
    ns["cancel"] = cancel
    exec(compile(src, str(DIST_QMT), "exec"), ns)
    ns["DRY_RUN"] = dry_run
    ns["AUTO_JSON_ENABLED"] = (manual_overrides is None)
    ns["AUTO_JSON_PATH"] = str(tmp_dir / "daily_order_signal.json")
    ns["BRIDGE_DIR"] = str(tmp_dir)
    ns["AUTO_JSON_STATE_PATH"] = str(tmp_dir / "v25_consumed_signals.json")
    ns["LOG_MIRROR_PATH"] = str(tmp_dir / "qmt_log.txt")
    ns["SWAP_MS_LOG_PATH"] = str(tmp_dir / "swap_ms.jsonl")
    ns["TRADE_DATE"] = env["today"]
    if manual_overrides:
        for k, v in manual_overrides.items():
            ns[k] = v
    ns["_today_str"] = lambda: env["today"]
    ns["_hhmmss_int"] = lambda: env["hhmmss"]
    ns["_trading_now_sec"] = lambda: (env["hhmmss"] // 10000) * 3600 + ((env["hhmmss"] // 100) % 100) * 60 + (env["hhmmss"] % 100)
    orig_log = ns["_log"]
    ns["_log"] = lambda m: (env["logs"].append(str(m)), orig_log(m))
    ctx = MockCtx()
    ns["init"](ctx)
    return ns, env, ctx


def _write_json(p: Path, obj: dict):
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _signal_payload(buy=None, sell=None, sig_id="20261215_0925_kayidong", src_ver="S6.1", sys_ver="V25.2"):
    return {
        "schema": "v25_daily_order_signal_v1",
        "source_version": src_ver,
        "system_version": sys_ver,
        "account_id": "18890995",
        "trade_date": "2026-12-15",
        "generated_at_cst": "2026-12-15 09:25:02",
        "signal_id": sig_id,
        "buy": buy or {"BUY_MODE": "NONE"},
        "sell": sell or {},
    }


def _tick(lp, lc, op=None, hi=None, bid1=None, ask1=None, bid_vol=100, ask_vol=100, amt=0.0, vol=0.0, tt="2026-12-15 09:30:00"):
    return {
        "lastPrice": lp,
        "lastClose": lc,
        "open": lp if op is None else op,
        "high": lp if hi is None else hi,
        "bidPrice": [lp if bid1 is None else bid1],
        "askPrice": [lp if ask1 is None else ask1],
        "bidVol": [bid_vol],
        "askVol": [ask_vol],
        "amount": amt,
        "volume": vol,
        "timetag": tt,
    }


def test_01_open_direct_buy_and_autojson_schema():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                buy={
                    "BUY_MODE": "OPEN_DIRECT",
                    "BUY_STRATEGY": "s_duli_kayidong",
                    "BUY_CODE": "002651.SZ",
                    "BUY_OPEN_REF_PX": 20.00,
                    "BUY_LIMIT_PX": 21.80,
                    "BUY_OPEN_PRE_BURY": True,
                    "BUY_OPEN_MAX_CHASE_PCT": 3.5,
                    "BUY_CANCEL_HHMM": 0,
                },
                sell={},
                sig_id="20261215_0925_ky_buy",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["hhmmss"] = 92600
        env["ticks"]["002651.SZ"] = _tick(20.00, 19.82, op=20.00, bid1=20.00, ask1=20.01, tt="2026-12-15 09:26:00")
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["auto_json_loaded"] is True
        assert ns["BUY_MODE"] == "OPEN_DIRECT" and ns["BUY_STRATEGY"] == "s_duli_kayidong"
        assert ns["_resolve_buy_cancel_hhmm"]() == 1030
        assert len(env["sent"]) == 1
        assert env["sent"][0]["op"] == 23 and env["sent"][0]["tag"] == ns["BUY_TAG"]
        # 09:26 golden pre-bury px = max(20.00 * 1.015, 20.00 + 0.06) = 20.30
        assert abs(env["sent"][0]["px"] - 20.30) < 0.005

        # 09:30 fill settles buy_single["done"] = True
        env["hhmmss"] = 93005
        env["orders"][0]["status"] = 56
        env["orders"][0]["traded"] = env["sent"][0]["vol"]
        env["positions"] = [{"code": "002651", "vol": env["sent"][0]["vol"], "can": 0}]
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["buy_single"]["done"] is True
        assert len(env["sent"]) == 1


def test_02_hold_day1_0925_cut_below_minus5pct():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 21.60,
                    "SELL_1455_MODE": "NONE",
                    "SELL_1030_VWAP_CUT": False,
                    "SELL_1430_ZHA_BAN_RUN": False,
                    "SELL_OPEN_INIT_LEVEL": "prebury",
                },
                sig_id="20261215_0925_ky_cut",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92535
        env["ticks"]["002651.SZ"] = _tick(18.95, 20.00, op=18.95, bid1=18.94, ask1=18.95, tt="2026-12-15 09:25:35")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        assert env["sent"][0]["op"] == 24 and env["sent"][0]["tag"] == ns["SELL_TAG"]
        assert "早盘破位斩仓" in ns["_G_STATE"]["sell_single"]["sell_reason"]


def test_03_hold_day1_0925_tp_above_px95_non_zt_and_zt_open():
    # A. Non-ZT open >= px_95
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 21.50,
                    "SELL_1455_MODE": "NONE",
                },
                sig_id="20261215_0925_ky_tp_nonzt",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 93003
        env["ticks"]["002651.SZ"] = _tick(21.60, 20.00, op=21.60, bid1=21.59, ask1=21.60, ask_vol=100, tt="2026-12-15 09:30:03")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        assert env["sent"][0]["op"] == 24 and env["sent"][0]["tag"] == ns["SELL_TAG"]

    # B. ZT open >= px_95 (even when px_95 == zt and is_zt == True!)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 22.00,
                    "SELL_1455_MODE": "CLOSE_NOT_ZT",
                },
                sig_id="20261215_0925_ky_tp_zt",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 93003
        env["ticks"]["002651.SZ"] = _tick(22.00, 20.00, op=22.00, bid1=22.00, ask1=0.0, bid_vol=50000, ask_vol=0, tt="2026-12-15 09:30:03")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1, f"ZT open >= px_95 must take profit immediately for s_duli_kayidong: {env['sent']}"
        assert env["sent"][0]["op"] == 24 and env["sent"][0]["tag"] == ns["SELL_TAG"]
        # Verify 12s chase is NOT blocked by _should_hold_sealed_zt if unfilled on ZT
        env["hhmmss"] = 93015
        ns["on_timer"](ctx)
        assert "O1" in env["cancels"]
        env["hhmmss"] = 93017
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 2


def test_04_hold_day1_0926_pre_tp_resting_order():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 21.50,
                    "SELL_1455_MODE": "CLOSE_NOT_ZT",
                },
                sig_id="20261215_0925_ky_tp_rest",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92600
        env["ticks"]["002651.SZ"] = _tick(20.20, 20.00, op=20.20, bid1=20.19, ask1=20.20, tt="2026-12-15 09:26:00")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        assert env["sent"][0]["tag"] == ns["TP_TAG"] and abs(env["sent"][0]["px"] - 21.50) < 0.005
        assert env["sent"][0]["vol"] == 1000
        assert env["positions"][0]["can"] == 0
        assert ns["_G_STATE"]["sell_single"]["pre_tp_sent"] is True


def test_05_hold_day1_close_not_zt_cancels_tp_and_sells_100pct():
    # A. Standard flow + slow thaw (51 -> 54)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 21.50,
                    "SELL_1455_MODE": "CLOSE_NOT_ZT",
                },
                sig_id="20261215_0925_ky_d1_cnzt",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["auto_thaw_on_tp_cancel"] = False  # simulate slow thaw (status 51 -> 54)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92600
        env["ticks"]["002651.SZ"] = _tick(20.20, 20.00, op=20.20, bid1=20.19, ask1=20.20, tt="2026-12-15 09:26:00")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["TP_TAG"] and env["positions"][0]["can"] == 0

        # Stays around 20.50 all day
        for hm in (100000, 110000, 134500, 145000):
            env["hhmmss"] = hm
            env["ticks"]["002651.SZ"] = _tick(20.50, 20.00, op=20.20, hi=20.80, bid1=20.49, ask1=20.50, tt=f"2026-12-15 {hm:06d}")
            ns["on_timer"](ctx)
        assert len(env["sent"]) == 1

        # 14:55:00 -> cancels TP_TAG (enters status 51)
        env["hhmmss"] = 145500
        env["ticks"]["002651.SZ"] = _tick(20.50, 20.00, op=20.20, hi=20.80, bid1=20.49, ask1=20.50, tt="2026-12-15 14:55:00")
        ns["on_timer"](ctx)
        assert "O1" in env["cancels"] and env["orders"][0]["status"] == 51
        assert len(env["sent"]) == 1

        # 14:55:02..14:55:04 still 51/can==0 -> waits without locking sell_done
        for sec in (145502, 145504):
            env["hhmmss"] = sec
            ns["on_timer"](ctx)
            assert not ns["_G_STATE"]["sell_single"]["sell_done"]

        # 14:55:05 TP_TAG settles to 54 and shares thaw -> 14:55:06 sends 100% SELL_TAG!
        env["orders"][0]["status"] = 54
        env["positions"][0]["can"] = 1000
        env["hhmmss"] = 145506
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 2
        assert env["sent"][1]["tag"] == ns["SELL_TAG"] and env["sent"][1]["vol"] == 1000

    # B. Mid-day restart after 14:50 with partial-share TP_TAG resting (can_sell=400, locked=600)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 21.50,
                    "SELL_1455_MODE": "CLOSE_NOT_ZT",
                },
                sig_id="20261215_0925_ky_d1_restart_partial",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 400}]
        env["orders"] = [{"code": "002651", "status": 50, "tag": ns["TP_TAG"], "oid": "TP_OLD", "vol": 600, "traded": 0, "px": 21.50, "side": 49}]
        env["hhmmss"] = 145500
        env["ticks"]["002651.SZ"] = _tick(20.50, 20.00, op=20.20, bid1=20.49, ask1=20.50, tt="2026-12-15 14:55:00")
        ns["on_timer"](ctx)
        assert "TP_OLD" in env["cancels"] and env["positions"][0]["can"] == 1000
        assert len(env["sent"]) == 0, "Must cancel TP_TAG and wait thaw before selling partial shares!"
        env["hhmmss"] = 145502
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["vol"] == 1000 and env["sent"][0]["tag"] == ns["SELL_TAG"]


def test_06_hold_day1_unsealed_mode_none_holds_and_guards_isolated():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 20.00,
                    "SELL_ZT_PX": 22.00,
                    "SELL_0925_CUT_BELOW": 19.00,
                    "SELL_PRE_LIMIT_TP_PX": 21.50,
                    "SELL_1455_MODE": "NONE",
                    "SELL_GUARD_START_HHMM": 1345,
                    "SELL_GUARD_ACTIVATE_PCT": 8.5,
                    "SELL_GUARD_FLOOR_PCT": 6.5,
                    "SELL_V232_3TO4_ENABLED": True,
                    "SELL_V232_20CM_ENABLED": True,
                    "SELL_V232_2TO3_ENABLED": True,
                    "SELL_1030_VWAP_CUT": False,
                    "SELL_1430_ZHA_BAN_RUN": False,
                },
                sig_id="20261215_0925_ky_d1_none",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92600
        env["ticks"]["002651.SZ"] = _tick(20.20, 20.00, op=20.20, bid1=20.19, ask1=20.20, amt=2e7, vol=1000000, tt="2026-12-15 09:26:00")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["TP_TAG"]

        # Simulate intraday surge to +9.0% (21.80? No, keep < px_95=21.50 -> say pre_close=20.00, max=21.40=+7%, wait: check guard_ignored_logged too)
        for hm, lp in ((103000, 19.50), (131500, 21.40), (134500, 19.40), (145500, 20.30), (145645, 20.30), (145900, 20.30)):
            env["hhmmss"] = hm
            env["ticks"]["002651.SZ"] = _tick(lp, 20.00, op=20.20, hi=21.40, bid1=lp - 0.01, ask1=lp, amt=2.05e7, vol=1000000, tt=f"2026-12-15 {hm:06d}")
            ns["on_timer"](ctx)
        assert len(env["sent"]) == 1, f"SELL_1455_MODE='NONE' must hold to D2 without selling at 14:55: {env['sent']}"
        assert ns["_G_STATE"]["sell_single"]["guard_ignored_logged"] is True


def test_07_hold_day2_close_force_cancels_tp_and_sells_even_on_zt():
    # A. With resting TP_TAG unfilled and stock sealed ZT at 14:55
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 20.90,
                    "SELL_PRE_LIMIT_TP_PX": 24.20,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                },
                sig_id="20261215_0925_ky_d2_force_zt",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92600
        env["ticks"]["002651.SZ"] = _tick(22.50, 22.00, op=22.50, bid1=22.49, ask1=22.50, tt="2026-12-15 09:26:00")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["TP_TAG"] and env["positions"][0]["can"] == 0

        # At 14:55:00 stock is sealed ZT (is_zt=True) -> CLOSE_FORCE cancels TP_TAG first
        env["hhmmss"] = 145500
        env["ticks"]["002651.SZ"] = _tick(24.20, 22.00, op=22.50, hi=24.20, bid1=24.20, ask1=0.0, bid_vol=50000, ask_vol=0, tt="2026-12-15 14:55:00")
        ns["on_timer"](ctx)
        assert "O1" in env["cancels"] and env["orders"][0]["status"] == 54 and env["positions"][0]["can"] == 1000
        assert len(env["sent"]) == 1

        # At 14:55:02 -> CLOSE_FORCE forces 100% sell EVEN THOUGH is_zt=True!
        env["hhmmss"] = 145502
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 2
        assert env["sent"][1]["tag"] == ns["SELL_TAG"] and env["sent"][1]["vol"] == 1000
        assert "CLOSE_FORCE" in ns["_G_STATE"]["sell_single"]["sell_reason"]

        # Verify late_unfreeze + 14:57 closing auction also runs even if still sealed ZT
        env["hhmmss"] = 145644
        ns["on_timer"](ctx)
        assert "O2" in env["cancels"] and ns["_G_STATE"]["sell_single"]["closing_unfreeze_done"] is True
        env["hhmmss"] = 145702
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 3 and env["sent"][2]["px"] == 19.80


def test_08_hold_day2_close_force_locked_dt_defers_then_opens_1457():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 20.90,
                    "SELL_PRE_LIMIT_TP_PX": 24.00,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                },
                sig_id="20261215_0925_ky_d2_dt",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 145500
        # Locked limit-down (dt_floor = 19.80)
        env["ticks"]["002651.SZ"] = _tick(19.80, 22.00, op=21.00, bid1=0.0, ask1=19.80, bid_vol=0, ask_vol=50000, tt="2026-12-15 14:55:00")
        for hm in (145500, 145510, 145600, 145650):
            env["hhmmss"] = hm
            ns["on_timer"](ctx)
        assert len(env["sent"]) == 0, f"Must NOT spam orders while locked DT: {env['sent']}"
        assert ns["_G_STATE"]["sell_single"]["dt_defer_logged"] is True
        defer_logs = [m for m in env["logs"] if "DtDefer" in m]
        assert len(defer_logs) == 1, f"Expected single DtDefer log, got {len(defer_logs)}: {defer_logs}"

        # DT opens at 14:57:05 -> immediately fires CLOSE_FORCE sell at dt_floor=19.80!
        env["hhmmss"] = 145705
        env["ticks"]["002651.SZ"] = _tick(19.80, 22.00, op=21.00, bid1=19.80, ask1=19.81, bid_vol=300, ask_vol=100, tt="2026-12-15 14:57:05")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        assert env["sent"][0]["tag"] == ns["SELL_TAG"] and env["sent"][0]["px"] == 19.80


def test_09_hold_day3_dt_defer_open_0925_force_clear():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 19.80,
                    "SELL_ZT_PX": 21.78,
                    "SELL_0925_CUT_BELOW": 9999.0,
                    "SELL_PRE_LIMIT_TP_PX": 0.0,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                    "SELL_OPEN_INIT_LEVEL": "prebury",
                },
                sig_id="20261215_0925_ky_d3_clear",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92535
        env["ticks"]["002651.SZ"] = _tick(19.20, 19.80, op=19.20, bid1=19.19, ask1=19.20, tt="2026-12-15 09:25:35")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        assert env["sent"][0]["tag"] == ns["SELL_TAG"] and env["sent"][0]["vol"] == 1000
        # 19.20 * 0.988 = 18.97
        assert abs(env["sent"][0]["px"] - 18.97) <= 0.02


def test_10_render_v24_param_block_s4_ok_and_v24_reject():
    import render_v24_param_block as r24

    payload = _signal_payload(
        buy={
            "BUY_MODE": "OPEN_DIRECT",
            "BUY_STRATEGY": "s_duli_kayidong",
            "BUY_CODE": "002651.SZ",
            "BUY_OPEN_REF_PX": 20.00,
            "BUY_LIMIT_PX": 22.00,
            "BUY_OPEN_PRE_BURY": True,
            "BUY_OPEN_MAX_CHASE_PCT": 3.5,
            "BUY_CANCEL_HHMM": 0,
        },
        sell={
            "SELL_CODE": "002268.SZ",
            "SELL_STRATEGY": "s_duli_kayidong",
            "SELL_PRE_CLOSE": 22.00,
            "SELL_ZT_PX": 24.20,
            "SELL_0925_CUT_BELOW": 20.90,
            "SELL_PRE_LIMIT_TP_PX": 23.80,
            "SELL_1455_MODE": "CLOSE_FORCE",
        },
    )
    rendered = r24.render_block(payload, target="s4")
    ast.parse(rendered)
    rendered.encode("gbk")
    assert "BUY_STRATEGY = 's_duli_kayidong'" in rendered
    assert "SELL_STRATEGY = 's_duli_kayidong'" in rendered
    assert "SELL_1455_MODE = 'CLOSE_FORCE'" in rendered
    assert "DRY_RUN = False" in rendered and "AUTO_JSON_ENABLED = False" in rendered

    for bad_patch in (
        {"BUY_STRATEGY": "s_duli_kayidong"},
        {"SELL_STRATEGY": "s_duli_kayidong"},
        {"SELL_1455_MODE": "CLOSE_FORCE"},
    ):
        try:
            r24.render_block(bad_patch, target="v24")
            raise AssertionError(f"v24 must reject {bad_patch}!")
        except ValueError:
            pass


def test_11_p1_2_midday_restart_close_force_and_9999_not_hold_zt():
    # A. Mid-day restart with live SELL_TAG ("重启恢复在途卖单") + CLOSE_FORCE at 14:55 on sealed ZT
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 20.90,
                    "SELL_PRE_LIMIT_TP_PX": 0.0,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                },
                sig_id="20261215_0925_ky_p1_2_cf",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 0}]
        env["orders"] = [
            {"code": "002651", "status": 50, "tag": ns["SELL_TAG"], "oid": "OLD_SL", "vol": 1000, "traded": 0, "px": 23.76, "side": 49}
        ]
        env["hhmmss"] = 145510
        env["ticks"]["002651.SZ"] = _tick(24.20, 22.00, op=22.50, hi=24.20, bid1=24.20, ask1=0.0, bid_vol=50000, ask_vol=0, tt="2026-12-15 14:55:10")
        ns["on_timer"](ctx)
        slot = ns["_G_STATE"]["sell_single"]
        assert slot["sell_active"] is True and slot["sell_reason"] == "重启恢复在途卖单"
        assert ns["_should_hold_sealed_zt"](slot, env["ticks"]["002651.SZ"], 24.20) is False

        # After 12s wait, must cancel OLD_SL and re-send SELL_TAG even while sealed ZT
        env["hhmmss"] = 145524
        ns["on_timer"](ctx)
        assert "OLD_SL" in env["cancels"] and env["positions"][0]["can"] == 1000
        env["hhmmss"] = 145526
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["SELL_TAG"] and env["sent"][0]["vol"] == 1000

        # Late unfreeze + 14:57 closing auction also executes on sealed ZT
        env["hhmmss"] = 145644
        ns["on_timer"](ctx)
        assert "O1" in env["cancels"] and slot["closing_unfreeze_done"] is True
        env["hhmmss"] = 145702
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 2 and env["sent"][1]["px"] == 19.80

    # B. Mid-day restart with SELL_0925_CUT_BELOW=9999.0 at 09:30 on sealed ZT
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 9999.0,
                    "SELL_PRE_LIMIT_TP_PX": 0.0,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                },
                sig_id="20261215_0925_ky_p1_2_9999",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 0}]
        env["orders"] = [
            {"code": "002651", "status": 50, "tag": ns["SELL_TAG"], "oid": "OLD_9999", "vol": 1000, "traded": 0, "px": 23.76, "side": 49}
        ]
        env["hhmmss"] = 93015
        env["ticks"]["002651.SZ"] = _tick(24.20, 22.00, op=24.20, hi=24.20, bid1=24.20, ask1=0.0, bid_vol=50000, ask_vol=0, tt="2026-12-15 09:30:15")
        ns["on_timer"](ctx)
        slot = ns["_G_STATE"]["sell_single"]
        assert slot["sell_active"] is True and slot["sell_reason"] == "重启恢复在途卖单"
        assert ns["_should_hold_sealed_zt"](slot, env["ticks"]["002651.SZ"], 24.20) is False
        env["hhmmss"] = 93028
        ns["on_timer"](ctx)
        assert "OLD_9999" in env["cancels"] and env["positions"][0]["can"] == 1000
        env["hhmmss"] = 93030
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["SELL_TAG"] and env["sent"][0]["vol"] == 1000


def test_12_p1_3_close_force_resting_tp_and_locked_dt_thaw_before_1457():
    # A. Same-day resting TP_TAG + slow thaw + locked DT 14:55:00..14:56:59 -> opens at 14:57:10
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 20.90,
                    "SELL_PRE_LIMIT_TP_PX": 24.00,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                },
                sig_id="20261215_0925_ky_p1_3_tp_dt",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92600
        env["ticks"]["002651.SZ"] = _tick(22.50, 22.00, op=22.50, bid1=22.49, ask1=22.50, tt="2026-12-15 09:26:00")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["TP_TAG"] and env["positions"][0]["can"] == 0

        # Simulate slow thaw and locked DT across 14:55:00..14:56:59
        env["auto_thaw_on_tp_cancel"] = False
        env["ticks"]["002651.SZ"] = _tick(19.80, 22.00, op=22.50, bid1=0.0, ask1=19.80, bid_vol=0, ask_vol=50000, tt="2026-12-15 14:55:00")
        env["hhmmss"] = 145500
        ns["on_timer"](ctx)
        assert "O1" in env["cancels"] and env["orders"][0]["status"] == 51
        assert ns["_G_STATE"]["sell_single"]["pre_tp_canceled"] is True
        assert len(env["sent"]) == 1

        # Thaw completes at 14:55:10 while still DT locked; stays quiet through 14:57:05
        env["orders"][0]["status"] = 54
        env["positions"][0]["can"] = 1000
        for hm in (145510, 145600, 145659, 145705):
            env["hhmmss"] = hm
            ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["cancels"] == ["O1"]
        assert not ns["_G_STATE"]["sell_single"]["sell_done"]

        # DT opens at 14:57:10 -> immediately sells 100% at dt_floor=19.80!
        env["hhmmss"] = 145710
        env["ticks"]["002651.SZ"] = _tick(19.80, 22.00, op=22.50, bid1=19.80, ask1=19.81, bid_vol=300, ask_vol=100, tt="2026-12-15 14:57:10")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 2
        assert env["sent"][1]["tag"] == ns["SELL_TAG"] and env["sent"][1]["vol"] == 1000 and env["sent"][1]["px"] == 19.80

    # B. Mid-day restart with unknown pre_tp_sent=False but live resting TP_TAG on broker
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 20.90,
                    "SELL_PRE_LIMIT_TP_PX": 24.00,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                },
                sig_id="20261215_0925_ky_p1_3_restart",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 0}]
        env["orders"] = [
            {"code": "002651", "status": 50, "tag": ns["TP_TAG"], "oid": "TP_RESTART", "vol": 1000, "traded": 0, "px": 24.00, "side": 49}
        ]
        env["hhmmss"] = 145500
        env["ticks"]["002651.SZ"] = _tick(19.80, 22.00, op=21.00, bid1=0.0, ask1=19.80, bid_vol=0, ask_vol=50000, tt="2026-12-15 14:55:00")
        ns["on_timer"](ctx)
        assert "TP_RESTART" in env["cancels"] and env["positions"][0]["can"] == 1000
        assert len(env["sent"]) == 0
        env["hhmmss"] = 145710
        env["ticks"]["002651.SZ"] = _tick(19.80, 22.00, op=21.00, bid1=19.80, ask1=19.81, bid_vol=300, ask_vol=100, tt="2026-12-15 14:57:10")
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["tag"] == ns["SELL_TAG"] and env["sent"][0]["vol"] == 1000


def test_13_p2_7_is_sealed_dt_0925_lastprice_zero_open_fallback():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(
            tp / "daily_order_signal.json",
            _signal_payload(
                sell={
                    "SELL_CODE": "002651.SZ",
                    "SELL_STRATEGY": "s_duli_kayidong",
                    "SELL_PRE_CLOSE": 22.00,
                    "SELL_ZT_PX": 24.20,
                    "SELL_0925_CUT_BELOW": 9999.0,
                    "SELL_PRE_LIMIT_TP_PX": 0.0,
                    "SELL_1455_MODE": "CLOSE_FORCE",
                    "SELL_OPEN_INIT_LEVEL": "prebury",
                },
                sig_id="20261215_0925_ky_p2_7",
            ),
        )
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        dt_floor = 19.80
        # 09:25:31 call auction matched at dt_floor with lastPrice=0.0, open=dt_floor
        tk_0925_dt = {"lastPrice": 0.0, "open": dt_floor, "bidPrice": [0.0], "bidVol": [0], "askPrice": [dt_floor], "askVol": [5000]}
        assert ns["_is_sealed_dt"](tk_0925_dt, dt_floor) is True
        # Negative controls: pre-09:25 (open=0), non-DT open, open at DT with bid depth, continuous bounced
        assert ns["_is_sealed_dt"]({"lastPrice": 0.0, "open": 0.0, "bidVol": [0], "askPrice": [dt_floor], "askVol": [5000]}, dt_floor) is False
        assert ns["_is_sealed_dt"]({"lastPrice": 0.0, "open": 20.00, "bidVol": [0], "askPrice": [dt_floor], "askVol": [5000]}, dt_floor) is False
        assert ns["_is_sealed_dt"]({"lastPrice": 0.0, "open": dt_floor, "bidPrice": [dt_floor], "bidVol": [500], "askPrice": [19.81], "askVol": [100]}, dt_floor) is False
        assert ns["_is_sealed_dt"]({"lastPrice": 20.10, "open": dt_floor, "bidPrice": [0.0], "bidVol": [0], "askPrice": [dt_floor], "askVol": [5000]}, dt_floor) is False
        assert ns["_is_sealed_dt"]({"lastPrice": dt_floor, "open": 21.00, "bidPrice": [0.0], "bidVol": [0], "askPrice": [dt_floor], "askVol": [5000]}, dt_floor) is True

        # End-to-end 09:25:31 check: must defer (DtDefer) rather than sending doomed order
        env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92531
        env["ticks"]["002651.SZ"] = {**tk_0925_dt, "lastClose": 22.00, "timetag": "2026-12-15 09:25:31"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0 and ns["_G_STATE"]["sell_single"]["sell_active"] is True
        assert any("DtDefer" in m for m in env["logs"])


def main():
    tests = [
        test_01_open_direct_buy_and_autojson_schema,
        test_02_hold_day1_0925_cut_below_minus5pct,
        test_03_hold_day1_0925_tp_above_px95_non_zt_and_zt_open,
        test_04_hold_day1_0926_pre_tp_resting_order,
        test_05_hold_day1_close_not_zt_cancels_tp_and_sells_100pct,
        test_06_hold_day1_unsealed_mode_none_holds_and_guards_isolated,
        test_07_hold_day2_close_force_cancels_tp_and_sells_even_on_zt,
        test_08_hold_day2_close_force_locked_dt_defers_then_opens_1457,
        test_09_hold_day3_dt_defer_open_0925_force_clear,
        test_10_render_v24_param_block_s4_ok_and_v24_reject,
        test_11_p1_2_midday_restart_close_force_and_9999_not_hold_zt,
        test_12_p1_3_close_force_resting_tp_and_locked_dt_thaw_before_1457,
        test_13_p2_7_is_sealed_dt_0925_lastprice_zero_open_fallback,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"=== ALL {len(tests)}/{len(tests)} QMT V25.2 s_duli_kayidong STRESS TESTS PASS ===")


if __name__ == "__main__":
    main()

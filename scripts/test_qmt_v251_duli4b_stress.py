#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""test_qmt_v251_duli4b_stress.py — Exhaustive QMT V25.1 TAIL_DIRECT + CLOSE_1345_NOT_ZT + Mac s_duli_4b stress suite."""
from __future__ import annotations

import importlib.util, json, os, sys, tempfile, types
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


def _load_qmt_env(tmp_dir: Path, dry_run: bool = False):
    """Load fresh compiled V25.1 QMT executor with mocked BigQMT broker hooks."""
    src = DIST_QMT.read_text(encoding="gb18030")
    ns: dict = {"__name__": "qmt_test_v251", "__file__": str(DIST_QMT)}
    env = {
        "hhmmss": 92505, "today": "2026-12-15", "online": True, "avail": 216700.0,
        "positions": [], "orders": [], "deals": [], "ticks": {}, "sent": [],
        "cancels": [], "logs": [], "pos_fail": False, "ord_fail": False,
    }

    class MockCtx:
        def set_account(self, a): self.acct = a
        def run_time(self, *a, **kw): pass
        def get_full_tick(self, codes):
            return {c: env["ticks"][c] for c in codes if c in env["ticks"]}
        def subscribe_quote(self, *a, **kw): pass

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
            return [_Obj(m_strInstrumentID=o["code"], m_nOrderStatus=o["status"], m_strRemark=o.get("tag", ""),
                         m_strOrderSysID=o.get("oid", "1"), m_nOrderID=o.get("nid", 1), m_nVolumeTotalOriginal=o.get("vol", 100),
                         m_nVolumeTraded=o.get("traded", 0), m_dLimitPrice=o.get("px", 10.0), m_nOffsetFlag=o.get("side", 48))
                    for o in env["orders"]]
        if table == "DEAL":
            return env["deals"]
        return []

    def passorder(op, ot, acct, code, pr_type, px, vol, *rest):
        tag = rest[1] if len(rest) >= 2 else (rest[0] if rest else "")
        env["sent"].append({"op": op, "code": code, "px": px, "vol": vol, "tag": tag, "hhmmss": env["hhmmss"]})
        return True

    def cancel(oid, acct, kind, ctx):
        env["cancels"].append(oid)
        return True

    ns["get_trade_detail_data"] = get_trade_detail_data
    ns["passorder"] = passorder
    ns["cancel"] = cancel
    exec(compile(src, str(DIST_QMT), "exec"), ns)
    ns["DRY_RUN"] = dry_run
    ns["AUTO_JSON_ENABLED"] = True
    ns["AUTO_JSON_PATH"] = str(tmp_dir / "daily_order_signal.json")
    ns["BRIDGE_DIR"] = str(tmp_dir)
    ns["AUTO_JSON_STATE_PATH"] = str(tmp_dir / "v25_consumed_signals.json")
    ns["LOG_MIRROR_PATH"] = str(tmp_dir / "qmt_log.txt")
    ns["SWAP_MS_LOG_PATH"] = str(tmp_dir / "swap_ms.jsonl")
    ns["TRADE_DATE"] = env["today"]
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


def _tail_payload(code="601579.SH", ref=27.70, lim=32.23, sig_id="20261215_1455_duli4b_601579", gen="2026-12-15 14:55:02", extra_buy=None):
    b = {"BUY_MODE": "TAIL_DIRECT", "BUY_STRATEGY": "s_duli_4b", "BUY_CODE": code, "BUY_OPEN_REF_PX": ref, "BUY_LIMIT_PX": lim}
    if extra_buy:
        b.update(extra_buy)
    return {
        "schema": "v25_daily_order_signal_v1", "source_version": "V23.2_Full", "system_version": "V25.0",
        "account_id": "18890995", "trade_date": "2026-12-15", "generated_at_cst": gen, "signal_id": sig_id,
        "buy": b, "sell": {},
    }


def _morning_payload(buy=None, sell=None, sig_id="20261215_0925_morning"):
    return {
        "schema": "v25_daily_order_signal_v1", "source_version": "V23.2_Full", "system_version": "V25.0",
        "account_id": "18890995", "trade_date": "2026-12-15", "generated_at_cst": "2026-12-15 09:25:02", "signal_id": sig_id,
        "buy": buy or {"BUY_MODE": "NONE"}, "sell": sell or {},
    }


def test_01_hot_reload_and_restart_idempotency():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload())
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["auto_json_resolved"] and ns["BUY_MODE"] == "NONE"
        # 14:55 hot-reload
        env["hhmmss"] = 145502
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "open": 29.48, "high": 30.08, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:02"}
        _write_json(tp / "daily_order_signal.json", _tail_payload())
        os.utime(tp / "daily_order_signal.json", (2000000001, 2000000001))
        ns["on_timer"](ctx)
        assert ns["BUY_MODE"] == "TAIL_DIRECT" and ns["BUY_CODE"] == "601579.SH"
        assert len(env["sent"]) == 1 and env["sent"][0]["code"] == "601579.SH"
        assert env["sent"][0]["px"] <= 28.12  # min(max_ok=28.12, cage)
        # Restart at 14:56 -> Lock 3 blocks duplicate buy
        ns2, env2, ctx2 = _load_qmt_env(tp, dry_run=False)
        env2["hhmmss"] = 145605
        env2["ticks"]["601579.SH"] = env["ticks"]["601579.SH"]
        ns2["on_timer"](ctx2)
        assert len(env2["sent"]) == 0, f"Restart must block duplicate tail buy: {env2['sent']}"


def test_02_p0_1_morning_sell_no_rolling_duplicate():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(
            sell={"SELL_CODE": "002268.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 22.48, "SELL_ZT_PX": 24.73, "SELL_0925_CUT_BELOW": 9999.0}
        ))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "002268", "vol": 1000, "can": 1000}]
        env["ticks"]["002268.SZ"] = {"lastPrice": 24.50, "lastClose": 22.48, "open": 24.50, "askPrice": [24.51], "bidPrice": [24.50], "timetag": "20261215 09:30:03"}
        env["hhmmss"] = 93003
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["code"] == "002268.SZ"
        # Morning sell clears completely -> swap_saw_old_pos=True, SELL_CODE still set
        env["positions"] = []
        env["orders"] = []
        env["hhmmss"] = 145502
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:02"}
        _write_json(tp / "daily_order_signal.json", _tail_payload(extra_buy={"BUY_MAX_CASH": 50000.0}))
        os.utime(tp / "daily_order_signal.json", (2000000002, 2000000002))
        ns["on_timer"](ctx)
        buys = [x for x in env["sent"] if x["code"] == "601579.SH"]
        assert len(buys) == 1
        # Simulate fill leaving 160,000 cash -> next tick must mark done=True and NEVER send 2nd batch!
        env["positions"] = [{"code": "601579", "vol": buys[0]["vol"], "can": 0}]
        env["avail"] = 160000.0
        env["hhmmss"] = 145506
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["buy_single"]["done"] is True
        env["hhmmss"] = 145508
        ns["on_timer"](ctx)
        assert len([x for x in env["sent"] if x["code"] == "601579.SH"]) == 1, "P0#1 regression: duplicate TAIL_DIRECT batch!"


def test_03_p0_2_stale_morning_basket_and_cancel_reset():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(buy={
            "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_BASKET": ["000001.SZ"],
            "BUY_BASKET_REF": {"000001.SZ": {"open": 10.0, "zt": 11.0}}, "BUY_CANCEL_HHMM": 1030,
        }))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["hhmmss"] = 92505
        ns["on_timer"](ctx)
        # Morning basket canceled at 10:30 with 0 fills
        env["hhmmss"] = 103005
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0
        # Minimal TAIL_DIRECT JSON omitting BUY_BASKET & BUY_CANCEL_HHMM
        env["hhmmss"] = 145502
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:02"}
        _write_json(tp / "daily_order_signal.json", _tail_payload())
        os.utime(tp / "daily_order_signal.json", (2000000003, 2000000003))
        ns["on_timer"](ctx)
        assert not ns["_G_STATE"]["config_blocked"], "P0#2 regression: morning BUY_BASKET bricked TAIL_DIRECT!"
        assert ns["BUY_CANCEL_HHMM"] == 1500 and len(env["sent"]) == 1


def test_04_p0_3_transient_parse_and_broker_retry():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload())
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        ns["on_timer"](ctx)
        # Write corrupt partial JSON at t=2000000004
        env["hhmmss"] = 145501
        (tp / "daily_order_signal.json").write_text("{broken json", encoding="utf-8")
        os.utime(tp / "daily_order_signal.json", (2000000004, 2000000004))
        ns["on_timer"](ctx)
        # Same mtime now valid JSON, but broker transiently returns POS_QUERY_FAIL
        _write_json(tp / "daily_order_signal.json", _tail_payload())
        os.utime(tp / "daily_order_signal.json", (2000000004, 2000000004))
        env["pos_fail"] = True
        env["hhmmss"] = 145502
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0
        # Next second broker recovers -> must NOT be blacklisted, must load & buy!
        env["pos_fail"] = False
        env["hhmmss"] = 145503
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:03"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1, "P0#3 regression: transient parse/broker failure permanently blacklisted signal!"


def test_05_p0_4_cold_start_clock_skew_and_nonempty_block():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _tail_payload(gen="2026-12-15 14:54:01"))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        # 2s early clock skew: 14:53:58 -> must wait WITHOUT blacklisting!
        env["hhmmss"] = 145358
        ns["on_timer"](ctx)
        assert not ns["_G_STATE"]["auto_json_resolved"]
        # At 14:54:50 with real holding -> blocked & NOT marked consumed!
        env["positions"] = [{"code": "000001", "vol": 500, "can": 500}]
        env["hhmmss"] = 145450
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0
        assert not ns["_v25_is_signal_consumed"]("20261215_1455_duli4b_601579", False)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _tail_payload(gen="2026-12-15 14:54:01"))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["hhmmss"] = 145358
        ns["on_timer"](ctx)
        env["hhmmss"] = 145451
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:54:51"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and ns["_G_STATE"]["auto_json_tail_loaded"] is True


def test_06_p0_5_1459_auction_red_guard_missing_lastclose_and_chase():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload())
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        ns["on_timer"](ctx)
        # 14:59:15 closing auction arrival (past 14:59:00!) -> must NOT cancel, must bid min(max_ok, eff_lim)
        env["hhmmss"] = 145915
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 0.0, "askPrice": [0.0], "bidPrice": [27.70], "timetag": "20261215 14:59:15"}
        _write_json(tp / "daily_order_signal.json", _tail_payload(ref=27.70, lim=32.23))
        os.utime(tp / "daily_order_signal.json", (2000000006, 2000000006))
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and abs(env["sent"][0]["px"] - 28.12) < 0.015
    # Red-close with missing lastClose (derived pre_c = 32.23/1.10 = 29.30): last=29.35 >= 29.30 must BLOCK
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _tail_payload(ref=29.20, lim=32.23, sig_id="sig_red_block"))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["hhmmss"] = 145505
        env["ticks"]["601579.SH"] = {"lastPrice": 29.35, "lastClose": 0.0, "askPrice": [29.36], "bidPrice": [29.34], "timetag": "20261215 14:55:05"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0, "Missing lastClose must derive pre_c and block red-close!"


def test_07_p0_6_offline_block_and_dryrun_after_sell():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload())
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        ns["on_timer"](ctx)
        # Broker offline with empty POSITION=[] -> MUST BLOCK TAIL_DIRECT!
        env["online"] = False
        env["hhmmss"] = 145505
        _write_json(tp / "daily_order_signal.json", _tail_payload(sig_id="sig_offline"))
        os.utime(tp / "daily_order_signal.json", (2000000007, 2000000007))
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0 and (not ns["_G_STATE"]["auto_json_tail_loaded"])
    # DRY_RUN=True after morning simulated sell must ALLOW TAIL_DIRECT!
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(
            sell={"SELL_CODE": "002268.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 22.48, "SELL_ZT_PX": 24.73, "SELL_0925_CUT_BELOW": 9999.0}
        ))
        ns, env, ctx = _load_qmt_env(tp, dry_run=True)
        env["ticks"]["002268.SZ"] = {"lastPrice": 24.50, "lastClose": 22.48, "open": 24.50, "askPrice": [24.51], "bidPrice": [24.50], "timetag": "20261215 09:30:03"}
        env["hhmmss"] = 93003
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["sell_single"]["sell_attempts"] >= 1
        env["hhmmss"] = 145505
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:05"}
        _write_json(tp / "daily_order_signal.json", _tail_payload(sig_id="sig_dry_after_sell"))
        os.utime(tp / "daily_order_signal.json", (2000000008, 2000000008))
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["auto_json_tail_loaded"] is True and ns["BUY_MODE"] == "TAIL_DIRECT"


def test_08_close_1345_not_zt_full_lifecycle():
    # A. 10:30 / 13:44:59 unsealed -> NO sell; 13:45:00 unsealed -> SELL!
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(sell={
            "SELL_CODE": "601579.SH", "SELL_STRATEGY": "s_duli_4b", "SELL_PRE_CLOSE": 27.70, "SELL_ZT_PX": 30.47,
            "SELL_1455_MODE": "CLOSE_1345_NOT_ZT", "SELL_GUARD_START_HHMM": 0, "SELL_0925_CUT_BELOW": 0.0,
            "SELL_1030_VWAP_CUT": False, "SELL_1430_ZHA_BAN_RUN": False,
        }))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92505
        ns["on_timer"](ctx)
        for t_hm, lp in ((103000, 28.90), (110500, 30.29), (113000, 29.23), (134459, 30.21)):
            env["hhmmss"] = t_hm
            env["ticks"]["601579.SH"] = {"lastPrice": lp, "lastClose": 27.70, "open": 27.50, "high": 30.29, "askPrice": [lp + 0.01], "bidPrice": [lp], "timetag": f"20261215 {t_hm:06d}"}
            ns["on_timer"](ctx)
        assert len(env["sent"]) == 0, f"Must hold before 13:45: {env['sent']}"
        env["hhmmss"] = 134500
        env["ticks"]["601579.SH"] = {"lastPrice": 30.21, "lastClose": 27.70, "open": 27.50, "high": 30.38, "askPrice": [30.22], "bidPrice": [30.21], "timetag": "20261215 13:45:00"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1 and env["sent"][0]["code"] == "601579.SH"
    # B. Sealed ZT at 13:45 -> HOLD; breaks ZT at 14:12 -> SELL!
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(sell={
            "SELL_CODE": "601579.SH", "SELL_STRATEGY": "s_duli_4b", "SELL_PRE_CLOSE": 27.70, "SELL_ZT_PX": 30.47,
            "SELL_1455_MODE": "CLOSE_1345_NOT_ZT", "SELL_GUARD_START_HHMM": 0, "SELL_0925_CUT_BELOW": 0.0,
        }))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        ns["on_timer"](ctx)
        env["hhmmss"] = 134505
        env["ticks"]["601579.SH"] = {"lastPrice": 30.47, "lastClose": 27.70, "open": 27.50, "high": 30.47, "askPrice": [0.0], "askVol": [0], "bidPrice": [30.47], "bidVol": [50000], "timetag": "20261215 13:45:05"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0, "Must hold sealed ZT at 13:45!"
        env["hhmmss"] = 141200
        env["ticks"]["601579.SH"] = {"lastPrice": 30.20, "lastClose": 27.70, "open": 27.50, "high": 30.47, "askPrice": [30.21], "askVol": [100], "bidPrice": [30.20], "bidVol": [100], "timetag": "20261215 14:12:00"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1, "Must sell immediately when ZT breaks after 13:45!"
    # C. Missing SELL_PRE_CLOSE/SELL_ZT_PX/lastClose (eff_zt==0) -> MUST NOT blindly sell at 13:45!
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(sell={
            "SELL_CODE": "601579.SH", "SELL_STRATEGY": "s_duli_4b", "SELL_PRE_CLOSE": 0.0, "SELL_ZT_PX": 0.0,
            "SELL_1455_MODE": "CLOSE_1345_NOT_ZT", "SELL_GUARD_START_HHMM": 0, "SELL_0925_CUT_BELOW": 0.0,
        }))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        ns["on_timer"](ctx)
        env["hhmmss"] = 134505
        env["ticks"]["601579.SH"] = {"lastPrice": 30.47, "lastClose": 0.0, "open": 27.50, "high": 30.47, "askPrice": [0.0], "askVol": [0], "bidPrice": [30.47], "bidVol": [50000], "timetag": "20261215 13:45:05"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 0, "eff_zt==0 must NOT blindly sell!"


def test_09_p1_9_plan_a_10cm_yield_preopen_margin():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(sell={
            "SELL_CODE": "601579.SH", "SELL_STRATEGY": "s_duli_4b", "SELL_PRE_CLOSE": 27.70, "SELL_ZT_PX": 30.47,
            "SELL_0925_CUT_BELOW": 9999.0, "SELL_1455_MODE": "NONE", "SELL_OPEN_INIT_LEVEL": "prebury",
        }))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 92535
        env["ticks"]["601579.SH"] = {"lastPrice": 28.00, "lastClose": 27.70, "open": 0.0, "askPrice": [28.01], "bidPrice": [28.00], "timetag": "20261215 09:25:35"}
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        # 28.00 * 0.988 = 27.66 (0.8% cage headroom, NOT 28.00 * 0.982 = 27.50!)
        assert abs(env["sent"][0]["px"] - 27.66) <= 0.02, f"Expected 0.988 preopen yield ~27.66, got {env['sent'][0]['px']}"


def test_10_mac_scanner_emitter_intraday_and_v24_guard():
    import duli_4b_tail_scanner as d4b
    import render_v24_param_block as r24
    import astock_intraday_check as ic
    # Exact prev_close (94.06 -> zt=103.47, NOT 103.46!)
    p = d4b.build_tail_signal_payload({
        "switch_state": "ON", "account_empty": True, "mkt_amt_t1_t": 1.67, "mkt_amt_ratio_20d": 1.02,
        "top_pick": {"code": "601579", "name": "会稽山", "now_px": 86.54, "prev_close": 94.06, "now_pct": -7.99, "real_turn_pct": 50.0, "q_dt": "2026-12-15", "q_hhmm": "1455"},
    }, trade_date="2026-12-15", gen_cst="2026-12-15 14:55:02")
    assert p["buy"]["BUY_LIMIT_PX"] == 103.47 and p["buy"]["BUY_CANCEL_HHMM"] == 1500
    r24.render_s4_block(p)
    try:
        r24.render_block(p, target="v24")
        raise AssertionError("Legacy v24 target must reject TAIL_DIRECT!")
    except ValueError:
        pass
    # Intraday check live 13:45 unsealed alert vs ZT hold
    q_un = {"code": "601579", "name": "会稽山", "now": 30.21, "price": 30.21, "open": 27.50, "high": 30.38, "low": 27.50, "prev_close": 27.70, "zt_px": 30.47, "dt_px": 24.93, "bid1": 30.21, "ask1": 30.22, "bid1_vol": 100, "ask1_vol": 100, "vol": 100000, "amt_yi": 15.0}
    h_un = ic.build_strategy_intraday_hint("s_duli_4b", q_un, now_hm=1345)
    assert any("CLOSE_1345_NOT_ZT" in s and "🚨" in s for s in h_un), f"Missing 13:45 alert: {h_un}"
    q_zt = dict(q_un, now=30.47, price=30.47, high=30.47, bid1=30.47, ask1=0.0, ask1_vol=0, bid1_vol=50000)
    h_zt = ic.build_strategy_intraday_hint("s_duli_4b", q_zt, now_hm=1345)
    assert not any("CLOSE_1345_NOT_ZT" in s for s in h_zt), f"Must hold ZT at 13:45: {h_zt}"


def test_11_r3_p0_1_own_cancel_not_54_retry_and_true_ext_54_retries():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload(sell={
            "SELL_CODE": "601579.SH", "SELL_STRATEGY": "s_duli_4b", "SELL_PRE_CLOSE": 27.70, "SELL_ZT_PX": 30.47,
            "SELL_1455_MODE": "CLOSE_1345_NOT_ZT", "SELL_GUARD_START_HHMM": 0, "SELL_0925_CUT_BELOW": 0.0,
        }))
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        ns["on_timer"](ctx)
        tk_u = {"lastPrice": 29.80, "lastClose": 27.70, "open": 27.50, "high": 30.10, "askPrice": [29.81], "askVol": [100], "bidPrice": [29.80], "bidVol": [200], "timetag": "20261215 13:45:05"}
        env["hhmmss"] = 134505; env["ticks"]["601579.SH"] = tk_u
        ns["on_timer"](ctx)
        assert len(env["sent"]) == 1
        # 12s chase cancels own S1 -> S1 becomes status=54 -> MUST NOT trigger 54外部撤单 at +1s
        env["orders"] = [{"code": "601579", "status": 50, "tag": ns["SELL_TAG"], "oid": "S1", "vol": 1000, "px": 29.30, "side": 49}]
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 0}]
        env["hhmmss"] = 134520; ns["on_timer"](ctx)
        assert "S1" in env["cancels"]
        env["orders"] = [{"code": "601579", "status": 54, "tag": ns["SELL_TAG"], "oid": "S1", "vol": 1000, "px": 29.30, "side": 49}]
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 134521; ns["on_timer"](ctx)
        slot = ns["_get_sell_slot"]("601579.SH", is_basket=False)
        assert slot["sell_reject_cnt"] == 0 and len(env["sent"]) == 1, f"Own cancel misread as ext 54: {slot}"
        # Normal chase fires S2 at 13:45:22
        env["hhmmss"] = 134522; ns["on_timer"](ctx)
        assert len(env["sent"]) == 2 and slot["sell_attempts"] == 2
        # True external cancel S2 (NOT in handled_oids) -> MUST retry at +2s
        env["orders"].append({"code": "601579", "status": 54, "tag": ns["SELL_TAG"], "oid": "S2", "vol": 1000, "px": 29.30, "side": 49})
        env["hhmmss"] = 134524; ns["on_timer"](ctx)
        assert slot["sell_reject_cnt"] == 1 and len(env["sent"]) == 3
        # 14:56:44 late_unfreeze_ok cancels S3 -> closing_unfreeze_done=True -> MUST NOT re-send before 14:57!
        env["orders"].append({"code": "601579", "status": 50, "tag": ns["SELL_TAG"], "oid": "S3", "vol": 1000, "px": 29.30, "side": 49})
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 0}]
        env["hhmmss"] = 145644; ns["on_timer"](ctx)
        assert "S3" in env["cancels"] and slot["closing_unfreeze_done"]
        env["orders"][-1]["status"] = 54
        env["positions"] = [{"code": "601579", "vol": 1000, "can": 1000}]
        env["hhmmss"] = 145646; ns["on_timer"](ctx)
        assert len(env["sent"]) == 3, f"Must NOT resend after late_unfreeze_ok before 14:57: {env['sent']}"
        env["hhmmss"] = 145702; ns["on_timer"](ctx)
        assert len(env["sent"]) == 4 and slot["closing_auction_tried"]


def test_12_r3_p0_2_scanner_empty_guard_stale_snap_and_expired_breakout():
    import duli_4b_tail_scanner as d4b
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        orig_port, orig_snap, orig_sig = d4b.PORTFOLIO_JSON, d4b.SNAPSHOT_JSON, d4b.PROD_SIGNAL_PATH
        try:
            d4b.PORTFOLIO_JSON = tp / "portfolio_state.json"
            d4b.SNAPSHOT_JSON = tp / "live_account_snapshot.json"
            d4b.PROD_SIGNAL_PATH = tp / "daily_order_signal.json"
            _write_json(d4b.PORTFOLIO_JSON, {"accounts": {"a_share": {"positions": {}}}})
            # 1) Stale 09:25 snapshot rejected
            _write_json(d4b.SNAPSHOT_JSON, {"broker_online": True, "account_id": "18890995", "date": "2026-12-15", "updated_at": "2026-12-15 09:25:05", "account": {"available": 200000.0}, "positions": [], "orders": [], "deals": []})
            ok, npos, _av = d4b.check_account_empty("2026-12-15", require_today_snapshot=True)
            assert not ok, f"Stale 09:25 snap should fail: {ok} {npos}"
            # 2) Fresh 14:55 snap with today filled buy order rejected
            _write_json(d4b.SNAPSHOT_JSON, {"broker_online": True, "account_id": "18890995", "date": "2026-12-15", "updated_at": "2026-12-15 14:55:01", "account": {"available": 200000.0}, "positions": [], "orders": [{"code": "000001", "status": 56, "side": "BUY"}], "deals": []})
            ok2, npos2, _av2 = d4b.check_account_empty("2026-12-15", require_today_snapshot=True)
            assert not ok2, f"Today buy order should block: {ok2} {npos2}"
            # 3) Fresh 14:55 snap empty + expired morning BREAKOUT (cancel=1030) ALLOWED!
            _write_json(d4b.SNAPSHOT_JSON, {"broker_online": True, "account_id": "18890995", "date": "2026-12-15", "updated_at": "2026-12-15 14:55:01", "account": {"available": 200000.0}, "positions": [], "orders": [], "deals": []})
            _write_json(d4b.PROD_SIGNAL_PATH, _morning_payload(buy={"BUY_MODE": "BREAKOUT", "BUY_CODE": "000001.SZ", "BUY_CANCEL_HHMM": 1030}))
            ok3, npos3, _av3 = d4b.check_account_empty("2026-12-15", require_today_snapshot=True)
            assert ok3 and npos3 == 0, f"Expired morning BREAKOUT must NOT block 14:55 TAIL_DIRECT: {ok3} {npos3}"
            # 4) Active un-expired BREAKOUT (cancel=1500) still blocked
            _write_json(d4b.PROD_SIGNAL_PATH, _morning_payload(buy={"BUY_MODE": "BREAKOUT", "BUY_CODE": "000001.SZ", "BUY_CANCEL_HHMM": 1500}))
            ok4, npos4, _av4 = d4b.check_account_empty("2026-12-15", require_today_snapshot=True)
            assert not ok4, f"Unexpired BREAKOUT must block: {ok4} {npos4}"
        finally:
            d4b.PORTFOLIO_JSON, d4b.SNAPSHOT_JSON, d4b.PROD_SIGNAL_PATH = orig_port, orig_snap, orig_sig


def test_13_r3_p1_3_tail_direct_partial_fill_chase_no_double_buy():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload())
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        env["avail"] = 200000.0
        ns["on_timer"](ctx)
        env["hhmmss"] = 145502
        # ref=28.50 -> max_ok=28.93; ask1=27.72 -> 2% cage=28.27 < max_ok; BUY_CASH_RATIO=0.50 -> budget=100000
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "open": 29.48, "high": 30.08, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:02"}
        _write_json(tp / "daily_order_signal.json", _tail_payload(ref=28.50, extra_buy={"BUY_CASH_RATIO": 0.50}))
        os.utime(tp / "daily_order_signal.json", (2000000005, 2000000005))
        ns["on_timer"](ctx)
        slot = ns["_get_buy_slot"]("601579.SH", is_basket=False)
        assert len(env["sent"]) == 1 and slot["pre_bury_shares"] == env["sent"][0]["vol"] and slot["pre_bury_budget"] > 0.0
        first_vol = env["sent"][0]["vol"]
        assert 3000 <= first_vol <= 3600, f"Expected 50% cash (~3500sh), got {first_vol}"
        half_vol = (first_vol // 200) * 100
        # Partial fill half_vol, ask jumps to 28.60 (> sent_limit_px=28.27 and <= max_ok=28.93) -> trigger chase cancel
        env["orders"] = [{"code": "601579", "status": 55, "tag": ns["BUY_TAG"], "oid": "B1", "vol": first_vol, "traded": half_vol, "px": env["sent"][0]["px"], "side": 48}]
        env["positions"] = [{"code": "601579", "vol": half_vol, "can": 0}]
        env["avail"] = 200000.0 - first_vol * env["sent"][0]["px"]
        env["hhmmss"] = 145510
        env["ticks"]["601579.SH"] = {"lastPrice": 28.55, "lastClose": 29.30, "open": 29.48, "high": 30.08, "askPrice": [28.60], "bidPrice": [28.55], "timetag": "20261215 14:55:10"}
        ns["on_timer"](ctx)
        assert "B1" in env["cancels"] and slot["chase_pending"]
        # B1 settles to 53 (partial cancel), remaining cash temporarily unthawed (10000) -> waits!
        env["orders"] = [{"code": "601579", "status": 53, "tag": ns["BUY_TAG"], "oid": "B1", "vol": first_vol, "traded": half_vol, "px": env["sent"][0]["px"], "side": 48}]
        env["avail"] = 10000.0
        env["hhmmss"] = 145512; ns["on_timer"](ctx)
        assert slot["chase_pending"] and len(env["sent"]) == 1, "Must wait for cash thaw before chasing!"
        # Cash thaws -> chase sends ONLY remaining budget (~half_vol), NOT another full 3500 shares!
        env["avail"] = 200000.0 - half_vol * env["sent"][0]["px"]
        env["hhmmss"] = 145513; ns["on_timer"](ctx)
        env["hhmmss"] = 145515; ns["on_timer"](ctx)
        assert len(env["sent"]) == 2
        total_vol = half_vol + env["sent"][1]["vol"]
        assert total_vol <= first_vol, f"Double-buy detected! first={first_vol}, half={half_vol}, chase={env['sent'][1]['vol']}"


def test_14_r3_p1_4_config_blocked_not_cleared_by_tail_reload():
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        _write_json(tp / "daily_order_signal.json", _morning_payload())
        ns, env, ctx = _load_qmt_env(tp, dry_run=False)
        ns["on_timer"](ctx)
        ns["_G_STATE"]["config_blocked"] = True
        ns["_G_STATE"]["config_errors"] = ["manual_block"]
        env["hhmmss"] = 145502
        env["ticks"]["601579.SH"] = {"lastPrice": 27.70, "lastClose": 29.30, "open": 29.48, "high": 30.08, "askPrice": [27.72], "bidPrice": [27.70], "timetag": "20261215 14:55:02"}
        _write_json(tp / "daily_order_signal.json", _tail_payload())
        os.utime(tp / "daily_order_signal.json", (2000000006, 2000000006))
        ns["on_timer"](ctx)
        assert ns["_G_STATE"]["config_blocked"] is True and len(env["sent"]) == 0, "Tail reload must NEVER clear pre-existing config_blocked!"


def main():
    tests = [
        test_01_hot_reload_and_restart_idempotency,
        test_02_p0_1_morning_sell_no_rolling_duplicate,
        test_03_p0_2_stale_morning_basket_and_cancel_reset,
        test_04_p0_3_transient_parse_and_broker_retry,
        test_05_p0_4_cold_start_clock_skew_and_nonempty_block,
        test_06_p0_5_1459_auction_red_guard_missing_lastclose_and_chase,
        test_07_p0_6_offline_block_and_dryrun_after_sell,
        test_08_close_1345_not_zt_full_lifecycle,
        test_09_p1_9_plan_a_10cm_yield_preopen_margin,
        test_10_mac_scanner_emitter_intraday_and_v24_guard,
        test_11_r3_p0_1_own_cancel_not_54_retry_and_true_ext_54_retries,
        test_12_r3_p0_2_scanner_empty_guard_stale_snap_and_expired_breakout,
        test_13_r3_p1_3_tail_direct_partial_fill_chase_no_double_buy,
        test_14_r3_p1_4_config_blocked_not_cleared_by_tail_reload,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"=== ALL {len(tests)}/{len(tests)} QMT V25.1 + s_duli_4b STRESS TESTS PASS ===")


if __name__ == "__main__":
    main()

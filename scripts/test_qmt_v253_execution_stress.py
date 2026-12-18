#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_qmt_v253_execution_stress.py — QMT V25.3 Execution Microstructure, Linked BREAKOUT Swap,
3 Guardrails, 5 Hidden Live-Trading Pits & 8-Point Foolproofing Stress Test Suite.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
S4_DIST = SIM_DIR / "qmt" / "v25_modular" / "dist" / "s4_bigqmt_autojson_executor.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_v24_param_block as renderer  # noqa: E402
import v231_auto_signal_json_emitter as emitter  # noqa: E402


class MockObj:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class MockCtx:
    def __init__(self, env):
        self.env = env
        self.subscribed = []

    def set_account(self, aid):
        self.env["account_set"] = aid

    def run_time(self, fn, interval, start):
        self.env["run_time"] = (fn, interval, start)

    def subscribe_quote(self, code, period="tick", count=1, callback=None):
        self.subscribed.append(code)

    def get_full_tick(self, codes):
        return {c: self.env["ticks"][c] for c in codes if c in self.env["ticks"]}

    def get_market_data_ex(self, fields, codes, period="5m", count=48, dividend_type="none"):
        fn = self.env.get("market_data_fn")
        if fn is not None:
            return fn(fields, codes, period, count, dividend_type)
        return self.env.get("bars_5m", {})


def _make_tick(last, pre_close, op=None, bid1=None, bid2=None, bid3=None, bid5=None,
               ask1=None, bidv1=500, askv1=500, high=None, vol=10000, amt=None,
               tt="20261218 09:30:05", extra=None):
    op_v = last if op is None else op
    b1 = round(last - 0.01, 2) if bid1 is None else bid1
    b2 = round(b1 - 0.02, 2) if bid2 is None else bid2
    b3 = round(b2 - 0.02, 2) if bid3 is None else bid3
    b5 = round(b3 - 0.04, 2) if bid5 is None else bid5
    a1 = round(last + 0.01, 2) if ask1 is None else ask1
    tk = {
        "lastPrice": last,
        "lastClose": pre_close,
        "open": op_v,
        "high": max(last, op_v) if high is None else high,
        "volume": vol,
        "amount": (vol * 100.0 * last) if amt is None else amt,
        "bidPrice": [b1, b2, b3, round((b3 + b5) / 2.0, 2), b5],
        "askPrice": [a1, round(a1 + 0.02, 2), round(a1 + 0.04, 2), round(a1 + 0.06, 2), round(a1 + 0.08, 2)],
        "bidVol": [bidv1, 400, 400, 400, 400],
        "askVol": [askv1, 400, 400, 400, 400],
        "timetag": tt,
    }
    if extra:
        tk.update(extra)
    return tk


def _load_env(overrides=None, trade_date="2026-12-18", dry_run=False, auto_json=False, delete_keys=()):
    src = S4_DIST.read_text(encoding="gb18030")
    env = {
        "hhmmss": 92530,
        "today": trade_date,
        "online": True,
        "avail": 250000.0,
        "frozen": 0.0,
        "positions": [],
        "orders": [],
        "deals": [],
        "ticks": {},
        "sent": [],
        "cancels": [],
        "logs": [],
        "bars_5m": {},
        "oid_seq": 0,
    }
    ns = {}

    def get_trade_detail_data(aid, kind, dtype):
        if not env["online"]:
            return []
        if dtype == "ACCOUNT":
            return [MockObj(m_strAccountID=aid, m_dAvailable=env["avail"], m_dFrozenCash=env["frozen"])]
        if dtype == "POSITION":
            return [
                MockObj(m_strInstrumentID=p["code"], m_nVolume=p["vol"], m_nCanUseVolume=p["can"])
                for p in env["positions"]
            ]
        if dtype == "ORDER":
            return list(env["orders"])
        if dtype == "DEAL":
            return list(env["deals"])
        return []

    def passorder(op, ord_type, aid, code, pr_type, px, vol, strat, quick, remark, ctx):
        env["oid_seq"] += 1
        oid = f"O{env['oid_seq']}"
        rec = {"oid": oid, "op": op, "code": code, "px": px, "vol": vol, "tag": remark, "hhmmss": env["hhmmss"]}
        env["sent"].append(rec)
        if env.get("auto_add_live_order", True):
            env["orders"].append(MockObj(
                m_strInstrumentID=code.split(".")[0],
                m_nOrderStatus=50,
                m_strOrderSysID=oid,
                m_strRemark=remark,
                m_nOpType=op,
                m_dLimitPrice=px,
                m_nVolumeTotalOriginal=vol,
                m_nVolumeTraded=0,
                m_dTradedPrice=0.0,
                m_dTradeAmount=0.0,
            ))
        return oid

    def cancel(oid, aid, kind, ctx):
        env["cancels"].append((oid, env["hhmmss"]))
        if env.get("auto_cancel_status", True):
            for o in env["orders"]:
                if getattr(o, "m_strOrderSysID", "") == oid:
                    o.m_nOrderStatus = 54
        return True

    ns["get_trade_detail_data"] = get_trade_detail_data
    ns["passorder"] = passorder
    ns["cancel"] = cancel
    exec(compile(src, str(S4_DIST), "exec"), ns)
    ns["DRY_RUN"] = dry_run
    ns["AUTO_JSON_ENABLED"] = auto_json
    ns["TRADE_DATE"] = trade_date
    ns["LOG_MIRROR_PATH"] = ""
    ns["BRIDGE_DIR"] = ""
    if overrides:
        ns.update(overrides)
    for dk in delete_keys:
        ns.pop(dk, None)

    ns["_today_str"] = lambda: env["today"]
    ns["_hhmmss_int"] = lambda: int(env["hhmmss"])

    def _tsec():
        h = int(env["hhmmss"])
        return (h // 10000) * 3600 + ((h % 10000) // 100) * 60 + (h % 100)

    ns["_trading_now_sec"] = _tsec
    orig_log = ns["_log"]

    def _cap_log(msg):
        env["logs"].append(str(msg))
        buf = io.StringIO()
        with redirect_stdout(buf):
            orig_log(msg)

    ns["_log"] = _cap_log
    ctx = MockCtx(env)
    ns["init"](ctx)
    return ns, env, ctx


def test_01_sentinel_clock_and_task_card():
    # A. Missing end sentinel -> immediate 0.1s config_blocked
    ns, env, ctx = _load_env(delete_keys=("_PARAM_BLOCK_END_GUARD",))
    assert ns["_G_STATE"]["config_blocked"] is True
    assert any("参数块损坏" in ln or "HARD BLOCK" in ln for ln in env["logs"])

    # B. Missing required param key -> config_blocked
    ns2, env2, _ = _load_env(delete_keys=("SELL_LINKED_BO_WARN_PCT",))
    assert ns2["_G_STATE"]["config_blocked"] is True
    assert any("SELL_LINKED_BO_WARN_PCT" in ln for ln in env2["logs"])

    # C. Clock drift relaxed to 8.0s: 5.0s PASS, 9.5s FAIL
    ns3, env3, _ = _load_env(overrides={
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "600103.SH",
        "BUY_TRIGGER_PX": 4.20, "BUY_LIMIT_PX": 4.40,
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 49.00,
        "SELL_LINKED_BO_WARN_PCT": 1.0,
    })
    assert ns3["_G_STATE"]["config_blocked"] is False
    assert any("[今日任务卡]" in ln and "BREAKOUT条件联动" in ln for ln in env3["logs"]), env3["logs"]
    # Verify renderer handles S4 & V24 cleanly
    out_s4 = renderer.render_block({"TRADE_DATE": "2026-12-18", "SELL_OPEN_DELAY_SEC": 15, "SELL_OPEN_INIT_LEVEL": "bid1", "SELL_LINKED_BO_WARN_PCT": 1.0}, target="s4")
    assert "_PARAM_BLOCK_START_GUARD" in out_s4 and "_PARAM_BLOCK_END_GUARD" in out_s4
    out_v24 = renderer.render_block({"TRADE_DATE": "2026-12-18", "SELL_OPEN_DELAY_SEC": 15, "SELL_LINKED_BO_WARN_PCT": 1.0}, target="v24")
    assert "SELL_OPEN_DELAY_SEC" not in out_v24
    print("[PASS] Test 01: Param block sentinels, task card banner, and S4/V24 renderer verified.")


def test_02_sell_ladder_a1_b_d_and_no_first_shot_cage():
    # A. Scenario A1 (delay=15, bid1, step=6, hard_floor=45): waits at 09:25:35 & 09:30:14, walks all 4 rungs!
    ns, env, ctx = _load_env(overrides={
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 49.00, "SELL_ZT_PX": 53.90,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 15, "SELL_OPEN_INIT_LEVEL": "bid1",
        "SELL_CHASE_STEP_SEC": 6, "SELL_HARD_FLOOR_SEC": 45,
    })
    env["positions"] = [{"code": "002472", "vol": 5000, "can": 5000}]
    tk = _make_tick(49.55, 49.00, op=49.60, bid1=49.54, bid2=49.50, bid3=49.45, bid5=49.30, ask1=49.58, tt="20261218 09:25:35")
    env["ticks"]["002472.SZ"] = tk
    env["hhmmss"] = 92535
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 0, "A1 must NOT prebury at 09:25:35!"
    env["hhmmss"] = 93014
    tk["timetag"] = "20261218 09:30:14"
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 0, "A1 must wait until 09:30:15!"

    # 09:30:15 -> rung 0 bid1 (49.54)
    env["hhmmss"] = 93015
    tk["timetag"] = "20261218 09:30:15"
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 1 and env["sent"][0]["px"] == 49.54, env["sent"]

    # 09:30:21 (+6s) -> cancel O1; 09:30:23 (+2s thaw) -> rung 1 bid2 (49.50)
    env["hhmmss"] = 93021
    ns["on_timer"](ctx)
    assert len(env["cancels"]) == 1
    env["hhmmss"] = 93023
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 2 and env["sent"][1]["px"] == 49.50, env["sent"]

    # 09:30:29 (+6s) -> cancel O2; 09:30:31 (+2s) -> rung 2 bid5 (49.30)
    env["hhmmss"] = 93029
    ns["on_timer"](ctx)
    env["hhmmss"] = 93031
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 3 and env["sent"][2]["px"] == 49.30, env["sent"]

    # 09:30:37 (+6s) -> cancel O3; 09:30:39 (+2s) -> rung 3 cage_floor (proves old sell_attempts>=3 cap bug FIXED!)
    env["hhmmss"] = 93037
    ns["on_timer"](ctx)
    env["hhmmss"] = 93039
    ns["on_timer"](ctx)
    cage_px = ns["_calc_cage_sell_px"](tk, ns["_calc_dt_px"]("002472.SZ", 49.00))
    assert len(env["sent"]) == 4 and env["sent"][3]["px"] == cage_px, (env["sent"], cage_px)

    # B. Scenario B urgent (delay=3, bid2, step=6, hard_floor=12): hits hard_floor early at 09:30:15!
    ns_b, env_b, ctx_b = _load_env(overrides={
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 49.00, "SELL_ZT_PX": 53.90,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_INIT_LEVEL": "bid2",
        "SELL_CHASE_STEP_SEC": 6, "SELL_HARD_FLOOR_SEC": 12,
    })
    env_b["positions"] = [{"code": "002472", "vol": 5000, "can": 5000}]
    tk_b = _make_tick(49.55, 49.00, op=49.60, bid1=49.54, bid2=49.50, bid3=49.45, bid5=49.30, tt="20261218 09:30:03")
    env_b["ticks"]["002472.SZ"] = tk_b
    env_b["hhmmss"] = 93003
    ns_b["on_timer"](ctx_b)
    assert len(env_b["sent"]) == 1 and env_b["sent"][0]["px"] == 49.50
    env_b["hhmmss"] = 93009
    ns_b["on_timer"](ctx_b)
    env_b["hhmmss"] = 93011
    ns_b["on_timer"](ctx_b)
    assert len(env_b["sent"]) == 2 and env_b["sent"][1]["px"] == 49.30
    # 09:30:15 (only 4s after 09:30:11, but trigger 09:30:03 + 12s = 09:30:15 hard floor!) -> cancels early!
    env_b["hhmmss"] = 93015
    ns_b["on_timer"](ctx_b)
    assert len(env_b["cancels"]) == 2
    env_b["hhmmss"] = 93017
    ns_b["on_timer"](ctx_b)
    assert len(env_b["sent"]) == 3 and env_b["sent"][2]["px"] == cage_px

    # C. Scenario D intraday (10:30 VWAP): shot #1 is bid1, NOT -1.8% cage!
    ns_d, env_d, ctx_d = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00,
        "SELL_1030_VWAP_CUT": True, "SELL_CHASE_STEP_SEC": 6,
    })
    env_d["positions"] = [{"code": "002651", "vol": 2000, "can": 2000}]
    tk_d = _make_tick(20.10, 20.00, op=20.50, bid1=20.09, bid2=20.06, bid5=19.95, vol=1000, amt=2050000.0, tt="20261218 10:30:01")
    env_d["ticks"]["002651.SZ"] = tk_d
    env_d["hhmmss"] = 103001
    ns_d["on_timer"](ctx_d)
    assert len(env_d["sent"]) == 1 and env_d["sent"][0]["px"] == 20.09, f"Intraday 10:30 must start at bid1=20.09, got {env_d['sent']}"
    print("[PASS] Test 02: Scenarios A1/B/D sell ladder pricing, 4-rung walk, hard-floor 12s, and zero first-shot cage dump verified.")


def test_03_scenario_c_breakout_linked_swap_and_expiry():
    # Case 3A: Trigger when BUY_CODE enters <= 1.0% of BUY_TRIGGER_PX (and > open * 1.003), then rolling buy!
    ns, env, ctx = _load_env(overrides={
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "600103.SH",
        "BUY_TRIGGER_PX": 4.20, "BUY_LIMIT_PX": 4.40, "BUY_CANCEL_HHMM": 1030,
        "BUY_SWAP_INCREMENTAL": True, "BUY_SWAP_MIN_SLICE_CASH": 10000.0,
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 49.00, "SELL_ZT_PX": 53.90,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_1455_MODE": "NONE",
        "SELL_LINKED_BO_WARN_PCT": 1.0, "SELL_OPEN_INIT_LEVEL": "bid2", "SELL_CHASE_STEP_SEC": 6, "SELL_HARD_FLOOR_SEC": 12,
    })
    env["avail"] = 1000.0
    ns["_G_STATE"]["init_avail_cash"] = 1000.0
    env["positions"] = [{"code": "002472", "vol": 5000, "can": 5000}]
    env["ticks"]["002472.SZ"] = _make_tick(49.50, 49.00, op=49.60, bid1=49.48, bid2=49.45, tt="20261218 09:30:10")
    env["ticks"]["600103.SH"] = _make_tick(4.02, 4.00, op=4.00, ask1=4.03, tt="20261218 09:30:10")
    env["hhmmss"] = 93010
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 0, "Must NOT blind-sell old pos when BO is 4.3% below trigger!"
    assert any("[BREAKOUT盯盘中]" in ln and "当前涨" in ln and "pp)" in ln for ln in env["logs"]), env["logs"]

    # Sealed ZT on BUY_CODE -> must NOT dump old pos!
    env["ticks"]["600103.SH"] = _make_tick(4.40, 4.00, op=4.05, bid1=4.40, ask1=0.0, askv1=0, tt="20261218 09:35:00")
    env["hhmmss"] = 93500
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 0, "Must NOT dump old pos when BUY_CODE is already sealed ZT!"

    # Now BUY_CODE reaches 4.16 (<= 1.0% from 4.20, and > open 4.00*1.003=4.012) -> arms linked sell!
    env["ticks"]["600103.SH"] = _make_tick(4.16, 4.00, op=4.00, ask1=4.17, tt="20261218 09:42:00")
    env["ticks"]["002472.SZ"]["timetag"] = "20261218 09:42:00"
    env["hhmmss"] = 94200
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 1 and env["sent"][0]["op"] == 24 and env["sent"][0]["px"] == 49.45
    assert ns["_G_STATE"]["sell_single"]["linked_bo_armed"] is True

    # Partial sell fills 2000 shares -> avail rises by 98900, BUY_CODE hits 4.20 -> immediate rolling buy!
    env["positions"] = [{"code": "002472", "vol": 3000, "can": 3000}]
    env["orders"][0].m_nOrderStatus = 55
    env["orders"][0].m_nVolumeTraded = 2000
    env["avail"] = 99900.0
    env["ticks"]["600103.SH"] = _make_tick(4.20, 4.00, op=4.00, ask1=4.21, tt="20261218 09:42:03")
    env["ticks"]["002472.SZ"]["timetag"] = "20261218 09:42:03"
    env["hhmmss"] = 94203
    ns["on_timer"](ctx)
    buys = [s for s in env["sent"] if s["op"] == 23]
    assert len(buys) == 1 and buys[0]["code"] == "600103.SH", env["sent"]

    # Case 3B: Expiry after cancel_hhmm (1030) -> zero sells, old pos continues holding!
    ns_e, env_e, ctx_e = _load_env(overrides={
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "600103.SH",
        "BUY_TRIGGER_PX": 4.20, "BUY_LIMIT_PX": 4.40, "BUY_CANCEL_HHMM": 1030,
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 49.00, "SELL_ZT_PX": 53.90,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_1455_MODE": "NONE", "SELL_LINKED_BO_WARN_PCT": 1.0,
    })
    env_e["positions"] = [{"code": "002472", "vol": 5000, "can": 5000}]
    env_e["ticks"]["002472.SZ"] = _make_tick(49.50, 49.00, op=49.60, tt="20261218 10:31:00")
    env_e["ticks"]["600103.SH"] = _make_tick(4.18, 4.00, op=4.00, tt="20261218 10:31:00")
    env_e["hhmmss"] = 103100
    ns_e["on_timer"](ctx_e)
    assert len(env_e["sent"]) == 0, "Expired linked BO must NOT sell old pos!"
    assert any("[BREAKOUT联动到期]" in ln for ln in env_e["logs"]), env_e["logs"]
    print("[PASS] Test 03: Scenario C BREAKOUT linked swap, sealed-ZT protection, pure-% heartbeat, and 10:30 expiry verified.")


def test_04_pit1_15s_thaw_and_pit2_restart_and_pit3_145630():
    # Pit #1: 15s cash thaw lag after old pos clears -> swap gate holds at t=12s, opens at t=15s when cash arrives
    ns, env, ctx = _load_env(overrides={
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00, "BUY_OPEN_PRE_BURY": False,
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 49.00, "SELL_0925_CUT_BELOW": 9999.0,
    })
    env["avail"] = 1000.0
    ns["_G_STATE"]["init_avail_cash"] = 1000.0
    ns["_G_STATE"]["swap_saw_old_pos"] = True
    ns["_G_STATE"]["swap_old_est_proceeds"] = 240000.0
    ns["_G_STATE"]["swap_zero_streak"] = 3
    env["positions"] = []
    env["hhmmss"] = 93010
    g0 = ns["_evaluate_swap_gate"](ctx, 93010, "002651.SZ")
    assert g0 == (False, False, False)
    env["hhmmss"] = 93023  # +13s (> old 12s, < new 20s!) -> STILL waits!
    g13 = ns["_evaluate_swap_gate"](ctx, 93023, "002651.SZ")
    assert g13 == (False, False, False), f"Pit#1 failed: opened prematurely at 13s: {g13}"
    env["avail"] = 245000.0
    env["hhmmss"] = 93025  # +15s cash arrives -> immediately opens!
    g15 = ns["_evaluate_swap_gate"](ctx, 93025, "002651.SZ")
    assert g15 == (True, True, False)

    # Pit #1b: _wait_buy_retry_thaw holds for 14s (< 15s) and releases at 15s
    sl = ns["_new_buy_slot"]()
    assert ns["_wait_buy_retry_thaw"](sl, 1000.0, 50000.0, 34200) is True
    assert ns["_wait_buy_retry_thaw"](sl, 1000.0, 50000.0, 34214) is True
    assert ns["_wait_buy_retry_thaw"](sl, 1000.0, 50000.0, 34215) is False

    # Pit #2: Mid-day restart at 11:00 backfills 5m bars -> recovers reopen_cnt=2 & zt_at_1030=True!
    ns2, env2, ctx2 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00,
        "SELL_1430_ZHA_BAN_RUN": True, "SELL_1430_REQUIRE_1030_ZT": True,
    })
    ns2["_G_STATE"]["start_hhmmss"] = 110000
    env2["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    env2["bars_5m"] = {
        "002651.SZ": [
            {"time": "20261218093500", "close": 22.00, "high": 22.00, "volume": 1000, "amount": 2200000.0},
            {"time": "20261218094500", "close": 21.50, "high": 22.00, "volume": 1000, "amount": 2150000.0},  # reopen 1
            {"time": "20261218103000", "close": 22.00, "high": 22.00, "volume": 1000, "amount": 2200000.0},  # zt at 1030!
            {"time": "20261218104500", "close": 21.60, "high": 22.00, "volume": 1000, "amount": 2160000.0},  # reopen 2
        ]
    }
    env2["ticks"]["002651.SZ"] = _make_tick(21.40, 20.00, op=21.80, high=22.00, vol=5000, amt=10900000.0, tt="20261218 11:00:05")
    env2["hhmmss"] = 110005
    ns2["on_timer"](ctx2)
    ss2 = ns2["_G_STATE"]["sell_single"]
    assert ss2["bar5m_reopen_cnt"] == 2 and ss2["zt_at_1030"] is True and ss2["vwap_checked_1030"] is True
    assert len(env2["sent"]) == 1, "Backfilled reopen_cnt=2 + below VWAP must trigger V23.2 s_3to4 sell!"

    # Pit #3: 14:56:30 force unfreeze + 14:56:42 retry if broker dropped first cancel -> 14:57:01 closing auction dt_floor
    ns3, env3, ctx3 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00,
        "SELL_1455_MODE": "CLOSE_NOT_ZT", "SELL_CHASE_STEP_SEC": 6,
    })
    env3["auto_cancel_status"] = False  # Simulate broker dropping first cancel!
    env3["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    tk3 = _make_tick(19.50, 20.00, op=20.00, bid1=19.49, bid2=19.46, bid5=19.35, tt="20261218 14:55:02")
    env3["ticks"]["002651.SZ"] = tk3
    env3["hhmmss"] = 145502
    ns3["on_timer"](ctx3)
    assert len(env3["sent"]) == 1
    env3["hhmmss"] = 145630
    tk3["timetag"] = "20261218 14:56:30"
    ns3["on_timer"](ctx3)
    assert len(env3["cancels"]) == 1 and env3["cancels"][0][1] == 145630, env3["cancels"]
    # Simulate order still stuck active at 14:56:42 -> retry cancel fires!
    env3["auto_cancel_status"] = True
    env3["hhmmss"] = 145642
    tk3["timetag"] = "20261218 14:56:42"
    ns3["on_timer"](ctx3)
    assert len(env3["cancels"]) == 2 and env3["cancels"][1][1] == 145642, env3["cancels"]
    # 14:57:01 closing auction -> dt_floor = 18.00
    env3["hhmmss"] = 145701
    tk3["timetag"] = "20261218 14:57:01"
    ns3["on_timer"](ctx3)
    assert env3["sent"][-1]["px"] == 18.00
    print("[PASS] Test 04: Pit#1 (15s thaw), Pit#2 (midday 5m backfill), and Pit#3 (14:56:30 unfreeze + 14:56:42 retry) verified.")


def test_05_pit5_ex_div_and_emitter_profiles():
    # A. Runtime ex-dividend auto-rescale in 04_sell_guard.py (20% drop from 20.00 -> 16.00)
    ns, env, ctx = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00,
        "SELL_0925_CUT_BELOW": 19.00, "SELL_PRE_LIMIT_TP_PX": 21.50,
    })
    env["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    env["ticks"]["002651.SZ"] = _make_tick(16.20, 16.00, op=16.20, tt="20261218 09:25:35")
    env["hhmmss"] = 92535
    ns["on_timer"](ctx)
    assert ns["SELL_PRE_CLOSE"] == 16.00 and ns["SELL_ZT_PX"] == 17.60
    assert ns["SELL_0925_CUT_BELOW"] == 15.20 and ns["SELL_PRE_LIMIT_TP_PX"] == 17.20
    assert any("[EX_DIV_AUTO_RESCALE]" in ln for ln in env["logs"])

    # B. Emitter Pit #5: ex-div auto-rescale + manual active strategy hydration
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        tsp = tp / "tsp.json"
        tsp.write_text(json.dumps({
            "trade_date": "2026-12-18",
            "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_2to3",
            "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00, "SELL_0925_CUT_BELOW": 19.00, "SELL_PRE_LIMIT_TP_PX": 21.60,
        }), encoding="utf-8")
        snap_ed = {"date": "2026-12-18", "positions": [{"code": "002651.SZ", "volume": 1000, "can_use": 1000, "pre_close": 16.00}]}
        s_ed, m_ed = emitter.build_sell_params("2026-12-18", sell_plan_path=tsp, snapshot=snap_ed)
        assert s_ed["SELL_PRE_CLOSE"] == 16.00 and s_ed["SELL_ZT_PX"] == 17.60 and s_ed["SELL_0925_CUT_BELOW"] == 15.20
        assert "ex_div_rescaled" in m_ed

        # Manual active position hydration when tomorrow_sell_plan.json is missing
        pf_p = tp / "pf.json"
        pf_p.write_text(json.dumps({
            "accounts": {"a_share": {"positions": [{"code": "600103.SH", "strategy_id": "s_3to4", "buy_date": "2026-12-17"}]}}
        }), encoding="utf-8")
        snap_m = {"date": "2026-12-18", "positions": [{"code": "600103.SH", "volume": 5000, "can_use": 5000, "pre_close": 4.00}]}
        s_hyd, m_hyd = emitter.build_sell_params(
            "2026-12-18", sell_plan_path=tp / "missing.json", snapshot=snap_m,
            portfolio_state_path=pf_p, prev_signal_path=tp / "no_sig.json",
        )
        assert s_hyd["SELL_CODE"] == "600103.SH" and s_hyd["SELL_STRATEGY"] == "s_3to4"
        assert m_hyd.get("auto_hydrated_manual_active") is True

    # C. Emitter W4D tightening + BREAKOUT linked swap + differentiated chase + V25.3 profiles
    # C1: 20cm does NOT yield to non-S BREAKOUT (s_1to2)
    b1 = emitter.default_buy_params()
    b1.update({"BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "600103.SH", "BUY_TRIGGER_PX": 4.20, "BUY_LIMIT_PX": 4.40})
    s1 = emitter.default_sell_params()
    s1.update({"SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 30.00})
    b1, s1, pm1, sm1 = emitter.apply_0925_conditional_yield(
        b1, s1, {"strategy": "s_1to2", "tier": "1to2_B", "score": 80}, {"has_sell_plan": True, "strategy": "s_20cm_l4_v11"},
        trade_date="2026-12-18", held_override={"code": "301208.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-17", "prev_ret": 0.02, "pre_close": 30.00},
    )
    assert sm1["yield_action"] == "NO_YIELD_20CM_NON_S_BREAKOUT" and b1["BUY_MODE"] == "NONE"

    # C2: 20cm DOES yield via YIELD_BREAKOUT_LINKED (NO 9999.0!) to S-tier 3to4_S(>=102)
    b2 = emitter.default_buy_params()
    b2.update({"BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "600103.SH", "BUY_TRIGGER_PX": 4.20, "BUY_LIMIT_PX": 4.40})
    s2 = emitter.default_sell_params()
    s2.update({"SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 30.00, "SELL_1455_MODE": "CLOSE_NOT_ZT"})
    b2, s2, pm2, sm2 = emitter.apply_0925_conditional_yield(
        b2, s2, {"strategy": "s_3to4", "tier": "3to4_S(>=102)", "score": 105}, {"has_sell_plan": True, "strategy": "s_20cm_l4_v11"},
        trade_date="2026-12-18", held_override={"code": "301208.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-17", "prev_ret": 0.02, "pre_close": 30.00},
    )
    assert sm2["yield_action"] == "YIELD_BREAKOUT_LINKED"
    assert s2["SELL_0925_CUT_BELOW"] == 0.0 and s2["SELL_LINKED_BO_WARN_PCT"] == 1.0 and s2["SELL_1455_MODE"] == "CLOSE_NOT_ZT"

    # C3: V25.4 3-tier profiles: A1 pure(3s+bid1 uptrend cap=60) / A0 weak(prebury) / B2 normal swap(3s+bid1 cap=15) / B1 near-ZT swap(3s bid3 cap=0) / A1 BO swap(cap=15)
    s_a1, m_a1 = emitter.apply_v253_sell_execution_profile(
        emitter.default_buy_params(),
        {**emitter.default_sell_params(), "SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm"},
        {}, {"strategy": "s_20cm_l4_v11"}, "2026-12-18", open_ret_hint=0.01,
    )
    assert s_a1["SELL_OPEN_DELAY_SEC"] == 3 and s_a1["SELL_OPEN_UPTREND_MAX_SEC"] == 60 and s_a1["SELL_OPEN_INIT_LEVEL"] == "bid1" and s_a1["SELL_HARD_FLOOR_SEC"] == 30
    s_a2, _ = emitter.apply_v253_sell_execution_profile(
        emitter.default_buy_params(),
        {**emitter.default_sell_params(), "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_4to5"},
        {}, {"strategy": "s_4to5"}, "2026-12-18", open_ret_hint=-0.02,
    )
    assert s_a2["SELL_OPEN_DELAY_SEC"] == 0 and s_a2["SELL_OPEN_UPTREND_MAX_SEC"] == 0 and s_a2["SELL_OPEN_INIT_LEVEL"] == "prebury"
    # B1 near-ZT urgent swap (new buy open >= +7% or within 3% of limit-up -> uptrend=0, bid3, hard_floor=12)
    s_b1, m_b1 = emitter.apply_v253_sell_execution_profile(
        {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_5ban", "BUY_OPEN_REF_PX": 10.75, "BUY_LIMIT_PX": 11.00},
        {**emitter.default_sell_params(), "SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm"},
        {"strategy": "s_5ban", "open_pct": 0.075}, {"strategy": "s_20cm_l4_v11"}, "2026-12-18",
    )
    assert s_b1["SELL_OPEN_DELAY_SEC"] == 3 and s_b1["SELL_OPEN_UPTREND_MAX_SEC"] == 0 and s_b1["SELL_OPEN_INIT_LEVEL"] == "bid3" and s_b1["SELL_HARD_FLOOR_SEC"] == 12
    # B2 normal swap (new buy open < +7% -> 3s + bid1 uptrend cap=15, hard_floor=18)
    s_b2, m_b2 = emitter.apply_v253_sell_execution_profile(
        {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_OPEN_REF_PX": 10.10, "BUY_LIMIT_PX": 11.00},
        {**emitter.default_sell_params(), "SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm"},
        {"strategy": "s_2to3", "open_pct": 0.01}, {"strategy": "s_20cm_l4_v11"}, "2026-12-18",
    )
    assert s_b2["SELL_OPEN_DELAY_SEC"] == 3 and s_b2["SELL_OPEN_UPTREND_MAX_SEC"] == 15 and s_b2["SELL_OPEN_INIT_LEVEL"] == "bid1" and s_b2["SELL_HARD_FLOOR_SEC"] == 18
    # A1 non-linked BREAKOUT swap -> cap=15
    s_bo, _ = emitter.apply_v253_sell_execution_profile(
        {**emitter.default_buy_params(), "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2"},
        {**emitter.default_sell_params(), "SELL_CODE": "600103.SH", "SELL_STRATEGY": "s_1to2", "SELL_LINKED_BO_WARN_PCT": -1.0},
        {"strategy": "s_1to2"}, {"strategy": "s_1to2"}, "2026-12-18", open_ret_hint=-0.01,
    )
    assert s_bo["SELL_OPEN_DELAY_SEC"] == 3 and s_bo["SELL_OPEN_UPTREND_MAX_SEC"] == 15 and s_bo["SELL_OPEN_INIT_LEVEL"] == "bid1"
    print("[PASS] Test 05: Pit#5 ex-div rescale, manual active hydration, W4D tightening, and V25.4 A0/A1/B1/B2/C emitter profiles verified.")


def test_06_guardrails_and_foolproofing_hard_locks():
    # A. Multi-instance duplicate-order hard lock inside _send_order
    ns, env, ctx = _load_env(overrides={
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    env["orders"].append(MockObj(
        m_strInstrumentID="002651", m_nOrderStatus=50, m_strOrderSysID="EXT_INST_1",
        m_strRemark=ns["BUY_TAG"], m_nOpType=23, m_dLimitPrice=10.15, m_nVolumeTotalOriginal=1000, m_nVolumeTraded=0,
    ))
    ok_dup = ns["_send_order"](ctx, True, "002651.SZ", 10.15, 1000, "dup_test", tag=ns["BUY_TAG"])
    assert ok_dup is False and len(env["sent"]) == 0
    assert any("[防双实例重单拦截]" in ln for ln in env["logs"])

    # B. ST 5% tick upperLimit/lowerLimit priority + dirty tick glitch filter + odd-lot guard + slippage warning + guard heartbeat
    ns2, env2, ctx2 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 0.0,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 6.5,
    })
    env2["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    # ST 5% limits in tick -> upper=21.00, lower=19.00
    tk_st = _make_tick(20.50, 20.00, op=20.20, tt="20261218 09:35:00", extra={"upperLimit": 21.00, "lowerLimit": 19.00})
    assert ns2["_resolve_eff_zt_cap"]("002651.SZ", 0.0, tk_st) == 21.00
    assert ns2["_resolve_eff_dt_floor"]("002651.SZ", 20.00, tk_st) == 19.00

    # Corrupt glitch tick (last=25.00 outside [19.00, 21.00]) -> filtered! guard_armed stays False!
    tk_bad = _make_tick(25.00, 20.00, op=20.20, high=25.00, tt="20261218 09:36:00", extra={"upperLimit": 21.00, "lowerLimit": 19.00})
    env2["ticks"]["002651.SZ"] = tk_bad
    env2["hhmmss"] = 93600
    ns2["on_timer"](ctx2)
    assert ns2["_G_STATE"]["sell_single"]["guard_armed"] is False
    assert any("[DIRTY_TICK_FILTER]" in ln for ln in env2["logs"])

    # Valid holding tick -> emits pure-% [守卫心跳]
    env2["ticks"]["002651.SZ"] = tk_st
    env2["hhmmss"] = 93700
    ns2["on_timer"](ctx2)
    assert any("[守卫心跳]" in ln and "当前涨" in ln for ln in env2["logs"])

    # Slippage warning (> 0.5% adverse) via deal_callback
    ns2["_G_STATE"]["sell_single"]["sell_trigger_ref_px"] = 20.50
    ns2["deal_callback"](ctx2, {"m_strAccountID": "18890995", "m_strTradeDate": "20261218", "m_strInstrumentID": "002651",
                                "m_nVolume": 1000, "m_dPrice": 20.10, "m_dTradeAmount": 20100.0, "m_nOpType": 24, "m_strRemark": ns2["SELL_TAG"]})
    assert any("[SLIPPAGE_WARN]" in ln for ln in env2["logs"])

    # Partial odd-lot (<100 shares when can_sell < tot) -> blocked without sending doomed order!
    ns3, env3, ctx3 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 20.00,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_INIT_LEVEL": "bid2",
    })
    env3["positions"] = [{"code": "002651", "vol": 140, "can": 40}]
    env3["ticks"]["002651.SZ"] = _make_tick(19.80, 20.00, op=19.80, tt="20261218 09:30:05")
    env3["hhmmss"] = 93005
    ns3["on_timer"](ctx3)
    assert len(env3["sent"]) == 0 and any("[零股残余提醒]" in ln for ln in env3["logs"])
    print("[PASS] Test 06: Multi-instance dup lock, ST tick limits, dirty-tick filter, odd-lot guard, heartbeat, and slippage warn verified.")


def test_07_redteam_p0_p1_regressions():
    # P0-1: High-open s_3to4 (open=10.63, trigger=10.65 <= 10.63*1.003=10.6619) hitting 10.65 MUST fire linked BO sell!
    ns, env, ctx = _load_env(overrides={
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "600103.SH",
        "BUY_TRIGGER_PX": 10.65, "BUY_LIMIT_PX": 11.00, "BUY_CANCEL_HHMM": 1030,
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 49.00,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_1455_MODE": "NONE", "SELL_LINKED_BO_WARN_PCT": 1.0,
    })
    env["positions"] = [{"code": "002472", "vol": 1000, "can": 1000}]
    env["ticks"]["002472.SZ"] = _make_tick(49.50, 49.00, op=49.50, tt="20261218 09:31:00")
    env["ticks"]["600103.SH"] = _make_tick(10.65, 10.00, op=10.63, ask1=10.66, tt="20261218 09:31:00")
    env["hhmmss"] = 93100
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 1 and env["sent"][0]["op"] == 24 and ns["_G_STATE"]["sell_single"]["linked_bo_armed"] is True

    # P0-2: Corrupt first-frame lastClose=10.00 when last=20.20 MUST NOT rescale SELL_PRE_CLOSE or paralyze sell guard!
    ns2, env2, ctx2 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00,
        "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    env2["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    env2["ticks"]["002651.SZ"] = _make_tick(20.20, 10.00, op=20.10, tt="20261218 09:31:00")
    env2["hhmmss"] = 93100
    ns2["on_timer"](ctx2)
    assert ns2["SELL_PRE_CLOSE"] == 20.00 and ns2["_G_STATE"]["sell_single"]["ex_div_warned"] is False
    # Subsequent valid tick at 14:55:02 MUST sell normally!
    env2["ticks"]["002651.SZ"] = _make_tick(20.20, 20.00, op=20.10, tt="20261218 14:55:02")
    env2["hhmmss"] = 145502
    ns2["on_timer"](ctx2)
    assert len(env2["sent"]) == 1 and env2["sent"][0]["op"] == 24

    # P1-2: Missing 10:30 bar in 5m backfill MUST NOT set vwap_checked_1030/zt_at_1030 from 10:35 bar!
    ns3, env3, ctx3 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 22.00,
        "SELL_1430_ZHA_BAN_RUN": True, "SELL_1430_REQUIRE_1030_ZT": True,
    })
    ns3["_G_STATE"]["start_hhmmss"] = 110000
    env3["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    env3["bars_5m"] = {
        "002651.SZ": [
            {"time": "20261218102500", "close": 21.50, "high": 21.60, "volume": 1000, "amount": 2150000.0},
            {"time": "20261218103500", "close": 22.00, "high": 22.00, "volume": 1000, "amount": 2200000.0},
        ]
    }
    env3["ticks"]["002651.SZ"] = _make_tick(21.40, 20.00, op=21.20, tt="20261218 11:00:05")
    env3["hhmmss"] = 110005
    ns3["on_timer"](ctx3)
    assert ns3["_G_STATE"]["sell_single"]["vwap_checked_1030"] is False and ns3["_G_STATE"]["sell_single"]["zt_at_1030"] is False

    # P1-3: 57-reject resend to cage_floor MUST advance sell_rung_idx to last rung & set sell_hard_floor_used=True (no regression to bid2!)
    ns4, env4, ctx4 = _load_env(overrides={
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_INIT_LEVEL": "bid1",
        "SELL_CHASE_STEP_SEC": 6, "SELL_HARD_FLOOR_SEC": 45,
    })
    env4["positions"] = [{"code": "002651", "vol": 1000, "can": 1000}]
    tk4 = _make_tick(20.50, 20.00, op=20.50, bid1=20.49, bid2=20.46, bid5=20.30, tt="20261218 09:30:03")
    env4["ticks"]["002651.SZ"] = tk4
    env4["hhmmss"] = 93003
    ns4["on_timer"](ctx4)
    assert len(env4["sent"]) == 1 and env4["sent"][0]["px"] == 20.49
    # Simulate 57 reject on O1
    env4["orders"][0].m_nOrderStatus = 57
    env4["hhmmss"] = 93005
    tk4["timetag"] = "20261218 09:30:05"
    ns4["on_timer"](ctx4)
    cage4 = ns4["_calc_cage_sell_px"](tk4, ns4["_calc_dt_px"]("002651.SZ", 20.00))
    assert len(env4["sent"]) == 2 and env4["sent"][1]["px"] == cage4
    assert ns4["_G_STATE"]["sell_single"]["sell_hard_floor_used"] is True
    assert ns4["_G_STATE"]["sell_single"]["sell_rung_idx"] == 3
    # 6s later (09:30:11 cancel -> 09:30:13 resend): MUST stay at cage_floor, NEVER regress to bid2 (20.46)!
    env4["hhmmss"] = 93011
    ns4["on_timer"](ctx4)
    env4["hhmmss"] = 93013
    ns4["on_timer"](ctx4)
    assert env4["sent"][-1]["px"] == cage4, f"Regressed from cage_floor to passive rung: {env4['sent']}"
    print("[PASS] Test 07: All Red-Team P0-1, P0-2, P1-2, P1-3 regression tests verified.")


def test_08_phase3_production_switches():
    import tempfile
    import json
    import s45_eod_closeout as s45
    import v231_auto_signal_json_emitter as em
    import duli_4b_tail_scanner as d4b
    import astock_intraday_check as ic

    # 8.1 s45 --auto-park-manual: unplanned >=100 writes manual_astock2_park; <100 odd-lot does NOT; existing plan untouched
    with tempfile.TemporaryDirectory() as td_s:
        bdir = Path(td_s)
        eod_tmp = Path(td_s) / "eod_done"
        data_tmp = Path(td_s) / "data"
        data_tmp.mkdir()
        pf_tmp = Path(td_s) / "pf.json"
        (bdir / "live_account_snapshot.json").write_text(json.dumps({
            "date": "2026-12-17", "broker_online": True, "account_id": "18890995",
            "positions": [{"code": "600103", "volume": 1000, "can_use": 0, "last_price": 4.50}],
        }), encoding="utf-8")
        res_p = s45.run_eod_closeout(trade_date="2026-12-17", dry_run=False, bridge_dir=bdir, auto_park_manual=True, eod_done_dir=eod_tmp, data_dir=data_tmp, pf_path=pf_tmp)
        pl_p = bdir / "tomorrow_sell_plan.json"
        assert pl_p.exists() and res_p["auto_park_manual"]["written"] is True
        pl = json.loads(pl_p.read_text(encoding="utf-8"))
        assert pl["plan_date"] == "2026-12-18" and pl["SELL_CODE"] == "600103.SH"
        assert pl["strategy"] == "manual_astock2_park" and pl["yield_on_any_buy"] is True
        assert pl["buy_date"] == "2026-12-17" and pl["SELL_1455_MODE"] == "NONE" and pl["SELL_0925_CUT_BELOW"] == 0.0

        # P0-1 regression: active short-term s_duli_4b position MUST NOT be hijacked into manual_astock2_park!
        bdir_st = Path(td_s) / "short_term"
        bdir_st.mkdir()
        data_st = Path(td_s) / "data_st"
        data_st.mkdir()
        (data_st / "s_duli4b_active_pos.json").write_text(json.dumps({"positions": [{"code6": "002651", "buy_date": "2026-12-17"}]}), encoding="utf-8")
        (bdir_st / "live_account_snapshot.json").write_text(json.dumps({
            "date": "2026-12-17", "broker_online": True, "account_id": "18890995",
            "positions": [{"code": "002651", "volume": 1000, "can_use": 0, "last_price": 20.00}],
        }), encoding="utf-8")
        res_st = s45.run_eod_closeout(trade_date="2026-12-17", dry_run=False, bridge_dir=bdir_st, auto_park_manual=True, eod_done_dir=eod_tmp, data_dir=data_st, pf_path=pf_tmp)
        assert (not (bdir_st / "tomorrow_sell_plan.json").exists()) and res_st["auto_park_manual"] is None

        # Odd-lot only (<100 shares) -> must NOT write tomorrow_sell_plan.json
        bdir2 = Path(td_s) / "odd"
        bdir2.mkdir()
        (bdir2 / "live_account_snapshot.json").write_text(json.dumps({
            "date": "2026-12-17", "broker_online": True, "account_id": "18890995",
            "positions": [{"code": "600103", "volume": 40, "can_use": 40, "last_price": 4.50}],
        }), encoding="utf-8")
        res_odd = s45.run_eod_closeout(trade_date="2026-12-17", dry_run=False, bridge_dir=bdir2, auto_park_manual=True, eod_done_dir=eod_tmp, data_dir=data_tmp, pf_path=pf_tmp)
        assert (not (bdir2 / "tomorrow_sell_plan.json").exists()) and res_odd["auto_park_manual"] is None

    # 8.2 Emitter manual_astock2_park blacklist (OPEN_DIRECT/BASKET only), Tue-Fri s_1to2 BREAKOUT warn=0.0, PrevZT keep
    park_ov = {"code": "600103.SH", "strategy": "manual_astock2_park", "yield_on_any_buy": True, "buy_date": "2026-12-16", "prev_ret": 0.02, "pre_close": 4.50}
    # Monday s_1to2 OPEN_DIRECT -> BLOCKED
    b_m = {"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000001.SZ"}
    s_m = em.default_sell_params()
    b_m, s_m, pm_m, sm_m = em.apply_0925_conditional_yield(b_m, s_m, {"strategy": "s_1to2"}, {}, "2026-12-18", held_override=park_ov)
    assert b_m["BUY_MODE"] == "NONE" and sm_m["yield_action"] == "NO_YIELD_MANUAL_PARK_BLACKLIST"
    # s_fangong BASKET & s_duli_20cm OPEN_DIRECT -> BLOCKED
    for blk_mode, blk_s in (("BASKET", "s_fangong"), ("OPEN_DIRECT", "s_duli_20cm")):
        bx, sx, _, smx = em.apply_0925_conditional_yield(
            {"BUY_MODE": blk_mode, "BUY_STRATEGY": blk_s, "BUY_CODE": "300001.SZ", "BUY_BASKET": ["300001.SZ"]},
            em.default_sell_params(), {"strategy": blk_s}, {}, "2026-12-18", held_override=park_ov,
        )
        assert bx["BUY_MODE"] == "NONE" and smx["yield_action"] == "NO_YIELD_MANUAL_PARK_BLACKLIST"
    # Tue-Fri s_1to2 BREAKOUT -> ALLOWED with SELL_LINKED_BO_WARN_PCT == 0.0!
    b_bo = {"BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000001.SZ", "BUY_TRIGGER_PX": 10.50}
    s_bo = em.default_sell_params()
    b_bo, s_bo, pm_bo, sm_bo = em.apply_0925_conditional_yield(b_bo, s_bo, {"strategy": "s_1to2"}, {}, "2026-12-18", held_override=park_ov)
    s_bo, sm_bo = em.apply_v253_sell_execution_profile(b_bo, s_bo, pm_bo, sm_bo, "2026-12-18")
    assert b_bo["BUY_MODE"] == "BREAKOUT" and s_bo["SELL_LINKED_BO_WARN_PCT"] == 0.0 and sm_bo["v253_sell_profile"] == "C_BREAKOUT_LINKED_TOUCH0_BID2"
    # s_3to4 BREAKOUT -> ALLOWED with SELL_LINKED_BO_WARN_PCT == 1.0
    b_34 = {"BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "000001.SZ", "BUY_TRIGGER_PX": 10.65}
    s_34 = em.default_sell_params()
    b_34, s_34, pm_34, sm_34 = em.apply_0925_conditional_yield(b_34, s_34, {"strategy": "s_3to4"}, {}, "2026-12-18", held_override=park_ov)
    assert b_34["BUY_MODE"] == "BREAKOUT" and s_34["SELL_LINKED_BO_WARN_PCT"] == 1.0
    # PrevZT (10cm >= 9.5%) -> KEEP_ZT_MANUAL_PARK protects park; non-ZT yields!
    park_zt = dict(park_ov, prev_ret=0.100)
    b_zt, s_zt, _, sm_zt = em.apply_0925_conditional_yield(
        {"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "000001.SZ"},
        em.default_sell_params(), {"strategy": "s_2to3"}, {}, "2026-12-18", held_override=park_zt,
    )
    assert b_zt["BUY_MODE"] == "NONE" and sm_zt["yield_action"] == "KEEP_ZT_MANUAL_PARK"
    b_ok, s_ok, _, sm_ok = em.apply_0925_conditional_yield(
        {"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "000001.SZ"},
        em.default_sell_params(), {"strategy": "s_2to3"}, {}, "2026-12-18", held_override=park_ov,
    )
    assert b_ok["BUY_MODE"] == "OPEN_DIRECT" and s_ok["SELL_0925_CUT_BELOW"] == 9999.0 and s_ok["SELL_LINKED_BO_WARN_PCT"] == -1.0

    # 8.3 QMT SELL_LINKED_BO_WARN_PCT=0.0 exact trigger touch vs -1.0 OFF
    ns0, env0, ctx0 = _load_env(overrides={
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "600103.SH",
        "BUY_TRIGGER_PX": 10.50, "BUY_LIMIT_PX": 11.00, "BUY_CANCEL_HHMM": 1130,
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 49.00,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_1455_MODE": "NONE", "SELL_LINKED_BO_WARN_PCT": 0.0,
    })
    env0["positions"] = [{"code": "002472", "vol": 1000, "can": 1000}]
    env0["ticks"]["002472.SZ"] = _make_tick(49.50, 49.00, op=49.50, tt="20261218 09:35:00")
    env0["ticks"]["600103.SH"] = _make_tick(10.48, 10.00, op=10.10, ask1=10.49, tt="20261218 09:35:00")
    env0["hhmmss"] = 93500
    ns0["on_timer"](ctx0)
    assert len(env0["sent"]) == 0, "warn_pct=0.0 must NOT sell before exact trigger touch"
    env0["ticks"]["600103.SH"] = _make_tick(10.50, 10.00, op=10.10, ask1=10.51, tt="20261218 09:35:05")
    env0["hhmmss"] = 93505
    ns0["on_timer"](ctx0)
    assert len(env0["sent"]) == 1 and env0["sent"][0]["op"] == 24 and ns0["_G_STATE"]["sell_single"]["linked_bo_armed"] is True

    # 8.4 duli_4b_tail_scanner manual_park swap gate (can_use>0 pass, T+0 block, PrevZT block, DT block) + QMT 14:54 hot-reload
    plan_ok = {"plan_date": "2026-12-18", "SELL_CODE": "600103.SH", "strategy": "manual_astock2_park", "yield_on_any_buy": True, "buy_date": "2026-12-17", "SELL_PRE_CLOSE": 4.50}
    snap_ok = {"date": "2026-12-18", "updated_at": "2026-12-18 14:54:40", "broker_online": True, "account_id": "18890995", "positions": [{"code": "600103", "volume": 2000, "can_use": 2000}], "orders": [], "deals": []}
    q_ok = {"600103": {"price": 4.55, "open": 4.52, "prev_close": 4.50, "bid1_vol": 500}}
    ok_s, info_s, rsn_s = d4b.check_manual_park_swap_candidate(today_str="2026-12-18", require_today_snapshot=True, snap_override=snap_ok, plan_override=plan_ok, quotes_override=q_ok, prev_ret_override=0.01)
    assert ok_s and info_s["qcode"] == "600103.SH", f"Expected eligible swap, got {ok_s} {rsn_s}"
    # T+0 can_use=0 -> BLOCKED
    snap_t0 = dict(snap_ok, positions=[{"code": "600103", "volume": 2000, "can_use": 0}])
    ok_t0, _, rsn_t0 = d4b.check_manual_park_swap_candidate(today_str="2026-12-18", require_today_snapshot=True, snap_override=snap_t0, plan_override=plan_ok, quotes_override=q_ok, prev_ret_override=0.01)
    assert (not ok_t0) and "T0_CAN_USE_ZERO" in rsn_t0
    # PrevZT -> BLOCKED
    ok_zt2, _, rsn_zt2 = d4b.check_manual_park_swap_candidate(today_str="2026-12-18", require_today_snapshot=True, snap_override=snap_ok, plan_override=plan_ok, quotes_override=q_ok, prev_ret_override=0.10)
    assert (not ok_zt2) and "PREV_ZT_PROTECTED" in rsn_zt2
    # Sealed DT -> BLOCKED
    q_dt = {"600103": {"price": 4.05, "open": 4.50, "prev_close": 4.50, "bid1_vol": 0}}
    ok_dt, _, rsn_dt = d4b.check_manual_park_swap_candidate(today_str="2026-12-18", require_today_snapshot=True, snap_override=snap_ok, plan_override=plan_ok, quotes_override=q_dt, prev_ret_override=0.01)
    assert (not ok_dt) and "PARK_SEALED_DT" in rsn_dt

    # Build FORCE_1454_SWAP payload and hot-reload inside QMT V25.3
    mock_res = {
        "switch_state": "ON", "account_empty": False, "manual_park_swap_ok": True, "manual_park_swap": info_s,
        "top_pick": {"code": "002651", "name": "TEST4B", "now_px": 19.60, "prev_close": 20.00, "now_pct": -2.0, "real_turn_pct": 55.0, "q_dt": "2026-12-18"},
        "mkt_amt_t1_t": 1.55, "mkt_amt_ratio_20d": 1.02,
    }
    pl_swap = d4b.build_tail_signal_payload(mock_res, trade_date="2026-12-18", gen_cst="2026-12-18 14:54:50", allow_swap_manual_park=True)
    assert pl_swap and pl_swap["buy"]["BUY_SWAP_INCREMENTAL"] is True and pl_swap["sell"]["SELL_1455_MODE"] == "FORCE_1454_SWAP"
    with tempfile.TemporaryDirectory() as td_q:
        sig_p = Path(td_q) / "daily_order_signal.json"
        cons_p = str(Path(td_q) / "v25_consumed_test.json")
        sig_p.write_text(json.dumps(pl_swap, ensure_ascii=False), encoding="utf-8")
        # T+0 can_use=0 blocked by QMT hot-reload!
        ns_t0, env_t0, ctx_t0 = _load_env(overrides={"AUTO_JSON_ENABLED": True, "AUTO_JSON_PATH": str(sig_p), "AUTO_JSON_STATE_PATH": cons_p, "BUY_MODE": "NONE", "SELL_CODE": ""})
        ns_t0["_G_STATE"]["auto_json_resolved"] = True
        env_t0["positions"] = [{"code": "600103", "vol": 2000, "can": 0}]
        env_t0["hhmmss"] = 145451
        assert ns_t0["_try_load_auto_json_tail"](ctx_t0, ns_t0["_G_STATE"]) is False
        assert any("T0_CAN_USE_ZERO" in ln for ln in env_t0["logs"])
        # Sellable can_use=2000 -> hot-reloads BOTH sell & buy -> sells park at 14:54:51 -> cash arrives -> buys s_duli_4b!
        ns_sw, env_sw, ctx_sw = _load_env(overrides={"AUTO_JSON_ENABLED": True, "AUTO_JSON_PATH": str(sig_p), "AUTO_JSON_STATE_PATH": cons_p, "BUY_MODE": "NONE", "SELL_CODE": ""})
        ns_sw["_G_STATE"]["auto_json_resolved"] = True
        env_sw["positions"] = [{"code": "600103", "vol": 2000, "can": 2000}]
        env_sw["avail"] = 1000.0
        env_sw["ticks"]["600103.SH"] = _make_tick(4.55, 4.50, op=4.52, bid1=4.54, bid2=4.53, tt="20261218 14:54:51")
        env_sw["ticks"]["002651.SZ"] = _make_tick(19.60, 20.00, op=20.10, ask1=19.61, tt="20261218 14:54:51")
        env_sw["hhmmss"] = 145451
        assert ns_sw["_try_load_auto_json_tail"](ctx_sw, ns_sw["_G_STATE"]) is True
        ns_sw["on_timer"](ctx_sw)
        assert len(env_sw["sent"]) == 1 and env_sw["sent"][0]["op"] == 24 and env_sw["sent"][0]["code"] == "600103.SH"
        # Park sells out completely & proceeds arrive
        env_sw["positions"] = []
        env_sw["orders"][0].m_nOrderStatus = 56
        env_sw["orders"][0].m_nTradedVolume = 2000
        env_sw["orders"][0].m_dTradedAmount = 9060.0
        env_sw["deals"].append(type("D", (), {"m_strInstrumentID": "600103", "m_nOpType": 24, "m_nOffsetFlag": 49, "m_nVolume": 2000, "m_dTradeAmount": 9060.0, "m_strRemark": ns_sw["SELL_TAG"]})())
        env_sw["avail"] = 10060.0
        env_sw["hhmmss"] = 145453
        env_sw["ticks"]["002651.SZ"]["timetag"] = "20261218 14:54:53"
        ns_sw["on_timer"](ctx_sw)
        env_sw["hhmmss"] = 145454
        env_sw["ticks"]["002651.SZ"]["timetag"] = "20261218 14:54:54"
        ns_sw["on_timer"](ctx_sw)
        assert any(o["op"] == 23 and o["code"] == "002651.SZ" for o in env_sw["sent"]), f"Expected TAIL_DIRECT buy after swap sell, sent={env_sw['sent']}"

    # 8.5 Intraday check manual_astock2_park & --broadcast-pct-only scrubber (zero bare yuan prices)
    assert "manual_astock2_park" in ic.STRATEGY_INTRADAY_RULES
    adv_pk = ic.build_strategy_intraday_hint("manual_astock2_park", {"code": "600103", "pct": 1.2, "open_pct": 0.5, "prev_close": 4.50, "now": 4.55, "open": 4.52, "zt_price": 4.95, "dt_price": 4.05, "bid1_vol": 100, "ask1_vol": 100})
    assert adv_pk and "4.55" not in adv_pk[0] and "4.50" not in adv_pk[0]
    scrubbed = ic._scrub_bare_prices_pct_only("🚨[S6.0] 现价19.60<涨停22.00，跌停封死(18.00元) 涨幅+5.20%")
    assert "19.60" not in scrubbed and "22.00" not in scrubbed and "18.00" not in scrubbed and "+5.20%" in scrubbed
    # Traffic light human summary zero bare prices
    hs = em.build_human_summary("2026-12-18", {"BUY_MODE": "NONE"}, {}, {"rd049_light": "绿灯", "d4b_tail_traffic_light": "YELLOW_WAIT", "d4b_tail_traffic_label": "黄灯等待(1只洁净4板候选)"}, {"sell_plan_note": "无卖出"})
    assert "尾盘四板=YELLOW_WAIT" in hs

    # 8.6 Red-Team Phase 3 P0-2, P1-1, P1-2, P1-3, P2-1/P2-2 regressions
    # P0-2: same_code (OPEN_DIRECT & BASKET) MUST suppress BUY_MODE to NONE!
    b_sc, s_sc, _, sm_sc = em.apply_0925_conditional_yield(
        {"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "600103.SH"},
        em.default_sell_params(), {"strategy": "s_3to4"}, {}, "2026-12-18", held_override=park_ov,
    )
    assert b_sc["BUY_MODE"] == "NONE" and sm_sc["yield_action"] == "NO_BUY_SAME_CODE_HOLD"
    b_scb, _, _, sm_scb = em.apply_0925_conditional_yield(
        {"BUY_MODE": "BASKET", "BUY_STRATEGY": "s_2to3", "BUY_BASKET": ["600103.SH", "000001.SZ"]},
        em.default_sell_params(), {"strategy": "s_2to3"}, {}, "2026-12-18", held_override=park_ov,
    )
    assert b_scb["BUY_MODE"] == "NONE" and sm_scb["yield_action"] == "NO_BUY_SAME_CODE_HOLD"
    # P1-3: implicit manual_astock2_park (without yield_on_any_buy) + missing prev_ret fail-closed KEEP_ZT_MANUAL_PARK
    with tempfile.TemporaryDirectory() as td_imp:
        pl_imp = Path(td_imp) / "tomorrow_sell_plan.json"
        pl_imp.write_text(json.dumps({"plan_date": "2026-12-18", "SELL_CODE": "999999.SH", "SELL_STRATEGY": "s_5ban", "strategy": "manual_astock2_park", "buy_date": "2026-12-16"}), encoding="utf-8")
        s_imp, sm_imp = em.build_sell_params("2026-12-18", sell_plan_path=pl_imp)
        assert sm_imp["strategy"] == "manual_astock2_park"
        b_imp, s_imp, _, sm_imp = em.apply_0925_conditional_yield(
            {"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "000001.SZ"},
            s_imp, {"strategy": "s_2to3"}, sm_imp, "2026-12-18", sell_plan_path=pl_imp,
        )
        assert b_imp["BUY_MODE"] == "NONE" and sm_imp["yield_action"] == "KEEP_ZT_MANUAL_PARK"
    # P1-2: partial T+0 & cold-start morning buy deal blocked by _is_broker_ready_for_1454_swap_safe
    ns_p12, env_p12, _ = _load_env()
    env_p12["positions"] = [{"code": "600103", "vol": 2000, "can": 1000}]
    ok_pf, rsn_pf = ns_p12["_is_broker_ready_for_1454_swap_safe"]("600103.SH")
    assert (not ok_pf) and "T0_PARTIAL_FROZEN" in rsn_pf
    env_p12["positions"] = [{"code": "600103", "vol": 2000, "can": 2000}]
    env_p12["deals"].append(type("D", (), {"m_strInstrumentID": "000001", "m_nOpType": 23, "m_nOffsetFlag": 48, "m_nVolume": 1000, "m_strRemark": ns_p12["BUY_TAG"]})())
    ok_mb, rsn_mb = ns_p12["_is_broker_ready_for_1454_swap_safe"]("600103.SH")
    assert (not ok_mb) and "HAS_MORNING_BUY_DEAL" in rsn_mb
    # P1-1: scrubber preserves 10:30 / 13:15 / 3.5pp / 2000万 while removing bare prices; JSON stripper drops bare keys
    sc_chk = ic._scrub_bare_prices_pct_only("10:30连破4根 >=13:15回撤>=3.5pp >2000万 现10.52>开10.10 限价=11.20(穿价10.99)")
    assert "10:30" in sc_chk and "13:15" in sc_chk and "3.5pp" in sc_chk and "2000万" in sc_chk
    assert all(p not in sc_chk for p in ("10.52", "10.10", "11.20", "10.99"))
    j_strip = ic._strip_bare_prices_from_result_json({"code": "600103", "quote": {"now": 4.5, "open": 4.4, "prev_close": 4.3, "high": 4.6, "low": 4.2, "pct": 4.65}, "today_10d_100": {"p_hard": 8.0, "hard_vs_prev_pct": 86.0}, "today_close_below_for_tmr_zt_safe": 7.0, "strategy_advice": ["现价4.50元"]})
    assert "now" not in j_strip["quote"] and "p_hard" not in j_strip["today_10d_100"] and "4.50" not in j_strip["strategy_advice"][0]
    print("[PASS] Test 08: Phase 3 production switches + all Red-Team P0/P1/P2 regressions verified.")


def test_09_v254_open_uptrend_turn_sell():
    # 9a: Rising bid1 at 09:30:03 -> holds through 09:30:06 & 09:30:09 -> turns down at 09:30:12 -> fires immediately
    ns, env, ctx = _load_env(overrides={
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 50.00, "SELL_ZT_PX": 55.00,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60,
        "SELL_OPEN_INIT_LEVEL": "bid1", "SELL_CHASE_STEP_SEC": 6, "SELL_HARD_FLOOR_SEC": 30,
    })
    env["positions"] = [{"code": "002472", "vol": 5000, "can": 5000}]
    for hms, b1 in ((93000, 49.60), (93003, 49.70), (93005, 49.70), (93006, 49.85), (93009, 49.85)):
        env["hhmmss"] = hms
        env["ticks"]["002472.SZ"] = _make_tick(b1 + 0.01, 50.00, op=49.60, bid1=b1, tt=f"20261218 {hms:06d}")
        ns["on_timer"](ctx)
    assert len(env["sent"]) == 0, f"Should hold during 3s bid1 uptrend/flat, got {env['sent']}"
    env["hhmmss"] = 93012
    env["ticks"]["002472.SZ"] = _make_tick(49.81, 50.00, op=49.60, bid1=49.80, tt="20261218 09:30:12")
    ns["on_timer"](ctx)
    assert len(env["sent"]) == 1 and env["sent"][0]["hhmmss"] == 93012 and abs(env["sent"][0]["px"] - 49.80) < 1e-6

    # 9b: Falling bid1 at 09:30:03 -> ZERO hold, sells immediately at 09:30:03
    ns2, env2, ctx2 = _load_env(overrides={
        "SELL_CODE": "600103.SH", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 3.63, "SELL_ZT_PX": 3.99,
        "SELL_0925_CUT_BELOW": 3.64, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60,
        "SELL_OPEN_INIT_LEVEL": "bid1", "SELL_CHASE_STEP_SEC": 6, "SELL_HARD_FLOOR_SEC": 30,
    })
    env2["positions"] = [{"code": "600103", "vol": 10000, "can": 10000}]
    env2["hhmmss"] = 93000
    env2["ticks"]["600103.SH"] = _make_tick(3.60, 3.63, op=3.60, bid1=3.59, tt="20261218 09:30:00")
    ns2["on_timer"](ctx2)
    assert len(env2["sent"]) == 0
    env2["hhmmss"] = 93003
    env2["ticks"]["600103.SH"] = _make_tick(3.56, 3.63, op=3.60, bid1=3.55, tt="20261218 09:30:03")
    ns2["on_timer"](ctx2)
    assert len(env2["sent"]) == 1 and env2["sent"][0]["hhmmss"] == 93003 and abs(env2["sent"][0]["px"] - 3.55) < 1e-6

    # 9c: Continuous uptrend hitting hard cap=15s -> forces sell at 09:30:15
    ns3, env3, ctx3 = _load_env(overrides={
        "SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 30.00, "SELL_ZT_PX": 36.00,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 15,
        "SELL_OPEN_INIT_LEVEL": "bid1",
    })
    env3["positions"] = [{"code": "301208", "vol": 5000, "can": 5000}]
    for hms, b1 in ((93000, 30.00), (93003, 30.10), (93006, 30.20), (93009, 30.30), (93012, 30.40)):
        env3["hhmmss"] = hms
        env3["ticks"]["301208.SZ"] = _make_tick(b1 + 0.02, 30.00, op=30.00, bid1=b1, tt=f"20261218 {hms:06d}")
        ns3["on_timer"](ctx3)
    assert len(env3["sent"]) == 0
    env3["hhmmss"] = 93015
    env3["ticks"]["301208.SZ"] = _make_tick(30.52, 30.00, op=30.00, bid1=30.50, tt="20261218 09:30:15")
    ns3["on_timer"](ctx3)
    assert len(env3["sent"]) == 1 and env3["sent"][0]["hhmmss"] == 93015

    # 9d: Config validation & renderer isolation
    ns_bad, _, _ = _load_env(overrides={"SELL_OPEN_DELAY_SEC": 10, "SELL_OPEN_UPTREND_MAX_SEC": 5})
    errs_bad, _ = ns_bad["_validate_config"]()
    assert any("SELL_OPEN_UPTREND_MAX_SEC" in e for e in errs_bad)
    out_s4 = renderer.render_block({"TRADE_DATE": "2026-12-18", "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60, "SELL_OPEN_INIT_LEVEL": "bid1"}, target="s4")
    assert "SELL_OPEN_UPTREND_MAX_SEC = 60" in out_s4 and "V254_START" in out_s4 and "V254_END" in out_s4
    out_v24 = renderer.render_block({"TRADE_DATE": "2026-12-18", "SELL_OPEN_UPTREND_MAX_SEC": 60}, target="v24")
    assert "SELL_OPEN_UPTREND_MAX_SEC" not in out_v24

    # 9e: SELL_BASKET per-stock independent uptrend state
    ns_b, env_b, ctx_b = _load_env(overrides={
        "SELL_BASKET": ["300011.SZ", "300012.SZ"], "SELL_BASKET_MODE": "OPEN_CLEAR",
        "SELL_BASKET_REF": {"300011.SZ": {"pre_close": 10.0, "zt": 12.0}, "300012.SZ": {"pre_close": 10.0, "zt": 12.0}},
        "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60, "SELL_OPEN_INIT_LEVEL": "bid1",
    })
    env_b["positions"] = [{"code": "300011", "vol": 2000, "can": 2000}, {"code": "300012", "vol": 2000, "can": 2000}]
    env_b["hhmmss"] = 93000
    env_b["ticks"]["300011.SZ"] = _make_tick(10.00, 10.00, op=10.00, bid1=10.00, tt="20261218 09:30:00")
    env_b["ticks"]["300012.SZ"] = _make_tick(10.00, 10.00, op=10.00, bid1=10.00, tt="20261218 09:30:00")
    ns_b["on_timer"](ctx_b)
    env_b["hhmmss"] = 93003
    env_b["ticks"]["300011.SZ"] = _make_tick(9.92, 10.00, op=10.00, bid1=9.91, tt="20261218 09:30:03")   # falling -> sell immediately
    env_b["ticks"]["300012.SZ"] = _make_tick(10.12, 10.00, op=10.00, bid1=10.10, tt="20261218 09:30:03") # rising -> hold!
    ns_b["on_timer"](ctx_b)
    assert [x["code"] for x in env_b["sent"]] == ["300011.SZ"]
    env_b["hhmmss"] = 93009
    env_b["ticks"]["300012.SZ"] = _make_tick(10.06, 10.00, op=10.00, bid1=10.05, tt="20261218 09:30:09") # turn-down -> sell!
    ns_b["on_timer"](ctx_b)
    assert [x["code"] for x in env_b["sent"]] == ["300011.SZ", "300012.SZ"]

    # 9f (P1-1): First tick arrives AFTER ready_hms (09:30:05, no 09:30:00..02 tick) with bid1 > open_px -> MUST hold, then sell on downtick!
    ns_p11, env_p11, ctx_p11 = _load_env(overrides={
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 50.00, "SELL_ZT_PX": 55.00,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60,
        "SELL_OPEN_INIT_LEVEL": "bid1",
    })
    env_p11["positions"] = [{"code": "002472", "vol": 2000, "can": 2000}]
    env_p11["hhmmss"] = 93005
    env_p11["ticks"]["002472.SZ"] = _make_tick(51.20, 50.00, op=50.10, bid1=51.18, tt="20261218 09:30:05")
    ns_p11["on_timer"](ctx_p11)
    assert len(env_p11["sent"]) == 0 and ns_p11["_G_STATE"]["sell_single"]["uptrend_holding"] is True
    env_p11["hhmmss"] = 93009
    env_p11["ticks"]["002472.SZ"] = _make_tick(51.05, 50.00, op=50.10, bid1=51.04, tt="20261218 09:30:09")
    ns_p11["on_timer"](ctx_p11)
    assert len(env_p11["sent"]) == 1 and env_p11["sent"][0]["hhmmss"] == 93009

    # 9g (P1-2): Sell-3 (SELL_PRE_LIMIT_TP_PX) enters uptrend_holding at 09:30:03 then drops BELOW TP at 09:30:06 -> MUST sell immediately (no resting TP_TAG)!
    ns_p12, env_p12, ctx_p12 = _load_env(overrides={
        "SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 30.00, "SELL_ZT_PX": 36.00,
        "SELL_PRE_LIMIT_TP_PX": 31.50, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60,
        "SELL_OPEN_INIT_LEVEL": "bid1",
    })
    env_p12["positions"] = [{"code": "301208", "vol": 2000, "can": 2000}]
    env_p12["hhmmss"] = 93003
    env_p12["ticks"]["301208.SZ"] = _make_tick(31.80, 30.00, op=31.55, bid1=31.78, tt="20261218 09:30:03")
    ns_p12["on_timer"](ctx_p12)
    assert len(env_p12["sent"]) == 0 and ns_p12["_G_STATE"]["sell_single"]["uptrend_holding"] is True
    env_p12["hhmmss"] = 93006
    env_p12["ticks"]["301208.SZ"] = _make_tick(31.40, 30.00, op=31.55, bid1=31.38, tt="20261218 09:30:06")
    ns_p12["on_timer"](ctx_p12)
    assert len(env_p12["sent"]) == 1 and env_p12["sent"][0]["tag"] == ns_p12["SELL_TAG"] and ns_p12["_G_STATE"]["sell_single"]["uptrend_holding"] is False

    # 9h (P1-3): Iron-lock-5 & _validate_config reject cross-field invalid uptrend_max < delay and prebury + uptrend_max > 0
    ok_r1, rsn_r1, _ = ns["_v25_validate_json_payload"]({
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-18", "signal_id": "2026-12-18_test_r1",
        "generated_at_cst": "2026-12-18 09:26:00", "buy": {"BUY_MODE": "NONE"},
        "sell": {"SELL_OPEN_DELAY_SEC": 15, "SELL_OPEN_UPTREND_MAX_SEC": 10},
    }, "2026-12-18")
    assert (not ok_r1) and rsn_r1 == "BAD_SELL_UPTREND_RANGE"
    ok_r2, rsn_r2, _ = ns["_v25_validate_json_payload"]({
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-18", "signal_id": "2026-12-18_test_r2",
        "generated_at_cst": "2026-12-18 09:26:00", "buy": {"BUY_MODE": "NONE"},
        "sell": {"SELL_OPEN_INIT_LEVEL": "prebury", "SELL_OPEN_DELAY_SEC": 0, "SELL_OPEN_UPTREND_MAX_SEC": 30},
    }, "2026-12-18")
    assert (not ok_r2) and rsn_r2 == "BAD_SELL_PREBURY_UPTREND"
    ns_pre, _, _ = _load_env(overrides={"SELL_OPEN_INIT_LEVEL": "prebury", "SELL_OPEN_DELAY_SEC": 0, "SELL_OPEN_UPTREND_MAX_SEC": 30})
    errs_pre, _ = ns_pre["_validate_config"]()
    assert any("prebury" in e for e in errs_pre)

    # 9i (P2-1/P2-2/P2-3): Sealed-ZT immediate ceiling realization + [今日任务卡] +上行60s + emitter open_pct=1.2% guard
    ns_zt, env_zt, ctx_zt = _load_env(overrides={
        "SELL_CODE": "002472.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 50.00, "SELL_ZT_PX": 55.00,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_OPEN_DELAY_SEC": 3, "SELL_OPEN_UPTREND_MAX_SEC": 60,
        "SELL_OPEN_INIT_LEVEL": "bid1",
    })
    assert any("+上行60s" in ln for ln in env_zt["logs"])
    env_zt["positions"] = [{"code": "002472", "vol": 2000, "can": 2000}]
    env_zt["hhmmss"] = 93003
    env_zt["ticks"]["002472.SZ"] = _make_tick(52.00, 50.00, op=50.20, bid1=51.98, tt="20261218 09:30:03")
    ns_zt["on_timer"](ctx_zt)
    assert len(env_zt["sent"]) == 0 and ns_zt["_G_STATE"]["sell_single"]["uptrend_holding"] is True
    env_zt["hhmmss"] = 93008
    env_zt["ticks"]["002472.SZ"] = _make_tick(55.00, 50.00, op=50.20, bid1=55.00, ask1=0.0, tt="20261218 09:30:08", extra={"askVol": [0, 0, 0, 0, 0], "bidVol": [50000, 0, 0, 0, 0]})
    ns_zt["on_timer"](ctx_zt)
    assert len(env_zt["sent"]) == 1 and env_zt["sent"][0]["hhmmss"] == 93008 and ns_zt["_G_STATE"]["sell_single"]["uptrend_holding"] is False

    import v231_auto_signal_json_emitter as em2
    s_u, sm_u = em2.apply_v253_sell_execution_profile(
        {"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "000001.SZ"},
        dict(em2.default_sell_params(), SELL_CODE="002472.SZ", SELL_0925_CUT_BELOW=9999.0),
        {"strategy": "s_2to3", "open_pct": 1.2}, {}, "2026-12-18",
    )
    assert s_u["SELL_OPEN_UPTREND_MAX_SEC"] == 15 and sm_u["v253_sell_profile"] == "B2_SWAP_3S_UPTREND_CAP15"
    print("[PASS] Test 09: V25.4 3s bid1 uptrend hold, downtick fire, immediate drop, cap release, validation, basket & Red-Team P1/P2 regressions verified.")


def main():
    test_01_sentinel_clock_and_task_card()
    test_02_sell_ladder_a1_b_d_and_no_first_shot_cage()
    test_03_scenario_c_breakout_linked_swap_and_expiry()
    test_04_pit1_15s_thaw_and_pit2_restart_and_pit3_145630()
    test_05_pit5_ex_div_and_emitter_profiles()
    test_06_guardrails_and_foolproofing_hard_locks()
    test_07_redteam_p0_p1_regressions()
    test_08_phase3_production_switches()
    test_09_v254_open_uptrend_turn_sell()
    print("\nALL 9 V25.4 EXECUTION STRESS + RED-TEAM + PHASE 3 TESTS PASSED (0 ERRORS)!")


if __name__ == "__main__":
    main()

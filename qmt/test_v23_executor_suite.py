#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
V23.0 CICCWM Big QMT Executor Full Regression & High-Fidelity Sandbox Suite
===========================================================================
Tests:
  sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py

Covers:
  - Static Gates: GBK byte encoding, Python 3.6.8 AST syntax, V22 untouched
  - All 15 Audit Fixes (6 P0 + 5 P1 + 4 P2) + Low-Price 2% Cage + Test Knobs
  - All 8 V23.0 Strategies + Independent 5-Board (9 tracks total)
  - Tomorrow (2026-12-02) 4 Live Candidates (688592, 002197, 000525, 000158)

Strictly offline, zero yfinance, zero edits to v22.
"""

import ast
import io
import json
import math
import os
import sys
import types
from contextlib import redirect_stdout
from datetime import datetime as RealDateTime

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
V23_PATH = os.path.join(BASE_DIR, "v23_bigqmt_semi_auto_executor.py")
V22_PATH = os.path.join(BASE_DIR, "v22_bigqmt_semi_auto_executor.py")
V22_BAK_PATH = os.path.join(BASE_DIR, "_archive", "20261202_v22_bigqmt_semi_auto_executor.py.bak")

with open(V23_PATH, "rb") as _f:
    V23_RAW_BYTES = _f.read()
    V23_SRC = V23_RAW_BYTES.decode("gbk")


def round_half_up_2(val):
    return math.floor(val * 100.0 + 0.5 + 1e-9) / 100.0


class MockObj:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class MockDateTime:
    current_dt = RealDateTime(2026, 12, 2, 9, 26, 0)

    @classmethod
    def now(cls):
        return cls.current_dt

    @classmethod
    def set(cls, y, m, d, hh, mm, ss, us=0):
        cls.current_dt = RealDateTime(y, m, d, hh, mm, ss, us)


class MockBroker:
    """High-fidelity CICCWM Big QMT Broker + A-Share Exchange Sandbox."""

    def __init__(self, avail_cash=100000.0, enforce_cage=True, enforce_star200=True,
                 reject_pre0930=False, freeze_buy_cash=False, enforce_closing_rules=False,
                 enforce_odd_lot_sell=True, pre_freeze_fee_rate=0.0):
        self.avail_cash = float(avail_cash)
        self.enforce_cage = enforce_cage
        self.enforce_star200 = enforce_star200
        self.reject_pre0930 = reject_pre0930
        self.freeze_buy_cash = freeze_buy_cash
        self.enforce_closing_rules = enforce_closing_rules
        self.enforce_odd_lot_sell = enforce_odd_lot_sell
        self.pre_freeze_fee_rate = float(pre_freeze_fee_rate)

        self.positions = {}
        self.orders = []
        self.deals = []
        self.ticks = {}
        self.order_seq = 1000
        self.events = []

    def set_position(self, code, total_vol, can_use_vol=None):
        c6 = code.split(".")[0]
        if can_use_vol is None:
            can_use_vol = total_vol
        self.positions[c6] = {"vol": int(total_vol), "can_use": int(can_use_vol)}

    def add_order_raw(self, code, status, tag="V23_SEMI_AUTO_B", side="BUY", shares=100, limit_px=10.0):
        self.order_seq += 1
        oid = "ORD{0}".format(self.order_seq)
        rec = {
            "oid": oid,
            "code": code,
            "c6": code.split(".")[0],
            "side": side,
            "op_type": 23 if side == "BUY" else 24,
            "pr_type": 11,
            "limit_px": float(limit_px),
            "shares": int(shares),
            "filled_shares": 0,
            "tag": tag,
            "status": int(status),
            "hhmmss": 93000,
            "reject_reason": "",
            "frozen_cash": 0.0,
        }
        self.orders.append(rec)
        return oid

    def set_tick(self, code, last_px, open_px=None, high_px=None, low_px=None,
                 bid1=None, bid1_vol=1000, ask1=None, ask1_vol=1000,
                 amount=10000000.0, volume=10000.0, prev_close=None):
        if open_px is None:
            open_px = last_px
        if high_px is None:
            high_px = max(last_px, open_px)
        if low_px is None:
            low_px = min(last_px, open_px)
        if bid1 is None:
            bid1 = last_px
        if ask1 is None:
            ask1 = last_px
        tk = {
            "lastPrice": float(last_px),
            "open": float(open_px),
            "high": float(high_px),
            "low": float(low_px),
            "bidPrice": [float(bid1), 0.0, 0.0, 0.0, 0.0],
            "bidVol": [float(bid1_vol), 0.0, 0.0, 0.0, 0.0],
            "askPrice": [float(ask1), 0.0, 0.0, 0.0, 0.0],
            "askVol": [float(ask1_vol), 0.0, 0.0, 0.0, 0.0],
            "amount": float(amount),
            "volume": float(volume),
        }
        if prev_close is not None:
            tk["lastClose"] = float(prev_close)
        self.ticks[code] = tk

    def get_trade_detail_data(self, account_id, acc_type, dtype):
        if dtype == "ACCOUNT":
            return [MockObj(m_strAccountID=account_id, m_dAvailable=self.avail_cash)]
        if dtype == "POSITION":
            out = []
            for c6, pv in self.positions.items():
                if pv["vol"] > 0:
                    out.append(MockObj(
                        m_strInstrumentID=c6,
                        m_nVolume=pv["vol"],
                        m_nCanUseVolume=pv["can_use"],
                    ))
            return out
        if dtype == "ORDER":
            return [
                MockObj(
                    m_strInstrumentID=o["c6"],
                    m_nOrderStatus=o["status"],
                    m_strOrderSysID=o["oid"],
                    m_strOrderRef=o.get("ref", ""),
                    m_strRemark=o["tag"],
                    m_strOptName=o.get("opt_name", "限价买入" if o.get("side") == "BUY" else "限价卖出"),
                    m_nVolumeTraded=o.get("filled_shares", 0),
                    m_nVolumeTotalOriginal=o.get("shares", 0),
                    m_dLimitPrice=o.get("limit_px", 0.0),
                    m_dTradedPrice=o.get("fill_px", 0.0),
                    m_dTradeAmount=o.get("fill_amt", 0.0),
                )
                for o in self.orders
            ]
        if dtype == "DEAL":
            return [
                MockObj(
                    m_strInstrumentID=d["c6"],
                    m_nVolume=d["vol"],
                    m_dPrice=d["px"],
                    m_dTradeAmount=d["amt"],
                    m_nOffsetFlag=48 if d["side"] == "BUY" else 49,
                    m_nDirection=48 if d["side"] == "BUY" else 49,
                    m_strRemark=d["tag"],
                    m_strOptName=d["opt_name"],
                    m_strOrderSysID=d["oid"],
                )
                for d in self.deals
            ]
        return []

    def passorder(self, op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        assert isinstance(user_order_id, str) and len(user_order_id) < 24, "userOrderId invalid: " + repr(user_order_id)
        assert ctx is not None, "ContextInfo required as 11th param"
        tag = user_order_id
        self.order_seq += 1
        oid = "ORD{0}".format(self.order_seq)
        c6 = stock_code.split(".")[0]
        now = MockDateTime.now()
        hhmmss = now.hour * 10000 + now.minute * 100 + now.second
        tk = self.ticks.get(stock_code, {})
        is_buy = (op_type == 23)
        status = 50
        reject_reason = ""
        frozen_cash = 0.0

        if self.reject_pre0930 and hhmmss < 93000:
            status = 57
            reject_reason = "pre0930_counter_reject"

        if status != 57 and self.enforce_closing_rules:
            if (113000 < hhmmss < 130000) or hhmmss >= 150000:
                status = 57
                reject_reason = "non_trading_hours"

        if status != 57 and is_buy:
            if self.enforce_star200 and c6.startswith(("688", "689")) and shares < 200:
                status = 57
                reject_reason = "star_market_lt_200_shares"
            elif (not c6.startswith(("688", "689"))) and (shares < 100 or shares % 100 != 0):
                status = 57
                reject_reason = "non_star_invalid_lot"

        req_buy_cash = shares * float(limit_px)
        if self.pre_freeze_fee_rate > 0.0:
            req_buy_cash += max(5.0, req_buy_cash * self.pre_freeze_fee_rate)
        if status != 57 and is_buy and (req_buy_cash > self.avail_cash + 1e-6):
            status = 57
            reject_reason = "insufficient_cash"

        in_closing_auction = (145700 <= hhmmss <= 150000)
        if status != 57 and self.enforce_cage and tk and (not in_closing_auction):
            last_px = float(tk.get("lastPrice", 0) or 0)
            ask1 = float(((tk.get("askPrice") or [0])[0]) or 0)
            bid1 = float(((tk.get("bidPrice") or [0])[0]) or 0)
            if is_buy:
                bench = ask1 if ask1 > 0 else (bid1 if bid1 > 0 else last_px)
                if bench > 0:
                    max_cage = round_half_up_2(max(bench * 1.02, bench + 0.10))
                    if limit_px > max_cage + 1e-6:
                        status = 57
                        reject_reason = "buy_cage_exceeded({0}>{1})".format(limit_px, max_cage)
            else:
                bench = bid1 if bid1 > 0 else (ask1 if ask1 > 0 else last_px)
                if bench > 0:
                    min_cage = round_half_up_2(min(bench * 0.98, bench - 0.10))
                    if limit_px < min_cage - 1e-6:
                        status = 57
                        reject_reason = "sell_cage_below({0}<{1})".format(limit_px, min_cage)

        if status != 57 and (not is_buy):
            pos = self.positions.get(c6, {"vol": 0, "can_use": 0})
            if pos["can_use"] < shares:
                status = 57
                reject_reason = "insufficient_can_use"
            elif self.enforce_odd_lot_sell:
                is_star = c6.startswith(("688", "689"))
                odd_sell = (shares < 200) if is_star else (shares < 100 or shares % 100 != 0)
                if odd_sell and shares != pos["can_use"]:
                    status = 57
                    reject_reason = "odd_lot_sell_must_be_full_can_use"
            if status != 57:
                pos["can_use"] -= shares

        if status != 57 and is_buy and self.freeze_buy_cash:
            frozen_cash = req_buy_cash
            self.avail_cash -= frozen_cash

        rec = {
            "oid": oid,
            "code": stock_code,
            "c6": c6,
            "side": "BUY" if is_buy else "SELL",
            "opt_name": "限价买入" if is_buy else "限价卖出",
            "op_type": op_type,
            "pr_type": pr_type,
            "limit_px": float(limit_px),
            "shares": int(shares),
            "filled_shares": 0,
            "fill_px": 0.0,
            "fill_amt": 0.0,
            "tag": tag,
            "status": status,
            "hhmmss": hhmmss,
            "reject_reason": reject_reason,
            "frozen_cash": frozen_cash,
        }
        self.orders.append(rec)
        self.events.append(("ORDER", rec))
        return oid

    def cancel(self, oid, account_id, acc_type, ctx):
        now = MockDateTime.now()
        hhmmss = now.hour * 10000 + now.minute * 100 + now.second
        if self.enforce_closing_rules and (145700 <= hhmmss <= 150000):
            self.events.append(("CANCEL_REJECTED_1457", oid))
            return False
        for o in self.orders:
            if o["oid"] == oid and o["status"] in (48, 49, 50, 55):
                rem = o["shares"] - o["filled_shares"]
                if o["side"] == "SELL" and rem > 0:
                    pos = self.positions.get(o["c6"])
                    if pos:
                        pos["can_use"] += rem
                elif o["side"] == "BUY" and o.get("frozen_cash", 0.0) > 0:
                    refund = rem * o["limit_px"]
                    self.avail_cash += refund
                    o["frozen_cash"] = 0.0
                o["status"] = 53 if o["filled_shares"] > 0 else 54
                self.events.append(("CANCEL", oid, o["status"]))
                return True
        return False

    def fill_order(self, oid, fill_px=None, partial_shares=None, delay_cash_credit=False):
        for o in self.orders:
            if o["oid"] != oid or o["status"] in (54, 56, 57):
                continue
            rem = o["shares"] - o["filled_shares"]
            qty = rem if partial_shares is None else min(rem, int(partial_shares))
            px = float(fill_px if fill_px is not None else o["limit_px"])
            o["filled_shares"] += qty
            o["fill_amt"] = o.get("fill_amt", 0.0) + qty * px
            o["fill_px"] = o["fill_amt"] / float(o["filled_shares"]) if o["filled_shares"] > 0 else 0.0
            c6 = o["c6"]
            if o["side"] == "BUY":
                if o.get("frozen_cash", 0.0) > 0:
                    diff = qty * (o["limit_px"] - px)
                    self.avail_cash += diff
                    o["frozen_cash"] -= qty * o["limit_px"]
                else:
                    self.avail_cash -= qty * px
                pos = self.positions.setdefault(c6, {"vol": 0, "can_use": 0})
                pos["vol"] += qty
            else:
                if not delay_cash_credit:
                    self.avail_cash += qty * px
                pos = self.positions.get(c6)
                if pos:
                    pos["vol"] -= qty
            o["status"] = 56 if o["filled_shares"] >= o["shares"] else 55
            self.deals.append({
                "c6": c6,
                "code": o["code"],
                "side": o["side"],
                "opt_name": o.get("opt_name", "限价买入" if o["side"] == "BUY" else "限价卖出"),
                "vol": int(qty),
                "px": float(px),
                "amt": float(qty * px),
                "tag": o["tag"],
                "oid": o["oid"],
            })
            self.events.append(("FILL", oid, qty, px, o["status"]))
            return True
        return False

    def release_0925_preorders_at_0930(self):
        for o in self.orders:
            if o["hhmmss"] < 93000 and o["status"] == 50 and self.enforce_cage:
                tk = self.ticks.get(o["code"], {})
                last_px = float(tk.get("lastPrice", 0) or 0)
                ask1 = float((tk.get("askPrice") or [0])[0] or 0)
                bid1 = float((tk.get("bidPrice") or [0])[0] or 0)
                if o["side"] == "BUY":
                    bench = ask1 if ask1 > 0 else last_px
                    max_cage = round_half_up_2(max(bench * 1.02, bench + 0.10))
                    if bench > 0 and o["limit_px"] > max_cage + 1e-6:
                        o["status"] = 57
                        o["reject_reason"] = "0930_release_buy_cage({0}>{1})".format(o["limit_px"], max_cage)
                        if o.get("frozen_cash", 0.0) > 0:
                            self.avail_cash += o["frozen_cash"]
                            o["frozen_cash"] = 0.0
                else:
                    bench = bid1 if bid1 > 0 else last_px
                    min_cage = round_half_up_2(min(bench * 0.98, bench - 0.10))
                    if bench > 0 and o["limit_px"] < min_cage - 1e-6:
                        o["status"] = 57
                        o["reject_reason"] = "0930_release_sell_cage({0}<{1})".format(o["limit_px"], min_cage)
                        pos = self.positions.get(o["c6"])
                        if pos:
                            pos["can_use"] += (o["shares"] - o["filled_shares"])


class MockContextInfo:
    def __init__(self, broker):
        self.broker = broker
        self.account_id = ""
        self.universe = []
        self.subscribed_quotes = []
        self.subscribed_whole = []
        self.timers = []

    def set_account(self, acc):
        self.account_id = acc

    def set_universe(self, subs):
        self.universe = list(subs)

    def subscribe_quote(self, code, period="tick", dividend_type="", count=0, callback=None):
        assert callable(callback), f"BigQMT subscribe_quote requires callable callback, got {callback!r}"
        self.subscribed_quotes.append((code, period, dividend_type, count))

    def subscribe_whole_quote(self, codes, callback=None):
        assert callable(callback), f"BigQMT subscribe_whole_quote requires callable callback, got {callback!r}"
        self.subscribed_whole.append(list(codes))

    def run_time(self, fn_name, interval, start_dt):
        self.timers.append((fn_name, interval, start_dt))

    def get_full_tick(self, codes):
        return {c: self.broker.ticks[c] for c in codes if c in self.broker.ticks}


def load_executor(broker, overrides, init_dt=(2026, 12, 2, 9, 25, 30)):
    MockDateTime.set(*init_dt)
    mod = types.ModuleType("v23_exec_sandbox")
    mod.__dict__["get_trade_detail_data"] = broker.get_trade_detail_data
    mod.__dict__["passorder"] = broker.passorder
    mod.__dict__["cancel"] = broker.cancel
    exec(compile(V23_RAW_BYTES, V23_PATH, "exec"), mod.__dict__)
    mod.__dict__["datetime"] = MockDateTime
    for k, v in overrides.items():
        setattr(mod, k, v)
    ctx = MockContextInfo(broker)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.init(ctx)
    return mod, ctx, buf.getvalue()


def tick_at(mod, ctx, y, m, d, hh, mm, ss):
    MockDateTime.set(y, m, d, hh, mm, ss)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.on_timer(ctx)
    return buf.getvalue()


def run_all_tests(quiet=False):
    results = []

    def record(tid, group, detail):
        results.append({"id": tid, "group": group, "status": "PASS", "detail": detail})
        if not quiet:
            print("[PASS] {0} ({1}): {2}".format(tid, group, detail))

    # --- T00: Static environment, GBK, Py3.6.8 AST, and V22 untouched ---
    first_line = V23_RAW_BYTES.splitlines()[0].decode("ascii")
    assert first_line == "#encoding:gbk"
    assert V23_SRC.encode("gbk") == V23_RAW_BYTES
    for forbidden in ("~", "\uff5e", "\u2014", "\u2013"):
        assert forbidden not in V23_SRC, "Forbidden char found: " + repr(forbidden)
    record("T00a", "StaticEnv", "GBK round-trip byte identical & #encoding:gbk & zero forbidden chars")

    tree = ast.parse(V23_RAW_BYTES)
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), "f-string forbidden in Py3.6.8"
        if hasattr(ast, "NamedExpr"):
            assert not isinstance(node, ast.NamedExpr), "walrus forbidden in Py3.6.8"
        if hasattr(ast, "AnnAssign"):
            assert not isinstance(node, ast.AnnAssign), "ann assign avoided"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            for nm in names:
                assert nm in ("datetime", "math"), "Unexpected import: " + str(nm)
    for i, ln in enumerate(V23_SRC.splitlines(), 1):
        assert not ("round(" in ln and "_round2(" not in ln), "Builtin round() on line " + str(i)
    record("T00b", "StaticEnv", "Python 3.6.8 AST check & stdlib-only & zero builtin round()")

    with open(V22_PATH, "rb") as f1, open(V22_BAK_PATH, "rb") as f2:
        assert f1.read() == f2.read()
    record("T00c", "StaticEnv", "Original v22 untouched and matches _archive backup byte-for-byte")

    # --- T01-T05: Safety locks, Low-price 2% cage, Small-cash & Fixed-shares ---
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-01", "BUY_MODE": "OPEN_DIRECT",
                                    "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 0 and "DATE LOCK" in out
    record("T01", "Safety", "TRADE_DATE mismatch blocks all orders")

    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.0)
    b.add_order_raw("002651.SZ", status=53, tag="V23_SEMI_AUTO_B")
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "OPEN_DIRECT",
                                    "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert len(b.orders) == 1 and "柜台防重单拦截" in out
    record("T02", "Safety", "Counter anti-dup catches status 53 partial-fill-canceled")

    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "OPEN_DIRECT",
                                    "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    tick_at(mod, ctx, 2026, 12, 2, 12, 0, 0)
    assert len(b.orders) == 0
    record("T03", "Safety", "Lunch break silence window blocks trading")

    # Low-price stock 2% cage (2.50 RMB -> buy <= 2.60, sell >= 2.40)
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("000002.SZ", 2.50, open_px=2.50, ask1=2.50, bid1=2.49)
    b.set_position("000003.SZ", 1000, 1000)
    b.set_tick("000003.SZ", 2.50, open_px=2.50, bid1=2.50, ask1=2.51, prev_close=2.60)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000002.SZ", "BUY_OPEN_REF_PX": 2.50, "BUY_LIMIT_PX": 2.75,
        "SELL_CODE": "000003.SZ", "SELL_PRE_CLOSE": 2.60, "SELL_0925_CUT_BELOW": 2.55,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)  # triggers sell first
    b.fill_order(b.orders[0]["oid"], 2.45)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert b.orders[0]["limit_px"] == 2.42 and b.orders[0]["status"] == 50 or b.orders[0]["status"] == 56
    assert b.orders[1]["limit_px"] == 2.58 and b.orders[1]["status"] == 50  # max(2.50*1.018, 2.50+0.08)=2.58 <= 2.60
    record("T04", "LowPriceCage", "Low-price 2.50 RMB buy 2.58 (+0.08) & sell 2.42 (-0.08) zero cage reject")

    # BUY_MAX_CASH & BUY_FIXED_SHARES
    b = MockBroker(avail_cash=100000.0, enforce_star200=True)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.01)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_MAX_CASH": 5000.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 1 and b.orders[0]["shares"] == 200 and b.orders[0]["status"] == 50
    # Fixed shares invalid 100 on STAR rejected before passorder
    b2 = MockBroker(avail_cash=100000.0, enforce_star200=True)
    b2.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.01)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_FIXED_SHARES": 100,
    })
    out2 = tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)
    assert len(b2.orders) == 0 and "<200股" in out2
    # Fixed shares valid 250 on STAR allowed!
    mod2.BUY_FIXED_SHARES = 250
    mod2._G_STATE["buy_single"]["skip_warned"] = False
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 1)
    assert len(b2.orders) == 1 and b2.orders[0]["shares"] == 250 and b2.orders[0]["status"] == 50
    record("T05", "TestKnobs", "BUY_MAX_CASH=5000 buys 200 shares on STAR; BUY_FIXED_SHARES enforces STAR>=200")

    # --- R_P0_1a/b/c: P0.1 BUY_OPEN_PRE_BURY=False default + True 57/54 auto retry (max 2) ---
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_OPEN_PRE_BURY": False,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 0  # BUY_OPEN_PRE_BURY=False waits for 09:30:00!
    b.set_tick("000158.SZ", 19.35, open_px=19.40, ask1=19.35)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 50 and b.orders[0]["limit_px"] == 19.70
    record("R_P0_1a", "P0.1", "BUY_OPEN_PRE_BURY=False waits till 09:30:00 live ask1, zero 09:26 cage reject")

    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_OPEN_PRE_BURY": True,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 19.69  # +1.5% golden cushion!
    b.set_tick("000158.SZ", 19.25, open_px=19.40, ask1=19.25)  # -0.77% smash > -0.5% triggers 57 cage reject
    b.release_0925_preorders_at_0930()
    assert b.orders[0]["status"] == 57
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert len(b.orders) == 2 and b.orders[1]["status"] == 50 and b.orders[1]["limit_px"] == 19.60
    # Verify max 2 retries cap if broker keeps rejecting / canceling
    b.orders[1]["status"] = 54  # unexpected cancel #1 -> retry #2
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)
    assert len(b.orders) == 3 and mod._G_STATE["buy_single"]["retry_cnt"] == 2
    b.orders[2]["status"] = 57  # reject #2 -> hits retry cap (no 4th order!)
    out_cap = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 6)
    assert len(b.orders) == 3 and "已达最大重试次数(2次)" in out_cap and mod._G_STATE["buy_single"]["retry_exhausted"]
    record("R_P0_1b", "P0.1", "BUY_OPEN_PRE_BURY=True recovers 57/54 automatically and stops at max 2 retries")

    # PRE_TP 57/54 recovery (max 2 retries)
    b = MockBroker(avail_cash=10000.0, reject_pre0930=True)
    b.set_position("688592.SH", 1000, 1000)
    b.set_tick("688592.SH", 20.00, open_px=20.00, bid1=19.99)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 57
    # Must NOT retry before 09:30!
    tick_at(mod, ctx, 2026, 12, 3, 9, 27, 0)
    assert len(b.orders) == 1
    b.reject_pre0930 = False
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 1)
    assert len(b.orders) == 2 and b.orders[1]["tag"] == "V23_PRE_TP" and b.orders[1]["status"] == 50
    record("R_P0_1c", "P0.1", "PRE_TP 57 reject at 09:26 waits till 09:30 then auto re-hangs TP_TAG")

    # --- R_P0_2a/b: Gap-up past SELL_PRE_LIMIT_TP_PX cashes in immediately; yizi holds until unseal ---
    b = MockBroker(avail_cash=10000.0)
    b.set_position("002197.SZ", 1000, 1000)
    b.set_tick("002197.SZ", 11.90, open_px=11.90, bid1=11.89, ask1=11.90)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.90, "SELL_ZT_PX": 11.99,
        "SELL_PRE_LIMIT_TP_PX": 11.64, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    out = tick_at(mod, ctx, 2026, 12, 4, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["side"] == "SELL" and b.orders[0]["limit_px"] == 11.69 and "越过止盈线立即兑现" in out
    # Sealed yizi ZT above TP holds, then unseals at 10:15 above TP -> cashes in!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("002197.SZ", 1000, 1000)
    b2.set_tick("002197.SZ", 11.99, open_px=11.99, bid1=11.99, ask1=0.0, ask1_vol=0)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.90, "SELL_ZT_PX": 11.99,
        "SELL_PRE_LIMIT_TP_PX": 11.64, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod2, ctx2, 2026, 12, 4, 9, 26, 0)
    tick_at(mod2, ctx2, 2026, 12, 4, 9, 30, 5)
    assert len(b2.orders) == 0
    b2.set_tick("002197.SZ", 11.90, open_px=11.99, bid1=11.89, ask1=11.90, ask1_vol=50)
    tick_at(mod2, ctx2, 2026, 12, 4, 10, 15, 0)
    assert len(b2.orders) == 1 and b2.orders[0]["limit_px"] == 11.68
    record("R_P0_2", "P0.2", "Gap-up >TP cashes in at cage floor; sealed yizi holds until unseal")

    # --- R_P0_3a/b/c: 14:56:49 cancel-then-sell, TP_TAG re-cancel on slow thaw, DRY_RUN=True log ---
    b = MockBroker(avail_cash=10000.0)
    b.set_position("600001.SH", 1000, 1000)
    b.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 4, 9, 26, 0)
    b.set_tick("600001.SH", 10.99, open_px=10.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_at(mod, ctx, 2026, 12, 4, 14, 55, 0)  # sealed ZT -> holds
    b.set_tick("600001.SH", 10.70, open_px=10.00, bid1=10.69, ask1=10.70, ask1_vol=100)
    tick_at(mod, ctx, 2026, 12, 4, 14, 56, 49)
    assert b.orders[0]["status"] == 54
    tick_at(mod, ctx, 2026, 12, 4, 14, 56, 51)
    assert len(b.orders) == 2 and b.orders[1]["side"] == "SELL" and b.orders[1]["tag"] == "V23_SEMI_AUTO_S"
    record("R_P0_3a", "P0.3", "14:56:49 unseal cancel-TP-then-sell bypasses 14:56:50 cutoff for sell_attempts==0")

    # Slow thaw (TP_TAG remains active after 1st cancel call) -> keeps re-canceling TP_TAG!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("600001.SH", 1000, 1000)
    b2.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 4, 9, 26, 0)
    b2.set_tick("600001.SH", 9.80, open_px=10.00, bid1=9.79)
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 55, 0)
    # Simulate broker slow thaw: restore TP order back to status=50 and can_use=0
    b2.orders[0]["status"] = 50
    b2.positions["600001"]["can_use"] = 0
    out_recan = tick_at(mod2, ctx2, 2026, 12, 4, 14, 55, 2)
    assert "补撤TP_TAG" in out_recan and b2.orders[0]["status"] == 54 and b2.positions["600001"]["can_use"] == 1000
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 55, 4)
    assert len(b2.orders) == 2 and b2.orders[1]["tag"] == "V23_SEMI_AUTO_S"
    record("R_P0_3b", "P0.3", "Slow-thaw TP_TAG gets re-canceled automatically before sending closing sell")

    # DRY_RUN=True step 2 log
    b3 = MockBroker(avail_cash=10000.0)
    b3.set_position("600001.SH", 1000, 1000)
    b3.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    out_hang = tick_at(mod3, ctx3, 2026, 12, 4, 9, 26, 0)
    b3.set_tick("600001.SH", 9.80, open_px=10.00, bid1=9.79)
    out_c = tick_at(mod3, ctx3, 2026, 12, 4, 14, 55, 0)
    out_s = tick_at(mod3, ctx3, 2026, 12, 4, 14, 55, 2)
    assert "[DRY_RUN演练-未发真单] SELL" in out_hang and "已先撤高挂止盈单" in out_c and "[DRY_RUN演练-未发真单] SELL" in out_s
    record("R_P0_3c", "P0.3", "DRY_RUN=True completes both step-1 TP cancel and step-2 sell log")

    # --- R_P0_4a/b: 10:30 single VWAP snapshot + 14:55-14:56:35 continuous tail monitor ---
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.10, open_px=4.90, high_px=5.15, bid1=5.09, amount=50000000.0, volume=100000.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)
    assert len(b.orders) == 0 and mod._G_STATE["sell_single"]["vwap_checked_1030"]
    b.set_tick("000525.SZ", 4.98, open_px=4.90, high_px=5.15, bid1=4.97, amount=50000000.0, volume=100000.0)
    tick_at(mod, ctx, 2026, 12, 3, 10, 38, 0)
    assert len(b.orders) == 0  # NO false cut at 10:38!
    record("R_P0_4a", "P0.4", "10:30 VWAP single snapshot holds through 10:38 intraday washout")

    # 14:55 continuous tail guard for KEEP_TRUE_YANG & DROP_1_5
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.82, open_px=5.75, high_px=5.90, bid1=5.81)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.70, "SELL_ZT_PX": 6.27,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 2.0,
    })
    tick_at(mod, ctx, 2026, 12, 4, 14, 55, 0)
    assert len(b.orders) == 0 and not mod._G_STATE["sell_single"]["sell_done"]
    b.set_tick("000525.SZ", 5.58, open_px=5.75, high_px=5.90, bid1=5.57)
    tick_at(mod, ctx, 2026, 12, 4, 14, 56, 10)
    assert len(b.orders) == 1  # Sold immediately upon 14:56 plunge!
    # Also verify steady true yang locks at 14:56:40
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000525.SZ", 2000, 2000)
    b2.set_tick("000525.SZ", 5.85, open_px=5.75, high_px=5.90, bid1=5.84)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.70, "SELL_ZT_PX": 6.27,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 2.0,
    })
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 56, 35)
    assert not mod2._G_STATE["sell_single"]["sell_done"]
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 56, 40)
    assert len(b2.orders) == 0 and mod2._G_STATE["sell_single"]["sell_done"] and mod2._G_STATE["sell_single"]["sell_attempts"] == 99
    # Verify DROP_1_5 continuous watch until 14:56:35
    b3 = MockBroker(avail_cash=10000.0)
    b3.set_position("600002.SH", 1000, 1000)
    b3.set_tick("600002.SH", 9.90, open_px=9.95, bid1=9.89)  # -1.0% (> -1.5%)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600002.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "DROP_1_5",
    })
    tick_at(mod3, ctx3, 2026, 12, 3, 14, 55, 0)
    assert len(b3.orders) == 0 and not mod3._G_STATE["sell_single"]["sell_done"]
    b3.set_tick("600002.SH", 9.80, open_px=9.95, bid1=9.79)  # -2.0% <= -1.5%
    tick_at(mod3, ctx3, 2026, 12, 3, 14, 56, 20)
    assert len(b3.orders) == 1
    record("R_P0_4b", "P0.4", "KEEP_TRUE_YANG & DROP_1_5 continuously guard till 14:56:35, lock only at 14:56:40")

    # --- R_P0_5: STAR Market 200-share + 200..299 allowance + fee buffer ---
    b = MockBroker(avail_cash=3500.0, enforce_star200=True)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_MIN_CASH": 2000.0,
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 0 and "<200股门槛" in out
    # 5200 RMB -> ~255 shares (200..299) -> buys 200 shares cleanly!
    b2 = MockBroker(avail_cash=5200.0, enforce_star200=True)
    b2.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_MIN_CASH": 2000.0,
    })
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)
    assert len(b2.orders) == 1 and b2.orders[0]["shares"] == 200 and b2.orders[0]["status"] == 50
    record("R_P0_5", "P0.5", "STAR 688/689 blocks <200 shares cleanly & buys 200 when affordable for 200..299")

    # --- R_P0_6a/b/c: Strategy #8 反攻 Basket Buy, Conflict 09:25 Clear & Swap, Day-5 Close Clear ---
    b = MockBroker(avail_cash=300000.0, freeze_buy_cash=True)
    b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 3
    for o in b.orders:
        val = o["shares"] * o["limit_px"]
        assert 95000 <= val <= 100000 and o["status"] == 50
    # Simulate 688502.SH getting 57 reject -> ONLY 688502.SH retries at 09:30:02!
    b.orders[2]["status"] = 57
    b.avail_cash += b.orders[2]["frozen_cash"]
    b.orders[2]["frozen_cash"] = 0.0
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 2)
    assert len(b.orders) == 4 and b.orders[3]["code"] == "688502.SH" and b.orders[3]["status"] == 50
    assert b.avail_cash >= 0.0
    record("R_P0_6a", "P0.6", "s_fangong Top-3 1/3 equal-weight parallel buy + per-stock 57 retry without cash overdraft")

    # Conflict 09:25 OPEN_CLEAR (with 1 stock sealed DT deferring) -> seamless buy after all 3 clear
    b = MockBroker(avail_cash=5000.0)
    b.set_position("300085.SZ", 1500, 1500)
    b.set_position("300461.SZ", 1000, 1000)
    b.set_position("688502.SH", 600, 600)
    b.set_tick("300085.SZ", 22.00, open_px=22.00, bid1=21.99, prev_close=21.00)
    b.set_tick("300461.SZ", 32.00, open_px=32.00, bid1=31.99, prev_close=31.00)
    # 688502 sealed DT at open (prev_close=50.0 -> dt=40.0)
    b.set_tick("688502.SH", 40.00, open_px=40.00, bid1=0.0, bid1_vol=0, ask1=40.00, ask1_vol=5000, prev_close=50.00)
    b.set_tick("002197.SZ", 9.60, open_px=9.60, ask1=9.61)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "SELL_BASKET_MODE": "OPEN_CLEAR",
        "SELL_BASKET_REF": {
            "300085.SZ": {"pre_close": 21.00},
            "300461.SZ": {"pre_close": 31.00},
            "688502.SH": {"pre_close": 50.00},
        },
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002197.SZ",
        "BUY_OPEN_REF_PX": 9.60, "BUY_LIMIT_PX": 10.33, "BUY_MIN_CASH": 20000.0,
        "BUY_SWAP_INCREMENTAL": False,
    })
    out_clr = tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 2 and "DtDefer" in out_clr  # 688502 deferred, no 002197 buy!
    b.fill_order(b.orders[0]["oid"], 22.00)
    b.fill_order(b.orders[1]["oid"], 32.00)
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 1)
    assert len(b.orders) == 2  # Still waiting because 688502 still holds 600 shares!
    # 688502 unseals at 09:35:00
    b.set_tick("688502.SH", 40.50, open_px=40.00, bid1=40.49, bid1_vol=300, ask1=40.55, prev_close=50.00)
    tick_at(mod, ctx, 2026, 12, 3, 9, 35, 0)
    assert len(b.orders) == 3 and b.orders[2]["code"] == "688502.SH"
    b.fill_order(b.orders[2]["oid"], 40.50)
    tick_at(mod, ctx, 2026, 12, 3, 9, 35, 1)
    assert len(b.orders) == 4 and b.orders[3]["code"] == "002197.SZ" and b.orders[3]["shares"] > 8000
    record("R_P0_6b", "P0.6", "s_fangong 09:25 OPEN_CLEAR + DtDefer waits for all 3 cleared before seamless buy")

    # CLOSE_CLEAR Day 5 14:55
    b = MockBroker(avail_cash=5000.0)
    b.set_position("300085.SZ", 1000, 1000)
    b.set_position("300461.SZ", 1000, 1000)
    b.set_tick("300085.SZ", 23.00, open_px=22.50, bid1=22.99, prev_close=22.00)
    b.set_tick("300461.SZ", 33.00, open_px=32.50, bid1=32.99, prev_close=32.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-08",
        "SELL_BASKET": ["300085.SZ", "300461.SZ"],
        "SELL_BASKET_MODE": "CLOSE_CLEAR",
    })
    tick_at(mod, ctx, 2026, 12, 8, 10, 0, 0)
    assert len(b.orders) == 0
    tick_at(mod, ctx, 2026, 12, 8, 14, 55, 0)
    assert len(b.orders) == 2 and all(o["side"] == "SELL" for o in b.orders)
    record("R_P0_6c", "P0.6", "s_fangong Day-5 CLOSE_CLEAR holds intraday and clears all at 14:55")

    # --- R_P1_1 .. R_P2_4: P1 & P2 Regression Checks ---
    # R_P1_1: 14:30 ZhaBan requires zt_at_1030 == True
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.55, open_px=5.20, high_px=5.70, bid1=5.54, ask1=5.55, ask1_vol=100)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": False, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)  # NOT sealed at 10:30!
    tick_at(mod, ctx, 2026, 12, 3, 14, 30, 0)
    assert len(b.orders) == 0  # NO false ZhaBan!
    # Now test positive case: sealed at 10:30 -> unsealed at 14:30 -> sells!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000525.SZ", 2000, 2000)
    b2.set_tick("000525.SZ", 5.70, open_px=5.20, high_px=5.70, bid1=5.70, ask1=0.0, ask1_vol=0)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 30, 5)
    assert mod2._G_STATE["sell_single"]["zt_at_1030"]
    b2.set_tick("000525.SZ", 5.55, open_px=5.20, high_px=5.70, bid1=5.54, ask1=5.55, ask1_vol=100)
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 30, 0)
    assert len(b2.orders) == 1
    record("R_P1_1", "P1.1", "14:30 ZhaBan strictly requires zt_at_1030==True (eliminates false trigger)")

    # R_P1_2: _cancel_orders covers (48, 49, 50, 52, 55)
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 4.90, open_px=4.90, bid1=4.89)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000525.SZ", "BUY_STRATEGY": "s_1to2",
        "BUY_TRIGGER_PX": 4.90, "BUY_LIMIT_PX": 5.18,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 0, 0)
    b.fill_order(b.orders[0]["oid"], partial_shares=400)  # status == 55
    assert b.orders[0]["status"] == 55
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 0)  # auto-derived 1130 cancel!
    assert b.orders[0]["status"] == 53  # canceled partial!
    record("R_P1_2", "P1.2", "_cancel_orders cancels partial-fill status 55 (plus 48/49/50)")

    # R_P1_3: OPEN_DIRECT BUY_OPEN_REF_PX<=0 hard block
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 20.33,
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 0 and "HARD BLOCK" in out
    record("R_P1_3", "P1.3", "OPEN_DIRECT hard-blocks when BUY_OPEN_REF_PX<=0 (never falls back to ZT)")

    # R_P1_4a: Swap waits on ANY active SELL_CODE (e.g. 10:30 VWAP sell, even with spare cash > 20k!)
    b = MockBroker(avail_cash=50000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.00, open_px=5.10, bid1=4.99, amount=52000000.0, volume=100000.0)  # vwap=5.20
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.01)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1455_MODE": "NONE",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50, "BUY_CANCEL_HHMM": 1130,
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 0)
    assert len(b.orders) == 0  # Blocked even though avail=50k > 20k!
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)
    assert len(b.orders) == 1 and b.orders[0]["c6"] == "000525"
    b.fill_order(b.orders[0]["oid"], 5.00)
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 2)
    assert len(b.orders) == 2 and b.orders[1]["c6"] == "688592"
    record("R_P1_4a", "P1.4", "Seamless swap blocks new buy while any SELL_CODE holds position")

    # R_P1_4b: KEEP_TRUE_YANG submodes (s_high PURE_YANG vs s_2to3 BOARD_YANG vs s_1to2 PCT_ONLY)
    b = MockBroker(avail_cash=10000.0)
    b.set_position("600838.SH", 1000, 1000)
    b.set_tick("600838.SH", 9.95, open_px=9.80, bid1=9.94)  # < pre_close 10.00, but last > open!
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600838.SH", "SELL_STRATEGY": "s_high",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 0.0,
    })
    tick_at(mod, ctx, 2026, 12, 3, 14, 56, 40)
    assert len(b.orders) == 0 and mod._G_STATE["sell_single"]["sell_done"]  # s_high holds green-open true yang!
    # Same tick under s_2to3 BOARD_YANG MUST sell because last < pre_close!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("600838.SH", 1000, 1000)
    b2.set_tick("600838.SH", 9.95, open_px=9.80, bid1=9.94)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600838.SH", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 0.0,
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 55, 0)
    assert len(b2.orders) == 1
    # s_1to2 3-board+ PCT_ONLY (open=6.00, last=5.85 >= 5.70*1.02=5.81) holds even though last < open!
    b3 = MockBroker(avail_cash=10000.0)
    b3.set_position("000525.SZ", 1000, 1000)
    b3.set_tick("000525.SZ", 5.85, open_px=6.00, bid1=5.84)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.70, "SELL_ZT_PX": 6.27,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 2.0,
    })
    tick_at(mod3, ctx3, 2026, 12, 3, 14, 56, 40)
    assert len(b3.orders) == 0 and mod3._G_STATE["sell_single"]["sell_done"]
    record("R_P1_4b", "P1.4", "KEEP_TRUE_YANG submodes aligned: s_high PURE_YANG, s_2to3 BOARD_YANG, s_1to2 PCT_ONLY")

    # R_P1_5: Auto cancel time & auto ZT derivation
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 6.66, open_px=6.66, bid1=6.66, ask1=0.0, ask1_vol=0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "BUY_STRATEGY": "s_high", "BUY_CANCEL_HHMM": 0,
        "SELL_CODE": "000716.SZ", "SELL_PRE_CLOSE": 6.05, "SELL_ZT_PX": 0.0, "SELL_0925_TP_ABOVE": 6.61,
    })
    assert mod._resolve_buy_cancel_hhmm() == 1130
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 0  # Auto-derived ZT=6.66 protected yizi ZT!
    mod.BUY_STRATEGY = "s_3to4"
    assert mod._resolve_buy_cancel_hhmm() == 1030
    mod.BUY_CANCEL_HHMM = 1045
    assert mod._resolve_buy_cancel_hhmm() == 1045
    record("R_P1_5", "P1.5", "Auto-derives BUY_CANCEL_HHMM by strategy & SELL_ZT_PX from SELL_PRE_CLOSE")

    # R_P2_1 / R_P2_2 / R_P2_3 / R_P2_4
    b = MockBroker(avail_cash=10000.0, enforce_cage=False)
    b.set_position("000001.SZ", 1000, 1000)
    b.set_tick("000001.SZ", 9.14, open_px=9.14, bid1=9.14, ask1=9.15)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000001.SZ", "SELL_PRE_CLOSE": 10.15, "SELL_ZT_PX": 11.17, "SELL_0925_CUT_BELOW": 9.50,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert b.orders[0]["limit_px"] == 9.14  # Exact 9.14 instead of 9.13!
    assert not mod._is_sealed_dt({"lastPrice": 9.14, "askPrice": [0.0], "bidVol": [0]}, 9.14)  # P2.2!
    record("R_P2_1_2", "P2.1+P2.2", "_round2 gives 9.14 on 10.15*0.90 & _is_sealed_dt requires ask1>0")

    # P2.3: Sell 57 reject resends next second without 12s wait
    b = MockBroker(avail_cash=10000.0, reject_pre0930=True)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 6.00, open_px=6.00, bid1=5.99)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_PRE_CLOSE": 6.50, "SELL_0925_CUT_BELOW": 6.20,
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert b.orders[0]["status"] == 57
    b.reject_pre0930 = False
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 1)  # 1s after 09:30:00, way < 12s!
    assert len(b.orders) == 2 and b.orders[1]["status"] == 50
    record("R_P2_3", "P2.3", "Sell 57 reject resends in 1s at 09:30:01 without 12s wait")

    # P2.4: Swap cash micro-race (position clears 1s before cash arrives)
    b = MockBroker(avail_cash=25000.0)  # spare 25k > BUY_MIN_CASH 20k!
    b.set_position("002261.SZ", 5000, 5000)
    b.set_tick("002261.SZ", 26.00, open_px=26.00, bid1=25.99)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "002261.SZ", "SELL_PRE_CLOSE": 27.91, "SELL_0925_CUT_BELOW": 28.00,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_MIN_CASH": 20000.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    b.fill_order(b.orders[0]["oid"], 26.00, delay_cash_credit=True)  # tot=0, cash still 25k!
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert len(b.orders) == 1  # Blocked by P2.4 cash-arrival check!
    b.avail_cash += 130000.0
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 2)
    assert len(b.orders) == 2 and b.orders[1]["c6"] == "000158" and b.orders[1]["shares"] == 7800
    record("R_P2_4", "P2.4", "Micro-race: waits for old proceeds arrival instead of buying with 25k spare change")

    # --- Full 9-Track Strategy Spot Checks & 12s Chase ---
    # S2: 13:45 guard +8.5% -> <=+6.5% + 12s chase
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 6.5,
    })
    tick_at(mod, ctx, 2026, 12, 3, 11, 20, 0)
    assert mod._G_STATE["sell_single"]["guard_armed"] and len(b.orders) == 0
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 0)
    assert len(b.orders) == 1
    b.set_tick("000716.SZ", 10.20, open_px=10.20, high_px=10.88, bid1=10.19)
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 13)  # cancels #1
    assert b.orders[0]["status"] == 54
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 16)  # sends #2
    assert len(b.orders) == 2 and b.orders[1]["limit_px"] == 10.01
    b.fill_order(b.orders[1]["oid"], 10.05)
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 30)
    assert mod._G_STATE["sell_single"]["sell_done"]
    record("S2_S3", "Guard+Chase", "13:45 guard arms intraday, fires >=13:45, 12s anti-plunge chases cleanly")

    # S3: 3to4 pullback buy when >+3.5%
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("603061.SH", 11.20, open_px=10.70, ask1=11.20)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "603061.SH",
        "BUY_OPEN_REF_PX": 10.70, "BUY_LIMIT_PX": 11.00, "BUY_OPEN_MAX_CHASE_PCT": 3.5,
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 11.00 and "等回踩" in out
    record("S3_PB", "3to4", "Spike >+3.5% places pullback limit at min(ZT, max_ok) within 2% cage")

    # S7: 20cm B2 +12% pre-TP & B3 +7% inst_dt + 14:55 cancel-then-sell
    b = MockBroker(avail_cash=10000.0)
    b.set_position("300100.SZ", 1000, 1000)
    b.set_tick("300100.SZ", 20.10, open_px=20.10, bid1=20.09)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300100.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 21.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 21.40
    b.set_tick("300100.SZ", 20.50, open_px=20.10, bid1=20.49)
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 2)
    assert len(b.orders) == 2 and b.orders[1]["limit_px"] == 20.12
    record("S7_20CM", "20cm", "20cm inst_dt +7% pre-TP hangs legally and cancels-then-sells at 14:55")

    # --- Tomorrow (2026-12-02) 4 Live Candidates End-to-End Verification ---
    # LIVE_1: 688592 司南导航 (20cm deep open, default PRE_BURY=True +1.5% pre-bury survives -0.45% dip cleanly!)
    b = MockBroker(avail_cash=100000.0, enforce_star200=True, enforce_cage=True)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 20.30 and b.orders[0]["shares"] >= 200
    b.set_tick("688592.SH", 19.91, open_px=20.00, ask1=19.91)  # -0.45% dip: 19.91*1.02=20.31 >= 20.30 -> ZERO reject!
    b.release_0925_preorders_at_0930()
    assert b.orders[0]["status"] == 50
    record("LIVE_1", "2026-12-02", "688592 司南导航: default 09:26 +1.5% pre-bury survives -0.45% dip without 57 reject, >=200 shares")

    # LIVE_2: 002197 证通电子 (5ban OPEN_DIRECT + next-day 95% line gap-up safe)
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("002197.SZ", 9.60, open_px=9.60, ask1=9.61)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_5ban", "BUY_CODE": "002197.SZ",
        "BUY_OPEN_REF_PX": 9.60, "BUY_LIMIT_PX": 10.33,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 1 and b.orders[0]["shares"] == 10100 and b.orders[0]["status"] == 50
    record("LIVE_2", "2026-12-02", "002197 证通电子: 5ban 09:30 OPEN_DIRECT buys 10100 shares cleanly")

    # LIVE_3: 000525 红太阳 (1to2 Wednesday BREAKOUT, auto BUY_CANCEL_HHMM=1130 + Day-2 10:30 VWAP single check)
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("000525.SZ", 4.85, open_px=4.85, ask1=4.86)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,  # Note BUY_CANCEL_HHMM=0 -> auto 1130!
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 31, 0)
    assert not mod._G_STATE["buy_single"]["canceled"]  # NOT canceled at 10:30!
    b.set_tick("000525.SZ", 5.03, open_px=4.85, high_px=5.03, ask1=5.04)
    tick_at(mod, ctx, 2026, 12, 2, 10, 50, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 5.13 and b.orders[0]["status"] == 50
    record("LIVE_3", "2026-12-02", "000525 红太阳: auto 1130 cancel prevents 10:30 drop, 10:50 breakout fills")

    # LIVE_4: 000158 常山北明 (4to5 Pos5 default PRE_BURY=True +1.5% cushion + Insurance A 57 recovery on -0.7% smash)
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("000158.SZ", 19.22, open_px=19.22, ask1=19.22)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_4to5", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.22, "BUY_LIMIT_PX": 20.33,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 19.51
    b.set_tick("000158.SZ", 19.08, open_px=19.22, ask1=19.08)  # -0.73% smash triggers 57 -> Insurance A recovers!
    b.release_0925_preorders_at_0930()
    assert b.orders[0]["status"] == 57
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert len(b.orders) == 2 and b.orders[1]["status"] == 50 and b.orders[1]["limit_px"] == 19.42
    record("LIVE_4", "2026-12-02", "000158 常山北明: even with PRE_BURY=True & 09:30 dip 57, auto retries at 09:30:01")

    # --- Extra Chaos & Edge-Case Tests (C01 - C12) ---
    # C01: Default DRY_RUN=True protects against accidental live passorder
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    mod, ctx, _ = load_executor(b, {
        "TRADE_DATE": "2026-12-02", "BUY_MODE": "OPEN_DIRECT",
        "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert mod.DRY_RUN is True and len(b.orders) == 0 and "[DRY_RUN演练-未发真单] BUY" in out
    record("C01", "Chaos", "Default DRY_RUN=True never calls passorder while emitting complete drill log")

    # C02: Pre-existing 57 order in ORDER from before restart must NOT trigger false retry!
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    b.add_order_raw("002651.SZ", status=57, tag="V23_SEMI_AUTO_B")
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 2
    b.orders[1]["status"] = 50
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)
    assert len(b.orders) == 2 and mod._G_STATE["buy_single"]["retry_cnt"] == 0
    record("C02", "Chaos", "Pre-existing stale 57 order from prior run ignored cleanly on restart")

    # C03: 10:30 VWAP late heartbeat (e.g. 10:30:12 within 10:30:00-10:30:20 window) still fires once
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 4.95, open_px=4.90, bid1=4.94, amount=50000000.0, volume=100000.0)  # vwap=5.00
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 12)
    assert len(b.orders) == 1
    record("C03", "Chaos", "10:30 VWAP tolerates missed 10:30:00 tick and fires inside 10:30:00-10:30:20")

    # C04: 10:30 VWAP missing amount/volume returns 0.0 -> safely skips instead of crashing/false-selling
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.10, open_px=4.90, bid1=5.09, amount=0.0, volume=0.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)
    assert len(b.orders) == 0
    record("C04", "Chaos", "Missing VWAP amount/volume safely returns 0.0 without crash or false cut")

    # C05: T+1 locked shares (tot>0, can_use=0, no active sell orders) stops cleanly instead of looping
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 1000, 0)
    b.set_tick("000525.SZ", 4.90, open_px=5.00, bid1=4.89)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 5.00, "SELL_0925_CUT_BELOW": 5.10,
    })
    out = tick_at(mod, ctx, 2026, 12, 3, 9, 30, 0)
    assert len(b.orders) == 0 and mod._G_STATE["sell_single"]["sell_done"] and "T+1冻结" in out
    record("C05", "Chaos", "T+1 locked shares (can_use=0, no active orders) halts cleanly")

    # C06: Pre-TP order ALREADY filled before 14:55 -> zero duplicate sell at 14:55!
    b = MockBroker(avail_cash=10000.0)
    b.set_position("688592.SH", 1000, 1000)
    b.set_tick("688592.SH", 20.10, open_px=20.10, bid1=20.09)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 21.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    b.fill_order(b.orders[0]["oid"], 21.40)
    b.set_tick("688592.SH", 20.80, open_px=20.10, high_px=21.45, bid1=20.79)
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 1 and mod._G_STATE["sell_single"]["sell_done"]
    record("C06", "Chaos", "Already-filled TP_TAG closes guard cleanly with zero extra orders at 14:55")

    # C07: 14:30 ZhaBan late-start fallback when SELL_1430_REQUIRE_1030_ZT=False
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.55, open_px=5.20, high_px=5.70, bid1=5.54, ask1=5.55, ask1_vol=100)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1430_ZHA_BAN_RUN": True, "SELL_1430_REQUIRE_1030_ZT": False, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 0, 0))
    tick_at(mod, ctx, 2026, 12, 3, 14, 30, 0)
    assert len(b.orders) == 1
    record("C07", "Chaos", "Late-start >10:30 with SELL_1430_REQUIRE_1030_ZT=False enables 14:30 ZhaBan fallback")

    # C08: Empty ask book on sealed ZT buy uses safe cage around bid1/lastPrice
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("002651.SZ", 11.00, open_px=10.50, bid1=11.00, bid1_vol=50000, ask1=0.0, ask1_vol=0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "002651.SZ", "BUY_TRIGGER_PX": 10.60, "BUY_LIMIT_PX": 11.00,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 0, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 11.00 and b.orders[0]["status"] == 50
    record("C08", "Chaos", "Empty ask1 on sealed ZT safely bids ZT price without cage failure")

    # C09: SELL_0925_TP_ABOVE non-yizi triggers vs yizi sealed ZT holds
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 6.62, open_px=6.62, bid1=6.61, ask1=6.62, ask1_vol=50)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 6.05, "SELL_ZT_PX": 6.66, "SELL_0925_TP_ABOVE": 6.61,
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 6.50
    record("C09", "Chaos", "SELL_0925_TP_ABOVE >+9.2% non-yizi takes profit at 09:26")

    # C10: 20cm B4 deep yin holds at 09:25 and sells at 14:55 CLOSE_NOT_ZT
    b = MockBroker(avail_cash=10000.0)
    b.set_position("300100.SZ", 1000, 1000)
    b.set_tick("300100.SZ", 19.20, open_px=19.20, bid1=19.19)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300100.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 5)
    assert len(b.orders) == 0
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 1
    record("C10", "Chaos", "20cm B4 deep yin avoids 09:25 panic cut and clears at 14:55")

    # C11: Basket missing open ref for 1 stock hard-blocks only that stock while buying the other 2!
    b = MockBroker(avail_cash=300000.0)
    b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 0.0, "zt": 36.00},  # Missing open!
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 2 and "HARD BLOCK 300461.SZ" in out
    record("C11", "Chaos", "Basket missing open ref blocks only invalid leg while other 2 execute normally")

    # C12: Fee buffer prevents exact-edge cash rejection (4005 RMB on 20.00 STAR stock -> < 4000 safe budget)
    b = MockBroker(avail_cash=4005.0, enforce_star200=True)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_CASH_RATIO": 1.0, "BUY_MIN_CASH": 2000.0,
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 0 and "<200股门槛" in out
    record("C12", "Chaos", "Fee buffer stops 4005 RMB cash-edge 200-share STAR order before exchange fee reject")

    # C13: Basket retry succeeds even after first 2 slots freeze remaining avail below BUY_MIN_CASH
    b = MockBroker(avail_cash=50000.0, freeze_buy_cash=True)
    b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_MIN_CASH": 20000.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 3
    # Refund slot 3 (688502) as 57 reject while slots 1 & 2 keep cash frozen (avail < 20k!)
    b.orders[2]["status"] = 57
    b.avail_cash += b.orders[2]["frozen_cash"]
    b.orders[2]["frozen_cash"] = 0.0
    assert b.avail_cash < 20000.0
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 2)
    assert len(b.orders) == 4 and b.orders[3]["code"] == "688502.SH" and b.orders[3]["status"] == 50
    record("C13", "Chaos", "Basket slot 57 retry succeeds even when remaining avail < BUY_MIN_CASH")

    # C14: Late-day >14:50 surge past SELL_PRE_LIMIT_TP_PX when SELL_1455_MODE=NONE still triggers P0.2
    b = MockBroker(avail_cash=10000.0)
    b.set_position("002197.SZ", 1000, 1000)
    b.set_tick("002197.SZ", 11.75, open_px=11.00, bid1=11.74)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.90, "SELL_ZT_PX": 11.99,
        "SELL_PRE_LIMIT_TP_PX": 11.64, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 4, 14, 51, 0))
    tick_at(mod, ctx, 2026, 12, 4, 14, 52, 0)
    assert len(b.orders) == 1 and b.orders[0]["side"] == "SELL"
    record("C14", "Chaos", "Late-start 14:52 breach past SELL_PRE_LIMIT_TP_PX with NONE tail still cashes in")


    # --- Round 2 Microstructure & Counter Order-Flow Regression Tests (R2_01 - R2_13) ---
    # R2_01: VWAP hands(100) vs shares(1) 100x scaling + limit-up/down physical clamp
    b = MockBroker(avail_cash=10000.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": True, "TRADE_DATE": "2026-12-02"})
    assert abs(mod._calc_vwap({"lastPrice": 5.10, "lastClose": 5.18, "amount": 50000000.0, "volume": 100000.0}, "000525.SZ", 5.18) - 5.00) < 1e-6
    assert abs(mod._calc_vwap({"lastPrice": 5.10, "lastClose": 5.18, "amount": 50000000.0, "volume": 10000000.0}, "000525.SZ", 5.18) - 5.00) < 1e-6
    # Corrupted tick > limit-up (6.20 on 10cm 5.18 pre_close, even though < 1.5*5.10=7.65!) must return 0.0!
    assert mod._calc_vwap({"lastPrice": 5.10, "lastClose": 5.18, "amount": 62000000.0, "volume": 100000.0}, "000525.SZ", 5.18) == 0.0
    record("R2_01", "R2-VWAP", "VWAP auto-adapts hands vs shares 100x and clamps out-of-limit corrupted ticks to 0.0")

    # R2_02: 2% cage bid1=0 fallback to ask1, low-price 1.80/3.20 RMB, None book guard
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_position("000004.SZ", 1000, 1000)
    b.set_tick("000004.SZ", 9.20, open_px=9.50, bid1=0.0, bid1_vol=0, ask1=9.60, ask1_vol=500, prev_close=9.50)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000004.SZ", "SELL_PRE_CLOSE": 9.50, "SELL_0925_CUT_BELOW": 9.60,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 50 and b.orders[0]["limit_px"] == 9.43  # ask1=9.60 -> 9.43 >= 9.41!
    # 1.80 RMB low price + None book elements
    assert mod._calc_safe_buy_px_from_bench(1.80, 1.98) == 1.88
    assert mod._calc_safe_sell_px_from_bench(1.80, 1.62) == 1.72
    assert mod._calc_cage_buy_px({"lastPrice": 3.20, "askPrice": [None], "bidPrice": [None]}, 3.52) == 3.28
    record("R2_02", "R2-Cage", "Sell cage bid1=0 falls back to ask1; 1.80/3.20 low-price & None book safe")

    # R2_03: 14:57:00-15:00:00 no cancel() spam + cage-free closing auction sell at dt_floor
    b = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b.set_position("600001.SH", 1000, 1000)
    b.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 4, 9, 26, 0)  # TP_TAG hung
    b.set_tick("600001.SH", 11.00, open_px=10.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_at(mod, ctx, 2026, 12, 4, 14, 55, 0)  # sealed ZT -> holds
    # Unseal at 14:56:56 -> cancels TP_TAG, simulate slow thaw till 14:57:01!
    b.set_tick("600001.SH", 10.70, open_px=10.00, bid1=10.69, ask1=10.70, ask1_vol=100)
    tick_at(mod, ctx, 2026, 12, 4, 14, 56, 56)
    assert b.orders[0]["status"] == 54 and b.positions["600001"]["can_use"] == 1000
    tick_at(mod, ctx, 2026, 12, 4, 14, 57, 1)  # >= 14:57:00!
    assert len(b.orders) == 2 and b.orders[1]["limit_px"] == 9.00 and b.orders[1]["status"] == 50  # dt_floor without cage reject!
    assert all(ev[0] != "CANCEL_REJECTED_1457" for ev in b.events)
    # Also test TP_TAG still stuck at 14:57:05 -> zero illegal cancel() calls!
    b2 = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b2.set_position("600001.SH", 1000, 1000)
    b2.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 4, 9, 26, 0)
    b2.set_tick("600001.SH", 10.70, open_px=10.00, bid1=10.69, ask1=10.70, ask1_vol=100)
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 57, 5)
    assert all(ev[0] != "CANCEL_REJECTED_1457" for ev in b2.events) and mod2._G_STATE["sell_single"]["sell_done"]
    record("R2_03", "R2-1457", "14:57-15:00 forbids cancel() and submits cage-free dt_floor sell")

    # R2_04: Odd-lot full sell on STAR (150 shares) and Main Board (80 shares & 250 shares)
    b = MockBroker(avail_cash=10000.0, enforce_odd_lot_sell=True)
    b.set_position("688592.SH", 150, 150)
    b.set_tick("688592.SH", 20.00, open_px=20.50, bid1=19.99, prev_close=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 1 and b.orders[0]["shares"] == 150 and b.orders[0]["status"] == 50
    b2 = MockBroker(avail_cash=10000.0, enforce_odd_lot_sell=True)
    b2.set_position("000525.SZ", 80, 80)
    b2.set_tick("000525.SZ", 5.00, open_px=5.10, bid1=4.99, prev_close=5.10)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.10, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 55, 0)
    assert len(b2.orders) == 1 and b2.orders[0]["shares"] == 80 and b2.orders[0]["status"] == 50
    record("R2_04", "R2-OddLot", "STAR 150-share & Main 80-share odd lots sell 100% can_use in one legal order")

    # R2_05: Partial fill (status 55) on BREAKOUT buy keeps monitoring and cancels remaining at 11:30!
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 5.03, open_px=4.85, ask1=5.04)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 0, 0)
    b.fill_order(b.orders[0]["oid"], 5.04, partial_shares=400)  # status == 55!
    tick_at(mod, ctx, 2026, 12, 2, 10, 0, 5)
    tick_at(mod, ctx, 2026, 12, 2, 10, 30, 0)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 55 and (not mod._G_STATE["buy_single"]["done"])
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 0)
    assert b.orders[0]["status"] == 53 and mod._G_STATE["buy_single"]["canceled"]
    record("R2_05", "R2-PartialBuy", "Partial-fill 55 buy order does not set done=True early & cancels at 11:30")

    # R2_06: Counter ORDER return lag > 2s does NOT double-buy; only 57/54 triggers retry
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    saved_orders = list(b.orders)
    b.orders = []  # Simulate 3-second ORDER query lag!
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)
    assert len(b.orders) == 0  # Zero blind resend!
    b.orders = saved_orders
    b.orders[0]["status"] = 57
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)
    assert len(b.orders) == 2 and b.orders[1]["status"] == 50
    record("R2_06", "R2-OrderLag", "Missing ORDER row after 2s never double-buys; retries only on explicit 57/54")

    # R2_07: Partial fill (status 55) on SELL -> 12s cancels unfilled & chases exact remaining can_use
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59, prev_close=10.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
    })
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 0)
    b.fill_order(b.orders[0]["oid"], 10.50, partial_shares=400)  # 600 frozen in 55!
    assert b.orders[0]["status"] == 55 and b.positions["000716"]["can_use"] == 0
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 13)
    assert b.orders[0]["status"] == 53 and b.positions["000716"]["can_use"] == 600
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 15)
    assert len(b.orders) == 2 and b.orders[1]["shares"] == 600 and b.orders[1]["status"] == 50
    record("R2_07", "R2-PartialSell", "Partial-fill 55 sell cancels remaining at 12s & chases exact 600 can_use")

    # R2_08: Basket async cash lag (freeze_buy_cash=False) + 0.3% fee buffer + 1 halted leg skipped cleanly
    b = MockBroker(avail_cash=100000.0, freeze_buy_cash=False, pre_freeze_fee_rate=0.003)
    b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    tot_commit = sum(o["shares"] * o["limit_px"] * 1.003 for o in b.orders)
    assert len(b.orders) == 3 and all(o["status"] == 50 for o in b.orders) and tot_commit <= 100000.0
    # Also test 1 halted leg (missing tick) skips only that leg while other 2 execute
    b2 = MockBroker(avail_cash=100000.0, freeze_buy_cash=False, pre_freeze_fee_rate=0.003)
    b2.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b2.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)  # 300461 suspended (no tick)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)
    assert len(b2.orders) == 2 and {o["code"] for o in b2.orders} == {"300085.SZ", "688502.SH"}
    record("R2_08", "R2-BasketAsync", "Basket async cash committed_cash + 0.3% fee prevents overdraft & skips halted leg")

    # R2_09: Mid-day restart safety (active buy takeover + today T+1 pos block + basket 2/3 restart + high tick guard + active sell takeover)
    # 9a: Active buy order before restart is taken over (done=False) and STILL canceled at 11:30!
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 5.05, open_px=4.85, ask1=5.06)
    b.add_order_raw("000525.SZ", status=50, tag="V23_SEMI_AUTO_B", side="BUY", shares=1000, limit_px=5.13)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    }, init_dt=(2026, 12, 2, 10, 15, 0))
    tick_at(mod, ctx, 2026, 12, 2, 10, 15, 1)
    assert len(b.orders) == 1 and mod._G_STATE["buy_single"]["sent"] and (not mod._G_STATE["buy_single"]["done"])
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 0)
    assert b.orders[0]["status"] == 54
    # 9b: Today's bought position (tot>0, can_use=0) blocks re-buy after restart even without ORDER row
    b2 = MockBroker(avail_cash=100000.0)
    b2.set_position("000158.SZ", 5000, 0)
    b2.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33,
    }, init_dt=(2026, 12, 2, 10, 15, 0))
    tick_at(mod2, ctx2, 2026, 12, 2, 10, 15, 1)
    assert len(b2.orders) == 0 and mod2._G_STATE["buy_single"]["done"]
    # 9c: Basket 2/3 legs bought before restart -> 3rd leg gets full 1/3 share even if avail < BUY_MIN_CASH
    b3 = MockBroker(avail_cash=15000.0)  # remaining 15k < 20k BUY_MIN_CASH!
    b3.set_position("300085.SZ", 700, 0)
    b3.set_position("300461.SZ", 500, 0)
    b3.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b3.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b3.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_MIN_CASH": 20000.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 10, 15, 0))
    tick_at(mod3, ctx3, 2026, 12, 2, 10, 15, 1)
    assert len(b3.orders) == 1 and b3.orders[0]["code"] == "688502.SH" and b3.orders[0]["shares"] == 200
    # 9d: 14:00 restart recovers intraday high from tick["high"] to fire 13:45 guard immediately!
    b4 = MockBroker(avail_cash=10000.0)
    b4.set_position("000716.SZ", 1000, 1000)
    b4.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59, prev_close=10.00)
    mod4, ctx4, _ = load_executor(b4, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
    }, init_dt=(2026, 12, 3, 14, 0, 0))
    tick_at(mod4, ctx4, 2026, 12, 3, 14, 0, 1)
    assert len(b4.orders) == 1 and mod4._G_STATE["sell_single"]["guard_armed"]
    record("R2_09", "R2-Restart", "Mid-day restart: takes over active buy, blocks T+1, scales 2/3 basket, recovers tick high")

    # R2_10: Swap 4s delayed cash waits past 2s (up to 12s) + TP_TAG fill at 14:55 cancel closes cleanly
    b = MockBroker(avail_cash=25000.0)
    b.set_position("002261.SZ", 5000, 5000)
    b.set_tick("002261.SZ", 26.00, open_px=26.00, bid1=25.99)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "002261.SZ", "SELL_PRE_CLOSE": 27.91, "SELL_0925_CUT_BELOW": 28.00,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_MIN_CASH": 20000.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    b.fill_order(b.orders[0]["oid"], 26.00, delay_cash_credit=True)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)  # +3s > old 2s bug, cash still 25k!
    assert len(b.orders) == 1  # Still waiting for 130k!
    b.avail_cash += 130000.0
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)
    assert len(b.orders) == 2 and b.orders[1]["shares"] == 7800
    record("R2_10", "R2-SwapRace", "Swap cash delay >2s still blocks 25k partial-cash buy until proceeds arrive")

    # R2_11: 13:45 guard NEVER misfires on s_high/s_1to2/s_pry/s_20cm_deepopen/s_5ban even with default 1345!
    for st_name in ("s_high", "s_1to2", "s_pry", "s_20cm_deepopen", "s_5ban"):
        b = MockBroker(avail_cash=10000.0)
        b.set_position("000716.SZ", 1000, 1000)
        b.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59, prev_close=10.00)
        mod, ctx, _ = load_executor(b, {
            "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000716.SZ", "SELL_STRATEGY": st_name,
            "SELL_PRE_CLOSE": 10.00, "SELL_1455_MODE": "NONE",
            # Deliberately keep SELL_GUARD_START_HHMM at default 1345!
        })
        tick_at(mod, ctx, 2026, 12, 3, 13, 45, 0)
        assert len(b.orders) == 0, "False 13:45 guard sell on " + st_name
    record("R2_11", "R2-StratGuard", "Default SELL_GUARD_START_HHMM=1345 never misfires on s_high/s_1to2/s_pry/s_20cm/s_5ban")

    # R2_12: Lunch break 11:30-13:00 excluded from 12s chase clock & non-trading windows blocked
    b = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 10.60, open_px=10.20, bid1=10.59, prev_close=10.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.50,
    })
    # Simulate sell triggered at 11:29:55 (late start with 9999 sentinel)
    mod.SELL_0925_CUT_BELOW = 9999.0
    tick_at(mod, ctx, 2026, 12, 3, 11, 29, 55)
    assert len(b.orders) == 1
    tick_at(mod, ctx, 2026, 12, 3, 11, 30, 3)  # Blocked in lunch!
    tick_at(mod, ctx, 2026, 12, 3, 12, 30, 0)  # Blocked in lunch!
    tick_at(mod, ctx, 2026, 12, 3, 13, 0, 1)   # Only 6 trading seconds elapsed (<12s)!
    assert b.orders[0]["status"] == 50 and len(b.orders) == 1  # MUST NOT cancel at 13:00:01!
    tick_at(mod, ctx, 2026, 12, 3, 13, 0, 8)   # 13 trading seconds elapsed (>=12s) -> cancels #1!
    assert b.orders[0]["status"] == 54 and len(b.orders) == 1
    tick_at(mod, ctx, 2026, 12, 3, 13, 0, 10)  # +2s thaw -> sends #2!
    assert len(b.orders) == 2 and b.orders[1]["status"] == 50
    tick_at(mod, ctx, 2026, 12, 3, 15, 0, 10)  # Blocked >= 15:00:00
    assert len(b.orders) == 2
    record("R2_12", "R2-LunchClock", "Lunch 11:30-13:00 excluded from 12s timer; 11:29:55 order holds at 13:00:01, chases at 13:00:08")

    # R2_13: Empty OrderSysID stable signature prevents list-shift false retry on restart
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    b.orders.append({
        "oid": "", "code": "002651.SZ", "c6": "002651", "side": "BUY",
        "op_type": 23, "pr_type": 11, "limit_px": 10.18, "shares": 1000,
        "filled_shares": 0, "tag": "V23_SEMI_AUTO_B", "status": 57,
        "hhmmss": 92600, "reject_reason": "pre", "frozen_cash": 0.0,
    })
    # Override get_trade_detail_data temporarily to expose metadata without OrderSysID
    orig_gtd = b.get_trade_detail_data
    def gtd_no_oid(aid, atype, dtype):
        if dtype == "ORDER":
            return [
                MockObj(
                    m_strInstrumentID=o["c6"], m_nOrderStatus=o["status"],
                    m_strOrderSysID=o["oid"], m_strRemark=o["tag"], m_strOptName=o["tag"],
                    m_strInsertDate="20261202", m_strInsertTime=str(o["hhmmss"]),
                    m_nVolumeTotalOriginal=o["shares"], m_dLimitPrice=o["limit_px"],
                )
                for o in b.orders
            ]
        return orig_gtd(aid, atype, dtype)
    b.get_trade_detail_data = gtd_no_oid
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    # Prepend another order shifting index of stale 57 from 0 -> 1!
    b.orders.insert(0, {
        "oid": "ORD9999", "code": "600000.SH", "c6": "600000", "side": "BUY",
        "op_type": 23, "pr_type": 11, "limit_px": 9.0, "shares": 100,
        "filled_shares": 0, "tag": "OTHER", "status": 56,
        "hhmmss": 92700, "reject_reason": "", "frozen_cash": 0.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 3 and b.orders[-1]["status"] == 50
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)
    assert len(b.orders) == 3 and mod._G_STATE["buy_single"]["retry_cnt"] == 0  # Stale 57 did NOT re-trigger!
    record("R2_13", "R2-StableOKey", "Empty-OID 57 order uses stable signature unaffected by list index shift on restart")

    # R2_14: Active SELL_TAG takeover on restart + TP_TAG fill at 14:55 cancel + BUY_CANCEL after 14:57 no cancel
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000158.SZ", 1000, 0)
    b.set_tick("000158.SZ", 19.80, open_px=19.00, high_px=20.00, bid1=19.79, prev_close=18.50)
    b.add_order_raw("000158.SZ", status=50, tag="V23_SEMI_AUTO_S", side="SELL", shares=1000, limit_px=19.43)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "s_4to5",
        "SELL_PRE_CLOSE": 18.50, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    }, init_dt=(2026, 12, 3, 13, 45, 5))
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 6)
    assert mod._G_STATE["sell_single"]["sell_active"] and len(b.orders) == 1  # adopted without dup!
    b.orders[0]["status"] = 54
    b.positions["000158"]["can_use"] = 1000
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 19)  # 13s later chases cleanly
    assert len(b.orders) == 2
    # TP_TAG fills right when 14:55 triggers cancel
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("688592.SH", 1000, 1000)
    b2.set_tick("688592.SH", 20.10, open_px=20.10, bid1=20.09)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 21.40, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 9, 26, 0)
    b2.set_tick("688592.SH", 21.35, open_px=20.10, bid1=21.34)
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 55, 0)  # cancels TP_TAG
    b2.orders[0]["status"] = 56  # simulate race where TP_TAG actually filled at exchange before cancel!
    b2.positions["688592"]["vol"] = 0
    b2.positions["688592"]["can_use"] = 0
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 55, 2)
    assert len(b2.orders) == 1 and mod2._G_STATE["sell_single"]["sell_done"]
    # Buy timeout starting after 14:57 forbids cancel()
    b3 = MockBroker(avail_cash=100000.0, enforce_closing_rules=True)
    b3.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b3.add_order_raw("300085.SZ", status=50, tag="V23_SEMI_AUTO_B", side="BUY", shares=1000, limit_px=20.10)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_fangong", "BUY_CODE": "300085.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    }, init_dt=(2026, 12, 2, 14, 57, 10))
    tick_at(mod3, ctx3, 2026, 12, 2, 14, 57, 11)  # adopts active buy
    tick_at(mod3, ctx3, 2026, 12, 2, 14, 57, 12)  # >= 14:57 skips cancel!
    assert all(ev[0] != "CANCEL_REJECTED_1457" for ev in b3.events) and mod3._G_STATE["buy_single"]["canceled"]
    record("R2_14", "R2-Edge", "Active sell restart takeover, TP fill-during-cancel race & >=14:57 buy-cancel skip")


    # =========================================================================
    # Round 3 Devil-Audit: Chaos Fuzzing, Timer Jitter, Config Guard & E2E
    # =========================================================================

    # R3_01: Chaos dirty tick fuzzing (None, {}, NaN, Inf, neg, str, non-list, askVol=[None], bidVol=[None])
    b = MockBroker(avail_cash=100000.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1455_MODE": "CLOSE_NOT_ZT",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "002651.SZ",
        "BUY_TRIGGER_PX": 10.50, "BUY_LIMIT_PX": 11.00,
    })
    b.set_position("000525.SZ", 1000, 1000)
    # 1a: get_full_tick returns None / non-dict / raises exception
    orig_gft = ctx.get_full_tick
    for bad_gft in (lambda codes: None, lambda codes: ["bad"], lambda codes: (_ for _ in ()).throw(RuntimeError("tick err"))):
        ctx.get_full_tick = bad_gft
        tick_at(mod, ctx, 2026, 12, 3, 10, 0, 0)
        assert len(b.orders) == 0 and not mod._G_STATE["sell_single"]["sell_done"]
    ctx.get_full_tick = orig_gft
    # 1b: Corrupted tick fields (NaN, Inf, negative, string price, non-list book, [None] vol, lastClose=0)
    dirty_ticks = [
        {"lastPrice": float("nan"), "open": 5.20, "high": float("inf"), "bidPrice": [0, 0], "askPrice": [], "lastClose": 0},
        {"lastPrice": float("inf"), "open": 5.20, "bidPrice": [float("nan")], "askPrice": [None], "askVol": [None], "bidVol": [None]},
        {"lastPrice": -5.0, "open": -1.0, "bidPrice": "bad", "askPrice": 10.5, "amount": float("nan"), "volume": "bad"},
        {"lastPrice": "bad_str", "open": "5.20", "askPrice": ["bad"], "bidPrice": [None], "lastClose": 0},
        # Sealed-ZT price with corrupted askVol=[None] must NOT falsely trigger is_sealed_zt!
    ]
    for idx_dt, dtk in enumerate(dirty_ticks):
        b.ticks["000525.SZ"] = dtk
        b.ticks["002651.SZ"] = dtk
        tick_at(mod, ctx, 2026, 12, 3, 10, 0, idx_dt + 1)
    assert len(b.orders) == 0  # Zero crashes and zero bogus NaN/Inf orders!
    assert not mod._is_sealed_zt({"lastPrice": 5.70, "bidPrice": [5.70], "askVol": [None]}, 5.70)
    assert not mod._is_sealed_dt({"lastPrice": 4.66, "askPrice": [4.66], "bidVol": [None]}, 4.66)
    assert mod._round2(float("nan")) == 0.0 and mod._round2(float("inf")) == 0.0
    assert mod._calc_cage_buy_px({"lastPrice": float("nan"), "askPrice": [None], "bidPrice": [0, 0], "lastClose": 0}, 11.0) == 11.0
    record("R3_01", "R3-FuzzTick", "Dirty ticks (None/NaN/Inf/neg/str/non-list/[None]/get_full_tick error) zero crash & zero bogus order")

    # R3_02: Chaos get_trade_detail_data None/Exception/NaN/negative/corrupt rows
    b = MockBroker(avail_cash=100000.0)
    b.set_position("000525.SZ", 1000, 1000)
    b.set_tick("000525.SZ", 5.00, open_px=5.10, bid1=4.99, prev_close=5.18)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.01)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_1455_MODE": "CLOSE_NOT_ZT",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50,
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 0)  # sees pos -> saw_pos=True; blocks buy cleanly
    assert mod._G_STATE["sell_single"]["saw_pos"] and len(b.orders) == 0
    orig_gtd = b.get_trade_detail_data
    # 2a: get_trade_detail_data returns None transiently -> MUST NOT set sell_done=True or double-buy!
    mod.get_trade_detail_data = lambda aid, atype, dtype: None
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert not mod._G_STATE["sell_single"]["sell_done"] and len(b.orders) == 0
    # 2b: get_trade_detail_data raises Exception transiently -> MUST NOT set sell_done=True or allow swap buy!
    def raise_gtd(aid, atype, dtype):
        raise RuntimeError("QMT counter busy")
    mod.get_trade_detail_data = raise_gtd
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 1)
    assert not mod._G_STATE["sell_single"]["sell_done"] and len(b.orders) == 0
    # 2c: Corrupt values (m_dAvailable=NaN, m_nVolume=None, m_nCanUseVolume=-100, corrupt ORDER row)
    mod.get_trade_detail_data = lambda aid, atype, dtype: (
        [MockObj(m_strAccountID="18890995", m_dAvailable=float("nan"))] if dtype == "ACCOUNT"
        else [MockObj(m_strInstrumentID="000525", m_nVolume=None, m_nCanUseVolume=-100)] if dtype == "POSITION"
        else [MockObj(m_strInstrumentID="000525", m_nOrderStatus=None, m_strOrderSysID="X1")]
    )
    assert mod._get_avail_cash() == 0.0
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 2)
    assert not mod._G_STATE["sell_single"]["sell_done"] and len(b.orders) == 0
    # 2d: Recover broker -> 14:55:03 sell fires immediately!
    mod.get_trade_detail_data = orig_gtd
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 3)
    assert len(b.orders) == 1 and b.orders[0]["c6"] == "000525" and b.orders[0]["side"] == "SELL"
    record("R3_02", "R3-FuzzTrade", "Broker None/Exception/NaN/neg/corrupt never kills sell_done or double-buys; recovers cleanly")

    # R3_03: Chaos passorder & cancel exceptions (never lock sent=True or lose 10:30 VWAP sell!)
    b = MockBroker(avail_cash=100000.0)
    b.set_position("000525.SZ", 1000, 1000)
    b.set_tick("000525.SZ", 4.95, open_px=5.00, bid1=4.94, amount=50500000.0, volume=100000.0, prev_close=5.18)  # vwap=5.05
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1455_MODE": "NONE",
    })
    orig_pass = b.passorder
    mod.passorder = lambda *a: (_ for _ in ()).throw(RuntimeError("passorder timeout"))
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)  # vwap_checked_1030 becomes True, passorder throws!
    assert len(b.orders) == 0 and mod._G_STATE["sell_single"]["sell_active"] and mod._G_STATE["sell_single"]["sell_attempts"] == 0
    mod.passorder = orig_pass
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 2)  # 2s later auto-recovers and sends 10:30 sell!
    assert len(b.orders) == 1 and b.orders[0]["side"] == "SELL"
    # 3b: Buy passorder transient throw does NOT lock sent=True, retries cleanly; permanent throw caps at 5
    b2 = MockBroker(avail_cash=100000.0)
    b2.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    orig_pass2 = b2.passorder
    mod2.passorder = lambda *a: (_ for _ in ()).throw(RuntimeError("buy err"))
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)
    assert not mod2._G_STATE["buy_single"]["sent"] and mod2._G_STATE["buy_single"]["send_err_cnt"] == 1
    mod2.passorder = orig_pass2
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 2)
    assert len(b2.orders) == 1 and mod2._G_STATE["buy_single"]["sent"]
    # 3c: cancel() exception on order #1 still cancels order #2
    b3 = MockBroker(avail_cash=10000.0)
    b3.set_position("600001.SH", 1000, 1000)
    oid_bad = b3.add_order_raw("600001.SH", status=50, tag="V23_PRE_TP", side="SELL", shares=500, limit_px=10.80)
    b3.add_order_raw("600001.SH", status=50, tag="V23_PRE_TP", side="SELL", shares=500, limit_px=10.85)
    mod3, ctx3, _ = load_executor(b3, {"DRY_RUN": False, "TRADE_DATE": "2026-12-03"})
    orig_cancel = b3.cancel
    def partial_fail_cancel(oid, aid, atype, c):
        if oid == oid_bad:
            raise RuntimeError("cancel failed on oid1")
        return orig_cancel(oid, aid, atype, c)
    mod3.cancel = partial_fail_cancel
    MockDateTime.set(2026, 12, 3, 14, 55, 0)
    buf_3c = io.StringIO()
    with redirect_stdout(buf_3c):
        cnt_c = mod3._cancel_orders(ctx3, "600001.SH", mod3.TP_TAG)
    assert cnt_c == 1 and b3.orders[1]["status"] == 54 and b3.orders[0]["status"] == 50 and "ERR cancel" in buf_3c.getvalue()
    record("R3_03", "R3-PassCancelErr", "passorder/cancel exceptions never lock state or abort remaining cancels; 10:30 sell auto-recovers")

    # R3_04: Timer jitter (10:29:59->10:30:28, 14:54:59->14:56:45->14:57:05) + clock rollback + same-sec idempotency
    # 4a: 10:29:59 -> 10:30:28 jitter catches VWAP cut AND holds 10:38 washout if passed
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 4.95, open_px=5.00, bid1=4.94, amount=50500000.0, volume=100000.0, prev_close=5.18)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 29, 59)
    assert len(b.orders) == 0
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 28)  # Jumped past 10:30:20!
    assert len(b.orders) == 1 and mod._G_STATE["sell_single"]["vwap_checked_1030"]
    # 4b: 10:29:59 -> 10:31:15 sealed ZT sets zt_at_1030=True -> 14:30 ZhaBan works!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000525.SZ", 2000, 2000)
    b2.set_tick("000525.SZ", 5.70, open_px=5.20, high_px=5.70, bid1=5.70, ask1=0.0, ask1_vol=0, prev_close=5.18)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 29, 59)
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 31, 15)
    assert mod2._G_STATE["sell_single"]["zt_at_1030"] and len(b2.orders) == 0
    b2.set_tick("000525.SZ", 5.50, open_px=5.20, high_px=5.70, bid1=5.49, ask1=5.50, ask1_vol=100, prev_close=5.18)
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 30, 5)
    assert len(b2.orders) == 1
    # 4c: 14:54:59 -> 14:56:45 -> 14:57:05 jitter with TP_TAG sends cage-free dt_floor at 14:57:05
    b3 = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b3.set_position("600001.SH", 1000, 1000)
    b3.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod3, ctx3, 2026, 12, 4, 9, 26, 0)
    tick_at(mod3, ctx3, 2026, 12, 4, 14, 54, 59)
    b3.set_tick("600001.SH", 10.20, open_px=10.00, bid1=10.19, prev_close=10.00)
    tick_at(mod3, ctx3, 2026, 12, 4, 14, 56, 45)  # Skipped 14:55:00..14:56:44 -> cancels TP_TAG!
    assert b3.orders[0]["status"] == 54
    tick_at(mod3, ctx3, 2026, 12, 4, 14, 57, 5)   # Skipped across 14:57 -> cage-free dt_floor 9.00!
    assert len(b3.orders) == 2 and b3.orders[1]["limit_px"] == 9.00 and b3.orders[1]["status"] == 50
    assert all(ev[0] != "CANCEL_REJECTED_1457" for ev in b3.events)
    # 4d: Duplicate same-second ticks + clock rollback idempotency
    b4 = MockBroker(avail_cash=100000.0)
    b4.set_position("000716.SZ", 1000, 1000)
    b4.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59, prev_close=10.00)
    b4.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    mod4, ctx4, _ = load_executor(b4, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
    })
    for _ in range(5):
        tick_at(mod4, ctx4, 2026, 12, 3, 13, 45, 10)  # 5x same second!
    assert len(b4.orders) == 1
    tick_at(mod4, ctx4, 2026, 12, 3, 13, 45, 5)   # Clock rolled back 5s!
    assert len(b4.orders) == 1 and b4.orders[0]["status"] == 50  # Must not cancel or double-sell!
    record("R3_04", "R3-JitterRollback", "10:30:28 & 14:56:45->14:57:05 jitter catch up cleanly; same-sec & rollback 100% idempotent")

    # R3_05: Config mutual exclusion & human-error hard blocks + defaults verification
    bad_configs = [
        ("BUY_CODE+BUY_BASKET", {"BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH", "BUY_BASKET": ["300085.SZ"]}),
        ("SELL_CODE+SELL_BASKET", {"SELL_CODE": "000525.SZ", "SELL_BASKET": ["300085.SZ"]}),
        ("MISSING_SUFFIX", {"BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592", "BUY_OPEN_REF_PX": 20.0}),
        ("LOWERCASE_SUFFIX", {"BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.sh", "BUY_OPEN_REF_PX": 20.0}),
        ("WRONG_EXCHANGE", {"BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SZ", "BUY_OPEN_REF_PX": 20.0}),
        ("BSE_FORBIDDEN", {"SELL_CODE": "430001.BJ"}),
        ("TYPO_STRATEGY", {"BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH", "BUY_STRATEGY": "s_1to3", "BUY_OPEN_REF_PX": 20.0}),
        ("TYPO_SELL_STRAT", {"SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_unknown"}),
        ("TYPO_BUY_MODE", {"BUY_MODE": "MARKET", "BUY_CODE": "688592.SH"}),
        ("TYPO_6DIGIT_HHMM", {"SELL_CODE": "000525.SZ", "SELL_GUARD_START_HHMM": 134500}),
        ("CUSTOMER_ID_ERR", {"ACCOUNT_ID": "23270291", "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH", "BUY_OPEN_REF_PX": 20.0}),
    ]
    for label, ov in bad_configs:
        bx = MockBroker(avail_cash=100000.0)
        bx.set_position("000525.SZ", 1000, 1000)
        bx.set_tick("688592.SH", 20.0, open_px=20.0, ask1=20.0)
        bx.set_tick("000525.SZ", 5.0, open_px=5.0, bid1=4.99)
        cfg = {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"}
        cfg.update(ov)
        mx, cx, init_out = load_executor(bx, cfg)
        assert mx._G_STATE["config_blocked"] and "HARD BLOCK" in init_out, "Expected block for " + label
        tick_at(mx, cx, 2026, 12, 2, 9, 30, 0)
        tick_at(mx, cx, 2026, 12, 2, 14, 55, 0)
        assert len(bx.orders) == 0, "Orders placed despite config block: " + label
    # Verify file-level default constants
    b_def = MockBroker(avail_cash=100000.0)
    m_def, _, _ = load_executor(b_def, {})
    assert m_def.DRY_RUN is True and m_def.ACCOUNT_ID == "18890995" and m_def.BUY_OPEN_PRE_BURY is True
    record("R3_05", "R3-HumanProof", "11 human-error configs hard-blocked in init() with 0 orders; defaults DRY_RUN=True & 18890995 verified")

    # R3_06: Strict Py3.6.8 AST (zero annotations/IO) + ContextInfo isolation & reload wipe
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None, "Return annotation forbidden in Py3.6.8 QMT"
            for arg in node.args.args + node.args.kwonlyargs:
                assert arg.annotation is None, "Arg annotation forbidden in Py3.6.8 QMT"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("open", "eval", "exec", "__import__"), "Forbidden IO/eval call: " + node.func.id
    # ContextInfo multi-instance isolation + reload wipe
    b_iso = MockBroker(avail_cash=100000.0)
    b_iso.set_tick("688592.SH", 20.0, open_px=20.0, ask1=20.0)
    mod_iso, ctx1, _ = load_executor(b_iso, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH", "BUY_OPEN_REF_PX": 20.0, "BUY_LIMIT_PX": 25.50,
    })
    tick_at(mod_iso, ctx1, 2026, 12, 2, 9, 30, 0)
    assert not hasattr(ctx1, "_v23_state")
    assert mod_iso._CTX_STATES[id(ctx1)]["buy_single"]["sent"]
    ctx2 = MockContextInfo(b_iso)
    mod_iso.BUY_MODE = "NONE"
    mod_iso.BUY_CODE = ""
    with redirect_stdout(io.StringIO()):
        mod_iso.init(ctx2)
    assert not mod_iso._CTX_STATES[id(ctx2)]["buy_single"]["sent"]  # Reload completely wiped state!
    ctx1_state_preserved = mod_iso._CTX_STATES[id(ctx1)]["buy_single"]["sent"]
    mod_iso.on_timer(ctx1)
    assert ctx1_state_preserved and mod_iso._G_STATE is mod_iso._CTX_STATES[id(ctx1)]
    record("R3_06", "R3-SandboxIso", "Py3.6.8 zero annotations/disk-IO + _CTX_STATES multi-instance & reload isolation verified")

    # R3_07: DRY_RUN=True complete parity (0-share sell, pre-TP, 14:55 cancel+sell, 12s chase, breakout 11:30 cancel, basket)
    b_dry = MockBroker(avail_cash=100000.0)  # ZERO shares held!
    b_dry.set_tick("688592.SH", 21.00, open_px=21.00, bid1=20.99, prev_close=21.25)
    mod_dry, ctx_dry, _ = load_executor(b_dry, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 21.25, "SELL_ZT_PX": 25.50,
        "SELL_PRE_LIMIT_TP_PX": 23.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    })
    b_dry.set_tick("000525.SZ", 5.05, open_px=4.85, ask1=5.06)
    out_d1 = tick_at(mod_dry, ctx_dry, 2026, 12, 3, 9, 30, 0)
    assert "[DRY_RUN演练-未发真单] SELL 688592.SH 股数=200" in out_d1 and "[DRY_RUN演练-未发真单] BUY 000525.SZ" in out_d1
    out_d2 = tick_at(mod_dry, ctx_dry, 2026, 12, 3, 11, 30, 0)
    assert "[DRY_RUN演练超时撤单] 000525.SZ" in out_d2
    out_d3 = tick_at(mod_dry, ctx_dry, 2026, 12, 3, 14, 55, 0)
    out_d4 = tick_at(mod_dry, ctx_dry, 2026, 12, 3, 14, 55, 2)
    out_d5 = tick_at(mod_dry, ctx_dry, 2026, 12, 3, 14, 55, 14)
    assert "[DRY_RUN演练撤单] 688592.SH" in out_d3 and "[DRY_RUN演练-未发真单] SELL 688592.SH" in out_d4
    assert "[DRY_RUN演练撤单] 688592.SH" in out_d5 and "卖单未成追卖#2" in out_d5 and len(b_dry.orders) == 0
    record("R3_07", "R3-DryParity", "DRY_RUN=True emits complete drill logs for 0-share TP/sell/12s-chase & 11:30 buy-cancel with 0 live orders")

    # R3_08: Full-Day E2E Timelines (09:25 -> 15:00) for Tomorrow's 4 Live Candidates + 反攻 3-Stock Basket
    # 8a: 688592.SH 司南导航 (BUY_FIXED_SHARES=200 & BUY_MAX_CASH=10000 + Day 2 TP->14:55 cancel->sell)
    b = MockBroker(avail_cash=100000.0, enforce_star200=True, enforce_cage=True)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=21.25)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50, "BUY_FIXED_SHARES": 200,
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,30,0),(13,0,0),(13,45,0),(14,30,0),(14,55,0),(14,57,0),(14,59,55)]:
        tick_at(mod, ctx, 2026, 12, 2, hh, mm, ss)
        if hh == 9 and mm == 30:
            b.fill_order(b.orders[0]["oid"], 20.00)
    assert len(b.orders) == 1 and b.orders[0]["shares"] == 200 and b.positions["688592"]["vol"] == 200
    # Verify BUY_MAX_CASH=10000 buys 400 shares (400 * 20.36 = 8144 <= 10000)
    b_mc = MockBroker(avail_cash=100000.0, enforce_star200=True, enforce_cage=True)
    b_mc.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=21.25)
    mod_mc, ctx_mc, _ = load_executor(b_mc, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50, "BUY_MAX_CASH": 10000.0,
    })
    tick_at(mod_mc, ctx_mc, 2026, 12, 2, 9, 30, 0)
    assert len(b_mc.orders) == 1 and b_mc.orders[0]["shares"] == 400
    # Day 2 688592: hangs +12% pre-TP, guard ignored at 13:45, cancels TP at 14:55 and sells at 14:55:02
    b_d2 = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_d2.set_position("688592.SH", 400, 400)
    b_d2.set_tick("688592.SH", 21.50, open_px=21.30, high_px=23.20, bid1=21.49, prev_close=21.20)
    mod_d2, ctx_d2, _ = load_executor(b_d2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 21.20, "SELL_ZT_PX": 25.44,
        "SELL_PRE_LIMIT_TP_PX": 23.74, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,30,0),(13,0,0),(13,45,0),(14,30,0),(14,55,0),(14,55,2),(14,57,0),(14,59,55)]:
        tick_at(mod_d2, ctx_d2, 2026, 12, 3, hh, mm, ss)
    assert len(b_d2.orders) == 2 and b_d2.orders[0]["status"] == 54 and b_d2.orders[1]["side"] == "SELL" and b_d2.orders[1]["shares"] == 400

    # 8b: 002197.SZ 证通电子 (5ban <=9.91 OPEN_DIRECT + Day 2 95% line 11.64 TP)
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("002197.SZ", 9.60, open_px=9.60, ask1=9.61, prev_close=9.39)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_5ban", "BUY_CODE": "002197.SZ",
        "BUY_OPEN_REF_PX": 9.60, "BUY_LIMIT_PX": 10.33,
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,30,0),(13,0,0),(13,45,0),(14,30,0),(14,55,0),(14,57,0),(14,59,55)]:
        tick_at(mod, ctx, 2026, 12, 2, hh, mm, ss)
        if (hh, mm) == (9, 30):
            assert len(b.orders) == 1 and b.orders[0]["status"] == 50
            b.fill_order(b.orders[0]["oid"], 9.61)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 56 and b.positions["002197"]["vol"] > 0
    b_zt2 = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_zt2.set_position("002197.SZ", 10000, 10000)
    b_zt2.set_tick("002197.SZ", 11.10, open_px=11.00, bid1=11.09, prev_close=10.90)
    mod_zt2, ctx_zt2, _ = load_executor(b_zt2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.90, "SELL_ZT_PX": 11.99,
        "SELL_PRE_LIMIT_TP_PX": 11.64, "SELL_1455_MODE": "NONE",
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,15,0),(13,45,0),(14,30,0),(14,55,0),(14,57,0)]:
        if (hh, mm) == (11, 15):
            b_zt2.fill_order(b_zt2.orders[0]["oid"], 11.64)
        tick_at(mod_zt2, ctx_zt2, 2026, 12, 3, hh, mm, ss)
    assert len(b_zt2.orders) == 1 and mod_zt2._G_STATE["sell_single"]["sell_done"]

    # 8c: 000525.SZ 红太阳 (11:30 timeout cancel E2E + Day 2 10:30 ZT -> 14:30 ZhaBan E2E)
    b_ht = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b_ht.set_tick("000525.SZ", 4.95, open_px=4.85, ask1=4.96, prev_close=4.71)
    mod_ht, ctx_ht, _ = load_executor(b_ht, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,29,59),(11,30,0),(13,0,0),(13,45,0),(14,30,0),(14,55,0)]:
        if hh == 13:
            b_ht.set_tick("000525.SZ", 5.10, open_px=4.85, ask1=5.11, prev_close=4.71)
        tick_at(mod_ht, ctx_ht, 2026, 12, 2, hh, mm, ss)
    assert len(b_ht.orders) == 0 and mod_ht._G_STATE["buy_single"]["canceled"]

    # 8d: 000158.SZ 常山北明 (4to5 Pos5 Day 1 + Day 2 13:45 guard E2E)
    b_cs = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_cs.set_position("000158.SZ", 4000, 4000)
    b_cs.set_tick("000158.SZ", 22.10, open_px=20.80, high_px=22.15, bid1=22.09, prev_close=20.33)
    mod_cs, ctx_cs, _ = load_executor(b_cs, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "s_4to5",
        "SELL_PRE_CLOSE": 20.33, "SELL_ZT_PX": 22.36,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 6.5,
        "SELL_1455_MODE": "KEEP_TRUE_YANG",
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,30,0),(13,0,0),(13,45,0)]:
        if (hh, mm) == (13, 45):
            b_cs.set_tick("000158.SZ", 21.60, open_px=20.80, high_px=22.15, bid1=21.59, prev_close=20.33)
        tick_at(mod_cs, ctx_cs, 2026, 12, 3, hh, mm, ss)
    assert len(b_cs.orders) == 1 and b_cs.orders[0]["side"] == "SELL"

    # 8e: 《反攻》3-stock basket: 1 leg opens at yizi ZT skipped cleanly while other 2 execute 1/3 each!
    b_fg = MockBroker(avail_cash=300000.0, freeze_buy_cash=True, enforce_cage=True)
    b_fg.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=18.00)
    b_fg.set_tick("300461.SZ", 36.00, open_px=36.00, bid1=36.00, ask1=0.0, ask1_vol=0, prev_close=30.00)  # yizi ZT!
    b_fg.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00, prev_close=45.00)
    mod_fg, ctx_fg, out_fg = load_executor(b_fg, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 21.60},
            "300461.SZ": {"open": 36.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 54.00},
        },
    })
    out_fg += tick_at(mod_fg, ctx_fg, 2026, 12, 2, 9, 30, 0)
    assert len(b_fg.orders) == 2 and {o["code"] for o in b_fg.orders} == {"300085.SZ", "688502.SH"}
    assert "开盘即一字涨停" in out_fg and mod_fg._G_STATE["buy_basket"]["300461.SZ"]["done"]
    for o in b_fg.orders:
        assert o["shares"] * o["limit_px"] <= 100000.0  # Strict 1/3 weight per leg!
    # 8f: 000525 Day 2 10:30 ZT -> 14:30 ZhaBan + 反攻 09:25 OPEN_CLEAR swap to 688592 + Day-5 14:55 CLOSE_CLEAR
    b_zb = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_zb.set_position("000525.SZ", 2000, 2000)
    b_zb.set_tick("000525.SZ", 5.70, open_px=5.30, high_px=5.70, bid1=5.70, ask1=0.0, ask1_vol=0, prev_close=5.18)
    mod_zb, ctx_zb, _ = load_executor(b_zb, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    for hh, mm, ss in [(9,25,30),(9,30,0),(10,30,0),(11,30,0),(13,0,0),(13,45,0),(14,30,0)]:
        if (hh, mm) == (14, 30):
            b_zb.set_tick("000525.SZ", 5.55, open_px=5.30, high_px=5.70, bid1=5.54, ask1=5.55, ask1_vol=100, prev_close=5.18)
        tick_at(mod_zb, ctx_zb, 2026, 12, 3, hh, mm, ss)
    assert len(b_zb.orders) == 1 and b_zb.orders[0]["side"] == "SELL"
    # 反攻 Day 2 09:25 OPEN_CLEAR swap -> 688592.SH
    b_sw = MockBroker(avail_cash=5000.0, enforce_star200=True, enforce_cage=True)
    b_sw.set_position("300085.SZ", 1500, 1500)
    b_sw.set_position("300461.SZ", 1000, 1000)
    b_sw.set_position("688502.SH", 600, 600)
    b_sw.set_tick("300085.SZ", 21.00, open_px=21.00, bid1=20.99, prev_close=20.00)
    b_sw.set_tick("300461.SZ", 31.00, open_px=31.00, bid1=30.99, prev_close=30.00)
    b_sw.set_tick("688502.SH", 51.00, open_px=51.00, bid1=50.99, prev_close=50.00)
    b_sw.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=21.25)
    mod_sw, ctx_sw, _ = load_executor(b_sw, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"], "SELL_BASKET_MODE": "OPEN_CLEAR",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50,
    })
    tick_at(mod_sw, ctx_sw, 2026, 12, 3, 9, 26, 0)
    assert len(b_sw.orders) == 3 and all(o["side"] == "SELL" for o in b_sw.orders)
    for o in list(b_sw.orders):
        b_sw.fill_order(o["oid"], o["limit_px"])
    tick_at(mod_sw, ctx_sw, 2026, 12, 3, 9, 30, 0)
    assert len(b_sw.orders) == 4 and b_sw.orders[3]["code"] == "688592.SH" and b_sw.orders[3]["shares"] >= 200
    # 反攻 Day 5 14:55 CLOSE_CLEAR across 14:54:59 -> 14:57:05 jitter
    b_d5 = MockBroker(avail_cash=5000.0, enforce_cage=True, enforce_closing_rules=True)
    b_d5.set_position("300085.SZ", 1000, 1000)
    b_d5.set_position("300461.SZ", 1000, 1000)
    b_d5.set_position("688502.SH", 500, 500)
    b_d5.set_tick("300085.SZ", 22.00, open_px=21.50, bid1=21.99, prev_close=21.00)
    b_d5.set_tick("300461.SZ", 32.00, open_px=31.50, bid1=31.99, prev_close=31.00)
    b_d5.set_tick("688502.SH", 52.00, open_px=51.50, bid1=51.99, prev_close=51.00)
    mod_d5, ctx_d5, _ = load_executor(b_d5, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-08",
        "SELL_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"], "SELL_BASKET_MODE": "CLOSE_CLEAR",
    })
    tick_at(mod_d5, ctx_d5, 2026, 12, 8, 14, 54, 59)
    assert len(b_d5.orders) == 0
    tick_at(mod_d5, ctx_d5, 2026, 12, 8, 14, 57, 5)
    assert len(b_d5.orders) == 3 and all(o["status"] == 50 for o in b_d5.orders)
    record("R3_08", "R3-E2E-All5", "09:25-15:00 E2E verified for 688592/002197/000525/000158 + s_fangong skip/swap/day5")


    # =========================================================================
    # Round 4 Devil-Audit: Real QMT 11-arg passorder, 14:57 reachability,
    # Safe order checks, C++ ContextInfo, Config Type Guards & 09:26+09:30 Dual-Insurance
    # =========================================================================

    # R4_01: 11-arg passorder populates m_strRemark (<24 chars) even when m_strOptName is Chinese!
    b = MockBroker(avail_cash=100000.0)
    b.set_position("600001.SH", 1000, 1000)
    b.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["opt_name"] == "限价卖出" and b.orders[0]["tag"] == "V23_PRE_TP"
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert b.orders[0]["status"] == 54  # Canceled via m_strRemark even though m_strOptName is Chinese!
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 2)
    assert len(b.orders) == 2 and b.orders[1]["tag"] == "V23_SEMI_AUTO_S" and b.orders[1]["status"] == 50
    record("R4_01", "R4-QMT11Arg", "11-arg passorder populates m_strRemark (<24 chars) while m_strOptName is Chinese; TP cancel works")

    # R4_02: R4 P0 2 - sell_attempts >= 1 canceled at 14:56:48 reaches 14:56:50/14:57 closing auction!
    b = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 14, 56, 36)  # Sell #1 sent (sell_attempts=1)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 10.20
    b.set_tick("000716.SZ", 9.80, open_px=10.20, bid1=9.79, prev_close=10.00)
    tick_at(mod, ctx, 2026, 12, 3, 14, 56, 48)  # 12s chase cancels Sell #1 (sell_attempts still 1!)
    assert b.orders[0]["status"] == 54 and b.positions["000716"]["can_use"] == 1000
    tick_at(mod, ctx, 2026, 12, 3, 14, 56, 51)  # >= 14:56:50 with NO active sell order -> sends Sell #2!
    assert len(b.orders) == 2 and b.orders[1]["status"] == 50
    b2 = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b2.set_position("000716.SZ", 1000, 1000)
    b2.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 56, 36)
    b2.set_tick("000716.SZ", 9.80, open_px=10.20, bid1=9.79, prev_close=10.00)
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 56, 48)
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 57, 2)   # Jumped to 14:57:02 -> MUST fire cage-free dt_floor!
    assert len(b2.orders) == 2 and b2.orders[1]["limit_px"] == 9.00 and b2.orders[1]["status"] == 50
    record("R4_02", "R4-1457Sell1", "sell_attempts>=1 canceled at 14:56:48 recovers cleanly at 14:56:51 & 14:57:02 dt_floor")

    # R4_03: R4 P0 3 - _trigger_sell_chase_slot can_sell==0 with transient ORDER failure does NOT set sell_done=True
    b = MockBroker(avail_cash=10000.0)
    b.set_position("600001.SH", 1000, 0)
    b.add_order_raw("600001.SH", status=50, tag="V23_PRE_TP", side="SELL", shares=1000, limit_px=10.80)
    b.set_tick("600001.SH", 10.10, open_px=10.00, bid1=10.09, prev_close=10.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    orig_gtd = b.get_trade_detail_data
    mod.get_trade_detail_data = lambda aid, atype, dtype: None if dtype == "ORDER" else orig_gtd(aid, atype, dtype)
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert not mod._G_STATE["sell_single"]["sell_done"]
    mod.get_trade_detail_data = orig_gtd
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 1)
    assert b.orders[0]["status"] == 54
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 3)
    assert len(b.orders) == 2 and b.orders[1]["side"] == "SELL" and b.orders[1]["shares"] == 1000
    record("R4_03", "R4-SafeOrder", "Transient ORDER failure when can_sell==0 never locks sell_done; cancels & sells on recovery")

    # R4_04: Pure __slots__ C++ ContextInfo + post-cutoff (11:35) active buy takeover & cancel
    class PureSlotsCtx(object):
        __slots__ = ("broker", "account_id", "universe", "timers")
        def __init__(self, broker):
            self.broker = broker
            self.account_id = ""
            self.universe = []
            self.timers = []
        def set_account(self, acc):
            self.account_id = acc
        def set_universe(self, subs):
            self.universe = list(subs)
        def run_time(self, fn_name, interval, start_dt):
            self.timers.append((fn_name, interval, start_dt))
        def get_full_tick(self, codes):
            return {c: self.broker.ticks[c] for c in codes if c in self.broker.ticks}

    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 5.05, open_px=4.85, ask1=5.06)
    b.add_order_raw("000525.SZ", status=50, tag="V23_SEMI_AUTO_B", side="BUY", shares=1000, limit_px=5.13)
    MockDateTime.set(2026, 12, 2, 11, 35, 0)
    mod = types.ModuleType("v23_slots_test")
    mod.__dict__["get_trade_detail_data"] = b.get_trade_detail_data
    mod.__dict__["passorder"] = b.passorder
    mod.__dict__["cancel"] = b.cancel
    exec(compile(V23_RAW_BYTES, V23_PATH, "exec"), mod.__dict__)
    mod.__dict__["datetime"] = MockDateTime
    mod.DRY_RUN = False
    mod.TRADE_DATE = "2026-12-02"
    mod.BUY_MODE = "BREAKOUT"
    mod.BUY_STRATEGY = "s_1to2"
    mod.BUY_CODE = "000525.SZ"
    mod.BUY_TRIGGER_PX = 5.02
    mod.BUY_LIMIT_PX = 5.18
    strict_ctx = PureSlotsCtx(b)
    with redirect_stdout(io.StringIO()):
        mod.init(strict_ctx)
        mod.on_timer(strict_ctx)  # Lunch break 11:35 holds cleanly
        assert b.orders[0]["status"] == 50
        MockDateTime.set(2026, 12, 2, 13, 0, 0)
        mod.on_timer(strict_ctx)  # 13:00 reopen immediately cancels lingering pre-cutoff buy!
    assert b.orders[0]["status"] == 54 and mod._G_STATE["buy_single"]["canceled"]
    record("R4_04", "R4-Slots+PostCutoff", "Pure __slots__ ContextInfo runs cleanly via _CTX_STATES; 11:35 restart cancels lingering 50 buy")

    # R4_05: Config type guards (string numbers/hhmm/bools) + multi-acct isolation + midnight DRY_RUN + BUY_MAX_CASH < BUY_MIN_CASH
    for bad_nm, bad_ov in [
        ("STR_GUARD_HHMM", {"SELL_CODE": "000525.SZ", "SELL_GUARD_START_HHMM": "1345"}),
        ("STR_PRE_CLOSE", {"SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": "5.18"}),
        ("NONE_YANG_MIN", {"SELL_CODE": "000525.SZ", "SELL_1455_YANG_MIN_PCT": None}),
        ("STR_PRE_BURY", {"BUY_OPEN_PRE_BURY": "True"}),
    ]:
        bx = MockBroker(avail_cash=100000.0)
        cfg = {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"}
        cfg.update(bad_ov)
        mx, cx, out_x = load_executor(bx, cfg)
        assert mx._G_STATE["config_blocked"] and "HARD BLOCK" in out_x, "Expected block for " + bad_nm
    b_ma = MockBroker(avail_cash=999999.0)
    mod_ma, _, _ = load_executor(b_ma, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"})
    mod_ma.get_trade_detail_data = lambda aid, atype, dtype: [
        MockObj(m_strAccountID="99999999", m_dAvailable=888888.0),
        MockObj(m_strAccountID="77777777", m_dAvailable=777777.0),
    ]
    assert mod_ma._get_avail_cash() == 0.0
    b_mid = MockBroker(avail_cash=100000.0)
    mod_mid, ctx_mid, _ = load_executor(b_mid, {"DRY_RUN": True, "TRADE_DATE": "2026-12-02"}, init_dt=(2026, 12, 2, 1, 15, 0))
    out_mid = tick_at(mod_mid, ctx_mid, 2026, 12, 2, 1, 15, 5)
    assert "[DRY_RUN待机]" in out_mid and len(b_mid.orders) == 0
    b_sm = MockBroker(avail_cash=15000.0, enforce_star200=True)
    b_sm.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00)
    mod_sm, ctx_sm, _ = load_executor(b_sm, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
        "BUY_MIN_CASH": 20000.0, "BUY_MAX_CASH": 5000.0,
    })
    tick_at(mod_sm, ctx_sm, 2026, 12, 2, 9, 26, 0)
    assert len(b_sm.orders) == 1 and b_sm.orders[0]["shares"] == 200
    record("R4_05", "R4-Guards+Midnight", "Config type checks block string/None errors; multi-acct isolated; 01:15 DRY_RUN safe; max<min cash works")

    # R4_06: 09:26 golden +1.5% / +0.06 pre-bury formula & BUY_LIMIT_PX=0 yizi ZT block via lastClose
    b = MockBroker(avail_cash=100000.0)
    mod, _, _ = load_executor(b, {"DRY_RUN": True, "TRADE_DATE": "2026-12-02"})
    assert mod._calc_pre_bury_buy_px(20.00, 24.00, 3.5) == 20.30
    assert mod._calc_pre_bury_buy_px(2.50, 2.75, 3.5) == 2.56
    assert mod._calc_pre_bury_buy_px(19.90, 20.00, 3.5) == 20.00
    assert mod._calc_pre_bury_buy_px(20.00, 24.00, 0.5) == 20.10
    b_yz = MockBroker(avail_cash=100000.0)
    b_yz.set_tick("000158.SZ", 20.33, open_px=20.33, bid1=20.33, ask1=0.0, ask1_vol=0, prev_close=18.48)
    mod_yz, ctx_yz, out_yz = load_executor(b_yz, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.33, "BUY_LIMIT_PX": 0.0,
    })
    out_yz += tick_at(mod_yz, ctx_yz, 2026, 12, 2, 9, 26, 0)
    assert len(b_yz.orders) == 0 and "开盘即一字涨停" in out_yz
    record("R4_06", "R4-PreBuryMath", "09:26 golden +1.5%/+0.06/ZT/0.5% caps verified & BUY_LIMIT_PX=0 skips yizi ZT at 09:26")

    # R4_07: 09:30 Insurance B (rocket > +1.5% within <= +3.5% chases ONCE at >= 09:30:03; zero cancel before 09:30:03)
    b = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_4to5", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_OPEN_MAX_CHASE_PCT": 3.5,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 20.30 and b.orders[0]["shares"] == 4900
    b.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    tick_at(mod, ctx, 2026, 12, 2, 9, 28, 0)
    assert b.orders[0]["status"] == 50
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 2)
    assert b.orders[0]["status"] == 50 and len(b.orders) == 1
    out_b = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)
    assert b.orders[0]["status"] == 54 and "触发09:30双保险B" in out_b
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)
    assert len(b.orders) == 2 and b.orders[1]["limit_px"] == 20.70 and b.orders[1]["status"] == 50
    b.set_tick("000158.SZ", 20.68, open_px=20.00, ask1=20.68, prev_close=20.00)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 8)
    assert len(b.orders) == 2
    record("R4_07", "R4-InsuranceB", "Insurance B waits till 09:30:03, cancels unfilled +1.5% pre-bury, chases ONCE within <=+3.5%")

    # R4_08: Insurance B Partial Fill (status 55 -> 53) deducts filled shares/cash + BUY_MAX_CASH + 56 full-fill race!
    b = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
        "BUY_MAX_CASH": 20000.0, "BUY_MIN_CASH": 15000.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["shares"] == 900
    b.fill_order(b.orders[0]["oid"], 20.30, partial_shares=600)
    assert b.orders[0]["status"] == 55
    b.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)
    assert b.orders[0]["status"] == 53
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)
    assert len(b.orders) == 2 and b.orders[1]["shares"] == 300 and b.orders[1]["status"] == 50
    assert (600 * 20.30 + b.orders[1]["shares"] * b.orders[1]["limit_px"]) <= 20000.0
    b2 = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b2.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.50,
    })
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 26, 0)
    b2.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    def fill_during_cancel(oid, aid, atype, c):
        b2.fill_order(oid, 20.30)
        return False
    mod2.cancel = fill_during_cancel
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 3)
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 4)
    assert len(b2.orders) == 1 and mod2._G_STATE["buy_single"]["done"]
    record("R4_08", "R4-InsB-Partial+Race", "Insurance B partial-fill 55->53 chases exact remaining <=BUY_MAX_CASH & 56 race never double-buys")

    # R4_09: Swap old position blocks 09:26 pre-bury until old clears & cash settles, then buys at 09:30+
    b2 = MockBroker(avail_cash=5000.0)
    b2.set_position("000525.SZ", 5000, 5000)
    b2.set_tick("000525.SZ", 5.00, open_px=5.00, bid1=4.99, prev_close=5.20)
    b2.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=21.25)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 5.20, "SELL_0925_CUT_BELOW": 5.10,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50,
    })
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 26, 0)
    assert len(b2.orders) == 1 and b2.orders[0]["c6"] == "000525"
    b2.fill_order(b2.orders[0]["oid"], 5.00)
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)
    assert len(b2.orders) == 2 and b2.orders[1]["c6"] == "688592" and b2.orders[1]["shares"] == 1400
    record("R4_09", "R4-SwapNoPreBury", "Swap with old position never pre-buries at 09:26; buys seamlessly after old clears")

    # R4_10: DRY_RUN Insurance B parity + cancel() returning False + exact 11:30:00 morning-close block
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
    })
    out1 = tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    b.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    out2 = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)
    assert "[DRY_RUN演练-未发真单]" in out1 and "触发09:30双保险B" in out2 and len(b.orders) == 0
    b_cf = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b_cf.add_order_raw("000158.SZ", status=50, tag="V23_PRE_TP", side="SELL", shares=100, limit_px=21.0)
    mod_cf, ctx_cf, _ = load_executor(b_cf, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"})
    mod_cf.cancel = lambda oid, aid, atype, c: False
    MockDateTime.set(2026, 12, 2, 10, 0, 0)
    buf_cf = io.StringIO()
    with redirect_stdout(buf_cf):
        c_res = mod_cf._cancel_orders(ctx_cf, "000158.SZ", mod_cf.TP_TAG)
    assert c_res == 0 and "WARN cancel返回False" in buf_cf.getvalue()
    b_mc = MockBroker(avail_cash=100000.0)
    b_mc.set_tick("000525.SZ", 5.05, open_px=4.85, ask1=5.06)
    mod_mc, ctx_mc, _ = load_executor(b_mc, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    })
    tick_at(mod_mc, ctx_mc, 2026, 12, 2, 11, 30, 0)
    assert len(b_mc.orders) == 0
    record("R4_10", "R4-DryInsB+CancelRet", "DRY_RUN Insurance B parity, cancel()==False handled, 11:30:00 exact close blocks new orders")



    # =========================================================================
    # Round 5 Real-World Big-QMT Pitfall Hardening (R5_01 - R5_08)
    # =========================================================================

    # R5_01: R5-P0-1 Disconnect POSITION==[] never locks sell_done; requires online + >=3 streaks (or DEAL)
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59, prev_close=10.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
    })
    tick_at(mod, ctx, 2026, 12, 3, 11, 20, 0)  # saw_pos=True, peak_pos=1000, guard_armed=True
    assert mod._G_STATE["sell_single"]["saw_pos"] and mod._G_STATE["sell_single"]["peak_pos"] == 1000
    orig_gtd_r5 = b.get_trade_detail_data
    # 1a: Full disconnect (ACCOUNT=[] and POSITION=[]) for 5 seconds -> zero_pos_streak stays 0, sell_done stays False!
    mod.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype in ("ACCOUNT", "POSITION") else orig_gtd_r5(aid, atype, dtype)
    for sec in range(5):
        tick_at(mod, ctx, 2026, 12, 3, 11, 21, sec)
    assert (not mod._G_STATE["sell_single"]["sell_done"]) and mod._G_STATE["sell_single"]["zero_pos_streak"] == 0
    # 1b: Partial reconnect (ACCOUNT online, POSITION=[] transiently for 2 ticks) -> streak reaches 2 (<3), sell_done stays False!
    mod.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype == "POSITION" else orig_gtd_r5(aid, atype, dtype)
    tick_at(mod, ctx, 2026, 12, 3, 11, 22, 0)
    tick_at(mod, ctx, 2026, 12, 3, 11, 22, 1)
    assert (not mod._G_STATE["sell_single"]["sell_done"]) and mod._G_STATE["sell_single"]["zero_pos_streak"] == 2
    # Recover POSITION -> streak resets to 0 and 13:45 guard STILL sells all 1000 shares!
    mod.get_trade_detail_data = orig_gtd_r5
    tick_at(mod, ctx, 2026, 12, 3, 11, 22, 5)
    assert mod._G_STATE["sell_single"]["zero_pos_streak"] == 0 and (not mod._G_STATE["sell_single"]["sell_done"])
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 0)
    assert len(b.orders) == 1 and b.orders[0]["shares"] == 1000
    # 1c: Genuine 3 consecutive online tot==0 ticks (with empty DEAL/ORDER) locks sell_done on 3rd tick ONLY!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000716.SZ", 1000, 1000)
    b2.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 0, 0)
    b2.set_position("000716.SZ", 0, 0)
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 0, 1)
    assert (not mod2._G_STATE["sell_single"]["sell_done"]) and mod2._G_STATE["sell_single"]["zero_pos_streak"] == 1
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 0, 2)
    assert (not mod2._G_STATE["sell_single"]["sell_done"]) and mod2._G_STATE["sell_single"]["zero_pos_streak"] == 2
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 0, 3)
    assert mod2._G_STATE["sell_single"]["sell_done"] and mod2._G_STATE["sell_single"]["zero_pos_streak"] == 3
    # 1d: Basket sell disconnect flash does not lock sell_done
    b3 = MockBroker(avail_cash=10000.0)
    b3.set_position("300085.SZ", 1000, 1000)
    b3.set_tick("300085.SZ", 22.00, open_px=21.50, bid1=21.99, prev_close=21.00)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-08",
        "SELL_BASKET": ["300085.SZ"], "SELL_BASKET_MODE": "CLOSE_CLEAR",
    })
    orig_gtd3 = b3.get_trade_detail_data
    mod3.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype == "POSITION" else orig_gtd3(aid, atype, dtype)
    tick_at(mod3, ctx3, 2026, 12, 8, 14, 55, 0)
    tick_at(mod3, ctx3, 2026, 12, 8, 14, 55, 1)
    assert not mod3._G_STATE["sell_basket"]["300085.SZ"]["sell_done"]
    mod3.get_trade_detail_data = orig_gtd3
    tick_at(mod3, ctx3, 2026, 12, 8, 14, 55, 2)
    assert len(b3.orders) == 1 and b3.orders[0]["side"] == "SELL"
    record("R5_01", "R5-P0-1-SellFlash", "Disconnect POSITION==[] never kills sell_done; requires online + 3 streaks (or DEAL) and resets on recovery")

    # R5_02: R5-P0-1 Swap gate _is_swap_cleared_and_settled online check + >=2 streak anti-flash
    b = MockBroker(avail_cash=200000.0)  # Ample spare cash!
    b.set_position("000525.SZ", 5000, 5000)
    b.set_tick("000525.SZ", 5.00, open_px=5.00, bid1=4.99, prev_close=5.20)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=21.25)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 5.20, "SELL_0925_CUT_BELOW": 0.0,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50,
    })
    orig_gtd_s = b.get_trade_detail_data
    # 2a: Offline disconnect (ACCOUNT=[] & POSITION=[]) for 3 ticks -> blocked!
    mod.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype in ("ACCOUNT", "POSITION") else orig_gtd_s(aid, atype, dtype)
    for sec in range(3):
        tick_at(mod, ctx, 2026, 12, 2, 9, 30, sec)
    assert len(b.orders) == 0 and mod._G_STATE["swap_zero_streak"] == 0
    # 2b: Online single-frame POSITION=[] flash (without DEAL covering 5000) -> blocked (streak=1 < 2)!
    mod.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype == "POSITION" else orig_gtd_s(aid, atype, dtype)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)
    assert len(b.orders) == 0 and mod._G_STATE["swap_zero_streak"] == 1
    # Recover POSITION -> streak resets to 0
    mod.get_trade_detail_data = orig_gtd_s
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)
    assert len(b.orders) == 0 and mod._G_STATE["swap_zero_streak"] == 0
    # 2c: Genuine 2 consecutive online tot==0 ticks starts 12s buffer at tick 2 -> cash arrival or +12s releases swap buy!
    b.set_position("000525.SZ", 0, 0)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)
    assert len(b.orders) == 0  # Tick 1 of 2 still holds
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 6)  # Tick 2 confirms zero & starts settlement clock
    assert len(b.orders) == 0  # Buffer just started (cash not arrived yet)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 18)  # >= 12s buffer elapsed -> releases swap buy!
    assert len(b.orders) == 1 and b.orders[0]["code"] == "688592.SH"
    record("R5_02", "R5-P0-1-SwapGate", "Swap gate blocks offline & 1-frame POSITION==[] flash; unlocks only on online >=2 ticks or DEAL")

    # R5_03: R5-P0-2 Zero ContextInfo._v23_state + immune to handlebar deep-copy rollback
    assert "_v23_state" not in V23_SRC, "R5-P0-2 VIOLATION: _v23_state still in v23 source!"
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=21.25)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50,
    })
    init_ctx_snapshot = dict(ctx.__dict__)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 1 and mod._CTX_STATES[id(ctx)]["buy_single"]["sent"]
    assert not hasattr(ctx, "_v23_state")
    # Simulate C++ handlebar rollback restoring ctx.__dict__ AND trying to poison ctx._v23_state
    ctx.__dict__.clear()
    ctx.__dict__.update(init_ctx_snapshot)
    ctx._v23_state = mod._new_global_state()  # Poison attempt!
    mod.handlebar(ctx)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)
    assert len(b.orders) == 1, "Double buy triggered after ContextInfo rollback!"
    record("R5_03", "R5-P0-2-Rollback", "Zero _v23_state binding & 100% immune to ContextInfo handlebar deep-copy rollback")

    # R5_04: R5-P1-1 init() calls subscribe_quote('tick','',0) deduplicated + subscribe_whole_quote fallback
    b = MockBroker(avail_cash=100000.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "300085.SZ"],
        "SELL_BASKET": ["300461.SZ", "000525.SZ"],
    })
    assert ctx.subscribed_quotes == [
        ("300085.SZ", "tick", "", 0),
        ("300461.SZ", "tick", "", 0),
        ("000525.SZ", "tick", "", 0),
    ]
    assert ctx.universe == ["300085.SZ", "300461.SZ", "000525.SZ"]
    # Also verify single-stock BUY_CODE + SELL_CODE subscribe_quote
    mod_s, ctx_s, _ = load_executor(b, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH", "BUY_OPEN_REF_PX": 20.0,
        "SELL_CODE": "000158.SZ",
    })
    assert ctx_s.subscribed_quotes == [("688592.SH", "tick", "", 0), ("000158.SZ", "tick", "", 0)]
    # Legacy ContextInfo without subscribe_quote falls back to subscribe_whole_quote + set_universe
    class LegacyCtx:
        def __init__(self):
            self.whole = []
            self.uni = []
            self.timers = []
        def set_account(self, a):
            pass
        def subscribe_whole_quote(self, codes, callback=None):
            assert callable(callback), f"subscribe_whole_quote requires callable callback, got {callback!r}"
            self.whole.append(list(codes))
        def set_universe(self, codes):
            self.uni = list(codes)
        def run_time(self, f, iv, dt):
            self.timers.append((f, iv, dt))
    lctx = LegacyCtx()
    with redirect_stdout(io.StringIO()):
        mod.init(lctx)
    assert lctx.whole == [["300085.SZ", "300461.SZ", "000525.SZ"]]
    assert lctx.uni == ["300085.SZ", "300461.SZ", "000525.SZ"]
    record("R5_04", "R5-P1-1-Subscribe", "init() calls deduplicated subscribe_quote(code,'tick','',0) & falls back to subscribe_whole_quote")

    # R5_05: R5-P1-1 Stale yesterday timetag/time rejected (prevents high pollution & false triggers)
    b = MockBroker(avail_cash=100000.0)
    b.set_position("000716.SZ", 1000, 1000)
    yday_ms = int(RealDateTime(2026, 12, 1, 15, 0, 0).timestamp() * 1000)
    yday_sec = int(RealDateTime(2026, 12, 1, 14, 59, 0).timestamp())
    today_ms = int(RealDateTime(2026, 12, 2, 9, 30, 5).timestamp() * 1000)
    mod_f, ctx_f, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 6.5,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000525.SZ", "BUY_TRIGGER_PX": 5.00, "BUY_LIMIT_PX": 5.50,
    })
    assert not mod_f._is_tick_fresh_today({"timetag": "20261201 15:00:00"}, "2026-12-02")
    assert not mod_f._is_tick_fresh_today({"timetag": "2026-12-01 14:59:59"}, "2026-12-02")
    assert not mod_f._is_tick_fresh_today({"timetag": yday_ms}, "2026-12-02")
    assert not mod_f._is_tick_fresh_today({"time": yday_sec}, "2026-12-02")
    assert mod_f._is_tick_fresh_today({"timetag": "20261202 09:26:00"}, "2026-12-02")
    assert mod_f._is_tick_fresh_today({"timetag": today_ms}, "2026-12-02")
    assert mod_f._is_tick_fresh_today({"lastPrice": 10.0}, "2026-12-02")
    # Yesterday tick with high=10.95 & breakout price 5.20 must NOT pollute intraday_high or trigger buy!
    b.set_tick("000716.SZ", 10.50, open_px=10.20, high_px=10.95, bid1=10.49, prev_close=10.00)
    b.ticks["000716.SZ"]["timetag"] = "20261201 15:00:00"
    b.set_tick("000525.SZ", 5.20, open_px=5.10, high_px=5.25, ask1=5.20)
    b.ticks["000525.SZ"]["timetag"] = yday_ms
    out_st = tick_at(mod_f, ctx_f, 2026, 12, 2, 13, 45, 0)
    assert "过滤隔日旧行情快照" in out_st and len(b.orders) == 0
    assert mod_f._G_STATE["sell_single"]["intraday_high"] == 0.0
    assert not mod_f._G_STATE["sell_single"]["guard_armed"]
    # Today tick arrives -> intraday_high is strictly today's 10.20 (NOT yesterday's 10.95!), so 13:45 guard stays un-armed!
    b.set_tick("000716.SZ", 10.10, open_px=10.05, high_px=10.20, bid1=10.09, prev_close=10.00)
    b.ticks["000716.SZ"]["timetag"] = "20261202 13:45:05"
    tick_at(mod_f, ctx_f, 2026, 12, 2, 13, 45, 5)
    assert mod_f._G_STATE["sell_single"]["intraday_high"] == 10.20
    assert (not mod_f._G_STATE["sell_single"]["guard_armed"]) and len(b.orders) == 0
    record("R5_05", "R5-P1-1-StaleTick", "Stale yesterday timetag/time rejected; prevents intraday_high pollution & false breakout")

    # R5_06: R5-P1-2 orderError_callback async & sync pre-check rejection recovery with 2s backoff + cap 5
    # 6a: Async orderError_callback on BUY (order never enters ORDER) -> obeys 2s backoff, recovers cleanly!
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    async_drop = [True]
    orig_pass_a = b.passorder
    def pass_drop_no_order(*args):
        if async_drop[0]:
            return "ASYNC_ERR_PENDING"
        return orig_pass_a(*args)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    mod.passorder = pass_drop_no_order
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert len(b.orders) == 0 and mod._G_STATE["buy_single"]["sent"]
    buf_oe = io.StringIO()
    with redirect_stdout(buf_oe):
        mod.orderError_callback(ctx, MockObj(orderCode="002651.SZ", opType=23, userOrderId="V23_SEMI_AUTO_B"), "gateway price limit")
    assert "[ORDER_ERROR_CALLBACK]" in buf_oe.getvalue()
    # At +1s (09:30:01) MUST NOT blindly resend (2s backoff enforced)!
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert mod._G_STATE["buy_single"]["sent"] and len(b.orders) == 0
    # At +2s (09:30:02) recovers and sends real order!
    async_drop[0] = False
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 2)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 50
    # 6b: Synchronous orderError_callback inside passorder on BUY + permanent cap at 5
    b2 = MockBroker(avail_cash=100000.0)
    b2.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.01)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    def sync_err_pass(*args):
        mod2.orderError_callback(ctx2, MockObj(orderCode="002651.SZ", opType=23, userOrderId="V23_SEMI_AUTO_B"), "sync precheck fail")
        return ""
    mod2.passorder = sync_err_pass
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)
    assert (not mod2._G_STATE["buy_single"]["sent"]) and mod2._G_STATE["buy_single"]["send_err_cnt"] == 1
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 1)  # +1s backoff blocks resend
    assert mod2._G_STATE["buy_single"]["send_err_cnt"] == 1
    for tsec in (2, 4, 6, 8, 10):
        tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, tsec)
    assert mod2._G_STATE["buy_single"]["send_err_cnt"] == 5 and mod2._G_STATE["buy_single"]["done"] and mod2._G_STATE["buy_single"]["retry_exhausted"]
    # 6c: Async orderError_callback on SELL recovers in 2s without 12s stall!
    b3 = MockBroker(avail_cash=10000.0)
    b3.set_position("000716.SZ", 1000, 1000)
    b3.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2", "SELL_PRE_CLOSE": 10.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    s_drop = [True]
    orig_pass3 = b3.passorder
    mod3.passorder = lambda *a: "DROP" if s_drop[0] else orig_pass3(*a)
    tick_at(mod3, ctx3, 2026, 12, 3, 14, 55, 0)
    assert len(b3.orders) == 0 and mod3._G_STATE["sell_single"]["sell_active"]
    with redirect_stdout(io.StringIO()):
        mod3.orderError_callback(ctx3, MockObj(orderCode="000716.SZ", opType=24, userOrderId="V23_SEMI_AUTO_S"), "sell precheck err")
    tick_at(mod3, ctx3, 2026, 12, 3, 14, 55, 1)
    assert len(b3.orders) == 0
    s_drop[0] = False
    tick_at(mod3, ctx3, 2026, 12, 3, 14, 55, 2)
    assert len(b3.orders) == 1 and b3.orders[0]["side"] == "SELL"
    # 6d: Async orderError_callback on TP_TAG re-hangs TP_TAG after 2s backoff!
    b4 = MockBroker(avail_cash=10000.0)
    b4.set_position("688592.SH", 1000, 1000)
    b4.set_tick("688592.SH", 20.00, open_px=20.00, bid1=19.99)
    mod4, ctx4, _ = load_executor(b4, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tp_drop = [True]
    orig_pass4 = b4.passorder
    mod4.passorder = lambda *a: "DROP_TP" if tp_drop[0] else orig_pass4(*a)
    tick_at(mod4, ctx4, 2026, 12, 3, 9, 26, 0)
    assert mod4._G_STATE["sell_single"]["pre_tp_sent"] and len(b4.orders) == 0
    with redirect_stdout(io.StringIO()):
        mod4.orderError_callback(ctx4, MockObj(orderCode="688592.SH", opType=24, userOrderId="V23_PRE_TP"), "tp precheck err")
    tp_drop[0] = False
    tick_at(mod4, ctx4, 2026, 12, 3, 9, 30, 0)  # +240s >= 2s unlocks pre_tp_sent -> re-hangs TP_TAG immediately!
    assert len(b4.orders) == 1 and b4.orders[0]["tag"] == "V23_PRE_TP"
    record("R5_06", "R5-P1-2-OrderErrCB", "orderError_callback handles sync/async BUY, SELL & TP_TAG precheck rejects with 2s backoff & 5-cap")

    # R5_07: R5-P1-2 _cancel_orders requires non-empty m_strOrderSysID (ignores fake m_strOrderID) & checks cancel() bool
    b = MockBroker(avail_cash=10000.0)
    cancel_calls = []
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"})
    mod.get_trade_detail_data = lambda aid, atype, dtype: [
        MockObj(m_strInstrumentID="000158", m_nOrderStatus=49, m_strOrderSysID="", m_strOrderID="FAKE_NO_USE", m_strRemark="V23_PRE_TP", m_strOptName="限价卖出"),
        MockObj(m_strInstrumentID="000158", m_nOrderStatus=50, m_strOrderSysID="SYS888", m_strRemark="V23_PRE_TP", m_strOptName="限价卖出"),
    ]
    ret_val = [False]
    def mock_cancel_strict(oid, aid, atype, c):
        cancel_calls.append(oid)
        return ret_val[0]
    mod.cancel = mock_cancel_strict
    MockDateTime.set(2026, 12, 2, 10, 0, 0)
    buf_c1 = io.StringIO()
    with redirect_stdout(buf_c1):
        cnt1 = mod._cancel_orders(ctx, "000158.SZ", mod.TP_TAG)
    assert cnt1 == 0 and cancel_calls == ["SYS888"]
    assert "m_strOrderSysID为空" in buf_c1.getvalue() and "WARN cancel返回False" in buf_c1.getvalue()
    ret_val[0] = True
    buf_c2 = io.StringIO()
    with redirect_stdout(buf_c2):
        cnt2 = mod._cancel_orders(ctx, "000158.SZ", mod.TP_TAG)
    assert cnt2 == 1 and cancel_calls == ["SYS888", "SYS888"] and "[LIVE已发撤单]" in buf_c2.getvalue()
    record("R5_07", "R5-P1-2-CancelSysID", "_cancel_orders ignores empty m_strOrderSysID/fake m_strOrderID and validates cancel() bool")

    # R5_08: R5-P1-3 NTP clock drift warning (60s throttle, non-blocking) & dynamic run_time anchor
    b = MockBroker(avail_cash=100000.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_OPEN_PRE_BURY": False,
    }, init_dt=(2026, 12, 2, 9, 25, 30))
    assert ctx.timers[0] == ("on_timer", "1nSecond", "2026-12-02 00:00:00")
    drift_ms = int((RealDateTime(2026, 12, 2, 9, 30, 0).timestamp() + 5.5) * 1000)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40, prev_close=18.48)
    b.ticks["000158.SZ"]["timetag"] = drift_ms
    out_d1 = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert "[CLOCK DRIFT WARNING]" in out_d1 and len(b.orders) == 1  # Warns WITHOUT blocking order!
    # Within 60s (09:30:30): throttled -> no duplicate warning
    b.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 30, 30).timestamp() + 6.0) * 1000)
    out_d2 = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 30)
    assert "[CLOCK DRIFT WARNING]" not in out_d2
    # After 60s (09:31:05): alerts again if still >5.0s drift
    b.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 31, 5).timestamp() - 5.2) * 1000)
    out_d3 = tick_at(mod, ctx, 2026, 12, 2, 9, 31, 5)
    assert "[CLOCK DRIFT WARNING]" in out_d3
    # After 60s (09:32:10) with <= 5.0s L1 drift (2.84s) -> clean
    b.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 32, 10).timestamp() + 2.84) * 1000)
    out_d4 = tick_at(mod, ctx, 2026, 12, 2, 9, 32, 10)
    assert "[CLOCK DRIFT WARNING]" not in out_d4
    record("R5_08", "R5-P1-3-ClockDrift", "Dynamic today run_time anchor & non-blocking [CLOCK DRIFT WARNING] (>5.0s, 60s throttle)")



    # =========================================================================
    # Round 6 Zero-Defect Convergence Audit Tests (R6_01 - R6_08)
    # =========================================================================

    # R6_01: Insurance B chase_pending immune to disconnect [] flash & cash-thaw lag
    # 1a: Disconnect (ACCOUNT=[], ORDER=[], POSITION=[]) during chase_pending does NOT flip chase_mode or double-buy!
    b = MockBroker(avail_cash=200000.0, freeze_buy_cash=True, enforce_cage=True)
    b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.50,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1
    b.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    def fill_no_cancel(oid, aid, atype, c):
        b.fill_order(oid, 20.30)
        return False
    mod.cancel = fill_no_cancel
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 3)  # chase_pending=True, order actually filled 56!
    orig_gtd_r6 = b.get_trade_detail_data
    mod.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype in ("ACCOUNT", "ORDER", "POSITION") else orig_gtd_r6(aid, atype, dtype)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 4)  # Disconnect blip -> MUST keep chase_pending=True, NOT chase_mode=True!
    assert mod._G_STATE["buy_single"]["chase_pending"] and (not mod._G_STATE["buy_single"]["chase_mode"])
    mod.get_trade_detail_data = orig_gtd_r6
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)  # Reconnected -> sees full fill, done=True, zero double buy!
    assert len(b.orders) == 1 and mod._G_STATE["buy_single"]["done"]

    # 1b: Cash-thaw lag after 50->54 cancel does NOT permanently kill buy with done=True!
    b2 = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b2.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.995,
    })
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 26, 0)
    b2.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    def cancel_delay_cash(oid, aid, atype, c):
        for o in b2.orders:
            if o["oid"] == oid:
                o["status"] = 54
        return True
    mod2.cancel = cancel_delay_cash  # ORDER flips to 54 immediately, but avail_cash lags at ~530 RMB!
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 3)
    for sec in (4, 5, 6):
        tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, sec)
        assert not mod2._G_STATE["buy_single"]["done"]  # Must NOT abort during thaw lag!
    b2.avail_cash = 100000.0  # Cash finishes thawing at 09:30:07!
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 7)
    assert len(b2.orders) == 2 and b2.orders[1]["shares"] > 4000 and b2.orders[1]["status"] == 50
    # 1c: BUY_CASH_RATIO=0.80 (20k free cash left, 80k thawing) waits for 80k thaw instead of quarter-size buy!
    b3 = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b3.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    mod3, ctx3, _ = load_executor(b3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.80,
    })
    tick_at(mod3, ctx3, 2026, 12, 2, 9, 26, 0)
    b3.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    mod3.cancel = lambda oid, aid, atype, c: ([o.__setitem__("status", 54) for o in b3.orders if o["oid"] == oid] and True)
    tick_at(mod3, ctx3, 2026, 12, 2, 9, 30, 3)
    tick_at(mod3, ctx3, 2026, 12, 2, 9, 30, 4)  # avail still ~20k (< 80k target) -> waits!
    assert len(b3.orders) == 1
    b3.avail_cash = 100000.0
    tick_at(mod3, ctx3, 2026, 12, 2, 9, 30, 5)  # thawed -> buys full ~80k (3800 shares)!
    assert len(b3.orders) == 2 and b3.orders[1]["shares"] >= 3800
    record("R6_01", "R6-P0-1-InsBThaw", "Insurance B immune to disconnect [] double-buy and m_dAvailable thaw lag (incl. partial free cash)")

    # R6_02: Timeout buy cancel does NOT mark canceled=True when offline or cancel() fails
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 5.05, open_px=4.85, ask1=5.06)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 0, 0)
    assert len(b.orders) == 1
    orig_gtd_t = b.get_trade_detail_data
    mod.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype in ("ACCOUNT", "ORDER") else orig_gtd_t(aid, atype, dtype)
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 0)  # Offline at cutoff!
    assert not mod._G_STATE["buy_single"]["canceled"]
    mod.get_trade_detail_data = orig_gtd_t
    orig_can_t = b.cancel
    mod.cancel = lambda oid, aid, atype, c: False  # cancel() temporarily returns False!
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 1)
    assert (not mod._G_STATE["buy_single"]["canceled"]) and b.orders[0]["status"] == 50
    mod.cancel = orig_can_t
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 2)  # Recovers & cancels cleanly!
    assert mod._G_STATE["buy_single"]["canceled"] and b.orders[0]["status"] == 54
    record("R6_02", "R6-P0-2-TimeoutCancel", "Timeout buy cancel retries across offline/cancel()==False instead of abandoning live order")

    # R6_03: _is_sell_row never misclassifies BUY (off=48, d=49 or op=23) + offline init base_sold_vol=None
    b = MockBroker(avail_cash=10000.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"})
    assert not mod._is_sell_row(MockObj(m_strRemark="", m_strOptName="", m_nOffsetFlag=48, m_nDirection=49))
    assert not mod._is_sell_row(MockObj(m_strRemark="", m_strOptName="", m_nOpType=23, m_nOffsetFlag=49, m_nDirection=49))
    assert mod._is_sell_row(MockObj(m_strRemark="", m_strOptName="", m_nOffsetFlag=49, m_nDirection=48))
    assert mod._is_sell_row(MockObj(m_strRemark="V23_SEMI_AUTO_S", m_strOptName="", m_nOffsetFlag=48, m_nDirection=48))
    # Offline init (DEAL throws) with prior 1000-share sell before init() must NOT prematurely mark deal_covered!
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000716.SZ", 1000, 1000)
    b2.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    b2.deals.append({"c6": "000716", "code": "000716.SZ", "side": "SELL", "opt_name": "限价卖出",
                     "vol": 1000, "px": 10.1, "amt": 10100.0, "tag": "OTHER", "oid": "OLD1"})
    orig_gtd_d = b2.get_trade_detail_data
    fail_deal = [True]
    def gtd_fail_deal(aid, atype, dtype):
        if fail_deal[0] and dtype in ("DEAL", "ORDER"):
            raise RuntimeError("deal init offline")
        return orig_gtd_d(aid, atype, dtype)
    b2.get_trade_detail_data = gtd_fail_deal
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
    })
    assert mod2._G_STATE["sell_single"]["base_sold_vol"] is None
    fail_deal[0] = False
    b2.set_position("000716.SZ", 0, 0)
    tick_at(mod2, ctx2, 2026, 12, 3, 10, 0, 1)  # Must require 3 streaks rather than falsely using OLD1 deal!
    assert (not mod2._G_STATE["sell_single"]["sell_done"]) and mod2._G_STATE["sell_single"]["zero_pos_streak"] == 1
    record("R6_03", "R6-P1-1-DealSide", "_is_sell_row blocks BUY miscount (off=48/op=23) & offline init DEAL safe")

    # R6_04: orderError_callback resilient to None/str/raising-obj/SZ000001 & unknown error does not poison unsent basket
    b = MockBroker(avail_cash=300000.0)
    b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    class BadObj:
        def __getattr__(self, name):
            raise RuntimeError("boom")
    # 4a: Weird passorderInfo objects must never raise; unsent/done basket slots untouched!
    mod._G_STATE["buy_basket"]["300085.SZ"]["sent"] = True
    mod._G_STATE["buy_basket"]["300461.SZ"]["done"] = True
    mod._G_STATE["buy_basket"]["300461.SZ"]["sent"] = True
    # 688502.SH remains sent=False
    with redirect_stdout(io.StringIO()):
        mod.orderError_callback(ctx, None, "err")
        mod.orderError_callback(ctx, "raw str error", "")
        mod.orderError_callback(ctx, BadObj(), "bad obj")
    assert mod._G_STATE["buy_basket"]["300085.SZ"]["send_err_cnt"] == 3
    assert mod._G_STATE["buy_basket"]["300461.SZ"]["send_err_cnt"] == 0
    assert mod._G_STATE["buy_basket"]["688502.SH"]["send_err_cnt"] == 0
    # 4b: Exchange-prefixed SZ000001 matches 000001.SZ
    assert mod._norm_err_code6("SZ000001") == "000001" and mod._norm_err_code6("SH600000") == "600000"
    # 4c: TP_TAG async orderError_callback with opType=24 & NO userOrderId unlocks pre_tp_sent cleanly!
    b_tp = MockBroker(avail_cash=10000.0)
    b_tp.set_position("688592.SH", 1000, 1000)
    b_tp.set_tick("688592.SH", 20.00, open_px=20.00, bid1=19.99)
    mod_tp, ctx_tp, _ = load_executor(b_tp, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tp_drop = [True]
    orig_ptp = b_tp.passorder
    mod_tp.passorder = lambda *a: "DROP" if tp_drop[0] else orig_ptp(*a)
    tick_at(mod_tp, ctx_tp, 2026, 12, 3, 9, 26, 0)
    with redirect_stdout(io.StringIO()):
        mod_tp.orderError_callback(ctx_tp, MockObj(orderCode="SH688592", opType=24), "tp err no tag")
    assert mod_tp._G_STATE["sell_single"]["pre_tp_error_pending"]
    tp_drop[0] = False
    tick_at(mod_tp, ctx_tp, 2026, 12, 3, 9, 30, 0)
    assert len(b_tp.orders) == 1 and b_tp.orders[0]["tag"] == "V23_PRE_TP"
    record("R6_04", "R6-P1-2-ErrCBSafe", "orderError_callback resilient to None/str/BadObj/SZ-prefix/no-tag-TP without poisoning legs")

    # R6_05: timetag YYYYMMDDHHMMSS.fff, 1970 sentinel allowed, clock drift silent in 09:25-09:29 & lunch
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40, prev_close=18.48)
    b.ticks["000158.SZ"]["timetag"] = "19700101 08:00:00"
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33,
    })
    d_frac, ts_frac = mod._parse_tick_timestamp({"timetag": "20261202093001.500"})
    assert d_frac == "2026-12-02" and ts_frac is not None and abs((ts_frac % 1.0) - 0.5) < 1e-4
    assert mod._is_tick_fresh_today({"timetag": "19700101 08:00:00"}, "2026-12-02")
    assert mod._is_tick_fresh_today({"timetag": 0}, "2026-12-02")
    assert not mod._is_tick_fresh_today({"timetag": "20261201 15:00:00"}, "2026-12-02")
    # 09:26 pre-open with 09:25:00 tick does NOT spam CLOCK DRIFT WARNING; 13:00:01 with 11:29:59 tick does NOT spam!
    b.ticks["000158.SZ"]["timetag"] = "20261202 09:25:00"
    out_pre = tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert "[CLOCK DRIFT WARNING]" not in out_pre and len(b.orders) == 1
    b.ticks["000158.SZ"]["timetag"] = "20261202 11:29:59"
    out_lun = tick_at(mod, ctx, 2026, 12, 2, 13, 0, 1)
    assert "[CLOCK DRIFT WARNING]" not in out_lun
    record("R6_05", "R6-P1-3-TimeEdge", "Parses YYYYMMDDHHMMSS.fff, allows 1970/0 sentinel, suppresses 09:25 & 13:00 drift noise")

    # R6_06: Single-stock & cross-stock swap with R5-P0-1 (DEAL fast path + 2-tick lag path) never deadlocks
    # 6a: Same-stock SELL_CODE == BUY_CODE == 000525.SZ sells old 1000 -> DEAL covered -> buys new 000525.SZ cleanly!
    b = MockBroker(avail_cash=5000.0)
    b.set_position("000525.SZ", 1000, 1000)
    b.set_tick("000525.SZ", 5.00, open_px=5.00, bid1=4.99, ask1=5.01, prev_close=5.20)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 5.20, "SELL_0925_CUT_BELOW": 5.10,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000525.SZ", "BUY_OPEN_REF_PX": 5.00, "BUY_LIMIT_PX": 5.72,
        "BUY_MIN_CASH": 4000.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["side"] == "SELL"
    b.fill_order(b.orders[0]["oid"], 5.00)  # DEAL covers 1000 shares immediately, cash arrives!
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)  # Fast path (1 tick!) sells complete -> buys new 000525!
    assert len(b.orders) == 2 and b.orders[1]["side"] == "BUY" and b.orders[1]["c6"] == "000525"
    # 6b: Cross-stock swap when DEAL lags (empty DEAL) -> 2nd online zero tick unlocks cleanly!
    b2 = MockBroker(avail_cash=5000.0)
    b2.set_position("002261.SZ", 2000, 2000)
    b2.set_tick("002261.SZ", 25.00, open_px=25.00, bid1=24.99, prev_close=26.00)
    b2.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "002261.SZ", "SELL_PRE_CLOSE": 26.00, "SELL_0925_CUT_BELOW": 25.50,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ", "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33,
    })
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 26, 0)
    b2.fill_order(b2.orders[0]["oid"], 25.00)
    b2.deals.clear()  # Simulate DEAL & ORDER status lag behind POSITION=0!
    b2.orders[0]["status"] = 50
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 0)  # Tick 1/2 holds
    assert len(b2.orders) == 1
    tick_at(mod2, ctx2, 2026, 12, 2, 9, 30, 1)  # Tick 2/2 unlocks & buys!
    assert len(b2.orders) == 2 and b2.orders[1]["c6"] == "000158"
    record("R6_06", "R6-SwapConvergence", "Same-stock & cross-stock swap with R5-P0-1 (DEAL fast + 2-tick lag) zero deadlock")

    # R6_07: run_time anchor 00:00:00 ensures 09:15 DRY_RUN drill fires immediately without 10-min wait
    b = MockBroker(avail_cash=100000.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": True, "TRADE_DATE": "2026-12-02"}, init_dt=(2026, 12, 2, 9, 15, 0))
    assert ctx.timers[0] == ("on_timer", "1nSecond", "2026-12-02 00:00:00")
    out_0915 = tick_at(mod, ctx, 2026, 12, 2, 9, 15, 1)
    assert "[DRY_RUN待机]" in out_0915 and len(b.orders) == 0
    record("R6_07", "R6-RunTime0915", "run_time today 00:00:00 fires immediately at 09:15 DRY_RUN & 09:25:05 startup")

    # R6_08: ciccwm_etf_smoke_test_v1.py Static Gates + Full High-Fidelity Offline Simulation
    etf_path = os.path.join(BASE_DIR, "ciccwm_etf_smoke_test_v1.py")
    with open(etf_path, "rb") as _ef:
        etf_raw = _ef.read()
        etf_src = etf_raw.decode("gbk")
    assert etf_raw.splitlines()[0].decode("ascii") == "#encoding:gbk"
    assert etf_src.encode("gbk") == etf_raw
    assert "_v23_state" not in etf_src
    etf_tree = ast.parse(etf_raw)
    for node in ast.walk(etf_tree):
        assert not isinstance(node, ast.JoinedStr)
        if hasattr(ast, "NamedExpr"):
            assert not isinstance(node, ast.NamedExpr)
        if hasattr(ast, "AnnAssign"):
            assert not isinstance(node, ast.AnnAssign)
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None
            for a in node.args.args + node.args.kwonlyargs:
                assert a.annotation is None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "round"

    def load_etf(broker, overrides, init_dt=(2026, 12, 2, 10, 0, 0)):
        MockDateTime.set(*init_dt)
        m = types.ModuleType("etf_smoke_sandbox")
        m.__dict__["get_trade_detail_data"] = broker.get_trade_detail_data
        m.__dict__["passorder"] = broker.passorder
        m.__dict__["cancel"] = broker.cancel
        exec(compile(etf_raw, etf_path, "exec"), m.__dict__)
        m.__dict__["datetime"] = MockDateTime
        for k, v in overrides.items():
            setattr(m, k, v)
        cx = MockContextInfo(broker)
        bf = io.StringIO()
        with redirect_stdout(bf):
            m.init(cx)
        return m, cx, bf.getvalue()

    # 8a: Bad configs (BUY_SHARES=200, ACCOUNT_ID=23270291) hard blocked
    for bad_ov in ({"BUY_SHARES": 200}, {"ACCOUNT_ID": "23270291"}, {"DRY_RUN": "False"}):
        be = MockBroker(avail_cash=1000.0)
        me, _, oe = load_etf(be, bad_ov)
        assert me._G_STATE["blocked"] and "HARD_BLOCK" in oe
    # 8b: Stale yesterday timetag rejected; today 0.001 precision cage + 3-arg orderError_callback + T+0 sell + disconnect safe
    be = MockBroker(avail_cash=1000.0, enforce_cage=True)
    be.set_tick("513130.SH", 0.445, open_px=0.440, ask1=0.446, bid1=0.445, prev_close=0.440)
    be.ticks["513130.SH"]["timetag"] = "20261201 15:00:00"
    me, cxe, _ = load_etf(be, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_TRIGGER_PX": 0.442, "AUTO_SELL_AFTER_SEC": 60})
    assert cxe.timers[0] == ("on_timer", "1nSecond", "2026-12-02 00:00:00")
    out_st_e = tick_at(me, cxe, 2026, 12, 2, 10, 0, 1)
    assert len(be.orders) == 0 and "过滤隔日旧行情快照" in out_st_e
    be.ticks["513130.SH"]["timetag"] = "20261202 10:00:02"
    tick_at(me, cxe, 2026, 12, 2, 10, 0, 2)
    assert len(be.orders) == 1 and be.orders[0]["shares"] == 100 and be.orders[0]["limit_px"] == 0.454  # round3(max(0.446*1.018, 0.446+0.008))!
    # Simulate async 3-arg orderError_callback -> unlocks buy_sent, retries after 2s!
    with redirect_stdout(io.StringIO()):
        me.orderError_callback(cxe, MockObj(opType=23, userOrderId="ETF_SMOKE_B"), "test async reject")
    assert not me._G_STATE["buy_sent"]
    me._G_STATE["buy_err_ts"] -= 3.0
    tick_at(me, cxe, 2026, 12, 2, 10, 0, 5)
    assert len(be.orders) == 2
    be.fill_order(be.orders[1]["oid"], 0.446)
    be.positions["513130"]["can_use"] = 100  # T+0 ETF immediately sellable!
    tick_at(me, cxe, 2026, 12, 2, 10, 0, 6)   # polls 56
    tick_at(me, cxe, 2026, 12, 2, 10, 0, 7)   # sees T+0 can=100, sets can_use_ts
    me._G_STATE["can_use_ts"] -= 61.0
    tick_at(me, cxe, 2026, 12, 2, 10, 1, 8)   # sends SELL 100 shares at bid1-0.002 = 0.443!
    assert len(be.orders) == 3 and be.orders[2]["side"] == "SELL" and be.orders[2]["limit_px"] == 0.443
    # Disconnect POSITION=[] flash before fill does NOT falsely lock pos_zero_ts!
    orig_gtd_e = be.get_trade_detail_data
    me.get_trade_detail_data = lambda aid, atype, dtype: [] if dtype in ("ACCOUNT", "POSITION") else orig_gtd_e(aid, atype, dtype)
    tick_at(me, cxe, 2026, 12, 2, 10, 1, 9)
    assert me._G_STATE["pos_zero_ts"] == 0.0
    me.get_trade_detail_data = orig_gtd_e
    be.fill_order(be.orders[2]["oid"], 0.445)
    be.avail_cash += 10.0
    tick_at(me, cxe, 2026, 12, 2, 10, 1, 10)
    assert me._G_STATE["cash_done"]
    # 8c: Restart on same day with existing ETF_SMOKE_B blocks duplicate buy!
    me2, _, out_dup = load_etf(be, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_TRIGGER_PX": 0.442})
    assert me2._G_STATE["cash_done"] and "防重复买入" in out_dup
    record("R6_08", "R6-ETFSmoke", "ciccwm_etf_smoke_test_v1 GBK/AST/0.001-cage/stale-tick/3arg-ErrCB/disconnect/anti-dup/E2E PASS")


    # =========================================================================
    # Round 7 Zero-Defect Gatekeeper Audit Tests (R7_01 - R7_04)
    # =========================================================================

    # R7_01: ciccwm_etf_smoke_test_v1 blocks morning-close 11:30:00..11:30:05 and resumes cleanly at 13:00:00
    be_lc = MockBroker(avail_cash=1000.0, enforce_closing_rules=True)
    be_lc.set_tick("513130.SH", 0.445, open_px=0.440, ask1=0.446, bid1=0.445, prev_close=0.440)
    me_lc, cxe_lc, _ = load_etf(be_lc, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_TRIGGER_PX": 0.442, "AUTO_SELL_AFTER_SEC": 60}, init_dt=(2026, 12, 2, 11, 29, 0))
    for sec in range(0, 6):
        tick_at(me_lc, cxe_lc, 2026, 12, 2, 11, 30, sec)
    assert len(be_lc.orders) == 0 and (not me_lc._G_STATE["cash_done"])
    tick_at(me_lc, cxe_lc, 2026, 12, 2, 13, 0, 0)
    assert len(be_lc.orders) == 1 and be_lc.orders[0]["status"] == 50
    be_lc.fill_order(be_lc.orders[0]["oid"], 0.446)
    be_lc.positions["513130"]["can_use"] = 100
    tick_at(me_lc, cxe_lc, 2026, 12, 2, 13, 0, 1)
    tick_at(me_lc, cxe_lc, 2026, 12, 2, 13, 0, 2)
    me_lc._G_STATE["can_use_ts"] -= 61.0
    tick_at(me_lc, cxe_lc, 2026, 12, 2, 13, 1, 3)
    assert len(be_lc.orders) == 2 and be_lc.orders[1]["side"] == "SELL"
    record("R7_01", "R7-ETF-1130Close", "ciccwm_etf_smoke_test_v1 blocks 11:30:00..11:30:05 lunch close and resumes at 13:00:00")

    # R7_02: Buy 56/53 terminal fill sets done=True cleanly (protects BASKET from code-less orderError & avoids bogus timeout logs; 255 keeps waiting)
    b_d1 = MockBroker(avail_cash=100000.0)
    b_d1.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40, prev_close=18.48)
    mod_d1, ctx_d1, _ = load_executor(b_d1, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_OPEN_PRE_BURY": False,
    })
    tick_at(mod_d1, ctx_d1, 2026, 12, 2, 9, 30, 0)
    b_d1.fill_order(b_d1.orders[0]["oid"], 19.40)
    assert b_d1.orders[0]["status"] == 56
    tick_at(mod_d1, ctx_d1, 2026, 12, 2, 9, 30, 3)
    assert mod_d1._G_STATE["buy_single"]["done"]
    out_cutoff = tick_at(mod_d1, ctx_d1, 2026, 12, 2, 10, 30, 0)
    assert "自动放弃未触发买单" not in out_cutoff
    # Basket: filled leg (56 -> done=True) immune to code-less orderError_callback while live/255 leg stays active!
    b_d2 = MockBroker(avail_cash=300000.0)
    b_d2.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_d2.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    mod_d2, ctx_d2, _ = load_executor(b_d2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
        "BUY_OPEN_PRE_BURY": False,
    })
    tick_at(mod_d2, ctx_d2, 2026, 12, 2, 9, 30, 0)
    assert len(b_d2.orders) == 2
    b_d2.fill_order(b_d2.orders[0]["oid"], 20.00)  # 300085.SZ fills 56
    b_d2.orders[1]["status"] = 255                 # 300461.SZ unknown 255
    tick_at(mod_d2, ctx_d2, 2026, 12, 2, 9, 30, 3)
    assert mod_d2._G_STATE["buy_basket"]["300085.SZ"]["done"]
    assert not mod_d2._G_STATE["buy_basket"]["300461.SZ"]["done"]
    with redirect_stdout(io.StringIO()):
        mod_d2.orderError_callback(ctx_d2, None, "ambiguous error")
    assert mod_d2._G_STATE["buy_basket"]["300085.SZ"]["send_err_cnt"] == 0
    assert mod_d2._G_STATE["buy_basket"]["300461.SZ"]["send_err_cnt"] == 1
    record("R7_02", "R7-BuyFill56Done", "Terminal 56/53 buy marks done=True cleanly without blocking 255 or polluting filled basket legs")

    # R7_03: Non-dict BUY_BASKET_REF/SELL_BASKET_REF blocked in _validate_config + no duplicate basket cancel per sec
    for bad_ref in ({"BUY_BASKET_REF": []}, {"SELL_BASKET_REF": "bad"}):
        b_br = MockBroker(avail_cash=100000.0)
        m_br, _, out_br = load_executor(b_br, bad_ref)
        assert m_br._G_STATE["config_blocked"] and "HARD BLOCK" in out_br
    b_dc = MockBroker(avail_cash=200000.0)
    b_dc.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_dc, c_dc, _ = load_executor(b_dc, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ"], "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}},
        "BUY_OPEN_PRE_BURY": False,
    })
    tick_at(m_dc, c_dc, 2026, 12, 2, 9, 30, 0)
    cancel_cnt_sec = [0]
    def count_fail_cancel(oid, aid, atype, c):
        cancel_cnt_sec[0] += 1
        return False
    m_dc.cancel = count_fail_cancel
    tick_at(m_dc, c_dc, 2026, 12, 2, 14, 55, 0)
    assert cancel_cnt_sec[0] == 1 and (not m_dc._G_STATE["buy_basket"]["300085.SZ"]["canceled"])
    record("R7_03", "R7-RefGuard+OnceCancel", "_validate_config blocks non-dict basket refs & basket timeout cancel calls once per second")

    # R7_04: Round-7 6-Corner Verification (base_sold_vol=None math, chase_thaw_ts lunch+partial cash, 11:30->13:00 cancel, 01:50/08:50 silence, defaults)
    b_6a = MockBroker(avail_cash=10000.0)
    b_6a.set_position("000716.SZ", 1000, 1000)
    b_6a.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    og_6a = b_6a.get_trade_detail_data
    fd_6a = [True]
    b_6a.get_trade_detail_data = lambda aid, at, dt: (_ for _ in ()).throw(RuntimeError("no deal")) if (fd_6a[0] and dt in ("DEAL", "ORDER")) else og_6a(aid, at, dt)
    m_6a, c_6a, _ = load_executor(b_6a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
    })
    assert m_6a._G_STATE["sell_single"]["base_sold_vol"] is None
    b_6a.set_position("000716.SZ", 0, 0)
    tick_at(m_6a, c_6a, 2026, 12, 3, 9, 30, 0)
    fd_6a[0] = False
    tick_at(m_6a, c_6a, 2026, 12, 3, 9, 30, 1)
    tick_at(m_6a, c_6a, 2026, 12, 3, 9, 30, 2)
    assert m_6a._G_STATE["sell_single"]["sell_done"]
    # Corner 2: chase_thaw_ts folds lunch and buys with remaining cash after 5s
    b_6b = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_6b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_6b, c_6b, _ = load_executor(b_6b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.995, "BUY_CANCEL_HHMM": 1400,
    })
    tick_at(m_6b, c_6b, 2026, 12, 2, 9, 26, 0)
    b_6b.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    m_6b.cancel = lambda oid, aid, at, ctx: ([o.__setitem__("status", 54) for o in b_6b.orders if o["oid"] == oid] and True)
    tick_at(m_6b, c_6b, 2026, 12, 2, 11, 29, 58)
    tick_at(m_6b, c_6b, 2026, 12, 2, 11, 29, 59)
    tick_at(m_6b, c_6b, 2026, 12, 2, 13, 0, 1)  # 2s trading elapsed across lunch -> still waiting
    assert m_6b._G_STATE["buy_single"]["chase_pending"] and len(b_6b.orders) == 1
    b_6b.avail_cash = 90000.0
    tick_at(m_6b, c_6b, 2026, 12, 2, 13, 0, 5)  # 6s elapsed -> buys 4300 with remaining 90k
    assert len(b_6b.orders) == 2 and b_6b.orders[1]["shares"] == 4300
    # Corner 3: 11:30 offline -> 13:00:01 cancels immediately
    b_6c = MockBroker(avail_cash=100000.0)
    b_6c.set_tick("000525.SZ", 5.05, open_px=4.85, ask1=5.06)
    m_6c, c_6c, _ = load_executor(b_6c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    })
    tick_at(m_6c, c_6c, 2026, 12, 2, 11, 29, 55)
    og_6c = b_6c.get_trade_detail_data
    m_6c.get_trade_detail_data = lambda aid, at, dt: [] if dt in ("ACCOUNT", "ORDER") else og_6c(aid, at, dt)
    for sec in range(0, 6):
        tick_at(m_6c, c_6c, 2026, 12, 2, 11, 30, sec)
    assert not m_6c._G_STATE["buy_single"]["canceled"]
    m_6c.get_trade_detail_data = og_6c
    tick_at(m_6c, c_6c, 2026, 12, 2, 13, 0, 1)
    assert m_6c._G_STATE["buy_single"]["canceled"] and b_6c.orders[0]["status"] == 54
    # Corner 4 & 5: 01:50 & 08:50 silence + defaults clean
    for hh, mm in ((1, 50), (8, 50)):
        b_6d = MockBroker(avail_cash=100000.0)
        m_6d, c_6d, _ = load_executor(b_6d, {}, init_dt=(2026, 12, 2, hh, mm, 0))
        assert m_6d._validate_config() == ([], [])
        logs_6d = [tick_at(m_6d, c_6d, 2026, 12, 2, hh, mm, k) for k in range(30)]
        assert len([x for x in logs_6d if x.strip()]) == 1
        me_6d, ce_6d, _ = load_etf(b_6d, {}, init_dt=(2026, 12, 2, hh, mm, 0))
        elogs_6d = [tick_at(me_6d, ce_6d, 2026, 12, 2, hh, mm, k) for k in range(30)]
        assert len([x for x in elogs_6d if x.strip()]) == 0
    record("R7_04", "R7-6Corners", "All 6 Round-7 corners (None-math/thaw-lag/13:00-cancel/01:50-silence/defaults/AST) PASS")


    # =========================================================================
    # Round 8 Convergence Audit Regression Tests (R8_01 - R8_02)
    # =========================================================================

    # R8_01: R8-P0-1 Pending-cancel (51)/offline/ORDER-error never falsely lock sell_done=True
    # 1a: 14:55 TP_TAG cancel stays in status 51 (pending cancel) for 8s while can_sell==0, then thaws -> sells!
    b_8a = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_8a.set_position("600001.SH", 1000, 1000)
    b_8a.set_tick("600001.SH", 10.20, open_px=10.10, bid1=10.19, prev_close=10.00)
    m_8a, c_8a, _ = load_executor(b_8a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(m_8a, c_8a, 2026, 12, 3, 9, 26, 0)
    assert len(b_8a.orders) == 1 and b_8a.orders[0]["tag"] == "V23_PRE_TP"
    def lag_cancel_to_51(oid, aid, atype, ctx_arg):
        for o in b_8a.orders:
            if o["oid"] == oid:
                o["status"] = 51  # Pending cancel: shares NOT thawed yet!
        return True
    m_8a.cancel = lag_cancel_to_51
    tick_at(m_8a, c_8a, 2026, 12, 3, 14, 55, 0)
    for sec in (2, 4, 6, 8):
        tick_at(m_8a, c_8a, 2026, 12, 3, 14, 55, sec)
        assert not m_8a._G_STATE["sell_single"]["sell_done"], "51 pending-cancel prematurely locked sell_done!"
    # Exchange ack arrives at 14:55:09 -> 51->54 and shares thaw!
    b_8a.orders[0]["status"] = 54
    b_8a.positions["600001"]["can_use"] = 1000
    tick_at(m_8a, c_8a, 2026, 12, 3, 14, 55, 10)
    assert len(b_8a.orders) == 2 and b_8a.orders[1]["side"] == "SELL" and b_8a.orders[1]["shares"] == 1000

    # 1b: 14:55 TP_TAG=50 with transient cancel()==False or offline ACCOUNT=[]/ORDER=[] for 4 ticks -> never locks sell_done!
    b_8b = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_8b.set_position("600001.SH", 1000, 0)
    b_8b.add_order_raw("600001.SH", status=50, tag="V23_PRE_TP", side="SELL", shares=1000, limit_px=10.80)
    b_8b.set_tick("600001.SH", 10.20, open_px=10.10, bid1=10.19, prev_close=10.00)
    m_8b, c_8b, _ = load_executor(b_8b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    orig_gtd_8b = b_8b.get_trade_detail_data
    m_8b.get_trade_detail_data = lambda aid, at, dt: [] if dt in ("ACCOUNT", "ORDER") else orig_gtd_8b(aid, at, dt)
    tick_at(m_8b, c_8b, 2026, 12, 3, 14, 55, 0)  # _trigger_sell_chase_slot offline -> MUST NOT lock sell_done!
    assert not m_8b._G_STATE["sell_single"]["sell_done"]
    m_8b.get_trade_detail_data = orig_gtd_8b
    orig_can_8b = b_8b.cancel
    m_8b.cancel = lambda oid, aid, at, ctx_arg: False
    tick_at(m_8b, c_8b, 2026, 12, 3, 14, 55, 1)  # cancel() fails once -> enters sell_active
    for sec in (3, 5, 7, 9):
        tick_at(m_8b, c_8b, 2026, 12, 3, 14, 55, sec)
        assert not m_8b._G_STATE["sell_single"]["sell_done"], "cancel()==False with active 50 locked sell_done!"
    m_8b.cancel = orig_can_8b
    tick_at(m_8b, c_8b, 2026, 12, 3, 14, 55, 11)
    tick_at(m_8b, c_8b, 2026, 12, 3, 14, 55, 13)
    assert len(b_8b.orders) == 2 and b_8b.orders[1]["side"] == "SELL"

    # 1c: 14:56:48 chase cancel enters 51 across 14:57:00..14:57:04, thaws at 14:57:05 -> sends cage-free dt_floor!
    b_8c = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b_8c.set_position("000716.SZ", 1000, 1000)
    b_8c.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    m_8c, c_8c, _ = load_executor(b_8c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(m_8c, c_8c, 2026, 12, 3, 14, 56, 36)
    b_8c.set_tick("000716.SZ", 9.80, open_px=10.20, bid1=9.79, prev_close=10.00)
    m_8c.cancel = lambda oid, aid, at, ctx_arg: ([o.__setitem__("status", 51) for o in b_8c.orders if o["oid"] == oid] and True)
    tick_at(m_8c, c_8c, 2026, 12, 3, 14, 56, 48)
    assert b_8c.orders[0]["status"] == 51 and b_8c.positions["000716"]["can_use"] == 0
    for sec in (0, 2, 4):
        tick_at(m_8c, c_8c, 2026, 12, 3, 14, 57, sec)
        assert not m_8c._G_STATE["sell_single"]["sell_done"], "14:57 locked sell_done while 51 pending cancel!"
    b_8c.orders[0]["status"] = 54
    b_8c.positions["000716"]["can_use"] = 1000
    tick_at(m_8c, c_8c, 2026, 12, 3, 14, 57, 6)
    assert len(b_8c.orders) == 2 and b_8c.orders[1]["limit_px"] == 9.00 and b_8c.orders[1]["status"] == 50

    # 1d: 14:57:00 offline ACCOUNT=[]/ORDER=[] with can_sell==0 does NOT lock sell_done; real 50 hold DOES lock!
    b_8d = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b_8d.set_position("000716.SZ", 1000, 0)
    b_8d.add_order_raw("000716.SZ", status=50, tag="V23_SEMI_AUTO_S", side="SELL", shares=1000, limit_px=10.20)
    b_8d.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    m_8d, c_8d, _ = load_executor(b_8d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    og_8d = b_8d.get_trade_detail_data
    m_8d.get_trade_detail_data = lambda aid, at, dt: [] if dt in ("ACCOUNT", "ORDER") else og_8d(aid, at, dt)
    for sec in (0, 2, 4, 6):
        tick_at(m_8d, c_8d, 2026, 12, 3, 14, 57, sec)
        assert not m_8d._G_STATE["sell_single"]["sell_done"]
    m_8d.get_trade_detail_data = og_8d
    tick_at(m_8d, c_8d, 2026, 12, 3, 14, 57, 8)
    tick_at(m_8d, c_8d, 2026, 12, 3, 14, 57, 10)
    assert m_8d._G_STATE["sell_single"]["sell_done"]
    record("R8_01", "R8-P0-1-Pending51+Offline", "51 pending-cancel, cancel()==False & offline never falsely lock sell_done; 14:57 thaws & fires dt_floor")

    # R8_02: R8-P2-1 Duplicate code in BUY_BASKET deduplicated in on_timer timeout cancel
    b_8e = MockBroker(avail_cash=200000.0)
    b_8e.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_8e, c_8e, _ = load_executor(b_8e, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300085.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}},
        "BUY_OPEN_PRE_BURY": False,
    })
    tick_at(m_8e, c_8e, 2026, 12, 2, 9, 30, 0)
    assert len(b_8e.orders) == 1
    dup_can_cnt = [0]
    def count_dup_can(oid, aid, at, ctx_arg):
        dup_can_cnt[0] += 1
        return False
    m_8e.cancel = count_dup_can
    tick_at(m_8e, c_8e, 2026, 12, 2, 14, 55, 0)
    assert dup_can_cnt[0] == 1
    record("R8_02", "R8-P2-1-DupBasketCancel", "on_timer deduplicates BUY_BASKET timeout cancel to strictly once per second")

    # =========================================================================
    # Round 9 Zero-Defect Convergence Audit Regression Tests (R9_01 - R9_03)
    # =========================================================================

    # R9_01: R9-P0-1 Status 48/49 (unreported/wait-reporting) at 14:57 does NOT prematurely lock sell_done=True;
    # if 48/49 rejects as 57 (or async orderError), immediately resends closing dt_floor; if confirms 50, locks cleanly!
    b_9a = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b_9a.set_position("000716.SZ", 1000, 1000)
    b_9a.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    m_9a, c_9a, _ = load_executor(b_9a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    orig_po_9a = b_9a.passorder
    first_closing_48 = [False]
    def passorder_48_then_50(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx):
        orig_po_9a(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx)
        if not first_closing_48[0]:
            first_closing_48[0] = True
            b_9a.orders[-1]["status"] = 48  # unreported in gateway while locally frozen
            b_9a.positions["000716"]["can_use"] = 0
    m_9a.passorder = passorder_48_then_50
    tick_at(m_9a, c_9a, 2026, 12, 3, 14, 57, 2)
    assert len(b_9a.orders) == 1 and b_9a.orders[0]["status"] == 48
    tick_at(m_9a, c_9a, 2026, 12, 3, 14, 57, 4)
    assert not m_9a._G_STATE["sell_single"]["sell_done"], "48 unreported prematurely locked sell_done!"
    # 14:57:05 gateway rejects 48 -> 57 and thaws shares
    b_9a.orders[0]["status"] = 57
    b_9a.positions["000716"]["can_use"] = 1000
    tick_at(m_9a, c_9a, 2026, 12, 3, 14, 57, 5)
    assert len(b_9a.orders) == 2 and b_9a.orders[1]["limit_px"] == 9.00 and b_9a.orders[1]["status"] == 50
    tick_at(m_9a, c_9a, 2026, 12, 3, 14, 57, 7)
    assert m_9a._G_STATE["sell_single"]["sell_done"]
    # Also verify 14:57 TP_TAG in status 49 -> 57 recovery via _trigger_sell_chase_slot
    b_9a2 = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b_9a2.set_position("000716.SZ", 1000, 0)
    b_9a2.add_order_raw("000716.SZ", status=49, tag="V23_PRE_TP", side="SELL", shares=1000, limit_px=10.80)
    b_9a2.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    m_9a2, c_9a2, _ = load_executor(b_9a2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    m_9a2._G_STATE["sell_single"]["pre_tp_sent"] = True
    tick_at(m_9a2, c_9a2, 2026, 12, 3, 14, 57, 0)
    assert not m_9a2._G_STATE["sell_single"]["sell_done"]
    b_9a2.orders[0]["status"] = 57
    b_9a2.positions["000716"]["can_use"] = 1000
    tick_at(m_9a2, c_9a2, 2026, 12, 3, 14, 57, 2)
    assert len(b_9a2.orders) == 2 and b_9a2.orders[1]["tag"] == "V23_SEMI_AUTO_S" and b_9a2.orders[1]["limit_px"] == 9.00
    record("R9_01", "R9-P0-1-Status48_49", "Status 48/49 in 14:57 wait in transit without locking sell_done; 57 reject resends dt_floor")

    # R9_02: R9-P1-1 Two 57 cage rejects on sell must NOT exhaust 12s anti-plunge chase budget;
    # and sync send failure on 57 resend at attempts==3 must NOT block retry / 14:57 closing auction!
    b_9b = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_9b.set_position("000716.SZ", 1000, 1000)
    b_9b.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    m_9b, c_9b, _ = load_executor(b_9b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_0925_CUT_BELOW": 10.30,
    })
    tick_at(m_9b, c_9b, 2026, 12, 3, 9, 30, 0)
    b_9b.orders[-1]["status"] = 57
    b_9b.positions["000716"]["can_use"] = 1000
    tick_at(m_9b, c_9b, 2026, 12, 3, 9, 30, 1)  # 57 resend #1
    b_9b.orders[-1]["status"] = 57
    b_9b.positions["000716"]["can_use"] = 1000
    tick_at(m_9b, c_9b, 2026, 12, 3, 9, 30, 2)  # 57 resend #2 -> rests as 50!
    assert len(b_9b.orders) == 3 and b_9b.orders[2]["status"] == 50
    assert m_9b._G_STATE["sell_single"]["sell_attempts"] == 1
    b_9b.set_tick("000716.SZ", 9.60, open_px=10.20, bid1=9.60, prev_close=10.00)
    tick_at(m_9b, c_9b, 2026, 12, 3, 9, 30, 15)  # 12s chase MUST still cancel & chase!
    assert b_9b.orders[2]["status"] == 54
    tick_at(m_9b, c_9b, 2026, 12, 3, 9, 30, 17)
    assert len(b_9b.orders) == 4 and b_9b.orders[3]["limit_px"] == 9.43
    # Part B: attempts==3, 3rd wave gets 57 AND its sync resend fails -> MUST still recover at +2s / 14:57!
    b_9b2 = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b_9b2.set_position("000716.SZ", 1000, 1000)
    b_9b2.set_tick("000716.SZ", 9.80, open_px=10.00, bid1=9.80, prev_close=10.00)
    m_9b2, c_9b2, _ = load_executor(b_9b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    b_9b2.add_order_raw("000716.SZ", status=57, tag="V23_SEMI_AUTO_S", side="SELL", shares=1000, limit_px=10.00)
    m_9b2._G_STATE["sell_single"]["sell_active"] = True
    m_9b2._G_STATE["sell_single"]["sell_attempts"] = 3
    m_9b2._G_STATE["sell_single"]["sell_last_ts"] = 14 * 3600 + 56 * 60 + 40 - 5400
    orig_po_9b2 = b_9b2.passorder
    drop_sync_9b2 = [True]
    def passorder_sync_fail_9b2(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx):
        if drop_sync_9b2[0]:
            m_9b2.orderError_callback(cx, {"orderCode": sc, "opType": op_type, "userOrderId": uoid}, "transient reject")
            return
        orig_po_9b2(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx)
    m_9b2.passorder = passorder_sync_fail_9b2
    tick_at(m_9b2, c_9b2, 2026, 12, 3, 14, 56, 55)  # 57 resend hits sync orderError!
    assert m_9b2._G_STATE["sell_single"]["sell_attempts"] == 2
    drop_sync_9b2[0] = False
    tick_at(m_9b2, c_9b2, 2026, 12, 3, 14, 57, 0)   # Recovers at 14:57 with dt_floor!
    assert len(b_9b2.orders) == 2 and b_9b2.orders[1]["limit_px"] == 9.00 and b_9b2.orders[1]["status"] == 50
    record("R9_02", "R9-P1-1-Sell57Attempts", "Sell 57 resends preserve 12s chase budget & sync fail at attempts=3 still recovers at 14:57")

    # R9_03: R9-P2-1 Duplicate codes in BUY_BASKET/SELL_BASKET deduplicated in orderError_callback + clean chase_mode error flag
    b_9c = MockBroker(avail_cash=200000.0)
    b_9c.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_9c, c_9c, _ = load_executor(b_9c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300085.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}},
        "BUY_OPEN_PRE_BURY": False,
    })
    tick_at(m_9c, c_9c, 2026, 12, 2, 9, 30, 0)
    with redirect_stdout(io.StringIO()):
        m_9c.orderError_callback(c_9c, MockObj(orderCode="300085.SZ", opType=23), "single error")
    assert m_9c._G_STATE["buy_basket"]["300085.SZ"]["send_err_cnt"] == 1
    b_9c2 = MockBroker(avail_cash=10000.0)
    b_9c2.set_position("300085.SZ", 500, 500)
    b_9c2.set_tick("300085.SZ", 20.00, open_px=20.00, bid1=19.99)
    m_9c2, c_9c2, _ = load_executor(b_9c2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_BASKET": ["300085.SZ", "300085.SZ"], "SELL_BASKET_MODE": "OPEN_CLEAR",
    })
    tick_at(m_9c2, c_9c2, 2026, 12, 2, 9, 30, 0)
    with redirect_stdout(io.StringIO()):
        m_9c2.orderError_callback(c_9c2, MockObj(orderCode="300085.SZ", opType=24), "single sell error")
    assert m_9c2._G_STATE["sell_basket"]["300085.SZ"]["sell_send_err_cnt"] == 1
    # Verify chase_pending -> chase_mode clears stale order_error_pending
    b_9c3 = MockBroker(avail_cash=100000.0)
    b_9c3.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_9c3, c_9c3, _ = load_executor(b_9c3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
    })
    tick_at(m_9c3, c_9c3, 2026, 12, 2, 9, 26, 0)
    b_9c3.set_tick("000158.SZ", 20.40, open_px=20.00, ask1=20.40, prev_close=20.00)
    tick_at(m_9c3, c_9c3, 2026, 12, 2, 9, 30, 3)  # triggers chase_pending
    with redirect_stdout(io.StringIO()):
        m_9c3.orderError_callback(c_9c3, None, "stale error during cancel")
    assert m_9c3._G_STATE["buy_single"]["order_error_pending"]
    tick_at(m_9c3, c_9c3, 2026, 12, 2, 9, 30, 4)  # transitions to chase_mode and clears stale flag
    assert not m_9c3._G_STATE["buy_single"]["order_error_pending"]
    record("R9_03", "R9-P2-1-DedupErrCB+ChaseFlag", "orderError_callback deduplicates basket slots & chase transition clears stale error flag")

    # =========================================================================
    # Round 10 Zero-Defect Convergence Audit Regression Tests (R10_01 - R10_02)
    # =========================================================================

    # R10_01: R10-P1-1 (a) sell_attempts==3 & sell_reject_cnt==3 still submits 14:57 closing auction once;
    # (b) 57 reject & orderError_callback while _is_sealed_dt is True must NOT drop keys/flags before unseal!
    b_10a = MockBroker(avail_cash=10000.0, enforce_cage=True, enforce_closing_rules=True)
    b_10a.set_position("000716.SZ", 1000, 1000)
    b_10a.set_tick("000716.SZ", 9.80, open_px=10.00, bid1=9.80, prev_close=10.00)
    m_10a, c_10a, _ = load_executor(b_10a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    b_10a.add_order_raw("000716.SZ", status=57, tag="V23_SEMI_AUTO_S", side="SELL", shares=1000, limit_px=9.50)
    m_10a._G_STATE["sell_single"]["sell_active"] = True
    m_10a._G_STATE["sell_single"]["sell_attempts"] = 3
    m_10a._G_STATE["sell_single"]["sell_reject_cnt"] = 3
    m_10a._G_STATE["sell_single"]["sell_last_ts"] = 14 * 3600 + 56 * 60 + 50 - 5400
    tick_at(m_10a, c_10a, 2026, 12, 3, 14, 56, 55)  # Continuous trading stays capped at attempts=3
    assert len(b_10a.orders) == 1
    tick_at(m_10a, c_10a, 2026, 12, 3, 14, 57, 0)   # 14:57 closing auction fires cage-free dt_floor once!
    assert len(b_10a.orders) == 2 and b_10a.orders[1]["limit_px"] == 9.00 and b_10a.orders[1]["status"] == 50
    tick_at(m_10a, c_10a, 2026, 12, 3, 14, 57, 2)   # Locks sell_done=True on resting 50
    assert m_10a._G_STATE["sell_single"]["sell_done"] and len(b_10a.orders) == 2

    # Part B: sell_attempts==3 with 57 reject while momentarily _is_sealed_dt -> preserves key & resends on unseal!
    b_10b = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_10b.set_position("000716.SZ", 1000, 1000)
    b_10b.set_tick("000716.SZ", 9.00, open_px=9.80, bid1=0.0, bid1_vol=0, ask1=9.00, ask1_vol=5000, prev_close=10.00)
    m_10b, c_10b, _ = load_executor(b_10b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    b_10b.add_order_raw("000716.SZ", status=57, tag="V23_SEMI_AUTO_S", side="SELL", shares=1000, limit_px=9.50)
    m_10b._G_STATE["sell_single"]["sell_active"] = True
    m_10b._G_STATE["sell_single"]["sell_attempts"] = 3
    m_10b._G_STATE["sell_single"]["sell_last_ts"] = 14 * 3600 + 55 * 60 + 0 - 5400
    tick_at(m_10b, c_10b, 2026, 12, 3, 14, 55, 2)   # Sealed DT: must NOT eat rej_key!
    assert len(b_10b.orders) == 1
    b_10b.set_tick("000716.SZ", 9.20, open_px=9.80, bid1=9.19, bid1_vol=500, ask1=9.20, ask1_vol=100, prev_close=10.00)
    tick_at(m_10b, c_10b, 2026, 12, 3, 14, 55, 3)   # Unseals -> immediately resends 57!
    assert len(b_10b.orders) == 2 and b_10b.orders[1]["status"] == 50

    # Part C: sell_attempts==3 with async orderError_callback while _is_sealed_dt -> keeps pending & resends on unseal!
    b_10c = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_10c.set_position("000716.SZ", 1000, 1000)
    b_10c.set_tick("000716.SZ", 9.00, open_px=9.80, bid1=0.0, bid1_vol=0, ask1=9.00, ask1_vol=5000, prev_close=10.00)
    m_10c, c_10c, _ = load_executor(b_10c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    m_10c._G_STATE["sell_single"]["sell_active"] = True
    m_10c._G_STATE["sell_single"]["sell_attempts"] = 3
    m_10c._G_STATE["sell_single"]["sell_last_ts"] = 14 * 3600 + 55 * 60 + 0 - 5400
    with redirect_stdout(io.StringIO()):
        m_10c.orderError_callback(c_10c, MockObj(orderCode="000716.SZ", opType=24, userOrderId="V23_SEMI_AUTO_S"), "err")
    tick_at(m_10c, c_10c, 2026, 12, 3, 14, 55, 3)   # Still sealed DT -> must keep sell_error_pending=True!
    assert m_10c._G_STATE["sell_single"]["sell_error_pending"] and len(b_10c.orders) == 0
    b_10c.set_tick("000716.SZ", 9.20, open_px=9.80, bid1=9.19, bid1_vol=500, ask1=9.20, ask1_vol=100, prev_close=10.00)
    tick_at(m_10c, c_10c, 2026, 12, 3, 14, 55, 4)   # Unseals -> immediately resends!
    assert len(b_10c.orders) == 1 and b_10c.orders[0]["status"] == 50
    record("R10_01", "R10-P1-1-1457AndDtSell", "sell_attempts==3 reaches 14:57 closing auction & DT unseal preserves 57/orderError recovery")

    # R10_02: R10-P1-2 Status 255 buy order on restart is adopted as live (not done=True) & delays cutoff cancel until resolved
    b_10d = MockBroker(avail_cash=100000.0)
    b_10d.set_tick("000525.SZ", 5.00, open_px=4.85, ask1=5.01)
    b_10d.add_order_raw("000525.SZ", status=255, tag="V23_SEMI_AUTO_B", side="BUY", shares=1000, limit_px=5.12)
    m_10d, c_10d, _ = load_executor(b_10d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    }, init_dt=(2026, 12, 2, 10, 0, 0))
    tick_at(m_10d, c_10d, 2026, 12, 2, 10, 0, 1)
    assert m_10d._G_STATE["buy_single"]["sent"] and (not m_10d._G_STATE["buy_single"]["done"]) and len(b_10d.orders) == 1
    tick_at(m_10d, c_10d, 2026, 12, 2, 11, 30, 0)  # Cutoff while still 255 -> waits instead of false canceled=True!
    assert not m_10d._G_STATE["buy_single"]["canceled"]
    b_10d.orders[0]["status"] = 50
    tick_at(m_10d, c_10d, 2026, 12, 2, 11, 30, 2)  # Resolves 255 -> 50 -> immediately canceled cleanly!
    assert m_10d._G_STATE["buy_single"]["canceled"] and b_10d.orders[0]["status"] == 54
    # Basket restart with status 255 leg
    b_10e = MockBroker(avail_cash=200000.0)
    b_10e.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_10e.add_order_raw("300085.SZ", status=255, tag="V23_SEMI_AUTO_B", side="BUY", shares=1000, limit_px=20.10)
    m_10e, c_10e, _ = load_executor(b_10e, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ"], "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}},
        "BUY_OPEN_PRE_BURY": False,
    }, init_dt=(2026, 12, 2, 10, 0, 0))
    tick_at(m_10e, c_10e, 2026, 12, 2, 10, 0, 1)
    assert m_10e._G_STATE["buy_basket"]["300085.SZ"]["sent"] and (not m_10e._G_STATE["buy_basket"]["300085.SZ"]["done"])
    assert len(b_10e.orders) == 1
    record("R10_02", "R10-P1-2-BuyStatus255", "Status 255 buy on restart adopted as live (not done=True) & delays timeout cancel until resolved")

    # =========================================================================
    # Round 11 Zero-Defect Convergence Audit Regression Tests (R11_01 - R11_03)
    # =========================================================================

    # R11_01: R11-P0-1 Insurance B chase_pending with status 255 after partial fill must NOT exit chase_pending
    # prematurely (prevents double-buy when 255 -> 56), and must NOT burn chase_cancel_retry while waiting on 255!
    b_11a = MockBroker(avail_cash=100000.0, freeze_buy_cash=True)
    b_11a.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_11a, c_11a, _ = load_executor(b_11a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_FIXED_SHARES": 1000,
    })
    tick_at(m_11a, c_11a, 2026, 12, 2, 9, 26, 0)
    assert len(b_11a.orders) == 1
    b_11a.fill_order(b_11a.orders[0]["oid"], 20.30, partial_shares=200)  # partial fill 200 (status 55)
    b_11a.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    m_11a.cancel = lambda oid, aid, at, ctx_arg: ([o.__setitem__("status", 255) for o in b_11a.orders if o["oid"] == oid] and True)
    tick_at(m_11a, c_11a, 2026, 12, 2, 9, 30, 3)  # triggers Insurance B -> status becomes 255
    for sec in range(4, 11):
        tick_at(m_11a, c_11a, 2026, 12, 2, 9, 30, sec)
        bs_11a = m_11a._G_STATE["buy_single"]
        assert bs_11a["chase_pending"] and (not bs_11a["chase_mode"]), "255 exited chase_pending early!"
        assert bs_11a["chase_cancel_retry"] == 0, "255 burned chase_cancel_retry!"
    b_11a.fill_order(b_11a.orders[0]["oid"], 20.30, partial_shares=800)  # 255 resolves as 56 full fill (1000 shares)!
    tick_at(m_11a, c_11a, 2026, 12, 2, 9, 30, 11)
    assert m_11a._G_STATE["buy_single"]["done"] and len(b_11a.orders) == 1, "Double-bought after 255 -> 56!"
    # Part B: 255 -> 50 (cancel dropped during 255) still has full cancel retry budget and buys exact remaining 800
    b_11b = MockBroker(avail_cash=100000.0, freeze_buy_cash=True)
    b_11b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_11b, c_11b, _ = load_executor(b_11b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_FIXED_SHARES": 1000,
    })
    tick_at(m_11b, c_11b, 2026, 12, 2, 9, 26, 0)
    b_11b.fill_order(b_11b.orders[0]["oid"], 20.30, partial_shares=200)
    b_11b.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    orig_can_11b = b_11b.cancel
    m_11b.cancel = lambda oid, aid, at, ctx_arg: ([o.__setitem__("status", 255) for o in b_11b.orders if o["oid"] == oid] and True)
    tick_at(m_11b, c_11b, 2026, 12, 2, 9, 30, 3)
    for sec in range(4, 11):
        tick_at(m_11b, c_11b, 2026, 12, 2, 9, 30, sec)
    b_11b.orders[0]["status"] = 50
    m_11b.cancel = orig_can_11b
    tick_at(m_11b, c_11b, 2026, 12, 2, 9, 30, 11)
    assert b_11b.orders[0]["status"] == 53
    tick_at(m_11b, c_11b, 2026, 12, 2, 9, 30, 12)
    assert len(b_11b.orders) == 2 and b_11b.orders[1]["shares"] == 800
    record("R11_01", "R11-P0-1-InsBStatus255", "Insurance B chase_pending guards status 255 against premature double-buy & retry exhaustion")

    # R11_02: R11-P1-1 Sell 57 fast-resend must NOT be blocked by an earlier terminal status 53 sell order
    b_11c = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_11c.set_position("000716.SZ", 1000, 1000)
    b_11c.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    m_11c, c_11c, _ = load_executor(b_11c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(m_11c, c_11c, 2026, 12, 3, 14, 55, 0)
    b_11c.fill_order(b_11c.orders[0]["oid"], 10.39, partial_shares=400)  # 400 filled (status 55, rem 600)
    tick_at(m_11c, c_11c, 2026, 12, 3, 14, 55, 13)  # 12s chase cancels -> status 53 (NOT in handled_oids)
    assert b_11c.orders[0]["status"] == 53 and b_11c.positions["000716"]["can_use"] == 600
    b_11c.set_tick("000716.SZ", 9.80, open_px=10.20, bid1=9.80, prev_close=10.00)
    tick_at(m_11c, c_11c, 2026, 12, 3, 14, 55, 15)  # sends sell #2 for 600 shares
    assert len(b_11c.orders) == 2 and b_11c.orders[1]["shares"] == 600
    b_11c.orders[1]["status"] = 57
    b_11c.positions["000716"]["can_use"] = 600
    tick_at(m_11c, c_11c, 2026, 12, 3, 14, 55, 16)  # +1s: MUST resend immediately despite earlier 53!
    assert len(b_11c.orders) == 3 and b_11c.orders[2]["shares"] == 600 and b_11c.orders[2]["status"] == 50
    record("R11_02", "R11-P1-1-Sell57After53", "Sell 57 1s fast-resend fires cleanly even when prior sell wave ended in status 53")

    # R11_03: R11-P1-2 (a) Sell restart recovery adopts status 255 & pre-TP avoids dup on 255;
    # (b) 14:57 sync send failure after async orderError_callback (attempts 4->3) must NOT be blocked by closing_auction_tried
    b_11d = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_11d.set_position("000716.SZ", 1000, 0)
    b_11d.add_order_raw("000716.SZ", status=255, tag="V23_SEMI_AUTO_S", side="SELL", shares=1000, limit_px=10.10)
    b_11d.set_tick("000716.SZ", 10.20, open_px=10.10, bid1=10.19, prev_close=10.00)
    m_11d, c_11d, _ = load_executor(b_11d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_0925_CUT_BELOW": 10.50,
    }, init_dt=(2026, 12, 3, 9, 36, 0))
    tick_at(m_11d, c_11d, 2026, 12, 3, 9, 36, 1)  # Past 09:35 cut window, adopts 255 sell!
    assert m_11d._G_STATE["sell_single"]["sell_active"]
    b_11d.orders[0]["status"] = 57
    b_11d.positions["000716"]["can_use"] = 1000
    tick_at(m_11d, c_11d, 2026, 12, 3, 9, 36, 2)  # 255 -> 57 recovers immediately!
    assert len(b_11d.orders) == 2 and b_11d.orders[1]["status"] == 50
    # Part B: pre-TP status 255 on restart must NOT send duplicate TP_TAG
    b_11e = MockBroker(avail_cash=10000.0)
    b_11e.set_position("002197.SZ", 1000, 1000)
    b_11e.add_order_raw("002197.SZ", status=255, tag="V23_PRE_TP", side="SELL", shares=1000, limit_px=10.80)
    b_11e.set_tick("002197.SZ", 10.20, open_px=10.10, bid1=10.19, prev_close=10.00)
    m_11e, c_11e, _ = load_executor(b_11e, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_PRE_LIMIT_TP_PX": 10.80,
    }, init_dt=(2026, 12, 3, 9, 36, 0))
    tick_at(m_11e, c_11e, 2026, 12, 3, 9, 36, 1)
    assert len(b_11e.orders) == 1 and m_11e._G_STATE["sell_single"]["pre_tp_sent"]
    # Part C: 14:57 sync fail after async orderError (attempts 4->3) still retries!
    b_11f = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b_11f.set_position("000716.SZ", 1000, 1000)
    b_11f.set_tick("000716.SZ", 9.80, open_px=10.00, bid1=9.80, prev_close=10.00)
    m_11f, c_11f, _ = load_executor(b_11f, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    m_11f._G_STATE["sell_single"]["sell_active"] = True
    m_11f._G_STATE["sell_single"]["sell_attempts"] = 3
    m_11f._G_STATE["sell_single"]["sell_last_ts"] = 14 * 3600 + 56 * 60 + 50 - 5400
    tick_at(m_11f, c_11f, 2026, 12, 3, 14, 57, 0)  # sends closing order -> attempts=4, closing_auction_tried=True
    assert len(b_11f.orders) == 1
    b_11f.orders[0]["status"] = 57
    b_11f.positions["000716"]["can_use"] = 1000
    m_11f._G_STATE["sell_single"]["handled_oids"][b_11f.orders[0]["oid"]] = True
    with redirect_stdout(io.StringIO()):
        m_11f.orderError_callback(c_11f, MockObj(orderCode="000716.SZ", opType=24, userOrderId="V23_SEMI_AUTO_S"), "async err")
    orig_po_11f = b_11f.passorder
    fail_once_11f = [True]
    def po_fail_once_11f(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx):
        if fail_once_11f[0]:
            fail_once_11f[0] = False
            m_11f.orderError_callback(cx, {"orderCode": sc, "opType": op_type, "userOrderId": uoid}, "sync fail")
            return
        orig_po_11f(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx)
    m_11f.passorder = po_fail_once_11f
    tick_at(m_11f, c_11f, 2026, 12, 3, 14, 57, 2)  # recovery decrements 4->3 and sync-fails!
    assert m_11f._G_STATE["sell_single"]["sell_attempts"] == 3 and m_11f._G_STATE["sell_single"]["sell_last_send_failed"]
    tick_at(m_11f, c_11f, 2026, 12, 3, 14, 57, 4)  # MUST retry despite closing_auction_tried=True!
    assert len(b_11f.orders) == 2 and b_11f.orders[1]["limit_px"] == 9.00 and b_11f.orders[1]["status"] == 50
    record("R11_03", "R11-P1-2-Sell255And1457SyncFail", "Status 255 sell/TP restart safe & 14:57 sync fail after orderError retries cleanly")

    # =========================================================================
    # Round 12 Systematic Closure Audit Regression Tests (R12_01 - R12_03)
    # =========================================================================

    # R12_01: R12-P1-1 Status 52 (部成待撤) is non-cancelable: neither re-cancels nor burns chase_cancel_retry,
    # and timeout cancel waits cleanly until 52 settles!
    b_12a = MockBroker(avail_cash=100000.0, freeze_buy_cash=True)
    b_12a.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_12a, c_12a, _ = load_executor(b_12a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_FIXED_SHARES": 1000,
    })
    tick_at(m_12a, c_12a, 2026, 12, 2, 9, 26, 0)
    b_12a.fill_order(b_12a.orders[0]["oid"], 20.30, partial_shares=200)  # 55 partial fill
    b_12a.set_tick("000158.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    orig_can_12a = b_12a.cancel
    can_calls_12a = [0]
    def cancel_to_52_then_count(oid, aid, at, ctx_arg):
        can_calls_12a[0] += 1
        for o in b_12a.orders:
            if o["oid"] == oid:
                o["status"] = 52
        return True
    m_12a.cancel = cancel_to_52_then_count
    tick_at(m_12a, c_12a, 2026, 12, 2, 9, 30, 3)
    assert can_calls_12a[0] == 1 and b_12a.orders[0]["status"] == 52
    can_calls_12a[0] = 0
    for sec in range(4, 12):
        tick_at(m_12a, c_12a, 2026, 12, 2, 9, 30, sec)
        assert can_calls_12a[0] == 0, "Status 52 triggered redundant cancel!"
        assert m_12a._G_STATE["buy_single"]["chase_cancel_retry"] == 0, "Status 52 burned chase_cancel_retry!"
        assert m_12a._G_STATE["buy_single"]["chase_pending"]
    b_12a.orders[0]["status"] = 55
    m_12a.cancel = orig_can_12a
    tick_at(m_12a, c_12a, 2026, 12, 2, 9, 30, 12)
    assert b_12a.orders[0]["status"] == 53
    tick_at(m_12a, c_12a, 2026, 12, 2, 9, 30, 13)
    assert len(b_12a.orders) == 2 and b_12a.orders[1]["shares"] == 800
    # Part B: Timeout cutoff at 11:30 with status 52 waits without calling cancel or setting canceled=True
    b_12b = MockBroker(avail_cash=100000.0)
    b_12b.set_tick("000525.SZ", 5.00, open_px=4.85, ask1=5.01)
    b_12b.add_order_raw("000525.SZ", status=52, tag="V23_SEMI_AUTO_B", side="BUY", shares=1000, limit_px=5.12)
    m_12b, c_12b, _ = load_executor(b_12b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18,
    }, init_dt=(2026, 12, 2, 11, 29, 55))
    can_calls_12b = [0]
    tick_at(m_12b, c_12b, 2026, 12, 2, 11, 29, 56)
    m_12b.cancel = lambda oid, aid, at, cx: (can_calls_12b.__setitem__(0, can_calls_12b[0] + 1) or False)
    tick_at(m_12b, c_12b, 2026, 12, 2, 11, 30, 0)
    assert can_calls_12b[0] == 0 and (not m_12b._G_STATE["buy_single"]["canceled"])
    b_12b.orders[0]["status"] = 53
    tick_at(m_12b, c_12b, 2026, 12, 2, 11, 30, 2)
    assert m_12b._G_STATE["buy_single"]["canceled"]
    record("R12_01", "R12-P1-1-Status52NonCancelable", "Status 52 never re-cancels or burns retry quota in Insurance B / cutoff cancel")

    # R12_02: R12-P1-2 can_sell > 0 with active/pending-cancel SELL_TAG or TP_TAG (51/52/48-empty-oid) never emits duplicate sell!
    b_12c = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_12c.set_position("000716.SZ", 1000, 1000)
    b_12c.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    m_12c, c_12c, _ = load_executor(b_12c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(m_12c, c_12c, 2026, 12, 3, 14, 55, 0)
    assert len(b_12c.orders) == 1
    def cancel_to_51_early_thaw(oid, aid, at, ctx_arg):
        for o in b_12c.orders:
            if o["oid"] == oid:
                o["status"] = 51
        b_12c.positions["000716"]["can_use"] = 1000  # POSITION thawed ahead of ORDER 51->54!
        return True
    m_12c.cancel = cancel_to_51_early_thaw
    tick_at(m_12c, c_12c, 2026, 12, 3, 14, 55, 13)  # 12s chase -> status=51 & can_use=1000
    for sec in (15, 17, 19):
        tick_at(m_12c, c_12c, 2026, 12, 3, 14, 55, sec)
        assert len(b_12c.orders) == 1, "Duplicate sell emitted while SELL_TAG in 51!"
    b_12c.orders[0]["status"] = 54
    tick_at(m_12c, c_12c, 2026, 12, 3, 14, 55, 21)
    assert len(b_12c.orders) == 2 and b_12c.orders[1]["shares"] == 1000
    # Part B: TP_TAG in 52 while can_use=500, and SELL_TAG in 48 with empty oid while can_use=500
    b_12d = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_12d.set_position("000716.SZ", 1000, 500)
    b_12d.add_order_raw("000716.SZ", status=52, tag="V23_PRE_TP", side="SELL", shares=500, limit_px=10.80)
    b_12d.set_tick("000716.SZ", 10.20, open_px=10.20, bid1=10.19, prev_close=10.00)
    m_12d, c_12d, _ = load_executor(b_12d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    m_12d._G_STATE["sell_single"]["sell_active"] = True
    m_12d._G_STATE["sell_single"]["sell_reason"] = "test"
    for sec in (0, 2, 4):
        tick_at(m_12d, c_12d, 2026, 12, 3, 14, 55, sec)
        assert len(b_12d.orders) == 1, "Duplicate sell emitted while TP_TAG in 52!"
    b_12d.orders[0]["status"] = 53
    b_12d.add_order_raw("000716.SZ", status=48, tag="V23_SEMI_AUTO_S", side="SELL", shares=500, limit_px=10.05)
    b_12d.orders[1]["oid"] = ""  # Local unreported 48 without SysID yet!
    for sec in (6, 8, 10):
        tick_at(m_12d, c_12d, 2026, 12, 3, 14, 55, sec)
        assert len(b_12d.orders) == 2, "Duplicate sell emitted while SELL_TAG in 48 without SysID!"
    b_12d.orders[1]["status"] = 54
    tick_at(m_12d, c_12d, 2026, 12, 3, 14, 55, 12)
    assert len(b_12d.orders) == 3
    record("R12_02", "R12-P1-2-NoDupSellWith51_52_48", "can_sell>0 waits cleanly without duplicate SELL when TP_TAG/SELL_TAG is 51/52/48")

    # R12_03: R12-P1-3 Pre-TP terminal 53 unlocks re-hang & TP breach; Buy 255 & (50+255) cutoff safe
    b_12e = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_12e.set_position("002197.SZ", 1000, 1000)
    b_12e.set_tick("002197.SZ", 10.20, open_px=10.10, bid1=10.19, prev_close=10.00)
    m_12e, c_12e, _ = load_executor(b_12e, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_PRE_LIMIT_TP_PX": 10.80,
    })
    tick_at(m_12e, c_12e, 2026, 12, 3, 9, 26, 0)
    assert len(b_12e.orders) == 1 and b_12e.orders[0]["tag"] == "V23_PRE_TP"
    b_12e.fill_order(b_12e.orders[0]["oid"], 10.80, partial_shares=400)  # 55 (600 left)
    b_12e.cancel(b_12e.orders[0]["oid"], "18890995", "stock", c_12e)    # 53 (600 thawed)
    assert b_12e.orders[0]["status"] == 53 and b_12e.positions["002197"]["can_use"] == 600
    tick_at(m_12e, c_12e, 2026, 12, 3, 9, 30, 5)  # Must unlock & re-hang TP_TAG #2 for 600 shares!
    assert len(b_12e.orders) == 2 and b_12e.orders[1]["tag"] == "V23_PRE_TP" and b_12e.orders[1]["shares"] == 600
    # Second 53 followed by price >= TP_PX immediately triggers SELL_TAG cash-in!
    b_12e.fill_order(b_12e.orders[1]["oid"], 10.80, partial_shares=200)
    b_12e.cancel(b_12e.orders[1]["oid"], "18890995", "stock", c_12e)
    b_12e.set_tick("002197.SZ", 10.85, open_px=10.10, bid1=10.84, prev_close=10.00)
    tick_at(m_12e, c_12e, 2026, 12, 3, 9, 30, 10)
    assert len(b_12e.orders) == 3 and b_12e.orders[2]["tag"] == "V23_SEMI_AUTO_S" and b_12e.orders[2]["shares"] == 400
    # Part B: Buy 255 does not burn Insurance B chase_used & simultaneous (50 + 255) waits past cutoff
    b_12f = MockBroker(avail_cash=100000.0)
    b_12f.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_12f, c_12f, _ = load_executor(b_12f, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CANCEL_HHMM": 1030,
    })
    tick_at(m_12f, c_12f, 2026, 12, 2, 9, 26, 0)
    b_12f.orders[0]["status"] = 255
    b_12f.set_tick("000158.SZ", 20.45, open_px=20.00, ask1=20.45, prev_close=20.00)
    tick_at(m_12f, c_12f, 2026, 12, 2, 9, 30, 3)  # Status 255: does NOT burn chase_used!
    assert (not m_12f._G_STATE["buy_single"]["chase_used"]) and (not m_12f._G_STATE["buy_single"]["done"])
    b_12f.orders[0]["status"] = 50
    b_12f.add_order_raw("000158.SZ", status=255, tag="V23_SEMI_AUTO_B", side="BUY", shares=100, limit_px=20.10)
    tick_at(m_12f, c_12f, 2026, 12, 2, 10, 30, 0)  # Cancels 50 -> still waits on 255 before canceled=True!
    assert b_12f.orders[0]["status"] == 54 and (not m_12f._G_STATE["buy_single"]["canceled"])
    b_12f.orders[1]["status"] = 54
    tick_at(m_12f, c_12f, 2026, 12, 2, 10, 30, 2)
    assert m_12f._G_STATE["buy_single"]["canceled"]
    record("R12_03", "R12-P1-3-PreTP53AndBuy255", "Pre-TP terminal 53 unlocks re-hang/TP-breach & buy 255 preserves Insurance B + mixed cutoff")

    # =========================================================================
    # Round 13 Zero-Defect Convergence Audit Regression Tests (R13_01 - R13_02)
    # =========================================================================

    # R13_01: R13-P1-1 Pre-TP breaching SELL_PRE_LIMIT_TP_PX still cashes in after pre_tp_canceled=True
    # or after a late >14:50 TP cancel/53 without looping TP_TAG re-hangs
    b_13a = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_13a.set_position("002197.SZ", 1000, 1000)
    b_13a.set_tick("002197.SZ", 20.00, open_px=20.00, bid1=19.99, prev_close=20.00)
    m_13a, c_13a, _ = load_executor(b_13a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tick_at(m_13a, c_13a, 2026, 12, 3, 9, 26, 0)
    assert len(b_13a.orders) == 1
    for tsec, cnt in ((1, 2), (4, 3)):
        b_13a.orders[-1]["status"] = 57
        b_13a.positions["002197"]["can_use"] = 1000
        tick_at(m_13a, c_13a, 2026, 12, 3, 9, 30, tsec)
        assert len(b_13a.orders) == cnt
    b_13a.orders[-1]["status"] = 57
    b_13a.positions["002197"]["can_use"] = 1000
    tick_at(m_13a, c_13a, 2026, 12, 3, 9, 30, 7)  # 3rd reject -> pre_tp_canceled=True (no more TP_TAG!)
    assert m_13a._G_STATE["sell_single"]["pre_tp_canceled"] and len(b_13a.orders) == 3
    tick_at(m_13a, c_13a, 2026, 12, 3, 10, 0, 0)  # Below TP_PX: must NOT loop re-hanging TP_TAG
    assert len(b_13a.orders) == 3
    b_13a.set_tick("002197.SZ", 22.50, open_px=20.00, bid1=22.49, ask1=22.50, prev_close=20.00)
    tick_at(m_13a, c_13a, 2026, 12, 3, 11, 0, 0)  # Surges >= TP_PX -> MUST cash in via SELL_TAG!
    assert len(b_13a.orders) == 4 and b_13a.orders[3]["tag"] == "V23_SEMI_AUTO_S" and b_13a.orders[3]["shares"] == 1000
    # Part B: Late-day >14:50 TP_TAG partial-cancel 53 at 14:51 unlocks & cashes in on 14:52 breach
    b_13b = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_13b.set_position("002197.SZ", 1000, 1000)
    b_13b.set_tick("002197.SZ", 20.00, open_px=20.00, bid1=19.99, prev_close=20.00)
    m_13b, c_13b, _ = load_executor(b_13b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tick_at(m_13b, c_13b, 2026, 12, 3, 9, 26, 0)
    b_13b.fill_order(b_13b.orders[0]["oid"], 22.40, partial_shares=400)
    b_13b.cancel(b_13b.orders[0]["oid"], "18890995", "stock", c_13b)
    tick_at(m_13b, c_13b, 2026, 12, 3, 14, 51, 0)  # Unlocks pre_tp_sent without re-hanging TP_TAG >14:50
    assert len(b_13b.orders) == 1 and (not m_13b._G_STATE["sell_single"]["pre_tp_sent"])
    b_13b.set_tick("002197.SZ", 22.50, open_px=20.00, bid1=22.49, ask1=22.50, prev_close=20.00)
    tick_at(m_13b, c_13b, 2026, 12, 3, 14, 52, 0)
    assert len(b_13b.orders) == 2 and b_13b.orders[1]["tag"] == "V23_SEMI_AUTO_S" and b_13b.orders[1]["shares"] == 600
    record("R13_01", "R13-P1-1-PreTPCanceledBreach", "Pre-TP breach cashes in after pre_tp_canceled=True and late >14:50 53/54 unlock")

    # R13_02: R13-P1-2 12s plunge-chase polls 51 pending-cancel (can_sell==0) and 255 transit at 2s (not 12s cooldown!)
    b_13c = MockBroker(avail_cash=10000.0, enforce_cage=True)
    b_13c.set_position("000716.SZ", 1000, 1000)
    b_13c.set_tick("000716.SZ", 10.40, open_px=10.20, bid1=10.39, prev_close=10.00)
    m_13c, c_13c, _ = load_executor(b_13c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(m_13c, c_13c, 2026, 12, 3, 14, 55, 0)
    assert len(b_13c.orders) == 1
    m_13c.cancel = lambda oid, aid, at, cx: ([o.__setitem__("status", 51) for o in b_13c.orders if o["oid"] == oid] and True)
    b_13c.set_tick("000716.SZ", 9.80, open_px=10.20, bid1=9.80, prev_close=10.00)
    tick_at(m_13c, c_13c, 2026, 12, 3, 14, 55, 13)  # 12s chase -> status=51, can_use stays 0!
    assert b_13c.orders[0]["status"] == 51 and b_13c.positions["000716"]["can_use"] == 0
    tick_at(m_13c, c_13c, 2026, 12, 3, 14, 55, 15)  # +2s poll while still 51/can_use==0
    assert len(b_13c.orders) == 1 and not m_13c._G_STATE["sell_single"]["sell_done"]
    b_13c.orders[0]["status"] = 54
    b_13c.positions["000716"]["can_use"] = 1000
    tick_at(m_13c, c_13c, 2026, 12, 3, 14, 55, 17)  # +2s after thaw: MUST resend immediately (not 12s wait)!
    assert len(b_13c.orders) == 2 and b_13c.orders[1]["shares"] == 1000
    # Part B: status 255 while can_use>0 also polls in 2s instead of 12s cooldown
    b_13c.orders[1]["status"] = 255
    b_13c.positions["000716"]["can_use"] = 1000
    tick_at(m_13c, c_13c, 2026, 12, 3, 14, 55, 30)  # 13s later sees 255
    b_13c.orders[1]["status"] = 54
    tick_at(m_13c, c_13c, 2026, 12, 3, 14, 55, 32)  # +2s later MUST fire sell #3 immediately!
    assert len(b_13c.orders) == 3 and b_13c.orders[2]["shares"] == 1000
    record("R13_02", "R13-P1-2-Chase2sThawPoll", "12s chase cancel preserves 2s thaw polling across 51/can_use==0 and 255")

    # =========================================================================
    # Round 14 Zero-Defect Convergence Audit Regression Tests (R14_01)
    # =========================================================================

    # R14_01: R14-P1-1 Basket restart with adopted live legs must track adopted frozen cash in basket_ref_avail
    # so subsequent 57/54 retries on adopted legs are NOT starved by async_avail = ref_avail - other_committed!
    b_14a = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_14a.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_14a.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b_14a.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    m_14a_pre, c_14a_pre, _ = load_executor(b_14a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
        },  # 688502.SH open ref initially missing -> stays unsent while legs 1 & 2 pre-bury!
    })
    tick_at(m_14a_pre, c_14a_pre, 2026, 12, 2, 9, 26, 0)
    assert len(b_14a.orders) == 2 and b_14a.avail_cash < 110000.0
    # Restart at 09:27:00 with 688502.SH open ref filled!
    m_14a, c_14a, _ = load_executor(b_14a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_14a, c_14a, 2026, 12, 2, 9, 27, 1)  # Adopts legs 1&2, sends leg 3 (688502.SH)!
    assert len(b_14a.orders) == 3 and b_14a.orders[2]["code"] == "688502.SH"
    # At 09:30:00, leg 1 (300085.SZ) smashes -1.0% and gets 57 cage reject on 09:30 release!
    b_14a.set_tick("300085.SZ", 19.65, open_px=20.00, ask1=19.65)
    b_14a.release_0925_preorders_at_0930()
    assert b_14a.orders[0]["status"] == 57 and b_14a.avail_cash > 95000.0
    tick_at(m_14a, c_14a, 2026, 12, 2, 9, 30, 1)  # Adopted leg 1 MUST retry with full ~1/3 allocation!
    assert len(b_14a.orders) == 4 and b_14a.orders[3]["code"] == "300085.SZ" and b_14a.orders[3]["status"] == 50
    # Part B: All 3 legs adopted live on restart -> leg 1 gets 57 & retries, then leg 2 gets 57 & MUST also retry!
    b_14b = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_14b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_14b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b_14b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    m_14b_pre, c_14b_pre, _ = load_executor(b_14b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_14b_pre, c_14b_pre, 2026, 12, 2, 9, 26, 0)
    assert len(b_14b.orders) == 3
    m_14b, c_14b, _ = load_executor(b_14b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_14b, c_14b, 2026, 12, 2, 9, 27, 1)  # Adopts all 3 live orders!
    b_14b.set_tick("300085.SZ", 19.65, open_px=20.00, ask1=19.65)
    b_14b.release_0925_preorders_at_0930()
    assert b_14b.orders[0]["status"] == 57
    tick_at(m_14b, c_14b, 2026, 12, 2, 9, 30, 1)  # Leg 1 retries cleanly!
    assert len(b_14b.orders) == 4 and b_14b.orders[3]["code"] == "300085.SZ"
    # 1 second later leg 2 gets 54 unexpected cancel & refunds cash -> MUST NOT be starved!
    b_14b.orders[1]["status"] = 54
    b_14b.avail_cash += b_14b.orders[1]["frozen_cash"]
    b_14b.orders[1]["frozen_cash"] = 0.0
    tick_at(m_14b, c_14b, 2026, 12, 2, 9, 30, 2)
    assert len(b_14b.orders) == 5 and b_14b.orders[4]["code"] == "300461.SZ" and b_14b.orders[4]["status"] == 50
    record("R14_01", "R14-P1-1-BasketRestartRetry", "Basket restart adopted live legs preserve committed cash & retry 57/54 without starvation")

    # =========================================================================
    # Round 15 Independent Audit Regression Tests (R15_01 - R15_02)
    # =========================================================================

    # R15_01: _inspect_live_buy_commit_cash boundary defense + R14-P1-1 basket restart / 57 thaw lag with dust >= eff_min
    b_15a = MockBroker(avail_cash=10000.0)
    m_15a, _, _ = load_executor(b_15a, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"})
    m_15a.get_trade_detail_data = lambda aid, at, dt: None
    assert m_15a._inspect_live_buy_commit_cash("300085.SZ", "V23_SEMI_AUTO_B") == 0.0
    m_15a.get_trade_detail_data = lambda aid, at, dt: (_ for _ in ()).throw(RuntimeError("err"))
    assert m_15a._inspect_live_buy_commit_cash("300085.SZ", "V23_SEMI_AUTO_B") == 0.0
    dirty_orders = [
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=50, m_nVolumeTotalOriginal=None, m_nVolumeTraded=None, m_dLimitPrice=20.0),
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=50, m_nVolumeTotalOriginal=100, m_nVolumeTraded=0, m_dLimitPrice=0.0),
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=50, m_nVolumeTotalOriginal=100, m_nVolumeTraded=0, m_dLimitPrice=float("nan")),
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=50, m_nVolumeTotalOriginal=-200, m_nVolumeTraded=50, m_dLimitPrice=20.0),
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=55, m_nVolumeTotalOriginal=1000, m_nVolumeTraded=1200, m_dLimitPrice=20.0),
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=55, m_nVolumeTotalOriginal=1000, m_nVolumeTraded=400, m_dLimitPrice=20.0),
        MockObj(m_strInstrumentID="300085", m_strRemark="V23_SEMI_AUTO_B", m_strOptName="", m_nOrderStatus=255, m_nVolumeTotalOriginal=500, m_nVolumeTraded=0, m_dLimitPrice=20.0),
    ]
    m_15a.get_trade_detail_data = lambda aid, at, dt: dirty_orders
    exp_dirty_cash = m_15a._calc_order_commit_cash(600, 20.0) + m_15a._calc_order_commit_cash(500, 20.0)
    assert abs(m_15a._inspect_live_buy_commit_cash("300085.SZ", "V23_SEMI_AUTO_B") - exp_dirty_cash) < 1e-6

    # Part B: Full 3-leg restart with 10,500 RMB dust (>= eff_min 6,667) + 2s m_dAvailable thaw lag on 57 reject!
    b_15b = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_15b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_15b.set_tick("688502.SH", 95.00, open_px=95.00, ask1=95.00)
    b_15b.set_tick("688111.SH", 95.00, open_px=95.00, ask1=95.00)
    m_15b_pre, c_15b_pre, _ = load_executor(b_15b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "688502.SH", "688111.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "688502.SH": {"open": 95.00, "zt": 114.00},
            "688111.SH": {"open": 95.00, "zt": 114.00},
        },
    })
    tick_at(m_15b_pre, c_15b_pre, 2026, 12, 2, 9, 26, 0)
    assert len(b_15b.orders) == 3 and b_15b.avail_cash > 6667.0  # > 6,667 eff_min dust!
    m_15b, c_15b, _ = load_executor(b_15b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "688502.SH", "688111.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "688502.SH": {"open": 95.00, "zt": 114.00},
            "688111.SH": {"open": 95.00, "zt": 114.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_15b, c_15b, 2026, 12, 2, 9, 27, 1)  # Adopts all 3 live legs
    # Both legs 1 & 2 get 57, but ORDER flips ahead of m_dAvailable thaw!
    b_15b.orders[0]["status"] = 57
    b_15b.orders[1]["status"] = 57
    b_15b.set_tick("300085.SZ", 19.65, open_px=20.00, ask1=19.65)
    b_15b.set_tick("688502.SH", 93.00, open_px=95.00, ask1=93.00)
    tick_at(m_15b, c_15b, 2026, 12, 2, 9, 30, 1)  # Lagging dust only -> MUST wait, not lock ~10k!
    assert len(b_15b.orders) == 3 and m_15b._G_STATE["basket_total_budget"] == 0.0
    # Staggered thaw: only leg 1 cash returns at +1s while leg 2 still lagging!
    b_15b.avail_cash += b_15b.orders[0]["frozen_cash"]
    b_15b.orders[0]["frozen_cash"] = 0.0
    tick_at(m_15b, c_15b, 2026, 12, 2, 9, 30, 2)  # Must STILL wait for leg 2 thaw!
    assert len(b_15b.orders) == 3 and m_15b._G_STATE["basket_total_budget"] == 0.0
    # Leg 2 finishes thawing at +2s -> BOTH retry with full ~100k allocation!
    b_15b.avail_cash += b_15b.orders[1]["frozen_cash"]
    b_15b.orders[1]["frozen_cash"] = 0.0
    tick_at(m_15b, c_15b, 2026, 12, 2, 9, 30, 3)
    assert len(b_15b.orders) == 5
    assert b_15b.orders[3]["shares"] >= 4500 and b_15b.orders[4]["shares"] >= 1000
    record("R15_01", "R15-P1-1-ThawLagAndCommit", "_inspect_live_buy_commit_cash dirty fields safe & basket 3-leg restart waits staggered 57 thaw")

    # R15_02: 55->53 refund after 3/3 restart must NOT inflate 57 retry >1/3, plus non-restart & single-stock thaw lag
    b_15c = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_15c.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_15c.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b_15c.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    m_15c_pre, c_15c_pre, _ = load_executor(b_15c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_15c_pre, c_15c_pre, 2026, 12, 2, 9, 26, 0)
    b_15c.fill_order(b_15c.orders[1]["oid"], 30.00, partial_shares=1000)  # Leg 2 partial 55 (1000/3200)
    m_15c, c_15c, _ = load_executor(b_15c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_15c, c_15c, 2026, 12, 2, 9, 27, 1)
    b_15c.cancel(b_15c.orders[1]["oid"], "18890995", "stock", c_15c)  # Leg 2 becomes 53 & refunds ~66k
    tick_at(m_15c, c_15c, 2026, 12, 2, 9, 30, 1)  # Leg 2 marked done=True
    b_15c.set_tick("300085.SZ", 19.65, open_px=20.00, ask1=19.65)
    b_15c.release_0925_preorders_at_0930()  # Leg 1 gets 57; avail now ~167k!
    tick_at(m_15c, c_15c, 2026, 12, 2, 9, 30, 3)  # Leg 1 retry MUST stay <= 105k (1/3), NOT 166k!
    assert len(b_15c.orders) == 4 and b_15c.orders[3]["shares"] * b_15c.orders[3]["limit_px"] <= 110000.0

    # Part B: Single-stock BUY_CASH_RATIO=0.80 57 reject with 1s thaw lag waits for 80k thaw instead of buying 20k dust!
    b_15d = MockBroker(avail_cash=100000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_15d.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_15d, c_15d, _ = load_executor(b_15d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.80,
    })
    tick_at(m_15d, c_15d, 2026, 12, 2, 9, 26, 0)
    assert len(b_15d.orders) == 1 and b_15d.avail_cash >= 20000.0  # 20k free >= BUY_MIN_CASH
    b_15d.orders[0]["status"] = 57  # ORDER updates ahead of avail_cash thaw!
    b_15d.set_tick("000158.SZ", 19.65, open_px=20.00, ask1=19.65)
    tick_at(m_15d, c_15d, 2026, 12, 2, 9, 30, 1)  # Must wait instead of sending 20k mini order!
    assert len(b_15d.orders) == 1
    b_15d.avail_cash = 100000.0
    tick_at(m_15d, c_15d, 2026, 12, 2, 9, 30, 2)  # Thawed -> sends full ~80k order!
    assert len(b_15d.orders) == 2 and b_15d.orders[1]["shares"] >= 3900
    # Part C: Non-restart basket 57 reject with 1s thaw lag (10k dust) waits then buys full 1/3, plus 5s timeout fallback
    b_15e = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_15e.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_15e.set_tick("688502.SH", 95.00, open_px=95.00, ask1=95.00)
    b_15e.set_tick("688111.SH", 95.00, open_px=95.00, ask1=95.00)
    m_15e, c_15e, _ = load_executor(b_15e, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "688502.SH", "688111.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "688502.SH": {"open": 95.00, "zt": 114.00},
            "688111.SH": {"open": 95.00, "zt": 114.00},
        },
    })
    tick_at(m_15e, c_15e, 2026, 12, 2, 9, 26, 0)
    b_15e.orders[0]["status"] = 57  # ORDER flips to 57 while avail lags at ~11k dust!
    b_15e.set_tick("300085.SZ", 19.65, open_px=20.00, ask1=19.65)
    tick_at(m_15e, c_15e, 2026, 12, 2, 9, 30, 1)  # Must NOT send 500-share mini order!
    assert len(b_15e.orders) == 3
    b_15e.avail_cash += b_15e.orders[0]["frozen_cash"]
    b_15e.orders[0]["frozen_cash"] = 0.0
    tick_at(m_15e, c_15e, 2026, 12, 2, 9, 30, 2)  # Thawed -> full ~4900 shares!
    assert len(b_15e.orders) == 4 and b_15e.orders[3]["shares"] >= 4500
    # 5s timeout fallback if cash never fully thaws -> proceeds with available cash rather than deadlocking
    b_15e.orders[3]["status"] = 54
    b_15e.avail_cash = 20000.0
    tick_at(m_15e, c_15e, 2026, 12, 2, 9, 30, 5)
    assert len(b_15e.orders) == 4
    tick_at(m_15e, c_15e, 2026, 12, 2, 9, 30, 10)  # >= 5s -> proceeds cleanly with 20k!
    assert len(b_15e.orders) == 5 and b_15e.orders[4]["shares"] >= 900
    record("R15_02", "R15-P1-1-53Conservation+SingleThaw", "Post-restart 53 refund never inflates 57 >1/3 & basket/single 57 thaw lag + 5s fallback PASS")

    # =========================================================================
    # Round 16 Independent Audit Regression Tests (R16_01 - R16_02)
    # =========================================================================

    # R16_01: Single-stock restart adoption backfills committed_cash so post-restart 57 thaw lag waits instead of buying dust!
    b_16a = MockBroker(avail_cash=100000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_16a.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_16a_pre, c_16a_pre, _ = load_executor(b_16a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.80,
    })
    tick_at(m_16a_pre, c_16a_pre, 2026, 12, 2, 9, 26, 0)
    assert len(b_16a.orders) == 1 and b_16a.avail_cash >= 20000.0
    m_16a, c_16a, _ = load_executor(b_16a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.80,
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_16a, c_16a, 2026, 12, 2, 9, 27, 1)  # Adopts live order & backfills committed_cash
    assert m_16a._G_STATE["buy_single"]["committed_cash"] > 75000.0
    b_16a.orders[0]["status"] = 57  # ORDER flips ahead of avail_cash thaw (20k dust >= BUY_MIN_CASH)
    b_16a.set_tick("000158.SZ", 19.65, open_px=20.00, ask1=19.65)
    tick_at(m_16a, c_16a, 2026, 12, 2, 9, 30, 1)  # Must WAIT for thaw, NOT fire 20k mini order!
    assert len(b_16a.orders) == 1
    b_16a.avail_cash = 100000.0
    tick_at(m_16a, c_16a, 2026, 12, 2, 9, 30, 2)  # Thawed -> full ~80k order!
    assert len(b_16a.orders) == 2 and b_16a.orders[1]["shares"] >= 3900
    record("R16_01", "R16-P1-1-SingleRestartThaw", "Single-stock restart adoption backfills committed_cash & waits 57 thaw instead of buying dust")

    # R16_02: Single-stock BUY_CASH_RATIO=0.50 scales thaw check by 1/eff_cr; BUY_MAX_CASH=5000 has zero delay; 5s fallback
    b_16b = MockBroker(avail_cash=100000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_16b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_16b, c_16b, _ = load_executor(b_16b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.50,
    })
    tick_at(m_16b, c_16b, 2026, 12, 2, 9, 26, 0)
    assert len(b_16b.orders) == 1 and b_16b.avail_cash >= 50000.0
    b_16b.orders[0]["status"] = 57  # Lagging at 50k (>= exp_thaw*0.95 without /eff_cr!)
    b_16b.set_tick("000158.SZ", 19.65, open_px=20.00, ask1=19.65)
    tick_at(m_16b, c_16b, 2026, 12, 2, 9, 30, 1)  # Must WAIT instead of firing 50k*0.5=25k quarter order!
    assert len(b_16b.orders) == 1
    b_16b.avail_cash = 100000.0
    tick_at(m_16b, c_16b, 2026, 12, 2, 9, 30, 2)  # Thawed -> full ~50k (2400+ shares)!
    assert len(b_16b.orders) == 2 and b_16b.orders[1]["shares"] >= 2400
    # 5s timeout fallback if cash never thaws
    b_16b.orders[1]["status"] = 54
    b_16b.avail_cash = 50000.0
    tick_at(m_16b, c_16b, 2026, 12, 2, 9, 30, 5)
    assert len(b_16b.orders) == 2
    tick_at(m_16b, c_16b, 2026, 12, 2, 9, 30, 10)  # >= 5s -> proceeds cleanly rather than deadlocking!
    assert len(b_16b.orders) == 3 and b_16b.orders[2]["shares"] >= 1200
    # Part B: BUY_CASH_RATIO=0.50 + BUY_MAX_CASH=5000 on 100k cash has 95k >= (5000*0.95)/0.50 -> zero unnecessary wait!
    b_16c = MockBroker(avail_cash=100000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_16c.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_16c, c_16c, _ = load_executor(b_16c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_CASH_RATIO": 0.50, "BUY_MAX_CASH": 5000.0,
    })
    tick_at(m_16c, c_16c, 2026, 12, 2, 9, 26, 0)
    b_16c.orders[0]["status"] = 57
    b_16c.set_tick("000158.SZ", 19.65, open_px=20.00, ask1=19.65)
    tick_at(m_16c, c_16c, 2026, 12, 2, 9, 30, 1)  # Zero unnecessary thaw delay when avail*0.5 >= BUY_MAX_CASH!
    assert len(b_16c.orders) == 2 and b_16c.orders[1]["shares"] == 200
    record("R16_02", "R16-P1-2-CashRatioHalfThaw", "Single-stock BUY_CASH_RATIO=0.50 scales thaw guard, keeps 5s fallback & zero-wait on MAX_CASH")

    # =========================================================================
    # Round 17 Independent Audit Regression Tests (R17_01 - R17_02)
    # =========================================================================

    # R17_01: BASKET BUY_CASH_RATIO=0.50 mid-day restart (3/3 live + 1s thaw lag, 1/3 filled 56 + 2/3 live, and 2/3 live) preserves exact 1/3 of 50%!
    b_17a = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_17a.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_17a.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b_17a.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    m_17a_pre, c_17a_pre, _ = load_executor(b_17a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_17a_pre, c_17a_pre, 2026, 12, 2, 9, 26, 0)
    assert len(b_17a.orders) == 3 and b_17a.avail_cash > 145000.0
    m_17a, c_17a, _ = load_executor(b_17a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_17a, c_17a, 2026, 12, 2, 9, 27, 1)  # Adopts all 3 live legs
    b_17a.orders[0]["status"] = 57  # Leg 1 rejected; even if thaw lags at 150k, budget MUST stay ~50k (NOT 75k/100k)!
    b_17a.set_tick("300085.SZ", 19.65, open_px=20.00, ask1=19.65)
    tick_at(m_17a, c_17a, 2026, 12, 2, 9, 30, 1)
    assert len(b_17a.orders) == 4 and b_17a.orders[3]["shares"] * b_17a.orders[3]["limit_px"] <= 52000.0
    assert b_17a.orders[3]["shares"] >= 2300

    # Part B: Leg 1 filled 56 (~50k) BEFORE restart, Legs 2 & 3 live (~50k each), BUY_CASH_RATIO=0.50 -> Leg 2 57 retry stays ~50k!
    b_17b = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_17b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_17b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b_17b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    m_17b_pre, c_17b_pre, _ = load_executor(b_17b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_17b_pre, c_17b_pre, 2026, 12, 2, 9, 26, 0)
    b_17b.fill_order(b_17b.orders[0]["oid"], 20.00)  # Leg 1 fills 56 before restart
    m_17b, c_17b, _ = load_executor(b_17b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_17b, c_17b, 2026, 12, 2, 9, 27, 1)
    b_17b.set_tick("300461.SZ", 29.40, open_px=30.00, ask1=29.40)
    b_17b.release_0925_preorders_at_0930()  # Leg 2 gets 57 & thaws
    tick_at(m_17b, c_17b, 2026, 12, 2, 9, 30, 1)
    assert len(b_17b.orders) == 4 and b_17b.orders[3]["code"] == "300461.SZ"
    assert b_17b.orders[3]["shares"] * b_17b.orders[3]["limit_px"] <= 52000.0

    # Part C: 2/3 live legs placed before restart with BUY_CASH_RATIO=0.50 -> 3rd leg after restart gets ~50k (NOT 100k)!
    b_17c = MockBroker(avail_cash=300000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_17c.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00)
    b_17c.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00)
    b_17c.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00)
    m_17c_pre, c_17c_pre, _ = load_executor(b_17c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
        },
    })
    tick_at(m_17c_pre, c_17c_pre, 2026, 12, 2, 9, 26, 0)
    assert len(b_17c.orders) == 2
    m_17c, c_17c, _ = load_executor(b_17c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 27, 0))
    tick_at(m_17c, c_17c, 2026, 12, 2, 9, 27, 1)
    assert len(b_17c.orders) == 3 and b_17c.orders[2]["code"] == "688502.SH"
    assert b_17c.orders[2]["shares"] * b_17c.orders[2]["limit_px"] <= 52000.0
    record("R17_01", "R17-P1-1-BasketHalfPosRestart", "BASKET BUY_CASH_RATIO=0.50 restart (3/3, 56+2/3, 2/3) keeps exact 1/3 of 50%")

    # R17_02: BUY_FIXED_SHARES=4000 + BUY_CASH_RATIO=0.50 + Insurance B partial fill (3000/4000 > 50k) chases remaining 1000!
    b_17d = MockBroker(avail_cash=100000.0, enforce_cage=True, freeze_buy_cash=True, pre_freeze_fee_rate=0.003)
    b_17d.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00)
    m_17d, c_17d, _ = load_executor(b_17d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
        "BUY_FIXED_SHARES": 4000, "BUY_CASH_RATIO": 0.50,
    })
    tick_at(m_17d, c_17d, 2026, 12, 2, 9, 26, 0)
    assert len(b_17d.orders) == 1 and b_17d.orders[0]["shares"] == 4000
    b_17d.fill_order(b_17d.orders[0]["oid"], 20.30, partial_shares=3000)  # 60,900 > 100k*0.50!
    b_17d.set_tick("000158.SZ", 20.60, open_px=20.00, ask1=20.60)
    tick_at(m_17d, c_17d, 2026, 12, 2, 9, 30, 3)  # Triggers Insurance B cancel
    assert b_17d.orders[0]["status"] == 53
    tick_at(m_17d, c_17d, 2026, 12, 2, 9, 30, 4)  # Enters chase_mode with rem_fixed=1000
    tick_at(m_17d, c_17d, 2026, 12, 2, 9, 30, 5)  # Must chase exact remaining 1000 shares (NOT drop them)!
    assert len(b_17d.orders) == 2 and b_17d.orders[1]["shares"] == 1000 and b_17d.orders[1]["status"] == 50
    record("R17_02", "R17-P1-2-FixedSharesInsBHalfRatio", "BUY_FIXED_SHARES>0 with BUY_CASH_RATIO<1.0 completes Insurance B partial-fill chase cleanly")

    # =========================================================================
    # V2.4 Upgrade Regression Tests (V24_01 - V24_10)
    # =========================================================================

    # V24_01: deal_callback & account_callback millisecond trigger (zero on_timer) + [SWAP_MS] + silence guards
    b_24a = MockBroker(avail_cash=5000.0, freeze_buy_cash=True, enforce_cage=True)
    b_24a.set_position("000525.SZ", 10000, 10000)
    b_24a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_24a.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_24a, c_24a, _ = load_executor(b_24a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    out_24a_s = tick_at(m_24a, c_24a, 2026, 12, 2, 9, 26, 0)
    assert "[SWAP_MS] 卖单发出@" in out_24a_s and len(b_24a.orders) == 1
    b_24a.fill_order(b_24a.orders[0]["oid"], 10.00, partial_shares=5000)  # +50k -> avail=55k
    MockDateTime.set(2026, 12, 2, 9, 30, 0, 142000)
    buf_24a = io.StringIO()
    with redirect_stdout(buf_24a):
        # Buy deal ignored cleanly; lunch ignored cleanly; sell deal triggers immediately WITHOUT on_timer!
        m_24a.deal_callback(c_24a, MockObj(m_strInstrumentID="688592.SH", m_nOffsetFlag=48, m_nVolume=100, m_dTradeAmount=2000.0))
        assert len(b_24a.orders) == 1
        m_24a.deal_callback(c_24a, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=5000, m_dTradeAmount=50000.0))
    out_cb1 = buf_24a.getvalue()
    assert len(b_24a.orders) == 2 and b_24a.orders[1]["code"] == "688592.SH" and b_24a.orders[1]["shares"] >= 2600
    assert "[SWAP_MS] 成交回调到达@09:30:00.142" in out_cb1 and "[SWAP_MS] 买单发出@09:30:00.142" in out_cb1
    # Part B: account_callback after delay_cash_credit=True triggers buy immediately WITHOUT on_timer!
    b_24b = MockBroker(avail_cash=5000.0, freeze_buy_cash=True, enforce_cage=True)
    b_24b.set_position("000525.SZ", 5000, 5000)
    b_24b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_24b.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_24b, c_24b, _ = load_executor(b_24b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
    })
    tick_at(m_24b, c_24b, 2026, 12, 2, 9, 26, 0)
    b_24b.fill_order(b_24b.orders[0]["oid"], 10.00, delay_cash_credit=True)
    MockDateTime.set(2026, 12, 2, 9, 30, 0, 250000)
    with redirect_stdout(io.StringIO()):
        # Wrong account ignored; unchanged cash ignored
        m_24b.account_callback(c_24b, MockObj(m_strAccountID="99999999", m_dAvailable=99999.0))
        m_24b.account_callback(c_24b, MockObj(m_strAccountID="18890995", m_dAvailable=5000.0))
    assert len(b_24b.orders) == 1
    b_24b.avail_cash += 50000.0
    buf_24b = io.StringIO()
    with redirect_stdout(buf_24b):
        m_24b.account_callback(c_24b, MockObj(m_strAccountID="18890995", m_dAvailable=55000.0))
    assert len(b_24b.orders) == 2 and b_24b.orders[1]["code"] == "000158.SZ"
    assert "[SWAP_MS] 资金变化到达@09:30:00.250" in buf_24b.getvalue()
    # Part C: DRY_RUN=True & BUY_MODE=NONE callbacks emit ZERO spam
    b_24dry = MockBroker(avail_cash=100000.0)
    m_24dry, c_24dry, _ = load_executor(b_24dry, {"DRY_RUN": True, "TRADE_DATE": "2026-12-02", "BUY_MODE": "NONE"})
    buf_24dry = io.StringIO()
    with redirect_stdout(buf_24dry):
        m_24dry.deal_callback(c_24dry, MockObj(m_nOffsetFlag=49, m_nVolume=1000))
        m_24dry.account_callback(c_24dry, MockObj(m_strAccountID="18890995", m_dAvailable=200000.0))
    assert buf_24dry.getvalue() == ""
    record("V24_01", "V2.4-Callbacks", "deal_callback & account_callback trigger millisecond buy without on_timer, emit [SWAP_MS], & stay silent when idle")

    # V24_02: Re-entrancy lock (in_dispatch) blocks nested on_timer / deal_callback / account_callback inside passorder & resets on exception
    b_re = MockBroker(avail_cash=100000.0, freeze_buy_cash=True)
    b_re.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_re, c_re, _ = load_executor(b_re, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_OPEN_PRE_BURY": False,
    })
    orig_po_re = b_re.passorder
    nested_called = [0]
    def passorder_reentrant(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx):
        nested_called[0] += 1
        if nested_called[0] == 1:
            m_re.on_timer(cx)
            m_re.deal_callback(cx, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=1000, m_dTradeAmount=10000.0))
            m_re.account_callback(cx, MockObj(m_strAccountID="18890995", m_dAvailable=150000.0))
        return orig_po_re(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx)
    m_re.passorder = passorder_reentrant
    tick_at(m_re, c_re, 2026, 12, 2, 9, 30, 0)
    assert len(b_re.orders) == 1 and nested_called[0] == 1 and (not m_re._G_STATE["in_dispatch"])
    record("V24_02", "V2.4-ReentrantLock", "st['in_dispatch'] blocks nested on_timer/deal_callback/account_callback from double-buying & unlocks cleanly")

    # V24_03: BUY_SWAP_INCREMENTAL=True 3-tranche rolling swap (+100k -> buy, +80k -> buy, +70k clear -> final sweep)
    b_inc = MockBroker(avail_cash=5000.0, freeze_buy_cash=True, enforce_star200=True, enforce_cage=True)
    b_inc.set_position("000525.SZ", 25000, 25000)
    b_inc.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_inc.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_inc, c_inc, _ = load_executor(b_inc, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_inc, c_inc, 2026, 12, 2, 9, 26, 0)
    assert len(b_inc.orders) == 1 and b_inc.orders[0]["side"] == "SELL"  # Only sell pre-buried at 09:26!
    # Tranche 1: 10,000 shares @ 10.00 (+100k, 15k shares left)
    b_inc.fill_order(b_inc.orders[0]["oid"], 10.00, partial_shares=10000)
    MockDateTime.set(2026, 12, 2, 9, 30, 0, 100000)
    with redirect_stdout(io.StringIO()):
        m_inc.deal_callback(c_inc, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=10000, m_dTradeAmount=100000.0))
    assert len(b_inc.orders) == 2 and b_inc.orders[1]["code"] == "688592.SH" and b_inc.orders[1]["shares"] == 5100
    # Batch 1 fills @ 20.00 -> unlocks next batch (within same second via fast path!)
    b_inc.fill_order(b_inc.orders[1]["oid"], 20.00)
    # Tranche 2: 8,000 shares @ 10.00 (+80k, 7k shares left) while 688592 rose to ask1=20.40 (+2.0% <= +3.5%)
    b_inc.set_tick("688592.SH", 20.40, open_px=20.00, ask1=20.40, prev_close=20.00)
    b_inc.fill_order(b_inc.orders[0]["oid"], 10.00, partial_shares=8000)
    MockDateTime.set(2026, 12, 2, 9, 30, 0, 500000)
    with redirect_stdout(io.StringIO()):
        m_inc.deal_callback(c_inc, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=8000, m_dTradeAmount=80000.0))
    assert len(b_inc.orders) == 3 and b_inc.orders[2]["code"] == "688592.SH" and b_inc.orders[2]["shares"] == 3900
    b_inc.fill_order(b_inc.orders[2]["oid"], 20.40)
    # Tranche 3: final 7,000 shares @ 10.00 (+70k, old pos now 0!) -> final sweep buys remaining!
    b_inc.set_tick("688592.SH", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)
    b_inc.fill_order(b_inc.orders[0]["oid"], 10.00, partial_shares=7000)
    MockDateTime.set(2026, 12, 2, 9, 30, 2, 0)
    with redirect_stdout(io.StringIO()):
        m_inc.deal_callback(c_inc, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=7000, m_dTradeAmount=70000.0))
    assert len(b_inc.orders) == 4 and b_inc.orders[3]["code"] == "688592.SH" and b_inc.orders[3]["shares"] >= 3300
    b_inc.fill_order(b_inc.orders[3]["oid"], 20.50)
    tick_at(m_inc, c_inc, 2026, 12, 2, 9, 30, 5)
    assert m_inc._G_STATE["buy_single"]["done"] and m_inc._G_STATE["buy_single"]["swap_batch_cnt"] == 3
    record("V24_03", "V2.4-IncrementalSwap3Wave", "BUY_SWAP_INCREMENTAL=True executes 3-tranche rolling swap (+100k/+80k/+70k) cleanly at updated prices")

    # V24_04: Same-stock overlap (BUY_CODE == SELL_CODE) strictly blocks incremental swap even after partial sell returns 100k!
    b_ov = MockBroker(avail_cash=5000.0, freeze_buy_cash=True)
    b_ov.set_position("000525.SZ", 20000, 20000)
    b_ov.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, ask1=10.01, prev_close=10.00)
    m_ov, c_ov, _ = load_executor(b_ov, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000525.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00, "BUY_SWAP_INCREMENTAL": True,
    })
    tick_at(m_ov, c_ov, 2026, 12, 2, 9, 26, 0)
    b_ov.fill_order(b_ov.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k cash, 10k shares still held!
    out_ov = tick_at(m_ov, c_ov, 2026, 12, 2, 9, 30, 0)
    assert len(b_ov.orders) == 1 and "同股重叠硬禁令" in out_ov  # Strictly blocked!
    b_ov.fill_order(b_ov.orders[0]["oid"], 10.00, partial_shares=10000)  # Remaining 10k cleared -> 0!
    tick_at(m_ov, c_ov, 2026, 12, 2, 9, 30, 1)
    assert len(b_ov.orders) == 2 and b_ov.orders[1]["side"] == "BUY" and b_ov.orders[1]["c6"] == "000525"
    record("V24_04", "V2.4-SameStockOverlapBan", "Same-stock overlap blocks incremental swap until old position hits 0 & settles")

    # V24_05: Rolling swap price discipline (OPEN_DIRECT >+3.5% stops, BREAKOUT <trigger stops), BUY_FIXED_SHARES cap, min_slice gate, 8-batch cap
    # 5a: OPEN_DIRECT > +3.5% stops adding; BREAKOUT < trigger stops adding
    b_p1 = MockBroker(avail_cash=5000.0, freeze_buy_cash=True)
    b_p1.set_position("000525.SZ", 20000, 20000)
    b_p1.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_p1.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_p1, c_p1, _ = load_executor(b_p1, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_OPEN_MAX_CHASE_PCT": 3.5,
    })
    tick_at(m_p1, c_p1, 2026, 12, 2, 9, 26, 0)
    b_p1.fill_order(b_p1.orders[0]["oid"], 10.00, partial_shares=10000)
    tick_at(m_p1, c_p1, 2026, 12, 2, 9, 30, 0)
    assert len(b_p1.orders) == 2
    b_p1.fill_order(b_p1.orders[1]["oid"], 20.00)
    b_p1.fill_order(b_p1.orders[0]["oid"], 10.00, partial_shares=10000)
    # 000158 spikes to 20.80 (+4.0% > +3.5%): rolling swap MUST NOT place batch 2 or pullback limit!
    b_p1.set_tick("000158.SZ", 20.80, open_px=20.00, ask1=20.80, prev_close=20.00)
    out_p1 = tick_at(m_p1, c_p1, 2026, 12, 2, 9, 30, 3)
    assert len(b_p1.orders) == 2 and "停止追加买入" in out_p1

    # 5b: BREAKOUT rolling stops adding when last_px falls below BUY_TRIGGER_PX
    b_p2 = MockBroker(avail_cash=5000.0, freeze_buy_cash=True)
    b_p2.set_position("000525.SZ", 20000, 20000)
    b_p2.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_p2.set_tick("002197.SZ", 10.10, open_px=9.80, ask1=10.10, prev_close=9.80)
    m_p2, c_p2, _ = load_executor(b_p2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "002197.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78,
    })
    tick_at(m_p2, c_p2, 2026, 12, 2, 9, 26, 0)
    b_p2.fill_order(b_p2.orders[0]["oid"], 10.00, partial_shares=10000)
    tick_at(m_p2, c_p2, 2026, 12, 2, 9, 30, 0)
    assert len(b_p2.orders) == 2
    b_p2.fill_order(b_p2.orders[1]["oid"], 10.10)
    b_p2.fill_order(b_p2.orders[0]["oid"], 10.00, partial_shares=5000)
    b_p2.set_tick("002197.SZ", 9.95, open_px=9.80, ask1=9.96, prev_close=9.80)  # Below trigger 10.00!
    tick_at(m_p2, c_p2, 2026, 12, 2, 9, 30, 3)
    assert len(b_p2.orders) == 2  # Stopped adding below trigger!

    # 5c: BUY_FIXED_SHARES=3000 stops immediately once 3000 shares filled + min_slice_cash 8k < 10k holds + 8-batch cap
    b_p3 = MockBroker(avail_cash=0.0, freeze_buy_cash=True)
    b_p3.set_position("000525.SZ", 10000, 10000)
    b_p3.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_p3.set_tick("000158.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    m_p3, c_p3, _ = load_executor(b_p3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00, "BUY_FIXED_SHARES": 3000,
    })
    tick_at(m_p3, c_p3, 2026, 12, 2, 9, 26, 0)
    b_p3.fill_order(b_p3.orders[0]["oid"], 10.00, partial_shares=800)  # +8k < 10k min_slice!
    tick_at(m_p3, c_p3, 2026, 12, 2, 9, 30, 0)
    assert len(b_p3.orders) == 1  # Blocked by 10k min_slice!
    b_p3.fill_order(b_p3.orders[0]["oid"], 10.00, partial_shares=1200)  # Total +20k >= 10k!
    tick_at(m_p3, c_p3, 2026, 12, 2, 9, 30, 1)
    assert len(b_p3.orders) == 2 and b_p3.orders[1]["shares"] == 1900
    b_p3.fill_order(b_p3.orders[1]["oid"], 10.00)  # +1900 shares, avail=1000
    b_p3.fill_order(b_p3.orders[0]["oid"], 10.00, partial_shares=4000)  # +40k -> avail=41k
    tick_at(m_p3, c_p3, 2026, 12, 2, 9, 30, 3)
    assert len(b_p3.orders) == 3 and b_p3.orders[2]["shares"] == 1100  # Capped at remaining 1100 (total 3000)!
    b_p3.fill_order(b_p3.orders[2]["oid"], 10.00)
    b_p3.fill_order(b_p3.orders[0]["oid"], 10.00, partial_shares=4000)  # +40k more sold!
    tick_at(m_p3, c_p3, 2026, 12, 2, 9, 30, 6)
    assert m_p3._G_STATE["buy_single"]["done"] and len(b_p3.orders) == 3  # NO 4th buy!
    # 5d: 8-batch hard cap
    b_cap = MockBroker(avail_cash=0.0, freeze_buy_cash=True)
    b_cap.set_position("000525.SZ", 20000, 20000)
    b_cap.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_cap.set_tick("000158.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    m_cap, c_cap, _ = load_executor(b_cap, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    tick_at(m_cap, c_cap, 2026, 12, 2, 9, 26, 0)
    for bi in range(10):
        b_cap.fill_order(b_cap.orders[0]["oid"], 10.00, partial_shares=1500)
        tick_at(m_cap, c_cap, 2026, 12, 2, 9, 30, bi)
        if len(b_cap.orders) > bi + 1:
            b_cap.fill_order(b_cap.orders[-1]["oid"], 10.00)
    tick_at(m_cap, c_cap, 2026, 12, 2, 9, 30, 11)
    assert m_cap._G_STATE["buy_single"]["swap_batch_cnt"] == 8 and m_cap._G_STATE["buy_single"]["done"] and len(b_cap.orders) == 9
    record("V24_05", "V2.4-PriceBudgetCaps", "Rolling swap respects >+3.5% cap, <trigger block, 10k min_slice, BUY_FIXED_SHARES & 8-batch limit")

    # V24_06: BUY_SWAP_INCREMENTAL=False strictly waits for 100% old pos clear before buying
    b_leg = MockBroker(avail_cash=5000.0, freeze_buy_cash=True)
    b_leg.set_position("000525.SZ", 20000, 20000)
    b_leg.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_leg.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_leg, c_leg, _ = load_executor(b_leg, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_SWAP_INCREMENTAL": False,
    })
    tick_at(m_leg, c_leg, 2026, 12, 2, 9, 26, 0)
    b_leg.fill_order(b_leg.orders[0]["oid"], 10.00, partial_shares=10000)
    tick_at(m_leg, c_leg, 2026, 12, 2, 9, 30, 0)
    b_leg.fill_order(b_leg.orders[0]["oid"], 10.00, partial_shares=8000)
    tick_at(m_leg, c_leg, 2026, 12, 2, 9, 30, 2)
    assert len(b_leg.orders) == 1  # Still blocked with 180k cash waiting on last 2k shares!
    b_leg.fill_order(b_leg.orders[0]["oid"], 10.00, partial_shares=2000)
    tick_at(m_leg, c_leg, 2026, 12, 2, 9, 30, 3)
    assert len(b_leg.orders) == 2 and b_leg.orders[1]["code"] == "688592.SH" and b_leg.orders[1]["shares"] >= 9900
    record("V24_06", "V2.4-LegacySwapFalse", "BUY_SWAP_INCREMENTAL=False strictly waits for 100% old pos clear before single-shot buy")

    # V24_07: BREAKOUT 3s anti-gap-through single chase (partial fill 55 -> cancel -> thaw -> chase remaining once; blocks <trigger/ZT/disabled)
    # 7a: Partial fill 400/9700 -> ask1 gaps above sent_limit_px at 3s -> cancels, thaws, chases remaining ONCE
    b_bk = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_bk.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_bk, c_bk, _ = load_executor(b_bk, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_bk, c_bk, 2026, 12, 2, 10, 0, 0)
    assert len(b_bk.orders) == 1 and b_bk.orders[0]["limit_px"] == 10.23 and b_bk.orders[0]["shares"] == 9700
    b_bk.fill_order(b_bk.orders[0]["oid"], 10.23, partial_shares=400)  # status=55
    b_bk.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_bk, c_bk, 2026, 12, 2, 10, 0, 2)  # < 3s -> must NOT chase yet!
    assert len(b_bk.orders) == 1 and b_bk.orders[0]["status"] == 55
    tick_at(m_bk, c_bk, 2026, 12, 2, 10, 0, 3)  # >= 3s -> cancels & enters chase_pending!
    assert b_bk.orders[0]["status"] == 53 and m_bk._G_STATE["buy_single"]["chase_used"]
    tick_at(m_bk, c_bk, 2026, 12, 2, 10, 0, 4)  # Thawed -> chases remaining shares at 10.45+2% cage!
    assert len(b_bk.orders) == 2 and b_bk.orders[1]["limit_px"] == 10.64 and b_bk.orders[1]["shares"] >= 8800
    assert (400 * 10.23 + b_bk.orders[1]["shares"] * b_bk.orders[1]["limit_px"]) <= 99500.0
    # Gap up AGAIN 3s later -> NEVER chases a 2nd time!
    b_bk.set_tick("000158.SZ", 10.70, open_px=9.80, ask1=10.70, prev_close=9.80)
    tick_at(m_bk, c_bk, 2026, 12, 2, 10, 0, 8)
    assert len(b_bk.orders) == 2

    # 7b: Safety blocks: lastPrice < BUY_TRIGGER_PX, sealed ZT, and BUY_BREAKOUT_CHASE_ONCE=False never chase!
    for label_bk, ov_bk, tick_3s in (
        ("below_trig", {"BUY_BREAKOUT_CHASE_ONCE": True}, {"last": 9.95, "ask1": 10.45, "askVol": 100, "bid1": 9.95}),
        ("sealed_zt", {"BUY_BREAKOUT_CHASE_ONCE": True}, {"last": 10.78, "ask1": 0.0, "askVol": 0, "bid1": 10.78}),
        ("disabled", {"BUY_BREAKOUT_CHASE_ONCE": False}, {"last": 10.45, "ask1": 10.45, "askVol": 100, "bid1": 10.44}),
    ):
        bx_bk = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
        bx_bk.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
        cfg_bk = {
            "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
            "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
            "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78,
        }
        cfg_bk.update(ov_bk)
        mx_bk, cx_bk, _ = load_executor(bx_bk, cfg_bk)
        tick_at(mx_bk, cx_bk, 2026, 12, 2, 10, 0, 0)
        bx_bk.set_tick("000158.SZ", tick_3s["last"], open_px=9.80, bid1=tick_3s["bid1"], ask1=tick_3s["ask1"], ask1_vol=tick_3s["askVol"], prev_close=9.80)
        tick_at(mx_bk, cx_bk, 2026, 12, 2, 10, 0, 4)
        tick_at(mx_bk, cx_bk, 2026, 12, 2, 10, 0, 5)
        assert len(bx_bk.orders) == 1 and bx_bk.orders[0]["status"] == 50, "Unexpected chase on " + label_bk
    record("V24_07", "V2.4-BreakoutChaseOnce", "BREAKOUT 3s anti-gap chases ONCE with partial-fill deduction & blocks <trigger/sealed-ZT/disabled")

    # V24_08: BUY_BASKET_MAX_CHASE_PCT=3.0 default + repo default locks + 09:26 +1.5% pre-bury + 09:30:03 Insurance B +3.0% chase
    b_def2 = MockBroker(avail_cash=300000.0, freeze_buy_cash=True, enforce_cage=True)
    m_def2, _, _ = load_executor(b_def2, {})
    assert m_def2.DRY_RUN is True and m_def2.BUY_MAX_CASH == 0.0 and m_def2.BUY_FIXED_SHARES == 0
    assert m_def2.SELL_CODE == "" and m_def2.BUY_MODE == "NONE"
    assert m_def2.BUY_BASKET_MAX_CHASE_PCT == 3.0 and m_def2.BUY_SWAP_INCREMENTAL is True
    assert m_def2.BUY_SWAP_MIN_SLICE_CASH == 10000.0 and m_def2.BUY_BREAKOUT_CHASE_ONCE is True

    b_def2.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_def2.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_bk3, c_bk3, _ = load_executor(b_def2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_bk3, c_bk3, 2026, 12, 2, 9, 26, 0)
    assert len(b_def2.orders) == 2 and b_def2.orders[0]["limit_px"] == 20.30 and b_def2.orders[1]["limit_px"] == 30.45  # +1.5% pre-bury!
    b_def2.set_tick("300085.SZ", 20.50, open_px=20.00, ask1=20.50, prev_close=20.00)  # +2.5% (>+1.5% and <=+3.0%)!
    tick_at(m_bk3, c_bk3, 2026, 12, 2, 9, 30, 3)
    assert b_def2.orders[0]["status"] == 54 and b_def2.orders[1]["status"] == 50  # Only 300085 canceled for Insurance B!
    tick_at(m_bk3, c_bk3, 2026, 12, 2, 9, 30, 4)
    assert len(b_def2.orders) == 3 and b_def2.orders[2]["code"] == "300085.SZ" and b_def2.orders[2]["limit_px"] == 20.60  # Capped at +3.0% (20.60)!
    record("V24_08", "V2.4-Basket3Pct+Defaults", "Repo default locks safe; BUY_BASKET_MAX_CHASE_PCT=3.0 enables +1.5% pre-bury & +3.0% Insurance B")

    # V24_09: Clock drift 2.84s stays silent while 5.5s alerts cleanly
    b_cd = MockBroker(avail_cash=100000.0)
    b_cd.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_cd, c_cd, _ = load_executor(b_cd, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00, "BUY_OPEN_PRE_BURY": False,
    })
    b_cd.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 30, 0).timestamp() + 2.84) * 1000)
    out_284 = tick_at(m_cd, c_cd, 2026, 12, 2, 9, 30, 0)
    assert "[CLOCK DRIFT WARNING]" not in out_284
    b_cd.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 31, 5).timestamp() + 5.50) * 1000)
    out_550 = tick_at(m_cd, c_cd, 2026, 12, 2, 9, 31, 5)
    assert "[CLOCK DRIFT WARNING]" in out_550 and ">5.0秒" in out_550
    record("V24_09", "V2.4-Clock5sThreshold", "L1 2.84s snapshot delta stays silent while 5.50s clock drift triggers warning")

    # V24_10: v2.4 Config guards + DRY_RUN BREAKOUT chase log + Rolling basket + BUY_CASH_RATIO=0.50 conservation
    for bad_ov_24 in (
        {"BUY_SWAP_INCREMENTAL": "True"},
        {"BUY_BREAKOUT_CHASE_ONCE": 1},
        {"BUY_SWAP_MIN_SLICE_CASH": -500.0},
    ):
        bx_24 = MockBroker(avail_cash=100000.0)
        mx_24, _, ox_24 = load_executor(bx_24, bad_ov_24)
        assert mx_24._G_STATE["config_blocked"] and "HARD BLOCK" in ox_24

    # DRY_RUN BREAKOUT 3s chase parity
    b_dbk = MockBroker(avail_cash=100000.0)
    b_dbk.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_dbk, c_dbk, _ = load_executor(b_dbk, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_dbk, c_dbk, 2026, 12, 2, 10, 0, 0)
    b_dbk.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    out_dbk = tick_at(m_dbk, c_dbk, 2026, 12, 2, 10, 0, 3)
    assert "触发突破穿价单次补追" in out_dbk and len(b_dbk.orders) == 0

    # Rolling BASKET + BUY_CASH_RATIO=0.50 conservation
    b_rb = MockBroker(avail_cash=0.0, freeze_buy_cash=True)
    b_rb.set_position("000525.SZ", 20000, 20000)
    b_rb.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_rb.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_rb.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_rb, c_rb, _ = load_executor(b_rb, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 0.50,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_rb, c_rb, 2026, 12, 2, 9, 26, 0)
    b_rb.fill_order(b_rb.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k -> 50% = 50k -> 25k/leg
    tick_at(m_rb, c_rb, 2026, 12, 2, 9, 30, 0)
    assert len(b_rb.orders) == 3
    for o in b_rb.orders[1:]:
        b_rb.fill_order(o["oid"], o["limit_px"])
    b_rb.fill_order(b_rb.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k -> total 200k -> 50% = 100k!
    tick_at(m_rb, c_rb, 2026, 12, 2, 9, 30, 3)
    assert len(b_rb.orders) == 5
    for o in b_rb.orders[3:]:
        b_rb.fill_order(o["oid"], o["limit_px"])
    tot_bought_rb = sum(o["shares"] * o["fill_px"] for o in b_rb.orders[1:])
    assert 90000.0 <= tot_bought_rb <= 100500.0  # Strict 50% position ratio preserved!
    record("V24_10", "V2.4-Config+Dry+BasketHalf", "v2.4 config guards, DRY_RUN breakout chase log & rolling basket 50% ratio conservation PASS")

    # V24_11: Combined Incremental Swap + BREAKOUT Batch-2 3s anti-gap chase (with Batch-1 base deduction) + Batch-2 57 thaw
    b_cmb = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_cmb.set_position("000525.SZ", 20000, 20000)
    b_cmb.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_cmb.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_cmb, c_cmb, _ = load_executor(b_cmb, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_cmb, c_cmb, 2026, 12, 2, 9, 26, 0)
    b_cmb.fill_order(b_cmb.orders[0]["oid"], 10.00, partial_shares=2000)  # Batch 1: +20k
    tick_at(m_cmb, c_cmb, 2026, 12, 2, 9, 30, 0)
    assert len(b_cmb.orders) == 2 and b_cmb.orders[1]["shares"] == 1900
    b_cmb.fill_order(b_cmb.orders[1]["oid"], 10.05)  # Batch 1 fills 1900sh (~19095)
    b_cmb.fill_order(b_cmb.orders[0]["oid"], 10.00, partial_shares=4000)  # Tranche 2: +40k
    tick_at(m_cmb, c_cmb, 2026, 12, 2, 9, 30, 1)  # Batch 2 sent (~3900sh @ 10.23)
    assert len(b_cmb.orders) == 3 and b_cmb.orders[2]["shares"] == 3900
    b_cmb.fill_order(b_cmb.orders[2]["oid"], 10.23, partial_shares=1000)  # Batch 2 partial 1000/3900
    b_cmb.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_cmb, c_cmb, 2026, 12, 2, 9, 30, 4)  # 3s later -> Batch 2 cancels 2900 & chases!
    assert b_cmb.orders[2]["status"] == 53
    tick_at(m_cmb, c_cmb, 2026, 12, 2, 9, 30, 5)  # Must chase remaining ~2800sh (NOT falsely conclude Batch 2 filled via Batch 1's 1900sh!)
    assert len(b_cmb.orders) == 4 and b_cmb.orders[3]["limit_px"] == 10.64 and b_cmb.orders[3]["shares"] >= 2700
    b_cmb.fill_order(b_cmb.orders[3]["oid"], 10.45)
    b_cmb.fill_order(b_cmb.orders[0]["oid"], 10.00, partial_shares=14000)  # Final 140k clears 000525 -> 0
    tick_at(m_cmb, c_cmb, 2026, 12, 2, 9, 30, 7)
    assert len(b_cmb.orders) == 5 and b_cmb.orders[4]["shares"] >= 13000
    record("V24_11", "V2.4-IncSwap+BreakoutChase", "Incremental swap Batch-2 BREAKOUT 3s chase deducts Batch-1 base cleanly & completes Batch-3 sweep")

    # =========================================================================
    # V2.4 Round-20 Independent Adversarial Audit Regression Tests (V24_12 - V24_17)
    # =========================================================================

    # V24_12: Callbacks (pre-init, multi-account, yesterday tradeDate, deep-copied ContextInfo, m_dBalance guard, cash race)
    b_cb = MockBroker(avail_cash=5000.0, freeze_buy_cash=True, enforce_cage=True)
    b_cb.set_position("000525.SZ", 10000, 10000)
    b_cb.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_cb.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    import copy as _copy
    MockDateTime.set(2026, 12, 2, 9, 30, 0)
    mod_cb = types.ModuleType("v23_cb_test")
    mod_cb.__dict__["get_trade_detail_data"] = b_cb.get_trade_detail_data
    mod_cb.__dict__["passorder"] = b_cb.passorder
    mod_cb.__dict__["cancel"] = b_cb.cancel
    exec(compile(V23_RAW_BYTES, V23_PATH, "exec"), mod_cb.__dict__)
    mod_cb.__dict__["datetime"] = MockDateTime
    for k_cb, v_cb in {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
    }.items():
        setattr(mod_cb, k_cb, v_cb)
    ctx_cb = MockContextInfo(b_cb)
    with redirect_stdout(io.StringIO()):
        # Pre-init callbacks must be blocked cleanly!
        mod_cb.deal_callback(ctx_cb, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=1000, m_dTradeAmount=10000.0))
        mod_cb.account_callback(ctx_cb, MockObj(m_strAccountID="18890995", m_dAvailable=100000.0))
        mod_cb.on_timer(ctx_cb)
    assert len(b_cb.orders) == 0
    with redirect_stdout(io.StringIO()):
        mod_cb.init(ctx_cb)
    tick_at(mod_cb, ctx_cb, 2026, 12, 2, 9, 26, 0)
    b_cb.fill_order(b_cb.orders[0]["oid"], 10.00, partial_shares=5000)  # +50k -> avail=55k
    ctx_copy = _copy.copy(ctx_cb)  # Different id(ctx_copy) != id(ctx_cb)!
    MockDateTime.set(2026, 12, 2, 9, 30, 0, 200000)
    with redirect_stdout(io.StringIO()):
        # Wrong account & yesterday tradeDate ignored cleanly
        mod_cb.deal_callback(ctx_copy, MockObj(m_strAccountID="99999999", m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=5000))
        mod_cb.deal_callback(ctx_copy, MockObj(m_strAccountID="18890995", m_strTradeDate="20261201", m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=5000))
        # m_dBalance-only account_callback does NOT falsely set last_avail_cash=999999
        mod_cb.account_callback(ctx_copy, MockObj(m_strAccountID="18890995", m_dBalance=999999.0))
    assert len(b_cb.orders) == 2  # m_dBalance=999999 was ignored, queried real avail=55k -> bought Batch 1 without using 999999!
    assert b_cb.orders[1]["shares"] <= 2700  # Used real 55k, NOT fake 999999!
    b_cb2 = MockBroker(avail_cash=5000.0, freeze_buy_cash=True, enforce_cage=True)
    b_cb2.set_position("000525.SZ", 10000, 10000)
    b_cb2.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_cb2.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_cb2, c_cb2, _ = load_executor(b_cb2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
    })
    tick_at(m_cb2, c_cb2, 2026, 12, 2, 9, 26, 0)
    b_cb2.fill_order(b_cb2.orders[0]["oid"], 10.00, partial_shares=5000)
    c_cb2_copy = _copy.copy(c_cb2)
    MockDateTime.set(2026, 12, 2, 9, 30, 0, 200000)
    with redirect_stdout(io.StringIO()):
        # Wrong account / yesterday deal ignored
        m_cb2.deal_callback(c_cb2_copy, MockObj(m_strAccountID="88888888", m_nOffsetFlag=49, m_nVolume=5000))
        m_cb2.deal_callback(c_cb2_copy, MockObj(m_strAccountID="18890995", m_strTradeDate="2026-12-01", m_nOffsetFlag=49, m_nVolume=5000))
        assert len(b_cb2.orders) == 1
        # Valid deal_callback with deep-copied ContextInfo hits same state & buys Batch 1 once
        m_cb2.deal_callback(c_cb2_copy, MockObj(m_strAccountID="18890995", m_strTradeDate="20261202", m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=5000, m_dTradeAmount=50000.0))
    assert len(b_cb2.orders) == 2 and m_cb2._CTX_STATES[id(c_cb2)]["buy_single"]["sent"]
    tick_at(m_cb2, c_cb2, 2026, 12, 2, 9, 30, 1)  # Original ctx shares same state -> zero double buy!
    assert len(b_cb2.orders) == 2
    record("V24_12", "V2.4-Audit-CallbacksAndInit", "Pre-init guard, deal_callback account/date filters, m_dBalance safety & deep-copy ContextInfo isolation PASS")

    # V24_13: 50k initial cash + 180k old stock mix + cancel_hhmm=1030 hard stop on post-timeout rolling tranches
    b_mix = MockBroker(avail_cash=50000.0, freeze_buy_cash=True, enforce_cage=True)
    b_mix.set_position("000525.SZ", 18000, 18000)
    b_mix.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_mix.set_tick("000158.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_mix, c_mix, _ = load_executor(b_mix, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 22.00,
    })
    tick_at(m_mix, c_mix, 2026, 12, 2, 9, 26, 0)
    assert len(b_mix.orders) == 1  # 50k initial cash does NOT pre-bury at 09:26!
    tick_at(m_mix, c_mix, 2026, 12, 2, 9, 30, 0)
    assert len(b_mix.orders) == 1  # 50k initial cash does NOT fire before first sell!
    b_mix.fill_order(b_mix.orders[0]["oid"], 10.00, partial_shares=800)  # +8k < 10k min_slice -> still holds!
    tick_at(m_mix, c_mix, 2026, 12, 2, 9, 30, 1)
    assert len(b_mix.orders) == 1
    b_mix.fill_order(b_mix.orders[0]["oid"], 10.00, partial_shares=9200)  # +92k -> total +100k proceeds, avail=150k!
    tick_at(m_mix, c_mix, 2026, 12, 2, 9, 30, 2)
    assert len(b_mix.orders) == 2 and b_mix.orders[1]["shares"] >= 7000  # Uses 50k initial + 100k proceeds (~150k)!
    b_mix.fill_order(b_mix.orders[1]["oid"], 20.00)
    # Wait past cancel_hhmm=1030 -> subsequent sell at 10:31 MUST NEVER trigger Batch 2!
    tick_at(m_mix, c_mix, 2026, 12, 2, 10, 30, 0)
    assert m_mix._G_STATE["buy_single"]["canceled"]
    b_mix.fill_order(b_mix.orders[0]["oid"], 10.00, partial_shares=8000)
    MockDateTime.set(2026, 12, 2, 10, 31, 0, 100000)
    with redirect_stdout(io.StringIO()):
        m_mix.deal_callback(c_mix, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=8000, m_dTradeAmount=80000.0))
    tick_at(m_mix, c_mix, 2026, 12, 2, 10, 31, 5)
    assert len(b_mix.orders) == 2
    record("V24_13", "V2.4-Audit-InitCashMix+Timeout", "50k init cash + 180k old stock holds until >=10k sell & cancel_hhmm=1030 blocks post-timeout waves")

    # V24_14: Mid-day crash/restart recovery across 4 incremental swap states
    # 14a: Batch 1 (100k) filled + old stock 130k left (active 55 sell) -> restart -> sells 130k & buys remaining up to BUY_MAX_CASH=160k
    b_r1 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_r1.set_position("000525.SZ", 23000, 23000)
    b_r1.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_r1.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_r1_pre, c_r1_pre, _ = load_executor(b_r1, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_MAX_CASH": 160000.0,
    })
    tick_at(m_r1_pre, c_r1_pre, 2026, 12, 2, 9, 26, 0)
    b_r1.fill_order(b_r1.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k, 13k shares (130k) remain
    tick_at(m_r1_pre, c_r1_pre, 2026, 12, 2, 9, 30, 0)
    b_r1.fill_order(b_r1.orders[1]["oid"], 20.00)  # Batch 1 filled 4800sh = 96,000
    # Crash & restart at 09:35!
    m_r1, c_r1, _ = load_executor(b_r1, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_MAX_CASH": 160000.0,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    tick_at(m_r1, c_r1, 2026, 12, 2, 9, 35, 1)
    assert m_r1._G_STATE["buy_single"]["swap_filled_shares"] == 4800 and m_r1._G_STATE["buy_single"]["swap_in_progress"]
    b_r1.fill_order(b_r1.orders[0]["oid"], 10.00, partial_shares=13000)  # Remaining 130k sold -> 0!
    tick_at(m_r1, c_r1, 2026, 12, 2, 9, 35, 2)
    assert len(b_r1.orders) == 3 and b_r1.orders[2]["shares"] == 3100  # Capped at remaining 64k <= BUY_MAX_CASH=160k!
    b_r1.fill_order(b_r1.orders[2]["oid"], 20.00)
    tick_at(m_r1, c_r1, 2026, 12, 2, 9, 35, 5)
    assert m_r1._G_STATE["buy_single"]["done"] and (b_r1.orders[1]["fill_amt"] + b_r1.orders[2]["fill_amt"]) <= 160000.0

    # 14b: Batch 1 (100k) filled + Batch 2 BREAKOUT (40k) live partial 55 (1000/3900) -> crash/restart -> 3s chase chases exact 2900 (NOT fooled by Batch 1!)
    b_r2 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_r2.set_position("000525.SZ", 23000, 23000)
    b_r2.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_r2.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_r2_pre, c_r2_pre, _ = load_executor(b_r2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_r2_pre, c_r2_pre, 2026, 12, 2, 9, 26, 0)
    b_r2.fill_order(b_r2.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k
    tick_at(m_r2_pre, c_r2_pre, 2026, 12, 2, 9, 30, 0)
    b_r2.fill_order(b_r2.orders[1]["oid"], 10.05)  # Batch 1 filled 9700sh
    b_r2.fill_order(b_r2.orders[0]["oid"], 10.00, partial_shares=4000)  # +40k
    tick_at(m_r2_pre, c_r2_pre, 2026, 12, 2, 9, 30, 1)  # Batch 2 sent (~4100sh)
    b_r2.fill_order(b_r2.orders[2]["oid"], 10.23, partial_shares=1000)  # Batch 2 partial 55
    # Crash & restart while Batch 2 is live 55!
    m_r2, c_r2, _ = load_executor(b_r2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    }, init_dt=(2026, 12, 2, 9, 31, 0))
    tick_at(m_r2, c_r2, 2026, 12, 2, 9, 31, 1)  # Adopts live Batch 2 with Batch 1 base = 9700
    assert m_r2._G_STATE["buy_single"]["swap_batch_filled_base"] == 9700
    b_r2.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_r2, c_r2, 2026, 12, 2, 9, 31, 5)  # >= 3s -> cancels Batch 2!
    assert b_r2.orders[2]["status"] == 53
    tick_at(m_r2, c_r2, 2026, 12, 2, 9, 31, 6)  # Chases exact remaining ~2900 shares!
    assert len(b_r2.orders) == 4 and 2500 <= b_r2.orders[3]["shares"] <= 3200

    # 14c: Batch 1 (100k) filled + remaining 130k cleared right before crash -> restart (tot_old=0, avail=130k) sweeps 130k!
    b_r3 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_r3.set_position("000525.SZ", 23000, 23000)
    b_r3.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_r3.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_r3_pre, c_r3_pre, _ = load_executor(b_r3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_r3_pre, c_r3_pre, 2026, 12, 2, 9, 26, 0)
    b_r3.fill_order(b_r3.orders[0]["oid"], 10.00, partial_shares=10000)
    tick_at(m_r3_pre, c_r3_pre, 2026, 12, 2, 9, 30, 0)
    b_r3.fill_order(b_r3.orders[1]["oid"], 20.00)
    b_r3.fill_order(b_r3.orders[0]["oid"], 10.00, partial_shares=13000)  # Old pos now 0 before crash!
    m_r3, c_r3, _ = load_executor(b_r3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    tick_at(m_r3, c_r3, 2026, 12, 2, 9, 35, 1)  # Frame 1 of 2 zero-pos disconnect guard
    tick_at(m_r3, c_r3, 2026, 12, 2, 9, 35, 2)  # Frame 2 confirms tot_old==0 & sweeps 130k cleanly!
    assert len(b_r3.orders) == 3 and b_r3.orders[2]["shares"] >= 6200

    # 14d: Old stock sold 100k BEFORE Batch 1 placed -> crash/restart -> init deducts prior_sold_amt & triggers Batch 1!
    b_r4 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_r4.set_position("000525.SZ", 23000, 23000)
    b_r4.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_r4.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_r4_pre, c_r4_pre, _ = load_executor(b_r4, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_r4_pre, c_r4_pre, 2026, 12, 2, 9, 26, 0)
    b_r4.fill_order(b_r4.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k before Batch 1!
    m_r4, c_r4, _ = load_executor(b_r4, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    }, init_dt=(2026, 12, 2, 9, 31, 0))
    tick_at(m_r4, c_r4, 2026, 12, 2, 9, 31, 1)
    assert len(b_r4.orders) == 2 and b_r4.orders[1]["shares"] >= 4800
    record("V24_14", "V2.4-Audit-MidRestartLiveAndCleared", "4 mid-day crash/restart swap scenarios (active 55, live+filled, cleared+leftover, pre-Batch1 proceeds) PASS")

    # V24_15: 3-leg Basket rolling with inflight carryover + 57 thaw lag + partial overlap isolation
    b_br = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, pre_freeze_fee_rate=0.003)
    b_br.set_position("600722.SH", 15000, 15000)
    b_br.set_position("300085.SZ", 7500, 7500)  # Overlaps BUY_BASKET[0]!
    b_br.set_tick("600722.SH", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_br.set_tick("300085.SZ", 20.00, open_px=20.00, bid1=19.99, ask1=20.00, prev_close=20.00)
    b_br.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_br.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00, prev_close=50.00)
    m_br, c_br, _ = load_executor(b_br, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_BASKET": ["300085.SZ", "600722.SH"], "SELL_BASKET_MODE": "OPEN_CLEAR",
        "SELL_BASKET_REF": {"300085.SZ": {"pre_close": 20.00}, "600722.SH": {"pre_close": 10.00}},
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_br, c_br, 2026, 12, 2, 9, 26, 0)
    sell_600 = [o for o in b_br.orders if o["code"] == "600722.SH"][0]
    sell_300 = [o for o in b_br.orders if o["code"] == "300085.SZ"][0]
    # Wave 1: 600722 sells 90k (300085 still 100% held) -> ONLY non-overlapping 300461 & 688502 buy ~30k each!
    b_br.fill_order(sell_600["oid"], 10.00, partial_shares=9000)
    tick_at(m_br, c_br, 2026, 12, 2, 9, 30, 0)
    w1_buys = [o for o in b_br.orders if o["side"] == "BUY"]
    assert len(w1_buys) == 2 and all(o["code"] != "300085.SZ" for o in w1_buys)
    # 300461 fills; 688502 STAYS INFLIGHT; Wave 2 sells remaining 600722 (60k) -> 300461 must NOT be starved!
    b_br.fill_order([o for o in w1_buys if o["code"] == "300461.SZ"][0]["oid"], 30.00)
    b_br.fill_order(sell_600["oid"], 10.00, partial_shares=6000)  # +60k, total 150k -> target/leg = 50k!
    tick_at(m_br, c_br, 2026, 12, 2, 9, 30, 1)
    w2_300461 = [o for o in b_br.orders if o["side"] == "BUY" and o["code"] == "300461.SZ"]
    assert len(w2_300461) == 2  # 300461 got Wave 2 despite 688502 staying inflight!
    # Now 688502 & w2_300461 fill; 300085 sells all 150k! Then 300085 hits 57 with 1s thaw lag while fully_cleared=True!
    for o in b_br.orders:
        if o["side"] == "BUY" and o["status"] == 50:
            b_br.fill_order(o["oid"], o["limit_px"] - 0.50)
    b_br.fill_order(sell_300["oid"], 20.00)  # Old 300085 now 0! Total pool = 300k!
    tick_at(m_br, c_br, 2026, 12, 2, 9, 30, 2)
    leg_300_ord = [o for o in b_br.orders if o["side"] == "BUY" and o["code"] == "300085.SZ"]
    assert len(leg_300_ord) == 1
    leg_300_ord[0]["status"] = 57  # 57 with 1s cash thaw lag!
    tick_at(m_br, c_br, 2026, 12, 2, 9, 30, 4)  # Thaw lag (avail unchanged) -> must NOT lock done=True!
    assert not m_br._G_STATE["buy_basket"]["300085.SZ"]["done"]
    b_br.avail_cash += leg_300_ord[0]["frozen_cash"]
    leg_300_ord[0]["frozen_cash"] = 0.0
    tick_at(m_br, c_br, 2026, 12, 2, 9, 30, 5)  # Thaws -> 300085 retries & completes equal ~100k!
    assert len([o for o in b_br.orders if o["side"] == "BUY" and o["code"] == "300085.SZ"]) == 2
    for o in b_br.orders:
        if o["side"] == "BUY" and o["status"] == 50:
            b_br.fill_order(o["oid"], o["limit_px"] - 0.30)
    tick_at(m_br, c_br, 2026, 12, 2, 9, 30, 7)
    spent_by_leg = {}
    for o in b_br.orders:
        if o["side"] == "BUY" and o["status"] == 56:
            spent_by_leg[o["code"]] = spent_by_leg.get(o["code"], 0.0) + o["fill_amt"]
    assert all(85000.0 <= v <= 105000.0 for v in spent_by_leg.values()) and len(spent_by_leg) == 3
    record("V24_15", "V2.4-Audit-BasketRollingInflight+Thaw+Overlap", "3-leg rolling basket preserves 1/3 across inflight carryover, 57 thaw lag & partial overlap")

    # V24_16: Final tranche cash lag (>80% already spent) + same-stock overlap DEAL lag 3-tick guard
    b_fl = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_fl.set_position("000525.SZ", 25000, 25000)
    b_fl.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_fl.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_fl, c_fl, _ = load_executor(b_fl, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_fl, c_fl, 2026, 12, 2, 9, 26, 0)
    b_fl.fill_order(b_fl.orders[0]["oid"], 10.00, partial_shares=22000)  # +220k (88% of 250k!)
    tick_at(m_fl, c_fl, 2026, 12, 2, 9, 30, 0)
    b_fl.fill_order(b_fl.orders[1]["oid"], 20.00)  # Batch 1 buys 10800sh = 216,000
    b_fl.fill_order(b_fl.orders[0]["oid"], 10.00, partial_shares=3000, delay_cash_credit=True)  # Final 30k delayed!
    tick_at(m_fl, c_fl, 2026, 12, 2, 9, 30, 1)  # Must WAIT instead of falsely passing 0.80*250k & locking done=True!
    assert not m_fl._G_STATE["buy_single"]["done"] and len(b_fl.orders) == 2
    b_fl.avail_cash += 30000.0
    MockDateTime.set(2026, 12, 2, 9, 30, 1, 200000)
    with redirect_stdout(io.StringIO()):
        m_fl.account_callback(c_fl, MockObj(m_strAccountID="18890995", m_dAvailable=b_fl.avail_cash))
    assert len(b_fl.orders) == 3 and b_fl.orders[2]["shares"] >= 1500  # Final 30k sweeps immediately!

    # 16b: Same-stock overlap with DEAL lag waits 3 ticks so sell_done=True locks before overlapping BUY!
    b_ov3 = MockBroker(avail_cash=50000.0, freeze_buy_cash=True)
    b_ov3.set_position("000525.SZ", 10000, 10000)
    b_ov3.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, ask1=10.01, prev_close=10.00)
    m_ov3, c_ov3, _ = load_executor(b_ov3, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 0.0,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000525.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    })
    tick_at(m_ov3, c_ov3, 2026, 12, 2, 9, 30, 0)  # Observes 10k shares -> est_proceeds=100k
    b_ov3.set_position("000525.SZ", 0, 0)  # Cleared externally without DEAL/ORDER record
    b_ov3.avail_cash += 100000.0
    tick_at(m_ov3, c_ov3, 2026, 12, 2, 9, 30, 1)  # Tick 1: blocked
    tick_at(m_ov3, c_ov3, 2026, 12, 2, 9, 30, 2)  # Tick 2: cash arrived, but overlap REQUIRES 3 ticks so sell_done=True locks first!
    assert len(b_ov3.orders) == 0
    tick_at(m_ov3, c_ov3, 2026, 12, 2, 9, 30, 3)  # Tick 3: sell_done=True & buys!
    assert m_ov3._G_STATE["sell_single"]["sell_done"] and len(b_ov3.orders) == 1
    record("V24_16", "V2.4-Audit-FinalCashLag+Overlap3Streak", "Final tranche cash lag waits past 80% threshold & same-stock overlap waits for 3-tick sell_done")

    # V24_17: BUY_MAX_CASH+BUY_FIXED_SHARES cap, BUY_FIXED_SHARES+BUY_CASH_RATIO=0.50 small final sweep, STAR BREAKOUT chase dust + 57 retry
    # 17a: BUY_MAX_CASH=15000 + BUY_FIXED_SHARES=2000 never bypasses 15k cap when rem_max_cash hits 0
    b_mc = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_mc.set_position("000525.SZ", 10000, 10000)
    b_mc.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_mc.set_tick("000158.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    m_mc, c_mc, _ = load_executor(b_mc, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
        "BUY_FIXED_SHARES": 2000, "BUY_MAX_CASH": 15000.0,
    })
    tick_at(m_mc, c_mc, 2026, 12, 2, 9, 26, 0)
    b_mc.fill_order(b_mc.orders[0]["oid"], 10.00, partial_shares=1500)  # +15k
    tick_at(m_mc, c_mc, 2026, 12, 2, 9, 30, 0)
    assert len(b_mc.orders) == 2 and b_mc.orders[1]["shares"] == 1400
    b_mc.fill_order(b_mc.orders[1]["oid"], 10.70)  # 14,980 spent! Only 20 RMB left under BUY_MAX_CASH=15k!
    b_mc.fill_order(b_mc.orders[0]["oid"], 10.00, partial_shares=8500)  # +85k cash!
    tick_at(m_mc, c_mc, 2026, 12, 2, 9, 30, 2)
    assert len(b_mc.orders) == 2 and m_mc._G_STATE["buy_single"]["done"]  # NEVER blows past BUY_MAX_CASH!

    # 17b: BUY_FIXED_SHARES=2000 + BUY_CASH_RATIO=0.50 finishes last 200 shares (<5000 RMB) when old pos clears
    b_fs = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_fs.set_position("000525.SZ", 2200, 2200)
    b_fs.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_fs.set_tick("000158.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    m_fs, c_fs, _ = load_executor(b_fs, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
        "BUY_FIXED_SHARES": 2000, "BUY_CASH_RATIO": 0.50,
    })
    tick_at(m_fs, c_fs, 2026, 12, 2, 9, 26, 0)
    b_fs.fill_order(b_fs.orders[0]["oid"], 10.00, partial_shares=1900)  # +19k
    tick_at(m_fs, c_fs, 2026, 12, 2, 9, 30, 0)
    assert len(b_fs.orders) == 2 and b_fs.orders[1]["shares"] == 1800
    b_fs.fill_order(b_fs.orders[1]["oid"], 10.00)
    b_fs.fill_order(b_fs.orders[0]["oid"], 10.00, partial_shares=300)  # +3k (total avail = 4k < 5k!)
    tick_at(m_fs, c_fs, 2026, 12, 2, 9, 30, 2)
    assert len(b_fs.orders) == 3 and b_fs.orders[2]["shares"] == 200  # Completes exact 2000 shares!

    # 17c: STAR 688592 BREAKOUT rolling Batch 1 partial 900/1000 chase dust (<200sh) does NOT kill done=True & buys Batch 2!
    b_st = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, enforce_star200=True)
    b_st.set_position("000525.SZ", 10000, 10000)
    b_st.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_st.set_tick("688592.SH", 20.00, open_px=19.80, ask1=20.00, prev_close=19.80)
    m_st, c_st, _ = load_executor(b_st, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "688592.SH",
        "BUY_TRIGGER_PX": 19.90, "BUY_LIMIT_PX": 23.76, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_st, c_st, 2026, 12, 2, 9, 26, 0)
    b_st.fill_order(b_st.orders[0]["oid"], 10.00, partial_shares=2100)  # +21k -> buys 1000sh @ 20.36
    tick_at(m_st, c_st, 2026, 12, 2, 9, 30, 0)
    assert len(b_st.orders) == 2 and b_st.orders[1]["shares"] == 1000
    b_st.fill_order(b_st.orders[1]["oid"], 20.36, partial_shares=900)  # Leaves 2,676 RMB (<200 STAR shares!)
    b_st.set_tick("688592.SH", 20.80, open_px=19.80, ask1=20.80, prev_close=19.80)
    tick_at(m_st, c_st, 2026, 12, 2, 9, 30, 3)  # Cancels remaining 100sh -> 53
    tick_at(m_st, c_st, 2026, 12, 2, 9, 30, 4)  # Chase dust <200sh must cleanly end batch (NOT set done=True!)
    tick_at(m_st, c_st, 2026, 12, 2, 9, 30, 5)
    assert not m_st._G_STATE["buy_single"]["done"]
    b_st.fill_order(b_st.orders[0]["oid"], 10.00, partial_shares=7900)  # Remaining 79k sells!
    tick_at(m_st, c_st, 2026, 12, 2, 9, 30, 6)
    assert len(b_st.orders) == 3 and b_st.orders[2]["shares"] >= 3700
    record("V24_17", "V2.4-Audit-MaxCashFixedShares+StarChaseDust", "BUY_MAX_CASH+FIXED_SHARES never overbuys, half-ratio completes fixed sweep & STAR chase dust continues rolling")

    # =========================================================================
    # V2.4 Round-21 Independent Adversarial Audit Regression Tests (V24_18 - V24_22)
    # =========================================================================

    # V24_18: Unrelated manual sell (601988.SH) excluded from prior_sold_amt; partial pre-restart sell does NOT weaken final cash settlement guard; 20cm -20% drop releases immediately on DEAL coverage
    b_u = MockBroker(avail_cash=50000.0, freeze_buy_cash=True, enforce_cage=True)
    b_u.set_position("000525.SZ", 23000, 23000)
    b_u.set_position("601988.SH", 100, 100)
    b_u.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_u.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    # Pre-restart: unrelated manual sell 100sh of 601988.SH (+1,000 RMB) + 10,000sh of 000525.SZ (+100,000 RMB)
    b_u.orders.append({
        "oid": "ORD_MAN_BOC", "code": "601988.SH", "c6": "601988", "side": "SELL", "opt_name": "限价卖出",
        "op_type": 24, "pr_type": 11, "limit_px": 10.00, "shares": 100, "filled_shares": 100,
        "fill_px": 10.00, "fill_amt": 1000.0, "tag": "MANUAL", "status": 56, "hhmmss": 92500, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_u.deals.append({
        "c6": "601988", "code": "601988.SH", "side": "SELL", "opt_name": "限价卖出",
        "vol": 100, "px": 10.00, "amt": 1000.0, "tag": "MANUAL", "oid": "ORD_MAN_BOC",
    })
    b_u.set_position("601988.SH", 0, 0)
    b_u.avail_cash += 1000.0
    m_u_pre, c_u_pre, _ = load_executor(b_u, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_u_pre, c_u_pre, 2026, 12, 2, 9, 26, 0)
    b_u.fill_order(b_u.orders[1]["oid"], 10.00, partial_shares=10000)  # +100k -> avail=151k, 130k left
    # Restart before Batch 1 bought!
    m_u, c_u, _ = load_executor(b_u, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    assert abs(m_u._G_STATE["init_avail_cash"] - 151000.0) < 1e-6
    assert abs(m_u._G_STATE["init_prior_sold_amt"] - 100000.0) < 1e-6  # Excludes 601988's 1,000!
    tick_at(m_u, c_u, 2026, 12, 2, 9, 30, 1)  # Batch 1 buys ~150k!
    assert len(b_u.orders) == 3 and b_u.orders[2]["shares"] >= 7300
    b_u.fill_order(b_u.orders[2]["oid"], 20.00)
    # Remaining 130k clears in 2 fills: 30k credits, 100k lags! Must NOT pass 0.99*130k prematurely!
    b_u.fill_order(b_u.orders[1]["oid"], 10.00, partial_shares=3000)
    b_u.fill_order(b_u.orders[1]["oid"], 10.00, partial_shares=10000, delay_cash_credit=True)
    tick_at(m_u, c_u, 2026, 12, 2, 9, 30, 2)
    assert len(b_u.orders) == 3  # Held! Did NOT prematurely pass with 100k missing!
    b_u.avail_cash += 100000.0
    tick_at(m_u, c_u, 2026, 12, 2, 9, 30, 3)  # Now sweeps remaining 130k!
    assert len(b_u.orders) == 4 and b_u.orders[3]["shares"] >= 6300

    # Part B: 20cm stock spikes to 220k high-water mark then drops -20% and sells 100% at 160k (with 0.15% sell fee) -> releases in 0s without 12s stall!
    b_20 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_20.set_position("300085.SZ", 10000, 10000)
    b_20.set_tick("300085.SZ", 22.00, open_px=22.00, bid1=21.99, prev_close=20.00)
    b_20.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_20, c_20, _ = load_executor(b_20, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "300085.SZ", "SELL_PRE_CLOSE": 20.00, "SELL_0925_CUT_BELOW": 23.00,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_SWAP_INCREMENTAL": False,
    })
    tick_at(m_20, c_20, 2026, 12, 2, 9, 30, 0)  # Records 220k est high-water mark
    b_20.set_tick("300085.SZ", 16.00, open_px=22.00, bid1=16.00, prev_close=20.00)
    b_20.fill_order(b_20.orders[0]["oid"], 16.00, delay_cash_credit=True)
    b_20.avail_cash += 160000.0 * 0.9985  # Net proceeds after 0.15% stamp+fee (< 0.80*220k=176k!)
    tick_at(m_20, c_20, 2026, 12, 2, 9, 30, 1)  # Must buy IMMEDIATELY in 0s without 12s stall!
    assert len(b_20.orders) == 2 and b_20.orders[1]["code"] == "688592.SH"
    record("V24_18", "V2.4-R21-UnrelatedSell+Settlement", "Unrelated 601988 sell excluded; pre-restart partial sell preserves conservation & 20cm -20% releases 0s")

    # V24_19: Multi-order restart adoption (56+54+57+50), BREAKOUT chase restart (chase_used=True + no false done on 57), BUY_SWAP_INCREMENTAL=False guard
    # 19a: 1x56(1000sh=10k) + 1x54 + 1x57 + 1x50(500sh@10.50) -> exact swap_batch_cnt=1, base=1000, committed=10k+5265.75, filled_amt_acc=0, chase_used=False
    b_mo = MockBroker(avail_cash=50000.0, freeze_buy_cash=True, enforce_cage=True)
    b_mo.set_position("000525.SZ", 5000, 5000)
    b_mo.set_position("000158.SZ", 1000, 1000)
    b_mo.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_mo.set_tick("000158.SZ", 10.50, open_px=10.00, ask1=10.50, prev_close=10.00)
    b_mo.orders.append({
        "oid": "ORD_56", "code": "000158.SZ", "c6": "000158", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 1000, "filled_shares": 1000,
        "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_mo.add_order_raw("000158.SZ", status=54, tag="V23_SEMI_AUTO_B", side="BUY", shares=500, limit_px=10.10)
    b_mo.add_order_raw("000158.SZ", status=57, tag="V23_SEMI_AUTO_B", side="BUY", shares=500, limit_px=10.20)
    b_mo.add_order_raw("000158.SZ", status=50, tag="V23_SEMI_AUTO_B", side="BUY", shares=500, limit_px=10.50)
    m_mo, c_mo, _ = load_executor(b_mo, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    tick_at(m_mo, c_mo, 2026, 12, 2, 9, 35, 1)
    sl_mo = m_mo._G_STATE["buy_single"]
    assert sl_mo["swap_batch_cnt"] == 1 and sl_mo["swap_batch_filled_base"] == 1000
    assert abs(sl_mo["committed_cash"] - (10000.0 + m_mo._calc_order_commit_cash(500, 10.50))) < 1e-6
    assert sl_mo["filled_amt_acc"] == 0.0 and (not sl_mo["chase_used"])

    # 19b: Non-swap BREAKOUT triggers 3s chase (53 + live BUY_CHASE_TAG 50), restarts, then chase 50 gets 57 -> MUST retry (not done=True) & NEVER chase twice!
    b_cr = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_cr.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_cr_pre, c_cr_pre, _ = load_executor(b_cr, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_cr_pre, c_cr_pre, 2026, 12, 2, 10, 0, 0)
    b_cr.fill_order(b_cr.orders[0]["oid"], 10.23, partial_shares=400)
    b_cr.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_cr_pre, c_cr_pre, 2026, 12, 2, 10, 0, 3)
    tick_at(m_cr_pre, c_cr_pre, 2026, 12, 2, 10, 0, 4)
    assert len(b_cr.orders) == 2 and b_cr.orders[1]["tag"] == "V23_SEMI_AUTO_B_CH"
    # Crash & restart while chase order 50 is live!
    m_cr, c_cr, _ = load_executor(b_cr, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    }, init_dt=(2026, 12, 2, 10, 0, 5))
    tick_at(m_cr, c_cr, 2026, 12, 2, 10, 0, 6)
    assert m_cr._G_STATE["buy_single"]["chase_used"] and m_cr._G_STATE["buy_single"]["chase_mode"]
    # Price jumps again at +3s: must NOT chase a 2nd time!
    b_cr.set_tick("000158.SZ", 10.70, open_px=9.80, ask1=10.70, prev_close=9.80)
    tick_at(m_cr, c_cr, 2026, 12, 2, 10, 0, 10)
    assert len(b_cr.orders) == 2
    # Now chase order gets 57 reject -> MUST retry remaining ~8900 shares (NOT falsely set done=True due to 400sh 53!)
    b_cr.orders[1]["status"] = 57
    b_cr.avail_cash += b_cr.orders[1]["frozen_cash"]
    b_cr.orders[1]["frozen_cash"] = 0.0
    tick_at(m_cr, c_cr, 2026, 12, 2, 10, 0, 12)
    assert len(b_cr.orders) == 3 and b_cr.orders[2]["shares"] >= 8500

    # 19c: BUY_SWAP_INCREMENTAL=False with SELL_CODE + prior 56 + live 50 never forces swap_in_progress=True
    b_ns = MockBroker(avail_cash=20000.0, freeze_buy_cash=True)
    b_ns.set_position("000525.SZ", 1000, 1000)
    b_ns.set_position("000158.SZ", 1000, 1000)
    b_ns.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_ns.set_tick("000158.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_ns.orders.append({
        "oid": "ORD_NS56", "code": "000158.SZ", "c6": "000158", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 1000, "filled_shares": 1000,
        "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_ns.add_order_raw("000158.SZ", status=50, tag="V23_SEMI_AUTO_B", side="BUY", shares=500, limit_px=10.00)
    m_ns, c_ns, _ = load_executor(b_ns, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 0.0,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00, "BUY_SWAP_INCREMENTAL": False,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    b_ns.set_position("000525.SZ", 0, 0)
    tick_at(m_ns, c_ns, 2026, 12, 2, 9, 35, 1)
    tick_at(m_ns, c_ns, 2026, 12, 2, 9, 35, 2)
    assert not m_ns._G_STATE["buy_single"]["swap_in_progress"]
    record("V24_19", "V2.4-R21-MultiOrderRestartAdoption", "56+54+57+50 restart exact, BREAKOUT chase restart preserves chase_used & retries 57, non-inc guard PASS")

    # V24_20: Basket rolling cash_freeze_pending inter-leg + masked sell-credit recovery + 3-wave 3-leg with 1 sealed ZT fair cap
    # 20a: Inter-leg freeze lag where Leg A lags then Leg B triggers both freezes -> Leg C MUST NOT starve!
    b_f1 = MockBroker(avail_cash=90000.0, freeze_buy_cash=True, enforce_cage=True)
    b_f1.set_position("000525.SZ", 10000, 10000)
    b_f1.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_f1.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_f1.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_f1.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00, prev_close=50.00)
    m_f1, c_f1, _ = load_executor(b_f1, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_f1, c_f1, 2026, 12, 2, 9, 26, 0)
    b_f1.fill_order(b_f1.orders[0]["oid"], 10.00, partial_shares=9000)  # +90k -> avail=180k -> wait: start 90k so after +90k -> 180k, wait no, start 0 and sell 90k
    b_f1b = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_f1b.set_position("000525.SZ", 15000, 15000)
    b_f1b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_f1b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_f1b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_f1b.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00, prev_close=50.00)
    orig_pass = b_f1b.passorder
    deferred_freeze = {"amt": 0.0, "ord": None}
    def delayed_pass(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300085.SZ":
            b_f1b.freeze_buy_cash = False
            oid = orig_pass(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_f1b.freeze_buy_cash = True
            deferred_freeze["amt"] = float(shares) * float(limit_px)
            deferred_freeze["ord"] = b_f1b.orders[-1]
            return oid
        if op_type == 23 and stock_code == "300461.SZ" and deferred_freeze["amt"] > 0.0:
            b_f1b.avail_cash -= deferred_freeze["amt"]
            deferred_freeze["ord"]["frozen_cash"] = deferred_freeze["amt"]
            deferred_freeze["amt"] = 0.0
        return orig_pass(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_f1b.passorder = delayed_pass
    m_f1b, c_f1b, _ = load_executor(b_f1b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_f1b, c_f1b, 2026, 12, 2, 9, 26, 0)
    b_f1b.fill_order(b_f1b.orders[0]["oid"], 10.00, partial_shares=9000)  # +90k -> 30k/leg!
    tick_at(m_f1b, c_f1b, 2026, 12, 2, 9, 30, 0)
    # All 3 legs (including 688502.SH!) MUST send in Wave 1 without Leg C starving!
    assert len([o for o in b_f1b.orders if o["side"] == "BUY"]) == 3
    assert not m_f1b._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]

    # 20b: Between-tick freeze masked by equal sell credit clears cash_freeze_pending via 2-tick sold_delta reconciliation
    b_f2 = MockBroker(avail_cash=0.0, freeze_buy_cash=False, enforce_cage=True)
    b_f2.set_position("000525.SZ", 15000, 15000)
    b_f2.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_f2.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_f2.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_f2, c_f2, _ = load_executor(b_f2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_f2, c_f2, 2026, 12, 2, 9, 26, 0)
    b_f2.fill_order(b_f2.orders[0]["oid"], 10.00, partial_shares=6000)
    tick_at(m_f2, c_f2, 2026, 12, 2, 9, 30, 0)  # Sends both legs (~28.5k + ~27.5k); freeze_buy_cash=False -> cash_freeze_pending=True!
    assert m_f2._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    assert m_f2._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # Simulate delayed buy freeze (-30k on leg 1) EXACTLY canceled by new sell credit (+30k) so avail stays flat!
    b_f2.fill_order(b_f2.orders[0]["oid"], 10.00, partial_shares=3000, delay_cash_credit=True)
    tick_at(m_f2, c_f2, 2026, 12, 2, 9, 30, 1)  # Tick 1: 1-tick lag does not clear prematurely!
    assert m_f2._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    tick_at(m_f2, c_f2, 2026, 12, 2, 9, 30, 2)  # Tick 2: clears Leg 1 ONLY (30k covers Leg 1, not Leg 2)!
    assert not m_f2._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    assert m_f2._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]

    # 20c: 3-wave 80k+80k+80k sell into 3-leg basket with 1 sealed ZT -> other 2 NEVER exceed 1/3 (~79.6k each), ~80k cash reserved for ZT leg
    b_zt = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_zt.set_position("000525.SZ", 24000, 24000)
    b_zt.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_zt.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_zt.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_zt.set_tick("688502.SH", 60.00, open_px=55.00, bid1=60.00, ask1=0.0, ask1_vol=0, prev_close=50.00)  # Sealed ZT!
    m_zt, c_zt, _ = load_executor(b_zt, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 55.00, "zt": 60.00},
        },
    })
    tick_at(m_zt, c_zt, 2026, 12, 2, 9, 26, 0)
    for wi in range(3):
        b_zt.fill_order(b_zt.orders[0]["oid"], 10.00, partial_shares=8000)
        tick_at(m_zt, c_zt, 2026, 12, 2, 9, 30, wi)
        for ob in b_zt.orders:
            if ob["side"] == "BUY" and ob["status"] == 50:
                b_zt.fill_order(ob["oid"], ob["limit_px"] - 0.30)
    tick_at(m_zt, c_zt, 2026, 12, 2, 9, 30, 5)
    leg_totals = {}
    for ob in b_zt.orders:
        if ob["side"] == "BUY" and ob["status"] == 56:
            leg_totals[ob["code"]] = leg_totals.get(ob["code"], 0.0) + ob["fill_amt"]
    assert "688502.SH" not in leg_totals
    assert 70000.0 <= leg_totals["300085.SZ"] <= 80000.0 and 70000.0 <= leg_totals["300461.SZ"] <= 80000.0
    assert 80000.0 <= b_zt.avail_cash <= 95000.0
    record("V24_20", "V2.4-R21-BasketFreezeAnd3LegFair", "Inter-leg freeze lag, masked sell-credit thaw, and 3-wave 3-leg with 1 sealed ZT stay strictly <=1/3 per leg")

    # V24_21: pending_fast_dispatch catches deal_callback / account_callback arriving while in_dispatch==True
    b_pf = MockBroker(avail_cash=5000.0, freeze_buy_cash=True, enforce_cage=True)
    b_pf.set_position("000525.SZ", 10000, 10000)
    b_pf.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_pf.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_pf, c_pf, _ = load_executor(b_pf, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_pf, c_pf, 2026, 12, 2, 9, 26, 0)
    orig_chk_buy = m_pf._check_buy
    def cb_during_dispatch(ctx_arg, hh_arg):
        orig_chk_buy(ctx_arg, hh_arg)
        # Simulate deal_callback + account_callback firing right after _check_buy while in_dispatch==True!
        if len(b_pf.orders) == 1:
            b_pf.fill_order(b_pf.orders[0]["oid"], 10.00, partial_shares=5000)
            m_pf.deal_callback(ctx_arg, MockObj(m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=5000, m_dTradeAmount=50000.0))
            m_pf.account_callback(ctx_arg, MockObj(m_strAccountID="18890995", m_dAvailable=b_pf.avail_cash))
    m_pf._check_buy = cb_during_dispatch
    tick_at(m_pf, c_pf, 2026, 12, 2, 9, 30, 0)
    assert len(b_pf.orders) == 2 and b_pf.orders[1]["code"] == "688592.SH" and not m_pf._G_STATE["in_dispatch"]
    record("V24_21", "V2.4-R21-PendingFastDispatch", "deal_callback/account_callback arriving while in_dispatch==True runs follow-up pass before unlock")

    # V24_22: BREAKOUT 11:29:58 -> 11:30:01 timeout vs 3s chase + chase 57/orderError with BUY_CASH_RATIO=0.50 + STAR rolling fixed-shares OPEN_DIRECT chase
    # 22a: 11:29:58 BREAKOUT with s_1to2 (cancel_hhmm=1130) cancels cleanly at 11:30:01 and NEVER chases!
    b_to = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_to.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_to, c_to, _ = load_executor(b_to, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_to, c_to, 2026, 12, 2, 11, 29, 58)
    assert len(b_to.orders) == 1
    b_to.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_to, c_to, 2026, 12, 2, 11, 30, 1)  # 1130 timeout MUST beat 3s chase!
    assert b_to.orders[0]["status"] == 54 and m_to._G_STATE["buy_single"]["canceled"]
    tick_at(m_to, c_to, 2026, 12, 2, 13, 0, 1)
    assert len(b_to.orders) == 1

    # 22b: BREAKOUT rolling + BUY_CASH_RATIO=0.50 chase order hits 57 reject AND async orderError_callback -> safe retry, preserves 50% ratio, never chases twice!
    b_be = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_be.set_position("000525.SZ", 20000, 20000)
    b_be.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_be.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_be, c_be, _ = load_executor(b_be, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_CASH_RATIO": 0.50, "BUY_BREAKOUT_CHASE_ONCE": True,
    })
    tick_at(m_be, c_be, 2026, 12, 2, 9, 26, 0)
    b_be.fill_order(b_be.orders[0]["oid"], 10.00, partial_shares=10000)  # +100k -> 50% = 50k
    tick_at(m_be, c_be, 2026, 12, 2, 9, 30, 0)
    b_be.fill_order(b_be.orders[1]["oid"], 10.23, partial_shares=1000)  # 10,230 filled
    b_be.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_be, c_be, 2026, 12, 2, 9, 30, 3)  # Cancels 53
    tick_at(m_be, c_be, 2026, 12, 2, 9, 30, 4)  # Sends chase order #1
    assert len(b_be.orders) == 3 and b_be.orders[2]["tag"] == "V23_SEMI_AUTO_B_CH"
    b_be.orders[2]["status"] = 57
    b_be.avail_cash += b_be.orders[2]["frozen_cash"]
    b_be.orders[2]["frozen_cash"] = 0.0
    tick_at(m_be, c_be, 2026, 12, 2, 9, 30, 6)  # Retries chase order on 57!
    assert len(b_be.orders) == 4
    # Simulate async orderError_callback on retry
    b_be.orders[3]["status"] = 54
    b_be.avail_cash += b_be.orders[3]["frozen_cash"]
    b_be.orders[3]["frozen_cash"] = 0.0
    m_be.orderError_callback(c_be, MockObj(orderCode="000158.SZ", opType=23, userOrderId="V23_SEMI_AUTO_B_CH"), "async err")
    # Wait: status=54 triggers 54 retry #2 (or orderError); ensure it stays <= 50% and completes!
    tick_at(m_be, c_be, 2026, 12, 2, 9, 30, 9)
    assert len(b_be.orders) == 5 and (10230.0 + b_be.orders[4]["shares"] * b_be.orders[4]["limit_px"]) <= 51000.0
    b_be.fill_order(b_be.orders[4]["oid"], 10.45)
    b_be.fill_order(b_be.orders[0]["oid"], 10.00, partial_shares=10000)  # Remaining +100k -> total 200k -> 50%=100k
    tick_at(m_be, c_be, 2026, 12, 2, 9, 30, 12)
    assert len(b_be.orders) == 6
    b_be.fill_order(b_be.orders[5]["oid"], 10.45)
    tot_be = sum(o["fill_amt"] for o in b_be.orders[1:] if o["status"] in (53, 56))
    assert 90000.0 <= tot_be <= 100500.0

    # 22c: STAR 688592.SH OPEN_DIRECT rolling + BUY_FIXED_SHARES=300 prevents 100-sh trap and never deadlocks chase_mode
    b_sf = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, enforce_star200=True)
    b_sf.set_position("000525.SZ", 10000, 10000)
    b_sf.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_sf.set_tick("688592.SH", 60.00, open_px=60.00, ask1=60.00, prev_close=60.00)
    m_sf, c_sf, _ = load_executor(b_sf, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 60.00, "BUY_LIMIT_PX": 72.00, "BUY_FIXED_SHARES": 300,
    })
    tick_at(m_sf, c_sf, 2026, 12, 2, 9, 26, 0)
    b_sf.fill_order(b_sf.orders[0]["oid"], 10.00, partial_shares=1300)  # +13k (only enough for 200sh, leaving 100sh STAR deadzone!)
    tick_at(m_sf, c_sf, 2026, 12, 2, 9, 30, 0)
    assert len(b_sf.orders) == 1  # _cap_rolling_fixed_shares prevented 200+100 deadzone!
    b_sf.fill_order(b_sf.orders[0]["oid"], 10.00, partial_shares=700)  # +7k -> 20k -> enough for full 300sh!
    tick_at(m_sf, c_sf, 2026, 12, 2, 9, 30, 1)
    assert len(b_sf.orders) == 2 and b_sf.orders[1]["shares"] == 300
    record("V24_22", "V2.4-R21-Breakout1130+Chase57Err+StarFixed", "1130 beats 3s chase, BREAKOUT chase 57/err preserves 50% ratio, & STAR rolling fixed-shares avoids 100sh trap")

    # =========================================================================
    # V2.4 Round-22 Independent Adversarial Audit Regression Tests (V24_23 - V24_27)
    # =========================================================================

    # V24_23: (23a) m_dFrozenCash ignores unrelated external & peer-leg freezes; (23b) 10ms deal_callback burst does NOT clear 2-tick sold_delta prematurely
    b_fr = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_fr.set_position("000525.SZ", 15000, 15000)
    b_fr.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_fr.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_fr.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_fr.set_tick("688502.SH", 50.00, open_px=50.00, ask1=50.00, prev_close=50.00)
    # Unrelated manual buy order freezing 50,000 + opaque external freeze 10,000 = 60,000
    b_fr.orders.append({
        "oid": "ORD_EXT_BUY", "code": "601988.SH", "c6": "601988", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 5000, "filled_shares": 0,
        "tag": "MANUAL_BUY", "status": 50, "hhmmss": 92600, "reject_reason": "", "frozen_cash": 50000.0,
    })
    frz_state = {"opaque": 10000.0, "lag_leg_b_amt": 0.0}
    orig_gtd_fr = b_fr.get_trade_detail_data
    def gtd_with_frozen(acc, tp, dtype):
        res = orig_gtd_fr(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            tot_ord_frz = sum(float(o.get("frozen_cash", 0.0) or 0.0) for o in b_fr.orders if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255))
            res[0].m_dFrozenCash = frz_state["opaque"] + tot_ord_frz
        return res
    b_fr.get_trade_detail_data = gtd_with_frozen
    orig_pass_fr = b_fr.passorder
    lag_leg_b = {"ord": None, "amt": 0.0}
    def pass_lag_b(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_leg_b["ord"] is None:
            b_fr.freeze_buy_cash = False
            oid = orig_pass_fr(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_fr.freeze_buy_cash = True
            lag_leg_b["ord"] = b_fr.orders[-1]
            lag_leg_b["amt"] = float(shares) * float(limit_px)
            return oid
        return orig_pass_fr(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_fr.passorder = pass_lag_b
    m_fr, c_fr, _ = load_executor(b_fr, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 50.00, "zt": 60.00},
        },
    })
    tick_at(m_fr, c_fr, 2026, 12, 2, 9, 26, 0)
    b_fr.fill_order(b_fr.orders[1]["oid"], 10.00, partial_shares=9000)  # +90k -> 30k/leg
    tick_at(m_fr, c_fr, 2026, 12, 2, 9, 30, 0)
    # 300085 froze normally; 300461 delayed freeze (pending=True) -> m_dFrozenCash has 50k manual + 10k opaque + ~30k 300085 = ~90k (0 for 300461!)
    assert not m_fr._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    assert m_fr._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    tick_at(m_fr, c_fr, 2026, 12, 2, 9, 30, 1)  # Must NOT falsely clear 300461 using 60k external + 30k 300085!
    assert m_fr._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # Now real freeze hits for 300461 -> clears cleanly!
    b_fr.avail_cash -= lag_leg_b["amt"]
    lag_leg_b["ord"]["frozen_cash"] = lag_leg_b["amt"]
    tick_at(m_fr, c_fr, 2026, 12, 2, 9, 30, 2)
    assert not m_fr._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]

    # 23b: 10ms high-frequency deal_callback burst does NOT falsely clear 2-tick sold_delta
    b_msf = MockBroker(avail_cash=0.0, freeze_buy_cash=False, enforce_cage=True)
    b_msf.set_position("000525.SZ", 15000, 15000)
    b_msf.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_msf.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_msf.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_msf, c_msf, _ = load_executor(b_msf, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_msf, c_msf, 2026, 12, 2, 9, 26, 0)
    b_msf.fill_order(b_msf.orders[0]["oid"], 10.00, partial_shares=6000)
    tick_at(m_msf, c_msf, 2026, 12, 2, 9, 30, 0)
    assert m_msf._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    b_msf.fill_order(b_msf.orders[0]["oid"], 10.00, partial_shares=3000, delay_cash_credit=True)
    for us_step in (10000, 20000, 30000):  # 10ms, 20ms, 30ms bursts!
        MockDateTime.set(2026, 12, 2, 9, 30, 0, us_step)
        with redirect_stdout(io.StringIO()):
            m_msf.deal_callback(c_msf, MockObj(m_strAccountID="18890995", m_strInstrumentID="000525.SZ", m_nOffsetFlag=49, m_nVolume=1000, m_dTradeAmount=10000.0))
        assert m_msf._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]  # MUST NOT clear within 30ms!
    tick_at(m_msf, c_msf, 2026, 12, 2, 9, 30, 1)  # >= 0.9s elapsed -> now clears Leg 1!
    assert not m_msf._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    record("V24_23", "V2.4-R22-FrozenCash+TimeLag", "m_dFrozenCash isolates external/peer freezes & 10ms deal_callback burst does not clear 2-tick lag early")

    # V24_24: (24a) Partial basket restart preserves init_prior_sold_amt for unbought leg; (24b) <2s 57 & price-improvement partial fill never leak settlement conservation
    b_pb = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_pb.set_position("000525.SZ", 18000, 18000)
    b_pb.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_pb.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_pb.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_pb.set_tick("688502.SH", 60.00, open_px=55.00, bid1=60.00, ask1=0.0, ask1_vol=0, prev_close=50.00)  # Sealed ZT pre-restart!
    m_pb_pre, c_pb_pre, _ = load_executor(b_pb, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 55.00, "zt": 60.00},
        },
    })
    tick_at(m_pb_pre, c_pb_pre, 2026, 12, 2, 9, 26, 0)
    b_pb.fill_order(b_pb.orders[0]["oid"], 10.00, partial_shares=9000)  # +90k sold, 90k remains
    tick_at(m_pb_pre, c_pb_pre, 2026, 12, 2, 9, 30, 0)  # 300085 & 300461 buy ~30k each; 688502 unbought!
    for ob in b_pb.orders:
        if ob["side"] == "BUY" and ob["status"] == 50:
            b_pb.fill_order(ob["oid"], ob["limit_px"] - 0.30)
    # Restart while 90k old stock still left AND 688502 opens up!
    b_pb.set_tick("688502.SH", 55.00, open_px=55.00, ask1=55.00, prev_close=50.00)
    m_pb, c_pb, _ = load_executor(b_pb, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 20.00, "zt": 24.00},
            "300461.SZ": {"open": 30.00, "zt": 36.00},
            "688502.SH": {"open": 55.00, "zt": 60.00},
        },
    }, init_dt=(2026, 12, 2, 9, 31, 0))
    assert abs(m_pb._G_STATE["init_prior_sold_amt"] - 90000.0) < 1e-6
    tick_at(m_pb, c_pb, 2026, 12, 2, 9, 31, 1)
    assert len([o for o in b_pb.orders if o["code"] == "688502.SH"]) == 1  # Leg C unblocked immediately!

    # 24b: <2s 57 reject & price-improvement partial fill must NOT prematurely pass settlement conservation
    b_sc = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_sc.set_position("000525.SZ", 15000, 15000)
    b_sc.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_sc.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_sc, c_sc, _ = load_executor(b_sc, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    tick_at(m_sc, c_sc, 2026, 12, 2, 9, 26, 0)
    b_sc.fill_order(b_sc.orders[0]["oid"], 10.00, partial_shares=5000)  # +50k
    tick_at(m_sc, c_sc, 2026, 12, 2, 9, 30, 0)  # Batch 1 buys ~49k @ 20.36
    b_sc.fill_order(b_sc.orders[1]["oid"], 20.00)  # Filled ~48k, cleared Batch 1
    b_sc.fill_order(b_sc.orders[0]["oid"], 10.00, partial_shares=5000)  # +50k
    tick_at(m_sc, c_sc, 2026, 12, 2, 9, 30, 2)  # Batch 2 sent (~49k @ 20.36)
    # Within <2s: Batch 2 hits 57 reject (cash refunded to avail!), AND final 50k of 000525 sells WITH DELAYED CASH CREDIT!
    b_sc.orders[2]["status"] = 57
    b_sc.avail_cash += b_sc.orders[2]["frozen_cash"]
    b_sc.orders[2]["frozen_cash"] = 0.0
    b_sc.fill_order(b_sc.orders[0]["oid"], 10.00, partial_shares=5000, delay_cash_credit=True)
    tick_at(m_sc, c_sc, 2026, 12, 2, 9, 30, 3)  # <2s! Health skips, BUT swap gate MUST NOT double-count Batch 2 + avail!
    assert len(b_sc.orders) == 3  # Held! Did NOT pass prematurely!
    b_sc.avail_cash += 50000.0
    tick_at(m_sc, c_sc, 2026, 12, 2, 9, 30, 5)
    assert len(b_sc.orders) == 4  # Now sweeps cleanly!
    record("V24_24", "V2.4-R22-BasketRestart+Settlement", "Partial basket restart preserves init_prior_sold_amt & <2s 57 refund never breaks swap settlement")

    # V24_25: STAR fixed-shares partial fill (<200sh remaining) stops cleanly & send_err_cnt>0 after 2s backoff exits chase_mode
    b_st = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, enforce_star200=True)
    b_st.set_position("000525.SZ", 5000, 5000)
    b_st.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_st.set_tick("688592.SH", 60.00, open_px=60.00, ask1=60.00, prev_close=60.00)
    m_st, c_st, _ = load_executor(b_st, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 60.00, "BUY_LIMIT_PX": 72.00, "BUY_FIXED_SHARES": 300,
    })
    tick_at(m_st, c_st, 2026, 12, 2, 9, 26, 0)
    b_st.fill_order(b_st.orders[0]["oid"], 10.00, partial_shares=2500)  # +25k
    tick_at(m_st, c_st, 2026, 12, 2, 9, 30, 0)
    assert len(b_st.orders) == 2 and b_st.orders[1]["shares"] == 300
    b_st.fill_order(b_st.orders[1]["oid"], 60.00, partial_shares=200)  # 200 filled, leaving 100sh STAR deadzone!
    b_st.cancel(b_st.orders[1]["oid"], "18890995", "stock", c_st)  # Partial cancel 53!
    for sec_st in range(2, 12):
        tick_at(m_st, c_st, 2026, 12, 2, 9, 30, sec_st)
    assert m_st._G_STATE["buy_single"]["done"] and m_st._G_STATE["buy_single"]["send_err_cnt"] == 0 and len(b_st.orders) == 2

    # 25b: send_err_cnt > 0 after 2s backoff unblocks chase_mode on STAR deadzone
    b_cd = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, enforce_star200=True)
    b_cd.set_position("000525.SZ", 5000, 5000)
    b_cd.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_cd.set_tick("688592.SH", 60.00, open_px=60.00, ask1=60.00, prev_close=60.00)
    m_cd, c_cd, _ = load_executor(b_cd, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 60.00, "BUY_LIMIT_PX": 72.00, "BUY_FIXED_SHARES": 300,
    })
    tick_at(m_cd, c_cd, 2026, 12, 2, 9, 26, 0)
    b_cd.fill_order(b_cd.orders[0]["oid"], 10.00, partial_shares=2000)
    tick_at(m_cd, c_cd, 2026, 12, 2, 9, 30, 0)
    m_cd._G_STATE["buy_single"]["send_err_cnt"] = 1
    m_cd._G_STATE["buy_single"]["last_err_ts"] = m_cd._to_trading_sec(9 * 3600 + 30 * 60 + 0)
    m_cd._G_STATE["buy_single"]["chase_mode"] = True
    m_cd._G_STATE["buy_single"]["sent"] = False
    m_cd._G_STATE["buy_single"]["chase_rem_fixed"] = 300
    m_cd._G_STATE["buy_single"]["chase_rem_budget"] = 15000.0  # Enough for 200sh only (100sh deadzone!)
    b_cd.cancel(b_cd.orders[1]["oid"], "18890995", "stock", c_cd)
    tick_at(m_cd, c_cd, 2026, 12, 2, 9, 30, 3)  # >2s after last_err_ts -> MUST exit chase_mode!
    assert not m_cd._G_STATE["buy_single"]["chase_mode"]
    record("V24_25", "V2.4-R22-StarDeadzone+ErrBackoff", "STAR <200sh remainder finishes cleanly & send_err_cnt>0 after 2s exits chase_mode")

    # V24_26: 53+56+BUY_CHASE_TAG batch dedup + 57-only restart + BUY_CHASE_TAG live timeout cancel
    b_bd = MockBroker(avail_cash=100000.0)
    b_bd.orders.extend([
        {"oid": "O1", "code": "000158.SZ", "c6": "000158", "side": "BUY", "op_type": 23, "limit_px": 10.0, "shares": 1000, "filled_shares": 400, "fill_amt": 4000.0, "tag": "V23_SEMI_AUTO_B", "status": 53},
        {"oid": "O2", "code": "000158.SZ", "c6": "000158", "side": "BUY", "op_type": 23, "limit_px": 10.2, "shares": 600, "filled_shares": 300, "fill_amt": 3060.0, "tag": "V23_SEMI_AUTO_B_CH", "status": 53},
        {"oid": "O3", "code": "000158.SZ", "c6": "000158", "side": "BUY", "op_type": 23, "limit_px": 10.5, "shares": 500, "filled_shares": 500, "fill_amt": 5250.0, "tag": "V23_SEMI_AUTO_B", "status": 56},
    ])
    m_bd, c_bd, _ = load_executor(b_bd, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    rst_bd = m_bd._inspect_buy_restart_state("000158.SZ", m_bd.BUY_TAG)
    assert rst_bd["prior_batch_cnt"] == 2 and rst_bd["prior_sh"] == 1200

    # 26b: Restart with ONLY 57 reject (0 filled) proceeds to buy; Restart with live BUY_CHASE_TAG (50/55) adopts & cancels cleanly at cancel_hhmm!
    b_57r = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_57r.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    b_57r.add_order_raw("000158.SZ", status=57, tag="V23_SEMI_AUTO_B", shares=1000, limit_px=10.0)
    m_57r, c_57r, _ = load_executor(b_57r, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    tick_at(m_57r, c_57r, 2026, 12, 2, 9, 35, 1)
    assert len(b_57r.orders) == 2 and b_57r.orders[1]["status"] == 50

    b_cht = MockBroker(avail_cash=60000.0, freeze_buy_cash=True, enforce_cage=True)
    b_cht.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    oid_ch_live = b_cht.add_order_raw("000158.SZ", status=55, tag="V23_SEMI_AUTO_B_CH", shares=4000, limit_px=10.20)
    b_cht.orders[0]["filled_shares"] = 1000
    b_cht.orders[0]["fill_amt"] = 10200.0
    m_cht, c_cht, _ = load_executor(b_cht, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78,
    }, init_dt=(2026, 12, 2, 10, 29, 0))
    tick_at(m_cht, c_cht, 2026, 12, 2, 10, 29, 5)
    assert m_cht._G_STATE["buy_single"]["sent"] and m_cht._G_STATE["buy_single"]["chase_mode"]
    tick_at(m_cht, c_cht, 2026, 12, 2, 10, 30, 0)  # Timeout MUST cancel BUY_CHASE_TAG (now 53)!
    assert b_cht.orders[0]["status"] == 53 and m_cht._G_STATE["buy_single"]["canceled"]
    assert oid_ch_live == b_cht.orders[0]["oid"]
    record("V24_26", "V2.4-R22-BatchDedup+57AndChaseRestart", "53+56+chase dedup exact, 57-only restart buys, & live BUY_CHASE_TAG cancels at timeout")

    # V24_27: Exception in _dispatch_tick_safe releases in_dispatch; 4-deep callback fallback; DRY_RUN=True rolling/chase clean
    b_ex = MockBroker(avail_cash=100000.0)
    b_ex.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_ex, c_ex, _ = load_executor(b_ex, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78,
    })
    orig_sell_s = m_ex._check_sell_single
    def boom_once(ctx_a, hh_a):
        raise RuntimeError("sim_boom")
    m_ex._check_sell_single = boom_once
    out_ex = tick_at(m_ex, c_ex, 2026, 12, 2, 9, 30, 0)
    assert "异常已捕获" in out_ex and (not m_ex._G_STATE["in_dispatch"]) and (m_ex._G_STATE["pending_fast_dispatch"] == "")
    m_ex._check_sell_single = orig_sell_s
    tick_at(m_ex, c_ex, 2026, 12, 2, 9, 30, 1)  # Recovers immediately!
    assert len(b_ex.orders) == 1

    # 27b: DRY_RUN=True rolling + cleared + basket + breakout chase log clean
    b_dr = MockBroker(avail_cash=100000.0)
    b_dr.set_position("000525.SZ", 0, 0)
    b_dr.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_dr.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_dr, c_dr, _ = load_executor(b_dr, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00, "BUY_SWAP_INCREMENTAL": True,
    })
    out_dr = tick_at(m_dr, c_dr, 2026, 12, 2, 9, 30, 0)
    assert len(b_dr.orders) == 0 and "DRY_RUN演练" in out_dr
    record("V24_27", "V2.4-R22-DispatchRecovery+DryRun", "_dispatch_tick_safe exception releases in_dispatch & DRY_RUN=True rolling clean")

    # =========================================================================
    # V24_28 - V24_31: Round-23 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_28: (28a) Mid-session manual APP buy order does NOT clear cash_freeze_pending via dropped fallback;
    # (28b) Opaque external freeze canceling mid-pending ratchets down after 2 ticks/0.9s so Leg A clears;
    # (28c) +0.3% commission on manual/peer order does NOT falsely clear smaller pending leg;
    # (28d) Completed Leg A clears cash_freeze_pending before Leg B rem_frz_q reconciliation.
    b_28a = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_28a.set_position("000525.SZ", 20000, 20000)
    b_28a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_28a.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_28a.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    frz_28a = {"opaque": 0.0}
    orig_gtd_28a = b_28a.get_trade_detail_data
    def gtd_28a(acc, tp, dtype):
        res = orig_gtd_28a(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = frz_28a["opaque"] + sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_28a.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_28a.get_trade_detail_data = gtd_28a
    orig_pass_28a = b_28a.passorder
    lag_28a = {"ord": None, "amt": 0.0}
    def pass_28a(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_28a["ord"] is None:
            b_28a.freeze_buy_cash = False
            oid = orig_pass_28a(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_28a.freeze_buy_cash = True
            lag_28a["ord"] = b_28a.orders[-1]
            lag_28a["amt"] = float(shares) * float(limit_px)
            return oid
        return orig_pass_28a(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_28a.passorder = pass_28a
    m_28a, c_28a, _ = load_executor(b_28a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_28a, c_28a, 2026, 12, 2, 9, 26, 0)
    b_28a.fill_order(b_28a.orders[0]["oid"], 10.00, partial_shares=6000)  # +60k -> 30k/leg
    tick_at(m_28a, c_28a, 2026, 12, 2, 9, 30, 0)
    assert not m_28a._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    assert m_28a._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # User places 50k manual APP buy order while 300461 is still unfrozen! avail drops 50k!
    b_28a.orders.append({
        "oid": "ORD_APP_BUY", "code": "601988.SH", "c6": "601988", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 5000, "filled_shares": 0,
        "tag": "APP_MANUAL", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 50000.0,
    })
    b_28a.avail_cash -= 50000.0
    tick_at(m_28a, c_28a, 2026, 12, 2, 9, 30, 1)
    assert m_28a._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]  # MUST NOT falsely clear via dropped!

    # (28b) Opaque external freeze (50k) cancels while Leg 300461 is pending -> ratchets down & unblocks when real freeze hits!
    b_28b = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_28b.set_position("000525.SZ", 15000, 15000)
    b_28b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_28b.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_28b.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    frz_28b = {"opaque": 50000.0}
    orig_gtd_28b = b_28b.get_trade_detail_data
    def gtd_28b(acc, tp, dtype):
        res = orig_gtd_28b(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = frz_28b["opaque"] + sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_28b.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_28b.get_trade_detail_data = gtd_28b
    orig_pass_28b = b_28b.passorder
    lag_28b = {"ord": None, "amt": 0.0}
    def pass_28b(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_28b["ord"] is None:
            b_28b.freeze_buy_cash = False
            oid = orig_pass_28b(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_28b.freeze_buy_cash = True
            lag_28b["ord"] = b_28b.orders[-1]
            lag_28b["amt"] = float(shares) * float(limit_px)
            return oid
        return orig_pass_28b(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_28b.passorder = pass_28b
    m_28b, c_28b, _ = load_executor(b_28b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_28b, c_28b, 2026, 12, 2, 9, 26, 0)
    b_28b.fill_order(b_28b.orders[0]["oid"], 10.00, partial_shares=6000)
    tick_at(m_28b, c_28b, 2026, 12, 2, 9, 30, 0)
    assert m_28b._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # Opaque 50k external freeze cancels -> opaque drops to 0!
    frz_28b["opaque"] = 0.0
    tick_at(m_28b, c_28b, 2026, 12, 2, 9, 30, 1)  # shrink tick 1
    tick_at(m_28b, c_28b, 2026, 12, 2, 9, 30, 2)  # shrink tick 2 (>=0.9s) -> opaque_ext ratchets to 0!
    assert abs(m_28b._G_STATE["basket_opaque_ext_frozen"]) < 1e-6
    b_28b.avail_cash -= lag_28b["amt"]
    lag_28b["ord"]["frozen_cash"] = lag_28b["amt"]
    tick_at(m_28b, c_28b, 2026, 12, 2, 9, 30, 3)  # Now 300461 clears cleanly!
    assert not m_28b._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]

    # (28c) +0.3% pre-freeze fee on 1,000k manual buy order does NOT falsely clear 5k pending leg;
    # (28d) Leg A filling (56) clears cash_freeze_pending before Leg B reconciliation so Leg A never steals rem_frz_q.
    b_28c = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, pre_freeze_fee_rate=0.003)
    b_28c.set_position("000525.SZ", 15000, 15000)
    b_28c.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_28c.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_28c.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    orig_gtd_28c = b_28c.get_trade_detail_data
    def gtd_28c(acc, tp, dtype):
        res = orig_gtd_28c(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_28c.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_28c.get_trade_detail_data = gtd_28c
    orig_pass_28c = b_28c.passorder
    lag_28c = {"ord_b": None, "amt_b": 0.0}
    def pass_28c(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_28c["ord_b"] is None:
            b_28c.freeze_buy_cash = False
            oid = orig_pass_28c(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_28c.freeze_buy_cash = True
            lag_28c["ord_b"] = b_28c.orders[-1]
            lag_28c["amt_b"] = float(shares) * float(limit_px) * 1.003
            return oid
        return orig_pass_28c(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_28c.passorder = pass_28c
    m_28c, c_28c, _ = load_executor(b_28c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_28c, c_28c, 2026, 12, 2, 9, 26, 0)
    b_28c.fill_order(b_28c.orders[0]["oid"], 10.00, partial_shares=2000)  # +20k -> ~10k/leg (pending_freeze_amt small ~9.2k)
    tick_at(m_28c, c_28c, 2026, 12, 2, 9, 30, 0)
    assert m_28c._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # Simulate 2,000,000 manual APP order with +0.3% (+6,000) pre-frozen commission!
    b_28c.orders.append({
        "oid": "ORD_BIG_MAN", "code": "601988.SH", "c6": "601988", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 0,
        "tag": "APP_BIG", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 2006000.0,
    })
    tick_at(m_28c, c_28c, 2026, 12, 2, 9, 30, 1)
    assert m_28c._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]  # 6k fee MUST NOT falsely clear ~9.2k leg!
    # Remove manual order, simulate 28d: Leg A (300085) enters pending then fills 56 while Leg B freezes!
    b_28c.orders.pop()
    m_28c._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"] = True
    m_28c._G_STATE["buy_basket"]["300085.SZ"]["pending_freeze_amt"] = 10000.0
    b_28c.fill_order(b_28c.orders[1]["oid"], 20.00)  # Leg A completes 56!
    b_28c.avail_cash -= lag_28c["amt_b"]
    lag_28c["ord_b"]["frozen_cash"] = lag_28c["amt_b"]  # ONLY Leg B (~9.2k) is now in m_dFrozenCash!
    tick_at(m_28c, c_28c, 2026, 12, 2, 9, 30, 4)
    assert not m_28c._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    assert not m_28c._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]  # Leg A did NOT steal rem_frz_q!
    record("V24_28", "V2.4-R23-FrozenCashEdgeCases", "Manual APP buy, opaque cancel, +0.3% fee & ghost-pending steal all isolated cleanly")

    # V24_29: (29a) NTP clock backward step (-5s on cash_freeze_lag_start_dt & -60s on last_err_ts);
    # (29b) Partial fill price improvement retained in m_dFrozenCash does NOT falsely clear pending leg.
    b_ntp = MockBroker(avail_cash=0.0, freeze_buy_cash=False, enforce_cage=True)
    b_ntp.set_position("000525.SZ", 15000, 15000)
    b_ntp.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_ntp.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_ntp.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_ntp, c_ntp, _ = load_executor(b_ntp, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_ntp, c_ntp, 2026, 12, 2, 9, 26, 0)
    b_ntp.fill_order(b_ntp.orders[0]["oid"], 10.00, partial_shares=6000)
    tick_at(m_ntp, c_ntp, 2026, 12, 2, 9, 30, 10)
    b_ntp.fill_order(b_ntp.orders[0]["oid"], 10.00, partial_shares=3000, delay_cash_credit=True)
    tick_at(m_ntp, c_ntp, 2026, 12, 2, 9, 30, 11)  # Tick 1 sets start_dt = 09:30:11
    assert m_ntp._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    # Simulate Windows NTP stepping clock BACKWARDS by 5 seconds (09:30:06)!
    tick_at(m_ntp, c_ntp, 2026, 12, 2, 9, 30, 6)  # Resets start_dt to 09:30:06 instead of stalling 5s!
    assert m_ntp._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    tick_at(m_ntp, c_ntp, 2026, 12, 2, 9, 30, 7)  # Only 1s after 09:30:06 -> clears immediately!
    assert not m_ntp._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    # Also test _elapsed_sec_safe on send_err_cnt backoff after -60s NTP rollback
    sl_err_ntp = {"last_err_ts": m_ntp._to_trading_sec(9 * 3600 + 35 * 60)}
    assert m_ntp._elapsed_sec_safe(sl_err_ntp, "last_err_ts", m_ntp._to_trading_sec(9 * 3600 + 34 * 60)) == 0
    assert m_ntp._elapsed_sec_safe(sl_err_ntp, "last_err_ts", m_ntp._to_trading_sec(9 * 3600 + 34 * 60 + 2)) == 2

    # (29b) Broker holding price-improvement residual in m_dFrozenCash on partial fill 55
    b_pi = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_pi.set_position("000525.SZ", 30000, 30000)
    b_pi.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_pi.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_pi.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    pi_hold = {"extra": 0.0}
    orig_gtd_pi = b_pi.get_trade_detail_data
    def gtd_pi(acc, tp, dtype):
        res = orig_gtd_pi(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = pi_hold["extra"] + sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_pi.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_pi.get_trade_detail_data = gtd_pi
    orig_pass_pi = b_pi.passorder
    def pass_pi(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ":
            b_pi.freeze_buy_cash = False
            oid = orig_pass_pi(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_pi.freeze_buy_cash = True
            return oid
        return orig_pass_pi(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_pi.passorder = pass_pi
    m_pi, c_pi, _ = load_executor(b_pi, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_pi, c_pi, 2026, 12, 2, 9, 26, 0)
    b_pi.fill_order(b_pi.orders[0]["oid"], 10.00, partial_shares=2000)  # +20k -> ~10k/leg
    tick_at(m_pi, c_pi, 2026, 12, 2, 9, 30, 0)
    # 300085 ordered @20.36; partial fill 200sh @10.00 (artificial deep PI to test ~2k slack? better: 300sh @15.00 vs 20.36 -> ~1.6k slack; wait make 300085 big via manual partial fill!)
    b_pi.orders.append({
        "oid": "ORD_MAN_PI", "code": "601988.SH", "c6": "601988", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 20.00, "shares": 20000, "filled_shares": 10000,
        "fill_px": 19.00, "fill_amt": 190000.0, "tag": "MAN_PI", "status": 55, "hhmmss": 93001, "reject_reason": "",
        "frozen_cash": 200000.0,
    })
    pi_hold["extra"] = 10000.0  # Broker holds 10k price-improvement residual (20k*10 - 190k)!
    tick_at(m_pi, c_pi, 2026, 12, 2, 9, 30, 1)
    assert m_pi._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]  # MUST NOT falsely clear from PI residual!
    record("V24_29", "V2.4-R23-NTPAndPartialPI", "NTP backward clock step & partial-fill price-improvement residual handled cleanly")

    # V24_30: (30a) Restart init_prior_sold_amt + init_live_buy_commit guard against 57 refund false Batch1;
    # (30b) _slot_live_spent_gross handles empty ORDER glitch & 2% price-improved 56 via DEAL fallback.
    b_30a = MockBroker(avail_cash=50000.0, freeze_buy_cash=True, enforce_cage=True)
    b_30a.set_position("000525.SZ", 15000, 15000)
    b_30a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_30a.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    # Pre-restart: 5k sold (<10k min_slice!), plus a 50k live 50 buy order already consuming 50k of base cash!
    b_30a.orders.append({
        "oid": "ORD_S5K", "code": "000525.SZ", "c6": "000525", "side": "SELL", "opt_name": "限价卖出",
        "op_type": 24, "pr_type": 11, "limit_px": 10.00, "shares": 500, "filled_shares": 500,
        "fill_px": 10.00, "fill_amt": 5000.0, "tag": "V23_SEMI_AUTO_S", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_30a.orders.append({
        "oid": "ORD_B50K", "code": "688592.SH", "c6": "688592", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 20.00, "shares": 2500, "filled_shares": 0,
        "fill_px": 0.0, "fill_amt": 0.0, "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 50000.0,
    })
    m_30a, c_30a, _ = load_executor(b_30a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    }, init_dt=(2026, 12, 2, 9, 31, 0))
    tick_at(m_30a, c_30a, 2026, 12, 2, 9, 31, 1)  # Adopts live 50k order
    # Now that live 50k order gets 57 rejected -> avail jumps +50k to 100k!
    b_30a.orders[1]["status"] = 57
    b_30a.avail_cash += 50000.0
    b_30a.orders[1]["frozen_cash"] = 0.0
    tick_at(m_30a, c_30a, 2026, 12, 2, 9, 31, 4)  # Must NOT confuse +50k refund with new sell proceeds!
    assert len([o for o in b_30a.orders if o["side"] == "BUY"]) == 1

    # (30b) _slot_live_spent_gross: empty ORDER glitch preserves swap_filled_amt & DEAL lookup prevents +2% limit_px inflation
    b_30b = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_30b.orders.append({
        "oid": "ORD_PI56", "code": "688592.SH", "c6": "688592", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 20.40, "shares": 5000, "filled_shares": 5000,
        "fill_px": 0.0, "fill_amt": 0.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_30b.deals.append({
        "c6": "688592", "code": "688592.SH", "side": "BUY", "opt_name": "限价买入",
        "vol": 5000, "px": 20.00, "amt": 100000.0, "tag": "V23_SEMI_AUTO_B", "oid": "ORD_PI56",
    })
    m_30b, c_30b, _ = load_executor(b_30b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    sl_30b = m_30b._new_buy_slot()
    sl_30b["swap_filled_amt"] = 100000.0
    # Uses DEAL 100,000 (NOT 5000 * 20.40 = 102,000!)
    assert abs(m_30b._slot_live_spent_gross("688592.SH", sl_30b) - 100000.0) < 1e-6
    # Empty ORDER transient glitch returns swap_filled_amt (100,000), NOT 0.0!
    b_30b.orders = []
    assert abs(m_30b._slot_live_spent_gross("688592.SH", sl_30b) - 100000.0) < 1e-6
    record("V24_30", "V2.4-R23-RestartProceedsAndLiveSpent", "57 refund never inflates prior_sold_amt; empty ORDER & DEAL fallback preserve exact spent")

    # V24_31: (31a) STAR <200sh rolling for BOTH BUY_FIXED_SHARES=0 & >0 waits for next slice without false done;
    # (31b) Multi-batch 54+56_CH+53 & 53+56_CH+53 dedup; (31c) _get_ctx_state proxy isolation.
    for fix_sh_31 in (0, 500):
        b_st31 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, enforce_star200=True)
        b_st31.set_position("000525.SZ", 4000, 4000)
        b_st31.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
        b_st31.set_tick("688592.SH", 60.00, open_px=60.00, ask1=60.00, prev_close=60.00)
        m_st31, c_st31, _ = load_executor(b_st31, {
            "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
            "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
            "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
            "BUY_OPEN_REF_PX": 60.00, "BUY_LIMIT_PX": 72.00, "BUY_FIXED_SHARES": fix_sh_31,
        })
        tick_at(m_st31, c_st31, 2026, 12, 2, 9, 26, 0)
        b_st31.fill_order(b_st31.orders[0]["oid"], 10.00, partial_shares=1050)  # +10.5k (<200sh @ 60!)
        tick_at(m_st31, c_st31, 2026, 12, 2, 9, 30, 0)
        assert (not m_st31._G_STATE["buy_single"]["done"]) and len(b_st31.orders) == 1
        b_st31.fill_order(b_st31.orders[0]["oid"], 10.00, partial_shares=2950)  # +29.5k -> total 40k -> >=200sh!
        tick_at(m_st31, c_st31, 2026, 12, 2, 9, 30, 2)
        assert len(b_st31.orders) == 2 and b_st31.orders[1]["shares"] >= 200

    # (31b) 54 + 56_CH + 53 batch count == 2
    b_mb = MockBroker(avail_cash=100000.0)
    b_mb.orders.extend([
        {"oid": "M1", "code": "000158.SZ", "c6": "000158", "side": "BUY", "op_type": 23, "limit_px": 10.0, "shares": 1000, "filled_shares": 0, "fill_amt": 0.0, "tag": "V23_SEMI_AUTO_B", "status": 54},
        {"oid": "M2", "code": "000158.SZ", "c6": "000158", "side": "BUY", "op_type": 23, "limit_px": 10.2, "shares": 1000, "filled_shares": 1000, "fill_amt": 10200.0, "tag": "V23_SEMI_AUTO_B_CH", "status": 56},
        {"oid": "M3", "code": "000158.SZ", "c6": "000158", "side": "BUY", "op_type": 23, "limit_px": 10.3, "shares": 800, "filled_shares": 400, "fill_amt": 4120.0, "tag": "V23_SEMI_AUTO_B", "status": 53},
    ])
    m_mb, _c_mb, _ = load_executor(b_mb, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    rst_mb = m_mb._inspect_buy_restart_state("000158.SZ", m_mb.BUY_TAG)
    assert rst_mb["prior_batch_cnt"] == 2 and rst_mb["prior_sh"] == 1400

    # (31c) _get_ctx_state proxy isolation: distinct ContextInfo wrapper uses _G_STATE & never registers blank slot
    b_ctx = MockBroker(avail_cash=100000.0)
    b_ctx.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_ctx, c_ctx_a, _ = load_executor(b_ctx, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.0, "BUY_LIMIT_PX": 10.78})
    c_ctx_b = MockContextInfo(b_ctx)
    n_keys_before = len(m_ctx._CTX_STATES)
    assert m_ctx._get_ctx_state(c_ctx_b) is m_ctx._G_STATE
    assert len(m_ctx._CTX_STATES) == n_keys_before
    MockDateTime.set(2026, 12, 2, 9, 30, 0)
    with redirect_stdout(io.StringIO()):
        m_ctx.deal_callback(c_ctx_b, MockObj(m_strAccountID="18890995", m_strInstrumentID="000158.SZ", m_nOffsetFlag=49, m_nVolume=100, m_dTradeAmount=1000.0))
    assert len(b_ctx.orders) == 1 and len(m_ctx._CTX_STATES) == n_keys_before
    record("V24_31", "V2.4-R23-StarAndBatchDedupAndCtx", "STAR <200sh rolling (fixed=0/>0), 54+56_CH+53 batch dedup=2 & proxy ContextInfo safe")

    # =========================================================================
    # V24_32 - V24_36: Round-24 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_32: (32a) Async 5x orderError_callback while cash_freeze_pending=True cleans sent/pending/committed_cash;
    # (32b) retry_exhausted (retry_cnt>=2) cleans sent=False so basket completes cleanly;
    # (32c) _try_cancel_timeout_buy cleans cash_freeze_pending & sent.
    b_32a = MockBroker(avail_cash=0.0, freeze_buy_cash=False, enforce_cage=True)
    b_32a.set_position("000525.SZ", 10000, 10000)
    b_32a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_32a.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_32a.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_32a, c_32a, _ = load_executor(b_32a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_32a, c_32a, 2026, 12, 2, 9, 26, 0)
    b_32a.fill_order(b_32a.orders[0]["oid"], 10.00, partial_shares=6000, delay_cash_credit=True)
    b_32a.avail_cash += 60000.0
    tick_at(m_32a, c_32a, 2026, 12, 2, 9, 30, 0)
    assert m_32a._G_STATE["buy_basket"]["300085.SZ"]["cash_freeze_pending"]
    for o_32 in b_32a.orders:
        if o_32["code"] == "300085.SZ":
            o_32["status"] = 54
    for _ei in range(5):
        m_32a.orderError_callback(c_32a, MockObj(orderCode="300085.SZ", opType=23, userOrderId="V23_SEMI_AUTO_B"), "async err")
    sl_32a = m_32a._G_STATE["buy_basket"]["300085.SZ"]
    assert sl_32a["done"] and (not sl_32a["sent"]) and (not sl_32a["cash_freeze_pending"]) and abs(sl_32a["committed_cash"]) < 1e-6
    # (32b) retry_exhausted clears sent=False & committed_cash; remaining leg finishes cleanly once old pos clears!
    sl_32b = m_32a._G_STATE["buy_basket"]["300461.SZ"]
    sl_32b["retry_cnt"] = 2
    sl_32b["chase_mode"] = True
    sl_32b["filled_amt_acc"] = 10000.0
    sl_32b["committed_cash"] = 30000.0
    for o_32 in b_32a.orders:
        if o_32["code"] == "300461.SZ":
            o_32["status"] = 54
    tick_at(m_32a, c_32a, 2026, 12, 2, 9, 30, 3)
    assert sl_32b["done"] and sl_32b["retry_exhausted"] and (not sl_32b["sent"]) and abs(sl_32b["committed_cash"] - 10000.0) < 1e-6
    # (32c) _try_cancel_timeout_buy resets cash_freeze_pending & sent
    sl_32c = m_32a._new_buy_slot()
    sl_32c["sent"] = True
    sl_32c["cash_freeze_pending"] = True
    sl_32c["pending_freeze_amt"] = 20000.0
    sl_32c["committed_cash"] = 20060.0
    assert m_32a._try_cancel_timeout_buy(c_32a, sl_32c, "601988.SH", 1030, 103000, "测试")
    assert sl_32c["canceled"] and (not sl_32c["sent"]) and (not sl_32c["cash_freeze_pending"]) and abs(sl_32c["committed_cash"]) < 1e-6
    record("V24_32", "V2.4-R24-BasketTerminalCleanup", "5x orderError, retry_exhausted & timeout cancel all clear sent, pending & committed_cash")

    # V24_33: (33a) BREAKOUT 3s chase survives -60s Windows NTP clock rollback;
    # (33b) Sell 12s anti-plunge chase survives -60s Windows NTP clock rollback.
    b_n33 = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_n33.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_n33, c_n33, _ = load_executor(b_n33, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_BREAKOUT_CHASE_ONCE": True,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    tick_at(m_n33, c_n33, 2026, 12, 2, 9, 35, 0)  # Sends order @ 09:35:00
    assert len(b_n33.orders) == 1
    b_n33.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    # Windows NTP rolls clock backwards -60s to 09:34:00!
    tick_at(m_n33, c_n33, 2026, 12, 2, 9, 34, 0)  # Re-anchors sent_ts to 09:34:00
    tick_at(m_n33, c_n33, 2026, 12, 2, 9, 34, 3)  # Triggers chase at +3s (NOT stalled 63s!)
    assert b_n33.orders[0]["status"] == 54
    tick_at(m_n33, c_n33, 2026, 12, 2, 9, 34, 4)
    assert len(b_n33.orders) == 2 and b_n33.orders[1]["tag"] == "V23_SEMI_AUTO_B_CH"

    b_s33 = MockBroker(avail_cash=0.0, enforce_cage=True)
    b_s33.set_position("000525.SZ", 5000, 5000)
    b_s33.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    m_s33, c_s33, _ = load_executor(b_s33, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
    }, init_dt=(2026, 12, 2, 9, 35, 0))
    tick_at(m_s33, c_s33, 2026, 12, 2, 9, 35, 0)  # Sell #1 @ 09:35:00
    assert len(b_s33.orders) == 1
    tick_at(m_s33, c_s33, 2026, 12, 2, 9, 34, 0)  # -60s NTP rollback -> re-anchors sell_last_ts to 09:34:00
    tick_at(m_s33, c_s33, 2026, 12, 2, 9, 34, 12)  # +12s -> cancels old!
    assert b_s33.orders[0]["status"] == 54
    tick_at(m_s33, c_s33, 2026, 12, 2, 9, 34, 14)  # +2s thaw -> chases sell #2!
    assert len(b_s33.orders) == 2
    record("V24_33", "V2.4-R24-NTPRollbackBuySell", "BREAKOUT 3s chase & Sell 12s anti-plunge chase survive -60s NTP clock rollback")

    # V24_34: (34a) PI single-tick cancellation does not lock basket_broker_holds_pi=False & self-heals;
    # (34b) 55% partial fill without frozen remaining cash does not falsely clear pending;
    # (34c) Old order exit + simultaneous new big manual order still subtracts new order's +0.3% fee.
    b_34 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, pre_freeze_fee_rate=0.003)
    b_34.set_position("000525.SZ", 15000, 15000)
    b_34.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_34.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_34.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    frz_34 = {"opaque": 10000.0, "pi_extra": 0.0}
    orig_gtd_34 = b_34.get_trade_detail_data
    def gtd_34(acc, tp, dtype):
        res = orig_gtd_34(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = frz_34["opaque"] + frz_34["pi_extra"] + sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_34.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_34.get_trade_detail_data = gtd_34
    b_34.orders.append({
        "oid": "ORD_OLD_2M", "code": "601988.SH", "c6": "601988", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 0,
        "tag": "OLD_M1", "status": 50, "hhmmss": 92600, "reject_reason": "", "frozen_cash": 2000000.0,
    })
    orig_pass_34 = b_34.passorder
    lag_34 = {"ord_b": None}
    def pass_34(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_34["ord_b"] is None:
            b_34.freeze_buy_cash = False
            oid = orig_pass_34(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_34.freeze_buy_cash = True
            lag_34["ord_b"] = b_34.orders[-1]
            return oid
        return orig_pass_34(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_34.passorder = pass_34
    m_34, c_34, _ = load_executor(b_34, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_34, c_34, 2026, 12, 2, 9, 26, 0)
    b_34.fill_order(b_34.orders[1]["oid"], 10.00, partial_shares=2000)  # +20k -> ~10k/leg
    tick_at(m_34, c_34, 2026, 12, 2, 9, 30, 0)
    assert m_34._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # (34c) Old 2M order exits AND new 2M manual order with +0.3% (+6k) fee enters simultaneously!
    b_34.orders[0]["status"] = 56
    b_34.orders.append({
        "oid": "ORD_NEW_2M", "code": "600000.SH", "c6": "600000", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 0,
        "tag": "NEW_M2", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 2006000.0,
    })
    tick_at(m_34, c_34, 2026, 12, 2, 9, 30, 1)
    assert m_34._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]  # +6k fee MUST NOT clear 9k pending!
    # (34a) Single-tick PI +10k cancelled by opaque -10k -> net_delta == 0 -> MUST NOT lock False!
    frz_34["opaque"] = 0.0
    frz_34["pi_extra"] = 10000.0
    b_34.orders[-1]["filled_shares"] = 10000
    b_34.orders[-1]["fill_amt"] = 90000.0  # +10k PI slack
    b_34.orders[-1]["frozen_cash"] = 1906000.0  # 190000*10 + 6k fee (PI is in pi_extra!)
    b_34.orders[-1]["status"] = 55
    tick_at(m_34, c_34, 2026, 12, 2, 9, 30, 2)
    assert m_34._G_STATE["basket_broker_holds_pi"] is None
    # Force False to also verify self-healing False -> True when next PI increment matches net_delta!
    m_34._G_STATE["basket_broker_holds_pi"] = False
    frz_34["pi_extra"] = 20000.0
    b_34.orders[-1]["filled_shares"] = 20000
    b_34.orders[-1]["fill_amt"] = 180000.0
    b_34.orders[-1]["frozen_cash"] = 1806000.0
    tick_at(m_34, c_34, 2026, 12, 2, 9, 30, 3)
    assert m_34._G_STATE["basket_broker_holds_pi"] is True
    assert m_34._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # (34b) 300461 partial fills 200sh (~6k > 50% of ~9k!) WITHOUT frozen remaining cash -> stays pending!
    b_34.orders.pop()  # remove manual order to isolate 34b cleanly
    frz_34["pi_extra"] = 0.0
    b_34.fill_order(lag_34["ord_b"]["oid"], 30.00, partial_shares=200)
    tick_at(m_34, c_34, 2026, 12, 2, 9, 30, 4)
    assert m_34._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # Once remaining freeze lands, clears immediately!
    rem_34b = (lag_34["ord_b"]["shares"] - 200) * lag_34["ord_b"]["limit_px"]
    b_34.avail_cash -= rem_34b
    lag_34["ord_b"]["frozen_cash"] = rem_34b
    tick_at(m_34, c_34, 2026, 12, 2, 9, 30, 5)
    assert not m_34._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    record("V24_34", "V2.4-R24-FrozenBreakdownHardening", "PI single-tick cancel recovery, 55% partial unfrozen guard & per-order fee baseline")

    # V24_35: (35a) Multi-DEAL rows with EMPTY m_strRemark sum accurately without +2% limit_px inflation;
    # (35b) _slot_live_spent_gross falls back to swap_filled_amt even when SELL_CODE order keeps total_orders>=1.
    b_35 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_35.orders.append({
        "oid": "ORD_SELL_ACTIVE", "code": "000525.SZ", "c6": "000525", "side": "SELL", "opt_name": "限价卖出",
        "op_type": 24, "pr_type": 11, "limit_px": 10.00, "shares": 10000, "filled_shares": 0,
        "tag": "V23_SEMI_AUTO_S", "status": 50, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_35.orders.append({
        "oid": "ORD_BUY_SPLIT", "code": "688592.SH", "c6": "688592", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 20.40, "shares": 5000, "filled_shares": 5000,
        "fill_px": 0.0, "fill_amt": 0.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    # Two split DEAL rows with EMPTY remark (tag="")!
    b_35.deals.extend([
        {"c6": "688592", "code": "688592.SH", "side": "BUY", "opt_name": "证券买入", "vol": 2000, "px": 20.00, "amt": 40000.0, "tag": "", "oid": "ORD_BUY_SPLIT"},
        {"c6": "688592", "code": "688592.SH", "side": "BUY", "opt_name": "证券买入", "vol": 3000, "px": 20.00, "amt": 60000.0, "tag": "", "oid": "ORD_BUY_SPLIT"},
    ])
    m_35, c_35, _ = load_executor(b_35, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
    })
    ok_35, sh_35, amt_35, _ = m_35._inspect_buy_filled_progress("688592.SH", m_35.BUY_TAG)
    assert ok_35 and sh_35 == 5000 and abs(amt_35 - 100000.0) < 1e-6
    rst_35 = m_35._inspect_buy_restart_state("688592.SH", m_35.BUY_TAG)
    assert rst_35["ok"] and abs(rst_35["prior_amt"] - 100000.0) < 1e-6
    # (35b) Remove ONLY BUY order while keeping SELL_CODE order -> total_orders==1, stock_orders==0 -> keeps 100,000!
    b_35.orders.pop()
    sl_35 = m_35._new_buy_slot()
    sl_35["swap_filled_amt"] = 100000.0
    assert abs(m_35._slot_live_spent_gross("688592.SH", sl_35) - 100000.0) < 1e-6
    record("V24_35", "V2.4-R24-DealRemarkAndStockOrders", "Multi-DEAL empty-remark sums exact & stock_orders==0 fallback survives active SELL orders")

    # V24_36: Reverse-chronological ORDER list with m_strInsertTime restores chronological pre/post 53 dedup
    b_36 = MockBroker(avail_cash=100000.0)
    orig_gtd_36 = b_36.get_trade_detail_data
    def gtd_36(acc, tp, dtype):
        if dtype == "ORDER":
            return [
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=56, m_strOrderSysID="O3", m_strRemark="V23_SEMI_AUTO_B",
                        m_strOptName="限价买入", m_nVolumeTraded=500, m_nVolumeTotalOriginal=500, m_dLimitPrice=10.5,
                        m_dTradedPrice=10.5, m_dTradeAmount=5250.0, m_strInsertDate="20261202", m_strInsertTime="09:35:00"),
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=56, m_strOrderSysID="O2", m_strRemark="V23_SEMI_AUTO_B_CH",
                        m_strOptName="限价买入", m_nVolumeTraded=600, m_nVolumeTotalOriginal=600, m_dLimitPrice=10.2,
                        m_dTradedPrice=10.2, m_dTradeAmount=6120.0, m_strInsertDate="20261202", m_strInsertTime="09:30:05"),
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=53, m_strOrderSysID="O1", m_strRemark="V23_SEMI_AUTO_B",
                        m_strOptName="限价买入", m_nVolumeTraded=400, m_nVolumeTotalOriginal=1000, m_dLimitPrice=10.0,
                        m_dTradedPrice=10.0, m_dTradeAmount=4000.0, m_strInsertDate="20261202", m_strInsertTime="09:30:00"),
            ]
        return orig_gtd_36(acc, tp, dtype)
    b_36.get_trade_detail_data = gtd_36
    m_36, _c_36, _ = load_executor(b_36, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    rst_36 = m_36._inspect_buy_restart_state("000158.SZ", m_36.BUY_TAG)
    assert rst_36["prior_batch_cnt"] == 2 and rst_36["prior_sh"] == 1500
    record("V24_36", "V2.4-R24-ReverseOrderDedup", "Reverse-chronological ORDER list with InsertTime dedups pre-chase 53 to exact 2 batches")

    # =========================================================================
    # V24_37 - V24_41: Round-25 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_37: (37a) _finalize_buy_slot_stop preserves 55/53 partial fill on cancel_hhmm timeout
    # (both live sent=True and chase_pending=True) and 5x orderError; (37b) _slot_live_spent_gross
    # preserves chase_mode filled_amt_acc when stock_orders==0 and sent==False (done==True).
    b_37a = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_37a.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_37a, c_37a, _ = load_executor(b_37a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 24.00,
        "BUY_CANCEL_HHMM": 1030, "BUY_MAX_CASH": 20000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    tick_at(m_37a, c_37a, 2026, 12, 2, 9, 30, 0)
    assert len(b_37a.orders) == 1
    b_37a.fill_order(b_37a.orders[0]["oid"], 20.00, partial_shares=400)  # +8000 partial fill (status=55)
    tick_at(m_37a, c_37a, 2026, 12, 2, 10, 30, 0)  # Timeout cancel while 55 partial fill exists!
    sl_37a = m_37a._G_STATE["buy_single"]
    assert sl_37a["canceled"] and (not sl_37a["sent"])
    assert abs(sl_37a["swap_filled_amt"] - 8000.0) < 1e-6
    assert abs(sl_37a["committed_cash"] - 8000.0) < 1e-6
    b_37a.orders = []  # Transient empty ORDER glitch must still preserve 8000!
    assert abs(m_37a._slot_live_spent_gross("688592.SH", sl_37a) - 8000.0) < 1e-6

    # (37b) chase_mode=True stopped via 5x orderError (Batch 1: swap_filled_amt=0, filled_amt_acc=10000)
    # survives stock_orders==0 empty ORDER glitch!
    sl_37b = m_37a._new_buy_slot()
    sl_37b["sent"] = True
    sl_37b["chase_mode"] = True
    sl_37b["filled_amt_acc"] = 10000.0
    sl_37b["committed_cash"] = 20000.0
    sl_37b["committed_cash_gross"] = 20000.0
    for _ei in range(5):
        m_37a._record_buy_send_err(sl_37b, "688592.SH")
    assert sl_37b["done"] and (not sl_37b["sent"]) and abs(sl_37b["committed_cash"] - 10000.0) < 1e-6
    assert abs(m_37a._slot_live_spent_gross("688592.SH", sl_37b) - 10000.0) < 1e-6
    record("V24_37", "V2.4-R25-StopPartialConservation", "_finalize_buy_slot_stop preserves 55/53 partial fill & chase_mode survives empty ORDER glitch")

    # V24_38: Basket 09:27 pre-bury (after 09:26 sell clear) transitions to rolling at 09:30,
    # Insurance B partial fill enters chase_mode=True -> leg_spent deducts filled_amt_acc (never breaches 1/N)!
    b_38 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_38.set_position("000525.SZ", 6000, 6000)
    b_38.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_38.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_38.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_38, c_38, _ = load_executor(b_38, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 25, 45))
    tick_at(m_38, c_38, 2026, 12, 2, 9, 26, 0)  # Sells 000525.SZ
    b_38.fill_order(b_38.orders[0]["oid"], 10.00)  # +60,000 proceeds before 09:30!
    tick_at(m_38, c_38, 2026, 12, 2, 9, 27, 0)  # Zero streak 2 -> clears & pre-buries 300085 + 300461 (~30k each)
    tick_at(m_38, c_38, 2026, 12, 2, 9, 27, 5)
    ord_38a = [o for o in b_38.orders if o["code"] == "300085.SZ"][0]
    ord_38b = [o for o in b_38.orders if o["code"] == "300461.SZ"][0]
    b_38.fill_order(ord_38a["oid"], 10.00, partial_shares=1500)  # 15,000 filled (half of 30k leg budget)
    b_38.fill_order(ord_38b["oid"], 20.00)  # 300461 fills completely
    # At 09:30:03 price jumps +2.5% -> 300085 enters Insurance B chase_mode with filled_amt_acc=15000!
    b_38.set_tick("300085.SZ", 10.25, open_px=10.00, ask1=10.25, prev_close=10.00)
    tick_at(m_38, c_38, 2026, 12, 2, 9, 30, 3)  # Cancels ord_38a -> chase_pending
    tick_at(m_38, c_38, 2026, 12, 2, 9, 30, 4)  # Exits chase_pending -> chase_mode=True, sends chase order!
    chase_38a = [o for o in b_38.orders if o["code"] == "300085.SZ" and o["tag"] == "V23_SEMI_AUTO_B_CH"]
    assert len(chase_38a) == 1
    tot_38a_commit = 15000.0 + chase_38a[0]["shares"] * chase_38a[0]["limit_px"]
    assert tot_38a_commit <= 30000.0, "300085 chase overbought past 1/2 leg budget: {0}".format(tot_38a_commit)
    record("V24_38", "V2.4-R25-BasketChaseLegSpent", "Basket pre-bury -> rolling -> Insurance B chase_mode deducts filled_amt_acc cleanly within 1/N")

    # V24_39: (39a) 5% partial guard in chase_mode subtracts filled_amt_acc (0 fill on chase order NEVER falsely clears);
    # (39b) basket_broker_holds_pi detects True across 2 ticks while holds_pi is still None (tick 1 masked by opaque).
    b_39 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, pre_freeze_fee_rate=0.0)
    b_39.set_position("000525.SZ", 15000, 15000)
    b_39.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_39.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_39.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    frz_39 = {"opaque": 10000.0, "pi_extra": 0.0}
    orig_gtd_39 = b_39.get_trade_detail_data
    def gtd_39(acc, tp, dtype):
        res = orig_gtd_39(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = frz_39["opaque"] + frz_39["pi_extra"] + sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_39.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_39.get_trade_detail_data = gtd_39
    orig_pass_39 = b_39.passorder
    lag_39 = {"ord_b": None}
    def pass_39(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_39["ord_b"] is None:
            b_39.freeze_buy_cash = False
            oid = orig_pass_39(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_39.freeze_buy_cash = True
            lag_39["ord_b"] = b_39.orders[-1]
            return oid
        return orig_pass_39(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_39.passorder = pass_39
    m_39, c_39, _ = load_executor(b_39, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_39, c_39, 2026, 12, 2, 9, 26, 0)
    b_39.fill_order(b_39.orders[0]["oid"], 10.00, partial_shares=2000)  # +20k -> ~10k/leg
    tick_at(m_39, c_39, 2026, 12, 2, 9, 30, 0)
    sl_39b = m_39._G_STATE["buy_basket"]["300461.SZ"]
    assert sl_39b["cash_freeze_pending"]
    # (39a) Simulate chase_mode=True with prior filled_amt_acc=9000 on 300461.SZ while current chase order has 0 fill!
    b_39.orders.append({
        "oid": "ORD_PRE_CH39", "code": "300461.SZ", "c6": "300461", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 30.00, "shares": 300, "filled_shares": 300,
        "fill_px": 30.00, "fill_amt": 9000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    sl_39b["chase_mode"] = True
    sl_39b["filled_amt_acc"] = 9000.0
    # (39b) Tick 1: manual PI +10k masked by opaque -10k -> holds_pi stays None;
    # Tick 2: WITHOUT forcing False, manual PI adds ANOTHER +10k -> MUST detect holds_pi=True via d_new_pi!
    b_39.orders.append({
        "oid": "ORD_MAN_39", "code": "600000.SH", "c6": "600000", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 10000,
        "fill_amt": 90000.0, "tag": "MAN39", "status": 55, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 1900000.0,
    })
    frz_39["opaque"] = 0.0
    frz_39["pi_extra"] = 10000.0
    tick_at(m_39, c_39, 2026, 12, 2, 9, 30, 1)
    assert m_39._G_STATE["basket_broker_holds_pi"] is None
    assert sl_39b["cash_freeze_pending"], "chase_mode 5% guard falsely cleared using prior filled_amt_acc!"
    frz_39["pi_extra"] = 20000.0
    b_39.orders[-1]["filled_shares"] = 20000
    b_39.orders[-1]["fill_amt"] = 180000.0
    b_39.orders[-1]["frozen_cash"] = 1800000.0
    tick_at(m_39, c_39, 2026, 12, 2, 9, 30, 2)
    assert m_39._G_STATE["basket_broker_holds_pi"] is True
    assert sl_39b["cash_freeze_pending"]
    record("V24_39", "V2.4-R25-Chase5PctAndMultiTickPI", "chase_mode 5% guard subtracts filled_amt_acc & holds_pi=None heals to True on 2nd PI tick")

    # V24_40: Reverse-chronological ORDER sorting with unpadded/ms m_strInsertTime & missing InsertDate
    b_40 = MockBroker(avail_cash=100000.0)
    orig_gtd_40 = b_40.get_trade_detail_data
    def gtd_40(acc, tp, dtype):
        if dtype == "ORDER":
            return [
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=56, m_strOrderSysID="O4", m_strRemark="V23_SEMI_AUTO_B",
                        m_strOptName="限价买入", m_nVolumeTraded=200, m_nVolumeTotalOriginal=200, m_dLimitPrice=10.6,
                        m_dTradedPrice=10.6, m_dTradeAmount=2120.0, m_strInsertDate="", m_strInsertTime="10:5:1"),
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=53, m_strOrderSysID="O3", m_strRemark="V23_SEMI_AUTO_B",
                        m_strOptName="限价买入", m_nVolumeTraded=300, m_nVolumeTotalOriginal=500, m_dLimitPrice=10.5,
                        m_dTradedPrice=10.5, m_dTradeAmount=3150.0, m_strInsertDate="20261202", m_strInsertTime="10:00:01"),
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=56, m_strOrderSysID="O2", m_strRemark="V23_SEMI_AUTO_B_CH",
                        m_strOptName="限价买入", m_nVolumeTraded=600, m_nVolumeTotalOriginal=600, m_dLimitPrice=10.2,
                        m_dTradedPrice=10.2, m_dTradeAmount=6120.0, m_strInsertDate="20261202", m_strInsertTime="93005800"),
                MockObj(m_strInstrumentID="000158", m_nOrderStatus=53, m_strOrderSysID="O1", m_strRemark="V23_SEMI_AUTO_B",
                        m_strOptName="限价买入", m_nVolumeTraded=400, m_nVolumeTotalOriginal=1000, m_dLimitPrice=10.0,
                        m_dTradedPrice=10.0, m_dTradeAmount=4000.0, m_strInsertDate="20261202", m_strInsertTime="9:30:05.5"),
            ]
        return orig_gtd_40(acc, tp, dtype)
    b_40.get_trade_detail_data = gtd_40
    m_40, _c_40, _ = load_executor(b_40, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ", "BUY_TRIGGER_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    rst_40 = m_40._inspect_buy_restart_state("000158.SZ", m_40.BUY_TAG)
    assert rst_40["prior_batch_cnt"] == 3 and rst_40["prior_sh"] == 1500
    assert m_40._parse_order_insert_ts(MockObj(m_strInsertDate="20261202", m_strInsertTime="93005123"))[1] < m_40._parse_order_insert_ts(MockObj(m_strInsertDate="20261202", m_strInsertTime="100000000"))[1]
    assert m_40._parse_order_insert_ts(MockObj(m_strInsertDate="20261202", m_strInsertTime="93005"))[1] < m_40._parse_order_insert_ts(MockObj(m_strInsertDate="20261202", m_strInsertTime="100001"))[1]
    record("V24_40", "V2.4-R25-InsertTimeMixedFormats", "Mixed 9:30:05.5, 93005800, 93005123, 10:00:01 & 10:5:1 with missing InsertDate sort exact")

    # V24_41: Cross-lunch (11:29:59 -> 13:00:00) + -60s NTP rollback on BREAKOUT 3s chase & Sell 12s chase
    b_41 = MockBroker(avail_cash=100000.0, freeze_buy_cash=True, enforce_cage=True)
    b_41.set_tick("000158.SZ", 10.05, open_px=9.80, ask1=10.05, prev_close=9.80)
    m_41, c_41, _ = load_executor(b_41, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_CANCEL_HHMM": 1455,
    }, init_dt=(2026, 12, 2, 11, 29, 59))
    tick_at(m_41, c_41, 2026, 12, 2, 11, 29, 59)  # Sends order @ 11:29:59 (tsec=41399)
    assert len(b_41.orders) == 1
    b_41.set_tick("000158.SZ", 10.45, open_px=9.80, ask1=10.45, prev_close=9.80)
    tick_at(m_41, c_41, 2026, 12, 2, 13, 0, 0)  # Cross-lunch +1s trading elapsed -> must NOT chase yet!
    assert b_41.orders[0]["status"] == 50
    tick_at(m_41, c_41, 2026, 12, 2, 13, 0, 1)  # +2s trading elapsed -> must NOT chase yet!
    assert b_41.orders[0]["status"] == 50
    tick_at(m_41, c_41, 2026, 12, 2, 13, 0, 2)  # +3s trading elapsed -> triggers BREAKOUT 3s chase!
    assert b_41.orders[0]["status"] == 54
    record("V24_41", "V2.4-R25-CrossLunchExact3s", "Cross-lunch 11:29:59->13:00:00 folds lunch cleanly & triggers BREAKOUT chase at exact 3s")

    # =========================================================================
    # V24_42 - V24_45: Round-26 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_42: (42a) Chase finish via swap_final_sent/BUY_MAX_CASH resets chase_mode & filled_amt_acc (zero double-count);
    # (42b) Full 3-batch BREAKOUT rolling lifecycle (Batch 1 normal -> Batch 2 chase_mode -> Batch 3 normal).
    exp_ch_amt_38 = chase_38a[0]["shares"] * 10.25
    b_38.fill_order(chase_38a[0]["oid"], 10.25)  # Complete chase_38a
    tick_at(m_38, c_38, 2026, 12, 2, 9, 30, 5)
    sl_38a = m_38._G_STATE["buy_basket"]["300085.SZ"]
    assert sl_38a["done"] and (not sl_38a["sent"]) and (not sl_38a["chase_mode"]) and sl_38a["filled_amt_acc"] == 0.0
    exp_tot_38 = 15000.0 + exp_ch_amt_38
    assert abs(sl_38a["swap_filled_amt"] - exp_tot_38) < 1e-6
    assert abs(m_38._slot_spent_gross_for_conservation(sl_38a) - exp_tot_38) < 1e-6
    assert abs(m_38._slot_live_spent_gross("300085.SZ", sl_38a) - exp_tot_38) < 1e-6

    # (42b) 3-batch BREAKOUT rolling lifecycle: Batch 1 (20k) -> Batch 2 (10k partial + 10.5k chase) -> Batch 3 (15k)
    b_42 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_42.set_position("000525.SZ", 6000, 6000)
    b_42.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_42.set_tick("000158.SZ", 10.00, open_px=9.80, ask1=10.00, prev_close=9.80)
    m_42, c_42, _ = load_executor(b_42, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000158.SZ",
        "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.78, "BUY_CASH_RATIO": 0.995,
        "BUY_SWAP_INCREMENTAL": True, "BUY_SWAP_MIN_SLICE_CASH": 10000.0, "BUY_BREAKOUT_CHASE_ONCE": True,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    tick_at(m_42, c_42, 2026, 12, 2, 9, 30, 0)  # Sends sell 000525
    b_42.fill_order(b_42.orders[0]["oid"], 10.00, partial_shares=2000)  # +20,000 proceeds (4000 old sh left)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 31, 0)  # Batch 1 buy sent
    ord_42_b1 = [o for o in b_42.orders if o["code"] == "000158.SZ"][-1]
    b_42.fill_order(ord_42_b1["oid"], 10.00)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 31, 2)  # Completes Batch 1
    sl_42 = m_42._G_STATE["buy_single"]
    exp_b1 = ord_42_b1["fill_amt"]
    assert sl_42["swap_batch_cnt"] == 1 and abs(sl_42["swap_filled_amt"] - exp_b1) < 1e-6 and sl_42["filled_amt_acc"] == 0.0
    # Batch 2: +22,000 proceeds -> buys Batch 2, partial fills 1000sh (10k), triggers 3s chase!
    b_42.fill_order(b_42.orders[0]["oid"], 10.00, partial_shares=2200)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 32, 0)
    ord_42_b2 = [o for o in b_42.orders if o["code"] == "000158.SZ"][-1]
    b_42.fill_order(ord_42_b2["oid"], 10.00, partial_shares=1000)
    b_42.set_tick("000158.SZ", 10.50, open_px=9.80, ask1=10.50, prev_close=9.80)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 32, 3)  # Triggers BREAKOUT 3s chase -> chase_pending
    tick_at(m_42, c_42, 2026, 12, 2, 9, 32, 4)  # Enters chase_mode & sends BUY_CHASE_TAG
    ord_42_ch = [o for o in b_42.orders if o["code"] == "000158.SZ" and o["tag"] == "V23_SEMI_AUTO_B_CH"][-1]
    assert sl_42["chase_mode"] and abs(sl_42["filled_amt_acc"] - 10000.0) < 1e-6
    b_42.fill_order(ord_42_ch["oid"], 10.50)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 32, 6)  # Completes Batch 2
    exp_b2 = exp_b1 + 10000.0 + ord_42_ch["fill_amt"]
    assert sl_42["swap_batch_cnt"] == 2 and (not sl_42["chase_mode"]) and sl_42["filled_amt_acc"] == 0.0
    assert abs(sl_42["swap_filled_amt"] - exp_b2) < 1e-6
    # Batch 3: remaining 1800sh sells -> Batch 3 buys cleanly without double-counting Batch 2's filled_amt_acc!
    b_42.fill_order(b_42.orders[0]["oid"], 10.00)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 33, 0)
    ord_42_b3 = [o for o in b_42.orders if o["code"] == "000158.SZ"][-1]
    b_42.fill_order(ord_42_b3["oid"], 10.50)
    tick_at(m_42, c_42, 2026, 12, 2, 9, 33, 2)
    exp_tot = exp_b2 + ord_42_b3["fill_amt"]
    assert sl_42["done"] and sl_42["swap_batch_cnt"] == 3 and (not sl_42["chase_mode"]) and sl_42["filled_amt_acc"] == 0.0
    assert abs(m_42._slot_spent_gross_for_conservation(sl_42) - exp_tot) < 1e-6
    assert abs(m_42._slot_live_spent_gross("000158.SZ", sl_42) - exp_tot) < 1e-6
    record("V24_42", "V2.4-R26-ChaseFinishAnd3Batch", "Chase done clears filled_amt_acc & 3-batch BREAKOUT rolling conservation exact")

    # V24_43: 3-leg basket where Leg 1 enters chase_pending (refunded cash) on same tick Leg 3 retries 57 -> Leg 3 stays <= 1/3!
    b_43 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True)
    b_43.set_position("000525.SZ", 9000, 9000)
    b_43.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_43.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_43.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_43.set_tick("688502.SH", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    m_43, c_43, _ = load_executor(b_43, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 10.00, "zt": 12.00},
            "300461.SZ": {"open": 20.00, "zt": 24.00},
            "688502.SH": {"open": 30.00, "zt": 36.00},
        },
    }, init_dt=(2026, 12, 2, 9, 25, 45))
    tick_at(m_43, c_43, 2026, 12, 2, 9, 26, 0)
    b_43.fill_order(b_43.orders[0]["oid"], 10.00)  # +90,000 proceeds before 09:30 -> 30k/leg
    tick_at(m_43, c_43, 2026, 12, 2, 9, 27, 0)
    tick_at(m_43, c_43, 2026, 12, 2, 9, 27, 5)
    ord_43_3 = [o for o in b_43.orders if o["code"] == "688502.SH"][0]
    # Simulate 688502 getting 57 reject at 09:30:00 (retries at 09:30:02/03), while 300085 triggers Insurance B at 09:30:03!
    b_43.avail_cash += ord_43_3["frozen_cash"]
    ord_43_3["frozen_cash"] = 0.0
    ord_43_3["status"] = 57
    b_43.set_tick("300085.SZ", 10.25, open_px=10.00, ask1=10.25, prev_close=10.00)
    tick_at(m_43, c_43, 2026, 12, 2, 9, 30, 3)  # 300085 cancels -> chase_pending AND 688502 retries!
    ord_43_3_r = [o for o in b_43.orders if o["code"] == "688502.SH"][-1]
    assert ord_43_3_r["shares"] * ord_43_3_r["limit_px"] <= 30000.0, "Leg 3 overbought past 1/3 while Leg 1 in chase_pending!"
    tick_at(m_43, c_43, 2026, 12, 2, 9, 30, 4)  # 300085 exits chase_pending & sends chase order!
    ch_43_1 = [o for o in b_43.orders if o["code"] == "300085.SZ" and o["tag"] == "V23_SEMI_AUTO_B_CH"]
    assert len(ch_43_1) == 1 and (ch_43_1[0]["shares"] * ch_43_1[0]["limit_px"]) >= 25000.0
    record("V24_43", "V2.4-R26-ChasePending3Leg1N", "3-leg basket chase_pending cancel refund never inflates sibling 1/3 budget")

    # V24_44: (44a) Non-rolling basket restart pre_filled_amt cleared on _finalize_buy_slot_stop;
    # (44b) DRY_RUN=True _finalize_buy_slot_stop never calls get_trade_detail_data.
    b_44 = MockBroker(avail_cash=40000.0, freeze_buy_cash=True, enforce_cage=True)
    b_44.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_44.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_44.orders.extend([
        {"oid": "O44_PRE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 1000,
         "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0},
        {"oid": "O44_CH", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.20, "shares": 1000, "filled_shares": 0,
         "tag": "V23_SEMI_AUTO_B_CH", "status": 50, "hhmmss": 93003, "reject_reason": "", "frozen_cash": 10200.0},
    ])
    m_44, c_44, _ = load_executor(b_44, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 4))
    sl_44a = m_44._get_buy_slot("300085.SZ", is_basket=True)
    sl_44b = m_44._get_buy_slot("300461.SZ", is_basket=True)
    sl_44b["done"] = True
    tick_at(m_44, c_44, 2026, 12, 2, 9, 30, 5)  # Adopts 300085 with pre_filled_amt=10000, live_rem=10200
    assert abs(sl_44a["pre_filled_amt"] - 10000.0) < 1e-6
    b_44.orders[1]["status"] = 54
    for _ei in range(5):
        m_44.orderError_callback(c_44, MockObj(orderCode="300085.SZ", opType=23, userOrderId="V23_SEMI_AUTO_B_CH"), "async err")
    assert sl_44a["done"] and sl_44a["pre_filled_amt"] == 0.0 and abs(sl_44a["committed_cash"] - 10000.0) < 1e-6
    # Now unlock 300461 -> its budget MUST be 1/2 of (40000 + 10200 + 10000 = 60200) -> <= 30100 (never double-counts 10000!)
    b_44.avail_cash += 10200.0
    sl_44b["done"] = False
    m_44._G_STATE["basket_total_budget"] = 0.0
    m_44._G_STATE["basket_ref_avail"] = 0.0
    tick_at(m_44, c_44, 2026, 12, 2, 9, 30, 8)
    ord_44b = [o for o in b_44.orders if o["code"] == "300461.SZ"][-1]
    assert ord_44b["shares"] * ord_44b["limit_px"] <= 30100.0

    # (44b) DRY_RUN=True _finalize_buy_slot_stop never calls get_trade_detail_data
    b_44d = MockBroker(avail_cash=100000.0)
    gtd_calls_44d = {"cnt": 0}
    orig_gtd_44d = b_44d.get_trade_detail_data
    def gtd_44d(acc, tp, dtype):
        gtd_calls_44d["cnt"] += 1
        return orig_gtd_44d(acc, tp, dtype)
    b_44d.get_trade_detail_data = gtd_44d
    m_44d, c_44d, _ = load_executor(b_44d, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0,
    }, init_dt=(2026, 12, 2, 10, 30, 0))
    cnt_before_44d = gtd_calls_44d["cnt"]
    m_44d._finalize_buy_slot_stop(m_44d._G_STATE["buy_single"], "canceled", stock_code="000158.SZ")
    assert gtd_calls_44d["cnt"] == cnt_before_44d
    record("V24_44", "V2.4-R26-PreFilledAmtAndDryStop", "Non-rolling pre_filled_amt clears on stop & DRY_RUN stop skips get_trade_detail_data")

    # V24_45: (45a) _parse_order_insert_ts handles invalid/negative inputs cleanly without exceptions;
    # (45b) holds_pi aligns d_new_pi across old PI leg exit & ok_e=False prevents last_fz/last_bs snapshot tearing.
    for bad_ts in (None, "", "   ", "abc", "-93005", -93005, "2026-12-02 -100", "::", "..", "99:99:99", "250000", 0):
        ok_bt, _key_bt = m_44._parse_order_insert_ts(MockObj(m_strInsertDate="", m_strInsertTime=bad_ts))
        assert ok_bt is False, "Expected False for invalid ts: {0}".format(repr(bad_ts))
    assert m_44._parse_order_insert_ts(None)[0] is False

    # (45b) Old PI order exits -> new_pi drops -> basket_last_new_pi syncs to 0 -> next PI order +10k triggers holds_pi=True;
    # plus transient ok_e=False resets basket_last_frozen_q=None so last_fz/last_bs never tear!
    b_45 = MockBroker(avail_cash=0.0, freeze_buy_cash=True, enforce_cage=True, pre_freeze_fee_rate=0.0)
    b_45.set_position("000525.SZ", 15000, 15000)
    b_45.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_45.set_tick("300085.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_45.set_tick("300461.SZ", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    frz_45 = {"pi_extra": 0.0, "fail_order_once": False}
    orig_gtd_45 = b_45.get_trade_detail_data
    def gtd_45(acc, tp, dtype):
        if dtype == "ORDER" and frz_45["fail_order_once"]:
            frz_45["fail_order_once"] = False
            return None
        res = orig_gtd_45(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = frz_45["pi_extra"] + sum(
                float(o.get("frozen_cash", 0.0) or 0.0)
                for o in b_45.orders
                if o["side"] == "BUY" and o["status"] in (48, 49, 50, 51, 52, 55, 255)
            )
        return res
    b_45.get_trade_detail_data = gtd_45
    orig_pass_45 = b_45.passorder
    lag_45 = {"ord_b": None}
    def pass_45(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        if op_type == 23 and stock_code == "300461.SZ" and lag_45["ord_b"] is None:
            b_45.freeze_buy_cash = False
            oid = orig_pass_45(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
            b_45.freeze_buy_cash = True
            lag_45["ord_b"] = b_45.orders[-1]
            return oid
        return orig_pass_45(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
    b_45.passorder = pass_45
    m_45, c_45, _ = load_executor(b_45, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 20.00, "zt": 24.00}, "300461.SZ": {"open": 30.00, "zt": 36.00}},
    })
    tick_at(m_45, c_45, 2026, 12, 2, 9, 26, 0)
    b_45.fill_order(b_45.orders[0]["oid"], 10.00, partial_shares=2000)
    tick_at(m_45, c_45, 2026, 12, 2, 9, 30, 0)
    assert m_45._G_STATE["buy_basket"]["300461.SZ"]["cash_freeze_pending"]
    # Manual PI order gains +10k PI (still masked by opaque=-10k? No, set pi_extra=10k and simulate partial fill)
    b_45.orders.append({
        "oid": "ORD_MAN_45A", "code": "600000.SH", "c6": "600000", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 10000,
        "fill_amt": 90000.0, "tag": "MAN45A", "status": 55, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 1900000.0,
    })
    # Broker holds PI on tick 1? Wait: hold pi_extra=0 (no PI held yet -> pf_streak=1, last_new_pi=10k)
    tick_at(m_45, c_45, 2026, 12, 2, 9, 30, 1)
    assert abs(m_45._G_STATE["basket_last_new_pi"] - 10000.0) < 1e-6
    # Now ORD_MAN_45A fills completely (status 56 -> exits!) so new_pi drops to 0.0 -> last_new_pi MUST drop to 0.0!
    b_45.orders[-1]["status"] = 56
    b_45.orders[-1]["frozen_cash"] = 0.0
    tick_at(m_45, c_45, 2026, 12, 2, 9, 30, 2)
    assert abs(m_45._G_STATE["basket_last_new_pi"]) < 1e-6
    # Now a new manual order gets +10k PI with broker holding +10k PI -> d_new_pi=+10k matches net_delta=+10k -> holds_pi=True!
    b_45.orders.append({
        "oid": "ORD_MAN_45B", "code": "600001.SH", "c6": "600001", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 100000, "filled_shares": 10000,
        "fill_amt": 90000.0, "tag": "MAN45B", "status": 55, "hhmmss": 93003, "reject_reason": "", "frozen_cash": 900000.0,
    })
    frz_45["pi_extra"] = 10000.0
    tick_at(m_45, c_45, 2026, 12, 2, 9, 30, 3)
    assert m_45._G_STATE["basket_broker_holds_pi"] is True
    # Also verify ok_e=False at end-of-tick resets basket_last_frozen_q to None (no snapshot tearing)
    m_45._G_STATE["basket_last_frozen_q"] = 999999.0
    orig_det_45 = m_45._calc_basket_frozen_breakdown_detail
    m_45._calc_basket_frozen_breakdown_detail = lambda codes: (0.0, 0.0, 0.0, 0.0, False)
    try:
        tick_at(m_45, c_45, 2026, 12, 2, 9, 30, 4)
    finally:
        m_45._calc_basket_frozen_breakdown_detail = orig_det_45
    assert m_45._G_STATE["basket_last_frozen_q"] is None
    record("V24_45", "V2.4-R26-InsertTimeEdgeAndPISync", "Invalid/negative InsertTime rejected safely & holds_pi + snapshot sync exact")

    # =========================================================================
    # V24_46 - V24_49: Round-27 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_46: (46a) Non-rolling basket restart adopts non-chase live order (chase_mode=False) + 5x orderError stop
    # sets sent=False, done=True -> sibling leg still counts stopped leg committed_cash (stays <= 1/2, zero 100% overbuy);
    # (46b) Partial stop query (0 < f_amt < pre_filled_amt) reconciles pre_filled_amt -= f_amt (zero double-count).
    b_46a = MockBroker(avail_cash=40000.0, freeze_buy_cash=True, enforce_cage=True)
    b_46a.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_46a.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_46a.orders.extend([
        {"oid": "O46_PRE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 1000,
         "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0},
        {"oid": "O46_LIVE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.20, "shares": 1000, "filled_shares": 0,
         "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93003, "reject_reason": "", "frozen_cash": 10200.0},
    ])
    m_46a, c_46a, _ = load_executor(b_46a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 4))
    sl_46a1 = m_46a._get_buy_slot("300085.SZ", is_basket=True)
    sl_46a2 = m_46a._get_buy_slot("300461.SZ", is_basket=True)
    sl_46a2["done"] = True
    tick_at(m_46a, c_46a, 2026, 12, 2, 9, 30, 5)  # Adopts non-chase live order: chase_mode=False, pre_filled_amt=10k
    assert (not sl_46a1["chase_mode"]) and abs(sl_46a1["pre_filled_amt"] - 10000.0) < 1e-6
    b_46a.orders[1]["status"] = 54
    for _ei in range(5):
        m_46a.orderError_callback(c_46a, MockObj(orderCode="300085.SZ", opType=23, userOrderId="V23_SEMI_AUTO_B"), "async err")
    assert sl_46a1["done"] and (not sl_46a1["sent"]) and (not sl_46a1["chase_mode"])
    assert sl_46a1["pre_filled_amt"] == 0.0 and abs(sl_46a1["committed_cash"] - 10000.0) < 1e-6
    b_46a.avail_cash += 10200.0
    sl_46a2["done"] = False
    m_46a._G_STATE["basket_total_budget"] = 0.0
    m_46a._G_STATE["basket_ref_avail"] = 0.0
    tick_at(m_46a, c_46a, 2026, 12, 2, 9, 30, 8)
    ord_46a2 = [o for o in b_46a.orders if o["code"] == "300461.SZ"][-1]
    assert ord_46a2["shares"] * ord_46a2["limit_px"] <= 30100.0, "Non-chase stopped leg omitted! Sibling overbought: {0}".format(ord_46a2["shares"] * ord_46a2["limit_px"])

    # (46b) Partial stop query (0 < f_amt=4000 < pre_filled_amt=10000) keeps sum exact = 10,000
    sl_46b = m_46a._new_buy_slot()
    sl_46b["pre_filled_amt"] = 10000.0
    b_46b = MockBroker(avail_cash=40000.0, freeze_buy_cash=True, enforce_cage=True)
    b_46b.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_46b.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_46b.orders.append({
        "oid": "O46B_1", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 400, "filled_shares": 400,
        "fill_px": 10.00, "fill_amt": 4000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    m_46b, c_46b, _ = load_executor(b_46b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 5))
    sl_46b = m_46b._get_buy_slot("300085.SZ", is_basket=True)
    sl_46b["pre_filled_amt"] = 10000.0
    sl_46b["sent"] = True
    m_46b._finalize_buy_slot_stop(sl_46b, "done", stock_code="300085.SZ")
    assert abs(sl_46b["committed_cash"] - 4000.0) < 1e-6 and abs(sl_46b["pre_filled_amt"] - 6000.0) < 1e-6
    b_46b.avail_cash = 50200.0
    tick_at(m_46b, c_46b, 2026, 12, 2, 9, 30, 6)
    ord_46b2 = [o for o in b_46b.orders if o["code"] == "300461.SZ"][-1]
    assert ord_46b2["shares"] * ord_46b2["limit_px"] <= 30100.0
    record("V24_46", "V2.4-R27-NonChaseStopAndPreFillReconcile", "Non-chase stopped leg & partial f_amt < pre_filled_amt conserve exact 1/N")

    # V24_47: (47a) Non-rolling restart chase_pending exit reconciles pre_filled_amt=0;
    # (47b) Non-rolling 53 partial fill on live order preserves exact filled cash in committed_cash & 1/N.
    b_47 = MockBroker(avail_cash=40000.0, freeze_buy_cash=True, enforce_cage=True)
    b_47.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_47.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_47.orders.extend([
        {"oid": "O47_PRE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 1000,
         "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0},
        {"oid": "O47_LIVE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.20, "shares": 1000, "filled_shares": 0,
         "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 10200.0},
    ])
    m_47, c_47, _ = load_executor(b_47, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 1))
    sl_47a = m_47._get_buy_slot("300085.SZ", is_basket=True)
    sl_47b = m_47._get_buy_slot("300461.SZ", is_basket=True)
    sl_47b["done"] = True
    tick_at(m_47, c_47, 2026, 12, 2, 9, 30, 2)  # Adopts with pre_filled_amt=10000, live_rem=10200
    # (47b) O47_LIVE fills 400sh (4080) and becomes 53 canceled -> total filled = 14080!
    b_47.fill_order("O47_LIVE", 10.20, partial_shares=400)
    b_47.orders[1]["status"] = 53
    b_47.avail_cash += b_47.orders[1]["frozen_cash"]
    b_47.orders[1]["frozen_cash"] = 0.0
    tick_at(m_47, c_47, 2026, 12, 2, 9, 30, 5)
    assert sl_47a["done"] and sl_47a["pre_filled_amt"] == 0.0 and abs(sl_47a["committed_cash"] - 14080.0) < 1e-6
    sl_47b["done"] = False
    m_47._G_STATE["basket_total_budget"] = 0.0
    m_47._G_STATE["basket_ref_avail"] = 0.0
    tick_at(m_47, c_47, 2026, 12, 2, 9, 30, 6)
    ord_47b = [o for o in b_47.orders if o["code"] == "300461.SZ"][-1]
    assert ord_47b["shares"] * ord_47b["limit_px"] <= 30100.0

    # (47a) Verify chase_pending exit reconciles pre_filled_amt=0 on a slot with pre_filled_amt=10000
    b_47c = MockBroker(avail_cash=40000.0, freeze_buy_cash=True, enforce_cage=True)
    b_47c.set_tick("300085.SZ", 10.25, open_px=10.00, ask1=10.25, prev_close=10.00)
    b_47c.orders.append({
        "oid": "O47C_1", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 1000,
        "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93003, "reject_reason": "", "frozen_cash": 0.0,
    })
    m_47c, c_47c, _ = load_executor(b_47c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 4))
    sl_47c = m_47c._get_buy_slot("300085.SZ", is_basket=True)
    sl_47c["sent"] = True
    sl_47c["chase_pending"] = True
    sl_47c["pre_bury_px"] = 10.00
    sl_47c["pre_bury_shares"] = 2000
    sl_47c["pre_bury_budget"] = 20000.0
    sl_47c["pre_filled_amt"] = 10000.0
    m_47c._check_buy_slot_health(c_47c, sl_47c, "300085.SZ", 93005, 1455, is_basket=True)
    assert sl_47c["chase_mode"] and sl_47c["pre_filled_amt"] == 0.0 and abs(sl_47c["committed_cash"] - 10000.0) < 1e-6
    record("V24_47", "V2.4-R27-ChasePendingPreFillAnd53Stop", "chase_pending exit clears pre_filled_amt & non-rolling 53 partial fill preserves committed_cash")

    # V24_48: Rolling 3-leg basket with delayed freeze (freeze_buy_cash=False) updates leg_cur_inf same-tick
    # so Leg 1 + Leg 2 never overdraft avail!
    b_48 = MockBroker(avail_cash=40000.0, freeze_buy_cash=False, enforce_cage=True)
    b_48.set_position("000525.SZ", 5000, 5000)
    b_48.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_48.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_48.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_48.set_tick("688502.SH", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_48.orders.append({
        "oid": "O48_LEG3", "code": "688502.SH", "c6": "688502", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 20.00, "shares": 1250, "filled_shares": 1250,
        "fill_px": 20.00, "fill_amt": 25000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 92700, "reject_reason": "", "frozen_cash": 0.0,
    })
    m_48, c_48, _ = load_executor(b_48, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 10.00, "zt": 12.00},
            "300461.SZ": {"open": 10.00, "zt": 12.00},
            "688502.SH": {"open": 20.00, "zt": 24.00},
        },
        "BUY_SWAP_MIN_SLICE_CASH": 10000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    # Prior sell proceeds already unlocked first tranche:
    m_48._G_STATE["buy_basket"]["300085.SZ"]["swap_batch_cnt"] = 1
    m_48._G_STATE["buy_basket"]["300461.SZ"]["swap_batch_cnt"] = 1
    m_48._G_STATE["buy_basket"]["300085.SZ"]["swap_in_progress"] = True
    m_48._G_STATE["buy_basket"]["300461.SZ"]["swap_in_progress"] = True
    # total_pool = 40000 + 25000 = 65000 -> target_per_leg = 21558.3 -> Leg 1 + Leg 2 rem = 43116 > avail (40000)!
    tick_at(m_48, c_48, 2026, 12, 2, 9, 30, 1)
    ord_48_1 = [o for o in b_48.orders if o["code"] == "300085.SZ"]
    ord_48_2 = [o for o in b_48.orders if o["code"] == "300461.SZ"]
    assert len(ord_48_1) == 1 and len(ord_48_2) == 1
    tot_48 = ord_48_1[0]["shares"] * ord_48_1[0]["limit_px"] + ord_48_2[0]["shares"] * ord_48_2[0]["limit_px"]
    assert tot_48 <= 40000.0, "Same-tick multi-leg delayed-freeze overdraft: {0} > 40000".format(tot_48)
    record("V24_48", "V2.4-R27-RollingSameTickAsyncAvail", "Same-tick multi-leg delayed freeze updates leg_cur_inf & prevents avail overdraft")

    # V24_49: (49a) Rolling chase_pending ignores transient empty ORDER glitch (keeps frozen_infl);
    # (49b) Transient start-of-tick ORDER failure (frz_brk_ok=False) + end-of-tick ok_e=True syncs basket_last_new_pi.
    b_49 = MockBroker(avail_cash=60000.0, freeze_buy_cash=True, enforce_cage=True)
    b_49.set_position("000525.SZ", 3000, 3000)
    b_49.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_49.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_49.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    m_49, c_49, _ = load_executor(b_49, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_49_1 = m_49._get_buy_slot("300085.SZ", is_basket=True)
    sl_49_1["sent"] = True
    sl_49_1["chase_pending"] = True
    sl_49_1["committed_cash"] = 30000.0
    sl_49_2 = m_49._get_buy_slot("300461.SZ", is_basket=True)
    sl_49_2["sent"] = True
    sl_49_2["cash_freeze_pending"] = True
    sl_49_2["pending_freeze_amt"] = 10000.0
    # Empty ORDER glitch during chase_pending must preserve basket_wave_ref_avail = avail + 30000 = 90000!
    orig_gtd_49 = b_49.get_trade_detail_data
    b_49.get_trade_detail_data = lambda acc, tp, dtype: [] if dtype == "ORDER" else orig_gtd_49(acc, tp, dtype)
    m_49._check_buy_basket_rolling(c_49, ["300085.SZ", "300461.SZ"], {}, 93005, False, True)
    assert abs(m_49._G_STATE["basket_wave_ref_avail"] - 90000.0) < 1e-6

    # (49b) Start-of-tick frz_brk_ok=False + end-of-tick ok_e=True syncs basket_last_new_pi!
    b_49.get_trade_detail_data = orig_gtd_49
    b_49.orders.append({
        "oid": "ORD_MAN_49", "code": "600000.SH", "c6": "600000", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 10000,
        "fill_amt": 90000.0, "tag": "MAN49", "status": 55, "hhmmss": 93006, "reject_reason": "", "frozen_cash": 1900000.0,
    })
    m_49._G_STATE["basket_frz_ref_pi"] = 0.0
    m_49._G_STATE["basket_last_new_pi"] = 0.0
    orig_det_49 = m_49._calc_basket_frozen_breakdown_ex
    call_49 = {"n": 0}
    def det_49(codes_arg):
        call_49["n"] += 1
        if call_49["n"] == 1:
            return (0.0, 0.0, 0.0, 0.0, {}, False)
        return orig_det_49(codes_arg)
    m_49._calc_basket_frozen_breakdown_ex = det_49
    try:
        m_49._check_buy_basket_rolling(c_49, ["300085.SZ", "300461.SZ"], {}, 93006, False, True)
    finally:
        m_49._calc_basket_frozen_breakdown_ex = orig_det_49
    assert abs(m_49._G_STATE["basket_last_new_pi"] - 10000.0) < 1e-6
    record("V24_49", "V2.4-R27-ChasePendingGlitchAndPISync", "chase_pending empty ORDER keeps frozen_infl & end-of-tick ok_e syncs basket_last_new_pi")

    # =========================================================================
    # V24_50 - V24_52: Round-28 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_50: (50a) Non-rolling restart with pre_filled_amt + live order syncs basket_ref_avail
    # when pre_filled_amt reconciles so sibling chase/retry NEVER gets starved without resetting basket_ref_avail;
    # (50b) Same basket_ref_avail sync on _finalize_buy_slot_stop & chase_pending exit.
    b_50 = MockBroker(avail_cash=60000.0, freeze_buy_cash=True, enforce_cage=True)
    b_50.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_50.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_50.set_tick("688502.SH", 30.00, open_px=30.00, ask1=30.00, prev_close=30.00)
    b_50.orders.extend([
        {"oid": "O50_PRE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 2000,
         "fill_px": 10.00, "fill_amt": 20000.0, "tag": "V23_SEMI_AUTO_B", "status": 53, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0},
        {"oid": "O50_LIVE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 1000, "filled_shares": 0,
         "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 10000.0},
    ])
    m_50, c_50, _ = load_executor(b_50, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 10.00, "zt": 12.00},
            "300461.SZ": {"open": 20.00, "zt": 24.00},
            "688502.SH": {"open": 30.00, "zt": 36.00},
        },
    }, init_dt=(2026, 12, 2, 9, 30, 1))
    tick_at(m_50, c_50, 2026, 12, 2, 9, 30, 2)  # Adopts 300085 (pf=20k, live=10.03k) + sends 300461 & 688502 (~29.8k each)
    sl_50a = m_50._get_buy_slot("300085.SZ", is_basket=True)
    sl_50b = m_50._get_buy_slot("300461.SZ", is_basket=True)
    assert sl_50b["sent"] and abs(sl_50a["pre_filled_amt"] - 20000.0) < 1e-6
    assert abs(m_50._G_STATE["basket_ref_avail"] - 70030.0) < 1e-6
    # 300085 O_LIVE fills completely (10,000) -> pre_filled_amt reconciles 20k->0, basket_ref_avail syncs +20k!
    b_50.fill_order("O50_LIVE", 10.00)
    tick_at(m_50, c_50, 2026, 12, 2, 9, 30, 5)
    assert sl_50a["done"] and sl_50a["pre_filled_amt"] == 0.0 and abs(sl_50a["committed_cash"] - 30000.0) < 1e-6
    assert abs(m_50._G_STATE["basket_ref_avail"] - 90030.0) < 1e-6
    # 300461 gets 57 reject & retries WITHOUT resetting basket_ref_avail or basket_total_budget!
    ord_50b = [o for o in b_50.orders if o["code"] == "300461.SZ"][0]
    b_50.avail_cash += ord_50b["frozen_cash"]
    ord_50b["frozen_cash"] = 0.0
    ord_50b["status"] = 57
    tick_at(m_50, c_50, 2026, 12, 2, 9, 30, 6)
    ord_50b_r = [o for o in b_50.orders if o["code"] == "300461.SZ"][-1]
    assert ord_50b_r["shares"] * ord_50b_r["limit_px"] >= 28000.0, "300461 starved by stale basket_ref_avail! got {0}".format(ord_50b_r["shares"] * ord_50b_r["limit_px"])
    # (50b) Verify _finalize_buy_slot_stop & chase_pending exit also sync basket_ref_avail
    sl_50s = m_50._new_buy_slot()
    sl_50s["pre_filled_amt"] = 10000.0
    m_50._G_STATE["basket_ref_avail"] = 50000.0
    m_50._reconcile_pre_filled_amt(sl_50s, 4000.0)
    assert abs(sl_50s["pre_filled_amt"] - 6000.0) < 1e-6 and abs(m_50._G_STATE["basket_ref_avail"] - 54000.0) < 1e-6
    m_50._reconcile_pre_filled_amt(sl_50s, 10000.0)
    assert sl_50s["pre_filled_amt"] == 0.0 and abs(m_50._G_STATE["basket_ref_avail"] - 60000.0) < 1e-6
    record("V24_50", "V2.4-R28-BasketRefAvailPreFillSync", "Reconciling pre_filled_amt syncs basket_ref_avail so sibling legs never starve")

    # V24_51: Rolling same-tick pending freeze clear + new small delayed-freeze leg refreshes basket_frz_ref_base_map
    b_51 = MockBroker(avail_cash=2000000.0, freeze_buy_cash=False, enforce_cage=True)
    b_51.set_position("000525.SZ", 1000, 1000)
    b_51.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_51.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_51.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    frz_51 = {"amt": 0.0}
    orig_gtd_51 = b_51.get_trade_detail_data
    def gtd_51(acc, tp, dtype):
        res = orig_gtd_51(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = frz_51["amt"]
        return res
    b_51.get_trade_detail_data = gtd_51
    m_51, c_51, _ = load_executor(b_51, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_51a = m_51._get_buy_slot("300085.SZ", is_basket=True)
    sl_51b = m_51._get_buy_slot("300461.SZ", is_basket=True)
    sl_51a["done"] = True
    sl_51b["done"] = True
    tick_at(m_51, c_51, 2026, 12, 2, 9, 30, 0)  # Places sell order for 000525.SZ
    b_51.fill_order(b_51.orders[0]["oid"], 10.00, partial_shares=600)  # +6k proceeds unlocks rolling
    sl_51a["done"] = False
    sl_51a["swap_batch_cnt"] = 1
    sl_51a["swap_in_progress"] = True
    # Tick 1: Leg 1 (300085) buys ~1,000,000 with delayed freeze (obs_rate=None)
    tick_at(m_51, c_51, 2026, 12, 2, 9, 30, 1)
    ord_51a = [o for o in b_51.orders if o["code"] == "300085.SZ"][0]
    big_amt_51 = ord_51a["shares"] * ord_51a["limit_px"]
    assert sl_51a["cash_freeze_pending"] and big_amt_51 >= 900000.0
    # Tick 2: Leg 1 freezes in m_dFrozenCash AND avail=12k; Leg 2 unlocks and sends 6,000 with delayed freeze on SAME tick!
    frz_51["amt"] = big_amt_51
    b_51.avail_cash = 8000.0
    sl_51b["done"] = False
    sl_51b["swap_batch_cnt"] = 1
    sl_51b["swap_in_progress"] = True
    sl_51b["swap_filled_amt"] = big_amt_51
    sl_51b["swap_batch_amt_base"] = big_amt_51
    tick_at(m_51, c_51, 2026, 12, 2, 9, 30, 2)
    ord_51b = [o for o in b_51.orders if o["code"] == "300461.SZ"][0]
    small_amt_51 = ord_51b["shares"] * ord_51b["limit_px"]
    assert (not sl_51a["cash_freeze_pending"]) and sl_51b["cash_freeze_pending"] and 4000.0 <= small_amt_51 <= 6000.0
    # Tick 3: Leg 2 freezes (frozen_q = big_amt + small_amt); Leg 2 MUST clear immediately (zero phantom 0.3% fee on Leg 1!)
    frz_51["amt"] = big_amt_51 + small_amt_51
    b_51.avail_cash = 8000.0 - small_amt_51
    tick_at(m_51, c_51, 2026, 12, 2, 9, 30, 3)
    assert not sl_51b["cash_freeze_pending"], "Leg 2 stuck pending due to stale basket_frz_ref_base_map!"
    record("V24_51", "V2.4-R28-SameTickClearResendBaseline", "Same-tick pending freeze clear + resend refreshes basket_frz_ref_base_map")

    # V24_52: (52a) Non-rolling restart ok_pf==False defers done=True lock till ORDER recovers;
    # (52b) Non-rolling 57 zero-fill done=True leg adds 0.0 to other_committed without harming rem_legs.
    b_52 = MockBroker(avail_cash=20000.0, freeze_buy_cash=True, enforce_cage=True)
    b_52.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_52.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_52.orders.append({
        "oid": "O52_DONE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 2000,
        "fill_px": 10.00, "fill_amt": 20000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    m_52, c_52, _ = load_executor(b_52, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 1))
    orig_insp_52 = m_52._inspect_buy_filled_progress
    m_52._inspect_buy_filled_progress = lambda sc, tg, fallback_px=0.0: (False, 0, 0.0, [])
    try:
        tick_at(m_52, c_52, 2026, 12, 2, 9, 30, 2)
    finally:
        m_52._inspect_buy_filled_progress = orig_insp_52
    sl_52a = m_52._get_buy_slot("300085.SZ", is_basket=True)
    assert (not sl_52a["done"]) and len([o for o in b_52.orders if o["code"] == "300461.SZ"]) == 0
    tick_at(m_52, c_52, 2026, 12, 2, 9, 30, 3)
    assert sl_52a["done"] and abs(sl_52a["pre_filled_amt"] - 20000.0) < 1e-6
    ord_52b = [o for o in b_52.orders if o["code"] == "300461.SZ"]
    assert len(ord_52b) == 1 and ord_52b[0]["shares"] * ord_52b[0]["limit_px"] <= 20000.0
    # (52b) 57 zero-fill done=True leg contributes 0.0 to other_committed
    sl_52c = m_52._new_buy_slot()
    sl_52c["done"] = True
    sl_52c["committed_cash"] = 0.0
    m_52._G_STATE["buy_basket"]["688502.SH"] = sl_52c
    assert abs(sum(
        m_52._safe_nonneg_float(s.get("committed_cash"), 0.0)
        for oc, s in m_52._G_STATE["buy_basket"].items()
        if oc != "300461.SZ" and (s["sent"] or s["chase_pending"] or s["chase_mode"] or s["done"]) and (not s["canceled"])
    ) - 0.0) < 1e-6
    record("V24_52", "V2.4-R28-PreFillGuardAndZeroDone", "Restart ok_pf=False defers done lock & 57 zero-fill done=True adds 0.0")

    # =========================================================================
    # V24_53 - V24_55: Round-29 Independent Adversarial Audit Regression Tests
    # =========================================================================

    # V24_53: _reconcile_pre_filled_amt tracks pre_filled_reconciled idempotently
    # so repeated cumulative calls (e.g. chase_pending partial 4000 -> chase 57 reject base_c=4000) never double-subtract!
    sl_53 = m_50._new_buy_slot()
    sl_53["pre_filled_amt"] = 10000.0
    m_50._G_STATE["basket_ref_avail"] = 50000.0
    m_50._reconcile_pre_filled_amt(sl_53, 4000.0)
    assert abs(sl_53["pre_filled_amt"] - 6000.0) < 1e-6 and abs(m_50._G_STATE["basket_ref_avail"] - 54000.0) < 1e-6
    m_50._reconcile_pre_filled_amt(sl_53, 4000.0)  # Duplicate cumulative base_c=4000 on 57/orderError must be a no-op!
    assert abs(sl_53["pre_filled_amt"] - 6000.0) < 1e-6 and abs(m_50._G_STATE["basket_ref_avail"] - 54000.0) < 1e-6
    m_50._reconcile_pre_filled_amt(sl_53, 10000.0)
    assert sl_53["pre_filled_amt"] == 0.0 and abs(m_50._G_STATE["basket_ref_avail"] - 60000.0) < 1e-6
    # Single-stock mode (basket_ref_avail==0.0) leaves basket_ref_avail untouched
    sl_53s = m_50._new_buy_slot()
    sl_53s["pre_filled_amt"] = 8000.0
    m_50._G_STATE["basket_ref_avail"] = 0.0
    m_50._reconcile_pre_filled_amt(sl_53s, 5000.0)
    assert abs(sl_53s["pre_filled_amt"] - 3000.0) < 1e-6 and m_50._G_STATE["basket_ref_avail"] == 0.0
    record("V24_53", "V2.4-R29-PreFillReconcileIdempotent", "Repeated cumulative _reconcile_pre_filled_amt never double-adds basket_ref_avail")

    # V24_54: (54a) inter_drop clears large delayed-freeze leg & refreshes basket_frz_ref_base_map before small pending leg;
    # (54b) extra_drop clears large leg while another small leg is pending & refreshes map at end of tick;
    # (54c) immediate 0-fee large leg learns basket_observed_fee_rate=0.0 even when small pending leg exists.
    b_54a = MockBroker(avail_cash=4000000.0, freeze_buy_cash=False, enforce_cage=True)
    b_54a.set_position("000525.SZ", 1000, 1000)
    b_54a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_54a.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_54a.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_54a = {"frz": 0.0, "step2_drop": False}
    orig_gtd_54a = b_54a.get_trade_detail_data
    def gtd_54a(acc, tp, dtype):
        if dtype == "ACCOUNT":
            if st_54a["step2_drop"]:
                ord_big = [o for o in b_54a.orders if o["code"] == "300085.SZ"][0]
                big_v = ord_big["shares"] * ord_big["limit_px"]
                b_54a.avail_cash = 6000.0
                st_54a["frz"] = big_v
                st_54a["step2_drop"] = False
            res = orig_gtd_54a(acc, tp, dtype)
            if res:
                res[0].m_dFrozenCash = st_54a["frz"]
            return res
        return orig_gtd_54a(acc, tp, dtype)
    b_54a.get_trade_detail_data = gtd_54a
    m_54a, c_54a, _ = load_executor(b_54a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_54a1 = m_54a._get_buy_slot("300085.SZ", is_basket=True)
    sl_54a2 = m_54a._get_buy_slot("300461.SZ", is_basket=True)
    sl_54a1["done"] = True
    sl_54a2["done"] = True
    tick_at(m_54a, c_54a, 2026, 12, 2, 9, 30, 0)
    b_54a.fill_order(b_54a.orders[0]["oid"], 10.00, partial_shares=600)
    sl_54a1["done"] = False
    sl_54a1["swap_batch_cnt"] = 1
    sl_54a1["swap_in_progress"] = True
    tick_at(m_54a, c_54a, 2026, 12, 2, 9, 30, 1)  # Leg 1 sends ~2M with delayed freeze (frz=0)
    ord_54a1 = [o for o in b_54a.orders if o["code"] == "300085.SZ"][0]
    big_amt_54a = ord_54a1["shares"] * ord_54a1["limit_px"]
    assert sl_54a1["cash_freeze_pending"] and big_amt_54a >= 1900000.0
    # Tick 2: Leg 1 freeze is still 0 at start of tick, then freezes right before Leg 2 evaluates cur_avail (inter_drop!)
    sl_54a2["done"] = False
    sl_54a2["swap_batch_cnt"] = 1
    sl_54a2["swap_in_progress"] = True
    sl_54a2["swap_filled_amt"] = big_amt_54a
    sl_54a2["swap_batch_amt_base"] = big_amt_54a
    orig_get_av_54a = m_54a._get_avail_cash
    def trig_inter_54a():
        if not sl_54a2["sent"]:
            st_54a["step2_drop"] = True
        return orig_get_av_54a()
    m_54a._get_avail_cash = trig_inter_54a
    try:
        tick_at(m_54a, c_54a, 2026, 12, 2, 9, 30, 2)
    finally:
        m_54a._get_avail_cash = orig_get_av_54a
    ord_54a2 = [o for o in b_54a.orders if o["code"] == "300461.SZ"][0]
    small_amt_54a = ord_54a2["shares"] * ord_54a2["limit_px"]
    assert (not sl_54a1["cash_freeze_pending"]) and sl_54a2["cash_freeze_pending"] and 4000.0 <= small_amt_54a <= 6000.0
    # Tick 3: Leg 2 freezes in m_dFrozenCash -> MUST clear immediately (no phantom 0.3% = ~6000 fee on Leg 1!)
    st_54a["frz"] = big_amt_54a + small_amt_54a
    b_54a.avail_cash = 6000.0 - small_amt_54a
    tick_at(m_54a, c_54a, 2026, 12, 2, 9, 30, 3)
    assert not sl_54a2["cash_freeze_pending"], "Leg 2 stuck pending after inter_drop clear of Leg 1!"

    # (54b) extra_drop clears large Leg 1 while Leg 3 (6000) is already pending -> refreshes map at end of tick!
    b_54b = MockBroker(avail_cash=4000000.0, freeze_buy_cash=False, enforce_cage=True)
    b_54b.set_position("000525.SZ", 1000, 1000)
    b_54b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_54b.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_54b.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_54b.set_tick("688502.SH", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_54b = {"frz": 0.0}
    orig_gtd_54b = b_54b.get_trade_detail_data
    def gtd_54b(acc, tp, dtype):
        res = orig_gtd_54b(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_54b["frz"]
        return res
    b_54b.get_trade_detail_data = gtd_54b
    m_54b, c_54b, _ = load_executor(b_54b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 10.00, "zt": 12.00},
            "300461.SZ": {"open": 10.00, "zt": 12.00},
            "688502.SH": {"open": 10.00, "zt": 12.00},
        },
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_54b1 = m_54b._get_buy_slot("300085.SZ", is_basket=True)
    sl_54b2 = m_54b._get_buy_slot("300461.SZ", is_basket=True)
    sl_54b3 = m_54b._get_buy_slot("688502.SH", is_basket=True)
    sl_54b1["done"] = True
    sl_54b2["done"] = True
    sl_54b3["done"] = True
    tick_at(m_54b, c_54b, 2026, 12, 2, 9, 30, 0)
    b_54b.fill_order(b_54b.orders[0]["oid"], 10.00, partial_shares=600)
    b_54b.orders.append({
        "oid": "O54B_L1", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 200000, "filled_shares": 0,
        "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 0.0,
    })
    b_54b.orders.append({
        "oid": "O54B_L3", "code": "688502.SH", "c6": "688502", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 600, "filled_shares": 0,
        "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 0.0,
    })
    sl_54b1["sent"] = True
    sl_54b1["done"] = False
    sl_54b1["swap_in_progress"] = True
    sl_54b1["committed_cash"] = 2006000.0
    sl_54b1["cash_freeze_pending"] = True
    sl_54b1["pending_freeze_amt"] = 2006000.0
    sl_54b3["sent"] = True
    sl_54b3["done"] = False
    sl_54b3["swap_in_progress"] = True
    sl_54b3["committed_cash"] = 6018.0
    sl_54b3["cash_freeze_pending"] = True
    sl_54b3["pending_freeze_amt"] = 6018.0
    b_54b.avail_cash = 2020000.0
    sl_54b2["done"] = False
    sl_54b2["swap_batch_cnt"] = 1
    sl_54b2["swap_in_progress"] = True
    sl_54b2["swap_filled_amt"] = 600000.0
    sl_54b2["swap_batch_amt_base"] = 600000.0
    orig_pass_54b = b_54b.passorder
    def pass_extra_54b(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        oid = orig_pass_54b(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
        if op_type == 23 and stock_code == "300461.SZ":
            # Leg 2 freezes immediately AND Leg 1 (2M) arrives simultaneously during send -> extra_drop clears Leg 1!
            l2_amt = shares * limit_px
            b_54b.avail_cash -= (l2_amt + 2000000.0)
            st_54b["frz"] = 2000000.0 + l2_amt
        return oid
    b_54b.passorder = pass_extra_54b
    m_54b.passorder = pass_extra_54b
    tick_at(m_54b, c_54b, 2026, 12, 2, 9, 30, 2)
    assert (not sl_54b1["cash_freeze_pending"]) and sl_54b3["cash_freeze_pending"]
    assert "O54B_L1" in m_54b._G_STATE["basket_frz_ref_base_map"]
    # Tick 3: Leg 3 (6000) freezes -> MUST clear cleanly!
    st_54b["frz"] += 6000.0
    b_54b.avail_cash -= 6000.0
    tick_at(m_54b, c_54b, 2026, 12, 2, 9, 30, 3)
    assert not sl_54b3["cash_freeze_pending"], "Leg 3 stuck pending after extra_drop clear of Leg 1!"

    # (54c) Small Leg 1 (6000) already pending when large Leg 2 (2M) freezes immediately with 0 fee -> learns obs_rate=0.0!
    b_54c = MockBroker(avail_cash=4020000.0, freeze_buy_cash=False, enforce_cage=True)
    b_54c.set_position("000525.SZ", 1000, 1000)
    b_54c.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_54c.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_54c.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_54c = {"frz": 0.0}
    orig_gtd_54c = b_54c.get_trade_detail_data
    def gtd_54c(acc, tp, dtype):
        res = orig_gtd_54c(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_54c["frz"]
        return res
    b_54c.get_trade_detail_data = gtd_54c
    m_54c, c_54c, _ = load_executor(b_54c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_54c1 = m_54c._get_buy_slot("300085.SZ", is_basket=True)
    sl_54c2 = m_54c._get_buy_slot("300461.SZ", is_basket=True)
    sl_54c1["done"] = True
    sl_54c2["done"] = True
    tick_at(m_54c, c_54c, 2026, 12, 2, 9, 30, 0)
    b_54c.fill_order(b_54c.orders[0]["oid"], 10.00, partial_shares=600)
    b_54c.orders.append({
        "oid": "O54C_L1", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 600, "filled_shares": 0,
        "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 0.0,
    })
    sl_54c1["sent"] = True
    sl_54c1["done"] = False
    sl_54c1["swap_in_progress"] = True
    sl_54c1["committed_cash"] = 6018.0
    sl_54c1["cash_freeze_pending"] = True
    sl_54c1["pending_freeze_amt"] = 6018.0
    sl_54c2["done"] = False
    sl_54c2["swap_batch_cnt"] = 1
    sl_54c2["swap_in_progress"] = True
    sl_54c2["swap_filled_amt"] = 0.0
    sl_54c2["swap_batch_amt_base"] = 0.0
    orig_pass_54c = b_54c.passorder
    def pass_imm_54c(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx):
        oid = orig_pass_54c(op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, strategy_name, quick_trade, user_order_id, ctx)
        if op_type == 23 and stock_code == "300461.SZ":
            amt_2 = shares * limit_px
            b_54c.avail_cash -= amt_2
            st_54c["frz"] = amt_2
        return oid
    b_54c.passorder = pass_imm_54c
    m_54c.passorder = pass_imm_54c
    tick_at(m_54c, c_54c, 2026, 12, 2, 9, 30, 2)
    assert m_54c._G_STATE["basket_observed_fee_rate"] == 0.0
    st_54c["frz"] += 6000.0
    b_54c.avail_cash -= 6000.0
    tick_at(m_54c, c_54c, 2026, 12, 2, 9, 30, 3)
    assert not sl_54c1["cash_freeze_pending"], "Leg 1 deadlocked by unlearned 0-fee immediate freeze on Leg 2!"
    record("V24_54", "V2.4-R29-LateClearAndZeroFeeLearning", "inter_drop/extra_drop refresh baseline & 0-fee immediate freeze learns obs_rate=0.0")

    # V24_55: Rolling restart transient ORDER failures in _check_buy_basket_rolling, _check_buy_single, & _check_buy_basket
    # (55a) Rolling basket restart has_any_b + rst[ok]==False defers without duplicate buy
    b_55a = MockBroker(avail_cash=60000.0, freeze_buy_cash=True, enforce_cage=True)
    b_55a.set_position("000525.SZ", 1000, 1000)
    b_55a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_55a.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_55a.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_55a.orders.append({
        "oid": "O55A_PRE", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 4500, "filled_shares": 4500,
        "fill_px": 10.00, "fill_amt": 45000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    m_55a, c_55a, _ = load_executor(b_55a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 1))
    orig_rst_55a = m_55a._inspect_buy_restart_state
    m_55a._inspect_buy_restart_state = lambda sc, tg: {"ok": False}
    try:
        tick_at(m_55a, c_55a, 2026, 12, 2, 9, 30, 2)
    finally:
        m_55a._inspect_buy_restart_state = orig_rst_55a
    assert len([o for o in b_55a.orders if o["code"] == "300085.SZ"]) == 1, "Duplicate order sent on rst[ok]==False!"
    tick_at(m_55a, c_55a, 2026, 12, 2, 9, 30, 3)
    assert len([o for o in b_55a.orders if o["code"] == "300085.SZ"]) == 1
    assert abs(m_55a._get_buy_slot("300085.SZ", is_basket=True)["swap_filled_amt"] - 45000.0) < 1e-6

    # (55b) Single-stock rolling restart has_any_b + rst[ok]==False never locks done=True!
    b_55b = MockBroker(avail_cash=50000.0, freeze_buy_cash=True, enforce_cage=True)
    b_55b.set_position("000525.SZ", 1000, 1000)
    b_55b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_55b.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_55b.orders.append({
        "oid": "O55B_PRE", "code": "002651.SZ", "c6": "002651", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 2000, "filled_shares": 2000,
        "fill_px": 10.00, "fill_amt": 20000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0,
    })
    m_55b, c_55b, _ = load_executor(b_55b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00,
    }, init_dt=(2026, 12, 2, 9, 30, 1))
    orig_rst_55b = m_55b._inspect_buy_restart_state
    m_55b._inspect_buy_restart_state = lambda sc, tg: {"ok": False}
    try:
        tick_at(m_55b, c_55b, 2026, 12, 2, 9, 30, 2)
    finally:
        m_55b._inspect_buy_restart_state = orig_rst_55b
    sl_55b = m_55b._get_buy_slot("002651.SZ", is_basket=False)
    assert not sl_55b["done"], "Single-stock rolling locked done=True on rst[ok]==False!"
    tick_at(m_55b, c_55b, 2026, 12, 2, 9, 30, 3)
    assert sl_55b["swap_in_progress"] and len([o for o in b_55b.orders if o["code"] == "002651.SZ"]) == 2

    # (55c) Cleared-old-pos rolling basket restart ok_ab_chk==False defers instead of locking partial leg done=True
    b_55c = MockBroker(avail_cash=60000.0, freeze_buy_cash=True, enforce_cage=True)
    b_55c.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_55c.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_55c.set_tick("300461.SZ", 20.00, open_px=20.00, ask1=20.00, prev_close=20.00)
    b_55c.orders.extend([
        {"oid": "O55C_SELL", "code": "000525.SZ", "c6": "000525", "side": "SELL", "opt_name": "限价卖出",
         "op_type": 24, "pr_type": 11, "limit_px": 10.00, "shares": 8000, "filled_shares": 8000,
         "fill_px": 10.00, "fill_amt": 80000.0, "tag": "V23_SEMI_AUTO_S", "status": 56, "hhmmss": 92600, "reject_reason": "", "frozen_cash": 0.0},
        {"oid": "O55C_B1", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
         "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 1000, "filled_shares": 1000,
         "fill_px": 10.00, "fill_amt": 10000.0, "tag": "V23_SEMI_AUTO_B", "status": 56, "hhmmss": 93000, "reject_reason": "", "frozen_cash": 0.0},
    ])
    m_55c, c_55c, _ = load_executor(b_55c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong",
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 20.00, "zt": 24.00}},
    }, init_dt=(2026, 12, 2, 9, 30, 1))
    orig_has_55c = m_55c._has_order_with_statuses_safe
    m_55c._has_order_with_statuses_safe = lambda sc, tg, st: (False, False) if st == m_55c._ACTIVE_OR_FILLED_STATUSES else orig_has_55c(sc, tg, st)
    try:
        tick_at(m_55c, c_55c, 2026, 12, 2, 9, 30, 2)
    finally:
        m_55c._has_order_with_statuses_safe = orig_has_55c
    sl_55c = m_55c._get_buy_slot("300085.SZ", is_basket=True)
    assert not sl_55c["done"], "Partial rolling leg locked done=True on ok_ab_chk==False!"
    tick_at(m_55c, c_55c, 2026, 12, 2, 9, 30, 3)
    assert sl_55c["swap_in_progress"] and len([o for o in b_55c.orders if o["code"] == "300085.SZ"]) == 2
    record("V24_55", "V2.4-R29-RollingRestartOrderFailGuards", "Rolling restart ORDER glitches defer cleanly without duplicate buys or premature done")

    # =========================================================================
    # V24_56: Round-30 Adversarial Audit Regression Test (opaque_ext catchup & BUY_TAG filter)
    # =========================================================================
    # (56a) inter_drop clears Leg 1 while opaque_ext=50,000 is active and m_dFrozenCash still lags at 50,000:
    # MUST NOT wipe basket_opaque_ext_frozen from 50k->40k or false-clear Leg 2 when Leg 1 lands (60k)!
    b_56a = MockBroker(avail_cash=14000.0, freeze_buy_cash=False, enforce_cage=True)
    b_56a.set_position("000525.SZ", 1000, 1000)
    b_56a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_56a.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_56a.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_56a = {"frz": 50000.0, "step2_avail_drop": False}
    orig_gtd_56a = b_56a.get_trade_detail_data
    def gtd_56a(acc, tp, dtype):
        if dtype == "ACCOUNT":
            if st_56a["step2_avail_drop"]:
                ord_l1 = [o for o in b_56a.orders if o["code"] == "300085.SZ"][0]
                b_56a.avail_cash -= ord_l1["shares"] * ord_l1["limit_px"]
                st_56a["step2_avail_drop"] = False
            res = orig_gtd_56a(acc, tp, dtype)
            if res:
                res[0].m_dFrozenCash = st_56a["frz"]
            return res
        return orig_gtd_56a(acc, tp, dtype)
    b_56a.get_trade_detail_data = gtd_56a
    m_56a, c_56a, _ = load_executor(b_56a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    assert abs(m_56a._G_STATE["basket_opaque_ext_frozen"] - 50000.0) < 1e-6
    sl_56a1 = m_56a._get_buy_slot("300085.SZ", is_basket=True)
    sl_56a2 = m_56a._get_buy_slot("300461.SZ", is_basket=True)
    sl_56a1["done"] = True
    sl_56a2["done"] = True
    tick_at(m_56a, c_56a, 2026, 12, 2, 9, 30, 0)
    b_56a.fill_order(b_56a.orders[0]["oid"], 10.00, partial_shares=600)
    sl_56a1["done"] = False
    sl_56a1["swap_batch_cnt"] = 1
    sl_56a1["swap_in_progress"] = True
    sl_56a2["done"] = True
    tick_at(m_56a, c_56a, 2026, 12, 2, 9, 30, 1)  # Leg 1 sends ~10,000 with delayed freeze (frz still 50,000)
    ord_56a1 = [o for o in b_56a.orders if o["code"] == "300085.SZ"][0]
    amt_56a1 = ord_56a1["shares"] * ord_56a1["limit_px"]
    assert sl_56a1["cash_freeze_pending"] and amt_56a1 >= 8000.0
    # Tick 2: Leg 1 drops in avail (inter_drop!) while m_dFrozenCash STILL lags at 50,000; Leg 2 sends ~10,000 delayed!
    sl_56a2["done"] = False
    sl_56a2["swap_batch_cnt"] = 1
    sl_56a2["swap_in_progress"] = True
    orig_av_56a = m_56a._get_avail_cash
    def trig_56a():
        if not sl_56a2["sent"]:
            st_56a["step2_avail_drop"] = True
        return orig_av_56a()
    m_56a._get_avail_cash = trig_56a
    try:
        tick_at(m_56a, c_56a, 2026, 12, 2, 9, 30, 2)
    finally:
        m_56a._get_avail_cash = orig_av_56a
    assert (not sl_56a1["cash_freeze_pending"]) and sl_56a2["cash_freeze_pending"]
    assert abs(m_56a._G_STATE["basket_opaque_ext_frozen"] - 50000.0) < 1e-6, "opaque_ext corrupted by un-landed inter_drop!"
    # Tick 3: Leg 1 delayed freeze finally hits m_dFrozenCash (50,000 + amt_56a1), Leg 2 still NOT frozen!
    st_56a["frz"] = 50000.0 + amt_56a1
    tick_at(m_56a, c_56a, 2026, 12, 2, 9, 30, 3)
    assert sl_56a2["cash_freeze_pending"], "Leg 2 false-cleared by Leg 1 delayed freeze!"
    # Tick 4: Leg 2 freeze hits m_dFrozenCash -> Leg 2 clears cleanly!
    ord_56a2 = [o for o in b_56a.orders if o["code"] == "300461.SZ"][0]
    amt_56a2 = ord_56a2["shares"] * ord_56a2["limit_px"]
    b_56a.avail_cash -= amt_56a2
    st_56a["frz"] = 50000.0 + amt_56a1 + amt_56a2
    tick_at(m_56a, c_56a, 2026, 12, 2, 9, 30, 4)
    assert not sl_56a2["cash_freeze_pending"]

    # (56b) Start-of-tick sold_delta clear (cleared_via_drop) with opaque_ext=50k & lagged m_dFrozenCash preserves opaque_ext=50k
    b_56b = MockBroker(avail_cash=14000.0, freeze_buy_cash=False, enforce_cage=True)
    b_56b.set_position("000525.SZ", 1000, 1000)
    b_56b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_56b.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_56b.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_56b = {"frz": 50000.0}
    orig_gtd_56b = b_56b.get_trade_detail_data
    def gtd_56b(acc, tp, dtype):
        res = orig_gtd_56b(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_56b["frz"]
        return res
    b_56b.get_trade_detail_data = gtd_56b
    m_56b, c_56b, _ = load_executor(b_56b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_56b1 = m_56b._get_buy_slot("300085.SZ", is_basket=True)
    sl_56b2 = m_56b._get_buy_slot("300461.SZ", is_basket=True)
    sl_56b1["done"] = True
    sl_56b2["done"] = True
    tick_at(m_56b, c_56b, 2026, 12, 2, 9, 30, 0)
    b_56b.fill_order(b_56b.orders[0]["oid"], 10.00, partial_shares=600)
    sl_56b1["done"] = False
    sl_56b1["swap_batch_cnt"] = 1
    sl_56b1["swap_in_progress"] = True
    tick_at(m_56b, c_56b, 2026, 12, 2, 9, 30, 1)  # Leg 1 sends ~10,000 delayed
    ord_56b1 = [o for o in b_56b.orders if o["code"] == "300085.SZ"][0]
    amt_56b1 = ord_56b1["shares"] * ord_56b1["limit_px"]
    # Sell order fills 200 more shares (+2k) AND Leg 1 freezes in avail (but m_dFrozenCash lags at 50k!) -> 2 ticks (>=0.9s) triggers cleared_via_drop!
    b_56b.fill_order(b_56b.orders[0]["oid"], 10.00, partial_shares=200)
    b_56b.avail_cash -= amt_56b1
    tick_at(m_56b, c_56b, 2026, 12, 2, 9, 30, 2)
    sl_56b2["done"] = False
    sl_56b2["swap_batch_cnt"] = 1
    sl_56b2["swap_in_progress"] = True
    tick_at(m_56b, c_56b, 2026, 12, 2, 9, 30, 3)  # Tick 2 (>=0.9s): sold_delta clears Leg 1, Leg 2 sends delayed!
    assert (not sl_56b1["cash_freeze_pending"]) and sl_56b2["cash_freeze_pending"]
    assert abs(m_56b._G_STATE["basket_opaque_ext_frozen"] - 50000.0) < 1e-6, "opaque_ext corrupted by sold_delta clear!"
    # Tick 4: Leg 1 hits m_dFrozenCash (60k) -> Leg 2 MUST stay pending!
    st_56b["frz"] = 50000.0 + amt_56b1
    tick_at(m_56b, c_56b, 2026, 12, 2, 9, 30, 4)
    assert sl_56b2["cash_freeze_pending"], "Leg 2 false-cleared after sold_delta!"

    # (56c) _collect_live_buy_order_keys_by_c6s ignores manual non-BUY_TAG order & require_frz_catchup checks opaque_prev with only_c6_set
    b_56b.orders.append({
        "oid": "O56C_MANUAL", "code": "300085.SZ", "c6": "300085", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 500, "filled_shares": 0,
        "tag": "MANUAL_OTHER", "status": 50, "hhmmss": 93003, "reject_reason": "", "frozen_cash": 5000.0,
    })
    keys_56c = m_56b._collect_live_buy_order_keys_by_c6s({"300085"})
    assert "O56C_MANUAL" not in keys_56c and ord_56b1["oid"] in keys_56c
    assert m_56b._sync_basket_frz_baseline_after_clear(["300085.SZ", "300461.SZ"], 50000.0, {}, 0.0, only_c6_set={"300085"}, require_frz_catchup=True) is False
    record("V24_56", "V2.4-R30-OpaqueCatchupAndBuyTagKeyFilter", "opaque_ext>0 catchup guard prevents premature baseline sync & BUY_TAG filters external keys")

    # =========================================================================
    # V24_57: Round-31 Final Convergence Audit Regression Tests
    # =========================================================================
    # (57a) Large Leg 1 (~2M) clears via inter_drop before m_dFrozenCash catches up (opaque=50k);
    # when Leg 1 + Leg 2 (~5k) later hit m_dFrozenCash, catchup syncs ref_map & prevents phantom 0.3% fee deadlock!
    b_57a = MockBroker(avail_cash=4000000.0, freeze_buy_cash=False, enforce_cage=True)
    b_57a.set_position("000525.SZ", 1000, 1000)
    b_57a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_57a.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_57a.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_57a = {"frz": 50000.0, "step2_drop": False}
    orig_gtd_57a = b_57a.get_trade_detail_data
    def gtd_57a(acc, tp, dtype):
        if dtype == "ACCOUNT":
            if st_57a["step2_drop"]:
                b_57a.avail_cash = 6000.0
                st_57a["step2_drop"] = False
            res = orig_gtd_57a(acc, tp, dtype)
            if res:
                res[0].m_dFrozenCash = st_57a["frz"]
            return res
        return orig_gtd_57a(acc, tp, dtype)
    b_57a.get_trade_detail_data = gtd_57a
    m_57a, c_57a, _ = load_executor(b_57a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_57a1 = m_57a._get_buy_slot("300085.SZ", is_basket=True)
    sl_57a2 = m_57a._get_buy_slot("300461.SZ", is_basket=True)
    sl_57a1["done"] = True
    sl_57a2["done"] = True
    tick_at(m_57a, c_57a, 2026, 12, 2, 9, 30, 0)
    b_57a.fill_order(b_57a.orders[0]["oid"], 10.00, partial_shares=600)
    sl_57a1["done"] = False
    sl_57a1["swap_batch_cnt"] = 1
    sl_57a1["swap_in_progress"] = True
    tick_at(m_57a, c_57a, 2026, 12, 2, 9, 30, 1)
    ord_57a1 = [o for o in b_57a.orders if o["code"] == "300085.SZ"][0]
    big_57a = ord_57a1["shares"] * ord_57a1["limit_px"]
    sl_57a2["done"] = False
    sl_57a2["swap_batch_cnt"] = 1
    sl_57a2["swap_in_progress"] = True
    sl_57a2["swap_filled_amt"] = big_57a
    sl_57a2["swap_batch_amt_base"] = big_57a
    orig_av_57a = m_57a._get_avail_cash
    def trig_57a():
        if not sl_57a2["sent"]:
            st_57a["step2_drop"] = True
        return orig_av_57a()
    m_57a._get_avail_cash = trig_57a
    try:
        tick_at(m_57a, c_57a, 2026, 12, 2, 9, 30, 2)
    finally:
        m_57a._get_avail_cash = orig_av_57a
    ord_57a2 = [o for o in b_57a.orders if o["code"] == "300461.SZ"][0]
    small_57a = ord_57a2["shares"] * ord_57a2["limit_px"]
    st_57a["frz"] = 50000.0 + big_57a + small_57a
    b_57a.avail_cash = 6000.0 - small_57a
    tick_at(m_57a, c_57a, 2026, 12, 2, 9, 30, 3)
    tick_at(m_57a, c_57a, 2026, 12, 2, 9, 30, 4)
    assert not sl_57a2["cash_freeze_pending"], "Leg 2 deadlocked by phantom 0.3% fee slack after catchup!"
    assert abs(m_57a._G_STATE["basket_opaque_ext_frozen"] - 50000.0) < 1e-6

    # (57b) Opaque 50k cancels to 0 while Leg 1 clears via sold_delta & Leg 2 (+Leg 3) pending;
    # Leg 2 freezes into m_dFrozenCash & avail before shrink ratchet finishes -> clears & opaque_ext reaches 0.0!
    b_57b = MockBroker(avail_cash=14000.0, freeze_buy_cash=False, enforce_cage=True)
    b_57b.set_position("000525.SZ", 1000, 1000)
    b_57b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_57b.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_57b.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_57b.set_tick("688502.SH", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_57b = {"frz": 50000.0}
    orig_gtd_57b = b_57b.get_trade_detail_data
    def gtd_57b(acc, tp, dtype):
        res = orig_gtd_57b(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_57b["frz"]
        return res
    b_57b.get_trade_detail_data = gtd_57b
    m_57b, c_57b, _ = load_executor(b_57b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 10.00, "zt": 12.00},
            "300461.SZ": {"open": 10.00, "zt": 12.00},
            "688502.SH": {"open": 10.00, "zt": 12.00},
        },
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_57b1 = m_57b._get_buy_slot("300085.SZ", is_basket=True)
    sl_57b2 = m_57b._get_buy_slot("300461.SZ", is_basket=True)
    sl_57b3 = m_57b._get_buy_slot("688502.SH", is_basket=True)
    sl_57b1["done"] = True
    sl_57b2["done"] = True
    sl_57b3["done"] = True
    tick_at(m_57b, c_57b, 2026, 12, 2, 9, 30, 0)
    b_57b.fill_order(b_57b.orders[0]["oid"], 10.00, partial_shares=600)
    sl_57b1["done"] = False
    sl_57b1["swap_batch_cnt"] = 1
    sl_57b1["swap_in_progress"] = True
    tick_at(m_57b, c_57b, 2026, 12, 2, 9, 30, 1)
    ord_57b1 = [o for o in b_57b.orders if o["code"] == "300085.SZ"][0]
    amt_57b1 = ord_57b1["shares"] * ord_57b1["limit_px"]
    b_57b.fill_order(b_57b.orders[0]["oid"], 10.00, partial_shares=200)
    b_57b.avail_cash -= amt_57b1
    tick_at(m_57b, c_57b, 2026, 12, 2, 9, 30, 2)
    st_57b["frz"] = 0.0
    sl_57b2["done"] = False
    sl_57b2["swap_batch_cnt"] = 1
    sl_57b2["swap_in_progress"] = True
    b_57b.orders.append({
        "oid": "O57B_L3", "code": "688502.SH", "c6": "688502", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 600, "filled_shares": 0,
        "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93002, "reject_reason": "", "frozen_cash": 0.0,
    })
    sl_57b3["sent"] = True
    sl_57b3["done"] = False
    sl_57b3["swap_in_progress"] = True
    sl_57b3["committed_cash"] = 6018.0
    sl_57b3["cash_freeze_pending"] = True
    sl_57b3["pending_freeze_amt"] = 6018.0
    tick_at(m_57b, c_57b, 2026, 12, 2, 9, 30, 3)
    ord_57b2 = [o for o in b_57b.orders if o["code"] == "300461.SZ"][0]
    amt_57b2 = ord_57b2["shares"] * ord_57b2["limit_px"]
    st_57b["frz"] = amt_57b1 + amt_57b2
    b_57b.avail_cash -= amt_57b2
    tick_at(m_57b, c_57b, 2026, 12, 2, 9, 30, 4)
    assert not sl_57b2["cash_freeze_pending"], "Leg 2 trapped inside opaque_ext after opaque canceled!"
    assert abs(m_57b._G_STATE["basket_opaque_ext_frozen"]) < 1e-6
    assert sl_57b3["cash_freeze_pending"]
    st_57b["frz"] += 6000.0
    b_57b.avail_cash -= 6000.0
    tick_at(m_57b, c_57b, 2026, 12, 2, 9, 30, 5)
    assert not sl_57b3["cash_freeze_pending"]

    # (57c) Multi-tick (>=0.9s) m_dFrozenCash lag after sold_delta clear with opaque=50k active
    # preserves opaque_ext=50k & NEVER false-clears Leg 2 when Leg 1 finally lands; plus BUY_CHASE_TAG key match!
    b_57c = MockBroker(avail_cash=14000.0, freeze_buy_cash=False, enforce_cage=True)
    b_57c.set_position("000525.SZ", 1000, 1000)
    b_57c.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_57c.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_57c.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_57c = {"frz": 50000.0}
    orig_gtd_57c = b_57c.get_trade_detail_data
    def gtd_57c(acc, tp, dtype):
        res = orig_gtd_57c(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_57c["frz"]
        return res
    b_57c.get_trade_detail_data = gtd_57c
    m_57c, c_57c, _ = load_executor(b_57c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_57c1 = m_57c._get_buy_slot("300085.SZ", is_basket=True)
    sl_57c2 = m_57c._get_buy_slot("300461.SZ", is_basket=True)
    sl_57c1["done"] = True
    sl_57c2["done"] = True
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 0)
    b_57c.fill_order(b_57c.orders[0]["oid"], 10.00, partial_shares=600)
    sl_57c1["done"] = False
    sl_57c1["swap_batch_cnt"] = 1
    sl_57c1["swap_in_progress"] = True
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 1)
    ord_57c1 = [o for o in b_57c.orders if o["code"] == "300085.SZ"][0]
    amt_57c1 = ord_57c1["shares"] * ord_57c1["limit_px"]
    b_57c.fill_order(b_57c.orders[0]["oid"], 10.00, partial_shares=200)
    b_57c.avail_cash -= amt_57c1
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 2)
    sl_57c2["done"] = False
    sl_57c2["swap_batch_cnt"] = 1
    sl_57c2["swap_in_progress"] = True
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 3)  # Leg 1 clears via sold_delta, Leg 2 sends delayed
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 4)
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 5)  # 2s lag before Leg 1 lands in m_dFrozenCash!
    assert abs(m_57c._G_STATE["basket_opaque_ext_frozen"] - 50000.0) < 1e-6
    st_57c["frz"] = 50000.0 + amt_57c1
    tick_at(m_57c, c_57c, 2026, 12, 2, 9, 30, 6)
    assert sl_57c2["cash_freeze_pending"], "Leg 2 false-cleared after 2-tick lag on Leg 1!"
    # Verify BUY_CHASE_TAG matches BUY_TAG filter in _collect_live_buy_order_keys_by_c6s
    b_57c.orders.append({
        "oid": "O57C_CH", "code": "300461.SZ", "c6": "300461", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 500, "filled_shares": 0,
        "tag": m_57c.BUY_CHASE_TAG, "status": 50, "hhmmss": 93006, "reject_reason": "", "frozen_cash": 0.0,
    })
    ch_keys_57c = m_57c._collect_live_buy_order_keys_by_c6s({"300085", "300461"})
    assert ord_57c1["oid"] in ch_keys_57c and "O57C_CH" in ch_keys_57c
    record("V24_57", "V2.4-R31-CatchupSyncAndOpaqueCancelClear", "Catchup sync prevents phantom 0.3% fee deadlock, multi-tick opaque erosion & opaque-cancel Leg2 trap")

    # =========================================================================
    # V24_58: Round-32 Final Convergence Audit Regression Tests
    # =========================================================================
    # (58a) 3-leg basket: opaque=50k cancels & Leg 1 lands at Tick 3 (last_fz=amt1), Leg 2 lands at Tick 4 (finishes shrink),
    # Leg 3 lands at Tick 5 -> opaque_ext MUST drop to 0.0 at Tick 4 so Leg 3 clears cleanly at Tick 5!
    b_58a = MockBroker(avail_cash=14000.0, freeze_buy_cash=False, enforce_cage=True)
    b_58a.set_position("000525.SZ", 1000, 1000)
    b_58a.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_58a.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_58a.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_58a.set_tick("688502.SH", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_58a = {"frz": 50000.0}
    orig_gtd_58a = b_58a.get_trade_detail_data
    def gtd_58a(acc, tp, dtype):
        res = orig_gtd_58a(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_58a["frz"]
        return res
    b_58a.get_trade_detail_data = gtd_58a
    m_58a, c_58a, _ = load_executor(b_58a, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ", "688502.SH"],
        "BUY_BASKET_REF": {
            "300085.SZ": {"open": 10.00, "zt": 12.00},
            "300461.SZ": {"open": 10.00, "zt": 12.00},
            "688502.SH": {"open": 10.00, "zt": 12.00},
        },
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_58a1 = m_58a._get_buy_slot("300085.SZ", is_basket=True)
    sl_58a2 = m_58a._get_buy_slot("300461.SZ", is_basket=True)
    sl_58a3 = m_58a._get_buy_slot("688502.SH", is_basket=True)
    sl_58a1["done"] = True
    sl_58a2["done"] = True
    sl_58a3["done"] = True
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 0)
    b_58a.fill_order(b_58a.orders[0]["oid"], 10.00, partial_shares=600)
    sl_58a1["done"] = False
    sl_58a1["swap_batch_cnt"] = 1
    sl_58a1["swap_in_progress"] = True
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 1)
    ord_58a1 = [o for o in b_58a.orders if o["code"] == "300085.SZ"][0]
    amt_58a1 = ord_58a1["shares"] * ord_58a1["limit_px"]
    b_58a.fill_order(b_58a.orders[0]["oid"], 10.00, partial_shares=200)
    b_58a.avail_cash -= amt_58a1
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 2)
    sl_58a2["done"] = False
    sl_58a2["swap_batch_cnt"] = 1
    sl_58a2["swap_in_progress"] = True
    b_58a.orders.append({
        "oid": "O58A_L3", "code": "688502.SH", "c6": "688502", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 600, "filled_shares": 0,
        "tag": "V23_SEMI_AUTO_B", "status": 50, "hhmmss": 93002, "reject_reason": "", "frozen_cash": 0.0,
    })
    sl_58a3["sent"] = True
    sl_58a3["done"] = False
    sl_58a3["swap_in_progress"] = True
    sl_58a3["committed_cash"] = 6018.0
    sl_58a3["cash_freeze_pending"] = True
    sl_58a3["pending_freeze_amt"] = 6018.0
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 3)  # Leg 1 clears via sold_delta; Leg 2 sends
    ord_58a2 = [o for o in b_58a.orders if o["code"] == "300461.SZ"][0]
    amt_58a2 = ord_58a2["shares"] * ord_58a2["limit_px"]
    st_58a["frz"] = amt_58a1  # Tick 4 (9:30:04): opaque canceled & Leg 1 lands FIRST (last_fz_clr=amt_58a1)
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 4)
    st_58a["frz"] = amt_58a1 + amt_58a2  # Tick 5 (9:30:05): Leg 2 freezes in avail & m_dFrozenCash
    b_58a.avail_cash -= amt_58a2
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 5)
    assert not sl_58a2["cash_freeze_pending"]
    assert abs(m_58a._G_STATE["basket_opaque_ext_frozen"]) < 1e-6, "opaque_ext stuck after staggered Leg 1 + Leg 2!"
    st_58a["frz"] += 6000.0
    b_58a.avail_cash -= 6000.0
    tick_at(m_58a, c_58a, 2026, 12, 2, 9, 30, 6)
    assert not sl_58a3["cash_freeze_pending"], "Leg 3 permanently deadlocked by stale opaque_ext!"

    # (58b) Cross-tick avail drop (Tick 3) -> m_dFrozenCash catchup (Tick 4) during opaque cancel clears Leg 2;
    # plus external avail withdrawal without frozen_q gain MUST NOT false-clear when opaque shrinks partially!
    b_58b = MockBroker(avail_cash=20000.0, freeze_buy_cash=False, enforce_cage=True)
    b_58b.set_position("000525.SZ", 1000, 1000)
    b_58b.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_58b.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_58b.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_58b = {"frz": 50000.0}
    orig_gtd_58b = b_58b.get_trade_detail_data
    def gtd_58b(acc, tp, dtype):
        res = orig_gtd_58b(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_58b["frz"]
        return res
    b_58b.get_trade_detail_data = gtd_58b
    m_58b, c_58b, _ = load_executor(b_58b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_58b1 = m_58b._get_buy_slot("300085.SZ", is_basket=True)
    sl_58b2 = m_58b._get_buy_slot("300461.SZ", is_basket=True)
    sl_58b1["done"] = True
    sl_58b2["done"] = True
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 0)
    b_58b.fill_order(b_58b.orders[0]["oid"], 10.00, partial_shares=600)
    sl_58b1["done"] = False
    sl_58b1["swap_batch_cnt"] = 1
    sl_58b1["swap_in_progress"] = True
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 1)  # Leg 1 sends delayed
    ord_58b1 = [o for o in b_58b.orders if o["code"] == "300085.SZ"][0]
    amt_58b1 = ord_58b1["shares"] * ord_58b1["limit_px"]
    # Tick 2: avail drops while frz still 50k; Tick 3-4: opaque shrinks 50k->10k without frozen_q gain -> MUST NOT false-clear!
    b_58b.avail_cash -= amt_58b1
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 2)
    assert sl_58b1["cash_freeze_pending"]
    st_58b["frz"] = 10000.0
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 3)
    assert sl_58b1["cash_freeze_pending"]
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 4)
    assert sl_58b1["cash_freeze_pending"], "External avail withdrawal false-cleared Leg 1 without frozen_q gain!"
    # Tick 5: opaque cancels (10k -> 0); Tick 6: Leg 1 (>10k!) hits m_dFrozenCash -> carry_avail_drop + shrink_ratchet_hit unlocks Leg 1!
    st_58b["frz"] = 0.0
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 5)
    st_58b["frz"] = amt_58b1
    tick_at(m_58b, c_58b, 2026, 12, 2, 9, 30, 6)
    assert not sl_58b1["cash_freeze_pending"], "Leg 1 trapped after cross-tick avail drop + m_dFrozenCash catchup!"
    assert abs(m_58b._G_STATE["basket_opaque_ext_frozen"]) < 1e-6

    # (58c) Transient ORDER failure in _collect_live_buy_order_c6_map MUST NOT wipe basket_frz_catchup_c6s!
    b_58c = MockBroker(avail_cash=4000000.0, freeze_buy_cash=False, enforce_cage=True)
    b_58c.set_position("000525.SZ", 1000, 1000)
    b_58c.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_58c.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_58c.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_58c = {"frz": 50000.0, "step2_drop": False}
    orig_gtd_58c = b_58c.get_trade_detail_data
    def gtd_58c(acc, tp, dtype):
        if dtype == "ACCOUNT":
            if st_58c["step2_drop"]:
                b_58c.avail_cash = 6000.0
                st_58c["step2_drop"] = False
            res = orig_gtd_58c(acc, tp, dtype)
            if res:
                res[0].m_dFrozenCash = st_58c["frz"]
            return res
        return orig_gtd_58c(acc, tp, dtype)
    b_58c.get_trade_detail_data = gtd_58c
    m_58c, c_58c, _ = load_executor(b_58c, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_58c1 = m_58c._get_buy_slot("300085.SZ", is_basket=True)
    sl_58c2 = m_58c._get_buy_slot("300461.SZ", is_basket=True)
    sl_58c1["done"] = True
    sl_58c2["done"] = True
    tick_at(m_58c, c_58c, 2026, 12, 2, 9, 30, 0)
    b_58c.fill_order(b_58c.orders[0]["oid"], 10.00, partial_shares=600)
    sl_58c1["done"] = False
    sl_58c1["swap_batch_cnt"] = 1
    sl_58c1["swap_in_progress"] = True
    tick_at(m_58c, c_58c, 2026, 12, 2, 9, 30, 1)
    ord_58c1 = [o for o in b_58c.orders if o["code"] == "300085.SZ"][0]
    big_58c = ord_58c1["shares"] * ord_58c1["limit_px"]
    sl_58c2["done"] = False
    sl_58c2["swap_batch_cnt"] = 1
    sl_58c2["swap_in_progress"] = True
    sl_58c2["swap_filled_amt"] = big_58c
    sl_58c2["swap_batch_amt_base"] = big_58c
    orig_av_58c = m_58c._get_avail_cash
    def trig_58c():
        if not sl_58c2["sent"]:
            st_58c["step2_drop"] = True
        return orig_av_58c()
    m_58c._get_avail_cash = trig_58c
    try:
        tick_at(m_58c, c_58c, 2026, 12, 2, 9, 30, 2)
    finally:
        m_58c._get_avail_cash = orig_av_58c
    ord_58c2 = [o for o in b_58c.orders if o["code"] == "300461.SZ"][0]
    small_58c = ord_58c2["shares"] * ord_58c2["limit_px"]
    st_58c["frz"] = 50000.0 + big_58c + small_58c
    b_58c.avail_cash = 6000.0 - small_58c
    orig_cmap_58c = m_58c._collect_live_buy_order_c6_map
    m_58c._collect_live_buy_order_c6_map = lambda c6s: ({}, False)
    try:
        tick_at(m_58c, c_58c, 2026, 12, 2, 9, 30, 3)
    finally:
        m_58c._collect_live_buy_order_c6_map = orig_cmap_58c
    assert "300085" in m_58c._G_STATE["basket_frz_catchup_c6s"], "catchup_c6s wiped on _collect_live_buy_order_c6_map failure!"
    tick_at(m_58c, c_58c, 2026, 12, 2, 9, 30, 4)
    tick_at(m_58c, c_58c, 2026, 12, 2, 9, 30, 5)
    assert not sl_58c2["cash_freeze_pending"], "Leg 2 deadlocked after transient ORDER glitch in catchup sync!"

    # (58d) No-pending-frz tick while catchup_c6s still lags behind opaque_ext=50k MUST NOT steal Leg 1 from opaque_ext!
    b_58d = MockBroker(avail_cash=14000.0, freeze_buy_cash=False, enforce_cage=True)
    b_58d.set_position("000525.SZ", 1000, 1000)
    b_58d.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_58d.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_58d.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_58d = {"frz": 50000.0}
    orig_gtd_58d = b_58d.get_trade_detail_data
    def gtd_58d(acc, tp, dtype):
        res = orig_gtd_58d(acc, tp, dtype)
        if dtype == "ACCOUNT" and res:
            res[0].m_dFrozenCash = st_58d["frz"]
        return res
    b_58d.get_trade_detail_data = gtd_58d
    m_58d, c_58d, _ = load_executor(b_58d, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_58d1 = m_58d._get_buy_slot("300085.SZ", is_basket=True)
    sl_58d2 = m_58d._get_buy_slot("300461.SZ", is_basket=True)
    sl_58d1["done"] = True
    sl_58d2["done"] = True
    tick_at(m_58d, c_58d, 2026, 12, 2, 9, 30, 0)
    b_58d.fill_order(b_58d.orders[0]["oid"], 10.00, partial_shares=600)
    sl_58d1["done"] = False
    sl_58d1["swap_batch_cnt"] = 1
    sl_58d1["swap_in_progress"] = True
    tick_at(m_58d, c_58d, 2026, 12, 2, 9, 30, 1)
    ord_58d1 = [o for o in b_58d.orders if o["code"] == "300085.SZ"][0]
    amt_58d1 = ord_58d1["shares"] * ord_58d1["limit_px"]
    b_58d.fill_order(b_58d.orders[0]["oid"], 10.00, partial_shares=200)
    b_58d.avail_cash -= amt_58d1
    tick_at(m_58d, c_58d, 2026, 12, 2, 9, 30, 2)
    tick_at(m_58d, c_58d, 2026, 12, 2, 9, 30, 3)  # Leg 1 clears via sold_delta; Leg 2 still NOT sent!
    assert not sl_58d1["cash_freeze_pending"]
    # Tick 4: has_any_pending_frz==False while m_dFrozenCash STILL 50k -> MUST preserve opaque_ext=50k!
    sl_58d2["done"] = False
    sl_58d2["swap_batch_cnt"] = 1
    sl_58d2["swap_in_progress"] = True
    tick_at(m_58d, c_58d, 2026, 12, 2, 9, 30, 4)  # Leg 2 sends delayed
    assert abs(m_58d._G_STATE["basket_opaque_ext_frozen"] - 50000.0) < 1e-6, "opaque_ext corrupted during no-pending-frz tick!"
    st_58d["frz"] = 50000.0 + amt_58d1  # Tick 5: Leg 1 finally hits m_dFrozenCash -> Leg 2 MUST stay pending!
    tick_at(m_58d, c_58d, 2026, 12, 2, 9, 30, 5)
    assert sl_58d2["cash_freeze_pending"], "Leg 2 false-cleared after no-pending-frz opaque_ext theft!"

    # (58e) Simultaneous other_ord + sell fill + transient ACCOUNT failure MUST NOT false-clear pending leg!
    b_58e = MockBroker(avail_cash=20000.0, freeze_buy_cash=False, enforce_cage=True)
    b_58e.set_position("000525.SZ", 1000, 1000)
    b_58e.set_tick("000525.SZ", 10.00, open_px=10.00, bid1=9.99, prev_close=10.00)
    b_58e.set_tick("300085.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    b_58e.set_tick("300461.SZ", 10.00, open_px=10.00, ask1=10.00, prev_close=10.00)
    st_58e = {"frz": 0.0, "fail_acct": False}
    orig_gtd_58e = b_58e.get_trade_detail_data
    def gtd_58e(acc, tp, dtype):
        if dtype == "ACCOUNT":
            if st_58e["fail_acct"]:
                return None
            res = orig_gtd_58e(acc, tp, dtype)
            if res:
                res[0].m_dFrozenCash = st_58e["frz"]
            return res
        return orig_gtd_58e(acc, tp, dtype)
    b_58e.get_trade_detail_data = gtd_58e
    m_58e, c_58e, _ = load_executor(b_58e, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000525.SZ", "SELL_PRE_CLOSE": 10.00, "SELL_0925_CUT_BELOW": 10.20,
        "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CASH_RATIO": 1.0,
        "BUY_BASKET": ["300085.SZ", "300461.SZ"],
        "BUY_BASKET_REF": {"300085.SZ": {"open": 10.00, "zt": 12.00}, "300461.SZ": {"open": 10.00, "zt": 12.00}},
        "BUY_SWAP_MIN_SLICE_CASH": 4000.0,
    }, init_dt=(2026, 12, 2, 9, 30, 0))
    sl_58e1 = m_58e._get_buy_slot("300085.SZ", is_basket=True)
    sl_58e2 = m_58e._get_buy_slot("300461.SZ", is_basket=True)
    sl_58e1["done"] = True
    sl_58e2["done"] = True
    tick_at(m_58e, c_58e, 2026, 12, 2, 9, 30, 0)
    b_58e.fill_order(b_58e.orders[0]["oid"], 10.00, partial_shares=800)
    sl_58e1["done"] = False
    sl_58e1["swap_batch_cnt"] = 1
    sl_58e1["swap_in_progress"] = True
    tick_at(m_58e, c_58e, 2026, 12, 2, 9, 30, 1)
    assert sl_58e1["cash_freeze_pending"]
    # Sell fill (+2k) + other_ord (+5k + 0.3% fee) -> avail nets -3,015, frz=+5,000
    b_58e.fill_order(b_58e.orders[0]["oid"], 10.00, partial_shares=200)
    b_58e.orders.append({
        "oid": "O58E_OTHER", "code": "601988.SH", "c6": "601988", "side": "BUY", "opt_name": "限价买入",
        "op_type": 23, "pr_type": 11, "limit_px": 10.00, "shares": 500, "filled_shares": 0,
        "tag": "MANUAL_OTHER", "status": 50, "hhmmss": 93001, "reject_reason": "", "frozen_cash": 5000.0,
    })
    b_58e.avail_cash -= 5015.0
    st_58e["frz"] = 5000.0
    tick_at(m_58e, c_58e, 2026, 12, 2, 9, 30, 2)
    assert sl_58e1["cash_freeze_pending"], "other_ord + sell fill false-cleared pending Leg 1!"
    # Transient ACCOUNT query failure MUST NOT hallucinate dropped = last_av_b - 0.0 and false-clear!
    st_58e["fail_acct"] = True
    tick_at(m_58e, c_58e, 2026, 12, 2, 9, 30, 3)
    assert sl_58e1["cash_freeze_pending"], "Transient ACCOUNT failure false-cleared pending Leg 1!"
    st_58e["fail_acct"] = False
    record("V24_58", "V2.4-R32-OpaqueShrinkCatchupAndAvailGuards", "Staggered opaque shrink, cross-tick avail drop, catchup ORDER glitch & ACCOUNT glitch guards pass")

    if not quiet:
        print("\n=== V23 SUITE SUMMARY ===")
        print("Total={0} | PASS={1} | FAIL=0".format(len(results), len(results)))
    return results


if __name__ == "__main__":
    if "--json" in sys.argv:
        _buf = io.StringIO()
        with redirect_stdout(_buf):
            res = run_all_tests(quiet=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        run_all_tests(quiet=False)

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
    def set(cls, y, m, d, hh, mm, ss):
        cls.current_dt = RealDateTime(y, m, d, hh, mm, ss)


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

    def subscribe_quote(self, code, period="tick", dividend_type="", count=0):
        self.subscribed_quotes.append((code, period, dividend_type, count))

    def subscribe_whole_quote(self, codes):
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
        def subscribe_whole_quote(self, codes):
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
    drift_ms = int((RealDateTime(2026, 12, 2, 9, 30, 0).timestamp() + 3.5) * 1000)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40, prev_close=18.48)
    b.ticks["000158.SZ"]["timetag"] = drift_ms
    out_d1 = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 0)
    assert "[CLOCK DRIFT WARNING]" in out_d1 and len(b.orders) == 1  # Warns WITHOUT blocking order!
    # Within 60s (09:30:30): throttled -> no duplicate warning
    b.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 30, 30).timestamp() + 4.0) * 1000)
    out_d2 = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 30)
    assert "[CLOCK DRIFT WARNING]" not in out_d2
    # After 60s (09:31:05): alerts again if still >2.0s drift
    b.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 31, 5).timestamp() - 3.2) * 1000)
    out_d3 = tick_at(mod, ctx, 2026, 12, 2, 9, 31, 5)
    assert "[CLOCK DRIFT WARNING]" in out_d3
    # After 60s (09:32:10) with <= 2.0s drift -> clean
    b.ticks["000158.SZ"]["timetag"] = int((RealDateTime(2026, 12, 2, 9, 32, 10).timestamp() + 0.8) * 1000)
    out_d4 = tick_at(mod, ctx, 2026, 12, 2, 9, 32, 10)
    assert "[CLOCK DRIFT WARNING]" not in out_d4
    record("R5_08", "R5-P1-3-ClockDrift", "Dynamic today run_time anchor & non-blocking [CLOCK DRIFT WARNING] (>2.0s, 60s throttle)")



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
    assert len(b_15b.orders) == 3 and b_15b.avail_cash > 8000.0  # > 6,667 eff_min dust!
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

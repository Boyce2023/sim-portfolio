#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Offline High-Fidelity QMT Sandbox & Full Strategy Matrix Audit Suite
====================================================================
Target under audit (READ-ONLY, zero modifications):
  sim-portfolio/qmt/v22_bigqmt_semi_auto_executor.py

Covers:
  - All 8 V23.0 strategies + Independent 5-Board (9 tracks total)
  - All critical execution mechanics, 2% price cage, STAR Market 200-share rule,
    09:26 pre-open queue, 10:30 VWAP, 13:45 guard, 14:30 ZhaBan, 14:55 tail sell,
    pre-TP cancel-then-sell, 12s anti-plunge chase, DtDefer, seamless swap,
    and tomorrow (2026-12-02) 4 live candidates (688592, 002197, 000525, 000158).

Strictly offline, zero yfinance, zero edits to production files.
"""

import io
import json
import math
import os
import sys
import types
from contextlib import redirect_stdout
from datetime import datetime as RealDateTime

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

EXECUTOR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v22_bigqmt_semi_auto_executor.py")
with open(EXECUTOR_PATH, "rb") as _f:
    EXECUTOR_SRC = _f.read().decode("gbk")


# ---------------------------------------------------------------------------
# High-Fidelity Mock QMT Environment
# ---------------------------------------------------------------------------

class MockObj:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class MockDateTime:
    """Controllable datetime replacement for v22_bigqmt_semi_auto_executor."""
    current_dt = RealDateTime(2026, 12, 2, 9, 26, 0)

    @classmethod
    def now(cls):
        return cls.current_dt

    @classmethod
    def set(cls, y, m, d, hh, mm, ss):
        cls.current_dt = RealDateTime(y, m, d, hh, mm, ss)


def round_half_up_2(val):
    return math.floor(val * 100.0 + 0.5) / 100.0


class MockBroker:
    """Simulates CICCWM Big QMT account, positions, orders, ticks, and A-share exchange rules."""

    def __init__(self, avail_cash=100000.0, enforce_cage=True, enforce_star200=True, reject_pre0930=False):
        self.avail_cash = float(avail_cash)
        self.enforce_cage = enforce_cage
        self.enforce_star200 = enforce_star200
        self.reject_pre0930 = reject_pre0930

        # code6 -> {"vol": int, "can_use": int}
        self.positions = {}
        # list of dicts representing QMT ORDER rows
        self.orders = []
        self.ticks = {}
        self.order_seq = 1000
        self.events = []

    def set_position(self, code, total_vol, can_use_vol=None):
        c6 = code.split(".")[0]
        if can_use_vol is None:
            can_use_vol = total_vol
        self.positions[c6] = {"vol": int(total_vol), "can_use": int(can_use_vol)}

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
                    m_strRemark=o["tag"],
                    m_strOptName=o["tag"],
                )
                for o in self.orders
            ]
        return []

    def passorder(self, op_type, order_type, account_id, stock_code, pr_type, limit_px, shares, tag, quick_trade, ctx):
        self.order_seq += 1
        oid = "ORD{0}".format(self.order_seq)
        c6 = stock_code.split(".")[0]
        now = MockDateTime.now()
        hhmmss = now.hour * 10000 + now.minute * 100 + now.second
        tk = self.ticks.get(stock_code, {})
        is_buy = (op_type == 23)
        status = 50  # 已报
        reject_reason = ""

        # Check pre-09:30 rejection option
        if self.reject_pre0930 and hhmmss < 93000:
            status = 57
            reject_reason = "pre0930_counter_reject"

        # STAR market 200-share minimum buy check
        if status != 57 and is_buy and self.enforce_star200 and c6.startswith("688") and shares < 200:
            status = 57
            reject_reason = "star_market_lt_200_shares"

        # 2% price cage check during continuous trading (or at 09:30 release for pre-queued)
        if status != 57 and self.enforce_cage and tk:
            last_px = float(tk.get("lastPrice", 0) or 0)
            ask1 = float((tk.get("askPrice") or [0])[0] or 0)
            bid1 = float((tk.get("bidPrice") or [0])[0] or 0)
            if is_buy:
                bench = ask1 if ask1 > 0 else last_px
                if bench > 0:
                    max_cage = round_half_up_2(max(bench * 1.02, bench + 0.10))
                    if limit_px > max_cage + 1e-6:
                        status = 57
                        reject_reason = "buy_cage_exceeded({0}>{1})".format(limit_px, max_cage)
            else:
                bench = bid1 if bid1 > 0 else last_px
                if bench > 0:
                    min_cage = round_half_up_2(min(bench * 0.98, bench - 0.10))
                    if limit_px < min_cage - 1e-6:
                        status = 57
                        reject_reason = "sell_cage_below({0}<{1})".format(limit_px, min_cage)

        # Freeze shares for valid sell order
        if status != 57 and (not is_buy):
            pos = self.positions.get(c6, {"vol": 0, "can_use": 0})
            if pos["can_use"] < shares:
                status = 57
                reject_reason = "insufficient_can_use"
            else:
                pos["can_use"] -= shares

        rec = {
            "oid": oid,
            "code": stock_code,
            "c6": c6,
            "side": "BUY" if is_buy else "SELL",
            "op_type": op_type,
            "pr_type": pr_type,
            "limit_px": float(limit_px),
            "shares": int(shares),
            "filled_shares": 0,
            "tag": tag,
            "status": status,
            "hhmmss": hhmmss,
            "reject_reason": reject_reason,
        }
        self.orders.append(rec)
        self.events.append(("ORDER", rec))
        return oid

    def cancel(self, oid, account_id, acc_type, ctx):
        for o in self.orders:
            if o["oid"] == oid and o["status"] in (48, 49, 50, 52, 55):
                rem = o["shares"] - o["filled_shares"]
                if o["side"] == "SELL" and rem > 0:
                    pos = self.positions.get(o["c6"])
                    if pos:
                        pos["can_use"] += rem
                o["status"] = 53 if o["filled_shares"] > 0 else 54
                self.events.append(("CANCEL", oid, o["status"]))
                return True
        return False

    def fill_order(self, oid, fill_px=None, partial_shares=None):
        for o in self.orders:
            if o["oid"] != oid or o["status"] in (54, 56, 57):
                continue
            rem = o["shares"] - o["filled_shares"]
            qty = rem if partial_shares is None else min(rem, int(partial_shares))
            px = float(fill_px if fill_px is not None else o["limit_px"])
            o["filled_shares"] += qty
            c6 = o["c6"]
            if o["side"] == "BUY":
                self.avail_cash -= qty * px
                pos = self.positions.setdefault(c6, {"vol": 0, "can_use": 0})
                pos["vol"] += qty
                # T+1: newly bought shares have can_use unchanged (0)
            else:
                self.avail_cash += qty * px
                pos = self.positions.get(c6)
                if pos:
                    pos["vol"] -= qty
            o["status"] = 56 if o["filled_shares"] >= o["shares"] else 55
            self.events.append(("FILL", oid, qty, px, o["status"]))
            return True
        return False

    def release_0925_preorders_at_0930(self):
        """Re-validate pre-09:30 queued orders against 09:30:00 opening tick cage."""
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
        self.timers = []

    def set_account(self, acc):
        self.account_id = acc

    def set_universe(self, subs):
        self.universe = list(subs)

    def run_time(self, fn_name, interval, start_dt):
        self.timers.append((fn_name, interval, start_dt))

    def get_full_tick(self, codes):
        return {c: self.broker.ticks[c] for c in codes if c in self.broker.ticks}


def load_executor(broker, overrides):
    mod = types.ModuleType("v22_exec_sandbox")
    mod.__dict__["get_trade_detail_data"] = broker.get_trade_detail_data
    mod.__dict__["passorder"] = broker.passorder
    mod.__dict__["cancel"] = broker.cancel
    exec(compile(EXECUTOR_SRC, EXECUTOR_PATH, "exec"), mod.__dict__)
    mod.__dict__["datetime"] = MockDateTime
    for k, v in overrides.items():
        setattr(mod, k, v)
    ctx = MockContextInfo(broker)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.init(ctx)
    return mod, ctx, buf


def tick_at(mod, ctx, y, m, d, hh, mm, ss):
    MockDateTime.set(y, m, d, hh, mm, ss)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.on_timer(ctx)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 24 Comprehensive Matrix Scenarios
# ---------------------------------------------------------------------------

def run_all_tests(quiet=False):
    results = []

    def record(tid, group, title, status, detail):
        # status in ("PASS", "BUG_CONFIRMED", "GAP_CONFIRMED")
        results.append({
            "id": tid,
            "group": group,
            "title": title,
            "status": status,
            "detail": detail,
        })
        if not quiet:
            print("[{0}] {1} ({2}): {3}".format(status, tid, title, detail))

    # T01: TRADE_DATE mismatch lock
    b = MockBroker(avail_cash=100000)
    b.set_tick("002651.SZ", 10.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-01", "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 0 and "DATE LOCK" in out
    record("T01", "安全铁锁", "TRADE_DATE 日期锁拦截跨日误执行", "PASS", "跨日0单拦截正常, 日志输出 DATE LOCK")

    # T02: Counter anti-duplicate order & holding check
    b = MockBroker(avail_cash=100000)
    b.set_position("002651.SZ", 1000, 0)
    b.set_tick("002651.SZ", 10.0)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02", "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0})
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)
    assert len(b.orders) == 0 and "柜台防重单拦截" in out
    record("T02", "安全铁锁", "柜台防重单与已有持仓拦截(DRY_RUN=False)", "PASS", "已有持仓时0单拦截正常")

    # T03a: 1. 一进二 Monday OPEN_DIRECT + Non-Monday BREAKOUT 11:30 cancel
    b = MockBroker(avail_cash=100000)
    b.set_tick("000525.SZ", 4.95, open_px=4.90, ask1=4.96)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18, "BUY_CANCEL_HHMM": 1130,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 35, 0)
    assert len(b.orders) == 0
    b.set_tick("000525.SZ", 5.02, open_px=4.90, high_px=5.02, ask1=5.03)
    tick_at(mod, ctx, 2026, 12, 2, 10, 45, 0)
    assert len(b.orders) == 1 and abs(b.orders[0]["limit_px"] - 5.12) <= 0.01  # round(5.03*1.018, 2) = 5.12
    record("T03a", "1.一进二", "盘中突破条件单 10:45 点火触发与 2% 笼子顶格买入", "PASS", "4.95未触发 -> 5.02触发 -> ask1*1.018=5.12元扫入")

    # T03b: 1. 一进二 11:30 timeout cancel vs premature 10:30 cancel if default forgotten
    b = MockBroker(avail_cash=100000)
    b.set_tick("000525.SZ", 4.90, open_px=4.90)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18, "BUY_CANCEL_HHMM": 1130,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 31, 0)
    assert not mod._G_STATE["buy_canceled"]
    out = tick_at(mod, ctx, 2026, 12, 2, 11, 30, 0)
    assert mod._G_STATE["buy_canceled"] and "1130" in out
    record("T03b", "1.一进二", "盘中突破单 11:30 超时自动撤单/放弃", "PASS", "10:31 仍保留监听, 11:30 自动放弃未触发买单")

    # T03c: BUG PROBE - 1. 一进二 10:30 VWAP 15-minute continuous window false-sell
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    # At 10:30:00, last=5.10 > VWAP=5.00 (should HOLD to 15:00!)
    b.set_tick("000525.SZ", 5.10, open_px=4.90, high_px=5.15, bid1=5.09, amount=50000000.0, volume=100000.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)
    assert len(b.orders) == 0
    # At 10:38:00, temporary intraday dip below VWAP (4.98 < 5.00)
    b.set_tick("000525.SZ", 4.98, open_px=4.90, high_px=5.15, bid1=4.97, amount=50000000.0, volume=100000.0)
    out = tick_at(mod, ctx, 2026, 12, 3, 10, 38, 0)
    assert len(b.orders) == 1 and "10:30破分时均线弱斩" in out
    record("T03c", "1.一进二", "[Bug复现] 10:30 VWAP 写成 10:30~10:45 15分钟连续误斩", "BUG_CONFIRMED", "10:30:00站上VWAP本应持有至尾盘, 10:38洗盘破均线被误斩(L370)")

    # T04: 1. 一进二 14:30 ZhaBan rush + false trigger when NOT sealed at 10:30
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    # Touched ZT at 09:40 (high=5.70), NOT sealed at 10:30 (last=5.55 > vwap=5.30), still unsealed at 14:30
    b.set_tick("000525.SZ", 5.55, open_px=5.20, high_px=5.70, bid1=5.54, ask1=5.55, ask1_vol=100, amount=53000000.0, volume=100000.0)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.18, "SELL_ZT_PX": 5.70,
        "SELL_1030_VWAP_CUT": True, "SELL_1430_ZHA_BAN_RUN": True, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 10, 30, 0)
    assert len(b.orders) == 0
    out = tick_at(mod, ctx, 2026, 12, 3, 14, 30, 0)
    assert len(b.orders) == 1 and "14:30炸板抢跑" in out
    record("T04", "1.一进二", "[差异复现] 14:30 炸板抢跑未校验 10:30 是否封板", "BUG_CONFIRMED", "早盘摸板但10:30未封板, 到14:30仍因high==ZT触发炸板抢跑(L378)")

    # T05: 1. 一进二 3-board+ KEEP_TRUE_YANG +2.0% immunity & 14:55 lock-out bug
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000525.SZ", 2000, 2000)
    b.set_tick("000525.SZ", 5.82, open_px=5.75, high_px=5.90, bid1=5.81, amount=58000000.0, volume=100000.0)  # > 5.70*1.02=5.81
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 5.70, "SELL_ZT_PX": 6.27,
        "SELL_1030_VWAP_CUT": False, "SELL_1430_ZHA_BAN_RUN": False,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 2.0,
    })
    out1 = tick_at(mod, ctx, 2026, 12, 4, 14, 55, 0)
    assert len(b.orders) == 0 and "免死留仓" in out1 and mod._G_STATE["sell_attempts"] == 99
    # Stock suddenly plunges to -2% at 14:56:00 (no longer true yang!)
    b.set_tick("000525.SZ", 5.58, open_px=5.75, high_px=5.90, bid1=5.57)
    tick_at(mod, ctx, 2026, 12, 4, 14, 56, 0)
    assert len(b.orders) == 0  # locked out by sell_attempts=99
    record("T05", "1.一进二", "满3板真阳>=2%免死与 [Bug] 14:55:00 一次性锁死不监控尾盘转阴", "BUG_CONFIRMED", "14:55:00真阳>=2%免死生效(L405), 但14:56跳水转阴(-2.1%)因attempts=99不再清仓(L408)")

    # T06: 2. 二进三 >+9.2% non-yizi 09:25 TP vs sealed yizi hold
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 6.62, open_px=6.62, bid1=6.61, ask1=6.62, ask1_vol=50)  # +9.42%, ZT=6.66
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 6.05, "SELL_ZT_PX": 6.66, "SELL_0925_TP_ABOVE": 6.61,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 6.5,
        "SELL_1455_MODE": "KEEP_TRUE_YANG",
    })
    out = tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 1 and "早盘极高开直接止盈" in out
    # Now verify sealed yizi open == 6.66 does NOT trigger 09:25 TP
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000716.SZ", 1000, 1000)
    b2.set_tick("000716.SZ", 6.66, open_px=6.66, bid1=6.66, ask1=0.0, ask1_vol=0)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 6.05, "SELL_ZT_PX": 6.66, "SELL_0925_TP_ABOVE": 6.61,
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 9, 26, 0)
    assert len(b2.orders) == 0
    record("T06", "2.二进三", "封三板次日 >+9.2% 非一字 09:25 止盈 vs 一字板不卖", "PASS", "+9.42%非一字09:26预埋止盈(L343), 一字涨停6.66正确豁免")

    # T07: 2. 二进三 unsealed next-day 14:55 clear vs rebound ZT hold
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 5.80, open_px=5.85, bid1=5.79)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 6.05, "SELL_ZT_PX": 6.66,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 5)
    assert len(b.orders) == 0  # Does NOT cut morning floor
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 1  # Sells at 14:55 when not ZT
    # Rebound sealed ZT at 14:55 holds
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000716.SZ", 1000, 1000)
    b2.set_tick("000716.SZ", 6.66, open_px=5.85, high_px=6.66, bid1=6.66, ask1=0.0, ask1_vol=0)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 6.05, "SELL_ZT_PX": 6.66,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 55, 0)
    assert len(b2.orders) == 0
    record("T07", "2.二进三", "未封三板次日早盘不割 + 14:55清仓 / 反包封四板继续持有", "PASS", "未封板14:55清仓, 封死涨停自动留仓切连板链")

    # T08: 2. 二进三 13:45 guard (morning +8.5% high armed, pre-13:45 holds, >=13:45 <=+6.5% sells)
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000716.SZ", 1000, 1000)
    b.set_tick("000716.SZ", 10.60, open_px=10.20, high_px=10.88, bid1=10.59)  # pre_close=10.0, touched +8.8%, now +6.0%
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000716.SZ", "SELL_STRATEGY": "s_2to3",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 6.5,
    })
    tick_at(mod, ctx, 2026, 12, 3, 11, 20, 0)
    assert mod._G_STATE["guard_armed"] and len(b.orders) == 0  # Before 13:45 must NOT sell
    out = tick_at(mod, ctx, 2026, 12, 3, 13, 45, 0)
    assert len(b.orders) == 1 and "护利线止盈触发" in out
    record("T08", "2.二进三", "13:45 护利监控 (早盘摸+8.5%武装, 13:45前不斩, >=13:45破+6.5%锁利)", "PASS", "与5分钟回测口径一致: 11:20武装不斩, 13:45:00触发护利卖出")

    # T09: 3. 三进四 BREAKOUT 10:30 cancel + 7-factor high-risk +7.0% / low-risk +5.0% guard
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("603061.SH", 24.00, open_px=24.00)  # pre=23.00 (+4.35%), trig=24.50
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "603061.SH",
        "BUY_TRIGGER_PX": 24.50, "BUY_LIMIT_PX": 25.30, "BUY_CANCEL_HHMM": 1030,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 29, 0)
    assert len(b.orders) == 0 and not mod._G_STATE["buy_canceled"]
    tick_at(mod, ctx, 2026, 12, 2, 10, 30, 0)
    assert mod._G_STATE["buy_canceled"]
    # High-risk +7.0% guard check
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("603061.SH", 1000, 1000)
    b2.set_tick("603061.SH", 10.68, open_px=10.30, high_px=10.86, bid1=10.67)  # <= 10.70 (+7.0%)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "603061.SH", "SELL_STRATEGY": "s_3to4",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 7.0,
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 13, 45, 0)
    assert len(b2.orders) == 1
    record("T09", "3.三进四", "10:30突破撤单窗 + 7因子高风+7.0% 13:45护利触发", "PASS", "10:30未触准确放弃; 13:45摸+8.6%回落+6.8%<=+7.0%护利卖出")

    # T10: 4. 四进五 E4_DtDefer (sealed DT defers -> intraday unseal sells -> next day open sells)
    b = MockBroker(avail_cash=10000.0)
    b.set_position("000158.SZ", 1000, 1000)
    b.set_tick("000158.SZ", 16.63, open_px=17.50, high_px=17.80, bid1=0.0, bid1_vol=0, ask1=16.63, ask1_vol=50000)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "s_4to5",
        "SELL_PRE_CLOSE": 18.48, "SELL_ZT_PX": 20.33,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    out1 = tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 0 and "DtDefer" in out1 and mod._G_STATE["sell_active"]
    # Suppose it stays sealed until 15:00; next day 2026-12-04 opens non-yizi DT -> SELL_0925_CUT_BELOW=9999
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("000158.SZ", 1000, 1000)
    b2.set_tick("000158.SZ", 15.10, open_px=15.10, bid1=15.10, bid1_vol=500, ask1=15.11, ask1_vol=300)  # dt_floor=14.97
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "s_4to5",
        "SELL_PRE_CLOSE": 16.63, "SELL_ZT_PX": 18.29, "SELL_0925_CUT_BELOW": 9999.0,
    })
    out2 = tick_at(mod2, ctx2, 2026, 12, 4, 9, 26, 0)
    assert len(b2.orders) == 1 and "早盘破位斩仓" in out2
    record("T10", "4.四进五", "E4_DtDefer 封死跌停顺延 + 次日非一字开盘 09:25 清仓", "PASS", "封死跌停0废单顺延(L248), 次日配SELL_0925_CUT_BELOW=9999于09:26清仓")

    # T11: 附·独立五板 95% TP + BUG PROBE: gap-up >1.84% above 95% TP silently skipped!
    b = MockBroker(avail_cash=10000.0)
    b.set_position("002197.SZ", 1000, 1000)
    # 95% line = 11.64, Day 2 opens at 11.90 (> 11.64, 11.90*0.982=11.69 > 11.64!)
    b.set_tick("002197.SZ", 11.90, open_px=11.90, bid1=11.89, ask1=11.90)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "002197.SZ", "SELL_STRATEGY": "s_5ban",
        "SELL_PRE_CLOSE": 10.90, "SELL_ZT_PX": 11.99,
        "SELL_PRE_LIMIT_TP_PX": 11.64, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod, ctx, 2026, 12, 4, 9, 26, 0)
    tick_at(mod, ctx, 2026, 12, 4, 9, 30, 5)
    assert len(b.orders) == 0 and not mod._G_STATE["pre_tp_sent"]
    record("T11", "附·独立五板", "[P0 Bug复现] 高开越过止盈线 >1.84% 时 floor_ok=False 导致整天漏挂止盈单", "BUG_CONFIRMED", "今开11.90越过95%线11.64元(>1.84%), L354 floor_ok=False 直接跳过既不市价止盈也不挂单")

    # T12a: 5. 超跌撬板 T+2 stepped TP + 14:55 cancel-TP-then-sell (DRY_RUN=False)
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
    assert len(b.orders) == 1 and b.orders[0]["tag"] == "V22_PRE_TP" and b.positions["600001"]["can_use"] == 0
    # At 14:55:00: cancels TP_TAG -> sets sell_last_ts = now - 10
    b.set_tick("600001.SH", 9.80, open_px=10.00, bid1=9.79)
    tick_at(mod, ctx, 2026, 12, 4, 14, 55, 0)
    assert b.orders[0]["status"] == 54 and b.positions["600001"]["can_use"] == 1000
    # 2 seconds later at 14:55:02: sends cage sell
    tick_at(mod, ctx, 2026, 12, 4, 14, 55, 2)
    assert len(b.orders) == 2 and b.orders[1]["side"] == "SELL" and b.orders[1]["tag"] == "V22_SEMI_AUTO"
    record("T12a", "5.超跌撬板", "T+4 盘前预挂TP -> 14:55 先撤止盈再按笼子底格清仓 (DRY_RUN=False)", "PASS", "09:26挂10.80(TP_TAG), 14:55:00撤单解冻, 14:55:02补发清仓卖单")

    # T12b: BUG PROBE - pre_tp cancel-then-sell in DRY_RUN=True AND at 14:56:49
    b = MockBroker(avail_cash=10000.0)
    b.set_position("600001.SH", 1000, 1000)
    b.set_tick("600001.SH", 10.00, open_px=10.00, bid1=9.99)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": True, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 4, 9, 26, 0)
    b.set_tick("600001.SH", 9.80, open_px=10.00, bid1=9.79)
    out_cancel = tick_at(mod, ctx, 2026, 12, 4, 14, 55, 0)
    out_sell = tick_at(mod, ctx, 2026, 12, 4, 14, 55, 3)
    assert "已先撤高挂止盈单" in out_cancel and "[DRY_RUN演练-未发真单] SELL" not in out_sell
    # Also probe 14:56:49 in DRY_RUN=False
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("600001.SH", 1000, 1000)
    b2.set_tick("600001.SH", 10.99, open_px=10.00, bid1=10.99, ask1=11.00)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 10.80, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 4, 9, 26, 0)
    # Unsealed at 14:56:49
    b2.set_tick("600001.SH", 10.70, open_px=10.00, bid1=10.69)
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 56, 49)
    tick_at(mod2, ctx2, 2026, 12, 4, 14, 56, 51)
    assert len(b2.orders) == 1 and mod2._G_STATE["sell_attempts"] == 0
    record("T12b", "5.超跌撬板", "[P0 Bug复现] DRY_RUN演练漏发第2步卖单 + 14:56:49撤止盈后被14:56:50死锁丢单", "BUG_CONFIRMED", "DRY_RUN=True仅撤不卖(L298); 14:56:49撤单后至14:56:51因L281>=145650直接return, sell_attempts=0零清仓")

    # T13: 6. 20cm深水低开 B2(+12%, NONE) / B3(+7% inst_dt, CLOSE_NOT_ZT) / B4(deep yin NOT cut at 09:25)
    b = MockBroker(avail_cash=10000.0)
    b.set_position("300100.SZ", 1000, 1000)
    # B4 deep yin: D1 -6% -> D2 opens -4% -> MUST NOT cut at 09:25, holds to 14:55 CLOSE_NOT_ZT
    b.set_tick("300100.SZ", 19.20, open_px=19.20, bid1=19.19)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300100.SZ", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_0925_CUT_BELOW": 0.0, "SELL_PRE_LIMIT_TP_PX": 0.0,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    tick_at(mod, ctx, 2026, 12, 3, 9, 30, 5)
    assert len(b.orders) == 0  # No morning panic cut
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 1
    # Verify B2 +12% pre-limit sell on 20cm passes 2% cage (sell cage only checks lower bound!)
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("300100.SZ", 1000, 1000)
    b2.set_tick("300100.SZ", 19.80, open_px=19.80, bid1=19.79)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300100.SZ", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 9, 26, 0)
    assert len(b2.orders) == 1 and b2.orders[0]["status"] == 50 and b2.orders[0]["limit_px"] == 22.40
    record("T13", "6.20cm深水低开", "20cm B4深阴禁09:25斩延至14:55 + B2高挂+12%限价止盈合规性", "PASS", "B4早盘不斩14:55清; B2高挂22.40(+12%)符合2%卖笼子下界规则成功挂出")

    # T14: 7. 高标首阴 green BREAKOUT open*1.015 (11:30 cancel) + 93% double dev + KEEP_TRUE_YANG green-open gap
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("600838.SH", 10.05, open_px=9.80, ask1=10.06)  # pre=10.00, open=-2%, trig=round(9.80*1.015,2)=9.95
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "600838.SH",
        "BUY_TRIGGER_PX": 9.95, "BUY_LIMIT_PX": 11.00, "BUY_CANCEL_HHMM": 1130,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 45, 0)
    assert len(b.orders) == 1 and b.orders[0]["side"] == "BUY"
    # Probe KEEP_TRUE_YANG for s_high green-open true yang (-2% open, -0.5% close) with default YANG_MIN_PCT=0.0
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("600838.SH", 1000, 1000)
    b2.set_tick("600838.SH", 9.95, open_px=9.80, bid1=9.94)  # close>open (true yang!) but < pre_close 10.00
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600838.SH", "SELL_STRATEGY": "s_high",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_1455_YANG_MIN_PCT": 0.0,
    })
    tick_at(mod2, ctx2, 2026, 12, 3, 14, 55, 0)
    assert len(b2.orders) == 1  # Sold despite true yang (close>open) because min_px = pre_close*1.00
    record("T14", "7.高标首阴", "绿开突破单正常触发; [口径差异] 默认YANG_MIN_PCT=0.0会斩掉低开高走假阴真阳", "BUG_CONFIRMED", "绿开open*1.015触发买单正常; 默认YANG_MIN_PCT=0.0强求last>=pre_close(L405), 与V5.1回测close>open有口径差(需设-99或统一)")

    # T15: 8. 反攻 (s_fangong) capability gap audit
    b = MockBroker(avail_cash=300000.0)
    b.set_position("300085.SZ", 1000, 1000)
    b.set_position("300461.SZ", 1000, 1000)
    b.set_position("688502.SH", 1000, 1000)
    mod, ctx, _ = load_executor(b, {"DRY_RUN": False, "TRADE_DATE": "2026-12-02"})
    has_multi_buy = hasattr(mod, "BUY_BASKET") or isinstance(mod.BUY_CODE, list)
    has_multi_sell = hasattr(mod, "SELL_BASKET") or isinstance(mod.SELL_CODE, list)
    assert (not has_multi_buy) and (not has_multi_sell)
    record("T15", "8.反攻", "[核心缺口] 单票模型无法执行 Top 3 等权篮子买入/5日持仓监控/遇1-7策略09:25一键全清3只让路", "GAP_CONFIRMED", "BUY_CODE/SELL_CODE均为单字符串且BUY_CASH_RATIO=0.995, 完全不支持V23.0第8策略反攻")

    # T16: Anti-plunge 12s chase (max 3 attempts) & stop on fill
    b = MockBroker(avail_cash=10000.0)
    b.set_position("002651.SZ", 1000, 1000)
    b.set_tick("002651.SZ", 10.50, open_px=10.80, high_px=11.00, bid1=10.50)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_START_HHMM": 1345, "SELL_GUARD_ACTIVATE_PCT": 8.5, "SELL_GUARD_FLOOR_PCT": 7.0,
    })
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 0)  # Attempt #1
    assert len(b.orders) == 1 and mod._G_STATE["sell_attempts"] == 1
    # Plunge continues, 12s later cancels #1; next tick sends #2
    b.set_tick("002651.SZ", 10.10, open_px=10.80, high_px=11.00, bid1=10.09)
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 13)  # Cancels #1
    assert b.orders[0]["status"] == 54
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 17)  # Sends #2 (now_sec - (ts-9) >= 12 -> actually after cancel sets last_ts=now-9, needs >=9? Wait: 13 - 9 = 4 -> +12 = 16s!)
    assert len(b.orders) == 2 and mod._G_STATE["sell_attempts"] == 2
    b.fill_order(b.orders[1]["oid"], 9.91)
    tick_at(mod, ctx, 2026, 12, 3, 13, 45, 35)
    assert len(b.orders) == 2 and mod._G_STATE["sell_attempts"] == 99
    record("T16", "风控追单", "12秒未成自动撤旧重追(09:30~14:56:50)及成交后自动收尾", "PASS", "13:45:00首单未成 -> 13:45:13撤单 -> 13:45:17按新买一*0.982追卖#2 -> 成交后锁定99")

    # T17: Partial fill (status=55) cancel bug
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 4.90, open_px=4.90, bid1=4.89)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 4.90, "BUY_LIMIT_PX": 5.18, "BUY_CANCEL_HHMM": 1130,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 0, 0)
    b.fill_order(b.orders[0]["oid"], partial_shares=400)  # status == 55 (部成)
    assert b.orders[0]["status"] == 55
    tick_at(mod, ctx, 2026, 12, 2, 11, 30, 0)
    # _cancel_orders L211 only cancels status in (49,50,52), missing 55!
    assert b.orders[0]["status"] == 55  # STILL NOT CANCELED!
    record("T17", "状态机边界", "[P1 Bug复现] 部成委托(status=55)在撤单时被 L211 遗漏导致残单无法撤销", "BUG_CONFIRMED", "L211 仅撤 (49,50,52), 漏掉 55(部成)与 48(未报), 11:30撤单/14:55撤止盈/12秒追卖遇到部成全失效")

    # T18: 09:26 pre-order rejected at 09:30 release by 2% cage -> buy_sent lockout
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_OPEN_MAX_CHASE_PCT": 3.5,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 19.75 and mod._G_STATE["buy_sent"] is True
    # At 09:30:00 first tick dips -0.25% (ask1=19.35 -> max_cage=round_half_up(19.35*1.02)=19.74 < 19.75!)
    b.set_tick("000158.SZ", 19.35, open_px=19.40, ask1=19.35)
    b.release_0925_preorders_at_0930()
    assert b.orders[0]["status"] == 57
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 1)
    assert len(b.orders) == 1  # Never retries!
    record("T18", "竞价与笼子", "[P0 Bug复现] 09:26预埋直买遇09:30微跌0.25%触2%笼子废单(57)后 buy_sent 永久锁死", "BUG_CONFIRMED", "19.40*1.018=19.75 > 19.35*1.02=19.74 遭废单57, 因L472已置buy_sent=True导致全天踏空")

    # T19: Seamless swap (sell old -> wait cash -> buy new) + BUY_OPEN_REF_PX=0 fallback risk
    b = MockBroker(avail_cash=5000.0)
    b.set_position("002261.SZ", 5000, 5000)
    b.set_tick("002261.SZ", 26.00, open_px=26.00, bid1=25.98)
    b.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.41)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "002261.SZ", "SELL_PRE_CLOSE": 27.91, "SELL_ZT_PX": 30.70, "SELL_0925_CUT_BELOW": 28.00,
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.40, "BUY_LIMIT_PX": 20.33, "BUY_MIN_CASH": 20000.0,
    })
    out_w = tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["c6"] == "002261" and "无缝换仓等待中" in out_w
    # Old sells at 09:30:01
    b.fill_order(b.orders[0]["oid"], 26.00)
    tick_at(mod, ctx, 2026, 12, 2, 9, 30, 2)
    assert len(b.orders) == 2 and b.orders[1]["c6"] == "000158" and b.orders[1]["shares"] == 6700
    # Probe BUY_OPEN_REF_PX=0 fallback to BUY_LIMIT_PX
    b_fb = MockBroker(avail_cash=100000.0, enforce_cage=False)
    b_fb.set_tick("000158.SZ", 19.40, open_px=19.40, ask1=19.40)
    mod_fb, ctx_fb, _ = load_executor(b_fb, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 20.33,
    })
    tick_at(mod_fb, ctx_fb, 2026, 12, 2, 9, 26, 0)
    assert b_fb.orders[0]["limit_px"] == 20.33  # Falls back to ZT price!
    record("T19", "无缝换仓", "卖旧回笼秒买新正常; [P1隐患] BUY_OPEN_REF_PX忘填(0.0)时退回涨停价挂单", "PASS", "卖旧未成交前严格等待不买新, 成交后立即按ask1*1.018扫6700股; 注:若漏填BUY_OPEN_REF_PX会顶涨停买")

    # T20: Tomorrow Live #1 - 688592 司南导航 (20cm STAR Market)
    # Normal >=20k cash works, BUT small-cash/high-price 100-share STAR Market order FAILS!
    b = MockBroker(avail_cash=100000.0, enforce_star200=True)
    b.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.01)  # -5.88% deep open, prev_close=21.25, zt=25.50
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50, "BUY_MIN_CASH": 20000.0,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert b.orders[0]["shares"] >= 200 and b.orders[0]["status"] == 50
    # Now test small test cash (3500 RMB -> 100 shares on 688592!)
    b_sm = MockBroker(avail_cash=3500.0, enforce_star200=True)
    b_sm.set_tick("688592.SH", 20.00, open_px=20.00, ask1=20.01)
    mod_sm, ctx_sm, _ = load_executor(b_sm, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688592.SH",
        "BUY_OPEN_REF_PX": 20.00, "BUY_LIMIT_PX": 25.50, "BUY_MIN_CASH": 2000.0,
    })
    tick_at(mod_sm, ctx_sm, 2026, 12, 2, 9, 26, 0)
    assert b_sm.orders[0]["shares"] == 100 and b_sm.orders[0]["status"] == 57
    record("T20", "明日活口实测", "688592 司南导航 (20cm): 大资金>=200股过, 小额测试100股触发科创板废单", "BUG_CONFIRMED", "10万实盘买4800股正常(需防09:30低跳0.2%笼子拒单); 若改小资金试单得出100股则被科创板200股门禁拒为废单57且锁死")

    # T21: Tomorrow Live #2 - 002197 证通电子 (独立五板)
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002197.SZ", 9.60, open_px=9.60, ask1=9.61)  # +2.24% <= +5.5% (9.91), zt=10.33
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002197.SZ",
        "BUY_OPEN_REF_PX": 9.60, "BUY_LIMIT_PX": 10.33,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert b.orders[0]["status"] == 50 and b.orders[0]["limit_px"] == 9.77 and b.orders[0]["shares"] == 10100
    record("T21", "明日活口实测", "002197 证通电子 (独立五板): +2.24% 09:26直买预埋", "PASS", "9.60开盘预埋9.77元买10100股(注:仍须防09:30回踩-0.2%触发L472锁死, 且次日95%线11.64防高开漏单)")

    # T22: Tomorrow Live #3 - 000525 红太阳 (一进二 Wednesday BREAKOUT)
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000525.SZ", 4.85, open_px=4.85, ask1=4.86)  # prev_close=4.71, +2.97%, trig=round(4.71*1.065,2)=5.02
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000525.SZ",
        "BUY_TRIGGER_PX": 5.02, "BUY_LIMIT_PX": 5.18, "BUY_CANCEL_HHMM": 1130,
    })
    tick_at(mod, ctx, 2026, 12, 2, 10, 15, 0)
    assert len(b.orders) == 0
    b.set_tick("000525.SZ", 5.03, open_px=4.85, high_px=5.03, ask1=5.04)
    tick_at(mod, ctx, 2026, 12, 2, 10, 50, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 5.13 and b.orders[0]["status"] == 50
    record("T22", "明日活口实测", "000525 红太阳 (一进二周三): 11:30前突破5.02触发扫板", "PASS", "必须手工改BUY_CANCEL_HHMM=1130(默认1030会误撤); 10:50触5.03按5.13买入19300股(次日慎用10:30 VWAP防L370误斩)")

    # T23: Tomorrow Live #4 - 000158 常山北明 (四进五 Pos5)
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("000158.SZ", 19.22, open_px=19.22, ask1=19.23)  # prev=18.48, +4.00% in [2%,7.5%], zt=20.33
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000158.SZ",
        "BUY_OPEN_REF_PX": 19.22, "BUY_LIMIT_PX": 20.33,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 50 and b.orders[0]["limit_px"] == 19.57
    record("T23", "明日活口实测", "000158 常山北明 (四进五 Pos5): 甜区直买预埋", "PASS", "仅当一至三梯队全空且过114分才填单; 19.22开盘预埋19.57元买5000股(同样需防09:30回踩0.2%笼子拒单)")

    # T24: Banker's rounding (.xx5) dt_floor bug
    b = MockBroker(avail_cash=10000.0, enforce_cage=False)
    b.set_position("000001.SZ", 1000, 1000)
    # prev_close = 10.15 -> A-share exchange dt_px = round_half_up(10.15*0.90) = 9.14, Python round(10.15*0.90, 2) = 9.13!
    b.set_tick("000001.SZ", 9.14, open_px=9.14, bid1=9.14, ask1=9.15)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "SELL_CODE": "000001.SZ", "SELL_PRE_CLOSE": 10.15, "SELL_ZT_PX": 11.17, "SELL_0925_CUT_BELOW": 9.50,
    })
    tick_at(mod, ctx, 2026, 12, 2, 9, 26, 0)
    # 9.14 * 0.982 = 8.975 -> capped by dt_floor=9.13 (< actual exchange dt_px 9.14!)
    assert b.orders[0]["limit_px"] == 9.13
    record("T24", "精度边界", "[P2 Bug复现] round() 银行家舍入致 .xx5 跌停价算少1分钱 (9.13 < 9.14)", "BUG_CONFIRMED", "昨收10.15跌停价实为9.14, L327 round(10.15*0.90,2)算成9.13致委托低于跌停价废单风险")

    # T25: 1. 一进二 Monday OPEN_DIRECT + unsealed next-day 09:25 cut vs >=0.5% hold
    b = MockBroker(avail_cash=100000.0)
    b.set_tick("002001.SZ", 10.50, open_px=10.50, ask1=10.51)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-07",  # Monday
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "002001.SZ",
        "BUY_OPEN_REF_PX": 10.50, "BUY_LIMIT_PX": 11.00,
    })
    tick_at(mod, ctx, 2026, 12, 7, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 10.69
    # Unsealed Day2 (closed 10.60 > open 10.50), Day3 opens +0.6% (>=0.5%): holds to 14:55 CLOSE_NOT_ZT
    b2 = MockBroker(avail_cash=10000.0)
    b2.set_position("002001.SZ", 1000, 1000)
    b2.set_tick("002001.SZ", 10.67, open_px=10.67, bid1=10.66)  # +0.66% >= 10.65 (+0.5%)
    mod2, ctx2, _ = load_executor(b2, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-08",
        "SELL_CODE": "002001.SZ", "SELL_STRATEGY": "s_1to2",
        "SELL_PRE_CLOSE": 10.60, "SELL_ZT_PX": 11.66, "SELL_0925_CUT_BELOW": 10.64,
        "SELL_1030_VWAP_CUT": False, "SELL_1430_ZHA_BAN_RUN": False, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod2, ctx2, 2026, 12, 8, 9, 26, 0)
    assert len(b2.orders) == 0
    tick_at(mod2, ctx2, 2026, 12, 8, 14, 55, 0)
    assert len(b2.orders) == 1
    record("T25", "1.一进二", "周一09:26直买 + 未封二板收阳高开>=0.5%留至14:55清仓", "PASS", "周一09:26预埋10.69元正常; 未封次日高开+0.66%>10.64早盘免斩并拿至14:55清仓")

    # T26: 3. 三进四 >=+6.5% OPEN_DIRECT & 09:30 >+3.5% pullback limit order (check 2% cage legality)
    b = MockBroker(avail_cash=100000.0, enforce_cage=True)
    b.set_tick("603061.SH", 11.20, open_px=10.70, ask1=11.20)  # +12% spike? Wait 10.0*1.07=10.70 open, spikes +4.67% to 11.20 (> 10.70*1.035=11.07)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-02",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "603061.SH",
        "BUY_OPEN_REF_PX": 10.70, "BUY_LIMIT_PX": 11.00, "BUY_OPEN_MAX_CHASE_PCT": 3.5, "BUY_CANCEL_HHMM": 1030,
    })
    out = tick_at(mod, ctx, 2026, 12, 2, 9, 30, 5)
    # lim_px = min(11.00, 11.07) = 11.00 <= 11.20*1.02 (buy cage only caps upper bound!)
    assert len(b.orders) == 1 and b.orders[0]["status"] == 50 and b.orders[0]["limit_px"] == 11.00 and "等回踩" in out
    record("T26", "3.三进四", "09:30急拉超+3.5%自动挂上限等回踩(不破买笼子上界)", "PASS", "ask1=11.20超11.07上限时按min(zt,max_ok)挂等回踩, 买单低于ask1符合2%买笼子")

    # T27: 5. 超跌撬板 T+1 DROP_1_5 (drop >1.5% sells, drop -1.0% holds via attempts=99) & D0 limit-down T+1 cut
    b = MockBroker(avail_cash=10000.0)
    b.set_position("600002.SH", 1000, 1000)
    b.set_tick("600002.SH", 9.84, open_px=9.90, bid1=9.83)  # <= 10.00*0.985 = 9.85
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600002.SH", "SELL_STRATEGY": "s_pry",
        "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_PRE_LIMIT_TP_PX": 0.0, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "DROP_1_5",
    })
    out = tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert len(b.orders) == 1 and "跌超1.5%" in out
    record("T27", "5.超跌撬板", "T+1 不挂低止盈单 + 14:55 跌超1.5%去弱清仓", "PASS", "9.84<=9.85触发14:55去弱清仓(L415); 注:若14:55微跌-1.4%锁死99后14:56跳水同T05隐患")

    # T28: 6. 20cm深水低开 inst_dt +7% & B3 adaptive TP + 14:55 CLOSE_NOT_ZT
    b = MockBroker(avail_cash=10000.0)
    b.set_position("688592.SH", 1000, 1000)
    # D1 close=20.00, inst_dt=True -> TP=+7%=21.40, 20cm zt=24.00
    b.set_tick("688592.SH", 20.10, open_px=20.10, bid1=20.09)
    mod, ctx, _ = load_executor(b, {
        "DRY_RUN": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688592.SH", "SELL_STRATEGY": "s_20cm",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00,
        "SELL_PRE_LIMIT_TP_PX": 21.40, "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    })
    tick_at(mod, ctx, 2026, 12, 3, 9, 26, 0)
    assert len(b.orders) == 1 and b.orders[0]["limit_px"] == 21.40
    # Not hit by 14:55 -> cancels 21.40, sells at cage
    b.set_tick("688592.SH", 20.50, open_px=20.10, high_px=21.20, bid1=20.49)
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 0)
    assert b.orders[0]["status"] == 54
    tick_at(mod, ctx, 2026, 12, 3, 14, 55, 2)
    assert len(b.orders) == 2 and b.orders[1]["limit_px"] == 20.12  # round(20.49*0.982, 2)=20.12
    record("T28", "6.20cm深水低开", "inst_dt压紧+7%(21.40)挂单 + 未触及14:55自动撤单按笼子清仓", "PASS", "09:26挂21.40 -> 14:55:00撤单 -> 14:55:02按20.12清仓(注:需配合T11防高开越+7%漏单)")

    # Summary
    counts = {"PASS": 0, "BUG_CONFIRMED": 0, "GAP_CONFIRMED": 0}
    for r in results:
        counts[r["status"]] += 1
    if not quiet:
        print("\n=== SUMMARY ===")
        print("Total={0} | PASS={1} | BUG_CONFIRMED={2} | GAP_CONFIRMED={3}".format(
            len(results), counts["PASS"], counts["BUG_CONFIRMED"], counts["GAP_CONFIRMED"]
        ))
    return results


if __name__ == "__main__":
    as_json = "--json" in sys.argv
    if as_json:
        _buf = io.StringIO()
        with redirect_stdout(_buf):
            res = run_all_tests(quiet=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        run_all_tests(quiet=False)

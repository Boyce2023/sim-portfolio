#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Comprehensive unit test suite for QMT V25.5 Native Tail Conditional Order (TAIL_D4B_CANDS) + UTF-8 pbcopy fix."""
from __future__ import annotations

import datetime as _real_dt_mod
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

MODULAR_DIR = Path(__file__).resolve().parent
DIST_PATH = MODULAR_DIR / "dist/s4_bigqmt_autojson_executor.py"
SCRIPTS_DIR = MODULAR_DIR.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_v24_param_block as r24  # noqa: E402


class _FakeDT(_real_dt_mod.datetime):
    _fixed = _real_dt_mod.datetime(2026, 12, 22, 14, 54, 15)

    @classmethod
    def now(cls, tz=None):
        return cls._fixed


def _load_qmt(ticks_map, positions=None, orders=None, deals=None, avail=200000.0, hms=(14, 54, 15), dry_run=False):
    _FakeDT._fixed = _real_dt_mod.datetime(2026, 12, 22, hms[0], hms[1], hms[2])
    spec = importlib.util.spec_from_file_location(f"qmt_v255_t_{id(ticks_map)}_{hms[2]}", str(DIST_PATH))
    mod = importlib.util.module_from_spec(spec)
    accts = [SimpleNamespace(m_strAccountID="18890995", m_dAvailable=avail, m_dFrozenCash=0.0)]
    pos_l = list(positions or [])
    ord_l = list(orders or [])
    deal_l = list(deals or [])
    sent_orders = []

    def fake_gtdd(acct, typ, kind):
        if kind == "ACCOUNT":
            return accts
        if kind == "POSITION":
            return pos_l
        if kind == "ORDER":
            return ord_l
        if kind == "DEAL":
            return deal_l
        return []

    def fake_passorder(op, mode, acct, code, ptype, px, sh, strat, quick, remark, ctx):
        sent_orders.append((op, code, px, sh, strat, remark))

    mod.get_trade_detail_data = fake_gtdd
    mod.passorder = fake_passorder
    mod.cancel = lambda *a, **k: True
    spec.loader.exec_module(mod)
    mod.datetime = _FakeDT
    mod.DRY_RUN = dry_run
    mod.AUTO_JSON_ENABLED = False
    mod.TRADE_DATE = "2026-12-22"
    mod.LOG_MIRROR_FORCE_WRITE = False
    mod._G_STATE = mod._new_global_state()
    mod._G_STATE["initialized"] = True
    mod._G_STATE["date"] = "2026-12-22"
    mod._G_STATE["start_hhmmss"] = 92530

    ctx = SimpleNamespace(
        get_full_tick=lambda codes: {c: ticks_map[c] for c in codes if c in ticks_map},
        subscribe_quote=lambda *a, **k: None,
        subscribe_whole_quote=lambda *a, **k: None,
        set_universe=lambda *a, **k: None,
        set_account=lambda *a, **k: None,
    )
    mod._bind_ctx_state(ctx, mod._G_STATE)
    return mod, ctx, sent_orders


def _mk_tick(pre, op, hi, last, amt_yi, bid1_vol=100, ask1_vol=100, dt_floor=None, zt_px=None):
    return {
        "lastClose": pre, "open": op, "high": hi, "lastPrice": last,
        "amount": amt_yi * 1e8,
        "bidPrice": [last, last - 0.01, last - 0.02, last - 0.03, last - 0.04],
        "askPrice": [last + 0.01, last + 0.02, last + 0.03, last + 0.04, last + 0.05],
        "bidVol": [bid1_vol, 50, 50, 50, 50],
        "askVol": [ask1_vol, 50, 50, 50, 50],
        "timetag": "20261222145415",
    }


def _mk_pos(code6, vol, can_use):
    return SimpleNamespace(m_strInstrumentID=code6, m_nVolume=vol, m_nCanUseVolume=can_use)


def _mk_ord(code6, status=56, op=23, off=48, remark="V23_SEMI_AUTO_B", traded=100):
    return SimpleNamespace(
        m_strInstrumentID=code6, m_nOrderStatus=status, m_nOpType=op,
        m_nOffsetFlag=off, m_strRemark=remark, m_nTradedVolume=traded, m_nVolumeTraded=traded,
    )


def test_a_empty_account_trigger():
    tk = {"002045.SZ": _mk_tick(14.81, 14.50, 15.10, 14.29, 24.612)}  # now=-3.51%, turn=42.0%
    # Must NOT fire at 14:54:15 when empty (waits until 14:54:50!)
    m0, ctx0, _ = _load_qmt(tk, positions=[], orders=[], deals=[], hms=(14, 54, 15))
    m0.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m0.TAIL_D4B_PARK_SWAP = False
    assert m0._maybe_trigger_native_tail_d4b(ctx0, m0._G_STATE) is False
    assert m0.BUY_MODE == "NONE" and m0._G_STATE["native_tail_d4b_done"] is False
    # Fires cleanly at 14:54:55
    m, ctx, _ = _load_qmt(tk, positions=[], orders=[], deals=[], hms=(14, 54, 55))
    m.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m.TAIL_D4B_PARK_SWAP = False
    ok = m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE)
    assert ok is True
    assert m.BUY_MODE == "TAIL_DIRECT"
    assert m.BUY_STRATEGY == "s_duli_4b"
    assert m.BUY_CODE == "002045.SZ"
    assert m.BUY_LIMIT_PX == 16.29
    assert m.BUY_OPEN_REF_PX == 14.29
    assert m.BUY_SWAP_INCREMENTAL is False
    assert m._G_STATE["native_tail_d4b_done"] is True
    # Second call idempotently blocked
    assert m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE) is False


def test_b_park_swap_trigger():
    tks = {
        "002045.SZ": _mk_tick(14.81, 14.50, 15.10, 14.29, 24.612),
        "300508.SZ": _mk_tick(54.85, 58.63, 59.00, 56.50, 8.0, bid1_vol=30),
    }
    m, ctx, _ = _load_qmt(tks, positions=[_mk_pos("300508", 3700, 3700)], orders=[], deals=[])
    m.SELL_CODE = "300508.SZ"
    m.SELL_PRE_CLOSE = 54.85
    m.SELL_STRATEGY = "s_5ban"
    m.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m.TAIL_D4B_PARK_SWAP = True
    ok = m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE)
    assert ok is True
    assert m.BUY_MODE == "TAIL_DIRECT" and m.BUY_CODE == "002045.SZ"
    assert m.BUY_SWAP_INCREMENTAL is True
    assert m.SELL_1455_MODE == "FORCE_1454_SWAP"
    assert m._G_STATE["swap_saw_old_pos"] is True
    assert m._G_STATE["swap_peak_pos"]["300508.SZ"] == 3700


def test_c_gate_rejections_leave_park_untouched():
    cases = [
        ("low_turn_38", _mk_tick(14.81, 14.50, 15.10, 14.29, 22.268)),   # 38.0%
        ("green_fail_pos", _mk_tick(14.81, 14.50, 15.10, 14.88, 25.0)),  # +0.47%
        ("near_dt_98", _mk_tick(14.81, 14.50, 15.10, 13.36, 25.0)),      # -9.79%
        ("high_open_55", _mk_tick(14.81, 15.62, 15.70, 14.29, 25.0)),    # open=+5.47%
        ("hit_5b_high_96", _mk_tick(14.81, 14.50, 16.23, 14.29, 25.0)),  # high=+9.59%
    ]
    for label, cand_tk in cases:
        tks = {
            "002045.SZ": cand_tk,
            "300508.SZ": _mk_tick(54.85, 58.63, 59.00, 56.50, 8.0, bid1_vol=30),
        }
        m, ctx, _ = _load_qmt(tks, positions=[_mk_pos("300508", 3700, 3700)])
        m.SELL_CODE = "300508.SZ"
        m.SELL_PRE_CLOSE = 54.85
        m.SELL_1455_MODE = "NONE"
        m.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
        m.TAIL_D4B_PARK_SWAP = True
        assert m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE) is False, f"{label} should skip"
        assert m.BUY_MODE == "NONE", f"{label} mutated BUY_MODE"
        assert m.SELL_1455_MODE == "NONE", f"{label} mutated SELL_1455_MODE"


def test_d_morning_buy_hard_blocked():
    tks = {"002045.SZ": _mk_tick(14.81, 14.50, 15.10, 14.29, 25.0)}
    # Case D1: in-memory morning buy activity
    m1, ctx1, _ = _load_qmt(tks, hms=(14, 54, 55))
    m1.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m1._G_STATE["buy_single"]["done"] = True
    assert m1._maybe_trigger_native_tail_d4b(ctx1, m1._G_STATE) is False
    assert m1.BUY_MODE == "NONE" and m1._G_STATE["native_tail_d4b_done"] is True
    # Case D2: broker ORDER morning buy (post-restart)
    m2, ctx2, _ = _load_qmt(tks, orders=[_mk_ord("000001")], hms=(14, 54, 55))
    m2.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    assert m2._maybe_trigger_native_tail_d4b(ctx2, m2._G_STATE) is False
    assert m2.BUY_MODE == "NONE" and m2._G_STATE["native_tail_d4b_done"] is True


def test_e_park_sealed_limit_down_blocked():
    tks = {
        "002045.SZ": _mk_tick(14.81, 14.50, 15.10, 14.29, 25.0),
        "300508.SZ": _mk_tick(54.85, 43.88, 45.00, 43.88, 5.0, bid1_vol=0),
    }
    m, ctx, _ = _load_qmt(tks, positions=[_mk_pos("300508", 3700, 3700)])
    m.SELL_CODE = "300508.SZ"
    m.SELL_PRE_CLOSE = 54.85
    m.SELL_1455_MODE = "NONE"
    m.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m.TAIL_D4B_PARK_SWAP = True
    assert m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE) is False
    assert m.BUY_MODE == "NONE" and m.SELL_1455_MODE == "NONE"
    assert m._G_STATE["native_tail_d4b_done"] is True


def test_f_multi_candidate_tie_break():
    tks = {
        "002045.SZ": _mk_tick(14.81, 14.50, 15.10, 14.29, 24.612),  # 42.0%
        "601579.SH": _mk_tick(29.30, 28.90, 29.80, 27.70, 26.000),  # 52.0% on 50.0yi
    }
    m, ctx, _ = _load_qmt(tks, hms=(14, 54, 55))
    m.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6), ("601579.SH", 29.30, 50.0)]
    m.TAIL_D4B_PARK_SWAP = False
    assert m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE) is True
    assert m.BUY_CODE == "601579.SH"
    assert m.BUY_LIMIT_PX == 32.23


def test_h_park_already_sold_empty_fallback_and_midday_safety():
    tks = {"002045.SZ": _mk_tick(14.81, 14.50, 15.10, 14.29, 24.612)}
    # Simulate user manually sold 300508.SZ earlier today (SELL deal op=24, off=49)
    sell_deal = SimpleNamespace(m_strInstrumentID="300508", m_nOpType=24, m_nOffsetFlag=49, m_strRemark="MANUAL_SELL", m_nVolume=3700)
    # 1) Midday 10:56 full dispatch: ZERO orders allowed!
    m_mid, ctx_mid, sent_mid = _load_qmt(tks, positions=[], orders=[], deals=[sell_deal], hms=(10, 56, 0))
    m_mid.BUY_MODE = "NONE"
    m_mid.SELL_CODE = "300508.SZ"
    m_mid.SELL_1455_MODE = "NONE"
    m_mid.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m_mid.TAIL_D4B_PARK_SWAP = True
    m_mid._dispatch_tick_safe(ctx_mid, "on_timer")
    assert sent_mid == [] and m_mid.BUY_MODE == "NONE"
    # 2) At 14:54:55 with TAIL_D4B_PARK_SWAP=True and empty positions: smoothly buys 002045 without touching SELL_1455_MODE!
    m, ctx, _ = _load_qmt(tks, positions=[], orders=[], deals=[sell_deal], hms=(14, 54, 55))
    m.BUY_MODE = "NONE"
    m.SELL_CODE = "300508.SZ"
    m.SELL_1455_MODE = "NONE"
    m.TAIL_D4B_CANDS = [("002045.SZ", 14.81, 58.6)]
    m.TAIL_D4B_PARK_SWAP = True
    assert m._maybe_trigger_native_tail_d4b(ctx, m._G_STATE) is True
    assert m.BUY_MODE == "TAIL_DIRECT" and m.BUY_CODE == "002045.SZ"
    assert m.BUY_SWAP_INCREMENTAL is False
    assert m.SELL_1455_MODE == "NONE"


def test_g_render_and_utf8_pbcopy_roundtrip():
    payload = {
        "schema": "v25_daily_order_signal_v1",
        "trade_date": "2026-12-22",
        "account_id": "18890995",
        "tail_d4b_cands": [["002045.SZ", 14.81, 58.6]],
        "tail_d4b_real_turn_min": 40.0,
        "tail_d4b_park_swap": True,
        "buy": {"BUY_MODE": "NONE"},
        "sell": {"SELL_CODE": "300508.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 54.85, "SELL_1455_MODE": "NONE"},
    }
    rendered = r24.render_s4_block(payload)
    assert "TAIL_D4B_CANDS = [('002045.SZ', 14.81, 58.6)]" in rendered
    assert "TAIL_D4B_REAL_TURN_MIN = 40.0" in rendered
    assert "TAIL_D4B_PARK_SWAP = True" in rendered
    assert "_PARAM_BLOCK_START_GUARD" in rendered and "_PARAM_BLOCK_END_GUARD" in rendered
    # Legacy v24 target must still ignore new V25.5 keys cleanly
    v24_blk = r24.render_block({**payload, "sell": {"SELL_CODE": "300508.SZ", "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": 54.85, "SELL_1455_MODE": "NONE"}}, target="v24")
    assert "TAIL_D4B_CANDS" not in v24_blk

    # Save & restore macOS clipboard to avoid disturbing Buwen's clipboard
    env = {**os.environ, "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"}
    orig_clip = subprocess.run(["pbpaste"], capture_output=True, check=True, env=env).stdout
    try:
        n_lines = r24.copy_text_verified(rendered, check_s4_sentinels=True)
        pasted = subprocess.run(["pbpaste"], capture_output=True, check=True, env=env).stdout.decode("utf-8")
        assert n_lines == len(rendered.splitlines())
        assert pasted == rendered
        assert "每日参数区" in pasted and "早盘直贴原生尾盘独立四板条件单" in pasted
        assert "???" not in pasted
    finally:
        subprocess.run(["pbcopy"], input=orig_clip, check=True, env=env)


def main():
    tests = [
        test_a_empty_account_trigger,
        test_b_park_swap_trigger,
        test_c_gate_rejections_leave_park_untouched,
        test_d_morning_buy_hard_blocked,
        test_e_park_sealed_limit_down_blocked,
        test_f_multi_candidate_tie_break,
        test_g_render_and_utf8_pbcopy_roundtrip,
        test_h_park_already_sold_empty_fallback_and_midday_safety,
    ]
    for t in tests:
        t()
        print(f"[PASS] {t.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} V25.5 NATIVE TAIL_D4B TESTS PASSED")


if __name__ == "__main__":
    main()

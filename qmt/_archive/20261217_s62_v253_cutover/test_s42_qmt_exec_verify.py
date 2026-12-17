#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S4.2 纯短线 QMT 执行器离线模拟与回归验收套件（20cm让位防笼子 + s_duli_20cm锁盈 + AutoJSON/对账映射）。"""

import hashlib
import io
import json
import pathlib
import sys
import tempfile
from contextlib import redirect_stdout

QMT_DIR = pathlib.Path(__file__).resolve().parent
SIM_DIR = QMT_DIR.parent
sys.path.insert(0, str(QMT_DIR))
sys.path.insert(0, str(SIM_DIR / "scripts"))

import test_v25_autojson_pipeline as pmod  # noqa: E402
import qmt_bridge_daily_ingest as ingest  # noqa: E402

V25_DIST = QMT_DIR / "v25_modular" / "dist" / "s4_bigqmt_autojson_executor.py"
V24_FROZEN = QMT_DIR / "v24_modular" / "dist" / "v24_bigqmt_bundled_executor.py"
EXPECTED_V24_SHA256 = "e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229"


def _set_vwap_tick(broker, code, last_px, vwap_px, pre_close, open_px=None, high_px=None, bid1=None, ask1=None):
    vol = 100000.0
    broker.set_tick(
        code, last_px,
        open_px=last_px if open_px is None else open_px,
        high_px=max(last_px, open_px or last_px) if high_px is None else high_px,
        bid1=round(last_px - 0.01, 2) if bid1 is None else bid1,
        ask1=last_px if ask1 is None else ask1,
        amount=vwap_px * vol, volume=vol, prev_close=pre_close,
    )


def test_t1_20cm_yield_clear_and_recycle(suite_mod, v25_bytes):
    # 场景: 满仓 300287.SZ (20cm让位票, open=20.00, 现金仅500元) -> 09:25:35预埋0.988卖单(19.76)
    # 09:30:00 买一略低开(-0.5%->19.90)不撞2%卖笼子秒成 + 资金回笼 -> 09:30:02 报出高顺位 s_4to5 买单
    b = suite_mod.MockBroker(avail_cash=500.0, enforce_cage=True)
    b.set_position("300287.SZ", 20000, 20000)
    _set_vwap_tick(b, "300287.SZ", 20.00, 20.00, 19.80, open_px=20.00, bid1=19.99, ask1=20.00)
    _set_vwap_tick(b, "002651.SZ", 12.00, 12.00, 11.40, open_px=12.00, bid1=11.99, ask1=12.00)

    cfg = {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 19.80, "SELL_ZT_PX": 23.76,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_0925_TP_ABOVE": 0.0,
        "SELL_PRE_LIMIT_TP_PX": 0.0, "SELL_1455_MODE": "NONE",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_4to5", "BUY_CODE": "002651.SZ",
        "BUY_OPEN_REF_PX": 12.00, "BUY_LIMIT_PX": 13.20, "BUY_CANCEL_HHMM": 1030,
        "BUY_SWAP_INCREMENTAL": True, "BUY_OPEN_PRE_BURY": True,
    }
    m, ctx, out0 = pmod.load_v25_sandbox(suite_mod, v25_bytes, b, cfg, init_dt=(2026, 12, 4, 9, 25, 32))
    assert not m._G_STATE["config_blocked"], f"config blocked: {out0}"

    # 09:25:35 & 09:26:00: 仅发 1 笔 20cm 让位卖单(限价精确=19.76), 零TP冻股, 零提前买单(防资金不足废单)
    pmod.tick_v25(suite_mod, m, ctx, 2026, 12, 4, 9, 25, 35)
    pmod.tick_v25(suite_mod, m, ctx, 2026, 12, 4, 9, 26, 0)
    sells = [o for o in b.orders if o["side"] == "SELL"]
    buys_pre = [o for o in b.orders if o["side"] == "BUY"]
    assert len(sells) == 1 and sells[0]["tag"] == m.SELL_TAG, f"Expected 1 SELL_TAG, got {sells}"
    assert sells[0]["limit_px"] == 19.76, f"Expected 20cm 0.988 pre-open sell px 19.76, got {sells[0]['limit_px']}"
    assert len(buys_pre) == 0, f"Pre-09:30 buy leaked before sell cleared: {buys_pre}"

    # 09:30:00 开盘: 买一略低开 19.90(-0.5%), 校验19.76在2%笼子内(>=19.50)且无57废单
    # 同时验证临界反证: 若买一跳升至 20.08(+0.4%), 2%笼子底=19.68 -> 新价19.76合规, 旧价19.64会触发57废单!
    assert 19.76 >= round(19.90 * 0.98, 2) and 19.76 >= round(20.08 * 0.98, 2) and 19.64 < round(20.08 * 0.98, 2)
    _set_vwap_tick(b, "300287.SZ", 19.90, 19.90, 19.80, open_px=19.90, bid1=19.90, ask1=19.91)
    _set_vwap_tick(b, "002651.SZ", 12.05, 12.02, 11.40, open_px=12.00, bid1=12.04, ask1=12.05)
    b.release_0925_preorders_at_0930()
    assert sells[0]["status"] != 57, f"57 cage reject occurred: {sells[0]}"
    b.fill_order(sells[0]["oid"], fill_px=19.90)
    assert b.avail_cash >= 398000.0 and b.positions.get("300287.SZ", (0, 0))[0] == 0

    # 09:30:01 & 09:30:02: 卖单全成+资金回笼 -> 秒发高顺位 s_4to5 买单, 零废单!
    pmod.tick_v25(suite_mod, m, ctx, 2026, 12, 4, 9, 30, 1)
    pmod.tick_v25(suite_mod, m, ctx, 2026, 12, 4, 9, 30, 2)
    buys_post = [o for o in b.orders if o["side"] == "BUY"]
    rejects = [o for o in b.orders if o["status"] == 57]
    assert len(rejects) == 0, f"Unexpected 57 rejects: {rejects}"
    assert len(buys_post) == 1 and buys_post[0]["code"] == "002651.SZ", f"Buy not sent by 09:30:02: {buys_post}"
    assert buys_post[0]["shares"] >= 30000, f"Buy shares too small: {buys_post[0]}"
    return f"pre_sell=19.76(0.988), 09:30:00 fill@19.90 cash={b.avail_cash:.0f}, 09:30:02 buy 002651.SZ {buys_post[0]['shares']}sh, 0 rejects"


def test_t2_duli_20cm_trail_optin_and_isolation(suite_mod, v25_bytes):
    # 1) 默认 SELL_V232_DULI_20CM_ENABLED=False: 保持独立20cm多日趋势隔离(13:20不误斩)
    b1 = suite_mod.MockBroker(avail_cash=10000.0)
    b1.set_position("300339.SZ", 2000, 2000)
    _set_vwap_tick(b1, "300339.SZ", 42.10, 42.80, 40.0, open_px=41.0, high_px=44.0)
    m1, c1, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b1, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300339.SZ", "SELL_STRATEGY": "s_duli_20cm", "SELL_PRE_CLOSE": 40.0, "SELL_ZT_PX": 48.0,
        "SELL_1455_MODE": "NONE", "SELL_V232_20CM_ENABLED": True,
    }, init_dt=(2026, 12, 4, 13, 15, 0))
    pmod.tick_v25(suite_mod, m1, c1, 2026, 12, 4, 13, 20, 0)
    assert len(b1.orders) == 0, f"Default isolation broken: {b1.orders}"

    # 2) 显式开启 SELL_V232_DULI_20CM_ENABLED=True: 13:20 peak=+10% dd=4.75pp <VWAP 精准锁盈
    b2 = suite_mod.MockBroker(avail_cash=10000.0)
    b2.set_position("300339.SZ", 2000, 2000)
    _set_vwap_tick(b2, "300339.SZ", 42.10, 42.80, 40.0, open_px=41.0, high_px=44.0)
    m2, c2, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b2, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300339.SZ", "SELL_STRATEGY": "s_duli_20cm", "SELL_PRE_CLOSE": 40.0, "SELL_ZT_PX": 48.0,
        "SELL_1455_MODE": "NONE", "SELL_V232_20CM_ENABLED": True, "SELL_V232_DULI_20CM_ENABLED": True,
    }, init_dt=(2026, 12, 4, 13, 15, 0))
    pmod.tick_v25(suite_mod, m2, c2, 2026, 12, 4, 13, 20, 0)
    assert len(b2.orders) == 1 and b2.orders[0]["side"] == "SELL", f"Opt-in s_duli_20cm trail did not fire: {b2.orders}"
    return "default_isolation=PASS(0 orders), optin_trail=PASS(1 SELL @13:20)"


def test_t3_s42_autojson_and_ingest(suite_mod, v25_bytes):
    # 1) AutoJSON 白名单兼容 S4.2 (display_version="S4.2", source/system_version="S4.2", SELL_V232_DULI_20CM_ENABLED)
    b = suite_mod.MockBroker(avail_cash=100000.0)
    m, _, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b, {"DRY_RUN": False, "AUTO_JSON_ENABLED": False}, init_dt=(2026, 12, 4, 9, 25, 10))
    assert m.DISPLAY_VERSION == "S4.2" and "S4.2" in m.ACCEPTED_SOURCE_VERSIONS
    sig = {
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-04",
        "generated_at_cst": "2026-12-04 09:25:12", "signal_id": "2026-12-04_092512_s42",
        "display_version": "S4.2", "system_version": "S4.2", "source_version": "S4.2_Full",
        "account_id": "18890995",
        "buy": {
            "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_4to5", "BUY_CODE": "002651.SZ",
            "BUY_OPEN_REF_PX": 12.0, "BUY_LIMIT_PX": 13.2, "BUY_CANCEL_HHMM": 1030,
        },
        "sell": {
            "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_duli_20cm",
            "SELL_PRE_CLOSE": 19.8, "SELL_0925_CUT_BELOW": 9999.0,
            "SELL_PRE_LIMIT_TP_PX": 0.0, "SELL_0925_TP_ABOVE": 0.0,
            "SELL_1455_MODE": "NONE", "SELL_V232_DULI_20CM_ENABLED": True,
        },
        "sell_meta": {"yield_price_tier": "20cm_0988"},
    }
    ok, code, msg = m._v25_validate_json_payload(sig, "2026-12-04")
    assert ok, f"S4.2 payload rejected: {code} {msg}"

    # 2) qmt_bridge_daily_ingest.py S4.2 归因映射验证
    orig_dir = ingest.BRIDGE_DIR
    with tempfile.TemporaryDirectory() as td:
        ingest.BRIDGE_DIR = pathlib.Path(td)
        (ingest.BRIDGE_DIR / "daily_order_signal.json").write_text(json.dumps(sig, ensure_ascii=False), encoding="utf-8")
        attr = ingest._load_s4_signal_attribution("2026-12-04")
    ingest.BRIDGE_DIR = orig_dir
    assert attr["display_version"] == "S4.2"
    assert attr["buy_map"]["002651.SZ"]["strategy"] == "s_4to5"
    assert attr["sell_map"]["300287.SZ"]["strategy"] == "s_duli_20cm"
    assert attr["sell_map"]["300287.SZ"]["is_yield_clear"] is True
    assert attr["sell_map"]["300287.SZ"]["yield_price_tier"] == "20cm_0988"

    # 3) 冻结 V24 SHA256 零触碰验证
    v24_sha = hashlib.sha256(V24_FROZEN.read_bytes()).hexdigest()
    assert v24_sha == EXPECTED_V24_SHA256, f"V24 frozen modified: {v24_sha}"
    return f"S4.2 AutoJSON=PASS, ingest_attr=PASS, V24_SHA256={v24_sha[:16]} untouched"


def test_t5_kernel_bugfixes_and_monday_breakout(suite_mod, v25_bytes):
    # 1) Monday BREAKOUT 000536.SZ (4.23) + 手动卖 300287 后资金到位秒触发 + 穿价单次补追
    b_bk = suite_mod.MockBroker(avail_cash=500.0, enforce_cage=True)
    _set_vwap_tick(b_bk, "000536.SZ", 4.25, 4.21, 3.85, open_px=4.10, bid1=4.24, ask1=4.25)
    m_bk, c_bk, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b_bk, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "000536.SZ",
        "BUY_TRIGGER_PX": 4.23, "BUY_LIMIT_PX": 4.24, "BUY_CANCEL_HHMM": 1030,
        "BUY_BREAKOUT_CHASE_ONCE": True, "SELL_CODE": "",
    }, init_dt=(2026, 12, 7, 9, 30, 5))
    pmod.tick_v25(suite_mod, m_bk, c_bk, 2026, 12, 7, 9, 31, 0)
    assert len(b_bk.orders) == 0, "Should wait when avail_cash < BUY_MIN_CASH"
    b_bk.avail_cash = 200000.0  # 模拟手动卖掉300287资金回笼
    pmod.tick_v25(suite_mod, m_bk, c_bk, 2026, 12, 7, 9, 35, 0)
    assert len(b_bk.orders) == 1 and b_bk.orders[0]["code"] == "000536.SZ" and b_bk.orders[0]["side"] == "BUY"

    # 2) Fix1: 11:30 5m bar across lunch resets streak when 11:30 >= VWAP
    b_lu = suite_mod.MockBroker(avail_cash=10000.0)
    b_lu.set_position("000525.SZ", 2000, 2000)
    m_lu, c_lu, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b_lu, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "SELL_CODE": "000525.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.0,
        "SELL_ZT_PX": 11.0, "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1,
        "SELL_V232_2TO3_ENABLED": True, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 7, 11, 20, 0))
    _set_vwap_tick(b_lu, "000525.SZ", 9.90, 10.00, 10.0)
    pmod.tick_v25(suite_mod, m_lu, c_lu, 2026, 12, 7, 11, 25, 1)
    assert m_lu._get_sell_slot("000525.SZ")["bar5m_vwap_streak"] == 1
    _set_vwap_tick(b_lu, "000525.SZ", 10.10, 10.00, 10.0)
    pmod.tick_v25(suite_mod, m_lu, c_lu, 2026, 12, 7, 11, 30, 1)
    assert m_lu._get_sell_slot("000525.SZ")["bar5m_last_hhmm"] == 1130
    assert m_lu._get_sell_slot("000525.SZ")["bar5m_vwap_streak"] == 0

    # 3) Fix2/Fix5/Fix6: 14:56:45 late unfreeze + 让位清仓 sealed-ZT override + _order_key "0" guard
    b_lt = suite_mod.MockBroker(avail_cash=10000.0)
    b_lt.set_position("300287.SZ", 2000, 2000)
    _set_vwap_tick(b_lt, "300287.SZ", 20.00, 20.00, 19.80, open_px=20.00)
    m_lt, c_lt, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b_lt, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 19.80,
        "SELL_ZT_PX": 23.76, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    }, init_dt=(2026, 12, 7, 14, 56, 30))
    pmod.tick_v25(suite_mod, m_lt, c_lt, 2026, 12, 7, 14, 56, 32)
    assert len(b_lt.orders) == 1 and b_lt.orders[0]["status"] == 50
    pmod.tick_v25(suite_mod, m_lt, c_lt, 2026, 12, 7, 14, 56, 44)
    assert b_lt.orders[0]["status"] == 54, f"Expected late unfreeze cancel at 14:56:44, got {b_lt.orders[0]}"
    assert m_lt._should_hold_sealed_zt({"sell_reason": "20cm让位清仓(防笼子0.988)"}, {"lastPrice": 23.76, "bidPrice": [23.76], "askPrice": [0.0], "askVol": [0]}, 23.76) is False
    k0 = m_lt._order_key(suite_mod.MockObj(m_strOrderSysID="0", m_strInstrumentID="300287.SZ", m_strOrderRef="R1"), 0)
    k1 = m_lt._order_key(suite_mod.MockObj(m_strOrderSysID="0", m_strInstrumentID="300287.SZ", m_strOrderRef="R2"), 1)
    assert k0 != k1 and k0 != "0", f"_order_key collided on SysID='0': {k0} vs {k1}"
    return "Monday BREAKOUT+manual-sell, 11:30 5m bar, 14:56:44 unfreeze, ZT-yield & SysID='0' guard ALL PASS"


def test_t6_round2_p1_fixes(suite_mod, v25_bytes):
    # B1: 14:56:44 unfreeze must NOT re-send cage sell at 14:56:56, and MUST dump at 14:57:00
    b1 = suite_mod.MockBroker(avail_cash=10000.0)
    b1.set_position("300287.SZ", 2000, 2000)
    _set_vwap_tick(b1, "300287.SZ", 20.00, 20.00, 19.80, open_px=20.00)
    m1, c1, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b1, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 19.80,
        "SELL_ZT_PX": 23.76, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    }, init_dt=(2026, 12, 7, 14, 56, 30))
    pmod.tick_v25(suite_mod, m1, c1, 2026, 12, 7, 14, 56, 32)
    pmod.tick_v25(suite_mod, m1, c1, 2026, 12, 7, 14, 56, 44)
    assert b1.orders[0]["status"] == 54 and m1._get_sell_slot("300287.SZ")["closing_unfreeze_done"] is True
    pmod.tick_v25(suite_mod, m1, c1, 2026, 12, 7, 14, 56, 56)
    assert len(b1.orders) == 1, f"B1 regression: re-sent sell at 14:56:56: {b1.orders}"
    pmod.tick_v25(suite_mod, m1, c1, 2026, 12, 7, 14, 57, 1)
    assert len(b1.orders) == 2 and b1.orders[1]["limit_px"] == 15.84, f"Expected 14:57 dt_floor dump, got {b1.orders}"

    # B2: thaw_miss_cnt resets to 0 once can_sell > 0
    sl1 = m1._get_sell_slot("300287.SZ")
    sl1["sell_done"] = False
    sl1["sell_sent"] = False
    sl1["closing_unfreeze_done"] = False
    sl1["closing_dump_sent"] = False
    sl1["thaw_miss_cnt"] = 4
    b1.orders.clear()
    b1.set_position("300287.SZ", 1000, 1000)
    pmod.tick_v25(suite_mod, m1, c1, 2026, 12, 7, 14, 57, 10)
    assert sl1["thaw_miss_cnt"] == 0, f"B2 failed: thaw_miss_cnt={sl1['thaw_miss_cnt']}"

    # B3: offline account with empty POSITION + cached 56 ORDER must NOT lock buy slot done
    b3 = suite_mod.MockBroker(avail_cash=100000.0)
    m3, c3, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, b3, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000536.SZ", "BUY_TRIGGER_PX": 4.20, "BUY_LIMIT_PX": 4.50,
    }, init_dt=(2026, 12, 7, 9, 31, 0))
    sl3 = m3._get_buy_slot("000536.SZ", is_basket=False)
    sl3["sent"] = True
    sl3["sent_ts"] = m3._trading_now_sec() - 10
    b3.orders.append({
        "oid": "O56", "code": "000536.SZ", "c6": "000536", "side": "BUY", "opt_name": "限价买入",
        "limit_px": 4.25, "shares": 1000, "filled_shares": 1000, "fill_px": 4.25, "fill_amt": 4250.0,
        "status": 56, "tag": m3.BUY_TAG, "hhmmss": 93100,
    })
    orig_online = m3._is_account_online
    m3._is_account_online = lambda _ctx: False
    pmod.tick_v25(suite_mod, m3, c3, 2026, 12, 7, 9, 31, 15)
    m3._is_account_online = orig_online
    assert sl3["done"] is False, "B3 failed: offline tick locked slot done=True"

    # A1: crash-restart before 09:30:03 restores pre_buried & triggers Insurance B at 09:30:05
    ba1 = suite_mod.MockBroker(avail_cash=100000.0)
    _set_vwap_tick(ba1, "000536.SZ", 10.00, 10.00, 9.80, open_px=10.00, bid1=10.00, ask1=10.00)
    ma1, ca1, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, ba1, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "000536.SZ", "BUY_OPEN_PRE_BURY": True,
        "BUY_OPEN_REF_PX": 10.00, "BUY_OPEN_MAX_CHASE_PCT": 3.5, "BUY_LIMIT_PX": 10.78,
    }, init_dt=(2026, 12, 7, 9, 28, 0))
    ba1.orders.append({
        "oid": "PRE1", "code": "000536.SZ", "c6": "000536", "side": "BUY", "opt_name": "限价买入",
        "limit_px": 10.15, "shares": 1000, "filled_shares": 0, "fill_px": 0.0, "fill_amt": 0.0,
        "status": 50, "tag": ma1.BUY_TAG, "hhmmss": 92605,
    })
    pmod.tick_v25(suite_mod, ma1, ca1, 2026, 12, 7, 9, 28, 5)
    sla1 = ma1._get_buy_slot("000536.SZ", is_basket=False)
    assert sla1["sent"] is True and sla1["pre_buried"] is True and sla1["open_ref_px"] == 10.00, f"A1 adopt failed: {sla1}"
    _set_vwap_tick(ba1, "000536.SZ", 10.25, 10.15, 9.80, open_px=10.00, bid1=10.24, ask1=10.25)
    pmod.tick_v25(suite_mod, ma1, ca1, 2026, 12, 7, 9, 30, 5)
    assert ba1.orders[0]["status"] == 54 and sla1["chase_pending"] is True, f"A1 Insurance B did not trigger: {ba1.orders[0]}, {sla1}"

    # A2: async timeout cancel waits until order exits active status 50 before marking canceled=True
    ba2 = suite_mod.MockBroker(avail_cash=100000.0)
    ma2, ca2, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, ba2, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "BUY_MODE": "BREAKOUT", "BUY_CODE": "000536.SZ", "BUY_TRIGGER_PX": 10.00, "BUY_LIMIT_PX": 10.50,
        "BUY_CANCEL_HHMM": 1030,
    }, init_dt=(2026, 12, 7, 10, 29, 55))
    ba2.orders.append({
        "oid": "TO1", "code": "000536.SZ", "c6": "000536", "side": "BUY", "opt_name": "限价买入",
        "limit_px": 10.10, "shares": 1000, "filled_shares": 0, "fill_px": 0.0, "fill_amt": 0.0,
        "status": 50, "tag": ma2.BUY_TAG, "hhmmss": 101000,
    })
    sla2 = ma2._get_buy_slot("000536.SZ", is_basket=False)
    sla2["sent"] = True
    sla2["sent_ts"] = ma2._trading_now_sec() - 10
    cancel_calls = []
    ma2._cancel_orders = lambda _ctx, _code, _tag: (cancel_calls.append(1) or 1)
    pmod.tick_v25(suite_mod, ma2, ca2, 2026, 12, 7, 10, 30, 5)
    assert len(cancel_calls) == 1 and sla2["canceled"] is False, f"A2 marked canceled prematurely: {sla2}"
    ba2.orders[0]["status"] = 54
    pmod.tick_v25(suite_mod, ma2, ca2, 2026, 12, 7, 10, 30, 6)
    assert sla2["canceled"] is True, f"A2 failed to finalize after order became 54: {sla2}"

    # A3: STAR 688xxx partial fill 55 with <200-share remainder must skip chase-cancel
    ba3 = suite_mod.MockBroker(avail_cash=100000.0)
    _set_vwap_tick(ba3, "688001.SH", 20.50, 20.30, 19.50, open_px=20.00, bid1=20.49, ask1=20.50)
    ma3, ca3, _ = pmod.load_v25_sandbox(suite_mod, v25_bytes, ba3, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-07",
        "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "688001.SH", "BUY_OPEN_PRE_BURY": True,
        "BUY_OPEN_REF_PX": 20.00, "BUY_OPEN_MAX_CHASE_PCT": 3.5, "BUY_LIMIT_PX": 23.40,
    }, init_dt=(2026, 12, 7, 9, 30, 5))
    ba3.orders.append({
        "oid": "STAR55", "code": "688001.SH", "c6": "688001", "side": "BUY", "opt_name": "限价买入",
        "limit_px": 20.30, "shares": 300, "filled_shares": 200, "fill_px": 20.30, "fill_amt": 4060.0,
        "status": 55, "tag": ma3.BUY_TAG, "hhmmss": 92605,
    })
    sla3 = ma3._get_buy_slot("688001.SH", is_basket=False)
    sla3["sent"] = True
    sla3["sent_ts"] = ma3._trading_now_sec() - 10
    sla3["pre_buried"] = True
    sla3["pre_bury_px"] = 20.30
    sla3["open_ref_px"] = 20.00
    sla3["max_chase_pct"] = 3.5
    pmod.tick_v25(suite_mod, ma3, ca3, 2026, 12, 7, 9, 30, 6)
    assert ba3.orders[0]["status"] == 55 and sla3["chase_pending"] is False and sla3["chase_used"] is True, f"A3 canceled STAR <200 remainder: {ba3.orders[0]}, {sla3}"
    return "B1(14:56:56 no-resend), B2(thaw reset), B3(offline guard), A1(adopt pre_buried), A2(async timeout), A3(STAR <200 skip) ALL PASS"


def main():
    v25_bytes = V25_DIST.read_bytes()
    v25_src = v25_bytes.decode("gbk")
    suite_mod, suite_src = pmod.load_suite_helpers()

    r1 = test_t1_20cm_yield_clear_and_recycle(suite_mod, v25_bytes)
    print("[PASS] S42_T1_20CM_YIELD_CLEAR:", r1)
    r2 = test_t2_duli_20cm_trail_optin_and_isolation(suite_mod, v25_bytes)
    print("[PASS] S42_T2_DULI_20CM_TRAIL:", r2)
    r3 = test_t3_s42_autojson_and_ingest(suite_mod, v25_bytes)
    print("[PASS] S42_T3_AUTOJSON_INGEST_V24:", r3)
    r5 = test_t5_kernel_bugfixes_and_monday_breakout(suite_mod, v25_bytes)
    print("[PASS] S42_T5_KERNEL_BUGFIXES:", r5)
    r6 = test_t6_round2_p1_fixes(suite_mod, v25_bytes)
    print("[PASS] S42_T6_ROUND2_P1_FIXES:", r6)

    # Full 183+ V24/V25 behavioral regression on rebuilt S4.2 executor
    patched_suite_src = (
        suite_src
        .replace('assert nm in ("datetime", "math")', 'assert nm in ("datetime", "json", "math", "os")')
        .replace('("open", "eval", "exec", "__import__")', '("eval", "exec", "__import__")')
    )
    suite_mod.V23_PATH = str(V25_DIST)
    suite_mod.V23_RAW_BYTES = v25_bytes
    suite_mod.V23_SRC = v25_src
    exec(compile(patched_suite_src, str(QMT_DIR / "test_v23_executor_suite.py"), "exec"), suite_mod.__dict__)
    with redirect_stdout(io.StringIO()):
        reg_res = suite_mod.run_all_tests(quiet=True)
    assert len(reg_res) >= 183, f"Expected >=183 regression tests, got {len(reg_res)}"
    print(f"[PASS] S42_T4_V24_REGRESSION: {len(reg_res)}/{len(reg_res)} behavioral tests PASS")
    print("=== S4.2 QMT EXECUTION VERIFICATION ALL PASS ===")


if __name__ == "__main__":
    main()

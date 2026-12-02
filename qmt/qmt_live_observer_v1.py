#encoding:gbk
"""
中金财富大 QMT 纯只读账户状态同步器 (qmt_live_observer_v1)
========================================================
硬安全原则:
  - 零交易代码: 全文不含 passorder / cancel, 绝不可能触发任何买单/卖单/撤单
  - 单向只读回传: 仅将本机真实资金/持仓/委托/成交同步至 Mac 共享目录 qmt_bridge
  - 低频轻量: 每5秒检测一次, 仅在持仓/委托/成交变化或每15秒落盘一次(约1KB JSON)
"""
from datetime import datetime
import json
import os
import time

ACCOUNT_ID = "18890995"
BRIDGE_DIR = r"\\tsclient\qmt_bridge"
HEARTBEAT_SEC = 15

_STATE = {
    "last_push_ts": 0.0,
    "last_digest": "",
    "last_err_ts": 0.0,
    "ok_logged": False,
}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _today_str():
    return datetime.now().strftime("%Y-%m-%d")


def _log(msg):
    print("[{0}][QMT_OBSERVER] {1}".format(_now_str(), msg))


def _f(obj, names, default=0.0):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass
    return float(default)


def _i(obj, names, default=0):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            try:
                return int(v)
            except Exception:
                pass
    return int(default)


def _s(obj, names, default=""):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            sv = str(v).strip()
            if sv:
                return sv
    return str(default)


def _norm_code(obj):
    raw = _s(obj, ("m_strInstrumentID",), "")
    ex = _s(obj, ("m_strExchangeID",), "").upper()
    if "." in raw:
        return raw.upper()
    if ex in ("SH", "SZ", "BJ") and raw:
        return "{0}.{1}".format(raw, ex)
    if len(raw) == 6 and raw.isdigit():
        if raw.startswith(("5", "6", "9")):
            return raw + ".SH"
        if raw.startswith(("0", "1", "2", "3")):
            return raw + ".SZ"
        return raw + ".BJ"
    return raw


def _collect_snapshot():
    accts = get_trade_detail_data(ACCOUNT_ID, "STOCK", "ACCOUNT") or []
    acct_info = {}
    if accts:
        a = accts[0]
        acct_info = {
            "available": round(_f(a, ("m_dAvailable",)), 2),
            "balance": round(_f(a, ("m_dBalance", "m_dTotalAsset")), 2),
            "frozen_cash": round(_f(a, ("m_dFrozenCash",)), 2),
            "market_value": round(_f(a, ("m_dInstrumentValue", "m_dMarketValue")), 2),
        }

    positions = []
    for p in (get_trade_detail_data(ACCOUNT_ID, "STOCK", "POSITION") or []):
        vol = _i(p, ("m_nVolume",))
        if vol <= 0:
            continue
        positions.append({
            "code": _norm_code(p),
            "name": _s(p, ("m_strInstrumentName", "m_strOptName"), ""),
            "volume": vol,
            "can_use": _i(p, ("m_nCanUseVolume",)),
            "open_price": round(_f(p, ("m_dOpenPrice", "m_dCostPrice")), 4),
            "market_value": round(_f(p, ("m_dMarketValue",)), 2),
            "float_profit": round(_f(p, ("m_dFloatProfit", "m_dPositionProfit")), 2),
        })

    orders = []
    for o in (get_trade_detail_data(ACCOUNT_ID, "STOCK", "ORDER") or []):
        orders.append({
            "code": _norm_code(o),
            "order_id": _s(o, ("m_strOrderSysID", "m_strOrderID", "m_strOrderRef"), ""),
            "op_type": _i(o, ("m_nOffsetFlag", "m_nOpType", "m_nDirection"), -1),
            "limit_px": round(_f(o, ("m_dLimitPrice",)), 4),
            "vol": _i(o, ("m_nVolumeTotalOriginal", "m_nVolume")),
            "traded_vol": _i(o, ("m_nVolumeTraded",)),
            "status": _i(o, ("m_nOrderStatus",), -1),
            "insert_date": _s(o, ("m_strInsertDate",), ""),
            "insert_time": _s(o, ("m_strInsertTime",), ""),
            "remark": _s(o, ("m_strRemark", "m_strOrderRemark"), ""),
        })

    deals = []
    for d in (get_trade_detail_data(ACCOUNT_ID, "STOCK", "DEAL") or []):
        deals.append({
            "code": _norm_code(d),
            "op_type": _i(d, ("m_nOffsetFlag", "m_nOpType", "m_nDirection"), -1),
            "traded_px": round(_f(d, ("m_dTradedPrice", "m_dPrice")), 4),
            "traded_vol": _i(d, ("m_nVolume", "m_nVolumeTraded")),
            "traded_amt": round(_f(d, ("m_dTradeAmount",)), 2),
            "trade_time": _s(d, ("m_strTradeTime", "m_strInsertTime"), ""),
            "remark": _s(d, ("m_strRemark", "m_strOrderRemark"), ""),
        })

    return {
        "schema": "qmt_live_observer_v1",
        "updated_at": _now_str(),
        "date": _today_str(),
        "account_id": ACCOUNT_ID,
        "broker_online": bool(accts),
        "account": acct_info,
        "positions": positions,
        "orders": orders,
        "deals": deals,
    }


def _push_once(force=False):
    now_ts = time.time()
    try:
        snap = _collect_snapshot()
    except Exception as e:
        if now_ts - _STATE["last_err_ts"] >= 30.0:
            _STATE["last_err_ts"] = now_ts
            _log("读取账户异常: {0}".format(e))
        return

    digest = json.dumps({
        "a": snap["account"],
        "p": snap["positions"],
        "o": snap["orders"],
        "d": snap["deals"],
    }, ensure_ascii=False, sort_keys=True)

    if (not force) and (digest == _STATE["last_digest"]) and (now_ts - _STATE["last_push_ts"] < HEARTBEAT_SEC):
        return

    try:
        out_json = os.path.join(BRIDGE_DIR, "live_account_snapshot.json")
        out_hb = os.path.join(BRIDGE_DIR, "observer_heartbeat.txt")
        payload = json.dumps(snap, ensure_ascii=False, indent=2)
        with open(out_json, "wb") as f:
            f.write(payload.encode("utf-8"))
        hb = "{0} | online={1} | avail={2} | pos={3} | orders={4} | deals={5}\n".format(
            snap["updated_at"],
            snap["broker_online"],
            snap["account"].get("available", 0.0),
            len(snap["positions"]),
            len(snap["orders"]),
            len(snap["deals"]),
        )
        with open(out_hb, "wb") as f:
            f.write(hb.encode("utf-8"))
        _STATE["last_push_ts"] = now_ts
        _STATE["last_digest"] = digest
        if not _STATE["ok_logged"]:
            _STATE["ok_logged"] = True
            _log("已成功同步到 {0} | avail={1} | 持仓={2}只 | 今日委托={3}笔 | 成交={4}笔".format(
                BRIDGE_DIR,
                snap["account"].get("available", 0.0),
                len(snap["positions"]),
                len(snap["orders"]),
                len(snap["deals"]),
            ))
    except Exception as e:
        if now_ts - _STATE["last_err_ts"] >= 30.0:
            _STATE["last_err_ts"] = now_ts
            _log("写入共享目录失败({0}): {1}".format(BRIDGE_DIR, e))


def init(ContextInfo):
    ContextInfo.set_account(ACCOUNT_ID)
    _log("只读账户同步器启动 | ACCOUNT={0} | DIR={1} | 零交易权限".format(ACCOUNT_ID, BRIDGE_DIR))
    _push_once(force=True)
    ContextInfo.run_time("on_timer", "5nSecond", "{0} 00:00:00".format(_today_str()))


def on_timer(ContextInfo):
    _push_once(force=False)


def handlebar(ContextInfo):
    pass

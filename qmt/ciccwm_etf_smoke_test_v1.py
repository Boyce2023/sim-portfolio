#encoding:gbk
"""中金财富大 QMT 0.001 元精度 ETF 条件单实盘冒烟脚本 (Python 3.6.8 / 纯 _G_STATE / R6 防弹版)"""
from datetime import datetime
import math
import time

# ==================== 顶部极简参数区 ====================
DRY_RUN = True                    # 安全铁锁: True=演练只打日志, False=实盘发单
ACCOUNT_ID = "18890995"           # 中金财富普通资金账号(勿填客户号 23270291)
TRADE_DATE = "2026-12-02"         # 当日交易日锁 YYYY-MM-DD
ETF_CODE = "513130.SH"            # 恒生科技ETF(T+0, 约44元/手, 10%涨跌幅)
BUY_TRIGGER_PX = 0.0              # 触发价(填现价上方1-2 tick如0.442); 0.0=不触发仅打盘口
BUY_SHARES = 100                  # 硬限最多100份, 防手误买多
AUTO_SELL_AFTER_SEC = 60          # 成交且可用>=100满60秒后自动bid1-0.002卖平; 0=只买不卖
# ========================================================

STRAT_NAME, BUY_REMARK, SELL_REMARK = "ETF_SMOKE", "ETF_SMOKE_B", "ETF_SMOKE_S"
_ACTIVE_STATUSES = (48, 49, 50, 51, 52, 55)
_ACTIVE_OR_FILLED = (48, 49, 50, 51, 52, 53, 55, 56, 255)
_G_STATE = {}


def _log(msg):
    print("[{0}][{1}] {2}".format(datetime.now().strftime("%H:%M:%S.%f")[:12], STRAT_NAME, msg))


def _f(v, d=0.0):
    if v is None or isinstance(v, bool):
        return d
    try:
        x = float(v)
        return x if math.isfinite(x) else d
    except Exception:
        return d


def _i(v, d=0):
    if v is None or isinstance(v, bool):
        return d
    try:
        x = float(v)
        return int(x) if math.isfinite(x) else d
    except Exception:
        return d


def _round3(v):
    x = _f(v, 0.0)
    return (math.floor(x * 1000.0 + 0.5 + 1e-9) if x >= 0.0 else -math.floor((-x) * 1000.0 + 0.5 + 1e-9)) / 1000.0


def _code6(c):
    s = str(c or "").strip()
    if "." in s:
        return s.split(".")[0]
    if len(s) == 8 and s[:2].upper() in ("SH", "SZ", "BJ") and s[2:].isdigit():
        return s[2:]
    return s


def _valid_etf_code(c):
    if (not isinstance(c, str)) or c != c.strip() or "." not in c:
        return False
    ps = c.split(".")
    return len(ps) == 2 and len(ps[0]) == 6 and ps[0].isdigit() and ps[1] in ("SH", "SZ")


def _is_account_online():
    if DRY_RUN:
        return True
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if (not isinstance(accts, (list, tuple))) or len(accts) == 0:
            return False
        aid_cfg = str(ACCOUNT_ID or "").strip()
        for a in accts:
            aid = str(getattr(a, "m_strAccountID", "") or "").strip()
            if aid_cfg and aid == aid_cfg:
                return True
        return False
    except Exception:
        return False


def _get_avail():
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT") or []
        aid_cfg = str(ACCOUNT_ID or "").strip()
        for a in accts:
            aid = str(getattr(a, "m_strAccountID", "") or "").strip()
            if (not aid) or aid == aid_cfg:
                return max(0.0, _f(getattr(a, "m_dAvailable", 0.0)))
        if len(accts) == 1:
            return max(0.0, _f(getattr(accts[0], "m_dAvailable", 0.0)))
    except Exception as e:
        _log("ERR ACCOUNT查询: {0}".format(e))
    return 0.0


def _get_pos(code):
    c6, tot, can = _code6(code), 0, 0
    try:
        plist = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(plist, (list, tuple)):
            return (0, 0, False)
        for p in plist:
            if _code6(getattr(p, "m_strInstrumentID", "")) == c6:
                iv = _i(getattr(p, "m_nVolume", -1), -1)
                if iv < 0:
                    return (0, 0, False)
                tot += iv
                can += max(0, _i(getattr(p, "m_nCanUseVolume", 0)))
        return (tot, can, True)
    except Exception as e:
        _log("ERR POSITION查询: {0}".format(e))
        return (0, 0, False)


def _order_key(o, idx):
    oid = str(getattr(o, "m_strOrderSysID", "") or "").strip()
    if oid:
        return oid
    oref = str(getattr(o, "m_strOrderRef", "") or "").strip()
    if oref:
        return "REF_" + oref
    ins_tm = str(getattr(o, "m_strInsertTime", "") or "")
    rem = str(getattr(o, "m_strRemark", "") or "")
    px = str(getattr(o, "m_dLimitPrice", "") or "")
    return "SIG_{0}_{1}_{2}_{3}".format(idx, ins_tm, rem, px)


def _snapshot_orders(code):
    keys = {}
    has_active_buy, has_any_buy = False, False
    c6 = _code6(code)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (keys, False, False, False)
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            rem = str(getattr(o, "m_strRemark", "") or getattr(o, "m_strOrderRemark", "") or "")
            st_code = _i(getattr(o, "m_nOrderStatus", -1), -1)
            keys[_order_key(o, idx)] = True
            if BUY_REMARK in rem:
                if st_code in _ACTIVE_STATUSES:
                    has_active_buy = True
                if st_code in _ACTIVE_OR_FILLED:
                    has_any_buy = True
        return (keys, has_active_buy, has_any_buy, True)
    except Exception as e:
        _log("ERR ORDER快照: {0}".format(e))
        return (keys, False, False, False)


def _poll_order(code, remark, skip_keys=None):
    c6 = _code6(code)
    sk = skip_keys if isinstance(skip_keys, dict) else {}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return None
        for idx in range(len(orders) - 1, -1, -1):
            o = orders[idx]
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if _order_key(o, idx) in sk:
                continue
            rem = str(getattr(o, "m_strRemark", "") or getattr(o, "m_strOrderRemark", "") or "")
            if remark in rem:
                return (_i(getattr(o, "m_nOrderStatus", -1), -1), str(getattr(o, "m_strOrderSysID", "") or ""), rem)
    except Exception as e:
        _log("ERR ORDER查询: {0}".format(e))
    return None


def _parse_tick_ts(tk):
    if not isinstance(tk, dict):
        return (None, None)
    raw = tk.get("timetag")
    if raw is None or raw == "" or (isinstance(raw, (int, float)) and (not isinstance(raw, bool)) and raw <= 0):
        raw = tk.get("time")
    if raw is None or raw == "" or isinstance(raw, bool):
        return (None, None)
    dt_cls = type(datetime.now())
    if isinstance(raw, (int, float)):
        val = _f(raw, 0.0)
        if val <= 0.0:
            return (None, None)
        try:
            if 1e12 <= val < 1e13:
                dt = dt_cls.fromtimestamp(val / 1000.0)
                return (dt.strftime("%Y-%m-%d"), val / 1000.0)
            if 1e9 <= val < 1e11:
                dt = dt_cls.fromtimestamp(val)
                return (dt.strftime("%Y-%m-%d"), val)
            if 19900101000000 <= val <= 20991231235959:
                raw = str(int(val))
            else:
                return (None, None)
        except Exception:
            return (None, None)
    s = str(raw).strip()
    if not s:
        return (None, None)
    s_head = s.split(".")[0][:19]
    for fmt in ("%Y%m%d %H:%M:%S", "%Y%m%d%H%M%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = dt_cls.strptime(s_head, fmt)
            return (dt.strftime("%Y-%m-%d"), dt.timestamp())
        except Exception:
            pass
    return (None, None)


def _read_tick(ContextInfo, code):
    try:
        ticks = ContextInfo.get_full_tick([code])
        tk = ticks.get(code) if isinstance(ticks, dict) else None
    except Exception as e:
        _log("ERR get_full_tick: {0}".format(e))
        tk = None
    if not isinstance(tk, dict):
        return (0.0, 0.0, 0.0, 0.0, "", "N/A", None)
    last_px = max(0.0, _f(tk.get("lastPrice")))
    ask_a, bid_a = tk.get("askPrice") or [], tk.get("bidPrice") or []
    ask1 = max(0.0, _f(ask_a[0])) if isinstance(ask_a, (list, tuple)) and len(ask_a) > 0 else 0.0
    bid1 = max(0.0, _f(bid_a[0])) if isinstance(bid_a, (list, tuple)) and len(bid_a) > 0 else 0.0
    last_close = max(0.0, _f(tk.get("lastClose")))
    ttag = str(tk.get("timetag", "") or tk.get("time", "") or "")
    tick_date, tick_ts = _parse_tick_ts(tk)
    offset = "N/A"
    if tick_ts is not None:
        try:
            offset = "{0:+.2f}s".format(datetime.now().timestamp() - float(tick_ts))
        except Exception:
            offset = "N/A"
    return (last_px, ask1, bid1, last_close, ttag, offset, tick_date)


def _is_tick_fresh(tick_date, trade_date_str):
    if tick_date is None or tick_date < "2000-01-01":
        return True
    td = str(trade_date_str or "").strip()
    return (not td) or (tick_date >= td)


def _place(ContextInfo, op_type, px, shares, remark):
    side = "BUY" if op_type == 23 else "SELL"
    if DRY_RUN:
        _log("[DRY_RUN模拟{0}] {1} px={2:.3f} shares={3} remark={4}".format(side, ETF_CODE, px, shares, remark))
        return True
    _G_STATE["inflight_order"] = {"code6": _code6(ETF_CODE), "is_buy": (op_type == 23), "remark": remark, "errored": False}
    try:
        passorder(op_type, 1101, ACCOUNT_ID, ETF_CODE, 11, px, shares, STRAT_NAME, 2, remark, ContextInfo)
        infl = _G_STATE.get("inflight_order")
        if isinstance(infl, dict) and infl.get("errored"):
            _log("[LIVE同步预检拒单] {0} {1} px={2:.3f} remark={3}".format(side, ETF_CODE, px, remark))
            return False
        _log("[LIVE已发{0}] {1} px={2:.3f} shares={3} remark={4}".format(side, ETF_CODE, px, shares, remark))
        return True
    except Exception as e:
        _log("ERR passorder({0}): {1}".format(side, e))
        return False
    finally:
        _G_STATE["inflight_order"] = None


def _on_quote_noop(*args, **kwargs):
    pass


def init(ContextInfo):
    global _G_STATE
    _G_STATE = {
        "blocked": False, "date_warned": False, "wait_logged": False, "stale_warned": False,
        "buy_sent": False, "buy_done": False, "buy_shares": 0, "can_use_ts": 0.0,
        "sell_sent": False, "sell_sent_ts": 0.0, "pos_zero_ts": 0.0, "zero_streak": 0,
        "cash_done": False, "avail_at_sell": 0.0, "last_buy_st": None, "last_sell_st": None,
        "last_pos": None, "baseline_oids": {}, "inflight_order": None,
        "buy_err_cnt": 0, "buy_err_ts": 0.0, "sell_err_cnt": 0, "sell_err_ts": 0.0,
    }
    try:
        ContextInfo.set_account(ACCOUNT_ID)
    except Exception as e:
        _log("WARN set_account: {0}".format(e))
    td_ok = isinstance(TRADE_DATE, str) and len(TRADE_DATE) == 10 and TRADE_DATE[4] == "-" and TRADE_DATE[7] == "-"
    trig_ok = isinstance(BUY_TRIGGER_PX, (int, float)) and (not isinstance(BUY_TRIGGER_PX, bool)) and _f(BUY_TRIGGER_PX, -1.0) >= 0.0
    if (
        (not isinstance(DRY_RUN, bool)) or (not td_ok) or (not _valid_etf_code(ETF_CODE)) or (not trig_ok)
        or ACCOUNT_ID == "23270291" or (not isinstance(ACCOUNT_ID, str)) or (not ACCOUNT_ID.isdigit())
        or (not isinstance(BUY_SHARES, int)) or isinstance(BUY_SHARES, bool)
        or BUY_SHARES <= 0 or BUY_SHARES > 100 or (BUY_SHARES % 100 != 0)
    ):
        _G_STATE["blocked"] = True
        _log("[HARD_BLOCK] 参数非法, 仅限18890995/有效ETF代码/100份/合法DRY_RUN与TRADE_DATE")
        return
    if not DRY_RUN:
        bkeys, has_act_b, has_any_b, ord_ok = _snapshot_orders(ETF_CODE)
        tot_init, _, pos_ok = _get_pos(ETF_CODE)
        if not ord_ok or not pos_ok:
            _G_STATE["blocked"] = True
            _log("[HARD_BLOCK] 启动查柜台ORDER/POSITION失败, 拒绝带盲启动")
            return
        _G_STATE["baseline_oids"] = bkeys
        if BUY_TRIGGER_PX > 0.0 and (has_act_b or has_any_b or tot_init > 0):
            _G_STATE["buy_sent"] = True
            _G_STATE["buy_done"] = True
            _G_STATE["buy_shares"] = min(100, BUY_SHARES)
            if has_act_b:
                _G_STATE["cash_done"] = True
                _log("[防重复买入] 启动发现今日已有在途ETF_SMOKE_B挂单, 停止新买")
            elif tot_init > 0:
                _log("[防重复买入] 今日已有持仓({0}份), 跳过重复买入直接监测卖出".format(tot_init))
            else:
                _G_STATE["cash_done"] = True
                _log("[防重复买入] 今日已有ETF_SMOKE_B成交委托且持仓为0, 防止重复买入")
    try:
        ContextInfo.subscribe_quote(ETF_CODE, period="tick", callback=_on_quote_noop)
    except TypeError:
        try:
            ContextInfo.subscribe_quote(ETF_CODE, "tick", "", 0, _on_quote_noop)
        except Exception:
            try:
                ContextInfo.set_universe([ETF_CODE])
            except Exception:
                pass
    except Exception:
        try:
            ContextInfo.set_universe([ETF_CODE])
        except Exception:
            pass
    last_px, ask1, bid1, _, ttag, offset, _ = _read_tick(ContextInfo, ETF_CODE)
    _log("启动完成 | DRY_RUN={0} DATE={1} ETF={2} TRIG={3:.3f} SHARES={4} AUTO_SELL={5}s".format(
        DRY_RUN, TRADE_DATE, ETF_CODE, BUY_TRIGGER_PX, BUY_SHARES, AUTO_SELL_AFTER_SEC))
    _log("账户可用 m_dAvailable={0:.2f} | 行情 last={1:.3f} ask1={2:.3f} bid1={3:.3f} timetag={4} 时钟偏差={5}".format(
        _get_avail(), last_px, ask1, bid1, ttag or "空", offset))
    ContextInfo.run_time("on_timer", "1nSecond", datetime.now().strftime("%Y-%m-%d 00:00:00"))


def on_timer(ContextInfo):
    st = _G_STATE
    if st.get("blocked") or st.get("cash_done"):
        return
    if datetime.now().strftime("%Y-%m-%d") != TRADE_DATE:
        if not st["date_warned"]:
            st["date_warned"] = True
            _log("[DATE_LOCK] TRADE_DATE={0} != 今日, 停止".format(TRADE_DATE))
        return
    now = datetime.now()
    hhmmss = now.hour * 10000 + now.minute * 100 + now.second
    if hhmmss < 93000 or hhmmss >= 145700 or (113000 <= hhmmss < 130000):
        return
    last_px, ask1, bid1, last_close, ttag, offset, tick_date = _read_tick(ContextInfo, ETF_CODE)
    if not _is_tick_fresh(tick_date, TRADE_DATE):
        if not st["stale_warned"]:
            st["stale_warned"] = True
            _log("WARN 过滤隔日旧行情快照: timetag={0} < TRADE_DATE={1}".format(ttag, TRADE_DATE))
        return
    shares = min(100, BUY_SHARES)
    if BUY_TRIGGER_PX <= 0.0:
        if not st["wait_logged"]:
            st["wait_logged"] = True
            _log("BUY_TRIGGER_PX=0.0 不触发 | ask1={0:.3f} bid1={1:.3f} last={2:.3f} offset={3}".format(ask1, bid1, last_px, offset))
        return
    if not st["buy_sent"]:
        if st["buy_err_cnt"] >= 5:
            st["cash_done"] = True
            return
        if st["buy_err_cnt"] > 0 and (time.time() - st["buy_err_ts"] < 2.0):
            return
        if (not DRY_RUN) and (not _is_account_online()):
            return
        if last_px >= BUY_TRIGGER_PX and last_px > 0.0:
            zt_px = _round3(last_close * 1.10) if last_close > 0.0 else 999.0
            bench = ask1 if ask1 > 0.0 else last_px
            buy_px = max(0.001, _round3(min(zt_px, max(bench * 1.018, bench + 0.008))))
            _log("条件触发 last={0:.3f}>={1:.3f} | 可用={2:.2f} 买价={3:.3f}".format(last_px, BUY_TRIGGER_PX, _get_avail(), buy_px))
            if _place(ContextInfo, 23, buy_px, shares, BUY_REMARK):
                st["buy_sent"], st["buy_shares"] = True, shares
            else:
                st["buy_err_cnt"] += 1
                st["buy_err_ts"] = time.time()
        return
    if not st["buy_done"]:
        if DRY_RUN:
            st["buy_done"] = True
        else:
            info = _poll_order(ETF_CODE, BUY_REMARK, st["baseline_oids"])
            if info and info != st["last_buy_st"]:
                st["last_buy_st"] = info
                _log("买单轮询 m_strRemark={0} m_strOrderSysID={1} m_nOrderStatus={2}".format(info[2], info[1] or "空", info[0]))
            if info and info[0] == 56:
                st["buy_done"] = True
            elif info and info[0] in (53, 54, 57):
                _log("买单终结(status={0}), 结束冒烟".format(info[0]))
                st["buy_done"] = st["cash_done"] = True
        return
    if not st["sell_sent"]:
        if (not DRY_RUN) and (not _is_account_online()):
            return
        tot, can, pos_ok = _get_pos(ETF_CODE)
        if pos_ok and (tot, can) != st["last_pos"]:
            st["last_pos"] = (tot, can)
            _log("持仓验证 POSITION m_nVolume={0} m_nCanUseVolume={1}".format(tot, can))
        if AUTO_SELL_AFTER_SEC <= 0:
            _log("AUTO_SELL_AFTER_SEC=0 只买不卖完成")
            st["cash_done"] = True
            return
        if DRY_RUN or (pos_ok and can >= st["buy_shares"]):
            if st["can_use_ts"] == 0.0:
                st["can_use_ts"] = time.time()
                _log("T+0可卖确认(can={0}), {1}s后自动卖平".format(shares if DRY_RUN else can, AUTO_SELL_AFTER_SEC))
            elif time.time() - st["can_use_ts"] >= AUTO_SELL_AFTER_SEC:
                if st["sell_err_cnt"] >= 5:
                    st["cash_done"] = True
                    return
                if st["sell_err_cnt"] > 0 and (time.time() - st["sell_err_ts"] < 2.0):
                    return
                bench = bid1 if bid1 > 0.0 else last_px
                if bench <= 0.0:
                    return
                dt_px = max(0.001, _round3(last_close * 0.90)) if last_close > 0.0 else 0.001
                sell_px = max(0.001, _round3(max(dt_px, bench - 0.002)))
                st["avail_at_sell"] = _get_avail()
                if _place(ContextInfo, 24, sell_px, st["buy_shares"], SELL_REMARK):
                    st["sell_sent"], st["sell_sent_ts"] = True, time.time()
                else:
                    st["sell_err_cnt"] += 1
                    st["sell_err_ts"] = time.time()
        return
    sell_filled_56 = DRY_RUN
    if not DRY_RUN:
        info = _poll_order(ETF_CODE, SELL_REMARK, st["baseline_oids"])
        if info and info != st["last_sell_st"]:
            st["last_sell_st"] = info
            _log("卖单轮询 m_strRemark={0} m_strOrderSysID={1} m_nOrderStatus={2}".format(info[2], info[1] or "空", info[0]))
        if info and info[0] == 56:
            sell_filled_56 = True
        elif info and info[0] in (53, 54, 57):
            _log("卖单异常终结(status={0}), 停止".format(info[0]))
            st["cash_done"] = True
            return
        if not _is_account_online():
            st["zero_streak"] = 0
            return
    tot, _, pos_ok = _get_pos(ETF_CODE)
    if (not DRY_RUN) and pos_ok and tot > 0:
        st["zero_streak"] = 0
    if st["pos_zero_ts"] == 0.0:
        if DRY_RUN:
            st["pos_zero_ts"] = time.time()
            _log("持仓已归零, 卖出至清仓耗时={0:.2f}s".format(st["pos_zero_ts"] - st["sell_sent_ts"]))
        elif pos_ok and tot == 0:
            st["zero_streak"] += 1
            if sell_filled_56 or st["zero_streak"] >= 2:
                st["pos_zero_ts"] = time.time()
                _log("持仓已归零, 卖出至清仓耗时={0:.2f}s".format(st["pos_zero_ts"] - st["sell_sent_ts"]))
    if st["pos_zero_ts"] > 0.0:
        cur_avail = _get_avail()
        if DRY_RUN or cur_avail > st["avail_at_sell"] + 0.5:
            now_ts = time.time()
            _log("资金已回笼 m_dAvailable={0:.2f} | 清仓后回笼={1:.2f}s | 卖单总耗时={2:.2f}s".format(
                cur_avail, now_ts - st["pos_zero_ts"], now_ts - st["sell_sent_ts"]))
            st["cash_done"] = True


def orderError_callback(ContextInfo, passorderInfo, msg=""):
    try:
        err_id = ""
        err_msg = str(msg or "")
        op_val = -1
        rem_val = ""
        if isinstance(passorderInfo, dict):
            err_id = passorderInfo.get("m_nErrorID", "")
            err_msg = err_msg or str(passorderInfo.get("m_strErrorMsg", "") or "")
            op_val = _i(passorderInfo.get("opType", -1), -1)
            rem_val = str(passorderInfo.get("userOrderId", "") or passorderInfo.get("strategyName", "") or "")
        elif passorderInfo is not None and (not isinstance(passorderInfo, (str, bytes, int, float, bool))):
            for k in ("m_nErrorID",):
                try:
                    err_id = getattr(passorderInfo, k, "")
                except Exception:
                    pass
            if not err_msg:
                try:
                    err_msg = str(getattr(passorderInfo, "m_strErrorMsg", "") or "")
                except Exception:
                    pass
            try:
                op_val = _i(getattr(passorderInfo, "opType", -1), -1)
            except Exception:
                pass
            try:
                rem_val = str(getattr(passorderInfo, "userOrderId", "") or getattr(passorderInfo, "strategyName", "") or "")
            except Exception:
                pass
        else:
            err_msg = err_msg or str(passorderInfo or "")
        _log("[ORDER_ERROR回调] errId={0} op={1} remark={2} msg={3}".format(err_id, op_val, rem_val or "NONE", err_msg))
        infl = _G_STATE.get("inflight_order")
        if isinstance(infl, dict):
            infl["errored"] = True
            return
        is_b = (op_val == 23) or (BUY_REMARK in rem_val)
        is_s = (op_val == 24) or (SELL_REMARK in rem_val)
        if is_b or ((not is_s) and _G_STATE.get("buy_sent") and (not _G_STATE.get("buy_done"))):
            _G_STATE["buy_sent"] = False
            _G_STATE["buy_err_cnt"] = int(_G_STATE.get("buy_err_cnt", 0)) + 1
            _G_STATE["buy_err_ts"] = time.time()
        elif is_s or _G_STATE.get("sell_sent"):
            _G_STATE["sell_sent"] = False
            _G_STATE["sell_err_cnt"] = int(_G_STATE.get("sell_err_cnt", 0)) + 1
            _G_STATE["sell_err_ts"] = time.time()
    except Exception as e:
        _log("ERR orderError_callback: {0}".format(e))


def handlebar(ContextInfo):
    pass

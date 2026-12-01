#encoding:gbk
"""
V22.0 短线策略 · 中金财富大 QMT 内置 Python 半自动执行器 (v2.2 审计+3.5%宽容必成终极版)
=============================================================================
已完整覆盖 V22.0 全部七策略(一进二/二进三/三进四/四进五/超跌/20cm/高标) + 独立五板全部买卖机制:
  [买入]
    1. 09:26 开盘直买预埋 (+0.5% 限价不追急拉; 有旧股斩仓则自动等卖旧回笼后秒买)
    2. 盘中突破条件单 (2% 笼子顶格穿价 min(涨停, 卖一*1.018), 到 10:30/11:30 未成自动撤单)
  [卖出全矩阵]
    3. 09:26 早盘破位斩仓 (open<=斩仓线) 与 极高开止盈 (如二进三封板次日>9.2%非一字 / 高标开越异动线)
    4. 盘前预挂固定限价止盈单 (20cm +12%/动态、超跌阶梯、高标93%异动、独立五板95%线: 0毫秒守株待兔;
       若至 14:55 仍未成且需清仓, 自动先撤高挂止盈单再按笼子底格清仓!)
    5. 一进二专属: 10:30 分时均价线(VWAP)破位弱斩 + 14:30 曾封板炸板抢跑
    6. 二进三/三进四/四进五专属: 日内最高摸+8.5%激活 -> 13:45 后回落破护利线(+6.5%/+7.0%/+5.0%)且未封板止盈
    7. 14:55 智能尾盘清留: 支持「首次真阳断板自动免死留仓」与「超跌跌超-1.5%才清」
    8. 卖单防跳水漏成自动追卖: 发出 12 秒仍未成且非跌停封死, 自动撤旧重按最新买一*0.982追卖(最多3次)
  [安全铁锁]
    - Python 3.6.8 零磁盘零外网纯净沙盒; DRY_RUN 默认 True; TRADE_DATE 当日日期锁; 全局+柜台双防重单
"""
from datetime import datetime

# ==================== 每日 09:26 只需粘贴操作卡给出的参数区 ====================
DRY_RUN = True                    # 安全铁锁: True=演练只打日志, False=发实盘委托
ACCOUNT_ID = "18890995"           # 中金财富普通股票资金账号 (勿填客户号 23270291)
TRADE_DATE = "2026-11-30"         # 当日交易日锁 (必须等于今天 YYYY-MM-DD, 否则拒单)

# --- [模块 A] 买入任务 (不买则 BUY_MODE = "NONE") ---
BUY_MODE = "NONE"                 # "NONE" | "OPEN_DIRECT"(直买) | "BREAKOUT"(盘中突破条件单)
BUY_CODE = ""                     # 代码加后缀, 如 "002651.SZ" / "603960.SH" / "301306.SZ"
BUY_TRIGGER_PX = 0.0              # 突破触发价 (BREAKOUT 专用, 现价>=此价瞬间笼子顶格扫入)
BUY_LIMIT_PX = 0.0                # 买单涨停上限价 (直买填今日涨停价; 突破也填今日涨停价)
BUY_OPEN_REF_PX = 0.0             # 开盘参考价 (09:25正式开盘价, 用于算直买最高容忍追价上限)
BUY_OPEN_MAX_CHASE_PCT = 3.5      # 直买最高容忍溢价% (5年5m实证: +0.5%放跑83%胜率大牛, +2.5%~+3.5%最优!)
BUY_CANCEL_HHMM = 1030            # 超时撤单时间 (三进四=1030, 一进二/高标=1130)
BUY_CASH_RATIO = 0.995            # 单仓资金使用比例
BUY_MIN_CASH = 20000.0            # 最低资金门槛(元): 防旧股未回笼前拿零头乱买

# --- [模块 B] 持仓卖出守卫 (无持仓则 SELL_CODE = "") ---
SELL_CODE = ""                    # 在持代码加后缀, 如 "600722.SH"
SELL_STRATEGY = "s_2to3"          # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_pry|s_20cm|s_5ban
SELL_PRE_CLOSE = 0.0              # 昨日收盘价
SELL_ZT_PX = 0.0                  # 今日涨停价
SELL_0925_CUT_BELOW = 0.0         # 早盘低开破位斩仓线: open<=此价于09:26预埋卖 (0=关)
SELL_0925_TP_ABOVE = 0.0          # 早盘极高开止盈线: open>=此价且非一字于09:26预埋卖 (0=关, 如二进三+9.2%)
SELL_PRE_LIMIT_TP_PX = 0.0        # 盘前预挂守株待兔止盈价 (09:26直接挂单等扫: 20cm/超跌/高标93%/五板95%, 0=关)
SELL_1030_VWAP_CUT = False        # 一进二专属: 10:30 未封板且现价<分时均价线(VWAP)立刻弱斩
SELL_1430_ZHA_BAN_RUN = False     # 一进二专属: 14:30 后曾摸涨停但当前未封死 -> 炸板抢跑
SELL_GUARD_START_HHMM = 1345      # 护利监控生效时间 (1345; 填0关闭护利监控)
SELL_GUARD_ACTIVATE_PCT = 8.5     # 护利激活线: 日内最高涨幅>=+8.5%
SELL_GUARD_FLOOR_PCT = 6.5        # 护利回落线: 二进三/四进五=6.5, 三进四高风=7.0/低风=5.0
SELL_1455_MODE = "CLOSE_NOT_ZT"   # "NONE"(不尾盘卖) | "CLOSE_NOT_ZT"(未封必清) | "KEEP_TRUE_YANG"(首次真阳免死) | "DROP_1_5"(超跌跌超1.5%清)
SELL_1455_YANG_MIN_PCT = 0.0      # KEEP_TRUE_YANG 最小涨幅要求 (三进四/二进三/高标/四进五=0.0, 一进二3板=2.0)
# =================================================================================

STRAT_TAG = "V22_SEMI_AUTO"
TP_TAG = "V22_PRE_TP"

_G_STATE = {
    "date": "",
    "buy_sent": False,
    "buy_canceled": False,
    "pre_tp_sent": False,
    "pre_tp_canceled": False,
    "sell_active": False,
    "sell_reason": "",
    "sell_attempts": 0,
    "sell_last_ts": 0,
    "guard_armed": False,
    "date_warned": False,
    "wait_cash_logged": False,
}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _today_str():
    return datetime.now().strftime("%Y-%m-%d")


def _hhmmss_int():
    now = datetime.now()
    return now.hour * 10000 + now.minute * 100 + now.second


def _now_sec():
    now = datetime.now()
    return now.hour * 3600 + now.minute * 60 + now.second


def _log(msg):
    print("[{0}][{1}] {2}".format(_now_str(), STRAT_TAG, msg))


def _is_sealed_zt(tick, zt_px):
    if not tick or zt_px <= 0:
        return False
    last_px = float(tick.get("lastPrice", 0) or 0)
    bids = tick.get("bidPrice") or [0]
    asks = tick.get("askVol") or [1]
    bid1 = float(bids[0]) if len(bids) > 0 else 0.0
    ask1_vol = float(asks[0]) if len(asks) > 0 else 1.0
    return (last_px >= zt_px - 0.005) and (bid1 >= zt_px - 0.005) and (ask1_vol <= 0)


def _is_sealed_dt(tick, dt_floor):
    if not tick or dt_floor <= 0:
        return False
    last_px = float(tick.get("lastPrice", 0) or 0)
    asks = tick.get("askPrice") or [0]
    bids = tick.get("bidVol") or [1]
    ask1 = float(asks[0]) if len(asks) > 0 else 0.0
    bid1_vol = float(bids[0]) if len(bids) > 0 else 1.0
    return (last_px <= dt_floor + 0.005) and (ask1 <= dt_floor + 0.005) and (bid1_vol <= 0)


def _calc_vwap(tick):
    """自适应计算当日分时均价线 VWAP (自动兼容 QMT volume 为手或股两种口径)"""
    amt = float(tick.get("amount", 0) or 0)
    vol = float(tick.get("volume", 0) or 0)
    last_px = float(tick.get("lastPrice", 0) or 0)
    if amt <= 0 or vol <= 0 or last_px <= 0:
        return 0.0
    v1 = amt / vol
    v2 = amt / (vol * 100.0)
    # 哪个更接近现价 last_px 就取哪个
    if abs(v2 - last_px) < abs(v1 - last_px):
        return v2 if (0.5 * last_px <= v2 <= 1.5 * last_px) else 0.0
    return v1 if (0.5 * last_px <= v1 <= 1.5 * last_px) else 0.0


def _calc_cage_buy_px(tick, zt_cap):
    """2%价格笼子顶格买价: 严格不超 ask1*1.018 (卖盘稀疏时绝不被 ask5 撑破 2% 笼子变废单)"""
    last_px = float(tick.get("lastPrice", 0) or 0)
    asks = tick.get("askPrice") or []
    ask1 = float(asks[0]) if len(asks) >= 1 and float(asks[0]) > 0 else 0.0
    if ask1 <= 0:
        # 卖一为0通常为封死涨停, 直接用涨停上限排队
        px = round(zt_cap, 2) if zt_cap > 0 else round(last_px * 1.018, 2)
    else:
        px = round(ask1 * 1.018, 2)
        if zt_cap > 0:
            px = min(px, round(zt_cap, 2))
    return round(px, 2)


def _calc_cage_sell_px(tick, dt_floor):
    last_px = float(tick.get("lastPrice", 0) or 0)
    open_px = float(tick.get("open", 0) or 0)
    ref_px = last_px if last_px > 0 else open_px
    bids = tick.get("bidPrice") or []
    bid1 = float(bids[0]) if len(bids) >= 1 and float(bids[0]) > 0 else ref_px
    return round(max(dt_floor, round(bid1 * 0.982, 2)), 2)


def _get_avail_cash():
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if accts:
            return float(getattr(accts[0], "m_dAvailable", 0.0) or 0.0)
    except Exception as e:
        _log("ERR _get_avail_cash: {0}".format(e))
    return 0.0


def _get_pos_volumes(stock_code):
    code6 = stock_code.split(".")[0]
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION") or []
        for p in pos_list:
            if str(getattr(p, "m_strInstrumentID", "")) == code6:
                return (
                    int(getattr(p, "m_nVolume", 0) or 0),
                    int(getattr(p, "m_nCanUseVolume", 0) or 0),
                )
    except Exception as e:
        _log("ERR _get_pos_volumes: {0}".format(e))
    return (0, 0)


def _has_active_or_filled_order(stock_code, tag=STRAT_TAG):
    code6 = stock_code.split(".")[0]
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER") or []
        for o in orders:
            if str(getattr(o, "m_strInstrumentID", "")) != code6:
                continue
            status = int(getattr(o, "m_nOrderStatus", -1))
            if status in (53, 54, 57):
                continue
            remark = str(getattr(o, "m_strRemark", "") or "") + "|" + str(getattr(o, "m_strOptName", "") or "")
            if tag in remark:
                return True
    except Exception:
        pass
    return False


def _cancel_orders(ContextInfo, stock_code, tag_filter=None):
    """撤掉指定股票的可撤委托, 返回撤单笔数"""
    code6 = stock_code.split(".")[0]
    cnt = 0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER") or []
        for o in orders:
            inst = str(getattr(o, "m_strInstrumentID", ""))
            remark = str(getattr(o, "m_strRemark", "") or "") + "|" + str(getattr(o, "m_strOptName", "") or "")
            status = int(getattr(o, "m_nOrderStatus", -1))
            oid = str(getattr(o, "m_strOrderSysID", ""))
            if inst != code6 or status not in (49, 50, 52):
                continue
            if tag_filter and (tag_filter not in remark):
                continue
            if DRY_RUN:
                _log("[DRY_RUN演练撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
            else:
                cancel(oid, ACCOUNT_ID, "stock", ContextInfo)
                _log("[LIVE已发撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
            cnt += 1
    except Exception as e:
        _log("ERR _cancel_orders: {0}".format(e))
    return cnt


def _send_order(ContextInfo, is_buy, stock_code, limit_px, shares, reason, tag=STRAT_TAG):
    op_type = 23 if is_buy else 24
    side = "BUY" if is_buy else "SELL"
    if is_buy and shares < 100:
        _log("SKIP BUY {0}: 股数={1} 不足1手 ({2})".format(stock_code, shares, reason))
        return False
    if shares <= 0:
        _log("SKIP {0} {1}: 可用股数=0 ({2})".format(side, stock_code, reason))
        return False
    if DRY_RUN:
        _log("[DRY_RUN演练-未发真单] {0} {1} 股数={2} 限价={3:.2f} 原因={4}".format(
            side, stock_code, shares, limit_px, reason))
        return True
    passorder(op_type, 1101, ACCOUNT_ID, stock_code, 11, round(limit_px, 2),
              shares, tag, 2, ContextInfo)
    _log("[LIVE已发实盘委托] {0} {1} 股数={2} 限价={3:.2f} 原因={4}".format(
        side, stock_code, shares, limit_px, reason))
    return True


def _trigger_sell_chase(ContextInfo, st, tk, dt_floor, reason, px_override=None):
    """激活卖出并自带「12秒未成自动撤旧重追(最多3次)」防跳水漏单"""
    if _is_sealed_dt(tk, dt_floor):
        if not st["sell_active"]:
            st["sell_active"] = True
            st["sell_reason"] = reason
            _log("一字/封死跌停暂缓卖单(DtDefer顺延): {0} ({1})".format(SELL_CODE, reason))
        return
    # 若盘前挂过守株待兔高价止盈单, 必须先撤单释放冻结股数!
    if st["pre_tp_sent"] and (not st["pre_tp_canceled"]):
        c = _cancel_orders(ContextInfo, SELL_CODE, TP_TAG)
        st["pre_tp_canceled"] = True
        st["sell_active"] = True
        st["sell_reason"] = reason
        st["sell_last_ts"] = _now_sec() - 10  # 下一帧(3秒后)股数解冻即刻砸出
        _log("已先撤高挂止盈单(撤{0}笔), 下一帧立刻按笼子底格卖出: {1}".format(c, reason))
        return

    _, can_sell = _get_pos_volumes(SELL_CODE)
    if can_sell <= 0:
        st["sell_active"] = True
        st["sell_attempts"] = 99
        return

    sell_px = px_override if px_override is not None else _calc_cage_sell_px(tk, dt_floor)
    if _send_order(ContextInfo, False, SELL_CODE, sell_px, can_sell, reason):
        st["sell_active"] = True
        st["sell_reason"] = reason
        st["sell_attempts"] += 1
        # 09:30前预埋的卖单, 计时起点锚定 09:30:00, 绝不在 09:30:01 误撤刚排队的早盘卖单
        st["sell_last_ts"] = max(_now_sec(), 9 * 3600 + 30 * 60)


def _maintain_active_sell(ContextInfo, st, tk, dt_floor, hhmmss):
    """卖单发出后若遇极端跳水12秒未成, 自动撤旧单按最新笼子底格重追 (最多3次, 14:56:50前)"""
    if (not st["sell_active"]) or st["sell_attempts"] >= 3 or hhmmss < 93000 or hhmmss >= 145650:
        return
    if _now_sec() - st["sell_last_ts"] < 12:
        return
    if _is_sealed_dt(tk, dt_floor):
        return
    tot, can_sell = _get_pos_volumes(SELL_CODE)
    if tot <= 0:
        st["sell_attempts"] = 99
        return
    # 若仍有未成卖单挂在天上, 撤单并在下一帧按最新买一*0.982重砸
    if (not DRY_RUN) and can_sell == 0:
        c = _cancel_orders(ContextInfo, SELL_CODE, STRAT_TAG)
        if c > 0:
            st["sell_last_ts"] = _now_sec() - 9
            _log("卖单12秒未成已撤旧重追: {0}".format(SELL_CODE))
        return
    if can_sell > 0 and (not DRY_RUN):
        if _has_active_or_filled_order(SELL_CODE, STRAT_TAG):
            c = _cancel_orders(ContextInfo, SELL_CODE, STRAT_TAG)
            if c > 0:
                st["sell_last_ts"] = _now_sec() - 9
                return
        sell_px = _calc_cage_sell_px(tk, dt_floor)
        if _send_order(ContextInfo, False, SELL_CODE, sell_px, can_sell,
                       "卖单未成追卖#{0} ({1})".format(st["sell_attempts"] + 1, st["sell_reason"])):
            st["sell_attempts"] += 1
            st["sell_last_ts"] = _now_sec()


def _check_sell(ContextInfo, st, hhmmss):
    if not SELL_CODE:
        return
    ticks = ContextInfo.get_full_tick([SELL_CODE]) or {}
    tk = ticks.get(SELL_CODE)
    if not tk:
        return
    last_px = float(tk.get("lastPrice", 0) or 0)
    high_px = float(tk.get("high", 0) or 0)
    open_px = float(tk.get("open", 0) or 0)
    if last_px <= 0 and open_px <= 0:
        return

    dt_floor = 0.01
    if SELL_PRE_CLOSE > 0:
        ratio = 0.80 if SELL_CODE.startswith(("30", "68")) else 0.90
        dt_floor = round(SELL_PRE_CLOSE * ratio, 2)

    # 若已激活卖出流程, 转入防漏单追卖维护
    if st["sell_active"]:
        _maintain_active_sell(ContextInfo, st, tk, dt_floor, hhmmss)
        return

    # [卖点 1] 09:25 早盘低开破位斩仓 (09:25:30起提前预埋排队)
    if SELL_0925_CUT_BELOW > 0 and open_px > 0 and open_px <= SELL_0925_CUT_BELOW and hhmmss <= 93500:
        pre_px = round(max(dt_floor, open_px * 0.982), 2) if hhmmss < 93000 else _calc_cage_sell_px(tk, dt_floor)
        _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                            "早盘破位斩仓 open={0:.2f}<={1:.2f}".format(open_px, SELL_0925_CUT_BELOW), pre_px)
        return

    # [卖点 2] 09:25 早盘极高开非一字直接止盈 (二进三>9.2% / 高标越93%异动线)
    is_open_zt = (SELL_ZT_PX > 0) and (open_px >= SELL_ZT_PX - 0.005)
    if SELL_0925_TP_ABOVE > 0 and open_px >= SELL_0925_TP_ABOVE and (not is_open_zt) and hhmmss <= 93500:
        pre_px = round(max(dt_floor, open_px * 0.982), 2) if hhmmss < 93000 else _calc_cage_sell_px(tk, dt_floor)
        _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                            "早盘极高开直接止盈 open={0:.2f}>={1:.2f}".format(open_px, SELL_0925_TP_ABOVE), pre_px)
        return

    # [卖点 3] 盘前预挂固定限价止盈单 (20cm +12%/动态、超跌阶梯、高标93%、独立五板95%: 0毫秒守株待兔!)
    if SELL_PRE_LIMIT_TP_PX > 0 and (not st["pre_tp_sent"]) and hhmmss >= 92530 and hhmmss < 145000:
        # A股2%笼子对卖单只限下界(不低于买一*0.98), 高挂限价止盈卖单只要合法落在[跌停,涨停]且>=买一*0.982即可全天直接挂出守株待兔!
        zt_ok = (SELL_ZT_PX <= 0) or (SELL_PRE_LIMIT_TP_PX <= round(SELL_ZT_PX, 2))
        ref_p = last_px if last_px > 0 else open_px
        floor_ok = (ref_p <= 0) or (SELL_PRE_LIMIT_TP_PX >= round(ref_p * 0.982, 2))
        if zt_ok and floor_ok:
            if (not DRY_RUN) and _has_active_or_filled_order(SELL_CODE, TP_TAG):
                st["pre_tp_sent"] = True
            else:
                _, can_sell = _get_pos_volumes(SELL_CODE)
                if _send_order(ContextInfo, False, SELL_CODE, SELL_PRE_LIMIT_TP_PX, can_sell,
                               "预挂守株待兔止盈单 target={0:.2f}".format(SELL_PRE_LIMIT_TP_PX), tag=TP_TAG):
                    st["pre_tp_sent"] = True

    if hhmmss < 93000 or last_px <= 0:
        return

    is_zt = _is_sealed_zt(tk, SELL_ZT_PX)

    # [卖点 4] 一进二专属: 10:30 未封板且破分时均价线(VWAP)弱斩
    if SELL_1030_VWAP_CUT and hhmmss >= 103000 and hhmmss <= 104500 and (not is_zt):
        vwap = _calc_vwap(tk)
        if vwap > 0 and last_px < vwap:
            _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                                "一进二10:30破分时均线弱斩 last={0:.2f}<vwap={1:.2f}".format(last_px, vwap))
            return

    # [卖点 5] 一进二专属: 14:30 后炸板抢跑 (盘中曾封涨停但当前未封死)
    if SELL_1430_ZHA_BAN_RUN and SELL_ZT_PX > 0 and hhmmss >= 143000 and (not is_zt):
        if high_px >= SELL_ZT_PX - 0.005:
            _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                                "一进二14:30炸板抢跑 high={0:.2f} last={1:.2f}".format(high_px, last_px))
            return

    # [卖点 6] 二进三/三进四/四进五专属: 13:45 护利线监控 (摸+8.5%激活 -> 13:45后破护利线止盈)
    if SELL_GUARD_START_HHMM > 0 and SELL_PRE_CLOSE > 0:
        act_px = round(SELL_PRE_CLOSE * (1.0 + SELL_GUARD_ACTIVATE_PCT / 100.0), 2)
        flr_px = round(SELL_PRE_CLOSE * (1.0 + SELL_GUARD_FLOOR_PCT / 100.0), 2)
        if high_px >= act_px and (not st["guard_armed"]):
            st["guard_armed"] = True
            _log("护利开关已激活! {0} 日内最高={1:.2f}>={2:.2f}, 护利线={3:.2f}".format(
                SELL_CODE, high_px, act_px, flr_px))
        if (high_px >= act_px) and hhmmss >= SELL_GUARD_START_HHMM * 100:
            if (last_px <= flr_px) and (not is_zt):
                _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                                    "护利线止盈触发 last={0:.2f}<={1:.2f}".format(last_px, flr_px))
                return

    # [卖点 7] 14:55 智能尾盘清留 (支持首次真阳断板自动免死 / 超跌跌超1.5%才清)
    if SELL_1455_MODE != "NONE" and hhmmss >= 145500 and (not is_zt):
        if SELL_1455_MODE == "CLOSE_NOT_ZT":
            _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                                "14:55未封涨停尾盘清仓 last={0:.2f}".format(last_px))
        elif SELL_1455_MODE == "KEEP_TRUE_YANG":
            min_px = round(SELL_PRE_CLOSE * (1.0 + SELL_1455_YANG_MIN_PCT / 100.0), 2) if SELL_PRE_CLOSE > 0 else 0.0
            is_true_yang = (open_px > 0) and (last_px > open_px) and (last_px >= min_px)
            if is_true_yang:
                st["sell_active"] = True
                st["sell_attempts"] = 99
                _log("14:55触发首次真阳断板免死留仓! open={0:.2f} last={1:.2f}>={2:.2f}".format(
                    open_px, last_px, min_px))
            else:
                _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                                    "14:55断板非真阳尾盘清仓 open={0:.2f} last={1:.2f}".format(open_px, last_px))
        elif SELL_1455_MODE == "DROP_1_5":
            if SELL_PRE_CLOSE > 0 and last_px <= round(SELL_PRE_CLOSE * 0.985, 2):
                _trigger_sell_chase(ContextInfo, st, tk, dt_floor,
                                    "14:55超跌较前收跌超1.5%去弱清仓 last={0:.2f}".format(last_px))
            else:
                st["sell_active"] = True
                st["sell_attempts"] = 99
                _log("14:55超跌跌幅未超1.5%, 继续留仓博弈次日止盈!")


def _check_buy(ContextInfo, st, hhmmss):
    if BUY_MODE == "NONE" or not BUY_CODE or st["buy_sent"]:
        return
    if hhmmss >= BUY_CANCEL_HHMM * 100:
        if not st["buy_canceled"]:
            st["buy_canceled"] = True
            _log("已过买入截止时间 {0}, 自动放弃未触发买单 {1}".format(BUY_CANCEL_HHMM, BUY_CODE))
        return

    need_wait_old = bool(SELL_CODE and (SELL_0925_CUT_BELOW > 0 or SELL_0925_TP_ABOVE > 0))
    if need_wait_old:
        tot_old, can_old = _get_pos_volumes(SELL_CODE)
        if tot_old > 0 or can_old > 0:
            if not st["wait_cash_logged"]:
                st["wait_cash_logged"] = True
                _log("无缝换仓等待中: 旧股 {0} 尚余 {1} 股未回笼, 暂缓买入 {2}".format(
                    SELL_CODE, tot_old, BUY_CODE))
            return

    if BUY_MODE == "BREAKOUT" and hhmmss < 93000:
        return

    avail = _get_avail_cash()
    if avail < BUY_MIN_CASH:
        if not st["wait_cash_logged"]:
            st["wait_cash_logged"] = True
            _log("等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}, 暂不买入 {2}".format(
                avail, BUY_MIN_CASH, BUY_CODE))
        return

    tot_new, _ = _get_pos_volumes(BUY_CODE)
    if (not DRY_RUN) and (_has_active_or_filled_order(BUY_CODE, STRAT_TAG) or tot_new > 0):
        st["buy_sent"] = True
        _log("柜台防重单拦截: {0} 今日已有委托或已持仓".format(BUY_CODE))
        return

    if BUY_MODE == "OPEN_DIRECT":
        if hhmmss < 93000:
            # 09:26 提前预埋: 按 min(涨停价, 开盘价*1.018) 顶格2%笼子排队, 09:30:00 第1毫秒成交不踏空
            base_px = BUY_OPEN_REF_PX if BUY_OPEN_REF_PX > 0 else BUY_LIMIT_PX
            if base_px <= 0:
                return
            lim_px = round(base_px * 1.018, 2)
            if BUY_LIMIT_PX > 0:
                lim_px = min(lim_px, round(BUY_LIMIT_PX, 2))
            shares = int((avail * BUY_CASH_RATIO) / lim_px / 100.0) * 100
            _log("09:26预埋直买 | 可用={0:.2f} 限价={1:.2f} 股数={2}".format(avail, lim_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares, "09:26提前预埋直买(+1.8%笼子顶格)"):
                st["buy_sent"] = True
        else:
            # 09:30 后(含卖旧换仓到位): 实时查卖一价, 只要不超开盘+3.5%宽容带, 立刻按实时卖一*1.018笼子顶格扫进!
            ticks = ContextInfo.get_full_tick([BUY_CODE]) or {}
            tk = ticks.get(BUY_CODE)
            if not tk:
                return
            last_px = float(tk.get("lastPrice", 0) or 0)
            op_px = BUY_OPEN_REF_PX if BUY_OPEN_REF_PX > 0 else float(tk.get("open", 0) or last_px)
            if last_px <= 0 or op_px <= 0:
                return
            max_ok_px = round(op_px * (1.0 + BUY_OPEN_MAX_CHASE_PCT / 100.0), 2)
            asks = tk.get("askPrice") or []
            ask1 = float(asks[0]) if len(asks) >= 1 and float(asks[0]) > 0 else last_px
            if ask1 > max_ok_px:
                # 瞬间拉超 +3.5% 不追, 挂在 max_ok_px 等回踩(前提是不破当前2%笼子下限且<=涨停)
                lim_px = min(max_ok_px, round(BUY_LIMIT_PX, 2)) if BUY_LIMIT_PX > 0 else max_ok_px
                shares = int((avail * BUY_CASH_RATIO) / lim_px / 100.0) * 100
                _log("急拉超+{0:.1f}%({1:.2f}>{2:.2f}), 挂上限等回踩 限价={3:.2f}".format(
                    BUY_OPEN_MAX_CHASE_PCT, ask1, max_ok_px, lim_px))
                if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                               "09:30直买超容忍挂等回踩(上限+{0:.1f}%)".format(BUY_OPEN_MAX_CHASE_PCT)):
                    st["buy_sent"] = True
            else:
                cage_px = _calc_cage_buy_px(tk, BUY_LIMIT_PX)
                shares = int((avail * BUY_CASH_RATIO) / cage_px / 100.0) * 100
                _log("09:30换仓直买 | ask1={0:.2f}<=上限{1:.2f} | 笼子顶格买价={2:.2f} 股数={3}".format(
                    ask1, max_ok_px, cage_px, shares))
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "09:30直买笼子顶格扫入(ask1={0:.2f})".format(ask1)):
                    st["buy_sent"] = True
    elif BUY_MODE == "BREAKOUT":
        ticks = ContextInfo.get_full_tick([BUY_CODE]) or {}
        tk = ticks.get(BUY_CODE)
        if not tk:
            return
        last_px = float(tk.get("lastPrice", 0) or 0)
        if last_px <= 0 or BUY_TRIGGER_PX <= 0:
            return
        if last_px >= BUY_TRIGGER_PX:
            cage_px = _calc_cage_buy_px(tk, BUY_LIMIT_PX)
            shares = int((avail * BUY_CASH_RATIO) / cage_px / 100.0) * 100
            _log("突破触发! last={0:.2f}>={1:.2f} | 可用资金={2:.2f} 笼子顶格买价={3:.2f} 股数={4}".format(
                last_px, BUY_TRIGGER_PX, avail, cage_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                           "盘中突破2%笼子顶格扫板 last={0:.2f}>={1:.2f}".format(last_px, BUY_TRIGGER_PX)):
                st["buy_sent"] = True


def on_timer(ContextInfo):
    st = _G_STATE
    if _today_str() != TRADE_DATE:
        if not st["date_warned"]:
            st["date_warned"] = True
            _log("DATE LOCK 拒单保护: 配置日期={0} != 今天={1}, 自动静默停止!".format(
                TRADE_DATE, _today_str()))
        return
    hhmmss = _hhmmss_int()
    if hhmmss < 92530 or hhmmss > 150030 or (113010 < hhmmss < 125950):
        return
    if BUY_MODE != "NONE" and BUY_CODE and st["buy_sent"] and (not st["buy_canceled"]):
        if hhmmss >= BUY_CANCEL_HHMM * 100:
            _cancel_orders(ContextInfo, BUY_CODE, STRAT_TAG)
            st["buy_canceled"] = True
    _check_sell(ContextInfo, st, hhmmss)
    _check_buy(ContextInfo, st, hhmmss)


def init(ContextInfo):
    ContextInfo.set_account(ACCOUNT_ID)
    for k in _G_STATE:
        _G_STATE[k] = False if isinstance(_G_STATE[k], bool) else (0 if isinstance(_G_STATE[k], int) else "")
    _G_STATE["date"] = TRADE_DATE
    subs = [c for c in [BUY_CODE, SELL_CODE] if c]
    if subs:
        try:
            ContextInfo.set_universe(subs)
        except Exception:
            pass
    _log("启动完成(v2.2审计+3.5%宽容终极版) | DRY_RUN={0} | DATE={1} | SELL={2}({3}) | BUY={4}({5})".format(
        DRY_RUN, TRADE_DATE, SELL_CODE or "无", SELL_STRATEGY, BUY_MODE, BUY_CODE or "无"))
    ContextInfo.run_time("on_timer", "1nSecond", "2026-01-01 09:25:30")


def handlebar(ContextInfo):
    pass

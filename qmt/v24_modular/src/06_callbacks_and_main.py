# -*- coding: utf-8 -*-
"""
MODULE 06: 回调与主调度入口 (orderError / deal / account / on_timer / init / handlebar)
依赖: 01_config_and_state, 02_broker_and_clock, 03_ledger_and_reconcile, 04_sell_guard, 05_buy_engine
"""
# === MODULE_HEADER_END ===


def _is_cb_session_ready(st, info):
    if DRY_RUN or st.get("config_blocked") or (not st.get("initialized")):
        return False
    if _today_str() != TRADE_DATE:
        return False
    hhmmss = _hhmmss_int()
    if hhmmss < 92530 or hhmmss >= 150000 or (113000 <= hhmmss < 130000):
        return False
    raw_aid = _extract_info_field(info, ("m_strAccountID", "accountID", "account_id"))
    if raw_aid is not None and str(raw_aid).strip():
        if str(raw_aid).strip() != str(ACCOUNT_ID or "").strip():
            return False
    return True


def orderError_callback(ContextInfo, passorderInfo, msg=""):
    """
    R5-P1-2+R6: 接管大 QMT 柜台本地/网关同步预检废单(不进 ORDER 列表):
      - 异常安全访问 passorderInfo (兼容对象/dict/str/None 与 SH600000/SZ000001 格式)
      - 同步回调标记 inflight_order['errored']=True 阻止误置 sent=True
      - 异步回调仅匹配真正在途未终结槽位并在 2 秒退避上限内受控恢复
    """
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st

        raw_code = _extract_info_field(passorderInfo, ("orderCode", "stockCode", "code", "m_strInstrumentID"))
        raw_op = _extract_info_field(passorderInfo, ("opType", "op_type", "m_nOpType"))
        raw_tag = _extract_info_field(passorderInfo, ("userOrderId", "strategyName", "m_strRemark", "m_strOrderRemark", "tag"))
        try:
            msg_str = str(msg or "")
        except Exception:
            msg_str = ""
        try:
            info_str = passorderInfo if isinstance(passorderInfo, str) else ""
        except Exception:
            info_str = ""
        search_txt = msg_str + " " + info_str

        c6 = _norm_err_code6(raw_code)
        tag_str = str(raw_tag or "")
        op_int = _safe_int(raw_op, -1)

        if not tag_str:
            for tg in (TP_TAG, BUY_TAG, SELL_TAG):
                if tg in search_txt:
                    tag_str = tg
                    break
        if not c6:
            all_cfg_codes = [BUY_CODE] + list(BUY_BASKET or []) + _get_all_sell_codes()
            for cc in all_cfg_codes:
                cc6 = _code6(cc)
                if cc6 and (cc in search_txt or cc6 in search_txt):
                    c6 = cc6
                    break

        infl = st.get("inflight_order")
        is_sync = False
        if isinstance(infl, dict):
            if (not c6) or (c6 == infl.get("code6")):
                is_sync = True
                if not c6:
                    c6 = str(infl.get("code6") or "")
                if not tag_str:
                    tag_str = str(infl.get("tag") or "")
                if op_int not in (23, 24):
                    op_int = 23 if infl.get("is_buy") else 24

        _log("[ORDER_ERROR_CALLBACK] code={0} op={1} tag={2} sync={3} msg={4}".format(
            c6 or "UNKNOWN", op_int, tag_str or "NONE", is_sync, msg_str))

        if is_sync:
            infl["errored"] = True
            return

        now_tsec = _trading_now_sec()
        is_buy = (op_int == 23) or (BUY_TAG in tag_str)
        is_tp = (TP_TAG in tag_str)
        is_sell = (op_int == 24) or (SELL_TAG in tag_str) or is_tp

        buy_match_by_code = (not is_sell) and c6 and (c6 == _code6(BUY_CODE) or any(_code6(x) == c6 for x in (BUY_BASKET or [])))
        sell_match_by_code = (not is_buy) and c6 and any(_code6(x) == c6 for x in _get_all_sell_codes())

        if is_buy or buy_match_by_code or ((not is_sell) and (not c6)):
            matched_buy = []
            if BUY_MODE == "BASKET":
                seen_eb = {}
                for bc in (BUY_BASKET or []):
                    if bc and (bc not in seen_eb) and ((not c6) or _code6(bc) == c6):
                        seen_eb[bc] = True
                        bs = _get_buy_slot(bc, is_basket=True)
                        if bs.get("sent") and (not bs.get("done")) and (not bs.get("canceled")):
                            matched_buy.append((bc, bs))
            elif BUY_CODE and ((not c6) or _code6(BUY_CODE) == c6):
                bs = _get_buy_slot(BUY_CODE, is_basket=False)
                if bs.get("sent") and (not bs.get("done")) and (not bs.get("canceled")):
                    matched_buy.append((BUY_CODE, bs))
            for bc, bs in matched_buy:
                bs["order_error_pending"] = True
                bs["order_error_ts"] = now_tsec
                _record_buy_send_err(bs, bc)
            if is_buy or (buy_match_by_code and len(matched_buy) > 0):
                return

        if is_sell or sell_match_by_code or ((not is_buy) and (not c6)):
            matched_sell = []
            if SELL_CODE and ((not c6) or _code6(SELL_CODE) == c6):
                matched_sell.append((SELL_CODE, _get_sell_slot(SELL_CODE, is_basket=False)))
            seen_es = {}
            for sc in (SELL_BASKET or []):
                if sc and sc != SELL_CODE and (sc not in seen_es) and ((not c6) or _code6(sc) == c6):
                    seen_es[sc] = True
                    matched_sell.append((sc, _get_sell_slot(sc, is_basket=True)))
            for _sc, ss in matched_sell:
                if (is_tp and ss.get("pre_tp_sent") and (not ss.get("pre_tp_canceled"))) or (
                    ss.get("pre_tp_sent") and (not ss.get("sell_active")) and (not ss.get("pre_tp_canceled"))
                ):
                    ss["pre_tp_error_pending"] = True
                    ss["pre_tp_error_ts"] = now_tsec
                    ss["pre_tp_send_err_cnt"] = int(ss.get("pre_tp_send_err_cnt", 0)) + 1
                    ss["pre_tp_last_err_ts"] = now_tsec
                elif ss.get("sell_active") and (not ss.get("sell_done")):
                    ss["sell_error_pending"] = True
                    ss["sell_error_ts"] = now_tsec
                    ss["sell_last_ts"] = now_tsec
                    ss["sell_send_err_cnt"] = int(ss.get("sell_send_err_cnt", 0)) + 1
                    ss["sell_last_send_failed"] = True
    except Exception as e:
        _log("ERR orderError_callback: {0}".format(e))


def _dispatch_tick_safe(ContextInfo, trigger_source="on_timer"):
    """统一调度入口: st['in_dispatch'] 重入锁严格单线程执行, 且对被撞锁毫秒回调标记 pending_fast_dispatch 退出前补跑"""
    global _G_STATE
    st = _get_ctx_state(ContextInfo)
    _G_STATE = st

    if st.get("config_blocked") or (not st.get("initialized")):
        return False
    if st.get("in_dispatch"):
        if trigger_source != "on_timer":
            st["pending_fast_dispatch"] = trigger_source
        return False

    st["in_dispatch"] = True
    cur_src = trigger_source
    last_ret = False
    try:
        for _pass in range(3):
            st["pending_fast_dispatch"] = ""
            if _today_str() != TRADE_DATE:
                if not st["date_warned"]:
                    st["date_warned"] = True
                    _log("DATE LOCK 拒单保护: 配置日期={0} != 今天={1}, 自动静默停止!".format(
                        TRADE_DATE, _today_str()))
                last_ret = False
                break
            hhmmss = _hhmmss_int()
            if cur_src != "on_timer":
                if hhmmss < 92530 or hhmmss >= 150000 or (113000 <= hhmmss < 130000):
                    last_ret = False
                    break
            else:
                if hhmmss < 92530 or hhmmss >= 150000 or (113005 < hhmmss < 130000):
                    if DRY_RUN and (not st.get("idle_window_logged")) and (hhmmss < 92530 or hhmmss >= 150000):
                        st["idle_window_logged"] = True
                        _log("[DRY_RUN待机] 当前非交易时段({0}), 参数正常, 将在09:25:30自动激活".format(_now_str()))
                    last_ret = False
                    break

            cancel_hhmm = _resolve_buy_cancel_hhmm()
            if BUY_MODE in ("OPEN_DIRECT", "BREAKOUT") and BUY_CODE:
                bslot = _get_buy_slot(BUY_CODE, is_basket=False)
                if (bslot["sent"] or bslot["chase_pending"]) and (not bslot["canceled"]) and (not bslot["done"]) and hhmmss >= cancel_hhmm * 100:
                    _try_cancel_timeout_buy(ContextInfo, bslot, BUY_CODE, cancel_hhmm, hhmmss, "买入")
            elif BUY_MODE == "BASKET" and BUY_BASKET:
                seen_bt = {}
                for code in BUY_BASKET:
                    if (not code) or (code in seen_bt):
                        continue
                    seen_bt[code] = True
                    bslot = _get_buy_slot(code, is_basket=True)
                    if (bslot["sent"] or bslot["chase_pending"]) and (not bslot["canceled"]) and (not bslot["done"]) and hhmmss >= cancel_hhmm * 100:
                        _try_cancel_timeout_buy(ContextInfo, bslot, code, cancel_hhmm, hhmmss, "反攻篮子")

            if 113000 <= hhmmss <= 113005:
                last_ret = False
                break

            _check_sell_single(ContextInfo, hhmmss)
            _check_sell_basket(ContextInfo, hhmmss)
            pre_buy_av, pre_buy_ok = _get_avail_cash_safe()
            _check_buy(ContextInfo, hhmmss)
            cur_av, av_ok = _get_avail_cash_safe()
            if av_ok and ((not pre_buy_ok) or cur_av <= pre_buy_av + 1.0):
                st["last_avail_cash"] = cur_av
            last_ret = True

            nxt_src = st.get("pending_fast_dispatch")
            if not nxt_src:
                break
            cur_src = nxt_src
        return last_ret
    except Exception as e:
        _log("ERR {0} 异常已捕获(策略未崩溃): {1}".format(cur_src, e))
        return False
    finally:
        st["pending_fast_dispatch"] = ""
        st["in_dispatch"] = False


def on_timer(ContextInfo):
    _dispatch_tick_safe(ContextInfo, "on_timer")


def deal_callback(ContextInfo, dealInfo):
    """v2.4 原生毫秒级成交回调: 卖出成交到达立刻触发换仓买入检查, 防重入锁保驾护航"""
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st
        if not _is_cb_session_ready(st, dealInfo):
            return
        raw_dt = _extract_info_field(dealInfo, ("m_strTradeDate", "tradeDate", "m_strDate"))
        cb_dt = _norm_cb_date_str(raw_dt)
        if cb_dt and cb_dt != TRADE_DATE:
            return
        if not _has_pending_buy_task():
            return
        if not _is_sell_deal_info(dealInfo):
            return
        raw_code = _extract_info_field(dealInfo, ("m_strInstrumentID", "stockCode", "code"))
        vol = _safe_int(_extract_info_field(dealInfo, ("m_nVolume", "volume")), 0)
        amt = _safe_nonneg_float(_extract_info_field(dealInfo, ("m_dTradeAmount", "tradeAmount", "amount")), 0.0)
        _log("[SWAP_MS] 成交回调到达@{0} {1} vol={2} amt={3:.2f}".format(
            _now_ms_str(), str(raw_code or "SELL"), vol, amt))
        _dispatch_tick_safe(ContextInfo, "deal_callback")
    except Exception as e:
        _log("ERR deal_callback: {0}".format(e))


def account_callback(ContextInfo, accountInfo):
    """v2.4 原生毫秒级资金回调: 可用资金增加且存在待买入任务时毫秒级触发换仓买入"""
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st
        if not _is_cb_session_ready(st, accountInfo):
            return
        avail_info = _extract_info_field(accountInfo, ("m_dAvailable", "available", "m_dEnableBalance"))
        new_avail = _safe_nonneg_float(avail_info, None)
        if new_avail is None:
            av_q, av_ok = _get_avail_cash_safe()
            if not av_ok:
                return
            new_avail = av_q
        prev_avail = _safe_nonneg_float(st.get("last_avail_cash"), st.get("init_avail_cash", 0.0))
        if new_avail <= prev_avail + 1.0:
            st["last_avail_cash"] = new_avail
            return
        st["last_avail_cash"] = new_avail
        if not _has_pending_buy_task():
            return
        _log("[SWAP_MS] 资金变化到达@{0} 可用={1:.2f}(+{2:.2f})".format(
            _now_ms_str(), new_avail, new_avail - prev_avail))
        _dispatch_tick_safe(ContextInfo, "account_callback")
    except Exception as e:
        _log("ERR account_callback: {0}".format(e))


def init(ContextInfo):
    global _G_STATE
    try:
        ContextInfo.set_account(ACCOUNT_ID)
    except Exception as e:
        _log("WARN set_account: {0}".format(e))

    st = _new_global_state()
    _bind_ctx_state(ContextInfo, st)
    _G_STATE = st
    st["in_dispatch"] = True
    try:
        st["date"] = TRADE_DATE
        st["start_hhmmss"] = _hhmmss_int()
        st["init_avail_cash"] = _get_avail_cash()
        st["last_avail_cash"] = st["init_avail_cash"]

        cfg_errs, cfg_warns = _validate_config()
        for w in cfg_warns:
            _log(w)
        if cfg_errs:
            st["config_blocked"] = True
            st["config_errors"] = list(cfg_errs)
            _log("!!!!!! [HARD BLOCK 启动参数校验失败, 全策略已硬拦截拒单] !!!!!!")
            for e in cfg_errs:
                _log("  [参数错误] {0}".format(e))
            _log("请立即核对并修正顶部参数区后重新启动策略!")
            return

        if not DRY_RUN:
            for c in [BUY_CODE] + list(BUY_BASKET or []):
                if c:
                    bslot = _get_buy_slot(c, is_basket=(c in (BUY_BASKET or []) and BUY_MODE == "BASKET"))
                    _snapshot_terminal_oids(c, bslot["handled_oids"])
            for c in _get_all_sell_codes():
                sslot = _get_sell_slot(c, is_basket=(c != SELL_CODE))
                _snapshot_terminal_oids(c, sslot["handled_oids"])

        prior_sold_amt_total = 0.0
        for c in _get_all_sell_codes():
            tot, can, pos_ok = _get_pos_volumes_safe(c)
            if not DRY_RUN:
                sv, sa, sv_ok = _get_sold_progress_safe(c)
                base_sv = sv if sv_ok else None
                base_sa = sa if sv_ok else None
                sslot = _get_sell_slot(c, is_basket=(c != SELL_CODE))
                sslot["base_sold_vol"] = base_sv
                st["swap_base_sold_vol"][c] = base_sv
                st["swap_base_sold_amt"][c] = base_sa
                if sv_ok and sv > 0:
                    st["swap_prior_sold_today"] = True
                    prior_sold_amt_total += sa
                if pos_ok and tot > 0:
                    sslot["saw_pos"] = True
                    sslot["peak_pos"] = max(int(sslot.get("peak_pos", 0)), tot)
            if pos_ok and (tot > 0 or can > 0):
                st["swap_saw_old_pos"] = True
                st["swap_peak_pos"][c] = max(int(st["swap_peak_pos"].get(c, 0)), tot)

        if (not DRY_RUN) and BUY_SWAP_INCREMENTAL and _has_swap_config():
            buy_chk = [c for c in (BUY_BASKET or []) if c] if BUY_MODE == "BASKET" else ([BUY_CODE] if BUY_CODE else [])
            seen_ib = {}
            prior_bought_tot = 0.0
            live_commit_tot = 0.0
            for bc_i in buy_chk:
                if bc_i in seen_ib:
                    continue
                seen_ib[bc_i] = True
                rst_i = _inspect_buy_restart_state(bc_i, BUY_TAG)
                if rst_i["ok"]:
                    prior_bought_tot += rst_i["prior_amt"]
                    live_commit_tot += rst_i["live_partial_amt"] + rst_i["live_rem_gross"]
            st["init_prior_bought_amt"] = prior_bought_tot
            st["init_live_buy_commit"] = live_commit_tot
            if prior_sold_amt_total > 0.0:
                st["init_prior_sold_amt"] = prior_sold_amt_total
        if (not DRY_RUN) and BUY_MODE == "BASKET" and BUY_BASKET:
            _av0, _frz0, _ok_frz0 = _get_avail_and_frozen_safe()
            if _ok_frz0 and (_frz0 is not None):
                _kb0, _ob0, _brk0 = _calc_basket_frozen_breakdown(BUY_BASKET)
                if _brk0:
                    st["basket_opaque_ext_frozen"] = max(0.0, _frz0 - _kb0 - _ob0)

        if BUY_MODE != "NONE":
            buy_targets = [c for c in (BUY_BASKET or []) if c] if BUY_MODE == "BASKET" else ([BUY_CODE] if BUY_CODE else [])
            sell_set = set(_get_all_sell_codes())
            for bc in buy_targets:
                if bc in sell_set:
                    _log("WARN 买卖标的重叠({0}): 旧仓未清前将自动锁买!".format(bc))

        subs = _dedup_nonempty_codes([BUY_CODE, SELL_CODE] + list(BUY_BASKET or []) + list(SELL_BASKET or []))
        _subscribe_realtime_quotes(ContextInfo, subs)

        st["initialized"] = True
        cancel_hhmm = _resolve_buy_cancel_hhmm()
        buy_desc = "{0}:{1}".format(BUY_MODE, ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "无"))
        sell_desc = "{0}({1})".format(SELL_CODE or "无", SELL_STRATEGY)
        if SELL_BASKET:
            sell_desc = "{0}+BASKET[{1}]({2})".format(sell_desc, ",".join(SELL_BASKET), SELL_BASKET_MODE)
        if SELL_CODE and SELL_1430_ZHA_BAN_RUN and SELL_1430_REQUIRE_1030_ZT and st["start_hhmmss"] > 103500:
            _log("WARN 启动时间晚于10:35且SELL_1430_REQUIRE_1030_ZT=True, 若10:30已封板请改False启用炸板抢跑")
        _log("启动完成(v2.4生产级模块化版) | DRY_RUN={0} | DATE={1} | SELL={2} | BUY={3} | PRE_BURY={4} | INC_SWAP={5} | BK_CHASE={6} | CANCEL={7}".format(
            DRY_RUN, TRADE_DATE, sell_desc, buy_desc, BUY_OPEN_PRE_BURY, BUY_SWAP_INCREMENTAL, BUY_BREAKOUT_CHASE_ONCE, cancel_hhmm))
        ContextInfo.run_time("on_timer", "1nSecond", "{0} 00:00:00".format(_today_str()))
    finally:
        st["in_dispatch"] = False


def handlebar(ContextInfo):
    pass

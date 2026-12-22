# -*- coding: utf-8 -*-
"""
MODULE 06: 柜台回调与主调度入口 (orderError/deal/account回调、AutoJSON热加载、on_timer、init、handlebar)
依赖: 01_config_and_state, 01b_v25_autojson, 02_broker_and_clock, 03_ledger_and_reconcile, 04_sell_guard, 05_buy_engine
"""
# === MODULE_HEADER_END ===

from datetime import datetime
import os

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
        if DRY_RUN:
            return
        raw_aid = _extract_info_field(passorderInfo, ("accountID", "accountId", "m_strAccountID", "account_id"))
        if raw_aid is not None and str(raw_aid).strip():
            if str(raw_aid).strip() != str(ACCOUNT_ID or "").strip():
                return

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
                if (
                    (is_tp and ss.get("pre_tp_sent") and (not ss.get("pre_tp_canceled")))
                    or ((not tag_str) and is_sell and ss.get("pre_tp_sent") and (not ss.get("sell_active")) and (not ss.get("pre_tp_canceled")))
                ):
                    ss["pre_tp_error_pending"] = True
                    ss["pre_tp_error_ts"] = now_tsec
                    ss["pre_tp_send_err_cnt"] = int(ss.get("pre_tp_send_err_cnt", 0)) + 1
                    ss["pre_tp_last_err_ts"] = now_tsec
                elif ((SELL_TAG in tag_str) or (not tag_str)) and ss.get("sell_active") and (not ss.get("sell_done")):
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

    if not st.get("initialized"):
        return False
    if st.get("in_dispatch"):
        if trigger_source != "on_timer":
            st["pending_fast_dispatch"] = trigger_source
        return False

    st["in_dispatch"] = True
    cur_src = trigger_source
    last_ret = False
    try:
        if AUTO_JSON_ENABLED and (not st.get("auto_json_resolved")):
            _try_load_auto_json(ContextInfo, st, from_init=False)
        if st.get("config_blocked"):
            return False
        if (AUTO_JSON_ENABLED and st.get("auto_json_resolved")
                and (not AUTO_JSON_MANUAL_OVERRIDE) and (not st.get("auto_json_manual_buy"))
                and (not st.get("auto_json_tail_loaded"))):
            _try_load_auto_json_tail(ContextInfo, st)
        if st.get("config_blocked"):
            return False
        for _pass in range(3):
            st["pending_fast_dispatch"] = ""
            if (AUTO_JSON_ENABLED and (not st.get("auto_json_resolved"))
                    and (not AUTO_JSON_MANUAL_OVERRIDE)
                    and (not st.get("auto_json_manual_buy")) and (not st.get("auto_json_manual_sell"))
                    and BUY_MODE == "NONE" and (not SELL_CODE) and (not SELL_BASKET)):
                last_ret = False
                break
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
            if BUY_MODE in ("OPEN_DIRECT", "BREAKOUT", "TAIL_DIRECT") and BUY_CODE:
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
                _update_5m_bar_at_1130(ContextInfo, hhmmss)
                last_ret = False
                break

            if 145400 <= hhmmss <= 145730:
                _maybe_trigger_native_tail_d4b(ContextInfo, st)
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
        raw_code = _extract_info_field(dealInfo, ("m_strInstrumentID", "stockCode", "code"))
        vol = _safe_int(_extract_info_field(dealInfo, ("m_nVolume", "volume")), 0)
        amt = _safe_nonneg_float(_extract_info_field(dealInfo, ("m_dTradeAmount", "tradeAmount", "amount")), 0.0)
        oid = str(_extract_info_field(dealInfo, ("m_strOrderSysID", "orderSysID", "orderId")) or "")
        d_px = _safe_nonneg_float(_extract_info_field(dealInfo, ("m_dPrice", "price", "m_dTradedPrice")), 0.0)
        if d_px <= 0.0 and vol > 0 and amt > 0.0:
            d_px = amt / float(vol)
        is_sell_d = _is_sell_deal_info(dealInfo)
        if d_px > 0.0 and raw_code:
            c6_d = _code6(str(raw_code))
            if is_sell_d:
                for sc_d in _get_all_sell_codes():
                    if _code6(sc_d) == c6_d:
                        sl_d = _get_sell_slot(sc_d, is_basket=(sc_d != SELL_CODE))
                        if _safe_pos_float(sl_d.get("sell_trigger_ref_px"), 0.0) > 0.0:
                            _check_and_log_fill_slippage(False, sc_d, d_px, sl_d["sell_trigger_ref_px"], "成交回调vs触发参考价")
                        break
            else:
                if BUY_CODE and _code6(BUY_CODE) == c6_d:
                    bs_d = _get_buy_slot(BUY_CODE, is_basket=False)
                    ref_bd = BUY_TRIGGER_PX if (BUY_MODE == "BREAKOUT" and BUY_TRIGGER_PX > 0.0) else (_safe_pos_float(bs_d.get("open_ref_px"), 0.0) or BUY_OPEN_REF_PX)
                    if ref_bd > 0.0:
                        _check_and_log_fill_slippage(True, BUY_CODE, d_px, ref_bd, "成交回调vs参考价")
                elif BUY_MODE == "BASKET":
                    for bc_d in (BUY_BASKET or []):
                        if bc_d and _code6(bc_d) == c6_d:
                            op_bd, _zt_bd = _resolve_basket_buy_ref(bc_d)
                            if op_bd > 0.0:
                                _check_and_log_fill_slippage(True, bc_d, d_px, op_bd, "成交回调vs开盘价")
                            break
        if not _has_pending_buy_task():
            return
        if not is_sell_d:
            return
        _log("[SWAP_MS] 成交回调到达@{0} {1} vol={2} amt={3:.2f}".format(
            _now_ms_str(), str(raw_code or "SELL"), vol, amt))
        _append_swap_ms_log({
            "event": "deal_callback",
            "code": str(raw_code or "SELL"),
            "order_id": oid,
            "traded_vol": vol,
            "traded_px": d_px,
            "available": _safe_nonneg_float(st.get("last_avail_cash"), 0.0),
            "delta_ms": _swap_delta_ms(st),
            "dry_run": DRY_RUN,
        })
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
        _append_swap_ms_log({
            "event": "account_callback",
            "code": str(BUY_CODE or (BUY_BASKET[0] if BUY_BASKET else "")),
            "order_id": "",
            "traded_vol": 0,
            "traded_px": 0.0,
            "available": new_avail,
            "delta_ms": _swap_delta_ms(st),
            "dry_run": DRY_RUN,
        })
        _dispatch_tick_safe(ContextInfo, "account_callback")
    except Exception as e:
        _log("ERR account_callback: {0}".format(e))



def _apply_config_and_runtime_setup(ContextInfo, st, from_init=True, preserve_session=False):
    pb_errs = _check_param_block_integrity()
    if pb_errs:
        st["config_blocked"] = True
        st["config_errors"] = list(pb_errs)
        _log("!!!!!! [HARD BLOCK 顶部参数块漏贴/损坏, 全策略已0.1秒硬拦截拒单] !!!!!!")
        for pe in pb_errs:
            _log("  [参数块损坏] {0}".format(pe))
        _log("请完整重新复制粘贴顶部参数区(含首行 _PARAM_BLOCK_START_GUARD 至尾行 _PARAM_BLOCK_END_GUARD)后重启!")
        return False

    st["date"] = TRADE_DATE
    st["date_warned"] = False
    st["idle_window_logged"] = False
    if not preserve_session:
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
        return False

    st["config_blocked"] = False
    st["config_errors"] = []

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

    if (not DRY_RUN) and (BUY_MODE != "TAIL_DIRECT" or SELL_1455_MODE == "FORCE_1454_SWAP") and BUY_SWAP_INCREMENTAL and _has_swap_config():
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

    _d4b_sub_codes = [str(it[0]) for it in (TAIL_D4B_CANDS or []) if isinstance(it, (list, tuple)) and len(it) >= 1 and it[0]]
    subs = _dedup_nonempty_codes([BUY_CODE, SELL_CODE] + list(BUY_BASKET or []) + list(SELL_BASKET or []) + _d4b_sub_codes)
    _subscribe_realtime_quotes(ContextInfo, subs)

    st["initialized"] = True
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    buy_desc = "{0}:{1}".format(BUY_MODE, ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "无"))
    sell_desc = "{0}({1})".format(SELL_CODE or "无", SELL_STRATEGY)
    if SELL_BASKET:
        sell_desc = "{0}+BASKET[{1}]({2})".format(sell_desc, ",".join(SELL_BASKET), SELL_BASKET_MODE)
    if SELL_CODE and SELL_1430_ZHA_BAN_RUN and SELL_1430_REQUIRE_1030_ZT and st["start_hhmmss"] > 103500:
        _log("WARN 启动时间晚于10:35且SELL_1430_REQUIRE_1030_ZT=True, 若10:30已封板请改False启用炸板抢跑")
    if from_init or BUY_MODE != "NONE" or SELL_CODE or SELL_BASKET:
        _log("启动完成({0}自动JSON版) | DRY_RUN={1} | AUTO_JSON={2} | DATE={3} | SELL={4} | BUY={5} | PRE_BURY={6} | INC_SWAP={7} | BK_CHASE={8} | CANCEL={9}".format(
            SYSTEM_VERSION, DRY_RUN, AUTO_JSON_ENABLED, TRADE_DATE, sell_desc, buy_desc, BUY_OPEN_PRE_BURY, BUY_SWAP_INCREMENTAL, BUY_BREAKOUT_CHASE_ONCE, cancel_hhmm))
        if BUY_MODE == "NONE":
            buy_card = "今日无早盘买单(空仓)"
        elif BUY_MODE == "BREAKOUT":
            est_pc_b = _round2(BUY_LIMIT_PX / (1.0 + _limit_ratio(BUY_CODE))) if (BUY_LIMIT_PX > 0.0 and BUY_CODE) else 0.0
            trig_pct_s = "{0:+.2f}%".format((BUY_TRIGGER_PX / est_pc_b - 1.0) * 100.0) if (est_pc_b > 0.0 and BUY_TRIGGER_PX > 0.0) else "待盘口"
            buy_card = "突破买 {0}({1}, 触发涨幅={2}, {3}撤单)".format(BUY_CODE, BUY_STRATEGY, trig_pct_s, cancel_hhmm)
        elif BUY_MODE == "TAIL_DIRECT":
            buy_card = "尾盘14:55独立四板 {0}({1})".format(BUY_CODE, BUY_STRATEGY)
        elif BUY_MODE == "BASKET":
            buy_card = "反攻篮子[{0}](上限+{1:.1f}%)".format(",".join(BUY_BASKET), BUY_BASKET_MAX_CHASE_PCT)
        else:
            buy_card = "开盘直买 {0}({1}, 预埋+1.5%/上限+{2:.1f}%)".format(BUY_CODE, BUY_STRATEGY, BUY_OPEN_MAX_CHASE_PCT)
        if SELL_CODE or SELL_BASKET:
            s_tgt = SELL_CODE if SELL_CODE else "篮子[{0}]".format(",".join(SELL_BASKET))
            if BUY_MODE == "BREAKOUT" and _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0:
                sell_card = "{0}({1}) 走BREAKOUT条件联动(新票距触发<={2:.1f}%再急卖, 平时维持原守卫)".format(s_tgt, SELL_STRATEGY, SELL_LINKED_BO_WARN_PCT)
            elif SELL_1455_MODE == "FORCE_1454_SWAP":
                sell_card = "{0}({1}) 走14:54尾盘四板联动换仓({2}+{3}s梯追/{4}s硬清)".format(s_tgt, SELL_STRATEGY, SELL_OPEN_INIT_LEVEL, SELL_CHASE_STEP_SEC, SELL_HARD_FLOOR_SEC)
            elif SELL_OPEN_INIT_LEVEL == "prebury":
                sell_card = "{0}({1}) 走09:26防跌停预埋({2}s梯追/{3}s硬清)".format(s_tgt, SELL_STRATEGY, SELL_CHASE_STEP_SEC, SELL_HARD_FLOOR_SEC)
            else:
                up_tag = "+上行{0}s".format(SELL_OPEN_UPTREND_MAX_SEC) if _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0) > 0 else ""
                sell_card = "{0}({1}) 走09:30+{2}s{3}挂{4}({5}s梯追/{6}s硬清)".format(
                    s_tgt, SELL_STRATEGY, SELL_OPEN_DELAY_SEC, up_tag, SELL_OPEN_INIT_LEVEL, SELL_CHASE_STEP_SEC, SELL_HARD_FLOOR_SEC)
        else:
            sell_card = "无卖出任务"
        if BUY_MODE == "TAIL_DIRECT":
            tail_card = "14:55尾盘直买{0}".format(BUY_CODE)
        elif TAIL_D4B_CANDS:
            _d4b_cs = ",".join(str(it[0]) for it in TAIL_D4B_CANDS if isinstance(it, (list, tuple)) and len(it) >= 1 and it[0])
            tail_card = "原生尾盘四板待命[{0}](换手>={1:.1f}%,换仓={2})".format(_d4b_cs, _safe_nonneg_float(TAIL_D4B_REAL_TURN_MIN, 40.0), bool(TAIL_D4B_PARK_SWAP))
        else:
            tail_card = "尾盘卖法={0}".format(SELL_1455_MODE) if SELL_CODE else "无尾盘单"
        _log("[今日任务卡] 买={0} | 卖={1} | 尾盘={2}".format(buy_card, sell_card, tail_card))
    return True


def _try_load_auto_json(ContextInfo, st, from_init=False):
    try:
        return _try_load_auto_json_inner(ContextInfo, st, from_init=from_init)
    except Exception as _ej:
        _v25_log_reject_once(st, "EXC:" + type(_ej).__name__, "[AUTO_JSON] 加载异常(已拦截保护, 下秒重试): {0}".format(_ej))
        return False


def _try_load_auto_json_inner(ContextInfo, st, from_init=False):
    if not AUTO_JSON_ENABLED:
        st["auto_json_resolved"] = True
        return False
    if st.get("auto_json_resolved"):
        return False
    if AUTO_JSON_MANUAL_OVERRIDE:
        st["auto_json_resolved"] = True
        _log("[AUTO_JSON] AUTO_JSON_MANUAL_OVERRIDE=True, 以手工参数优先运行 (跳过JSON)")
        return False
    m_buy = bool(st.get("auto_json_manual_buy"))
    m_sell = bool(st.get("auto_json_manual_sell"))
    if m_buy and m_sell:
        st["auto_json_resolved"] = True
        _log("[AUTO_JSON] 检测到手工买卖参数已填, 以手工参数优先覆盖JSON!")
        return False

    hhmmss = _hhmmss_int()
    today_str = _today_str()
    if hhmmss < 92500:
        if not st.get("auto_json_pre0925_logged"):
            st["auto_json_pre0925_logged"] = True
            _log("[AUTO_JSON] 当前未到 09:25:00 信号加载窗口, 等待中...")
        return False
    if hhmmss >= 150000:
        st["auto_json_resolved"] = True
        return False

    if (not AUTO_JSON_PATH) or (not os.path.exists(AUTO_JSON_PATH)):
        if not st.get("auto_json_wait_logged"):
            st["auto_json_wait_logged"] = True
            _log("[AUTO_JSON] 暂未发现信号文件 {0}, 等待今日JSON落盘...".format(AUTO_JSON_PATH))
        return False

    payload, read_err = _v25_read_json_tolerant(AUTO_JSON_PATH)
    if payload is None:
        _v25_log_reject_once(st, "READ_ERR:" + str(read_err),
                             "[AUTO_JSON] 读取/解析JSON失败(下秒重试): {0}".format(read_err))
        return False

    ok_v, err_code, err_msg = _v25_validate_json_payload(
        payload, today_str, check_buy=False, check_sell=(not m_sell)
    )
    if not ok_v:
        sig_d = str(payload.get("trade_date") or "")
        gen_d = str(payload.get("generated_at_cst") or "")
        sig_k = str(payload.get("signal_id") or "")
        _v25_log_reject_once(st, "{0}|{1}|{2}|{3}".format(err_code, sig_d, gen_d, sig_k), err_msg)
        return False

    sig_id = str(payload.get("signal_id") or "").strip()
    buy_cfg = payload.get("buy") if isinstance(payload.get("buy"), dict) else {}
    sell_cfg = payload.get("sell") if isinstance(payload.get("sell"), dict) else {}

    eff_buy_mode = str(buy_cfg.get("BUY_MODE") or "NONE") if (not m_buy) else BUY_MODE
    eff_sell_code = str(sell_cfg.get("SELL_CODE") or "") if (not m_sell) else SELL_CODE
    eff_sell_basket = list(sell_cfg.get("SELL_BASKET") or []) if (not m_sell) else list(SELL_BASKET or [])
    has_json_sell = (not m_sell) and (bool(eff_sell_code) or bool([c for c in eff_sell_basket if c]))

    buy_blocked_dup = False
    if (not m_buy) and eff_buy_mode != "NONE":
        if _v25_is_signal_consumed(sig_id, DRY_RUN):
            buy_blocked_dup = True
            _log("[AUTO_JSON] 铁锁3幂等拦截: signal_id={0} 已消费, 拒绝重复加载买入(重启防重买)!".format(sig_id))
            eff_buy_mode = "NONE"
            if (not m_sell) and str(sell_cfg.get("SELL_1455_MODE") or "") == "FORCE_1454_SWAP":
                _sc_dup = str(sell_cfg.get("SELL_CODE") or "").strip()
                _sv_dup, _sa_dup, _sv_ok = _get_sold_progress_safe(_sc_dup) if ((not DRY_RUN) and _sc_dup) else (0, 0.0, True)
                _has_s_dup, _ok_s_dup = _has_order_with_statuses_safe(_sc_dup, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES) if ((not DRY_RUN) and _sc_dup) else (False, True)
                if (not _sv_ok) or (not _ok_s_dup) or (_sv_dup == 0 and (not _has_s_dup)):
                    _log("[AUTO_JSON] 幂等拦截重复14:54换仓信号(未曾发卖/无法确认), 同步拦截FORCE_1454_SWAP防空清停泊仓!")
                    sell_cfg = {}
                    has_json_sell = False

    buy_blocked_win = False
    if (not m_buy) and eff_buy_mode in ("OPEN_DIRECT", "BASKET"):
        if hhmmss > 93030:
            buy_blocked_win = True
            _log("[AUTO_JSON] 铁锁4时窗拦截: 当前时间 {0:06d} 已超过 09:30:30, 拒绝对 {1} 补发过时开盘直买!".format(
                hhmmss, eff_buy_mode))
            eff_buy_mode = "NONE"
    elif (not m_buy) and eff_buy_mode == "TAIL_DIRECT":
        _ok_gt, _gen_hms = _v25_parse_gen_cst(payload.get("generated_at_cst"), today_str)
        _is_tail_sw_i = (not m_sell) and _is_tail_1454_swap_payload(buy_cfg, sell_cfg)
        if (not _ok_gt) or _gen_hms < 145400 or hhmmss > 145940:
            buy_blocked_win = True
            _log("[AUTO_JSON] 铁锁4时窗拦截: TAIL_DIRECT 仅限 14:54:00至14:59:40 且信号时间>=14:54:00 (当前={0:06d}, 信号={1})!".format(
                hhmmss, _gen_hms))
            eff_buy_mode = "NONE"
            if _is_tail_sw_i:
                sell_cfg = {}
                has_json_sell = False
        elif hhmmss < 145400:
            return False
        else:
            if _has_morning_buy_activity(st):
                buy_blocked_win = True
                _log("[AUTO_JSON] TAIL_DIRECT 拦截: 当日早盘已有买入记录, 严禁双仓!")
                eff_buy_mode = "NONE"
                if _is_tail_sw_i:
                    sell_cfg = {}
                    has_json_sell = False
            elif _is_tail_sw_i:
                _sw_ok_i, _sw_rsn_i = _is_broker_ready_for_1454_swap_safe(sell_cfg.get("SELL_CODE"))
                if not _sw_ok_i:
                    _is_tr_sw = (
                        _sw_rsn_i in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                        or _sw_rsn_i.startswith("EXC:")
                        or _sw_rsn_i.startswith("HAS_ACTIVE_ORD:")
                    )
                    if _is_tr_sw:
                        _v25_log_reject_once(st, "TAIL_SWAP_COLD_WAIT:" + _sw_rsn_i,
                                             "[AUTO_JSON] TAIL_DIRECT 14:54联动换仓等待柜台就绪({0}), 下秒重试".format(_sw_rsn_i))
                        return False
                    buy_blocked_win = True
                    _log("[AUTO_JSON] TAIL_DIRECT 14:54联动换仓拦截({0}), 严禁T+0或双仓!".format(_sw_rsn_i))
                    eff_buy_mode = "NONE"
                    sell_cfg = {}
                    has_json_sell = False
            else:
                _emp_ok_i, _emp_rsn_i = _is_broker_account_empty_safe()
                if not _emp_ok_i:
                    _is_tr_i = (
                        _emp_rsn_i in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                        or _emp_rsn_i.startswith("EXC:")
                        or _emp_rsn_i.startswith("HAS_ACTIVE_ORD:")
                    )
                    if _is_tr_i:
                        _v25_log_reject_once(st, "TAIL_COLD_WAIT:" + _emp_rsn_i,
                                             "[AUTO_JSON] TAIL_DIRECT 等待柜台就绪({0}), 下秒重试".format(_emp_rsn_i))
                        return False
                    buy_blocked_win = True
                    _log("[AUTO_JSON] TAIL_DIRECT 拦截: 账户非空({0}), 严禁双仓!".format(_emp_rsn_i))
                    eff_buy_mode = "NONE"
    elif (not m_buy) and eff_buy_mode == "BREAKOUT":
        b_cancel = _safe_int(buy_cfg.get("BUY_CANCEL_HHMM"), 0)
        b_strat = str(buy_cfg.get("BUY_STRATEGY") or "s_2to3")
        if b_cancel <= 0:
            b_cancel = 1130 if b_strat in ("s_1to2", "s_high") else 1030
        if hhmmss >= b_cancel * 100:
            buy_blocked_win = True
            _log("[AUTO_JSON] 铁锁4时窗拦截: 当前时间 {0:06d} 已过突破单撤单线 {1}, 拒绝加载!".format(
                hhmmss, b_cancel))
            eff_buy_mode = "NONE"

    if (not m_buy) and (not buy_blocked_dup) and (not buy_blocked_win):
        ok_vb, err_cb, err_mb = _v25_validate_json_payload(
            payload, today_str, check_buy=True, check_sell=False
        )
        if not ok_vb:
            sig_d = str(payload.get("trade_date") or "")
            gen_d = str(payload.get("generated_at_cst") or "")
            _v25_log_reject_once(st, "{0}|{1}|{2}|{3}".format(err_cb, sig_d, gen_d, sig_id), err_mb)
            return False

    if (buy_blocked_dup or buy_blocked_win) and (not has_json_sell) and (not m_sell):
        st["auto_json_resolved"] = True
        st["auto_json_signal_id"] = sig_id
        return False

    _v25_apply_payload_to_globals(
        today_str=today_str,
        buy_cfg=buy_cfg,
        sell_cfg=sell_cfg,
        inject_buy=(not m_buy),
        inject_sell=(not m_sell),
        force_buy_none=(buy_blocked_dup or buy_blocked_win),
    )

    if not _apply_config_and_runtime_setup(ContextInfo, st, from_init=from_init):
        st["auto_json_resolved"] = True
        return False

    if (not m_buy) and BUY_MODE != "NONE":
        buy_summary = "{0}:{1}".format(
            BUY_MODE,
            ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "NONE"),
        )
        _v25_mark_signal_consumed(sig_id, today_str, DRY_RUN, buy_summary)
        st["auto_json_buy_loaded"] = True

    st["auto_json_loaded"] = True
    st["auto_json_resolved"] = True
    st["auto_json_signal_id"] = sig_id
    if BUY_MODE == "TAIL_DIRECT":
        st["auto_json_tail_loaded"] = True

    buy_desc = "{0}:{1}".format(
        BUY_MODE,
        ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "无"),
    )
    if m_buy:
        buy_desc += "[手工优先]"
    sell_desc = "{0}({1})".format(SELL_CODE or "无", SELL_STRATEGY)
    if SELL_BASKET:
        sell_desc = "{0}+BASKET[{1}]".format(sell_desc, ",".join(SELL_BASKET))
    if m_sell:
        sell_desc += "[手工优先]"
    _log("[AUTO_JSON] 已于 {0} 加载今日信号 id={1} | BUY={2} | SELL={3} (DRY_RUN={4}) [{5}]".format(
        datetime.now().strftime("%H:%M:%S"), sig_id, buy_desc, sell_desc, DRY_RUN, SYSTEM_VERSION))
    return True


def _is_tail_1454_swap_payload(buy_cfg, sell_cfg):
    """Return True strictly for authorized 14:54 manual_park -> s_duli_4b rolling swap payloads."""
    if (not isinstance(buy_cfg, dict)) or (not isinstance(sell_cfg, dict)):
        return False
    if str(buy_cfg.get("BUY_MODE") or "") != "TAIL_DIRECT" or str(buy_cfg.get("BUY_STRATEGY") or "") != "s_duli_4b":
        return False
    if not bool(buy_cfg.get("BUY_SWAP_INCREMENTAL")):
        return False
    if str(sell_cfg.get("SELL_1455_MODE") or "") != "FORCE_1454_SWAP":
        return False
    s_code = str(sell_cfg.get("SELL_CODE") or "").strip()
    b_code = str(buy_cfg.get("BUY_CODE") or "").strip()
    if (not s_code) or (not b_code) or _code6(s_code) == _code6(b_code):
        return False
    if sell_cfg.get("SELL_BASKET"):
        return False
    return True


def _has_morning_buy_activity(st):
    """Return True if any morning single/basket buy slot already sent, filled, or completed."""
    bs = st.get("buy_single") or {}
    if bs.get("sent") or bs.get("done") or _safe_nonneg_float(bs.get("filled_amt_acc"), 0.0) > 0.0 or int(bs.get("swap_filled_shares", 0)) > 0:
        return True
    for sl in (st.get("buy_basket") or {}).values():
        if isinstance(sl, dict) and (sl.get("sent") or sl.get("done") or _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) > 0.0 or int(sl.get("swap_filled_shares", 0)) > 0):
            return True
    return False


def _try_load_auto_json_tail(ContextInfo, st):
    """14:54:00-14:59:40 safe hot-reload strictly for empty-account TAIL_DIRECT (s_duli_4b) signals."""
    try:
        hhmmss = _hhmmss_int()
        if hhmmss < 145400 or hhmmss > 145940:
            return False
        if (not AUTO_JSON_PATH) or (not os.path.exists(AUTO_JSON_PATH)):
            return False
        try:
            cur_mt = float(os.path.getmtime(AUTO_JSON_PATH))
        except Exception:
            return False
        if cur_mt > 0.0 and cur_mt == float(st.get("auto_json_tail_mtime") or 0.0):
            return False
        payload, read_err = _v25_read_json_tolerant(AUTO_JSON_PATH)
        if payload is None:
            return False
        today_str = _today_str()
        if str(payload.get("trade_date") or "").strip() != today_str:
            st["auto_json_tail_mtime"] = cur_mt
            return False
        sig_id = str(payload.get("signal_id") or "").strip()
        if (not sig_id) or sig_id == st.get("auto_json_signal_id") or sig_id == st.get("auto_json_tail_skip_sig"):
            st["auto_json_tail_mtime"] = cur_mt
            return False
        buy_cfg = payload.get("buy") if isinstance(payload.get("buy"), dict) else {}
        sell_cfg = payload.get("sell") if isinstance(payload.get("sell"), dict) else {}
        if str(buy_cfg.get("BUY_MODE") or "") != "TAIL_DIRECT" or str(buy_cfg.get("BUY_STRATEGY") or "") != "s_duli_4b":
            st["auto_json_tail_mtime"] = cur_mt
            return False
        is_tail_sw = _is_tail_1454_swap_payload(buy_cfg, sell_cfg)
        ok_gt, gen_hms = _v25_parse_gen_cst(payload.get("generated_at_cst"), today_str)
        if (not ok_gt) or gen_hms < 145400:
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            _log("[AUTO_JSON][TAIL] 拒绝过早尾盘信号 id={0} (generated_at_cst须>=14:54:00)".format(sig_id))
            return False
        if _v25_is_signal_consumed(sig_id, DRY_RUN):
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            _log("[AUTO_JSON][TAIL] 铁锁3幂等拦截: signal_id={0} 已消费, 拒绝重复尾盘买入!".format(sig_id))
            return False
        if _has_morning_buy_activity(st):
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            _log("[AUTO_JSON][TAIL] 早盘已有买入记录, 严禁尾盘独立四板双仓! id={0}".format(sig_id))
            return False
        if is_tail_sw:
            if st.get("auto_json_manual_sell") and _code6(SELL_CODE) != _code6(sell_cfg.get("SELL_CODE")):
                st["auto_json_tail_skip_sig"] = sig_id
                st["auto_json_tail_mtime"] = cur_mt
                _log("[AUTO_JSON][TAIL] 手工卖单配置与14:54换仓目标不一致, 拒绝加载! id={0}".format(sig_id))
                return False
            gate_ok, gate_reason = _is_broker_ready_for_1454_swap_safe(sell_cfg.get("SELL_CODE"))
        else:
            gate_ok, gate_reason = _is_broker_account_empty_safe()
        if not gate_ok:
            is_transient = (
                gate_reason in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                or gate_reason.startswith("EXC:")
                or gate_reason.startswith("HAS_ACTIVE_ORD:")
            )
            if is_transient:
                _v25_log_reject_once(st, "TAIL_WAIT:{0}|{1}".format(gate_reason, sig_id),
                                     "[AUTO_JSON][TAIL] 等待柜台就绪({0}), 下秒重试 id={1}".format(gate_reason, sig_id))
            else:
                st["auto_json_tail_skip_sig"] = sig_id
                st["auto_json_tail_mtime"] = cur_mt
                _log("[AUTO_JSON][TAIL] 账户核验未通过({0}), 拒绝加载尾盘独立四板! id={1}".format(gate_reason, sig_id))
            return False
        ok_vb, err_cb, err_mb = _v25_validate_json_payload(payload, today_str, check_buy=True, check_sell=is_tail_sw)
        if not ok_vb:
            st["auto_json_tail_mtime"] = cur_mt
            _v25_log_reject_once(st, "TAIL:{0}|{1}".format(err_cb, sig_id), err_mb)
            return False
        g = globals()
        snap_keys = list(_V25_BUY_STR_KEYS) + list(_V25_BUY_FLOAT_KEYS) + list(_V25_BUY_INT_KEYS) + list(_V25_BUY_BOOL_KEYS) + ["BUY_BASKET", "BUY_BASKET_REF"]
        if is_tail_sw:
            snap_keys = snap_keys + list(_V25_SELL_STR_KEYS) + list(_V25_SELL_FLOAT_KEYS) + list(_V25_SELL_INT_KEYS) + list(_V25_SELL_BOOL_KEYS) + ["SELL_BASKET", "SELL_BASKET_REF"]
        snap_bak = dict((k, list(g[k]) if isinstance(g.get(k), list) else (dict(g[k]) if isinstance(g.get(k), dict) else g.get(k))) for k in snap_keys)
        st_bak_keys = (
            "buy_single", "buy_basket", "sell_single", "sell_basket", "config_blocked", "config_errors",
            "init_avail_cash", "last_avail_cash", "init_prior_bought_amt", "init_live_buy_commit",
            "init_prior_sold_amt", "swap_saw_old_pos", "swap_prior_sold_today", "swap_zero_streak",
            "swap_cleared_ts", "swap_old_est_proceeds", "wait_swap_logged", "swap_cash_wait_logged",
            "swap_peak_pos", "swap_base_sold_vol", "swap_base_sold_amt",
        )
        st_bak = dict((k, dict(st[k]) if isinstance(st.get(k), dict) else (list(st[k]) if isinstance(st.get(k), list) else st.get(k))) for k in st_bak_keys)
        _v25_apply_payload_to_globals(
            today_str=today_str, buy_cfg=buy_cfg, sell_cfg=(sell_cfg if is_tail_sw else {}),
            inject_buy=True, inject_sell=is_tail_sw, force_buy_none=False,
            reset_buy_defaults=True, reset_sell_defaults=is_tail_sw,
        )
        st["buy_single"] = _new_buy_slot()
        st["buy_basket"] = {}
        st["wait_cash_logged"] = False
        if is_tail_sw:
            st["sell_single"] = _new_sell_slot()
            st["sell_basket"] = {}
            cur_av_sw = _get_avail_cash()
            st["init_avail_cash"] = cur_av_sw
            st["last_avail_cash"] = cur_av_sw
            st["init_prior_bought_amt"] = 0.0
            st["init_live_buy_commit"] = 0.0
            st["init_prior_sold_amt"] = 0.0
            st["swap_saw_old_pos"] = False
            st["swap_prior_sold_today"] = False
            st["swap_zero_streak"] = 0
            st["swap_cleared_ts"] = 0
            st["swap_old_est_proceeds"] = 0.0
            st["wait_swap_logged"] = False
            st["swap_cash_wait_logged"] = False
            st["swap_peak_pos"] = {}
            st["swap_base_sold_vol"] = {}
            st["swap_base_sold_amt"] = {}
        if not _apply_config_and_runtime_setup(ContextInfo, st, from_init=False, preserve_session=True):
            for k, v in snap_bak.items():
                g[k] = v
            for k, v in st_bak.items():
                st[k] = v
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            return False
        _v25_mark_signal_consumed(sig_id, today_str, DRY_RUN, "TAIL_DIRECT:{0}".format(BUY_CODE))
        st["auto_json_buy_loaded"] = True
        st["auto_json_tail_loaded"] = True
        st["auto_json_tail_mtime"] = cur_mt
        st["auto_json_signal_id"] = sig_id
        sw_tag = " | SELL=FORCE_1454_SWAP:{0}".format(SELL_CODE) if is_tail_sw else ""
        _log("[AUTO_JSON][TAIL] 已于 {0} 热加载独立四板尾盘信号 id={1} | BUY=TAIL_DIRECT:{2}{3} (DRY_RUN={4}) [{5}]".format(
            datetime.now().strftime("%H:%M:%S"), sig_id, BUY_CODE, sw_tag, DRY_RUN, SYSTEM_VERSION))
        return True
    except Exception as _et:
        _v25_log_reject_once(st, "TAIL_EXC:" + type(_et).__name__, "[AUTO_JSON][TAIL] 热加载异常(已拦截): {0}".format(_et))
        return False


def _has_broker_morning_buy_safe():
    """Query ORDER/DEAL strictly for any morning buy order/deal today (handles mid-day restart)."""
    if DRY_RUN:
        return (False, "DRY_RUN_NO_BROKER_BUY")
    try:
        ord_list = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(ord_list, (list, tuple)):
            return (True, "ORD_QUERY_FAIL")
        for o in ord_list:
            st_v = _safe_int(getattr(o, "m_nOrderStatus", None), None)
            op_v = _safe_int(getattr(o, "m_nOpType", None), -1)
            off_v = _safe_int(getattr(o, "m_nOffsetFlag", None), -1)
            rmk_v = str(getattr(o, "m_strRemark", "") or "")
            tr_v = max(
                _safe_int(getattr(o, "m_nVolumeTraded", 0), 0),
                _safe_int(getattr(o, "m_nTradedVolume", 0), 0),
            )
            is_buy_o = (op_v == 23) or (off_v == 48) or (BUY_TAG in rmk_v)
            if is_buy_o and (st_v is None or st_v in _ACTIVE_OR_FILLED_STATUSES or tr_v > 0):
                return (True, "HAS_MORNING_BUY_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
        deal_list = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if not isinstance(deal_list, (list, tuple)):
            return (True, "DEAL_QUERY_FAIL")
        for d in deal_list:
            op_d = _safe_int(getattr(d, "m_nOpType", None), -1)
            off_d = _safe_int(getattr(d, "m_nOffsetFlag", None), -1)
            rmk_d = str(getattr(d, "m_strRemark", "") or "")
            vol_d = _safe_int(getattr(d, "m_nVolume", 0), 0)
            is_buy_d = (op_d == 23) or (off_d == 48) or (BUY_TAG in rmk_d)
            if is_buy_d and vol_d > 0:
                return (True, "HAS_MORNING_BUY_DEAL:{0}:{1}".format(_code6(getattr(d, "m_strInstrumentID", "")), vol_d))
        return (False, "NO_BROKER_BUY")
    except Exception as e:
        _log("ERR _has_broker_morning_buy_safe: {0}".format(e))
        return (True, "EXC:{0}".format(type(e).__name__))


def _log_native_tail_once(st, key, msg):
    if st.get("native_tail_d4b_last_log_key") != key:
        st["native_tail_d4b_last_log_key"] = key
        _log(msg)


def _maybe_trigger_native_tail_d4b(ContextInfo, st):
    """V25.5 self-contained 09:25 morning-paste tail s_duli_4b conditional order (runs even when AUTO_JSON_ENABLED=False)."""
    if st.get("native_tail_d4b_done"):
        return False
    cands = list(TAIL_D4B_CANDS or [])
    if not cands:
        return False
    hhmmss = _hhmmss_int()
    if hhmmss < 145400 or hhmmss > 145730:
        return False
    if BUY_MODE == "TAIL_DIRECT":
        st["native_tail_d4b_done"] = True
        return False
    if _has_morning_buy_activity(st):
        st["native_tail_d4b_done"] = True
        _log("[NATIVE_TAIL_D4B] 拦截: 当日内存状态已有早盘买入记录, 严禁双仓!")
        return False
    if BUY_MODE != "NONE" and _has_pending_buy_task():
        _log_native_tail_once(st, "WAIT_MORNING_BUY_PENDING", "[NATIVE_TAIL_D4B] 暂缓: 早盘买入任务({0})尚未结束".format(BUY_MODE))
        return False

    is_park_swap = bool(TAIL_D4B_PARK_SWAP)
    s_pc = 0.0
    s_zt = 0.0
    if is_park_swap:
        # If user already manually sold the park stock before 14:54, gracefully fall back to empty-cash mode!
        emp_chk, _emp_chk_rsn = _is_broker_account_empty_safe()
        if emp_chk:
            has_bb0, bb0_rsn = _has_broker_morning_buy_safe()
            if has_bb0:
                if bb0_rsn in ("ORD_QUERY_FAIL", "DEAL_QUERY_FAIL") or bb0_rsn.startswith("EXC:"):
                    _log_native_tail_once(st, "WAIT_BB0:" + bb0_rsn, "[NATIVE_TAIL_D4B] 早盘买单核验瞬断({0}), 下秒重试".format(bb0_rsn))
                    return False
                st["native_tail_d4b_done"] = True
                _log("[NATIVE_TAIL_D4B] 拦截: 柜台已有早盘买入记录({0}), 严禁双仓!".format(bb0_rsn))
                return False
            is_park_swap = False
            _log_native_tail_once(st, "PARK_ALREADY_EMPTY", "[NATIVE_TAIL_D4B] 检测到原停泊仓已提前清仓为空仓, 自动切换空仓14:54:50尾盘直买模式")
    if (not is_park_swap) and hhmmss < 145450:
        return False
    if is_park_swap:
        if hhmmss >= 145630:
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 已过14:56:30停泊换仓安全截止窗, 放弃今日尾盘换仓")
            return False
        if (not SELL_CODE) or bool(SELL_BASKET):
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: TAIL_D4B_PARK_SWAP=True 但 SELL_CODE 为空或含 SELL_BASKET")
            return False
        sw_ok, sw_rsn = _is_broker_ready_for_1454_swap_safe(SELL_CODE)
        if not sw_ok:
            is_tr_sw = (
                sw_rsn in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "DEAL_QUERY_FAIL", "POS_DIRTY_VOL")
                or sw_rsn.startswith("EXC:")
                or sw_rsn.startswith("HAS_ACTIVE_ORD:")
            )
            if is_tr_sw:
                _log_native_tail_once(st, "WAIT_SW:" + sw_rsn, "[NATIVE_TAIL_D4B] 等待停泊仓柜台就绪({0}), 下秒重试".format(sw_rsn))
                return False
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 停泊仓14:54换仓核验未通过({0}), {1} 保持不动!".format(sw_rsn, SELL_CODE))
            return False
        s_ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
        stk = _get_fresh_tick_or_none(s_ticks, SELL_CODE)
        if not isinstance(stk, dict):
            _log_native_tail_once(st, "WAIT_SELL_TICK", "[NATIVE_TAIL_D4B] 等待停泊仓 {0} 有效实时行情".format(SELL_CODE))
            return False
        s_last = _safe_pos_float(stk.get("lastPrice"), 0.0)
        s_open = _safe_pos_float(stk.get("open"), 0.0)
        s_pc = _safe_pos_float(SELL_PRE_CLOSE, 0.0) or _safe_pos_float(stk.get("lastClose"), 0.0)
        if s_last <= 0.0 or s_open <= 0.0 or s_pc <= 0.0:
            _log_native_tail_once(st, "WAIT_SELL_PX", "[NATIVE_TAIL_D4B] 停泊仓 {0} 行情异常(last={1:.2f}, open={2:.2f}, pre={3:.2f})".format(SELL_CODE, s_last, s_open, s_pc))
            return False
        s_dt = _resolve_eff_dt_floor(SELL_CODE, s_pc, stk)
        s_zt = _resolve_eff_zt_cap(SELL_CODE, SELL_ZT_PX, stk)
        s_has_bid = True
        if "bidVol" in stk:
            s_has_bid = _first_vol(stk.get("bidVol"), 0.0) > 0.0
        if _is_sealed_dt(stk, s_dt) or (s_dt > 0.0 and s_last <= s_dt + 0.005) or (not s_has_bid):
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 停泊仓 {0} 封死跌停或买一量为0(last={1:.2f}, dt={2:.2f}, has_bid={3}), 放弃换仓!".format(SELL_CODE, s_last, s_dt, s_has_bid))
            return False
    else:
        emp_ok, emp_rsn = _is_broker_account_empty_safe()
        if not emp_ok:
            is_tr_emp = (
                emp_rsn in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                or emp_rsn.startswith("EXC:")
                or emp_rsn.startswith("HAS_ACTIVE_ORD:")
            )
            if is_tr_emp:
                _log_native_tail_once(st, "WAIT_EMP:" + emp_rsn, "[NATIVE_TAIL_D4B] 等待空仓柜台就绪({0}), 下秒重试".format(emp_rsn))
                return False
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 账户非空({0}), 严禁双仓!".format(emp_rsn))
            return False
        has_bb, bb_rsn = _has_broker_morning_buy_safe()
        if has_bb:
            if bb_rsn in ("ORD_QUERY_FAIL", "DEAL_QUERY_FAIL") or bb_rsn.startswith("EXC:"):
                _log_native_tail_once(st, "WAIT_BB:" + bb_rsn, "[NATIVE_TAIL_D4B] 早盘买单核验瞬断({0}), 下秒重试".format(bb_rsn))
                return False
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 柜台已有早盘买入记录({0}), 严禁双仓!".format(bb_rsn))
            return False

    qcodes = [str(it[0]) for it in cands if isinstance(it, (list, tuple)) and len(it) == 3 and it[0]]
    ticks = _get_ticks_safe(ContextInfo, qcodes)
    turn_min = _safe_nonneg_float(TAIL_D4B_REAL_TURN_MIN, 40.0)
    hits = []
    eval_notes = []
    sell_c6 = _code6(SELL_CODE) if is_park_swap else ""
    for item in cands:
        if (not isinstance(item, (list, tuple))) or len(item) != 3:
            continue
        qcode = str(item[0] or "").strip()
        pre_c = _safe_pos_float(item[1], 0.0)
        rff_yi = _safe_pos_float(item[2], 0.0)
        if (not qcode) or pre_c <= 0.0 or rff_yi <= 0.0:
            eval_notes.append("{0}:SKIP(BAD_CFG)".format(qcode or "?"))
            continue
        if sell_c6 and _code6(qcode) == sell_c6:
            eval_notes.append("{0}:SKIP(SAME_AS_SELL)".format(qcode))
            continue
        tk = _get_fresh_tick_or_none(ticks, qcode)
        if not isinstance(tk, dict):
            eval_notes.append("{0}:SKIP(NO_TICK)".format(qcode))
            continue
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        open_px = _safe_pos_float(tk.get("open"), 0.0)
        high_px = _safe_pos_float(tk.get("high"), 0.0) or last_px
        amt_raw = _safe_nonneg_float(tk.get("amount"), 0.0)
        if last_px <= 0.0 or open_px <= 0.0:
            eval_notes.append("{0}:SKIP(ZERO_PX)".format(qcode))
            continue
        now_pct = (last_px / pre_c - 1.0) * 100.0
        open_pct = (open_px / pre_c - 1.0) * 100.0
        high_pct = (high_px / pre_c - 1.0) * 100.0
        amt_yi = amt_raw / 1e8
        real_turn_pct = (amt_yi / rff_yi) * 100.0
        dt_px = _resolve_eff_dt_floor(qcode, pre_c, tk)
        zt_px = _resolve_eff_zt_cap(qcode, _calc_zt_px(qcode, pre_c), tk)
        rsns = []
        if not (-9.5 < now_pct < 0.0):
            rsns.append("now={0:+.2f}%!".format(now_pct))
        if dt_px > 0.0 and last_px <= dt_px + 0.005:
            rsns.append("AT_DT")
        if open_pct >= 5.0:
            rsns.append("open={0:+.2f}%>=5".format(open_pct))
        if high_pct >= 9.5:
            rsns.append("high={0:+.2f}%>=9.5".format(high_pct))
        if amt_raw <= 0.0:
            rsns.append("NO_AMT")
        elif real_turn_pct < turn_min:
            rsns.append("turn={0:.1f}%<{1:.1f}%".format(real_turn_pct, turn_min))
        if rsns:
            eval_notes.append("{0}:SKIP({1},now={2:+.2f}%,turn={3:.1f}%)".format(qcode, "/".join(rsns), now_pct, real_turn_pct))
        else:
            hits.append((real_turn_pct, qcode, _round2(last_px), _round2(zt_px), now_pct, open_pct, high_pct, amt_yi))
            eval_notes.append("{0}:PASS(now={1:+.2f}%,open={2:+.2f}%,high={3:+.2f}%,turn={4:.1f}%)".format(qcode, now_pct, open_pct, high_pct, real_turn_pct))

    if not hits:
        _log_native_tail_once(
            st,
            "SKIP|" + "|".join(eval_notes),
            "[NATIVE_TAIL_D4B] 暂未命中 ({0}) | {1}".format("换仓待命" if is_park_swap else "空仓待命", " ; ".join(eval_notes)),
        )
        return False

    hits.sort(key=lambda x: x[0], reverse=True)
    w_turn, w_code, w_last, w_zt, w_now_pct, w_open_pct, w_high_pct, w_amt_yi = hits[0]
    g = globals()
    g["BUY_MODE"] = "TAIL_DIRECT"
    g["BUY_STRATEGY"] = "s_duli_4b"
    g["BUY_CODE"] = w_code
    g["BUY_TRIGGER_PX"] = 0.0
    g["BUY_LIMIT_PX"] = w_zt
    g["BUY_OPEN_REF_PX"] = w_last
    g["BUY_OPEN_MAX_CHASE_PCT"] = 1.5
    g["BUY_OPEN_PRE_BURY"] = False
    g["BUY_SWAP_INCREMENTAL"] = bool(is_park_swap)
    g["BUY_BREAKOUT_CHASE_ONCE"] = False
    g["BUY_CANCEL_HHMM"] = 1500
    g["BUY_CASH_RATIO"] = 0.995
    g["BUY_MIN_CASH"] = 5000.0
    g["BUY_MAX_CASH"] = 0.0
    g["BUY_FIXED_SHARES"] = 0
    g["BUY_BASKET"] = []
    g["BUY_BASKET_REF"] = {}
    st["buy_single"] = _new_buy_slot()
    st["buy_basket"] = {}
    st["wait_cash_logged"] = False
    if is_park_swap:
        g["SELL_1455_MODE"] = "FORCE_1454_SWAP"
        g["SELL_PRE_CLOSE"] = _round2(s_pc)
        g["SELL_ZT_PX"] = _round2(s_zt)
        g["SELL_0925_CUT_BELOW"] = 0.0
        g["SELL_0925_TP_ABOVE"] = 0.0
        g["SELL_PRE_LIMIT_TP_PX"] = 0.0
        g["SELL_1030_VWAP_CUT"] = False
        g["SELL_1430_ZHA_BAN_RUN"] = False
        g["SELL_GUARD_START_HHMM"] = 0
        g["SELL_OPEN_DELAY_SEC"] = 0
        g["SELL_OPEN_UPTREND_MAX_SEC"] = 0
        g["SELL_OPEN_INIT_LEVEL"] = "bid2"
        g["SELL_CHASE_STEP_SEC"] = 6
        g["SELL_HARD_FLOOR_SEC"] = 12
        g["SELL_LINKED_BO_WARN_PCT"] = -1.0
        g["SELL_V232_3TO4_ENABLED"] = False
        g["SELL_V232_20CM_ENABLED"] = False
        g["SELL_V232_2TO3_ENABLED"] = False
        g["SELL_V232_DULI_20CM_ENABLED"] = False
        st["sell_single"] = _new_sell_slot()
        cur_av_sw = _get_avail_cash()
        st["init_avail_cash"] = cur_av_sw
        st["last_avail_cash"] = cur_av_sw
        st["init_prior_bought_amt"] = 0.0
        st["init_live_buy_commit"] = 0.0
        st["init_prior_sold_amt"] = 0.0
        st["swap_saw_old_pos"] = False
        st["swap_prior_sold_today"] = False
        st["swap_zero_streak"] = 0
        st["swap_cleared_ts"] = 0
        st["swap_old_est_proceeds"] = 0.0
        st["wait_swap_logged"] = False
        st["swap_cash_wait_logged"] = False
        st["swap_peak_pos"] = {}
        st["swap_base_sold_vol"] = {}
        st["swap_base_sold_amt"] = {}
        if not DRY_RUN:
            tot_s, can_s, pos_s_ok = _get_pos_volumes_safe(SELL_CODE)
            sv_s, sa_s, sv_s_ok = _get_sold_progress_safe(SELL_CODE)
            st["sell_single"]["base_sold_vol"] = sv_s if sv_s_ok else None
            st["swap_base_sold_vol"][SELL_CODE] = sv_s if sv_s_ok else None
            st["swap_base_sold_amt"][SELL_CODE] = sa_s if sv_s_ok else None
            if pos_s_ok and (tot_s > 0 or can_s > 0):
                st["sell_single"]["saw_pos"] = True
                st["sell_single"]["peak_pos"] = max(0, tot_s)
                st["swap_saw_old_pos"] = True
                st["swap_peak_pos"][SELL_CODE] = max(0, tot_s)
    st["native_tail_d4b_done"] = True
    _subscribe_realtime_quotes(ContextInfo, [w_code] + ([SELL_CODE] if is_park_swap else []))
    act_str = "FORCE_1454_SWAP({0}) + TAIL_DIRECT({1})".format(SELL_CODE, w_code) if is_park_swap else "TAIL_DIRECT({0})".format(w_code)
    _log("[NATIVE_TAIL_D4B] 触发! {0} | 命中={1} now={2:+.2f}% open={3:+.2f}% high={4:+.2f}% 额={5:.2f}亿 真换={6:.1f}%>=门槛{7:.1f}% ref={8:.2f} zt={9:.2f} | 全量={10}".format(
        act_str, w_code, w_now_pct, w_open_pct, w_high_pct, w_amt_yi, w_turn, turn_min, w_last, w_zt, " ; ".join(eval_notes)))
    return True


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
        _v25_capture_manual_boot_cfg(st)
        ok_loaded = False
        if AUTO_JSON_ENABLED and (not st.get("auto_json_resolved")):
            ok_loaded = _try_load_auto_json(ContextInfo, st, from_init=True)
        if not ok_loaded:
            _apply_config_and_runtime_setup(ContextInfo, st, from_init=True)
        ContextInfo.run_time("on_timer", "1nSecond", "{0} 00:00:00".format(_today_str()))
    finally:
        st["in_dispatch"] = False


def handlebar(ContextInfo):
    pass

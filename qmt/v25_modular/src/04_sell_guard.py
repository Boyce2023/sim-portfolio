# -*- coding: utf-8 -*-
"""
MODULE 04: 卖出守卫层 (09:25斩仓止盈/预挂TP/10:30VWAP/14:30炸板/13:45护利/V23.2分时卖点/14:55免死超跌/篮子清仓)
依赖: 01_config_and_state, 01b_v25_autojson, 02_broker_and_clock, 03_ledger_and_reconcile
"""
# === MODULE_HEADER_END ===

def _check_true_yang_exempt(strategy, open_px, last_px, pre_close):
    submode = SELL_1455_YANG_SUBMODE
    if submode == "AUTO":
        if strategy == "s_high":
            submode = "PURE_YANG"
        elif strategy == "s_1to2" and SELL_1455_YANG_MIN_PCT > 0.0:
            submode = "PCT_ONLY"
        else:
            submode = "BOARD_YANG"

    if submode == "PURE_YANG":
        return (open_px > 0.0) and (last_px > open_px)
    if submode == "PCT_ONLY":
        if pre_close <= 0.0:
            return (open_px > 0.0) and (last_px > open_px)
        pct = SELL_1455_YANG_MIN_PCT if SELL_1455_YANG_MIN_PCT > 0.0 else 2.0
        min_px = _round2(pre_close * (1.0 + pct / 100.0))
        return last_px >= min_px
    min_px = _round2(pre_close * (1.0 + SELL_1455_YANG_MIN_PCT / 100.0)) if pre_close > 0.0 else 0.0
    return (open_px > 0.0) and (last_px > open_px) and (last_px >= min_px)


def _dry_sell_shares(stock_code, tot, can_sell):
    if can_sell > 0:
        return (can_sell, False)
    if tot > 0:
        return (0, False)
    sim = 200 if _is_star_market(stock_code) else 100
    return (sim, True)


def _record_sell_pos_seen(slot, tot):
    slot["saw_pos"] = True
    slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot)
    slot["zero_pos_streak"] = 0
    slot["offline_warned"] = False


def _sync_sell_slot_pos_and_base(slot, code, tot_pos):
    _record_sell_pos_seen(slot, tot_pos)
    if slot.get("base_sold_vol") is None:
        sv, sv_ok = _get_sold_vol_safe(code)
        if sv_ok:
            slot["base_sold_vol"] = sv


def _mark_sell_closing_hold(slot, log_msg):
    slot["sell_active"] = True
    slot["sell_done"] = True
    slot["sell_attempts"] = 99
    if not slot["closing_nocancel_logged"]:
        slot["closing_nocancel_logged"] = True
        _log(log_msg)


def _check_closing_orders_flags(stock_code, include_sell=True):
    has_tp_hold, ok_tp1 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_HOLD_STATUSES)
    has_sl_hold, ok_sl1 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_HOLD_STATUSES) if include_sell else (False, True)
    has_tp_tr, ok_tp2 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_TRANSIT_STATUSES)
    has_sl_tr, ok_sl2 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_TRANSIT_STATUSES) if include_sell else (False, True)
    ok_all = ok_tp1 and ok_sl1 and ok_tp2 and ok_sl2
    return (ok_all, has_tp_hold, has_sl_hold, has_tp_tr, has_sl_tr)


def _open_sell_ready_hhmmss():
    if str(SELL_OPEN_INIT_LEVEL or "").strip().lower() == "prebury":
        return 92530
    delay_s = max(0, min(180, _safe_int(SELL_OPEN_DELAY_SEC, 3)))
    tot_s = 9 * 3600 + 30 * 60 + delay_s
    return int((tot_s // 3600) * 10000 + ((tot_s % 3600) // 60) * 100 + (tot_s % 60))


def _open_sell_uptrend_cap_hhmmss():
    max_s = max(0, min(180, _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0)))
    if max_s <= 0:
        return 0
    tot_s = 9 * 3600 + 30 * 60 + max_s
    return int((tot_s // 3600) * 10000 + ((tot_s % 3600) // 60) * 100 + (tot_s % 60))


def _extract_eff_bid1(tk, fallback_px=0.0):
    if isinstance(tk, dict):
        bp = tk.get("bidPrice")
        if isinstance(bp, (list, tuple)) and len(bp) > 0:
            b1 = _safe_pos_float(bp[0], 0.0)
            if b1 > 0.0:
                return b1
        lp = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if lp > 0.0:
            return lp
    return _safe_pos_float(fallback_px, 0.0)


def _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms):
    if 93000 <= hhmmss < ready_hms and _safe_pos_float(slot.get("uptrend_base_bid1"), 0.0) <= 0.0:
        b1 = _extract_eff_bid1(tk, open_px)
        if b1 > 0.0:
            slot["uptrend_base_bid1"] = b1


def _eval_open_sell_uptrend_gate(slot, stock_code, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl):
    """V25.4 开盘 bid1 3s上行续持拐头卖状态机: 返回 (是否放行立即卖, 备注)"""
    max_s = max(0, min(180, _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0)))
    delay_s = max(0, min(180, _safe_int(SELL_OPEN_DELAY_SEC, 3)))
    if max_s <= 0 or max_s <= delay_s or open_lvl == "prebury" or hhmmss >= 93500:
        slot["uptrend_holding"] = False
        return (True, "")
    if _is_sealed_dt(tk, dt_floor):
        slot["uptrend_holding"] = False
        return (True, "")
    if eff_zt > 0.0 and _is_sealed_zt(tk, eff_zt):
        was_hold = bool(slot.get("uptrend_holding"))
        slot["uptrend_holding"] = False
        if was_hold:
            _log("[V25.4封涨停兑现] {0} {1:06d} 续持期间已封涨停 {2:.2f}, 立即按 {3} 兑现".format(
                stock_code, hhmmss, eff_zt, open_lvl))
            return (True, "封涨停即兑现")
        return (True, "")
    cap_hms = _open_sell_uptrend_cap_hhmmss()
    if cap_hms > 0 and hhmmss >= cap_hms:
        if slot.get("uptrend_holding"):
            slot["uptrend_holding"] = False
            _log("[V25.4上行触顶强卖] {0} {1:06d} 达到续持上限 {2}s, 立即按 {3} 卖出".format(
                stock_code, hhmmss, max_s, open_lvl))
            return (True, "上行续持满{0}s".format(max_s))
        return (True, "")
    cur_b1 = _extract_eff_bid1(tk, open_px)
    if cur_b1 <= 0.0:
        slot["uptrend_holding"] = False
        return (True, "")
    now_tsec = _trading_now_sec()
    if (not slot.get("uptrend_holding")) and int(slot.get("uptrend_last_sample_ts", 0)) == 0:
        ref_b1 = _safe_pos_float(slot.get("uptrend_base_bid1"), 0.0)
        if ref_b1 <= 0.0:
            ref_b1 = _safe_pos_float(open_px, 0.0)
        if ref_b1 > 0.0 and cur_b1 > ref_b1 + 1e-6:
            slot["uptrend_holding"] = True
            slot["uptrend_last_bid1"] = cur_b1
            slot["uptrend_last_sample_ts"] = now_tsec
            if not slot.get("uptrend_hold_logged"):
                slot["uptrend_hold_logged"] = True
                _log("[V25.4上行续持] {0} {1:06d} bid1={2:.2f}>{3:.2f} 3s上行暂缓卖(上限{4}s)".format(
                    stock_code, hhmmss, cur_b1, ref_b1, max_s))
            return (False, "")
        return (True, "")
    if slot.get("uptrend_holding"):
        prev_b1 = _safe_pos_float(slot.get("uptrend_last_bid1"), 0.0)
        if prev_b1 > 0.0 and cur_b1 < prev_b1 - 1e-6:
            slot["uptrend_holding"] = False
            _log("[V25.4拐头触发卖] {0} {1:06d} bid1={2:.2f}<前3s={3:.2f} 立即按 {4} 卖出".format(
                stock_code, hhmmss, cur_b1, prev_b1, open_lvl))
            return (True, "bid1拐头{0:.2f}<{1:.2f}".format(cur_b1, prev_b1))
        if _elapsed_sec_safe(slot, "uptrend_last_sample_ts", now_tsec) >= 3:
            slot["uptrend_last_bid1"] = cur_b1
            slot["uptrend_last_sample_ts"] = now_tsec
        return (False, "")
    return (True, "")


def _get_sell_ladder(init_lvl):
    lv = str(init_lvl or "bid2").strip().lower()
    if lv == "prebury":
        return ("prebury", "bid5", "cage_floor")
    if lv == "bid1":
        return ("bid1", "bid2", "bid5", "cage_floor")
    if lv == "bid2":
        return ("bid2", "bid5", "cage_floor")
    if lv == "bid3":
        return ("bid3", "bid5", "cage_floor")
    if lv == "bid5":
        return ("bid5", "cage_floor")
    return ("cage_floor",)


def _is_sell_hard_floor_due(slot, now_tsec):
    hf_sec = max(0, _safe_int(SELL_HARD_FLOOR_SEC, 12))
    return (
        bool(slot.get("sell_is_urgent"))
        and hf_sec > 0
        and int(slot.get("sell_trigger_ts", 0)) > 0
        and (not slot.get("sell_hard_floor_used"))
        and (_elapsed_sec_safe(slot, "sell_trigger_ts", now_tsec) >= hf_sec)
    )


def _resolve_sell_rung_level(slot, hhmmss, now_tsec, next_step=False):
    if hhmmss >= 145700:
        return ("cage_floor", 0, False)
    init_lvl = str(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
    ladder = _get_sell_ladder(init_lvl)
    cur_idx = max(0, _safe_int(slot.get("sell_rung_idx"), 0))
    idx = min(len(ladder) - 1, cur_idx + 1) if next_step else min(len(ladder) - 1, cur_idx)
    if _is_sell_hard_floor_due(slot, now_tsec):
        return ("cage_floor", len(ladder) - 1, True)
    lvl = ladder[idx]
    if lvl == "prebury" and hhmmss >= 93000:
        lvl = "bid5" if next_step else "bid2"
    return (lvl, idx, False)


def _check_sell_slippage_once(slot, stock_code):
    if DRY_RUN or slot.get("slippage_checked"):
        return
    ref_px = _safe_pos_float(slot.get("sell_trigger_ref_px"), 0.0)
    if ref_px <= 0.0:
        return
    sv, sa, q_ok = _get_sold_progress_safe(stock_code)
    if not q_ok:
        return
    base_v = int(slot.get("base_sold_vol") or 0)
    base_a = _safe_nonneg_float((_G_STATE.get("swap_base_sold_amt") or {}).get(stock_code), 0.0)
    dv = sv - base_v
    da = max(0.0, sa - base_a)
    if dv > 0 and da > 0.0:
        slot["slippage_checked"] = True
        _check_and_log_fill_slippage(False, stock_code, da / float(dv), ref_px, "开盘/触发参考价")


def _pre_or_live_sell_px(tk, bench_px, dt_floor, pre_close, hhmmss, level="bid2", zt_px=0.0):
    if hhmmss < 93000:
        return _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=zt_px)
    return _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=level, zt_px=zt_px)


def _adopt_live_sell_slot(slot, stock_code, reason, log_adopted=False):
    has_sl_rec, ok_sl_rec = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if not ok_sl_rec:
        return False
    if has_sl_rec:
        slot["sell_active"] = True
        if slot["sell_attempts"] == 0:
            slot["sell_attempts"] = 1
        if slot["sell_last_ts"] == 0:
            slot["sell_last_ts"] = _trading_now_sec()
        if int(slot.get("sell_trigger_ts", 0)) == 0:
            slot["sell_trigger_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
        if not slot.get("sell_init_level"):
            slot["sell_init_level"] = str(SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
        if not slot.get("sell_is_urgent"):
            slot["sell_is_urgent"] = bool(
                SELL_0925_CUT_BELOW >= 9000.0
                or _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0
                or SELL_1455_MODE == "FORCE_1454_SWAP"
                or _hhmmss_int() < 93500
            )
        if not slot["sell_reason"]:
            slot["sell_reason"] = reason
        if log_adopted:
            _log("重启恢复在途卖单监控: {0}".format(stock_code))
    return True


def _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, stock_code, hhmmss):
    """P1#3: 14:55-14:56:59 CLOSE_FORCE 遇跌停锁定先撤高挂止盈单 TP_TAG, 确保 14:57 前解冻"""
    if hhmmss >= 145700 or slot.get("pre_tp_canceled"):
        return
    if (not DRY_RUN) and (not slot.get("pre_tp_sent")):
        has_tp_dt, ok_tp_dt = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp_dt) or (not has_tp_dt):
            return
        slot["pre_tp_sent"] = True
    if not slot.get("pre_tp_sent"):
        return
    if DRY_RUN:
        c = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
        if c == 0:
            _log("[DRY_RUN演练撤单] {0} 模拟撤销预挂止盈单 TP_TAG".format(stock_code))
            c = 1
        slot["pre_tp_canceled"] = True
        _log("14:55 CLOSE_FORCE 遇跌停先撤高挂止盈单 TP_TAG(撤{0}笔), 确保14:57前解冻: {1}".format(c, stock_code))
        return
    has_tp_act, ok_tp_act = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if not ok_tp_act:
        return
    if not has_tp_act:
        slot["pre_tp_canceled"] = True
        return
    c = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
    if c > 0:
        slot["pre_tp_canceled"] = True
        _log("14:55 CLOSE_FORCE 遇跌停先撤高挂止盈单 TP_TAG(撤{0}笔), 确保14:57前解冻: {1}".format(c, stock_code))
        return
    has_tp_51, ok_tp_51 = _has_order_with_statuses_safe(stock_code, TP_TAG, (51,))
    has_tp_oth, ok_tp_oth = _has_order_with_statuses_safe(stock_code, TP_TAG, (48, 49, 50, 55, 255))
    if ok_tp_51 and ok_tp_oth and has_tp_51 and (not has_tp_oth):
        slot["pre_tp_canceled"] = True


def _trigger_sell_chase_slot(ContextInfo, slot, stock_code, tk, dt_floor, reason, px_override=None, pre_close=0.0, init_level=None, is_urgent=False, eff_zt=0.0):
    """激活卖出并自带 57废单次秒重发 + V25.3阶梯追卖 + 封死跌停DtDefer + 14:57禁撤保护"""
    hhmmss = _hhmmss_int()
    eff_init = str(init_level or ("bid1" if hhmmss >= 93500 else (SELL_OPEN_INIT_LEVEL or "bid2"))).strip().lower()
    if not slot.get("sell_init_level"):
        slot["sell_init_level"] = eff_init
    if is_urgent:
        slot["sell_is_urgent"] = True
    if int(slot.get("sell_trigger_ts", 0)) == 0:
        slot["sell_trigger_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
    if _safe_pos_float(slot.get("sell_trigger_ref_px"), 0.0) <= 0.0 and isinstance(tk, dict):
        op_r = _safe_pos_float(tk.get("open"), 0.0)
        lp_r = _safe_pos_float(tk.get("lastPrice"), 0.0)
        slot["sell_trigger_ref_px"] = op_r if (hhmmss < 93500 and op_r > 0.0) else (lp_r or op_r)
    if _is_sealed_dt(tk, dt_floor):
        if SELL_1455_MODE == "CLOSE_FORCE" and 145500 <= hhmmss < 145700 and (stock_code == SELL_CODE):
            _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, stock_code, hhmmss)
        if not slot["sell_active"]:
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            _log("一字/封死跌停暂缓卖单(DtDefer顺延): {0} ({1})".format(stock_code, reason))
        return

    if (not DRY_RUN) and (not slot["pre_tp_sent"]) and (not slot["pre_tp_canceled"]):
        has_tp_boot, ok_tp_boot = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if not ok_tp_boot:
            _log("WARN 查询TP_TAG委托失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
            return
        if has_tp_boot:
            slot["pre_tp_sent"] = True

    if slot["pre_tp_sent"] and (not slot["pre_tp_canceled"]):
        if hhmmss >= 145700:
            if DRY_RUN:
                ok_tp_c, has_tp_hold, _sl_h, has_tp_tr, _sl_tr = True, True, False, False, False
            else:
                ok_tp_c, has_tp_hold, _sl_h, has_tp_tr, _sl_tr = _check_closing_orders_flags(stock_code, include_sell=False)
            if (not DRY_RUN) and (not ok_tp_c):
                _log("WARN 14:57查询TP_TAG委托失败, 暂缓操作等待下秒重试: {0}".format(stock_code))
                return
            if has_tp_hold:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, TP_TAG无法撤销, 停止重复撤单: {0}".format(stock_code))
                return
            if has_tp_tr:
                slot["pre_tp_canceled"] = True
                slot["sell_active"] = True
                slot["sell_reason"] = reason
                slot["sell_last_ts"] = _trading_now_sec()
                _log("14:57收盘集合竞价等待在途TP_TAG确认/解冻: {0}".format(stock_code))
                return
            slot["pre_tp_canceled"] = True
        else:
            c = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
            if DRY_RUN and c == 0:
                _log("[DRY_RUN演练撤单] {0} 模拟撤销预挂止盈单 TP_TAG".format(stock_code))
                c = 1
            slot["pre_tp_canceled"] = True
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            slot["sell_last_ts"] = _trading_now_sec()
            _log("已先撤高挂止盈单(撤{0}笔), 2秒解冻后立即按阶梯档位卖出 {1}: {2}".format(
                c, stock_code, reason))
            return

    tot, can_sell, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not DRY_RUN) and (not pos_ok):
        _log("WARN 查询持仓失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
        return
    if (not DRY_RUN) and tot > 0:
        _record_sell_pos_seen(slot, tot)
    if (not DRY_RUN) and tot <= 0:
        if _confirm_zero_pos(ContextInfo, slot, stock_code, "触发卖出前持仓归零"):
            _check_sell_slippage_once(slot, stock_code)
        return

    eff_shares = can_sell
    eff_reason = reason
    if DRY_RUN:
        eff_shares, is_sim = _dry_sell_shares(stock_code, tot, can_sell)
        if is_sim:
            eff_reason = "{0} (DRY_RUN零持仓模拟{1}股)".format(reason, eff_shares)

    if eff_shares <= 0:
        if DRY_RUN:
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
            return
        if not _is_account_online(ContextInfo):
            _log("WARN 账户离线/未就绪, 暂缓冻结股数核验等待下秒重试: {0}".format(stock_code))
            return
        if hhmmss >= 145700:
            ok_cl, has_tp_hold, has_sl_hold, has_tp_tr, has_sl_tr = _check_closing_orders_flags(stock_code, include_sell=True)
            if not ok_cl:
                _log("WARN 查询冻结委托状态失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
                return
            if has_tp_hold or has_sl_hold:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, 维持现有卖单待撮合: {0}".format(stock_code))
                return
            if has_tp_tr or has_sl_tr:
                slot["sell_active"] = True
                slot["sell_reason"] = reason
                slot["sell_last_ts"] = _trading_now_sec()
                _log("14:57收盘集合竞价等待待撤卖单解冻: {0}".format(stock_code))
                return
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
            return
        has_tp, ok_tp = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_sl, ok_sl = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp) or (not ok_sl):
            _log("WARN 查询冻结委托状态失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
            return
        if has_tp or has_sl:
            _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
            _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            slot["sell_last_ts"] = _trading_now_sec()
            _log("可卖股数暂为0, 先撤活跃卖单待解冻: {0}".format(stock_code))
        else:
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
        return

    if (not DRY_RUN) and 0 < eff_shares < 100 and eff_shares < tot:
        if not slot.get("odd_lot_warned"):
            slot["odd_lot_warned"] = True
            _log("[零股残余提醒] {0} 可卖仅{1}股(<100股且总仓{2}股), 交易所禁止零碎部卖, 停止发废单".format(stock_code, eff_shares, tot))
        return

    rung_lvl, rung_idx, hf_hit = _resolve_sell_rung_level(slot, hhmmss, _trading_now_sec(), next_step=False)
    sell_px = _round2(px_override) if px_override is not None else _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=rung_lvl, zt_px=eff_zt)
    if sell_px <= 0.0:
        sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="cage_floor", zt_px=eff_zt)
    if _send_order(ContextInfo, False, stock_code, sell_px, eff_shares, eff_reason, tag=SELL_TAG):
        slot["sell_active"] = True
        slot["sell_reason"] = reason
        slot["sell_attempts"] += 1
        slot["sell_rung_idx"] = rung_idx
        if hf_hit:
            slot["sell_hard_floor_used"] = True
        slot["sell_last_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
        slot["sell_last_send_failed"] = False
    else:
        slot["sell_active"] = True
        slot["sell_reason"] = reason
        slot["sell_last_ts"] = _trading_now_sec()
        slot["sell_send_err_cnt"] += 1
        slot["sell_last_send_failed"] = True
        if slot["sell_send_err_cnt"] >= 5:
            slot["sell_done"] = True
            _log("ERR 卖单连续5次发单异常/拒单, 停止重试防刷屏: {0}".format(stock_code))
        elif slot["sell_send_err_cnt"] == 1:
            _log("WARN 首次发卖单异常未成, 已激活状态机2秒后自动重试: {0}".format(stock_code))


def _should_hold_sealed_zt(slot, tk, eff_zt):
    if eff_zt <= 0.0:
        return False
    if (
        (SELL_1455_MODE == "CLOSE_FORCE" and _hhmmss_int() >= 145500)
        or (SELL_1455_MODE == "FORCE_1454_SWAP" and _hhmmss_int() >= 145445)
        or (SELL_0925_CUT_BELOW >= 9000.0)
    ):
        return False
    rsn = str(slot.get("sell_reason") or "")
    if ("破位斩仓" in rsn) or ("清仓让路" in rsn) or ("全清让路" in rsn) or ("让位清仓" in rsn) or ("CLOSE_FORCE" in rsn) or ("FORCE_1454_SWAP" in rsn):
        return False
    if SELL_STRATEGY == "s_duli_kayidong":
        if ("越过止盈线" in rsn) or ("止盈" in rsn):
            return False
        if SELL_PRE_LIMIT_TP_PX > 0.0 and isinstance(tk, dict):
            cur_ref = _safe_pos_float(tk.get("lastPrice"), 0.0) or _safe_pos_float(tk.get("open"), 0.0)
            if cur_ref >= SELL_PRE_LIMIT_TP_PX:
                return False
    return _is_sealed_zt(tk, eff_zt)


def _maintain_active_sell_slot(ContextInfo, slot, stock_code, tk, dt_floor, hhmmss, pre_close=0.0, eff_zt=0.0):
    """维护已激活卖单(57次秒重发 / 预检拒单2s退避 / 14:57无笼子集合竞价 / 12s追卖)"""
    if slot["sell_done"] or (not slot["sell_active"]) or hhmmss < 93000 or hhmmss >= 145958:
        return

    tot, can_sell, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not DRY_RUN) and (not pos_ok):
        return
    if (not DRY_RUN) and tot > 0:
        _record_sell_pos_seen(slot, tot)
    if (not DRY_RUN) and tot <= 0:
        if _confirm_zero_pos(ContextInfo, slot, stock_code, "卖出完成持仓归零:"):
            _check_sell_slippage_once(slot, stock_code)
        return

    if SELL_1455_MODE == "CLOSE_FORCE" and 145500 <= hhmmss < 145700 and (stock_code == SELL_CODE) and _is_sealed_dt(tk, dt_floor):
        _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, stock_code, hhmmss)

    now_tsec = _trading_now_sec()

    # P2.3: 57 废单或意外54外部撤单次秒重发
    if (not DRY_RUN) and slot["sell_attempts"] >= 1:
        _unused_act_cnt, rej_keys, can_keys = _inspect_orders(stock_code, SELL_TAG, slot["handled_oids"])
        retry_keys = list(rej_keys) + (list(can_keys) if (hhmmss < 145650 and (not slot.get("closing_auction_tried")) and (not slot.get("closing_unfreeze_done"))) else [])
        if retry_keys and can_sell > 0 and slot["sell_reject_cnt"] < 3:
            has_live_sl_57, ok_live_sl_57 = _has_order_with_statuses_safe(
                stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES
            )
            if ok_live_sl_57 and (not has_live_sl_57) and (_elapsed_sec_safe(slot, "sell_last_ts", now_tsec) >= 1):
                if _is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt):
                    return
                if 0 < tot < 100 and slot["sell_reject_cnt"] >= 1:
                    slot["sell_done"] = True
                    slot["sell_attempts"] = 99
                    _log("[零股残余停止重发] {0} 仅余{1}股(<100股)已遭柜台拒单, 请手工整笔清零, 停止反复报废单".format(stock_code, tot))
                    return
                for k in retry_keys:
                    slot["handled_oids"][k] = True
                slot["sell_reject_cnt"] += 1
                sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="cage_floor", zt_px=eff_zt)
                r_tag = "57废单" if rej_keys else "54外部撤单"
                _log("卖单遭{0}, 次秒立刻重发(#{1}): {2} px={3:.2f}".format(
                    r_tag, slot["sell_reject_cnt"], stock_code, sell_px))
                if _send_order(ContextInfo, False, stock_code, sell_px, can_sell,
                               "卖单{0}次秒重发#{1} ({2})".format(r_tag, slot["sell_reject_cnt"], slot["sell_reason"]),
                               tag=SELL_TAG):
                    slot["sell_last_ts"] = now_tsec
                    slot["sell_last_send_failed"] = False
                    slot["sell_error_pending"] = False
                    _lad_57 = _get_sell_ladder(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2")
                    slot["sell_rung_idx"] = len(_lad_57) - 1
                    slot["sell_hard_floor_used"] = True
                    if hhmmss >= 145700:
                        slot["closing_auction_tried"] = True
                else:
                    if slot["sell_attempts"] > 0:
                        slot["sell_attempts"] -= 1
                    slot["sell_last_ts"] = now_tsec
                    slot["sell_send_err_cnt"] += 1
                    slot["sell_last_send_failed"] = True
                    slot["closing_auction_tried"] = False
                return

    # R5-P1-2: 异步 orderError_callback 预检拒单受控恢复 (严格 >=2秒退避, 上限5次)
    if (not DRY_RUN) and slot.get("sell_error_pending"):
        if slot["sell_send_err_cnt"] >= 5:
            slot["sell_done"] = True
            slot["sell_error_pending"] = False
            _log("ERR 卖单连续5次预检拒单/失败, 停止重试防刷屏: {0}".format(stock_code))
            return
        if _elapsed_sec_safe(slot, "sell_error_ts", now_tsec) < 2:
            return
        has_sl_err, ok_sl_err = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if not ok_sl_err:
            return
        if (not has_sl_err) and can_sell > 0 and (_is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt)):
            return
        slot["sell_error_pending"] = False
        if (not has_sl_err) and can_sell > 0:
            if slot["sell_attempts"] > 0:
                slot["sell_attempts"] -= 1
            sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="cage_floor", zt_px=eff_zt)
            _log("卖单遭预检拒单(orderError), 2秒退避后受控重发(#{0}): {1} px={2:.2f}".format(
                slot["sell_send_err_cnt"], stock_code, sell_px))
            if _send_order(ContextInfo, False, stock_code, sell_px, can_sell,
                           "卖单预检拒单受控重发#{0} ({1})".format(slot["sell_send_err_cnt"], slot["sell_reason"]),
                           tag=SELL_TAG):
                slot["sell_attempts"] += 1
                slot["sell_last_ts"] = now_tsec
                slot["sell_last_send_failed"] = False
                _lad_er = _get_sell_ladder(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2")
                slot["sell_rung_idx"] = len(_lad_er) - 1
                slot["sell_hard_floor_used"] = True
                if hhmmss >= 145700:
                    slot["closing_auction_tried"] = True
            else:
                slot["sell_last_ts"] = now_tsec
                slot["sell_send_err_cnt"] += 1
                slot["sell_last_send_failed"] = True
                slot["closing_auction_tried"] = False
            return

    if slot["sell_send_err_cnt"] >= 5:
        if not slot["sell_done"]:
            slot["sell_done"] = True
            _log("ERR 卖单连续5次发单失败, 停止重试防刷屏: {0}".format(stock_code))
        return

    # 14:57:00 后收盘集合竞价严禁撤单, 有可卖股数直挂跌停价成交
    if (not DRY_RUN) and hhmmss >= 145700:
        if _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) < 2:
            return
        if _is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt):
            return
        if not _is_account_online(ContextInfo):
            slot["thaw_miss_cnt"] = 0
            return
        ok_cl, has_tp_hold, has_sl_hold, has_tp_tr, has_sl_tr = _check_closing_orders_flags(stock_code, include_sell=True)
        if not ok_cl:
            return
        if can_sell == 0:
            if has_tp_hold or has_sl_hold:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, 持仓已挂在途单不再撤单: {0}".format(stock_code))
                return
            if has_tp_tr or has_sl_tr:
                slot["thaw_miss_cnt"] = 0
                slot["sell_last_ts"] = now_tsec
                return
            slot["thaw_miss_cnt"] += 1
            slot["sell_last_ts"] = now_tsec
            thaw_lim = 10 if (slot.get("pre_tp_sent") or slot.get("sell_attempts", 0) >= 1 or slot.get("closing_unfreeze_done")) else 3
            if slot["thaw_miss_cnt"] >= thaw_lim:
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                _log("可卖股数持续为0且无活跃挂单(T+1冻结), 停止追卖: {0}".format(stock_code))
            return
        slot["thaw_miss_cnt"] = 0
        if has_sl_hold:
            _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, 保留既有卖单等待撮合: {0}".format(stock_code))
            return
        if has_tp_tr or has_sl_tr:
            slot["sell_last_ts"] = now_tsec
            return
        if slot.get("closing_auction_tried") and (not slot.get("sell_last_send_failed")):
            return
        sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
        msg = "14:57收盘集合竞价无笼子卖出 ({0})".format(slot["sell_reason"])
        if _send_order(ContextInfo, False, stock_code, sell_px, can_sell, msg, tag=SELL_TAG):
            slot["sell_attempts"] += 1
            slot["sell_last_ts"] = now_tsec
            slot["sell_last_send_failed"] = False
            slot["closing_auction_tried"] = True
        else:
            slot["sell_last_ts"] = now_tsec
            slot["sell_send_err_cnt"] += 1
            slot["sell_last_send_failed"] = True
        return

    late_unfreeze_first = (
        145630 <= hhmmss < 145652
        and slot["sell_attempts"] >= 1
        and _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) >= 2
        and (not slot.get("closing_unfreeze_done"))
        and (not _should_hold_sealed_zt(slot, tk, eff_zt))
    )
    late_unfreeze_retry = (
        145642 <= hhmmss < 145654
        and bool(slot.get("closing_unfreeze_done"))
        and (not slot.get("closing_unfreeze_retry_done"))
        and _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) >= 8
        and (not _should_hold_sealed_zt(slot, tk, eff_zt))
    )
    if (not DRY_RUN) and (late_unfreeze_first or late_unfreeze_retry) and (not _is_sealed_dt(tk, dt_floor)):
        has_sl_uf, ok_sl_uf = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CANCELABLE_STATUSES)
        has_tp_uf, ok_tp_uf = _has_order_with_statuses_safe(stock_code, TP_TAG, _CANCELABLE_STATUSES)
        if ok_sl_uf and ok_tp_uf and (has_sl_uf or has_tp_uf or (late_unfreeze_first and can_sell == 0)):
            c_uf = 0
            if has_sl_uf or (late_unfreeze_first and can_sell == 0):
                c_uf += _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
            if has_tp_uf or (late_unfreeze_first and can_sell == 0):
                c_uf += _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
            if late_unfreeze_retry:
                slot["closing_unfreeze_retry_done"] = True
            elif c_uf > 0 or ((not has_sl_uf) and (not has_tp_uf)):
                slot["closing_unfreeze_done"] = True
            slot["sell_last_ts"] = now_tsec
            if c_uf > 0 or has_sl_uf or has_tp_uf:
                _log("14:56尾盘解冻撤单({0}), 释放可卖筹码待14:57收盘竞价卖出: {1}".format(
                    "二次补撤" if late_unfreeze_retry else "首撤", stock_code))
            return

    init_lvl_cur = str(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
    ladder_cur = _get_sell_ladder(init_lvl_cur)
    max_attempts = max(4, len(ladder_cur))
    hard_floor_due = _is_sell_hard_floor_due(slot, now_tsec)
    if slot.get("closing_unfreeze_done"):
        return
    if slot["sell_attempts"] >= max_attempts and (not hard_floor_due):
        return

    step_sec = max(2, _safe_int(SELL_CHASE_STEP_SEC, 6))
    wait_sec = 2 if (slot["sell_attempts"] == 0 or slot.get("sell_last_send_failed") or hard_floor_due) else step_sec
    if _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) < wait_sec:
        return
    if _is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt):
        return

    if DRY_RUN:
        if slot["sell_attempts"] >= 1 and hhmmss >= 145650:
            return
        if slot["pre_tp_sent"] and (not slot["pre_tp_canceled"]):
            if hhmmss >= 145700:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, TP_TAG无法撤销, 停止重复撤单: {0}".format(stock_code))
                return
            _log("[DRY_RUN演练撤单] {0} 模拟补撤预挂止盈单 TP_TAG".format(stock_code))
            slot["pre_tp_canceled"] = True
            slot["sell_last_ts"] = now_tsec
            return
        eff_shares, is_sim = _dry_sell_shares(stock_code, tot, can_sell)
        if eff_shares > 0:
            if slot["sell_attempts"] >= 1:
                _log("[DRY_RUN演练撤单] {0} 模拟撤销前序未成卖单准备追卖#{1}".format(
                    stock_code, slot["sell_attempts"] + 1))
            rung_lvl, rung_idx, hf_hit = _resolve_sell_rung_level(
                slot, hhmmss, now_tsec, next_step=(slot["sell_attempts"] >= 1 and (not slot.get("sell_last_send_failed")))
            )
            sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=rung_lvl, zt_px=eff_zt)
            msg = slot["sell_reason"] if slot["sell_attempts"] == 0 else "卖单未成追卖#{0}[{1}] ({2})".format(
                slot["sell_attempts"] + 1, rung_lvl, slot["sell_reason"])
            if is_sim:
                msg = "{0} (DRY_RUN零持仓模拟{1}股)".format(msg, eff_shares)
            if _send_order(ContextInfo, False, stock_code, sell_px, eff_shares, msg, tag=SELL_TAG):
                slot["sell_attempts"] += 1
                slot["sell_rung_idx"] = rung_idx
                if hf_hit or rung_lvl == "cage_floor":
                    slot["sell_hard_floor_used"] = True
                slot["sell_last_ts"] = now_tsec
        else:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("DRY_RUN 可卖股数为0(T+1冻结), 停止卖出: {0}".format(stock_code))
        return

    # 14:56:50-14:56:59 期间禁撤在途 SELL_TAG, 但若已无在途卖单且 can_sell>0 允许立即补发
    if slot["sell_attempts"] >= 1 and hhmmss >= 145650:
        has_sl_pre, ok_sl_pre = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_sl_pre) or has_sl_pre or can_sell == 0:
            return

    recheck_ts = now_tsec if wait_sec <= 2 else (now_tsec - (wait_sec - 2))

    if can_sell == 0:
        if not _is_account_online(ContextInfo):
            slot["thaw_miss_cnt"] = 0
            return
        c_tp = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
        if c_tp > 0:
            slot["sell_last_ts"] = recheck_ts
            slot["thaw_miss_cnt"] = 0
            _log("高挂止盈单股数未解冻, 继续补撤TP_TAG({0}笔): {1}".format(c_tp, stock_code))
            return
        c_st = _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
        if c_st == 0:
            c_st = _cancel_orders(ContextInfo, stock_code, STRAT_TAG, exclude_tag=BUY_TAG, record_oids=slot["handled_oids"])
        if c_st > 0:
            slot["sell_last_ts"] = recheck_ts
            slot["thaw_miss_cnt"] = 0
            _log("卖单未成已撤旧重追({0}笔): {1}".format(c_st, stock_code))
            return
        has_tp_act, ok_tp_act = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_sl_act, ok_sl_act = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp_act) or (not ok_sl_act):
            return
        if has_tp_act or has_sl_act:
            slot["thaw_miss_cnt"] = 0
            slot["sell_last_ts"] = recheck_ts
            return
        slot["thaw_miss_cnt"] += 1
        slot["sell_last_ts"] = recheck_ts
        thaw_lim_c = 10 if (slot.get("pre_tp_sent") or slot.get("sell_attempts", 0) >= 1 or slot.get("closing_unfreeze_done")) else 3
        if slot["thaw_miss_cnt"] >= thaw_lim_c:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数持续为0且无活跃挂单(T+1冻结), 停止追卖: {0}".format(stock_code))
        return

    slot["thaw_miss_cnt"] = 0
    has_tp_unk, ok_tp_unk = _has_order_with_statuses_safe(stock_code, TP_TAG, (255,))
    has_sl_unk, ok_sl_unk = _has_order_with_statuses_safe(stock_code, SELL_TAG, (255,))
    if (not ok_tp_unk) or (not ok_sl_unk):
        return
    if has_tp_unk or has_sl_unk:
        slot["sell_last_ts"] = recheck_ts
        return
    has_tp_live, ok_tp = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_ORDER_STATUSES)
    if not ok_tp:
        return
    if has_tp_live:
        c_tp = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
        slot["sell_last_ts"] = recheck_ts
        if c_tp > 0:
            _log("尚有活跃TP_TAG止盈单, 补撤({0}笔)等待解冻: {1}".format(c_tp, stock_code))
        return
    has_sl_live, ok_sl = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_ORDER_STATUSES)
    if not ok_sl:
        return
    if has_sl_live:
        c_st = _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
        slot["sell_last_ts"] = recheck_ts
        if c_st > 0:
            _log("卖单{0}秒未成已撤旧重追: {1}".format(wait_sec, stock_code))
        return

    rung_lvl, rung_idx, hf_hit = _resolve_sell_rung_level(
        slot, hhmmss, now_tsec, next_step=(slot["sell_attempts"] >= 1 and (not slot.get("sell_last_send_failed")))
    )
    sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=rung_lvl, zt_px=eff_zt)
    msg = slot["sell_reason"] if slot["sell_attempts"] == 0 else "卖单未成追卖#{0}[{1}] ({2})".format(
        slot["sell_attempts"] + 1, rung_lvl, slot["sell_reason"])
    if _send_order(ContextInfo, False, stock_code, sell_px, can_sell, msg, tag=SELL_TAG):
        slot["sell_attempts"] += 1
        slot["sell_rung_idx"] = rung_idx
        if hf_hit or rung_lvl == "cage_floor":
            slot["sell_hard_floor_used"] = True
        slot["sell_last_ts"] = now_tsec
        slot["sell_last_send_failed"] = False
    else:
        slot["sell_last_ts"] = now_tsec
        slot["sell_send_err_cnt"] += 1
        slot["sell_last_send_failed"] = True


def _check_pre_tp_health(ContextInfo, slot, stock_code, hhmmss):
    """P0.1+R5: 预挂止盈单 2 秒后核查 57/54 或 orderError_callback, 09:30 后自动解锁重挂/兑现"""
    if DRY_RUN or (not slot["pre_tp_sent"]) or slot["pre_tp_canceled"] or slot["sell_active"] or slot["sell_done"]:
        return
    if hhmmss < 93000 or hhmmss >= 145950:
        return
    now_tsec = _trading_now_sec()
    if _elapsed_sec_safe(slot, "pre_tp_sent_ts", now_tsec) < 2:
        return
    tot, can_tp, pos_ok = _get_pos_volumes_safe(stock_code)
    if not pos_ok:
        return
    if tot > 0:
        _record_sell_pos_seen(slot, tot)
    if tot <= 0:
        _confirm_zero_pos(ContextInfo, slot, stock_code, "预挂止盈守卫持仓归零:")
        return
    has_tp_live, ok_tp_live = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if (not ok_tp_live) or has_tp_live:
        return
    _unused_tp_act, rej_keys, can_keys = _inspect_orders(
        stock_code, TP_TAG, slot["handled_oids"], include_53_as_can=(can_tp > 0)
    )
    bad_keys = rej_keys + can_keys
    if not bad_keys:
        if slot.get("pre_tp_error_pending") and (_elapsed_sec_safe(slot, "pre_tp_error_ts", now_tsec) >= 2):
            slot["pre_tp_error_pending"] = False
            if slot["pre_tp_retry_cnt"] < 2 and int(slot.get("pre_tp_send_err_cnt", 0)) < 5:
                slot["pre_tp_retry_cnt"] += 1
                slot["pre_tp_sent"] = False
                _log("预挂止盈单遭预检拒单(orderError), 2秒退避后第{0}/2次自动补挂: {1}".format(
                    slot["pre_tp_retry_cnt"], stock_code))
            else:
                slot["pre_tp_canceled"] = True
                _log("预挂止盈单异常重试已达上限, 停止补挂: {0}".format(stock_code))
        return
    for k in bad_keys:
        slot["handled_oids"][k] = True
    slot["pre_tp_error_pending"] = False
    if slot["pre_tp_retry_cnt"] < 2:
        slot["pre_tp_retry_cnt"] += 1
        slot["pre_tp_sent"] = False
        kind = "废单57" if rej_keys else "意外撤单54/53"
        _log("预挂止盈单异常({0}), 解锁第{1}/2次自动补挂/兑现: {2}".format(
            kind, slot["pre_tp_retry_cnt"], stock_code))
    else:
        slot["pre_tp_canceled"] = True
        _log("预挂止盈单已达最大重试次数(2次), 停止补挂: {0}".format(stock_code))


def _completed_5m_bar_hhmm(hhmmss):
    """将当前 HHMMSS 映射为最近已收盘的 5 分钟 K 线结束时间 HHMM (0935..1130, 1305..1455)"""
    hh = int(hhmmss // 10000)
    mm = int((hhmmss % 10000) // 100)
    cur_hm = hh * 100 + mm
    if cur_hm < 935 or (1130 < cur_hm < 1305) or cur_hm >= 1500:
        return 0
    total_m = hh * 60 + mm
    bar_m = (total_m // 5) * 5
    if cur_hm <= 1130:
        if bar_m < 9 * 60 + 35:
            return 0
        return int((bar_m // 60) * 100 + (bar_m % 60))
    if bar_m < 13 * 60 + 5:
        return 0
    return int((bar_m // 60) * 100 + (bar_m % 60))


def _update_5m_bar_at_1130(ContextInfo, hhmmss):
    """补采 11:30:00至11:30:05 午盘收盘前最后一根5m状态(零发单), 防止午休跳过1130柱导致5d/5b漏判或误斩"""
    if not SELL_CODE:
        return
    slot = _get_sell_slot(SELL_CODE, is_basket=False)
    if slot["sell_done"] or slot["sell_active"] or int(slot.get("bar5m_last_hhmm", 0)) >= 1130:
        return
    ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
    tk = _get_fresh_tick_or_none(ticks, SELL_CODE)
    if not tk:
        return
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if last_px <= 0.0:
        return
    pre_close = SELL_PRE_CLOSE if SELL_PRE_CLOSE > 0.0 else _safe_pos_float(tk.get("lastClose"), 0.0)
    eff_zt = SELL_ZT_PX if SELL_ZT_PX > 0.0 else _calc_zt_px(SELL_CODE, pre_close)
    is_zt = _is_sealed_zt(tk, eff_zt)
    vwap_now = _calc_vwap(tk, SELL_CODE, pre_close)
    slot["bar5m_last_hhmm"] = 1130
    if slot.get("bar5m_was_sealed") and (not is_zt):
        slot["bar5m_reopen_cnt"] = int(slot.get("bar5m_reopen_cnt", 0)) + 1
    slot["bar5m_was_sealed"] = bool(is_zt)
    if (not is_zt) and vwap_now > 0.0 and last_px < vwap_now - 1e-6:
        slot["bar5m_vwap_streak"] = int(slot.get("bar5m_vwap_streak", 0)) + 1
        if (SELL_STRATEGY == "s_2to3" and SELL_V232_2TO3_ENABLED and (not SELL_2TO3_BUY_DAY_SEALED)
                and SELL_2TO3_HOLD_DAY == 1 and SELL_2TO3_UNSEAL_HHMM > 0
                and 1130 >= SELL_2TO3_UNSEAL_HHMM and slot["bar5m_vwap_streak"] >= SELL_2TO3_UNSEAL_BARS):
            slot["bar5m_pending_1130_sell"] = True
    else:
        slot["bar5m_vwap_streak"] = 0


def _check_runtime_ex_div_rescale(slot, stock_code, tk):
    """Pit #5: 运行时检测隔夜除权除息(|live_pc/plan_pc-1|>0.5%)并自动按比例重算阈值(先验价位一致性防单帧毛刺)"""
    if slot.get("ex_div_warned") or SELL_PRE_CLOSE <= 0.0 or (not isinstance(tk, dict)):
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    live_pc = _safe_pos_float(tk.get("lastClose"), 0.0)
    if live_pc <= 0.0:
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    ref_px = _safe_pos_float(tk.get("lastPrice"), 0.0) or _safe_pos_float(tk.get("open"), 0.0)
    zt_chk = _resolve_eff_zt_cap(stock_code, 0.0, tk)
    if zt_chk <= 0.0:
        zt_chk = _calc_zt_px(stock_code, live_pc)
    dt_chk = _resolve_eff_dt_floor(stock_code, live_pc, tk)
    if ref_px <= 0.0 or (zt_chk > 0.0 and ref_px > zt_chk + 0.02) or (dt_chk > 0.0 and ref_px < dt_chk - 0.02):
        _log("WARN [EX_DIV_GLITCH_SKIP] {0} 首帧 lastClose={1:.2f} 与现价/开盘={2:.2f} 越界矛盾, 判为单帧毛刺跳过重算".format(
            stock_code, live_pc, ref_px))
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    slot["ex_div_warned"] = True
    if abs(live_pc / SELL_PRE_CLOSE - 1.0) <= 0.005:
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    ratio = live_pc / SELL_PRE_CLOSE
    old_pc = SELL_PRE_CLOSE
    g = globals()
    g["SELL_PRE_CLOSE"] = _round2(live_pc)
    g["SELL_ZT_PX"] = _calc_zt_px(stock_code, live_pc)
    for k in ("SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX"):
        v = _safe_nonneg_float(g.get(k), 0.0)
        if 0.0 < v < 9000.0:
            g[k] = _round2(v * ratio)
    _log("WARN [EX_DIV_AUTO_RESCALE] 检测到 {0} 隔夜除权除息! 计划昨收={1:.2f} -> 实盘昨收={2:.2f} (比例={3:.4f}), 已重算涨停价与止盈斩仓线".format(
        stock_code, old_pc, live_pc, ratio))
    return (g["SELL_PRE_CLOSE"], g["SELL_ZT_PX"])


def _parse_5m_bar_rows(raw_md, stock_code, trade_date_str, max_hhmmss):
    td8 = str(trade_date_str or "").replace("-", "")
    rows = []
    data = raw_md.get(stock_code) if isinstance(raw_md, dict) else raw_md
    if data is None:
        return rows
    if hasattr(data, "iterrows") and hasattr(data, "index"):
        for idx_k, r in data.iterrows():
            rows.append((str(idx_k), _safe_pos_float(r.get("close"), 0.0), _safe_pos_float(r.get("high"), 0.0),
                         _safe_nonneg_float(r.get("volume"), 0.0), _safe_nonneg_float(r.get("amount"), 0.0)))
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                rows.append((str(item.get("time") or item.get("timetag") or ""),
                             _safe_pos_float(item.get("close"), 0.0), _safe_pos_float(item.get("high"), 0.0),
                             _safe_nonneg_float(item.get("volume"), 0.0), _safe_nonneg_float(item.get("amount"), 0.0)))
    out = []
    for ts_s, cl, hi, vol, amt in rows:
        digits = "".join(ch for ch in ts_s if ch.isdigit())
        if len(digits) < 12 or (td8 and (not digits.startswith(td8))):
            continue
        b_hms = _safe_int(digits[8:14].ljust(6, "0"), 0)
        b_hm = int(b_hms // 100)
        if b_hms > max_hhmmss or b_hm < 935 or b_hm > 1500 or cl <= 0.0:
            continue
        out.append((b_hm, cl, hi if hi > 0.0 else cl, vol, amt))
    out.sort(key=lambda x: x[0])
    return out


def _backfill_intraday_sell_state_on_restart(ContextInfo, slot, stock_code, pre_close, eff_zt, hhmmss):
    """Pit #2: 盘中重启(>=09:35)自动回填当日5m K线, 恢复 reopen_cnt / vwap_streak / zt_at_1030 / intraday_high"""
    if slot.get("restart_backfilled") or hhmmss < 93500:
        return
    if int(_G_STATE.get("start_hhmmss", 0)) < 93500 or int(slot.get("bar5m_last_hhmm", 0)) > 0:
        slot["restart_backfilled"] = True
        return
    slot["restart_backfilled"] = True
    fn = getattr(ContextInfo, "get_market_data_ex", None)
    if fn is None:
        _log("WARN [重启5m回填不可用] 盘中重启({0:06d})无 get_market_data_ex, {1} 5m状态从重启时刻起算".format(hhmmss, stock_code))
        return
    try:
        raw_md = fn(["close", "high", "volume", "amount"], [stock_code], period="5m", count=48, dividend_type="none")
        bars = _parse_5m_bar_rows(raw_md, stock_code, TRADE_DATE, hhmmss)
    except Exception as eb:
        _log("WARN [重启5m回填异常] {0}: {1}".format(stock_code, eb))
        return
    if not bars:
        _log("WARN [重启5m回填为空] 盘中重启({0:06d})未取到 {1} 当日5m数据, 5m状态从重启时刻起算".format(hhmmss, stock_code))
        return
    cum_v = 0.0
    cum_a = 0.0
    for b_hm, cl, hi, vol, amt in bars:
        slot["intraday_high"] = max(slot["intraday_high"], hi, cl)
        cum_v += vol
        cum_a += amt
        b_zt = (eff_zt > 0.0) and (cl >= eff_zt - 0.005)
        b_vwap = _calc_vwap({"amount": cum_a, "volume": cum_v, "lastPrice": cl, "lastClose": pre_close}, stock_code, pre_close)
        if slot.get("bar5m_was_sealed") and (not b_zt):
            slot["bar5m_reopen_cnt"] = int(slot.get("bar5m_reopen_cnt", 0)) + 1
        slot["bar5m_was_sealed"] = bool(b_zt)
        if (not b_zt) and b_vwap > 0.0 and cl < b_vwap - 1e-6:
            slot["bar5m_vwap_streak"] = int(slot.get("bar5m_vwap_streak", 0)) + 1
        else:
            slot["bar5m_vwap_streak"] = 0
        slot["bar5m_last_hhmm"] = b_hm
        if hhmmss > 103500 and (not slot["vwap_checked_1030"]) and b_hm == 1030:
            slot["vwap_checked_1030"] = True
            slot["zt_at_1030"] = bool(b_zt)
    _log("[重启5m回填] {0} 成功回填{1}根5m K线: reopen={2} streak={3} zt1030={4} high={5:.2f}".format(
        stock_code, len(bars), slot["bar5m_reopen_cnt"], slot["bar5m_vwap_streak"], slot["zt_at_1030"], slot["intraday_high"]))


def _emit_sell_guard_heartbeat(slot, stock_code, last_px, pre_close, vwap_now, is_zt, hhmmss):
    """V25.3 守卫心跳(纯百分比): 状态变化或满30分钟输出一次"""
    if hhmmss < 93000 or last_px <= 0.0 or pre_close <= 0.0 or slot.get("sell_done"):
        return
    if slot.get("sell_active"):
        cur_st = "SELLING"
    elif slot.get("guard_armed"):
        cur_st = "GUARD_ARMED"
    elif slot.get("trail20_armed"):
        cur_st = "TRAIL20_ARMED"
    elif is_zt:
        cur_st = "SEALED_ZT"
    else:
        cur_st = "HOLDING"
    now_s = _trading_now_sec()
    last_ts = int(slot.get("guard_hb_last_ts", 0))
    if cur_st == slot.get("guard_hb_last_state") and last_ts > 0 and _elapsed_sec_safe(slot, "guard_hb_last_ts", now_s) < 1800:
        return
    slot["guard_hb_last_ts"] = now_s
    slot["guard_hb_last_state"] = cur_st
    chg_pct = (last_px / pre_close - 1.0) * 100.0
    vwap_txt = "偏离均线{0:+.2f}%".format((last_px / vwap_now - 1.0) * 100.0) if vwap_now > 0.0 else "均线待算"
    _log("[守卫心跳] {0}({1}) 状态={2} | 当前涨 {3:+.2f}% | {4} | 护利={5} | 重开={6}".format(
        stock_code, SELL_STRATEGY, cur_st, chg_pct, vwap_txt,
        "已激活" if slot.get("guard_armed") else "未激活", int(slot.get("bar5m_reopen_cnt", 0))))


def _check_linked_bo_trigger(ContextInfo, slot, sell_code, tk, dt_floor, pre_close, eff_zt, hhmmss, pre_btk=None):
    """V25.3 场景C: BREAKOUT 盘中条件联动卖老仓 (warn_pct==0.0 仅触价瞬间触发; >0.0 触价或距触发<=WARN_PCT且高于开盘+0.3%)"""
    warn_pct = _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0)
    if warn_pct < 0.0 or BUY_MODE != "BREAKOUT" or (not BUY_CODE) or BUY_TRIGGER_PX <= 0.0:
        return False
    if hhmmss < 93000 or slot.get("sell_active") or slot.get("sell_done"):
        return False
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    if hhmmss >= cancel_hhmm * 100:
        if not slot.get("linked_bo_expired_logged"):
            slot["linked_bo_expired_logged"] = True
            _log("[BREAKOUT联动到期] 新票 {0} 已过撤单线 {1} 未触警戒, 联动自动作废, 老仓 {2} 继续按原守卫持有".format(
                BUY_CODE, cancel_hhmm, sell_code))
        return False
    if isinstance(pre_btk, dict):
        btk = pre_btk
    else:
        bticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
        btk = _get_fresh_tick_or_none(bticks, BUY_CODE)
    if not btk:
        return False
    b_last = _safe_pos_float(btk.get("lastPrice"), 0.0)
    b_open = _safe_pos_float(btk.get("open"), 0.0)
    if b_last <= 0.0:
        return False
    b_zt = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, btk)
    if _is_sealed_zt(btk, b_zt):
        return False
    hit_trig = (b_last >= BUY_TRIGGER_PX - 1e-6)
    if warn_pct == 0.0:
        should_fire = hit_trig
    else:
        warn_px = _round2(BUY_TRIGGER_PX * (1.0 - warn_pct / 100.0))
        open_ok = (b_open <= 0.0) or (b_last > b_open * 1.003)
        should_fire = hit_trig or (b_last >= warn_px - 1e-6 and open_ok)
    if should_fire:
        dist_pct = (BUY_TRIGGER_PX / b_last - 1.0) * 100.0
        slot["linked_bo_armed"] = True
        lvl = SELL_OPEN_INIT_LEVEL if SELL_OPEN_INIT_LEVEL in ("bid1", "bid2", "bid3", "bid5", "cage_floor") else "bid2"
        _log("[BREAKOUT联动卖老仓] 新票 {0} 进入警戒区(距触发 {1:+.2f}% <= {2:.1f}%), 启动急卖清老仓 {3} ({4}+{5}s梯追)".format(
            BUY_CODE, dist_pct, warn_pct, sell_code, lvl, _safe_int(SELL_CHASE_STEP_SEC, 6)))
        _append_swap_ms_log({
            "event": "linked_bo_sell_arm",
            "code": str(sell_code or ""),
            "buy_code": str(BUY_CODE or ""),
            "dist_pct": float("{0:.3f}".format(dist_pct)),
            "warn_pct": warn_pct,
            "dry_run": DRY_RUN,
        })
        _trigger_sell_chase_slot(
            ContextInfo, slot, sell_code, tk, dt_floor,
            "BREAKOUT联动让位清仓(新票{0}距触价{1:+.2f}%)".format(BUY_CODE, dist_pct),
            None, pre_close, init_level=lvl, is_urgent=True, eff_zt=eff_zt,
        )
        return True
    return False


def _is_dirty_or_halted_tick(tk, pre_close, eff_zt, dt_floor, hhmmss):
    """V25.3 脏快照/临停/单帧毛刺过滤: 拦截越界价格毛刺与零盘口零成交停牌帧"""
    if hhmmss < 93000 or (not isinstance(tk, dict)):
        return (False, "")
    lp = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if lp > 0.0 and pre_close > 0.0 and eff_zt > 0.0 and dt_floor > 0.0:
        if lp < dt_floor - 0.02 or lp > eff_zt + 0.02:
            return (True, "价格越界毛刺(last={0:.2f}不在[{1:.2f},{2:.2f}])".format(lp, dt_floor, eff_zt))
    if ("bidPrice" in tk) and ("askPrice" in tk) and ("volume" in tk):
        b1 = _first_pos(tk.get("bidPrice"), 0.0)
        a1 = _first_pos(tk.get("askPrice"), 0.0)
        vol = _safe_nonneg_float(tk.get("volume"), 0.0)
        if b1 <= 0.0 and a1 <= 0.0 and vol <= 0.0:
            return (True, "零盘口零成交(停牌/临停/脏快照)")
    return (False, "")


def _check_sell_single(ContextInfo, hhmmss):
    if not SELL_CODE:
        return
    slot = _get_sell_slot(SELL_CODE, is_basket=False)
    if slot["sell_done"]:
        return

    if not DRY_RUN:
        tot_pos, _, pos_ok = _get_pos_volumes_safe(SELL_CODE)
        if not pos_ok:
            return
        if tot_pos > 0:
            _sync_sell_slot_pos_and_base(slot, SELL_CODE, tot_pos)
        elif tot_pos <= 0:
            if slot["saw_pos"] or slot["pre_tp_sent"] or slot["sell_active"]:
                if _confirm_zero_pos(ContextInfo, slot, SELL_CODE, "单票卖出守卫持仓归零:"):
                    _check_sell_slippage_once(slot, SELL_CODE)
                return
            if not _is_account_online(ContextInfo):
                return

    ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
    tk = _get_fresh_tick_or_none(ticks, SELL_CODE)
    if not tk:
        return
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    high_px = _safe_pos_float(tk.get("high"), 0.0)
    open_px = _safe_pos_float(tk.get("open"), 0.0)
    if last_px <= 0.0 and open_px <= 0.0:
        return

    cfg_pc, cfg_zt = _check_runtime_ex_div_rescale(slot, SELL_CODE, tk)
    pre_close = cfg_pc if cfg_pc > 0.0 else _safe_pos_float(tk.get("lastClose"), 0.0)
    eff_zt = _resolve_eff_zt_cap(SELL_CODE, cfg_zt, tk) if (cfg_zt > 0.0 or pre_close > 0.0) else 0.0
    if eff_zt <= 0.0 and pre_close > 0.0:
        eff_zt = _calc_zt_px(SELL_CODE, pre_close)
    dt_floor = _resolve_eff_dt_floor(SELL_CODE, pre_close, tk)
    is_dirty, dirty_rsn = _is_dirty_or_halted_tick(tk, pre_close, eff_zt, dt_floor, hhmmss)
    if is_dirty:
        if not slot.get("dirty_tick_warned"):
            slot["dirty_tick_warned"] = True
            _log("WARN [DIRTY_TICK_FILTER] {0} 拦截异常行情帧防误卖: {1}".format(SELL_CODE, dirty_rsn))
        return
    eff_high = high_px if hhmmss >= 93000 else 0.0
    if eff_zt > 0.0 and eff_high > eff_zt + 0.02:
        eff_high = eff_zt
    slot["intraday_high"] = max(slot["intraday_high"], eff_high, last_px, open_px)
    _backfill_intraday_sell_state_on_restart(ContextInfo, slot, SELL_CODE, pre_close, eff_zt, hhmmss)

    if (not DRY_RUN) and (not slot["sell_active"]):
        if not _adopt_live_sell_slot(slot, SELL_CODE, "重启恢复在途卖单", log_adopted=True):
            return

    _check_pre_tp_health(ContextInfo, slot, SELL_CODE, hhmmss)

    if slot["sell_active"]:
        _maintain_active_sell_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, hhmmss, pre_close, eff_zt)
        return

    is_zt = _is_sealed_zt(tk, eff_zt)
    ready_hms = _open_sell_ready_hhmmss()
    open_lvl = str(SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
    live_open_lvl = "bid2" if open_lvl == "prebury" else open_lvl

    # [卖点 1] 09:25 早盘低开破位斩仓 (9999为全天清仓兜底哨兵; V25.4支持3s起手+bid1上行拐头卖)
    ref_cut_px = open_px if open_px > 0.0 else (last_px if (SELL_0925_CUT_BELOW >= 9000.0 and hhmmss >= 92530) else 0.0)
    if SELL_0925_CUT_BELOW > 0.0 and ref_cut_px > 0.0 and ref_cut_px <= SELL_0925_CUT_BELOW and (hhmmss <= 93500 or SELL_0925_CUT_BELOW >= 9000.0):
        _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms)
        if hhmmss < ready_hms:
            if not slot.get("sell_open_wait_logged"):
                slot["sell_open_wait_logged"] = True
                _log("[V25.4开盘防砸盘] {0} 命中早盘斩仓/让位, 延后至 {1:06d} 按 {2} 观察/首发".format(SELL_CODE, ready_hms, open_lvl))
            return
        up_ok, up_note = _eval_open_sell_uptrend_gate(slot, SELL_CODE, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl)
        if not up_ok:
            return
        up_sfx = ("|" + up_note) if up_note else ""
        if open_lvl == "prebury" and hhmmss < 93000:
            pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt)
            cut_reason = (
                "让位清仓(预埋防笼子) open={0:.2f} limit={1:.2f}".format(ref_cut_px, pre_px)
                if SELL_0925_CUT_BELOW >= 9000.0
                else "早盘破位斩仓(预埋) open={0:.2f}<={1:.2f}".format(ref_cut_px, SELL_0925_CUT_BELOW)
            )
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, cut_reason, pre_px, pre_close, init_level="prebury", is_urgent=True, eff_zt=eff_zt)
        else:
            cut_reason = (
                "让位清仓({0}{1}) open={2:.2f}".format(live_open_lvl, up_sfx, ref_cut_px)
                if SELL_0925_CUT_BELOW >= 9000.0
                else "早盘破位斩仓({0}{1}) open={2:.2f}<={3:.2f}".format(live_open_lvl, up_sfx, ref_cut_px, SELL_0925_CUT_BELOW)
            )
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, cut_reason, None, pre_close, init_level=live_open_lvl, is_urgent=True, eff_zt=eff_zt)
        return

    # [卖点 2] 09:25 早盘极高开非一字直接止盈 (V25.4按档位延迟/上行拐头首发)
    is_open_zt = (eff_zt > 0.0) and (open_px >= eff_zt - 0.005)
    if SELL_0925_TP_ABOVE > 0.0 and open_px >= SELL_0925_TP_ABOVE and (not is_open_zt) and hhmmss <= 93500:
        _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms)
        if hhmmss < ready_hms:
            if not slot.get("sell_open_wait_logged"):
                slot["sell_open_wait_logged"] = True
                _log("[V25.4开盘防砸盘] {0} 命中早盘极高开止盈, 延后至 {1:06d} 按 {2} 观察/首发".format(SELL_CODE, ready_hms, open_lvl))
            return
        up_ok2, up_note2 = _eval_open_sell_uptrend_gate(slot, SELL_CODE, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl)
        if not up_ok2:
            return
        up_sfx2 = ("|" + up_note2) if up_note2 else ""
        use_lvl = "prebury" if (open_lvl == "prebury" and hhmmss < 93000) else live_open_lvl
        pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt) if use_lvl == "prebury" else None
        _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                 "早盘极高开直接止盈({0}{1}) open={2:.2f}>={3:.2f}".format(use_lvl, up_sfx2, open_px, SELL_0925_TP_ABOVE),
                                 pre_px, pre_close, init_level=use_lvl, is_urgent=True, eff_zt=eff_zt)
        return

    # [卖点 3] 盘前预挂固定限价止盈单 + 越过止盈线按阶梯兑现
    if SELL_PRE_LIMIT_TP_PX > 0.0 and hhmmss >= 92530 and hhmmss < 145950:
        ref_p = last_px if last_px > 0.0 else open_px
        if ((not slot["pre_tp_sent"]) or slot["pre_tp_canceled"]) and ((ref_p > 0.0 and ref_p >= SELL_PRE_LIMIT_TP_PX) or slot.get("uptrend_holding")):
            if ((not is_zt) or (SELL_STRATEGY == "s_duli_kayidong")) and (not _is_sealed_dt(tk, dt_floor)):
                _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms)
                if hhmmss < ready_hms:
                    if not slot.get("sell_open_wait_logged"):
                        slot["sell_open_wait_logged"] = True
                        _log("[V25.4开盘防砸盘] {0} 高开越过止盈线, 延后至 {1:06d} 按 {2} 观察/首发".format(SELL_CODE, ready_hms, open_lvl))
                    return
                if hhmmss < 93500:
                    up_ok3, up_note3 = _eval_open_sell_uptrend_gate(slot, SELL_CODE, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl)
                    if not up_ok3:
                        return
                else:
                    slot["uptrend_holding"] = False
                    up_note3 = ""
                up_sfx3 = ("|" + up_note3) if up_note3 else ""
                use_lvl = ("prebury" if (open_lvl == "prebury" and hhmmss < 93000) else live_open_lvl) if hhmmss < 93500 else "bid1"
                pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt) if use_lvl == "prebury" else None
                tp_cmp = ">=" if (ref_p >= SELL_PRE_LIMIT_TP_PX) else "/"
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "越过止盈线立即兑现({0}{1}) ref={2:.2f}{3}TP={4:.2f}".format(use_lvl, up_sfx3, ref_p, tp_cmp, SELL_PRE_LIMIT_TP_PX),
                                         pre_px, pre_close, init_level=use_lvl, is_urgent=(hhmmss < 93500), eff_zt=eff_zt)
                return
            elif slot.get("uptrend_holding"):
                slot["uptrend_holding"] = False
                _log("[V25.4止盈续持释放] {0} {1:06d} 触发封涨停/封跌停跳过, 清除上行续持锁".format(SELL_CODE, hhmmss))
        elif (not slot["pre_tp_sent"]) and hhmmss < 145000:
            tp_px = _round2(SELL_PRE_LIMIT_TP_PX)
            zt_ok = (eff_zt <= 0.0) or (tp_px <= _round2(eff_zt))
            if not zt_ok:
                if not slot["pre_tp_zt_warned"]:
                    slot["pre_tp_zt_warned"] = True
                    _log("WARN 预挂止盈价 {0:.2f} 高于今日涨停价 {1:.2f}, 无法挂单".format(tp_px, eff_zt))
            else:
                has_tp_act, ok_tp_act = _has_order_with_statuses_safe(SELL_CODE, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES) if (not DRY_RUN) else (False, True)
                if (not DRY_RUN) and (not ok_tp_act):
                    return
                if has_tp_act:
                    slot["pre_tp_sent"] = True
                    slot["pre_tp_sent_ts"] = _trading_now_sec()
                else:
                    tot_tp, can_sell, pos_ok = _get_pos_volumes_safe(SELL_CODE)
                    if (not DRY_RUN) and (not pos_ok):
                        return
                    eff_tp_shares = can_sell
                    tp_msg = "预挂守株待兔止盈单 target={0:.2f}".format(tp_px)
                    if DRY_RUN:
                        eff_tp_shares, is_sim = _dry_sell_shares(SELL_CODE, tot_tp, can_sell)
                        if is_sim:
                            tp_msg = "{0} (DRY_RUN零持仓模拟{1}股)".format(tp_msg, eff_tp_shares)
                    tp_err_cnt = int(slot.get("pre_tp_send_err_cnt", 0))
                    tp_backoff = (tp_err_cnt > 0) and (
                        (hhmmss < 93000) or (_elapsed_sec_safe(slot, "pre_tp_last_err_ts", _trading_now_sec()) < 2)
                    )
                    if eff_tp_shares <= 0:
                        if (not DRY_RUN) and tot_tp <= 0 and (not _is_account_online(ContextInfo)):
                            return
                        if not slot["pre_tp_t1_warned"]:
                            slot["pre_tp_t1_warned"] = True
                            _log("SKIP 预挂止盈 {0}: 可卖股数为0(T+1冻结)".format(SELL_CODE))
                    elif tp_err_cnt < 5 and (not tp_backoff):
                        if _send_order(ContextInfo, False, SELL_CODE, tp_px, eff_tp_shares, tp_msg, tag=TP_TAG):
                            slot["pre_tp_sent"] = True
                            slot["pre_tp_sent_ts"] = _trading_now_sec()
                        else:
                            slot["pre_tp_send_err_cnt"] = max(1, tp_err_cnt) if hhmmss < 93000 else (tp_err_cnt + 1)
                            slot["pre_tp_last_err_ts"] = _trading_now_sec()

    if hhmmss < 93000 or last_px <= 0.0:
        return

    # [卖点 3b] V25.3 场景C: BREAKOUT 盘中条件联动卖老仓
    if _check_linked_bo_trigger(ContextInfo, slot, SELL_CODE, tk, dt_floor, pre_close, eff_zt, hhmmss):
        return

    vwap_now = _calc_vwap(tk, SELL_CODE, pre_close)
    is_dt_locked = _is_sealed_dt(tk, dt_floor)
    bar_hhmm = _completed_5m_bar_hhmm(hhmmss)
    is_new_5m_bar = False
    if bar_hhmm > 0 and bar_hhmm > int(slot.get("bar5m_last_hhmm", 0)):
        slot["bar5m_last_hhmm"] = bar_hhmm
        is_new_5m_bar = True
        if slot.get("bar5m_was_sealed") and (not is_zt):
            slot["bar5m_reopen_cnt"] = int(slot.get("bar5m_reopen_cnt", 0)) + 1
        slot["bar5m_was_sealed"] = bool(is_zt)
        if (not is_zt) and vwap_now > 0.0 and last_px < vwap_now - 1e-6:
            slot["bar5m_vwap_streak"] = int(slot.get("bar5m_vwap_streak", 0)) + 1
        else:
            slot["bar5m_vwap_streak"] = 0

    # [卖点 4] 10:30:00-10:35:00 首帧单次快照判定 VWAP 并记录 zt_at_1030
    if 103000 <= hhmmss <= 103500 and (not slot["vwap_checked_1030"]):
        vwap = _calc_vwap(tk, SELL_CODE, pre_close) if (SELL_1030_VWAP_CUT and (not is_zt)) else 0.0
        if SELL_1030_VWAP_CUT and (not is_zt) and vwap <= 0.0 and hhmmss < 103455:
            return
        slot["vwap_checked_1030"] = True
        slot["zt_at_1030"] = bool(is_zt)
        if SELL_1030_VWAP_CUT and (not is_zt):
            if vwap > 0.0 and last_px < vwap - 1e-6:
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "一进二10:30单次快照破均线弱斩 last={0:.2f}<vwap={1:.2f}".format(last_px, vwap),
                                         None, pre_close, init_level="bid1", eff_zt=eff_zt)
                return
            _log("一进二10:30快照通过(last={0:.2f}, vwap={1:.2f}, zt_at_1030={2}), 持有至收盘".format(
                last_px, vwap, slot["zt_at_1030"]))

    # [卖点 5] 14:30 后炸板抢跑严格校验 zt_at_1030 == True
    if SELL_1430_ZHA_BAN_RUN and eff_zt > 0.0 and hhmmss >= 143000 and hhmmss < 145958 and (not is_zt):
        if slot["vwap_checked_1030"]:
            zhaban_ok = slot["zt_at_1030"]
        else:
            zhaban_ok = (not SELL_1430_REQUIRE_1030_ZT) and (high_px >= eff_zt - 0.005)
        if zhaban_ok:
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                     "一进二14:30炸板抢跑(10:30曾封板) high={0:.2f} last={1:.2f}".format(high_px, last_px),
                                     None, pre_close, init_level="bid1", eff_zt=eff_zt)
            return

    # [卖点 5b] V23.2 三进四专属: >=10:00 二次炸板且跌破分时均价线实时卖出
    if SELL_STRATEGY == "s_3to4" and SELL_V232_3TO4_ENABLED:
        if (not is_zt) and (not is_dt_locked) and SELL_3TO4_REOPEN_START_HHMM > 0:
            if hhmmss >= SELL_3TO4_REOPEN_START_HHMM * 100 and hhmmss < 145958:
                if int(slot.get("bar5m_reopen_cnt", 0)) >= SELL_3TO4_REOPEN_CNT_MIN and vwap_now > 0.0 and last_px < vwap_now - 1e-6:
                    _trigger_sell_chase_slot(
                        ContextInfo, slot, SELL_CODE, tk, dt_floor,
                        "V23.2三进四二次炸板破均价卖出 reopen={0} last={1:.2f}<vwap={2:.2f}".format(
                            slot["bar5m_reopen_cnt"], last_px, vwap_now),
                        None, pre_close, init_level="bid1", eff_zt=eff_zt,
                    )
                    return

    # [卖点 5c] V23.2 20cm专属: >=13:15 相对昨收峰值>=+8.0%回撤>=3.5pp且破分时均价锁盈 (D2限价止盈优先)
    is_v232_20cm_match = (
        (SELL_STRATEGY in ("s_20cm", "s_20cm_deepopen") and SELL_V232_20CM_ENABLED)
        or (SELL_STRATEGY == "s_duli_20cm" and SELL_V232_20CM_ENABLED and SELL_V232_DULI_20CM_ENABLED)
    )
    if is_v232_20cm_match:
        if pre_close > 0.0 and SELL_20CM_TRAIL_START_HHMM > 0 and hhmmss >= SELL_20CM_TRAIL_START_HHMM * 100 and hhmmss < 145958:
            if (not is_zt) and (not is_dt_locked):
                day_pk_pct = (slot["intraday_high"] / pre_close - 1.0) * 100.0
                cur_pct_20 = (last_px / pre_close - 1.0) * 100.0
                dd_pp = day_pk_pct - cur_pct_20
                if day_pk_pct >= SELL_20CM_TRAIL_ARM_PCT - 1e-6 and (not slot.get("trail20_armed")):
                    slot["trail20_armed"] = True
                    _log("V23.2_20cm午后锁盈开关激活! {0} 日内峰值=+{1:.2f}%>={2:.1f}%".format(
                        SELL_CODE, day_pk_pct, SELL_20CM_TRAIL_ARM_PCT))
                if day_pk_pct >= SELL_20CM_TRAIL_ARM_PCT - 1e-6 and dd_pp >= SELL_20CM_TRAIL_DD_PP - 1e-6:
                    if vwap_now > 0.0 and last_px < vwap_now - 1e-6:
                        _trigger_sell_chase_slot(
                            ContextInfo, slot, SELL_CODE, tk, dt_floor,
                            "V23.2_20cm午后回撤锁盈 peak=+{0:.2f}% cur={1:+.2f}% dd={2:.2f}pp last={3:.2f}<vwap={4:.2f}".format(
                                day_pk_pct, cur_pct_20, dd_pp, last_px, vwap_now),
                            None, pre_close, init_level="bid1", eff_zt=eff_zt,
                        )
                        return

    # [卖点 5d] V23.2 二进三专属: D3未涨停>=10:30连破4根5m均价 + 全体>=13:30连破3根5m均价且<=-2%
    if SELL_STRATEGY == "s_2to3" and SELL_V232_2TO3_ENABLED:
        if slot.get("bar5m_pending_1130_sell") and hhmmss >= 130000 and (not is_zt) and (not is_dt_locked):
            slot["bar5m_pending_1130_sell"] = False
            _trigger_sell_chase_slot(
                ContextInfo, slot, SELL_CODE, tk, dt_floor,
                "V23.2二进三11:30连破均价{0}根5m午盘开盘补卖 last={1:.2f}".format(
                    slot.get("bar5m_vwap_streak", 0), last_px),
                None, pre_close, init_level="bid1", eff_zt=eff_zt,
            )
            return
        if is_new_5m_bar and (not is_zt) and (not is_dt_locked):
            if (not SELL_2TO3_BUY_DAY_SEALED) and SELL_2TO3_HOLD_DAY == 1 and SELL_2TO3_UNSEAL_HHMM > 0:
                if bar_hhmm >= SELL_2TO3_UNSEAL_HHMM and int(slot.get("bar5m_vwap_streak", 0)) >= SELL_2TO3_UNSEAL_BARS:
                    _trigger_sell_chase_slot(
                        ContextInfo, slot, SELL_CODE, tk, dt_floor,
                        "V23.2二进三未涨停10:30连破均价{0}根5m卖出 last={1:.2f}<vwap={2:.2f}".format(
                            slot["bar5m_vwap_streak"], last_px, vwap_now),
                        None, pre_close, init_level="bid1", eff_zt=eff_zt,
                    )
                    return
            if pre_close > 0.0 and SELL_2TO3_PM_HHMM > 0 and bar_hhmm >= SELL_2TO3_PM_HHMM:
                cur_pct_23 = (last_px / pre_close - 1.0) * 100.0
                if int(slot.get("bar5m_vwap_streak", 0)) >= SELL_2TO3_PM_BARS and cur_pct_23 <= SELL_2TO3_PM_MAX_PCT + 1e-6:
                    _trigger_sell_chase_slot(
                        ContextInfo, slot, SELL_CODE, tk, dt_floor,
                        "V23.2二进三午后走弱连破均价{0}根且涨幅{1:.2f}%<={2:.1f}%卖出".format(
                            slot["bar5m_vwap_streak"], cur_pct_23, SELL_2TO3_PM_MAX_PCT),
                        None, pre_close, init_level="bid1", eff_zt=eff_zt,
                    )
                    return

    # [卖点 6] 仅二进三/三进四/四进五启用 13:45 护利线监控 (V23.2仅收紧三进四至+6.5%/+8.0%)
    if SELL_GUARD_START_HHMM > 0 and pre_close > 0.0:
        if SELL_STRATEGY in ("s_2to3", "s_3to4", "s_4to5"):
            eff_floor_pct = SELL_GUARD_FLOOR_PCT
            if SELL_STRATEGY == "s_3to4" and SELL_V232_3TO4_ENABLED:
                eff_floor_pct = max(eff_floor_pct, 8.0) if SELL_3TO4_RISK7_CNT >= 1 else max(eff_floor_pct, 6.5)
            act_px = _round2(pre_close * (1.0 + SELL_GUARD_ACTIVATE_PCT / 100.0))
            flr_px = _round2(pre_close * (1.0 + eff_floor_pct / 100.0))
            if slot["intraday_high"] >= act_px and (not slot["guard_armed"]):
                slot["guard_armed"] = True
                _log("护利开关已激活! {0} 日内最高={1:.2f}>={2:.2f}, 护利线={3:.2f}".format(
                    SELL_CODE, slot["intraday_high"], act_px, flr_px))
            if slot["guard_armed"] and hhmmss >= SELL_GUARD_START_HHMM * 100 and hhmmss < 145958:
                if (last_px <= flr_px) and (not is_zt):
                    _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                             "护利线止盈触发 last={0:.2f}<={1:.2f}".format(last_px, flr_px),
                                             None, pre_close, init_level="bid1", eff_zt=eff_zt)
                    return
        elif not slot["guard_ignored_logged"]:
            slot["guard_ignored_logged"] = True
            _log("策略 {0} 不适用13:45护利规则, 已自动屏蔽默认 SELL_GUARD_START_HHMM={1}".format(
                SELL_STRATEGY, SELL_GUARD_START_HHMM))

    # [卖点 6b] 独立四板 13:45 未封涨停自动清仓 (须 eff_zt>0 防误杀涨停; 封板续骑至首次断板; 13:45后开板即卖)
    if SELL_1455_MODE == "CLOSE_1345_NOT_ZT" and hhmmss >= 134500 and hhmmss < 145958 and eff_zt > 0.0 and (not is_zt):
        _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                 "13:45未封涨停自动清仓 last={0:.2f}".format(last_px), None, pre_close, init_level="bid1", eff_zt=eff_zt)
        return

    # [卖点 6c] 独立卡异动 T+2 强制尾盘清仓 (不豁免涨停; 封死跌停暂缓不刷废单, 开板立即卖出)
    if SELL_1455_MODE == "CLOSE_FORCE" and hhmmss >= 145500 and hhmmss < 145958:
        if is_dt_locked:
            _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, SELL_CODE, hhmmss)
            if not slot.get("dt_defer_logged"):
                slot["dt_defer_logged"] = True
                _log("14:55 CLOSE_FORCE 遇封死跌停暂缓发单(DtDefer顺延至次日09:25清仓, 盘中开板立即卖出): {0}".format(SELL_CODE))
        else:
            _trigger_sell_chase_slot(
                ContextInfo, slot, SELL_CODE, tk, dt_floor,
                "14:55强制尾盘清仓(CLOSE_FORCE) last={0:.2f}".format(last_px),
                None, pre_close, init_level="bid1", eff_zt=eff_zt,
            )
            return

    # [卖点 6d] Phase 3: 14:54 尾盘独立四板联动清停泊仓 (FORCE_1454_SWAP, 急卖 bid2+6s/12s, 封跌停不卖防双仓)
    if SELL_1455_MODE == "FORCE_1454_SWAP" and 145445 <= hhmmss < 145958:
        if is_dt_locked:
            if not slot.get("dt_defer_logged"):
                slot["dt_defer_logged"] = True
                _log("14:54 FORCE_1454_SWAP 遇封死跌停放弃卖单(阻止尾盘换仓): {0}".format(SELL_CODE))
        else:
            lvl_1454 = SELL_OPEN_INIT_LEVEL if SELL_OPEN_INIT_LEVEL in ("bid1", "bid2", "bid3", "bid5", "cage_floor") else "bid2"
            _trigger_sell_chase_slot(
                ContextInfo, slot, SELL_CODE, tk, dt_floor,
                "14:54尾盘四板联动换仓(FORCE_1454_SWAP) last={0:.2f}".format(last_px),
                None, pre_close, init_level=lvl_1454, is_urgent=True, eff_zt=eff_zt,
            )
            return

    # [卖点 7] 14:55-14:56:35 持续盯盘真阳免死/超跌-1.5%, 14:56:40 后才最终锁仓留仓
    if SELL_1455_MODE not in ("NONE", "CLOSE_1345_NOT_ZT", "CLOSE_FORCE", "FORCE_1454_SWAP") and hhmmss >= 145500 and hhmmss < 145958 and eff_zt > 0.0 and (not is_zt):
        if SELL_1455_MODE == "CLOSE_NOT_ZT":
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                     "14:55未封涨停尾盘清仓 last={0:.2f}".format(last_px), None, pre_close, init_level="bid1", eff_zt=eff_zt)
        elif SELL_1455_MODE == "KEEP_TRUE_YANG":
            if SELL_STRATEGY == "s_3to4" and SELL_V232_3TO4_ENABLED and SELL_3TO4_RISK7_CNT >= 1:
                _trigger_sell_chase_slot(
                    ContextInfo, slot, SELL_CODE, tk, dt_floor,
                    "V23.2三进四风险日(risk7={0}>=1)剥离首阴豁免尾盘清仓 last={1:.2f}".format(
                        SELL_3TO4_RISK7_CNT, last_px),
                    None, pre_close, init_level="bid1", eff_zt=eff_zt,
                )
            else:
                _eval_1455_tail_exempt_or_sell(
                    ContextInfo, slot, SELL_CODE, tk, dt_floor, pre_close, hhmmss,
                    _check_true_yang_exempt(SELL_STRATEGY, open_px, last_px, pre_close),
                    "尾盘断板破坏真阳免死清仓 open={0:.2f} last={1:.2f}".format(open_px, last_px),
                    "14:55暂满足真阳免死, 持续盯盘至14:56:35防尾盘跳水: {0}".format(SELL_CODE),
                    "14:56:40仍满足真阳免死, 最终锁定留仓! {0} open={1:.2f} last={2:.2f}".format(SELL_CODE, open_px, last_px),
                    eff_zt=eff_zt,
                )
        elif SELL_1455_MODE == "DROP_1_5":
            drop_line = _round2(pre_close * 0.985) if pre_close > 0.0 else 0.0
            _eval_1455_tail_exempt_or_sell(
                ContextInfo, slot, SELL_CODE, tk, dt_floor, pre_close, hhmmss,
                not (pre_close > 0.0 and last_px <= drop_line),
                "尾盘超跌较前收跌超1.5%去弱清仓 last={0:.2f}<={1:.2f}".format(last_px, drop_line),
                "14:55超跌暂未跌超1.5%, 持续盯盘至14:56:35防尾盘跳水: {0}".format(SELL_CODE),
                "14:56:40超跌跌幅仍未超1.5%, 最终锁定留仓博弈次日止盈! {0}".format(SELL_CODE),
                eff_zt=eff_zt,
            )

    _emit_sell_guard_heartbeat(slot, SELL_CODE, last_px, pre_close, vwap_now, is_zt, hhmmss)


def _eval_1455_tail_exempt_or_sell(ContextInfo, slot, stock_code, tk, dt_floor, pre_close, hhmmss,
                                   is_exempt, fail_reason, watch_msg, lock_msg, eff_zt=0.0):
    if not is_exempt:
        _trigger_sell_chase_slot(ContextInfo, slot, stock_code, tk, dt_floor, fail_reason, None, pre_close, init_level="bid1", is_urgent=False, eff_zt=eff_zt)
    elif hhmmss < 145640:
        if not slot["tail_watching_logged"]:
            slot["tail_watching_logged"] = True
            _log(watch_msg)
    else:
        slot["sell_active"] = True
        slot["sell_done"] = True
        slot["sell_attempts"] = 99
        _log(lock_msg)


def _check_sell_basket(ContextInfo, hhmmss):
    """P0.6: 反攻多股篮子卖出 (OPEN_CLEAR 冲突09:25全清让路 | CLOSE_CLEAR 第5天14:55尾盘全清)"""
    if not SELL_BASKET:
        return
    codes = _dedup_nonempty_codes(SELL_BASKET, exclude_code=SELL_CODE)
    if not codes:
        return
    if SELL_BASKET_MODE == "CLOSE_CLEAR" and (hhmmss < 145500 or hhmmss >= 145958):
        return

    ticks = _get_ticks_safe(ContextInfo, codes)
    bo_linked_basket = (
        SELL_BASKET_MODE == "OPEN_CLEAR"
        and BUY_MODE == "BREAKOUT"
        and bool(BUY_CODE)
        and _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0
        and hhmmss >= 93000
    )
    shared_bo_tk = None
    if bo_linked_basket:
        _btks_b = _get_ticks_safe(ContextInfo, [BUY_CODE])
        shared_bo_tk = _get_fresh_tick_or_none(_btks_b, BUY_CODE)
    for code in codes:
        slot = _get_sell_slot(code, is_basket=True)
        if slot["sell_done"]:
            continue
        if not DRY_RUN:
            tot_pos, _, pos_ok = _get_pos_volumes_safe(code)
            if not pos_ok:
                continue
            if tot_pos > 0:
                _sync_sell_slot_pos_and_base(slot, code, tot_pos)
            elif tot_pos <= 0:
                if _confirm_zero_pos(ContextInfo, slot, code, "篮子卖出持仓归零:"):
                    _check_sell_slippage_once(slot, code)
                continue

        tk = _get_fresh_tick_or_none(ticks, code)
        if not tk:
            continue
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        open_px = _safe_pos_float(tk.get("open"), 0.0)
        if last_px <= 0.0 and open_px <= 0.0:
            continue

        ref = SELL_BASKET_REF.get(code) if isinstance(SELL_BASKET_REF, dict) else {}
        if not isinstance(ref, dict):
            ref = {}
        pre_close = _safe_pos_float(ref.get("pre_close"), 0.0) or _safe_pos_float(tk.get("lastClose"), 0.0)
        ref_zt = _safe_pos_float(ref.get("zt"), 0.0)
        eff_zt = _resolve_eff_zt_cap(code, ref_zt, tk) if (ref_zt > 0.0 or pre_close > 0.0) else 0.0
        if eff_zt <= 0.0 and pre_close > 0.0:
            eff_zt = _calc_zt_px(code, pre_close)
        dt_floor = _resolve_eff_dt_floor(code, pre_close, tk)
        is_dirty_b, _dirty_rsn_b = _is_dirty_or_halted_tick(tk, pre_close, eff_zt, dt_floor, hhmmss)
        if is_dirty_b:
            continue

        if (not DRY_RUN) and (not slot["sell_active"]):
            if not _adopt_live_sell_slot(slot, code, "重启恢复篮子在途卖单"):
                continue

        if slot["sell_active"]:
            _maintain_active_sell_slot(ContextInfo, slot, code, tk, dt_floor, hhmmss, pre_close, eff_zt)
            continue

        if SELL_BASKET_MODE == "OPEN_CLEAR":
            if BUY_MODE == "BREAKOUT" and _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0:
                _check_linked_bo_trigger(ContextInfo, slot, code, tk, dt_floor, pre_close, eff_zt, hhmmss, pre_btk=shared_bo_tk)
                continue
            ready_hms_b = _open_sell_ready_hhmmss()
            open_lvl_b = str(SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
            open_px_b = _safe_pos_float(tk.get("open"), last_px)
            _record_open_sell_baseline_bid1(slot, tk, open_px_b, hhmmss, ready_hms_b)
            if hhmmss < ready_hms_b:
                if not slot.get("sell_open_wait_logged"):
                    slot["sell_open_wait_logged"] = True
                    _log("[V25.4开盘防砸盘] 篮子 {0} 延后至 {1:06d} 按 {2} 观察/首发".format(code, ready_hms_b, open_lvl_b))
                continue
            up_ok_b, up_note_b = _eval_open_sell_uptrend_gate(slot, code, tk, open_px_b, dt_floor, eff_zt, hhmmss, open_lvl_b)
            if not up_ok_b:
                continue
            up_sfx_b = ("|" + up_note_b) if up_note_b else ""
            use_lvl_b = "prebury" if (open_lvl_b == "prebury" and hhmmss < 93000) else ("bid2" if open_lvl_b == "prebury" else open_lvl_b)
            pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt) if use_lvl_b == "prebury" else None
            _trigger_sell_chase_slot(ContextInfo, slot, code, tk, dt_floor,
                                     "反攻冲突一键全清让路({0}{1}) {2}".format(use_lvl_b, up_sfx_b, code), pre_px, pre_close,
                                     init_level=use_lvl_b, is_urgent=True, eff_zt=eff_zt)
        elif SELL_BASKET_MODE == "CLOSE_CLEAR" and 145500 <= hhmmss < 145958:
            if last_px <= 0.0:
                continue
            _trigger_sell_chase_slot(ContextInfo, slot, code, tk, dt_floor,
                                     "反攻第5日14:55尾盘全清 {0}".format(code), None, pre_close,
                                     init_level="bid1", is_urgent=False, eff_zt=eff_zt)

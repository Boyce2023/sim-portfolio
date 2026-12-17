# -*- coding: utf-8 -*-
"""
MODULE 05: 买入引擎 (09:26+1.5%预埋/双保险A&B/BREAKOUT 3秒补追/单票与反攻篮子边卖边买/超时撤单)
依赖: 01_config_and_state, 01b_v25_autojson, 02_broker_and_clock, 03_ledger_and_reconcile, 04_sell_guard
"""
# === MODULE_HEADER_END ===

from datetime import datetime

def _record_buy_send_err(slot, stock_code):
    slot["send_err_cnt"] += 1
    slot["last_err_ts"] = _trading_now_sec()
    if slot["send_err_cnt"] >= 5:
        _finalize_buy_slot_stop(slot, "done", stock_code=stock_code)
        slot["retry_exhausted"] = True
        _log("ERR 买单连续5次发单异常/失败, 停止重试防刷屏: {0}".format(stock_code))


def _should_stop_chase_on_zero_shares(stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap):
    if fixed_shares > 0:
        theo_sh, _ = _calc_buy_shares(stock_code, max(cash_budget, 1e12), lim_px, 1.0, max_cash_cap, fixed_shares)
        return theo_sh <= 0
    theo_avail = _safe_pos_float(theoretical_cap, 0.0)
    if theo_avail > 0.0:
        theo_sh, _ = _calc_buy_shares(stock_code, theo_avail, lim_px, 1.0, max_cash_cap, 0)
        return theo_sh <= 0
    return False


def _cap_rolling_fixed_shares(stock_code, max_aff_sh, rem_fixed):
    """边卖边买按固定股数滚动分批买入时, 科创板防止尾单落入<200股无法买入死区"""
    if rem_fixed <= 0 or max_aff_sh <= 0:
        return 0
    if _is_star_market(stock_code) and rem_fixed < 200:
        return 0
    if max_aff_sh >= rem_fixed:
        return rem_fixed
    if _is_star_market(stock_code) and (rem_fixed - max_aff_sh) < 200:
        adj = max_aff_sh - 200
        return adj if adj >= 200 else 0
    return max_aff_sh


def _wait_buy_retry_thaw(slot, cur_avail, threshold_cash, now_tsec):
    if cur_avail < threshold_cash:
        if int(slot.get("retry_thaw_ts", 0)) == 0:
            slot["retry_thaw_ts"] = now_tsec
            return True
        if _elapsed_sec_safe(slot, "retry_thaw_ts", now_tsec) < 15:
            return True
    slot["retry_thaw_need"] = 0.0
    slot["retry_thaw_ts"] = 0
    return False


def _resolve_basket_buy_ref(code):
    ref = BUY_BASKET_REF.get(code) if isinstance(BUY_BASKET_REF, dict) else {}
    if not isinstance(ref, dict):
        ref = {}
    open_ref = _safe_pos_float(ref.get("open"), 0.0)
    zt_px = _safe_pos_float(ref.get("zt"), 0.0)
    if zt_px <= 0.0:
        pc_ref = _safe_pos_float(ref.get("pre_close"), 0.0)
        if pc_ref > 0.0:
            zt_px = _calc_zt_px(code, pc_ref)
    return (open_ref, zt_px)


def _trigger_buy_chase_cancel(ContextInfo, slot, stock_code, now_tsec, log_msg):
    _cancel_orders(ContextInfo, stock_code, BUY_TAG)
    slot["chase_used"] = True
    slot["chase_pending"] = True
    slot["chase_ts"] = now_tsec
    slot["chase_cancel_retry"] = 0
    slot["chase_thaw_ts"] = 0
    _log(log_msg)


def _record_buy_order_sent(slot, lim_px, shares, base_c):
    slot["sent"] = True
    slot["sent_ts"] = _trading_now_sec()
    slot["sent_limit_px"] = lim_px
    if (not slot["pre_buried"]) or slot["pre_bury_px"] <= 0.0:
        slot["pre_bury_px"] = lim_px
    slot["committed_cash"] = base_c + _calc_order_commit_cash(shares, lim_px)
    slot["committed_cash_gross"] = base_c + float(shares) * _round2(lim_px)


def _finalize_dry_swap_batch(slot, fully_cleared, add_dry):
    slot["swap_batch_cnt"] = int(slot.get("swap_batch_cnt", 0)) + 1
    slot["dry_swap_spent"] = _safe_nonneg_float(slot.get("dry_swap_spent"), 0.0) + add_dry
    slot["committed_cash"] = 0.0
    slot["committed_cash_gross"] = 0.0
    slot["sent"] = False
    if fully_cleared:
        slot["done"] = True


def _apply_swap_prior_to_slot(slot, p_sh, p_amt, p_cnt):
    slot["swap_filled_shares"] = p_sh
    slot["swap_filled_amt"] = p_amt
    slot["swap_batch_filled_base"] = p_sh
    slot["swap_batch_amt_base"] = p_amt
    slot["swap_batch_cnt"] = max(1, p_cnt, int(slot.get("swap_batch_cnt", 0)))


def _apply_live_buy_rst_meta(slot, rst):
    for k in rst["term_keys"]:
        slot["handled_oids"][k] = True
    if slot["sent_limit_px"] <= 0.0 and rst["live_lim_px"] > 0.0:
        slot["sent_limit_px"] = rst["live_lim_px"]
        slot["pre_bury_px"] = rst["live_lim_px"]
    if slot["pre_bury_shares"] <= 0 and rst["live_orig_sh"] > 0:
        slot["pre_bury_shares"] = rst["live_orig_sh"]
    if slot["pre_bury_budget"] <= 0.0 and rst["live_orig_sh"] > 0 and rst["live_lim_px"] > 0.0:
        slot["pre_bury_budget"] = rst["live_partial_amt"] + rst["live_rem_commit"]
    if rst["has_chase_tag"]:
        slot["chase_used"] = True


def _restore_pre_bury_slot_on_adopt(slot, code, rst, tk=None, is_basket=False):
    """重启接管09:26预埋在途买单时恢复 pre_buried/open_ref_px/max_chase_pct/limit_px, 防止09:30:03双保险B静默失效"""
    if (not BUY_OPEN_PRE_BURY) or rst.get("live_is_chase") or rst.get("has_chase_tag") or slot.get("chase_mode"):
        return
    if (not is_basket) and BUY_MODE != "OPEN_DIRECT":
        return
    if is_basket and BUY_MODE != "BASKET":
        return
    if not rst.get("live_pre_0930"):
        return
    slot["pre_buried"] = True
    if slot["max_chase_pct"] <= 0.0:
        slot["max_chase_pct"] = _safe_nonneg_float(
            BUY_BASKET_MAX_CHASE_PCT if is_basket else BUY_OPEN_MAX_CHASE_PCT, 0.0
        )
    if slot["open_ref_px"] <= 0.0:
        if is_basket:
            open_ref_b, zt_b = _resolve_basket_buy_ref(code)
            if open_ref_b <= 0.0 and isinstance(tk, dict):
                open_ref_b = _safe_pos_float(tk.get("open"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if open_ref_b > 0.0:
                slot["open_ref_px"] = open_ref_b
            if slot["limit_px"] <= 0.0 and zt_b > 0.0:
                slot["limit_px"] = zt_b
        else:
            open_ref_s = _safe_pos_float(BUY_OPEN_REF_PX, 0.0)
            if open_ref_s <= 0.0 and isinstance(tk, dict):
                open_ref_s = _safe_pos_float(tk.get("open"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if open_ref_s > 0.0:
                slot["open_ref_px"] = open_ref_s
            if slot["limit_px"] <= 0.0 and _safe_pos_float(BUY_LIMIT_PX, 0.0) > 0.0:
                slot["limit_px"] = _safe_pos_float(BUY_LIMIT_PX, 0.0)
    if slot["limit_px"] <= 0.0 and isinstance(tk, dict):
        slot["limit_px"] = _resolve_eff_zt_cap(code, 0.0, tk)


def _can_chase_cancel_rem_lot(stock_code, slot):
    """部成55剩余未成股数不足最小买入单位(科创板200股/主板创业板100股)时, 禁止撤单重发避免尾单卡死"""
    rst_ch = _inspect_buy_restart_state(stock_code, BUY_TAG)
    if not rst_ch["ok"]:
        return False
    min_lot = 200 if _is_star_market(stock_code) else 100
    rem_sh = int(rst_ch.get("live_rem_sh", 0))
    if 0 < rem_sh < min_lot:
        slot["chase_used"] = True
        _log("SKIP 撤单补追 {0}: 在途未成余量{1}股不足最小买入单位({2}股), 保留原单防止尾单卡死".format(
            stock_code, rem_sh, min_lot))
        return False
    return True


def _apply_basket_live_chase_from_rst(slot, rst, prior_sh):
    if rst["live_is_chase"]:
        slot["chase_used"] = True
        slot["chase_mode"] = True
        slot["pre_chase_filled"] = prior_sh
        slot["filled_amt_acc"] = 0.0
        slot["chase_rem_budget"] = rst["live_partial_amt"] + rst["live_rem_commit"]


def _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling):
    eff_avail = min(avail, slot["chase_rem_budget"]) if slot["chase_rem_budget"] > 0.0 else avail
    eff_max_c = max(0.0, BUY_MAX_CASH - _slot_batch_base_amt(slot)) if BUY_MAX_CASH > 0.0 else 0.0
    if BUY_MAX_CASH > 0.0 and eff_max_c < 100.0:
        if is_swap_rolling:
            _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
        else:
            slot["done"] = True
        return (True, eff_avail, eff_max_c)
    return (False, eff_avail, eff_max_c)


def _emit_bo_heartbeat_if_due(slot, stock_code, tk, cancel_hhmm, hhmmss):
    """V25.3 BREAKOUT 每60秒纯百分比盯盘心跳(严禁裸价格)"""
    if BUY_MODE != "BREAKOUT" or BUY_TRIGGER_PX <= 0.0 or (not isinstance(tk, dict)):
        return
    if hhmmss < 93000 or hhmmss >= cancel_hhmm * 100:
        return
    if slot.get("sent") or slot.get("done") or slot.get("canceled"):
        return
    now_s = _trading_now_sec()
    last_ts = int(slot.get("bo_hb_last_ts", 0))
    if last_ts > 0 and _elapsed_sec_safe(slot, "bo_hb_last_ts", now_s) < 60:
        return
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    pre_c = _safe_pos_float(tk.get("lastClose"), 0.0)
    if pre_c <= 0.0 and BUY_LIMIT_PX > 0.0:
        pre_c = _round2(BUY_LIMIT_PX / (1.0 + _limit_ratio(stock_code)))
    if last_px <= 0.0 or pre_c <= 0.0:
        return
    slot["bo_hb_last_ts"] = now_s
    cur_pct = (last_px / pre_c - 1.0) * 100.0
    trig_pct = (BUY_TRIGGER_PX / pre_c - 1.0) * 100.0
    gap_pp = trig_pct - cur_pct
    avail_w = _get_avail_cash() / 10000.0
    ch_hm = "{0:02d}:{1:02d}".format(int(cancel_hhmm // 100), int(cancel_hhmm % 100))
    _log("[BREAKOUT盯盘中] {0} 当前涨 {1:+.2f}% / 突破触发 {2:+.2f}% (差 {3:+.2f}pp) | {4}撤单 | 可用现金={5:.2f}万".format(
        stock_code, cur_pct, trig_pct, gap_pp, ch_hm, avail_w))


def _check_buy_slippage_once(slot, stock_code):
    if DRY_RUN or slot.get("slippage_checked") or (not slot.get("done")):
        return
    ref_px = 0.0
    lbl = "开盘参考价"
    if BUY_MODE == "BREAKOUT" and BUY_TRIGGER_PX > 0.0:
        ref_px = BUY_TRIGGER_PX
        lbl = "突破触发价"
    elif _safe_pos_float(slot.get("open_ref_px"), 0.0) > 0.0:
        ref_px = _safe_pos_float(slot.get("open_ref_px"), 0.0)
    elif BUY_OPEN_REF_PX > 0.0:
        ref_px = BUY_OPEN_REF_PX
    if ref_px <= 0.0:
        return
    ok_p, f_sh, f_amt, _tks = _inspect_buy_filled_progress(stock_code, BUY_TAG, slot["pre_bury_px"])
    if ok_p and f_sh > 0 and f_amt > 0.0:
        slot["slippage_checked"] = True
        _check_and_log_fill_slippage(True, stock_code, f_amt / float(f_sh), ref_px, lbl)


def _check_buy_slot_health(ContextInfo, slot, stock_code, hhmmss, cancel_hhmm, tk=None, is_basket=False):
    """买入委托核查57/54重发(保险A) + 09:30:03保险B + BREAKOUT 3秒穿价单次补追; 部成55绝不漏撤"""
    if slot["canceled"] or slot["done"]:
        return
    if hhmmss < 93000 or hhmmss >= cancel_hhmm * 100:
        return

    now_tsec = _trading_now_sec()

    # 保险B/突破补追等待撤单解冻阶段: 原单完全离开活跃态且资金解冻后再补追
    if slot["chase_pending"]:
        if DRY_RUN:
            slot["chase_pending"] = False
            return
        if not _is_account_online(ContextInfo):
            return
        has_live, ord_ok = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        tot_new, _, pos_ok = _get_pos_volumes_safe(stock_code)
        if (not ord_ok) or (not pos_ok):
            return
        if has_live:
            if (_elapsed_sec_safe(slot, "chase_ts", now_tsec) >= 2) and hhmmss < 145700 and slot["chase_cancel_retry"] < 3:
                has_can_cp, ok_can_cp = _has_order_with_statuses_safe(stock_code, BUY_TAG, _CANCELABLE_STATUSES)
                if ok_can_cp and has_can_cp:
                    _cancel_orders(ContextInfo, stock_code, BUY_TAG)
                    slot["chase_cancel_retry"] += 1
                    slot["chase_ts"] = now_tsec
            return
        ok_p, filled_shares, filled_amt, term_keys = _inspect_buy_filled_progress(
            stock_code, BUY_TAG, slot["pre_bury_px"])
        if not ok_p:
            return
        if (len(term_keys) == 0) and (tot_new <= int(slot.get("swap_batch_filled_base", 0))):
            return
        base_sh = int(slot.get("swap_batch_filled_base", 0))
        base_amt = _safe_nonneg_float(slot.get("swap_batch_amt_base"), 0.0)
        batch_filled_sh = max(0, filled_shares - base_sh)
        batch_filled_amt = max(0.0, filled_amt - base_amt)
        batch_tot_new = max(0, tot_new - base_sh)
        if batch_filled_sh == 0 and batch_tot_new > 0:
            batch_filled_sh = batch_tot_new
            batch_filled_amt = float(batch_tot_new) * _safe_pos_float(slot["pre_bury_px"], 0.0)
        elif batch_tot_new > batch_filled_sh:
            batch_filled_amt += float(batch_tot_new - batch_filled_sh) * _safe_pos_float(slot["pre_bury_px"], 0.0)
            batch_filled_sh = batch_tot_new
        if slot["pre_bury_shares"] > 0 and batch_filled_sh >= slot["pre_bury_shares"]:
            slot["filled_amt_acc"] = batch_filled_amt
            slot["pre_chase_filled"] = base_sh + batch_filled_sh
            slot["chase_pending"] = False
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            if slot["done"]:
                _log("撤追期间原买单已全成({0}股), 无需补追: {1}".format(batch_filled_sh, stock_code))
            return
        rem_budget = max(0.0, slot["pre_bury_budget"] - batch_filled_amt) if slot["pre_bury_budget"] > 0.0 else 0.0
        rem_fixed = 0
        if (not is_basket) and BUY_FIXED_SHARES > 0:
            tot_rem_fixed = max(0, int(BUY_FIXED_SHARES) - int(base_sh + batch_filled_sh))
            if slot["pre_bury_shares"] > 0 and slot.get("swap_in_progress"):
                rem_fixed = max(0, min(tot_rem_fixed, int(slot["pre_bury_shares"]) - int(batch_filled_sh)))
            else:
                rem_fixed = tot_rem_fixed
            if rem_fixed <= 0:
                slot["filled_amt_acc"] = batch_filled_amt
                slot["pre_chase_filled"] = base_sh + batch_filled_sh
                slot["chase_pending"] = False
                _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
                return
        elif (is_basket or BUY_FIXED_SHARES == 0) and slot["pre_bury_budget"] > 0.0 and rem_budget <= 0.0:
            slot["filled_amt_acc"] = batch_filled_amt
            slot["pre_chase_filled"] = base_sh + batch_filled_sh
            slot["chase_pending"] = False
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            return

        min_lot = 200 if _is_star_market(stock_code) else 100
        ref_px = _safe_pos_float(slot.get("pre_bury_px"), 0.0) or _safe_pos_float(slot.get("open_ref_px"), 0.0)
        if isinstance(tk, dict):
            ask1_tk = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if ask1_tk > 0.0:
                ref_px = ask1_tk
        need_min_cash = float(min_lot) * ref_px * 1.005 if ref_px > 0.0 else 0.0
        can_theo_lot = (rem_fixed >= min_lot) if ((not is_basket) and BUY_FIXED_SHARES > 0) else (
            (rem_budget <= 0.0) or (rem_budget >= need_min_cash)
        )
        if can_theo_lot and need_min_cash > 0.0:
            target_cash = need_min_cash
            if (not is_basket) and BUY_FIXED_SHARES > 0:
                target_cash = max(need_min_cash, float(rem_fixed) * ref_px * 1.005)
            elif rem_budget > 0.0:
                target_cash = max(need_min_cash, rem_budget * 0.98)
                if is_basket and _G_STATE.get("basket_ref_avail", 0.0) > 0.0:
                    other_c = 0.0
                    for oc, os_slot in _G_STATE.get("buy_basket", {}).items():
                        if oc != stock_code and _is_buy_slot_committed(os_slot):
                            other_c += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
                    exp_b = max(need_min_cash, (_G_STATE["basket_ref_avail"] - other_c) * 0.98)
                    target_cash = min(target_cash, exp_b)
            if _get_avail_cash() < target_cash:
                if slot.get("chase_thaw_ts", 0) == 0:
                    slot["chase_thaw_ts"] = now_tsec
                    return
                if _elapsed_sec_safe(slot, "chase_thaw_ts", now_tsec) < 18:
                    return

        for k in term_keys:
            slot["handled_oids"][k] = True
        slot["filled_amt_acc"] = batch_filled_amt
        slot["pre_chase_filled"] = base_sh + batch_filled_sh
        _reconcile_pre_filled_amt(slot, base_amt + batch_filled_amt)
        slot["committed_cash"] = base_amt + batch_filled_amt
        slot["committed_cash_gross"] = base_amt + batch_filled_amt
        slot["chase_pending"] = False
        slot["chase_rem_fixed"] = rem_fixed
        slot["chase_rem_budget"] = rem_budget
        slot["chase_mode"] = True
        slot["sent"] = False
        slot["order_error_pending"] = False
        slot["skip_warned"] = False
        _reset_buy_cash_freeze_state(slot)
        _log("撤单解冻完成(本批已成{0}股/{1:.2f}元), 立即按实时盘口补追剩余: {2}".format(
            batch_filled_sh, batch_filled_amt, stock_code))
        return

    if not slot["sent"]:
        return

    if DRY_RUN:
        if slot["pre_buried"] and (not slot["chase_used"]) and hhmmss >= 93003 and hhmmss < 145700 and isinstance(tk, dict):
            open_ref = slot["open_ref_px"]
            max_ok = _round2(open_ref * (1.0 + slot["max_chase_pct"] / 100.0)) if open_ref > 0.0 else 0.0
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            eff_ask = ask1 if ask1 > 0.0 else _safe_pos_float(tk.get("lastPrice"), 0.0)
            if slot["pre_bury_px"] > 0.0 and max_ok > slot["pre_bury_px"] and eff_ask > slot["pre_bury_px"] + 0.005 and eff_ask <= max_ok:
                slot["chase_used"] = True
                eff_cap = _resolve_eff_zt_cap(stock_code, slot["limit_px"], tk)
                cage_px = min(_calc_cage_buy_px(tk, eff_cap), max_ok)
                if eff_cap > 0.0:
                    cage_px = min(cage_px, _round2(eff_cap))
                _log("[DRY_RUN演练撤单] {0} 触发09:30双保险B: ask1={1:.2f}>预埋{2:.2f}(<=上限{3:.2f}), 模拟撤预埋并改按笼子{4:.2f}补追".format(
                    stock_code, eff_ask, slot["pre_bury_px"], max_ok, cage_px))
        elif (not is_basket) and BUY_MODE == "BREAKOUT" and BUY_BREAKOUT_CHASE_ONCE and (not slot["pre_buried"]) and (not slot["chase_used"]) and (_elapsed_sec_safe(slot, "sent_ts", now_tsec) >= 3) and hhmmss >= 93000 and hhmmss < 145700 and isinstance(tk, dict):
            last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            sent_lim = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            eff_cap = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            lim_ok = (eff_cap <= 0.0) or (ask1 <= _round2(eff_cap) + 1e-6)
            if BUY_TRIGGER_PX > 0.0 and last_px >= BUY_TRIGGER_PX and sent_lim > 0.0 and ask1 > sent_lim + 0.005 and lim_ok and (not _is_sealed_zt(tk, eff_cap)):
                slot["chase_used"] = True
                cage_px = _calc_cage_buy_px(tk, eff_cap)
                _log("[DRY_RUN演练撤单] {0} 触发突破穿价单次补追: ask1={1:.2f}>原限价{2:.2f}, 模拟撤旧单并改按笼子{3:.2f}补追".format(
                    stock_code, ask1, sent_lim, cage_px))
        elif (not is_basket) and BUY_MODE == "TAIL_DIRECT" and (not slot["pre_buried"]) and (not slot["chase_used"]) and (_elapsed_sec_safe(slot, "sent_ts", now_tsec) >= 3) and hhmmss >= 145450 and hhmmss < 145655 and isinstance(tk, dict):
            ask1_t = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            sent_lim_t = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            pre_ct = _safe_pos_float(tk.get("lastClose"), 0.0) or (_round2(BUY_LIMIT_PX / 1.10) if BUY_LIMIT_PX > 0.0 else 0.0)
            max_ch_t = BUY_OPEN_MAX_CHASE_PCT if BUY_OPEN_MAX_CHASE_PCT >= 0.0 else 1.5
            max_ok_t = _round2(BUY_OPEN_REF_PX * (1.0 + max_ch_t / 100.0)) if BUY_OPEN_REF_PX > 0.0 else 0.0
            if pre_ct > 0.0 and max_ok_t > 0.0:
                max_ok_t = min(max_ok_t, _round2(pre_ct - 0.01))
            eff_cap_t = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            if sent_lim_t > 0.0 and max_ok_t > sent_lim_t and ask1_t > sent_lim_t + 0.005 and ask1_t <= max_ok_t and (not _is_sealed_zt(tk, eff_cap_t)):
                slot["chase_used"] = True
                cage_px_t = min(max_ok_t, _calc_cage_buy_px(tk, eff_cap_t))
                _log("[DRY_RUN演练撤单] {0} 触发尾盘独立四板单次补追: ask1={1:.2f}>原限价{2:.2f}, 改按{3:.2f}补追".format(
                    stock_code, ask1_t, sent_lim_t, cage_px_t))
        return

    sent_elapsed_s = _elapsed_sec_safe(slot, "sent_ts", now_tsec)
    fast_filled_ok = False
    if slot.get("swap_in_progress") and (sent_elapsed_s < 2):
        has_live_f, ord_ok_f = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if ord_ok_f and (not has_live_f):
            _act_f, rej_f, can_f = _inspect_orders(stock_code, BUY_TAG, slot["handled_oids"])
            if (not rej_f) and (not can_f):
                cmp_base = int(slot.get("pre_chase_filled", 0)) if slot.get("chase_mode") else int(slot.get("swap_batch_filled_base", 0))
                ok_pf, f_sh_f, _f_amt_f, _tks_f = _inspect_buy_filled_progress(stock_code, BUY_TAG, slot["pre_bury_px"])
                if ok_pf and f_sh_f > cmp_base:
                    fast_filled_ok = True

    if (not fast_filled_ok) and (sent_elapsed_s < 2):
        return
    if not _is_account_online(ContextInfo):
        return

    has_live, ord_ok = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    tot_new, _, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not ord_ok) or (not pos_ok):
        return
    if has_live:
        if slot["pre_buried"] and (not slot["chase_used"]) and hhmmss >= 93003 and hhmmss < 145700 and isinstance(tk, dict):
            open_ref = slot["open_ref_px"]
            if open_ref <= 0.0:
                open_ref = _safe_pos_float(tk.get("open"), 0.0)
                if open_ref > 0.0:
                    slot["open_ref_px"] = open_ref
            max_ok = _round2(open_ref * (1.0 + slot["max_chase_pct"] / 100.0)) if open_ref > 0.0 else 0.0
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            eff_ask = ask1 if ask1 > 0.0 else _safe_pos_float(tk.get("lastPrice"), 0.0)
            if slot["pre_bury_px"] > 0.0 and max_ok > slot["pre_bury_px"] and eff_ask > slot["pre_bury_px"] + 0.005 and eff_ask <= max_ok:
                has_can, ok_can = _has_order_with_statuses_safe(stock_code, BUY_TAG, _CANCELABLE_STATUSES)
                if ok_can and has_can and _can_chase_cancel_rem_lot(stock_code, slot):
                    _trigger_buy_chase_cancel(
                        ContextInfo, slot, stock_code, now_tsec,
                        "触发09:30双保险B! {0} 开盘冲超预埋价({1:.2f}>{2:.2f}, 仍在容忍上限{3:.2f}内), 撤未成单后按实时盘口补追".format(
                            stock_code, eff_ask, slot["pre_bury_px"], max_ok),
                    )
        elif (not is_basket) and BUY_MODE == "BREAKOUT" and BUY_BREAKOUT_CHASE_ONCE and (not slot["pre_buried"]) and (not slot["chase_used"]) and (sent_elapsed_s >= 3) and hhmmss >= 93000 and hhmmss < 145700 and isinstance(tk, dict):
            last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            sent_lim = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            eff_cap = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            lim_ok = (eff_cap <= 0.0) or (ask1 <= _round2(eff_cap) + 1e-6)
            if BUY_TRIGGER_PX > 0.0 and last_px >= BUY_TRIGGER_PX and sent_lim > 0.0 and ask1 > sent_lim + 0.005 and lim_ok and (not _is_sealed_zt(tk, eff_cap)):
                has_can_bk, ok_can_bk = _has_order_with_statuses_safe(stock_code, BUY_TAG, (50, 55))
                if ok_can_bk and has_can_bk and _can_chase_cancel_rem_lot(stock_code, slot):
                    _trigger_buy_chase_cancel(
                        ContextInfo, slot, stock_code, now_tsec,
                        "触发突破防穿价单次补追! {0} last={1:.2f}>={2:.2f}, ask1={3:.2f}>原限价{4:.2f}, 撤未成单后按+2%笼子补追".format(
                            stock_code, last_px, BUY_TRIGGER_PX, ask1, sent_lim),
                    )
        elif (not is_basket) and BUY_MODE == "TAIL_DIRECT" and (not slot["pre_buried"]) and (not slot["chase_used"]) and (sent_elapsed_s >= 3) and hhmmss >= 145450 and hhmmss < 145655 and isinstance(tk, dict):
            ask1_t = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            sent_lim_t = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            pre_ct = _safe_pos_float(tk.get("lastClose"), 0.0) or (_round2(BUY_LIMIT_PX / 1.10) if BUY_LIMIT_PX > 0.0 else 0.0)
            max_ch_t = BUY_OPEN_MAX_CHASE_PCT if BUY_OPEN_MAX_CHASE_PCT >= 0.0 else 1.5
            max_ok_t = _round2(BUY_OPEN_REF_PX * (1.0 + max_ch_t / 100.0)) if BUY_OPEN_REF_PX > 0.0 else 0.0
            if pre_ct > 0.0 and max_ok_t > 0.0:
                max_ok_t = min(max_ok_t, _round2(pre_ct - 0.01))
            eff_cap_t = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            if sent_lim_t > 0.0 and max_ok_t > sent_lim_t and ask1_t > sent_lim_t + 0.005 and ask1_t <= max_ok_t and (not _is_sealed_zt(tk, eff_cap_t)):
                has_can_t, ok_can_t = _has_order_with_statuses_safe(stock_code, BUY_TAG, (50, 55))
                if ok_can_t and has_can_t and _can_chase_cancel_rem_lot(stock_code, slot):
                    _trigger_buy_chase_cancel(
                        ContextInfo, slot, stock_code, now_tsec,
                        "触发尾盘独立四板单次补追! {0} ask1={1:.2f}>原限价{2:.2f}(<=上限{3:.2f}), 14:57前撤旧单补追".format(
                            stock_code, ask1_t, sent_lim_t, max_ok_t),
                    )
        return

    active_cnt, rej_keys, can_keys = _inspect_orders(stock_code, BUY_TAG, slot["handled_oids"])
    if active_cnt > 0:
        has_still_live, ok_sl2 = _has_order_with_statuses_safe(
            stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES
        )
        if ok_sl2 and (not has_still_live):
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            _check_buy_slippage_once(slot, stock_code)
        return
    bad_keys = rej_keys + can_keys
    if not bad_keys:
        base_sh = int(slot.get("swap_batch_filled_base", 0))
        if (not slot["chase_mode"]) and tot_new > base_sh:
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            _check_buy_slippage_once(slot, stock_code)
        elif slot["chase_mode"] and tot_new > slot["pre_chase_filled"]:
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            _check_buy_slippage_once(slot, stock_code)
        elif slot.get("order_error_pending"):
            if _elapsed_sec_safe(slot, "order_error_ts", now_tsec) < 2:
                return
            slot["order_error_pending"] = False
            prev_c = _safe_nonneg_float(slot.get("committed_cash"), 0.0)
            base_c = _slot_batch_base_amt(slot)
            unfreeze_c = max(0.0, prev_c - base_c)
            _reconcile_pre_filled_amt(slot, base_c)
            slot["committed_cash"] = base_c
            slot["committed_cash_gross"] = base_c
            was_unfrozen = bool(slot.get("cash_freeze_pending"))
            _reset_buy_cash_freeze_state(slot)
            if slot["send_err_cnt"] < 5 and (not slot["done"]):
                slot["sent"] = False
                slot["pre_buried"] = False
                if unfreeze_c > 0.0 and (not was_unfrozen):
                    slot["retry_thaw_need"] = unfreeze_c
                    slot["retry_thaw_ts"] = 0
                _log("买入委托遭柜台预检拒单(orderError), 2秒退避后解锁第{0}/5次受控重发: {1}".format(
                    slot["send_err_cnt"], stock_code))
        return
    for k in bad_keys:
        slot["handled_oids"][k] = True
    prev_c = _safe_nonneg_float(slot.get("committed_cash"), 0.0)
    base_c = _slot_batch_base_amt(slot)
    unfreeze_c = max(0.0, prev_c - base_c)
    base_sh = int(slot.get("swap_batch_filled_base", 0))
    if ((not slot["chase_mode"]) and tot_new > base_sh) or (slot["chase_mode"] and tot_new > int(slot.get("pre_chase_filled", 0))):
        if _is_slot_rolling_eligible(stock_code, slot):
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
        else:
            _finalize_buy_slot_stop(slot, "done", stock_code=stock_code)
        return
    _reconcile_pre_filled_amt(slot, base_c)
    slot["committed_cash"] = base_c
    slot["committed_cash_gross"] = base_c
    slot["order_error_pending"] = False
    was_unfrozen = bool(slot.get("cash_freeze_pending"))
    _reset_buy_cash_freeze_state(slot)
    if slot["retry_cnt"] < 2:
        slot["retry_cnt"] += 1
        slot["sent"] = False
        slot["pre_buried"] = False
        if unfreeze_c > 0.0 and (not was_unfrozen):
            slot["retry_thaw_need"] = unfreeze_c
            slot["retry_thaw_ts"] = 0
        kind = "废单57" if rej_keys else "意外撤单54"
        _log("买入委托异常({0}), 解锁第{1}/2次按实时盘口重发: {2}".format(
            kind, slot["retry_cnt"], stock_code))
    else:
        _finalize_buy_slot_stop(slot, "done", stock_code=stock_code)
        slot["retry_exhausted"] = True
        _log("买入委托异常且已达最大重试次数(2次), 停止重发防死循环: {0}".format(stock_code))


def _execute_open_direct_for_slot(ContextInfo, slot, stock_code, open_ref_px, limit_px, max_chase_pct,
                                  cash_budget, cash_ratio_arg, max_cash_cap, fixed_shares, hhmmss, tk, label,
                                  theoretical_cap=None, strict_no_pullback=False, rolling_rem_fixed=0):
    """共用的直买执行核心: 支持 09:26黄金+1.5%预埋(默认) / 09:30实时 / 保险B补追, 硬拦截 open_ref<=0 与一字涨停"""
    if slot["send_err_cnt"] >= 5:
        return False
    if slot["send_err_cnt"] > 0 and (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) < 2):
        return False

    open_ref_px = _safe_pos_float(open_ref_px, 0.0)
    limit_px = _safe_pos_float(limit_px, 0.0)
    if open_ref_px <= 0.0:
        if not slot["ref_warned"]:
            slot["ref_warned"] = True
            _log("HARD BLOCK {0}: 漏填开盘参考价(open_ref<=0), 严禁退回按涨停价盲买!".format(stock_code))
        return False

    eff_lim_cap = _resolve_eff_zt_cap(stock_code, limit_px, tk)

    if eff_lim_cap > 0.0 and open_ref_px >= _round2(eff_lim_cap) - 0.005:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0} {1}: 开盘即一字涨停(open={2:.2f}>=zt={3:.2f}), 按规则跳过".format(
                label, stock_code, open_ref_px, eff_lim_cap))
        if BUY_MODE == "BASKET":
            slot["done"] = True
        return False

    if hhmmss < 93000:
        if _G_STATE.get("auto_json_buy_loaded") and (92950 < hhmmss < 93000):
            if not slot["pre_bury_logged"]:
                slot["pre_bury_logged"] = True
                _log("[AUTO_JSON] 09:29:51至09:29:59 预埋窗口已过, 等待 09:30:00 按实时ask1接入: {0}".format(stock_code))
            return False
        if not BUY_OPEN_PRE_BURY:
            if not slot["pre_bury_logged"]:
                slot["pre_bury_logged"] = True
                _log("等待09:30:00开盘按实时ask1下单 (BUY_OPEN_PRE_BURY=False): {0}".format(stock_code))
            return False
        lim_px = _calc_pre_bury_buy_px(open_ref_px, eff_lim_cap, max_chase_pct)
        shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
        if shares <= 0:
            if not slot["skip_warned"]:
                slot["skip_warned"] = True
                _log("SKIP {0}: {1}".format(label, msg))
            return False
        eff_cr_arg = 1.0 if fixed_shares > 0 else min(1.0, _safe_pos_float(cash_ratio_arg, 1.0))
        eff_budget = _safe_pos_float(cash_budget, 0.0) * eff_cr_arg
        if _safe_pos_float(max_cash_cap, 0.0) > 0.0:
            eff_budget = min(eff_budget, _safe_pos_float(max_cash_cap, 0.0))
        _log("09:26黄金预埋{0} | 可用={1:.2f} 限价={2:.2f}(+1.5%/+0.06甜点) 股数={3}".format(
            label, cash_budget, lim_px, shares))
        if _send_order(ContextInfo, True, stock_code, lim_px, shares, "09:26黄金预埋{0}".format(label), tag=BUY_TAG):
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            slot["committed_cash"] = _calc_order_commit_cash(shares, lim_px)
            slot["committed_cash_gross"] = float(shares) * _round2(lim_px)
            slot["pre_buried"] = True
            slot["pre_bury_px"] = lim_px
            slot["pre_bury_shares"] = shares
            slot["pre_bury_budget"] = eff_budget
            slot["open_ref_px"] = open_ref_px
            slot["max_chase_pct"] = max_chase_pct
            slot["limit_px"] = eff_lim_cap
            return True
        _record_buy_send_err(slot, stock_code)
        return False

    if not isinstance(tk, dict):
        return False
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if last_px <= 0.0:
        return False
    eff_lim_cap = _resolve_eff_zt_cap(stock_code, limit_px, tk)
    if eff_lim_cap > 0.0 and open_ref_px >= _round2(eff_lim_cap) - 0.005:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0} {1}: 开盘即一字涨停(open={2:.2f}>=zt={3:.2f}), 按规则跳过".format(
                label, stock_code, open_ref_px, eff_lim_cap))
        if BUY_MODE == "BASKET":
            slot["done"] = True
        return False
    max_ok_px = _round2(open_ref_px * (1.0 + max_chase_pct / 100.0))
    ask1 = _first_pos(tk.get("askPrice"), 0.0) or last_px
    if strict_no_pullback and _is_sealed_zt(tk, eff_lim_cap):
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("边卖边买目标股已封死涨停, 停止追加买入: {0}".format(stock_code))
        return False

    over_chase_cap = (ask1 > max_ok_px)
    if over_chase_cap:
        if strict_no_pullback:
            if not slot["skip_warned"]:
                slot["skip_warned"] = True
                _log("边卖边买价格超追价上限(+{0:.1f}%: {1:.2f}>{2:.2f}), 停止追加买入: {3}".format(
                    max_chase_pct, ask1, max_ok_px, stock_code))
            return False
        lim_px = min(max_ok_px, _round2(eff_lim_cap)) if eff_lim_cap > 0.0 else max_ok_px
    else:
        cage_px = _calc_cage_buy_px(tk, eff_lim_cap)
        lim_px = min(cage_px, max_ok_px)
        if eff_lim_cap > 0.0:
            lim_px = min(lim_px, _round2(eff_lim_cap))

    shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
    if rolling_rem_fixed > 0 and fixed_shares == 0 and shares > 0:
        shares = _cap_rolling_fixed_shares(stock_code, shares, rolling_rem_fixed)
    if shares <= 0:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0}: {1}".format(label, msg))
        if (not slot.get("swap_in_progress")) and slot["chase_mode"] and _should_stop_chase_on_zero_shares(
            stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap
        ):
            slot["done"] = True
        return False

    if over_chase_cap:
        _log("急拉超+{0:.1f}%({1:.2f}>{2:.2f}), {3}挂上限等回踩 限价={4:.2f} 股数={5}".format(
            max_chase_pct, ask1, max_ok_px, label, lim_px, shares))
        reason_str = "09:30{0}超容忍挂等回踩(上限+{1:.1f}%)".format(label, max_chase_pct)
    else:
        _log("09:30{0} | ask1={1:.2f}<=上限{2:.2f} | 买入限价={3:.2f} 股数={4}".format(
            label, ask1, max_ok_px, lim_px, shares))
        reason_str = "09:30{0}笼子顶格扫入(ask1={1:.2f})".format(label, ask1)

    base_c = _slot_batch_base_amt(slot)
    ord_tag = BUY_CHASE_TAG if slot.get("chase_mode") else BUY_TAG
    if _send_order(ContextInfo, True, stock_code, lim_px, shares, reason_str, tag=ord_tag):
        _record_buy_order_sent(slot, lim_px, shares, base_c)
        return True
    _record_buy_send_err(slot, stock_code)
    return False


def _try_cancel_timeout_buy(ContextInfo, slot, code, cancel_hhmm, hhmmss, label):
    """R6-P0-2: 超时买单撤单门禁(确认在线且无活单或撤单成功才置canceled=True)"""
    if DRY_RUN:
        if hhmmss >= 145700:
            _log("14:57收盘集合竞价禁撤期, 跳过买单超时撤单: {0}".format(code))
        elif slot["sent"] or slot["chase_pending"]:
            _log("[DRY_RUN演练超时撤单] {0} 已到{1}截止时间 {2}, 模拟撤单".format(code, label, cancel_hhmm))
        else:
            _log("{0}已过截止时间 {1}, 自动放弃未触发买单 {2}".format(label, cancel_hhmm, code))
        _finalize_buy_slot_stop(slot, "canceled")
        return True
    if hhmmss >= 145700:
        _log("14:57收盘集合竞价禁撤期, 跳过买单超时撤单: {0}".format(code))
        _finalize_buy_slot_stop(slot, "canceled", stock_code=code)
        return True
    if not _is_account_online(ContextInfo):
        return False
    has_live_b, ord_ok = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_ORDER_STATUSES)
    has_unk_b, ord_ok_u = _has_order_with_statuses_safe(code, BUY_TAG, (255,))
    if (not ord_ok) or (not ord_ok_u):
        return False
    if has_live_b:
        now_tsec = _trading_now_sec()
        last_tc = int(slot.get("timeout_cancel_ts", 0))
        if last_tc == 0 or _elapsed_sec_safe(slot, "timeout_cancel_ts", now_tsec) >= 2:
            c = _cancel_orders(ContextInfo, code, BUY_TAG)
            if c <= 0:
                return False
            slot["timeout_cancel_ts"] = now_tsec
            _log("已过截止时间 {0} 触发{1}买单超时撤单({2}笔): {3}".format(cancel_hhmm, label, c, code))
        still_live_b, ok_sl_b = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_sl_b) or still_live_b:
            if has_unk_b:
                _log("WARN {0}过截止时间 {1} 遇未知状态255委托, 暂缓放弃等待柜台明确状态: {2}".format(label, cancel_hhmm, code))
            return False
    elif has_unk_b:
        _log("WARN {0}过截止时间 {1} 遇未知状态255委托, 暂缓放弃等待柜台明确状态: {2}".format(label, cancel_hhmm, code))
        return False
    elif int(slot.get("timeout_cancel_ts", 0)) > 0:
        _log("{0}超时撤单已确认离开在途态({1}): {2}".format(label, cancel_hhmm, code))
    else:
        _log("{0}已过截止时间 {1}, 自动放弃未触发买单 {2}".format(label, cancel_hhmm, code))
    _finalize_buy_slot_stop(slot, "canceled", stock_code=code)
    return True


def _check_buy_single(ContextInfo, hhmmss, cancel_hhmm):
    slot = _get_buy_slot(BUY_CODE, is_basket=False)
    tk_buy = None
    need_tick_now = (
        (BUY_MODE == "OPEN_DIRECT" and hhmmss >= 92530)
        or (BUY_MODE == "BREAKOUT" and hhmmss >= 93000)
        or (BUY_MODE == "TAIL_DIRECT" and hhmmss >= 145400 and hhmmss < 145950)
    )
    if need_tick_now and (slot["sent"] or (not slot["done"] and not slot["canceled"] and not slot["chase_pending"])):
        ticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
        tk_buy = _get_fresh_tick_or_none(ticks, BUY_CODE)
    _check_buy_slot_health(ContextInfo, slot, BUY_CODE, hhmmss, cancel_hhmm, tk=tk_buy, is_basket=False)
    if slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"]:
        return
    if hhmmss >= cancel_hhmm * 100:
        _try_cancel_timeout_buy(ContextInfo, slot, BUY_CODE, cancel_hhmm, hhmmss, "买入")
        return
    max_open_hms = 93500 if _has_swap_config() else 93030
    if (_G_STATE.get("auto_json_buy_loaded") and BUY_MODE == "OPEN_DIRECT" and hhmmss > max_open_hms
            and (not slot["sent"]) and (not slot["pre_buried"]) and (not slot["chase_mode"])
            and (not slot.get("swap_in_progress")) and slot["retry_cnt"] == 0):
        if not _G_STATE.get("auto_json_stale_open_logged"):
            _G_STATE["auto_json_stale_open_logged"] = True
            if _has_swap_config():
                _log("换仓OPEN_DIRECT已过09:35:00时窗, 放弃过期早盘追买: {0}".format(BUY_CODE))
            else:
                _log("[AUTO_JSON] 铁锁4时窗保护: OPEN_DIRECT 已超 09:30:30 且未发出首单, 停止补发过时预埋: {0}".format(BUY_CODE))
        _finalize_buy_slot_stop(slot, "canceled", stock_code=BUY_CODE)
        return

    if BUY_MODE == "BREAKOUT":
        _emit_bo_heartbeat_if_due(slot, BUY_CODE, tk_buy, cancel_hhmm, hhmmss)

    is_1454_swap = (
        BUY_MODE == "TAIL_DIRECT"
        and SELL_1455_MODE == "FORCE_1454_SWAP"
        and BUY_SWAP_INCREMENTAL
        and bool(SELL_CODE)
    )
    if BUY_MODE == "TAIL_DIRECT":
        if hhmmss < 145450:
            return
        if hhmmss >= 145940:
            _finalize_buy_slot_stop(slot, "canceled", stock_code=BUY_CODE)
            return
        if is_1454_swap:
            gate_open, fully_cleared, rolling_active = _evaluate_swap_gate(ContextInfo, hhmmss, BUY_CODE)
            if not gate_open:
                return
        else:
            gate_open, fully_cleared, rolling_active = True, True, False
    else:
        gate_open, fully_cleared, rolling_active = _evaluate_swap_gate(ContextInfo, hhmmss, BUY_CODE)
        if not gate_open:
            return
        if BUY_MODE == "BREAKOUT" and hhmmss < 93000:
            return

    avail, avail_ok = _get_avail_cash_safe()
    if avail_ok:
        _G_STATE["last_avail_cash"] = avail

    if (not DRY_RUN) and _safe_pos_float(slot.get("retry_thaw_need"), 0.0) > 0.0:
        exp_thaw = slot["retry_thaw_need"]
        if slot["chase_mode"] and slot["chase_rem_budget"] > 0.0:
            exp_thaw = min(exp_thaw, slot["chase_rem_budget"])
        if BUY_MAX_CASH > 0.0:
            exp_thaw = min(exp_thaw, BUY_MAX_CASH)
        eff_cr = BUY_CASH_RATIO if ((not slot["chase_mode"]) and (not slot.get("swap_in_progress")) and BUY_FIXED_SHARES == 0 and BUY_CASH_RATIO > 0.0) else 1.0
        if _wait_buy_retry_thaw(slot, avail, (exp_thaw * 0.95) / eff_cr, _trading_now_sec()):
            return

    tot_new, _, pos_ok = _get_pos_volumes_safe(BUY_CODE)
    if not DRY_RUN:
        has_live_b, ord_ok1 = _has_order_with_statuses_safe(BUY_CODE, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_any_b, ord_ok2 = _has_order_with_statuses_safe(BUY_CODE, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
        if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
            _log("WARN 查询柜台持仓/委托失败, 暂缓买单防重单: {0}".format(BUY_CODE))
            return
        swap_cfg_active = (
            (BUY_MODE != "TAIL_DIRECT" or is_1454_swap)
            and BUY_SWAP_INCREMENTAL
            and _has_swap_config()
            and (rolling_active or _G_STATE.get("swap_saw_old_pos") or _G_STATE.get("swap_prior_sold_today"))
        )
        if has_live_b:
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            rst = _inspect_buy_restart_state(BUY_CODE, BUY_TAG)
            if rst["ok"]:
                _apply_live_buy_rst_meta(slot, rst)
                prior_sh = rst["prior_sh"]
                prior_amt = rst["prior_amt"]
                live_p_sh = rst["live_partial_sh"]
                live_p_amt = rst["live_partial_amt"]
                cm = rst["live_rem_commit"]
                sh_m = rst["live_orig_sh"]
                if prior_sh > 0 and tot_new > (prior_sh + live_p_sh):
                    prior_sh = max(prior_sh, tot_new - live_p_sh)
                if swap_cfg_active:
                    slot["swap_in_progress"] = True
                    if prior_sh > 0 or prior_amt > 0.0:
                        _apply_swap_prior_to_slot(slot, prior_sh, prior_amt, rst["prior_batch_cnt"])
                if rst["live_is_chase"] or ((not swap_cfg_active) and prior_sh > 0):
                    slot["chase_used"] = True
                    slot["chase_mode"] = True
                    slot["pre_chase_filled"] = prior_sh
                    slot["filled_amt_acc"] = 0.0 if swap_cfg_active else prior_amt
                    slot["chase_rem_budget"] = live_p_amt + cm
                    if BUY_FIXED_SHARES > 0:
                        rem_f = max(0, int(BUY_FIXED_SHARES) - prior_sh)
                        slot["chase_rem_fixed"] = min(rem_f, sh_m) if (swap_cfg_active and sh_m > 0) else rem_f
                _restore_pre_bury_slot_on_adopt(slot, BUY_CODE, rst, tk=tk_buy, is_basket=False)
                if slot["committed_cash"] <= 0.0:
                    slot["committed_cash"] = prior_amt + live_p_amt + cm
                    slot["committed_cash_gross"] = prior_amt + live_p_amt + rst["live_rem_gross"]
            else:
                cm, lpx_m, sh_m = _inspect_live_buy_order_meta(BUY_CODE, BUY_TAG)
                if slot["committed_cash"] <= 0.0:
                    slot["committed_cash"] = cm
                    slot["committed_cash_gross"] = cm
                if slot["sent_limit_px"] <= 0.0 and lpx_m > 0.0:
                    slot["sent_limit_px"] = lpx_m
                    slot["pre_bury_px"] = lpx_m
                if slot["pre_bury_shares"] <= 0 and sh_m > 0:
                    slot["pre_bury_shares"] = sh_m
                if swap_cfg_active:
                    slot["swap_in_progress"] = True
            _log("柜台防重单接管在途买单: {0} 已有活跃买入委托, 保留撤单与状态监测".format(BUY_CODE))
            return
        if (not slot["chase_mode"]) and (not slot["swap_in_progress"]) and (has_any_b or tot_new > 0):
            if swap_cfg_active and has_any_b:
                rst = _inspect_buy_restart_state(BUY_CODE, BUY_TAG)
                if not rst["ok"]:
                    _log("WARN 查询柜台买入委托失败, 暂缓接管等待下秒重试: {0}".format(BUY_CODE))
                    return
                for k in rst["term_keys"]:
                    slot["handled_oids"][k] = True
                cum_sh_r = max(rst["prior_sh"], tot_new)
                pf_amt_r = rst["prior_amt"]
                _apply_swap_prior_to_slot(slot, cum_sh_r, pf_amt_r, rst["prior_batch_cnt"])
                slot["committed_cash"] = pf_amt_r
                slot["committed_cash_gross"] = pf_amt_r
                slot["swap_in_progress"] = True
                if rst["has_chase_tag"]:
                    slot["chase_used"] = True
            if not slot["swap_in_progress"]:
                slot["sent"] = True
                slot["done"] = True
                _log("柜台防重单拦截: {0} 今日已有买入委托或已持仓".format(BUY_CODE))
                return

    is_swap_rolling = rolling_active or bool(slot.get("swap_in_progress"))
    if is_swap_rolling and int(slot.get("swap_batch_cnt", 0)) >= 8:
        slot["done"] = True
        _log("边卖边买已达单日最大8批上限, 停止滚动加仓: {0}".format(BUY_CODE))
        return

    cum_filled_sh = int(slot.get("swap_filled_shares", 0))
    cum_filled_amt = _safe_nonneg_float(slot.get("swap_filled_amt"), 0.0)
    if (not slot["chase_mode"]) and is_swap_rolling and BUY_FIXED_SHARES > 0 and (
        cum_filled_sh >= int(BUY_FIXED_SHARES)
        or (_is_star_market(BUY_CODE) and cum_filled_sh > 0 and (int(BUY_FIXED_SHARES) - cum_filled_sh) < 200)
    ):
        slot["done"] = True
        _log("边卖边买已买满指定股数 {0}股(或科创板尾数不足200股), 停止滚动加仓: {1}".format(cum_filled_sh, BUY_CODE))
        return

    eff_avail_now = max(0.0, avail - _safe_nonneg_float(slot.get("dry_swap_spent"), 0.0)) if DRY_RUN else avail
    total_pool = avail if DRY_RUN else (avail + cum_filled_amt)
    allowed_tot = total_pool * BUY_CASH_RATIO
    if BUY_MAX_CASH > 0.0:
        allowed_tot = min(allowed_tot, BUY_MAX_CASH)
    spent_base = _safe_nonneg_float(slot.get("dry_swap_spent"), 0.0) if DRY_RUN else cum_filled_amt
    raw_rem_budget = max(0.0, allowed_tot - spent_base)
    rem_max_cash = max(0.0, BUY_MAX_CASH - spent_base) if BUY_MAX_CASH > 0.0 else 0.0
    if (not slot["chase_mode"]) and is_swap_rolling and BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
        slot["done"] = True
        _log("边卖边买已用满上限BUY_MAX_CASH={0:.2f}, 停止滚动加仓: {1}".format(BUY_MAX_CASH, BUY_CODE))
        return
    rolling_rem_fixed = max(0, int(BUY_FIXED_SHARES) - cum_filled_sh) if (is_swap_rolling and BUY_FIXED_SHARES > 0) else 0

    if not slot["chase_mode"]:
        if rolling_active:
            if int(slot.get("swap_batch_cnt", 0)) == 0:
                init_bought_s = _safe_nonneg_float(_G_STATE.get("init_prior_bought_amt"), 0.0) + _safe_nonneg_float(_G_STATE.get("init_live_buy_commit"), 0.0)
                cur_pool_s = eff_avail_now if DRY_RUN else (eff_avail_now + cum_filled_amt)
                new_proceeds = (cur_pool_s - (_G_STATE["init_avail_cash"] + init_bought_s)) + _safe_nonneg_float(_G_STATE.get("init_prior_sold_amt"), 0.0)
                if new_proceeds < BUY_SWAP_MIN_SLICE_CASH - 1e-6:
                    if not _G_STATE["wait_swap_logged"]:
                        _G_STATE["wait_swap_logged"] = True
                        _log("边卖边买等待首笔回笼资金>=门槛{0:.2f}(当前回笼={1:.2f}): {2}".format(
                            BUY_SWAP_MIN_SLICE_CASH, max(0.0, new_proceeds), BUY_CODE))
                    return
            ratio_adj = BUY_CASH_RATIO if BUY_CASH_RATIO >= 0.95 else 0.995
            slice_gate = BUY_SWAP_MIN_SLICE_CASH * ratio_adj
            if BUY_MAX_CASH > 0.0:
                slice_gate = min(slice_gate, BUY_MAX_CASH * 0.95)
            if BUY_FIXED_SHARES == 0 and (raw_rem_budget < slice_gate - 1e-6 or eff_avail_now < slice_gate - 1e-6):
                return
            if BUY_FIXED_SHARES > 0 and eff_avail_now < BUY_SWAP_MIN_SLICE_CASH - 1e-6:
                return
            slot["swap_in_progress"] = True
        elif slot.get("swap_in_progress") and fully_cleared:
            ratio_adj = BUY_CASH_RATIO if BUY_CASH_RATIO >= 0.95 else 0.995
            final_gate = min(BUY_SWAP_MIN_SLICE_CASH, 5000.0) * ratio_adj
            if BUY_MAX_CASH > 0.0:
                final_gate = min(final_gate, BUY_MAX_CASH * 0.95)
            if (BUY_FIXED_SHARES == 0 and (raw_rem_budget < final_gate - 1e-6 or eff_avail_now < final_gate - 1e-6)) or (
                BUY_FIXED_SHARES > 0 and eff_avail_now < 100.0
            ):
                slot["done"] = True
                _log("[SWAP_MS] 旧仓清零后余款({0:.2f})低于收尾门槛({1:.2f}), 锁定换仓完成: {2}".format(
                    min(raw_rem_budget, eff_avail_now), final_gate, BUY_CODE))
                _append_swap_ms_log({
                    "event": "swap_rem_below_gate",
                    "code": BUY_CODE,
                    "order_id": "",
                    "traded_vol": 0,
                    "traded_px": 0.0,
                    "available": eff_avail_now,
                    "delta_ms": _swap_delta_ms(_G_STATE),
                    "dry_run": DRY_RUN,
                })
                return
        else:
            min_cash = _effective_min_cash()
            if avail < min_cash:
                if not _G_STATE["wait_cash_logged"]:
                    _G_STATE["wait_cash_logged"] = True
                    _log("等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}, 暂不买入 {2}".format(
                        avail, min_cash, BUY_CODE))
                return

    if BUY_MODE == "OPEN_DIRECT":
        if slot["chase_mode"]:
            stopped_ch, eff_avail, eff_max_c = _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling)
            if stopped_ch:
                return
            ch_fixed = 0 if is_swap_rolling else slot["chase_rem_fixed"]
            ch_roll_fixed = slot["chase_rem_fixed"] if (is_swap_rolling and BUY_FIXED_SHARES > 0) else 0
            ok_ch = _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, eff_avail, 1.0, eff_max_c, ch_fixed, hhmmss, tk_buy, "双保险补追",
                theoretical_cap=slot["chase_rem_budget"],
                strict_no_pullback=is_swap_rolling, rolling_rem_fixed=ch_roll_fixed
            )
            if (not ok_ch) and is_swap_rolling and isinstance(tk_buy, dict):
                lim_ch = _calc_cage_buy_px(tk_buy, BUY_LIMIT_PX)
                if _should_stop_chase_on_zero_shares(BUY_CODE, eff_avail, lim_ch, eff_max_c, ch_fixed, slot["chase_rem_budget"]):
                    _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                elif BUY_FIXED_SHARES > 0 and BUY_OPEN_REF_PX > 0.0 and slot["send_err_cnt"] < 5 and (
                    slot["send_err_cnt"] == 0 or (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) >= 2)
                ):
                    eff_lim_od = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, tk_buy)
                    ask1_od = _first_pos(tk_buy.get("askPrice"), 0.0) or _safe_pos_float(tk_buy.get("lastPrice"), 0.0)
                    max_ok_od = _round2(BUY_OPEN_REF_PX * (1.0 + BUY_OPEN_MAX_CHASE_PCT / 100.0))
                    if ask1_od > 0.0 and ask1_od <= max_ok_od and (not _is_sealed_zt(tk_buy, eff_lim_od)):
                        _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
        elif is_swap_rolling:
            if not isinstance(tk_buy, dict):
                return
            est_px = _first_pos(tk_buy.get("askPrice"), 0.0) or _safe_pos_float(tk_buy.get("lastPrice"), 0.0)
            if est_px <= 0.0:
                return
            if BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
                slot["done"] = True
                return
            cap_arg = raw_rem_budget if BUY_FIXED_SHARES == 0 else rem_max_cash
            ok_od = _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, eff_avail_now, 1.0, cap_arg, 0, hhmmss, tk_buy,
                "边卖边买#{0}".format(int(slot.get("swap_batch_cnt", 0)) + 1),
                strict_no_pullback=True, rolling_rem_fixed=rolling_rem_fixed
            )
            if ok_od:
                slot["pre_bury_shares"] = 0
                slot["pre_bury_budget"] = 0.0
                if fully_cleared:
                    slot["swap_final_sent"] = True
                if DRY_RUN:
                    _finalize_dry_swap_batch(slot, fully_cleared, _safe_nonneg_float(slot.get("committed_cash"), 0.0))
            elif fully_cleared and slot.get("swap_in_progress"):
                lim_chk = _calc_cage_buy_px(tk_buy, BUY_LIMIT_PX)
                sh_chk, _ = _calc_buy_shares(BUY_CODE, eff_avail_now, lim_chk, 1.0, cap_arg, 0)
                if rolling_rem_fixed > 0 and sh_chk > 0:
                    sh_chk = _cap_rolling_fixed_shares(BUY_CODE, sh_chk, rolling_rem_fixed)
                if sh_chk <= 0:
                    slot["done"] = True
        else:
            _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, avail, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES, hhmmss, tk_buy, "直买",
                strict_no_pullback=bool(_has_swap_config() and _G_STATE.get("swap_saw_old_pos"))
            )
    elif BUY_MODE == "BREAKOUT":
        if slot["send_err_cnt"] >= 5:
            return
        if slot["send_err_cnt"] > 0 and (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) < 2):
            return
        if BUY_TRIGGER_PX <= 0.0:
            if not slot["ref_warned"]:
                slot["ref_warned"] = True
                _log("SKIP BREAKOUT {0}: BUY_TRIGGER_PX<=0 无效".format(BUY_CODE))
            return
        tk = tk_buy
        if not tk:
            ticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
            tk = _get_fresh_tick_or_none(ticks, BUY_CODE)
            if not tk:
                return
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if last_px <= 0.0:
            return
        if last_px >= BUY_TRIGGER_PX:
            eff_lim = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, tk)
            if is_swap_rolling and _is_sealed_zt(tk, eff_lim):
                if not slot["skip_warned"]:
                    slot["skip_warned"] = True
                    _log("边卖边买突破标的已封死涨停, 停止追加买入: {0}".format(BUY_CODE))
                return
            cage_px = _calc_cage_buy_px(tk, eff_lim)
            if slot["chase_mode"]:
                stopped_ch, eff_avail, eff_max_c = _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling)
                if stopped_ch:
                    return
                ch_fixed_bk = 0 if is_swap_rolling else slot["chase_rem_fixed"]
                shares, msg = _calc_buy_shares(BUY_CODE, eff_avail, cage_px, 1.0, eff_max_c, ch_fixed_bk)
                if is_swap_rolling and BUY_FIXED_SHARES > 0 and shares > 0:
                    shares = _cap_rolling_fixed_shares(BUY_CODE, shares, slot["chase_rem_fixed"])
                if shares <= 0:
                    if not slot["skip_warned"]:
                        slot["skip_warned"] = True
                        _log("SKIP 突破补追 {0}: {1}".format(BUY_CODE, msg))
                    if _should_stop_chase_on_zero_shares(
                        BUY_CODE, eff_avail, cage_px, eff_max_c, ch_fixed_bk, slot["chase_rem_budget"]
                    ):
                        if is_swap_rolling:
                            _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                        else:
                            slot["done"] = True
                    elif is_swap_rolling and BUY_FIXED_SHARES > 0:
                        _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                    return
                ask1_now = _first_pos(tk.get("askPrice"), 0.0) or last_px
                _log("突破补追触发! {0} last={1:.2f}>={2:.2f} ask1={3:.2f} | 笼子买价={4:.2f} 股数={5}".format(
                    BUY_CODE, last_px, BUY_TRIGGER_PX, ask1_now, cage_px, shares))
                base_c = _slot_batch_base_amt(slot)
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "突破穿价单次补追(ask1={0:.2f}>原限价{1:.2f})".format(ask1_now, slot["sent_limit_px"]),
                               tag=BUY_CHASE_TAG):
                    _record_buy_order_sent(slot, cage_px, shares, base_c)
                    slot["limit_px"] = eff_lim
                else:
                    _record_buy_send_err(slot, BUY_CODE)
            elif is_swap_rolling:
                if BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
                    slot["done"] = True
                    return
                cap_arg = raw_rem_budget if BUY_FIXED_SHARES == 0 else rem_max_cash
                shares, msg = _calc_buy_shares(BUY_CODE, eff_avail_now, cage_px, 1.0, cap_arg, 0)
                if rolling_rem_fixed > 0 and shares > 0:
                    shares = _cap_rolling_fixed_shares(BUY_CODE, shares, rolling_rem_fixed)
                if shares <= 0:
                    if not slot["skip_warned"]:
                        slot["skip_warned"] = True
                        _log("SKIP 边卖边买BREAKOUT {0}: {1}".format(BUY_CODE, msg))
                    if fully_cleared and slot.get("swap_in_progress"):
                        slot["done"] = True
                    return
                bnum = int(slot.get("swap_batch_cnt", 0)) + 1
                _log("边卖边买突破触发#{0}! {1} last={2:.2f}>={3:.2f} | 可用={4:.2f} 笼子买价={5:.2f} 股数={6}".format(
                    bnum, BUY_CODE, last_px, BUY_TRIGGER_PX, eff_avail_now, cage_px, shares))
                eff_b_bk = min(eff_avail_now, cap_arg) if cap_arg > 0.0 else eff_avail_now
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "边卖边买#{0}盘中突破2%笼子扫板 last={1:.2f}>={2:.2f}".format(bnum, last_px, BUY_TRIGGER_PX),
                               tag=BUY_TAG):
                    _record_buy_order_sent(slot, cage_px, shares, slot["swap_batch_amt_base"])
                    slot["pre_bury_shares"] = shares
                    slot["pre_bury_budget"] = eff_b_bk
                    slot["limit_px"] = eff_lim
                    if fully_cleared:
                        slot["swap_final_sent"] = True
                    if DRY_RUN:
                        _finalize_dry_swap_batch(slot, fully_cleared, float(shares) * cage_px)
                else:
                    _record_buy_send_err(slot, BUY_CODE)
            else:
                shares, msg = _calc_buy_shares(BUY_CODE, avail, cage_px, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES)
                if shares <= 0:
                    if not slot["skip_warned"]:
                        slot["skip_warned"] = True
                        _log("SKIP BREAKOUT {0}: {1}".format(BUY_CODE, msg))
                    return
                eff_cr_bk = 1.0 if BUY_FIXED_SHARES > 0 else min(1.0, _safe_pos_float(BUY_CASH_RATIO, 1.0))
                eff_budget_bk = _safe_pos_float(avail, 0.0) * eff_cr_bk
                if _safe_pos_float(BUY_MAX_CASH, 0.0) > 0.0:
                    eff_budget_bk = min(eff_budget_bk, _safe_pos_float(BUY_MAX_CASH, 0.0))
                _log("突破触发! {0} last={1:.2f}>={2:.2f} | 可用={3:.2f} 笼子顶格买价={4:.2f} 股数={5}".format(
                    BUY_CODE, last_px, BUY_TRIGGER_PX, avail, cage_px, shares))
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "盘中突破2%笼子顶格扫板 last={0:.2f}>={1:.2f}".format(last_px, BUY_TRIGGER_PX),
                               tag=BUY_TAG):
                    _record_buy_order_sent(slot, cage_px, shares, 0.0)
                    slot["pre_bury_shares"] = shares
                    slot["pre_bury_budget"] = eff_budget_bk
                    slot["limit_px"] = eff_lim
                else:
                    _record_buy_send_err(slot, BUY_CODE)
    elif BUY_MODE == "TAIL_DIRECT":
        if slot["send_err_cnt"] >= 5:
            return
        if slot["send_err_cnt"] > 0 and (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) < 2):
            return
        if (not slot["chase_mode"]) and (not is_1454_swap):
            empty_ok, empty_reason = _is_broker_account_empty_safe()
            if not empty_ok:
                is_transient_emp = (
                    empty_reason in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                    or empty_reason.startswith("EXC:")
                    or empty_reason.startswith("HAS_ACTIVE_ORD:")
                )
                if slot.get("skip_warned_key") != empty_reason:
                    slot["skip_warned_key"] = empty_reason
                    _log("SKIP TAIL_DIRECT {0}: 账户核验未通过({1}){2}".format(
                        BUY_CODE, empty_reason, ", 下秒重试" if is_transient_emp else ", 严禁双仓!"))
                if not is_transient_emp:
                    _finalize_buy_slot_stop(slot, "canceled", stock_code=BUY_CODE)
                return
        if BUY_OPEN_REF_PX <= 0.0:
            if not slot["ref_warned"]:
                slot["ref_warned"] = True
                _log("SKIP TAIL_DIRECT {0}: BUY_OPEN_REF_PX<=0 无效".format(BUY_CODE))
            return
        tk = tk_buy
        if not isinstance(tk, dict):
            return
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if last_px <= 0.0:
            return
        eff_lim = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, tk)
        if _is_sealed_zt(tk, eff_lim):
            if slot.get("skip_warned_key") != "ZT":
                slot["skip_warned_key"] = "ZT"
                _log("SKIP TAIL_DIRECT {0}: 尾盘已封涨停不买".format(BUY_CODE))
            return
        pre_c = _safe_pos_float(tk.get("lastClose"), 0.0)
        if pre_c <= 0.0 and BUY_LIMIT_PX > 0.0:
            pre_c = _round2(BUY_LIMIT_PX / 1.10)
        if pre_c <= 0.0:
            if slot.get("skip_warned_key") != "NO_PREC":
                slot["skip_warned_key"] = "NO_PREC"
                _log("WARN TAIL_DIRECT {0}: 缺昨收价(lastClose<=0), 暂缓等待有效盘口".format(BUY_CODE))
            return
        dt_fl = _calc_dt_px(BUY_CODE, pre_c)
        if dt_fl > 0.0 and last_px <= dt_fl + 0.005:
            if slot.get("skip_warned_key") != "DT":
                slot["skip_warned_key"] = "DT"
                _log("SKIP TAIL_DIRECT {0}: 尾盘触跌停({1:.2f}<={2:.2f})不买".format(BUY_CODE, last_px, dt_fl))
            return
        if last_px >= pre_c:
            if slot.get("skip_warned_key") != "RED":
                slot["skip_warned_key"] = "RED"
                _log("SKIP TAIL_DIRECT {0}: 尾盘已翻红(last={1:.2f}>=pre={2:.2f})不买".format(BUY_CODE, last_px, pre_c))
            return
        max_chase = BUY_OPEN_MAX_CHASE_PCT if BUY_OPEN_MAX_CHASE_PCT >= 0.0 else 1.5
        ask1 = _first_pos(tk.get("askPrice"), 0.0) or _first_pos(tk.get("bidPrice"), 0.0) or last_px
        max_ok = min(_round2(BUY_OPEN_REF_PX * (1.0 + max_chase / 100.0)), _round2(pre_c - 0.01))
        if ask1 > max_ok + 0.005:
            if slot.get("skip_warned_key") != "CHASE_CAP":
                slot["skip_warned_key"] = "CHASE_CAP"
                _log("SKIP TAIL_DIRECT {0}: ask1={1:.2f}>尾盘追价上限{2:.2f}".format(BUY_CODE, ask1, max_ok))
            return
        if hhmmss >= 145700:
            lim_px = min(max_ok, _round2(eff_lim)) if eff_lim > 0.0 else max_ok
        else:
            lim_px = min(max_ok, _calc_cage_buy_px(tk, eff_lim))
        if slot["chase_mode"]:
            stopped_ch, eff_avail, eff_max_c = _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling)
            if stopped_ch:
                return
            ch_fixed_td = 0 if is_swap_rolling else slot["chase_rem_fixed"]
            shares, msg = _calc_buy_shares(BUY_CODE, eff_avail, lim_px, 1.0, eff_max_c, ch_fixed_td)
            if is_swap_rolling and BUY_FIXED_SHARES > 0 and shares > 0:
                shares = _cap_rolling_fixed_shares(BUY_CODE, shares, slot["chase_rem_fixed"])
            if shares <= 0:
                if _should_stop_chase_on_zero_shares(BUY_CODE, eff_avail, lim_px, eff_max_c, ch_fixed_td, slot["chase_rem_budget"]):
                    _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                return
            _log("独立四板尾盘补追触发! {0} last={1:.2f} ask1={2:.2f} | 限价={3:.2f} 股数={4}".format(
                BUY_CODE, last_px, ask1, lim_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                           "14:55独立四板尾盘补追 last={0:.2f}".format(last_px), tag=BUY_CHASE_TAG):
                _record_buy_order_sent(slot, lim_px, shares, _slot_batch_base_amt(slot))
                slot["limit_px"] = eff_lim
            else:
                _record_buy_send_err(slot, BUY_CODE)
            return
        if is_swap_rolling:
            if BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
                slot["done"] = True
                return
            cap_arg_td = raw_rem_budget if BUY_FIXED_SHARES == 0 else rem_max_cash
            shares, msg = _calc_buy_shares(BUY_CODE, eff_avail_now, lim_px, 1.0, cap_arg_td, 0)
            if rolling_rem_fixed > 0 and shares > 0:
                shares = _cap_rolling_fixed_shares(BUY_CODE, shares, rolling_rem_fixed)
            if shares <= 0:
                if slot.get("skip_warned_key") != "ZERO_SH_SWAP":
                    slot["skip_warned_key"] = "ZERO_SH_SWAP"
                    _log("SKIP 边卖边买TAIL_DIRECT {0}: {1}".format(BUY_CODE, msg))
                if fully_cleared and slot.get("swap_in_progress"):
                    slot["done"] = True
                return
            bnum_td = int(slot.get("swap_batch_cnt", 0)) + 1
            eff_b_td = min(eff_avail_now, cap_arg_td) if cap_arg_td > 0.0 else eff_avail_now
            _log("14:55尾盘联动换仓买入#{0}! {1} last={2:.2f} ask1={3:.2f} | 可用={4:.2f} 限价={5:.2f} 股数={6}".format(
                bnum_td, BUY_CODE, last_px, ask1, eff_avail_now, lim_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                           "14:55独立四板尾盘联动换仓#{0} last={1:.2f}".format(bnum_td, last_px), tag=BUY_TAG):
                _record_buy_order_sent(slot, lim_px, shares, slot["swap_batch_amt_base"])
                slot["pre_bury_shares"] = shares
                slot["pre_bury_budget"] = eff_b_td
                slot["limit_px"] = eff_lim
                if fully_cleared:
                    slot["swap_final_sent"] = True
                if DRY_RUN:
                    _finalize_dry_swap_batch(slot, fully_cleared, float(shares) * lim_px)
            else:
                _record_buy_send_err(slot, BUY_CODE)
            return
        shares, msg = _calc_buy_shares(BUY_CODE, avail, lim_px, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES)
        if shares <= 0:
            if slot.get("skip_warned_key") != "ZERO_SH":
                slot["skip_warned_key"] = "ZERO_SH"
                _log("SKIP TAIL_DIRECT {0}: {1}".format(BUY_CODE, msg))
            return
        eff_cr_td = 1.0 if BUY_FIXED_SHARES > 0 else min(1.0, _safe_pos_float(BUY_CASH_RATIO, 1.0))
        eff_budget_td = _safe_pos_float(avail, 0.0) * eff_cr_td
        if _safe_pos_float(BUY_MAX_CASH, 0.0) > 0.0:
            eff_budget_td = min(eff_budget_td, _safe_pos_float(BUY_MAX_CASH, 0.0))
        _log("独立四板尾盘直买触发! {0} last={1:.2f} ask1={2:.2f} | 限价={3:.2f} 股数={4}".format(
            BUY_CODE, last_px, ask1, lim_px, shares))
        if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                       "14:55独立四板空仓尾盘直买 last={0:.2f}".format(last_px), tag=BUY_TAG):
            _record_buy_order_sent(slot, lim_px, shares, 0.0)
            slot["pre_bury_shares"] = shares
            slot["pre_bury_budget"] = eff_budget_td
            slot["limit_px"] = eff_lim
        else:
            _record_buy_send_err(slot, BUY_CODE)


def _check_buy_basket(ContextInfo, hhmmss, cancel_hhmm):
    """P0.6+R2+R4: V23.0 第8策略反攻 Top 3 等权 1/N 并行独立状态机买入"""
    codes = _dedup_nonempty_codes(BUY_BASKET)
    if not codes:
        return

    raw_ticks = _get_ticks_safe(ContextInfo, codes) if hhmmss >= 92530 else {}
    ticks = {}
    for code in codes:
        tk_item = _get_fresh_tick_or_none(raw_ticks, code)
        if tk_item:
            ticks[code] = tk_item
    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        _check_buy_slot_health(ContextInfo, slot, code, hhmmss, cancel_hhmm, tk=_get_tick_dict(ticks, code), is_basket=True)
        if (not slot["sent"]) and (not slot["chase_pending"]) and (not slot["canceled"]) and (not slot["done"]) and hhmmss >= cancel_hhmm * 100:
            _try_cancel_timeout_buy(ContextInfo, slot, code, cancel_hhmm, hhmmss, "反攻篮子")

    if hhmmss >= cancel_hhmm * 100:
        return
    gate_open_b, fully_cleared_b, rolling_b = _evaluate_swap_gate(ContextInfo, hhmmss, None)
    if not gate_open_b:
        return
    if (not BUY_OPEN_PRE_BURY) and hhmmss < 93000:
        return
    has_prior_basket_swap = False
    if BUY_SWAP_INCREMENTAL and _has_swap_config() and (_G_STATE.get("swap_saw_old_pos") or _G_STATE.get("swap_prior_sold_today")):
        if any(_get_buy_slot(c, is_basket=True).get("swap_in_progress") for c in codes):
            has_prior_basket_swap = True
        elif not DRY_RUN:
            for c_chk in codes:
                has_ab_chk, ok_ab_chk = _has_order_with_statuses_safe(c_chk, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
                if not ok_ab_chk:
                    _log("WARN 查询柜台篮子换仓状态失败, 暂缓买入等待下秒重试: {0}".format(c_chk))
                    return
                if has_ab_chk:
                    has_prior_basket_swap = True
                    break
    if rolling_b or has_prior_basket_swap:
        _check_buy_basket_rolling(ContextInfo, codes, ticks, hhmmss, fully_cleared_b, rolling_b)
        return

    rem_legs = 0
    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        if (not DRY_RUN) and (not _is_buy_slot_busy(slot)):
            tot_new, _, pos_ok = _get_pos_volumes_safe(code)
            has_live_b, ord_ok1 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
            has_any_b, ord_ok2 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
            if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
                _log("WARN 查询柜台持仓/委托失败, 暂缓篮子买入防重单: {0}".format(code))
                return
            if has_live_b:
                rst = _inspect_buy_restart_state(code, BUY_TAG)
                if not rst["ok"]:
                    ok_pf, _pf_sh, pf_amt, _pf_tks = _inspect_buy_filled_progress(code, BUY_TAG)
                    if not ok_pf:
                        _log("WARN 查询柜台在途买单明细失败, 暂缓篮子接管等待下秒重试: {0}".format(code))
                        return
                else:
                    ok_pf, pf_amt = True, 0.0
                slot["sent"] = True
                slot["sent_ts"] = _trading_now_sec()
                if rst["ok"]:
                    _apply_live_buy_rst_meta(slot, rst)
                    if slot["committed_cash"] <= 0.0:
                        slot["committed_cash"] = rst["live_rem_commit"]
                        slot["committed_cash_gross"] = rst["live_rem_gross"]
                    pf_tot_b = rst["prior_amt"] + rst["live_partial_amt"]
                    if pf_tot_b > 0.0:
                        slot["pre_filled_amt"] = pf_tot_b
                        slot["pre_filled_reconciled"] = 0.0
                    _apply_basket_live_chase_from_rst(slot, rst, rst["prior_sh"])
                    _restore_pre_bury_slot_on_adopt(slot, code, rst, tk=_get_tick_dict(ticks, code), is_basket=True)
                else:
                    if slot["committed_cash"] <= 0.0:
                        slot["committed_cash"] = _inspect_live_buy_commit_cash(code, BUY_TAG)
                        slot["committed_cash_gross"] = slot["committed_cash"]
                    if ok_pf and pf_amt > 0.0:
                        slot["pre_filled_amt"] = pf_amt
                        slot["pre_filled_reconciled"] = 0.0
                _log("柜台防重单接管篮子在途买单: {0} 已有活跃委托".format(code))
            elif (not slot["chase_mode"]) and (has_any_b or tot_new > 0):
                if has_any_b:
                    ok_pf, _pf_sh, pf_amt, pf_tks = _inspect_buy_filled_progress(code, BUY_TAG)
                    if not ok_pf:
                        _log("WARN 查询柜台已成金额失败, 暂缓篮子防重单锁定等待下秒重试: {0}".format(code))
                        return
                    if pf_amt > 0.0:
                        slot["pre_filled_amt"] = pf_amt
                        slot["pre_filled_reconciled"] = 0.0
                    for k_b in pf_tks:
                        slot["handled_oids"][k_b] = True
                slot["sent"] = True
                slot["done"] = True
                _log("柜台防重单拦截(篮子): {0} 今日已有买入委托或已持仓".format(code))
        if not (slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"] or slot["chase_mode"]):
            rem_legs += 1

    if (not DRY_RUN) and _G_STATE["basket_ref_avail"] <= 0.0 and rem_legs == 0:
        adopted_commit = 0.0
        any_live_zero = False
        for c in codes:
            sl_a = _get_buy_slot(c, is_basket=True)
            if _is_buy_slot_committed(sl_a):
                cc_a = _safe_nonneg_float(sl_a.get("committed_cash"), 0.0)
                if cc_a <= 0.0 and (not sl_a["done"]):
                    any_live_zero = True
                adopted_commit += cc_a
        if adopted_commit > 0.0 and (not any_live_zero):
            _G_STATE["basket_ref_avail"] = _get_avail_cash() + adopted_commit

    has_actionable = any(not _is_buy_slot_busy(_get_buy_slot(c, is_basket=True)) for c in codes)
    if not has_actionable:
        return

    avail = _get_avail_cash()
    min_cash = _effective_min_cash()
    now_tb = _trading_now_sec()
    if _G_STATE["basket_total_budget"] <= 0.0 and rem_legs > 0:
        if not DRY_RUN:
            tot_thaw_need = 0.0
            thaw_slots = []
            for c in codes:
                sl_t = _get_buy_slot(c, is_basket=True)
                if (not sl_t["sent"]) and (not sl_t["done"]) and (not sl_t["canceled"]) and (not sl_t["chase_pending"]):
                    tn = _safe_pos_float(sl_t.get("retry_thaw_need"), 0.0)
                    if tn > 0.0:
                        if BUY_MAX_CASH > 0.0:
                            tn = min(tn, BUY_MAX_CASH / float(len(codes)))
                        tot_thaw_need += tn
                        thaw_slots.append(sl_t)
            if tot_thaw_need > 0.0:
                if avail < tot_thaw_need * 0.95:
                    waiting_any = False
                    for sl_t in thaw_slots:
                        if int(sl_t.get("retry_thaw_ts", 0)) == 0:
                            sl_t["retry_thaw_ts"] = now_tb
                            waiting_any = True
                        elif _elapsed_sec_safe(sl_t, "retry_thaw_ts", now_tb) < 5:
                            waiting_any = True
                    if waiting_any:
                        return
                for sl_t in thaw_slots:
                    sl_t["retry_thaw_need"] = 0.0
                    sl_t["retry_thaw_ts"] = 0
        eff_min = min_cash * (float(rem_legs) / float(len(codes)))
        if avail < eff_min:
            if not _G_STATE["wait_cash_logged"]:
                _G_STATE["wait_cash_logged"] = True
                _log("反攻篮子等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}".format(avail, eff_min))
            return
        already_committed = 0.0
        pre_filled_sum = 0.0
        for os_slot in _G_STATE["buy_basket"].values():
            if _is_buy_slot_committed(os_slot):
                already_committed += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
                pre_filled_sum += _safe_nonneg_float(os_slot.get("pre_filled_amt"), 0.0)
        if _G_STATE["basket_ref_avail"] <= 0.0:
            _G_STATE["basket_ref_avail"] = avail + already_committed
        orig_pool = _G_STATE["basket_ref_avail"] + pre_filled_sum
        target_pool = max(0.0, orig_pool * BUY_CASH_RATIO - already_committed - pre_filled_sum)
        if already_committed > 0.0 or pre_filled_sum > 0.0:
            cap_equal = orig_pool * BUY_CASH_RATIO * (float(rem_legs) / float(len(codes)))
            target_pool = min(target_pool, cap_equal)
        base_budget = min(avail, target_pool)
        if BUY_MAX_CASH > 0.0:
            cap_rem = BUY_MAX_CASH * (float(rem_legs) / float(len(codes)))
            base_budget = min(base_budget, cap_rem)
        _G_STATE["basket_total_budget"] = base_budget * (float(len(codes)) / float(rem_legs))

    slot_budget = _G_STATE["basket_total_budget"] / float(len(codes))

    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        if _is_buy_slot_busy(slot):
            continue

        cur_avail = _get_avail_cash()
        other_committed = 0.0
        for oc, os_slot in _G_STATE["buy_basket"].items():
            if oc != code and _is_buy_slot_committed(os_slot):
                other_committed += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
        ref_avail = _G_STATE["basket_ref_avail"] if _G_STATE["basket_ref_avail"] > 0.0 else cur_avail
        async_avail = max(0.0, ref_avail - other_committed)
        leg_cap = slot["chase_rem_budget"] if (slot["chase_mode"] and slot["chase_rem_budget"] > 0.0) else slot_budget
        if (not DRY_RUN) and _safe_pos_float(slot.get("retry_thaw_need"), 0.0) > 0.0:
            exp_leg_thaw = min(leg_cap, async_avail, slot["retry_thaw_need"])
            if _wait_buy_retry_thaw(slot, cur_avail, exp_leg_thaw * 0.95, now_tb):
                continue
        eff_avail = min(cur_avail, async_avail)
        eff_cash = min(leg_cap, eff_avail)

        open_ref, zt_px = _resolve_basket_buy_ref(code)
        tk = _get_tick_dict(ticks, code)
        _execute_open_direct_for_slot(
            ContextInfo, slot, code, open_ref, zt_px, BUY_BASKET_MAX_CHASE_PCT,
            eff_cash, 1.0, leg_cap, 0, hhmmss, tk, "反攻篮子",
            theoretical_cap=leg_cap
        )


def _drain_pending_freeze_via_drop(codes, exclude_code, drop_amt, frozen_infl, cleared_c6s, require_post_thresh=False):
    """扣除他单增量冻结后, 按可用资金骤降回溯核销同波他腿的 cash_freeze_pending 标记"""
    if drop_amt > 1.0:
        _kn, _ot, _ok = _calc_basket_frozen_breakdown(codes)
        if _ok:
            _prev_ot = _safe_nonneg_float(_G_STATE.get("basket_last_other_ord_frz"), _ot)
            drop_amt = max(0.0, drop_amt - max(0.0, _ot - _prev_ot))
            _G_STATE["basket_last_other_ord_frz"] = _ot
    if (not require_post_thresh) or (drop_amt > 1.0):
        for cp_leg in codes:
            if cp_leg == exclude_code:
                continue
            slp = _get_buy_slot(cp_leg, is_basket=True)
            if slp.get("cash_freeze_pending") and drop_amt > 0.0:
                pfap = _safe_nonneg_float(slp.get("pending_freeze_amt"), 0.0)
                if drop_amt >= pfap * 0.5:
                    drop_amt = max(0.0, drop_amt - pfap)
                    _reset_buy_cash_freeze_state(slp)
                    c6_p = _code6(cp_leg)
                    if c6_p:
                        cleared_c6s.add(c6_p)
                    frozen_infl += max(0.0, _safe_nonneg_float(slp.get("committed_cash"), 0.0) - _slot_batch_base_amt(slp))
    return frozen_infl


def _check_buy_basket_rolling(ContextInfo, codes, ticks, hhmmss, fully_cleared, rolling_active):
    """v2.4 边卖边买篮子滚动追加模式: 非重叠腿按1/N等权随回笼资金滚动买入, 重叠腿严格等旧仓清零"""
    if hhmmss < 93000:
        return
    for code_pre in codes:
        sl_pre = _get_buy_slot(code_pre, is_basket=True)
        if sl_pre["done"] or sl_pre["canceled"] or (not (sl_pre["sent"] or sl_pre["chase_pending"])):
            _reset_buy_cash_freeze_state(sl_pre)

    avail, frozen_q, avail_ok = _get_avail_and_frozen_safe()
    if avail_ok:
        _G_STATE["last_avail_cash"] = avail

    has_any_pending_frz = _has_any_pending_freeze(codes)
    cur_sold_tot = 0.0
    sold_tot_ok = False
    rem_frz_q = None
    now_dt_frz = datetime.now()
    known_nonpend_frz = 0.0
    other_ord_frz = 0.0
    known_pi_slack = 0.0
    other_pi_slack = 0.0
    cur_base_map = {}
    frz_brk_ok = False
    opaque_pre_shrink = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
    catchup_lag_amt = 0.0
    catchup_lag_fee = 0.0
    raw_rem_with_opaque = None
    if not DRY_RUN:
        known_nonpend_frz, other_ord_frz, known_pi_slack, other_pi_slack, cur_base_map, frz_brk_ok = _calc_basket_frozen_breakdown_ex(codes)
    defer_nopend_reset = False
    if (not DRY_RUN) and (frozen_q is not None) and (not has_any_pending_frz) and frz_brk_ok and (opaque_pre_shrink > 0.0):
        cu_pre = _G_STATE.get("basket_frz_catchup_c6s")
        ref_pre = _G_STATE.get("basket_frz_ref_base_map")
        if isinstance(cu_pre, set) and cu_pre and (frozen_q + 1.0 < known_nonpend_frz + other_ord_frz + opaque_pre_shrink):
            cu_m_pre, cu_ok_pre = _collect_live_buy_order_c6_map(cu_pre)
            ref_pre_chk = ref_pre if isinstance(ref_pre, dict) else {}
            if not cu_ok_pre:
                defer_nopend_reset = True
            else:
                still_pre = set()
                for ok_p, c6_p in cu_m_pre.items():
                    if ok_p in cur_base_map:
                        still_pre.add(c6_p)
                        if ok_p not in ref_pre_chk:
                            defer_nopend_reset = True
                if not defer_nopend_reset:
                    _G_STATE["basket_frz_catchup_c6s"] = still_pre
    if not has_any_pending_frz:
        _G_STATE["basket_pending_avail_drop"] = 0.0
    if (not DRY_RUN) and has_any_pending_frz:
        cur_sold_tot, sold_tot_ok = _get_total_sell_amt_safe()

    last_av_b = _safe_float(_G_STATE.get("basket_roll_last_avail"), -1.0)
    dropped = max(0.0, last_av_b - avail) if (avail_ok and last_av_b >= 0.0 and avail < last_av_b - 1.0) else 0.0
    prev_other_frz = _safe_nonneg_float(_G_STATE.get("basket_last_other_ord_frz"), other_ord_frz)
    new_other_ord_delta = max(0.0, other_ord_frz - prev_other_frz) if frz_brk_ok else 0.0
    dropped_adj = max(0.0, dropped - new_other_ord_delta)
    other_fee_slack = max(10.0, new_other_ord_delta * 0.003) if new_other_ord_delta > 0.0 else 0.0
    avail_drop_rem = max(0.0, dropped_adj - other_fee_slack)
    carry_avail_drop = _safe_nonneg_float(_G_STATE.get("basket_pending_avail_drop"), 0.0) if has_any_pending_frz else 0.0
    if carry_avail_drop > 0.0 and avail_ok and last_av_b >= 0.0 and avail > last_av_b + 1.0:
        last_sd_b = _safe_float(_G_STATE.get("basket_roll_last_sold_tot"), -1.0)
        if sold_tot_ok and last_sd_b >= 0.0:
            sd_gain_b = max(0.0, cur_sold_tot - last_sd_b)
            unexp_rebound = max(0.0, (avail - last_av_b) - sd_gain_b)
        else:
            unexp_rebound = max(0.0, avail - last_av_b)
        if unexp_rebound > 0.0:
            carry_avail_drop = max(0.0, carry_avail_drop - unexp_rebound)
    last_fz_clr = _G_STATE.get("basket_last_frozen_q")
    fz_gain_init = (float(frozen_q) - float(last_fz_clr)) if ((last_fz_clr is not None) and (frozen_q is not None)) else 0.0
    fz_headroom_init = (float(frozen_q) - (known_nonpend_frz + other_ord_frz)) if ((frozen_q is not None) and frz_brk_ok) else 0.0
    fz_gain_rem = fz_gain_init
    fz_headroom_rem = fz_headroom_init
    pend_pfa_init = _sum_pending_freeze_amt(codes)

    prev_max_sh_before = 0.0
    raw_rem_before_clear = 0.0
    shrink_ratchet_hit = False
    pend_drop_explain = 0.0
    if (not DRY_RUN) and (frozen_q is not None):
        if (not has_any_pending_frz) and (not defer_nopend_reset):
            if frz_brk_ok:
                _commit_basket_frz_baseline(
                    frozen_q, known_nonpend_frz, other_ord_frz, known_pi_slack, other_pi_slack, cur_base_map, clear_catchup=True
                )
        elif frz_brk_ok:
            cur_base_tot = known_nonpend_frz + other_ord_frz
            ref_map = _G_STATE.get("basket_frz_ref_base_map")
            if isinstance(ref_map, dict) and (len(ref_map) > 0 or _safe_nonneg_float(_G_STATE.get("basket_frz_ref_base"), 0.0) <= 0.0):
                new_ord_base = 0.0
                for ok_m, amt_m in cur_base_map.items():
                    prev_m = _safe_nonneg_float(ref_map.get(ok_m), 0.0)
                    if amt_m > prev_m:
                        new_ord_base += (amt_m - prev_m)
            else:
                ref_base = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_base"), 0.0)
                new_ord_base = max(0.0, cur_base_tot - ref_base)
            obs_rate = _G_STATE.get("basket_observed_fee_rate")
            new_fee_slack = 0.0
            if new_ord_base > 0.0:
                if obs_rate is None:
                    new_fee_slack = max(10.0, new_ord_base * 0.003)
                elif obs_rate > 0.0:
                    new_fee_slack = max(5.0, new_ord_base * min(0.003, float(obs_rate)))

            cur_pi_tot = known_pi_slack + other_pi_slack
            ref_pi = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0)
            new_pi = max(0.0, cur_pi_tot - ref_pi)
            prev_new_pi = _safe_nonneg_float(_G_STATE.get("basket_last_new_pi"), 0.0)
            d_new_pi = max(0.0, new_pi - prev_new_pi)
            pi_excess = 0.0
            if new_pi > 1.0:
                last_fz = _G_STATE.get("basket_last_frozen_q")
                last_bs = _safe_nonneg_float(_G_STATE.get("basket_last_known_base"), cur_base_tot)
                holds_pi = _G_STATE.get("basket_broker_holds_pi")
                if holds_pi is True:
                    pi_excess = new_pi
                elif last_fz is not None:
                    dfz = float(frozen_q) - float(last_fz)
                    dbase = cur_base_tot - last_bs
                    net_delta = dfz - dbase
                    chk_pi = d_new_pi
                    if chk_pi > 10.0 and abs(net_delta - chk_pi) <= max(10.0, chk_pi * 0.1):
                        _G_STATE["basket_broker_holds_pi"] = True
                        _G_STATE["basket_pi_false_streak"] = 0
                        pi_excess = new_pi
                    elif holds_pi is None and abs(net_delta) <= 1.0:
                        pf_streak = int(_G_STATE.get("basket_pi_false_streak", 0)) + 1
                        _G_STATE["basket_pi_false_streak"] = pf_streak
                        if pf_streak >= 2:
                            _G_STATE["basket_broker_holds_pi"] = False
            _G_STATE["basket_last_new_pi"] = new_pi

            catchup_c6s = _G_STATE.get("basket_frz_catchup_c6s")
            if isinstance(catchup_c6s, set) and catchup_c6s:
                cu_map, cu_ok = _collect_live_buy_order_c6_map(catchup_c6s)
                ref_map_chk = ref_map if isinstance(ref_map, dict) else {}
                if cu_ok:
                    still_cu = set()
                    for ok_cu, c6_cu in cu_map.items():
                        if ok_cu in cur_base_map:
                            still_cu.add(c6_cu)
                            if ok_cu not in ref_map_chk:
                                catchup_lag_amt += cur_base_map[ok_cu]
                    _G_STATE["basket_frz_catchup_c6s"] = still_cu
                else:
                    for ok_cu, amt_cu in cur_base_map.items():
                        if ok_cu not in ref_map_chk:
                            catchup_lag_amt += amt_cu

            if catchup_lag_amt > 0.0 and new_ord_base > 0.0 and new_fee_slack > 0.0:
                catchup_lag_fee = new_fee_slack * min(1.0, catchup_lag_amt / new_ord_base)
            raw_rem_with_opaque = max(0.0, frozen_q - known_nonpend_frz - other_ord_frz - new_fee_slack - pi_excess)
            raw_rem_before_clear = raw_rem_with_opaque
            opaque_ext = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
            shrink_thresh = max(0.0, opaque_ext - catchup_lag_amt - catchup_lag_fee)
            sh_ticks_prev = int(_G_STATE.get("basket_opaque_shrink_ticks", 0))
            if sh_ticks_prev >= 1 and (last_fz_clr is not None) and pend_pfa_init > 0.0:
                pend_drop_explain = min(pend_pfa_init, avail_drop_rem + carry_avail_drop, max(0.0, fz_gain_init), max(0.0, fz_headroom_init))
            if (
                (raw_rem_with_opaque < shrink_thresh - 1.0)
                or (frozen_q < opaque_ext - 1.0)
                or (sh_ticks_prev >= 1 and pend_drop_explain > 0.0 and (raw_rem_with_opaque - pend_drop_explain) < shrink_thresh - 1.0)
            ):
                sh_ticks = sh_ticks_prev + 1
                sh_dt = _G_STATE.get("basket_opaque_shrink_dt")
                if sh_dt is None:
                    sh_dt = now_dt_frz
                    _G_STATE["basket_opaque_shrink_dt"] = sh_dt
                sh_elap = (now_dt_frz - sh_dt).total_seconds()
                if sh_elap < 0.0:
                    sh_dt = now_dt_frz
                    _G_STATE["basket_opaque_shrink_dt"] = sh_dt
                    sh_elap = 0.0
                prev_max_sh_before = 0.0 if sh_ticks == 1 else _safe_nonneg_float(_G_STATE.get("basket_opaque_shrink_max_rem"), 0.0)
                max_rem = raw_rem_with_opaque if sh_ticks == 1 else max(prev_max_sh_before, raw_rem_with_opaque)
                _G_STATE["basket_opaque_shrink_ticks"] = sh_ticks
                _G_STATE["basket_opaque_shrink_max_rem"] = max_rem
                if sh_ticks >= 2 and sh_elap >= 0.9:
                    shrink_ratchet_hit = True
                    opaque_ext = min(opaque_ext, max_rem)
                    _G_STATE["basket_opaque_ext_frozen"] = opaque_ext
                    _reset_basket_opaque_shrink_state()
            else:
                _reset_basket_opaque_shrink_state()

            rem_frz_q = max(0.0, raw_rem_with_opaque - opaque_ext)

    shrink_thresh_clr = max(0.0, opaque_pre_shrink - catchup_lag_amt - catchup_lag_fee)
    cur_opaque_after_sh = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
    opaque_shrank_or_shrinking = (
        (raw_rem_with_opaque is not None)
        and (opaque_pre_shrink > 0.0)
        and (
            (raw_rem_with_opaque < shrink_thresh_clr - 1.0)
            or (frozen_q is not None and frozen_q < opaque_pre_shrink - 1.0)
            or (cur_opaque_after_sh < opaque_pre_shrink - 1.0)
            or (pend_drop_explain > 0.0 and (raw_rem_with_opaque - pend_drop_explain) < shrink_thresh_clr - 1.0)
        )
    )
    consumed_implied = 0.0
    any_cleared_frz = False
    any_cleared_via_drop = False
    cleared_via_drop_c6s = set()
    cleared_avail_frz_amt = 0.0
    for code_d in codes:
        sld = _get_buy_slot(code_d, is_basket=True)
        if not sld.get("cash_freeze_pending"):
            continue
        pfa = _safe_nonneg_float(sld.get("pending_freeze_amt"), 0.0)
        cleared_frz = False
        cleared_via_drop = False
        if rem_frz_q is not None:
            leg_batch_fill = 0.0
            if rem_frz_q < pfa * 0.5:
                rst_p = _inspect_buy_restart_state(code_d, BUY_TAG)
                if rst_p["ok"]:
                    leg_batch_fill = max(0.0, rst_p["prior_amt"] + rst_p["live_partial_amt"] - _slot_batch_base_amt(sld))
            rem_unfilled_frz = max(0.0, pfa - leg_batch_fill)
            need_drop_amt = max(pfa, rem_unfilled_frz)
            if (rem_unfilled_frz <= max(10.0, pfa * 0.05)) or (rem_unfilled_frz > 0.0 and rem_frz_q >= rem_unfilled_frz * 0.5):
                has_rem_match = (rem_unfilled_frz > 0.0 and rem_frz_q >= rem_unfilled_frz * 0.5)
                used_rem_q = min(rem_frz_q, rem_unfilled_frz) if has_rem_match else 0.0
                rem_frz_q = max(0.0, rem_frz_q - rem_unfilled_frz)
                raw_rem_with_opaque = max(0.0, raw_rem_with_opaque - used_rem_q)
                if avail_drop_rem >= need_drop_amt:
                    avail_drop_rem = max(0.0, avail_drop_rem - need_drop_amt)
                elif has_rem_match:
                    left_d = need_drop_amt - avail_drop_rem
                    avail_drop_rem = 0.0
                    carry_avail_drop = max(0.0, carry_avail_drop - left_d)
                else:
                    avail_drop_rem = 0.0
                fz_gain_rem = max(0.0, fz_gain_rem - used_rem_q)
                fz_headroom_rem = max(0.0, fz_headroom_rem - used_rem_q)
                cleared_frz = True
            elif (
                opaque_shrank_or_shrinking
                and raw_rem_with_opaque >= max(10.0, rem_unfilled_frz * 0.5)
                and (
                    (avail_drop_rem >= pfa * 0.5 and avail_drop_rem > 0.0)
                    or (
                        carry_avail_drop > 0.0
                        and (avail_drop_rem + carry_avail_drop) >= pfa * 0.5
                        and (last_fz_clr is not None)
                        and (fz_gain_rem >= rem_unfilled_frz * 0.5 - 1.0)
                        and (fz_headroom_rem >= rem_unfilled_frz * 0.5 - 1.0)
                    )
                )
            ):
                if avail_drop_rem >= need_drop_amt:
                    avail_drop_rem = max(0.0, avail_drop_rem - need_drop_amt)
                else:
                    left_d = need_drop_amt - avail_drop_rem
                    avail_drop_rem = 0.0
                    carry_avail_drop = max(0.0, carry_avail_drop - left_d)
                raw_rem_with_opaque = max(0.0, raw_rem_with_opaque - rem_unfilled_frz)
                rem_frz_q = max(0.0, rem_frz_q - rem_unfilled_frz)
                fz_gain_rem = max(0.0, fz_gain_rem - rem_unfilled_frz)
                fz_headroom_rem = max(0.0, fz_headroom_rem - rem_unfilled_frz)
                cleared_avail_frz_amt += rem_unfilled_frz
                cleared_frz = True
                cleared_via_drop = True
        elif avail_ok and dropped_adj >= pfa * 0.5 and dropped_adj > 0.0:
            dropped_adj = max(0.0, dropped_adj - pfa)
            cleared_frz = True
            cleared_via_drop = True
        if (not cleared_frz) and avail_ok and sold_tot_ok:
            ref_av_f = _safe_nonneg_float(sld.get("freeze_ref_avail"), avail)
            ref_sd_f = _safe_nonneg_float(sld.get("freeze_ref_sold"), cur_sold_tot)
            sold_delta = max(0.0, cur_sold_tot - ref_sd_f)
            implied_frz = max(0.0, ((ref_av_f + sold_delta) - avail) - consumed_implied)
            if sold_delta > 1.0 and implied_frz >= pfa * 0.5:
                consumed_implied += pfa
                sld["cash_freeze_lag_ticks"] = int(sld.get("cash_freeze_lag_ticks", 0)) + 1
                start_dt = sld.get("cash_freeze_lag_start_dt")
                if start_dt is None:
                    sld["cash_freeze_lag_start_dt"] = now_dt_frz
                    start_dt = now_dt_frz
                elapsed_frz_s = (now_dt_frz - start_dt).total_seconds()
                if elapsed_frz_s < 0.0:
                    sld["cash_freeze_lag_start_dt"] = now_dt_frz
                    elapsed_frz_s = 0.0
                if sld["cash_freeze_lag_ticks"] >= 2 and elapsed_frz_s >= 0.9:
                    cleared_frz = True
                    cleared_via_drop = True
            else:
                sld["cash_freeze_lag_ticks"] = 0
                sld["cash_freeze_lag_start_dt"] = None
        if cleared_frz:
            _reset_buy_cash_freeze_state(sld)
            any_cleared_frz = True
            if cleared_via_drop:
                any_cleared_via_drop = True
                c6_dv = _code6(code_d)
                if c6_dv:
                    cleared_via_drop_c6s.add(c6_dv)

    if not DRY_RUN:
        rem_pend_pfa = _sum_pending_freeze_amt(codes)
        _G_STATE["basket_pending_avail_drop"] = min(rem_pend_pfa, avail_drop_rem + carry_avail_drop) if rem_pend_pfa > 0.0 else 0.0

    if cleared_avail_frz_amt > 0.0:
        prev_max_sh = _safe_nonneg_float(_G_STATE.get("basket_opaque_shrink_max_rem"), 0.0)
        _G_STATE["basket_opaque_shrink_max_rem"] = max(0.0, prev_max_sh - cleared_avail_frz_amt)
        cur_opq_now = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
        if shrink_ratchet_hit or (cur_opq_now < opaque_pre_shrink - 1.0):
            if (
                (last_fz_clr is not None)
                and (frozen_q is not None)
                and (fz_gain_init >= cleared_avail_frz_amt * 0.5 - 1.0)
                and (fz_headroom_init >= cleared_avail_frz_amt * 0.5 - 1.0)
            ):
                if shrink_ratchet_hit:
                    adj_max_rem = max(prev_max_sh_before, max(0.0, raw_rem_before_clear - cleared_avail_frz_amt))
                    _G_STATE["basket_opaque_ext_frozen"] = min(opaque_pre_shrink, adj_max_rem)
                else:
                    _G_STATE["basket_opaque_ext_frozen"] = max(0.0, cur_opq_now - cleared_avail_frz_amt)

    if (not DRY_RUN) and any_cleared_frz and (frozen_q is not None):
        ok_sync_start = _sync_basket_frz_baseline_after_clear(
            codes, frozen_q, cur_base_map, known_pi_slack,
            require_frz_catchup=any_cleared_via_drop,
        )
        if (not ok_sync_start) and cleared_via_drop_c6s:
            cu_s = _G_STATE.get("basket_frz_catchup_c6s")
            if not isinstance(cu_s, set):
                cu_s = set()
                _G_STATE["basket_frz_catchup_c6s"] = cu_s
            cu_s.update(cleared_via_drop_c6s)

    sell_c6s = _get_sell_c6_set()
    n_legs = float(len(codes))
    any_inflight = False
    cum_filled_sum = 0.0
    leg_cur_inf = {}
    for code in codes:
        sl = _get_buy_slot(code, is_basket=True)
        if not (sl["sent"] or sl["chase_pending"]):
            _reset_buy_cash_freeze_state(sl)
        if (not DRY_RUN) and (not _is_buy_slot_busy(sl)):
            tot_new, _, pos_ok = _get_pos_volumes_safe(code)
            has_live_b, ord_ok1 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
            has_any_b, ord_ok2 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
            if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
                return
            if has_live_b:
                rst = _inspect_buy_restart_state(code, BUY_TAG)
                if not rst["ok"]:
                    _log("WARN 查询柜台滚动在途买单失败, 暂缓接管等待下秒重试: {0}".format(code))
                    return
                sl["sent"] = True
                sl["sent_ts"] = _trading_now_sec()
                sl["swap_in_progress"] = True
                _apply_live_buy_rst_meta(sl, rst)
                p_sh = rst["prior_sh"]
                p_amt = rst["prior_amt"]
                if p_sh > 0 and tot_new > (p_sh + rst["live_partial_sh"]):
                    p_sh = max(p_sh, tot_new - rst["live_partial_sh"])
                if p_sh > 0 or p_amt > 0.0:
                    _apply_swap_prior_to_slot(sl, p_sh, p_amt, rst["prior_batch_cnt"])
                if sl["committed_cash"] <= 0.0:
                    sl["committed_cash"] = p_amt + rst["live_partial_amt"] + rst["live_rem_commit"]
                    sl["committed_cash_gross"] = p_amt + rst["live_partial_amt"] + rst["live_rem_gross"]
                _apply_basket_live_chase_from_rst(sl, rst, p_sh)
                _restore_pre_bury_slot_on_adopt(sl, code, rst, tk=_get_tick_dict(ticks, code), is_basket=True)
            elif (not sl["chase_mode"]) and (not sl["swap_in_progress"]) and has_any_b:
                rst = _inspect_buy_restart_state(code, BUY_TAG)
                if not rst["ok"]:
                    _log("WARN 查询柜台滚动已成买单失败, 暂缓下单防重单: {0}".format(code))
                    return
                if rst["prior_amt"] > 0.0:
                    for k in rst["term_keys"]:
                        sl["handled_oids"][k] = True
                    cum_r = max(rst["prior_sh"], tot_new)
                    _apply_swap_prior_to_slot(sl, cum_r, rst["prior_amt"], rst["prior_batch_cnt"])
                    sl["committed_cash"] = rst["prior_amt"]
                    sl["committed_cash_gross"] = rst["prior_amt"]
                    sl["swap_in_progress"] = True
                    if rst["has_chase_tag"]:
                        sl["chase_used"] = True
        is_leg_inflight = (sl["sent"] or sl["chase_pending"]) and (not sl["done"]) and (not sl["canceled"])
        sl_filled_base = _slot_cum_filled_amt(sl)
        cur_inf_i = max(0.0, _safe_nonneg_float(sl.get("committed_cash"), 0.0) - _slot_batch_base_amt(sl)) if is_leg_inflight else 0.0
        if is_leg_inflight:
            any_inflight = True
            if (not DRY_RUN) and sl.get("chase_pending"):
                rst_cp = _inspect_buy_restart_state(code, BUY_TAG)
                if rst_cp["ok"] and rst_cp.get("stock_orders", 0) > 0:
                    sl_filled_base = max(sl_filled_base, rst_cp["prior_amt"] + rst_cp["live_partial_amt"])
                    cur_inf_i = rst_cp["live_rem_commit"]
        cum_filled_sum += sl_filled_base
        leg_cur_inf[code] = cur_inf_i

    infl_c = 0.0
    unfrozen_infl = 0.0
    any_thaw_or_err = any_inflight
    for code in codes:
        sl_i = _get_buy_slot(code, is_basket=True)
        if (sl_i["sent"] or sl_i["chase_pending"]) and (not sl_i["done"]) and (not sl_i["canceled"]):
            cur_inf = leg_cur_inf.get(code, 0.0)
            infl_c += cur_inf
            if sl_i.get("cash_freeze_pending"):
                unfrozen_infl += cur_inf
        if (not sl_i["done"]) and (not sl_i["canceled"]) and (_safe_pos_float(sl_i.get("retry_thaw_need"), 0.0) > 0.0 or sl_i.get("order_error_pending")):
            any_thaw_or_err = True
    frozen_infl = max(0.0, infl_c - unfrozen_infl)
    _G_STATE["basket_wave_ref_avail"] = avail + frozen_infl

    dry_spent_sum = sum(_safe_nonneg_float(_get_buy_slot(c, is_basket=True).get("dry_swap_spent"), 0.0) for c in codes)
    total_pool = avail if DRY_RUN else (avail + cum_filled_sum + frozen_infl)
    allowed_tot = total_pool * BUY_CASH_RATIO
    if BUY_MAX_CASH > 0.0:
        allowed_tot = min(allowed_tot, BUY_MAX_CASH)
    target_per_leg = allowed_tot / n_legs
    ratio_adj = BUY_CASH_RATIO if BUY_CASH_RATIO >= 0.95 else 0.995
    slice_gate = (BUY_SWAP_MIN_SLICE_CASH if rolling_active else min(BUY_SWAP_MIN_SLICE_CASH, 5000.0)) * ratio_adj
    if BUY_MAX_CASH > 0.0:
        slice_gate = min(slice_gate, (BUY_MAX_CASH / n_legs) * 0.95)
    now_tbr = _trading_now_sec()
    late_cleared_c6 = set()

    for code in codes:
        sl = _get_buy_slot(code, is_basket=True)
        if _is_buy_slot_busy(sl):
            continue
        if rolling_active and (_code6(code) in sell_c6s):
            continue
        if int(sl.get("swap_batch_cnt", 0)) >= 8:
            sl["done"] = True
            continue
        leg_spent = _safe_nonneg_float(sl.get("dry_swap_spent"), 0.0) if DRY_RUN else _slot_cum_filled_amt(sl)
        leg_rem = max(0.0, target_per_leg - leg_spent)
        if (not DRY_RUN) and _safe_pos_float(sl.get("retry_thaw_need"), 0.0) > 0.0:
            exp_leg_thaw = min(max(leg_rem, slice_gate), sl["retry_thaw_need"])
            if BUY_MAX_CASH > 0.0:
                exp_leg_thaw = min(exp_leg_thaw, BUY_MAX_CASH / n_legs)
            if _wait_buy_retry_thaw(sl, _get_avail_cash(), exp_leg_thaw * 0.95, now_tbr):
                continue
        cur_avail = _get_avail_cash()
        eff_cur = max(0.0, cur_avail - dry_spent_sum) if DRY_RUN else cur_avail
        other_c = 0.0
        for oc in codes:
            if oc != code:
                osl = _get_buy_slot(oc, is_basket=True)
                if (osl["sent"] or osl["chase_pending"]) and (not osl["done"]) and (not osl["canceled"]):
                    other_c += leg_cur_inf.get(oc, 0.0)
        async_avail = max(0.0, _G_STATE["basket_wave_ref_avail"] - other_c)
        eff_cash = min(leg_rem, eff_cur, async_avail)

        if rolling_active and int(sl.get("swap_batch_cnt", 0)) == 0:
            init_bought_ref = _safe_nonneg_float(_G_STATE.get("init_prior_bought_amt"), 0.0) + _safe_nonneg_float(_G_STATE.get("init_live_buy_commit"), 0.0)
            wave_pool = _G_STATE["basket_wave_ref_avail"] if DRY_RUN else (_G_STATE["basket_wave_ref_avail"] + cum_filled_sum)
            wave_recycled = (wave_pool - (_G_STATE["init_avail_cash"] + init_bought_ref)) + _safe_nonneg_float(_G_STATE.get("init_prior_sold_amt"), 0.0)
            if wave_recycled < BUY_SWAP_MIN_SLICE_CASH - 1e-6:
                continue
        if eff_cash < slice_gate - 1e-6:
            if fully_cleared and (sl.get("swap_in_progress") or sl.get("chase_mode")) and (not any_thaw_or_err):
                sl["done"] = True
            continue

        open_ref, zt_px = _resolve_basket_buy_ref(code)
        tk = _get_tick_dict(ticks, code)
        if not isinstance(tk, dict):
            continue
        sl["swap_in_progress"] = True
        pre_av_send = cur_avail
        if (not DRY_RUN) and _G_STATE["basket_wave_ref_avail"] > 0.0:
            inter_drop = max(0.0, (_G_STATE["basket_wave_ref_avail"] - frozen_infl) - pre_av_send)
            if inter_drop > 1.0:
                inter_cleared_c6 = set()
                frozen_infl = _drain_pending_freeze_via_drop(codes, code, inter_drop, frozen_infl, inter_cleared_c6, require_post_thresh=False)
                _G_STATE["basket_wave_ref_avail"] = pre_av_send + frozen_infl
                if inter_cleared_c6:
                    any_pend_inter = _has_any_pending_freeze(codes)
                    _av_i, _frz_i, _ok_fi = _get_avail_and_frozen_safe()
                    if _ok_fi and (_frz_i is not None):
                        ok_sync_i = _sync_basket_frz_baseline_after_clear(
                            codes, _frz_i, cur_base_map, known_pi_slack,
                            only_c6_set=(None if not any_pend_inter else inter_cleared_c6),
                            require_frz_catchup=True,
                        )
                        if ok_sync_i:
                            if not any_pend_inter:
                                cur_base_map = dict(_G_STATE.get("basket_frz_ref_base_map") or {})
                                known_pi_slack = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0)
                            else:
                                for _ok_k, _ok_v in (_G_STATE.get("basket_frz_ref_base_map") or {}).items():
                                    if _ok_k not in cur_base_map:
                                        cur_base_map[_ok_k] = _ok_v
                        else:
                            late_cleared_c6.update(inter_cleared_c6)
                    else:
                        late_cleared_c6.update(inter_cleared_c6)

        ok_b = _execute_open_direct_for_slot(
            ContextInfo, sl, code, open_ref, zt_px, BUY_BASKET_MAX_CHASE_PCT,
            eff_cash, 1.0, leg_rem, 0, hhmmss, tk, "边卖边买篮子#{0}".format(int(sl.get("swap_batch_cnt", 0)) + 1),
            strict_no_pullback=True
        )
        if ok_b:
            sl["pre_bury_shares"] = 0
            sl["pre_bury_budget"] = 0.0
            if not DRY_RUN:
                any_thaw_or_err = True
                post_av_send = _get_avail_cash()
                base_in_slot = _slot_batch_base_amt(sl)
                ord_com = max(0.0, _safe_nonneg_float(sl.get("committed_cash"), 0.0) - base_in_slot)
                ord_gross_s = max(0.0, _safe_nonneg_float(sl.get("committed_cash_gross"), 0.0) - base_in_slot)
                leg_cur_inf[code] = ord_com
                send_drop = pre_av_send - post_av_send
                if send_drop < ord_com * 0.5:
                    sl["cash_freeze_pending"] = True
                    sl["pending_freeze_amt"] = ord_com
                    sl["freeze_ref_avail"] = post_av_send
                    sd_now, sd_ok_now = _get_total_sell_amt_safe()
                    sl["freeze_ref_sold"] = sd_now if sd_ok_now else 0.0
                    sl["cash_freeze_lag_ticks"] = 0
                    sl["cash_freeze_lag_start_dt"] = None
                    _G_STATE["basket_wave_ref_avail"] = max(0.0, _G_STATE["basket_wave_ref_avail"])
                else:
                    _reset_buy_cash_freeze_state(sl)
                    frozen_infl += ord_com
                    extra_drop = max(0.0, send_drop - ord_com)
                    other_pend_pfas = [
                        _safe_nonneg_float(_get_buy_slot(oc_p, is_basket=True).get("pending_freeze_amt"), 0.0)
                        for oc_p in codes
                        if (oc_p != code) and _get_buy_slot(oc_p, is_basket=True).get("cash_freeze_pending")
                    ]
                    if ord_gross_s > 0.0 and send_drop >= ord_gross_s - 1.0:
                        fee_d = max(0.0, send_drop - ord_gross_s)
                        if (not other_pend_pfas) or (min(other_pend_pfas) > 2.0 and fee_d < min(other_pend_pfas) * 0.5 - 1.0):
                            if fee_d <= 1.0:
                                _G_STATE["basket_observed_fee_rate"] = 0.0
                            elif fee_d <= max(15.0, ord_gross_s * 0.005):
                                _G_STATE["basket_observed_fee_rate"] = min(0.003, fee_d / ord_gross_s) if ord_gross_s >= 5000.0 else 0.003
                    if extra_drop > 1.0:
                        frozen_infl = _drain_pending_freeze_via_drop(codes, code, extra_drop, frozen_infl, late_cleared_c6, require_post_thresh=True)
                    _G_STATE["basket_wave_ref_avail"] = post_av_send + frozen_infl
            if fully_cleared:
                sl["swap_final_sent"] = True
            if DRY_RUN:
                add_dry = _safe_nonneg_float(sl.get("committed_cash"), 0.0)
                dry_spent_sum += add_dry
                _finalize_dry_swap_batch(sl, fully_cleared, add_dry)
        elif fully_cleared and sl.get("swap_in_progress") and (not any_thaw_or_err):
            lim_chk_b = _calc_cage_buy_px(tk, zt_px)
            sh_chk_b, _ = _calc_buy_shares(code, eff_cash, lim_chk_b, 1.0, leg_rem, 0)
            if sh_chk_b <= 0:
                sl["done"] = True

    if not DRY_RUN:
        _sync_rolling_basket_eod(codes, late_cleared_c6, cur_base_map, known_pi_slack)


def _sync_rolling_basket_eod(codes, late_cleared_c6, cur_base_map, known_pi_slack):
    av_end, frz_end, ok_end = _get_avail_and_frozen_safe()
    _G_STATE["basket_roll_last_avail"] = av_end if ok_end else -1.0
    if ok_end and (_safe_nonneg_float(_G_STATE.get("basket_pending_avail_drop"), 0.0) > 0.0):
        sd_end, sd_ok_end = _get_total_sell_amt_safe()
        _G_STATE["basket_roll_last_sold_tot"] = sd_end if sd_ok_end else -1.0
    else:
        _G_STATE["basket_roll_last_sold_tot"] = -1.0
    cu_set_end = _G_STATE.get("basket_frz_catchup_c6s")
    if not isinstance(cu_set_end, set):
        cu_set_end = set()
        _G_STATE["basket_frz_catchup_c6s"] = cu_set_end
    sync_c6s_end = set(late_cleared_c6) | cu_set_end
    if sync_c6s_end and ok_end and (frz_end is not None):
        any_pend_end = _has_any_pending_freeze(codes)
        prev_map_end = cur_base_map
        cu_map_ready = True
        if cu_set_end and any_pend_end:
            cu_key_map, cu_ok_end = _collect_live_buy_order_c6_map(cu_set_end)
            if cu_ok_end:
                prev_map_end = {k_m: v_m for k_m, v_m in cur_base_map.items() if k_m not in cu_key_map}
            else:
                cu_map_ready = False
        ok_sync_end = cu_map_ready and _sync_basket_frz_baseline_after_clear(
            codes, frz_end, prev_map_end, known_pi_slack,
            only_c6_set=(None if not any_pend_end else sync_c6s_end),
            require_frz_catchup=True,
        )
        if ok_sync_end:
            _G_STATE["basket_frz_catchup_c6s"] = set()
        else:
            _G_STATE["basket_frz_catchup_c6s"] = sync_c6s_end
    elif late_cleared_c6:
        cu_set_end.update(late_cleared_c6)
    kn_e, ot_e, kpi_e, opi_e, ok_e = _calc_basket_frozen_breakdown_detail(codes)
    _G_STATE["basket_last_frozen_q"] = frz_end if (ok_end and ok_e) else None
    if ok_e:
        _G_STATE["basket_last_other_ord_frz"] = ot_e
        _G_STATE["basket_last_known_base"] = kn_e + ot_e
        if any(_get_buy_slot(c_f, is_basket=True).get("cash_freeze_pending") for c_f in codes):
            _G_STATE["basket_last_new_pi"] = max(0.0, (kpi_e + opi_e) - _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0))


def _check_buy(ContextInfo, hhmmss):
    if BUY_MODE == "NONE":
        return
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    if BUY_MODE == "BASKET":
        _check_buy_basket(ContextInfo, hhmmss, cancel_hhmm)
    elif BUY_CODE:
        _check_buy_single(ContextInfo, hhmmss, cancel_hhmm)

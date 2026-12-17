# -*- coding: utf-8 -*-
"""
MODULE 03: 统一账本与对账层 (DEAL累加/重启还原/资金守恒/篮子冻结拆解/换仓门禁)
依赖: 01_config_and_state, 01b_v25_autojson, 02_broker_and_clock
"""
# === MODULE_HEADER_END ===

def _lookup_buy_deal_amt_by_oid(c6, tag_filter):
    deal_map = {}
    try:
        deals = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if not isinstance(deals, (list, tuple)):
            return deal_map
        for d in deals:
            if _code6(getattr(d, "m_strInstrumentID", "")) != c6 or _is_sell_row(d):
                continue
            d_rem = str(getattr(d, "m_strRemark", "") or getattr(d, "m_strOrderRemark", "") or "").strip()
            if tag_filter and d_rem and (tag_filter not in d_rem):
                continue
            oid = str(getattr(d, "m_strOrderSysID", "") or getattr(d, "m_strOrderID", "") or "").strip()
            if not oid:
                continue
            ta = _safe_pos_float(getattr(d, "m_dTradeAmount", 0.0), 0.0)
            if ta <= 0.0:
                dv = max(0, _safe_int(getattr(d, "m_nVolume", 0), 0))
                dp = _safe_pos_float(getattr(d, "m_dPrice", 0.0), 0.0)
                if dv > 0 and dp > 0.0:
                    ta = float(dv) * dp
            if ta > 0.0:
                deal_map[oid] = deal_map.get(oid, 0.0) + ta
    except Exception:
        pass
    return deal_map


def _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, fallback_px=0.0):
    """按 TradeAmount -> vt*TradedPrice -> DEAL合同号累加 -> vt*LimitPrice/fallback 依次还原成交额"""
    ta = _safe_pos_float(getattr(o, "m_dTradeAmount", 0.0), 0.0)
    if ta > 0.0:
        return ta
    tp = _safe_pos_float(getattr(o, "m_dTradedPrice", 0.0), 0.0)
    if tp > 0.0:
        return float(vt) * tp
    oid = str(getattr(o, "m_strOrderSysID", "") or getattr(o, "m_strOrderID", "") or "").strip()
    if oid:
        if deal_cache.get("map") is None:
            deal_cache["map"] = _lookup_buy_deal_amt_by_oid(c6, tag_filter)
        d_amt = _safe_pos_float(deal_cache["map"].get(oid), 0.0)
        if d_amt > 0.0:
            return d_amt
    lpx_f = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0) or _safe_pos_float(fallback_px, 0.0)
    return float(vt) * lpx_f


def _inspect_buy_filled_progress(stock_code, tag_filter, fallback_px=0.0):
    """查询买单累计已成交股数/金额及全部终结oid, 返回 (ok, filled_shares, filled_amt, terminal_keys)"""
    c6 = _code6(stock_code)
    filled_shares = 0
    filled_amt = 0.0
    term_keys = []
    deal_cache = {"map": None}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (False, 0, 0.0, [])
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in (53, 54, 56, 57):
                term_keys.append(_order_key(o, idx))
            if status in (52, 53, 55, 56):
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                if vt > 0:
                    filled_shares += vt
                    filled_amt += _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, fallback_px)
        return (True, filled_shares, filled_amt, term_keys)
    except Exception as e:
        _log("ERR _inspect_buy_filled_progress: {0}".format(e))
        return (False, 0, 0.0, [])


def _inspect_live_buy_order_meta(stock_code, tag_filter):
    """查询在途未终结买单的 (commit_cash, limit_px, orig_shares), 用于重启接管"""
    c6 = _code6(stock_code)
    tot_cash = 0.0
    lim_px = 0.0
    orig_sh = 0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (0.0, 0.0, 0)
        for o in orders:
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
            traded = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
            rem = max(0, orig - traded)
            lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
            if lpx > 0.0 and lim_px <= 0.0:
                lim_px = _round2(lpx)
            if orig > 0 and orig_sh <= 0:
                orig_sh = orig
            if rem > 0 and lpx > 0.0:
                tot_cash += _calc_order_commit_cash(rem, lpx)
    except Exception:
        return (0.0, 0.0, 0)
    return (tot_cash, lim_px, orig_sh)


def _inspect_live_buy_commit_cash(stock_code, tag_filter):
    """查询柜台现有在途未终结买单的预计占用资金(用于重启接管时对齐 basket_ref_avail)"""
    tot_cash, _lim_px, _orig_sh = _inspect_live_buy_order_meta(stock_code, tag_filter)
    return tot_cash


def _inspect_buy_restart_state(stock_code, tag_filter):
    """重启接管专用: 精确拆分已完成批次(53/56)与当前在途委托(含55部成/补追标记), 防止滚仓重算与57/chase错位"""
    c6 = _code6(stock_code)
    res = {
        "ok": False,
        "total_orders": 0,
        "stock_orders": 0,
        "prior_sh": 0,
        "prior_amt": 0.0,
        "prior_batch_cnt": 0,
        "term_keys": [],
        "live_partial_sh": 0,
        "live_partial_amt": 0.0,
        "live_rem_commit": 0.0,
        "live_rem_gross": 0.0,
        "live_lim_px": 0.0,
        "live_orig_sh": 0,
        "live_rem_sh": 0,
        "live_pre_0930": False,
        "has_chase_tag": False,
        "live_is_chase": False,
    }
    cnt_56_plain = 0
    cnt_53_plain = 0
    cnt_53_pre_ch = 0
    cnt_53_post_ch = 0
    cnt_ch_filled = 0
    seen_ch_ord = False
    deal_cache = {"map": None}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return res
        res["ok"] = True
        res["total_orders"] = len(orders)
        matched_rows = []
        all_have_ts = True
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            rem_str = _order_remark(o)
            if tag_filter and (tag_filter not in rem_str):
                continue
            has_ts, ts_k = _parse_order_insert_ts(o)
            if not has_ts:
                all_have_ts = False
            matched_rows.append((ts_k, idx, o, rem_str, has_ts))
        res["stock_orders"] = len(matched_rows)
        if all_have_ts and len(matched_rows) > 1:
            matched_rows.sort(key=lambda it: (it[0], it[1]))
        for _ts_k, idx, o, rem_str, has_ts in matched_rows:
            is_ch_ord = (BUY_CHASE_TAG in rem_str)
            if is_ch_ord:
                res["has_chase_tag"] = True
                seen_ch_ord = True
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in (53, 54, 56, 57):
                res["term_keys"].append(_order_key(o, idx))
            if status in (53, 56):
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                if vt > 0:
                    res["prior_sh"] += vt
                    if is_ch_ord:
                        cnt_ch_filled += 1
                    elif status == 56:
                        cnt_56_plain += 1
                    else:
                        cnt_53_plain += 1
                        if seen_ch_ord:
                            cnt_53_post_ch += 1
                        else:
                            cnt_53_pre_ch += 1
                    res["prior_amt"] += _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, 0.0)
            elif status in _ACTIVE_OR_UNKNOWN_STATUSES:
                if is_ch_ord:
                    res["live_is_chase"] = True
                else:
                    if (has_ts and _ts_k[1] < 34200) or ((not has_ts) and _hhmmss_int() < 93000):
                        res["live_pre_0930"] = True
                orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                rem = max(0, orig - vt)
                if rem > 0:
                    res["live_rem_sh"] += rem
                lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
                if lpx > 0.0 and res["live_lim_px"] <= 0.0:
                    res["live_lim_px"] = _round2(lpx)
                if orig > 0 and res["live_orig_sh"] <= 0:
                    res["live_orig_sh"] = orig
                if vt > 0:
                    res["live_partial_sh"] += vt
                    res["live_partial_amt"] += _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, 0.0)
                if rem > 0 and lpx > 0.0:
                    res["live_rem_commit"] += _calc_order_commit_cash(rem, lpx)
                    res["live_rem_gross"] += float(rem) * _round2(lpx)
        if res["has_chase_tag"]:
            ch_bat = 1 if cnt_ch_filled > 0 else 0
            pre_53_adj = max(0, cnt_53_pre_ch - 1) if (cnt_ch_filled > 0 or res["live_is_chase"]) else cnt_53_pre_ch
            res["prior_batch_cnt"] = cnt_56_plain + ch_bat + pre_53_adj + cnt_53_post_ch
        else:
            res["prior_batch_cnt"] = cnt_56_plain + cnt_53_plain
    except Exception as e:
        _log("ERR _inspect_buy_restart_state: {0}".format(e))
        res["ok"] = False
    return res


def _reset_buy_cash_freeze_state(slot):
    slot["cash_freeze_pending"] = False
    slot["pending_freeze_amt"] = 0.0
    slot["cash_freeze_lag_ticks"] = 0
    slot["cash_freeze_lag_start_dt"] = None


def _slot_batch_base_amt(sl):
    return _safe_nonneg_float(sl.get("swap_batch_amt_base"), 0.0) + (
        _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) if sl.get("chase_mode") else 0.0
    )


def _slot_cum_filled_amt(sl):
    return _safe_nonneg_float(sl.get("swap_filled_amt"), 0.0) + (
        _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) if sl.get("chase_mode") else 0.0
    )


def _reconcile_pre_filled_amt(slot, paid_amt):
    pf = _safe_nonneg_float(slot.get("pre_filled_amt"), 0.0)
    pa = _safe_nonneg_float(paid_amt, 0.0)
    rec = _safe_nonneg_float(slot.get("pre_filled_reconciled"), 0.0)
    inc = max(0.0, pa - rec)
    if pf > 0.0 and inc > 0.0:
        rem = pf - inc
        new_pf = 0.0 if rem <= 1e-6 else rem
        delta = pf - new_pf
        slot["pre_filled_amt"] = new_pf
        slot["pre_filled_reconciled"] = rec + delta
        if _G_STATE.get("basket_ref_avail", 0.0) > 0.0:
            _G_STATE["basket_ref_avail"] += delta


def _finalize_buy_slot_stop(slot, terminal_key="done", stock_code=None):
    base_c = _slot_batch_base_amt(slot)
    if (not DRY_RUN) and stock_code:
        ok_f, f_sh, f_amt, _tks_f = _inspect_buy_filled_progress(
            stock_code, BUY_TAG, _safe_pos_float(slot.get("pre_bury_px"), 0.0)
        )
        if ok_f and f_amt > base_c:
            base_c = f_amt
            if slot.get("chase_mode"):
                prev_sw_b = _safe_nonneg_float(slot.get("swap_batch_amt_base"), 0.0)
                slot["filled_amt_acc"] = max(
                    _safe_nonneg_float(slot.get("filled_amt_acc"), 0.0),
                    max(0.0, f_amt - prev_sw_b),
                )
            else:
                slot["swap_filled_amt"] = max(_safe_nonneg_float(slot.get("swap_filled_amt"), 0.0), f_amt)
                slot["swap_batch_amt_base"] = slot["swap_filled_amt"]
                slot["swap_filled_shares"] = max(int(slot.get("swap_filled_shares", 0)), int(f_sh))
                slot["swap_batch_filled_base"] = slot["swap_filled_shares"]
    _reconcile_pre_filled_amt(slot, base_c)
    slot["sent"] = False
    slot["chase_pending"] = False
    slot["order_error_pending"] = False
    slot["committed_cash"] = base_c
    slot["committed_cash_gross"] = base_c
    _reset_buy_cash_freeze_state(slot)
    slot[terminal_key] = True


def _slot_spent_gross_for_conservation(sl):
    base_f = _slot_cum_filled_amt(sl)
    cg = _safe_nonneg_float(sl.get("committed_cash_gross"), 0.0)
    if cg <= 0.0 and _safe_nonneg_float(sl.get("committed_cash"), 0.0) > 0.0:
        cg = _safe_nonneg_float(sl.get("committed_cash"), 0.0)
    if sl.get("cash_freeze_pending"):
        cg = max(base_f, cg - _safe_nonneg_float(sl.get("pending_freeze_amt"), 0.0))
    return max(base_f, cg)


def _slot_live_spent_gross(stock_code, sl):
    rst = _inspect_buy_restart_state(stock_code, BUY_TAG)
    if not rst["ok"]:
        return _slot_spent_gross_for_conservation(sl)
    if rst.get("stock_orders", 0) == 0 and (
        _safe_nonneg_float(sl.get("swap_filled_amt"), 0.0) > 0.0
        or (sl.get("chase_mode") and _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) > 0.0)
        or (sl.get("sent") and (not sl.get("cash_freeze_pending")) and (not sl.get("order_error_pending")))
    ):
        return _slot_spent_gross_for_conservation(sl)
    live_rem_g = rst["live_rem_gross"]
    if sl.get("cash_freeze_pending") and live_rem_g > 0.0:
        live_rem_g = max(0.0, live_rem_g - _safe_nonneg_float(sl.get("pending_freeze_amt"), 0.0))
    filled_part = max(rst["prior_amt"] + rst["live_partial_amt"], _slot_cum_filled_amt(sl))
    return filled_part + live_rem_g


def _total_swap_filled_and_committed(use_live_orders=False):
    """汇总当前换仓买单累计已成金额与实际已冻结金额(不含0.3%虚增缓冲与未冻结挂账)"""
    tot = 0.0
    if BUY_MODE == "BASKET":
        seen = {}
        for c in (BUY_BASKET or []):
            if c and (c not in seen):
                seen[c] = True
                sl = _get_buy_slot(c, is_basket=True)
                tot += _slot_live_spent_gross(c, sl) if use_live_orders else _slot_spent_gross_for_conservation(sl)
    elif BUY_CODE:
        sl = _get_buy_slot(BUY_CODE, is_basket=False)
        tot += _slot_live_spent_gross(BUY_CODE, sl) if use_live_orders else _slot_spent_gross_for_conservation(sl)
    return tot


def _calc_basket_frozen_breakdown_ex(codes):
    """拆分柜台活跃买单冻结及价格改善余量+逐单基线字典: 返回 (kn, other, kn_pi, other_pi, base_map, ok)"""
    c6_set = set()
    c6_to_code = {}
    for c in (codes or []):
        c6 = _code6(c)
        if c6:
            c6_set.add(c6)
            c6_to_code[c6] = c
    known_nonpending = 0.0
    other_orders = 0.0
    known_pi_slack = 0.0
    other_pi_slack = 0.0
    base_map = {}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (0.0, 0.0, 0.0, 0.0, {}, False)
        for idx, o in enumerate(orders):
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            op = _safe_int(getattr(o, "m_nOpType", None), -1)
            rem_str = _order_remark(o)
            opt_name = str(getattr(o, "m_strOptName", "") or "")
            off = _safe_int(getattr(o, "m_nOffsetFlag", None), -1)
            d = _safe_int(getattr(o, "m_nDirection", None), -1)
            if (SELL_TAG in rem_str) or (TP_TAG in rem_str) or (op == 24) or (off == 49) or (d == 49) or ("卖" in opt_name):
                continue
            if not ((BUY_TAG in rem_str) or (op == 23) or ("买" in rem_str) or (off == 48) or (d == 48)):
                continue
            orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
            vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
            rem = max(0, orig - vt)
            lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
            if rem <= 0 or lpx <= 0.0:
                continue
            lpx2 = _round2(lpx)
            rem_amt = float(rem) * lpx2
            pi_amt = 0.0
            if vt > 0:
                ta = _safe_pos_float(getattr(o, "m_dTradeAmount", 0.0), 0.0)
                if ta > 0.0:
                    pi_amt = max(0.0, float(vt) * lpx2 - ta)
            c6 = _code6(getattr(o, "m_strInstrumentID", ""))
            okey = _order_key(o, idx)
            if (c6 in c6_set) and (BUY_TAG in rem_str):
                sl_b = _get_buy_slot(c6_to_code[c6], is_basket=True)
                if not sl_b.get("cash_freeze_pending"):
                    known_nonpending += rem_amt
                    known_pi_slack += pi_amt
                    base_map[okey] = base_map.get(okey, 0.0) + rem_amt
            else:
                other_orders += rem_amt
                other_pi_slack += pi_amt
                base_map[okey] = base_map.get(okey, 0.0) + rem_amt
        return (known_nonpending, other_orders, known_pi_slack, other_pi_slack, base_map, True)
    except Exception:
        return (0.0, 0.0, 0.0, 0.0, {}, False)


def _calc_basket_frozen_breakdown_detail(codes):
    """拆分柜台活跃买单冻结及价格改善余量: 返回 (已确认冻结腿额, 其他活跃买单额, 已确认腿PI余量, 其他腿PI余量, 查询是否成功)"""
    kn, ot, kpi, opi, _bm, ok = _calc_basket_frozen_breakdown_ex(codes)
    return (kn, ot, kpi, opi, ok)


def _calc_basket_frozen_breakdown(codes):
    """拆分柜台活跃买单冻结: 返回 (本篮子已确认冻结腿挂单额, 非本篮子其他活跃买单额, 查询是否成功)"""
    kn, ot, _kpi, _opi, ok = _calc_basket_frozen_breakdown_detail(codes)
    return (kn, ot, ok)


def _collect_live_buy_order_c6_map(c6_set):
    key_to_c6 = {}
    if not c6_set:
        return (key_to_c6, True)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (key_to_c6, False)
        for idx, o in enumerate(orders):
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            c6 = _code6(getattr(o, "m_strInstrumentID", ""))
            if (c6 in c6_set) and (BUY_TAG in _order_remark(o)):
                key_to_c6[_order_key(o, idx)] = c6
        return (key_to_c6, True)
    except Exception:
        return ({}, False)


def _collect_live_buy_order_keys_by_c6s(c6_set):
    key_to_c6, _ = _collect_live_buy_order_c6_map(c6_set)
    return set(key_to_c6.keys())


def _has_any_pending_freeze(codes):
    for c_p in codes:
        sl_p = _get_buy_slot(c_p, is_basket=True)
        if sl_p.get("cash_freeze_pending") and (not sl_p.get("done")) and (not sl_p.get("canceled")):
            return True
    return False


def _sum_pending_freeze_amt(codes):
    tot = 0.0
    for c_p in codes:
        sl_p = _get_buy_slot(c_p, is_basket=True)
        if sl_p.get("cash_freeze_pending") and (not sl_p.get("done")) and (not sl_p.get("canceled")):
            tot += _safe_nonneg_float(sl_p.get("pending_freeze_amt"), 0.0)
    return tot


def _reset_basket_opaque_shrink_state():
    _G_STATE["basket_opaque_shrink_ticks"] = 0
    _G_STATE["basket_opaque_shrink_dt"] = None
    _G_STATE["basket_opaque_shrink_max_rem"] = 0.0


def _commit_basket_frz_baseline(frozen_q, kn, ot, kpi, opi, bmap, clear_catchup=False):
    _G_STATE["basket_opaque_ext_frozen"] = max(0.0, frozen_q - kn - ot)
    _G_STATE["basket_frz_ref_base"] = kn + ot
    _G_STATE["basket_frz_ref_base_map"] = dict(bmap)
    _G_STATE["basket_frz_ref_pi"] = kpi + opi
    _G_STATE["basket_last_new_pi"] = 0.0
    _G_STATE["basket_pi_false_streak"] = 0
    _reset_basket_opaque_shrink_state()
    if clear_catchup:
        _G_STATE["basket_frz_catchup_c6s"] = set()


def _sync_basket_frz_baseline_after_clear(codes, frozen_q_snap, prev_base_map, prev_kpi, only_c6_set=None, require_frz_catchup=False):
    if DRY_RUN or (frozen_q_snap is None):
        return False
    still_pend_frz = _has_any_pending_freeze(codes)
    kn_c, ot_c, kpi_c, opi_c, bmap_c, brk_ok_c = _calc_basket_frozen_breakdown_ex(codes)
    if not brk_ok_c:
        return False
    opaque_prev = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
    if require_frz_catchup and frozen_q_snap + 1.0 < (kn_c + ot_c + opaque_prev):
        return False
    if (only_c6_set is None) and (not still_pend_frz):
        _commit_basket_frz_baseline(frozen_q_snap, kn_c, ot_c, kpi_c, opi_c, bmap_c, clear_catchup=False)
        return True
    if only_c6_set is not None:
        allowed_map_c, allowed_ok_c = _collect_live_buy_order_c6_map(only_c6_set)
        if not allowed_ok_c:
            return False
        allowed_keys = set(allowed_map_c.keys())
    else:
        allowed_keys = None
    ref_map_c = _G_STATE.get("basket_frz_ref_base_map")
    if isinstance(ref_map_c, dict):
        added_base = 0.0
        for ok_c, amt_c in bmap_c.items():
            if (allowed_keys is not None) and (ok_c not in allowed_keys):
                continue
            if ok_c not in prev_base_map:
                prev_c = _safe_nonneg_float(ref_map_c.get(ok_c), 0.0)
                if amt_c > prev_c:
                    added_base += (amt_c - prev_c)
                    ref_map_c[ok_c] = amt_c
        if added_base > 0.0:
            _G_STATE["basket_frz_ref_base"] = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_base"), 0.0) + added_base
    if kpi_c > prev_kpi:
        _G_STATE["basket_frz_ref_pi"] = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0) + (kpi_c - prev_kpi)
    return True


def _has_linked_bo_sell_started():
    for sc in _get_all_sell_codes():
        sl = _get_sell_slot(sc, is_basket=(sc != SELL_CODE))
        if sl.get("linked_bo_armed") or sl.get("sell_active") or sl.get("sell_done"):
            return True
    return False


def _evaluate_swap_gate(ContextInfo, hhmmss=93000, target_code=None):
    """P1.4+P2.4+v2.4 边卖边买门禁, 返回 (gate_open, fully_cleared, rolling_active)"""
    sell_codes = _get_all_sell_codes()
    if not sell_codes:
        return (True, True, False)

    if (not DRY_RUN) and (not _is_account_online(ContextInfo)):
        _G_STATE["swap_zero_streak"] = 0
        _G_STATE["swap_cleared_ts"] = 0
        if not _G_STATE.get("swap_offline_warned"):
            _G_STATE["swap_offline_warned"] = True
            _log("WARN 换仓门禁检测到账户断线/未在线(ACCOUNT为空或未命中{0}), 暂缓买入新单".format(ACCOUNT_ID))
        return (False, False, False)
    _G_STATE["swap_offline_warned"] = False

    rem_list = []
    ticks = None
    curr_est = 0.0
    swap_peaks = _G_STATE.setdefault("swap_peak_pos", {})
    for code in sell_codes:
        tot_old, can_old, pos_ok = _get_pos_volumes_safe(code)
        if not pos_ok:
            _G_STATE["swap_zero_streak"] = 0
            _G_STATE["swap_cleared_ts"] = 0
            return (False, False, False)
        if tot_old > 0 or can_old > 0:
            _G_STATE["swap_saw_old_pos"] = True
            if tot_old > int(swap_peaks.get(code, 0)):
                swap_peaks[code] = tot_old
            bmap = _G_STATE.setdefault("swap_base_sold_vol", {})
            amap = _G_STATE.setdefault("swap_base_sold_amt", {})
            if (not DRY_RUN) and (code in bmap) and (bmap[code] is None):
                sv_sw, sa_sw, sv_sw_ok = _get_sold_progress_safe(code)
                if sv_sw_ok:
                    bmap[code] = sv_sw
                    amap[code] = sa_sw
            rem_list.append("{0}:{1}".format(code, tot_old))
            if ticks is None:
                ticks = _get_ticks_safe(ContextInfo, sell_codes)
            tk = _get_tick_dict(ticks, code)
            if tk and (not _is_tick_fresh_today(tk, TRADE_DATE)):
                tk = None
            tk = tk or {}
            px = (
                _safe_pos_float(tk.get("lastPrice"), 0.0)
                or _safe_pos_float(tk.get("open"), 0.0)
                or _safe_pos_float(tk.get("lastClose"), 0.0)
            )
            if px > 0.0:
                curr_est += tot_old * px
    if curr_est > _G_STATE["swap_old_est_proceeds"]:
        _G_STATE["swap_old_est_proceeds"] = curr_est

    if rem_list:
        _G_STATE["swap_zero_streak"] = 0
        _G_STATE["swap_cleared_ts"] = 0
        warn_pct_chk = _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0)
        linked_bo_mode = (BUY_MODE == "BREAKOUT" and warn_pct_chk >= 0.0)
        if linked_bo_mode and (not _has_linked_bo_sell_started()):
            if not _G_STATE.get("linked_bo_wait_logged"):
                _G_STATE["linked_bo_wait_logged"] = True
                _log("[BREAKOUT联动待机] 老仓 [{0}] 维持原守卫, 等待新票接近触发价(<={1:.1f}%)后再联动换仓".format(
                    ", ".join(rem_list), warn_pct_chk))
            return (False, False, False)
        tail_1454_swap_mode = (BUY_MODE == "TAIL_DIRECT" and SELL_1455_MODE == "FORCE_1454_SWAP")
        if tail_1454_swap_mode and (not _G_STATE.get("swap_prior_sold_today")):
            ss_t = _G_STATE.get("sell_single") or {}
            if (not ss_t.get("sell_done")) and (not ss_t.get("sell_active")):
                return (False, False, False)
        if BUY_SWAP_INCREMENTAL and hhmmss >= 93000:
            sell_c6s = _get_sell_c6_set()
            if target_code and (_code6(target_code) in sell_c6s):
                if not _G_STATE.get("overlap_warned"):
                    _G_STATE["overlap_warned"] = True
                    _log("同股重叠硬禁令({0}): 严禁边卖边买, 必须等旧仓归零: [{1}]".format(
                        target_code, ", ".join(rem_list)))
                return (False, False, False)
            if linked_bo_mode and (not _G_STATE.get("linked_bo_rolling_logged")):
                _G_STATE["linked_bo_rolling_logged"] = True
                _log("[SWAP_MS] BREAKOUT条件联动已激活, 放行边卖边买滚动扫入: {0}".format(target_code or BUY_CODE))
                _append_swap_ms_log({
                    "event": "linked_bo_rolling_open",
                    "code": str(target_code or BUY_CODE or ""),
                    "order_id": "",
                    "traded_vol": 0,
                    "traded_px": 0.0,
                    "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
                    "delta_ms": _swap_delta_ms(_G_STATE),
                    "dry_run": DRY_RUN,
                })
            return (True, False, True)
        if not _G_STATE["wait_swap_logged"]:
            _G_STATE["wait_swap_logged"] = True
            _log("无缝换仓等待中: 旧仓尚余 [{0}] 未清零, 暂缓买入新单".format(", ".join(rem_list)))
        return (False, False, False)

    if DRY_RUN:
        return (True, True, False)

    _G_STATE["swap_zero_streak"] = int(_G_STATE.get("swap_zero_streak", 0)) + 1
    all_deal_covered = False
    actual_sold_amt_delta = 0.0
    if _G_STATE["swap_saw_old_pos"]:
        base_map = _G_STATE.get("swap_base_sold_vol", {})
        amt_base_map = _G_STATE.get("swap_base_sold_amt", {})
        has_peak = False
        ok_all = True
        for c in sell_codes:
            pk = int(swap_peaks.get(c, 0))
            if pk > 0:
                has_peak = True
                raw_bv = base_map.get(c, 0)
                if raw_bv is None:
                    ok_all = False
                    continue
                sv, sa, q_ok = _get_sold_progress_safe(c)
                if not q_ok:
                    ok_all = False
                    continue
                raw_ba = amt_base_map.get(c, 0.0)
                if raw_ba is not None:
                    actual_sold_amt_delta += max(0.0, sa - _safe_nonneg_float(raw_ba, 0.0))
                if (sv - int(raw_bv)) < pk:
                    ok_all = False
        if has_peak and ok_all:
            all_deal_covered = True

    sell_c6s_chk = _get_sell_c6_set()
    has_overlap_chk = False
    if target_code is not None:
        has_overlap_chk = (_code6(target_code) in sell_c6s_chk)
    elif BUY_MODE == "BASKET":
        for bc_chk in (BUY_BASKET or []):
            if bc_chk and (_code6(bc_chk) in sell_c6s_chk):
                bsl_chk = _get_buy_slot(bc_chk, is_basket=True)
                if (not bsl_chk["done"]) and (not bsl_chk["canceled"]):
                    has_overlap_chk = True
                    break
    req_zero_streak = 3 if has_overlap_chk else 2
    if (not all_deal_covered) and _G_STATE["swap_zero_streak"] < req_zero_streak:
        if _G_STATE["swap_zero_streak"] == 1:
            _log("WARN 换仓门禁旧仓首帧归零(连续1/{0}次在线确认中, 防闪断单帧误放行)".format(req_zero_streak))
        return (False, False, False)

    if not _G_STATE["swap_saw_old_pos"]:
        return (True, True, False)

    now_s = _trading_now_sec()
    if _G_STATE["swap_cleared_ts"] == 0:
        _G_STATE["swap_cleared_ts"] = now_s

    avail = _get_avail_cash()
    spent_total = _total_swap_filled_and_committed(use_live_orders=(not DRY_RUN) and BUY_SWAP_INCREMENTAL)
    base_pool_expect = (
        _G_STATE["init_avail_cash"]
        + _safe_nonneg_float(_G_STATE.get("init_prior_bought_amt"), 0.0)
        + _safe_nonneg_float(_G_STATE.get("init_live_buy_commit"), 0.0)
    )
    exp_est = base_pool_expect + 0.80 * _G_STATE["swap_old_est_proceeds"]
    exp_act = base_pool_expect + 0.99 * actual_sold_amt_delta
    expected = exp_act if (all_deal_covered and actual_sold_amt_delta > 0.0) else max(exp_est, exp_act)
    cash_arrived = ((_G_STATE["swap_old_est_proceeds"] > 0.0) or (actual_sold_amt_delta > 0.0)) and ((avail + spent_total) >= expected)
    need_wait_limit = 20 if expected > (base_pool_expect + 1000.0) else 2
    buf_elapsed = _elapsed_sec_safe(_G_STATE, "swap_cleared_ts", now_s) >= need_wait_limit
    if cash_arrived or buf_elapsed:
        return (True, True, False)

    if not _G_STATE["swap_cash_wait_logged"]:
        _G_STATE["swap_cash_wait_logged"] = True
        _log("旧仓刚归零, 等待卖出资金回笼确认(当前+已买={0:.2f}, 预期>={1:.2f}或{2}秒缓冲)".format(
            avail + spent_total, expected, need_wait_limit))
    return (False, False, False)


def _has_any_remaining_old_pos():
    if (not DRY_RUN) and (not _is_account_online(None)):
        return True
    for code in _get_all_sell_codes():
        tot_old, can_old, pos_ok = _get_pos_volumes_safe(code)
        if (not pos_ok) or tot_old > 0 or can_old > 0:
            return True
    return False


def _is_swap_cleared_and_settled(ContextInfo):
    ok, cleared, _ = _evaluate_swap_gate(ContextInfo, _hhmmss_int(), None)
    return ok and cleared


def _is_slot_rolling_eligible(stock_code, slot=None):
    has_saw = bool(_G_STATE.get("swap_saw_old_pos")) or bool(_G_STATE.get("swap_prior_sold_today"))
    if slot is not None and slot.get("swap_in_progress"):
        has_saw = True
    return (
        BUY_SWAP_INCREMENTAL
        and (BUY_MODE != "TAIL_DIRECT" or SELL_1455_MODE == "FORCE_1454_SWAP")
        and bool(_get_all_sell_codes())
        and has_saw
        and (_code6(stock_code) not in _get_sell_c6_set())
    )


def _clear_buy_batch_runtime(slot, reset_retry=False):
    slot["sent"] = False
    slot["pre_buried"] = False
    slot["chase_mode"] = False
    slot["chase_pending"] = False
    slot["chase_rem_fixed"] = 0
    slot["chase_rem_budget"] = 0.0
    slot["filled_amt_acc"] = 0.0
    slot["pre_chase_filled"] = 0
    if reset_retry:
        slot["retry_cnt"] = 0
        slot["skip_warned"] = False
        slot["retry_thaw_need"] = 0.0
        slot["retry_thaw_ts"] = 0


def _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=False):
    """处理买单成交通知: 普通模式置 done=True; 边卖边买模式累计成交并在旧仓未清/有尾款时解锁下一批"""
    slot["order_error_pending"] = False
    _reset_buy_cash_freeze_state(slot)
    if DRY_RUN and (not _is_slot_rolling_eligible(stock_code, slot)):
        slot["done"] = True
        return

    ok_p, filled_sh, filled_amt, term_keys = _inspect_buy_filled_progress(
        stock_code, BUY_TAG, slot["pre_bury_px"])
    if not ok_p:
        return
    if not _is_slot_rolling_eligible(stock_code, slot):
        for k in term_keys:
            slot["handled_oids"][k] = True
        act_amt = max(filled_amt, _slot_batch_base_amt(slot))
        if filled_sh > 0 or act_amt > 0.0:
            _reconcile_pre_filled_amt(slot, act_amt)
            slot["committed_cash"] = act_amt
            slot["committed_cash_gross"] = act_amt
        slot["done"] = True
        return
    prev_base_sh = int(slot.get("swap_batch_filled_base", 0))
    cum_sh = max(filled_sh, tot_new)
    cum_amt = filled_amt
    if tot_new > filled_sh:
        cum_amt += float(tot_new - filled_sh) * _safe_pos_float(slot["pre_bury_px"], 0.0)
    for k in term_keys:
        slot["handled_oids"][k] = True

    if cum_sh > prev_base_sh:
        slot["swap_batch_cnt"] = int(slot.get("swap_batch_cnt", 0)) + 1
        slot["swap_filled_shares"] = cum_sh
        slot["swap_filled_amt"] = cum_amt
        slot["swap_batch_filled_base"] = cum_sh
        slot["swap_batch_amt_base"] = cum_amt
        slot["committed_cash"] = cum_amt
        slot["committed_cash_gross"] = cum_amt
        slot["swap_last_batch_ts"] = now_tsec
    elif slot.get("chase_mode") and _safe_nonneg_float(slot.get("filled_amt_acc"), 0.0) > 0.0:
        fold_amt = max(_safe_nonneg_float(slot.get("swap_filled_amt"), 0.0), _slot_batch_base_amt(slot))
        slot["swap_filled_amt"] = fold_amt
        slot["swap_batch_amt_base"] = fold_amt
        slot["committed_cash"] = fold_amt
        slot["committed_cash_gross"] = fold_amt

    if (not is_basket) and BUY_FIXED_SHARES > 0 and cum_sh >= int(BUY_FIXED_SHARES):
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("边卖边买已买满指定股数 {0}股, 停止滚动加仓: {1}".format(cum_sh, stock_code))
        return

    if BUY_MAX_CASH > 0.0 and cum_amt >= BUY_MAX_CASH - 1.0:
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("边卖边买已买满上限BUY_MAX_CASH={0:.2f}, 停止滚动加仓: {1}".format(BUY_MAX_CASH, stock_code))
        return

    if int(slot.get("swap_batch_cnt", 0)) >= 8:
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("边卖边买已达单日最大8批上限, 停止滚动加仓: {0}".format(stock_code))
        return

    if not slot.get("swap_in_progress") and (not _has_any_remaining_old_pos()) and int(slot.get("swap_batch_cnt", 0)) <= 1:
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        return

    if _has_any_remaining_old_pos():
        _clear_buy_batch_runtime(slot, reset_retry=True)
        slot["swap_in_progress"] = True
        _log("[SWAP_MS] 滚动第{0}批买入已成({1}股/{2:.2f}元), 旧仓尚未清零, 等待下笔回笼资金继续追加: {3}".format(
            slot["swap_batch_cnt"], cum_sh, cum_amt, stock_code))
        _append_swap_ms_log({
            "event": "swap_batch_filled",
            "code": stock_code,
            "order_id": "batch_{0}".format(slot["swap_batch_cnt"]),
            "traded_vol": cum_sh,
            "traded_px": (cum_amt / float(cum_sh)) if cum_sh > 0 else 0.0,
            "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
            "delta_ms": _swap_delta_ms(_G_STATE),
            "dry_run": DRY_RUN,
        })
        return

    if slot.get("swap_final_sent"):
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("[SWAP_MS] 边卖边买旧仓清零尾款收尾完成(累计{0}股/{1:.2f}元): {2}".format(
            cum_sh, cum_amt, stock_code))
        _append_swap_ms_log({
            "event": "swap_final_done",
            "code": stock_code,
            "order_id": "batch_{0}".format(slot["swap_batch_cnt"]),
            "traded_vol": cum_sh,
            "traded_px": (cum_amt / float(cum_sh)) if cum_sh > 0 else 0.0,
            "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
            "delta_ms": _swap_delta_ms(_G_STATE),
            "dry_run": DRY_RUN,
        })
        return

    _clear_buy_batch_runtime(slot, reset_retry=True)
    slot["swap_in_progress"] = True
    _log("[SWAP_MS] 滚动第{0}批已成({1}股/{2:.2f}元), 交由换仓结算门禁核查尾款收尾: {3}".format(
        slot["swap_batch_cnt"], cum_sh, cum_amt, stock_code))
    _append_swap_ms_log({
        "event": "swap_settle_check",
        "code": stock_code,
        "order_id": "batch_{0}".format(slot["swap_batch_cnt"]),
        "traded_vol": cum_sh,
        "traded_px": (cum_amt / float(cum_sh)) if cum_sh > 0 else 0.0,
        "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
        "delta_ms": _swap_delta_ms(_G_STATE),
        "dry_run": DRY_RUN,
    })

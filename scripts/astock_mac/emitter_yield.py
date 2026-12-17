# -*- coding: utf-8 -*-
"""astock_mac.emitter_yield — 09:25 条件让路、停泊仓黑名单、昨涨停保护与 BREAKOUT 联动裁决。"""
from __future__ import annotations

import math
from pathlib import Path
import sys

from astock_mac.common import (
    fetch_tencent_pre_close as _fetch_tencent_pre_close,
    index_portfolio_positions as _index_portfolio_positions,
    load_json_tolerant,
    lookup_prev_ret_pit as _lookup_prev_ret_safe,
    to_qmt_code,
)
from astock_mac.emitter_config import (
    ABN12_ACTIVE_POS_PATH,
    ACTIVE_BUY_STRATEGIES,
    DULI4B_ACTIVE_POS_PATH,
    MANUAL_PARK_KEEP_ZT_20CM_TH,
    MANUAL_PARK_KEEP_ZT_TH,
    MANUAL_PARK_OPEN_BLACKLIST,
    PRIORITY_ABOVE_ABN_STRATEGIES,
    PRIORITY_ABOVE_DULI4B_STRATEGIES,
    PRIORITY_S4_STRATEGIES,
    RANGLU_20CM_STRATEGIES,
    SIM_DIR,
    STRAT_ID_MAP,
    TIER2_ABN_STRATEGIES,
    TIER2_DULI4B_STRATEGIES,
    TIER2_UNCOND_YIELD_STRATEGIES,
    TIER2_YIELD_STRATEGIES,
    TOMORROW_SELL_PLAN_PATH,
    _em,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

A2_TECH_TOP2_YIELD_STRATEGY = "s_a2_tech_top2_yield"


def _resolve_held_ranglu_position(
    trade_date: str,
    sell: dict,
    sell_meta: dict,
    snapshot: dict | None,
    sell_plan_path: Path,
    held_override: dict | None = None,
) -> dict | None:
    """Detect active open holding from Tier 2 yield strategies or s_a2_tech_top2_yield."""
    if isinstance(held_override, dict):
        strat = STRAT_ID_MAP.get(str(held_override.get("strategy") or "").strip(), str(held_override.get("strategy") or "").strip())
        code = to_qmt_code(held_override.get("code") or "")
        is_a2_ov = (strat == A2_TECH_TOP2_YIELD_STRATEGY)
        y_any_ov = (not is_a2_ov) and bool(held_override.get("yield_on_any_buy") or strat == "manual_astock2_park")
        if code and (is_a2_ov or y_any_ov or strat in TIER2_YIELD_STRATEGIES):
            b_dt = str(held_override.get("buy_date") or "").strip()[:10]
            if b_dt and b_dt >= trade_date:
                return None
            return {
                "code": code, "strategy": strat or "manual_astock2_park", "buy_date": b_dt,
                "prev_ret": held_override.get("prev_ret"),
                "pre_close": float(held_override.get("pre_close") or 0.0),
                "yield_on_any_buy": y_any_ov,
                "is_a2_tech_top2_yield": is_a2_ov,
            }
        return None

    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        p_dt = str(raw_plan.get("plan_date") or raw_plan.get("trade_date") or raw_plan.get("sell_date") or raw_plan.get("target_date") or "").strip()[:10]
        if p_dt and p_dt == trade_date[:10]:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            raw_plan_meta = raw_plan.get("sell_meta") if isinstance(raw_plan.get("sell_meta"), dict) else {}
            raw_wire_s = str(src.get("SELL_STRATEGY") or sell.get("SELL_STRATEGY") or "").strip()
            raw_exp_s = str(
                src.get("strategy")
                or raw_plan.get("strategy")
                or raw_plan_meta.get("strategy")
                or sell_meta.get("strategy")
                or ""
            ).strip()
            norm_wire_s = STRAT_ID_MAP.get(raw_wire_s, raw_wire_s) if raw_wire_s else ""
            norm_exp_s = STRAT_ID_MAP.get(raw_exp_s, raw_exp_s) if raw_exp_s else ""
            if norm_exp_s and (
                (not norm_wire_s)
                or (norm_wire_s == "s_5ban" and (norm_exp_s in TIER2_ABN_STRATEGIES or norm_exp_s in ("manual_astock2_park", A2_TECH_TOP2_YIELD_STRATEGY)))
                or (norm_wire_s == "s_20cm" and norm_exp_s in RANGLU_20CM_STRATEGIES)
            ):
                strat = norm_exp_s
            else:
                strat = norm_wire_s or norm_exp_s
            code = to_qmt_code(src.get("SELL_CODE") or sell.get("SELL_CODE") or "")
            b_dt = str(src.get("buy_date") or raw_plan.get("buy_date") or "").strip()[:10]
            is_a2_plan = (strat == A2_TECH_TOP2_YIELD_STRATEGY)
            yield_any = (not is_a2_plan) and bool(
                src.get("yield_on_any_buy")
                or raw_plan.get("yield_on_any_buy")
                or raw_plan_meta.get("yield_on_any_buy")
                or norm_exp_s == "manual_astock2_park"
            )
            if code and yield_any and (not b_dt or b_dt < trade_date):
                return {
                    "code": code, "strategy": strat or "manual_astock2_park", "buy_date": b_dt,
                    "prev_ret": src.get("prev_ret", raw_plan.get("prev_ret")),
                    "pre_close": float(src.get("SELL_PRE_CLOSE") or sell.get("SELL_PRE_CLOSE") or 0.0),
                    "yield_on_any_buy": True,
                }
            if code and (is_a2_plan or strat in TIER2_YIELD_STRATEGIES) and (not b_dt or b_dt < trade_date):
                return {
                    "code": code, "strategy": strat, "buy_date": b_dt,
                    "prev_ret": src.get("prev_ret", raw_plan.get("prev_ret")),
                    "pre_close": float(src.get("SELL_PRE_CLOSE") or sell.get("SELL_PRE_CLOSE") or 0.0),
                    "is_a2_tech_top2_yield": is_a2_plan,
                }

    if isinstance(snapshot, dict):
        snap_dt = str(snapshot.get("date") or "").strip()[:10]
        pf_path = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
        pf_pos: dict[str, dict] = {}
        if pf_path.exists():
            pf_obj = load_json_tolerant(pf_path) or {}
            pf_pos = _index_portfolio_positions(pf_obj)
        abn_lk = load_json_tolerant(_em('ABN12_ACTIVE_POS_PATH', ABN12_ACTIVE_POS_PATH))
        abn_by_c6: dict[str, dict] = {}
        if isinstance(abn_lk, dict):
            lk_td_ab = str(abn_lk.get("trade_date") or abn_lk.get("buy_date") or "")[:10]
            for hc in (abn_lk.get("held_codes") or []):
                c_hc = str(hc or "").split(".")[0].zfill(6)
                if c_hc.isdigit():
                    abn_by_c6[c_hc] = {"code6": c_hc, "buy_date": lk_td_ab}
            for x in (abn_lk.get("positions") or []):
                if isinstance(x, dict) and (x.get("code6") or x.get("code")):
                    c_x = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
                    if c_x.isdigit():
                        abn_by_c6[c_x] = x
        d4b_lk = load_json_tolerant(_em('DULI4B_ACTIVE_POS_PATH', DULI4B_ACTIVE_POS_PATH))
        d4b_by_c6 = {
            str(x.get("code6") or "").zfill(6): x
            for x in ((d4b_lk.get("positions") or []) if isinstance(d4b_lk, dict) else [])
            if isinstance(x, dict) and x.get("code6")
        }
        for pos in (snapshot.get("positions") or []):
            vol = int(pos.get("volume") or 0)
            can_use = int(pos.get("can_use") or 0)
            if vol <= 0:
                continue
            if snap_dt == trade_date and can_use <= 0:
                continue
            qcode = to_qmt_code(pos.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            pinfo = pf_pos.get(c6) or pf_pos.get(qcode) or {}
            raw_s = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
            if (not raw_s) and to_qmt_code(sell.get("SELL_CODE") or "") == qcode:
                sm_s = str(sell_meta.get("strategy") or "").strip()
                if sm_s == A2_TECH_TOP2_YIELD_STRATEGY:
                    raw_s = sm_s
            if (not raw_s) and (c6 in abn_by_c6):
                raw_s = "s_abn12"
                pinfo = abn_by_c6[c6]
            if (not raw_s) and (c6 in d4b_by_c6):
                raw_s = "s_duli_4b"
                pinfo = d4b_by_c6[c6]
            strat = STRAT_ID_MAP.get(raw_s, raw_s)
            b_dt_pos = str(pinfo.get("buy_date") or pinfo.get("entry_date") or sell_meta.get("buy_date") or "")[:10]
            if (strat == A2_TECH_TOP2_YIELD_STRATEGY or strat in TIER2_YIELD_STRATEGIES) and ((not b_dt_pos) or b_dt_pos < trade_date[:10]):
                return {
                    "code": qcode, "strategy": strat,
                    "buy_date": b_dt_pos,
                    "prev_ret": None,
                    "pre_close": float(sell.get("SELL_PRE_CLOSE") or 0.0),
                    "is_a2_tech_top2_yield": (strat == A2_TECH_TOP2_YIELD_STRATEGY),
                }
    elif sell.get("SELL_CODE"):
        raw_meta_s = str(sell_meta.get("strategy") or "").strip()
        strat_meta = STRAT_ID_MAP.get(raw_meta_s, raw_meta_s) if raw_meta_s else ""
        b_dt_m = str(sell_meta.get("buy_date") or "")[:10]
        if (strat_meta == A2_TECH_TOP2_YIELD_STRATEGY or strat_meta in TIER2_YIELD_STRATEGIES) and ((not b_dt_m) or b_dt_m < trade_date[:10]):
            return {
                "code": to_qmt_code(sell["SELL_CODE"]),
                "strategy": strat_meta,
                "buy_date": b_dt_m,
                "prev_ret": None,
                "pre_close": float(sell.get("SELL_PRE_CLOSE") or 0.0),
                "is_a2_tech_top2_yield": (strat_meta == A2_TECH_TOP2_YIELD_STRATEGY),
            }
    return None


def _is_s_tier_breakout(buy_strat: str, pick_meta: dict) -> bool:
    """W4D T1_S_SET = {'3to4_S(>=102)', 'high_S(>=96)'} exact check."""
    tier = str((pick_meta or {}).get("tier") or "").strip()
    if tier in ("3to4_S(>=102)", "high_S(>=96)") or ("_S(" in tier):
        return True
    sc = (pick_meta or {}).get("score")
    if sc is not None:
        try:
            scf = float(sc)
            if buy_strat == "s_3to4" and scf >= 102.0:
                return True
            if buy_strat == "s_high" and scf >= 96.0:
                return True
        except (ValueError, TypeError) as exc_sc:
            print(f"[WARN_S_TIER_SCORE] {buy_strat} score={sc!r}: {exc_sc}", file=sys.stderr)
    return False


def apply_0925_conditional_yield(
    buy: dict,
    sell: dict,
    pick_meta: dict,
    sell_meta: dict,
    trade_date: str,
    sig_date: str = "",
    snapshot: dict | None = None,
    sell_plan_path: Path | None = None,
    held_override: dict | None = None,
) -> tuple[dict, dict, dict, dict]:
    """S4.1 09:25 条件让路 (F2c_KeepZT): 昨非20%涨停且高顺位策略出票时开盘清仓让位; 昨涨停(>=19.5%) KeepZT 留仓。"""
    sell_plan_path = Path(sell_plan_path) if sell_plan_path is not None else _em("TOMORROW_SELL_PLAN_PATH", TOMORROW_SELL_PLAN_PATH)
    held = _resolve_held_ranglu_position(trade_date, sell, sell_meta, snapshot, sell_plan_path, held_override=held_override)
    if held is None:
        raw_bs_nh = str(pick_meta.get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
        bs_nh = STRAT_ID_MAP.get(raw_bs_nh, raw_bs_nh)
        b_mode_nh = str(buy.get("BUY_MODE") or "NONE")
        has_active_sell = bool(sell.get("SELL_CODE") or sell.get("SELL_BASKET"))
        if bs_nh == A2_TECH_TOP2_YIELD_STRATEGY and b_mode_nh != "NONE" and has_active_sell and float(sell.get("SELL_0925_CUT_BELOW") or 0.0) < 9000.0:
            sell_meta["yield_action"] = "NO_HIGHER_PRIORITY_SIGNAL"
            pick_meta["a2_yield_suppressed_buy"] = {
                "BUY_MODE": b_mode_nh,
                "BUY_STRATEGY": bs_nh,
                "BUY_CODE": buy.get("BUY_CODE", ""),
            }
            buy["BUY_MODE"] = "NONE"
            buy["BUY_CODE"] = ""
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_OPEN_REF_PX"] = 0.0
            buy["BUY_LIMIT_PX"] = 0.0
            buy["BUY_BASKET"] = []
            buy["BUY_BASKET_REF"] = {}
            buy["BUY_CANCEL_HHMM"] = 0
            pick_meta["strategy"] = ""
            pick_meta["buy_guard_note"] = f"已有在持主仓({sell.get('SELL_CODE') or '篮子'})未让路，屏蔽尾槽 {bs_nh}({b_mode_nh}) 防双开/误换仓"
            return buy, sell, pick_meta, sell_meta
        sell_meta.setdefault("yield_action", "NONE")
        return buy, sell, pick_meta, sell_meta

    held_code = held["code"]
    held_strat = held["strategy"]
    buy_mode = str(buy.get("BUY_MODE") or "NONE")
    raw_buy_strat = str(pick_meta.get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
    buy_strat = STRAT_ID_MAP.get(raw_buy_strat, raw_buy_strat)
    buy_basket_q = {to_qmt_code(c) for c in (buy.get("BUY_BASKET") or []) if str(c or "").strip()}
    same_code = (
        (buy_mode in ("OPEN_DIRECT", "BREAKOUT") and to_qmt_code(buy.get("BUY_CODE") or "") == held_code)
        or (buy_mode == "BASKET" and held_code in buy_basket_q)
    )

    is_a2_yield = (held_strat == A2_TECH_TOP2_YIELD_STRATEGY) or bool(held.get("is_a2_tech_top2_yield"))
    is_manual_park = (not is_a2_yield) and bool(held.get("yield_on_any_buy"))
    is_abn_held = (not is_manual_park) and (not is_a2_yield) and (held_strat in TIER2_ABN_STRATEGIES)
    is_duli4b_held = (not is_manual_park) and (not is_a2_yield) and (held_strat in TIER2_DULI4B_STRATEGIES)
    is_uncond_held = is_manual_park or is_a2_yield or (held_strat in TIER2_UNCOND_YIELD_STRATEGIES)
    if is_manual_park:
        higher_set = PRIORITY_ABOVE_DULI4B_STRATEGIES | TIER2_DULI4B_STRATEGIES | frozenset(_em('ACTIVE_BUY_STRATEGIES', ACTIVE_BUY_STRATEGIES)) | frozenset({"s_duli_20cm"})
    elif is_a2_yield:
        higher_set = PRIORITY_ABOVE_DULI4B_STRATEGIES | TIER2_DULI4B_STRATEGIES | frozenset(_em('ACTIVE_BUY_STRATEGIES', ACTIVE_BUY_STRATEGIES))
    elif is_duli4b_held:
        higher_set = PRIORITY_ABOVE_DULI4B_STRATEGIES
    elif is_abn_held:
        higher_set = PRIORITY_ABOVE_ABN_STRATEGIES
    else:
        higher_set = PRIORITY_S4_STRATEGIES

    # Phase 3: 停泊仓仅拦截 OPEN_DIRECT/BASKET 黑名单 (s_1to2/s_fangong/s_duli_20cm), 保留周二至周五 s_1to2 BREAKOUT 联动换仓
    if is_manual_park and (not same_code) and buy_mode in ("OPEN_DIRECT", "BASKET") and (buy_strat in MANUAL_PARK_OPEN_BLACKLIST):
        sell_meta["yield_action"] = "NO_YIELD_MANUAL_PARK_BLACKLIST"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_reason"] = f"Phase3停泊仓黑名单: {held_code}不向开盘直买/篮子({buy_strat}/{buy_mode})让位"
        sell["SELL_0925_CUT_BELOW"] = 0.0
        sell["SELL_0925_TP_ABOVE"] = 0.0
        sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
        sell["SELL_1455_MODE"] = "NONE"
        sell["SELL_GUARD_START_HHMM"] = 0
        sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
        pick_meta["manual_park_blacklist_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"停泊仓({held_code})黑名单屏蔽开盘让位给{buy_strat}({buy_mode})，保持原持仓"
        return buy, sell, pick_meta, sell_meta

    if buy_mode == "NONE" or (buy_strat not in higher_set) or same_code:
        if same_code and buy_mode != "NONE":
            sell_meta["yield_action"] = "NO_BUY_SAME_CODE_HOLD"
            pick_meta["same_code_suppressed_buy"] = {
                "BUY_MODE": buy_mode,
                "BUY_STRATEGY": buy_strat,
                "BUY_CODE": buy.get("BUY_CODE", ""),
                "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
            }
            buy["BUY_MODE"] = "NONE"
            buy["BUY_CODE"] = ""
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_OPEN_REF_PX"] = 0.0
            buy["BUY_LIMIT_PX"] = 0.0
            buy["BUY_BASKET"] = []
            buy["BUY_BASKET_REF"] = {}
            buy["BUY_CANCEL_HHMM"] = 0
            pick_meta["strategy"] = ""
            pick_meta["buy_guard_note"] = f"同股重叠拦截: 已持有{held_code}，屏蔽重复买入{buy_strat}({buy_mode})防双仓/死锁"
        elif (is_a2_yield or buy_strat == A2_TECH_TOP2_YIELD_STRATEGY) and buy_mode != "NONE" and (buy_strat not in higher_set):
            sell_meta["yield_action"] = "NO_BUY_HOLD_MANUAL_PARK" if is_manual_park else "NO_HIGHER_PRIORITY_SIGNAL"
            pick_meta["a2_yield_suppressed_buy"] = {
                "BUY_MODE": buy_mode,
                "BUY_STRATEGY": buy_strat,
                "BUY_CODE": buy.get("BUY_CODE", ""),
            }
            buy["BUY_MODE"] = "NONE"
            buy["BUY_CODE"] = ""
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_OPEN_REF_PX"] = 0.0
            buy["BUY_LIMIT_PX"] = 0.0
            buy["BUY_BASKET"] = []
            buy["BUY_BASKET_REF"] = {}
            buy["BUY_CANCEL_HHMM"] = 0
            pick_meta["strategy"] = ""
            pick_meta["buy_guard_note"] = (
                f"已持有可让位尾槽仓({held_code})且无正常S6.1买单，不以{buy_strat or '新尾槽'}双开"
                if is_a2_yield else
                f"已持有未让路老仓({held_code}/{held_strat})，屏蔽空仓尾槽{buy_strat}({buy_mode})防双开/误换仓"
            )
        else:
            sell_meta["yield_action"] = "NO_BUY_HOLD_MANUAL_PARK" if is_manual_park else "NO_HIGHER_PRIORITY_SIGNAL"
        if is_manual_park:
            sell["SELL_0925_CUT_BELOW"] = 0.0
            sell["SELL_0925_TP_ABOVE"] = 0.0
            sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
            sell["SELL_1455_MODE"] = "NONE"
            sell["SELL_GUARD_START_HHMM"] = 0
            sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
            sell_meta["sell_plan_note"] = (
                f"同股重叠({held_code})，停泊持仓继续持有不重复买入"
                if same_code else
                f"无S6.1短线买单，手工/停泊持仓 {held_code} 全天不动"
            )
        return buy, sell, pick_meta, sell_meta

    prev_ret = held.get("prev_ret")
    if prev_ret is None:
        prev_ret = _em('_lookup_prev_ret_safe', _lookup_prev_ret_safe)(held_code, trade_date, sig_date=sig_date)
    prev_ret_missing = (prev_ret is None)
    prev_ret_f = float(prev_ret) if prev_ret is not None else 0.0

    is_20_held = held_code.split(".")[0].startswith(("300", "301", "688", "689"))
    park_zt_th = MANUAL_PARK_KEEP_ZT_20CM_TH if is_20_held else MANUAL_PARK_KEEP_ZT_TH
    if is_manual_park and (prev_ret_missing or prev_ret_f >= park_zt_th):
        sell_meta["yield_action"] = "KEEP_ZT_MANUAL_PARK"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = None if prev_ret_missing else round(prev_ret_f, 5)
        sell_meta["yield_reason"] = (
            f"停泊仓昨涨幅缺失(fail-closed保守保护)，不强清让路给{buy_strat}"
            if prev_ret_missing else
            f"停泊仓昨涨停(prev_ret={prev_ret_f*100:+.2f}%>={park_zt_th*100:.1f}%)，KeepZT锁仓保护不让路"
        )
        sell["SELL_0925_CUT_BELOW"] = 0.0
        sell["SELL_0925_TP_ABOVE"] = 0.0
        sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
        sell["SELL_1455_MODE"] = "NONE"
        sell["SELL_GUARD_START_HHMM"] = 0
        sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
        pick_meta["keep_zt_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"停泊仓({held_code})昨日涨停KeepZT保护，单槽位继续持有不换入{buy_strat}"
        return buy, sell, pick_meta, sell_meta

    if is_a2_yield and (prev_ret_missing or prev_ret_f >= park_zt_th):
        sell_meta["yield_action"] = "KEEP_ZT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = None if prev_ret_missing else round(prev_ret_f, 5)
        sell_meta["yield_reason"] = (
            f"astock2科技前2可让位仓昨涨幅缺失(fail-closed保守保护)，不强清让路给{buy_strat}"
            if prev_ret_missing else
            f"astock2科技前2可让位仓昨日涨停(prev_ret={prev_ret_f*100:+.2f}%>={park_zt_th*100:.1f}%)，KeepZT锁仓保护不让路"
        )
        pick_meta["keep_zt_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = (
            f"astock2科技前2可让位仓({held_code})昨涨幅缺失保守保护，暂不换入{buy_strat}"
            if prev_ret_missing else
            f"astock2科技前2可让位仓({held_code})昨日涨停KeepZT保护，单槽继续持有不换入{buy_strat}"
        )
        return buy, sell, pick_meta, sell_meta

    # S6.0: s_abn12 & s_duli_4b execute strict plan_A unconditional 09:25 yield (NO KeepZT); 20cm retains KeepZT (>=19.5%)
    if (not is_uncond_held) and prev_ret_f >= 0.195:
        sell_meta["yield_action"] = "KEEP_ZT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = round(prev_ret_f, 5)
        sell_meta["yield_reason"] = f"昨日20%涨停(prev_ret={prev_ret_f*100:+.2f}%>=19.5%)，KeepZT留仓不让路"
        pick_meta["keep_zt_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "BUY_BASKET": list(buy.get("BUY_BASKET") or []),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_BASKET"] = []
        buy["BUY_BASKET_REF"] = {}
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"昨日20%涨停KeepZT留仓({held_code})，单槽位继续持有不换入{buy_strat}"
        return buy, sell, pick_meta, sell_meta

    # W4D 对齐: 20cm 老仓仅向 OPEN_DIRECT/BASKET 或 S 级 BREAKOUT (3to4_S>=102 / high_S>=96) 让位, 不向非 S 级 BREAKOUT 让位
    if (not is_uncond_held) and buy_mode == "BREAKOUT" and (not _is_s_tier_breakout(buy_strat, pick_meta)):
        sell_meta["yield_action"] = "NO_YIELD_20CM_NON_S_BREAKOUT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_reason"] = f"W4D对齐: 20cm老仓({held_code})不向非S级BREAKOUT({buy_strat})让位, 保留原仓守卫"
        pick_meta["w4d_non_s_bo_suppressed_buy"] = {
            "BUY_MODE": buy_mode,
            "BUY_STRATEGY": buy_strat,
            "BUY_CODE": buy.get("BUY_CODE", ""),
            "tier": pick_meta.get("tier", ""),
            "score": pick_meta.get("score"),
        }
        buy["BUY_MODE"] = "NONE"
        buy["BUY_CODE"] = ""
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = 0.0
        buy["BUY_LIMIT_PX"] = 0.0
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = ""
        pick_meta["buy_guard_note"] = f"20cm老仓({held_code})按W4D不向非S级BREAKOUT({buy_strat})让位，维持原仓"
        return buy, sell, pick_meta, sell_meta

    pre_c = float(sell.get("SELL_PRE_CLOSE") or held.get("pre_close") or 0.0)
    if pre_c <= 0.0:
        pre_c = _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(held_code, trade_date=trade_date)
    zt_px = float(sell.get("SELL_ZT_PX") or 0.0)
    if zt_px <= 0.0 and pre_c > 0.0:
        lim_mult = 1.20 if (is_20_held or (not is_uncond_held)) else 1.10
        zt_px = round(math.floor(pre_c * lim_mult * 100.0 + 0.5 + 1e-9) / 100.0, 2)

    wire_s = "s_5ban" if (is_manual_park or is_a2_yield or is_abn_held) else ("s_duli_4b" if is_duli4b_held else "s_20cm")

    # V25.3 场景C: 遇 BREAKOUT 新买单时严禁 09:26 盲卖 (禁设 9999.0), 改为保留原守卫 + 盘中条件联动 (停泊仓遇s_1to2设为0.0触价瞬间即卖, 其余1.0)
    if buy_mode == "BREAKOUT":
        if not sell.get("SELL_CODE"):
            sell["SELL_CODE"] = held_code
            sell["SELL_STRATEGY"] = wire_s
        if float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0 and pre_c > 0.0:
            sell["SELL_PRE_CLOSE"] = pre_c
        if float(sell.get("SELL_ZT_PX") or 0.0) <= 0.0 and zt_px > 0.0:
            sell["SELL_ZT_PX"] = zt_px
        if is_manual_park:
            sell["SELL_0925_CUT_BELOW"] = 0.0
            sell["SELL_0925_TP_ABOVE"] = 0.0
            sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
            sell["SELL_1455_MODE"] = "NONE"
            sell["SELL_GUARD_START_HHMM"] = 0
        elif float(sell.get("SELL_0925_CUT_BELOW") or 0.0) >= 9000.0:
            sell["SELL_0925_CUT_BELOW"] = 0.0
        bo_warn_pct = 0.0 if (is_manual_park and buy_strat == "s_1to2") else 1.0
        sell["SELL_LINKED_BO_WARN_PCT"] = bo_warn_pct
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["has_sell_plan"] = True
        sell_meta["strategy"] = sell_meta.get("strategy") or held_strat
        sell_meta["wire_sell_strategy"] = sell.get("SELL_STRATEGY") or wire_s
        sell_meta["yield_action"] = "YIELD_BREAKOUT_LINKED"
        sell_meta["yield_price_tier"] = "YIELD_BREAKOUT_LINKED_0PCT_TOUCH" if bo_warn_pct == 0.0 else "YIELD_BREAKOUT_LINKED_1PCT"
        sell_meta["yield_held_strategy"] = held_strat
        sell_meta["yield_for_strategy"] = buy_strat
        sell_meta["yield_prev_ret"] = round(prev_ret_f, 5)
        sell_meta["sell_plan_note"] = (
            f"V25.3条件联动让位给BREAKOUT({buy_strat}): {held_code}({held_strat})保留原守卫,"
            + (
                "新票触及触发价瞬间(warn=0.0%)急卖换仓(零提前白卖)"
                if bo_warn_pct == 0.0 else
                "新票距触发<=1.0%且高于开盘+0.3%再急卖换仓(严禁09:26盲卖)"
            )
        )
        return buy, sell, pick_meta, sell_meta

    sell["SELL_CODE"] = held_code
    sell["SELL_STRATEGY"] = wire_s
    sell["SELL_PRE_CLOSE"] = pre_c
    sell["SELL_ZT_PX"] = zt_px
    sell["SELL_0925_CUT_BELOW"] = 9999.0
    sell["SELL_0925_TP_ABOVE"] = 0.0
    sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
    sell["SELL_1455_MODE"] = "NONE"
    sell["SELL_GUARD_START_HHMM"] = 0
    sell["SELL_V232_20CM_ENABLED"] = False
    sell["SELL_V232_3TO4_ENABLED"] = False
    sell["SELL_V232_2TO3_ENABLED"] = False
    sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
    sell["SELL_OPEN_DELAY_SEC"] = 3
    sell["SELL_OPEN_INIT_LEVEL"] = "bid3" if buy_strat in ("s_5ban", "s_4to5", "s_3to4") else "bid2"
    sell["SELL_CHASE_STEP_SEC"] = 6
    sell["SELL_HARD_FLOOR_SEC"] = 12

    sell_meta["has_sell_plan"] = True
    sell_meta["strategy"] = held_strat
    sell_meta["wire_sell_strategy"] = wire_s
    sell_meta["v232_sell_strategy"] = held_strat
    sell_meta["yield_action"] = (
        "YIELD_0925_MANUAL_PARK_SWAP" if is_manual_park else
        ("YIELD_0925_UNCOND_PLAN_A" if is_uncond_held else "YIELD_0925_FOR_HIGHER_PRIORITY")
    )
    sell_meta["yield_price_tier"] = (
        "YIELD_MANUAL_PARK" if is_manual_park else
        ("YIELD_A2_TECH_TOP2_PLAN_A" if is_a2_yield else ("YIELD_DULI4B_PLAN_A" if is_duli4b_held else ("YIELD_ABN12_PLAN_A" if is_abn_held else "YIELD_20CM")))
    )
    sell_meta["yield_held_strategy"] = held_strat
    sell_meta["yield_for_strategy"] = buy_strat
    sell_meta["yield_prev_ret"] = round(prev_ret_f, 5)
    sell_meta["sell_plan_note"] = (
        f"09:25命中S6.1买单({buy_strat})，手工/停泊持仓 {held_code} 自动9999开盘清仓边卖边买换仓"
        if is_manual_park else
        (
            f"S6.2 astock2可让位仓plan_A无条件09:25让位给正常S6.1买单({buy_strat}): {held_code} ({held_strat})开盘清仓腾槽"
            if is_a2_yield else
            (
                f"S6.0 plan_A无条件09:25让位给高顺位策略({buy_strat}): {held_code} ({held_strat})开盘清仓腾槽"
                if is_uncond_held else
                f"09:25让位给高顺位策略({buy_strat}): {held_code} ({held_strat}, 昨收{prev_ret_f*100:+.2f}%<19.5%)开盘清仓腾槽"
            )
        )
    )
    return buy, sell, pick_meta, sell_meta

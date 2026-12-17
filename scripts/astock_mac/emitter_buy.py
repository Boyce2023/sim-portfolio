# -*- coding: utf-8 -*-
"""astock_mac.emitter_buy — 买单优先级路由、零梯队晋升、手工覆盖与追价上限计算。"""
from __future__ import annotations

import datetime
import math
import sys
from typing import Any

from cn_trading_calendar import prev_cn_trading_day
import fast_shadow_4piece_today as sh21

from astock_mac.astock2_resonance import (
    load_astock2_top2_pit,
    pick_tech_track_meta,
)
from astock_mac.common import (
    lookup_prev_close_pit as _lookup_prev_close_table1,
    now_cst,
    parse_code_set as _parse_code_set,
    to_qmt_code,
)
from astock_mac.emitter_config import (
    ACTIVE_BUY_STRATEGIES,
    RANGLU_20CM_STRATEGIES,
    RETIRED_BUY_STRATEGIES,
    STRAT_ID_MAP,
    TIER2_ABN_STRATEGIES,
    _em,
    default_buy_params,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

A2_TECH_TOP2_YIELD_STRATEGY = "s_a2_tech_top2_yield"
_CARD_PRIO_MAP = {
    "s_5ban": 0.1,
    "s_duli_kayidong": 0.2,
    "s_3to4": 1.0,
    "s_high": 2.0,
    "s_2to3": 4.0,
    "s_4to5": 4.5,
    "s_1to2": 5.0,
}
_T1_S_TIERS = frozenset({"3to4_S(>=102)", "high_S(>=96)"})
_A1_A4_BAD_TOKENS = ("A1_", "A2_", "A3_", "A4_", "zdjk", "重点监控", "reg_letter", "space10", "space30")


def _append_tier0_note(pick_meta: dict, msg: str) -> None:
    if not msg:
        return
    prev = str(pick_meta.get("tier0_note") or "").strip()
    pick_meta["tier0_note"] = f"{prev} | {msg}" if prev else msg


def _fetch_tier0_live_quotes(
    cands: list[dict],
    lim_ratio: float,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
) -> tuple[dict, str]:
    q_map = dict(live_quotes or {})
    need_syms = []
    for x in cands:
        c6_x = str(x.get("code") or "").zfill(6)
        pre_x = round(float(x.get("close") or 0.0), 2)
        if mock_open and c6_x in mock_open and pre_x > 0.0:
            op_m = round(pre_x * (1.0 + float(mock_open[c6_x])), 2)
            zt_m = round(math.floor(pre_x * (1.0 + lim_ratio) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
            q_map[c6_x] = {
                "pre": pre_x, "open": op_m, "raw_open": op_m,
                "zt": zt_m, "is_yizi": bool(op_m >= zt_m - 0.005), "q_dt": "MOCK_LIVE", "q_hhmm": "0925",
            }
        elif c6_x not in q_map and live_quotes is None:
            need_syms.append(("sh" if c6_x.startswith("6") else "sz") + c6_x)
    if need_syms:
        try:
            q_map.update(_em('sh21', sh21).fetch_qq(need_syms))
        except Exception as exc_q:
            return q_map, f"{type(exc_q).__name__}"
    return q_map, ""


def _is_duli20cm_eligible(x: dict) -> tuple[bool, str]:
    c6_x = str(x.get("code") or "").zfill(6)
    if not c6_x.startswith(("300", "301", "688", "689")):
        return False, f"{c6_x}非20cm双创代码"
    if not bool(x.get("actionable")):
        return False, f"{c6_x}未通过actionable门槛"
    if bool(x.get("reg_veto", False)):
        return False, f"{c6_x}触发监管风险否决"
    if (x.get("base_ok") is False) or (x.get("p1_ok") is False) or (x.get("p2_ok") is False):
        return False, f"{c6_x}未通过L5基础/机构/成交额门"
    if x.get("resonance_status", "OK") != "OK":
        return False, f"{c6_x}Table2共振不可用({x.get('resonance_status')})"
    if (x.get("best_sub_brk") is not None) and int(x.get("best_sub_brk")) != 0:
        return False, f"{c6_x}主线断裂(best_sub_brk={x.get('best_sub_brk')})"
    if (x.get("sc_6pt") is not None) and int(x.get("sc_6pt")) < 3:
        return False, f"{c6_x}6分卡未过({x.get('sc_6pt')}<3)"
    if (x.get("lhb_inst_net_1d_yi") is not None) and float(x.get("lhb_inst_net_1d_yi")) < 0.50:
        return False, f"{c6_x}1日机构<0.50亿"
    if (x.get("inst_1d_mkt1t_norm") is not None) and float(x.get("inst_1d_mkt1t_norm")) < 0.50:
        return False, f"{c6_x}万亿归一<0.50"
    return True, ""


def _try_promote_tier0_duli5b(
    buy: dict,
    pick_meta: dict,
    res_dc: dict | None,
    sig_dt_v22: str,
    dc_asof: str,
    asof_ok: bool,
    premarket: bool,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    exclude_codes: set[str] | None = None,
) -> bool:
    excl = exclude_codes or set()
    core1_obj = (res_dc or {}).get("core1_5board") or {}
    c1_act = [x for x in (core1_obj.get("candidates") or []) if x.get("actionable")]
    if not c1_act:
        return False
    if excl:
        c1_kept = [x for x in c1_act if str(x.get("code") or "").zfill(6) not in excl]
        if len(c1_kept) < len(c1_act):
            dropped = [str(x.get("code") or "").zfill(6) for x in c1_act if str(x.get("code") or "").zfill(6) in excl]
            _append_tier0_note(pick_meta, f"人工排除独立五板 {','.join(dropped)}")
        c1_act = c1_kept
        if not c1_act:
            return False
    pick_meta["tier0_duli5b_cands"] = [
        {
            "code": str(x.get("code") or "").zfill(6),
            "name": str(x.get("name") or ""),
            "mkt": str(x.get("mkt") or ""),
            "streak": int(x.get("streak") or 0),
            "cap_open_55": x.get("cap_open_55"),
            "ref_95_line": x.get("ref_95_line"),
        }
        for x in c1_act
    ]
    if premarket:
        _append_tier0_note(pick_meta, f"盘前模式: 独立五板候选 {len(c1_act)} 只待09:25竞价确认")
        return False
    if not asof_ok:
        _append_tier0_note(pick_meta, f"Table1基准日滞后(dc={dc_asof} != sig={sig_dt_v22}), 跳过独立五板")
        return False
    q_5b, q_err = _fetch_tier0_live_quotes(c1_act, 0.10, live_quotes, mock_open)
    if q_err:
        _append_tier0_note(pick_meta, f"独立五板实时行情拉取失败({q_err})")
    skip_reasons = []
    for x in c1_act:
        c6_x = str(x.get("code") or "").zfill(6)
        rq = q_5b.get(c6_x) or {}
        q_dt_x = str(rq.get("q_dt") or "")
        q_hhmm_x = str(rq.get("q_hhmm") or "")
        q_time_ok = (not q_hhmm_x) or (len(q_hhmm_x) == 4 and q_hhmm_x.isdigit() and q_hhmm_x >= "0925")
        if not ((q_dt_x == "MOCK_LIVE") or (((not sig_dt_v22) or (q_dt_x > sig_dt_v22)) and q_time_ok)):
            skip_reasons.append(f"{c6_x}未到09:25锁定竞价(q_dt={q_dt_x or '无'},hhmm={q_hhmm_x or '无'})")
            continue
        pre_c = round(float(rq.get("pre") or x.get("close") or 0.0), 2)
        open_px = round(float(rq["raw_open"] if ("raw_open" in rq) else (rq.get("open") or 0.0)), 2)
        zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else 0.0
        cap55 = round(float(x.get("cap_open_55") or (pre_c * 1.055 if pre_c > 0.0 else 0.0)), 2)
        is_yizi = bool(rq.get("is_yizi", False)) or (zt_px > 0.0 and open_px >= zt_px - 0.005)
        if pre_c <= 0.0 or open_px <= 0.0 or zt_px <= 0.0:
            skip_reasons.append(f"{c6_x}今开无效/停牌(open={open_px})")
            continue
        if is_yizi:
            skip_reasons.append(f"{c6_x}一字涨停买不到(open={open_px:.2f})")
            continue
        if open_px > cap55 + 1e-6:
            skip_reasons.append(f"{c6_x}高开>{cap55:.2f}(open={open_px:.2f})")
            continue
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_STRATEGY"] = "s_5ban"
        buy["BUY_CODE"] = to_qmt_code(c6_x)
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = "s_5ban"
        pick_meta["score"] = int(x.get("streak") or 0)
        pick_meta["tier"] = "tier0_duli_5b"
        pick_meta["open_pct"] = round(open_px / pre_c - 1.0, 5)
        pick_meta["prev_close"] = pre_c
        pick_meta["tier0_promoted"] = True
        pick_meta["tier0_ref_95_line"] = x.get("ref_95_line")
        pick_meta["v22_pick"] = f"[零梯队]独立五板 {c6_x} {x.get('name', '')}({x.get('streak', 5)}板, 今开{open_px:.2f}<=上限{cap55:.2f})"
        pick_meta["tier0_note"] = f"零梯队独立五板触发 {c6_x} open={open_px:.2f}<=上限{cap55:.2f}, 压制7策略主仓"
        return True
    if skip_reasons:
        _append_tier0_note(pick_meta, "独立五板未触发(" + "; ".join(skip_reasons) + ")")
    return False


def _try_promote_tier0_duli_kayidong(
    buy: dict,
    pick_meta: dict,
    res_kayidong: dict | None,
    sig_dt_v22: str,
    premarket: bool,
    exclude_codes: set[str] | None = None,
) -> bool:
    if not isinstance(res_kayidong, dict):
        return False
    excl = exclude_codes or set()
    kd_sig = str(res_kayidong.get("sig_date") or "").strip()[:10]
    cands_raw = (
        res_kayidong.get("premarket_candidates")
        or res_kayidong.get("candidates")
        or ([res_kayidong["pick"]] if isinstance(res_kayidong.get("pick"), dict) else [])
    )
    pick_meta["tier0_kayidong_cands"] = [
        {
            "code": str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6),
            "name": str(x.get("name") or ""),
            "streak": int(x.get("streak") or 0),
            "pw_sub": str(x.get("pw_sub") or ""),
            "sp10_t": x.get("sp10_t"),
            "sp30_t": x.get("sp30_t"),
            "t_amt_yi": x.get("t_amt_yi"),
            "px_95_limit": x.get("px_95_limit"),
            "open_px": x.get("open_px"),
            "open_ret_pct": x.get("open_ret_pct"),
            "open_pass": x.get("open_pass"),
            "blocked_exclude": bool(x.get("blocked_exclude", False)),
        }
        for x in cands_raw
        if isinstance(x, dict)
    ]

    try:
        import independent_regime_guard as _irg
        paused, pause_reason = _irg.is_strategy_manually_paused("s_duli_kayidong")
    except Exception as exc_pause:
        paused, pause_reason = False, ""
        _append_tier0_note(pick_meta, f"独立卡异动人工暂停检查异常({type(exc_pause).__name__}:{exc_pause})")

    if paused or bool(res_kayidong.get("manually_paused", False)):
        eff_pause = pause_reason or str(res_kayidong.get("pause_reason") or "人工暂停")
        pick_meta["tier0_kayidong_paused"] = True
        pick_meta["tier0_kayidong_pause_reason"] = eff_pause
        _append_tier0_note(pick_meta, f"独立卡异动人工暂停跳过({eff_pause})")
        return False

    if premarket:
        if cands_raw:
            _append_tier0_note(pick_meta, f"盘前模式: 独立卡异动候选 {len(cands_raw)} 只待09:25竞价确认")
        elif res_kayidong.get("veto_reason"):
            _append_tier0_note(pick_meta, f"盘前模式: 独立卡异动跳过({res_kayidong['veto_reason']})")
        return False

    if sig_dt_v22 and (kd_sig != sig_dt_v22):
        _append_tier0_note(pick_meta, f"Table1基准日滞后(kayidong={kd_sig or '空'} != sig={sig_dt_v22}), 跳过独立卡异动")
        return False

    if res_kayidong.get("vol_gate_ok") is False:
        if cands_raw or res_kayidong.get("veto_reason"):
            _append_tier0_note(pick_meta, f"独立卡异动大盘门关闭({res_kayidong.get('veto_reason') or '成交额不在[1.3T,2.2T)'})")
        return False

    if not res_kayidong.get("triggered"):
        rej_msgs = []
        for x in cands_raw:
            if not isinstance(x, dict):
                continue
            cx = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
            rsn = str(x.get("open_reject_reason") or ("排除/同股锁" if x.get("blocked_exclude") else ""))
            if cx and rsn:
                rej_msgs.append(f"{cx}:{rsn}")
        if rej_msgs:
            _append_tier0_note(pick_meta, "独立卡异动未触发(" + "; ".join(rej_msgs) + ")")
        return False

    cands_try = [
        x for x in (
            res_kayidong.get("triggered_candidates")
            or ([res_kayidong["pick"]] if isinstance(res_kayidong.get("pick"), dict) else [])
        )
        if isinstance(x, dict)
    ]
    skip_reasons: list[str] = []
    for pk in cands_try:
        c6 = str(pk.get("code6") or pk.get("code") or "").strip().split(".")[0].zfill(6)
        if not c6 or (not c6.isdigit()):
            continue
        if c6 in excl:
            _append_tier0_note(pick_meta, f"人工排除独立卡异动 {c6}")
            continue
        if bool(pk.get("blocked_exclude", False)):
            skip_reasons.append(f"{c6}同股在持锁定")
            continue
        pre_c = round(float(pk.get("pre_close") or pk.get("close_sig") or 0.0), 2)
        open_px = round(float(pk.get("open_px") or 0.0), 2)
        zt_px = round(float(pk.get("zt_px") or 0.0), 2)
        if zt_px <= 0.0 and pre_c > 0.0:
            zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        dt_px = round(float(pk.get("dt_px") or 0.0), 2)
        if dt_px <= 0.0 and pre_c > 0.0:
            dt_px = round(math.floor(pre_c * 0.90 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
        open_ret = pk.get("open_ret")
        if open_ret is None and pre_c > 0.0 and open_px > 0.0:
            open_ret = open_px / pre_c - 1.0
        is_yizi = bool(pk.get("is_yizi_open", False)) or (zt_px > 0.0 and open_px >= zt_px - 0.005)
        is_dt = bool(pk.get("is_locked_dt_open", False)) or (dt_px > 0.0 and open_px <= dt_px + 0.005)
        if pre_c <= 0.0 or open_px <= 0.0 or zt_px <= 0.0 or open_ret is None:
            skip_reasons.append(f"{c6}今开无效/停牌(open={open_px})")
            continue
        open_ret_f = float(open_ret)
        if is_yizi:
            skip_reasons.append(f"{c6}一字涨停买不到(open={open_px:.2f})")
            continue
        if is_dt:
            skip_reasons.append(f"{c6}跌停开盘不可买(open={open_px:.2f})")
            continue
        if open_ret_f >= 0.095:
            skip_reasons.append(f"{c6}高开{open_ret_f*100:.2f}%>=+9.5%")
            continue

        t_amt_yi = float(pk.get("t_amt_yi") or pk.get("amt_yi") or 0.0)
        px_95 = round(float(pk.get("px_95_limit") or pk.get("ref_95_line") or 0.0), 2)
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_STRATEGY"] = "s_duli_kayidong"
        buy["BUY_CODE"] = to_qmt_code(c6)
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = "s_duli_kayidong"
        pick_meta["wire_buy_strategy"] = "s_duli_kayidong"
        pick_meta["tier"] = "tier0_duli_kayidong"
        pick_meta["score"] = round(float(t_amt_yi), 2)
        pick_meta["open_pct"] = round(open_ret_f, 5)
        pick_meta["prev_close"] = pre_c
        pick_meta["tier0_promoted"] = True
        pick_meta["tier0_ref_95_line"] = px_95
        pick_meta["v22_pick"] = (
            f"[零梯队P0.2]独立卡异动 {c6} {pk.get('name', '')}"
            f"({pk.get('streak', '')}B/{pk.get('pw_sub', '')}, 今开{open_px:.2f} {open_ret_f*100:+.2f}%, 95%止盈={px_95:.2f})"
        )
        _append_tier0_note(
            pick_meta,
            f"零梯队独立卡异动(P0.2)触发 {c6} open={open_px:.2f}({open_ret_f*100:+.2f}%)<+9.5%, 压制主仓与让路腿",
        )
        return True
    if skip_reasons:
        _append_tier0_note(pick_meta, "独立卡异动未触发(" + "; ".join(skip_reasons) + ")")
    return False


def _try_promote_tier0_duli20cm(
    buy: dict,
    pick_meta: dict,
    res_dc: dict | None,
    sig_dt_v22: str,
    dc_asof: str,
    asof_ok: bool,
    premarket: bool,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    exclude_codes: set[str] | None = None,
) -> bool:
    excl = exclude_codes or set()
    core2_obj = (res_dc or {}).get("core2_20cm_inst08") or {}
    l6b_sw = core2_obj.get("l6b_switch") or core2_obj.get("switch") or {}
    core2_on = bool(l6b_sw.get("on", False))
    if isinstance(res_dc, dict) and ("core2_on" in res_dc):
        core2_on = core2_on and bool(res_dc.get("core2_on"))
    c2_raw = core2_obj.get("candidates_ge_08") or core2_obj.get("candidates") or []
    c2_act = []
    veto_reasons = []
    for x in c2_raw:
        ok_el, rsn_el = _is_duli20cm_eligible(x)
        if ok_el:
            c2_act.append(x)
        elif x.get("actionable") or x.get("reg_veto"):
            veto_reasons.append(rsn_el)
    if any(x.get("rank_score") is not None for x in c2_act):
        c2_act.sort(key=lambda x: (-float(x.get("rank_score") or 0.0), -float(x.get("amt_yi") or 0.0), str(x.get("code") or "")))
    if veto_reasons and (not c2_act):
        _append_tier0_note(pick_meta, "独立20cm候选被拦截(" + "; ".join(veto_reasons) + ")")
        return False
    if not c2_act:
        return False
    if excl:
        c2_kept = [x for x in c2_act if str(x.get("code") or "").zfill(6) not in excl]
        if len(c2_kept) < len(c2_act):
            dropped = [str(x.get("code") or "").zfill(6) for x in c2_act if str(x.get("code") or "").zfill(6) in excl]
            _append_tier0_note(pick_meta, f"人工排除独立20cm {','.join(dropped)}")
        c2_act = c2_kept
        if not c2_act:
            return False
    pick_meta["tier0_duli20cm_cands"] = [
        {
            "code": str(x.get("code") or "").zfill(6),
            "name": str(x.get("name") or ""),
            "sc_6pt": x.get("sc_6pt"),
            "rank_score": x.get("rank_score"),
            "lhb_inst_net_1d_yi": x.get("lhb_inst_net_1d_yi"),
            "inst_1d_mkt1t_norm": x.get("inst_1d_mkt1t_norm"),
            "dual_t4": x.get("dual_t4"),
        }
        for x in c2_act
    ]
    if not core2_on:
        _append_tier0_note(pick_meta, f"独立20cm L6b开关关({l6b_sw.get('status', 'OFF')}), 退回7策略主仓")
        return False
    if premarket:
        _append_tier0_note(pick_meta, f"盘前模式: 独立20cm候选 {len(c2_act)} 只待09:25竞价确认")
        return False
    if not asof_ok:
        _append_tier0_note(pick_meta, f"Table1基准日滞后(dc={dc_asof} != sig={sig_dt_v22}), 跳过独立20cm")
        return False
    q_20, q_err = _fetch_tier0_live_quotes(c2_act, 0.20, live_quotes, mock_open)
    if q_err:
        _append_tier0_note(pick_meta, f"独立20cm实时行情拉取失败({q_err})")
    skip_reasons = []
    for x in c2_act:
        c6_x = str(x.get("code") or "").zfill(6)
        rq = q_20.get(c6_x) or {}
        q_dt_x = str(rq.get("q_dt") or "")
        q_hhmm_x = str(rq.get("q_hhmm") or "")
        q_time_ok = (not q_hhmm_x) or (len(q_hhmm_x) == 4 and q_hhmm_x.isdigit() and q_hhmm_x >= "0925")
        if not ((q_dt_x == "MOCK_LIVE") or (((not sig_dt_v22) or (q_dt_x > sig_dt_v22)) and q_time_ok)):
            skip_reasons.append(f"{c6_x}未到09:25锁定竞价(q_dt={q_dt_x or '无'},hhmm={q_hhmm_x or '无'})")
            continue
        pre_c = round(float(rq.get("pre") or x.get("close") or 0.0), 2)
        open_px = round(float(rq["raw_open"] if ("raw_open" in rq) else (rq.get("open") or 0.0)), 2)
        zt_px = round(math.floor(pre_c * 1.20 * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else 0.0
        is_yizi = bool(rq.get("is_yizi", False)) or (zt_px > 0.0 and open_px >= zt_px - 0.005)
        if pre_c <= 0.0 or open_px <= 0.0 or zt_px <= 0.0:
            skip_reasons.append(f"{c6_x}今开无效/停牌(open={open_px})")
            continue
        if is_yizi:
            skip_reasons.append(f"{c6_x}一字20cm涨停买不到(open={open_px:.2f})")
            continue
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_STRATEGY"] = "s_duli_20cm"
        buy["BUY_CODE"] = to_qmt_code(c6_x)
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        buy["BUY_CANCEL_HHMM"] = 0
        pick_meta["strategy"] = "s_duli_20cm"
        pick_meta["score"] = x.get("sc_6pt")
        pick_meta["tier"] = "tier0_duli_20cm"
        pick_meta["open_pct"] = round(open_px / pre_c - 1.0, 5)
        pick_meta["prev_close"] = pre_c
        pick_meta["tier0_promoted"] = True
        pick_meta["tier0_rank_score"] = x.get("rank_score")
        pick_meta["v22_pick"] = (
            f"[零梯队]独立20cm {c6_x} {x.get('name', '')}"
            f"(6分={x.get('sc_6pt', '?')}, rank={x.get('rank_score', '?')}, 今开{open_px:.2f})"
        )
        _append_tier0_note(pick_meta, f"零梯队独立20cm触发 {c6_x} open={open_px:.2f}<zt={zt_px:.2f}, 压制7策略主仓")
        return True
    if skip_reasons:
        _append_tier0_note(pick_meta, "独立20cm未触发(" + "; ".join(skip_reasons) + "), 退回7策略主仓")
    return False


def _populate_override_kayidong_ref95(pick_meta: dict, c6: str, trade_date: str) -> None:
    px95_ov = 0.0
    try:
        import s44_rules_engine as _eng
        target_td = str(trade_date or "").strip()[:10] or now_cst().strftime("%Y-%m-%d")
        cal_ov = _eng.get_sfc_calendar()
        exp_sig = prev_cn_trading_day(target_td)
        if cal_ov:
            prevs_ov = [d for d in cal_ov if d < target_td]
            sig_ov = exp_sig if exp_sig in cal_ov else (prevs_ov[-1] if prevs_ov else "")
            if sig_ov:
                abn_ov = _eng.compute_abn_spaces_with_reset(c6, sig_ov)
                raw95 = float(abn_ov.get("px_95_limit") or 0.0)
                if 0.0 < raw95 < 99990.0:
                    px95_ov = round(raw95, 2)
    except Exception as exc_ov95:
        print(f"[WARN_OVERRIDE_KAYIDONG_PX95] {c6} {trade_date}: {type(exc_ov95).__name__}:{exc_ov95}", file=sys.stderr)
    pick_meta["tier0_ref_95_line"] = px95_ov


def _apply_open_direct_chase_cap(buy: dict, pick_meta: dict) -> None:
    """V25.3 分策略分化 OPEN_DIRECT 追价上限: s_20cm_l4_v11 -> 2.0%, s_duli_20cm -> 2.5%, 其余 3.5%."""
    if buy.get("BUY_MODE") == "OPEN_DIRECT":
        _eff_b_raw = str((pick_meta or {}).get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
        _eff_b_sid = STRAT_ID_MAP.get(_eff_b_raw, _eff_b_raw)
        if _eff_b_sid == A2_TECH_TOP2_YIELD_STRATEGY:
            _src_raw = str((pick_meta or {}).get("source_strategy") or "").strip()
            _eff_b_sid = STRAT_ID_MAP.get(_src_raw, _src_raw) or _eff_b_sid
        if _eff_b_sid == "s_20cm_l4_v11":
            buy["BUY_OPEN_MAX_CHASE_PCT"] = 2.0
        elif _eff_b_sid == "s_duli_20cm":
            buy["BUY_OPEN_MAX_CHASE_PCT"] = 2.5
        else:
            buy["BUY_OPEN_MAX_CHASE_PCT"] = 3.5


def _apply_manual_override_buy(
    buy: dict,
    pick_meta: dict,
    override_buy: str,
    cards: list[dict],
    res_dc: dict | None,
    premarket: bool,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    trade_date: str = "",
) -> tuple[dict, dict]:
    raw_ov = str(override_buy or "").strip()
    if raw_ov.upper() in ("NONE", "EMPTY", "SKIP", "NO"):
        pick_meta["manual_override"] = "NONE"
        pick_meta["v22_pick"] = "人工指定今日不买(仅保留持仓卖单)"
        pick_meta["buy_guard_note"] = "人工指定 BUY_MODE=NONE"
        return buy, pick_meta

    parts = raw_ov.split(":", 1)
    c6 = parts[0].strip().upper().split(".")[0]
    if not (c6.isdigit() and len(c6) <= 6):
        pick_meta["manual_override"] = raw_ov
        pick_meta["buy_guard_note"] = f"人工指定代码无效({raw_ov}), 安全置 BUY_MODE=NONE"
        return buy, pick_meta
    c6 = c6.zfill(6)
    explicit_strat = parts[1].strip() if len(parts) > 1 else ""
    if explicit_strat:
        explicit_strat = STRAT_ID_MAP.get(explicit_strat, explicit_strat if explicit_strat.startswith("s_") else f"s_{explicit_strat}")

    qmt_code = to_qmt_code(c6)
    matched_card = next((c for c in cards if str(c.get("code") or "").split(".")[0][-6:].zfill(6) == c6), None)
    if matched_card is not None:
        raw_s = str(matched_card.get("strategy") or "").strip()
        strat_id = explicit_strat or STRAT_ID_MAP.get(raw_s, raw_s if raw_s.startswith("s_") else f"s_{raw_s}")
        open_px = round(float(matched_card.get("open_px") or 0.0), 2)
        zt_px = round(float(matched_card.get("zt_px") or 0.0), 2)
        prev_c = round(float(matched_card.get("prev_close") or 0.0), 2)
        is_cond = bool(matched_card.get("is_conditional", False))
        trig_px = round(float(matched_card.get("trigger_px") or 0.0), 2)
        pick_meta["strategy"] = strat_id
        pick_meta["score"] = matched_card.get("score")
        pick_meta["tier"] = str(matched_card.get("tier") or "manual_override")
        pick_meta["open_pct"] = matched_card.get("open_pct")
        pick_meta["prev_close"] = prev_c
        pick_meta["manual_override"] = f"{qmt_code}({strat_id})"
        pick_meta["v22_pick"] = f"[人工指定] {c6} {matched_card.get('name', '')} ({strat_id})"
        if strat_id == "s_duli_kayidong":
            _populate_override_kayidong_ref95(pick_meta, c6, trade_date)
        if premarket or open_px <= 0.0 or zt_px <= 0.0:
            pick_meta["buy_guard_note"] = f"盘前或参考价缺失(open={open_px}, zt={zt_px}), 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        buy["BUY_STRATEGY"] = strat_id
        buy["BUY_CODE"] = qmt_code
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px
        if is_cond and trig_px > 0.0:
            buy["BUY_MODE"] = "BREAKOUT"
            buy["BUY_TRIGGER_PX"] = trig_px
            buy["BUY_CANCEL_HHMM"] = _resolve_breakout_cancel_hhmm(strat_id)
        else:
            buy["BUY_MODE"] = "OPEN_DIRECT"
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_CANCEL_HHMM"] = 0
        return buy, pick_meta

    limit_ratio = 0.20 if c6.startswith(("300", "301", "688", "689")) else 0.10
    strat_id = explicit_strat or ("s_20cm_l4_v11" if limit_ratio == 0.20 else "s_2to3")
    if strat_id in _em('RETIRED_BUY_STRATEGIES', RETIRED_BUY_STRATEGIES):
        pick_meta["strategy"] = strat_id
        pick_meta["manual_override"] = f"{qmt_code}({strat_id})"
        pick_meta["buy_guard_note"] = f"策略 {strat_id} 已彻底退役，拒绝发射买入信号，安全置 BUY_MODE=NONE"
        return buy, pick_meta
    wire_strat = "s_20cm" if strat_id in RANGLU_20CM_STRATEGIES else ("s_5ban" if strat_id in TIER2_ABN_STRATEGIES else strat_id)
    td_ref = str(trade_date or "").strip()[:10]
    if not td_ref and isinstance(res_dc, dict):
        td_ref = str(res_dc.get("buy_date") or "").strip()[:10]
    pre_ov_fb = _em('_lookup_prev_close_table1', _lookup_prev_close_table1)(qmt_code, td_ref) if (mock_open and c6 in mock_open and live_quotes is None and td_ref) else 0.0
    q_map, q_err = _fetch_tier0_live_quotes([{"code": c6, "close": pre_ov_fb}], limit_ratio, live_quotes, mock_open)
    rq = q_map.get(c6) or {}
    pre_c = round(float(rq.get("pre") or 0.0), 2)
    open_px = round(float(rq["raw_open"] if ("raw_open" in rq) else (rq.get("open") or 0.0)), 2)
    zt_px = round(math.floor(pre_c * (1.0 + limit_ratio) * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pre_c > 0.0 else 0.0
    pick_meta["strategy"] = strat_id
    if wire_strat != strat_id or strat_id == "s_duli_kayidong":
        pick_meta["wire_buy_strategy"] = wire_strat
    pick_meta["tier"] = "manual_override"
    pick_meta["prev_close"] = pre_c
    pick_meta["open_pct"] = round(open_px / pre_c - 1.0, 5) if pre_c > 0.0 and open_px > 0.0 else None
    pick_meta["manual_override"] = f"{qmt_code}({strat_id})"
    pick_meta["v22_pick"] = f"[人工指定] {c6} ({strat_id}, 今开{open_px:.2f})"
    if strat_id == "s_duli_kayidong":
        _populate_override_kayidong_ref95(pick_meta, c6, td_ref)
    if premarket or open_px <= 0.0 or zt_px <= 0.0:
        pick_meta["buy_guard_note"] = f"人工指定票实时行情不可用(open={open_px}, zt={zt_px}, err={q_err}), 安全置 BUY_MODE=NONE"
        return buy, pick_meta
    buy["BUY_STRATEGY"] = wire_strat
    buy["BUY_CODE"] = qmt_code
    buy["BUY_OPEN_REF_PX"] = open_px
    buy["BUY_LIMIT_PX"] = zt_px
    try:
        ref_d = datetime.date.fromisoformat(td_ref) if td_ref else now_cst().date()
    except Exception:
        ref_d = now_cst().date()
    is_mon = (ref_d.weekday() == 0)
    if wire_strat == "s_1to2" and (not is_mon) and pre_c > 0.0:
        buy["BUY_MODE"] = "BREAKOUT"
        buy["BUY_TRIGGER_PX"] = min(zt_px, round(max(open_px * 1.012, pre_c * 1.065), 2))
        buy["BUY_CANCEL_HHMM"] = 1130
    elif wire_strat == "s_3to4" and pre_c > 0.0:
        buy["BUY_MODE"] = "BREAKOUT"
        buy["BUY_TRIGGER_PX"] = min(zt_px, round(max(open_px, pre_c * 1.065), 2))
        buy["BUY_CANCEL_HHMM"] = 1030
    elif wire_strat == "s_high" and pre_c > 0.0 and open_px < pre_c:
        buy["BUY_MODE"] = "BREAKOUT"
        buy["BUY_TRIGGER_PX"] = min(zt_px, round(open_px * 1.015, 2))
        buy["BUY_CANCEL_HHMM"] = 1130
    else:
        buy["BUY_MODE"] = "OPEN_DIRECT"
        buy["BUY_TRIGGER_PX"] = 0.0
        buy["BUY_CANCEL_HHMM"] = 0
    return buy, pick_meta


def _resolve_breakout_cancel_hhmm(strat_id: str) -> int:
    if strat_id in ("s_1to2", "s_high"):
        return 1130
    if strat_id in ("s_3to4", "s_4to5"):
        return 1030
    return 0


def _find_best_4to5_candidate(
    res_v22: dict,
    cards: list[dict],
    excl: set[str],
    norm_fn,
) -> tuple[dict, dict] | None:
    """Locate highest-priority passed non-excluded s_4to5 candidate across top3_cards and cand_4to5."""
    for c in cards:
        c6 = str(c.get("code") or "").split(".")[0][-6:].zfill(6)
        if c6 and c6 not in excl and norm_fn(str(c.get("strategy") or "")) == "s_4to5":
            p_obj = {"code": c6, "strategy": "4to5", "score": c.get("score"), "tier": str(c.get("tier") or "")}
            return p_obj, c
    raw_pool = list(res_v22.get("cand_4to5") or []) + list((res_v22.get("_details") or {}).get("p_45") or [])
    passed_45 = [
        x for x in raw_pool
        if bool(x.get("passed")) and str(x.get("code") or "").split(".")[0][-6:].zfill(6) not in excl
    ]
    if not passed_45:
        return None
    passed_45.sort(key=lambda x: (-float(x.get("score") or 0.0), str(x.get("code") or "").zfill(6)))
    top = passed_45[0]
    c6 = str(top.get("code") or "").split(".")[0][-6:].zfill(6)
    pre_c = round(float(top.get("px_d4") or top.get("prev_close") or 0.0), 2)
    op_px = round(float(top.get("open") or top.get("open_px") or 0.0), 2)
    op_pct = top.get("open_pct")
    if op_pct is None and pre_c > 0.0 and op_px > 0.0:
        op_pct = op_px / pre_c - 1.0
    zt_px = round(float(top.get("zt_px") or 0.0), 2)
    if zt_px <= 0.0 and pre_c > 0.0:
        zt_px = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    sc = top.get("score")
    tier = str(top.get("tier") or ("4to5_S(>=120)" if float(sc or 0.0) >= 120.0 else "4to5_A(114-119)"))
    synth_card = {
        "code": c6,
        "name": str(top.get("name") or c6),
        "strategy": "4to5",
        "score": sc,
        "tier": tier,
        "prev_close": pre_c,
        "open_px": op_px,
        "open_pct": op_pct,
        "zt_px": zt_px,
        "is_conditional": bool(top.get("is_conditional", False)),
        "trigger_px": float(top.get("trigger_px") or 0.0),
    }
    return {"code": c6, "strategy": "4to5", "score": sc, "tier": tier}, synth_card


def _extract_shigh_cb_paused(res_v22: dict | None) -> tuple[bool, str]:
    """Extract s_high preW1 two-loss CB paused flag from res_v22 / cb_state / _details.ch."""
    if not isinstance(res_v22, dict):
        return False, ""
    if "cb_paused" in res_v22 and res_v22.get("cb_paused") is not None:
        return bool(res_v22.get("cb_paused")), str(res_v22.get("cb_reason") or "")
    for k in ("s_high_cb_state", "cb_state"):
        st = res_v22.get(k)
        if isinstance(st, dict) and ("cb_paused" in st or "paused" in st):
            return bool(st.get("cb_paused", st.get("paused", False))), str(st.get("cb_reason") or st.get("reason") or "")
    ch = (res_v22.get("_details") or {}).get("ch")
    if isinstance(ch, dict) and ("cb_paused" in ch or isinstance(ch.get("cb_state"), dict)):
        cs = ch.get("cb_state") if isinstance(ch.get("cb_state"), dict) else {}
        return bool(ch.get("cb_paused", cs.get("cb_paused", cs.get("paused", False)))), str(ch.get("cb_reason") or cs.get("cb_reason") or "")
    return False, ""


def _norm_strat_id(raw_s: str) -> str:
    rs = str(raw_s or "").strip()
    if not rs:
        return ""
    return STRAT_ID_MAP.get(rs, rs if rs.startswith("s_") else f"s_{rs}")


def _v22_tier_phase_info(sid: str, tier: str, score: Any, is_cond: bool) -> tuple[int, float, int, float]:
    """Return (is_tier0, tier_grp, phase, prio_val) matching S6.1 total order."""
    pv = _CARD_PRIO_MAP.get(sid, 50.0)
    is_t0 = 0 if pv < 1.0 else 1
    try:
        sc_f = float(score or 0.0)
    except (TypeError, ValueError):
        sc_f = 0.0
    is_s_tier = (
        (sid == "s_3to4" and (tier in _T1_S_TIERS or sc_f >= 102.0))
        or (sid == "s_high" and (tier in _T1_S_TIERS or sc_f >= 96.0))
    )
    if is_t0 == 0:
        return (0, 0.0, 0, pv)
    if is_s_tier:
        return (1, 1.0, 0, pv)
    if sid in ("s_3to4", "s_high", "s_2to3"):
        return (1, 3.0 if is_cond else 2.0, 1 if is_cond else 0, pv)
    return (1, pv, 1 if is_cond else 0, pv)


def _v22_card_sort_key(
    c: dict,
    norm_fn=_norm_strat_id,
    ai_top2_codes: set[str] | None = None,
) -> tuple:
    sid = norm_fn(str(c.get("strategy") or ""))
    c6 = str(c.get("code") or "").split(".")[0][-6:].zfill(6)
    is_c = bool(c.get("is_conditional", False))
    tier = str(c.get("tier") or "")
    try:
        sc_f = float(c.get("score") or 0.0)
    except (TypeError, ValueError):
        sc_f = 0.0
    is_t0, tier_grp, ph, pv = _v22_tier_phase_info(sid, tier, sc_f, is_c)
    hit_ai = 1 if (ai_top2_codes and is_t0 > 0 and c6 in ai_top2_codes) else 0
    return (is_t0, tier_grp, ph, -hit_ai, pv, -sc_f, c6)


def _synth_card_from_det_row(
    row: dict,
    q_map: dict,
    excl: set[str],
    raw_s: str,
    score_k: tuple[str, ...],
    pre_k: tuple[str, ...],
    cond: bool = False,
    trig_px: float = 0.0,
) -> dict | None:
    c6 = str(row.get("code") or row.get("c6") or "").split(".")[0][-6:].zfill(6)
    if not c6 or not c6.isdigit() or c6 in excl:
        return None
    rq = q_map.get(c6) if isinstance(q_map, dict) else {}
    rq = rq if isinstance(rq, dict) else {}
    pre_c = float(rq.get("pre") or 0.0)
    if pre_c <= 0.0:
        for pk in pre_k:
            if row.get(pk) and float(row.get(pk) or 0.0) > 0.0:
                pre_c = float(row[pk])
                break
    op_px = float(rq.get("open") or row.get("open_px") or row.get("open") or row.get("open_p") or 0.0)
    op_pct = row.get("open_pct", row.get("o_pct", rq.get("opct")))
    if op_px <= 0.0 and pre_c > 0.0 and op_pct is not None:
        op_px = round(pre_c * (1.0 + float(op_pct)), 2)
    zt_px = float(rq.get("zt") or row.get("zt_px") or row.get("zt_p") or 0.0)
    if zt_px <= 0.0 and pre_c > 0.0:
        lim = 1.20 if c6.startswith(("300", "301", "688", "689")) else 1.10
        zt_px = round(math.floor(pre_c * lim * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    sc_v = None
    for sk in score_k:
        if row.get(sk) is not None:
            sc_v = row[sk]
            break
    tier_v = str(row.get("tier") or "")
    if not tier_v:
        if raw_s == "3to4" and float(sc_v or 0.0) >= 102.0:
            tier_v = "3to4_S(>=102)"
        elif raw_s == "high" and float(sc_v or 0.0) >= 96.0:
            tier_v = "high_S(>=96)"
        elif raw_s == "4to5":
            tier_v = "4to5_S(>=120)" if float(sc_v or 0.0) >= 120.0 else "4to5_A(114-119)"
        else:
            tier_v = raw_s
    return {
        "code": c6, "name": str(row.get("name") or rq.get("name") or c6), "strategy": raw_s,
        "score": sc_v, "tier": tier_v,
        "prev_close": round(pre_c, 2), "open_px": round(op_px, 2),
        "open_pct": float(op_pct) if op_pct is not None else None,
        "zt_px": round(zt_px, 2), "is_conditional": bool(cond), "trigger_px": round(float(trig_px or 0.0), 2),
    }


def _collect_passed_v22_candidates(
    res_v22: dict,
    cards: list[dict],
    excl: set[str],
    norm_fn,
    sh_cb_paused: bool,
    allowed: set[str],
) -> list[dict]:
    """Collect deduplicated passed candidates across top3_cards, cand_4to5, and _details."""
    by_key: dict[tuple[str, str], dict] = {}

    def _add_card(c: dict | None) -> None:
        if not isinstance(c, dict):
            return
        c6 = str(c.get("code") or "").split(".")[0][-6:].zfill(6)
        sid = norm_fn(str(c.get("strategy") or ""))
        if (not c6) or (not c6.isdigit()) or (c6 in excl) or (sid not in allowed):
            return
        key = (sid, c6)
        prev = by_key.get(key)
        if prev is None or (float(prev.get("open_px") or 0.0) <= 0.0 and float(c.get("open_px") or 0.0) > 0.0):
            by_key[key] = c

    for c in cards:
        _add_card(c)

    det = res_v22.get("_details") if isinstance(res_v22, dict) else None
    det = det if isinstance(det, dict) else {}
    q_map = det.get("q") if isinstance(det.get("q"), dict) else {}

    if "s_3to4" in allowed:
        for r in (det.get("t34_eval") or []):
            if r.get("passed_v22") or r.get("passed_base"):
                is_c = float(r.get("open_pct") or 0.0) < 0.065
                _add_card(_synth_card_from_det_row(r, q_map, excl, "3to4", ("sc_base", "score"), ("px_d3", "prev_close"), cond=is_c, trig_px=float(r.get("trig_px") or 0.0)))
    if ("s_high" in allowed) and (not sh_cb_paused):
        for r in (det.get("hd_eval") or []):
            if r.get("passed_base"):
                is_c = not bool(r.get("is_direct_open", True))
                op_h = float((q_map.get(str(r.get("code") or "").zfill(6)) or {}).get("open") or r.get("open_px") or 0.0)
                _add_card(_synth_card_from_det_row(r, q_map, excl, "high", ("sc_base", "score"), ("close_d1", "prev_close"), cond=is_c, trig_px=(round(op_h * 1.015, 2) if (is_c and op_h > 0) else 0.0)))
    if "s_2to3" in allowed:
        for r in (det.get("p23_v21") or [x for x in (det.get("e23_eval") or []) if x.get("passed_std90")]):
            _add_card(_synth_card_from_det_row(r, q_map, excl, "2to3", ("score",), ("prev_close",)))
    if "s_4to5" in allowed:
        raw_45 = list((res_v22 or {}).get("cand_4to5") or []) + list(det.get("p_45") or [])
        for r in raw_45:
            if bool(r.get("passed")):
                _add_card(_synth_card_from_det_row(r, q_map, excl, "4to5", ("score",), ("px_d4", "prev_close"), cond=bool(r.get("is_conditional", False)), trig_px=float(r.get("trigger_px") or 0.0)))
    if "s_1to2" in allowed:
        for r in (det.get("p_12") or []):
            if r.get("passed_base", True):
                is_c = not bool(r.get("is_direct_open", False))
                pre_12 = float(r.get("pre_c") or 0.0)
                op_12 = float(r.get("open_p") or r.get("open_px") or 0.0)
                trig_12 = round(max(op_12 * 1.012, pre_12 * 1.065), 2) if (is_c and pre_12 > 0 and op_12 > 0) else 0.0
                _add_card(_synth_card_from_det_row(r, q_map, excl, "1to2", ("tot_v18", "tot", "score"), ("pre_c", "prev_close"), cond=is_c, trig_px=trig_12))
    return list(by_key.values())


def _find_fallback_in_res_v22(
    res_v22: dict,
    cards: list[dict],
    excl: set[str],
    norm_fn,
    sh_cb_paused: bool = False,
    allowed_override: set[str] | None = None,
    ai_top2_codes: set[str] | None = None,
) -> dict | None:
    """Fallback across top3_cards and full res_v22 _details/cand_4to5 pools in S6.1 + CProt_aiTop2 order."""
    if allowed_override is not None:
        allowed = set(allowed_override)
    else:
        allowed = set(_em('ACTIVE_BUY_STRATEGIES', ACTIVE_BUY_STRATEGIES)) - RANGLU_20CM_STRATEGIES - TIER2_ABN_STRATEGIES - {"s_fangong"}
    if sh_cb_paused:
        allowed.discard("s_high")

    cands = _collect_passed_v22_candidates(res_v22, cards, excl, norm_fn, sh_cb_paused, allowed)
    if not cands:
        # Preserve legacy priority if matched_cards was non-empty? Already unified with same tier_grp/ph key!
        return None
    cands.sort(key=lambda c: _v22_card_sort_key(c, norm_fn=norm_fn, ai_top2_codes=ai_top2_codes))
    return cands[0]


def _try_apply_v22_cprot_ai_top2(
    res_v22: dict,
    cards: list[dict],
    excl: set[str],
    norm_fn,
    sh_cb_paused: bool,
    premarket: bool,
    cur_c6: str,
    cur_strat_id: str,
    cur_card: dict,
    cur_pick_obj: dict,
    res_a2: dict,
) -> tuple[dict, dict, str, str, dict | None]:
    """[A6] CProt_aiTop2: same-tier same-phase collision priority while strictly protecting Tier-0."""
    ai_top2_codes: set[str] = res_a2.get("ai_top2_codes") or set()
    if (not ai_top2_codes) or (cur_c6 in ai_top2_codes):
        return cur_pick_obj, cur_card, cur_c6, cur_strat_id, None

    cur_tier = str(cur_card.get("tier") or cur_pick_obj.get("tier") or "")
    cur_score = cur_card.get("score") if cur_card.get("score") is not None else cur_pick_obj.get("score")
    cur_cond = bool(cur_card.get("is_conditional", False))
    cur_tp = _v22_tier_phase_info(cur_strat_id, cur_tier, cur_score, cur_cond)
    if cur_tp[0] == 0:
        return cur_pick_obj, cur_card, cur_c6, cur_strat_id, None

    allowed = (set(_em('ACTIVE_BUY_STRATEGIES', ACTIVE_BUY_STRATEGIES)) | {"s_5ban"}) - RANGLU_20CM_STRATEGIES - TIER2_ABN_STRATEGIES - {"s_fangong", "s_duli_20cm"}
    if sh_cb_paused:
        allowed.discard("s_high")

    pool = _collect_passed_v22_candidates(res_v22, cards, excl, norm_fn, sh_cb_paused, allowed)
    same_tp_hits = []
    for c in pool:
        c_sid = norm_fn(str(c.get("strategy") or ""))
        c_code = str(c.get("code") or "").split(".")[0][-6:].zfill(6)
        if c_code not in ai_top2_codes or (c_code == cur_c6 and c_sid == cur_strat_id):
            continue
        c_cond = bool(c.get("is_conditional", False))
        c_tp = _v22_tier_phase_info(c_sid, str(c.get("tier") or ""), c.get("score"), c_cond)
        if c_tp[:3] != cur_tp[:3] or c_tp[0] == 0:
            continue
        if not premarket:
            if float(c.get("open_px") or 0.0) <= 0.0 or float(c.get("zt_px") or 0.0) <= 0.0:
                continue
            if c_cond and float(c.get("trigger_px") or 0.0) <= 0.0:
                continue
        same_tp_hits.append(c)

    if not same_tp_hits:
        return cur_pick_obj, cur_card, cur_c6, cur_strat_id, None

    same_tp_hits.sort(key=lambda c: _v22_card_sort_key(c, norm_fn=norm_fn, ai_top2_codes=ai_top2_codes))
    win = same_tp_hits[0]
    w_c6 = str(win.get("code") or "").split(".")[0][-6:].zfill(6)
    w_raw_s = str(win.get("strategy") or "").strip()
    w_sid = norm_fn(w_raw_s)
    w_obj = {
        "code": w_c6,
        "strategy": w_raw_s,
        "score": win.get("score"),
        "tier": str(win.get("tier") or ""),
    }
    meta_a2 = ((res_a2.get("track_meta_by_code") or {}).get(w_c6) or {})
    info = {
        "triggered": True,
        "track": str(meta_a2.get("track_name") or ""),
        "rank": meta_a2.get("ai_rank"),
        "replaced": {"code": cur_c6, "strategy": cur_strat_id},
    }
    return w_obj, win, w_c6, w_sid, info


_LEG20_PRIO = {"s_20cm_l4_v11": 0, "s_20cm_l2_inst": 1, "s_20cm_l1_lowopen": 2}


def _select_20cm_with_cprot(
    res_20cm: dict,
    excl: set[str],
    res_a2: dict,
) -> tuple[dict | None, dict | None]:
    """Select winning 20cm passed candidate with [A6] CProt_aiTop2 across all 3 legs."""
    pool: list[dict] = []
    pool.extend(res_20cm.get("all_passed") or [])
    legs = res_20cm.get("legs") or {}
    for sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        lg = legs.get(sid)
        if isinstance(lg, dict):
            pool.extend(lg.get("passed") or [])
    if isinstance(res_20cm.get("pick"), dict):
        pool.append(res_20cm["pick"])

    by_c6: dict[str, dict] = {}
    for item in pool:
        if not isinstance(item, dict):
            continue
        c6 = str(item.get("code") or "").split(".")[0][-6:].zfill(6)
        sid = str(item.get("strategy_id") or "")
        op_r = round(float(item.get("open_px") or 0.0), 2)
        zt_r = round(float(item.get("zt_px") or 0.0), 2)
        if (not c6) or (not c6.isdigit()) or (c6 in excl) or (sid not in RANGLU_20CM_STRATEGIES):
            continue
        if op_r <= 0.0 or zt_r <= 0.0 or bool(item.get("is_yizi_open")):
            continue
        prev = by_c6.get(c6)
        if prev is None or _LEG20_PRIO.get(sid, 9) < _LEG20_PRIO.get(str(prev.get("strategy_id") or ""), 9):
            by_c6[c6] = item

    cands = list(by_c6.values())
    if not cands:
        return None, None

    def _base_k(x: dict) -> tuple:
        sid = str(x.get("strategy_id") or "")
        sc_u = float(x.get("score_uni") or 0.0) + float(x.get("l2_tiebreak_bonus") or 0.0)
        return (_LEG20_PRIO.get(sid, 9), -sc_u, -float(x.get("tie_amt_bps") or 0.0), str(x.get("code") or "").zfill(6))

    ai_top2_codes: set[str] = res_a2.get("ai_top2_codes") or set()
    orig_win = min(cands, key=_base_k)
    if not ai_top2_codes:
        return orig_win, None

    def _cprot_k(x: dict) -> tuple:
        c6 = str(x.get("code") or "").split(".")[0][-6:].zfill(6)
        hit = 1 if c6 in ai_top2_codes else 0
        return (-hit,) + _base_k(x)

    cprot_win = min(cands, key=_cprot_k)
    orig_c6 = str(orig_win.get("code") or "").zfill(6)
    win_c6 = str(cprot_win.get("code") or "").zfill(6)
    if win_c6 != orig_c6 and win_c6 in ai_top2_codes:
        meta_a2 = ((res_a2.get("track_meta_by_code") or {}).get(win_c6) or {})
        return cprot_win, {
            "triggered": True,
            "track": str(meta_a2.get("track_name") or ""),
            "rank": meta_a2.get("ai_rank"),
            "replaced": {"code": orig_c6, "strategy": str(orig_win.get("strategy_id") or "")},
        }
    return cprot_win, None


def _passes_a1_a4_row(row: dict) -> bool:
    """Verify A1..A4 strict compliance from evaluated row attributes & vetoes."""
    if bool(row.get("veto_a1_a4", False)) or bool(row.get("zdjk_active", False)):
        return False
    if int(row.get("reg_letter_10d") or 0) > 0:
        return False
    sp10 = row.get("space_10d100")
    if sp10 is not None and float(sp10) <= 0.0:
        return False
    sp30 = row.get("space_30d200")
    if sp30 is not None and float(sp30) <= 18.0:
        return False
    gs = str(row.get("gate_status") or "")
    if any(tok in gs for tok in _A1_A4_BAD_TOKENS):
        return False
    for vt in (row.get("veto_reasons") or []):
        if any(tok in str(vt) for tok in _A1_A4_BAD_TOKENS):
            return False
    return True


def _resolve_near_cand_prices(
    row: dict,
    c6: str,
    q_map: dict,
    pre_keys: tuple[str, ...],
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
) -> tuple[float, float, float, float, bool] | None:
    """Extract (pre_close, open_px, zt_px, open_pct, is_buyable) without guessing missing live quotes."""
    rq_det = q_map.get(c6) if isinstance(q_map.get(c6), dict) else {}
    rq_live = (live_quotes or {}).get(c6) if isinstance((live_quotes or {}).get(c6), dict) else {}
    pre_c = float(rq_live.get("pre") or rq_det.get("pre") or 0.0)
    if pre_c <= 0.0:
        for pk in pre_keys:
            if row.get(pk) and float(row.get(pk) or 0.0) > 0.0:
                pre_c = float(row[pk])
                break
    pre_c = round(pre_c, 2)
    if pre_c <= 0.0:
        return None

    is_20 = c6.startswith(("300", "301", "688", "689"))
    lim_up = 1.20 if is_20 else 1.10
    lim_dn = 0.80 if is_20 else 0.90
    if mock_open and c6 in mock_open:
        op_pct = float(mock_open[c6])
        open_px = round(pre_c * (1.0 + op_pct), 2)
        is_yz = False
    else:
        open_px = round(float(
            rq_live.get("raw_open", rq_live.get("open", 0.0))
            or row.get("open_px") or row.get("open") or row.get("open_p")
            or rq_det.get("open") or 0.0
        ), 2)
        op_pct_raw = row.get("open_pct", row.get("o_pct", row.get("open_ret", rq_live.get("opct", rq_det.get("opct")))))
        if open_px <= 0.0 and op_pct_raw is not None:
            open_px = round(pre_c * (1.0 + float(op_pct_raw)), 2)
        op_pct = float(op_pct_raw) if op_pct_raw is not None else ((open_px / pre_c - 1.0) if open_px > 0.0 else -9.0)
        is_yz = bool(row.get("is_yizi", row.get("is_yizi_open", rq_live.get("is_yizi", rq_det.get("is_yizi", False)))))

    zt_px = round(float(
        rq_live.get("zt") or row.get("zt_px") or row.get("zt_p") or rq_det.get("zt")
        or (math.floor(pre_c * lim_up * 100.0 + 0.5 + 1e-9) / 100.0)
    ), 2)
    dt_px = round(math.floor(pre_c * lim_dn * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    if open_px <= 0.0 or zt_px <= 0.0 or is_yz or open_px >= zt_px - 0.005 or open_px <= dt_px + 0.005:
        return None
    return pre_c, open_px, zt_px, float(op_pct), True


def _collect_v22_near_cands(
    res_v22: dict,
    det: dict,
    q_map: dict,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    excl: set[str],
    ai_tech_codes: set[str],
    sh_cb_paused: bool,
) -> list[dict]:
    """Collect hard-gate-passing near-threshold candidates across V22 strategies in Table A AI Top 2."""
    out: list[dict] = []

    def _push(sid: str, c6: str, name: str, sc: float, thr: float, bonus: float, px_tup: tuple, is_cond: bool, trig_px: float, cancel_hhmm: int) -> None:
        if (sc <= 0.0) or (sc >= thr) or (sc + bonus < thr):
            return
        pre_c, open_px, zt_px, op_pct, _ = px_tup
        if is_cond and trig_px <= 0.0:
            return
        out.append({
            "source_strategy": sid, "code": c6, "name": name or c6,
            "score": sc, "thr": thr, "bonus": bonus, "boosted": sc + bonus,
            "pre_close": pre_c, "open_px": open_px, "zt_px": zt_px, "open_pct": op_pct,
            "is_conditional": is_cond, "trigger_px": round(trig_px, 2) if is_cond else 0.0,
            "cancel_hhmm": cancel_hhmm if is_cond else 0,
        })

    # 1. s_3to4 (100pt: +8.0 vs thr 90.0)
    for r in (det.get("t34_eval") or []):
        c6 = str(r.get("code") or "").split(".")[0][-6:].zfill(6)
        if c6 not in ai_tech_codes or c6 in excl:
            continue
        if bool(r.get("passed_v22") or r.get("passed_base")) or (not bool(r.get("passed_skeleton", False))) or (not _passes_a1_a4_row(r)):
            continue
        px = _resolve_near_cand_prices(r, c6, q_map, ("px_d3", "prev_close"), live_quotes, mock_open)
        if px is None:
            continue
        sc = float(r.get("sc_base") if r.get("sc_base") is not None else (r.get("score") or -999.0))
        is_c = px[3] < 0.065
        trig = min(px[2], round(float(r.get("trig_px") or max(px[0] * 1.065, px[1])), 2)) if is_c else 0.0
        _push("s_3to4", c6, str(r.get("name") or c6), sc, 90.0, 8.0, px, is_c, trig, 1030)

    # 2. s_high (100pt: +8.0 vs thr 88.0)
    if not sh_cb_paused:
        for r in (det.get("hd_eval") or []):
            c6 = str(r.get("code") or "").split(".")[0][-6:].zfill(6)
            if c6 not in ai_tech_codes or c6 in excl:
                continue
            if bool(r.get("passed_base")) or bool(r.get("is_vetoed")) or bool(r.get("veto_reasons")) or bool(r.get("cb_paused")) or (not bool(r.get("dual_mine_ok", True))) or (not _passes_a1_a4_row(r)):
                continue
            px = _resolve_near_cand_prices(r, c6, q_map, ("close_d1", "prev_close"), live_quotes, mock_open)
            if px is None:
                continue
            sc = float(r.get("sc_base") if r.get("sc_base") is not None else (r.get("score") or -999.0))
            is_c = not bool(r.get("is_direct_open", True))
            trig = min(px[2], round(px[1] * 1.015, 2)) if is_c else 0.0
            _push("s_high", c6, str(r.get("name") or c6), sc, 88.0, 8.0, px, is_c, trig, 1130)

    # 3. s_2to3 (100pt: +8.0 vs thr 90.0, hard open <= +2.5%)
    for r in (det.get("e23_eval") or []):
        c6 = str(r.get("code") or "").split(".")[0][-6:].zfill(6)
        if c6 not in ai_tech_codes or c6 in excl:
            continue
        if bool(r.get("passed_std90")) or bool(r.get("has_tox_90d")) or bool(r.get("has_reg_10d")) or bool(r.get("prev_is_yizi")) or (not _passes_a1_a4_row(r)):
            continue
        non_sc_vetos = [vt for vt in (r.get("veto_reasons") or []) if ("总分" not in str(vt) and "未过" not in str(vt))]
        if non_sc_vetos:
            continue
        px = _resolve_near_cand_prices(r, c6, q_map, ("prev_close",), live_quotes, mock_open)
        if px is None or not (-0.065 <= px[3] <= 0.025):
            continue
        sc = float(r.get("score") if r.get("score") is not None else -999.0)
        _push("s_2to3", c6, str(r.get("name") or c6), sc, 90.0, 8.0, px, False, 0.0, 0)

    # 4. s_4to5 (100pt: +8.0 vs thr_45)
    ev45_obj = det.get("eval45") if isinstance(det.get("eval45"), dict) else {}
    raw_45 = list(ev45_obj.get("evaluated") or (res_v22 or {}).get("cand_4to5") or [])
    thr_45 = float(ev45_obj.get("threshold") or det.get("thr_45") or 114.0)
    for r in raw_45:
        c6 = str(r.get("code") or "").split(".")[0][-6:].zfill(6)
        if c6 not in ai_tech_codes or c6 in excl:
            continue
        gs = str(r.get("gate_status") or "")
        if bool(r.get("passed")) or gs.startswith("fail_") or bool(r.get("has_tox_strict")) or bool(r.get("has_stock_reg")) or bool(r.get("d4_blown_pm")) or (not _passes_a1_a4_row(r)):
            continue
        px = _resolve_near_cand_prices(r, c6, q_map, ("px_d4", "prev_close"), live_quotes, mock_open)
        if px is None:
            continue
        sc = float(r.get("score") if r.get("score") is not None else -999.0)
        is_c = bool(r.get("is_conditional", False))
        trig = min(px[2], float(r.get("trigger_px") or 0.0)) if is_c else 0.0
        _push("s_4to5", c6, str(r.get("name") or c6), sc, thr_45, 8.0, px, is_c, trig, 1030)

    # 5. s_1to2 (300pt: +24.0 vs thr_1to2)
    meta1 = det.get("meta1") if isinstance(det.get("meta1"), dict) else {}
    if not (bool(meta1.get("nuclear_halt")) or bool(meta1.get("promo_freeze"))):
        df1_raw = det.get("df1")
        rows_12 = df1_raw.to_dict("records") if hasattr(df1_raw, "to_dict") else (list(df1_raw) if isinstance(df1_raw, list) else [])
        thr_12 = float(meta1.get("tot_thr") or 304.8)
        is_mon = bool(meta1.get("is_monday", False))
        for r in rows_12:
            c6 = str(r.get("c6") or r.get("code") or "").split(".")[0][-6:].zfill(6)
            if c6 not in ai_tech_codes or c6 in excl:
                continue
            if bool(r.get("passed_base")) or bool(r.get("ok")) or bool(r.get("d2_is_yizi")) or (not _passes_a1_a4_row(r)):
                continue
            if not (bool(r.get("gate_ok", True)) and bool(r.get("purifier_ok", False)) and bool(r.get("pass_l3", True)) and bool(r.get("pass_nd", True))):
                continue
            px = _resolve_near_cand_prices(r, c6, q_map, ("pre_c", "prev_close"), live_quotes, mock_open)
            if px is None:
                continue
            if not bool(r.get("is_buyable_open", True)):
                continue
            sp_wk = float(r.get("s_prior_wk") or 0.0)
            o_pct = px[3]
            o_ok = bool(r["o_ok"]) if ("o_ok" in r and r["o_ok"] is not None) else ((0.020 <= o_pct <= 0.088) if is_mon else (0.022 <= o_pct <= 0.078))
            if not ((o_ok and sp_wk >= 45.0) or (is_mon and (0.015 <= o_pct <= 0.090) and sp_wk >= 38.0)):
                continue
            sc = float(r.get("tot_v18") if r.get("tot_v18") is not None else (r.get("tot") if r.get("tot") is not None else -999.0))
            is_c = not bool(r.get("is_direct_open", False))
            trig = min(px[2], round(max(px[1] * 1.012, px[0] * 1.065), 2)) if is_c else 0.0
            _push("s_1to2", c6, str(r.get("name") or c6), sc, thr_12, 24.0, px, is_c, trig, 1130)

    return out


def _collect_20cm_near_cands(
    res_20cm: dict | None,
    q_map: dict,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    excl: set[str],
    ai_tech_codes: set[str],
) -> list[dict]:
    """Collect hard-gate-passing near-threshold candidates from 20cm 3 legs (70pt: +5.6, strict F061 on L4)."""
    if not isinstance(res_20cm, dict):
        return []
    out: list[dict] = []
    legs = res_20cm.get("legs") or {}
    for sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        lg = legs.get(sid)
        if not isinstance(lg, dict):
            continue
        lg_thr = float((lg.get("params") or {}).get("thr_uni") or 70.0)
        for r in (lg.get("candidates") or []):
            c6 = str(r.get("code") or "").split(".")[0][-6:].zfill(6)
            if c6 not in ai_tech_codes or c6 in excl:
                continue
            if bool(r.get("passed")) or (not bool(r.get("gates_ok", False))) or bool(r.get("veto_reasons")) or (not _passes_a1_a4_row(r)):
                continue
            if (not bool(r.get("has_live", True))) or bool(r.get("s5_no_promote_blocked")):
                continue
            if sid == "s_20cm_l4_v11" and (not bool(r.get("margin_elig", False))):
                continue
            px = _resolve_near_cand_prices(r, c6, q_map, ("pre_close", "close"), live_quotes, mock_open)
            if px is None:
                continue
            thr = float(r.get("thr_uni") or lg_thr or 70.0)
            sc = float(r.get("score_uni") if r.get("score_uni") is not None else -999.0)
            if sc <= 0.0 or sc >= thr or (sc + 5.6) < thr:
                continue
            out.append({
                "source_strategy": sid, "code": c6, "name": str(r.get("name") or c6),
                "score": sc, "thr": thr, "bonus": 5.6, "boosted": sc + 5.6,
                "pre_close": px[0], "open_px": px[1], "zt_px": px[2], "open_pct": px[3],
                "is_conditional": False, "trigger_px": 0.0, "cancel_hhmm": 0,
            })
    return out


def _try_promote_a2_tech_top2_near_threshold(
    buy: dict,
    pick_meta: dict,
    res_v22: dict,
    res_20cm: dict | None,
    live_quotes: dict | None,
    mock_open: dict[str, float] | None,
    excl: set[str],
    sh_cb_paused: bool,
    res_a2: dict,
) -> bool:
    """Promote Table A AI Top 2 (+8%) near-threshold candidate ONLY on empty main-slot days."""
    ai_tech_codes: set[str] = res_a2.get("ai_top2_tech_codes") or set()
    if not ai_tech_codes:
        return False
    det = res_v22.get("_details") if isinstance(res_v22, dict) else None
    det = det if isinstance(det, dict) else {}
    q_map = det.get("q") if isinstance(det.get("q"), dict) else {}

    cands = _collect_v22_near_cands(res_v22, det, q_map, live_quotes, mock_open, excl, ai_tech_codes, sh_cb_paused)
    cands.extend(_collect_20cm_near_cands(res_20cm, q_map, live_quotes, mock_open, excl, ai_tech_codes))
    if not cands:
        return False

    def _promo_sort_key(item: dict) -> tuple:
        sid = item["source_strategy"]
        c6 = item["code"]
        _, rk = pick_tech_track_meta(res_a2, c6)
        if sid in RANGLU_20CM_STRATEGIES:
            grp, ph, base_mid = 13.0, 0, float(_LEG20_PRIO.get(sid, 9) + 1)
        else:
            pv = _CARD_PRIO_MAP.get(sid, 50.0)
            grp, ph, base_mid = 0.0, (1 if item["is_conditional"] else 0), pv
        rel_margin = (float(item["boosted"]) - float(item["thr"])) / max(1.0, float(item["thr"]))
        return (grp, ph, rk, base_mid, -rel_margin, c6)

    cands.sort(key=_promo_sort_key)
    win = cands[0]
    c6 = win["code"]
    src_s = win["source_strategy"]
    stock_name = str(win["name"] or c6)
    track_name, ai_rank = pick_tech_track_meta(res_a2, c6)
    is_cond = bool(win["is_conditional"])

    buy["BUY_MODE"] = "BREAKOUT" if is_cond else "OPEN_DIRECT"
    buy["BUY_STRATEGY"] = "s_5ban"
    buy["BUY_CODE"] = to_qmt_code(c6)
    buy["BUY_TRIGGER_PX"] = round(float(win["trigger_px"]), 2) if is_cond else 0.0
    buy["BUY_OPEN_REF_PX"] = round(float(win["open_px"]), 2)
    buy["BUY_LIMIT_PX"] = round(float(win["zt_px"]), 2)
    buy["BUY_CANCEL_HHMM"] = int(win["cancel_hhmm"]) if is_cond else 0

    pick_meta["strategy"] = A2_TECH_TOP2_YIELD_STRATEGY
    pick_meta["source_strategy"] = src_s
    pick_meta["wire_buy_strategy"] = "s_5ban"
    pick_meta["stock_name"] = stock_name
    pick_meta["adjustable"] = True
    pick_meta["yield_on_any_buy"] = True
    pick_meta["astock2_track"] = track_name
    pick_meta["astock2_rank"] = ai_rank
    pick_meta["astock2_bonus"] = round(float(win["bonus"]), 2)
    pick_meta["astock2_source_score"] = round(float(win["score"]), 2)
    pick_meta["astock2_source_thr"] = round(float(win["thr"]), 2)
    pick_meta["score"] = round(float(win["boosted"]), 2)
    pick_meta["tier"] = f"S62_A2科技Top{ai_rank}近线提拔_{src_s}"
    pick_meta["open_pct"] = round(float(win["open_pct"]), 5)
    pick_meta["prev_close"] = round(float(win["pre_close"]), 2)
    pick_meta["buy_guard_note"] = ""

    op_pct_str = f"开盘{float(win['open_pct']) * 100.0:+.2f}%"
    tr_pct_str = ""
    if is_cond and win["pre_close"] > 0.0 and win["trigger_px"] > 0.0:
        tr_pct_str = f"/触发{(float(win['trigger_px']) / float(win['pre_close']) - 1.0) * 100.0:+.2f}%"
    pick_meta["v22_pick"] = (
        f"科技前2近线提拔 {c6} {stock_name}（可调整）"
        f"[astock2科技Top{ai_rank}:{track_name} | 源={src_s} "
        f"{win['score']:.1f}+{win['bonus']:.1f}={win['boosted']:.1f}/{win['thr']:.1f}分 | "
        f"{op_pct_str}{tr_pct_str} | 可让位]"
    )
    return True


def build_buy_params(
    res_v22: dict,
    res_fg: dict,
    premarket: bool = False,
    res_dc: dict | None = None,
    live_quotes: dict | None = None,
    mock_open: dict[str, float] | None = None,
    dc_err: str = "",
    exclude_codes: str | set[str] | list[str] | None = None,
    override_buy: str = "",
    res_20cm: dict | None = None,
    ranglu_err: str = "",
    res_abn12: dict | None = None,
    abn12_err: str = "",
    trade_date: str = "",
    res_kayidong: dict | None = None,
    kayidong_err: str = "",
    res_astock2: dict | None = None,
) -> tuple[dict, dict]:
    buy = default_buy_params()
    pick_obj = res_v22.get("v22_pick_obj")
    cards = res_v22.get("top3_cards") or []
    excl = _parse_code_set(exclude_codes)
    pick_meta = {
        "v22_pick": str(res_v22.get("v22_pick") or "全线空仓观望"),
        "rd049_light": str(((res_v22.get("rd049") or {}).get("light_5")) or ""),
        "strategy": "",
        "score": None,
        "tier": "",
        "open_pct": None,
        "prev_close": None,
        "fangong_triggered": bool(res_fg.get("triggered")),
        "fangong_reason": str(res_fg.get("trigger_reason") or ""),
        "buy_guard_note": "",
        "tier0_promoted": False,
        "tier0_note": "",
        "astock2_cprot_triggered": False,
    }
    if excl:
        pick_meta["manual_excluded"] = sorted(excl)

    eff_td = str(trade_date or res_v22.get("date") or "").strip()[:10]
    if str(override_buy or "").strip():
        b_ov, pm_ov = _apply_manual_override_buy(buy, pick_meta, override_buy, cards, res_dc, premarket, live_quotes, mock_open, trade_date=eff_td)
        _apply_open_direct_chase_cap(b_ov, pm_ov)
        return b_ov, pm_ov

    if dc_err:
        pick_meta["tier0_note"] = f"零梯队雷达异常降级跳过({dc_err})"
    if kayidong_err:
        pick_meta["kayidong_err"] = kayidong_err
        _append_tier0_note(pick_meta, f"独立卡异动扫描异常降级跳过({kayidong_err})")

    # S6.1 零梯队 Tier-0: P0.1 独立五板 (duli_5b -> s_5ban, [1.3T, 2.2T)) > P0.2 独立卡异动 (s_duli_kayidong, [1.3T, 2.2T))
    # 独立20cm (duli_20cm -> s_duli_20cm, 2026年7月后有效, >=1.7T+L6b ON) 已于 S5.0 移出主仓 Tier-0 至独立小副仓，绝不抢占主仓单槽
    dc_asof = str((res_dc or {}).get("asof_date") or "").strip()
    sig_dt_v22 = str(res_v22.get("sig_date") or "").strip()
    a2_sig_date = (
        sig_dt_v22[:10]
        or str((res_20cm or {}).get("sig_date") or "").strip()[:10]
        or str((res_abn12 or {}).get("sig_date") or "").strip()[:10]
        or dc_asof[:10]
        or (prev_cn_trading_day(eff_td) if eff_td else "")
    )
    if isinstance(res_astock2, dict):
        res_a2 = res_astock2
    else:
        try:
            res_a2 = _em('load_astock2_top2_pit', load_astock2_top2_pit)(a2_sig_date)
        except Exception as exc_a2:
            print(f"[WARN_ASTOCK2_LOAD] sig={a2_sig_date}: {type(exc_a2).__name__}:{exc_a2}", file=sys.stderr)
            res_a2 = {"status": "MISSING_GRACEFUL", "as_of_date": "", "ai_top2_codes": set(), "ai_top2_tech_codes": set(), "track_meta_by_code": {}}
    a2_top2_codes: set[str] = res_a2.get("ai_top2_codes") or set()
    pick_meta["astock2_status"] = str(res_a2.get("status") or "MISSING_GRACEFUL")
    pick_meta["astock2_as_of_date"] = str(res_a2.get("as_of_date") or "")

    asof_ok = (not sig_dt_v22) or (dc_asof == sig_dt_v22)
    if _try_promote_tier0_duli5b(buy, pick_meta, res_dc, sig_dt_v22, dc_asof, asof_ok, premarket, live_quotes, mock_open, exclude_codes=excl):
        return buy, pick_meta
    if _try_promote_tier0_duli_kayidong(buy, pick_meta, res_kayidong, sig_dt_v22, premarket, exclude_codes=excl):
        return buy, pick_meta
    # 仅记录独立20cm副仓候选供播报，绝不抢占主仓单槽
    _c2_sub_raw = ((res_dc or {}).get("sub_account_20cm_picks") or ((res_dc or {}).get("core2_20cm_inst08") or {}).get("candidates_ge_08") or [])
    _c2_sub_act = [x for x in _c2_sub_raw if x.get("actionable")]
    if _c2_sub_act:
        pick_meta["sub_account_duli20cm_cands"] = [
            {"code": str(x.get("code") or "").zfill(6), "name": str(x.get("name") or ""), "sc_6pt": x.get("sc_6pt"), "rank_score": x.get("rank_score")}
            for x in _c2_sub_act
        ]
        _append_tier0_note(pick_meta, f"独立20cm(S5.0独立小副仓,2026年7月后有效,>=1.7T+L6b ON)候选{len(_c2_sub_act)}只，不抢占主仓9策略单槽")

    _norm_strat = _norm_strat_id

    sh_cb_paused, sh_cb_reason = _extract_shigh_cb_paused(res_v22)
    if excl and pick_obj is not None:
        p_c6 = str(pick_obj.get("code") or "").strip().split(".")[0][-6:].zfill(6)
        if p_c6 in excl:
            next_card = _find_fallback_in_res_v22(res_v22, cards, excl, _norm_strat, sh_cb_paused=sh_cb_paused, ai_top2_codes=a2_top2_codes)
            if next_card is not None:
                pick_obj = {
                    "code": str(next_card.get("code") or "").zfill(6),
                    "strategy": str(next_card.get("strategy") or ""),
                    "score": next_card.get("score"),
                    "tier": str(next_card.get("tier") or ""),
                }
                pick_meta["v22_pick"] = f"[顺延补位] {next_card.get('code')} {next_card.get('name', '')} ({next_card.get('strategy')}, 排除{','.join(sorted(excl))})"
            else:
                pick_obj = None
                pick_meta["v22_pick"] = f"人工排除 {','.join(sorted(excl))} 后无剩余候选"

    if pick_obj is not None:
        raw_code_pick = str(pick_obj.get("code") or "").strip()
        if not raw_code_pick:
            pick_meta["buy_guard_note"] = "pick_obj 缺少有效股票代码, 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        c6 = raw_code_pick.split(".")[0][-6:].zfill(6)
        pick_strat = str(pick_obj.get("strategy") or "").strip()
        pick_strat_norm = _norm_strat(pick_strat)
        card = next(
            (
                c for c in cards
                if str(c.get("code") or "").split(".")[0][-6:].zfill(6) == c6
                and (not pick_strat or _norm_strat(str(c.get("strategy") or "")) == pick_strat_norm)
            ),
            None,
        )
        raw_strat = str((card or pick_obj).get("strategy") or "").strip()
        strat_id = _norm_strat(raw_strat)
        if strat_id in _em('RETIRED_BUY_STRATEGIES', RETIRED_BUY_STRATEGIES) or raw_strat in _em('RETIRED_BUY_STRATEGIES', RETIRED_BUY_STRATEGIES):
            pick_meta["retired_buy_skipped"] = strat_id
            fallback_card = _find_fallback_in_res_v22(res_v22, cards, excl, _norm_strat, sh_cb_paused=sh_cb_paused, ai_top2_codes=a2_top2_codes)
            if fallback_card is not None:
                c6 = str(fallback_card.get("code") or "").split(".")[0][-6:].zfill(6)
                card = fallback_card
                raw_strat = str(fallback_card.get("strategy") or "").strip()
                strat_id = _norm_strat(raw_strat)
                pick_obj = {
                    "code": c6, "strategy": raw_strat,
                    "score": fallback_card.get("score"), "tier": str(fallback_card.get("tier") or ""),
                }
                pick_meta["v22_pick"] = f"[跳过退役{pick_meta['retired_buy_skipped']}] {c6} {fallback_card.get('name', '')} ({strat_id})"
            else:
                pick_obj = None
                pick_meta["buy_guard_note"] = f"策略 {strat_id} 已彻底退役，已剥离买点并跳过"
        if pick_obj is not None and strat_id == "s_high" and sh_cb_paused:
            pick_meta["s_high_cb_blocked"] = True
            pick_meta["s_high_cb_reason"] = sh_cb_reason or "cb_paused=True"
            fb_cb = _find_fallback_in_res_v22(res_v22, cards, excl, _norm_strat, sh_cb_paused=True, ai_top2_codes=a2_top2_codes)
            if fb_cb is not None:
                c6 = str(fb_cb.get("code") or "").split(".")[0][-6:].zfill(6)
                card = fb_cb
                raw_strat = str(fb_cb.get("strategy") or "").strip()
                strat_id = _norm_strat(raw_strat)
                pick_obj = {
                    "code": c6, "strategy": raw_strat,
                    "score": fb_cb.get("score"), "tier": str(fb_cb.get("tier") or ""),
                }
                pick_meta["v22_pick"] = f"[跳过s_high熔断顺延] {c6} {fb_cb.get('name', '')} ({strat_id})"
            else:
                pick_obj = None
                pick_meta["buy_guard_note"] = (
                    f"s_high preW1两连亏熔断暂停({sh_cb_reason or 'cb_paused=True'}), 已跳过高标并尝试低顺位顺延"
                )
    # S6.0 统一顺位：核心三策略 (s_3to4 > s_high > s_2to3，含Tier-3条件单) > s_4to5 > s_1to2
    if pick_obj is None or _norm_strat(str(pick_obj.get("strategy") or "")) == "s_1to2":
        core_base = _find_fallback_in_res_v22(
            res_v22, cards, excl, _norm_strat,
            sh_cb_paused=sh_cb_paused,
            allowed_override={"s_3to4", "s_high", "s_2to3"},
            ai_top2_codes=None,
        )
        core_higher = _find_fallback_in_res_v22(
            res_v22, cards, excl, _norm_strat,
            sh_cb_paused=sh_cb_paused,
            allowed_override={"s_3to4", "s_high", "s_2to3"},
            ai_top2_codes=a2_top2_codes,
        )
        if core_higher is not None:
            c6 = str(core_higher.get("code") or "").split(".")[0][-6:].zfill(6)
            card = core_higher
            raw_strat = str(core_higher.get("strategy") or "").strip()
            strat_id = _norm_strat(raw_strat)
            pick_obj = {
                "code": c6, "strategy": raw_strat,
                "score": core_higher.get("score"), "tier": str(core_higher.get("tier") or ""),
            }
            pick_meta["v22_pick"] = f"[S6.0核心优先] {strat_id} {c6} {core_higher.get('name', '')}({core_higher.get('score')}分)"
            if core_base is not None:
                bc6 = str(core_base.get("code") or "").split(".")[0][-6:].zfill(6)
                bsid = _norm_strat(str(core_base.get("strategy") or ""))
                if (c6 != bc6 or strat_id != bsid) and (c6 in a2_top2_codes):
                    meta_a2 = ((res_a2.get("track_meta_by_code") or {}).get(c6) or {})
                    pick_meta["astock2_cprot_triggered"] = True
                    pick_meta["astock2_track"] = str(meta_a2.get("track_name") or "")
                    pick_meta["astock2_rank"] = meta_a2.get("ai_rank")
                    pick_meta["astock2_cprot_replaced"] = {"code": bc6, "strategy": bsid}
        else:
            lifted_45 = _find_best_4to5_candidate(res_v22, cards, excl, _norm_strat)
            if lifted_45 is not None:
                lifted_obj, lifted_card = lifted_45
                prev_s = _norm_strat(str((pick_obj or {}).get("strategy") or ""))
                pick_obj = lifted_obj
                card = lifted_card
                c6 = lifted_obj["code"]
                raw_strat = "4to5"
                strat_id = "s_4to5"
                reason_tag = "压制一进二" if prev_s == "s_1to2" else "S4.2补位"
                pick_meta["v22_pick"] = (
                    f"[S4.2顺位提升:{reason_tag}] 四进五 {c6} {lifted_card.get('name', '')}({lifted_obj.get('score')}分)"
                )
    if pick_obj is not None:
        if raw_strat in ("duli_20cm", "s_duli_20cm", "duli20cm") or strat_id == "s_duli_20cm":
            pick_meta["strategy"] = strat_id
            pick_meta["buy_guard_note"] = f"Tier-0 {raw_strat} 仅限 dual_core_temp_radar(res_dc) 路由接入，禁止经 v22_pick_obj 注入(v25)"
            return buy, pick_meta
        if strat_id == "s_fangong":
            pick_meta["strategy"] = strat_id
            pick_meta["buy_guard_note"] = "反攻 s_fangong 为等权篮子策略，禁止作为单票 pick_obj 发射 OPEN_DIRECT, 安全置 BUY_MODE=NONE"
            return buy, pick_meta
        if strat_id == "s_high":
            sh_cb_paused_chk, sh_cb_reason_chk = _extract_shigh_cb_paused(res_v22)
            if sh_cb_paused_chk:
                pick_meta["strategy"] = strat_id
                pick_meta["s_high_cb_blocked"] = True
                pick_meta["buy_guard_note"] = (
                    f"s_high preW1两连亏熔断暂停({sh_cb_reason_chk or 'cb_paused=True'}), 禁止发射买单，安全置 BUY_MODE=NONE"
                )
                return buy, pick_meta
        if strat_id not in (set(_em('ACTIVE_BUY_STRATEGIES', ACTIVE_BUY_STRATEGIES)) | {"s_5ban"}):
            pick_meta["strategy"] = strat_id
            pick_meta["buy_guard_note"] = f"未知或未授权买入策略 {raw_strat or strat_id}, 安全置 BUY_MODE=NONE"
            return buy, pick_meta

        # [A6] CProt_aiTop2: 同梯队同阶段撞车优先权 (严禁压制 Tier-0, card is None 时保持原跨股防劫持护栏)
        if card is not None:
            pick_obj, card, c6, strat_id, cprot_info = _try_apply_v22_cprot_ai_top2(
                res_v22, cards, excl, _norm_strat, sh_cb_paused, premarket,
                c6, strat_id, card, pick_obj, res_a2,
            )
            if cprot_info is not None:
                raw_strat = str(card.get("strategy") or strat_id).strip()
                pick_meta["astock2_cprot_triggered"] = True
                pick_meta["astock2_track"] = cprot_info["track"]
                pick_meta["astock2_rank"] = cprot_info["rank"]
                pick_meta["astock2_cprot_replaced"] = cprot_info["replaced"]
                pick_meta["v22_pick"] = (
                    f"[A6 CProt_aiTop2] {strat_id} {c6} {card.get('name', '')}"
                    f"({pick_obj.get('score')}分 | astock2 Top{cprot_info['rank']}:{cprot_info['track']})"
                )

        qmt_code = to_qmt_code(c6)
        open_px = round(float((card or {}).get("open_px") or 0.0), 2)
        zt_px = round(float((card or {}).get("zt_px") or 0.0), 2)
        prev_c = round(float((card or {}).get("prev_close") or 0.0), 2)
        is_cond = bool((card or {}).get("is_conditional", False))
        trig_px = round(float((card or {}).get("trigger_px") or 0.0), 2)

        pick_meta["strategy"] = strat_id
        pick_meta["score"] = pick_obj.get("score")
        pick_meta["tier"] = str(pick_obj.get("tier") or "")
        pick_meta["open_pct"] = (card or {}).get("open_pct")
        pick_meta["prev_close"] = prev_c

        if premarket or open_px <= 0.0 or zt_px <= 0.0:
            pick_meta["buy_guard_note"] = (
                f"盘前或实时开盘参考价缺失(open={open_px}, zt={zt_px}), 安全置 BUY_MODE=NONE"
            )
            return buy, pick_meta

        buy["BUY_STRATEGY"] = strat_id
        buy["BUY_CODE"] = qmt_code
        buy["BUY_OPEN_REF_PX"] = open_px
        buy["BUY_LIMIT_PX"] = zt_px

        if is_cond:
            if trig_px <= 0.0:
                pick_meta["buy_guard_note"] = f"条件单缺少有效触发价(trig={trig_px}), 安全置 BUY_MODE=NONE"
                buy["BUY_CODE"] = ""
                buy["BUY_OPEN_REF_PX"] = 0.0
                buy["BUY_LIMIT_PX"] = 0.0
                return buy, pick_meta
            buy["BUY_MODE"] = "BREAKOUT"
            buy["BUY_TRIGGER_PX"] = trig_px
            buy["BUY_CANCEL_HHMM"] = _resolve_breakout_cancel_hhmm(strat_id)
        else:
            buy["BUY_MODE"] = "OPEN_DIRECT"
            buy["BUY_TRIGGER_PX"] = 0.0
            buy["BUY_CANCEL_HHMM"] = 0
        return buy, pick_meta

    # 第 7 策略《反攻》空仓补位
    fg_top3 = [p for p in (res_fg.get("top3") or []) if str(p.get("code") or "").split(".")[0][-6:].zfill(6) not in excl]
    if (not premarket) and res_fg.get("triggered"):
        if fg_top3:
            basket_codes = []
            basket_ref = {}
            for p in fg_top3:
                qc = to_qmt_code(p.get("code", ""))
                op = round(float(p.get("open_px") or 0.0), 2)
                zt = round(float(p.get("zt_px") or 0.0), 2)
                pc = round(float(p.get("pre_close") or 0.0), 2)
                if qc and op > 0.0 and zt > 0.0:
                    basket_codes.append(qc)
                    basket_ref[qc] = {"open": op, "zt": zt, "pre_close": pc}
            if basket_codes:
                buy["BUY_MODE"] = "BASKET"
                buy["BUY_STRATEGY"] = "s_fangong"
                buy["BUY_BASKET"] = basket_codes
                buy["BUY_BASKET_REF"] = basket_ref
                buy["BUY_CANCEL_HHMM"] = 1455
                pick_meta["strategy"] = "s_fangong"
                pick_meta["tier"] = "fangong_top3"
                pick_meta["score"] = fg_top3[0].get("int_score")
                return buy, pick_meta
            pick_meta["fg_empty_fallback_note"] = "反攻触发但有效basket_codes为空(实时开盘/涨停参考价缺失)，跳过反攻继续落入20cm与s_abn12"
            print(f"[WARN_FG_EMPTY_FALLBACK] {pick_meta['fg_empty_fallback_note']}", file=sys.stderr)
        else:
            pick_meta["fg_empty_fallback_note"] = "反攻触发但有效top3候选为空(含人工排除)，跳过反攻继续落入20cm与s_abn12"

    # S4.1 尾部并列子策略《20cm让路》(F2c_KeepZT_L1L2L4_925only: s_20cm_l4_v11 / s_20cm_l2_inst / s_20cm_l1_lowopen)
    if ranglu_err:
        pick_meta["ranglu_20cm_err"] = ranglu_err
    if isinstance(res_20cm, dict):
        legs_info = res_20cm.get("legs") or {}
        pick_meta["ranglu_20cm"] = {
            "sig_date": res_20cm.get("sig_date"),
            "buy_date": res_20cm.get("buy_date"),
            "halt_ge16": bool(res_20cm.get("halt_ge16", False)),
            "legs": {
                sid: {"n_cands": lg.get("n_cands", 0), "n_passed": lg.get("n_passed", 0)}
                for sid, lg in legs_info.items()
            },
        }
        if (not premarket) and res_20cm.get("triggered"):
            r_pick, cprot20 = _select_20cm_with_cprot(res_20cm, excl, res_a2)
            if isinstance(r_pick, dict):
                c6_r = str(r_pick.get("code") or "").zfill(6)
                sid_r = str(r_pick.get("strategy_id") or "")
                op_r = round(float(r_pick.get("open_px") or 0.0), 2)
                zt_r = round(float(r_pick.get("zt_px") or 0.0), 2)
                pre_r = round(float(r_pick.get("pre_close") or 0.0), 2)
                if c6_r and (c6_r not in excl) and (sid_r in RANGLU_20CM_STRATEGIES) and op_r > 0.0 and zt_r > 0.0 and (not r_pick.get("is_yizi_open")):
                    buy["BUY_MODE"] = "OPEN_DIRECT"
                    buy["BUY_STRATEGY"] = "s_20cm"
                    buy["BUY_CODE"] = to_qmt_code(c6_r)
                    buy["BUY_TRIGGER_PX"] = 0.0
                    buy["BUY_OPEN_REF_PX"] = op_r
                    buy["BUY_LIMIT_PX"] = zt_r
                    buy["BUY_CANCEL_HHMM"] = 0
                    pick_meta["strategy"] = sid_r
                    pick_meta["wire_buy_strategy"] = "s_20cm"
                    pick_meta["score"] = r_pick.get("score_uni")
                    pick_meta["tier"] = f"20cm让路_{sid_r}"
                    pick_meta["open_pct"] = round(float(r_pick.get("open_ret") or 0.0), 5)
                    pick_meta["prev_close"] = pre_r
                    pick_meta["exit_spec"] = r_pick.get("exit_spec")
                    pick_meta["buy_guard_note"] = ""
                    if cprot20 is not None:
                        pick_meta["astock2_cprot_triggered"] = True
                        pick_meta["astock2_track"] = cprot20["track"]
                        pick_meta["astock2_rank"] = cprot20["rank"]
                        pick_meta["astock2_cprot_replaced"] = cprot20["replaced"]
                        pick_meta["v22_pick"] = f"[20cm让路·A6 CProt_aiTop2]{sid_r} {c6_r} {r_pick.get('name', '')}({float(r_pick.get('score_uni') or 0.0):.2f}分 | astock2 Top{cprot20['rank']}:{cprot20['track']})"
                    else:
                        pick_meta["v22_pick"] = f"[20cm让路]{sid_r} {c6_r} {r_pick.get('name', '')}({float(r_pick.get('score_uni') or 0.0):.2f}分, 今开{op_r:.2f})"

    # S6.0 第 2 层尾部补位《控异动双引擎 V3》(S4_Pure > C3_A14 含 20cm，T-1>=1.3T，严排 20cm 让路之后，plan_A 无条件让路)
    if abn12_err:
        pick_meta["abn12_err"] = abn12_err
    if isinstance(res_abn12, dict):
        pick_meta["abn12_tier2"] = {
            "sig_date": res_abn12.get("sig_date"),
            "buy_date": res_abn12.get("buy_date"),
            "t1_mkt_amt_t": res_abn12.get("t1_mkt_amt_t"),
            "vol_gate_ge13t_ok": bool(res_abn12.get("vol_gate_ge13t_ok", False)),
            "s4_n": len(res_abn12.get("s4_triggered") or []),
            "c3_n": len(res_abn12.get("c3_a14_triggered") or []),
        }
        a_pick = res_abn12.get("pick")
        if (buy["BUY_MODE"] == "NONE") and (not premarket) and res_abn12.get("vol_gate_ge13t_ok") and res_abn12.get("triggered") and isinstance(a_pick, dict):
            c6_a = str(a_pick.get("code6") or "").zfill(6)
            op_a = round(float(a_pick.get("open_px") or 0.0), 2)
            zt_a = round(float(a_pick.get("zt_px") or 0.0), 2)
            pre_a = round(float(a_pick.get("pre_close") or a_pick.get("close_sig") or 0.0), 2)
            leg_a = str(a_pick.get("leg") or "S4_Pure")
            hcap_a = int(a_pick.get("hold_cap") or (2 if leg_a == "C3_A14" else 1))
            if c6_a and (c6_a not in excl) and op_a > 0.0 and zt_a > 0.0 and (not a_pick.get("is_yizi_open")):
                buy["BUY_MODE"] = "OPEN_DIRECT"
                buy["BUY_STRATEGY"] = "s_5ban"
                buy["BUY_CODE"] = to_qmt_code(c6_a)
                buy["BUY_TRIGGER_PX"] = 0.0
                buy["BUY_OPEN_REF_PX"] = op_a
                buy["BUY_LIMIT_PX"] = zt_a
                buy["BUY_CANCEL_HHMM"] = 0
                pick_meta["strategy"] = "s_abn12"
                pick_meta["wire_buy_strategy"] = "s_5ban"
                pick_meta["abn12_leg"] = leg_a
                pick_meta["hold_cap"] = hcap_a
                pick_meta["px_93_limit"] = float(a_pick.get("px_93_limit") or 0.0)
                pick_meta["score"] = a_pick.get("min_abn_space")
                pick_meta["tier"] = f"S6_Tier2_控异动_{leg_a}"
                pick_meta["open_pct"] = round(float(a_pick.get("open_ret") or 0.0), 5)
                pick_meta["prev_close"] = pre_a
                pick_meta["buy_guard_note"] = ""
                pick_meta["v22_pick"] = f"[S6第2层控异动]{leg_a} {c6_a} {a_pick.get('name', '')}(余{float(a_pick.get('min_abn_space') or 0.0):.2f}%, 今开{op_a:.2f})"
    # S6.2 尾槽: 全部正常主仓空仓时，astock2 科技表 A 前2名 +8% 比例加分近线提拔（可调整/可让位）
    if (not premarket) and (buy["BUY_MODE"] == "NONE"):
        _try_promote_a2_tech_top2_near_threshold(
            buy, pick_meta, res_v22, res_20cm,
            live_quotes=live_quotes, mock_open=mock_open,
            excl=excl, sh_cb_paused=sh_cb_paused, res_a2=res_a2,
        )

    if buy["BUY_MODE"] == "NONE" and pick_meta.get("retired_buy_skipped"):
        pick_meta["buy_guard_note"] = f"策略 {pick_meta['retired_buy_skipped']} 已彻底退役，无其他高顺位/20cm让路信号，安全置 BUY_MODE=NONE"

    _apply_open_direct_chase_cap(buy, pick_meta)

    return buy, pick_meta

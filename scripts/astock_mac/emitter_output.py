# -*- coding: utf-8 -*-
"""astock_mac.emitter_output — 信号总编排、原子写入、持仓锁维护、尾盘红绿灯与纯%摘要。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import urllib.request

from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day
import fast_4to5_today as f45
import fast_fangong_today as ffg
import fast_v22_shadow_today as v22

from astock_mac.common import (
    atomic_write_json,
    fetch_tencent_open_ret as _fetch_tencent_open_ret,
    index_portfolio_positions as _index_portfolio_positions,
    load_json_tolerant,
    now_cst,
    parse_code_set as _parse_code_set,
    to_qmt_code,
)
from astock_mac.emitter_buy import build_buy_params
from astock_mac.emitter_config import (
    ABN12_ACTIVE_POS_PATH,
    DEFAULT_ACCOUNT_ID,
    DISPLAY_VERSION,
    DULI4B_ACTIVE_POS_PATH,
    DULI_KAYIDONG_ACTIVE_POS_PATH,
    LIVE_SNAPSHOT_PATH,
    PROD_SIGNAL_PATH,
    SCHEMA_VERSION,
    SIM_DIR,
    SOURCE_VERSION,
    STRAT_ID_MAP,
    SYSTEM_VERSION,
    TEST_SIGNAL_PATH,
    TOMORROW_SELL_PLAN_PATH,
    _em,
)
from astock_mac.emitter_sell import (
    apply_v253_sell_execution_profile,
    build_sell_params,
    build_v232_buy_exit_ref,
)
from astock_mac.emitter_yield import apply_0925_conditional_yield

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"


def _safe_run_dual_core() -> tuple[dict | None, str]:
    try:
        import dual_core_temp_radar as dctr
        return dctr.run_radar(), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def _safe_run_abn12(
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
    buy_date: str | None = None,
) -> tuple[dict | None, str]:
    try:
        import fast_s44_abn12_today as abn12_eng
        return abn12_eng.scan_abn12(
            buy_date=buy_date,
            live=(not premarket),
            premarket=premarket,
            mock_open=mock_open,
            exclude_codes=exclude_codes,
        ), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def _safe_run_duli_kayidong(
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
    buy_date: str | None = None,
) -> tuple[dict | None, str]:
    try:
        import fast_duli_kayidong_today as kd_eng
        return kd_eng.scan_duli_kayidong(
            buy_date=buy_date,
            live=(not premarket),
            premarket=premarket,
            mock_open=mock_open,
            exclude_codes=exclude_codes,
        ), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def _safe_run_20cm_ranglu(
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
) -> tuple[dict | None, str]:
    try:
        import fast_20cm_ranglu_today as r20
        return r20.evaluate_20cm_ranglu_today(
            premarket=premarket,
            mock_open=mock_open,
            exclude_codes=exclude_codes,
        ), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}:{exc}"


def summarize_snapshot(snap: dict | None) -> dict:
    if not isinstance(snap, dict):
        return {"available_snapshot": False}
    acct = snap.get("account") or {}
    positions = snap.get("positions") or []
    return {
        "available_snapshot": True,
        "updated_at": str(snap.get("updated_at") or ""),
        "date": str(snap.get("date") or ""),
        "broker_online": bool(snap.get("broker_online", False)),
        "available": float(acct.get("available") or 0.0),
        "balance": float(acct.get("balance") or 0.0),
        "position_count": len(positions),
        "positions": [
            {
                "code": str(p.get("code") or ""),
                "name": str(p.get("name") or ""),
                "volume": int(p.get("volume") or 0),
                "can_use": int(p.get("can_use") or 0),
            }
            for p in positions[:6]
        ],
    }


def make_signal_id(trade_date: str, gen_cst: str, buy: dict, sell: dict) -> str:
    tm_compact = gen_cst[11:19].replace(":", "") if len(gen_cst) >= 19 else now_cst().strftime("%H%M%S")
    b_mode = buy.get("BUY_MODE", "NONE")
    if b_mode in ("OPEN_DIRECT", "BREAKOUT") and buy.get("BUY_CODE"):
        tag = buy["BUY_CODE"]
    elif b_mode == "BASKET" and buy.get("BUY_BASKET"):
        b_list = buy["BUY_BASKET"]
        tag = f"BASKET{len(b_list)}_{b_list[0]}"
    elif sell.get("SELL_CODE"):
        tag = f"SELL_{sell['SELL_CODE']}"
    elif sell.get("SELL_BASKET"):
        s_list = sell["SELL_BASKET"]
        tag = f"SELLBASKET{len(s_list)}_{s_list[0]}"
    else:
        tag = "EMPTY"
    return f"{trade_date}_{tm_compact}_{tag}"


def _compute_d4b_tail_traffic_light(trade_date: str, sig_date: str = "") -> dict:
    """Delegate to duli_4b_tail_scanner single source of truth for 09:25 tail traffic light."""
    try:
        import duli_4b_tail_scanner as _d4b_mod
        base_dt = str(sig_date or "").strip()[:10] or None
        return _d4b_mod.compute_d4b_tail_traffic_light(asof_date=base_dt)
    except Exception as exc:
        print(f"[WARN emitter] _compute_d4b_tail_traffic_light({trade_date}) 异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {
            "light": "GREEN_EMPTY",
            "label": "绿灯无候选(查询异常)",
            "clean_pool_count": 0,
            "detail": f"err:{type(exc).__name__}",
        }


def _format_a2_yield_label(b_code: str, pick_meta: dict) -> tuple[str, str]:
    """Build stock name with （可调整） and pure-% astock2 metadata tag (zero bare stock prices)."""
    c6_d = str(b_code or "").split(".")[0].zfill(6) if b_code else ""
    nm = str((pick_meta or {}).get("stock_name") or "").strip()
    name_lbl = f"{c6_d} {nm}（可调整）" if (c6_d and nm) else (f"{c6_d}（可调整）" if c6_d else f"{nm}（可调整）")
    a2_rk = (pick_meta or {}).get("astock2_rank")
    a2_trk = str((pick_meta or {}).get("astock2_track") or "").strip()
    a2_src = str((pick_meta or {}).get("source_strategy") or "").strip()
    rk_part = f"Top{a2_rk}" if a2_rk else "Top2"
    trk_part = f"{rk_part}:{a2_trk}" if a2_trk else rk_part
    src_part = f" | 源={a2_src}" if a2_src else ""
    a2_tag = f"[astock2科技{trk_part}{src_part} | 可让位]"
    return name_lbl, a2_tag


def build_human_summary(trade_date: str, buy: dict, sell: dict, pick_meta: dict, sell_meta: dict) -> str:
    b_mode = buy["BUY_MODE"]
    b_code = str(buy.get("BUY_CODE") or "")
    zt_px = float(buy.get("BUY_LIMIT_PX") or 0.0)
    is_20cm = b_code.startswith(("300", "301", "688", "689"))
    est_prev = float(pick_meta.get("prev_close") or 0.0)
    if est_prev <= 0.0 and zt_px > 0.0:
        est_prev = round(zt_px / (1.20 if is_20cm else 1.10), 4)
    is_a2_buy = (str(pick_meta.get("strategy") or "").strip() == "s_a2_tech_top2_yield")
    if b_mode == "OPEN_DIRECT":
        op = float(buy.get("BUY_OPEN_REF_PX") or 0.0)
        op_pct_s = f"{(op / est_prev - 1.0) * 100.0:+.2f}%" if (est_prev > 0.0 and op > 0.0) else "未知%"
        if is_a2_buy:
            name_lbl, a2_tag = _format_a2_yield_label(b_code, pick_meta)
            b_desc = f"科技前2近线提拔 {name_lbl}{a2_tag} ({buy['BUY_STRATEGY']}, OPEN_DIRECT, 开盘涨幅={op_pct_s})"
        elif str(pick_meta.get("strategy") or "").strip() == "s_5ban":
            a2_5b_lbl = str(pick_meta.get("astock2_5ban_label") or "").strip()
            if not a2_5b_lbl and b_code:
                try:
                    from astock_mac.astock2_resonance import annotate_stock_astock2_track as _a2_trk
                    a2_5b_lbl = str(_a2_trk(b_code, str(pick_meta.get("sig_date") or trade_date)).get("label") or "")
                except Exception:
                    a2_5b_lbl = ""
            a2_5b_s = f" [{a2_5b_lbl}]" if a2_5b_lbl else ""
            b_desc = f"买入 {b_code} ({buy['BUY_STRATEGY']}, OPEN_DIRECT, 开盘涨幅={op_pct_s}){a2_5b_s}"
        else:
            b_desc = f"买入 {b_code} ({buy['BUY_STRATEGY']}, OPEN_DIRECT, 开盘涨幅={op_pct_s})"
    elif b_mode == "BREAKOUT":
        op = float(buy.get("BUY_OPEN_REF_PX") or 0.0)
        tr = float(buy.get("BUY_TRIGGER_PX") or 0.0)
        op_pct_s = f"{(op / est_prev - 1.0) * 100.0:+.2f}%" if (est_prev > 0.0 and op > 0.0) else "未知%"
        tr_pct_s = f"{(tr / est_prev - 1.0) * 100.0:+.2f}%" if (est_prev > 0.0 and tr > 0.0) else "未知%"
        if is_a2_buy:
            name_lbl, a2_tag = _format_a2_yield_label(b_code, pick_meta)
            b_desc = (
                f"科技前2近线提拔 {name_lbl}{a2_tag} ({buy['BUY_STRATEGY']}, "
                f"开盘={op_pct_s}, 突破触发涨幅={tr_pct_s}, cancel={buy['BUY_CANCEL_HHMM']})"
            )
        else:
            b_desc = (
                f"突破条件买 {b_code} ({buy['BUY_STRATEGY']}, "
                f"开盘={op_pct_s}, 突破触发涨幅={tr_pct_s}, cancel={buy['BUY_CANCEL_HHMM']})"
            )
    elif b_mode == "BASKET":
        b_desc = f"反攻篮子 {', '.join(buy['BUY_BASKET'])}"
    else:
        b_desc = f"今日买入空仓 ({pick_meta.get('v22_pick', '全线空仓观望')})"
        if pick_meta.get("buy_guard_note"):
            b_desc += f" [{pick_meta['buy_guard_note']}]"

    if sell.get("SELL_CODE"):
        if str(sell_meta.get("strategy") or "").strip() == "s_a2_tech_top2_yield":
            s_desc = f"卖出守卫 {sell['SELL_CODE']}（可调整） ({sell['SELL_STRATEGY']})"
        else:
            s_desc = f"卖出守卫 {sell['SELL_CODE']} ({sell['SELL_STRATEGY']})"
    elif sell.get("SELL_BASKET"):
        s_desc = f"卖出篮子 {', '.join(sell['SELL_BASKET'])} ({sell['SELL_BASKET_MODE']})"
    else:
        s_desc = sell_meta.get("sell_plan_note", "无卖出")

    rd_txt = pick_meta.get("rd049_light") or "未知"
    d4b_light = str(pick_meta.get("d4b_tail_traffic_light") or "").strip()
    d4b_lbl = str(pick_meta.get("d4b_tail_traffic_label") or "").strip()
    if d4b_light:
        tl_tag = f" | 尾盘四板={d4b_light}({d4b_lbl})" if d4b_lbl else f" | 尾盘四板={d4b_light}"
    else:
        tl_tag = ""
    return f"{trade_date} [RD049={rd_txt}] | {b_desc} | {s_desc}{tl_tag}"


def _infer_target_trade_date(trade_date_override: str, premarket: bool = False) -> str:
    """Resolve target trade_date before parallel scan (aligns evening premarket with tomorrow's buy_date)."""
    td_ov = str(trade_date_override or "").strip()[:10]
    if td_ov:
        return td_ov
    for fname in ("3to4_premarket_cache.json", "2to3_premarket_cache.json", "4to5_premarket_cache.json"):
        obj = load_json_tolerant(_em('SIM_DIR', SIM_DIR) / "data" / fname)
        if isinstance(obj, dict):
            bd = str(obj.get("buy_date") or "").strip()[:10]
            if len(bd) == 10:
                return bd
    now = now_cst()
    if premarket and (now.hour >= 15 or not is_cn_trading_day(now.date())):
        return next_cn_trading_day(now.date())
    return now.strftime("%Y-%m-%d")


def _collect_active_abn12_held_codes(
    snapshot: dict | None,
    sell_plan_path: Path,
    trade_date_hint: str,
    lock_path: Path | None = None,
    premarket: bool = False,
) -> set[str]:
    """Identify currently held s_abn12 stock codes to inject into abn12 scan exclude_codes."""
    lock_path = Path(lock_path) if lock_path is not None else _em("ABN12_ACTIVE_POS_PATH", ABN12_ACTIVE_POS_PATH)
    held: set[str] = set()
    td_ref = _infer_target_trade_date(trade_date_hint, premarket=premarket)
    snap_codes: set[str] = set()
    has_snap = isinstance(snapshot, dict)
    if has_snap:
        for p in (snapshot.get("positions") or []):
            if int(p.get("volume") or 0) > 0:
                raw_c = str(p.get("code") or "").strip().split(".")[0]
                if raw_c.isdigit():
                    snap_codes.add(raw_c.zfill(6))
    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        p_dt = str(raw_plan.get("plan_date") or raw_plan.get("trade_date") or raw_plan.get("sell_date") or raw_plan.get("target_date") or "").strip()[:10]
        if p_dt and p_dt == td_ref:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            raw_s = str(src.get("SELL_STRATEGY") or src.get("strategy") or "").strip()
            if STRAT_ID_MAP.get(raw_s, raw_s) == "s_abn12":
                sc = str(src.get("SELL_CODE") or "").strip().split(".")[0]
                if sc.isdigit():
                    held.add(sc.zfill(6))
    if has_snap and snap_codes:
        pf_path = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
        if pf_path.exists():
            pf_pos = _index_portfolio_positions(load_json_tolerant(pf_path))
            for c6 in snap_codes:
                pinfo = pf_pos.get(c6) or {}
                raw_s = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_s, raw_s) == "s_abn12":
                    held.add(c6)
    lk = load_json_tolerant(lock_path)
    if isinstance(lk, dict):
        for hc in (lk.get("held_codes") or []):
            c6 = str(hc or "").strip().split(".")[0]
            if c6.isdigit():
                c6 = c6.zfill(6)
                if (not has_snap) or (c6 in snap_codes):
                    held.add(c6)
    return held


def _sync_abn12_active_pos_lock(
    buy: dict,
    sell: dict,
    pick_meta: dict,
    sell_meta: dict,
    snapshot: dict | None,
    trade_date: str,
    gen_cst: str,
    lock_path: Path | None = None,
) -> None:
    """Maintain s_abn12_active_pos.json in live mode; auto-clean when flat or yielded."""
    lock_path = Path(lock_path) if lock_path is not None else _em("ABN12_ACTIVE_POS_PATH", ABN12_ACTIVE_POS_PATH)
    b_mode = str(buy.get("BUY_MODE") or "NONE")
    b_strat = str(pick_meta.get("strategy") or "").strip()
    if b_mode in ("OPEN_DIRECT", "BREAKOUT") and b_strat == "s_abn12" and buy.get("BUY_CODE"):
        c6 = str(buy["BUY_CODE"]).split(".")[0].zfill(6)
        abn_leg = str(pick_meta.get("abn12_leg") or "S4_Pure")
        hcap = int(pick_meta.get("hold_cap") or (2 if abn_leg == "C3_A14" else 1))
        atomic_write_json(lock_path, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": [c6],
            "positions": [{
                "code6": c6,
                "qmt_code": str(buy["BUY_CODE"]),
                "buy_date": trade_date,
                "abn12_leg": abn_leg,
                "hold_cap": hcap,
            }],
        })
        return

    if not lock_path.exists():
        return
    lk = load_json_tolerant(lock_path) or {}
    old_codes = [str(c).strip().split(".")[0].zfill(6) for c in (lk.get("held_codes") or []) if str(c).strip()]
    old_pos = [p for p in (lk.get("positions") or []) if isinstance(p, dict)]
    cleared_codes: set[str] = set()
    if str(sell_meta.get("yield_action") or "") == "YIELD_0925_UNCOND_PLAN_A" and sell.get("SELL_CODE"):
        cleared_codes.add(str(sell["SELL_CODE"]).split(".")[0].zfill(6))
    if isinstance(snapshot, dict):
        snap_codes = {
            str(p.get("code") or "").strip().split(".")[0].zfill(6)
            for p in (snapshot.get("positions") or [])
            if int(p.get("volume") or 0) > 0 and str(p.get("code") or "").strip().split(".")[0].isdigit()
        }
        rem_codes = [c for c in old_codes if c in snap_codes and c not in cleared_codes]
    else:
        rem_codes = [c for c in old_codes if c not in cleared_codes]
    if not rem_codes:
        try:
            lock_path.unlink()
        except FileNotFoundError as exc:
            print(f"[WARN emitter] _sync_abn12_active_pos_lock unlink {lock_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
    elif rem_codes != old_codes:
        rem_pos = [p for p in old_pos if str(p.get("code6") or "").zfill(6) in set(rem_codes)]
        atomic_write_json(lock_path, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": rem_codes,
            "positions": rem_pos,
        })


def _collect_active_duli_kayidong_held_codes(
    snapshot: dict | None,
    sell_plan_path: Path,
    trade_date_hint: str,
    lock_path: Path | None = None,
    premarket: bool = False,
) -> set[str]:
    """Identify currently held s_duli_kayidong stock codes to inject into exclude_codes."""
    held: set[str] = set()
    td_ref = _infer_target_trade_date(trade_date_hint, premarket=premarket)
    eff_lock = Path(lock_path) if lock_path is not None else _em('DULI_KAYIDONG_ACTIVE_POS_PATH', DULI_KAYIDONG_ACTIVE_POS_PATH)
    snap_codes: set[str] = set()
    has_snap = isinstance(snapshot, dict)
    if has_snap:
        for p in (snapshot.get("positions") or []):
            if int(p.get("volume") or 0) > 0:
                raw_c = str(p.get("code") or "").strip().split(".")[0]
                if raw_c.isdigit():
                    snap_codes.add(raw_c.zfill(6))
    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        p_dt = str(raw_plan.get("plan_date") or raw_plan.get("trade_date") or raw_plan.get("sell_date") or raw_plan.get("target_date") or "").strip()[:10]
        if p_dt and p_dt == td_ref:
            src = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
            raw_s = str(src.get("SELL_STRATEGY") or src.get("strategy") or "").strip()
            if STRAT_ID_MAP.get(raw_s, raw_s) == "s_duli_kayidong":
                sc = str(src.get("SELL_CODE") or "").strip().split(".")[0]
                if sc.isdigit():
                    held.add(sc.zfill(6))
    if has_snap and snap_codes:
        pf_path = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
        if pf_path.exists():
            pf_pos = _index_portfolio_positions(load_json_tolerant(pf_path))
            for c6 in snap_codes:
                pinfo = pf_pos.get(c6) or {}
                raw_s = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                b_dt_pf = str(pinfo.get("buy_date") or pinfo.get("entry_date") or "").strip()[:10]
                if STRAT_ID_MAP.get(raw_s, raw_s) == "s_duli_kayidong" and ((not b_dt_pf) or b_dt_pf < td_ref):
                    held.add(c6)
    lk = load_json_tolerant(eff_lock)
    if isinstance(lk, dict):
        root_bdt = str(lk.get("buy_date") or lk.get("trade_date") or "").strip()[:10]
        for hc in (lk.get("held_codes") or []):
            c6 = str(hc or "").strip().split(".")[0]
            if c6.isdigit():
                c6 = c6.zfill(6)
                if ((not has_snap) or (c6 in snap_codes)) and ((not root_bdt) or root_bdt < td_ref):
                    held.add(c6)
        for hp in (lk.get("positions") or []):
            if not isinstance(hp, dict):
                continue
            c6 = str(hp.get("code6") or hp.get("code") or "").strip().split(".")[0]
            b_dt_hp = str(hp.get("buy_date") or root_bdt or "").strip()[:10]
            if c6.isdigit():
                c6 = c6.zfill(6)
                if ((not has_snap) or (c6 in snap_codes)) and ((not b_dt_hp) or b_dt_hp < td_ref):
                    held.add(c6)
    return held


def _sync_duli_kayidong_active_pos_lock(
    buy: dict,
    pick_meta: dict,
    snapshot: dict | None,
    trade_date: str,
    gen_cst: str,
    lock_path: Path | None = None,
) -> None:
    """Maintain s_duli_kayidong_active_pos.json in live mode; auto-clean when online snapshot confirms flat."""
    eff_lock = Path(lock_path) if lock_path is not None else _em('DULI_KAYIDONG_ACTIVE_POS_PATH', DULI_KAYIDONG_ACTIVE_POS_PATH)
    b_mode = str(buy.get("BUY_MODE") or "NONE")
    b_strat = str(buy.get("BUY_STRATEGY") or pick_meta.get("strategy") or "").strip()
    if b_mode in ("OPEN_DIRECT", "BREAKOUT") and b_strat == "s_duli_kayidong" and buy.get("BUY_CODE"):
        c6 = str(buy["BUY_CODE"]).split(".")[0].zfill(6)
        merged_pos: list[dict] = []
        if eff_lock.exists():
            old_lk = load_json_tolerant(eff_lock)
            if isinstance(old_lk, dict):
                old_pos_list = [p for p in (old_lk.get("positions") or []) if isinstance(p, dict)]
                old_upd = str(old_lk.get("updated_at") or "").strip()
                has_online_snap = isinstance(snapshot, dict) and (snapshot.get("broker_online") is True)
                snap_upd_m = str((snapshot or {}).get("updated_at") or "").strip() if has_online_snap else ""
                snap_dt_m = str((snapshot or {}).get("date") or snap_upd_m or "").strip()[:10] if has_online_snap else ""
                snap_c6s_m = {
                    str(p.get("code") or "").strip().split(".")[0].zfill(6)
                    for p in ((snapshot or {}).get("positions") or [])
                    if int(p.get("volume") or 0) > 0 and str(p.get("code") or "").strip().split(".")[0].isdigit()
                } if isinstance(snapshot, dict) else set()
                seen_old: set[str] = set()
                for x in old_pos_list:
                    c6x = str(x.get("code6") or x.get("code") or "").strip().split(".")[0].zfill(6)
                    if (not c6x) or (not c6x.isdigit()) or (c6x == c6) or (c6x in seen_old):
                        continue
                    if has_online_snap:
                        b_dtx = str(x.get("buy_date") or old_lk.get("trade_date") or "")[:10]
                        snap_is_fresh_m = bool(
                            (snap_upd_m and old_upd and snap_upd_m > old_upd)
                            or (snap_dt_m and b_dtx and snap_dt_m > b_dtx)
                        )
                        if (c6x in snap_c6s_m) or (not snap_is_fresh_m):
                            merged_pos.append(x)
                            seen_old.add(c6x)
                    else:
                        merged_pos.append(x)
                        seen_old.add(c6x)
                for hc in (old_lk.get("held_codes") or []):
                    c6h = str(hc or "").strip().split(".")[0].zfill(6)
                    if (not c6h) or (not c6h.isdigit()) or (c6h == c6) or (c6h in seen_old):
                        continue
                    b_dth = str(old_lk.get("buy_date") or old_lk.get("trade_date") or "")[:10]
                    if has_online_snap:
                        snap_is_fresh_h = bool(
                            (snap_upd_m and old_upd and snap_upd_m > old_upd)
                            or (snap_dt_m and b_dth and snap_dt_m > b_dth)
                        )
                        if not ((c6h in snap_c6s_m) or (not snap_is_fresh_h)):
                            continue
                    merged_pos.append({
                        "code6": c6h,
                        "qmt_code": to_qmt_code(c6h),
                        "buy_date": b_dth,
                    })
                    seen_old.add(c6h)
        merged_pos.append({
            "code6": c6,
            "qmt_code": str(buy["BUY_CODE"]),
            "buy_date": trade_date,
            "px_95_limit": float(pick_meta.get("tier0_ref_95_line") or 0.0),
        })
        held_codes_merged = [
            str(p.get("code6") or p.get("code") or "").strip().split(".")[0].zfill(6)
            for p in merged_pos
        ]
        atomic_write_json(eff_lock, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": held_codes_merged,
            "positions": merged_pos,
        })
        return

    if (not eff_lock.exists()) or (not isinstance(snapshot, dict)) or (snapshot.get("broker_online") is not True):
        return
    lk = load_json_tolerant(eff_lock)
    if not isinstance(lk, dict):
        return
    snap_upd = str(snapshot.get("updated_at") or "").strip()
    snap_dt_c = str(snapshot.get("date") or snap_upd or "").strip()[:10]
    snap_c6s = {
        str(p.get("code") or "").strip().split(".")[0].zfill(6)
        for p in (snapshot.get("positions") or [])
        if int(p.get("volume") or 0) > 0 and str(p.get("code") or "").strip().split(".")[0].isdigit()
    }
    lk_upd = str(lk.get("updated_at") or "").strip()
    old_pos = [p for p in (lk.get("positions") or []) if isinstance(p, dict)]
    kept = []
    for x in old_pos:
        c6x = str(x.get("code6") or x.get("code") or "").strip().split(".")[0].zfill(6)
        b_dtx = str(x.get("buy_date") or lk.get("trade_date") or "")[:10]
        snap_is_fresh = bool(
            (snap_upd and lk_upd and snap_upd > lk_upd)
            or (snap_dt_c and b_dtx and snap_dt_c > b_dtx)
        )
        if (c6x in snap_c6s) or (not snap_is_fresh):
            kept.append(x)
    if not kept:
        try:
            eff_lock.unlink()
        except FileNotFoundError as exc:
            print(f"[WARN emitter] _sync_duli_kayidong_active_pos_lock unlink {eff_lock}: {type(exc).__name__}: {exc}", file=sys.stderr)
    elif len(kept) != len(old_pos):
        kept_codes = [str(p.get("code6") or p.get("code") or "").strip().split(".")[0].zfill(6) for p in kept]
        atomic_write_json(eff_lock, {
            "updated_at": gen_cst,
            "trade_date": trade_date,
            "held_codes": kept_codes,
            "positions": kept,
        })


def emit_daily_signal(
    strict: bool = True,
    premarket: bool = False,
    mock_open: str = "",
    dry_run_emit: bool = False,
    out_path: Path | None = None,
    account_id: str | None = None,
    sell_plan_path: Path | None = None,
    snapshot_path: Path | None = None,
    generated_at_override: str = "",
    trade_date_override: str = "",
    exclude_codes: str = "",
    override_buy: str = "",
    abn12_lock_path: Path | None = None,
    duli_kayidong_lock_path: Path | None = None,
) -> tuple[dict, Path]:
    t0 = time.time()
    account_id = str(account_id) if account_id is not None else str(_em("DEFAULT_ACCOUNT_ID", DEFAULT_ACCOUNT_ID))
    sell_plan_path = Path(sell_plan_path) if sell_plan_path is not None else _em("TOMORROW_SELL_PLAN_PATH", TOMORROW_SELL_PLAN_PATH)
    snapshot_path = Path(snapshot_path) if snapshot_path is not None else _em("LIVE_SNAPSHOT_PATH", LIVE_SNAPSHOT_PATH)
    abn12_lock_path = Path(abn12_lock_path) if abn12_lock_path is not None else _em("ABN12_ACTIVE_POS_PATH", ABN12_ACTIVE_POS_PATH)
    v22_args = argparse.Namespace(
        premarket=premarket,
        strict=strict,
        refresh_cache=False,
        mock_open=mock_open,
        threshold=_em('f45', f45).DEFAULT_4TO5_THRESHOLD,
    )
    mock_map: dict[str, float] = {}
    if mock_open:
        for pair in mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())

    snap = load_json_tolerant(snapshot_path)
    excl_set = _parse_code_set(exclude_codes)
    inferred_td = _infer_target_trade_date(trade_date_override, premarket=premarket)
    abn12_held_set = _collect_active_abn12_held_codes(
        snap, sell_plan_path, inferred_td, lock_path=abn12_lock_path, premarket=premarket,
    )
    abn12_excl_set = excl_set | abn12_held_set
    kayidong_held_set = _collect_active_duli_kayidong_held_codes(
        snap, sell_plan_path, inferred_td, lock_path=duli_kayidong_lock_path, premarket=premarket,
    )
    kayidong_excl_set = excl_set | kayidong_held_set
    kd_buy_date_arg = trade_date_override or (inferred_td if premarket else None)
    with ThreadPoolExecutor(max_workers=6) as ex:
        fut_fg = ex.submit(_em('ffg', ffg).evaluate_fangong_today, premarket=premarket, mock_open=(mock_map or None))
        fut_dc = ex.submit(_em('_safe_run_dual_core', _safe_run_dual_core))
        fut_kd = ex.submit(_em('_safe_run_duli_kayidong', _safe_run_duli_kayidong), premarket=premarket, mock_open=(mock_map or None), exclude_codes=kayidong_excl_set, buy_date=kd_buy_date_arg)
        fut_20 = ex.submit(_em('_safe_run_20cm_ranglu', _safe_run_20cm_ranglu), premarket=premarket, mock_open=(mock_map or None), exclude_codes=excl_set)
        fut_abn = ex.submit(_em('_safe_run_abn12', _safe_run_abn12), premarket=premarket, mock_open=(mock_map or None), exclude_codes=abn12_excl_set, buy_date=(trade_date_override or None))
        res_v22 = _em('v22', v22).run_v22_shadow(v22_args, return_details=True)
        res_fg = fut_fg.result()
        res_dc, dc_err = fut_dc.result()
        res_kd, kd_err = fut_kd.result()
        res_20cm, ranglu_err = fut_20.result()
        res_abn12, abn12_err = fut_abn.result()

    trade_date = str(trade_date_override or res_v22.get("date") or now_cst().strftime("%Y-%m-%d")).strip()
    gen_cst = str(generated_at_override or now_cst().strftime("%Y-%m-%d %H:%M:%S")).strip()

    buy, pick_meta = _em('build_buy_params', build_buy_params)(
        res_v22, res_fg, premarket=premarket,
        res_dc=res_dc, mock_open=(mock_map or None), dc_err=dc_err,
        exclude_codes=exclude_codes, override_buy=override_buy,
        res_20cm=res_20cm, ranglu_err=ranglu_err,
        res_abn12=res_abn12, abn12_err=abn12_err,
        trade_date=trade_date,
        res_kayidong=res_kd, kayidong_err=kd_err,
    )
    sell, sell_meta = _em('build_sell_params', build_sell_params)(trade_date, sell_plan_path=sell_plan_path, snapshot=snap)
    buy, sell, pick_meta, sell_meta = _em('apply_0925_conditional_yield', apply_0925_conditional_yield)(
        buy, sell, pick_meta, sell_meta,
        trade_date=trade_date, sig_date=str(res_v22.get("sig_date") or ""),
        snapshot=snap, sell_plan_path=sell_plan_path,
    )
    sell_open_ret_hint: float | None = None
    if (not premarket) and sell.get("SELL_CODE"):
        _sc6_v253 = str(sell["SELL_CODE"]).split(".")[0].zfill(6)
        if _sc6_v253 in mock_map:
            sell_open_ret_hint = float(mock_map[_sc6_v253])
        else:
            sell_open_ret_hint = _em('_fetch_tencent_open_ret', _fetch_tencent_open_ret)(str(sell["SELL_CODE"]), trade_date=trade_date)
        if sell_open_ret_hint is not None:
            sell_meta["open_ret"] = round(sell_open_ret_hint, 5)
    sell, sell_meta = _em('apply_v253_sell_execution_profile', apply_v253_sell_execution_profile)(
        buy, sell, pick_meta, sell_meta, trade_date=trade_date, open_ret_hint=sell_open_ret_hint,
    )
    if (not dry_run_emit) and (not premarket):
        _sync_abn12_active_pos_lock(
            buy, sell, pick_meta, sell_meta, snap, trade_date, gen_cst, lock_path=abn12_lock_path,
        )
        is_real_kd_emit = (out_path is None) or (Path(out_path) == _em('PROD_SIGNAL_PATH', PROD_SIGNAL_PATH)) or (duli_kayidong_lock_path is not None)
        if is_real_kd_emit:
            _sync_duli_kayidong_active_pos_lock(
                buy, pick_meta, snap, trade_date, gen_cst, lock_path=duli_kayidong_lock_path,
            )
        # Clean stale s_duli4b_active_pos.json ONLY when live online snapshot is strictly newer than the lock
        if _em('DULI4B_ACTIVE_POS_PATH', DULI4B_ACTIVE_POS_PATH).exists() and isinstance(snap, dict) and snap.get("broker_online") is True:
            snap_upd = str(snap.get("updated_at") or "").strip()
            snap_dt_c = str(snap.get("date") or snap_upd or "").strip()[:10]
            snap_c6s = {
                str(p.get("code") or "").split(".")[0].zfill(6)
                for p in (snap.get("positions") or [])
                if int(p.get("volume") or 0) > 0
            }
            d4b_lk = load_json_tolerant(_em('DULI4B_ACTIVE_POS_PATH', DULI4B_ACTIVE_POS_PATH))
            if isinstance(d4b_lk, dict):
                lk_upd = str(d4b_lk.get("updated_at") or "").strip()
                kept = []
                for x in (d4b_lk.get("positions") or []):
                    if not isinstance(x, dict):
                        continue
                    c6x = str(x.get("code6") or "").zfill(6)
                    b_dtx = str(x.get("buy_date") or "")[:10]
                    snap_is_fresh = bool(
                        (snap_upd and lk_upd and snap_upd > lk_upd)
                        or (snap_dt_c and b_dtx and snap_dt_c > b_dtx)
                    )
                    if (c6x in snap_c6s) or (not snap_is_fresh):
                        kept.append(x)
                if len(kept) != len(d4b_lk.get("positions") or []):
                    atomic_write_json(_em('DULI4B_ACTIVE_POS_PATH', DULI4B_ACTIVE_POS_PATH), {"updated_at": gen_cst, "positions": kept})
    buy_v232_ref = _em('build_v232_buy_exit_ref', build_v232_buy_exit_ref)(buy, trade_date, pick_meta=pick_meta)
    if buy_v232_ref is not None:
        pick_meta["v232_buy_exit_ref"] = buy_v232_ref

    try:
        import independent_regime_guard as _irg
        rg_raw = _irg.evaluate_independent_regime_guard(asof_date=trade_date)
        rg_lvl = str((rg_raw or {}).get("overall_status") or "GREEN")
        rg_short = _irg.format_guard_short_line(rg_raw)
        rg_res = dict(rg_raw) if isinstance(rg_raw, dict) else {"overall_status": rg_lvl}
        rg_res["alert_level"] = rg_lvl
        rg_res["short_line"] = rg_short
        if rg_lvl in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS"):
            print(f"[WARN_INDEPENDENT_REGIME_GUARD {rg_lvl}] {rg_short}", file=sys.stderr)
    except Exception as exc_rg:
        rg_res = {
            "schema": "independent_regime_guard_v1",
            "asof_date": trade_date,
            "overall_status": "ERROR",
            "alert_level": "ERROR",
            "short_line": f"[独立策略风控异常] {type(exc_rg).__name__}:{exc_rg}",
            "error": f"{type(exc_rg).__name__}:{exc_rg}",
            "warnings": [f"independent_regime_guard评估异常: {type(exc_rg).__name__}:{exc_rg}"],
        }
        print(f"[WARN_INDEPENDENT_REGIME_GUARD ERROR] {rg_res['short_line']}", file=sys.stderr)

    sig_id = make_signal_id(trade_date, gen_cst, buy, sell)
    elapsed_sec = round(time.time() - t0, 3)

    d4b_tl = _em('_compute_d4b_tail_traffic_light', _compute_d4b_tail_traffic_light)(trade_date, sig_date=str(res_v22.get("sig_date") or ""))
    pick_meta["d4b_tail_traffic_light"] = str(d4b_tl.get("light") or "GREEN_EMPTY")
    pick_meta["d4b_tail_traffic_label"] = str(d4b_tl.get("label") or "")
    pick_meta["d4b_tail_traffic_detail"] = str(d4b_tl.get("detail") or "")

    tail_d4b_cands: list = []
    tail_d4b_real_turn_min: float = 40.0
    tail_d4b_park_swap: bool = False
    if (not premarket) and pick_meta["d4b_tail_traffic_light"] == "YELLOW_WAIT":
        try:
            import duli_4b_tail_scanner as _d4b_mc
            mc = _d4b_mc.compute_d4b_morning_candidates(
                asof_date=(str(res_v22.get("sig_date") or "").strip()[:10] or None),
                today_str=trade_date,
                sell_plan_path=sell_plan_path,
                snapshot_path=snapshot_path,
            )
            tail_d4b_cands = list(mc.get("tail_d4b_cands") or [])
            tail_d4b_real_turn_min = float(mc.get("tail_d4b_real_turn_min") or 40.0)
            sell_already_clearing = bool(sell.get("SELL_BASKET")) or float(sell.get("SELL_0925_CUT_BELOW") or 0.0) >= 9000.0
            tail_d4b_park_swap = bool(tail_d4b_cands) and bool(mc.get("tail_d4b_park_swap")) and (not sell_already_clearing)
            pick_meta["tail_d4b_park_swap_reason"] = str(mc.get("park_swap_reason") or "")
        except Exception as _exc_d4mc:
            print(f"[WARN emitter] compute_d4b_morning_candidates fail-closed: {type(_exc_d4mc).__name__}: {_exc_d4mc}", file=sys.stderr)
            tail_d4b_cands, tail_d4b_park_swap = [], False

    if str(pick_meta.get("strategy") or "").strip() == "s_a2_tech_top2_yield" and "（可调整）" not in str(pick_meta.get("v22_pick") or ""):
        name_lbl, a2_tag = _format_a2_yield_label(str(buy.get("BUY_CODE") or ""), pick_meta)
        op_v = pick_meta.get("open_pct")
        op_tag = f"开盘{float(op_v) * 100.0:+.2f}%" if op_v is not None else "开盘未知%"
        pick_meta["v22_pick"] = f"科技前2近线提拔 {name_lbl}{a2_tag[:-1]} | {op_tag} | 可让位]"

    payload = {
        "schema": _em('SCHEMA_VERSION', SCHEMA_VERSION),
        "display_version": _em('DISPLAY_VERSION', DISPLAY_VERSION),
        "system_version": _em('SYSTEM_VERSION', SYSTEM_VERSION),
        "trade_date": trade_date,
        "sig_date": str(res_v22.get("sig_date") or ""),
        "generated_at_cst": gen_cst,
        "signal_id": sig_id,
        "source_version": _em('SOURCE_VERSION', SOURCE_VERSION),
        "account_id": str(account_id),
        "dry_run_emit": bool(dry_run_emit),
        "elapsed_sec": elapsed_sec,
        "d4b_tail_traffic_light": pick_meta["d4b_tail_traffic_light"],
        "tail_d4b_cands": tail_d4b_cands,
        "tail_d4b_real_turn_min": tail_d4b_real_turn_min,
        "tail_d4b_park_swap": tail_d4b_park_swap,
        "buy": buy,
        "sell": sell,
        "pick_meta": pick_meta,
        "sell_meta": sell_meta,
        "independent_regime_guard": rg_res,
        "account_snapshot": summarize_snapshot(snap),
        "human_summary": _em('build_human_summary', build_human_summary)(trade_date, buy, sell, pick_meta, sell_meta),
    }

    target_path = Path(out_path) if out_path else (_em('TEST_SIGNAL_PATH', TEST_SIGNAL_PATH) if dry_run_emit else _em('PROD_SIGNAL_PATH', PROD_SIGNAL_PATH))
    atomic_write_json(target_path, payload)
    return payload, target_path


def _probe_dual_exchange_ready(today_str: str) -> bool:
    """Pit #4: 双所竞价就绪探针, 同时确认沪市 sh000001 与深市 sz399001 09:25 开盘价均已刷新."""
    url = "http://qt.gtimg.cn/q=sh000001,sz399001"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=1.5) as resp:
            raw = resp.read().decode("gbk", "ignore")
        ready = {}
        for line in raw.splitlines():
            if '="' not in line:
                continue
            lhs, rhs = line.split('="', 1)
            sym = "sh000001" if "sh000001" in lhs else ("sz399001" if "sz399001" in lhs else "")
            if not sym:
                continue
            f = rhs.split("~")
            if len(f) <= 30:
                continue
            op = float(f[5] or 0.0)
            q_ts = str(f[30]).strip()
            dt8 = q_ts[:8]
            q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
            q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
            ready[sym] = (q_dt == today_str) and (q_hhmm >= "0925") and (op > 0.0)
        return bool(ready.get("sh000001")) and bool(ready.get("sz399001"))
    except Exception as exc_pr:
        print(f"[WARN_DUAL_EXCHANGE_PROBE] {today_str}: {type(exc_pr).__name__}:{exc_pr}", file=sys.stderr)
        return False


def _probe_sh000001_ready(today_str: str) -> bool:
    return _probe_dual_exchange_ready(today_str)


def wait_until_092502_if_needed() -> None:
    """Pit #4: launchd 于 09:25:00 触发时，精确等待至 09:25:04.0 并双所探针确认沪深竞价均已刷新（最长到 09:25:10）。"""
    now = now_cst()
    if not is_cn_trading_day(now.date()):
        return
    today_str = now.strftime("%Y-%m-%d")
    hms = int(now.strftime("%H%M%S"))
    if 92455 <= hms < 92504:
        target = now.replace(hour=9, minute=25, second=4, microsecond=0)
        delta = (target - now).total_seconds()
        if 0.0 < delta <= 10.0:
            time.sleep(delta)
    # 09:25:04~09:25:10 期间双所探针确认 sh000001 + sz399001 当日开盘价均已就绪（防深市滞后1~3秒误判）
    for _ in range(18):
        cur = now_cst()
        cur_hms = int(cur.strftime("%H%M%S"))
        if not (92504 <= cur_hms < 92510):
            break
        if _probe_dual_exchange_ready(today_str):
            break
        time.sleep(0.4)


def build_l24_overrides_from_payload(
    payload: dict,
    dry_run_l24: bool = False,
    auto_json_enabled: bool = False,
) -> dict:
    ov = {
        "DRY_RUN": bool(dry_run_l24),
        "AUTO_JSON_ENABLED": bool(auto_json_enabled),
        "ACCOUNT_ID": str(payload.get("account_id") or _em('DEFAULT_ACCOUNT_ID', DEFAULT_ACCOUNT_ID)),
        "TRADE_DATE": str(payload.get("trade_date") or ""),
    }
    ov.update(payload.get("buy") or {})
    ov.update(payload.get("sell") or {})
    return ov

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""S4.5 EOD closeout marker writer (replaces retired quant_4bucket_engine reconcile for eod_done)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import threading
import uuid
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SIM_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day, prev_cn_trading_day  # noqa: E402
import s45_morning_watchlist_helper as wl_helper  # noqa: E402

EOD_DONE_DIR = SIM_DIR / "data" / "eod_done"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"
REAL_SSOT_PATH = SIM_DIR / "data" / "real_account_18890995_ssot.json"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _norm_c6(code: object) -> str:
    raw = str(code or "").strip().upper().split(".")[0]
    return raw.zfill(6) if raw.isdigit() else ""


def _compute_real_ssot_parity(live_held_codes: list[str], ssot_path: Path = REAL_SSOT_PATH) -> str:
    if not ssot_path.exists():
        return "SSOT_MISSING"
    try:
        ssot = json.loads(ssot_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN s45_eod_closeout] 读取 {ssot_path} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return "SSOT_MISSING"
    if not isinstance(ssot, dict):
        return "SSOT_MISSING"
    ssot_codes: set[str] = set()
    pos_all = ssot.get("positions_all")
    if isinstance(pos_all, list) and pos_all:
        for p in pos_all:
            if isinstance(p, dict) and int(p.get("volume", 1) or 0) > 0:
                c6 = _norm_c6(p.get("code"))
                if c6:
                    ssot_codes.add(c6)
    elif isinstance(ssot.get("position"), dict):
        p0 = ssot["position"]
        if int(p0.get("volume", 1) or 0) > 0:
            c6 = _norm_c6(p0.get("code"))
            if c6:
                ssot_codes.add(c6)
    live_codes = {c for c in (_norm_c6(x) for x in live_held_codes) if c}
    return "MATCH" if ssot_codes == live_codes else "MISMATCH"


def _to_qmt_code(c6: str) -> str:
    return f"{c6}.SH" if c6.startswith(("5", "6", "9")) else f"{c6}.SZ"


def _collect_active_short_term_codes(
    td_iso: str,
    bridge_dir: Path,
    data_dir: Path,
    pf_path: Path,
) -> set[str]:
    """Collect active short-term strategy codes so s45 --auto-park-manual NEVER hijacks them into manual_astock2_park."""
    active: set[str] = set()
    for fname in ("s_duli4b_active_pos.json", "s_abn12_active_pos.json", "s_duli_kayidong_active_pos.json"):
        fp = data_dir / fname
        if not fp.exists():
            continue
        try:
            obj = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
            if not isinstance(obj, dict):
                continue
            for hc in (obj.get("held_codes") or []):
                c6 = _norm_c6(hc)
                if c6:
                    active.add(c6)
            for pos in (obj.get("positions") or []):
                if isinstance(pos, dict):
                    c6 = _norm_c6(pos.get("code6") or pos.get("code") or pos.get("qmt_code"))
                    if c6:
                        active.add(c6)
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 读取短线持仓锁 {fp} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    if pf_path.exists():
        try:
            pf = json.loads(pf_path.read_text(encoding="utf-8", errors="ignore"))
            a_pos = ((pf.get("accounts") or {}).get("a_share") or {}).get("positions") if isinstance(pf, dict) else None
            items = list(a_pos.items()) if isinstance(a_pos, dict) else ([("", x) for x in a_pos] if isinstance(a_pos, list) else [])
            for k, v in items:
                if not isinstance(v, dict):
                    continue
                sh = int(v.get("shares", v.get("volume", 1)) or 0)
                if sh <= 0:
                    continue
                strat_p = str(v.get("strategy_id") or v.get("strategy") or "").strip()
                if strat_p == "manual_astock2_park":
                    continue
                c6 = _norm_c6(v.get("ticker") or v.get("code") or k)
                if c6:
                    active.add(c6)
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 读取 {pf_path} 短线持仓失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    sig_p = bridge_dir / "daily_order_signal.json"
    if sig_p.exists():
        try:
            sig = json.loads(sig_p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(sig, dict) and str(sig.get("trade_date") or "").strip()[:10] == td_iso[:10]:
                b = sig.get("buy") if isinstance(sig.get("buy"), dict) else {}
                if str(b.get("BUY_MODE") or "NONE") != "NONE":
                    c_b = _norm_c6(b.get("BUY_CODE"))
                    if c_b:
                        active.add(c_b)
                    for bc in (b.get("BUY_BASKET") or []):
                        c_bc = _norm_c6(bc)
                        if c_bc:
                            active.add(c_bc)
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 读取 {sig_p} 当日买单失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return active


def run_eod_closeout(
    trade_date: str | None = None,
    dry_run: bool = False,
    bridge_dir: Path = BRIDGE_DIR,
    auto_park_manual: bool = True,
    eod_done_dir: Path = EOD_DONE_DIR,
    data_dir: Path = SIM_DIR / "data",
    pf_path: Path = SIM_DIR / "portfolio_state.json",
) -> dict:
    now = datetime.datetime.now().astimezone()
    td_obj = datetime.date.fromisoformat(trade_date) if trade_date else now.date()
    if (not is_cn_trading_day(td_obj)) and (not dry_run):
        status = "SKIP_WEEKEND" if td_obj.weekday() >= 5 else "SKIP_HOLIDAY"
        return {"status": status, "trade_date": td_obj.isoformat()}
    next_td = next_cn_trading_day(td_obj)
    guard = wl_helper.check_live_sell_plan_guard(next_td, bridge_dir=bridge_dir)

    sim_pos_cnt = 0
    if pf_path.exists():
        try:
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            sim_pos_cnt = len(((pf.get("accounts") or {}).get("a_share") or {}).get("positions") or {})
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 读取 {pf_path} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
            sim_pos_cnt = -1

    short_term_codes = _collect_active_short_term_codes(td_obj.isoformat(), bridge_dir, data_dir=data_dir, pf_path=pf_path)

    live_held_codes = guard.get("held_codes") or []
    odd_lot_residuals: list[dict] = []
    multi_pos_roles: list[dict] = []
    snap_p = bridge_dir / "live_account_snapshot.json"
    plan_p = bridge_dir / "tomorrow_sell_plan.json"
    plan_codes: set[str] = set()
    unplanned_lots: list[dict] = []
    prev_plan_buy_dates: dict[str, str] = {}
    if plan_p.exists():
        try:
            pl_obj = json.loads(plan_p.read_text(encoding="utf-8"))
            if isinstance(pl_obj, dict):
                pl_dt = str(pl_obj.get("plan_date") or pl_obj.get("trade_date") or pl_obj.get("sell_date") or pl_obj.get("target_date") or "").strip()[:10]
                s_obj = pl_obj.get("sell") if isinstance(pl_obj.get("sell"), dict) else pl_obj
                prev_sc = _norm_c6(s_obj.get("SELL_CODE") or pl_obj.get("SELL_CODE"))
                prev_bd = str(s_obj.get("buy_date") or pl_obj.get("buy_date") or "").strip()[:10]
                if prev_sc and prev_bd:
                    prev_plan_buy_dates[prev_sc] = prev_bd
                if pl_dt == next_td:
                    if s_obj.get("SELL_CODE"):
                        plan_codes.add(_norm_c6(s_obj["SELL_CODE"]))
                    for bc in (s_obj.get("SELL_BASKET") or []):
                        c_bc = _norm_c6(bc)
                        if c_bc:
                            plan_codes.add(c_bc)
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 解析 {plan_p} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    if snap_p.exists():
        try:
            sn_obj = json.loads(snap_p.read_text(encoding="utf-8"))
            for p_it in ((sn_obj or {}).get("positions") or []):
                vol_i = int(p_it.get("volume") or 0)
                if vol_i <= 0:
                    continue
                c6_i = _norm_c6(p_it.get("code"))
                can_i = int(p_it.get("can_use") or 0)
                if vol_i < 100:
                    odd_lot_residuals.append({"code6": c6_i, "volume": vol_i, "note": "零股残余(<100股), 仅提醒不自动报废单"})
                if vol_i < 100:
                    role_i = "odd_lot_residual"
                elif c6_i in plan_codes:
                    role_i = "sell_guard_managed"
                elif c6_i in short_term_codes:
                    role_i = "short_term_active_no_plan"
                else:
                    role_i = "manual_park_or_unplanned"
                multi_pos_roles.append({"code6": c6_i, "volume": vol_i, "can_use": can_i, "role": role_i})
                if vol_i >= 100 and c6_i and (c6_i not in plan_codes) and (c6_i not in short_term_codes):
                    px_i = float(
                        p_it.get("last_price")
                        or p_it.get("market_price")
                        or p_it.get("close")
                        or p_it.get("open_price")
                        or 0.0
                    )
                    mv_i = float(p_it.get("market_value") or 0.0)
                    if px_i <= 0.0 and mv_i > 0.0 and vol_i > 0:
                        px_i = mv_i / float(vol_i)
                    unplanned_lots.append({
                        "code6": c6_i,
                        "qcode": _to_qmt_code(c6_i),
                        "volume": vol_i,
                        "can_use": can_i,
                        "price": round(px_i, 2) if px_i > 0.0 else 0.0,
                        "market_value": mv_i if mv_i > 0.0 else (px_i * vol_i),
                    })
        except Exception as exc:
            print(f"[WARN s45_eod_closeout] 解析 {snap_p} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)

    auto_park_written: dict | None = None
    if auto_park_manual and (not plan_codes) and unplanned_lots:
        unplanned_lots.sort(key=lambda x: (float(x.get("market_value") or 0.0), int(x.get("volume") or 0)), reverse=True)
        top_u = unplanned_lots[0]
        c6_u = top_u["code6"]
        qcode_u = top_u["qcode"]
        park_bdt = td_obj.isoformat() if top_u["can_use"] == 0 else prev_plan_buy_dates.get(c6_u, prev_cn_trading_day(td_obj))
        park_payload = {
            "plan_date": next_td,
            "trade_date": next_td,
            "generated_at": now.isoformat(timespec="seconds"),
            "source": "s45_auto_park_manual",
            "strategy": "manual_astock2_park",
            "yield_on_any_buy": True,
            "buy_date": park_bdt,
            "SELL_CODE": qcode_u,
            "SELL_STRATEGY": "s_5ban",
            "SELL_PRE_CLOSE": top_u["price"],
            "SELL_0925_CUT_BELOW": 0.0,
            "SELL_0925_TP_ABOVE": 0.0,
            "SELL_PRE_LIMIT_TP_PX": 0.0,
            "SELL_1455_MODE": "NONE",
            "SELL_GUARD_START_HHMM": 0,
            "sell": {
                "SELL_CODE": qcode_u,
                "SELL_STRATEGY": "s_5ban",
                "SELL_PRE_CLOSE": top_u["price"],
                "SELL_0925_CUT_BELOW": 0.0,
                "SELL_0925_TP_ABOVE": 0.0,
                "SELL_PRE_LIMIT_TP_PX": 0.0,
                "SELL_1455_MODE": "NONE",
                "SELL_GUARD_START_HHMM": 0,
                "strategy": "manual_astock2_park",
                "yield_on_any_buy": True,
                "buy_date": park_bdt,
            },
            "sell_meta": {
                "strategy": "manual_astock2_park",
                "yield_on_any_buy": True,
                "auto_parked_by": "s45_eod_closeout",
            },
        }
        extra_codes = [x["qcode"] for x in unplanned_lots[1:]]
        if extra_codes:
            print(
                f"[WARN s45_eod_closeout] 检测到多只手工未入计划持仓({len(unplanned_lots)}只), 已按市值优先托管 {qcode_u}, 其余需人工关注: {','.join(extra_codes)}",
                file=sys.stderr,
            )
        auto_park_written = {
            "plan_date": next_td,
            "SELL_CODE": qcode_u,
            "strategy": "manual_astock2_park",
            "yield_on_any_buy": True,
            "buy_date": park_bdt,
            "written": (not dry_run),
            "unplanned_count": len(unplanned_lots),
            "extra_unplanned_codes": extra_codes,
        }
        if not dry_run:
            _atomic_write_text(plan_p, json.dumps(park_payload, ensure_ascii=False, indent=2) + "\n")
            guard = wl_helper.check_live_sell_plan_guard(next_td, bridge_dir=bridge_dir)
    summary = {
        "trade_date": td_obj.isoformat(),
        "next_trade_date": next_td,
        "engine": "S4.5_eod_closeout",
        "written_at": now.isoformat(timespec="seconds"),
        "live_held_codes": live_held_codes,
        "odd_lot_residuals": odd_lot_residuals,
        "multi_pos_roles": multi_pos_roles,
        "auto_park_manual": auto_park_written,
        "real_ssot_parity": _compute_real_ssot_parity(live_held_codes),
        "sell_plan_guard_status": guard.get("status"),
        "sell_plan_guard_note": guard.get("note"),
        "sim_a_share_positions": sim_pos_cnt,
    }
    if not dry_run:
        eod_done_dir.mkdir(parents=True, exist_ok=True)
        ymd = td_obj.strftime("%Y%m%d")
        _atomic_write_text(
            eod_done_dir / f"{ymd}_close.json",
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        )
        _atomic_write_text(eod_done_dir / ymd, f"{now.isoformat(timespec='seconds')} s45_ok\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="S4.5 EOD closeout marker writer")
    ap.add_argument("--date", default="", help="Override YYYY-MM-DD")
    ap.add_argument("--dry-run", action="store_true", help="Check only, do not write eod_done")
    ap.add_argument(
        "--auto-park-manual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-write tomorrow_sell_plan.json (manual_astock2_park) for unplanned >=100-share holdings (default: True)",
    )
    args = ap.parse_args()
    res = run_eod_closeout(trade_date=args.date or None, dry_run=args.dry_run, auto_park_manual=args.auto_park_manual)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()

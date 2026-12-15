#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""independent_regime_guard.py — Universal market-shift guard for all 4 independent A-share strategies.

Implements Buwen's rule across:
  - s_5ban (独立五板)
  - s_duli_kayidong (独立卡异动)
  - s_duli_4b (独立四板)
  - s_duli_20cm (独立20cm)

Triggers RED_REGIME_SHIFT when any independent strategy records >= 2 consecutive closed trades
with ret_pct <= -5.0% (BIG_LOSS_PCT). Read-only on portfolio_state.json and pause map;
never auto-pauses behind Buwen's back.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "astock_data_layer" not in sys.modules, "FORBIDDEN: astock_data_layer"
sys.dont_write_bytecode = True

ROOT_DIR = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT_DIR / "sim-portfolio"
PORTFOLIO_STATE_PATH = SIM_DIR / "portfolio_state.json"
REAL_BROKER_TRADES_PATH = SIM_DIR / "data/real_broker_trades_cn.json"
DAILY_ORDER_SIGNAL_PATH = SIM_DIR / "qmt/qmt_bridge/daily_order_signal.json"
ACTIVE_POS_GLOB = "s_duli*_active_pos.json"
LEDGER_PATH = SIM_DIR / "data/independent_strategy_trade_ledger.jsonl"
PAUSE_PATH = SIM_DIR / "data/independent_strategy_pause.json"

BIG_LOSS_PCT = -5.0

INDEPENDENT_STRATEGIES: dict[str, str] = {
    "s_5ban": "独立五板",
    "s_duli_kayidong": "独立卡异动",
    "s_duli_4b": "独立四板",
    "s_duli_20cm": "独立20cm",
}

STRATEGY_ORDER: tuple[str, ...] = (
    "s_5ban",
    "s_duli_kayidong",
    "s_duli_4b",
    "s_duli_20cm",
)

_SID_ALIASES: dict[str, str] = {
    "s_5ban": "s_5ban",
    "5ban": "s_5ban",
    "duli_5b": "s_5ban",
    "s_duli_5b": "s_5ban",
    "duli5b": "s_5ban",
    "独立五板": "s_5ban",
    "独立5板": "s_5ban",
    "s_duli_kayidong": "s_duli_kayidong",
    "duli_kayidong": "s_duli_kayidong",
    "kayidong": "s_duli_kayidong",
    "独立卡异动": "s_duli_kayidong",
    "s_duli_4b": "s_duli_4b",
    "duli_4b": "s_duli_4b",
    "duli4b": "s_duli_4b",
    "独立四板": "s_duli_4b",
    "独立4板": "s_duli_4b",
    "s_duli_20cm": "s_duli_20cm",
    "duli_20cm": "s_duli_20cm",
    "duli20cm": "s_duli_20cm",
    "独立20cm": "s_duli_20cm",
}

_EXPLICIT_NON_INDEP_STRATS: frozenset[str] = frozenset({
    "s_1to2", "1to2", "s_2to3", "2to3", "s_3to4", "3to4", "s_4to5", "4to5",
    "s_high", "high", "s_fangong", "fangong", "s_abn12", "abn12",
    "s_20cm", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_20cm_deepopen",
    "s_pry", "pry", "s_fund",
})

_STATUS_RANK = {"GREEN": 0, "AMBER_1_BIG_LOSS": 1, "RED_REGIME_SHIFT": 2}


def normalize_sid(raw_sid: Any) -> str:
    """Normalize strategy id or Chinese/short alias to canonical independent strategy ID."""
    key = str(raw_sid or "").strip()
    if not key:
        return ""
    if key in _SID_ALIASES:
        return _SID_ALIASES[key]
    low = key.lower()
    for alias, canon in _SID_ALIASES.items():
        if alias.lower() == low:
            return canon
    return ""


def _norm_code6(raw_code: Any) -> str:
    s = str(raw_code or "").strip().upper()
    if "." in s:
        s = s.split(".", 1)[0]
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits.zfill(6) if digits else s


def _norm_date(raw_dt: Any) -> str:
    s = str(raw_dt or "").strip()[:10]
    if not s:
        return ""
    try:
        datetime.date.fromisoformat(s)
        return s
    except ValueError:
        return ""


def _is_explicit_non_indep(raw_val: Any) -> bool:
    key = str(raw_val or "").strip()
    if not key:
        return False
    if normalize_sid(key):
        return False
    low = key.lower()
    if low in _EXPLICIT_NON_INDEP_STRATS:
        return True
    return any(tok in key for tok in ("控异动", "一进二", "二进三", "三进四", "四进五", "高标", "反攻", "撬板", "让路"))


def _infer_sid_from_entry(entry: dict[str, Any], fallback_sid: str = "") -> str:
    for fld in ("sid", "strategy_id", "strategy", "pick_strategy"):
        raw_v = entry.get(fld)
        cand = normalize_sid(raw_v)
        if cand:
            return cand
        if _is_explicit_non_indep(raw_v):
            return ""
    for fld in ("buy_strategy", "BUY_STRATEGY", "sell_strategy", "SELL_STRATEGY"):
        cand = normalize_sid(entry.get(fld))
        if cand:
            return cand
    if fallback_sid:
        cand = normalize_sid(fallback_sid)
        if cand:
            return cand
    for txt_fld in ("strategy", "strategy_id", "sid", "buy_strategy", "sell_strategy", "note", "reason", "remark"):
        rsn = str(entry.get(txt_fld) or "").strip()
        if not rsn:
            continue
        rsn_low = rsn.lower()
        for tok, canon in (
            ("独立五板", "s_5ban"),
            ("独立5板", "s_5ban"),
            ("s_5ban", "s_5ban"),
            ("s_duli_5b", "s_5ban"),
            ("duli_5b", "s_5ban"),
            ("独立卡异动", "s_duli_kayidong"),
            ("s_duli_kayidong", "s_duli_kayidong"),
            ("duli_kayidong", "s_duli_kayidong"),
            ("kayidong", "s_duli_kayidong"),
            ("独立四板", "s_duli_4b"),
            ("独立4板", "s_duli_4b"),
            ("s_duli_4b", "s_duli_4b"),
            ("duli_4b", "s_duli_4b"),
            ("独立20cm", "s_duli_20cm"),
            ("s_duli_20cm", "s_duli_20cm"),
            ("duli_20cm", "s_duli_20cm"),
        ):
            if tok in rsn or tok in rsn_low:
                return canon
    return ""


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError) as exc:
        print(f"[WARN independent_regime_guard] 非数值字段 {val!r}: {type(exc).__name__}", file=sys.stderr)
        return None


def _extract_ret_pct(entry: dict[str, Any], lot_avg_cost: float = 0.0) -> float | None:
    for fld in ("net_ret_pct", "gross_ret_pct", "ret_pct", "return_pct", "pnl_pct"):
        fv = _to_float(entry.get(fld))
        if fv is not None:
            return fv
    for fld in ("net_ret", "net_ret_080", "gross_ret", "return_ratio"):
        fv = _to_float(entry.get(fld))
        if fv is not None:
            return fv * 100.0

    sell_px = _to_float(entry.get("sell_px") or entry.get("exit_px"))
    buy_px = _to_float(entry.get("buy_px") or entry.get("entry_px"))
    if sell_px is not None and buy_px is not None and buy_px > 0.0 and sell_px > 0.0:
        return (sell_px / buy_px - 1.0) * 100.0

    rpnl_f = _to_float(entry.get("realized_pnl"))
    if rpnl_f is not None:
        proceeds = _to_float(entry.get("value")) or 0.0
        gpnl = _to_float(entry.get("gross_pnl"))
        if gpnl is not None and proceeds > 0.0:
            cost_basis = proceeds - gpnl
            if cost_basis > 0.0:
                return (rpnl_f / cost_basis) * 100.0
        shares = _to_float(entry.get("shares")) or 0.0
        if lot_avg_cost > 0.0 and shares > 0.0:
            return (rpnl_f / (lot_avg_cost * shares)) * 100.0
        fee = _to_float(entry.get("fee")) or 0.0
        if proceeds > 0.0:
            cost_basis = proceeds - fee - rpnl_f
            if cost_basis > 0.0:
                return (rpnl_f / cost_basis) * 100.0

    px = _to_float(entry.get("price"))
    if px is not None and lot_avg_cost > 0.0:
        return (px / lot_avg_cost - 1.0) * 100.0
    return None


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return None
        obj, _ = json.JSONDecoder().raw_decode(raw)
        return obj if isinstance(obj, dict) else None
    except Exception as exc:
        print(f"[WARN independent_regime_guard] 读取 {path} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def _load_portfolio_closed_trades(portfolio_path: Path) -> list[dict[str, Any]]:
    ps = _load_json_safe(portfolio_path)
    if not ps:
        return []
    out: list[dict[str, Any]] = []

    a_share = (ps.get("accounts") or {}).get("a_share") or {}
    closed_list = a_share.get("closed_trades")
    if isinstance(closed_list, list):
        for item in closed_list:
            if not isinstance(item, dict):
                continue
            sid = _infer_sid_from_entry(item)
            if sid not in INDEPENDENT_STRATEGIES:
                continue
            c6 = _norm_code6(item.get("code6") or item.get("code") or item.get("ticker"))
            exit_dt = _norm_date(item.get("exit_date") or item.get("date"))
            buy_dt = _norm_date(item.get("buy_date") or exit_dt)
            rpct = _extract_ret_pct(item)
            if c6 and exit_dt and rpct is not None:
                out.append({
                    "sid": sid,
                    "code6": c6,
                    "name": str(item.get("name") or ""),
                    "buy_date": buy_dt or exit_dt,
                    "exit_date": exit_dt,
                    "ret_pct": round(float(rpct), 4),
                    "source": "portfolio_closed_trades",
                })

    trade_log = ps.get("trade_log")
    if isinstance(trade_log, list):
        open_lots: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        for entry in trade_log:
            if not isinstance(entry, dict):
                continue
            acct = str(entry.get("account") or "").strip()
            if acct and acct != "a_share":
                continue
            act = str(entry.get("action") or "").strip().lower()
            c6 = _norm_code6(entry.get("ticker") or entry.get("code6") or entry.get("code"))
            dt = _norm_date(entry.get("date") or entry.get("timestamp"))
            if not c6 or not dt:
                continue
            if act == "buy":
                px = float(entry.get("price") or 0.0)
                sh = int(entry.get("shares") or 0)
                sid_b = _infer_sid_from_entry(entry)
                open_lots[c6].append({
                    "buy_date": dt,
                    "price": px,
                    "shares": sh,
                    "sid": sid_b,
                })
            elif act == "sell":
                rem = int(entry.get("shares") or 0)
                matched_buy_dt = ""
                matched_sid = ""
                weighted_cost = 0.0
                matched_sh = 0
                lots = open_lots.get(c6)
                while lots and rem > 0:
                    head = lots[0]
                    take = min(rem, head["shares"]) if head["shares"] > 0 else rem
                    if not matched_buy_dt:
                        matched_buy_dt = head["buy_date"]
                    if not matched_sid and head["sid"]:
                        matched_sid = head["sid"]
                    if head["price"] > 0.0 and take > 0:
                        weighted_cost += head["price"] * take
                        matched_sh += take
                    if head["shares"] > rem:
                        head["shares"] -= rem
                        rem = 0
                    else:
                        rem -= max(0, head["shares"])
                        lots.popleft()
                avg_cost = (weighted_cost / matched_sh) if matched_sh > 0 else 0.0
                sid = _infer_sid_from_entry(entry, fallback_sid=matched_sid)
                if sid not in INDEPENDENT_STRATEGIES:
                    continue
                rpct = _extract_ret_pct(entry, lot_avg_cost=avg_cost)
                buy_dt = _norm_date(entry.get("buy_date")) or matched_buy_dt or dt
                if rpct is not None:
                    out.append({
                        "sid": sid,
                        "code6": c6,
                        "name": str(entry.get("name") or ""),
                        "buy_date": buy_dt,
                        "exit_date": dt,
                        "ret_pct": round(float(rpct), 4),
                        "source": "portfolio_trade_log",
                    })
    return out


def _load_broker_strategy_metadata(
    signal_path: Path = DAILY_ORDER_SIGNAL_PATH,
    active_pos_dir: Path | None = None,
) -> dict[str, Any]:
    """Load read-only strategy attribution hints from daily_order_signal.json and s_duli*_active_pos.json."""
    by_sig: dict[tuple[str, str, str], str] = {}
    by_pos: dict[tuple[str, str], str] = {}
    by_pos_code_only: dict[str, str] = {}

    sig_obj = _load_json_safe(signal_path)
    if isinstance(sig_obj, dict):
        td = _norm_date(sig_obj.get("trade_date"))
        if td:
            buy = sig_obj.get("buy") if isinstance(sig_obj.get("buy"), dict) else {}
            pm = sig_obj.get("pick_meta") if isinstance(sig_obj.get("pick_meta"), dict) else {}
            b_raw = pm.get("strategy") or buy.get("BUY_STRATEGY")
            b_sid = normalize_sid(b_raw) if not _is_explicit_non_indep(b_raw) else ""
            if b_sid:
                bc = _norm_code6(buy.get("BUY_CODE"))
                if bc:
                    by_sig[(bc, td, "BUY")] = b_sid
                for x in (buy.get("BUY_BASKET") or []):
                    xc = _norm_code6(x)
                    if xc:
                        by_sig[(xc, td, "BUY")] = b_sid

            def _add_sig_sell(s_obj: Any, m_obj: Any) -> None:
                if not isinstance(s_obj, dict):
                    return
                m_d = m_obj if isinstance(m_obj, dict) else {}
                s_raw = m_d.get("strategy") or s_obj.get("SELL_STRATEGY")
                s_sid = normalize_sid(s_raw) if not _is_explicit_non_indep(s_raw) else ""
                if not s_sid:
                    return
                sc = _norm_code6(s_obj.get("SELL_CODE"))
                if sc:
                    by_sig.setdefault((sc, td, "SELL"), s_sid)
                for x in (s_obj.get("SELL_BASKET") or []):
                    xc = _norm_code6(x)
                    if xc:
                        by_sig.setdefault((xc, td, "SELL"), s_sid)

            _add_sig_sell(sig_obj.get("sell"), sig_obj.get("sell_meta"))
            arch = sig_obj.get("archived_morning_sell")
            if isinstance(arch, dict):
                _add_sig_sell(arch.get("sell"), arch.get("sell_meta"))

    pos_dir = Path(active_pos_dir) if active_pos_dir is not None else (SIM_DIR / "data")
    if pos_dir.exists():
        for ap_path in sorted(pos_dir.glob(ACTIVE_POS_GLOB)):
            fn = ap_path.name.lower()
            default_sid = (
                "s_duli_kayidong" if "kayidong" in fn
                else ("s_duli_4b" if "4b" in fn
                else ("s_5ban" if "5b" in fn
                else ("s_duli_20cm" if "20cm" in fn else "")))
            )
            lk = _load_json_safe(ap_path)
            if not isinstance(lk, dict):
                continue
            root_bdt = _norm_date(lk.get("buy_date") or lk.get("trade_date"))
            for hc in (lk.get("held_codes") or []):
                c6 = _norm_code6(hc)
                if c6 and default_sid:
                    if root_bdt:
                        by_pos[(c6, root_bdt)] = default_sid
                    by_pos_code_only[c6] = default_sid
            for hp in (lk.get("positions") or []):
                if not isinstance(hp, dict):
                    continue
                c6 = _norm_code6(hp.get("code6") or hp.get("code"))
                hp_sid = normalize_sid(hp.get("strategy") or hp.get("strategy_id")) or default_sid
                bdt = _norm_date(hp.get("buy_date") or root_bdt)
                if c6 and hp_sid:
                    if bdt:
                        by_pos[(c6, bdt)] = hp_sid
                    by_pos_code_only[c6] = hp_sid

    return {"by_sig": by_sig, "by_pos": by_pos, "by_pos_code_only": by_pos_code_only}


def _resolve_sid_with_meta(
    entry: dict[str, Any],
    code6: str,
    trade_date: str,
    side: str = "",
    meta_lookup: dict[str, Any] | None = None,
    fallback_sid: str = "",
) -> str:
    for fld in ("sid", "strategy_id", "strategy", "pick_strategy"):
        raw_v = entry.get(fld)
        if _is_explicit_non_indep(raw_v):
            return ""
    sid = _infer_sid_from_entry(entry, fallback_sid=fallback_sid)
    if sid:
        return sid
    if meta_lookup and code6 and trade_date:
        by_sig = meta_lookup.get("by_sig") or {}
        by_pos = meta_lookup.get("by_pos") or {}
        if side:
            cand = by_sig.get((code6, trade_date, side.upper()), "")
            if cand:
                return cand
        cand = by_pos.get((code6, trade_date), "")
        if cand:
            return cand
    return ""


def _parse_broker_deal_side(deal: dict[str, Any]) -> str:
    side_s = str(deal.get("side") or deal.get("action") or "").strip().upper()
    if side_s in ("BUY", "B"):
        return "BUY"
    if side_s in ("SELL", "S"):
        return "SELL"
    op_v = deal.get("op_type")
    if op_v is not None:
        try:
            op_i = int(op_v)
            if op_i in (48, 23):
                return "BUY"
            if op_i in (49, 24):
                return "SELL"
        except (TypeError, ValueError):
            return ""
    return ""


def extract_broker_closed_trades(
    broker_doc: dict[str, Any] | None,
    meta_lookup: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract independent-strategy closed trades from real_broker_trades_cn.json (trades + FIFO qmt_deals)."""
    if not isinstance(broker_doc, dict):
        return []
    if meta_lookup is None:
        meta_lookup = _load_broker_strategy_metadata()

    dedup_local: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    # 1) Explicit closed trades list in real_broker_trades_cn.json["trades"]
    for item in (broker_doc.get("trades") or []):
        if not isinstance(item, dict) or bool(item.get("is_smoke_test")):
            continue
        st = str(item.get("status") or "").strip().lower()
        if st and st not in ("closed", "done", "settled"):
            continue
        c6 = _norm_code6(item.get("code6") or item.get("code") or item.get("ticker"))
        exit_dt = _norm_date(item.get("exit_date") or item.get("sell_date") or item.get("date"))
        buy_dt = _norm_date(item.get("buy_date") or item.get("entry_date")) or exit_dt
        if not c6 or not exit_dt:
            continue
        sid = _resolve_sid_with_meta(item, c6, buy_dt, side="BUY", meta_lookup=meta_lookup)
        if not sid:
            sid = _resolve_sid_with_meta(item, c6, exit_dt, side="SELL", meta_lookup=meta_lookup)
        if sid not in INDEPENDENT_STRATEGIES:
            continue
        rpct = _extract_ret_pct(item)
        if rpct is None:
            continue
        rec = {
            "sid": sid,
            "code6": c6,
            "name": str(item.get("name") or ""),
            "buy_date": buy_dt,
            "exit_date": exit_dt,
            "ret_pct": round(float(rpct), 4),
            "source": "real_broker_trades",
        }
        dedup_local[(sid, c6, buy_dt, exit_dt)] = rec

    # 2) FIFO round-trips paired from qmt_deals (skipping smoke tests & cross-day duplicate execution fills)
    raw_deals = broker_doc.get("qmt_deals")
    if isinstance(raw_deals, list) and raw_deals:
        cleaned_deals: list[dict[str, Any]] = []
        for idx, d in enumerate(raw_deals):
            if not isinstance(d, dict) or bool(d.get("is_smoke_test")):
                continue
            c6 = _norm_code6(d.get("code6") or d.get("code") or d.get("ticker"))
            td = _norm_date(d.get("trade_date") or d.get("date"))
            side = _parse_broker_deal_side(d)
            vol = int(_to_float(d.get("traded_vol") or d.get("shares") or d.get("volume")) or 0)
            px = _to_float(d.get("traded_px") or d.get("price")) or 0.0
            amt = _to_float(d.get("traded_amt") or d.get("amount")) or 0.0
            if px <= 0.0 and amt > 0.0 and vol > 0:
                px = amt / vol
            if amt <= 0.0 and px > 0.0 and vol > 0:
                amt = px * vol
            if not c6 or not td or side not in ("BUY", "SELL") or vol <= 0 or px <= 0.0:
                continue
            tm_digits = "".join(ch for ch in str(d.get("trade_time") or "") if ch.isdigit())
            tm6 = tm_digits.zfill(6)[:6] if tm_digits else "000000"
            oid = str(d.get("order_id") or "").strip()
            tid = str(d.get("trade_id") or "").strip()
            dkey = str(d.get("dedup_key") or "").strip()
            cleaned_deals.append({
                "raw": d,
                "c6": c6,
                "td": td,
                "tm6": tm6,
                "side": side,
                "vol": vol,
                "px": px,
                "amt": amt,
                "oid": oid,
                "tid": tid,
                "dkey": dkey,
                "idx": idx,
            })

        cleaned_deals.sort(
            key=lambda x: (x["td"], x["tm6"], 0 if x["side"] == "BUY" else 1, x["oid"], x["tid"], x["idx"])
        )

        unique_deals: list[dict[str, Any]] = []
        seen_fill_keys: set[tuple[str, ...]] = set()
        for cd in cleaned_deals:
            if cd["tid"]:
                fk = ("tid", cd["c6"], cd["side"], cd["oid"], cd["tid"])
            elif cd["dkey"]:
                fk = ("dkey", cd["c6"], cd["side"], cd["dkey"])
            else:
                fk = ("idx", str(cd["idx"]))
            if fk in seen_fill_keys:
                continue
            seen_fill_keys.add(fk)
            unique_deals.append(cd)

        open_lots: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        agg_roundtrips: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for cd in unique_deals:
            d = cd["raw"]
            c6, td, side = cd["c6"], cd["td"], cd["side"]
            vol, px, amt = cd["vol"], cd["px"], cd["amt"]
            unit_cost = amt / vol if vol > 0 else px
            if side == "BUY":
                sid_b = _resolve_sid_with_meta(d, c6, td, side="BUY", meta_lookup=meta_lookup)
                open_lots[c6].append({
                    "buy_date": td,
                    "unit_cost": unit_cost,
                    "shares": vol,
                    "sid": sid_b,
                    "name": str(d.get("name") or ""),
                })
            else:
                sell_explicit_non_indep = any(
                    _is_explicit_non_indep(d.get(fld)) for fld in ("sid", "strategy_id", "strategy", "pick_strategy")
                )
                sid_s = "" if sell_explicit_non_indep else _resolve_sid_with_meta(
                    d, c6, td, side="SELL", meta_lookup=meta_lookup
                )
                rem = vol
                lots = open_lots.get(c6)
                while lots and rem > 0:
                    head = lots[0]
                    take = min(rem, head["shares"])
                    if take <= 0:
                        lots.popleft()
                        continue
                    chunk_sid = "" if sell_explicit_non_indep else (sid_s or head["sid"])
                    if chunk_sid in INDEPENDENT_STRATEGIES:
                        rt_key = (chunk_sid, c6, head["buy_date"], td)
                        rt = agg_roundtrips.get(rt_key)
                        if rt is None:
                            rt = {
                                "cost": 0.0,
                                "proceeds": 0.0,
                                "shares": 0,
                                "name": str(d.get("name") or head.get("name") or ""),
                            }
                            agg_roundtrips[rt_key] = rt
                        rt["cost"] += head["unit_cost"] * take
                        rt["proceeds"] += unit_cost * take
                        rt["shares"] += take
                        if not rt["name"] and (d.get("name") or head.get("name")):
                            rt["name"] = str(d.get("name") or head.get("name") or "")
                    if head["shares"] > take:
                        head["shares"] -= take
                        rem -= take
                    else:
                        rem -= head["shares"]
                        lots.popleft()

        for (sid, c6, buy_dt, exit_dt), rt in agg_roundtrips.items():
            if rt["cost"] <= 0.0 or rt["shares"] <= 0:
                continue
            rpct = (rt["proceeds"] / rt["cost"] - 1.0) * 100.0
            key = (sid, c6, buy_dt, exit_dt)
            prev = dedup_local.get(key)
            if prev is None:
                dedup_local[key] = {
                    "sid": sid,
                    "code6": c6,
                    "name": rt["name"],
                    "buy_date": buy_dt,
                    "exit_date": exit_dt,
                    "ret_pct": round(float(rpct), 4),
                    "source": "real_broker_qmt_deals",
                }
            elif not prev["name"] and rt["name"]:
                prev["name"] = rt["name"]

    return list(dedup_local.values())


def _load_broker_closed_trades(
    broker_trades_path: Path = REAL_BROKER_TRADES_PATH,
    signal_path: Path = DAILY_ORDER_SIGNAL_PATH,
    active_pos_dir: Path | None = None,
) -> list[dict[str, Any]]:
    doc = _load_json_safe(Path(broker_trades_path))
    if not doc:
        return []
    meta_lookup = _load_broker_strategy_metadata(signal_path=signal_path, active_pos_dir=active_pos_dir)
    return extract_broker_closed_trades(doc, meta_lookup=meta_lookup)


def _load_ledger_trades(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        lines = ledger_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as exc:
        print(f"[WARN independent_regime_guard] 读取台账 {ledger_path} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []

    for idx, ln in enumerate(lines, 1):
        txt = ln.strip()
        if not txt:
            continue
        try:
            item = json.loads(txt)
        except Exception as exc:
            print(f"[WARN independent_regime_guard] {ledger_path}:{idx} JSON解析失败: {type(exc).__name__}", file=sys.stderr)
            continue
        if not isinstance(item, dict):
            continue
        sid = _infer_sid_from_entry(item)
        if sid not in INDEPENDENT_STRATEGIES:
            continue
        c6 = _norm_code6(item.get("code6") or item.get("code") or item.get("ticker"))
        exit_dt = _norm_date(item.get("exit_date") or item.get("date"))
        buy_dt = _norm_date(item.get("buy_date")) or exit_dt
        rpct = _extract_ret_pct(item)
        if c6 and exit_dt and rpct is not None:
            out.append({
                "sid": sid,
                "code6": c6,
                "name": str(item.get("name") or ""),
                "buy_date": buy_dt,
                "exit_date": exit_dt,
                "ret_pct": round(float(rpct), 4),
                "source": "independent_ledger",
            })
    return out


def is_strategy_manually_paused(
    sid: str,
    pause_path: Path | None = None,
) -> tuple[bool, str]:
    """Read-only check of independent_strategy_pause.json. Never auto-pauses or mutates files."""
    eff_pause = Path(pause_path) if pause_path is not None else PAUSE_PATH
    canon = normalize_sid(sid)
    if not canon:
        return False, ""
    if not eff_pause.exists():
        return False, ""
    obj = _load_json_safe(eff_pause)
    if not obj:
        return False, ""
    for raw_k, val in obj.items():
        if normalize_sid(raw_k) != canon:
            continue
        if isinstance(val, dict):
            if bool(val.get("paused")):
                return True, str(val.get("reason") or "人工暂停")
            return False, ""
        if isinstance(val, bool):
            return (True, "人工暂停") if val else (False, "")
    return False, ""


def record_closed_trade(
    sid: str,
    code6: str,
    buy_date: str,
    exit_date: str,
    ret_pct: float,
    name: str = "",
    note: str = "",
    ledger_path: Path | None = None,
    deduplicate: bool = False,
) -> dict[str, Any]:
    """Append a single closed trade record to independent_strategy_trade_ledger.jsonl."""
    eff_ledger = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    canon = normalize_sid(sid)
    if canon not in INDEPENDENT_STRATEGIES:
        raise ValueError(f"Unknown independent strategy id: {sid!r}")
    c6 = _norm_code6(code6)
    if not c6:
        raise ValueError(f"Invalid code6: {code6!r}")
    bdt = _norm_date(buy_date)
    edt = _norm_date(exit_date)
    if not bdt or not edt:
        raise ValueError(f"Invalid buy_date={buy_date!r} or exit_date={exit_date!r}")
    rec = {
        "sid": canon,
        "strategy_cn": INDEPENDENT_STRATEGIES[canon],
        "code6": c6,
        "name": str(name or ""),
        "buy_date": bdt,
        "exit_date": edt,
        "ret_pct": round(float(ret_pct), 4),
        "note": str(note or ""),
        "recorded_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if deduplicate and eff_ledger.exists():
        for existing in _load_ledger_trades(eff_ledger):
            if (existing["sid"], existing["code6"], existing["buy_date"], existing["exit_date"]) == (canon, c6, bdt, edt):
                return existing
    eff_ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(eff_ledger, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def evaluate_independent_regime_guard(
    asof_date: str | None = None,
    portfolio_path: Path | None = None,
    ledger_path: Path | None = None,
    pause_path: Path | None = None,
    broker_trades_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate trailing big-loss regime-shift streaks across all 4 independent strategies."""
    eff_portfolio = Path(portfolio_path) if portfolio_path is not None else PORTFOLIO_STATE_PATH
    eff_ledger = Path(ledger_path) if ledger_path is not None else LEDGER_PATH
    eff_pause = Path(pause_path) if pause_path is not None else PAUSE_PATH
    eff_broker = Path(broker_trades_path) if broker_trades_path is not None else REAL_BROKER_TRADES_PATH

    asof_str = _norm_date(asof_date) if asof_date else ""
    if asof_date and not asof_str:
        raise ValueError(f"Invalid asof_date: {asof_date!r}")

    pf_trades = _load_portfolio_closed_trades(eff_portfolio)
    br_trades = _load_broker_closed_trades(eff_broker)
    lg_trades = _load_ledger_trades(eff_ledger)

    source_rank = {
        "portfolio_trade_log": 1,
        "portfolio_closed_trades": 2,
        "real_broker_qmt_deals": 3,
        "real_broker_trades": 4,
        "independent_ledger": 5,
    }
    dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for tr in pf_trades + br_trades + lg_trades:
        if asof_str and tr["exit_date"] > asof_str:
            continue
        key = (tr["sid"], tr["code6"], tr["buy_date"], tr["exit_date"])
        prev = dedup.get(key)
        if prev is None or source_rank.get(tr["source"], 0) >= source_rank.get(prev["source"], 0):
            if prev and not tr["name"] and prev["name"]:
                tr = {**tr, "name": prev["name"]}
            dedup[key] = tr
        elif prev and not prev["name"] and tr["name"]:
            prev["name"] = tr["name"]

    by_sid: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATEGY_ORDER}
    for tr in dedup.values():
        if tr["sid"] in by_sid:
            by_sid[tr["sid"]].append(tr)

    strategies_out: dict[str, dict[str, Any]] = {}
    red_sids: list[str] = []
    amber_sids: list[str] = []
    warnings: list[str] = []
    worst_rank = 0

    for sid in STRATEGY_ORDER:
        trades = sorted(by_sid[sid], key=lambda x: (x["exit_date"], x["buy_date"], x["code6"]))
        consec_big = 0
        for tr in reversed(trades):
            if float(tr["ret_pct"]) <= BIG_LOSS_PCT + 1e-9:
                consec_big += 1
            else:
                break

        consec_any = 0
        for tr in reversed(trades):
            if float(tr["ret_pct"]) < 0.0:
                consec_any += 1
            else:
                break

        if consec_big >= 2:
            status = "RED_REGIME_SHIFT"
            if consec_big == 2:
                warn_msg = "连续2笔大亏(<=-5%)，市场生态可能出现异变，请先查明原因再决定是否停做"
            else:
                warn_msg = f"连续{consec_big}笔大亏(<=-5%)，市场生态可能出现异变，请先查明原因再决定是否停做"
            red_sids.append(sid)
            warnings.append(f"[{INDEPENDENT_STRATEGIES[sid]}] {warn_msg}")
        elif consec_big == 1:
            status = "AMBER_1_BIG_LOSS"
            warn_msg = "最近1笔大亏(<=-5%)，再出现1笔大亏即触发市场异变红灯"
            amber_sids.append(sid)
            warnings.append(f"[{INDEPENDENT_STRATEGIES[sid]}] {warn_msg}")
        else:
            status = "GREEN"
            warn_msg = ""

        worst_rank = max(worst_rank, _STATUS_RANK[status])
        paused, pause_reason = is_strategy_manually_paused(sid, pause_path=eff_pause)
        strategies_out[sid] = {
            "sid": sid,
            "name_cn": INDEPENDENT_STRATEGIES[sid],
            "status": status,
            "warning": warn_msg,
            "n_trades": len(trades),
            "consec_big_losses": consec_big,
            "consec_losses": consec_any,
            "manually_paused": paused,
            "pause_reason": pause_reason,
            "recent_trades": trades[-5:],
            "last_trade": trades[-1] if trades else None,
        }

    overall = "RED_REGIME_SHIFT" if worst_rank == 2 else ("AMBER_1_BIG_LOSS" if worst_rank == 1 else "GREEN")
    return {
        "schema": "independent_regime_guard_v1",
        "asof_date": asof_str or datetime.date.today().isoformat(),
        "big_loss_pct": BIG_LOSS_PCT,
        "overall_status": overall,
        "has_red_alert": bool(red_sids),
        "has_amber_alert": bool(amber_sids),
        "red_strategies": red_sids,
        "amber_strategies": amber_sids,
        "strategies": strategies_out,
        "warnings": warnings,
        "sources": {
            "portfolio_exists": eff_portfolio.exists(),
            "broker_trades_exists": eff_broker.exists(),
            "ledger_exists": eff_ledger.exists(),
            "pause_exists": eff_pause.exists(),
        },
    }


def format_guard_short_line(res: dict[str, Any]) -> str:
    strats = res.get("strategies") or {}
    reds = res.get("red_strategies") or []
    ambers = res.get("amber_strategies") or []
    if reds:
        parts = []
        for s in reds:
            st = strats.get(s) or {}
            parts.append(f"{st.get('name_cn', s)}(连大亏{st.get('consec_big_losses', 2)}笔:{st.get('warning', '')})")
        return "[独立策略红灯] " + " | ".join(parts)
    if ambers:
        parts = [f"{(strats.get(s) or {}).get('name_cn', s)}(1笔大亏<=-5%)" for s in ambers]
        return "[独立策略黄灯] " + " | ".join(parts)
    return "[独立策略风控] 4条独立策略均GREEN(零连续大亏)"


def format_guard_cli(res: dict[str, Any]) -> str:
    lines = [
        f"=== 独立策略市场异变监控 [{res.get('overall_status', 'GREEN')}] (asof={res.get('asof_date')}, 大亏线<={res.get('big_loss_pct', BIG_LOSS_PCT):.1f}%) ===",
    ]
    strats = res.get("strategies") or {}
    for sid in STRATEGY_ORDER:
        st = strats.get(sid) or {}
        pause_tag = f" | [人工暂停: {st.get('pause_reason')}]" if st.get("manually_paused") else ""
        last_t = st.get("last_trade")
        last_s = (
            f" | 最近={last_t['exit_date']} {last_t['code6']}{last_t.get('name', '')}({last_t['ret_pct']:+.2f}%)"
            if last_t else " | 最近=暂无已平仓记录"
        )
        warn_s = f" -> {st['warning']}" if st.get("warning") else ""
        lines.append(
            f"  * {st.get('name_cn', sid)}({sid}): {st.get('status', 'GREEN')} | "
            f"总{st.get('n_trades', 0)}笔 连大亏={st.get('consec_big_losses', 0)} 连亏={st.get('consec_losses', 0)}"
            f"{pause_tag}{last_s}{warn_s}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent strategy consecutive big-loss regime guard")
    ap.add_argument("--asof", type=str, default="", help="Cutoff exit_date YYYY-MM-DD")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()
    res = evaluate_independent_regime_guard(asof_date=args.asof or None)
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else format_guard_cli(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

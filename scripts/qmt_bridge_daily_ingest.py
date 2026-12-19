#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
qmt_bridge_daily_ingest.py — Mac 侧 QMT 桥接真相流消费与盘后高频归档入库引擎
================================================================================
职责（严格只读消费 QMT 桥接输出，零策略修改、零下单能力、严禁 yfinance）：
  1. --sync-account:
     - 以 json.JSONDecoder().raw_decode() 容错解析 qmt_bridge/live_account_snapshot.json
       （彻底免疫 Windows RDP \\tsclient\\ "wb" 覆写可能残留的尾字节）。
     - 幂等同步可用资金、持仓、委托、成交到 sim-portfolio/data/real_account_18890995_ssot.json
       （严格保留 smoke_test_lot 与主策略仓位的分仓隔离结构）。
     - 按 order_id + trade_date 去重追加实盘成交记录到 sim-portfolio/data/real_broker_trades_cn.json。
  2. --archive-qmt:
     - 扫描 sim-portfolio/qmt/qmt_bridge/daily_dump/ 中带 YYYYMMDD_done.flag 的完整日包。
     - 校验行数与列结构后，增量去重合并写入永久 Parquet 库：
       * sim-portfolio/data/qmt_daily_1m_archive.parquet
       * sim-portfolio/data/qmt_daily_3s_ticks_archive.parquet
     - 写入后强制回读核验（ParquetFile 读回行数校验），验真通过才清理已入库的 staging 文件。
  3. --all: 依次执行 --sync-account 与 --archive-qmt。
"""
import argparse
from datetime import datetime
import fcntl
import importlib.util
import json
import time
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from cn_trading_calendar import is_cn_trading_day  # noqa: E402

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
BRIDGE_DIR = SIM / "qmt" / "qmt_bridge"
DAILY_DUMP_DIR = BRIDGE_DIR / "daily_dump"

SNAPSHOT_PATH = BRIDGE_DIR / "live_account_snapshot.json"
HEARTBEAT_PATH = BRIDGE_DIR / "observer_heartbeat.txt"
SSOT_PATH = DATA_DIR / "real_account_18890995_ssot.json"
TRADES_PATH = DATA_DIR / "real_broker_trades_cn.json"

M1_ARCHIVE_PARQ = DATA_DIR / "qmt_daily_1m_archive.parquet"
TICK_ARCHIVE_PARQ = DATA_DIR / "qmt_daily_3s_ticks_archive.parquet"
LOCK_PATH = DATA_DIR / ".locks" / "qmt_bridge_daily_ingest.lock"
FS_ALERT_SH = Path.home() / ".claude" / "session-remote" / "fs-alert.sh"

M1_COLS = [
    "code", "trade_date", "time", "open", "high", "low", "close",
    "volume", "amount", "c6", "dt", "hhmmss", "hhmm",
]
TICK_COLS = [
    "code", "trade_date", "time", "last", "open", "high", "low", "volume", "amount",
    "ask1", "ask2", "ask3", "ask4", "ask5",
    "bid1", "bid2", "bid3", "bid4", "bid5",
    "askv1", "askv2", "askv3", "askv4", "askv5",
    "bidv1", "bidv2", "bidv3", "bidv4", "bidv5",
    "c6", "dt", "hhmmss_ms",
]


def _now_cst() -> datetime:
    return datetime.now(TZ_CST)


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def load_json_tolerant(path: Path) -> dict | None:
    """使用 JSONDecoder.raw_decode() 读取 JSON，容忍 RDP \\tsclient\\ wb 覆写残留尾字节。"""
    if not path.exists():
        return None
    raw = path.read_bytes().decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
    if not raw:
        return None
    obj, _ = json.JSONDecoder().raw_decode(raw)
    return obj if isinstance(obj, dict) else None


def _norm_side(op_type: int) -> str:
    if op_type in (48, 23):
        return "BUY"
    if op_type in (49, 24):
        return "SELL"
    return f"OP_{op_type}"


def _norm_trade_date(raw_date: str) -> str:
    s = str(raw_date or "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _is_smoke_lot_position(pos: dict, smoke_lot: dict | None) -> bool:
    if not isinstance(smoke_lot, dict) or not smoke_lot.get("code"):
        return False
    p_code = str(pos.get("code") or "").strip().upper()
    s_code = str(smoke_lot.get("code") or "").strip().upper()
    p_vol = int(pos.get("volume") or 0)
    s_vol = int(smoke_lot.get("shares") or 0)
    p_mv = float(pos.get("market_value") or 0.0)
    return (p_code == s_code) and (p_vol == s_vol) and (p_mv < 2500.0)


def _match_order_id_for_deal(deal: dict, orders: list[dict]) -> str:
    direct = str(deal.get("order_id") or "").strip()
    if direct:
        return direct
    d_code = str(deal.get("code") or "").strip().upper()
    raw_d_op = deal.get("op_type")
    d_op = int(raw_d_op) if raw_d_op is not None else -1
    d_vol = int(deal.get("traded_vol") or 0)
    d_tm = str(deal.get("trade_time") or "").strip()
    d_rmk = str(deal.get("remark") or "").strip()
    # 优先精确匹配 (code, op_type, insert_time==trade_time, vol==traded_vol)
    for o in orders:
        raw_o_op = o.get("op_type")
        if (
            str(o.get("code") or "").strip().upper() == d_code
            and (int(raw_o_op) if raw_o_op is not None else -1) == d_op
            and str(o.get("insert_time") or "").strip() == d_tm
            and int(o.get("traded_vol") or 0) == d_vol
            and str(o.get("order_id") or "").strip()
        ):
            return str(o["order_id"]).strip()
    # 次选匹配 (code, op_type, remark, traded_vol)
    for o in orders:
        raw_o_op = o.get("op_type")
        if (
            str(o.get("code") or "").strip().upper() == d_code
            and (int(raw_o_op) if raw_o_op is not None else -1) == d_op
            and str(o.get("remark") or "").strip() == d_rmk
            and int(o.get("traded_vol") or 0) == d_vol
            and str(o.get("order_id") or "").strip()
        ):
            return str(o["order_id"]).strip()
    return f"SYNTH_{d_code}_{d_tm}_{d_op}_{d_vol}"



def _load_s4_signal_attribution(trade_date: str) -> dict[str, Any]:
    """读取当日 daily_order_signal.json，提取 S4.2 买卖策略与让位清仓归因映射（只读兜底）。"""
    out: dict[str, Any] = {"display_version": "", "buy_map": {}, "sell_map": {}}
    sig_path = BRIDGE_DIR / "daily_order_signal.json"
    if not sig_path.exists():
        return out
    try:
        sig = load_json_tolerant(sig_path)
    except Exception as exc:
        print(f"[WARN qmt_ingest] 读取 {sig_path} 归因失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return out
    if not isinstance(sig, dict):
        return out
    if trade_date and str(sig.get("trade_date") or "").strip() != trade_date:
        return out
    out["display_version"] = str(sig.get("display_version") or sig.get("system_version") or "").strip()
    raw_buy = sig.get("buy")
    buy: dict[str, Any] = raw_buy if isinstance(raw_buy, dict) else {}
    raw_pm = sig.get("pick_meta")
    pick_meta: dict[str, Any] = raw_pm if isinstance(raw_pm, dict) else {}
    raw_sell = sig.get("sell")
    sell: dict[str, Any] = raw_sell if isinstance(raw_sell, dict) else {}
    raw_sm = sig.get("sell_meta")
    sell_meta: dict[str, Any] = raw_sm if isinstance(raw_sm, dict) else {}
    pm_strat = str(pick_meta.get("strategy") or "").strip()
    wire_b_strat = str(buy.get("BUY_STRATEGY") or "").strip()
    b_strat = pm_strat if (pm_strat and (not wire_b_strat or wire_b_strat in ("s_5ban", "s_20cm") or pm_strat in ("s_abn12", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"))) else wire_b_strat
    b_code = str(buy.get("BUY_CODE") or "").strip().upper()
    if b_code and b_strat:
        out["buy_map"][b_code] = {"strategy": b_strat, "display_version": out["display_version"]}
    for bc in (buy.get("BUY_BASKET") or []):
        bcu = str(bc or "").strip().upper()
        if bcu and b_strat:
            out["buy_map"][bcu] = {"strategy": b_strat, "display_version": out["display_version"]}

    def _add_sell_entries(s_obj: dict, m_obj: dict) -> None:
        if not isinstance(s_obj, dict):
            return
        m_dict = m_obj if isinstance(m_obj, dict) else {}
        wire_s_strat = str(s_obj.get("SELL_STRATEGY") or "").strip()
        meta_s_strat = str(m_dict.get("strategy") or "").strip()
        if meta_s_strat and (not wire_s_strat or wire_s_strat in ("s_5ban", "s_20cm") or meta_s_strat in ("s_abn12", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")):
            s_strat = meta_s_strat
        else:
            s_strat = wire_s_strat or meta_s_strat or str(s_obj.get("SELL_BASKET_MODE") or "").strip()
        if not s_strat:
            return
        is_yield = bool(float(s_obj.get("SELL_0925_CUT_BELOW") or 0.0) >= 9000.0 or m_dict.get("yield_price_tier"))
        entry = {
            "strategy": s_strat,
            "display_version": out["display_version"],
            "is_yield_clear": is_yield,
            "yield_price_tier": str(m_dict.get("yield_price_tier") or ""),
        }
        s_code = str(s_obj.get("SELL_CODE") or "").strip().upper()
        if s_code:
            out["sell_map"].setdefault(s_code, dict(entry))
        for sc in (s_obj.get("SELL_BASKET") or []):
            scu = str(sc or "").strip().upper()
            if scu:
                out["sell_map"].setdefault(scu, dict(entry))

    _add_sell_entries(sell, sell_meta)
    arch = sig.get("archived_morning_sell")
    if isinstance(arch, dict):
        _add_sell_entries(arch.get("sell") or {}, arch.get("sell_meta") or {})
    return out


def sync_account_and_trades(dry_run: bool = False) -> dict:
    """将 live_account_snapshot.json 幂等同步至 SSOT 与实盘成交流水。"""
    now_iso = _now_cst().strftime("%Y-%m-%dT%H:%M:%S+08:00")
    res = {
        "action": "sync_account",
        "ok": False,
        "dry_run": bool(dry_run),
        "snapshot_exists": SNAPSHOT_PATH.exists(),
        "broker_online": False,
        "snapshot_updated_at": "",
        "ssot_updated": False,
        "ssot_timestamp_updated": False,
        "new_deals_added": 0,
        "total_qmt_deals": 0,
        "error": "",
    }
    try:
        snap = load_json_tolerant(SNAPSHOT_PATH)
    except Exception as e:
        res["error"] = f"parse_snapshot_failed: {e}"
        return res

    if snap is None:
        res["error"] = "snapshot_missing_or_empty"
        return res

    broker_online = bool(snap.get("broker_online", False))
    snap_updated_at = str(snap.get("updated_at") or "").strip()
    snap_date = _norm_trade_date(str(snap.get("date") or ""))
    acct = snap.get("account") or {}
    positions = snap.get("positions") or []
    orders = snap.get("orders") or []
    deals = snap.get("deals") or []

    res["broker_online"] = broker_online
    res["snapshot_updated_at"] = snap_updated_at

    # 1. 更新 real_account_18890995_ssot.json（严格保留 smoke_test_lot 隔离结构）
    ssot_existed = SSOT_PATH.exists()
    ssot: dict[str, Any]
    if ssot_existed:
        with open(SSOT_PATH, "r", encoding="utf-8") as f:
            ssot = json.load(f)
    else:
        ssot = {
            "schema_version": "real_account_18890995_ssot_v1",
            "account_id": str(snap.get("account_id") or "18890995"),
            "broker": "中金财富普通股票账户",
            "maintained_by": "astock3",
            "status": "CASH",
            "cash_pct": 100.0,
            "position": None,
            "history": [],
        }

    def _norm_ssot_cmp(doc: dict) -> str:
        c = json.loads(json.dumps(doc, ensure_ascii=False))
        c.pop("updated_at", None)
        if isinstance(c.get("qmt_live_sync"), dict):
            c["qmt_live_sync"].pop("synced_at", None)
        return json.dumps(c, ensure_ascii=False, sort_keys=True)

    ssot_before_sig = _norm_ssot_cmp(ssot) if ssot_existed else ""

    smoke_lot = ssot.get("smoke_test_lot")
    strategy_positions = []
    matched_smoke = None
    for p in positions:
        if _is_smoke_lot_position(p, smoke_lot):
            matched_smoke = p
        else:
            strategy_positions.append(p)

    if isinstance(smoke_lot, dict) and smoke_lot.get("code"):
        if matched_smoke is not None:
            smoke_lot["live_volume"] = int(matched_smoke.get("volume") or 0)
            smoke_lot["live_can_use"] = int(matched_smoke.get("can_use") or 0)
            smoke_lot["live_market_value"] = float(matched_smoke.get("market_value") or 0.0)
            smoke_lot["live_float_profit"] = float(matched_smoke.get("float_profit") or 0.0)
            smoke_lot["live_open_price"] = float(matched_smoke.get("open_price") or 0.0)
            smoke_lot["closed"] = False
        elif broker_online:
            smoke_lot["live_volume"] = 0
            smoke_lot["live_can_use"] = 0
            smoke_lot["live_market_value"] = 0.0
            smoke_lot["closed"] = True

    avail = float(acct.get("available") or 0.0)
    balance = float(acct.get("balance") or 0.0)
    frozen_cash = float(acct.get("frozen_cash") or 0.0)
    mkt_val = float(acct.get("market_value") or 0.0)

    if broker_online:
        if strategy_positions:
            ssot["status"] = "HOLD"
            strat_mv = sum(float(p.get("market_value") or 0.0) for p in strategy_positions)
            eff_bal = avail + frozen_cash + strat_mv
            ssot["cash_pct"] = round((avail / eff_bal) * 100.0, 2) if eff_bal > 0 else 0.0
            p0 = strategy_positions[0]
            ssot["position"] = {
                "code": p0.get("code", ""),
                "name": p0.get("name", ""),
                "volume": int(p0.get("volume") or 0),
                "can_use": int(p0.get("can_use") or 0),
                "open_price": float(p0.get("open_price") or 0.0),
                "market_value": float(p0.get("market_value") or 0.0),
                "float_profit": float(p0.get("float_profit") or 0.0),
                "source": "qmt_live_observer",
            }
            if len(strategy_positions) > 1:
                ssot["positions_all"] = strategy_positions
            else:
                ssot.pop("positions_all", None)
        else:
            ssot["status"] = "CASH"
            ssot["cash_pct"] = 100.0
            ssot["position"] = None
            ssot.pop("positions_all", None)

    raw_prev_sync = ssot.get("qmt_live_sync")
    prev_sync: dict[str, Any] = raw_prev_sync if isinstance(raw_prev_sync, dict) else {}
    prev_snap_ts = str(prev_sync.get("snapshot_updated_at") or "").strip()
    snap_stale_older = bool(prev_snap_ts and snap_updated_at and snap_updated_at < prev_snap_ts)
    snap_advanced = bool(snap_updated_at and snap_updated_at > prev_snap_ts)
    should_bump_ts = bool(snap_advanced or not ssot.get("updated_at"))
    prev_synced_at = str(prev_sync.get("synced_at") or "").strip()
    qmt_live_sync: dict[str, Any] = {
        "synced_at": now_iso if should_bump_ts else (prev_synced_at or now_iso),
        "schema": str(snap.get("schema") or "qmt_live_observer_v1"),
        "snapshot_updated_at": snap_updated_at,
        "snapshot_date": snap_date,
        "broker_online": broker_online,
        "available": avail,
        "balance": balance,
        "frozen_cash": frozen_cash,
        "market_value": mkt_val,
        "positions_total": len(positions),
        "strategy_positions_count": len(strategy_positions),
        "orders_count": len(orders),
        "deals_count": len(deals),
        "orders": orders,
        "deals": deals,
    }
    ssot["qmt_live_sync"] = qmt_live_sync
    content_changed = (not ssot_existed) or (_norm_ssot_cmp(ssot) != ssot_before_sig)
    need_write_ssot = (not snap_stale_older) and bool(snap_advanced or content_changed)
    if snap_stale_older:
        res["stale_snapshot_skipped"] = True
    if should_bump_ts:
        ssot["updated_at"] = now_iso
    if need_write_ssot and not dry_run:
        qmt_live_sync["synced_at"] = now_iso
        _atomic_write_json(SSOT_PATH, ssot)
        res["ssot_updated"] = True
        res["ssot_timestamp_updated"] = should_bump_ts
    else:
        res["ssot_updated"] = False
        res["ssot_timestamp_updated"] = False
        if dry_run:
            res["would_update_ssot"] = need_write_ssot
            res["would_bump_timestamp"] = should_bump_ts

    # 2. 按 order_id + trade_date 去重追加成交记录到 real_broker_trades_cn.json
    trades_existed = TRADES_PATH.exists()
    if trades_existed:
        with open(TRADES_PATH, "r", encoding="utf-8") as f:
            trades_doc = json.load(f)
    else:
        trades_doc = {
            "account": "中金财富实盘 ****0995",
            "as_of_date": snap_date,
            "trades": [],
        }
    prev_trades_as_of = str(trades_doc.get("as_of_date") or "")
    prev_deals_sig = json.dumps(trades_doc.get("qmt_deals") or [], ensure_ascii=False, sort_keys=True) if trades_existed else ""

    qmt_deals = trades_doc.get("qmt_deals")
    if not isinstance(qmt_deals, list):
        qmt_deals = []

    existing_keys = set()
    for item in qmt_deals:
        if isinstance(item, dict):
            k = item.get("dedup_key")
            if k:
                existing_keys.add(str(k))
            else:
                oid = str(item.get("order_id") or "").strip()
                td = str(item.get("trade_date") or "").strip()
                if oid and td:
                    existing_keys.add(f"{oid}|{td}")

    smoke_code = str(smoke_lot.get("code") or "").strip().upper() if isinstance(smoke_lot, dict) else ""
    smoke_shares = int(smoke_lot.get("shares") or 0) if isinstance(smoke_lot, dict) else 0
    smoke_dt = str(smoke_lot.get("bought_at") or "")[:10] if isinstance(smoke_lot, dict) else ""

    sig_attr = _load_s4_signal_attribution(snap_date)
    added = 0
    for d in deals:
        if not isinstance(d, dict):
            continue
        oid = _match_order_id_for_deal(d, orders)
        td = _norm_trade_date(str(d.get("trade_date") or snap_date))
        tid = str(d.get("trade_id") or "").strip()
        dedup_key = f"{oid}|{td}|{tid}" if tid else f"{oid}|{td}"
        base_key = f"{oid}|{td}"
        if (dedup_key in existing_keys) or (not tid and base_key in existing_keys):
            continue
        # 若此前 v1 写入过无 trade_id 的同笔成交，v2 补齐 trade_id 时原地升级而不重复追加
        upgraded = False
        if tid and base_key in existing_keys:
            for prev in qmt_deals:
                if (
                    isinstance(prev, dict)
                    and str(prev.get("order_id") or "") == oid
                    and str(prev.get("trade_date") or "") == td
                    and not str(prev.get("trade_id") or "")
                    and int(prev.get("traded_vol") or 0) == int(d.get("traded_vol") or 0)
                ):
                    prev["trade_id"] = tid
                    prev["dedup_key"] = dedup_key
                    existing_keys.add(dedup_key)
                    upgraded = True
                    break
        if upgraded:
            continue
        code_u = str(d.get("code") or "").strip().upper()
        vol_i = int(d.get("traded_vol") or 0)
        amt_f = float(d.get("traded_amt") or 0.0)
        op_i = int(d.get("op_type") if d.get("op_type") is not None else -1)
        is_smoke = bool(
            smoke_code and code_u == smoke_code and vol_i == smoke_shares and amt_f < 2500.0
            and (not smoke_dt or td == smoke_dt)
        )
        rec = {
            "dedup_key": dedup_key,
            "order_id": oid,
            "trade_id": tid,
            "trade_date": td,
            "trade_time": str(d.get("trade_time") or "").strip(),
            "code": code_u,
            "op_type": op_i,
            "side": _norm_side(op_i),
            "traded_px": float(d.get("traded_px") or 0.0),
            "traded_vol": vol_i,
            "traded_amt": amt_f,
            "remark": str(d.get("remark") or "").strip(),
            "is_smoke_test": is_smoke,
            "ingested_at": now_iso,
        }
        side_s = rec["side"]
        attr_info = (sig_attr["buy_map"].get(code_u) if side_s == "BUY" else sig_attr["sell_map"].get(code_u)) if td == snap_date else None
        if attr_info:
            rec["strategy"] = attr_info.get("strategy", "")
            rec["display_version"] = attr_info.get("display_version", "")
            if side_s == "SELL" and attr_info.get("is_yield_clear"):
                rec["is_yield_clear"] = True
                if attr_info.get("yield_price_tier"):
                    rec["yield_price_tier"] = attr_info["yield_price_tier"]
        qmt_deals.append(rec)
        existing_keys.add(dedup_key)
        if not tid:
            existing_keys.add(base_key)
        added += 1

    qmt_deals.sort(key=lambda x: (str(x.get("trade_date", "")), str(x.get("trade_time", "")), str(x.get("order_id", ""))))
    trades_doc["qmt_deals"] = qmt_deals
    new_as_of = snap_date if (snap_date and snap_date > prev_trades_as_of) else prev_trades_as_of
    trades_changed = (not trades_existed) or (added > 0) or (new_as_of != prev_trades_as_of) or (
        json.dumps(qmt_deals, ensure_ascii=False, sort_keys=True) != prev_deals_sig
    )
    if trades_changed and not dry_run:
        trades_doc["qmt_synced_at"] = now_iso
        if new_as_of:
            trades_doc["as_of_date"] = new_as_of
        _atomic_write_json(TRADES_PATH, trades_doc)

    regime_recorded = 0
    if not dry_run:
        try:
            import independent_regime_guard as irg
            meta_lookup = irg._load_broker_strategy_metadata(signal_path=BRIDGE_DIR / "daily_order_signal.json")
            closed_indep = irg.extract_broker_closed_trades(trades_doc, meta_lookup=meta_lookup)
            if closed_indep:
                existing_lg = {
                    (x["sid"], x["code6"], x["buy_date"], x["exit_date"])
                    for x in irg._load_ledger_trades(irg.LEDGER_PATH)
                }
                for tr in closed_indep:
                    if tr.get("sid") not in irg.INDEPENDENT_STRATEGIES:
                        continue
                    k_lg = (tr["sid"], tr["code6"], tr["buy_date"], tr["exit_date"])
                    if k_lg in existing_lg:
                        continue
                    irg.record_closed_trade(
                        sid=tr["sid"],
                        code6=tr["code6"],
                        buy_date=tr["buy_date"],
                        exit_date=tr["exit_date"],
                        ret_pct=float(tr["ret_pct"]),
                        name=str(tr.get("name") or ""),
                        note=f"qmt_ingest:{tr.get('source', 'broker')}",
                        ledger_path=irg.LEDGER_PATH,
                        deduplicate=True,
                    )
                    existing_lg.add(k_lg)
                    regime_recorded += 1
        except Exception as exc_rg:
            print(
                f"[WARN qmt_ingest] 同步独立策略风控台账失败: {type(exc_rg).__name__}: {exc_rg}",
                file=sys.stderr,
            )

    res["new_deals_added"] = added
    res["total_qmt_deals"] = len(qmt_deals)
    res["regime_ledger_recorded"] = regime_recorded
    res["ok"] = True
    return res


def _normalize_m1_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=pd.Index(M1_COLS))
    df = df.copy()
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    df["trade_date"] = df["trade_date"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    df["time"] = df["time"].astype(str).str.strip()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["c6"] = df["code"].str.split(".").str[0].str.zfill(6)
    df["dt"] = df["trade_date"].str.slice(0, 4) + "-" + df["trade_date"].str.slice(4, 6) + "-" + df["trade_date"].str.slice(6, 8)
    # time 格式通常为 YYYYMMDDHHMMSS 或 毫秒时间戳/HHMMSS
    t_digits = df["time"].str.replace(r"[^0-9]", "", regex=True)
    df["hhmmss"] = t_digits.where(t_digits.str.len() < 14, t_digits.str.slice(8, 14)).str.slice(0, 6).str.zfill(6)
    df["hhmm"] = pd.to_numeric(df["hhmmss"].str.slice(0, 4), errors="coerce").fillna(0).astype("int32")
    df = df.dropna(subset=["code", "trade_date", "time", "close"])
    df = df[M1_COLS].drop_duplicates(subset=["code", "trade_date", "time"], keep="last")
    return df


def _normalize_tick_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=pd.Index(TICK_COLS))
    df = df.copy()
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    df["trade_date"] = df["trade_date"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    df["time"] = df["time"].astype(str).str.strip()
    float_cols = [
        "last", "open", "high", "low", "volume", "amount",
        "ask1", "ask2", "ask3", "ask4", "ask5",
        "bid1", "bid2", "bid3", "bid4", "bid5",
    ]
    int_cols = [
        "askv1", "askv2", "askv3", "askv4", "askv5",
        "bidv1", "bidv2", "bidv3", "bidv4", "bidv5",
    ]
    for col in float_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float64")
    for col in int_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
    df["c6"] = df["code"].str.split(".").str[0].str.zfill(6)
    df["dt"] = df["trade_date"].str.slice(0, 4) + "-" + df["trade_date"].str.slice(4, 6) + "-" + df["trade_date"].str.slice(6, 8)
    # time 格式如 20261202092500.000 或 20261202092500
    df["hhmmss_ms"] = df["time"].apply(lambda s: s[8:] if len(s) >= 14 else s)
    df = df.dropna(subset=["code", "trade_date", "time"])
    df = df[TICK_COLS].drop_duplicates(subset=["code", "trade_date", "time"], keep="last")
    return df


def _merge_and_verify_parquet(
    parq_path: Path,
    new_df: pd.DataFrame,
    cols: list[str],
    dedup_keys: list[str],
    d8: str,
) -> tuple[bool, int, int, str]:
    """增量合并写入 Parquet，并回读验真该交易日行数。"""
    new_cnt = len(new_df)
    if new_cnt == 0:
        return True, 0, (pq.ParquetFile(parq_path).metadata.num_rows if parq_path.exists() else 0), "empty_ok"

    if parq_path.exists():
        old_df = pd.read_parquet(parq_path)
        for c in cols:
            if c not in old_df.columns:
                old_df[c] = 0
        old_df = old_df[cols]
        merged = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged = new_df.copy()

    merged = merged.drop_duplicates(subset=dedup_keys, keep="last")
    merged = merged.sort_values(["trade_date", "code", "time"], kind="mergesort").reset_index(drop=True)

    parq_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = parq_path.with_suffix(f".parquet.tmp.{os.getpid()}")
    table = pa.Table.from_pandas(merged, preserve_index=False)
    pq.write_table(table, tmp_path, compression="snappy")

    # 回读验真
    pf_chk = pq.ParquetFile(tmp_path)
    chk_df = pf_chk.read(columns=["trade_date"]).to_pandas()
    d8_rows = int((chk_df["trade_date"].astype(str) == d8).sum())
    if d8_rows < new_cnt:
        tmp_path.unlink(missing_ok=True)
        return False, d8_rows, len(merged), f"verify_mismatch: expected>={new_cnt}, got={d8_rows}"

    os.replace(tmp_path, parq_path)
    return True, d8_rows, int(pf_chk.metadata.num_rows), "verified"


def archive_daily_dumps(dry_run: bool = False) -> dict:
    """扫描 daily_dump/ 中带 YYYYMMDD_done.flag 的日包，验真入库后清理 staging。"""
    DAILY_DUMP_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "action": "archive_qmt",
        "ok": True,
        "dump_dir": str(DAILY_DUMP_DIR),
        "found_flags": 0,
        "archived_dates": [],
        "failed_dates": [],
        "m1_archive_rows": pq.ParquetFile(M1_ARCHIVE_PARQ).metadata.num_rows if M1_ARCHIVE_PARQ.exists() else 0,
        "tick_archive_rows": pq.ParquetFile(TICK_ARCHIVE_PARQ).metadata.num_rows if TICK_ARCHIVE_PARQ.exists() else 0,
    }

    flags = sorted(DAILY_DUMP_DIR.glob("*_done.flag"))
    res["found_flags"] = len(flags)
    if not flags:
        return res

    for flag_path in flags:
        d8 = flag_path.name.replace("_done.flag", "")
        if len(d8) != 8 or not d8.isdigit():
            continue

        try:
            meta = load_json_tolerant(flag_path) or {}
        except Exception as e:
            res["failed_dates"].append({"date": d8, "error": f"bad_flag_json: {e}"})
            res["ok"] = False
            continue

        m1_csv = DAILY_DUMP_DIR / f"{d8}_m1.csv"
        tk_csv = DAILY_DUMP_DIR / f"{d8}_tick.csv"
        if not m1_csv.exists():
            res["failed_dates"].append({"date": d8, "error": "missing_m1_csv"})
            res["ok"] = False
            continue

        exp_m1 = int(meta.get("m1_rows") or 0)
        exp_tk = int(meta.get("tk_rows") or 0)

        try:
            df_m1_raw = pd.read_csv(m1_csv, dtype={"code": str, "trade_date": str, "time": str})
        except Exception as e:
            res["failed_dates"].append({"date": d8, "error": f"read_m1_csv_failed: {e}"})
            res["ok"] = False
            continue

        if exp_m1 > 0 and len(df_m1_raw) < exp_m1:
            res["failed_dates"].append({"date": d8, "error": f"m1_truncated: got={len(df_m1_raw)} < flag={exp_m1}"})
            res["ok"] = False
            continue

        df_tk_raw = pd.DataFrame(columns=pd.Index(TICK_COLS))
        if tk_csv.exists():
            try:
                df_tk_raw = pd.read_csv(tk_csv, dtype={"code": str, "trade_date": str, "time": str})
            except Exception as e:
                res["failed_dates"].append({"date": d8, "error": f"read_tick_csv_failed: {e}"})
                res["ok"] = False
                continue
        elif exp_tk > 0:
            res["failed_dates"].append({"date": d8, "error": f"missing_tick_csv: flag_tk_rows={exp_tk}"})
            res["ok"] = False
            continue

        if exp_tk > 0 and len(df_tk_raw) < exp_tk:
            res["failed_dates"].append({"date": d8, "error": f"tick_truncated: got={len(df_tk_raw)} < flag={exp_tk}"})
            res["ok"] = False
            continue

        df_m1 = _normalize_m1_df(df_m1_raw)
        df_tk = _normalize_tick_df(df_tk_raw)

        if dry_run:
            res["archived_dates"].append({
                "date": d8, "dry_run": True,
                "m1_rows": len(df_m1), "tick_rows": len(df_tk),
            })
            continue

        ok1, d8_m1, tot_m1, msg1 = _merge_and_verify_parquet(
            M1_ARCHIVE_PARQ, df_m1, M1_COLS, ["code", "trade_date", "time"], d8
        )
        if not ok1:
            res["failed_dates"].append({"date": d8, "error": f"m1_archive_failed: {msg1}"})
            res["ok"] = False
            continue

        ok2, d8_tk, tot_tk, msg2 = _merge_and_verify_parquet(
            TICK_ARCHIVE_PARQ, df_tk, TICK_COLS, ["code", "trade_date", "time"], d8
        )
        if not ok2:
            res["failed_dates"].append({"date": d8, "error": f"tick_archive_failed: {msg2}"})
            res["ok"] = False
            continue

        # 写入并回读核验全部通过后，清理该日 staging 文件
        for fp in (m1_csv, tk_csv, flag_path, DAILY_DUMP_DIR / f"{d8}_meta.json"):
            if fp.exists():
                fp.unlink()

        res["m1_archive_rows"] = tot_m1
        res["tick_archive_rows"] = tot_tk
        res["archived_dates"].append({
            "date": d8,
            "m1_ingested": len(df_m1),
            "m1_verified_date_rows": d8_m1,
            "tick_ingested": len(df_tk),
            "tick_verified_date_rows": d8_tk,
            "staging_cleaned": True,
        })

    if not dry_run and BRIDGE_DIR.exists():
        fm_files = sorted(BRIDGE_DIR.glob("full_market_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        cutoff = time.time() - 7 * 86400
        pruned = 0
        for fp in fm_files[21:]:
            if fp.stat().st_mtime < cutoff:
                try:
                    fp.unlink()
                    pruned += 1
                except OSError as exc_prune:
                    print(f"[WARN qmt_ingest] 清理旧快照 {fp} 失败: {exc_prune}", file=sys.stderr)
        if pruned:
            res["pruned_old_full_market"] = pruned

    return res


def check_observer_heartbeat(dry_run: bool = False, alert_on_fail: bool = True) -> dict:
    """盘前(08:50-09:15)及盘中校验 observer_heartbeat.txt 存活、online=True 与 Win/Mac 时钟偏差(>3s告警)。"""
    now = _now_cst()
    today_s = now.strftime("%Y-%m-%d")
    hhmm = int(now.strftime("%H%M"))
    is_trading_day = is_cn_trading_day(now.date())
    pre_0905 = is_trading_day and (850 <= hhmm <= 915)
    in_trading = is_trading_day and (850 <= hhmm <= 1515)
    res = {
        "ok": True, "sev": "OK", "checked_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "is_cn_trading_day": is_trading_day,
        "pre_0905_window": pre_0905, "in_trading_window": in_trading,
        "online": None, "hb_ts": "", "mtime_ts": "", "age_sec": None,
        "clock_drift_sec": None, "issues": [], "alert_sent": False,
    }
    if not HEARTBEAT_PATH.exists():
        res["issues"].append("observer_heartbeat_missing")
        res["sev"] = "P0" if in_trading else "WARN"
        res["ok"] = not in_trading
    else:
        st = HEARTBEAT_PATH.stat()
        mtime_dt = datetime.fromtimestamp(st.st_mtime, TZ_CST)
        res["mtime_ts"] = mtime_dt.strftime("%Y-%m-%d %H:%M:%S")
        raw = HEARTBEAT_PATH.read_bytes().decode("utf-8", errors="ignore").strip("\ufeff \t\r\n\x00")
        parts = [p.strip() for p in raw.split("|")]
        try:
            hb_dt = datetime.strptime(parts[0][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ_CST)
        except Exception:
            hb_dt = None
        if hb_dt is None:
            res["issues"].append(f"observer_heartbeat_unparseable({raw[:40]})")
            res["sev"] = "P0" if in_trading else "WARN"
            res["ok"] = not in_trading
        else:
            res["hb_ts"] = hb_dt.strftime("%Y-%m-%d %H:%M:%S")
            res["age_sec"] = round((now - hb_dt).total_seconds(), 1)
            res["clock_drift_sec"] = round((mtime_dt - hb_dt).total_seconds(), 2)
            online = any(p == "online=True" for p in parts)
            res["online"] = online
            if abs(res["clock_drift_sec"]) > 3.0:
                res["issues"].append(f"win_clock_drift({res['clock_drift_sec']:+.2f}s>3.0s)")
                res["sev"], res["ok"] = "P0", False
            if in_trading:
                if not online:
                    res["issues"].append("observer_offline")
                    res["sev"], res["ok"] = "P0", False
                max_age = 180.0 if pre_0905 else 300.0
                if hb_dt.strftime("%Y-%m-%d") != today_s or res["age_sec"] > max_age:
                    res["issues"].append(f"heartbeat_stale(hb={res['hb_ts']},age={res['age_sec']}s>{max_age:.0f}s)")
                    res["sev"], res["ok"] = "P0", False
    if res["sev"] == "P0" and alert_on_fail and not dry_run and FS_ALERT_SH.exists():
        msg = f"[QMT桥接心跳告警] {'; '.join(res['issues'])} | hb={res['hb_ts'] or 'N/A'} | drift={res['clock_drift_sec']}s"
        try:
            subprocess.run(["/bin/bash", str(FS_ALERT_SH), msg, f"qmt_hb_{now.strftime('%Y%m%d')}"], check=False, timeout=15)
            res["alert_sent"] = True
        except Exception as exc:
            res["alert_error"] = str(exc)
    return res


def rotate_stale_s4_live_log(dry_run: bool = False) -> dict:
    """盘前/跨日自动归档旧日 s4_live.log 并截断归零，防 Windows RDP wb 覆写残留前日尾行。"""
    log_p = BRIDGE_DIR / "s4_live.log"
    if not log_p.exists():
        return {"rotated": False, "reason": "missing"}
    st = log_p.stat()
    if st.st_size == 0:
        return {"rotated": False, "reason": "empty"}
    now = _now_cst()
    today_ymd = now.strftime("%Y%m%d")
    mtime_dt = datetime.fromtimestamp(st.st_mtime, TZ_CST)
    mtime_ymd = mtime_dt.strftime("%Y%m%d")
    if mtime_ymd >= today_ymd:
        return {"rotated": False, "reason": "already_today", "mtime_ymd": mtime_ymd}
    # 前日旧日志：仅在非活跃盘中（< 09:10 或 >= 15:25）允许跨日轮转，09:10-15:25 绝不触碰
    hhmm = int(now.strftime("%H%M"))
    if 910 <= hhmm < 1525:
        return {"rotated": False, "reason": "intraday_skip", "mtime_ymd": mtime_ymd}
    arch_dir = BRIDGE_DIR / "log_archive"
    arch_p = arch_dir / f"s4_live_{mtime_ymd}.log"
    if dry_run:
        return {"rotated": False, "dry_run": True, "would_archive_to": str(arch_p), "bytes": st.st_size}
    arch_dir.mkdir(parents=True, exist_ok=True)
    raw = log_p.read_bytes()
    if not arch_p.exists() or arch_p.stat().st_size < len(raw):
        arch_p.write_bytes(raw)
    log_p.write_bytes(b"")
    return {"rotated": True, "archived_to": str(arch_p), "bytes": len(raw)}


def _post_bus_ack(ack_to: str, ack_topic: str, summary: str, requires_action: bool = False) -> None:
    """Post a zero-token completion receipt to infra/session_bus_ack.py (never wakes peer LLM)."""
    bus_py = ROOT / "infra/session_bus_ack.py"
    try:
        spec = importlib.util.spec_from_file_location("session_bus_ack", bus_py)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {bus_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.post_message("astock3", ack_to, ack_topic, summary, requires_action=requires_action)
    except Exception as exc:
        print(f"[WARN qmt_ingest] session_bus_ack failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="QMT 桥接真相流消费与盘后高频归档入库引擎")
    ap.add_argument("--sync-account", action="store_true", help="同步实时账户快照至 SSOT 与实盘成交表")
    ap.add_argument("--archive-qmt", action="store_true", help="归档 daily_dump/ 中已完成的 1m 与 3s 盘口包至永久 Parquet")
    ap.add_argument("--all", action="store_true", help="同时执行 --sync-account 与 --archive-qmt")
    ap.add_argument("--check-heartbeat", action="store_true", help="校验 observer_heartbeat.txt 存活与 Win/Mac 时钟偏差")
    ap.add_argument("--dry-run", action="store_true", help="归档仅校验不写盘不删 staging")
    ap.add_argument("--json", action="store_true", help="仅输出单行 JSON 汇总")
    ap.add_argument("--ack-to", default=None, help="Optional role to post zero-wake session_bus_ack receipt")
    ap.add_argument("--ack-topic", default="qmt_bridge_daily_ingest", help="Topic for --ack-to receipt")
    args = ap.parse_args()

    do_sync = args.sync_account or args.all or (not args.archive_qmt and not args.check_heartbeat)
    do_arch = args.archive_qmt or args.all
    do_hb = args.check_heartbeat or do_sync or args.all

    out = {"run_at": _now_cst().strftime("%Y-%m-%d %H:%M:%S CST"), "results": {}}
    overall_ok = True

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if do_hb:
                r_hb = check_observer_heartbeat(dry_run=args.dry_run, alert_on_fail=not args.dry_run)
                out["results"]["observer_heartbeat"] = r_hb
                if r_hb.get("sev") == "P0":
                    overall_ok = False
            if do_sync:
                r_sync = sync_account_and_trades(dry_run=args.dry_run)
                out["results"]["sync_account"] = r_sync
                if not r_sync.get("ok"):
                    # QMT 离线/快照不存在时不算致命故障，但仍如实标记
                    if r_sync.get("error") not in ("snapshot_missing_or_empty",):
                        overall_ok = False

            if do_arch:
                r_arch = archive_daily_dumps(dry_run=args.dry_run)
                out["results"]["archive_qmt"] = r_arch
                out["results"]["rotate_s4_log"] = rotate_stale_s4_live_log(dry_run=args.dry_run)
                if not r_arch.get("ok"):
                    overall_ok = False
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    out["ok"] = overall_ok
    if args.ack_to:
        results = out["results"]
        parts = [f"ok={overall_ok}"]
        if isinstance(results, dict):
            hb = results.get("observer_heartbeat")
            if isinstance(hb, dict):
                parts.append(f"hb={hb.get('sev')}")
            sa = results.get("sync_account")
            if isinstance(sa, dict):
                parts.append(f"ssot_upd={sa.get('ssot_updated')} new_deals={sa.get('new_deals_added')}")
            ar = results.get("archive_qmt")
            if isinstance(ar, dict):
                parts.append(f"arch={len(ar.get('archived_dates') or [])} fail={len(ar.get('failed_dates') or [])}")
        _post_bus_ack(args.ack_to, args.ack_topic, " ".join(parts), requires_action=not overall_ok)
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"[{out['run_at']}] qmt_bridge_daily_ingest ok={overall_ok}")
        for k, v in out["results"].items():
            print(f"  {k}: {json.dumps(v, ensure_ascii=False)}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

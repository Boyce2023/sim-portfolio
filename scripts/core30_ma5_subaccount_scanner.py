#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""core30_ma5_subaccount_scanner.py — Independent watch sub-account scanner:
Q_D4d_Amt30_Lt35 | L4a_Touch_PIT_MA5 | X9_Asym_T1Cut_T3 (F065 WATCH embryo, zero S4.5 overlap).
Strictly PIT T-1 pool + causal intraday MA5 dip trigger; NEVER enters QMT auto-buy.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_s44_abn12_today as abn12  # noqa: E402
import s44_rules_engine as eng  # noqa: E402

SIM_DIR = eng.SIM_DIR
SFC_PQ = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
BREADTH_PQ = SIM_DIR / "data/feature_store/mkt_breadth_daily_pit.parquet"
OUT_LATEST = SIM_DIR / "data/core30_ma5_watch_latest.json"

PARAMS: dict[str, float] = {
    "adv_pct_lt": 35.0,
    "amt_yi_ge": 30.0,
    "ret20_rk_ge": 0.95,
    "dist_ma20_gt": 0.0,
    "close_vs_ma5_ge": 0.995,
    "open_ret_le": -0.005,
    "ma5_touch_tol": 1.003,
    "intraday_ret_cap": 0.01,
    "t1_open_cut_lt": -0.02,
}


def _load_sig_adv_pct(sig_date: str) -> tuple[float | None, str]:
    if BREADTH_PQ.exists():
        mb = pd.read_parquet(BREADTH_PQ, columns=["date", "adv_pct"])
        mb["date"] = mb["date"].astype(str).str[:10]
        hit = mb[mb["date"] == sig_date]
        if not hit.empty and pd.notna(hit.iloc[-1]["adv_pct"]):
            return float(hit.iloc[-1]["adv_pct"]), "mkt_breadth_daily_pit"
    day = pd.read_parquet(
        SFC_PQ,
        columns=["close", "pre_close", "is_st"],
        filters=[("date", "==", sig_date)],
    )
    if day.empty:
        return None, "missing"
    valid = day[(day["close"] > 0) & (day["pre_close"] > 0)]
    if valid.empty:
        return None, "missing"
    return float((valid["close"] > valid["pre_close"]).mean() * 100.0), "sfc_fallback"


def _load_pit_candidates(sig_date: str) -> list[dict[str, Any]]:
    cal = eng.get_sfc_calendar()
    if sig_date not in cal:
        return []
    idx = cal.index(sig_date)
    win_start = cal[max(0, idx - 12)]
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "close", "adj_close", "ret", "amt_yi", "ret_10d", "ret_20d",
        "dist_ma20", "dd_from_20d_high", "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    df = pd.read_parquet(
        SFC_PQ,
        columns=cols,
        filters=[
            ("mkt", "in", ["SH10", "SZ10", "20cm"]),
            ("date", ">=", win_start),
            ("date", "<=", sig_date),
        ],
    )
    if df.empty:
        return []
    df["c6"] = df["code6"].astype(str).str.zfill(6)
    df["date"] = df["date"].astype(str).str[:10]
    df = df.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last")
    df["ma5_adj"] = df.groupby("c6", sort=False)["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sig_df = df[df["date"] == sig_date].copy()
    if sig_df.empty:
        return []
    clean_cs = (~sig_df["is_st"].fillna(True)) & (sig_df["listed_days"].fillna(0) >= 20)
    sig_df["ret20_rk"] = sig_df["ret_20d"].where(clean_cs).rank(pct=True)
    mask = (
        (~sig_df["is_st"].fillna(True))
        & (sig_df["listed_days"].fillna(0) >= 30)
        & (~sig_df["zdjk_active"].fillna(False))
        & (sig_df["reg_letter_10d"].fillna(0) == 0)
        & (~sig_df["tox_90d"].fillna(False))
        & (sig_df["close"] > 0)
        & (sig_df["amt_yi"].fillna(0.0) >= PARAMS["amt_yi_ge"])
        & (sig_df["ret20_rk"].fillna(0.0) >= PARAMS["ret20_rk_ge"])
        & (sig_df["dist_ma20"].fillna(-1.0) > PARAMS["dist_ma20_gt"])
        & sig_df["ma5_adj"].notna()
        & (sig_df["adj_close"] >= sig_df["ma5_adj"] * PARAMS["close_vs_ma5_ge"])
    )
    sub = sig_df.loc[mask].sort_values(["amt_yi", "c6"], ascending=[False, True])
    out: list[dict[str, Any]] = []
    for r in sub.itertuples(index=False):
        adj_mult = float(r.adj_close) / float(r.close) if float(r.close) > 0 else 1.0
        ma5_raw = float(r.ma5_adj) / adj_mult if adj_mult > 0 else float("nan")
        out.append({
            "code6": str(r.c6),
            "name": str(r.name or r.c6),
            "mkt": str(r.mkt),
            "t1_amt_yi": round(float(r.amt_yi), 2),
            "t1_ret_pct": round(float(r.ret or 0.0) * 100.0, 2),
            "t1_ret20_pct": round(float(r.ret_20d or 0.0) * 100.0, 1),
            "t1_ret20_rk": round(float(r.ret20_rk), 4),
            "t1_dd20h_pct": round(float(r.dd_from_20d_high) * 100.0, 2),
            "t1_close": round(float(r.close), 2),
            "t1_adj_close": float(r.adj_close),
            "t1_ma5_adj": float(r.ma5_adj),
            "ma5_pit": round(ma5_raw, 2),
            "ma5_touch_px": round(ma5_raw * PARAMS["ma5_touch_tol"], 2),
            "open_max_px": round(float(r.close) * (1.0 + PARAMS["open_ret_le"]), 2),
            "ret_cap_px": round(float(r.close) * (1.0 + PARAMS["intraday_ret_cap"]), 2),
        })
    return out


def _apply_live_quotes(cands: list[dict[str, Any]], live_quotes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    triggered: list[dict[str, Any]] = []
    for c in cands:
        q = live_quotes.get(c["code6"]) or {}
        pc = float(q.get("prev_close") or c["t1_close"] or 0.0)
        op = float(q.get("open") or 0.0)
        lo = float(q.get("low") or 0.0)
        px = float(q.get("price") or 0.0)
        if pc <= 0 or op <= 0:
            c["live_status"] = "NO_QUOTE"
            continue
        adj_mult = c["t1_adj_close"] / pc if pc > 0 else 1.0
        ma5_pit = c["t1_ma5_adj"] / adj_mult if adj_mult > 0 else c["ma5_pit"]
        touch_px = ma5_pit * PARAMS["ma5_touch_tol"]
        lim = 1.20 if c["mkt"] == "20cm" else 1.10
        dt_cut = round(pc * (2.0 - lim), 2) + 0.005
        zt_cut = round(pc * lim, 2) - 0.005
        op_ret = op / pc - 1.0
        px_ret = (px / pc - 1.0) if px > 0 else op_ret
        c["ma5_pit"] = round(ma5_pit, 2)
        c["ma5_touch_px"] = round(touch_px, 2)
        c["live_open"] = round(op, 2)
        c["live_open_pct"] = round(op_ret * 100.0, 2)
        c["live_low"] = round(lo, 2) if lo > 0 else None
        c["live_price"] = round(px, 2) if px > 0 else None
        c["live_ret_pct"] = round(px_ret * 100.0, 2)
        low_open_ok = op_ret <= PARAMS["open_ret_le"]
        touched = (lo > 0 and lo <= touch_px) or (op <= touch_px)
        cap_ok = (px > dt_cut) and (px < zt_cut) and (px_ret <= PARAMS["intraday_ret_cap"])
        if not low_open_ok:
            c["live_status"] = f"SKIP_OPEN({op_ret*100:+.2f}%>-0.5%)"
        elif touched and cap_ok:
            c["live_status"] = "TRIGGERED_MA5_DIP"
            triggered.append(c)
        elif touched:
            c["live_status"] = f"TOUCHED_CAP_FAIL({px_ret*100:+.2f}%)"
        else:
            _t_pct = (touch_px / c["t1_close"] - 1.0) * 100.0 if c.get("t1_close", 0) > 0 else 0.0
            c["live_status"] = f"WATCH_LOW_OPEN(等回踩<={_t_pct:+.2f}%)"
    return triggered


def scan_core30_ma5(
    buy_date: str | None = None,
    sig_date: str | None = None,
    live: bool = False,
    premarket: bool = False,
    write_latest: bool = True,
) -> dict[str, Any]:
    sd, bd, _ = abn12._resolve_dates(buy_date, sig_date)
    adv_pct, adv_src = _load_sig_adv_pct(sd)
    breadth_pass = (adv_pct is not None) and (adv_pct < PARAMS["adv_pct_lt"])
    cands = _load_pit_candidates(sd) if breadth_pass else []
    triggered: list[dict[str, Any]] = []
    if live and not premarket and cands:
        import astock_data_layer as adl  # noqa: E402
        qmap = adl.get_batch_prices([c["code6"] for c in cands]) or {}
        triggered = _apply_live_quotes(cands, qmap)
    elif premarket:
        for c in cands:
            _t_pct = (c["ma5_touch_px"] / c["t1_close"] - 1.0) * 100.0 if c.get("t1_close", 0) > 0 else 0.0
            c["live_status"] = f"待09:25低开<=-0.50% & 回踩<={_t_pct:+.2f}%"
    res: dict[str, Any] = {
        "schema": "s_core30_ma5_watch_v1",
        "strategy_id": "s_core30_ma5_watch",
        "status": "WATCH_SUB_ACCOUNT",
        "sig_date": sd,
        "buy_date": bd,
        "mode": "live" if (live and not premarket) else "premarket",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "t1_adv_pct": round(adv_pct, 2) if adv_pct is not None else None,
        "t1_adv_src": adv_src,
        "breadth_gate_lt35_pass": breadth_pass,
        "pool_count": len(cands),
        "candidates": cands,
        "triggered": triggered,
        "top_pick": triggered[0] if triggered else None,
        "exit_rule": "T+1相对T0收低开<-2%开盘卖; 否则T+1收<T0收则T+1收卖; 否则T+3收卖",
        "kill_switch": "连亏3笔 / 单月回撤超-12% / 近5笔均益<-1.5% / 月胜率<35% 立即停用(观察满2027-01-10)",
    }
    if write_latest:
        tmp = OUT_LATEST.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}")
        tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(OUT_LATEST)
    return res


def format_cli(res: dict[str, Any]) -> str:
    adv = f"{res['t1_adv_pct']:.2f}%" if res["t1_adv_pct"] is not None else "N/A"
    gate = "PASS(<35%)" if res["breadth_gate_lt35_pass"] else "OFF(>=35%休眠)"
    lines = [
        f"=== 独立观察副仓 [2026年11月后有效]（不占S5.0主仓/不进QMT）30亿中军弱广度回踩MA5 "
        f"(sig={res['sig_date']} -> buy={res['buy_date']} | mode={res['mode']}) ===",
        f"  T-1全市场上涨占比={adv} [{gate}] | 候选={res['pool_count']}只 | 触发={len(res['triggered'])}只",
    ]
    for rk, c in enumerate(res["candidates"][:10], 1):
        lines.append(
            f"  * [{rk}] {c['code6']} {c['name']}({c['mkt']}) | 昨额{c['t1_amt_yi']:.1f}亿 "
            f"20d排{c['t1_ret20_rk']*100:.1f}% 回撤{c['t1_dd20h_pct']:.1f}% | "
            f"回踩MA5触发={(c['ma5_touch_px']/c['t1_close']-1.0)*100.0 if c.get('t1_close',0)>0 else 0.0:+.2f}% | {c.get('live_status', '')}"
        )
    if res["breadth_gate_lt35_pass"] and not res["candidates"]:
        lines.append("  (弱广度门已开，但无满足>=30亿/前5%动量/收在MA20之上/收在MA5之上的标的)")
    return "\n".join(lines)


def _verify_nov() -> int:
    cal = eng.get_sfc_calendar()
    nov_buys = [d for d in cal if "2026-11-01" <= d <= "2026-12-10"]
    expected = {
        "2026-11-02": "002708", "2026-11-16": "300666", "2026-11-20": "002242",
        "2026-11-26": "600410", "2026-12-07": "300475", "2026-12-08": "002261",
    }
    hits = 0
    for bd in nov_buys:
        i = cal.index(bd)
        sd = cal[i - 1]
        r = scan_core30_ma5(buy_date=bd, sig_date=sd, live=False, premarket=True, write_latest=False)
        if bd in expected:
            codes = [c["code6"] for c in r["candidates"]]
            ok = r["breadth_gate_lt35_pass"] and (expected[bd] in codes)
            hits += int(ok)
            print(f"  [VERIFY] {bd} (sig={sd}, adv={r['t1_adv_pct']}%) expect={expected[bd]} in_pool={ok} pool={codes[:6]}")
    print(f"VERIFY_NOV_SUMMARY: {hits}/{len(expected)} matched")
    return 0 if hits == len(expected) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Core30 weak-breadth PIT MA5 sub-account watch scanner")
    ap.add_argument("--date", type=str, default="", help="Target buy_date YYYY-MM-DD")
    ap.add_argument("--sig-date", type=str, default="", help="Explicit T-1 sig_date YYYY-MM-DD")
    ap.add_argument("--live", action="store_true", help="Check live quotes via astock_data_layer")
    ap.add_argument("--premarket", action="store_true", help="Premarket watch mode")
    ap.add_argument("--json", action="store_true", help="Print JSON")
    ap.add_argument("--verify-nov", action="store_true", help="Verify 6/6 Nov-Dec historical matches")
    args = ap.parse_args()
    if args.verify_nov:
        return _verify_nov()
    res = scan_core30_ma5(
        buy_date=args.date or None, sig_date=args.sig_date or None,
        live=args.live, premarket=args.premarket or (not args.live),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else format_cli(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

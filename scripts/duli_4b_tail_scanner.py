#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
duli_4b_tail_scanner.py — 独立四板 V1.1（纯4连板主动断板避函 · 14:55尾盘独立暂态扫描器）

「独立」指独立于 S4.2 主仓单独运行的阶段性暂态策略（同独立五板、独立20cm口径），
适用起点：2026-10-15（10月中旬监管发函压高度、光洋股份起）。

核心四条件（零未来函数、零 yfinance、14:55 盘口即算即用）：
  1. 纯4板断板收绿：10cm主板非ST，前日严格==4连板且无重点监控/10日停牌，14:55跌幅在 (-9.5%, 0%)
  2. 拒高开派发：今日开盘涨幅 < +5.0%
  3. 拒冲5板失败：今日盘中最高涨幅 < +9.5%（剔除鲁阳节能类冲5板炸板失败）
  4. 真实换手充分洗盘：成交额 / 真实自由流通市值 >= 40.0%（多只命中按真实换手率降序取第1只）
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

FEATURE_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SNAPSHOT_JSON = SIM / "qmt/qmt_bridge/live_account_snapshot.json"

OPEN_MAX_PCT = 5.0
HIGH_MAX_PCT = 9.5
RET_MIN_PCT = -9.5
RET_MAX_PCT = 0.0
REAL_TURN_MIN_PCT = 40.0


def load_prev_4b_pool(asof_date: str | None = None) -> tuple[str, pd.DataFrame]:
    """Read latest PIT parquet and return 10cm non-ST strictly ==4-board stocks as of last close."""
    cols = [
        "date", "code6", "name", "is_st", "close", "amt_yi", "turn_pct",
        "float_mv_yi", "real_free_mcap_yi", "is_zt", "streak", "zdjk_active", "halt_10d",
    ]
    df = pq.read_table(FEATURE_PARQ, columns=cols, filters=[("date", ">=", "2026-10-15")]).to_pandas()
    df["date"] = df["date"].astype(str)
    last_dt = asof_date or str(df["date"].max())
    sub = df[df["date"] == last_dt].copy()
    is_10 = ~sub["code6"].astype(str).str.startswith(("300", "301", "688", "689", "8", "4", "92"))
    pool = sub[
        is_10
        & (~sub["is_st"].eq(True))
        & (~sub["name"].astype(str).str.contains("ST", na=False))
        & (sub["is_zt"].eq(True))
        & (sub["streak"] == 4)
        & (sub["zdjk_active"] == 0)
        & (sub["halt_10d"] == 0)
    ].sort_values("amt_yi", ascending=False).reset_index(drop=True)
    return last_dt, pool


def check_account_empty() -> tuple[bool, int, float]:
    """Check whether live QMT account currently holds 0 positions (ignoring <=200 sh lot)."""
    if not SNAPSHOT_JSON.exists():
        return True, 0, 0.0
    try:
        snap = json.loads(SNAPSHOT_JSON.read_text(encoding="utf-8"))
        pos = [p for p in snap.get("positions", []) if int(p.get("volume", 0) or 0) > 200]
        avail = float(snap.get("available_cash", snap.get("available", 0.0)) or 0.0)
        return len(pos) == 0, len(pos), avail
    except Exception:
        return True, 0, 0.0


def _fetch_tencent_quotes(codes: list[str]) -> dict[str, dict[str, float]]:
    """Direct Tencent qt.gtimg.cn batch quote (exact open/high/price/turnover)."""
    if not codes:
        return {}
    syms = [f"{'sh' if c.startswith('6') else 'sz'}{c}" for c in codes]
    url = "https://qt.gtimg.cn/q=" + ",".join(syms)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    raw = opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=8).read().decode("gbk", errors="ignore")
    out: dict[str, dict[str, Any]] = {}
    for ln in raw.strip().splitlines():
        if '="' not in ln:
            continue
        body = ln.split('="', 1)[1].rstrip('";')
        f = body.split("~")
        if len(f) < 39:
            continue
        c6 = f[2].zfill(6)
        q_ts = str(f[30]).strip() if len(f) > 30 else ""
        dt8 = q_ts[:8]
        q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
        q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
        out[c6] = {
            "price": float(f[3] or 0),
            "prev_close": float(f[4] or 0),
            "open": float(f[5] or 0),
            "high": float(f[33] or 0),
            "turnover": float(f[37] or 0) / 1e4,
            "turnover_rate": float(f[38] or 0),
            "q_dt": q_dt,
            "q_hhmm": q_hhmm,
        }
    return out


def scan_live(asof_date: str | None = None) -> dict[str, Any]:
    """Fetch live quotes for yesterday's strictly 4-board pool and apply V1.1 14:55 rules."""
    last_dt, pool = load_prev_4b_pool(asof_date)
    empty_ok, n_pos, avail = check_account_empty()
    codes = pool["code6"].astype(str).tolist()
    try:
        quotes = _fetch_tencent_quotes(codes)
    except Exception:
        import astock_data_layer as adl
        quotes = adl.get_batch_prices(codes) if codes else {}

    items: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for r in pool.itertuples():
        c6 = str(r.code6)
        q = quotes.get(c6) or {}
        px = float(q.get("price") or 0.0)
        op = float(q.get("open") or 0.0)
        hi = float(q.get("high") or px or 0.0)
        pre = float(q.get("prev_close") or r.close or 0.0)
        amt_raw = float(q.get("turnover") or q.get("amount") or 0.0)
        amt_yi = amt_raw / 1e8 if amt_raw > 1e5 else amt_raw
        o_pct = (op / pre - 1.0) * 100.0 if (pre > 0 and op > 0) else 0.0
        h_pct = (hi / pre - 1.0) * 100.0 if (pre > 0 and hi > 0) else 0.0
        now_pct = (px / pre - 1.0) * 100.0 if (pre > 0 and px > 0) else 0.0
        import astock_data_layer as adl
        fmv = float(r.float_mv_yi or 0.0)
        m_top10 = adl.calc_real_free_metrics(c6, fmv, amt_yi=amt_yi)
        lock10 = float(m_top10.get("lock_top10_pct") or 0.0)
        rff = float(m_top10.get("real_free_mcap_yi") or r.real_free_mcap_yi or 0.0)
        rturn = (amt_yi / rff * 100.0) if rff > 0 else 0.0
        nturn = float(q.get("turnover_rate") or 0.0) or ((amt_yi / fmv * 100.0) if fmv > 0 else 0.0)

        q_dt = str(q.get("q_dt") or "")
        q_hhmm = str(q.get("q_hhmm") or "")
        reasons: list[str] = []
        if px <= 0:
            reasons.append("无实时报价")
        elif q_dt and (q_dt <= last_dt or (len(q_hhmm) == 4 and q_hhmm.isdigit() and q_hhmm < "0930")):
            reasons.append(f"行情未刷新(q_dt={q_dt} {q_hhmm}<=基准{last_dt})")
        else:
            if not (RET_MIN_PCT < now_pct < RET_MAX_PCT):
                reasons.append(f"现涨跌幅{now_pct:+.2f}%不在(-9.5%,0%)")
            if o_pct >= OPEN_MAX_PCT:
                reasons.append(f"高开{o_pct:+.2f}%>=+5%")
            if h_pct >= HIGH_MAX_PCT:
                reasons.append(f"冲5板失败(最高{h_pct:+.2f}%>=+9.5%)")
            if rturn < REAL_TURN_MIN_PCT:
                reasons.append(f"真实换手{rturn:.1f}%<40%")

        rec = {
            "code": c6, "name": str(r.name), "prev_streak": int(r.streak),
            "exch": "SH" if c6.startswith("60") else "SZ",
            "q_dt": q_dt, "q_hhmm": q_hhmm,
            "open_pct": round(o_pct, 2), "high_pct": round(h_pct, 2),
            "now_px": round(px, 2), "now_pct": round(now_pct, 2),
            "amt_yi": round(amt_yi, 2), "real_turn_pct": round(rturn, 1),
            "nom_turn_pct": round(nturn, 1), "lock_top10_pct": round(lock10, 2), "real_free_yi": round(rff, 1),
            "pass": len(reasons) == 0, "reasons": reasons,
        }
        items.append(rec)
        if rec["pass"]:
            hits.append(rec)

    hits.sort(key=lambda x: x["real_turn_pct"], reverse=True)
    mkt_t, overheat_ge20t = None, False
    try:
        import s44_rules_engine as eng
        am = eng.compute_mkt_amt_t1(last_dt)
        mkt_t = float(am.get("mkt_amt_t") or 0.0)
        overheat_ge20t = bool(am.get("duli4b_overheat_ge20t", mkt_t >= 2.0))
    except Exception:
        pass
    return {
        "strategy": "duli_4b", "version": "S5.0(V1.1)",
        "effective_period": "2026年10月起有效（尾盘14:55，暂态>=2.0T过热提醒）",
        "base_date": last_dt, "mkt_amt_t1_t": mkt_t, "overheat_ge20t": overheat_ge20t,
        "account_empty": empty_ok, "live_positions": n_pos, "available_cash": round(avail, 2),
        "switch_state": "ON", "pool_count": len(items), "hit_count": len(hits),
        "top_pick": hits[0] if hits else None, "items": items,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="独立四板 V1.1 14:55尾盘扫描器（纯4板+拒冲5板失败）")
    ap.add_argument("--live", action="store_true", help="拉取实时盘口核验")
    ap.add_argument("--asof", default=None, help="指定前日基准日 YYYY-MM-DD")
    ap.add_argument("--json", action="store_true", help="输出JSON")
    args = ap.parse_args()

    res = scan_live(args.asof)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    ov_s = f" | [>=2.0T过热提醒: T-1={res['mkt_amt_t1_t']:.2f}T]" if res.get("overheat_ge20t") else (f" | T-1成交={res['mkt_amt_t1_t']:.2f}T(<2.0T甜区)" if res.get("mkt_amt_t1_t") else "")
    print(f"=== 独立四板 {res.get('version','S5.0')} [{res.get('effective_period','2026年10月起有效')}] (基准={res['base_date']}{ov_s} | 开关={res['switch_state']} | 账户空仓={res['account_empty']} 持仓={res['live_positions']}) ===")
    if not res["items"]:
        print("昨日无严格 4 连板主板非ST候选。")
        return
    for x in res["items"]:
        st = "PASS" if x["pass"] else "SKIP(" + ", ".join(x["reasons"]) + ")"
        print(f"  {x['code']}({x['exch']}) {x['name']:<5s} 4B | 开={x['open_pct']:+5.2f}% 高={x['high_pct']:+5.2f}% 现={x['now_px']:.2f}({x['now_pct']:+5.2f}%) | 额={x['amt_yi']:5.2f}亿 前10锁={x['lock_top10_pct']:.1f}% 真流={x['real_free_yi']:.1f}亿 真换={x['real_turn_pct']:5.1f}% | {st}")
    if res["top_pick"] and res["account_empty"]:
        p = res["top_pick"]
        print(f"--> [14:55 命中主选] {p['code']} {p['name']} (真换={p['real_turn_pct']:.1f}%, 现={p['now_px']:.2f} / {p['now_pct']:+.2f}%)")
    elif res["top_pick"]:
        print(f"--> [命中但跳过] 账户已有 {res['live_positions']} 只在持策略仓位，不抢槽。")
    else:
        print("--> [无命中] 当前无同时满足四条件的纯4板标的（须等到 14:55 最终确认）。")


if __name__ == "__main__":
    main()

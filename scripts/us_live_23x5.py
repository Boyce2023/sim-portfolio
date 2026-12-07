#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""美股 23/5 全时段实时持仓净值与基准对比工具（2026-12-07 建）。

支持美股新版 23/5 交易制度（夜盘 21:00至04:00 ET + 盘前 + 正盘 + 盘后），
直接调用 us_market_utils.fetch_us_23x5_live_quotes()，1 秒内返回 12 只持仓实时价、
估算净值及相对标普 SPY 与纳指 QQQ 的净超额。只读不改仓位。
"""
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import us_market_utils as u


def _bm_base(parquet_name: str, base_date: str = "2026-11-06") -> float:
    b = pd.read_parquet(ROOT / "data/us_price_db/benchmarks" / parquet_name).reset_index()
    dc = [c for c in b.columns if "date" in c.lower()][0]
    cc = [c for c in b.columns if c.lower() == "close"][0]
    b = b.dropna(subset=[cc]).sort_values(dc)
    b["ds"] = b[dc].astype(str).str[:10]
    return float(b[b["ds"] <= base_date].iloc[-1][cc])


def main() -> int:
    st = json.loads((ROOT / "portfolio_state.json").read_text(encoding="utf-8"))
    us = st["accounts"]["us"]
    pos = us["positions"]
    cash = float(us["cash"])
    tks = [p["ticker"] for p in pos]
    phase, label, is_trading = u.get_us_session_phase()
    quotes = u.fetch_us_23x5_live_quotes(tks + ["SPY", "QQQ"])

    reg_mv = live_mv = 0.0
    rows = []
    for p in pos:
        t = p["ticker"]
        sh = float(p["shares"])
        ac = float(p["avg_cost"])
        q = quotes.get(t, {})
        reg = q.get("regular_price") or float(p["current_price"])
        live = q.get("live_price") or reg
        reg_mv += sh * reg
        live_mv += sh * live
        rows.append((t, int(sh), ac, reg, live, (live / reg - 1) * 100, (live / ac - 1) * 100, sh * live, q.get("ext_ts_et", "")))

    reg_nav = reg_mv + cash
    live_nav = live_mv + cash
    cum_pct = (live_nav / 1e7 - 1) * 100
    spy0, qqq0 = _bm_base("SPY.parquet"), _bm_base("QQQ.parquet")
    spy_live = quotes["SPY"]["live_price"]
    qqq_live = quotes["QQQ"]["live_price"]
    spy_cum = (spy_live / spy0 - 1) * 100
    qqq_cum = (qqq_live / qqq0 - 1) * 100

    print(f"PHASE={phase} ({label}) | TRADING={is_trading}")
    print(f"EOD_NAV={reg_nav:,.2f} | LIVE_23x5_NAV={live_nav:,.2f} ({live_nav-reg_nav:+,.2f} / {(live_nav/reg_nav-1)*100:+.2f}%) | LEV={live_mv/live_nav:.3f}x")
    print(f"SINCE_RESET(11/06基): US={cum_pct:+.2f}% | SPY={spy_live:.2f}({spy_cum:+.2f}%, excess={cum_pct-spy_cum:+.2f}pp) | QQQ={qqq_live:.2f}({qqq_cum:+.2f}%, excess={cum_pct-qqq_cum:+.2f}pp)")
    for t, sh, ac, reg, live, chg, vsc, mv, ts in sorted(rows, key=lambda x: x[7], reverse=True):
        print(f"  {t:5s} reg={reg:8.2f} live={live:8.2f} ({chg:+6.2f}%) vsC={vsc:+6.2f}% wt={mv/live_nav*100:5.2f}% [{ts}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

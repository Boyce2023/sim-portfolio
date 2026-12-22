#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Standardized single-entry CLI wrapper & self-check gate for National Team Rescue Monitoring (22 ETFs + 16 HWs + 4 Futures + 3-Layer Redemption)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from concurrent.futures import ThreadPoolExecutor
from csrc_fetch_etf_shares import ETFS, OUT_DIR as NT_DIR
from csrc_national_team_monitor import run_monitor
from csrc_v3_rescue_scorer import _fetch_1m_bars

SNAPSHOT_JSON = Path(NT_DIR) / "latest_monitor_snapshot.json"
REPORT_MD = Path(NT_DIR) / "latest_rescue_report.md"


def _verify_outputs() -> list[str]:
    errs: list[str] = []
    if not SNAPSHOT_JSON.exists():
        return [f"Missing snapshot: {SNAPSHOT_JSON}"]
    if not REPORT_MD.exists():
        return [f"Missing markdown report: {REPORT_MD}"]
    snap = json.loads(SNAPSHOT_JSON.read_text(encoding="utf-8"))
    v3 = snap.get("v3_rescue_score") or {}
    ls = v3.get("live_score") or {}
    if len(snap.get("per_etf") or []) < 21:
        errs.append(f"Expected >=21 official-share ETFs, got {len(snap.get('per_etf') or [])}")
    if len(v3.get("dim1_core10") or []) != 10:
        errs.append(f"Expected 10 core ETFs, got {len(v3.get('dim1_core10') or [])}")
    if len(v3.get("dim2_hw16_rows") or []) != 16:
        errs.append(f"Expected 16 heavyweights, got {len(v3.get('dim2_hw16_rows') or [])}")
    if len(v3.get("dim3_futures") or {}) != 4:
        errs.append(f"Expected 4 futures contracts, got {len(v3.get('dim3_futures') or {})}")
    if not (0 <= int(ls.get("score", -1)) <= 100):
        errs.append(f"Invalid V3 live score: {ls.get('score')}")
    md_txt = REPORT_MD.read_text(encoding="utf-8")
    for code in ("510300", "588000", "159922", "560170", "601398", "IF0"):
        if code not in md_txt:
            errs.append(f"Missing key symbol {code} in {REPORT_MD.name}")
    return errs


def run_minute_timeline() -> None:
    """Fetch 1-minute turnover for ALL 22 National-Team ETFs + 4 broad indices and print exact pull/burst timeline."""
    etf22 = [(("sh" if v[1] == "SSE" else "sz") + c, c, v[0], v[3]) for c, v in ETFS.items()]
    etf22.append(("sh588000", "588000", "华夏科创50", "T2"))
    idx_syms = [("sh000001", "上证"), ("sh000300", "沪深300"), ("sh000852", "中证1000"), ("sh000688", "科创50")]
    all_syms = [x[0] for x in etf22] + [x[0] for x in idx_syms]
    with ThreadPoolExecutor(max_workers=20) as ex:
        res = {s: f.result() for s, f in {s: ex.submit(_fetch_1m_bars, s) for s in all_syms}.items()}

    # Build minute -> {tot, t1, t2, t3, by_etf}
    mins_map: dict[str, dict] = {}
    for sym, code, nm, team in etf22:
        _, _, rows = res.get(sym, (sym, 0.0, []))
        short_nm = nm.replace("ETF", "").replace("沪深", "").replace("中证", "")
        for hh, _, amt in rows:
            if hh < "0930":
                continue
            b = mins_map.setdefault(hh, {"tot": 0.0, "T1": 0.0, "T2": 0.0, "T3": 0.0, "items": []})
            yi = amt / 1e8
            b["tot"] += yi
            b[team] += yi
            b["items"].append((yi, f"{short_nm}({code})"))

    idx_pct: dict[str, dict[str, float]] = {}
    for sym, nm in idx_syms:
        _, pc, rows = res.get(sym, (sym, 0.0, []))
        idx_pct[nm] = {hh: ((px / pc - 1.0) * 100.0 if pc > 0 else 0.0) for hh, px, _ in rows}

    all_hh = sorted(mins_map.keys())
    if not all_hh:
        print("[ERR] No 1m bars fetched.")
        return
    tots_ex_open = [mins_map[h]["tot"] for h in all_hh if h > "0935"]
    med_1m = sorted(tots_ex_open)[len(tots_ex_open) // 2] if tots_ex_open else 1.0
    print(f"=== 22只国家队宽基ETF 逐分钟成交监测 (09:30 至 {all_hh[-1][:2]}:{all_hh[-1][2:]}, 共{len(all_hh)}分钟, 盘中单分钟中位={med_1m:.2f}亿) ===")

    # 1. Print 5-minute buckets
    print("\n--- 按5分钟汇总（全天节奏） ---")
    print("时段        | 22池合计 | 一队   | 二队   | 倍数  | 上证期末  | 1000期末  | 科创50期末 | 该5分钟头号买盘")
    buckets: dict[str, list[str]] = {}
    for h in all_hh:
        mm = int(h[:2]) * 60 + int(h[2:])
        b_mm = (mm // 5) * 5
        bk = f"{b_mm//60:02d}:{b_mm%60:02d}"
        buckets.setdefault(bk, []).append(h)
    med_5m = med_1m * 5.0
    for bk, hs in sorted(buckets.items()):
        s_tot = sum(mins_map[h]["tot"] for h in hs)
        s_t1 = sum(mins_map[h]["T1"] for h in hs)
        s_t2 = sum(mins_map[h]["T2"] for h in hs)
        mult = s_tot / med_5m if med_5m > 0 else 0.0
        agg_etf: dict[str, float] = {}
        for h in hs:
            for yi, lbl in mins_map[h]["items"]:
                agg_etf[lbl] = agg_etf.get(lbl, 0.0) + yi
        top2 = sorted(agg_etf.items(), key=lambda x: -x[1])[:2]
        top_s = " + ".join(f"{k}:{v:.1f}亿" for k, v in top2)
        h_last = hs[-1]
        sh_p = idx_pct["上证"].get(h_last, 0.0)
        c1k_p = idx_pct["中证1000"].get(h_last, 0.0)
        kc_p = idx_pct["科创50"].get(h_last, 0.0)
        flag = " ★爆量" if (mult >= 1.8 and bk > "09:35") else ""
        print(f"{bk}-{h_last[:2]}:{h_last[2:]} | {s_tot:6.2f}亿 | {s_t1:5.2f} | {s_t2:5.2f} | {mult:4.1f}x | {sh_p:+7.2f}% | {c1k_p:+7.2f}% | {kc_p:+8.2f}% | {top_s}{flag}")

    # 2. Print top single-minute spikes (after 09:35, >= 2.0x median or >= 3.5亿)
    print("\n--- 盘中单分钟异动尖峰（剔除09:30至09:35开盘撮合，按时间排序，>=2.0x中位或>=3.5亿） ---")
    print("分钟  | 22池1m  | 一队  | 二队  | 倍数  | 上证1m变化 | 科创1m变化 | 当分钟前3放量ETF")
    for idx_h, h in enumerate(all_hh):
        if h <= "0935":
            continue
        b = mins_map[h]
        mult = b["tot"] / med_1m if med_1m > 0 else 0.0
        if mult >= 2.0 or b["tot"] >= 3.5:
            prev_h = all_hh[idx_h - 1] if idx_h > 0 else h
            d_sh = idx_pct["上证"].get(h, 0.0) - idx_pct["上证"].get(prev_h, 0.0)
            d_kc = idx_pct["科创50"].get(h, 0.0) - idx_pct["科创50"].get(prev_h, 0.0)
            top3 = sorted(b["items"], key=lambda x: -x[0])[:3]
            t3_s = " / ".join(f"{lbl}:{yi:.2f}亿" for yi, lbl in top3)
            print(f"{h[:2]}:{h[2:]} | {b['tot']:6.2f}亿 | {b['T1']:5.2f} | {b['T2']:5.2f} | {mult:4.1f}x | {d_sh:+8.2f}% | {d_kc:+8.2f}% | {t3_s}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Standardized National Team Rescue Monitor (22 ETFs + 16 HWs + Futures + Redemption)")
    ap.add_argument("--recent", type=int, default=10, help="Trailing trading days to include in flow table (default: 10)")
    ap.add_argument("--json", action="store_true", help="Print JSON snapshot instead of Markdown report")
    ap.add_argument("--raw", action="store_true", help="Print legacy verbose terminal report")
    ap.add_argument("--timeline", action="store_true", help="Print 22-ETF minute-by-minute and 5-minute intraday rescue timeline")
    ap.add_argument("--verify-only", action="store_true", help="Validate latest generated snapshot & markdown without refetching")
    args = ap.parse_args()

    if args.timeline:
        run_minute_timeline()
        return 0

    if not args.verify_only:
        run_monitor(recent_n=args.recent, today_only=True, md_mode=(not args.raw and not args.json))
    errs = _verify_outputs()
    if errs:
        print("[RESCUE_MONITOR_VERIFY_FAIL] " + "; ".join(errs), file=sys.stderr)
        return 2
    if args.json:
        print(SNAPSHOT_JSON.read_text(encoding="utf-8"))
    elif args.verify_only:
        snap = json.loads(SNAPSHOT_JSON.read_text(encoding="utf-8"))
        ls = snap["v3_rescue_score"]["live_score"]
        print(f"[RESCUE_MONITOR_VERIFY_OK] run_at={snap.get('run_at')} score={ls['score']}/100 ({ls['tier']}) md={REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-valuation A-share tape + catalyst probe for astock2.

Physically omits PE/PB/PS/EPS/ROE/profit fields so financial valuation metrics
never enter the LLM context during A-share track/stock analysis.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

REPO_ROOT = "/Users/huaichuaibeimeng/claude-projects"
POOLS_PATH = os.path.join(REPO_ROOT, "sim-portfolio/data/mainline_master/l3_core_pools_latest.json")
ZSXQ_PATH = os.path.join(REPO_ROOT, "sim-portfolio/data/zsxq_unified_ssot_pit.parquet")


def _pref(code: str) -> str:
    c = code.strip().lstrip("shszbjSHSZBJ")
    if c.startswith(("92", "4", "8")):
        return f"bj{c}"
    return ("sh" if c.startswith(("5", "6", "9")) else "sz") + c


def _load_pool_index() -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], dict[str, list[str]]]:
    with open(POOLS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    by_code: dict[str, dict[str, Any]] = {}
    by_seg: dict[str, list[str]] = {}
    by_l1: dict[str, list[str]] = {}
    for l1, segs in data.get("l1_segments", {}).items():
        l1_codes: list[str] = []
        for g in segs:
            seg = g.get("seg", "")
            notes = g.get("biz_notes", {})
            codes = [str(c) for c in g.get("codes", [])]
            by_seg[seg] = codes
            l1_codes.extend(codes)
            for c in codes:
                if c not in by_code:
                    by_code[c] = {"l1": l1, "seg": seg, "note": notes.get(c, "")}
                elif seg not in by_code[c]["seg"]:
                    by_code[c]["seg"] += f"+{seg}"
        by_l1[l1] = list(dict.fromkeys(l1_codes))
    return by_code, by_seg, by_l1


def _fetch_quotes_no_val(codes: list[str]) -> list[dict[str, Any]]:
    """Fetch pure price/open/amount/mcap via Tencent API. Deliberately ignores PE(39)/PB(46)."""
    rows: list[dict[str, Any]] = []
    for i in range(0, len(codes), 50):
        batch = codes[i : i + 50]
        q_str = ",".join(_pref(c) for c in batch)
        req = urllib.request.Request(f"https://qt.gtimg.cn/q={q_str}", headers={"User-Agent": "Mozilla/5.0"})
        txt = urllib.request.urlopen(req, timeout=10).read().decode("gbk", errors="ignore")
        for line in txt.strip().splitlines():
            p = line.split("~")
            if len(p) < 46:
                continue
            prev_c = float(p[4] or 0)
            op = float(p[5] or 0)
            rows.append({
                "code": p[2],
                "name": p[1],
                "close": float(p[3] or 0),
                "op_chg": (op / prev_c - 1) * 100 if prev_c > 0 else 0.0,
                "chg": float(p[32] or 0),
                "amt_yi": float(p[37] or 0) / 1e4,
                "mcap_yi": float(p[45] or 0),
            })
    return rows


def _enrich_kline_and_auction(rows: list[dict[str, Any]], with_auction: bool = False) -> None:
    for r in rows:
        sc = _pref(r["code"])
        r["ret_2d_pre"] = r["ret_5d_pre"] = r["vr"] = 0.0
        r["amt_930_yi"] = None
        try:
            u = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sc},day,,,15,qfq"
            kd = json.loads(urllib.request.urlopen(u, timeout=6).read().decode("utf-8"))
            kl = kd["data"][sc].get("qfqday") or kd["data"][sc].get("day") or []
            if len(kl) >= 7:
                c_prev = float(kl[-2][2])
                c_3 = float(kl[-4][2])
                c_6 = float(kl[-7][2])
                r["ret_2d_pre"] = (c_prev / c_3 - 1) * 100 if c_3 > 0 else 0.0
                r["ret_5d_pre"] = (c_prev / c_6 - 1) * 100 if c_6 > 0 else 0.0
                vols = [float(x[5]) for x in kl[-7:-2]]
                avg_v = sum(vols) / len(vols) if vols else 0.0
                r["vr"] = float(kl[-1][5]) / avg_v if avg_v > 0 else 0.0
        except Exception:
            pass
        if with_auction:
            try:
                um = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={sc}"
                md = json.loads(urllib.request.urlopen(um, timeout=6).read().decode("utf-8"))
                mins = md["data"][sc]["data"]["data"]
                if mins:
                    parts = mins[0].split()
                    if len(parts) > 3:
                        r["amt_930_yi"] = float(parts[3]) / 1e8
            except Exception:
                pass


def _enrich_zsxq(rows: list[dict[str, Any]], days: int = 3) -> None:
    if not os.path.exists(ZSXQ_PATH) or not rows:
        return
    df_z = pd.read_parquet(ZSXQ_PATH, columns=["date", "parsed_time", "full_clean_text"])
    max_dt = str(df_z["date"].max())
    cut_dt = (datetime.strptime(max_dt, "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")
    sub = df_z[df_z["date"] >= cut_dt]
    texts = sub["full_clean_text"].astype(str)
    pre_cut = f"{max_dt} 09:25"
    pre_texts = sub[sub["parsed_time"].astype(str) <= pre_cut]["full_clean_text"].astype(str)
    for r in rows:
        nm = r["name"]
        r["zs_pre"] = int(pre_texts.str.contains(nm, na=False, regex=False).sum())
        r["zs_all"] = int(texts.str.contains(nm, na=False, regex=False).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-valuation A-share tape + catalyst probe")
    ap.add_argument("--codes", help="Comma-separated 6-digit codes")
    ap.add_argument("--pool", help="Exact or substring L3 pool name")
    ap.add_argument("--l1", help="Exact or substring L1 sector name")
    ap.add_argument("--sort", choices=["amt", "op_chg", "chg", "zs_pre"], default="amt")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--auction", action="store_true", help="Include 09:30 opening turnover")
    ap.add_argument("--no-kline", action="store_true")
    args = ap.parse_args()

    by_code, by_seg, by_l1 = _load_pool_index()
    target_codes: list[str] = []
    if args.codes:
        target_codes = [c.strip().lstrip("shszbjSHSZBJ") for c in args.codes.split(",") if c.strip()]
    elif args.pool:
        for seg, cs in by_seg.items():
            if args.pool in seg:
                target_codes.extend(cs)
    elif args.l1:
        for l1, cs in by_l1.items():
            if args.l1 in l1:
                target_codes.extend(cs)
    target_codes = list(dict.fromkeys(target_codes))
    if not target_codes:
        raise SystemExit("No matching codes found. Use --codes / --pool / --l1.")

    rows = _fetch_quotes_no_val(target_codes)
    _enrich_zsxq(rows)
    sort_key = {"amt": "amt_yi", "op_chg": "op_chg", "chg": "chg", "zs_pre": "zs_pre"}[args.sort]
    rows.sort(key=lambda x: x.get(sort_key, 0), reverse=True)
    top_rows = rows[: args.top]
    if not args.no_kline:
        _enrich_kline_and_auction(top_rows, with_auction=args.auction)

    print("代码   名称   | 前2日  前5日  | 今开    今收   | 成交额  量比  总市值 | 0930额 | 星球(盘前/3日) | 细分池")
    for r in top_rows:
        meta = by_code.get(r["code"], {})
        a930 = f"{r['amt_930_yi']:4.2f}亿" if r.get("amt_930_yi") is not None else "  -   "
        print(
            f"{r['code']} {r['name']:5s} | {r.get('ret_2d_pre',0):+5.1f}% {r.get('ret_5d_pre',0):+5.1f}% "
            f"| {r['op_chg']:+6.2f}% {r['chg']:+6.2f}% | {r['amt_yi']:5.1f}亿 {r.get('vr',0):4.2f}x {r['mcap_yi']:5.0f}亿 "
            f"| {a930} | {r.get('zs_pre',0):2d}/{r.get('zs_all',0):2d}        | {meta.get('seg','-')}"
        )


if __name__ == "__main__":
    main()

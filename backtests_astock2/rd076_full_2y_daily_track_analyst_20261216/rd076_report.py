#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rd076_report.py — Build full-2Y summary JSON and concise markdown report."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from rd076_eval import _continuity_buckets, eval_pool_peak, summarize_with_tiers


def evaluate_and_save(store: Any, dates: list[str], cache: dict[str, dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    d2i = {dt: i for i, dt in enumerate(store.cal)}
    tid2k = {p["id"]: i for i, p in enumerate(store.pools)}
    tid2info = {p["id"]: p for p in store.pools}
    rows: list[dict[str, Any]] = []
    for dt in dates:
        if dt not in cache:
            continue
        ti = d2i[dt]
        avail = len(store.cal) - 1 - ti
        parsed = cache[dt]["parsed"]
        bull_rows, avoid_rows = [], []
        for lid in parsed.get("bullish_tracks", []):
            if lid not in tid2k or avail <= 0:
                continue
            g15, d15, gap = eval_pool_peak(store, ti, tid2k[lid], min(15, avail))
            info = tid2info[lid]
            bull_rows.append({
                "tid": lid, "l1": info["l1"], "name": info["l3"],
                "open_max15": g15 if avail >= 15 else None, "peak_day15": d15 if avail >= 15 else None,
                "open_max_avail": g15, "peak_day_avail": d15, "t1_gap": gap,
            })
        for lid in parsed.get("avoid_tracks", []):
            if lid not in tid2k or avail <= 0:
                continue
            g15, d15, gap = eval_pool_peak(store, ti, tid2k[lid], min(15, avail))
            info = tid2info[lid]
            avoid_rows.append({
                "tid": lid, "l1": info["l1"], "name": info["l3"],
                "open_max15": g15 if avail >= 15 else None, "peak_day15": d15 if avail >= 15 else None,
            })
        # Random 221 baseline on full-15d dates
        r_med, r_mean = None, None
        if avail >= 15:
            r_vals = [eval_pool_peak(store, ti, k, 15)[0] for k in range(len(store.pools))]
            r_mean = round(float(np.mean(r_vals)), 2)
            r_med = round(float(np.median(r_vals)), 2)
        rows.append({
            "trade_date": dt, "avail_days": int(avail),
            "bullish": bull_rows, "avoid": avoid_rows,
            "rand221_mean15": r_mean, "rand221_med15": r_med,
        })

    full = [r for r in rows if r["avail_days"] >= 15]
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        top1 = [(r["bullish"][0]["open_max15"], r["bullish"][0]["peak_day15"]) for r in sub if r["bullish"]]
        top3 = [(b["open_max15"], b["peak_day15"]) for r in sub for b in r["bullish"]]
        best3 = [max(((b["open_max15"], b["peak_day15"]) for b in r["bullish"]), key=lambda x: x[0]) for r in sub if r["bullish"]]
        avd = [(a["open_max15"], a["peak_day15"]) for r in sub for a in r["avoid"]]
        rand_m = round(statistics.mean(r["rand221_mean15"] for r in sub if r["rand221_mean15"] is not None), 2) if sub else None
        return {
            "days": len(sub), "rand221_mean": rand_m,
            "top1": summarize_with_tiers(top1), "all_top3": summarize_with_tiers(top3),
            "best_of_top3": summarize_with_tiers(best3), "avoid": summarize_with_tiers(avd),
        }

    zs_full = [r for r in full if r["trade_date"] >= "2025-02-13"]
    summary = {
        "project": "RD076_full_2y_daily_track_analyst",
        "total_dates_target": len(dates),
        "completed_dates": len(rows),
        "full_15d_dates": len(full),
        "zsxq_full_15d_dates": len(zs_full),
        "windows": {
            "zsxq_full15": _agg(zs_full),
            "all_2y_full15": _agg(full),
            "y2025_zsxq": _agg([r for r in zs_full if r["trade_date"].startswith("2025")]),
            "y2026_full15": _agg([r for r in zs_full if r["trade_date"].startswith("2026")]),
        },
        "continuity_zsxq_exact_l3": _continuity_buckets(zs_full, "tid"),
        "continuity_zsxq_same_l1": _continuity_buckets(zs_full, "l1"),
        "continuity_exact_l3": _continuity_buckets(full, "tid"),
        "continuity_same_l1": _continuity_buckets(full, "l1"),
        "daily_rows": rows,
    }
    (out_dir / "rd076_full_2y_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_md(summary, out_dir / "rd076_full_2y_report.md")
    return summary


def _fmt_row(name: str, st: dict[str, Any]) -> str:
    a = st["all"]
    if a["n"] == 0:
        return f"| {name} | 0 | N/A | N/A | N/A |"
    return f"| {name} | {a['n']} | {a['mean']:+.2f}% | {a['med']:+.2f}% | 第{a['day_mean']}天(中位第{a['day_med']}天) |"


def _write_md(s: dict[str, Any], path: Path) -> None:
    lines = [
        f"# RD076 有知识星球全量逐日回测报告（2025/02/13 至 2026/11/23 满 15 日全量 {s['zsxq_full_15d_dates']} 天）",
        "", "## 一、有知识星球全量 433 天三档拆解（次日开盘买后 15 日内最高）",
        "| 组别 | 样本数 | 平均涨幅 | 中位涨幅 | 见顶时间 |", "|---|---:|---:|---:|---|",
    ]
    w = s["windows"]["zsxq_full15"]
    for lbl, key in (("首推第1名", "top1"), ("全部前3", "all_top3"), ("前3最优", "best_of_top3"), ("回避池", "avoid")):
        lines.append(_fmt_row(lbl, w[key]))
        for tk, tl in (("lt5", "  没涨到5%"), ("b5_10", "  涨5%至10%"), ("ge10", "  涨超10%")):
            t = w[key]["tiers"][tk]
            if t["n"]:
                lines.append(f"| {tl} ({t['pct']}%) | {t['n']} | {t['mean']:+.2f}% | {t['med']:+.2f}% | 第{t['day_mean']}天(中位第{t['day_med']}天) |")
    lines += ["", "## 二、有知识星球 433 天连续进前二拆解（同细分 vs 相似板块合并）", "| 组别 | 样本数 | 平均涨幅 | 中位涨幅 | 见顶时间 |", "|---|---:|---:|---:|---|"]
    for prefix, ckey in (("同细分", "continuity_zsxq_exact_l3"), ("相似合并", "continuity_zsxq_same_l1")):
        c = s[ckey]
        for k, nm in (("d1_first", "今天刚进前二"), ("d2_all", "刚连第2天总计"), ("d2_2to1", "刚连第2天·昨2升今1"), ("d2_1to1", "刚连第2天·连两天第1"), ("d3_plus", "已连3天+"), ("cnt4_ge3", "4天内>=3次"), ("any_2to1", "全部昨2升今1")):
            lines.append(_fmt_row(f"{prefix}·{nm}", c[k]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

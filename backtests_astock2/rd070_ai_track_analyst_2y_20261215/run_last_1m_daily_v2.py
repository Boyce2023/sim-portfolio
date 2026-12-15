#!/usr/bin/env python3
"""Run RD070 V2 blind AI track analyst on EVERY trading day of past 1 month (2026-11-16..2026-12-14)."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import run_ai_analyst_2y_v2_replay as r2

MR_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet")
OUT_MD = THIS_DIR / "last_1m_daily_v2_report.md"
OUT_JSON = THIS_DIR / "last_1m_daily_v2_summary.json"


def main() -> None:
    mr = pd.read_parquet(MR_PQ, columns=["trade_date", "theme_layer", "theme_id", "theme_r1"])
    mr = mr[mr["theme_layer"] == "SUB_THEME"].copy()
    mr["d"] = mr["trade_date"].astype(str).str[:10]
    mr = mr[mr["d"] >= "2026-11-01"].copy()
    all_dates = sorted(mr["d"].unique())
    m1_dates = [d for d in all_dates if "2026-11-16" <= d <= "2026-12-14"]
    targets = [(d, f"#M1_{i:02d}", "daily_1m") for i, d in enumerate(m1_dates, 1)]

    packets = r2.build_or_load_packets_v2(targets, rebuild=False)
    cache = r2.run_analyst_batch_v2(packets, m1_dates, workers=3)

    # Build realized return matrix up to 2026-12-14 (strictly observed data only)
    d2i = {d: i for i, d in enumerate(all_dates)}
    tids = sorted(mr["theme_id"].unique())
    t2j = {t: j for j, t in enumerate(tids)}
    R = np.full((len(all_dates), len(tids)), np.nan, dtype=np.float64)
    R[mr["d"].map(d2i).to_numpy(), mr["theme_id"].map(t2j).to_numpy()] = mr["theme_r1"].to_numpy(np.float64)

    rows = []
    for d in m1_dates:
        rec = cache.get(d)
        if not rec or not rec.get("parsed"):
            rows.append({"trade_date": d, "error": "missing"})
            continue
        p = rec["parsed"]
        ti = d2i[d]
        avail = len(all_dates) - 1 - ti  # future trading days available up to 2026-12-14

        def eval_tid(tid: str) -> dict:
            j = t2j.get(tid)
            if j is None or avail <= 0:
                return {"tid": tid, "name": r2.SUB_NAME_MAP.get(tid, tid), "avail": avail, "max7": None, "max10": None, "max15": None, "max_avail": None}
            seg = np.nan_to_num(R[ti + 1 : min(ti + 16, len(all_dates)), j], nan=0.0)
            cum = (np.cumprod(1.0 + seg) - 1.0) * 100.0
            return {
                "tid": tid,
                "name": r2.SUB_NAME_MAP.get(tid, tid),
                "avail": int(avail),
                "max7": round(float(np.max(cum[:7])), 2) if avail >= 7 else None,
                "max10": round(float(np.max(cum[:10])), 2) if avail >= 10 else None,
                "max15": round(float(np.max(cum[:15])), 2) if avail >= 15 else None,
                "max_avail": round(float(np.max(cum)), 2),
                "end_avail": round(float(cum[-1]), 2),
            }

        bulls = [eval_tid(t) for t in p["bullish_tracks"]]
        avoids = [eval_tid(t) for t in p["avoid_tracks"]]
        # Random 60 average over same avail window
        rand_max = None
        if avail > 0:
            seg_all = np.nan_to_num(R[ti + 1 : min(ti + 16, len(all_dates)), :], nan=0.0)
            cum_all = (np.cumprod(1.0 + seg_all, axis=0) - 1.0) * 100.0
            rand_max = round(float(np.nanmean(np.max(cum_all, axis=0))), 2)
        rows.append({
            "trade_date": d,
            "avail_days": int(avail),
            "core_contradiction": p.get("core_contradiction", ""),
            "bullish": bulls,
            "avoid": avoids,
            "rand_max_avail": rand_max,
            "next_day_anchor": p.get("next_day_anchor", ""),
        })

    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# 过去 1 个月每日纯 AI 赛道报告 V2 逐日答案（2026-11-16 至 2026-12-14）\n"]
    md.append("| 交易日 | 可观测天数 | 第1名赛道(最大涨幅) | 第2名赛道(最大涨幅) | 第3名赛道(最大涨幅) | 回避赛道(均最大) | 全A60随机 | 核心矛盾 |")
    md.append("|---|---:|---|---|---|---|---:|---|")
    for r in rows:
        if "error" in r:
            md.append(f"| {r['trade_date']} | - | ERROR | - | - | - | - | - |")
            continue
        av = r["avail_days"]
        def fmt(b):
            if av <= 0:
                return f"{b['name']}(今起待验)"
            v = b["max15"] if av >= 15 else b["max_avail"]
            tag = "15d" if av >= 15 else f"{av}d"
            return f"{b['name']}({tag}最大{v:+.2f}%)"
        b_cols = [fmt(r["bullish"][k]) if k < len(r["bullish"]) else "-" for k in range(3)]
        av_vals = [a["max15"] if av >= 15 else a["max_avail"] for a in r["avoid"] if (a["max15"] is not None or a["max_avail"] is not None)]
        av_str = "/".join(a["name"] for a in r["avoid"]) + (f"({np.mean(av_vals):+.2f}%)" if av_vals else "")
        rnd = f"{r['rand_max_avail']:+.2f}%" if r["rand_max_avail"] is not None else "-"
        cc = r["core_contradiction"].replace("|", "，")[:55]
        md.append(f"| {r['trade_date']} | {av} | {b_cols[0]} | {b_cols[1]} | {b_cols[2]} | {av_str} | {rnd} | {cc} |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {len(rows)} daily rows to {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()

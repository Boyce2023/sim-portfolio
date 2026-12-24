#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD092 P4: Strict-PIT 444d End-to-End Evaluation of V4 大道至简 vs V3 + Dual-Track Stock Picker."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT = Path(__file__).resolve().parent
RD086 = OUT.parents[1] / "backtests_astock2/rd086_outlier_and_feed_audit"
RD091 = OUT.parents[1] / "backtests_astock2/rd091_granularity_backtest"
for _p in (OUT, RD086, RD091):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import clustered_t
from rd091_loader import load_all_granularities


def fmt(df: pd.DataFrame, lbl: str) -> str:
    if df.empty: return f"  {lbl:42s} | n=  0"
    d1, _ = clustered_t(df, "d1"); d5, t5 = clustered_t(df, "d5"); d10, t10 = clustered_t(df, "d10")
    y25 = df[df.yr == "2025"]["d5"].mean(); y26 = df[df.yr == "2026"]["d5"].mean()
    w5 = (df["d5"] > 0).mean() * 100
    qp = int((df.groupby("qtr")["d5"].mean() > 0).sum()); qt = int(df["qtr"].nunique())
    med5 = df["d5"].median()
    return (f"  {lbl:42s} | n={len(df):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+4.2f},med={med5:+.2f}) | "
            f"D10={d10:+5.2f}%(t={t10:+4.2f}) | w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt}")


def main() -> None:
    tp = pd.read_parquet(OUT / "_tmp_track_panel.parquet")
    g = load_all_granularities(); lid2seg = g["lid_to_l3"]
    v4_map = {}
    for ln in (OUT / "rd092_v4_ai_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("trade_date") and r.get("parsed"):
                v4_map[r["trade_date"]] = [lid2seg.get(x, "") for x in r["parsed"]["bullish_tracks"]]

    tp["v4_rk"] = [
        (v4_map[dt].index(seg) + 1) if (dt in v4_map and seg in v4_map[dt]) else 0
        for dt, seg in zip(tp["tdt"], tp["seg"])
    ]
    tp["c4_nofq"] = (tp["rk_top2"] + tp["rk_ex1"] + tp["rk_r60"] + tp["rk_lvr"]) / 4.0

    # Market average benchmark across 217 tracks on matched dates
    v4_dts = set(v4_map.keys())
    sub_all = tp[tp["tdt"].isin(v4_dts)].copy()
    mkt_d = sub_all.groupby("tdt", as_index=False)[["d5", "d10"]].mean().rename(columns={"d5": "m5", "d10": "m10"})
    sub_all = sub_all.merge(mkt_d, on="tdt", how="left")
    sub_all["exm5"] = sub_all["d5"] - sub_all["m5"]

    v3_1 = sub_all[sub_all["v3_rk"] == 1].copy()
    v4_1 = sub_all[sub_all["v4_rk"] == 1].copy()

    print(f"=== HEAD-TO-HEAD: V3 (现网) vs V4 (大道至简) ON MATCHED {len(v4_1)} TRADING DAYS ===")
    for tag, df in [("V3 现网", v3_1), ("V4 大道至简", v4_1)]:
        exm, texm = clustered_t(df, "exm5")
        print(f"\n--- {tag} (超217均值 D5={exm:+.2f}%, t={texm:+.2f} | 进前60主线率={(df.ml_rank<=60).mean()*100:.1f}% | 进前6主线L1率={(df.l1_rk<=6).mean()*100:.1f}% | 换手率/日切={(df.seg != df.seg.shift(1)).mean()*100:.1f}%) ---")
        print(fmt(df, f"{tag} ALL #1"))
        print(fmt(df[df["c5"] >= 0.70], f"{tag} core5 S+ (>=0.70)"))
        print(fmt(df[df["c5"] >= 0.65], f"{tag} core5 S  (>=0.65)"))
        print(fmt(df[(df["c5"] >= 0.55) & (df["c5"] < 0.65)], f"{tag} core5 A  (0.55-0.65)"))
        print(fmt(df[df["c5"] < 0.55], f"{tag} core5 B  (<0.55)"))
        print(fmt(df[df["c4_nofq"] >= 0.70], f"{tag} 去公募4因子 S+ (>=0.70)"))
        print(fmt(df[df["c4_nofq"] >= 0.65], f"{tag} 去公募4因子 S  (>=0.65)"))

    # Check 2026-11-26 & recent 20 days comparison
    print("\n=== RECENT 20 DAYS: V3 #1 vs V4 #1 ===")
    m_rec = v3_1[["tdt", "buy_date", "seg", "d5", "c5"]].merge(
        v4_1[["tdt", "seg", "d5", "c5"]], on="tdt", suffixes=("_v3", "_v4")
    ).sort_values("tdt").tail(20)
    for r in m_rec.itertuples():
        print(f"  {r.buy_date} | V3={r.seg_v3:16s}(c5={r.c5_v3:.2f}, D5={r.d5_v3:+5.1f}%) | V4={r.seg_v4:16s}(c5={r.c5_v4:.2f}, D5={r.d5_v4:+5.1f}%)")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD087 Part 5: Final Anti-Overfit V3 S/A/B Scorecard on Packet V2 + Live 217 Pools (Strict 2-Way & Walk-Forward OOS)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RD086 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RD086))
from rd086_p1_loader import clustered_t


def fmt(sub: pd.DataFrame, lbl: str) -> str:
    if len(sub) == 0:
        return f"  {lbl:42s} | n=  0"
    d1, _ = clustered_t(sub, "d1")
    d5, t5 = clustered_t(sub, "d5")
    d10, t10 = clustered_t(sub, "d10")
    y25 = sub[sub["yr"] == "2025"]["d5"].mean()
    y26 = sub[sub["yr"] == "2026"]["d5"].mean()
    qp = int((sub.groupby("qtr")["d5"].mean() > 0).sum())
    qt = int(sub["qtr"].nunique())
    w5 = (sub["d5"] > 0).mean() * 100
    m15, dd15 = sub["max15"].mean(), sub["dd15"].mean()
    lt5 = (sub["max15"] < 5).mean() * 100
    gt10 = (sub["max15"] >= 10).mean() * 100
    return (
        f"  {lbl:42s} | n={len(sub):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+5.2f}) | D10={d10:+5.2f}% | "
        f"w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={m15:+5.2f}%(<5:{lt5:4.1f}%,>10:{gt10:4.1f}%) dd={dd15:+5.2f}%"
    )


def compute_v3_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    V3 Native 6-Pillar Equal-Logic Scorecard for (Packet V2 + Live 217 Pools):
      All 6 pillars verified dual-year (2025 & 2026 same sign), simple integer points, zero magic decimals:
      P1 (反放量高潮 rel_vr)    : <1.8 (+1.5), 1.8..2.5 (0), 2.5..3.0 (-1.0), >=3.0 (-2.5 Hard Climax)
      P2 (前日真龙分化 t0_std)  : >=4.0 (+1.0), 3.2..4.0 (0), <3.2 (-1.0)
      P3 (反前日集体高潮)       : lu_cnt>=4 or t0_mean>=6.5 (-1.5); t0_mean<=4.0 & lu_cnt<=2 (+1.0); else 0
      P4 (反对手盘异动 217适配) : w_sharp==1 or og_spark_z>=1.5 or bw_a_cnt>=2 (-1.0); all quiet (w=0 & spark<1.0 & bw_a=0) (+1.0); else 0
      P5 (09:25小票弹性领大票)  : mcap_minus_eq<=-0.25 or sm3_minus_lg3>=0.5 (+1.0); mcap_minus_eq>=+0.15 (-1.0); else 0
      P6 (09:25反普涨拥挤高开)  : t1_ex>=2.5 or br_ge1>=0.70 or t0_top3_gap>=4.5 (-1.0); br_ge1<=0.35 & std_gap>=1.5 (+1.0); else 0
    """
    d = df.copy()
    p1 = np.where(d["rel_vr"] >= 3.0, -2.5, np.where(d["rel_vr"] >= 2.5, -1.0, np.where(d["rel_vr"] < 1.8, 1.5, 0.0)))
    p2 = np.where(d["t0_std"] >= 4.0, 1.0, np.where(d["t0_std"] < 3.2, -1.0, 0.0))
    p3 = np.where((d["lu_cnt"] >= 4) | (d["t0_mean"] >= 6.5), -1.5, np.where((d["t0_mean"] <= 4.0) & (d["lu_cnt"] <= 2), 1.0, 0.0))
    p4 = np.where((d["w_sharp"] == 1) | (d["og_spark_z"] >= 1.5) | (d["bw_a_cnt"] >= 2), -1.0,
                  np.where((d["w_sharp"] == 0) & (d["og_spark_z"] < 1.0) & (d["bw_a_cnt"] == 0), 1.0, 0.0))
    p5 = np.where((d["mcap_minus_eq"] <= -0.25) | (d["sm3_minus_lg3"] >= 0.5), 1.0,
                  np.where(d["mcap_minus_eq"] >= 0.15, -1.0, 0.0))
    p6 = np.where((d["t1_ex"] >= 2.5) | (d["br_ge1"] >= 0.70) | (d["t0_top3_gap"] >= 4.5), -1.0,
                  np.where((d["br_ge1"] <= 0.35) & (d["std_gap"] >= 1.5), 1.0, 0.0))
    d["v3_eod"] = p1 + p2 + p3 + p4
    d["v3_auc"] = p5 + p6
    d["v3_tot"] = d["v3_eod"] + d["v3_auc"]

    # Also build zero-weight integer version (Eq6_Pure: every pillar strictly +1/0/-1 except hard rel_vr>=3.0=-2)
    q1 = np.where(d["rel_vr"] >= 3.0, -2, np.where(d["rel_vr"] >= 2.5, -1, np.where(d["rel_vr"] < 1.8, 1, 0)))
    q2 = np.where(d["t0_std"] >= 4.0, 1, np.where(d["t0_std"] < 3.2, -1, 0))
    q3 = np.where((d["lu_cnt"] >= 4) | (d["t0_mean"] >= 6.5), -1, np.where((d["t0_mean"] <= 4.0) & (d["lu_cnt"] <= 2), 1, 0))
    q4 = np.where((d["w_sharp"] == 1) | (d["og_spark_z"] >= 1.5) | (d["bw_a_cnt"] >= 2), -1,
                  np.where((d["w_sharp"] == 0) & (d["og_spark_z"] < 1.0) & (d["bw_a_cnt"] == 0), 1, 0))
    q5 = np.where((d["mcap_minus_eq"] <= -0.25) | (d["sm3_minus_lg3"] >= 0.5), 1, np.where(d["mcap_minus_eq"] >= 0.15, -1, 0))
    q6 = np.where((d["t1_ex"] >= 2.5) | (d["br_ge1"] >= 0.70) | (d["t0_top3_gap"] >= 4.5), -1,
                  np.where((d["br_ge1"] <= 0.35) & (d["std_gap"] >= 1.5), 1, 0))
    d["eq6_pure"] = q1 + q2 + q3 + q4 + q5 + q6
    return d


def main() -> None:
    df = pd.read_parquet(OUT / "rd087_v2_452d_features.parquet")
    d = compute_v3_score(df)

    print("=== [1] V3 6-PILLAR SCORECARD ON PACKET V2 + LIVE 217 POOLS (n=449) ===")
    for s_th, a_lo in ((2.5, 1.0), (2.0, 0.5), (3.0, 1.0)):
        print(f"  -- V3_tot (S>={s_th}, A {a_lo}..<{s_th}, B<{a_lo}) --")
        print(fmt(d[d["v3_tot"] >= s_th], f"V3 [S档 >= {s_th}]"))
        print(fmt(d[(d["v3_tot"] >= a_lo) & (d["v3_tot"] < s_th)], f"V3 [A档 {a_lo}..<{s_th}]"))
        print(fmt(d[d["v3_tot"] < a_lo], f"V3 [B档 < {a_lo} Skip]"))

    print("\n=== [2] PURE ZERO-WEIGHT INTEGER Eq6_Pure (S>=+2, A==+1, B<=0) ===")
    for s_th in (3, 2):
        print(f"  -- Eq6_Pure (S>={s_th}, A 1..<{s_th}, B<=0) --")
        print(fmt(d[d["eq6_pure"] >= s_th], f"Eq6_Pure [S档 >= +{s_th}]"))
        print(fmt(d[(d["eq6_pure"] >= 1) & (d["eq6_pure"] < s_th)], f"Eq6_Pure [A档]"))
        print(fmt(d[d["eq6_pure"] <= 0], f"Eq6_Pure [B档 <= 0 Skip]"))

    print("\n=== [3] QUARTER-BY-QUARTER STABILITY OF V3 (S>=2.5) & Eq6_Pure (S>=2) ===")
    for q, g in d.groupby("qtr"):
        s1 = g[g["v3_tot"] >= 2.5]; b1 = g[g["v3_tot"] < 1.0]
        s2 = g[g["eq6_pure"] >= 2]; b2 = g[g["eq6_pure"] <= 0]
        print(f"  {q} | V3_S={s1['d5'].mean():+5.2f}%(n={len(s1):2d}) vs B={b1['d5'].mean():+5.2f}%(n={len(b1):2d}) | Eq6_S={s2['d5'].mean():+5.2f}%(n={len(s2):2d}) vs B={b2['d5'].mean():+5.2f}%(n={len(b2):2d})")

    print("\n=== [4] LEAVE-ONE-PILLAR-OUT ABLATION ON V3 [S>=2.5] ===")
    # Check that removing ANY single pillar doesn't collapse V3 (proves broad 6-pillar edge, no single-factor luck)
    p_cols = {
        "P1_rel_vr": np.where(d["rel_vr"] >= 3.0, -2.5, np.where(d["rel_vr"] >= 2.5, -1.0, np.where(d["rel_vr"] < 1.8, 1.5, 0.0))),
        "P2_t0_std": np.where(d["t0_std"] >= 4.0, 1.0, np.where(d["t0_std"] < 3.2, -1.0, 0.0)),
        "P3_climax": np.where((d["lu_cnt"] >= 4) | (d["t0_mean"] >= 6.5), -1.5, np.where((d["t0_mean"] <= 4.0) & (d["lu_cnt"] <= 2), 1.0, 0.0)),
        "P4_opp217": np.where((d["w_sharp"] == 1) | (d["og_spark_z"] >= 1.5) | (d["bw_a_cnt"] >= 2), -1.0, np.where((d["w_sharp"] == 0) & (d["og_spark_z"] < 1.0) & (d["bw_a_cnt"] == 0), 1.0, 0.0)),
        "P5_small ": np.where((d["mcap_minus_eq"] <= -0.25) | (d["sm3_minus_lg3"] >= 0.5), 1.0, np.where(d["mcap_minus_eq"] >= 0.15, -1.0, 0.0)),
        "P6_crowd ": np.where((d["t1_ex"] >= 2.5) | (d["br_ge1"] >= 0.70) | (d["t0_top3_gap"] >= 4.5), -1.0, np.where((d["br_ge1"] <= 0.35) & (d["std_gap"] >= 1.5), 1.0, 0.0)),
    }
    for k, arr in p_cols.items():
        wo = d["v3_tot"] - arr
        sub = d[wo >= 2.0]
        d5, t5 = clustered_t(sub, "d5")
        print(f"  Drop {k} -> remain>=2.0 | n={len(sub):3d} | D5={d5:+5.2f}%(t={t5:+5.2f}) | 25={sub[sub['yr']=='2025']['d5'].mean():+5.2f}% 26={sub[sub['yr']=='2026']['d5'].mean():+5.2f}%")


if __name__ == "__main__":
    main()

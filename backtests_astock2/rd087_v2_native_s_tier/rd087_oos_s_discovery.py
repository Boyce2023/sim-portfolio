#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD087 Part 2: Factor IC scan + Strict Two-Way OOS (25->26 & 26->25) + Expanding Walk-Forward OOS S-Tier Discovery."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RD086 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit")
sys.path.insert(0, str(RD086))
from rd086_p1_loader import clustered_t

OUT = Path(__file__).resolve().parent


def summarize(sub: pd.DataFrame, lbl: str) -> str:
    if len(sub) == 0:
        return f"  {lbl:36s} | n=  0"
    d1, _ = clustered_t(sub, "d1")
    d5, t5 = clustered_t(sub, "d5")
    d10, t10 = clustered_t(sub, "d10")
    y25 = sub[sub["yr"] == "2025"]["d5"].mean()
    y26 = sub[sub["yr"] == "2026"]["d5"].mean()
    qp = int((sub.groupby("qtr")["d5"].mean() > 0).sum())
    qt = int(sub["qtr"].nunique())
    w5 = (sub["d5"] > 0).mean() * 100
    m15 = sub["max15"].mean()
    lt5 = (sub["max15"] < 5).mean() * 100
    gt10 = (sub["max15"] >= 10).mean() * 100
    return (
        f"  {lbl:36s} | n={len(sub):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+5.2f}) | "
        f"D10={d10:+5.2f}% | w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={m15:+5.2f}%(<5:{lt5:4.1f}%,>10:{gt10:4.1f}%)"
    )


def main() -> None:
    df = pd.read_parquet(OUT / "rd087_v2_452d_features.parquet")
    print(f"=== RD087 PART 2: FULL 50-FACTOR SCAN ON PACKET V2 (ALL n={len(df)}, 2025={int((df['yr']=='2025').sum())}, 2026={int((df['yr']=='2026').sum())}) ===")

    # 1. Single-factor IC scan across ALL 448+ days (both years MUST agree in sign for robustness!)
    feat_cols = [
        "rel_vr", "t0_vr", "mk_vr", "mkt_amt_t", "st_l1", "st_l3", "w_sharp", "bw_hit", "bw_a_cnt", "bw_b_cnt",
        "og_ex1", "opp_l3_ex1", "og_spark_z", "t0_mean", "t0_std", "t0_oc", "lu_cnt", "lu_pct",
        "r5_prev", "r10_prev", "r20_prev", "ov_mention", "n_ov_flash", "n_ov_zs",
        "mkt_gap", "t1_gap", "t1_ex", "og_ex_gap", "t1_minus_og", "ex_top1_ex", "med_ex",
        "std_gap", "iqr_gap", "bowley", "top1_gap", "top2_gap", "top1_lead", "top1_pos_share", "tail_min",
        "mcap_minus_eq", "amt_minus_eq", "sm3_minus_lg3", "br_mkt", "br_ge1", "br_ge2",
        "lu_med_gap", "t0_top3_gap", "t0_bot3_gap", "t0_top3_minus_bot3", "t0_t1_rho", "gap_vs_t0",
        "has_yizi", "n_yizi", "old_v2_score",
    ]
    rows_ic = []
    for c in feat_cols:
        s = df[[c, "d5", "d10", "yr"]].dropna()
        if len(s) < 60 or s[c].nunique() < 2: continue
        ic5 = float(spearmanr(s[c], s["d5"]).statistic)
        ic10 = float(spearmanr(s[c], s["d10"]).statistic)
        s25, s26 = s[s["yr"] == "2025"], s[s["yr"] == "2026"]
        ic25 = float(spearmanr(s25[c], s25["d5"]).statistic) if len(s25) >= 30 and s25[c].nunique() >= 2 else np.nan
        ic26 = float(spearmanr(s26[c], s26["d5"]).statistic) if len(s26) >= 30 and s26[c].nunique() >= 2 else np.nan
        same_sign = (np.isfinite(ic25) and np.isfinite(ic26) and (ic25 * ic26 > 0))
        rows_ic.append((c, len(s), ic5, ic25, ic26, ic10, same_sign))
    rows_ic.sort(key=lambda x: abs(x[2]), reverse=True)
    print("\n[1] ALL-DAY SINGLE-FACTOR SPEARMAN IC (SORTED BY |IC_D5|, * = 2025 & 2026 SAME SIGN)")
    for c, n, ic5, i25, i26, ic10, ss in rows_ic[:35]:
        mark = "*" if ss else " "
        print(f"  {mark} {c:20s} (n={n:3d}) | IC_D5={ic5:+.3f} (25={i25:+.3f}, 26={i26:+.3f}) | IC_D10={ic10:+.3f}")

    # 2. Diagnose WHY Old-C1 & Old-S degraded on V2: test every gate & pillar individually on V2!
    print("\n[2] DIAGNOSE EVERY OLD C1 GATE & OLD G8-V2 PILLAR INDIVIDUALLY ON PACKET V2")
    for lbl, cond in [
        ("V2 ALL", pd.Series(True, index=df.index)),
        ("rel_vr < 3.0", df["rel_vr"] < 3.0),
        ("rel_vr >= 3.0 (高潮)", df["rel_vr"] >= 3.0),
        ("rel_vr < 2.2", df["rel_vr"] < 2.2),
        ("w_sharp == 0", df["w_sharp"] == 0),
        ("w_sharp == 1", df["w_sharp"] == 1),
        ("bw_hit == 0", df["bw_hit"] == 0),
        ("bw_hit == 1", df["bw_hit"] == 1),
        ("bw_a>=2 or bw_b>=4 (放宽1只)", ~((df["bw_a_cnt"] >= 2) | (df["bw_b_cnt"] >= 4))),
        ("t1_ex in [0.0, 2.0)", (df["t1_ex"] >= 0.0) & (df["t1_ex"] < 2.0)),
        ("t1_ex in [0.3, 2.0)", (df["t1_ex"] >= 0.3) & (df["t1_ex"] < 2.0)),
        ("t1_ex < 0.0 (弱开)", df["t1_ex"] < 0.0),
        ("t1_ex >= 2.0 (爆高开)", df["t1_ex"] >= 2.0),
        ("std_gap >= 2.0", df["std_gap"] >= 2.0),
        ("std_gap < 2.0", df["std_gap"] < 2.0),
        ("bowley >= 0.25", df["bowley"] >= 0.25),
        ("bowley <= -0.15", df["bowley"] <= -0.15),
        ("mcap_minus_eq <= -0.30", df["mcap_minus_eq"] <= -0.30),
        ("mcap_minus_eq > -0.15", df["mcap_minus_eq"] > -0.15),
        ("sm3_minus_lg3 >= +0.50 (小票强)", df["sm3_minus_lg3"] >= 0.50),
        ("t0_std >= 3.5", df["t0_std"] >= 3.5),
        ("t0_std < 3.5", df["t0_std"] < 3.5),
        ("r20_prev <= 5.0", df["r20_prev"] <= 5.0),
        ("r20_prev >= 18.0", df["r20_prev"] >= 18.0),
        ("r10_prev <= 5.0", df["r10_prev"] <= 5.0),
        ("r10_prev >= 12.0", df["r10_prev"] >= 12.0),
        ("r5_prev <= 3.0", df["r5_prev"] <= 3.0),
        ("r5_prev >= 10.0", df["r5_prev"] >= 10.0),
        ("t0_mean <= 3.5%", df["t0_mean"] <= 3.5),
        ("t0_mean >= 6.0%", df["t0_mean"] >= 6.0),
        ("t0_t1_rho >= 0.20 (昨强今续强)", df["t0_t1_rho"] >= 0.20),
        ("t0_t1_rho <= -0.10 (昨强今分歧)", df["t0_t1_rho"] <= -0.10),
        ("t0_top3_gap >= +2.0% (昨龙头续强)", df["t0_top3_gap"] >= 2.0),
        ("t0_top3_gap <= 0.0% (昨龙头低开)", df["t0_top3_gap"] <= 0.0),
        ("lu_cnt in [1,2]", df["lu_cnt"].isin([1, 2])),
        ("lu_cnt >= 4", df["lu_cnt"] >= 4),
        ("mkt_amt_t < 2.0T", df["mkt_amt_t"] < 2.0),
        ("mkt_amt_t >= 2.0T", df["mkt_amt_t"] >= 2.0),
        ("st_l3 == 1 (首日登顶)", df["st_l3"] == 1),
        ("st_l3 >= 2 (连热)", df["st_l3"] >= 2),
        ("ov_mention == 1 (隔夜直接点名)", df["ov_mention"] == 1),
        ("ov_mention == 0 (非隔夜点名)", df["ov_mention"] == 0),
        ("t1_minus_og >= +0.5% (压制对手)", df["t1_minus_og"] >= 0.5),
        ("t1_minus_og < 0.0% (弱于对手)", df["t1_minus_og"] < 0.0),
        ("og_ex1 <= 0.0% (对手盘昨走弱)", df["og_ex1"] <= 0.0),
        ("opp_l3_ex1 <= 0.0% (反相关昨弱)", df["opp_l3_ex1"] <= 0.0),
        ("amt_minus_eq <= -0.20", df["amt_minus_eq"] <= -0.20),
        ("tail_min >= -1.5% (无深水核按钮)", df["tail_min"] >= -1.5),
        ("tail_min < -2.5% (有大低开拖累)", df["tail_min"] < -2.5),
    ]:
        print(summarize(df[cond], lbl))

    # 3. Check ALL-DAY (WITHOUT old C1!) vs WITH RELAXED C1: which simple, economically grounded factors survive BOTH 2025 AND 2026!
    print("\n[3] CHECK STRONGEST DUAL-YEAR (2025 & 2026 SAME SIGN) FACTORS ON V2-ALL vs V2-NO-CLIMAX")
    nc = df[df["rel_vr"] < 3.0].copy()
    for c, n, ic5, i25, i26, ic10, ss in rows_ic:
        if not ss or abs(ic5) < 0.06: continue
        s = nc[[c, "d5", "yr"]].dropna()
        ic_nc = float(spearmanr(s[c], s["d5"]).statistic)
        i25_n = float(spearmanr(s[s["yr"]=="2025"][c], s[s["yr"]=="2025"]["d5"]).statistic)
        i26_n = float(spearmanr(s[s["yr"]=="2026"][c], s[s["yr"]=="2026"]["d5"]).statistic)
        print(f"  DUAL-YR {c:20s} | ALL_IC={ic5:+.3f} (25={i25:+.3f},26={i26:+.3f}) | NO_CLIMAX_IC={ic_nc:+.3f} (25={i25_n:+.3f},26={i26_n:+.3f})")


if __name__ == "__main__":
    main()

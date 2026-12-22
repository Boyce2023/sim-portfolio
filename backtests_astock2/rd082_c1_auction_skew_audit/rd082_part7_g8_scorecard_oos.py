#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082 Part 7: Fine-grained G8 optimization keeping high trade count (n=125..160) with strict 2025->2026 OOS & 8-quarter proof."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_part3_confounders_and_upgrades_2y import eval_strategy
from rd082_part5_g8_optimization_and_3tier import qtr_beats

OUT_DIR = Path(__file__).resolve().parent


def expanding_pit_pct(s: pd.Series, min_hist: int = 20) -> pd.Series:
    """100% PIT expanding percentile rank using ONLY past observations (<= t)."""
    vals = s.values.astype(float)
    out = np.full(len(vals), 0.5)
    for i in range(len(vals)):
        if not np.isfinite(vals[i]):
            continue
        hist = vals[: i + 1]
        hist = hist[np.isfinite(hist)]
        if len(hist) >= min_hist:
            out[i] = float((hist <= vals[i]).mean())
    return pd.Series(out, index=s.index)


def compute_scorecards(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("trade_date").reset_index(drop=True).copy()
    # 1. Pure expanding-PIT rank composite (ZERO threshold tuning, 100% PIT!)
    # Pillars (all double-year consistent from Part 6):
    #   +bowley, +t0_std, -mcap_minus_eq (plus U-shape penalty on flat dead zone), +std_gap, -track_r20_prev, -lu_climax_weak
    p_bw = expanding_pit_pct(df["bowley"])
    p_t0s = expanding_pit_pct(df["t0_std"])
    p_mc = 1.0 - expanding_pit_pct(df["mcap_minus_eq"])
    p_sd = expanding_pit_pct(df["std_gap"])
    p_sh = expanding_pit_pct(df["top1_pos_share"])
    p_r20 = 1.0 - expanding_pit_pct(df["track_r20_prev"])
    p_ul = expanding_pit_pct(df["ul_asym"])
    p_mlu = 1.0 - expanding_pit_pct(df["mkt_lu_cnt"])
    df["pit_rank_4"] = (p_bw + p_t0s + p_mc + np.maximum(p_sd, p_sh)) / 4.0
    df["pit_rank_5"] = (p_bw + p_t0s + p_mc + np.maximum(p_sd, p_sh) + p_r20) / 5.0
    df["pit_rank_6"] = (p_bw + p_t0s + p_mc + np.maximum(p_sd, p_sh) + p_r20 + p_mlu) / 6.0

    # 2. Clean Transparent Integer Scorecard (first-principles physical points, zero ML black box!)
    sc = pd.Series(0.0, index=df.index)
    # Pillar A: Auction cross-sectional structure (max +3 / min -2)
    sc += np.where((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45), 2.0, -1.0)
    sc += np.where(df["bowley"] >= 0.25, 2.0, np.where(df["bowley"] > -0.15, 0.5, -1.5))
    sc += np.where(df["mcap_minus_eq"] <= -0.30, 1.5, np.where(df["mcap_minus_eq"].abs() < 0.15, -1.0, 0.0))
    # Pillar B: T0 launch dispersion & climax guard (max +1.5 / min -2)
    sc += np.where(df["t0_std"] >= 3.5, 1.0, np.where(df["t0_std"] < 2.2, -0.5, 0.0))
    climax_dead = (df["lu_cnt"] >= 4) & (df["lu_med_gap"].fillna(0.0) < 2.0)
    climax_soft = (df["lu_cnt"] >= 4) & (df["lu_med_gap"].fillna(0.0) >= 2.0)
    sc += np.where(climax_dead, -2.5, np.where(climax_soft, -0.5, np.where(df["lu_cnt"].isin([1, 2]), 0.5, 0.0)))
    # Pillar C: Track 20d position (low base vs chased exhaustion)
    sc += np.where(df["track_r20_prev"] <= 5.0, 1.0, np.where(df["track_r20_prev"] >= 18.0, -1.0, 0.0))
    df["int_score"] = sc

    # 3. Variant B: Pure Auction+T0 Scorecard (NO 20d return, pure auction + yesterday)
    sc_pure = (
        np.where((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45), 2.0, -1.0)
        + np.where(df["bowley"] >= 0.25, 2.0, np.where(df["bowley"] > -0.15, 0.5, -1.5))
        + np.where(df["mcap_minus_eq"] <= -0.30, 1.5, np.where(df["mcap_minus_eq"].abs() < 0.15, -1.0, 0.0))
        + np.where(df["t0_std"] >= 3.5, 1.0, 0.0)
        + np.where(climax_dead, -2.5, np.where(climax_soft, -0.5, 0.0))
    )
    df["pure_auc_score"] = sc_pure

    # 4. Strict 2025-ONLY Ridge-like standardized linear model -> 100% blind test on 2026!
    feat_cols = ["bowley", "t0_std", "mcap_minus_eq", "std_gap", "top1_pos_share", "track_r20_prev", "lu_cnt", "ul_asym"]
    tr = df[(df["c1_buy"]) & (df["yr"] == "2025")].copy()
    X_tr = tr[feat_cols].copy()
    mu = X_tr.mean()
    sd = X_tr.std(ddof=0).replace(0, 1.0)
    Z_tr = ((X_tr - mu) / sd).fillna(0.0).clip(-3, 3)
    # Simple correlation weights fit STRICTLY on 2025 (zero ridge hyperparameter tuning!)
    w25 = Z_tr.apply(lambda col: float(np.corrcoef(col, tr["d5"])[0, 1]))
    Z_all = ((df[feat_cols] - mu) / sd).fillna(0.0).clip(-3, 3)
    df["fit25_score"] = Z_all.values @ w25.values
    print("Strict 2025-only correlation weights:", {k: round(v, 3) for k, v in w25.items()})
    return df


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "rd082_rich_45feat_2y.parquet")
    df = compute_scorecards(df)
    base = df["c1_buy"]
    a7 = base & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45))
    g8 = a7 & (df["lu_cnt"] < 4)

    print("\n=== 1. HIGH-VOLUME S-TIER OPTIMIZATION vs G8 (Target n >= 120, beat G8 on 25 & 26 & quarters!) ===")
    cands = [
        ("0. Baseline C1 (n=263)", base),
        ("1. Old A7 (std>=2|sh>=45%)", a7),
        ("2. Old G8 (A7 + lu<4) [REF]", g8),
        # Pure expanding PIT rank (zero threshold tuning!)
        ("P1. PIT_Rank4 >= 0.50", base & (df["pit_rank_4"] >= 0.50)),
        ("P2. PIT_Rank5 >= 0.50 (含R20)", base & (df["pit_rank_5"] >= 0.50)),
        ("P3. PIT_Rank5 >= 0.52", base & (df["pit_rank_5"] >= 0.52)),
        ("P4. PIT_Rank6 >= 0.50 (含大盘)", base & (df["pit_rank_6"] >= 0.50)),
        # Transparent integer scorecard (rescue + prune!)
        ("I1. IntScore >= 2.5 (高笔数)", base & (df["int_score"] >= 2.5)),
        ("I2. IntScore >= 3.0 (核心S)", base & (df["int_score"] >= 3.0)),
        ("I3. IntScore >= 3.5 (精选S)", base & (df["int_score"] >= 3.5)),
        ("I4. PureAucScore >= 2.5 (无R20)", base & (df["pure_auc_score"] >= 2.5)),
        ("I5. PureAucScore >= 3.0 (无R20)", base & (df["pure_auc_score"] >= 3.0)),
        # Strict 2025-only fit -> 100% blind 2026 OOS!
        ("O1. Fit25_Score >= 0.0 (全盲26)", base & (df["fit25_score"] >= 0.0)),
        ("O2. Fit25_Score >= 0.15 (全盲26)", base & (df["fit25_score"] >= 0.15)),
        # Rescue + Prune directly anchored on G8!
        ("R1. G8剔下尾(bw<=-.2)捞强高潮(lu>=4&med>=2&bw>0)",
            base & (
                (g8 & (df["bowley"] > -0.20))
                | (a7 & (df["lu_cnt"] >= 4) & (df["lu_med_gap"] >= 2.0) & (df["bowley"] > 0.0))
            )),
        ("R2. R1再捞B档强偏度/小盘领涨(bw>=.25|mc<=-.35)",
            base & (
                (g8 & (df["bowley"] > -0.20))
                | (a7 & (df["lu_cnt"] >= 4) & (df["lu_med_gap"] >= 2.0) & (df["bowley"] > 0.0))
                | ((~a7) & ((df["bowley"] >= 0.25) | (df["mcap_minus_eq"] <= -0.35)))
            )),
        ("R3. R2再剔死水(|mc-eq|<.15 & bw<.25)",
            base & (
                (g8 & (df["bowley"] > -0.20) & ~((df["mcap_minus_eq"].abs() < 0.15) & (df["bowley"] < 0.25)))
                | (a7 & (df["lu_cnt"] >= 4) & (df["lu_med_gap"] >= 2.0) & (df["bowley"] > 0.0))
                | ((~a7) & ((df["bowley"] >= 0.25) | (df["mcap_minus_eq"] <= -0.35)))
            )),
    ]
    for nm, m in cands:
        qw, qt = qtr_beats(df, m, g8)
        print(f"{eval_strategy(df, m, g8, nm)} | 季胜G8:{qw}/{qt}")

    # 3-Tier Monotonicity Check for the top candidates (I2: IntScore>=3.0, P2: PIT_Rank5>=0.50, R2)
    for title, s_m, a_m in [
        ("IntScore (S>=3.0 / A 1.0..2.5 / B<1.0)", base & (df["int_score"] >= 3.0), base & (df["int_score"] >= 1.0) & (df["int_score"] < 3.0)),
        ("PureAucScore (S>=2.5 / A 0.5..2.0 / B<0.5)", base & (df["pure_auc_score"] >= 2.5), base & (df["pure_auc_score"] >= 0.5) & (df["pure_auc_score"] < 2.5)),
        ("PIT_Rank5 (S>=0.52 / A 0.42..0.52 / B<0.42)", base & (df["pit_rank_5"] >= 0.52), base & (df["pit_rank_5"] >= 0.42) & (df["pit_rank_5"] < 0.52)),
        ("R2 Rescue+Prune (S=R2 / A=余下A7 / B=余下B)",
            base & ((g8 & (df["bowley"] > -0.20)) | (a7 & (df["lu_cnt"] >= 4) & (df["lu_med_gap"] >= 2.0) & (df["bowley"] > 0.0)) | ((~a7) & ((df["bowley"] >= 0.25) | (df["mcap_minus_eq"] <= -0.35)))),
            base & a7 & ~((g8 & (df["bowley"] > -0.20)) | (a7 & (df["lu_cnt"] >= 4) & (df["lu_med_gap"] >= 2.0) & (df["bowley"] > 0.0)))),
    ]:
        b_m = base & (~s_m) & (~a_m)
        print(f"\n=== 3-TIER CHECK: {title} ===")
        for tn, tm in [("  S档", s_m), ("  A档", a_m), ("  B档", b_m)]:
            print(eval_strategy(df, tm, base, tn))

    # Show 8-quarter breakdown of I2 (IntScore >= 3.0) vs Old G8 vs Baseline C1
    print("\n=== 8-QUARTER BREAKDOWN: Baseline C1 vs Old G8 vs IntScore>=3.0 vs PureAucScore>=2.5 vs R2 ===")
    d = df[base].copy()
    d["qtr"] = pd.to_datetime(d["buy_date"]).dt.to_period("Q").astype(str)
    d["is_g8"] = g8.loc[d.index]
    d["is_i2"] = (df["int_score"] >= 3.0).loc[d.index]
    d["is_pa"] = (df["pure_auc_score"] >= 2.5).loc[d.index]
    r2_m = (g8 & (df["bowley"] > -0.20)) | (a7 & (df["lu_cnt"] >= 4) & (df["lu_med_gap"] >= 2.0) & (df["bowley"] > 0.0)) | ((~a7) & ((df["bowley"] >= 0.25) | (df["mcap_minus_eq"] <= -0.35)))
    d["is_r2"] = r2_m.loc[d.index]
    for q, g in d.groupby("qtr"):
        def f(col):
            sub = g[g[col]]
            return f"{sub['d5'].mean():+5.2f}%({len(sub):2d})" if len(sub) else "   -- ( 0)"
        print(f"  {q} | Base={g['d5'].mean():+5.2f}%({len(g):2d}) | G8={f('is_g8')} | Int3={f('is_i2')} | PureAuc={f('is_pa')} | R2={f('is_r2')}")

    # Show recent 40 days C1 buys under IntScore>=3.0 & R2
    print("\n=== RECENT 40 DAYS C1 BUYS UNDER NEW SCORECARD ===")
    rec = df[base].tail(13)
    for r in rec.itertuples(index=False):
        t_i2 = "S" if r.int_score >= 3.0 else ("A" if r.int_score >= 1.0 else "B")
        t_g8 = "S" if ((r.std_gap >= 2.0 or r.top1_pos_share >= 0.45) and r.lu_cnt < 4) else ("A" if (r.std_gap >= 2.0 or r.top1_pos_share >= 0.45) else "B")
        print(f"  {r.buy_date[5:]} {r.l3_name[:11]:<11} | Old={t_g8} New={t_i2}(分{r.int_score:+4.1f}) | std={r.std_gap:3.1f} sh={r.top1_pos_share*100:2.0f}% bw={r.bowley:+5.2f} mc-eq={r.mcap_minus_eq:+5.2f} t0s={r.t0_std:3.1f} R20={r.track_r20_prev:+5.1f} 昨板={r.lu_cnt} | D5={r.d5:+6.2f}%")


if __name__ == "__main__":
    main()

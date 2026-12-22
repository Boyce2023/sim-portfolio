#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082 Part 5: 3-tier partition audit (S/A/B) + rigorous 2Y 24-month optimization search on G8."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_part3_confounders_and_upgrades_2y import eval_strategy

OUT_DIR = Path(__file__).resolve().parent


def add_streak_and_extra(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("trade_date").reset_index(drop=True)
    ssot = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet")
    ssot = ssot.sort_values("trade_date").reset_index(drop=True)
    # Compute PIT L1 and L3 streaks & 5d count
    l1_streak, l3_streak, l1_cnt5 = [], [], []
    p1 = p3 = None
    k1 = k3 = 0
    hist_l1 = []
    for r in ssot.itertuples(index=False):
        k1 = k1 + 1 if r.l1_name_1 == p1 else 1
        k3 = k3 + 1 if r.l3_name_1 == p3 else 1
        p1, p3 = r.l1_name_1, r.l3_name_1
        hist_l1.append(r.l1_name_1)
        l1_streak.append(k1)
        l3_streak.append(k3)
        l1_cnt5.append(sum(x == r.l1_name_1 for x in hist_l1[-5:]))
    ssot["l1_streak"] = l1_streak
    ssot["l3_streak"] = l3_streak
    ssot["l1_cnt5"] = l1_cnt5
    ssot["og_ex"] = ssot["og_t1_gap"] - ssot["mkt_t1_gap"]
    ssot["t1_minus_og"] = ssot["t1_ex"] - ssot["og_ex"]
    return df.merge(ssot[["trade_date", "l1_name_1", "l1_streak", "l3_streak", "l1_cnt5", "og_ex", "t1_minus_og"]], on="trade_date", how="left")


def qtr_beats(df: pd.DataFrame, m_new: pd.Series, m_ref: pd.Series) -> tuple[int, int]:
    d = df.copy()
    d["qtr"] = pd.to_datetime(d["buy_date"]).dt.to_period("Q").astype(str)
    w = tot = 0
    for q, g in d.groupby("qtr"):
        sn, sr = g[m_new.loc[g.index]], g[m_ref.loc[g.index]]
        if len(sn) and len(sr) and len(sn) != len(sr):
            tot += 1
            if sn["d5"].mean() > sr["d5"].mean():
                w += 1
    return w, tot


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "rd082_microstructure_2y.parquet")
    df = add_streak_and_extra(df)
    base = df["c1_buy"]
    a7 = base & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45))
    g8 = a7 & (df["lu_cnt"] < 4)

    print("=== 1. EXACT 3-TIER PARTITION OF ALL 263 C1 BUYS (S / A / B) ===")
    tier_s = g8
    tier_a = a7 & (df["lu_cnt"] >= 4)
    tier_b = base & (~a7)
    for nm, m in [
        ("全部 C1 (n=263)", base),
        ("S档: 强结构 + 昨<4板 (G8)", tier_s),
        ("A档: 强结构 + 昨>=4板 (如今天!)", tier_a),
        ("B档: 低方差平庸 (非A7,如上周机器人)", tier_b),
    ]:
        print(eval_strategy(df, m, base, nm))

    print("\n--- Alternative 3-Tier Split: B档按连榜/趋势再细分 ---")
    for nm, m in [
        ("B档 且 L1连榜>=2天 (趋势慢启如上周机器人)", tier_b & (df["l1_streak"] >= 2)),
        ("B档 且 L1首现 (单日平庸)", tier_b & (df["l1_streak"] == 1)),
        ("A档 且 昨板溢价>=2% (高潮但强承接)", tier_a & (df["lu_med_gap"] >= 2.0)),
        ("A档 且 昨板溢价<2% (高潮无溢价如今天!)", tier_a & (df["lu_med_gap"] < 2.0)),
    ]:
        print(eval_strategy(df, m, base, nm))

    print("\n=== 2. G8 (n=127) DEEP DIAGNOSTIC & OPTIMIZATION CANDIDATES (vs G8 baseline!) ===")
    cands = [
        ("0. G8 Baseline (A7 + lu<4)", g8),
        ("1. G8 + bowley > -0.20 (踢下尾崩塌)", g8 & (df["bowley"] > -0.20)),
        ("2. G8 + bowley > -0.15", g8 & (df["bowley"] > -0.15)),
        ("3. G8 + bowley > 0.00", g8 & (df["bowley"] > 0.00)),
        ("4. G8 踢死水区(|mcap-eq|<0.15)", g8 & (df["mcap_minus_eq"].abs() >= 0.15)),
        ("5. G8 踢死水区(|mcap-eq|<0.20)", g8 & (df["mcap_minus_eq"].abs() >= 0.20)),
        ("6. G8 + t0_std >= 2.5 (昨有分化)", g8 & (df["t0_std"] >= 2.5)),
        ("7. G8 + t0_mean < 4.5% (昨未普涨透支)", g8 & (df["t0_mean"] < 4.5)),
        ("8. G8 + t0_mean < 5.0%", g8 & (df["t0_mean"] < 5.0)),
        ("9. G8 + l1_streak <= 2 (不追连3+末段)", g8 & (df["l1_streak"] <= 2)),
        ("10. G8 + l3_streak <= 2", g8 & (df["l3_streak"] <= 2)),
        ("11. G8 + mean_ex < 2.0 (全天禁超+2%过热)", g8 & (df["mean_ex"] < 2.0)),
        ("12. G8 + mean_ex > -1.0 (踢深低开)", g8 & (df["mean_ex"] > -1.0)),
        ("13. G8 + t1_minus_og > -0.5 (竞价不输对手)", g8 & (df["t1_minus_og"] > -0.5)),
        ("14. G8 + lu_cnt in {1,2,3} (踢昨0板无龙头)", g8 & (df["lu_cnt"] >= 1)),
        ("15. G8 + 昨1-2板 (极简黄金首启)", a7 & (df["lu_cnt"].isin([1, 2]))),
        ("16. G8 踢(bowley<=-.2 | |mc-eq|<.15)", g8 & (df["bowley"] > -0.20) & (df["mcap_minus_eq"].abs() >= 0.15)),
        ("17. G8 + 昨1-3板 + bowley>-.20", g8 & (df["lu_cnt"] >= 1) & (df["bowley"] > -0.20)),
        ("18. G8 + 昨1-3板 + |mc-eq|>=.15", g8 & (df["lu_cnt"] >= 1) & (df["mcap_minus_eq"].abs() >= 0.15)),
        ("19. G8 + 昨1-3板 + mean_ex<2.0", g8 & (df["lu_cnt"] >= 1) & (df["mean_ex"] < 2.0)),
        ("20. A7 + (lu<4 或 lu_med>=2.0) 捞回强承接", a7 & ((df["lu_cnt"] < 4) | (df["lu_med_gap"] >= 2.0))),
    ]
    for nm, m in cands:
        qw, qt = qtr_beats(df, m, g8)
        line = eval_strategy(df, m, g8, nm)
        print(f"{line} | 季胜:{qw}/{qt}")

    print("\n=== 3. WORST 10 LOSSES INSIDE G8 (WHY DID G8 LOSE WHEN IT LOST?) ===")
    w10 = df[g8].sort_values("d5").head(10)
    for r in w10.itertuples(index=False):
        print(f"  {r.buy_date} {r.l3_name[:11]:<11}({r.group}) | D5={r.d5:+6.2f}% D10={r.d10:+6.2f}% | ex={r.mean_ex:+5.2f} std={r.std_gap:4.1f} sh={r.top1_pos_share*100:2.0f}% bw={r.bowley:+5.2f} mc-eq={r.mcap_minus_eq:+5.2f} 昨均={r.t0_mean:+4.1f} 昨板={r.lu_cnt} 连={r.l1_streak}")


if __name__ == "__main__":
    main()

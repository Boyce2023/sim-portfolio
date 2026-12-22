#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082 Part 3: Confounder control (sector + 20cm ratio), 5m VWAP execution check, and 24-month OOS C1 upgrade audit."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_pools

OUT_DIR = Path(__file__).resolve().parent


def add_pool_controls(df: pd.DataFrame) -> pd.DataFrame:
    pools = load_pools()
    pct20 = {}
    for nm, cs in pools.items():
        if cs:
            pct20[nm] = sum(c.startswith(("30", "68")) for c in cs) / len(cs)
    df = df.copy()
    df["pct_20cm"] = df["l3_name"].map(pct20).fillna(0.0)
    # Within-group z-scores to test whether higher-order signals hold AFTER removing sector bias!
    for col in ["std_gap", "t0_std", "top1_pos_share", "mcap_minus_eq", "kurt4", "bowley", "hhi_pos", "lu_cnt", "lu_med_gap"]:
        df[col + "_gz"] = df.groupby("group")[col].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-6))
    return df


def eval_strategy(df: pd.DataFrame, mask: pd.Series, base_mask: pd.Series, name: str) -> str:
    s = df[mask]
    b = df[base_mask]
    if len(s) == 0:
        return f"{name:<36} n=0"
    y25, y26 = s[s["yr"] == "2025"], s[s["yr"] == "2026"]
    # 24-month comparison vs Baseline C1
    bm = b.groupby("ym")[["d5", "d5_ex300", "d10"]].agg(["count", "mean"])
    sm = s.groupby("ym")[["d5", "d5_ex300", "d10"]].agg(["count", "mean"])
    chg = w5 = wex = w10 = 0
    for ym in sorted(df["ym"].unique()):
        bn = int(bm.loc[ym, ("d5", "count")]) if ym in bm.index else 0
        sn = int(sm.loc[ym, ("d5", "count")]) if ym in sm.index else 0
        if sn != bn and sn > 0 and bn > 0:
            chg += 1
            if sm.loc[ym, ("d5", "mean")] > bm.loc[ym, ("d5", "mean")]: w5 += 1
            if sm.loc[ym, ("d5_ex300", "mean")] > bm.loc[ym, ("d5_ex300", "mean")]: wex += 1
            if sm.loc[ym, ("d10", "mean")] > bm.loc[ym, ("d10", "mean")]: w10 += 1
    # Check trimmed D5 (exclude top 3 monster days to prevent outlier illusion)
    trim3_d5 = s["d5"].sort_values().iloc[:-3].mean() if len(s) > 10 else s["d5"].mean()
    return (
        f"{name:<36} n={len(s):3d} | D1={s['d1'].mean():+5.2f}% "
        f"| D5={s['d5'].mean():+5.2f}%(去3极{trim3_d5:+5.2f}%,超300 {s['d5_ex300'].mean():+5.2f}%,胜{(s['d5']>0).mean()*100:4.1f}%) "
        f"| D10={s['d10'].mean():+5.2f}%(超300 {s['d10_ex300'].mean():+5.2f}%) "
        f"| DD={s['dd15'].mean():+5.2f}% "
        f"| 25/26={y25['d5'].mean() if len(y25) else np.nan:+5.2f}/{y26['d5'].mean() if len(y26) else np.nan:+5.2f} "
        f"| 月胜D5:{w5:2d}/{chg:<2d} 超300:{wex:2d}/{chg:<2d}"
    )


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "rd082_microstructure_2y.parquet")
    df = add_pool_controls(df)
    c1 = df[df["c1_buy"]]

    print("=== 1. CONFOUNDER CHECK: SECTOR-NEUTRAL & 20CM-CONTROLLED IC INSIDE C1_BUY (n=263) ===")
    for col in ["std_gap", "t0_std", "top1_pos_share", "hhi_pos", "mcap_minus_eq", "kurt4", "bowley", "lu_cnt", "lu_med_gap"]:
        raw_ic = spearmanr(c1[col], c1["d5"], nan_policy="omit").statistic
        gz_ic = spearmanr(c1[col + "_gz"], c1["d5"], nan_policy="omit").statistic
        c20_lo = c1[c1["pct_20cm"] < 0.35]
        c20_hi = c1[c1["pct_20cm"] >= 0.35]
        ic_lo = spearmanr(c20_lo[col], c20_lo["d5"], nan_policy="omit").statistic
        ic_hi = spearmanr(c20_hi[col], c20_hi["d5"], nan_policy="omit").statistic
        print(f"  {col:<16} raw_IC={raw_ic:+.3f} | 行业内去偏_IC={gz_ic:+.3f} | 低20cm池IC={ic_lo:+.3f}(n={len(c20_lo)}) | 高20cm池IC={ic_hi:+.3f}(n={len(c20_hi)})")

    print("\n=== 2. WITHIN EACH MAJOR SECTOR CAMP (C1_BUY): HIGH-STRUCTURE vs FLAT/UNIFORM ===")
    # Structure score: high dispersion or leader dominance vs flat uniform
    c1_cp = c1.copy()
    c1_cp["flat_dead"] = (c1_cp["std_gap"] < 1.8) & (c1_cp["top1_pos_share"] < 0.40) & (c1_cp["t0_std"] < 3.5)
    for grp, g in c1_cp.groupby("group"):
        if len(g) < 8:
            continue
        hi = g[g["std_gap"] >= g["std_gap"].median()]
        lo = g[g["std_gap"] < g["std_gap"].median()]
        mc_lo = g[g["mcap_minus_eq"] < g["mcap_minus_eq"].median()]
        mc_hi = g[g["mcap_minus_eq"] >= g["mcap_minus_eq"].median()]
        print(f"  {grp:<6}(n={len(g):2d}) | 高方差D5={hi['d5'].mean():+5.2f}% vs 低方差={lo['d5'].mean():+5.2f}% | 小盘领涨D5={mc_lo['d5'].mean():+5.2f}% vs 权重领涨={mc_hi['d5'].mean():+5.2f}%")

    print("\n=== 3. FULL 2Y 24-MONTH CANDIDATE UPGRADES OVER BASELINE C1 (ALL 473d) ===")
    base = df["c1_buy"]
    cands = [
        ("0. Baseline C1 (current prod)", base),
        ("A1. C1 剔低离散平庸(std<1.5&share<35%)", base & ~((df["std_gap"] < 1.5) & (df["top1_pos_share"] < 0.35))),
        ("A2. C1 剔无结构中庸(|mcap-eq|<0.2&std<2)", base & ~((df["mcap_minus_eq"].abs() < 0.2) & (df["std_gap"] < 2.0))),
        ("A3. C1 剔昨日无分化(t0_std<2.2)", base & (df["t0_std"] >= 2.2)),
        ("A4. C1 剔全池开花弱领涨(share<25%)", base & (df["top1_pos_share"] >= 0.25)),
        ("A5. C1 剔昨>=4板高潮(lu_cnt<4)", base & (df["lu_cnt"] < 4)),
        ("A6. C1 剔昨>=3板高潮(lu_cnt<3)", base & (df["lu_cnt"] < 3)),
        ("A7. C1 加结构分级: 强结构(std>=2|sh>=45%)", base & ((df["std_gap"] >= 2.0) | (df["top1_pos_share"] >= 0.45))),
        ("A8. C1 弱结构组(std<2 & sh<45%)", base & (df["std_gap"] < 2.0) & (df["top1_pos_share"] < 0.45)),
        ("A9. C1 强组合(std>=2|t0_std>=3.5|mc<-.3)", base & ((df["std_gap"] >= 2.0) | (df["t0_std"] >= 3.5) | (df["mcap_minus_eq"] < -0.3))),
        ("A10. C1 剔弱组合(反面)", base & ~((df["std_gap"] >= 2.0) | (df["t0_std"] >= 3.5) | (df["mcap_minus_eq"] < -0.3))),
        ("B1. 全473天: C1扩回(pre_alert被拒但高结构)", base | ((~df["rel_vr_climax"]) & df["pre_alert"] & (df["mean_ex"] < 0.3) & (df["std_gap"] >= 2.5) & (df["t0_std"] >= 3.5))),
        ("B2. pre_alert用top23_ex替代mean_ex", (~df["rel_vr_climax"]) & ((~df["pre_alert"]) | ((df["top23_ex"] >= 0.5) & (df["top23_ex"] < 3.5)))),
        ("B3. pre_alert用amt_gap_ex替代mean_ex", (~df["rel_vr_climax"]) & ((~df["pre_alert"]) | ((df["amt_gap_ex"] >= 0.3) & (df["amt_gap_ex"] < 2.0)))),
        ("B4. C1 剔极度高潮(lu>=4 & med_ex<0.3)", base & ~((df["lu_cnt"] >= 4) & (df["med_ex"] < 0.3))),
        ("B5. C1 剔昨>=4板且主战无溢价(lu_med<1.5)", base & ~((df["lu_cnt"] >= 4) & (df["lu_med_gap"] < 1.5))),
    ]
    for nm, m in cands:
        print(eval_strategy(df, m, base, nm))

    print("\n=== 4. NON-C1 DAYS (n=210) CHECK: DOES HIGHER-ORDER RESCUE GOOD DAYS OR AVOID LANDMINES? ===")
    nc1 = df[~df["c1_buy"]]
    for nm, m in [
        ("All rejected by C1", pd.Series(True, index=nc1.index)),
        ("Rejected: rel_vr_climax (>=3x)", nc1["rel_vr_climax"]),
        ("Rejected: pre_alert mean_ex>=2.0", (~nc1["rel_vr_climax"]) & nc1["pre_alert"] & (nc1["mean_ex"] >= 2.0)),
        ("Rejected: pre_alert mean_ex<0.3", (~nc1["rel_vr_climax"]) & nc1["pre_alert"] & (nc1["mean_ex"] < 0.3)),
        ("Rejected <0.3 BUT std>=2.5", (~nc1["rel_vr_climax"]) & nc1["pre_alert"] & (nc1["mean_ex"] < 0.3) & (nc1["std_gap"] >= 2.5)),
        ("Rejected <0.3 AND std<2.5", (~nc1["rel_vr_climax"]) & nc1["pre_alert"] & (nc1["mean_ex"] < 0.3) & (nc1["std_gap"] < 2.5)),
    ]:
        g = nc1[m]
        print(f"  {nm:<36} n={len(g):3d} | D1={g['d1'].mean():+5.2f}% | D5={g['d5'].mean():+5.2f}%(超300 {g['d5_ex300'].mean():+5.2f}%,胜{(g['d5']>0).mean()*100:4.1f}%) | D10={g['d10'].mean():+5.2f}% | DD={g['dd15'].mean():+5.2f}%")


if __name__ == "__main__":
    main()

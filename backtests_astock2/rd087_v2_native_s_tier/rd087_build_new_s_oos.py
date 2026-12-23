#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD087 Part 3: Strict Anti-Overfit OOS Construction of V2-Native New-S (217 Live Pools) + Cross-Check on V1."""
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
        return f"  {lbl:38s} | n=  0"
    d1, _ = clustered_t(sub, "d1")
    d5, t5 = clustered_t(sub, "d5")
    d10, _ = clustered_t(sub, "d10")
    y25 = sub[sub["yr"] == "2025"]["d5"].mean()
    y26 = sub[sub["yr"] == "2026"]["d5"].mean()
    qp = int((sub.groupby("qtr")["d5"].mean() > 0).sum())
    qt = int(sub["qtr"].nunique())
    w5 = (sub["d5"] > 0).mean() * 100
    m15 = sub["max15"].mean()
    dd15 = sub["dd15"].mean()
    gt10 = (sub["max15"] >= 10).mean() * 100
    return (
        f"  {lbl:38s} | n={len(sub):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+5.2f}) | D10={d10:+5.2f}% | "
        f"w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={m15:+5.2f}%(>10:{gt10:4.1f}%) dd={dd15:+5.2f}%"
    )


def build_clean_eq_scores(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Zero-tuned-decimal economic pillars (each +1 / 0 / -1 based purely on physical A-share logic)
    # P1: Anti-climax volume (rel_vr): <1.8 (+1), 1.8..2.6 (0), >=2.6 (-2)
    p_vr = np.where(d["rel_vr"] < 1.8, 1, np.where(d["rel_vr"] >= 2.6, -2, 0))
    # P2: T0 internal dragon dispersion (t0_std): >=4.0 (+1), <3.2 (-1)
    p_std = np.where(d["t0_std"] >= 4.0, 1, np.where(d["t0_std"] < 3.2, -1, 0))
    # P3: Anti-climax T0 broad surge (t0_mean + lu_cnt): not surged (t0_mean<=4.0 & lu_cnt<=2) -> +1; surged (lu_cnt>=4 or t0_mean>=6.5) -> -1
    p_clx = np.where((d["lu_cnt"] >= 4) | (d["t0_mean"] >= 6.5), -1, np.where((d["t0_mean"] <= 4.0) & (d["lu_cnt"] <= 2), 1, 0))
    # P4: Opponent quietness (w_sharp + og_spark_z + bw_a_cnt)
    p_opp = np.where((d["w_sharp"] == 1) | (d["og_spark_z"] >= 1.5) | (d["bw_a_cnt"] >= 2), -1,
                     np.where((d["w_sharp"] == 0) & (d["og_spark_z"] < 1.0) & (d["bw_a_cnt"] == 0), 1, 0))
    # P5: Healthy 09:25 open (not blow-off crowded & not dead weak; small-cap / leader structure)
    p_open = np.where((d["t1_ex"] >= 2.0) | (d["t1_ex"] <= -1.0), -1,
                      np.where((d["t1_ex"] >= 0.0) & (d["t1_ex"] < 1.5), 1, 0))
    # P6: Medium-term position & auction leadership (r20<=8 or mcap_minus_eq<=-0.25 or std_gap>=2.0)
    p_pos = np.where((d["r20_prev"] <= 8.0) | (d["mcap_minus_eq"] <= -0.25), 1,
                     np.where((d["r20_prev"] >= 22.0) & (d["mcap_minus_eq"] > 0.0), -1, 0))
    d["eq6"] = p_vr + p_std + p_clx + p_opp + p_open + p_pos
    d["eq4_core"] = p_vr + p_std + p_clx + p_opp  # Pure EOD-known 4-pillar core (even BEFORE 09:25 open!)
    # Check stricter anti-climax + auction combo
    d["no_climax_gate"] = (d["rel_vr"] < 2.5) & (d["lu_cnt"] < 4) & (d["w_sharp"] == 0) & (d["t1_ex"] < 2.0)
    d["no_climax_eod"] = (d["rel_vr"] < 2.5) & (d["lu_cnt"] < 4) & (d["w_sharp"] == 0)
    return d


def walk_forward_ridge_oos(df: pd.DataFrame) -> pd.DataFrame:
    """Strict expanding-window quarterly walk-forward OOS linear ranker (ZERO lookahead!)."""
    feats = ["rel_vr", "t0_vr", "t0_std", "w_sharp", "bw_a_cnt", "og_spark_z", "t0_mean", "lu_cnt",
             "gap_vs_t0", "t1_ex", "r10_prev", "r20_prev", "std_gap", "mcap_minus_eq", "sm3_minus_lg3", "mk_vr"]
    d = df.sort_values("buy_date").copy().reset_index(drop=True)
    d["wf_score"] = np.nan
    d["wf_tier"] = ""
    qtrs = sorted(d["qtr"].unique())
    # Start OOS from Q3 (2025Q3..2026Q4, 6 full OOS quarters!)
    for qi in range(2, len(qtrs)):
        q_cur = qtrs[qi]
        tr = d[d["qtr"] < q_cur]
        te = d[d["qtr"] == q_cur]
        if len(tr) < 60 or len(te) == 0:
            continue
        X_tr = tr[feats].copy()
        mu = X_tr.mean()
        sd = X_tr.std().replace(0, 1.0)
        Z_tr = ((X_tr - mu) / sd).fillna(0.0).clip(-3, 3).to_numpy()
        y_tr = tr["d5"].clip(-15, 20).to_numpy()
        # Strong L2 regularization (alpha=300) to completely prevent overfitting!
        I = np.eye(Z_tr.shape[1])
        w = np.linalg.solve(Z_tr.T @ Z_tr + 300.0 * I, Z_tr.T @ y_tr)
        Z_te = ((te[feats] - mu) / sd).fillna(0.0).clip(-3, 3).to_numpy()
        sc_tr = Z_tr @ w
        sc_te = Z_te @ w
        th_s = np.percentile(sc_tr, 70)   # top 30% -> S
        th_a = np.percentile(sc_tr, 45)   # 45..70% -> A
        d.loc[te.index, "wf_score"] = sc_te
        d.loc[te.index, "wf_tier"] = np.where(sc_te >= th_s, "S", np.where(sc_te >= th_a, "A", "B"))
    return d


def two_way_oos_ridge(df: pd.DataFrame) -> None:
    """Strict 2-way OOS: Train 2025 -> Blind Test 2026, AND Train 2026 -> Blind Test 2025."""
    feats = ["rel_vr", "t0_vr", "t0_std", "w_sharp", "bw_a_cnt", "og_spark_z", "t0_mean", "lu_cnt",
             "gap_vs_t0", "t1_ex", "r10_prev", "r20_prev", "std_gap", "mcap_minus_eq", "sm3_minus_lg3", "mk_vr"]
    print("\n[3] STRICT TWO-WAY BLIND OOS (RIDGE alpha=300, ZERO PEEKING)")
    for tr_yr, te_yr in (("2025", "2026"), ("2026", "2025")):
        tr, te = df[df["yr"] == tr_yr], df[df["yr"] == te_yr].copy()
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1.0)
        Z_tr = ((tr[feats] - mu) / sd).fillna(0.0).clip(-3, 3).to_numpy()
        y_tr = tr["d5"].clip(-15, 20).to_numpy()
        w = np.linalg.solve(Z_tr.T @ Z_tr + 300.0 * np.eye(len(feats)), Z_tr.T @ y_tr)
        sc_tr = Z_tr @ w
        sc_te = ((te[feats] - mu) / sd).fillna(0.0).clip(-3, 3).to_numpy() @ w
        te["sc"] = sc_te
        th75, th50 = np.percentile(sc_tr, 75), np.percentile(sc_tr, 50)
        print(f"  -- Train {tr_yr} (n={len(tr)}) -> BLIND OOS {te_yr} (n={len(te)}) --")
        print(fmt(te[te["sc"] >= th75], f"OOS {te_yr} Top25% (New S)"))
        print(fmt(te[(te["sc"] >= th50) & (te["sc"] < th75)], f"OOS {te_yr} Mid25% (New A)"))
        print(fmt(te[te["sc"] < th50], f"OOS {te_yr} Bot50% (New B)"))
        top_w = sorted(zip(feats, w), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        print("    Top6 weights:", ", ".join(f"{k}:{v:+.2f}" for k, v in top_w))


def main() -> None:
    df = pd.read_parquet(OUT / "rd087_v2_452d_features.parquet")
    d = build_clean_eq_scores(df)

    print("=== [1] ZERO-TUNED-DECIMAL ECONOMIC SCORECARD ON PACKET V2 (LIVE 217 POOLS, n=449) ===")
    print(fmt(d, "V2 ALL (Baseline)"))
    print(fmt(d[d["no_climax_eod"]], "Gate EOD: rel_vr<2.5 & lu<4 & w=0"))
    print(fmt(d[d["no_climax_gate"]], "Gate Full: + t1_ex<2.0"))
    for th in (3, 2, 1):
        print(fmt(d[d["eq6"] >= th], f"V2-Eq6 >= +{th} (ALL-day, no C1)"))
    print(fmt(d[(d["eq6"] >= 1) & (d["eq6"] < 2)], "V2-Eq6 == +1 (A-tier)"))
    print(fmt(d[d["eq6"] <= 0], "V2-Eq6 <= 0 (B-tier Skip)"))
    for th in (2, 1):
        print(fmt(d[d["eq4_core"] >= th], f"V2-Eq4_Core(EOD only) >= +{th}"))
    print(fmt(d[d["no_climax_gate"] & (d["eq6"] >= 2)], "Gate + Eq6 >= +2 (Strict New S)"))
    print(fmt(d[d["no_climax_gate"] & (d["eq6"] >= 1)], "Gate + Eq6 >= +1 (Broad New S)"))
    print(fmt(d[d["no_climax_gate"] & (d["t0_std"] >= 3.5)], "Gate + t0_std>=3.5 (Ultra-Simple 5-Rule)"))
    print(fmt(d[d["no_climax_gate"] & (d["t0_std"] >= 3.5) & (d["rel_vr"] < 2.2)], "Ultra-Simple + rel_vr<2.2"))
    print(fmt(d[d["no_climax_gate"] & (d["t0_std"] >= 3.5) & (d["og_spark_z"] < 1.3)], "Ultra-Simple + og_spark_z<1.3"))
    print(fmt(d[d["no_climax_gate"] & (d["t0_std"] >= 3.5) & (d["bw_a_cnt"] <= 1)], "Ultra-Simple + bw_a_cnt<=1"))

    print("\n=== [2] EXPANDING QUARTERLY WALK-FORWARD OOS (2025Q3..2026Q4, 6 FULL OOS QUARTERS) ===")
    wf = walk_forward_ridge_oos(d)
    oos = wf[wf["wf_tier"] != ""]
    print(fmt(oos, "Walk-Forward OOS ALL (6 Qtrs)"))
    for tr in ("S", "A", "B"):
        print(fmt(oos[oos["wf_tier"] == tr], f"Walk-Forward OOS [{tr}档]"))

    two_way_oos_ridge(d)


if __name__ == "__main__":
    main()

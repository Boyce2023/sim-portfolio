#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 3B: Within-Track Pure-Rank Stock Factor Scan & Strict 2025->2026 OOS Generic Top-3 Stock Picker."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
for _p in (RD086, RD088, OUT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import clustered_t
from rd089_p2_native_sab_oos import add_rank_models, build_panel_ranks

TECH_L1_KW = ("算力", "半导体", "存储", "AI", "消费电子", "量子", "网安", "软件", "通信", "光模块", "机器人")
PLUGIN_L1_KW = ("机器人", "大消费新消费与大众食饮")


def eval_top3(df: pd.DataFrame, score_col: str, lbl: str) -> None:
    d = df.dropna(subset=[score_col]).copy()
    d = d.sort_values(["tdt", "l3", score_col], ascending=[True, True, False])
    top3 = d.groupby(["tdt", "l3"], sort=False).head(3)
    # Daily equal-weight across track-days -> daily mean for clustered_t
    g_p = top3.groupby(["tdt", "l3", "yr"], as_index=False).agg(
        d5=("d5", "mean"), d10=("d10", "mean"), ex5=("ex5", "mean"), ex10=("ex10", "mean"), max15=("max15", "mean"), ex_m15=("ex_m15", "mean")
    )
    g_day = g_p.groupby(["tdt", "yr"], as_index=False)[["d5", "d10", "ex5", "ex10", "max15", "ex_m15"]].mean()
    g_day["buy_date"] = g_day["tdt"]
    e5, t5 = clustered_t(g_day, "ex5")
    e10, t10 = clustered_t(g_day, "ex10")
    y25_5 = g_day[g_day["yr"] == "2025"]["ex5"].mean()
    y26_5 = g_day[g_day["yr"] == "2026"]["ex5"].mean()
    y25_10 = g_day[g_day["yr"] == "2025"]["ex10"].mean()
    y26_10 = g_day[g_day["yr"] == "2026"]["ex10"].mean()
    w5 = (g_day["ex5"] > 0).mean() * 100
    print(
        f"  {lbl:38s} | d={len(g_day):3d} | D5超池={e5:+5.2f}%(t={t5:+4.2f},25:{y25_5:+5.2f} 26:{y26_5:+5.2f}) | "
        f"D10超池={e10:+5.2f}%(t={t10:+4.2f},25:{y25_10:+5.2f} 26:{y26_10:+5.2f}) | 胜池={w5:4.1f}% | m15超={g_day['ex_m15'].mean():+5.2f}%"
    )


def main() -> None:
    sp = pd.read_parquet(OUT / "rd089_stock_panel_v3.parquet")
    # Compute within-(tdt, l3) buyable pool baseline & excess
    pool_mu = sp.groupby(["tdt", "l3"])[["d5", "d10", "max15"]].transform("mean")
    sp["ex5"] = sp["d5"] - pool_mu["d5"]
    sp["ex10"] = sp["d10"] - pool_mu["d10"]
    sp["ex_m15"] = sp["max15"] - pool_mu["max15"]
    sp["pool_n"] = sp.groupby(["tdt", "l3"])["code"].transform("count")
    sp = sp[sp["pool_n"] >= 5].copy()
    sp["streak_zt"] = ((sp["is_streak"] == 1) & (sp["t0_zt"] == 1)).astype(float)
    sp["is_tech"] = sp["l1"].apply(lambda x: any(k in str(x) for k in TECH_L1_KW))
    sp["has_plugin"] = sp["l1"].apply(lambda x: any(k in str(x) for k in PLUGIN_L1_KW))

    # Attach V3 rank_core5 & rank_3p S-tier status on #1 track
    panel = pd.read_parquet(RD088 / "rd088_217track_2y_panel.parquet")
    v3 = pd.read_parquet(RD088 / "rd088_v3_452d_features.parquet")
    p_rk = build_panel_ranks(panel)
    m3 = v3[["trade_date", "buy_date", "yr", "qtr", "l3", "d1", "d5", "d10", "max15", "dd15", "ex_uni"]].merge(
        p_rk, left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="inner"
    )
    m3 = add_rank_models(m3)
    s_dts = set(m3[m3["rank_core5"] >= 0.65]["trade_date"])
    sp["is_s_top1"] = (sp["trk_rank"] == 1) & (sp["tdt"].isin(s_dts))

    # Within-track percentile ranks for ALL clean continuous stock features
    feats = [
        "gap", "t0_ret", "t0_oc", "t0_zt", "streak_zt", "vr_5", "vr_20", "turn", "fmv", "amt20",
        "r5", "r20", "r60", "act_60", "lu_20", "asym_40", "asym_120", "asym_acc", "is_20cm",
        "f_qoq", "f_hold", "rz_bps", "inst_bps", "lasa",
    ]
    for f in feats:
        sp[f"rk_{f}"] = sp.groupby(["tdt", "l3"])[f].rank(pct=True)

    print(f"=== 1. WITHIN-TRACK SINGLE-FACTOR IC ON V3 TOP-3 (rows={len(sp)}, tracks={sp.groupby(['tdt','l3']).ngroups}) ===")
    rows = []
    for f in feats:
        s = sp[[f, "ex5", "ex10", "yr"]].dropna()
        ic5 = spearmanr(s[f], s["ex5"]).statistic
        ic10 = spearmanr(s[f], s["ex10"]).statistic
        s25, s26 = s[s["yr"] == "2025"], s[s["yr"] == "2026"]
        ic25 = spearmanr(s25[f], s25["ex10"]).statistic if len(s25) > 100 and s25[f].nunique() > 1 else np.nan
        ic26 = spearmanr(s26[f], s26["ex10"]).statistic if len(s26) > 100 and s26[f].nunique() > 1 else np.nan
        ic25_5 = spearmanr(s25[f], s25["ex5"]).statistic if len(s25) > 100 and s25[f].nunique() > 1 else np.nan
        ic26_5 = spearmanr(s26[f], s26["ex5"]).statistic if len(s26) > 100 and s26[f].nunique() > 1 else np.nan
        rows.append((f, ic5, ic25_5, ic26_5, ic10, ic25, ic26, (ic25_5 * ic26_5 > 0), (ic25 * ic26 > 0)))
    rdf = pd.DataFrame(rows, columns=["feat", "ic5", "ic25_5", "ic26_5", "ic10", "ic25_10", "ic26_10", "ok5", "ok10"])
    print(rdf.reindex(rdf["ic10"].abs().sort_values(ascending=False).index).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # Test pure zero-overfit within-track rank generic pickers!
    # Baseline: old bad auction-gap Top3 vs clean zero-param rank pickers
    sp["g_old_gap"] = sp["rk_gap"]
    # Clean G1 (Anti-exhaustion + Recent ignition + Institutional backing + Smaller/Medium elasticity)
    sp["g_anti_exh"] = ((1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + (1 - sp["rk_r60"])) / 3.0
    sp["g_clean4"] = ((1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + sp["rk_vr_5"] + (1 - sp["rk_streak_zt"])) / 4.0
    sp["g_clean5"] = ((1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + (1 - sp["rk_r60"]) + sp["rk_vr_5"] + sp["rk_asym_acc"].fillna(0.5)) / 5.0
    sp["g_eod_only"] = ((1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + (1 - sp["rk_r20"]) + sp["rk_vr_5"] + (1 - sp["rk_fmv"])) / 5.0

    for sub_lbl, sub_df in [
        ("ALL V3 TOP-3 TRACKS", sp),
        ("NON-PLUGIN TRACKS ONLY", sp[~sp["has_plugin"]]),
        ("V3 S-TIER #1 ONLY (rank_core5>=0.65)", sp[sp["is_s_top1"]]),
        ("TECH TRACKS ONLY", sp[sp["is_tech"]]),
        ("NON-TECH TRACKS ONLY", sp[~sp["is_tech"]]),
    ]:
        print(f"\n=== 2. TOP-3 EXCESS OVER SAME-TRACK POOL: {sub_lbl} ===")
        for col, nm in [
            ("g_old_gap", "Old Bad: Auction Gap Top3"),
            ("g_anti_exh", "Anti-Exhaustion (act60+lu20+r60)"),
            ("g_clean4", "Clean4 (act60+lu20+vr5+no_stk_zt)"),
            ("g_clean5", "Clean5 (act60+lu20+r60+vr5+asym_acc)"),
            ("g_eod_only", "Clean5+Small (act60+lu20+r20+vr5+fmv)"),
        ]:
            eval_top3(sub_df, col, nm)


if __name__ == "__main__":
    main()

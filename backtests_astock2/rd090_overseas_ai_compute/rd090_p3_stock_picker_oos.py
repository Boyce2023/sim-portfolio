#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD090 Part 3: 海外AI算力与光模块 Within-Segment 35-Factor OOS Stock Picker vs generic_v1 & Pool Baseline."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RD086))
from rd086_p1_loader import clustered_t


def eval_picker(df: pd.DataFrame, col: str, lbl: str) -> tuple[float, float]:
    d = df.dropna(subset=[col, "ex_m10"]).sort_values(["tdt", "l3", col], ascending=[True, True, False])
    t3 = d.groupby(["tdt", "l3"], sort=False).head(3)
    gp = t3.groupby(["tdt", "l3", "yr"], as_index=False)[["ex5", "ex10", "ex_m10", "ex_m20", "ex_d15", "ma10_2d"]].mean()
    gd = gp.groupby(["tdt", "yr"], as_index=False)[["ex5", "ex10", "ex_m10", "ex_m20", "ex_d15", "ma10_2d"]].mean().rename(columns={"tdt": "buy_date"})
    e5, t5 = clustered_t(gd, "ex5")
    e10, t10 = clustered_t(gd, "ex10")
    em10, tm10 = clustered_t(gd, "ex_m10")
    em20, tm20 = clustered_t(gd, "ex_m20")
    y25, y26 = gd[gd.yr == "2025"]["ex_m10"].mean(), gd[gd.yr == "2026"]["ex_m10"].mean()
    y25_10, y26_10 = gd[gd.yr == "2025"]["ex10"].mean(), gd[gd.yr == "2026"]["ex10"].mean()
    w = (gd["ex_m10"] > 0).mean() * 100
    print(
        f"  {lbl:40s} | d={len(gd):3d} | D5超={e5:+5.2f}%(t={t5:+4.2f}) | D10超={e10:+5.2f}%(25:{y25_10:+5.2f} 26:{y26_10:+5.2f}) | "
        f"MA10超={em10:+5.2f}%(t={tm10:+4.2f}, 25:{y25:+5.2f} 26:{y26:+5.2f}) | MA20超={em20:+5.2f}% | 胜池={w:4.1f}%"
    )
    return em10, tm10


def main() -> None:
    sp = pd.read_parquet(OUT / "rd090_oai_stock_panel_full.parquet")
    # Enrich with top50_pm_curr_yr_cnt, fund_cnt_strict_pit, zd60, and rolling 60d corr with US AI (NVDA+COHR+AVGO)
    codes = sorted(sp["code"].unique().tolist())
    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "ret", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt"])
        .filter((pl.col("date") >= "2024-10-01") & (pl.col("code6").is_in(codes)))
        .collect(engine="streaming").to_pandas()
    )
    sp = sp.merge(sfc[["date", "code6", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt"]], left_on=["tdt", "code"], right_on=["date", "code6"], how="left")

    # Compute ZSXQ 60d active days strictly PIT <= tdt
    zs = pl.scan_parquet(DATA / "feature_store/zsxq_stock_pit_features.parquet").filter(
        (pl.col("trade_date") >= "2024-10-01") & (pl.col("code6").is_in(codes))
    ).select(["trade_date", "code6", "eod_indep_cnt"]).collect().to_pandas()
    zs["dt"] = zs["trade_date"].astype(str).str[:10]
    dts = sorted(sfc["date"].astype(str).unique().tolist())
    z_piv = (zs.pivot_table(index="dt", columns="code6", values="eod_indep_cnt", aggfunc="sum").reindex(dts).fillna(0) > 0).astype(float)
    zd60 = z_piv.rolling(60, min_periods=1).sum().stack().rename("zd60")
    zd60.index.names = ["tdt", "code"]
    sp = sp.merge(zd60.reset_index(), on=["tdt", "code"], how="left")
    sp["zd60"] = sp["zd60"].fillna(0.0)

    # US AI 60d rolling co-movement (strictly lagged US T-1 -> A-share T, PIT!)
    us = pl.scan_parquet(DATA / "us_price_db/all_daily.parquet").filter(
        (pl.col("ticker").isin(["NVDA", "AVGO", "COHR", "LITE"])) if hasattr(pl.col("ticker"), "isin") else (pl.col("ticker").is_in(["NVDA", "AVGO", "COHR", "LITE"]))
    ).filter(pl.col("date").cast(pl.String) >= "2024-09-01").select(["ticker", "date", "close"]).collect().to_pandas()
    us["dt"] = us["date"].astype(str).str[:10]
    us_r = us.pivot(index="dt", columns="ticker", values="close").sort_index().pct_change().mean(axis=1)
    a_piv = sfc.pivot(index="date", columns="code6", values="ret").sort_index()
    us_al = us_r.reindex(a_piv.index).shift(1)  # strictly previous US close!
    corr60 = a_piv.rolling(60, min_periods=25).corr(us_al).stack().rename("us_corr60")
    corr60.index.names = ["tdt", "code"]
    sp = sp.merge(corr60.reset_index(), on=["tdt", "code"], how="left")

    # Compute exact within-(tdt, l3) pool excess
    pool_mu = sp.groupby(["tdt", "l3"])[["d5", "d10", "ma10_2d", "ma20_2d", "d15"]].transform("mean")
    sp["ex5"] = sp["d5"] - pool_mu["d5"]
    sp["ex10"] = sp["d10"] - pool_mu["d10"]
    sp["ex_m10"] = sp["ma10_2d"] - pool_mu["ma10_2d"]
    sp["ex_m20"] = sp["ma20_2d"] - pool_mu["ma20_2d"]
    sp["ex_d15"] = sp["d15"] - pool_mu["d15"]
    sp["pool_n"] = sp.groupby(["tdt", "l3"])["code"].transform("count")
    sp = sp[sp["pool_n"] >= 5].copy().reset_index(drop=True)

    # Composite fundamental catalyst score (strictly PIT 30d: NVDA + ASIC + PriceHike + Cert/Order + Earnings - OverseasFactory)
    sp["cat_core"] = (
        sp["cat_NVDA_Rubin_GB"] + sp["cat_ASIC_Google_Meta"] + sp["cat_PriceHike_Shortage"]
        + sp["cat_Sample_Cert_Order"] + sp["cat_Earnings_Beat"] - sp["cat_Overseas_Factory"]
    )

    feats = [
        "fmv", "amt20", "f_hold", "f_qoq", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt", "br_120", "zd60",
        "zs_10d", "us_corr60", "cat_core", "gap", "t0_ret", "t0_oc", "t0_zt", "vr_5", "vr_20", "turn",
        "r5", "r20", "r60", "act_60", "lu_20", "up_cap60", "dn_cap60", "is_20cm", "rz_bps", "inst_bps",
    ]
    print(f"=== 1. WITHIN-SEGMENT FACTOR IC ON 海外AI算力与光模块 (rows={len(sp)}, waves={sp.groupby(['tdt','l3']).ngroups}) ===")
    rows = []
    for f in feats:
        s = sp[[f, "ex10", "ex_m10", "ex_m20", "yr"]].dropna()
        if len(s) < 200 or s[f].nunique() < 2: continue
        ic10 = spearmanr(s[f], s["ex10"]).statistic
        icm = spearmanr(s[f], s["ex_m10"]).statistic
        ic20 = spearmanr(s[f], s["ex_m20"]).statistic
        s25, s26 = s[s.yr == "2025"], s[s.yr == "2026"]
        i25 = spearmanr(s25[f], s25["ex_m10"]).statistic if len(s25) > 50 and s25[f].nunique() > 1 else np.nan
        i26 = spearmanr(s26[f], s26["ex_m10"]).statistic if len(s26) > 50 and s26[f].nunique() > 1 else np.nan
        rows.append((f, ic10, icm, i25, i26, ic20, i25 * i26 > 0))
    rdf = pd.DataFrame(rows, columns=["feat", "ic10", "ic_m10", "i25_m10", "i26_m10", "ic_m20", "same"]).sort_values("ic_m10", key=abs, ascending=False)
    print(rdf.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # Within-segment percentile ranks for zero-overfit comparison!
    for f in feats:
        sp[f"rk_{f}"] = sp.groupby(["tdt", "l3"])[f].transform(lambda s: s.fillna(s.median() if s.notna().any() else 0.0).rank(pct=True))

    # Baselines & Clean Zero-Param Overseas AI Candidates
    sp["b_generic_v1"] = ((1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + sp["rk_vr_5"] + sp["rk_f_hold"]) / 4.0
    sp["b_old_gap"] = sp["rk_gap"]
    # OAI_M1: Pure Institutional Orthodoxy + Core Catalyst + Anti-Overheat (f_hold + top50_pm + cat_core + anti_lu20 + anti_act60)
    sp["oai_m1_inst_cat"] = (sp["rk_f_hold"] + sp["rk_top50_pm_curr_yr_cnt"] + sp["rk_cat_core"] + (1 - sp["rk_lu_20"]) + (1 - sp["rk_act_60"])) / 5.0
    # OAI_M2: Pure Big-Leader + Catalyst + US-Corr (fmv + f_hold + cat_core + us_corr60)
    sp["oai_m2_leader"] = (sp["rk_fmv"] + sp["rk_f_hold"] + sp["rk_cat_core"] + sp["rk_us_corr60"]) / 4.0
    # OAI_M3: generic_v1 + Core Catalyst + US-Corr (zero magic params!)
    sp["oai_m3_gen_plus"] = ((1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + sp["rk_vr_5"] + sp["rk_f_hold"] + sp["rk_cat_core"] + sp["rk_us_corr60"]) / 6.0
    # OAI_M4: Institutional Core + Core Catalyst + Low-Turn/Anti-Spec + Big-Cap
    sp["oai_m4_core_inst"] = (sp["rk_f_hold"] + sp["rk_top50_pm_curr_yr_cnt"] + sp["rk_br_120"] + sp["rk_cat_core"] + sp["rk_us_corr60"]) / 5.0

    print("\n=== 2. ZERO-OVERFIT STOCK PICKER SHOWDOWN ON ALL 12 OAI SEGMENTS ===")
    for col, nm in [
        ("b_old_gap", "Old Bad: Auction Gap Top3"),
        ("b_generic_v1", "CURRENT PROD: generic_v1 (Clean4+Fund)"),
        ("oai_m1_inst_cat", "OAI_M1: Inst+Top50PM+Cat+AntiOverheat"),
        ("oai_m2_leader", "OAI_M2: BigCap+Fund+Cat+USCorr"),
        ("oai_m3_gen_plus", "OAI_M3: generic_v1 + Cat + USCorr"),
        ("oai_m4_core_inst", "OAI_M4: Fund+Top50PM+Br120+Cat+USCorr"),
    ]:
        eval_picker(sp, col, nm)


if __name__ == "__main__":
    main()

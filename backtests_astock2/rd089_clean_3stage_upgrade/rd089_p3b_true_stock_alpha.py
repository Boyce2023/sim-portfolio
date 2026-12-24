#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 3C: True Within-Track Up/Down Elasticity + ZSXQ/Broker/Fund Orthodoxy + Clean Non-Overfit Generic Top-3 Picker (2025->2026 OOS)."""
from __future__ import annotations
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
for _p in (RD086, RD088, OUT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import POOLS_LIVE, clustered_t
from rd086_p3_final_e2e_eval import load_id_map
from rd089_p2_native_sab_oos import add_rank_models, build_panel_ranks
from rd089_p3_stock_alpha_oos import PLUGIN_L1_KW, TECH_L1_KW, eval_top3


def enrich_stock_panel() -> pd.DataFrame:
    sp = pd.read_parquet(OUT / "rd089_stock_panel_v3.parquet")
    l3_map = load_id_map(POOLS_LIVE)
    l3_codes = {v["l3"]: v["codes"] for v in l3_map.values()}
    need_codes = sorted(sp["code"].unique().tolist())

    # 1) True within-track up-day vs down-day elasticity (recent 60d strictly <= T0!)
    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "ret", "amt_yi", "turn_pct"])
        .filter((pl.col("date") >= "2024-09-01") & (pl.col("code6").is_in(need_codes)))
        .collect(engine="streaming").to_pandas()
    )
    ret_piv = sfc.pivot(index="date", columns="code6", values="ret").sort_index()
    dts = ret_piv.index.tolist()
    dt_pos = {d: i for i, d in enumerate(dts)}

    # Precompute track daily mean return for needed l3s
    need_l3s = sorted(sp["l3"].unique().tolist())
    trk_ret = {}
    for l3 in need_l3s:
        cs = [c for c in l3_codes.get(l3, []) if c in ret_piv.columns]
        if cs:
            trk_ret[l3] = ret_piv[cs].mean(axis=1).to_numpy()

    # Compute true PIT 60d up_capture & dn_capture for each (tdt, l3, code)
    up_cap = np.full(len(sp), np.nan)
    dn_cap = np.full(len(sp), np.nan)
    net_el = np.full(len(sp), np.nan)
    ret_mat = ret_piv.to_numpy()
    col_pos = {c: j for j, c in enumerate(ret_piv.columns)}

    for (tdt, l3), grp in sp.groupby(["tdt", "l3"], sort=False):
        ti = dt_pos.get(tdt)
        tr = trk_ret.get(l3)
        if ti is None or tr is None or ti < 30: continue
        lo = max(0, ti - 59)
        w_tr = tr[lo : ti + 1]
        up_m = w_tr >= 0.010
        dn_m = w_tr <= -0.010
        if up_m.sum() < 4 or dn_m.sum() < 4: continue
        for idx, c in zip(grp.index, grp["code"]):
            cj = col_pos.get(c)
            if cj is None: continue
            w_s = ret_mat[lo : ti + 1, cj]
            u_v = np.nanmean(w_s[up_m]) - np.nanmean(w_tr[up_m])
            d_v = np.nanmean(w_s[dn_m]) - np.nanmean(w_tr[dn_m])
            if np.isfinite(u_v) and np.isfinite(d_v):
                up_cap[idx] = u_v * 100.0
                dn_cap[idx] = d_v * 100.0
                net_el[idx] = (u_v + d_v) * 100.0  # >0 means rises MORE on up-days & falls LESS on down-days!
    sp["up_cap60"] = up_cap
    sp["dn_cap60"] = dn_cap
    sp["net_el60"] = net_el

    # 2) ZSXQ rolling 10d stock catalyst density (strictly PIT <= tdt!)
    zs = pl.scan_parquet(DATA / "feature_store/zsxq_stock_pit_features.parquet").filter(
        (pl.col("trade_date") >= "2024-12-01") & (pl.col("code6").is_in(need_codes))
    ).select(["trade_date", "code6", "eod_indep_cnt", "eod_order_cat_cnt", "eod_price_hike_cnt"]).collect().to_pandas()
    zs["dt"] = zs["trade_date"].astype(str).str[:10]
    zs["tot"] = zs["eod_indep_cnt"].fillna(0) + zs["eod_order_cat_cnt"].fillna(0) + zs["eod_price_hike_cnt"].fillna(0)
    z_piv = zs.pivot_table(index="dt", columns="code6", values="tot", aggfunc="sum").reindex(dts).fillna(0.0)
    z10 = z_piv.rolling(10, min_periods=1).sum()
    z10_s = z10.stack().rename("zs_10d")
    z10_s.index.names = ["tdt", "code"]
    sp = sp.merge(z10_s.reset_index(), on=["tdt", "code"], how="left")
    sp["zs_10d"] = sp["zs_10d"].fillna(0.0)

    # 3) Broker reports 120d coverage (strictly PIT publish_date <= tdt!)
    rep = pl.scan_parquet(DATA / "a_broker_reports_5y_pit.parquet").select(["publish_date", "code"]).filter(
        pl.col("publish_date") >= "2024-06-01"
    ).collect().to_pandas()
    rep["code6"] = rep["code"].astype(str).str.strip().str.zfill(6)
    rep = rep[rep["code6"].isin(need_codes)]
    rep["dt"] = rep["publish_date"].astype(str).str[:10]
    r_piv = rep.groupby(["dt", "code6"]).size().unstack(fill_value=0).reindex(dts).fillna(0.0)
    br120 = r_piv.rolling(120, min_periods=1).sum().stack().rename("br_120")
    br120.index.names = ["tdt", "code"]
    sp = sp.merge(br120.reset_index(), on=["tdt", "code"], how="left")
    sp["br_120"] = sp["br_120"].fillna(0.0)
    sp.to_parquet(OUT / "rd089_stock_panel_v3_enriched.parquet", index=False)
    return sp


def main() -> None:
    p_en = OUT / "rd089_stock_panel_v3_enriched.parquet"
    sp = pd.read_parquet(p_en) if p_en.exists() else enrich_stock_panel()
    pool_mu = sp.groupby(["tdt", "l3"])[["d5", "d10", "max15"]].transform("mean")
    sp["ex5"] = sp["d5"] - pool_mu["d5"]
    sp["ex10"] = sp["d10"] - pool_mu["d10"]
    sp["ex_m15"] = sp["max15"] - pool_mu["max15"]
    sp["pool_n"] = sp.groupby(["tdt", "l3"])["code"].transform("count")
    sp = sp[sp["pool_n"] >= 5].copy()
    sp["is_tech"] = sp["l1"].apply(lambda x: any(k in str(x) for k in TECH_L1_KW))
    sp["has_plugin"] = sp["l1"].apply(lambda x: any(k in str(x) for k in PLUGIN_L1_KW))

    panel = pd.read_parquet(RD088 / "rd088_217track_2y_panel.parquet")
    v3 = pd.read_parquet(RD088 / "rd088_v3_452d_features.parquet")
    m3 = add_rank_models(v3[["trade_date", "buy_date", "yr", "qtr", "l3", "d1", "d5", "d10", "max15", "dd15", "ex_uni"]].merge(
        build_panel_ranks(panel), left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="inner"
    ))
    s_dts = set(m3[m3["rank_core5"] >= 0.65]["trade_date"])
    sp["is_s_top1"] = (sp["trk_rank"] == 1) & (sp["tdt"].isin(s_dts))

    new_feats = ["up_cap60", "dn_cap60", "net_el60", "zs_10d", "br_120", "f_hold", "turn", "act_60", "lu_20", "vr_5", "gap", "t0_ret", "fmv"]
    for f in new_feats:
        sp[f"rk_{f}"] = sp.groupby(["tdt", "l3"])[f].rank(pct=True)

    print("=== NEW FEATURES WITHIN-TRACK IC (ex5, ex10, ex_m15) ===")
    for f in new_feats[:8]:
        s = sp[[f, "ex5", "ex10", "ex_m15", "yr"]].dropna()
        ic5 = spearmanr(s[f], s["ex5"]).statistic
        ic10 = spearmanr(s[f], s["ex10"]).statistic
        icm = spearmanr(s[f], s["ex_m15"]).statistic
        s25, s26 = s[s["yr"] == "2025"], s[s["yr"] == "2026"]
        i25 = spearmanr(s25[f], s25["ex10"]).statistic
        i26 = spearmanr(s26[f], s26["ex10"]).statistic
        print(f"  {f:10s} | ic5={ic5:+.3f} | ic10={ic10:+.3f} (25:{i25:+.3f} 26:{i26:+.3f}) | ic_m15={icm:+.3f}")

    # Test clean zero-parameter rank stock pickers balancing BOTH D5/D10 alpha AND peak upside m15!
    sp["p_ortho_clean"] = ((1 - sp["rk_turn"]) + (1 - sp["rk_act_60"]) + (1 - sp["rk_lu_20"]) + sp["rk_br_120"] + sp["rk_f_hold"]) / 5.0
    sp["p_el_clean"] = (sp["rk_up_cap60"].fillna(0.5) + (1 - sp["rk_turn"]) + (1 - sp["rk_lu_20"]) + sp["rk_br_120"]) / 4.0
    sp["p_bal_clean"] = ((1 - sp["rk_turn"]) + (1 - sp["rk_lu_20"]) + sp["rk_up_cap60"].fillna(0.5) + sp["rk_f_hold"] + sp["rk_vr_5"]) / 5.0
    sp["p_cat_clean"] = ((1 - sp["rk_turn"]) + (1 - sp["rk_lu_20"]) + sp["rk_br_120"] + sp["rk_zs_10d"] + sp["rk_vr_5"]) / 5.0
    sp["p_all_pos_up"] = (sp["rk_up_cap60"].fillna(0.5) + sp["rk_vr_5"] + (1 - sp["rk_lu_20"]) + sp["rk_br_120"]) / 4.0

    for lbl, sub in [("NON-PLUGIN TRACKS", sp[~sp["has_plugin"]]), ("V3 S-TIER #1 ONLY", sp[sp["is_s_top1"]])]:
        print(f"\n=== TOP-3 EXCESS OVER SAME-TRACK POOL: {lbl} ===")
        for col, nm in [
            ("p_ortho_clean", "Orthodox+AntiCrowd (turn+act60+lu20+br+fhold)"),
            ("p_el_clean", "UpCap60+AntiCrowd+Br (up60+turn+lu20+br)"),
            ("p_bal_clean", "Balanced (up60+turn+lu20+fhold+vr5)"),
            ("p_cat_clean", "Cat+AntiCrowd (turn+lu20+br+zs10+vr5)"),
            ("p_all_pos_up", "Elastic+Ignite (up60+vr5+lu20+br)"),
        ]:
            eval_top3(sub, col, nm)


if __name__ == "__main__":
    main()

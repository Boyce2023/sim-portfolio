#!/opt/homebrew/bin/python3.13
"""Stage 3B: Drill into H7d (Ice+Red Broken Dragon), H8c (Near-Abnormal <=12%), S4.3 sketch, outliers & auction.db (1/15 rule)."""
import sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules
OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_tgb_core6_reverse_engineer_20261209")
AUCTION_DB = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/auction/auction.db"
sys.path.insert(0, str(OUT))
import s3_full_market_blind_test as s3


def drill_subfactors(df: pd.DataFrame):
    is_20cm = df["code6"].str.startswith(("300", "301", "688", "689"))
    is_10cm = ~is_20cm & (~df["code6"].str.startswith(("920", "43", "83", "87")))
    base = (
        (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool))
        & (df["t1_listed_days"] > 20) & (~df["open_zt"])
        & (df["t1_amt_yi"] > 0) & (df["amt_yi"] > 0) & df["d2_oc"].notna() & is_10cm
    )
    p_brk = base & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(1, 5) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)
    tests = [
        ("Ref_S_High_Sketch", base & df["in_s_high_sketch"]),
        ("Abn_le12_ALL", p_brk & (df["t1_min_abn_space"] <= 12.0)),
        ("Abn_le12_NonSHigh", p_brk & (df["t1_min_abn_space"] <= 12.0) & (~df["in_s_high_sketch"])),
        ("Abn_0to12_Approaching", p_brk & df["t1_min_abn_space"].gt(0.0) & df["t1_min_abn_space"].le(12.0)),
        ("Abn_le0_Triggered", p_brk & (df["t1_min_abn_space"] <= 0.0)),
        ("Abn_le12_Red", p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_intraday_ret"] > 0)),
        ("Abn_le12_Green", p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_intraday_ret"] <= 0)),
        ("Abn_le12_NoReg", p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_reg_risk_10d"] == 0)),
        ("Abn_le12_WithReg", p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_reg_risk_10d"] > 0)),
        ("Abn_le12_D1", p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_days_since_last_zt"] == 1)),
        ("Abn_le12_D1_NonSHigh", p_brk & (df["t1_min_abn_space"] <= 12.0) & (df["t1_days_since_last_zt"] == 1) & (~df["in_s_high_sketch"])),
        ("Abn_le12_D2to5", p_brk & (df["t1_min_abn_space"] <= 12.0) & df["t1_days_since_last_zt"].between(2, 5)),
        ("Ice3_Red_ALL", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0)),
        ("Ice3_Red_NonSHigh", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0) & (~df["in_s_high_sketch"])),
        ("Ice3_Red_D2to5", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0) & df["t1_days_since_last_zt"].between(2, 5)),
        ("Ice3_Red_D1", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0) & (df["t1_days_since_last_zt"] == 1)),
        ("Ice2_Red_PBrk", p_brk & (df["mkt_ice_3d_max"] >= 2) & (df["t1_intraday_ret"] > 0)),
        ("Ice3_Red_GapLo", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0) & df["open_ret"].between(-0.04, 0.025)),
        ("Union_Ice3Red_OR_Abn12", p_brk & (((df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0)) | (df["t1_min_abn_space"] <= 12.0)) & (~df["in_s_high_sketch"])),
    ]
    periods = [
        ("P1_2021_2024", (df["buy_d"] >= "2021-01-01") & (df["buy_d"] <= "2024-12-31")),
        ("P2_2025_IS", (df["buy_d"] >= "2025-01-01") & (df["buy_d"] <= "2025-12-31")),
        ("P3_2026_01_09", (df["buy_d"] >= "2026-01-01") & (df["buy_d"] <= "2026-09-30")),
        ("P4_2026_1015_1208", (df["buy_d"] >= "2026-10-15") & (df["buy_d"] <= "2026-12-08")),
        ("P5_ALL", pd.Series(True, index=df.index)),
    ]
    rows = [s3.eval_slice(df[m & pm], nm, pn) for nm, m in tests for pn, pm in periods]
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT / "stage3b_drill_metrics.csv", index=False)
    print("\n=== STAGE 3B SUB-DRILL (ALL PERIOD SUMMARY) ===")
    print(rdf[rdf["period"] == "P5_ALL"][["factor", "days", "n", "d2_80%", "ew_80%", "ex300_80%", "win_80%", "plr_80", "bl7%", "d5_80%", "exTop3_80%", "top1_ew80%", "s_high_ovlp%"]].to_string(index=False))
    piv = rdf.pivot(index="factor", columns="period", values="d2_80%").reset_index()
    print("\n=== STAGE 3B CROSS-PERIOD D2_80% ===")
    print(piv[["factor", "P1_2021_2024", "P2_2025_IS", "P3_2026_01_09", "P4_2026_1015_1208", "P5_ALL"]].to_string(index=False))

    # Top-5 outliers check (Q8)
    for tag, m in [("Abn_le12", p_brk & (df["t1_min_abn_space"] <= 12.0)), ("Ice3_Red", p_brk & (df["mkt_ice_3d_max"] >= 3) & (df["t1_intraday_ret"] > 0))]:
        sub = df.loc[m, ["buy_d", "code6", "t1_ret", "open_ret", "d1_oc", "d2_oc", "t1_min_abn_space", "mkt_ice_3d_max"]].sort_values("d2_oc", ascending=False)
        print(f"\n=== Q8 TOP-5 & BOTTOM-3 OUTLIERS: {tag} (n={len(sub)}) ===")
        print(sub.head(5).to_string(index=False))
        print(sub.tail(3).to_string(index=False))


def test_zhuque_auction_rule(df: pd.DataFrame):
    con = sqlite3.connect(AUCTION_DB)
    q = "SELECT substr(code,1,6) as code6, date as buy_d, max(amount) as auc_wan FROM snapf WHERE ts >= '09:24:50' AND ts <= '09:26:00' GROUP BY code, date"
    adf = pd.read_sql_query(q, con)
    con.close()
    adf["auc_yi"] = adf["auc_wan"] / 1e4
    sub = df[(df["buy_d"] >= "2026-09-08") & (df["buy_d"] <= "2026-11-23")].copy()
    # Compute T-1 max amt in past 20 days per code6 from full df
    df_s = df.sort_values(["code6", "buy_d"])
    t1_max20_amt = df_s.groupby("code6", sort=False)["t1_amt_yi"].rolling(20, min_periods=1).max().to_numpy()
    df_s["t1_max20_amt_yi"] = t1_max20_amt
    sub = df_s[(df_s["buy_d"] >= "2026-09-08") & (df_s["buy_d"] <= "2026-11-23")].merge(adf[["code6", "buy_d", "auc_yi"]], on=["code6", "buy_d"], how="inner")
    is_10cm = ~sub["code6"].str.startswith(("300", "301", "688", "689", "920", "43", "83", "87"))
    base = is_10cm & (~sub["is_st"].astype(bool)) & (~sub["t1_is_st"].astype(bool)) & (sub["t1_listed_days"] > 20) & (~sub["open_zt"]) & (sub["t1_amt_yi"] >= 8.0) & sub["d2_oc"].notna()
    sub["auc_vs_t1max20"] = sub["auc_yi"] / sub["t1_max20_amt_yi"].clip(lower=1e-4)
    sub["auc_vs_t1"] = sub["auc_yi"] / sub["t1_amt_yi"].clip(lower=1e-4)
    p_brk = base & (sub["t1_max_streak_20d"] >= 3) & sub["t1_days_since_last_zt"].between(1, 5) & sub["open_ret"].between(-0.055, 0.045)
    p_rel = base & sub["t1_is_zt"].astype(bool) & (sub["t1_streak"] >= 2) & (~sub["t1_is_yizi"].astype(bool)) & sub["open_ret"].between(0.0, 0.065)

    # Also test on True-4 KOLs trades in 2026-09-08..11-23!
    kol_df = pd.read_parquet(OUT / "stage2_kol_features_enriched.parquet")
    true4 = {"风一样的胖刺猬", "翔宇研股", "朱雀路作手", "玫瑰抓龙头"}
    clean_m = kol_df["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED", "HOLD_CONT"]) | ((kol_df["kol"] == "风一样的胖刺猬") & (kol_df["audit_tag"] == "ANCHOR_WATCH"))
    kt = kol_df[clean_m & kol_df["kol"].isin(true4) & (~kol_df["open_zt"])].merge(sub[["code6", "buy_d", "auc_yi", "auc_vs_t1max20", "auc_vs_t1"]], left_on=["c6", "buy_d"], right_on=["code6", "buy_d"], how="inner")

    rows = []
    for nm, m in [
        ("Brk_ALL_0908_1123", p_brk),
        ("Brk_AucGe_1_15_Max20", p_brk & (sub["auc_vs_t1max20"] >= 1.0/15.0)),
        ("Brk_AucLt_1_15_Max20", p_brk & (sub["auc_vs_t1max20"] < 1.0/15.0)),
        ("Relay2+_ALL_0908_1123", p_rel),
        ("Relay2+_AucGe_1_15_Max20", p_rel & (sub["auc_vs_t1max20"] >= 1.0/15.0)),
        ("Relay2+_AucLt_1_15_Max20", p_rel & (sub["auc_vs_t1max20"] < 1.0/15.0)),
    ]:
        s = sub[m]
        n80 = s["d2_oc"] - 0.0080
        rows.append({"bucket": nm, "days": s["buy_d"].nunique(), "n": len(s), "d2_80%": round(n80.mean()*100, 2), "win%": round((n80>0).mean()*100, 1)})
    for nm, m in [
        ("True4_WithAuc", pd.Series(True, index=kt.index)),
        ("True4_AucGe_1_15_Max20", kt["auc_vs_t1max20"] >= 1.0/15.0),
        ("True4_AucLt_1_15_Max20", kt["auc_vs_t1max20"] < 1.0/15.0),
    ]:
        s = kt[m]
        n80 = s["d2_oc"] - 0.0080
        rows.append({"bucket": nm, "days": s["buy_d"].nunique(), "n": len(s), "d2_80%": round(n80.mean()*100, 2), "win%": round((n80>0).mean()*100, 1)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "stage3b_zhuque_auction_test.csv", index=False)
    print("\n=== ZHUQUE 09:25 AUCTION >= MAX20_AMT / 15 TEST (2026-09-08..11-23) ===")
    print(res.to_string(index=False))


def main():
    df, all_dts, bms, raw_abn = s3.build_panel()
    is_20cm = df["code6"].str.startswith(("300", "301", "688", "689"))
    is_10cm = ~is_20cm & (~df["code6"].str.startswith(("920", "43", "83", "87")))
    base = (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool)) & (df["t1_listed_days"] > 20) & (~df["open_zt"]) & (df["t1_amt_yi"] > 0) & (df["amt_yi"] > 0) & df["d2_oc"].notna() & is_10cm
    df["in_s_high_sketch"] = is_10cm & (df["t1_days_since_last_zt"] == 1) & (df["t1_max_streak_20d"] >= 4) & (df["t1_intraday_ret"] > 0) & (df["t1_turn_pct"] <= 35.0) & (df["t1_reg_risk_10d"] == 0) & (df["t1_tox_90d"] == 0) & df["open_ret"].between(-0.065, 0.045)
    p_brk = base & (df["t1_max_streak_20d"] >= 3) & df["t1_days_since_last_zt"].between(1, 5) & (df["t1_amt_yi"] >= 8.0) & df["open_ret"].between(-0.055, 0.045)
    abn_df = s3.attach_abn_pool(raw_abn, df.loc[p_brk, ["code6", "t1_date"]].drop_duplicates(), all_dts, bms)
    df = df.merge(abn_df, on=["code6", "t1_date"], how="left")
    drill_subfactors(df)
    test_zhuque_auction_rule(df)


if __name__ == "__main__":
    main()

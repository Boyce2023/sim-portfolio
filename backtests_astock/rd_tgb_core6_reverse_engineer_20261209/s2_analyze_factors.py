#!/opt/homebrew/bin/python3.13
"""Stage 2B: Statistical reverse engineering across all 5 dimensions (Core vs Anti5, Winners vs Losers, Per-KOL)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_tgb_core6_reverse_engineer_20261209")


def stat_comp(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], na: str, nb: str) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in a.columns: continue
        va = pd.to_numeric(a[c], errors="coerce").dropna()
        vb = pd.to_numeric(b[c], errors="coerce").dropna()
        if len(va) == 0 or len(vb) == 0: continue
        ma, mb = float(va.mean()), float(vb.mean())
        mda, mdb = float(va.median()), float(vb.median())
        pooled_sd = np.sqrt(((va.var() if len(va)>1 else 0) + (vb.var() if len(vb)>1 else 0)) / 2.0)
        d_eff = (ma - mb) / pooled_sd if pooled_sd > 1e-9 else 0.0
        rows.append({
            "feature": c, f"{na}_n": len(va), f"{na}_mean": round(ma, 3), f"{na}_med": round(mda, 3),
            f"{nb}_n": len(vb), f"{nb}_mean": round(mb, 3), f"{nb}_med": round(mdb, 3),
            "diff_mean": round(ma - mb, 3), "cohen_d": round(d_eff, 2),
        })
    return pd.DataFrame(rows).sort_values("cohen_d", key=lambda s: s.abs(), ascending=False)


def bucket_perf(df: pd.DataFrame, masks: list[tuple[str, pd.Series]]) -> pd.DataFrame:
    rows = []
    for nm, m in masks:
        s = df[m].dropna(subset=["d2_oc"])
        if len(s) == 0:
            rows.append({"condition": nm, "n": 0, "days": 0})
            continue
        n80 = s["d2_oc"] - 0.0080
        w, l = n80[n80 > 0], n80[n80 <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else np.nan
        rows.append({
            "condition": nm, "days": int(s["buy_d"].nunique()), "n": len(s),
            "d1%": round(s["d1_oc"].mean()*100, 2),
            "d2_80%": round(n80.mean()*100, 2),
            "win%": round((n80>0).mean()*100, 1),
            "plr": round(plr, 2) if pd.notna(plr) else np.nan,
            "bl7%": round((n80 < -0.07).mean()*100, 1),
            "d5_80%": round((s["d5_oc"].dropna() - 0.008).mean()*100, 2) if s["d5_oc"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(OUT / "stage2_kol_features_enriched.parquet")
    df["d2_80"] = df["d2_oc"] - 0.0080
    # Exclude unbuyable open_zt for trading analysis (also keep full for yizi rate)
    nb = df[~df["open_zt"]].dropna(subset=["d2_oc"]).copy()

    true4_kols = {"风一样的胖刺猬", "翔宇研股", "朱雀路作手", "玫瑰抓龙头"}
    clean_mask = nb["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED", "HOLD_CONT"]) | (
        (nb["kol"] == "风一样的胖刺猬") & (nb["audit_tag"] == "ANCHOR_WATCH")
    )
    true4 = nb[clean_mask & nb["kol"].isin(true4_kols)].copy()
    clean_c6 = nb[clean_mask & (nb["group"] == "core6")].copy()
    anti5 = nb[nb["group"] == "anti5"].copy()

    feats = [
        # 1. Memory depth & height
        "t1_zt_cnt_20d", "t1_zt_cnt_60d", "t1_max_streak_20d", "t1_days_since_last_zt",
        "t1_streak", "t1_is_zt", "t1_prev1_zt", "t1_prev1_yizi",
        # 2. Broken / bombed / geometry & 09:25 auction
        "t1_is_zb", "t1_ret", "t1_open_ret", "t1_intraday_ret", "t1_lower_shadow",
        "t1_upper_shadow", "t1_was_dt_intraday", "t1_dist_ma5", "t1_dist_ma20", "t1_dd_from_20d_high",
        "t1_amt_yi", "t1_real_turn_pct", "t1_amt_ratio_5d", "t1_real_free_mcap_yi", "t1_lock_top10_pct",
        "t1_first_seal_hhmm", "t1_reopen_cnt", "t1_seal_ratio",
        "gap", "buy_gap_vs_t1_ret", "buy_open_vs_ma5", "buy_open_vs_ma20", "buy_hi_leader_yizi_cnt",
        # 3. LHB
        "t1_lhb_listed", "t1_lhb_listed_3d", "t1_lhb_youzi_net_yi", "t1_lhb_youzi_3d",
        "t1_lhb_inst_net_yi", "t1_lhb_inst_3d", "t1_lhb_quant_net_yi", "t1_lhb_quant_3d",
        "t1_lhb_lasa_buy_pct", "t1_lhb_lasa_max_3d", "t1_lhb_north_net_yi",
        # 4. Sentiment cycle
        "mkt_zt", "mkt_dt", "mkt_zb_rate", "mkt_lb_cnt", "mkt_max_streak", "mkt_up_ratio",
        "mkt_prev_lb_prem", "mkt_prev_lb_open_prem", "mkt_prev_zt_promote", "mkt_ice_streak",
        "mkt_ice_streak_3d_max", "mkt_dt_drop_ratio", "mkt_amt_ratio20", "t1_hs300_1d", "t1_hs300_5d",
        # 5. Abnormal & Reg
        "t1_space_10d100", "t1_space_30d200", "t1_min_abn_space", "t1_ord_cnt_10d",
        "t1_reg_risk_10d", "t1_reg_letter_10d", "t1_zdjk_active", "t1_tox_90d",
    ]

    c_vs_a = stat_comp(true4, anti5, feats, "True4", "Anti5")
    c_vs_a.to_csv(OUT / "stage2_true4_vs_anti5_factors.csv", index=False)
    print("=== 1. TRUE-4 CLEAN ALPHA vs ANTI-5 (TOP 30 BY |Cohen's d|) ===")
    print(c_vs_a.head(30).to_string(index=False))

    w_vs_l = stat_comp(true4[true4["d2_80"] > 0], true4[true4["d2_80"] <= 0], feats, "Win", "Loss")
    w_vs_l.to_csv(OUT / "stage2_true4_win_vs_loss.csv", index=False)
    print("\n=== 2. INSIDE TRUE-4: WINNERS vs LOSERS (TOP 25 BY |Cohen's d|) ===")
    print(w_vs_l.head(25).to_string(index=False))

    # Specific pattern bucket checks inside True4 + CleanCore6 + All_NB
    all_clean_plus = pd.concat([true4, anti5], ignore_index=True)
    buckets = [
        ("ALL True4 Clean", pd.Series(True, index=true4.index)),
        ("T1 is_zt == True (relay)", true4["t1_is_zt"] == True),
        ("T1 is_zt == False & max_streak_20d >= 3 (broken dragon!)", (~true4["t1_is_zt"].astype(bool)) & (true4["t1_max_streak_20d"] >= 3)),
        ("T1 days_since_last_zt == 1 (首阴/首断)", true4["t1_days_since_last_zt"] == 1),
        ("T1 days_since_last_zt in 2..5 (老龙断板反抽)", true4["t1_days_since_last_zt"].between(2, 5)),
        ("T1 broken dragon + T1 intraday_ret > 0 (断板真阳/反核)", (~true4["t1_is_zt"].astype(bool)) & (true4["t1_max_streak_20d"] >= 3) & (true4["t1_intraday_ret"] > 0)),
        ("T1 was_dt_intraday (翘跌停/地天长腿)", true4["t1_was_dt_intraday"] == True),
        ("T1 is_zb (昨日炸板)", true4["t1_is_zb"] == True),
        ("T1 is_zb & ret > 0 (炸板收红)", (true4["t1_is_zb"] == True) & (true4["t1_ret"] > 0)),
        ("Buy gap > T1_ret (09:25该弱不弱)", true4["buy_gap_vs_t1_ret"] > 0),
        ("Buy gap in [-4%, +3%) & broken dragon", (~true4["t1_is_zt"].astype(bool)) & (true4["t1_max_streak_20d"] >= 3) & true4["gap"].between(-0.04, 0.03)),
        ("LHB 3d listed & youzi_3d > 0", (true4["t1_lhb_listed_3d"] == True) & (true4["t1_lhb_youzi_3d"] > 0)),
        ("LHB 3d lasa_max_3d >= 20%", true4["t1_lhb_lasa_max_3d"] >= 20),
        ("LHB 3d lasa_max_3d < 15% & listed", (true4["t1_lhb_listed_3d"] == True) & (true4["t1_lhb_lasa_max_3d"].fillna(0) < 15)),
        ("Mkt ice_streak_3d_max >= 3 (连冰/破冰期)", true4["mkt_ice_streak_3d_max"] >= 3),
        ("Mkt ice_streak == 0 & prev_lb_prem > 0", (true4["mkt_ice_streak"] == 0) & (true4["mkt_prev_lb_prem"] > 0)),
        ("Near abnormal (min_abn_space <= 12%)", true4["t1_min_abn_space"] <= 12.0),
        ("Reg risk or letter > 0", (true4["t1_reg_risk_10d"] > 0) | (true4["t1_reg_letter_10d"] > 0)),
        ("Clean space > 12% & no reg", (true4["t1_min_abn_space"] > 12.0) & (true4["t1_reg_risk_10d"] == 0) & (true4["t1_reg_letter_10d"] == 0)),
    ]
    bp = bucket_perf(true4, buckets)
    bp.to_csv(OUT / "stage2_true4_pattern_buckets.csv", index=False)
    print("\n=== 3. PATTERN BREAKDOWN INSIDE TRUE-4 CLEAN POOL ===")
    print(bp.to_string(index=False))

    # Per-KOL fingerprint table
    kol_rows = []
    for kol, g in pd.concat([nb[clean_mask & (nb["group"]=="core6")], anti5]).groupby("kol"):
        n80 = g["d2_oc"] - 0.0080
        kol_rows.append({
            "kol": kol, "n": len(g), "days": g["buy_d"].nunique(), "d2_80%": round(n80.mean()*100, 2),
            "zt_t1%": round(g["t1_is_zt"].mean()*100, 1),
            "zb_t1%": round(g["t1_is_zb"].mean()*100, 1),
            "brk_drag%": round(((~g["t1_is_zt"].astype(bool)) & (g["t1_max_streak_20d"]>=3)).mean()*100, 1),
            "ds_zt_med": round(g["t1_days_since_last_zt"].median(), 1),
            "max_stk20": round(g["t1_max_streak_20d"].mean(), 2),
            "gap_med%": round(g["gap"].median()*100, 2),
            "ma5_dist%": round(g["t1_dist_ma5"].median()*100, 2),
            "real_mv": round(g["t1_real_free_mcap_yi"].median(), 1),
            "youzi3d%": round((g["t1_lhb_youzi_3d"]>0).mean()*100, 1),
            "lasa3d_med": round(g["t1_lhb_lasa_max_3d"].dropna().median(), 1) if g["t1_lhb_lasa_max_3d"].notna().any() else np.nan,
            "ice3d_med": round(g["mkt_ice_streak_3d_max"].median(), 1),
            "abn_sp_med": round(g["t1_min_abn_space"].median(), 1),
            "20cm%": round(g["c6"].str.startswith(("30","68")).mean()*100, 1),
        })
    kdf = pd.DataFrame(kol_rows).sort_values("d2_80%", ascending=False)
    kdf.to_csv(OUT / "stage2_per_kol_fingerprints.csv", index=False)
    print("\n=== 4. PER-KOL QUANTITATIVE FINGERPRINT (CLEAN ACTIONABLE vs ANTI-5) ===")
    print(kdf.to_string(index=False))


if __name__ == "__main__":
    main()

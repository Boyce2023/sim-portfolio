"""Layer 1 & Layer 2 strict-PIT 5.9Y audit of Counter-Trend Lead Factor (Stock & SW2 Sector)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/lead_factor_l47_audit_20261208"
OUT.mkdir(parents=True, exist_ok=True)


def run():
    cols = [
        "date", "code6", "is_st", "board_type", "open", "close", "pre_close",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "float_mv_yi", "is_zt", "is_yizi",
    ]
    sf = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sw = pd.read_parquet(ROOT / "sim-portfolio/data/v3_deps/sw_2021_pit_clean.parquet")
    c_col = "code" if "code" in sw.columns else [c for c in sw.columns if "code" in c.lower()][0]
    s2_col = next(c for c in sw.columns if "sw2" in c.lower() and ("name" in c.lower() or sw[c].dtype == object))
    sw["code6"] = sw[c_col].astype(str).str[:6]
    sw_map = sw.drop_duplicates("code6", keep="last").set_index("code6")[s2_col].to_dict()
    sf["sw2"] = sf["code6"].map(sw_map).fillna("UNK")
    sf = sf.sort_values(["code6", "date"]).reset_index(drop=True)

    # Strict-PIT calendar index & T+1 open buyable forward returns (T+1 open -> T+k close)
    dates = sorted(sf["date"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    sf["di"] = sf["date"].map(d2i)
    g = sf.groupby("code6", sort=False)
    sf["r5"] = g["close"].transform(lambda s: s / s.shift(5) - 1.0)
    sf["up_cnt5"] = g["ret"].transform(lambda s: (s > 0).rolling(5).sum())
    sf["min_r5"] = g["ret"].transform(lambda s: s.rolling(5).min())
    sf["next_open"] = g["open"].shift(-1)
    sf["next_yizi"] = g["is_yizi"].shift(-1).fillna(False)
    sf["next_oret"] = g["open_ret"].shift(-1).fillna(0.0)
    sf["next_di"] = g["di"].shift(-1)
    lim = np.where(sf["board_type"].isin(["20cm", "30cm"]), 0.195, 0.095)
    buyable = (sf["next_di"] - sf["di"] == 1) & (~sf["next_yizi"]) & (sf["next_oret"] < lim) & (sf["next_open"] > 0)
    for k in (5, 10, 20):
        ck = g["close"].shift(-k)
        dk = g["di"].shift(-k)
        sf[f"fwd_{k}"] = np.where(buyable & (dk - sf["di"] == k), ck / sf["next_open"] - 1.0, np.nan)

    # CSI300 & All-A EW & SW2 5d returns + forward returns
    c3 = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
    dc = "date" if "date" in c3.columns else c3.columns[0]
    cc = "close" if "close" in c3.columns else [c for c in c3.columns if "close" in c.lower()][0]
    c3["date"] = pd.to_datetime(c3[dc]).dt.strftime("%Y-%m-%d")
    c3 = c3.sort_values("date").drop_duplicates("date").set_index("date")[cc]
    c3_f = {k: (c3.shift(-k) / c3.shift(-1) - 1.0) for k in (5, 10, 20)}  # T+1->T+k proxy

    ew_d = sf.groupby("date")["ret"].mean()
    ew_5d = (1 + ew_d).rolling(5).apply(np.prod, raw=True) - 1.0
    sw_d = sf.groupby(["date", "sw2"])["ret"].mean().unstack()
    sw_5d = (1 + sw_d).rolling(5).apply(np.prod, raw=True) - 1.0
    sw_f = {k: ((1 + sw_d).rolling(k).apply(np.prod, raw=True) - 1.0).shift(-k) for k in (5, 10, 20)}
    ew_f = {k: ((1 + ew_d).rolling(k).apply(np.prod, raw=True) - 1.0).shift(-k) for k in (5, 10, 20)}

    sf["ew_5d"] = sf["date"].map(ew_5d)
    sw_5d_s = sw_5d.stack().rename("sw2_5d")
    sf = sf.merge(sw_5d_s.reset_index(), on=["date", "sw2"], how="left")
    for k in (5, 10, 20):
        sf[f"c3_f{k}"] = sf["date"].map(c3_f[k])

    # Layer 1: Stock Counter-Trend Leader (strict PIT on T close)
    liq = (~sf["is_st"]) & (sf["float_mv_yi"] >= 60.0) & (sf["amt_20d_mean"] >= 4.0)
    mkt_or_sw_dn = (sf["ew_5d"] <= 0.0) | (sf["sw2_5d"] <= 0.0)
    lead_core = (
        liq & (sf["r5"] >= 0.03)
        & ((sf["r5"] - sf["sw2_5d"]) >= 0.05) & ((sf["r5"] - sf["ew_5d"]) >= 0.05)
        & (sf["up_cnt5"] >= 3) & (sf["min_r5"] >= -0.04)
    )
    sf["lead_all"] = lead_core
    sf["lead_ct"] = lead_core & mkt_or_sw_dn
    sf["lead_ct_strict"] = lead_core & (sf["ew_5d"] <= -0.01)

    # Layer 2: SW2 Sector Bellwether Lead Count
    sw_lead = sf[sf["lead_ct"]].groupby(["date", "sw2"])["code6"].count().rename("sw_lead_cnt")
    sw_panel = sw_5d_s.reset_index().merge(sw_lead.reset_index(), on=["date", "sw2"], how="left")
    sw_panel["sw_lead_cnt"] = sw_panel["sw_lead_cnt"].fillna(0).astype(int)
    sw_panel["ew_5d"] = sw_panel["date"].map(ew_5d)
    sw_panel["sw_resil"] = (sw_panel["sw2_5d"] >= sw_panel["ew_5d"])
    for k in (5, 10, 20):
        sw_panel = sw_panel.merge(sw_f[k].stack().rename(f"sw_f{k}").reset_index(), on=["date", "sw2"], how="left")
        sw_panel[f"ew_f{k}"] = sw_panel["date"].map(ew_f[k])
        sw_panel[f"c3_f{k}"] = sw_panel["date"].map(c3_f[k])

    # Save strict-PIT flags for Layer 3 L4.7 overlay backtest
    sf.loc[sf["lead_all"], ["date", "code6", "sw2", "lead_all", "lead_ct", "lead_ct_strict"]].to_parquet(OUT / "stock_lead_flags.parquet", index=False)
    sw_panel[["date", "sw2", "sw_lead_cnt", "sw_resil", "ew_5d", "sw2_5d"]].to_parquet(OUT / "sw2_lead_flags.parquet", index=False)

    # Print Layer 1 results (equal-weight by date + net excess vs CSI300, 5Y / 3Y / OOS)
    print("=== LAYER 1: Stock Counter-Trend Lead (Liquid >=60亿 & amt20>=4亿, Buyable T+1 Open) ===")
    for pnm, d0 in [("5Y(2021+)", "2021-01-01"), ("3Y(2024+)", "2024-01-01"), ("OOS(2025.07+)", "2025-07-01")]:
        print(f"\n--- {pnm} ---")
        sub = sf[(sf["date"] >= d0) & liq]
        for nm, m in [
            ("流动股池基准(all liq)", pd.Series(True, index=sub.index)),
            ("强势先行_全市场环境(lead_all)", sub["lead_all"]),
            ("逆势先行_大盘或板块跌(lead_ct)", sub["lead_ct"]),
            ("强逆势先行_大盘5日跌>1%", sub["lead_ct_strict"]),
        ]:
            x = sub[m].dropna(subset=["fwd_10"])
            if len(x) < 20: continue
            # Equal-weight by date (D15 anti-clustering!)
            by_d = x.groupby("date")[["fwd_5", "fwd_10", "fwd_20", "c3_f5", "c3_f10", "c3_f20"]].mean()
            wr10 = (by_d["fwd_10"] > 0).mean() * 100
            ex5 = (by_d["fwd_5"] - by_d["c3_f5"]).mean() * 100
            ex10 = (by_d["fwd_10"] - by_d["c3_f10"]).mean() * 100
            ex20 = (by_d["fwd_20"] - by_d["c3_f20"]).mean() * 100
            print(f"  {nm:28s} D={len(by_d):4d} N={len(x):6d} | T+5={by_d['fwd_5'].mean()*100:+5.2f}%(超C300 {ex5:+5.2f}%) | T+10={by_d['fwd_10'].mean()*100:+5.2f}%(超{ex10:+5.2f}%, WR={wr10:4.1f}%) | T+20={by_d['fwd_20'].mean()*100:+5.2f}%(超{ex20:+5.2f}%)")

    # Print Layer 2 results (SW2 sector forward returns when bellwethers lead!)
    print("\n=== LAYER 2: SW2 Sector Bellwether Lead -> Sector Forward Return (Equal-Weight by Date) ===")
    for pnm, d0 in [("5Y(2021+)", "2021-01-01"), ("3Y(2024+)", "2024-01-01"), ("OOS(2025.07+)", "2025-07-01")]:
        print(f"\n--- {pnm} ---")
        sp = sw_panel[sw_panel["date"] >= d0]
        for nm, m in [
            ("无先行中军(cnt=0)", sp["sw_lead_cnt"] == 0),
            ("有1只逆势中军(cnt=1)", sp["sw_lead_cnt"] == 1),
            ("有>=2只逆势中军(cnt>=2)", sp["sw_lead_cnt"] >= 2),
            ("有>=2只中军且板块抗跌(resil)", (sp["sw_lead_cnt"] >= 2) & sp["sw_resil"]),
            ("大盘5日跌时 cnt>=2且抗跌", (sp["ew_5d"] <= 0) & (sp["sw_lead_cnt"] >= 2) & sp["sw_resil"]),
        ]:
            x = sp[m].dropna(subset=["sw_f10"])
            if len(x) < 20: continue
            by_d = x.groupby("date")[["sw_f5", "sw_f10", "sw_f20", "ew_f5", "ew_f10", "ew_f20", "c3_f10"]].mean()
            ex_ew5 = (by_d["sw_f5"] - by_d["ew_f5"]).mean() * 100
            ex_ew10 = (by_d["sw_f10"] - by_d["ew_f10"]).mean() * 100
            ex_ew20 = (by_d["sw_f20"] - by_d["ew_f20"]).mean() * 100
            ex_c310 = (by_d["sw_f10"] - by_d["c3_f10"]).mean() * 100
            wr10 = (by_d["sw_f10"] > by_d["ew_f10"]).mean() * 100
            print(f"  {nm:28s} D={len(by_d):4d} N={len(x):6d} | T+5超EW={ex_ew5:+5.2f}% | T+10={by_d['sw_f10'].mean()*100:+5.2f}%(超EW {ex_ew10:+5.2f}% 超C300 {ex_c310:+5.2f}% 跑赢EW率={wr10:4.1f}%) | T+20超EW={ex_ew20:+5.2f}%")


if __name__ == "__main__":
    run()

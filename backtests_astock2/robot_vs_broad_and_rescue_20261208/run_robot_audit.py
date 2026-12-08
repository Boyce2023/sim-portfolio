"""5.9Y empirical audit: Humanoid Robot vs Broad Indices & State-Team/Policy Rescue."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/robot_vs_broad_and_rescue_20261208"
OUT.mkdir(parents=True, exist_ok=True)

CORE15 = [
    "002050", "601689", "688017", "603728", "002472",
    "603009", "603667", "002896", "603662", "688160",
    "003021", "301368", "300503", "002747", "300124",
]


def fwd_cum(s: pd.Series, k: int) -> pd.Series:
    a = s.fillna(0.0).to_numpy()
    out = np.full(len(a), np.nan)
    for i in range(len(a) - k):
        out[i] = (np.prod(1.0 + a[i + 1 : i + 1 + k]) - 1.0) * 100.0
    return pd.Series(out, index=s.index)


def run():
    sf = pd.read_parquet(
        ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "ret", "float_mv_yi", "board_type", "is_st"],
    )
    ew = sf.groupby("date")["ret"].mean().rename("ew_ret")

    # Build cap-weighted broad index proxies (CYB 30*, STAR 68*, SmallCap CSI1000 proxy)
    sf_ok = sf[~sf["is_st"]].copy()
    sf_ok["w"] = sf_ok["float_mv_yi"].clip(lower=0.0).fillna(0.0)
    def wret(sub):
        return (sub["ret"] * sub["w"]).groupby(sub["date"]).sum() / sub["w"].groupby(sub["date"]).sum().clip(lower=1e-6)
    cyb = wret(sf_ok[sf_ok["code6"].str.startswith("30")]).rename("cyb_ret")
    star = wret(sf_ok[sf_ok["code6"].str.startswith("68")]).rename("star_ret")
    # Small-cap proxy (CSI1000-like: float_mv between 30 and 150 yi)
    sm1000 = sf_ok[(sf_ok["float_mv_yi"] >= 30) & (sf_ok["float_mv_yi"] <= 150)].groupby("date")["ret"].mean().rename("csi1000_px")
    core15 = sf_ok[sf_ok["code6"].isin(CORE15)].groupby("date")["ret"].mean().rename("robot_core15")

    c3 = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
    dc = "date" if "date" in c3.columns else c3.columns[0]
    cc = "close" if "close" in c3.columns else [c for c in c3.columns if "close" in c.lower()][0]
    c3["date"] = pd.to_datetime(c3[dc]).dt.strftime("%Y-%m-%d")
    c3 = c3.sort_values("date").drop_duplicates("date").set_index("date")[cc]
    c3_ret = c3.pct_change().rename("c3_ret")

    ce = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/l47_concept_correlation_20261207/concept_daily_excess_ew.parquet")
    ce["date"] = ce["trade_date"].astype(str).str[:10]
    ce = ce.set_index("date").drop(columns=["trade_date"])
    # Recover raw daily returns of all 60 concepts = excess_ew + ew
    raw60 = ce.add(ew.reindex(ce.index), axis=0)

    pan = pd.concat([ew, c3_ret, cyb, star, sm1000, core15], axis=1).reindex(ce.index)
    pan["robot_raw"] = raw60["SUB_HUMANOID_ROBOT"]
    pan["robot_ex_ew"] = ce["SUB_HUMANOID_ROBOT"]
    pan["robot_ex_c3"] = pan["robot_raw"] - pan["c3_ret"]
    pan["sm_minus_c3"] = pan["csi1000_px"] - pan["c3_ret"]
    pan["c3_r20"] = (1 + pan["c3_ret"]).rolling(20).apply(np.prod, raw=True) - 1
    pan["ew_r20"] = (1 + pan["ew_ret"]).rolling(20).apply(np.prod, raw=True) - 1

    # ================= PART 1: Correlation, Up/Down Beta & Lead-Lag =================
    print("=== PART 1: Robot vs Broad Indices Correlation & Asymmetric Beta ===")
    for pnm, d0 in [("5Y(2021-2026)", "2021-01-01"), ("3Y(2024-2026)", "2024-01-01"), ("1.5Y(2025.07+)", "2025-07-01")]:
        s = pan[pan.index >= d0].dropna()
        print(f"\n--- {pnm} (N={len(s)} days) ---")
        for bnm, bcol in [("沪深300", "c3_ret"), ("创业板", "cyb_ret"), ("科创板", "star_ret"), ("中证1000代理", "csi1000_px"), ("全A等权", "ew_ret")]:
            corr_all = s["robot_raw"].corr(s[bcol])
            corr_c15 = s["robot_core15"].corr(s[bcol])
            corr_ex = s["robot_ex_ew"].corr(s[bcol])
            beta_all = np.cov(s["robot_raw"], s[bcol])[0, 1] / np.var(s[bcol])
            up = s[s[bcol] > 0.005]; dn = s[s[bcol] < -0.005]
            b_up = (up["robot_raw"].mean() / up[bcol].mean()) if len(up) > 5 else np.nan
            b_dn = (dn["robot_raw"].mean() / dn[bcol].mean()) if len(dn) > 5 else np.nan
            b15_up = (up["robot_core15"].mean() / up[bcol].mean()) if len(up) > 5 else np.nan
            b15_dn = (dn["robot_core15"].mean() / dn[bcol].mean()) if len(dn) > 5 else np.nan
            print(f"  vs {bnm:8s} | corr(全池/15龙)={corr_all:.3f}/{corr_c15:.3f} 超额corr={corr_ex:+.3f} | Beta={beta_all:.2f} | 涨日倍率={b_up:.2f}x(15龙{b15_up:.2f}x) 跌日倍率={b_dn:.2f}x(15龙{b15_dn:.2f}x)")
        print(f"  机器人超额(减全A) vs 大小盘剪刀差(中证1000-沪深300) corr = {s['robot_ex_ew'].corr(s['sm_minus_c3']):+.3f} | 15龙超额 vs 剪刀差 = {(s['robot_core15']-s['ew_ret']).corr(s['sm_minus_c3']):+.3f}")
        # Lead-lag vs CSI300 & EW (-3..+3 days)
        ll = [f"lag{k:+d}={s['robot_raw'].corr(s['c3_ret'].shift(k)):+.3f}" for k in (-3, -2, -1, 0, 1, 2, 3)]
        print("  领先滞后(lag<0表示机器人领先沪深300):", " ".join(ll))

    # ================= PART 2: Rescue Events (Policy Rescue & Price-Reversal Rescue) =================
    me = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet")
    dp = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet")
    dp["date"] = pd.to_datetime(dp["date"]).dt.strftime("%Y-%m-%d")
    dp = dp.set_index("date")
    pan["up_ratio"] = dp["up_ratio"].reindex(pan.index)

    # Deduplicate event dates with 10-day cooldown
    def dedup_dates(dts, cooldown=10):
        idx_map = {d: i for i, d in enumerate(pan.index)}
        out, last_i = [], -999
        for d in sorted(set(dts)):
            if d in idx_map and idx_map[d] - last_i >= cooldown:
                out.append(d); last_i = idx_map[d]
        return out

    # Event Set A: Strong policy rescue (market_rescue_signal == 2) split into 真反攻 vs 弱托底
    res2_all = dedup_dates(me[me["market_rescue_signal"] == 2]["tradable_date"].dropna().astype(str))
    res2_strong = [d for d in res2_all if (pan.loc[d, "c3_ret"] >= 0.015 or (pan.loc[d, "up_ratio"] >= 0.75))]
    res2_weak = [d for d in res2_all if d not in res2_strong]

    # Event Set B: Deep-drawdown price-reversal rescue (20d EW or C3 <= -7% AND today C3>=1.5% or EW>=2.0%)
    raw_px_res = pan.index[((pan["ew_r20"].shift(1) <= -0.07) | (pan["c3_r20"].shift(1) <= -0.07)) & ((pan["c3_ret"] >= 0.015) | (pan["ew_ret"] >= 0.020))]
    px_res = dedup_dates(raw_px_res, cooldown=15)

    # Precompute forward T+1/5/10/20 for pan & all 60 concepts
    f_cols = {}
    for col in ["robot_raw", "robot_core15", "c3_ret", "cyb_ret", "csi1000_px", "ew_ret"]:
        for k in (1, 5, 10, 20):
            f_cols[(col, k)] = fwd_cum(pan[col], k)
    f60_5 = pd.DataFrame({c: fwd_cum(raw60[c], 5) for c in raw60.columns})
    f60_20 = pd.DataFrame({c: fwd_cum(raw60[c], 20) for c in raw60.columns})

    print("\n=== PART 2: Robot Performance After Rescue Events + Rank Among 60 Mainlines ===")
    for ename, edts in [
        ("政策强救市_全部(signal=2,10d去重)", res2_all),
        ("  其中: 政策真反攻(当日大阳/普涨>=75%)", res2_strong),
        ("  其中: 政策弱托底(当日未放量普涨)", res2_weak),
        ("急跌后大阳救市反转(20d跌>=7%后大反攻)", px_res),
    ]:
        if not edts: continue
        print(f"\n>>> {ename} (N={len(edts)})")
        for k in (1, 5, 10, 20):
            rb = f_cols[("robot_raw", k)].reindex(edts).dropna()
            r15 = f_cols[("robot_core15", k)].reindex(edts).dropna()
            c3k = f_cols[("c3_ret", k)].reindex(edts).dropna()
            ewk = f_cols[("ew_ret", k)].reindex(edts).dropna()
            wr = (rb > 0).mean() * 100
            wr_c3 = (rb > c3k).mean() * 100
            print(f"  T+{k:2d}: 机器人={rb.mean():+6.2f}%(15龙{r15.mean():+6.2f}%) | 沪深300={c3k.mean():+5.2f}% 全A等权={ewk.mean():+5.2f}% | 超C300={(rb-c3k).mean():+5.2f}% 超EW={(rb-ewk).mean():+5.2f}% | 胜率={wr:4.1f}% 跑赢300={wr_c3:4.1f}%")
        # 60-mainline ranking at T+5 and T+20
        r5 = f60_5.reindex(edts).mean().sort_values(ascending=False)
        r20 = f60_20.reindex(edts).mean().sort_values(ascending=False)
        rk5 = list(r5.index).index("SUB_HUMANOID_ROBOT") + 1
        rk20 = list(r20.index).index("SUB_HUMANOID_ROBOT") + 1
        print(f"  [60主线横向排名] T+5 排第 {rk5}/60 (前3: {', '.join(f'{x}:{r5[x]:+.1f}%' for x in r5.index[:3])})")
        print(f"  [60主线横向排名] T+20 排第 {rk20}/60 (前3: {', '.join(f'{x}:{r20[x]:+.1f}%' for x in r20.index[:3])})")

    # ================= PART 3: Iconic Historical Rescue Days Case-by-Case =================
    print("\n=== PART 3: Iconic Historical Rescue Days (T+5 & T+20 Realized) ===")
    iconic = [
        ("2022-03-16", "金融委316救市"),
        ("2022-04-27", "上海疫情427见底"),
        ("2024-02-06", "2024小微盘崩盘汇金救市"),
        ("2024-09-24", "924央行政策大反攻"),
        ("2025-04-08", "2025关税战汇金救市"),
    ]
    # Add latest 2026 deep-drawdown reversal if any
    px26 = [d for d in px_res if d >= "2026-01-01"]
    for d in px26[-2:]:
        iconic.append((d, f"2026急跌大反攻({d})"))
    for d, lbl in iconic:
        if d not in pan.index: continue
        t0_rb = pan.loc[d, "robot_raw"] * 100; t0_c3 = pan.loc[d, "c3_ret"] * 100
        r5_rb = f_cols[("robot_raw", 5)].loc[d]; r5_15 = f_cols[("robot_core15", 5)].loc[d]; r5_c3 = f_cols[("c3_ret", 5)].loc[d]; r5_ew = f_cols[("ew_ret", 5)].loc[d]
        r20_rb = f_cols[("robot_raw", 20)].loc[d]; r20_15 = f_cols[("robot_core15", 20)].loc[d]; r20_c3 = f_cols[("c3_ret", 20)].loc[d]; r20_ew = f_cols[("ew_ret", 20)].loc[d]
        rk20_d = int((f60_20.loc[d].rank(ascending=False)).loc["SUB_HUMANOID_ROBOT"]) if pd.notna(r20_rb) else -1
        print(f"  {d} {lbl:18s} | 当日: 机{t0_rb:+5.1f}% vs 300 {t0_c3:+5.1f}% | T+5: 机{r5_rb:+6.1f}%(15龙{r5_15:+6.1f}%) 300{r5_c3:+5.1f}% EW{r5_ew:+5.1f}% | T+20: 机{r20_rb:+6.1f}%(15龙{r20_15:+6.1f}%) 300{r20_c3:+5.1f}% EW{r20_ew:+5.1f}% [60主线第{rk20_d}名]")


if __name__ == "__main__":
    run()

"""5.9Y strict-PIT audit: What surges on Rescue Day 0, and do Rescue Leaders keep rising for T+5/10/20/40?"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rescue_leader_persistence_20261208"
OUT.mkdir(parents=True, exist_ok=True)


def fwd_cum(df: pd.DataFrame, k: int) -> pd.DataFrame:
    # Causal forward cumulative return from T+1 to T+k (%)
    arr = df.fillna(0.0).to_numpy(dtype=np.float64)
    T, K = arr.shape
    out = np.full((T, K), np.nan)
    for i in range(T - k):
        out[i] = (np.prod(1.0 + arr[i + 1 : i + 1 + k], axis=0) - 1.0) * 100.0
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def run():
    sf = pd.read_parquet(
        ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "ret"],
    )
    ew = sf.groupby("date")["ret"].mean().rename("ew_ret")

    c3 = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
    dc = "date" if "date" in c3.columns else c3.columns[0]
    cc = "close" if "close" in c3.columns else [c for c in c3.columns if "close" in c.lower()][0]
    c3["date"] = pd.to_datetime(c3[dc]).dt.strftime("%Y-%m-%d")
    c3 = c3.sort_values("date").drop_duplicates("date").set_index("date")[cc].pct_change().rename("c3_ret")

    ce = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/l47_concept_correlation_20261207/concept_daily_excess_ew.parquet")
    ce["date"] = ce["trade_date"].astype(str).str[:10]
    ce = ce.set_index("date").drop(columns=["trade_date"])
    raw60 = ce.add(ew.reindex(ce.index), axis=0)
    # Also compute 2-day D0+D1 return for Day-0..1 leader test
    raw60_2d = (1 + raw60) * (1 + raw60.shift(1)) - 1.0

    # Map sub_id -> Chinese name if available
    zov = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet", columns=["fam_id", "fam_name"]).dropna().drop_duplicates("fam_id")
    nm_map = dict(zip(zov["fam_id"], zov["fam_name"]))
    def cn(x): return nm_map.get(x, x.replace("SUB_", ""))

    # Load policy rescue events & daily panel
    me = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet")
    dp = pd.read_parquet(ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet")
    dp["date"] = pd.to_datetime(dp["date"]).dt.strftime("%Y-%m-%d")
    dp = dp.set_index("date")

    idx_map = {d: i for i, d in enumerate(raw60.index)}
    def dedup(dts, cd=12):
        out, last = [], -999
        for d in sorted(set(dts)):
            if d in idx_map and idx_map[d] - last >= cd:
                out.append(d); last = idx_map[d]
        return out

    ew_s = ew.reindex(raw60.index)
    c3_s = c3.reindex(raw60.index)
    up_s = dp["up_ratio"].reindex(raw60.index)
    ew_r20 = (1 + ew_s).rolling(20).apply(np.prod, raw=True) - 1
    c3_r20 = (1 + c3_s).rolling(20).apply(np.prod, raw=True) - 1

    res2_all = dedup(me[me["market_rescue_signal"] == 2]["tradable_date"].dropna().astype(str), cd=12)
    res2_strong = [d for d in res2_all if (c3_s.loc[d] >= 0.015 or up_s.loc[d] >= 0.75)]
    res2_weak = [d for d in res2_all if d not in res2_strong]
    px_res = dedup(raw60.index[((ew_r20.shift(1) <= -0.07) | (c3_r20.shift(1) <= -0.07)) & ((c3_s >= 0.015) | (ew_s >= 0.020))], cd=15)

    # Precompute forward T+5/10/20/40 for all 60 concepts + CSI300 + EW
    f60 = {k: fwd_cum(raw60, k) for k in (5, 10, 20, 40)}
    fc3 = {k: fwd_cum(c3_s.to_frame(), k)["c3_ret"] for k in (5, 10, 20, 40)}
    few = {k: fwd_cum(ew_s.to_frame(), k)["ew_ret"] for k in (5, 10, 20, 40)}

    # ================= PART 1: Do Day-0 Rescue Leaders Keep Rising? (Strict Causal Test) =================
    print("=== PART 1: Strict Causal Persistence Test (Buy Day-0 Top-3/Top-5 Rescue Leaders at T+1 Open) ===")
    for ename, edts in [
        ("政策强救市_全部(N_dedup)", res2_all),
        ("  政策真反攻(大阳/普涨>=75%)", res2_strong),
        ("  政策弱托底(未普涨)", res2_weak),
        ("急跌大阳反转救市(20d跌>=7%)", px_res),
    ]:
        print(f"\n>>> {ename} (N={len(edts)})")
        for k in (5, 10, 20, 40):
            top3_r, top5_r, bot10_r, c3_r, ew_r, overlap5_in_top10, rank_corrs = [], [], [], [], [], [], []
            for d in edts:
                if d not in f60[k].index or f60[k].loc[d].isna().all(): continue
                d0_rank = raw60.loc[d].dropna().sort_values(ascending=False)
                fk_row = f60[k].loc[d].reindex(d0_rank.index).dropna()
                if len(fk_row) < 30: continue
                top3_r.append(fk_row.iloc[:3].mean())
                top5_r.append(fk_row.iloc[:5].mean())
                bot10_r.append(fk_row.iloc[-10:].mean())
                c3_r.append(float(fc3[k].loc[d]))
                ew_r.append(float(few[k].loc[d]))
                top10_fwd = set(fk_row.sort_values(ascending=False).index[:10])
                overlap5_in_top10.append(len(set(d0_rank.index[:5]) & top10_fwd) / 5.0 * 100.0)
                rank_corrs.append(d0_rank.reindex(fk_row.index).corr(fk_row, method="spearman"))
            if not top3_r: continue
            t3, t5, b10 = np.mean(top3_r), np.mean(top5_r), np.mean(bot10_r)
            mc3, mew = np.mean(c3_r), np.mean(ew_r)
            wr3 = np.mean([x > y for x, y in zip(top3_r, ew_r)]) * 100
            wr3_c3 = np.mean([x > y for x, y in zip(top3_r, c3_r)]) * 100
            print(
                f"  T+{k:2d} (n={len(top3_r):2d}): 首日Top3={t3:+6.2f}% (超EW {t3-mew:+5.2f}%, 超300 {t3-mc3:+5.2f}%, 胜EW率={wr3:4.1f}%)"
                f" | 首日Top5={t5:+6.2f}% | 首日后10={b10:+6.2f}% | 首日Top5留在T+{k}前10={np.mean(overlap5_in_top10):4.1f}% | 秩相关={np.nanmean(rank_corrs):+.3f}"
            )

    # ================= PART 2: Which Sectors Consistently Win After Rescue (60-Mainline Leaderboard) =================
    print("\n=== PART 2: 60-Mainline Rescue Leaderboard (Policy Strong Rescue N=20 & Price-Reversal Rescue N=20) ===")
    for ename, edts in [("政策强救市(N=20)", res2_all), ("急跌反转救市(N=20)", px_res)]:
        m20 = f60[20].reindex(edts).mean()
        w20 = (f60[20].reindex(edts).gt(few[20].reindex(edts), axis=0)).mean() * 100
        m5 = f60[5].reindex(edts).mean()
        tbl = pd.DataFrame({"T5": m5, "T20": m20, "WinEW20": w20}).sort_values("T20", ascending=False)
        print(f"\n--- {ename} T+20 Top 10 ---")
        for c, r in tbl.head(10).iterrows():
            print(f"  {cn(c):18s} | T+5={r['T5']:+6.2f}% | T+20={r['T20']:+6.2f}% | 跑赢全A胜率={r['WinEW20']:5.1f}%")
        print(f"--- {ename} T+20 Bottom 5 (救市后最拖后腿) ---")
        for c, r in tbl.tail(5).iterrows():
            print(f"  {cn(c):18s} | T+5={r['T5']:+6.2f}% | T+20={r['T20']:+6.2f}% | 跑赢全A胜率={r['WinEW20']:5.1f}%")

    # ================= PART 3: Iconic Rescue Waves Case-by-Case (Day 0 Top 3 vs T+20 & T+40 True Top 3) =================
    print("\n=== PART 3: Iconic Major Rescues (2021-2026) — Day 0 Leaders vs True T+20 / T+40 Winners ===")
    iconic = [
        ("2022-03-16", "金融委316救市"),
        ("2022-04-27", "上海疫情427大底"),
        ("2023-08-28", "印花税减半救市"),
        ("2024-02-06", "2024小微盘崩盘汇金救市"),
        ("2024-09-24", "924央行政策大反攻"),
        ("2025-04-08", "2025关税战汇金救市"),
        ("2026-11-23", "2026-11-23融资保证金80%"),
        ("2026-11-30", "2026-11-30国常会平准稳市"),
    ]
    for d, lbl in iconic:
        if d not in raw60.index: continue
        d0 = raw60.loc[d].dropna().sort_values(ascending=False)
        d0_str = ", ".join(f"{cn(c)}({d0[c]*100:+.1f}%)" for c in d0.index[:3])
        f20_s = f60[20].loc[d].dropna().sort_values(ascending=False)
        f20_str = ", ".join(f"{cn(c)}({f20_s[c]:+.1f}%)" for c in f20_s.index[:3]) if len(f20_s) else "不足20日"
        # Also show how Day-0 top3 actually performed over T+20
        d0_t20 = ", ".join(f"{cn(c)}({f60[20].loc[d, c]:+.1f}%)" for c in d0.index[:3]) if len(f20_s) else "待观察"
        f5_s = f60[5].loc[d].dropna().sort_values(ascending=False)
        f5_str = ", ".join(f"{cn(c)}({f5_s[c]:+.1f}%)" for c in f5_s.index[:3]) if len(f5_s) else "不足5日"
        print(f"\n  [{d} {lbl}] (沪深300当日{c3_s.loc[d]*100:+.1f}%, T+20={fc3[20].loc[d] if pd.notna(fc3[20].loc[d]) else np.nan:+.1f}%)")
        print(f"    首日领涨Top3: {d0_str}")
        print(f"    首日Top3后续T+20实际: {d0_t20}")
        print(f"    真正T+5领涨Top3 : {f5_str}")
        print(f"    真正T+20一直涨Top3: {f20_str}")


if __name__ == "__main__":
    run()

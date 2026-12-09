#!/opt/homebrew/bin/python3.13
"""Strict-PIT D15+Q8 Backtest of Top 30 Taoguba Daily-Calling KOLs vs Stock Prices & CSI300."""
import json, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
POSTS_FP = OUT_DIR / "tgb_kol_posts_parsed_v2.json"
PRICE_PQ = Path("sim-portfolio/data/cn_hk_price_db/a_daily.parquet")


def fetch_hs300() -> dict[str, float]:
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,2026-07-15,2026-12-09,150,qfq"
    d = json.loads(urllib.request.urlopen(url, timeout=8).read().decode("utf-8"))
    arr = d["data"]["sh000300"].get("day") or d["data"]["sh000300"].get("qfqday")
    df = pd.DataFrame([{"d": x[0], "o": float(x[1]), "c": float(x[2])} for x in arr]).sort_values("d")
    df["d2_c"] = df["c"].shift(-1)
    df["d2_oc"] = df["d2_c"] / df["o"] - 1.0
    return dict(zip(df["d"], df["d2_oc"]))


def load_prices() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(PRICE_PQ, columns=["ticker", "date", "open", "high", "low", "close"])
    df["d"] = df["date"].astype(str).str[:10]
    df = df[df["d"] >= "2026-07-20"].copy()
    df["c6"] = df["ticker"].astype(str).str[:6]
    df = df.sort_values(["c6", "d"])
    df["pre_c"] = df.groupby("c6")["close"].shift(1)
    df["gap"] = df["open"] / df["pre_c"] - 1.0
    df["d1_oc"] = df["close"] / df["open"] - 1.0
    df["d2_oc"] = df.groupby("c6")["close"].shift(-1) / df["open"] - 1.0
    df["d3_oc"] = df.groupby("c6")["close"].shift(-2) / df["open"] - 1.0
    df["d5_oc"] = df.groupby("c6")["close"].shift(-4) / df["open"] - 1.0
    tdates = sorted(df["d"].unique())
    return df.set_index(["c6", "d"]), tdates


def next_td(pub_dt: str, tdates: list[str]) -> str | None:
    d, hm = pub_dt[:10], pub_dt[11:16] if len(pub_dt) >= 16 else "18:00"
    for td in tdates:
        if td > d or (td == d and hm < "09:20"):
            return td
    return None


def main() -> int:
    posts = json.loads(POSTS_FP.read_text(encoding="utf-8"))
    px, tdates = load_prices()
    hs300_d2 = fetch_hs300()
    recs = []
    for p in posts:
        if p["n_codes"] == 0 or p["n_codes"] > 25:
            continue
        buy_d = next_td(p["pub_dt"], tdates)
        if not buy_d or buy_d > "2026-12-07":
            continue
        # Forward picks: fwd section top 3 (fallback to title_codes then top_body_codes)
        fwd = p["fwd_codes"][:3] or p["title_codes"][:3] or p["top_body_codes"][:3]
        core = p["top_body_codes"][:3]
        for tier, codes in [("fwd_top3", fwd), ("body_top3", core)]:
            for c6 in codes:
                if (c6, buy_d) not in px.index:
                    continue
                r = px.loc[(c6, buy_d)]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                if pd.isna(r["gap"]) or pd.isna(r["d1_oc"]):
                    continue
                lim = 0.195 if c6.startswith(("300", "301", "688", "689")) else 0.095
                recs.append({
                    "kol": p["kol"], "uid": p["uid"], "pid": p["pid"], "title": p["title"],
                    "pub_dt": p["pub_dt"], "buy_d": buy_d, "ym": buy_d[:7], "tier": tier, "c6": c6,
                    "is_yizi": bool(r["gap"] >= lim), "gap": float(r["gap"]), "d1_oc": float(r["d1_oc"]),
                    "d2_oc": float(r["d2_oc"]) if pd.notna(r["d2_oc"]) else np.nan,
                    "d3_oc": float(r["d3_oc"]) if pd.notna(r["d3_oc"]) else np.nan,
                    "d5_oc": float(r["d5_oc"]) if pd.notna(r["d5_oc"]) else np.nan,
                    "hs300_d2": float(hs300_d2.get(buy_d, 0.0)),
                })
    rdf = pd.DataFrame(recs)
    rdf.to_parquet(OUT_DIR / "tgb_kol_signals_pit_v2.parquet", index=False)
    print(f"TOTAL SIGNALS: {len(rdf)} | KOLS: {rdf['kol'].nunique()}")
    for tier in ["fwd_top3", "body_top3"]:
        sub = rdf[(rdf["tier"] == tier) & (~rdf["is_yizi"])].copy()
        yizi_r = rdf[rdf["tier"] == tier].groupby("kol")["is_yizi"].mean().to_dict()
        day_df = sub.groupby(["kol", "uid", "buy_d", "ym"], as_index=False).agg(
            n_stk=("c6", "count"), gap=("gap", "mean"), d1_oc=("d1_oc", "mean"),
            d2_oc=("d2_oc", "mean"), d3_oc=("d3_oc", "mean"), d5_oc=("d5_oc", "mean"),
            hs300_d2=("hs300_d2", "first"),
        )
        rows = []
        for (kol, uid), g in day_df.groupby(["kol", "uid"]):
            g2 = g.dropna(subset=["d2_oc"]).sort_values("buy_d")
            if len(g2) == 0:
                continue
            net2 = g2["d2_oc"] - 0.003  # 30bps round-trip cost
            wins, loss = net2[net2 > 0], net2[net2 <= 0]
            plr = float(wins.mean() / abs(loss.mean())) if len(wins) and len(loss) and loss.mean() != 0 else np.nan
            ex_top3 = float(net2.sort_values().iloc[:-3].mean()) if len(net2) > 6 else float(net2.mean())
            m_ser = g2.groupby("ym")["d2_oc"].mean()
            m_pos, m_tot = int((m_ser > 0.003).sum()), int(len(m_ser))
            rows.append({
                "kol": kol, "days": len(g2), "n_sig": int(g2["n_stk"].sum()),
                "yizi%": round(yizi_r.get(kol, 0) * 100, 1),
                "gap%": round(g2["gap"].mean() * 100, 2),
                "d1_oc%": round(g2["d1_oc"].mean() * 100, 2),
                "d2_net%": round(net2.mean() * 100, 2),
                "ex300%": round((net2 - g2["hs300_d2"]).mean() * 100, 2),
                "win2%": round((net2 > 0).mean() * 100, 1),
                "plr2": round(plr, 2) if pd.notna(plr) else np.nan,
                "exTop3%": round(ex_top3 * 100, 2),
                "d5_oc%": round(g2["d5_oc"].dropna().mean() * 100, 2),
                "m_pos": f"{m_pos}/{m_tot}",
            })
        res = pd.DataFrame(rows).sort_values("d2_net%", ascending=False)
        res.to_csv(OUT_DIR / f"kol_leaderboard_{tier}_v2.csv", index=False)
        print(f"\n=== LEADERBOARD [{tier.upper()}] (N={len(res)} KOLs | 剔一字 + 扣30bps + 按日等权, T+1开->T+2收) ===")
        print(res.to_string(index=False))
    # Print top 5 extreme trades for top 3 fwd KOLs (Q8 spot-check)
    top3_kols = pd.read_csv(OUT_DIR / "kol_leaderboard_fwd_top3_v2.csv").head(3)["kol"].tolist()
    print("\n=== Q8 TOP3 KOLS EXTREME TRADES AUDIT ===")
    for k in top3_kols:
        s = rdf[(rdf["kol"] == k) & (rdf["tier"] == "fwd_top3") & (~rdf["is_yizi"])].sort_values("d2_oc", ascending=False).head(4)
        for _, r in s.iterrows():
            print(f"  {k} | {r['pub_dt']} -> buy {r['buy_d']} | {r['c6']} gap={r['gap']*100:+.1f}% d1={r['d1_oc']*100:+.1f}% d2={r['d2_oc']*100:+.1f}% | {r['title'][:28]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

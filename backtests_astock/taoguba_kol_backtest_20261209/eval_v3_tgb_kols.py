#!/opt/homebrew/bin/python3.13
"""V3 Clean-Signal PIT Backtest of ALL 27 Taoguba KOLs (zero small-sample drop, sell/warning/ST/brag stripped)."""
import json, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
V3_FP = OUT_DIR / "tgb_kol_posts_clean_v3.json"
V2_CSV = OUT_DIR / "kol_leaderboard_fwd_top3_v2.csv"
PRICE_PQ = Path("sim-portfolio/data/cn_hk_price_db/a_daily.parquet")


def fetch_hs300() -> dict[str, float]:
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,2026-07-15,2026-12-09,150,qfq"
    d = json.loads(urllib.request.urlopen(url, timeout=8).read().decode("utf-8"))
    arr = d["data"]["sh000300"].get("day") or d["data"]["sh000300"].get("qfqday")
    df = pd.DataFrame([{"d": x[0], "o": float(x[1]), "c": float(x[2])} for x in arr]).sort_values("d")
    df["d2_oc"] = df["c"].shift(-1) / df["o"] - 1.0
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
    df["d5_oc"] = df.groupby("c6")["close"].shift(-4) / df["open"] - 1.0
    return df.set_index(["c6", "d"]), sorted(df["d"].unique())


def next_td(pub_dt: str, tdates: list[str]) -> str | None:
    d, hm = pub_dt[:10], pub_dt[11:16] if len(pub_dt) >= 16 else "18:00"
    for td in tdates:
        if td > d or (td == d and hm < "09:20"):
            return td
    return None


def main() -> int:
    posts = json.loads(V3_FP.read_text(encoding="utf-8"))
    px, tdates = load_prices()
    hs300 = fetch_hs300()
    recs = []
    for p in posts:
        if p["n_raw"] == 0 or p["n_raw"] > 25:
            continue
        buy_d = next_td(p["pub_dt"], tdates)
        if not buy_d or buy_d > "2026-12-07":
            continue
        codes = p["clean_fwd_codes"][:3]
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
                "pub_dt": p["pub_dt"], "buy_d": buy_d, "ym": buy_d[:7], "c6": c6,
                "is_yizi": bool(r["gap"] >= lim), "gap": float(r["gap"]), "d1_oc": float(r["d1_oc"]),
                "d2_oc": float(r["d2_oc"]) if pd.notna(r["d2_oc"]) else np.nan,
                "d5_oc": float(r["d5_oc"]) if pd.notna(r["d5_oc"]) else np.nan,
                "hs300_d2": float(hs300.get(buy_d, 0.0)),
            })
    rdf = pd.DataFrame(recs)
    rdf.to_parquet(OUT_DIR / "tgb_kol_signals_clean_v3.parquet", index=False)
    v2_map = pd.read_csv(V2_CSV).set_index("kol")["d2_net%"].to_dict() if V2_CSV.exists() else {}
    yizi_r = rdf.groupby("kol")["is_yizi"].mean().to_dict()
    sub = rdf[~rdf["is_yizi"]].copy()
    day_df = sub.groupby(["kol", "uid", "buy_d", "ym"], as_index=False).agg(
        n_stk=("c6", "count"), gap=("gap", "mean"), d1_oc=("d1_oc", "mean"),
        d2_oc=("d2_oc", "mean"), d5_oc=("d5_oc", "mean"), hs300_d2=("hs300_d2", "first"),
    )
    rows = []
    for (kol, uid), g in day_df.groupby(["kol", "uid"]):
        g2 = g.dropna(subset=["d2_oc"]).sort_values("buy_d")
        if len(g2) == 0:
            continue
        net2 = g2["d2_oc"] - 0.003
        wins, loss = net2[net2 > 0], net2[net2 <= 0]
        plr = float(wins.mean() / abs(loss.mean())) if len(wins) and len(loss) and loss.mean() != 0 else np.nan
        ex_top3 = float(net2.sort_values().iloc[:-3].mean()) if len(net2) > 4 else np.nan
        m_ser = g2.groupby("ym")["d2_oc"].mean()
        rows.append({
            "kol": kol, "days": len(g2), "n_sig": int(g2["n_stk"].sum()),
            "yizi%": round(yizi_r.get(kol, 0) * 100, 1),
            "gap%": round(g2["gap"].mean() * 100, 2),
            "d1_oc%": round(g2["d1_oc"].mean() * 100, 2),
            "d2_v3%": round(net2.mean() * 100, 2),
            "d2_v2%": v2_map.get(kol, np.nan),
            "ex300%": round((net2 - g2["hs300_d2"]).mean() * 100, 2),
            "win2%": round((net2 > 0).mean() * 100, 1),
            "plr2": round(plr, 2) if pd.notna(plr) else np.nan,
            "exTop3%": round(ex_top3 * 100, 2) if pd.notna(ex_top3) else np.nan,
            "d5_oc%": round(g2["d5_oc"].dropna().mean() * 100, 2) if g2["d5_oc"].notna().any() else np.nan,
            "m_pos": f"{int((m_ser > 0.003).sum())}/{len(m_ser)}",
        })
    res = pd.DataFrame(rows).sort_values("d2_v3%", ascending=False)
    res.to_csv(OUT_DIR / "kol_leaderboard_clean_v3.csv", index=False)
    print(f"=== V3 CLEANED LEADERBOARD (ALL {len(res)} KOLs, ZERO SMALL-SAMPLE DROP, NEG/EXIT/ST/BRAG STRIPPED) ===")
    print(res.to_string(index=False))
    # Spot-check top 5 KOLs' top 2 trades original text from cache
    cache = {x["pid"]: x["btxt"] for x in json.loads((OUT_DIR / "tgb_kol_fulltext_cache.json").read_text(encoding="utf-8"))}
    tm = pd.read_parquet("sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "name"])
    c2n = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["name"]))
    print("\n=== V3 TOP 6 KOLS ORIGINAL TEXT CHECK ===")
    for k in res["kol"].head(6).tolist():
        s = sub[sub["kol"] == k].sort_values("d2_oc", ascending=False).drop_duplicates("pid").head(2)
        for _, r in s.iterrows():
            nm = c2n.get(r["c6"], r["c6"])
            bt = cache.get(r["pid"], "")
            idx = bt.rfind(nm)
            snip = bt[max(0, idx - 45):idx + 95] if idx != -1 else bt[-140:]
            print(f"  {k} | {r['pub_dt'][:16]} -> {r['buy_d']} | {nm}({r['c6']}) d2={r['d2_oc']*100:+.1f}% | {snip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

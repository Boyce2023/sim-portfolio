#!/opt/homebrew/bin/python3.13
"""Run exact V3 cleaner + full-history PIT pricing (incl. delisted) on Core 6 fulltext posts."""
import json, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.path.insert(0, str(Path(__file__).parent))
from clean_v3_tgb_parse import build_matcher, extract_clean_calls

OUT_DIR = Path("sim-portfolio/backtests_astock/taoguba_kol_backtest_20261209")
PRICE_PQ = Path("sim-portfolio/data/cn_hk_price_db/a_daily.parquet")
DELIST_PQ = Path("sim-portfolio/data/a_delisted_daily.parquet")


def fetch_hs300(start_d: str) -> dict[str, float]:
    out = {}
    for y in range(int(start_d[:4]), 2027):
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,{y}-01-01,{y}-12-31,300,qfq"
        try:
            d = json.loads(urllib.request.urlopen(url, timeout=8).read().decode("utf-8"))
            arr = d["data"]["sh000300"].get("day") or d["data"]["sh000300"].get("qfqday") or []
            for x in arr:
                out[x[0]] = (float(x[1]), float(x[2]))
        except Exception:
            pass
    df = pd.DataFrame([{"d": k, "o": v[0], "c": v[1]} for k, v in sorted(out.items())])
    df["d2_oc"] = df["c"].shift(-1) / df["o"] - 1.0
    return dict(zip(df["d"], df["d2_oc"]))


def load_prices(min_d: str, need_c6: set[str]) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(PRICE_PQ, columns=["ticker", "date", "open", "high", "low", "close"])
    df["d"] = df["date"].astype(str).str[:10]
    df["c6"] = df["ticker"].astype(str).str[:6]
    tdates = sorted(df.loc[df["d"] >= min_d, "d"].unique())
    df = df[(df["d"] >= min_d) & (df["c6"].isin(need_c6))].copy()
    if DELIST_PQ.exists():
        dl = pd.read_parquet(DELIST_PQ)
        cc = [c for c in dl.columns if c.lower() in ("ticker", "code", "ts_code", "c6")][0]
        dc = [c for c in dl.columns if "date" in c.lower()][0]
        dl["c6"] = dl[cc].astype(str).str.extract(r"(\d{6})")[0]
        dl["d"] = dl[dc].astype(str).str[:10]
        dl = dl[(dl["d"] >= min_d) & (dl["c6"].isin(need_c6))][["c6", "d", "open", "high", "low", "close"]]
        df = pd.concat([df[["c6", "d", "open", "high", "low", "close"]], dl], ignore_index=True).drop_duplicates(["c6", "d"])
    df = df.sort_values(["c6", "d"])
    df["pre_c"] = df.groupby("c6")["close"].shift(1)
    df["gap"] = df["open"] / df["pre_c"] - 1.0
    df["d1_oc"] = df["close"] / df["open"] - 1.0
    df["d2_oc"] = df.groupby("c6")["close"].shift(-1) / df["open"] - 1.0
    df["d5_oc"] = df.groupby("c6")["close"].shift(-4) / df["open"] - 1.0
    return df.set_index(["c6", "d"]), tdates


def next_td(pub_dt: str, tdates: list[str]) -> str | None:
    d, hm = pub_dt[:10], pub_dt[11:16] if len(pub_dt) >= 16 else "18:00"
    for td in tdates:
        if td > d or (td == d and hm < "09:20"):
            return td
    return None


def main() -> int:
    pat, nmap = build_matcher()
    full = json.loads((OUT_DIR / "tgb_core6_longterm_fulltext.json").read_text(encoding="utf-8"))
    cleaned = [extract_clean_calls(it, pat, nmap) for it in full]
    (OUT_DIR / "tgb_core6_longterm_clean_v3.json").write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    need_c6 = {c for p in cleaned for c in p["clean_fwd_codes"][:3]}
    min_d = min(p["pub_date"] for p in cleaned if p["pub_date"]) if cleaned else "2020-01-01"
    min_load = f"{max(2018, int(min_d[:4]) - 1)}-12-01"
    px, tdates = load_prices(min_load, need_c6)
    hs300 = fetch_hs300(min_load)
    recs = []
    for p in cleaned:
        if p["n_raw"] == 0 or p["n_raw"] > 25:
            continue
        buy_d = next_td(p["pub_dt"], tdates)
        if not buy_d or buy_d > "2026-12-08":
            continue
        for c6 in p["clean_fwd_codes"][:3]:
            if (c6, buy_d) not in px.index:
                continue
            r = px.loc[(c6, buy_d)]
            r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
            if pd.isna(r["gap"]) or pd.isna(r["d1_oc"]):
                continue
            lim = 0.195 if c6.startswith(("300", "301", "688", "689")) else 0.095
            recs.append({
                "kol": p["kol"], "uid": p["uid"], "pid": p["pid"], "title": p["title"],
                "pub_dt": p["pub_dt"], "buy_d": buy_d, "ym": buy_d[:7], "yr": buy_d[:4], "c6": c6,
                "is_yizi": bool(r["gap"] >= lim), "gap": float(r["gap"]), "d1_oc": float(r["d1_oc"]),
                "d2_oc": float(r["d2_oc"]) if pd.notna(r["d2_oc"]) else np.nan,
                "d5_oc": float(r["d5_oc"]) if pd.notna(r["d5_oc"]) else np.nan,
                "hs300_d2": float(hs300.get(buy_d, 0.0)),
            })
    rdf = pd.DataFrame(recs)
    rdf.to_parquet(OUT_DIR / "tgb_core6_longterm_signals_v3.parquet", index=False)
    print(f"SAVED tgb_core6_longterm_signals_v3.parquet rows={len(rdf)} buyable={(~rdf['is_yizi']).sum()}")
    b = rdf[~rdf["is_yizi"]].dropna(subset=["d2_oc"])
    for kol, g in b.groupby("kol"):
        de = g.groupby(["yr", "buy_d"])["d2_oc"].mean().reset_index()
        parts = [f"{yr}:{len(gg)}d/{(gg['d2_oc'].mean()-0.003)*100:+.2f}%" for yr, gg in de.groupby("yr")]
        print(f"  {kol}: span={g['buy_d'].min()}..{g['buy_d'].max()} tot={len(de)}d/{len(g)}sig | " + " | ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

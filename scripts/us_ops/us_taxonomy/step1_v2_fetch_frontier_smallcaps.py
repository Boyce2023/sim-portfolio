#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 Step 1: Fetch profiles & split-adjusted prices for 0.3B-1B high-liquidity frontier small-caps."""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import time
import pandas as pd
import yfinance as yf
from curl_cffi import requests as cffi_req

OUT_DIR = "sim-portfolio/data/us_mainline_master"
SEED_03B = os.path.join(OUT_DIR, "frontier_03b_1b_seed.json")
PROF_JSON = os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json")
PRICES_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")
LIQ_JSON = os.path.join(OUT_DIR, "us_liquidity_20d_1b_plus.json")
MODULES = "assetProfile,summaryDetail,financialData,defaultKeyStatistics,calendarEvents"

# Ensure iconic sub-1B frontier names are never missed even if mcap briefly dipped <0.3B or mislabeled
FORCE_FRONTIER_EXTRAS = ["SPIR", "SERV", "LTBR", "ENVX", "INVZ", "STEM", "NNE", "ASPI", "EOSE", "POET", "LWLG", "SLDP", "RCAT", "UMAC", "BKSY", "ARQQ", "BBAI", "AI", "LAC", "EVEX", "SATL", "DPRO", "VERV", "EDIT", "PACB"]


def get_yf_crumb():
    sess = cffi_req.Session(impersonate="chrome")
    sess.get("https://fc.yahoo.com", timeout=10)
    crumb = sess.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=10).text.strip()
    return sess, crumb


def raw_num(d, k):
    v = (d or {}).get(k)
    return v.get("raw") if isinstance(v, dict) else v


def parse_summary(res: dict) -> dict:
    ap, sd, fd = res.get("assetProfile") or {}, res.get("summaryDetail") or {}, res.get("financialData") or {}
    ks, ce = res.get("defaultKeyStatistics") or {}, (res.get("calendarEvents") or {}).get("earnings") or {}
    ed = ce.get("earningsDate") or []
    return {
        "sector_yf": ap.get("sector") or "", "industry_yf": ap.get("industry") or "",
        "country_yf": ap.get("country") or "", "employees": ap.get("fullTimeEmployees"),
        "business_summary": (ap.get("longBusinessSummary") or "").strip(),
        "mcap_yf_b": round(raw_num(sd, "marketCap") / 1e9, 2) if raw_num(sd, "marketCap") else None,
        "pe_ttm": round(raw_num(sd, "trailingPE"), 1) if raw_num(sd, "trailingPE") else None,
        "pe_fwd": round(raw_num(sd, "forwardPE"), 1) if raw_num(sd, "forwardPE") else None,
        "gm_pct": round(raw_num(fd, "grossMargins") * 100, 1) if raw_num(fd, "grossMargins") is not None else None,
        "opm_pct": round(raw_num(fd, "operatingMargins") * 100, 1) if raw_num(fd, "operatingMargins") is not None else None,
        "rev_growth_pct": round(raw_num(fd, "revenueGrowth") * 100, 1) if raw_num(fd, "revenueGrowth") is not None else None,
        "next_earnings_date": ed[0].get("fmt") if ed and isinstance(ed[0], dict) else None,
        "shares_short_pct": round(raw_num(ks, "shortPercentOfFloat") * 100, 1) if raw_num(ks, "shortPercentOfFloat") else None,
    }


def main() -> None:
    t0 = time.time()
    with open(SEED_03B, encoding="utf-8") as f:
        seed_rows = json.load(f)
    by_tk = {r["sym"]: r for r in seed_rows}
    for tk in FORCE_FRONTIER_EXTRAS:
        if tk not in by_tk:
            by_tk[tk] = {"sym": tk, "name": tk, "mc_b": None, "px": None, "dvol_m": None, "sec": "", "ind": "", "ctry": "United States"}

    with open(PROF_JSON, encoding="utf-8") as f:
        profs = json.load(f)
    need_prof = [tk for tk in sorted(by_tk.keys()) if tk not in profs or not profs[tk].get("business_summary")]
    print(f"0.3B-1B frontier targets={len(by_tk)} | need profiles={len(need_prof)}")

    if need_prof:
        sess, crumb = get_yf_crumb()
        cookies = dict(sess.cookies)

        def fetch_one(tk: str):
            url = f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{tk}?modules={MODULES}&crumb={crumb}"
            for att in range(3):
                try:
                    r = cffi_req.get(url, impersonate="chrome", cookies=cookies, timeout=12)
                    if r.status_code == 404:
                        return tk, {"err": "404"}
                    if r.status_code in (401, 429):
                        time.sleep(1.5 * (att + 1)); continue
                    rl = (r.json().get("quoteSummary") or {}).get("result") or []
                    return tk, parse_summary(rl[0]) if rl else {"err": "empty"}
                except Exception as e:
                    if att == 2: return tk, {"err": str(e)[:60]}
                    time.sleep(0.8)
            return tk, {"err": "retry_fail"}

        ok_n = 0
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            for tk, d in ex.map(fetch_one, need_prof):
                profs[tk] = d
                if d.get("business_summary"):
                    ok_n += 1
        tmp = PROF_JSON + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(profs, f, ensure_ascii=False)
        os.replace(tmp, PROF_JSON)
        print(f"Profiles updated: ok={ok_n}/{len(need_prof)} ({time.time()-t0:.1f}s)")

    # Backfill prices into us_taxonomy_prices_1b_plus.parquet
    base_pq = pd.read_parquet(PRICES_PQ)
    have_px = set(base_pq["ticker"].unique())
    need_px = sorted([tk for tk in by_tk.keys() if tk not in have_px])
    print(f"Need price backfill: {len(need_px)}")
    new_frames = []
    for i in range(0, len(need_px), 80):
        ch = need_px[i:i + 80]
        try:
            raw = yf.download(ch, start="2023-01-01", auto_adjust=True, progress=False, threads=True, group_by="ticker")
            if raw is None or raw.empty:
                continue
            if len(ch) == 1:
                sub = raw[["Close", "Volume"]].dropna(subset=["Close"]).reset_index()
                sub.columns = ["date", "adj_close", "volume"]
                sub["ticker"] = ch[0]
                sub["dollar_vol_m"] = sub["adj_close"] * sub["volume"] / 1e6
                new_frames.append(sub[["date", "ticker", "adj_close", "volume", "dollar_vol_m"]])
            else:
                top_lv = set(raw.columns.get_level_values(0))
                for ys in ch:
                    if ys not in top_lv: continue
                    sub = raw[ys][["Close", "Volume"]].dropna(subset=["Close"]).reset_index()
                    if sub.empty: continue
                    sub.columns = ["date", "adj_close", "volume"]
                    sub["ticker"] = ys
                    sub["dollar_vol_m"] = sub["adj_close"] * sub["volume"] / 1e6
                    new_frames.append(sub[["date", "ticker", "adj_close", "volume", "dollar_vol_m"]])
        except Exception as e:
            print(f"  px chunk err: {e}")
        time.sleep(0.25)

    if new_frames:
        add_df = pd.concat(new_frames, ignore_index=True)
        add_df["date"] = pd.to_datetime(add_df["date"]).dt.tz_localize(None)
        add_df = add_df.dropna(subset=["adj_close"]).query("adj_close > 0")
        merged_pq = pd.concat([base_pq, add_df], ignore_index=True).drop_duplicates(["ticker", "date"], keep="last").sort_values(["ticker", "date"])
        tmp_pq = PRICES_PQ + ".tmp"
        merged_pq.to_parquet(tmp_pq, index=False)
        os.replace(tmp_pq, PRICES_PQ)
        with open(LIQ_JSON, encoding="utf-8") as f:
            liq = json.load(f)
        for tk, g in add_df.groupby("ticker"):
            c_last = float(g["adj_close"].iloc[-1])
            c_63 = float(g["adj_close"].iloc[-64]) if len(g) >= 64 else float(g["adj_close"].iloc[0])
            c_252 = float(g["adj_close"].iloc[-253]) if len(g) >= 253 else float(g["adj_close"].iloc[0])
            liq[str(tk)] = {
                "last_date": str(g["date"].iloc[-1].date()), "n_days": int(len(g)),
                "last_close": round(c_last, 2), "avg_dvol_20d_m": round(float(g.tail(20)["dollar_vol_m"].mean()), 2),
                "ret_3m_pct": round((c_last / c_63 - 1.0) * 100.0, 1), "ret_1y_pct": round((c_last / c_252 - 1.0) * 100.0, 1),
            }
        with open(LIQ_JSON, "w", encoding="utf-8") as f:
            json.dump(liq, f, ensure_ascii=False, indent=2)
        print(f"Prices updated: total_tickers={merged_pq['ticker'].nunique()} added={add_df['ticker'].nunique()} ({time.time()-t0:.1f}s)")

    # Save enriched seed list
    with open(SEED_03B, "w", encoding="utf-8") as f:
        json.dump(list(by_tk.values()), f, ensure_ascii=False, indent=2)
    print(f"DONE V2 Step 1 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

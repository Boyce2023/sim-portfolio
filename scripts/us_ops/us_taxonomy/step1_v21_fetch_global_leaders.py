#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.1 Global Leaders Fetcher: live FX to USD, profiles & 3Y prices for 67 non-US/missing global leaders (zero A-share yf)."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import yfinance as yf

OUT_DIR = "sim-portfolio/data/us_mainline_master"
PRICES_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")
OUT_JSON = os.path.join(OUT_DIR, "global_v21_additions.json")

# (ticker, region, target_pool_id, tier_tag)
TARGETS = [
    ("2317.TW", "TW", "B01_L1A_ODM", "GLOBAL_CORE_NODE"), ("2382.TW", "TW", "B01_L1A_ODM", "GLOBAL_CORE_NODE"),
    ("6669.TW", "TW", "B01_L1A_ODM", "GLOBAL_CORE_NODE"), ("2345.TW", "TW", "B01_L1A_SWCH", "GLOBAL_CORE_NODE"),
    ("2454.TW", "TW", "B01_L1A_ASIC", "GLOBAL_CORE_NODE"), ("2308.TW", "TW", "B01_L1D_PWR", "GLOBAL_CORE_NODE"),
    ("3017.TW", "TW", "B02_L1B_COOL", "GLOBAL_CORE_NODE"), ("4063.T", "JP", "B01_L1B_MATL", "GLOBAL_CORE_NODE"),
    ("2802.T", "JP", "B01_L1B_MATL", "GLOBAL_CORE_NODE"), ("2383.TW", "TW", "B01_L1B_MATL", "GLOBAL_CORE_NODE"),
    ("5803.T", "JP", "B01_L1C_COPP", "GLOBAL_CORE_NODE"), ("7741.T", "JP", "B01_L1B_EUV", "GLOBAL_CORE_NODE"),
    ("0981.HK", "HK", "B01_L1B_FND", "GLOBAL_CORE_NODE"), ("1810.HK", "HK", "B01_L1D_CE", "GLOBAL_CORE_NODE"),
    ("6501.T", "JP", "B02_L1B_GRID", "GLOBAL_CORE_NODE"), ("PRY.MI", "EU", "B02_L1B_GRID", "GLOBAL_CORE_NODE"),
    ("267260.KS", "KR", "B02_L1B_GRID", "GLOBAL_CORE_NODE"), ("SIE.DE", "EU", "B02_L1D_AUTO", "GLOBAL_CORE_NODE"),
    ("6861.T", "JP", "B02_L1D_AUTO", "GLOBAL_CORE_NODE"), ("6954.T", "JP", "B02_L1D_ROBO", "GLOBAL_CORE_NODE"),
    ("6324.T", "JP", "B02_L1D_ROBO", "GLOBAL_CORE_NODE"), ("6273.T", "JP", "B02_L1D_AUTO", "GLOBAL_CORE_NODE"), ("ATCO-A.ST", "EU", "B02_L1D_AUTO", "GLOBAL_CORE_NODE"),
    ("AIR.PA", "EU", "B02_L1C_DEF", "GLOBAL_CORE_NODE"), ("RHM.DE", "EU", "B02_L1C_DEF", "GLOBAL_CORE_NODE"),
    ("BA.L", "UK", "B02_L1C_DEF", "GLOBAL_CORE_NODE"), ("012450.KS", "KR", "B02_L1C_DEF", "GLOBAL_CORE_NODE"),
    ("3750.HK", "HK", "B02_L1A_BESS", "GLOBAL_CORE_NODE"), ("1211.HK", "HK", "B02_L1A_BESS", "GLOBAL_CORE_NODE"),
    ("373220.KS", "KR", "B02_L1A_BESS", "GLOBAL_CORE_NODE"),
    ("ROG.SW", "CH", "B03_L1D_BIGP", "GLOBAL_CORE_NODE"), ("4568.T", "JP", "B03_L1A_ONC_COM", "GLOBAL_CORE_NODE"),
    ("4519.T", "JP", "B03_L1A_GLP1", "GLOBAL_CORE_NODE"), ("9926.HK", "HK", "B03_L1A_ONC_COM", "GLOBAL_CORE_NODE"),
    ("1801.HK", "HK", "B03_L1A_ONC_COM", "GLOBAL_CORE_NODE"), ("LONN.SW", "CH", "B03_L1B_CDMO", "GLOBAL_CORE_NODE"),
    ("2269.HK", "HK", "B03_L1B_CDMO", "GLOBAL_CORE_NODE"), ("DIM.PA", "EU", "B03_L1B_TOOL", "GLOBAL_CORE_NODE"),
    ("SHL.DE", "EU", "B03_L1C_IMG", "GLOBAL_CORE_NODE"), ("7733.T", "JP", "B03_L1C_IMG", "GLOBAL_CORE_NODE"),
    ("EL.PA", "EU", "B03_L1C_OPHT", "GLOBAL_CORE_NODE"), ("4543.T", "JP", "B03_L1C_CARD", "GLOBAL_CORE_NODE"),
    ("TLX", "US/AU", "B03_L1A_RAD", "PROMOTED_1B_5B"),
    ("NFLX", "US", "B04_L1D_STRM", "CORE_25B+"), ("0700.HK", "HK", "B04_L1D_ADGM", "GLOBAL_CORE_NODE"),
    ("7974.T", "JP", "B04_L1D_ADGM", "GLOBAL_CORE_NODE"), ("DSY.PA", "EU", "B04_L1C_CAD", "GLOBAL_CORE_NODE"),
    ("2899.HK", "HK", "B05_L1B_COPP", "GLOBAL_CORE_NODE"), ("GLEN.L", "UK", "B05_L1B_COPP", "GLOBAL_CORE_NODE"),
    ("ANTO.L", "UK", "B05_L1B_COPP", "GLOBAL_CORE_NODE"), ("LYC.AX", "AU", "B05_L1B_STRT", "GLOBAL_CORE_NODE"),
    ("AI.PA", "EU", "B05_L1D_CHEM", "GLOBAL_CORE_NODE"),
    ("MC.PA", "EU", "B06_L1A_HBRN", "GLOBAL_CORE_NODE"), ("RMS.PA", "EU", "B06_L1A_HBRN", "GLOBAL_CORE_NODE"),
    ("CFR.SW", "CH", "B06_L1A_HBRN", "GLOBAL_CORE_NODE"), ("OR.PA", "EU", "B06_L1A_HBRN", "GLOBAL_CORE_NODE"),
    ("9992.HK", "HK", "B06_L1A_HBRN", "GLOBAL_CORE_NODE"), ("6181.HK", "HK", "B06_L1A_HBRN", "GLOBAL_CORE_NODE"),
    ("ADS.DE", "EU", "B06_L1B_FOOD", "GLOBAL_CORE_NODE"), ("ITX.MC", "EU", "B06_L1B_FOOD", "GLOBAL_CORE_NODE"),
    ("9983.T", "JP", "B06_L1B_FOOD", "GLOBAL_CORE_NODE"), ("NESN.SW", "CH", "B06_L1B_STPL", "GLOBAL_CORE_NODE"),
    ("3690.HK", "HK", "B06_L1A_MOBI", "GLOBAL_CORE_NODE"),
    ("ADYEN.AS", "EU", "B07_L1A_PAY", "GLOBAL_CORE_NODE"), ("LSEG.L", "UK", "B07_L1A_RATE", "GLOBAL_CORE_NODE"),
    ("0388.HK", "HK", "B07_L1A_EXCH", "GLOBAL_CORE_NODE"), ("MUV2.DE", "EU", "B07_L1B_INS", "GLOBAL_CORE_NODE"),
    ("ALV.DE", "EU", "B07_L1B_INS", "GLOBAL_CORE_NODE"), ("D05.SI", "SG", "B07_L1B_BANK", "GLOBAL_CORE_NODE"),
]
FX_PAIRS = {
    "JPY": "JPYUSD=X", "KRW": "KRWUSD=X", "TWD": "TWDUSD=X", "HKD": "HKDUSD=X", "EUR": "EURUSD=X",
    "GBP": "GBPUSD=X", "GBp": "GBPUSD=X", "CHF": "CHFUSD=X", "SEK": "SEKUSD=X", "DKK": "DKKUSD=X",
    "AUD": "AUDUSD=X", "SGD": "SGDUSD=X", "CAD": "CADUSD=X", "CNY": "CNYUSD=X", "NOK": "NOKUSD=X",
}


def get_fx() -> dict[str, float]:
    fx = {"USD": 1.0}
    for cur, pair in FX_PAIRS.items():
        try:
            h = yf.Ticker(pair).history(period="5d")
            if not h.empty:
                v = float(h["Close"].dropna().iloc[-1])
                fx[cur] = v / 100.0 if cur == "GBp" else v
        except Exception:
            pass
    return fx


def fetch_one(item: tuple[str, str, str, str], fx: dict[str, float]) -> dict | None:
    tk, reg, pid, ttag = item
    assert not tk.endswith((".SS", ".SZ", ".BJ")), f"D12 violation: {tk}"
    try:
        info = yf.Ticker(tk).info or {}
        cur = info.get("currency") or "USD"
        rate = fx.get(cur, 1.0)
        mc_raw = info.get("marketCap")
        # GBp prices in pence, but marketCap in GBP
        mc_rate = fx.get("GBP", 1.27) if cur == "GBp" else rate
        mc_usd = round(float(mc_raw) * mc_rate / 1e9, 2) if mc_raw else None
        px_raw = info.get("currentPrice") or info.get("regularMarketPrice")
        ne_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
        ne_dt = time.strftime("%Y-%m-%d", time.gmtime(int(ne_ts))) if ne_ts and int(ne_ts) > 1700000000 else None
        return {
            "ticker": tk, "listing_region": reg, "target_pool_id": pid, "tier_tag": ttag,
            "name": info.get("shortName") or info.get("longName") or tk,
            "currency": cur, "mcap_b": mc_usd, "px": px_raw,
            "country": info.get("country") or reg,
            "pe_ttm": round(float(info["trailingPE"]), 2) if info.get("trailingPE") else None,
            "pe_fwd": round(float(info["forwardPE"]), 2) if info.get("forwardPE") else None,
            "gm_pct": round(float(info["grossMargins"]) * 100, 1) if info.get("grossMargins") is not None else None,
            "opm_pct": round(float(info["operatingMargins"]) * 100, 1) if info.get("operatingMargins") is not None else None,
            "rev_growth_pct": round(float(info["revenueGrowth"]) * 100, 1) if info.get("revenueGrowth") is not None else None,
            "next_earnings_date": ne_dt,
            "summary_en": (info.get("longBusinessSummary") or "")[:900],
        }
    except Exception as e:
        return {"ticker": tk, "error": str(e)}


def main() -> None:
    fx = get_fx()
    rows: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(fetch_one, it, fx) for it in TARGETS]):
            r = fut.result()
            if r and not r.get("error"):
                rows[r["ticker"]] = r
            elif r:
                print(f"[ERR] {r['ticker']}: {r['error']}")
    # Pull 3Y daily prices for new tickers and merge into PRICES_PQ
    pq = pd.read_parquet(PRICES_PQ)
    existing_tks = set(pq["ticker"].unique())
    need_px = [t for t in rows if t not in existing_tks]
    if need_px:
        raw = yf.download(need_px, period="3y", auto_adjust=False, group_by="ticker", progress=False, threads=4)
        new_frames = []
        for tk in need_px:
            try:
                sub = raw[tk] if len(need_px) > 1 else raw
                if sub is None or sub.empty or "Close" not in sub.columns:
                    continue
                df_t = pd.DataFrame({
                    "date": pd.to_datetime(sub.index).tz_localize(None),
                    "ticker": tk,
                    "close": sub["Close"].values,
                    "adj_close": (sub["Adj Close"] if "Adj Close" in sub.columns else sub["Close"]).values,
                    "volume": sub["Volume"].values,
                }).dropna(subset=["close"])
                if not df_t.empty:
                    new_frames.append(df_t)
            except Exception:
                pass
        if new_frames:
            pq = pd.concat([pq] + new_frames, ignore_index=True).drop_duplicates(subset=["date", "ticker"], keep="last")
            pq.to_parquet(PRICES_PQ, index=False)
            print(f"Appended {len(new_frames)} tickers to {PRICES_PQ} (total unique={pq['ticker'].nunique()})")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"fx_to_usd": fx, "count": len(rows), "tickers": rows}, f, ensure_ascii=False, indent=2)
    print(f"Saved {OUT_JSON}: ok={len(rows)}/{len(TARGETS)}")


if __name__ == "__main__":
    main()

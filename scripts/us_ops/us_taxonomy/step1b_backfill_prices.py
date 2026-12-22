#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1B: Build split/dividend-adjusted daily price table for >=1B US + Global + ETFs."""
from __future__ import annotations

import json
import os
import time
import duckdb
import pandas as pd
import yfinance as yf

OUT_DIR = "sim-portfolio/data/us_mainline_master"
SEED_PATH = os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json")
OUT_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")
LIQ_JSON = os.path.join(OUT_DIR, "us_liquidity_20d_1b_plus.json")


def main() -> None:
    t0 = time.time()
    with open(SEED_PATH, encoding="utf-8") as f:
        seed = json.load(f)
    items = seed["tickers"]
    etfs = seed["sector_etfs"]

    # 1. Read existing local all_daily.parquet (2023-01-01 onward) read-only via DuckDB
    rel = duckdb.sql("""
        SELECT CAST(date AS DATE) AS date, ticker, CAST(adj_close AS DOUBLE) AS adj_close,
               CAST(volume AS DOUBLE) AS volume,
               CAST(adj_close * volume / 1e6 AS DOUBLE) AS dollar_vol_m
        FROM 'sim-portfolio/data/us_price_db/all_daily.parquet'
        WHERE date >= DATE '2023-01-01' AND adj_close > 0
    """)
    assert rel is not None
    base_df = rel.df()
    have_tks = set(base_df["ticker"].unique())

    need_syms = []
    sym_to_tk = {}
    for tk, d in items.items():
        if tk not in have_tks:
            ys = d.get("yf_symbol") or tk
            need_syms.append(ys)
            sym_to_tk[ys] = tk
    for e in etfs:
        if e not in have_tks:
            need_syms.append(e)
            sym_to_tk[e] = e
    need_syms = sorted(set(need_syms))
    print(f"Existing in all_daily: {len(have_tks)} | Need yf backfill: {len(need_syms)}")

    chunks = [need_syms[i:i + 80] for i in range(0, len(need_syms), 80)]
    new_frames = []
    for idx, ch in enumerate(chunks, 1):
        try:
            raw = yf.download(ch, start="2023-01-01", auto_adjust=True, progress=False, threads=True, group_by="ticker")
            if raw is None or raw.empty:
                continue
            if len(ch) == 1:
                ys = ch[0]
                sub = raw[["Close", "Volume"]].dropna(subset=["Close"]).reset_index()
                sub.columns = ["date", "adj_close", "volume"]
                sub["ticker"] = sym_to_tk[ys]
                sub["dollar_vol_m"] = sub["adj_close"] * sub["volume"] / 1e6
                new_frames.append(sub[["date", "ticker", "adj_close", "volume", "dollar_vol_m"]])
            else:
                top_lv = set(raw.columns.get_level_values(0))
                for ys in ch:
                    if ys not in top_lv:
                        continue
                    sub = raw[ys][["Close", "Volume"]].dropna(subset=["Close"]).reset_index()
                    if sub.empty:
                        continue
                    sub.columns = ["date", "adj_close", "volume"]
                    sub["ticker"] = sym_to_tk[ys]
                    sub["dollar_vol_m"] = sub["adj_close"] * sub["volume"] / 1e6
                    new_frames.append(sub[["date", "ticker", "adj_close", "volume", "dollar_vol_m"]])
        except Exception as e:
            print(f"  chunk {idx}/{len(chunks)} err: {e}")
        if idx % 4 == 0 or idx == len(chunks):
            print(f"  backfill progress: {idx}/{len(chunks)} chunks ({time.time()-t0:.1f}s)")
        time.sleep(0.25)

    all_df = pd.concat([base_df] + new_frames, ignore_index=True) if new_frames else base_df
    all_df["date"] = pd.to_datetime(all_df["date"]).dt.tz_localize(None)
    all_df = all_df.dropna(subset=["adj_close"]).query("adj_close > 0")
    all_df = all_df.drop_duplicates(subset=["ticker", "date"], keep="last").sort_values(["ticker", "date"])

    # Split-adjustment continuity unit test (NVDA/AVGO/CMG/WMT: no >45% single-day fake split drop)
    split_checks = {}
    for stk in ["NVDA", "AVGO", "CMG", "WMT"]:
        s = all_df[all_df["ticker"] == stk]["adj_close"].pct_change().dropna()
        if not s.empty:
            split_checks[stk] = {"min_1d_ret": round(float(s.min()), 4), "max_1d_ret": round(float(s.max()), 4), "pass": bool(s.min() > -0.45)}
    print("Split continuity check:", split_checks)
    assert all(v["pass"] for v in split_checks.values()), f"Split check FAILED: {split_checks}"

    # Compute 20d avg dollar volume ($M) & 1y/3m returns
    liq = {}
    for tk, g in all_df.groupby("ticker"):
        tail20 = g.tail(20)
        c_last = float(g["adj_close"].iloc[-1])
        c_63 = float(g["adj_close"].iloc[-64]) if len(g) >= 64 else float(g["adj_close"].iloc[0])
        c_252 = float(g["adj_close"].iloc[-253]) if len(g) >= 253 else float(g["adj_close"].iloc[0])
        liq[tk] = {
            "last_date": str(g["date"].iloc[-1].date()),
            "n_days": int(len(g)),
            "last_close": round(c_last, 2),
            "avg_dvol_20d_m": round(float(tail20["dollar_vol_m"].mean()), 2),
            "ret_3m_pct": round((c_last / c_63 - 1.0) * 100.0, 1),
            "ret_1y_pct": round((c_last / c_252 - 1.0) * 100.0, 1),
        }

    tmp_pq = OUT_PQ + ".tmp"
    all_df.to_parquet(tmp_pq, index=False)
    os.replace(tmp_pq, OUT_PQ)
    with open(LIQ_JSON, "w", encoding="utf-8") as f:
        json.dump(liq, f, ensure_ascii=False, indent=2)
    print(f"DONE {OUT_PQ}: tickers={all_df['ticker'].nunique()} rows={len(all_df)} elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

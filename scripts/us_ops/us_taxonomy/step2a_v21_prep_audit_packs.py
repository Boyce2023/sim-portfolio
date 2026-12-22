#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.1 Step 2A: Fix Roche (RO.SW), FX-calibrate all non-USD global mcaps, and build 10 domain audit packs."""
from __future__ import annotations

import json
import os
import sys
import time
import pandas as pd
import yfinance as yf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from taxonomy_blueprint_v2 import POOL_MAP_V2, POOLS_V2

OUT_DIR = "sim-portfolio/data/us_mainline_master"
PACK_DIR = os.path.join(OUT_DIR, "v21_audit_in")
PRICES_PQ = os.path.join(OUT_DIR, "us_taxonomy_prices_1b_plus.parquet")
SSOT_JSON = "sim-portfolio/data/us_research_verdicts_ssot.json"

SUFFIX_CUR = {
    ".T": "JPY", ".KS": "KRW", ".TW": "TWD", ".HK": "HKD",
    ".PA": "EUR", ".DE": "EUR", ".AS": "EUR", ".MI": "EUR", ".MC": "EUR",
    ".L": "GBP", ".SW": "CHF", ".ST": "SEK", ".CO": "DKK", ".AX": "AUD", ".SI": "SGD",
}

def fetch_roche(fx: dict[str, float]) -> dict | None:
    for sym in ("RO.SW", "RHHBY"):
        try:
            info = yf.Ticker(sym).info or {}
            mc = info.get("marketCap")
            if not mc:
                continue
            cur = info.get("currency") or ("CHF" if sym.endswith(".SW") else "USD")
            mc_usd = round(float(mc) * fx.get(cur, 1.0) / 1e9, 2)
            ne_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            ne_dt = time.strftime("%Y-%m-%d", time.gmtime(int(ne_ts))) if ne_ts and int(ne_ts) > 1700000000 else None
            sub = yf.download(sym, period="3y", auto_adjust=False, progress=False)
            if sub is not None and not sub.empty:
                if isinstance(sub.columns, pd.MultiIndex):
                    sub.columns = sub.columns.get_level_values(0)
                pq = pd.read_parquet(PRICES_PQ)
                df_t = pd.DataFrame({
                    "date": pd.to_datetime(sub.index).tz_localize(None), "ticker": sym,
                    "close": sub["Close"].values, "adj_close": (sub["Adj Close"] if "Adj Close" in sub.columns else sub["Close"]).values,
                    "volume": sub["Volume"].values,
                }).dropna(subset=["close"])
                pq = pd.concat([pq, df_t], ignore_index=True).drop_duplicates(subset=["date", "ticker"], keep="last")
                pq.to_parquet(PRICES_PQ, index=False)
            return {
                "ticker": sym, "listing_region": "CH" if sym.endswith(".SW") else "CH/ADR",
                "target_pool_id": "B03_L1D_BIGP", "tier_tag": "GLOBAL_CORE_NODE",
                "name": info.get("shortName") or "Roche Holding", "currency": cur,
                "mcap_b": mc_usd, "px": info.get("currentPrice") or info.get("regularMarketPrice"),
                "country": "Switzerland",
                "pe_ttm": round(float(info["trailingPE"]), 2) if info.get("trailingPE") else None,
                "pe_fwd": round(float(info["forwardPE"]), 2) if info.get("forwardPE") else None,
                "gm_pct": round(float(info["grossMargins"]) * 100, 1) if info.get("grossMargins") is not None else None,
                "opm_pct": round(float(info["operatingMargins"]) * 100, 1) if info.get("operatingMargins") is not None else None,
                "rev_growth_pct": round(float(info["revenueGrowth"]) * 100, 1) if info.get("revenueGrowth") is not None else None,
                "next_earnings_date": ne_dt, "summary_en": (info.get("longBusinessSummary") or "")[:900],
            }
        except Exception:
            continue
    return None

def main() -> None:
    os.makedirs(PACK_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "us_l3_core_pools_latest.json"), encoding="utf-8") as f:
        master = json.load(f)
    with open(os.path.join(OUT_DIR, "global_v21_additions.json"), encoding="utf-8") as f:
        glob_add = json.load(f)
    with open(os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json"), encoding="utf-8") as f:
        profs = json.load(f)
    with open(SSOT_JSON, encoding="utf-8") as f:
        ssot_raw = (json.load(f)).get("tickers") or {}

    fx = glob_add["fx_to_usd"]
    # Fix ROG.SW -> RO.SW/RHHBY
    if "ROG.SW" in glob_add["tickers"] and not glob_add["tickers"]["ROG.SW"].get("mcap_b"):
        del glob_add["tickers"]["ROG.SW"]
        ro = fetch_roche(fx)
        if ro:
            glob_add["tickers"][ro["ticker"]] = ro
            glob_add["count"] = len(glob_add["tickers"])
            with open(os.path.join(OUT_DIR, "global_v21_additions.json"), "w", encoding="utf-8") as f:
                json.dump(glob_add, f, ensure_ascii=False, indent=2)
            print(f"Fixed Roche -> {ro['ticker']} ({ro['mcap_b']}B USD)")

    ssot_map = {}
    for k, v in ssot_raw.items():
        sym = k.replace("_", ".") if any(k.endswith(s) for s in ("_KS","_T","_HK","_AS","_PA","_DE","_SW","_L")) else k
        if sym == "SMIC": sym = "0981.HK"
        ssot_map[sym] = {
            "f9_tier": v.get("f9_tier"), "verdict": v.get("verdict"),
            "bear_downside_pct": v.get("bear_downside_pct"),
            "flags": (v.get("business_model_flags") or [])[:3],
            "bottleneck": (v.get("supply_bottleneck_summary") or "")[:220],
        }

    # Combine existing core stocks + new global additions (FX-calibrating existing non-USD global mcaps!)
    OLD_TO_NEW_HINT = {
        "B04_L1D_ADGM": "B04_L1D_GAME",
        "B03_L1A_IMM": "B03_L1A_AUTOIM",
        "B03_L1A_GENE": "B03_L1A_RNA",
        "B03_L1B_CRO": "B03_L1B_CDMO",
    }
    combined: dict[str, dict] = {}
    for tk, s in master["stocks"].items():
        row = dict(s)
        for suf, cur in SUFFIX_CUR.items():
            if tk.endswith(suf) and row.get("mcap_b"):
                mc = float(row["mcap_b"])
                if cur in ("JPY", "KRW", "TWD", "HKD") and mc > 80.0:
                    row["mcap_b"] = round(mc * fx.get(cur, 1.0), 2)
                break
        row["ssot"] = ssot_map.get(tk)
        if row.get("loo_flag") == "LOW_LOO_DECOUPLED_WATCH" or row.get("pool_id") in ("B03_L1A_IMM", "B03_L1A_ADC", "B03_L1A_GENE", "B06_L1A_TRVL", "B06_L1A_ECOM", "B07_L1A_CRYP", "B04_L1D_STRM"):
            row["summary_en"] = ((profs.get(tk) or {}).get("business_summary") or "")[:360]
        combined[tk] = row

    for tk, g in glob_add["tickers"].items():
        if tk in combined:
            continue
        tpid = OLD_TO_NEW_HINT.get(g["target_pool_id"], g["target_pool_id"])
        if tk in ("ADS.DE", "ITX.MC", "9983.T"):
            tpid = "B06_L1B_APPR"
        combined[tk] = {
            "ticker": tk, "is_new_global": True, "name": g.get("name"),
            "mcap_b": g.get("mcap_b"), "tier_tag": g.get("tier_tag"),
            "listing_region": g.get("listing_region"), "pool_id": tpid,
            "book_id": POOL_MAP_V2[tpid]["book_id"],
            "summary_en": g.get("summary_en", "")[:600], "ssot": ssot_map.get(tk),
        }

    # Partition into 9 domain packs by book/sub-domain
    def pack_key(r: dict) -> str:
        bk = r.get("book_id") or POOL_MAP_V2.get(r.get("pool_id", ""), {}).get("book_id", "B01")
        pid = r.get("pool_id") or ""
        if bk == "B01": return "P01_B01_TECH_SEMI"
        if bk == "B02": return "P02_B02_POWER_NUC" if (pid.startswith("B02_L1A") or pid.startswith("B02_L1B")) else "P03_B02_AERO_ROBO_IND"
        if bk == "B03": return "P04_B03_PHARMA_DRUGS" if pid.startswith("B03_L1A") else "P05_B03_DIAG_MEDTECH"
        if bk == "B04": return "P06_B04_CLOUD_SOFT_MEDIA"
        if bk == "B05": return "P07_B05_RESOURCES"
        if bk == "B06": return "P08_B06_CONSUMER"
        return "P09_B07_FINANCE"

    packs: dict[str, list[dict]] = {}
    for tk, r in sorted(combined.items()):
        packs.setdefault(pack_key(r), []).append({
            "t": tk, "mc": r.get("mcap_b"), "tier": r.get("tier_tag"), "reg": r.get("listing_region"),
            "cur_pid": r.get("pool_id"), "new": bool(r.get("is_new_global")), "held": bool(r.get("is_held")),
            "loo": r.get("loo_120d"), "loo_flag": r.get("loo_flag"),
            "what": r.get("what_it_does_cn"), "moat": r.get("bottleneck_or_moat_cn"),
            "trap": r.get("key_watch_or_trap_cn"), "sum_en": r.get("summary_en"), "ssot": r.get("ssot"),
        })

    manifest = {"total_pools_v21": len(POOLS_V2), "packs": []}
    for pk, rows in sorted(packs.items()):
        p = os.path.join(PACK_DIR, f"{pk}.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"pack_id": pk, "count": len(rows), "stocks": rows}, f, ensure_ascii=False, indent=2)
        manifest["packs"].append({"pack_id": pk, "count": len(rows), "path": p})
        print(f"  {pk:25s}: {len(rows):3d} stocks")
    with open(os.path.join(OUT_DIR, "v21_audit_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Prepared {len(packs)} domain packs | Total stocks={sum(len(v) for v in packs.values())} | Blueprint pools={len(POOLS_V2)}")

if __name__ == "__main__":
    main()

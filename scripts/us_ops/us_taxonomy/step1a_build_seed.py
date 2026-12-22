#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1A: Build >=1B US + Global Non-US Core Node seed universe JSON."""
from __future__ import annotations

import json
import os
from typing import Any
import pandas as pd
from curl_cffi import requests as cffi_req

OUT_DIR = "sim-portfolio/data/us_mainline_master"
os.makedirs(OUT_DIR, exist_ok=True)

# Curated Global Non-US Core Nodes (first-class global bottleneck citizens)
GLOBAL_NON_US_NODES = [
    ("TSM", "TSM", "TW/ADR", True, "Taiwan Semiconductor Manufacturing"),
    ("ASML", "ASML", "EU/ADR", True, "ASML Holding"),
    ("000660.KS", "000660.KS", "KR", False, "SK Hynix"),
    ("005930.KS", "005930.KS", "KR", False, "Samsung Electronics"),
    ("8035.T", "8035.T", "JP", False, "Tokyo Electron"),
    ("6857.T", "6857.T", "JP", False, "Advantest"),
    ("6146.T", "6146.T", "JP", False, "Disco Corp"),
    ("6920.T", "6920.T", "JP", False, "Lasertec"),
    ("7735.T", "7735.T", "JP", False, "SCREEN Holdings"),
    ("4186.T", "4186.T", "JP", False, "Tokyo Ohka Kogyo"),
    ("4062.T", "4062.T", "JP", False, "Ibiden"),
    ("285A.T", "285A.T", "JP", False, "Kioxia Holdings"),
    ("6981.T", "6981.T", "JP", False, "Murata Manufacturing"),
    ("7011.T", "7011.T", "JP", False, "Mitsubishi Heavy Industries"),
    ("ASM.AS", "ASM.AS", "EU", False, "ASM International"),
    ("BESI.AS", "BESI.AS", "EU", False, "BE Semiconductor Industries"),
    ("IFX.DE", "IFX.DE", "EU", False, "Infineon Technologies"),
    ("ENR.DE", "ENR.DE", "EU", False, "Siemens Energy"),
    ("SU.PA", "SU.PA", "EU", False, "Schneider Electric"),
    ("LR.PA", "LR.PA", "EU", False, "Legrand"),
    ("SAF.PA", "SAF.PA", "EU", False, "Safran"),
    ("RR.L", "RR.L", "EU", False, "Rolls-Royce Holdings"),
    ("ABBN.SW", "ABBN.SW", "EU", False, "ABB Ltd"),
    ("NVO", "NVO", "EU/ADR", True, "Novo Nordisk"),
    ("SAP", "SAP", "EU/ADR", True, "SAP SE"),
    ("RACE", "RACE", "EU/US", True, "Ferrari"),
    ("MELI", "MELI", "LATAM/US", True, "MercadoLibre"),
    ("NU", "NU", "LATAM/US", True, "Nu Holdings"),
    ("SE", "SE", "SG/ADR", True, "Sea Limited"),
    ("SPOT", "SPOT", "EU/US", True, "Spotify Technology"),
    ("AZN", "AZN", "EU/ADR", True, "AstraZeneca"),
    ("ARM", "ARM", "UK/ADR", True, "Arm Holdings"),
    ("2359.HK", "2359.HK", "HK", False, "WuXi AppTec"),
    ("1548.HK", "1548.HK", "HK", False, "GenScript Biotech"),
]

SECTOR_ETFS = ["SPY", "QQQ", "SMH", "IGV", "XLV", "XBI", "XLI", "XLU", "XLE", "GDX", "XLY", "XLP", "XLF"]
BAD_KW = ["warrant", "right", "preferred", "depositary shares rep", "units", "notes due", "debenture", "etf", "trust units", "closed end"]


def main() -> None:
    hdr = {"Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
    r = cffi_req.get("https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=8000&download=true", impersonate="chrome", headers=hdr, timeout=25)
    rows = (r.json().get("data") or {}).get("rows") or []

    v4 = pd.read_csv("sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv").set_index("ticker")
    with open("sim-portfolio/data/us_research_verdicts_ssot.json", encoding="utf-8") as f:
        ssot = (json.load(f).get("tickers") or {})
    with open("sim-portfolio/data/us_v4_live/weekly_v4_portfolio_peer_brief.json", encoding="utf-8") as f:
        held = set(json.load(f).get("held_tickers") or [])

    items: dict[str, dict[str, Any]] = {}
    for x in rows:
        sym = str(x.get("symbol") or "").strip()
        if not sym or "^" in sym or "/" in sym:
            continue
        nm = str(x.get("name") or "")
        if any(w in nm.lower() for w in BAD_KW):
            continue
        try:
            mc = float(x.get("marketCap") or 0) / 1e9
            px = float(str(x.get("lastsale") or "0").replace("$", "").replace(",", ""))
        except Exception:
            continue
        if mc < 1.0:
            continue
        tk = sym.replace(".", "-").upper()
        ctry = str(x.get("country") or "").strip()
        items[tk] = {
            "ticker": tk, "yf_symbol": tk, "name": nm, "mcap_b": round(mc, 2), "px": round(px, 2),
            "country": ctry, "listing_region": "US" if ctry == "United States" else (f"ADR/{ctry}" if ctry else "US_LISTED"),
            "tradable_in_us_book": True, "is_global_core_node": False,
            "nasdaq_sector": str(x.get("sector") or "").strip(), "nasdaq_industry": str(x.get("industry") or "").strip(),
            "is_held": tk in held,
        }

    for tk, yf_sym, reg, trad, nm in GLOBAL_NON_US_NODES:
        if tk in items:
            items[tk]["is_global_core_node"] = True
            items[tk]["listing_region"] = reg
        else:
            items[tk] = {
                "ticker": tk, "yf_symbol": yf_sym, "name": nm, "mcap_b": None, "px": None,
                "country": reg, "listing_region": reg, "tradable_in_us_book": trad, "is_global_core_node": True,
                "nasdaq_sector": "", "nasdaq_industry": "", "is_held": tk in held,
            }

    # Ensure every current holding is present (e.g., SPCX)
    for tk in held:
        if tk not in items:
            items[tk] = {
                "ticker": tk, "yf_symbol": tk, "name": tk, "mcap_b": None, "px": None,
                "country": "United States", "listing_region": "US", "tradable_in_us_book": True,
                "is_global_core_node": False, "nasdaq_sector": "", "nasdaq_industry": "", "is_held": True,
            }

    # Attach V4 & SSOT read-only joins
    for tk, d in items.items():
        if tk in v4.index:
            vr = v4.loc[tk]
            if isinstance(vr, pd.DataFrame):
                vr = vr.iloc[0]
            d["v4_score"] = None if pd.isna(vr.get("buwen_score_v4")) else round(float(vr["buwen_score_v4"]), 2)
            d["v4_rank_25b"] = None if pd.isna(vr.get("rank_v4_25b")) else int(vr["rank_v4_25b"])
            d["v4_sub16"] = str(vr.get("sub16_unrestricted") or "")
        ss_key = tk.replace(".", "_")
        ss = ssot.get(tk) or ssot.get(ss_key)
        if ss:
            d["research_ssot_tier"] = ss.get("f9_tier")
            d["research_ssot_verdict"] = ss.get("verdict")
            d["research_g_tier"] = ss.get("g_tier")
            d["research_g_pct"] = ss.get("g_pct")
            d["research_bear_downside_pct"] = ss.get("bear_downside_pct")
            d["research_bear_floor_px"] = ss.get("bear_40_floor_px")
            d["research_bottleneck_summary"] = ss.get("supply_bottleneck_summary")
            d["research_accounting_traps"] = ss.get("accounting_traps")

    out = {"generated_at": "2026-12-21", "sector_etfs": SECTOR_ETFS, "total": len(items), "tickers": items}
    out_path = os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    n5 = sum(1 for v in items.values() if (v.get("mcap_b") or 0) >= 5.0)
    ng = sum(1 for v in items.values() if v.get("is_global_core_node"))
    print(f"Saved {out_path}: total={len(items)} | >=5B={n5} | global_core={ng} | held={len(held)}")


if __name__ == "__main__":
    main()

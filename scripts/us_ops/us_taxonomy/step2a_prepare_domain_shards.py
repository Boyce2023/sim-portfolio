#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2A: Merge seed + profiles + liquidity and shard Core & 1B-5B candidates for parallel deep analysts."""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict

OUT_DIR = "sim-portfolio/data/us_mainline_master"
SHARD_IN = os.path.join(OUT_DIR, "shards_in")
os.makedirs(SHARD_IN, exist_ok=True)

# High-signal keywords overriding buggy NASDAQ/GICS sectors (e.g., MOD/IREN/OKLO/ASTS/SMR/PL)
KW_ROUTING = [
    ("B01", r"\b(semiconductor|wafer|foundry|lithography|photomask|hbm|dram|nand|gpu|asic|optical transceiver|photonic|eda software|quantum comput|etching|deposition)\b"),
    ("B02", r"\b(small modular reactor|nuclear reactor|uranium|gas turbine|fuel cell|data center cooling|liquid cooling|switchgear|transformer|substation|evtol|electric vertical|rocket|launch vehicle|satellite|orbital|lunar|aerospace|defense contractor|electrical contractor|mechanical contractor)\b"),
    ("B04", r"\b(ai cloud|neocloud|high performance computing data center|cybersecurity|zero trust|observability|cloud infrastructure|saas|enterprise software|advertising platform|game engine)\b"),
    ("B03", r"\b(glp-1|liquid biopsy|minimal residual disease|mrd|cancer screening|biopharmaceutical|biotechnology|surgical robot|medical device|life sciences|genomic|sequencing|clinical trial|diagnostic)\b"),
    ("B05", r"\b(gold mine|gold mining|precious metals royalty|silver mine|copper mine|lithium|rare earth|liquefied natural gas|lng terminal|midstream pipeline|oilfield services|oil and gas exploration)\b"),
]

PROMOTE_SECTORS = {"Technology", "Industrials", "Health Care", "Healthcare", "Energy", "Utilities", "Basic Materials", "Communication Services", "Telecommunications"}
ICONIC_1B_5B = {"OKLO", "SMR", "UEC", "UUUU", "FLNC", "AAOI", "RGTI", "QBTS", "JOBY", "ACHR", "LUNR", "PL", "RDW", "NEO", "RXRX", "SDGR", "CIFR", "CLSK", "NNE", "EOSE", "POET"}


def guess_book(d: dict) -> str:
    tk = d["ticker"]
    if tk in ("NVDA", "AMD", "INTC", "TSM", "ASML", "LRCX", "AMAT", "KLAC", "AVGO", "MRVL", "MU", "AAOI", "ALAB", "CRDO", "IONQ", "RGTI", "QBTS"):
        return "B01"
    if tk in ("SPCX", "OKLO", "SMR", "MOD", "VRT", "ETN", "GEV", "BE", "POWL", "PWR", "EME", "FIX", "RKLB", "ASTS", "PL", "LUNR", "RDW", "JOBY", "ACHR", "FLNC", "UEC", "UUUU", "NXE", "CCJ", "BWXT"):
        return "B02"
    if tk in ("NTRA", "GH", "LLY", "NVO", "TEM", "NEO", "RXRX", "SDGR", "DHR", "TMO", "ISRG", "DXCM"):
        return "B03"
    if tk in ("MSFT", "GOOG", "GOOGL", "AMZN", "META", "ORCL", "NET", "U", "CRWV", "NBIS", "IREN", "CIFR", "WULF", "CLSK", "NFLX", "SPOT", "DUOL", "APP", "PLTR", "SNOW", "CRWD", "PANW"):
        return "B04"
    if tk in ("IAG", "AEM", "NEM", "WPM", "FNV", "FCX", "SCCO", "MP", "LNG", "XOM", "CVX"):
        return "B05"
    txt = f"{d.get('name','')} {d.get('industry_yf','')} {d.get('business_summary','')[:600]}".lower()
    for bk, pat in KW_ROUTING:
        if re.search(pat, txt):
            return bk
    sec = (d.get("sector_yf") or d.get("nasdaq_sector") or "").lower()
    if "tech" in sec:
        return "B01" if any(k in txt for k in ("chip", "hardware", "electronic", "network", "storage")) else "B04"
    if "comm" in sec or "tele" in sec:
        return "B04"
    if "industr" in sec or "utilit" in sec:
        return "B02"
    if "health" in sec:
        return "B03"
    if "energy" in sec or "material" in sec:
        return "B05"
    if "financ" in sec or "real estate" in sec:
        return "B07"
    return "B06"


def main() -> None:
    with open(os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json"), encoding="utf-8") as f:
        seed = json.load(f)["tickers"]
    with open(os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json"), encoding="utf-8") as f:
        profs = json.load(f)
    with open(os.path.join(OUT_DIR, "us_liquidity_20d_1b_plus.json"), encoding="utf-8") as f:
        liq = json.load(f)

    core_buckets = defaultdict(list)
    base_only = []
    for tk, s in seed.items():
        p = profs.get(tk) or {}
        q = liq.get(tk) or {}
        mc = s.get("mcap_b") or p.get("mcap_yf_b") or 0.0
        dvol = q.get("avg_dvol_20d_m") or 0.0
        sec = p.get("sector_yf") or s.get("nasdaq_sector") or ""
        rec = {
            **s,
            "mcap_b": mc,
            "sector_yf": p.get("sector_yf") or "",
            "industry_yf": p.get("industry_yf") or "",
            "business_summary": (p.get("business_summary") or "")[:700],
            "pe_ttm": p.get("pe_ttm"),
            "pe_fwd": p.get("pe_fwd"),
            "gm_pct": p.get("gm_pct"),
            "opm_pct": p.get("opm_pct"),
            "rev_growth_pct": p.get("rev_growth_pct"),
            "next_earnings_date": p.get("next_earnings_date"),
            "avg_dvol_20d_m": dvol,
            "ret_3m_pct": q.get("ret_3m_pct"),
            "ret_1y_pct": q.get("ret_1y_pct"),
        }
        is_core_5b = mc >= 5.0
        is_global = bool(s.get("is_global_core_node"))
        is_held_or_ssot = bool(s.get("is_held") or s.get("research_ssot_tier"))
        # 1B-5B candidate screen for analyst evaluation (generous so analysts NEVER miss an OKLO!)
        is_1b5b_cand = (
            (1.0 <= mc < 5.0)
            and (
                tk in ICONIC_1B_5B
                or (dvol >= 20.0 and (sec in PROMOTE_SECTORS or (p.get("rev_growth_pct") or 0) >= 25.0))
            )
        )
        if is_core_5b or is_global or is_held_or_ssot or is_1b5b_cand:
            rec["input_candidate_type"] = (
                "GLOBAL_CORE" if is_global else
                ("CORE_25B+" if mc >= 25.0 else ("CORE_5B_25B" if is_core_5b else "EVAL_1B_5B_PROMOTE"))
            )
            bk = guess_book(rec)
            core_buckets[bk].append(rec)
        else:
            rec["tier_tag"] = "BASE_1B_5B_MONITOR"
            rec["book_guess"] = guess_book(rec)
            base_only.append(rec)

    manifest = []
    for bk in sorted(core_buckets.keys()):
        arr = sorted(core_buckets[bk], key=lambda x: -(x.get("mcap_b") or 0.0))
        # Chunk into ~55-stock analyst shards for deep per-stock reading
        chunk_sz = 55
        for idx in range(0, len(arr), chunk_sz):
            sub = arr[idx:idx + chunk_sz]
            sid = f"{bk}_part{idx // chunk_sz + 1:02d}"
            sp = os.path.join(SHARD_IN, f"{sid}.json")
            with open(sp, "w", encoding="utf-8") as f:
                json.dump({"shard_id": sid, "book_id": bk, "count": len(sub), "stocks": sub}, f, ensure_ascii=False, indent=2)
            manifest.append({"shard_id": sid, "book_id": bk, "count": len(sub), "path": sp})

    tot_analyst = sum(int(x["count"]) for x in manifest)
    with open(os.path.join(OUT_DIR, "shards_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"total_shards": len(manifest), "total_analyst_stocks": tot_analyst, "base_monitor_only": len(base_only), "shards": manifest}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "base_1b_5b_monitor_only.json"), "w", encoding="utf-8") as f:
        json.dump(base_only, f, ensure_ascii=False)
    print(f"Prepared {len(manifest)} shards ({tot_analyst} stocks for deep analyst reading) + {len(base_only)} base_monitor_only.")
    for bk in sorted(core_buckets.keys()):
        c_eval = sum(1 for x in core_buckets[bk] if x["input_candidate_type"] == "EVAL_1B_5B_PROMOTE")
        print(f"  {bk}: total={len(core_buckets[bk]):3d} (1B-5B eval={c_eval:2d})")


if __name__ == "__main__":
    main()

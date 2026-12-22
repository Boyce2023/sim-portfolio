#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1C: Fetch primary-source yfinance longBusinessSummary & fundamentals for Core + 1B-5B."""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import time
from curl_cffi import requests as cffi_req

OUT_DIR = "sim-portfolio/data/us_mainline_master"
SEED_PATH = os.path.join(OUT_DIR, "us_universe_seed_1b_plus.json")
OUT_JSON = os.path.join(OUT_DIR, "us_universe_profiles_1b_plus.json")

MODULES = "assetProfile,summaryDetail,financialData,defaultKeyStatistics,calendarEvents"


def get_yf_crumb():
    sess = cffi_req.Session(impersonate="chrome")
    sess.get("https://fc.yahoo.com", timeout=10)
    r = sess.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=10)
    crumb = r.text.strip()
    if not crumb or len(crumb) > 64 or "<" in crumb:
        raise RuntimeError(f"bad crumb: {crumb[:60]}")
    return sess, crumb


def raw_num(d, k):
    v = (d or {}).get(k)
    if isinstance(v, dict):
        return v.get("raw")
    return v


def parse_summary(res: dict) -> dict:
    ap = res.get("assetProfile") or {}
    sd = res.get("summaryDetail") or {}
    fd = res.get("financialData") or {}
    ks = res.get("defaultKeyStatistics") or {}
    ce = (res.get("calendarEvents") or {}).get("earnings") or {}
    ed_list = ce.get("earningsDate") or []
    next_earn = ed_list[0].get("fmt") if ed_list and isinstance(ed_list[0], dict) else None
    return {
        "sector_yf": ap.get("sector") or "",
        "industry_yf": ap.get("industry") or "",
        "country_yf": ap.get("country") or "",
        "employees": ap.get("fullTimeEmployees"),
        "website": ap.get("website") or "",
        "business_summary": (ap.get("longBusinessSummary") or "").strip(),
        "mcap_yf_b": round(raw_num(sd, "marketCap") / 1e9, 2) if raw_num(sd, "marketCap") else None,
        "pe_ttm": round(raw_num(sd, "trailingPE"), 1) if raw_num(sd, "trailingPE") else None,
        "pe_fwd": round(raw_num(sd, "forwardPE"), 1) if raw_num(sd, "forwardPE") else None,
        "ps_ttm": round(raw_num(sd, "priceToSalesTrailing12Months"), 2) if raw_num(sd, "priceToSalesTrailing12Months") else None,
        "gm_pct": round(raw_num(fd, "grossMargins") * 100, 1) if raw_num(fd, "grossMargins") is not None else None,
        "opm_pct": round(raw_num(fd, "operatingMargins") * 100, 1) if raw_num(fd, "operatingMargins") is not None else None,
        "rev_growth_pct": round(raw_num(fd, "revenueGrowth") * 100, 1) if raw_num(fd, "revenueGrowth") is not None else None,
        "fcf_b": round(raw_num(fd, "freeCashflow") / 1e9, 2) if raw_num(fd, "freeCashflow") else None,
        "rev_b": round(raw_num(fd, "totalRevenue") / 1e9, 2) if raw_num(fd, "totalRevenue") else None,
        "currency": fd.get("financialCurrency") or sd.get("currency") or "USD",
        "next_earnings_date": next_earn,
        "shares_short_pct": round(raw_num(ks, "shortPercentOfFloat") * 100, 1) if raw_num(ks, "shortPercentOfFloat") else None,
    }


def main() -> None:
    t0 = time.time()
    with open(SEED_PATH, encoding="utf-8") as f:
        seed = json.load(f)["tickers"]

    existing = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            existing = json.load(f)

    # Fetch ALL >=5B + ALL global_core + ALL held + ALL 1B-5B (total ~2476 tickers)
    targets = [(tk, d.get("yf_symbol") or tk) for tk, d in seed.items() if tk not in existing or not existing[tk].get("business_summary")]
    print(f"Total targets: {len(targets)} (already cached: {len(existing)})")
    if not targets:
        return

    sess, crumb = get_yf_crumb()
    cookies = dict(sess.cookies)

    def fetch_one(pair):
        tk, ys = pair
        url = f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{ys}?modules={MODULES}&crumb={crumb}"
        for att in range(3):
            try:
                r = cffi_req.get(url, impersonate="chrome", cookies=cookies, timeout=12)
                if r.status_code == 404:
                    return tk, {"err": "404"}
                if r.status_code in (401, 429):
                    time.sleep(1.5 * (att + 1))
                    continue
                j = r.json()
                res_list = (j.get("quoteSummary") or {}).get("result") or []
                if not res_list:
                    return tk, {"err": "empty"}
                return tk, parse_summary(res_list[0])
            except Exception as e:
                if att == 2:
                    return tk, {"err": str(e)[:80]}
                time.sleep(0.8 * (att + 1))
        return tk, {"err": "rate_limit"}

    done_ok, done_err = 0, 0
    batch_sz = 120
    for i in range(0, len(targets), batch_sz):
        batch = targets[i:i + batch_sz]
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            for tk, d in ex.map(fetch_one, batch):
                existing[tk] = d
                if d.get("business_summary"):
                    done_ok += 1
                else:
                    done_err += 1
        tmp = OUT_JSON + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False)
        os.replace(tmp, OUT_JSON)
        print(f"  profiles {min(i+batch_sz, len(targets))}/{len(targets)} | ok={done_ok} err={done_err} ({time.time()-t0:.1f}s)")
        # Refresh crumb if rate-limited spike
        if done_err > 15 and done_ok == 0:
            sess, crumb = get_yf_crumb()
            cookies = dict(sess.cookies)
        time.sleep(0.3)

    print(f"DONE {OUT_JSON}: total={len(existing)} ok_with_summary={sum(1 for v in existing.values() if v.get('business_summary'))} elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

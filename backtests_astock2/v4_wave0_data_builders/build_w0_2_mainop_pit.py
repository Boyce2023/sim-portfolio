"""W0-2 Track A Builder: Strict PIT main operating business products (2020-06-30 to 2026-06-30)."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import pandas as pd
from http_pool import RateLimiter, fetch_json, get_rss_mb

DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
FUND_PATH = os.path.join(DATA_DIR, "a_fundamentals_pit_2015_2026.parquet")
CKPT_DIR = os.path.join(os.path.dirname(__file__), "_ckpt_w0_2")
REPORT_DATES = [
    "2020-06-30", "2020-12-31", "2021-06-30", "2021-12-31",
    "2022-06-30", "2022-12-31", "2023-06-30", "2023-12-31",
    "2024-06-30", "2024-12-31", "2025-06-30", "2025-12-31",
    "2026-06-30",
]
COLS = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,MAINOP_TYPE,REPORT_DATE,ITEM_NAME,MAIN_BUSINESS_INCOME,MBI_RATIO,GROSS_RPOFIT_RATIO,MAIN_BUSINESS_COST,MAIN_BUSINESS_RPOFIT,MBR_RATIO,RANK,IS_NEW"
DC_LIMITER = RateLimiter(min_interval_sec=0.06)  # ~16 req/s polite pacing


def _fetch_period_type(report_date: str, mtype: str, pool: ThreadPoolExecutor) -> tuple[int, list[dict]]:
    flt = f"(REPORT_DATE='{report_date}')(MAINOP_TYPE=\"{mtype}\")"
    p1 = {
        "reportName": "RPT_F10_FN_MAINOP", "columns": COLS, "filter": flt,
        "pageSize": 500, "pageNumber": 1, "source": "WEB", "client": "WEB",
    }
    d1 = fetch_json(DATACENTER_URL, p1, limiter=DC_LIMITER)
    res = d1.get("result") or {}
    count = int(res.get("count") or 0)
    rows = list(res.get("data") or [])
    pages = max(1, math.ceil(count / 500)) if count else 0
    if pages > 1:
        futs = [
            pool.submit(fetch_json, DATACENTER_URL, {**p1, "pageNumber": pg}, 20.0, 5, DC_LIMITER)
            for pg in range(2, pages + 1)
        ]
        for fut in as_completed(futs):
            rows.extend((fut.result().get("result") or {}).get("data") or [])
    return count, rows


def build_mainop_pit(use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fetch RPT_F10_FN_MAINOP (product type=2, industry fallback=1) and join strict NOTICE_DATE."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    cache_pq = os.path.join(CKPT_DIR, "mainop_pit_cache.parquet")
    cache_meta = os.path.join(CKPT_DIR, "mainop_pit_meta.json")
    if use_cache and os.path.exists(cache_pq) and os.path.exists(cache_meta):
        return pd.read_parquet(cache_pq), json.load(open(cache_meta, "r", encoding="utf-8"))

    raw_type2, raw_type1 = [], []
    exp_t2, exp_t1 = 0, 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for dt in REPORT_DATES:
            c2, r2 = _fetch_period_type(dt, "2", pool)
            c1, r1 = _fetch_period_type(dt, "1", pool)
            exp_t2 += c2
            exp_t1 += c1
            raw_type2.extend(r2)
            raw_type1.extend(r1)
            print(f"[MAINOP] {dt}: type2={len(r2)}/{c2}, type1={len(r1)}/{c1}", flush=True)

    df2 = pd.DataFrame(raw_type2)
    df1 = pd.DataFrame(raw_type1)
    for d in (df2, df1):
        if not d.empty:
            d["report_date"] = d["REPORT_DATE"].astype(str).str[:10]
            d["code"] = d["SECURITY_CODE"].astype(str).str.strip().str.zfill(6)
            d["secucode"] = d["SECUCODE"].astype(str).str.strip()

    ashare_sfx = (".SH", ".SZ", ".BJ")
    ashare_pfx = ("60", "00", "30", "68", "92", "43", "83", "87")
    df2 = df2[df2["secucode"].str.endswith(ashare_sfx) & df2["code"].str.isdigit() & df2["code"].str.startswith(ashare_pfx)].copy()
    df1 = df1[df1["secucode"].str.endswith(ashare_sfx) & df1["code"].str.isdigit() & df1["code"].str.startswith(ashare_pfx)].copy()

    has_t2 = set(zip(df2["code"], df2["report_date"]))
    df1_fb = df1[[((c, r) not in has_t2) for c, r in zip(df1["code"], df1["report_date"])]].copy()
    df = pd.concat([df2, df1_fb], ignore_index=True)

    df["item_name"] = df["ITEM_NAME"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["code", "report_date", "MAINOP_TYPE", "item_name"], keep="first").reset_index(drop=True)

    fund = pd.read_parquet(FUND_PATH, columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "notice_date_imputed"])
    fund["code"] = fund["SECURITY_CODE"].astype(str).str.strip().str.zfill(6)
    fund["report_date"] = pd.to_datetime(fund["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fund["notice_dt"] = pd.to_datetime(fund["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fund = fund.sort_values(["code", "report_date", "notice_dt"]).drop_duplicates(["code", "report_date"], keep="first")

    df = df.merge(fund[["code", "report_date", "notice_dt", "notice_date_imputed"]], on=["code", "report_date"], how="left")
    unmatched_mask = df["notice_dt"].isna()
    rdate_dt = pd.to_datetime(df.loc[unmatched_mask, "report_date"])
    offset_days = pd.Series(60, index=rdate_dt.index)
    offset_days[df.loc[unmatched_mask, "report_date"].str.endswith("12-31")] = 120
    df.loc[unmatched_mask, "notice_dt"] = (rdate_dt + pd.to_timedelta(offset_days, unit="D")).dt.strftime("%Y-%m-%d")
    df["notice_date_imputed"] = df["notice_date_imputed"].fillna(1).astype("int8")
    df.loc[unmatched_mask, "notice_date_imputed"] = 1

    assert (df["notice_dt"] >= df["report_date"]).all(), "PIT violation: notice_dt < report_date"

    inc_str = df["MAIN_BUSINESS_INCOME"].apply(lambda x: f"{x/1e8:.3f}亿" if pd.notna(x) else "NA")
    gm_str = df["GROSS_RPOFIT_RATIO"].apply(lambda x: f"{x*100:.2f}%" if pd.notna(x) else "NA")
    mbi_str = df["MBI_RATIO"].apply(lambda x: f"{x*100:.2f}%" if pd.notna(x) else "NA")
    mtype_lbl = df["MAINOP_TYPE"].map({"2": "product", "1": "industry_fallback"}).fillna("other")

    out = pd.DataFrame({
        "record_type": "MAINOP_PRODUCT_PIT",
        "pit_avail_date": df["notice_dt"],
        "report_date": df["report_date"],
        "notice_date_imputed": df["notice_date_imputed"],
        "code": df["code"],
        "name": df["SECURITY_NAME_ABBR"].astype(str).str.strip(),
        "item_name": df["item_name"],
        "revenue_pct": pd.to_numeric(df["MBI_RATIO"], errors="coerce"),
        "gross_margin": pd.to_numeric(df["GROSS_RPOFIT_RATIO"], errors="coerce"),
        "revenue_amt": pd.to_numeric(df["MAIN_BUSINESS_INCOME"], errors="coerce"),
        "profit_amt": pd.to_numeric(df["MAIN_BUSINESS_RPOFIT"], errors="coerce"),
        "mainop_type": df["MAINOP_TYPE"].astype(str),
        "first_seen_date": df["notice_dt"],
        "last_seen_date": df["notice_dt"],
        "total_appear_days": 1,
        "is_emerging_year_add": False,
        "detail_text": (
            "src=" + mtype_lbl + "|rpt=" + df["report_date"]
            + "|rev=" + inc_str + "|rev_pct=" + mbi_str + "|gm=" + gm_str
        ),
    })

    meta = {
        "expected_api_type2": exp_t2,
        "expected_api_type1": exp_t1,
        "final_rows": len(out),
        "type2_rows": int((out["mainop_type"] == "2").sum()),
        "type1_fallback_rows": int((out["mainop_type"] == "1").sum()),
        "unique_stocks": int(out["code"].nunique()),
        "matched_fund_notice_rows": int((~unmatched_mask).sum()),
        "imputed_notice_rows": int(unmatched_mask.sum()),
        "rss_mb": round(get_rss_mb(), 2),
    }
    out.to_parquet(cache_pq, index=False, compression="zstd")
    json.dump(meta, open(cache_meta, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return out, meta


if __name__ == "__main__":
    df_m, m_meta = build_mainop_pit(use_cache=False)
    print("[MAINOP CACHE DONE]", m_meta, flush=True)

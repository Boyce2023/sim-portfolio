"""Patch integer ratingChange=0 (upgrade) and label 4->无变动 in W0-1 parquets + audit."""
from __future__ import annotations
import json
import math
import os
import pandas as pd
from http_pool import RateLimiter, fetch_json

API_URL = "https://reportapi.eastmoney.com/report/list"
DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
LIMITER = RateLimiter(min_interval_sec=0.22)


def fetch_rc0_codes(qtype: int) -> set[str]:
    codes: set[str] = set()
    p1 = {
        "industryCode": "*", "pageSize": 100, "industry": "*", "rating": "",
        "ratingChange": "0", "beginTime": "2021-01-01", "endTime": "2026-11-27",
        "pageNo": 1, "fields": "", "qType": qtype, "orgCode": "", "code": "*", "rcode": "",
    }
    d1 = fetch_json(API_URL, p1, limiter=LIMITER)
    hits = int(d1.get("hits") or 0)
    for r in (d1.get("data") or []):
        if r.get("infoCode"):
            codes.add(str(r["infoCode"]).strip())
    pages = max(1, math.ceil(hits / 100))
    for p in range(2, pages + 1):
        dp = fetch_json(API_URL, {**p1, "pageNo": p}, limiter=LIMITER)
        for r in (dp.get("data") or []):
            if r.get("infoCode"):
                codes.add(str(r["infoCode"]).strip())
    assert len(codes) == hits, f"qType={qtype} rc=0 expected {hits}, got {len(codes)}"
    return codes


def main() -> None:
    audit = json.load(open(os.path.join(DATA_DIR, "a_broker_reports_5y_audit.json"), "r", encoding="utf-8"))
    for qtype, fname in [(0, "a_broker_reports_5y_pit.parquet"), (1, "a_industry_reports_5y_pit.parquet")]:
        rc0_codes = fetch_rc0_codes(qtype)
        fpath = os.path.join(DATA_DIR, fname)
        df = pd.read_parquet(fpath)
        mask0 = df["info_code"].isin(rc0_codes)
        df.loc[mask0, "rating_change_code"] = "0"
        df.loc[mask0, "rating_change_label"] = "调高"
        df.loc[df["rating_change_code"] == "4", "rating_change_label"] = "无变动"
        df.to_parquet(fpath, index=False, compression="zstd")
        audit["datasets"][fname]["rating_change_dist"] = {str(k): int(v) for k, v in df["rating_change_code"].value_counts().items()}
        audit["datasets"][fname]["rating_change_label_dist"] = {str(k): int(v) for k, v in df["rating_change_label"].value_counts().items()}
        print(f"[PATCH] {fname}: patched rc=0 rows={int(mask0.sum())}/{len(rc0_codes)} dist={audit['datasets'][fname]['rating_change_label_dist']}")
    with open(os.path.join(DATA_DIR, "a_broker_reports_5y_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

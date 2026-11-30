"""W0-1 Builder: 5-year A-share broker & industry reports (2021-01-01 to 2026-11-27)."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import time
import pandas as pd
from http_pool import RateLimiter, fetch_json, get_rss_mb

API_URL = "https://reportapi.eastmoney.com/report/list"
DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
CKPT_DIR = os.path.join(os.path.dirname(__file__), "_ckpt_w0_1")
RATING_CHANGE_MAP = {"0": "调高", "1": "调低", "2": "首次覆盖", "3": "维持", "4": "无变动", "": "无评级"}
FIRST_COV_RE = re.compile(r"首次覆盖|首次给予|首次评级|首次点评|首次推荐|首次关注|首次深度|深度报告.*首次|首次.*深度")
LIMITER = RateLimiter(min_interval_sec=0.22)  # ~4.5 req/s polite pacing for EdgeOne


def _build_params(qtype: int, begin: str, end: str, page: int) -> dict:
    return {
        "industryCode": "*", "pageSize": 100, "industry": "*", "rating": "",
        "ratingChange": "", "beginTime": begin, "endTime": end,
        "pageNo": page, "fields": "", "qType": qtype, "orgCode": "", "code": "*", "rcode": "",
    }


def _quarter_slices() -> list[tuple[str, str]]:
    quarters = [
        ("01-01", "03-31"), ("04-01", "06-30"),
        ("07-01", "09-30"), ("10-01", "12-31"),
    ]
    out = []
    for yr in range(2021, 2027):
        for s_md, e_md in quarters:
            b, e = f"{yr}-{s_md}", f"{yr}-{e_md}"
            if yr == 2026 and s_md == "10-01":
                e = "2026-11-27"
            out.append((b, e))
    return out


def _fetch_slice(qtype: int, begin: str, end: str, pool: ThreadPoolExecutor) -> tuple[int, list[dict]]:
    d1 = fetch_json(API_URL, _build_params(qtype, begin, end, 1), limiter=LIMITER)
    hits = int(d1.get("hits") or 0)
    rows = list(d1.get("data") or [])
    if hits == 0:
        return 0, rows
    if hits > 8000:
        # Split quarter roughly at mid-month boundary
        yr, m1 = int(begin[:4]), int(begin[5:7])
        e_mid = f"{yr}-{m1 + 1:02d}-15"
        b_mid = f"{yr}-{m1 + 1:02d}-16"
        h1, r1 = _fetch_slice(qtype, begin, e_mid, pool)
        h2, r2 = _fetch_slice(qtype, b_mid, end, pool)
        return h1 + h2, r1 + r2
    pages = max(1, math.ceil(hits / 100))
    if pages > 1:
        futs = [pool.submit(fetch_json, API_URL, _build_params(qtype, begin, end, p), 20.0, 5, LIMITER) for p in range(2, pages + 1)]
        for fut in as_completed(futs):
            rows.extend(fut.result().get("data") or [])
    return hits, rows


def _to_float(val) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _normalize_rows(rows: list[dict], qtype: int) -> pd.DataFrame:
    recs = []
    for r in rows:
        info_code = str(r.get("infoCode") or "").strip()
        if not info_code:
            continue
        pdt = str(r.get("publishDate") or "").strip()
        raw_code = str(r.get("stockCode") or "").strip()
        code = raw_code.zfill(6) if (raw_code and raw_code.isdigit() and len(raw_code) <= 6) else raw_code
        title = str(r.get("title") or "").strip()
        _rc_raw = r.get("ratingChange")
        rc_code = "" if _rc_raw is None else str(_rc_raw).strip()
        em_rat = str(r.get("emRatingName") or "").strip()
        s_rat = str(r.get("sRatingName") or "").strip()
        org_s = str(r.get("orgSName") or "").strip()
        org_f = str(r.get("orgName") or "").strip()
        recs.append({
            "publish_date": pdt[:10], "publish_datetime": pdt, "code": code,
            "name": str(r.get("stockName") or "").strip(), "title": title,
            "org_name": org_s or org_f, "org_full_name": org_f,
            "org_code": str(r.get("orgCode") or "").strip(),
            "rating": em_rat or s_rat, "em_rating_name": em_rat, "s_rating_name": s_rat,
            "rating_change_code": rc_code,
            "rating_change_label": RATING_CHANGE_MAP.get(rc_code, f"未知({rc_code})"),
            "is_first_coverage": bool((rc_code == "2") or FIRST_COV_RE.search(title)),
            "eps_pred_y0": _to_float(r.get("predictThisYearEps")),
            "eps_pred_y1": _to_float(r.get("predictNextYearEps")),
            "eps_pred_y2": _to_float(r.get("predictNextTwoYearEps")),
            "pe_pred_y0": _to_float(r.get("predictThisYearPe")),
            "pe_pred_y1": _to_float(r.get("predictNextYearPe")),
            "pe_pred_y2": _to_float(r.get("predictNextTwoYearPe")),
            "industry_name": str(r.get("indvInduName") or "").strip() or str(r.get("industryName") or "").strip(),
            "industry_code": str(r.get("indvInduCode") or "").strip() or str(r.get("industryCode") or "").strip(),
            "author": str(r.get("author") or "").strip(),
            "indv_is_new": str(r.get("indvIsNew") or "").strip(),
            "info_code": info_code, "qtype": qtype,
        })
    df = pd.DataFrame(recs)
    return df.drop_duplicates(subset=["info_code"], keep="first").sort_values(["publish_date", "info_code"]).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    os.makedirs(CKPT_DIR, exist_ok=True)
    slices = _quarter_slices()
    audit = {"date_range": ["2021-01-01", "2026-11-27"], "datasets": {}}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for qtype, fname in [(0, "a_broker_reports_5y_pit.parquet"), (1, "a_industry_reports_5y_pit.parquet")]:
            total_api_hits = int((fetch_json(API_URL, _build_params(qtype, "2021-01-01", "2026-11-27", 1), limiter=LIMITER)).get("hits") or 0)
            slice_hits = 0
            parts = []
            for b, e in slices:
                ckpt_p = os.path.join(CKPT_DIR, f"qt{qtype}_{b}_{e}.parquet")
                if os.path.exists(ckpt_p):
                    sub_df = pd.read_parquet(ckpt_p)
                    h_q = int((fetch_json(API_URL, _build_params(qtype, b, e, 1), limiter=LIMITER)).get("hits") or 0)
                    if len(sub_df) >= max(1, int(h_q * 0.99)):
                        slice_hits += h_q
                        parts.append(sub_df)
                        continue
                h_q, raw_q = _fetch_slice(qtype, b, e, pool)
                slice_hits += h_q
                sub_df = _normalize_rows(raw_q, qtype)
                sub_df.to_parquet(ckpt_p, index=False, compression="zstd")
                parts.append(sub_df)
                print(f"[W0-1] qt={qtype} {b}..{e}: dedup={len(sub_df)}/{h_q} rss={get_rss_mb():.1f}MB", flush=True)

            df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["info_code"], keep="first")
            df = df.sort_values(["publish_date", "info_code"]).reset_index(drop=True)
            assert df["info_code"].isna().sum() == 0 and df["info_code"].is_unique
            comp_rate = len(df) / total_api_hits if total_api_hits else 0.0
            assert comp_rate >= 0.995, f"qType={qtype} completeness {comp_rate:.4f} < 0.995"
            df.to_parquet(os.path.join(DATA_DIR, fname), index=False, compression="zstd")
            yr_counts = df["publish_date"].str[:4].value_counts().sort_index().to_dict()
            audit["datasets"][fname] = {
                "qtype": qtype, "api_total_hits": total_api_hits, "api_slice_hits_sum": slice_hits,
                "deduped_rows": len(df), "completeness_vs_hits": round(comp_rate, 6),
                "zero_duplicate_info_code": bool(df["info_code"].is_unique),
                "yearly_counts": {str(k): int(v) for k, v in yr_counts.items()},
                "is_first_coverage_count": int(df["is_first_coverage"].sum()),
                "is_first_coverage_pct": round(float(df["is_first_coverage"].mean()), 6),
                "eps_pred_y0_coverage_pct": round(float(df["eps_pred_y0"].notna().mean()), 6),
                "eps_pred_y1_coverage_pct": round(float(df["eps_pred_y1"].notna().mean()), 6),
                "eps_pred_y2_coverage_pct": round(float(df["eps_pred_y2"].notna().mean()), 6),
                "rating_change_dist": {str(k): int(v) for k, v in df["rating_change_code"].value_counts().items()},
                "unique_stocks": int(df.loc[df["code"] != "", "code"].nunique()),
            }
            print(f"[W0-1] {fname}: rows={len(df)} hits={total_api_hits} ({comp_rate:.4%})", flush=True)

    audit["elapsed_sec"] = round(time.time() - t0, 2)
    audit["peak_rss_mb"] = round(get_rss_mb(), 2)
    with open(os.path.join(DATA_DIR, "a_broker_reports_5y_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[W0-1] ALL DONE in {audit['elapsed_sec']}s peak_rss={audit['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()

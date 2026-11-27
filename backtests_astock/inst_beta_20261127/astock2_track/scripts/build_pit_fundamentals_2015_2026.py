#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Permanent 2015-2026 Full-A + BSE PIT Quarterly Fundamentals & Earnings Preannouncement Builder.
Strictly D12 compliant (zero yfinance, zero akshare). Pure requests + proxy-stripped + resume cache.
Outputs:
  - /Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/a_fundamentals_pit_2015_2026.parquet
  - /Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/a_earnings_preannounce_pit_2015_2026.parquet
  - /Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/a_fundamentals_pit_audit.json
"""
import concurrent.futures
import json
import os
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
import requests

# 1. Strip proxies before any network call
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)

assert "yfinance" not in sys.modules, "D12 violation"
assert "akshare" not in sys.modules, "Forbidden akshare import"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = os.path.join(ROOT, "sim-portfolio/data")
PRICE_DIR = os.path.join(DATA_DIR, "cn_hk_price_db")
CACHE_DIR = os.path.join(
    ROOT, "sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track/cache_em"
)
os.makedirs(os.path.join(CACHE_DIR, "cpd"), exist_ok=True)
os.makedirs(os.path.join(CACHE_DIR, "pred"), exist_ok=True)
os.makedirs(os.path.join(CACHE_DIR, "f10"), exist_ok=True)

EM_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://data.eastmoney.com/",
}

REPORT_DATES_FIN = [
    f"{y}-{md}"
    for y in range(2014, 2027)
    for md in ("03-31", "06-30", "09-30", "12-31")
    if "2014-12-31" <= f"{y}-{md}" <= "2026-09-30"
]

REPORT_DATES_PRED = [
    f"{y}-{md}"
    for y in range(2014, 2027)
    for md in ("03-31", "06-30", "09-30", "12-31")
    if "2014-12-31" <= f"{y}-{md}" <= "2026-12-31"
]

CPD_COLS = [
    "SECURITY_CODE", "SECURITY_NAME_ABBR", "SECUCODE", "SECURITY_TYPE",
    "SECURITY_TYPE_CODE", "TRADE_MARKET", "BOARD_NAME", "REPORTDATE",
    "NOTICE_DATE", "UPDATE_DATE", "BASIC_EPS", "DEDUCT_BASIC_EPS", "BPS",
    "WEIGHTAVG_ROE", "TOTAL_OPERATE_INCOME", "YSTZ", "YSHZ",
    "PARENT_NETPROFIT", "SJLTZ", "SJLHZ", "XSMLL", "MGJYXJJE", "PUBLISHNAME",
]

PRED_COLS = [
    "SECUCODE", "SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORT_DATE",
    "NOTICE_DATE", "PREDICT_FINANCE_CODE", "PREDICT_FINANCE", "PREDICT_TYPE",
    "PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER", "ADD_AMP_LOWER", "ADD_AMP_UPPER",
    "PREYEAR_SAME_PERIOD", "CHANGE_REASON_EXPLAIN", "PREDICT_CONTENT",
    "IS_LATEST", "TRADE_MARKET", "SECURITY_TYPE",
]


def _request_json(params: dict, max_retries: int = 5) -> dict:
    sess = requests.Session()
    for attempt in range(max_retries):
        try:
            r = sess.get(EM_URL, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                j = r.json()
                if j.get("success") or j.get("code") == 9201:
                    return j
            time.sleep(0.5 * (2 ** attempt))
        except Exception:
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"Eastmoney request failed after {max_retries} retries: {params}")


def _fetch_quarter_report(report_name: str, date_col: str, rdate: str, cols_str: str, out_dir: str) -> str:
    cache_path = os.path.join(out_dir, f"{rdate}.parquet")
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        return cache_path

    p1 = _request_json({
        "reportName": report_name,
        "columns": cols_str,
        "filter": f"({date_col}='{rdate}')",
        "pageNumber": 1,
        "pageSize": 500,
        "source": "WEB",
        "client": "WEB",
    })
    res = p1.get("result")
    if not res or not res.get("data"):
        pd.DataFrame().to_parquet(cache_path, index=False)
        return cache_path

    pages = int(res.get("pages", 1))
    all_rows = list(res["data"])
    for pg in range(2, pages + 1):
        pj = _request_json({
            "reportName": report_name,
            "columns": cols_str,
            "filter": f"({date_col}='{rdate}')",
            "pageNumber": pg,
            "pageSize": 500,
            "source": "WEB",
            "client": "WEB",
        })
        if pj.get("result") and pj["result"].get("data"):
            all_rows.extend(pj["result"]["data"])

    df = pd.DataFrame(all_rows)
    df.to_parquet(cache_path, index=False)
    return cache_path


def _fetch_f10_code(code: str) -> list[dict]:
    cache_path = os.path.join(CACHE_DIR, "f10", f"{code}.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)
    j = _request_json({
        "reportName": "RPT_F10_FINANCE_MAINFINADATA",
        "columns": (
            "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,SECURITY_TYPE_CODE,"
            "REPORT_DATE,NOTICE_DATE,UPDATE_DATE,EPSJB,EPSKCJB,BPS,ROEJQ,"
            "TOTALOPERATEREVE,TOTALOPERATEREVETZ,DJD_TOI_QOQ,PARENTNETPROFIT,"
            "PARENTNETPROFITTZ,DJD_DPNP_QOQ,XSMLL,MGJYXJJE"
        ),
        "filter": f'(SECURITY_CODE="{code}")',
        "pageNumber": 1,
        "pageSize": 150,
        "source": "WEB",
        "client": "WEB",
    })
    rows = j.get("result", {}).get("data", []) if j.get("result") else []
    with open(cache_path, "w") as f:
        json.dump(rows, f, ensure_ascii=False)
    return rows


def _infer_ticker(code: str, secucode: str | None) -> str:
    if isinstance(secucode, str) and "." in secucode and secucode[:6] == code:
        return secucode
    if code.startswith(("60", "68", "69")):
        return f"{code}.SH"
    if code.startswith(("00", "30")):
        return f"{code}.SZ"
    if code.startswith(("92", "8", "4")):
        return f"{code}.BJ"
    return f"{code}.UNK"


def _conservative_impute_notice(report_dt: pd.Timestamp) -> pd.Timestamp:
    md = report_dt.strftime("%m-%d")
    if md == "12-31":
        return report_dt + pd.Timedelta(days=120)
    if md == "06-30":
        return report_dt + pd.Timedelta(days=60)
    return report_dt + pd.Timedelta(days=30)


def main():
    t0 = time.time()
    print(f"[Part2] Loading price universe codes from {PRICE_DIR} ...")
    ad_tickers = set(pd.read_parquet(os.path.join(PRICE_DIR, "a_daily.parquet"), columns=["ticker"])["ticker"].unique())
    dl_tickers = set(pd.read_parquet(os.path.join(PRICE_DIR, "a_delisted_daily.parquet"), columns=["ticker"])["ticker"].unique())
    bj_tickers = set(pd.read_parquet(os.path.join(PRICE_DIR, "bj_daily.parquet"), columns=["ticker"])["ticker"].unique())
    all_price_tickers = ad_tickers | dl_tickers | bj_tickers
    all_price_codes = {t[:6] for t in all_price_tickers}
    delisted_codes = {t[:6] for t in dl_tickers}
    print(f"  price codes: active_a={len(ad_tickers)}, delisted={len(dl_tickers)}, bj={len(bj_tickers)}, total_codes={len(all_price_codes)}")

    # 1. Fetch 48 quarters of RPT_LICO_FN_CPD
    print(f"[Part2] Fetching RPT_LICO_FN_CPD for {len(REPORT_DATES_FIN)} quarters (8 threads)...")
    cpd_cols_str = ",".join(CPD_COLS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(_fetch_quarter_report, "RPT_LICO_FN_CPD", "REPORTDATE", rd, cpd_cols_str, os.path.join(CACHE_DIR, "cpd")): rd
            for rd in REPORT_DATES_FIN
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rd = futs[fut]
            fut.result()
            if i % 12 == 0 or i == len(futs):
                print(f"  CPD progress: {i}/{len(futs)} ({rd}) elapsed={time.time()-t0:.1f}s")

    cpd_frames = []
    for rd in REPORT_DATES_FIN:
        p = os.path.join(CACHE_DIR, "cpd", f"{rd}.parquet")
        d = pd.read_parquet(p)
        if not d.empty:
            cpd_frames.append(d)
    cpd_raw = pd.concat(cpd_frames, ignore_index=True)
    cpd_raw["SECURITY_CODE"] = cpd_raw["SECURITY_CODE"].astype(str).str.zfill(6)

    # Filter strictly to A-shares + BSE (exclude NEEQ新三板 & B股 unless in known price DB)
    keep_mask = (
        (cpd_raw["SECURITY_TYPE"] == "A股")
        | (cpd_raw["TRADE_MARKET"] == "北京证券交易所")
        | (cpd_raw["SECURITY_CODE"].isin(all_price_codes))
    )
    cpd_a = cpd_raw[keep_mask].copy()
    cpd_a["data_source"] = "RPT_LICO_FN_CPD"
    cpd_codes = set(cpd_a["SECURITY_CODE"].unique())
    missing_codes = sorted(list(all_price_codes - cpd_codes))
    print(f"  CPD A+BJ rows={len(cpd_a)}, unique_codes={len(cpd_codes)}, missing_from_cpd={len(missing_codes)} (delisted={len(set(missing_codes) & delisted_codes)})")

    # 2. Fetch RPT_F10_FINANCE_MAINFINADATA for missing codes (delisted + any unmapped active/BJ)
    # Also include all delisted codes even if partial in CPD just in case
    supp_codes = sorted(list(set(missing_codes) | delisted_codes))
    print(f"[Part2] Supplementing {len(supp_codes)} delisted/missing codes via RPT_F10_FINANCE_MAINFINADATA...")
    f10_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_f10_code, c): c for c in supp_codes}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rows = fut.result()
            if rows:
                f10_rows.extend(rows)
            if i % 50 == 0 or i == len(futs):
                print(f"  F10 progress: {i}/{len(futs)} rows={len(f10_rows)}")

    if f10_rows:
        f10_df = pd.DataFrame(f10_rows)
        f10_df["SECURITY_CODE"] = f10_df["SECURITY_CODE"].astype(str).str.zfill(6)
        f10_df["REPORTDATE_STR"] = f10_df["REPORT_DATE"].astype(str).str[:10]
        f10_df = f10_df[(f10_df["REPORTDATE_STR"] >= "2014-12-31") & (f10_df["REPORTDATE_STR"] <= "2026-09-30")].copy()
        f10_mapped = pd.DataFrame({
            "SECURITY_CODE": f10_df["SECURITY_CODE"],
            "SECURITY_NAME_ABBR": f10_df["SECURITY_NAME_ABBR"],
            "SECUCODE": f10_df["SECUCODE"],
            "SECURITY_TYPE": np.where(f10_df["SECURITY_CODE"].isin(delisted_codes), "A股(退市)", "A股"),
            "SECURITY_TYPE_CODE": f10_df["SECURITY_TYPE_CODE"],
            "TRADE_MARKET": np.where(f10_df["SECURITY_CODE"].isin(delisted_codes), "已退市", "补录"),
            "BOARD_NAME": None,
            "REPORTDATE": f10_df["REPORT_DATE"],
            "NOTICE_DATE": f10_df["NOTICE_DATE"],
            "UPDATE_DATE": f10_df["UPDATE_DATE"],
            "BASIC_EPS": pd.to_numeric(f10_df["EPSJB"], errors="coerce"),
            "DEDUCT_BASIC_EPS": pd.to_numeric(f10_df["EPSKCJB"], errors="coerce"),
            "BPS": pd.to_numeric(f10_df["BPS"], errors="coerce"),
            "WEIGHTAVG_ROE": pd.to_numeric(f10_df["ROEJQ"], errors="coerce"),
            "TOTAL_OPERATE_INCOME": pd.to_numeric(f10_df["TOTALOPERATEREVE"], errors="coerce"),
            "YSTZ": pd.to_numeric(f10_df["TOTALOPERATEREVETZ"], errors="coerce"),
            "YSHZ": pd.to_numeric(f10_df["DJD_TOI_QOQ"], errors="coerce"),
            "PARENT_NETPROFIT": pd.to_numeric(f10_df["PARENTNETPROFIT"], errors="coerce"),
            "SJLTZ": pd.to_numeric(f10_df["PARENTNETPROFITTZ"], errors="coerce"),
            "SJLHZ": pd.to_numeric(f10_df["DJD_DPNP_QOQ"], errors="coerce"),
            "XSMLL": pd.to_numeric(f10_df["XSMLL"], errors="coerce"),
            "MGJYXJJE": pd.to_numeric(f10_df["MGJYXJJE"], errors="coerce"),
            "PUBLISHNAME": None,
            "data_source": "RPT_F10_FINANCE_MAINFINADATA",
        })
    else:
        f10_mapped = pd.DataFrame(columns=CPD_COLS + ["data_source"])

    # Combine CPD (priority 0) + F10 supplement (priority 1)
    cpd_a["_prio"] = 0
    f10_mapped["_prio"] = 1
    fin = pd.concat([cpd_a, f10_mapped], ignore_index=True)

    # Normalize dates & enforce strict PIT NOTICE_DATE
    fin["REPORTDATE"] = pd.to_datetime(fin["REPORTDATE"].astype(str).str[:10])
    fin["NOTICE_DATE_RAW"] = pd.to_datetime(fin["NOTICE_DATE"].astype(str).str[:10], errors="coerce")
    fin["UPDATE_DATE"] = pd.to_datetime(fin["UPDATE_DATE"].astype(str).str[:10], errors="coerce")

    # Deduplicate (SECURITY_CODE, REPORTDATE): prefer CPD, then earliest valid NOTICE_DATE_RAW
    fin = fin.sort_values(["SECURITY_CODE", "REPORTDATE", "_prio", "NOTICE_DATE_RAW"], na_position="last")
    fin = fin.drop_duplicates(subset=["SECURITY_CODE", "REPORTDATE"], keep="first").drop(columns=["_prio"]).reset_index(drop=True)

    # Conservative imputation if NOTICE_DATE_RAW is NaT or < REPORTDATE
    imputed_flags = np.zeros(len(fin), dtype=np.int8)
    pit_dates = fin["NOTICE_DATE_RAW"].copy()
    bad_mask = pit_dates.isna() | (pit_dates < fin["REPORTDATE"])
    if bad_mask.any():
        imputed_vals = [_conservative_impute_notice(rd) for rd in fin.loc[bad_mask, "REPORTDATE"]]
        pit_dates.loc[bad_mask] = pd.Series(imputed_vals, index=fin.index[bad_mask])
        imputed_flags[bad_mask.to_numpy()] = 1
    fin["NOTICE_DATE"] = pit_dates
    fin["notice_date_imputed"] = imputed_flags
    fin["is_delisted"] = fin["SECURITY_CODE"].isin(delisted_codes).astype(np.int8)
    fin["ticker"] = [_infer_ticker(c, sc) for c, sc in zip(fin["SECURITY_CODE"], fin["SECUCODE"])]

    # Ensure numeric dtypes cleanly
    num_cols = [
        "BASIC_EPS", "DEDUCT_BASIC_EPS", "BPS", "WEIGHTAVG_ROE",
        "TOTAL_OPERATE_INCOME", "YSTZ", "YSHZ", "PARENT_NETPROFIT",
        "SJLTZ", "SJLHZ", "XSMLL", "MGJYXJJE",
    ]
    for c in num_cols:
        fin[c] = pd.to_numeric(fin[c], errors="coerce")

    # Filter out any future announcements past 2026-11-26 if any exist
    fin = fin[fin["NOTICE_DATE"] <= pd.Timestamp("2026-11-26")].copy().reset_index(drop=True)

    fin_out_path = os.path.join(DATA_DIR, "a_fundamentals_pit_2015_2026.parquet")
    fin.to_parquet(fin_out_path, index=False)
    print(f"[Part2] Saved {fin_out_path} | rows={len(fin)}, codes={fin['SECURITY_CODE'].nunique()}, imputed={int(fin['notice_date_imputed'].sum())}")

    # 3. Fetch RPT_PUBLIC_OP_NEWPREDICT
    print(f"[Part2] Fetching RPT_PUBLIC_OP_NEWPREDICT for {len(REPORT_DATES_PRED)} quarters (8 threads)...")
    pred_cols_str = ",".join(PRED_COLS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(_fetch_quarter_report, "RPT_PUBLIC_OP_NEWPREDICT", "REPORT_DATE", rd, pred_cols_str, os.path.join(CACHE_DIR, "pred")): rd
            for rd in REPORT_DATES_PRED
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rd = futs[fut]
            fut.result()
            if i % 12 == 0 or i == len(futs):
                print(f"  PRED progress: {i}/{len(futs)} ({rd}) elapsed={time.time()-t0:.1f}s")

    pred_frames = []
    for rd in REPORT_DATES_PRED:
        p = os.path.join(CACHE_DIR, "pred", f"{rd}.parquet")
        d = pd.read_parquet(p)
        if not d.empty:
            pred_frames.append(d)
    pred_raw = pd.concat(pred_frames, ignore_index=True)
    pred_raw["SECURITY_CODE"] = pred_raw["SECURITY_CODE"].astype(str).str.zfill(6)
    pred_keep = (
        (pred_raw["SECURITY_TYPE"] == "A股")
        | (pred_raw["TRADE_MARKET"] == "北京证券交易所")
        | (pred_raw["SECURITY_CODE"].isin(all_price_codes))
    )
    pred = pred_raw[pred_keep].copy().reset_index(drop=True)
    pred["REPORT_DATE"] = pd.to_datetime(pred["REPORT_DATE"].astype(str).str[:10])
    pred["NOTICE_DATE_RAW"] = pd.to_datetime(pred["NOTICE_DATE"].astype(str).str[:10], errors="coerce")
    p_imp = pred["NOTICE_DATE_RAW"].isna()
    pred["NOTICE_DATE"] = pred["NOTICE_DATE_RAW"]
    if p_imp.any():
        pred.loc[p_imp, "NOTICE_DATE"] = pred.loc[p_imp, "REPORT_DATE"]
    pred["notice_date_imputed"] = p_imp.astype(np.int8)
    pred["is_delisted"] = pred["SECURITY_CODE"].isin(delisted_codes).astype(np.int8)
    pred["ticker"] = [_infer_ticker(c, sc) for c, sc in zip(pred["SECURITY_CODE"], pred["SECUCODE"])]
    for c in ["PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "PREYEAR_SAME_PERIOD"]:
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    pred = pred[pred["NOTICE_DATE"] <= pd.Timestamp("2026-11-26")].copy().reset_index(drop=True)

    pred_out_path = os.path.join(DATA_DIR, "a_earnings_preannounce_pit_2015_2026.parquet")
    pred.to_parquet(pred_out_path, index=False)
    print(f"[Part2] Saved {pred_out_path} | rows={len(pred)}, codes={pred['SECURITY_CODE'].nunique()}")

    # 4. Build comprehensive audit JSON
    fin["YEAR"] = fin["REPORTDATE"].dt.year
    yearly_cov = {}
    for yr, grp in fin.groupby("YEAR"):
        yearly_cov[str(yr)] = {
            "rows": int(len(grp)),
            "unique_stocks": int(grp["SECURITY_CODE"].nunique()),
            "delisted_stocks": int(grp.loc[grp["is_delisted"] == 1, "SECURITY_CODE"].nunique()),
            "bj_stocks": int(grp.loc[grp["ticker"].str.endswith(".BJ"), "SECURITY_CODE"].nunique()),
            "notice_imputed_cnt": int(grp["notice_date_imputed"].sum()),
            "min_notice_date": grp["NOTICE_DATE"].min().strftime("%Y-%m-%d"),
            "max_notice_date": grp["NOTICE_DATE"].max().strftime("%Y-%m-%d"),
            "missing_rate_pct": {
                c: round(float(grp[c].isna().mean()) * 100.0, 2)
                for c in ["BASIC_EPS", "WEIGHTAVG_ROE", "TOTAL_OPERATE_INCOME", "YSTZ", "PARENT_NETPROFIT", "SJLTZ", "XSMLL", "MGJYXJJE"]
            },
        }

    covered_price_codes = set(fin["SECURITY_CODE"].unique()) & all_price_codes
    uncovered_price_codes = sorted(list(all_price_codes - covered_price_codes))
    audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "outputs": {
            "fundamentals_parquet": fin_out_path,
            "preannounce_parquet": pred_out_path,
        },
        "fundamentals_summary": {
            "total_rows": int(len(fin)),
            "unique_stocks": int(fin["SECURITY_CODE"].nunique()),
            "report_date_min": fin["REPORTDATE"].min().strftime("%Y-%m-%d"),
            "report_date_max": fin["REPORTDATE"].max().strftime("%Y-%m-%d"),
            "notice_date_min": fin["NOTICE_DATE"].min().strftime("%Y-%m-%d"),
            "notice_date_max": fin["NOTICE_DATE"].max().strftime("%Y-%m-%d"),
            "notice_date_imputed_rows": int(fin["notice_date_imputed"].sum()),
            "delisted_stocks_in_db": int(len(delisted_codes)),
            "delisted_stocks_covered": int(len(set(fin["SECURITY_CODE"].unique()) & delisted_codes)),
            "bj_stocks_in_db": int(len({t[:6] for t in bj_tickers})),
            "bj_stocks_covered": int(len(set(fin["SECURITY_CODE"].unique()) & {t[:6] for t in bj_tickers})),
            "price_universe_total_codes": int(len(all_price_codes)),
            "price_universe_covered_codes": int(len(covered_price_codes)),
            "price_universe_coverage_pct": round(len(covered_price_codes) / len(all_price_codes) * 100.0, 2),
            "uncovered_sample_codes": uncovered_price_codes[:20],
            "data_source_counts": fin["data_source"].value_counts().to_dict(),
        },
        "preannounce_summary": {
            "total_rows": int(len(pred)),
            "unique_stocks": int(pred["SECURITY_CODE"].nunique()),
            "delisted_stocks_covered": int(pred.loc[pred["is_delisted"] == 1, "SECURITY_CODE"].nunique()),
            "report_date_min": pred["REPORT_DATE"].min().strftime("%Y-%m-%d"),
            "report_date_max": pred["REPORT_DATE"].max().strftime("%Y-%m-%d"),
            "notice_date_min": pred["NOTICE_DATE"].min().strftime("%Y-%m-%d"),
            "notice_date_max": pred["NOTICE_DATE"].max().strftime("%Y-%m-%d"),
            "notice_date_imputed_rows": int(pred["notice_date_imputed"].sum()),
        },
        "yearly_fundamentals_coverage": yearly_cov,
    }
    audit_path = os.path.join(DATA_DIR, "a_fundamentals_pit_audit.json")
    with open(audit_path, "w") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[Part2] Saved {audit_path} | price_universe_cov={audit['fundamentals_summary']['price_universe_coverage_pct']}% | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

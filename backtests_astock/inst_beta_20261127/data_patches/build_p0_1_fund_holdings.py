#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""P0-1: Fetch 2015Q1-2026Q3 A-share Public Fund Holdings (Eastmoney zlsj/list) with strict PIT."""
import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import concurrent.futures
import json
import sys
import time
import numpy as np
import pandas as pd
import requests

assert "yfinance" not in sys.modules, "D12 violation"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
OUT_PQ = f"{ROOT}/sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet"
PATCH_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
CACHE_DIR = f"{PATCH_DIR}/_cache_fund_hold"
AUDIT_JSON = f"{PATCH_DIR}/p0_1_fund_holdings_audit.json"
os.makedirs(CACHE_DIR, exist_ok=True)

URL = "http://data.eastmoney.com/dataapi/zlsj/list"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "http://data.eastmoney.com/zlsj/",
}
LEADERS_16 = [
    "300308", "300394", "300502", "300570", "002428", "603678", "300408", "688183",
    "002463", "002938", "603186", "688146", "603629", "002929", "300750", "601012",
]

QUARTERS = [
    f"{y}-{md}"
    for y in range(2014, 2027)
    for md in ("03-31", "06-30", "09-30", "12-31")
    if "2014-12-31" <= f"{y}-{md}" <= "2026-09-30"
]


def _get_page(sess: requests.Session, qdate: str, page: int, retries: int = 5) -> dict:
    params = {
        "date": qdate, "type": "1", "zjc": "0",
        "sortField": "HOULD_NUM", "sortDirec": "1",
        "pageNum": str(page), "pageSize": "500", "p": str(page), "pageNo": str(page),
    }
    for att in range(retries):
        try:
            r = sess.get(URL, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, dict) and "data" in j:
                    return j
        except Exception:
            pass
        time.sleep(0.5 * (2 ** att))
    raise RuntimeError(f"Failed zlsj {qdate} page {page}")


def fetch_quarter(qdate: str) -> tuple[str, int]:
    cp = f"{CACHE_DIR}/{qdate}.parquet"
    if os.path.exists(cp) and os.path.getsize(cp) > 0:
        return qdate, len(pd.read_parquet(cp, columns=["code"]))
    sess = requests.Session()
    sess.trust_env = False
    j1 = _get_page(sess, qdate, 1)
    pages = int(j1.get("pages", 1) or 1)
    rows = list(j1.get("data") or [])
    for pg in range(2, pages + 1):
        jp = _get_page(sess, qdate, pg)
        rows.extend(jp.get("data") or [])
    recs = []
    for x in rows:
        c = str(x.get("SECURITY_CODE") or "").strip().zfill(6)
        if not c or c == "000000":
            continue
        recs.append({
            "code": c,
            "name": str(x.get("SECURITY_NAME_ABBR") or "").strip(),
            "secucode": str(x.get("SECUCODE") or "").strip(),
            "report_date": qdate,
            "fund_cnt": x.get("HOULD_NUM"),
            "hold_shares": x.get("TOTAL_SHARES"),
            "hold_mv": x.get("HOLD_VALUE"),
            "hold_pct_float": x.get("FREESHARES_RATIO"),
            "hold_pct_total": x.get("TOTALSHARES_RATIO"),
            "em_hold_chg_type": str(x.get("HOLDCHA") or "").strip(),
            "em_hold_chg_shares": x.get("HOLDCHA_NUM"),
            "em_hold_chg_pct": x.get("HOLDCHA_RATIO"),
        })
    df = pd.DataFrame(recs)
    df.to_parquet(cp, index=False)
    return qdate, len(df)


def pit_dates(qdate: str) -> tuple[str, str]:
    y = int(qdate[:4])
    md = qdate[5:]
    if md == "03-31":
        return f"{y}-05-01", f"{y}-05-01"
    if md == "06-30":
        return f"{y}-09-01", f"{y}-09-01"
    if md == "09-30":
        return f"{y}-11-01", f"{y}-11-01"
    return f"{y + 1}-04-01", f"{y + 1}-01-25"


def main():
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(fetch_quarter, QUARTERS))
    print(f"[P0-1] Fetched {len(res)} quarters in {time.time() - t0:.1f}s")

    frames = [pd.read_parquet(f"{CACHE_DIR}/{qd}.parquet") for qd in QUARTERS]
    df = pd.concat(frames, ignore_index=True)
    for col in ("fund_cnt", "hold_shares", "hold_mv", "hold_pct_float", "hold_pct_total", "em_hold_chg_shares", "em_hold_chg_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["fund_cnt"] = df["fund_cnt"].fillna(0).astype(np.int32)
    df = df.sort_values(["report_date", "code", "fund_cnt"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["code", "report_date"], keep="first").reset_index(drop=True)

    # Strict calendar-quarter QoQ and same-quarter YoY alignment (using 2014-12-31 as prior base for 2015-03-31)
    q_to_idx = {q: i for i, q in enumerate(QUARTERS)}
    df["_qi"] = df["report_date"].map(q_to_idx).astype(np.int32)

    prev1 = df[["code", "_qi", "fund_cnt", "hold_pct_float"]].copy()
    prev1["_qi"] = prev1["_qi"] + 1
    prev1 = prev1.rename(columns={"fund_cnt": "prev_q_fund_cnt", "hold_pct_float": "prev_q_hold_pct_float"})
    df = df.merge(prev1, on=["code", "_qi"], how="left")
    df["prev_q_fund_cnt"] = df["prev_q_fund_cnt"].fillna(0).astype(np.int32)
    df["prev_q_hold_pct_float"] = df["prev_q_hold_pct_float"].fillna(0.0).astype(np.float64)
    df["fund_cnt_qoq"] = (df["fund_cnt"] - df["prev_q_fund_cnt"]).astype(np.int32)
    df["hold_pct_float_qoq"] = (df["hold_pct_float"] - df["prev_q_hold_pct_float"]).astype(np.float64)

    prev4 = df[["code", "_qi", "fund_cnt", "hold_pct_float"]].copy()
    prev4["_qi"] = prev4["_qi"] + 4
    prev4 = prev4.rename(columns={"fund_cnt": "prev_yoy_fund_cnt", "hold_pct_float": "prev_yoy_hold_pct_float"})
    df = df.merge(prev4, on=["code", "_qi"], how="left")
    df["prev_yoy_fund_cnt"] = df["prev_yoy_fund_cnt"].fillna(0).astype(np.int32)
    df["prev_yoy_hold_pct_float"] = df["prev_yoy_hold_pct_float"].fillna(0.0).astype(np.float64)
    df["fund_cnt_yoy"] = (df["fund_cnt"] - df["prev_yoy_fund_cnt"]).astype(np.int32)
    df["hold_pct_float_yoy"] = (df["hold_pct_float"] - df["prev_yoy_hold_pct_float"]).astype(np.float64)

    # Inflection from low base (eliminating Q1/Q3 top10 -> Q2/Q4 full-report seasonal sawtooth):
    # Compare against same-report-type prior year (prev_yoy_fund_cnt) AND verify sequential expansion.
    is_full_rpt = df["report_date"].str.endswith(("06-30", "12-31"))
    min_cnt = np.where(is_full_rpt, 10, 5)
    max_base = np.where(is_full_rpt, 25, 10)
    df["new_inst_entry"] = (
        (df["fund_cnt"] >= min_cnt)
        & (df["prev_yoy_fund_cnt"] <= max_base)
        & (df["fund_cnt"] >= np.maximum(min_cnt, 2 * df["prev_yoy_fund_cnt"]))
        & (df["fund_cnt"] > df["prev_q_fund_cnt"])
    ).astype(np.int8)

    # Filter strictly to 47 target quarters: 2015-03-31 .. 2026-09-30
    df = df[df["report_date"] >= "2015-03-31"].copy().reset_index(drop=True)
    pit_pairs = [pit_dates(q) for q in df["report_date"]]
    df["pit_avail_date"] = [p[0] for p in pit_pairs]
    df["pit_top10_avail_date"] = [p[1] for p in pit_pairs]

    cols = [
        "code", "name", "secucode", "report_date", "pit_avail_date", "pit_top10_avail_date",
        "fund_cnt", "hold_shares", "hold_mv", "hold_pct_float", "hold_pct_total",
        "prev_q_fund_cnt", "fund_cnt_qoq", "hold_pct_float_qoq",
        "prev_yoy_fund_cnt", "fund_cnt_yoy", "hold_pct_float_yoy", "new_inst_entry",
        "em_hold_chg_type", "em_hold_chg_shares", "em_hold_chg_pct",
    ]
    df = df[cols].sort_values(["report_date", "code"]).reset_index(drop=True)
    df.to_parquet(OUT_PQ, index=False, compression="snappy")

    hits = sorted(set(LEADERS_16) & set(df["code"].unique()))
    leader_stats = {
        c: {
            "quarters": int((df["code"] == c).sum()),
            "latest_q": str(df.loc[df["code"] == c, "report_date"].max()),
            "max_fund_cnt": int(df.loc[df["code"] == c, "fund_cnt"].max()),
            "inflection_quarters": df.loc[(df["code"] == c) & (df["new_inst_entry"] == 1), "report_date"].tolist(),
        }
        for c in LEADERS_16
    }
    audit = {
        "output": OUT_PQ,
        "rows": int(len(df)),
        "unique_codes": int(df["code"].nunique()),
        "quarters_count": int(df["report_date"].nunique()),
        "report_date_min": str(df["report_date"].min()),
        "report_date_max": str(df["report_date"].max()),
        "pit_avail_date_min": str(df["pit_avail_date"].min()),
        "pit_avail_date_max": str(df["pit_avail_date"].max()),
        "leaders_hit": f"{len(hits)}/16",
        "leaders_missing": sorted(set(LEADERS_16) - set(hits)),
        "leader_details": leader_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[P0-1 DONE] rows={len(df):,}, quarters={df['report_date'].nunique()}, leaders={len(hits)}/16, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

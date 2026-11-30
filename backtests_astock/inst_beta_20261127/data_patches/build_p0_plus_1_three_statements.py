#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""P0+ Task 1: Fetch 2014Q4-2026Q3 A-share Three Financial Statements (PIT) via pure HTTP Eastmoney API.
Includes general corporates (G*) + banks/brokers/insurers (B*/S*/I*) + RPT_F10_EH_EQUITY exact share counts.
ZERO akshare, ZERO yfinance.
"""
import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import concurrent.futures
import datetime as dt
import json
import sys
import time
import numpy as np
import pandas as pd
import requests

assert "yfinance" not in sys.modules, "D12 violation"
assert "akshare" not in sys.modules, "akshare forbidden"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
OUT_PQ = f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet"
PATCH_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
CACHE_DIR = f"{PATCH_DIR}/_cache_3stmt"
AUDIT_JSON = f"{PATCH_DIR}/p0_plus_1_three_statements_audit.json"
os.makedirs(CACHE_DIR, exist_ok=True)

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://data.eastmoney.com/",
}
LEADERS_16 = [
    "300308", "300394", "300502", "300570", "002428", "603678", "300408", "688183",
    "002463", "002938", "603186", "688146", "603629", "002929", "300750", "601012",
]

# Fetch from 2014-03-31 so 2015Q1-2015Q3 YoY calculations have 4-quarter bases; final output filters >= 2014-12-31 (48 quarters).
FETCH_QUARTERS = [
    f"{y}-{md}"
    for y in range(2014, 2027)
    for md in ("03-31", "06-30", "09-30", "12-31")
    if "2014-03-31" <= f"{y}-{md}" <= "2026-09-30"
]

GBAL_COLS = [
    "SECURITY_CODE", "SECUCODE", "SECURITY_NAME_ABBR", "SECURITY_TYPE_CODE", "ORG_TYPE",
    "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "REPORT_TYPE", "OPINION_TYPE",
    "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_EQUITY", "TOTAL_PARENT_EQUITY",
    "MONETARYFUNDS", "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY",
    "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "FIXED_ASSET", "CIP", "GOODWILL", "SHARE_CAPITAL",
]
GINC_COLS = [
    "SECURITY_CODE", "SECUCODE", "SECURITY_NAME_ABBR", "SECURITY_TYPE_CODE", "ORG_TYPE",
    "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "REPORT_TYPE", "OPINION_TYPE",
    "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
    "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT",
    "DEDUCT_PARENT_NETPROFIT", "BASIC_EPS",
]
GCAS_COLS = [
    "SECURITY_CODE", "SECUCODE", "SECURITY_NAME_ABBR", "SECURITY_TYPE_CODE", "ORG_TYPE",
    "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "REPORT_TYPE", "OPINION_TYPE",
    "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET", "NETCASH_INVEST", "NETCASH_FINANCE",
]

BAL_NUM_COLS = [
    "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_EQUITY", "TOTAL_PARENT_EQUITY",
    "MONETARYFUNDS", "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY",
    "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "FIXED_ASSET", "CIP", "GOODWILL", "SHARE_CAPITAL",
]
INC_NUM_COLS = [
    "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
    "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT",
    "DEDUCT_PARENT_NETPROFIT", "BASIC_EPS",
]
CAS_NUM_COLS = [
    "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET", "NETCASH_INVEST", "NETCASH_FINANCE",
]


def _make_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.headers.update(HEADERS)
    return s


def _query_em(sess: requests.Session, report_name: str, columns: str, filt: str, page: int, page_size: int = 500, retries: int = 6, sort_cols: str = "", sort_types: str = "") -> dict:
    params = {
        "reportName": report_name,
        "columns": columns,
        "filter": filt,
        "pageNumber": str(page),
        "pageSize": str(page_size),
    }
    if sort_cols:
        params["sortColumns"] = sort_cols
        params["sortTypes"] = sort_types
    for att in range(retries):
        try:
            r = sess.get(URL, params=params, timeout=25)
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, dict) and j.get("success") is True:
                    return j.get("result") or {}
                if isinstance(j, dict) and j.get("result") is None and j.get("code") == 9201:
                    # 9201 = empty result
                    return {"data": [], "pages": 0, "count": 0}
        except Exception:
            pass
        time.sleep(0.4 * (2 ** att))
    raise RuntimeError(f"Failed Eastmoney {report_name} filt={filt} page={page}")


def _fetch_all_pages(sess: requests.Session, report_name: str, columns: str, filt: str) -> list[dict]:
    res1 = _query_em(sess, report_name, columns, filt, 1)
    rows = list(res1.get("data") or [])
    pages = int(res1.get("pages") or 1)
    for pg in range(2, pages + 1):
        resp = _query_em(sess, report_name, columns, filt, pg)
        rows.extend(resp.get("data") or [])
    return rows


def _fetch_eq_range_safe(start_d: str, end_d: str, ex: concurrent.futures.ThreadPoolExecutor) -> tuple[list[dict], int]:
    """Fetch RPT_F10_EH_EQUITY within END_DATE range using deterministic sort and adaptive bisection (<= 90 pages/slice)."""
    cols = "SECURITY_CODE,SECUCODE,SECURITY_TYPE_CODE,END_DATE,NOTICE_DATE,TOTAL_SHARES,TOTAL_A_SHARES,LISTED_A_SHARES,UNLIMITED_SHARES,LIMITED_SHARES"
    filt = f'(SECURITY_TYPE_CODE in ("058001001","058001008"))(END_DATE>=\'{start_d}\')(END_DATE<=\'{end_d}\')'
    sess = _make_session()
    res1 = _query_em(sess, "RPT_F10_EH_EQUITY", cols, filt, 1, sort_cols="END_DATE,SECURITY_CODE", sort_types="1,1")
    exp_cnt = int(res1.get("count") or 0)
    pages = int(res1.get("pages") or 0)
    if pages == 0 or exp_cnt == 0:
        return [], 0
    if pages > 90 and start_d < end_d:
        d1 = dt.date.fromisoformat(start_d)
        d2 = dt.date.fromisoformat(end_d)
        mid = d1 + dt.timedelta(days=(d2 - d1).days // 2)
        l_rows, l_cnt = _fetch_eq_range_safe(start_d, mid.isoformat(), ex)
        r_rows, r_cnt = _fetch_eq_range_safe((mid + dt.timedelta(days=1)).isoformat(), end_d, ex)
        return l_rows + r_rows, l_cnt + r_cnt

    rows = list(res1.get("data") or [])
    if pages > 1:
        def _pg(p: int) -> list[dict]:
            s = _make_session()
            return list(_query_em(s, "RPT_F10_EH_EQUITY", cols, filt, p, sort_cols="END_DATE,SECURITY_CODE", sort_types="1,1").get("data") or [])

        for chunk in ex.map(_pg, range(2, pages + 1)):
            rows.extend(chunk)
    return rows, exp_cnt


def fetch_quarter_task(args: tuple[str, str]) -> tuple[str, str, int]:
    stmt_kind, qdate = args
    cp = f"{CACHE_DIR}/{stmt_kind}_{qdate}.parquet"
    if os.path.exists(cp) and os.path.getsize(cp) > 0:
        return stmt_kind, qdate, len(pd.read_parquet(cp, columns=["SECURITY_CODE"]))

    sess = _make_session()
    filt = f"(REPORT_DATE='{qdate}')(SECURITY_TYPE_CODE in (\"058001001\",\"058001008\"))"
    if stmt_kind == "BAL":
        rows = _fetch_all_pages(sess, "RPT_F10_FINANCE_GBALANCE", ",".join(GBAL_COLS), filt)
        for sub_rpt in ("RPT_F10_FINANCE_BBALANCE", "RPT_F10_FINANCE_SBALANCE", "RPT_F10_FINANCE_IBALANCE"):
            sub_rows = _fetch_all_pages(sess, sub_rpt, "ALL", filt)
            for sr in sub_rows:
                rows.append({c: sr.get(c) for c in GBAL_COLS})
        keep_cols = GBAL_COLS
    elif stmt_kind == "INC":
        rows = _fetch_all_pages(sess, "RPT_F10_FINANCE_GINCOME", ",".join(GINC_COLS), filt)
        keep_cols = GINC_COLS
    elif stmt_kind == "CAS":
        rows = _fetch_all_pages(sess, "RPT_F10_FINANCE_GCASHFLOW", ",".join(GCAS_COLS), filt)
        for sub_rpt in ("RPT_F10_FINANCE_BCASHFLOW", "RPT_F10_FINANCE_SCASHFLOW", "RPT_F10_FINANCE_ICASHFLOW"):
            sub_rows = _fetch_all_pages(sess, sub_rpt, "ALL", filt)
            for sr in sub_rows:
                rows.append({c: sr.get(c) for c in GCAS_COLS})
        keep_cols = GCAS_COLS
    else:
        raise ValueError(stmt_kind)

    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=keep_cols)
    else:
        for c in keep_cols:
            if c not in df.columns:
                df[c] = np.nan
        df = df[keep_cols]
    df.to_parquet(cp, index=False)
    return stmt_kind, qdate, len(df)


def fetch_eh_equity() -> pd.DataFrame:
    cp = f"{CACHE_DIR}/eh_equity_all.parquet"
    if os.path.exists(cp) and os.path.getsize(cp) > 0:
        return pd.read_parquet(cp)

    ranges = [
        ("1990-01-01", "1999-12-31"),
        ("2000-01-01", "2004-12-31"),
        ("2005-01-01", "2009-12-31"),
    ] + [(f"{y}-01-01", f"{y}-12-31") for y in range(2010, 2028)]

    all_rows = []
    exp_total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for s_d, e_d in ranges:
            chunk, cnt = _fetch_eq_range_safe(s_d, e_d, ex)
            all_rows.extend(chunk)
            exp_total += cnt

    assert len(all_rows) == exp_total, f"eh_equity count mismatch: got={len(all_rows)} exp={exp_total}"
    df = pd.DataFrame(all_rows)
    df["code"] = df["SECURITY_CODE"].astype(str).str.strip().str.zfill(6)
    df["secucode"] = df["SECUCODE"].astype(str).str.strip()
    df = df[df["secucode"].str.endswith((".SH", ".SZ", ".BJ")) & df["code"].str.fullmatch(r"\d{6}")].copy()
    df["end_dt"] = pd.to_datetime(df["END_DATE"], errors="coerce").dt.normalize()
    df["notice_dt"] = pd.to_datetime(df["NOTICE_DATE"], errors="coerce").dt.normalize()
    df["pit_avail_dt"] = df[["end_dt", "notice_dt"]].max(axis=1)
    for col in ("TOTAL_SHARES", "TOTAL_A_SHARES", "LISTED_A_SHARES", "UNLIMITED_SHARES", "LIMITED_SHARES"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["pit_avail_dt", "TOTAL_SHARES"]).sort_values(["code", "pit_avail_dt", "end_dt"]).reset_index(drop=True)
    tmp = cp + ".tmp"
    df.to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, cp)
    print(f"[Task1] Fetched RPT_F10_EH_EQUITY cleanly: {len(df):,} rows (raw {exp_total:,}), {df['code'].nunique()} codes")
    return df


def _clean_stmt(kind: str, num_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    frames = [pd.read_parquet(f"{CACHE_DIR}/{kind}_{qd}.parquet") for qd in FETCH_QUARTERS]
    df = pd.concat(frames, ignore_index=True)
    raw_count = len(df)
    df["code"] = df["SECURITY_CODE"].astype(str).str.strip().str.zfill(6)
    df["secucode"] = df["SECUCODE"].astype(str).str.strip()
    df = df[df["secucode"].str.endswith((".SH", ".SZ", ".BJ")) & df["code"].str.fullmatch(r"\d{6}")].copy()

    # Exclude parent-only statements if any exist
    rtype = df["REPORT_TYPE"].fillna("").astype(str)
    parent_only_cnt = int(rtype.str.contains("母公司").sum())
    if parent_only_cnt > 0:
        df = df[~rtype.str.contains("母公司")].copy()

    df["report_dt"] = pd.to_datetime(df["REPORT_DATE"], errors="coerce").dt.normalize()
    df["notice_dt"] = pd.to_datetime(df["NOTICE_DATE"], errors="coerce").dt.normalize()
    df["update_dt"] = pd.to_datetime(df["UPDATE_DATE"], errors="coerce").dt.normalize()

    nat_notice_cnt = int(df["notice_dt"].isna().sum())
    inv_notice_cnt = int((df["notice_dt"] < df["report_dt"]).sum())

    # Sort by earliest original NOTICE_DATE, tie-breaking by non-null core fields & UPDATE_DATE
    df["_sort_notice"] = df["notice_dt"].fillna(pd.Timestamp("2099-12-31"))
    df["_sort_update"] = df["update_dt"].fillna(pd.Timestamp("2099-12-31"))
    df = df.sort_values(["code", "report_dt", "_sort_notice", "_sort_update"]).reset_index(drop=True)

    # Preserve max update_dt across any duplicates for restatement tracking
    max_upd = df.groupby(["code", "report_dt"], sort=False)["update_dt"].transform("max")
    dup_cnt = int(df.duplicated(subset=["code", "report_dt"]).sum())
    df["update_dt_max"] = max_upd
    df = df.drop_duplicates(subset=["code", "report_dt"], keep="first").reset_index(drop=True)

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["report_date"] = df["report_dt"].dt.strftime("%Y-%m-%d")
    df["notice_date"] = df["notice_dt"].dt.strftime("%Y-%m-%d")
    df["update_date"] = df["update_dt_max"].dt.strftime("%Y-%m-%d")

    stats = {
        "raw_rows": raw_count,
        "ashare_rows": int(len(df)),
        "parent_only_dropped": parent_only_cnt,
        "dup_dropped": dup_cnt,
        "nat_notice_cnt": nat_notice_cnt,
        "notice_lt_report_raw_cnt": inv_notice_cnt,
    }
    return df, stats


def main():
    t0 = time.time()
    tasks = [(k, q) for q in FETCH_QUARTERS for k in ("BAL", "INC", "CAS")]
    print(f"[Task1] Fetching {len(tasks)} quarter-statement slices ({len(FETCH_QUARTERS)} quarters x 3)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for i, (k, q, n) in enumerate(ex.map(fetch_quarter_task, tasks), 1):
            if i % 30 == 0 or i == len(tasks):
                print(f"  progress {i}/{len(tasks)} ({k} {q}: {n} rows) [{time.time()-t0:.1f}s]")

    eq_df = fetch_eh_equity()

    bal, st_b = _clean_stmt("BAL", BAL_NUM_COLS)
    inc, st_i = _clean_stmt("INC", INC_NUM_COLS)
    cas, st_c = _clean_stmt("CAS", CAS_NUM_COLS)
    print(f"[Task1] Cleaned: BAL={len(bal):,}, INC={len(inc):,}, CAS={len(cas):,}")

    # Rename metadata per statement before outer merge on (code, report_date)
    b_keep = ["code", "report_date", "secucode", "SECURITY_NAME_ABBR", "SECURITY_TYPE_CODE", "ORG_TYPE", "REPORT_TYPE", "OPINION_TYPE", "notice_dt", "update_dt_max"] + BAL_NUM_COLS
    i_keep = ["code", "report_date", "secucode", "SECURITY_NAME_ABBR", "SECURITY_TYPE_CODE", "ORG_TYPE", "REPORT_TYPE", "OPINION_TYPE", "notice_dt", "update_dt_max"] + INC_NUM_COLS
    c_keep = ["code", "report_date", "secucode", "SECURITY_NAME_ABBR", "SECURITY_TYPE_CODE", "ORG_TYPE", "REPORT_TYPE", "OPINION_TYPE", "notice_dt", "update_dt_max"] + CAS_NUM_COLS

    b = bal[b_keep].rename(columns={
        "secucode": "secucode_b", "SECURITY_NAME_ABBR": "name_b", "SECURITY_TYPE_CODE": "stc_b",
        "ORG_TYPE": "org_b", "REPORT_TYPE": "rtype_b", "OPINION_TYPE": "op_b",
        "notice_dt": "notice_b", "update_dt_max": "update_b",
    })
    i = inc[i_keep].rename(columns={
        "secucode": "secucode_i", "SECURITY_NAME_ABBR": "name_i", "SECURITY_TYPE_CODE": "stc_i",
        "ORG_TYPE": "org_i", "REPORT_TYPE": "rtype_i", "OPINION_TYPE": "op_i",
        "notice_dt": "notice_i", "update_dt_max": "update_i",
    })
    c = cas[c_keep].rename(columns={
        "secucode": "secucode_c", "SECURITY_NAME_ABBR": "name_c", "SECURITY_TYPE_CODE": "stc_c",
        "ORG_TYPE": "org_c", "REPORT_TYPE": "rtype_c", "OPINION_TYPE": "op_c",
        "notice_dt": "notice_c", "update_dt_max": "update_c",
    })

    m = b.merge(i, on=["code", "report_date"], how="outer").merge(c, on=["code", "report_date"], how="outer")
    m["secucode"] = m["secucode_b"].fillna(m["secucode_i"]).fillna(m["secucode_c"])
    m["name"] = m["name_b"].fillna(m["name_i"]).fillna(m["name_c"])
    m["SECURITY_TYPE_CODE"] = m["stc_b"].fillna(m["stc_i"]).fillna(m["stc_c"])
    m["ORG_TYPE"] = m["org_b"].fillna(m["org_i"]).fillna(m["org_c"])
    m["REPORT_TYPE"] = m["rtype_b"].fillna(m["rtype_i"]).fillna(m["rtype_c"])
    m["OPINION_TYPE"] = m["op_b"].fillna(m["op_i"]).fillna(m["op_c"])

    # Conservative PIT notice_dt = max available statement notice_dt (zero look-ahead across all 3 statements)
    m["notice_dt"] = m[["notice_b", "notice_i", "notice_c"]].max(axis=1)
    m["notice_dt_min"] = m[["notice_b", "notice_i", "notice_c"]].min(axis=1)
    m["update_dt"] = m[["update_b", "update_i", "update_c"]].max(axis=1)
    m["report_dt"] = pd.to_datetime(m["report_date"])

    # Check if any notice_dt < report_dt
    bad_pit_mask = m["notice_dt"].notna() & (m["notice_dt"] < m["report_dt"])
    bad_pit_cnt = int(bad_pit_mask.sum())
    if bad_pit_cnt > 0:
        print(f"[WARN] Found {bad_pit_cnt} rows with notice_dt < report_dt! Sample:")
        print(m.loc[bad_pit_mask, ["code", "report_date", "notice_dt", "notice_b", "notice_i", "notice_c"]].head(10))

    # Map exact PIT TOTAL_SHARES from RPT_F10_EH_EQUITY (as-of notice_dt, fallback report_dt if notice_dt NaT)
    m["_asof_dt"] = m["notice_dt"].fillna(m["report_dt"])
    eq_sorted = eq_df[["code", "pit_avail_dt", "TOTAL_SHARES", "TOTAL_A_SHARES"]].rename(
        columns={"TOTAL_SHARES": "TOTAL_SHARES_PIT", "TOTAL_A_SHARES": "TOTAL_A_SHARES_PIT"}
    ).sort_values(["pit_avail_dt", "code"]).reset_index(drop=True)
    m = m.sort_values(["_asof_dt", "code"]).reset_index(drop=True)
    m = pd.merge_asof(m, eq_sorted, left_on="_asof_dt", right_on="pit_avail_dt", by="code", direction="backward")
    m = m.drop(columns=["pit_avail_dt", "_asof_dt"])

    # Calendar quarter index for strict QoQ (-1) and YoY (-4)
    q_to_idx = {q: idx for idx, q in enumerate(FETCH_QUARTERS)}
    m["_qi"] = m["report_date"].map(q_to_idx).astype(np.int32)

    # Derived industrial leading indicators
    rev_base = m["OPERATE_INCOME"].where(m["OPERATE_INCOME"] > 0, m["TOTAL_OPERATE_INCOME"])
    m["gross_margin"] = np.where(
        (m["OPERATE_INCOME"] > 0) & m["OPERATE_COST"].notna(),
        (m["OPERATE_INCOME"] - m["OPERATE_COST"]) / m["OPERATE_INCOME"],
        np.nan,
    )
    m["capex_to_rev"] = np.where((rev_base > 0) & m["CONSTRUCT_LONG_ASSET"].notna(), m["CONSTRUCT_LONG_ASSET"] / rev_base, np.nan)
    m["inv_to_rev"] = np.where((rev_base > 0) & m["INVENTORY"].notna(), m["INVENTORY"] / rev_base, np.nan)
    m["rd_to_rev"] = np.where((rev_base > 0) & m["RESEARCH_EXPENSE"].notna(), m["RESEARCH_EXPENSE"] / rev_base, np.nan)
    m["ocf_to_ni"] = np.where(
        m["PARENT_NETPROFIT"].notna() & (m["PARENT_NETPROFIT"] != 0) & m["NETCASH_OPERATE"].notna(),
        m["NETCASH_OPERATE"] / m["PARENT_NETPROFIT"],
        np.nan,
    )

    both_na = m["CONTRACT_LIAB"].isna() & m["ADVANCE_RECEIVABLES"].isna()
    m["contract_liab_eff"] = np.where(
        both_na,
        np.nan,
        m["CONTRACT_LIAB"].fillna(0.0) + m["ADVANCE_RECEIVABLES"].fillna(0.0),
    )

    prev1 = m[["code", "_qi", "contract_liab_eff"]].copy()
    prev1["_qi"] = prev1["_qi"] + 1
    prev1 = prev1.rename(columns={"contract_liab_eff": "_cl_prev1"})
    prev4 = m[["code", "_qi", "contract_liab_eff", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT"]].copy()
    prev4["_qi"] = prev4["_qi"] + 4
    prev4 = prev4.rename(columns={
        "contract_liab_eff": "_cl_prev4",
        "TOTAL_OPERATE_INCOME": "_rev_prev4",
        "PARENT_NETPROFIT": "_np_prev4",
        "DEDUCT_PARENT_NETPROFIT": "_dnp_prev4",
    })
    m = m.merge(prev1, on=["code", "_qi"], how="left").merge(prev4, on=["code", "_qi"], how="left")

    m["contract_liab_qoq"] = np.where(
        m["contract_liab_eff"].notna() & (m["_cl_prev1"] > 0),
        (m["contract_liab_eff"] - m["_cl_prev1"]) / m["_cl_prev1"],
        np.nan,
    )
    m["contract_liab_yoy"] = np.where(
        m["contract_liab_eff"].notna() & (m["_cl_prev4"] > 0),
        (m["contract_liab_eff"] - m["_cl_prev4"]) / m["_cl_prev4"],
        np.nan,
    )
    m["rev_yoy"] = np.where(
        m["TOTAL_OPERATE_INCOME"].notna() & (m["_rev_prev4"] > 0),
        (m["TOTAL_OPERATE_INCOME"] - m["_rev_prev4"]) / m["_rev_prev4"],
        np.nan,
    )
    m["np_yoy"] = np.where(
        m["PARENT_NETPROFIT"].notna() & (m["_np_prev4"].abs() > 0),
        (m["PARENT_NETPROFIT"] - m["_np_prev4"]) / m["_np_prev4"].abs(),
        np.nan,
    )

    # Filter strictly to 48 target quarters: 2014-12-31 .. 2026-09-30
    m = m[m["report_date"] >= "2014-12-31"].copy().reset_index(drop=True)
    m["NOTICE_DATE"] = m["notice_dt"].dt.strftime("%Y-%m-%d")
    m["NOTICE_DATE_MIN"] = m["notice_dt_min"].dt.strftime("%Y-%m-%d")
    m["UPDATE_DATE"] = m["update_dt"].dt.strftime("%Y-%m-%d")
    m["SECURITY_CODE"] = m["code"]
    m["REPORT_DATE"] = m["report_date"]
    m["is_restated"] = (m["update_dt"].notna() & m["notice_dt"].notna() & (m["update_dt"] > m["notice_dt"])).astype(np.int8)

    out_cols = [
        "code", "secucode", "name", "report_date", "NOTICE_DATE", "NOTICE_DATE_MIN", "UPDATE_DATE", "is_restated",
        "SECURITY_TYPE_CODE", "ORG_TYPE", "REPORT_TYPE", "OPINION_TYPE",
        "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_EQUITY", "TOTAL_PARENT_EQUITY",
        "MONETARYFUNDS", "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY",
        "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "contract_liab_eff",
        "FIXED_ASSET", "CIP", "GOODWILL", "SHARE_CAPITAL", "TOTAL_SHARES_PIT", "TOTAL_A_SHARES_PIT",
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT",
        "DEDUCT_PARENT_NETPROFIT", "BASIC_EPS",
        "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET", "NETCASH_INVEST", "NETCASH_FINANCE",
        "gross_margin", "capex_to_rev", "contract_liab_yoy", "contract_liab_qoq",
        "inv_to_rev", "rd_to_rev", "ocf_to_ni", "rev_yoy", "np_yoy",
    ]
    out = m[out_cols].sort_values(["report_date", "code"]).reset_index(drop=True)
    out.to_parquet(OUT_PQ, index=False, compression="snappy")

    # Audit against 5,471 universe + 16 leaders
    d1 = pd.read_parquet(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", columns=["ticker"])
    d2 = pd.read_parquet(f"{DATA_DIR}/cn_hk_price_db/a_delisted_daily.parquet", columns=["ticker"])
    u5471 = set(d1["ticker"].str[:6].unique()) | set(d2["ticker"].str[:6].unique())
    delisted255 = set(d2["ticker"].str[:6].unique())
    codes_out = set(out["code"].unique())

    dup_final = int(out.duplicated(subset=["code", "report_date"]).sum())
    inv_final = int((pd.to_datetime(out["NOTICE_DATE"], errors="coerce") < pd.to_datetime(out["report_date"])).sum())
    nat_final = int(out["NOTICE_DATE"].isna().sum())
    hits_16 = sorted(set(LEADERS_16) & codes_out)

    leader_details = {}
    for c in LEADERS_16:
        sub = out[out["code"] == c]
        leader_details[c] = {
            "quarters": int(len(sub)),
            "min_q": str(sub["report_date"].min()) if len(sub) else None,
            "max_q": str(sub["report_date"].max()) if len(sub) else None,
            "latest_gross_margin": None if sub.empty or pd.isna(sub.iloc[-1]["gross_margin"]) else round(float(sub.iloc[-1]["gross_margin"]), 4),
            "latest_capex_to_rev": None if sub.empty or pd.isna(sub.iloc[-1]["capex_to_rev"]) else round(float(sub.iloc[-1]["capex_to_rev"]), 4),
            "latest_contract_liab_yoy": None if sub.empty or pd.isna(sub.iloc[-1]["contract_liab_yoy"]) else round(float(sub.iloc[-1]["contract_liab_yoy"]), 4),
        }

    audit = {
        "output": OUT_PQ,
        "rows": int(len(out)),
        "unique_codes": int(out["code"].nunique()),
        "quarters_count": int(out["report_date"].nunique()),
        "report_date_min": str(out["report_date"].min()),
        "report_date_max": str(out["report_date"].max()),
        "notice_date_min": str(out["NOTICE_DATE"].dropna().min()),
        "notice_date_max": str(out["NOTICE_DATE"].dropna().max()),
        "u5471_covered": int(len(u5471 & codes_out)),
        "u5471_total": int(len(u5471)),
        "u5471_missing": sorted(u5471 - codes_out),
        "delisted255_covered": int(len(delisted255 & codes_out)),
        "leaders_hit": f"{len(hits_16)}/16",
        "leaders_missing": sorted(set(LEADERS_16) - set(hits_16)),
        "duplicate_code_report_date": dup_final,
        "notice_lt_report_date": inv_final,
        "notice_nat_count": nat_final,
        "restated_rows": int(out["is_restated"].sum()),
        "statement_stats": {"BAL": st_b, "INC": st_i, "CAS": st_c},
        "missing_rates_pct": {
            col: round(float(out[col].isna().mean() * 100), 2)
            for col in [
                "TOTAL_ASSETS", "SHARE_CAPITAL", "TOTAL_SHARES_PIT", "OPERATE_INCOME", "OPERATE_COST",
                "RESEARCH_EXPENSE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE",
                "CONSTRUCT_LONG_ASSET", "contract_liab_eff", "gross_margin", "capex_to_rev", "contract_liab_yoy",
            ]
        },
        "leader_details": leader_details,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(
        f"[Task1 DONE] rows={len(out):,}, codes={out['code'].nunique()}, quarters={out['report_date'].nunique()}, "
        f"u5471={len(u5471 & codes_out)}/{len(u5471)}, delisted={len(delisted255 & codes_out)}/{len(delisted255)}, "
        f"leaders={len(hits_16)}/16, dup={dup_final}, inv_notice={inv_final}, nat_notice={nat_final}, elapsed={time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()

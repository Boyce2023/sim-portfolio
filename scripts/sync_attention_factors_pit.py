#!/opt/homebrew/bin/python3.13
"""Strict-PIT A-share Attention Factors Collector (2021-present, zero yfinance).
Fetches & maintains 4 datasets in sim-portfolio/data/attention_pit/:
  1. inst_survey_pit_2021_2026.parquet   (Eastmoney RPT_ORG_SURVEYNEW)
  2. holder_num_pit_2021_2026.parquet    (Eastmoney RPT_HOLDERNUM_DET)
  3. block_trade_pit_2021_2026.parquet   (Eastmoney RPT_DATA_BLOCKTRADE, A-shares)
  4. retail_hot_rank_daily.parquet       (Eastmoney stockrank daily snapshot)
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, json, os, ssl, time, urllib.parse, urllib.request
from datetime import datetime
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "attention_pit"
CTX = ssl._create_unverified_context()
EM_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"}


def _fetch_page(params: dict, retries: int = 4) -> tuple[int, list[dict]]:
    url = EM_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=18, context=CTX) as r:
                d = json.loads(r.read().decode("utf-8", "ignore"))
            if not d.get("success"):
                raise RuntimeError(f"success=False msg={d.get('message')}")
            res = d.get("result") or {}
            return int(res.get("pages") or 0), list(res.get("data") or [])
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    return 0, []


def _fetch_all(report: str, columns: str, flt: str, sort_col: str, page_size: int = 500, workers: int = 6) -> list[dict]:
    base = {
        "reportName": report, "columns": columns, "filter": flt,
        "sortColumns": sort_col, "sortTypes": "-1", "pageSize": str(page_size),
        "pageNumber": "1", "source": "WEB", "client": "WEB",
    }
    pages, rows1 = _fetch_page(base)
    if pages <= 1:
        return rows1
    all_rows = list(rows1)
    def _one(pg: int) -> list[dict]:
        p = dict(base, pageNumber=str(pg))
        _, r = _fetch_page(p)
        return r
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, pg) for pg in range(2, pages + 1)]
        for f in cf.as_completed(futs):
            all_rows.extend(f.result())
    return all_rows


def _atomic_save(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out_path)


def _merge_save(new_df: pd.DataFrame, out_path: Path, dedup_cols: list[str], sort_cols: list[str]) -> pd.DataFrame:
    if out_path.exists():
        old = pd.read_parquet(out_path)
        df = pd.concat([old, new_df], ignore_index=True)
    else:
        df = new_df
    df = df.drop_duplicates(subset=dedup_cols, keep="last").sort_values(sort_cols).reset_index(drop=True)
    _atomic_save(df, out_path)
    return df


def sync_inst_survey(start_date: str) -> dict:
    cols = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,NOTICE_DATE,RECEIVE_START_DATE,RECEIVE_END_DATE,RECEIVE_WAY_EXPLAIN,SUM,NUM,ORG_TYPE"
    flt = f'(IS_SOURCE="1")(NOTICE_DATE>=\'{start_date}\')'
    rows = _fetch_all("RPT_ORG_SURVEYNEW", cols, flt, "NOTICE_DATE", page_size=500, workers=6)
    raw = pd.DataFrame(rows)
    if raw.empty:
        return {"rows": 0}
    raw["code6"] = raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    raw["pit_avail_date"] = raw["NOTICE_DATE"].astype(str).str[:10]
    raw["survey_date"] = raw["RECEIVE_START_DATE"].astype(str).str[:10]
    raw["sum_org"] = pd.to_numeric(raw["SUM"], errors="coerce").fillna(0).astype("int32")
    ot = raw["ORG_TYPE"].fillna("").astype(str)
    raw["is_fund"] = ot.str.contains("基金").astype("int32")
    raw["is_sec"] = ot.str.contains("证券").astype("int32")
    raw["is_priv"] = ot.str.contains("私募").astype("int32")
    raw["is_ins"] = ot.str.contains("保险").astype("int32")
    raw["is_qfii"] = ot.str.contains("外资|QFII").astype("int32")
    agg = raw.groupby(["code6", "pit_avail_date", "survey_date"], as_index=False).agg(
        secucode=("SECUCODE", "first"), name=("SECURITY_NAME_ABBR", "first"),
        way=("RECEIVE_WAY_EXPLAIN", "first"), org_cnt=("sum_org", "max"),
        detail_rows=("NUM", "count"), fund_org_cnt=("is_fund", "sum"),
        sec_org_cnt=("is_sec", "sum"), priv_org_cnt=("is_priv", "sum"),
        ins_org_cnt=("is_ins", "sum"), qfii_org_cnt=("is_qfii", "sum"),
    )
    agg["org_cnt"] = agg[["org_cnt", "detail_rows"]].max(axis=1).astype("int32")
    out = DATA_DIR / "inst_survey_pit_2021_2026.parquet"
    df = _merge_save(agg, out, ["code6", "pit_avail_date", "survey_date"], ["pit_avail_date", "code6", "survey_date"])
    return {"path": str(out), "rows": len(df), "codes": int(df["code6"].nunique()), "min": str(df["pit_avail_date"].min()), "max": str(df["pit_avail_date"].max())}


def sync_holder_num(start_date: str) -> dict:
    cols = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,HOLD_NOTICE_DATE,END_DATE,PRE_END_DATE,HOLDER_NUM,PRE_HOLDER_NUM,HOLDER_NUM_CHANGE,HOLDER_NUM_RATIO,AVG_HOLD_NUM,AVG_MARKET_CAP,TOTAL_A_SHARES"
    flt = f"(HOLD_NOTICE_DATE>='{start_date}')"
    rows = _fetch_all("RPT_HOLDERNUM_DET", cols, flt, "HOLD_NOTICE_DATE", page_size=500, workers=6)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"rows": 0}
    df = pd.DataFrame({
        "code6": df["SECURITY_CODE"].astype(str).str[:6].str.zfill(6),
        "secucode": df["SECUCODE"].astype(str),
        "name": df["SECURITY_NAME_ABBR"].astype(str),
        "pit_avail_date": df["HOLD_NOTICE_DATE"].astype(str).str[:10],
        "end_date": df["END_DATE"].astype(str).str[:10],
        "pre_end_date": df["PRE_END_DATE"].astype(str).str[:10],
        "holder_num": pd.to_numeric(df["HOLDER_NUM"], errors="coerce").astype("float64"),
        "pre_holder_num": pd.to_numeric(df["PRE_HOLDER_NUM"], errors="coerce").astype("float64"),
        "holder_num_chg": pd.to_numeric(df["HOLDER_NUM_CHANGE"], errors="coerce").astype("float64"),
        "holder_num_chg_pct": pd.to_numeric(df["HOLDER_NUM_RATIO"], errors="coerce").astype("float32"),
        "avg_hold_shares": pd.to_numeric(df["AVG_HOLD_NUM"], errors="coerce").astype("float32"),
        "avg_hold_mv": pd.to_numeric(df["AVG_MARKET_CAP"], errors="coerce").astype("float32"),
    })
    out = DATA_DIR / "holder_num_pit_2021_2026.parquet"
    df = _merge_save(df, out, ["code6", "pit_avail_date", "end_date"], ["pit_avail_date", "code6", "end_date"])
    return {"path": str(out), "rows": len(df), "codes": int(df["code6"].nunique()), "min": str(df["pit_avail_date"].min()), "max": str(df["pit_avail_date"].max())}


def sync_block_trade(start_date: str) -> dict:
    cols = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,SECURITY_TYPE,TRADE_DATE,DEAL_PRICE,CLOSE_PRICE,PREMIUM_RATIO,DEAL_VOLUME,DEAL_AMT,BUYER_NAME,SELLER_NAME,DAILY_RANK"
    flt = f'(SECURITY_TYPE="EQA")(TRADE_DATE>=\'{start_date}\')'
    rows = _fetch_all("RPT_DATA_BLOCKTRADE", cols, flt, "TRADE_DATE", page_size=500, workers=6)
    raw = pd.DataFrame(rows)
    if raw.empty:
        return {"rows": 0}
    buyer = raw["BUYER_NAME"].fillna("").astype(str)
    seller = raw["SELLER_NAME"].fillna("").astype(str)
    df = pd.DataFrame({
        "trade_date": raw["TRADE_DATE"].astype(str).str[:10],
        "pit_avail_date": raw["TRADE_DATE"].astype(str).str[:10],
        "code6": raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6),
        "secucode": raw["SECUCODE"].astype(str),
        "name": raw["SECURITY_NAME_ABBR"].astype(str),
        "daily_rank": pd.to_numeric(raw["DAILY_RANK"], errors="coerce").fillna(0).astype("int32"),
        "deal_price": pd.to_numeric(raw["DEAL_PRICE"], errors="coerce").astype("float32"),
        "close_price": pd.to_numeric(raw["CLOSE_PRICE"], errors="coerce").astype("float32"),
        "premium_ratio": pd.to_numeric(raw["PREMIUM_RATIO"], errors="coerce").astype("float32"),
        "deal_vol_wan": pd.to_numeric(raw["DEAL_VOLUME"], errors="coerce").astype("float32"),
        "deal_amt_yuan": pd.to_numeric(raw["DEAL_AMT"], errors="coerce").astype("float64"),
        "buyer_name": buyer, "seller_name": seller,
        "is_inst_buyer": buyer.str.contains("机构专用"),
        "is_inst_seller": seller.str.contains("机构专用"),
    })
    out = DATA_DIR / "block_trade_pit_2021_2026.parquet"
    df = _merge_save(df, out, ["trade_date", "code6", "daily_rank", "deal_amt_yuan", "buyer_name"], ["trade_date", "code6", "daily_rank"])
    return {"path": str(out), "rows": len(df), "codes": int(df["code6"].nunique()), "min": str(df["trade_date"].min()), "max": str(df["trade_date"].max())}


def sync_hot_rank() -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for pg in (1, 2):
        body = json.dumps({"appId": "appId01", "globalId": "786e4c21-70dc-435a-93bb-38", "marketType": "", "pageNo": pg, "pageSize": 100}).encode()
        req = urllib.request.Request("https://emappdata.eastmoney.com/stockrank/getAllCurrentList", data=body, headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12, context=CTX) as r:
            d = json.loads(r.read().decode("utf-8", "ignore"))
        for it in (d.get("data") or []):
            sc = str(it.get("sc", ""))
            rows.append({"date": today, "pit_avail_date": today, "captured_at": ts, "code6": sc[-6:].zfill(6), "secucode": sc, "hot_rank": int(it.get("rk", 0)), "rank_chg": int(it.get("rc", 0)), "his_rank_chg": int(it.get("hisRc", 0))})
    df = pd.DataFrame(rows)
    out = DATA_DIR / "retail_hot_rank_daily.parquet"
    df = _merge_save(df, out, ["date", "code6"], ["date", "hot_rank"])
    return {"path": str(out), "rows": len(df), "dates": int(df["date"].nunique()), "latest": today}


def sync_inst_survey_hist(start_date: str = "2021-01-01", end_date: str = "2025-12-10", with_funds: bool = True) -> dict:
    # RPT_ORG_SURVEY hard-caps pageSize <= 50; slice by quarter and checkpoint each slice
    out = DATA_DIR / "inst_survey_pit_2021_2026.parquet"
    c1 = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,NOTICE_DATE,RECEIVE_START_DATE,RECEIVE_WAY_EXPLAIN,SUM"
    c2 = "SECURITY_CODE,NOTICE_DATE,RECEIVE_START_DATE"
    bounds = pd.date_range(start_date, end_date, freq="QS").strftime("%Y-%m-%d").tolist()
    if not bounds or bounds[0] > start_date:
        bounds = [start_date] + bounds
    if bounds[-1] < end_date:
        bounds.append(end_date)
    df = pd.read_parquet(out) if out.exists() else None
    # Phase A: pull all NUM="1" events (2021..2025 -> exact org_cnt across full 6 years in ~60s)
    for s_d, e_d in zip(bounds[:-1], bounds[1:]):
        f1 = f'(IS_SOURCE="1")(NUM="1")(NOTICE_DATE>=\'{s_d}\')(NOTICE_DATE<\'{e_d}\')'
        r1 = _fetch_all("RPT_ORG_SURVEY", c1, f1, "NOTICE_DATE", page_size=50, workers=6)
        if not r1:
            continue
        ev = pd.DataFrame(r1)
        ev["code6"] = ev["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
        ev["pit_avail_date"] = ev["NOTICE_DATE"].astype(str).str[:10]
        ev["survey_date"] = ev["RECEIVE_START_DATE"].astype(str).str[:10]
        ev["org_cnt"] = pd.to_numeric(ev["SUM"], errors="coerce").fillna(1).astype("int32")
        agg = ev.groupby(["code6", "pit_avail_date", "survey_date"], as_index=False).agg(
            secucode=("SECUCODE", "first"), name=("SECURITY_NAME_ABBR", "first"),
            way=("RECEIVE_WAY_EXPLAIN", "first"), org_cnt=("org_cnt", "max"),
        )
        agg["detail_rows"] = agg["org_cnt"]
        agg["fund_org_cnt"] = pd.array([pd.NA] * len(agg), dtype="Int32")
        for c in ("sec_org_cnt", "priv_org_cnt", "ins_org_cnt", "qfii_org_cnt"):
            agg[c] = pd.array([pd.NA] * len(agg), dtype="Int32")
        df = _merge_save(agg, out, ["code6", "pit_avail_date", "survey_date"], ["pit_avail_date", "code6", "survey_date"])
        print(f"  [survey_ev] {s_d}..{e_d}: +{len(agg)} -> total {len(df)}", flush=True)
    # Phase B: pull fund_org_cnt (newest quarters first: 2025 -> 2021)
    if with_funds and out.exists():
        for s_d, e_d in reversed(list(zip(bounds[:-1], bounds[1:]))):
            f2 = f'(IS_SOURCE="1")(ORG_TYPE="基金管理公司")(NOTICE_DATE>=\'{s_d}\')(NOTICE_DATE<\'{e_d}\')'
            r2 = _fetch_all("RPT_ORG_SURVEY", c2, f2, "NOTICE_DATE", page_size=50, workers=6)
            df = pd.read_parquet(out)
            mask = (df["pit_avail_date"] >= s_d) & (df["pit_avail_date"] < e_d)
            if r2:
                fd = pd.DataFrame(r2)
                fd["code6"] = fd["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
                fd["pit_avail_date"] = fd["NOTICE_DATE"].astype(str).str[:10]
                fd["survey_date"] = fd["RECEIVE_START_DATE"].astype(str).str[:10]
                fmap = fd.groupby(["code6", "pit_avail_date", "survey_date"]).size().to_dict()
            else:
                fmap = {}
            sub = df.loc[mask, ["code6", "pit_avail_date", "survey_date"]]
            vals = [int(fmap.get(k, 0)) for k in zip(sub["code6"], sub["pit_avail_date"], sub["survey_date"])]
            df.loc[mask, "fund_org_cnt"] = pd.array(vals, dtype="Int32")
            _atomic_save(df, out)
            print(f"  [survey_fund] {s_d}..{e_d}: updated {int(mask.sum())} events (fund_rows={len(r2)})", flush=True)
    df = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    return {"path": str(out), "rows": len(df), "codes": int(df["code6"].nunique()) if not df.empty else 0, "min": str(df["pit_avail_date"].min()) if not df.empty else "", "max": str(df["pit_avail_date"].max()) if not df.empty else ""}


def sync_inst_survey_hist(start_date: str = "2021-01-01", end_date: str = "2025-12-10", with_funds: bool = True) -> dict:
    # RPT_ORG_SURVEY hard-caps pageSize <= 50; slice by quarter and checkpoint each slice
    out = DATA_DIR / "inst_survey_pit_2021_2026.parquet"
    c1 = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,NOTICE_DATE,RECEIVE_START_DATE,RECEIVE_WAY_EXPLAIN,SUM"
    c2 = "SECURITY_CODE,NOTICE_DATE,RECEIVE_START_DATE"
    bounds = pd.date_range(start_date, end_date, freq="QS").strftime("%Y-%m-%d").tolist()
    if not bounds or bounds[0] > start_date:
        bounds = [start_date] + bounds
    if bounds[-1] < end_date:
        bounds.append(end_date)
    df = pd.read_parquet(out) if out.exists() else None
    # Phase A: pull all NUM="1" events (2021..2025 -> exact org_cnt across full 6 years in ~60s)
    for s_d, e_d in zip(bounds[:-1], bounds[1:]):
        f1 = f'(IS_SOURCE="1")(NUM="1")(NOTICE_DATE>=\'{s_d}\')(NOTICE_DATE<\'{e_d}\')'
        r1 = _fetch_all("RPT_ORG_SURVEY", c1, f1, "NOTICE_DATE", page_size=50, workers=6)
        if not r1:
            continue
        ev = pd.DataFrame(r1)
        ev["code6"] = ev["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
        ev["pit_avail_date"] = ev["NOTICE_DATE"].astype(str).str[:10]
        ev["survey_date"] = ev["RECEIVE_START_DATE"].astype(str).str[:10]
        ev["org_cnt"] = pd.to_numeric(ev["SUM"], errors="coerce").fillna(1).astype("int32")
        agg = ev.groupby(["code6", "pit_avail_date", "survey_date"], as_index=False).agg(
            secucode=("SECUCODE", "first"), name=("SECURITY_NAME_ABBR", "first"),
            way=("RECEIVE_WAY_EXPLAIN", "first"), org_cnt=("org_cnt", "max"),
        )
        agg["detail_rows"] = agg["org_cnt"]
        agg["fund_org_cnt"] = pd.array([pd.NA] * len(agg), dtype="Int32")
        for c in ("sec_org_cnt", "priv_org_cnt", "ins_org_cnt", "qfii_org_cnt"):
            agg[c] = pd.array([pd.NA] * len(agg), dtype="Int32")
        df = _merge_save(agg, out, ["code6", "pit_avail_date", "survey_date"], ["pit_avail_date", "code6", "survey_date"])
        print(f"  [survey_ev] {s_d}..{e_d}: +{len(agg)} -> total {len(df)}", flush=True)
    # Phase B: pull fund_org_cnt (newest quarters first: 2025 -> 2021)
    if with_funds and out.exists():
        for s_d, e_d in reversed(list(zip(bounds[:-1], bounds[1:]))):
            f2 = f'(IS_SOURCE="1")(ORG_TYPE="基金管理公司")(NOTICE_DATE>=\'{s_d}\')(NOTICE_DATE<\'{e_d}\')'
            r2 = _fetch_all("RPT_ORG_SURVEY", c2, f2, "NOTICE_DATE", page_size=50, workers=6)
            df = pd.read_parquet(out)
            mask = (df["pit_avail_date"] >= s_d) & (df["pit_avail_date"] < e_d)
            if r2:
                fd = pd.DataFrame(r2)
                fd["code6"] = fd["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
                fd["pit_avail_date"] = fd["NOTICE_DATE"].astype(str).str[:10]
                fd["survey_date"] = fd["RECEIVE_START_DATE"].astype(str).str[:10]
                fmap = fd.groupby(["code6", "pit_avail_date", "survey_date"]).size().to_dict()
            else:
                fmap = {}
            sub = df.loc[mask, ["code6", "pit_avail_date", "survey_date"]]
            vals = [int(fmap.get(k, 0)) for k in zip(sub["code6"], sub["pit_avail_date"], sub["survey_date"])]
            df.loc[mask, "fund_org_cnt"] = pd.array(vals, dtype="Int32")
            _atomic_save(df, out)
            print(f"  [survey_fund] {s_d}..{e_d}: updated {int(mask.sum())} events (fund_rows={len(r2)})", flush=True)
    df = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    return {"path": str(out), "rows": len(df), "codes": int(df["code6"].nunique()) if not df.empty else 0, "min": str(df["pit_avail_date"].min()) if not df.empty else "", "max": str(df["pit_avail_date"].max()) if not df.empty else ""}


def sync_broker_reports_pit(start_date: str, end_date: str | None = None) -> dict:
    """Incrementally update sim-portfolio/data/a_broker_reports_5y_pit.parquet (26 exact cols, qtype=0)."""
    out = DATA_DIR.parent / "a_broker_reports_5y_pit.parquet"
    end_d = end_date or pd.Timestamp.now().strftime("%Y-%m-%d")
    rc_map = {"0": "调高", "1": "调低", "2": "首次覆盖", "3": "维持", "4": "无变动", "": "无评级"}
    def _fl(v):
        try:
            return float(v) if v not in (None, "", "-") else float("nan")
        except Exception:
            return float("nan")
    def _get(url: str) -> dict:
        for att in range(4):
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=18, context=CTX) as r:
                    return json.loads(r.read().decode("utf-8", "ignore"))
            except Exception:
                if att == 3:
                    raise
                time.sleep(0.5 * (att + 1))
        return {}
    rows, page = [], 1
    while True:
        url = (
            f"https://reportapi.eastmoney.com/report/list?industryCode=*&pageSize=100&industry=*"
            f"&rating=&ratingChange=&beginTime={start_date}&endTime={end_d}&pageNo={page}"
            f"&fields=&qType=0&orgCode=&code=*&rcode="
        )
        res = _get(url)
        data = res.get("data") or []
        if not data:
            break
        for r in data:
            rc = "" if r.get("ratingChange") is None else str(r.get("ratingChange"))
            ttl = str(r.get("title") or "")
            pdt = str(r.get("publishDate") or "")
            rows.append({
                "publish_date": pdt[:10], "publish_datetime": pdt,
                "code": str(r.get("stockCode") or "").strip()[:6].zfill(6),
                "name": str(r.get("stockName") or ""), "title": ttl,
                "org_name": str(r.get("orgSName") or r.get("orgName") or ""),
                "org_full_name": str(r.get("orgName") or ""), "org_code": str(r.get("orgCode") or ""),
                "rating": str(r.get("emRatingName") or ""), "em_rating_name": str(r.get("emRatingName") or ""),
                "s_rating_name": str(r.get("sRatingName") or ""), "rating_change_code": rc,
                "rating_change_label": rc_map.get(rc, "无评级"),
                "is_first_coverage": bool(rc == "2" or "首次" in ttl),
                "eps_pred_y0": _fl(r.get("predictThisYearEps")), "eps_pred_y1": _fl(r.get("predictNextYearEps")),
                "eps_pred_y2": _fl(r.get("predictNextTwoYearEps")), "pe_pred_y0": _fl(r.get("predictThisYearPe")),
                "pe_pred_y1": _fl(r.get("predictNextYearPe")), "pe_pred_y2": _fl(r.get("predictNextTwoYearPe")),
                "industry_name": str(r.get("indvInduName") or ""), "industry_code": str(r.get("indvInduCode") or ""),
                "author": str(r.get("author") or ""), "indv_is_new": str(r.get("indvIsNew") or ""),
                "info_code": str(r.get("infoCode") or ""), "qtype": 0,
            })
        if len(data) < 100 or page >= int(res.get("TotalPage") or 1):
            break
        page += 1
    new_df = pd.DataFrame(rows)
    if not new_df.empty:
        new_df = new_df[new_df["info_code"].astype(str).str.len() > 0]
        if out.exists():
            old_df = pd.read_parquet(out)
            cols = list(old_df.columns)
            df = pd.concat([old_df, new_df[cols]], ignore_index=True)
        else:
            df = new_df
        df = df.drop_duplicates(subset=["info_code"], keep="last").sort_values(["publish_date", "info_code"]).reset_index(drop=True)
        df["is_first_coverage"] = df["is_first_coverage"].astype(bool)
        df["qtype"] = df["qtype"].astype("int64")
        _atomic_save(df, out)
    else:
        df = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    return {"path": str(out), "fetched": len(rows), "rows": len(df), "min": str(df["publish_date"].min()) if not df.empty else "", "max": str(df["publish_date"].max()) if not df.empty else ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--incremental", action="store_true", help="Refresh trailing --inc-days window for all 5 PIT datasets")
    ap.add_argument("--inc-days", type=int, default=14)
    ap.add_argument("--only", default="all", choices=("all", "survey", "survey_hist", "holder", "block", "hot", "broker"))
    args = ap.parse_args()
    start_dt = (pd.Timestamp.now() - pd.Timedelta(days=args.inc_days)).strftime("%Y-%m-%d") if args.incremental else args.start
    res = {"mode": "incremental" if args.incremental else "full", "start": start_dt}
    if args.only in ("all", "survey"):
        res["inst_survey"] = sync_inst_survey(start_dt)
    if args.only == "survey_hist":
        res["inst_survey_hist"] = sync_inst_survey_hist(start_dt, "2025-12-10")
    if args.only in ("all", "holder"):
        res["holder_num"] = sync_holder_num(start_dt)
    if args.only in ("all", "block"):
        res["block_trade"] = sync_block_trade(start_dt)
    if args.only in ("all", "hot"):
        res["hot_rank"] = sync_hot_rank()
    if args.only in ("all", "broker"):
        res["broker_reports"] = sync_broker_reports_pit(start_dt)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

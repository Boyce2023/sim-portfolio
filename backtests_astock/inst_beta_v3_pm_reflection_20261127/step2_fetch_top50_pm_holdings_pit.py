#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_fetch_top50_pm_holdings_pit.py
Fetch full 2015-2026 quarterly top-10 stock holdings (jjcc) for every fund in:
  1) sim-portfolio/data/top50_pm_roster_by_year_2016_2026.parquet
  2) inst_beta_v3_pm_reflection_20261127/aux_2015_top50_pm_roster.parquet (for 2016 strict-PIT prev_year pool)
Computes PIT availability dates, A-share/HK tagging, and exact QoQ new-entry & heavy-add flags.
Outputs:
  - sim-portfolio/data/top50_pm_holdings_2016_2026_pit.parquet
  - inst_beta_v3_pm_reflection_20261127/aux_2015_pm_holdings_pit.parquet
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
OUT_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127"
CACHE_JJCC = f"{OUT_DIR}/_cache/jjcc"
os.makedirs(CACHE_JJCC, exist_ok=True)

HEADERS_F10 = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://fundf10.eastmoney.com/",
}

_tls = threading.local()


def get_session(reset: bool = False) -> requests.Session:
    s = getattr(_tls, "sess", None)
    if s is None or reset:
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
        s = requests.Session()
        s.trust_env = False
        _tls.sess = s
    return s


def http_get(url: str, retries: int = 6, timeout: int = 20) -> str:
    last_err = None
    for attempt in range(retries):
        sess = get_session(reset=(attempt > 0))
        try:
            r = sess.get(url, headers=HEADERS_F10, timeout=timeout)
            r.raise_for_status()
            r.encoding = "utf-8"
            return r.text
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (1.7 ** attempt) + random.uniform(0.05, 0.25))
    raise RuntimeError(f"GET failed after {retries} retries: {url} | {last_err}")


def fetch_jjcc_raw(code: str, yr: int) -> str:
    p = f"{CACHE_JJCC}/{code}_{yr}.html"
    if os.path.exists(p) and os.path.getsize(p) > 30:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        if "apidata" in txt:
            return txt
    u = f"https://fundf10.eastmoney.com/FundArchivesDatas.aspx?type=jjcc&code={code}&topline=10&year={yr}&month="
    txt = http_get(u)
    if "apidata" in txt:
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt)
    return txt


def parse_arryear(txt: str) -> list[int]:
    m = re.search(r"arryear:\s*\[([^\]]*)\]", txt)
    if not m:
        return []
    out = []
    for tok in m.group(1).split(","):
        tok = tok.strip()
        if tok.isdigit():
            out.append(int(tok))
    return out


def pit_date_for_quarter(yr: int, q: int) -> str:
    if q == 1:
        return f"{yr}-05-01"
    if q == 2:
        return f"{yr}-08-01"
    if q == 3:
        return f"{yr}-11-01"
    if q == 4:
        return f"{yr + 1}-01-25"
    raise ValueError(f"Invalid quarter {q}")


def parse_float(s: str) -> float | None:
    s = s.replace(",", "").replace("%", "").strip()
    if not s or s in ("---", "--", "-"):
        return None
    try:
        return float(s)
    except Exception:
        return None


def classify_stock(raw_code: str, href: str) -> tuple[str, str, bool]:
    raw = raw_code.strip()
    mkt_id = ""
    if href:
        m = re.search(r"unify/r/(\d+)\.([^/?'\"]+)", href)
        if m:
            mkt_id = m.group(1)
            if not raw:
                raw = m.group(2).strip()

    # A-shares: mkt_id 0 (SZ/BJ) or 1 (SH), 6 digits starting with 0,3,6,4,8,92
    if mkt_id in ("0", "1") and len(raw) == 6 and raw.isdigit():
        if raw.startswith(("0", "3", "6", "4", "8", "92")):
            return raw, "A", True
        if raw.startswith(("200", "900")):
            return f"{raw}.B", "B", False
    if mkt_id == "116" or (len(raw) == 5 and raw.isdigit()):
        return f"{raw.zfill(5)}.HK", "HK", False
    if mkt_id in ("105", "106", "107"):
        return f"{raw}.US", "US", False
    if len(raw) == 6 and raw.isdigit() and raw.startswith(("0", "3", "6", "4", "8", "92")):
        return raw, "A", True
    if mkt_id:
        return f"{raw}.{mkt_id}", "OTHER", False
    return raw, "OTHER", False


def parse_jjcc_html(code: str, fund_name_fallback: str, txt: str) -> list[dict]:
    m_c = re.search(r'content:"(.*)",arryear', txt, re.S)
    html = m_c.group(1) if m_c else txt
    if "<tbody>" not in html:
        return []
    soup = BeautifulSoup(html, "lxml")
    rows_out = []
    for box in soup.select("div.box"):
        h4 = box.select_one("h4.t")
        if not h4:
            continue
        h4_txt = h4.get_text(" ", strip=True)
        mq = re.search(r"(\d{4})年(\d)季度", h4_txt)
        if not mq:
            continue
        yr = int(mq.group(1))
        q_num = int(mq.group(2))
        quarter = f"{yr}-Q{q_num}"

        md = re.search(r"截止至：\s*(\d{4}-\d{2}-\d{2})", h4_txt)
        report_date = md.group(1) if md else f"{yr}-{q_num * 3:02d}-{30 if q_num in (2, 3) else 31}"
        pit_avail = pit_date_for_quarter(yr, q_num)

        a_fund = h4.select_one("a")
        fname = a_fund.get_text(strip=True) if a_fund else fund_name_fallback

        ths = [re.sub(r"\s+", "", th.get_text(" ", strip=True)) for th in box.select("thead th")]
        col_idx = {}
        for idx, h in enumerate(ths):
            if "序号" in h:
                col_idx["rank"] = idx
            elif "股票代码" in h:
                col_idx["code"] = idx
            elif "股票名称" in h:
                col_idx["name"] = idx
            elif "占净值" in h:
                col_idx["weight"] = idx
            elif "持股数" in h:
                col_idx["shares"] = idx
            elif "持仓市值" in h:
                col_idx["mv"] = idx
        if "code" not in col_idx or "weight" not in col_idx:
            continue

        for tr in box.select("tbody tr"):
            tds = tr.select("td")
            if len(tds) <= max(col_idx.values()):
                continue
            rk_s = tds[col_idx["rank"]].get_text(strip=True) if "rank" in col_idx else ""
            try:
                rk = int(rk_s)
            except Exception:
                continue
            code_td = tds[col_idx["code"]]
            raw_code = code_td.get_text(strip=True)
            a_stk = code_td.select_one("a")
            href = a_stk.get("href", "") if a_stk else ""
            stk_code, market, is_ashare = classify_stock(raw_code, href)
            if not stk_code:
                continue
            stk_name = tds[col_idx["name"]].get_text(strip=True) if "name" in col_idx else ""
            w_pct = parse_float(tds[col_idx["weight"]].get_text(strip=True))
            sh_wan = parse_float(tds[col_idx["shares"]].get_text(strip=True)) if "shares" in col_idx else None
            mv_wan = parse_float(tds[col_idx["mv"]].get_text(strip=True)) if "mv" in col_idx else None

            rows_out.append(
                {
                    "fund_code": code,
                    "fund_name": fname,
                    "year": yr,
                    "quarter": quarter,
                    "report_date": report_date,
                    "pit_avail_date": pit_avail,
                    "rank_in_fund": rk,
                    "stock_code": stk_code,
                    "raw_stock_code": raw_code,
                    "market": market,
                    "is_ashare": is_ashare,
                    "stock_name": stk_name,
                    "nav_weight_pct": w_pct,
                    "shares_wan": sh_wan,
                    "mv_wan": mv_wan,
                }
            )
    return rows_out


def prev_quarter_str(q_str: str) -> str:
    yr = int(q_str[:4])
    q = int(q_str[-1])
    if q == 1:
        return f"{yr - 1}-Q4"
    return f"{yr}-Q{q - 1}"


def fetch_fund_all_years(code: str, fname: str, est_date: str) -> tuple[list[dict], list[tuple[str, int, str]]]:
    # Probe 2026 (or most recent) to discover arryear
    est_yr = int(est_date[:4]) if est_date else 2015
    probe_yr = 2026
    errs = []
    try:
        txt_probe = fetch_jjcc_raw(code, probe_yr)
        arr_yrs = parse_arryear(txt_probe)
    except Exception as e:
        txt_probe = ""
        arr_yrs = []
        errs.append((code, probe_yr, str(e)))
    if arr_yrs:
        target_yrs = sorted(y for y in arr_yrs if 2015 <= y <= 2026)
    else:
        target_yrs = list(range(max(2015, est_yr), 2027))

    all_rows = []
    if probe_yr in target_yrs and txt_probe:
        all_rows.extend(parse_jjcc_html(code, fname, txt_probe))
    for y in target_yrs:
        if y == probe_yr:
            continue
        try:
            t = fetch_jjcc_raw(code, y)
            all_rows.extend(parse_jjcc_html(code, fname, t))
        except Exception as e:
            errs.append((code, y, str(e)))
    return all_rows, errs


def enrich_qoq_and_dedup(df: pd.DataFrame, roster_yrs_map: dict[str, str]) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.sort_values(["fund_code", "quarter", "nav_weight_pct"], ascending=[True, True, False])
    df = df.drop_duplicates(subset=["fund_code", "quarter", "stock_code"], keep="first").reset_index(drop=True)

    # Filter out 2026-Q4 if any stray future quarter, keep 2015-Q1..2026-Q3
    df = df[(df["year"] >= 2015) & (df["quarter"] <= "2026-Q3")].copy()

    filed_qtrs = set(zip(df["fund_code"], df["quarter"]))
    lookup = {}
    for row in df[["fund_code", "quarter", "stock_code", "nav_weight_pct", "shares_wan"]].itertuples(index=False):
        lookup[(row.fund_code, row.quarter, row.stock_code)] = (row.nav_weight_pct, row.shares_wan)

    has_prev_l = []
    prev_w_l = []
    prev_sh_l = []
    new_l = []
    sh_qoq_l = []
    w_chg_l = []
    heavy_l = []
    new_or_heavy_l = []

    for row in df[["fund_code", "quarter", "stock_code", "nav_weight_pct", "shares_wan"]].itertuples(index=False):
        pq = prev_quarter_str(row.quarter)
        has_prev = (row.fund_code, pq) in filed_qtrs
        has_prev_l.append(has_prev)
        if not has_prev:
            prev_w_l.append(np.nan)
            prev_sh_l.append(np.nan)
            new_l.append(False)
            sh_qoq_l.append(np.nan)
            w_chg_l.append(np.nan)
            heavy_l.append(False)
            new_or_heavy_l.append(False)
            continue

        prev_val = lookup.get((row.fund_code, pq, row.stock_code))
        if prev_val is None:
            prev_w_l.append(0.0)
            prev_sh_l.append(0.0)
            new_l.append(True)
            sh_qoq_l.append(np.nan)
            w_chg = float(row.nav_weight_pct) if pd.notna(row.nav_weight_pct) else np.nan
            w_chg_l.append(w_chg)
            heavy_l.append(False)
            new_or_heavy_l.append(True)
        else:
            pw, psh = prev_val
            prev_w_l.append(pw if pd.notna(pw) else np.nan)
            prev_sh_l.append(psh if pd.notna(psh) else np.nan)
            new_l.append(False)
            sh_qoq = ((row.shares_wan / psh - 1.0) * 100.0) if (pd.notna(row.shares_wan) and pd.notna(psh) and psh > 0) else np.nan
            w_chg = (row.nav_weight_pct - pw) if (pd.notna(row.nav_weight_pct) and pd.notna(pw)) else np.nan
            sh_qoq_l.append(sh_qoq)
            w_chg_l.append(w_chg)
            is_h = bool((pd.notna(sh_qoq) and sh_qoq >= 30.0) or (pd.notna(w_chg) and w_chg >= 1.5))
            heavy_l.append(is_h)
            new_or_heavy_l.append(is_h)

    df["has_prev_q_filing"] = has_prev_l
    df["prev_q_nav_weight_pct"] = prev_w_l
    df["prev_q_shares_wan"] = prev_sh_l
    df["is_new_entry"] = new_l
    df["shares_qoq_pct"] = sh_qoq_l
    df["weight_chg_pp"] = w_chg_l
    df["is_heavy_add"] = heavy_l
    df["is_new_or_heavy_add"] = new_or_heavy_l
    df["roster_years"] = df["fund_code"].map(lambda c: roster_yrs_map.get(c, ""))
    return df


def main():
    t0 = time.time()
    roster = pd.read_parquet(f"{DATA_DIR}/top50_pm_roster_by_year_2016_2026.parquet")
    aux15 = pd.read_parquet(f"{OUT_DIR}/aux_2015_top50_pm_roster.parquet")

    combined = pd.concat([roster, aux15], ignore_index=True)
    fund_meta = (
        combined.sort_values("year")
        .drop_duplicates("fund_code", keep="last")[["fund_code", "fund_name", "est_date"]]
        .to_dict("records")
    )
    roster_yrs_map = (
        roster.groupby("fund_code")["year"].apply(lambda s: ",".join(str(y) for y in sorted(s.unique()))).to_dict()
    )

    codes_2016_2026 = set(roster["fund_code"].unique())
    print(f"[STEP2] Fetching full 2015-2026 jjcc holdings for {len(fund_meta)} unique funds (2016-2026 roster={len(codes_2016_2026)})...", flush=True)

    all_rows = []
    all_errs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_fund_all_years, m["fund_code"], m["fund_name"], m["est_date"]): m for m in fund_meta}
        done = 0
        for fut in as_completed(futs):
            m = futs[fut]
            try:
                res, errs = fut.result()
                all_rows.extend(res)
                all_errs.extend(errs)
            except Exception as e:
                all_errs.append((m["fund_code"], -1, str(e)))
            done += 1
            if done % 50 == 0 or done == len(fund_meta):
                print(f"  fetched {done}/{len(fund_meta)} funds, raw_rows={len(all_rows):,}, errs={len(all_errs)} ({time.time()-t0:.1f}s)", flush=True)

    # Sequential retry pass for any transient failed (code, yr)
    if all_errs:
        print(f"[STEP2] Retrying {len(all_errs)} failed items...", flush=True)
        fname_map = {m["fund_code"]: m["fund_name"] for m in fund_meta}
        rem_errs = []
        for code, yr, msg in all_errs:
            if yr <= 0:
                rem_errs.append((code, yr, msg))
                continue
            try:
                t = fetch_jjcc_raw(code, yr)
                all_rows.extend(parse_jjcc_html(code, fname_map.get(code, ""), t))
            except Exception as e2:
                rem_errs.append((code, yr, str(e2)))
        print(f"  after retry remaining errs={len(rem_errs)}: {rem_errs[:10]}", flush=True)

    df_all = pd.DataFrame(all_rows)
    df_all = enrich_qoq_and_dedup(df_all, roster_yrs_map)

    df_main = df_all[df_all["fund_code"].isin(codes_2016_2026)].copy().reset_index(drop=True)
    df_aux15 = df_all[df_all["fund_code"].isin(set(aux15["fund_code"].unique()))].copy().reset_index(drop=True)

    out_main = f"{DATA_DIR}/top50_pm_holdings_2016_2026_pit.parquet"
    out_aux = f"{OUT_DIR}/aux_2015_pm_holdings_pit.parquet"
    df_main.to_parquet(out_main, index=False, compression="snappy")
    df_aux15.to_parquet(out_aux, index=False, compression="snappy")

    print(
        f"[STEP2 DONE] main={len(df_main):,} rows ({df_main['fund_code'].nunique()} funds, "
        f"{df_main['quarter'].min()}..{df_main['quarter'].max()}), aux15={len(df_aux15):,} rows, "
        f"ashare_pct={df_main['is_ashare'].mean()*100:.1f}%, elapsed={time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()

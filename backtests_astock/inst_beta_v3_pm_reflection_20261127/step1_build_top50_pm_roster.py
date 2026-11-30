#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_top50_pm_roster.py
Pull annual natural-year active equity & equity-tilted hybrid Top 50 funds (2016-2026 + 2015 aux PIT seed)
from Eastmoney rankhandler + fundcode_search + pingzhongdata + zcpz + jjjl.
Zero akshare, zero yfinance. Pure requests.Session (keep-alive) + NO_PROXY='*'.
"""
from __future__ import annotations

import datetime
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
OUT_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127"
CACHE_DIR = f"{OUT_DIR}/_cache"
for sub in ("pz", "zcpz", "jjjl", "jjcc"):
    os.makedirs(f"{CACHE_DIR}/{sub}", exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS_RANK = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://fund.eastmoney.com/data/fundranking.html",
}
HEADERS_F10 = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://fundf10.eastmoney.com/",
}

ALLOWED_TYPES = {"股票型", "混合型-偏股", "混合型-灵活", "混合型-平衡"}
BAD_NAME_RE = re.compile(
    r"(ETF|指数|联接|FOF|LOF|定开债|纯债|货币|偏债|双债|增强债|可转债|转债|"
    r"利率债|信用债|短债|中短债|中债|国债|理财|保本|养老|目标日期|目标风险|"
    r"QDII|纳斯达克|标普|道琼斯|日经|越南|印度|德国|法国|美国|恒生|"
    r"中证|沪深300|创业板指|科创50|同业存单|黄金|白银|商品|REIT|量化对冲|绝对收益|增强)",
    re.I,
)
RANK_END_2026 = "2026-11-27"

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


def http_get(url: str, headers: dict, retries: int = 6, timeout: int = 20) -> str:
    last_err = None
    for attempt in range(retries):
        sess = get_session(reset=(attempt > 0))
        try:
            r = sess.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            r.encoding = "utf-8"
            return r.text
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (1.7 ** attempt) + random.uniform(0.05, 0.25))
    raise RuntimeError(f"GET failed: {url} | {last_err}")


def cached_get(cache_path: str, url: str, headers: dict, validator=None) -> str:
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 30:
        with open(cache_path, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        if validator is None or validator(txt):
            return txt
    txt = http_get(url, headers=headers)
    if validator is None or validator(txt):
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(txt)
    return txt


def base_fund_name(name: str) -> str:
    s = name.strip()
    s = re.sub(r"[（(]后端[）)]", "", s)
    s = re.sub(r"[（(]?[ACEHIYDBacehiydb]类[）)]?$", "", s)
    s = re.sub(r"[（(]?[ACEHIYDBacehiydb]份额[）)]?$", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff\)）])[ACEHIYDB]$", "", s)
    return s.strip()


def share_class_priority(name: str) -> int:
    s = name.strip()
    if s.endswith("A") or s.endswith("A类") or s.endswith("(A类)") or s.endswith("（A类）"):
        return 0
    if not re.search(r"(?<=[\u4e00-\u9fff\)）])[ACEHIYDB]$", s) and not re.search(r"[ACEHIYDB]类[）)]?$", s):
        return 1
    if s.endswith("H") or s.endswith("I"):
        return 2
    return 3


def load_fund_types() -> dict[str, str]:
    p = f"{CACHE_DIR}/fundcode_search.js"
    txt = cached_get(p, "https://fund.eastmoney.com/js/fundcode_search.js", HEADERS_RANK)
    arr = json.loads(txt[txt.find("[") : txt.rfind("]") + 1])
    return {str(x[0]).zfill(6): str(x[3]).strip() for x in arr}


def fetch_rank_year(yr: int, ft: str, ftype_map: dict[str, str]) -> list[dict]:
    sd = f"{yr - 1}-12-31"
    ed = f"{yr}-12-31" if yr < 2026 else RANK_END_2026
    pn = 1500 if ft == "gp" else 4500
    u = (
        f"https://fund.eastmoney.com/data/rankhandler.aspx?op=ph&dt=kf&ft={ft}&rs=&gs=0"
        f"&sc=qjzf&st=desc&sd={sd}&ed={ed}&qdii=&tabSubtype=,,,,,&pi=1&pn={pn}&dx=1"
    )
    txt = http_get(u, HEADERS_RANK, timeout=20)
    m = re.search(r"datas:\[(.*?)\]", txt, re.S)
    out = []
    if not m:
        return out
    for it in re.findall(r'"([^"]+)"', m.group(1)):
        c = it.split(",")
        if len(c) < 19 or not c[18]:
            continue
        code = c[0].strip().zfill(6)
        name = c[1].strip()
        est = c[16].strip()
        try:
            qjzf = float(c[18].strip())
        except Exception:
            continue
        ftype = ftype_map.get(code, "")
        if ftype not in ALLOWED_TYPES:
            continue
        if not est or est > f"{yr - 1}-12-31":
            continue
        if BAD_NAME_RE.search(name):
            continue
        out.append(
            {
                "year": yr,
                "ft_api": ft,
                "fund_code": code,
                "fund_name": name,
                "fund_type": ftype,
                "est_date": est,
                "annual_return_pct": qjzf,
                "rank_end_date": ed,
            }
        )
    return out


def parse_zcpz(code: str) -> dict[int, list[tuple[str, float | None, float | None]]]:
    txt = cached_get(
        f"{CACHE_DIR}/zcpz/{code}.html",
        f"https://fundf10.eastmoney.com/zcpz_{code}.html",
        HEADERS_F10,
        validator=lambda s: "<html" in s.lower() or "table" in s.lower(),
    )
    soup = BeautifulSoup(txt, "lxml")
    out: dict[int, list[tuple[str, float | None, float | None]]] = {}
    for tr in soup.select("table.tzxq tbody tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.select("td")]
        if len(tds) < 5:
            continue
        rdate = tds[0].strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", rdate):
            continue
        yr = int(rdate[:4])
        eq_s = tds[1].replace("%", "").strip()
        aum_s = tds[4].replace(",", "").strip()
        try:
            eq_v = float(eq_s) if eq_s and eq_s != "---" else None
        except Exception:
            eq_v = None
        try:
            aum_v = float(aum_s) if aum_s and aum_s != "---" else None
        except Exception:
            aum_v = None
        out.setdefault(yr, []).append((rdate, eq_v, aum_v))
    return out


def parse_pz_nw(code: str) -> tuple[dict[int, tuple[float, str]], set[str]]:
    txt = cached_get(
        f"{CACHE_DIR}/pz/{code}.js",
        f"https://fund.eastmoney.com/pingzhongdata/{code}.js",
        HEADERS_F10,
        validator=lambda s: "Data_netWorthTrend" in s,
    )
    nw_m = re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", txt, re.S)
    nw_by_yr: dict[int, tuple[float, str]] = {}
    big_dates: set[str] = set()
    if nw_m:
        try:
            nw = json.loads(nw_m.group(1))
            for d in nw:
                ts = d.get("x")
                ret = d.get("equityReturn")
                if ts is None or ret is None:
                    continue
                dt = datetime.datetime.fromtimestamp(ts / 1000.0).strftime("%Y-%m-%d")
                yr = int(dt[:4])
                r_val = float(ret)
                if r_val >= 12.0:
                    big_dates.add(dt)
                cur = nw_by_yr.get(yr)
                if cur is None or r_val > cur[0]:
                    nw_by_yr[yr] = (r_val, dt)
        except Exception:
            pass
    return nw_by_yr, big_dates


def parse_jjjl(code: str) -> list[tuple[str, str, str]]:
    txt = cached_get(
        f"{CACHE_DIR}/jjjl/{code}.html",
        f"https://fundf10.eastmoney.com/jjjl_{code}.html",
        HEADERS_F10,
        validator=lambda s: "table" in s.lower(),
    )
    soup = BeautifulSoup(txt, "lxml")
    tenures = []
    for tbl in soup.select("table"):
        ths = [th.get_text(" ", strip=True) for th in tbl.select("thead th")]
        if "起始期" in ths and "基金经理" in ths:
            for tr in tbl.select("tbody tr"):
                tds = [td.get_text(" ", strip=True) for td in tr.select("td")]
                if len(tds) >= 3:
                    s_dt = tds[0].strip()
                    e_dt = "2099-12-31" if "至今" in tds[1] else tds[1].strip()
                    mgr = tds[2].strip()
                    tenures.append((s_dt, e_dt, mgr))
            break
    return tenures


def check_jjcc_has_holdings(code: str, yr: int) -> bool:
    txt = cached_get(
        f"{CACHE_DIR}/jjcc/{code}_{yr}.html",
        f"https://fundf10.eastmoney.com/FundArchivesDatas.aspx?type=jjcc&code={code}&topline=10&year={yr}&month=",
        HEADERS_F10,
        validator=lambda s: "apidata" in s,
    )
    return "<tbody>" in txt and "<tr>" in txt


def managers_for_year(tenures: list[tuple[str, str, str]], yr: int) -> tuple[str, str]:
    y_start = f"{yr}-01-01"
    y_end = f"{yr}-12-31"
    in_yr = []
    cur = []
    for s_dt, e_dt, mgr in tenures:
        if e_dt == "2099-12-31":
            cur.append(mgr)
        if s_dt <= y_end and e_dt >= y_start:
            in_yr.append(mgr)
    mgr_yr = " / ".join(dict.fromkeys(in_yr)) if in_yr else ""
    mgr_cur = " / ".join(dict.fromkeys(cur)) if cur else (tenures[0][2] if tenures else "")
    return mgr_yr, mgr_cur


def is_spike_rejected(
    max_ret: float | None,
    max_dt: str | None,
    aum_yi: float | None,
    surge_date_counts: Counter,
) -> tuple[bool, str]:
    if max_ret is None or max_dt is None:
        return True, "no_nav_in_year"
    if max_dt < "2020-08-24":
        if max_ret > 11.5:
            return True, f"pre2020_spike_{max_ret:.2f}%_{max_dt}"
    else:
        if max_ret > 21.0:
            return True, f"extreme_spike_{max_ret:.2f}%_{max_dt}"
        if max_ret > 15.0:
            n_co = surge_date_counts.get(max_dt, 0)
            if n_co < 3 or (aum_yi is not None and aum_yi < 0.5):
                return True, f"isolated_or_mini_spike_{max_ret:.2f}%_{max_dt}_co{n_co}_aum{aum_yi}"
    return False, "ok"


def main():
    t0 = time.time()
    print("[STEP1] Loading fundcode_search.js...", flush=True)
    ftype_map = load_fund_types()
    years = list(range(2015, 2027))

    raw_by_yr: dict[int, list[dict]] = {yr: [] for yr in years}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_rank_year, yr, ft, ftype_map): (yr, ft) for yr in years for ft in ("gp", "hh")}
        for fut in as_completed(futs):
            yr, ft = futs[fut]
            raw_by_yr[yr].extend(fut.result())

    cands_by_yr: dict[int, list[dict]] = {}
    for yr in years:
        seen: dict[str, dict] = {}
        for r in sorted(raw_by_yr[yr], key=lambda x: (-x["annual_return_pct"], share_class_priority(x["fund_name"]))):
            bn = base_fund_name(r["fund_name"])
            if bn not in seen:
                seen[bn] = r
            elif share_class_priority(r["fund_name"]) < share_class_priority(seen[bn]["fund_name"]):
                seen[bn] = r
        dedup = sorted(seen.values(), key=lambda x: -x["annual_return_pct"])
        cands_by_yr[yr] = dedup[:650]

    zcpz_cache: dict[str, dict] = {}
    pz_cache: dict[str, dict] = {}
    big_dates_map: dict[str, set[str]] = {}
    jjcc_cache: dict[tuple[str, int], bool] = {}

    roster_rows = []
    aux_2015_rows = []
    audit_log = {}

    for yr in years:
        cands = cands_by_yr[yr]
        accepted = []
        rejected = []
        idx = 0
        batch_sz = 85

        while len(accepted) < 50 and idx < len(cands):
            batch = cands[idx : idx + batch_sz]
            idx += batch_sz
            batch_sz = 60

            need_zc = [c["fund_code"] for c in batch if c["fund_code"] not in zcpz_cache]
            if need_zc:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {ex.submit(parse_zcpz, code): code for code in set(need_zc)}
                    for fut in as_completed(futs):
                        code = futs[fut]
                        zcpz_cache[code] = fut.result()

            pass_zc = []
            for cand in batch:
                code = cand["fund_code"]
                zc_list = zcpz_cache.get(code, {}).get(yr, [])
                eq_vals = [x[1] for x in zc_list if x[1] is not None]
                aum_vals = [x[2] for x in zc_list if x[2] is not None]
                if len(eq_vals) < 2:
                    rejected.append({"code": code, "name": cand["fund_name"], "ret": cand["annual_return_pct"], "reason": f"few_eq_qtrs_{len(eq_vals)}"})
                    continue
                avg_eq = sum(eq_vals) / len(eq_vals)
                if avg_eq < 55.0:
                    rejected.append({"code": code, "name": cand["fund_name"], "ret": cand["annual_return_pct"], "reason": f"low_eq_ratio_{avg_eq:.1f}%"})
                    continue
                pass_zc.append((cand, avg_eq, aum_vals[0] if aum_vals else None))

            need_pz = [c["fund_code"] for c, _, _ in pass_zc if c["fund_code"] not in pz_cache]
            need_jc = [(c["fund_code"], yr) for c, _, _ in pass_zc if (c["fund_code"], yr) not in jjcc_cache]
            if need_pz or need_jc:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    f_pz = {ex.submit(parse_pz_nw, code): code for code in set(need_pz)}
                    f_jc = {ex.submit(check_jjcc_has_holdings, code, yr): (code, yr) for code, yr in set(need_jc)}
                    for fut in as_completed(f_pz):
                        code = f_pz[fut]
                        nw_map, b_dts = fut.result()
                        pz_cache[code] = nw_map
                        big_dates_map[code] = b_dts
                    for fut in as_completed(f_jc):
                        k = f_jc[fut]
                        jjcc_cache[k] = fut.result()

            # Build market-wide surge-date count from all pz-inspected active equity funds in batch
            surge_date_counts: Counter = Counter()
            for c, _, _ in pass_zc:
                for dt in big_dates_map.get(c["fund_code"], set()):
                    if dt.startswith(f"{yr}-"):
                        surge_date_counts[dt] += 1

            for cand, avg_eq, aum_yi in pass_zc:
                code = cand["fund_code"]
                nw = pz_cache.get(code, {}).get(yr)
                max_ret, max_dt = nw if nw else (None, None)
                rej_spike, spike_reason = is_spike_rejected(max_ret, max_dt, aum_yi, surge_date_counts)
                if rej_spike:
                    rejected.append({"code": code, "name": cand["fund_name"], "ret": cand["annual_return_pct"], "reason": spike_reason})
                    continue
                if not jjcc_cache.get((code, yr), False):
                    rejected.append({"code": code, "name": cand["fund_name"], "ret": cand["annual_return_pct"], "reason": "empty_jjcc"})
                    continue

                row = dict(cand)
                row["rank"] = len(accepted) + 1
                row["avg_stock_pct"] = round(avg_eq, 2)
                row["latest_aum_yi"] = round(aum_yi, 2) if aum_yi is not None else None
                row["max_daily_ret_yr_pct"] = round(float(max_ret), 4)
                row["max_daily_ret_date"] = max_dt
                accepted.append(row)
                if len(accepted) >= 50:
                    break

        if len(accepted) < 50:
            raise RuntimeError(f"Year {yr} only found {len(accepted)} valid funds (<50)!")

        if yr == 2015:
            aux_2015_rows.extend(accepted)
        else:
            roster_rows.extend(accepted)
        audit_log[str(yr)] = {
            "accepted_count": len(accepted),
            "scanned_cands": idx,
            "rank50_ret": round(accepted[-1]["annual_return_pct"], 2),
            "rejected_top15": rejected[:15],
        }
        print(
            f"  [YEAR {yr}] Top1={accepted[0]['fund_name']}({accepted[0]['annual_return_pct']:.1f}%) "
            f"| Top50_cut={accepted[-1]['annual_return_pct']:.1f}% | scanned={idx}, rej={len(rejected)} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    win_codes = sorted({r["fund_code"] for r in roster_rows + aux_2015_rows})
    print(f"[STEP1] Fetching jjjl manager history for {len(win_codes)} winning funds...", flush=True)
    tenures_map: dict[str, list] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(parse_jjjl, code): code for code in win_codes}
        for fut in as_completed(futs):
            code = futs[fut]
            tenures_map[code] = fut.result()

    for r in roster_rows + aux_2015_rows:
        mgr_yr, mgr_cur = managers_for_year(tenures_map.get(r["fund_code"], []), r["year"])
        r["manager_in_year"] = mgr_yr
        r["manager_current"] = mgr_cur

    for yr in years:
        sub = [r for r in (aux_2015_rows if yr == 2015 else roster_rows) if r["year"] == yr]
        audit_log[str(yr)]["top5"] = [
            (x["fund_code"], x["fund_name"], round(x["annual_return_pct"], 2), x["avg_stock_pct"], x["manager_in_year"])
            for x in sub[:5]
        ]

    df_roster = pd.DataFrame(roster_rows)
    df_aux = pd.DataFrame(aux_2015_rows)

    out_roster = f"{DATA_DIR}/top50_pm_roster_by_year_2016_2026.parquet"
    out_aux = f"{OUT_DIR}/aux_2015_top50_pm_roster.parquet"
    df_roster.to_parquet(out_roster, index=False, compression="snappy")
    df_aux.to_parquet(out_aux, index=False, compression="snappy")

    with open(f"{OUT_DIR}/step1_roster_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_log, f, ensure_ascii=False, indent=2)

    print(f"[STEP1 DONE] saved {out_roster}: {len(df_roster)} rows, {df_roster['fund_code'].nunique()} unique funds, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

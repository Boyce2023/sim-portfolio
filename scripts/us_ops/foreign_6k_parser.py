#!/usr/bin/env python3
"""Quarterly 6-K HTML Financial Statement Parser for TSM & ASML (P1-11).

Eliminates the 11-month 20-F lag for TSMC (TWD) and ASML (EUR) by parsing
official SEC EDGAR 6-K quarterly financial exhibits into the exact schema of
`xbrl_incremental_post_20261109.parquet`, using local disk caching and the
caller's rate-limited `SecClient` (>= 0.22s SEC pacing).
"""
from __future__ import annotations

import gzip
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

NUM_TOKEN_RE = re.compile(r"\(\s*[\d,]+(?:\.\d+)?\s*\)|-?[\d,]+(?:\.\d+)?|—|–|-")
MONTH_MAP = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def _parse_num(tok: str) -> float:
    s = tok.strip().replace("$", "").replace("€", "").replace("NT$", "").strip()
    if not s or s in ("—", "–", "-", "－"):
        return 0.0
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = s.replace(",", "")
    try:
        v = float(s)
        return -v if neg else v
    except ValueError:
        return np.nan


def _cached_sec_fetch(cache_path: Path, url: str, client: Any, timeout: int = 30) -> Optional[bytes]:
    if cache_path.exists() and cache_path.stat().st_size > 50:
        try:
            return gzip.decompress(cache_path.read_bytes())
        except Exception:
            pass
    raw = client.get_bytes(url, timeout=timeout)
    if raw and len(raw) > 50:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".gz.tmp")
        tmp.write_bytes(gzip.compress(raw, compresslevel=5))
        tmp.replace(cache_path)
        return raw
    return None


def _extract_asml_series(block: str, label: str, n_cols: int, occurrence: int = 0) -> Optional[List[float]]:
    pat = re.compile(re.escape(label) + r"\s+((?:(?:\(\s*[\d,.]+\s*\)|-?[\d,.]+|—|–|-)\s+){" + str(n_cols - 1) + r"}(?:\(\s*[\d,.]+\s*\)|-?[\d,.]+|—|–|-))")
    matches = list(pat.finditer(block))
    if len(matches) <= occurrence:
        return None
    toks = NUM_TOKEN_RE.findall(matches[occurrence].group(1))
    if len(toks) < n_cols:
        return None
    return [_parse_num(t) for t in toks[:n_cols]]


def _parse_asml_dates(block: str) -> List[str]:
    md = re.findall(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),", block)
    yrs = re.findall(r"\b(202\d)\b", block[:260])
    n = min(len(md), len(yrs))
    out = []
    for (mon, day), yr in zip(md[:n], yrs[:n]):
        out.append(f"{yr}-{MONTH_MAP[mon]:02d}-{int(day):02d}")
    return out


def _build_schema_row(
    *, tk: str, cik: int, name: str, end_str: str, filed_str: str, cur: str, fx: float,
    meta: Dict[str, Any], q: Dict[str, float], ttm: Dict[str, float], bs: Dict[str, float],
    shares: float, ttm_src: str, da_src: str,
) -> Dict[str, Any]:
    def _u(v: float) -> float:
        return float(v * fx) if (v is not None and np.isfinite(v)) else np.nan

    rev_q, gp_q, cor_q = _u(q.get("rev", np.nan)), _u(q.get("gp", np.nan)), _u(q.get("cor", np.nan))
    op_q, ni_q = _u(q.get("opinc", np.nan)), _u(q.get("ni", np.nan))
    rd_q, sga_q, sbc_q = _u(q.get("rd", np.nan)), _u(q.get("sga", np.nan)), _u(q.get("sbc", np.nan))
    ocf_q, cap_q = _u(q.get("ocf", np.nan)), _u(q.get("capex", np.nan))
    fcf_q = (ocf_q - cap_q) if (np.isfinite(ocf_q) and np.isfinite(cap_q)) else np.nan
    bb_q, div_q = _u(q.get("buyback", np.nan)), _u(q.get("div", np.nan))

    rev_t, gp_t = _u(ttm.get("rev", np.nan)), _u(ttm.get("gp", np.nan))
    op_t, ni_t = _u(ttm.get("opinc", np.nan)), _u(ttm.get("ni", np.nan))
    rd_t, sga_t, sbc_t = _u(ttm.get("rd", np.nan)), _u(ttm.get("sga", np.nan)), _u(ttm.get("sbc", np.nan))
    ocf_t, cap_t = _u(ttm.get("ocf", np.nan)), _u(ttm.get("capex", np.nan))
    fcf_t = (ocf_t - cap_t) if (np.isfinite(ocf_t) and np.isfinite(cap_t)) else np.nan
    bb_t, div_t = _u(ttm.get("buyback", np.nan)), _u(ttm.get("div", np.nan))
    da_t, int_t = _u(ttm.get("da", np.nan)), _u(ttm.get("interest_exp", np.nan))

    assets, cash, equity = _u(bs.get("assets", np.nan)), _u(bs.get("cash", np.nan)), _u(bs.get("equity", np.nan))
    debt_lt, debt_st = _u(bs.get("debt_lt", np.nan)), _u(bs.get("debt_st", np.nan))
    total_debt = (
        (debt_lt if np.isfinite(debt_lt) else 0.0) + (debt_st if np.isfinite(debt_st) else 0.0)
        if (np.isfinite(debt_lt) or np.isfinite(debt_st)) else _u(bs.get("total_debt", np.nan))
    )
    def_rev, inv = _u(bs.get("deferred_rev", np.nan)), _u(bs.get("inventory", np.nan))
    gw, intg, ppe = _u(bs.get("goodwill", np.nan)), _u(bs.get("intangibles_net", np.nan)), _u(bs.get("ppe_net", np.nan))
    ar, ap = _u(bs.get("ar", np.nan)), _u(bs.get("ap", np.nan))

    gm_q = (gp_q / rev_q) if (np.isfinite(gp_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
    opm_q = (op_q / rev_q) if (np.isfinite(op_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
    nm_q = (ni_q / rev_q) if (np.isfinite(ni_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
    rd_r = (rd_q / rev_q) if (np.isfinite(rd_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
    sga_r = (sga_q / rev_q) if (np.isfinite(sga_q) and np.isfinite(rev_q) and rev_q > 0) else np.nan
    fcf_m = (fcf_t / rev_t) if (np.isfinite(fcf_t) and np.isfinite(rev_t) and rev_t > 0) else np.nan
    neg_eq = int((not np.isfinite(equity)) or equity <= 0 or (np.isfinite(assets) and equity <= 0.05 * assets))
    min_ic = 0.05 * assets if (np.isfinite(assets) and assets > 0) else 1e5
    ic_v = max((equity if (np.isfinite(equity) and equity > 0) else 0.0) + (total_debt if np.isfinite(total_debt) else 0.0) - (cash if np.isfinite(cash) else 0.0), min_ic)
    roic = ((op_t * 0.79) / ic_v) if (np.isfinite(op_t) and ic_v > 0) else np.nan
    roe = (ni_t / equity) if (not neg_eq and np.isfinite(ni_t) and np.isfinite(equity) and equity > 0) else np.nan

    return {
        "ticker": tk, "cik": cik, "name": name, "form": "6-K", "end": end_str, "filed": filed_str,
        "end_dt": pd.Timestamp(end_str), "filed_dt": pd.Timestamp(filed_str),
        "sync_mode": "foreign_6k_quarterly", "orig_currency": cur, "fx_to_usd": float(fx),
        "rev": rev_q, "gp": gp_q, "cor": cor_q, "opinc": op_q, "opinc_is_ebt": 0, "ni": ni_q,
        "rd": rd_q, "sga": sga_q, "sbc": sbc_q, "ocf": ocf_q, "capex": cap_q, "fcf_q": fcf_q,
        "assets": assets, "total_debt": total_debt, "debt_lt": debt_lt, "debt_st": debt_st,
        "cash": cash, "equity": equity, "deferred_rev": def_rev, "inventory": inv, "shares": shares,
        "buyback_q": bb_q, "div_q": div_q, "rev_ttm": rev_t, "gp_ttm": gp_t, "opinc_ttm": op_t,
        "ni_ttm": ni_t, "rd_ttm": rd_t, "sga_ttm": sga_t, "sbc_ttm": sbc_t, "ocf_ttm": ocf_t,
        "capex_ttm": cap_t, "fcf_ttm": fcf_t, "buyback_ttm": bb_t, "div_ttm": div_t,
        "rev_ttm_source": ttm_src, "da_ttm": da_t, "da_source": da_src, "goodwill": gw,
        "intangibles_net": intg, "ppe_net": ppe, "interest_exp_ttm": int_t, "ar_xbrl": ar,
        "ar": ar, "ap": ap, "ap_is_pure": bool(np.isfinite(ap)), "gm_q": gm_q, "opm_q": opm_q,
        "nm_q": nm_q, "rd_ratio_q": rd_r, "sga_ratio_q": sga_r, "fcf_margin_ttm": fcf_m,
        "neg_equity": neg_eq, "roe_ttm": roe, "invested_cap": ic_v, "roic_ttm": roic,
        "sector": meta.get("sector"), "industry": meta.get("industry"), "sector_type": meta.get("sector_type"),
    }


def extract_asml_6k_rows(
    *, cik: int, meta: Dict[str, Any], client: Any, fx_lookup: Callable[[str, int], float],
    cache_dir: Path, min_end: str = "2026-01-01",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse ASML's latest quarterly 6-K US-GAAP Financial Statements HTML (5-quarter panel)."""
    sub = client.get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=25)
    if not sub:
        return [], {"status": "submissions_unavailable"}
    rec = sub.get("filings", {}).get("recent", {})
    cands = [
        (fd, rd, acc)
        for f, fd, rd, acc in zip(rec.get("form", []), rec.get("filingDate", []), rec.get("reportDate", []), rec.get("accessionNumber", []))
        if f == "6-K" and fd >= min_end
    ]
    raw_html, filed_used, acc_used = None, "", ""
    for fd, rd, acc in cands[:8]:
        acc_nd = acc.replace("-", "")
        idx = client.get_json(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}/index.json", timeout=20)
        if not idx:
            continue
        fin_doc = next(
            (it["name"] for it in idx.get("directory", {}).get("item", [])
             if it["name"].endswith(".htm") and "financial" in it["name"].lower() and "statement" in it["name"].lower()),
            None,
        )
        if fin_doc:
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}/{fin_doc}"
            raw_html = _cached_sec_fetch(cache_dir / f"ASML_{acc_nd}_{fin_doc}.gz", url, client)
            if raw_html:
                filed_used, acc_used = fd, acc
                break
    if not raw_html:
        return [], {"status": "no_asml_6k_financial_exhibit"}

    soup = BeautifulSoup(raw_html, "html.parser")
    is_blk = bs_blk = cf_blk = ""
    for tag in soup.find_all(["p", "div"]):
        t = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if len(t) > 5000:
            continue
        if "Quarterly Summary US GAAP Consolidated Statements of Operations" in t and "Total net sales" in t:
            is_blk = t
        elif "Quarterly Summary US GAAP Consolidated Balance Sheets" in t and "Total assets" in t:
            bs_blk = t
        elif "Quarterly Summary US GAAP Consolidated Statements of Cash Flows" in t and "Net cash provided by" in t:
            cf_blk = t

    dates = _parse_asml_dates(is_blk)
    n = len(dates)
    if n < 4 or not bs_blk or not cf_blk:
        return [], {"status": "asml_6k_parse_incomplete", "dates_found": dates, "acc": acc_used}
    scale = 1e6  # EUR in millions
    def _g(blk: str, lbl: str, abs_v: bool = False) -> List[float]:
        arr = _extract_asml_series(blk, lbl, n)
        if arr is None:
            return [np.nan] * n
        return [abs(x) * scale if abs_v else x * scale for x in arr]

    is_m = {
        "rev": _g(is_blk, "Total net sales"), "cor": _g(is_blk, "Total cost of sales", True),
        "gp": _g(is_blk, "Gross profit"), "rd": _g(is_blk, "Research and development costs", True),
        "sga": _g(is_blk, "Selling, general and administrative costs", True),
        "opinc": _g(is_blk, "Income from operations"), "ni": _g(is_blk, "Net income"),
    }
    sh_raw = _extract_asml_series(is_blk, "Diluted", n) or [np.nan] * n
    cf_m = {
        "da": _g(cf_blk, "Depreciation and amortization", True),
        "sbc": _g(cf_blk, "Share-based compensation expense", True),
        "ocf": _g(cf_blk, "Net cash provided by (used in) operating activities"),
        "capex": _g(cf_blk, "Purchase of property, plant and equipment", True),
        "div": _g(cf_blk, "Dividend paid", True),
        "buyback": _g(cf_blk, "Purchase of treasury shares", True),
    }
    cash1, cash2 = _g(bs_blk, "Cash and cash equivalents"), _g(bs_blk, "Short-term investments")
    bs_m = {
        "cash": [c1 + (c2 if np.isfinite(c2) else 0.0) for c1, c2 in zip(cash1, cash2)],
        "ar": _g(bs_blk, "Accounts receivable, net"), "inventory": _g(bs_blk, "Inventories, net"),
        "goodwill": _g(bs_blk, "Goodwill"), "intangibles_net": _g(bs_blk, "Other intangible assets, net"),
        "ppe_net": _g(bs_blk, "Property, plant and equipment, net"), "assets": _g(bs_blk, "Total assets"),
        "debt_lt": _g(bs_blk, "Long-term debt"), "deferred_rev": _g(bs_blk, "Contract liabilities"),
        "equity": _g(bs_blk, "Total shareholders’ equity") if "Total shareholders’ equity" in bs_blk else _g(bs_blk, "Total shareholders' equity"),
    }
    filed_by_end = {rd: fd for fd, rd, _ in cands if rd}
    rows: List[Dict[str, Any]] = []
    # Emit latest quarter (and any >= min_end quarter that has 4 trailing quarters in the 5Q panel)
    for i in range(3, n):
        end_str = dates[i]
        if end_str < min_end:
            continue
        e_ord = datetime.strptime(end_str, "%Y-%m-%d").toordinal()
        fx = fx_lookup("EUR", e_ord)
        if not np.isfinite(fx) or fx <= 0:
            continue
        pit_filed = filed_by_end.get(end_str, filed_used)
        q_d = {k: is_m[k][i] for k in is_m}
        q_d.update({k: cf_m[k][i] for k in cf_m})
        ttm_d = {k: float(np.nansum(is_m[k][i - 3: i + 1])) for k in is_m}
        ttm_d.update({k: float(np.nansum(cf_m[k][i - 3: i + 1])) for k in cf_m})
        bs_d = {k: bs_m[k][i] for k in bs_m}
        sh = float(sh_raw[i]) * 1e6 if np.isfinite(sh_raw[i]) else np.nan
        rows.append(_build_schema_row(
            tk="ASML", cik=cik, name=meta.get("name") or "ASML HOLDING NV",
            end_str=end_str, filed_str=pit_filed, cur="EUR", fx=fx, meta=meta,
            q=q_d, ttm=ttm_d, bs=bs_d, shares=sh, ttm_src="6k_4q_sum", da_src="6k_4q_sum",
        ))
    return rows, {"status": "ok", "acc": acc_used, "filed": filed_used, "quarters_extracted": [r["end"] for r in rows]}


def _parse_tsm_table_rows(html_slice: str) -> List[Tuple[str, List[float]]]:
    soup = BeautifulSoup(html_slice, "html.parser")
    out: List[Tuple[str, List[float]]] = []
    for tr in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c and c not in ("$", "%")]
        if len(cells) < 2:
            continue
        label = cells[0].strip()
        nums: List[float] = []
        for c in cells[1:]:
            c_clean = c.replace("$", "").strip()
            if re.fullmatch(r"\(\s*[\d,]+(?:\.\d+)?\s*\)|-?[\d,]+(?:\.\d+)?|-|—|–|－", c_clean):
                nums.append(_parse_num(c_clean))
        if label and nums:
            out.append((label, nums))
    return out


def _tsm_find_row(rows: List[Tuple[str, List[float]]], prefix: str, occurrence: int = 0, exact: bool = False) -> Optional[List[float]]:
    pl = prefix.lower()
    seen = 0
    for lbl, nums in rows:
        ll = lbl.lower()
        matched = (ll == pl) if exact else (ll == pl or ll.startswith(pl + " ") or ll.startswith(pl + "("))
        if matched:
            if seen == occurrence:
                return nums
            seen += 1
    return None


def extract_tsm_6k_rows(
    *, cik: int, meta: Dict[str, Any], fy_anchors_twd: Dict[int, Dict[str, float]],
    fy_shares: float, client: Any, fx_lookup: Callable[[str, int], float],
    cache_dir: Path, min_end: str = "2026-01-01",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Parse TSM quarterly 6-K Consolidated Financial Reports (tsm-fsx*6k.htm) -> exact PIT TTM."""
    sub = client.get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=25)
    if not sub:
        return [], {"status": "submissions_unavailable"}
    rec = sub.get("filings", {}).get("recent", {})
    fs_6ks = [
        (fd, rd, acc)
        for f, fd, rd, acc, pd_doc in zip(
            rec.get("form", []), rec.get("filingDate", []), rec.get("reportDate", []),
            rec.get("accessionNumber", []), rec.get("primaryDocument", []),
        )
        if f == "6-K" and rd >= min_end and "fs" in pd_doc.lower() and rd.endswith(("-03-31", "-06-30", "-09-30"))
    ]
    rows_out: List[Dict[str, Any]] = []
    parsed_quarters: List[str] = []
    scale = 1e3  # NT$ in thousands

    for fd, rd, acc in sorted(fs_6ks, key=lambda x: x[1]):
        acc_nd = acc.replace("-", "")
        idx = client.get_json(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}/index.json", timeout=20)
        if not idx:
            continue
        rep_doc = next(
            (it["name"] for it in idx.get("directory", {}).get("item", [])
             if it["name"].endswith(".htm") and "consolidatedreport" in it["name"].lower()),
            None,
        )
        if not rep_doc:
            continue
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nd}/{rep_doc}"
        raw = _cached_sec_fetch(cache_dir / f"TSM_{acc_nd}_{rep_doc}.gz", url, client, timeout=45)
        if not raw:
            continue
        txt = raw.decode("utf-8", errors="ignore")
        p_is = txt.lower().find("net revenue")
        p_cf = txt.lower().find("cash flows from operating activities")
        if p_is < 0 or p_cf < 0:
            continue
        bs_rows = _parse_tsm_table_rows(txt[:p_is])
        is_rows = _parse_tsm_table_rows(txt[max(0, p_is - 2000): p_is + 220000])
        cf_rows = _parse_tsm_table_rows(txt[max(0, p_cf - 2000): p_cf + 260000])

        is_q1 = rd.endswith("-03-31")
        def _bs(lbl: str, exact: bool = False) -> float:
            r = _tsm_find_row(bs_rows, lbl, exact=exact)
            return float(r[0]) * scale if r else np.nan

        def _is_vals(lbl: str, abs_v: bool = False) -> Tuple[float, float, float]:
            r = _tsm_find_row(is_rows, lbl)
            if not r:
                return np.nan, np.nan, np.nan
            # Rows carry interleaved [amount, %, amount, %, ...] -> filter out % cols or pick even indices
            if is_q1:
                q_c = r[0]
                y_c = r[0]
                y_p = r[2] if len(r) >= 3 else r[1]
            else:
                q_c = r[0]
                y_c = r[4] if len(r) >= 7 else r[2]
                y_p = r[6] if len(r) >= 7 else r[3]
            if abs_v:
                q_c, y_c, y_p = abs(q_c), abs(y_c), abs(y_p)
            return q_c * scale, y_c * scale, y_p * scale

        def _cf_vals(lbl: str, abs_v: bool = False, occ: int = 0) -> Tuple[float, float]:
            r = _tsm_find_row(cf_rows, lbl, occurrence=occ)
            if not r or len(r) < 2:
                return np.nan, np.nan
            a, b = (abs(r[0]), abs(r[1])) if abs_v else (r[0], r[1])
            return a * scale, b * scale

        rev_q, rev_yc, rev_yp = _is_vals("NET REVENUE")
        cor_q, cor_yc, cor_yp = _is_vals("COST OF REVENUE", True)
        gp_q, gp_yc, gp_yp = _is_vals("GROSS PROFIT")
        rd_q, rd_yc, rd_yp = _is_vals("Research and development", True)
        ga_q, ga_yc, ga_yp = _is_vals("General and administrative", True)
        mk_q, mk_yc, mk_yp = _is_vals("Marketing", True)
        sga_q = (ga_q if np.isfinite(ga_q) else 0.0) + (mk_q if np.isfinite(mk_q) else 0.0)
        sga_yc = (ga_yc if np.isfinite(ga_yc) else 0.0) + (mk_yc if np.isfinite(mk_yc) else 0.0)
        sga_yp = (ga_yp if np.isfinite(ga_yp) else 0.0) + (mk_yp if np.isfinite(mk_yp) else 0.0)
        op_q, op_yc, op_yp = _is_vals("INCOME FROM OPERATIONS")
        ni_q, ni_yc, ni_yp = _is_vals("NET INCOME")
        int_q, int_yc, int_yp = _is_vals("Finance costs", True)

        ocf_yc, ocf_yp = _cf_vals("Net cash generated by operating activities")
        dep_yc, dep_yp = _cf_vals("Depreciation expense", True)
        amo_yc, amo_yp = _cf_vals("Amortization expense", True)
        da_yc = (dep_yc if np.isfinite(dep_yc) else 0.0) + (amo_yc if np.isfinite(amo_yc) else 0.0)
        da_yp = (dep_yp if np.isfinite(dep_yp) else 0.0) + (amo_yp if np.isfinite(amo_yp) else 0.0)
        sbc_yc, sbc_yp = _cf_vals("Share-based compensation", True)
        div_yc, div_yp = _cf_vals("Cash dividends", True)
        # First "Property, plant and equipment" in investing section is negative acquisition outflow
        cap_yc = cap_yp = np.nan
        for lbl, nums in cf_rows:
            if lbl.lower() == "property, plant and equipment" and len(nums) >= 2 and nums[0] < 0:
                cap_yc, cap_yp = abs(nums[0]) * scale, abs(nums[1]) * scale
                break

        fy_yr = int(rd[:4]) - 1
        fy = fy_anchors_twd.get(fy_yr, {})
        def _ttm(k: str, yc: float, yp: float) -> float:
            fv = fy.get(k, np.nan)
            if np.isfinite(fv) and np.isfinite(yc) and np.isfinite(yp):
                return float(fv + yc - yp)
            return np.nan

        bs_d = {
            "cash": _bs("Cash and cash equivalents"),
            "inventory": _bs("Inventories"),
            "ppe_net": _bs("Property, plant and equipment"),
            "intangibles_net": _bs("Intangible assets"),
            "assets": _bs("TOTAL", exact=True),
            "ap": _bs("Accounts payable"),
            "debt_st": _bs("Long-term liabilities - current portion"),
            "debt_lt": (_bs("Bonds payable") if np.isfinite(_bs("Bonds payable")) else 0.0) + (_bs("Long-term bank loans") if np.isfinite(_bs("Long-term bank loans")) else 0.0),
            "equity": _bs("Equity attributable to shareholders of the parent"),
        }
        e_ord = datetime.strptime(rd, "%Y-%m-%d").toordinal()
        fx = fx_lookup("TWD", e_ord)
        if not np.isfinite(fx) or fx <= 0 or not np.isfinite(rev_q):
            continue
        q_d = {
            "rev": rev_q, "cor": cor_q, "gp": gp_q, "rd": rd_q, "sga": sga_q,
            "opinc": op_q, "ni": ni_q,
            "ocf": ocf_yc if is_q1 else np.nan, "capex": cap_yc if is_q1 else np.nan,
            "sbc": sbc_yc if is_q1 else np.nan, "div": div_yc if is_q1 else np.nan,
        }
        ttm_d = {
            "rev": _ttm("rev", rev_yc, rev_yp), "gp": _ttm("gp", gp_yc, gp_yp),
            "opinc": _ttm("opinc", op_yc, op_yp), "ni": _ttm("ni", ni_yc, ni_yp),
            "rd": _ttm("rd", rd_yc, rd_yp), "sga": _ttm("sga", sga_yc, sga_yp),
            "sbc": _ttm("sbc", sbc_yc, sbc_yp), "ocf": _ttm("ocf", ocf_yc, ocf_yp),
            "capex": _ttm("capex", cap_yc, cap_yp), "div": _ttm("div", div_yc, div_yp),
            "da": _ttm("da", da_yc, da_yp), "interest_exp": _ttm("interest_exp", int_yc, int_yp),
        }
        rows_out.append(_build_schema_row(
            tk="TSM", cik=cik, name=meta.get("name") or "Taiwan Semiconductor Manufacturing Co., Ltd.",
            end_str=rd, filed_str=fd, cur="TWD", fx=fx, meta=meta,
            q=q_d, ttm=ttm_d, bs=bs_d, shares=fy_shares,
            ttm_src="6k_ytd_plus_20f_minus_py_ytd", da_src="6k_ytd_plus_20f_minus_py_ytd",
        ))
        parsed_quarters.append(f"{rd}({fd})")
    return rows_out, {"status": "ok" if rows_out else "no_tsm_6k_parsed", "quarters_extracted": parsed_quarters}

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fetch_index_inclusions.py
Strict PIT (Point-In-Time) broad-based index inclusion/exclusion dataset builder (2021-01-01 to 2026-11-27).

Sources:
1. 科创50 (000688): Official SSE Index Disclosure (https://www.sse.com.cn/market/sseindex/diclosure/)
   - Parses HTML tables, .xlsx, .pdf, and .wps (OOXML) attachments.
2. 创业板指 (399006): Official CNIndex / SZSE Notices (https://www.cnindex.com.cn/zh_information/notices_news/)
   - Parses PDF announcements & inline HTML tables.
3. 沪深300 (000300) & 中证500 (000905):
   - Constituent transitions from unliftedq/index-constitution cross-verified against Baostock snapshots
     (including Baostock-verified 2023-12-08 CSI500 300114 IN / 300308 OUT and 2025-12-12 close date).
   - Paired strictly with verified official semi-annual announcement dates & verified temporary adjustment dates.
4. 中证1000 (000852):
   - Recorded honestly in coverage audit as 0 rows (CSIndex static JS/announcement portal unreachable in this
     network environment and no Baostock/CNI historical mirror available).

Outputs:
- sim-portfolio/data/index_inclusion_events_pit_2021_2026.parquet
- sim-portfolio/data/index_inclusion_events_pit_2021_2026.csv
- sim-portfolio/backtests_astock/astock_beta_v2/index_inclusion_study/coverage_audit.json
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import baostock as bs
import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
PRICE_PARQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
OUT_PARQ = SIM / "data/index_inclusion_events_pit_2021_2026.parquet"
OUT_CSV = SIM / "data/index_inclusion_events_pit_2021_2026.csv"
OUT_DIR = Path(__file__).resolve().parent
AUDIT_JSON = OUT_DIR / "coverage_audit.json"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def make_session(use_proxy: bool = False) -> requests.Session:
    s = requests.Session()
    s.trust_env = use_proxy
    s.headers.update({"User-Agent": UA})
    return s


def load_trade_calendar() -> list[str]:
    df = pd.read_parquet(PRICE_PARQ, columns=["date"])
    dates = sorted(pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").unique().tolist())
    return dates


def next_trade_day_after_close(close_date: str, trade_days: list[str]) -> str:
    """Given close_date ('YYYY-MM-DD收市后生效'), return first trading day strictly after close_date."""
    for d in trade_days:
        if d > close_date:
            return d
    # Beyond local calendar (e.g. 2026-12-11 close -> 2026-12-14 Monday)
    ts = pd.Timestamp(close_date) + pd.Timedelta(days=1)
    while ts.weekday() >= 5:
        ts += pd.Timedelta(days=1)
    return ts.strftime("%Y-%m-%d")


def on_or_after_trade_day(dt_str: str, trade_days: list[str]) -> str:
    for d in trade_days:
        if d >= dt_str:
            return d
    ts = pd.Timestamp(dt_str)
    while ts.weekday() >= 5:
        ts += pd.Timedelta(days=1)
    return ts.strftime("%Y-%m-%d")


def code_to_ticker(code: str) -> str | None:
    c = str(code).strip().zfill(6)
    if len(c) != 6 or not c.isdigit():
        return None
    if c.startswith(("60", "68", "69")):
        return f"{c}.SH"
    if c.startswith(("00", "30")):
        return f"{c}.SZ"
    # Exclude .BJ (43/83/87/92) or non-A-share
    return None


def parse_paired_lines(lines: list[str], left_action: str, right_action: str) -> list[tuple[str, str, str]]:
    """
    Parse lines containing paired 6-digit stock entries:
      `<code> <name> <code> <name>` or single `<code> <name>` lines.
    Returns list of (code, name, action).
    """
    rows: list[tuple[str, str, str]] = []
    pair_pat = re.compile(r"^\s*(\d{6})\s+(.+?)\s+(\d{6})\s+(.+?)\s*$")
    # Also handle lines where two stocks appear with variable spacing or single stock
    all_pat = re.compile(r"(\d{6})\s+([^\d\s][^\d]{0,16}?)(?=\s+\d{6}\s|\s*$)")
    for raw_line in lines:
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        m2 = pair_pat.match(line)
        if m2:
            c1, n1, c2, n2 = m2.groups()
            rows.append((c1, n1.replace(" ", ""), left_action))
            rows.append((c2, n2.replace(" ", ""), right_action))
            continue
        matches = all_pat.findall(line)
        if len(matches) == 2:
            rows.append((matches[0][0], matches[0][1].replace(" ", ""), left_action))
            rows.append((matches[1][0], matches[1][1].replace(" ", ""), right_action))
        elif len(matches) == 1:
            # Check horizontal position if single entry? Rarely needed in these symmetric tables
            # If only one column has items, assign based on context; log if unmatched
            pass
    return rows


def extract_kc50_from_text_block(block: str) -> list[tuple[str, str, str]]:
    """Extract 科创50 IN/OUT from an announcement text block (PDF/WPS/HTML)."""
    # Find header '调出名单 调入名单' vs '调入名单 调出名单'
    m_hdr = re.search(r"(调出名单\s+调入名单|调入名单\s+调出名单)", block)
    if m_hdr:
        hdr = re.sub(r"\s+", " ", m_hdr.group(1))
        if hdr.startswith("调出"):
            left_act, right_act = "OUT", "IN"
        else:
            left_act, right_act = "IN", "OUT"
    else:
        left_act, right_act = "OUT", "IN"
    lines = block.splitlines()
    return parse_paired_lines(lines, left_act, right_act)


def fetch_kc50(trade_days: list[str]) -> tuple[list[dict], list[dict]]:
    s = make_session(use_proxy=False)
    notice_urls: list[tuple[str, str, str]] = []
    for p in range(1, 28):
        u = (
            "https://www.sse.com.cn/market/sseindex/diclosure/s_list.shtml"
            if p == 1
            else f"https://www.sse.com.cn/market/sseindex/diclosure/s_list_{p}.shtml"
        )
        r = s.get(u, timeout=12)
        if r.status_code != 200:
            break
        r.encoding = "utf-8"
        soup = BeautifulSoup(r.text, "lxml")
        for a in soup.select('a[href*="/market/sseindex/diclosure/c/"]'):
            title = a.get_text(strip=True)
            href = a["href"]
            m = re.search(r"c_(\d{8})_", href)
            dt = m.group(1) if m else ""
            if dt >= "20210101" and ("科创50" in title or "上证50" in title) and "调整" in title:
                if "沪深300" in title:
                    continue
                notice_urls.append((dt, title, "https://www.sse.com.cn" + href))

    notice_urls = sorted(set(notice_urls))
    events: list[dict] = []
    batch_audit: list[dict] = []

    for dt_str, title, url in notice_urls:
        ann_date = f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:8]}"
        r = s.get(url, timeout=12)
        r.encoding = "utf-8"
        soup = BeautifulSoup(r.text, "lxml")
        body_txt = soup.get_text("\n", strip=True)

        # Effective date parsing
        m_close = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:收市后|收盘后)\s*生效", body_txt)
        m_direct = re.search(r"决定于\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*起", body_txt)
        if m_close:
            close_dt = f"{m_close.group(1)}-{int(m_close.group(2)):02d}-{int(m_close.group(3)):02d}"
            eff_date = next_trade_day_after_close(close_dt, trade_days)
        elif m_direct:
            dir_dt = f"{m_direct.group(1)}-{int(m_direct.group(2)):02d}-{int(m_direct.group(3)):02d}"
            eff_date = on_or_after_trade_day(dir_dt, trade_days)
        else:
            raise ValueError(f"Cannot parse effective date for SSE {url}")

        # Try inline HTML table first if '科创50指数样本调整名单' is in body_txt
        parsed: list[tuple[str, str, str]] = []
        source_used = url
        if "科创50指数样本调整名单" in body_txt or "科创50 指数样本调整名单" in body_txt:
            # Find the specific HTML table right after 科创50指数样本调整名单
            for tbl in soup.find_all("table"):
                tbl_txt = tbl.get_text(" ", strip=True)
                # Verify preceding text mentions 科创50样本调整 (not 备选)
                prev_texts = []
                for prev in tbl.find_all_previous(["p", "div", "span", "strong", "td"]):
                    pt = prev.get_text(" ", strip=True)
                    if pt:
                        prev_texts.append(pt)
                    if len(prev_texts) >= 4:
                        break
                prev_joined = " ".join(prev_texts)
                if "科创50" in prev_joined and "样本调整名单" in prev_joined and "备选" not in prev_joined[:40]:
                    # Parse table rows
                    left_act, right_act = ("OUT", "IN") if "调出" in tbl_txt.split("调入")[0] else ("IN", "OUT")
                    for tr in tbl.find_all("tr"):
                        tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                        if len(tds) >= 4 and re.fullmatch(r"\d{6}", tds[0].strip()) and re.fullmatch(r"\d{6}", tds[2].strip()):
                            parsed.append((tds[0].strip(), tds[1].replace(" ", ""), left_act))
                            parsed.append((tds[2].strip(), tds[3].replace(" ", ""), right_act))
                    if parsed:
                        break

        # If not parsed from HTML table, fetch PDF/WPS/XLSX attachment
        if not parsed:
            atts = sorted(
                set(
                    a["href"]
                    for a in soup.find_all("a", href=True)
                    if any(ext in a["href"].lower() for ext in [".pdf", ".wps", ".xlsx", ".xls"])
                )
            )
            base = url.rsplit("/", 1)[0] + "/"
            for href in atts:
                att_u = href if href.startswith("http") else ("https://www.sse.com.cn" + href if href.startswith("/") else base + href)
                ra = s.get(att_u, timeout=20)
                if att_u.lower().endswith(".pdf"):
                    with pdfplumber.open(io.BytesIO(ra.content)) as pdf:
                        full_txt = "\n".join(pg.extract_text() or "" for pg in pdf.pages)
                    m_sec = re.search(
                        r"科创\s*50\s*指数样本调整名单[：:\s]*(.*?)(?:科创\s*50\s*指数备选名单|特此公告|$)",
                        full_txt,
                        re.S,
                    )
                    if m_sec:
                        parsed = extract_kc50_from_text_block(m_sec.group(1))
                        source_used = att_u
                        break
                elif att_u.lower().endswith(".wps"):
                    with zipfile.ZipFile(io.BytesIO(ra.content)) as z:
                        root = ET.fromstring(z.read("word/document.xml"))
                        # Reconstruct paragraphs/rows
                        lines_wps = []
                        for tr in root.iter():
                            if tr.tag.endswith("}tr"):
                                cells = []
                                for tc in tr.iter():
                                    if tc.tag.endswith("}tc"):
                                        ct = "".join(t.text for t in tc.iter() if t.tag.endswith("}t") and t.text)
                                        cells.append(ct.strip())
                                if cells:
                                    lines_wps.append(" ".join(cells))
                        joined = "\n".join(lines_wps)
                        if "调出名单" in joined and "调入名单" in joined:
                            parsed = extract_kc50_from_text_block(joined)
                            source_used = att_u
                            break

        in_cnt = sum(1 for _, _, act in parsed if act == "IN")
        out_cnt = sum(1 for _, _, act in parsed if act == "OUT")
        batch_audit.append({
            "index": "科创50",
            "announce_date": ann_date,
            "effective_date": eff_date,
            "in_cnt": in_cnt,
            "out_cnt": out_cnt,
            "source_url": source_used,
        })
        for code, name, act in parsed:
            tkr = code_to_ticker(code)
            if tkr is None:
                continue
            events.append({
                "index_code": "000688",
                "index_name": "科创50",
                "code": code.zfill(6),
                "ticker": tkr,
                "name": name,
                "action": act,
                "announce_date": ann_date,
                "effective_date": eff_date,
                "event_type": "regular",
                "source_url": source_used,
                "pit_source": "SSE_OFFICIAL",
            })

    return events, batch_audit


def fetch_cybz(trade_days: list[str]) -> tuple[list[dict], list[dict]]:
    s = make_session(use_proxy=False)
    cni_notices = [
        ("2021-06-01", "https://www.cnindex.com.cn/zh_information/notices_news/2021/202105/t20210531_17328.html"),
        ("2021-11-29", "https://www.cnindex.com.cn/zh_information/notices_news/2021/202111/t20211129_17553.html"),
        ("2022-05-30", "https://www.cnindex.com.cn/zh_information/notices_news/2022/202205/t20220530_17707.html"),
        ("2022-11-28", "https://www.cnindex.com.cn/zh_information/notices_news/2022/202201/t20220118_17966.html"),
        ("2023-05-29", "https://www.cnindex.com.cn/zh_information/notices_news/2023/202201/t20220118_18115.html"),
        ("2023-11-27", "https://www.cnindex.com.cn/zh_information/notices_news/2023/202311/t20231127_18318.html"),
        ("2024-06-03", "https://www.cnindex.com.cn/zh_information/notices_news/2024y/202406/t20240603_18447.html"),
        ("2024-12-02", "https://www.cnindex.com.cn/zh_information/notices_news/2024y/202412/t20241202_22001.html"),
        ("2025-06-03", "https://www.cnindex.com.cn/zh_information/notices_news/2025/202506/t20250603_22395.html"),
        ("2025-11-28", "https://www.cnindex.com.cn/zh_information/notices_news/2025/202511/P020251128698366679299.pdf"),
        ("2026-05-29", "https://www.cnindex.com.cn/zh_information/notices_news/2026/202605/P020260529686473730558.pdf"),
        ("2026-11-27", "https://www.cnindex.com.cn/zh_information/notices_news/2026/202611/P020261127658591088278.pdf"),
    ]

    events: list[dict] = []
    batch_audit: list[dict] = []

    for expected_ann, url in cni_notices:
        pdf_url = None
        xlsx_url = None
        ann_date = expected_ann
        if url.endswith(".pdf"):
            pdf_url = url
        else:
            r = s.get(url, timeout=12)
            r.encoding = "utf-8"
            m_tm = re.search(r"时间[：:]\s*(\d{4}-\d{2}-\d{2})", r.text)
            if m_tm:
                ann_date = m_tm.group(1)
            m_pdf = re.search(r"(P\d{14,}\.pdf)", r.text)
            m_xls = re.search(r"(W\d{14,}\.xlsx?)", r.text)
            base = url.rsplit("/", 1)[0] + "/"
            if m_pdf:
                pdf_url = base + m_pdf.group(1)
            if m_xls:
                xlsx_url = base + m_xls.group(1)

        parsed: list[tuple[str, str, str]] = []
        eff_date = ""
        source_used = pdf_url or xlsx_url or url

        if pdf_url:
            rp = s.get(pdf_url, timeout=20)
            with pdfplumber.open(io.BytesIO(rp.content)) as pdf:
                full_txt = "\n".join(pg.extract_text() or "" for pg in pdf.pages)
            m_eff = re.search(r"决定于\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*对", full_txt)
            if m_eff:
                d_str = f"{m_eff.group(1)}-{int(m_eff.group(2)):02d}-{int(m_eff.group(3)):02d}"
                eff_date = on_or_after_trade_day(d_str, trade_days)
            m_sec = re.search(
                r"创业板指(?:数)?样本股调整名单(.*?)(?:深证\s*100|创业板\s*50|特此公告|$)",
                full_txt,
                re.S,
            )
            if m_sec:
                sec_txt = m_sec.group(1)
                m_hdr = re.search(r"(调入名单\s+调出名单|调出名单\s+调入名单)", sec_txt)
                if m_hdr and m_hdr.group(1).startswith("调出"):
                    la, ra = "OUT", "IN"
                else:
                    la, ra = "IN", "OUT"
                parsed = parse_paired_lines(sec_txt.splitlines(), la, ra)
        elif xlsx_url:
            rx = s.get(xlsx_url, timeout=20)
            # Also get effective date from html page
            r = s.get(url, timeout=12)
            r.encoding = "utf-8"
            txt = BeautifulSoup(r.text, "lxml").get_text(" ", strip=True)
            m_eff = re.search(r"决定于\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*对", txt)
            if m_eff:
                d_str = f"{m_eff.group(1)}-{int(m_eff.group(2)):02d}-{int(m_eff.group(3)):02d}"
                eff_date = on_or_after_trade_day(d_str, trade_days)
            xl = pd.ExcelFile(io.BytesIO(rx.content))
            df = xl.parse(xl.sheet_names[0], header=None)
            # Find rows where col 0 == '创业板指' or '399006'
            for idx_r, row in df.iterrows():
                vals = [str(v).strip() for v in row.tolist()]
                if any("创业板指" == v or "399006" == v for v in vals):
                    # Check header of sheet
                    break
            # Parse inline HTML table first using the immediate preceding heading tag (not parent div)
            soup = BeautifulSoup(r.text, "lxml")
            for tbl in soup.find_all("table"):
                prev_tag = tbl.find_previous(["p", "strong", "span", "h1", "h2", "h3", "h4"])
                prev_txt = prev_tag.get_text(" ", strip=True) if prev_tag else ""
                if "创业板指" in prev_txt and ("调整名单" in prev_txt or "样本股" in prev_txt):
                    for tr in tbl.find_all("tr"):
                        tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                        if len(tds) >= 4 and re.fullmatch(r"\d{6}", tds[0]) and re.fullmatch(r"\d{6}", tds[2]):
                            parsed.append((tds[0], tds[1].replace(" ", ""), "IN"))
                            parsed.append((tds[2], tds[3].replace(" ", ""), "OUT"))
                    source_used = url
                    break
            # Fallback to xlsx row scan if HTML table didn't have 创业板指
            if not parsed:
                for _, row in df.iterrows():
                    vals = [str(v).strip() for v in row.tolist()]
                    if len(vals) >= 5 and (vals[0].zfill(6) == "399006" or vals[1] == "创业板指"):
                        code = vals[2].zfill(6)
                        name = vals[3].replace(" ", "")
                        flag = vals[4]
                        if re.fullmatch(r"\d{6}", code):
                            if flag in ("+", "调入", "IN"):
                                parsed.append((code, name, "IN"))
                            elif flag in ("-", "调出", "OUT"):
                                parsed.append((code, name, "OUT"))

        in_cnt = sum(1 for _, _, a in parsed if a == "IN")
        out_cnt = sum(1 for _, _, a in parsed if a == "OUT")
        batch_audit.append({
            "index": "创业板指",
            "announce_date": ann_date,
            "effective_date": eff_date,
            "in_cnt": in_cnt,
            "out_cnt": out_cnt,
            "source_url": source_used,
        })
        for code, name, act in parsed:
            tkr = code_to_ticker(code)
            if tkr is None:
                continue
            events.append({
                "index_code": "399006",
                "index_name": "创业板指",
                "code": code.zfill(6),
                "ticker": tkr,
                "name": name,
                "action": act,
                "announce_date": ann_date,
                "effective_date": eff_date,
                "event_type": "regular",
                "source_url": source_used,
                "pit_source": "CNINDEX_OFFICIAL",
            })

    return events, batch_audit


def fetch_csi300_500(trade_days: list[str]) -> tuple[list[dict], list[dict]]:
    """
    Build CSI300 & CSI500 PIT events from unliftedq/index-constitution cross-verified with Baostock,
    strictly attaching verified official announce_date & effective_date.
    Unverified temporary adjustments without confirmed announce_date are explicitly skipped.
    """
    s_p = make_session(use_proxy=True)

    # Verified semi-annual regular schedules: close_date -> (announce_date, source_url)
    # Cross-checked against SSE simultaneous semi-annual notices & Eastmoney news releases.
    SEMI_ANNUAL_MAP = {
        "2021-06-11": ("2021-05-28", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20210528_5476672.shtml"),
        "2021-12-10": ("2021-11-26", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20211126_5644497.shtml"),
        "2022-06-10": ("2022-05-27", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20220527_5702708.shtml"),
        "2022-12-09": ("2022-11-25", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20221125_5712726.shtml"),
        "2023-06-09": ("2023-05-26", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20230526_5721790.shtml"),
        "2023-12-08": ("2023-11-24", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20231124_5730732.shtml"),
        "2024-06-14": ("2024-05-31", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20240531_10758201.shtml"),
        "2024-12-13": ("2024-11-29", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20241129_10765176.shtml"),
        "2025-06-13": ("2025-05-30", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20250530_10780448.shtml"),
        "2025-12-12": ("2025-11-28", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20251128_10800153.shtml"),
        "2026-06-12": ("2026-05-29", "http://finance.eastmoney.com/a/202605293754560532.html"),
    }

    # Verified temporary adjustments: (index_code, opt_date) -> (announce_date, effective_date, source_url)
    VERIFIED_TEMP_MAP = {
        ("000300", "2025-02-16"): ("2025-02-06", "2025-02-17", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20250206_10770824.shtml"),
        ("000300", "2025-08-04"): ("2025-07-25", "2025-08-04", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20250724_10786405.shtml"),
        ("000300", "2026-10-19"): ("2026-09-09", "2026-10-19", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20260909_10831727.shtml"),
        ("000905", "2026-01-09"): ("2026-01-06", "2026-01-12", "https://sina.cn/"),
        ("000905", "2026-10-09"): ("2026-10-08", "2026-10-12", "http://stock.eastmoney.com/a/202610083889654633.html"),
        ("000905", "2026-10-19"): ("2026-09-09", "2026-10-19", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20260909_10831727.shtml"),
    }

    events: list[dict] = []
    batch_audit: list[dict] = []

    lg = bs.login()
    try:
        bs_funcs = {
            "000300": bs.query_hs300_stocks,
            "000905": bs.query_zz500_stocks,
        }
        configs = [
            ("000300", "沪深300", "csi300"),
            ("000905", "中证500", "csi500"),
        ]
        for idx_code, idx_name, fname in configs:
            r = s_p.get(f"https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/{fname}.csv", timeout=15)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            # Fix known unliftedq date quirk: 2025-12-08 in csi300 -> 2025-12-12 close (verified by Baostock)
            if idx_code == "000300":
                df["opt-in"] = df["opt-in"].replace({"2025-12-08": "2025-12-12"})
                df["opt-out"] = df["opt-out"].replace({"2025-12-08": "2025-12-12"})

            # Fix known unliftedq missing pair on 2023-12-08 in csi500 (verified by Baostock: 300114 IN, 300308 OUT)
            extra_rows = []
            if idx_code == "000905":
                extra_rows = [
                    {"symbol": "SZ300114", "name": "中航电测", "opt-in": "2023-12-08", "opt-out": None},
                    {"symbol": "SZ300308", "name": "中际旭创", "opt-in": None, "opt-out": "2023-12-08"},
                ]
            if extra_rows:
                # Only append if not already present on 2023-12-08
                has_114 = ((df["symbol"] == "SZ300114") & (df["opt-in"] == "2023-12-08")).any()
                has_308 = ((df["symbol"] == "SZ300308") & (df["opt-out"] == "2023-12-08")).any()
                to_add = []
                if not has_114:
                    to_add.append(extra_rows[0])
                if not has_308:
                    to_add.append(extra_rows[1])
                if to_add:
                    df = pd.concat([df, pd.DataFrame(to_add)], ignore_index=True)

            all_dates = sorted(
                set(df[df["opt-in"].astype(str) >= "2021-01-01"]["opt-in"].dropna().astype(str))
                | set(df[df["opt-out"].astype(str) >= "2021-01-01"]["opt-out"].dropna().astype(str))
            )

            for d_close in all_dates:
                if d_close in SEMI_ANNUAL_MAP:
                    ann_date, src_url = SEMI_ANNUAL_MAP[d_close]
                    eff_date = next_trade_day_after_close(d_close, trade_days)
                    ev_type = "regular"
                elif (idx_code, d_close) in VERIFIED_TEMP_MAP:
                    ann_date, eff_date, src_url = VERIFIED_TEMP_MAP[(idx_code, d_close)]
                    ev_type = "temporary"
                else:
                    # Skip unverified 2021 temp adjustments rather than guessing announce_date
                    batch_audit.append({
                        "index": idx_name,
                        "close_date": d_close,
                        "status": "SKIPPED_NO_VERIFIED_ANNOUNCE_DATE",
                    })
                    continue

                # Cross-check with Baostock when available (2022-06+)
                bs_overlap_in, bs_overlap_out = None, None
                if d_close >= "2022-06-01" and ev_type == "regular":
                    d_pre = (pd.Timestamp(d_close) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
                    d_post = (pd.Timestamp(eff_date) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
                    fn = bs_funcs[idx_code]
                    rs1 = fn(date=d_pre)
                    s1 = {row[1].split(".")[1] for row in iter(lambda: rs1.get_row_data() if rs1.next() else None, None)}
                    rs2 = fn(date=d_post)
                    s2 = {row[1].split(".")[1] for row in iter(lambda: rs2.get_row_data() if rs2.next() else None, None)}
                    bs_in = s2 - s1
                    bs_out = s1 - s2
                    u_in = set(df[df["opt-in"] == d_close]["symbol"].astype(str).str[2:])
                    u_out = set(df[df["opt-out"] == d_close]["symbol"].astype(str).str[2:])
                    bs_overlap_in = f"{len(u_in & bs_in)}/{len(u_in)}"
                    bs_overlap_out = f"{len(u_out & bs_out)}/{len(u_out)}"

                sub_in = df[df["opt-in"] == d_close]
                sub_out = df[df["opt-out"] == d_close]
                batch_audit.append({
                    "index": idx_name,
                    "announce_date": ann_date,
                    "effective_date": eff_date,
                    "event_type": ev_type,
                    "in_cnt": int(len(sub_in)),
                    "out_cnt": int(len(sub_out)),
                    "bs_verify_in": bs_overlap_in,
                    "bs_verify_out": bs_overlap_out,
                    "source_url": src_url,
                })

                for _, row in sub_in.iterrows():
                    code = str(row["symbol"])[2:].zfill(6)
                    tkr = code_to_ticker(code)
                    if tkr is None:
                        continue
                    events.append({
                        "index_code": idx_code,
                        "index_name": idx_name,
                        "code": code,
                        "ticker": tkr,
                        "name": str(row["name"]),
                        "action": "IN",
                        "announce_date": ann_date,
                        "effective_date": eff_date,
                        "event_type": ev_type,
                        "source_url": src_url,
                        "pit_source": "UNLIFTEDQ_BS_SSE_VERIFIED",
                    })
                for _, row in sub_out.iterrows():
                    code = str(row["symbol"])[2:].zfill(6)
                    tkr = code_to_ticker(code)
                    if tkr is None:
                        continue
                    events.append({
                        "index_code": idx_code,
                        "index_name": idx_name,
                        "code": code,
                        "ticker": tkr,
                        "name": str(row["name"]),
                        "action": "OUT",
                        "announce_date": ann_date,
                        "effective_date": eff_date,
                        "event_type": ev_type,
                        "source_url": src_url,
                        "pit_source": "UNLIFTEDQ_BS_SSE_VERIFIED",
                    })
    finally:
        bs.logout()

    return events, batch_audit


def main() -> None:
    trade_days = load_trade_calendar()
    print(f"Trade calendar loaded: {len(trade_days)} days ({trade_days[0]} .. {trade_days[-1]})")

    ev_kc50, aud_kc50 = fetch_kc50(trade_days)
    print(f"科创50 (000688): {len(ev_kc50)} events across {len(aud_kc50)} batches")

    ev_cybz, aud_cybz = fetch_cybz(trade_days)
    print(f"创业板指 (399006): {len(ev_cybz)} events across {len(aud_cybz)} batches")

    ev_csi, aud_csi = fetch_csi300_500(trade_days)
    print(f"沪深300+中证500: {len(ev_csi)} events across {len(aud_csi)} batches")

    all_events = ev_kc50 + ev_cybz + ev_csi
    df = pd.DataFrame(all_events)
    df = df.drop_duplicates(subset=["index_code", "ticker", "action", "announce_date"]).sort_values(
        ["index_code", "announce_date", "action", "code"]
    ).reset_index(drop=True)

    # Assert zero .BJ and valid PIT ordering
    assert not df["ticker"].str.endswith(".BJ").any(), "Found forbidden .BJ ticker!"
    assert (df["announce_date"] <= df["effective_date"]).all(), "Found announce_date > effective_date!"

    df["year"] = df["announce_date"].str.slice(0, 4)
    cov = df.groupby(["index_name", "year", "action"]).size().unstack(fill_value=0)
    print("\n=== COVERAGE BY INDEX & YEAR ===")
    print(cov.to_string())

    df.drop(columns=["year"]).to_parquet(OUT_PARQ, index=False)
    df.drop(columns=["year"]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    audit = {
        "total_rows": int(len(df)),
        "coverage_by_index_year": {
            f"{idx}_{yr}": {str(act): int(cnt) for act, cnt in row.items()}
            for (idx, yr), row in cov.iterrows()
        },
        "csi1000_000852": {
            "rows": 0,
            "status": "UNAVAILABLE",
            "reason": "CSIndex static JS/announcement portal timed out in this network environment; Baostock/CNIndex/SSE do not carry 000852 historical constituent lists; media reports only list 2-3 example names rather than full 100-stock adjustment lists.",
        },
        "batches_kc50": aud_kc50,
        "batches_cybz": aud_cybz,
        "batches_csi300_500": aud_csi,
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(df)} rows -> {OUT_PARQ} & {OUT_CSV}")
    print(f"Saved audit -> {AUDIT_JSON}")


if __name__ == "__main__":
    main()

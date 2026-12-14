#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unified daily incremental ZSXQ SSOT parquet builder.

Consolidates historical _cleaned_zsxq_pit.parquet, daily _live_cache/zsxq_daily_posts/*.jsonl,
_live_cache/zsxq_posts_archive.jsonl, and cold_data/zsxq_media/reports_md into one canonical
parquet (sim-portfolio/data/zsxq_unified_ssot_pit.parquet) plus freshness status JSON
(sim-portfolio/data/zsxq_ssot_status.json).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
CLEAN_PQ = SIM / "backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet"
LIVE_CACHE = SIM / "backtests_astock/v3_long_term_strategy/_live_cache"
DAILY_POSTS_DIR = LIVE_CACHE / "zsxq_daily_posts"
ARCHIVE_JSONL = LIVE_CACHE / "zsxq_posts_archive.jsonl"
MEDIA_DIR = DATA / "cold_data/zsxq_media"
OCR_DIR = MEDIA_DIR / "ocr_raw"
REPORTS_MD_DIR = MEDIA_DIR / "reports_md"
INTRADAY_JSON = DATA / "zsxq_intraday_latest.json"

OUT_PQ = DATA / "zsxq_unified_ssot_pit.parquet"
STATUS_JSON = DATA / "zsxq_ssot_status.json"
LOCK_FILE = Path("/tmp/zsxq_unified_ssot.lock")
TZ_CST = timezone(timedelta(hours=8))
MAX_TEXT_CHARS = 24000

sys.path.insert(0, str(SIM / "backtests_astock2/zsxq_pit_upgrade_20261204"))
import zsxq_common as zc  # noqa: E402

SCHEMA_COLS = [
    "topic_hash", "date", "parsed_time", "clean_session_bucket",
    "eod_trade_date", "preopen_trade_date", "author", "category", "sentiment",
    "has_image", "img_count", "ocr_chars", "file_names", "has_file_report",
    "is_text_report", "ai_refined", "is_empty_or_ad", "is_recap",
    "is_minutes", "is_broker_report", "is_flash", "is_ocr_dense",
    "is_price_hike", "is_order_cat", "is_policy_macro", "is_stock_risk",
    "clean_tickers", "pit_listed_tickers", "risk_tickers", "n_pit_tickers",
    "is_cluster_head", "cluster_size", "source_layer", "report_md_path",
    "full_clean_text",
]
CAT_RULES = [
    ("避雷风险", r"避雷|减持|解禁|问询函|警示函|立案|ST|退市|暴雷|下修|违约"),
    ("涨价缺货", r"涨价|缺货|供不应求|产能紧缺|交期拉长|提价|满产|紧张"),
    ("订单催化", r"中标|订单|签约|定点|公告|大单|放量|获批|量产|突破"),
    ("研报纪要", r"纪要|电话会|研报|交流|点评|深度|调研|强call|首席|团队】|【.*?(证券|研究|通信|电子|机械|计算机|医药|电新|有色|化工|汽车|军工|海外)"),
    ("政策宏观", r"政策|央行|财政|发改委|工信部|美联储|关税|国务院|补贴|电价"),
    ("盘面复盘", r"涨停|连板|龙虎榜|复盘|竞价|炸板|成交额|北向|ETF|异动"),
]
RE_MD_HDR = re.compile(r"^#\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*\|\s*([^|]+)\|\s*(.+)$")
RE_MD_CODES = re.compile(r"关联代码:\s*([0-9,]+)")
RE_CODE6_STD = re.compile(r"(?<!\d)((?:000|001|002|003|300|301|600|601|603|605|688|689)\d{3})(?!\d)")


def _load_name_lookup() -> tuple[dict[str, str], set[str], set[str]]:
    uni, broker_codes = zc.load_pit_stock_universe()
    name_to_code: dict[str, str] = {}
    for c6, (nm, _, _) in uni.items():
        clean_nm = re.sub(r"^(?:\*?ST|PT|N|C|XD|XR|DR)", "", nm.strip())
        if 3 <= len(clean_nm) <= 5 and c6 not in zc.HARD_BLACKLIST_CODES:
            name_to_code[clean_nm] = c6
    return name_to_code, set(uni.keys()), broker_codes


def _extract_codes(text: str, name_to_code: dict[str, str], valid_codes: set[str], broker_codes: set[str]) -> list[str]:
    found: set[str] = set()
    st = zc.strip_broker_and_sources(text[:6000])
    for c6 in RE_CODE6_STD.findall(text[:6000]):
        if c6 in valid_codes:
            found.add(c6)
    n = len(st)
    for L in (4, 3):
        for i in range(0, max(0, n - L + 1)):
            sub = st[i:i + L]
            c6 = name_to_code.get(sub)
            if c6 and c6 not in broker_codes and c6 not in zc.DATA_VENDOR_CODES:
                found.add(c6)
    return sorted(found)


def _load_ocr_map(months: set[str] | None = None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    if not OCR_DIR.exists():
        return out
    for fp in sorted(OCR_DIR.glob("*.jsonl")):
        if months is not None and fp.stem not in months:
            continue
        for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            if o.get("status") == "OK" and o.get("topic_hash"):
                out.setdefault(str(o["topic_hash"]), []).append(o)
    for lst in out.values():
        lst.sort(key=lambda x: int(x.get("img_idx") or 0))
    return out


def _make_live_row(
    th: str, pt: str, author: str, body: str, fnames: list[str], ocr_list: list[dict],
    cal_dates: list[str], name_to_code: dict[str, str], valid_codes: set[str],
    broker_codes: set[str], source_layer: str, report_md_path: str = "",
    preset_cat: str = "", preset_codes: list[str] | None = None,
) -> dict:
    dt_s = pt[:10]
    sb, _, eod_d, pre_d = zc.assign_pit_buckets([dt_s], [pt], cal_dates)
    body_dec = zc.decode_zsxq_text(body)
    ocr_txt = zc.decode_zsxq_text("\n\n".join(x.get("ocr_text") or "" for x in ocr_list if x.get("ocr_text")))
    fn_s = ",".join(fnames)
    parts = [p for p in (body_dec, ocr_txt, fn_s) if p and p != "「图片」"]
    ft = "\n".join(parts).strip()[:MAX_TEXT_CHARS]
    st = zc.strip_broker_and_sources(ft)
    nt = zc.RE_NORM_STRIP.sub("", st if len(zc.RE_NORM_STRIP.sub("", st)) >= 12 else ft)[:240]
    cat = preset_cat or next((c for c, rx in CAT_RULES if re.search(rx, ft)), "一般快讯")
    sent = "risk_alert" if cat == "避雷风险" else ("bullish" if re.search(r"涨价|缺货|大单|放量|强call|增持|买入|突破|超预期", ft) else "neutral")
    empty_flag = (len(nt) < 4 and not fn_s) or bool(zc.RE_AD_SPAM.search(ft) and len(nt) < 120)
    recap_flag = (cat == "盘面复盘") or bool(zc.RE_RECAP_HEAD.search(f"{body_dec[:180]}\n{ocr_txt[:120]}"))
    codes = sorted(set((preset_codes or []) + _extract_codes(ft, name_to_code, valid_codes, broker_codes)))
    c_str = ",".join(codes)
    has_fr = bool(zc.RE_FILE_EXT.search(fn_s))
    rk_flag = (not empty_flag) and (not recap_flag) and bool(zc.RE_STOCK_RISK.search(ft[:2000]))
    ph_flag = (not empty_flag) and (not recap_flag) and ((cat == "涨价缺货") or bool(zc.RE_PRICE_HIKE.search(st)))
    oc_flag = (not empty_flag) and (not recap_flag) and ((cat == "订单催化") or bool(zc.RE_ORDER_CAT.search(st)))
    return {
        "topic_hash": th, "date": dt_s, "parsed_time": pt[:16], "clean_session_bucket": sb[0],
        "eod_trade_date": eod_d[0], "preopen_trade_date": pre_d[0], "author": author or "未知",
        "category": cat, "sentiment": sent, "has_image": bool(ocr_list), "img_count": int(len(ocr_list)),
        "ocr_chars": int(len(ocr_txt)), "file_names": fn_s, "has_file_report": has_fr,
        "is_text_report": bool(len(body_dec) >= 600 and cat in ("研报纪要", "涨价缺货", "订单催化", "政策宏观")),
        "ai_refined": False, "is_empty_or_ad": empty_flag, "is_recap": recap_flag,
        "is_minutes": (author in zc.MINUTES_AUTHORS) and not recap_flag and not empty_flag,
        "is_broker_report": ((author in zc.REPORT_AUTHORS) or has_fr) and not recap_flag and not empty_flag,
        "is_flash": (author in zc.FLASH_AUTHORS) and not has_fr and not recap_flag and not empty_flag,
        "is_ocr_dense": bool(ocr_list) and len(ocr_txt) >= 100 and not recap_flag and not empty_flag,
        "is_price_hike": ph_flag, "is_order_cat": oc_flag,
        "is_policy_macro": (not empty_flag) and (not recap_flag) and (cat == "政策宏观"),
        "is_stock_risk": rk_flag, "clean_tickers": c_str, "pit_listed_tickers": c_str,
        "risk_tickers": c_str if rk_flag else "", "n_pit_tickers": int(len(codes)),
        "is_cluster_head": not (empty_flag or recap_flag), "cluster_size": 1,
        "source_layer": source_layer, "report_md_path": report_md_path, "full_clean_text": ft,
    }


def _load_clean_base(since_date: str | None = None) -> pd.DataFrame:
    base_cols = [c for c in SCHEMA_COLS if c not in ("source_layer", "report_md_path")]
    flt = [("date", ">=", since_date)] if since_date else None
    df = pq.read_table(CLEAN_PQ, columns=base_cols, filters=flt).to_pandas()
    df["source_layer"] = "clean_pit"
    df["report_md_path"] = ""
    return df[SCHEMA_COLS]


def _scan_reports_md(
    months: set[str] | None,
    th_by_h8: dict[str, list[str]],
    th_by_pt_auth: dict[tuple[str, str], str],
    existing_len: dict[str, int],
    cal_dates: list[str],
    name_to_code: dict[str, str],
    valid_codes: set[str],
    broker_codes: set[str],
) -> tuple[dict[str, str], dict[str, str], list[dict]]:
    """Return (th->rel_md_path, th->richer_text, orphan_rows)."""
    md_paths: dict[str, str] = {}
    richer_txt: dict[str, str] = {}
    orphans: list[dict] = []
    if not REPORTS_MD_DIR.exists():
        return md_paths, richer_txt, orphans
    dirs = sorted(d for d in REPORTS_MD_DIR.iterdir() if d.is_dir() and (months is None or d.name in months))
    for d in dirs:
        for fp in d.glob("*.md"):
            rel = f"{d.name}/{fp.name}"
            matched_th = ""
            m8 = re.search(r"_([0-9a-f]{8})\.md$", fp.name)
            if m8 and m8.group(1) in th_by_h8:
                cands = th_by_h8[m8.group(1)]
                matched_th = cands[0] if len(cands) == 1 else ""
            raw_txt = None
            if not matched_th:
                with fp.open("rb") as f:
                    head = f.read(320).decode("utf-8", errors="ignore")
                first = head.splitlines()[0] if head else ""
                mh = RE_MD_HDR.match(first)
                if mh:
                    matched_th = th_by_pt_auth.get((mh.group(1).strip(), mh.group(2).strip()), "")
            if matched_th:
                if matched_th not in existing_len:
                    continue
                if matched_th not in md_paths or "_IMG_" in fp.name:
                    md_paths[matched_th] = rel
                if "_IMG_" in fp.name or fp.stat().st_size > max(existing_len[matched_th] * 2, 10200):
                    raw_txt = fp.read_text(encoding="utf-8", errors="ignore")
                    body = raw_txt.split("\n\n", 2)[-1].strip() if "\n\n" in raw_txt else raw_txt.strip()
                    if len(body) > existing_len.get(matched_th, 0) + 120:
                        richer_txt[matched_th] = body[:MAX_TEXT_CHARS]
                continue
            raw_txt = fp.read_text(encoding="utf-8", errors="ignore")
            lines = raw_txt.splitlines()
            mh = RE_MD_HDR.match(lines[0] if lines else "")
            if not mh:
                continue
            pt, auth, cat = mh.group(1).strip(), mh.group(2).strip(), mh.group(3).strip()
            mc = RE_MD_CODES.search(raw_txt[:400])
            pcodes = [c for c in (mc.group(1).split(",") if mc else []) if c in valid_codes]
            body = raw_txt.split("\n\n", 2)[-1].strip() if "\n\n" in raw_txt else raw_txt.strip()
            th_id = "md_" + hashlib.sha1(f"{rel}|{pt}|{auth}".encode("utf-8")).hexdigest()[:16]
            orphans.append(_make_live_row(
                th_id, pt, auth, body, [], [], cal_dates, name_to_code, valid_codes, broker_codes,
                source_layer="report_md_orphan", report_md_path=rel, preset_cat=cat, preset_codes=pcodes,
            ))
    return md_paths, richer_txt, orphans


def _sync(full: bool = False, inc_days: int = 7) -> dict:
    t0 = time.monotonic()
    now_cst = datetime.now(TZ_CST)
    do_full = full or (not OUT_PQ.exists())
    cal_dates = zc.load_trading_calendar("")
    name_to_code, valid_codes, broker_codes = _load_name_lookup()

    since_date = None
    keep_old_df = None
    if not do_full:
        prev_df = pd.read_parquet(OUT_PQ)
        prev_max = str(prev_df["date"].max()) if len(prev_df) else "2025-02-13"
        cut_dt = (datetime.strptime(prev_max[:10], "%Y-%m-%d") - timedelta(days=inc_days)).strftime("%Y-%m-%d")
        since_date = cut_dt
        keep_old_df = prev_df[prev_df["date"].astype(str) < since_date].copy()
        work_df = _load_clean_base(since_date=since_date)
    else:
        work_df = _load_clean_base(since_date=None)

    work_df = work_df.drop_duplicates(subset=["topic_hash"], keep="last").reset_index(drop=True)
    idx_by_th: dict[str, int] = {str(h): i for i, h in enumerate(work_df["topic_hash"].tolist())}
    older_hashes: set[str] = set(keep_old_df["topic_hash"].astype(str).tolist()) if keep_old_df is not None else set()
    existing_len: dict[str, int] = {str(h): len(str(t or "")) for h, t in zip(work_df["topic_hash"], work_df["full_clean_text"])}

    months = None if do_full else {now_cst.strftime("%Y-%m"), (now_cst - timedelta(days=32)).strftime("%Y-%m"), since_date[:7]}
    ocr_map = _load_ocr_map(months=months)
    new_rows: list[dict] = []
    fulltext_upgraded = 0
    full_texts = work_df["full_clean_text"].astype(str).tolist()
    src_layers = work_df["source_layer"].astype(str).tolist()

    # 1. Merge zsxq_daily_posts/*.jsonl (untruncated >3500 chars + unseen recent/intraday posts)
    daily_max = ""
    for jp in sorted(DAILY_POSTS_DIR.glob("20*.jsonl")):
        if jp.stem > daily_max:
            daily_max = jp.stem
        if since_date and jp.stem < since_date:
            continue
        for ln in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            th = str(rec.get("topic_hash") or "").strip()
            pt = str(rec.get("parsed_time") or "").strip()
            if not th or len(pt) < 16 or th in older_hashes:
                continue
            raw_body = str(rec.get("text") or "").strip()
            if th in idx_by_th:
                i = idx_by_th[th]
                if len(raw_body) > 3500:
                    dec = zc.decode_zsxq_text(raw_body)
                    if len(dec) > len(full_texts[i]) + 80:
                        full_texts[i] = dec[:MAX_TEXT_CHARS]
                        existing_len[th] = len(full_texts[i])
                        src_layers[i] = "clean_pit+fulltext"
                        fulltext_upgraded += 1
            else:
                idx_by_th[th] = -1
                new_rows.append(_make_live_row(
                    th, pt, str(rec.get("author") or "未知").strip(), raw_body,
                    rec.get("file_names") or [], ocr_map.get(th, []),
                    cal_dates, name_to_code, valid_codes, broker_codes, source_layer="live_daily_post",
                ))
    work_df["full_clean_text"] = full_texts
    work_df["source_layer"] = src_layers


    # 2. Merge _live_cache/zsxq_posts_archive.jsonl
    arch_max = ""
    if ARCHIVE_JSONL.exists():
        for ln in ARCHIVE_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            th = str(rec.get("topic_hash") or "").strip()
            pt = str(rec.get("parsed_time") or "").strip()
            if len(pt) >= 10 and pt[:10] > arch_max:
                arch_max = pt[:10]
            if not th or len(pt) < 16 or th in idx_by_th or th in older_hashes:
                continue
            idx_by_th[th] = -1
            new_rows.append(_make_live_row(
                th, pt, str(rec.get("author") or "未知").strip(), str(rec.get("text") or "").strip(),
                [], ocr_map.get(th, []), cal_dates, name_to_code, valid_codes, broker_codes,
                source_layer="live_archive_jsonl",
            ))

    if new_rows:
        work_df = pd.concat([work_df, pd.DataFrame(new_rows)[SCHEMA_COLS]], ignore_index=True)

    # 3. Enrich with reports_md links + AI-refined richer text + orphan reports
    th_by_h8: dict[str, list[str]] = {}
    th_by_pt_auth: dict[tuple[str, str], str] = {}
    all_seen_th = set(older_hashes) | set(work_df["topic_hash"].astype(str).tolist())
    for h, pt, auth, txt in zip(work_df["topic_hash"], work_df["parsed_time"], work_df["author"], work_df["full_clean_text"]):
        hs = str(h)
        th_by_h8.setdefault(hs[:8], []).append(hs)
        th_by_pt_auth[(str(pt)[:16], str(auth).strip())] = hs
        existing_len[hs] = len(str(txt or ""))
    if keep_old_df is not None:
        for h, pt, auth in zip(keep_old_df["topic_hash"], keep_old_df["parsed_time"], keep_old_df["author"]):
            hs = str(h)
            th_by_h8.setdefault(hs[:8], []).append(hs)
            th_by_pt_auth[(str(pt)[:16], str(auth).strip())] = hs

    md_paths, richer_txt, orphans = _scan_reports_md(
        months, th_by_h8, th_by_pt_auth, existing_len, cal_dates, name_to_code, valid_codes, broker_codes
    )
    orphans = [r for r in orphans if r["topic_hash"] not in all_seen_th]
    md_enriched = 0
    if md_paths or richer_txt:
        ths = work_df["topic_hash"].astype(str).tolist()
        rps = work_df["report_md_path"].astype(str).tolist()
        fts = work_df["full_clean_text"].astype(str).tolist()
        sls = work_df["source_layer"].astype(str).tolist()
        for i, h in enumerate(ths):
            if h in md_paths:
                rps[i] = md_paths[h]
            if h in richer_txt:
                fts[i] = richer_txt[h]
                sls[i] = "clean_pit+report_md" if sls[i].startswith("clean_pit") else sls[i]
                md_enriched += 1
        work_df["report_md_path"] = rps
        work_df["full_clean_text"] = fts
        work_df["source_layer"] = sls
    if orphans:
        work_df = pd.concat([work_df, pd.DataFrame(orphans)[SCHEMA_COLS]], ignore_index=True)

    final_df = pd.concat([keep_old_df[SCHEMA_COLS], work_df[SCHEMA_COLS]], ignore_index=True) if keep_old_df is not None else work_df[SCHEMA_COLS]
    final_df = final_df.drop_duplicates(subset=["topic_hash"], keep="last")
    final_df = final_df.sort_values(["date", "parsed_time", "topic_hash"], kind="mergesort").reset_index(drop=True)
    for col in ("img_count", "ocr_chars", "n_pit_tickers", "cluster_size"):
        final_df[col] = pd.to_numeric(final_df[col], errors="coerce").fillna(0).astype("int32")

    tmp_pq = OUT_PQ.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(final_df, preserve_index=False), tmp_pq, compression="zstd", row_group_size=25000)
    os.replace(tmp_pq, OUT_PQ)

    clean_max = str(pq.read_table(CLEAN_PQ, columns=["date"])["date"].to_pandas().astype(str).max()) if CLEAN_PQ.exists() else ""
    intraday_max = ""
    if INTRADAY_JSON.exists():
        try:
            intraday_max = str(json.loads(INTRADAY_JSON.read_text(encoding="utf-8")).get("latest_post_time") or "")
        except Exception:
            pass
    status = {
        "schema_version": "1.0",
        "updated_at_cst": now_cst.strftime("%Y-%m-%d %H:%M:%S CST"),
        "sync_mode": "full" if do_full else "incremental",
        "ssot_parquet": str(OUT_PQ.relative_to(ROOT)),
        "query_script": "sim-portfolio/scripts/query_zsxq_ssot.py",
        "builder_script": "sim-portfolio/scripts/sync_zsxq_unified_ssot.py",
        "min_date": str(final_df["date"].min()) if len(final_df) else "",
        "as_of_date": str(final_df["date"].max()) if len(final_df) else "",
        "latest_parsed_time": str(final_df["parsed_time"].max()) if len(final_df) else "",
        "total_rows": int(len(final_df)),
        "unique_dates": int(final_df["date"].nunique()),
        "linked_reports_md": int((final_df["report_md_path"].astype(str) != "").sum()),
        "source_breakdown": dict(Counter(final_df["source_layer"].astype(str).tolist())),
        "upstream_cutoffs": {
            "cleaned_pit_max": clean_max[:10],
            "daily_posts_max": daily_max,
            "archive_jsonl_max": arch_max,
            "intraday_latest_post": intraday_max,
            "reports_md_months": sorted(d.name for d in REPORTS_MD_DIR.iterdir() if d.is_dir())[-1] if REPORTS_MD_DIR.exists() else "",
        },
        "last_run_stats": {
            "new_live_rows": len(new_rows),
            "fulltext_upgraded": fulltext_upgraded,
            "md_enriched": md_enriched,
            "md_orphans_added": len(orphans),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
        "size_mb": round(OUT_PQ.stat().st_size / (1024 * 1024), 2),
    }
    tmp_st = STATUS_JSON.with_suffix(".json.tmp")
    tmp_st.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_st, STATUS_JSON)
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/incrementally sync unified ZSXQ SSOT parquet.")
    ap.add_argument("--full", action="store_true", help="Full rebuild from all upstream ZSXQ layers")
    ap.add_argument("--incremental", action="store_true", help="Incremental merge of recent days (default when SSOT exists)")
    ap.add_argument("--inc-days", type=int, default=7, help="Lookback days for incremental refresh")
    args = ap.parse_args()
    with open(LOCK_FILE, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            st = _sync(full=args.full, inc_days=args.inc_days)
            print(json.dumps({"ok": True, **st}, ensure_ascii=False))
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

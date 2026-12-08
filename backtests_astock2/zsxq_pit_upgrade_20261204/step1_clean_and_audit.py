#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1: Deep cleaning, PIT calendar audit, ticker noise removal, 24h near-duplicate dedup, and quality audit."""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zsxq_common as zc  # noqa: E402


def _extract_code6_set(text: str) -> set[str]:
    return set(zc.RE_CODE6_ANY.findall(text or ""))


_CAL_MAX = "2099-12-31"
_CAL_PREV = "2026-12-03"


def _clean_row_tickers(
    raw_tickers: str,
    raw_names: str,
    full_text: str,
    stripped_text: str,
    uni: dict[str, tuple[str, str, str]],
    broker_codes: set[str],
    eod_dt: str,
    is_risk_table: bool,
) -> tuple[list[str], list[str], list[str], dict[str, int]]:
    stats = {"raw": 0, "invalid": 0, "blacklist": 0, "broker_fp": 0, "pre_ipo": 0}
    if not raw_tickers:
        return [], [], [], stats
    tks = raw_tickers.split(",")
    nms = raw_names.split(",") if raw_names else [""] * len(tks)
    lit_codes = _extract_code6_set(full_text)
    clean_all: list[str] = []
    pit_listed: list[str] = []
    risk_tks: list[str] = []
    # For 避雷针 OCR tables, isolate risk section before unrelated macro news
    risk_sec = full_text
    if is_risk_table:
        m_cut = re.search(r'\n(?:国际油价|美股|美联储|全球GDP|早盘|大盘)', full_text)
        if m_cut and m_cut.start() > 40:
            risk_sec = full_text[:m_cut.start()]
    for c_raw, nm_raw in zip(tks, nms):
        c6 = c_raw.strip().zfill(6) if c_raw.strip() else ""
        if not c6:
            continue
        stats["raw"] += 1
        if c6 not in uni:
            stats["invalid"] += 1
            continue
        u_nm, first_dt, last_dt = uni[c6]
        eff_last = max(last_dt, _CAL_MAX) if last_dt >= _CAL_PREV else last_dt
        nm_chk = (nm_raw or u_nm).strip()
        if c6 in zc.HARD_BLACKLIST_CODES:
            if c6 not in lit_codes:
                stats["blacklist"] += 1
                continue
        elif c6 in broker_codes or c6 in zc.DATA_VENDOR_CODES:
            if c6 not in lit_codes and (not nm_chk or nm_chk not in stripped_text):
                stats["broker_fp"] += 1
                continue
        clean_all.append(c6)
        if first_dt <= eod_dt <= eff_last:
            pit_listed.append(c6)
            if not is_risk_table or (c6 in risk_sec or (nm_chk and nm_chk in risk_sec)):
                risk_tks.append(c6)
        else:
            stats["pre_ipo"] += 1
    return clean_all, pit_listed, risk_tks, stats


def _shingle_jaccard(a: str, b: str, k: int = 4) -> float:
    if len(a) < k or len(b) < k:
        return 1.0 if a == b else 0.0
    sa = {a[i:i + k] for i in range(0, min(len(a), 200) - k + 1)}
    sb = {b[i:i + k] for i in range(0, min(len(b), 200) - k + 1)}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def deduplicate_24h(
    df: pd.DataFrame,
    norm_texts: list[str],
    simhashes: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """24-hour sliding window near-duplicate clustering using exact prefix40 + 8-band SimHash LSH."""
    n = len(df)
    epochs = pd.to_datetime(df["parsed_time"], errors="coerce").astype("int64").to_numpy() // 1_000_000_000
    order = np.argsort(epochs, kind="mergesort")
    cluster_id = np.arange(n, dtype=np.int32)
    is_head = np.ones(n, dtype=bool)
    cluster_size = np.ones(n, dtype=np.int32)
    is_valid = (~df["is_empty_or_ad"].to_numpy()) & (~df["is_recap"].to_numpy())

    prefix_map: dict[str, deque[int]] = defaultdict(deque)
    bands: list[dict[int, deque[int]]] = [defaultdict(deque) for _ in range(8)]
    active_q: deque[tuple[int, int, str, list[int]]] = deque()
    counts: Counter[int] = Counter()

    for idx in order:
        if not is_valid[idx]:
            cluster_id[idx] = -1
            is_head[idx] = False
            cluster_size[idx] = 0
            continue
        t_now = int(epochs[idx])
        while active_q and t_now - active_q[0][0] > 86400:
            _, old_i, old_p, old_bs = active_q.popleft()
            if old_p and prefix_map[old_p] and prefix_map[old_p][0] == old_i:
                prefix_map[old_p].popleft()
            for bi, bv in enumerate(old_bs):
                if bands[bi][bv] and bands[bi][bv][0] == old_i:
                    bands[bi][bv].popleft()

        nt = norm_texts[idx]
        sh = simhashes[idx]
        p40 = nt[:40] if len(nt) >= 16 else ""
        bvals = [(sh >> (bi * 8)) & 0xFF for bi in range(8)]
        matched_head = -1

        if p40 and prefix_map[p40]:
            matched_head = cluster_id[prefix_map[p40][-1]]
        elif len(nt) >= 24:
            cands: set[int] = set()
            for bi, bv in enumerate(bvals):
                cands.update(bands[bi][bv])
            for c_idx in cands:
                dist = (sh ^ simhashes[c_idx]).bit_count()
                if dist <= 4 or (dist <= 8 and _shingle_jaccard(nt, norm_texts[c_idx]) >= 0.60):
                    matched_head = cluster_id[c_idx]
                    break

        if matched_head >= 0:
            cluster_id[idx] = matched_head
            is_head[idx] = False
        else:
            cluster_id[idx] = idx
            is_head[idx] = True

        counts[int(cluster_id[idx])] += 1
        if p40:
            prefix_map[p40].append(idx)
        if len(nt) >= 24:
            for bi, bv in enumerate(bvals):
                bands[bi][bv].append(idx)
        active_q.append((t_now, idx, p40, bvals))

    for i in range(n):
        cid = int(cluster_id[i])
        if cid >= 0:
            cluster_size[i] = counts[cid]
    return cluster_id, is_head, cluster_size


def main() -> int:
    t0 = time.time()
    zc.WORK_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(zc.COLD_ZSXQ)
    global _CAL_MAX, _CAL_PREV
    cal_dates = zc.load_trading_calendar("")
    _CAL_MAX = cal_dates[-1]
    _CAL_PREV = cal_dates[-2] if len(cal_dates) >= 2 else cal_dates[-1]
    uni, broker_codes = zc.load_pit_stock_universe()

    sb_new, next_new, eod_new, pre_new = zc.assign_pit_buckets(
        df["date"].astype(str).tolist(), df["parsed_time"].astype(str).tolist(), cal_dates
    )
    sb_mismatch = int((df["session_bucket"].astype(str) != pd.Series(sb_new)).sum())
    next_mismatch = int((df["next_open_trade_date"].astype(str) != pd.Series(next_new)).sum())
    df["clean_session_bucket"] = sb_new
    df["clean_next_open_trade_date"] = next_new
    df["eod_trade_date"] = eod_new
    df["preopen_trade_date"] = pre_new

    orig_dec = [zc.decode_zsxq_text(x) for x in df["orig_text"].astype(str)]
    ocr_dec = [zc.decode_zsxq_text(x) for x in df["ocr_text"].astype(str)]
    cln_dec = [zc.decode_zsxq_text(x) for x in df["clean_text"].astype(str)]
    fnames = df["file_names"].fillna("").astype(str).tolist()

    full_texts, stripped_texts, norm_texts = [], [], []
    is_empty_ad, is_recap, is_ph, is_oc, is_pol, is_rk = [], [], [], [], [], []
    tk_all_list, tk_pit_list, tk_risk_list, n_pit_list = [], [], [], []
    tk_totals = {"raw": 0, "invalid": 0, "blacklist": 0, "broker_fp": 0, "pre_ipo": 0}

    for i in range(len(df)):
        base = cln_dec[i] if cln_dec[i] else orig_dec[i]
        ocr_s = ocr_dec[i]
        fn_s = fnames[i]
        parts = [p for p in (base, (ocr_s if not cln_dec[i] else ""), fn_s) if p and p != "「图片」"]
        ft = "\n".join(parts).strip()
        st = zc.strip_broker_and_sources(ft)
        full_texts.append(ft[:3500])
        stripped_texts.append(st[:3500])

        nt_src = st if len(zc.RE_NORM_STRIP.sub("", st)) >= 12 else ft
        nt = zc.RE_NORM_STRIP.sub("", nt_src)[:240]
        norm_texts.append(nt)

        empty_flag = (len(nt) < 4 and not fn_s) or bool(zc.RE_AD_SPAM.search(ft) and len(nt) < 120)
        cat = str(df["category"].iat[i])
        recap_head = f"{base[:180]}\n{ocr_s[:120]}"
        recap_flag = (cat == "盘面复盘") or bool(zc.RE_RECAP_HEAD.search(recap_head))
        is_empty_ad.append(empty_flag)
        is_recap.append(recap_flag)

        sent = str(df["sentiment"].iat[i])
        rk_tbl = ("避雷针" in ft) or (orig_dec[i].strip() == "今日避雷")
        ft_no_disc = re.split(r"(?:\n|\s)(?:【?风险提示】?[:：]?|免责声明[:：]?)", ft, maxsplit=1)[0]
        rk_hit = bool(zc.RE_STOCK_RISK.search(ft_no_disc))
        rk_head = bool(zc.RE_STOCK_RISK.search(ft_no_disc[:250]))
        macro_only = bool(zc.RE_MACRO_RISK_ONLY.search(ft_no_disc)) and not rk_head and not rk_tbl
        rk_qual = (sent in ("risk_alert", "bearish")) or rk_tbl or (sent == "neutral" and rk_head)
        rk_flag = (not empty_flag) and (not recap_flag) and rk_hit and rk_qual and (not macro_only)

        st_no_neg = zc._RE_NEG_HIKE.sub(" ", st)
        ph_flag = (not empty_flag) and (not recap_flag) and (
            (cat == "涨价缺货" and not zc._RE_NEG_HIKE.search(st)) or bool(zc.RE_PRICE_HIKE.search(st_no_neg))
        )
        oc_flag = (not empty_flag) and (not recap_flag) and (
            (cat == "订单催化") or bool(zc.RE_ORDER_CAT.search(st))
        )
        pol_flag = (not empty_flag) and (not recap_flag) and (cat == "政策宏观")
        is_ph.append(ph_flag); is_oc.append(oc_flag); is_pol.append(pol_flag); is_rk.append(rk_flag)

        c_all, c_pit, c_rk, st_d = _clean_row_tickers(
            str(df["tickers"].iat[i]), str(df["ticker_names"].iat[i]),
            ft, st, uni, broker_codes, eod_new[i], rk_tbl,
        )
        for k, v in st_d.items():
            tk_totals[k] += v
        tk_all_list.append(",".join(c_all))
        tk_pit_list.append(",".join(c_pit))
        tk_risk_list.append(",".join(c_rk) if rk_flag else "")
        n_pit_list.append(len(c_pit))

    df["full_clean_text"] = full_texts
    df["stripped_text"] = stripped_texts
    df["is_empty_or_ad"] = is_empty_ad
    df["is_recap"] = is_recap
    df["is_price_hike"] = is_ph
    df["is_order_cat"] = is_oc
    df["is_policy_macro"] = is_pol
    df["is_stock_risk"] = is_rk
    df["clean_tickers"] = tk_all_list
    df["pit_listed_tickers"] = tk_pit_list
    df["risk_tickers"] = tk_risk_list
    df["n_pit_tickers"] = np.array(n_pit_list, dtype=np.int32)

    df["has_file_report"] = [bool(zc.RE_FILE_EXT.search(x)) for x in fnames]
    df["is_minutes"] = df["author"].isin(zc.MINUTES_AUTHORS) & (~df["is_recap"]) & (~df["is_empty_or_ad"])
    df["is_broker_report"] = (df["author"].isin(zc.REPORT_AUTHORS) | df["has_file_report"]) & (~df["is_recap"]) & (~df["is_empty_or_ad"])
    df["is_flash"] = df["author"].isin(zc.FLASH_AUTHORS) & (~df["has_file_report"]) & (~df["is_recap"]) & (~df["is_empty_or_ad"])
    df["is_ocr_dense"] = df["has_image"].to_numpy(bool) & (df["ocr_chars"].to_numpy(np.int64) >= 100) & (~df["is_recap"]) & (~df["is_empty_or_ad"])

    print(f"[Step1] text & tickers cleaned in {time.time()-t0:.1f}s, computing batch_simhash64...", flush=True)
    simhashes = zc.batch_simhash64(norm_texts)
    print(f"[Step1] simhash done at {time.time()-t0:.1f}s, deduplicating 24h...", flush=True)
    cid, is_hd, csz = deduplicate_24h(df, norm_texts, simhashes)
    df["dedup_cluster_id"] = cid
    df["is_cluster_head"] = is_hd
    df["cluster_size"] = csz

    keep_cols = [
        "topic_hash", "date", "parsed_time", "session_bucket", "next_open_trade_date",
        "clean_session_bucket", "clean_next_open_trade_date", "eod_trade_date", "preopen_trade_date",
        "author", "has_image", "img_count", "ocr_chars", "file_names", "has_file_report",
        "category", "sentiment", "is_text_report", "ai_refined",
        "is_empty_or_ad", "is_recap", "is_minutes", "is_broker_report", "is_flash", "is_ocr_dense",
        "is_price_hike", "is_order_cat", "is_policy_macro", "is_stock_risk",
        "clean_tickers", "pit_listed_tickers", "risk_tickers", "n_pit_tickers",
        "dedup_cluster_id", "is_cluster_head", "cluster_size", "full_clean_text", "stripped_text",
    ]
    out_pq = zc.WORK_DIR / "_cleaned_zsxq_pit.parquet"
    df[keep_cols].to_parquet(out_pq, index=False, compression="zstd")

    valid_n = int((~df["is_empty_or_ad"] & ~df["is_recap"]).sum())
    indep_n = int(df["is_cluster_head"].sum())
    audit = {
        "total_rows": int(len(df)),
        "trading_days_in_zsxq": int(df["clean_next_open_trade_date"].nunique()),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "timestamp_audit": {"session_bucket_mismatch": sb_mismatch, "next_open_trade_date_mismatch": next_mismatch},
        "quality_counts": {
            "empty_or_ad": int(df["is_empty_or_ad"].sum()),
            "recap_excluded": int(df["is_recap"].sum()),
            "valid_signal_posts": valid_n,
            "indep_24h_clusters": indep_n,
            "overall_repeat_ratio": round(valid_n / max(indep_n, 1), 3),
        },
        "channel_counts": {
            "minutes": int(df["is_minutes"].sum()),
            "broker_report": int(df["is_broker_report"].sum()),
            "flash": int(df["is_flash"].sum()),
            "ocr_dense": int(df["is_ocr_dense"].sum()),
            "file_report": int(df["has_file_report"].sum()),
        },
        "event_counts": {
            "price_hike": int(df["is_price_hike"].sum()),
            "order_cat": int(df["is_order_cat"].sum()),
            "policy_macro": int(df["is_policy_macro"].sum()),
            "stock_risk_strict": int(df["is_stock_risk"].sum()),
            "raw_category_risk": int((df["category"] == "避雷风险").sum()),
        },
        "ticker_audit": tk_totals,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (zc.WORK_DIR / "step1_data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

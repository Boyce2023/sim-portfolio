"""W0-2 Track B & C Builder: PIT concepts + live snapshot isolation + audit."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import sqlite3
import time
import pandas as pd
from http_pool import RateLimiter, fetch_json, get_rss_mb
from build_w0_2_mainop_pit import build_mainop_pit

DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
KPL_FILES = [
    os.path.join(DATA_DIR, "kpl_plates_2016_2021.jsonl"),
    os.path.join(DATA_DIR, "kpl_plates_2018_2026_merged.jsonl"),
]
XUEQIU_PATH = os.path.join(DATA_DIR, "xueqiu_concepts_daily/2026-11-11.json")
IR_QA_DB = os.path.join(DATA_DIR, "cninfo_ir_qa_5y_pit.db")
REPORTS_PARQUET = os.path.join(DATA_DIR, "a_broker_reports_5y_pit.parquet")
DC_LIMITER = RateLimiter(min_interval_sec=0.06)
KPL_EXCLUDE_RE = re.compile(r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券")


def build_kpl_concept_pit() -> tuple[pd.DataFrame, set[str], dict]:
    """Chronologically scan KPL plate logs to derive strict first-added concept PIT records."""
    by_date: dict[str, list[dict]] = {}
    for fp in KPL_FILES:
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                dt = str(obj.get("date") or "")[:10]
                if dt and dt not in by_date:
                    by_date[dt] = obj.get("plates") or []

    sorted_dates = sorted(by_date.keys())
    plate_first_seen: dict[str, str] = {}
    pair_stats: dict[tuple[str, str], list] = {}

    for dt in sorted_dates:
        for p in by_date[dt]:
            pname = str(p.get("plate") or "").strip()
            if not pname:
                continue
            if pname not in plate_first_seen:
                plate_first_seen[pname] = dt
            for stk in (p.get("stocks") or []):
                if not stk:
                    continue
                raw_code = str(stk[0]).strip()
                if not raw_code or not raw_code.isdigit():
                    continue
                code = raw_code.zfill(6)
                if not code.startswith(("60", "00", "30", "68", "92", "43", "83", "87")):
                    continue
                sname = str(stk[1]).strip() if len(stk) > 1 else ""
                key = (code, pname)
                st = pair_stats.get(key)
                if st is None:
                    pair_stats[key] = [sname, dt, dt, 1]
                else:
                    if sname:
                        st[0] = sname
                    st[2] = dt
                    st[3] += 1

    rows = []
    clean_plates = set()
    for (code, pname), (sname, fdt, ldt, cnt) in pair_stats.items():
        p_birth = plate_first_seen[pname]
        emerging_yr = (fdt[:4] == p_birth[:4])
        if len(pname) >= 2 and not KPL_EXCLUDE_RE.search(pname):
            clean_plates.add(pname)
        rows.append({
            "record_type": "KPL_CONCEPT_FIRST_ADD_PIT",
            "pit_avail_date": fdt,
            "report_date": fdt,
            "notice_date_imputed": 0,
            "code": code,
            "name": sname,
            "item_name": pname,
            "revenue_pct": float("nan"),
            "gross_margin": float("nan"),
            "revenue_amt": float("nan"),
            "profit_amt": float("nan"),
            "mainop_type": "kpl",
            "first_seen_date": fdt,
            "last_seen_date": ldt,
            "total_appear_days": int(cnt),
            "is_emerging_year_add": bool(emerging_yr),
            "detail_text": f"plate_birth={p_birth}|first={fdt}|last={ldt}|days={cnt}|emerging_yr={int(emerging_yr)}",
        })
    df = pd.DataFrame(rows).sort_values(["pit_avail_date", "code", "item_name"]).reset_index(drop=True)
    meta = {
        "kpl_trading_days": len(sorted_dates),
        "date_min": sorted_dates[0] if sorted_dates else None,
        "date_max": sorted_dates[-1] if sorted_dates else None,
        "unique_plates": len(plate_first_seen),
        "unique_stocks": int(df["code"].nunique()) if not df.empty else 0,
        "pair_rows": len(df),
        "emerging_year_add_rows": int(df["is_emerging_year_add"].sum()) if not df.empty else 0,
    }
    return df, clean_plates, meta


def build_ir_report_concept_mentions(clean_plates: set[str]) -> tuple[pd.DataFrame, dict]:
    """Extract earliest PIT concept mentions from W0-1 broker reports + cninfo IR Q&A."""
    terms = sorted([p for p in clean_plates if len(p) >= 3], key=len, reverse=True)
    if not terms:
        return pd.DataFrame(), {"rows": 0}
    cjk_terms = [t for t in terms if not t.isascii()]
    ascii_terms = [t for t in terms if t.isascii()]
    ascii_pat = re.compile("|".join(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])" for t in ascii_terms)) if ascii_terms else None
    first_hit: dict[tuple[str, str], tuple[str, str, str]] = {}
    ashare_pfx = ("60", "00", "30", "68", "92", "43", "83", "87")

    def _scan_text(dt: str, code: str, sname: str, txt: str, src: str) -> None:
        if not txt:
            return
        for t in cjk_terms:
            if (code, t) not in first_hit and t in txt:
                first_hit[(code, t)] = (dt, sname, src)
        if ascii_pat is not None:
            for m in set(ascii_pat.findall(txt)):
                if (code, m) not in first_hit:
                    first_hit[(code, m)] = (dt, sname, src)

    if os.path.exists(REPORTS_PARQUET):
        rep = pd.read_parquet(REPORTS_PARQUET, columns=["publish_date", "code", "name", "title"])
        rep = rep[(rep["code"].str.len() == 6) & rep["code"].str.startswith(ashare_pfx)].sort_values("publish_date")
        for pdate, code, name, title in zip(rep["publish_date"], rep["code"], rep["name"], rep["title"]):
            if isinstance(title, str):
                _scan_text(pdate, code, name, title, "broker_report")

    if os.path.exists(IR_QA_DB):
        conn = sqlite3.connect(IR_QA_DB)
        cur = conn.execute("SELECT trade_date_avail, sec_code, sec_name, title, full_text FROM ir_qa ORDER BY trade_date_avail ASC")
        for dt, code, sname, title, ftxt in cur:
            code_s = str(code or "").strip().zfill(6)
            if not (code_s.isdigit() and code_s.startswith(ashare_pfx)):
                continue
            dt_s = str(dt)[:10]
            sname_s = str(sname or "").strip()
            txt = f"{title or ''} {ftxt or ''}"
            for t in cjk_terms:
                if t in txt:
                    prev = first_hit.get((code_s, t))
                    if prev is None or dt_s < prev[0]:
                        first_hit[(code_s, t)] = (dt_s, sname_s, "cninfo_ir_qa")
            if ascii_pat is not None:
                for m in set(ascii_pat.findall(txt)):
                    prev = first_hit.get((code_s, m))
                    if prev is None or dt_s < prev[0]:
                        first_hit[(code_s, m)] = (dt_s, sname_s, "cninfo_ir_qa")
        conn.close()

    rows = [
        {
            "record_type": "IR_REPORT_CONCEPT_MENTION_PIT",
            "pit_avail_date": dt,
            "report_date": dt,
            "notice_date_imputed": 0,
            "code": code,
            "name": sname,
            "item_name": term,
            "revenue_pct": float("nan"),
            "gross_margin": float("nan"),
            "revenue_amt": float("nan"),
            "profit_amt": float("nan"),
            "mainop_type": src,
            "first_seen_date": dt,
            "last_seen_date": dt,
            "total_appear_days": 1,
            "is_emerging_year_add": False,
            "detail_text": f"src={src}|first_mention={dt}",
        }
        for (code, term), (dt, sname, src) in first_hit.items()
    ]
    df = pd.DataFrame(rows).sort_values(["pit_avail_date", "code", "item_name"]).reset_index(drop=True)
    return df, {"rows": len(df), "unique_stocks": int(df["code"].nunique()) if not df.empty else 0, "terms_scanned": len(terms)}


def build_live_snapshot() -> tuple[pd.DataFrame, dict]:
    """Fetch RPT_F10_CORETHEME_BOARDTYPE and fuse with cleaned Xueqiu concept index (physically isolated)."""
    cols = "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,BOARD_CODE,BOARD_NAME,SELECTED_BOARD_REASON,IS_PRECISE,BOARD_RANK,NEW_BOARD_CODE,DERIVE_BOARD_CODE"
    p1 = {"reportName": "RPT_F10_CORETHEME_BOARDTYPE", "columns": cols, "pageSize": 500, "pageNumber": 1, "source": "WEB", "client": "WEB"}
    d1 = fetch_json(DATACENTER_URL, p1, limiter=DC_LIMITER)
    res = d1.get("result") or {}
    count = int(res.get("count") or 0)
    rows = list(res.get("data") or [])
    pages = max(1, math.ceil(count / 500))
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(fetch_json, DATACENTER_URL, {**p1, "pageNumber": pg}, 20.0, 5, DC_LIMITER) for pg in range(2, pages + 1)]
        for fut in as_completed(futs):
            rows.extend((fut.result().get("result") or {}).get("data") or [])

    df = pd.DataFrame(rows)
    df["secucode"] = df["SECUCODE"].astype(str).str.strip()
    df["code"] = df["SECURITY_CODE"].astype(str).str.strip().str.zfill(6)
    ashare_pfx = ("60", "00", "30", "68", "92", "43", "83", "87")
    df = df[df["secucode"].str.endswith((".SH", ".SZ", ".BJ")) & df["code"].str.isdigit() & df["code"].str.startswith(ashare_pfx)].copy()
    df["name"] = df["SECURITY_NAME_ABBR"].astype(str).str.strip()
    df["board_name"] = df["BOARD_NAME"].astype(str).str.strip()
    df["board_key"] = df["board_name"].str.lower()
    df = df.drop_duplicates(subset=["code", "board_name"], keep="first").reset_index(drop=True)

    with open(XUEQIU_PATH, "r", encoding="utf-8") as f:
        xd = json.load(f).get("data") or {}
    concepts_dict = {str(k).strip().lower(): v for k, v in (xd.get("concepts") or {}).items()}
    judged = {str(k).strip().lower(): v for k, v in (xd.get("judged") or {}).items() if isinstance(v, dict)}
    judged.update({str(k).strip().lower(): v for k, v in (xd.get("judged_v2") or {}).items() if isinstance(v, dict)})

    xq_matched, xq_field, xq_what, xq_since, xq_cnt, xq_cls = [], [], [], [], [], []
    for bk in df["board_key"]:
        cobj = concepts_dict.get(bk)
        jobj = judged.get(bk)
        cls_val = (jobj or {}).get("c", "")
        xq_matched.append(cobj is not None or jobj is not None)
        xq_field.append((cobj or {}).get("field", ""))
        xq_what.append((cobj or {}).get("what", ""))
        xq_since.append((cobj or {}).get("since", ""))
        xq_cnt.append(int((cobj or {}).get("count") or 0))
        xq_cls.append(cls_val)

    out = pd.DataFrame({
        "secucode": df["secucode"],
        "code": df["code"],
        "name": df["name"],
        "board_code": df["BOARD_CODE"].astype(str).str.strip(),
        "new_board_code": df["NEW_BOARD_CODE"].astype(str).str.strip(),
        "board_name": df["board_name"],
        "is_precise": df["IS_PRECISE"].astype(str).str.strip() == "1",
        "board_rank": pd.to_numeric(df["BOARD_RANK"], errors="coerce"),
        "selected_board_reason": df["SELECTED_BOARD_REASON"].fillna("").astype(str).str.strip(),
        "xq_matched": xq_matched,
        "xq_field": xq_field,
        "xq_what": xq_what,
        "xq_since": xq_since,
        "xq_count": xq_cnt,
        "xq_judged_class": xq_cls,
        "xq_is_clean_concept": [c != "noise" for c in xq_cls],
        "snapshot_date": "2026-11-27",
        "is_live_snapshot_only": True,
    })
    meta = {
        "api_count": count,
        "snapshot_rows": len(out),
        "unique_stocks": int(out["code"].nunique()),
        "unique_boards": int(out["board_name"].nunique()),
        "is_precise_rows": int(out["is_precise"].sum()),
        "reason_nonempty_rows": int((out["selected_board_reason"] != "").sum()),
        "xq_matched_rows": int(out["xq_matched"].sum()),
        "xq_clean_concepts_total": sum(1 for v in judged.values() if v.get("c") != "noise"),
        "is_live_snapshot_only_all_true": bool(out["is_live_snapshot_only"].all()),
    }
    return out, meta


def main() -> None:
    t0 = time.time()
    df_mainop, meta_a = build_mainop_pit(use_cache=True)
    df_kpl, clean_plates, meta_b1 = build_kpl_concept_pit()
    df_mentions, meta_b2 = build_ir_report_concept_mentions(clean_plates)
    pit_df = pd.concat([df_mainop, df_kpl, df_mentions], ignore_index=True)
    pit_df["notice_date_imputed"] = pit_df["notice_date_imputed"].astype("int8")
    pit_df["total_appear_days"] = pit_df["total_appear_days"].astype("int32")
    pit_path = os.path.join(DATA_DIR, "a_concept_business_pit.parquet")
    pit_df.to_parquet(pit_path, index=False, compression="zstd")

    snap_df, meta_c = build_live_snapshot()
    snap_path = os.path.join(DATA_DIR, "a_concept_live_snapshot_20261127.parquet")
    snap_df.to_parquet(snap_path, index=False, compression="zstd")

    audit = {
        "pit_isolation_declaration": "STRICT PIT: a_concept_business_pit.parquet contains ONLY historical PIT records (MAINOP with NOTICE_DATE, KPL first_seen_date, IR/Report first_mention_date). a_concept_live_snapshot_20261127.parquet has is_live_snapshot_only=True and MUST NEVER be backfilled onto 2021-2025.",
        "pit_table": {
            "path": pit_path,
            "total_rows": len(pit_df),
            "unique_stocks": int(pit_df["code"].nunique()),
            "record_type_counts": {str(k): int(v) for k, v in pit_df["record_type"].value_counts().items()},
            "track_a_mainop": meta_a,
            "track_b1_kpl": meta_b1,
            "track_b2_ir_report_mentions": meta_b2,
        },
        "live_snapshot_table": {"path": snap_path, **meta_c},
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": round(get_rss_mb(), 2),
    }
    with open(os.path.join(DATA_DIR, "a_concept_business_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[W0-2] DONE pit={len(pit_df)} snap={len(snap_df)} time={audit['elapsed_sec']}s rss={audit['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()

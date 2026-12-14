#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_10src_core_pool_parity.py — 细层 10 源核心池 vs 粗中层主线真源一致性与洁净度硬巡检（只读）。"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
_LATEST_L3 = SIM / "data/mainline_master/l3_core_pools_latest.json"
FINE_POOL_JSON = _LATEST_L3 if _LATEST_L3.exists() else (SIM / "data/mainline_master/l3_9pt_audited_core_pools_20261214.json")
LIVE_MASTER_JSON = SIM / "data/mainline_master/all_a_mainline_live_master.json"
ST_UNIVERSE_JSON = SIM / "data/st_universe.json"
FLOW_CHIP_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
CNINFO_DB = SIM / "data/cninfo_notices_5y_pit.db"
OUT_JSON = SIM / "data/mainline_master/core_pool_parity_audit.json"


def _load_fine_pool(path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]], int, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    l1_map = obj.get("l1_segments") or {}
    code_to_l1s: dict[str, set[str]] = defaultdict(set)
    code_to_l3s: dict[str, set[str]] = defaultdict(set)
    n_l3, total_entries = 0, 0
    for l1_name, segs in l1_map.items():
        if not isinstance(segs, list):
            continue
        for seg in segs:
            n_l3 += 1
            seg_name = str(seg.get("seg") or "")
            for c in seg.get("codes") or []:
                c6 = str(c).strip().zfill(6)
                code_to_l1s[c6].add(str(l1_name))
                code_to_l3s[c6].add(f"{l1_name}/{seg_name}")
                total_entries += 1
    return dict(code_to_l1s), dict(code_to_l3s), len(l1_map), n_l3


def _load_recent_flow_chip(codes: set[str]) -> tuple[str, dict[str, dict[str, Any]]]:
    d_col = pd.read_parquet(FLOW_CHIP_PQ, columns=["date"])["date"]
    dts = sorted(pd.to_datetime(d_col).dt.strftime("%Y-%m-%d").unique())
    latest_dt = dts[-1]
    cut_dt = dts[max(0, len(dts) - 20)]
    try:
        df = pd.read_parquet(
            FLOW_CHIP_PQ,
            columns=["date", "code6", "name", "is_st", "listed_days", "amt_yi"],
            filters=[("date", ">=", cut_dt)],
        )
    except Exception:
        df = pd.read_parquet(
            FLOW_CHIP_PQ,
            columns=["date", "code6", "name", "is_st", "listed_days", "amt_yi"],
            filters=[("date", ">=", pd.Timestamp(cut_dt))],
        )
    df["c6"] = df["code6"].astype(str).str.zfill(6)
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    sub = df[(df["dt"] >= cut_dt) & (df["c6"].isin(codes))].copy()
    med20 = sub.groupby("c6")["amt_yi"].median().to_dict()
    last_rows = sub.sort_values("dt").groupby("c6").tail(1)
    out: dict[str, dict[str, Any]] = {}
    for rr in last_rows.itertuples(index=False):
        out[rr.c6] = {
            "name": str(rr.name or ""),
            "last_dt": str(rr.dt),
            "is_st": bool(rr.is_st),
            "listed_days": int(rr.listed_days) if pd.notna(rr.listed_days) else -1,
            "med20_amt_yi": round(float(med20.get(rr.c6, 0.0) or 0.0), 3),
        }
    return latest_dt, out


def _load_recent_severe_notices(codes: set[str], latest_dt: str, lookback_days: int = 90) -> dict[str, list[str]]:
    if not CNINFO_DB.exists():
        return {}
    cut = (dt.date.fromisoformat(latest_dt) - dt.timedelta(days=lookback_days)).isoformat()
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT sec_code, substr(pub_datetime_cst, 1, 10), title FROM notices "
            "WHERE pub_datetime_cst >= ? AND ("
            "title LIKE '%立案告知书%' OR title LIKE '%中国证监会立案%' OR title LIKE '%退市风险警示%' "
            "OR title LIKE '%终止上市%' OR title LIKE '%面值退市%')",
            (cut,),
        ).fetchall()
    finally:
        con.close()
    hits: dict[str, list[str]] = defaultdict(list)
    for sc, pdt, ttl in rows:
        c6 = str(sc or "").strip().zfill(6)
        if c6 in codes:
            hits[c6].append(f"{pdt}:{str(ttl or '')[:60]}")
    return dict(hits)


def main() -> int:
    ap = argparse.ArgumentParser(description="10 源细层核心池 vs 粗中层主线真源一致性与洁净度巡检")
    ap.add_argument("--strict-p1", action="store_true", help="P1 洁净告警时返回退出码 1")
    ap.add_argument("--json", action="store_true", help="仅输出紧凑 JSON 摘要")
    args = ap.parse_args()

    t0 = time.time()
    code_to_l1s, code_to_l3s, n_l1, n_l3 = _load_fine_pool(FINE_POOL_JSON)
    fine_codes = set(code_to_l1s.keys())
    live_master = json.loads(LIVE_MASTER_JSON.read_text(encoding="utf-8")).get("stocks") or {}
    st_set = {str(x)[:6].zfill(6) for x in json.loads(ST_UNIVERSE_JSON.read_text(encoding="utf-8")).get("codes", [])}
    latest_dt, fc_map = _load_recent_flow_chip(fine_codes)
    sev_notices = _load_recent_severe_notices(fine_codes, latest_dt, lookback_days=90)

    matched_l1, cross_l1_drift, missing_in_master = 0, [], []
    drift_by_l1: dict[str, int] = defaultdict(int)
    p0_st_delist, p0_missing_daily = [], []
    p1_new_lt60, p1_low_liq, p1_severe_notice = [], [], []

    for c6 in sorted(fine_codes):
        fine_l1s = sorted(code_to_l1s[c6])
        fc = fc_map.get(c6)
        lm = live_master.get(c6)
        nm = (fc or {}).get("name") or (lm or {}).get("name") or ""
        if lm is None:
            missing_in_master.append({"code6": c6, "name": nm, "fine_l1s": fine_l1s})
        else:
            ml1 = str(lm.get("primary_l1_name") or "")
            if ml1 in code_to_l1s[c6]:
                matched_l1 += 1
            else:
                cross_l1_drift.append({"code6": c6, "name": nm, "fine_l1s": fine_l1s, "master_l1": ml1})
                drift_by_l1[f"{fine_l1s[0]} -> {ml1}"] += 1
        if fc is None:
            p0_missing_daily.append({"code6": c6, "name": nm, "fine_l1s": fine_l1s})
            continue
        is_st_flag = fc["is_st"] or (c6 in st_set) or ("ST" in nm.upper()) or ("退" in nm)
        if is_st_flag:
            p0_st_delist.append({"code6": c6, "name": nm, "fine_l1s": fine_l1s})
        if 0 <= fc["listed_days"] < 60:
            p1_new_lt60.append({"code6": c6, "name": nm, "listed_days": fc["listed_days"]})
        if fc["med20_amt_yi"] < 0.8:
            p1_low_liq.append({"code6": c6, "name": nm, "med20_amt_yi": fc["med20_amt_yi"]})
        if c6 in sev_notices:
            p1_severe_notice.append({"code6": c6, "name": nm, "fine_l1s": fine_l1s, "notices": sev_notices[c6][:3]})

    p0_total = len(p0_st_delist) + len(p0_missing_daily)
    p1_total = len(p1_new_lt60) + len(p1_low_liq) + len(p1_severe_notice)
    status = "FAIL_P0" if p0_total else ("WARN_P1" if p1_total else "OK")
    out = {
        "audited_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "status": status,
        "latest_trade_date": latest_dt,
        "fine_pool_file": str(FINE_POOL_JSON),
        "live_master_file": str(LIVE_MASTER_JSON),
        "fine_stats": {"l1_count": n_l1, "l3_count": n_l3, "unique_core_codes": len(fine_codes)},
        "parity_vs_live_master": {
            "matched_same_l1": matched_l1,
            "cross_l1_drift_count": len(cross_l1_drift),
            "missing_in_live_master_count": len(missing_in_master),
            "top_drift_pairs": sorted(drift_by_l1.items(), key=lambda x: -x[1])[:20],
            "cross_l1_drift_samples": cross_l1_drift[:50],
            "missing_in_live_master": missing_in_master[:30],
        },
        "hygiene_p0": {"count": p0_total, "st_or_delisted": p0_st_delist, "missing_from_flow_chip": p0_missing_daily},
        "hygiene_p1": {
            "count": p1_total,
            "listed_lt_60d": p1_new_lt60,
            "low_liq_med20_lt_0p8yi": p1_low_liq[:50],
            "low_liq_total_count": len(p1_low_liq),
            "recent_90d_severe_notices": p1_severe_notice,
        },
    }
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_JSON)
    summary = {
        "status": status, "latest_dt": latest_dt, "core_codes": len(fine_codes),
        "matched_l1": matched_l1, "cross_l1_drift": len(cross_l1_drift),
        "missing_master": len(missing_in_master), "p0_hygiene": p0_total,
        "p1_lt60d": len(p1_new_lt60), "p1_low_liq": len(p1_low_liq), "p1_severe_90d": len(p1_severe_notice),
        "elapsed_sec": out["elapsed_sec"],
    }
    print(json.dumps(summary, ensure_ascii=False) if args.json else f"[CORE_POOL_PARITY] {json.dumps(summary, ensure_ascii=False)}")
    if p0_total:
        return 2
    return 1 if (args.strict_p1 and p1_total) else 0


if __name__ == "__main__":
    raise SystemExit(main())

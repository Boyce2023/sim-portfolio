#!/opt/homebrew/bin/python3.13
"""Atomic read/upsert/query CLI for Buwen's shared fine-grained stock sub-sector KB."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
KB_PATH = REPO_ROOT / "sim-portfolio/data/stock_subsector_kb.json"
VOICE_LOG_DIR = REPO_ROOT / "sim-portfolio/data/voice_research_logs"
LOCK_PATH = KB_PATH.with_suffix(".lock")
_KB_CACHE: tuple[float, dict[str, Any]] | None = None
COMPACT_FIELDS = (
    "code6", "name", "theme_l1", "sub_link_l2", "core_2d_verdict", "market_core_tier",
    "up20_mean_ret", "up20_win_ex", "up20_ge5_cnt",
    "rob_ex_corr_5m", "rob_ex_corr_1m", "rob_max_20d_corr", "rob_peak_20d_date",
    "fin_totals", "revenue_note", "customers", "suppliers", "exact_part_work", "zsxq_verified_at",
)


def _now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _default_kb() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "updated_at": _now_str(),
        "owner": "Buwen (shared by astock2 / research / astock / astock3 / live_voice_web)",
        "usage_note": "细分子板块与物理部件活认知库：沉淀文字与语音研究结论，供全席题材细分检索，不直接改实盘参数。",
        "component_guides": {},
        "stocks": {},
    }


def load_kb() -> dict[str, Any]:
    if not KB_PATH.exists():
        return _default_kb()
    return json.loads(KB_PATH.read_text(encoding="utf-8"))


def _load_kb_readonly_cached() -> dict[str, Any]:
    global _KB_CACHE
    if not KB_PATH.exists():
        return _default_kb()
    mtime = KB_PATH.stat().st_mtime
    if _KB_CACHE is None or _KB_CACHE[0] != mtime:
        _KB_CACHE = (mtime, json.loads(KB_PATH.read_text(encoding="utf-8")))
    return _KB_CACHE[1]


def normalize_code6(code: str) -> str:
    m = re.search(r"(\d{6})", str(code or "").strip())
    if m:
        return m.group(1)
    digits = re.sub(r"\D+", "", str(code or "").strip())
    return digits[:6].zfill(6) if digits else ""


def lookup_stock_readonly(code: str, compact: bool = True) -> dict[str, Any] | None:
    """Fast O(1) read-only lookup by stock code (zero lock, zero write)."""
    code6 = normalize_code6(code)
    if not code6:
        return None
    rec = _load_kb_readonly_cached().get("stocks", {}).get(code6)
    if rec is None:
        return None
    if not compact:
        return dict(rec)
    return {k: rec.get(k) for k in COMPACT_FIELDS if k in rec}


def lookup_stocks_readonly(codes: list[str], compact: bool = True) -> dict[str, dict[str, Any] | None]:
    """Batch O(1) read-only lookup by stock codes for cross-seat callers (e.g. astock)."""
    stocks = _load_kb_readonly_cached().get("stocks", {})
    out: dict[str, dict[str, Any] | None] = {}
    for raw in codes:
        c6 = normalize_code6(raw)
        if not c6:
            continue
        rec = stocks.get(c6)
        if rec is None:
            out[c6] = None
        elif compact:
            out[c6] = {k: rec.get(k) for k in COMPACT_FIELDS if k in rec}
        else:
            out[c6] = dict(rec)
    return out


def format_oneline(rec: dict[str, Any] | None, code6: str = "") -> str:
    if not rec:
        return f"{code6} | NOT_IN_KB"
    c5 = rec.get("rob_ex_corr_5m")
    c1 = rec.get("rob_ex_corr_1m")
    pk = rec.get("rob_max_20d_corr")
    corr_s = f"5m={c5:.2f}/1m={c1:.2f}/pk20={pk:.2f}" if all(isinstance(x, (int, float)) for x in (c5, c1, pk)) else "corr=NA"
    part = str(rec.get("exact_part_work") or "").replace("\n", " ")[:70]
    return f"{rec.get('code6')} {rec.get('name','')} | {rec.get('sub_link_l2','')} | {rec.get('market_core_tier','')} | {corr_s} | {part}"


def _atomic_save(data: dict[str, Any]) -> None:
    KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOICE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = _now_str()
    tmp = KB_PATH.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, KB_PATH)


def upsert_stock(rec: dict[str, Any]) -> dict[str, Any]:
    code6 = str(rec.get("code6") or rec.get("code") or "").strip()[:6].zfill(6)
    if not code6.isdigit():
        raise ValueError(f"invalid code6: {code6}")
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        kb = load_kb()
        prev = kb["stocks"].get(code6, {})
        merged = {**prev, **{k: v for k, v in rec.items() if v not in (None, "")}, "code6": code6, "updated_at": _now_str()}
        if "buwen_notes" in rec and prev.get("buwen_notes") and rec["buwen_notes"] != prev["buwen_notes"]:
            notes = prev.get("note_history", [])
            notes.append({"at": prev.get("updated_at", ""), "note": prev["buwen_notes"]})
            merged["note_history"] = notes[-10:]
        kb["stocks"][code6] = merged
        _atomic_save(kb)
        fcntl.flock(lf, fcntl.LOCK_UN)
    return merged


def upsert_component(name: str, guide: dict[str, Any]) -> dict[str, Any]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        kb = load_kb()
        prev = kb["component_guides"].get(name, {})
        merged = {**prev, **guide, "name": name, "updated_at": _now_str()}
        kb["component_guides"][name] = merged
        _atomic_save(kb)
        fcntl.flock(lf, fcntl.LOCK_UN)
    return merged


def query_kb(keyword: str) -> dict[str, Any]:
    kb = load_kb()
    q = keyword.strip().lower()
    st_hits = [v for v in kb["stocks"].values() if q in json.dumps(v, ensure_ascii=False).lower()]
    cp_hits = [v for v in kb["component_guides"].values() if q in json.dumps(v, ensure_ascii=False).lower()]
    return {"query": keyword, "n_stocks": len(st_hits), "n_components": len(cp_hits), "components": cp_hits[:5], "stocks": st_hits[:12]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lookup", "query", "stats", "upsert-stock"))
    ap.add_argument("arg", nargs="?", default="")
    ap.add_argument("--full", action="store_true", help="Return full stock JSON record on lookup")
    ap.add_argument("--oneline", action="store_true", help="Return compact one-line summary per code on lookup")
    args = ap.parse_args()
    if args.cmd == "stats":
        d = _load_kb_readonly_cached()
        verified = sum(1 for v in d["stocks"].values() if v.get("zsxq_verified_at"))
        print(json.dumps({"stocks": len(d["stocks"]), "zsxq_verified": verified, "components": len(d["component_guides"]), "updated_at": d["updated_at"]}, ensure_ascii=False))
    elif args.cmd == "lookup":
        codes = [x.strip() for x in re.split(r"[,;\s]+", args.arg.strip()) if x.strip()]
        res = lookup_stocks_readonly(codes, compact=not args.full)
        if args.oneline:
            for c6, rec in res.items():
                print(format_oneline(rec, c6))
        elif len(codes) == 1:
            c6 = normalize_code6(codes[0])
            print(json.dumps(res.get(c6) or {"code6": c6, "found": False}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "query":
        print(json.dumps(query_kb(args.arg), ensure_ascii=False, indent=2))
    elif args.cmd == "upsert-stock":
        print(json.dumps(upsert_stock(json.loads(args.arg)), ensure_ascii=False))


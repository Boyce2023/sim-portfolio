#!/opt/homebrew/bin/python3.13
"""Zero-token deterministic US single/batch XBRL + V4 + price fact packer CLI.

Shares raw objective US facts across `pick`, `us`, and `research` via
`infra/isolated_cache_hub.py` (strictly `domain="us"`). Never touches A-share data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.isolated_cache_hub import get_json, put_json  # noqa: E402

ALL_DAILY = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
XBRL_MASTER = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_master_enriched_2009_2026.parquet"
XBRL_INC = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_incremental_post_20261109.parquet"
V4_CORE = ROOT / "sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv"
V4_RADAR = ROOT / "sim-portfolio/data/us_v4_live/live_buwen_v4_discovery_radar_latest.csv"
SSOT_JSON = ROOT / "sim-portfolio/data/us_research_verdicts_ssot.json"
STALE_JSON = ROOT / "sim-portfolio/data/us_stale_model_priority_latest.json"

DOMAIN = "us"
NAMESPACE = "us_fact_pack"
ALLOWED_ROLES = frozenset({"pick", "us", "research"})
_ASHARE_RE = re.compile(r"^(\d{6}(\.(SS|SZ|BJ))?|(sh|sz)\d{6})$", re.IGNORECASE)


def _clean_num(v: Any, nd: int = 2) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return round(f, nd) if math.isfinite(f) else None
    except Exception:
        return None


def _clean_int(v: Any) -> int | None:
    f = _clean_num(v, 0)
    return int(f) if f is not None else None


def _source_version_tag() -> str:
    parts = [
        f"{p.name}:{int(p.stat().st_mtime) if p.exists() else 0}"
        for p in (V4_CORE, XBRL_INC, SSOT_JSON, STALE_JSON, ALL_DAILY)
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:10]


def _normalize_tickers(raw: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for tok in item.split(","):
            tk = tok.strip().upper()
            if not tk:
                continue
            if _ASHARE_RE.match(tk):
                raise ValueError(f"D12 VIOLATION: A-share code forbidden in US fact pack: {tk}")
            if tk not in seen:
                seen.add(tk)
                out.append(tk)
    return out


def _query_price_facts(con: duckdb.DuckDBPyConnection, tickers: list[str]) -> dict[str, dict[str, Any]]:
    rows = con.execute(
        """
        WITH sub AS (
            SELECT UPPER(CAST(ticker AS VARCHAR)) AS tk, date, adj_close,
                   ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
            FROM read_parquet(?)
            WHERE UPPER(CAST(ticker AS VARCHAR)) IN (SELECT UNNEST(?))
              AND adj_close IS NOT NULL AND NOT isnan(adj_close)
        )
        SELECT tk,
               MAX(CASE WHEN rn = 1 THEN CAST(date AS VARCHAR) END) AS last_date,
               MAX(CASE WHEN rn = 1 THEN adj_close END) AS px,
               MAX(CASE WHEN rn = 2 THEN adj_close END) AS px_1d,
               MAX(CASE WHEN rn = 21 THEN adj_close END) AS px_20d,
               MAX(CASE WHEN rn <= 252 THEN adj_close END) AS hi_52w
        FROM sub WHERE rn <= 252 GROUP BY tk
        """,
        [str(ALL_DAILY), tickers],
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for tk, last_dt, px, px1, px20, hi52 in rows:
        ret1 = ((px / px1) - 1.0) * 100.0 if (px and px1) else None
        ret20 = ((px / px20) - 1.0) * 100.0 if (px and px20) else None
        dd52 = ((px / hi52) - 1.0) * 100.0 if (px and hi52) else None
        out[str(tk)] = {
            "last_date": str(last_dt)[:10] if last_dt else None,
            "adj_close": _clean_num(px, 2),
            "ret_1d_pct": _clean_num(ret1, 2),
            "ret_20d_pct": _clean_num(ret20, 2),
            "dd_52w_pct": _clean_num(dd52, 2),
        }
    return out


def _query_xbrl_facts(con: duckdb.DuckDBPyConnection, tickers: list[str]) -> dict[str, list[dict[str, Any]]]:
    rows = con.execute(
        """
        WITH u AS (
            SELECT UPPER(CAST(ticker AS VARCHAR)) AS tk, CAST(form AS VARCHAR) AS form,
                   SUBSTR(CAST("end" AS VARCHAR), 1, 10) AS end_dt,
                   SUBSTR(CAST(filed AS VARCHAR), 1, 10) AS filed_dt,
                   rev_ttm, gp_ttm, opinc_ttm, ni_ttm, fcf_ttm, sbc_ttm, roic_ttm, cash, total_debt, 2 AS prio
            FROM read_parquet(?) WHERE UPPER(CAST(ticker AS VARCHAR)) IN (SELECT UNNEST(?))
            UNION ALL
            SELECT UPPER(CAST(ticker AS VARCHAR)) AS tk, CAST(form AS VARCHAR) AS form,
                   SUBSTR(CAST("end" AS VARCHAR), 1, 10) AS end_dt,
                   SUBSTR(CAST(filed AS VARCHAR), 1, 10) AS filed_dt,
                   rev_ttm, gp_ttm, opinc_ttm, ni_ttm, fcf_ttm, sbc_ttm, roic_ttm, cash, total_debt, 1 AS prio
            FROM read_parquet(?) WHERE UPPER(CAST(ticker AS VARCHAR)) IN (SELECT UNNEST(?))
        ),
        dedup AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY tk, end_dt, filed_dt ORDER BY prio DESC) AS d_rn FROM u
        ),
        ranked AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY tk ORDER BY end_dt DESC, filed_dt DESC) AS q_rn
            FROM dedup WHERE d_rn = 1
        )
        SELECT tk, form, end_dt, filed_dt, rev_ttm, gp_ttm, opinc_ttm, ni_ttm, fcf_ttm, sbc_ttm, roic_ttm, cash, total_debt
        FROM ranked WHERE q_rn <= 2 ORDER BY tk, end_dt DESC
        """,
        [str(XBRL_INC), tickers, str(XBRL_MASTER), tickers],
    ).fetchall()
    out: dict[str, list[dict[str, Any]]] = {}
    for tk, form, ed, fd, rv, gp, op, ni, fcf, sbc, roic, cash, debt in rows:
        out.setdefault(str(tk), []).append({
            "form": form, "end_dt": ed, "filed_dt": fd,
            "rev_ttm_b": _clean_num(rv / 1e9 if rv is not None else None, 2),
            "gp_ttm_b": _clean_num(gp / 1e9 if gp is not None else None, 2),
            "opinc_ttm_b": _clean_num(op / 1e9 if op is not None else None, 2),
            "ni_ttm_b": _clean_num(ni / 1e9 if ni is not None else None, 2),
            "fcf_ttm_b": _clean_num(fcf / 1e9 if fcf is not None else None, 2),
            "sbc_ttm_b": _clean_num(sbc / 1e9 if sbc is not None else None, 2),
            "roic_pct": _clean_num(roic * 100.0 if roic is not None else None, 1),
            "cash_b": _clean_num(cash / 1e9 if cash is not None else None, 2),
            "debt_b": _clean_num(debt / 1e9 if debt is not None else None, 2),
        })
    return out


def _load_v4_ssot_maps(tickers: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    v4_map: dict[str, dict[str, Any]] = {}
    if V4_CORE.exists():
        df_c = pd.read_csv(V4_CORE)
        sub_c = df_c[df_c["ticker"].astype(str).str.upper().isin(tickers)]
        for r in sub_c.to_dict("records"):
            tk = str(r["ticker"]).upper()
            v4_map[tk] = {
                "as_of_date": str(r.get("as_of_date") or ""),
                "mcap_b": _clean_num(r.get("mcap_live_b"), 1),
                "sub16": str(r.get("sub16_unrestricted") or ""),
                "rank_25b": _clean_int(r.get("rank_v4_25b")),
                "rank_10b": _clean_int(r.get("rank_v4_10b")),
                "score": _clean_num(r.get("buwen_score_v4"), 2),
                "tier": str(r.get("buwen_tier_v4") or ""),
                "p1_4": [_clean_num(r.get(f"P{i}_v4"), 1) for i in range(1, 5)],
                "g5": _clean_num(r.get("G5_risk_deduct"), 1),
                "s1_wt_pct": _clean_num(r.get("s1_target_weight_25b_pct"), 2),
                "pm_holders": _clean_int(r.get("pm_win_n_holders_live")),
                "stale_xbrl": bool(r.get("stale_xbrl_flag")) if pd.notna(r.get("stale_xbrl_flag")) else False,
                "watch_flags": "" if pd.isna(r.get("side_panel_watch_flags")) else str(r.get("side_panel_watch_flags")),
            }
    rad_map: dict[str, dict[str, Any]] = {}
    if V4_RADAR.exists():
        df_r = pd.read_csv(V4_RADAR)
        sub_r = df_r[df_r["ticker"].astype(str).str.upper().isin(tickers)]
        for r in sub_r.to_dict("records"):
            tk = str(r["ticker"]).upper()
            rad_map[tk] = {
                "buckets": str(r.get("radar_buckets") or ""),
                "priority_score": _clean_num(r.get("radar_priority_score"), 1),
            }
    ssot_all = json.loads(SSOT_JSON.read_text(encoding="utf-8")).get("tickers", {}) if SSOT_JSON.exists() else {}
    stale_all = json.loads(STALE_JSON.read_text(encoding="utf-8")).get("ticker_flags", {}) if STALE_JSON.exists() else {}
    return v4_map, rad_map, ssot_all, stale_all


def build_fact_packs(tickers: list[str], role: str = "pick", refresh: bool = False, ttl_sec: int = 43200) -> dict[str, Any]:
    if role not in ALLOWED_ROLES:
        raise PermissionError(f"Role {role!r} forbidden for US fact cache (allowed: {sorted(ALLOWED_ROLES)})")
    t0 = time.perf_counter()
    ver = _source_version_tag()
    packs: dict[str, dict[str, Any]] = {}
    hits: list[str] = []
    misses: list[str] = []

    for tk in tickers:
        key = f"{tk}::{ver}"
        cached = None if refresh else get_json(DOMAIN, role, NAMESPACE, key)
        if isinstance(cached, dict):
            packs[tk] = cached
            hits.append(tk)
        else:
            misses.append(tk)

    if misses:
        con = duckdb.connect()
        try:
            con.execute("PRAGMA threads=4")
            px_map = _query_price_facts(con, misses)
            xb_map = _query_xbrl_facts(con, misses)
        finally:
            con.close()
        v4_map, rad_map, ssot_all, stale_all = _load_v4_ssot_maps(set(misses))
        for tk in misses:
            s_raw = ssot_all.get(tk) if isinstance(ssot_all, dict) else None
            ssot_compact = None
            if isinstance(s_raw, dict):
                ssot_compact = {
                    "verdict": s_raw.get("verdict"), "f9": s_raw.get("f9_tier"),
                    "g_tier": s_raw.get("g_tier"), "pass40": s_raw.get("pass_40_gate"),
                    "bear_dd_pct": _clean_num(s_raw.get("bear_downside_pct"), 1),
                }
            st_raw = stale_all.get(tk) if isinstance(stale_all, dict) else None
            pack = {
                "ticker": tk, "domain": DOMAIN, "version": ver,
                "price": px_map.get(tk), "v4": v4_map.get(tk),
                "radar": rad_map.get(tk), "xbrl_latest2": xb_map.get(tk, []),
                "ssot": ssot_compact,
                "stale_flag": st_raw.get("priority") if isinstance(st_raw, dict) else None,
            }
            put_json(DOMAIN, role, NAMESPACE, f"{tk}::{ver}", pack, ttl_sec=ttl_sec)
            packs[tk] = pack

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"domain": DOMAIN, "role": role, "version": ver, "hits": len(hits), "misses": len(misses), "elapsed_ms": elapsed_ms, "packs": packs}


def _compact_digest(res: dict[str, Any], max_bytes: int = 1950) -> str:
    summary_items: dict[str, Any] = {}
    for tk, p in res["packs"].items():
        px = p.get("price") or {}
        v4 = p.get("v4") or {}
        xb0 = (p.get("xbrl_latest2") or [{}])[0]
        ss = p.get("ssot") or {}
        summary_items[tk] = {
            "px": px.get("adj_close"), "dt": px.get("last_date"), "dd52w": px.get("dd_52w_pct"),
            "mcapB": v4.get("mcap_b"), "v4": v4.get("score"), "rk25": v4.get("rank_25b"),
            "revB": xb0.get("rev_ttm_b"), "fcfB": xb0.get("fcf_ttm_b"), "roic": xb0.get("roic_pct"),
            "filed": xb0.get("filed_dt"), "ssot": ss.get("verdict"), "stale": p.get("stale_flag"),
        }
    out = {
        "domain": res["domain"], "role": res["role"], "ver": res["version"],
        "hits": res["hits"], "misses": res["misses"], "elapsed_ms": res["elapsed_ms"],
        "tickers": summary_items,
    }
    raw = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    if len(raw.encode("utf-8")) <= max_bytes:
        return raw
    slim = {
        "domain": res["domain"], "role": res["role"], "ver": res["version"],
        "hits": res["hits"], "misses": res["misses"], "elapsed_ms": res["elapsed_ms"],
        "count": len(summary_items),
        "sample": dict(list(summary_items.items())[:5]),
        "note": "truncated_to_2kb_use_--out_or_cache",
    }
    return json.dumps(slim, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token US XBRL+V4 fact packer (domain=us cache).")
    ap.add_argument("--tickers", nargs="+", required=True, help="US tickers (comma or space separated)")
    ap.add_argument("--role", default="pick", choices=sorted(ALLOWED_ROLES))
    ap.add_argument("--refresh", action="store_true", help="Bypass cache and rebuild")
    ap.add_argument("--ttl", type=int, default=43200, help="Cache TTL in seconds")
    ap.add_argument("--out", default=None, help="Optional path to write full JSON packs")
    args = ap.parse_args()

    tickers = _normalize_tickers(args.tickers)
    if not tickers:
        raise SystemExit("No valid US tickers provided")
    res = build_fact_packs(tickers, role=args.role, refresh=args.refresh, ttl_sec=args.ttl)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(_compact_digest(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

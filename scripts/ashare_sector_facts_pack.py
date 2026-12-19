#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Zero-LLM deterministic A-share sector & stock facts pack CLI (<= 2KB stdout).

Computes price/return/turnover/float-mv and leave-one-out excess-over-all-A
equal-weight return correlations (60d/120d/250d) using DuckDB columnar reads.
Zero financial valuation fields (no PE/PB/PS/PEG/ROE/EPS/profit/revenue).
Caches objective facts in infra/isolated_cache_hub.py under domain="ashare".
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = ROOT / "sim-portfolio"
A_DAILY_PQ = SIM_DIR / "data/cn_hk_price_db/a_daily.parquet"
FLOW_CHIP_PQ = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
L3_POOLS_JSON = SIM_DIR / "data/mainline_master/l3_core_pools_latest.json"
CACHE_HUB_PY = ROOT / "infra/isolated_cache_hub.py"


def _load_cache_hub() -> Any:
    spec = importlib.util.spec_from_file_location("isolated_cache_hub", CACHE_HUB_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {CACHE_HUB_PY}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cache_hub = _load_cache_hub()

CACHE_DOMAIN = "ashare"
CACHE_ROLE = "astock3"
CACHE_NS = "sector_facts_pack"
CACHE_TTL_SEC = 86400
MAX_STDOUT_BYTES = 2048
FORBIDDEN_VAL_KEYS = frozenset({
    "pe", "fwd_pe", "peg", "pb", "ps", "fwd_ps", "roe", "roic",
    "eps", "profit", "net_profit", "revenue", "dcf", "wacc", "target_price",
})


def _norm_c6(raw: str) -> str:
    s = raw.strip().upper().split(".")[0]
    if not s.isdigit():
        raise ValueError(f"Invalid A-share code: {raw!r}")
    return s.zfill(6)


def _load_l3_segments(path: Path = L3_POOLS_JSON) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for l1, segs in (raw.get("l1_segments") or {}).items():
        if not isinstance(segs, list):
            continue
        for s in segs:
            seg_name = str(s.get("seg") or "").strip()
            codes = sorted({_norm_c6(str(c)) for c in (s.get("codes") or []) if str(c).strip()})
            if seg_name and codes:
                out.append({"l1": str(l1), "seg": seg_name, "codes": codes})
    return out


def _resolve_sector(query: str, segs: list[dict[str, Any]]) -> dict[str, Any]:
    q = query.strip()
    ql = q.lower()
    exact = [s for s in segs if s["seg"].lower() == ql or f"{s['l1']}/{s['seg']}".lower() == ql]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        names = [f"{s['l1']}/{s['seg']}" for s in exact[:8]]
        raise ValueError(f"Ambiguous exact sector {q!r}: {names}")
    sub = [s for s in segs if ql in s["seg"].lower() or ql in f"{s['l1']}/{s['seg']}".lower()]
    if len(sub) == 1:
        return sub[0]
    if not sub:
        raise ValueError(f"Sector not found for {q!r} in {L3_POOLS_JSON.name}")
    names = [f"{s['l1']}/{s['seg']}({len(s['codes'])})" for s in sub[:10]]
    raise ValueError(f"Ambiguous sector substring {q!r}, matches={names}")


def _assert_no_forbidden_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        bad = {str(k).lower() for k in obj} & FORBIDDEN_VAL_KEYS
        if bad:
            raise ValueError(f"Forbidden valuation key(s) in A-share facts pack: {sorted(bad)}")
        for v in obj.values():
            _assert_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def _round_or_none(val: Any, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return round(f, ndigits)


def _make_cache_key(
    as_of: str,
    sector_label: str | None,
    compare_label: str | None,
    target_codes: list[str],
    pool_codes: list[str],
) -> str:
    payload = {
        "v": 1,
        "as_of": as_of,
        "sector": sector_label or "",
        "compare": compare_label or "",
        "targets": sorted(set(target_codes)),
        "pool": sorted(set(pool_codes)),
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"{as_of}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _resolve_as_of(con: duckdb.DuckDBPyConnection, requested: str | None) -> str:
    p = str(A_DAILY_PQ)
    if requested:
        d_req = date.fromisoformat(requested).isoformat()
        row = con.execute(
            'SELECT CAST(MAX(CAST("date" AS DATE)) AS VARCHAR) FROM read_parquet(?) WHERE CAST("date" AS DATE) <= CAST(? AS DATE)',
            [p, d_req],
        ).fetchone()
    else:
        row = con.execute(
            'SELECT CAST(MAX(CAST("date" AS DATE)) AS VARCHAR) FROM read_parquet(?)',
            [p],
        ).fetchone()
    if not row or not row[0]:
        raise RuntimeError(f"No trading date found in {A_DAILY_PQ} for as_of={requested!r}")
    return str(row[0])[:10]


def _fetch_names(con: duckdb.DuckDBPyConnection, as_of: str, codes: list[str]) -> dict[str, str]:
    if not codes or not FLOW_CHIP_PQ.exists():
        return {}
    ph = ", ".join(["?"] * len(codes))
    cut = (date.fromisoformat(as_of) - timedelta(days=45)).isoformat()
    sql = (
        'SELECT code6, arg_max(name, date) AS nm '
        'FROM read_parquet(?) '
        f'WHERE date >= ? AND date <= ? AND code6 IN ({ph}) AND name IS NOT NULL '
        'GROUP BY code6'
    )
    rows = con.execute(sql, [str(FLOW_CHIP_PQ), cut, as_of, *codes]).fetchall()
    return {str(r[0]): str(r[1]) for r in rows if r[0] and r[1]}


def compute_facts_pack(
    as_of_req: str | None,
    sector_obj: dict[str, Any] | None,
    compare_obj: dict[str, Any] | None,
    explicit_codes: list[str],
) -> dict[str, Any]:
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET threads=4; SET memory_limit='1GB'; SET preserve_insertion_order=false;")
        as_of = _resolve_as_of(con, as_of_req)
        pool_codes: list[str] = []
        pool_label: str | None = None
        if compare_obj is not None:
            pool_codes = list(compare_obj["codes"])
            pool_label = f"{compare_obj['l1']}/{compare_obj['seg']}"
        elif sector_obj is not None:
            pool_codes = list(sector_obj["codes"])
            pool_label = f"{sector_obj['l1']}/{sector_obj['seg']}"

        if explicit_codes:
            target_codes = sorted(set(explicit_codes))
        elif sector_obj is not None:
            target_codes = list(sector_obj["codes"])
        else:
            raise ValueError("Provide --sector and/or --codes")

        union_codes = sorted(set(target_codes) | set(pool_codes))
        cut_date = (date.fromisoformat(as_of) - timedelta(days=500)).isoformat()
        p_daily = str(A_DAILY_PQ)

        # Single columnar read of trailing ~500 calendar days to compute all-A EW daily return
        # and exact float64 returns / correlations / turnover / float_mv for union_codes.
        con.execute(
            """
            CREATE TEMP TABLE base_ret AS
            SELECT
                substr(ticker, 1, 6) AS code6,
                CAST("date" AS DATE) AS dt,
                close,
                adj_close,
                amount / 1e8 AS amt_yi,
                (oshare * close) / 1e8 AS float_mv_yi,
                turn * 100.0 AS turn_pct,
                LAG(adj_close, 1) OVER w AS prev_a1,
                LAG(adj_close, 5) OVER w AS prev_a5,
                LAG(adj_close, 20) OVER w AS prev_a20,
                LAG(adj_close, 60) OVER w AS prev_a60,
                AVG(amount / 1e8) OVER (PARTITION BY ticker ORDER BY "date" ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS amt20_yi,
                CASE
                    WHEN LAG(adj_close, 1) OVER w > 0 AND adj_close IS NOT NULL AND isfinite(adj_close)
                    THEN adj_close / LAG(adj_close, 1) OVER w - 1.0
                    ELSE NULL
                END AS ret_1d
            FROM read_parquet(?)
            WHERE "date" >= CAST(? AS TIMESTAMP) AND "date" <= CAST(? AS TIMESTAMP)
            WINDOW w AS (PARTITION BY ticker ORDER BY "date")
            """,
            [p_daily, cut_date, as_of],
        )

        # Last 250 trading days ending on as_of
        td_rows = con.execute(
            "SELECT DISTINCT dt FROM base_ret ORDER BY dt DESC LIMIT 250"
        ).fetchall()
        tds = [r[0] for r in td_rows]
        if not tds:
            raise RuntimeError(f"Empty trading calendar ending {as_of}")
        d60_min = tds[min(59, len(tds) - 1)]
        d120_min = tds[min(119, len(tds) - 1)]
        d250_min = tds[-1]

        con.execute(
            """
            CREATE TEMP TABLE mkt_ew AS
            SELECT dt, AVG(ret_1d) AS mkt_ret
            FROM base_ret
            WHERE dt >= ? AND ret_1d IS NOT NULL AND isfinite(ret_1d)
            GROUP BY dt
            """,
            [d250_min],
        )

        target_ph = ", ".join(["?"] * len(target_codes))
        union_ph = ", ".join(["?"] * len(union_codes))
        con.execute(
            f"""
            CREATE TEMP TABLE sub_ex AS
            SELECT b.code6, b.dt, b.close, b.amt_yi, b.amt20_yi, b.float_mv_yi, b.turn_pct,
                   b.prev_a1, b.prev_a5, b.prev_a20, b.prev_a60, b.adj_close,
                   CASE WHEN b.ret_1d IS NOT NULL AND isfinite(b.ret_1d) THEN b.ret_1d - m.mkt_ret ELSE NULL END AS ex_ret
            FROM base_ret b
            LEFT JOIN mkt_ew m USING (dt)
            WHERE b.code6 IN ({union_ph})
            """,
            union_codes,
        )

        corr_map: dict[str, dict[str, Any]] = {}
        if pool_codes:
            pool_ph = ", ".join(["?"] * len(pool_codes))
            con.execute(
                f"""
                CREATE TEMP TABLE pool_agg AS
                SELECT dt,
                       SUM(CASE WHEN ex_ret IS NOT NULL AND isfinite(ex_ret) THEN ex_ret ELSE 0.0 END) AS p_sum,
                       COUNT(CASE WHEN ex_ret IS NOT NULL AND isfinite(ex_ret) THEN 1 END) AS p_cnt
                FROM sub_ex
                WHERE dt >= ? AND code6 IN ({pool_ph})
                GROUP BY dt
                """,
                [d250_min, *pool_codes],
            )
            con.execute(
                f"""
                CREATE TEMP TABLE pool_set AS
                SELECT DISTINCT unnest(CAST(? AS VARCHAR[])) AS code6
                """,
                [pool_codes],
            )
            c_rows = con.execute(
                f"""
                WITH paired AS (
                    SELECT s.code6, s.dt, s.ex_ret,
                           CASE
                               WHEN ps.code6 IS NOT NULL AND s.ex_ret IS NOT NULL AND isfinite(s.ex_ret) THEN
                                   CASE WHEN pa.p_cnt > 1 THEN (pa.p_sum - s.ex_ret) / (pa.p_cnt - 1) ELSE NULL END
                               ELSE
                                   CASE WHEN pa.p_cnt > 0 THEN pa.p_sum / pa.p_cnt ELSE NULL END
                           END AS sec_ex
                    FROM sub_ex s
                    JOIN pool_agg pa USING (dt)
                    LEFT JOIN pool_set ps USING (code6)
                    WHERE s.dt >= ? AND s.code6 IN ({target_ph})
                      AND s.ex_ret IS NOT NULL AND isfinite(s.ex_ret)
                )
                SELECT
                    code6,
                    COUNT(*) FILTER (WHERE dt >= ? AND sec_ex IS NOT NULL) AS n60,
                    CORR(ex_ret, sec_ex) FILTER (WHERE dt >= ? AND sec_ex IS NOT NULL) AS c60,
                    COUNT(*) FILTER (WHERE dt >= ? AND sec_ex IS NOT NULL) AS n120,
                    CORR(ex_ret, sec_ex) FILTER (WHERE dt >= ? AND sec_ex IS NOT NULL) AS c120,
                    COUNT(*) FILTER (WHERE sec_ex IS NOT NULL) AS n250,
                    CORR(ex_ret, sec_ex) FILTER (WHERE sec_ex IS NOT NULL) AS c250
                FROM paired
                GROUP BY code6
                """,
                [d250_min, *target_codes, d60_min, d60_min, d120_min, d120_min],
            ).fetchall()
            for r in c_rows:
                n60, c60, n120, c120, n250, c250 = int(r[1]), r[2], int(r[3]), r[4], int(r[5]), r[6]
                corr_map[str(r[0])] = {
                    "n_obs_60d": n60,
                    "corr_60d": _round_or_none(c60, 6) if n60 >= 20 else None,
                    "n_obs_120d": n120,
                    "corr_120d": _round_or_none(c120, 6) if n120 >= 40 else None,
                    "n_obs_250d": n250,
                    "corr_250d": _round_or_none(c250, 6) if n250 >= 80 else None,
                }

        snap_rows = con.execute(
            f"""
            SELECT
                code6,
                arg_max(CAST(dt AS VARCHAR), dt) AS last_dt,
                arg_max(close, dt) AS close,
                arg_max(CASE WHEN prev_a1 > 0 THEN (adj_close / prev_a1 - 1.0) * 100.0 END, dt) AS r1,
                arg_max(CASE WHEN prev_a5 > 0 THEN (adj_close / prev_a5 - 1.0) * 100.0 END, dt) AS r5,
                arg_max(CASE WHEN prev_a20 > 0 THEN (adj_close / prev_a20 - 1.0) * 100.0 END, dt) AS r20,
                arg_max(CASE WHEN prev_a60 > 0 THEN (adj_close / prev_a60 - 1.0) * 100.0 END, dt) AS r60,
                arg_max(float_mv_yi, dt) AS fmv,
                arg_max(amt_yi, dt) AS amt,
                arg_max(amt20_yi, dt) AS amt20,
                arg_max(turn_pct, dt) AS turn_pct
            FROM sub_ex
            WHERE code6 IN ({target_ph})
            GROUP BY code6
            """,
            target_codes,
        ).fetchall()
        snap_map = {str(r[0]): r for r in snap_rows}
        names = _fetch_names(con, as_of, target_codes)
        pool_set = set(pool_codes)

        rows_out: list[dict[str, Any]] = []
        for c6 in target_codes:
            sr = snap_map.get(c6)
            cm = corr_map.get(c6, {})
            if sr is None:
                rows_out.append({"code6": c6, "name": names.get(c6, ""), "in_pool": c6 in pool_set, "missing": True})
                continue
            rows_out.append({
                "code6": c6,
                "name": names.get(c6, ""),
                "last_dt": str(sr[1])[:10],
                "in_pool": c6 in pool_set,
                "close": _round_or_none(sr[2], 4),
                "ret_1d_pct": _round_or_none(sr[3], 6),
                "ret_5d_pct": _round_or_none(sr[4], 6),
                "ret_20d_pct": _round_or_none(sr[5], 6),
                "ret_60d_pct": _round_or_none(sr[6], 6),
                "corr_60d": cm.get("corr_60d"),
                "corr_120d": cm.get("corr_120d"),
                "corr_250d": cm.get("corr_250d"),
                "n_obs_60d": cm.get("n_obs_60d", 0),
                "float_mv_yi": _round_or_none(sr[7], 6),
                "amt_yi": _round_or_none(sr[8], 6),
                "amt20_yi": _round_or_none(sr[9], 6),
                "turn_pct": _round_or_none(sr[10], 4),
            })

        def _sort_key(r: dict[str, Any]) -> tuple[int, float]:
            primary = r.get("corr_60d") if pool_codes else r.get("ret_60d_pct")
            return (0 if primary is not None else 1, -(float(primary) if primary is not None else -1e9))

        rows_out.sort(key=_sort_key)

        def _mean_col(key: str) -> float | None:
            vals = [float(r[key]) for r in rows_out if r.get(key) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        def _med_col(key: str) -> float | None:
            vals = [float(r[key]) for r in rows_out if r.get(key) is not None]
            return round(float(np.median(vals)), 4) if vals else None

        def _sum_col(key: str) -> float | None:
            vals = [float(r[key]) for r in rows_out if r.get(key) is not None]
            return round(float(np.sum(vals)), 2) if vals else None

        c60_vals = [float(r["corr_60d"]) for r in rows_out if r.get("corr_60d") is not None]
        result = {
            "schema": "ashare_sector_facts_pack_v1",
            "domain": CACHE_DOMAIN,
            "as_of": as_of,
            "sector": f"{sector_obj['l1']}/{sector_obj['seg']}" if sector_obj else None,
            "compare_sector": pool_label,
            "pool_size": len(pool_codes),
            "target_count": len(target_codes),
            "trading_days_window": len(tds),
            "summary": {
                "ew_ret_1d_pct": _mean_col("ret_1d_pct"),
                "ew_ret_5d_pct": _mean_col("ret_5d_pct"),
                "ew_ret_20d_pct": _mean_col("ret_20d_pct"),
                "ew_ret_60d_pct": _mean_col("ret_60d_pct"),
                "corr_60d_med": _med_col("corr_60d"),
                "corr_60d_min": round(min(c60_vals), 4) if c60_vals else None,
                "corr_60d_max": round(max(c60_vals), 4) if c60_vals else None,
                "float_mv_sum_yi": _sum_col("float_mv_yi"),
                "amt_sum_yi": _sum_col("amt_yi"),
                "amt20_sum_yi": _sum_col("amt20_yi"),
            },
            "rows": rows_out,
        }
        _assert_no_forbidden_keys(result)
        return result
    finally:
        con.close()


def _fmt_num(val: Any, fmt: str = ".2f") -> str:
    return "-" if val is None else format(float(val), fmt)


def _format_stdout(pack: dict[str, Any], cache_status: str, elapsed_ms: float) -> str:
    s = pack["summary"]
    label = pack["sector"] or f"codes({pack['target_count']})"
    if pack["compare_sector"] and pack["compare_sector"] != pack["sector"]:
        label = f"{label} vs {pack['compare_sector']}"
    lines = [
        f"[ASHARE_FACTS] as_of={pack['as_of']} pool={label} n={pack['target_count']} cache={cache_status} ms={elapsed_ms:.0f}",
        (
            f"SUM ew_ret(%): 1d={_fmt_num(s['ew_ret_1d_pct'])} 5d={_fmt_num(s['ew_ret_5d_pct'])} "
            f"20d={_fmt_num(s['ew_ret_20d_pct'])} 60d={_fmt_num(s['ew_ret_60d_pct'])} | "
            f"fmv={_fmt_num(s['float_mv_sum_yi'], '.1f')}y amt={_fmt_num(s['amt_sum_yi'], '.1f')}y "
            f"amt20={_fmt_num(s['amt20_sum_yi'], '.1f')}y"
        ),
        (
            f"CORR60 med={_fmt_num(s['corr_60d_med'], '.3f')} "
            f"[{_fmt_num(s['corr_60d_min'], '.3f')},{_fmt_num(s['corr_60d_max'], '.3f')}] "
            f"(LOO vs all-A EW)"
        ),
        "code6 name px r1/r5/r20/r60(%) c60/c120/c250 fmv(y) amt/a20(y)",
    ]
    rows: list[dict[str, Any]] = pack["rows"]
    used_bytes = len("\n".join(lines).encode("utf-8"))
    shown = 0
    for r in rows:
        if r.get("missing"):
            ln = f"{r['code6']} {r.get('name', '')[:6]} MISSING"
        else:
            nm = (r.get("name") or "")[:5]
            ln = (
                f"{r['code6']} {nm} {_fmt_num(r['close'], '.2f')} "
                f"{_fmt_num(r['ret_1d_pct'], '.1f')}/{_fmt_num(r['ret_5d_pct'], '.1f')}/"
                f"{_fmt_num(r['ret_20d_pct'], '.1f')}/{_fmt_num(r['ret_60d_pct'], '.1f')} "
                f"{_fmt_num(r['corr_60d'], '.3f')}/{_fmt_num(r['corr_120d'], '.3f')}/{_fmt_num(r['corr_250d'], '.3f')} "
                f"{_fmt_num(r['float_mv_yi'], '.1f')} {_fmt_num(r['amt_yi'], '.2f')}/{_fmt_num(r['amt20_yi'], '.2f')}"
            )
        rem = len(rows) - (shown + 1)
        tail = f"\n...(+{rem} more in cache)" if rem > 0 else ""
        cand_bytes = used_bytes + 1 + len(ln.encode("utf-8")) + len(tail.encode("utf-8"))
        if cand_bytes > MAX_STDOUT_BYTES:
            lines.append(f"...(+{len(rows) - shown} more in cache)")
            break
        lines.append(ln)
        used_bytes += 1 + len(ln.encode("utf-8"))
        shown += 1

    text = "\n".join(lines)
    raw = text.encode("utf-8")
    if len(raw) > MAX_STDOUT_BYTES:
        text = raw[: MAX_STDOUT_BYTES - 3].decode("utf-8", errors="ignore") + "..."
    return text


def main() -> int:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="A股板块与个股零LLM事实包CLI (<=2KB stdout)")
    ap.add_argument("--sector", default=None, help="L3细分名称（精确优先，支持子串匹配）")
    ap.add_argument("--compare-sector", default=None, help="可选：对比目标L3细分计算LOO超额相关性")
    ap.add_argument("--codes", default=None, help="逗号分隔A股代码，如 600519,000858")
    ap.add_argument("--as-of", default=None, help="截止交易日 YYYY-MM-DD（默认最新交易日）")
    ap.add_argument("--no-cache", action="store_true", help="跳过读取缓存并重算覆盖")
    ap.add_argument("--json-out", default=None, help="可选：将完整事实包JSON写入指定路径")
    args = ap.parse_args()

    explicit_codes = [_norm_c6(x) for x in (args.codes or "").split(",") if x.strip()]
    if not args.sector and not explicit_codes:
        ap.error("Must supply --sector and/or --codes")

    segs = _load_l3_segments() if (args.sector or args.compare_sector) else []
    sector_obj = _resolve_sector(args.sector, segs) if args.sector else None
    compare_obj = _resolve_sector(args.compare_sector, segs) if args.compare_sector else None

    pool_obj = compare_obj if compare_obj is not None else sector_obj
    pool_codes = list(pool_obj["codes"]) if pool_obj is not None else []
    target_codes = sorted(set(explicit_codes)) if explicit_codes else (list(sector_obj["codes"]) if sector_obj else [])
    sector_label = f"{sector_obj['l1']}/{sector_obj['seg']}" if sector_obj else None
    compare_label = f"{pool_obj['l1']}/{pool_obj['seg']}" if pool_obj else None

    con_meta = duckdb.connect(":memory:")
    try:
        as_of_resolved = _resolve_as_of(con_meta, args.as_of)
    finally:
        con_meta.close()

    cache_key = _make_cache_key(as_of_resolved, sector_label, compare_label, target_codes, pool_codes)
    pack: dict[str, Any] | None = None
    cache_status = "MISS"
    if not args.no_cache:
        cached = cache_hub.get_json(CACHE_DOMAIN, CACHE_ROLE, CACHE_NS, cache_key)
        if isinstance(cached, dict) and cached.get("as_of") == as_of_resolved:
            pack = cached
            cache_status = "HIT"

    if pack is None:
        pack = compute_facts_pack(as_of_resolved, sector_obj, compare_obj, explicit_codes)
        cache_hub.put_json(CACHE_DOMAIN, CACHE_ROLE, CACHE_NS, cache_key, pack, ttl_sec=CACHE_TTL_SEC)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(_format_stdout(pack, cache_status, elapsed_ms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

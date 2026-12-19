#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unified A-share live data-interface & silent-null auditor (S4.4 + L5.2 + Shared PIT)."""
from __future__ import annotations

import argparse, ast, datetime as dt, importlib.util, json, os, sqlite3, sys, time
from pathlib import Path
from typing import Any
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

try:
    import duckdb as _duckdb
except ImportError:
    _duckdb = None

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_live_data_specs as sp  # noqa: E402
import cn_trading_calendar as cal_lib  # noqa: E402
from crawler_policies import get_policy  # noqa: E402

OUT_JSON = sp.SIM / "data/live_data_interface_audit.json"


def _make_duck_con() -> Any:
    if _duckdb is None:
        return None
    con = _duckdb.connect(":memory:")
    con.execute("SET threads TO 2;")
    con.execute("SET memory_limit = '512MB';")
    con.execute("SET preserve_insertion_order = false;")
    return con


def _qi(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _pq_col_norm_expr(col: str, arrow_type: pa.DataType, kind: str) -> str:
    qc = _qi(col)
    if pa.types.is_temporal(arrow_type):
        s_expr = f"CASE WHEN {qc} IS NULL THEN 'NaT' ELSE CAST({qc} AS VARCHAR) END"
    elif pa.types.is_floating(arrow_type):
        s_expr = f"CASE WHEN {qc} IS NULL OR isnan({qc}) THEN 'nan' ELSE CAST({qc} AS VARCHAR) END"
    else:
        s_expr = f"CASE WHEN {qc} IS NULL THEN 'None' ELSE CAST({qc} AS VARCHAR) END"
    if kind == "pq_ymd":
        ymd = f"substr(replace({s_expr}, '-', ''), 1, 8)"
        return f"concat(substr({ymd}, 1, 4), '-', substr({ymd}, 5, 2), '-', substr({ymd}, 7, 2))"
    return f"substr({s_expr}, 1, 10)"


def _get_trading_cal(dcon: Any = None) -> list[str]:
    p = sp.SIM / "data/cn_hk_price_db/a_daily.parquet"
    if dcon is not None:
        rows = dcon.execute(
            'SELECT DISTINCT CAST(CAST("date" AS DATE) AS VARCHAR) AS d FROM read_parquet(?) WHERE "date" IS NOT NULL ORDER BY d',
            [str(p)],
        ).fetchall()
        return [str(r[0]) for r in rows]
    ad = pd.read_parquet(p, columns=["date"])
    return sorted(pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d").unique())


def _get_us_ref(dcon: Any = None) -> str:
    p = sp.SIM / "data/us_price_db/all_daily.parquet"
    if dcon is not None:
        row = dcon.execute(
            'SELECT CAST(CAST(MAX("date") AS DATE) AS VARCHAR) FROM read_parquet(?)',
            [str(p)],
        ).fetchone()
        return str(row[0] or "")[:10] if row else ""
    us_df = pd.read_parquet(p, columns=["date"])
    return str(pd.to_datetime(us_df["date"]).dt.strftime("%Y-%m-%d").max())[:10]


def _lag_bdays(cal: list[str], dt_str: str) -> int:
    if not dt_str:
        return 999
    if dt_str >= cal[-1]:
        return 0
    for i in range(len(cal) - 1, max(-1, len(cal) - 60), -1):
        if cal[i] <= dt_str:
            return (len(cal) - 1) - i
    return 99


def _check_one_source(
    spec: tuple,
    cal: list[str],
    us_ref: str,
    expected_cn: str = "",
    expected_us: str = "",
    now_cst: dt.datetime | None = None,
    dcon: Any = None,
) -> dict[str, Any]:
    name, path, kind, col, sev, max_lag, min_rows = spec
    rec: dict[str, Any] = {"name": name, "path": str(path), "sev": sev, "status": "OK", "max_date": "", "last_rows": 0, "issue": ""}
    if not path.exists():
        rec["status"], rec["issue"] = sev, "file_missing"
        return rec
    now = (now_cst or dt.datetime.now(cal_lib.TZ_CST)).replace(tzinfo=None)
    today_s = now.strftime("%Y-%m-%d")
    hhmm = now.hour * 100 + now.minute
    ready_hhmm = sp.READY_AFTER_HHMM.get(name)
    in_grace = False
    if ready_hhmm is not None and len(cal) >= 2 and hhmm < ready_hhmm:
        in_grace = (cal[-1] == today_s) if ready_hhmm >= 1200 else cal_lib.is_cn_trading_day(today_s)
    eff_cal = cal[:-1] if in_grace else cal
    cal_set = set(cal)
    drop_sev = sp.DROP_GUARD_SOURCES.get(name, "")
    drop_issue = ""
    try:
        if kind in ("pq", "pq_live", "pq_us", "pq_ymd"):
            if dcon is not None:
                sch = pq.read_schema(path)
                expr = _pq_col_norm_expr(col, sch.field(col).type, kind)
                grp_rows = dcon.execute(
                    f"SELECT {expr} AS d, COUNT(*) AS cnt FROM read_parquet(?) GROUP BY d",
                    [str(path)],
                ).fetchall()
                vc_map = {str(r[0]): int(r[1]) for r in grp_rows}
                mx = max(vc_map) if vc_map else ""
            else:
                df = pd.read_parquet(path, columns=[col])
                s = df[col].astype(str)
                if kind == "pq_ymd":
                    s_ymd = s.str.replace("-", "", regex=False).str.slice(0, 8)
                    s_norm = s_ymd.str.slice(0, 4) + "-" + s_ymd.str.slice(4, 6) + "-" + s_ymd.str.slice(6, 8)
                else:
                    s_norm = s.str.slice(0, 10)
                vc = s_norm.value_counts()
                vc_map = {str(k): int(v) for k, v in vc.items()}
                mx = str(s_norm.max()) if len(s_norm) else ""
            ref_end = eff_cal[-1] if (kind != "pq_us" and eff_cal) else mx
            if kind != "pq_us" and ref_end and mx > ref_end:
                eval_d = ref_end
                last_n = sum(cnt for d, cnt in vc_map.items() if d >= ref_end)
            else:
                eval_d = mx
                last_n = int(vc_map.get(mx, 0)) if mx else 0
            rec["max_date"], rec["last_rows"] = mx, last_n
            if drop_sev and eval_d:
                if kind == "pq_us":
                    is_td_eval = cal_lib.is_us_trading_day(eval_d)
                    hist_dts = sorted(d for d in vc_map if d < eval_d and cal_lib.is_us_trading_day(d))[-20:]
                else:
                    is_td_eval = eval_d in cal_set
                    hist_dts = [d for d in cal if d < eval_d][-20:]
                if is_td_eval:
                    hist_vals = [int(vc_map[d]) for d in hist_dts if d in vc_map]
                    if len(hist_vals) >= 5:
                        med20 = float(np.median(hist_vals))
                        rec["med20_rows"] = round(med20, 1)
                        if last_n < max(min_rows, 0.35 * med20):
                            drop_issue = f"row_drop({last_n}<0.35*med20={med20:.0f} on {eval_d})"
        elif kind == "pq_us_idx":
            idx_mx = ""
            if dcon is not None:
                sch = pq.read_schema(path)
                idx_cols = (sch.pandas_metadata or {}).get("index_columns") or []
                if len(idx_cols) == 1 and isinstance(idx_cols[0], str) and idx_cols[0] in sch.names:
                    ic = idx_cols[0]
                    expr = _pq_col_norm_expr(ic, sch.field(ic).type, "pq_us")
                    row = dcon.execute(f"SELECT MAX({expr}) FROM read_parquet(?)", [str(path)]).fetchone()
                    idx_mx = str(row[0]) if row and row[0] is not None else ""
                else:
                    df = pd.read_parquet(path)
                    idx_mx = str(pd.Index(df.index).astype(str).str.slice(0, 10).max())
            else:
                df = pd.read_parquet(path)
                idx_mx = str(pd.Index(df.index).astype(str).str.slice(0, 10).max())
            rec["max_date"], rec["last_rows"] = idx_mx, 1
        elif kind == "sqlite":
            tbl, dcol = col.split(":")
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                mx_raw = con.execute(f'SELECT MAX("{dcol}") FROM "{tbl}"').fetchone()[0]
                mx = str(mx_raw or "")[:10]
                cut_d = cal[max(0, len(cal) - 35)] if cal else "2020-01-01"
                if tbl == "notices" and dcol == "pub_datetime_cst":
                    cut_ms = int(dt.datetime.strptime(cut_d, "%Y-%m-%d").replace(tzinfo=cal_lib.TZ_CST).timestamp() * 1000)
                    cnt_rows = con.execute(
                        'SELECT substr("pub_datetime_cst", 1, 10) AS d, COUNT(*) FROM "notices" WHERE pub_ts_ms >= ? GROUP BY d',
                        (cut_ms,),
                    ).fetchall()
                elif drop_sev:
                    cnt_rows = con.execute(
                        f'SELECT substr("{dcol}", 1, 10) AS d, COUNT(*) FROM "{tbl}" WHERE "{dcol}" >= ? GROUP BY d',
                        (cut_d,),
                    ).fetchall()
                else:
                    cnt_rows = [(mx, con.execute(f'SELECT COUNT(*) FROM "{tbl}" WHERE "{dcol}" >= ?', (mx,)).fetchone()[0])] if mx else []
                vc_map = {str(r[0])[:10]: int(r[1]) for r in cnt_rows if r[0]}
            finally:
                con.close()
            ref_end = eff_cal[-1] if eff_cal else mx
            if ref_end and mx > ref_end:
                eval_d = ref_end
                last_n = sum(cnt for d, cnt in vc_map.items() if d >= ref_end)
            else:
                eval_d = mx
                last_n = int(vc_map.get(mx, 0))
            rec["max_date"], rec["last_rows"] = mx, last_n
            if drop_sev and eval_d and eval_d in cal_set:
                hist_dts = [d for d in cal if d < eval_d][-20:]
                hist_vals = [vc_map[d] for d in hist_dts if d in vc_map]
                if len(hist_vals) >= 5:
                    med20 = float(np.median(hist_vals))
                    rec["med20_rows"] = round(med20, 1)
                    if last_n < max(min_rows, 0.35 * med20):
                        drop_issue = f"row_drop({last_n}<0.35*med20={med20:.0f} on {eval_d})"
        elif kind == "jsonl":
            last = ""
            with open(path, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        last = ln
            rec["max_date"] = str(json.loads(last).get(col, ""))[:10] if last else ""
            rec["last_rows"] = 1 if last else 0
        elif kind == "zdjk_dir":
            fs = sorted(p.stem for p in path.glob("*.json") if len(p.stem) == 8 and p.stem.isdigit())
            rec["max_date"] = f"{fs[-1][:4]}-{fs[-1][4:6]}-{fs[-1][6:8]}" if fs else ""
            rec["last_rows"] = len(fs)
        elif kind == "json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            rec["max_date"] = str(obj.get(col) or obj.get("data_as_of_date") or "")[:10]
            rec["last_rows"] = 1
        elif kind == "tgb_json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            rec["max_date"] = str(obj.get("target_buy_d") or obj.get("as_of_date") or "")[:10]
            rec["last_rows"] = len(obj.get("core4_full_posts") or obj.get("signals") or [])
            tgb_errs = obj.get("errors") or obj.get("errs") or []
            if tgb_errs:
                rec["status"], rec["issue"] = sev, f"tgb_errs={len(tgb_errs)}:{str(tgb_errs[0])[:60]}"
                return rec
        ref_cal = eff_cal if kind not in ("pq_us", "pq_us_idx") else [d for d in cal if d <= us_ref]
        lag = _lag_bdays(ref_cal or cal, rec["max_date"])
        if name == "a_daily" and expected_cn and rec["max_date"] < expected_cn:
            rec["status"], rec["issue"] = sev, f"wall_clock_stale({rec['max_date']}<expected_cn={expected_cn})"
        elif kind in ("pq_us", "pq_us_idx"):
            if expected_us and rec["max_date"] < expected_us:
                rec["status"], rec["issue"] = sev, f"us_wall_clock_stale({rec['max_date']}<expected_us={expected_us})"
            elif rec["max_date"] < us_ref:
                rec["status"], rec["issue"] = sev, f"us_lag({rec['max_date']}<{us_ref})"
            elif rec["last_rows"] < min_rows:
                rec["status"], rec["issue"] = sev, f"low_rows({rec['last_rows']}<{min_rows})"
            elif drop_issue:
                rec["status"], rec["issue"] = drop_sev, drop_issue
        elif lag > max_lag:
            rec["status"], rec["issue"] = sev, f"stale({rec['max_date']},lag={lag}d>{max_lag}d)"
        elif rec["last_rows"] < min_rows:
            rec["status"], rec["issue"] = sev, f"low_rows({rec['last_rows']}<{min_rows})"
        elif drop_issue:
            rec["status"], rec["issue"] = drop_sev, drop_issue
    except Exception as exc:
        rec["status"], rec["issue"] = sev, f"err:{type(exc).__name__}:{exc}"
    return rec


def _check_column_drift_duckdb(
    name: str, path: Path, dcol: str, ignore_pfx: tuple, cut: str, dcon: Any
) -> list[dict[str, Any]]:
    sch = pq.read_schema(path)
    p = str(path)
    dt_type = sch.field(dcol).type
    d_expr = f"substr(CAST({_qi(dcol)} AS VARCHAR), 1, 10)"
    # Use raw predicate pushdown on string date cols formatted as YYYY-MM-DD
    raw_filter = f"{_qi(dcol)} >= ?" if (pa.types.is_string(dt_type) or pa.types.is_large_string(dt_type)) else f"{d_expr} >= ?"
    dts_rows = dcon.execute(
        f"SELECT DISTINCT {d_expr} AS d FROM read_parquet(?) WHERE {raw_filter} ORDER BY d",
        [p, cut],
    ).fetchall()
    dts = [str(r[0]) for r in dts_rows if r[0] is not None]
    if not dts:
        return [{"table": name, "col": "*", "sev": "P0", "issue": "empty_recent_35d"}]
    if len(dts) < 6:
        return []
    last_d = dts[-1]
    base_dts = dts[:-5]
    cols: list[tuple[str, pa.DataType, bool, bool]] = []
    for f in sch:
        if f.name == dcol or any(f.name.startswith(pfx) for pfx in ignore_pfx):
            continue
        t = f.type
        is_flt = pa.types.is_floating(t)
        is_num = is_flt or pa.types.is_integer(t) or pa.types.is_decimal(t) or pa.types.is_boolean(t)
        cols.append((f.name, t, is_flt, is_num))
    if not cols:
        return []
    sel_parts = ["COUNT(*) AS _n"]
    for i, (cname, t, is_flt, is_num) in enumerate(cols):
        qc = _qi(cname)
        nn = f"({qc} IS NOT NULL AND NOT isnan({qc}))" if is_flt else f"({qc} IS NOT NULL)"
        sel_parts.append(f"SUM(CASE WHEN {nn} THEN 1 ELSE 0 END) AS _nn_{i}")
        if is_num:
            if pa.types.is_boolean(t):
                zc = f"({qc} = false)"
            elif is_flt:
                zc = f"({qc} = 0 AND NOT isnan({qc}))"
            else:
                zc = f"({qc} = 0)"
            sel_parts.append(f"SUM(CASE WHEN {zc} THEN 1 ELSE 0 END) AS _z_{i}")
    ph = ", ".join(["?"] * len(base_dts))
    grp_expr = f"CASE WHEN {d_expr} = ? THEN 1 WHEN {d_expr} IN ({ph}) THEN 0 ELSE -1 END"
    params = [last_d, *base_dts, p, cut]
    sql = (
        f"SELECT {grp_expr} AS _g, {', '.join(sel_parts)} "
        f"FROM read_parquet(?) WHERE {raw_filter} GROUP BY _g"
    )
    rows = {int(r[0]): r[1:] for r in dcon.execute(sql, params).fetchall() if int(r[0]) in (0, 1)}
    base_r, last_r = rows.get(0), rows.get(1)
    if not base_r or not last_r or base_r[0] == 0 or last_r[0] == 0:
        return []
    b_cnt, l_cnt = int(base_r[0]), int(last_r[0])
    alerts: list[dict[str, Any]] = []
    pos = 1
    for cname, _t, _is_flt, is_num in cols:
        b_nni, l_nni = int(base_r[pos]), int(last_r[pos])
        pos += 1
        b_nn, l_nn = b_nni / b_cnt, l_nni / l_cnt
        if is_num:
            b_zi, l_zi = int(base_r[pos]), int(last_r[pos])
            pos += 1
        else:
            b_zi = l_zi = 0
        if b_nn >= 0.50 and (l_nn == 0.0 or b_nn - l_nn >= 0.25):
            alerts.append({"table": name, "col": cname, "sev": "P0", "issue": f"null_drift(last={l_nn:.0%},base={b_nn:.0%},dt={last_d})"})
            continue
        if is_num and l_nni > 0 and b_nni > 0 and (l_zi / l_nni) >= 0.999 and (b_zi / b_nni) < 0.85:
            alerts.append({"table": name, "col": cname, "sev": "P0", "issue": f"all_zero_drift(base_zero={b_zi / b_nni:.0%},dt={last_d})"})
    return alerts


def _check_column_drift(name: str, path: Path, dcol: str, ignore_pfx: tuple, cal: list[str], dcon: Any = None) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    if not path.exists():
        return [{"table": name, "col": "*", "sev": "P0", "issue": "table_missing"}]
    cut = cal[max(0, len(cal) - 35)]
    if dcon is not None:
        return _check_column_drift_duckdb(name, path, dcol, ignore_pfx, cut, dcon)
    try:
        df = pq.read_table(path, filters=[(dcol, ">=", cut)]).to_pandas()
    except Exception:
        df = pd.read_parquet(path)
        df = df[df[dcol].astype(str).str.slice(0, 10) >= cut]
    if df.empty:
        return [{"table": name, "col": "*", "sev": "P0", "issue": "empty_recent_35d"}]
    ds = df[dcol].astype(str).str.slice(0, 10)
    dts = sorted(ds.unique())
    if len(dts) < 6:
        return []
    last_d, base_dts = dts[-1], set(dts[:-5])
    sub_last, sub_base = df[ds == last_d], df[ds.isin(base_dts)]
    for c in df.columns:
        if c == dcol or any(c.startswith(p) for p in ignore_pfx):
            continue
        b_nn = float(sub_base[c].notna().mean())
        l_nn = float(sub_last[c].notna().mean())
        if b_nn >= 0.50 and (l_nn == 0.0 or b_nn - l_nn >= 0.25):
            alerts.append({"table": name, "col": c, "sev": "P0", "issue": f"null_drift(last={l_nn:.0%},base={b_nn:.0%},dt={last_d})"})
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            sl, sb = sub_last[c].dropna(), sub_base[c].dropna()
            if len(sl) > 0 and len(sb) > 0 and (sl == 0).mean() >= 0.999 and (sb == 0).mean() < 0.85:
                alerts.append({"table": name, "col": c, "sev": "P0", "issue": f"all_zero_drift(base_zero={(sb==0).mean():.0%},dt={last_d})"})
    return alerts


def _check_scripts() -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for p in sp.ACTIVE_ASHARE_SCRIPTS:
        if not p.exists():
            issues.append({"script": p.name, "sev": "P0", "issue": "script_missing"})
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(src, filename=str(p))
        except SyntaxError as exc:
            issues.append({"script": p.name, "sev": "P0", "issue": f"syntax_err:L{exc.lineno}"})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "yfinance" for a in node.names):
                issues.append({"script": p.name, "sev": "P0", "issue": "D12_yfinance_import"})
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "yfinance":
                issues.append({"script": p.name, "sev": "P0", "issue": "D12_yfinance_from"})
    # P0 crawler AST compliance gate (zero timeout/TLS/concurrency/guard regressions)
    try:
        import verify_crawler_compliance as vcc
        for rel in vcc.CORE_CRAWLERS:
            cerrs = vcc.audit_script(rel)
            if cerrs:
                issues.append({"script": Path(rel).name, "sev": "P0", "issue": f"crawler_compliance:{','.join(cerrs[:3])}"})
    except Exception as exc:
        issues.append({"script": "verify_crawler_compliance.py", "sev": "P0", "issue": f"gate_err:{type(exc).__name__}"})
    return issues


def _check_meta_and_tgb(dcon: Any = None) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    # 2026-12-15: astock2 已退役 v3_daily_pipeline (L5.4) 并切换为 l3_track_analyst_prod；仅当旧 plist 仍在役时才巡检 latest_eod_report.json
    l5_plist = Path.home() / "Library/LaunchAgents/com.claude.astock2-v3-daily-eod.plist"
    l5 = sp.SIM / "backtests_astock/v3_long_term_strategy/latest_eod_report.json"
    if l5_plist.exists() and l5.exists():
        d = json.loads(l5.read_text(encoding="utf-8"))
        if d.get("critical_feed_errors"):
            issues.append({"check": "l50_critical_errors", "sev": "P0", "issue": str(d["critical_feed_errors"])[:120]})
        st_p = sp.SIM / "backtests_astock/v3_long_term_strategy/v3_live_state.json"
        exp_ver = json.loads(st_p.read_text(encoding="utf-8")).get("strategy_version", "L5.2") if st_p.exists() else "L5.2"
        if d.get("strategy_version") != exp_ver:
            issues.append({"check": "l5_version_mismatch", "sev": "P0", "issue": f"eod={d.get('strategy_version')}!=state={exp_ver}"})
    l3_latest = sp.SIM / "data/mainline_master/l3_core_pools_latest.json"
    if not l3_latest.exists():
        issues.append({"check": "l3_core_pools_latest", "sev": "P0", "issue": "missing_l3_core_pools_latest"})
    s44 = sp.SIM / "data/s44_morning_latest.json"
    if s44.exists():
        d = json.loads(s44.read_text(encoding="utf-8"))
        rc = int((d.get("health") or {}).get("red_cnt", 0))
        if rc > 0:
            issues.append({"check": "s44_red_cnt", "sev": "P0", "issue": f"red_cnt={rc}"})
    tgb_pq = sp.SIM / "data/tgb_kol_live_posts_fulltext.parquet"
    if tgb_pq.exists():
        if dcon is not None:
            names = pq.read_schema(tgb_pq).names
            bcol = next((c for c in ("body_len", "text_len") if c in names), None)
            if bcol:
                row = dcon.execute(f"SELECT MEDIAN({_qi(bcol)}) FROM read_parquet(?)", [str(tgb_pq)]).fetchone()
                med = float(row[0]) if row and row[0] is not None else 0.0
            elif "body" in names:
                row = dcon.execute("SELECT MEDIAN(length(COALESCE(CAST(\"body\" AS VARCHAR), 'None'))) FROM read_parquet(?)", [str(tgb_pq)]).fetchone()
                med = float(row[0]) if row and row[0] is not None else 0.0
            else:
                med = 0.0
        else:
            df = pd.read_parquet(tgb_pq)
            bcol = next((c for c in ("body_len", "text_len") if c in df.columns), None)
            med = float(df[bcol].median()) if bcol and len(df) else (float(df["body"].astype(str).str.len().median()) if "body" in df.columns and len(df) else 0.0)
        if med < 300:
            issues.append({"check": "tgb_fulltext_len", "sev": "P0", "issue": f"med_len={med:.0f}<300"})
    return issues


def _check_ops_live_health(cal: list[str], now_cst: dt.datetime | None = None, dcon: Any = None) -> list[dict[str, Any]]:
    """5 项实盘/社区硬巡检：QMT 心跳时钟偏差、s4_live.log 跨日轮转、ZSXQ 连续性、TGB 验证码熔断、爬虫守卫预算与断路器。"""
    issues: list[dict[str, Any]] = []
    now = (now_cst or dt.datetime.now(cal_lib.TZ_CST)).replace(tzinfo=None)
    today_s, today_ymd = now.strftime("%Y-%m-%d"), now.strftime("%Y%m%d")
    hhmm = now.hour * 100 + now.minute
    is_td = cal_lib.is_cn_trading_day(now.date())
    in_trading = is_td and (905 <= hhmm <= 1515)

    # 1) QMT observer_heartbeat.txt 新鲜度与 Win/Mac 时钟偏差(>3s)
    hb_p = sp.SIM / "qmt/qmt_bridge/observer_heartbeat.txt"
    if not hb_p.exists():
        issues.append({"check": "qmt_observer_heartbeat", "sev": "P0" if in_trading else "P1", "issue": "heartbeat_missing"})
    else:
        st = hb_p.stat()
        mtime_dt = dt.datetime.fromtimestamp(st.st_mtime)
        raw = hb_p.read_bytes().decode("utf-8", errors="ignore").strip("\ufeff \t\r\n\x00")
        parts = [x.strip() for x in raw.split("|")]
        try:
            hb_dt = dt.datetime.strptime(parts[0][:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            hb_dt = None
        if hb_dt is None:
            issues.append({"check": "qmt_observer_heartbeat", "sev": "P0" if in_trading else "P1", "issue": "heartbeat_unparseable"})
        else:
            drift = round((mtime_dt - hb_dt).total_seconds(), 2)
            online = any(x == "online=True" for x in parts)
            if abs(drift) > 3.0:
                issues.append({"check": "qmt_observer_heartbeat", "sev": "P0", "issue": f"win_clock_drift({drift:+.2f}s>3.0s)"})
            if in_trading:
                age = (now - hb_dt).total_seconds()
                if (not online) or hb_dt.strftime("%Y-%m-%d") != today_s or age > 300:
                    issues.append({"check": "qmt_observer_heartbeat", "sev": "P0", "issue": f"stale_or_offline(online={online},hb={parts[0][:19]},age={age:.0f}s)"})
            elif hb_dt.strftime("%Y-%m-%d") < cal[-1] and (today_s > cal[-1] or hhmm >= 1530):
                issues.append({"check": "qmt_observer_heartbeat", "sev": "P1", "issue": f"stale_eod({parts[0][:10]}<{cal[-1]})"})

    # 2) QMT s4_live.log 体积上限与非交易时段跨日轮转校验
    s4_log = sp.SIM / "qmt/qmt_bridge/s4_live.log"
    if s4_log.exists():
        st2 = s4_log.stat()
        if st2.st_size > 20 * 1024 * 1024:
            issues.append({"check": "qmt_s4_live_log", "sev": "P1", "issue": f"oversized({st2.st_size // 1048576}MB>20MB)"})
        mtime_ymd = dt.datetime.fromtimestamp(st2.st_mtime).strftime("%Y%m%d")
        prev_td_ymd = cal_lib.prev_cn_trading_day(today_s).replace("-", "")
        stale_thresh = today_ymd if hhmm >= 1525 else prev_td_ymd
        if (not (900 <= hhmm < 1525)) and st2.st_size > 0 and mtime_ymd < stale_thresh:
            issues.append({"check": "qmt_s4_live_log", "sev": "P1", "issue": f"unrotated_stale_log(mtime={mtime_ymd}<{stale_thresh},bytes={st2.st_size})"})

    # 3) zsxq_ssot_status.json 末日断档与总量/增量跌落校验
    zs_p = sp.SIM / "data/zsxq_ssot_status.json"
    if not zs_p.exists():
        issues.append({"check": "zsxq_ssot_continuity", "sev": "P0", "issue": "status_json_missing"})
    else:
        zd = json.loads(zs_p.read_text(encoding="utf-8"))
        z_dt = str(zd.get("as_of_date") or "")[:10]
        z_rows = int(zd.get("total_rows") or 0)
        z_lag = _lag_bdays(cal, z_dt)
        if z_lag > 1:
            issues.append({"check": "zsxq_ssot_continuity", "sev": "P0", "issue": f"as_of_lag({z_dt},lag={z_lag}d>1d)"})
        if z_rows < 150000:
            issues.append({"check": "zsxq_ssot_continuity", "sev": "P0", "issue": f"row_drop({z_rows}<150000)"})
        ssot_pq = sp.SIM / "data/zsxq_unified_ssot_pit.parquet"
        if ssot_pq.exists() and z_dt:
            try:
                closed_cn = cal_lib.expected_latest_cn_trade_date(now_cst, cutoff_hhmm=1545)
                if dcon is not None:
                    row = dcon.execute(
                        """
                        SELECT
                          COALESCE(SUM(CASE WHEN d = ? AND NOT COALESCE(CAST("is_recap" AS BOOLEAN), false) THEN 1 ELSE 0 END), 0),
                          COALESCE(SUM(CASE WHEN d = ? THEN 1 ELSE 0 END), 0),
                          COALESCE(SUM(CASE WHEN d = ? AND hhmm BETWEEN '13:00' AND '15:30' THEN 1 ELSE 0 END), 0),
                          COALESCE(SUM(CASE WHEN d = ? AND hhmm BETWEEN '13:30' AND '15:30' THEN 1 ELSE 0 END), 0)
                        FROM (
                          SELECT substr(CAST("date" AS VARCHAR), 1, 10) AS d,
                                 "is_recap",
                                 substr(COALESCE(CAST("parsed_time" AS VARCHAR), ''), 12, 5) AS hhmm
                          FROM read_parquet(?)
                          WHERE substr(CAST("date" AS VARCHAR), 1, 10) IN (?, ?)
                        ) t
                        """,
                        [z_dt, closed_cn, closed_cn, closed_cn, str(ssot_pq), z_dt, closed_cn],
                    ).fetchone()
                    non_recap, closed_cnt, pm_cnt, pm_late = (int(x) for x in row)
                else:
                    zdf = pd.read_parquet(ssot_pq, columns=["date", "parsed_time", "is_recap"])
                    zdf_d = zdf["date"].astype(str).str[:10]
                    sub_z = zdf[zdf_d == z_dt]
                    non_recap = int((~sub_z["is_recap"].fillna(False).astype(bool)).sum())
                    sub_closed = zdf[zdf_d == closed_cn]
                    closed_cnt = len(sub_closed)
                    if closed_cnt > 0:
                        hhmm_s = sub_closed["parsed_time"].astype(str).str.slice(11, 16)
                        pm_cnt = int(((hhmm_s >= "13:00") & (hhmm_s <= "15:30")).sum())
                        pm_late = int(((hhmm_s >= "13:30") & (hhmm_s <= "15:30")).sum())
                    else:
                        pm_cnt = pm_late = 0
                if non_recap < 5:
                    issues.append({"check": "zsxq_ssot_continuity", "sev": "P1", "issue": f"low_non_recap_rows({non_recap}<5 on {z_dt})"})
                # P0 intraday afternoon blackout guard (2026-12-15 postmortem: catch 13:00-15:30 zero-row holes)
                if closed_cnt > 0 and (pm_cnt == 0 or pm_late == 0):
                    issues.append({
                        "check": "zsxq_intraday_blackout",
                        "sev": "P0",
                        "issue": f"afternoon_blackout({closed_cn}:13:00-15:30={pm_cnt},13:30-15:30={pm_late})",
                    })
            except Exception as exc:
                issues.append({"check": "zsxq_ssot_continuity", "sev": "P1", "issue": f"ssot_pq_read_err:{type(exc).__name__}"})

    # 4) tgb_kol_today_latest.json 验证码熔断与零帖抓取检测
    tgb_p = sp.SIM / "data/tgb_kol_today_latest.json"
    if tgb_p.exists():
        td = json.loads(tgb_p.read_text(encoding="utf-8"))
        errs_txt = " | ".join(str(x) for x in (td.get("errors") or []))
        breaker_kws = (
            "rc=3", "captcha", "interactive_captcha", "rate_limit_block",
            "auth_expired", "circuit_open", "daily_budget_exceeded",
            "验证码", "熔断", "风控",
        )
        if any(k in errs_txt.lower() for k in breaker_kws):
            issues.append({"check": "tgb_captcha_breaker", "sev": "P0", "issue": f"captcha_circuit_breaker:{errs_txt[:100]}"})
        elif int(td.get("n_roster") or 0) > 0 and int(td.get("n_posts_fetched") or 0) == 0:
            issues.append({"check": "tgb_captcha_breaker", "sev": "P0", "issue": "zero_posts_fetched"})

    # 5) crawler_guard_state.json 核心域名日配额与断路器巡检
    guard_p = sp.SIM / "data/crawler_guard_state.json"
    if guard_p.exists():
        try:
            gs = json.loads(guard_p.read_text(encoding="utf-8"))
            doms = gs.get("domains") or {}
            now_utc = dt.datetime.now(dt.timezone.utc)
            for dom in sp.CORE_GUARD_DOMAINS:
                info = doms.get(dom)
                if not isinstance(info, dict):
                    continue
                daily_lim = int(get_policy(dom).get("daily") or 0)
                used = int(info.get("daily_count") or 0) if info.get("daily_date") == today_s else 0
                if str(info.get("state") or "CLOSED").upper() == "OPEN":
                    still_open = bool(info.get("manual_unlock_required"))
                    until_s = str(info.get("blocked_until") or "")
                    if not still_open and until_s:
                        try:
                            u_dt = dt.datetime.fromisoformat(until_s)
                            if u_dt.tzinfo is None:
                                u_dt = u_dt.replace(tzinfo=dt.timezone.utc)
                            still_open = now_utc < u_dt.astimezone(dt.timezone.utc)
                        except Exception:
                            still_open = True
                    if still_open:
                        issues.append({"check": "crawler_guard_state", "sev": "P0", "issue": f"CIRCUIT_OPEN({dom}:{info.get('error_class', '')})"})
                        continue
                if daily_lim > 0 and used >= daily_lim:
                    issues.append({"check": "crawler_guard_state", "sev": "P0", "issue": f"DAILY_BUDGET_EXCEEDED({dom}:{used}/{daily_lim})"})
                elif daily_lim > 0 and used >= 0.85 * daily_lim:
                    issues.append({"check": "crawler_guard_state", "sev": "P1", "issue": f"daily_budget_high({dom}:{used}/{daily_lim}={used / daily_lim:.0%})"})
        except Exception as exc:
            issues.append({"check": "crawler_guard_state", "sev": "P1", "issue": f"guard_state_read_err:{type(exc).__name__}"})
    return issues


def _post_bus_ack(ack_to: str, ack_topic: str, summary: str, requires_action: bool = False) -> None:
    """Post a zero-token completion receipt to infra/session_bus_ack.py (never wakes peer LLM)."""
    bus_py = sp.SIM.parent / "infra/session_bus_ack.py"
    try:
        spec = importlib.util.spec_from_file_location("session_bus_ack", bus_py)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {bus_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.post_message("astock3", ack_to, ack_topic, summary, requires_action=requires_action)
    except Exception as exc:
        print(f"[WARN audit_live_data_interfaces] session_bus_ack failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified A-share live data-interface auditor")
    ap.add_argument("--contracts", action="store_true", help="Run pandera core contract checks")
    ap.add_argument("--ack-to", default=None, help="Optional role to post zero-wake session_bus_ack receipt")
    ap.add_argument("--ack-topic", default="audit_live_data_interfaces", help="Topic for --ack-to receipt")
    args = ap.parse_args()
    t0 = time.time()
    now_cst = dt.datetime.now(cal_lib.TZ_CST)
    expected_cn = cal_lib.expected_latest_cn_trade_date(now_cst, cutoff_hhmm=1600)
    expected_us = cal_lib.expected_latest_us_trade_date()
    dcon = _make_duck_con()
    try:
        cal = _get_trading_cal(dcon)
        us_ref = _get_us_ref(dcon)
        sources = [_check_one_source(x, cal, us_ref, expected_cn=expected_cn, expected_us=expected_us, now_cst=now_cst, dcon=dcon) for x in sp.SOURCE_SPECS]
        drifts = [a for args_t in sp.DRIFT_TABLES for a in _check_column_drift(*args_t, cal, dcon=dcon)]
        script_issues = _check_scripts()
        meta_issues = _check_meta_and_tgb(dcon=dcon) + _check_ops_live_health(cal, now_cst=now_cst, dcon=dcon)
    finally:
        if dcon is not None:
            dcon.close()
    contract_issues: list[dict[str, Any]] = []
    if args.contracts:
        import pandera_core_contracts as pcc
        cres = pcc.validate_core_contracts()
        for r in cres.get("results", []):
            if r.get("status") != "PASS":
                contract_issues.append({"check": f"pandera:{r['table']}", "sev": "P0", "issue": str(r.get("error", "contract_fail"))[:120]})
        meta_issues = meta_issues + contract_issues
    p0 = [x for x in sources if x["status"] == "P0"] + [x for x in drifts + script_issues + meta_issues if x["sev"] == "P0"]
    p1 = [x for x in sources if x["status"] == "P1"] + [x for x in drifts + script_issues + meta_issues if x["sev"] == "P1"]
    out = {
        "audited_at": now_cst.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_cn_date": cal[-1], "expected_cn_date": expected_cn,
        "latest_us_date": us_ref, "expected_us_date": expected_us,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": {"sources_checked": len(sources), "scripts_checked": len(sp.ACTIVE_ASHARE_SCRIPTS),
                    "ops_checks": ["qmt_observer_heartbeat", "qmt_s4_live_log", "zsxq_ssot_continuity", "tgb_captcha_breaker", "crawler_guard_state"],
                    "p0_count": len(p0), "p1_count": len(p1), "status": "FAIL_P0" if p0 else ("WARN_P1" if p1 else "ALL_GREEN")},
        "p0_issues": p0, "p1_issues": p1, "sources": sources,
    }
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_JSON)
    print(f"[DATA_AUDIT] status={out['summary']['status']} cn={cal[-1]} us={us_ref} sources={len(sources)} scripts={len(sp.ACTIVE_ASHARE_SCRIPTS)} P0={len(p0)} P1={len(p1)} ({out['elapsed_sec']}s)")
    for x in p0:
        print(f"  [P0] {x.get('name') or x.get('table') or x.get('script') or x.get('check')}: {x.get('col','')} {x.get('issue')}")
    for x in p1:
        print(f"  [P1] {x.get('name') or x.get('table') or x.get('script') or x.get('check')}: {x.get('col','')} {x.get('issue')}")
    if args.ack_to:
        summary = f"status={out['summary']['status']} cn={cal[-1]} us={us_ref} sources={len(sources)} P0={len(p0)} P1={len(p1)} ({out['elapsed_sec']}s)"
        _post_bus_ack(args.ack_to, args.ack_topic, summary, requires_action=bool(p0))
    return 2 if p0 else (1 if p1 else 0)


if __name__ == "__main__":
    raise SystemExit(main())

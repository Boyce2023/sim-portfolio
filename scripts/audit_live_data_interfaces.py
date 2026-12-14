#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unified A-share live data-interface & silent-null auditor (S4.4 + L5.2 + Shared PIT)."""
from __future__ import annotations

import ast, datetime as dt, json, os, sqlite3, sys, time
from pathlib import Path
from typing import Any
import numpy as np, pandas as pd, pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_live_data_specs as sp  # noqa: E402

OUT_JSON = sp.SIM / "data/live_data_interface_audit.json"


def _get_trading_cal() -> list[str]:
    ad = pd.read_parquet(sp.SIM / "data/cn_hk_price_db/a_daily.parquet", columns=["date"])
    return sorted(pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d").unique())


def _lag_bdays(cal: list[str], dt_str: str) -> int:
    if not dt_str:
        return 999
    if dt_str >= cal[-1]:
        return 0
    for i in range(len(cal) - 1, max(-1, len(cal) - 60), -1):
        if cal[i] <= dt_str:
            return (len(cal) - 1) - i
    return 99


def _check_one_source(spec: tuple, cal: list[str], us_ref: str) -> dict[str, Any]:
    name, path, kind, col, sev, max_lag, min_rows = spec
    rec: dict[str, Any] = {"name": name, "path": str(path), "sev": sev, "status": "OK", "max_date": "", "last_rows": 0, "issue": ""}
    if not path.exists():
        rec["status"], rec["issue"] = sev, "file_missing"
        return rec
    try:
        if kind in ("pq", "pq_live", "pq_us", "pq_ymd"):
            df = pd.read_parquet(path, columns=[col])
            s = df[col].astype(str)
            if kind == "pq_ymd":
                s = s.str.replace("-", "", regex=False).str.slice(0, 8)
                mx_raw = s.max()
                mx = f"{mx_raw[:4]}-{mx_raw[4:6]}-{mx_raw[6:8]}" if len(mx_raw) == 8 else ""
                last_n = int((s == mx_raw).sum())
            else:
                s = s.str.slice(0, 10)
                mx = s.max()
                if kind == "pq_live" and cal and mx > cal[-1]:
                    last_n = int((s >= cal[-1]).sum())
                else:
                    last_n = int((s == mx).sum())
            rec["max_date"], rec["last_rows"] = mx, last_n
        elif kind == "pq_us_idx":
            df = pd.read_parquet(path)
            idx_s = pd.Index(df.index).astype(str).str.slice(0, 10)
            rec["max_date"], rec["last_rows"] = str(idx_s.max()), 1
        elif kind == "sqlite":
            tbl, dcol = col.split(":")
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                mx = con.execute(f'SELECT MAX("{dcol}") FROM "{tbl}"').fetchone()[0]
                rec["max_date"], rec["last_rows"] = str(mx or "")[:10], 1
            finally:
                con.close()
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
        ref_cal = cal if kind not in ("pq_us", "pq_us_idx") else [d for d in cal if d <= us_ref]
        lag = _lag_bdays(ref_cal or cal, rec["max_date"])
        if kind in ("pq_us", "pq_us_idx") and rec["max_date"] < us_ref:
            rec["status"], rec["issue"] = sev, f"us_lag({rec['max_date']}<{us_ref})"
        elif lag > max_lag:
            rec["status"], rec["issue"] = sev, f"stale({rec['max_date']},lag={lag}d>{max_lag}d)"
        elif rec["last_rows"] < min_rows:
            rec["status"], rec["issue"] = sev, f"low_rows({rec['last_rows']}<{min_rows})"
    except Exception as exc:
        rec["status"], rec["issue"] = sev, f"err:{type(exc).__name__}:{exc}"
    return rec


def _check_column_drift(name: str, path: Path, dcol: str, ignore_pfx: tuple, cal: list[str]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    if not path.exists():
        return [{"table": name, "col": "*", "sev": "P0", "issue": "table_missing"}]
    cut = cal[max(0, len(cal) - 35)]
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


def _check_meta_and_tgb() -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    l5 = sp.SIM / "backtests_astock/v3_long_term_strategy/latest_eod_report.json"
    if l5.exists():
        d = json.loads(l5.read_text(encoding="utf-8"))
        if d.get("critical_feed_errors"):
            issues.append({"check": "l50_critical_errors", "sev": "P0", "issue": str(d["critical_feed_errors"])[:120]})
        st_p = sp.SIM / "backtests_astock/v3_long_term_strategy/v3_live_state.json"
        exp_ver = json.loads(st_p.read_text(encoding="utf-8")).get("strategy_version", "L5.2") if st_p.exists() else "L5.2"
        if d.get("strategy_version") != exp_ver:
            issues.append({"check": "l5_version_mismatch", "sev": "P0", "issue": f"eod={d.get('strategy_version')}!=state={exp_ver}"})
    s44 = sp.SIM / "data/s44_morning_latest.json"
    if s44.exists():
        d = json.loads(s44.read_text(encoding="utf-8"))
        rc = int((d.get("health") or {}).get("red_cnt", 0))
        if rc > 0:
            issues.append({"check": "s44_red_cnt", "sev": "P0", "issue": f"red_cnt={rc}"})
    tgb_pq = sp.SIM / "data/tgb_kol_live_posts_fulltext.parquet"
    if tgb_pq.exists():
        df = pd.read_parquet(tgb_pq)
        bcol = next((c for c in ("body_len", "text_len") if c in df.columns), None)
        med = float(df[bcol].median()) if bcol and len(df) else (float(df["body"].astype(str).str.len().median()) if "body" in df.columns and len(df) else 0.0)
        if med < 300:
            issues.append({"check": "tgb_fulltext_len", "sev": "P0", "issue": f"med_len={med:.0f}<300"})
    return issues


def _check_ops_live_health(cal: list[str]) -> list[dict[str, Any]]:
    """4 项实盘/社区硬巡检：QMT 心跳时钟偏差、s4_live.log 跨日轮转、ZSXQ 连续性、TGB 验证码熔断。"""
    issues: list[dict[str, Any]] = []
    now = dt.datetime.now()
    today_s, today_ymd = now.strftime("%Y-%m-%d"), now.strftime("%Y%m%d")
    hhmm = now.hour * 100 + now.minute
    in_trading = (now.weekday() < 5) and (905 <= hhmm <= 1515)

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
        if (not (900 <= hhmm <= 1525)) and st2.st_size > 0 and mtime_ymd < today_ymd:
            issues.append({"check": "qmt_s4_live_log", "sev": "P1", "issue": f"unrotated_stale_log(mtime={mtime_ymd}<{today_ymd},bytes={st2.st_size})"})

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
                zdf = pd.read_parquet(ssot_pq, columns=["date", "is_recap"])
                sub_z = zdf[zdf["date"].astype(str).str[:10] == z_dt]
                non_recap = int((~sub_z["is_recap"].fillna(False).astype(bool)).sum())
                if non_recap < 5:
                    issues.append({"check": "zsxq_ssot_continuity", "sev": "P1", "issue": f"low_non_recap_rows({non_recap}<5 on {z_dt})"})
            except Exception as exc:
                issues.append({"check": "zsxq_ssot_continuity", "sev": "P1", "issue": f"ssot_pq_read_err:{type(exc).__name__}"})

    # 4) tgb_kol_today_latest.json 验证码熔断(rc=3)与零帖抓取检测
    tgb_p = sp.SIM / "data/tgb_kol_today_latest.json"
    if tgb_p.exists():
        td = json.loads(tgb_p.read_text(encoding="utf-8"))
        errs_txt = " | ".join(str(x) for x in (td.get("errors") or []))
        if any(k in errs_txt.lower() for k in ("rc=3", "captcha", "验证码", "熔断", "风控")):
            issues.append({"check": "tgb_captcha_breaker", "sev": "P0", "issue": f"captcha_circuit_breaker:{errs_txt[:100]}"})
        elif int(td.get("n_roster") or 0) > 0 and int(td.get("n_posts_fetched") or 0) == 0:
            issues.append({"check": "tgb_captcha_breaker", "sev": "P0", "issue": "zero_posts_fetched"})
    return issues


def main() -> int:
    t0 = time.time()
    cal = _get_trading_cal()
    us_df = pd.read_parquet(sp.SIM / "data/us_price_db/all_daily.parquet", columns=["date"])
    us_ref = str(pd.to_datetime(us_df["date"]).dt.strftime("%Y-%m-%d").max())[:10]
    sources = [_check_one_source(x, cal, us_ref) for x in sp.SOURCE_SPECS]
    drifts = [a for args in sp.DRIFT_TABLES for a in _check_column_drift(*args, cal)]
    script_issues = _check_scripts()
    meta_issues = _check_meta_and_tgb() + _check_ops_live_health(cal)
    p0 = [x for x in sources if x["status"] == "P0"] + [x for x in drifts + script_issues + meta_issues if x["sev"] == "P0"]
    p1 = [x for x in sources if x["status"] == "P1"] + [x for x in drifts + script_issues + meta_issues if x["sev"] == "P1"]
    out = {
        "audited_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_cn_date": cal[-1], "latest_us_date": us_ref, "elapsed_sec": round(time.time() - t0, 2),
        "summary": {"sources_checked": len(sources), "scripts_checked": len(sp.ACTIVE_ASHARE_SCRIPTS),
                    "ops_checks": ["qmt_observer_heartbeat", "qmt_s4_live_log", "zsxq_ssot_continuity", "tgb_captcha_breaker"],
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
    return 2 if p0 else (1 if p1 else 0)


if __name__ == "__main__":
    raise SystemExit(main())

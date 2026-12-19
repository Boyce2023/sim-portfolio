#!/usr/bin/env python3
"""Weekly & Quarterly US SEC Fundamentals Sync (13F Permanent + XBRL Freshness Audit).
- 13F: During filing months (Feb/May/Aug/Nov) or --force-13f, checks SEC EDGAR for newly filed
  13F-HR / 13F-HR/A across the 46 top PMs, applies exact-$ vs $000 unit guard, and merges
  idempotently into sec_13f_2009_2026_permanent.parquet with atomic replace + readback verify.
- XBRL: Audits xbrl_master_enriched_2009_2026.parquet freshness & optionally refreshes newly filed
  10-Q/10-K companyfacts via SEC EDGAR (--refresh-xbrl) without modifying pick strategy rules.
"""
from __future__ import annotations

import argparse, importlib.util, json, os, socket, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

def _ensure_local_proxy() -> None:
    """Auto-detect local 127.0.0.1:1082 proxy under launchd where shell proxy env vars are absent."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    except OSError:
        pass

_ensure_local_proxy()

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
FUND_DIR = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent"
PERM_13F = FUND_DIR / "sec_13f_2009_2026_permanent.parquet"
PERM_XBRL = FUND_DIR / "xbrl_master_enriched_2009_2026.parquet"
INC_XBRL_PARQUET = FUND_DIR / "xbrl_incremental_post_20261109.parquet"
INC_XBRL_STATUS = FUND_DIR / "xbrl_incremental_status.json"
HEALTH_JSON = ROOT / "sim-portfolio/data/us_fundamentals_health_status.json"
Q3_13F_SCRIPT = ROOT / "output/us_pm_13f_q3_2026_20261202/fetch_and_analyze_q3_2026_13f.py"
INC_XBRL_SCRIPT = ROOT / "sim-portfolio/scripts/us_ops/us_xbrl_incremental_sync.py"
V4_REFRESH_SCRIPT = ROOT / "sim-portfolio/scripts/us_ops/us_v4_weekly_refresh.py"
V4_BRIEF_JSON = ROOT / "sim-portfolio/data/us_v4_live/weekly_v4_portfolio_peer_brief.json"
V4_CORE_CSV = ROOT / "sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv"
TZ_BJ = timezone(timedelta(hours=8))


def _atomic_json(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _latest_expected_13f_quarter(today: datetime) -> str:
    y, m = today.year, today.month
    if m >= 11:
        return f"{y}-09-30"
    if m >= 8:
        return f"{y}-06-30"
    if m >= 5:
        return f"{y}-03-31"
    if m >= 2:
        return f"{y - 1}-12-31"
    return f"{y - 1}-09-30"


def check_and_sync_13f(force: bool = False) -> dict:
    now = datetime.now(TZ_BJ)
    target_q = _latest_expected_13f_quarter(now)
    pf = pq.ParquetFile(PERM_13F)
    df = pd.read_parquet(PERM_13F, columns=["manager", "cik", "report_date", "filing_date", "shares", "value"])
    q_sub = df[df["report_date"].astype(str) == target_q]
    n_pms = int(q_sub["manager"].nunique())
    med_px = float((q_sub["value"] / q_sub["shares"].replace(0, pd.NA)).median()) if len(q_sub) else None

    synced_now = False
    failed_pms = []
    note = "up_to_date"
    # Auto-pull if in 13F filing window & < 40 PMs present for target_q, or if --force
    if (force or (now.month in (2, 5, 8, 11) and n_pms < 40)) and Q3_13F_SCRIPT.exists():
        # Reuse pick's verified SEC EDGAR XML fetcher/parser to pull latest quarter filings
        spec = importlib.util.spec_from_file_location("sec13f_mod", str(Q3_13F_SCRIPT))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load module spec from {Q3_13F_SCRIPT}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        new_rows = []
        failed_pms = []
        cusip_map = json.loads(Path(mod.CUSIP_MAP_JSON).read_text()) if Path(mod.CUSIP_MAP_JSON).exists() else {}
        for pm, firm, cik_str, tier, tag in mod.PM_LIST:
            cik_int = str(int(cik_str))
            sub_j = mod.sec_get(f"https://data.sec.gov/submissions/CIK{cik_str.zfill(10)}.json", is_json=True)
            if not sub_j:
                failed_pms.append({"pm": pm, "cik": cik_int})
                continue
            rec = sub_j.get("filings", {}).get("recent", {})
            forms, accs, rds, fds = rec.get("form", []), rec.get("accessionNumber", []), rec.get("reportDate", []), rec.get("filingDate", [])
            matched = [(f, a, fd) for f, a, rd, fd in zip(forms, accs, rds, fds) if f in ("13F-HR", "13F-HR/A") and rd == target_q]
            if not matched:
                continue
            matched.sort(key=lambda x: x[2])
            agg, latest_fd, _, _, _, unit_scale = mod.fetch_period_holdings(cik_int, matched)
            if not agg:
                continue
            for cu, d in agg.items():
                val_usd = round(float(d["value_raw"]) * float(unit_scale), 2)
                if d["shares"] > 0 and val_usd > 0:
                    new_rows.append({
                        "manager": pm, "cik": cik_int, "report_date": target_q,
                        "filing_date": latest_fd, "cusip": cu, "issuer": d["issuer"],
                        "shares": float(d["shares"]), "value": val_usd, "ticker": cusip_map.get(cu),
                    })
        if new_rows:
            nr = pd.DataFrame(new_rows)
            chk_px = float((nr["value"] / nr["shares"]).median())
            if not (10.0 <= chk_px <= 500.0):
                raise RuntimeError(f"13F unit sanity failed: median val/sh=${chk_px:.2f}")
            full = pd.read_parquet(PERM_13F)
            ciks_new = set(nr["cik"].unique())
            keep = full[~((full["report_date"].astype(str) == target_q) & (full["cik"].astype(str).isin(ciks_new)))].copy()
            merged = pd.concat([keep, nr], ignore_index=True).sort_values(["report_date", "cik", "cusip"]).reset_index(drop=True)
            tmp = PERM_13F.with_suffix(f".parquet.tmp.{os.getpid()}")
            merged.to_parquet(tmp, index=False)
            os.replace(tmp, PERM_13F)
            pf = pq.ParquetFile(PERM_13F)
            q_sub = merged[merged["report_date"].astype(str) == target_q]
            n_pms = int(q_sub["manager"].nunique())
            med_px = round(float((q_sub["value"] / q_sub["shares"]).median()), 2)
            synced_now = True
            note = f"merged_{len(nr)}_rows_{n_pms}_pms"

    return {
        "path": str(PERM_13F),
        "total_rows": int(pf.metadata.num_rows),
        "target_quarter": target_q,
        "target_quarter_rows": int(len(q_sub)),
        "target_quarter_pms": n_pms,
        "max_filing_date": str(df["filing_date"].max()),
        "median_implied_price_usd": round(med_px, 2) if med_px else None,
        "synced_now": synced_now,
        "failed_pms_count": len(failed_pms),
        "failed_pms": failed_pms,
        "note": note,
    }


def check_and_sync_xbrl(
    refresh: bool = False,
    xbrl_scope: str = "priority",
    force_submissions: bool = False,
) -> dict:
    refreshed = False
    if refresh and INC_XBRL_SCRIPT.exists():
        cmd = [sys.executable, str(INC_XBRL_SCRIPT), "--scope", xbrl_scope]
        if force_submissions:
            cmd.append("--force-submissions")
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"XBRL incremental sync failed rc={r.returncode}: {r.stderr[-400:]}")
        refreshed = True

    pf = pq.ParquetFile(PERM_XBRL)
    xb = pd.read_parquet(PERM_XBRL, columns=["ticker", "end", "filed", "form"])
    master_tks = set(xb["ticker"].astype(str).unique())
    master_max_filed = str(xb["filed"].max())
    master_max_end = str(xb["end"].max())

    inc_rows = 0
    inc_post_rows = 0
    inc_20f_rows = 0
    inc_tks: set = set()
    inc_max_filed = None
    inc_max_end = None
    if INC_XBRL_PARQUET.exists():
        inc_df = pd.read_parquet(INC_XBRL_PARQUET, columns=["ticker", "end", "filed", "form", "sync_mode"])
        inc_rows = int(len(inc_df))
        if inc_rows > 0:
            inc_tks = set(inc_df["ticker"].astype(str).unique())
            inc_max_filed = str(inc_df["filed"].max())
            inc_max_end = str(inc_df["end"].max())
            if "sync_mode" in inc_df.columns:
                inc_post_rows = int((inc_df["sync_mode"] == "incremental_post_20261109").sum())
                inc_20f_rows = int((inc_df["sync_mode"] == "foreign_20f_backfill").sum())

    inc_status = json.loads(INC_XBRL_STATUS.read_text(encoding="utf-8")) if INC_XBRL_STATUS.exists() else {}
    sub_sum = inc_status.get("submissions_sync_summary") or {}
    failed_sub_cnt = int(inc_status.get("failed_submissions_count", sub_sum.get("failed_submissions_count", 0)) or 0)
    failed_cf_cnt = int(inc_status.get("failed_companyfacts_count", sub_sum.get("failed_companyfacts_count", 0)) or 0)
    max_filed_str = max(master_max_filed, inc_max_filed) if inc_max_filed else master_max_filed
    max_end_str = max(master_max_end, inc_max_end) if inc_max_end else master_max_end
    lag_days = (datetime.now(TZ_BJ).date() - datetime.strptime(max_filed_str[:10], "%Y-%m-%d").date()).days
    return {
        "path": str(PERM_XBRL),
        "incremental_parquet": str(INC_XBRL_PARQUET),
        "master_rows": int(pf.metadata.num_rows),
        "incremental_rows": inc_rows,
        "incremental_post_20261109_rows": inc_post_rows,
        "foreign_20f_backfill_rows": inc_20f_rows,
        "total_rows": int(pf.metadata.num_rows) + inc_rows,
        "unique_tickers": len(master_tks | inc_tks),
        "master_max_filed": master_max_filed,
        "incremental_max_filed": inc_max_filed,
        "max_filed": max_filed_str,
        "max_end": max_end_str,
        "lag_days": lag_days,
        "refreshed_now": refreshed,
        "failed_submissions_count": failed_sub_cnt,
        "failed_companyfacts_count": failed_cf_cnt,
        "tsm_warning": inc_status.get("tsm_warning"),
        "note": "fresh" if lag_days <= 21 else "stale_needs_refresh_xbrl",
    }


def _compute_v4_staleness_gate() -> dict:
    if not V4_CORE_CSV.exists():
        return {"staleness_gate_status": "MISSING_V4_CSV"}
    try:
        df = pd.read_csv(V4_CORE_CSV)
        stale_m = df["stale_xbrl_flag"].fillna(False).astype(bool) if "stale_xbrl_flag" in df.columns else pd.Series(False, index=df.index)
        for_m = df["is_foreign_xbrl"].fillna(False).astype(bool) if "is_foreign_xbrl" in df.columns else pd.Series(False, index=df.index)
        dom_m = ~for_m
        tier_s = df["mcap_tier"].astype(str) if "mcap_tier" in df.columns else pd.Series("", index=df.index)
        dom_25b_df = df.loc[stale_m & dom_m & (tier_s == ">=25B")]
        dom_25b = dom_25b_df["ticker"].astype(str).tolist() if "ticker" in df.columns else []
        dom_25b_cnt = int(len(dom_25b))
        # Cross-check submissions_check_cache.json to distinguish true missing filings from off-calendar fiscal years
        sub_cache_p = FUND_DIR / "raw_sec_cache" / "submissions_check_cache.json"
        actionable_25b = []
        off_calendar_25b = []
        if sub_cache_p.exists() and "end_dt" in dom_25b_df.columns and "ticker" in dom_25b_df.columns:
            try:
                sub_cache = json.loads(sub_cache_p.read_text(encoding="utf-8"))
                tk_to_cik = {}
                if "cik" in dom_25b_df.columns:
                    for tk_v, cv in zip(dom_25b_df["ticker"].tolist(), dom_25b_df["cik"].tolist()):
                        if cv is not None and pd.notna(cv):
                            tk_to_cik[str(tk_v).upper()] = f"{int(float(str(cv))):010d}"
                elif PERM_XBRL.exists():
                    m_cik = pd.read_parquet(PERM_XBRL, columns=["ticker", "cik"]).dropna().drop_duplicates("ticker", keep="last")
                    tk_to_cik = {
                        str(tk_v).upper(): f"{int(float(str(cv))):010d}"
                        for tk_v, cv in zip(m_cik["ticker"].tolist(), m_cik["cik"].tolist())
                    }
                for row in dom_25b_df.itertuples(index=False):
                    tk_ = str(getattr(row, "ticker", ""))
                    end_s = str(getattr(row, "end_dt", ""))[:10]
                    cik_k = tk_to_cik.get(tk_.upper(), "")
                    meta = sub_cache.get(cik_k) if cik_k else None
                    sub_end = str((meta or {}).get("max_fin_end") or ((meta or {}).get("latest_fin") or {}).get("end") or "")[:10]
                    if sub_end and end_s and sub_end <= end_s:
                        off_calendar_25b.append(tk_)
                    else:
                        actionable_25b.append(tk_)
            except Exception:
                actionable_25b = list(dom_25b)
        else:
            actionable_25b = list(dom_25b)
        act_cnt = int(len(actionable_25b))
        return {
            "staleness_gate_status": "WARN_STALE_XBRL" if act_cnt > 5 else "OK",
            "stale_total_cnt": int(stale_m.sum()),
            "stale_domestic_ge25b_cnt": dom_25b_cnt,
            "stale_domestic_ge25b_actionable_cnt": act_cnt,
            "stale_domestic_ge25b_actionable_tickers": actionable_25b[:30],
            "stale_domestic_ge25b_off_calendar_cnt": int(len(off_calendar_25b)),
            "stale_domestic_ge25b_tickers": dom_25b[:30],
            "stale_domestic_10b_25b_cnt": int((stale_m & dom_m & (tier_s == "10B_25B")).sum()),
            "stale_foreign_cnt": int((stale_m & for_m).sum()),
        }
    except Exception as e:
        return {"staleness_gate_status": f"ERROR: {e}"}


def run_v4_refresh(refresh: bool = False) -> dict:
    refreshed = False
    v4_summary: dict = {}
    if refresh and V4_REFRESH_SCRIPT.exists():
        r = subprocess.run(
            [sys.executable, str(V4_REFRESH_SCRIPT)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=600,
        )
        if r.returncode != 0:
            raise RuntimeError(f"V4 weekly refresh failed rc={r.returncode}: {r.stderr[-400:]}")
        refreshed = True
        try:
            v4_summary = json.loads(r.stdout)
        except Exception:
            v4_summary = {}

    if not v4_summary and V4_BRIEF_JSON.exists():
        brief = json.loads(V4_BRIEF_JSON.read_text(encoding="utf-8"))
        u = brief.get("universe_summary", {})
        v4_summary = {
            "updated_at": brief.get("generated_at"),
            "as_of_date": brief.get("as_of_date"),
            "live_total_ge10b": u.get("live_total_ge10b"),
            "live_ge25b": u.get("live_ge25b"),
            "live_10b_25b": u.get("live_10b_25b"),
            "live_foreign_xbrl_cnt": u.get("live_foreign_xbrl_cnt"),
            "radar_total_leads": u.get("radar_total_leads"),
            "holdings_count": brief.get("holdings_count"),
            "held_tickers": brief.get("held_tickers", []),
        }

    staleness_gate = _compute_v4_staleness_gate()
    return {
        "script": str(V4_REFRESH_SCRIPT),
        "brief_json": str(V4_BRIEF_JSON),
        "refreshed_now": refreshed,
        "note": "fresh" if v4_summary else "missing_needs_refresh_v4",
        "staleness_gate_status": staleness_gate.get("staleness_gate_status"),
        "xbrl_staleness_gate": staleness_gate,
        **v4_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-13f", action="store_true")
    ap.add_argument("--refresh-xbrl", action="store_true")
    ap.add_argument("--refresh-v4", action="store_true")
    ap.add_argument("--xbrl-scope", choices=("priority", "core", "all"), default="priority")
    ap.add_argument("--force-xbrl-submissions", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    errors = []
    warnings = []
    res = {"checked_at": datetime.now(TZ_BJ).isoformat(timespec="seconds"), "status": "GREEN", "errors": errors, "warnings": warnings}
    try:
        res["sec_13f"] = check_and_sync_13f(force=a.force_13f)
        if res["sec_13f"].get("failed_pms_count", 0) > 0:
            warnings.append(f"13f: failed_pms_count={res['sec_13f']['failed_pms_count']}")
    except Exception as e:
        errors.append(f"13f: {e}")
    try:
        res["xbrl"] = check_and_sync_xbrl(
            refresh=a.refresh_xbrl,
            xbrl_scope=a.xbrl_scope,
            force_submissions=a.force_xbrl_submissions,
        )
        f_sub = int(res["xbrl"].get("failed_submissions_count", 0) or 0)
        f_cf = int(res["xbrl"].get("failed_companyfacts_count", 0) or 0)
        if f_sub + f_cf >= 20:
            errors.append(f"xbrl: fetch failures sub={f_sub}, cf={f_cf}")
        elif f_sub > 0 or f_cf > 0:
            warnings.append(f"xbrl: partial fetch failures sub={f_sub}, cf={f_cf}")
    except Exception as e:
        errors.append(f"xbrl: {e}")
    try:
        res["v4"] = run_v4_refresh(refresh=a.refresh_v4)
        sg = res["v4"].get("xbrl_staleness_gate", {})
        res["xbrl_staleness_gate"] = sg
        sg_st = str(sg.get("staleness_gate_status") or "")
        if sg_st == "WARN_STALE_XBRL":
            warnings.append(
                f"v4: WARN_STALE_XBRL (actionable={sg.get('stale_domestic_ge25b_actionable_cnt')}, total_dom_25b={sg.get('stale_domestic_ge25b_cnt')})"
            )
        elif sg_st and sg_st != "OK":
            errors.append(f"v4: staleness_gate={sg_st}")
    except Exception as e:
        errors.append(f"v4: {e}")
    res["elapsed_s"] = round(time.time() - t0, 1)
    if errors:
        res["status"] = "ERROR"
    elif warnings:
        res["status"] = "WARN"
    res["ok"] = (res["status"] == "GREEN")
    _atomic_json(res, HEALTH_JSON)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())

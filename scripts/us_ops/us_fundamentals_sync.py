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
HEALTH_JSON = ROOT / "sim-portfolio/data/us_fundamentals_health_status.json"
Q3_13F_SCRIPT = ROOT / "output/us_pm_13f_q3_2026_20261202/fetch_and_analyze_q3_2026_13f.py"
ENRICH_XBRL_SCRIPT = ROOT / "sim-portfolio/scripts/enrich_xbrl_permanent_2009_2026.py"
TZ_BJ = timezone(timedelta(hours=8))


def _atomic_json(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".json.tmp")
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
    note = "up_to_date"
    # Auto-pull if in 13F filing window & < 40 PMs present for target_q, or if --force
    if (force or (now.month in (2, 5, 8, 11) and n_pms < 40)) and Q3_13F_SCRIPT.exists():
        # Reuse pick's verified SEC EDGAR XML fetcher/parser to pull latest quarter filings
        spec = importlib.util.spec_from_file_location("sec13f_mod", str(Q3_13F_SCRIPT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        new_rows = []
        cusip_map = json.loads(Path(mod.CUSIP_MAP_JSON).read_text()) if Path(mod.CUSIP_MAP_JSON).exists() else {}
        for pm, firm, cik_str, tier, tag in mod.PM_LIST:
            cik_int = str(int(cik_str))
            sub_j = mod.sec_get(f"https://data.sec.gov/submissions/CIK{cik_str.zfill(10)}.json", is_json=True)
            if not sub_j:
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
            tmp = PERM_13F.with_suffix(".parquet.tmp")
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
        "note": note,
    }


def check_and_sync_xbrl(refresh: bool = False) -> dict:
    pf = pq.ParquetFile(PERM_XBRL)
    xb = pd.read_parquet(PERM_XBRL, columns=["ticker", "end", "filed", "form"])
    refreshed = False
    if refresh and ENRICH_XBRL_SCRIPT.exists():
        r = subprocess.run([sys.executable, str(ENRICH_XBRL_SCRIPT)], cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"XBRL refresh failed rc={r.returncode}: {r.stderr[-300:]}")
        pf = pq.ParquetFile(PERM_XBRL)
        xb = pd.read_parquet(PERM_XBRL, columns=["ticker", "end", "filed", "form"])
        refreshed = True
    max_filed_str = str(xb["filed"].max())
    lag_days = (datetime.now(TZ_BJ).date() - datetime.strptime(max_filed_str[:10], "%Y-%m-%d").date()).days
    return {
        "path": str(PERM_XBRL),
        "total_rows": int(pf.metadata.num_rows),
        "unique_tickers": int(xb["ticker"].nunique()),
        "max_filed": max_filed_str,
        "max_end": str(xb["end"].max()),
        "lag_days": lag_days,
        "refreshed_now": refreshed,
        "note": "stale_needs_incremental_edgar_appender" if lag_days > 21 else "fresh",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-13f", action="store_true")
    ap.add_argument("--refresh-xbrl", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    errors = []
    res = {"checked_at": datetime.now(TZ_BJ).isoformat(timespec="seconds"), "status": "GREEN", "errors": errors}
    try:
        res["sec_13f"] = check_and_sync_13f(force=a.force_13f)
    except Exception as e:
        errors.append(f"13f: {e}")
    try:
        res["xbrl"] = check_and_sync_xbrl(refresh=a.refresh_xbrl)
    except Exception as e:
        errors.append(f"xbrl: {e}")
    res["elapsed_s"] = round(time.time() - t0, 1)
    if errors:
        res["status"] = "ERROR"
    _atomic_json(res, HEALTH_JSON)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
